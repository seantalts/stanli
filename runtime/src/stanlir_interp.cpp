// The portable StanLIR interpreter, the tape storage, and the noexcept
// runtime callouts that generated code shares with it.
#include <stanli/adjoint_rules.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/extrema_grouping.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/rejection.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/stanlir_semantics.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_profile.hpp>
#include <stanli/block_math.hpp>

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
T* tape_alloc(int64_t n) {
  void* p = std::malloc((size_t)n * sizeof(T));
  if (!p) throw std::bad_alloc();
  return static_cast<T*>(p);
}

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

// ---------------------------------------------------------------------------
// Frame offsets

namespace {
template <typename T, typename M>
uint32_t byte_offset(const T& base, const M& member) {
  return (uint32_t)(reinterpret_cast<const char*>(&member) -
                    reinterpret_cast<const char*>(&base));
}
}  // namespace

size_t kernel_call_ops(const Module& m) {
  size_t n = 0;
  for (uint32_t k = 0; k < (uint32_t)m.num_ops(); ++k) {
    const Op op = m.op(OpId{k});
    n += op.kind == OpKind::CallKernel || op.kind == OpKind::Rng;
  }
  return n;
}

stanli_jit_frame_offsets make_frame_offsets() {
  stanli_jit_frame_offsets o{};
  const IrFrame f;
  const KernelCtx c;
  o.frame_size = (uint32_t)sizeof(IrFrame);
  o.vals = byte_offset(f, f.vals);
  o.n_vals = byte_offset(f, f.n_vals);
  o.adj = byte_offset(f, f.adj);
  o.n_adj = byte_offset(f, f.n_adj);
  o.data = byte_offset(f, f.data);
  o.pool = byte_offset(f, f.pool);
  o.tape_f64 = byte_offset(f, f.tape.f64);
  o.tape_f64_top = byte_offset(f, f.tape.f64_top);
  o.tape_f64_cap = byte_offset(f, f.tape.f64_cap);
  o.tape_f64_cursor = byte_offset(f, f.tape.f64_cursor);
  o.tape_bits = byte_offset(f, f.tape.bits);
  o.tape_bit_top = byte_offset(f, f.tape.bit_top);
  o.tape_bit_cap = byte_offset(f, f.tape.bit_cap);
  o.tape_bit_cursor = byte_offset(f, f.tape.bit_cursor);
  o.tape_trips = byte_offset(f, f.tape.trips);
  o.tape_trip_top = byte_offset(f, f.tape.trip_top);
  o.tape_trip_cap = byte_offset(f, f.tape.trip_cap);
  o.tape_trip_cursor = byte_offset(f, f.tape.trip_cursor);
  o.ctxs = byte_offset(f, f.ctxs);
  o.n_ctxs = byte_offset(f, f.n_ctxs);
  o.fns = byte_offset(f, f.fns);
  o.site_fns = byte_offset(f, f.site_fns);
  o.eval_state = byte_offset(f, f.eval_state);
  o.lp = byte_offset(f, f.lp);
  o.lp_adj = byte_offset(f, f.lp_adj);
  o.mode = byte_offset(f, f.mode);
  o.reverse_ready = byte_offset(f, f.reverse_ready);
  o.multi_sweep = byte_offset(f, f.multi_sweep);
  o.states = byte_offset(f, f.states);
  o.module = byte_offset(f, f.module);
  o.ctx_size = (uint32_t)sizeof(KernelCtx);
  o.ctx_in = byte_offset(c, c.in);
  o.ctx_n_in = byte_offset(c, c.n_in);
  o.ctx_out = byte_offset(c, c.out);
  o.ctx_variant = byte_offset(c, c.variant);
  o.ctx_scratch = byte_offset(c, c.scratch);
  o.ctx_idata = byte_offset(c, c.idata);
  o.ctx_n_idata = byte_offset(c, c.n_idata);
  o.ctx_udata = byte_offset(c, c.udata);
  o.ctx_eval_state = byte_offset(c, c.eval_state);
  o.ctx_state = byte_offset(c, c.state);
  o.ctx_out2 = byte_offset(c, c.out2);
  o.ctx_in_adj = byte_offset(c, c.in_adj);
  o.ctx_out_adj = byte_offset(c, c.out_adj);
  o.ctx_out_adj_vec = byte_offset(c, c.out_adj_vec);
  o.ctx_out2_adj = byte_offset(c, c.out2_adj);
  o.ctx_unit_seed = byte_offset(c, c.unit_seed);
  o.desc_size = (uint32_t)sizeof(Desc);
  o.scratch_alignment = (uint32_t)kScratchAlignment;
  o.ctx_bound = byte_offset(f, f.ctx_bound);
  o.lp_comp = byte_offset(f, f.lp_comp);
  return o;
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

void dot_pullback(double* c, const double* x, int64_t n, double seed) noexcept {
  for (int64_t k = 0; k < n; ++k) c[k] += 0.0 + seed * x[k];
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

// The short log_sum_exp that stanlir.hpp states (kShortLogSumExp). One libm
// call per element costs less than Eigen's array exp and redux on a few
// elements.
double short_log_sum_exp(const double* x, int64_t n) {
  if (n == 2) {
    const double a = x[0], b = x[1];
    const bool b_gt = b > a;
    const double m = b_gt ? b : a;
    if (!std::isfinite(m)) [[unlikely]] {
      return std::isnan(a) ? a : std::isnan(b) ? b : m;
    }
    const double lo = b_gt ? a : b;
    return m + std::log(1.0 + std::exp(lo - m));
  }
  if (n == 0) return -std::numeric_limits<double>::infinity();
  double m = x[0];
  for (int64_t k = 1; k < n; ++k)
    if (x[k] > m) m = x[k];
  if (!std::isfinite(m)) [[unlikely]] {
    for (int64_t k = 0; k < n; ++k)
      if (std::isnan(x[k])) return x[k];
    return m;
  }
  double s = 0;
  for (int64_t k = 0; k < n; ++k) s += std::exp(x[k] - m);
  return m + std::log(s);
}

// ReduceOp `op` over xv[0, n), with the op's law and aux.
double reduce_value(ReduceOp op, uint8_t law, uint32_t aux, const double* xv,
                    int64_t n) {
  switch (op) {
    case ReduceOp::Sum:
      return sum_grouped(xv, n, (SumGrouping)law, (int64_t)aux);
    case ReduceOp::Max:
    case ReduceOp::Min: {
      const bool mx = op == ReduceOp::Max;
      const SumGrouping grouping = (SumGrouping)law;
      if (n > 0 && grouping == SumGrouping::Phased) {
        // A data container read at an offset into its owner: replay
        // Eigen's packets from that phase.
        return extrema_phased(xv, n, (int64_t)aux, mx);
      }
      if (n > 0 && grouping == SumGrouping::Packet) {
        // Stan Math reduces a data container with Eigen's packets.
        const Eigen::Map<const Eigen::VectorXd> input(xv, (Eigen::Index)n);
        const auto owning =
            input.unaryExpr(Eigen::internal::core_cast_op<double, double>());
        return mx ? stan::math::max(owning) : stan::math::min(owning);
      }
      double r = mx ? -std::numeric_limits<double>::infinity()
                    : std::numeric_limits<double>::infinity();
      if (n > 0) r = xv[0];
      for (int64_t k = 1; k < n; ++k)
        if (mx ? xv[k] > r : xv[k] < r) r = xv[k];
      return r;
    }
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
        for (int64_t k = 0; k < n; ++k) c[k] += t * std::exp(x[k] - y);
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

// A compensated addition of a kCompensated op (Knuth's two-sum): c gets the
// rounded sum and e the exact rounding error, which a loop's fold adds to c
// after its last trip. A sum that is no longer finite keeps e as it is, so
// that the fold gives what a plain sum gives (an infinite c stays infinite
// instead of picking up the NaN of inf - inf).
inline void fold_add(double& c, double x, double& e) {
  const double s = c + x;
  if (std::isfinite(s)) {
    double err = two_sum_error(c, x, s);
    if (!std::isfinite(err)) {
      err = 2.0 * two_sum_error(0.5 * c, 0.5 * x, 0.5 * s);
    }
    e += err;
  }
  c = s;
}

// Canonical 64-lane 4xF64X2 plain fadd tree reduction, matching
// `chunk_reduce_64_plain_src` / `combine_plain_4x2` in
// rust/stanli_jit/src/lower/block_simd.rs bit-for-bit.
inline double chunk_reduce_64_plain(const double* buf) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  double s[8] = {-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0};
  for (int k = 0; k < 64; k += 8) {
    for (int j = 0; j < 8; ++j) s[j] += buf[k + j];
  }
  const double s02 = s[0] + s[2];
  const double s13 = s[1] + s[3];
  const double s46 = s[4] + s[6];
  const double s57 = s[5] + s[7];
  const double sl0 = s02 + s46;
  const double sl1 = s13 + s57;
  return sl0 + sl1;
}

inline bool try_combine_chunk_comp(double dst, double dst_comp, double cs,
                                   double& out_dst, double& out_comp) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double ns = dst + cs;
  const double ne = dst_comp + two_sum_error(dst, cs, ns);
  if (!std::isfinite(ns) || !std::isfinite(ne)) return false;
  out_dst = ns;
  out_comp = ne;
  return true;
}

inline bool try_combine_chunk_plain(double dst, double cs, double& out_dst) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double ns = dst + cs;
  if (!std::isfinite(ns)) return false;
  out_dst = ns;
  return true;
}

inline bool index_in_bounds(double raw, int64_t size) {
  if (!(raw >= -9.0e15 && raw <= 9.0e15) || raw != std::trunc(raw))
    return false;
  const int64_t i = (int64_t)raw;
  return i >= 0 && i < size;
}
// ---- Compiled block programs ----------------------------------------------
//
// The interpreter runs an eligible kForBlock body over 64-lane tiles. A body
// is compiled once (compile_block_prog) into BlockInstr records whose operands
// are tile numbers, so the per-block loop does no lookups: loop-invariant
// operands, constants and unary ops of invariants are splatted into their
// tiles once per loop, and each op runs one of the lane loops below, which
// apply the scalar functions of stanlir_semantics.hpp with the op's switch
// outside the loop. A full 64-lane block may call a BLOCK_* callout, as
// Cranelift and the WASM emitter do; a partial block (the tail, or a loop
// too short for a block) uses only the scalar functions and commits each lane
// in order, so it gives the bits of the scalar loop.
namespace blk {

constexpr int64_t kTile = kBlockLanes;

using UnaryLoop = void (*)(const double* __restrict, double* __restrict,
                           int64_t, uint32_t);
using BinaryLoop = void (*)(const double* __restrict, const double* __restrict,
                            double* __restrict, int64_t);
using UnaryPbLoop = void (*)(const double*, const double*, const double*,
                             double*, int64_t, uint32_t);
using BinaryPbLoop = void (*)(const double*, const double*, const double*,
                              const double*, double*, double*, int64_t,
                              uint8_t);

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
  for (int64_t l = 0; l < n; ++l) {
    if constexpr (unary_lane_call_ok(U)) {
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
  for (int64_t l = 0; l < n; ++l) {
    if constexpr (binary_lane_call_ok(O)) {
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

enum class K : uint8_t {
  Unary,
  Binary,
  Fma,
  Cmp,
  Select,
  Copy,
  Bool,
  CastI32,
  Extract,
  CheckIndex,
  Reject,
  AdjZero,
  AccAdd,           // dst += a (Whole on a local cell)
  AccLp,            // dst += lp_adj
  AccSelect,        // dst += a where (c != 0) == flag
  AccIndex,         // deferred scatter of a into the outer array at index b
  AccUnary,         // unary pullback
  AccBinary,        // binary pullback
  AccTernary,       // fma pullback
  BinVS,            // a (op) scalar b: Add, Sub, Mul, Div
  BinSV,            // scalar a (op) b
  RejectNonFinite,  // fail when a lane of a is NaN, or (flag) infinite
};

// Tile numbers are offsets into one bank in units of kTile doubles.
struct Instr {
  K k;
  uint8_t flag = 0;  // Cmp op / Reject on true / AccSelect want / FMA negs
  uint16_t sub = 0;
  uint32_t aux = 0;
  int32_t y = -1, a = -1, b = -1, c = -1, d = -1;
  int32_t da = -1, db = -1, dc = -1;  // destination tiles (sink if inactive)
  uint8_t law = 0;
  uint8_t asg = 0;      // destinations (1 da, 2 db, 4 dc) that a shadow assigns
  uint16_t guards = 0;  // skipped while any of these Prog::guards holds
  uint32_t v = 0;       // Extract: the base value; AccIndex: the destination
  void (*lane)() = nullptr;       // scalar-semantics lane loop
  const void* callout = nullptr;  // BLOCK_* callout, full blocks only
};
static_assert(sizeof(Instr) <= 64, "one Instr per cache line");

struct Prog {
  std::vector<Instr> code;
  int32_t ntiles = 0;
  int32_t sink = -1, scratch = -1;
  int32_t iv = -1;
  struct Splat {
    uint32_t v;
    int32_t tile;
  };
  std::vector<Splat> splats;  // tile = V(v)[0]
  struct ConstTile {
    int32_t tile;
    double c;
  };
  std::vector<ConstTile> consts;
  struct InvUnary {
    int32_t x, tile;
    UnaryOp u;
    uint32_t aux;
  };
  std::vector<InvUnary> inv_unary;  // tile = unary(x[0]), after splats
  int32_t shadow0 = -1;             // first of n_sh shadow tiles
  std::vector<uint8_t> shadow_partial;
  std::vector<uint8_t> shadow_fill;   // the slot accumulates onto -0.0
  std::vector<int32_t> lp_tiles;      // tile = 0.0 + lp_adj
  std::vector<Instr> hoisted;         // run once per loop, after the above
  std::vector<int32_t> target_tiles;  // parallel to plan.target_adds
  // BlockLoopPlan::arm_guards, by tile.
  struct Guard {
    int32_t cond;
    uint32_t same = 0;       // the guards on this condition, this one too
    uint32_t same_true = 0;  // those of them that want it true
  };
  std::vector<Guard> guards;
  // What a skipped write leaves in a shadow tile, by guard.
  struct Fill {
    int32_t tile;
    uint32_t guard;
    double v;
  };
  std::vector<Fill> fills;
  bool has_index = false;
  bool ok = false;
};

}  // namespace blk

struct CachedBlockPlan {
  bool checked = false;
  bool const_bounds = false;
  bool eligible = false;
  BlockLoopPlan plan;
  blk::Prog prog;
};
void compile_block_prog(const Module& m, const Function& fn, const Op& loop,
                        const BlockLoopPlan& plan, blk::Prog& p);

// The plans of one function's block loops, by For op, and the function's
// constants, which every plan reads. A plan is allocated only for a For op
// that runs, so the index costs one pointer per op of the module, not one
// plan per op.
struct BlockPlanCache {
  std::vector<std::unique_ptr<CachedBlockPlan>> plans;
  const Function* consts_fn = nullptr;
  FnConsts consts;
};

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

const BlockCalloutInfo* find_block_callout(OpKind kind, uint16_t sub) {
  for (const auto& info : kBlockCallouts) {
    if (info.op_kind == kind && info.sub == sub) return &info;
  }
  return nullptr;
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
  p.sink = nt++;
  p.scratch = nt++;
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
    if (partial) p.shadow_partial[sw] = 1;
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
        if (!in_body.count(xv.v)) {
          // Cranelift calls once and splats (block_simd.rs).
          p.inv_unary.push_back({operand(xv), out(0), u, x.aux});
          return;
        }
        I.k = K::Unary;
        I.sub = x.sub;
        I.a = operand(xv);
        I.y = out(0);
        I.aux = x.aux;
        I.lane = reinterpret_cast<void (*)()>(blk::kUnaryLoops[(size_t)u]);
        if (!pure)
          if (const auto* info = find_block_callout(OpKind::Unary, x.sub);
              info && (!info->for_block_req_aux0 || x.aux == 0))
            I.callout = callout_of(info);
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
          bool reject_on_true = true;
          for (const auto& ri : plan.reject_ifs)
            if (ri.op_idx == oi.v) {
              reject_on_true = ri.reject_on_true;
              break;
            }
          I.k = K::Reject;
          I.a = cond;
          I.flag = reject_on_true ? 1 : 0;
          break;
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
            I.a = operand(in(1));
            I.b = operand(in(2));
            I.c = operand(in(3));
            I.aux = x.aux >> 16;
            I.da = dst(in(0), false);
            I.lane =
                reinterpret_cast<void (*)()>(blk::kUnaryPbLoops[(size_t)u]);
            if (const auto* info =
                    find_block_callout(OpKind::Unary, (uint16_t)u);
                info && info->adj_slope_fn_id >= 0)
              I.callout = stanli_jit_default_fns()[info->adj_slope_fn_id];
            break;
          }
          case AdjMode::BinaryRule: {
            I.k = K::AccBinary;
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
  for (const auto& ta : plan.target_adds)
    p.target_tiles.push_back(operand(ValueId{ta.val}));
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
  for (const Instr& I : p.code) {
    switch (I.k) {
      case K::AdjZero:
        kept.push_back(I);
        state[I.da - cell0] = kZero;
        continue;
      case K::AccLp:
        kept.push_back(I);
        if (is_cell(I.da))
          state[I.da - cell0] = state[I.da - cell0] == kZero ? kLp : kUnknown;
        continue;
      case K::Copy:
        if (is_cell(I.a) && state[I.a - cell0] != kUnknown) {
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
    if (pure_lane && I.y >= 0 && I.y < cell0 && !is_cell(I.a) &&
        (I.a < 0 || inv[I.a]) && (I.b < 0 || inv[I.b]) &&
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
    if (I.k == K::AccUnary || I.k == K::AccBinary || I.k == K::AccTernary) {
      if (dead(I.da)) I.da = p.sink;
      if (dead(I.db)) I.db = p.sink;
      if (dead(I.dc)) I.dc = p.sink;
      if (I.da == p.sink && (I.k == K::AccUnary || I.db == p.sink) &&
          (I.k != K::AccTernary || I.dc == p.sink))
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
                        I.k == K::Cmp || I.k == K::Select || I.k == K::Bool ||
                        (I.k == K::Copy && I.y < cell0);
      if (pure && !live[I.y]) {
        keep[i] = 0;
        continue;
      }
      for (int32_t t : {I.a, I.b, I.c, I.d})
        if (t >= 0) live[t] = 1;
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
    for (const Instr& I : p.code)
      for (int32_t t : {I.a, I.b, I.c, I.d})
        if (t >= 0) ++uses[t];
    for (int32_t t : p.target_tiles) ++uses[t];
    const auto def_of = [&](size_t before, int32_t t) -> int64_t {
      for (size_t j = before; j-- > 0;)
        if (p.code[j].y == t) return (int64_t)j;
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
      written = J.y == I.a || J.da == I.a || J.db == I.a || J.dc == I.a;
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
      if (I.y >= 0) written[I.y] = 1;
    }
    for (Instr& I : p.code) I.guards &= (uint16_t)~off;
  }
  p.ok = true;
}

// Minimum trip count for SIMD block execution with constant bounds (matches
// Cranelift's `static_trip > UNROLL_TRIPS` = 8 in block_simd.rs).
constexpr int64_t kMinBlockTrips = 9;
// Minimum trip count for running a loop as tiles at all (a partial block
// has the scalar loop's semantics, so this is only a cost threshold).
constexpr int64_t kMinTileTrips = 4;
std::atomic<uint64_t> g_block_runs{0};

struct VmScratch;
void vm_prof_enter(VmScratch& sc, OpProfile* prof, uint32_t oi,
                   const TapeArena& t);
void vm_prof_leave(VmScratch& sc, OpProfile* prof, const TapeArena& t);
int32_t vm_run_block_for(const Module& m, uint32_t fn_idx, IrFrame& f,
                         Skips skips, VmScratch& sc, OpProfile* prof, OpId oi,
                         int64_t lo, int64_t trip, BlockPlanCache* block_plans);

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

// Cold helper context for rare/dynamic ops that the bytecode VM routes via
// VmOp::FallbackOp (and for direct CallKernel/Rng execution in interpret_op).
// All hot ops, control flow, and adjoint rules live solely in the bytecode VM.
struct ColdCtx {
  const Module& m_;
  const Function& fn_;
  uint32_t fn_idx_;
  IrFrame& f_;
  Skips skips_;
  VmScratch* sc_ = nullptr;
  OpProfile* prof_ = nullptr;
  BlockPlanCache* block_plans_ = nullptr;
  mutable ChunkCapture* capture_ = nullptr;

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
      const int d = t.layout == 0 ? j : count - 1 - j;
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
  int64_t& f64_pos(bool read) const {
    return read ? f_.tape.f64_cursor : f_.tape.f64_top;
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
      if (V(y) != V(x)) std::memcpy(V(y), V(x), (size_t)size * sizeof(double));
      V(y)[at] = V(v)[0];
    }
  }

  void exec_density_backward(const Op& op) const {
    const KernelSite& site = m_.sites[op.aux];
    const int n = op.law;
    const int64_t len = site.scratch_len;
    int64_t& pos =
        f64_pos((KernelCall)op.sub == KernelCall::DensityBackwardRead);
    if (pos < len + 1) throw std::logic_error("StanLIR: scratch underflow");
    TapeArena& tape = f_.tape;
    const int64_t pad = (int64_t)tape.f64[pos - 1];
    const double* scratch = tape.f64 + (pos - 1 - len);
    pos -= len + 1 + pad;
    const bool ow = (op.flags & kAdjOverwrite) != 0;
    const DensityMode mode = DensityMode::of(site.variant);
    if (scratch[len - 1] == 0.0) {
      if (ow) {
        for (int k = 0; k < n; ++k) {
          const ValueId orig = in(op, k);
          const int64_t lk = L(in(op, n + k));
          if (mode.is_active(k) && ((site.adjoint_mask >> k) & 1u) &&
              has_cell(orig))
            std::fill_n(C(orig), lk, 0.0);
        }
      }
      return;
    }
    const ValueId out0 = in(op, 2 * n);
    const double seed = has_cell(out0) ? C(out0)[0] : 0.0;
    int64_t off = 0;
    for (int k = 0; k < n; ++k) {
      const ValueId orig = in(op, k);
      const int64_t lk = L(in(op, n + k));
      if (mode.is_active(k) && ((site.adjoint_mask >> k) & 1u) &&
          has_cell(orig)) {
        double* c = C(orig);
        if (ow) {
          for (int64_t i = 0; i < lk; ++i) c[i] = seed * scratch[off + i];
        } else {
          for (int64_t i = 0; i < lk; ++i) c[i] += seed * scratch[off + i];
        }
      }
      off += lk;
    }
  }

  int32_t exec_kernel_cold(const Op& op) const {
    if (op.kind == OpKind::CallKernel &&
        op.sub >= (uint16_t)KernelCall::DensityBackwardPop) {
      exec_density_backward(op);
      return 0;
    }
    const KernelSite& site = m_.sites[op.aux];
    KernelCtx& ctx = f_.ctxs[op.aux];
    ctx.variant = site.variant;
    ctx.idata = site.idata.empty() ? nullptr : site.idata.data();
    ctx.n_idata = (int64_t)site.idata.size();
    ctx.udata = site.udata.get();
    ctx.eval_state = f_.eval_state;
    ctx.unit_seed = (site.unit_seed ? kCtxUnitSeed : 0) |
                    ((op.flags & kAdjOverwrite) ? kCtxAdjOverwrite : 0);
    ctx.state = f_.states ? f_.states[op.aux] : nullptr;
    ctx.dyn_lengths = site.dyn_lengths;
    ctx.dyn_extent_in = site.dyn_lengths ? site.dyn_extent_in : (int8_t)-1;
    ctx.dyn_capacity = site.dyn_lengths ? site.dyn_capacity : 0;
    const KernelCall call = (KernelCall)op.sub;
    const bool backward =
        call == KernelCall::BackwardPop || call == KernelCall::BackwardRead;
    TapeArena& tape = f_.tape;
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
      if (site.dyn_lengths) {
        apply_dynamic_length(ctx, true);
        const int64_t cap = L(out(op, 0));
        std::fill(ctx.out.data + ctx.out.len, ctx.out.data + cap, 0.0);
      }
      const int64_t len = site.scratch_len;
      const int64_t saved_top = tape.f64_top;
      int64_t pad = 0;
      if (len > 0) {
        const int64_t start = tape.f64_top;
        pad =
            (kScratchAlignment - start % kScratchAlignment) % kScratchAlignment;
        tape.reserve_f64(start + pad + len + 1);
        ctx.scratch = tape.f64 + start + pad;
      } else {
        ctx.scratch = nullptr;
      }
      const int32_t status = stanli_ir_call(&ctx, site.forward, &f_);
      if (status != 0) return status;
      if (len > 0) {
        if (call == KernelCall::ForwardSaveScratch) {
          tape.f64[saved_top + pad + len] = (double)pad;
          tape.f64_top = saved_top + pad + len + 1;
        } else {
          tape.f64_top = saved_top;
        }
      }
      return 0;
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
    if (site.dyn_lengths) apply_dynamic_length(ctx, false);
    const int64_t len = site.scratch_len;
    if (len > 0) {
      int64_t& pos = f64_pos(call == KernelCall::BackwardRead);
      if (pos < len + 1) throw std::logic_error("StanLIR: scratch underflow");
      const int64_t pad = (int64_t)tape.f64[pos - 1];
      ctx.scratch = tape.f64 + (pos - 1 - len);
      pos -= len + 1 + pad;
    } else {
      ctx.scratch = nullptr;
    }
    return stanli_ir_call(&ctx, site.backward, &f_);
  }

  int32_t exec_kernel_fold(const Op& op) const {
    struct Saved {
      double *cell, *comp, *keep;
      int64_t len;
    };
    constexpr int kMaxSaved = 8;
    Saved saved[kMaxSaved];
    int n_saved = 0;
    int64_t total = 0;
    const uint8_t adj_mask = m_.sites[op.aux].adjoint_mask;
    for (int k = 0; k < op.law && k < op.n_in; ++k) {
      if (((adj_mask >> k) & 1u) == 0) continue;
      const ValueId v = in(op, k);
      double* comp = comp_of(v);
      if (!comp) continue;
      bool seen = false;
      for (int j = 0; j < n_saved; ++j) seen = seen || saved[j].comp == comp;
      if (seen) continue;
      if (n_saved == kMaxSaved)
        throw std::logic_error("StanLIR: too many compensated kernel inputs");
      const int64_t len = m_.types[v.v].size();
      saved[n_saved++] = {C(v), comp, nullptr, len};
      total += len;
    }
    if (n_saved == 0) return exec_kernel_cold(op);
    const KernelSite& site = m_.sites[op.aux];
    if (n_saved == 1 && site.opcode == OP_GATHER &&
        (site.variant == 5 || site.variant == 6) && site.scratch_len == 0 &&
        !site.may_throw && !site.dyn_lengths && !site.stateful &&
        !site.make_state) {
      KernelCtx& ctx = f_.ctxs[op.aux];
      ctx.variant = site.variant;
      ctx.idata = site.idata.empty() ? nullptr : site.idata.data();
      ctx.n_idata = (int64_t)site.idata.size();
      ctx.udata = site.udata.get();
      ctx.eval_state = f_.eval_state;
      ctx.unit_seed = (site.unit_seed ? kCtxUnitSeed : 0) |
                      ((op.flags & kAdjOverwrite) ? kCtxAdjOverwrite : 0);
      ctx.state = nullptr;
      ctx.dyn_lengths = 0;
      ctx.dyn_extent_in = -1;
      ctx.dyn_capacity = 0;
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
      ctx.out2 = Desc{nullptr, 0};
      ctx.out2_adj = 0.0;
      ctx.scratch = saved[0].comp;
      site.backward(ctx);
      ctx.scratch = nullptr;
      return 0;
    }
    double small[64];
    std::unique_ptr<double[]> big;
    double* keep = small;
    if (total > 64) {
      big.reset(new double[(size_t)total]);
      keep = big.get();
    }
    for (int j = 0; j < n_saved; ++j) {
      Saved& sv = saved[j];
      sv.keep = keep;
      keep += sv.len;
      std::copy_n(sv.cell, sv.len, sv.keep);
      std::fill_n(sv.cell, sv.len, -0.0);
    }
    const int32_t rc = exec_kernel_cold(op);
    for (int j = 0; j < n_saved; ++j) {
      const Saved& sv = saved[j];
      for (int64_t i = 0; i < sv.len; ++i) {
        const double term = sv.cell[i];
        sv.cell[i] = sv.keep[i];
        if (rc == 0) fold_add(sv.cell[i], term, sv.comp[i]);
      }
    }
    return rc;
  }

  bool fold_each(const Op& op) const {
    const AdjMode mode = (AdjMode)op.sub;
    if (mode == AdjMode::Assign) return false;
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
      return Acc{C(in(op, k)), comp_of(in(op, k))};
    };
    switch (mode) {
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
        return true;
      }
      case AdjMode::Index: {
        const ValueId dst = in(op, 0);
        acc(0)(flat_index(op, 2, op.n_in - 2, m_.type(dst)), V(in(op, 1))[0]);
        return true;
      }
      case AdjMode::Slice: {
        const Acc c = acc(0);
        const double* sv = V(in(op, 1));
        for (int64_t n = 0, len = L(in(op, 0)); n < len; ++n)
          c(n, sv[op.aux + n]);
        return true;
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
          return true;
        }
        const int64_t n_idx = L(idx);
        const bool desc = (op.law & kDescending) != 0;
        for (int64_t k = 0; k < n_idx; ++k) {
          const int64_t n = desc ? n_idx - 1 - k : k;
          c(checked_index(iv[n], ld), sv[ls == 1 ? 0 : n]);
        }
        return true;
      }
      case AdjMode::GatherFrom: {
        const Acc c = acc(0);
        const ValueId dst = in(op, 0), src = in(op, 1), idx = in(op, 2);
        const int64_t size = L(src), ld = L(dst);
        for (int64_t n = 0, n_idx = L(idx); n < n_idx; ++n)
          c(ld == 1 ? 0 : n, V(src)[checked_index(V(idx)[n], size)]);
        return true;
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
        return true;
      }
      case AdjMode::Lp: {
        const Acc c = acc(0);
        for (int64_t n = 0, len = L(in(op, 0)); n < len; ++n) c(n, f_.lp_adj);
        return true;
      }
      case AdjMode::SelectRoute: {
        const Acc cd = acc(0);
        const ValueId dst = in(op, 0), c = in(op, 1), seed = in(op, 2);
        const int64_t lc = L(c), ld = L(dst);
        const bool want = op.aux != 0;
        for (int64_t n = 0, len = L(seed); n < len; ++n)
          if ((V(c)[lc == 1 ? 0 : n] != 0.0) == want)
            cd(ld == 1 ? 0 : n, V(seed)[n]);
        return true;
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
        return true;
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
        return true;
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
        for (int64_t n = 0, len = L(seed); n < len; ++n) {
          const double t = sv[n];
          const int64_t ia = la == 1 ? 0 : n, ib = lb == 1 ? 0 : n,
                        ic = lc == 1 ? 0 : n;
          if (mix) {
            double d[3] = {-0.0, -0.0, -0.0};
            special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, av[ia], bv[ib], cv[ic],
                             yv[n], t, d);
            if (ca.c) ca(ia, d[0]);
            if (cb.c) cb(ib, d[1]);
            if (cc.c) cc(ic, d[2]);
            continue;
          }
          const double pa = t * bv[ib], pb = t * av[ia];
          if (ca.c) ca(ia, neg_p ? -0.0 - pa : -0.0 + pa);
          if (cb.c) cb(ib, neg_p ? -0.0 - pb : -0.0 + pb);
          if (cc.c) cc(ic, neg_c ? -0.0 - t : -0.0 + t);
        }
        return true;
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
        std::vector<double> tmp((size_t)n);
        for (int side = 0; side < 2; ++side) {
          if (!((op.law >> side) & 1u)) continue;
          std::fill(tmp.begin(), tmp.end(), -0.0);
          dot_pullback(tmp.data(), V(side == 0 ? b : a) + (side == 0 ? sb : sa),
                       n, t);
          const Acc c = acc(side);
          const int64_t at = side == 0 ? sa : sb;
          for (int64_t k = 0; k < n; ++k) c(at + k, tmp[(size_t)k]);
        }
        return true;
      }
      default:
        return false;
    }
  }

  void exec_adj_accum_cold(const Op& op) const {
    const AdjMode mode = (AdjMode)op.sub;
    const bool ow = (op.flags & kAdjOverwrite) != 0;
    switch (mode) {
      case AdjMode::Whole: {
        const ValueId dst = in(op, 0);
        (void)C(dst);  // throws if no cell
        throw std::logic_error("StanLIR: adjoint size mismatch");
      }
      case AdjMode::Assign: {
        const ValueId dst = in(op, 0), src = in(op, 1);
        std::memcpy(C(dst), V(src), (size_t)L(dst) * sizeof(double));
        return;
      }
      case AdjMode::Slice:
      case AdjMode::Lp:
      case AdjMode::UnaryRule:
        (void)C(in(op, 0));  // only reached when missing cell
        return;
      case AdjMode::BinaryRule:
        if ((op.aux >> 16) & 1u) (void)C(in(op, 0));
        if ((op.aux >> 17) & 1u) (void)C(in(op, 1));
        return;
      case AdjMode::Index: {
        const ValueId dst = in(op, 0);
        C(dst)[flat_index(op, 2, op.n_in - 2, m_.type(dst))] += V(in(op, 1))[0];
        return;
      }
      case AdjMode::Scatter: {
        const ValueId dst = in(op, 0), src = in(op, 1), idx = in(op, 2);
        double* c = C(dst);
        const int64_t n_idx = L(idx), ls = L(src), size = L(dst);
        if (op.law & kGatherRun) {
          const int64_t start = checked_index(V(idx)[0], size);
          if (ls > size - start) checked_index((double)size, size);
          for (int64_t n = 0; n < ls; ++n) c[start + n] += V(src)[n];
          return;
        }
        const double* iv = V(idx);
        const double* sv = V(src);
        const bool desc = (op.law & kDescending) != 0;
        int64_t prev = -1;
        double acc = 0.0;
        for (int64_t k = 0; k < n_idx; ++k) {
          const int64_t n = desc ? n_idx - 1 - k : k;
          const double raw = iv[n];
          if (!(raw >= 0.0 && raw < (double)size && raw == std::trunc(raw))) {
            if (prev >= 0) c[prev] = acc;
            checked_index(raw, size);
          }
          const int64_t at = (int64_t)raw;
          const double x = sv[ls == 1 ? 0 : n];
          if (at == prev) {
            acc += x;
          } else {
            if (prev >= 0) c[prev] = acc;
            acc = c[at] + x;
            prev = at;
          }
        }
        if (prev >= 0) c[prev] = acc;
        return;
      }
      case AdjMode::GatherFrom: {
        const ValueId dst = in(op, 0), src = in(op, 1), idx = in(op, 2);
        double* c = C(dst);
        const int64_t size = L(src), ld = L(dst);
        for (int64_t n = 0, n_idx = L(idx); n < n_idx; ++n)
          c[ld == 1 ? 0 : n] += V(src)[checked_index(V(idx)[n], size)];
        return;
      }
      case AdjMode::InsertPull: {
        const ValueId dst = in(op, 0), xp = in(op, 1);
        double* cv = C(dst);
        double* cx = C(xp);
        const int64_t lv = L(dst), size = L(xp);
        if (op.law & kInsertRun) {
          const int64_t start = checked_index(V(in(op, 2))[0], size);
          if (lv > size - start) checked_index((double)size, size);
          for (int64_t k = 0; k < lv; ++k) {
            cv[k] += cx[start + k];
            cx[start + k] = 0.0;
          }
        } else if (op.n_in == 3 && m_.type(in(op, 2)).rank >= 1) {
          const ValueId idx = in(op, 2);
          for (int64_t k = L(idx) - 1; k >= 0; --k) {
            const int64_t at = checked_index(V(idx)[k], size);
            cv[lv == 1 ? 0 : k] += cx[at];
            cx[at] = 0.0;
          }
        } else {
          const int64_t at = flat_index(op, 2, op.n_in - 2, m_.type(xp));
          cv[0] += cx[at];
          cx[at] = 0.0;
        }
        return;
      }
      case AdjMode::SelectRoute: {
        const ValueId dst = in(op, 0), c = in(op, 1), seed = in(op, 2);
        const int64_t lc = L(c), ld = L(dst);
        const bool want = op.aux != 0;
        const double *cv = V(c), *sv = V(seed);
        const int64_t len = L(seed);
        double* cd = nullptr;
        if (ld == 1) {
          double a = 0.0;
          bool wrote = false;
          for (int64_t n = 0; n < len; ++n)
            if ((cv[lc == 1 ? 0 : n] != 0.0) == want) {
              if (!wrote) {
                cd = C(dst);
                a = cd[0];
                wrote = true;
              }
              a += sv[n];
            }
          if (wrote) cd[0] = a;
          return;
        }
        for (int64_t n = 0; n < len; ++n)
          if ((cv[lc == 1 ? 0 : n] != 0.0) == want) {
            if (!cd) cd = C(dst);
            cd[n] += sv[n];
          }
        return;
      }
      case AdjMode::TernaryRule: {
        const ValueId a = in(op, 3), b = in(op, 4), c = in(op, 5);
        const ValueId y = in(op, 6), seed = in(op, 7);
        const int64_t la = L(a), lb = L(b), lc = L(c);
        const double *av = V(a), *bv = V(b), *cv = V(c), *yv = V(y),
                     *sv = V(seed);
        double* ca = ((op.aux >> 16) & 1u) ? C(in(op, 0)) : nullptr;
        double* cb = ((op.aux >> 17) & 1u) ? C(in(op, 1)) : nullptr;
        double* cc = ((op.aux >> 18) & 1u) ? C(in(op, 2)) : nullptr;
        for (int64_t n = 0, len = L(seed); n < len; ++n) {
          const int64_t ia = la == 1 ? 0 : n, ib = lb == 1 ? 0 : n,
                        ic = lc == 1 ? 0 : n;
          const double z = ow ? 0.0 : -0.0;
          double d[3] = {z, z, z};
          special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, av[ia], bv[ib], cv[ic],
                           yv[n], sv[n], d);
          if (ow) {
            if (ca) ca[ia] = d[0];
            if (cb) cb[ib] = d[1];
            if (cc) cc[ic] = d[2];
          } else {
            if (ca) ca[ia] += d[0];
            if (cb) cb[ib] += d[1];
            if (cc) cc[ic] += d[2];
          }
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
        if (op.law & 1u) dot_pullback(C(in(op, 0)) + sa, V(b) + sb, n, t);
        if (op.law & 2u) dot_pullback(C(in(op, 1)) + sb, V(a) + sa, n, t);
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
      case OpKind::Const: {
        if (oi.v < skips_.n && skips_.skip[oi.v] == 1) return 0;
        const ValueId y = out(op);
        if (const int64_t n = L(y); n > 0) {
          const double* pool = f_.pool ? f_.pool : m_.pool.data();
          std::memcpy(V(y), pool + op.aux, (size_t)n * sizeof(double));
        }
        return 0;
      }
      case OpKind::Arg: {
        const ValueId y = out(op);
        const int64_t n = L(y);
        if (n == 0) return 0;
        if (!f_.data) throw std::logic_error("StanLIR: no data bound");
        if (f_.data == skips_.data && oi.v < skips_.n && skips_.skip[oi.v] == 2)
          return 0;
        std::memcpy(V(y), f_.data + op.aux, (size_t)n * sizeof(double));
        return 0;
      }
      case OpKind::Unary: {
        const ValueId x = in(op, 0), y = out(op);
        const double* xv = V(x);
        double* yv = V(y);
        for (int64_t n = 0, len = L(y); n < len; ++n)
          yv[n] = unary_value((UnaryOp)op.sub, op.aux, xv[n]);
        return 0;
      }
      case OpKind::Binary: {
        const ValueId a = in(op, 0), b = in(op, 1), y = out(op);
        const int64_t sa = L(a) == 1 ? 0 : 1, sb = L(b) == 1 ? 0 : 1;
        const double *av = V(a), *bv = V(b);
        double* yv = V(y);
        for (int64_t n = 0, len = L(y); n < len; ++n)
          yv[n] = binary_value((BinaryOp)op.sub, av[n * sa], bv[n * sb]);
        return 0;
      }
      case OpKind::Ternary: {
        const ValueId a = in(op, 0), b = in(op, 1), c = in(op, 2), y = out(op);
        const int64_t la = L(a), lb = L(b), lc = L(c);
        double* yv = V(y);
        const double *ap = V(a), *bp = V(b), *cp = V(c);
        const bool mix = (TernaryOp)op.sub == TernaryOp::LogMix;
        const bool contracted = !mix && (op.aux & kFmaContracted);
        for (int64_t n = 0, len = L(y); n < len; ++n) {
          double av = ap[la == 1 ? 0 : n], bv = bp[lb == 1 ? 0 : n],
                 cv = cp[lc == 1 ? 0 : n];
          if (contracted && (op.aux & kFmaNegProduct)) av = -av;
          if (contracted && (op.aux & kFmaNegAddend)) cv = -cv;
          yv[n] = mix ? special_value(STANLI_JIT_SPECIAL_LOG_MIX, av, bv, cv)
                  : contracted ? contracted_fma(av, bv, cv)
                               : std::fma(av, bv, cv);
        }
        return 0;
      }
      case OpKind::Cmp: {
        const ValueId a = in(op, 0), b = in(op, 1), y = out(op);
        const int64_t sa = L(a) == 1 ? 0 : 1, sb = L(b) == 1 ? 0 : 1;
        const double *av = V(a), *bv = V(b);
        double* yv = V(y);
        for (int64_t n = 0, len = L(y); n < len; ++n) {
          const double x = av[n * sa], z = bv[n * sb];
          bool r = false;
          switch ((CmpOp)op.sub) {
            case CmpOp::Lt:
              r = x < z;
              break;
            case CmpOp::Le:
              r = x <= z;
              break;
            case CmpOp::Gt:
              r = x > z;
              break;
            case CmpOp::Ge:
              r = x >= z;
              break;
            case CmpOp::Eq:
              r = x == z;
              break;
            case CmpOp::Ne:
              r = x != z;
              break;
            default:
              throw std::logic_error("StanLIR: bad comparison");
          }
          yv[n] = r ? 1.0 : 0.0;
        }
        return 0;
      }
      case OpKind::Select: {
        const ValueId c = in(op, 0), a = in(op, 1), b = in(op, 2), y = out(op);
        const int64_t sc = L(c) == 1 ? 0 : 1, sa = L(a) == 1 ? 0 : 1,
                      sb = L(b) == 1 ? 0 : 1;
        const double *cv = V(c), *av = V(a), *bv = V(b);
        double* yv = V(y);
        for (int64_t n = 0, len = L(y); n < len; ++n)
          yv[n] = cv[n * sc] != 0.0 ? av[n * sa] : bv[n * sb];
        return 0;
      }
      case OpKind::Gather: {
        const ValueId x = in(op, 0), idx = in(op, 1), y = out(op);
        const int64_t size = L(x);
        if (op.law & kGatherRun) {
          const int64_t start = checked_index(V(idx)[0], size), len = L(y);
          if (len > size - start) checked_index((double)size, size);
          std::memcpy(V(y), V(x) + start, (size_t)len * sizeof(double));
          return 0;
        }
        for (int64_t n = 0, len = L(y); n < len; ++n)
          V(y)[n] = V(x)[checked_index(V(idx)[n], size)];
        return 0;
      }
      case OpKind::Broadcast: {
        const ValueId x = in(op, 0), y = out(op);
        std::fill(V(y), V(y) + L(y), V(x)[0]);
        return 0;
      }
      case OpKind::TargetAdd: {
        const ValueId x = in(op, 0);
        const bool comp = (op.flags & kCompensated) != 0;
        if (capture_) {
          for (int64_t n = 0, len = L(x); n < len; ++n)
            capture_->record(oi.v, comp, V(x)[n]);
          return 0;
        }
        if (comp)
          for (int64_t n = 0, len = L(x); n < len; ++n)
            fold_add(f_.lp, V(x)[n], f_.lp_comp);
        else
          for (int64_t n = 0, len = L(x); n < len; ++n) f_.lp += V(x)[n];
        return 0;
      }
      case OpKind::CheckIndex: {
        const double raw = V(in(op, 0))[0];
        const int64_t size = (int64_t)op.aux;
        if (!(raw >= 1.0 && raw <= (double)size))
          check_index_fail(m_, raw, size, op.sub);
        if (op.n_out > 0) {
          double* dst = V(out(op, 0));
          if (dst != V(in(op, 0))) dst[0] = raw;
        }
        return 0;
      }
      case OpKind::TapePushF64:
        for (int k = 0; k < op.n_in; ++k)
          f_.tape.push_f64(V(in(op, k)), L(in(op, k)));
        return 0;
      case OpKind::TapePushBit:
        f_.tape.push_bit(V(in(op, 0))[0] != 0.0);
        return 0;
      case OpKind::TapePushTrip:
        f_.tape.push_trip((int64_t)V(in(op, 0))[0]);
        return 0;
      case OpKind::TapePopBit:
      case OpKind::TapeReadBit: {
        int64_t& pos = op.kind == OpKind::TapeReadBit ? f_.tape.bit_cursor
                                                      : f_.tape.bit_top;
        if (pos < 1) throw std::logic_error("StanLIR: bit tape underflow");
        --pos;
        V(out(op))[0] = f_.tape.bit_at(pos) ? 1.0 : 0.0;
        return 0;
      }
      case OpKind::TapePopTrip:
      case OpKind::TapeReadTrip: {
        int64_t& pos = op.kind == OpKind::TapeReadTrip ? f_.tape.trip_cursor
                                                       : f_.tape.trip_top;
        if (pos < 1) throw std::logic_error("StanLIR: trip tape underflow");
        --pos;
        V(out(op))[0] = (double)f_.tape.trips[pos];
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
      case OpKind::Reshape: {
        const ValueId x = in(op, 0), y = out(op);
        if (L(x) != L(y)) throw std::logic_error("StanLIR: copy size mismatch");
        if (V(x) != V(y))
          std::memcpy(V(y), V(x), (size_t)L(y) * sizeof(double));
        return 0;
      }
      case OpKind::Copy:
        throw std::logic_error("StanLIR: non-Core op Copy must be lowered");
      case OpKind::CustomVjp:
        throw std::logic_error(
            "StanLIR: non-Core op CustomVjp must be lowered");
      case OpKind::Reduce:
        throw std::logic_error("StanLIR: non-Core op Reduce must be lowered");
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
      case OpKind::TapePopF64:
      case OpKind::TapeReadF64: {
        const bool read = op.kind == OpKind::TapeReadF64;
        int64_t total = 0;
        for (int k = 0; k < op.n_out; ++k) total += L(out(op, k));
        int64_t& pos = f64_pos(read);
        if (pos < total) throw std::logic_error("StanLIR: f64 tape underflow");
        pos -= total;
        const double* src = f_.tape.f64 + pos;
        for (int k = 0; k < op.n_out; ++k) {
          const ValueId y = out(op, k);
          std::memcpy(V(y), src, (size_t)L(y) * sizeof(double));
          src += L(y);
        }
        return 0;
      }
      case OpKind::AdjAccum:
        if (!(op.flags & kCompensated) || !fold_each(op))
          exec_adj_accum_cold(op);
        return 0;
      case OpKind::AdjZero: {
        const ValueId v = in(op, 0);
        double* c = C(v);
        if (op.n_in == 1) {
          std::fill(c, c + L(v), 0.0);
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
      case OpKind::If:
        return exec_if_64(op);
      case OpKind::For:
        return exec_for_64(oi, op);
      case OpKind::While:
        return exec_while_64(oi, op);
      case OpKind::Yield:
        return 0;
      default:
        throw std::logic_error("StanLIR: bad op kind");
    }
  }

  void assign_64(const ValueId* src, const ValueId* dst, size_t n,
                 bool parallel) const {
    if (n == 0) return;
    if (!parallel) {
      for (size_t k = 0; k < n; ++k) {
        const double* from = V(src[k]);
        double* to = V(dst[k]);
        if (from != to)
          std::memcpy(to, from, (size_t)L(dst[k]) * sizeof(double));
      }
      return;
    }
    std::vector<double> buf;
    for (size_t k = 0; k < n; ++k)
      if (V(src[k]) != V(dst[k]))
        buf.insert(buf.end(), V(src[k]), V(src[k]) + L(src[k]));
    size_t at = 0;
    for (size_t k = 0; k < n; ++k) {
      if (V(src[k]) == V(dst[k])) continue;
      const int64_t len = L(dst[k]);
      std::memcpy(V(dst[k]), buf.data() + at, (size_t)len * sizeof(double));
      at += (size_t)len;
    }
  }

  void assign_from_64(OpId yid, int first, const ValueId* dst, size_t n,
                      bool parallel) const {
    if (!yid.valid()) throw std::logic_error("StanLIR: yield arity mismatch");
    const Op y = m_.op(yid);
    if ((size_t)(y.n_in - first) != n)
      throw std::logic_error("StanLIR: yield arity mismatch");
    if (n > 0)
      assign_64(&m_.operands[y.first_in + (uint32_t)first], dst, n, parallel);
  }

  int32_t exec_region_64(const Region& r, OpId& yield) const {
    yield = OpId{};
    if (prof_ && sc_) prof_->last = profile_ticks();
    for (OpId oi : r.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Yield) {
        yield = oi;
        return 0;
      }
      if (prof_ && sc_) {
        const bool prefilled = (op.kind == OpKind::Const && oi.v < skips_.n &&
                                skips_.skip[oi.v] == 1) ||
                               (op.kind == OpKind::Arg && f_.data != nullptr &&
                                f_.data == skips_.data && oi.v < skips_.n &&
                                skips_.skip[oi.v] == 2);
        if (prefilled) continue;
        vm_prof_enter(*sc_, prof_, oi.v, f_.tape);
        struct LeaveGuard {
          VmScratch& sc;
          OpProfile* prof;
          const TapeArena& tape;
          ~LeaveGuard() { vm_prof_leave(sc, prof, tape); }
        } leave{*sc_, prof_, f_.tape};
        if (exec_fallback_op(oi) != 0) return 1;
      } else {
        if (exec_fallback_op(oi) != 0) return 1;
      }
    }
    return 0;
  }

  int32_t exec_if_64(const Op& op) const {
    const bool c = V(in(op, 0))[0] != 0.0;
    OpId y;
    if (exec_region_64(m_.region(op, c ? 0 : 1), y) != 0) return 1;
    if (op.n_out > 0)
      assign_from_64(y, 0, &m_.operands[op.first_out], op.n_out, false);
    if (op.law & kIfPushBit) f_.tape.push_bit(c);
    return 0;
  }

  bool region_has_loop(const Region& r) const {
    for (OpId oi : r.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::For || op.kind == OpKind::While) return true;
      for (int k = 0; k < op.n_regions; ++k)
        if (region_has_loop(m_.region(op, k))) return true;
    }
    return false;
  }

  int32_t exec_for_64(OpId oi, const Op& op) const {
    const Region& body = m_.region(op, 0);
    OpId y;
    if (op.law & kForReverse) {
      const int64_t trip = (int64_t)V(in(op, 0))[0];
      if (prof_ && trip > 0) prof_->cur[oi.v].trips += (uint64_t)trip;
      for (int64_t t = trip - 1; t >= 0; --t)
        if (exec_region_64(body, y) != 0) return 1;
      return 0;
    }
    const int64_t lo = (int64_t)V(in(op, 0))[0];
    const int64_t hi = (int64_t)V(in(op, 1))[0];
    const int64_t trip = std::max<int64_t>(0, hi - lo + 1);
    if ((op.law & kForBlock) && !(op.law & kLoopPushTrip) && op.n_out == 0 &&
        op.n_regions == 1 && trip >= kMinTileTrips && sc_) {
      const int32_t brc = vm_run_block_for(m_, fn_idx_, f_, skips_, *sc_, prof_,
                                           oi, lo, trip, block_plans_);
      if (brc > 0) return 1;
      if (brc == 0) return 0;
    }
    if (prof_) prof_->cur[oi.v].trips += (uint64_t)trip;
    // Canonical 64-lane per-site chunk-tree reduction for kForChunkReduce loops
    // that bypassed the block planner (e.g. >256-op body or wide 64-bit
    // offsets). Captures per-site TargetAdd lanes and replays the exact scalar
    // prefix log on any failure/throw or chunk-combine overflow.
    if ((op.law & kForChunkReduce) && !(op.law & kLoopPushTrip) &&
        op.n_out == 0 && op.n_regions == 1 && trip >= 64 && !capture_ &&
        !region_has_loop(body)) {
      ChunkCapture cap;
      auto replay_log = [&]() {
        for (const ChunkTerm& t : cap.log) {
          if (t.compensated)
            fold_add(f_.lp, t.v, f_.lp_comp);
          else
            f_.lp += t.v;
        }
      };
      int64_t s = 0;
      for (; s + 64 <= trip; s += 64) {
        cap.sites.clear();
        cap.log.clear();
        capture_ = &cap;
        struct CaptureReset {
          ChunkCapture*& slot;
          ~CaptureReset() { slot = nullptr; }
        } reset{capture_};
        for (int64_t l = 0; l < 64; ++l) {
          cap.lane = l;
          V(body.args[0])[0] = (double)(lo + s + l);
          int32_t rc = 0;
          try {
            rc = exec_region_64(body, y);
          } catch (...) {
            capture_ = nullptr;
            replay_log();
            throw;
          }
          if (rc != 0) {
            capture_ = nullptr;
            replay_log();
            return 1;
          }
        }
        capture_ = nullptr;
        double tent_lp = f_.lp;
        double tent_comp = f_.lp_comp;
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
          f_.lp = tent_lp;
          f_.lp_comp = tent_comp;
        } else {
          replay_log();
        }
      }
      for (int64_t t = s; t < trip; ++t) {
        V(body.args[0])[0] = (double)(lo + t);
        if (exec_region_64(body, y) != 0) return 1;
      }
      return 0;
    }
    const size_t n_carried = body.args.size() - 1;
    const ValueId* carried = body.args.data() + 1;
    if (n_carried > 0)
      assign_64(&m_.operands[op.first_in + 2u], carried, n_carried, false);
    for (int64_t t = 0; t < trip; ++t) {
      V(body.args[0])[0] = (double)(lo + t);
      if (exec_region_64(body, y) != 0) return 1;
      if (n_carried > 0) assign_from_64(y, 0, carried, n_carried, true);
    }
    if (n_carried > 0)
      assign_64(carried, &m_.operands[op.first_out], n_carried, false);
    if (op.law & kLoopPushTrip) f_.tape.push_trip(trip);
    return 0;
  }

  int32_t exec_while_64(OpId oi, const Op& op) const {
    const Region& before = m_.region(op, 0);
    const Region& after = m_.region(op, 1);
    if (!before.args.empty())
      assign_64(&m_.operands[op.first_in], before.args.data(),
                before.args.size(), false);
    int64_t n = 0;
    OpId y;
    for (;;) {
      if (exec_region_64(before, y) != 0) return 1;
      if (!y.valid()) throw std::logic_error("StanLIR: while condition");
      const Op yo = m_.op(y);
      if (yo.n_in < 1) throw std::logic_error("StanLIR: while condition");
      if (V(in(yo, 0))[0] == 0.0) {
        if (op.n_out > 0)
          assign_from_64(y, 1, &m_.operands[op.first_out], op.n_out, false);
        break;
      }
      if (!after.args.empty())
        assign_from_64(y, 1, after.args.data(), after.args.size(), false);
      if (exec_region_64(after, y) != 0) return 1;
      if (!before.args.empty())
        assign_from_64(y, 0, before.args.data(), before.args.size(), true);
      ++n;
    }
    if (prof_) prof_->cur[oi.v].trips += (uint64_t)n;
    if (op.law & kLoopPushTrip) f_.tape.push_trip(n);
    return 0;
  }
};

int32_t vm_replay_for_body(const Module& m, uint32_t fn_idx, const Region& body,
                           IrFrame& f, Skips skips, VmScratch& sc,
                           OpProfile* prof, BlockPlanCache* block_cache,
                           ValueId iv_val, int64_t lo, int64_t start,
                           int64_t count);

// Plan-driven 64-lane executor for forward kForBlock loops. Every build runs
// it, so the interpreter, the Cranelift JIT (block_simd.rs) and the WASM JIT
// give the same bits for kForChunkReduce sums. `B` lanes run per full block
// (0: no full block); the trips after the last full block run as one partial
// block with the scalar loop's semantics (see blk::Prog).
// Kept out of line: inlined into vm_run_block_for it makes the small loops
// of an interpreted gradient slower.
[[gnu::noinline]] int32_t exec_block_plan_for(
    const Module& m_, uint32_t fn_idx, IrFrame& f_, Skips skips_,
    VmScratch& vm_sc_, OpProfile* prof_, BlockPlanCache* block_cache_,
    OpId loop_oi, const Op& op, const CachedBlockPlan& cp, int64_t lo,
    int64_t trip, int64_t B, bool chunk_reduce) {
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
  const auto count_trips = [&](OpId oi, int64_t t) {
    if (__builtin_expect(prof_ != nullptr, 0))
      prof_->cur[oi.v].trips += (uint64_t)t;
  };
  using blk::K;
  using blk::kTile;
  const BlockLoopPlan& plan = cp.plan;
  const blk::Prog& p = cp.prog;
  struct Scratch {
    std::unique_ptr<double[]> raw;
    double* bank = nullptr;
    size_t cap = 0;
    std::vector<uint8_t> smask;
    struct DeferredIdx {
      double* dst;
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
  };
  static thread_local Scratch sc;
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
  // Runs one instruction over n lanes; false when a lane fails.
  const auto step = [&](const blk::Instr& I, int64_t n, bool full) -> bool {
    switch (I.k) {
      case K::Unary:
        if (full && I.callout)
          reinterpret_cast<stanli_jit_block_unary_fn>(
              const_cast<void*>(I.callout))(tile(I.a), tile(I.y), (int32_t)n);
        else
          reinterpret_cast<blk::UnaryLoop>(I.lane)(tile(I.a), tile(I.y), n,
                                                   I.aux);
        break;
      case K::Binary:
        if (full && I.callout)
          reinterpret_cast<stanli_jit_block_binary_fn>(const_cast<void*>(
              I.callout))(tile(I.a), tile(I.b), tile(I.y), (int32_t)n);
        else
          reinterpret_cast<blk::BinaryLoop>(I.lane)(tile(I.a), tile(I.b),
                                                    tile(I.y), n);
        break;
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
        if (I.flag)
          P[I.y] = P[I.a];
        else
          std::memcpy(tile(I.y), tile(I.a), (size_t)n * sizeof(double));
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
        for (int64_t l = 0; l < n; ++l) hit |= (c[l] != 0.0) == on_true;
        if (hit) return false;
        break;
      }
      case K::RejectNonFinite: {
        const double* __restrict a = tile(I.a);
        bool hit = false;
        if (I.flag)
          for (int64_t l = 0; l < n; ++l)
            hit |= !(std::fabs(a[l]) < std::numeric_limits<double>::infinity());
        else
          for (int64_t l = 0; l < n; ++l) hit |= a[l] != a[l];
        if (hit) return false;
        break;
      }
      case K::AdjZero:
        std::fill_n(tile(I.da), n, 0.0);
        break;
      case K::AccAdd: {
        const double* __restrict a = tile(I.a);
        double* __restrict d = tile(I.da);
        if (I.asg)
          std::memcpy(d, a, (size_t)n * sizeof(double));
        else
          for (int64_t l = 0; l < n; ++l) d[l] += a[l];
        break;
      }
      case K::AccLp: {
        double* d = tile(I.da);
        if (I.asg)
          std::fill_n(d, n, lp_adj);
        else
          for (int64_t l = 0; l < n; ++l) d[l] += lp_adj;
        break;
      }
      case K::AccSelect: {
        const double* c = tile(I.c);
        const double* a = tile(I.a);
        double* d = tile(I.da);
        const bool want = I.flag != 0;
        if (I.asg)
          for (int64_t l = 0; l < n; ++l)
            d[l] = (c[l] != 0.0) == want ? a[l] : -0.0;
        else
          for (int64_t l = 0; l < n; ++l)
            if ((c[l] != 0.0) == want) d[l] += a[l];
        if (I.d >= 0) {
          uint8_t* msk = sc.smask.data() + (size_t)I.d * kTile;
          for (int64_t l = 0; l < n; ++l)
            if ((c[l] != 0.0) == want) msk[l] = 1;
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
            {real_cell(dv), I.flag ? (int64_t)ix[0] : -1, tile(I.a), ix});
        break;
      }
      case K::AccUnary:
        if (full && I.callout) {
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
      case K::AccBinary:
        reinterpret_cast<blk::BinaryPbLoop>(I.lane)(
            tile(I.a), tile(I.b), tile(I.c), tile(I.d), tile(I.da), tile(I.db),
            n, I.law);
        break;
      case K::AccTernary: {
        const double* a = tile(I.a);
        const double* b = tile(I.b);
        const double* t = tile(I.c);
        double* da = tile(I.da);
        double* db = tile(I.db);
        double* dc = tile(I.dc);
        const bool neg_p = (I.flag & 1) != 0, neg_c = (I.flag & 2) != 0;
        if (I.flag & 4) {
          if (I.asg & 1)
            for (int64_t l = 0; l < n; ++l)
              da[l] = neg_p ? -(t[l] * b[l]) : (t[l] * b[l]);
          else
            for (int64_t l = 0; l < n; ++l)
              da[l] += neg_p ? -(t[l] * b[l]) : (t[l] * b[l]);
        }
        if (I.flag & 8) {
          if (I.asg & 2)
            for (int64_t l = 0; l < n; ++l)
              db[l] = neg_p ? -(t[l] * a[l]) : (t[l] * a[l]);
          else
            for (int64_t l = 0; l < n; ++l)
              db[l] += neg_p ? -(t[l] * a[l]) : (t[l] * a[l]);
        }
        if (I.flag & 16) {
          if (I.asg & 4)
            for (int64_t l = 0; l < n; ++l) dc[l] = neg_c ? -t[l] : t[l];
          else
            for (int64_t l = 0; l < n; ++l) dc[l] += neg_c ? -t[l] : t[l];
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
  for (const blk::Instr& I : p.hoisted) step(I, W, false);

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
    // Which guards hold on these lanes, found when an op first asks.
    uint32_t known = 0, holds = 0;
    for (const blk::Instr& I : p.code) {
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
      if (!step(I, n, full)) return false;
    }
    return true;
  };

  // Adds lane by lane, in trip order, what the scalar loop would add.
  const auto commit_lanes = [&](int64_t n) {
    for (int64_t l = 0; l < n; ++l) {
      for (size_t k = 0; k < plan.target_adds.size(); ++k) {
        const double v = tile(p.target_tiles[k])[l];
        if (plan.target_adds[k].compensated)
          fold_add(f_.lp, v, f_.lp_comp);
        else
          f_.lp += v;
      }
      for (size_t k = 0; k < n_sh; ++k) {
        if (!sc.smask[k * kTile + (size_t)l]) continue;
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
    // every scatter is one, each element still gets its adds in scatter
    // order if they run scatter by scatter.
    bool consecutive = true;
    for (const auto& di : sc.deferred) consecutive &= di.first >= 0;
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
  // Block-loop body ops record live-lane counts here while wall time accrues
  // to the enclosing For op's profiling frame.
  const auto count_ops = [&](int64_t n) {
    if (__builtin_expect(prof_ != nullptr, 0)) {
      for (OpId oi : body.ops)
        if (m_.op(oi).kind != OpKind::Yield)
          prof_->cur[oi.v].count += (uint64_t)n;
    }
  };

  const auto replay_scalar = [&](int64_t start, int64_t count) -> int32_t {
    return vm_replay_for_body(m_, fn_idx, body, f_, skips_, vm_sc_, prof_,
                              block_cache_, iv_val, lo, start, count);
  };

  count_trips(loop_oi, trip);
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
        const double cs = chunk_reduce_64_plain(tile(p.target_tiles[k]));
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
        if (p.shadow_partial[k]) {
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
    count_ops(B);
  }
  if (B == 64 && s > 0 && s < trip && (trip - s) >= 4) {
    const int64_t nt = (trip - s) & ~int64_t{3};
    g_block_runs.fetch_add(1, std::memory_order_relaxed);
    if (run_tiles(s, nt, true)) {
      commit_lanes(nt);
      commit_deferred(nt);
      count_ops(nt);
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
      count_ops(n);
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
                                           VmScratch& sc, OpProfile* prof,
                                           OpId oi, int64_t lo, int64_t trip,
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
  return exec_block_plan_for(m, fn_idx, f, skips, sc, prof, block_plans, oi, op,
                             cp, lo, trip, B, chunk_reduce);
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
  if (n == 2) {
    c[0] += t * std::exp(x[0] - y);
    c[1] += t * std::exp(x[1] - y);
    return;
  }
  for (int64_t k = 0; k < n; ++k) c[k] += t * std::exp(x[k] - y);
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
  const double* x = ctx.in[0].data;
  const int64_t n = ctx.in[0].len;
  double r = -std::numeric_limits<double>::infinity();
  if (n > 0) r = x[0];
  for (int64_t k = 1; k < n; ++k)
    if (x[k] > r) r = x[k];
  ctx.out.data[0] = r;
}

void reduce_plain_min_fwd_kernel(KernelCtx& ctx) noexcept {
  const double* x = ctx.in[0].data;
  const int64_t n = ctx.in[0].len;
  double r = std::numeric_limits<double>::infinity();
  if (n > 0) r = x[0];
  for (int64_t k = 1; k < n; ++k)
    if (x[k] < r) r = x[k];
  ctx.out.data[0] = r;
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
// The JIT (rust/stanli_jit, lower.rs `sources`) applies the same rule to
// values of two or more elements and reads them from the pool or the data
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

namespace {
// Per op of `m`: 1 for a Const and 2 for an Arg whose output the rule above
// lets a runner fill once; 0 otherwise. Empty when there is none.
std::vector<uint8_t> fill_once_ops(const Module& m) {
  const size_t nv = m.types.size();
  std::vector<uint8_t> writers(nv, 0);
  const auto bump = [&](ValueId v, int n) {
    if (v.v < nv) writers[v.v] = (uint8_t)std::min(2, writers[v.v] + n);
  };
  for (uint32_t oi = 0; oi < (uint32_t)m.num_ops(); ++oi) {
    const Op op = m.op(OpId{oi});
    for (int k = 0; k < op.n_out; ++k) bump(m.out(op, k), 1);
  }
  for (const Region& r : m.regions)
    for (ValueId a : r.args) bump(a, 1);
  for (const Function& f : m.functions) {
    for (ValueId p : f.params) bump(p, 2);
    for (ValueId r : f.results) bump(r, 2);
  }
  // Values that share a slot with another value.
  std::vector<uint32_t> by_start;
  for (uint32_t v = 0; v < (uint32_t)nv; ++v)
    if (m.types[v].size() > 0) by_start.push_back(v);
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
  for (uint32_t oi = 0; oi < (uint32_t)m.num_ops(); ++oi) {
    const Op op = m.op(OpId{oi});
    if ((op.kind != OpKind::Const && op.kind != OpKind::Arg) || op.n_out < 1)
      continue;
    const ValueId y = m.out(op, 0);
    const int64_t len = m.types[y.v].size();
    if (len < 1 || writers[y.v] != 1 || overlaps[y.v] ||
        m.val_offset[y.v] + len > m.n_vals)
      continue;
    if (op.kind == OpKind::Const &&
        (int64_t)op.aux + len > (int64_t)m.pool.size())
      continue;
    if (skip.empty()) skip.assign(m.num_ops(), 0);
    skip[oi] = op.kind == OpKind::Const ? 1 : 2;
  }
  return skip;
}
}  // namespace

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
// execute via ColdCtx.

namespace {

enum class VmOp : uint8_t {
  Halt = 0,
  FallbackOp,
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
  ForFwdInit,
  ForFwdNext,
  ForPushTrip,
  ForRevInit,
  ForRevNext,
  WhileInit,
  WhileInc,
  // Profiling (emitted only when OpProfile is attached)
  ProfRegionStart,
  ProfEnter,
  ProfLeave,
  ProfTrips,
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

struct VmBinRule {
  uint32_t ca;  // adj offset or kNone
  uint32_t cb;  // adj offset or kNone
  uint32_t va;
  uint32_t vb;
  uint32_t vy;
  uint32_t vseed;
  uint32_t len;
  uint8_t bop;
  uint8_t law;
  uint8_t sa;  // 0 or 1
  uint8_t sb;  // 0 or 1
  uint8_t ow;
};

struct VmFmaRule {
  uint32_t ca;
  uint32_t cb;
  uint32_t cc;
  uint32_t va;
  uint32_t vb;
  uint32_t vseed;
  uint32_t len;
  uint8_t sa;
  uint8_t sb;
  uint8_t sc;
  uint8_t flags;  // bit 0: ow, bit 1: neg_p, bit 2: neg_c
};

struct VmFmaFoldRule {
  uint32_t ca, ea;  // cell & comp offset (kNone if inactive / no comp)
  uint32_t cb, eb;
  uint32_t cc, ec;
  uint32_t va, vb, vseed;
  uint32_t len;
  uint8_t sa, sb, sc;
  uint8_t flags;  // bit 0: neg_p, bit 1: neg_c
};

struct VmUnaryVRule {
  uint32_t c_dst;
  uint32_t vx;
  uint32_t vy;
  uint32_t vseed;
  uint32_t len;
  uint32_t op_aux;
  uint8_t ow;
};

struct VmDensityArg {
  uint32_t adj_off;
  uint32_t scratch_off;
  uint32_t len;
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
  const int32_t* idata;
  int64_t n_idata;
  const void* udata;
  KernelState* state;
  int64_t scratch_len;
  Desc in[6];
  Desc in_adj[6];
  Desc out;
  Desc out2;
  Desc out_adj_vec;
  const double* out_adj_ptr;
  const double* out2_adj_ptr;
  uint8_t variant;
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
  const double* bound_data = nullptr;
  bool profiled = false;

  const VmInst* code_data() const {
    return spilled ? code.data() : inline_code;
  }
};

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
  VmCompiler(const Module& m, const Function& fn, IrFrame& f, Skips skips,
             BlockPlanCache* block_plans = nullptr, bool profile = false)
      : m_(m),
        fn_(fn),
        f_(f),
        skips_(skips),
        block_plans_(block_plans),
        profile_(profile) {}

  void compile_into(VmFunc& out) {
    vm_ = &out;
    vm_->bound_data = f_.data;
    vm_->profiled = profile_;
    const size_t est =
        m_.region(fn_.body).ops.size() * (profile_ ? 3u : 1u) + 1;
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
    vm_->profiled = profile_;
    reserve_hint_ = VmFunc::kInlineCap;
    compile_op(oi, m_.op(oi));
    emit(VmOp::Halt);
  }

  void compile_region_into(const Region& r, VmFunc& out) {
    vm_ = &out;
    vm_->bound_data = f_.data;
    vm_->profiled = profile_;
    const size_t est = r.ops.size() * (profile_ ? 3u : 1u) + 1;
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
  bool val_fits_u32(ValueId v) const {
    const int64_t off = m_.val_offset[v.v];
    const int64_t len = m_.types[v.v].size();
    if (off < 0 || len < 0 || off >= (int64_t)kNone ||
        len > (int64_t)kNone - off)
      return false;
    if (has_cell(v)) {
      const uint32_t cell = fn_.val_to_adj_cell[v.v];
      const int64_t co = fn_.adj_cell_offset[cell];
      if (co < 0 || co >= (int64_t)kNone || len > (int64_t)kNone - co)
        return false;
      if (cell < fn_.comp_cell.size() && fn_.comp_cell[cell] != kNone) {
        const int64_t eo = fn_.adj_cell_offset[fn_.comp_cell[cell]];
        if (eo < 0 || eo >= (int64_t)kNone || len > (int64_t)kNone - eo)
          return false;
      }
    }
    return true;
  }
  bool vals_fit_u32(const std::vector<ValueId>& vs) const {
    for (ValueId v : vs)
      if (!val_fits_u32(v)) return false;
    return true;
  }
  bool op_fits_u32(const Op& op) const {
    for (int k = 0; k < op.n_in; ++k)
      if (!val_fits_u32(m_.in(op, k))) return false;
    for (int k = 0; k < op.n_out; ++k)
      if (!val_fits_u32(m_.out(op, k))) return false;
    return true;
  }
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
  void truncate_code(uint32_t sz) {
    if (vm_->spilled)
      vm_->code.resize(sz);
    else
      vm_->inline_len = sz;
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
    if (profile_) emit(VmOp::ProfRegionStart);
    for (OpId oi : r.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Yield) {
        yield = oi;
        return;
      }
      compile_op(oi, op);
    }
  }

  void compile_op(OpId oi, const Op& op) {
    if (profile_) {
      if ((op.kind == OpKind::Const && filled_const(oi)) ||
          (op.kind == OpKind::Arg && filled_arg(oi)))
        return;
      emit(VmOp::ProfEnter, 0, 0, oi.v);
      compile_op_body(oi, op);
      emit(VmOp::ProfLeave);
      return;
    }
    compile_op_body(oi, op);
  }

  void compile_op_body(OpId oi, const Op& op) {
    if (op.kind != OpKind::If && op.kind != OpKind::For &&
        op.kind != OpKind::While && op.kind != OpKind::Yield &&
        !op_fits_u32(op)) {
      emit_fallback(oi);
      return;
    }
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
          emit(VmOp::Extract2D, t.layout, (uint16_t)t.dims[1], voff(y), voff(x),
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
        if (len == 1)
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
          if (total >= (int64_t)kNone) {
            emit_fallback(oi);
            return;
          }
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
        if (off >= (int64_t)kNone || lk < 0 || lk > (int64_t)kNone - off) {
          vm_->density_args.resize(first_arg);
          emit_fallback(oi);
          return;
        }
        if (mode.is_active(k) && ((site.adjoint_mask >> k) & 1u) &&
            has_cell(orig)) {
          vm_->density_args.push_back(
              {coff(orig), (uint32_t)off, (uint32_t)lk});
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
    if (site.dyn_lengths) {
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
    kc.idata = site.idata.empty() ? nullptr : site.idata.data();
    kc.n_idata = (int64_t)site.idata.size();
    kc.udata = site.udata.get();
    kc.state = f_.states ? f_.states[op.aux] : nullptr;
    kc.scratch_len = site.scratch_len;
    kc.variant = site.variant;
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
    if (site.opcode == STANLI_JIT_SITE_NOEXCEPT) {
      emit(backward ? VmOp::CallKernelNoexceptBwd : VmOp::CallKernelNoexceptFwd,
           0, 0, idx);
    } else {
      emit(backward ? VmOp::CallKernelBwd : VmOp::CallKernelFwd, 0, 0, idx);
    }
  }

  void compile_if(OpId oi, const Op& op) {
    if (!op_fits_u32(op)) {
      emit_fallback(oi);
      return;
    }
    const Region& rt = m_.region(op, 0);
    const Region& re = m_.region(op, 1);
    const uint32_t jz_pc = emit(VmOp::JumpIfZero, 0, 0, voff(m_.in(op, 0)), 0);
    OpId yt;
    compile_region(rt, yt);
    if (op.n_out > 0) {
      if (!yt.valid() || m_.op(yt).n_in != op.n_out ||
          !op_fits_u32(m_.op(yt))) {
        truncate_code(jz_pc);
        emit_fallback(oi);
        return;
      }
      const Op yto = m_.op(yt);
      emit_assign(&m_.operands[yto.first_in], &m_.operands[op.first_out],
                  op.n_out, false);
    }
    if (op.law & kIfPushBit) emit(VmOp::TapePushBitConst, 1);
    const bool has_else = !re.ops.empty() || (op.law & kIfPushBit);
    uint32_t jmp_pc = kNone;
    if (has_else) jmp_pc = emit(VmOp::Jump, 0, 0, 0);
    inst_at(jz_pc).b = code_size();
    if (has_else) {
      OpId ye;
      compile_region(re, ye);
      if (op.n_out > 0) {
        if (!ye.valid() || m_.op(ye).n_in != op.n_out ||
            !op_fits_u32(m_.op(ye))) {
          truncate_code(jz_pc);
          emit_fallback(oi);
          return;
        }
        const Op yeo = m_.op(ye);
        emit_assign(&m_.operands[yeo.first_in], &m_.operands[op.first_out],
                    op.n_out, false);
      }
      if (op.law & kIfPushBit) emit(VmOp::TapePushBitConst, 0);
      inst_at(jmp_pc).a = code_size();
    }
  }

  void compile_for(OpId oi, const Op& op) {
    const Region& body = m_.region(op, 0);
    if (!op_fits_u32(op) || !vals_fit_u32(body.args)) {
      emit_fallback(oi);
      return;
    }
    if (op.law & kForReverse) {
      if (profile_) emit(VmOp::ProfTrips, 0, 0, oi.v, voff(m_.in(op, 0)));
      const uint32_t init_pc =
          emit(VmOp::ForRevInit, 0, 0, voff(m_.in(op, 0)), 0, kNone);
      const uint32_t body_pc = code_size();
      OpId y;
      compile_region(body, y);
      emit(VmOp::ForRevNext, 0, 0, body_pc);
      inst_at(init_pc).b = code_size();
      return;
    }
    const uint32_t start_pc = code_size();
    uint32_t blk_pc = kNone;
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
        blk_pc = emit(VmOp::ForBlockCheck, min_trip, 0, voff(m_.in(op, 0)),
                      voff(m_.in(op, 1)), oi.v, 0);
      } else if (op.law & kForChunkReduce) {
        emit_fallback(oi);
        return;
      }
    }
    if (profile_)
      emit(VmOp::ProfTrips, 1, 0, oi.v, voff(m_.in(op, 0)), voff(m_.in(op, 1)));
    const size_t n_carried = body.args.size() - 1;
    const ValueId* carried = body.args.data() + 1;
    if (n_carried > 0)
      emit_assign(&m_.operands[op.first_in + 2], carried, n_carried, false);
    const uint8_t push_trip = (op.law & kLoopPushTrip) ? 1 : 0;
    const uint32_t init_pc =
        emit(VmOp::ForFwdInit, push_trip, 0, voff(m_.in(op, 0)),
             voff(m_.in(op, 1)), voff(body.args[0]), 0);
    const uint32_t body_pc = code_size();
    OpId y;
    compile_region(body, y);
    if (n_carried > 0) {
      if (!y.valid() || (size_t)m_.op(y).n_in != n_carried ||
          !op_fits_u32(m_.op(y))) {
        truncate_code(start_pc);
        emit_fallback(oi);
        return;
      }
      const Op yo = m_.op(y);
      emit_assign(&m_.operands[yo.first_in], carried, n_carried, true);
    }
    emit(VmOp::ForFwdNext, push_trip, 0, voff(body.args[0]), body_pc);
    inst_at(init_pc).d = code_size();
    if (n_carried > 0)
      emit_assign(carried, &m_.operands[op.first_out], n_carried, false);
    if (push_trip) emit(VmOp::ForPushTrip);
    if (blk_pc != kNone) inst_at(blk_pc).d = code_size();
  }

  void compile_while(OpId oi, const Op& op) {
    const Region& before = m_.region(op, 0);
    const Region& after = m_.region(op, 1);
    if (!op_fits_u32(op) || !vals_fit_u32(before.args) ||
        !vals_fit_u32(after.args)) {
      emit_fallback(oi);
      return;
    }
    const uint32_t start_pc = code_size();
    if (!before.args.empty())
      emit_assign(&m_.operands[op.first_in], before.args.data(),
                  before.args.size(), false);
    const bool push_trip = (op.law & kLoopPushTrip) != 0;
    const bool track_trip = push_trip || profile_;
    if (track_trip) emit(VmOp::WhileInit);
    const uint32_t before_pc = code_size();
    OpId yb;
    compile_region(before, yb);
    if (!yb.valid() || m_.op(yb).n_in < 1 || !op_fits_u32(m_.op(yb))) {
      truncate_code(start_pc);
      emit_fallback(oi);
      return;
    }
    const Op ybo = m_.op(yb);
    if ((size_t)(ybo.n_in - 1) != after.args.size() ||
        (size_t)(ybo.n_in - 1) != op.n_out) {
      truncate_code(start_pc);
      emit_fallback(oi);
      return;
    }
    const uint32_t exit_jmp =
        emit(VmOp::JumpIfZero, 0, 0, voff(m_.in(ybo, 0)), 0);
    if (!after.args.empty())
      emit_assign(&m_.operands[ybo.first_in + 1], after.args.data(),
                  after.args.size(), false);
    OpId ya;
    compile_region(after, ya);
    if (!ya.valid() || (size_t)m_.op(ya).n_in != before.args.size() ||
        !op_fits_u32(m_.op(ya))) {
      truncate_code(start_pc);
      emit_fallback(oi);
      return;
    }
    if (!before.args.empty()) {
      const Op yao = m_.op(ya);
      emit_assign(&m_.operands[yao.first_in], before.args.data(),
                  before.args.size(), true);
    }
    if (track_trip) emit(VmOp::WhileInc);
    emit(VmOp::Jump, 0, 0, before_pc);
    inst_at(exit_jmp).b = code_size();
    if (op.n_out > 0)
      emit_assign(&m_.operands[ybo.first_in + 1], &m_.operands[op.first_out],
                  op.n_out, false);
    if (profile_) emit(VmOp::ProfTrips, 2, 0, oi.v, push_trip ? 0u : 1u);
    if (push_trip) emit(VmOp::ForPushTrip);
  }

  const Module& m_;
  const Function& fn_;
  IrFrame& f_;
  Skips skips_;
  BlockPlanCache* block_plans_ = nullptr;
  bool profile_ = false;
  size_t reserve_hint_ = 0;
  VmFunc* vm_ = nullptr;
};

struct VmLoopFrame {
  int64_t cur;
  int64_t end;
  int64_t trip;
};

struct VmProfFrame {
  uint32_t oi;
  uint64_t t0;
  uint64_t kid_ticks;
  int64_t at[4];
  int64_t kid[4];
};

struct VmScratch {
  std::vector<VmLoopFrame> loop_overflow;
  std::vector<double> par_buf;
  std::vector<VmProfFrame> prof_stack;
};

[[gnu::noinline]] void vm_prof_enter(VmScratch& sc, OpProfile* prof,
                                     uint32_t oi, const TapeArena& t) {
  VmProfFrame pf{};
  pf.oi = oi;
  pf.t0 = prof->last;
  pf.at[0] = t.f64_top;
  pf.at[1] = t.f64_cursor;
  pf.at[2] = t.bit_top + t.trip_top;
  pf.at[3] = t.bit_cursor + t.trip_cursor;
  sc.prof_stack.push_back(pf);
}

[[gnu::noinline]] void vm_prof_leave(VmScratch& sc, OpProfile* prof,
                                     const TapeArena& t) {
  const VmProfFrame pf = sc.prof_stack.back();
  sc.prof_stack.pop_back();
  const uint64_t t1 = profile_ticks();
  prof->last = t1;
  const uint64_t d = t1 - pf.t0;
  OpStat& s = prof->cur[pf.oi];
  s.count += 1;
  s.ticks += d;
  s.self += d - std::min(d, pf.kid_ticks);
  const int64_t now[4] = {t.f64_top, t.f64_cursor, t.bit_top + t.trip_top,
                          t.bit_cursor + t.trip_cursor};
  int64_t self[4];
  VmProfFrame* up = sc.prof_stack.empty() ? nullptr : &sc.prof_stack.back();
  for (int k = 0; k < 4; ++k) {
    const int64_t incl = now[k] - pf.at[k];
    self[k] = incl - pf.kid[k];
    if (up) up->kid[k] += incl;
  }
  if (up) up->kid_ticks += d;
  if (self[0] > 0)
    s.push_f64 += self[0];
  else
    s.pop_f64 -= self[0];
  if (self[2] > 0)
    s.push_ctl += self[2];
  else
    s.pop_ctl -= self[2];
  s.pop_f64 -= self[1];
  s.pop_ctl -= self[3];
}

[[gnu::noinline]] void vm_prof_unwind(VmScratch& sc, OpProfile* prof,
                                      const TapeArena& t) {
  while (!sc.prof_stack.empty()) vm_prof_leave(sc, prof, t);
}

[[gnu::noinline]] int32_t vm_run_fallback(const Module& m, uint32_t fn_idx,
                                          IrFrame& f, Skips skips,
                                          VmScratch& sc, OpProfile* prof,
                                          BlockPlanCache* block_plans,
                                          uint32_t op_id) {
  return ColdCtx{m,    m.functions[fn_idx], fn_idx, f, skips, &sc,
                 prof, block_plans}
      .exec_fallback_op(OpId{op_id});
}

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

[[gnu::noinline]] void vm_vunary_disjoint(double* __restrict yv,
                                          const double* __restrict xv,
                                          uint32_t len, UnaryOp uop,
                                          uint32_t uaux) {
  switch (uop) {
    case UnaryOp::Neg:
      for (uint32_t n = 0; n < len; ++n) yv[n] = -xv[n];
      break;
    case UnaryOp::Exp:
#if defined(__wasm_simd128__)
      if (len >= 4) {
        stanli::block_math::block_exp(xv, yv, (int)len);
        break;
      }
#endif
      for (uint32_t n = 0; n < len; ++n) yv[n] = std::exp(xv[n]);
      break;
    case UnaryOp::Log:
#if defined(__wasm_simd128__)
      if (len >= 4) {
        stanli::block_math::block_log(xv, yv, (int)len);
        break;
      }
#endif
      for (uint32_t n = 0; n < len; ++n) yv[n] = std::log(xv[n]);
      break;
    case UnaryOp::InvLogit:
      if (len >= 4) {
        stanli::block_math::block_inv_logit(xv, yv, (int)len);
        break;
      }
      for (uint32_t n = 0; n < len; ++n) yv[n] = stan::math::inv_logit(xv[n]);
      break;
    case UnaryOp::Log1pExp:
      if (len >= 4) {
        stanli::block_math::block_log1p_exp(xv, yv, (int)len);
        break;
      }
      for (uint32_t n = 0; n < len; ++n) yv[n] = stan::math::log1p_exp(xv[n]);
      break;
    case UnaryOp::Sqrt:
      for (uint32_t n = 0; n < len; ++n) yv[n] = std::sqrt(xv[n]);
      break;
    case UnaryOp::Square:
      for (uint32_t n = 0; n < len; ++n) yv[n] = xv[n] * xv[n];
      break;
    case UnaryOp::Inv:
      for (uint32_t n = 0; n < len; ++n) yv[n] = 1.0 / xv[n];
      break;
    default:
      for (uint32_t n = 0; n < len; ++n) yv[n] = unary_value(uop, uaux, xv[n]);
      break;
  }
}

[[gnu::noinline]] void vm_vunary_alias(double* yv, const double* xv,
                                       uint32_t len, UnaryOp uop,
                                       uint32_t uaux) {
  for (uint32_t n = 0; n < len; ++n) yv[n] = unary_value(uop, uaux, xv[n]);
}

[[gnu::noinline]] void vm_vadd_disjoint(double* __restrict yv,
                                        const double* __restrict av,
                                        const double* __restrict bv,
                                        uint32_t len, uint8_t flags) {
  if (flags == 3) {
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] + bv[n];
  } else if (flags == 2) {
    const double b0 = bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] + b0;
  } else if (flags == 1) {
    const double a0 = av[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = a0 + bv[n];
  } else {
    const double r = av[0] + bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = r;
  }
}

[[gnu::noinline]] void vm_vadd_alias(double* yv, const double* av,
                                     const double* bv, uint32_t len,
                                     uint8_t flags) {
  const uint32_t sa = (flags >> 1) & 1u, sb = flags & 1u;
  for (uint32_t n = 0; n < len; ++n) yv[n] = av[n * sa] + bv[n * sb];
}

[[gnu::noinline]] void vm_vsub_disjoint(double* __restrict yv,
                                        const double* __restrict av,
                                        const double* __restrict bv,
                                        uint32_t len, uint8_t flags) {
  if (flags == 3) {
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] - bv[n];
  } else if (flags == 2) {
    const double b0 = bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] - b0;
  } else if (flags == 1) {
    const double a0 = av[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = a0 - bv[n];
  } else {
    const double r = av[0] - bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = r;
  }
}

[[gnu::noinline]] void vm_vsub_alias(double* yv, const double* av,
                                     const double* bv, uint32_t len,
                                     uint8_t flags) {
  const uint32_t sa = (flags >> 1) & 1u, sb = flags & 1u;
  for (uint32_t n = 0; n < len; ++n) yv[n] = av[n * sa] - bv[n * sb];
}

[[gnu::noinline]] void vm_vmul_disjoint(double* __restrict yv,
                                        const double* __restrict av,
                                        const double* __restrict bv,
                                        uint32_t len, uint8_t flags) {
  if (flags == 3) {
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] * bv[n];
  } else if (flags == 2) {
    const double b0 = bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] * b0;
  } else if (flags == 1) {
    const double a0 = av[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = a0 * bv[n];
  } else {
    const double r = av[0] * bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = r;
  }
}

[[gnu::noinline]] void vm_vmul_alias(double* yv, const double* av,
                                     const double* bv, uint32_t len,
                                     uint8_t flags) {
  const uint32_t sa = (flags >> 1) & 1u, sb = flags & 1u;
  for (uint32_t n = 0; n < len; ++n) yv[n] = av[n * sa] * bv[n * sb];
}

[[gnu::noinline]] void vm_vdiv_disjoint(double* __restrict yv,
                                        const double* __restrict av,
                                        const double* __restrict bv,
                                        uint32_t len, uint8_t flags) {
  if (flags == 3) {
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] / bv[n];
  } else if (flags == 2) {
    const double b0 = bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] / b0;
  } else if (flags == 1) {
    const double a0 = av[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = a0 / bv[n];
  } else {
    const double r = av[0] / bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = r;
  }
}

[[gnu::noinline]] void vm_vdiv_alias(double* yv, const double* av,
                                     const double* bv, uint32_t len,
                                     uint8_t flags) {
  const uint32_t sa = (flags >> 1) & 1u, sb = flags & 1u;
  for (uint32_t n = 0; n < len; ++n) yv[n] = av[n * sa] / bv[n * sb];
}

[[gnu::noinline]] void vm_vfma_disjoint(double* __restrict yv,
                                        const double* __restrict ap,
                                        const double* __restrict bp,
                                        const double* __restrict cp,
                                        uint32_t len, uint8_t flags,
                                        uint16_t strides) {
  const bool contracted = (flags & kFmaContracted) != 0;
  const bool neg_p = contracted && (flags & kFmaNegProduct);
  const bool neg_c = contracted && (flags & kFmaNegAddend);
  if (contracted && !neg_p && !neg_c) {
    switch (strides) {
      case 0b011: {
        const double a0 = ap[0];
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(a0, bp[n], cp[n]);
        return;
      }
      case 0b010: {
        const double a0 = ap[0], c0 = cp[0];
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(a0, bp[n], c0);
        return;
      }
      case 0b101: {
        const double b0 = bp[0];
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(ap[n], b0, cp[n]);
        return;
      }
      case 0b100: {
        const double b0 = bp[0], c0 = cp[0];
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(ap[n], b0, c0);
        return;
      }
      case 0b111: {
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(ap[n], bp[n], cp[n]);
        return;
      }
      case 0b110: {
        const double c0 = cp[0];
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(ap[n], bp[n], c0);
        return;
      }
      default:
        break;
    }
  }
  const uint32_t sa = (strides >> 2) & 1u, sb = (strides >> 1) & 1u,
                 sc = strides & 1u;
  for (uint32_t n = 0; n < len; ++n) {
    double av = ap[n * sa], bv = bp[n * sb], cv = cp[n * sc];
    if (neg_p) av = -av;
    if (neg_c) cv = -cv;
    yv[n] = contracted ? contracted_fma(av, bv, cv) : std::fma(av, bv, cv);
  }
}

[[gnu::noinline]] void vm_vfma_alias(double* yv, const double* ap,
                                     const double* bp, const double* cp,
                                     uint32_t len, uint8_t flags,
                                     uint16_t strides) {
  const bool contracted = (flags & kFmaContracted) != 0;
  const bool neg_p = contracted && (flags & kFmaNegProduct);
  const bool neg_c = contracted && (flags & kFmaNegAddend);
  const uint32_t sa = (strides >> 2) & 1u, sb = (strides >> 1) & 1u,
                 sc = strides & 1u;
  for (uint32_t n = 0; n < len; ++n) {
    double av = ap[n * sa], bv = bp[n * sb], cv = cp[n * sc];
    if (neg_p) av = -av;
    if (neg_c) cv = -cv;
    yv[n] = contracted ? contracted_fma(av, bv, cv) : std::fma(av, bv, cv);
  }
}

[[gnu::noinline]] void vm_adj_fma_fold(const VmFmaFoldRule& r,
                                       const double* __restrict vals,
                                       double* __restrict adj) {
  const double* const sv = vals + r.vseed;
  const uint32_t len = r.len;
  const bool neg_p = (r.flags & 1u) != 0;
  const bool neg_c = (r.flags & 2u) != 0;

  if (r.ca != kNone) {
    const double* const bv = vals + r.vb;
    double* const c = adj + r.ca;
    double* const e = r.ea != kNone ? (adj + r.ea) : nullptr;
    if (r.sa == 0) {
      double c0 = c[0];
      if (e) {
        double e0 = e[0];
        if (r.sb) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 + sv[n] * bv[n], e0);
          } else {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 - sv[n] * bv[n], e0);
          }
        } else {
          const double b0 = bv[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 + sv[n] * b0, e0);
          } else {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 - sv[n] * b0, e0);
          }
        }
        e[0] = e0;
      } else {
        if (r.sb) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 + sv[n] * bv[n];
          } else {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 - sv[n] * bv[n];
          }
        } else {
          const double b0 = bv[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 + sv[n] * b0;
          } else {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 - sv[n] * b0;
          }
        }
      }
      c[0] = c0;
    } else {
      if (e) {
        if (r.sb) {
          for (uint32_t n = 0; n < len; ++n) {
            const double p = sv[n] * bv[n];
            fold_add(c[n], neg_p ? -0.0 - p : -0.0 + p, e[n]);
          }
        } else {
          const double b0 = bv[0];
          for (uint32_t n = 0; n < len; ++n) {
            const double p = sv[n] * b0;
            fold_add(c[n], neg_p ? -0.0 - p : -0.0 + p, e[n]);
          }
        }
      } else {
        if (r.sb) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 + sv[n] * bv[n];
          } else {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 - sv[n] * bv[n];
          }
        } else {
          const double b0 = bv[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 + sv[n] * b0;
          } else {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 - sv[n] * b0;
          }
        }
      }
    }
  }

  if (r.cb != kNone) {
    const double* const av = vals + r.va;
    double* const c = adj + r.cb;
    double* const e = r.eb != kNone ? (adj + r.eb) : nullptr;
    if (r.sb == 0) {
      double c0 = c[0];
      if (e) {
        double e0 = e[0];
        if (r.sa) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 + sv[n] * av[n], e0);
          } else {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 - sv[n] * av[n], e0);
          }
        } else {
          const double a0 = av[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 + sv[n] * a0, e0);
          } else {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 - sv[n] * a0, e0);
          }
        }
        e[0] = e0;
      } else {
        if (r.sa) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 + sv[n] * av[n];
          } else {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 - sv[n] * av[n];
          }
        } else {
          const double a0 = av[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 + sv[n] * a0;
          } else {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 - sv[n] * a0;
          }
        }
      }
      c[0] = c0;
    } else {
      if (e) {
        if (r.sa) {
          for (uint32_t n = 0; n < len; ++n) {
            const double p = sv[n] * av[n];
            fold_add(c[n], neg_p ? -0.0 - p : -0.0 + p, e[n]);
          }
        } else {
          const double a0 = av[0];
          for (uint32_t n = 0; n < len; ++n) {
            const double p = sv[n] * a0;
            fold_add(c[n], neg_p ? -0.0 - p : -0.0 + p, e[n]);
          }
        }
      } else {
        if (r.sa) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 + sv[n] * av[n];
          } else {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 - sv[n] * av[n];
          }
        } else {
          const double a0 = av[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 + sv[n] * a0;
          } else {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 - sv[n] * a0;
          }
        }
      }
    }
  }

  if (r.cc != kNone) {
    double* const c = adj + r.cc;
    double* const e = r.ec != kNone ? (adj + r.ec) : nullptr;
    if (r.sc == 0) {
      double c0 = c[0];
      if (e) {
        double e0 = e[0];
        if (!neg_c) {
          for (uint32_t n = 0; n < len; ++n) fold_add(c0, -0.0 + sv[n], e0);
        } else {
          for (uint32_t n = 0; n < len; ++n) fold_add(c0, -0.0 - sv[n], e0);
        }
        e[0] = e0;
      } else {
        if (!neg_c) {
          for (uint32_t n = 0; n < len; ++n) c0 += -0.0 + sv[n];
        } else {
          for (uint32_t n = 0; n < len; ++n) c0 += -0.0 - sv[n];
        }
      }
      c[0] = c0;
    } else {
      if (e) {
        if (!neg_c) {
          for (uint32_t n = 0; n < len; ++n) fold_add(c[n], -0.0 + sv[n], e[n]);
        } else {
          for (uint32_t n = 0; n < len; ++n) fold_add(c[n], -0.0 - sv[n], e[n]);
        }
      } else {
        if (!neg_c) {
          for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 + sv[n];
        } else {
          for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 - sv[n];
        }
      }
    }
  }
}

[[gnu::noinline]] void vm_adj_bin_gen(const VmBinRule& r,
                                      const double* __restrict vals,
                                      double* __restrict adj) {
  double* const ca = r.ca != kNone ? (adj + r.ca) : nullptr;
  double* const cb = r.cb != kNone ? (adj + r.cb) : nullptr;
  const double* const av = vals + r.va;
  const double* const bv = vals + r.vb;
  const double* const yv = vals + r.vy;
  const double* const sv = vals + r.vseed;
  const BinaryOp bop = (BinaryOp)r.bop;
  if (r.ow) {
    for (uint32_t n = 0; n < r.len; ++n) {
      const uint32_t ia = n * r.sa, ib = n * r.sb;
      double ra = 0.0, rb = 0.0;
      switch (bop) {
        case BinaryOp::Add:
          ra = sv[n];
          rb = sv[n];
          break;
        case BinaryOp::Sub:
          ra = sv[n];
          rb = -sv[n];
          break;
        case BinaryOp::Mul:
          ra = sv[n] * bv[ib];
          rb = sv[n] * av[ia];
          break;
        default:
          binary_pullback(bop, r.law, av[ia], bv[ib], yv[n], sv[n], ra, rb);
          break;
      }
      if (ca) ca[ia] = ra;
      if (cb) cb[ib] = rb;
    }
  } else {
    double sink_a = 0.0, sink_b = 0.0;
    switch (bop) {
      case BinaryOp::Add:
        for (uint32_t n = 0; n < r.len; ++n) {
          if (ca) ca[n * r.sa] += sv[n];
          if (cb) cb[n * r.sb] += sv[n];
        }
        break;
      case BinaryOp::Sub:
        for (uint32_t n = 0; n < r.len; ++n) {
          if (ca) ca[n * r.sa] += sv[n];
          if (cb) cb[n * r.sb] -= sv[n];
        }
        break;
      case BinaryOp::Mul:
        for (uint32_t n = 0; n < r.len; ++n) {
          const uint32_t ia = n * r.sa, ib = n * r.sb;
          if (ca) ca[ia] += sv[n] * bv[ib];
          if (cb) cb[ib] += sv[n] * av[ia];
        }
        break;
      default:
        for (uint32_t n = 0; n < r.len; ++n) {
          const uint32_t ia = n * r.sa, ib = n * r.sb;
          double& ra = ca ? ca[ia] : sink_a;
          double& rb = cb ? cb[ib] : sink_b;
          binary_pullback(bop, r.law, av[ia], bv[ib], yv[n], sv[n], ra, rb);
        }
        break;
    }
  }
}

[[gnu::noinline]] void vm_adj_fma_rule(const VmFmaRule& r,
                                       const double* __restrict vals,
                                       double* __restrict adj) {
  double* const ca = r.ca != kNone ? (adj + r.ca) : nullptr;
  double* const cb = r.cb != kNone ? (adj + r.cb) : nullptr;
  double* const cc = r.cc != kNone ? (adj + r.cc) : nullptr;
  const double* const av = vals + r.va;
  const double* const bv = vals + r.vb;
  const double* const sv = vals + r.vseed;
  const bool ow = (r.flags & 1u) != 0;
  const bool neg_p = (r.flags & 2u) != 0;
  const bool neg_c = (r.flags & 4u) != 0;
  for (uint32_t n = 0; n < r.len; ++n) {
    const double t = sv[n];
    const uint32_t ia = n * r.sa, ib = n * r.sb, ic = n * r.sc;
    if (ow) {
      if (neg_p) {
        if (ca) ca[ia] = -(t * bv[ib]);
        if (cb) cb[ib] = -(t * av[ia]);
      } else {
        if (ca) ca[ia] = t * bv[ib];
        if (cb) cb[ib] = t * av[ia];
      }
      if (cc) cc[ic] = neg_c ? -t : t;
    } else {
      if (neg_p) {
        if (ca) ca[ia] -= t * bv[ib];
        if (cb) cb[ib] -= t * av[ia];
      } else {
        if (ca) ca[ia] += t * bv[ib];
        if (cb) cb[ib] += t * av[ia];
      }
      if (cc) {
        if (neg_c)
          cc[ic] -= t;
        else
          cc[ic] += t;
      }
    }
  }
}

[[gnu::noinline]] void vm_adj_unary_v(const VmUnaryVRule& r,
                                      const double* __restrict vals,
                                      double* __restrict adj) {
  double* const c = adj + r.c_dst;
  const double* const xv = vals + r.vx;
  const double* const yv = vals + r.vy;
  const double* const sv = vals + r.vseed;
  const UnaryOp uop = (UnaryOp)(r.op_aux & 0xFFFFu);
  const uint32_t uaux = r.op_aux >> 16;
  if (r.ow) {
    for (uint32_t n = 0; n < r.len; ++n) {
      double acc = 0.0;
      unary_pullback(uop, uaux, xv[n], yv[n], sv[n], acc);
      c[n] = acc;
    }
  } else {
    for (uint32_t n = 0; n < r.len; ++n)
      unary_pullback(uop, uaux, xv[n], yv[n], sv[n], c[n]);
  }
}

[[gnu::noinline]] void vm_density_bwd(const VmDensityBwd& d,
                                      const VmDensityArg* args, TapeArena& tape,
                                      double* __restrict adj) {
  int64_t& pos = d.is_read ? tape.f64_cursor : tape.f64_top;
  if (pos < d.scratch_len + 1) [[unlikely]]
    throw std::logic_error("StanLIR: scratch underflow");
  const int64_t pad = (int64_t)tape.f64[pos - 1];
  const double* const scratch = tape.f64 + (pos - 1 - d.scratch_len);
  pos -= d.scratch_len + 1 + pad;
  if (scratch[d.scratch_len - 1] == 0.0) {
    if (d.ow) {
      for (uint32_t k = 0; k < d.n_args; ++k) {
        const VmDensityArg& a = args[k];
        std::fill_n(adj + a.adj_off, a.len, 0.0);
      }
    }
    return;
  }
  const double seed = d.out_adj_off != kNone ? adj[d.out_adj_off] : 0.0;
  if (d.ow) {
    for (uint32_t k = 0; k < d.n_args; ++k) {
      const VmDensityArg& a = args[k];
      double* const c = adj + a.adj_off;
      const double* const s = scratch + a.scratch_off;
      for (uint32_t i = 0; i < a.len; ++i) c[i] = seed * s[i];
    }
  } else {
    for (uint32_t k = 0; k < d.n_args; ++k) {
      const VmDensityArg& a = args[k];
      double* const c = adj + a.adj_off;
      const double* const s = scratch + a.scratch_off;
      for (uint32_t i = 0; i < a.len; ++i) c[i] += seed * s[i];
    }
  }
}

[[gnu::noinline]] int32_t vm_call_kernel_fwd(const VmKernelCall& kc,
                                             IrFrame& f) {
  KernelCtx& ctx = *kc.ctx;
  ctx.variant = kc.variant;
  ctx.idata = kc.idata;
  ctx.n_idata = kc.n_idata;
  ctx.udata = kc.udata;
  ctx.eval_state = f.eval_state;
  ctx.unit_seed = kc.unit_seed;
  ctx.state = kc.state;
  ctx.dyn_lengths = 0;
  ctx.dyn_extent_in = -1;
  ctx.dyn_capacity = 0;
  ctx.n_in = kc.n_in;
  for (uint8_t k = 0; k < kc.n_in; ++k) ctx.in[k] = kc.in[k];
  ctx.out = kc.out;
  ctx.out2 = kc.out2;
  ctx.out_adj = 0.0;
  ctx.out_adj_vec = Desc{nullptr, 0};
  ctx.out2_adj = 0.0;
  TapeArena& tape = f.tape;
  const int64_t len = kc.scratch_len;
  const int64_t saved_top = tape.f64_top;
  int64_t pad = 0;
  if (len > 0) {
    pad =
        (kScratchAlignment - saved_top % kScratchAlignment) % kScratchAlignment;
    tape.reserve_f64(saved_top + pad + len + 1);
    ctx.scratch = tape.f64 + saved_top + pad;
  } else {
    ctx.scratch = nullptr;
  }
  if (stanli_ir_call(&ctx, kc.fn, &f) != 0) return 1;
  if (len > 0) {
    if (kc.save_or_read) {
      tape.f64[saved_top + pad + len] = (double)pad;
      tape.f64_top = saved_top + pad + len + 1;
    } else {
      tape.f64_top = saved_top;
    }
  }
  return 0;
}

[[gnu::noinline]] int32_t vm_call_kernel_bwd(const VmKernelCall& kc,
                                             IrFrame& f) {
  KernelCtx& ctx = *kc.ctx;
  ctx.variant = kc.variant;
  ctx.idata = kc.idata;
  ctx.n_idata = kc.n_idata;
  ctx.udata = kc.udata;
  ctx.eval_state = f.eval_state;
  ctx.unit_seed = kc.unit_seed;
  ctx.state = kc.state;
  ctx.dyn_lengths = 0;
  ctx.dyn_extent_in = -1;
  ctx.dyn_capacity = 0;
  ctx.n_in = kc.n_in;
  for (uint8_t k = 0; k < kc.n_in; ++k) {
    ctx.in[k] = kc.in[k];
    ctx.in_adj[k] = kc.in_adj[k];
  }
  ctx.out = kc.out;
  ctx.out_adj_vec = kc.out_adj_vec;
  ctx.out_adj = kc.out_adj_ptr ? *kc.out_adj_ptr : 0.0;
  ctx.out2 = kc.out2;
  ctx.out2_adj = kc.out2_adj_ptr ? *kc.out2_adj_ptr : 0.0;
  TapeArena& tape = f.tape;
  const int64_t len = kc.scratch_len;
  if (len > 0) {
    int64_t& pos = kc.save_or_read ? tape.f64_cursor : tape.f64_top;
    if (pos < len + 1) [[unlikely]]
      throw std::logic_error("StanLIR: scratch underflow");
    const int64_t pad = (int64_t)tape.f64[pos - 1];
    ctx.scratch = tape.f64 + (pos - 1 - len);
    pos -= len + 1 + pad;
  } else {
    ctx.scratch = nullptr;
  }
  return stanli_ir_call(&ctx, kc.fn, &f);
}

int32_t exec_vm(const VmFunc& vm, const Module& m, uint32_t fn_idx, IrFrame& f,
                Skips skips, VmScratch& sc, OpProfile* prof = nullptr,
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
  static const void* const dispatch_table[(size_t)VmOp::Count_] = {
      &&L_Halt,
      &&L_FallbackOp,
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
      &&L_ForFwdInit,
      &&L_ForFwdNext,
      &&L_ForPushTrip,
      &&L_ForRevInit,
      &&L_ForRevNext,
      &&L_WhileInit,
      &&L_WhileInc,
      &&L_ProfRegionStart,
      &&L_ProfEnter,
      &&L_ProfLeave,
      &&L_ProfTrips};
#define VM_DISPATCH() goto* dispatch_table[code[pc].op]
#define VM_CASE(name) \
  L_##name : {        \
    const VmInst& ins = code[pc++];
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
  if (vm_run_fallback(m, fn_idx, f, skips, sc, prof, block_plans, ins.a) != 0)
    return 1;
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
  vals[ins.a] = std::exp(vals[ins.b]);
  VM_NEXT()

  VM_CASE(SLog)
  vals[ins.a] = std::log(vals[ins.b]);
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
  vals[ins.a] = stan::math::lgamma(vals[ins.b]);
  VM_NEXT()

  VM_CASE(SLog1p)
  vals[ins.a] = ins.aux == kLog1pChecked ? stan::math::log1p(vals[ins.b])
                                         : std::log1p(vals[ins.b]);
  VM_NEXT()

  VM_CASE(SLog1m)
  vals[ins.a] = stan::math::log1m(vals[ins.b]);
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
  vals[ins.a] = std::pow(vals[ins.b], vals[ins.c]);
  VM_NEXT()

  VM_CASE(SBinGen)
  vals[ins.a] = binary_value((BinaryOp)ins.flags, vals[ins.b], vals[ins.c]);
  VM_NEXT()

  VM_CASE(VAdd)
  if (ins.flags & 4u)
    vm_vadd_alias(vals + ins.a, vals + ins.b, vals + ins.c, ins.d,
                  ins.flags & 3u);
  else
    vm_vadd_disjoint(vals + ins.a, vals + ins.b, vals + ins.c, ins.d,
                     ins.flags);
  VM_NEXT()

  VM_CASE(VSub)
  if (ins.flags & 4u)
    vm_vsub_alias(vals + ins.a, vals + ins.b, vals + ins.c, ins.d,
                  ins.flags & 3u);
  else
    vm_vsub_disjoint(vals + ins.a, vals + ins.b, vals + ins.c, ins.d,
                     ins.flags);
  VM_NEXT()

  VM_CASE(VMul)
  if (ins.flags & 4u)
    vm_vmul_alias(vals + ins.a, vals + ins.b, vals + ins.c, ins.d,
                  ins.flags & 3u);
  else
    vm_vmul_disjoint(vals + ins.a, vals + ins.b, vals + ins.c, ins.d,
                     ins.flags);
  VM_NEXT()

  VM_CASE(VDiv)
  if (ins.flags & 4u)
    vm_vdiv_alias(vals + ins.a, vals + ins.b, vals + ins.c, ins.d,
                  ins.flags & 3u);
  else
    vm_vdiv_disjoint(vals + ins.a, vals + ins.b, vals + ins.c, ins.d,
                     ins.flags);
  VM_NEXT()

  VM_CASE(VBinGen) {
    double* const yv = vals + ins.a;
    const double* const av = vals + ins.b;
    const double* const bv = vals + ins.c;
    const uint32_t len = ins.d;
    const BinaryOp bop = (BinaryOp)ins.flags;
    const uint32_t sa = (ins.aux >> 1) & 1u, sb = ins.aux & 1u;
    for (uint32_t n = 0; n < len; ++n)
      yv[n] = binary_value(bop, av[n * sa], bv[n * sb]);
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
    int64_t flat;
    if (ins.flags == 0) {
      const int64_t i0 = vm_checked_index(vals[ins.c], d0);
      const int64_t i1 = vm_checked_index(vals[ins.d], d1);
      flat = i0 + i1 * d0;
    } else {
      const int64_t i1 = vm_checked_index(vals[ins.d], d1);
      const int64_t i0 = vm_checked_index(vals[ins.c], d0);
      flat = i1 + i0 * d1;
    }
    vals[ins.a] = vals[ins.b + flat];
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
  if (ins.a <= 16) {
    for (uint32_t k = 0; k < ins.a; ++k) adj[k] = 0.0;
  } else {
    std::memset(adj, 0, (size_t)ins.a * sizeof(double));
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
      const int32_t brc = vm_run_block_for(m, fn_idx, f, skips, sc, prof,
                                           OpId{ins.c}, lo, trip, block_plans);
      if (brc > 0) return 1;
      if (brc == 0) pc = ins.d;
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

  VM_CASE(ProfRegionStart)
  (void)ins;
  prof->last = profile_ticks();
  VM_NEXT()

  VM_CASE(ProfEnter)
  vm_prof_enter(sc, prof, ins.a, tape);
  VM_NEXT()

  VM_CASE(ProfLeave)
  (void)ins;
  vm_prof_leave(sc, prof, tape);
  VM_NEXT()

  VM_CASE(ProfTrips) {
    if (ins.flags == 0) {
      const int64_t t = (int64_t)vals[ins.b];
      if (t > 0) prof->cur[ins.a].trips += (uint64_t)t;
    } else if (ins.flags == 1) {
      const int64_t t =
          std::max<int64_t>(0, (int64_t)vals[ins.c] - (int64_t)vals[ins.b] + 1);
      prof->cur[ins.a].trips += (uint64_t)t;
    } else {
      prof->cur[ins.a].trips += (uint64_t)top_loop().trip;
      if (ins.b) pop_loop();
    }
  }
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
                           OpProfile* prof, BlockPlanCache* block_cache,
                           ValueId iv_val, int64_t lo, int64_t start,
                           int64_t count) {
  VmCompiler compiler(m, m.functions[fn_idx], f, skips, block_cache,
                      prof != nullptr);
  VmFunc vm;
  compiler.compile_region_into(body, vm);
  double* iv_ptr = f.vals + m.val_offset[iv_val.v];
  const size_t base_depth = sc.prof_stack.size();
  struct ReplayGuard {
    VmScratch& sc;
    OpProfile* prof;
    const TapeArena& tape;
    size_t base_depth;
    std::vector<VmLoopFrame> saved_loops;
    ~ReplayGuard() {
      sc.loop_overflow.swap(saved_loops);
      if (prof) {
        while (sc.prof_stack.size() > base_depth) vm_prof_leave(sc, prof, tape);
      }
    }
  } guard{sc, prof, f.tape, base_depth, {}};
  guard.saved_loops.swap(sc.loop_overflow);
  for (int64_t t = start; t < start + count; ++t) {
    *iv_ptr = (double)(lo + t);
    const int32_t rc = exec_vm(vm, m, fn_idx, f, skips, sc, prof, block_cache);
    if (rc != 0) return 1;
  }
  return 0;
}

// Runs a compiled VM function on `frame`, recording function-level timing and
// unwinding any active profiling scopes on error or exception.
int32_t run_vm_function(const VmFunc& vm, const Module& m, uint32_t fn_idx,
                        IrFrame& frame, Skips skips, VmScratch& sc,
                        OpProfile* prof = nullptr,
                        BlockPlanCache* block_plans = nullptr) noexcept {
  const uint64_t t0 =
      __builtin_expect(prof != nullptr, 0) ? profile_ticks() : 0;
  try {
    const double outer_comp = frame.lp_comp;
    frame.lp_comp = 0.0;
    if (__builtin_expect(prof != nullptr, 0)) {
      prof->cur = prof->ops_of(fn_idx);
      prof->parent = nullptr;
      sc.prof_stack.clear();
    }
    const int32_t rc =
        exec_vm(vm, m, fn_idx, frame, skips, sc, prof, block_plans);
    if (__builtin_expect(prof != nullptr, 0)) {
      if (!sc.prof_stack.empty()) vm_prof_unwind(sc, prof, frame.tape);
      FnStat& s = prof->fn[fn_idx];
      s.runs += 1;
      s.ticks += profile_ticks() - t0;
    }
    sc.loop_overflow.clear();
    if (rc == 0) frame.lp += frame.lp_comp;
    frame.lp_comp = rc == 0 ? outer_comp : 0.0;
    return rc;
  } catch (...) {
    if (__builtin_expect(prof != nullptr, 0)) {
      if (!sc.prof_stack.empty()) vm_prof_unwind(sc, prof, frame.tape);
      FnStat& s = prof->fn[fn_idx];
      s.runs += 1;
      s.ticks += profile_ticks() - t0;
    }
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
    VmCompiler compiler(m, m.functions[fn_idx], frame, Skips{}, &block_plans,
                        false);
    VmFunc vm;
    compiler.compile_into(vm);
    VmScratch sc;
    return run_vm_function(vm, m, fn_idx, frame, Skips{}, sc, nullptr,
                           &block_plans);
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
      return ColdCtx{m, m.functions[fn_idx], fn_idx, frame, Skips{}}
          .exec_fallback_op(oi);
    }
    VmCompiler compiler(m, m.functions[fn_idx], frame, Skips{}, nullptr, false);
    VmFunc vm;
    compiler.compile_single_op_into(oi, vm);
    VmScratch sc;
    return exec_vm(vm, m, fn_idx, frame, Skips{}, sc, nullptr, nullptr);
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
  for (size_t k = 0; k < m.sites.size(); ++k) {
    const KernelSite& s = m.sites[k];
    site_fns_.push_back(reinterpret_cast<const void*>(s.forward));
    site_fns_.push_back(reinterpret_cast<const void*>(s.backward));
    if (s.make_state) {
      states_[k].reset(s.make_state(kernel_shape(s)));
      state_ptrs_[k] = states_[k].get();
    }
  }
}

void SiteStorage::bind(const Module& m, IrFrame& frame, EvalState& eval) {
  eval.work = &scratch_;
  frame.data = m.data_pool.empty() ? nullptr : m.data_pool.data();
  frame.pool = m.pool.data();
  frame.ctxs = ctxs_.data();
  frame.n_ctxs = (int64_t)ctxs_.size();
  frame.fns = stanli_jit_default_fns();
  frame.site_fns = site_fns_.data();
  frame.eval_state = &eval;
  frame.states = state_ptrs_.data();
  frame.module = &m;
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
    for (uint32_t oi = 0; oi < (uint32_t)skip.size(); ++oi) {
      if (!skip[oi]) continue;
      const Op op = m.op(OpId{oi});
      const ValueId y = m.out(op, 0);
      const int64_t off = m.val_offset[y.v], len = m.types[y.v].size();
      if (skip[oi] == 1)
        std::memcpy(vals_.data() + off, m.pool.data() + op.aux,
                    (size_t)len * sizeof(double));
      else if ((size_t)op.aux + (size_t)len <= m.data_pool.size())
        prefill_->args.push_back({off, len, op.aux});
      else
        skip[oi] = 0;  // outside the module's data: the op copies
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

void InterpRunner::prepare(int32_t mode, bool values_only) {
  prepare_eval(mode, values_only);
  frame_.tape.reset();
  frame_.lp = 0.0;
  frame_.mode = mode;
}

void InterpRunner::prepare_eval(int32_t mode, bool values_only) {
  // set_data may have bound other data, or the module's again.
  if (prefill_ && frame_.data != prefill_->data) fill_args();
  frame_.reverse_ready = false;
  // Cleared only when set: releasing an exception_ptr costs a call even
  // when it is empty.
  if (frame_.exception) frame_.exception = nullptr;
  eval_.values_only = values_only;
  eval_.no_reverse = values_only;
  eval_.unit_reverse_follows = mode == 0;
  eval_.wa_rng = nullptr;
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
// The same for zeroing: small models' adjoint arrays hold a few doubles.
inline void zero_values(double* dst, size_t n) {
  if (n <= 16) {
    for (size_t k = 0; k < n; ++k) dst[k] = 0.0;
  } else {
    std::memset(dst, 0, n * sizeof(double));
  }
}
}  // namespace

// Runs fn through direct_'s entry `entry` when its code is current, and
// through run_or_throw otherwise. A fork leaves direct_'s entries stale:
// run_or_throw installs the code again, and direct_ takes the new entries.
#define STANLI_RUN_DIRECT(entry, fn)                                           \
  do {                                                                         \
    if (direct_ && JitRunner::current(direct_)) {                              \
      if (direct_.entry(&frame_, direct_.base) != 0) throw_failure();          \
    } else if (direct_) {                                                      \
      direct_ = JitDirect();                                                   \
      run_or_throw(fn);                                                        \
      direct_ = ad_.fwdbwd_fn != kNone ? jit_->direct(ad_.fwdbwd_fn, kNone)    \
                                       : jit_->direct(ad_.fwd_fn, ad_.bwd_fn); \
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

void InterpRunner::set_profile(std::shared_ptr<OpProfile> prof) {
  prof_ = std::move(prof);
}

void InterpRunner::note_zeroed(int64_t n, uint64_t since) {
  const uint32_t fn = ad_.fwdbwd_fn != kNone ? ad_.fwdbwd_fn : ad_.bwd_fn;
  FnStat& s = prof_->fn[fn];
  s.zeroed += n;
  s.zero_ticks += profile_ticks() - since;
}

void InterpRunner::set_jit(std::shared_ptr<const JitRunner> code) {
  jit_ = std::move(code);
  direct_ = JitDirect();
  // Generated code reads each site's idata and udata from the frame.
  if (jit_) {
    JitRunner::bind_sites(m_, frame_);
    if (ad_.fwdbwd_fn != kNone)
      direct_ = jit_->direct(ad_.fwdbwd_fn, kNone);
    else if (ad_.fwd_fn != kNone && ad_.bwd_fn != kNone)
      direct_ = jit_->direct(ad_.fwd_fn, ad_.bwd_fn);
  }
}

void InterpRunner::set_values_jit(std::shared_ptr<const JitRunner> code) {
  values_jit_ = std::move(code);
  if (values_jit_) JitRunner::bind_sites(m_, frame_);
}

void InterpRunner::throw_failure() {
  frame_.reverse_ready = false;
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
    const bool want_prof = prof_ != nullptr;
    if (!slot.func || slot.func->bound_data != frame_.data ||
        slot.func->profiled != want_prof) {
      VmCompiler compiler(m_, m_.functions[fn], frame_, skips,
                          &slot.block_plans, want_prof);
      slot.func = compiler.compile();
    }
    status =
        run_vm_function(*slot.func, m_, fn, frame_, skips, vm_cache_->scratch,
                        prof_.get(), &slot.block_plans);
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
    const uint64_t zero_start = prof_ ? profile_ticks() : 0;
    const Function& fb = m_.functions[ad_.fwdbwd_fn];
    const int64_t n_zero =
        fb.n_adj_entry >= 0 ? fb.n_adj_entry : (int64_t)adj_.size();
    zero_values(adj_.data(), (size_t)n_zero);
    if (prof_) note_zeroed(n_zero, zero_start);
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
  eval_.unit_reverse_follows = (lp_adj == 1.0);
  for (const CellAt& p : param_vals_) {
    copy_values(vals_.data() + p.off, params, p.len);
    params += p.len;
  }
  const uint64_t zero_start = prof_ ? profile_ticks() : 0;
  const Function& fb = m_.functions[ad_.fwdbwd_fn];
  const int64_t n_zero =
      fb.n_adj_entry >= 0 ? fb.n_adj_entry : (int64_t)adj_.size();
  zero_values(adj_.data(), (size_t)n_zero);
  if (prof_) note_zeroed(n_zero, zero_start);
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
  const uint64_t zero_start = prof_ ? profile_ticks() : 0;
  const Function& bwd = m_.functions[ad_.bwd_fn];
  const int64_t n_zero =
      bwd.n_adj_entry >= 0 ? bwd.n_adj_entry : (int64_t)adj_.size();
  zero_values(adj_.data(), (size_t)n_zero);
  if (prof_) note_zeroed(n_zero, zero_start);
  if (frame_.multi_sweep)
    frame_.tape.rewind_cursors();
  else
    frame_.reverse_ready = false;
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
    if (direct_.jac(&frame_, direct_.base, &io) != 0) throw_failure();
    frame_.reverse_ready = true;
    return;
  }
  prepare(0, false);
  for (size_t p = 0; p < param_vals_.size(); ++p)
    copy_values(vals_.data() + param_vals_[p].off, io.inputs[p],
                param_vals_[p].len);
  if (native) {
    if (direct_.fwd(&frame_, direct_.base) != 0) throw_failure();
  } else if (direct_) {
    // Installed before a fork: run() installs the code again, and direct_
    // takes its new entries.
    direct_ = JitDirect();
    run_or_throw(ad_.fwd_fn);
    direct_ = jit_->direct(ad_.fwd_fn, ad_.bwd_fn);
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
      const uint64_t zero_start = prof_ ? profile_ticks() : 0;
      int64_t zeroed = 0;
      for (const AdjRange& z : jac_zero_) {
        double* d = adj + z.begin;
        zeroed += z.end - z.begin;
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
      if (prof_) note_zeroed(zeroed, zero_start);
      if (frame_.multi_sweep)
        frame_.tape.rewind_cursors();
      else
        frame_.reverse_ready = false;
      frame_.lp_adj = 0.0;
      frame_.mode = 0;
      if (r.off >= 0) adj[r.off + k] = 1.0;
      if (native) {
        if (direct_.bwd(&frame_, direct_.base) != 0) throw_failure();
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

double InterpRunner::forward_double(const double* params) {
  const uint32_t fn = lp_fn_ != kNone          ? lp_fn_
                      : ad_.fwdbwd_fn != kNone ? ad_.fwdbwd_fn
                                               : ad_.fwd_fn;
  prepare(1, true);
  load_params(m_.functions[fn], params);
  run_or_throw(fn);
  frame_.tape.reset();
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

extern "C" int32_t stanli_ir_grow(IrFrame* frame, int32_t which,
                                  int64_t need) noexcept {
  try {
    frame->tape.grow(which, need);
    return 0;
  } catch (...) {
    frame->exception = std::current_exception();
    return 1;
  }
}

namespace {

IrFrame* as_frame(stanli_jit_frame* f) { return reinterpret_cast<IrFrame*>(f); }

int32_t store_error(stanli_jit_frame* f, std::exception_ptr e) noexcept {
  as_frame(f)->exception = std::move(e);
  return 1;
}

extern "C" int32_t jit_call_kernel(void* ctx, const void* fn,
                                   stanli_jit_frame* frame) noexcept {
  return stanli_ir_call(static_cast<KernelCtx*>(ctx),
                        reinterpret_cast<KernelFn>(const_cast<void*>(fn)),
                        as_frame(frame));
}
extern "C" int32_t jit_tape_grow(stanli_jit_frame* frame, int32_t which,
                                 int64_t need) noexcept {
  return stanli_ir_grow(as_frame(frame), which, need);
}
extern "C" int32_t jit_reject(stanli_jit_frame* frame, const char* text,
                              size_t len) noexcept {
  try {
    throw std::domain_error(std::string(text, len));
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
}
extern "C" int32_t jit_div_zero(stanli_jit_frame* frame) noexcept {
  try {
    (void)stanli::int_arith(stanli::IntOp::Div, 1, 0);
    throw std::domain_error("integer division by zero");
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
}
extern "C" int32_t jit_index_err(stanli_jit_frame* frame, int64_t index,
                                 int64_t size) noexcept {
  try {
    stanli::ir::index_error(index, size);
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
}

#define STANLI_JIT_UNARY_CALLOUTS(X) \
  X(exp, std::exp)                   \
  X(log, std::log)                   \
  X(log1p, std::log1p)               \
  X(expm1, std::expm1)               \
  X(sin, std::sin)                   \
  X(cos, std::cos)                   \
  X(tan, std::tan)                   \
  X(lgamma, stan::math::lgamma)      \
  X(erf, std::erf)                   \
  X(erfc, std::erfc)                 \
  X(floor, std::floor)               \
  X(ceil, std::ceil)                 \
  X(trunc, std::trunc)               \
  X(round, std::round)               \
  X(tanh, std::tanh)                 \
  X(sinh, std::sinh)                 \
  X(cosh, std::cosh)                 \
  X(atan, std::atan)                 \
  X(asin, std::asin)                 \
  X(acos, std::acos)

#define STANLI_JIT_DEFINE_UNARY(name, fn) \
  extern "C" double jit_##name(double x) noexcept { return fn(x); }
STANLI_JIT_UNARY_CALLOUTS(STANLI_JIT_DEFINE_UNARY)
#undef STANLI_JIT_DEFINE_UNARY

extern "C" double jit_pow(double x, double y) noexcept {
  return std::pow(x, y);
}

extern "C" int32_t jit_special_value(stanli_jit_frame* frame, uint32_t id,
                                     double a, double b, double c,
                                     double* y) noexcept {
  try {
    *y = stanli::ir::special_value(id, a, b, c);
    return 0;
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
}
extern "C" void jit_special_pullback(uint32_t id, double a, double b, double c,
                                     double y, double seed,
                                     double* adj) noexcept {
  try {
    stanli::ir::special_pullback(id, a, b, c, y, seed, adj);
  } catch (...) {
    adj[0] = adj[1] = adj[2] = std::numeric_limits<double>::quiet_NaN();
  }
}
extern "C" int32_t jit_message_spec(stanli_jit_frame* frame, int32_t kind,
                                    uint32_t message, uint32_t n_values,
                                    const double* const* values,
                                    const int64_t* lens) noexcept {
  try {
    IrFrame* f = as_frame(frame);
    const auto* m = static_cast<const stanli::ir::Module*>(f->module);
    if (!m) throw std::logic_error("StanLIR: the frame has no module");
    const std::string text =
        stanli::ir::op_message(*m, message, n_values, values, lens);
    stanli::ir::run_message(*m, kind, message, text, f->print_sink);
    return 0;
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
}
extern "C" int32_t jit_call_kernel_dyn(void* ctx, const void* fn,
                                       stanli_jit_frame* frame, uint32_t dyn,
                                       int64_t capacity) noexcept {
  auto* c = static_cast<KernelCtx*>(ctx);
  try {
    c->dyn_lengths = (uint8_t)(dyn & 0xFFu);
    c->dyn_extent_in = (int8_t)((dyn >> 8) & 0xFFu);
    c->dyn_capacity = capacity;
    const int64_t cap = c->out.len;
    stanli::apply_dynamic_length(*c, (dyn & (1u << 16)) != 0);
    // The tail past the live length is not a value; keep it defined.
    if (dyn & (1u << 16))
      std::fill(c->out.data + c->out.len, c->out.data + cap, 0.0);
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
  return jit_call_kernel(ctx, fn, frame);
}
extern "C" int32_t jit_check_index(stanli_jit_frame* frame, double raw,
                                   int64_t size, uint32_t sub) noexcept {
  try {
    const auto* m =
        static_cast<const stanli::ir::Module*>(as_frame(frame)->module);
    if (!m) throw std::logic_error("StanLIR: the frame has no module");
    stanli::ir::check_index_fail(*m, raw, size, sub);
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
}
extern "C" int32_t jit_unary_value(stanli_jit_frame* frame, uint32_t op,
                                   double x, double* y) noexcept {
  try {
    *y = stanli::ir::unary_value((stanli::ir::UnaryOp)(op & 0xFFFFu), op >> 16,
                                 x);
    return 0;
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
}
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
extern "C" int32_t jit_binary_value(stanli_jit_frame* frame, uint32_t op,
                                    double a, double b, double* y) noexcept {
  try {
    *y = stanli::ir::binary_value((stanli::ir::BinaryOp)op, a, b);
    return 0;
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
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

extern "C" double jit_dot_value(const double* a, const double* b, int64_t n,
                                uint32_t variant) noexcept {
  return stanli::ir::dot_value(a, b, n, variant);
}
extern "C" void jit_dot_pullback(double* adj, const double* x, int64_t n,
                                 double seed) noexcept {
  stanli::ir::dot_pullback(adj, x, n, seed);
}

// Bulk moves for long values. Each element gets the bits that the
// interpreter's element-by-element loop gives it; the compiler may
// vectorize these loops because the ranges do not overlap.
extern "C" void jit_bulk_zero(double* dst, int64_t n) noexcept {
  std::memset(dst, 0, static_cast<size_t>(n) * sizeof(double));
}
extern "C" void jit_bulk_copy(double* dst, const double* src,
                              int64_t n) noexcept {
  std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(double));
}
extern "C" void jit_bulk_fill(double* dst, double val, int64_t n) noexcept {
  for (int64_t k = 0; k < n; ++k) dst[k] = val;
}
extern "C" void jit_bulk_add_adj(double* __restrict dst,
                                 const double* __restrict src,
                                 int64_t n) noexcept {
  for (int64_t k = 0; k < n; ++k) dst[k] += src[k];
}
// idx[k] as an index into `size` elements when checked_index accepts it;
// -1 otherwise (generated code then raises checked_index's error).
inline int64_t bulk_index(double raw, int64_t size) {
  if (!(raw >= 0.0 && raw < static_cast<double>(size))) return -1;
  const int64_t i = static_cast<int64_t>(raw);
  return static_cast<double>(i) == raw ? i : -1;
}
extern "C" int64_t jit_bulk_gather(double* __restrict dst,
                                   const double* __restrict src, int64_t size,
                                   const double* __restrict idx,
                                   int64_t n) noexcept {
  for (int64_t k = 0; k < n; ++k) {
    const int64_t i = bulk_index(idx[k], size);
    if (i < 0) return k;
    dst[k] = src[i];
  }
  return n;
}
extern "C" int64_t jit_bulk_scatter_add(double* __restrict dst,
                                        const double* __restrict src,
                                        int64_t size,
                                        const double* __restrict idx,
                                        int64_t n) noexcept {
  // A run of equal indices adds to a register and stores once, with the
  // same additions per cell in the same order (as the interpreter's
  // AdjMode::Scatter).
  int64_t prev = -1;
  double acc = 0.0;
  for (int64_t k = 0; k < n; ++k) {
    const int64_t i = bulk_index(idx[k], size);
    if (i < 0) {
      if (prev >= 0) dst[prev] = acc;
      return k;
    }
    if (i == prev) {
      acc += src[k];
    } else {
      if (prev >= 0) dst[prev] = acc;
      acc = dst[i] + src[k];
      prev = i;
    }
  }
  if (prev >= 0) dst[prev] = acc;
  return n;
}

#define STANLI_DEFINE_JIT_BLOCK_UNARY(ENUM_SUFFIX, WRAPPER, C_FN, UNARY_OP) \
  extern "C" void WRAPPER(const double* in, double* out,                    \
                          int32_t nb) noexcept {                            \
    stanli::block_math::C_FN(in, out, nb);                                  \
  }
STANLI_BLOCK_UNARY_CALLOUTS(STANLI_DEFINE_JIT_BLOCK_UNARY)
#undef STANLI_DEFINE_JIT_BLOCK_UNARY

#define STANLI_DEFINE_JIT_BLOCK_BINARY(ENUM_SUFFIX, WRAPPER, C_FN, BINARY_OP) \
  extern "C" void WRAPPER(const double* a, const double* b, double* out,      \
                          int32_t nb) noexcept {                              \
    stanli::block_math::C_FN(a, b, out, nb);                                  \
  }
STANLI_BLOCK_BINARY_CALLOUTS(STANLI_DEFINE_JIT_BLOCK_BINARY)
#undef STANLI_DEFINE_JIT_BLOCK_BINARY

template <typename F>
const void* fn_ptr(F* f) {
  return reinterpret_cast<const void*>(f);
}

}  // namespace

// Each callout has its ABI type, and the table and offsets have the sizes
// that rust/stanli_jit checks (src/tests.rs, abi_layout).
#define STANLI_JIT_CHECK_FN(fn, type)                            \
  static_assert(std::is_convertible<decltype(&fn), type>::value, \
                #fn " does not have the ABI type " #type)
STANLI_JIT_CHECK_FN(jit_call_kernel, stanli_jit_call_kernel_fn);
STANLI_JIT_CHECK_FN(jit_tape_grow, stanli_jit_tape_grow_fn);
STANLI_JIT_CHECK_FN(jit_reject, stanli_jit_message_fn);
STANLI_JIT_CHECK_FN(jit_div_zero, stanli_jit_div_zero_fn);
STANLI_JIT_CHECK_FN(jit_index_err, stanli_jit_index_err_fn);
STANLI_JIT_CHECK_FN(jit_exp, stanli_jit_unary_fn);
STANLI_JIT_CHECK_FN(jit_pow, stanli_jit_binary_fn);
STANLI_JIT_CHECK_FN(jit_special_value, stanli_jit_special_value_fn);
STANLI_JIT_CHECK_FN(jit_special_pullback, stanli_jit_special_pullback_fn);
STANLI_JIT_CHECK_FN(jit_message_spec, stanli_jit_message_spec_fn);
STANLI_JIT_CHECK_FN(jit_call_kernel_dyn, stanli_jit_call_kernel_dyn_fn);
STANLI_JIT_CHECK_FN(jit_check_index, stanli_jit_check_index_fn);
STANLI_JIT_CHECK_FN(jit_unary_value, stanli_jit_unary_value_fn);
STANLI_JIT_CHECK_FN(jit_unary_pullback, stanli_jit_unary_pullback_fn);
STANLI_JIT_CHECK_FN(jit_binary_value, stanli_jit_binary_value_fn);
STANLI_JIT_CHECK_FN(jit_binary_pullback, stanli_jit_binary_pullback_fn);
STANLI_JIT_CHECK_FN(jit_dot_value, stanli_jit_dot_value_fn);
STANLI_JIT_CHECK_FN(jit_dot_pullback, stanli_jit_dot_pullback_fn);
STANLI_JIT_CHECK_FN(jit_bulk_zero, stanli_jit_bulk_zero_fn);
STANLI_JIT_CHECK_FN(jit_bulk_copy, stanli_jit_bulk_copy_fn);
STANLI_JIT_CHECK_FN(jit_bulk_fill, stanli_jit_bulk_fill_fn);
STANLI_JIT_CHECK_FN(jit_bulk_add_adj, stanli_jit_bulk_add_adj_fn);
STANLI_JIT_CHECK_FN(jit_bulk_gather, stanli_jit_bulk_index_fn);
STANLI_JIT_CHECK_FN(jit_bulk_scatter_add, stanli_jit_bulk_index_fn);
#define STANLI_JIT_CHECK_BLOCK_FN(ENUM_SUFFIX, WRAPPER, C_FN, ARITY, ABI_TY) \
  STANLI_JIT_CHECK_FN(WRAPPER, ABI_TY);
STANLI_BLOCK_CALLOUTS(STANLI_JIT_CHECK_BLOCK_FN)
#undef STANLI_JIT_CHECK_BLOCK_FN
#undef STANLI_JIT_CHECK_FN
static_assert(STANLI_JIT_FN_ACOS == 25 && STANLI_JIT_FN_SPECIAL_VALUE == 26 &&
                  STANLI_JIT_FN_MESSAGE_SPEC == 28 &&
                  STANLI_JIT_FN_CALL_KERNEL_DYN == 29 &&
                  STANLI_JIT_FN_DOT_PULLBACK == 36 &&
                  STANLI_JIT_FN_BULK_ZERO == 37 &&
                  STANLI_JIT_FN_BULK_ADD_ADJ == 40 &&
                  STANLI_JIT_FN_BULK_SCATTER_ADD == 42 &&
                  STANLI_JIT_FN_BLOCK_LOG == 43 &&
                  STANLI_JIT_FN_BLOCK_POW == 46 &&
                  STANLI_JIT_FN_BLOCK_LOG1M == 47 &&
                  STANLI_JIT_FN_BLOCK_INV_LOGIT == 52 &&
                  STANLI_JIT_FN_BLOCK_LBETA == 53 && STANLI_JIT_FN_COUNT == 54,
              "callout ids changed: update rust/stanli_jit/src/lib.rs fns");
static_assert(sizeof(stanli_jit_frame_offsets) == 52 * sizeof(uint32_t),
              "frame offsets changed: update rust/stanli_jit/src/slr1.rs");
static_assert(offsetof(stanli_jit_frame_offsets, states) == 29 * 4 &&
                  offsetof(stanli_jit_frame_offsets, module) == 30 * 4 &&
                  offsetof(stanli_jit_frame_offsets, ctx_state) == 41 * 4 &&
                  offsetof(stanli_jit_frame_offsets, ctx_bound) == 50 * 4,
              "frame offset words moved: update rust/stanli_jit/src/slr1.rs");
static_assert(offsetof(IrFrame, states) % alignof(void*) == 0 &&
                  offsetof(IrFrame, module) % alignof(void*) == 0 &&
                  offsetof(IrFrame, ctx_bound) % alignof(uint64_t) == 0 &&
                  offsetof(KernelCtx, state) % alignof(void*) == 0,
              "generated code loads these pointers aligned");

extern "C" const void* const* stanli_jit_default_fns() noexcept {
  static const void* const table[STANLI_JIT_FN_COUNT] = {
      fn_ptr(&jit_call_kernel),
      fn_ptr(&jit_tape_grow),
      fn_ptr(&jit_reject),
      fn_ptr(&jit_div_zero),
      fn_ptr(&jit_index_err),
      fn_ptr(&jit_exp),
      fn_ptr(&jit_log),
      fn_ptr(&jit_log1p),
      fn_ptr(&jit_expm1),
      fn_ptr(&jit_sin),
      fn_ptr(&jit_cos),
      fn_ptr(&jit_tan),
      fn_ptr(&jit_pow),
      fn_ptr(&jit_lgamma),
      fn_ptr(&jit_erf),
      fn_ptr(&jit_erfc),
      fn_ptr(&jit_floor),
      fn_ptr(&jit_ceil),
      fn_ptr(&jit_trunc),
      fn_ptr(&jit_round),
      fn_ptr(&jit_tanh),
      fn_ptr(&jit_sinh),
      fn_ptr(&jit_cosh),
      fn_ptr(&jit_atan),
      fn_ptr(&jit_asin),
      fn_ptr(&jit_acos),
      fn_ptr(&jit_special_value),
      fn_ptr(&jit_special_pullback),
      fn_ptr(&jit_message_spec),
      fn_ptr(&jit_call_kernel_dyn),
      fn_ptr(&jit_check_index),
      fn_ptr(&jit_unary_value),
      fn_ptr(&jit_unary_pullback),
      fn_ptr(&jit_binary_value),
      fn_ptr(&jit_binary_pullback),
      fn_ptr(&jit_dot_value),
      fn_ptr(&jit_dot_pullback),
      fn_ptr(&jit_bulk_zero),
      fn_ptr(&jit_bulk_copy),
      fn_ptr(&jit_bulk_fill),
      fn_ptr(&jit_bulk_add_adj),
      fn_ptr(&jit_bulk_gather),
      fn_ptr(&jit_bulk_scatter_add),
#define STANLI_JIT_BLOCK_TABLE_ENTRY(ENUM_SUFFIX, WRAPPER, C_FN, ARITY, \
                                     ABI_TY)                            \
  fn_ptr(&WRAPPER),
      STANLI_BLOCK_CALLOUTS(STANLI_JIT_BLOCK_TABLE_ENTRY)
#undef STANLI_JIT_BLOCK_TABLE_ENTRY
  };
  return table;
}
