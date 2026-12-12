// The portable StanLIR interpreter, the tape storage, and the noexcept
// runtime callouts that generated code shares with it.
#include <stanli/adjoint_rules.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/extrema_grouping.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/rejection.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/stanlir_semantics.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_profile.hpp>
#include "../kernels/stdlib_density.hpp"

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
#include <new>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#ifdef _WIN32
#include <malloc.h>
#endif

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
// pullback expressions the graph kernels and the register programs use.
double table_value(uint32_t opcode, double x) {
  switch (opcode) {
#define STANLI_IR_TABLE_VALUE(code, name, VAL, DELTA, TOPOLOGY) \
  case code:                                                    \
    return (VAL);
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
    if (unary_has_pullback(UnaryRule<code>::topology, x))          \
      acc += UnaryRule<code>::delta(x, y, seed);                   \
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
      return stan::math::log1m(a);
    case STANLI_JIT_SPECIAL_LOG_SUM_EXP:
      return stan::math::log_sum_exp(a, b);
    case STANLI_JIT_SPECIAL_LOG_DIFF_EXP:
      return stan::math::log_diff_exp(a, b);
    case STANLI_JIT_SPECIAL_MULTIPLY_LOG:
      return stan::math::multiply_log(a, b);
    case STANLI_JIT_SPECIAL_LOG_MIX:
      return stan::math::log_mix(a, b, c);
    default:
      break;
  }
  throw std::logic_error("StanLIR: bad special function");
}

// The partials of special_value, times t, into adj[0..2]. Each is the rule
// in adjoint_rules.hpp.
void special_pullback(uint32_t id, double a, double b, double c, double y,
                      double t, double* adj) {
  (void)y;
  switch (id) {
    case STANLI_JIT_SPECIAL_LOG1M:
      adj[0] += t / (a - 1.0);
      return;
    case STANLI_JIT_SPECIAL_LOG_SUM_EXP:
      lse2_rule(t, a, b, adj[0], adj[1]);
      return;
    case STANLI_JIT_SPECIAL_LOG_DIFF_EXP:
      log_diff_exp_rule(t, a, b, adj[0], adj[1]);
      return;
    case STANLI_JIT_SPECIAL_MULTIPLY_LOG:
      lmultiply_rule(t, a, b, adj[0], adj[1]);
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

// The state of a block loop (exec_block_for): the bank offset of each
// value and adjoint cell of the body (-1 for the others), the block's lane
// count, the lane that a per-lane op runs on (-1: all), and the lanes that
// threw and their errors.
struct BlockRun {
  int64_t n = 0, lane = -1;
  int64_t vec_n = stanli::stdlib::kB;
  bool reverse = false;
  bool simd_math = false;
  bool chunk_reduce = false;
  // Scratch of block_simd_eligible.
  std::vector<uint8_t> simd_vals, simd_defined;
  std::vector<int64_t> simd_cells, simd_affine, simd_cint, simd_shadow;
  std::vector<std::pair<int64_t, int64_t>> simd_comp;
  std::vector<std::array<int64_t, 3>> simd_index;
  std::vector<std::pair<uint32_t, int64_t>> simd_checked_idx;
  std::vector<int64_t> voff, coff;
  std::vector<double> vbank, cbank;
  std::vector<uint8_t> dead;
  size_t ndead = 0;
  std::vector<uint8_t> plan;  // run_block's choice for each op
  std::vector<std::exception_ptr> err;
  // The cells of size one from outside the loop that the reverse sweep
  // adds to: one lane each in the bank (a shadow), and their own cell.
  struct Shadow {
    ValueId v;
    double* lanes;
    double* cell;
  };
  std::vector<Shadow> shadows;
  std::vector<uint8_t> is_shadow;  // per value (0 between loops)
  bool flushing = false;
  // Every addition to a cell from outside the loop, recorded in the order
  // that the block's ops make them and applied after the block trip by
  // trip, so that each cell gets its terms in the scalar loop's order:
  // a shadow's lanes after an op (kLanes), the additions of an op run lane
  // by lane (kHeld, lane l's in held[ranges[at + l], ranges[at + l + 1])),
  // and an op that adds only to such cells, run then (kLater).
  enum RecKind : uint8_t { kLanes, kHeld, kLater };
  struct Rec {
    RecKind kind;
    double* cell;
    size_t vals, mask, at;
    OpId op;
    double* comp = nullptr;  // kLanes of a kCompensated op
  };
  struct Held {
    double* cell;
    double* vals;
    int64_t len;
    double* comp;  // a kCompensated op's: added compensated
    bool ow;       // a kAdjOverwrite op's: overwrites cell instead of adding
  };
  bool op_folds = false;  // that op is kCompensated
  bool op_ow = false;     // that op is kAdjOverwrite
  struct TentCell {
    double* cell;
    double* comp;
    double s;
    double e;
  };
  std::vector<TentCell> tent_cells;
  std::vector<Rec> recs;
  std::vector<double> rec_vals;
  std::vector<uint8_t> rec_masks;
  std::vector<size_t> ranges;
  std::vector<Held> held;
  // Storage for held additions that stays put while an op runs. A block
  // reuses it from the start (chunk, used and n_long back at 0).
  std::vector<std::unique_ptr<double[]>> chunks;
  size_t chunk = 0, used = 0;
  static constexpr size_t kChunk = 4096;
  // Buffers for holds longer than kChunk, each with its length.
  std::vector<std::pair<std::unique_ptr<double[]>, size_t>> longs;
  size_t n_long = 0;
  // Inlined, as when the plain interpreter was its only caller.
  [[gnu::always_inline]] double* hold(int64_t len) {
    if (len > (int64_t)kChunk) {
      if (n_long == longs.size()) longs.emplace_back(nullptr, 0);
      auto& [buffer, size] = longs[n_long++];
      if (size < (size_t)len) {
        buffer = std::make_unique<double[]>((size_t)len);
        size = (size_t)len;
      }
      return buffer.get();
    }
    if (chunk < chunks.size() && used + (size_t)len > kChunk) {
      ++chunk;
      used = 0;
    }
    if (chunk == chunks.size()) {
      chunks.push_back(std::make_unique<double[]>(kChunk));
      used = 0;
    }
    double* p = chunks[chunk].get() + used;
    used += (size_t)len;
    return p;
  }
  // The block's target terms, added after it trip by trip as the scalar
  // loop adds them.
  struct Target {
    const double* value;  // a lane each, or (`len` > 0) every trip's terms
    size_t mask;          // offset in target_masks
    bool fold;            // kCompensated
    int64_t len;          // 0: one term per lane (a value of the block)
  };
  std::vector<Target> targets;
  std::vector<uint8_t> target_masks;
  // Scratch of exec_block_for, kept between loops: the map entries and the
  // plans that a loop sets (cleared when it ends), and its region walks.
  std::vector<uint32_t> set, planned, regions;
  std::vector<int64_t> read_offs, shadow_offs;
  std::vector<std::pair<int64_t, int64_t>> local_cells, multi_ranges;
  std::vector<ValueId> added, shadowed, region_values;
  std::vector<uint8_t> all;
  std::vector<double> saved;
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
// rust/stanli_jit/src/lower.rs bit-for-bit.
// Per the PR #752 accuracy contract (`|y - t| <= 20 * U * S`), intra-chunk
// 64-lane 4xF64X2 fadd (depth 10) is ~10x more accurate than CmdStan's
// sequential sum, while outer Knuth two_sum once per 64-lane chunk (when
// kCompensated) keeps cross-chunk error O(1) independent of N. Any intermediate
// overflow/Inf/NaN stays non-finite through pure fadd and triggers the cold
// sequential scalar-order fallback in try_chunk_reduce_block.
// Explicitly non-reassociated scalar ops (no FMA contraction / reassociation).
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

// Combine a 64-lane chunk sum into a compensated (dst, dst_comp) pair via one
// outer Knuth two_sum. Returns false if either the combined sum or tentative
// compensation is non-finite (overflow / Inf / NaN), signaling the caller to
// fall back to exact 64-lane scalar order.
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

// Combine a 64-lane chunk sum into an uncompensated scalar destination via
// plain addition. Returns false if the combined sum is non-finite.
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

// The interpreter. ExecT<true, kProf> runs the ops of a block loop's body
// (exec_block_for), where a body value holds one element per lane; the
// accessors of ExecT<false, kProf> do not look for lanes. ExecT<kBlk, true>
// also counts and times every op in prof_ (stanlir_profile.hpp). It is a
// copy of the whole interpreter: sharing the leaf ops' code with
// ExecT<kBlk, false> would give its helpers a second caller and change what
// the compiler inlines into the plain dispatch loop.
template <bool kBlk, bool kProf>
class ExecT {
 public:
  ExecT(const Module& m, const Function& fn, IrFrame& f, Skips skips = {},
        OpProfile* prof = nullptr)
      : m_(m), fn_(fn), f_(f), skips_(skips), prof_(prof) {}

  // One op outside any region walk (interpret_op).
  int32_t run_one(OpId oi) { return exec(oi, m_.op(oi)); }

  // Runs a region up to its Yield; `yield` is that op or invalid.
  [[gnu::noinline]] int32_t run_region(const Region& r, OpId& yield) {
    yield = OpId{};
    if constexpr (kProf) prof_->last = profile_ticks();
    for (OpId oi : r.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Yield) {
        yield = oi;
        return 0;
      }
      if constexpr (kProf) {
        if (prefilled(oi, op)) continue;
        ProfileScope timed(prof_, oi.v, f_.tape, 1);
        if (exec(oi, op) != 0) return 1;
      } else {
        if (exec(oi, op) != 0) return 1;
      }
    }
    return 0;
  }

 private:
  [[gnu::always_inline]] double* V(ValueId v) const {
    if constexpr (kBlk) return block_V(v);
    return f_.vals + m_.val_offset[v.v];
  }
  [[gnu::noinline]] double* block_V(ValueId v) const {
    const int64_t o = blk_->voff[v.v];
    if (o >= 0)
      return blk_->vbank.data() + o + std::max<int64_t>(blk_->lane, 0);
    return f_.vals + m_.val_offset[v.v];
  }
  // In a block loop, a value of the body holds one element per lane: an op
  // that runs over the block sees the block's lanes, one that runs per lane
  // sees its lane's element.
  [[gnu::always_inline]] int64_t L(ValueId v) const {
    if constexpr (kBlk)
      if (blk_->lane < 0 && blk_->voff[v.v] >= 0) return blk_->n;
    return m_.types[v.v].size();
  }
  // The length of v's adjoint cell, which in a block loop may hold lanes
  // when v itself does not (a shadow, exec_block_for).
  [[gnu::always_inline]] int64_t LC(ValueId v) const {
    if constexpr (kBlk)
      if (blk_->lane < 0 && blk_->coff[v.v] >= 0) return blk_->n;
    return m_.types[v.v].size();
  }
  // A kernel's operand. Generated code reads a value that the runner fills
  // once from the pool or the data in place, and a kernel's result can
  // depend on its operand's address (Accelerate's transposed DGEMV rounds
  // differently by the matrix address modulo 256 bytes), so kernels get
  // the address that generated code passes.
  double* K(ValueId v) const {
    if constexpr (kBlk)
      if (blk_->voff[v.v] >= 0) return V(v);
    if (v.v < skips_.n_source && skips_.source[v.v] >= 0) {
      const Op op = m_.op(OpId{(uint32_t)skips_.source[v.v]});
      const double* base = op.kind == OpKind::Const ? f_.pool : f_.data;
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
  [[gnu::always_inline]] double* C(ValueId v) const {
    if constexpr (kBlk)
      if (blk_->coff[v.v] >= 0)
        return blk_->cbank.data() + blk_->coff[v.v] +
               std::max<int64_t>(blk_->lane, 0);
    if (!has_cell(v))
      throw std::logic_error("StanLIR: adjoint of a value without a cell");
    return f_.adj + fn_.adj_cell_offset[fn_.val_to_adj_cell[v.v]];
  }

  // The element that indices in[first, first + count) select in `x`, which
  // has the type of `t`.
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

  // Copies src[k] to dst[k] for k < n. A pair that shares storage needs no
  // copy. With `parallel`, a source may also be another pair's
  // destination (a loop body yields its own arguments), so the sources are
  // read before any destination is written.
  void assign(const ValueId* src, const ValueId* dst, size_t n, bool parallel) {
    if (!parallel) {
      for (size_t k = 0; k < n; ++k) {
        const double* from = V(src[k]);
        double* to = V(dst[k]);
        if (from != to)
          std::memcpy(to, from, (size_t)L(dst[k]) * sizeof(double));
      }
      return;
    }
    buf_.clear();
    for (size_t k = 0; k < n; ++k)
      if (V(src[k]) != V(dst[k]))
        buf_.insert(buf_.end(), V(src[k]), V(src[k]) + L(src[k]));
    size_t at = 0;
    for (size_t k = 0; k < n; ++k) {
      if (V(src[k]) == V(dst[k])) continue;
      const int64_t len = L(dst[k]);
      std::memcpy(V(dst[k]), buf_.data() + at, (size_t)len * sizeof(double));
      at += (size_t)len;
    }
  }
  // yields[first..] into dst[0, n).
  void assign_from(OpId yid, int first, const ValueId* dst, size_t n,
                   bool parallel) {
    if (!yid.valid()) throw std::logic_error("StanLIR: yield arity mismatch");
    const Op y = m_.op(yid);
    if ((size_t)(y.n_in - first) != n)
      throw std::logic_error("StanLIR: yield arity mismatch");
    assign(&m_.operands[y.first_in + (uint32_t)first], dst, n, parallel);
  }
  const ValueId* ins_at(const Op& op, int first) const {
    return &m_.operands[op.first_in + (uint32_t)first];
  }
  const ValueId* outs_at(const Op& op) const {
    return &m_.operands[op.first_out];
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

  // Tape reads for the Bwd: pop moves the top, read moves the cursor.
  int64_t& f64_pos(bool read) {
    return read ? f_.tape.f64_cursor : f_.tape.f64_top;
  }
  void take_f64(bool read, double* dst, int64_t n) {
    int64_t& pos = f64_pos(read);
    if (pos < n) throw std::logic_error("StanLIR: f64 tape underflow");
    pos -= n;
    std::memcpy(dst, f_.tape.f64 + pos, (size_t)n * sizeof(double));
  }

  [[gnu::always_inline]] int32_t exec(OpId oi, const Op& op);
  // exec for the block loop's callers, so that exec stays inlined in
  // run_region, the interpreter's main loop.
  [[gnu::noinline]] int32_t exec_out_of_line(OpId oi, const Op& op) {
    return exec(oi, op);
  }
  [[gnu::always_inline]] int32_t exec_kernel(const Op& op);
  [[gnu::noinline]] int32_t exec_kernel_noexcept(const Op& op);
  int32_t exec_block_for(OpId oi, const Op& op);
  OpId run_block(const Region& r, const uint8_t* mask);
  void block_if(const Op& op, const uint8_t* mask);
  void block_lanes(OpId oi, const Op& op, const uint8_t* mask);
  bool block_vector(const Op& op) const;
  bool block_tape_ok(const Op& op) const;
  void block_tape(const Op& op, const uint8_t* mask);
  bool block_extract_ok(const Op& op) const;
  bool block_extract(const Op& op, const uint8_t* mask);
  void block_masked_cells(OpId oi, const Op& op, const uint8_t* mask);
  bool block_later(const Op& op) const;
  void flush_block(ExecT<true, kProf>& lanes, int64_t stop_i,
                   bool later_only = false);
  bool try_chunk_reduce_block(ExecT<true, kProf>& lanes);
  void record_shadows(OpId oi, const Op& op, const uint8_t* mask);
  bool block_local(ValueId v) const { return blk_->voff[v.v] >= 0; }
  bool block_cell(ValueId v) const { return blk_->coff[v.v] >= 0; }
  double* real_cell(ValueId v) const {
    if (!has_cell(v))
      throw std::logic_error("StanLIR: adjoint of a value without a cell");
    return f_.adj + fn_.adj_cell_offset[fn_.val_to_adj_cell[v.v]];
  }
  // The cell that an op adds v's adjoint to. In a block loop, an op that
  // runs per lane adds to a cell from outside the loop through a held copy,
  // which reaches the cell after the block in trip order (exec_block_for).
  double* adj_target(ValueId v) {
    if constexpr (!kBlk) {
      return C(v);
    } else {
      Block& b = *blk_;
      if (b.flushing || b.lane < 0 || (block_cell(v) && !b.is_shadow[v.v]))
        return C(v);
      // Keep per-occurrence entries separate so repeated destinations (e.g.
      // fma(theta, z[i], theta)) accumulate per operand occurrence in both
      // chunk-reduced and non-chunk block bodies, matching the JIT bit-for-bit.
      double* const cell = real_cell(v);
      const int64_t len = m_.types[v.v].size();
      double* t = b.hold(len);
      std::fill_n(t, len, -0.0);
      b.held.push_back(
          {cell, t, len, b.op_folds ? comp_of(v) : nullptr, b.op_ow});
      return t;
    }
  }
  // The compensation of v's cell (Function::comp_cell), or null.
  double* comp_of(ValueId v) const {
    if (fn_.comp_cell.empty() || v.v >= fn_.val_to_adj_cell.size())
      return nullptr;
    const uint32_t cell = fn_.val_to_adj_cell[v.v];
    if (cell == kNone || cell >= fn_.comp_cell.size()) return nullptr;
    const uint32_t comp = fn_.comp_cell[cell];
    return comp == kNone ? nullptr : f_.adj + fn_.adj_cell_offset[comp];
  }
  // A kCompensated kernel backward (exec_kernel_fold).
  [[gnu::noinline]] int32_t exec_kernel_fold(const Op& op);
  [[gnu::noinline]] bool fold_each(const Op& op);
  [[gnu::always_inline]] void exec_density_backward(const Op& op);
  int32_t exec_for(OpId oi, const Op& op);
  int32_t exec_while(OpId oi, const Op& op);
  int32_t exec_if(const Op& op);
  void exec_insert(const Op& op);
  void exec_adj_accum(const Op& op);

  // Whether the frame holds op's output already (Skips).
  bool filled(OpId oi) const {
    return oi.v < skips_.n && skips_.skip[oi.v] != 0;
  }
  // A Const or Arg that exec skips because the frame holds its output.
  bool prefilled(OpId oi, const Op& op) const {
    return (op.kind == OpKind::Const && filled(oi)) ||
           (op.kind == OpKind::Arg && f_.data == skips_.data && filled(oi));
  }
  // The trips of a loop, for the profile.
  void count_trips(OpId oi, int64_t trips) {
    if constexpr (kProf) prof_->cur[oi.v].trips += (uint64_t)trips;
  }

  using Block = BlockRun;
  template <bool, bool>
  friend class ExecT;

  const Module& m_;
  const Function& fn_;
  IrFrame& f_;
  Skips skips_;
  std::vector<double> buf_;
  Block* blk_ = nullptr;
  OpProfile* prof_ = nullptr;
};

template <bool kBlk, bool kProf>
inline int32_t ExecT<kBlk, kProf>::exec(OpId oi, const Op& op) {
  switch (op.kind) {
    case OpKind::Const: {
      if (filled(oi)) return 0;
      const ValueId y = out(op);
      std::memcpy(V(y), m_.pool.data() + op.aux, (size_t)L(y) * sizeof(double));
      return 0;
    }
    case OpKind::Arg: {
      if (!f_.data) throw std::logic_error("StanLIR: no data bound");
      if (f_.data == skips_.data && filled(oi)) return 0;
      const ValueId y = out(op);
      std::memcpy(V(y), f_.data + op.aux, (size_t)L(y) * sizeof(double));
      return 0;
    }
    case OpKind::Unary: {
      const ValueId x = in(op, 0), y = out(op);
      const double* xv = V(x);
      double* yv = V(y);
      const int64_t len = L(y);
      if constexpr (kBlk) {
        if (blk_ && blk_->simd_math && len == blk_->vec_n &&
            (op.flags & kMayThrow) == 0) {
          const int nb = (int)len;
          const auto uop = (UnaryOp)op.sub;
          if (uop == UnaryOp::Log) {
            stanli::stdlib::block_log(xv, yv, nb);
            return 0;
          }
          if (uop == UnaryOp::Exp) {
            stanli::stdlib::block_exp(xv, yv, nb);
            return 0;
          }
          if (uop == UnaryOp::Log1p && op.aux == 0) {
            stanli::stdlib::block_log1p_unchecked(xv, yv, nb);
            return 0;
          }
          if (uop == UnaryOp::Log1m) {
            stanli::stdlib::block_log1m_unchecked(xv, yv, nb);
            return 0;
          }
          if (uop == UnaryOp::Lgamma) {
            stanli::stdlib::block_lgamma(xv, yv, nb);
            return 0;
          }
          if (uop == UnaryOp::Digamma) {
            stanli::stdlib::block_digamma(xv, yv, nb);
            return 0;
          }
          if (uop == UnaryOp::Erfc) {
            stanli::stdlib::block_erfc(xv, yv, nb);
            return 0;
          }
          if (uop == UnaryOp::Log1pExp) {
            stanli::stdlib::block_log1p_exp(xv, yv, nb);
            return 0;
          }
          if (uop == UnaryOp::InvLogit) {
            stanli::stdlib::block_inv_logit(xv, yv, nb);
            return 0;
          }
        }
      }
      for (int64_t n = 0; n < len; ++n)
        yv[n] = unary_value((UnaryOp)op.sub, op.aux, xv[n]);
      return 0;
    }
    case OpKind::Binary: {
      const ValueId a = in(op, 0), b = in(op, 1), y = out(op);
      const int64_t sa = L(a) == 1 ? 0 : 1, sb = L(b) == 1 ? 0 : 1;
      const double *av = V(a), *bv = V(b);
      double* yv = V(y);
      const int64_t len = L(y);
      // The arithmetic of the elements, the switch out of the loop.
      const auto map = [&](auto f) __attribute__((always_inline)) {
        for (int64_t n = 0; n < len; ++n) yv[n] = f(av[n * sa], bv[n * sb]);
      };
      switch ((BinaryOp)op.sub) {
        case BinaryOp::Add:
          map([](double x, double z) { return x + z; });
          break;
        case BinaryOp::Sub:
          map([](double x, double z) { return x - z; });
          break;
        case BinaryOp::Mul:
          map([](double x, double z) { return x * z; });
          break;
        case BinaryOp::Div:
          map([](double x, double z) { return x / z; });
          break;
        default: {
          const BinaryOp bop = (BinaryOp)op.sub;
          map([bop](double x, double z) { return binary_value(bop, x, z); });
          break;
        }
      }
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
      const int64_t len = L(y);
      const auto map = [&](auto f) __attribute__((always_inline)) {
        for (int64_t n = 0; n < len; ++n)
          yv[n] = f(av[n * sa], bv[n * sb]) ? 1.0 : 0.0;
      };
      switch ((CmpOp)op.sub) {
        case CmpOp::Lt:
          map([](double x, double z) { return x < z; });
          break;
        case CmpOp::Le:
          map([](double x, double z) { return x <= z; });
          break;
        case CmpOp::Gt:
          map([](double x, double z) { return x > z; });
          break;
        case CmpOp::Ge:
          map([](double x, double z) { return x >= z; });
          break;
        case CmpOp::Eq:
          map([](double x, double z) { return x == z; });
          break;
        case CmpOp::Ne:
          map([](double x, double z) { return x != z; });
          break;
        default:
          throw std::logic_error("StanLIR: bad comparison");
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
      std::fill(V(y), V(y) + L(y), V(x)[0]);
      return 0;
    }
    case OpKind::Reshape: {
      const ValueId x = in(op, 0), y = out(op);
      if (L(x) != L(y)) throw std::logic_error("StanLIR: copy size mismatch");
      if (V(x) != V(y)) std::memcpy(V(y), V(x), (size_t)L(y) * sizeof(double));
      return 0;
    }
    case OpKind::Copy:
      throw std::logic_error("StanLIR: non-Core op Copy must be lowered");
    case OpKind::Concat: {
      double* yv = V(out(op));
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId x = in(op, k);
        std::memcpy(yv, V(x), (size_t)L(x) * sizeof(double));
        yv += L(x);
      }
      return 0;
    }
    case OpKind::Reduce:
      throw std::logic_error("StanLIR: non-Core op Reduce must be lowered");
    case OpKind::CallKernel:
    case OpKind::Rng: {
      if (op.flags & kCompensated) return exec_kernel_fold(op);
      return exec_kernel(op);
    }
    case OpKind::For:
      return exec_for(oi, op);
    case OpKind::While:
      return exec_while(oi, op);
    case OpKind::If:
      return exec_if(op);
    case OpKind::Yield:
      return 0;
    case OpKind::TargetAdd: {
      const ValueId x = in(op, 0);
      // One addition per element, in order, as the register program adds
      // each element of `target += v` to its target register.
      if (op.flags & kCompensated)
        for (int64_t n = 0, len = L(x); n < len; ++n)
          fold_add(f_.lp, V(x)[n], f_.lp_comp);
      else
        for (int64_t n = 0, len = L(x); n < len; ++n) f_.lp += V(x)[n];
      return 0;
    }
    case OpKind::Reject:
      run_message(m_, 1, op.aux, message(op), f_.print_sink);
      return 1;  // not reached: run_message throws
    case OpKind::FatalError:
      run_message(m_, 2, op.aux, message(op), f_.print_sink);
      return 1;  // not reached
    case OpKind::Print:
      run_message(m_, 0, op.aux, message(op), f_.print_sink);
      return 0;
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
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit: {
      int64_t& pos =
          op.kind == OpKind::TapeReadBit ? f_.tape.bit_cursor : f_.tape.bit_top;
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
    case OpKind::AdjAccum:
      if (!(op.flags & kCompensated) || !fold_each(op)) exec_adj_accum(op);
      return 0;
    case OpKind::AdjZero: {
      if (op.law & kAdjZeroPrefix) {
        if (op.aux > 0) std::fill(f_.adj, f_.adj + op.aux, 0.0);
        return 0;
      }
      const ValueId v = in(op, 0);
      double* c = C(v);
      if (op.n_in == 1) {
        std::fill(c, c + LC(v), 0.0);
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
    case OpKind::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad op kind");
}

template <bool kBlk, bool kProf>
void ExecT<kBlk, kProf>::exec_insert(const Op& op) {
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
    for (int64_t k = 0; k < n; ++k) V(y)[at[(size_t)k]] = V(v)[lv == 1 ? 0 : k];
  } else {
    const int64_t at = flat_index(op, 1, n_idx, m_.type(x));
    if (op.law & kInsertSaveOld) f_.tape.push_f64(V(x) + at, 1);
    if (V(y) != V(x)) std::memcpy(V(y), V(x), (size_t)size * sizeof(double));
    V(y)[at] = V(v)[0];
  }
}

// KernelCall::DensityBackwardPop and DensityBackwardRead: what
// dens::density_bwd does for the summed variant, without its context. A
// one-element input adds seed * partial as accumulate_partial does, and a
// longer one adds it element by element, as density_bwd's Eigen expression
// does; the inputs go in order, so a cell that two of them share gets
// their updates in the kernel's order.
template <bool kBlk, bool kProf>
inline void ExecT<kBlk, kProf>::exec_density_backward(const Op& op) {
  const KernelSite& site = m_.sites[op.aux];
  const int n = op.law;
  const int64_t len = site.scratch_len;
  int64_t& pos = f64_pos((KernelCall)op.sub == KernelCall::DensityBackwardRead);
  if (pos < len + 1) throw std::logic_error("StanLIR: scratch underflow");
  TapeArena& tape = f_.tape;
  const int64_t pad = (int64_t)tape.f64[pos - 1];
  const double* scratch = tape.f64 + (pos - 1 - len);
  pos -= len + 1 + pad;
  const bool ow = (op.flags & kAdjOverwrite) != 0;
  const DensityMode mode = DensityMode::of(site.variant);
  // The flag follows the partials (density_bwd's scratch[n_partials]).
  if (scratch[len - 1] == 0.0) {
    if (ow) {
      for (int k = 0; k < n; ++k) {
        const ValueId orig = in(op, k);
        const int64_t lk = L(in(op, n + k));
        if (mode.is_active(k) && ((site.adjoint_mask >> k) & 1u) &&
            has_cell(orig))
          std::fill_n(adj_target(orig), lk, 0.0);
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
      double* c = adj_target(orig);
      if (ow) {
        for (int64_t i = 0; i < lk; ++i) c[i] = seed * scratch[off + i];
      } else {
        for (int64_t i = 0; i < lk; ++i) c[i] += seed * scratch[off + i];
      }
    }
    off += lk;
  }
}

// A kCompensated kernel backward on cells themselves (not a block's held
// copies, which exec_block_for adds compensated after the block): each
// receiving input (the first op.law operands) whose cell has a
// compensation is set aside and zeroed (-0.0), the kernel adds its
// contribution, and each element of that is one compensated term.
template <bool kBlk, bool kProf>
int32_t ExecT<kBlk, kProf>::exec_kernel_fold(const Op& op) {
  bool folds = true;
  if constexpr (kBlk) folds = blk_->flushing || blk_->lane < 0;
  // No allocation per call: this runs once per trip of a loop.
  struct Saved {
    double *cell, *comp, *keep;
    int64_t len;
  };
  constexpr int kMaxSaved = 8;
  Saved saved[kMaxSaved];
  int n_saved = 0;
  int64_t total = 0;
  const uint8_t adj_mask = m_.sites[op.aux].adjoint_mask;
  for (int k = 0; folds && k < op.law && k < op.n_in; ++k) {
    if (((adj_mask >> k) & 1u) == 0) continue;
    const ValueId v = in(op, k);
    double* comp = comp_of(v);
    if (!comp) continue;
    if constexpr (kBlk)
      if (block_cell(v)) continue;
    bool seen = false;
    for (int j = 0; j < n_saved; ++j) seen = seen || saved[j].comp == comp;
    if (seen) continue;
    if (n_saved == kMaxSaved)
      throw std::logic_error("StanLIR: too many compensated kernel inputs");
    const int64_t len = m_.types[v.v].size();
    saved[n_saved++] = {real_cell(v), comp, nullptr, len};
    total += len;
  }
  if (n_saved == 0) return exec_kernel(op);
  // Direct persistent compensation: for OP_GATHER variant 5/6 (single active
  // input, noexcept, zero scratch), pass the cell's compensation buffer in
  // ctx.scratch so scatter_add_comp accumulates directly into (in_adj, comp)
  // without per-tile rounding or temporary buffer copies.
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
      ctx.in_adj[k] = Desc{receives ? adj_target(orig) : nullptr, L(orig)};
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
  const int32_t rc = exec_kernel(op);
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

// A kCompensated adjoint op on cells themselves (not a block's lanes or
// held copies, which exec_block_for adds compensated after the block):
// each addition that it makes to an element of a cell with a compensation
// is a compensated addition (fold_add), in the op's order. False: the op
// runs as usual (in a block, or an Assign).
template <bool kBlk, bool kProf>
bool ExecT<kBlk, kProf>::fold_each(const Op& op) {
  if constexpr (kBlk)
    if (!blk_->flushing) return false;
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
      // The terms as exec_adj_accum adds them: -0.0 + t for the common
      // rules, then binary_pullback.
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
          loop(
              [](double a, double b, double, double t, double& ta, double& tb) {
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

template <bool kBlk, bool kProf>
int32_t ExecT<kBlk, kProf>::exec_kernel_noexcept(const Op& op) {
  const KernelSite& site = m_.sites[op.aux];
  KernelCtx& ctx = f_.ctxs[op.aux];
  ctx.idata = site.idata.empty() ? nullptr : site.idata.data();
  ctx.n_idata = (int64_t)site.idata.size();
  const KernelCall call = (KernelCall)op.sub;
  if (call == KernelCall::Forward) {
    const int n = op.n_in;
    for (int k = 0; k < n; ++k) ctx.in[k] = Desc{K(in(op, k)), L(in(op, k))};
    ctx.n_in = n;
    ctx.out = Desc{V(out(op, 0)), L(out(op, 0))};
    site.forward(ctx);
  } else {
    const int n = op.law;
    const int k_out = (op.n_in - 2 * n) / 2;
    for (int k = 0; k < n; ++k) {
      const ValueId orig = in(op, k), val = in(op, n + k);
      ctx.in[k] = Desc{K(val), L(val)};
      const bool receives = has_cell(orig) && ((site.adjoint_mask >> k) & 1u);
      ctx.in_adj[k] = Desc{receives ? adj_target(orig) : nullptr, L(orig)};
    }
    ctx.n_in = n;
    const ValueId val0 = in(op, 2 * n + k_out);
    ctx.out = Desc{V(val0), L(val0)};
    ctx.unit_seed = (op.flags & kAdjOverwrite) ? kCtxAdjOverwrite : 0;
    site.backward(ctx);
  }
  return 0;
}

template <bool kBlk, bool kProf>
inline int32_t ExecT<kBlk, kProf>::exec_kernel(const Op& op) {
  if (op.kind == OpKind::CallKernel &&
      op.sub >= (uint16_t)KernelCall::DensityBackwardPop) {
    exec_density_backward(op);
    return 0;
  }
  const KernelSite& site = m_.sites[op.aux];
  if (site.opcode == STANLI_JIT_SITE_NOEXCEPT) return exec_kernel_noexcept(op);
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
      // The tail past the live length is not a value; keep it defined.
      const int64_t cap = L(out(op, 0));
      std::fill(ctx.out.data + ctx.out.len, ctx.out.data + cap, 0.0);
    }
    const int64_t len = site.scratch_len;
    const int64_t saved_top = tape.f64_top;
    int64_t pad = 0;
    if (len > 0) {
      const int64_t start = tape.f64_top;
      pad = (kScratchAlignment - start % kScratchAlignment) % kScratchAlignment;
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
  // operands: orig inputs (n), primal inputs (n), orig outputs (k), primal
  // outputs (k), with n = law.
  const int n = op.law;
  const int k_out = (op.n_in - 2 * n) / 2;
  for (int k = 0; k < n; ++k) {
    const ValueId orig = in(op, k), val = in(op, n + k);
    ctx.in[k] = Desc{K(val), L(val)};
    const bool receives = has_cell(orig) && ((site.adjoint_mask >> k) & 1u);
    ctx.in_adj[k] = Desc{receives ? adj_target(orig) : nullptr, L(orig)};
  }
  ctx.n_in = n;
  const ValueId out0 = in(op, 2 * n), val0 = in(op, 2 * n + k_out);
  ctx.out = Desc{V(val0), L(val0)};
  // out_adj and out2_adj hold the first element of a scalar output's cell;
  // an empty output has none, and kernels read only out_adj_vec for it.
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
  if (site.dyn_lengths) {
    apply_dynamic_length(ctx, false);
  }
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

// A block loop's trips per block, at most, and at least to run in blocks.
constexpr int64_t kBlockLanes = 64;
constexpr int64_t kMaxBlockLanes = 256;
constexpr int64_t kMinBlockTrips = 8;

template <bool kBlk, bool kProf>
int32_t ExecT<kBlk, kProf>::exec_for(OpId oi, const Op& op) {
  if constexpr (!kBlk) {
    if (op.law & kForBlock) {
      // Few trips run as the scalar loop, in both sweeps alike.
      const int64_t trip =
          (op.law & kForReverse)
              ? (int64_t)V(in(op, 0))[0]
              : (int64_t)V(in(op, 1))[0] - (int64_t)V(in(op, 0))[0] + 1;
      if (trip >= kMinBlockTrips) {
        const int32_t rc = exec_block_for(oi, op);
        if (rc >= 0) return rc;
      }
    }
  }
  const Region& body = m_.region(op, 0);
  OpId y;
  if (op.law & kForReverse) {
    const int64_t trip = (int64_t)V(in(op, 0))[0];
    count_trips(oi, trip);
    for (int64_t t = trip - 1; t >= 0; --t)
      if (run_region(body, y) != 0) return 1;
    return 0;
  }
  const int64_t lo = (int64_t)V(in(op, 0))[0], hi = (int64_t)V(in(op, 1))[0];
  const int64_t trip = std::max<int64_t>(0, hi - lo + 1);
  count_trips(oi, trip);
  const size_t n_carried = body.args.size() - 1;
  const ValueId* carried = body.args.data() + 1;
  assign(ins_at(op, 2), carried, n_carried, false);
  for (int64_t t = 0; t < trip; ++t) {
    V(body.args[0])[0] = (double)(lo + t);
    if (run_region(body, y) != 0) return 1;
    assign_from(y, 0, carried, n_carried, true);
  }
  assign(carried, outs_at(op), n_carried, false);
  if (op.law & kLoopPushTrip) f_.tape.push_trip(trip);
  return 0;
}

// ---------------------------------------------------------------------------
// Block loops
//
// A For marked kForBlock (mark_block_loops) runs its body over a block of
// kBlockLanes trips at a time: each op once over the block's lanes, where
// it is elementwise on lane values, and once per lane otherwise; an If runs
// each side over the lanes that take it, and skips a side that no lane
// takes. The reverse sweep's loop (ReverseAd copies the mark) runs the same
// blocks in the opposite order, each op's lanes descending, so every tape
// pop meets its push. Additions to the target and scalar shadows are held
// back and flushed after the block: in exact scalar trip order by default, or
// via canonical 64-lane chunk reduction (chunk_reduce_64 /
// chunk_reduce_64_comp) on full blocks of kForChunkReduce loops, matching the
// JIT bit-for-bit. A lane that throws stops computing; after the block, the
// error of the first lane in trip order is the loop's.

std::atomic<uint64_t> g_block_runs{0};

// Elementwise over the lanes (one call for the block): pure ops whose
// values are lanes of the body or, where the op broadcasts, scalars from
// outside it, and the adjoint ops on the body's cells.
template <bool kBlk, bool kProf>
bool ExecT<kBlk, kProf>::block_vector(const Op& op) const {
  const auto lanes = [&](int first, int count) {
    for (int k = first; k < first + count; ++k)
      if (!block_local(in(op, k))) return false;
    return true;
  };
  const auto lanes_or_scalars = [&](int first, int count) {
    for (int k = first; k < first + count; ++k)
      if (!block_local(in(op, k)) && m_.types[in(op, k).v].size() != 1)
        return false;
    return true;
  };
  // The cells that the op adds to, each once: an op that adds to one cell
  // twice runs per lane, where each addition is held by itself.
  const auto cells = [&](int first, int count) {
    for (int k = first; k < first + count; ++k) {
      const bool writes = op.kind != OpKind::AdjAccum || adj_writes(op, k);
      if (!writes) continue;
      if (!block_cell(in(op, k))) return false;
      for (int j = first; j < k; ++j)
        if ((op.kind != OpKind::AdjAccum || adj_writes(op, j)) &&
            in(op, j).v == in(op, k).v)
          return false;
    }
    return true;
  };
  for (int k = 0; k < op.n_out; ++k)
    if (!block_local(out(op, k))) return false;
  switch (op.kind) {
    case OpKind::Unary:
    case OpKind::Cast:
      return !(op.flags & kMayThrow) && lanes(0, op.n_in);
    case OpKind::Binary:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
      return !(op.flags & kMayThrow) && lanes_or_scalars(0, op.n_in) &&
             !(op.kind == OpKind::Binary &&
               ((BinaryOp)op.sub == BinaryOp::IDiv ||
                (BinaryOp)op.sub == BinaryOp::IMod ||
                (BinaryOp)op.sub == BinaryOp::TripCount));
    case OpKind::AdjZero:
      return op.n_in == 1 && cells(0, 1);
    case OpKind::AdjRead:
      return op.n_in == 1 && cells(0, 1);
    case OpKind::AdjAccum:
      switch ((AdjMode)op.sub) {
        case AdjMode::Whole:
        case AdjMode::Assign:
          return cells(0, 1) && lanes(1, 1);
        case AdjMode::Lp:
          return cells(0, 1);
        case AdjMode::SelectRoute:
          return cells(0, 1) && lanes_or_scalars(1, 1) && lanes(2, 1);
        case AdjMode::UnaryRule:
          return cells(0, 1) && lanes_or_scalars(1, 2) && lanes(3, 1);
        case AdjMode::BinaryRule:
          return cells(0, 2) && lanes_or_scalars(2, 3) && lanes(5, 1);
        case AdjMode::TernaryRule:
          return cells(0, 3) && lanes_or_scalars(3, 4) && lanes(7, 1);
        default:
          return false;
      }
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
    case OpKind::CallKernel:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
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
    case OpKind::Copy:
    case OpKind::CheckIndex:
    case OpKind::DotRun:
    case OpKind::Count_:
      return false;
  }
  return false;
}

// An op lane by lane, in trip order; a lane that throws is dead from then
// on.
template <bool kBlk, bool kProf>
void ExecT<kBlk, kProf>::block_lanes(OpId oi, const Op& op,
                                     const uint8_t* mask) {
  Block& b = *blk_;
  const size_t first = b.held.size(), at = b.ranges.size();
  b.ranges.resize(at + 2 * (size_t)b.n, first);
  b.op_folds = (op.flags & kCompensated) != 0;
  b.op_ow = (op.flags & kAdjOverwrite) != 0;
  for (int64_t i = 0; i < b.n; ++i) {
    const int64_t l = b.reverse ? b.n - 1 - i : i;
    if (!mask[(size_t)l] || b.dead[(size_t)l]) continue;
    b.ranges[at + 2 * (size_t)l] = b.held.size();
    b.lane = l;
    int32_t rc;
    try {
      rc = exec_out_of_line(oi, op);
    } catch (...) {
      rc = 1;
      f_.exception = std::current_exception();
    }
    b.lane = -1;
    b.ranges[at + 2 * (size_t)l + 1] = b.held.size();
    if (rc != 0) {
      b.err[(size_t)l] = f_.exception;
      f_.exception = nullptr;
      b.dead[(size_t)l] = 1;
      ++b.ndead;
    }
  }
  if (b.held.size() == first)
    b.ranges.resize(at);
  else
    b.recs.push_back({Block::kHeld, nullptr, 0, 0, at, oi});
}

// An adjoint op that adds only to cells from outside the loop that are not
// shadows runs after the block, lane by lane in trip order, on the cells
// themselves.
template <bool kBlk, bool kProf>
bool ExecT<kBlk, kProf>::block_later(const Op& op) const {
  if (op.kind != OpKind::AdjAccum) return false;
  int writes = 0;
  for (int k = 0; k < 3 && k < op.n_in; ++k)
    if (adj_writes(op, k)) {
      if (block_cell(in(op, k))) return false;
      ++writes;
    }
  return writes > 0;
}

// After an adjoint op over the block's lanes: the lanes of each shadow that
// it added to, recorded for the cell in this op's place, then cleared.
template <bool kBlk, bool kProf>
void ExecT<kBlk, kProf>::record_shadows(OpId oi, const Op& op,
                                        const uint8_t* mask) {
  Block& b = *blk_;
  for (int k = 0; k < 3 && k < op.n_in; ++k) {
    const ValueId v = in(op, k);
    if (!adj_writes(op, k) || !b.is_shadow[v.v]) continue;
    double* lanes = C(v);
    b.recs.push_back({Block::kLanes, real_cell(v), b.rec_vals.size(),
                      b.rec_masks.size(), 0, oi,
                      (op.flags & kCompensated) ? comp_of(v) : nullptr});
    b.rec_vals.insert(b.rec_vals.end(), lanes, lanes + b.n);
    const size_t rbase = b.rec_masks.size();
    b.rec_masks.resize(rbase + (size_t)b.n);
    const bool is_select = (AdjMode)op.sub == AdjMode::SelectRoute;
    const double* cv = is_select ? V(in(op, 1)) : nullptr;
    const int64_t sc = is_select && block_local(in(op, 1)) ? 1 : 0;
    const bool want = op.aux != 0;
    for (int64_t l = 0; l < b.n; ++l)
      b.rec_masks[rbase + (size_t)l] =
          (mask[l] && !b.dead[(size_t)l] &&
           (!is_select || (cv[l * sc] != 0.0) == want))
              ? 1
              : 0;
    std::fill_n(lanes, b.n, -0.0);
  }
}

template <bool kBlk, bool kProf>
void ExecT<kBlk, kProf>::block_if(const Op& op, const uint8_t* mask) {
  Block& b = *blk_;
  const ValueId c = in(op, 0);
  const double* cv = V(c);
  const int64_t sc = block_local(c) ? 1 : 0;
  uint8_t mt[kMaxBlockLanes], me[kMaxBlockLanes];
  bool any_t = false, any_e = false;
  const uint8_t* dead = b.dead.data();
  for (int64_t l = 0; l < b.n; ++l) {
    const bool on = mask[l] && !dead[l];
    const bool t = cv[l * sc] != 0.0;
    mt[l] = on && t;
    me[l] = on && !t;
    any_t |= on && t;
    any_e |= on && !t;
  }
  const Region& rt = m_.region(op, 0);
  const Region& re = m_.region(op, 1);
  const auto yield_of = [&](const Region& r) -> OpId {
    return !r.ops.empty() && m_.op(r.ops.back()).kind == OpKind::Yield
               ? r.ops.back()
               : OpId{};
  };
  // The reverse sweep pops what the forward pushed last first: the else
  // side, then the then side.
  OpId yt = yield_of(rt), ye = yield_of(re);
  if (!b.reverse && any_t) yt = run_block(rt, mt);
  if (any_e) ye = run_block(re, me);
  if (b.reverse && any_t) yt = run_block(rt, mt);
  for (int k = 0; k < op.n_out; ++k) {
    if (!yt.valid() || !ye.valid())
      throw std::logic_error("StanLIR: if without yields");
    const Op yto = m_.op(yt), yeo = m_.op(ye);
    const ValueId vt = in(yto, k), ve = in(yeo, k);
    const double *xt = V(vt), *xe = V(ve);
    const int64_t st = block_local(vt) ? 1 : 0, se = block_local(ve) ? 1 : 0;
    double* y = V(out(op, k));
    for (int64_t l = 0, n = b.n; l < n; ++l) {
      if (dead[l]) continue;
      if (mt[l])
        y[l] = xt[l * st];
      else if (me[l])
        y[l] = xe[l * se];
    }
  }
  if (op.law & kIfPushBit)
    for (int64_t l = 0, n = b.n; l < n; ++l)
      if ((mt[l] || me[l]) && !dead[l]) f_.tape.push_bit(mt[l] != 0);
}

// Tape pushes and pops of lane values, lane by lane in the block's order
// (pushes ascending in the forward, pops descending in the reverse sweep).
template <bool kBlk, bool kProf>
bool ExecT<kBlk, kProf>::block_tape_ok(const Op& op) const {
  switch (op.kind) {
    case OpKind::TapePushF64:
      for (int k = 0; k < op.n_in; ++k)
        if (m_.types[in(op, k).v].size() != 1) return false;
      return true;
    case OpKind::TapePopF64:
      for (int k = 0; k < op.n_out; ++k)
        if (!block_local(out(op, k))) return false;
      return true;
    case OpKind::TapePopBit:
      return block_local(out(op));
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Unary:
    case OpKind::Binary:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
    case OpKind::CallKernel:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::Rng:
    case OpKind::TapePushBit:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadF64:
    case OpKind::TapeReadBit:
    case OpKind::TapeReadTrip:
    case OpKind::AdjAccum:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::Copy:
    case OpKind::CheckIndex:
    case OpKind::DotRun:
    case OpKind::Count_:
      return false;
  }
  return false;
}

template <bool kBlk, bool kProf>
void ExecT<kBlk, kProf>::block_tape(const Op& op, const uint8_t* mask) {
  Block& b = *blk_;
  const int64_t n = b.n;
  uint8_t on[kMaxBlockLanes];
  int64_t count = 0;
  for (int64_t l = 0; l < n; ++l) {
    on[l] = mask[l] && !b.dead[(size_t)l];
    count += on[l];
  }
  const auto live = [&](int64_t l) { return on[l] != 0; };
  switch (op.kind) {
    case OpKind::TapePushF64: {
      f_.tape.reserve_f64(f_.tape.f64_top + b.n * op.n_in);
      double* top = f_.tape.f64 + f_.tape.f64_top;
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = in(op, k);
        const double* x = V(v);
        const int64_t step = block_local(v) ? 1 : 0;
        double* t = top + k;
        for (int64_t l = 0; l < n; ++l)
          if (live(l)) {
            *t = x[l * step];
            t += op.n_in;
          }
      }
      f_.tape.f64_top += count * op.n_in;
      return;
    }
    case OpKind::TapePopF64: {
      const int64_t popped = count;
      int64_t& pos = f_.tape.f64_top;
      if (pos < popped * op.n_out)
        throw std::logic_error("StanLIR: f64 tape underflow");
      pos -= popped * op.n_out;
      // The lowest live lane pushed first, so it sits lowest on the tape.
      for (int k = 0; k < op.n_out; ++k) {
        double* y = V(out(op, k));
        const double* t = f_.tape.f64 + pos + k;
        for (int64_t l = 0; l < n; ++l)
          if (live(l)) {
            y[l] = *t;
            t += op.n_out;
          }
      }
      return;
    }
    case OpKind::TapePopBit: {
      double* y = V(out(op));
      int64_t& pos = f_.tape.bit_top;
      if (pos < count) throw std::logic_error("StanLIR: bit tape underflow");
      pos -= count;
      for (int64_t l = 0, at = pos; l < n; ++l)
        if (live(l)) y[l] = f_.tape.bit_at(at++) ? 1.0 : 0.0;
      return;
    }
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Unary:
    case OpKind::Binary:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
    case OpKind::CallKernel:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::Rng:
    case OpKind::TapePushBit:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadF64:
    case OpKind::TapeReadBit:
    case OpKind::TapeReadTrip:
    case OpKind::AdjAccum:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::Copy:
    case OpKind::CheckIndex:
    case OpKind::DotRun:
    case OpKind::Count_:
      throw std::logic_error("StanLIR: not a tape op");
  }
}

// x[i] of a vector from outside the loop at a lane index; false (the op runs
// lane by lane, which raises each lane's error) when some index is out of
// range.
template <bool kBlk, bool kProf>
bool ExecT<kBlk, kProf>::block_extract_ok(const Op& op) const {
  return op.n_in == 2 && !block_local(in(op, 0)) && block_local(in(op, 1)) &&
         block_local(out(op)) && m_.types[in(op, 0).v].rank <= 1;
}

template <bool kBlk, bool kProf>
bool ExecT<kBlk, kProf>::block_extract(const Op& op, const uint8_t* mask) {
  Block& b = *blk_;
  const ValueId x = in(op, 0), idx = in(op, 1), y = out(op);
  const int64_t size = m_.types[x.v].size();
  const double* xv = V(x);
  const double* iv = V(idx);
  double* yv = V(y);
  for (int64_t l = 0; l < b.n; ++l) {
    if (!mask[(size_t)l] || b.dead[(size_t)l]) continue;
    const double raw = iv[l];
    if (!(raw >= 0.0 && raw < (double)size) || raw != std::trunc(raw))
      return false;
    yv[l] = xv[(int64_t)raw];
  }
  return true;
}

// An adjoint op on the lanes of `mask` alone: the op runs over the block,
// and the cells that it writes get the other lanes' elements back.
template <bool kBlk, bool kProf>
void ExecT<kBlk, kProf>::block_masked_cells(OpId oi, const Op& op,
                                            const uint8_t* mask) {
  Block& b = *blk_;
  int dsts = 1;
  if (op.kind == OpKind::AdjAccum) {
    if ((AdjMode)op.sub == AdjMode::BinaryRule) dsts = 2;
    if ((AdjMode)op.sub == AdjMode::TernaryRule) dsts = 3;
  }
  std::vector<double*> cells;
  for (int k = 0; k < dsts && k < op.n_in; ++k)
    if ((op.kind != OpKind::AdjAccum || adj_writes(op, k)) &&
        block_cell(in(op, k)))
      cells.push_back(C(in(op, k)));
  std::vector<double>& saved = b.saved;
  saved.resize(cells.size() * (size_t)b.n);
  for (size_t c = 0; c < cells.size(); ++c)
    std::copy_n(cells[c], b.n, saved.data() + c * (size_t)b.n);
  if (exec_out_of_line(oi, op) != 0)
    throw std::logic_error("StanLIR: block adjoint op failed");
  for (size_t c = 0; c < cells.size(); ++c)
    for (int64_t l = 0; l < b.n; ++l)
      if (!mask[(size_t)l] || b.dead[(size_t)l])
        cells[c][l] = saved[c * (size_t)b.n + (size_t)l];
}

template <bool kBlk, bool kProf>
OpId ExecT<kBlk, kProf>::run_block(const Region& r, const uint8_t* mask) {
  Block& b = *blk_;
  // How each op runs depends only on the loop, so it is worked out once.
  enum Plan : uint8_t {
    kUnplanned,
    kIf,
    kConst,
    kTarget,
    kTape,
    kExtract,
    kLater,
    kVector,
    kLanes
  };
  int64_t live = -1;
  if constexpr (kProf) prof_->last = profile_ticks();
  for (OpId oi : r.ops) {
    const Op op = m_.op(oi);
    if (op.kind == OpKind::Yield) return oi;
    if (live < 0) {
      live = 0;
      for (int64_t l = 0; l < b.n; ++l)
        live += mask[(size_t)l] && !b.dead[(size_t)l];
    }
    if (live == 0) continue;
    uint8_t& plan = b.plan[oi.v];
    if (plan == kUnplanned) {
      b.planned.push_back(oi.v);
      plan = op.kind == OpKind::If                                ? kIf
             : op.kind == OpKind::Const && block_local(out(op))   ? kConst
             : op.kind == OpKind::TargetAdd                       ? kTarget
             : block_tape_ok(op)                                  ? kTape
             : op.kind == OpKind::Extract && block_extract_ok(op) ? kExtract
             : block_later(op)                                    ? kLater
             : block_vector(op)                                   ? kVector
                                                                  : kLanes;
    }
    const size_t dead_before = b.ndead;
    // The profile times the op around this; the plain instantiation runs
    // it as it is.
    const auto run = [&]() __attribute__((always_inline)) {
      switch (plan) {
        case kIf:
          block_if(op, mask);
          break;
        case kConst:
          // Not from the prefilled frame: the lanes live in the block's bank.
          std::fill_n(V(out(op)), b.n, m_.pool[op.aux]);
          break;
        case kTarget: {
          // A value from outside the loop (a constant that the recorder
          // shares) adds all its elements on each live trip.
          b.targets.push_back({V(in(op, 0)), b.target_masks.size(),
                               (op.flags & kCompensated) != 0,
                               block_local(in(op, 0)) ? 0 : L(in(op, 0))});
          const size_t tbase = b.target_masks.size();
          b.target_masks.resize(tbase + (size_t)b.n);
          for (int64_t l = 0; l < b.n; ++l)
            b.target_masks[tbase + (size_t)l] =
                (mask[l] && !b.dead[(size_t)l]) ? 1 : 0;
          break;
        }
        case kTape:
          block_tape(op, mask);
          break;
        case kExtract:
          if (!block_extract(op, mask)) block_lanes(oi, op, mask);
          break;
        case kLater: {
          b.recs.push_back(
              {Block::kLater, nullptr, 0, b.rec_masks.size(), 0, oi});
          const size_t rbase = b.rec_masks.size();
          b.rec_masks.resize(rbase + (size_t)b.n);
          for (int64_t l = 0; l < b.n; ++l)
            b.rec_masks[rbase + (size_t)l] =
                (mask[l] && !b.dead[(size_t)l]) ? 1 : 0;
          break;
        }
        case kVector: {
          if (live < b.n &&
              (op.kind == OpKind::AdjZero || op.kind == OpKind::AdjAccum)) {
            // Over the whole block, then the other lanes' cells put back.
            block_masked_cells(oi, op, mask);
            if (op.kind == OpKind::AdjAccum) record_shadows(oi, op, mask);
            break;
          }
          // An op that fails on some lane (a checked log1p, say) runs again
          // lane by lane, which gives each lane its own error.
          bool failed = false;
          try {
            failed = exec_out_of_line(oi, op) != 0;
          } catch (...) {
            failed = true;
          }
          if (failed) {
            f_.exception = nullptr;
            block_lanes(oi, op, mask);
          } else if (op.kind == OpKind::AdjAccum) {
            record_shadows(oi, op, mask);
          }
          break;
        }
        default:
          block_lanes(oi, op, mask);
          break;
      }
    };
    if constexpr (kProf) {
      ProfileScope timed(prof_, oi.v, f_.tape, (uint64_t)live);
      run();
    } else {
      run();
    }
    if (b.ndead != dead_before) live = -1;
  }
  return OpId{};
}

// The block's recorded additions to cells from outside the loop, lane by
// lane in trip order (exec_block_for). The ops that run now (kLater) see
// the shadows' own cells.
template <bool kBlk, bool kProf>
bool ExecT<kBlk, kProf>::try_chunk_reduce_block(ExecT<true, kProf>& lanes) {
  Block& b = *lanes.blk_;
  double tent_lp = f_.lp;
  double tent_lp_comp = f_.lp_comp;
  for (const auto& t : b.targets) {
    double buf[kBlockLanes];
    bool any_taken = false;
    const uint8_t* m = b.target_masks.data() + t.mask;
    if (t.len == 0) {
      for (int64_t l = 0; l < kBlockLanes; ++l) {
        if (m[l]) {
          buf[l] = t.value[l];
          any_taken = true;
        } else {
          buf[l] = -0.0;
        }
      }
    } else {
      const double v = t.value[0];
      for (int64_t l = 0; l < kBlockLanes; ++l) {
        if (m[l]) {
          buf[l] = v;
          any_taken = true;
        } else {
          buf[l] = -0.0;
        }
      }
    }
    if (any_taken) {
      const double cs = chunk_reduce_64_plain(buf);
      if (t.fold) {
        if (!try_combine_chunk_comp(tent_lp, tent_lp_comp, cs, tent_lp,
                                    tent_lp_comp))
          return false;
      } else {
        if (!try_combine_chunk_plain(tent_lp, cs, tent_lp)) return false;
      }
    }
  }

  b.tent_cells.clear();
  auto get_cell = [&](double* cell, double* comp) -> Block::TentCell& {
    for (auto& tc : b.tent_cells) {
      if (tc.cell == cell) {
        if (comp && !tc.comp) {
          tc.comp = comp;
          tc.e = *comp;
        }
        return tc;
      }
    }
    b.tent_cells.push_back({cell, comp, *cell, comp ? *comp : 0.0});
    return b.tent_cells.back();
  };

  for (const Block::Rec& r : b.recs) {
    switch (r.kind) {
      case Block::kLanes: {
        double buf[kBlockLanes];
        bool any_taken = false;
        const double* rv = b.rec_vals.data() + r.vals;
        const uint8_t* rm = b.rec_masks.data() + r.mask;
        for (int64_t l = 0; l < kBlockLanes; ++l) {
          if (rm[l]) {
            buf[l] = rv[l];
            any_taken = true;
          } else {
            buf[l] = -0.0;
          }
        }
        if (any_taken) {
          Block::TentCell& tc = get_cell(r.cell, r.comp);
          const double cs = chunk_reduce_64_plain(buf);
          if (r.comp) {
            if (!try_combine_chunk_comp(tc.s, tc.e, cs, tc.s, tc.e))
              return false;
          } else {
            if (!try_combine_chunk_plain(tc.s, cs, tc.s)) return false;
          }
        }
        break;
      }
      case Block::kHeld: {
        size_t max_occ = 0;
        for (int64_t l = 0; l < kBlockLanes; ++l) {
          const size_t h = b.ranges[r.at + 2 * (size_t)l];
          const size_t e = b.ranges[r.at + 2 * (size_t)l + 1];
          if (e - h > max_occ) max_occ = e - h;
        }
        for (size_t occ = 0; occ < max_occ; ++occ) {
          double buf[kBlockLanes];
          bool any_taken = false;
          double* cell = nullptr;
          double* comp = nullptr;
          for (int64_t l = 0; l < kBlockLanes; ++l) {
            const size_t h = b.ranges[r.at + 2 * (size_t)l];
            const size_t e = b.ranges[r.at + 2 * (size_t)l + 1];
            if (h + occ < e) {
              const Block::Held& a = b.held[h + occ];
              buf[l] = a.vals[0];
              cell = a.cell;
              comp = a.comp;
              any_taken = true;
            } else {
              buf[l] = -0.0;
            }
          }
          if (any_taken) {
            Block::TentCell& tc = get_cell(cell, comp);
            const double cs = chunk_reduce_64_plain(buf);
            if (comp) {
              if (!try_combine_chunk_comp(tc.s, tc.e, cs, tc.s, tc.e))
                return false;
            } else {
              if (!try_combine_chunk_plain(tc.s, cs, tc.s)) return false;
            }
          }
        }
        break;
      }
      case Block::kLater:
        break;
    }
  }

  // All combined reductions are finite: commit atomically.
  if (!b.targets.empty()) {
    f_.lp = tent_lp;
    f_.lp_comp = tent_lp_comp;
  }
  for (const auto& tc : b.tent_cells) {
    *tc.cell = tc.s;
    if (tc.comp) *tc.comp = tc.e;
  }
  return true;
}

template <bool kBlk, bool kProf>
void ExecT<kBlk, kProf>::flush_block(ExecT<true, kProf>& lanes, int64_t stop_i,
                                     bool later_only) {
  Block& b = *lanes.blk_;
  for (const auto& sh : b.shadows) b.coff[sh.v.v] = -1;
  b.flushing = true;
  struct Restore {
    Block& b;
    ~Restore() {
      b.flushing = false;
      b.lane = -1;
    }
  } restore{b};
  const int64_t limit = stop_i < b.n ? stop_i + 1 : b.n;
  if (later_only) {
    for (const Block::Rec& r : b.recs) {
      if (r.kind != Block::kLater) continue;
      for (int64_t l = 0; l < kBlockLanes; ++l) {
        if (!b.rec_masks[r.mask + (size_t)l]) continue;
        b.lane = l;
        lanes.exec_out_of_line(r.op, m_.op(r.op));
        b.lane = -1;
      }
    }
  } else {
    for (int64_t i = 0; i < limit; ++i) {
      const int64_t l = b.reverse ? b.n - 1 - i : i;
      for (const Block::Rec& r : b.recs) {
        switch (r.kind) {
          case Block::kLanes:
            if (!b.rec_masks[r.mask + (size_t)l]) break;
            if (r.comp)
              fold_add(*r.cell, b.rec_vals[r.vals + (size_t)l], *r.comp);
            else
              *r.cell += b.rec_vals[r.vals + (size_t)l];
            break;
          case Block::kHeld:
            for (size_t h = b.ranges[r.at + 2 * (size_t)l],
                        e = b.ranges[r.at + 2 * (size_t)l + 1];
                 h < e; ++h) {
              const Block::Held& a = b.held[h];
              if (a.ow)
                std::copy_n(a.vals, a.len, a.cell);
              else if (a.comp)
                for (int64_t k = 0; k < a.len; ++k)
                  fold_add(a.cell[k], a.vals[k], a.comp[k]);
              else
                for (int64_t k = 0; k < a.len; ++k) a.cell[k] += a.vals[k];
            }
            break;
          case Block::kLater:
            if (!b.rec_masks[r.mask + (size_t)l]) break;
            b.lane = l;
            lanes.exec_out_of_line(r.op, m_.op(r.op));
            b.lane = -1;
            break;
        }
      }
    }
  }
  for (const auto& sh : b.shadows) b.coff[sh.v.v] = sh.lanes - b.cbank.data();
}

// Whether a block loop's full 64-lane blocks use the stdlib::block_* math
// functions. This is the decision of rust/stanli_jit/src/lower.rs
// analyze_block_simd (whether the JIT runs the body as SIMD blocks, which call
// the same functions), rule for rule, so that both engines give the same bits.
// Cells are compared by adjoint storage offset, as the JIT does, so that
// values sharing a cell get the same answer. Explicit non-contracted Fma is
// unconditionally refused by both engines so kForChunkReduce eligibility is
// architecture-independent; the only remaining JIT-only refusal (ToI32 without
// native rounding) occurs on x86-64 builds without SSE4.1.
bool block_simd_eligible(const Module& m, const Function& fn, uint32_t body_reg,
                         BlockRun& blk) {
  constexpr int64_t kNo = std::numeric_limits<int64_t>::min();
  const Region& body = m.regions[body_reg];
  if (body.ops.empty() || body.ops.size() > 256 || body.args.size() != 1)
    return false;
  const ValueId iv_val = body.args[0];
  const auto len = [&](ValueId v) { return (int64_t)m.types[v.v].size(); };
  if (len(iv_val) != 1) return false;
  const auto has_c = [&](ValueId v) {
    return v.v < fn.val_to_adj_cell.size() && fn.val_to_adj_cell[v.v] != kNone;
  };
  const auto adj_offset = [&](ValueId v) -> int64_t {
    if (!has_c(v)) return kNo;
    const uint32_t c = fn.val_to_adj_cell[v.v];
    if (c >= fn.adj_cell_offset.size()) return kNo;
    const int64_t at = fn.adj_cell_offset[c];
    if (at < 0 || at + len(v) > fn.n_adj) return kNo;
    return at;
  };
  const auto comp_offset = [&](ValueId v) -> int64_t {
    if (!has_c(v) || fn.comp_cell.empty()) return kNo;
    const uint32_t ci = fn.val_to_adj_cell[v.v];
    if (ci >= fn.comp_cell.size()) return kNo;
    const uint32_t ec = fn.comp_cell[ci];
    if (ec == kNone || ec >= fn.adj_cell_offset.size()) return kNo;
    return fn.adj_cell_offset[ec];
  };
  auto is_empty = [&](uint32_t r) {
    const auto& rops = m.regions[r].ops;
    return rops.empty() ||
           (rops.size() == 1 && m.op(rops[0]).kind == OpKind::Yield &&
            m.op(rops[0]).n_in == 0);
  };
  auto is_reject_only = [&](uint32_t r) {
    bool has_rej = false;
    for (OpId oi : m.regions[r].ops) {
      const Op x = m.op(oi);
      if (x.kind == OpKind::Reject)
        has_rej = true;
      else if (x.kind == OpKind::Const ||
               (x.kind == OpKind::Yield && x.n_in == 0)) {
      } else
        return false;
    }
    return has_rej;
  };

  // Values of the body (an Extract's base must come from outside), values
  // defined by its ops, the offsets of its own cells, each value's affine
  // offset from the induction variable and each integer constant.
  std::vector<uint8_t>& body_vals = blk.simd_vals;
  std::vector<uint8_t>& defined = blk.simd_defined;
  std::vector<int64_t>& cells = blk.simd_cells;
  std::vector<int64_t>& aff = blk.simd_affine;
  std::vector<int64_t>& cint = blk.simd_cint;
  body_vals.assign(m.types.size(), 0);
  defined.assign(m.types.size(), 0);
  aff.assign(m.types.size(), kNo);
  cint.assign(m.types.size(), kNo);
  cells.clear();
  const auto is_cell = [&](int64_t off) {
    return std::binary_search(cells.begin(), cells.end(), off);
  };
  const auto add_cell = [&](int64_t off) {
    const auto it = std::lower_bound(cells.begin(), cells.end(), off);
    if (it == cells.end() || *it != off) cells.insert(it, off);
  };
  body_vals[iv_val.v] = 1;
  aff[iv_val.v] = 0;

  const auto note_outs = [&](const Op& x) {
    for (int k = 0; k < x.n_out; ++k) {
      const ValueId y = m.out(x, k);
      if (len(y) != 1) return false;
      defined[y.v] = 1;
      if (has_c(y)) {
        const int64_t off = adj_offset(y);
        if (off == kNo) return false;
        add_cell(off);
      }
    }
    return true;
  };
  for (OpId oi : body.ops) {
    const Op x = m.op(oi);
    if (!note_outs(x)) return false;
    if (x.kind == OpKind::If && x.n_regions == 2 && x.n_out > 0)
      for (uint32_t r = x.first_region; r < x.first_region + 2; ++r)
        for (OpId ri : m.regions[r].ops)
          if (!note_outs(m.op(ri))) return false;
  }
  for (OpId oi : body.ops) {
    const Op x = m.op(oi);
    if (x.kind == OpKind::AdjZero && x.n_in == 1) {
      const ValueId v = m.in(x, 0);
      if (len(v) != 1 || !defined[v.v]) return false;
      const int64_t off = adj_offset(v);
      if (off == kNo) return false;
      add_cell(off);
    }
    if (x.kind == OpKind::AdjRead && x.n_in == 1) {
      const int64_t off = adj_offset(m.in(x, 0));
      if (off == kNo || !is_cell(off)) return false;
    }
  }

  // The tiles of values other than the induction variable.
  size_t n_vals = 0;
  const auto check_pure = [&](uint32_t r) {
    const auto& rops = m.regions[r].ops;
    if (rops.empty() || rops.size() > 32) return false;
    for (size_t i = 0; i < rops.size(); ++i) {
      const Op x = m.op(rops[i]);
      if (x.kind == OpKind::Yield) return i + 1 == rops.size();
      if (x.flags & kMayThrow) return false;
      const auto lens1 = [&] {
        for (int k = 0; k < x.n_in; ++k)
          if (len(m.in(x, k)) != 1) return false;
        for (int k = 0; k < x.n_out; ++k)
          if (len(m.out(x, k)) != 1) return false;
        return true;
      };
      switch (x.kind) {
        case OpKind::Const:
          if (x.n_out != 1 || !lens1()) return false;
          body_vals[m.out(x, 0).v] = 1;
          continue;
        case OpKind::Unary: {
          const auto u = (UnaryOp)x.sub;
          if (x.n_in != 1 || x.n_out != 1 || !lens1() ||
              (u != UnaryOp::Neg && u != UnaryOp::Fabs && u != UnaryOp::Sqrt &&
               u != UnaryOp::Square && u != UnaryOp::Inv &&
               u != UnaryOp::INeg && u != UnaryOp::Not))
            return false;
          break;
        }
        case OpKind::Binary: {
          const auto b = (BinaryOp)x.sub;
          if (x.n_in != 2 || x.n_out != 1 || !lens1() ||
              (b != BinaryOp::Add && b != BinaryOp::Sub && b != BinaryOp::Mul &&
               b != BinaryOp::Div && b != BinaryOp::IAdd &&
               b != BinaryOp::ISub && b != BinaryOp::IMul &&
               b != BinaryOp::And && b != BinaryOp::Or))
            return false;
          break;
        }
        case OpKind::Ternary:
          if (x.n_in != 3 || x.n_out != 1 || !lens1() ||
              (TernaryOp)x.sub != TernaryOp::Fma ||
              (x.aux & kFmaContracted) == 0)
            return false;
          break;
        case OpKind::Cmp:
          if (x.n_in != 2 || x.n_out != 1 || !lens1() ||
              x.sub > (uint16_t)CmpOp::Ne)
            return false;
          break;
        case OpKind::Select:
          if (x.n_in != 3 || x.n_out != 1 || !lens1()) return false;
          break;
        case OpKind::Cast:
          // CastOp::ToI32 may throw on NaN/out-of-range, so do not admit it
          // in a pure If arm.
          if (x.n_in != 1 || x.n_out != 1 || !lens1() ||
              ((CastOp)x.sub != CastOp::ToF64 && (CastOp)x.sub != CastOp::ToI1))
            return false;
          break;
        default:
          return false;
      }
      body_vals[m.out(x, 0).v] = 1;
      ++n_vals;
    }
    return false;
  };

  // An affine offset constant must be an exact i32 (see lower.rs).
  const auto int_const = [](double c) -> int64_t {
    if (std::isfinite(c) && c == std::trunc(c) &&
        c >= (double)std::numeric_limits<int32_t>::min() &&
        c <= (double)std::numeric_limits<int32_t>::max())
      return (int64_t)c;
    return kNo;
  };
  // The offset of each write to a shadow (a scalar cell from outside the
  // loop), and the compensation offset of each shadow's first compensated
  // write.
  std::vector<int64_t>& shadow = blk.simd_shadow;
  std::vector<std::pair<int64_t, int64_t>>& comp_first = blk.simd_comp;
  shadow.clear();
  comp_first.clear();
  // Indexed outer destinations: (offset, length, affine offset).
  std::vector<std::array<int64_t, 3>>& index = blk.simd_index;
  index.clear();
  std::vector<std::pair<uint32_t, int64_t>>& checked_idx = blk.simd_checked_idx;
  checked_idx.clear();
  bool seen_direct_outer = false;
  size_t work = 0;
  const auto lens = [&](const Op& x, int first, int count) {
    for (int k = first; k < first + count; ++k)
      if (len(m.in(x, k)) != 1) return false;
    return true;
  };
  for (OpId oi : body.ops) {
    const Op x = m.op(oi);
    switch (x.kind) {
      case OpKind::Const: {
        if (x.n_out != 1) return false;
        const ValueId y = m.out(x, 0);
        body_vals[y.v] = 1;
        cint[y.v] = int_const(m.pool[x.aux]);
        break;
      }
      case OpKind::Yield:
        if (x.n_in != 0) return false;
        break;
      case OpKind::Unary: {
        if (x.n_in != 1 || x.n_out != 1 || (x.flags & kMayThrow) ||
            !lens(x, 0, 1))
          return false;
        const auto u = (UnaryOp)x.sub;
        if (u != UnaryOp::Neg && u != UnaryOp::Fabs && u != UnaryOp::Sqrt &&
            u != UnaryOp::Square && u != UnaryOp::Inv && u != UnaryOp::INeg &&
            u != UnaryOp::Not && u != UnaryOp::Log && u != UnaryOp::Exp &&
            !(u == UnaryOp::Log1p && x.aux == 0) && u != UnaryOp::Log1m &&
            u != UnaryOp::Lgamma && u != UnaryOp::Digamma &&
            u != UnaryOp::Erfc && u != UnaryOp::Log1pExp &&
            u != UnaryOp::InvLogit)
          return false;
        body_vals[m.out(x, 0).v] = 1;
        ++n_vals;
        ++work;
        break;
      }
      case OpKind::Binary: {
        if (x.n_in != 2 || x.n_out != 1 || (x.flags & kMayThrow) ||
            !lens(x, 0, 2))
          return false;
        const ValueId a = m.in(x, 0), b = m.in(x, 1), y = m.out(x, 0);
        const auto bop = (BinaryOp)x.sub;
        if (bop != BinaryOp::Add && bop != BinaryOp::Sub &&
            bop != BinaryOp::Mul && bop != BinaryOp::Div &&
            bop != BinaryOp::IAdd && bop != BinaryOp::ISub &&
            bop != BinaryOp::IMul && bop != BinaryOp::And &&
            bop != BinaryOp::Or && bop != BinaryOp::Pow &&
            bop != BinaryOp::Lbeta)
          return false;
        if (bop == BinaryOp::IAdd && aff[a.v] != kNo && cint[b.v] != kNo)
          aff[y.v] = (int64_t)(int32_t)((uint32_t)(int32_t)aff[a.v] +
                                        (uint32_t)(int32_t)cint[b.v]);
        else if (bop == BinaryOp::IAdd && cint[a.v] != kNo && aff[b.v] != kNo)
          aff[y.v] = (int64_t)(int32_t)((uint32_t)(int32_t)cint[a.v] +
                                        (uint32_t)(int32_t)aff[b.v]);
        else if (bop == BinaryOp::ISub && aff[a.v] != kNo && cint[b.v] != kNo)
          aff[y.v] = (int64_t)(int32_t)((uint32_t)(int32_t)aff[a.v] -
                                        (uint32_t)(int32_t)cint[b.v]);
        body_vals[y.v] = 1;
        ++n_vals;
        ++work;
        break;
      }
      case OpKind::Ternary:
        if (x.n_in != 3 || x.n_out != 1 || (TernaryOp)x.sub != TernaryOp::Fma ||
            (x.aux & kFmaContracted) == 0 || !lens(x, 0, 3))
          return false;
        body_vals[m.out(x, 0).v] = 1;
        ++n_vals;
        ++work;
        break;
      case OpKind::Cmp:
        if (x.n_in != 2 || x.n_out != 1 || x.sub > (uint16_t)CmpOp::Ne ||
            !lens(x, 0, 2))
          return false;
        body_vals[m.out(x, 0).v] = 1;
        ++n_vals;
        ++work;
        break;
      case OpKind::Select:
        if (x.n_in != 3 || x.n_out != 1 || !lens(x, 0, 3)) return false;
        body_vals[m.out(x, 0).v] = 1;
        ++n_vals;
        ++work;
        break;
      case OpKind::Cast:
        if (x.n_in != 1 || x.n_out != 1) return false;
        if ((CastOp)x.sub == CastOp::ToI32 && seen_direct_outer) return false;
#if !defined(__aarch64__) && !defined(__SSE4_1__)
        if ((CastOp)x.sub == CastOp::ToI32) return false;
#endif
        if (!lens(x, 0, 1) ||
            ((CastOp)x.sub != CastOp::ToF64 && (CastOp)x.sub != CastOp::ToI1 &&
             (CastOp)x.sub != CastOp::ToI32))
          return false;
        body_vals[m.out(x, 0).v] = 1;
        ++n_vals;
        ++work;
        break;
      case OpKind::Extract: {
        if (seen_direct_outer || x.n_in != 2 || x.n_out != 1) return false;
        const ValueId base = m.in(x, 0), idx = m.in(x, 1);
        if (body_vals[base.v] || len(idx) != 1) return false;
        if (len(base) > std::numeric_limits<int32_t>::max()) return false;
        checked_idx.push_back({idx.v, len(base)});
        body_vals[m.out(x, 0).v] = 1;
        ++n_vals;
        ++work;
        break;
      }
      case OpKind::CheckIndex:
        if (seen_direct_outer || x.n_in != 1 || x.n_out != 1 || !lens(x, 0, 1))
          return false;
        body_vals[m.out(x, 0).v] = 1;
        ++n_vals;
        break;
      case OpKind::If: {
        // A branch bit pushed per trip is a tape effect that the JIT's SIMD
        // schedules do not reproduce.
        if (x.n_in != 1 || x.n_regions != 2 || (x.law & kIfPushBit) ||
            !lens(x, 0, 1))
          return false;
        const uint32_t rt = x.first_region, re = x.first_region + 1;
        if (x.n_out == 0) {
          if (seen_direct_outer) return false;
          if (!((is_reject_only(rt) && is_empty(re)) ||
                (is_empty(rt) && is_reject_only(re))))
            return false;
        } else {
          if (!check_pure(rt) || !check_pure(re)) return false;
          for (int k = 0; k < x.n_out; ++k) body_vals[m.out(x, k).v] = 1;
          n_vals += (size_t)x.n_out;
          ++work;
        }
        break;
      }
      case OpKind::TargetAdd:
        if (x.n_in != 1 || !lens(x, 0, 1)) return false;
        ++work;
        break;
      case OpKind::AdjZero: {
        if (x.n_in != 1) return false;
        const ValueId v = m.in(x, 0);
        const int64_t off = adj_offset(v);
        if (off == kNo || !defined[v.v] || !is_cell(off)) return false;
        break;
      }
      case OpKind::AdjRead: {
        if (x.n_in != 1 || x.n_out != 1) return false;
        const int64_t off = adj_offset(m.in(x, 0));
        if (off == kNo || !is_cell(off)) return false;
        body_vals[m.out(x, 0).v] = 1;
        ++n_vals;
        break;
      }
      case OpKind::AdjAccum: {
        // An overwriting write (kAdjOverwrite) stores instead of adding; the
        // JIT's SIMD schedules only add.
        if (x.flags & kAdjOverwrite) return false;
        ++work;
        const bool comp = (x.flags & kCompensated) != 0;
        const bool is_assign = (AdjMode)x.sub == AdjMode::Assign;
        // A destination is the body's own cell (by storage offset) or a
        // scalar cell from outside the loop, which gets a shadow.
        const auto reg_dst = [&](ValueId d) {
          const int64_t off = adj_offset(d);
          if (off == kNo) return false;
          if (is_cell(off)) return defined[d.v] != 0;
          if (is_assign || len(d) != 1) return false;
          // Compensated writes to one shadow must share its compensation.
          if (comp) {
            const int64_t coff = comp_offset(d);
            const auto it =
                std::find_if(comp_first.begin(), comp_first.end(),
                             [&](const auto& s) { return s.first == off; });
            if (it == comp_first.end())
              comp_first.push_back({off, coff});
            else if (it->second != coff)
              return false;
          }
          shadow.push_back(off);
          return true;
        };
        switch ((AdjMode)x.sub) {
          case AdjMode::Whole:
          case AdjMode::Assign:
            if (x.n_in != 2 || !lens(x, 1, 1) || !reg_dst(m.in(x, 0)))
              return false;
            break;
          case AdjMode::Lp:
            if (x.n_in != 1 || !reg_dst(m.in(x, 0))) return false;
            break;
          case AdjMode::SelectRoute:
            if (x.n_in != 3 || !lens(x, 1, 2) || !reg_dst(m.in(x, 0)))
              return false;
            break;
          case AdjMode::Index: {
            if (x.n_in != 3 || comp) return false;
            // AdjAccum::Index operand order: (dst, val, idx).
            const ValueId d = m.in(x, 0), v = m.in(x, 1), idx = m.in(x, 2);
            const int64_t d_off = adj_offset(d);
            if (d_off == kNo) return false;
            if (len(d) <= 1 || len(d) > std::numeric_limits<int32_t>::max() ||
                len(idx) != 1 || len(v) != 1)
              return false;
            const int64_t a = aff[idx.v];
            if (a == kNo && seen_direct_outer) {
              bool idx_proven = false;
              for (const auto& ci : checked_idx) {
                if (ci.first == idx.v && ci.second <= len(d)) {
                  idx_proven = true;
                  break;
                }
              }
              if (!idx_proven) return false;
            }
            index.push_back({d_off, len(d), a});
            seen_direct_outer = true;
            break;
          }
          case AdjMode::UnaryRule: {
            if (x.n_in < 4) return false;
            const auto u = (UnaryOp)(x.aux & 0xFFFFu);
            if (u != UnaryOp::Neg && u != UnaryOp::Exp && u != UnaryOp::Log &&
                u != UnaryOp::Log1p && u != UnaryOp::Log1m &&
                u != UnaryOp::Lgamma && u != UnaryOp::Log1pExp &&
                u != UnaryOp::Sqrt && u != UnaryOp::Square &&
                u != UnaryOp::Inv && u != UnaryOp::Fabs &&
                u != UnaryOp::Floor && u != UnaryOp::Ceil &&
                u != UnaryOp::Trunc && u != UnaryOp::Round &&
                u != UnaryOp::INeg && u != UnaryOp::Not && u != UnaryOp::IAbs)
              return false;
            if (!lens(x, 1, 3) || !reg_dst(m.in(x, 0))) return false;
            break;
          }
          case AdjMode::BinaryRule: {
            if (x.n_in < 6) return false;
            const auto bop = (BinaryOp)(x.aux & 0xFFFFu);
            if (bop != BinaryOp::Add && bop != BinaryOp::Sub &&
                bop != BinaryOp::Mul && bop != BinaryOp::Div)
              return false;
            if (!lens(x, 2, 4)) return false;
            const bool act_a = ((x.aux >> 16) & 1u) != 0;
            const bool act_b = ((x.aux >> 17) & 1u) != 0;
            if (act_a && !reg_dst(m.in(x, 0))) return false;
            if (act_b && !reg_dst(m.in(x, 1))) return false;
            break;
          }
          case AdjMode::TernaryRule: {
            if (x.n_in < 8 || (TernaryOp)(x.aux & 0xFFFFu) != TernaryOp::Fma)
              return false;
            if (!lens(x, 3, 5)) return false;
            const bool act_a = ((x.aux >> 16) & 1u) != 0;
            const bool act_b = ((x.aux >> 17) & 1u) != 0;
            const bool act_c = ((x.aux >> 18) & 1u) != 0;
            if (act_a && !reg_dst(m.in(x, 0))) return false;
            if (act_b && !reg_dst(m.in(x, 1))) return false;
            if (act_c && !reg_dst(m.in(x, 2))) return false;
            break;
          }
          default:
            return false;
        }
        break;
      }
      default:
        return false;
    }
  }
  // An indexed destination may not overlap the body's cells, a shadow, or
  // another indexed destination at a different effective offset.
  for (size_t a = 0; a < index.size(); ++a) {
    const int64_t ioff = index[a][0], iend = ioff + index[a][1];
    for (int64_t c : cells)
      if (c >= ioff && c < iend) return false;
    for (int64_t s : shadow)
      if (s >= ioff && s < iend) return false;
    for (size_t b = a + 1; b < index.size(); ++b) {
      const int64_t joff = index[b][0], jend = joff + index[b][1];
      if (ioff < jend && joff < iend &&
          (index[a][2] == kNo || index[b][2] == kNo ||
           ioff + index[a][2] != joff + index[b][2]))
        return false;
    }
  }
  if (work == 0) return false;
  // The JIT's stack budget: value tiles, the induction variable, cells,
  // shadows and two scratch tiles, 512 bytes each.
  const size_t n_tiles = n_vals + 1 + cells.size() + shadow.size() + 2;
  return n_tiles * 512 <= 512 * 1024;
}

template <bool kBlk, bool kProf>
int32_t ExecT<kBlk, kProf>::exec_block_for(OpId loop_oi, const Op& op) {
  const Region& body = m_.region(op, 0);
  // The loop's state comes from a pool per thread (one per nesting depth:
  // a function that the body calls may run a block loop too), so that
  // running a loop allocates nothing once the buffers have grown. The maps
  // and plans are -1 and 0 between loops; a loop clears what it sets.
  static thread_local std::vector<std::unique_ptr<Block>> pool;
  static thread_local size_t depth = 0;
  if (pool.size() <= depth) pool.push_back(std::make_unique<Block>());
  Block& b = *pool[depth];
  if (b.voff.size() < m_.types.size()) {
    b.voff.resize(m_.types.size(), -1);
    b.coff.resize(m_.types.size(), -1);
    b.is_shadow.resize(m_.types.size(), 0);
  }
  if (b.plan.size() < m_.num_ops()) b.plan.resize(m_.num_ops(), 0);
  b.set.clear();
  b.planned.clear();
  b.shadows.clear();
  b.lane = -1;
  b.reverse = (op.law & kForReverse) != 0;
  int64_t lo = 0, trip;
  if (b.reverse) {
    trip = (int64_t)V(in(op, 0))[0];
  } else {
    lo = (int64_t)V(in(op, 0))[0];
    trip = std::max<int64_t>(0, (int64_t)V(in(op, 1))[0] - lo + 1);
    if (body.args.size() != 1 || op.n_out != 0)
      throw std::logic_error("StanLIR: a block loop carries values");
  }
  auto is_const_bound = [&](ValueId v) {
    for (OpId oi : m_.region(fn_.body).ops) {
      const Op def = m_.op(oi);
      if (def.n_out == 1 && m_.out(def, 0) == v)
        return def.kind == OpKind::Const;
    }
    return false;
  };
  b.vec_n = (!b.reverse && (op.law & kLoopPushTrip) == 0 && trip > 8 &&
             trip < kBlockLanes && is_const_bound(in(op, 0)) &&
             is_const_bound(in(op, 1)))
                ? (trip & ~int64_t{3})
                : kBlockLanes;
  b.simd_math = !b.reverse && (op.law & kLoopPushTrip) == 0 &&
                trip >= b.vec_n && lo >= std::numeric_limits<int32_t>::min() &&
                lo <= std::numeric_limits<int32_t>::max() &&
                trip <= (int64_t)std::numeric_limits<int32_t>::max() - lo + 1 &&
                block_simd_eligible(m_, fn_, op.first_region, b);
  b.chunk_reduce =
      b.simd_math && b.vec_n == kBlockLanes && (op.law & kForChunkReduce) != 0;
  const int64_t B = b.simd_math ? b.vec_n : kBlockLanes;
  struct Reset {
    Block& b;
    size_t& depth;
    ~Reset() {
      for (uint32_t v : b.set) {
        b.voff[v] = b.coff[v] = -1;
        b.is_shadow[v] = 0;
      }
      for (uint32_t oi : b.planned) b.plan[oi] = 0;
      std::fill(b.err.begin(), b.err.end(), nullptr);
      --depth;
    }
  } reset{b, depth};
  ++depth;
  std::vector<uint32_t>& set = b.set;
  int64_t nv = 0, nc = 0;
  const auto scalar = [&](ValueId v) {
    if (m_.types[v.v].size() != 1)
      throw std::logic_error("StanLIR: a block loop's value is not a scalar");
  };
  b.local_cells.clear();
  const auto assign_local_cell = [&](ValueId v) {
    if (b.coff[v.v] >= 0 || !has_cell(v)) return;
    scalar(v);
    const int64_t off = fn_.adj_cell_offset[fn_.val_to_adj_cell[v.v]];
    for (const auto& [co, to] : b.local_cells) {
      if (co == off) {
        b.coff[v.v] = to;
        set.push_back(v.v);
        return;
      }
    }
    const int64_t to = nc++ * B;
    b.local_cells.push_back({off, to});
    b.coff[v.v] = to;
    set.push_back(v.v);
  };
  std::vector<uint32_t>& regions = b.regions;
  regions.assign(1, op.first_region);
  bool has_adj = false;
  while (!regions.empty()) {
    const Region& r = m_.regions[regions.back()];
    regions.pop_back();
    for (ValueId a : r.args)
      if (b.voff[a.v] < 0) {
        scalar(a);
        b.voff[a.v] = nv++ * B;
        set.push_back(a.v);
      }
    for (OpId oi : r.ops) {
      const Op x = m_.op(oi);
      if (x.kind == OpKind::For || x.kind == OpKind::While)
        throw std::logic_error("StanLIR: a block loop holds a loop");
      if (x.kind == OpKind::AdjZero || x.kind == OpKind::AdjRead ||
          x.kind == OpKind::AdjAccum ||
          (x.kind == OpKind::CallKernel &&
           x.sub >= (uint16_t)KernelCall::BackwardPop))
        has_adj = true;
      for (int k = 0; k < x.n_regions; ++k)
        regions.push_back(x.first_region + (uint32_t)k);
      for (int k = 0; k < x.n_out; ++k) {
        const ValueId y = out(x, k);
        if (b.voff[y.v] < 0) {
          scalar(y);
          b.voff[y.v] = nv++ * B;
          set.push_back(y.v);
        }
      }
      if (x.kind == OpKind::AdjZero && x.n_in >= 1) assign_local_cell(in(x, 0));
    }
  }
  // In the reverse sweep, the cells of the forward body's values; in a fused
  // forward+reverse block loop, the cells of this body's own values.
  const uint32_t cell_reg = b.reverse ? (op.aux > 0 ? op.aux - 1 : kNone)
                                      : (has_adj ? op.first_region : kNone);
  if (cell_reg != kNone) {
    std::vector<uint32_t>& fwd = b.regions;
    fwd.assign(1, cell_reg);
    while (!fwd.empty()) {
      const Region& r = m_.regions[fwd.back()];
      fwd.pop_back();
      std::vector<ValueId>& vs = b.region_values;
      vs.assign(r.args.begin(), r.args.end());
      for (OpId oi : r.ops) {
        const Op x = m_.op(oi);
        for (int k = 0; k < x.n_regions; ++k)
          fwd.push_back(x.first_region + (uint32_t)k);
        for (int k = 0; k < x.n_out; ++k) vs.push_back(out(x, k));
      }
      for (ValueId v : vs) assign_local_cell(v);
    }
  }
  // Each cell of size one from outside the loop that the reverse sweep adds
  // to gets a lane per trip (a shadow), summed into the cell after the
  // block, unless the sweep also reads, overwrites, or aliases it.
  std::vector<ValueId>& shadowed = b.shadowed;
  shadowed.clear();
  if (b.reverse || has_adj) {
    std::vector<int64_t>& read_offs = b.read_offs;
    std::vector<int64_t>& shadow_offs = b.shadow_offs;
    std::vector<ValueId>& added = b.added;
    read_offs.clear();
    shadow_offs.clear();
    added.clear();
    const auto cell_off = [&](ValueId v) -> int64_t {
      return fn_.adj_cell_offset[fn_.val_to_adj_cell[v.v]];
    };
    std::vector<std::pair<int64_t, int64_t>>& multi_ranges = b.multi_ranges;
    multi_ranges.clear();
    const auto record_multi = [&](ValueId v) {
      const int64_t sz = m_.types[v.v].size();
      if (sz > 1) {
        const int64_t off = cell_off(v);
        multi_ranges.push_back({off, off + sz});
      }
    };
    std::vector<uint32_t>& rs = b.regions;
    rs.assign(1, op.first_region);
    while (!rs.empty()) {
      const Region& r = m_.regions[rs.back()];
      rs.pop_back();
      for (OpId oi : r.ops) {
        const Op x = m_.op(oi);
        for (int k = 0; k < x.n_regions; ++k)
          rs.push_back(x.first_region + (uint32_t)k);
        if (x.kind == OpKind::AdjZero && x.n_in >= 1 && has_cell(in(x, 0))) {
          record_multi(in(x, 0));
        }
        if (x.kind == OpKind::AdjRead && has_cell(in(x, 0))) {
          const ValueId v = in(x, 0);
          const int64_t off = cell_off(v);
          record_multi(v);
          read_offs.push_back(off);
          if (b.coff[v.v] < 0 && m_.types[v.v].size() == 1) {
            for (const auto& [co, to] : b.local_cells) {
              if (co == off) {
                b.coff[v.v] = to;
                set.push_back(v.v);
                break;
              }
            }
          }
        }
        if (x.kind == OpKind::AdjAccum) {
          const bool no_shadow_op = (x.flags & kAdjOverwrite) != 0 ||
                                    (AdjMode)x.sub == AdjMode::Assign;
          for (int k = 0; k < 3 && k < x.n_in; ++k)
            if (adj_writes(x, k) && has_cell(in(x, k))) {
              const ValueId v = in(x, k);
              const int64_t off = cell_off(v);
              record_multi(v);
              if (no_shadow_op) read_offs.push_back(off);
              added.push_back(v);
            }
        }
      }
    }
    // If any multi-element cell overlaps a local scalar cell, the local tile
    // would alias part of the outer cell; fall back to the scalar loop.
    for (const auto& [lo_r, hi_r] : multi_ranges)
      for (const auto& [co, to] : b.local_cells)
        if (lo_r <= co && co < hi_r) return -1;
    for (const auto& [co, to] : b.local_cells) read_offs.push_back(co);
    std::sort(read_offs.begin(), read_offs.end());
    // Any outer offset written through two distinct ValueIds stays unshadowed
    // (runs via kLater in exact trip order).
    for (ValueId v : added) {
      if (b.coff[v.v] >= 0) continue;
      if (m_.types[v.v].size() != 1) continue;
      const int64_t off = cell_off(v);
      bool matched_local = false;
      for (const auto& [co, to] : b.local_cells) {
        if (co == off) {
          b.coff[v.v] = to;
          set.push_back(v.v);
          matched_local = true;
          break;
        }
      }
      if (matched_local) continue;
      bool overlaps_multi = false;
      for (const auto& [lo_r, hi_r] : multi_ranges)
        if (lo_r <= off && off < hi_r) {
          overlaps_multi = true;
          break;
        }
      if (overlaps_multi ||
          std::binary_search(read_offs.begin(), read_offs.end(), off))
        continue;
      if (!b.simd_math && std::find(shadow_offs.begin(), shadow_offs.end(),
                                    off) != shadow_offs.end())
        continue;
      shadow_offs.push_back(off);
      b.coff[v.v] = nc++ * B;
      set.push_back(v.v);
      shadowed.push_back(v);
    }
  }
  b.vbank.assign((size_t)(nv * B), 0.0);
  b.cbank.assign((size_t)(nc * B), 0.0);
  for (ValueId v : shadowed) {
    b.shadows.push_back({v, b.cbank.data() + b.coff[v.v], real_cell(v)});
    b.is_shadow[v.v] = 1;
  }
  ExecT<true, kProf> lanes(m_, fn_, f_, skips_, prof_);
  lanes.blk_ = &b;
  count_trips(loop_oi, trip);
  const int64_t nb = (trip + B - 1) / B;
  for (int64_t k = 0; k < nb; ++k) {
    const int64_t s = (b.reverse ? nb - 1 - k : k) * B;
    b.n = std::min(B, trip - s);
    b.dead.assign((size_t)b.n, 0);
    b.ndead = 0;
    // A block that fails without succeeding on scalar replay ends the loop;
    // successful scalar replay clears err before continuing to the next block.
    if (b.err.size() < (size_t)b.n) b.err.resize((size_t)b.n);
    // -0.0, so that adding a lane that no op wrote leaves a cell's bits.
    for (const auto& sh : b.shadows) std::fill_n(sh.lanes, b.n, -0.0);
    b.recs.clear();
    b.rec_vals.clear();
    b.rec_masks.clear();
    b.ranges.clear();
    b.held.clear();
    b.chunk = 0;
    b.used = 0;
    b.n_long = 0;
    b.targets.clear();
    b.target_masks.clear();
    if (!b.reverse) {
      double* iv = b.vbank.data() + b.voff[body.args[0].v];
      for (int64_t l = 0; l < b.n; ++l) iv[l] = (double)(lo + s + l);
    }
    g_block_runs.fetch_add(1, std::memory_order_relaxed);
    b.all.assign((size_t)b.n, 1);
    // The tape's tops before the block, for a scalar replay of it.
    const int64_t f64_top0 = f_.tape.f64_top, bit_top0 = f_.tape.bit_top,
                  trip_top0 = f_.tape.trip_top;
    lanes.run_block(body, b.all.data());
    // Find the first failing trip in the scalar loop's order (if any).
    int64_t stop_i = b.n;
    if (b.ndead) {
      for (int64_t i = 0; i < b.n; ++i) {
        const int64_t l = b.reverse ? b.n - 1 - i : i;
        if (b.err[(size_t)l]) {
          stop_i = i;
          break;
        }
      }
    }
    // When block_* SIMD math was active, or the block pushed to the tape
    // (lane by lane, op by op, and for trips after the failing one), and a
    // lane failed, replay the failing block in scalar trip order: failure
    // prefixes then use scalar libm and the scalar loop's tape, matching the
    // JIT's scalar code bit-for-bit. A block loop's body has no print, RNG
    // draw or other effect besides the target, adjoints and tape (see
    // mark_block_loops), and the block has flushed none of those yet.
    // Pre-validate all deferred AdjAccum::Index bounds before committing any
    // target, shadow, or indexed writes in this chunk. If any active lane is
    // out of bounds, replay the entire chunk in exact scalar trip order so the
    // earliest failing lane and op throws with only its exact prefix committed.
    bool deferred_oob = false;
    if (!b.reverse) {
      for (const Block::Rec& r : b.recs) {
        if (deferred_oob || r.kind != Block::kLater) continue;
        const Op rop = m_.op(r.op);
        if (rop.kind != OpKind::AdjAccum || (AdjMode)rop.sub != AdjMode::Index)
          continue;
        const Type& dt = m_.type(m_.in(rop, 0));
        const int count = rop.n_in - 2;
        const int64_t size = dt.size();
        for (int64_t l = 0; l < b.n && !deferred_oob; ++l) {
          if (!b.rec_masks[r.mask + (size_t)l]) continue;
          b.lane = l;
          if (count == 1 && dt.rank != 1 && lanes.L(m_.in(rop, 2)) == 1) {
            if (!index_in_bounds(lanes.V(m_.in(rop, 2))[0], size))
              deferred_oob = true;
          } else if (count != dt.rank) {
            deferred_oob = true;
          } else {
            for (int j = 0; j < count; ++j) {
              const int d = dt.layout == 0 ? j : count - 1 - j;
              if (!index_in_bounds(lanes.V(m_.in(rop, 2 + d))[0],
                                   dt.dims[(size_t)d])) {
                deferred_oob = true;
                break;
              }
            }
          }
          b.lane = -1;
        }
      }
    }
    const bool taped = f_.tape.f64_top != f64_top0 ||
                       f_.tape.bit_top != bit_top0 ||
                       f_.tape.trip_top != trip_top0;
    if (deferred_oob ||
        ((b.simd_math || b.chunk_reduce || (taped && !b.reverse)) &&
         stop_i < b.n)) {
      // Drop what the block pushed to the tape: the replay pushes it again,
      // trip by trip.
      f_.tape.f64_top = f64_top0;
      f_.tape.bit_top = bit_top0;
      f_.tape.trip_top = trip_top0;
      const ValueId iv_arg = body.args[0];
      for (int64_t l = 0; l < b.n; ++l) {
        V(iv_arg)[0] = (double)(lo + s + l);
        OpId y;
        if (run_region(body, y) != 0) return 1;
      }
      std::fill_n(b.err.begin(), b.n, nullptr);
      continue;
    }
    // Flush target terms and additions to cells from outside the loop.
    // Full non-failing blocks of kForChunkReduce loops use canonical 64-lane
    // compensated chunk reduction (falling back to exact scalar order if any
    // combined reduction is non-finite). Non-chunk loops, partial tails, and
    // failing blocks flush trip by trip in exact scalar order, stopping at
    // the first failing trip (keeping only ops recorded before it failed).
    const int64_t limit = stop_i < b.n ? stop_i + 1 : b.n;
    const bool chunk_committed = b.chunk_reduce && stop_i == b.n &&
                                 b.n == kBlockLanes &&
                                 try_chunk_reduce_block(lanes);
    if (chunk_committed) {
      if (!b.recs.empty()) flush_block(lanes, stop_i, /*later_only=*/true);
    } else {
      for (int64_t i = 0; i < limit; ++i) {
        const int64_t l = b.reverse ? b.n - 1 - i : i;
        for (const auto& t : b.targets)
          if (b.target_masks[t.mask + (size_t)l]) {
            const double* x = t.len ? t.value : t.value + l;
            for (int64_t n = 0, len = t.len ? t.len : 1; n < len; ++n) {
              if (t.fold)
                fold_add(f_.lp, x[n], f_.lp_comp);
              else
                f_.lp += x[n];
            }
          }
      }
      if (!b.recs.empty()) flush_block(lanes, stop_i, /*later_only=*/false);
    }
    if (stop_i < b.n) {
      const int64_t l = b.reverse ? b.n - 1 - stop_i : stop_i;
      f_.exception = b.err[(size_t)l];
      return 1;
    }
  }
  if (op.law & kLoopPushTrip) f_.tape.push_trip(trip);
  return 0;
}

template <bool kBlk, bool kProf>
int32_t ExecT<kBlk, kProf>::exec_while(OpId oi, const Op& op) {
  const Region& before = m_.region(op, 0);
  const Region& after = m_.region(op, 1);
  assign(ins_at(op, 0), before.args.data(), before.args.size(), false);
  int64_t n = 0;
  OpId y;
  for (;;) {
    if (run_region(before, y) != 0) return 1;
    if (!y.valid()) throw std::logic_error("StanLIR: while condition");
    const Op yo = m_.op(y);
    if (yo.n_in < 1) throw std::logic_error("StanLIR: while condition");
    if (V(in(yo, 0))[0] == 0.0) {
      assign_from(y, 1, outs_at(op), op.n_out, false);
      break;
    }
    assign_from(y, 1, after.args.data(), after.args.size(), false);
    if (run_region(after, y) != 0) return 1;
    assign_from(y, 0, before.args.data(), before.args.size(), true);
    ++n;
  }
  count_trips(oi, n);
  if (op.law & kLoopPushTrip) f_.tape.push_trip(n);
  return 0;
}

template <bool kBlk, bool kProf>
int32_t ExecT<kBlk, kProf>::exec_if(const Op& op) {
  const bool c = V(in(op, 0))[0] != 0.0;
  OpId y;
  if (run_region(m_.region(op, c ? 0 : 1), y) != 0) return 1;
  if (op.n_out > 0) assign_from(y, 0, outs_at(op), op.n_out, false);
  if (op.law & kIfPushBit) f_.tape.push_bit(c);
  return 0;
}

template <bool kBlk, bool kProf>
void ExecT<kBlk, kProf>::exec_adj_accum(const Op& op) {
  const AdjMode mode = (AdjMode)op.sub;
  const bool ow = (op.flags & kAdjOverwrite) != 0;
  switch (mode) {
    case AdjMode::Whole: {
      const ValueId dst = in(op, 0), src = in(op, 1);
      double* c = adj_target(dst);
      const double* s = V(src);
      const int64_t ld = LC(dst), ls = L(src);
      if (ld == ls) {
        if (ow)
          std::memcpy(c, s, (size_t)ld * sizeof(double));
        else
          for (int64_t n = 0; n < ld; ++n) c[n] += s[n];
      } else if (ld == 1) {
        double acc = ow ? 0.0 : c[0];
        for (int64_t n = 0; n < ls; ++n) acc += s[n];
        c[0] = acc;
      } else if (ls == 1) {
        if (ow)
          std::fill_n(c, ld, s[0]);
        else
          for (int64_t n = 0; n < ld; ++n) c[n] += s[0];
      } else {
        throw std::logic_error("StanLIR: adjoint size mismatch");
      }
      return;
    }
    case AdjMode::Assign: {
      const ValueId dst = in(op, 0), src = in(op, 1);
      std::memcpy(C(dst), V(src), (size_t)LC(dst) * sizeof(double));
      return;
    }
    case AdjMode::Index: {
      const ValueId dst = in(op, 0);
      adj_target(dst)[flat_index(op, 2, op.n_in - 2, m_.type(dst))] +=
          V(in(op, 1))[0];
      return;
    }
    case AdjMode::Slice: {
      const ValueId dst = in(op, 0), src = in(op, 1);
      double* c = adj_target(dst);
      if (ow) {
        std::memcpy(c, V(src) + op.aux, (size_t)L(dst) * sizeof(double));
      } else {
        for (int64_t n = 0, len = L(dst); n < len; ++n)
          c[n] += V(src)[op.aux + n];
      }
      return;
    }
    case AdjMode::Scatter: {
      const ValueId dst = in(op, 0), src = in(op, 1), idx = in(op, 2);
      double* c = adj_target(dst);
      const int64_t n_idx = L(idx), ls = L(src), size = L(dst);
      if (op.law & kGatherRun) {
        // Distinct cells: the order of the additions does not matter.
        const int64_t start = checked_index(V(idx)[0], size);
        if (ls > size - start) checked_index((double)size, size);
        for (int64_t n = 0; n < ls; ++n) c[start + n] += V(src)[n];
        return;
      }
      // A run of equal indices adds to a register and stores once: each
      // cell gets the same additions in the same order, bit for bit,
      // without a store-to-load round trip per element (sorted group
      // indices put a group's rows next to each other).
      const double* iv = V(idx);
      const double* sv = V(src);
      const bool desc = (op.law & kDescending) != 0;
      int64_t prev = -1;
      double acc = 0.0;
      for (int64_t k = 0; k < n_idx; ++k) {
        const int64_t n = desc ? n_idx - 1 - k : k;
        const double raw = iv[n];
        // A bad index raises after the run so far is stored, as adding
        // one element at a time leaves the cells.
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
      double* c = adj_target(dst);
      const int64_t size = L(src), ld = L(dst);
      for (int64_t n = 0, n_idx = L(idx); n < n_idx; ++n)
        c[ld == 1 ? 0 : n] += V(src)[checked_index(V(idx)[n], size)];
      return;
    }
    case AdjMode::InsertPull: {
      const ValueId dst = in(op, 0), xp = in(op, 1);
      double* cv = adj_target(dst);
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
    case AdjMode::Lp: {
      const ValueId dst = in(op, 0);
      double* c = adj_target(dst);
      if (ow)
        std::fill_n(c, LC(dst), f_.lp_adj);
      else
        for (int64_t n = 0, len = LC(dst); n < len; ++n) c[n] += f_.lp_adj;
      return;
    }
    case AdjMode::SelectRoute: {
      const ValueId dst = in(op, 0), c = in(op, 1), seed = in(op, 2);
      const int64_t lc = L(c), ld = LC(dst);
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
              cd = adj_target(dst);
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
          if (!cd) cd = adj_target(dst);
          cd[n] += sv[n];
        }
      return;
    }
    case AdjMode::UnaryRule: {
      const ValueId dst = in(op, 0), x = in(op, 1), y = in(op, 2);
      const ValueId seed = in(op, 3);
      double* c = adj_target(dst);
      // In a block loop, x or y of one element broadcasts (a value from
      // outside the loop, or an operand that the rule does not read).
      const int64_t lx = kBlk ? L(x) : 0, ly = kBlk ? L(y) : 0;
      const double *xv = V(x), *yv = V(y), *sv = V(seed);
      if (ow) {
        for (int64_t n = 0, len = L(seed); n < len; ++n) {
          double acc = 0.0;
          unary_pullback((UnaryOp)(op.aux & 0xFFFFu), op.aux >> 16,
                         xv[lx == 1 ? 0 : n], yv[ly == 1 ? 0 : n], sv[n], acc);
          c[n] = acc;
        }
      } else {
        for (int64_t n = 0, len = L(seed); n < len; ++n)
          unary_pullback((UnaryOp)(op.aux & 0xFFFFu), op.aux >> 16,
                         xv[lx == 1 ? 0 : n], yv[ly == 1 ? 0 : n], sv[n], c[n]);
      }
      return;
    }
    case AdjMode::BinaryRule: {
      const ValueId da = in(op, 0), db = in(op, 1), a = in(op, 2);
      const ValueId b = in(op, 3), y = in(op, 4), seed = in(op, 5);
      const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
      const BinaryOp bop = (BinaryOp)(op.aux & 0xFFFFu);
      double* ca = act_a ? adj_target(da) : nullptr;
      double* cb = act_b ? adj_target(db) : nullptr;
      // In a block loop a cell may hold lanes where its value does not
      // (exec_block_for), so the cells and the values have their own
      // lengths.
      const int64_t la = L(a), lb = L(b);
      const int64_t lca = kBlk ? LC(da) : la, lcb = kBlk ? LC(db) : lb;
      const int64_t ly = kBlk ? L(y) : 0;
      const double *av = V(a), *bv = V(b), *yv = V(y), *sv = V(seed);
      if (ow) {
        for (int64_t n = 0, len = L(seed); n < len; ++n) {
          const int64_t ia = la == 1 ? 0 : n, ib = lb == 1 ? 0 : n;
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
              binary_pullback(bop, op.law, av[ia], bv[ib], yv[ly == 1 ? 0 : n],
                              sv[n], ra, rb);
              break;
          }
          if (ca) ca[lca == 1 ? 0 : n] = ra;
          if (cb) cb[lcb == 1 ? 0 : n] = rb;
        }
        return;
      }
      double sink_a = 0.0, sink_b = 0.0;
      const auto loop = [&](auto rule) __attribute__((always_inline)) {
        for (int64_t n = 0, len = L(seed); n < len; ++n) {
          const int64_t ia = la == 1 ? 0 : n, ib = lb == 1 ? 0 : n;
          double& ra = ca ? ca[lca == 1 ? 0 : n] : sink_a;
          double& rb = cb ? cb[lcb == 1 ? 0 : n] : sink_b;
          rule(av[ia], bv[ib], yv[ly == 1 ? 0 : n], sv[n], ra, rb);
        }
      };
      // The common rules with the switch out of the loop.
      switch (bop) {
        case BinaryOp::Add:
          loop([](double, double, double, double t, double& ra, double& rb) {
            ra += t;
            rb += t;
          });
          break;
        case BinaryOp::Sub:
          loop([](double, double, double, double t, double& ra, double& rb) {
            ra += t;
            rb -= t;
          });
          break;
        case BinaryOp::Mul:
          loop(
              [](double a, double b, double, double t, double& ra, double& rb) {
                ra += t * b;
                rb += t * a;
              });
          break;
        default: {
          const uint8_t law = op.law;
          loop([bop, law](double a, double b, double y, double t, double& ra,
                          double& rb) {
            binary_pullback(bop, law, a, b, y, t, ra, rb);
          });
          break;
        }
      }
      return;
    }
    case AdjMode::TernaryRule: {
      // Fma: a*b + c. LogMix: log_mix_rule.
      const ValueId a = in(op, 3), b = in(op, 4), c = in(op, 5);
      const ValueId y = in(op, 6), seed = in(op, 7);
      const int64_t la = L(a), lb = L(b), lc = L(c);
      const int64_t lca = kBlk ? LC(in(op, 0)) : la,
                    lcb = kBlk ? LC(in(op, 1)) : lb,
                    lcc = kBlk ? LC(in(op, 2)) : lc, ly = kBlk ? L(y) : 0;
      const double *av = V(a), *bv = V(b), *cv = V(c), *yv = V(y),
                   *sv = V(seed);
      double* ca = ((op.aux >> 16) & 1u) ? adj_target(in(op, 0)) : nullptr;
      double* cb = ((op.aux >> 17) & 1u) ? adj_target(in(op, 1)) : nullptr;
      double* cc = ((op.aux >> 18) & 1u) ? adj_target(in(op, 2)) : nullptr;
      const bool mix = (TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix;
      for (int64_t n = 0, len = L(seed); n < len; ++n) {
        const double t = sv[n];
        const int64_t ia = la == 1 ? 0 : n, ib = lb == 1 ? 0 : n,
                      ic = lc == 1 ? 0 : n;
        const int64_t ja = lca == 1 ? 0 : n, jb = lcb == 1 ? 0 : n,
                      jc = lcc == 1 ? 0 : n;
        if (mix) {
          double adj[3] = {(!ow && ca) ? ca[ja] : 0.0,
                           (!ow && cb) ? cb[jb] : 0.0,
                           (!ow && cc) ? cc[jc] : 0.0};
          special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, av[ia], bv[ib], cv[ic],
                           yv[ly == 1 ? 0 : n], t, adj);
          if (ca) ca[ja] = adj[0];
          if (cb) cb[jb] = adj[1];
          if (cc) cc[jc] = adj[2];
          continue;
        }
        // A contracted -(a * b) + c or a * b - c negates the terms.
        if (ow) {
          if (op.aux & kRuleNegProduct) {
            if (ca) ca[ja] = -(t * bv[ib]);
            if (cb) cb[jb] = -(t * av[ia]);
          } else {
            if (ca) ca[ja] = t * bv[ib];
            if (cb) cb[jb] = t * av[ia];
          }
          if (cc) cc[jc] = (op.aux & kRuleNegAddend) ? -t : t;
        } else {
          if (op.aux & kRuleNegProduct) {
            if (ca) ca[ja] -= t * bv[ib];
            if (cb) cb[jb] -= t * av[ia];
          } else {
            if (ca) ca[ja] += t * bv[ib];
            if (cb) cb[jb] += t * av[ia];
          }
          if (cc) {
            if (op.aux & kRuleNegAddend)
              cc[jc] -= t;
            else
              cc[jc] += t;
          }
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
      // The forward checked both runs.
      const int64_t sa = (int64_t)V(in(op, 3))[0];
      const int64_t sb = (int64_t)V(in(op, 5))[0];
      if (op.law & 1u)
        dot_pullback(adj_target(in(op, 0)) + sa, V(b) + sb, n, t);
      if (op.law & 2u)
        dot_pullback(adj_target(in(op, 1)) + sb, V(a) + sa, n, t);
      return;
    }
    case AdjMode::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad adjoint mode");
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

namespace {
template <bool kProf>
int32_t run_function(const Module& m, uint32_t fn_idx, IrFrame& frame,
                     Skips skips, OpProfile* prof) {
  const Function& fn = m.functions[fn_idx];
  ExecT<false, kProf> e(m, fn, frame, skips, prof);
  OpId y;
  // The function's own target compensation, added when it returns.
  const double outer_comp = frame.lp_comp;
  frame.lp_comp = 0.0;
  int32_t rc;
  if constexpr (kProf) {
    prof->cur = prof->ops_of(fn_idx);
    prof->parent = nullptr;
    const uint64_t t0 = profile_ticks();
    rc = e.run_region(m.region(fn.body), y);
    FnStat& s = prof->fn[fn_idx];
    s.runs += 1;
    s.ticks += profile_ticks() - t0;
  } else {
    rc = e.run_region(m.region(fn.body), y);
  }
  // A failure leaves lp as it is and zeroes the compensation, as generated
  // code does.
  if (rc == 0) frame.lp += frame.lp_comp;
  frame.lp_comp = rc == 0 ? outer_comp : 0.0;
  return rc;
}

// Runs function fn_idx, through the profiling instantiation when `prof` is
// given.
int32_t interpret_with(const Module& m, uint32_t fn_idx, IrFrame& frame,
                       Skips skips, OpProfile* prof = nullptr) noexcept {
  try {
    return prof ? run_function<true>(m, fn_idx, frame, skips, prof)
                : run_function<false>(m, fn_idx, frame, skips, nullptr);
  } catch (...) {
    frame.lp_comp = 0.0;
    frame.exception = std::current_exception();
    return 1;
  }
}
}  // namespace

uint64_t interp_block_runs() { return g_block_runs.load(); }

bool block_simd_eligible(const Module& m, const Function& fn,
                         uint32_t body_reg) {
  BlockRun scratch;
  return block_simd_eligible(m, fn, body_reg, scratch);
}

void mark_chunk_reduce_loops(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return;
  const Function& fn = m.functions[fn_idx];
  BlockRun scratch;
  std::vector<RegionId> stack{fn.body};
  while (!stack.empty()) {
    const RegionId r = stack.back();
    stack.pop_back();
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::For && (op.law & kForBlock) &&
          !(op.law & (kForReverse | kLoopPushTrip)) && op.n_out == 0 &&
          op.n_regions == 1 &&
          block_simd_eligible(m, fn, op.first_region, scratch)) {
        m.or_op_law(oi, kForChunkReduce);
      }
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
    }
  }
}

int32_t interpret_op(const Module& m, uint32_t fn_idx, IrFrame& frame,
                     OpId oi) noexcept {
  try {
    ExecT<false, false> e(m, m.functions[fn_idx], frame);
    return e.run_one(oi);
  } catch (...) {
    frame.exception = std::current_exception();
    return 1;
  }
}

int32_t interpret(const Module& m, uint32_t fn_idx, IrFrame& frame) noexcept {
  return interpret_with(m, fn_idx, frame, Skips{});
}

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
// kernel call descriptors, and flattened control-flow jumps. Any rare or
// dynamic-shape op emits VmOp::FallbackOp referencing its original OpId and
// executes via ExecT<false, false>, guaranteeing 100% coverage and bit-exact
// parity with the reference tree-walker.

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
  VmCompiler(const Module& m, const Function& fn, IrFrame& f, Skips skips)
      : m_(m), fn_(fn), f_(f), skips_(skips) {}

  std::unique_ptr<VmFunc> compile() {
    if (m_.n_vals >= (int64_t)kNone || fn_.n_adj >= (int64_t)kNone)
      return nullptr;
    vm_ = std::make_unique<VmFunc>();
    vm_->bound_data = f_.data;
    vm_->code.reserve(m_.region(fn_.body).ops.size() + 16);
    OpId y;
    compile_region(m_.region(fn_.body), y);
    emit(VmOp::Halt);
    return std::move(vm_);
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
      const double* base = sop.kind == OpKind::Const ? f_.pool : f_.data;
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

  uint32_t emit(VmOp op, uint8_t flags = 0, uint16_t aux = 0, uint32_t a = 0,
                uint32_t b = 0, uint32_t c = 0, uint32_t d = 0,
                uint32_t e = 0) {
    const uint32_t pc = (uint32_t)vm_->code.size();
    vm_->code.push_back(VmInst{(uint8_t)op, flags, aux, a, b, c, d, e});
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
        emit(VmOp::ArgCopy, 0, 0, voff(y), op.aux, (uint32_t)vlen(y));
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
    const Region& rt = m_.region(op, 0);
    const Region& re = m_.region(op, 1);
    const uint32_t jz_pc = emit(VmOp::JumpIfZero, 0, 0, voff(m_.in(op, 0)), 0);
    OpId yt;
    compile_region(rt, yt);
    if (op.n_out > 0) {
      if (!yt.valid() || m_.op(yt).n_in != op.n_out) {
        vm_->code.resize(jz_pc);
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
    vm_->code[jz_pc].b = (uint32_t)vm_->code.size();
    if (has_else) {
      OpId ye;
      compile_region(re, ye);
      if (op.n_out > 0) {
        if (!ye.valid() || m_.op(ye).n_in != op.n_out) {
          vm_->code.resize(jz_pc);
          emit_fallback(oi);
          return;
        }
        const Op yeo = m_.op(ye);
        emit_assign(&m_.operands[yeo.first_in], &m_.operands[op.first_out],
                    op.n_out, false);
      }
      if (op.law & kIfPushBit) emit(VmOp::TapePushBitConst, 0);
      vm_->code[jmp_pc].a = (uint32_t)vm_->code.size();
    }
  }

  void compile_for(OpId oi, const Op& op) {
    const Region& body = m_.region(op, 0);
    if (op.law & kForReverse) {
      const uint32_t init_pc = emit(VmOp::ForRevInit, 0, 0, voff(m_.in(op, 0)),
                                    0, (op.law & kForBlock) ? oi.v : kNone);
      const uint32_t body_pc = (uint32_t)vm_->code.size();
      OpId y;
      compile_region(body, y);
      emit(VmOp::ForRevNext, 0, 0, body_pc);
      vm_->code[init_pc].b = (uint32_t)vm_->code.size();
      return;
    }
    const uint32_t start_pc = (uint32_t)vm_->code.size();
    uint32_t blk_pc = kNone;
    if (op.law & kForBlock) {
      blk_pc = emit(VmOp::ForBlockCheck, 0, 0, voff(m_.in(op, 0)),
                    voff(m_.in(op, 1)), oi.v, 0);
    }
    const size_t n_carried = body.args.size() - 1;
    const ValueId* carried = body.args.data() + 1;
    if (n_carried > 0)
      emit_assign(&m_.operands[op.first_in + 2], carried, n_carried, false);
    const uint8_t push_trip = (op.law & kLoopPushTrip) ? 1 : 0;
    const uint32_t init_pc =
        emit(VmOp::ForFwdInit, push_trip, 0, voff(m_.in(op, 0)),
             voff(m_.in(op, 1)), voff(body.args[0]), 0);
    const uint32_t body_pc = (uint32_t)vm_->code.size();
    OpId y;
    compile_region(body, y);
    if (n_carried > 0) {
      if (!y.valid() || (size_t)m_.op(y).n_in != n_carried) {
        vm_->code.resize(start_pc);
        emit_fallback(oi);
        return;
      }
      const Op yo = m_.op(y);
      emit_assign(&m_.operands[yo.first_in], carried, n_carried, true);
    }
    emit(VmOp::ForFwdNext, push_trip, 0, voff(body.args[0]), body_pc);
    vm_->code[init_pc].d = (uint32_t)vm_->code.size();
    if (n_carried > 0)
      emit_assign(carried, &m_.operands[op.first_out], n_carried, false);
    if (push_trip) emit(VmOp::ForPushTrip);
    if (blk_pc != kNone) vm_->code[blk_pc].d = (uint32_t)vm_->code.size();
  }

  void compile_while(OpId oi, const Op& op) {
    const uint32_t start_pc = (uint32_t)vm_->code.size();
    const Region& before = m_.region(op, 0);
    const Region& after = m_.region(op, 1);
    if (!before.args.empty())
      emit_assign(&m_.operands[op.first_in], before.args.data(),
                  before.args.size(), false);
    const bool push_trip = (op.law & kLoopPushTrip) != 0;
    if (push_trip) emit(VmOp::WhileInit);
    const uint32_t before_pc = (uint32_t)vm_->code.size();
    OpId yb;
    compile_region(before, yb);
    if (!yb.valid() || m_.op(yb).n_in < 1) {
      vm_->code.resize(start_pc);
      emit_fallback(oi);
      return;
    }
    const Op ybo = m_.op(yb);
    if ((size_t)(ybo.n_in - 1) != after.args.size() ||
        (size_t)(ybo.n_in - 1) != op.n_out) {
      vm_->code.resize(start_pc);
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
    if (!ya.valid() || (size_t)m_.op(ya).n_in != before.args.size()) {
      vm_->code.resize(start_pc);
      emit_fallback(oi);
      return;
    }
    if (!before.args.empty()) {
      const Op yao = m_.op(ya);
      emit_assign(&m_.operands[yao.first_in], before.args.data(),
                  before.args.size(), true);
    }
    if (push_trip) emit(VmOp::WhileInc);
    emit(VmOp::Jump, 0, 0, before_pc);
    vm_->code[exit_jmp].b = (uint32_t)vm_->code.size();
    if (op.n_out > 0)
      emit_assign(&m_.operands[ybo.first_in + 1], &m_.operands[op.first_out],
                  op.n_out, false);
    if (push_trip) emit(VmOp::ForPushTrip);
  }

  const Module& m_;
  const Function& fn_;
  IrFrame& f_;
  Skips skips_;
  std::unique_ptr<VmFunc> vm_;
};

struct VmLoopFrame {
  int64_t cur;
  int64_t end;
  int64_t trip;
};

struct VmScratch {
  std::vector<VmLoopFrame> loop_overflow;
  std::vector<double> par_buf;
};

[[gnu::noinline]] int32_t vm_run_fallback(
    std::unique_ptr<ExecT<false, false>>& fallback,
    const double*& fallback_data, const Module& m, uint32_t fn_idx, IrFrame& f,
    Skips skips, uint32_t op_id) {
  if (!fallback || fallback_data != skips.data) {
    fallback =
        std::make_unique<ExecT<false, false>>(m, m.functions[fn_idx], f, skips);
    fallback_data = skips.data;
  }
  return fallback->run_one(OpId{op_id});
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
        stanli::stdlib::block_exp(xv, yv, (int)len);
        break;
      }
#endif
      for (uint32_t n = 0; n < len; ++n) yv[n] = std::exp(xv[n]);
      break;
    case UnaryOp::Log:
#if defined(__wasm_simd128__)
      if (len >= 4) {
        stanli::stdlib::block_log(xv, yv, (int)len);
        break;
      }
#endif
      for (uint32_t n = 0; n < len; ++n) yv[n] = std::log(xv[n]);
      break;
    case UnaryOp::InvLogit:
#if defined(__wasm_simd128__)
      if (len >= 4) {
        stanli::stdlib::block_inv_logit(xv, yv, (int)len);
        break;
      }
#endif
      for (uint32_t n = 0; n < len; ++n) yv[n] = stan::math::inv_logit(xv[n]);
      break;
    case UnaryOp::Log1pExp:
#if defined(__wasm_simd128__)
      if (len >= 4) {
        stanli::stdlib::block_log1p_exp(xv, yv, (int)len);
        break;
      }
#endif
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
                Skips skips, VmScratch& sc,
                std::unique_ptr<ExecT<false, false>>& fallback,
                const double*& fallback_data) {
  double* const vals = f.vals;
  double* const adj = f.adj;
  const double* const pool = f.pool;
  const VmInst* const code = vm.code.data();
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
      &&L_WhileInc};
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
  if (vm_run_fallback(fallback, fallback_data, m, fn_idx, f, skips, ins.a) != 0)
    return 1;
  VM_NEXT()

  VM_CASE(ConstS)
  vals[ins.a] = pool[ins.b];
  VM_NEXT()

  VM_CASE(ConstV)
  std::memcpy(vals + ins.a, pool + ins.b, (size_t)ins.c * sizeof(double));
  VM_NEXT()

  VM_CASE(ArgCopy)
  if (!f.data) throw std::logic_error("StanLIR: no data bound");
  std::memcpy(vals + ins.a, f.data + ins.b, (size_t)ins.c * sizeof(double));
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
    const int64_t trip = (int64_t)vals[ins.b] - (int64_t)vals[ins.a] + 1;
    if (trip >= kMinBlockTrips) {
      if (vm_run_fallback(fallback, fallback_data, m, fn_idx, f, skips,
                          ins.c) != 0)
        return 1;
      pc = ins.d;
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
    if (ins.c != kNone && trip >= kMinBlockTrips) {
      if (vm_run_fallback(fallback, fallback_data, m, fn_idx, f, skips,
                          ins.c) != 0)
        return 1;
      pc = ins.b;
    } else if (trip <= 0) {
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

int32_t run_vm_function(const VmFunc& vm, const Module& m, uint32_t fn_idx,
                        IrFrame& frame, Skips skips, VmScratch& sc,
                        std::unique_ptr<ExecT<false, false>>& fallback,
                        const double*& fallback_data) noexcept {
  try {
    const double outer_comp = frame.lp_comp;
    frame.lp_comp = 0.0;
    const int32_t rc =
        exec_vm(vm, m, fn_idx, frame, skips, sc, fallback, fallback_data);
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

struct InterpRunner::VmCache {
  struct Slot {
    bool tried = false;
    std::unique_ptr<VmFunc> func;
    std::unique_ptr<ExecT<false, false>> fallback;
    const double* fallback_data = nullptr;
  };
  std::vector<Slot> slots;
  VmScratch scratch;
};

// ---------------------------------------------------------------------------
// InterpRunner

InterpRunner::InterpRunner(const Module& m, AdResult ad, uint32_t logprob_fn,
                           uint32_t wa_fn, bool verify_core)
    : m_(m), ad_(ad), lp_fn_(logprob_fn), wa_fn_(wa_fn) {
  if (verify_core) assert_module_valid(m_, IrStage::Core, "InterpRunner");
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
  ctxs_.resize(m.sites.size() + kernel_call_ops(m));
  states_.resize(m.sites.size());
  state_ptrs_.assign(m.sites.size(), nullptr);
  for (size_t k = 0; k < m.sites.size(); ++k) {
    const KernelSite& s = m.sites[k];
    site_fns_.push_back(reinterpret_cast<const void*>(s.forward));
    site_fns_.push_back(reinterpret_cast<const void*>(s.backward));
    if (s.make_state) {
      // The Op and slot lengths that make_state sizes its state from.
      stanli::Op op;
      op.opcode = s.opcode;
      op.variant = s.variant;
      op.n_in = s.n_in;
      op.out = s.n_in;
      op.idata = s.idata.empty() ? nullptr : s.idata.data();
      op.n_idata = (int64_t)s.idata.size();
      op.udata = s.udata.get();
      std::vector<Slot> slots((size_t)s.n_in + 1);
      for (int j = 0; j < s.n_in; ++j) {
        op.in[j] = j;
        slots[(size_t)j].len = s.in_len[(size_t)j];
      }
      slots.back().len = s.out_len;
      states_[k].reset(s.make_state(op, slots.data()));
      state_ptrs_[k] = states_[k].get();
    }
  }
  frame_.vals = vals_.data();
  frame_.n_vals = (int64_t)vals_.size();
  frame_.adj = adj_.data();
  frame_.n_adj = (int64_t)adj_.size();
  frame_.data = m.data_pool.empty() ? nullptr : m.data_pool.data();
  frame_.pool = m.pool.data();
  frame_.ctxs = ctxs_.data();
  frame_.n_ctxs = (int64_t)ctxs_.size();
  frame_.fns = stanli_jit_default_fns();
  frame_.site_fns = site_fns_.data();
  frame_.eval_state = &eval_;
  frame_.multi_sweep = ad.bwd_fn != kNone && m.functions[ad.bwd_fn].multi_sweep;
  frame_.states = state_ptrs_.data();
  frame_.module = &m;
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
  const char* ref_env = std::getenv("STANLI_INTERP_REF");
  use_ref_interp_ =
      !verify_core || (ref_env && ref_env[0] != '\0' && ref_env[0] != '0');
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
  } else if (!prof_ && !use_ref_interp_ &&
             (!prefill_ || frame_.data == prefill_->data)) {
    if (!vm_cache_) {
      auto cache = std::make_shared<VmCache>();
      cache->slots.resize(m_.functions.size());
      vm_cache_ = std::move(cache);
    }
    VmCache::Slot& slot = vm_cache_->slots[fn];
    if (!slot.tried || (slot.func && slot.func->bound_data != frame_.data)) {
      VmCompiler compiler(m_, m_.functions[fn], frame_, skips);
      slot.func = compiler.compile();
      slot.tried = true;
    }
    if (slot.func) {
      status =
          run_vm_function(*slot.func, m_, fn, frame_, skips, vm_cache_->scratch,
                          slot.fallback, slot.fallback_data);
    } else {
      status = interpret_with(m_, fn, frame_, skips, nullptr);
    }
  } else {
    status = interpret_with(m_, fn, frame_, skips, prof_.get());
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
extern "C" int32_t jit_print(stanli_jit_frame* frame, const char* text,
                             size_t len) noexcept {
  try {
    IrFrame* f = as_frame(frame);
    if (f->print_sink) f->print_sink->append(text, len).append("\n");
    return 0;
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
  X(sqrt, std::sqrt)                 \
  X(lgamma, stan::math::lgamma)      \
  X(erf, std::erf)                   \
  X(erfc, std::erfc)                 \
  X(floor, std::floor)               \
  X(ceil, std::ceil)                 \
  X(trunc, std::trunc)               \
  X(round, std::round)               \
  X(fabs, std::fabs)                 \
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

extern "C" int32_t jit_table_value(stanli_jit_frame* frame, uint32_t opcode,
                                   double x, double* y) noexcept {
  try {
    *y = stanli::ir::table_value(opcode, x);
    return 0;
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
}
// The pullbacks have no frame: a throw can only be a bad opcode or id, which
// the generator never emits, so it poisons the adjoint with NaN.
extern "C" double jit_table_pullback(uint32_t opcode, double x, double y,
                                     double seed, double acc) noexcept {
  try {
    stanli::ir::table_pullback(opcode, x, y, seed, acc);
  } catch (...) {
    acc = std::numeric_limits<double>::quiet_NaN();
  }
  return acc;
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
extern "C" void jit_binary_pullback(uint32_t op, uint32_t law, double a,
                                    double b, double y, double seed,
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

extern "C" void jit_block_log(const double* in, double* out,
                              int32_t nb) noexcept {
  stanli::stdlib::block_log(in, out, nb);
}
extern "C" void jit_block_exp(const double* in, double* out,
                              int32_t nb) noexcept {
  stanli::stdlib::block_exp(in, out, nb);
}
extern "C" void jit_block_log1p(const double* in, double* out,
                                int32_t nb) noexcept {
  stanli::stdlib::block_log1p_unchecked(in, out, nb);
}
extern "C" void jit_block_pow(const double* a, const double* b, double* out,
                              int32_t nb) noexcept {
  stanli::stdlib::block_pow(a, b, out, nb);
}
extern "C" void jit_block_log1m(const double* in, double* out,
                                int32_t nb) noexcept {
  stanli::stdlib::block_log1m_unchecked(in, out, nb);
}
extern "C" void jit_block_lgamma(const double* in, double* out,
                                 int32_t nb) noexcept {
  stanli::stdlib::block_lgamma(in, out, nb);
}
extern "C" void jit_block_digamma(const double* in, double* out,
                                  int32_t nb) noexcept {
  stanli::stdlib::block_digamma(in, out, nb);
}
extern "C" void jit_block_erfc(const double* in, double* out,
                               int32_t nb) noexcept {
  stanli::stdlib::block_erfc(in, out, nb);
}
extern "C" void jit_block_log1p_exp(const double* in, double* out,
                                    int32_t nb) noexcept {
  stanli::stdlib::block_log1p_exp(in, out, nb);
}
extern "C" void jit_block_inv_logit(const double* in, double* out,
                                    int32_t nb) noexcept {
  stanli::stdlib::block_inv_logit(in, out, nb);
}
extern "C" void jit_block_lbeta(const double* a, const double* b, double* out,
                                int32_t nb) noexcept {
  stanli::stdlib::block_lbeta(a, b, out, nb);
}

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
STANLI_JIT_CHECK_FN(jit_print, stanli_jit_message_fn);
STANLI_JIT_CHECK_FN(jit_div_zero, stanli_jit_div_zero_fn);
STANLI_JIT_CHECK_FN(jit_index_err, stanli_jit_index_err_fn);
STANLI_JIT_CHECK_FN(jit_exp, stanli_jit_unary_fn);
STANLI_JIT_CHECK_FN(jit_pow, stanli_jit_binary_fn);
STANLI_JIT_CHECK_FN(jit_table_value, stanli_jit_table_value_fn);
STANLI_JIT_CHECK_FN(jit_table_pullback, stanli_jit_table_pullback_fn);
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
STANLI_JIT_CHECK_FN(jit_block_log, stanli_jit_block_unary_fn);
STANLI_JIT_CHECK_FN(jit_block_exp, stanli_jit_block_unary_fn);
STANLI_JIT_CHECK_FN(jit_block_log1p, stanli_jit_block_unary_fn);
STANLI_JIT_CHECK_FN(jit_block_pow, stanli_jit_block_binary_fn);
STANLI_JIT_CHECK_FN(jit_block_log1m, stanli_jit_block_unary_fn);
STANLI_JIT_CHECK_FN(jit_block_lgamma, stanli_jit_block_unary_fn);
STANLI_JIT_CHECK_FN(jit_block_digamma, stanli_jit_block_unary_fn);
STANLI_JIT_CHECK_FN(jit_block_erfc, stanli_jit_block_unary_fn);
STANLI_JIT_CHECK_FN(jit_block_log1p_exp, stanli_jit_block_unary_fn);
STANLI_JIT_CHECK_FN(jit_block_inv_logit, stanli_jit_block_unary_fn);
STANLI_JIT_CHECK_FN(jit_block_lbeta, stanli_jit_block_binary_fn);
#undef STANLI_JIT_CHECK_FN
static_assert(STANLI_JIT_FN_ACOS == 28 && STANLI_JIT_FN_TABLE_VALUE == 29 &&
                  STANLI_JIT_FN_MESSAGE_SPEC == 33 &&
                  STANLI_JIT_FN_CALL_KERNEL_DYN == 34 &&
                  STANLI_JIT_FN_DOT_PULLBACK == 41 &&
                  STANLI_JIT_FN_BULK_ZERO == 42 &&
                  STANLI_JIT_FN_BULK_ADD_ADJ == 45 &&
                  STANLI_JIT_FN_BULK_SCATTER_ADD == 47 &&
                  STANLI_JIT_FN_BLOCK_LOG == 48 &&
                  STANLI_JIT_FN_BLOCK_POW == 51 &&
                  STANLI_JIT_FN_BLOCK_LOG1M == 52 &&
                  STANLI_JIT_FN_BLOCK_INV_LOGIT == 57 &&
                  STANLI_JIT_FN_BLOCK_LBETA == 58 && STANLI_JIT_FN_COUNT == 59,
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
      fn_ptr(&jit_print),
      fn_ptr(&jit_div_zero),
      fn_ptr(&jit_index_err),
      fn_ptr(&jit_exp),
      fn_ptr(&jit_log),
      fn_ptr(&jit_log1p),
      fn_ptr(&jit_expm1),
      fn_ptr(&jit_sin),
      fn_ptr(&jit_cos),
      fn_ptr(&jit_tan),
      fn_ptr(&jit_sqrt),
      fn_ptr(&jit_pow),
      fn_ptr(&jit_lgamma),
      fn_ptr(&jit_erf),
      fn_ptr(&jit_erfc),
      fn_ptr(&jit_floor),
      fn_ptr(&jit_ceil),
      fn_ptr(&jit_trunc),
      fn_ptr(&jit_round),
      fn_ptr(&jit_fabs),
      fn_ptr(&jit_tanh),
      fn_ptr(&jit_sinh),
      fn_ptr(&jit_cosh),
      fn_ptr(&jit_atan),
      fn_ptr(&jit_asin),
      fn_ptr(&jit_acos),
      fn_ptr(&jit_table_value),
      fn_ptr(&jit_table_pullback),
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
      fn_ptr(&jit_block_log),
      fn_ptr(&jit_block_exp),
      fn_ptr(&jit_block_log1p),
      fn_ptr(&jit_block_pow),
      fn_ptr(&jit_block_log1m),
      fn_ptr(&jit_block_lgamma),
      fn_ptr(&jit_block_digamma),
      fn_ptr(&jit_block_erfc),
      fn_ptr(&jit_block_log1p_exp),
      fn_ptr(&jit_block_inv_logit),
      fn_ptr(&jit_block_lbeta)};
  return table;
}
