// The portable StanLIR interpreter, the tape storage, and the noexcept
// runtime callouts that generated code shares with it.
#include <stanli/adjoint_rules.hpp>
#include <stanli/builtin_registry.hpp>
#include <stanli/extrema_grouping.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/rejection.hpp>
#include <stanli/stanlir.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>

namespace stanli {
namespace ir {

// ---------------------------------------------------------------------------
// TapeArena

namespace {

constexpr std::align_val_t kTapeAlign{64};

template <typename T>
T* tape_alloc(int64_t n) {
  return static_cast<T*>(::operator new((size_t)n * sizeof(T), kTapeAlign));
}

template <typename T>
void tape_free(T* p) noexcept {
  if (p) ::operator delete(static_cast<void*>(p), kTapeAlign);
}

template <typename T>
void tape_regrow(T*& data, int64_t& cap, int64_t used, int64_t need) {
  int64_t n = std::max<int64_t>({need, cap * 2, 64});
  T* fresh = tape_alloc<T>(n);
  if (used > 0) std::memcpy(fresh, data, (size_t)used * sizeof(T));
  tape_free(data);
  data = fresh;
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
  tape_free(f64);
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
      if (need > f64_cap) tape_regrow(f64, f64_cap, f64_top, need);
      break;
    case 1:
      if (need > bit_cap) {
        int64_t words = bit_cap / 64;
        tape_regrow(bits, words, (bit_top + 63) / 64, (need + 63) / 64);
        bit_cap = words * 64;
      }
      break;
    case 2:
      if (need > trip_cap) tape_regrow(trips, trip_cap, trip_top, need);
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

// The partials of special_value, times t, into adj[0..2]. Each is the
// register program's rule (adjoint_rules.hpp, program.hpp).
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

int to_int(double x) { return static_cast<int>(x); }

double unary_value(UnaryOp op, uint32_t aux, double x) {
  switch (op) {
    case UnaryOp::Neg:
      return -x;
    case UnaryOp::Exp:
      return std::exp(x);
    case UnaryOp::Log:
      return std::log(x);
    case UnaryOp::Log1p:
      return std::log1p(x);
    case UnaryOp::Expm1:
      return std::expm1(x);
    case UnaryOp::Sin:
      return std::sin(x);
    case UnaryOp::Cos:
      return std::cos(x);
    case UnaryOp::Tan:
      return std::tan(x);
    case UnaryOp::Sqrt:
      return std::sqrt(x);
    case UnaryOp::Square:
      return x * x;
    case UnaryOp::Fabs:
      return std::fabs(x);
    case UnaryOp::Tanh:
      return std::tanh(x);
    case UnaryOp::Sinh:
      return std::sinh(x);
    case UnaryOp::Cosh:
      return std::cosh(x);
    case UnaryOp::Atan:
      return std::atan(x);
    case UnaryOp::Asin:
      return std::asin(x);
    case UnaryOp::Acos:
      return std::acos(x);
    case UnaryOp::Lgamma:
      return stan::math::lgamma(x);
    case UnaryOp::Erf:
      return std::erf(x);
    case UnaryOp::Erfc:
      return std::erfc(x);
    case UnaryOp::Floor:
      return std::floor(x);
    case UnaryOp::Ceil:
      return std::ceil(x);
    case UnaryOp::Trunc:
      return std::trunc(x);
    case UnaryOp::Round:
      return std::round(x);
    case UnaryOp::Inv:
      return 1.0 / x;
    case UnaryOp::InvLogit:
      return stan::math::inv_logit(x);
    case UnaryOp::Logit:
      return stan::math::logit(x);
    case UnaryOp::INeg:
      return (double)int_negate(to_int(x));
    case UnaryOp::Not:
      return x == 0.0 ? 1.0 : 0.0;
    case UnaryOp::Log1m:
      return special_value(STANLI_JIT_SPECIAL_LOG1M, x, 0.0, 0.0);
    case UnaryOp::IAbs: {
      const int v = to_int(x);
      return (double)(v < 0 ? -v : v);
    }
    case UnaryOp::Table:
      return table_value(aux, x);
    case UnaryOp::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad unary op");
}

// Where the graph has a table row for an op, the pullback is that row, so
// that StanLIR and the graph kernel agree bitwise (Inv, Expm1, Erf, Erfc,
// Atan, Asin and Acos group their arithmetic differently from the textbook
// form).
void unary_pullback(UnaryOp op, uint32_t aux, double x, double y, double t,
                    double& acc) {
  switch (op) {
    case UnaryOp::Neg:
      acc -= t;
      break;
    case UnaryOp::Exp:
      acc += t * y;
      break;
    case UnaryOp::Log:
      acc += t / x;
      break;
    case UnaryOp::Log1p:
      acc += t / (1.0 + x);
      break;
    case UnaryOp::Expm1:
      table_pullback(OP_EXPM1, x, y, t, acc);
      break;
    case UnaryOp::Sin:
      acc += t * std::cos(x);
      break;
    case UnaryOp::Cos:
      acc += t * -std::sin(x);
      break;
    case UnaryOp::Tan:
      acc += t * (1.0 + y * y);
      break;
    case UnaryOp::Sqrt:
      if (y != 0.0) acc += t / (2.0 * y);
      break;
    case UnaryOp::Square:
      acc += t * 2.0 * x;
      break;
    case UnaryOp::Fabs:
      fabs_rule(t, x, acc);
      break;
    case UnaryOp::Tanh: {
      const double ch = std::cosh(x);
      acc += t / (ch * ch);
      break;
    }
    case UnaryOp::Sinh:
      acc += t * std::cosh(x);
      break;
    case UnaryOp::Cosh:
      acc += t * std::sinh(x);
      break;
    case UnaryOp::Atan:
      table_pullback(OP_ATAN, x, y, t, acc);
      break;
    case UnaryOp::Asin:
      table_pullback(OP_ASIN, x, y, t, acc);
      break;
    case UnaryOp::Acos:
      table_pullback(OP_ACOS, x, y, t, acc);
      break;
    case UnaryOp::Lgamma:
      acc += t * stan::math::digamma(x);
      break;
    case UnaryOp::Erf:
      table_pullback(OP_ERF, x, y, t, acc);
      break;
    case UnaryOp::Erfc:
      table_pullback(OP_ERFC, x, y, t, acc);
      break;
    case UnaryOp::Inv:
      table_pullback(OP_INV, x, y, t, acc);
      break;
    case UnaryOp::Log1m: {
      double adj[3] = {acc, 0.0, 0.0};
      special_pullback(STANLI_JIT_SPECIAL_LOG1M, x, 0.0, 0.0, y, t, adj);
      acc = adj[0];
      break;
    }
    case UnaryOp::Table:
      table_pullback(aux, x, y, t, acc);
      break;
    case UnaryOp::InvLogit:
      acc += t * logistic_slope(x, y);
      break;
    case UnaryOp::Logit:
      acc += t / (x - x * x);
      break;
    default:
      break;
  }
}

double binary_value(BinaryOp op, double a, double b) {
  switch (op) {
    case BinaryOp::Add:
      return a + b;
    case BinaryOp::Sub:
      return a - b;
    case BinaryOp::Mul:
      return a * b;
    case BinaryOp::Div:
      return a / b;
    case BinaryOp::Pow:
      return std::pow(a, b);
    case BinaryOp::Fmax:
      return std::fmax(a, b);
    case BinaryOp::Fmin:
      return std::fmin(a, b);
    case BinaryOp::Atan2:
      return std::atan2(a, b);
    case BinaryOp::Hypot:
      return std::hypot(a, b);
    case BinaryOp::IAdd:
      return (double)int_arith(IntOp::Add, to_int(a), to_int(b));
    case BinaryOp::ISub:
      return (double)int_arith(IntOp::Sub, to_int(a), to_int(b));
    case BinaryOp::IMul:
      return (double)int_arith(IntOp::Mul, to_int(a), to_int(b));
    case BinaryOp::IDiv:
      return (double)int_arith(IntOp::Div, to_int(a), to_int(b));
    case BinaryOp::IMod:
      return (double)int_arith(IntOp::Mod, to_int(a), to_int(b));
    case BinaryOp::And:
      return (a != 0.0 && b != 0.0) ? 1.0 : 0.0;
    case BinaryOp::Or:
      return (a != 0.0 || b != 0.0) ? 1.0 : 0.0;
    case BinaryOp::TripCount:
      return (double)std::max<int64_t>(0, (int64_t)b - (int64_t)a + 1);
    case BinaryOp::LogSumExp:
      return special_value(STANLI_JIT_SPECIAL_LOG_SUM_EXP, a, b, 0.0);
    case BinaryOp::LogDiffExp:
      return special_value(STANLI_JIT_SPECIAL_LOG_DIFF_EXP, a, b, 0.0);
    case BinaryOp::MultiplyLog:
      return special_value(STANLI_JIT_SPECIAL_MULTIPLY_LOG, a, b, 0.0);
    case BinaryOp::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad binary op");
}

void binary_pullback(BinaryOp op, uint8_t law, double a, double b, double y,
                     double t, double& ca, double& cb) {
  switch (op) {
    case BinaryOp::Add:
      ca += t;
      cb += t;
      break;
    case BinaryOp::Sub:
      ca += t;
      cb -= t;
      break;
    case BinaryOp::Mul:
      ca += t * b;
      cb += t * a;
      break;
    case BinaryOp::Div: {
      double da, db;
      if (law == kDivSafeGrouping)
        div_partials(t, b, y, &da, &db);
      else
        div_partials_replay(t, a, b, &da, &db);
      ca += da;
      cb += db;
      break;
    }
    case BinaryOp::Pow:
      pow_rule(law, t, a, b, y, ca, cb);
      break;
    case BinaryOp::Fmax:
      extremum_rule(true, law, t, a, b, ca, cb);
      break;
    case BinaryOp::Fmin:
      extremum_rule(false, law, t, a, b, ca, cb);
      break;
    case BinaryOp::Atan2: {
      const double d = a * a + b * b;
      ca += t * b / d;
      cb += -t * a / d;
      break;
    }
    case BinaryOp::Hypot:
      ca += t * a / y;
      cb += t * b / y;
      break;
    case BinaryOp::LogSumExp:
    case BinaryOp::LogDiffExp:
    case BinaryOp::MultiplyLog: {
      const uint32_t id =
          op == BinaryOp::LogSumExp    ? STANLI_JIT_SPECIAL_LOG_SUM_EXP
          : op == BinaryOp::LogDiffExp ? STANLI_JIT_SPECIAL_LOG_DIFF_EXP
                                       : STANLI_JIT_SPECIAL_MULTIPLY_LOG;
      double adj[3] = {ca, cb, 0.0};
      special_pullback(id, a, b, 0.0, y, t, adj);
      ca = adj[0];
      cb = adj[1];
      break;
    }
    default:
      break;
  }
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

class Exec {
 public:
  Exec(const Module& m, const Function& fn, IrFrame& f)
      : m_(m), fn_(fn), f_(f) {}

  // Runs a region up to its Yield; `yield` is that op or null.
  int32_t run_region(const Region& r, const Op*& yield) {
    yield = nullptr;
    for (uint32_t oi : r.ops) {
      const Op& op = m_.ops[oi];
      if (op.kind == OpKind::Yield) {
        yield = &op;
        return 0;
      }
      if (exec(op) != 0) return 1;
    }
    return 0;
  }

 private:
  double* V(ValueId v) const { return f_.vals + m_.val_offset[v.v]; }
  int64_t L(ValueId v) const { return m_.types[v.v].size(); }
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

  // Copies yields[first..] into dst as one parallel assignment.
  void assign_from(const Op* y, int first, const std::vector<ValueId>& dst,
                   size_t dst_first) {
    const size_t n = dst.size() - dst_first;
    if (!y || (size_t)(y->n_in - first) != n)
      throw std::logic_error("StanLIR: yield arity mismatch");
    buf_.clear();
    for (size_t k = 0; k < n; ++k) {
      const ValueId s = in(*y, first + (int)k);
      buf_.insert(buf_.end(), V(s), V(s) + L(s));
    }
    size_t at = 0;
    for (size_t k = 0; k < n; ++k) {
      const ValueId d = dst[dst_first + k];
      const int64_t len = L(d);
      std::memcpy(V(d), buf_.data() + at, (size_t)len * sizeof(double));
      at += (size_t)len;
    }
  }
  void assign_values(const std::vector<ValueId>& src,
                     const std::vector<ValueId>& dst) {
    buf_.clear();
    for (ValueId s : src) buf_.insert(buf_.end(), V(s), V(s) + L(s));
    size_t at = 0;
    for (ValueId d : dst) {
      std::memcpy(V(d), buf_.data() + at, (size_t)L(d) * sizeof(double));
      at += (size_t)L(d);
    }
  }
  std::vector<ValueId> ins_of(const Op& op, int first, int count) const {
    std::vector<ValueId> r;
    for (int k = 0; k < count; ++k) r.push_back(in(op, first + k));
    return r;
  }
  std::vector<ValueId> outs_of(const Op& op) const {
    std::vector<ValueId> r;
    for (int k = 0; k < op.n_out; ++k) r.push_back(out(op, k));
    return r;
  }

  const MessageSpec* spec_of(const Op& op) const {
    if (op.aux >= m_.message_specs.size()) return nullptr;
    const MessageSpec& spec = m_.message_specs[op.aux];
    return spec.chunks.empty() ? nullptr : &spec;
  }
  std::string message(const Op& op) const {
    if (const MessageSpec* spec = spec_of(op))
      return render_message(
          *spec, (size_t)op.n_in,
          [&](size_t k) -> const MessageShape& { return spec->shapes.at(k); },
          [&](size_t k, int64_t i) { return V(in(op, (int)k))[i]; });
    std::ostringstream s;
    s << m_.messages[op.aux];
    for (int k = 0; k < op.n_in; ++k)
      append_value(s, V(in(op, k)), L(in(op, k)));
    return s.str();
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

  int32_t exec(const Op& op);
  int32_t exec_kernel(const Op& op);
  int32_t exec_for(const Op& op);
  int32_t exec_while(const Op& op);
  int32_t exec_if(const Op& op);
  void exec_insert(const Op& op);
  void exec_adj_accum(const Op& op);

  const Module& m_;
  const Function& fn_;
  IrFrame& f_;
  std::vector<double> buf_;
};

int32_t Exec::exec(const Op& op) {
  switch (op.kind) {
    case OpKind::Const: {
      const ValueId y = out(op);
      std::memcpy(V(y), m_.pool.data() + op.aux, (size_t)L(y) * sizeof(double));
      return 0;
    }
    case OpKind::Arg: {
      const ValueId y = out(op);
      if (!f_.data) throw std::logic_error("StanLIR: no data bound");
      std::memcpy(V(y), f_.data + op.aux, (size_t)L(y) * sizeof(double));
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
      const int64_t la = L(a), lb = L(b);
      const double *av = V(a), *bv = V(b);
      double* yv = V(y);
      for (int64_t n = 0, len = L(y); n < len; ++n)
        yv[n] = binary_value((BinaryOp)op.sub, av[la == 1 ? 0 : n],
                             bv[lb == 1 ? 0 : n]);
      return 0;
    }
    case OpKind::Ternary: {
      const ValueId a = in(op, 0), b = in(op, 1), c = in(op, 2), y = out(op);
      const int64_t la = L(a), lb = L(b), lc = L(c);
      double* yv = V(y);
      const bool mix = (TernaryOp)op.sub == TernaryOp::LogMix;
      for (int64_t n = 0, len = L(y); n < len; ++n) {
        const double av = V(a)[la == 1 ? 0 : n], bv = V(b)[lb == 1 ? 0 : n],
                     cv = V(c)[lc == 1 ? 0 : n];
        yv[n] = mix ? special_value(STANLI_JIT_SPECIAL_LOG_MIX, av, bv, cv)
                    : std::fma(av, bv, cv);
      }
      return 0;
    }
    case OpKind::Cmp: {
      const ValueId a = in(op, 0), b = in(op, 1), y = out(op);
      const int64_t la = L(a), lb = L(b);
      double* yv = V(y);
      for (int64_t n = 0, len = L(y); n < len; ++n) {
        const bool r = cmp_value((CmpOp)op.sub, V(a)[la == 1 ? 0 : n],
                                 V(b)[lb == 1 ? 0 : n]);
        yv[n] = r ? 1.0 : 0.0;
      }
      return 0;
    }
    case OpKind::Select: {
      const ValueId c = in(op, 0), a = in(op, 1), b = in(op, 2), y = out(op);
      const int64_t lc = L(c), la = L(a), lb = L(b);
      double* yv = V(y);
      for (int64_t n = 0, len = L(y); n < len; ++n) {
        const bool take_a = V(c)[lc == 1 ? 0 : n] != 0.0;
        yv[n] = take_a ? V(a)[la == 1 ? 0 : n] : V(b)[lb == 1 ? 0 : n];
      }
      return 0;
    }
    case OpKind::Cast: {
      const ValueId x = in(op, 0), y = out(op);
      for (int64_t n = 0, len = L(y); n < len; ++n) {
        const double v = V(x)[n];
        switch ((CastOp)op.sub) {
          case CastOp::ToF64:
            V(y)[n] = v;
            break;
          case CastOp::ToI32:
            if (!(v >= (double)INT_MIN && v <= (double)INT_MAX))
              throw std::domain_error(
                  "StanLIR: real value out of the range of int");
            V(y)[n] = std::trunc(v);
            break;
          case CastOp::ToI1:
            V(y)[n] = v != 0.0 ? 1.0 : 0.0;
            break;
          default:
            throw std::logic_error("StanLIR: bad cast");
        }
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
    case OpKind::Reshape:
    case OpKind::Copy: {
      const ValueId x = in(op, 0), y = out(op);
      if (L(x) != L(y)) throw std::logic_error("StanLIR: copy size mismatch");
      if (V(x) != V(y)) std::memcpy(V(y), V(x), (size_t)L(y) * sizeof(double));
      return 0;
    }
    case OpKind::Concat: {
      double* yv = V(out(op));
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId x = in(op, k);
        std::memcpy(yv, V(x), (size_t)L(x) * sizeof(double));
        yv += L(x);
      }
      return 0;
    }
    case OpKind::Reduce: {
      const ValueId x = in(op, 0);
      const double* xv = V(x);
      const int64_t n = L(x);
      double r = 0.0;
      switch ((ReduceOp)op.sub) {
        case ReduceOp::Sum:
          r = sum_grouped(xv, n, (SumGrouping)op.law, (int64_t)op.aux);
          break;
        case ReduceOp::Max:
        case ReduceOp::Min: {
          const bool mx = (ReduceOp)op.sub == ReduceOp::Max;
          const SumGrouping grouping = (SumGrouping)op.law;
          if (n > 0 && grouping == SumGrouping::Phased) {
            // A data container read at an offset into its owner: replay
            // Eigen's packets from that phase.
            r = extrema_phased(xv, n, (int64_t)op.aux, mx);
            break;
          }
          if (n > 0 && grouping == SumGrouping::Packet) {
            // Stan Math reduces a data container with Eigen's packets.
            const Eigen::Map<const Eigen::VectorXd> input(xv, (Eigen::Index)n);
            const auto owning = input.unaryExpr(
                Eigen::internal::core_cast_op<double, double>());
            r = mx ? stan::math::max(owning) : stan::math::min(owning);
            break;
          }
          r = mx ? -std::numeric_limits<double>::infinity()
                 : std::numeric_limits<double>::infinity();
          if (n > 0) r = xv[0];
          for (int64_t k = 1; k < n; ++k)
            if (mx ? xv[k] > r : xv[k] < r) r = xv[k];
          break;
        }
        case ReduceOp::LogSumExp:
          r = stan::math::log_sum_exp(
              Eigen::Map<const Eigen::VectorXd>(xv, (Eigen::Index)n));
          break;
        default:
          throw std::logic_error("StanLIR: bad reduction");
      }
      V(out(op))[0] = r;
      return 0;
    }
    case OpKind::CallKernel:
    case OpKind::Rng:
      return exec_kernel(op);
    case OpKind::For:
      return exec_for(op);
    case OpKind::While:
      return exec_while(op);
    case OpKind::If:
      return exec_if(op);
    case OpKind::Yield:
      return 0;
    case OpKind::TargetAdd: {
      const ValueId x = in(op, 0);
      // One addition per element, in order, as the register program adds
      // each element of `target += v` to its target register.
      for (int64_t n = 0, len = L(x); n < len; ++n) f_.lp += V(x)[n];
      return 0;
    }
    case OpKind::Reject: {
      const MessageSpec* spec = spec_of(op);
      throw_message(spec ? spec->error : MessageError::Domain, message(op));
    }
    case OpKind::FatalError:
      throw FatalError(message(op));
    case OpKind::Print:
      if (f_.print_sink)
        *f_.print_sink += message(op) + "\n";
      else
        execute_message(MessageAction::Print, message(op));
      return 0;
    case OpKind::CheckIndex: {
      const double raw = V(in(op, 0))[0];
      const int64_t size = (int64_t)op.aux;
      if (!(raw >= 1.0 && raw <= (double)size)) {
        if (raw != raw) throw std::domain_error("StanLIR: index is NaN");
        if (op.sub)
          throw std::out_of_range(index_out_of_range_message(
              m_.messages[op.sub - 1u].c_str(), size, (int64_t)raw));
        index_error((int64_t)raw - 1, size);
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
      exec_adj_accum(op);
      return 0;
    case OpKind::AdjZero: {
      const ValueId v = in(op, 0);
      double* c = C(v);
      if (op.n_in == 1) {
        std::fill(c, c + L(v), 0.0);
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
    case OpKind::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad op kind");
}

void Exec::exec_insert(const Op& op) {
  const ValueId x = in(op, 0), v = in(op, op.n_in - 1), y = out(op);
  const int n_idx = op.n_in - 2;
  const int64_t size = L(x), lv = L(v);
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

int32_t Exec::exec_kernel(const Op& op) {
  const KernelSite& site = m_.sites[op.aux];
  KernelCtx& ctx = f_.ctxs[op.aux];
  if (site.prebound) {
    const KernelCall call = (KernelCall)op.sub;
    if (call != KernelCall::BackwardPop && call != KernelCall::BackwardRead)
      return stanli_ir_call(&ctx, site.forward, &f_);
    // The scalar adjoints are the only fields that move between sweeps;
    // kernels take them by value.
    if (ctx.out_adj_vec.len == 1 && ctx.out_adj_vec.data)
      ctx.out_adj = ctx.out_adj_vec.data[0];
    const int n = op.law;
    if ((op.n_in - 2 * n) / 2 > 1) {
      const ValueId out1 = in(op, 2 * n + 1);
      ctx.out2_adj = has_cell(out1) ? C(out1)[0] : 0.0;
    }
    return stanli_ir_call(&ctx, site.backward, &f_);
  }
  ctx = KernelCtx{};
  ctx.variant = site.variant;
  ctx.idata = site.idata.empty() ? nullptr : site.idata.data();
  ctx.n_idata = (int64_t)site.idata.size();
  ctx.udata = site.udata.get();
  ctx.eval_state = f_.eval_state;
  ctx.unit_seed = site.unit_seed ? 1 : 0;
  ctx.state = f_.states ? f_.states[op.aux] : nullptr;
  const KernelCall call = (KernelCall)op.sub;
  const bool backward =
      call == KernelCall::BackwardPop || call == KernelCall::BackwardRead;
  TapeArena& tape = f_.tape;
  if (!backward) {
    const int n = op.n_in;
    if (n > 6) throw std::logic_error("StanLIR: a kernel takes at most 6");
    for (int k = 0; k < n; ++k) ctx.in[k] = Desc{V(in(op, k)), L(in(op, k))};
    ctx.n_in = n;
    ctx.out = Desc{V(out(op, 0)), L(out(op, 0))};
    if (op.n_out > 1) ctx.out2 = Desc{V(out(op, 1)), L(out(op, 1))};
    const int64_t len = site.scratch_len;
    const int64_t saved_top = tape.f64_top;
    int64_t pad = 0;
    if (len > 0) {
      const int64_t start = tape.f64_top;
      pad = (kScratchAlignment - start % kScratchAlignment) % kScratchAlignment;
      tape.reserve_f64(start + pad + len + 1);
      ctx.scratch = tape.f64 + start + pad;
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
    ctx.in[k] = Desc{V(val), L(val)};
    const bool receives = has_cell(orig) && ((site.adjoint_mask >> k) & 1u);
    ctx.in_adj[k] = Desc{receives ? C(orig) : nullptr, L(orig)};
  }
  ctx.n_in = n;
  const ValueId out0 = in(op, 2 * n), val0 = in(op, 2 * n + k_out);
  ctx.out = Desc{V(val0), L(val0)};
  if (has_cell(out0)) {
    ctx.out_adj_vec = Desc{C(out0), L(out0)};
    ctx.out_adj = C(out0)[0];
  } else {
    ctx.out_adj_vec = Desc{nullptr, L(out0)};
  }
  if (k_out > 1) {
    const ValueId out1 = in(op, 2 * n + 1), val1 = in(op, 2 * n + k_out + 1);
    ctx.out2 = Desc{V(val1), L(val1)};
    ctx.out2_adj = has_cell(out1) ? C(out1)[0] : 0.0;
  }
  const int64_t len = site.scratch_len;
  if (len > 0) {
    int64_t& pos = f64_pos(call == KernelCall::BackwardRead);
    if (pos < len + 1) throw std::logic_error("StanLIR: scratch underflow");
    const int64_t pad = (int64_t)tape.f64[pos - 1];
    ctx.scratch = tape.f64 + (pos - 1 - len);
    pos -= len + 1 + pad;
  }
  return stanli_ir_call(&ctx, site.backward, &f_);
}

int32_t Exec::exec_for(const Op& op) {
  const Region& body = m_.region(op, 0);
  const Op* y = nullptr;
  if (op.law & kForReverse) {
    const int64_t trip = (int64_t)V(in(op, 0))[0];
    for (int64_t t = trip - 1; t >= 0; --t)
      if (run_region(body, y) != 0) return 1;
    return 0;
  }
  const int64_t lo = (int64_t)V(in(op, 0))[0], hi = (int64_t)V(in(op, 1))[0];
  const int64_t trip = std::max<int64_t>(0, hi - lo + 1);
  const std::vector<ValueId> init = ins_of(op, 2, op.n_in - 2);
  std::vector<ValueId> carried(body.args.begin() + 1, body.args.end());
  assign_values(init, carried);
  for (int64_t t = 0; t < trip; ++t) {
    V(body.args[0])[0] = (double)(lo + t);
    if (run_region(body, y) != 0) return 1;
    assign_from(y, 0, body.args, 1);
  }
  assign_values(carried, outs_of(op));
  if (op.law & kLoopPushTrip) f_.tape.push_trip(trip);
  return 0;
}

int32_t Exec::exec_while(const Op& op) {
  const Region& before = m_.region(op, 0);
  const Region& after = m_.region(op, 1);
  assign_values(ins_of(op, 0, op.n_in), before.args);
  int64_t n = 0;
  const Op* y = nullptr;
  for (;;) {
    if (run_region(before, y) != 0) return 1;
    if (!y || y->n_in < 1) throw std::logic_error("StanLIR: while condition");
    if (V(in(*y, 0))[0] == 0.0) {
      assign_from(y, 1, outs_of(op), 0);
      break;
    }
    assign_from(y, 1, after.args, 0);
    if (run_region(after, y) != 0) return 1;
    assign_from(y, 0, before.args, 0);
    ++n;
  }
  if (op.law & kLoopPushTrip) f_.tape.push_trip(n);
  return 0;
}

int32_t Exec::exec_if(const Op& op) {
  const bool c = V(in(op, 0))[0] != 0.0;
  const Op* y = nullptr;
  if (run_region(m_.region(op, c ? 0 : 1), y) != 0) return 1;
  if (op.n_out > 0) assign_from(y, 0, outs_of(op), 0);
  if (op.law & kIfPushBit) f_.tape.push_bit(c);
  return 0;
}

void Exec::exec_adj_accum(const Op& op) {
  const AdjMode mode = (AdjMode)op.sub;
  switch (mode) {
    case AdjMode::Whole: {
      const ValueId dst = in(op, 0), src = in(op, 1);
      double* c = C(dst);
      const double* s = V(src);
      const int64_t ld = L(dst), ls = L(src);
      if (ld == ls) {
        for (int64_t n = 0; n < ld; ++n) c[n] += s[n];
      } else if (ld == 1) {
        for (int64_t n = 0; n < ls; ++n) c[0] += s[n];
      } else if (ls == 1) {
        for (int64_t n = 0; n < ld; ++n) c[n] += s[0];
      } else {
        throw std::logic_error("StanLIR: adjoint size mismatch");
      }
      return;
    }
    case AdjMode::Assign: {
      const ValueId dst = in(op, 0), src = in(op, 1);
      std::memcpy(C(dst), V(src), (size_t)L(dst) * sizeof(double));
      return;
    }
    case AdjMode::Index: {
      const ValueId dst = in(op, 0);
      C(dst)[flat_index(op, 2, op.n_in - 2, m_.type(dst))] += V(in(op, 1))[0];
      return;
    }
    case AdjMode::Slice: {
      const ValueId dst = in(op, 0), src = in(op, 1);
      double* c = C(dst);
      for (int64_t n = 0, len = L(dst); n < len; ++n)
        c[n] += V(src)[op.aux + n];
      return;
    }
    case AdjMode::Scatter: {
      const ValueId dst = in(op, 0), src = in(op, 1), idx = in(op, 2);
      double* c = C(dst);
      const int64_t n_idx = L(idx), ls = L(src), size = L(dst);
      for (int64_t k = 0; k < n_idx; ++k) {
        const int64_t n = (op.law & kDescending) ? n_idx - 1 - k : k;
        c[checked_index(V(idx)[n], size)] += V(src)[ls == 1 ? 0 : n];
      }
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
      if (op.n_in == 3 && m_.type(in(op, 2)).rank >= 1) {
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
      double* c = C(dst);
      for (int64_t n = 0, len = L(dst); n < len; ++n) c[n] += f_.lp_adj;
      return;
    }
    case AdjMode::SelectRoute: {
      const ValueId dst = in(op, 0), c = in(op, 1), seed = in(op, 2);
      double* cd = C(dst);
      const int64_t lc = L(c), ld = L(dst);
      const bool want = op.aux != 0;
      for (int64_t n = 0, len = L(seed); n < len; ++n)
        if ((V(c)[lc == 1 ? 0 : n] != 0.0) == want)
          cd[ld == 1 ? 0 : n] += V(seed)[n];
      return;
    }
    case AdjMode::UnaryRule: {
      const ValueId dst = in(op, 0), x = in(op, 1), y = in(op, 2);
      const ValueId seed = in(op, 3);
      double* c = C(dst);
      for (int64_t n = 0, len = L(seed); n < len; ++n)
        unary_pullback((UnaryOp)(op.aux & 0xFFFFu), op.aux >> 16, V(x)[n],
                       V(y)[n], V(seed)[n], c[n]);
      return;
    }
    case AdjMode::BinaryRule: {
      const ValueId da = in(op, 0), db = in(op, 1), a = in(op, 2);
      const ValueId b = in(op, 3), y = in(op, 4), seed = in(op, 5);
      const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
      const BinaryOp bop = (BinaryOp)(op.aux & 0xFFFFu);
      double* ca = act_a ? C(da) : nullptr;
      double* cb = act_b ? C(db) : nullptr;
      const int64_t la = L(a), lb = L(b);
      double sink_a = 0.0, sink_b = 0.0;
      for (int64_t n = 0, len = L(seed); n < len; ++n) {
        const int64_t ia = la == 1 ? 0 : n, ib = lb == 1 ? 0 : n;
        double& ra = ca ? ca[ia] : sink_a;
        double& rb = cb ? cb[ib] : sink_b;
        binary_pullback(bop, op.law, V(a)[ia], V(b)[ib], V(y)[n], V(seed)[n],
                        ra, rb);
      }
      return;
    }
    case AdjMode::TernaryRule: {
      // Fma: a*b + c. LogMix: log_mix_rule.
      const ValueId a = in(op, 3), b = in(op, 4), c = in(op, 5);
      const ValueId y = in(op, 6), seed = in(op, 7);
      const int64_t la = L(a), lb = L(b), lc = L(c);
      double* ca = ((op.aux >> 16) & 1u) ? C(in(op, 0)) : nullptr;
      double* cb = ((op.aux >> 17) & 1u) ? C(in(op, 1)) : nullptr;
      double* cc = ((op.aux >> 18) & 1u) ? C(in(op, 2)) : nullptr;
      const bool mix = (TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix;
      for (int64_t n = 0, len = L(seed); n < len; ++n) {
        const double t = V(seed)[n];
        const int64_t ia = la == 1 ? 0 : n, ib = lb == 1 ? 0 : n,
                      ic = lc == 1 ? 0 : n;
        if (mix) {
          double adj[3] = {ca ? ca[ia] : 0.0, cb ? cb[ib] : 0.0,
                           cc ? cc[ic] : 0.0};
          special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, V(a)[ia], V(b)[ib],
                           V(c)[ic], V(y)[n], t, adj);
          if (ca) ca[ia] = adj[0];
          if (cb) cb[ib] = adj[1];
          if (cc) cc[ic] = adj[2];
          continue;
        }
        if (ca) ca[ia] += t * V(b)[ib];
        if (cb) cb[ib] += t * V(a)[ia];
        if (cc) cc[ic] += t;
      }
      return;
    }
    case AdjMode::ReduceRule: {
      const ValueId dst = in(op, 0), x = in(op, 1), y = in(op, 2);
      const double t = V(in(op, 3))[0];
      double* c = C(dst);
      const int64_t n = L(dst);
      switch ((ReduceOp)op.aux) {
        case ReduceOp::Sum:
          for (int64_t k = 0; k < n; ++k) c[k] += t;
          break;
        case ReduceOp::Max:
        case ReduceOp::Min: {
          const double r = V(y)[0];
          for (int64_t k = 0; k < n; ++k) {
            const double xv = V(x)[k];
            if (xv == r || (std::isnan(xv) && std::isnan(r))) {
              c[k] += t;
              break;
            }
          }
          break;
        }
        case ReduceOp::LogSumExp: {
          // Stan Math's reverse mode (and OP_LOG_SUM_EXP) takes the partials
          // as one Eigen array exp, whose packet exp can round a last bit
          // away from std::exp.
          const Eigen::ArrayXd partials =
              (Eigen::Map<const Eigen::ArrayXd>(V(x), (Eigen::Index)n) -
               V(y)[0])
                  .exp();
          for (int64_t k = 0; k < n; ++k) c[k] += t * partials[k];
          break;
        }
        default:
          throw std::logic_error("StanLIR: bad reduction");
      }
      return;
    }
    case AdjMode::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad adjoint mode");
}

}  // namespace

int32_t interpret(const Module& m, uint32_t fn_idx, IrFrame& frame) noexcept {
  try {
    const Function& fn = m.functions[fn_idx];
    Exec e(m, fn, frame);
    const Op* y = nullptr;
    return e.run_region(m.regions[fn.body], y);
  } catch (...) {
    frame.exception = std::current_exception();
    return 1;
  }
}

// ---------------------------------------------------------------------------
// InterpRunner

InterpRunner::InterpRunner(const Module& m, AdResult ad, uint32_t logprob_fn,
                           uint32_t wa_fn)
    : m_(m), ad_(ad), lp_fn_(logprob_fn), wa_fn_(wa_fn) {
  if (m.val_offset.size() != m.types.size())
    throw std::logic_error("StanLIR: call layout_values before running");
  vals_.assign((size_t)m.n_vals, 0.0);
  if (ad.bwd_fn != kNone)
    adj_.assign((size_t)m.functions[ad.bwd_fn].n_adj, 0.0);
  ctxs_.resize(m.sites.size());
  states_.resize(m.sites.size());
  state_ptrs_.assign(m.sites.size(), nullptr);
  for (size_t k = 0; k < m.sites.size(); ++k) {
    const KernelSite& s = m.sites[k];
    site_fns_.push_back(reinterpret_cast<const void*>(s.forward));
    site_fns_.push_back(reinterpret_cast<const void*>(s.backward));
    if (s.make_state) {
      // The same Op and slot lengths the graph executor would bind.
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
}

int64_t InterpRunner::n_params() const {
  const uint32_t fn = ad_.fwd_fn != kNone ? ad_.fwd_fn
                      : lp_fn_ != kNone   ? lp_fn_
                                          : wa_fn_;
  int64_t n = 0;
  for (ValueId p : m_.functions[fn].params) n += m_.type(p).size();
  return n;
}

int64_t InterpRunner::n_results() const {
  const uint32_t fn = ad_.fwd_fn != kNone ? ad_.fwd_fn
                      : lp_fn_ != kNone   ? lp_fn_
                                          : wa_fn_;
  int64_t n = 0;
  for (ValueId r : m_.functions[fn].results) n += m_.type(r).size();
  return n;
}

void InterpRunner::prepare(int32_t mode, bool values_only) {
  frame_.tape.reset();
  frame_.lp = 0.0;
  frame_.reverse_ready = false;
  frame_.exception = nullptr;
  frame_.mode = mode;
  eval_.values_only = values_only;
  eval_.no_reverse = values_only;
  eval_.unit_reverse_follows = mode == 0;
  eval_.wa_rng = nullptr;
}

void InterpRunner::load_params(const Function& fn, const double* params) {
  for (ValueId p : fn.params) {
    const int64_t len = m_.type(p).size();
    std::memcpy(vals_.data() + m_.val_offset[p.v], params,
                (size_t)len * sizeof(double));
    params += len;
  }
}

void InterpRunner::run_or_throw(uint32_t fn) {
  if (interpret(m_, fn, frame_) != 0) {
    frame_.reverse_ready = false;
    std::exception_ptr e = frame_.exception;
    frame_.exception = nullptr;
    if (!e) throw std::logic_error("StanLIR: failure without an exception");
    std::rethrow_exception(e);
  }
}

double InterpRunner::forward(const double* params) {
  prepare(0, false);
  load_params(m_.functions[ad_.fwd_fn], params);
  run_or_throw(ad_.fwd_fn);
  frame_.reverse_ready = true;
  return frame_.lp;
}

void InterpRunner::run_backward(const double* seeds, double lp_adj,
                                double* grad, bool continue_params) {
  if (!frame_.reverse_ready)
    throw std::logic_error(
        "StanLIR: a reverse sweep needs a successful forward first");
  const Function& fwd = m_.functions[ad_.fwd_fn];
  const Function& bwd = m_.functions[ad_.bwd_fn];
  std::fill(adj_.begin(), adj_.end(), 0.0);
  if (bwd.multi_sweep)
    frame_.tape.rewind_cursors();
  else
    frame_.reverse_ready = false;
  frame_.lp_adj = lp_adj;
  frame_.mode = 0;
  std::vector<bool> seen(bwd.n_adj_cells, false);
  if (continue_params) {
    // The parameters' adjoints so far come first: everything this sweep
    // adds to them happens after them, as in the caller's own order.
    const double* start = grad;
    for (ValueId p : fwd.params) {
      const int64_t len = m_.type(p).size();
      const uint32_t cell =
          p.v < bwd.val_to_adj_cell.size() ? bwd.val_to_adj_cell[p.v] : kNone;
      if (cell != kNone) {
        double* c = adj_.data() + bwd.adj_cell_offset[cell];
        for (int64_t k = 0; k < len; ++k)
          c[k] = seen[cell] ? c[k] + start[k] : start[k];
        seen[cell] = true;
      }
      start += len;
    }
  }
  if (seeds) {
    for (ValueId r : fwd.results) {
      const int64_t len = m_.type(r).size();
      const uint32_t cell =
          r.v < bwd.val_to_adj_cell.size() ? bwd.val_to_adj_cell[r.v] : kNone;
      if (cell != kNone) {
        double* c = adj_.data() + bwd.adj_cell_offset[cell];
        for (int64_t k = 0; k < len; ++k)
          c[k] = seen[cell] ? c[k] + seeds[k] : seeds[k];
        seen[cell] = true;
      }
      seeds += len;
    }
  }
  run_or_throw(ad_.bwd_fn);
  for (ValueId p : fwd.params) {
    const int64_t len = m_.type(p).size();
    const uint32_t cell =
        p.v < bwd.val_to_adj_cell.size() ? bwd.val_to_adj_cell[p.v] : kNone;
    for (int64_t k = 0; k < len; ++k)
      grad[k] = cell != kNone
                    ? adj_[(size_t)bwd.adj_cell_offset[cell] + (size_t)k]
                : continue_params ? grad[k]
                                  : 0.0;
    grad += len;
  }
}

void InterpRunner::backward(double* grad) { run_backward(nullptr, 1.0, grad); }

void InterpRunner::reverse(const double* seeds, double lp_adj, double* grad) {
  run_backward(seeds, lp_adj, grad);
}

void InterpRunner::reverse_continue(const double* seeds, double lp_adj,
                                    double* grad) {
  run_backward(seeds, lp_adj, grad, true);
}

void InterpRunner::read_results(uint32_t fn, double* out) const {
  for (ValueId r : m_.functions[fn].results) {
    const int64_t len = m_.type(r).size();
    std::memcpy(out, vals_.data() + m_.val_offset[r.v],
                (size_t)len * sizeof(double));
    out += len;
  }
}

double InterpRunner::forward_double(const double* params) {
  const uint32_t fn = lp_fn_ != kNone ? lp_fn_ : ad_.fwd_fn;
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
    std::memcpy(results, vals_.data() + m_.val_offset[r.v],
                (size_t)len * sizeof(double));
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

extern "C" double jit_table_value(uint32_t opcode, double x) noexcept {
  try {
    return stanli::ir::table_value(opcode, x);
  } catch (...) {
    return std::numeric_limits<double>::quiet_NaN();
  }
}
extern "C" double jit_table_pullback(uint32_t opcode, double x, double y,
                                     double seed, double acc) noexcept {
  try {
    stanli::ir::table_pullback(opcode, x, y, seed, acc);
  } catch (...) {
    acc = std::numeric_limits<double>::quiet_NaN();
  }
  return acc;
}
extern "C" double jit_special_value(uint32_t id, double a, double b,
                                    double c) noexcept {
  try {
    return stanli::ir::special_value(id, a, b, c);
  } catch (...) {
    return std::numeric_limits<double>::quiet_NaN();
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
                                    const double* const* values) noexcept {
  try {
    IrFrame* f = as_frame(frame);
    const auto* m = static_cast<const stanli::ir::Module*>(f->module);
    if (!m || message >= m->message_specs.size())
      throw std::logic_error("StanLIR: message template is unavailable");
    const stanli::MessageSpec& spec = m->message_specs[message];
    const std::string text = stanli::render_message(
        spec, n_values,
        [&](size_t k) -> const stanli::MessageShape& {
          return spec.shapes.at(k);
        },
        [&](size_t k, int64_t i) { return values[k][i]; });
    if (kind == 0) {
      if (f->print_sink)
        f->print_sink->append(text).append("\n");
      else
        stanli::execute_message(stanli::MessageAction::Print, text);
      return 0;
    }
    if (kind == 2) throw stanli::FatalError(text);
    stanli::throw_message(spec.error, text);
  } catch (...) {
    return store_error(frame, std::current_exception());
  }
}

template <typename F>
const void* fn_ptr(F* f) {
  return reinterpret_cast<const void*>(f);
}

}  // namespace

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
      fn_ptr(&jit_message_spec)};
  return table;
}
