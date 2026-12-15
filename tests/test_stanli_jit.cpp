// Tests for the Cranelift code generator (rust/stanli_jit) through the
// runtime's locked C ABI (stanli_jit.h) and its executable-memory companion
// (stanli_jit_exec.h).
//
// Self-contained: links only the prelinked stanli_jit archive. Slr1Builder
// writes SLR1 buffers byte for byte as serialize_slr1 does
// (runtime/src/stanlir_ad.cpp), and TestFrame is a stand-in for IrFrame
// whose fields are deliberately in a different order: generated code must
// find every field through the frame offsets in the SLR1 header. Expected
// values come from scalar C++ that mirrors runtime/src/stanlir_interp.cpp.
//
//   test_stanli_jit          run the tests (N = 10000 for the GLM timing)
//   test_stanli_jit --bench  also time N = 100000 and compile latency

#include <stanli/stanli_jit.h>
#include <stanli_jit_exec.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <climits>
#include <cstdint>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(__GNUC__)
#define SJ_NOINLINE __attribute__((noinline))
#else
#define SJ_NOINLINE
#endif

static_assert(sizeof(stanli_jit_frame_offsets) == 52 * sizeof(uint32_t),
              "52 offset words");
static_assert(STANLI_JIT_FN_COUNT == 54, "54 callouts");
static_assert(STANLI_JIT_ABI_VERSION == 9 && STANLI_SLR1_VERSION == 6,
              "ABI 9, SLR1 v6");

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    ++g_checks;                                                             \
    if (!(cond)) {                                                          \
      ++g_failures;                                                         \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, \
                   #cond);                                                  \
    }                                                                       \
  } while (0)

#define CHECK_EQ_I(a, b)                                                   \
  do {                                                                     \
    ++g_checks;                                                            \
    const long long sj_a = static_cast<long long>(a);                      \
    const long long sj_b = static_cast<long long>(b);                      \
    if (sj_a != sj_b) {                                                    \
      ++g_failures;                                                        \
      std::fprintf(stderr, "%s:%d: %s == %lld, expected %lld\n", __FILE__, \
                   __LINE__, #a, sj_a, sj_b);                              \
    }                                                                      \
  } while (0)

unsigned long long bits_of(double a) {
  uint64_t x;
  std::memcpy(&x, &a, 8);
  return (unsigned long long)x;
}

bool same_bits(double a, double b) {
  uint64_t x, y;
  std::memcpy(&x, &a, 8);
  std::memcpy(&y, &b, 8);
  return x == y;
}

// The same bits, or both NaN. The sign of a NaN that arithmetic produces is
// not stable across compilers: clang compiles the interpreter's
// `t * -std::sin(x)` as `(-t) * sin(x)`, which keeps sin's NaN positive, so
// neither the reference nor the runtime fixes it. Rules compare NaNs by
// class; every other value by bits.
bool same_value(double a, double b) {
  return same_bits(a, b) || (std::isnan(a) && std::isnan(b));
}

#define CHECK_BITS(a, b)                                                  \
  do {                                                                    \
    ++g_checks;                                                           \
    const double sj_a = (a), sj_b = (b);                                  \
    if (!same_bits(sj_a, sj_b)) {                                         \
      ++g_failures;                                                       \
      std::fprintf(stderr, "%s:%d: %s == %.17g, expected %.17g (bits)\n", \
                   __FILE__, __LINE__, #a, sj_a, sj_b);                   \
    }                                                                     \
  } while (0)

double now_seconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// ---- The stand-in frame ----------------------------------------------------

struct Desc {
  double* data;
  int64_t len;
};

// KernelCtx's fields, in another order, plus one field without an offset
// that generated code must leave alone.
struct TestCtx {
  double out_adj;
  double out2_adj;
  uint8_t unit_seed;
  uint8_t variant;
  int8_t dyn_extent_in;  // no offset: keeps the runtime's value
  int32_t n_in;
  Desc out_adj_vec;
  Desc out;
  Desc out2;
  Desc in_adj[6];
  Desc in[6];
  const int* idata;
  int64_t n_idata;
  const void* udata;
  void* eval_state;
  double* scratch;
  void* state;
};

// IrFrame's fields, in another order.
struct TestFrame {
  int32_t mode;
  bool multi_sweep;
  bool reverse_ready;
  double lp_adj;
  double lp;
  const void* const* fns;
  const void* const* site_fns;
  void* eval_state;
  TestCtx* ctxs;
  int64_t n_ctxs;
  int64_t f64_cursor;
  int64_t bit_cursor;
  int64_t trip_cursor;
  double* f64;
  int64_t f64_top;
  int64_t f64_cap;
  uint64_t* bits;
  int64_t bit_top;
  int64_t bit_cap;  // in bits
  int64_t* trips;
  int64_t trip_top;
  int64_t trip_cap;
  const double* pool;
  const double* data;
  double* adj;
  int64_t n_adj;
  double* vals;
  int64_t n_vals;
  void* owner;  // Owner*
  void* const* states;
  const void* module;  // the builder's messages
  uint64_t ctx_bound;
  double lp_comp;
};

stanli_jit_frame_offsets make_offsets() {
  stanli_jit_frame_offsets o{};
#define SJ_F(field, member) o.field = (uint32_t)offsetof(TestFrame, member)
#define SJ_C(field, member) o.field = (uint32_t)offsetof(TestCtx, member)
  o.frame_size = (uint32_t)sizeof(TestFrame);
  SJ_F(vals, vals);
  SJ_F(n_vals, n_vals);
  SJ_F(adj, adj);
  SJ_F(n_adj, n_adj);
  SJ_F(data, data);
  SJ_F(pool, pool);
  SJ_F(tape_f64, f64);
  SJ_F(tape_f64_top, f64_top);
  SJ_F(tape_f64_cap, f64_cap);
  SJ_F(tape_f64_cursor, f64_cursor);
  SJ_F(tape_bits, bits);
  SJ_F(tape_bit_top, bit_top);
  SJ_F(tape_bit_cap, bit_cap);
  SJ_F(tape_bit_cursor, bit_cursor);
  SJ_F(tape_trips, trips);
  SJ_F(tape_trip_top, trip_top);
  SJ_F(tape_trip_cap, trip_cap);
  SJ_F(tape_trip_cursor, trip_cursor);
  SJ_F(ctxs, ctxs);
  SJ_F(n_ctxs, n_ctxs);
  SJ_F(fns, fns);
  SJ_F(site_fns, site_fns);
  SJ_F(eval_state, eval_state);
  SJ_F(lp, lp);
  SJ_F(lp_adj, lp_adj);
  SJ_F(mode, mode);
  SJ_F(reverse_ready, reverse_ready);
  SJ_F(multi_sweep, multi_sweep);
  SJ_F(states, states);
  SJ_F(module, module);
  SJ_F(ctx_bound, ctx_bound);
  SJ_F(lp_comp, lp_comp);
  o.ctx_size = (uint32_t)sizeof(TestCtx);
  SJ_C(ctx_in, in);
  SJ_C(ctx_n_in, n_in);
  SJ_C(ctx_out, out);
  SJ_C(ctx_variant, variant);
  SJ_C(ctx_scratch, scratch);
  SJ_C(ctx_idata, idata);
  SJ_C(ctx_n_idata, n_idata);
  SJ_C(ctx_udata, udata);
  SJ_C(ctx_eval_state, eval_state);
  SJ_C(ctx_state, state);
  SJ_C(ctx_out2, out2);
  SJ_C(ctx_in_adj, in_adj);
  SJ_C(ctx_out_adj, out_adj);
  SJ_C(ctx_out_adj_vec, out_adj_vec);
  SJ_C(ctx_out2_adj, out2_adj);
  SJ_C(ctx_unit_seed, unit_seed);
#undef SJ_F
#undef SJ_C
  o.desc_size = (uint32_t)sizeof(Desc);
  o.scratch_alignment = 8;
  return o;
}

struct Owner {
  std::exception_ptr exc;
  std::string print;
};

TestFrame* as_test(stanli_jit_frame* f) {
  return reinterpret_cast<TestFrame*>(f);
}
int32_t store(stanli_jit_frame* f, std::exception_ptr e) {
  static_cast<Owner*>(as_test(f)->owner)->exc = std::move(e);
  return 1;
}

using KernelFn = void (*)(TestCtx&);

std::atomic<int> g_grows{0};
// Set by the test that makes a tape grow fail, as an allocation would.
std::atomic<bool> g_grow_fails{false};

extern "C" int32_t cb_call_kernel(void* ctx, const void* fn,
                                  stanli_jit_frame* f) noexcept {
  try {
    reinterpret_cast<KernelFn>(const_cast<void*>(fn))(
        *static_cast<TestCtx*>(ctx));
    return 0;
  } catch (...) {
    return store(f, std::current_exception());
  }
}

template <typename T>
void regrow(T*& p, int64_t& cap, int64_t used, int64_t need) {
  const int64_t n = std::max<int64_t>({need, cap * 2, 64});
  T* fresh = new T[(size_t)n]();
  if (used > 0) std::memcpy(fresh, p, (size_t)used * sizeof(T));
  delete[] p;
  p = fresh;
  cap = n;
}

extern "C" int32_t cb_tape_grow(stanli_jit_frame* f, int32_t which,
                                int64_t need) noexcept {
  TestFrame* t = as_test(f);
  ++g_grows;
  if (g_grow_fails) return store(f, std::make_exception_ptr(std::bad_alloc()));
  switch (which) {
    case 0:
      if (need > t->f64_cap) regrow(t->f64, t->f64_cap, t->f64_top, need);
      return 0;
    case 1:
      if (need > t->bit_cap) {
        int64_t words = t->bit_cap / 64;
        regrow(t->bits, words, (t->bit_top + 63) / 64, (need + 63) / 64);
        t->bit_cap = words * 64;
      }
      return 0;
    case 2:
      if (need > t->trip_cap) regrow(t->trips, t->trip_cap, t->trip_top, need);
      return 0;
  }
  return store(f, std::make_exception_ptr(std::logic_error("bad tape")));
}
extern "C" int32_t cb_reject(stanli_jit_frame* f, const char* text,
                             size_t len) noexcept {
  return store(
      f, std::make_exception_ptr(std::domain_error(std::string(text, len))));
}
extern "C" int32_t cb_div_zero(stanli_jit_frame* f) noexcept {
  return store(f, std::make_exception_ptr(
                      std::domain_error("integer division by zero")));
}
std::string index_message(int64_t index, int64_t size) {
  return "index " + std::to_string(index + 1) +
         " out of range; expecting index to be between 1 and " +
         std::to_string(size);
}
extern "C" int32_t cb_index_err(stanli_jit_frame* f, int64_t index,
                                int64_t size) noexcept {
  return store(f, std::make_exception_ptr(
                      std::out_of_range(index_message(index, size))));
}

#define SJ_DEFINE(name) \
  extern "C" double cb_##name(double x) noexcept { return std::name(x); }
SJ_DEFINE(exp)
SJ_DEFINE(log)
SJ_DEFINE(log1p)
SJ_DEFINE(expm1)
SJ_DEFINE(sin)
SJ_DEFINE(cos)
SJ_DEFINE(tan)
SJ_DEFINE(lgamma)
SJ_DEFINE(erf)
SJ_DEFINE(erfc)
SJ_DEFINE(floor)
SJ_DEFINE(ceil)
SJ_DEFINE(trunc)
SJ_DEFINE(round)
SJ_DEFINE(tanh)
SJ_DEFINE(sinh)
SJ_DEFINE(cosh)
SJ_DEFINE(atan)
SJ_DEFINE(asin)
SJ_DEFINE(acos)
#undef SJ_DEFINE
extern "C" double cb_pow(double x, double y) noexcept { return std::pow(x, y); }

// ABI 2. The runtime's versions call the interpreter's functions
// (stanlir_interp.cpp); these call the references below, so the tests
// check the plumbing and the references check the arithmetic.
double un_ref(uint16_t op, double x);
double bin_ref(uint16_t op, double a, double b);
void unary_pullback_ref(uint16_t op, double x, double y, double t, double& acc);
void binary_pullback_ref(uint16_t op, uint8_t law, double a, double b, double y,
                         double t, double& ca, double& cb);

std::string render(const std::string& text, uint32_t n,
                   const double* const* values, const int64_t* lens) {
  std::ostringstream s;
  s << text;
  for (uint32_t k = 0; k < n; ++k) {
    if (lens[k] == 1) {
      s << values[k][0];
      continue;
    }
    s << '[';
    for (int64_t i = 0; i < lens[k]; ++i) s << (i ? "," : "") << values[k][i];
    s << ']';
  }
  return s.str();
}
extern "C" int32_t cb_message_spec(stanli_jit_frame* f, int32_t kind,
                                   uint32_t message, uint32_t n,
                                   const double* const* values,
                                   const int64_t* lens) noexcept {
  const auto* msgs =
      static_cast<const std::vector<std::string>*>(as_test(f)->module);
  const std::string text = render(msgs->at(message), n, values, lens);
  if (kind == 0) {
    static_cast<Owner*>(as_test(f)->owner)->print.append(text).append("\n");
    return 0;
  }
  if (kind == 2)
    return store(f, std::make_exception_ptr(std::runtime_error(text)));
  return store(f, std::make_exception_ptr(std::domain_error(text)));
}
extern "C" int32_t cb_call_kernel_dyn(void* ctx, const void* fn,
                                      stanli_jit_frame* f, uint32_t dyn,
                                      int64_t capacity) noexcept {
  // apply_dynamic_length (kernel_types.hpp) on the test context.
  auto* c = static_cast<TestCtx*>(ctx);
  const int extent = (int)((dyn >> 8) & 0xFF);
  const double raw = c->in[extent].data[0];
  const int64_t live = (int64_t)raw;
  if (!(raw >= 0) || raw > (double)capacity || (double)live != raw)
    return store(f, std::make_exception_ptr(std::domain_error(
                        "logical extent exceeds graph capacity")));
  const int64_t cap = c->out.len;
  for (int k = 0; k < 6; ++k)
    if (dyn & (1u << k)) c->in[k].len = c->in_adj[k].len = live;
  if (dyn & 0x80u) c->out.len = c->out_adj_vec.len = live;
  c->n_in = extent;
  c->dyn_extent_in = (int8_t)extent;
  if (dyn & (1u << 16))
    std::fill(c->out.data + c->out.len, c->out.data + cap, 0.0);
  return cb_call_kernel(ctx, fn, f);
}
extern "C" int32_t cb_check_index(stanli_jit_frame* f, double raw, int64_t size,
                                  uint32_t sub) noexcept {
  if (raw != raw)
    return store(
        f, std::make_exception_ptr(std::domain_error("StanLIR: index is NaN")));
  return store(f, std::make_exception_ptr(
                      std::out_of_range(index_message((int64_t)raw - 1, size) +
                                        " sub " + std::to_string(sub))));
}
extern "C" int32_t cb_unary_value(stanli_jit_frame*, uint32_t op, double x,
                                  double* y) noexcept {
  *y = un_ref((uint16_t)(op & 0xFFFF), x);
  return 0;
}
extern "C" double cb_unary_pullback(uint32_t op, double x, double y,
                                    double seed, double acc) noexcept {
  unary_pullback_ref((uint16_t)(op & 0xFFFF), x, y, seed, acc);
  return acc;
}
extern "C" int32_t cb_binary_value(stanli_jit_frame* f, uint32_t op, double a,
                                   double b, double* y) noexcept {
  // As the runtime's binary_value: an integer remainder by zero throws
  // Stan's modulus error.
  if (op == 13 /* bIMod */ && b == 0)
    return store(
        f, std::make_exception_ptr(std::domain_error("modulus: divisor is 0")));
  *y = bin_ref((uint16_t)op, a, b);
  return 0;
}
extern "C" int32_t cb_special_value(stanli_jit_frame*, uint32_t id, double a,
                                    double b, double c, double* y) noexcept {
  if (id == STANLI_JIT_SPECIAL_LOG_MIX) {
    const double m = b > c ? b : c;
    *y = m + std::log(a * std::exp(b - m) + (1.0 - a) * std::exp(c - m));
  } else {
    *y = 0.0;
  }
  return 0;
}
extern "C" void cb_special_pullback(uint32_t id, double a, double b, double c,
                                    double, double seed, double* adj) noexcept {
  if (id == STANLI_JIT_SPECIAL_LOG_MIX) {
    const bool swap = !(b > c);
    const double th = swap ? 1.0 - a : a;
    const double la = swap ? c : b;
    const double lb = swap ? b : c;
    const double e = std::exp(lb - la);
    const double one_m_exp = swap ? -(1.0 - e) : (1.0 - e);
    const double one_m_t_prod = (1.0 - th) * e;
    const double one_d = 1.0 / (th + one_m_t_prod);
    const double w_b = swap ? one_m_t_prod : th;
    const double w_c = swap ? th : one_m_t_prod;
    adj[2] += seed * (w_c * one_d);
    adj[1] += seed * (w_b * one_d);
    adj[0] += seed * (one_m_exp * one_d);
  }
}
extern "C" void cb_binary_pullback(uint32_t op, uint32_t law, double a,
                                   double b, double y, double seed,
                                   double* adj) noexcept {
  binary_pullback_ref((uint16_t)op, (uint8_t)law, a, b, y, seed, adj[0],
                      adj[1]);
}
extern "C" double cb_dot_value(const double* a, const double* b, int64_t n,
                               uint32_t) noexcept {
  double s = 0;
  for (int64_t k = 0; k < n; ++k) s += a[k] * b[k];
  return s;
}
extern "C" void cb_dot_pullback(double* adj, const double* x, int64_t n,
                                double seed) noexcept {
  for (int64_t k = 0; k < n; ++k) adj[k] += 0.0 + seed * x[k];
}
extern "C" void cb_bulk_zero(double* dst, int64_t n) noexcept {
  for (int64_t k = 0; k < n; ++k) dst[k] = 0.0;
}
extern "C" void cb_bulk_copy(double* dst, const double* src,
                             int64_t n) noexcept {
  for (int64_t k = 0; k < n; ++k) dst[k] = src[k];
}
extern "C" void cb_bulk_fill(double* dst, double val, int64_t n) noexcept {
  for (int64_t k = 0; k < n; ++k) dst[k] = val;
}
extern "C" void cb_bulk_add_adj(double* dst, const double* src,
                                int64_t n) noexcept {
  for (int64_t k = 0; k < n; ++k) dst[k] += src[k];
}
int64_t cb_bulk_index(double raw, int64_t size) {
  if (!(raw >= 0.0 && raw < (double)size) || raw != std::trunc(raw)) return -1;
  return (int64_t)raw;
}
extern "C" int64_t cb_bulk_gather(double* dst, const double* src, int64_t size,
                                  const double* idx, int64_t n) noexcept {
  for (int64_t k = 0; k < n; ++k) {
    const int64_t i = cb_bulk_index(idx[k], size);
    if (i < 0) return k;
    dst[k] = src[i];
  }
  return n;
}
extern "C" int64_t cb_bulk_scatter_add(double* dst, const double* src,
                                       int64_t size, const double* idx,
                                       int64_t n) noexcept {
  for (int64_t k = 0; k < n; ++k) {
    const int64_t i = cb_bulk_index(idx[k], size);
    if (i < 0) return k;
    dst[i] += src[k];
  }
  return n;
}
extern "C" void cb_block_log(const double* in, double* out,
                             int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i) out[i] = std::log(in[i]);
}
extern "C" void cb_block_exp(const double* in, double* out,
                             int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i) out[i] = std::exp(in[i]);
}
extern "C" void cb_block_log1p(const double* in, double* out,
                               int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i) out[i] = std::log1p(in[i]);
}
extern "C" void cb_block_pow(const double* a, const double* b, double* out,
                             int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i) out[i] = std::pow(a[i], b[i]);
}
extern "C" void cb_block_log1m(const double* in, double* out,
                               int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i) out[i] = std::log1p(-in[i]);
}
extern "C" void cb_block_lgamma(const double* in, double* out,
                                int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i) out[i] = std::lgamma(in[i]);
}
extern "C" void cb_block_digamma(const double* in, double* out,
                                 int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i) out[i] = std::log(in[i]) - 0.5 / in[i];
}
extern "C" void cb_block_erfc(const double* in, double* out,
                              int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i) out[i] = std::erfc(in[i]);
}
extern "C" void cb_block_log1p_exp(const double* in, double* out,
                                   int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i) {
    const double x = in[i];
    out[i] = x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
  }
}
extern "C" void cb_block_inv_logit(const double* in, double* out,
                                   int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i) {
    const double x = in[i];
    if (x >= 0.0) {
      out[i] = 1.0 / (1.0 + std::exp(-x));
    } else {
      const double ex = std::exp(x);
      out[i] = ex / (1.0 + ex);
    }
  }
}

extern "C" void cb_block_lbeta(const double* a, const double* b, double* out,
                               int32_t nb) noexcept {
  for (int32_t i = 0; i < nb; ++i)
    out[i] = std::lgamma(a[i]) + std::lgamma(b[i]) - std::lgamma(a[i] + b[i]);
}

template <typename F>
const void* fp(F* f) {
  return reinterpret_cast<const void*>(f);
}

const void* const* test_fns() {
  static const void* const table[] = {
      fp(&cb_call_kernel), fp(&cb_tape_grow), fp(&cb_reject), fp(&cb_div_zero),
      fp(&cb_index_err), fp(&cb_exp), fp(&cb_log), fp(&cb_log1p), fp(&cb_expm1),
      fp(&cb_sin), fp(&cb_cos), fp(&cb_tan), fp(&cb_pow), fp(&cb_lgamma),
      fp(&cb_erf), fp(&cb_erfc), fp(&cb_floor), fp(&cb_ceil), fp(&cb_trunc),
      fp(&cb_round), fp(&cb_tanh), fp(&cb_sinh), fp(&cb_cosh), fp(&cb_atan),
      fp(&cb_asin), fp(&cb_acos),
      // SPECIAL_VALUE / SPECIAL_PULLBACK used by log_mix tests.
      fp(&cb_special_value), fp(&cb_special_pullback), fp(&cb_message_spec),
      fp(&cb_call_kernel_dyn), fp(&cb_check_index), fp(&cb_unary_value),
      fp(&cb_unary_pullback), fp(&cb_binary_value), fp(&cb_binary_pullback),
      fp(&cb_dot_value), fp(&cb_dot_pullback), fp(&cb_bulk_zero),
      fp(&cb_bulk_copy), fp(&cb_bulk_fill), fp(&cb_bulk_add_adj),
      fp(&cb_bulk_gather), fp(&cb_bulk_scatter_add), fp(&cb_block_log),
      fp(&cb_block_exp), fp(&cb_block_log1p), fp(&cb_block_pow),
      fp(&cb_block_log1m), fp(&cb_block_lgamma), fp(&cb_block_digamma),
      fp(&cb_block_erfc), fp(&cb_block_log1p_exp), fp(&cb_block_inv_logit),
      fp(&cb_block_lbeta)};
  static_assert(sizeof(table) / sizeof(table[0]) == STANLI_JIT_FN_COUNT,
                "test_fns table must cover every STANLI_JIT_FN_* entry");
  return table;
}

// ---- StanLIR enums (stanlir.hpp) -------------------------------------------

enum Kind : uint16_t {
  kConst,
  kArg,
  kUnary,
  kBinary,
  kTernary,
  kCmp,
  kSelect,
  kCast,
  kExtract,
  kInsert,
  kGather,
  kScatterAdd,
  kBroadcast,
  kReshape,
  kConcat,
  kReduce,
  kCallKernel,
  kFor,
  kWhile,
  kIf,
  kYield,
  kTargetAdd,
  kReject,
  kFatalError,
  kPrint,
  kRng,
  kTapePushF64,
  kTapePopF64,
  kTapePushBit,
  kTapePopBit,
  kTapePushTrip,
  kTapePopTrip,
  kTapeReadF64,
  kTapeReadBit,
  kTapeReadTrip,
  kAdjAccum,
  kAdjZero,
  kAdjRead,
  kCopy
};
enum Un : uint16_t {
  uNeg,
  uExp,
  uLog,
  uLog1p,
  uExpm1,
  uSin,
  uCos,
  uTan,
  uSqrt,
  uSquare,
  uFabs,
  uTanh,
  uSinh,
  uCosh,
  uAtan,
  uAsin,
  uAcos,
  uLgamma,
  uErf,
  uErfc,
  uFloor,
  uCeil,
  uTrunc,
  uRound,
  uInv,
  uInvLogit,
  uLogit,
  uINeg,
  uNot,
  uCount
};
enum Bin : uint16_t {
  bAdd,
  bSub,
  bMul,
  bDiv,
  bPow,
  bFmax,
  bFmin,
  bAtan2,
  bHypot,
  bIAdd,
  bISub,
  bIMul,
  bIDiv,
  bIMod,
  bAnd,
  bOr,
  bTripCount,
  bLogSumExp,
  bLogDiffExp,
  bMultiplyLog,
  bLbeta
};
enum Tern : uint16_t { tFma, tLogMix };
static_assert(bIMod == 13, "cb_binary_value names IMod by number");
enum CmpOp : uint16_t { cLt, cLe, cGt, cGe, cEq, cNe };
enum Adj : uint16_t {
  aWhole,
  aAssign,
  aIndex,
  aSlice,
  aScatter,
  aGatherFrom,
  aInsertPull,
  aLp,
  aSelectRoute,
  aUnaryRule,
  aBinaryRule,
  aTernaryRule,
  aReduceRule
};
constexpr uint8_t kForReverse = 1, kLoopPushTrip = 2, kIfPushBit = 2;
constexpr uint8_t kInsertSaveOld = 1, kDescending = 1;
constexpr uint32_t kNone = UINT32_MAX;
constexpr uint8_t kF64 = 0, kI32 = 1, kI1 = 2;

// ---- Slr1Builder -----------------------------------------------------------

struct TType {
  uint8_t elem = kF64, rank = 0, layout = 0, flags = 0, size_class = 0;
  int32_t dims[4] = {1, 1, 1, 1};
  int64_t size() const {
    int64_t n = 1;
    for (int k = 0; k < rank; ++k) n *= dims[k];
    return n;
  }
};
TType scalar(uint8_t e = kF64) {
  TType t;
  t.elem = e;
  return t;
}
TType vec(int32_t n, uint8_t e = kF64) {
  TType t;
  t.elem = e;
  t.rank = 1;
  t.dims[0] = n;
  return t;
}
TType mat(int32_t r, int32_t c, uint8_t layout = 0) {
  TType t;
  t.rank = 2;
  t.layout = layout;
  t.dims[0] = r;
  t.dims[1] = c;
  return t;
}

struct TOp {
  uint16_t kind = 0, sub = 0;
  uint8_t law = 0, flags = 0;
  uint16_t n_in = 0, n_out = 0, n_regions = 0;
  uint32_t first_in = 0, first_out = 0, first_region = 0, aux = 0;
};
struct TRegion {
  std::vector<uint32_t> args, ops;
};
struct TFunc {
  uint32_t body = 0;
  uint8_t role = 0, multi_sweep = 0;
  std::vector<uint32_t> params, results;
  int64_t n_adj = 0;
  std::vector<int64_t> adj_cell_offset;
  std::vector<uint32_t> val_to_adj_cell;
};
struct TSite {
  uint16_t opcode = 0;
  uint8_t variant = 0, unit_seed = 0, n_in = 0, stateful = 0, may_throw = 1;
  uint8_t in_mask = 0x3F, out_mask = 0x3, adjoint_mask = 0x3F;
  uint8_t dyn_lengths = 0;
  int8_t dyn_extent_in = -1;
  int64_t dyn_capacity = 0;
  int64_t scratch_len = 0;
  std::vector<int32_t> idata;
  KernelFn forward = nullptr, backward = nullptr;
};

class Writer {
 public:
  void u8(uint8_t x) { out.push_back(x); }
  void u16(uint16_t x) { le(x, 2); }
  void u32(uint32_t x) { le(x, 4); }
  void i32(int32_t x) { le((uint32_t)x, 4); }
  void i64(int64_t x) { le((uint64_t)x, 8); }
  void f64(double x) {
    uint64_t b;
    std::memcpy(&b, &x, 8);
    le(b, 8);
  }
  std::vector<uint8_t> out;

 private:
  void le(uint64_t x, int n) {
    for (int k = 0; k < n; ++k) out.push_back((uint8_t)(x >> (8 * k)));
  }
};

class Slr1Builder {
 public:
  std::vector<TType> types;
  std::vector<int64_t> val_offset;
  int64_t n_vals = 0;
  std::vector<TOp> ops;
  std::vector<uint32_t> operands;
  std::vector<TRegion> regions;
  std::vector<TFunc> functions;
  std::vector<double> pool;
  std::vector<TSite> sites;
  std::vector<std::string> messages;
  uint32_t cur = kNone;
  uint32_t entries[STANLI_SLR1_ENTRY_COUNT] = {kNone, kNone, kNone, kNone};

  uint32_t value(TType t) {
    types.push_back(t);
    val_offset.push_back(n_vals);
    n_vals += t.size();
    return (uint32_t)types.size() - 1;
  }
  // A value that shares `with`'s storage (an in-place Insert).
  uint32_t shared(uint32_t with) {
    types.push_back(types[with]);
    val_offset.push_back(val_offset[with]);
    return (uint32_t)types.size() - 1;
  }
  uint32_t begin_function(uint8_t role = 0) {
    functions.emplace_back();
    functions.back().role = role;
    functions.back().body = (uint32_t)regions.size();
    regions.emplace_back();
    cur = functions.back().body;
    return (uint32_t)functions.size() - 1;
  }
  uint32_t emit(uint16_t kind, uint16_t sub, const std::vector<uint32_t>& ins,
                const std::vector<uint32_t>& outs, uint32_t aux = 0,
                uint8_t law = 0, uint16_t n_regions = 0,
                uint32_t first_region = 0) {
    TOp o;
    o.kind = kind;
    o.sub = sub;
    o.law = law;
    o.n_in = (uint16_t)ins.size();
    o.n_out = (uint16_t)outs.size();
    o.n_regions = n_regions;
    o.first_in = (uint32_t)operands.size();
    operands.insert(operands.end(), ins.begin(), ins.end());
    o.first_out = (uint32_t)operands.size();
    operands.insert(operands.end(), outs.begin(), outs.end());
    o.first_region = first_region;
    o.aux = aux;
    ops.push_back(o);
    regions[cur].ops.push_back((uint32_t)ops.size() - 1);
    return (uint32_t)ops.size() - 1;
  }
  uint32_t emit1(uint16_t kind, uint16_t sub, const std::vector<uint32_t>& ins,
                 TType out, uint32_t aux = 0, uint8_t law = 0) {
    const uint32_t y = value(out);
    emit(kind, sub, ins, {y}, aux, law);
    return y;
  }
  TType ty(uint32_t v) const { return types[v]; }

  uint32_t konst(double x) {
    pool.push_back(x);
    return emit1(kConst, 0, {}, scalar(), (uint32_t)pool.size() - 1);
  }
  uint32_t ki(int32_t x) {
    pool.push_back(x);
    return emit1(kConst, 0, {}, scalar(kI32), (uint32_t)pool.size() - 1);
  }
  uint32_t kvec(const std::vector<double>& x, uint8_t e = kF64) {
    const uint32_t at = (uint32_t)pool.size();
    pool.insert(pool.end(), x.begin(), x.end());
    return emit1(kConst, 0, {}, vec((int32_t)x.size(), e), at);
  }
  uint32_t arg(TType t, uint32_t offset) {
    return emit1(kArg, 0, {}, t, offset);
  }
  uint32_t unary(uint16_t op, uint32_t x, uint8_t e = kF64) {
    TType t = ty(x);
    t.elem = e;
    return emit1(kUnary, op, {x}, t);
  }
  uint32_t binary(uint16_t op, uint32_t a, uint32_t b, uint8_t law = 0) {
    TType t = ty(a).size() >= ty(b).size() ? ty(a) : ty(b);
    return emit1(kBinary, op, {a, b}, t, 0, law);
  }
  uint32_t cmp(uint16_t op, uint32_t a, uint32_t b) {
    TType t = ty(a).size() >= ty(b).size() ? ty(a) : ty(b);
    t.elem = kI1;
    return emit1(kCmp, op, {a, b}, t);
  }
  uint32_t select(uint32_t c, uint32_t a, uint32_t b) {
    TType t = ty(a).size() >= ty(b).size() ? ty(a) : ty(b);
    return emit1(kSelect, 0, {c, a, b}, t);
  }
  uint32_t extract(uint32_t x, const std::vector<uint32_t>& idx) {
    std::vector<uint32_t> ins{x};
    ins.insert(ins.end(), idx.begin(), idx.end());
    TType t = scalar(ty(x).elem);
    return emit1(kExtract, 0, ins, t);
  }
  void target_add(uint32_t x) { emit(kTargetAdd, 0, {x}, {}); }
  uint32_t message(const std::string& s) {
    messages.push_back(s);
    return (uint32_t)messages.size() - 1;
  }
  void adj(uint16_t mode, const std::vector<uint32_t>& ins, uint32_t aux = 0,
           uint8_t law = 0) {
    emit(kAdjAccum, mode, ins, {}, aux, law);
  }

  using ForBody = std::function<std::vector<uint32_t>(
      uint32_t i, const std::vector<uint32_t>& carried)>;
  std::vector<uint32_t> for_loop(uint32_t lo, uint32_t hi,
                                 const std::vector<uint32_t>& init,
                                 const ForBody& body, uint8_t law = 0) {
    const uint32_t r = (uint32_t)regions.size();
    regions.emplace_back();
    const uint32_t i = value(scalar(kI32));
    std::vector<uint32_t> carried;
    for (uint32_t v : init) carried.push_back(value(ty(v)));
    regions[r].args.push_back(i);
    regions[r].args.insert(regions[r].args.end(), carried.begin(),
                           carried.end());
    const uint32_t parent = cur;
    cur = r;
    const std::vector<uint32_t> ys = body(i, carried);
    emit(kYield, 0, ys, {});
    cur = parent;
    std::vector<uint32_t> outs;
    for (uint32_t v : init) outs.push_back(value(ty(v)));
    std::vector<uint32_t> ins{lo, hi};
    ins.insert(ins.end(), init.begin(), init.end());
    emit(kFor, 0, ins, outs, 0, law, 1, r);
    return outs;
  }
  void for_reverse(uint32_t trip, const std::function<void()>& body) {
    const uint32_t r = (uint32_t)regions.size();
    regions.emplace_back();
    const uint32_t parent = cur;
    cur = r;
    body();
    emit(kYield, 0, {}, {});
    cur = parent;
    emit(kFor, 0, {trip}, {}, 0, kForReverse, 1, r);
  }
  using WhileBefore = std::function<std::pair<uint32_t, std::vector<uint32_t>>(
      const std::vector<uint32_t>&)>;
  using WhileAfter =
      std::function<std::vector<uint32_t>(const std::vector<uint32_t>&)>;
  std::vector<uint32_t> while_loop(const std::vector<uint32_t>& init,
                                   const WhileBefore& before,
                                   const WhileAfter& after, uint8_t law = 0) {
    const uint32_t r = (uint32_t)regions.size();
    regions.emplace_back();
    regions.emplace_back();
    std::vector<uint32_t> bargs;
    for (uint32_t v : init) bargs.push_back(value(ty(v)));
    regions[r].args = bargs;
    const uint32_t parent = cur;
    cur = r;
    auto [c, fwd] = before(bargs);
    std::vector<uint32_t> y{c};
    y.insert(y.end(), fwd.begin(), fwd.end());
    emit(kYield, 0, y, {});
    std::vector<uint32_t> aargs, outs;
    for (uint32_t v : fwd) {
      aargs.push_back(value(ty(v)));
      outs.push_back(value(ty(v)));
    }
    regions[r + 1].args = aargs;
    cur = r + 1;
    emit(kYield, 0, after(aargs), {});
    cur = parent;
    emit(kWhile, 0, init, outs, 0, law, 2, r);
    return outs;
  }
  using Branch = std::function<std::vector<uint32_t>()>;
  std::vector<uint32_t> if_else(uint32_t c, const Branch& then_b,
                                const Branch& else_b, uint8_t law = 0) {
    const uint32_t r = (uint32_t)regions.size();
    regions.emplace_back();
    regions.emplace_back();
    const uint32_t parent = cur;
    cur = r;
    const std::vector<uint32_t> yt = then_b();
    emit(kYield, 0, yt, {});
    cur = r + 1;
    const std::vector<uint32_t> ye = else_b();
    emit(kYield, 0, ye, {});
    cur = parent;
    std::vector<uint32_t> outs;
    for (uint32_t v : yt) outs.push_back(value(ty(v)));
    emit(kIf, 0, {c}, outs, 0, law, 2, r);
    return outs;
  }
  uint32_t add_site(TSite s) {
    sites.push_back(std::move(s));
    return (uint32_t)sites.size() - 1;
  }
  // Adjoint cells: one per value in `vs`, packed from offset 0, in function
  // `fn` (and copied to `also`).
  void cells(uint32_t fn, const std::vector<uint32_t>& vs,
             uint32_t also = kNone) {
    TFunc& f = functions[fn];
    f.val_to_adj_cell.assign(types.size() + 4096, kNone);
    f.adj_cell_offset.clear();
    int64_t at = 0;
    for (uint32_t v : vs) {
      f.val_to_adj_cell[v] = (uint32_t)f.adj_cell_offset.size();
      f.adj_cell_offset.push_back(at);
      at += types[v].size();
    }
    f.n_adj = at;
    if (also != kNone) {
      functions[also].val_to_adj_cell = f.val_to_adj_cell;
      functions[also].adj_cell_offset = f.adj_cell_offset;
      functions[also].n_adj = f.n_adj;
    }
  }
  int64_t max_n_adj() const {
    int64_t n = 0;
    for (const TFunc& f : functions) n = std::max(n, f.n_adj);
    return n;
  }

  // serialize_slr1, field for field.
  std::vector<uint8_t> serialize(
      const stanli_jit_frame_offsets& off = make_offsets()) const {
    Writer w;
    w.u32(STANLI_SLR1_MAGIC);
    w.u32(STANLI_SLR1_VERSION);
    w.u32(STANLI_JIT_ABI_VERSION);
    w.u32(STANLI_SLR1_ENTRY_COUNT);
    for (uint32_t e : entries) w.u32(e);
    uint32_t words[sizeof(off) / 4];
    std::memcpy(words, &off, sizeof off);
    w.u32((uint32_t)(sizeof(off) / 4));
    for (uint32_t x : words) w.u32(x);
    w.u32((uint32_t)types.size());
    for (size_t v = 0; v < types.size(); ++v) {
      const TType& t = types[v];
      w.u8(t.elem);
      w.u8(t.rank);
      w.u8(t.layout);
      w.u8(t.flags);
      w.u8(t.size_class);
      for (int32_t d : t.dims) w.i32(d);
      w.i64(val_offset[v]);
    }
    w.i64(n_vals);
    w.u32((uint32_t)ops.size());
    for (const TOp& o : ops) {
      w.u16(o.kind);
      w.u16(o.sub);
      w.u8(o.law);
      w.u8(o.flags);
      w.u16(o.n_in);
      w.u16(o.n_out);
      w.u16(o.n_regions);
      w.u32(o.first_in);
      w.u32(o.first_out);
      w.u32(o.first_region);
      w.u32(o.aux);
    }
    w.u32((uint32_t)operands.size());
    for (uint32_t v : operands) w.u32(v);
    w.u32((uint32_t)regions.size());
    for (const TRegion& r : regions) {
      w.u32((uint32_t)r.args.size());
      for (uint32_t a : r.args) w.u32(a);
      w.u32((uint32_t)r.ops.size());
      for (uint32_t oi : r.ops) w.u32(oi);
    }
    w.u32((uint32_t)functions.size());
    for (const TFunc& f : functions) {
      w.u32(f.body);
      w.u8(f.role);
      w.u8(f.multi_sweep);
      w.u32((uint32_t)f.params.size());
      for (uint32_t p : f.params) w.u32(p);
      for (size_t k = 0; k < f.params.size(); ++k) w.u8(1);  // active
      w.u32((uint32_t)f.results.size());
      for (uint32_t r : f.results) w.u32(r);
      w.i64(f.n_adj);
      w.u32((uint32_t)f.adj_cell_offset.size());
      for (int64_t o : f.adj_cell_offset) w.i64(o);
      w.u32((uint32_t)f.val_to_adj_cell.size());
      for (uint32_t c : f.val_to_adj_cell) w.u32(c);
    }
    w.u32((uint32_t)pool.size());
    for (double x : pool) w.f64(x);
    w.u32((uint32_t)sites.size());
    for (const TSite& s : sites) {
      w.u16(s.opcode);
      w.u8(s.variant);
      w.u8(s.unit_seed);
      w.u8(s.n_in);
      w.u8(s.backward ? 1 : 0);
      w.u8(s.stateful);
      w.u8(s.may_throw);
      w.u8(s.in_mask);
      w.u8(s.out_mask);
      w.u8(s.adjoint_mask);
      w.u8(s.dyn_lengths);
      w.u8((uint8_t)s.dyn_extent_in);
      w.i64(s.dyn_capacity);
      w.i64(s.scratch_len);
      w.u32((uint32_t)s.idata.size());
      for (int32_t x : s.idata) w.i32(x);
    }
    w.u32((uint32_t)messages.size());
    for (const std::string& s : messages) {
      w.u32((uint32_t)s.size());
      w.out.insert(w.out.end(), s.begin(), s.end());
    }
    for (size_t k = 0; k < messages.size(); ++k) {
      w.u8(0);   // MessageError
      w.u32(0);  // no template chunks
      w.u32(0);  // no shapes
      w.u8(0);   // no tuples
    }
    w.u8(0);   // no Jacobian entry
    w.u32(0);  // no zero ranges
    for (size_t k = 0; k < functions.size(); ++k) w.u32(0);  // no comp cells
    return std::move(w.out);
  }
};

// ---- Compiled code and a frame to run it on ---------------------------------

struct Jit {
  stanli_jit_code code{};
  stanli_jit_exec* exec = nullptr;
  int32_t rc = -100;
  std::string err;
  Jit() = default;
  Jit(const Jit&) = delete;
  Jit& operator=(const Jit&) = delete;
  ~Jit() {
    stanli_jit_exec_free(exec);
    stanli_jit_code_free(&code);
  }
};

int32_t compile(Jit& j, const std::vector<uint8_t>& slr, uint32_t flags = 0,
                uint32_t opt_level = 1) {
  stanli_jit_options opt = {STANLI_JIT_ABI_VERSION, flags, opt_level, 0};
  char err[512] = {0};
  j.rc = stanli_jit_compile(slr.data(), slr.size(), &opt, &j.code, err,
                            sizeof err);
  j.err = err;
  if (j.rc == STANLI_JIT_OK) {
    const int32_t st =
        stanli_jit_exec_install(&j.code, &j.exec, err, sizeof err);
    if (st != STANLI_JIT_OK) {
      std::fprintf(stderr, "install failed (%d): %s\n", st, err);
      j.rc = st;
    }
  } else if (!(flags & STANLI_JIT_FLAG_TEST_PANIC)) {
    std::fprintf(stderr, "(compile status %d: %s)\n", j.rc, err);
  }
  return j.rc;
}

struct Machine {
  TestFrame f{};
  Owner own;
  std::vector<double> vals, adj, data;
  std::vector<TestCtx> ctxs;
  std::vector<uint32_t> ctx_site;  // the site of each context
  std::vector<const void*> site_fns;
  const Slr1Builder* b;

  // A site's udata, in its context and in those of its calls.
  void set_udata(uint32_t site, const void* p) {
    for (size_t k = 0; k < ctxs.size(); ++k)
      if (ctx_site[k] == site) ctxs[k].udata = p;
  }

  explicit Machine(const Slr1Builder& bld) : b(&bld) {
    vals.assign((size_t)bld.n_vals + 1, 0.0);
    adj.assign((size_t)bld.max_n_adj() + 1, 0.0);
    // One context per site, then one per kernel-call op (the runtime's
    // layout, kernel_call_ops).
    std::vector<uint32_t> site_of;
    for (uint32_t k = 0; k < bld.sites.size(); ++k) site_of.push_back(k);
    for (const TOp& o : bld.ops)
      if (o.kind == kCallKernel || o.kind == kRng) site_of.push_back(o.aux);
    ctxs.resize(site_of.size());
    for (const TSite& s : bld.sites) {
      site_fns.push_back(fp(s.forward));
      site_fns.push_back(fp(s.backward));
    }
    for (size_t k = 0; k < ctxs.size(); ++k) {
      // The runtime installs the site constants that SLR1 does not carry.
      std::memset(&ctxs[k], 0, sizeof(TestCtx));
      ctx_site.push_back(site_of[k]);
      if (site_of[k] >= bld.sites.size()) continue;
      const TSite& s = bld.sites[site_of[k]];
      ctxs[k].idata = s.idata.empty() ? nullptr : s.idata.data();
      ctxs[k].n_idata = (int64_t)s.idata.size();
      ctxs[k].udata = &bld;
      ctxs[k].dyn_extent_in = -1;
    }
    f.vals = vals.data();
    f.n_vals = (int64_t)bld.n_vals;
    f.adj = adj.data();
    f.n_adj = bld.max_n_adj();
    f.pool = bld.pool.data();
    f.ctxs = ctxs.data();
    f.n_ctxs = (int64_t)ctxs.size();
    f.fns = test_fns();
    f.site_fns = site_fns.data();
    f.eval_state = this;
    f.lp_adj = 1.0;
    f.owner = &own;
    f.module = &bld.messages;
  }
  Machine(const Machine&) = delete;
  Machine& operator=(const Machine&) = delete;
  ~Machine() {
    delete[] f.f64;
    delete[] f.bits;
    delete[] f.trips;
  }
  void set_data(std::vector<double> d) {
    data = std::move(d);
    f.data = data.data();
  }
  void reset() {
    f.f64_top = f.f64_cursor = f.bit_top = f.bit_cursor = f.trip_top =
        f.trip_cursor = 0;
    f.lp = 0.0;
    own.exc = nullptr;
  }
  void rewind() {
    f.f64_cursor = f.f64_top;
    f.bit_cursor = f.bit_top;
    f.trip_cursor = f.trip_top;
  }
  double& v(uint32_t value, int64_t k = 0) {
    return vals[(size_t)(b->val_offset[value] + k)];
  }
  double& cell(uint32_t fn, uint32_t value, int64_t k = 0) {
    const TFunc& fu = b->functions[fn];
    return adj[(size_t)(fu.adj_cell_offset[fu.val_to_adj_cell[value]] + k)];
  }
  stanli_jit_frame* frame() { return reinterpret_cast<stanli_jit_frame*>(&f); }
};

int32_t run(const Jit& j, Machine& m, uint32_t entry = STANLI_JIT_ENTRY_FWD) {
  return stanli_jit_exec_run(j.exec, entry, m.frame());
}

// The exception message of a run that returned 1, or "" otherwise.
std::string error_of(int32_t st, Machine& m, const char* type = nullptr) {
  if (st != 1 || !m.own.exc) return "";
  try {
    std::rethrow_exception(m.own.exc);
  } catch (const std::domain_error& e) {
    if (type && std::strcmp(type, "domain") != 0) return "WRONG TYPE";
    return e.what();
  } catch (const std::out_of_range& e) {
    if (type && std::strcmp(type, "range") != 0) return "WRONG TYPE";
    return e.what();
  } catch (const std::exception& e) {
    if (type) return "WRONG TYPE";
    return e.what();
  }
  return "";
}

// A one-function module whose body `build` writes; FWD runs it.
struct Single {
  Slr1Builder b;
  uint32_t fn;
  explicit Single(const std::function<void(Slr1Builder&)>& build) {
    fn = b.begin_function();
    build(b);
    b.entries[STANLI_JIT_ENTRY_FWD] = fn;
  }
};

// ---- Tests -----------------------------------------------------------------

void test_abi() {
  {
    const std::string ver = stanli_jit_version();
    const std::string want = "SLR1 " + std::to_string(STANLI_SLR1_VERSION) +
                             ", ABI " + std::to_string(STANLI_JIT_ABI_VERSION);
    CHECK(ver.find(want) != std::string::npos);
  }
  CHECK_EQ_I(stanli_jit_available(), 1);
  Single s([](Slr1Builder& b) { b.target_add(b.konst(2.5)); });
  std::vector<uint8_t> slr = s.b.serialize();
  Jit ok;
  CHECK_EQ_I(compile(ok, slr), 0);
  CHECK_EQ_I(ok.code.n_entries, STANLI_JIT_ENTRY_COUNT);
  CHECK_EQ_I(ok.code.entry_offset[STANLI_JIT_ENTRY_FWD], 0);
  CHECK(ok.code.entry_offset[STANLI_JIT_ENTRY_BWD] == STANLI_JIT_NO_ENTRY);
  CHECK(ok.code.unwind == nullptr && ok.code.unwind_len == 0);
  CHECK(ok.code.code_len > 0);
  Machine m(s.b);
  CHECK_EQ_I(run(ok, m), 0);
  CHECK_BITS(m.f.lp, 2.5);
  CHECK_EQ_I(run(ok, m, STANLI_JIT_ENTRY_BWD), STANLI_JIT_EXEC_ERR_NO_ENTRY);
  CHECK_EQ_I(run(ok, m, 7), STANLI_JIT_EXEC_ERR_NO_ENTRY);
  CHECK_EQ_I(stanli_jit_exec_run(nullptr, 0, m.frame()),
             STANLI_JIT_EXEC_ERR_INVALID);
  stanli_jit_exec* e = nullptr;
  CHECK_EQ_I(stanli_jit_exec_install(nullptr, &e, nullptr, 0),
             STANLI_JIT_EXEC_ERR_INVALID);

  auto status = [](std::vector<uint8_t> bytes,
                   uint32_t abi = STANLI_JIT_ABI_VERSION) {
    stanli_jit_options opt = {abi, 0, 1, 0};
    stanli_jit_code c{};
    char err[256] = {0};
    const int32_t rc = stanli_jit_compile(bytes.data(), bytes.size(), &opt, &c,
                                          err, sizeof err);
    if (rc != 0) CHECK(std::strlen(err) > 0);
    CHECK(rc != 0 || c.code != nullptr);
    stanli_jit_code_free(&c);
    CHECK(c.code == nullptr);
    return rc;
  };
  std::vector<uint8_t> bad = slr;
  bad[0] ^= 1;
  CHECK_EQ_I(status(bad), STANLI_JIT_ERR_BAD_ABI);  // magic
  bad = slr;
  bad[4] = 1;
  CHECK_EQ_I(status(bad), STANLI_JIT_ERR_BAD_ABI);  // SLR1 version 1
  bad = slr;
  bad[8] = STANLI_JIT_ABI_VERSION + 1;
  CHECK_EQ_I(status(bad), STANLI_JIT_ERR_BAD_ABI);  // ABI version
  CHECK_EQ_I(status(slr, 1), STANLI_JIT_ERR_BAD_ABI);
  bad = slr;
  bad[12] = 3;
  CHECK_EQ_I(status(bad), STANLI_JIT_ERR_BAD_ABI);  // entry count
  bad = slr;
  bad[32] = 47;
  CHECK_EQ_I(status(bad), STANLI_JIT_ERR_BAD_ABI);  // offset words
  {
    stanli_jit_frame_offsets off = make_offsets();
    off.desc_size = 24;
    CHECK_EQ_I(status(s.b.serialize(off)), STANLI_JIT_ERR_BAD_ABI);
    off = make_offsets();
    off.lp = off.frame_size;  // outside the frame
    CHECK_EQ_I(status(s.b.serialize(off)), STANLI_JIT_ERR_BAD_ABI);
  }
  for (size_t cut : {size_t{40}, slr.size() / 2, slr.size() - 1}) {
    CHECK_EQ_I(status(std::vector<uint8_t>(slr.begin(), slr.begin() + cut)),
               cut < 36 ? STANLI_JIT_ERR_BAD_ABI : STANLI_JIT_ERR_BAD_IR);
  }
  bad = slr;
  bad.push_back(0);
  CHECK_EQ_I(status(bad), STANLI_JIT_ERR_BAD_IR);  // trailing byte
  {
    std::vector<uint8_t> big(STANLI_JIT_MAX_IR_BYTES + 1, 0);
    std::memcpy(big.data(), slr.data(), slr.size());
    CHECK_EQ_I(status(big), STANLI_JIT_ERR_TOO_LARGE);
  }
  {
    Single t([](Slr1Builder& b) { b.target_add(b.konst(1.0)); });
    t.b.entries[0] = kNone;
    CHECK_EQ_I(status(t.b.serialize()), STANLI_JIT_ERR_BAD_IR);  // no entry
    t.b.entries[0] = 5;
    CHECK_EQ_I(status(t.b.serialize()), STANLI_JIT_ERR_BAD_IR);
  }
  {
    Single t([](Slr1Builder& b) { b.target_add(b.konst(1.0)); });
    t.b.operands[0] = 999;
    CHECK_EQ_I(status(t.b.serialize()), STANLI_JIT_ERR_BAD_IR);
  }
  {
    // A region that contains itself.
    Single t([](Slr1Builder& b) {
      b.if_else(
          b.konst(1.0), [] { return std::vector<uint32_t>{}; },
          [] { return std::vector<uint32_t>{}; });
    });
    t.b.ops.back().first_region = t.b.functions[0].body;
    t.b.ops.back().n_regions = 2;
    t.b.regions.emplace_back();
    CHECK_EQ_I(status(t.b.serialize()), STANLI_JIT_ERR_BAD_IR);
  }
  {
    // ABI 2: fmax goes to FN_BINARY_VALUE and fatal_error to
    // FN_MESSAGE_SPEC, which ABI 1 refused as unsupported.
    Single t([](Slr1Builder& b) {
      b.target_add(b.binary(bFmax, b.konst(1.0), b.konst(2.0)));
    });
    Jit jt;
    CHECK_EQ_I(compile(jt, t.b.serialize()), 0);
    Machine mt(t.b);
    CHECK_EQ_I(run(jt, mt), 0);
    CHECK_BITS(mt.f.lp, 2.0);
    Single u([](Slr1Builder& b) {
      b.emit(kFatalError, 0, {b.konst(4.5)}, {}, b.message("boom "));
      b.target_add(b.konst(1.0));
    });
    Jit ju;
    CHECK_EQ_I(compile(ju, u.b.serialize()), 0);
    Machine mu(u.b);
    const int32_t st = run(ju, mu);
    CHECK_EQ_I(st, 1);
    CHECK(error_of(st, mu) == "boom 4.5");
    CHECK_BITS(mu.f.lp, 0.0);
    // Ill-formed ops in a function that no entry reaches do not matter.
    Slr1Builder b2;
    const uint32_t f0 = b2.begin_function();
    b2.target_add(b2.konst(3.0));
    b2.begin_function();
    b2.emit(kFatalError, 0, {}, {}, 99);  // no such message
    b2.entries[STANLI_JIT_ENTRY_FWD] = f0;
    Jit j2;
    CHECK_EQ_I(compile(j2, b2.serialize()), 0);
  }
  // A frame with too few value slots is refused at run time.
  {
    Machine m2(s.b);
    m2.f.n_vals = 0;
    const int32_t st = run(ok, m2);
    CHECK_EQ_I(st, 1);
    CHECK(error_of(st, m2).find("fewer value slots") != std::string::npos);
  }
}

double bin_ref(uint16_t op, double a, double b) {
  switch (op) {
    case bFmax:
      return std::fmax(a, b);
    case bFmin:
      return std::fmin(a, b);
    case bAtan2:
      return std::atan2(a, b);
    case bHypot:
      return std::hypot(a, b);
    default:
      return NAN;
  }
}

double un_ref(uint16_t op, double x) {
  switch (op) {
    case uNeg:
      return -x;
    case uExp:
      return std::exp(x);
    case uLog:
      return std::log(x);
    case uLog1p:
      return std::log1p(x);
    case uExpm1:
      return std::expm1(x);
    case uSin:
      return std::sin(x);
    case uCos:
      return std::cos(x);
    case uTan:
      return std::tan(x);
    case uSqrt:
      return std::sqrt(x);
    case uSquare:
      return x * x;
    case uFabs:
      return std::fabs(x);
    case uTanh:
      return std::tanh(x);
    case uSinh:
      return std::sinh(x);
    case uCosh:
      return std::cosh(x);
    case uAtan:
      return std::atan(x);
    case uAsin:
      return std::asin(x);
    case uAcos:
      return std::acos(x);
    case uLgamma:
      return std::lgamma(x);
    case uErf:
      return std::erf(x);
    case uErfc:
      return std::erfc(x);
    case uFloor:
      return std::floor(x);
    case uCeil:
      return std::ceil(x);
    case uTrunc:
      return std::trunc(x);
    case uRound:
      return std::round(x);
    case uInv:
      return 1.0 / x;
    case uNot:
      return x == 0.0 ? 1.0 : 0.0;
    case 30: {  // uIAbs
      const int v = (int)x;
      return (double)(v < 0 ? (int)(0u - (uint32_t)v) : v);
    }
  }
  return NAN;
}

int wrap(int64_t x) { return (int)(uint32_t)(uint64_t)x; }
int int_ref(uint16_t op, int a, int b) {
  switch (op) {
    case bIAdd:
      return wrap((int64_t)a + b);
    case bISub:
      return wrap((int64_t)a - b);
    case bIMul:
      return wrap((int64_t)a * b);
    case bIDiv:
      return b == -1 ? wrap(-(int64_t)a) : a / b;
    case bIMod:
      return b == -1 ? 0 : a % b;
  }
  return 0;
}

void test_arithmetic(uint32_t opt_level) {
  // Each op over a vector of hard inputs (looped: 12 > the unroll limit)
  // and over one scalar (unrolled).
  const std::vector<double> xs = {0.5,  -0.0,  0.0,     1.0,      -1.5, 2.5,
                                  -2.5, 1e300, -1e-310, INFINITY, NAN,  3.0};
  const int32_t n = (int32_t)xs.size();
  std::vector<uint16_t> uops;
  for (uint16_t u = uNeg; u < uCount; ++u)
    if (u != uInvLogit && u != uLogit && u != uINeg) uops.push_back(u);
  std::vector<uint32_t> uout, sout;
  Single s([&](Slr1Builder& b) {
    const uint32_t x = b.arg(vec(n), 0);
    const uint32_t x0 = b.arg(scalar(), 2);
    for (uint16_t u : uops) {
      uout.push_back(b.unary(u, x));
      sout.push_back(b.unary(u, x0));
    }
  });
  Jit j;
  CHECK_EQ_I(compile(j, s.b.serialize(), 0, opt_level), 0);
  if (j.rc != 0) return;
  Machine m(s.b);
  m.set_data(xs);
  CHECK_EQ_I(run(j, m), 0);
  int bad = 0;
  for (size_t k = 0; k < uops.size(); ++k) {
    for (int32_t i = 0; i < n; ++i) {
      if (!same_bits(m.v(uout[k], i), un_ref(uops[k], xs[(size_t)i]))) {
        ++bad;
        std::fprintf(stderr, "unary %u (%g): %.17g vs %.17g\n", uops[k],
                     xs[(size_t)i], m.v(uout[k], i),
                     un_ref(uops[k], xs[(size_t)i]));
      }
    }
    if (!same_bits(m.v(sout[k]), un_ref(uops[k], xs[2]))) ++bad;
  }
  CHECK_EQ_I(bad, 0);

  // Binary float ops, both operands vectors, then a scalar broadcast.
  const std::vector<double> as = {1.5, -0.0, 0.0, 2.0,  -3.0, 1e308,
                                  NAN, 7.0,  0.5, -1.0, 4.0,  2.0};
  const std::vector<double> bs = {2.0, 0.0, -0.0, 0.5, 3.0,  10.0,
                                  1.0, NAN, 3.0,  0.0, -2.0, 1024.0};
  const std::vector<uint16_t> bops = {bAdd, bSub, bMul, bDiv, bPow};
  std::vector<uint32_t> bout, bsc;
  Single s2([&](Slr1Builder& b) {
    const uint32_t a = b.arg(vec(n), 0);
    const uint32_t c = b.arg(vec(n), (uint32_t)n);
    const uint32_t k = b.konst(1.25);
    for (uint16_t o : bops) {
      bout.push_back(b.binary(o, a, c));
      bsc.push_back(b.binary(o, k, c));
    }
  });
  Jit j2;
  CHECK_EQ_I(compile(j2, s2.b.serialize(), 0, opt_level), 0);
  if (j2.rc != 0) return;
  Machine m2(s2.b);
  std::vector<double> d = as;
  d.insert(d.end(), bs.begin(), bs.end());
  m2.set_data(d);
  CHECK_EQ_I(run(j2, m2), 0);
  auto bref = [](uint16_t o, double a, double b) {
    switch (o) {
      case bAdd:
        return a + b;
      case bSub:
        return a - b;
      case bMul:
        return a * b;
      case bDiv:
        return a / b;
      default:
        return std::pow(a, b);
    }
  };
  bad = 0;
  for (size_t k = 0; k < bops.size(); ++k)
    for (int32_t i = 0; i < n; ++i) {
      bad += !same_bits(m2.v(bout[k], i),
                        bref(bops[k], as[(size_t)i], bs[(size_t)i]));
      bad += !same_bits(m2.v(bsc[k], i), bref(bops[k], 1.25, bs[(size_t)i]));
    }
  CHECK_EQ_I(bad, 0);

  // Integer ops wrap in two's complement; INeg too; logical ops; TripCount.
  const std::vector<double> ia = {7, -7, INT_MAX, INT_MIN, 0, 5, INT_MIN, 3};
  const std::vector<double> ib = {2, 2, 1, -1, 3, -1, 1, -4};
  const int32_t ni = (int32_t)ia.size();
  std::vector<uint32_t> iout;
  const std::vector<uint16_t> iops = {bIAdd, bISub, bIMul, bIDiv, bIMod};
  constexpr uint16_t uIAbs = 30;
  uint32_t neg = 0, iabs = 0, land = 0, lor = 0, trip = 0;
  Single s3([&](Slr1Builder& b) {
    const uint32_t a = b.arg(vec(ni, kI32), 0);
    const uint32_t c = b.arg(vec(ni, kI32), (uint32_t)ni);
    for (uint16_t o : iops) iout.push_back(b.binary(o, a, c));
    neg = b.unary(uINeg, a, kI32);
    iabs = b.unary(uIAbs, a, kI32);
    land = b.binary(bAnd, a, c);
    lor = b.binary(bOr, a, b.konst(0.0));
    trip = b.binary(bTripCount, a, c);
  });
  Jit j3;
  CHECK_EQ_I(compile(j3, s3.b.serialize(), 0, opt_level), 0);
  if (j3.rc != 0) return;
  Machine m3(s3.b);
  d = ia;
  d.insert(d.end(), ib.begin(), ib.end());
  m3.set_data(d);
  CHECK_EQ_I(run(j3, m3), 0);
  bad = 0;
  for (int32_t i = 0; i < ni; ++i) {
    const int a = (int)ia[(size_t)i], c = (int)ib[(size_t)i];
    for (size_t k = 0; k < iops.size(); ++k)
      bad += !same_bits(m3.v(iout[k], i), (double)int_ref(iops[k], a, c));
    bad += !same_bits(m3.v(neg, i), (double)wrap(-(int64_t)a));
    bad += !same_bits(m3.v(iabs, i), (double)(a < 0 ? wrap(-(int64_t)a) : a));
    bad += !same_bits(m3.v(land, i), (a != 0 && c != 0) ? 1.0 : 0.0);
    bad += !same_bits(m3.v(lor, i), a != 0 ? 1.0 : 0.0);
    bad += !same_bits(m3.v(trip, i),
                      (double)std::max<int64_t>(0, (int64_t)c - a + 1));
  }
  CHECK_EQ_I(bad, 0);
  CHECK_BITS(m3.v(iout[3], 3), (double)INT_MIN);  // INT_MIN / -1 wraps
  CHECK_BITS(m3.v(iabs, 3), (double)INT_MIN);     // abs(INT_MIN) wraps
  CHECK_BITS(m3.v(iout[4], 3), 0.0);              // INT_MIN % -1 is 0
  CHECK_BITS(m3.v(iout[3], 1), -3.0);             // -7 / 2 truncates
  CHECK_BITS(m3.v(iout[4], 1), -1.0);             // -7 % 2

  // Comparisons (NaN is unordered), casts.
  const std::vector<double> ca = {1, 2, 3, NAN, -0.0, 2.9, -2.9, 1e9};
  const std::vector<double> cb = {2, 2, 1, 1, 0.0, 1, 1, NAN};
  const int32_t nc = (int32_t)ca.size();
  std::vector<uint32_t> cout;
  uint32_t to_i32 = 0, to_i1 = 0, to_f = 0;
  Single s4([&](Slr1Builder& b) {
    const uint32_t a = b.arg(vec(nc), 0);
    const uint32_t c = b.arg(vec(nc), (uint32_t)nc);
    for (uint16_t o = cLt; o <= cNe; ++o) cout.push_back(b.cmp(o, a, c));
    const uint32_t fin = b.arg(vec(3), 0);  // 1, 2, 3
    to_i32 = b.emit1(kCast, 1, {b.arg(vec(3), 5)}, vec(3, kI32));
    to_i1 = b.emit1(kCast, 2, {a}, vec(nc, kI1));
    to_f = b.emit1(kCast, 0, {fin}, vec(3));
  });
  Jit j4;
  CHECK_EQ_I(compile(j4, s4.b.serialize(), 0, opt_level), 0);
  if (j4.rc != 0) return;
  Machine m4(s4.b);
  d = ca;
  d.insert(d.end(), cb.begin(), cb.end());
  m4.set_data(d);
  CHECK_EQ_I(run(j4, m4), 0);
  bad = 0;
  for (int32_t i = 0; i < nc; ++i) {
    const double a = ca[(size_t)i], c = cb[(size_t)i];
    const bool r[6] = {a<c, a <= c, a> c, a >= c, a == c, a != c};
    for (int o = 0; o < 6; ++o)
      bad += !same_bits(m4.v(cout[(size_t)o], i), r[o] ? 1.0 : 0.0);
    bad += !same_bits(m4.v(to_i1, i), a != 0.0 ? 1.0 : 0.0);
  }
  CHECK_EQ_I(bad, 0);
  CHECK_BITS(m4.v(to_i32, 0), 2.0);   // trunc(2.9)
  CHECK_BITS(m4.v(to_i32, 1), -2.0);  // trunc(-2.9)
  CHECK_BITS(m4.v(to_i32, 2), 1e9);
  CHECK_BITS(m4.v(to_f, 2), 3.0);
}

void test_select_signed_zero() {
  uint32_t y = 0, yv = 0;
  Single s([&](Slr1Builder& b) {
    const uint32_t c = b.arg(vec(6), 0);
    const uint32_t a = b.arg(vec(6), 6);
    const uint32_t z = b.arg(vec(6), 12);
    yv = b.select(c, a, z);
    y = b.select(b.konst(NAN), b.konst(-0.0), b.konst(0.0));
  });
  Jit j;
  CHECK_EQ_I(compile(j, s.b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(s.b);
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  double payload;
  const uint64_t pbits = 0x7FF0000000000123ull;
  std::memcpy(&payload, &pbits, 8);
  m.set_data({1, 0, -0.0, NAN, 2, 0, -0.0, 0.0, -0.0, payload, -0.0, 1, 0.0,
              -0.0, 0.0, 5, 0.0, qnan});
  CHECK_EQ_I(run(j, m), 0);
  CHECK_BITS(m.v(y), -0.0);  // NaN != 0: takes a
  CHECK_BITS(m.v(yv, 0), -0.0);
  CHECK_BITS(m.v(yv, 1), -0.0);
  CHECK_BITS(m.v(yv, 2), 0.0);  // -0.0 == 0: takes b
  CHECK_BITS(m.v(yv, 3), payload);
  CHECK_BITS(m.v(yv, 4), -0.0);
  CHECK_BITS(m.v(yv, 5), qnan);
}

void test_for_loops() {
  // sum_{i=lo}^{hi} sqrt(i), nested: sum_i sum_{k=1}^{i} 1/k, and a loop
  // that pushes its trip count.
  uint32_t sum = 0, nest = 0, empty = 0;
  Single s([&](Slr1Builder& b) {
    const uint32_t lo = b.arg(scalar(kI32), 0), hi = b.arg(scalar(kI32), 1);
    sum = b.for_loop(
        lo, hi, {b.konst(0.0)},
        [&](uint32_t i, const std::vector<uint32_t>& c) {
          return std::vector<uint32_t>{b.binary(
              bAdd, c[0], b.unary(uSqrt, b.emit1(kCast, 0, {i}, scalar())))};
        },
        kLoopPushTrip)[0];
    nest = b.for_loop(
        b.ki(1), hi, {b.konst(0.0)},
        [&](uint32_t i, const std::vector<uint32_t>& c) {
          return b.for_loop(
              b.ki(1), i, {c[0]},
              [&](uint32_t k, const std::vector<uint32_t>& c2) {
                return std::vector<uint32_t>{
                    b.binary(bAdd, c2[0],
                             b.unary(uInv, b.emit1(kCast, 0, {k}, scalar())))};
              });
        })[0];
    // Zero trips: the carried value passes straight through.
    empty = b.for_loop(
        hi, lo, {b.konst(-0.0)}, [&](uint32_t, const std::vector<uint32_t>& c) {
          return std::vector<uint32_t>{b.binary(bAdd, c[0], b.konst(1.0))};
        })[0];
    // Reverse loops run `trip` times; trip <= 0 runs none.
    b.for_reverse(b.ki(3), [&] { b.target_add(b.konst(0.25)); });
    b.for_reverse(b.ki(-2), [&] { b.target_add(b.konst(100.0)); });
  });
  Jit j;
  CHECK_EQ_I(compile(j, s.b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(s.b);
  m.set_data({3, 1000});
  m.reset();
  CHECK_EQ_I(run(j, m), 0);
  double want = 0.0;
  for (int i = 3; i <= 1000; ++i) want = want + std::sqrt((double)i);
  CHECK_BITS(m.v(sum), want);
  double w2 = 0.0;
  for (int i = 1; i <= 1000; ++i)
    for (int k = 1; k <= i; ++k) w2 = w2 + 1.0 / k;
  CHECK_BITS(m.v(nest), w2);
  CHECK_BITS(m.v(empty), -0.0);
  CHECK_BITS(m.f.lp, ((0.0 + 0.25) + 0.25) + 0.25);
  CHECK_EQ_I(m.f.trip_top, 1);
  CHECK_EQ_I(m.f.trips[0], 998);

  // Bounds at the int32 extremes: the trip count and the induction variable
  // never overflow.
  uint32_t ext = 0;
  Single e([&](Slr1Builder& b) {
    const uint32_t lo = b.arg(scalar(kI32), 0), hi = b.arg(scalar(kI32), 1);
    ext = b.for_loop(
        lo, hi, {b.konst(0.0)},
        [&](uint32_t i, const std::vector<uint32_t>& c) {
          return std::vector<uint32_t>{
              b.binary(bAdd, c[0], b.emit1(kCast, 0, {i}, scalar()))};
        },
        kLoopPushTrip)[0];
  });
  Jit je;
  CHECK_EQ_I(compile(je, e.b.serialize()), 0);
  if (je.rc != 0) return;
  const double mx = INT32_MAX, mn = INT32_MIN;
  const struct {
    double lo, hi, sum;
    int64_t trips;
  } cases[] = {{mx - 1, mx, (mx - 1) + mx, 2},
               {mx, mx, mx, 1},
               {mn, mn + 1, mn + (mn + 1), 2},
               {mx, mn, 0.0, 0},
               {mn, mn, mn, 1}};
  for (const auto& c : cases) {
    Machine me(e.b);
    me.set_data({c.lo, c.hi});
    me.reset();
    CHECK_EQ_I(run(je, me), 0);
    CHECK_BITS(me.v(ext), 0.0 + c.sum);
    CHECK_EQ_I(me.f.trip_top, 1);
    CHECK_EQ_I(me.f.trips[0], c.trips);
  }
}

void test_while_and_if() {
  // Collatz steps from n, counting trips; an If with outputs that pushes its
  // condition bit.
  uint32_t steps = 0, last = 0, pick = 0;
  Single s([&](Slr1Builder& b) {
    const uint32_t n0 = b.arg(scalar(kI32), 0);
    const auto out = b.while_loop(
        {n0, b.ki(0)},
        [&](const std::vector<uint32_t>& c) {
          return std::make_pair(b.cmp(cNe, c[0], b.ki(1)),
                                std::vector<uint32_t>{c[0], c[1]});
        },
        [&](const std::vector<uint32_t>& f) {
          const uint32_t odd = b.binary(bIMod, f[0], b.ki(2));
          const auto nx = b.if_else(
              odd,
              [&] {
                return std::vector<uint32_t>{
                    b.binary(bIAdd, b.binary(bIMul, f[0], b.ki(3)), b.ki(1))};
              },
              [&] {
                return std::vector<uint32_t>{b.binary(bIDiv, f[0], b.ki(2))};
              },
              kIfPushBit);
          return std::vector<uint32_t>{nx[0], b.binary(bIAdd, f[1], b.ki(1))};
        },
        kLoopPushTrip);
    last = out[0];
    steps = out[1];
    pick = b.if_else(
        b.konst(0.0), [&] { return std::vector<uint32_t>{b.konst(1.0)}; },
        [&] { return std::vector<uint32_t>{b.konst(-0.0)}; })[0];
  });
  Jit j;
  CHECK_EQ_I(compile(j, s.b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(s.b);
  m.set_data({27});
  m.reset();
  CHECK_EQ_I(run(j, m), 0);
  CHECK_BITS(m.v(steps), 111.0);
  CHECK_BITS(m.v(last), 1.0);
  CHECK_BITS(m.v(pick), -0.0);
  CHECK_EQ_I(m.f.trip_top, 1);
  CHECK_EQ_I(m.f.trips[0], 111);
  CHECK_EQ_I(m.f.bit_top, 111);
  // The bits are the parities of the Collatz sequence from 27.
  int bad = 0;
  int64_t x = 27;
  for (int k = 0; k < 111; ++k) {
    const bool odd = x % 2 != 0;
    bad += (((m.f.bits[k >> 6] >> (k & 63)) & 1) != 0) != odd;
    x = odd ? 3 * x + 1 : x / 2;
  }
  CHECK_EQ_I(bad, 0);
  // A While that never runs its body.
  m.set_data({1});
  m.reset();
  CHECK_EQ_I(run(j, m), 0);
  CHECK_BITS(m.v(steps), 0.0);
  CHECK_EQ_I(m.f.trips[0], 0);
}

// Kernels. They see the context the interpreter would build.
struct KernelSeen {
  int n_in = -1;
  uint8_t variant = 0, unit_seed = 0;
  int8_t dyn = 0;
  const void* udata = nullptr;
  void* eval_state = nullptr;
  int64_t n_idata = 0;
  int idata0 = 0;
  double* scratch = nullptr;
  int64_t out2_len = -1;
  double out_adj = 0, out2_adj = 0;
  Desc in_adj0{nullptr, -1}, out_adj_vec{nullptr, -1};
};
thread_local KernelSeen g_seen;

void k_add_mul(TestCtx& c) {
  g_seen = KernelSeen{};
  g_seen.n_in = c.n_in;
  g_seen.variant = c.variant;
  g_seen.unit_seed = c.unit_seed;
  g_seen.dyn = c.dyn_extent_in;
  g_seen.udata = c.udata;
  g_seen.eval_state = c.eval_state;
  g_seen.n_idata = c.n_idata;
  g_seen.idata0 = c.idata ? c.idata[0] : -1;
  g_seen.out2_len = c.out2.len;
  g_seen.in_adj0 = c.in_adj[0];
  g_seen.scratch = c.scratch;
  // out[k] = in0[k] + in1[0] * idata[0]; out2 = sum(in0).
  double s = 0.0;
  for (int64_t k = 0; k < c.out.len; ++k) {
    c.out.data[k] = c.in[0].data[k] + c.in[1].data[0] * c.idata[0];
    s = s + c.in[0].data[k];
  }
  if (c.out2.data) c.out2.data[0] = s;
  if (c.scratch) {
    for (int k = 0; k < 3; ++k) c.scratch[k] = 10.0 + k;
  }
}
void k_add_mul_back(TestCtx& c) {
  g_seen = KernelSeen{};
  g_seen.n_in = c.n_in;
  g_seen.out_adj = c.out_adj;
  g_seen.out2_adj = c.out2_adj;
  g_seen.in_adj0 = c.in_adj[0];
  g_seen.out_adj_vec = c.out_adj_vec;
  g_seen.scratch = c.scratch;
  for (int64_t k = 0; k < c.out_adj_vec.len; ++k)
    c.in_adj[0].data[k] += c.out_adj_vec.data[k] + c.scratch[0];
}
void k_throw(TestCtx&) { throw std::runtime_error("kernel failed"); }

void test_kernels() {
  Slr1Builder b;
  const uint32_t fwd = b.begin_function();
  TSite site;
  site.variant = 7;
  site.unit_seed = 1;
  site.n_in = 2;
  site.idata = {3};
  site.scratch_len = 3;
  site.forward = k_add_mul;
  site.backward = k_add_mul_back;
  const uint32_t s0 = b.add_site(site);
  TSite thrower;
  thrower.forward = k_throw;
  const uint32_t s1 = b.add_site(thrower);
  const uint32_t x = b.arg(vec(5), 0);
  const uint32_t k = b.arg(scalar(), 5);
  b.target_add(b.konst(0.0));  // leaves f64_top at 0 before the kernel
  const uint32_t pre = b.arg(scalar(), 6);
  b.emit(kTapePushF64, 0, {pre}, {});  // one double, so the pad is 7
  const uint32_t y = b.value(vec(5));
  const uint32_t y2 = b.value(scalar());
  b.emit(kCallKernel, 1 /*ForwardSaveScratch*/, {x, k}, {y, y2}, s0);
  const uint32_t g = b.value(vec(5));
  b.emit(kCallKernel, 0, {x, k}, {g}, s0);  // Forward: scratch popped
  const uint32_t bwd = b.begin_function();
  // Backward: orig inputs, primal inputs, orig outputs, primal outputs.
  b.emit(kCallKernel, 3 /*BackwardRead*/, {x, k, x, k, y, y2, y, y2}, {}, s0,
         2);
  const uint32_t thr = b.begin_function();
  b.emit(kCallKernel, 0, {x}, {b.value(vec(5))}, s1);
  b.cells(bwd, {x, y, y2});
  b.entries[STANLI_JIT_ENTRY_FWD] = fwd;
  b.entries[STANLI_JIT_ENTRY_BWD] = bwd;
  b.entries[STANLI_JIT_ENTRY_WRITE_ARRAY] = thr;
  Jit j;
  CHECK_EQ_I(compile(j, b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(b);
  m.set_data({1, 2, 3, 4, 5, 0.5, 42});
  m.reset();
  CHECK_EQ_I(run(j, m), 0);
  for (int i = 0; i < 5; ++i) CHECK_BITS(m.v(y, i), (i + 1) + 0.5 * 3);
  CHECK_BITS(m.v(y2), 15.0);
  CHECK_EQ_I(g_seen.n_in, 2);
  CHECK_EQ_I(g_seen.variant, 7);
  CHECK_EQ_I(g_seen.unit_seed, 1);
  CHECK_EQ_I(g_seen.dyn, -1);  // a field without an offset is untouched
  CHECK(g_seen.udata == &b);
  CHECK(g_seen.eval_state == &m);
  CHECK_EQ_I(g_seen.n_idata, 1);
  CHECK_EQ_I(g_seen.idata0, 3);
  CHECK_EQ_I(g_seen.out2_len, 0);  // the plain Forward has one output
  CHECK(g_seen.in_adj0.data == nullptr && g_seen.in_adj0.len == 0);
  // [42][pad 7][scratch 10 11 12][7.0]; the plain Forward pops its scratch.
  CHECK_EQ_I(m.f.f64_top, 1 + 7 + 3 + 1);
  CHECK_BITS(m.f.f64[0], 42.0);
  CHECK_BITS(m.f.f64[8], 10.0);
  CHECK_BITS(m.f.f64[10], 12.0);
  CHECK_BITS(m.f.f64[11], 7.0);
  // The plain Forward's scratch starts on the next multiple of 8 (16).
  CHECK(g_seen.scratch == m.f.f64 + 16);

  // Backward with the cursor (multi-sweep): twice, the same answer.
  for (int sweep = 0; sweep < 2; ++sweep) {
    std::fill(m.adj.begin(), m.adj.end(), 0.0);
    for (int i = 0; i < 5; ++i) m.cell(bwd, y, i) = 0.25 * (i + 1);
    m.cell(bwd, y2) = 9.0;
    m.rewind();
    CHECK_EQ_I(run(j, m, STANLI_JIT_ENTRY_BWD), 0);
    CHECK_EQ_I(g_seen.n_in, 2);
    CHECK_BITS(g_seen.out_adj, 0.25);
    CHECK_BITS(g_seen.out2_adj, 9.0);
    CHECK(g_seen.out_adj_vec.data == &m.cell(bwd, y));
    CHECK(g_seen.in_adj0.data == &m.cell(bwd, x));
    CHECK(g_seen.scratch == m.f.f64 + 8);
    for (int i = 0; i < 5; ++i)
      CHECK_BITS(m.cell(bwd, x, i), 0.25 * (i + 1) + 10.0);
    CHECK_EQ_I(m.f.f64_cursor, 1);  // read past the scratch and its pad
    CHECK_EQ_I(m.f.f64_top, 12);    // untouched by a read
  }

  // A kernel that throws: the callout stores the exception, the entry
  // returns 1, and the caller rethrows it.
  m.reset();
  const int32_t st = run(j, m, STANLI_JIT_ENTRY_WRITE_ARRAY);
  CHECK_EQ_I(st, 1);
  bool caught = false;
  try {
    if (m.own.exc) std::rethrow_exception(m.own.exc);
  } catch (const std::runtime_error& e) {
    caught = std::string(e.what()) == "kernel failed";
  }
  CHECK(caught);
}

// The table read and loop bounds sites (stanli_jit.h): generated code
// does the common case itself and calls the kernel for anything else.
struct TestTable {
  const double* data;
  int64_t size;
};
thread_local int g_site_calls = 0;
void k_table_read(TestCtx& c) {
  ++g_site_calls;
  const auto* t = static_cast<const TestTable*>(c.udata);
  const double raw = c.in[0].data[0];
  if (!t || !(raw >= 0) || raw >= 0x1p63 || (int64_t)raw > t->size - c.out.len)
    throw std::logic_error("table read out of range");
  std::memcpy(c.out.data, t->data + (int64_t)raw,
              (size_t)c.out.len * sizeof(double));
}
void k_loop_bounds(TestCtx& c) {
  ++g_site_calls;
  const double lo = c.in[0].data[0], hi = c.in[1].data[0];
  for (double x : {lo, hi})
    if (!(x >= INT32_MIN && x <= INT32_MAX) || std::trunc(x) != x)
      throw std::logic_error("invalid integer bounds");
  c.out.data[0] = lo;
  c.out2.data[0] = hi;
}

void test_site_fast_paths() {
  const double table[5] = {10, 11, 12, 13, 14};
  TestTable ref{table, 5};
  {
    uint32_t y = 0;
    Single s([&](Slr1Builder& b) {
      TSite site;
      site.opcode = STANLI_JIT_SITE_TABLE_READ;
      site.n_in = 1;
      site.may_throw = 0;
      site.forward = k_table_read;
      const uint32_t k = b.add_site(site);
      y = b.value(vec(2));
      b.emit(kCallKernel, 0, {b.arg(scalar(), 0)}, {y}, k);
    });
    Jit j;
    CHECK_EQ_I(compile(j, s.b.serialize()), 0);
    if (j.rc == 0) {
      // In range, generated code reads the table without the kernel; a
      // fraction truncates, as in the kernel.
      for (double at : {0.0, 3.0, 2.5, -0.0}) {
        Machine m(s.b);
        m.set_udata(0, &ref);
        m.set_data({at});
        m.reset();
        g_site_calls = 0;
        CHECK_EQ_I(run(j, m), 0);
        CHECK_EQ_I(g_site_calls, 0);
        CHECK_BITS(m.v(y, 0), table[(int)at]);
        CHECK_BITS(m.v(y, 1), table[(int)at + 1]);
      }
      // Anything else goes to the kernel, which throws.
      for (double at : {4.0, -1.0, std::nan(""), 1e300, -1e300}) {
        Machine m(s.b);
        m.set_udata(0, &ref);
        m.set_data({at});
        m.reset();
        g_site_calls = 0;
        CHECK_EQ_I(run(j, m), 1);
        CHECK_EQ_I(g_site_calls, 1);
        CHECK(error_of(1, m) == "table read out of range");
      }
      Machine m(s.b);
      m.set_udata(0, nullptr);  // no table bound: the kernel decides
      m.set_data({0.0});
      m.reset();
      g_site_calls = 0;
      CHECK_EQ_I(run(j, m), 1);
      CHECK_EQ_I(g_site_calls, 1);
    }
  }
  {
    uint32_t lo = 0, hi = 0, sum = 0;
    Single s([&](Slr1Builder& b) {
      TSite site;
      site.opcode = STANLI_JIT_SITE_LOOP_BOUNDS;
      site.n_in = 2;
      site.forward = k_loop_bounds;
      const uint32_t k = b.add_site(site);
      lo = b.value(scalar(kI32));
      hi = b.value(scalar(kI32));
      b.emit(kCallKernel, 0, {b.arg(scalar(), 0), b.arg(scalar(), 1)}, {lo, hi},
             k);
      // The bounds as integers: their shadows must match their values.
      sum = b.emit1(kCast, 0, {b.binary(bIAdd, lo, hi)}, scalar());
    });
    Jit j;
    CHECK_EQ_I(compile(j, s.b.serialize()), 0);
    if (j.rc == 0) {
      const double big = 2147483647.0, small = -2147483648.0;
      for (auto [a, z] : {std::pair{1.0, 10.0},
                          {-0.0, 3.0},
                          {small, 0.0},
                          {0.0, big},
                          {-5.0, -7.0}}) {
        Machine m(s.b);
        m.set_data({a, z});
        m.reset();
        g_site_calls = 0;
        CHECK_EQ_I(run(j, m), 0);
        CHECK_EQ_I(g_site_calls, 0);
        CHECK_BITS(m.v(lo), a);
        CHECK_BITS(m.v(hi), z);
        CHECK_BITS(m.v(sum), (double)((int32_t)a + (int32_t)z));
      }
      for (auto [a, z] : {std::pair{1.5, 10.0},
                          {1.0, std::nan("")},
                          {big + 1, 0.0},
                          {0.0, small - 1},
                          {-HUGE_VAL, 0.0}}) {
        Machine m(s.b);
        m.set_data({a, z});
        m.reset();
        g_site_calls = 0;
        CHECK_EQ_I(run(j, m), 1);
        CHECK_EQ_I(g_site_calls, 1);
        CHECK(error_of(1, m) == "invalid integer bounds");
      }
    }
  }
}

// A backward call whose output is empty still has an adjoint cell (of
// length zero); the kernel sees out_adj = 0 and an empty out_adj_vec.
void k_empty_back(TestCtx& c) {
  g_seen = KernelSeen{};
  g_seen.out_adj = c.out_adj;
  g_seen.out_adj_vec = c.out_adj_vec;
  c.in_adj[0].data[0] += 1.0;
}
void k_empty(TestCtx&) {}
void test_empty_output_adjoint() {
  Slr1Builder b;
  const uint32_t fwd = b.begin_function();
  TSite site;
  site.n_in = 1;
  site.forward = k_empty;
  site.backward = k_empty_back;
  const uint32_t k = b.add_site(site);
  const uint32_t x = b.arg(scalar(), 0);
  const uint32_t e = b.value(vec(0));
  b.emit(kCallKernel, 0, {x}, {e}, k);
  const uint32_t bwd = b.begin_function();
  b.emit(kCallKernel, 3 /*BackwardRead*/, {x, x, e, e}, {}, k, 1);
  b.cells(bwd, {x, e});
  b.entries[STANLI_JIT_ENTRY_FWD] = fwd;
  b.entries[STANLI_JIT_ENTRY_BWD] = bwd;
  Jit j;
  CHECK_EQ_I(compile(j, b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(b);
  m.set_data({2.0});
  m.reset();
  CHECK_EQ_I(run(j, m), 0);
  m.adj[0] = 0.0;
  m.adj[1] = 99.0;  // past the empty cell: must not be read as out_adj
  m.rewind();
  CHECK_EQ_I(run(j, m, STANLI_JIT_ENTRY_BWD), 0);
  CHECK_BITS(g_seen.out_adj, 0.0);
  CHECK_EQ_I(g_seen.out_adj_vec.len, 0);
  CHECK_BITS(m.cell(bwd, x), 1.0);
}

// A function of LARGE_FN_OPS ops or more compiles without Cranelift's
// optimizer; it must give the same bits as a small one at every level.
void test_large_function() {
  uint32_t acc = 0;
  Single s([&](Slr1Builder& b) {
    acc = b.arg(scalar(), 0);
    const uint32_t c = b.arg(scalar(), 1);
    for (int k = 0; k < 1200; ++k)
      acc = b.binary(k % 3 == 0 ? bMul : bAdd, acc, k % 2 ? c : b.konst(k));
  });
  double want = 1.25;
  for (int k = 0; k < 1200; ++k) {
    const double r = k % 2 ? 0.75 : (double)k;
    want = k % 3 == 0 ? want * r : want + r;
  }
  for (uint32_t lvl = 0; lvl <= 2; ++lvl) {
    Jit j;
    CHECK_EQ_I(compile(j, s.b.serialize(), STANLI_JIT_FLAG_VERIFY_IR, lvl), 0);
    if (j.rc != 0) continue;
    Machine m(s.b);
    m.set_data({1.25, 0.75});
    m.reset();
    CHECK_EQ_I(run(j, m), 0);
    CHECK_BITS(m.v(acc), want);
  }
}

// Functions with an explicit Cranelift stack frame well past Windows' 4 KB
// guard page / 8 KB __chkstk threshold (> 16 KB). Swapping two carried
// N-element vectors in a dynamic-trip For loop triggers an overlapping
// parallel assignment, allocating a single 2 * N * 8-byte ExplicitSlot in
// Cranelift (a constant 3-trip loop would unroll 3x):
//   - N = 1024 -> 16,384 B (16 KiB < 20 KiB, x86-64 unrolled inline probe;
//     AArch64 unrolls at most three 4 KiB probes)
//   - N = 2048 -> 32,768 B (32 KiB >= x86-64 20 KiB cutoff, looped probe)
// Both forward and backward entries allocate the large frame, run on their own
// freshly spawned threads (whose stacks start with only the initial committed
// pages on Windows), and check exact numerical log-density and gradient outputs
// across opt levels.
void test_large_stack_frame() {
  for (int32_t n : {1024, 2048}) {
    Slr1Builder b;
    const uint32_t fwd = b.begin_function(1 /*Fwd*/);
    const uint32_t x = b.arg(vec(n), 0);
    const uint32_t y = b.arg(vec(n), (uint32_t)n);
    const uint32_t w = b.arg(vec(n), (uint32_t)(2 * n));
    const uint32_t hi = b.arg(scalar(kI32), (uint32_t)(3 * n));
    const uint32_t one = b.konst(1.0);
    // Dynamic odd trip count (hi == 3 at runtime): avoids loop unrolling so
    // lowering emits one 2 * N * 8-byte ExplicitSlot; after 3 swaps,
    // swapped[0] == y and swapped[1] == x.
    const auto swapped = b.for_loop(
        b.ki(1), hi, {x, y}, [](uint32_t, const std::vector<uint32_t>& c) {
          return std::vector<uint32_t>{c[1], c[0]};
        });
    const uint32_t lp =
        b.for_loop(b.ki(0), b.ki(n - 1), {b.konst(0.0)},
                   [&](uint32_t i, const std::vector<uint32_t>& c) {
                     const uint32_t wi = b.extract(w, {i});
                     const uint32_t w2 = b.binary(bAdd, wi, one);
                     const uint32_t term = b.binary(
                         bAdd, b.binary(bMul, b.extract(swapped[0], {i}), wi),
                         b.binary(bMul, b.extract(swapped[1], {i}), w2));
                     return std::vector<uint32_t>{b.binary(bAdd, c[0], term)};
                   })[0];
    b.target_add(lp);

    // Backward pass also swaps two N-element carried vectors with a dynamic
    // trip count (16 KiB / 32 KiB stack slot) to produce exact gradients
    // d(lp)/dx = w + 1 and d(lp)/dy = w.
    const uint32_t bwd = b.begin_function(5 /*Bwd*/);
    const uint32_t w_plus_1 = b.binary(bAdd, w, b.konst(1.0));
    const auto grads = b.for_loop(b.ki(1), hi, {w, w_plus_1},
                                  [](uint32_t, const std::vector<uint32_t>& c) {
                                    return std::vector<uint32_t>{c[1], c[0]};
                                  });
    b.adj(aWhole, {x, grads[0]});
    b.adj(aWhole, {y, grads[1]});
    b.cells(bwd, {x, y});
    b.entries[STANLI_JIT_ENTRY_FWD] = fwd;
    b.entries[STANLI_JIT_ENTRY_BWD] = bwd;

    std::vector<double> data((size_t)(3 * n + 1));
    double want_lp = 0.0;
    for (int32_t i = 0; i < n; ++i) {
      const double xi = 0.25 + 0.001 * (double)i;
      const double yi = -0.5 + 0.002 * (double)i;
      const double wi = 1.125 + 0.0005 * (double)i;
      data[(size_t)i] = xi;
      data[(size_t)(n + i)] = yi;
      data[(size_t)(2 * n + i)] = wi;
      want_lp = want_lp + (yi * wi + xi * (wi + 1.0));
    }
    data[(size_t)(3 * n)] = 3.0;

    const std::vector<uint8_t> slr = b.serialize();
    for (uint32_t lvl = 0; lvl <= 2; ++lvl) {
      Jit j;
      CHECK_EQ_I(compile(j, slr, STANLI_JIT_FLAG_VERIFY_IR, lvl), 0);
      if (j.rc != 0) continue;

      // Run forward and backward on separate freshly spawned threads so each
      // independently crosses uncommitted stack guard pages on Windows.
      Machine m(b);
      m.set_data(data);
      m.reset();
      int32_t fwd_rc = -1, bwd_rc = -1;
      std::thread fwd_worker([&] { fwd_rc = run(j, m, STANLI_JIT_ENTRY_FWD); });
      fwd_worker.join();
      std::thread bwd_worker([&] { bwd_rc = run(j, m, STANLI_JIT_ENTRY_BWD); });
      bwd_worker.join();

      CHECK_EQ_I(fwd_rc, 0);
      CHECK_EQ_I(bwd_rc, 0);
      CHECK_BITS(m.f.lp, want_lp);
      for (int32_t i = 0; i < n; ++i) {
        const double wi = data[(size_t)(2 * n + i)];
        CHECK_BITS(m.adj[(size_t)i], wi + 1.0);
        CHECK_BITS(m.adj[(size_t)(n + i)], wi);
      }
    }
  }
}

// Straight-line code far past one chunk's instruction budget compiles to
// several chunk functions. A tape push in the first chunk is popped in the
// last, and a kernel that throws from inside a chunk fails the entry.
void test_chunks() {
  Slr1Builder b;
  const uint32_t fwd = b.begin_function();
  TSite thrower;
  thrower.forward = k_throw;
  const uint32_t st = b.add_site(thrower);
  uint32_t acc = b.arg(scalar(), 0);
  const uint32_t c = b.arg(scalar(), 1);
  b.emit(kTapePushF64, 0, {acc}, {});
  for (int k = 0; k < 1200; ++k)
    acc = b.binary(k % 3 == 0 ? bMul : bAdd, acc, k % 2 ? c : b.konst(k));
  const uint32_t popped = b.value(scalar());
  b.emit(kTapePopF64, 0, {}, {popped});
  const uint32_t thr = b.begin_function();
  uint32_t a2 = b.arg(scalar(), 0);
  for (int k = 0; k < 1200; ++k) a2 = b.binary(bAdd, a2, b.konst(k));
  b.emit(kCallKernel, 0, {a2}, {b.value(scalar())}, st);
  for (int k = 0; k < 1200; ++k) a2 = b.binary(bMul, a2, b.konst(0.5));
  b.entries[STANLI_JIT_ENTRY_FWD] = fwd;
  b.entries[STANLI_JIT_ENTRY_WRITE_ARRAY] = thr;
  double want = 1.25;
  for (int k = 0; k < 1200; ++k) {
    const double r = k % 2 ? 0.75 : (double)k;
    want = k % 3 == 0 ? want * r : want + r;
  }
  for (uint32_t lvl = 0; lvl <= 2; ++lvl) {
    Jit j;
    CHECK_EQ_I(compile(j, b.serialize(), STANLI_JIT_FLAG_VERIFY_IR, lvl), 0);
    if (j.rc != 0) continue;
    Machine m(b);
    m.set_data({1.25, 0.75});
    m.reset();
    CHECK_EQ_I(run(j, m), 0);
    CHECK_BITS(m.v(acc), want);
    CHECK_BITS(m.v(popped), 1.25);
    CHECK_EQ_I(m.f.f64_top, 0);
    m.reset();
    CHECK_EQ_I(run(j, m, STANLI_JIT_ENTRY_WRITE_ARRAY), 1);
  }
}

// Whether the JIT fuses a contracted multiply-add: aarch64 always, x86-64
// when the CPU has FMA and AVX (lower.rs makes the same check).
bool jit_fuses_fma() {
#if defined(__aarch64__)
  return true;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  return __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx");
#else
  return false;
#endif
}

// Ternary Fma: an explicit fma (aux 0) and the contracted forms a*b + c,
// c - a*b and a*b - c (stanlir.hpp kFmaContracted, kFmaNegProduct,
// kFmaNegAddend). The operands make the fused and the two-rounding results
// differ: a*b = 1 - 2^-60 rounds to 1.
void test_contracted_fma() {
  Slr1Builder b;
  const uint32_t fn = b.begin_function();
  const uint32_t a = b.arg(vec(3), 0);
  const uint32_t x = b.arg(scalar(), 3);
  const uint32_t c = b.arg(vec(3), 4);
  const uint32_t aux[4] = {0, 1, 1 | 2, 1 | 4};
  uint32_t y[4];
  for (int k = 0; k < 4; ++k)
    y[k] = b.emit1(kTernary, 0, {a, x, c}, vec(3), aux[k]);
  b.entries[STANLI_JIT_ENTRY_FWD] = fn;
  Jit j;
  CHECK_EQ_I(compile(j, b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(b);
  const double e = std::ldexp(1.0, -30);
  const std::vector<double> as = {1 + e, 2.5, -(1 + e)};
  const double xv = 1 - e;
  const std::vector<double> cs = {-1.0, 0.25, 1.0};
  std::vector<double> data = as;
  data.push_back(xv);
  data.insert(data.end(), cs.begin(), cs.end());
  m.set_data(data);
  CHECK_EQ_I(run(j, m), 0);
  const bool fuse = jit_fuses_fma();
  const auto mad = [&](double p, double q, double r) {
    return fuse ? std::fma(p, q, r) : p * q + r;
  };
  for (int n = 0; n < 3; ++n) {
    CHECK_BITS(m.v(y[0], n), std::fma(as[n], xv, cs[n]));
    CHECK_BITS(m.v(y[1], n), mad(as[n], xv, cs[n]));
    CHECK_BITS(m.v(y[2], n), mad(-as[n], xv, cs[n]));
    CHECK_BITS(m.v(y[3], n), mad(as[n], xv, -cs[n]));
  }
  if (fuse) CHECK_BITS(m.v(y[1], 0), -std::ldexp(1.0, -60));
}

void test_guards() {
  struct Case {
    std::function<void(Slr1Builder&)> build;
    std::vector<double> data;
    const char* type;
    std::string message;
  };
  auto int_case = [](uint16_t op) {
    return [op](Slr1Builder& b) {
      b.binary(op, b.arg(scalar(kI32), 0), b.arg(scalar(kI32), 1));
    };
  };
  const std::vector<Case> cases = {
      {int_case(bIDiv), {7, 0}, "domain", "integer division by zero"},
      {int_case(bIMod), {7, 0}, "domain", "modulus: divisor is 0"},
      {[](Slr1Builder& b) {
         b.emit1(kCast, 1, {b.arg(scalar(), 0)}, scalar(kI32));
       },
       {3e9},
       "domain",
       "StanLIR: real value out of the range of int"},
      {[](Slr1Builder& b) {
         b.emit1(kCast, 1, {b.arg(scalar(), 0)}, scalar(kI32));
       },
       {NAN},
       "domain",
       "StanLIR: real value out of the range of int"},
      {[](Slr1Builder& b) {
         b.extract(b.kvec({1, 2, 3}), {b.arg(scalar(kI32), 0)});
       },
       {4},
       "range",
       index_message(4, 3)},
      {[](Slr1Builder& b) {
         b.extract(b.kvec({1, 2, 3}), {b.arg(scalar(kI32), 0)});
       },
       {-1},
       "range",
       index_message(-1, 3)},
      {[](Slr1Builder& b) {
         b.extract(b.kvec({1, 2, 3}), {b.arg(scalar(kI32), 0)});
       },
       {1.5},
       "domain",
       "StanLIR: index is not an integer"},
      {[](Slr1Builder& b) {
         b.emit(kReject, 0, {}, {}, b.message("bad parameter"));
       },
       {},
       "domain",
       "bad parameter"},
  };
  for (const Case& c : cases) {
    Single s(c.build);
    Jit j;
    CHECK_EQ_I(compile(j, s.b.serialize()), 0);
    if (j.rc != 0) continue;
    Machine m(s.b);
    m.set_data(c.data.empty() ? std::vector<double>{0} : c.data);
    const int32_t st = run(j, m);
    CHECK_EQ_I(st, 1);
    const std::string got = error_of(st, m, c.type);
    if (got != c.message)
      std::fprintf(stderr, "guard: got \"%s\", expected \"%s\"\n", got.c_str(),
                   c.message.c_str());
    CHECK(got == c.message);
  }

  // A reject inside a loop keeps the effects of earlier trips; a print
  // reaches the frame's sink.
  Single s([](Slr1Builder& b) {
    const uint32_t stop = b.arg(scalar(kI32), 0);
    b.emit(kPrint, 0, {}, {}, b.message("start"));
    b.for_loop(b.ki(1), b.ki(10), {},
               [&](uint32_t i, const std::vector<uint32_t>&) {
                 b.target_add(b.konst(1.0));
                 b.if_else(
                     b.cmp(cEq, i, stop),
                     [&] {
                       b.emit(kReject, 0, {}, {}, b.message("stopped"));
                       // Unreachable after the reject.
                       b.target_add(b.konst(1000.0));
                       return std::vector<uint32_t>{};
                     },
                     [] { return std::vector<uint32_t>{}; });
                 return std::vector<uint32_t>{};
               });
  });
  Jit j;
  CHECK_EQ_I(compile(j, s.b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(s.b);
  m.set_data({4});
  m.reset();
  const int32_t st = run(j, m);
  CHECK_EQ_I(st, 1);
  CHECK(error_of(st, m, "domain") == "stopped");
  CHECK_BITS(m.f.lp, 4.0);
  CHECK(m.own.print == "start\n");
  m.set_data({11});
  m.reset();
  CHECK_EQ_I(run(j, m), 0);
  CHECK_BITS(m.f.lp, 10.0);
}

void test_tape() {
  // Fwd pushes 300 doubles (several grows), 130 bits (three words) and two
  // trips; Bwd pops them all back; a multi-sweep Bwd reads them twice.
  Slr1Builder b;
  const uint32_t fwd = b.begin_function();
  const uint32_t x = b.arg(scalar(kI32), 0);
  b.for_loop(
      b.ki(0), b.ki(299), {}, [&](uint32_t i, const std::vector<uint32_t>&) {
        const uint32_t f =
            b.binary(bMul, b.emit1(kCast, 0, {i}, scalar()), b.konst(0.5));
        b.emit(kTapePushF64, 0, {f}, {});
        return std::vector<uint32_t>{};
      });
  b.for_loop(b.ki(0), b.ki(129), {},
             [&](uint32_t i, const std::vector<uint32_t>&) {
               b.emit(kTapePushBit, 0,
                      {b.binary(bIMod, b.binary(bIMul, i, x), b.ki(3))}, {});
               return std::vector<uint32_t>{};
             });
  b.emit(kTapePushTrip, 0, {b.ki(17)}, {});
  b.emit(kTapePushTrip, 0, {x}, {});
  auto backward = [&](bool read) {
    const uint32_t fn = b.begin_function();
    const uint32_t t1 = b.value(scalar(kI32)), t0 = b.value(scalar(kI32));
    b.emit(read ? kTapeReadTrip : kTapePopTrip, 0, {}, {t1});
    b.emit(read ? kTapeReadTrip : kTapePopTrip, 0, {}, {t0});
    const uint32_t bits =
        b.for_loop(b.ki(0), b.ki(129), {b.konst(0.0)},
                   [&](uint32_t, const std::vector<uint32_t>& c) {
                     const uint32_t bit = b.value(scalar(kI1));
                     b.emit(read ? kTapeReadBit : kTapePopBit, 0, {}, {bit});
                     return std::vector<uint32_t>{b.binary(
                         bAdd, b.binary(bMul, c[0], b.konst(2.0)), bit)};
                   })[0];
    const uint32_t sum = b.for_loop(
        b.ki(0), b.ki(149), {b.konst(0.0)},
        [&](uint32_t, const std::vector<uint32_t>& c) {
          // Two doubles per op, popped as one block.
          const uint32_t p = b.value(scalar()), q = b.value(scalar());
          b.emit(read ? kTapeReadF64 : kTapePopF64, 0, {}, {p, q});
          return std::vector<uint32_t>{b.binary(
              bAdd, c[0], b.binary(bSub, b.binary(bMul, p, b.konst(3.0)), q))};
        })[0];
    return std::vector<uint32_t>{fn, t0, t1, bits, sum};
  };
  const auto pop = backward(false);
  const auto rd = backward(true);
  b.entries[STANLI_JIT_ENTRY_FWD] = fwd;
  b.entries[STANLI_JIT_ENTRY_BWD] = pop[0];
  b.entries[STANLI_JIT_ENTRY_JVP] = rd[0];
  Jit j;
  CHECK_EQ_I(compile(j, b.serialize()), 0);
  if (j.rc != 0) return;
  double want_bits = 0.0;
  for (int i = 129; i >= 0; --i)
    want_bits = want_bits * 2.0 + (((i * 5) % 3) != 0 ? 1.0 : 0.0);
  double want_sum = 0.0;
  for (int k = 149; k >= 0; --k) {
    const double p = (2 * k) * 0.5, q = (2 * k + 1) * 0.5;
    want_sum = want_sum + (p * 3.0 - q);  // popped: [p q] = f[2k], f[2k+1]
  }
  Machine m(b);
  m.set_data({5});
  m.reset();
  g_grows = 0;
  CHECK_EQ_I(run(j, m), 0);
  CHECK(g_grows.load() >= 4);
  CHECK_EQ_I(m.f.f64_top, 300);
  CHECK_EQ_I(m.f.bit_top, 130);
  CHECK_EQ_I(m.f.trip_top, 2);
  // Reads: twice, nothing consumed.
  for (int sweep = 0; sweep < 2; ++sweep) {
    m.rewind();
    CHECK_EQ_I(run(j, m, STANLI_JIT_ENTRY_JVP), 0);
    CHECK_BITS(m.v(rd[1]), 17.0);
    CHECK_BITS(m.v(rd[2]), 5.0);
    CHECK_BITS(m.v(rd[3]), want_bits);
    CHECK_BITS(m.v(rd[4]), want_sum);
    CHECK_EQ_I(m.f.f64_cursor, 0);
    CHECK_EQ_I(m.f.f64_top, 300);
    CHECK_EQ_I(m.f.bit_top, 130);
  }
  CHECK_EQ_I(run(j, m, STANLI_JIT_ENTRY_BWD), 0);
  CHECK_BITS(m.v(pop[1]), 17.0);
  CHECK_BITS(m.v(pop[3]), want_bits);
  CHECK_BITS(m.v(pop[4]), want_sum);
  CHECK_EQ_I(m.f.f64_top, 0);
  CHECK_EQ_I(m.f.bit_top, 0);
  CHECK_EQ_I(m.f.trip_top, 0);
  // Popping an empty tape fails cleanly.
  const int32_t st = run(j, m, STANLI_JIT_ENTRY_BWD);
  CHECK_EQ_I(st, 1);
  CHECK(error_of(st, m) == "StanLIR: trip tape underflow");
  // A grow that fails, as an allocation would: the entry stops at the first
  // push past the capacity and returns the stored exception.
  Machine m2(b);
  m2.set_data({5});
  m2.reset();
  g_grow_fails = true;
  const int32_t st2 = run(j, m2);
  g_grow_fails = false;
  CHECK_EQ_I(st2, 1);
  bool bad_alloc_seen = false;
  try {
    if (m2.own.exc) std::rethrow_exception(m2.own.exc);
  } catch (const std::bad_alloc&) {
    bad_alloc_seen = true;
  } catch (...) {
  }
  CHECK(bad_alloc_seen);
  CHECK_EQ_I(m2.f.f64_top, 0);
}

void test_containers() {
  uint32_t e_col = 0, e_row = 0, e_flat = 0, ins1 = 0, insm = 0, gat = 0;
  uint32_t sc_a = 0, sc_d = 0, bc = 0, cat = 0, rs = 0, x_in = 0;
  Single s([&](Slr1Builder& b) {
    const uint32_t m = b.arg(mat(2, 3), 0);  // column-major 1..6
    TType row = mat(2, 3, 1);
    const uint32_t mr = b.arg(row, 0);  // row-major view of the same data
    const uint32_t i1 = b.ki(1), j2 = b.ki(2);
    e_col = b.extract(m, {i1, j2});    // m[1,2] = data[1 + 2*2] = 6
    e_row = b.extract(mr, {i1, j2});   // data[1*3 + 2] = 6
    e_flat = b.extract(m, {b.ki(3)});  // one flat index
    const uint32_t v = b.kvec({10, 20, 30, 40});
    // Insert into a copy, saving the old element on the tape.
    ins1 = b.emit1(kInsert, 0, {v, b.ki(2), b.konst(-1.0)}, vec(4), 0,
                   kInsertSaveOld);
    // In place: the result shares the input's storage.
    x_in = b.kvec({1, 2, 3, 4, 5, 6});
    insm = b.shared(x_in);
    b.emit(kInsert, 0, {x_in, b.kvec({5, 0, 2}, kI32), b.kvec({7, 8, 9})},
           {insm}, 0, kInsertSaveOld);
    const uint32_t idx = b.kvec({3, 0, 3, 1, 2, 0}, kI32);
    gat = b.emit1(kGather, 0, {v, idx}, vec(6));
    const uint32_t vals = b.kvec({0.1, 0.2, 0.3, 0.4, 0.5, 0.6});
    sc_a = b.emit1(kScatterAdd, 0, {v, idx, vals}, vec(4));
    sc_d = b.emit1(kScatterAdd, 0, {v, idx, vals}, vec(4), 0, kDescending);
    bc = b.emit1(kBroadcast, 0, {b.konst(-0.0)}, vec(5));
    cat = b.emit1(kConcat, 0, {v, b.konst(9.0), v}, vec(9));
    rs = b.emit1(kReshape, 0, {m}, vec(6));
  });
  Jit j;
  CHECK_EQ_I(compile(j, s.b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(s.b);
  m.set_data({1, 2, 3, 4, 5, 6});
  m.reset();
  CHECK_EQ_I(run(j, m), 0);
  CHECK_BITS(m.v(e_col), 6.0);
  CHECK_BITS(m.v(e_row), 6.0);
  CHECK_BITS(m.v(e_flat), 4.0);
  const double ins_want[4] = {10, 20, -1, 40};
  for (int k = 0; k < 4; ++k) CHECK_BITS(m.v(ins1, k), ins_want[k]);
  const double insm_want[6] = {8, 2, 9, 4, 5, 7};
  for (int k = 0; k < 6; ++k) CHECK_BITS(m.v(insm, k), insm_want[k]);
  CHECK_BITS(m.v(x_in, 0), 8.0);  // the same storage
  // Saved: 30 (single), then 6, 1, 3 (all read before any write).
  CHECK_EQ_I(m.f.f64_top, 4);
  CHECK_BITS(m.f.f64[0], 30.0);
  CHECK_BITS(m.f.f64[1], 6.0);
  CHECK_BITS(m.f.f64[2], 1.0);
  CHECK_BITS(m.f.f64[3], 3.0);
  const double gat_want[6] = {40, 10, 40, 20, 30, 10};
  for (int k = 0; k < 6; ++k) CHECK_BITS(m.v(gat, k), gat_want[k]);
  const int idx[6] = {3, 0, 3, 1, 2, 0};
  const double vals[6] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
  double a[4] = {10, 20, 30, 40}, d[4] = {10, 20, 30, 40};
  for (int k = 0; k < 6; ++k) a[idx[k]] += vals[k];
  for (int k = 5; k >= 0; --k) d[idx[k]] += vals[k];
  for (int k = 0; k < 4; ++k) {
    CHECK_BITS(m.v(sc_a, k), a[k]);
    CHECK_BITS(m.v(sc_d, k), d[k]);
  }
  for (int k = 0; k < 5; ++k) CHECK_BITS(m.v(bc, k), -0.0);
  const double cat_want[9] = {10, 20, 30, 40, 9, 10, 20, 30, 40};
  for (int k = 0; k < 9; ++k) CHECK_BITS(m.v(cat, k), cat_want[k]);
  for (int k = 0; k < 6; ++k) CHECK_BITS(m.v(rs, k), k + 1.0);
}

// The adjoint updates against the interpreter's formulas.
void test_adjoints() {
  Slr1Builder b;
  const uint32_t fn = b.begin_function();
  const uint32_t x = b.arg(vec(6), 0);   // 0.5 -0.25 2 -0 3 NaN
  const uint32_t y = b.arg(vec(6), 6);   // a second vector
  const uint32_t t = b.arg(vec(6), 12);  // seeds
  const uint32_t s = b.arg(scalar(), 18);
  const uint32_t idx = b.kvec({2, 0, 2}, kI32);
  // One cell per destination value; distinct values so updates don't mix.
  std::vector<uint32_t> dst;
  for (int k = 0; k < 18; ++k) dst.push_back(b.value(vec(6)));
  const uint32_t ds = b.value(scalar());
  b.adj(aWhole, {dst[0], t});
  b.adj(aWhole, {ds, t});  // scalar dst sums in order
  b.adj(aWhole, {dst[1], s});
  b.adj(aAssign, {dst[2], y});
  b.adj(aIndex, {dst[3], s, b.ki(4)});
  b.adj(aSlice, {dst[4], b.kvec({1, 2, 3, 4, 5, 6, 7, 8})}, 2);
  b.adj(aScatter, {dst[5], t, idx}, 0, kDescending);
  b.adj(aGatherFrom, {dst[6], t, idx});
  b.emit(kAdjZero, 0, {dst[7], b.ki(1)}, {});
  b.emit(kAdjZero, 0, {dst[8], idx}, {});
  b.emit(kAdjZero, 0, {dst[9]}, {});
  b.adj(aLp, {dst[10]});
  b.adj(aSelectRoute, {dst[11], x, t}, 1);
  b.adj(aInsertPull, {dst[12], dst[13], idx});
  const uint32_t read = b.emit1(kAdjRead, 0, {dst[13], b.ki(1)}, scalar());
  b.adj(aTernaryRule, {dst[15], ds, dst[15], x, s, y, b.konst(0.0), t},
        0 | (1u << 16) | (1u << 18));
  // The rules of a contracted c - a*b and a*b - c (kRuleNegProduct,
  // kRuleNegAddend).
  b.adj(aTernaryRule, {dst[16], ds, dst[16], x, s, y, b.konst(0.0), t},
        0 | (1u << 16) | (1u << 18) | (1u << 19));
  b.adj(aTernaryRule, {dst[17], ds, dst[17], x, s, y, b.konst(0.0), t},
        0 | (1u << 16) | (1u << 18) | (1u << 20));
  std::vector<uint32_t> all = dst;
  all.push_back(ds);
  b.cells(fn, all);
  b.entries[STANLI_JIT_ENTRY_BWD] = fn;
  Jit j;
  CHECK_EQ_I(compile(j, b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(b);
  const std::vector<double> xs = {0.5, -0.25, 2, -0.0, 3, NAN};
  const std::vector<double> ys = {1, 2, 3, 4, 5, 6};
  const std::vector<double> ts = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
  std::vector<double> data = xs;
  data.insert(data.end(), ys.begin(), ys.end());
  data.insert(data.end(), ts.begin(), ts.end());
  data.push_back(1.5);
  m.set_data(data);
  // Fill every cell with a distinct starting value.
  for (size_t k = 0; k < m.adj.size(); ++k) m.adj[k] = 0.01 * (double)k;
  std::vector<double> want = m.adj;
  m.f.lp_adj = 0.75;
  CHECK_EQ_I(run(j, m, STANLI_JIT_ENTRY_BWD), 0);
  auto C = [&](uint32_t v, int k = 0) -> double& {
    const TFunc& f = b.functions[fn];
    return want[(size_t)(f.adj_cell_offset[f.val_to_adj_cell[v]] + k)];
  };
  // The interpreter's updates, in its order.
  for (int n = 0; n < 6; ++n) C(dst[0], n) += ts[n];
  for (int n = 0; n < 6; ++n) C(ds) += ts[n];
  for (int n = 0; n < 6; ++n) C(dst[1], n) += 1.5;
  for (int n = 0; n < 6; ++n) C(dst[2], n) = ys[n];
  C(dst[3], 4) += 1.5;
  for (int n = 0; n < 6; ++n) C(dst[4], n) += (double)(n + 3);
  const int id[3] = {2, 0, 2};
  for (int k = 2; k >= 0; --k) C(dst[5], id[k]) += ts[k];
  for (int n = 0; n < 3; ++n) C(dst[6], n) += ts[id[n]];
  C(dst[7], 1) = 0.0;
  for (int k = 0; k < 3; ++k) C(dst[8], id[k]) = 0.0;
  for (int n = 0; n < 6; ++n) C(dst[9], n) = 0.0;
  for (int n = 0; n < 6; ++n) C(dst[10], n) += 0.75;
  for (int n = 0; n < 6; ++n)
    if (xs[n] != 0.0) C(dst[11], n) += ts[n];
  for (int k = 2; k >= 0; --k) {
    C(dst[12], k) += C(dst[13], id[k]);
    C(dst[13], id[k]) = 0.0;
  }
  const double read_want = C(dst[13], 1);
  for (int n = 0; n < 6; ++n) {
    C(dst[15], n) += ts[n] * 1.5;  // a: t * b (b is inactive)
    C(dst[15], n) += ts[n];        // c
    C(dst[16], n) -= ts[n] * 1.5;
    C(dst[16], n) += ts[n];
    C(dst[17], n) += ts[n] * 1.5;
    C(dst[17], n) -= ts[n];
  }
  int bad = 0;
  for (size_t k = 0; k < want.size(); ++k)
    if (!same_bits(m.adj[k], want[k])) {
      ++bad;
      std::fprintf(stderr, "adj[%zu] = %.17g, expected %.17g\n", k, m.adj[k],
                   want[k]);
    }
  CHECK_EQ_I(bad, 0);
  CHECK_BITS(m.v(read), read_want);
}

// Unary and binary pullbacks against stanlir_interp.cpp's rules.
void unary_pullback_ref(uint16_t op, double x, double y, double t,
                        double& acc) {
  constexpr double k2 = 1.12837916709551257390;
  switch (op) {
    case uNeg:
      acc -= t;
      break;
    case uExp:
      acc += t * y;
      break;
    case uLog:
      acc += t / x;
      break;
    case uLog1p:
      acc += t / (1.0 + x);
      break;
    case uExpm1:
      acc += t * (y + 1.0);
      break;
    case uSin:
      acc += t * std::cos(x);
      break;
    case uCos:
      acc += t * -std::sin(x);
      break;
    case uTan:
      acc += t * (1.0 + y * y);
      break;
    case uSqrt:
      if (y != 0.0) acc += t / (2.0 * y);
      break;
    case uSquare:
      acc += t * 2.0 * x;
      break;
    case uFabs:
      if (std::isnan(x))
        acc = std::numeric_limits<double>::quiet_NaN();
      else if (x > 0.0)
        acc += t;
      else if (x < 0.0)
        acc -= t;
      break;
    case uTanh: {
      const double ch = std::cosh(x);
      acc += t / (ch * ch);
      break;
    }
    case uSinh:
      acc += t * std::cosh(x);
      break;
    case uCosh:
      acc += t * std::sinh(x);
      break;
    case uAtan:
      acc += t / (1.0 + x * x);
      break;
    case uAsin:
      acc += t / std::sqrt(1.0 - x * x);
      break;
    case uAcos:
      acc += t / -std::sqrt(1.0 - x * x);
      break;
    case uErf:
      acc += t * k2 * std::exp(-(x * x));
      break;
    case uErfc: {
      // erfc_slope (optable.hpp), which the JIT computes inline.
      const double ex = std::exp(-(x * x));
      double slope = -0.0;
      if (ex != 0.0 && std::fabs(x) <= 2.0) {
        slope = -k2 * ex;
      } else if (ex != 0.0) {
        const double x2 = x * x;
        const double c = 134217729.0 * x;
        const double xh = c - (c - x);
        const double xl = x - xh;
        const double e = ((xh * xh - x2) + 2.0 * xh * xl) + xl * xl;
        slope = -k2 * (ex * (1.0 - e));
      }
      acc += t * slope;
      break;
    }
    case uInv:
      acc += -t / (x * x);
      break;
    case uLogit:
      acc += t / (x - x * x);
      break;
    default:
      break;
  }
}

void binary_pullback_ref(uint16_t op, uint8_t law, double a, double b, double y,
                         double t, double& ca, double& cb) {
  switch (op) {
    case bAdd:
      ca += t;
      cb += t;
      break;
    case bSub:
      ca += t;
      cb -= t;
      break;
    case bMul:
      ca += t * b;
      cb += t * a;
      break;
    case bDiv:
      if (law == 1) {
        const double r = t / b;
        ca += r;
        cb += -y * r;
      } else {
        const double da = t / b;
        const double b2 = b * b;
        const double db = (std::isfinite(b2) && b2 != 0.0) ? -(t * a) / b2
                                                           : -(t / b) * (a / b);
        ca += da;
        cb += db;
      }
      break;
    case bPow:
      if (a == 0.0) {
        double p = 0.0;
        if (law != 0) {
          if (b == 1.0)
            p = t;
          else if (b == -1.0)
            p = -t / (a * a);
          else if (b == -2.0)
            p = law == 2 ? std::numeric_limits<double>::quiet_NaN()
                         : -2.0 * t / (a * a * a);
          else if (b == -0.5)
            p = -0.5 * t / (a * std::sqrt(a));
        }
        ca += p;
      } else {
        // As adjoint_rules.hpp's pow_rule.
        const double m = t * y;
        const bool tiny =
            std::fabs(y) < std::numeric_limits<double>::min() ||
            (t != 0.0 && std::fabs(m) < std::numeric_limits<double>::min());
        if (tiny && a > 0.0 && a < 1.0 && std::isfinite(b)) {
          const double p = std::pow(a, b - 1.0);
          if (std::isfinite(p)) {
            const double bp = b * p;
            ca += std::isfinite(bp) ? t * bp : (t * p) * b;
          } else if (b == 0.0) {
            ca += t * b;
          } else {
            const double q = std::pow(a, 0.5 * (b - 1.0));
            ca += (t * q) * (b * q);
          }
        } else {
          ca += m * b / a;
        }
        cb += m * std::log(a);
      }
      break;
    case bFmax:
    case bFmin: {
      const bool mx = op == bFmax;
      const bool av = law == 0 || (law & 1), bv = law == 0 || (law & 2);
      if (std::isnan(a) && std::isnan(b)) {
        if (av) ca = std::numeric_limits<double>::quiet_NaN();
        if (bv) cb = std::numeric_limits<double>::quiet_NaN();
        break;
      }
      bool a_wins;
      if (std::isnan(b))
        a_wins = true;
      else if (std::isnan(a))
        a_wins = false;
      else
        a_wins = av && !bv ? (mx ? a >= b : a <= b) : (mx ? a > b : a < b);
      if (a_wins) {
        if (av) ca += t;
      } else if (bv) {
        cb += t;
      }
      break;
    }
    case bAtan2: {
      const double d = a * a + b * b;
      ca += t * b / d;
      cb += -t * a / d;
      break;
    }
    case bHypot:
      ca += t * a / y;
      cb += t * b / y;
      break;
    case bLbeta:
      // Synthetic distinct slopes for standalone JIT test (checks plumbing
      // and aliased cell accumulation without linking Stan Math).
      ca += t * (a + 1.0);
      cb += t * (2.0 * b + 3.0);
      break;
    default:
      break;
  }
}

void test_rules() {
  const std::vector<double> xs = {0.5,  -0.25, 0.75, -0.0, 0.0,  2.0,
                                  -3.0, NAN,   1e-3, 0.3,  -0.9, 1.0};
  const int32_t n = (int32_t)xs.size();
  std::vector<double> ys(xs.size()), ts(xs.size());
  for (size_t k = 0; k < xs.size(); ++k) {
    ys[k] = std::exp(xs[k]) - 0.5;
    ts[k] = 0.1 * (double)(k + 1) - 0.35;
  }
  std::vector<uint16_t> uops;
  for (uint16_t u = uNeg; u < uCount; ++u)
    if (u != uLgamma && u != uInvLogit) uops.push_back(u);
  struct BCase {
    uint16_t op;
    uint8_t law;
    bool act_a, act_b;
  };
  const std::vector<BCase> bcases = {
      {bAdd, 0, true, true},   {bSub, 0, true, true},   {bMul, 0, true, true},
      {bMul, 0, false, true},  {bDiv, 0, true, true},   {bDiv, 1, true, true},
      {bPow, 0, true, true},   {bPow, 1, true, true},   {bPow, 2, true, false},
      {bFmax, 0, true, true},  {bFmax, 1, true, false}, {bFmin, 3, true, true},
      {bFmin, 2, false, true}, {bAtan2, 0, true, true}, {bHypot, 0, true, true},
      {bIAdd, 0, true, true}};
  Slr1Builder b;
  const uint32_t fn = b.begin_function();
  const uint32_t x = b.arg(vec(n), 0);
  const uint32_t y = b.arg(vec(n), (uint32_t)n);
  const uint32_t t = b.arg(vec(n), 2 * (uint32_t)n);
  // Exponents that pow_zero_base_partial distinguishes, as `b`.
  const uint32_t e = b.kvec({1, -1, -2, -0.5, 3, 1, -1, -2, -0.5, 2, 0, 1});
  std::vector<uint32_t> ucell, acell, bcell;
  for (uint16_t u : uops) {
    ucell.push_back(b.value(vec(n)));
    b.adj(aUnaryRule, {ucell.back(), x, y, t}, u);
  }
  for (const BCase& c : bcases) {
    acell.push_back(b.value(vec(n)));
    bcell.push_back(b.value(vec(n)));
    const uint32_t bb = c.op == bPow ? e : y;
    b.adj(aBinaryRule, {acell.back(), bcell.back(), x, bb, y, t},
          c.op | (c.act_a ? 1u << 16 : 0) | (c.act_b ? 1u << 17 : 0), c.law);
  }
  std::vector<uint32_t> all = ucell;
  all.insert(all.end(), acell.begin(), acell.end());
  all.insert(all.end(), bcell.begin(), bcell.end());
  b.cells(fn, all);
  b.entries[STANLI_JIT_ENTRY_BWD] = fn;
  Jit j;
  CHECK_EQ_I(compile(j, b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(b);
  std::vector<double> data = xs;
  data.insert(data.end(), ys.begin(), ys.end());
  data.insert(data.end(), ts.begin(), ts.end());
  m.set_data(data);
  for (size_t k = 0; k < m.adj.size(); ++k) m.adj[k] = 0.001 * (double)k;
  std::vector<double> want = m.adj;
  CHECK_EQ_I(run(j, m, STANLI_JIT_ENTRY_BWD), 0);
  auto C = [&](uint32_t v, int k) -> double& {
    const TFunc& f = b.functions[fn];
    return want[(size_t)(f.adj_cell_offset[f.val_to_adj_cell[v]] + k)];
  };
  const double es[12] = {1, -1, -2, -0.5, 3, 1, -1, -2, -0.5, 2, 0, 1};
  for (size_t u = 0; u < uops.size(); ++u)
    for (int k = 0; k < n; ++k)
      unary_pullback_ref(uops[u], xs[k], ys[k], ts[k], C(ucell[u], k));
  for (size_t c = 0; c < bcases.size(); ++c)
    for (int k = 0; k < n; ++k) {
      double sa = 0.0, sb = 0.0;
      const double bb = bcases[c].op == bPow ? es[k] : ys[k];
      binary_pullback_ref(bcases[c].op, bcases[c].law, xs[k], bb, ys[k], ts[k],
                          bcases[c].act_a ? C(acell[c], k) : sa,
                          bcases[c].act_b ? C(bcell[c], k) : sb);
    }
  int bad = 0;
  for (size_t k = 0; k < want.size(); ++k)
    if (!same_value(m.adj[k], want[k])) {
      ++bad;
      if (bad < 10)
        std::fprintf(stderr,
                     "rule adj[%zu] = %.17g (%016llx), expected %.17g "
                     "(%016llx)\n",
                     k, m.adj[k], bits_of(m.adj[k]), want[k], bits_of(want[k]));
    }
  CHECK_EQ_I(bad, 0);
}

// pow_rule(t = 1e-320, a = 2^-1074, b = 0.01): the bits of d/da on every
// engine (test_adjoint.cpp checks the C++ rule against the same pattern).
constexpr unsigned long long kPowSplitBits = 0x3f883ca9ffc9a724ULL;
// The same with b = 1e-200 and t = 1e-320: 2024e-200 (t = -1e-320 sets the
// sign bit).
constexpr unsigned long long kPowTinyBBits = 0x171835165f0f0ac5ULL;

void test_pow_underflow_jit() {
  // Directly exercise the JIT's pow_rule underflow, subnormal, and
  // overflow-scale boundary branches.
  const double sub_y = std::pow(1e-160, 2.0);
  const double sub_big_a = std::pow(1e155, -2.0);
  // Lanes 10 and 11: a subnormal seed at the smallest subnormal base, where
  // pow(a, b - 1) overflows but the partial t * b * a^(b - 1) does not.
  const double min_sub = std::numeric_limits<double>::denorm_min();
  // Lanes 12 and 13: the same base with b = 1e-200 and t = +-1e-320, where
  // ((t * q) * b) * q would underflow to 0 at (t * q) * b.
  const std::vector<double> as = {0.5,     1e-160,  1e-301,  1e-160, 0.5,
                                  0.5,     0.0,     0.5,     -2.0,   1e155,
                                  min_sub, min_sub, min_sub, min_sub};
  const std::vector<double> bs = {1e308, 2.0,  2.0,    1e308, 1e308,
                                  1e308, 2.0,  0.0,    3.0,   -2.0,
                                  0.0,   0.01, 1e-200, 1e-200};
  const std::vector<double> ys = {0.0,
                                  sub_y,
                                  0.0,
                                  0.0,
                                  0.0,
                                  0.0,
                                  0.0,
                                  1.0,
                                  -8.0,
                                  sub_big_a,
                                  1.0,
                                  std::pow(min_sub, 0.01),
                                  std::pow(min_sub, 1e-200),
                                  std::pow(min_sub, 1e-200)};
  const std::vector<double> ts = {2.0,
                                  1.0,
                                  1.0,
                                  1e-300,
                                  std::numeric_limits<double>::quiet_NaN(),
                                  std::numeric_limits<double>::infinity(),
                                  1.0,
                                  1.0,
                                  1.0,
                                  1e300,
                                  1e-320,
                                  1e-320,
                                  1e-320,
                                  -1e-320};
  const int32_t n = (int32_t)as.size();
  Slr1Builder b;
  const uint32_t fn = b.begin_function();
  const uint32_t a = b.arg(vec(n), 0);
  const uint32_t e = b.arg(vec(n), (uint32_t)n);
  const uint32_t y = b.arg(vec(n), 2 * (uint32_t)n);
  const uint32_t t = b.arg(vec(n), 3 * (uint32_t)n);
  const uint32_t ca = b.value(vec(n));
  const uint32_t cb = b.value(vec(n));
  b.adj(aBinaryRule, {ca, cb, a, e, y, t}, bPow | (1u << 16) | (1u << 17), 0);
  b.cells(fn, {ca, cb});
  b.entries[STANLI_JIT_ENTRY_BWD] = fn;
  Jit j;
  CHECK_EQ_I(compile(j, b.serialize()), 0);
  if (j.rc != 0) return;
  Machine m(b);
  std::vector<double> data = as;
  data.insert(data.end(), bs.begin(), bs.end());
  data.insert(data.end(), ys.begin(), ys.end());
  data.insert(data.end(), ts.begin(), ts.end());
  m.set_data(data);
  std::fill(m.adj.begin(), m.adj.end(), 0.0);
  std::vector<double> want(m.adj.size(), 0.0);
  CHECK_EQ_I(run(j, m, STANLI_JIT_ENTRY_BWD), 0);
  const TFunc& f = b.functions[fn];
  auto off = [&](uint32_t v, int k) {
    return (size_t)(f.adj_cell_offset[f.val_to_adj_cell[v]] + k);
  };
  for (int k = 0; k < n; ++k) {
    binary_pullback_ref(bPow, 0, as[k], bs[k], ys[k], ts[k], want[off(ca, k)],
                        want[off(cb, k)]);
  }
  int bad = 0;
  for (size_t k = 0; k < want.size(); ++k) {
    if (!same_value(m.adj[k], want[k])) {
      ++bad;
      std::fprintf(stderr,
                   "pow_uf adj[%zu] = %.17g (%016llx), expected %.17g "
                   "(%016llx)\n",
                   k, m.adj[k], bits_of(m.adj[k]), want[k], bits_of(want[k]));
    }
  }
  CHECK_EQ_I(bad, 0);
  // Explicit semantic checks on key boundary lanes.
  CHECK(m.adj[off(ca, 0)] == 0.0 && m.adj[off(cb, 0)] == 0.0);
  CHECK(m.adj[off(ca, 1)] == 2e-160);
  CHECK(m.adj[off(ca, 2)] == 2e-301);
  CHECK(m.adj[off(ca, 3)] == 0.0 && m.adj[off(cb, 3)] == 0.0);
  CHECK(std::isnan(m.adj[off(ca, 4)]) && std::isnan(m.adj[off(cb, 4)]));
  CHECK(std::isnan(m.adj[off(ca, 5)]) && std::isnan(m.adj[off(cb, 5)]));
  // b = 0: the partial is 0, not 0 * pow(2^-1074, -1) = NaN.
  CHECK(m.adj[off(ca, 10)] == 0.0);
  // b = 0.01: about 0.0133, not +Inf; the same bits as adjoint_rules.hpp's
  // pow_rule gives (test_adjoint checks the same pattern).
  CHECK(bits_of(m.adj[off(ca, 11)]) == kPowSplitBits);
  // b = 1e-200: +-2024e-200 (about 2.024e-197), not 0. The loop above
  // checked that the bits match adjoint_rules.hpp's pow_rule.
  for (int k : {12, 13}) {
    const double want = (ts[k] > 0.0 ? 2024.0 : -2024.0) * 1e-200;
    const double got = m.adj[off(ca, k)];
    CHECK(got != 0.0 && std::fabs(got - want) <= 4e-16 * std::fabs(want));
    CHECK(bits_of(got) ==
          (kPowTinyBBits | (ts[k] < 0.0 ? 0x8000000000000000ULL : 0ULL)));
  }
}

void test_threads() {
  // One exec, run concurrently on several threads with a frame each (on
  // macOS arm64 the write protection of MAP_JIT memory is per thread).
  uint32_t acc = 0;
  Single s([&](Slr1Builder& b) {
    acc = b.for_loop(
        b.ki(1), b.arg(scalar(kI32), 0), {b.konst(0.0)},
        [&](uint32_t i, const std::vector<uint32_t>& c) {
          return std::vector<uint32_t>{b.binary(
              bAdd, c[0], b.unary(uSqrt, b.emit1(kCast, 0, {i}, scalar())))};
        })[0];
  });
  Jit j;
  CHECK_EQ_I(compile(j, s.b.serialize()), 0);
  if (j.rc != 0) return;
  const int kThreads = 8;
  std::vector<double> got(kThreads, -1.0);
  std::vector<int32_t> status(kThreads, -100);
  std::vector<std::thread> pool;
  for (int t = 0; t < kThreads; ++t) {
    pool.emplace_back([&, t] {
      Machine m(s.b);
      m.set_data({(double)(1000 + t)});
      for (int rep = 0; rep < 200; ++rep) status[t] = run(j, m);
      got[t] = m.v(acc);
    });
  }
  for (auto& th : pool) th.join();
  for (int t = 0; t < kThreads; ++t) {
    double want = 0.0;
    for (int64_t k = 1; k <= 1000 + t; ++k)
      want = want + std::sqrt(static_cast<double>(k));
    CHECK_EQ_I(status[t], 0);
    CHECK_BITS(got[t], want);
  }
}

void test_panic_guard() {
  // A panic inside Rust comes back as a status, and the library keeps
  // working afterwards. This also checks that the prelinked object kept the
  // unwind tables that catch_unwind needs.
  Single s([](Slr1Builder& b) { b.target_add(b.konst(1.0)); });
  const std::vector<uint8_t> slr = s.b.serialize();
  stanli_jit_options opt = {STANLI_JIT_ABI_VERSION, STANLI_JIT_FLAG_TEST_PANIC,
                            1, 0};
  stanli_jit_code c{};
  c.code = reinterpret_cast<uint8_t*>(0x1);
  char err[256] = {0};
  std::fprintf(stderr, "(an expected panic message follows)\n");
  CHECK_EQ_I(
      stanli_jit_compile(slr.data(), slr.size(), &opt, &c, err, sizeof err),
      STANLI_JIT_ERR_INTERNAL);
  CHECK(c.code == nullptr);
  CHECK(std::strlen(err) > 0);
  Jit j;
  CHECK_EQ_I(compile(j, slr), 0);
  if (j.rc == 0) {
    Machine m(s.b);
    CHECK_EQ_I(run(j, m), 0);
    CHECK_BITS(m.f.lp, 1.0);
  }
}

void test_opt_levels() {
  // opt_level 0, 1 and 2 give the same bits.
  uint32_t acc = 0;
  Single s([&](Slr1Builder& b) {
    acc = b.for_loop(
        b.ki(1), b.ki(100), {b.konst(0.0)},
        [&](uint32_t i, const std::vector<uint32_t>& c) {
          return std::vector<uint32_t>{b.binary(
              bAdd, c[0], b.unary(uInv, b.emit1(kCast, 0, {i}, scalar())))};
        })[0];
  });
  double want = 0.0;
  for (int k = 1; k <= 100; ++k) want = want + 1.0 / k;
  for (uint32_t lvl = 0; lvl <= 2; ++lvl) {
    Jit j;
    CHECK_EQ_I(compile(j, s.b.serialize(), STANLI_JIT_FLAG_VERIFY_IR, lvl), 0);
    if (j.rc != 0) continue;
    Machine m(s.b);
    CHECK_EQ_I(run(j, m), 0);
    CHECK_BITS(m.v(acc), want);
  }
}

#ifndef _WIN32
void test_fork() {
  uint32_t y = 0;
  Single s([&](Slr1Builder& b) {
    y = b.binary(bMul, b.arg(scalar(), 0), b.konst(3.0));
  });
  Jit j;
  CHECK_EQ_I(compile(j, s.b.serialize()), 0);
  if (j.rc != 0) return;
  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t pid = fork();
  if (pid == 0) {
    // Child: every failure is a distinct exit code; no CHECK output.
    Machine m(s.b);
    m.set_data({2.0});
    if (run(j, m) != STANLI_JIT_EXEC_ERR_FORKED) _exit(10);
    if (m.v(y) != 0.0) _exit(11);
    if (stanli_jit_available() != 1) _exit(12);
    // Install the same code again in the child.
    stanli_jit_exec* again = nullptr;
    char err[128];
    if (stanli_jit_exec_install(&j.code, &again, err, sizeof err) != 0)
      _exit(13);
    if (stanli_jit_exec_run(again, 0, m.frame()) != 0) _exit(14);
    if (m.v(y) != 6.0) _exit(15);
    // A fresh compile in the child works too.
    Jit fresh;
    if (compile(fresh, s.b.serialize()) != 0) _exit(16);
    m.set_data({3.0});
    if (run(fresh, m) != 0 || m.v(y) != 9.0) _exit(17);
    // Free in the child: its copy is unmapped; the parent's inherited copy
    // is left alone.
    stanli_jit_exec_free(again);
    stanli_jit_exec_free(j.exec);
    j.exec = nullptr;
    _exit(0);
  }
  CHECK(pid > 0);
  int status = 0;
  CHECK(waitpid(pid, &status, 0) == pid);
  CHECK(WIFEXITED(status));
  if (WIFEXITED(status)) {
    CHECK_EQ_I(WEXITSTATUS(status), 0);
  } else if (WIFSIGNALED(status)) {
    std::fprintf(stderr, "fork child died with signal %d\n", WTERMSIG(status));
  }
  // The parent's exec is untouched.
  Machine m(s.b);
  m.set_data({2.0});
  CHECK_EQ_I(run(j, m), 0);
  CHECK_BITS(m.v(y), 6.0);
}
#endif

// ---- Fused bernoulli_logit_glm + group gather ---------------------------
//
// lp = sum_n y[n] * eta[n] - log1p_exp(eta[n]),
// eta[n] = alpha + sum_k X[n,k] beta[k] + r[J[n]] * Z[n].
// FWD pushes eta[n]; BWD pops them in descending n, so the adjoints
// scattered into r arrive in the order of a scalar reverse sweep.

struct Glm {
  int64_t N = 0, K = 0, G = 0;
  std::vector<double> X, beta, r, Z, y;
  std::vector<int64_t> J;
  double alpha = 0.0;
};

Glm make_glm(int64_t N, int64_t K, int64_t G, uint32_t seed) {
  Glm g;
  g.N = N;
  g.K = K;
  g.G = G;
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_int_distribution<int64_t> gid(0, G - 1);
  g.X.resize(static_cast<size_t>(N * K));
  for (auto& v : g.X) v = nd(rng);
  g.beta.resize(static_cast<size_t>(K));
  for (auto& v : g.beta) v = 0.5 * nd(rng);
  g.r.resize(static_cast<size_t>(G));
  for (auto& v : g.r) v = nd(rng);
  g.Z.resize(static_cast<size_t>(N));
  for (auto& v : g.Z) v = nd(rng);
  g.J.resize(static_cast<size_t>(N));
  for (auto& v : g.J) v = gid(rng);
  g.y.resize(static_cast<size_t>(N));
  for (auto& v : g.y) v = (nd(rng) > 0.0) ? 1.0 : 0.0;
  g.alpha = 0.3;
  return g;
}

struct GlmGrad {
  double lp = 0.0, d_alpha = 0.0;
  std::vector<double> d_beta, d_r;
};

double log1p_exp(double e) {
  return e > 0.0 ? e + std::log1p(std::exp(-e)) : std::log1p(std::exp(e));
}

// The scalar reference, in exactly the generated code's operation order.
// Compiled with -ffp-contract=off, so no multiply-add is fused.
SJ_NOINLINE void glm_reference(const Glm& g, GlmGrad& out,
                               std::vector<double>& eta) {
  const int64_t N = g.N, K = g.K;
  double lp = 0.0;
  for (int64_t n = 0; n < N; ++n) {
    double e = g.alpha;
    const int64_t base = n * K;
    for (int64_t k = 0; k < K; ++k) e = e + g.X[base + k] * g.beta[k];
    e = e + g.r[g.J[n]] * g.Z[n];
    eta[n] = e;
    lp = lp + (g.y[n] * e - log1p_exp(e));
  }
  out.lp = 0.0 + (0.0 + lp);  // TargetAdd: lp += (0.0 + x)
  double d_alpha = 0.0;
  std::fill(out.d_beta.begin(), out.d_beta.end(), 0.0);
  std::fill(out.d_r.begin(), out.d_r.end(), 0.0);
  for (int64_t n = N - 1; n >= 0; --n) {
    const double e = eta[n];
    const double gr = g.y[n] - 1.0 / (1.0 + std::exp(-e));
    d_alpha = d_alpha + gr;
    const int64_t base = n * K;
    for (int64_t k = 0; k < K; ++k)
      out.d_beta[k] = out.d_beta[k] + gr * g.X[base + k];
    out.d_r[g.J[n]] = out.d_r[g.J[n]] + gr * g.Z[n];
  }
  out.d_alpha = d_alpha;
}

struct GlmModule {
  Slr1Builder b;
  uint32_t fwd = 0, bwd = 0, alpha = 0, beta = 0, r = 0;
};

// Data: X (N*K) | Z (N) | y (N) | J (N). Parameters alpha, beta, r.
void build_glm(GlmModule& g, int32_t N, int32_t K, int32_t G) {
  Slr1Builder& b = g.b;
  g.fwd = b.begin_function(4 /*Fwd*/);
  g.alpha = b.value(scalar());
  g.beta = b.value(vec(K));
  g.r = b.value(vec(G));
  b.functions[g.fwd].params = {g.alpha, g.beta, g.r};
  const uint32_t X = b.arg(vec(N * K), 0);
  const uint32_t Z = b.arg(vec(N), (uint32_t)(N * K));
  const uint32_t Y = b.arg(vec(N), (uint32_t)(N * K + N));
  const uint32_t J = b.arg(vec(N, kI32), (uint32_t)(N * K + 2 * N));
  const uint32_t zero = b.ki(0), nm1 = b.ki(N - 1), km1 = b.ki(K - 1);
  const uint32_t Kc = b.ki(K);
  const uint32_t lp = b.for_loop(
      zero, nm1, {b.konst(0.0)},
      [&](uint32_t n, const std::vector<uint32_t>& c) {
        const uint32_t base = b.binary(bIMul, n, Kc);
        const uint32_t e = b.for_loop(
            zero, km1, {g.alpha},
            [&](uint32_t k, const std::vector<uint32_t>& ce) {
              const uint32_t xi = b.extract(X, {b.binary(bIAdd, base, k)});
              return std::vector<uint32_t>{b.binary(
                  bAdd, ce[0], b.binary(bMul, xi, b.extract(g.beta, {k})))};
            })[0];
        const uint32_t rz = b.binary(bMul, b.extract(g.r, {b.extract(J, {n})}),
                                     b.extract(Z, {n}));
        const uint32_t e2 = b.binary(bAdd, e, rz);
        b.emit(kTapePushF64, 0, {e2}, {});
        const uint32_t ye = b.binary(bMul, b.extract(Y, {n}), e2);
        const uint32_t pos = b.cmp(cGt, e2, b.konst(0.0));
        const uint32_t hi = b.binary(
            bAdd, e2, b.unary(uLog1p, b.unary(uExp, b.unary(uNeg, e2))));
        const uint32_t lo = b.unary(uLog1p, b.unary(uExp, e2));
        const uint32_t l1 = b.select(pos, hi, lo);
        return std::vector<uint32_t>{
            b.binary(bAdd, c[0], b.binary(bSub, ye, l1))};
      })[0];
  b.target_add(lp);

  g.bwd = b.begin_function(5 /*Bwd*/);
  const uint32_t one = b.konst(1.0);
  b.for_loop(zero, nm1, {}, [&](uint32_t mi, const std::vector<uint32_t>&) {
    const uint32_t n = b.binary(bISub, nm1, mi);
    const uint32_t e = b.value(scalar());
    b.emit(kTapePopF64, 0, {}, {e});
    const uint32_t il =
        b.unary(uInv, b.binary(bAdd, one, b.unary(uExp, b.unary(uNeg, e))));
    const uint32_t gr = b.binary(bSub, b.extract(Y, {n}), il);
    b.adj(aWhole, {g.alpha, gr});
    const uint32_t base = b.binary(bIMul, n, Kc);
    b.for_loop(zero, km1, {}, [&](uint32_t k, const std::vector<uint32_t>&) {
      const uint32_t v =
          b.binary(bMul, gr, b.extract(X, {b.binary(bIAdd, base, k)}));
      b.adj(aIndex, {g.beta, v, k});
      return std::vector<uint32_t>{};
    });
    const uint32_t v = b.binary(bMul, gr, b.extract(Z, {n}));
    b.adj(aIndex, {g.r, v, b.extract(J, {n})});
    return std::vector<uint32_t>{};
  });
  b.cells(g.bwd, {g.alpha, g.beta, g.r}, g.fwd);
  b.entries[STANLI_JIT_ENTRY_FWD] = g.fwd;
  b.entries[STANLI_JIT_ENTRY_BWD] = g.bwd;
}

template <class F>
double median_seconds(F&& f, int reps) {
  std::vector<double> t;
  for (int i = 0; i < reps; ++i) {
    const double t0 = now_seconds();
    f();
    t.push_back(now_seconds() - t0);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

void test_glm(int64_t N, bool print) {
  const int64_t K = 5, G = 50;
  const Glm g = make_glm(N, K, G, 20261206u + static_cast<uint32_t>(N));
  GlmGrad ref;
  ref.d_beta.resize(K);
  ref.d_r.resize(G);
  std::vector<double> eta(static_cast<size_t>(N));
  glm_reference(g, ref, eta);

  GlmModule gm;
  build_glm(gm, (int32_t)N, (int32_t)K, (int32_t)G);
  const std::vector<uint8_t> slr = gm.b.serialize();
  Jit j;
  const double t0 = now_seconds();
  CHECK_EQ_I(compile(j, slr), 0);
  const double compile_ms = (now_seconds() - t0) * 1e3;
  if (j.rc != 0) return;
  Machine m(gm.b);
  std::vector<double> data = g.X;
  data.insert(data.end(), g.Z.begin(), g.Z.end());
  data.insert(data.end(), g.y.begin(), g.y.end());
  for (int64_t v : g.J) data.push_back((double)v);
  m.set_data(data);
  auto load = [&] {
    m.reset();
    m.v(gm.alpha) = g.alpha;
    for (int64_t k = 0; k < K; ++k) m.v(gm.beta, k) = g.beta[(size_t)k];
    for (int64_t k = 0; k < G; ++k) m.v(gm.r, k) = g.r[(size_t)k];
    std::fill(m.adj.begin(), m.adj.end(), 0.0);
  };
  auto grad = [&] {
    load();
    const int32_t a = run(j, m, STANLI_JIT_ENTRY_FWD);
    const int32_t b = run(j, m, STANLI_JIT_ENTRY_BWD);
    return a == 0 && b == 0;
  };
  CHECK(grad());
  CHECK_BITS(m.f.lp, ref.lp);
  CHECK_BITS(m.cell(gm.bwd, gm.alpha), ref.d_alpha);
  int beta_mismatch = 0, r_mismatch = 0;
  for (int64_t k = 0; k < K; ++k)
    beta_mismatch += !same_bits(m.cell(gm.bwd, gm.beta, k), ref.d_beta[k]);
  for (int64_t k = 0; k < G; ++k)
    r_mismatch += !same_bits(m.cell(gm.bwd, gm.r, k), ref.d_r[k]);
  CHECK_EQ_I(beta_mismatch, 0);
  CHECK_EQ_I(r_mismatch, 0);
  CHECK_EQ_I(m.f.f64_top, 0);
  if (!print) return;
  const int reps = N >= 100000 ? 21 : 101;
  const double t_ref =
      median_seconds([&] { glm_reference(g, ref, eta); }, reps);
  const double t_jit = median_seconds([&] { grad(); }, reps);
  std::printf(
      "glm N=%" PRId64 " K=%" PRId64 " G=%" PRId64
      ": SLR1 %zu bytes, compile %.3f ms (%zu bytes of code), "
      "forward+reverse: scalar C++ %.1f us, JIT %.1f us (JIT/C++ = %.3f)\n",
      N, K, G, slr.size(), compile_ms, j.code.code_len, t_ref * 1e6,
      t_jit * 1e6, t_jit / t_ref);
}

// Regression: aliased adjoint cells in BinaryRule(Lbeta) and
// TernaryRule(LogMix) must accumulate both/all operand deltas rather than
// overwriting the earlier operand's delta, bit-for-bit across opt levels.
void test_aliased_lbeta_and_log_mix() {
  // 1) Aliased BinaryRule(bLbeta): both operands share cell x.
  for (int opt : {0, 1, 2}) {
    const std::vector<double> xs = {0.5, 1.25, 2.75, 5.0};
    const std::vector<double> ts = {1.0, -0.5, 2.25, 0.75};
    const int32_t n = (int32_t)xs.size();
    Slr1Builder b;
    const uint32_t fn = b.begin_function();
    const uint32_t x = b.arg(vec(n), 0);
    const uint32_t t = b.arg(vec(n), (uint32_t)n);
    const uint32_t y = b.value(vec(n));
    b.adj(aBinaryRule, {x, x, x, x, y, t},
          (uint32_t)bLbeta | (1u << 16) | (1u << 17), 0);
    b.cells(fn, {x});
    b.entries[STANLI_JIT_ENTRY_BWD] = fn;
    Jit j;
    CHECK_EQ_I(compile(j, b.serialize(), opt), 0);
    if (j.rc != 0) continue;
    Machine m(b);
    std::vector<double> data = xs;
    data.insert(data.end(), ts.begin(), ts.end());
    m.set_data(data);
    for (size_t k = 0; k < m.adj.size(); ++k) m.adj[k] = 0.125;
    CHECK_EQ_I(run(j, m, STANLI_JIT_ENTRY_BWD), 0);
    for (int32_t i = 0; i < n; ++i) {
      double ref = 0.125;
      binary_pullback_ref(bLbeta, 0, xs[(size_t)i], xs[(size_t)i], 0.0,
                          ts[(size_t)i], ref, ref);
      CHECK(same_value(m.adj[(size_t)i], ref));
    }
  }

  // 2) Aliased TernaryRule(tLogMix): both log-density operands share cell x.
  for (int opt : {0, 1, 2}) {
    const std::vector<double> ws = {0.2, 0.5, 0.8};
    const std::vector<double> xs = {-1.2, 0.4, 2.1};
    const std::vector<double> ts = {1.0, -0.75, 1.5};
    const int32_t n = (int32_t)xs.size();
    Slr1Builder b;
    const uint32_t fn = b.begin_function();
    const uint32_t w = b.arg(vec(n), 0);
    const uint32_t x = b.arg(vec(n), (uint32_t)n);
    const uint32_t t = b.arg(vec(n), 2 * (uint32_t)n);
    const uint32_t y = b.emit1(kTernary, tLogMix, {w, x, x}, vec(n));
    b.adj(aTernaryRule, {w, x, x, w, x, x, y, t},
          (uint32_t)tLogMix | (1u << 16) | (1u << 17) | (1u << 18), 0);
    b.cells(fn, {w, x});
    b.entries[STANLI_JIT_ENTRY_BWD] = fn;
    Jit j;
    CHECK_EQ_I(compile(j, b.serialize(), opt), 0);
    if (j.rc != 0) continue;
    Machine m(b);
    std::vector<double> data = ws;
    data.insert(data.end(), xs.begin(), xs.end());
    data.insert(data.end(), ts.begin(), ts.end());
    m.set_data(data);
    for (size_t k = 0; k < m.adj.size(); ++k) m.adj[k] = 0.25;
    CHECK_EQ_I(run(j, m, STANLI_JIT_ENTRY_BWD), 0);
    for (int32_t i = 0; i < n; ++i) {
      double d[3] = {-0.0, -0.0, -0.0};
      cb_special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, ws[(size_t)i],
                          xs[(size_t)i], xs[(size_t)i], 0.0, ts[(size_t)i], d);
      const double ref_w = 0.25 + d[0];
      const double ref_x = (0.25 + d[1]) + d[2];
      CHECK(same_value(m.adj[(size_t)i], ref_w));
      CHECK(same_value(m.adj[(size_t)(n + i)], ref_x));
      CHECK(std::abs(m.adj[(size_t)(n + i)] - (0.25 + ts[(size_t)i])) <= 1e-13);
    }
  }
}

// Compile latency for straight-line modules of n scalar ops.
void bench_compile_latency() {
  for (int n : {10, 100, 1000}) {
    Single s([&](Slr1Builder& b) {
      uint32_t acc = b.arg(scalar(), 0);
      const uint32_t c = b.konst(1.000001);
      for (int i = 0; i < n; ++i) acc = b.binary((i % 2) ? bMul : bAdd, acc, c);
      b.target_add(acc);
    });
    const std::vector<uint8_t> slr = s.b.serialize();
    std::vector<double> t;
    size_t bytes = 0;
    for (int rep = 0; rep < 21; ++rep) {
      stanli_jit_options opt = {STANLI_JIT_ABI_VERSION, 0, 1, 0};
      stanli_jit_code c{};
      const double t0 = now_seconds();
      const int32_t rc =
          stanli_jit_compile(slr.data(), slr.size(), &opt, &c, nullptr, 0);
      t.push_back(now_seconds() - t0);
      CHECK_EQ_I(rc, 0);
      bytes = c.code_len;
      stanli_jit_code_free(&c);
    }
    std::sort(t.begin(), t.end());
    std::printf(
        "compile latency, %4zu ops: median %.3f ms, p90 %.3f ms, %zu "
        "bytes\n",
        s.b.ops.size(), t[t.size() / 2] * 1e3, t[t.size() * 9 / 10] * 1e3,
        bytes);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  std::printf("%s\n", stanli_jit_version());
  if (stanli_jit_available() != 1) {
    std::fprintf(stderr, "executable memory is unavailable on this host\n");
    return 1;
  }
  test_abi();
  test_arithmetic(1);
  test_arithmetic(0);
  test_select_signed_zero();
  test_for_loops();
  test_while_and_if();
  test_kernels();
  test_site_fast_paths();
  test_empty_output_adjoint();
  test_large_function();
  test_large_stack_frame();
  test_chunks();
  test_contracted_fma();
  test_guards();
  test_tape();
  test_containers();
  test_adjoints();
  test_rules();
  test_aliased_lbeta_and_log_mix();
  test_pow_underflow_jit();
  test_opt_levels();
  test_threads();
  test_panic_guard();
#ifndef _WIN32
  test_fork();
#endif
  test_glm(7, false);
  test_glm(10000, true);
  if (bench) {
    test_glm(100000, true);
    bench_compile_latency();
  }
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
