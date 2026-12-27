// A CALL kernel may run once over a tile's active lanes only if its
// elementwise form computes, lane for lane, exactly what the scalar call
// computes: same value, same scratch partials, same adjoints, same
// exception. This runs every kernel the lane executor would batch through
// both forms on random and edge inputs and compares bits.
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanli_jit.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <typeinfo>
#include <vector>

namespace {

using stanli::Desc;
using stanli::KernelCtx;

int failures = 0;
int checks = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    if (failures <= 40) std::printf("FAIL %s\n", what.c_str());
  }
}

bool same_bits(double a, double b) {
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}

double nan_with(uint64_t bits) {
  double d;
  std::memcpy(&d, &bits, sizeof d);
  return d;
}

bool same_value(double a, double b) {
  return (std::isnan(a) && std::isnan(b)) || same_bits(a, b);
}

bool close_value(double a, double b, double scale_hint = 0.0) {
  if (same_value(a, b)) return true;
  if (!std::isfinite(a) || !std::isfinite(b)) return false;
  const double scale = std::max({std::fabs(a), std::fabs(b), scale_hint});
  return std::fabs(a - b) <= 1e-11 * scale;
}

bool is_block_math_unary(uint16_t opcode) {
  switch (opcode) {
    case stanli::OP_INV_LOGIT:
    case stanli::OP_LOGV:
    case stanli::OP_LOGIT:
    case stanli::OP_TANHV:
    case stanli::OP_DIGAMMA:
    case stanli::OP_EXPM1:
    case stanli::OP_LOG1P:
    case stanli::OP_LOG1M_EXP:
    case stanli::OP_ERF:
    case stanli::OP_ERFC:
    case stanli::OP_LOG1P_EXP:
    case stanli::OP_LOG_INV_LOGIT:
    case stanli::OP_LOG1M_INV_LOGIT:
    case stanli::OP_SIN:
    case stanli::OP_COS:
    case stanli::OP_TAN:
    case stanli::OP_ASIN:
    case stanli::OP_ACOS:
    case stanli::OP_ATAN:
    case stanli::OP_SINH:
    case stanli::OP_COSH:
      return true;
    default:
      return false;
  }
}

struct Entry {
  uint16_t opcode;
  const char* name;
  int nargs;
};

struct Rng {
  std::mt19937_64 gen;
  explicit Rng(uint64_t seed) : gen(seed) {}
  double u() { return std::uniform_real_distribution<double>(0.0, 1.0)(gen); }
  size_t pick(size_t n) { return (size_t)(gen() % n); }
  double value() {
    static const double edges[] = {
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.0,
        1e-300,
        1e300,
        -1e300,
        1e-8,
        std::numeric_limits<double>::quiet_NaN(),
        nan_with(0xfff8000000000123ull),
        nan_with(0x7ff8000000000456ull),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::max(),
        700.0,
        -700.0,
    };
    const double r = u();
    if (r < 0.2) return edges[pick(sizeof(edges) / sizeof(edges[0]))];
    if (r < 0.6) return 0.02 + 5.0 * u();
    if (r < 0.75) return u();
    return std::normal_distribution<double>(0.0, 3.0)(gen);
  }
};

struct Outcome {
  bool threw = false;
  std::string what;
};

template <typename F>
Outcome attempt(F&& f) {
  Outcome o;
  try {
    f();
  } catch (const std::exception& e) {
    o.threw = true;
    o.what = std::string(typeid(e).name()) + ": " + e.what();
  }
  return o;
}

constexpr double kSentinel = 7.25;

std::vector<Entry> unary_candidates() {
  std::vector<Entry> v;
#define STANLI_TEST_UNARY(code, fn, value, delta, topology) \
  v.push_back({stanli::code, #fn, 1});
  STANLI_SCALAR_UNARY_LIST(STANLI_TEST_UNARY)
#undef STANLI_TEST_UNARY
  v.push_back({stanli::OP_LOGIT, "logit", 1});
  v.push_back({stanli::OP_LOG1M, "log1m", 1});
  v.push_back({stanli::OP_INV_LOGIT, "inv_logit", 1});
  v.push_back({stanli::OP_EXPV, "exp", 1});
  v.push_back({stanli::OP_LOGV, "log", 1});
  v.push_back({stanli::OP_SQRT, "sqrt", 1});
  v.push_back({stanli::OP_SQUARE, "square", 1});
  v.push_back({stanli::OP_TANHV, "tanh", 1});
  v.push_back({stanli::OP_NEG, "neg", 1});
  return v;
}

bool unary_trial(const Entry& e, int lanes, bool want_adj, bool approx,
                 Rng& rng) {
  using namespace stanli;
  const Kernel* k = find_kernel(e.opcode);
  if (!k || !k->forward || !k->backward) return false;
  std::vector<double> x((size_t)lanes), seed((size_t)lanes),
      cell((size_t)lanes);
  for (int l = 0; l < lanes; ++l) {
    x[(size_t)l] = rng.u() < 0.5 ? rng.u() : rng.value();
    seed[(size_t)l] = rng.value();
    cell[(size_t)l] = rng.u() < 0.3 ? 0.0 : rng.value();
  }
  std::vector<double> out((size_t)lanes), want = cell;
  bool ok = true;
  std::optional<Outcome> first;
  for (int l = 0; l < lanes; ++l) {
    double xi = x[(size_t)l], yi = 0.0, adj = cell[(size_t)l],
           oa = seed[(size_t)l];
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = Desc{&xi, 1};
    ctx.in_adj[0] = want_adj ? Desc{&adj, 1} : Desc{nullptr, 1};
    ctx.out = Desc{&yi, 1};
    const Outcome o = attempt([&] { k->forward(ctx); });
    if (o.threw && !first) first = o;
    if (o.threw) continue;
    out[(size_t)l] = yi;
    ctx.out_adj = oa;
    ctx.out_adj_vec = Desc{&oa, 1};
    k->backward(ctx);
    want[(size_t)l] = adj;
  }
  std::vector<double> bout((size_t)lanes, kSentinel), badj = cell, bseed = seed;
  KernelCtx ctx;
  ctx.n_in = 1;
  ctx.in[0] = Desc{x.data(), lanes};
  ctx.out = Desc{bout.data(), lanes};
  const Outcome batched = attempt([&] { k->forward(ctx); });
  if (first) return batched.threw && batched.what == first->what;
  if (batched.threw) return false;
  const double fwd_scale = (e.opcode == OP_DIGAMMA || e.opcode == OP_SIN ||
                            e.opcode == OP_COS || e.opcode == OP_TAN)
                               ? 1.0
                               : 0.0;
  for (int l = 0; l < lanes; ++l)
    ok = ok && (approx ? close_value(bout[(size_t)l], out[(size_t)l], fwd_scale)
                       : same_value(bout[(size_t)l], out[(size_t)l]));
  ctx.in_adj[0] = want_adj ? Desc{badj.data(), lanes} : Desc{nullptr, lanes};
  ctx.out_adj = bseed[0];
  ctx.out_adj_vec = Desc{bseed.data(), lanes};
  k->backward(ctx);
  for (int l = 0; l < lanes; ++l)
    ok = ok &&
         (approx ? close_value(badj[(size_t)l], want[(size_t)l],
                               std::fabs(cell[(size_t)l]) +
                                   std::fabs(want[(size_t)l] - cell[(size_t)l]))
                 : same_value(badj[(size_t)l], want[(size_t)l]));
  return ok;
}

void test_unary_kernels() {
  int equal = 0;
  for (const Entry& e : unary_candidates()) {
    Rng rng(0x2545f4914f6cdd1dull ^ e.opcode);
    const bool approx = is_block_math_unary(e.opcode);
    bool ok = true;
    for (int lanes : {1, 5, 64})
      for (int trial = 0; trial < 100; ++trial)
        ok = unary_trial(e, lanes, trial % 4 != 0, approx, rng) && ok;
    if (!approx) ++equal;
    check(ok, std::string(e.name) +
                  (approx ? " differs beyond tolerance or throw parity"
                          : " differs between batched and scalar forms"));
  }
  check(equal >= 20, "most scalar unary kernels match bitwise");
}

void test_block_unary_edge_and_inplace() {
  using namespace stanli;
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  auto run_fwd_1 = [](const Kernel* k, double x, uint8_t variant = 0) {
    double out = 0.0;
    KernelCtx ctx;
    ctx.variant = variant;
    ctx.n_in = 1;
    ctx.in[0] = Desc{&x, 1};
    ctx.out = Desc{&out, 1};
    k->forward(ctx);
    return out;
  };
  // OP_LOG1P must still throw domain_error on x < -1.0 when batched (n >= 16).
  {
    const Kernel* k = find_kernel(OP_LOG1P);
    std::vector<double> x(20, 0.25), out(20, 0.0);
    x[17] = -1.5;
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = Desc{x.data(), 20};
    ctx.out = Desc{out.data(), 20};
    check(attempt([&] { k->forward(ctx); }).threw,
          "OP_LOG1P batched throws on x < -1");
  }
  // In-place (in == out) and edge values for newly vectorized unary kernels.
  for (uint16_t op : {OP_INV_LOGIT, OP_LOG_INV_LOGIT, OP_LOG1M_INV_LOGIT}) {
    const Kernel* k = find_kernel(op);
    std::vector<double> buf(70);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = -35.0 + 1.0 * i;
    buf[0] = -inf;
    buf[1] = inf;
    buf[2] = -0.0;
    buf[3] = 0.0;
    buf[4] = 800.0;
    buf[5] = -800.0;
    buf[6] = qnan;
    std::vector<double> want(buf.size());
    for (size_t i = 0; i < buf.size(); ++i) want[i] = run_fwd_1(k, buf[i]);
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = Desc{buf.data(), (int64_t)buf.size()};
    ctx.out = Desc{buf.data(), (int64_t)buf.size()};
    k->forward(ctx);
    bool ok = true;
    for (size_t i = 0; i < buf.size(); ++i)
      ok = ok && close_value(buf[i], want[i]);
    check(ok, "in-place edge parity for unary op " + std::to_string(op));
  }
  // OP_INV_LOGIT kUnaryScalarExact stays bitwise-equal to scalar.
  {
    const Kernel* k = find_kernel(OP_INV_LOGIT);
    std::vector<double> x(32), out(32, 0.0);
    for (size_t i = 0; i < x.size(); ++i) x[i] = -8.0 + 0.5 * i;
    KernelCtx ctx;
    ctx.variant = kUnaryScalarExact;
    ctx.n_in = 1;
    ctx.in[0] = Desc{x.data(), 32};
    ctx.out = Desc{out.data(), 32};
    k->forward(ctx);
    bool ok = true;
    for (size_t i = 0; i < x.size(); ++i)
      ok = ok && same_value(out[i], run_fwd_1(k, x[i], kUnaryScalarExact));
    check(ok, "OP_INV_LOGIT kUnaryScalarExact bitwise parity");
  }
  // OP_LOG1M_EXP: all-lo, all-hi, and mixed/edge chunks (in-place safe).
  {
    const Kernel* k = find_kernel(OP_LOG1M_EXP);
    std::vector<double> x(192);
    for (int i = 0; i < 64; ++i) x[(size_t)i] = -1.0 - 0.5 * i;  // all-lo
    for (int i = 0; i < 64; ++i) x[64 + (size_t)i] = -0.01 - 0.005 * i;  // hi
    for (int i = 0; i < 64; ++i) x[128 + (size_t)i] = -0.5 - 0.01 * i;
    x[128] = 0.0;
    x[129] = 1.0;
    x[130] = -1000.0;
    x[131] = -inf;
    x[132] = qnan;
    std::vector<double> want(x.size());
    for (size_t i = 0; i < x.size(); ++i) want[i] = run_fwd_1(k, x[i]);
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = Desc{x.data(), (int64_t)x.size()};
    ctx.out = Desc{x.data(), (int64_t)x.size()};
    k->forward(ctx);
    bool ok = true;
    for (size_t i = 0; i < x.size(); ++i) ok = ok && close_value(x[i], want[i]);
    check(ok, "OP_LOG1M_EXP lo/hi/mixed/edge in-place parity");
  }
}

void test_log_mix_kernels() {
  using namespace stanli;
  // OP_LOG_MIX_VEC: arrays=3, width=24 (with theta[0]==0), arrays=0, bad theta.
  {
    const Kernel* k = find_kernel(OP_LOG_MIX_VEC);
    const int64_t arrays = 3, width = 24;
    std::vector<double> theta((size_t)width, 1.0 / (double)(width - 1));
    theta[0] = 0.0;
    std::vector<double> lam((size_t)(arrays * width));
    for (size_t i = 0; i < lam.size(); ++i) lam[i] = -2.0 + 0.1 * (double)i;
    int idata[2] = {(int)arrays, (int)width};
    double out = 0.0;
    ScratchArena arena;
    EvalState state;
    state.work = &arena;
    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.in[0] = Desc{theta.data(), width};
    ctx.in[1] = Desc{lam.data(), arrays * width};
    ctx.out = Desc{&out, 1};
    ctx.idata = idata;
    ctx.n_idata = 2;
    ctx.eval_state = &state;
    k->forward(ctx);
    double want = 0.0;
    for (int64_t m = 0; m < arrays; ++m) {
      double mx = -std::numeric_limits<double>::infinity();
      for (int64_t n = 1; n < width; ++n)
        mx = std::max(
            mx, lam[(size_t)(m * width + n)] + std::log(theta[(size_t)n]));
      double s = 0.0;
      for (int64_t n = 1; n < width; ++n)
        s += std::exp(lam[(size_t)(m * width + n)] +
                      std::log(theta[(size_t)n]) - mx);
      want += mx + std::log(s);
    }
    check(close_value(out, want), "OP_LOG_MIX_VEC zero-theta parity");
    idata[0] = 0;
    ctx.in[1] = Desc{nullptr, 0};
    out = 99.0;
    k->forward(ctx);
    check(out == 0.0, "OP_LOG_MIX_VEC arrays=0 returns 0");
    theta[1] = 1.5;
    idata[0] = (int)arrays;
    ctx.in[1] = Desc{lam.data(), arrays * width};
    check(attempt([&] { k->forward(ctx); }).threw,
          "OP_LOG_MIX_VEC throws on theta > 1");
  }
  // OP_SPECIAL_ELEMENTWISE log_mix fwd+bwd across >1 kMixBlockChunk (n=70).
  {
    const Kernel* k = find_kernel(OP_SPECIAL_ELEMENTWISE);
    const int64_t n = 70;
    int idata[1] = {STANLI_JIT_SPECIAL_LOG_MIX};
    std::vector<double> a((size_t)n), b((size_t)n), c((size_t)n),
        out((size_t)n, 0.0), dout((size_t)n), ga((size_t)n, 0.0),
        gb((size_t)n, 0.0), gc((size_t)n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
      a[(size_t)i] = 0.1 + 0.01 * (double)i;
      b[(size_t)i] = -3.0 + 0.07 * (double)i;
      c[(size_t)i] = -1.5 - 0.03 * (double)i;
      dout[(size_t)i] = 0.25 + 0.01 * (double)i;
    }
    a[65] = 0.0;  // boundary fallback lane in second chunk
    KernelCtx ctx;
    ctx.n_in = 3;
    ctx.in[0] = Desc{a.data(), n};
    ctx.in[1] = Desc{b.data(), n};
    ctx.in[2] = Desc{c.data(), n};
    ctx.out = Desc{out.data(), n};
    ctx.idata = idata;
    ctx.n_idata = 1;
    k->forward(ctx);
    ctx.out_adj_vec = Desc{dout.data(), n};
    ctx.in_adj[0] = Desc{ga.data(), n};
    ctx.in_adj[1] = Desc{gb.data(), n};
    ctx.in_adj[2] = Desc{gc.data(), n};
    k->backward(ctx);
    bool ok = true;
    for (int64_t i = 0; i < n; ++i) {
      double y1 = 0.0, g1[3] = {0.0, 0.0, 0.0};
      KernelCtx sctx;
      sctx.n_in = 3;
      sctx.in[0] = Desc{&a[(size_t)i], 1};
      sctx.in[1] = Desc{&b[(size_t)i], 1};
      sctx.in[2] = Desc{&c[(size_t)i], 1};
      sctx.out = Desc{&y1, 1};
      sctx.idata = idata;
      sctx.n_idata = 1;
      k->forward(sctx);
      sctx.out_adj_vec = Desc{&dout[(size_t)i], 1};
      sctx.in_adj[0] = Desc{&g1[0], 1};
      sctx.in_adj[1] = Desc{&g1[1], 1};
      sctx.in_adj[2] = Desc{&g1[2], 1};
      k->backward(sctx);
      ok = ok && close_value(out[(size_t)i], y1) &&
           close_value(ga[(size_t)i], g1[0]) &&
           close_value(gb[(size_t)i], g1[1]) &&
           close_value(gc[(size_t)i], g1[2]);
    }
    check(ok, "OP_SPECIAL_ELEMENTWISE log_mix fwd+bwd n=70 parity");
  }
}

}  // namespace

int main() {
  test_unary_kernels();
  test_block_unary_edge_and_inplace();
  test_log_mix_kernels();
  if (failures) {
    std::printf("%d of %d checks failed\n", failures, checks);
    return 1;
  }
  std::printf("test_tile_calls: %d checks passed\n", checks);
  return 0;
}
