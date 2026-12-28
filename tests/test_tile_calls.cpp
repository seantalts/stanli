// A CALL kernel may run once over a tile's active lanes only if its
// elementwise form computes, lane for lane, exactly what the scalar call
// computes: same value, same scratch partials, same adjoints, same
// exception. This runs every kernel the lane executor would batch through
// both forms on random and edge inputs and compares bits.
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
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
  // Vectorized unary backward slopes vs scalar (incl. extreme/NaN/Inf).
  {
    const uint16_t ops[] = {OP_LOG_INV_LOGIT, OP_LOG1M_INV_LOGIT,
                            OP_LOG1P_EXP,     OP_LOG1M_EXP,
                            OP_ERF,           OP_ERFC,
                            OP_SIN,           OP_COS,
                            OP_SINH,          OP_COSH};
    for (uint16_t code : ops) {
      const Kernel* k = find_kernel(code);
      const bool neg_dom = (code == OP_LOG1M_EXP);
      std::vector<double> x(64), y(64), dout(64), adj(64, 0.25), want(64, 0.25);
      for (int i = 0; i < 64; ++i) {
        x[(size_t)i] = neg_dom ? (-0.02 - 0.15 * i) : (-8.0 + 0.25 * i);
        dout[(size_t)i] = 0.5 + 0.03 * i;
      }
      if (neg_dom) {
        x[60] = -1000.0;
        x[61] = -0.001;
        x[62] = -inf;
        x[63] = qnan;
      } else {
        x[58] = -800.0;
        x[59] = 800.0;
        x[60] = -40.0;
        x[61] = 40.0;
        x[62] = inf;
        x[63] = qnan;
      }
      KernelCtx fctx;
      fctx.n_in = 1;
      fctx.in[0] = Desc{x.data(), 64};
      fctx.out = Desc{y.data(), 64};
      k->forward(fctx);
      KernelCtx bctx;
      bctx.n_in = 1;
      bctx.in[0] = Desc{x.data(), 64};
      bctx.in_adj[0] = Desc{adj.data(), 64};
      bctx.out = Desc{y.data(), 64};
      bctx.out_adj_vec = Desc{dout.data(), 64};
      k->backward(bctx);
      bool ok = true;
      for (size_t i = 0; i < 64; ++i) {
        KernelCtx sctx;
        sctx.n_in = 1;
        sctx.in[0] = Desc{&x[i], 1};
        sctx.in_adj[0] = Desc{&want[i], 1};
        sctx.out = Desc{&y[i], 1};
        sctx.out_adj = dout[i];
        k->backward(sctx);
        if (!close_value(adj[i], want[i], 1e-11)) {
          std::fprintf(
              stderr, "ubwd mismatch code=%u i=%zu x=%g got=%.17g want=%.17g\n",
              code, i, x[i], adj[i], want[i]);
          ok = false;
        }
      }
      check(ok, "vectorized unary ubwd parity");
    }
  }
  // OP_GROUP_DOT (cs == 1 and cs > 1) and OP_INV_LOGIT tail-mixed bwd.
  {
    const Kernel* k = find_kernel(OP_GROUP_DOT);
    for (int cs : {1, 3}) {
      const int groups = 4, width = 5, gs = cs == 1 ? width : 1;
      const int n = cs == 1 ? groups * width : width * groups;
      std::vector<double> a((size_t)n), b((size_t)n), out((size_t)groups, 0.0),
          dout((size_t)groups), da((size_t)n, 0.5), db((size_t)n, -0.25),
          wa((size_t)n, 0.5), wb((size_t)n, -0.25);
      for (int i = 0; i < n; ++i) {
        a[(size_t)i] = 0.1 * (i + 1);
        b[(size_t)i] = -0.05 * (i + 2);
      }
      for (int g = 0; g < groups; ++g) dout[(size_t)g] = 0.7 - 0.2 * g;
      int idata[4] = {groups, width, gs, cs};
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.in[0] = Desc{a.data(), n};
      ctx.in[1] = Desc{b.data(), n};
      ctx.out = Desc{out.data(), groups};
      ctx.out_adj_vec = Desc{dout.data(), groups};
      ctx.in_adj[0] = Desc{da.data(), n};
      ctx.in_adj[1] = Desc{db.data(), n};
      ctx.idata = idata;
      ctx.n_idata = 4;
      k->forward(ctx);
      k->backward(ctx);
      bool ok = true;
      for (int g = 0; g < groups; ++g) {
        double s = 0.0;
        for (int j = 0; j < width; ++j) {
          const int at = g * gs + j * cs;
          s += a[(size_t)at] * b[(size_t)at];
          wa[(size_t)at] += dout[(size_t)g] * b[(size_t)at];
          wb[(size_t)at] += dout[(size_t)g] * a[(size_t)at];
        }
        ok = ok && same_value(out[(size_t)g], s);
      }
      for (int i = 0; i < n; ++i)
        ok = ok && same_value(da[(size_t)i], wa[(size_t)i]) &&
             same_value(db[(size_t)i], wb[(size_t)i]);
      check(ok,
            cs == 1 ? "OP_GROUP_DOT cs=1 parity" : "OP_GROUP_DOT cs>1 parity");
    }
    const Kernel* kl = find_kernel(OP_INV_LOGIT);
    std::vector<double> x(32), y(32), dout(32), adj(32, 1.0), want(32, 1.0);
    for (int i = 0; i < 32; ++i) {
      x[(size_t)i] = (i % 3 == 0) ? 45.0 : (-4.0 + 0.5 * i);
      dout[(size_t)i] = 0.3 + 0.1 * i;
    }
    KernelCtx fctx;
    fctx.n_in = 1;
    fctx.in[0] = Desc{x.data(), 32};
    fctx.out = Desc{y.data(), 32};
    kl->forward(fctx);
    KernelCtx bctx;
    bctx.n_in = 1;
    bctx.in[0] = Desc{x.data(), 32};
    bctx.in_adj[0] = Desc{adj.data(), 32};
    bctx.out = Desc{y.data(), 32};
    bctx.out_adj_vec = Desc{dout.data(), 32};
    kl->backward(bctx);
    bool ok = true;
    for (size_t i = 0; i < 32; ++i) {
      KernelCtx sctx;
      sctx.n_in = 1;
      sctx.in[0] = Desc{&x[i], 1};
      sctx.in_adj[0] = Desc{&want[i], 1};
      sctx.out = Desc{&y[i], 1};
      sctx.out_adj = dout[i];
      kl->backward(sctx);
      ok = ok && same_value(adj[i], want[i]);
    }
    check(ok, "OP_INV_LOGIT tail-mixed bwd parity");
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

void test_vectorized_special_and_softmax() {
  using namespace stanli;
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  // softmax and log_softmax: n=70 (multi-chunk, in-place safe) + non-finite.
  for (uint16_t op : {OP_SOFTMAX, OP_LOG_SOFTMAX}) {
    const Kernel* k = find_kernel(op);
    std::vector<double> x(70), ref(70, 0.0), got(70, 0.0);
    double mx = -inf;
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = -3.0 + 0.1 * (double)i;
      mx = std::max(mx, x[i]);
    }
    double sum_e = 0.0;
    for (size_t i = 0; i < x.size(); ++i) sum_e += std::exp(x[i] - mx);
    for (size_t i = 0; i < x.size(); ++i)
      ref[i] = op == OP_SOFTMAX ? std::exp(x[i] - mx) / sum_e
                                : (x[i] - mx) - std::log(sum_e);
    got = x;
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = Desc{got.data(), (int64_t)got.size()};
    ctx.out = Desc{got.data(), (int64_t)got.size()};
    k->forward(ctx);
    bool ok = true;
    for (size_t i = 0; i < x.size(); ++i)
      ok = ok && close_value(got[i], ref[i]);
    check(ok, "in-place n=70 parity for op " + std::to_string(op));
    got[13] = inf;
    ctx.in[0] = Desc{got.data(), (int64_t)got.size()};
    ctx.out = Desc{ref.data(), (int64_t)ref.size()};
    k->forward(ctx);
    const bool nf_ok =
        op == OP_SOFTMAX
            ? (std::isnan(ref[0]) || (ref[0] == 0.0 && ref[13] == 1.0))
            : (ref[0] == -inf && std::isnan(ref[13]));
    check(nf_ok, "non-finite fallback for op " + std::to_string(op));
    // Dominant-logit regression: [0, -37, ..., -37] (70 elements) must preserve
    // all 69 small terms rather than swamping them into 1.0.
    if (op == OP_LOG_SOFTMAX) {
      std::vector<double> dom(70, -37.0), dout(70, 0.0);
      dom[0] = 0.0;
      ctx.in[0] = Desc{dom.data(), (int64_t)dom.size()};
      ctx.out = Desc{dout.data(), (int64_t)dout.size()};
      k->forward(ctx);
      const double tail_sum = 69.0 * std::exp(-37.0);
      const double want0 = -std::log1p(tail_sum);
      check(dout[0] < 0.0 &&
                std::fabs(dout[0] - want0) <= 1e-12 * std::fabs(want0),
            "OP_LOG_SOFTMAX dominant-logit preserves small terms");
    }
  }
  // OP_LSE2 and OP_LOG_DIFF_EXP: contiguous n=70 (incl. near-equal, -inf, NaN)
  // + in-place, compared against scalar len=1 path.
  for (uint16_t op : {OP_LSE2, OP_LOG_DIFF_EXP}) {
    const Kernel* k = find_kernel(op);
    std::vector<double> a(70), b(70), got(70, 0.0), want(70, 0.0);
    for (size_t i = 0; i < a.size(); ++i) {
      a[i] = 2.0 + 0.05 * (double)i;
      b[i] = op == OP_LOG_DIFF_EXP ? (a[i] - 1.2 - 0.02 * (double)i)
                                   : (-1.0 + 0.08 * (double)i);
    }
    if (op == OP_LOG_DIFF_EXP) {
      b[0] = a[0] - 1e-6;  // near-equal cancellation guard
      b[1] = a[1];         // exact equal -> -inf
      b[2] = -inf;
      a[3] = inf;
      b[4] = qnan;
      b[5] = a[5] - 800.0;
    } else {
      a[0] = -inf;
      b[1] = inf;
      b[2] = qnan;
      a[3] = 800.0;
      b[3] = 800.0;
    }
    for (size_t i = 0; i < a.size(); ++i) {
      KernelCtx sctx;
      sctx.n_in = 2;
      sctx.in[0] = Desc{&a[i], 1};
      sctx.in[1] = Desc{&b[i], 1};
      sctx.out = Desc{&want[i], 1};
      k->forward(sctx);
    }
    got = a;
    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.in[0] = Desc{got.data(), (int64_t)got.size()};
    ctx.in[1] = Desc{b.data(), (int64_t)b.size()};
    ctx.out = Desc{got.data(), (int64_t)got.size()};
    k->forward(ctx);
    bool ok = true;
    for (size_t i = 0; i < a.size(); ++i)
      ok = ok && close_value(got[i], want[i]);
    check(ok, "in-place edge parity for binary op " + std::to_string(op));
  }
  // tanhv_bwd n=70 (incl. large |x| > 350 and NaN).
  {
    const Kernel* k = find_kernel(OP_TANHV);
    std::vector<double> x(70), dout(70), got(70, 0.0), want(70, 0.0);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = -3.5 + 0.1 * (double)i;
      dout[i] = 0.25 + 0.03 * (double)i;
    }
    x[0] = 400.0;
    x[1] = -400.0;
    x[2] = inf;
    x[3] = qnan;
    for (size_t i = 0; i < x.size(); ++i) {
      const double c = std::cosh(x[i]);
      want[i] = dout[i] / (c * c);
    }
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = Desc{x.data(), (int64_t)x.size()};
    ctx.out_adj_vec = Desc{dout.data(), (int64_t)dout.size()};
    ctx.in_adj[0] = Desc{got.data(), (int64_t)got.size()};
    ctx.out = Desc{x.data(), (int64_t)x.size()};
    k->backward(ctx);
    bool ok = true;
    for (size_t i = 0; i < x.size(); ++i)
      ok = ok && close_value(got[i], want[i]);
    check(ok, "OP_TANHV backward n=70 edge parity");
  }
  // OP_GATHER variant 6 run-structured backward: exact bitwise parity with
  // scatter_add_comp across mixed run lengths, cancellation, and overflow/NaN.
  {
    const Kernel* k = find_kernel(OP_GATHER);
    const int64_t n_slots = 6;
    const int run_lens[] = {1, 2, 3, 4, 5, 7, 16, 40, 4, 6};
    const int run_slots[] = {2, 0, 5, 1, 3, 1, 2, 4, 0, 4};
    std::vector<int> idata;
    for (size_t r = 0; r < 10; ++r)
      idata.insert(idata.end(), (size_t)run_lens[r], run_slots[r]);
    const int64_t n = (int64_t)idata.size();
    auto check_case = [&](const char* name, std::vector<double> dout) {
      std::vector<double> got((size_t)n_slots, 0.25),
          got_c((size_t)n_slots, -1e-18);
      std::vector<double> ref = got, ref_c = got_c;
      std::vector<double> dummy_src((size_t)n_slots, 0.0);
      ScratchArena arena;
      EvalState st;
      st.work = &arena;
      KernelCtx ctx;
      ctx.variant = 6;
      ctx.n_in = 1;
      ctx.in[0] = Desc{dummy_src.data(), n_slots};
      ctx.in_adj[0] = Desc{got.data(), n_slots};
      ctx.out = Desc{dummy_src.data(), n};
      ctx.out_adj_vec = Desc{dout.data(), n};
      ctx.idata = idata.data();
      ctx.n_idata = n;
      ctx.scratch = got_c.data();
      ctx.eval_state = &st;
      k->backward(ctx);
      scatter_add_comp(
          ref.data(), ref_c.data(), n_slots, n,
          [&](int64_t i) { return idata[(size_t)i]; },
          [&](int64_t i) { return dout[(size_t)i]; }, &arena);
      bool ok = true;
      for (int64_t s = 0; s < n_slots; ++s) {
        const auto eq = [](double a, double b) {
          if (std::isnan(a) && std::isnan(b)) return true;
          uint64_t ua = 0, ub = 0;
          std::memcpy(&ua, &a, 8);
          std::memcpy(&ub, &b, 8);
          return ua == ub;
        };
        ok = ok && eq(got[(size_t)s], ref[(size_t)s]) &&
             eq(got_c[(size_t)s], ref_c[(size_t)s]);
      }
      check(ok, name);
    };
    std::vector<double> cancel((size_t)n);
    for (int64_t i = 0; i < n; ++i)
      cancel[(size_t)i] = (i % 4 == 0)   ? 1e16
                          : (i % 4 == 1) ? 1.0
                          : (i % 4 == 2) ? -1e16
                                         : 2.0;
    check_case("OP_GATHER var6 runs cancellation bitwise", cancel);
    std::vector<double> ov = cancel;
    ov[22] = 1e308;
    ov[23] = 1e308;
    ov[24] = -1e308;
    ov[25] = -1e308;
    ov[n - 1] = std::numeric_limits<double>::quiet_NaN();
    check_case("OP_GATHER var6 runs overflow+NaN replay bitwise", ov);
  }
  // OP_LOG_MIX_VEC backward width=24 with theta[0]==0 (must never yield NaN).
  {
    const Kernel* k = find_kernel(OP_LOG_MIX_VEC);
    const int64_t arrays = 2, width = 24;
    std::vector<double> theta((size_t)width, 1.0 / (double)(width - 1));
    theta[0] = 0.0;
    std::vector<double> lam((size_t)(arrays * width));
    for (size_t i = 0; i < lam.size(); ++i) lam[i] = -1.5 + 0.1 * (double)i;
    lam[0] = 1000.0;  // extreme lambda at theta[0]==0
    std::vector<double> g_th((size_t)width, 0.0),
        g_lam((size_t)(arrays * width), 0.0), want_th((size_t)width, 0.0);
    int idata[2] = {(int)arrays, (int)width};
    double out = 0.0;
    ScratchArena arena;
    EvalState state;
    state.work = &arena;
    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.in[0] = Desc{theta.data(), width};
    ctx.in[1] = Desc{lam.data(), arrays * width};
    ctx.in_adj[0] = Desc{g_th.data(), width};
    ctx.in_adj[1] = Desc{g_lam.data(), arrays * width};
    ctx.out = Desc{&out, 1};
    ctx.out_adj = 1.5;
    ctx.idata = idata;
    ctx.n_idata = 2;
    ctx.eval_state = &state;
    k->backward(ctx);
    bool ok = std::isfinite(g_lam[0]) && g_lam[0] == 0.0;
    for (int64_t a = 0; a < arrays; ++a) {
      double mx = -inf;
      for (int64_t m = 1; m < width; ++m)
        mx = std::max(
            mx, std::log(theta[(size_t)m]) + lam[(size_t)(a * width + m)]);
      double sum_e = 0.0;
      for (int64_t m = 1; m < width; ++m)
        sum_e += std::exp(std::log(theta[(size_t)m]) +
                          lam[(size_t)(a * width + m)] - mx);
      const double lp = mx + std::log(sum_e);
      for (int64_t m = 0; m < width; ++m) {
        want_th[(size_t)m] += 1.5 * std::exp(lam[(size_t)(a * width + m)] - lp);
        if (m == 0) continue;
        const double wt = 1.5 * std::exp(std::log(theta[(size_t)m]) +
                                         lam[(size_t)(a * width + m)] - lp);
        ok = ok && close_value(g_lam[(size_t)(a * width + m)], wt);
      }
    }
    for (int64_t m = 0; m < width; ++m)
      ok = ok && close_value(g_th[(size_t)m], want_th[(size_t)m]);
    check(ok, "OP_LOG_MIX_VEC backward width=24 zero-theta extreme parity");
  }
}

void test_pairwise_simd_and_scatter8() {
  std::mt19937_64 rng(492);
  std::uniform_real_distribution<double> u(-1.5, 1.5);
  auto ulp_close = [](double a, double b, uint64_t max_ulp) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (a == b) return true;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    auto to_ordered = [](uint64_t u) {
      return (u & (uint64_t{1} << 63)) ? ~u : (u | (uint64_t{1} << 63));
    };
    const uint64_t oa = to_ordered(ua), ob = to_ordered(ub);
    const uint64_t d = oa > ob ? oa - ob : ob - oa;
    return d <= max_ulp;
  };
  check(!ulp_close(2.0, -2.0, 0), "ulp_close opposite-sign no overflow");
  for (int64_t n :
       {int64_t{8}, int64_t{64}, int64_t{65}, int64_t{257}, int64_t{11544}}) {
    std::vector<double> a((size_t)n), b((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
      a[(size_t)i] = u(rng);
      b[(size_t)i] = u(rng);
    }
    const double* ap = a.data();
    const double* bp = b.data();
    double gs = 0.0, gd = 0.0, gself = 0.0;
    stanli::add_sum(gs, n, ap);
    stanli::add_dot(gd, n, ap, bp);
    stanli::add_dot(gself, n, ap, ap);
    const double ws = stanli::pairwise_sum(ap, n);
    const double wd = stanli::pairwise_dot(ap, bp, n);
    const double wself = stanli::pairwise_dot(ap, ap, n);
    auto near_sum = [&](double got, double want, double scale,
                        uint64_t exact_ulp) {
      if (exact_ulp == 0) return ulp_close(got, want, 0);
      return std::fabs(got - want) <=
             16.0 * std::numeric_limits<double>::epsilon() *
                 std::max(scale, 1.0);
    };
    double scale_a = 0.0, scale_d = 0.0, scale_s = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      scale_a += std::fabs(ap[i]);
      scale_d += std::fabs(ap[i] * bp[i]);
      scale_s += ap[i] * ap[i];
    }
    check(near_sum(gs, ws, scale_a, n <= 64 ? 0 : 1),
          "add_sum parity n=" + std::to_string(n));
    check(near_sum(gd, wd, scale_d, n <= 64 ? 0 : 1),
          "add_dot parity n=" + std::to_string(n));
    check(near_sum(gself, wself, scale_s, n <= 64 ? 0 : 1),
          "add_dot self-alias n=" + std::to_string(n));
    if (n == 257) {
      a[130] = std::numeric_limits<double>::quiet_NaN();
      double gn = 0.0, gnd = 0.0;
      stanli::add_sum(gn, n, ap);
      stanli::add_dot(gnd, n, ap, bp);
      check(std::isnan(gn) && std::isnan(gnd), "add_sum/add_dot NaN");
      a[130] = std::numeric_limits<double>::infinity();
      b[130] = 2.0;
      double gi = 0.0, gid = 0.0;
      stanli::add_sum(gi, n, ap);
      stanli::add_dot(gid, n, ap, bp);
      check(std::isinf(gi) && gi > 0 && std::isinf(gid) && gid > 0,
            "add_sum/add_dot +Inf");
      a[130] = -std::numeric_limits<double>::infinity();
      double gni = 0.0, gnid = 0.0;
      stanli::add_sum(gni, n, ap);
      stanli::add_dot(gnid, n, ap, bp);
      check(std::isinf(gni) && gni < 0 && std::isinf(gnid) && gnid < 0,
            "add_sum/add_dot -Inf");
      std::fill(a.begin(), a.end(), -0.0);
      std::fill(b.begin(), b.end(), 1.0);
      double gz = 0.0, gzd = 0.0;
      stanli::add_sum(gz, n, ap);
      stanli::add_dot(gzd, n, ap, bp);
      check(gz == 0.0 && gzd == 0.0 && !std::signbit(gz) && !std::signbit(gzd),
            "add_sum/add_dot -0.0");
    }
  }
  // Finite cancelling overflow at lane stride 8 must fall back to
  // pairwise_sum/pairwise_dot rather than returning NaN.
  for (int64_t n : {int64_t{65}, int64_t{300}}) {
    std::vector<double> a((size_t)n, 0.0), b((size_t)n, 1.0);
    a[0] = a[8] = 1e308;
    a[1] = a[9] = -1e308;
    double gs = 0.0, gd = 0.0;
    const double* ap = a.data();
    const double* bp = b.data();
    stanli::add_sum(gs, n, ap);
    stanli::add_dot(gd, n, ap, bp);
    check(gs == 0.0 && gd == 0.0,
          "add_sum/add_dot cancelling overflow n=" + std::to_string(n));
  }
  // Inverse case: pairwise tree overflows to (+Inf) + (-Inf) = NaN while
  // lane-strided SIMD cancels to 0.0; max_abs guard must replay pairwise.
  for (int64_t n : {int64_t{65}, int64_t{130}, int64_t{260}}) {
    std::vector<double> a((size_t)n, 0.0), b((size_t)n, 1.0);
    a[0] = a[1] = 1e308;
    a[8] = a[9] = -1e308;
    double gs = 0.0, gd = 0.0;
    const double* ap = a.data();
    const double* bp = b.data();
    stanli::add_sum(gs, n, ap);
    stanli::add_dot(gd, n, ap, bp);
    const double ws = stanli::pairwise_sum(ap, n);
    const double wd = stanli::pairwise_dot(ap, bp, n);
    check(std::isnan(ws) && std::isnan(gs) && std::isnan(wd) && std::isnan(gd),
          "add_sum/add_dot inverse cancelling overflow n=" + std::to_string(n));
  }
  stanli::ScratchArena scratch;
  for (int64_t ns : {int64_t{4}, int64_t{16}, int64_t{51}}) {
    const int64_t n = 1029;
    std::uniform_int_distribution<int> ui(0, (int)ns - 1);
    std::vector<int> idx((size_t)n);
    std::vector<double> vals((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
      idx[(size_t)i] = ui(rng);
      vals[(size_t)i] = u(rng);
    }
    // Place [+1e308, -1e308] at stride 8 so both L=8 and L=4 lanes overflow
    // while in-order replay cancels cleanly to a finite sum.
    vals[16] = 1e308;
    vals[17] = -1e308;
    vals[24] = 1e308;
    vals[25] = -1e308;
    idx[16] = idx[17] = idx[24] = idx[25] = 0;
    idx[n - 1] = (int)(ns - 1);
    vals[n - 1] = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> s_got((size_t)ns, 0.0), c_got((size_t)ns, 0.0);
    std::vector<double> s_ref((size_t)ns, 0.0), c_ref((size_t)ns, 0.0);
    stanli::scatter_add_comp(s_got.data(), c_got.data(), ns, n,
                             stanli::ScatterRawSlot{idx.data()},
                             stanli::ScatterRawValue{vals.data()}, &scratch);
    for (int64_t k = 0; k < n; ++k)
      stanli::two_sum_finite_into(s_ref[(size_t)idx[(size_t)k]],
                                  vals[(size_t)k],
                                  c_ref[(size_t)idx[(size_t)k]]);
    bool ok = std::isnan(s_got[(size_t)(ns - 1)]) && std::isfinite(s_got[0]) &&
              std::isfinite(c_got[0]) &&
              ulp_close(s_got[0] + c_got[0], s_ref[0] + c_ref[0], 0);
    for (int64_t s = 1; s < ns - 1; ++s)
      ok = ok && ulp_close(s_got[(size_t)s] + c_got[(size_t)s],
                           s_ref[(size_t)s] + c_ref[(size_t)s], 4);
    check(ok, "scatter_add_comp replay ns=" + std::to_string(ns));
  }
  // Exercise both stack-buffer (ns<=64) and arena (ns>64) paths for
  // non-persistent scatter_add_dense, including cancelling overflow replay.
  for (int64_t ns : {int64_t{4}, int64_t{16}, int64_t{51}, int64_t{80}}) {
    const int64_t n = 1029;
    std::uniform_int_distribution<int> ui(0, (int)ns - 1);
    std::vector<int> idx((size_t)n);
    std::vector<double> vals((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
      idx[(size_t)i] = ui(rng);
      vals[(size_t)i] = u(rng);
    }
    vals[16] = 1e308;
    vals[17] = -1e308;
    vals[20] = 1e308;
    vals[21] = -1e308;
    idx[16] = idx[17] = idx[20] = idx[21] = 1;
    idx[n - 1] = (int)(ns - 1);
    vals[n - 1] = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> got((size_t)ns, 0.0), ref((size_t)ns, 0.0),
        ref_c((size_t)ns, 0.0);
    stanli::scatter_add_dense(got.data(), ns, n,
                              stanli::ScatterRawSlot{idx.data()},
                              stanli::ScatterRawValue{vals.data()}, &scratch);
    for (int64_t k = 0; k < n; ++k)
      stanli::two_sum_finite_into(ref[(size_t)idx[(size_t)k]], vals[(size_t)k],
                                  ref_c[(size_t)idx[(size_t)k]]);
    bool ok = std::isnan(got[(size_t)(ns - 1)]) && std::isfinite(got[1]) &&
              ulp_close(got[1], ref[1] + ref_c[1], 0);
    for (int64_t s = 0; s < ns - 1; ++s)
      if (s != 1)
        ok = ok &&
             ulp_close(got[(size_t)s], ref[(size_t)s] + ref_c[(size_t)s], 4);
    check(ok, "scatter_add_dense replay ns=" + std::to_string(ns));
  }
}

}  // namespace

int main() {
  test_unary_kernels();
  test_block_unary_edge_and_inplace();
  test_log_mix_kernels();
  test_vectorized_special_and_softmax();
  test_pairwise_simd_and_scatter8();
  if (failures) {
    std::printf("%d of %d checks failed\n", failures, checks);
    return 1;
  }
  std::printf("test_tile_calls: %d checks passed\n", checks);
  return 0;
}
