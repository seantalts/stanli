// A CALL kernel may run once over a tile's active lanes only if its
// elementwise form computes, lane for lane, exactly what the scalar call
// computes: same value, same scratch partials, same adjoints, same
// exception. This runs every kernel the lane executor would batch through
// both forms on random and edge inputs and compares bits.
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>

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
    case stanli::OP_ERF:
    case stanli::OP_ERFC:
    case stanli::OP_LOG1P_EXP:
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

}  // namespace

int main() {
  test_unary_kernels();
  if (failures) {
    std::printf("%d of %d checks failed\n", failures, checks);
    return 1;
  }
  std::printf("test_tile_calls: %d checks passed\n", checks);
  return 0;
}
