// The Stan standard-library densities (runtime/stdlib): the emitted kernel
// against Stan Math, per argument shape, activity mask, propto, the
// elementwise mode, the support and the argument checks.
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace stanli;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}
bool close(double a, double b, double rtol) {
  if (a == b) return true;
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  return std::fabs(a - b) <= rtol * std::max({1.0, std::fabs(a), std::fabs(b)});
}

struct Call {
  double lp = 0;
  std::vector<std::vector<double>> grad;  // per argument
  std::vector<double> elt;                // elementwise values
  std::string error;
};

// The registered kernel of `opcode` over arguments `in`, with the variant's
// activity mask, propto and elementwise bits, then its pullback with seed 1.
Call run_kernel(uint16_t opcode, const std::vector<std::vector<double>>& in,
                DensityMode mode) {
  Call c;
  std::vector<int64_t> lens;
  int64_t N = 1;
  for (const auto& v : in) {
    lens.push_back((int64_t)v.size());
    N = std::max<int64_t>(N, (int64_t)v.size());
  }
  ir::KernelSite site;
  const int64_t out_len = mode.elementwise ? N : 1;
  if (!ir::bind_kernel_site(opcode, mode.byte(), lens, out_len, {}, nullptr,
                            &site)) {
    c.error = "no kernel";
    return c;
  }
  KernelCtx ctx;
  ctx.n_in = (int)in.size();
  for (size_t k = 0; k < in.size(); ++k)
    ctx.in[k] = {const_cast<double*>(in[k].data()), lens[k]};
  std::vector<double> out((size_t)out_len),
      scratch((size_t)std::max<int64_t>(1, mode.elementwise
                                               ? ((int64_t)in.size() + 1) * N
                                               : site.scratch_len));
  ctx.out = {out.data(), out_len};
  ctx.variant = mode.byte();
  ctx.scratch = scratch.data();
  try {
    site.forward(ctx);
  } catch (const std::exception& e) {
    c.error = e.what();
    return c;
  }
  c.grad.resize(in.size());
  for (size_t k = 0; k < in.size(); ++k) {
    c.grad[k].assign(in[k].size(), 0.0);
    ctx.in_adj[k] = {mode.is_active((int)k) ? c.grad[k].data() : nullptr,
                     lens[k]};
  }
  std::vector<double> seeds((size_t)out_len, 1.0);
  ctx.out_adj = 1.0;
  ctx.out_adj_vec = {seeds.data(), out_len};
  site.backward(ctx);
  c.lp = mode.elementwise ? 0.0 : out[0];
  c.elt = out;
  return c;
}

using In = std::vector<std::vector<double>>;

// Stan Math's density R::f over arguments `in`, the active ones as vars,
// a length-1 argument as a scalar (as the lowering passes it), the others
// as Eigen vectors.
template <class R>
Call stan_call(const In& in, unsigned active, bool propto) {
  using stan::math::var;
  Call c;
  std::vector<std::vector<var>> vars(in.size());
  for (size_t k = 0; k < in.size(); ++k)
    for (double x : in[k]) vars[k].push_back(var(x));
  try {
    var lp;
    const auto as = [&](size_t k, auto tag) {
      using T = decltype(tag);
      Eigen::Matrix<T, -1, 1> v((Eigen::Index)in[k].size());
      for (size_t i = 0; i < in[k].size(); ++i) {
        if constexpr (std::is_same_v<T, var>)
          v((Eigen::Index)i) = vars[k][i];
        else
          v((Eigen::Index)i) = in[k][i];
      }
      return v;
    };
    const auto pick = [&](size_t k, auto&& f) {
      const bool act = (active >> k) & 1, one = in[k].size() == 1;
      if (act && one)
        f(vars[k][0]);
      else if (act)
        f(as(k, var()));
      else if (one)
        f(in[k][0]);
      else
        f(as(k, 0.0));
    };
    const auto go = [&](const auto&... a) {
      lp = var(0.0) +
           (propto ? R::template f<true>(a...) : R::template f<false>(a...));
    };
    if constexpr (R::K == 3) {
      pick(0, [&](const auto& a) {
        pick(1, [&](const auto& b) {
          pick(2, [&](const auto& c2) { go(a, b, c2); });
        });
      });
    } else {
      pick(0, [&](const auto& a) {
        pick(1, [&](const auto& b) {
          pick(2, [&](const auto& c2) {
            pick(3, [&](const auto& d) { go(a, b, c2, d); });
          });
        });
      });
    }
    lp.grad();
    c.lp = lp.val();
    c.grad.resize(in.size());
    for (size_t k = 0; k < in.size(); ++k)
      for (size_t i = 0; i < in[k].size(); ++i)
        c.grad[k].push_back(((active >> k) & 1) ? vars[k][i].adj() : 0.0);
  } catch (const std::exception& e) {
    c.error = e.what();
  }
  stan::math::recover_memory();
  return c;
}

// The families: Stan Math's function, the range of each argument's valid
// values, invalid calls (each fails one check, scalar and vector) and,
// with a support, a call with an element outside it.
struct Weibull {
  static constexpr const char* kName = "weibull";
  static constexpr uint16_t kOp = OP_WEIBULL_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::weibull_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {0.3, 0.3, 0.3}, hi[K] = {3.0, 3.0, 3.0};
  static In tail() { return {}; }
  static In outside() { return {{1.0, -0.5}, {1.5}, {2.0}}; }
  static std::vector<In> bad() {
    return {{{1.0, INFINITY}, {1.5}, {2.0}},
            {{1.0}, {-1.5}, {2.0}},
            {{1.0}, {1.5}, {0.0, 1.0}},
            {{NAN}, {1.5}, {2.0}},
            {{1.0}, {1.5, INFINITY}, {2.0}}};
  }
};
struct ExpModNormal {
  static constexpr const char* kName = "exp_mod_normal";
  static constexpr uint16_t kOp = OP_EXP_MOD_NORMAL_LPDF;
  static constexpr int K = 4;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::exp_mod_normal_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {-2.0, -1.0, 0.3, 0.3},
                          hi[K] = {2.0, 1.0, 2.0, 3.0};
  static In tail() {
    return {{0.15352419913494356},
            {6.0},
            {0.15352419913494356},
            {0.80664864657091406}};
  }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, NAN}, {0.5}, {1.0}, {1.0}},
            {{1.0}, {INFINITY}, {1.0}, {1.0}},
            {{1.0}, {0.5}, {1.0, -1.0}, {1.0}},
            {{1.0}, {0.5}, {1.0}, {INFINITY}},
            {{1.0}, {0.5}, {1.0}, {0.0, 1.0}}};
  }
};
struct SkewNormal {
  static constexpr const char* kName = "skew_normal";
  static constexpr uint16_t kOp = OP_SKEW_NORMAL_LPDF;
  static constexpr int K = 4;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::skew_normal_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {-2.0, -1.0, 0.3, -2.0},
                          hi[K] = {2.0, 1.0, 2.0, 2.0};
  static In tail() { return {{0.0}, {1.0}, {1.0}, {38.0}}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, NAN}, {0.5}, {1.0}, {1.0}},
            {{1.0}, {-INFINITY}, {1.0}, {1.0}},
            {{1.0}, {0.5}, {0.0}, {1.0}},
            {{1.0}, {0.5}, {1.0}, {1.0, NAN}},
            {{1.0}, {0.5}, {-1.0}, {INFINITY}}};
  }
};
struct SkewDoubleExponential {
  static constexpr const char* kName = "skew_double_exponential";
  static constexpr uint16_t kOp = OP_SKEW_DOUBLE_EXPONENTIAL_LPDF;
  static constexpr int K = 4;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::skew_double_exponential_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {-2.0, -1.0, 0.3, 0.05},
                          hi[K] = {2.0, 1.0, 2.0, 0.95};
  static In tail() { return {}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, NAN}, {0.5}, {1.0}, {0.5}},
            {{1.0}, {INFINITY}, {1.0}, {0.5}},
            {{1.0}, {0.5}, {1.0, 0.0}, {0.5}},
            {{1.0}, {0.5}, {1.0}, {1.5}},
            {{1.0}, {0.5}, {1.0}, {0.5, -0.1}}};
  }
};
struct ParetoType2 {
  static constexpr const char* kName = "pareto_type_2";
  static constexpr uint16_t kOp = OP_PARETO_TYPE_2_LPDF;
  static constexpr int K = 4;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::pareto_type_2_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {1.6, -1.0, 0.3, 0.3},
                          hi[K] = {4.0, 1.5, 2.0, 3.0};
  static In tail() { return {}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, 0.5}, {0.75}, {1.0}, {1.0}},
            {{0.5}, {0.75, 0.25}, {1.0}, {1.0}},
            {{1.0, 0.5}, {0.75, 0.25}, {1.0}, {1.0}},
            {{1.0}, {0.5}, {0.0}, {1.0}},
            {{1.0}, {0.5}, {1.0}, {1.0, INFINITY}}};
  }
};
struct InvGamma {
  static constexpr const char* kName = "inv_gamma";
  static constexpr uint16_t kOp = OP_INV_GAMMA_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::inv_gamma_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {0.3, 0.3, 0.3}, hi[K] = {3.0, 3.0, 3.0};
  static In tail() { return {}; }
  static In outside() { return {{1.0, 0.0}, {1.5}, {2.0}}; }
  static std::vector<In> bad() {
    return {{{1.0, NAN}, {1.5}, {2.0}},
            {{1.0}, {0.0}, {2.0}},
            {{1.0}, {1.5}, {2.0, INFINITY}},
            {{-1.0}, {1.5, -1.0}, {2.0}}};
  }
};

std::string show(const Call& c) {
  return c.error.empty() ? "lp " + std::to_string(c.lp) : "'" + c.error + "'";
}

// The kernel equals Stan Math in value, error and gradient.
bool same_call(const Call& got, const Call& want, unsigned active) {
  if (got.error != want.error) return false;
  if (!got.error.empty()) return true;
  if (!close(got.lp, want.lp, 1e-13)) return false;
  for (size_t k = 0; k < want.grad.size(); ++k)
    if ((active >> k) & 1)
      for (size_t i = 0; i < want.grad[k].size(); ++i)
        if (!close(got.grad[k][i], want.grad[k][i], 1e-12)) return false;
  return true;
}

template <class R>
void test_family() {
  constexpr int K = R::K;
  const std::string name = R::kName;
  std::mt19937_64 rng(7);
  // 37 elements: one partial block of a summed call; 150: two full blocks
  // and a partial one.
  for (const int n : {37, 150})
    for (int shape = 0; shape < (1 << K); ++shape) {
      In in(K);
      for (int k = 0; k < K; ++k) {
        std::uniform_real_distribution<double> u(R::lo[k], R::hi[k]);
        in[(size_t)k].resize((shape >> k) & 1 ? (size_t)n : 1);
        for (double& x : in[(size_t)k]) x = u(rng);
      }
      for (unsigned active = 0; active < (1u << K); ++active)
        for (bool propto : {false, true}) {
          const std::string tag = name + " n " + std::to_string(n) + " shape " +
                                  std::to_string(shape) + " active " +
                                  std::to_string(active) +
                                  (propto ? " propto" : "");
          DensityMode mode{(uint8_t)active, false, propto};
          const Call got = run_kernel(R::kOp, in, mode);
          const Call want = stan_call<R>(in, active, propto);
          check(got.error.empty() && want.error.empty(), tag + " runs");
          check(same_call(got, want, active),
                tag + ": " + show(got) + " want " + show(want));
          // Elementwise: element i is the scalar density at element i.
          if (propto || shape == 0) continue;
          mode.elementwise = true;
          const Call elt = run_kernel(R::kOp, in, mode);
          for (int i = 0; i < n; ++i) {
            In one(K);
            for (int k = 0; k < K; ++k)
              one[(size_t)k] = {
                  in[(size_t)k][in[(size_t)k].size() == 1 ? 0 : i]};
            const Call w = stan_call<R>(one, active, false);
            check(close(elt.elt[(size_t)i], w.lp, 1e-13),
                  tag + " elementwise " + std::to_string(i));
          }
        }
    }
  // Outside the support: -inf and no gradient.
  const In out = R::outside();
  if (!out.empty()) {
    const unsigned all = (1u << K) - 1;
    const Call got =
        run_kernel(R::kOp, out, DensityMode{(uint8_t)all, false, false});
    check(got.lp == -INFINITY, name + " outside the support is -inf");
    for (int k = 1; k < K; ++k)
      check(got.grad[(size_t)k][0] == 0.0,
            name + " outside the support has no gradient");
  }
  // Far in a tail, where an intermediate such as erfc(z) is subnormal:
  // every partial that Stan Math gives finite is finite.
  const In tail = R::tail();
  if (!tail.empty()) {
    const unsigned all = (1u << K) - 1;
    const Call got =
        run_kernel(R::kOp, tail, DensityMode{(uint8_t)all, false, false});
    const Call want = stan_call<R>(tail, all, false);
    check(got.error.empty() && want.error.empty(), name + " tail runs");
    for (int k = 0; k < K && got.error.empty(); ++k)
      check(!std::isfinite(want.grad[(size_t)k][0]) ||
                std::isfinite(got.grad[(size_t)k][0]),
            name + " tail partial " + std::to_string(k) + ": " +
                std::to_string(got.grad[(size_t)k][0]) + " want " +
                std::to_string(want.grad[(size_t)k][0]));
  }
  // Invalid arguments: Stan Math's error, with every activity and propto,
  // which decide whether Stan Math checks before returning 0; and with an
  // empty argument, which some families return 0 for before checking.
  std::vector<In> cases = R::bad();
  if (!out.empty()) cases.push_back(out);
  for (size_t b = 0; b < cases.size(); ++b)
    for (unsigned active : {0u, 1u, (1u << K) - 1})
      for (bool propto : {false, true})
        for (bool empty : {false, true}) {
          In in = cases[b];
          if (empty) {
            // An empty first argument, the others as scalars (their last
            // element, where the invalid values mostly are).
            in[0].clear();
            for (size_t k = 1; k < in.size(); ++k) in[k] = {in[k].back()};
          }
          const std::string tag = name + " case " + std::to_string(b) +
                                  " active " + std::to_string(active) +
                                  (propto ? " propto" : "") +
                                  (empty ? " empty" : "");
          const Call got = run_kernel(
              R::kOp, in, DensityMode{(uint8_t)active, false, propto});
          const Call want = stan_call<R>(in, active, propto);
          check(same_call(got, want, active),
                tag + ": " + show(got) + " want " + show(want));
        }
}
}  // namespace

int main() {
  test_family<Weibull>();
  test_family<ExpModNormal>();
  test_family<SkewNormal>();
  test_family<SkewDoubleExponential>();
  test_family<ParetoType2>();
  test_family<InvGamma>();
  if (failures) {
    std::printf("test_stdlib_density: %d failures\n", failures);
    return 1;
  }
  std::printf("test_stdlib_density OK\n");
  return 0;
}
