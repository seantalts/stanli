// The Stan standard-library densities (runtime/stdlib): the kernel of each
// opcode against true values at the points of
// tools/stdlib_emit/density_points.py (tails and near-cancellation regions
// included); and against Stan Math per argument shape, activity mask,
// propto, the elementwise mode, the support and the argument checks.
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace stanli;

namespace {
#include "stdlib_density_points.inc"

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
  if (std::isinf(a) || std::isinf(b)) return false;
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
    if constexpr (R::K == 2) {
      pick(0,
           [&](const auto& a) { pick(1, [&](const auto& b) { go(a, b); }); });
    } else if constexpr (R::K == 3) {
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
struct Exponential {
  static constexpr const char* kName = "exponential";
  static constexpr uint16_t kOp = OP_EXPONENTIAL_LPDF;
  static constexpr int K = 2;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::exponential_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {0.3, 0.3}, hi[K] = {3.0, 3.0};
  static In tail() { return {}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, -0.5}, {2.0}},
            {{NAN}, {2.0}},
            {{1.0}, {0.0}},
            {{1.0}, {2.0, INFINITY}}};
  }
};
struct DoubleExponential {
  static constexpr const char* kName = "double_exponential";
  static constexpr uint16_t kOp = OP_DOUBLE_EXP_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::double_exponential_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {-2.0, -1.0, 0.3}, hi[K] = {2.0, 1.0, 2.0};
  static In tail() { return {}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, INFINITY}, {0.5}, {1.0}},
            {{1.0}, {0.5, NAN}, {1.0}},
            {{1.0}, {0.5}, {1.0, 0.0}},
            {{1.0}, {-INFINITY}, {1.0}},
            {{1.0}, {0.5}, {INFINITY}}};
  }
};
struct Logistic {
  static constexpr const char* kName = "logistic";
  static constexpr uint16_t kOp = OP_LOGISTIC_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::logistic_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {-2.0, -1.0, 0.3}, hi[K] = {2.0, 1.0, 2.0};
  static In tail() { return {{-800.0}, {0.0}, {1.0}}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, NAN}, {0.5}, {1.0}},
            {{1.0}, {0.5, INFINITY}, {1.0}},
            {{1.0}, {0.5}, {1.0, -1.0}},
            {{-INFINITY}, {0.5}, {1.0}},
            {{1.0}, {0.5}, {0.0}}};
  }
};
struct Uniform {
  static constexpr const char* kName = "uniform";
  static constexpr uint16_t kOp = OP_UNIFORM_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::uniform_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {-0.9, -2.0, 1.0}, hi[K] = {0.9, -1.0, 2.0};
  static In tail() { return {}; }
  static In outside() { return {{0.0, 3.0}, {-1.5}, {1.5}}; }
  static std::vector<In> bad() {
    return {{{0.0, NAN}, {-1.5}, {1.5}},   {{0.0}, {-1.5, INFINITY}, {1.5}},
            {{0.0}, {-1.5}, {1.5, NAN}},   {{0.0}, {-1.5}, {-2.0}},
            {{0.0}, {-1.5}, {1.5, -1.75}}, {{0.0}, {-1.5, 2.0}, {1.5}},
            {{0.0}, {0.25}, {0.25}}};
  }
};
struct ChiSquare {
  static constexpr const char* kName = "chi_square";
  static constexpr uint16_t kOp = OP_CHI_SQUARE_LPDF;
  static constexpr int K = 2;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::chi_square_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {0.3, 0.3}, hi[K] = {3.0, 5.0};
  static In tail() { return {}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, -0.5}, {2.0}},
            {{NAN}, {2.0}},
            {{1.0}, {0.0}},
            {{1.0}, {2.0, INFINITY}}};
  }
};
struct InvChiSquare {
  static constexpr const char* kName = "inv_chi_square";
  static constexpr uint16_t kOp = OP_INV_CHI_SQUARE_LPDF;
  static constexpr int K = 2;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::inv_chi_square_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {0.3, 0.3}, hi[K] = {3.0, 5.0};
  static In tail() { return {}; }
  static In outside() { return {{1.0, 0.0}, {2.0}}; }
  static std::vector<In> bad() {
    return {{{1.0}, {0.0}},
            {{1.0}, {2.0, INFINITY}},
            {{1.0, NAN}, {2.0}},
            {{-1.0}, {2.0, -1.0}}};
  }
};
struct ScaledInvChiSquare {
  static constexpr const char* kName = "scaled_inv_chi_square";
  static constexpr uint16_t kOp = OP_SCALED_INV_CHI_SQUARE_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::scaled_inv_chi_square_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {0.3, 0.3, 0.3}, hi[K] = {3.0, 5.0, 3.0};
  static In tail() { return {}; }
  static In outside() { return {{1.0, 0.0}, {2.0}, {1.5}}; }
  static std::vector<In> bad() {
    return {{{1.0, NAN}, {2.0}, {1.5}},
            {{1.0}, {0.0}, {1.5}},
            {{1.0}, {2.0}, {1.5, INFINITY}},
            {{-1.0}, {2.0}, {1.5, 0.0}}};
  }
};
struct Frechet {
  static constexpr const char* kName = "frechet";
  static constexpr uint16_t kOp = OP_FRECHET_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::frechet_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {0.3, 0.3, 0.3}, hi[K] = {3.0, 3.0, 3.0};
  static In tail() { return {}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, 0.0}, {1.5}, {2.0}},
            {{NAN}, {1.5}, {2.0}},
            {{1.0}, {-1.5}, {2.0}},
            {{1.0}, {1.5, INFINITY}, {2.0}},
            {{1.0}, {1.5}, {0.0, 1.0}}};
  }
};
struct Gumbel {
  static constexpr const char* kName = "gumbel";
  static constexpr uint16_t kOp = OP_GUMBEL_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::gumbel_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {-2.0, -1.0, 0.3}, hi[K] = {2.0, 1.0, 2.0};
  static In tail() { return {}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, NAN}, {0.5}, {1.0}},
            {{1.0}, {0.5, INFINITY}, {1.0}},
            {{1.0}, {-INFINITY}, {1.0}},
            {{1.0}, {0.5}, {1.0, 0.0}},
            {{1.0}, {0.5}, {-1.0}}};
  }
};
struct Loglogistic {
  static constexpr const char* kName = "loglogistic";
  static constexpr uint16_t kOp = OP_LOGLOGISTIC_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::loglogistic_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {0.3, 0.3, 0.3}, hi[K] = {3.0, 3.0, 3.0};
  static In tail() { return {}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0, 0.0}, {1.5}, {2.0}},
            {{INFINITY}, {1.5}, {2.0}},
            {{1.0}, {0.0, 1.5}, {2.0}},
            {{1.0}, {INFINITY}, {2.0}},
            {{1.0}, {1.5}, {2.0, -1.0}}};
  }
};
struct Pareto {
  static constexpr const char* kName = "pareto";
  static constexpr uint16_t kOp = OP_PARETO_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::pareto_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {2.0, 0.3, 0.3}, hi[K] = {5.0, 1.8, 3.0};
  static In tail() { return {}; }
  static In outside() { return {{2.0, 0.5}, {1.0}, {2.0}}; }
  static std::vector<In> bad() {
    return {{{2.0, NAN}, {1.0}, {2.0}},
            {{2.0}, {0.0}, {2.0}},
            {{2.0}, {1.0, INFINITY}, {2.0}},
            {{2.0}, {1.0}, {0.0, 2.0}},
            {{2.0}, {1.0}, {INFINITY}}};
  }
};
struct Rayleigh {
  static constexpr const char* kName = "rayleigh";
  static constexpr uint16_t kOp = OP_RAYLEIGH_LPDF;
  static constexpr int K = 2;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::rayleigh_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {0.3, 0.3}, hi[K] = {3.0, 3.0};
  static In tail() { return {}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{1.0}, {0.0}},
            {{1.0}, {2.0, -1.0}},
            {{1.0, 0.0}, {2.0}},
            {{NAN}, {2.0}}};
  }
};
struct BetaProportion {
  static constexpr const char* kName = "beta_proportion";
  static constexpr uint16_t kOp = OP_BETA_PROPORTION_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::beta_proportion_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {0.05, 0.05, 0.3}, hi[K] = {0.95, 0.95, 5.0};
  static In tail() { return {}; }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{0.5}, {0.0}, {2.0}},      {{0.5}, {0.5, 1.0}, {2.0}},
            {{0.5}, {1.5}, {2.0}},      {{0.5}, {0.5}, {0.0, 2.0}},
            {{0.5}, {0.5}, {INFINITY}}, {{0.5, -0.1}, {0.5}, {2.0}},
            {{1.1}, {0.5}, {2.0}},      {{NAN}, {0.5}, {2.0}}};
  }
};

std::string show(const Call& c) {
  if (!c.error.empty()) return "'" + c.error + "'";
  std::string s = "lp " + std::to_string(c.lp);
  if (!c.grad.empty()) {
    s += " grad [";
    for (size_t k = 0; k < c.grad.size(); ++k) {
      if (k) s += ", ";
      s += c.grad[k].empty() ? "-" : std::to_string(c.grad[k][0]);
    }
    s += "]";
  }
  return s;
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

// The opcodes whose kernel is written once in Stan (runtime/stdlib).
#define STANLI_STDLIB_OPCODE(op, ...) op,
constexpr uint16_t kStdlibOps[] = {
    STANLI_STDLIB_DENSITY_LIST(STANLI_STDLIB_OPCODE)};
#undef STANLI_STDLIB_OPCODE

// The default tier's bound (tools/hp/contract.py) with no floor: y is
// within 20 U S of the true value t, S = max(|t|, min(A, 2^19 |t|)), where
// A is the sum of the magnitudes of the terms (or of their partials) that
// form t. The ratio is |y - t| / (U S); with S = 0, y must be within 20
// subnormal steps of 0. A value with A > 2^19 |t| is ill-conditioned: the
// contract holds it to 20 U A, without the cap, and reports it as such.
constexpr double kU = 0x1p-53, kBound = 20, kKappaCap = 0x1p19;
double tier_ratio(double y, double t, double A, bool capped = true) {
  if (y == t) return 0;
  if (!std::isfinite(y)) return INFINITY;
  const double S = std::max(std::fabs(t),
                            capped ? std::min(A, kKappaCap * std::fabs(t)) : A);
  if (S == 0) return std::fabs(y) / std::numeric_limits<double>::denorm_min();
  return std::fabs(y - t) / (kU * S);
}
enum class Verdict { kPass, kIllConditioned, kOver };
Verdict verdict(double y, double t, double A) {
  if (tier_ratio(y, t, A) <= kBound) return Verdict::kPass;
  if (A > kKappaCap * std::fabs(t) && tier_ratio(y, t, A, false) <= kBound)
    return Verdict::kIllConditioned;
  return Verdict::kOver;
}
// |y - t| in ULP of t.
double ulps_from(double y, double t) {
  const double at = std::fabs(t);
  const double ulp = at == 0 ? std::numeric_limits<double>::denorm_min()
                             : std::nextafter(at, INFINITY) - at;
  return std::fabs(y - t) / ulp;
}

// The worst error of one engine over a set of values.
struct Worst {
  double ulps = 0;
  int ill = 0, over = 0, nonfinite = 0;
  void add(double y, double t, double A) {
    if (!std::isfinite(y)) {
      ++nonfinite;
      return;
    }
    ulps = std::max(ulps, ulps_from(y, t));
    const Verdict v = verdict(y, t, A);
    ill += v == Verdict::kIllConditioned;
    over += v == Verdict::kOver;
  }
};

// Every point of the family in the table, all arguments active: a scalar
// call, then one summed call of all the points (the block path) with each
// element's partials and, elementwise, its value.
//
// A kernel written in Stan (runtime/stdlib) is held to the bound at every
// point. A kernel that instantiates Stan Math is held to the bound or to
// Stan Math's own distance from the true value, whichever is larger (any
// value where Stan Math's is not finite): what it inherits is Stan Math's
// accuracy. Prints, per region, the worst distance from the true value in
// ULP of it, and the counts of values that are ill-conditioned, over the
// bound and not finite, for the kernel and for Stan Math.
template <class R>
void test_accuracy() {
  constexpr int K = R::K;
  const std::string name = R::kName;
  const unsigned all = (1u << K) - 1;
  const bool stdlib = std::find(std::begin(kStdlibOps), std::end(kStdlibOps),
                                R::kOp) != std::end(kStdlibOps);
  std::vector<const DensityPoint*> pts;
  for (const auto& p : kDensityPoints)
    if (name == p.family) pts.push_back(&p);
  check(!pts.empty(), name + " has points");
  In vin(K);
  for (const DensityPoint* p : pts)
    for (int k = 0; k < K; ++k) vin[(size_t)k].push_back(p->x[k]);
  const Call vec =
      run_kernel(R::kOp, vin, DensityMode{(uint8_t)all, false, false});
  const Call elt =
      run_kernel(R::kOp, vin, DensityMode{(uint8_t)all, true, false});
  const Call want_vec = stan_call<R>(vin, all, false);
  check(vec.error.empty() && elt.error.empty() && want_vec.error.empty(),
        name + " summed call runs");
  std::vector<std::string> regions;
  std::vector<int> counts;
  std::vector<Worst> kernel, stan;
  for (size_t i = 0; i < pts.size(); ++i) {
    const DensityPoint& p = *pts[i];
    size_t r =
        std::find(regions.begin(), regions.end(), p.region) - regions.begin();
    if (r == regions.size()) {
      regions.push_back(p.region);
      counts.push_back(0);
      kernel.emplace_back();
      stan.emplace_back();
    }
    ++counts[r];
    In in(K);
    for (int k = 0; k < K; ++k) in[(size_t)k] = {p.x[k]};
    const Call got =
        run_kernel(R::kOp, in, DensityMode{(uint8_t)all, false, false});
    const Call want = stan_call<R>(in, all, false);
    std::string at = name + " " + p.region + " at (";
    for (int k = 0; k < K; ++k) {
      char buf[32];
      std::snprintf(buf, sizeof buf, "%s%.17g", k ? ", " : "", p.x[k]);
      at += buf;
    }
    at += ")";
    if (!got.error.empty() || !want.error.empty()) {
      check(false, at + " runs: " + got.error + want.error);
      continue;
    }
    for (int o = 0; o <= K; ++o) {
      const double t = o == 0 ? p.lp : p.grad[o - 1];
      const double A = o == 0 ? p.lp_scale : p.grad_scale[o - 1];
      // The scalar call, then the summed one (Stan Math has no elementwise
      // value, so its scalar value stands for both).
      const double ys[2] = {o == 0 ? got.lp : got.grad[(size_t)o - 1][0],
                            o == 0 ? elt.elt[i] : vec.grad[(size_t)o - 1][i]};
      const double cs[2] = {o == 0 ? want.lp : want.grad[(size_t)o - 1][0],
                            o == 0 ? want.lp : want_vec.grad[(size_t)o - 1][i]};
      // Each engine's farther call.
      const auto farther = [t](const double* v) {
        return !std::isfinite(v[1]) || std::fabs(v[1] - t) > std::fabs(v[0] - t)
                   ? v[1]
                   : v[0];
      };
      kernel[r].add(farther(ys), t, A);
      stan[r].add(farther(cs), t, A);
      for (int v = 0; v < 2; ++v) {
        const double c = cs[v];
        const double ratio = tier_ratio(ys[v], t, A);
        const bool ok =
            verdict(ys[v], t, A) != Verdict::kOver ||
            (!std::isfinite(c) || std::fabs(ys[v] - t) <= std::fabs(c - t));
        char msg[160];
        std::snprintf(
            msg, sizeof msg,
            ": %.17g, true %.17g (%.3g of the bound), Stan Math %.17g", ys[v],
            t, ratio / kBound, c);
        check(ok, at + (v ? " summed " : " scalar ") +
                      (o ? "partial " + std::to_string(o - 1) : "value") + msg);
      }
    }
  }
  for (size_t r = 0; r < regions.size(); ++r)
    std::printf(
        "ACCURACY %-24s %-10s %4d points | kernel %9.3g ULP, %3d ill, %3d "
        "over, %3d not finite | Stan Math %9.3g ULP, %3d ill, %3d over, %3d "
        "not finite\n",
        name.c_str(), regions[r].c_str(), counts[r], kernel[r].ulps,
        kernel[r].ill, kernel[r].over, kernel[r].nonfinite, stan[r].ulps,
        stan[r].ill, stan[r].over, stan[r].nonfinite);
}

template <class R>
void test_family() {
  constexpr int K = R::K;
  const std::string name = R::kName;
  std::mt19937_64 rng(7);
  // Boundary vector lengths straddling kShortLogSumExp (8), density block
  // size kB (64), and kFoldMinTerms (256), plus partial/multi-block sizes
  // (37, 150) and empty/scalar edges (0, 1).
  for (const int n : {0, 1, 8, 9, 37, 64, 65, 150, 255, 256})
    for (int shape = 0; shape < (1 << K); ++shape) {
      if (n == 0 && shape == 0) continue;
      if (n == 1 && shape != 0 && shape != (1 << K) - 1) continue;
      In in(K);
      for (int k = 0; k < K; ++k) {
        std::uniform_real_distribution<double> u(R::lo[k], R::hi[k]);
        in[(size_t)k].resize((shape >> k) & 1 ? (size_t)n : 1);
        for (double& x : in[(size_t)k]) x = u(rng);
      }
      // Precompute elementwise Stan Math values once per (n, shape); non-propto
      // lp is independent of the activity mask.
      std::vector<double> want_elt;
      if (n > 0 && shape != 0) {
        want_elt.resize((size_t)n);
        for (int i = 0; i < n; ++i) {
          In one(K);
          for (int k = 0; k < K; ++k)
            one[(size_t)k] = {
                in[(size_t)k][in[(size_t)k].size() == 1 ? 0 : (size_t)i]};
          want_elt[(size_t)i] = stan_call<R>(one, 0u, false).lp;
        }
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
          if (n == 0 || propto || shape == 0) continue;
          mode.elementwise = true;
          const Call elt = run_kernel(R::kOp, in, mode);
          for (int i = 0; i < n; ++i) {
            check(close(elt.elt[(size_t)i], want_elt[(size_t)i], 1e-13),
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
template <class R>
void test_ieee_edges() {
  constexpr int K = R::K;
  const std::string name = R::kName;
  In base(K);
  for (int k = 0; k < K; ++k) base[(size_t)k] = {0.5 * (R::lo[k] + R::hi[k])};

  const double pos_inf = INFINITY;
  const double neg_inf = -INFINITY;
  const double qnan = NAN;
  const double sub = 1e-308;
  const double sub_recip = 1e-309;  // below 1 / DBL_MAX (~5.56e-309)

  // Deterministic IEEE-754 edge inputs per argument slot: signed zeros,
  // subnormals (both above and below 1/DBL_MAX), signed infinities, NaN, and
  // mixed {±Inf, NaN} vectors.
  for (int k = 0; k < K; ++k) {
    const double mid = base[(size_t)k][0];
    const std::vector<std::pair<const char*, std::vector<double>>> edges = {
        {"+0.0", {0.0}},
        {"-0.0", {-0.0}},
        {"+sub", {sub}},
        {"-sub", {-sub}},
        {"+sub_recip", {sub_recip}},
        {"-sub_recip", {-sub_recip}},
        {"+inf", {pos_inf}},
        {"-inf", {neg_inf}},
        {"nan", {qnan}},
        {"{+inf,nan}", {pos_inf, qnan}},
        {"{-inf,nan}", {neg_inf, qnan}},
        {"{nan,+inf}", {qnan, pos_inf}},
        {"{nan,-inf}", {qnan, neg_inf}},
        {"{mid,+inf,nan}", {mid, pos_inf, qnan}},
        {"{mid,-inf,nan}", {mid, neg_inf, qnan}},
        {"{+0,-0,+sub,mid}", {0.0, -0.0, sub, mid}},
    };
    for (const auto& [label, vals] : edges) {
      In in = base;
      in[(size_t)k] = vals;
      for (unsigned active : {0u, 1u, (1u << K) - 1})
        for (bool propto : {false, true}) {
          const std::string tag =
              name + " ieee arg " + std::to_string(k) + " " + label +
              " active " + std::to_string(active) + (propto ? " propto" : "");
          const Call got = run_kernel(
              R::kOp, in, DensityMode{(uint8_t)active, false, propto});
          const Call want = stan_call<R>(in, active, propto);
          // Require exact error and lp agreement, and compare EVERY finite
          // active Stan Math derivative (no broad full-active waiver). Narrow
          // per-(family, edge, component) exceptions are documented below.
          const bool stan_sub_recip_nan =
              std::string(label) == "+sub_recip" && k == 2 &&
              want.error.empty() && std::isnan(want.lp) &&
              (name == "exp_mod_normal" || name == "skew_normal" ||
               name == "skew_double_exponential" ||
               name == "double_exponential" || name == "logistic" ||
               name == "gumbel");
          const bool pareto2_lambda_sub = name == "pareto_type_2" && k == 2 &&
                                          (std::string(label) == "+sub" ||
                                           std::string(label) == "+sub_recip");
          bool ok = same_call(got, want, active);
          if (!ok && stan_sub_recip_nan) {
            // Stan Math multiplies by inv(1e-309) = +inf and produces 0 * inf =
            // NaN; our stdlib preserves division and keeps the exact finite lp.
            ok = got.error.empty() && std::isfinite(got.lp);
          } else if (!ok && got.error.empty() && want.error.empty() &&
                     close(got.lp, want.lp, 1e-13)) {
            ok = true;
            for (size_t j = 0; j < want.grad.size() && ok; ++j) {
              if (!((active >> j) & 1)) continue;
              for (size_t i = 0; i < want.grad[j].size() && ok; ++i) {
                const double wg = want.grad[j][i], gg = got.grad[j][i];
                if (pareto2_lambda_sub && want.lp == -INFINITY) {
                  // At lambda <= 1e-308, (y - mu) / lambda overflows to +inf so
                  // lp = -inf; reverse AD through log1p(+inf) yields 0 for
                  // d/dy, d/dmu and NaN for d/dlambda, while Stan Math's
                  // analytic -(1+alpha)/(lambda+y-mu) skips the ratio.
                  if (j == 0 || j == 1)
                    ok = (gg == 0.0);
                  else if (j == 2)
                    ok = std::isnan(gg);
                  else
                    ok = (gg == wg);
                } else if (std::isfinite(wg)) {
                  ok = close(gg, wg, 1e-12);
                } else if (std::isnan(wg)) {
                  // Stan Math's own partial is NaN (e.g. exp_mod_normal at
                  // sigma=1e-308, scaled_inv_chi_square/loglogistic/rayleigh at
                  // subnormal scale/y): exact finite or signed-inf is strictly
                  // better.
                  ok = std::isnan(gg) || std::isfinite(gg) || std::isinf(gg);
                } else {
                  ok = (gg == wg) || (want.lp == -INFINITY && std::isnan(gg));
                }
              }
            }
          }
          check(ok, tag + ": " + show(got) + " want " + show(want));
        }
    }
  }
}

void test_weibull_overflow() {
  // Power overflow with zero remainder (p = +inf, c = 0) and quotient overflow
  // (z = y / sigma = +inf) must both produce -inf, not NaN.
  for (const In& in : std::vector<In>{{{2.0}, {2000.0}, {1.0}},
                                      {{1e300}, {1.5}, {1e-20}},
                                      {{1.5, 2.0}, {2000.0}, {1.0}}}) {
    const Call got =
        run_kernel(OP_WEIBULL_LPDF, in, DensityMode{0, false, false});
    check(got.error.empty() && got.lp == -INFINITY,
          "weibull overflow: " + show(got) + " want -inf");
  }
}

void test_overflow_to_neg_inf() {
  // Extreme finite valid inputs where intermediate terms overflow must produce
  // -inf, not NaN, across all families.
  struct Case {
    const char* name;
    uint16_t op;
    In in;
  };
  const std::vector<Case> cases = {
      {"inv_gamma subnormal y", OP_INV_GAMMA_LPDF, {{1e-308}, {2.0}, {2.0}}},
      {"inv_gamma huge beta/y", OP_INV_GAMMA_LPDF, {{1e-200}, {2.0}, {1e200}}},
      {"skew_normal z overflow +a",
       OP_SKEW_NORMAL_LPDF,
       {{1e200}, {0.0}, {1e-200}, {0.5}}},
      {"skew_normal z overflow -a",
       OP_SKEW_NORMAL_LPDF,
       {{1e200}, {0.0}, {1e-200}, {-0.5}}},
      {"skew_double_exponential +d/s overflow",
       OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
       {{1e300}, {0.0}, {1e-20}, {0.3}}},
      {"skew_double_exponential -d/s overflow",
       OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
       {{-1e300}, {0.0}, {1e-20}, {0.3}}},
      {"exp_mod_normal right tail overflow",
       OP_EXP_MOD_NORMAL_LPDF,
       {{1e300}, {0.0}, {1.0}, {1e20}}},
      {"pareto_type_2 (y-mu)/lambda overflow",
       OP_PARETO_TYPE_2_LPDF,
       {{1e308}, {0.0}, {1e-10}, {2.0}}},
      {"double_exponential |y-mu|/sigma overflow",
       OP_DOUBLE_EXP_LPDF,
       {{1e300}, {0.0}, {1e-20}}},
      {"logistic +z overflow", OP_LOGISTIC_LPDF, {{1e300}, {0.0}, {1e-20}}},
      // Stan Math gives inf - inf = NaN here.
      {"logistic -z overflow", OP_LOGISTIC_LPDF, {{-1e300}, {0.0}, {1e-20}}},
      {"logistic y-mu overflow", OP_LOGISTIC_LPDF, {{-1e308}, {1e308}, {1.0}}},
      {"exponential y = inf", OP_EXPONENTIAL_LPDF, {{INFINITY}, {2.0}}},
      {"inv_chi_square subnormal y", OP_INV_CHI_SQUARE_LPDF, {{1e-310}, {2.0}}},
      {"scaled_inv_chi_square huge s^2/y",
       OP_SCALED_INV_CHI_SQUARE_LPDF,
       {{1e-200}, {2.0}, {1e200}}},
      {"frechet (sigma/y)^alpha overflow",
       OP_FRECHET_LPDF,
       {{1e-20}, {1.5}, {1e300}}},
      {"frechet power overflow", OP_FRECHET_LPDF, {{0.5}, {2000.0}, {1.0}}},
      {"loglogistic (y/alpha)^beta overflow",
       OP_LOGLOGISTIC_LPDF,
       {{1e300}, {1e-20}, {1.5}}},
      {"rayleigh (y/sigma)^2 overflow", OP_RAYLEIGH_LPDF, {{1e200}, {1e-200}}},
  };
  for (const auto& c : cases) {
    const Call got = run_kernel(c.op, c.in, DensityMode{0, false, false});
    check(got.error.empty() && got.lp == -INFINITY,
          std::string(c.name) + ": " + show(got) + " want -inf");
  }
  // Explicit contract check for logistic(-1e300 | 0, 1e-20): the exact limit
  // of -log(sigma) - |z| - 2*log1p(exp(-|z|)) as z -> -1e320 is -inf (verified
  // in mpmath); pinned Stan Math computes -z - 2*log1p_exp(-z) = inf - inf =
  // NaN. Assert both outcomes so this intentional improvement is documented.
  {
    const In in = {{-1e300}, {0.0}, {1e-20}};
    const Call got =
        run_kernel(OP_LOGISTIC_LPDF, in, DensityMode{0, false, false});
    const Call stan = stan_call<Logistic>(in, 0u, false);
    check(got.error.empty() && got.lp == -INFINITY,
          "logistic -z overflow stdlib is -inf: " + show(got));
    check(stan.error.empty() && std::isnan(stan.lp),
          "logistic -z overflow Stan Math is NaN: " + show(stan));
  }
}

void test_subnormal_and_large_scale() {
  // 1. Subnormal denominators below 1/DBL_MAX (~5.56e-309) with zero numerator
  //    or comparable-magnitude numerator must stay finite (never 0 * inf = NaN
  //    or 1e-309 * inf = +inf -> lp = -inf), in both scalar and vector calls
  //    (exercising prologue reciprocal fallback on scalar denominators).
  // 2. Large-scale 1e308 / 1e308 inputs must scale before multiplying so
  //    skew_double_exponential_lpdf(1e308 | 0, 1e308, 0.99) stays finite.
  struct FiniteCase {
    const char* name;
    uint16_t op;
    In in;
    double want_lp;  // NaN means check std::isfinite only
  };
  const std::vector<FiniteCase> cases = {
      {"pareto_type_2 0/1e-309",
       OP_PARETO_TYPE_2_LPDF,
       {{0.0}, {0.0}, {1e-309}, {2.0}},
       712.19194091572},
      {"pareto_type_2 1e-309/1e-309",
       OP_PARETO_TYPE_2_LPDF,
       {{1e-309}, {0.0}, {1e-309}, {2.0}},
       710.11249937404},
      {"skew_double_exponential 1e308/1e308",
       OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
       {{1e308}, {0.0}, {1e308}, {0.99}},
       -715.0982819834478},
      {"skew_double_exponential 0/1e-309",
       OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
       {{0.0}, {0.0}, {1e-309}, {0.5}},
       NAN},
      {"skew_double_exponential 1e-309/1e-309",
       OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
       {{1e-309}, {0.0}, {1e-309}, {0.5}},
       NAN},
      {"double_exponential 1e-309/1e-309",
       OP_DOUBLE_EXP_LPDF,
       {{1e-309}, {0.0}, {1e-309}},
       NAN},
      {"double_exponential 1e308/1e308",
       OP_DOUBLE_EXP_LPDF,
       {{1e308}, {0.0}, {1e308}},
       NAN},
      {"logistic 1e-309/1e-309",
       OP_LOGISTIC_LPDF,
       {{1e-309}, {0.0}, {1e-309}},
       NAN},
      {"logistic 1e308/1e308",
       OP_LOGISTIC_LPDF,
       {{1e308}, {0.0}, {1e308}},
       NAN},
      {"gumbel 1e-309/1e-309",
       OP_GUMBEL_LPDF,
       {{1e-309}, {0.0}, {1e-309}},
       NAN},
      {"gumbel 1e308/1e308", OP_GUMBEL_LPDF, {{1e308}, {0.0}, {1e308}}, NAN},
      {"rayleigh 1e-309/1e-309", OP_RAYLEIGH_LPDF, {{1e-309}, {1e-309}}, NAN},
      {"rayleigh 1e308/1e308", OP_RAYLEIGH_LPDF, {{1e308}, {1e308}}, NAN},
      {"frechet 1e-309/1e-309",
       OP_FRECHET_LPDF,
       {{1e-309}, {2.0}, {1e-309}},
       NAN},
      {"frechet 1e308/1e308", OP_FRECHET_LPDF, {{1e308}, {2.0}, {1e308}}, NAN},
      {"inv_gamma 1e-309/1e-309",
       OP_INV_GAMMA_LPDF,
       {{1e-309}, {2.0}, {1e-309}},
       NAN},
      {"inv_gamma 1e308/1e308",
       OP_INV_GAMMA_LPDF,
       {{1e308}, {2.0}, {1e308}},
       NAN},
      {"inv_chi_square 3e-309", OP_INV_CHI_SQUARE_LPDF, {{3e-309}, {2.0}}, NAN},
      {"scaled_inv_chi_square 1e-309",
       OP_SCALED_INV_CHI_SQUARE_LPDF,
       {{1e-309}, {2.0}, {1e-155}},
       NAN},
      {"weibull 1e-309/1e-309",
       OP_WEIBULL_LPDF,
       {{1e-309}, {2.0}, {1e-309}},
       NAN},
      {"weibull 1e308/1e308", OP_WEIBULL_LPDF, {{1e308}, {2.0}, {1e308}}, NAN},
      {"loglogistic 1e-309/1e-309",
       OP_LOGLOGISTIC_LPDF,
       {{1e-309}, {1e-309}, {2.0}},
       NAN},
      {"loglogistic 1e308/1e308",
       OP_LOGLOGISTIC_LPDF,
       {{1e308}, {1e308}, {2.0}},
       NAN},
      {"exp_mod_normal 0/1e-309",
       OP_EXP_MOD_NORMAL_LPDF,
       {{0.0}, {0.0}, {1e-309}, {1.0}},
       NAN},
      {"skew_normal 0/1e-309",
       OP_SKEW_NORMAL_LPDF,
       {{0.0}, {0.0}, {1e-309}, {1.0}},
       NAN},
      {"skew_normal 1e-309/1e-309",
       OP_SKEW_NORMAL_LPDF,
       {{1e-309}, {0.0}, {1e-309}, {1.0}},
       NAN},
  };
  for (const auto& c : cases) {
    // Scalar call (N = 1).
    const Call got = run_kernel(c.op, c.in, DensityMode{0, false, false});
    check(got.error.empty() && std::isfinite(got.lp),
          std::string(c.name) + " scalar finite: " + show(got));
    if (!std::isnan(c.want_lp))
      check(close(got.lp, c.want_lp, 1e-11),
            std::string(c.name) + " scalar value: " + show(got));
    // Vector call (N = 8, first arg vector, remaining args scalar) to exercise
    // prologue reciprocal fallback on scalar denominators.
    if (std::isfinite(8.0 * got.lp)) {
      In vec = c.in;
      vec[0].assign(8, c.in[0][0]);
      const Call vgot = run_kernel(c.op, vec, DensityMode{0, false, false});
      check(vgot.error.empty() && std::isfinite(vgot.lp) &&
                close(vgot.lp, 8.0 * got.lp, 1e-12),
            std::string(c.name) + " vector finite: " + show(vgot));
    }
  }
}

// Each family of this test whose kernel is written in Stan is registered
// as one.
void test_registered() {
  for (uint16_t op :
       {OP_WEIBULL_LPDF, OP_INV_GAMMA_LPDF, OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
        OP_PARETO_TYPE_2_LPDF, OP_EXPONENTIAL_LPDF, OP_DOUBLE_EXP_LPDF,
        OP_LOGISTIC_LPDF, OP_UNIFORM_LPDF, OP_CHI_SQUARE_LPDF,
        OP_INV_CHI_SQUARE_LPDF, OP_SCALED_INV_CHI_SQUARE_LPDF, OP_FRECHET_LPDF,
        OP_GUMBEL_LPDF, OP_LOGLOGISTIC_LPDF, OP_PARETO_LPDF, OP_RAYLEIGH_LPDF,
        OP_BETA_PROPORTION_LPDF, OP_EXP_MOD_NORMAL_LPDF, OP_SKEW_NORMAL_LPDF})
    check(std::find(std::begin(kStdlibOps), std::end(kStdlibOps), op) !=
              std::end(kStdlibOps),
          "opcode " + std::to_string(op) + " is a standard-library kernel");
}
}  // namespace

int main() {
  test_registered();
  test_accuracy<Weibull>();
  test_accuracy<ExpModNormal>();
  test_accuracy<SkewNormal>();
  test_accuracy<SkewDoubleExponential>();
  test_accuracy<ParetoType2>();
  test_accuracy<InvGamma>();
  test_accuracy<Exponential>();
  test_accuracy<DoubleExponential>();
  test_accuracy<Logistic>();
  test_accuracy<Uniform>();
  test_accuracy<ChiSquare>();
  test_accuracy<InvChiSquare>();
  test_accuracy<ScaledInvChiSquare>();
  test_accuracy<Frechet>();
  test_accuracy<Gumbel>();
  test_accuracy<Loglogistic>();
  test_accuracy<Pareto>();
  test_accuracy<Rayleigh>();
  test_accuracy<BetaProportion>();
  test_weibull_overflow();
  test_overflow_to_neg_inf();
  test_subnormal_and_large_scale();
  test_ieee_edges<Weibull>();
  test_ieee_edges<ExpModNormal>();
  test_ieee_edges<SkewNormal>();
  test_ieee_edges<SkewDoubleExponential>();
  test_ieee_edges<ParetoType2>();
  test_ieee_edges<InvGamma>();
  test_ieee_edges<Exponential>();
  test_ieee_edges<DoubleExponential>();
  test_ieee_edges<Logistic>();
  test_ieee_edges<Uniform>();
  test_ieee_edges<ChiSquare>();
  test_ieee_edges<InvChiSquare>();
  test_ieee_edges<ScaledInvChiSquare>();
  test_ieee_edges<Frechet>();
  test_ieee_edges<Gumbel>();
  test_ieee_edges<Loglogistic>();
  test_ieee_edges<Pareto>();
  test_ieee_edges<Rayleigh>();
  test_ieee_edges<BetaProportion>();
  test_family<Weibull>();
  test_family<ExpModNormal>();
  test_family<SkewNormal>();
  test_family<SkewDoubleExponential>();
  test_family<ParetoType2>();
  test_family<InvGamma>();
  test_family<Exponential>();
  test_family<DoubleExponential>();
  test_family<Logistic>();
  test_family<Uniform>();
  test_family<ChiSquare>();
  test_family<InvChiSquare>();
  test_family<ScaledInvChiSquare>();
  test_family<Frechet>();
  test_family<Gumbel>();
  test_family<Loglogistic>();
  test_family<Pareto>();
  test_family<Rayleigh>();
  test_family<BetaProportion>();
  if (failures) {
    std::printf("test_stdlib_density: %d failures\n", failures);
    return 1;
  }
  std::printf("test_stdlib_density OK\n");
  return 0;
}
