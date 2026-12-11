// The Stan standard-library densities (runtime/stdlib): the kernel of each
// opcode against true values at the points of
// tools/stdlib_emit/density_points.py (tails and near-cancellation regions
// included); and against Stan Math per argument shape, activity mask,
// propto, the elementwise mode, the support and the argument checks.
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include "../runtime/kernels/stdlib_density.hpp"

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
// `values_only` runs the forward under an EvalState with values_only set
// (CmdStan's log_prob<double>, the kernels' kGrad = false) and no pullback.
Call run_kernel(uint16_t opcode, const std::vector<std::vector<double>>& in,
                DensityMode mode, bool values_only = false) {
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
  EvalState es;
  es.values_only = values_only;
  if (values_only) ctx.eval_state = &es;
  try {
    site.forward(ctx);
  } catch (const std::exception& e) {
    c.error = e.what();
    return c;
  }
  if (values_only) {
    c.lp = mode.elementwise ? 0.0 : out[0];
    c.elt = out;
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
// Every kernel is held to the bound against the independent true value at
// every point, or to at least Stan Math's own finite distance from truth when
// Stan Math is finite and over the bound. When Stan Math is non-finite, the
// kernel is still held strictly to the bound against the true value. Prints,
// per region, the worst distance from the true value in ULP of it, and the
// counts of values that are ill-conditioned, over the bound and not finite,
// for the kernel and for Stan Math.
template <class R>
void test_accuracy() {
  constexpr int K = R::K;
  const std::string name = R::kName;
  const unsigned all = (1u << K) - 1;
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
        const bool ok = verdict(ys[v], t, A) != Verdict::kOver ||
                        (std::isfinite(ys[v]) && std::isfinite(c) &&
                         std::fabs(ys[v] - t) <= std::fabs(c - t));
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
      std::vector<unsigned> masks = {0u, (1u << K) - 1};
      for (int m = 0; m < K; ++m) masks.push_back(1u << m);
      for (unsigned active : masks)
        for (bool propto : {false, true}) {
          const std::string tag =
              name + " ieee arg " + std::to_string(k) + " " + label +
              " active " + std::to_string(active) + (propto ? " propto" : "");
          const Call got = run_kernel(
              R::kOp, in, DensityMode{(uint8_t)active, false, propto});
          const Call want = stan_call<R>(in, active, propto);
          bool ok = same_call(got, want, active);
          if (!ok && got.error.empty() && want.error.empty()) {
            const std::string lbl(label);
            auto check_grads = [&](auto component_ok) {
              for (size_t j = 0; j < want.grad.size(); ++j) {
                if (!((active >> j) & 1)) continue;
                for (size_t i = 0; i < want.grad[j].size(); ++i)
                  if (!component_ok(j, got.grad[j][i], want.grad[j][i]))
                    return false;
              }
              return true;
            };
            // Narrow, component-specific exceptions where Stan Math produces
            // NaN or overflows while stdlib computes exact finite/analytic
            // values (or where extreme subnormal power/log-inv overflow yields
            // inf - inf = NaN on a single named component).
            if (name == "exp_mod_normal" && k == 2 && lbl == "+sub") {
              // Stan Math's d/dsigma is NaN at sigma=1e-308; exact analytic
              // limit at y==mu is -lambda * sqrt(2/pi).
              const double want_ds = -base[3][0] * std::sqrt(2.0 / M_PI);
              ok = close(got.lp, want.lp, 1e-13) &&
                   check_grads([&](size_t j, double gg, double wg) {
                     return j == 2 ? close(gg, want_ds, 1e-11)
                                   : close(gg, wg, 1e-12);
                   });
            } else if (name == "exp_mod_normal" && k == 2 &&
                       lbl == "+sub_recip") {
              // Stan Math computes inv(1e-309)=+inf -> 0*inf=NaN.
              // Analytic lp at y==mu is log(lambda) - log(2) (or 0 if propto
              // drops lambda/const); d/dy and d/dmu overflow (+-lambda *
              // sqrt(2/pi) / sigma), and d/dsigma is the limit
              // -lambda * sqrt(2/pi), as at +sub: z = 0 / sigma adds nothing.
              const double lam = base[3][0];
              const double want_ds = -lam * std::sqrt(2.0 / M_PI);
              const double want_lp = propto
                                         ? ((active & 8u) ? std::log(lam) : 0.0)
                                         : (std::log(lam) - std::log(2.0));
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     if (j == 0) return gg == INFINITY;
                     if (j == 1) return gg == -INFINITY;
                     if (j == 2) return close(gg, want_ds, 1e-11);
                     return close(gg, 1.0 / lam, 1e-12);
                   });
            } else if (name == "exp_mod_normal" && k == 0 && lbl == "-inf") {
              // The density is 0 at y = -inf: lp = -inf, where Stan Math
              // computes inf - inf = NaN. The partials of a log density of
              // -inf have no value; they agree with Stan Math's.
              ok = got.lp == -INFINITY && std::isnan(want.lp) &&
                   check_grads([&](size_t, double gg, double wg) {
                     return close(gg, wg, 1e-12);
                   });
            } else if (name == "skew_normal" && k == 2 && lbl == "+sub_recip") {
              // Stan Math computes inv(1e-309)=+inf -> NaN; exact lp at y==mu
              // is -0.5*log(2*pi) - log(sigma) with grad [0, 0, -inf, 0].
              const double want_lp =
                  propto ? ((active & 4u) ? -std::log(sub_recip) : 0.0)
                         : (-0.5 * std::log(2.0 * M_PI) - std::log(sub_recip));
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     return j == 2 ? gg == -INFINITY : gg == 0.0;
                   });
            } else if (name == "skew_double_exponential" && k == 2 &&
                       lbl == "+sub_recip") {
              // At y == mu, d/dsigma = -1/sigma, which overflows to -inf
              // (Stan Math: inv(1e-309) = +inf, then NaN).
              const double tau = base[3][0];
              const double want_lp =
                  propto ? (((active & 4u) ? -std::log(sub_recip) : 0.0) +
                            ((active & 8u) ? std::log(tau * (1.0 - tau)) : 0.0))
                         : (std::log(2.0) + std::log(tau * (1.0 - tau)) -
                            std::log(sub_recip));
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     return j == 2 ? gg == -INFINITY : gg == 0.0;
                   });
            } else if (name == "double_exponential" && k == 2 &&
                       lbl == "+sub_recip") {
              // At y == mu, d/dsigma = -1/sigma overflows to -inf.
              const double want_lp =
                  propto ? ((active & 4u) ? -std::log(sub_recip) : 0.0)
                         : (-std::log(2.0) - std::log(sub_recip));
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     return j == 2 ? gg == -INFINITY : gg == 0.0;
                   });
            } else if (name == "logistic" && k == 2 && lbl == "+sub_recip") {
              const double want_lp =
                  propto ? (((active & 4u) ? -std::log(sub_recip) : 0.0) +
                            ((active & 7u) ? -2.0 * std::log(2.0) : 0.0))
                         : (-std::log(sub_recip) - 2.0 * std::log(2.0));
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     return j == 2 ? gg == -INFINITY : gg == 0.0;
                   });
            } else if (name == "gumbel" && k == 2 && lbl == "+sub_recip") {
              const double want_lp =
                  propto ? (((active & 4u) ? -std::log(sub_recip) : 0.0) +
                            ((active & 7u) ? -1.0 : 0.0))
                         : (-std::log(sub_recip) - 1.0);
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     return j == 2 ? gg == -INFINITY : gg == 0.0;
                   });
            } else if (name == "loglogistic" && k == 0 && lbl == "+sub_recip") {
              // Stan Math gives dy=NaN; exact analytic derivative (beta-1)/y =
              // +inf.
              ok = close(got.lp, want.lp, 1e-13) &&
                   check_grads([&](size_t j, double gg, double wg) {
                     return j == 0 ? gg == INFINITY : close(gg, wg, 1e-12);
                   });
            } else if (name == "pareto_type_2" && ((k == 0 && lbl == "+inf") ||
                                                   (k == 1 && lbl == "-inf"))) {
              // Stan Math gives d/dlambda = NaN; exact limit is alpha / lambda.
              const double want_dl = base[3][0] / base[2][0];
              ok = got.lp == -INFINITY && want.lp == -INFINITY &&
                   check_grads([&](size_t j, double gg, double wg) {
                     return j == 2 ? close(gg, want_dl, 1e-11)
                                   : close(gg, wg, 1e-12);
                   });
            } else if (name == "pareto_type_2" && k == 2 &&
                       (lbl == "+sub" || lbl == "+sub_recip")) {
              // Stan Math overflows (y-mu)/lambda to +inf -> lp = -inf; stdlib
              // uses log(lambda+d) - log(lambda) for exact finite lp and
              // exact analytic dy, dmu, dalpha. d/dlambda is
              // alpha/lambda - (alpha+1)/(lambda+d) (log(lambda), which two
              // terms share, has one pullback with seed alpha): 1.65e308 at
              // +sub, and +inf at +sub_recip, where alpha/lambda overflows.
              const double d = base[0][0] - base[1][0];
              const double lam = lbl == "+sub" ? sub : sub_recip;
              const double a = base[3][0];
              const double log_ratio = std::log(lam + d) - std::log(lam);
              const double want_lp =
                  propto
                      ? (((active & 8u) ? std::log(a) : 0.0) +
                         ((active & 4u) ? -std::log(lam) : 0.0) +
                         ((active & 15u) ? -(a + 1.0) * log_ratio : 0.0))
                      : (std::log(a) - std::log(lam) - (a + 1.0) * log_ratio);
              const double want_dy = -(a + 1.0) / (lam + d);
              const double want_da = 1.0 / a - log_ratio;
              const double want_dl = a / lam - (a + 1.0) / (lam + d);
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     if (j == 0) return close(gg, want_dy, 1e-12);
                     if (j == 1) return close(gg, -want_dy, 1e-12);
                     if (j == 2) return close(gg, want_dl, 1e-12);
                     return close(gg, want_da, 1e-11);
                   });
            } else if ((name == "inv_gamma" || name == "inv_chi_square") &&
                       k == 0 && (lbl == "+sub" || lbl == "+sub_recip")) {
              // Sum of -(alpha+1)/y (-inf) and +beta/y^2 (+inf) gives dy = NaN.
              ok = close(got.lp, want.lp, 1e-12) &&
                   check_grads([&](size_t j, double gg, double wg) {
                     return j == 0 ? std::isnan(gg) : close(gg, wg, 1e-12);
                   });
            } else if (((name == "weibull" && k == 2) ||
                        (name == "frechet" && k == 0)) &&
                       (lbl == "+sub" || lbl == "+sub_recip")) {
              // Power overflow (p = +inf, lp = -inf): FMA correction pullback
              // yields NaN on y/scale (and alpha at +sub_recip where z = +inf).
              ok = got.lp == -INFINITY && want.lp == -INFINITY &&
                   check_grads([&](size_t j, double gg, double wg) {
                     if (j == 0 || j == 2) return std::isnan(gg);
                     return lbl == "+sub_recip" ? std::isnan(gg) : gg == wg;
                   });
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
      {"pareto_type_2 y-mu overflow",
       OP_PARETO_TYPE_2_LPDF,
       {{1e308}, {-1e308}, {1.0}, {2.0}}},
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
    const unsigned K = (unsigned)c.in.size();
    const unsigned all = (1u << K) - 1;
    for (unsigned active : {0u, 1u, all}) {
      // Scalar call (N = 1).
      const Call got =
          run_kernel(c.op, c.in, DensityMode{(uint8_t)active, false, false});
      check(got.error.empty() && std::isfinite(got.lp),
            std::string(c.name) + " act=" + std::to_string(active) +
                " scalar finite: " + show(got));
      if (!std::isnan(c.want_lp))
        check(close(got.lp, c.want_lp, 1e-11),
              std::string(c.name) + " act=" + std::to_string(active) +
                  " scalar value: " + show(got));
      // Vector call (N = 8, first arg vector, remaining args scalar) to
      // exercise prologue reciprocal fallback on scalar denominators.
      if (std::isfinite(8.0 * got.lp)) {
        In vec = c.in;
        vec[0].assign(8, c.in[0][0]);
        const Call vgot =
            run_kernel(c.op, vec, DensityMode{(uint8_t)active, false, false});
        check(vgot.error.empty() && std::isfinite(vgot.lp) &&
                  close(vgot.lp, 8.0 * got.lp, 1e-12),
              std::string(c.name) + " act=" + std::to_string(active) +
                  " vector finite: " + show(vgot));
      }
    }
  }
}

void test_codex_regressions() {
  // 1. Scalar-denominator reciprocal hoisting must not overflow where a / b is
  //    finite (a = 4.196423646320406e307, b = 0.23343381386622516 -> a/b =
  //    DBL_MAX but a*(1/b) = +inf). Scalar and expanded-vector scale must
  //    agree.
  const double a = 4.196423646320406e307;
  const double b = 0.23343381386622516;
  for (uint16_t op : {OP_GUMBEL_LPDF, OP_LOGISTIC_LPDF, OP_DOUBLE_EXP_LPDF}) {
    const In sc = {{a, 0.0}, {0.0}, {b}};
    const In vc = {{a, 0.0}, {0.0}, {b, b}};
    for (unsigned active : {0u, 1u, 7u}) {
      const Call gs =
          run_kernel(op, sc, DensityMode{(uint8_t)active, false, false});
      const Call gv =
          run_kernel(op, vc, DensityMode{(uint8_t)active, false, false});
      check(gs.error.empty() && gv.error.empty(),
            "recip_ovf op=" + std::to_string(op) + " runs");
      check(std::isfinite(gs.lp) && std::isfinite(gv.lp) &&
                close(gs.lp, gv.lp, 1e-13),
            "recip_ovf op=" + std::to_string(op) +
                " act=" + std::to_string(active) + " lp: " + show(gs) + " vs " +
                show(gv));
    }
  }
  // 2. Frechet and skew_normal must not clip finite operands at 1e308.
  {
    const In f_sc = {{1.7e308}, {2.0}, {1.7e308}};
    const In f_vc = {{1.7e308, 1.7e308}, {2.0}, {1.7e308}};
    const double want = -710.0336897126683;
    const Call gs =
        run_kernel(OP_FRECHET_LPDF, f_sc, DensityMode{7, false, false});
    const Call gv =
        run_kernel(OP_FRECHET_LPDF, f_vc, DensityMode{7, false, false});
    check(gs.error.empty() && close(gs.lp, want, 1e-12),
          "frechet 1.7e308 scalar: " + show(gs));
    check(gv.error.empty() && close(gv.lp, 2.0 * want, 1e-12),
          "frechet 1.7e308 vector: " + show(gv));
  }
  {
    const In s_sc = {{1e308}, {0.0}, {1.7e308}, {-20.0}};
    const In s_vc = {{1e308, 1e308}, {0.0}, {1.7e308}, {-20.0}};
    const double want = -782.7209323556758;
    const Call gs =
        run_kernel(OP_SKEW_NORMAL_LPDF, s_sc, DensityMode{15, false, false});
    const Call gv =
        run_kernel(OP_SKEW_NORMAL_LPDF, s_vc, DensityMode{15, false, false});
    check(gs.error.empty() && close(gs.lp, want, 1e-12),
          "skew_normal 1.7e308 scalar: " + show(gs));
    check(gv.error.empty() && close(gv.lp, 2.0 * want, 1e-12),
          "skew_normal 1.7e308 vector: " + show(gv));
  }
  // 3. exp_mod_normal(0 | 0, 1e155, 1e-155) must stay finite (no square(sigma)
  //    overflow).
  {
    const In e_sc = {{0.0}, {0.0}, {1e155}, {1e-155}};
    const In e_vc = {{0.0, 0.0}, {0.0}, {1e155}, {1e-155}};
    const double want = -358.2417110590863445;
    for (unsigned active : {0u, 1u, 15u}) {
      const Call gs = run_kernel(OP_EXP_MOD_NORMAL_LPDF, e_sc,
                                 DensityMode{(uint8_t)active, false, false});
      const Call gv = run_kernel(OP_EXP_MOD_NORMAL_LPDF, e_vc,
                                 DensityMode{(uint8_t)active, false, false});
      check(gs.error.empty() && close(gs.lp, want, 1e-12),
            "exp_mod_normal 1e155/1e-155 scalar act=" + std::to_string(active) +
                ": " + show(gs));
      check(gv.error.empty() && close(gv.lp, 2.0 * want, 1e-12),
            "exp_mod_normal 1e155/1e-155 vector act=" + std::to_string(active) +
                ": " + show(gv));
    }
  }
  // 4. pareto_type_2(2 | 0, 1e-308, 2): (y - mu) / lambda overflows, so the
  //    overflow path computes finite lp and exact analytic dy = -1.5, dmu =
  //    +1.5.
  {
    const In p_sc = {{2.0}, {0.0}, {1e-308}, {2.0}};
    const In p_vc = {{2.0, 2.0}, {0.0}, {1e-308}, {2.0}};
    const double want_lp = std::log(2.0) - std::log(1e-308) -
                           3.0 * (std::log(2.0) - std::log(1e-308));
    const Call gs =
        run_kernel(OP_PARETO_TYPE_2_LPDF, p_sc, DensityMode{15, false, false});
    const Call gv =
        run_kernel(OP_PARETO_TYPE_2_LPDF, p_vc, DensityMode{15, false, false});
    check(gs.error.empty() && close(gs.lp, want_lp, 1e-12),
          "pareto_type_2 1e-308 scalar lp: " + show(gs));
    check(close(gs.grad[0][0], -1.5, 1e-12) && close(gs.grad[1][0], 1.5, 1e-12),
          "pareto_type_2 1e-308 scalar dy/dmu: " + show(gs));
    check(gv.error.empty() && close(gv.lp, 2.0 * want_lp, 1e-12),
          "pareto_type_2 1e-308 vector lp: " + show(gv));
    check(close(gv.grad[0][0], -1.5, 1e-12) &&
              close(gv.grad[0][1], -1.5, 1e-12) &&
              close(gv.grad[1][0], 3.0, 1e-12),
          "pareto_type_2 1e-308 vector dy/dmu: " + show(gv));
  }
}

// `got` of the true value `want` within the default tier's bound, with A
// the magnitude of the terms that form it, uncapped (tier_ratio): a partial
// that is a difference of terms near A, as the bound holds an
// ill-conditioned value.
bool within_tier(double got, double want, double A) {
  return tier_ratio(got, want, A, false) <= kBound;
}

void test_codex_r2_regressions() {
  // 1. A hoisted reciprocal must not move a quotient across the subnormal
  //    range: a = 2.5e-323, d = 10 gives a / d = 0 but a * (1/d) =
  //    4.9e-324, and the power (alpha = 0.001) then makes that a large
  //    share of the density. A quotient below DBL_MIN takes the log form,
  //    so each shape (broadcast or expanded divisor, scalar call) matches
  //    the true values (mpmath, 50 digits) in value and partial.
  struct Under {
    const char* name;
    uint16_t op;
    In broadcast, expanded;
    int k;              // the shape argument's index
    double lp, dshape;  // true values over the two elements
  };
  const double s = 2.5e-323;
  const std::vector<Under> unders = {
      {"frechet",
       OP_FRECHET_LPDF,
       {{10.0}, {0.001}, {s, s}},
       {{10.0, 10.0}, {0.001}, {s, s}},
       1,
       -20.860289303106767097,
       1217.1199124090423852},
      {"weibull",
       OP_WEIBULL_LPDF,
       {{s, s}, {0.001}, {10.0}},
       {{s, s}, {0.001}, {10.0, 10.0}},
       1,
       2 * 734.70307445038782408,
       2 * 608.55995620452119259},
      {"loglogistic",
       OP_LOGLOGISTIC_LPDF,
       {{s, s}, {10.0}, {0.001}},
       {{s, s}, {10.0, 10.0}, {0.001}},
       2,
       2 * 734.40087560071486788,
       2 * 734.55772321908533562},
  };
  for (const Under& u : unders) {
    for (const In* in : {&u.broadcast, &u.expanded}) {
      for (unsigned active : {1u << u.k, 7u}) {
        const std::string tag =
            std::string(u.name) + " underflow " +
            (in == &u.broadcast ? "broadcast" : "expanded") +
            " act=" + std::to_string(active);
        const Call got =
            run_kernel(u.op, *in, DensityMode{(uint8_t)active, false, false});
        check(got.error.empty() && close(got.lp, u.lp, 1e-12),
              tag + " lp: " + show(got));
        double ds = 0.0;
        if (got.error.empty())
          for (double g : got.grad[(size_t)u.k]) ds += g;
        check(close(ds, u.dshape, 1e-11),
              tag + " dshape: " + std::to_string(ds));
        const Call vo =
            run_kernel(u.op, *in, DensityMode{(uint8_t)active, false, false},
                       /*values_only=*/true);
        check(vo.error.empty() && close(vo.lp, u.lp, 1e-12),
              tag + " values-only lp: " + show(vo));
      }
    }
    // One element alone (the scalar call, no reciprocal).
    In one = u.expanded;
    for (auto& v : one) v.resize(1);
    const Call g1 = run_kernel(u.op, one, DensityMode{7, false, false});
    check(g1.error.empty() && close(g1.lp, 0.5 * u.lp, 1e-12) &&
              close(g1.grad[(size_t)u.k][0], 0.5 * u.dshape, 1e-11),
          std::string(u.name) + " underflow scalar: " + show(g1));
  }

  // 2. exp_mod_normal(0 | 0, 1e-309, 1): z = 0 / sigma has no slope in
  //    sigma, so d/dsigma is the finite -sqrt(2/pi) (not (-0) * inf = NaN),
  //    and pareto_type_2(2 | 0, 1e-309, 0.1): log(lambda), which two terms
  //    share, has one pullback with seed alpha, so d/dlambda is the finite
  //    alpha/lambda - (alpha+1)/(lambda+d) (not inf - inf = NaN).
  {
    const In sc = {{0.0}, {0.0}, {1e-309}, {1.0}};
    const In vc = {{0.0, 0.0}, {0.0}, {1e-309}, {1.0}};
    const double lp = -0.69314718055994530942, ds = -0.79788456080286535588;
    for (unsigned active : {4u, 15u}) {
      const Call gs = run_kernel(OP_EXP_MOD_NORMAL_LPDF, sc,
                                 DensityMode{(uint8_t)active, false, false});
      const Call gv = run_kernel(OP_EXP_MOD_NORMAL_LPDF, vc,
                                 DensityMode{(uint8_t)active, false, false});
      check(gs.error.empty() && close(gs.lp, lp, 1e-13) &&
                close(gs.grad[2][0], ds, 1e-12),
            "exp_mod_normal sigma=1e-309 scalar act=" + std::to_string(active) +
                ": " + show(gs));
      check(gv.error.empty() && close(gv.lp, 2 * lp, 1e-13) &&
                close(gv.grad[2][0], 2 * ds, 1e-12),
            "exp_mod_normal sigma=1e-309 vector act=" + std::to_string(active) +
                ": " + show(gv));
      if (active == 15u)
        check(gs.grad[0][0] == INFINITY && gs.grad[1][0] == -INFINITY &&
                  close(gs.grad[3][0], 1.0, 1e-12),
              "exp_mod_normal sigma=1e-309 dy, dmu, dlambda: " + show(gs));
    }
  }
  {
    // True values at the double inputs (mpmath, 60 digits).
    struct P2 {
      double alpha, lp, dl;
    };
    for (const P2& c :
         {P2{0.1, -74.214926365126004, 9.9999999999999816992e307},
          P2{0.05, -39.298476499899941, 4.9999999999999908496e307}}) {
      for (unsigned active : {4u, 15u}) {
        // Scalar (n = 1) and expanded (n = 2 with length-2 lambda).
        for (int n : {1, 2}) {
          const In in = {std::vector<double>((size_t)n, 2.0),
                         {0.0},
                         std::vector<double>((size_t)n, 1e-309),
                         {c.alpha}};
          const Call g = run_kernel(OP_PARETO_TYPE_2_LPDF, in,
                                    DensityMode{(uint8_t)active, false, false});
          bool ok = g.error.empty() && close(g.lp, n * c.lp, 1e-12);
          for (int i = 0; ok && i < n; ++i)
            ok = close(g.grad[2][(size_t)i], c.dl, 1e-12);
          check(ok, "pareto_type_2 (2 | 0, 1e-309, " + std::to_string(c.alpha) +
                        ") n=" + std::to_string(n) +
                        " act=" + std::to_string(active) + " dlambda: " +
                        std::to_string(g.error.empty() ? g.grad[2][0] : NAN));
        }
        // Broadcast scale (y of length 2, scalar lambda): -log(lambda) stays
        // in the element function so cse_regroup cancels the overflowing
        // log(lambda) partials before division by lambda.
        if (c.alpha == 0.05) {
          const In in = {{2.0, 2.0}, {0.0}, {1e-309}, {c.alpha}};
          const Call g = run_kernel(OP_PARETO_TYPE_2_LPDF, in,
                                    DensityMode{(uint8_t)active, false, false});
          check(g.error.empty() && close(g.lp, 2.0 * c.lp, 1e-12) &&
                    g.grad[2].size() == 1 &&
                    close(g.grad[2][0], 2.0 * c.dl, 1e-12),
                "pareto_type_2 broadcast (2,2 | 0, 1e-309, 0.05) act=" +
                    std::to_string(active) + ": " + show(g));
        }
      }
    }
  }

  // 3. exp_mod_normal with lambda sigma large: the asymptotic branch never
  //    forms (lambda sigma)^2 or lambda (mu - y), which overflow where the
  //    density is finite. True values from mpmath (1400 digits); a partial
  //    that is a difference of terms near A is held to the bound with A.
  struct Big {
    In in;
    double lp, lpA, g[4], A[4];
  };
  const std::vector<Big> bigs = {
      {{{0.0}, {0.0}, {1.0}, {1e155}},
       -0.91893853320467274178,
       714.0,
       {1e-155, -1e-155, -1.0, 0.0},  // d/dlambda: 2e-465
       {1e-155, 1e-155, 1.0, 2e-155}},
      {{{0.0}, {0.0}, {1.0}, {1e308}},
       -0.91893853320467274178,
       1419.0,
       {1e-308, -1e-308, -1.0, 0.0},
       {1e-308, 1e-308, 1.0, 2e-308}},
      {{{0.0}, {0.0}, {2.0}, {1e308}},
       -1.6120857137646180512,
       1419.0,
       {2.5e-309, -2.5e-309, -0.5, 0.0},
       {1e-307, 1e-307, 1.0, 2e-308}},
      {{{1.0}, {0.0}, {1.0}, {1e155}},
       -1.4189385332046727418,
       714.0,
       {-1.0, 1.0, -2.0e-155, -9.9999999999999999e-311},
       {1.0, 1.0, 1.0, 2e-155}},
      {{{0.0}, {0.0}, {1e155}, {1e-155}},
       -358.24171105908634453,
       360.0,
       {5.251352761609812e-156, -5.251352761609812e-156,
        -5.2513527616098121e-156, 4.7486472383901878e+154},
       {1e-155, 1e-155, 1e-155, 1e155}},
  };
  for (const Big& b : bigs) {
    // Test scalar (n = 1), broadcast (y length 2, params scalar), and
    // expanded (all args length 2).
    for (int shape : {0, 1, 2}) {
      const int n = shape == 0 ? 1 : 2;
      In in = b.in;
      in[0].assign((size_t)n, b.in[0][0]);
      if (shape == 2) {
        for (int k = 1; k < 4; ++k) in[(size_t)k].assign(2, b.in[(size_t)k][0]);
      }
      for (unsigned active : {0u, 15u}) {
        const Call got = run_kernel(OP_EXP_MOD_NORMAL_LPDF, in,
                                    DensityMode{(uint8_t)active, false, false});
        char at[112];
        std::snprintf(at, sizeof at,
                      "exp_mod_normal (%g | 0, %g, %g) shape=%d act=%u",
                      b.in[0][0], b.in[2][0], b.in[3][0], shape, active);
        const std::string tag = at;
        check(got.error.empty() && within_tier(got.lp, n * b.lp, n * b.lpA),
              tag + " lp: " + show(got));
        if (!active || !got.error.empty()) continue;
        for (int k = 0; k < 4; ++k) {
          double g = 0.0;
          for (double x : got.grad[(size_t)k]) g += x;
          char msg[64];
          std::snprintf(msg, sizeof msg, " partial %d: %.17g", k, g);
          check(within_tier(g, n * b.g[k], n * b.A[k]), tag + msg);
        }
      }
    }
  }
  // Large |z| where 0.5 * z^2 is finite (-1.125e308) while z^2 overflows:
  // scalar, broadcast (y = {-1.5e154, 0}), and expanded shapes.
  {
    const double lp0 = -1.1250000000000002e308;
    const double z = 1.5e154;
    for (int shape : {0, 1, 2}) {
      In in = {
          shape == 0 ? std::vector<double>{-z} : std::vector<double>{-z, 0.0},
          shape == 2 ? std::vector<double>{0.0, 0.0} : std::vector<double>{0.0},
          shape == 2 ? std::vector<double>{1.0, 1.0} : std::vector<double>{1.0},
          shape == 2 ? std::vector<double>{1.0, 1.0}
                     : std::vector<double>{1.0}};
      for (unsigned active : {0u, 15u}) {
        const Call got = run_kernel(OP_EXP_MOD_NORMAL_LPDF, in,
                                    DensityMode{(uint8_t)active, false, false});
        const std::string tag = "exp_mod_normal (-1.5e154 | 0, 1, 1) shape=" +
                                std::to_string(shape) +
                                " act=" + std::to_string(active);
        check(got.error.empty() && close(got.lp, lp0, 1e-13),
              tag + " lp: " + show(got));
        if (!active || !got.error.empty()) continue;
        check(close(got.grad[0][0], z, 1e-13),
              tag + " dy[0]: " + std::to_string(got.grad[0][0]));
        double dmu = 0.0, dsig = 0.0, dlam = 0.0;
        for (double x : got.grad[1]) dmu += x;
        for (double x : got.grad[2]) dsig += x;
        for (double x : got.grad[3]) dlam += x;
        check(close(dmu, -z, 1e-13), tag + " dmu: " + std::to_string(dmu));
        check(dsig == INFINITY, tag + " dsig: " + std::to_string(dsig));
        const double want_dlam = shape == 0 ? 1.0 : 1.4748647238390185;
        check(close(dlam, want_dlam, 1e-12),
              tag + " dlam: " + std::to_string(dlam));
      }
    }
  }
  // x < 15 with lambda sigma above 1e150: ls (z + ls / 2) for the quadratic,
  // which is -inf past the double range rather than inf - inf = NaN.
  {
    const Call g =
        run_kernel(OP_EXP_MOD_NORMAL_LPDF, {{1e155}, {0.0}, {1.0}, {1e155}},
                   DensityMode{15, false, false});
    check(g.error.empty() && g.lp == -INFINITY,
          "exp_mod_normal (1e155 | 0, 1, 1e155) is -inf: " + show(g));
    const double ls = 1.3e154;
    const Call h =
        run_kernel(OP_EXP_MOD_NORMAL_LPDF, {{ls}, {0.0}, {1.0}, {ls}},
                   DensityMode{0, false, false});
    check(h.error.empty() && close(h.lp, -0.5 * ls * ls, 1e-13),
          "exp_mod_normal (1.3e154 | 0, 1, 1.3e154): " + show(h));
  }
}

// y against the reference t: NaN, an infinity and zero exactly (either sign
// of zero), anything else within `ulps` ULP of t (subnormal steps for a
// subnormal t), with t's sign.
bool ulp_near(double y, double t, double ulps) {
  if (std::isnan(t)) return std::isnan(y);
  if (std::isinf(t) || t == 0.0) return y == t;
  if (!std::isfinite(y) || std::signbit(y) != std::signbit(t)) return false;
  return ulps_from(y, t) <= ulps;
}

void test_packet_edges() {
  // Direct unit tests for block_exp, block_log1m, and block_erfc_pullback
  // across partial and full block widths (nb = 1, 4, 7, kB) and IEEE edges,
  // in ULP of the libm value (exp(-745) and erfc's slope past x = 26 are
  // subnormal, exp(-1000) and the slope at 30 are 0).
  for (int nb : {1, 4, 7, 64}) {
    alignas(64) double in[64] = {}, out[64] = {};
    // -745.0 is ~0.57 * denorm_min() (true IEEE 754 value = denorm_min();
    // MSVC UCRT std::exp(-745.0) flushes 1 ULP down to 0.0 while Eigen's
    // packet exp returns denorm_min()). Comparing against exact IEEE truth
    // for -745.0 and adding -740.0 (85 * denorm_min()) tests subnormals on
    // every platform without tripping ulp_near's exact-zero branch on UCRT.
    const double exp_vals[] = {-1000.0, -745.0, -740.0, -709.0, -1.0,
                               0.0,     1.0,    709.0,  1000.0};
    for (int i = 0; i < nb; ++i) in[i] = exp_vals[i % 9];
    stanli::stdlib::block_exp(in, out, nb);
    for (int i = 0; i < nb; ++i) {
      const double want = in[i] == -745.0
                              ? std::numeric_limits<double>::denorm_min()
                              : std::exp(in[i]);
      char msg[128];
      std::snprintf(msg, sizeof(msg), "block_exp nb=%d i=%d: %.17g want %.17g",
                    nb, i, out[i], want);
      check(ulp_near(out[i], want, 2), msg);
    }
    const double log1m_vals[] = {-1e10, -1.0, -0.0, 0.0, 0.5, 1.0 - 1e-12, 1.0};
    for (int i = 0; i < nb; ++i) in[i] = log1m_vals[i % 7];
    stanli::stdlib::block_log1m(in, out, nb);
    for (int i = 0; i < nb; ++i) {
      const double want = std::log1p(-in[i]);
      check(ulp_near(out[i], want, 2),
            "block_log1m nb=" + std::to_string(nb) + " i=" + std::to_string(i));
    }
    // block_erfc_pullback: both |x| <= 2 (fast path) and |x| > 2 up to 27
    // (Veltkamp-Dekker path) and |x| = 30 (underflow to -0.0).
    alignas(64) double seed[64] = {}, acc[64] = {};
    const double erfc_small[] = {-2.0, -1.5, -0.5, 0.0, 0.5, 1.5, 2.0};
    for (int i = 0; i < nb; ++i) {
      in[i] = erfc_small[i % 7];
      seed[i] = 1.5;
      acc[i] = 0.0;
    }
    stanli::stdlib::block_erfc_pullback(in, seed, acc, nb);
    for (int i = 0; i < nb; ++i) {
      const double want = seed[i] * stanli::erfc_slope(in[i]);
      check(ulp_near(acc[i], want, 2),
            "block_erfc_pullback small nb=" + std::to_string(nb) +
                " i=" + std::to_string(i));
    }
    const double erfc_large[] = {-27.0, -14.5, -2.5, 0.5,
                                 2.5,   14.5,  27.0, 30.0};
    for (int i = 0; i < nb; ++i) {
      in[i] = erfc_large[i % 8];
      seed[i] = 2.0;
      acc[i] = 0.0;
    }
    stanli::stdlib::block_erfc_pullback(in, seed, acc, nb);
    for (int i = 0; i < nb; ++i) {
      const double want = seed[i] * stanli::erfc_slope(in[i]);
      check(ulp_near(acc[i], want, 2),
            "block_erfc_pullback large nb=" + std::to_string(nb) +
                " i=" + std::to_string(i));
    }
  }
  // All-false, mixed, and all-true guard blocks (specialize_guards) under
  // both instantiations: kGrad = false through a values-only EvalState
  // (values_only(ctx), as Executor::forward_value_only runs it), and
  // kGrad = true with every argument autodiff. Each summed call matches the
  // sum of its scalar calls, and the values-only lp matches the gradient
  // call's.
  struct Guarded {
    const char* name;
    uint16_t op;
    std::vector<std::vector<double>> ys;
  };
  const std::vector<Guarded> guarded = {
      // exp_mod_normal: x >= 15 (mu - y large).
      {"exp_mod_normal",
       OP_EXP_MOD_NORMAL_LPDF,
       {{0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5},                    // false
        {0.0, -40.0, 1.0, -50.0, 2.0, -60.0, 3.0, 3.5},              // mixed
        {-40.0, -45.0, -50.0, -55.0, -60.0, -65.0, -70.0, -75.0}}},  // true
      // skew_normal: |x| > 4 and x >= 15.
      {"skew_normal",
       OP_SKEW_NORMAL_LPDF,
       {{0.0, 0.2, -0.2, 0.5, -0.5, 1.0, -1.0, 0.1},
        {0.0, -10.0, 0.5, -40.0, 1.0, -8.0, -50.0, 0.1},
        {-30.0, -35.0, -40.0, -45.0, -50.0, -55.0, -60.0, -65.0}}},
  };
  for (const Guarded& gd : guarded) {
    for (const auto& ys : gd.ys) {
      const In vec = {ys, {0.0}, {1.0}, {1.0}};
      const Call grad = run_kernel(gd.op, vec, DensityMode{15, false, false});
      double sum_lp = 0.0, sum_lp_vo = 0.0;
      for (size_t i = 0; i < ys.size(); ++i) {
        const In one = {{ys[i]}, {0.0}, {1.0}, {1.0}};
        const Call sc = run_kernel(gd.op, one, DensityMode{15, false, false});
        sum_lp += sc.lp;
        sum_lp_vo +=
            run_kernel(gd.op, one, DensityMode{15, false, false}, true).lp;
        check(
            grad.error.empty() && close(grad.grad[0][i], sc.grad[0][0], 1e-12),
            std::string(gd.name) + " guard block dy i=" + std::to_string(i));
      }
      check(grad.error.empty() && close(grad.lp, sum_lp, 1e-12),
            std::string(gd.name) + " guard block lp kGrad=true");
      for (unsigned active : {0u, 1u, 15u}) {
        const Call vo = run_kernel(
            gd.op, vec, DensityMode{(uint8_t)active, false, false}, true);
        const std::string tag =
            std::string(gd.name) +
            " guard block kGrad=false act=" + std::to_string(active);
        check(vo.error.empty() && close(vo.lp, sum_lp_vo, 1e-12),
              tag + " lp vs scalar sum: " + show(vo));
        check(vo.error.empty() && close(vo.lp, grad.lp, 1e-12),
              tag + " lp vs kGrad=true: " + show(vo));
      }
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
  test_codex_regressions();
  test_codex_r2_regressions();
  test_packet_edges();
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
