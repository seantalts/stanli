#ifndef STANLI_TESTS_TEST_STDLIB_DENSITY_COMMON_HPP
#define STANLI_TESTS_TEST_STDLIB_DENSITY_COMMON_HPP

#include <stanli/density_layout.hpp>
#include <stanli/density_registry.hpp>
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

namespace stdlib_density_test {

inline int failures = 0;
inline void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}
inline bool close(double a, double b, double rtol) {
  if (a == b) return true;
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  if (std::isinf(a) || std::isinf(b)) return false;
  return std::fabs(a - b) <= rtol * std::max({1.0, std::fabs(a), std::fabs(b)});
}
inline bool rel_close(double a, double b, double rtol, double atol = 0.0) {
  if (a == b) return true;
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  if (std::isinf(a) || std::isinf(b)) return false;
  return std::fabs(a - b) <=
         std::max(atol, rtol * std::max(std::fabs(a), std::fabs(b)));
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
inline Call run_kernel(uint16_t opcode,
                       const std::vector<std::vector<double>>& in,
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

struct VonMises {
  static constexpr const char* kName = "von_mises";
  static constexpr uint16_t kOp = OP_VON_MISES_LPDF;
  static constexpr int K = 3;
  template <bool P, class... A>
  static auto f(const A&... a) {
    return stan::math::von_mises_lpdf<P>(a...);
  }
  static constexpr double lo[K] = {-3.0, -3.0, 0.0}, hi[K] = {3.0, 3.0, 10.0};
  static In tail() {
    return {{0.2, -1.5, 0.0, 2.5, 1.0, -0.5},
            {-0.3, 1.2, 0.0, -2.5, 1.0, 0.5},
            {0.0, 1e-8, 7.75, 500.0, 1e5, 1e-15}};
  }
  static In outside() { return {}; }
  static std::vector<In> bad() {
    return {{{INFINITY}, {0.0}, {1.0}},   {{0.0, -INFINITY}, {0.0}, {1.0}},
            {{NAN}, {0.0}, {1.0}},        {{0.0}, {INFINITY}, {1.0}},
            {{0.0}, {0.0, NAN}, {1.0}},   {{0.0}, {0.0}, {-0.1}},
            {{0.0}, {0.0}, {1.0, -1e-9}}, {{0.0}, {0.0}, {INFINITY}},
            {{0.0}, {0.0}, {NAN}}};
  }
};

inline std::string show(const Call& c) {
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
inline bool same_call(const Call& got, const Call& want, unsigned active) {
  if (got.error != want.error) return false;
  if (!got.error.empty()) return true;
  if (!close(got.lp, want.lp, 1e-13)) return false;
  for (size_t k = 0; k < want.grad.size(); ++k)
    if ((active >> k) & 1)
      for (size_t i = 0; i < want.grad[k].size(); ++i)
        if (!close(got.grad[k][i], want.grad[k][i], 1e-12)) return false;
  return true;
}

inline bool same_grads(const Call& got, const Call& want, unsigned active) {
  if (got.error != want.error) return false;
  if (!got.error.empty()) return true;
  for (size_t k = 0; k < want.grad.size(); ++k)
    if ((active >> k) & 1)
      for (size_t i = 0; i < want.grad[k].size(); ++i)
        if (!close(got.grad[k][i], want.grad[k][i], 1e-12)) return false;
  return true;
}

// The opcodes whose kernel is written once in Stan (runtime/stdlib).
#define STANLI_STDLIB_OPCODE(op, ...) op,
inline constexpr uint16_t kStdlibOps[] = {
    STANLI_STDLIB_DENSITY_LIST(STANLI_STDLIB_OPCODE)};
inline constexpr uint16_t kStdlibLpmfOps[] = {
    STANLI_STDLIB_LPMF_LIST(STANLI_STDLIB_OPCODE)};
inline constexpr uint16_t kStdlibCdfOps[] = {
    STANLI_STDLIB_CDF_LIST(STANLI_STDLIB_OPCODE)};
#undef STANLI_STDLIB_OPCODE

// The default tier's bound (tools/hp/contract.py) with no floor: y is
// within 20 U S of the true value t, S = max(|t|, min(A, 2^19 |t|)), where
// A is the sum of the magnitudes of the terms (or of their partials) that
// form t. The ratio is |y - t| / (U S); with S = 0, y must be within 20
// subnormal steps of 0. A value with A > 2^19 |t| is ill-conditioned: the
// contract holds it to 20 U A, without the cap, and reports it as such.
inline constexpr double kU = 0x1p-53, kBound = 20, kKappaCap = 0x1p19;
inline double tier_ratio(double y, double t, double A, bool capped = true) {
  if (y == t) return 0;
  if (!std::isfinite(y)) return INFINITY;
  const double S = std::max(std::fabs(t),
                            capped ? std::min(A, kKappaCap * std::fabs(t)) : A);
  if (S == 0) return std::fabs(y) / std::numeric_limits<double>::denorm_min();
  return std::fabs(y - t) / (kU * S);
}
enum class Verdict { kPass, kIllConditioned, kOver };
inline Verdict verdict(double y, double t, double A) {
  if (tier_ratio(y, t, A) <= kBound) return Verdict::kPass;
  if (A > kKappaCap * std::fabs(t) && tier_ratio(y, t, A, false) <= kBound)
    return Verdict::kIllConditioned;
  return Verdict::kOver;
}
// |y - t| in ULP of t.
inline double ulps_from(double y, double t) {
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

template <class R>
void test_accuracy();
template <class R>
void test_family();
template <class R>
void test_ieee_edges();
void test_overflow_to_neg_inf();

}  // namespace stdlib_density_test

#endif  // STANLI_TESTS_TEST_STDLIB_DENSITY_COMMON_HPP
