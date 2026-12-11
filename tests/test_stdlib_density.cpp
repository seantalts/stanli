// The Stan standard-library densities (runtime/stdlib): the kernel of each
// opcode against true values at the points of
// tools/stdlib_emit/density_points.py (tails and near-cancellation regions
// included); and against Stan Math per argument shape, activity mask,
// propto, the elementwise mode, the support and the argument checks.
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

namespace stanli::dens {
void bernoulli_fwd(KernelCtx&);
void bernoulli_logit_fwd(KernelCtx&);
void binomial_fwd(KernelCtx&);
void binomial_logit_fwd(KernelCtx&);
}  // namespace stanli::dens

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
bool rel_close(double a, double b, double rtol, double atol = 0.0) {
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
constexpr uint16_t kStdlibLpmfOps[] = {
    STANLI_STDLIB_LPMF_LIST(STANLI_STDLIB_OPCODE)};
constexpr uint16_t kStdlibLpmfInlineOps[] = {
    STANLI_STDLIB_LPMF_INLINE_ONLY_LIST(STANLI_STDLIB_OPCODE)};
constexpr uint16_t kStdlibCdfOps[] = {
    STANLI_STDLIB_CDF_LIST(STANLI_STDLIB_OPCODE)};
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
  for (uint16_t op :
       {OP_POISSON_LPMF, OP_POISSON_LOG_LPMF, OP_NEG_BINOMIAL_2_LPMF,
        OP_NEG_BINOMIAL_2_LOG_LPMF, OP_NEG_BINOMIAL_LPMF,
        OP_BETA_NEG_BINOMIAL_LPMF, OP_YULE_SIMON_LPMF, OP_BETA_BINOMIAL_LPMF})
    check(
        std::find(std::begin(kStdlibLpmfOps), std::end(kStdlibLpmfOps), op) !=
            std::end(kStdlibLpmfOps),
        "opcode " + std::to_string(op) + " is a standard-library LPMF kernel");
  const std::pair<uint16_t, void (*)(KernelCtx&)> native_inline_lpmfs[] = {
      {OP_BERNOULLI_LPMF, &dens::bernoulli_fwd},
      {OP_BERNOULLI_LOGIT_LPMF, &dens::bernoulli_logit_fwd},
      {OP_BINOMIAL_LPMF, &dens::binomial_fwd},
      {OP_BINOMIAL_LOGIT_LPMF, &dens::binomial_logit_fwd},
  };
  for (const auto& [op, expected_fwd] : native_inline_lpmfs) {
    check(std::find(std::begin(kStdlibLpmfInlineOps),
                    std::end(kStdlibLpmfInlineOps),
                    op) != std::end(kStdlibLpmfInlineOps),
          "opcode " + std::to_string(op) +
              " is an inline-only standard-library LPMF");
    check(std::find(std::begin(kStdlibLpmfOps), std::end(kStdlibLpmfOps), op) ==
              std::end(kStdlibLpmfOps),
          "opcode " + std::to_string(op) +
              " is not registered as a generated stdlib LPMF kernel");
    ir::KernelSite site;
    const std::vector<int32_t> idata =
        (op == OP_BINOMIAL_LPMF || op == OP_BINOMIAL_LOGIT_LPMF)
            ? std::vector<int32_t>{1, 1, 1, 1, 0}
            : std::vector<int32_t>{1, 0};
    check(ir::bind_kernel_site(op, DensityMode{1, false, false}.byte(), {2}, 1,
                               idata, nullptr, &site) &&
              site.forward == expected_fwd,
          "opcode " + std::to_string(op) +
              " binds vector CallKernel to native C++ forward");
  }
}

Call run_lpmf_kernel(uint16_t opcode, const std::vector<int32_t>& idata,
                     const In& real_in, DensityMode mode,
                     const LpmfNormCache* norm = nullptr) {
  Call c;
  std::vector<int64_t> lens;
  int64_t N = 1;
  for (const auto& v : real_in) {
    lens.push_back((int64_t)v.size());
    N = std::max<int64_t>(N, (int64_t)v.size());
  }
  if (!idata.empty() && mode.elementwise) N = std::max<int64_t>(N, 1);
  // Determine N from idata when elementwise.
  int64_t out_len = 1;
  if (mode.elementwise) {
    IntGroups groups;
    if (opcode == OP_BINOMIAL_LPMF || opcode == OP_BINOMIAL_LOGIT_LPMF ||
        opcode == OP_BETA_BINOMIAL_LPMF) {
      groups = int_groups(idata.data(), (int64_t)idata.size(), 2);
      out_len = std::max({N, groups.group[0].count, groups.group[1].count});
    } else {
      out_len = std::max<int64_t>(N, (int64_t)idata.size());
    }
  }
  ir::KernelSite site;
  if (!ir::bind_kernel_site(opcode, mode.byte(), lens, out_len, idata, nullptr,
                            &site)) {
    c.error = "no kernel";
    return c;
  }
  KernelCtx ctx;
  ctx.n_in = (int)real_in.size();
  for (size_t k = 0; k < real_in.size(); ++k)
    ctx.in[k] = {const_cast<double*>(real_in[k].data()), lens[k]};
  ctx.idata = idata.empty() ? nullptr : idata.data();
  ctx.n_idata = (int64_t)idata.size();
  ctx.udata = norm;
  std::vector<double> out((size_t)std::max<int64_t>(1, out_len)),
      scratch((size_t)std::max<int64_t>(
          1, mode.elementwise ? ((int64_t)real_in.size() + 1) * out_len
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
  c.grad.resize(real_in.size());
  for (size_t k = 0; k < real_in.size(); ++k) {
    c.grad[k].assign(real_in[k].size(), 0.0);
    ctx.in_adj[k] = {mode.is_active((int)k) ? c.grad[k].data() : nullptr,
                     lens[k]};
  }
  std::vector<double> seeds((size_t)std::max<int64_t>(1, out_len), 1.0);
  ctx.out_adj = 1.0;
  ctx.out_adj_vec = {seeds.data(), out_len};
  site.backward(ctx);
  c.lp = mode.elementwise ? 0.0 : out[0];
  c.elt = out;
  return c;
}

std::vector<int32_t> pack_two_int(const std::vector<int32_t>& a, bool sa,
                                  const std::vector<int32_t>& b, bool sb) {
  std::vector<int32_t> id;
  append_int_group(id, a.data(), (int64_t)a.size());
  append_int_group(id, b.data(), (int64_t)b.size());
  id.push_back((sa ? 1 : 0) | (sb ? 2 : 0));
  return id;
}

template <int kR, class Fn>
Call stan_lpmf_1int(const std::vector<int32_t>& y, const In& real_in,
                    unsigned active, bool propto, Fn&& fn) {
  using stan::math::var;
  Call c;
  std::vector<std::vector<var>> vars(real_in.size());
  for (size_t k = 0; k < real_in.size(); ++k)
    for (double x : real_in[k]) vars[k].push_back(var(x));
  try {
    Eigen::VectorXi yv((Eigen::Index)y.size());
    for (size_t i = 0; i < y.size(); ++i) yv((Eigen::Index)i) = y[i];
    const auto as = [&](size_t k, auto tag) {
      using T = decltype(tag);
      Eigen::Matrix<T, -1, 1> v((Eigen::Index)real_in[k].size());
      for (size_t i = 0; i < real_in[k].size(); ++i) {
        if constexpr (std::is_same_v<T, var>)
          v((Eigen::Index)i) = vars[k][i];
        else
          v((Eigen::Index)i) = real_in[k][i];
      }
      return v;
    };
    const auto pick = [&](size_t k, auto&& f) {
      const bool act = (active >> k) & 1, one = real_in[k].size() == 1;
      if (act && one)
        f(vars[k][0]);
      else if (act)
        f(as(k, var()));
      else if (one)
        f(real_in[k][0]);
      else
        f(as(k, 0.0));
    };
    var lp;
    const auto call_y = [&](const auto&... r) {
      if (y.size() == 1)
        lp = var(0.0) + fn(y[0], r..., propto);
      else
        lp = var(0.0) + fn(yv, r..., propto);
    };
    if constexpr (kR == 1)
      pick(0, [&](const auto& a) { call_y(a); });
    else if constexpr (kR == 2)
      pick(0, [&](const auto& a) {
        pick(1, [&](const auto& b) { call_y(a, b); });
      });
    else
      pick(0, [&](const auto& a) {
        pick(1, [&](const auto& b) {
          pick(2, [&](const auto& d) { call_y(a, b, d); });
        });
      });
    lp.grad();
    c.lp = lp.val();
    c.grad.resize(real_in.size());
    for (size_t k = 0; k < real_in.size(); ++k)
      for (size_t i = 0; i < real_in[k].size(); ++i)
        c.grad[k].push_back(((active >> k) & 1) ? vars[k][i].adj() : 0.0);
  } catch (const std::exception& e) {
    c.error = e.what();
  }
  stan::math::recover_memory();
  return c;
}

template <int kR, class Fn>
Call stan_lpmf_2int(const std::vector<int32_t>& n,
                    const std::vector<int32_t>& N, const In& real_in,
                    unsigned active, bool propto, Fn&& fn) {
  using stan::math::var;
  Call c;
  std::vector<std::vector<var>> vars(real_in.size());
  for (size_t k = 0; k < real_in.size(); ++k)
    for (double x : real_in[k]) vars[k].push_back(var(x));
  try {
    Eigen::VectorXi nv((Eigen::Index)n.size()), Nv((Eigen::Index)N.size());
    for (size_t i = 0; i < n.size(); ++i) nv((Eigen::Index)i) = n[i];
    for (size_t i = 0; i < N.size(); ++i) Nv((Eigen::Index)i) = N[i];
    const auto as = [&](size_t k, auto tag) {
      using T = decltype(tag);
      Eigen::Matrix<T, -1, 1> v((Eigen::Index)real_in[k].size());
      for (size_t i = 0; i < real_in[k].size(); ++i) {
        if constexpr (std::is_same_v<T, var>)
          v((Eigen::Index)i) = vars[k][i];
        else
          v((Eigen::Index)i) = real_in[k][i];
      }
      return v;
    };
    const auto pick = [&](size_t k, auto&& f) {
      const bool act = (active >> k) & 1, one = real_in[k].size() == 1;
      if (act && one)
        f(vars[k][0]);
      else if (act)
        f(as(k, var()));
      else if (one)
        f(real_in[k][0]);
      else
        f(as(k, 0.0));
    };
    var lp;
    const auto call_nN = [&](const auto&... r) {
      if (n.size() == 1 && N.size() == 1)
        lp = var(0.0) + fn(n[0], N[0], r..., propto);
      else if (n.size() == 1)
        lp = var(0.0) + fn(n[0], Nv, r..., propto);
      else if (N.size() == 1)
        lp = var(0.0) + fn(nv, N[0], r..., propto);
      else
        lp = var(0.0) + fn(nv, Nv, r..., propto);
    };
    if constexpr (kR == 1)
      pick(0, [&](const auto& a) { call_nN(a); });
    else
      pick(0, [&](const auto& a) {
        pick(1, [&](const auto& b) { call_nN(a, b); });
      });
    lp.grad();
    c.lp = lp.val();
    c.grad.resize(real_in.size());
    for (size_t k = 0; k < real_in.size(); ++k)
      for (size_t i = 0; i < real_in[k].size(); ++i)
        c.grad[k].push_back(((active >> k) & 1) ? vars[k][i].adj() : 0.0);
  } catch (const std::exception& e) {
    c.error = e.what();
  }
  stan::math::recover_memory();
  return c;
}

void test_lpmfs() {
  std::mt19937_64 rng(42);
  auto check_1int = [&](auto kRTag, const char* name, uint16_t op, int ylo,
                        int yhi,
                        const std::vector<std::pair<double, double>>& rbounds,
                        auto stan_fn) {
    constexpr int kR = decltype(kRTag)::value;
    for (int n : {0, 1, 8, 37, 64, 65}) {
      for (int shape = 0; shape < (1 << (1 + kR)); ++shape) {
        if (n == 0 && shape == 0) continue;
        if (n == 1 && shape != 0 && shape != (1 << (1 + kR)) - 1) continue;
        std::uniform_int_distribution<int32_t> uy(ylo, yhi);
        std::vector<int32_t> y((shape & 1) ? (size_t)n : 1);
        for (int32_t& v : y) v = uy(rng);
        In rin((size_t)kR);
        for (int r = 0; r < kR; ++r) {
          std::uniform_real_distribution<double> u(rbounds[(size_t)r].first,
                                                   rbounds[(size_t)r].second);
          rin[(size_t)r].resize(((shape >> (1 + r)) & 1) ? (size_t)n : 1);
          for (double& x : rin[(size_t)r]) x = u(rng);
        }
        for (unsigned act = 0; act < (1u << kR); ++act) {
          for (bool propto : {false, true}) {
            const DensityMode dm{(uint8_t)act, false, propto};
            const Call got = run_lpmf_kernel(op, y, rin, dm);
            const Call want = stan_lpmf_1int<kR>(y, rin, act, propto, stan_fn);
            const std::string tag =
                std::string(name) + " n=" + std::to_string(n) +
                " sh=" + std::to_string(shape) + " act=" + std::to_string(act) +
                " p=" + std::to_string(propto);
            bool ok = got.error == want.error;
            if (ok && got.error.empty()) {
              ok = close(got.lp, want.lp, 1e-13);
              for (size_t k = 0; ok && k < want.grad.size(); ++k)
                if ((act >> k) & 1)
                  for (size_t i = 0; ok && i < want.grad[k].size(); ++i)
                    ok = close(got.grad[k][i], want.grad[k][i], 1e-12);
            }
            check(ok, tag + " got=" + show(got) + " want=" + show(want));
            // Verify LpmfNormCache parity (Default + Fast) when !propto.
            if (!propto && n > 0 &&
                (op == OP_POISSON_LPMF || op == OP_POISSON_LOG_LPMF)) {
              std::vector<int64_t> ilens;
              for (const auto& rv : rin) ilens.push_back((int64_t)rv.size());
              const bool expect_cache =
                  ilens[0] == 1 || (int64_t)y.size() == ilens[0];
              for (bool fast : {false, true}) {
                auto cache =
                    build_lpmf_norm_cache(op, dm.byte(), ilens.data(), kR, 1,
                                          y.data(), (int64_t)y.size(), fast);
                if (expect_cache)
                  check(cache != nullptr,
                        tag + " norm(fast=" + std::to_string(fast) +
                            ") expected non-null cache");
                if (cache) {
                  const Call cgot =
                      run_lpmf_kernel(op, y, rin, dm, cache.get());
                  check(same_call(cgot, want, act),
                        tag + " norm(fast=" + std::to_string(fast) +
                            ") got=" + show(cgot) + " want=" + show(want));
                }
              }
            }
          }
        }
      }
    }
  };

  check_1int(std::integral_constant<int, 1>{}, "bernoulli", OP_BERNOULLI_LPMF,
             0, 1, {{0.05, 0.95}}, [](const auto& y, const auto& t, bool p) {
               return p ? stan::math::bernoulli_lpmf<true>(y, t)
                        : stan::math::bernoulli_lpmf<false>(y, t);
             });
  check_1int(std::integral_constant<int, 1>{}, "bernoulli_logit",
             OP_BERNOULLI_LOGIT_LPMF, 0, 1, {{-5.0, 5.0}},
             [](const auto& y, const auto& a, bool p) {
               return p ? stan::math::bernoulli_logit_lpmf<true>(y, a)
                        : stan::math::bernoulli_logit_lpmf<false>(y, a);
             });
  check_1int(std::integral_constant<int, 1>{}, "poisson", OP_POISSON_LPMF, 0,
             20, {{0.1, 15.0}}, [](const auto& y, const auto& l, bool p) {
               return p ? stan::math::poisson_lpmf<true>(y, l)
                        : stan::math::poisson_lpmf<false>(y, l);
             });
  check_1int(std::integral_constant<int, 1>{}, "poisson_log",
             OP_POISSON_LOG_LPMF, 0, 20, {{-3.0, 3.0}},
             [](const auto& y, const auto& a, bool p) {
               return p ? stan::math::poisson_log_lpmf<true>(y, a)
                        : stan::math::poisson_log_lpmf<false>(y, a);
             });
  check_1int(std::integral_constant<int, 2>{}, "neg_binomial_2",
             OP_NEG_BINOMIAL_2_LPMF, 0, 20, {{0.2, 10.0}, {0.2, 10.0}},
             [](const auto& y, const auto& m, const auto& ph, bool p) {
               return p ? stan::math::neg_binomial_2_lpmf<true>(y, m, ph)
                        : stan::math::neg_binomial_2_lpmf<false>(y, m, ph);
             });
  check_1int(std::integral_constant<int, 2>{}, "neg_binomial_2_log",
             OP_NEG_BINOMIAL_2_LOG_LPMF, 0, 20, {{-3.0, 3.0}, {0.2, 10.0}},
             [](const auto& y, const auto& e, const auto& ph, bool p) {
               return p ? stan::math::neg_binomial_2_log_lpmf<true>(y, e, ph)
                        : stan::math::neg_binomial_2_log_lpmf<false>(y, e, ph);
             });
  check_1int(std::integral_constant<int, 2>{}, "neg_binomial",
             OP_NEG_BINOMIAL_LPMF, 0, 20, {{0.2, 10.0}, {0.2, 10.0}},
             [](const auto& y, const auto& a, const auto& b, bool p) {
               return p ? stan::math::neg_binomial_lpmf<true>(y, a, b)
                        : stan::math::neg_binomial_lpmf<false>(y, a, b);
             });
  check_1int(
      std::integral_constant<int, 3>{}, "beta_neg_binomial",
      OP_BETA_NEG_BINOMIAL_LPMF, 0, 15, {{0.5, 5.0}, {0.5, 5.0}, {0.5, 5.0}},
      [](const auto& y, const auto& r, const auto& a, const auto& b, bool p) {
        return p ? stan::math::beta_neg_binomial_lpmf<true>(y, r, a, b)
                 : stan::math::beta_neg_binomial_lpmf<false>(y, r, a, b);
      });
  check_1int(std::integral_constant<int, 1>{}, "yule_simon", OP_YULE_SIMON_LPMF,
             1, 20, {{0.2, 10.0}}, [](const auto& y, const auto& a, bool p) {
               return p ? stan::math::yule_simon_lpmf<true>(y, a)
                        : stan::math::yule_simon_lpmf<false>(y, a);
             });

  auto check_2int = [&](auto kRTag, const char* name, uint16_t op,
                        const std::vector<std::pair<double, double>>& rbounds,
                        auto stan_fn) {
    constexpr int kR = decltype(kRTag)::value;
    for (int len : {1, 8, 64, 65}) {
      for (int shape = 0; shape < (1 << (2 + kR)); ++shape) {
        if (len == 1 && shape != 0 && shape != (1 << (2 + kR)) - 1) continue;
        const bool vn = (shape & 1) != 0;
        const bool vN = (shape & 2) != 0;
        std::vector<int32_t> n(vn ? (size_t)len : 1), N(vN ? (size_t)len : 1);
        for (size_t i = 0; i < N.size(); ++i) N[i] = 5 + (int32_t)(rng() % 15);
        for (size_t i = 0; i < n.size(); ++i) {
          const int32_t max_n = vN ? (vn ? N[i] : 5) : N[0];
          n[i] = (int32_t)(rng() % (uint64_t)(max_n + 1));
        }
        const std::vector<int32_t> idata = pack_two_int(n, !vn, N, !vN);
        In rin((size_t)kR);
        for (int r = 0; r < kR; ++r) {
          std::uniform_real_distribution<double> u(rbounds[(size_t)r].first,
                                                   rbounds[(size_t)r].second);
          rin[(size_t)r].resize(((shape >> (2 + r)) & 1) ? (size_t)len : 1);
          for (double& x : rin[(size_t)r]) x = u(rng);
        }
        for (unsigned act = 0; act < (1u << kR); ++act) {
          for (bool propto : {false, true}) {
            const DensityMode dm{(uint8_t)act, false, propto};
            const Call got = run_lpmf_kernel(op, idata, rin, dm);
            const Call want =
                stan_lpmf_2int<kR>(n, N, rin, act, propto, stan_fn);
            const std::string tag =
                std::string(name) + " len=" + std::to_string(len) +
                " sh=" + std::to_string(shape) + " act=" + std::to_string(act) +
                " p=" + std::to_string(propto);
            bool ok = got.error == want.error;
            if (ok && got.error.empty()) {
              ok = close(got.lp, want.lp, 1e-13);
              for (size_t k = 0; ok && k < want.grad.size(); ++k)
                if ((act >> k) & 1)
                  for (size_t i = 0; ok && i < want.grad[k].size(); ++i)
                    ok = close(got.grad[k][i], want.grad[k][i], 1e-12);
            }
            check(ok, tag + " got=" + show(got) + " want=" + show(want));
            if (!propto) {
              std::vector<int64_t> ilens;
              for (const auto& rv : rin) ilens.push_back((int64_t)rv.size());
              for (bool fast : {false, true}) {
                auto cache = build_lpmf_norm_cache(op, dm.byte(), ilens.data(),
                                                   kR, 1, idata.data(),
                                                   (int64_t)idata.size(), fast);
                check(cache != nullptr,
                      tag + " norm(fast=" + std::to_string(fast) +
                          ") expected non-null cache");
                if (cache) {
                  const Call cgot =
                      run_lpmf_kernel(op, idata, rin, dm, cache.get());
                  check(same_call(cgot, want, act),
                        tag + " norm(fast=" + std::to_string(fast) +
                            ") got=" + show(cgot) + " want=" + show(want));
                }
              }
            }
          }
        }
      }
    }
  };

  check_2int(std::integral_constant<int, 1>{}, "binomial", OP_BINOMIAL_LPMF,
             {{0.05, 0.95}},
             [](const auto& n, const auto& N, const auto& t, bool p) {
               return p ? stan::math::binomial_lpmf<true>(n, N, t)
                        : stan::math::binomial_lpmf<false>(n, N, t);
             });
  check_2int(std::integral_constant<int, 1>{}, "binomial_logit",
             OP_BINOMIAL_LOGIT_LPMF, {{-5.0, 5.0}},
             [](const auto& n, const auto& N, const auto& a, bool p) {
               return p ? stan::math::binomial_logit_lpmf<true>(n, N, a)
                        : stan::math::binomial_logit_lpmf<false>(n, N, a);
             });
  check_2int(
      std::integral_constant<int, 2>{}, "beta_binomial", OP_BETA_BINOMIAL_LPMF,
      {{0.5, 5.0}, {0.5, 5.0}},
      [](const auto& n, const auto& N, const auto& a, const auto& b, bool p) {
        return p ? stan::math::beta_binomial_lpmf<true>(n, N, a, b)
                 : stan::math::beta_binomial_lpmf<false>(n, N, a, b);
      });

  // LPMF IEEE and boundary edges.
  {
    // bernoulli boundary probabilities: no 0/0 NaN in AD.
    const Call b0 = run_lpmf_kernel(OP_BERNOULLI_LPMF, {0}, {{0.0}},
                                    DensityMode{1, false, false});
    check(b0.error.empty() && b0.lp == 0.0 && b0.grad[0][0] == -1.0,
          "bernoulli(0 | 0): " + show(b0));
    const Call b1 = run_lpmf_kernel(OP_BERNOULLI_LPMF, {1}, {{1.0}},
                                    DensityMode{1, false, false});
    check(b1.error.empty() && b1.lp == 0.0 && b1.grad[0][0] == 1.0,
          "bernoulli(1 | 1): " + show(b1));
    // bernoulli_logit deep tails (|z| > 20) and +-inf.
    const Call bl_neg = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {1}, {{-30.0}},
                                        DensityMode{1, false, false});
    check(bl_neg.error.empty() &&
              close(bl_neg.lp, -30.0 - std::log1p(std::exp(-30.0)), 1e-15) &&
              close(bl_neg.grad[0][0], 1.0 / (1.0 + std::exp(-30.0)), 1e-15),
          "bernoulli_logit(1 | -30): " + show(bl_neg));
    const Call bl_inf =
        run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {1}, {{-INFINITY}},
                        DensityMode{1, false, false});
    check(bl_inf.error.empty() && bl_inf.lp == -INFINITY &&
              bl_inf.grad[0][0] == 1.0,
          "bernoulli_logit(1 | -inf): " + show(bl_inf));
    // poisson_log(0 | -inf) == 0, grad == 0; poisson_log(1 | -inf) == -inf.
    const Call pl0 = run_lpmf_kernel(OP_POISSON_LOG_LPMF, {0}, {{-INFINITY}},
                                     DensityMode{1, false, false});
    check(pl0.error.empty() && pl0.lp == 0.0 && pl0.grad[0][0] == 0.0,
          "poisson_log(0 | -inf): " + show(pl0));
    const Call pl1 = run_lpmf_kernel(OP_POISSON_LOG_LPMF, {1}, {{-INFINITY}},
                                     DensityMode{1, false, false});
    check(pl1.error.empty() && pl1.lp == -INFINITY && pl1.grad[0][0] == 0.0,
          "poisson_log(1 | -inf): " + show(pl1));
    // neg_binomial_2 huge/subnormal scales stay finite.
    const Call nb_hi =
        run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {5}, {{1e308}, {1e308}},
                        DensityMode{3, false, false});
    check(nb_hi.error.empty() && std::isfinite(nb_hi.lp),
          "neg_binomial_2(5 | 1e308, 1e308): " + show(nb_hi));
    // neg_binomial_2_log at eta = 0 and eta = 500.
    const Call nbl0 =
        run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, {3}, {{0.0}, {1.0}},
                        DensityMode{3, false, false});
    const Call nbl0_ref = stan_lpmf_1int<2>(
        {3}, {{0.0}, {1.0}}, 3, false,
        [](const auto& y, const auto& e, const auto& ph, bool p) {
          return p ? stan::math::neg_binomial_2_log_lpmf<true>(y, e, ph)
                   : stan::math::neg_binomial_2_log_lpmf<false>(y, e, ph);
        });
    check(same_call(nbl0, nbl0_ref, 3),
          "neg_binomial_2_log(3 | 0, 1): " + show(nbl0));
    // binomial(0 | 0, 0.5) == 0, grad == 0; beta_binomial out of support ->
    // -inf.
    const Call bin0 =
        run_lpmf_kernel(OP_BINOMIAL_LPMF, pack_two_int({0}, true, {0}, true),
                        {{0.5}}, DensityMode{1, false, false});
    check(bin0.error.empty() && bin0.lp == 0.0 && bin0.grad[0][0] == 0.0,
          "binomial(0 | 0, 0.5): " + show(bin0));
    const Call bb_out = run_lpmf_kernel(
        OP_BETA_BINOMIAL_LPMF, pack_two_int({5}, true, {3}, true),
        {{1.0}, {2.0}}, DensityMode{3, false, false});
    check(bb_out.error.empty() && bb_out.lp == -INFINITY &&
              bb_out.grad[0][0] == 0.0 && bb_out.grad[1][0] == 0.0,
          "beta_binomial(5 | 3, 1, 2) support: " + show(bb_out));

    // binomial_logit positive-tail and negative-tail gradients across vector,
    // elementwise, and shared-logit paths (regression for n - N*exp(log_p)
    // cancelling to 0 when n == N and logit > 37).
    {
      const double want_g40 = std::exp(-40.0) / (1.0 + std::exp(-40.0));
      const double want_g50 = std::exp(-50.0) / (1.0 + std::exp(-50.0));
      const std::vector<int32_t> id_pos =
          pack_two_int({1, 1}, false, {1, 1}, false);
      const Call bl_vec =
          run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_pos, {{40.0, 50.0}},
                          DensityMode{1, false, false});
      check(bl_vec.error.empty() && bl_vec.grad[0][0] > 0.0 &&
                bl_vec.grad[0][1] > 0.0 &&
                rel_close(bl_vec.grad[0][0], want_g40, 1e-12) &&
                rel_close(bl_vec.grad[0][1], want_g50, 1e-12),
            "binomial_logit pos-tail vector grad: " + show(bl_vec));

      const Call bl_elt =
          run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_pos, {{40.0, 50.0}},
                          DensityMode{1, true, false});
      check(bl_elt.error.empty() && bl_elt.grad[0][0] > 0.0 &&
                bl_elt.grad[0][1] > 0.0 &&
                rel_close(bl_elt.grad[0][0], want_g40, 1e-12) &&
                rel_close(bl_elt.grad[0][1], want_g50, 1e-12),
            "binomial_logit pos-tail elt grad: " + show(bl_elt));

      const int64_t ilen1[1] = {1};
      auto cache_pos = build_lpmf_norm_cache(
          OP_BINOMIAL_LOGIT_LPMF, DensityMode{1, false, false}.byte(), ilen1, 1,
          1, id_pos.data(), (int64_t)id_pos.size(), false);
      check(cache_pos != nullptr, "binomial_logit pos-tail cache created");
      for (const LpmfNormCache* cptr :
           std::vector<const LpmfNormCache*>{nullptr, cache_pos.get()}) {
        const Call bl_sc40 =
            run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_pos, {{40.0}},
                            DensityMode{1, false, false}, cptr);
        const Call bl_sc50 =
            run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_pos, {{50.0}},
                            DensityMode{1, false, false}, cptr);
        check(bl_sc40.error.empty() && bl_sc40.grad[0][0] > 0.0 &&
                  rel_close(bl_sc40.grad[0][0], 2.0 * want_g40, 1e-12),
              "binomial_logit pos-tail shared a=40: " + show(bl_sc40));
        check(bl_sc50.error.empty() && bl_sc50.grad[0][0] > 0.0 &&
                  rel_close(bl_sc50.grad[0][0], 2.0 * want_g50, 1e-12),
              "binomial_logit pos-tail shared a=50: " + show(bl_sc50));
      }

      const std::vector<int32_t> id_neg =
          pack_two_int({0, 0}, false, {1, 1}, false);
      const Call bl_neg_vec =
          run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_neg, {{-40.0, -50.0}},
                          DensityMode{1, false, false});
      check(bl_neg_vec.error.empty() && bl_neg_vec.grad[0][0] < 0.0 &&
                bl_neg_vec.grad[0][1] < 0.0 &&
                rel_close(bl_neg_vec.grad[0][0], -want_g40, 1e-12) &&
                rel_close(bl_neg_vec.grad[0][1], -want_g50, 1e-12),
            "binomial_logit neg-tail vector grad: " + show(bl_neg_vec));

      // Aggregate counts exceeding 2^53 with a single failure at large positive
      // logit: integer failure count must stay exact (-1.0) rather than
      // cancelling after converting sum_N and sum_n to double.
      {
        constexpr int kHugeLen = 4194308;
        constexpr int32_t kMaxN = 2147483647;
        std::vector<int32_t> n_big((size_t)kHugeLen, kMaxN);
        n_big[0] = kMaxN - 1;
        const std::vector<int32_t> id_huge =
            pack_two_int(n_big, false, {kMaxN}, true);
        const Call bl_huge =
            run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_huge, {{100.0}},
                            DensityMode{1, false, true});
        check(
            bl_huge.error.empty() && rel_close(bl_huge.grad[0][0], -1.0, 1e-12),
            "binomial_logit >2^53 aggregate count 1 failure: " + show(bl_huge));
      }

      // Deep tail underflow before count multiplication: n = N = 1e9 at
      // logit = 746 (exp(-746) underflows to 0, but 1e9 * exp(-746) ~
      // 1.038e-315 is representable and scales cleanly).
      {
        constexpr int32_t kBigN = 1000000000;
        const double want_mag = std::exp(std::log((double)kBigN) - 746.0);
        const std::vector<int32_t> id_u1 =
            pack_two_int({kBigN}, true, {kBigN}, true);
        const Call bl_u_sc =
            run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_u1, {{746.0}},
                            DensityMode{1, false, false});
        check(bl_u_sc.error.empty() && bl_u_sc.lp < 0.0 &&
                  bl_u_sc.grad[0][0] > 0.0 &&
                  rel_close(bl_u_sc.lp, -want_mag, 1e-10) &&
                  rel_close(bl_u_sc.grad[0][0], want_mag, 1e-10),
              "binomial_logit deep-tail count-scaled shared: " + show(bl_u_sc));

        const std::vector<int32_t> id_u2 =
            pack_two_int({kBigN, kBigN}, false, {kBigN, kBigN}, false);
        const Call bl_u_vec =
            run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_u2, {{746.0, 746.0}},
                            DensityMode{1, false, false});
        check(
            bl_u_vec.error.empty() && bl_u_vec.lp < 0.0 &&
                bl_u_vec.grad[0][0] > 0.0 && bl_u_vec.grad[0][1] > 0.0 &&
                rel_close(bl_u_vec.lp, -2.0 * want_mag, 1e-10) &&
                rel_close(bl_u_vec.grad[0][0], want_mag, 1e-10) &&
                rel_close(bl_u_vec.grad[0][1], want_mag, 1e-10),
            "binomial_logit deep-tail count-scaled vector: " + show(bl_u_vec));

        // Aggregate across many observations whose individual terms underflow
        // to 0 at t = 766, while the sum over M = 1,000,000 is representable.
        constexpr int kM = 1000000;
        const double want_agg =
            std::exp(std::log((double)kM * (double)kBigN) - 766.0);
        const std::vector<int32_t> id_agg = pack_two_int(
            std::vector<int32_t>((size_t)kM, kBigN), false, {kBigN}, true);
        for (bool propto : {false, true}) {
          const Call bl_agg =
              run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_agg, {{766.0}},
                              DensityMode{1, false, propto});
          check(bl_agg.error.empty() && bl_agg.lp < 0.0 &&
                    bl_agg.grad[0][0] > 0.0 &&
                    rel_close(bl_agg.lp, -want_agg, 1e-10) &&
                    rel_close(bl_agg.grad[0][0], want_agg, 1e-10),
                std::string("binomial_logit deep-tail aggregate p=") +
                    std::to_string(propto) + ": " + show(bl_agg));
        }
      }

      // Empty-input check order: valid empty inputs return 0, invalid
      // probabilities still reject, and inconsistent sizes take precedence.
      {
        const std::vector<int32_t> id_emp = pack_two_int({}, false, {}, false);
        const std::vector<int32_t> id_mis = pack_two_int({}, false, {1}, false);
        for (uint16_t op : {OP_BINOMIAL_LPMF, OP_BINOMIAL_LOGIT_LPMF}) {
          const double good_t = op == OP_BINOMIAL_LPMF ? 0.5 : 0.0;
          const double bad_t = op == OP_BINOMIAL_LPMF ? 2.0 : INFINITY;
          const Call ok_e = run_lpmf_kernel(op, id_emp, {{good_t}},
                                            DensityMode{1, false, false});
          check(ok_e.error.empty() && ok_e.lp == 0.0 && ok_e.grad[0][0] == 0.0,
                "empty binomial valid: " + show(ok_e));
          const Call bad_p = run_lpmf_kernel(op, id_emp, {{bad_t}},
                                             DensityMode{1, false, false});
          check(!bad_p.error.empty() &&
                    bad_p.error.find("Probability parameter") !=
                        std::string::npos,
                "empty binomial invalid prob rejects: " + show(bad_p));
          const Call bad_sz = run_lpmf_kernel(op, id_mis, {{bad_t}},
                                              DensityMode{1, false, false});
          check(!bad_sz.error.empty() &&
                    bad_sz.error.find("same size") != std::string::npos,
                "empty binomial inconsistent sizes first: " + show(bad_sz));
        }
      }
    }

    // Non-propto shared-prob / shared-logit binomial cancellation across 1000
    // huge central-binomial observations (N=2147483646, n=N/2, p=0.5 / a=0.0):
    // pairing each coefficient with its likelihood term before pairwise_sum
    // avoids ~0.05 cancellation error from summing all coefficients first.
    {
      constexpr int kLen = 1000;
      constexpr int32_t kN = 2147483646;
      constexpr int32_t kn = kN / 2;
      const std::vector<int32_t> ns((size_t)kLen, kn);
      const std::vector<int32_t> Ns((size_t)kLen, kN);
      const std::vector<int32_t> id_big = pack_two_int(ns, false, Ns, false);
      // Central-binomial Stirling ref: -0.5 * log(pi * N / 2) - 1/(4N) per obs.
      const double per_obs_ref =
          -0.5 * std::log(M_PI * (double)kN / 2.0) - 1.0 / (4.0 * (double)kN);
      const double want_lp = (double)kLen * per_obs_ref;
      const int64_t ilen1[1] = {1};
      const int64_t ilenN[1] = {kLen};
      const DensityMode dm{1, false, false};

      auto cache_p_sc =
          build_lpmf_norm_cache(OP_BINOMIAL_LPMF, dm.byte(), ilen1, 1, 1,
                                id_big.data(), (int64_t)id_big.size(), false);
      auto cache_p_vec =
          build_lpmf_norm_cache(OP_BINOMIAL_LPMF, dm.byte(), ilenN, 1, 1,
                                id_big.data(), (int64_t)id_big.size(), false);
      auto cache_l_sc =
          build_lpmf_norm_cache(OP_BINOMIAL_LOGIT_LPMF, dm.byte(), ilen1, 1, 1,
                                id_big.data(), (int64_t)id_big.size(), false);
      check(cache_p_sc != nullptr && cache_p_vec != nullptr &&
                cache_l_sc != nullptr,
            "binomial cancellation caches created");

      const Call bp_sc_unc =
          run_lpmf_kernel(OP_BINOMIAL_LPMF, id_big, {{0.5}}, dm, nullptr);
      const Call bp_sc_cac = run_lpmf_kernel(OP_BINOMIAL_LPMF, id_big, {{0.5}},
                                             dm, cache_p_sc.get());
      const Call bp_vec_cac = run_lpmf_kernel(
          OP_BINOMIAL_LPMF, id_big, {std::vector<double>((size_t)kLen, 0.5)},
          dm, cache_p_vec.get());
      const Call bl_sc_unc =
          run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_big, {{0.0}}, dm, nullptr);
      const Call bl_sc_cac = run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_big,
                                             {{0.0}}, dm, cache_l_sc.get());
      check(bp_sc_unc.error.empty() && std::fabs(bp_sc_unc.lp - want_lp) < 1e-3,
            "binomial shared-p uncached cancellation: " + show(bp_sc_unc));
      check(bp_sc_cac.error.empty() && std::fabs(bp_sc_cac.lp - want_lp) < 1e-3,
            "binomial shared-p cached cancellation: " + show(bp_sc_cac));
      check(
          bp_vec_cac.error.empty() && std::fabs(bp_vec_cac.lp - want_lp) < 1e-3,
          "binomial vec-p cached cancellation: " + show(bp_vec_cac));
      check(
          bl_sc_unc.error.empty() && std::fabs(bl_sc_unc.lp - want_lp) < 1e-3,
          "binomial_logit shared-a uncached cancellation: " + show(bl_sc_unc));
      check(bl_sc_cac.error.empty() && std::fabs(bl_sc_cac.lp - want_lp) < 1e-3,
            "binomial_logit shared-a cached cancellation: " + show(bl_sc_cac));
    }

    // Elementwise broadcast shapes and first-failing-lane scalar diagnostics
    // for the native inline-only LPMFs (bernoulli, bernoulli_logit, binomial,
    // binomial_logit).
    {
      const DensityMode elt_act{1, true, false};
      // Broadcast parity: scalar y / vector theta and vector y / scalar theta.
      {
        const Call bl_sv = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {1},
                                           {{-30.0, 0.25, 40.0}}, elt_act);
        check(bl_sv.error.empty() && bl_sv.elt.size() == 3,
              "bernoulli_logit elt scalar-y/vec-a ok: " + show(bl_sv));
        for (size_t i = 0; i < 3 && bl_sv.error.empty(); ++i) {
          const double a = std::vector<double>{-30.0, 0.25, 40.0}[i];
          const Call ref = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {1}, {{a}},
                                           DensityMode{1, false, false});
          check(close(bl_sv.elt[i], ref.lp, 1e-13) &&
                    close(bl_sv.grad[0][i], ref.grad[0][0], 1e-12),
                "bernoulli_logit elt sv lane " + std::to_string(i));
        }

        const Call bl_vs = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {0, 1, 0},
                                           {{0.7}}, elt_act);
        check(bl_vs.error.empty() && bl_vs.elt.size() == 3,
              "bernoulli_logit elt vec-y/scalar-a ok: " + show(bl_vs));
        double want_g = 0.0;
        for (size_t i = 0; i < 3 && bl_vs.error.empty(); ++i) {
          const int32_t yi = std::vector<int32_t>{0, 1, 0}[i];
          const Call ref =
              run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {yi}, {{0.7}},
                              DensityMode{1, false, false});
          check(close(bl_vs.elt[i], ref.lp, 1e-13),
                "bernoulli_logit elt vs lane " + std::to_string(i));
          want_g += ref.grad[0][0];
        }
        check(bl_vs.error.empty() && close(bl_vs.grad[0][0], want_g, 1e-12),
              "bernoulli_logit elt vs grad: " + show(bl_vs));
      }

      // Broadcast parity for binomial & binomial_logit elementwise.
      {
        const std::vector<int32_t> id_sv =
            pack_two_int({0}, true, {0}, true);  // N=0 edge broadcast
        const Call b_zero = run_lpmf_kernel(OP_BINOMIAL_LPMF, id_sv,
                                            {{0.0, 0.5, 1.0}}, elt_act);
        check(b_zero.error.empty() && b_zero.elt.size() == 3,
              "binomial elt N=0 broadcast: " + show(b_zero));
        for (size_t i = 0; i < 3 && b_zero.error.empty(); ++i)
          check(b_zero.elt[i] == 0.0 && b_zero.grad[0][i] == 0.0,
                "binomial elt N=0 lane " + std::to_string(i));

        const std::vector<int32_t> id_vs =
            pack_two_int({0, 2, 5}, false, {5}, true);
        const Call b_vs =
            run_lpmf_kernel(OP_BINOMIAL_LPMF, id_vs, {{0.35}}, elt_act);
        check(b_vs.error.empty() && b_vs.elt.size() == 3,
              "binomial elt vec-n/scalar-N/scalar-p: " + show(b_vs));
        double want_g = 0.0;
        for (size_t i = 0; i < 3 && b_vs.error.empty(); ++i) {
          const int32_t ni = std::vector<int32_t>{0, 2, 5}[i];
          const Call ref = run_lpmf_kernel(
              OP_BINOMIAL_LPMF, pack_two_int({ni}, true, {5}, true), {{0.35}},
              DensityMode{1, false, false});
          check(close(b_vs.elt[i], ref.lp, 1e-13),
                "binomial elt vs lane " + std::to_string(i));
          want_g += ref.grad[0][0];
        }
        check(b_vs.error.empty() && close(b_vs.grad[0][0], want_g, 1e-12),
              "binomial elt vs grad: " + show(b_vs));
      }

      // First-failing-lane diagnostics: earlier lane's invalid probability must
      // take precedence over a later lane's invalid outcome, with scalar format
      // (no vector "[1]" / "[2]" index suffix).
      const double kQNaN = std::numeric_limits<double>::quiet_NaN();
      const Call bl_err = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {1, 2},
                                          {{kQNaN, 0.0}}, elt_act);
      check(!bl_err.error.empty() &&
                bl_err.error.find("Logit transformed probability parameter") !=
                    std::string::npos &&
                bl_err.error.find("[1]") == std::string::npos &&
                bl_err.error.find("[2]") == std::string::npos,
            "bernoulli_logit elt first-failing-lane diag: " + show(bl_err));

      const Call bl_err0 = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {2, 1},
                                           {{kQNaN, 0.0}}, elt_act);
      check(!bl_err0.error.empty() &&
                bl_err0.error.find("n is") != std::string::npos &&
                bl_err0.error.find("[1]") == std::string::npos,
            "bernoulli_logit elt lane-0 n before theta: " + show(bl_err0));

      const Call bin_err = run_lpmf_kernel(
          OP_BINOMIAL_LPMF, pack_two_int({1, -1}, false, {2, 2}, false),
          {{2.0, 0.5}}, elt_act);
      check(!bin_err.error.empty() &&
                bin_err.error.find("Probability parameter") !=
                    std::string::npos &&
                bin_err.error.find("[1]") == std::string::npos &&
                bin_err.error.find("[2]") == std::string::npos,
            "binomial elt first-failing-lane diag: " + show(bin_err));

      const Call binl_err = run_lpmf_kernel(
          OP_BINOMIAL_LOGIT_LPMF, pack_two_int({1, 3}, false, {2, 2}, false),
          {{INFINITY, 0.0}}, elt_act);
      check(!binl_err.error.empty() &&
                binl_err.error.find("Probability parameter") !=
                    std::string::npos &&
                binl_err.error.find("[1]") == std::string::npos &&
                binl_err.error.find("[2]") == std::string::npos,
            "binomial_logit elt first-failing-lane diag: " + show(binl_err));
    }
  }
}

// Stan Math CDF oracle: broadcasts length-1 arguments to length N as a single
// Eigen::Matrix<T, -1, 1> shape so all 46 CDFs compile in seconds.
template <int K, class Fn>
Call stan_cdf_call(const In& in, unsigned active, Fn&& fn) {
  using stan::math::var;
  Call c;
  int64_t N = 1;
  bool empty = false;
  for (const auto& v : in) {
    N = std::max<int64_t>(N, (int64_t)v.size());
    empty = empty || v.empty();
  }
  const int64_t M = empty ? 0 : N;
  std::vector<std::vector<var>> vars(in.size());
  for (size_t k = 0; k < in.size(); ++k)
    for (double x : in[k]) vars[k].push_back(var(x));
  try {
    const auto as_var = [&](size_t k) {
      Eigen::Matrix<var, -1, 1> v((Eigen::Index)M);
      for (int64_t i = 0; i < M; ++i)
        v((Eigen::Index)i) = vars[k][in[k].size() == 1 ? 0 : (size_t)i];
      return v;
    };
    const auto as_dbl = [&](size_t k) {
      Eigen::Matrix<double, -1, 1> v((Eigen::Index)M);
      for (int64_t i = 0; i < M; ++i)
        v((Eigen::Index)i) = in[k][in[k].size() == 1 ? 0 : (size_t)i];
      return v;
    };
    var val;
    if (active == 0) {
      if constexpr (K == 1)
        val = fn(as_dbl(0));
      else if constexpr (K == 2)
        val = fn(as_dbl(0), as_dbl(1));
      else if constexpr (K == 3)
        val = fn(as_dbl(0), as_dbl(1), as_dbl(2));
      else
        val = fn(as_dbl(0), as_dbl(1), as_dbl(2), as_dbl(3));
    } else {
      if constexpr (K == 1)
        val = fn(as_var(0));
      else if constexpr (K == 2)
        val = fn(as_var(0), as_var(1));
      else if constexpr (K == 3)
        val = fn(as_var(0), as_var(1), as_var(2));
      else
        val = fn(as_var(0), as_var(1), as_var(2), as_var(3));
    }
    val.grad();
    c.lp = val.val();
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

void test_cdfs() {
  check(sizeof(kStdlibCdfOps) / sizeof(kStdlibCdfOps[0]) == 42,
        "42 stdlib CDF/LCDF/LCCDFs registered");
  std::mt19937_64 rng(99);
  auto check_cdf = [&](auto KTag, const char* name, uint16_t op,
                       const std::vector<std::pair<double, double>>& bounds,
                       auto stan_fn) {
    constexpr int K = decltype(KTag)::value;
    for (int n : {0, 1, 8, 65}) {
      for (int shape = 0; shape < (1 << K); ++shape) {
        if (n == 0 && shape == 0) continue;
        if (n == 1 && shape != 0 && shape != (1 << K) - 1) continue;
        In in((size_t)K);
        for (int k = 0; k < K; ++k) {
          std::uniform_real_distribution<double> u(bounds[(size_t)k].first,
                                                   bounds[(size_t)k].second);
          in[(size_t)k].resize(((shape >> k) & 1) ? (size_t)n : 1);
          for (double& x : in[(size_t)k]) x = u(rng);
        }
        const unsigned all_act = (1u << K) - 1u;
        for (unsigned act : {0u, 1u, all_act}) {
          if (act > all_act) continue;
          const Call got =
              run_kernel(op, in, DensityMode{(uint8_t)act, false, false});
          const Call want = stan_cdf_call<K>(in, act, stan_fn);
          const std::string tag =
              std::string(name) + " n=" + std::to_string(n) +
              " sh=" + std::to_string(shape) + " act=" + std::to_string(act);
          check(same_call(got, want, act),
                tag + " got=" + show(got) + " want=" + show(want));
        }
      }
    }
  };

  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};

  check_cdf(K1, "std_normal_cdf", OP_STD_NORMAL_CDF, {{-3.0, 3.0}},
            [](const auto& y) { return stan::math::std_normal_cdf(y); });
  check_cdf(K3, "normal_cdf", OP_NORMAL_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::normal_cdf(y, m, s);
            });
  check_cdf(K2, "exponential_cdf", OP_EXPONENTIAL_CDF, {{0.1, 3.0}, {0.2, 2.0}},
            [](const auto& y, const auto& b) {
              return stan::math::exponential_cdf(y, b);
            });
  check_cdf(K2, "exponential_lcdf", OP_EXPONENTIAL_LCDF,
            {{0.1, 3.0}, {0.2, 2.0}}, [](const auto& y, const auto& b) {
              return stan::math::exponential_lcdf(y, b);
            });
  check_cdf(K2, "exponential_lccdf", OP_EXPONENTIAL_LCCDF,
            {{0.1, 3.0}, {0.2, 2.0}}, [](const auto& y, const auto& b) {
              return stan::math::exponential_lccdf(y, b);
            });
  check_cdf(K3, "weibull_cdf", OP_WEIBULL_CDF,
            {{0.2, 3.0}, {0.5, 3.0}, {0.5, 3.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::weibull_cdf(y, a, s);
            });
  check_cdf(K3, "weibull_lcdf", OP_WEIBULL_LCDF,
            {{0.2, 3.0}, {0.5, 3.0}, {0.5, 3.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::weibull_lcdf(y, a, s);
            });
  check_cdf(K3, "weibull_lccdf", OP_WEIBULL_LCCDF,
            {{0.2, 3.0}, {0.5, 3.0}, {0.5, 3.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::weibull_lccdf(y, a, s);
            });
  check_cdf(K3, "logistic_cdf", OP_LOGISTIC_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::logistic_cdf(y, m, s);
            });
  check_cdf(K3, "logistic_lcdf", OP_LOGISTIC_LCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::logistic_lcdf(y, m, s);
            });
  check_cdf(K3, "logistic_lccdf", OP_LOGISTIC_LCCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::logistic_lccdf(y, m, s);
            });
  check_cdf(K3, "lognormal_cdf", OP_LOGNORMAL_CDF,
            {{0.2, 4.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::lognormal_cdf(y, m, s);
            });
  check_cdf(K3, "lognormal_lcdf", OP_LOGNORMAL_LCDF,
            {{0.2, 4.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::lognormal_lcdf(y, m, s);
            });
  check_cdf(K3, "lognormal_lccdf", OP_LOGNORMAL_LCCDF,
            {{0.2, 4.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::lognormal_lccdf(y, m, s);
            });
  check_cdf(K4, "pareto_type_2_cdf", OP_PARETO_TYPE_2_CDF,
            {{2.0, 5.0}, {0.1, 1.5}, {0.5, 2.0}, {0.5, 3.0}},
            [](const auto& y, const auto& m, const auto& l, const auto& a) {
              return stan::math::pareto_type_2_cdf(y, m, l, a);
            });
  check_cdf(K4, "pareto_type_2_lcdf", OP_PARETO_TYPE_2_LCDF,
            {{2.0, 5.0}, {0.1, 1.5}, {0.5, 2.0}, {0.5, 3.0}},
            [](const auto& y, const auto& m, const auto& l, const auto& a) {
              return stan::math::pareto_type_2_lcdf(y, m, l, a);
            });
  check_cdf(K4, "pareto_type_2_lccdf", OP_PARETO_TYPE_2_LCCDF,
            {{2.0, 5.0}, {0.1, 1.5}, {0.5, 2.0}, {0.5, 3.0}},
            [](const auto& y, const auto& m, const auto& l, const auto& a) {
              return stan::math::pareto_type_2_lccdf(y, m, l, a);
            });
  check_cdf(K4, "skew_double_exponential_cdf", OP_SKEW_DOUBLE_EXPONENTIAL_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}, {0.1, 0.9}},
            [](const auto& y, const auto& m, const auto& s, const auto& t) {
              return stan::math::skew_double_exponential_cdf(y, m, s, t);
            });
  check_cdf(K4, "skew_double_exponential_lcdf", OP_SKEW_DOUBLE_EXPONENTIAL_LCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}, {0.1, 0.9}},
            [](const auto& y, const auto& m, const auto& s, const auto& t) {
              return stan::math::skew_double_exponential_lcdf(y, m, s, t);
            });
  check_cdf(K4, "skew_double_exponential_lccdf",
            OP_SKEW_DOUBLE_EXPONENTIAL_LCCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}, {0.1, 0.9}},
            [](const auto& y, const auto& m, const auto& s, const auto& t) {
              return stan::math::skew_double_exponential_lccdf(y, m, s, t);
            });
  check_cdf(K3, "gumbel_cdf", OP_GUMBEL_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& b) {
              return stan::math::gumbel_cdf(y, m, b);
            });
  check_cdf(K3, "gumbel_lcdf", OP_GUMBEL_LCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& b) {
              return stan::math::gumbel_lcdf(y, m, b);
            });
  check_cdf(K3, "gumbel_lccdf", OP_GUMBEL_LCCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& b) {
              return stan::math::gumbel_lccdf(y, m, b);
            });
  check_cdf(K3, "frechet_cdf", OP_FRECHET_CDF,
            {{0.5, 4.0}, {0.5, 3.0}, {0.5, 2.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::frechet_cdf(y, a, s);
            });
  check_cdf(K3, "frechet_lcdf", OP_FRECHET_LCDF,
            {{0.5, 4.0}, {0.5, 3.0}, {0.5, 2.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::frechet_lcdf(y, a, s);
            });
  check_cdf(K3, "frechet_lccdf", OP_FRECHET_LCCDF,
            {{0.5, 4.0}, {0.5, 3.0}, {0.5, 2.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::frechet_lccdf(y, a, s);
            });
  check_cdf(K3, "cauchy_cdf", OP_CAUCHY_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::cauchy_cdf(y, m, s);
            });
  check_cdf(K3, "cauchy_lcdf", OP_CAUCHY_LCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::cauchy_lcdf(y, m, s);
            });
  check_cdf(K3, "cauchy_lccdf", OP_CAUCHY_LCCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::cauchy_lccdf(y, m, s);
            });
  check_cdf(K3, "uniform_cdf", OP_UNIFORM_CDF,
            {{0.5, 1.5}, {-1.0, 0.0}, {2.0, 3.0}},
            [](const auto& y, const auto& a, const auto& b) {
              return stan::math::uniform_cdf(y, a, b);
            });
  check_cdf(K3, "uniform_lcdf", OP_UNIFORM_LCDF,
            {{0.5, 1.5}, {-1.0, 0.0}, {2.0, 3.0}},
            [](const auto& y, const auto& a, const auto& b) {
              return stan::math::uniform_lcdf(y, a, b);
            });
  check_cdf(K3, "uniform_lccdf", OP_UNIFORM_LCCDF,
            {{0.5, 1.5}, {-1.0, 0.0}, {2.0, 3.0}},
            [](const auto& y, const auto& a, const auto& b) {
              return stan::math::uniform_lccdf(y, a, b);
            });
  check_cdf(K3, "pareto_cdf", OP_PARETO_CDF,
            {{2.0, 5.0}, {0.2, 1.5}, {0.5, 3.0}},
            [](const auto& y, const auto& ym, const auto& a) {
              return stan::math::pareto_cdf(y, ym, a);
            });
  check_cdf(K3, "pareto_lcdf", OP_PARETO_LCDF,
            {{2.0, 5.0}, {0.2, 1.5}, {0.5, 3.0}},
            [](const auto& y, const auto& ym, const auto& a) {
              return stan::math::pareto_lcdf(y, ym, a);
            });
  check_cdf(K3, "pareto_lccdf", OP_PARETO_LCCDF,
            {{2.0, 5.0}, {0.2, 1.5}, {0.5, 3.0}},
            [](const auto& y, const auto& ym, const auto& a) {
              return stan::math::pareto_lccdf(y, ym, a);
            });
  check_cdf(K2, "rayleigh_cdf", OP_RAYLEIGH_CDF, {{0.2, 3.0}, {0.5, 2.0}},
            [](const auto& y, const auto& s) {
              return stan::math::rayleigh_cdf(y, s);
            });
  check_cdf(K2, "rayleigh_lcdf", OP_RAYLEIGH_LCDF, {{0.2, 3.0}, {0.5, 2.0}},
            [](const auto& y, const auto& s) {
              return stan::math::rayleigh_lcdf(y, s);
            });
  check_cdf(K2, "rayleigh_lccdf", OP_RAYLEIGH_LCCDF, {{0.2, 3.0}, {0.5, 2.0}},
            [](const auto& y, const auto& s) {
              return stan::math::rayleigh_lccdf(y, s);
            });
  check_cdf(K3, "loglogistic_cdf", OP_LOGLOGISTIC_CDF,
            {{0.2, 3.0}, {0.5, 2.0}, {0.5, 3.0}},
            [](const auto& y, const auto& a, const auto& b) {
              return stan::math::loglogistic_cdf(y, a, b);
            });
  check_cdf(K3, "double_exponential_cdf", OP_DOUBLE_EXPONENTIAL_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::double_exponential_cdf(y, m, s);
            });
  check_cdf(K3, "double_exponential_lcdf", OP_DOUBLE_EXPONENTIAL_LCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::double_exponential_lcdf(y, m, s);
            });
  check_cdf(K3, "double_exponential_lccdf", OP_DOUBLE_EXPONENTIAL_LCCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::double_exponential_lccdf(y, m, s);
            });

  // Deep-tail and boundary CDF/LCDF/LCCDF edges.
  {
    // lognormal_lcdf deep left tail (z = -40): stays finite via asymptotic
    // series.
    const Call ln_tail = run_kernel(OP_LOGNORMAL_LCDF, {{1.0}, {40.0}, {1.0}},
                                    DensityMode{7, false, false});
    check(ln_tail.error.empty() && std::isfinite(ln_tail.lp) &&
              close(ln_tail.lp, -804.6084420137538, 1e-12) &&
              close(ln_tail.grad[0][0], 40.02496884720726, 1e-12),
          "lognormal_lcdf(1 | 40, 1): " + show(ln_tail));
    // Exact 16-digit derivative check for lognormal_lcdf at y=0.5, 1.0, 3.0.
    for (double y : {0.5, 1.0, 3.0}) {
      const double z = std::log(y);
      const double phi = std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI);
      const double Phi = 0.5 * std::erfc(-z / std::sqrt(2.0));
      const Call g = run_kernel(OP_LOGNORMAL_LCDF, {{y}, {0.0}, {1.0}},
                                DensityMode{7, false, false});
      check(g.error.empty() && close(g.grad[0][0], phi / (Phi * y), 1e-14),
            "lognormal_lcdf exact grad at y=" + std::to_string(y));
    }
    const Call sn_hi =
        run_kernel(OP_STD_NORMAL_LCDF, {{40.0}}, DensityMode{1, false, false});
    check(sn_hi.error.empty() && sn_hi.lp == 0.0 && sn_hi.grad[0][0] == 0.0,
          "std_normal_lcdf(+40): " + show(sn_hi));
    // cauchy_lcdf(-1e8 | 0, 1) stays finite without 0.5 + atan(z)/pi
    // cancellation.
    const Call cl_tail = run_kernel(OP_CAUCHY_LCDF, {{-1e8}, {0.0}, {1.0}},
                                    DensityMode{7, false, false});
    check(cl_tail.error.empty() && std::isfinite(cl_tail.lp) &&
              close(cl_tail.lp, std::log(1.0 / (1e8 * M_PI)), 1e-11),
          "cauchy_lcdf(-1e8): " + show(cl_tail));
    // Multiplicative _cdf with one zero factor (uniform_cdf below alpha).
    const Call u_zero = run_kernel(OP_UNIFORM_CDF, {{-1.0, 0.5}, {0.0}, {1.0}},
                                   DensityMode{7, false, false});
    check(u_zero.error.empty() && u_zero.lp == 0.0 &&
              u_zero.grad[0][0] == 0.0 && u_zero.grad[0][1] == 0.0,
          "uniform_cdf({-1, 0.5} | 0, 1): " + show(u_zero));
  }
}

void test_codex_batch3_regressions() {
  // Must-Fix #1: neg_binomial_2_lpmf ratio underflow & 1/r derivative overflow.
  {
    const Call c1 =
        run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {1}, {{0.1}, {1e308}},
                        DensityMode{3, false, false});
    check(c1.error.empty() && rel_close(c1.lp, std::log(0.1) - 0.1, 1e-12) &&
              rel_close(c1.grad[0][0], 9.0, 1e-12) &&
              std::isfinite(c1.grad[1][0]) && std::fabs(c1.grad[1][0]) < 1e-12,
          "nb2(1 | 0.1, 1e308): " + show(c1));

    const Call c2 =
        run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {1}, {{1e-309}, {1e308}},
                        DensityMode{3, false, false});
    check(c2.error.empty() && std::isfinite(c2.lp) &&
              rel_close(c2.lp, -711.4987937351601, 1e-12),
          "nb2(1 | 1e-309, 1e308): " + show(c2));

    const Call c3 =
        run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {0}, {{1e-309}, {1e308}},
                        DensityMode{3, false, false});
    check(c3.error.empty() && std::isfinite(c3.lp) &&
              rel_close(c3.grad[0][0], -1.0, 1e-12) &&
              std::isfinite(c3.grad[1][0]) && std::fabs(c3.grad[1][0]) < 1e-12,
          "nb2(0 | 1e-309, 1e308): " + show(c3));

    // Round-2 Must-Fix #1: NB2 phi-only propto and subnormal phi at y=0 across
    // all activity masks and both propto settings.
    for (uint8_t act : {uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
      for (bool propto : {false, true}) {
        const Call p1 =
            run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {0}, {{1e308}, {1e-10}},
                            DensityMode{act, false, propto});
        check(p1.error.empty() && std::isfinite(p1.lp),
              "nb2(0 | 1e308, 1e-10) act=" + std::to_string(act) +
                  " propto=" + std::to_string(propto) + ": " + show(p1));
        if (!propto || (act & 2)) {
          check(rel_close(p1.lp, -7.322220595721066e-8, 1e-12),
                "nb2(0 | 1e308, 1e-10) lp act=" + std::to_string(act) +
                    " propto=" + std::to_string(propto) + ": " + show(p1));
        }
        if (act & 2) {
          check(rel_close(p1.grad[1][0], -731.2220595721066, 1e-12),
                "nb2(0 | 1e308, 1e-10) dphi act=" + std::to_string(act) +
                    " propto=" + std::to_string(propto) + ": " + show(p1));
        }
        if (act & 1) {
          check(std::isfinite(p1.grad[0][0]),
                "nb2(0 | 1e308, 1e-10) dmu act=" + std::to_string(act) +
                    " propto=" + std::to_string(propto) + ": " + show(p1));
        }

        const Call p2 =
            run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {0}, {{1e308}, {1e-309}},
                            DensityMode{act, false, propto});
        check(p2.error.empty() && std::isfinite(p2.lp),
              "nb2(0 | 1e308, 1e-309) act=" + std::to_string(act) +
                  " propto=" + std::to_string(propto) + ": " + show(p2));
        if (act & 2) {
          check(rel_close(p2.grad[1][0], -1419.695002377329, 1e-12),
                "nb2(0 | 1e308, 1e-309) dphi act=" + std::to_string(act) +
                    " propto=" + std::to_string(propto) + ": " + show(p2));
        }
        if (act & 1) {
          check(std::isfinite(p2.grad[0][0]),
                "nb2(0 | 1e308, 1e-309) dmu act=" + std::to_string(act) +
                    " propto=" + std::to_string(propto) + ": " + show(p2));
        }
      }
    }
  }

  // Must-Fix #2: Log-CDF/LCCDF reverse passes in deep small-u tails + NaN
  // propagation in log1m_exp_pos.
  {
    const Call e1 = run_kernel(OP_EXPONENTIAL_LCDF, {{1e-309}, {1.0}},
                               DensityMode{3, false, false});
    check(e1.error.empty() && rel_close(e1.lp, -711.4987937351601, 1e-12) &&
              rel_close(e1.grad[1][0], 1.0, 1e-12),
          "exponential_lcdf(1e-309 | 1): " + show(e1));

    const Call g1 = run_kernel(OP_GUMBEL_LCCDF, {{711.0}, {0.0}, {1.0}},
                               DensityMode{7, false, false});
    check(g1.error.empty() && rel_close(g1.lp, -711.0, 1e-12) &&
              rel_close(g1.grad[0][0], -1.0, 1e-12) &&
              rel_close(g1.grad[1][0], 1.0, 1e-12) &&
              rel_close(g1.grad[2][0], 711.0, 1e-12),
          "gumbel_lccdf(711 | 0, 1): " + show(g1));

    const Call r1 = run_kernel(OP_RAYLEIGH_LCDF, {{1e-200}, {1e200}},
                               DensityMode{3, false, false});
    const double r1_want =
        2.0 * (std::log(1e-200) - std::log(1e200)) - std::log(2.0);
    check(r1.error.empty() && rel_close(r1.lp, r1_want, 1e-12) &&
              rel_close(r1.grad[0][0], 2e200, 1e-12) &&
              rel_close(r1.grad[1][0], -2e-200, 1e-12),
          "rayleigh_lcdf(1e-200 | 1e200): " + show(r1));

    const Call f1 = run_kernel(OP_FRECHET_LCCDF, {{1e200}, {0.5}, {1e-200}},
                               DensityMode{7, false, false});
    check(f1.error.empty() && rel_close(f1.lp, -460.51701859880916, 1e-12) &&
              rel_close(f1.grad[0][0], -0.5e-200, 1e-12) &&
              rel_close(f1.grad[1][0], -921.0340371976183, 1e-12) &&
              rel_close(f1.grad[2][0], 0.5e200, 1e-12),
          "frechet_lccdf(1e200 | 0.5, 1e-200): " + show(f1));

    // Round-2 Must-Fix #2 + Round-3 Must-Fix #3: log1m_exp_pos must propagate
    // NaN in BOTH value and gradients for all active inputs.
    const Call r_nan = run_kernel(OP_RAYLEIGH_LCDF, {{INFINITY}, {INFINITY}},
                                  DensityMode{3, false, false});
    check(
        r_nan.error.empty() && std::isnan(r_nan.lp) &&
            std::isnan(r_nan.grad[0][0]) && std::isnan(r_nan.grad[1][0]),
        "rayleigh_lcdf(+inf | +inf) value & grad must be NaN: " + show(r_nan));

    const Call g_nan =
        run_kernel(OP_GUMBEL_LCCDF, {{1e308}, {-1e308}, {INFINITY}},
                   DensityMode{7, false, false});
    check(g_nan.error.empty() && std::isnan(g_nan.lp) &&
              std::isnan(g_nan.grad[0][0]) && std::isnan(g_nan.grad[1][0]) &&
              std::isnan(g_nan.grad[2][0]),
          "gumbel_lccdf(1e308 | -1e308, +inf) value & grad must be NaN: " +
              show(g_nan));

    // Also verify high-u finite branch (log_u >= 6.7) still returns 0.0 and
    // finite zero gradients across all 7 log1m_exp_pos families.
    auto all_zero_grads = [](const Call& c) {
      for (const auto& g : c.grad)
        for (double v : g)
          if (v != 0.0) return false;
      return true;
    };
    const Call e_hi = run_kernel(OP_EXPONENTIAL_LCDF, {{1e4}, {1.0}},
                                 DensityMode{3, false, false});
    check(e_hi.error.empty() && e_hi.lp == 0.0 && all_zero_grads(e_hi),
          "exponential_lcdf(1e4 | 1): " + show(e_hi));
    const Call g_hi = run_kernel(OP_GUMBEL_LCCDF, {{-1e4}, {0.0}, {1.0}},
                                 DensityMode{7, false, false});
    check(g_hi.error.empty() && g_hi.lp == 0.0 && all_zero_grads(g_hi),
          "gumbel_lccdf(-1e4 | 0, 1): " + show(g_hi));
    const Call r_hi = run_kernel(OP_RAYLEIGH_LCDF, {{1e4}, {1.0}},
                                 DensityMode{3, false, false});
    check(r_hi.error.empty() && r_hi.lp == 0.0 && all_zero_grads(r_hi),
          "rayleigh_lcdf(1e4 | 1): " + show(r_hi));
    const Call w_hi = run_kernel(OP_WEIBULL_LCDF, {{1e4}, {2.0}, {1.0}},
                                 DensityMode{7, false, false});
    check(w_hi.error.empty() && w_hi.lp == 0.0 && all_zero_grads(w_hi),
          "weibull_lcdf(1e4 | 2, 1): " + show(w_hi));
    const Call f_hi = run_kernel(OP_FRECHET_LCCDF, {{1e-4}, {2.0}, {1.0}},
                                 DensityMode{7, false, false});
    check(f_hi.error.empty() && f_hi.lp == 0.0 && all_zero_grads(f_hi),
          "frechet_lccdf(1e-4 | 2, 1): " + show(f_hi));
    const Call p_hi = run_kernel(OP_PARETO_LCDF, {{1e300}, {1.0}, {2.0}},
                                 DensityMode{7, false, false});
    check(p_hi.error.empty() && p_hi.lp == 0.0 && all_zero_grads(p_hi),
          "pareto_lcdf(1e300 | 1, 2): " + show(p_hi));
    const Call p2_hi =
        run_kernel(OP_PARETO_TYPE_2_LCDF, {{1e300}, {0.0}, {1.0}, {2.0}},
                   DensityMode{15, false, false});
    check(p2_hi.error.empty() && p2_hi.lp == 0.0 && all_zero_grads(p2_hi),
          "pareto_type_2_lcdf(1e300 | 0, 1, 2): " + show(p2_hi));
    const Call p2_ext =
        run_kernel(OP_PARETO_TYPE_2_LCDF, {{1e308}, {0.0}, {1e-308}, {2.0}},
                   DensityMode{15, false, false});
    check(p2_ext.error.empty() && p2_ext.lp == 0.0 && all_zero_grads(p2_ext),
          "pareto_type_2_lcdf(1e308 | 0, 1e-308, 2): " + show(p2_ext));
    // Nonsaturated extreme-scale Pareto II must not lose precision to
    // log(hi) - log(lambda) cancellation when diff/lambda is O(1).
    for (double s : {1e300, 1e308}) {
      const Call p2_ns =
          run_kernel(OP_PARETO_TYPE_2_LCDF, {{s}, {0.0}, {0.5 * s}, {2.0}},
                     DensityMode{15, false, false});
      const double want_lp = std::log(8.0 / 9.0);
      const double want_dalpha = std::log(3.0) / 8.0;
      check(p2_ns.error.empty() && ulps_from(p2_ns.lp, want_lp) <= 8 &&
                rel_close(p2_ns.grad[3][0], want_dalpha, 1e-13) &&
                std::isfinite(p2_ns.grad[0][0]) &&
                std::isfinite(p2_ns.grad[1][0]) &&
                std::isfinite(p2_ns.grad[2][0]),
            "pareto_type_2_lcdf nonsaturated extreme scale: " + show(p2_ns));
    }
  }

  // Must-Fix #3: weibull_{cdf,lcdf,lccdf} ratio before power underflow +
  // scalar derivative preservation when probability underflows to 0.
  {
    const Call wc = run_kernel(OP_WEIBULL_CDF, {{1e-200}, {0.5}, {1e200}},
                               DensityMode{7, false, false});
    check(wc.error.empty() && rel_close(wc.lp, 1e-200, 1e-12) &&
              rel_close(wc.grad[0][0], 0.5, 1e-12),
          "weibull_cdf(1e-200 | 0.5, 1e200): " + show(wc));

    const Call wc_uf = run_kernel(OP_WEIBULL_CDF, {{1e-200}, {2.0}, {1.0}},
                                  DensityMode{7, false, false});
    check(wc_uf.error.empty() && wc_uf.lp == 0.0 &&
              rel_close(wc_uf.grad[0][0], 2e-200, 1e-12) &&
              std::isfinite(wc_uf.grad[1][0]) &&
              std::isfinite(wc_uf.grad[2][0]),
          "weibull_cdf(1e-200 | 2, 1) dy=2e-200: " + show(wc_uf));

    const Call fc_uf = run_kernel(OP_FRECHET_CDF, {{1.0}, {2.0}, {1e-200}},
                                  DensityMode{7, false, false});
    check(fc_uf.error.empty() && fc_uf.lp == 1.0 &&
              rel_close(fc_uf.grad[2][0], -2e-200, 1e-12) &&
              std::isfinite(fc_uf.grad[0][0]) &&
              std::isfinite(fc_uf.grad[1][0]),
          "frechet_cdf(1 | 2, 1e-200) dsigma=-2e-200: " + show(fc_uf));

    // Round-3 Must-Fix #1: wider ratio cutoff (abs(log_r) < 708) and subnormal
    // pow_rule branch preserve full precision across normal and subnormal
    // power boundaries.
    const Call wc_301 = run_kernel(OP_WEIBULL_CDF, {{1e-301}, {2.0}, {1.0}},
                                   DensityMode{7, false, false});
    check(wc_301.error.empty() && wc_301.lp == 0.0 &&
              rel_close(wc_301.grad[0][0], 2e-301, 1e-12) &&
              std::isfinite(wc_301.grad[1][0]) &&
              std::isfinite(wc_301.grad[2][0]),
          "weibull_cdf(1e-301 | 2, 1) dy=2e-301: " + show(wc_301));

    const Call wc_160 = run_kernel(OP_WEIBULL_CDF, {{1e-160}, {2.0}, {1.0}},
                                   DensityMode{7, false, false});
    check(wc_160.error.empty() && rel_close(wc_160.grad[0][0], 2e-160, 1e-14) &&
              std::isfinite(wc_160.grad[1][0]) &&
              std::isfinite(wc_160.grad[2][0]),
          "weibull_cdf(1e-160 | 2, 1) dy=2e-160 tight: " + show(wc_160));

    const Call fc_301 = run_kernel(OP_FRECHET_CDF, {{1.0}, {2.0}, {1e-301}},
                                   DensityMode{7, false, false});
    check(fc_301.error.empty() && fc_301.lp == 1.0 &&
              rel_close(fc_301.grad[2][0], -2e-301, 1e-12) &&
              std::isfinite(fc_301.grad[0][0]) &&
              std::isfinite(fc_301.grad[1][0]),
          "frechet_cdf(1 | 2, 1e-301) dsigma=-2e-301: " + show(fc_301));

    // Subnormal ratio must stay on the log-space exp path so both alpha = 0.5
    // and alpha = 0.96 (where log_u < -700) keep full 53-bit precision.
    const Call wc_sub = run_kernel(OP_WEIBULL_CDF, {{1e-200}, {0.5}, {1e120}},
                                   DensityMode{7, false, false});
    check(wc_sub.error.empty() && rel_close(wc_sub.lp, 1e-160, 1e-12) &&
              rel_close(wc_sub.grad[0][0], 0.5e40, 1e-12),
          "weibull_cdf(1e-200 | 0.5, 1e120) subnormal r: " + show(wc_sub));

    const Call wc_sub96 =
        run_kernel(OP_WEIBULL_CDF, {{1e-200}, {0.96}, {1e120}},
                   DensityMode{7, false, false});
    check(wc_sub96.error.empty() &&
              rel_close(wc_sub96.lp, 6.309573444802098e-308, 1e-13) &&
              rel_close(wc_sub96.grad[0][0], 6.057190507010013e-108, 1e-13),
          "weibull_cdf(1e-200 | 0.96, 1e120) subnormal r: " + show(wc_sub96));

    const Call fc_sub96 =
        run_kernel(OP_FRECHET_CDF, {{1e120}, {0.96}, {1e-200}},
                   DensityMode{7, false, false});
    check(fc_sub96.error.empty() &&
              rel_close(fc_sub96.grad[2][0], -6.057190507010013e-108, 1e-13),
          "frechet_cdf(1e120 | 0.96, 1e-200) subnormal r: " + show(fc_sub96));

    const Call wl = run_kernel(OP_WEIBULL_LCDF, {{1e-200}, {0.5}, {1e200}},
                               DensityMode{7, false, false});
    check(wl.error.empty() && rel_close(wl.lp, -460.51701859880916, 1e-12) &&
              rel_close(wl.grad[0][0], 0.5e200, 1e-12) &&
              rel_close(wl.grad[1][0], -921.0340371976183, 1e-12) &&
              rel_close(wl.grad[2][0], -0.5e-200, 1e-12),
          "weibull_lcdf(1e-200 | 0.5, 1e200): " + show(wl));

    const Call wcc = run_kernel(OP_WEIBULL_LCCDF, {{1e-200}, {0.5}, {1e200}},
                                DensityMode{7, false, false});
    check(wcc.error.empty() && rel_close(wcc.lp, -1e-200, 1e-12) &&
              rel_close(wcc.grad[0][0], -0.5, 1e-12),
          "weibull_lccdf(1e-200 | 0.5, 1e200): " + show(wcc));

    const Call w0 = run_kernel(OP_WEIBULL_CDF, {{0.0}, {0.5}, {1e200}},
                               DensityMode{7, false, false});
    check(w0.error.empty() && w0.lp == 0.0 && w0.grad[0][0] == 0.0,
          "weibull_cdf(0 | 0.5, 1e200): " + show(w0));
  }

  // Must-Fix #4 & #5: kMultiplicative underflowed product & NaN suppression.
  {
    const Call nn = run_kernel(OP_NORMAL_CDF,
                               {{-INFINITY, INFINITY}, {0.0}, {1.0, INFINITY}},
                               DensityMode{7, false, false});
    check(nn.error.empty() && std::isnan(nn.lp),
          "normal_cdf({-inf,+inf}|0,{1,+inf}) must be NaN: " + show(nn));

    const Call nn2 = run_kernel(
        OP_NORMAL_CDF,
        {{-INFINITY, -INFINITY, INFINITY}, {0.0}, {1.0, 1.0, INFINITY}},
        DensityMode{7, false, false});
    check(nn2.error.empty() && std::isnan(nn2.lp),
          "normal_cdf(2 zeros + NaN) must be NaN: " + show(nn2));

    const Call wu = run_kernel(OP_WEIBULL_CDF, {{1e-200, 1e-200}, {1.0}, {1.0}},
                               DensityMode{7, false, false});
    check(wu.error.empty() && wu.lp == 0.0 &&
              rel_close(wu.grad[0][0], 1e-200, 1e-12) &&
              rel_close(wu.grad[0][1], 1e-200, 1e-12),
          "weibull_cdf({1e-200,1e-200}|1,1) grad: " + show(wu));

    // Round-2 Must-Fix #4: exclusive product itself underflows in double
    // ((1e-110)^3 = 1e-330) before multiplying by large local derivative 5e149.
    const Call wu4 = run_kernel(
        OP_WEIBULL_CDF, {{1e-300, 1e-220, 1e-220, 1e-220}, {0.5}, {1.0}},
        DensityMode{7, false, false});
    check(wu4.error.empty() && wu4.lp == 0.0 &&
              rel_close(wu4.grad[0][0], 5e-181, 1e-11) &&
              rel_close(wu4.grad[0][1], 5e-261, 1e-11) &&
              rel_close(wu4.grad[0][2], 5e-261, 1e-11) &&
              rel_close(wu4.grad[0][3], 5e-261, 1e-11),
          "weibull_cdf({1e-300,1e-220,1e-220,1e-220}|0.5,1): " + show(wu4));
  }

  // Must-Fix #6: beta_binomial 65 zero outcomes, N=1, alpha=beta=1e8 accuracy.
  {
    std::vector<int32_t> n(65, 0), N(1, 1);
    const auto idata = pack_two_int(n, false, N, true);
    const Call bb =
        run_lpmf_kernel(OP_BETA_BINOMIAL_LPMF, idata, {{1e8}, {1e8}},
                        DensityMode{3, false, false});
    const double truth = -65.0 * std::log(2.0);
    check(bb.error.empty() && rel_close(bb.lp, truth, 1e-8),
          "beta_binomial 65x0 N=1 a=b=1e8: " + show(bb));
  }

  // Must-Fix #7 & integer extremes / empty 2-int / endpoint populations.
  {
    const Call p17 = run_lpmf_kernel(OP_POISSON_LPMF, {-17}, {{1.0}},
                                     DensityMode{1, false, false});
    check(p17.error.find("-17") != std::string::npos &&
              p17.error.find("is -1,") == std::string::npos,
          "poisson(-17) msg: " + p17.error);

    const Call pmin =
        run_lpmf_kernel(OP_POISSON_LPMF, {std::numeric_limits<int32_t>::min()},
                        {{1.0}}, DensityMode{1, false, false});
    check(pmin.error.find("-2147483648") != std::string::npos,
          "poisson(INT_MIN) msg: " + pmin.error);

    const Call bb17 = run_lpmf_kernel(
        OP_BETA_BINOMIAL_LPMF, pack_two_int({0}, true, {-17}, true),
        {{1.0}, {1.0}}, DensityMode{3, false, false});
    check(bb17.error.find("-17") != std::string::npos,
          "beta_binomial(0|-17) msg: " + bb17.error);

    // Empty 2-int argument returns 0.0.
    const Call bb_empty = run_lpmf_kernel(
        OP_BETA_BINOMIAL_LPMF, pack_two_int({}, false, {1}, true),
        {{1.0}, {1.0}}, DensityMode{3, false, false});
    check(bb_empty.error.empty() && bb_empty.lp == 0.0,
          "beta_binomial empty: " + show(bb_empty));
  }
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
  test_lpmfs();
  test_cdfs();
  test_codex_batch3_regressions();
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
