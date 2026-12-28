// Logistic GLM: op-list log_prob + gradient vs an all-var reference in the
// same op order, at three fixed parameter vectors. case0-2 (OP_MATVEC): 10
// ULP. The rest: bitwise.
#include "expect.hpp"
#include "models.hpp"
#include <stanli/density_registry.hpp>
#include <stanli/function_registry.hpp>
#include <stanli/kernel_call.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/row_panel.hpp>

#include <stan/math.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// The three direct GLM kernels do not pass through the generated scalar
// density wrappers. Empty outcomes return zero before Stan Math builds a
// propagator, so each must still preserve the returned value and disconnected
// topology through its own recorder call.
static void check_empty_glm(uint16_t opcode, const std::string& name) {
  using namespace stanli;
  using stan::math::var;
  constexpr int K = 2;

  OpList g;
  const int X_slot = g.add_slot(0, false);
  const int alpha_slot = g.add_slot(1, true);
  const int beta_slot = g.add_slot(K, true);
  const bool has_phi = opcode == OP_NEG_BINOMIAL_2_LOG_GLM_LPMF;
  const int phi_slot = has_phi ? g.add_slot(1, true) : -1;
  const int infinity_slot = g.add_slot(1, false);
  const int lp_slot = g.add_slot(1, false);
  const int scaled_slot = g.add_slot(1, false);
  if (has_phi) {
    g.add_op(opcode, {X_slot, alpha_slot, beta_slot, phi_slot}, lp_slot,
             {0, K, 0});
  } else {
    g.add_op(opcode, {X_slot, alpha_slot, beta_slot}, lp_slot, {0, K, 0});
  }
  g.add_op(OP_MUL, {lp_slot, infinity_slot}, scaled_slot);
  g.result_slot = scaled_slot;

  OpListRunner ex(std::move(g));
  ex.value_ptr(infinity_slot)[0] = std::numeric_limits<double>::infinity();
  ex.params_data()[0] = 0.4;
  ex.params_data()[1] = -0.3;
  ex.params_data()[2] = 0.8;
  if (has_phi) ex.params_data()[3] = 1.7;
  std::vector<double> grad(has_phi ? 4 : 3, 0.0);
  const double value = ex.gradient(grad.data());

  const std::vector<int> y;
  const Eigen::Matrix<double, -1, -1> X(0, K);
  var alpha = 0.4;
  Eigen::Matrix<var, -1, 1> beta(K);
  beta << -0.3, 0.8;
  var phi = 1.7;
  var lp_ref;
  if (opcode == OP_BERNOULLI_LOGIT_GLM_LPMF) {
    lp_ref = stan::math::bernoulli_logit_glm_lpmf<false>(y, X, alpha, beta);
  } else if (opcode == OP_POISSON_LOG_GLM_LPMF) {
    lp_ref = stan::math::poisson_log_glm_lpmf<false>(y, X, alpha, beta);
  } else {
    lp_ref =
        stan::math::neg_binomial_2_log_glm_lpmf<false>(y, X, alpha, beta, phi);
  }
  var value_ref = lp_ref * std::numeric_limits<double>::infinity();
  value_ref.grad();
  expect_eq_or_both_nan(name + " empty value", value, value_ref.val());
  expect_eq_or_both_nan(name + " empty alpha", grad[0], alpha.adj());
  for (int k = 0; k < K; ++k)
    expect_eq_or_both_nan(name + " empty beta" + std::to_string(k), grad[1 + k],
                          beta(k).adj());
  if (has_phi) expect_eq_or_both_nan(name + " empty phi", grad[3], phi.adj());
  stan::math::recover_memory();
}

// A per-row intercept: brms writes one whenever the model has a group-level
// term, and stan-math takes alpha as a vector there. The design matrix is
// also an ordinary differentiable argument, and a model may build it from
// parameters. Dropping its pullback surfaced as a 2-3.5% CmdStan gradient
// divergence in the signature-reference gate: the kernels bound X as a plain
// double map, so d(lp)/dX was silently zero while alpha and beta stayed exact.
static void check_glm(const std::string& tag, uint16_t opcode, bool propto,
                      int alpha_len, bool x_active) {
  using namespace stanli;
  using stan::math::var;
  const int rows = 6, cols = 3;
  const bool has_phi = opcode == OP_NEG_BINOMIAL_2_LOG_GLM_LPMF;
  const bool bern = opcode == OP_BERNOULLI_LOGIT_GLM_LPMF;

  std::vector<double> X((size_t)rows * cols), a((size_t)alpha_len),
      b((size_t)cols);
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i)
      X[(size_t)j * rows + i] = std::sin(0.31 * i + 0.7 * j);
  for (int i = 0; i < alpha_len; ++i) a[(size_t)i] = 0.15 - 0.08 * i;
  for (int i = 0; i < cols; ++i) b[(size_t)i] = 0.2 + 0.11 * i;
  std::vector<int> idata;
  for (int i = 0; i < rows; ++i) idata.push_back(bern ? i % 2 : 1 + (i % 4));
  append_glm_layout(idata, rows, cols, 0);

  const double seed = -0.73;
  OpList g;
  const int Xs = g.add_slot(rows * cols, x_active);
  const int as = g.add_slot(alpha_len, true);
  const int bs = g.add_slot(cols, true);
  const int ps = has_phi ? g.add_slot(1, true) : -1;
  const int lp = g.add_slot(1, false);
  const int ss = g.add_slot(1, false);
  const int total = g.add_slot(1, false);
  const int op = has_phi ? g.add_op(opcode, {Xs, as, bs, ps}, lp, idata)
                         : g.add_op(opcode, {Xs, as, bs}, lp, idata);
  g.ops[(size_t)op].variant =
      (uint8_t)((propto ? 0x80u : 0u) | (has_phi ? 0x0eu : 0x06u) |
                (x_active ? 0x01u : 0u));
  g.add_op(OP_MUL, {lp, ss}, total);
  g.result_slot = total;

  OpListRunner ex(std::move(g));
  std::copy(X.begin(), X.end(), x_active ? ex.param_ptr(Xs) : ex.value_ptr(Xs));
  std::copy(a.begin(), a.end(), ex.param_ptr(as));
  std::copy(b.begin(), b.end(), ex.param_ptr(bs));
  if (has_phi) ex.param_ptr(ps)[0] = 1.7;
  ex.value_ptr(ss)[0] = seed;
  std::vector<double> grad(
      (x_active ? X.size() : 0) + a.size() + b.size() + (has_phi ? 1 : 0), 0.0);
  const double got = ex.gradient(grad.data());

  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<double, -1, -1> Xd(rows, cols);
  Eigen::Matrix<var, -1, -1> Xv(rows, cols);
  for (size_t i = 0; i < X.size(); ++i) Xd.data()[i] = X[i];
  if (x_active)
    for (size_t i = 0; i < X.size(); ++i) Xv.data()[i] = X[i];
  Eigen::Matrix<var, -1, 1> av(alpha_len), bv(cols);
  for (int i = 0; i < alpha_len; ++i) av(i) = a[(size_t)i];
  for (int i = 0; i < cols; ++i) bv(i) = b[(size_t)i];
  var phi = 1.7;
  std::vector<int> y(idata.begin(), idata.begin() + rows);
  auto call = [&](const auto& x, const auto& alpha) {
    if (bern) {
      return propto
                 ? stan::math::bernoulli_logit_glm_lpmf<true>(y, x, alpha, bv)
                 : stan::math::bernoulli_logit_glm_lpmf<false>(y, x, alpha, bv);
    } else if (opcode == OP_POISSON_LOG_GLM_LPMF) {
      return propto ? stan::math::poisson_log_glm_lpmf<true>(y, x, alpha, bv)
                    : stan::math::poisson_log_glm_lpmf<false>(y, x, alpha, bv);
    }
    return propto ? stan::math::neg_binomial_2_log_glm_lpmf<true>(y, x, alpha,
                                                                  bv, phi)
                  : stan::math::neg_binomial_2_log_glm_lpmf<false>(y, x, alpha,
                                                                   bv, phi);
  };
  const auto with_alpha = [&](const auto& x) {
    return alpha_len == 1 ? call(x, av(0)) : call(x, av);
  };
  var ref = x_active ? with_alpha(Xv) : with_alpha(Xd);
  var scaled = ref * seed;
  stan::math::grad(scaled.vi_);
  expect_ulp(tag + " total", got, scaled.val(), 4);
  size_t at = 0;
  if (x_active)
    for (size_t i = 0; i < X.size(); ++i)
      expect_ulp(tag + " dX" + std::to_string(i), grad[at++],
                 Xv.data()[i].adj(), 4);
  for (int i = 0; i < alpha_len; ++i)
    expect_ulp(tag + " da" + std::to_string(i), grad[at++], av(i).adj(), 4);
  for (int i = 0; i < cols; ++i)
    expect_ulp(tag + " db" + std::to_string(i), grad[at++], bv(i).adj(), 4);
  if (has_phi) expect_ulp(tag + " dphi", grad[at], phi.adj(), 4);
}

static void check_glms() {
  using namespace stanli;
  const std::pair<const char*, uint16_t> glms[] = {
      {"bern glm", OP_BERNOULLI_LOGIT_GLM_LPMF},
      {"pois glm", OP_POISSON_LOG_GLM_LPMF},
      {"nb2 glm", OP_NEG_BINOMIAL_2_LOG_GLM_LPMF}};
  for (bool propto : {false, true}) {
    const std::string p = propto ? " propto" : "";
    for (const auto& [name, opcode] : glms)
      check_glm(std::string(name) + " valpha" + p, opcode, propto, 6, false);
  }
  for (bool propto : {false, true})
    for (int alpha_len : {1, 6}) {
      const std::string s = (propto ? std::string(" propto") : std::string()) +
                            (alpha_len == 1 ? "" : " valpha");
      for (const auto& [name, opcode] : glms)
        check_glm(std::string(name) + " dX" + s, opcode, propto, alpha_len,
                  true);
    }
}

// The largest distance of a categorical GLM partial from Stan Math's that
// check_tail_glm measured, in u * S (TESTING.md's default tier allows 20).
static double g_categorical_worst = 0.0;

// ordered_logistic_glm_lpmf (not propto) times seed, then its gradient
// (X, then beta, then the cutpoints), from formulas that keep cancellation
// out. With z_k = eta - c_k, a middle outcome's probability
// sigma(z_lo) - sigma(z_hi) is sigma(z_lo) sigma(-z_hi) (-expm1(c_lo - c_hi)),
// where c_lo - c_hi is exact for close cutpoints, and its log's derivative in
// eta is 1 - sigma(z_lo) - sigma(z_hi). Stan Math's ordered_logistic_glm_lpmf
// and ordered_logistic_lpmf subtract the two probabilities. For cutpoints
// 2^-20 apart their cutpoint partials land about 750 ULP from 60-digit values
// (measured with mpmath), and the kernel's land within 1 ULP of them.
static std::vector<double> ordered_glm_reference(
    const std::vector<double>& X, const std::vector<double>& beta,
    const std::vector<double>& cuts, const std::vector<int>& y, int rows,
    int cols, double seed) {
  const auto sigmoid = [](double z) {
    return z >= 0 ? 1.0 / (1.0 + std::exp(-z))
                  : std::exp(z) / (1.0 + std::exp(z));
  };
  const auto log_sigmoid = [](double z) {
    return z >= 0 ? -std::log1p(std::exp(-z)) : z - std::log1p(std::exp(z));
  };
  const int n_cuts = (int)cuts.size();
  std::vector<double> out(1 + X.size() + beta.size() + cuts.size(), 0.0);
  double* dX = out.data() + 1;
  double* dbeta = dX + X.size();
  double* dcut = dbeta + beta.size();
  std::vector<double> lps((size_t)rows);
  for (int i = 0; i < rows; ++i) {
    double eta = 0.0;
    for (int j = 0; j < cols; ++j)
      eta += X[(size_t)j * rows + i] * beta[(size_t)j];
    const int k = y[(size_t)i];
    double lp, deta;
    if (k == 1) {
      const double z = eta - cuts[0];
      lp = log_sigmoid(-z);
      deta = -sigmoid(z);
      dcut[0] += seed * sigmoid(z);
    } else if (k == n_cuts + 1) {
      const double z = eta - cuts[(size_t)n_cuts - 1];
      lp = log_sigmoid(z);
      deta = sigmoid(-z);
      dcut[n_cuts - 1] -= seed * sigmoid(-z);
    } else {
      const double lo = cuts[(size_t)k - 2], hi = cuts[(size_t)k - 1];
      const double a = eta - lo, b = eta - hi;
      const double gap = -std::expm1(lo - hi);
      lp = log_sigmoid(a) + log_sigmoid(-b) + std::log(gap);
      deta = sigmoid(-a) - sigmoid(b);
      // d lp / d lo = -sigma'(a) / p and d lp / d hi = sigma'(b) / p.
      dcut[k - 2] -= seed * sigmoid(-a) / (sigmoid(-b) * gap);
      dcut[k - 1] += seed * sigmoid(b) / (sigmoid(a) * gap);
    }
    lps[(size_t)i] = lp;
    for (int j = 0; j < cols; ++j) {
      dX[(size_t)j * rows + i] = seed * deta * beta[(size_t)j];
      dbeta[j] += seed * deta * X[(size_t)j * rows + i];
    }
  }
  out[0] = seed * stanli::pairwise_sum(lps.data(), rows);
  return out;
}

// Compare the compact GLM kernels with a weighted nested-tape reference.

static void check_tail_glm(const std::string& tag, uint16_t opcode, bool propto,
                           const std::vector<int>& idata, int rows, int cols,
                           int alpha_len, int beta_len, double seed = -0.73,
                           bool scalar_y = false, bool tails = false) {
  using namespace stanli;
  using stan::math::var;
  std::vector<double> X((size_t)rows * cols), a((size_t)alpha_len),
      b((size_t)beta_len);
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i)
      X[(size_t)j * rows + i] = std::sin(0.31 * i + 0.7 * j);
  for (int i = 0; i < alpha_len; ++i) a[(size_t)i] = 0.15 - 0.08 * i;
  for (int i = 0; i < beta_len; ++i) b[(size_t)i] = 0.2 + 0.11 * i;
  if (tails) {
    // Every fourth row far out in a tail (its linear predictor reaches about
    // +-45), and cutpoints 2^-20 apart, so that a middle outcome's
    // probability is small and the cutpoints' partials are large.
    for (int j = 0; j < cols; ++j)
      for (int i = 0; i < rows; i += 4) X[(size_t)j * rows + i] *= 200.0;
    for (int i = 0; i < beta_len; ++i) b[(size_t)i] = 0.2 + 0x1p-20 * i;
  }

  OpList g;
  const int Xs = g.add_slot(rows * cols, true);
  const int as = g.add_slot(alpha_len, true);
  const int bs = g.add_slot(beta_len, true);
  const int lp = g.add_slot(1, false);
  const int ss = g.add_slot(1, false);
  const int total = g.add_slot(1, false);
  const int op = g.add_op(opcode, {Xs, as, bs}, lp, idata);
  // Lowering marks each autodiff argument active. The binomial kernel
  // forms only the active arguments' partials, so it gets the bits that
  // lowering emits for three parameters.
  g.ops[(size_t)op].variant = propto ? 0x87u : 0x00u;
  g.add_op(OP_MUL, {lp, ss}, total);
  g.result_slot = total;

  OpListRunner ex(std::move(g));
  std::copy(X.begin(), X.end(), ex.param_ptr(Xs));
  std::copy(a.begin(), a.end(), ex.param_ptr(as));
  std::copy(b.begin(), b.end(), ex.param_ptr(bs));
  ex.value_ptr(ss)[0] = seed;
  std::vector<double> grad(X.size() + a.size() + b.size(), 0.0);
  const double got = ex.gradient(grad.data());

  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<var, -1, -1> Xv(rows, cols);
  for (size_t i = 0; i < X.size(); ++i) Xv.data()[i] = X[i];
  Eigen::Matrix<var, -1, 1> av(alpha_len), bv(beta_len);
  for (int i = 0; i < alpha_len; ++i) av(i) = a[(size_t)i];
  for (int i = 0; i < beta_len; ++i) bv(i) = b[(size_t)i];
  var ref;
  if (opcode == OP_CATEGORICAL_LOGIT_GLM_LPMF) {
    std::vector<int> yy(idata.begin(), idata.begin() + rows);
    Eigen::Matrix<var, -1, -1> bm(cols, beta_len / cols);
    for (int i = 0; i < beta_len; ++i) bm.data()[i] = bv(i);
    auto call = [&](const auto& y) {
      return propto
                 ? stan::math::categorical_logit_glm_lpmf<true>(y, Xv, av, bm)
                 : stan::math::categorical_logit_glm_lpmf<false>(y, Xv, av, bm);
    };
    ref = scalar_y ? call(yy[0]) : call(yy);
    var scaled_cat = ref * seed;
    stan::math::grad(scaled_cat.vi_);
    if (rows <= kPlainSumMax) {
      expect_eq_or_both_nan(tag + " total", got, scaled_cat.val());
    } else {
      // Past kPlainSumMax rows the kernel adds the rows' log probabilities
      // with compensation rather than Stan Math's three sums.
      ExactSum rows_lp;
      for (int n = 0; n < rows; ++n) {
        Eigen::VectorXd lin(beta_len / cols);
        for (int j = 0; j < lin.size(); ++j) {
          double v = 0.0;
          for (int c = 0; c < cols; ++c)
            v += X[(size_t)c * rows + n] * b[(size_t)j * cols + c];
          lin(j) = v + a[(size_t)j];
        }
        rows_lp.add(stan::math::categorical_logit_lpmf(
            scalar_y ? yy[0] : yy[(size_t)n], lin));
      }
      const double want = rows_lp.value() * seed;
      if (std::isfinite(want) || std::isfinite(got))
        expect_ulp(tag + " total", got, want, 2);
      else
        expect_eq_or_both_nan(tag + " total", got, want);
    }
    // The kernel takes its exps from exp_span (block_spans.hpp), within 2
    // ULP of Stan Math's std::exp. The softmax sums, and the counts less
    // them, cancel, so a partial can move by many of its own ULP. Each
    // partial is held to the default tier of TESTING.md against Stan Math:
    // |got - want| <= 20 * u * S, with S = max(A, F) per unit seed, A the
    // sum of the magnitudes of the partial's terms (its absolute condition
    // scale) and F the gradient's largest finite entry.
    const int K = beta_len / cols;
    const double abs_seed = std::abs(seed);
    std::vector<double> cond(grad.size(), 0.0);
    for (int n = 0; n < rows; ++n) {
      std::vector<double> p((size_t)K);
      double m = -std::numeric_limits<double>::infinity();
      for (int k = 0; k < K; ++k) {
        double v = 0.0;
        for (int c = 0; c < cols; ++c)
          v += X[(size_t)c * rows + n] * b[(size_t)k * cols + c];
        p[(size_t)k] = v + a[(size_t)k];
        m = std::max(m, p[(size_t)k]);
      }
      double sum = 0.0;
      for (double& v : p) sum += (v = std::exp(v - m));
      for (double& v : p) v /= sum;
      const int yi = (scalar_y ? yy[0] : yy[(size_t)n]) - 1;
      for (int c = 0; c < cols; ++c) {
        double t = std::abs(b[(size_t)yi * cols + c]);
        for (int k = 0; k < K; ++k)
          t += p[(size_t)k] * std::abs(b[(size_t)k * cols + c]);
        cond[(size_t)c * rows + n] += t;
      }
      for (int k = 0; k < K; ++k) {
        const double w = p[(size_t)k] + (k == yi ? 1.0 : 0.0);
        cond[X.size() + (size_t)k] += w;
        for (int c = 0; c < cols; ++c)
          cond[X.size() + (size_t)alpha_len + (size_t)k * cols + c] +=
              std::abs(X[(size_t)c * rows + n]) * w;
      }
    }
    // F over the finite entries, as TESTING.md takes it.
    double floor = 0.0;
    const auto widen = [&](double v) {
      if (std::isfinite(v)) floor = std::max(floor, std::abs(v));
    };
    for (size_t i = 0; i < X.size(); ++i) widen(Xv.data()[i].adj());
    for (int i = 0; i < alpha_len; ++i) widen(av(i).adj());
    for (int i = 0; i < beta_len; ++i) widen(bm.data()[i].adj());
    const auto check_partial = [&](const std::string& name, size_t i,
                                   double got_i, double want) {
      if (!std::isfinite(want) || !std::isfinite(got_i) || abs_seed == 0.0 ||
          !std::isfinite(abs_seed)) {
        expect_eq_or_both_nan(name, got_i, want);
        return;
      }
      const double scale = std::max(cond[i], floor / abs_seed);
      const double bound = 20.0 * 0x1.0p-53 * scale;
      g_categorical_worst = std::max(
          g_categorical_worst, std::abs(got_i - want) / abs_seed / bound * 20);
      if (std::abs(got_i - want) / abs_seed > bound) {
        ++failures;
        std::printf("FAIL %s got %.17g want %.17g (%.3g of 20 u S, S %g)\n",
                    name.c_str(), got_i, want,
                    std::abs(got_i - want) / abs_seed / bound, scale);
      }
    };
    size_t at = 0;
    for (size_t i = 0; i < X.size(); ++i, ++at)
      check_partial(tag + " dX" + std::to_string(i), at, grad[at],
                    Xv.data()[i].adj());
    for (int i = 0; i < alpha_len; ++i, ++at)
      check_partial(tag + " da" + std::to_string(i), at, grad[at], av(i).adj());
    for (int i = 0; i < beta_len; ++i, ++at)
      check_partial(tag + " db" + std::to_string(i), at, grad[at],
                    bm.data()[i].adj());
    expect_eq_or_both_nan(tag + " value-only", ex.forward_value_only(), got);
    std::vector<double> repeated(grad.size());
    expect_eq_or_both_nan(tag + " reused total", ex.gradient(repeated.data()),
                          got);
    for (size_t i = 0; i < grad.size(); ++i)
      expect_eq_or_both_nan(tag + " reused gradient", repeated[i], grad[i]);
    return;
  } else {
    std::vector<int> yy(idata.begin(), idata.begin() + rows);
    ref = propto ? stan::math::ordered_logistic_glm_lpmf<true>(yy, Xv, av, bv)
                 : stan::math::ordered_logistic_glm_lpmf<false>(yy, Xv, av, bv);
  }
  var scaled = ref * seed;
  stan::math::grad(scaled.vi_);
  // The values to compare with: the total, then the partials in grad's order.
  std::vector<double> want{scaled.val()};
  for (size_t i = 0; i < X.size(); ++i) want.push_back(Xv.data()[i].adj());
  for (int i = 0; i < alpha_len; ++i) want.push_back(av(i).adj());
  for (int i = 0; i < beta_len; ++i) want.push_back(bv(i).adj());
  // The tail inputs take their partials from ordered_glm_reference. Their
  // total stays Stan Math's, which does not share the kernel's formulas.
  if (tails && !propto) {
    const double total = want[0];
    want = ordered_glm_reference(
        X, a, b, std::vector<int>(idata.begin(), idata.begin() + rows), rows,
        cols, seed);
    want[0] = total;
  }
  // ordered_logistic_core computes d_loc = inv2 - inv1_pos directly without
  // Stan Math's d1 - d2 subtraction cancellation (~15 ULP worst measured gap
  // vs Stan Math on close cutpoints, while within 1 ULP of 50-digit truth).
  // From 8 rows (kOrderedSpanMin) it also takes its exps and log1ps from
  // block_spans.hpp, each within 2 ULP of libm, and a d_loc that cancels to
  // near zero moves by many of its own ULP. There each partial is held within
  // 16 ULP of the reference at the scale TESTING.md measures a gradient entry
  // by: the larger of the entry and the gradient's largest entry. The tail
  // inputs are held at that scale at every row count, and against
  // ordered_glm_reference rather than Stan Math.
  const bool spans = rows >= 8 || tails;
  double floor = 0.0;
  if (opcode == OP_ORDERED_LOGISTIC_GLM_LPMF && spans) {
    const auto widen = [&](double v) {
      if (std::isfinite(v)) floor = std::max(floor, std::abs(v));
    };
    for (size_t i = 1; i < want.size(); ++i) widen(want[i]);
  }
  double worst = 0.0;
  const auto check_val = [&](const std::string& name, double a, double b) {
    if (opcode == OP_ORDERED_LOGISTIC_GLM_LPMF && std::isfinite(b) && spans) {
      const double scale = std::max(std::abs(b), floor);
      worst = std::max(
          worst, std::abs(a - b) / (std::nextafter(scale, 1e308) - scale));
      expect_ulp_of(name, a, b, scale, 16);
    } else if (opcode == OP_ORDERED_LOGISTIC_GLM_LPMF && std::isfinite(b)) {
      expect_ulp(name, a, b, 16);
    } else {
      expect_eq_or_both_nan(name, a, b);
    }
  };
  // The total has its own bound. Each row's log probability is at most 0, so
  // the sum does not cancel, and it is held within 16 ULP of Stan Math's
  // total rather than at the scale of the largest partial.
  if (opcode == OP_ORDERED_LOGISTIC_GLM_LPMF && std::isfinite(want[0])) {
    expect_ulp(tag + " total", got, want[0], 16);
    if (spans)
      print_ulp_measure("test_glm", tag + " total, ULP",
                        (double)ulp_distance(got, want[0]), 16);
  } else {
    check_val(tag + " total", got, want[0]);
  }
  size_t at = 0;
  for (size_t i = 0; i < X.size(); ++i, ++at)
    check_val(tag + " dX" + std::to_string(i), grad[at], want[at + 1]);
  for (int i = 0; i < alpha_len; ++i, ++at)
    check_val(tag + " da" + std::to_string(i), grad[at], want[at + 1]);
  for (int i = 0; i < beta_len; ++i, ++at)
    check_val(tag + " db" + std::to_string(i), grad[at], want[at + 1]);
  if (opcode == OP_ORDERED_LOGISTIC_GLM_LPMF && spans)
    print_ulp_measure("test_glm", tag + " partials, ULP of S", worst, 16);
}

static void check_tail_glms() {
  using namespace stanli;
  const int rows = 5, cols = 3;
  const int cats = 3;
  std::vector<int> cat;
  for (int i = 0; i < rows; ++i) cat.push_back(1 + (i % cats));
  append_glm_layout(cat, rows, cols, 0);
  check_tail_glm("cat glm", OP_CATEGORICAL_LOGIT_GLM_LPMF, false, cat, rows,
                 cols, cats, cols * cats);
  check_tail_glm("cat glm propto", OP_CATEGORICAL_LOGIT_GLM_LPMF, true, cat,
                 rows, cols, cats, cols * cats);

  // Empty outcomes and one-category models disconnect the density; infinite
  // output weights must not invent a derivative connection. Scalar outcomes
  // retain their distinct Stan Math overload.
  for (int nr : {0, 1, 2, 40})
    for (int nc : {1, 3})
      for (int categories : {1, 2, 3, 8})
        for (bool propto : {false, true})
          for (bool scalar : {false, true}) {
            if (scalar && nr == 0) continue;
            std::vector<int> outcomes;
            for (int i = 0; i < nr; ++i)
              outcomes.push_back(scalar ? 1 : 1 + i % categories);
            append_glm_layout(outcomes, nr, nc,
                              scalar ? kGlmScalarFirstOutcome : 0);
            for (double weight : {0.0, -0.0, 1.0, -1.3, 1e308, 1e-308,
                                  std::numeric_limits<double>::infinity()})
              check_tail_glm("categorical recorder",
                             OP_CATEGORICAL_LOGIT_GLM_LPMF, propto, outcomes,
                             nr, nc, categories, nc * categories, weight,
                             scalar);
          }

  // in = {X, beta, cutpoints}: the cutpoints ride the `alpha` slot here and
  // must stay ordered.
  check_tail_glm("ord glm", OP_ORDERED_LOGISTIC_GLM_LPMF, false, cat, rows,
                 cols, cols, cats - 1);
  check_tail_glm("ord glm propto", OP_ORDERED_LOGISTIC_GLM_LPMF, true, cat,
                 rows, cols, cols, cats - 1);
  // 40 observations, enough that the kernel takes its exps and log1ps from
  // block_spans.hpp (kOrderedSpanMin in matrix_ordered.cpp).
  const int long_rows = 40;
  std::vector<int> cat_long;
  for (int i = 0; i < long_rows; ++i) cat_long.push_back(1 + (i % cats));
  append_glm_layout(cat_long, long_rows, cols, 0);
  check_tail_glm("ord glm long", OP_ORDERED_LOGISTIC_GLM_LPMF, false, cat_long,
                 long_rows, cols, cols, cats - 1);
  // The kernel works through observations in chunks of 64 and takes its
  // exps and log1ps from block_spans.hpp only for a chunk of at least 8
  // (kOrderedSpanMin). 7 and 8 rows sit either side of that, and 71 and 72
  // put a 7- or 8-row chunk after a full one.
  for (int n : {7, 8, 71, 72}) {
    std::vector<int> cat_n;
    for (int i = 0; i < n; ++i) cat_n.push_back(1 + (i % cats));
    append_glm_layout(cat_n, n, cols, 0);
    check_tail_glm("ord glm tails " + std::to_string(n),
                   OP_ORDERED_LOGISTIC_GLM_LPMF, false, cat_n, n, cols, cols,
                   cats - 1, -0.73, false, true);
  }
  check_tail_glm("ord glm empty", OP_ORDERED_LOGISTIC_GLM_LPMF, false,
                 {0, cols, 0}, 0, cols, cols, cats - 1,
                 std::numeric_limits<double>::infinity());
  print_ulp_measure("test_glm", "categorical partials vs Stan Math, u S",
                    g_categorical_worst, 20);
}

// Reverse replay must accumulate into an adjoint already written by a
// later consumer in the same order as Stan's tape. Grouping the density's
// two logit contributions before adding that existing 0.1 changes one bit.
static void test_categorical_existing_adjoint() {
  using namespace stanli;
  OpList g;
  const int beta = g.add_slot(3, true);
  const int outcome = g.add_slot(1, false);
  const int cat = g.add_slot(1, false);
  const int cat_op = g.add_op(OP_CATEGORICAL, {outcome, beta}, cat);
  g.ops[(size_t)cat_op].variant =
      kCategoricalLogit | kCategoricalScalarOutcome | kCategoricalArgAutodiff;
  const int beta0 = g.add_slot(1, false);
  g.add_op(OPLIST_INDEX, {beta}, beta0, {0});
  const int scale = g.add_slot(1, false);
  const int linear = g.add_slot(1, false);
  g.add_op(OP_MUL, {beta0, scale}, linear);
  const int total = g.add_slot(1, false);
  g.add_op(OP_ADD, {cat, linear}, total);
  g.result_slot = total;

  OpListRunner ex(std::move(g));
  std::fill(ex.params_data(), ex.params_data() + 3, -2.0);
  ex.value_ptr(outcome)[0] = 1.0;
  ex.value_ptr(scale)[0] = 0.1;
  double got_grad[3];
  const double got = ex.gradient(got_grad);

  Eigen::Matrix<stan::math::var, -1, 1> ref_beta(3);
  ref_beta << -2.0, -2.0, -2.0;
  stan::math::var ref_cat =
      stan::math::categorical_logit_lpmf<false>(1, ref_beta);
  stan::math::var ref_linear = ref_beta(0) * 0.1;
  stan::math::var ref = ref_cat + ref_linear;
  ref.grad();
  expect_eq("categorical existing-adjoint value", got, ref.val());
  for (int i = 0; i < 3; ++i)
    expect_eq("categorical existing-adjoint g" + std::to_string(i), got_grad[i],
              ref_beta(i).adj());
  stan::math::recover_memory();
}

// The native scalar probability rule has one selected reciprocal. Pin its
// non-unit upstream seed, += into an adjoint a later consumer already
// wrote, propto/type behavior, and value-only -> gradient reuse against the
// exact Stan tape it replaces.
static void test_categorical_native_scalar() {
  using namespace stanli;
  OpList g;
  const int theta = g.add_slot(3, true);
  const int outcome = g.add_slot(1, false);
  const int cat = g.add_slot(1, false);
  const int cat_op = g.add_op(OP_CATEGORICAL, {outcome, theta}, cat);
  g.ops[(size_t)cat_op].variant =
      kCategoricalScalarOutcome | kCategoricalArgAutodiff | 0x80u;
  const int cat_scale = g.add_slot(1, false);
  const int scaled_cat = g.add_slot(1, false);
  g.add_op(OP_MUL, {cat, cat_scale}, scaled_cat);
  const int selected = g.add_slot(1, false);
  g.add_op(OPLIST_INDEX, {theta}, selected, {1});
  const int linear_scale = g.add_slot(1, false);
  const int linear = g.add_slot(1, false);
  g.add_op(OP_MUL, {selected, linear_scale}, linear);
  const int total = g.add_slot(1, false);
  g.add_op(OP_ADD, {scaled_cat, linear}, total);
  g.result_slot = total;

  OpListRunner ex(std::move(g));
  const double point[3] = {0.2, 0.7, 0.1};
  std::copy(std::begin(point), std::end(point), ex.params_data());
  ex.value_ptr(outcome)[0] = 2.0;
  ex.value_ptr(cat_scale)[0] = 0.3;
  ex.value_ptr(linear_scale)[0] = -0.2;
  expect_eq("categorical native value-only propto", ex.forward_value_only(),
            stan::math::categorical_lpmf<false>(
                2, Eigen::Map<const Eigen::VectorXd>(point, 3)) *
                    0.3 +
                point[1] * -0.2);
  double got_grad[3];
  const double got = ex.gradient(got_grad);

  Eigen::Matrix<stan::math::var, -1, 1> ref_theta(3);
  ref_theta << point[0], point[1], point[2];
  stan::math::var ref = stan::math::categorical_lpmf<true>(2, ref_theta) * 0.3 +
                        ref_theta(1) * -0.2;
  ref.grad();
  expect_eq("categorical native scalar value", got, ref.val());
  for (int i = 0; i < 3; ++i)
    expect_eq("categorical native scalar g" + std::to_string(i), got_grad[i],
              ref_theta(i).adj());
  stan::math::recover_memory();
}

// The scratch that the kernel asks for: one double per row for the logit
// scalar-outcome forms with an active argument, and none otherwise.
static int64_t categorical_scratch_len(uint8_t variant, int32_t rows,
                                       int32_t width) {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_CATEGORICAL);
  KernelShape shape;
  shape.opcode = OP_CATEGORICAL;
  shape.variant = variant;
  shape.n_in = 2;
  shape.in_len[0] = rows;
  shape.in_len[1] = int64_t(rows) * width;
  shape.out_len = 1;
  return kernel->scratch_size ? kernel->scratch_size(shape) : 0;
}

// Direct kernel edges for the same rule. A scalar categorical log only
// connects the selected probability: an infinite seed must leave an
// unselected signed zero untouched, while a zero seed over a selected zero
// still follows the connected log edge and forms 0 / 0. Reusing the context
// also pins that the probability form carries no hidden scratch state.
static void test_categorical_native_kernel_edges() {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_CATEGORICAL);
  expect_true("categorical native kernel registered", kernel != nullptr);
  // The forward keeps each row's log_sum_exp for the backward. Only the
  // logit form with an active argument computes one.
  expect_true("categorical kernel declares scratch",
              kernel && kernel->scratch_size != nullptr);
  const uint8_t logit_rows =
      kCategoricalRows | kCategoricalScalarOutcome | kCategoricalLogit;
  expect_true(
      "categorical probability scalar has no scratch",
      categorical_scratch_len(
          kCategoricalScalarOutcome | kCategoricalArgAutodiff, 1, 2) == 0);
  expect_true(
      "categorical logit scalar scratch is one row",
      categorical_scratch_len(kCategoricalScalarOutcome | kCategoricalLogit |
                                  kCategoricalArgAutodiff,
                              1, 5) == 1);
  expect_true(
      "categorical logit rows scratch is one per row",
      categorical_scratch_len(logit_rows | kCategoricalArgAutodiff, 7, 5) == 7);
  expect_true("categorical data logit rows have no scratch",
              categorical_scratch_len(logit_rows, 7, 5) == 0);
  expect_true("categorical array logit has no scratch",
              categorical_scratch_len(
                  kCategoricalLogit | kCategoricalArgAutodiff, 7, 5) == 0);
  if (kernel) {
    double outcome = 1.0;
    double theta[2] = {1.0, 0.0};
    double theta_adj[2] = {0.0, -0.0};
    double out = 0.0;
    KernelCtx ctx{};
    ctx.n_in = 2;
    ctx.in[0] = Desc{&outcome, 1};
    ctx.in[1] = Desc{theta, 2};
    ctx.in_adj[0] = Desc{nullptr, 1};
    ctx.in_adj[1] = Desc{theta_adj, 2};
    ctx.out = Desc{&out, 1};
    ctx.variant = kCategoricalScalarOutcome | kCategoricalArgAutodiff | 0x80u;

    kernel->forward(ctx);
    ctx.out_adj = std::numeric_limits<double>::infinity();
    kernel->backward(ctx);
    expect_true("categorical native infinite selected adjoint",
                std::isinf(theta_adj[0]) && theta_adj[0] > 0.0);
    expect_true("categorical native unselected signed zero",
                theta_adj[1] == 0.0 && std::signbit(theta_adj[1]));

    theta[0] = 0.0;
    theta[1] = 1.0;
    theta_adj[0] = 0.0;
    theta_adj[1] = -0.0;
    kernel->forward(ctx);
    expect_true("categorical native selected zero value",
                std::isinf(out) && out < 0.0);
    ctx.out_adj = 0.0;
    kernel->backward(ctx);
    expect_true("categorical native selected zero topology",
                std::isnan(theta_adj[0]));
    expect_true("categorical native repeated unselected zero",
                theta_adj[1] == 0.0 && std::signbit(theta_adj[1]));

    outcome = 2.0;
    theta[0] = 0.2;
    theta[1] = 0.8;
    ctx.in_adj[1] = Desc{nullptr, 2};
    kernel->forward(ctx);
    expect_eq("categorical native null-adjoint value", out, std::log(0.8));
    ctx.out_adj = 1.0;
    kernel->backward(ctx);  // active source type, but no graph adjoint edge
  }
}

// Scalar logits can bypass the var tape, but must retain the subtraction
// and scalar-exp reverse order even for prefilled or signed-zero adjoints.
static void test_categorical_logit_scalar_bits() {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_CATEGORICAL);
  const double inf = std::numeric_limits<double>::infinity();
  const auto same_bits = [](double a, double b) {
    return (std::isnan(a) && std::isnan(b)) ||
           std::memcmp(&a, &b, sizeof(double)) == 0;
  };
  for (int n : {1, 2, 3, 8, 32})
    for (int selected = 1; selected <= n; ++selected)
      for (double scale : {0.0, 1.0, 1000.0, 1e308})
        for (double weight : {0.0, -0.0, 1.0, -1.3, 1e308, 1e-308, inf})
          for (bool propto : {false, true}) {
            stan::math::nested_rev_autodiff nested;
            Eigen::VectorXd beta(n), adj(n);
            Eigen::Matrix<stan::math::var, -1, 1> ref_beta(n);
            for (int i = 0; i < n; ++i) {
              beta(i) = scale * std::sin(i + 1.0);
              ref_beta(i) = beta(i);
              adj(i) = i % 2 ? -0.0 : 0.3125;
              ref_beta(i).adj() = adj(i);
            }
            double outcome = selected, out = 0;
            KernelCtx ctx{};
            ctx.n_in = 2;
            ctx.in[0] = Desc{&outcome, 1};
            ctx.in[1] = Desc{beta.data(), n};
            ctx.in_adj[1] = Desc{adj.data(), n};
            ctx.out = Desc{&out, 1};
            ctx.out_adj = weight;
            ctx.variant = kCategoricalScalarOutcome | kCategoricalLogit |
                          kCategoricalArgAutodiff | (propto ? 0x80u : 0u);
            std::vector<double> scratch(
                (size_t)categorical_scratch_len(ctx.variant, 1, n),
                std::numeric_limits<double>::quiet_NaN());
            ctx.scratch = scratch.data();
            kernel->forward(ctx);
            kernel->backward(ctx);
            stan::math::var lp =
                propto ? stan::math::categorical_logit_lpmf<true>(selected,
                                                                  ref_beta)
                       : stan::math::categorical_logit_lpmf<false>(selected,
                                                                   ref_beta);
            stan::math::var ref = lp * weight;
            stan::math::grad(ref.vi_);
            expect_true("native scalar categorical logit value bits",
                        same_bits(out * weight, ref.val()));
            for (int i = 0; i < n; ++i)
              expect_true("native scalar categorical logit gradient bits",
                          same_bits(adj(i), ref_beta(i).adj()));
          }
}

// One op over several rows does each row's scalar-outcome arithmetic: the
// value is the rows' lps added left to right from zero, as the chained
// ADD_N of per-row terms adds them, and every gradient is that row's own.
// Outcome and logit checks still reject per row.
static void test_categorical_rows() {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_CATEGORICAL);
  const int rows = 3, k = 4;
  const double outcomes[rows] = {2.0, 4.0, 1.0};
  const auto run = [&](uint8_t form, const double* arg, const double* seed_adj,
                       double weight, double* adj) {
    double out = 0.0;
    KernelCtx ctx{};
    ctx.n_in = 2;
    ctx.in[0] = Desc{const_cast<double*>(outcomes), rows};
    ctx.in[1] = Desc{const_cast<double*>(arg), rows * k};
    ctx.in_adj[1] = Desc{adj, rows * k};
    ctx.out = Desc{&out, 1};
    ctx.out_adj = weight;
    ctx.variant = kCategoricalRows | kCategoricalScalarOutcome |
                  kCategoricalArgAutodiff | form;
    std::vector<double> scratch(
        (size_t)categorical_scratch_len(ctx.variant, rows, k),
        std::numeric_limits<double>::quiet_NaN());
    ctx.scratch = scratch.data();
    std::copy(seed_adj, seed_adj + rows * k, adj);
    kernel->forward(ctx);
    kernel->backward(ctx);
    return out;
  };
  const double logits[rows * k] = {0.3,  -1.2, 2.5, 0.0, 1e-3, 4.0,
                                   -0.5, 7.25, 0.1, 0.2, 0.3,  -9.0};
  const double probs[rows * k] = {0.125, 0.25,  0.5,  0.125, 0.5,   0.25,
                                  0.125, 0.125, 0.25, 0.25,  0.375, 0.125};
  double seed[rows * k];
  for (int i = 0; i < rows * k; ++i) seed[i] = i % 2 ? -0.0 : 0.3125;
  for (uint8_t form : {kCategoricalLogit, (uint8_t)0}) {
    const double* arg = form ? logits : probs;
    const std::string what =
        std::string("categorical rows ") + (form ? "logit" : "probability");
    double adj[rows * k];
    double got = 0.0;
    try {
      got = run(form, arg, seed, -1.3, adj);
    } catch (const std::exception& e) {
      expect_true(what + " evaluates (" + e.what() + ")", false);
      continue;
    }
    stan::math::nested_rev_autodiff nested;
    double want = 0.0;
    stan::math::var total = 0.0;
    Eigen::Matrix<stan::math::var, -1, 1> ref(rows * k);
    for (int i = 0; i < rows * k; ++i) ref(i) = arg[i];
    for (int i = 0; i < rows * k; ++i) ref(i).adj() = seed[i];
    for (int r = 0; r < rows; ++r) {
      const Eigen::Matrix<stan::math::var, -1, 1> row = ref.segment(r * k, k);
      const int y = (int)outcomes[r];
      stan::math::var lp =
          form ? stan::math::categorical_logit_lpmf<false>(y, row)
               : stan::math::categorical_lpmf<false>(y, row);
      want += lp.val();
      total += lp * -1.3;
    }
    stan::math::grad(total.vi_);
    expect_eq(what + " value", got, want);
    for (int i = 0; i < rows * k; ++i)
      expect_eq(what + " g" + std::to_string(i), adj[i], ref(i).adj());
  }

  const auto throws = [&](const double* arg, uint8_t form, double bad_y) {
    double y[rows] = {outcomes[0], bad_y, outcomes[2]};
    double out = 0.0, adj[rows * k] = {};
    KernelCtx ctx{};
    ctx.n_in = 2;
    ctx.in[0] = Desc{y, rows};
    ctx.in[1] = Desc{const_cast<double*>(arg), rows * k};
    ctx.in_adj[1] = Desc{adj, rows * k};
    ctx.out = Desc{&out, 1};
    ctx.variant = kCategoricalRows | kCategoricalScalarOutcome |
                  kCategoricalArgAutodiff | form;
    std::vector<double> scratch(
        (size_t)categorical_scratch_len(ctx.variant, rows, k));
    ctx.scratch = scratch.data();
    try {
      kernel->forward(ctx);
    } catch (const std::domain_error&) {
      return true;
    } catch (const std::exception&) {
      return false;
    }
    return false;
  };
  expect_true("categorical rows outcome above support",
              throws(logits, kCategoricalLogit, k + 1.0));
  expect_true("categorical rows outcome below support",
              throws(logits, kCategoricalLogit, 0.0));
  expect_true("categorical rows probability outcome support",
              throws(probs, 0, k + 1.0));
  double bad[rows * k];
  std::copy(std::begin(logits), std::end(logits), bad);
  bad[k + 2] = std::numeric_limits<double>::infinity();
  expect_true("categorical rows non-finite logit",
              throws(bad, kCategoricalLogit, outcomes[1]));
}

// Differential parity between the column-major row-panel categorical_logit
// kernel and OP_CATEGORICAL (both stack K <= 32 and heap K > 32 buffers, plus
// malformed outcome rejection).
static void test_rp_cat_logit_parity() {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_CATEGORICAL);
  const auto same_bits = [](double a, double b) {
    return (std::isnan(a) && std::isnan(b)) ||
           std::memcmp(&a, &b, sizeof(double)) == 0;
  };
  for (int k : {4, 35}) {
    const int rows = 5;
    std::vector<double> y(rows);
    for (int r = 0; r < rows; ++r) y[r] = (double)(((r * 3 + 1) % k) + 1);
    std::vector<double> rm((size_t)rows * (size_t)k);
    std::vector<double> cm((size_t)rows * (size_t)k);
    std::vector<double> seed_rm((size_t)rows * (size_t)k);
    std::vector<double> seed_cm((size_t)rows * (size_t)k);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < k; ++c) {
        const double v = 0.17 * (double)(c - k / 2) - 0.31 * (double)r +
                         ((r + c) % 3 == 0 ? 1.5 : -0.75);
        const double s = ((r + c) % 2 == 0) ? -0.0 : 0.25;
        rm[(size_t)r * (size_t)k + (size_t)c] = v;
        cm[(size_t)c * (size_t)rows + (size_t)r] = v;
        seed_rm[(size_t)r * (size_t)k + (size_t)c] = s;
        seed_cm[(size_t)c * (size_t)rows + (size_t)r] = s;
      }
    }
    const double weight = -1.25;
    double out_ref = 0.0, out_rp = 0.0;
    std::vector<double> adj_ref = seed_rm, adj_rp = seed_cm;
    std::vector<double> scratch_ref(rows, 0.0), scratch_rp(rows, 0.0);
    {
      KernelCtx ctx{};
      ctx.n_in = 2;
      ctx.in[0] = Desc{y.data(), rows};
      ctx.in[1] = Desc{rm.data(), rows * k};
      ctx.in_adj[1] = Desc{adj_ref.data(), rows * k};
      ctx.out = Desc{&out_ref, 1};
      ctx.out_adj = weight;
      ctx.variant = kCategoricalRows | kCategoricalScalarOutcome |
                    kCategoricalArgAutodiff | kCategoricalLogit;
      ctx.scratch = scratch_ref.data();
      kernel->forward(ctx);
      kernel->backward(ctx);
    }
    {
      ir::RowPanelCatLogitDesc desc{rows, k};
      KernelCtx ctx{};
      ctx.n_in = 2;
      ctx.in[0] = Desc{y.data(), rows};
      ctx.in[1] = Desc{cm.data(), rows * k};
      ctx.in_adj[1] = Desc{adj_rp.data(), rows * k};
      ctx.out = Desc{&out_rp, 1};
      ctx.out_adj = weight;
      ctx.udata = &desc;
      ctx.scratch = scratch_rp.data();
      ir::rp_cat_logit_fwd(ctx);
      ir::rp_cat_logit_bwd(ctx);
    }
    const std::string tag = "rp_cat_logit parity K=" + std::to_string(k);
    expect_true(tag + " value bitwise", same_bits(out_rp, out_ref));
    int bad_g = 0;
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < k; ++c) {
        if (!same_bits(adj_rp[(size_t)c * (size_t)rows + (size_t)r],
                       adj_ref[(size_t)r * (size_t)k + (size_t)c]))
          ++bad_g;
      }
    }
    expect_true(tag + " adjoint bitwise", bad_g == 0);
  }
  for (double bad_y : {1.5, std::numeric_limits<double>::quiet_NaN()}) {
    double y[2] = {1.0, bad_y};
    double cm[8] = {};
    double out = 0.0, scratch[2] = {};
    ir::RowPanelCatLogitDesc desc{2, 4};
    KernelCtx ctx{};
    ctx.n_in = 2;
    ctx.in[0] = Desc{y, 2};
    ctx.in[1] = Desc{cm, 8};
    ctx.out = Desc{&out, 1};
    ctx.udata = &desc;
    ctx.scratch = scratch;
    bool rejected = false;
    try {
      ir::rp_cat_logit_fwd(ctx);
    } catch (const std::logic_error&) {
      rejected = true;
    }
    expect_true("rp_cat_logit rejects malformed outcome", rejected);
  }
  // Data-only propto calls (without kCategoricalArgAutodiff) must still
  // validate outcome bounds and finite logits before returning 0.0.
  {
    const auto run_propto = [&](double outcome, double* arg, int len) {
      double out = -1.0;
      KernelCtx ctx{};
      ctx.n_in = 2;
      ctx.in[0] = Desc{&outcome, 1};
      ctx.in[1] = Desc{arg, len};
      ctx.out = Desc{&out, 1};
      ctx.variant =
          kCategoricalScalarOutcome | kCategoricalLogit | kCategoricalPropto;
      kernel->forward(ctx);
      return out;
    };
    double valid_logits[2] = {0.25, -0.5};
    double inf_logits[2] = {0.25, std::numeric_limits<double>::infinity()};
    expect_eq("categorical logit propto valid returns 0",
              run_propto(2.0, valid_logits, 2), 0.0);
    bool threw_oob = false, threw_inf = false;
    try {
      (void)run_propto(3.0, valid_logits, 2);
    } catch (const std::domain_error&) {
      threw_oob = true;
    }
    try {
      (void)run_propto(1.0, inf_logits, 2);
    } catch (const std::domain_error&) {
      threw_inf = true;
    }
    expect_true("categorical logit propto rejects out-of-support outcome",
                threw_oob);
    expect_true("categorical logit propto rejects non-finite logit", threw_inf);
  }
}

// The batched logit form must give each row the bits that a separate
// Stan Math call would give it, over widths, extreme scales, signed-zero and
// infinite seeds, prefilled adjoints and both propto settings.
static void test_categorical_logit_rows_bits() {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_CATEGORICAL);
  const double inf = std::numeric_limits<double>::infinity();
  const auto same_bits = [](double a, double b) {
    return (std::isnan(a) && std::isnan(b)) ||
           std::memcmp(&a, &b, sizeof(double)) == 0;
  };
  const int rows = 4;
  int failures = 0;
  for (int k : {1, 2, 3, 8, 32})
    for (double scale : {0.0, 1.0, 1000.0, 1e308})
      for (double weight : {0.0, -0.0, 1.0, -1.3, 1e308, 1e-308, inf})
        for (bool propto : {false, true}) {
          stan::math::nested_rev_autodiff nested;
          const int n = rows * k;
          std::vector<double> outcomes(rows), beta(n), adj(n);
          Eigen::Matrix<stan::math::var, -1, 1> ref_beta(n);
          for (int r = 0; r < rows; ++r) outcomes[r] = 1 + (3 * r + 1) % k;
          for (int i = 0; i < n; ++i) {
            beta[i] = scale * std::sin(1.7 * i + 1.0);
            ref_beta(i) = beta[i];
            adj[i] = i % 3 ? -0.0 : 0.3125;
            ref_beta(i).adj() = adj[i];
          }
          double out = 0.0;
          KernelCtx ctx{};
          ctx.n_in = 2;
          ctx.in[0] = Desc{outcomes.data(), rows};
          ctx.in[1] = Desc{beta.data(), n};
          ctx.in_adj[1] = Desc{adj.data(), n};
          ctx.out = Desc{&out, 1};
          ctx.out_adj = weight;
          ctx.variant = kCategoricalRows | kCategoricalScalarOutcome |
                        kCategoricalLogit | kCategoricalArgAutodiff |
                        (propto ? 0x80u : 0u);
          std::vector<double> scratch(
              (size_t)categorical_scratch_len(ctx.variant, rows, k),
              std::numeric_limits<double>::quiet_NaN());
          ctx.scratch = scratch.data();
          kernel->forward(ctx);
          kernel->backward(ctx);
          double want = 0.0;
          stan::math::var total = 0.0;
          for (int r = 0; r < rows; ++r) {
            const Eigen::Matrix<stan::math::var, -1, 1> row =
                ref_beta.segment(r * k, k);
            const int y = (int)outcomes[r];
            stan::math::var lp =
                propto ? stan::math::categorical_logit_lpmf<true>(y, row)
                       : stan::math::categorical_logit_lpmf<false>(y, row);
            want = r == 0 ? lp.val() : want + lp.val();
            total += lp * weight;
          }
          stan::math::grad(total.vi_);
          if (!same_bits(out, want)) ++failures;
          for (int i = 0; i < n; ++i)
            if (!same_bits(adj[i], ref_beta(i).adj())) ++failures;
        }
  expect_true("categorical logit rows value and gradient bits (" +
                  std::to_string(failures) + " mismatches)",
              failures == 0);
}

// One row through the kernel's elementwise form, with every operand active
// and an output adjoint of w. Returns d lp / d x and sets *out to the value.
static double clglm_one_row_dx(const double* alpha, const double* beta, int yv,
                               double w, double* out) {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_CATEGORICAL_LOGIT_GLM_LPMF);
  std::vector<int> idata = {yv};
  append_glm_layout(idata, 1, 1, 0);
  double x = 0.0;
  double x_adj = 0.0, alpha_adj[2] = {0.0, 0.0}, beta_adj[2] = {0.0, 0.0};
  KernelCtx ctx{};
  ctx.n_in = 3;
  ctx.in[0] = Desc{&x, 1};
  ctx.in[1] = Desc{const_cast<double*>(alpha), 2};
  ctx.in[2] = Desc{const_cast<double*>(beta), 2};
  ctx.in_adj[0] = Desc{&x_adj, 1};
  ctx.in_adj[1] = Desc{alpha_adj, 2};
  ctx.in_adj[2] = Desc{beta_adj, 2};
  ctx.out = Desc{out, 1};
  ctx.out_adj_vec = Desc{&w, 1};
  ctx.idata = idata.data();
  ctx.n_idata = (int64_t)idata.size();
  ctx.variant = DensityMode{0x7, true, false}.byte();
  KernelShape shape;
  shape.opcode = OP_CATEGORICAL_LOGIT_GLM_LPMF;
  shape.variant = ctx.variant;
  shape.n_in = 3;
  shape.in_len[0] = 1;
  shape.in_len[1] = 2;
  shape.in_len[2] = 2;
  shape.out_len = 1;
  std::vector<double> scratch((size_t)kernel->scratch_size(shape),
                              std::numeric_limits<double>::quiet_NaN());
  ctx.scratch = scratch.data();
  kernel->forward(ctx);
  kernel->backward(ctx);
  return x_adj;
}

// The summed form through the runner, for more than 32 rows (rows of them),
// all at x = 0. Row n has outcome 1 + n % 2. Returns the value, and grad gets
// rows + 4 entries.
static double clglm_summed_grad(const double* alpha, const double* beta,
                                int rows, std::vector<double>& grad) {
  using namespace stanli;
  std::vector<int> idata;
  for (int n = 0; n < rows; ++n) idata.push_back(1 + n % 2);
  append_glm_layout(idata, rows, 1, 0);
  OpList g;
  const int Xs = g.add_slot(rows, true);
  const int as = g.add_slot(2, true);
  const int bs = g.add_slot(2, true);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_CATEGORICAL_LOGIT_GLM_LPMF, {Xs, as, bs}, lp, idata);
  g.result_slot = lp;
  OpListRunner ex(std::move(g));
  std::fill_n(ex.param_ptr(Xs), rows, 0.0);
  std::copy(alpha, alpha + 2, ex.param_ptr(as));
  std::copy(beta, beta + 2, ex.param_ptr(bs));
  grad.assign((size_t)rows + 4, 0.0);
  return ex.gradient(grad.data());
}

// When every class has the same weight on a column of X, a shift of that
// column moves all the logits alike and leaves each log probability fixed:
// d lp / d x is exactly 0. With a weight of 2^60, an exp that rounds one ULP
// differently used to leave a residue of 64 there, and an infinite adjoint
// then gave +inf for what is 0 * inf = NaN. The elementwise form (one row,
// as a fused loop gives it) and the summed form over more than 32 rows (which
// takes clglm_rows_compensated) must both give the exact 0.
static void test_categorical_glm_common_shift() {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_CATEGORICAL_LOGIT_GLM_LPMF);
  expect_true("categorical glm kernel registered", kernel != nullptr);
  if (!kernel) return;
  const double alpha[2] = {0.0, -0x1.0ac03fec5f678p-2};
  const double beta[2] = {0x1p60, 0x1p60};
  const double inf = std::numeric_limits<double>::infinity();
  for (int yv : {1, 2})
    for (double w : {1.0, inf}) {
      const std::string tag =
          "categorical glm common shift y=" + std::to_string(yv) +
          " w=" + std::to_string(w);
      double out = 0.0;
      const double x_adj = clglm_one_row_dx(alpha, beta, yv, w, &out);
      expect_true(tag + " finite value", std::isfinite(out));
      if (std::isinf(w))
        expect_true(tag + " dX is 0 * inf", std::isnan(x_adj));
      else
        expect_true(tag + " dX is +0", x_adj == 0.0 && !std::signbit(x_adj));
    }

  const int rows = 40;
  std::vector<double> grad;
  const double got = clglm_summed_grad(alpha, beta, rows, grad);
  expect_true("categorical glm common shift summed value", std::isfinite(got));
  int nonzero = 0;
  for (int n = 0; n < rows; ++n)
    nonzero += !(grad[(size_t)n] == 0.0 && !std::signbit(grad[(size_t)n]));
  expect_eq("categorical glm common shift summed dX all +0", nonzero, 0);
}

// With weights 2^1023 and -2^1023 and equal logits, d lp / d x is
// beta(y) - (beta(1) + beta(2)) / 2 = beta(y), which is finite. The
// difference beta(2) - beta(1) overflows to -inf, so the design partials
// must not form it before scaling by the probability.
static void test_categorical_glm_weight_overflow() {
  const double alpha[2] = {0.0, 0.0};
  const double beta[2] = {0x1p1023, -0x1p1023};
  for (int yv : {1, 2}) {
    const std::string tag =
        "categorical glm weight overflow y=" + std::to_string(yv);
    double out = 0.0;
    const double x_adj = clglm_one_row_dx(alpha, beta, yv, 1.0, &out);
    expect_eq(tag + " value", out, std::log(0.5));
    expect_eq(tag + " dX", x_adj, beta[yv - 1]);
  }

  const int rows = 40;
  std::vector<double> grad;
  const double got = clglm_summed_grad(alpha, beta, rows, grad);
  expect_true("categorical glm weight overflow summed value",
              std::isfinite(got));
  int wrong = 0;
  for (int n = 0; n < rows; ++n) wrong += grad[(size_t)n] != beta[n % 2];
  expect_eq("categorical glm weight overflow summed dX", wrong, 0);
}

// Stan Math adds the rows' log normalizers, maxima and selected logits as
// three separate sums. With logits near 100 the second and third sums cancel
// to the result's scale, and their rounding errors survive (7 ULP here, 25
// ULP in grsm_latent_reg_irt). Every input and logit is exact in double, so
// the 60-digit value below is the exact log density at these inputs.
static void test_categorical_glm_long_sum() {
  using namespace stanli;
  using stan::math::var;
  const int rows = 400, cats = 4;
  std::vector<double> X(rows);
  std::vector<int> idata;
  for (int n = 0; n < rows; ++n) {
    X[(size_t)n] = ((n * 37) % 101 - 50) / 64.0;
    idata.push_back(1 + (n * 7) % 4);
  }
  append_glm_layout(idata, rows, 1, 0);
  const double alpha[cats] = {100, 99.75, 99.5, 99.125};
  const double beta[cats] = {0, 0.3125, 0.625, 0.9375};

  OpList g;
  const int Xs = g.add_slot(rows, true);
  const int as = g.add_slot(cats, true);
  const int bs = g.add_slot(cats, true);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_CATEGORICAL_LOGIT_GLM_LPMF, {Xs, as, bs}, lp, idata);
  g.result_slot = lp;
  OpListRunner ex(std::move(g));
  std::copy(X.begin(), X.end(), ex.param_ptr(Xs));
  std::copy(alpha, alpha + cats, ex.param_ptr(as));
  std::copy(beta, beta + cats, ex.param_ptr(bs));
  std::vector<double> grad(rows + 2 * cats);
  const double got = ex.gradient(grad.data());
  // mpmath, 60 digits: -579.532230417468898853401775812
  expect_ulp("categorical glm long sum value", got, -579.5322304174689, 1);
  expect_eq("categorical glm long sum value-only", ex.forward_value_only(),
            got);

  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<var, -1, -1> Xv(rows, 1);
  for (int n = 0; n < rows; ++n) Xv(n, 0) = X[(size_t)n];
  Eigen::Matrix<var, -1, 1> av(cats);
  Eigen::Matrix<var, -1, -1> bm(1, cats);
  for (int j = 0; j < cats; ++j) {
    av(j) = alpha[j];
    bm(0, j) = beta[j];
  }
  std::vector<int> y(idata.begin(), idata.begin() + rows);
  var ref = stan::math::categorical_logit_glm_lpmf<false>(y, Xv, av, bm);
  stan::math::grad(ref.vi_);
  // The kernel's exps come from exp_span (block_spans.hpp), within 2 ULP of
  // Stan Math's std::exp, so each partial is held within 10 ULP of Stan
  // Math's at the scale TESTING.md measures a gradient entry by: the larger
  // of the entry and the gradient's largest entry.
  double floor = 0.0;
  for (int n = 0; n < rows; ++n)
    floor = std::max(floor, std::abs(Xv(n, 0).adj()));
  for (int j = 0; j < cats; ++j)
    floor = std::max({floor, std::abs(av(j).adj()), std::abs(bm(0, j).adj())});
  double worst = 0.0;
  const auto near = [&](const char* name, double got_i, double want) {
    const double scale = std::max(std::abs(want), floor);
    worst = std::max(
        worst, std::abs(got_i - want) / (std::nextafter(scale, 1e308) - scale));
    expect_ulp_of(name, got_i, want, scale, 10);
  };
  for (int n = 0; n < rows; ++n)
    near("categorical glm long sum dX", grad[(size_t)n], Xv(n, 0).adj());
  for (int j = 0; j < cats; ++j) {
    near("categorical glm long sum da", grad[(size_t)(rows + j)], av(j).adj());
    near("categorical glm long sum db", grad[(size_t)(rows + cats + j)],
         bm(0, j).adj());
  }
  print_ulp_measure("test_glm", "categorical glm long sum partials, ULP of S",
                    worst, 10);
}

static void test_categorical_glm_alternating_shapes() {
  using namespace stanli;
  using stan::math::var;
  struct Shape {
    int rows;
    int cols;
    int cats;
  };
  const Shape shapes[] = {{12, 3, 5}, {4, 1, 3},  {20, 4, 6},
                          {4, 1, 3},  {12, 3, 5}, {7, 2, 4}};
  for (int iter = 0; iter < 6; ++iter) {
    const Shape sh = shapes[iter];
    std::vector<double> X((size_t)(sh.rows * sh.cols));
    std::vector<double> alpha((size_t)sh.cats);
    std::vector<double> beta((size_t)(sh.cols * sh.cats));
    std::vector<int> idata;
    for (int r = 0; r < sh.rows; ++r) {
      idata.push_back(1 + ((r * 3 + iter) % sh.cats));
      for (int c = 0; c < sh.cols; ++c)
        X[(size_t)(c * sh.rows + r)] =
            (((r * 17 + c * 11 + iter * 5) % 23) - 11) / 8.0;
    }
    for (int k = 0; k < sh.cats; ++k) alpha[(size_t)k] = (k - 1) * 0.25;
    for (size_t i = 0; i < beta.size(); ++i)
      beta[i] = (((int)i * 7 + iter) % 13 - 6) / 10.0;
    append_glm_layout(idata, sh.rows, sh.cols, 0);

    OpList g;
    const int Xs = g.add_slot(sh.rows * sh.cols, true);
    const int as = g.add_slot(sh.cats, true);
    const int bs = g.add_slot(sh.cols * sh.cats, true);
    const int lp = g.add_slot(1, false);
    g.add_op(OP_CATEGORICAL_LOGIT_GLM_LPMF, {Xs, as, bs}, lp, idata);
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    std::copy(X.begin(), X.end(), ex.param_ptr(Xs));
    std::copy(alpha.begin(), alpha.end(), ex.param_ptr(as));
    std::copy(beta.begin(), beta.end(), ex.param_ptr(bs));
    std::vector<double> grad(X.size() + alpha.size() + beta.size());
    const double got = ex.gradient(grad.data());

    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<var, -1, -1> Xv(sh.rows, sh.cols);
    for (int c = 0; c < sh.cols; ++c)
      for (int r = 0; r < sh.rows; ++r) Xv(r, c) = X[(size_t)(c * sh.rows + r)];
    Eigen::Matrix<var, -1, 1> av(sh.cats);
    for (int k = 0; k < sh.cats; ++k) av(k) = alpha[(size_t)k];
    Eigen::Matrix<var, -1, -1> bv(sh.cols, sh.cats);
    for (int k = 0; k < sh.cats; ++k)
      for (int c = 0; c < sh.cols; ++c)
        bv(c, k) = beta[(size_t)(k * sh.cols + c)];
    std::vector<int> y(idata.begin(), idata.begin() + sh.rows);
    var ref = stan::math::categorical_logit_glm_lpmf<false>(y, Xv, av, bv);
    stan::math::grad(ref.vi_);

    const std::string tag = "cat_glm_alt_" + std::to_string(iter);
    expect_ulp(tag + " lp", got, ref.val(), 16);
    for (int c = 0; c < sh.cols; ++c)
      for (int r = 0; r < sh.rows; ++r)
        expect_eq(tag + " dX", grad[(size_t)(c * sh.rows + r)], Xv(r, c).adj());
    for (int k = 0; k < sh.cats; ++k)
      expect_eq(tag + " da", grad[X.size() + (size_t)k], av(k).adj());
    for (int k = 0; k < sh.cats; ++k)
      for (int c = 0; c < sh.cols; ++c)
        expect_eq(tag + " db",
                  grad[X.size() + alpha.size() + (size_t)(k * sh.cols + c)],
                  bv(c, k).adj());
  }
}

void test_categorical_glm_tiled_inactive_x() {
  using namespace stanli;
  using stan::math::var;
  struct Case {
    int rows, cols, cats;
    bool scalar_y;
    const char* name;
  };
  const Case cases[] = {
      {67, 2, 4, false, "tiled_k2_c4_odd"},
      {129, 4, 4, false, "tiled_k4_c4_multi"},
      {65, 16, 4, false, "tiled_k16_c4_vec"},
      {65, 4, 10, false, "tiled_k4_c10_vec"},
      {65, 17, 17, false, "tiled_k17_c17_arena"},
      {65, 1, 10, true, "tiled_k1_c10_scalar_y"},
      {67, 5, 4, true, "tiled_k5_c4_scalar_y"},
  };
  const uint8_t variant = DensityMode{0x06u, false, true}.byte();
  for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
    const Case& tc = cases[ci];
    std::vector<double> X((size_t)(tc.rows * tc.cols));
    std::vector<double> alpha((size_t)tc.cats);
    std::vector<double> beta((size_t)(tc.cols * tc.cats));
    std::vector<int> idata;
    if (tc.scalar_y) {
      idata.push_back(1 + (static_cast<int>(ci) % tc.cats));
    } else {
      for (int r = 0; r < tc.rows; ++r)
        idata.push_back(1 + ((r * 3 + static_cast<int>(ci)) % tc.cats));
    }
    for (int c = 0; c < tc.cols; ++c)
      for (int r = 0; r < tc.rows; ++r)
        X[(size_t)(c * tc.rows + r)] =
            (((r * 13 + c * 7 + static_cast<int>(ci) * 5) % 29) - 14) / 16.0;
    for (int k = 0; k < tc.cats; ++k) alpha[(size_t)k] = (k - 2) * 0.15;
    for (size_t i = 0; i < beta.size(); ++i)
      beta[i] = (((int)i * 5 + static_cast<int>(ci)) % 17 - 8) / 14.0;
    append_glm_layout(idata, tc.rows, tc.cols,
                      tc.scalar_y ? kGlmScalarFirstOutcome : 0);

    const auto got =
        testutil::run_one_op(OP_CATEGORICAL_LOGIT_GLM_LPMF, {X, alpha, beta},
                             {false, true, true}, idata, variant);

    stan::math::nested_rev_autodiff nested;
    Eigen::MatrixXd Xd(tc.rows, tc.cols);
    for (int c = 0; c < tc.cols; ++c)
      for (int r = 0; r < tc.rows; ++r) Xd(r, c) = X[(size_t)(c * tc.rows + r)];
    Eigen::Matrix<var, -1, 1> av(tc.cats);
    for (int k = 0; k < tc.cats; ++k) av(k) = alpha[(size_t)k];
    Eigen::Matrix<var, -1, -1> bv(tc.cols, tc.cats);
    for (int k = 0; k < tc.cats; ++k)
      for (int c = 0; c < tc.cols; ++c)
        bv(c, k) = beta[(size_t)(k * tc.cols + c)];
    var ref =
        tc.scalar_y
            ? stan::math::categorical_logit_glm_lpmf<true>(idata[0], Xd, av, bv)
            : stan::math::categorical_logit_glm_lpmf<true>(
                  std::vector<int>(idata.begin(), idata.begin() + tc.rows), Xd,
                  av, bv);
    stan::math::grad(ref.vi_);

    const std::string tag(tc.name);
    expect_ulp(tag + " lp", got.value, ref.val(), 64);
    for (int k = 0; k < tc.cats; ++k)
      expect_true(tag + " da",
                  std::fabs(got.grad[(size_t)k] - av(k).adj()) <= 1e-11);
    for (int k = 0; k < tc.cats; ++k)
      for (int c = 0; c < tc.cols; ++c)
        expect_true(
            tag + " db",
            std::fabs(got.grad[(size_t)tc.cats + (size_t)(k * tc.cols + c)] -
                      bv(c, k).adj()) <= 1e-11);
  }
  // Non-finite X / alpha / beta must fall back and throw as Stan Math does.
  for (int bad = 0; bad < 3; ++bad) {
    const int rows = 40, cols = 4, cats = 4;
    std::vector<double> X((size_t)(rows * cols), 0.1);
    std::vector<double> alpha((size_t)cats, 0.0);
    std::vector<double> beta((size_t)(cols * cats), 0.1);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    if (bad == 0)
      X[17] = qnan;
    else if (bad == 1)
      alpha[2] = qnan;
    else
      beta[5] = qnan;
    std::vector<int> idata;
    for (int r = 0; r < rows; ++r) idata.push_back(1 + (r % cats));
    append_glm_layout(idata, rows, cols, 0);
    bool threw = false;
    try {
      (void)testutil::run_one_op(OP_CATEGORICAL_LOGIT_GLM_LPMF,
                                 {X, alpha, beta}, {false, true, true}, idata,
                                 variant);
    } catch (...) {
      threw = true;
    }
    expect_true("tiled_nonfinite_throws_" + std::to_string(bad), threw);
  }
  // Predictor cancellation must not erase alpha[k] before adding alpha once.
  {
    const int rows = 40, cols = 4, cats = 2;
    std::vector<double> X((size_t)(rows * cols), 1.0);
    std::vector<double> alpha = {1.0, 0.0};
    std::vector<double> beta = {1e16, -1e16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::vector<int> idata(rows, 1);
    append_glm_layout(idata, rows, cols, 0);
    const auto got =
        testutil::run_one_op(OP_CATEGORICAL_LOGIT_GLM_LPMF, {X, alpha, beta},
                             {false, true, true}, idata, variant);
    const double want =
        static_cast<double>(rows) * (1.0 - std::log1p(std::exp(1.0)));
    expect_true("tiled_predictor_cancellation_preserves_alpha",
                std::fabs(got.value - want) <= 1e-11);
  }
  // FMA product cancellation parity with Eigen/Stan Math across cols={2,4,8}:
  // 100000001 * 99999999 = 1e16 - 1, so -1e16 + 100000001 * 99999999 = -1.0
  // under FMA (whereas unfused mul+add drops -1 and yields 0.0).
  for (int cols : {2, 4, 8}) {
    const int rows = 40, cats = 2;
    std::vector<double> X((size_t)(rows * cols), 0.0);
    for (int r = 0; r < rows; ++r) {
      X[(size_t)r] = -1e16;
      X[(size_t)(rows + r)] = 100000001.0;
    }
    std::vector<double> alpha = {0.0, 0.0};
    std::vector<double> beta((size_t)(cols * cats), 0.0);
    beta[0] = 1.0;
    beta[1] = 99999999.0;
    std::vector<int> idata(rows, 1);
    append_glm_layout(idata, rows, cols, 0);
    const auto got =
        testutil::run_one_op(OP_CATEGORICAL_LOGIT_GLM_LPMF, {X, alpha, beta},
                             {false, true, true}, idata, variant);
    const auto ref = testutil::run_one_op(
        OP_CATEGORICAL_LOGIT_GLM_LPMF, {X, alpha, beta}, {true, true, true},
        idata, DensityMode{0x07u, false, true}.byte());
    const std::string tag = "tiled_fma_cancel_k" + std::to_string(cols);
    expect_true(tag + " lp", std::fabs(got.value - ref.value) <= 1e-11);
    expect_true(
        tag + " da0",
        std::fabs(got.grad[0] - ref.grad[(size_t)(rows * cols)]) <= 1e-11);
  }
}

static void reference(const double* q, double* lp_out, double* grad_out) {
  using stan::math::var;
  using stanli::testmodels::LogisticGlm;
  const int N = LogisticGlm::N, K = LogisticGlm::K;

  var alpha = q[0];
  Eigen::Matrix<var, -1, 1> beta(K);
  for (int i = 0; i < K; ++i) beta(i) = q[1 + i];
  var zero = 0.0, p25 = 2.5, five = 5.0;

  // eta in the same order as OP_MATVEC then OP_ADD.
  // kX is column-major (Stan/Eigen convention).
  Eigen::Matrix<var, -1, 1> eta(N);
  for (int r = 0; r < N; ++r) {
    var acc = 0.0;
    for (int c = 0; c < K; ++c) acc += LogisticGlm::kX[c * N + r] * beta(c);
    eta(r) = acc + alpha;
  }
  std::vector<int> y(LogisticGlm::kYint, LogisticGlm::kYint + N);
  var lp1 = stan::math::bernoulli_logit_lpmf<false>(y, eta);
  var lp2 = stan::math::normal_lpdf<false>(beta, zero, p25);
  var lp3 = stan::math::normal_lpdf<false>(alpha, zero, five);
  var lp = lp1 + lp2 + lp3;
  lp.grad();

  *lp_out = lp.val();
  grad_out[0] = alpha.adj();
  for (int i = 0; i < K; ++i) grad_out[1 + i] = beta(i).adj();
  stan::math::recover_memory();
}

// Regression coverage for olglm_fwd data-X single-pass fast path:
// 0-len, 1-len, width=1, multi-cutpoint, large N > 1024 heap path, scalar_y,
// propto/activity masks, NaN/±Inf/unordered/bad-y validation, multi-call
// Executor state reuse, values_only, and 4-thread parallel cloned Executors.
static void test_ordered_logistic_glm_data_x_edges() {
  using namespace stanli;
  using stan::math::var;
  const double inf = std::numeric_limits<double>::infinity();
  const double nan_v = std::numeric_limits<double>::quiet_NaN();

  auto run_case = [&](const std::string& tag, int rows, int cols, int n_cuts,
                      bool scalar_y, bool propto, bool beta_param,
                      bool cuts_param) {
    const int n_classes = n_cuts + 1;
    const int n_y = scalar_y ? 1 : rows;
    std::vector<int> y((size_t)n_y);
    for (int i = 0; i < n_y; ++i) y[(size_t)i] = 1 + (i % n_classes);
    std::vector<int> idata = y;
    append_glm_layout(idata, rows, cols, scalar_y ? kGlmScalarFirstOutcome : 0);

    std::vector<double> X((size_t)rows * cols);
    for (int j = 0; j < cols; ++j)
      for (int i = 0; i < rows; ++i)
        X[(size_t)j * rows + i] = std::sin(0.23 * i + 0.61 * j);
    std::vector<double> beta((size_t)cols);
    for (int j = 0; j < cols; ++j) beta[(size_t)j] = 0.25 - 0.15 * j;
    std::vector<double> cuts((size_t)n_cuts);
    for (int k = 0; k < n_cuts; ++k) cuts[(size_t)k] = -1.1 + 0.8 * k;

    OpList g;
    const int xs = g.add_slot(rows * cols, false);
    const int bs = g.add_slot(cols, beta_param);
    const int cs = g.add_slot(n_cuts, cuts_param);
    const int lp = g.add_slot(1, false);
    const int op =
        g.add_op(OP_ORDERED_LOGISTIC_GLM_LPMF, {xs, bs, cs}, lp, idata);
    const unsigned mask = (beta_param ? 2u : 0u) | (cuts_param ? 4u : 0u);
    g.ops[(size_t)op].variant =
        static_cast<uint8_t>((propto ? 0x80u : 0u) | mask);
    g.result_slot = lp;

    OpListRunner ex(std::move(g));
    if (!X.empty()) std::copy(X.begin(), X.end(), ex.value_ptr(xs));
    if (!beta.empty())
      std::copy(beta.begin(), beta.end(),
                beta_param ? ex.param_ptr(bs) : ex.value_ptr(bs));
    if (!cuts.empty())
      std::copy(cuts.begin(), cuts.end(),
                cuts_param ? ex.param_ptr(cs) : ex.value_ptr(cs));

    const int n_params = (beta_param ? cols : 0) + (cuts_param ? n_cuts : 0);
    std::vector<double> grad((size_t)n_params, 0.0);
    const double got = ex.gradient(grad.data());
    const double got_vo = ex.forward_value_only();
    expect_eq_or_both_nan(tag + " val-only", got_vo, got);

    stan::math::nested_rev_autodiff nested;
    Eigen::MatrixXd Xd(rows, cols);
    for (size_t i = 0; i < X.size(); ++i) Xd.data()[i] = X[i];
    Eigen::Matrix<var, -1, 1> bv(cols), cv(n_cuts);
    Eigen::VectorXd bd(cols), cd(n_cuts);
    for (int j = 0; j < cols; ++j) bv(j) = bd(j) = beta[(size_t)j];
    for (int k = 0; k < n_cuts; ++k) cv(k) = cd(k) = cuts[(size_t)k];
    auto call_y = [&](const auto& b_arg, const auto& c_arg) -> var {
      if (scalar_y)
        return propto ? stan::math::ordered_logistic_glm_lpmf<true>(
                            y[0], Xd, b_arg, c_arg)
                      : stan::math::ordered_logistic_glm_lpmf<false>(
                            y[0], Xd, b_arg, c_arg);
      return propto ? stan::math::ordered_logistic_glm_lpmf<true>(y, Xd, b_arg,
                                                                  c_arg)
                    : stan::math::ordered_logistic_glm_lpmf<false>(y, Xd, b_arg,
                                                                   c_arg);
    };
    var ref;
    if (beta_param && cuts_param)
      ref = call_y(bv, cv);
    else if (beta_param)
      ref = call_y(bv, cd);
    else if (cuts_param)
      ref = call_y(bd, cv);
    else
      ref = call_y(bd, cd);
    if (n_params > 0) stan::math::grad(ref.vi_);

    const double tol = 1e-12 * (1.0 + std::abs(ref.val()));
    if (!(std::abs(got - ref.val()) <= tol)) {
      ++failures;
      std::printf("FAIL %s val got %.17g want %.17g\n", tag.c_str(), got,
                  ref.val());
    }
    int at = 0;
    if (beta_param) {
      for (int j = 0; j < cols; ++j) {
        const double e = bv(j).adj();
        if (!(std::abs(grad[(size_t)at++] - e) <= 1e-12 * (1.0 + std::abs(e))))
          ++failures;
      }
    }
    if (cuts_param) {
      for (int k = 0; k < n_cuts; ++k) {
        const double e = cv(k).adj();
        if (!(std::abs(grad[(size_t)at++] - e) <= 1e-12 * (1.0 + std::abs(e))))
          ++failures;
      }
    }
  };

  for (bool propto : {false, true}) {
    run_case("olglm_dx_0", 0, 2, 3, false, propto, true, true);
    run_case("olglm_dx_1_c1", 1, 2, 1, false, propto, true, true);
    run_case("olglm_dx_1_c3", 1, 2, 3, false, propto, true, true);
    run_case("olglm_dx_scalar_y", 8, 2, 3, true, propto, true, true);
    run_case("olglm_dx_beta_only", 16, 3, 3, false, propto, true, false);
    run_case("olglm_dx_cuts_only", 16, 3, 3, false, propto, false, true);
    run_case("olglm_dx_const", 16, 3, 3, false, propto, false, false);
    run_case("olglm_dx_heap", 1200, 2, 3, false, propto, true, true);
  }

  // Validation (NaN/±Inf/unordered cuts) + recovery + multi-call reuse +
  // 4-thread parallel cloned-Executor parity.
  {
    const int rows = 12, cols = 2, n_cuts = 3;
    std::vector<int> idata;
    for (int i = 0; i < rows; ++i) idata.push_back(1 + (i % (n_cuts + 1)));
    append_glm_layout(idata, rows, cols, 0);
    OpList g;
    const int xs = g.add_slot(rows * cols, false);
    const int bs = g.add_slot(cols, true);
    const int cs = g.add_slot(n_cuts, true);
    const int lp = g.add_slot(1, false);
    const int op =
        g.add_op(OP_ORDERED_LOGISTIC_GLM_LPMF, {xs, bs, cs}, lp, idata);
    g.ops[(size_t)op].variant = 0x06u;
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    for (int i = 0; i < rows * cols; ++i)
      ex.value_ptr(xs)[i] = std::sin(0.3 * i);
    // The parameter vector holds the 2 coefficients, then the 3 cut points.
    auto load_base = [&](auto& e) {
      double* p = e.params_data();
      p[0] = 0.4;
      p[1] = -0.3;
      p[2] = -1.0;
      p[3] = 0.2;
      p[4] = 1.4;
    };
    load_base(ex);
    double g0[5] = {};
    const double v0 = ex.gradient(g0);

    auto expect_throws = [&](const char* label) {
      double tmp[5] = {};
      bool threw = false;
      try {
        (void)ex.gradient(tmp);
      } catch (const std::domain_error&) {
        threw = true;
      }
      if (!threw) {
        ++failures;
        std::printf("FAIL %s did not throw domain_error\n", label);
      }
    };
    ex.param_ptr(bs)[0] = nan_v;
    expect_throws("olglm nan beta");
    ex.param_ptr(bs)[0] = inf;
    expect_throws("olglm +inf beta");
    ex.param_ptr(bs)[0] = -inf;
    expect_throws("olglm -inf beta");
    load_base(ex);
    ex.param_ptr(cs)[0] = -inf;
    expect_throws("olglm -inf cut0");
    load_base(ex);
    ex.param_ptr(cs)[2] = inf;
    expect_throws("olglm +inf cut_last");
    load_base(ex);
    ex.param_ptr(cs)[1] = nan_v;
    expect_throws("olglm nan cut");
    load_base(ex);
    ex.param_ptr(cs)[1] = ex.param_ptr(cs)[0];
    expect_throws("olglm unordered cuts");

    load_base(ex);
    double g1[5] = {};
    expect_eq_or_both_nan("olglm recover val", ex.gradient(g1), v0);
    for (int i = 0; i < 5; ++i)
      expect_eq_or_both_nan("olglm recover grad", g1[i], g0[i]);

    std::vector<std::thread> threads;
    double tv[4] = {};
    double tg[4][5] = {};
    for (int t = 0; t < 4; ++t) {
      threads.emplace_back([&, t] {
        Executor copy(ex.executor());
        load_base(copy);
        for (int iter = 0; iter < 50; ++iter) tv[t] = copy.gradient(tg[t]);
      });
    }
    for (auto& th : threads) th.join();
    for (int t = 0; t < 4; ++t) {
      expect_eq_or_both_nan("olglm mt val", tv[t], v0);
      for (int i = 0; i < 5; ++i)
        expect_eq_or_both_nan("olglm mt grad", tg[t][i], g0[i]);
    }
  }
}

static void test_ordered_logistic_chunk_spans_edges() {
  using namespace stanli;
  using stan::math::var;

  // Test ordered_logistic_lpmf across chunk boundaries (UseComp false/true),
  // odd active counts (mixed end/interior classes), n_cuts == 1, exact zero
  // diff (e == 1), tiny diff, and extreme |li - cut| triggering both the
  // zero-clamp (< -746) and cold exp_span/log1p_span fallback ([-746, -700)).
  auto run_ol = [&](const std::string& tag, const std::vector<int>& y,
                    const std::vector<double>& lambda,
                    const std::vector<double>& cuts, bool need_grad) {
    const int n = static_cast<int>(y.size());
    const int n_cuts = static_cast<int>(cuts.size());
    std::vector<int> idata = testutil::vectorized_idata(y, n_cuts, {1}, 0);
    OpList g;
    const int ls = g.add_slot(n, need_grad);
    const int cs = g.add_slot(n_cuts, need_grad);
    const int lp = g.add_slot(1, false);
    const int op = g.add_op(OP_ORDERED_LOGISTIC_LPMF, {ls, cs}, lp, idata);
    g.ops[(size_t)op].variant = need_grad ? 0x03u : 0x00u;
    g.result_slot = lp;

    OpListRunner ex(std::move(g));
    std::copy(lambda.begin(), lambda.end(),
              need_grad ? ex.param_ptr(ls) : ex.value_ptr(ls));
    std::copy(cuts.begin(), cuts.end(),
              need_grad ? ex.param_ptr(cs) : ex.value_ptr(cs));

    std::vector<double> grad(need_grad ? (size_t)(n + n_cuts) : 0, 0.0);
    const double got =
        need_grad ? ex.gradient(grad.data()) : ex.forward_value_only();
    const double got_vo = ex.forward_value_only();
    expect_eq_or_both_nan(tag + " vo", got_vo, got);

    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<var, -1, 1> lv(n), cv(n_cuts);
    for (int i = 0; i < n; ++i) lv(i) = lambda[(size_t)i];
    for (int k = 0; k < n_cuts; ++k) cv(k) = cuts[(size_t)k];
    var ref = stan::math::ordered_logistic_lpmf<false>(y, lv, cv);
    if (need_grad) stan::math::grad(ref.vi_);

    const double tol = 1e-12 * (1.0 + std::abs(ref.val()));
    if (!(std::abs(got - ref.val()) <= tol)) {
      ++failures;
      std::printf("FAIL %s val got %.17g want %.17g\n", tag.c_str(), got,
                  ref.val());
    }
    if (need_grad) {
      for (int i = 0; i < n; ++i) {
        const double e = lv(i).adj();
        if (!(std::abs(grad[(size_t)i] - e) <= 1e-12 * (1.0 + std::abs(e)))) {
          ++failures;
          std::printf("FAIL %s d_loc[%d] got %.17g want %.17g\n", tag.c_str(),
                      i, grad[(size_t)i], e);
        }
      }
      for (int k = 0; k < n_cuts; ++k) {
        const double e = cv(k).adj();
        if (!(std::abs(grad[(size_t)(n + k)] - e) <=
              1e-12 * (1.0 + std::abs(e)))) {
          ++failures;
          std::printf("FAIL %s d_cut[%d] got %.17g want %.17g\n", tag.c_str(),
                      k, grad[(size_t)(n + k)], e);
        }
      }
    }
  };

  for (int n : {17, 63, 65, 73}) {
    const std::vector<double> cuts = {-1.2, -0.3, 0.7, 1.9};
    std::vector<int> y((size_t)n);
    std::vector<double> lam((size_t)n);
    for (int i = 0; i < n; ++i) {
      y[(size_t)i] = (i % 2 == 0) ? 1 : ((i % 3 == 0) ? 5 : 2 + (i % 3));
      lam[(size_t)i] = -2.5 + 0.09 * i;
    }
    lam[0] = cuts[0];          // exact zero diff (e == 1)
    lam[1] = cuts[1] + 1e-5;   // tiny diff
    lam[2] = cuts[0] + 710.0;  // cold fallback [-746, -700)
    lam[3] = cuts[3] - 720.0;  // cold fallback [-746, -700)
    lam[4] = cuts[0] + 800.0;  // zero clamp (< -746)
    lam[5] = cuts[3] - 800.0;  // zero clamp (< -746)
    for (bool ng : {false, true}) {
      run_ol("ol_span_n" + std::to_string(n) + (ng ? "_g" : "_v"), y, lam, cuts,
             ng);
    }
  }
  {
    const std::vector<double> cuts = {0.25};
    std::vector<int> y(17);
    std::vector<double> lam(17);
    for (int i = 0; i < 17; ++i) {
      y[(size_t)i] = (i % 2 == 0) ? 1 : 2;
      lam[(size_t)i] = -1.5 + 0.2 * i;
    }
    lam[0] = cuts[0] - 705.0;
    run_ol("ol_span_c1_g", y, lam, cuts, true);
    run_ol("ol_span_c1_v", y, lam, cuts, false);
  }
  // ScalarY paths inside ordered_chunk_spans via ordered_logistic_glm for
  // c == 1, c == n_classes, and interior c == 2 across odd/chunked lengths.
  for (int rows : {17, 65}) {
    const int cols = 2, n_cuts = 3;
    const std::vector<double> beta = {0.3, -0.4};
    const std::vector<double> cuts = {-1.0, 0.1, 1.2};
    std::vector<double> X((size_t)rows * cols);
    for (int j = 0; j < cols; ++j)
      for (int i = 0; i < rows; ++i)
        X[(size_t)j * rows + i] = std::cos(0.31 * i + 0.77 * j);
    for (int c : {1, 2, 4}) {
      std::vector<int> idata = {c};
      append_glm_layout(idata, rows, cols, kGlmScalarFirstOutcome);
      OpList g;
      const int xs = g.add_slot(rows * cols, false);
      const int bs = g.add_slot(cols, true);
      const int cs = g.add_slot(n_cuts, true);
      const int lp = g.add_slot(1, false);
      const int op =
          g.add_op(OP_ORDERED_LOGISTIC_GLM_LPMF, {xs, bs, cs}, lp, idata);
      g.ops[(size_t)op].variant = 0x06u;
      g.result_slot = lp;
      OpListRunner ex(std::move(g));
      std::copy(X.begin(), X.end(), ex.value_ptr(xs));
      std::copy(beta.begin(), beta.end(), ex.param_ptr(bs));
      std::copy(cuts.begin(), cuts.end(), ex.param_ptr(cs));
      double grad[5] = {};
      const double got = ex.gradient(grad);
      const double got_vo = ex.forward_value_only();
      const std::string tag =
          "olglm_scalary_r" + std::to_string(rows) + "_c" + std::to_string(c);
      expect_eq_or_both_nan(tag + " vo", got_vo, got);

      stan::math::nested_rev_autodiff nested;
      Eigen::MatrixXd Xd(rows, cols);
      for (size_t i = 0; i < X.size(); ++i) Xd.data()[i] = X[i];
      Eigen::Matrix<var, -1, 1> bv(cols), cv(n_cuts);
      for (int j = 0; j < cols; ++j) bv(j) = beta[(size_t)j];
      for (int k = 0; k < n_cuts; ++k) cv(k) = cuts[(size_t)k];
      var ref = stan::math::ordered_logistic_glm_lpmf<false>(c, Xd, bv, cv);
      stan::math::grad(ref.vi_);
      const double tol = 1e-12 * (1.0 + std::abs(ref.val()));
      if (!(std::abs(got - ref.val()) <= tol)) {
        ++failures;
        std::printf("FAIL %s val got %.17g want %.17g\n", tag.c_str(), got,
                    ref.val());
      }
      for (int j = 0; j < cols; ++j) {
        const double e = bv(j).adj();
        if (!(std::abs(grad[j] - e) <= 1e-12 * (1.0 + std::abs(e)))) ++failures;
      }
      for (int k = 0; k < n_cuts; ++k) {
        const double e = cv(k).adj();
        if (!(std::abs(grad[cols + k] - e) <= 1e-12 * (1.0 + std::abs(e))))
          ++failures;
      }
    }
  }
}

static void test_ordered_logistic_glm_many_cutpoints() {
  using namespace stanli;
  using stan::math::var;

  // C = 70 (> 64) exercises the heap-allocated cutpoint table path in
  // ordered_logistic_core, and N = 20 (> kPairwiseBlock = 8) exercises
  // compensated summation with mixed boundary, interior, and close cutpoints.
  const int rows = 20, cols = 3, n_cuts = 70;
  std::vector<int> y((size_t)rows);
  for (int i = 0; i < rows; ++i) {
    if (i == 0)
      y[(size_t)i] = 1;
    else if (i == rows - 1)
      y[(size_t)i] = n_cuts + 1;
    else
      y[(size_t)i] = 2 + (i * 7) % (n_cuts - 1);
  }
  std::vector<int> idata = y;
  append_glm_layout(idata, rows, cols, 0);

  std::vector<double> X((size_t)(rows * cols));
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i)
      X[(size_t)(j * rows + i)] = -0.8 + 0.17 * ((i + 3 * j) % 11);
  const std::vector<double> beta = {0.35, -0.45, 0.2};
  std::vector<double> cuts((size_t)n_cuts);
  for (int k = 0; k < n_cuts; ++k) cuts[(size_t)k] = -3.5 + 0.1 * k;

  OpList g;
  const int xs = g.add_slot(rows * cols, true);
  const int bs = g.add_slot(cols, true);
  const int cs = g.add_slot(n_cuts, true);
  const int lp = g.add_slot(1, false);
  const int op =
      g.add_op(OP_ORDERED_LOGISTIC_GLM_LPMF, {xs, bs, cs}, lp, idata);
  g.ops[(size_t)op].variant = static_cast<uint8_t>(0x80u | 0x7u);
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  std::copy(X.begin(), X.end(), ex.param_ptr(xs));
  std::copy(beta.begin(), beta.end(), ex.param_ptr(bs));
  std::copy(cuts.begin(), cuts.end(), ex.param_ptr(cs));

  const int n_params = rows * cols + cols + n_cuts;
  std::vector<double> grad((size_t)n_params, 0.0);
  const double got = ex.gradient(grad.data());
  const double got_vo = ex.forward_value_only();
  expect_eq_or_both_nan("olglm many-cuts val-only", got_vo, got);

  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<var, -1, -1> Xv(rows, cols);
  for (size_t i = 0; i < X.size(); ++i) Xv.data()[i] = X[i];
  Eigen::Matrix<var, -1, 1> bv(cols), cv(n_cuts);
  for (int j = 0; j < cols; ++j) bv(j) = beta[(size_t)j];
  for (int k = 0; k < n_cuts; ++k) cv(k) = cuts[(size_t)k];
  Eigen::Matrix<var, -1, 1> eta = Xv * bv;
  var ref = stan::math::ordered_logistic_lpmf<true>(y, eta, cv);
  stan::math::grad(ref.vi_);

  const double val_tol = 1e-12 * (1.0 + std::abs(ref.val()));
  if (!(std::abs(got - ref.val()) <= val_tol)) {
    ++failures;
    std::printf("FAIL olglm many-cuts val got %.17g want %.17g\n", got,
                ref.val());
  }
  int at = 0;
  for (size_t i = 0; i < X.size(); ++i, ++at) {
    const double want = Xv.data()[i].adj();
    const double tol = 1e-11 * (1.0 + std::abs(want));
    if (!(std::abs(grad[(size_t)at] - want) <= tol)) {
      ++failures;
      std::printf("FAIL olglm many-cuts dX[%zu] got %.17g want %.17g\n", i,
                  grad[(size_t)at], want);
    }
  }
  for (int j = 0; j < cols; ++j, ++at) {
    const double want = bv(j).adj();
    const double tol = 1e-11 * (1.0 + std::abs(want));
    if (!(std::abs(grad[(size_t)at] - want) <= tol)) {
      ++failures;
      std::printf("FAIL olglm many-cuts dbeta[%d] got %.17g want %.17g\n", j,
                  grad[(size_t)at], want);
    }
  }
  for (int k = 0; k < n_cuts; ++k, ++at) {
    const double want = cv(k).adj();
    const double tol = 1e-11 * (1.0 + std::abs(want));
    if (!(std::abs(grad[(size_t)at] - want) <= tol)) {
      ++failures;
      std::printf("FAIL olglm many-cuts dcuts[%d] got %.17g want %.17g\n", k,
                  grad[(size_t)at], want);
    }
  }
}

static void test_ordered_logistic_glm_close_cutpoints() {
  using namespace stanli;
  using stan::math::var;

  // Strictly ordered cutpoints within < 1e-16 so std::exp(c[0] - c[1]) == 1.0.
  // Before unifying with the expm1-guarded core, olglm_fwd divided by
  // (ediff - 1.0) and emitted +-Inf / NaN derivatives for interior outcomes.
  const int rows = 4, cols = 2, n_cuts = 3;
  const std::vector<int> y = {1, 2, 3, 4};
  std::vector<int> idata = y;
  append_glm_layout(idata, rows, cols, 0);

  const std::vector<double> X = {0.3, 1.0, 1.2, -0.4, 0.5, -0.4, -0.6, 0.8};
  const std::vector<double> beta = {0.4, -0.25};
  const double c0 = 0.5;
  const double c1 = std::nextafter(c0, 1.0);
  const std::vector<double> cuts = {c0, c1, 1.5};

  OpList g;
  const int xs = g.add_slot(rows * cols, true);
  const int bs = g.add_slot(cols, true);
  const int cs = g.add_slot(n_cuts, true);
  const int lp = g.add_slot(1, false);
  const int op =
      g.add_op(OP_ORDERED_LOGISTIC_GLM_LPMF, {xs, bs, cs}, lp, idata);
  g.ops[(size_t)op].variant = static_cast<uint8_t>(0x80u | 0x7u);
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  std::copy(X.begin(), X.end(), ex.param_ptr(xs));
  std::copy(beta.begin(), beta.end(), ex.param_ptr(bs));
  std::copy(cuts.begin(), cuts.end(), ex.param_ptr(cs));

  const int n_params = rows * cols + cols + n_cuts;
  std::vector<double> grad((size_t)n_params, 0.0);
  const double got = ex.gradient(grad.data());
  const double got_vo = ex.forward_value_only();
  expect_eq_or_both_nan("olglm close-cuts val-only", got_vo, got);
  if (!std::isfinite(got)) {
    ++failures;
    std::printf("FAIL olglm close-cuts val not finite: %.17g\n", got);
  }
  for (int i = 0; i < n_params; ++i) {
    if (!std::isfinite(grad[(size_t)i])) {
      ++failures;
      std::printf("FAIL olglm close-cuts grad[%d] not finite: %.17g\n", i,
                  grad[(size_t)i]);
    }
  }

  // Reference via Stan Math ordered_logistic_lpmf(y, X * beta, cuts), which
  // uses log_diff_exp / expm1 and produces finite derivatives for close cuts.
  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<var, -1, -1> Xv(rows, cols);
  for (size_t i = 0; i < X.size(); ++i) Xv.data()[i] = X[i];
  Eigen::Matrix<var, -1, 1> bv(cols), cv(n_cuts);
  for (int j = 0; j < cols; ++j) bv(j) = beta[(size_t)j];
  for (int k = 0; k < n_cuts; ++k) cv(k) = cuts[(size_t)k];
  Eigen::Matrix<var, -1, 1> eta = Xv * bv;
  var ref = stan::math::ordered_logistic_lpmf<true>(y, eta, cv);
  stan::math::grad(ref.vi_);

  const double val_tol = 1e-12 * (1.0 + std::abs(ref.val()));
  if (!(std::abs(got - ref.val()) <= val_tol)) {
    ++failures;
    std::printf("FAIL olglm close-cuts val got %.17g want %.17g\n", got,
                ref.val());
  }
  int at = 0;
  for (size_t i = 0; i < X.size(); ++i, ++at) {
    const double want = Xv.data()[i].adj();
    const double tol = 1e-11 * (1.0 + std::abs(want));
    if (!(std::abs(grad[(size_t)at] - want) <= tol)) {
      ++failures;
      std::printf("FAIL olglm close-cuts dX[%zu] got %.17g want %.17g\n", i,
                  grad[(size_t)at], want);
    }
  }
  for (int j = 0; j < cols; ++j, ++at) {
    const double want = bv(j).adj();
    const double tol = 1e-11 * (1.0 + std::abs(want));
    if (!(std::abs(grad[(size_t)at] - want) <= tol)) {
      ++failures;
      std::printf("FAIL olglm close-cuts dbeta[%d] got %.17g want %.17g\n", j,
                  grad[(size_t)at], want);
    }
  }
  for (int k = 0; k < n_cuts; ++k, ++at) {
    const double want = cv(k).adj();
    const double tol = 1e-11 * (1.0 + std::abs(want));
    if (!(std::abs(grad[(size_t)at] - want) <= tol)) {
      ++failures;
      std::printf("FAIL olglm close-cuts dcuts[%d] got %.17g want %.17g\n", k,
                  grad[(size_t)at], want);
    }
  }
}

int main() {
  using namespace stanli;
  auto m = testmodels::logistic_glm();
  OpListRunner ex(std::move(m.graph));
  testmodels::fill_logistic_glm_data(m, ex);
  const int NP = 4;

  const double qs[3][NP] = {
      {0.2, 0.5, -0.8, 1.1}, {-1.0, 0.0, 0.3, -0.2}, {2.2, -1.5, 0.9, 0.4}};

  for (int c = 0; c < 3; ++c) {
    ex.param_ptr(m.alpha)[0] = qs[c][0];
    for (int i = 0; i < 3; ++i) ex.param_ptr(m.beta)[i] = qs[c][1 + i];

    double grad[NP], lp_ref, grad_ref[NP];
    const double lp = ex.gradient(grad);
    reference(qs[c], &lp_ref, grad_ref);

    const std::string tag = "case" + std::to_string(c);
    expect_ulp(tag + " lp", lp, lp_ref, 10);
    for (int i = 0; i < NP; ++i)
      expect_ulp(tag + " g" + std::to_string(i), grad[i], grad_ref[i], 10);
  }

  check_tail_glms();
  check_glms();

  check_empty_glm(OP_BERNOULLI_LOGIT_GLM_LPMF, "bernoulli_logit_glm");
  check_empty_glm(OP_POISSON_LOG_GLM_LPMF, "poisson_log_glm");
  check_empty_glm(OP_NEG_BINOMIAL_2_LOG_GLM_LPMF, "neg_binomial_2_log_glm");

  test_categorical_existing_adjoint();
  test_categorical_native_scalar();
  test_categorical_native_kernel_edges();
  test_categorical_logit_scalar_bits();
  test_categorical_rows();
  test_rp_cat_logit_parity();
  test_categorical_logit_rows_bits();
  test_categorical_glm_long_sum();
  test_categorical_glm_common_shift();
  test_categorical_glm_weight_overflow();
  test_categorical_glm_alternating_shapes();
  test_categorical_glm_tiled_inactive_x();
  test_ordered_logistic_chunk_spans_edges();
  test_ordered_logistic_glm_data_x_edges();
  test_ordered_logistic_glm_close_cutpoints();
  test_ordered_logistic_glm_many_cutpoints();
  {
    // Active-mask combinations, cuts-only, propto=true/false, scalar tail,
    // and FMA cancellation parity for ordered_logistic_glm_lpmf (tiled
    // inactive-X path vs Eigen/Stan Math).
    const auto run_ol =
        [](int rows, int cols, int n_cuts, bool scalar_y,
           const std::vector<double>& X, const std::vector<double>& beta,
           const std::vector<double>& cuts, const std::vector<int>& y,
           uint8_t mask, bool propto) {
          std::vector<int> idata = y;
          append_glm_layout(idata, rows, cols,
                            scalar_y ? kGlmScalarFirstOutcome : 0);
          return testutil::run_one_op(
              OP_ORDERED_LOGISTIC_GLM_LPMF, {X, beta, cuts},
              {(mask & 1u) != 0, (mask & 2u) != 0, (mask & 4u) != 0}, idata,
              DensityMode{mask, false, propto}.byte());
        };
    for (int cols : {1, 2, 4, 8, 16}) {
      for (int rows : {1, 7, 65}) {
        const int n_cuts = 4;
        std::vector<double> X((size_t)(rows * cols));
        std::vector<double> beta((size_t)cols);
        std::vector<double> cuts = {-1.2, -0.2, 0.7, 1.8};
        std::vector<int> y;
        for (int r = 0; r < rows; ++r) y.push_back(1 + (r % (n_cuts + 1)));
        for (int c = 0; c < cols; ++c) {
          beta[(size_t)c] = ((c % 5) - 2) * 0.25 + 0.1;
          for (int r = 0; r < rows; ++r)
            X[(size_t)(c * rows + r)] = (((r * 11 + c * 7) % 19) - 9) * 0.1;
        }
        const auto ref =
            run_ol(rows, cols, n_cuts, false, X, beta, cuts, y, 0x7u, true);
        const std::string tag =
            "olglm_mask_r" + std::to_string(rows) + "_k" + std::to_string(cols);
        for (uint8_t m : {uint8_t{6}, uint8_t{4}, uint8_t{2}}) {
          const auto got =
              run_ol(rows, cols, n_cuts, false, X, beta, cuts, y, m, true);
          expect_true(tag + "_m" + std::to_string(m) + " lp",
                      std::fabs(got.value - ref.value) <= 1e-11);
          size_t off = 0;
          if (m & 2u) {
            for (int c = 0; c < cols; ++c)
              expect_true(
                  tag + "_m" + std::to_string(m) + " db",
                  std::fabs(got.grad[off + (size_t)c] -
                            ref.grad[(size_t)(rows * cols) + (size_t)c]) <=
                      1e-11);
            off += (size_t)cols;
          }
          if (m & 4u) {
            for (int k = 0; k < n_cuts; ++k)
              expect_true(
                  tag + "_m" + std::to_string(m) + " dc",
                  std::fabs(
                      got.grad[off + (size_t)k] -
                      ref.grad[(size_t)(rows * cols + cols) + (size_t)k]) <=
                      1e-11);
          }
        }
        const auto z_propto =
            run_ol(rows, cols, n_cuts, false, X, beta, cuts, y, 0x0u, true);
        expect_eq(tag + " propto_all_data", z_propto.value, 0.0);
        const auto z_full =
            run_ol(rows, cols, n_cuts, false, X, beta, cuts, y, 0x0u, false);
        expect_true(tag + " full_all_data",
                    std::fabs(z_full.value - ref.value) <= 1e-11);
        const std::vector<int> y_scalar = {1 + (rows % (n_cuts + 1))};
        const auto s_ref = run_ol(rows, cols, n_cuts, true, X, beta, cuts,
                                  y_scalar, 0x7u, true);
        const auto s_got = run_ol(rows, cols, n_cuts, true, X, beta, cuts,
                                  y_scalar, 0x6u, true);
        expect_true(tag + " scalar_y lp",
                    std::fabs(s_got.value - s_ref.value) <= 1e-11);
        for (int c = 0; c < cols; ++c)
          expect_true(
              tag + " scalar_y db",
              std::fabs(s_got.grad[(size_t)c] -
                        s_ref.grad[(size_t)(rows * cols) + (size_t)c]) <=
                  1e-11);
      }
    }
    // FMA cancellation parity: 100000001 * 99999999 = 1e16 - 1, including odd
    // row count (41) to exercise the scalar std::fma tail matching vfmaq_f64.
    for (int cols : {2, 4, 8}) {
      for (int rows : {40, 41}) {
        std::vector<double> X((size_t)(rows * cols), 0.0);
        for (int r = 0; r < rows; ++r) {
          X[(size_t)r] = -1e16;
          X[(size_t)(rows + r)] = 100000001.0;
        }
        std::vector<double> beta((size_t)cols, 0.0);
        beta[0] = 1.0;
        beta[1] = 99999999.0;
        std::vector<double> cuts = {-1.5, 0.5};
        std::vector<int> y((size_t)rows, 1);
        const auto got =
            run_ol(rows, cols, 2, false, X, beta, cuts, y, 0x6u, true);
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__FMA__)
        const double expected_loc = -1.0;
#else
        const double expected_loc = 0.0;
#endif
        Eigen::VectorXd exact_loc =
            Eigen::VectorXd::Constant(rows, expected_loc);
        Eigen::VectorXd cuts_v =
            Eigen::Map<const Eigen::VectorXd>(cuts.data(), 2);
        const double exact_lp =
            stan::math::ordered_logistic_lpmf<false>(y, exact_loc, cuts_v);
        const std::string tag = "olglm_fma_cancel_r" + std::to_string(rows) +
                                "_k" + std::to_string(cols);
        expect_true(tag + " exact_lp",
                    std::fabs(got.value - exact_lp) <= 1e-11);
        if (rows == 40) {
          const auto ref =
              run_ol(rows, cols, 2, false, X, beta, cuts, y, 0x7u, true);
          expect_true(tag + " lp", std::fabs(got.value - ref.value) <= 1e-11);
          expect_true(
              tag + " dc0",
              std::fabs(got.grad[(size_t)cols] -
                        ref.grad[(size_t)(rows * cols + cols)]) <= 1e-11);
        }
      }
    }
    // ordered_probit_lpmf dynamic activity mask: Stan Math has no propto
    // all-data shortcut, so propto=true with active_mask=0 still returns the
    // full density while skipping gradient work.
    {
      const std::vector<double> loc = {-0.3, 0.2, 0.8, 1.1};
      const std::vector<double> cuts = {-0.5, 0.6};
      std::vector<int> idata = {1, 2, 3, 2};
      idata.push_back(2);  // width (n_cuts)
      idata.push_back(1);  // count[0] (non-array cutpoint vector)
      idata.push_back(0);  // array_mask
      const auto run_op = [&](uint8_t mask, bool propto,
                              const std::vector<double>& c) {
        return testutil::run_one_op(OP_ORDERED_PROBIT_LPMF, {loc, c},
                                    {(mask & 1u) != 0, (mask & 2u) != 0}, idata,
                                    DensityMode{mask, false, propto}.byte());
      };
      const Eigen::VectorXd loc_v = Eigen::Map<const Eigen::VectorXd>(
          loc.data(), static_cast<Eigen::Index>(loc.size()));
      const Eigen::VectorXd cuts_v = Eigen::Map<const Eigen::VectorXd>(
          cuts.data(), static_cast<Eigen::Index>(cuts.size()));
      const std::vector<int> y_v = {1, 2, 3, 2};
      const double oracle_propto =
          stan::math::ordered_probit_lpmf<true>(y_v, loc_v, cuts_v);
      const auto p0 = run_op(0x0u, true, cuts);
      expect_true("oprobit propto_all_data matches Stan Math",
                  std::fabs(p0.value - oracle_propto) <= 1e-11);
      bool threw_bad_cuts = false;
      try {
        (void)run_op(0x0u, true, {0.6, -0.5});
      } catch (const std::domain_error&) {
        threw_bad_cuts = true;
      }
      expect_true("oprobit propto_all_data validates cutpoints",
                  threw_bad_cuts);
      const auto ref = run_op(0x3u, false, cuts);
      const auto f0 = run_op(0x0u, false, cuts);
      expect_true("oprobit full_all_data",
                  std::fabs(f0.value - ref.value) <= 1e-11);
      const auto l1 = run_op(0x1u, true, cuts);
      expect_true("oprobit loc_only lp",
                  std::fabs(l1.value - ref.value) <= 1e-11);
      for (size_t i = 0; i < loc.size(); ++i)
        expect_true("oprobit loc_only dloc",
                    std::fabs(l1.grad[i] - ref.grad[i]) <= 1e-11);
      const auto c1 = run_op(0x2u, true, cuts);
      expect_true("oprobit cut_only lp",
                  std::fabs(c1.value - ref.value) <= 1e-11);
      for (size_t i = 0; i < cuts.size(); ++i)
        expect_true("oprobit cut_only dcut",
                    std::fabs(c1.grad[i] - ref.grad[loc.size() + i]) <= 1e-11);
    }
  }
  {
    // Empty outcomes, 0x1 x, empty alpha, 1x0 beta: classes == 0 must not
    // divide by zero when deriving beta row count.
    std::vector<int> idata;
    append_glm_layout(idata, 0, 1, 0);
    auto r = testutil::run_one_op(OP_CATEGORICAL_LOGIT_GLM_LPMF, {{}, {}, {}},
                                  {true, true, true}, idata, 0x07u);
    expect_eq("cat_glm zero classes lp", r.value, 0.0);
  }
  {
    // Verify fused check_finite + max path preserves exact error type,
    // first offending 1-based index, empty/out-of-range outcome rejection,
    // and signed-zero / width=1 / propto behavior.
    const Kernel* kernel = find_kernel(OP_CATEGORICAL);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const uint8_t var_logit =
        kCategoricalScalarOutcome | kCategoricalLogit | kCategoricalArgAutodiff;
    const auto expect_throws_substr = [&](const std::string& label,
                                          double outcome,
                                          const std::vector<double>& logits,
                                          bool propto, const char* substr) {
      double out = 0.0;
      double y = outcome;
      KernelCtx ctx{};
      ctx.n_in = 2;
      ctx.in[0] = Desc{&y, 1};
      ctx.in[1] = Desc{const_cast<double*>(logits.data()),
                       static_cast<int64_t>(logits.size())};
      ctx.out = Desc{&out, 1};
      ctx.variant = var_logit | (propto ? 0x80u : 0u);
      std::vector<double> scratch(1, 0.0);
      ctx.scratch = scratch.data();
      bool caught = false;
      std::string msg;
      try {
        kernel->forward(ctx);
      } catch (const std::domain_error& e) {
        caught = true;
        msg = e.what();
      }
      expect_true(label + " threw", caught);
      expect_true(label + " msg (" + msg + ")",
                  msg.find(substr) != std::string::npos);
    };
    expect_throws_substr("cat_logit empty logits", 1.0, {}, false,
                         "categorical outcome out of support");
    expect_throws_substr("cat_logit outcome zero", 0.0, {0.1, 0.2}, false,
                         "categorical outcome out of support");
    expect_throws_substr("cat_logit outcome high", 3.0, {0.1, 0.2}, false,
                         "categorical outcome out of support");
    expect_throws_substr("cat_logit first nan idx2", 1.0, {0.1, qnan, inf},
                         false, "log odds parameter[2]");
    expect_throws_substr("cat_logit first +inf idx1", 1.0, {inf, qnan, -inf},
                         false, "log odds parameter[1]");
    expect_throws_substr("cat_logit first -inf idx3", 1.0, {0.0, 1.0, -inf},
                         true, "log odds parameter[3]");
    // Signed zeros and width=1 with non-zero finite value.
    for (double val : {-0.0, +0.0, -42.5, 1e300}) {
      double y = 1.0, out = 123.0, norm = 123.0;
      KernelCtx ctx{};
      ctx.n_in = 2;
      ctx.in[0] = Desc{&y, 1};
      ctx.in[1] = Desc{&val, 1};
      ctx.out = Desc{&out, 1};
      ctx.variant = var_logit;
      ctx.scratch = &norm;
      kernel->forward(ctx);
      expect_eq("cat_logit width=1 val", out, 0.0);
      expect_eq("cat_logit width=1 norm", norm, val);
    }
    double y = 2.0, out = 0.0, norm = 0.0;
    std::vector<double> sz = {-0.0, +0.0, -0.0};
    KernelCtx ctx{};
    ctx.n_in = 2;
    ctx.in[0] = Desc{&y, 1};
    ctx.in[1] = Desc{sz.data(), 3};
    ctx.out = Desc{&out, 1};
    ctx.variant = var_logit;
    ctx.scratch = &norm;
    kernel->forward(ctx);
    expect_eq("cat_logit signed zeros lp", out, -std::log(3.0));
  }

  // Regression: olglm inactive-X tiled path with cols > 16
  // (ScratchMark db_buf spill) and oprobit interior cutpoint batching
  // across close, moderate (em > -0.5), and wide (em <= -0.5) separations.
  {
    using namespace stanli;
    using stan::math::var;
    // 1) ordered_logistic_glm: cols=20, rows=70 (two 64-row tiles).
    const int rows = 70, cols = 20, n_cuts = 4;
    std::vector<double> X((size_t)rows * cols), beta((size_t)cols),
        cuts((size_t)n_cuts);
    for (int j = 0; j < cols; ++j) {
      beta[(size_t)j] = 0.07 * std::cos(0.41 * j);
      for (int i = 0; i < rows; ++i)
        X[(size_t)j * rows + i] = std::sin(0.17 * i + 0.53 * j);
    }
    cuts = {-1.5, -0.2, 0.7, 2.1};
    std::vector<int> y((size_t)rows);
    for (int i = 0; i < rows; ++i) y[(size_t)i] = 1 + (i % (n_cuts + 1));
    std::vector<int> idata = y;
    append_glm_layout(idata, rows, cols, 0);
    OpList g;
    const int xs = g.add_slot(rows * cols, false);
    const int bs = g.add_slot(cols, true);
    const int cs = g.add_slot(n_cuts, true);
    const int lp = g.add_slot(1, false);
    g.add_op(OP_ORDERED_LOGISTIC_GLM_LPMF, {xs, bs, cs}, lp, idata);
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    std::copy(X.begin(), X.end(), ex.value_ptr(xs));
    std::copy(beta.begin(), beta.end(), ex.params_data());
    std::copy(cuts.begin(), cuts.end(), ex.params_data() + cols);
    std::vector<double> grad((size_t)cols + n_cuts, 0.0);
    const double val = ex.gradient(grad.data());
    Eigen::Map<const Eigen::MatrixXd> Xm(X.data(), rows, cols);
    Eigen::Matrix<var, -1, 1> bv(cols), cv(n_cuts);
    for (int j = 0; j < cols; ++j) bv(j) = beta[(size_t)j];
    for (int k = 0; k < n_cuts; ++k) cv(k) = cuts[(size_t)k];
    var ref = stan::math::ordered_logistic_glm_lpmf<false>(y, Xm, bv, cv);
    ref.grad();
    auto expect_rel = [](const std::string& what, double got, double want,
                         double tol) {
      const double scale = std::max(1.0, std::abs(want));
      if (!std::isfinite(got) || !std::isfinite(want) ||
          std::abs(got - want) > tol * scale)
        report_mismatch(what, got, want, "over rel tol");
    };
    expect_rel("olglm cols20 lp", val, ref.val(), 1e-10);
    for (int j = 0; j < cols; ++j)
      expect_rel("olglm cols20 dbeta" + std::to_string(j), grad[(size_t)j],
                 bv(j).adj(), 1e-10);
    for (int k = 0; k < n_cuts; ++k)
      expect_rel("olglm cols20 dcut" + std::to_string(k),
                 grad[(size_t)cols + k], cv(k).adj(), 1e-10);
    stan::math::recover_memory();

    // 2) ordered_probit: edge (1, K), close (<1e-8), moderate, and wide gaps.
    const std::vector<double> cuts_p = {-8.0, -0.5, -0.499999995, 0.3, 4.5};
    const std::vector<int> yp = {1, 2, 3, 4, 5, 6, 2, 3, 4, 5};
    const std::vector<double> locs_p = {-1.2, -0.2, -0.5, 0.0, 0.5,
                                        1.1,  3.5,  -0.4, 0.1, -2.5};
    OpList gp;
    const int ls = gp.add_slot((int)locs_p.size(), true);
    const int cps = gp.add_slot((int)cuts_p.size(), true);
    const int lpp = gp.add_slot(1, false);
    std::vector<int> idata_p = yp;
    idata_p.push_back(static_cast<int>(cuts_p.size()));  // width (n_cuts)
    idata_p.push_back(1);  // count[0] (non-array cutpoint vector)
    idata_p.push_back(0);  // array_mask
    gp.add_op(OP_ORDERED_PROBIT_LPMF, {ls, cps}, lpp, idata_p);
    gp.result_slot = lpp;
    OpListRunner exp_r(std::move(gp));
    std::copy(locs_p.begin(), locs_p.end(), exp_r.params_data());
    std::copy(cuts_p.begin(), cuts_p.end(),
              exp_r.params_data() + locs_p.size());
    std::vector<double> grad_p(locs_p.size() + cuts_p.size(), 0.0);
    const double val_p = exp_r.gradient(grad_p.data());
    Eigen::Matrix<var, -1, 1> lv((int)locs_p.size()), cpv((int)cuts_p.size());
    for (size_t i = 0; i < locs_p.size(); ++i) lv((int)i) = locs_p[i];
    for (size_t k = 0; k < cuts_p.size(); ++k) cpv((int)k) = cuts_p[k];
    var ref_p = stan::math::ordered_probit_lpmf<false>(yp, lv, cpv);
    ref_p.grad();
    expect_rel("oprobit mixed gaps lp", val_p, ref_p.val(), 1e-9);
    for (size_t i = 0; i < locs_p.size(); ++i)
      expect_rel("oprobit dloc" + std::to_string(i), grad_p[i],
                 lv((int)i).adj(), yp[i] == 3 ? 1e-7 : 1e-9);
    for (size_t k = 0; k < cuts_p.size(); ++k)
      expect_rel("oprobit dcut" + std::to_string(k), grad_p[locs_p.size() + k],
                 cpv((int)k).adj(), (k == 1 || k == 2) ? 1e-7 : 1e-9);
    stan::math::recover_memory();

    // 3) ordered_probit: near-unit-probability wide interval (outcome=2,
    // loc=0, cuts=[-7, 10]) must match Stan Math relative precision (no
    // cancellation from log(-expm1(d))).
    {
      const std::vector<double> cuts_w = {-7.0, 10.0};
      const std::vector<int> yw = {2};
      const std::vector<double> locs_w = {0.0};
      OpList gw;
      const int lsw = gw.add_slot(1, true);
      const int cpsw = gw.add_slot(2, true);
      const int lppw = gw.add_slot(1, false);
      std::vector<int> idata_w = yw;
      idata_w.push_back(2);
      idata_w.push_back(1);
      idata_w.push_back(0);
      gw.add_op(OP_ORDERED_PROBIT_LPMF, {lsw, cpsw}, lppw, idata_w);
      gw.result_slot = lppw;
      OpListRunner wr(std::move(gw));
      wr.params_data()[0] = 0.0;
      wr.params_data()[1] = -7.0;
      wr.params_data()[2] = 10.0;
      std::vector<double> grad_w(3, 0.0);
      const double val_w = wr.gradient(grad_w.data());
      Eigen::Matrix<var, -1, 1> lvw(1), cpvw(2);
      lvw(0) = 0.0;
      cpvw(0) = -7.0;
      cpvw(1) = 10.0;
      var ref_w = stan::math::ordered_probit_lpmf<false>(yw, lvw, cpvw);
      ref_w.grad();
      const double rel_lp =
          std::abs(val_w - ref_w.val()) / std::abs(ref_w.val());
      if (!std::isfinite(val_w) || !(rel_lp <= 1e-9))
        report_mismatch("oprobit wide interval lp", val_w, ref_w.val(),
                        "over relative tol");
      expect_rel("oprobit wide dloc", grad_w[0], lvw(0).adj(), 1e-9);
      expect_rel("oprobit wide dcut0", grad_w[1], cpvw(0).adj(), 1e-9);
      expect_rel("oprobit wide dcut1", grad_w[2], cpvw(1).adj(), 1e-9);
      stan::math::recover_memory();
    }
  }

  return finish("test_glm");
}
