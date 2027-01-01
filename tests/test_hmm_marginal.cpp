// Differential and edge-case tests for runtime/stdlib/matrix/hmm_marginal
// compiled end-to-end through embedded stanc3 and StanLIR against Stan Math's
// var-path hmm_marginal oracle.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace stanli;

namespace {

using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using Var = stan::math::var;
using VarMat = Eigen::Matrix<Var, -1, -1>;
using VarVec = Eigen::Matrix<Var, -1, 1>;

struct Lcg {
  uint64_t s;
  double unit() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(s >> 11) / static_cast<double>(1ULL << 53);
  }
  double range(double lo, double hi) { return lo + (hi - lo) * unit(); }
};

std::string stanc(const std::string& name, const std::string& src) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name.c_str(), r.error.c_str());
    throw std::runtime_error(name + " did not compile");
  }
  return *r.mir;
}

void check_hmm_val(const std::string& tag, double got, double want,
                   double tol = 1e-11) {
  if (both_nan(got, want) || got == want) return;
  if (std::isfinite(got) && std::isfinite(want)) {
    const double scale = std::max({std::abs(got), std::abs(want), 1.0});
    if (std::abs(got - want) <= tol * scale) return;
  }
  report_mismatch(tag, got, want, "hmm mismatch");
}

struct HmmCase {
  int K;
  int T;
  std::vector<double> log_omega;
  std::vector<double> Gamma;
  std::vector<double> rho;
};

HmmCase make_random_hmm(int K, int T, uint64_t seed, double lo_min = -4.0,
                        double lo_max = 1.0, bool sparse_gamma = false,
                        bool zero_rho = false) {
  Lcg rng{seed};
  HmmCase c;
  c.K = K;
  c.T = T;
  c.log_omega.resize(static_cast<size_t>(K * T));
  c.Gamma.assign(static_cast<size_t>(K * K), 0.0);
  c.rho.assign(static_cast<size_t>(K), 0.0);
  for (int idx = 0; idx < K * T; ++idx)
    c.log_omega[static_cast<size_t>(idx)] = rng.range(lo_min, lo_max);
  double rsum = 0.0;
  for (int i = 0; i < K; ++i) {
    if (zero_rho && K > 1 && i == K - 1) continue;
    c.rho[static_cast<size_t>(i)] = rng.range(0.1, 1.0);
    rsum += c.rho[static_cast<size_t>(i)];
  }
  for (int i = 0; i < K; ++i) c.rho[static_cast<size_t>(i)] /= rsum;
  for (int i = 0; i < K; ++i) {
    double row_sum = 0.0;
    for (int j = 0; j < K; ++j) {
      if (sparse_gamma && K >= 3 && std::abs(i - j) > 1) continue;
      const double v = rng.range(0.05, 1.0);
      c.Gamma[static_cast<size_t>(j * K + i)] = v;
      row_sum += v;
    }
    for (int j = 0; j < K; ++j)
      c.Gamma[static_cast<size_t>(j * K + i)] /= row_sum;
  }
  return c;
}

std::string hmm_model_src(int K, int T, unsigned mask) {
  std::ostringstream os;
  os << "data {\n";
  if (!(mask & 1u)) os << "  matrix[" << K << ", " << T << "] log_omega;\n";
  if (!(mask & 2u)) os << "  matrix[" << K << ", " << K << "] Gamma;\n";
  if (!(mask & 4u)) os << "  vector[" << K << "] rho;\n";
  os << "}\nparameters {\n";
  if (mask == 0u) os << "  real dummy;\n";
  if (mask & 1u) os << "  matrix[" << K << ", " << T << "] log_omega;\n";
  if (mask & 2u) os << "  matrix[" << K << ", " << K << "] Gamma;\n";
  if (mask & 4u) os << "  vector[" << K << "] rho;\n";
  os << "}\nmodel {\n";
  if (mask == 0u) os << "  target += dummy;\n";
  os << "  target += hmm_marginal(log_omega, Gamma, rho);\n}\n";
  return os.str();
}

std::string json_mat(const std::vector<double>& col_major, int rows, int cols) {
  std::ostringstream os;
  os.precision(17);
  os << "[";
  for (int i = 0; i < rows; ++i) {
    if (i) os << ",";
    os << "[";
    for (int j = 0; j < cols; ++j) {
      if (j) os << ",";
      os << col_major[static_cast<size_t>(j * rows + i)];
    }
    os << "]";
  }
  os << "]";
  return os.str();
}

std::string json_vec(const std::vector<double>& v) {
  std::ostringstream os;
  os.precision(17);
  os << "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) os << ",";
    os << v[i];
  }
  os << "]";
  return os.str();
}

void run_oracle_check(const std::string& name, const HmmCase& c, unsigned mask,
                      double tol = 1e-11) {
  std::ostringstream data;
  data << "{";
  bool first = true;
  auto add = [&](const std::string& k, const std::string& v) {
    if (!first) data << ",";
    first = false;
    data << "\"" << k << "\":" << v;
  };
  if (!(mask & 1u)) add("log_omega", json_mat(c.log_omega, c.K, c.T));
  if (!(mask & 2u)) add("Gamma", json_mat(c.Gamma, c.K, c.K));
  if (!(mask & 4u)) add("rho", json_vec(c.rho));
  data << "}";

  const std::string src = hmm_model_src(c.K, c.T, mask);
  CompiledModel cm =
      compile_model(stanc(name, src), DataMap::from_json(data.str()), 1);
  Executor ex(std::move(cm.program));
  std::vector<double> theta;
  if (mask == 0u) theta.push_back(0.0);
  if (mask & 1u)
    theta.insert(theta.end(), c.log_omega.begin(), c.log_omega.end());
  if (mask & 2u) theta.insert(theta.end(), c.Gamma.begin(), c.Gamma.end());
  if (mask & 4u) theta.insert(theta.end(), c.rho.begin(), c.rho.end());
  expect_eq(name + ": n_params", ex.n_params(), (int64_t)theta.size());
  std::copy(theta.begin(), theta.end(), ex.params_data());
  std::vector<double> got_grad(theta.size(), 0.0);
  const double got_val = ex.gradient(got_grad.data());
  const double vo = ex.forward_value_only();
  check_hmm_val(name + ": vo==val", vo, got_val, 0.0);

  stan::math::nested_rev_autodiff nested;
  VarMat lo_v(c.K, c.T), G_v(c.K, c.K);
  VarVec r_v(c.K);
  for (int i = 0; i < c.K * c.T; ++i) lo_v.data()[i] = c.log_omega[i];
  for (int i = 0; i < c.K * c.K; ++i) G_v.data()[i] = c.Gamma[i];
  for (int i = 0; i < c.K; ++i) r_v.data()[i] = c.rho[i];
  Var out = stan::math::hmm_marginal(lo_v, G_v, r_v);
  stan::math::grad(out.vi_);
  check_hmm_val(name + ": val", got_val, out.val(), tol);
  size_t off = (mask == 0u) ? 1u : 0u;
  if (mask & 1u) {
    for (int i = 0; i < c.K * c.T; ++i, ++off)
      check_hmm_val(name + ": g_lo[" + std::to_string(i) + "]", got_grad[off],
                    lo_v.data()[i].adj(), tol);
  }
  if (mask & 2u) {
    for (int i = 0; i < c.K * c.K; ++i, ++off)
      check_hmm_val(name + ": g_G[" + std::to_string(i) + "]", got_grad[off],
                    G_v.data()[i].adj(), tol);
  }
  if (mask & 4u) {
    for (int i = 0; i < c.K; ++i, ++off)
      check_hmm_val(name + ": g_r[" + std::to_string(i) + "]", got_grad[off],
                    r_v.data()[i].adj(), tol);
  }
}

void test_shapes_and_activity() {
  for (int T : {1, 2, 15}) {
    HmmCase c = make_random_hmm(1, T, 200 + static_cast<uint64_t>(T));
    c.Gamma[0] = 1.0 + 1e-9;
    c.rho[0] = 1.0 - 1e-9;
    run_oracle_check("K1_T" + std::to_string(T), c, 7u);
  }
  run_oracle_check("K2_T2", make_random_hmm(2, 2, 301), 7u);
  run_oracle_check("K3_T100", make_random_hmm(3, 100, 302, -6.0, 0.5, true),
                   7u);
  run_oracle_check("K5_T25_zero_rho",
                   make_random_hmm(5, 25, 303, -5.0, 1.0, true, true), 7u);
  run_oracle_check("K10_T12", make_random_hmm(10, 12, 304), 7u);

  const HmmCase c4 = make_random_hmm(4, 10, 404, -3.0, 1.0, true);
  for (unsigned mask = 0; mask < 8; ++mask)
    run_oracle_check("K4_T10_m" + std::to_string(mask), c4, mask);
}

void test_extreme_and_nonfinite() {
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();

  // Deep negative log_omega (-500 per step x 20 steps = -10000 total).
  // Stan Math's closed-form backward overflows exp(kappa_log_norms(0) -
  // norm_norm) to inf/NaN on the t=0 boundary, while our auto-AD stdlib
  // function stays exact; compare against the mathematically shift-invariant
  // +500 oracle (same gradients, lp shifted by +500 * T).
  {
    const HmmCase c = make_random_hmm(3, 20, 501, -502.0, -498.0, true);
    HmmCase shifted = c;
    for (double& x : shifted.log_omega) x += 500.0;
    const std::string src = hmm_model_src(c.K, c.T, 7u);
    CompiledModel cm = compile_model(stanc("deep_neg_500", src), DataMap{}, 1);
    Executor ex(std::move(cm.program));
    double* p = ex.params_data();
    std::copy(c.log_omega.begin(), c.log_omega.end(), p);
    std::copy(c.Gamma.begin(), c.Gamma.end(), p + c.K * c.T);
    std::copy(c.rho.begin(), c.rho.end(), p + c.K * c.T + c.K * c.K);
    std::vector<double> got_grad(static_cast<size_t>(ex.n_params()), 0.0);
    const double got_val = ex.gradient(got_grad.data());

    stan::math::nested_rev_autodiff nested;
    VarMat lo_v(c.K, c.T), G_v(c.K, c.K);
    VarVec r_v(c.K);
    for (int i = 0; i < c.K * c.T; ++i) lo_v.data()[i] = shifted.log_omega[i];
    for (int i = 0; i < c.K * c.K; ++i) G_v.data()[i] = shifted.Gamma[i];
    for (int i = 0; i < c.K; ++i) r_v.data()[i] = shifted.rho[i];
    Var out = stan::math::hmm_marginal(lo_v, G_v, r_v);
    stan::math::grad(out.vi_);
    check_hmm_val("deep_neg_500: val", got_val, out.val() - 500.0 * c.T);
    int off = 0;
    for (int i = 0; i < c.K * c.T; ++i, ++off)
      check_hmm_val("deep_neg_500: g_lo[" + std::to_string(i) + "]",
                    got_grad[off], lo_v.data()[i].adj());
    for (int i = 0; i < c.K * c.K; ++i, ++off)
      check_hmm_val("deep_neg_500: g_G[" + std::to_string(i) + "]",
                    got_grad[off], G_v.data()[i].adj());
    for (int i = 0; i < c.K; ++i, ++off)
      check_hmm_val("deep_neg_500: g_r[" + std::to_string(i) + "]",
                    got_grad[off], r_v.data()[i].adj());
  }
  {
    HmmCase c = make_random_hmm(3, 8, 502, -3.0, -1.0);
    for (int t = 0; t < c.T; ++t)
      c.log_omega[static_cast<size_t>(t * 3)] = -1000.0;
    run_oracle_check("mixed_underflow_1000", c, 7u);
  }
  // Outlier columns (<-690 and >690) among normal columns must stay exact via
  // the per-column shifted branch-free fast path.
  {
    HmmCase c = make_random_hmm(3, 12, 503, -2.5, -0.5);
    c.log_omega[2 * 3 + 0] = -1000.0;
    c.log_omega[2 * 3 + 1] = -999.0;
    c.log_omega[2 * 3 + 2] = -998.0;
    c.log_omega[7 * 3 + 0] = 1000.0;
    c.log_omega[7 * 3 + 1] = 1001.5;
    c.log_omega[7 * 3 + 2] = 1000.5;
    HmmCase shifted = c;
    for (int k = 0; k < 3; ++k) {
      shifted.log_omega[2 * 3 + k] += 998.0;
      shifted.log_omega[7 * 3 + k] -= 1000.0;
    }
    const std::string src = hmm_model_src(c.K, c.T, 7u);
    CompiledModel cm = compile_model(stanc("outlier_cols", src), DataMap{}, 1);
    Executor ex(std::move(cm.program));
    double* p = ex.params_data();
    std::copy(c.log_omega.begin(), c.log_omega.end(), p);
    std::copy(c.Gamma.begin(), c.Gamma.end(), p + c.K * c.T);
    std::copy(c.rho.begin(), c.rho.end(), p + c.K * c.T + c.K * c.K);
    std::vector<double> got_grad(static_cast<size_t>(ex.n_params()), 0.0);
    const double got_val = ex.gradient(got_grad.data());
    stan::math::nested_rev_autodiff nested;
    VarMat lo_v(c.K, c.T), G_v(c.K, c.K);
    VarVec r_v(c.K);
    for (int i = 0; i < c.K * c.T; ++i) lo_v.data()[i] = shifted.log_omega[i];
    for (int i = 0; i < c.K * c.K; ++i) G_v.data()[i] = shifted.Gamma[i];
    for (int i = 0; i < c.K; ++i) r_v.data()[i] = shifted.rho[i];
    Var out = stan::math::hmm_marginal(lo_v, G_v, r_v);
    stan::math::grad(out.vi_);
    check_hmm_val("outlier_cols: val", got_val, out.val() - 998.0 + 1000.0);
    int off = 0;
    for (int i = 0; i < c.K * c.T; ++i, ++off)
      check_hmm_val("outlier_cols: g_lo[" + std::to_string(i) + "]",
                    got_grad[off], lo_v.data()[i].adj());
    for (int i = 0; i < c.K * c.K; ++i, ++off)
      check_hmm_val("outlier_cols: g_G[" + std::to_string(i) + "]",
                    got_grad[off], G_v.data()[i].adj());
    for (int i = 0; i < c.K; ++i, ++off)
      check_hmm_val("outlier_cols: g_r[" + std::to_string(i) + "]",
                    got_grad[off], r_v.data()[i].adj());
  }
  {
    HmmCase c = make_random_hmm(3, 4, 503, -1002.0, -1000.0);
    run_oracle_check("all_underflow_1000", c, 7u);
  }
  {
    HmmCase c = make_random_hmm(3, 4, 504, 999.0, 1001.0);
    run_oracle_check("overflow_pos_1000", c, 7u);
  }
  {
    HmmCase c = make_random_hmm(3, 6, 505, -3.0, 0.0);
    c.log_omega[0] = -inf;
    c.log_omega[3 * 3 + 2] = -inf;
    run_oracle_check("partial_neg_inf", c, 7u);
  }
  {
    HmmCase c = make_random_hmm(3, 4, 506, -3.0, 0.0);
    for (int i = 0; i < 3; ++i)
      c.log_omega[static_cast<size_t>(2 * 3 + i)] = -inf;
    run_oracle_check("all_col_neg_inf", c, 7u);
  }
  {
    HmmCase c = make_random_hmm(2, 3, 507, -2.0, 0.0);
    c.rho = {1.0, 0.0};
    c.log_omega[0] = -inf;
    run_oracle_check("impossible_path", c, 7u);
  }
  {
    HmmCase c = make_random_hmm(2, 3, 508, -2.0, 0.0);
    c.rho = {0.0, 1.0};
    c.log_omega[0] = inf;
    run_oracle_check("pos_inf_zero_rho", c, 7u);
  }
  {
    HmmCase c = make_random_hmm(3, 5, 509, -2.0, 0.0);
    c.log_omega[1] = qnan;
    run_oracle_check("nan_t0", c, 7u);
  }
  {
    HmmCase c = make_random_hmm(3, 5, 510, -2.0, 0.0);
    c.log_omega[3 * 3 + 1] = qnan;
    run_oracle_check("nan_t3", c, 7u);
  }
  {
    HmmCase c = make_random_hmm(3, 10, 512, -3.0, 0.0);
    c.Gamma = {0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0};
    run_oracle_check("permutation_gamma", c, 7u);
  }
  // Subnormal positive emission normalizers must not overflow 1 / norm in
  // reverse mode AD (omega = exp(-720) ~ 2.03e-313).
  {
    const std::string src = hmm_model_src(1, 1, 7u);
    CompiledModel cm = compile_model(stanc("subnorm_1x1", src), DataMap{}, 1);
    Executor ex(std::move(cm.program));
    double* p = ex.params_data();
    p[0] = -720.0;
    p[1] = 1.0;
    p[2] = 1.0;
    std::vector<double> grad(3, 0.0);
    const double lp = ex.gradient(grad.data());
    check_hmm_val("subnorm_1x1: val", lp, -720.0);
    check_hmm_val("subnorm_1x1: g_lo[0]", grad[0], 1.0);
    check_hmm_val("subnorm_1x1: g_G[0]", grad[1], 0.0);
    check_hmm_val("subnorm_1x1: g_r[0]", grad[2], 1.0);
  }
  {
    const HmmCase c = {
        2, 1, {-720.0, -725.0}, {1.0, 0.0, 0.0, 1.0}, {0.5, 0.5}};
    const std::string src = hmm_model_src(2, 1, 7u);
    CompiledModel cm = compile_model(stanc("subnorm_2x1", src), DataMap{}, 1);
    Executor ex(std::move(cm.program));
    double* p = ex.params_data();
    std::copy(c.log_omega.begin(), c.log_omega.end(), p);
    std::copy(c.Gamma.begin(), c.Gamma.end(), p + 2);
    std::copy(c.rho.begin(), c.rho.end(), p + 6);
    std::vector<double> grad(static_cast<size_t>(ex.n_params()), 0.0);
    const double lp = ex.gradient(grad.data());
    // Shift-invariant oracle (+720 on log_omega).
    stan::math::nested_rev_autodiff nested;
    VarMat lo_v(2, 1), G_v(2, 2);
    VarVec r_v(2);
    lo_v(0, 0) = 0.0;
    lo_v(1, 0) = -5.0;
    for (int i = 0; i < 4; ++i) G_v.data()[i] = c.Gamma[i];
    for (int i = 0; i < 2; ++i) r_v.data()[i] = c.rho[i];
    Var out = stan::math::hmm_marginal(lo_v, G_v, r_v);
    stan::math::grad(out.vi_);
    check_hmm_val("subnorm_2x1: val", lp, out.val() - 720.0);
    check_hmm_val("subnorm_2x1: g_lo[0]", grad[0], lo_v(0, 0).adj());
    check_hmm_val("subnorm_2x1: g_lo[1]", grad[1], lo_v(1, 0).adj());
    check_hmm_val("subnorm_2x1: g_r[0]", grad[6], r_v(0).adj());
    check_hmm_val("subnorm_2x1: g_r[1]", grad[7], r_v(1).adj());
  }
  // Subnormal reachable state alongside zero-weight state with much larger
  // emission (must not shift by the unreachable state's log_omega).
  for (double dead_lo : {0.0, 700.0}) {
    const std::string tag =
        dead_lo == 0.0 ? "subnorm_dead_0" : "subnorm_dead_700";
    const std::string src = hmm_model_src(2, 1, 7u);
    CompiledModel cm = compile_model(stanc(tag, src), DataMap{}, 1);
    Executor ex(std::move(cm.program));
    double* p = ex.params_data();
    p[0] = -720.0;
    p[1] = dead_lo;
    p[2] = 1.0;
    p[3] = 0.0;
    p[4] = 0.0;
    p[5] = 1.0;
    p[6] = 1.0;
    p[7] = 0.0;
    std::vector<double> grad(8, 0.0);
    const double lp = ex.gradient(grad.data());
    check_hmm_val(tag + ": val", lp, -720.0);
    check_hmm_val(tag + ": g_lo[0]", grad[0], 1.0);
    check_hmm_val(tag + ": g_lo[1]", grad[1], 0.0);
    check_hmm_val(tag + ": g_r[0]", grad[6], 1.0);
  }
  // Same unreachable-state shift case at t == 2 (zero transition weight).
  {
    const std::string src = hmm_model_src(2, 2, 7u);
    CompiledModel cm =
        compile_model(stanc("subnorm_t2_dead_700", src), DataMap{}, 1);
    Executor ex(std::move(cm.program));
    double* p = ex.params_data();
    // log_omegas (2x2 col-major): t=1 [-1, 700], t=2 [-720, 700]
    p[0] = -1.0;
    p[1] = 700.0;
    p[2] = -720.0;
    p[3] = 700.0;
    // Gamma = I (state 1 stays in state 1, zero transition to state 2)
    p[4] = 1.0;
    p[5] = 0.0;
    p[6] = 0.0;
    p[7] = 1.0;
    // rho = [1, 0]
    p[8] = 1.0;
    p[9] = 0.0;
    std::vector<double> grad(10, 0.0);
    const double lp = ex.gradient(grad.data());
    check_hmm_val("subnorm_t2_dead_700: val", lp, -721.0);
    check_hmm_val("subnorm_t2_dead_700: g_lo[0]", grad[0], 1.0);
    check_hmm_val("subnorm_t2_dead_700: g_lo[1]", grad[1], 0.0);
    check_hmm_val("subnorm_t2_dead_700: g_lo[2]", grad[2], 1.0);
    check_hmm_val("subnorm_t2_dead_700: g_lo[3]", grad[3], 0.0);
  }
  // Finite shifted emissions on zero-weight states must preserve active-weight
  // derivatives (d(lp)/drho[2] and d(lp)/dGamma[1,2] == exp(1)).
  {
    const std::string src = hmm_model_src(2, 1, 7u);
    CompiledModel cm =
        compile_model(stanc("subnorm_grad_t1", src), DataMap{}, 1);
    Executor ex(std::move(cm.program));
    double* p = ex.params_data();
    p[0] = -720.0;
    p[1] = -719.0;
    p[2] = 1.0;
    p[3] = 0.0;
    p[4] = 0.0;
    p[5] = 1.0;
    p[6] = 1.0;
    p[7] = 0.0;
    std::vector<double> grad(8, 0.0);
    const double lp = ex.gradient(grad.data());
    check_hmm_val("subnorm_grad_t1: val", lp, -720.0);
    check_hmm_val("subnorm_grad_t1: g_lo[0]", grad[0], 1.0);
    check_hmm_val("subnorm_grad_t1: g_lo[1]", grad[1], 0.0);
    check_hmm_val("subnorm_grad_t1: g_r[1]", grad[7], std::exp(1.0));
  }
  {
    const std::string src = hmm_model_src(2, 2, 7u);
    CompiledModel cm =
        compile_model(stanc("subnorm_grad_t2", src), DataMap{}, 1);
    Executor ex(std::move(cm.program));
    double* p = ex.params_data();
    // log_omegas (2x2 col-major): t=1 [-1, -1], t=2 [-720, -719]
    p[0] = -1.0;
    p[1] = -1.0;
    p[2] = -720.0;
    p[3] = -719.0;
    // Gamma = I (col-major: Gamma[1,2] is at index 2 -> p[6])
    p[4] = 1.0;
    p[5] = 0.0;
    p[6] = 0.0;
    p[7] = 1.0;
    // rho = [1, 0] (rho[2] is p[9])
    p[8] = 1.0;
    p[9] = 0.0;
    std::vector<double> grad(10, 0.0);
    const double lp = ex.gradient(grad.data());
    check_hmm_val("subnorm_grad_t2: val", lp, -721.0);
    check_hmm_val("subnorm_grad_t2: g_G[1,2]", grad[6], std::exp(1.0));
    check_hmm_val("subnorm_grad_t2: g_r[1]", grad[9], std::exp(1.0));
  }
}

void test_error_handling() {
  const auto expect_throws = [&](const std::string& tag, const HmmCase& c,
                                 bool domain_error) {
    const std::string src = hmm_model_src(c.K, c.T, 7u);
    CompiledModel cm = compile_model(stanc(tag, src), DataMap{}, 1);
    Executor ex(std::move(cm.program));
    double* p = ex.params_data();
    std::copy(c.log_omega.begin(), c.log_omega.end(), p);
    std::copy(c.Gamma.begin(), c.Gamma.end(), p + c.K * c.T);
    std::copy(c.rho.begin(), c.rho.end(), p + c.K * c.T + c.K * c.K);
    bool caught = false;
    try {
      (void)ex.forward();
    } catch (const std::domain_error&) {
      caught = domain_error;
    } catch (const std::invalid_argument&) {
      caught = !domain_error;
    }
    expect_true(tag, caught);
  };

  expect_throws("rho_sum_bad",
                {2, 2, {0, 0, 0, 0}, {0.5, 0.5, 0.5, 0.5}, {0.3, 0.3}}, true);
  expect_throws("rho_neg",
                {2, 2, {0, 0, 0, 0}, {0.5, 0.5, 0.5, 0.5}, {-0.2, 1.2}}, true);
  expect_throws("rho_nan",
                {2,
                 2,
                 {0, 0, 0, 0},
                 {0.5, 0.5, 0.5, 0.5},
                 {std::numeric_limits<double>::quiet_NaN(), 0.5}},
                true);
  expect_throws("gamma_row_sum_bad",
                {2, 2, {0, 0, 0, 0}, {0.5, 0.5, 0.4, 0.5}, {0.5, 0.5}}, true);
  expect_throws("gamma_row_neg",
                {2, 2, {0, 0, 0, 0}, {-0.1, 0.5, 1.1, 0.5}, {0.5, 0.5}}, true);
  expect_throws("gamma_row_inf",
                {2,
                 2,
                 {0, 0, 0, 0},
                 {std::numeric_limits<double>::infinity(), 0.5, 0.5, 0.5},
                 {0.5, 0.5}},
                true);
  // T == 0 invalid argument.
  expect_throws("T_zero", {2, 0, {}, {0.5, 0.5, 0.5, 0.5}, {0.5, 0.5}}, false);
}

void test_executor_reuse_and_multithread() {
  constexpr int K = 4, T = 20;
  const std::string src = hmm_model_src(K, T, 7u);
  CompiledModel cm = compile_model(stanc("reuse_hmm", src), DataMap{}, 1);
  Executor ex(std::move(cm.program));

  constexpr int kThreads = 4;
  std::vector<Executor> clones;
  for (int t = 0; t < kThreads; ++t) clones.emplace_back(ex);
  std::vector<HmmCase> cases;
  std::vector<double> vals(kThreads, 0.0);
  std::vector<std::vector<double>> grads(kThreads);
  for (int t = 0; t < kThreads; ++t)
    cases.push_back(make_random_hmm(K, T, 800 + static_cast<uint64_t>(t), -5.0,
                                    0.5, t % 2 == 0));

  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      double* p = clones[t].params_data();
      std::copy(cases[t].log_omega.begin(), cases[t].log_omega.end(), p);
      std::copy(cases[t].Gamma.begin(), cases[t].Gamma.end(), p + K * T);
      std::copy(cases[t].rho.begin(), cases[t].rho.end(), p + K * T + K * K);
      grads[t].assign(static_cast<size_t>(clones[t].n_params()), 0.0);
      for (int rep = 0; rep < 20; ++rep)
        vals[t] = clones[t].gradient(grads[t].data());
    });
  }
  for (auto& th : threads) th.join();

  for (int t = 0; t < kThreads; ++t) {
    stan::math::nested_rev_autodiff nested;
    VarMat lo_v(K, T), G_v(K, K);
    VarVec r_v(K);
    for (int i = 0; i < K * T; ++i) lo_v.data()[i] = cases[t].log_omega[i];
    for (int i = 0; i < K * K; ++i) G_v.data()[i] = cases[t].Gamma[i];
    for (int i = 0; i < K; ++i) r_v.data()[i] = cases[t].rho[i];
    Var out = stan::math::hmm_marginal(lo_v, G_v, r_v);
    stan::math::grad(out.vi_);
    check_hmm_val("thread_" + std::to_string(t) + ": val", vals[t], out.val());
    int off = 0;
    for (int i = 0; i < K * T; ++i, ++off)
      check_hmm_val("thread_" + std::to_string(t) + ": g_lo", grads[t][off],
                    lo_v.data()[i].adj());
    for (int i = 0; i < K * K; ++i, ++off)
      check_hmm_val("thread_" + std::to_string(t) + ": g_G", grads[t][off],
                    G_v.data()[i].adj());
    for (int i = 0; i < K; ++i, ++off)
      check_hmm_val("thread_" + std::to_string(t) + ": g_r", grads[t][off],
                    r_v.data()[i].adj());
  }
}

}  // namespace

int main() {
  test_shapes_and_activity();
  test_extreme_and_nonfinite();
  test_error_handling();
  test_executor_reuse_and_multithread();
  return finish("test_hmm_marginal");
}
