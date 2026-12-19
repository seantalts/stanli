#include "expect.hpp"

#include "oplist.hpp"
#include <stanli/optable.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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

void check_hmm_val(const std::string& tag, double got, double want,
                   uint64_t max_ulp = 10, double rel_tol = 0.0) {
  if (both_nan(got, want)) return;
  if (got == want) return;
  if (std::isfinite(got) && std::isfinite(want)) {
    const double scale = std::max({std::abs(got), std::abs(want), 1.0});
    const double rel = std::abs(got - want) / scale;
    if (rel_tol > 0.0 && rel <= rel_tol) return;
    if (rel <= 1e-9 && ulp_distance(got, want) <= max_ulp) return;
    // Allow scaled ULP within max_ulp when |want| < 1 (matches verify_refs).
    const double spacing = std::nextafter(scale, 1e308) - scale;
    if (rel <= 1e-9 &&
        std::abs(got - want) <= static_cast<double>(max_ulp) * spacing)
      return;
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

void run_oracle_check(const std::string& name, const HmmCase& c,
                      unsigned active_mask, double out_adj,
                      bool values_only_first = false, bool no_scratch = false) {
  using namespace stanli;
  const Kernel* k = find_kernel(OP_HMM_MARGINAL);
  expect_true(name + ": kernel registered", k != nullptr);
  if (!k) return;

  int idata[2] = {c.K, c.T};
  KernelShape op;
  op.opcode = OP_HMM_MARGINAL;
  op.n_in = 3;
  op.idata = idata;
  op.n_idata = 2;
  op.in_len[0] = c.K * c.T;
  op.in_len[1] = c.K * c.K;
  op.in_len[2] = c.K;
  op.out_len = 1;

  const int64_t scratch_len = k->scratch_size ? k->scratch_size(op) : 0;
  std::vector<double> scratch(static_cast<size_t>(scratch_len), 0.0);

  std::vector<double> lo = c.log_omega;
  std::vector<double> G = c.Gamma;
  std::vector<double> r = c.rho;
  constexpr double kInitAdj = 0.125;
  std::vector<double> d_lo(static_cast<size_t>(c.K * c.T), kInitAdj);
  std::vector<double> d_G(static_cast<size_t>(c.K * c.K), kInitAdj);
  std::vector<double> d_r(static_cast<size_t>(c.K), kInitAdj);
  double out_val = 0.0;

  KernelCtx ctx;
  ctx.n_in = 3;
  ctx.idata = idata;
  ctx.n_idata = 2;
  ctx.in[0] = {lo.data(), c.K * c.T};
  ctx.in[1] = {G.data(), c.K * c.K};
  ctx.in[2] = {r.data(), c.K};
  ctx.out = {&out_val, 1};
  ctx.scratch = scratch.empty() || no_scratch ? nullptr : scratch.data();
  ctx.in_adj[0] = {(active_mask & 1u) ? d_lo.data() : nullptr, c.K * c.T};
  ctx.in_adj[1] = {(active_mask & 2u) ? d_G.data() : nullptr, c.K * c.K};
  ctx.in_adj[2] = {(active_mask & 4u) ? d_r.data() : nullptr, c.K};
  ctx.out_adj = out_adj;

  double vo_val = 0.0;
  if (values_only_first) {
    EvalState es;
    es.values_only = true;
    ctx.eval_state = &es;
    k->forward(ctx);
    vo_val = out_val;
    ctx.eval_state = nullptr;
  }

  k->forward(ctx);
  const std::vector<double> scratch_after_fwd = scratch;
  k->backward(ctx);

  // Backward must treat ctx.scratch as read-only (CSE primal sharing safety).
  expect_true(name + ": scratch read-only in backward",
              scratch.size() == scratch_after_fwd.size() &&
                  (scratch.empty() ||
                   std::memcmp(scratch.data(), scratch_after_fwd.data(),
                               scratch.size() * sizeof(double)) == 0));

  // Stan Math var oracle matching the exact active argument mask.
  stan::math::nested_rev_autodiff nested;
  VarMat lo_v(c.K, c.T);
  VarMat G_v(c.K, c.K);
  VarVec r_v(c.K);
  for (int i = 0; i < c.K * c.T; ++i) lo_v.data()[i] = c.log_omega[i];
  for (int i = 0; i < c.K * c.K; ++i) G_v.data()[i] = c.Gamma[i];
  for (int i = 0; i < c.K; ++i) r_v.data()[i] = c.rho[i];

  const Eigen::Map<const Mat> lo_d(c.log_omega.data(), c.K, c.T);
  const Eigen::Map<const Mat> G_d(c.Gamma.data(), c.K, c.K);
  const Eigen::Map<const Vec> r_d(c.rho.data(), c.K);

  double ref_val = 0.0;
  if (active_mask == 0u) {
    ref_val = stan::math::hmm_marginal(lo_d, G_d, r_d);
  } else {
    Var out_v;
    const auto call_r = [&](const auto& a, const auto& b) -> Var {
      if (active_mask & 4u) return stan::math::hmm_marginal(a, b, r_v);
      return stan::math::hmm_marginal(a, b, r_d);
    };
    const auto call_g = [&](const auto& a) -> Var {
      if (active_mask & 2u) return call_r(a, G_v);
      return call_r(a, G_d);
    };
    out_v = (active_mask & 1u) ? call_g(lo_v) : call_g(lo_d);
    ref_val = out_v.val();
    out_v.vi_->adj_ = out_adj;
    stan::math::grad();
  }

  check_hmm_val(name + ": value", out_val, ref_val, 10);
  if (values_only_first)
    check_hmm_val(name + ": values_only", vo_val, ref_val, 10);

  // For long multi-step sequences, Stan Math's exp(alpha_log_norms +
  // kappa_log_norms - norm_norm) amplifies a 1-ULP difference between
  // std::exp and Eigen's SIMD pexp by |norm_norm| (~1e-13 relative).
  const double grad_rel = c.T >= 10 ? 1e-12 : 0.0;
  for (int i = 0; i < c.K * c.T; ++i) {
    const double want =
        (active_mask & 1u) ? kInitAdj + lo_v.data()[i].adj() : kInitAdj;
    check_hmm_val(name + ": d_log_omega[" + std::to_string(i) + "]", d_lo[i],
                  want, 10, grad_rel);
  }
  for (int i = 0; i < c.K * c.K; ++i) {
    const double want =
        (active_mask & 2u) ? kInitAdj + G_v.data()[i].adj() : kInitAdj;
    check_hmm_val(name + ": d_Gamma[" + std::to_string(i) + "]", d_G[i], want,
                  10, grad_rel);
  }
  for (int i = 0; i < c.K; ++i) {
    const double want =
        (active_mask & 4u) ? kInitAdj + r_v.data()[i].adj() : kInitAdj;
    check_hmm_val(name + ": d_rho[" + std::to_string(i) + "]", d_r[i], want, 10,
                  grad_rel);
  }
}

stanli::OpList build_hmm_list(int K, int T, bool lo_param, bool g_param,
                              bool r_param) {
  stanli::OpList g;
  const int s_lo = g.add_slot(K * T, lo_param);
  const int s_g = g.add_slot(K * K, g_param);
  const int s_r = g.add_slot(K, r_param);
  const int s_out = g.add_slot(1, false);
  g.add_op(stanli::OP_HMM_MARGINAL, {s_lo, s_g, s_r}, s_out, {K, T});
  g.result_slot = s_out;
  return g;
}

void test_metadata() {
  const stanli::Kernel* k = stanli::find_kernel(stanli::OP_HMM_MARGINAL);
  expect_true("kernel present", k != nullptr);
  if (!k) return;
  expect_true("derivative_mechanism closed form",
              std::string(k->derivative_mechanism) == "closed form");
  expect_true("scratch_size registered", k->scratch_size != nullptr);
}

void test_shapes_and_activity() {
  // T = 1 (single time step)
  for (int K : {1, 2, 3, 5}) {
    const HmmCase c = make_random_hmm(K, 1, 100 + static_cast<uint64_t>(K));
    for (unsigned mask = 0; mask < 8; ++mask) {
      run_oracle_check("T1_K" + std::to_string(K) + "_m" + std::to_string(mask),
                       c, mask, -1.75, mask == 7u);
    }
  }

  // K = 1 (single state, including simplex near tolerance boundary)
  for (int T : {1, 2, 15}) {
    HmmCase c = make_random_hmm(1, T, 200 + static_cast<uint64_t>(T));
    c.Gamma[0] = 1.0 + 1e-9;
    c.rho[0] = 1.0 - 1e-9;
    run_oracle_check("K1_T" + std::to_string(T), c, 7u, 2.25, true);
  }

  // General shapes including K > 8 (heap dg) and K > 64 (heap alpha/kappa)
  run_oracle_check("K2_T2", make_random_hmm(2, 2, 301), 7u, 1.0, true);
  run_oracle_check("K3_T100", make_random_hmm(3, 100, 302, -6.0, 0.5, true), 7u,
                   1.0, true);
  run_oracle_check("K5_T25_zero_rho",
                   make_random_hmm(5, 25, 303, -5.0, 1.0, true, true), 7u, -0.5,
                   true);
  run_oracle_check("K10_T12_heap_dg", make_random_hmm(10, 12, 304), 7u, 1.5,
                   true);
  run_oracle_check("K70_T5_heap_all", make_random_hmm(70, 5, 305), 7u, 0.75,
                   true);

  // All 8 activity subsets on K = 4, T = 10
  const HmmCase c4 = make_random_hmm(4, 10, 404, -3.0, 1.0, true);
  for (unsigned mask = 0; mask < 8; ++mask) {
    run_oracle_check("K4_T10_m" + std::to_string(mask), c4, mask, 1.25);
  }
  // Zero out_adj
  run_oracle_check("K4_T10_zero_adj", c4, 7u, 0.0);
}

void test_extreme_and_nonfinite() {
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();

  // Deep negative log_omega (-500 per step x 20 steps = -10000 total)
  run_oracle_check("deep_neg_500",
                   make_random_hmm(3, 20, 501, -502.0, -498.0, true), 7u, 1.0,
                   true);

  // Mixed underflow: one state at -1000, others normal
  {
    HmmCase c = make_random_hmm(3, 8, 502, -3.0, -1.0);
    for (int t = 0; t < c.T; ++t)
      c.log_omega[static_cast<size_t>(t * 3)] = -1000.0;
    run_oracle_check("mixed_underflow_1000", c, 7u, 1.0);
  }

  // Complete underflow: all log_omega at -1000 (matches Stan Math NaN)
  {
    HmmCase c = make_random_hmm(3, 4, 503, -1002.0, -1000.0);
    run_oracle_check("all_underflow_1000", c, 7u, 1.0);
  }

  // Overflow: log_omega at +1000 (matches Stan Math NaN)
  {
    HmmCase c = make_random_hmm(3, 4, 504, 999.0, 1001.0);
    run_oracle_check("overflow_pos_1000", c, 7u, 1.0);
  }

  // Partial -Inf in log_omega (impossible state at step t, others finite)
  {
    HmmCase c = make_random_hmm(3, 6, 505, -3.0, 0.0);
    c.log_omega[0] = -inf;
    c.log_omega[3 * 3 + 2] = -inf;
    run_oracle_check("partial_neg_inf", c, 7u, 1.0);
  }

  // All -Inf in one column
  {
    HmmCase c = make_random_hmm(3, 4, 506, -3.0, 0.0);
    for (int i = 0; i < 3; ++i)
      c.log_omega[static_cast<size_t>(2 * 3 + i)] = -inf;
    run_oracle_check("all_col_neg_inf", c, 7u, 1.0);
  }

  // Impossible path: rho = [1, 0], log_omega(:, 0) = [-inf, -1]
  {
    HmmCase c = make_random_hmm(2, 3, 507, -2.0, 0.0);
    c.rho = {1.0, 0.0};
    c.log_omega[0] = -inf;
    run_oracle_check("impossible_path", c, 7u, 1.0);
  }

  // +Inf in log_omega (including paired with rho = 0)
  {
    HmmCase c = make_random_hmm(2, 3, 508, -2.0, 0.0);
    c.rho = {0.0, 1.0};
    c.log_omega[0] = inf;
    run_oracle_check("pos_inf_zero_rho", c, 7u, 1.0);
  }

  // NaN in log_omega (at t = 0 and at t > 0)
  {
    HmmCase c = make_random_hmm(3, 5, 509, -2.0, 0.0);
    c.log_omega[1] = qnan;
    run_oracle_check("nan_t0", c, 7u, 1.0);
  }
  {
    HmmCase c = make_random_hmm(3, 5, 510, -2.0, 0.0);
    c.log_omega[3 * 3 + 1] = qnan;
    run_oracle_check("nan_t3", c, 7u, 1.0);
  }

  // Non-finite out_adj
  {
    const HmmCase c = make_random_hmm(3, 5, 511);
    run_oracle_check("out_adj_nan", c, 7u, qnan);
    run_oracle_check("out_adj_pos_inf", c, 7u, inf);
    run_oracle_check("out_adj_neg_inf", c, 7u, -inf);
  }

  // Pure zero-transition (permutation / identity) matrix
  {
    HmmCase c = make_random_hmm(3, 10, 512, -3.0, 0.0);
    c.Gamma = {0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0};
    run_oracle_check("permutation_gamma", c, 7u, 1.0);
  }

  // Without scratch the forward keeps no alphas, so the backward recomputes
  // them: one step, several steps, and each argument alone.
  {
    for (int T : {1, 2, 6}) {
      const HmmCase c = make_random_hmm(3, T, 600 + T, -3.0, 0.0);
      for (unsigned mask : {1u, 2u, 4u, 7u})
        run_oracle_check("no_scratch T=" + std::to_string(T) +
                             " mask=" + std::to_string(mask),
                         c, mask, -0.75, false, true);
    }
  }
}

void test_error_handling() {
  using namespace stanli;
  const Kernel* k = find_kernel(OP_HMM_MARGINAL);
  expect_true("error_handling: kernel registered", k != nullptr);
  if (!k) return;

  const auto expect_throws = [&](const std::string& tag, auto&& fn,
                                 bool domain_error) {
    bool caught = false;
    try {
      fn();
    } catch (const std::domain_error&) {
      caught = domain_error;
    } catch (const std::invalid_argument&) {
      caught = !domain_error;
    }
    expect_true(tag, caught);
  };

  auto call_raw = [&](int K, int T, std::vector<double> lo,
                      std::vector<double> G, std::vector<double> r) {
    int idata[2] = {K, T};
    double out_val = 0.0;
    KernelCtx ctx;
    ctx.n_in = 3;
    ctx.idata = idata;
    ctx.n_idata = 2;
    ctx.in[0] = {lo.data(), static_cast<int64_t>(lo.size())};
    ctx.in[1] = {G.data(), static_cast<int64_t>(G.size())};
    ctx.in[2] = {r.data(), static_cast<int64_t>(r.size())};
    ctx.out = {&out_val, 1};
    k->forward(ctx);
  };

  // Mismatched sizes -> std::invalid_argument
  expect_throws("K=0", [&] { call_raw(0, 2, {}, {}, {}); }, false);
  expect_throws(
      "T=0", [&] { call_raw(2, 0, {}, {0.5, 0.5, 0.5, 0.5}, {0.5, 0.5}); },
      false);
  expect_throws(
      "bad_rho_len",
      [&] { call_raw(2, 2, {0, 0, 0, 0}, {0.5, 0.5, 0.5, 0.5}, {1.0}); },
      false);
  expect_throws(
      "bad_gamma_len",
      [&] { call_raw(2, 2, {0, 0, 0, 0}, {0.5, 0.5}, {0.5, 0.5}); }, false);
  expect_throws(
      "bad_lo_len",
      [&] { call_raw(2, 2, {0, 0}, {0.5, 0.5, 0.5, 0.5}, {0.5, 0.5}); }, false);

  // Non-simplex rho -> std::domain_error
  expect_throws(
      "rho_sum_bad",
      [&] { call_raw(2, 2, {0, 0, 0, 0}, {0.5, 0.5, 0.5, 0.5}, {0.3, 0.3}); },
      true);
  expect_throws(
      "rho_neg",
      [&] { call_raw(2, 2, {0, 0, 0, 0}, {0.5, 0.5, 0.5, 0.5}, {-0.2, 1.2}); },
      true);
  expect_throws(
      "rho_nan",
      [&] {
        call_raw(2, 2, {0, 0, 0, 0}, {0.5, 0.5, 0.5, 0.5},
                 {std::numeric_limits<double>::quiet_NaN(), 0.5});
      },
      true);

  // Non-simplex Gamma rows -> std::domain_error
  expect_throws(
      "gamma_row_sum_bad",
      [&] { call_raw(2, 2, {0, 0, 0, 0}, {0.5, 0.5, 0.4, 0.5}, {0.5, 0.5}); },
      true);
  expect_throws(
      "gamma_row_neg",
      [&] { call_raw(2, 2, {0, 0, 0, 0}, {-0.1, 0.5, 1.1, 0.5}, {0.5, 0.5}); },
      true);
  expect_throws(
      "gamma_row_inf",
      [&] {
        call_raw(2, 2, {0, 0, 0, 0},
                 {std::numeric_limits<double>::infinity(), 0.5, 0.5, 0.5},
                 {0.5, 0.5});
      },
      true);
}

void test_executor_reuse_and_multithread() {
  using namespace stanli;
  constexpr int K = 4, T = 20;
  // Every input is a parameter, so the list has no data to fill.
  Executor ex(lower_oplist(build_hmm_list(K, T, true, true, true), {}));

  const auto eval_exec = [](Executor& e, const HmmCase& c,
                            std::vector<double>& grad_out) {
    double* p = e.params_data();
    std::copy(c.log_omega.begin(), c.log_omega.end(), p);
    std::copy(c.Gamma.begin(), c.Gamma.end(), p + c.K * c.T);
    std::copy(c.rho.begin(), c.rho.end(), p + c.K * c.T + c.K * c.K);
    grad_out.assign(static_cast<size_t>(e.n_params()), 0.0);
    return e.gradient(grad_out.data());
  };

  // Multi-call reuse with changing values, interleaved with forward_value_only
  // and a throwing evaluation.
  const HmmCase c1 = make_random_hmm(K, T, 701, -4.0, 0.5, true);
  const HmmCase c2 = make_random_hmm(K, T, 702, -8.0, -1.0, false);
  const HmmCase c3 = make_random_hmm(K, T, 703, -2.0, 1.0, true, true);

  std::vector<double> g1, g2, g3;
  const double v1 = eval_exec(ex, c1, g1);

  // Interleave values_only on c2
  {
    double* p = ex.params_data();
    std::copy(c2.log_omega.begin(), c2.log_omega.end(), p);
    std::copy(c2.Gamma.begin(), c2.Gamma.end(), p + K * T);
    std::copy(c2.rho.begin(), c2.rho.end(), p + K * T + K * K);
    const double vo2 = ex.forward_value_only();
    const double v2 = eval_exec(ex, c2, g2);
    check_hmm_val("reuse: vo2 == v2", vo2, v2, 0);
  }

  // Trigger a domain_error (invalid rho) and ensure subsequent valid call
  // succeeds.
  {
    double* p = ex.params_data();
    p[K * T + K * K] = -0.5;
    bool threw = false;
    try {
      (void)ex.forward();
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("reuse: invalid rho throws", threw);
  }

  const double v3 = eval_exec(ex, c3, g3);

  // Verify all three against fresh Stan Math var oracles.
  // Forward values hold to 10 scaled ULP; for K=4 dense matvec, a 1-ULP
  // dot-product reassociation in alpha_log_norms is amplified by |norm_norm|
  // inside Stan Math's exp(alpha_log_norms + kappa_log_norms - norm_norm),
  // staying well below 1e-12 relative.
  const auto check_against_oracle = [&](const std::string& tag,
                                        const HmmCase& c, double got_val,
                                        const std::vector<double>& got_grad) {
    stan::math::nested_rev_autodiff nested;
    VarMat lo_v(c.K, c.T), G_v(c.K, c.K);
    VarVec r_v(c.K);
    for (int i = 0; i < c.K * c.T; ++i) lo_v.data()[i] = c.log_omega[i];
    for (int i = 0; i < c.K * c.K; ++i) G_v.data()[i] = c.Gamma[i];
    for (int i = 0; i < c.K; ++i) r_v.data()[i] = c.rho[i];
    Var out = stan::math::hmm_marginal(lo_v, G_v, r_v);
    stan::math::grad(out.vi_);
    check_hmm_val(tag + ": val", got_val, out.val(), 10);
    int off = 0;
    for (int i = 0; i < c.K * c.T; ++i, ++off)
      check_hmm_val(tag + ": g_lo", got_grad[off], lo_v.data()[i].adj(), 10,
                    1e-12);
    for (int i = 0; i < c.K * c.K; ++i, ++off)
      check_hmm_val(tag + ": g_G", got_grad[off], G_v.data()[i].adj(), 10,
                    1e-12);
    for (int i = 0; i < c.K; ++i, ++off)
      check_hmm_val(tag + ": g_r", got_grad[off], r_v.data()[i].adj(), 10,
                    1e-12);
  };
  check_against_oracle("reuse_c1", c1, v1, g1);
  check_against_oracle(
      "reuse_c2", c2,
      stan::math::hmm_marginal(Eigen::Map<const Mat>(c2.log_omega.data(), K, T),
                               Eigen::Map<const Mat>(c2.Gamma.data(), K, K),
                               Eigen::Map<const Vec>(c2.rho.data(), K)),
      g2);
  check_against_oracle("reuse_c3", c3, v3, g3);

  // Multi-thread safety across cloned Executors.
  constexpr int kThreads = 4;
  std::vector<Executor> clones;
  clones.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) clones.emplace_back(ex);

  std::vector<HmmCase> cases;
  std::vector<double> t_vals(kThreads, 0.0);
  std::vector<std::vector<double>> t_grads(kThreads);
  for (int t = 0; t < kThreads; ++t)
    cases.push_back(make_random_hmm(K, T, 800 + static_cast<uint64_t>(t), -5.0,
                                    0.5, t % 2 == 0));

  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      for (int rep = 0; rep < 25; ++rep) {
        t_vals[t] = eval_exec(clones[t], cases[t], t_grads[t]);
      }
    });
  }
  for (auto& th : threads) th.join();

  for (int t = 0; t < kThreads; ++t) {
    check_against_oracle("thread_" + std::to_string(t), cases[t], t_vals[t],
                         t_grads[t]);
    std::vector<double> seq_grad;
    const double seq_val = eval_exec(ex, cases[t], seq_grad);
    expect_eq("thread_" + std::to_string(t) + ": seq val parity", t_vals[t],
              seq_val);
    for (size_t i = 0; i < seq_grad.size(); ++i)
      expect_eq("thread_" + std::to_string(t) + ": seq grad parity",
                t_grads[t][i], seq_grad[i]);
  }
}

void test_scratch_alignment_invariance() {
  using namespace stanli;
  const Kernel* k = find_kernel(OP_HMM_MARGINAL);
  if (!k) return;
  const HmmCase c = make_random_hmm(3, 15, 901, -4.0, 0.5, true);
  int idata[2] = {c.K, c.T};
  KernelShape op;
  op.opcode = OP_HMM_MARGINAL;
  op.n_in = 3;
  op.idata = idata;
  op.n_idata = 2;
  op.in_len[0] = c.K * c.T;
  op.in_len[1] = c.K * c.K;
  op.in_len[2] = c.K;
  op.out_len = 1;
  const int64_t slen = k->scratch_size(op);

  std::vector<double> scratch_buf(static_cast<size_t>(slen + 1), 0.0);
  auto run_at = [&](int offset) {
    std::vector<double> lo = c.log_omega, G = c.Gamma, r = c.rho;
    std::vector<double> d_lo(lo.size(), 0.0), d_G(G.size(), 0.0),
        d_r(r.size(), 0.0);
    double out = 0.0;
    KernelCtx ctx;
    ctx.n_in = 3;
    ctx.idata = idata;
    ctx.n_idata = 2;
    ctx.in[0] = {lo.data(), static_cast<int64_t>(lo.size())};
    ctx.in[1] = {G.data(), static_cast<int64_t>(G.size())};
    ctx.in[2] = {r.data(), static_cast<int64_t>(r.size())};
    ctx.out = {&out, 1};
    ctx.scratch = scratch_buf.data() + offset;
    ctx.in_adj[0] = {d_lo.data(), static_cast<int64_t>(d_lo.size())};
    ctx.in_adj[1] = {d_G.data(), static_cast<int64_t>(d_G.size())};
    ctx.in_adj[2] = {d_r.data(), static_cast<int64_t>(d_r.size())};
    ctx.out_adj = 1.0;
    k->forward(ctx);
    k->backward(ctx);
    d_lo.insert(d_lo.end(), d_G.begin(), d_G.end());
    d_lo.insert(d_lo.end(), d_r.begin(), d_r.end());
    d_lo.push_back(out);
    return d_lo;
  };
  const std::vector<double> a = run_at(0);
  const std::vector<double> b = run_at(1);
  for (size_t i = 0; i < a.size(); ++i)
    expect_eq("alignment_invariance[" + std::to_string(i) + "]", a[i], b[i]);
}

}  // namespace

int main() {
  test_metadata();
  test_shapes_and_activity();
  test_extreme_and_nonfinite();
  test_error_handling();
  test_executor_reuse_and_multithread();
  test_scratch_alignment_invariance();
  return finish("test_hmm_marginal");
}
