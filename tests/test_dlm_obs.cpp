// Differential and edge-case tests for the direct OP_GAUSSIAN_DLM_OBS_LPDF
// Kalman filter forward pass and closed-form reverse sweep against Stan Math's
// var-path gaussian_dlm_obs_lpdf oracle.
#include "expect.hpp"

#include <stanli/builtin_registry.hpp>
#include "oplist.hpp"
#include <stanli/optable.hpp>
#include <stanli/kernel_call.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using Var = stan::math::var;
using MatV = Eigen::Matrix<Var, Eigen::Dynamic, Eigen::Dynamic>;
using VecV = Eigen::Matrix<Var, Eigen::Dynamic, 1>;

constexpr double kAdjSeed = 0.125;
// Adjoints for which Stan Math's tape gives NaN under a non-finite seed and
// the reference is the seed times the gradient (check_differential).
int g_seed_nan_excused = 0;

void check_close(const std::string& tag, double got, double want,
                 double tol = 1e-11) {
  if (got == want || (std::isnan(got) && std::isnan(want))) return;
  if (std::isfinite(got) && std::isfinite(want)) {
    const double diff = std::abs(got - want);
    const double scale = std::max(1.0, std::abs(want));
    if (diff <= tol * scale) return;
  }
  report_mismatch(tag, got, want, "exceeds tolerance");
}

struct DlmInputs {
  int r = 0;
  int T = 0;
  int n = 0;
  bool v_matrix = true;
  Mat y;
  Mat F;
  Mat G;
  Mat V_mat;
  Vec V_vec;
  Mat W;
  Vec m0;
  Mat C0;

  std::vector<double> pack() const {
    std::vector<double> out;
    auto push = [&](const double* p, Eigen::Index count) {
      out.insert(out.end(), p, p + count);
    };
    push(F.data(), F.size());
    push(G.data(), G.size());
    if (v_matrix) {
      push(V_mat.data(), V_mat.size());
    } else {
      push(V_vec.data(), V_vec.size());
    }
    push(W.data(), W.size());
    push(m0.data(), m0.size());
    push(C0.data(), C0.size());
    return out;
  }
};

Mat make_spd(std::mt19937_64& rng, int k, double jitter = 0.35) {
  std::normal_distribution<double> nd(0.0, 0.6);
  Mat A(k, k);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < k; ++i) A(i, j) = nd(rng);
  Mat M = A * A.transpose();
  M.diagonal().array() += jitter;
  return 0.5 * (M + M.transpose());
}

DlmInputs make_random_inputs(int r, int T, int n, bool v_matrix, uint64_t seed,
                             bool zero_w = false, bool zero_c0 = false) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 0.8);
  std::uniform_real_distribution<double> ud(0.2, 1.5);
  DlmInputs d;
  d.r = r;
  d.T = T;
  d.n = n;
  d.v_matrix = v_matrix;
  d.y = Mat(r, T);
  for (int j = 0; j < T; ++j)
    for (int i = 0; i < r; ++i) d.y(i, j) = nd(rng);
  d.F = Mat(n, r);
  for (int j = 0; j < r; ++j)
    for (int i = 0; i < n; ++i) d.F(i, j) = nd(rng);
  d.G = Mat(n, n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) d.G(i, j) = 0.4 * nd(rng);
  if (v_matrix) {
    d.V_mat = make_spd(rng, r, 0.4);
  } else {
    d.V_vec = Vec(r);
    for (int i = 0; i < r; ++i) d.V_vec(i) = ud(rng);
  }
  d.W = zero_w ? Mat::Zero(n, n) : make_spd(rng, n, 0.3);
  d.m0 = Vec(n);
  for (int i = 0; i < n; ++i) d.m0(i) = nd(rng);
  d.C0 = zero_c0 ? Mat::Zero(n, n) : make_spd(rng, n, 0.5);
  return d;
}

struct OracleResult {
  double lp = 0.0;
  std::vector<double> y_adj;
  std::vector<double> packed_adj;
};

OracleResult run_stan_oracle(const DlmInputs& d, bool propto, double out_adj) {
  stan::math::nested_rev_autodiff scope;
  MatV y = d.y.cast<Var>();
  MatV F = d.F.cast<Var>();
  MatV G = d.G.cast<Var>();
  MatV W = d.W.cast<Var>();
  VecV m0 = d.m0.cast<Var>();
  MatV C0 = d.C0.cast<Var>();
  MatV V_mat;
  VecV V_vec;
  Var lp;
  if (d.v_matrix) {
    V_mat = d.V_mat.cast<Var>();
    lp = propto ? stan::math::gaussian_dlm_obs_lpdf<true>(y, F, G, V_mat, W, m0,
                                                          C0)
                : stan::math::gaussian_dlm_obs_lpdf<false>(y, F, G, V_mat, W,
                                                           m0, C0);
  } else {
    V_vec = d.V_vec.cast<Var>();
    lp = propto ? stan::math::gaussian_dlm_obs_lpdf<true>(y, F, G, V_vec, W, m0,
                                                          C0)
                : stan::math::gaussian_dlm_obs_lpdf<false>(y, F, G, V_vec, W,
                                                           m0, C0);
  }
  lp.vi_->adj_ = out_adj;
  stan::math::grad();

  OracleResult res;
  res.lp = lp.val();
  res.y_adj.resize(static_cast<size_t>(y.size()));
  for (Eigen::Index i = 0; i < y.size(); ++i)
    res.y_adj[static_cast<size_t>(i)] = y.data()[i].adj();

  auto push_adj = [&](const auto& m) {
    for (Eigen::Index i = 0; i < m.size(); ++i)
      res.packed_adj.push_back(m.data()[i].adj());
  };
  push_adj(F);
  push_adj(G);
  if (d.v_matrix)
    push_adj(V_mat);
  else
    push_adj(V_vec);
  push_adj(W);
  push_adj(m0);
  push_adj(C0);
  return res;
}

void check_packed_adjoints(const DlmInputs& d, const std::vector<double>& got,
                           const std::vector<double>& want, double seed,
                           const std::string& label, double tol = 1e-11) {
  const int nr = d.n * d.r;
  const int nn = d.n * d.n;
  const int v_size = d.v_matrix ? d.r * d.r : d.r;
  const int off_W = nr + nn + v_size;
  const int off_m0 = off_W + nn;
  const int off_C0 = off_m0 + d.n;

  if (d.v_matrix || d.n <= 1) {
    for (size_t i = 0; i < got.size(); ++i) {
      check_close(label + " packed_adj[" + std::to_string(i) + "]", got[i],
                  seed + want[i], tol);
    }
    return;
  }

  // For the vector-V sequential overload with n >= 2, Stan Math's
  // `C = 0.5 * (C + transpose(C))` (gaussian_dlm_obs_lpdf.hpp:280) aliases C
  // in-place on Matrix<var>, splitting off-diagonal adjoints of symmetric W
  // and C0 asymmetrically (0.25/0.75) while leaving the symmetric manifold
  // derivative `adj(i, j) + adj(j, i)` and all other gradients exact.
  for (int i = 0; i < off_W; ++i) {
    check_close(label + " packed_adj[" + std::to_string(i) + "]",
                got[static_cast<size_t>(i)],
                seed + want[static_cast<size_t>(i)], tol);
  }
  for (int i = off_m0; i < off_C0; ++i) {
    check_close(label + " packed_adj[" + std::to_string(i) + "]",
                got[static_cast<size_t>(i)],
                seed + want[static_cast<size_t>(i)], tol);
  }
  auto check_sym_block = [&](int base, const char* name) {
    for (int col = 0; col < d.n; ++col) {
      for (int row = col; row < d.n; ++row) {
        const size_t idx_rc = static_cast<size_t>(base + col * d.n + row);
        if (row == col) {
          check_close(label + " " + name + "_diag[" + std::to_string(row) + "]",
                      got[idx_rc], seed + want[idx_rc], tol);
        } else {
          const size_t idx_cr = static_cast<size_t>(base + row * d.n + col);
          const double got_sym = (got[idx_rc] - seed) + (got[idx_cr] - seed);
          const double want_sym = want[idx_rc] + want[idx_cr];
          check_close(label + " " + name + "_sym(" + std::to_string(row) + "," +
                          std::to_string(col) + ")",
                      got_sym, want_sym, tol);
        }
      }
    }
  };
  check_sym_block(off_W, "W");
  check_sym_block(off_C0, "C0");
}

void check_differential(const DlmInputs& d, bool propto, bool active_flag,
                        bool y_active, bool packed_active, double out_adj,
                        const std::string& label, double grad_tol = 1e-11,
                        bool no_scratch = false) {
  using namespace stanli;
  const Kernel* k = find_kernel(OP_GAUSSIAN_DLM_OBS_LPDF);
  if (!k) {
    ++failures;
    std::printf("FAIL kernel missing\n");
    return;
  }

  std::vector<double> y_buf(d.y.data(), d.y.data() + d.y.size());
  std::vector<double> packed = d.pack();
  std::vector<double> y_adj(y_buf.size(), kAdjSeed);
  std::vector<double> packed_adj(packed.size(), kAdjSeed);
  double out = 0.0;
  int idata[4] = {d.r, d.T, d.n, d.v_matrix ? 1 : 0};
  const uint8_t variant = static_cast<uint8_t>(
      (propto ? 1u : 0u) | (propto && active_flag ? kMatrixActiveForward : 0u));

  KernelShape op;
  op.opcode = OP_GAUSSIAN_DLM_OBS_LPDF;
  op.variant = variant;
  op.n_in = 2;
  op.idata = idata;
  op.n_idata = 4;
  const int64_t need_scratch = k->scratch_size ? k->scratch_size(op) : 0;
  std::vector<double> scratch(static_cast<size_t>(need_scratch), -999.0);

  KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] = {y_buf.empty() ? nullptr : y_buf.data(),
               static_cast<int64_t>(y_buf.size())};
  ctx.in[1] = {packed.empty() ? nullptr : packed.data(),
               static_cast<int64_t>(packed.size())};
  ctx.out = {&out, 1};
  ctx.variant = variant;
  ctx.scratch = scratch.empty() || no_scratch ? nullptr : scratch.data();
  ctx.idata = idata;
  ctx.n_idata = 4;
  ctx.in_adj[0] = {y_active && !y_buf.empty() ? y_adj.data() : nullptr,
                   static_cast<int64_t>(y_buf.size())};
  ctx.in_adj[1] = {
      packed_active && !packed.empty() ? packed_adj.data() : nullptr,
      static_cast<int64_t>(packed.size())};
  ctx.out_adj = out_adj;

  k->forward(ctx);
  k->backward(ctx);

  // Also test values_only and no_reverse with null scratch.
  {
    double out_vo = 0.0;
    EvalState es_vo;
    es_vo.values_only = true;
    KernelCtx ctx_vo = ctx;
    ctx_vo.out = {&out_vo, 1};
    ctx_vo.scratch = nullptr;
    ctx_vo.eval_state = &es_vo;
    k->forward(ctx_vo);
    expect_eq_or_both_nan(label + " values_only lp", out_vo, out);

    double out_nr = 0.0;
    EvalState es_nr;
    es_nr.no_reverse = true;
    KernelCtx ctx_nr = ctx;
    ctx_nr.out = {&out_nr, 1};
    ctx_nr.scratch = nullptr;
    ctx_nr.eval_state = &es_nr;
    k->forward(ctx_nr);
    expect_eq_or_both_nan(label + " no_reverse lp", out_nr, out);
  }

  if (propto && !active_flag) {
    expect_eq(label + " inactive propto lp", out, 0.0);
    for (size_t i = 0; i < y_adj.size(); ++i)
      expect_eq(label + " inactive propto y_adj", y_adj[i], kAdjSeed);
    for (size_t i = 0; i < packed_adj.size(); ++i)
      expect_eq(label + " inactive propto packed_adj", packed_adj[i], kAdjSeed);
    return;
  }

  OracleResult oracle = run_stan_oracle(d, propto, out_adj);
  // One exception for a non-finite seed. Stan Math's tape carries an
  // infinite seed through its intermediate sums, where it can meet another
  // infinity and give NaN for an adjoint whose gradient is finite and
  // nonzero. The kernel multiplies the gradient by the seed, so there the
  // reference is the seed times Stan Math's gradient at seed 1. Everywhere
  // else the reference is Stan Math's tape.
  if (!std::isfinite(out_adj)) {
    const OracleResult unit = run_stan_oracle(d, propto, 1.0);
    const auto excuse = [&](std::vector<double>& want,
                            const std::vector<double>& grad) {
      for (size_t i = 0; i < want.size(); ++i) {
        const double scaled = out_adj * grad[i];
        if (std::isnan(want[i]) && !std::isnan(scaled)) {
          want[i] = scaled;
          ++g_seed_nan_excused;
        }
      }
    };
    excuse(oracle.y_adj, unit.y_adj);
    excuse(oracle.packed_adj, unit.packed_adj);
  }
  check_close(label + " lp", out, oracle.lp, 1e-12);
  if (y_active) {
    for (size_t i = 0; i < y_adj.size(); ++i) {
      check_close(label + " y_adj[" + std::to_string(i) + "]", y_adj[i],
                  kAdjSeed + oracle.y_adj[i], grad_tol);
    }
  }
  if (packed_active) {
    check_packed_adjoints(d, packed_adj, oracle.packed_adj, kAdjSeed, label,
                          grad_tol);
  }
}

void test_differential_grid() {
  struct Shape {
    int r, T, n;
    const char* name;
  };
  const Shape shapes[] = {
      {1, 1, 1, "1x1x1"},   {1, 10, 1, "1x10x1"}, {1, 1, 2, "1x1x2"},
      {1, 7, 2, "1x7x2"},   {2, 1, 2, "2x1x2"},   {2, 6, 2, "2x6x2"},
      {3, 12, 3, "3x12x3"}, {3, 12, 1, "3x12x1"}, {5, 6, 1, "5x6x1"},
      {18, 4, 1, "18x4x1"}, {2, 6, 3, "2x6x3"},   {3, 5, 2, "3x5x2"},
      {4, 5, 4, "4x5x4"},   {4, 1, 3, "4x1x3"},
  };

  uint64_t seed = 1001;
  for (const Shape& s : shapes) {
    for (bool v_matrix : {true, false}) {
      const DlmInputs d = make_random_inputs(s.r, s.T, s.n, v_matrix, seed++);
      const std::string base =
          std::string(s.name) + (v_matrix ? "_matV" : "_vecV");
      // propto = false, both active, non-unit out_adj
      check_differential(d, false, false, true, true, -1.75, base + "_full");
      // propto = true, active = true, both active
      check_differential(d, true, true, true, true, 1.0, base + "_propto");
      // propto = true, active = false (drops body, returns 0)
      check_differential(d, true, false, true, true, 1.0, base + "_drop");
      // y-only active
      check_differential(d, false, false, true, false, 1.25, base + "_yonly");
      // packed-only active
      check_differential(d, true, true, false, true, 0.75, base + "_ponly");
      // neither active
      check_differential(d, false, false, false, false, 1.0, base + "_none");
      // zero out_adj
      check_differential(d, false, false, true, true, 0.0, base + "_zero_adj");
    }
  }

  // Stiff prior covariance with tiny observation variance (as in dlm_fx_factor,
  // C0=1e7, V~1e-5) triggers 16-digit cancellation in bar_C at i=0, j=0;
  // verify G/F/V/W/m0/C0 adjoints stay within 1e-11 of Stan Math.
  for (int n : {1, 2}) {
    DlmInputs d = make_random_inputs(3, 40, n, /*v_matrix=*/false, 9500 + n);
    if (n == 1) {
      d.F(0, 0) = 1.0;
    } else {
      d.F(0, 0) = 1.0;
      d.F(1, 0) = 0.0;
      d.F(0, 1) = 0.0;
      d.F(1, 1) = 1.0;
    }
    d.G = Mat::Identity(n, n) * 0.995;
    if (n == 2) {
      d.G(0, 1) = 0.02;
      d.G(1, 0) = -0.01;
    }
    d.V_vec = Vec(3);
    d.V_vec << 5e-5, 1.2e-3, 2e-5;
    d.W = Mat::Identity(n, n) * 4.5e-4;
    d.m0.setZero();
    // For n=1 match dlm_fx_factor's C0=1e7 exactly; for n=2 use C0=1e3 so
    // Stan Math's in-place C = 0.5*(C+C') aliasing does not dominate by 1e-6.
    d.C0 = Mat::Identity(n, n) * (n == 1 ? 1e7 : 1e3);
    check_differential(d, /*propto=*/true, /*active_flag=*/true, true, true,
                       1.0, "stiff_C0_vecV_n" + std::to_string(n),
                       n == 1 ? 1e-11 : 1e-8);
  }

  // Semidefinite W=0 and C0=0 (with SPD V so Q remains SPD).
  for (bool v_matrix : {true, false}) {
    const DlmInputs d1 =
        make_random_inputs(3, 5, 3, v_matrix, 9001, true, false);
    check_differential(d1, false, false, true, true, 1.0,
                       v_matrix ? "psd_W0_matV" : "psd_W0_vecV");
    const DlmInputs d2 =
        make_random_inputs(3, 5, 3, v_matrix, 9002, false, true);
    check_differential(d2, false, false, true, true, 1.0,
                       v_matrix ? "psd_C0_0_matV" : "psd_C0_0_vecV");
    const DlmInputs d3 =
        make_random_inputs(1, 5, 1, v_matrix, 9003, true, true);
    check_differential(
        d3, false, false, true, true, 1.0,
        v_matrix ? "psd_W0_C0_0_1x1_matV" : "psd_W0_C0_0_1x1_vecV");
  }

  // Non-finite out_adj (NaN and +Inf) against Stan Math's tape.
  for (bool v_matrix : {true, false}) {
    const DlmInputs d = make_random_inputs(2, 3, 2, v_matrix, 7777);
    check_differential(d, false, false, true, true,
                       std::numeric_limits<double>::quiet_NaN(),
                       v_matrix ? "nan_adj_matV" : "nan_adj_vecV");
    check_differential(d, false, false, true, true,
                       std::numeric_limits<double>::infinity(),
                       v_matrix ? "inf_adj_matV" : "inf_adj_vecV");
  }

  // Without scratch the forward stashes nothing, so the backward replays it.
  // Every specialized shape, matrix and vector V, finite and NaN seeds.
  {
    struct NoScratch {
      int r, T, n;
    };
    for (const NoScratch s :
         {NoScratch{1, 4, 1}, NoScratch{1, 4, 2}, NoScratch{2, 3, 2},
          NoScratch{3, 3, 3}, NoScratch{2, 4, 3}, NoScratch{3, 2, 1}}) {
      for (bool v_matrix : {true, false}) {
        const DlmInputs d =
            make_random_inputs(s.r, s.T, s.n, v_matrix, 7100 + s.r * 10 + s.n);
        const std::string tag = "no_scratch r" + std::to_string(s.r) + "n" +
                                std::to_string(s.n) +
                                (v_matrix ? "_matV" : "_vecV");
        check_differential(d, false, false, true, true, -0.6, tag, 1e-11, true);
        check_differential(d, true, true, true, true, 1.0, tag + "_propto",
                           1e-11, true);
        check_differential(d, false, false, true, true,
                           std::numeric_limits<double>::quiet_NaN(),
                           tag + "_nan_adj", 1e-11, true);
      }
    }
  }

  // Vector V where Q0 > 0 at i=0, then C collapses to 0 so Q=0 at i=1
  // (non-finite lp triggers backward fallback and must match Stan Math).
  {
    DlmInputs d;
    d.r = 1;
    d.T = 2;
    d.n = 1;
    d.v_matrix = false;
    d.y = Mat(1, 2);
    d.y << 0.5, -0.3;
    d.F = Mat::Ones(1, 1);
    d.G = Mat::Ones(1, 1);
    d.V_vec = Vec::Zero(1);
    d.W = Mat::Zero(1, 1);
    d.m0 = Vec::Zero(1);
    d.C0 = Mat::Ones(1, 1);
    check_differential(d, false, false, true, true, 1.0, "vecV_Q1_zero");
  }

  // Finite-difference verification of symmetric W and C0 off-diagonal
  // derivatives for vector V with n >= 2.
  {
    const DlmInputs base = make_random_inputs(3, 5, 3, false, 8888);
    const std::vector<double> packed = base.pack();
    const std::vector<double> y_buf(base.y.data(),
                                    base.y.data() + base.y.size());
    std::vector<double> packed_adj(packed.size(), 0.0);
    double out = 0.0;
    int idata[4] = {base.r, base.T, base.n, 0};
    using namespace stanli;
    const Kernel* k = find_kernel(OP_GAUSSIAN_DLM_OBS_LPDF);
    KernelShape op;
    op.opcode = OP_GAUSSIAN_DLM_OBS_LPDF;
    op.variant = 0;
    op.n_in = 2;
    op.idata = idata;
    op.n_idata = 4;
    std::vector<double> scratch(static_cast<size_t>(k->scratch_size(op)), 0.0);

    auto eval_lp = [&](const DlmInputs& x) {
      std::vector<double> xp = x.pack();
      double lp = 0.0;
      EvalState es;
      es.values_only = true;
      KernelCtx c;
      c.n_in = 2;
      c.in[0] = {const_cast<double*>(y_buf.data()),
                 static_cast<int64_t>(y_buf.size())};
      c.in[1] = {xp.data(), static_cast<int64_t>(xp.size())};
      c.out = {&lp, 1};
      c.idata = idata;
      c.n_idata = 4;
      c.eval_state = &es;
      k->forward(c);
      return lp;
    };

    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.in[0] = {const_cast<double*>(y_buf.data()),
                 static_cast<int64_t>(y_buf.size())};
    ctx.in[1] = {const_cast<double*>(packed.data()),
                 static_cast<int64_t>(packed.size())};
    ctx.out = {&out, 1};
    ctx.scratch = scratch.data();
    ctx.idata = idata;
    ctx.n_idata = 4;
    ctx.in_adj[1] = {packed_adj.data(), static_cast<int64_t>(packed.size())};
    ctx.out_adj = 1.0;
    k->forward(ctx);
    k->backward(ctx);

    const double eps = 1e-6;
    const int off_W = base.n * base.r + base.n * base.n + base.r;
    const int off_C0 = off_W + base.n * base.n + base.n;
    for (int col = 0; col < base.n; ++col) {
      for (int row = col + 1; row < base.n; ++row) {
        DlmInputs wp = base, wm = base;
        wp.W(row, col) += eps;
        wp.W(col, row) += eps;
        wm.W(row, col) -= eps;
        wm.W(col, row) -= eps;
        const double fd_w = (eval_lp(wp) - eval_lp(wm)) / (2.0 * eps);
        const double ad_w =
            packed_adj[static_cast<size_t>(off_W + col * base.n + row)] +
            packed_adj[static_cast<size_t>(off_W + row * base.n + col)];
        check_close("fd_vecV_W_sym", ad_w, fd_w, 1e-7);

        DlmInputs cp = base, cm = base;
        cp.C0(row, col) += eps;
        cp.C0(col, row) += eps;
        cm.C0(row, col) -= eps;
        cm.C0(col, row) -= eps;
        const double fd_c = (eval_lp(cp) - eval_lp(cm)) / (2.0 * eps);
        const double ad_c =
            packed_adj[static_cast<size_t>(off_C0 + col * base.n + row)] +
            packed_adj[static_cast<size_t>(off_C0 + row * base.n + col)];
        check_close("fd_vecV_C0_sym", ad_c, fd_c, 1e-7);
      }
    }
  }
}

template <typename Exc, typename Fn>
void expect_throws(const std::string& label, Fn&& fn) {
  try {
    fn();
    ++failures;
    std::printf("FAIL %s: expected exception, none thrown\n", label.c_str());
  } catch (const Exc&) {
  } catch (const std::exception& e) {
    ++failures;
    std::printf("FAIL %s: wrong exception type: %s\n", label.c_str(), e.what());
  }
}

void run_fwd_only(const DlmInputs& d, bool propto = false,
                  bool active_flag = true) {
  using namespace stanli;
  const Kernel* k = find_kernel(OP_GAUSSIAN_DLM_OBS_LPDF);
  std::vector<double> y_buf(d.y.data(), d.y.data() + d.y.size());
  std::vector<double> packed = d.pack();
  double out = 0.0;
  int idata[4] = {d.r, d.T, d.n, d.v_matrix ? 1 : 0};
  const uint8_t variant = static_cast<uint8_t>(
      (propto ? 1u : 0u) | (propto && active_flag ? kMatrixActiveForward : 0u));
  KernelShape op;
  op.opcode = OP_GAUSSIAN_DLM_OBS_LPDF;
  op.variant = variant;
  op.n_in = 2;
  op.idata = idata;
  op.n_idata = 4;
  const int64_t need = k->scratch_size ? k->scratch_size(op) : 0;
  std::vector<double> scratch(static_cast<size_t>(need), 0.0);

  KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] = {y_buf.empty() ? nullptr : y_buf.data(),
               static_cast<int64_t>(y_buf.size())};
  ctx.in[1] = {packed.empty() ? nullptr : packed.data(),
               static_cast<int64_t>(packed.size())};
  ctx.out = {&out, 1};
  ctx.variant = variant;
  ctx.scratch = scratch.empty() ? nullptr : scratch.data();
  ctx.idata = idata;
  ctx.n_idata = 4;
  k->forward(ctx);
}

void test_zero_len_and_errors() {
  using namespace stanli;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // T = 0 valid inputs -> returns 0.0 for both matrix V and vector V,
  // and still validates domain errors on V/W/C0/m0.
  for (bool v_matrix : {true, false}) {
    const DlmInputs d = make_random_inputs(2, 0, 2, v_matrix, 3001);
    check_differential(d, false, false, true, true, 1.0,
                       v_matrix ? "T0_matV" : "T0_vecV");

    DlmInputs bad = d;
    bad.m0(0) = nan;
    expect_throws<std::domain_error>(
        v_matrix ? "T0_nan_m0_matV" : "T0_nan_m0_vecV",
        [&] { run_fwd_only(bad); });
  }

  // r = 0, T = 3, n = 2:
  // - vector V: valid and returns 0.0 (matches Stan Math).
  // - matrix V: check_pos_semidefinite("V") rejects 0x0 with invalid_argument.
  {
    const DlmInputs dv = make_random_inputs(0, 3, 2, false, 3002);
    check_differential(dv, false, false, true, true, 1.0, "r0_vecV");

    const DlmInputs dm = make_random_inputs(0, 3, 2, true, 3003);
    expect_throws<std::invalid_argument>("r0_matV", [&] { run_fwd_only(dm); });
  }

  // n = 0, r = 2, T = 3: check_pos_semidefinite("W") rejects 0x0.
  for (bool v_matrix : {true, false}) {
    const DlmInputs d = make_random_inputs(2, 3, 0, v_matrix, 3004);
    expect_throws<std::invalid_argument>(v_matrix ? "n0_matV" : "n0_vecV",
                                         [&] { run_fwd_only(d); });
  }

  // NaN / +/-Inf in every argument.
  for (bool v_matrix : {true, false}) {
    for (double bad_val : {nan, inf, -inf}) {
      const DlmInputs base = make_random_inputs(2, 3, 2, v_matrix, 4001);
      auto check_bad = [&](const char* name, auto mutate) {
        DlmInputs copy = base;
        mutate(copy);
        expect_throws<std::domain_error>(
            std::string(name) + (v_matrix ? "_matV" : "_vecV"),
            [&] { run_fwd_only(copy); });
      };
      check_bad("y_bad", [&](DlmInputs& x) { x.y(0, 1) = bad_val; });
      check_bad("F_bad", [&](DlmInputs& x) { x.F(1, 0) = bad_val; });
      check_bad("G_bad", [&](DlmInputs& x) { x.G(0, 1) = bad_val; });
      check_bad("V_bad", [&](DlmInputs& x) {
        if (x.v_matrix)
          x.V_mat(0, 0) = bad_val;
        else
          x.V_vec(0) = bad_val;
      });
      check_bad("W_bad", [&](DlmInputs& x) { x.W(0, 0) = bad_val; });
      check_bad("m0_bad", [&](DlmInputs& x) { x.m0(1) = bad_val; });
      check_bad("C0_bad", [&](DlmInputs& x) { x.C0(1, 1) = bad_val; });
    }
  }

  // Non-symmetric and negative-definite V, W, C0 across sizes 1, 2, 3, 4.
  for (int sz : {1, 2, 3, 4}) {
    const DlmInputs base = make_random_inputs(sz, 3, sz, true, 5000 + sz);
    {
      DlmInputs d = base;
      d.V_mat(0, 0) = -1.0;
      expect_throws<std::domain_error>("neg_V_sz" + std::to_string(sz),
                                       [&] { run_fwd_only(d); });
    }
    {
      DlmInputs d = base;
      d.W(0, 0) = -1.0;
      expect_throws<std::domain_error>("neg_W_sz" + std::to_string(sz),
                                       [&] { run_fwd_only(d); });
    }
    {
      DlmInputs d = base;
      d.C0(0, 0) = -1.0;
      expect_throws<std::domain_error>("neg_C0_sz" + std::to_string(sz),
                                       [&] { run_fwd_only(d); });
    }
    if (sz >= 2) {
      DlmInputs d = base;
      d.V_mat(0, 1) += 0.1;
      expect_throws<std::domain_error>("asym_V_sz" + std::to_string(sz),
                                       [&] { run_fwd_only(d); });
      DlmInputs d2 = base;
      d2.W(0, 1) += 0.1;
      expect_throws<std::domain_error>("asym_W_sz" + std::to_string(sz),
                                       [&] { run_fwd_only(d2); });
      DlmInputs d3 = base;
      d3.C0(0, 1) += 0.1;
      expect_throws<std::domain_error>("asym_C0_sz" + std::to_string(sz),
                                       [&] { run_fwd_only(d3); });
    }
  }

  // Negative vector V.
  {
    DlmInputs d = make_random_inputs(3, 4, 2, false, 5100);
    d.V_vec(2) = -0.01;
    expect_throws<std::domain_error>("neg_vec_V", [&] { run_fwd_only(d); });
  }

  // Zero Q0 (V=0, W=0, C0=0) must throw domain_error for both matrix & vec V,
  // with exact error message parity against Stan Math's
  // inverse_spd/check_positive.
  for (bool v_matrix : {true, false}) {
    for (int sz : {1, 2, 3}) {
      DlmInputs d = make_random_inputs(sz, 3, sz, v_matrix, 5200 + sz,
                                       /*zero_w=*/true, /*zero_c0=*/true);
      if (v_matrix)
        d.V_mat.setZero();
      else
        d.V_vec.setZero();
      std::string got_msg;
      try {
        run_fwd_only(d);
        ++failures;
        std::printf("FAIL zero_Q0_%s_%d: expected domain_error\n",
                    v_matrix ? "matV" : "vecV", sz);
      } catch (const std::domain_error& e) {
        got_msg = e.what();
      }
      std::string want_msg;
      try {
        if (v_matrix) {
          (void)stan::math::gaussian_dlm_obs_lpdf<false>(d.y, d.F, d.G, d.V_mat,
                                                         d.W, d.m0, d.C0);
        } else {
          (void)stan::math::gaussian_dlm_obs_lpdf<false>(d.y, d.F, d.G, d.V_vec,
                                                         d.W, d.m0, d.C0);
        }
      } catch (const std::domain_error& e) {
        want_msg = e.what();
      }
      if (got_msg != want_msg) {
        ++failures;
        std::printf("FAIL zero_Q0_%s_%d msg: got '%s' != want '%s'\n",
                    v_matrix ? "matV" : "vecV", sz, got_msg.c_str(),
                    want_msg.c_str());
      }
    }
  }

  // Mismatched sizes / malformed context.
  {
    const Kernel* k = find_kernel(OP_GAUSSIAN_DLM_OBS_LPDF);
    double buf[16] = {};
    double out = 0.0;
    int idata[4] = {2, 3, 2, 1};
    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.in[0] = {buf, 5};  // expected 2 * 3 = 6
    ctx.in[1] = {buf, 16};
    ctx.out = {&out, 1};
    ctx.idata = idata;
    ctx.n_idata = 4;
    expect_throws<std::invalid_argument>("mismatched_y_len",
                                         [&] { k->forward(ctx); });

    ctx.in[0].len = 6;
    ctx.in[1].len = 10;  // expected 4+4+4+4+2+4 = 22
    expect_throws<std::invalid_argument>("mismatched_packed_len",
                                         [&] { k->forward(ctx); });

    int neg_idata[4] = {-1, 3, 2, 1};
    ctx.idata = neg_idata;
    expect_throws<std::invalid_argument>("negative_dim",
                                         [&] { k->forward(ctx); });
  }
}

void test_executor_reuse_and_threads() {
  using namespace stanli;

  // Verify derivative_mechanism metadata.
  const Kernel* k = find_kernel(OP_GAUSSIAN_DLM_OBS_LPDF);
  if (!k || std::string(k->derivative_mechanism) != "closed form") {
    ++failures;
    std::printf("FAIL derivative_mechanism: got %s want 'closed form'\n",
                k ? k->derivative_mechanism : "(null)");
  }

  for (bool v_matrix : {true, false}) {
    const int r = 3, T = 25, n = v_matrix ? 3 : 1;
    const DlmInputs d0 = make_random_inputs(r, T, n, v_matrix, 6001);
    const std::vector<double> packed0 = d0.pack();

    OpList g;
    const int y_slot = g.add_slot(r * T, true);
    const int p_slot = g.add_slot(static_cast<int64_t>(packed0.size()), true);
    const int out_slot = g.add_slot(1, false);
    g.add_op(OP_GAUSSIAN_DLM_OBS_LPDF, {y_slot, p_slot}, out_slot,
             {r, T, n, v_matrix ? 1 : 0});
    g.ops.back().variant = static_cast<uint8_t>(1u | kMatrixActiveForward);
    g.result_slot = out_slot;

    // Both inputs are parameters, so the list has no data to fill.
    Executor ex(lower_oplist(g, {}));
    const size_t n_params = static_cast<size_t>(r * T + packed0.size());

    // Multi-call reuse with varying inputs + interleaved forward_value_only.
    for (int iter = 0; iter < 5; ++iter) {
      const DlmInputs d = make_random_inputs(r, T, n, v_matrix, 6100 + iter);
      const std::vector<double> p = d.pack();
      std::copy(d.y.data(), d.y.data() + d.y.size(), ex.params_data());
      std::copy(p.begin(), p.end(), ex.params_data() + d.y.size());

      std::vector<double> grad(n_params, 0.0);
      const double lp = ex.gradient(grad.data());
      const double lp_vo = ex.forward_value_only();
      expect_eq("executor reuse values_only", lp_vo, lp);

      const OracleResult oracle = run_stan_oracle(d, /*propto=*/true, 1.0);
      check_close("executor reuse lp", lp, oracle.lp, 1e-12);
      for (size_t i = 0; i < oracle.y_adj.size(); ++i)
        check_close("executor reuse y_grad", grad[i], oracle.y_adj[i], 1e-11);
      for (size_t i = 0; i < oracle.packed_adj.size(); ++i)
        check_close("executor reuse p_grad", grad[oracle.y_adj.size() + i],
                    oracle.packed_adj[i], 1e-11);
    }

    // Thread safety across copied executors running concurrently.
    constexpr int kThreads = 4;
    std::vector<DlmInputs> thread_inputs;
    std::vector<OracleResult> thread_oracles;
    for (int th = 0; th < kThreads; ++th) {
      thread_inputs.push_back(
          make_random_inputs(r, T, n, v_matrix, 7000 + th * 17));
      thread_oracles.push_back(
          run_stan_oracle(thread_inputs.back(), /*propto=*/true, 1.0));
    }

    std::vector<double> thread_lps(kThreads, 0.0);
    std::vector<std::vector<double>> thread_grads(
        kThreads, std::vector<double>(n_params, 0.0));
    std::vector<std::thread> workers;
    for (int th = 0; th < kThreads; ++th) {
      workers.emplace_back([&, th]() {
        Executor local(ex);
        const DlmInputs& d = thread_inputs[static_cast<size_t>(th)];
        const std::vector<double> p = d.pack();
        for (int rep = 0; rep < 3; ++rep) {
          std::copy(d.y.data(), d.y.data() + d.y.size(), local.params_data());
          std::copy(p.begin(), p.end(), local.params_data() + d.y.size());
          thread_lps[static_cast<size_t>(th)] =
              local.gradient(thread_grads[static_cast<size_t>(th)].data());
        }
      });
    }
    for (auto& w : workers) w.join();

    for (int th = 0; th < kThreads; ++th) {
      const OracleResult& oracle = thread_oracles[static_cast<size_t>(th)];
      check_close("parallel lp", thread_lps[static_cast<size_t>(th)], oracle.lp,
                  1e-12);
      const auto& grad = thread_grads[static_cast<size_t>(th)];
      for (size_t i = 0; i < oracle.y_adj.size(); ++i)
        check_close("parallel y_grad", grad[i], oracle.y_adj[i], 1e-11);
      for (size_t i = 0; i < oracle.packed_adj.size(); ++i)
        check_close("parallel p_grad", grad[oracle.y_adj.size() + i],
                    oracle.packed_adj[i], 1e-11);
    }
  }
}

void test_program_call_var_replay() {
  using namespace stanli;
  const Kernel* k = find_kernel(OP_GAUSSIAN_DLM_OBS_LPDF);
  for (bool v_matrix : {true, false}) {
    const DlmInputs d = make_random_inputs(2, 6, 2, v_matrix, 8001);
    const std::vector<double> packed = d.pack();
    const int32_t y_len = static_cast<int32_t>(d.y.size());
    const int32_t p_len = static_cast<int32_t>(packed.size());

    KernelCall call;
    call.opcode = OP_GAUSSIAN_DLM_OBS_LPDF;
    call.variant = 0;
    call.n_in = 2;
    call.in[0] = 0;
    call.in_len[0] = y_len;
    call.in[1] = y_len;
    call.in_len[1] = p_len;
    call.out = y_len + p_len;
    call.out_len = 1;
    call.idata = {d.r, d.T, d.n, d.v_matrix ? 1 : 0};
    if (!bind_call(call)) {
      ++failures;
      std::printf("FAIL bind_call failed\n");
      return;
    }
    call.scratch_len = static_cast<int32_t>(
        k->scratch_size ? k->scratch_size(call_shape(call)) : 0);
    call.scratch = call.out + 1;
    const size_t n_regs = static_cast<size_t>(call.scratch + call.scratch_len);

    // Double path (run_call)
    std::vector<double> regs_d(n_regs, 0.0);
    std::copy(d.y.data(), d.y.data() + y_len, regs_d.begin());
    std::copy(packed.begin(), packed.end(), regs_d.begin() + y_len);
    run_call(call, regs_d.data());

    const OracleResult oracle = run_stan_oracle(d, /*propto=*/false, 1.0);
    check_close("run_call lp", regs_d[static_cast<size_t>(call.out)], oracle.lp,
                1e-12);
  }
}

void test_ill_conditioned_3x3_fallback() {
  using namespace stanli;
  DlmInputs d;
  d.r = 3;
  d.T = 1;
  d.n = 3;
  d.v_matrix = true;
  d.y = Mat::Zero(3, 1);
  d.y(0, 0) = 1.0;
  d.F = Mat::Zero(3, 3);
  d.G = Mat::Zero(3, 3);
  d.W = Mat::Zero(3, 3);
  d.m0 = Vec::Zero(3);
  d.C0 = Mat::Zero(3, 3);
  d.V_mat = Mat::Zero(3, 3);
  d.V_mat << 3.0, 5.0, 0.0, 5.0, 8.3333334175000005, 0.0, 0.0, 0.0, 1.0;
  const std::vector<double> packed = d.pack();

  OpList g;
  const int y_slot = g.add_slot(static_cast<int64_t>(d.y.size()), true);
  const int p_slot = g.add_slot(static_cast<int64_t>(packed.size()), true);
  const int out_slot = g.add_slot(1, false);
  g.add_op(OP_GAUSSIAN_DLM_OBS_LPDF, {y_slot, p_slot}, out_slot, {3, 1, 3, 1});
  g.result_slot = out_slot;

  Executor ex(lower_oplist(g, {}));
  std::copy(d.y.data(), d.y.data() + d.y.size(), ex.params_data());
  std::copy(packed.begin(), packed.end(), ex.params_data() + d.y.size());
  std::vector<double> grad(static_cast<size_t>(d.y.size() + packed.size()),
                           0.0);
  const double lp = ex.gradient(grad.data());
  const OracleResult oracle = run_stan_oracle(d, /*propto=*/false, 1.0);
  check_close("ill_cond_3x3 lp", lp, oracle.lp, 1e-11);
  for (size_t i = 0; i < oracle.y_adj.size(); ++i)
    check_close("ill_cond_3x3 y_grad", grad[i], oracle.y_adj[i], 1e-11);
  for (size_t i = 0; i < oracle.packed_adj.size(); ++i)
    check_close("ill_cond_3x3 p_grad", grad[oracle.y_adj.size() + i],
                oracle.packed_adj[i], 1e-11);
}

}  // namespace

int main() {
  test_differential_grid();
  test_zero_len_and_errors();
  test_executor_reuse_and_threads();
  test_program_call_var_replay();
  test_ill_conditioned_3x3_fallback();
  std::printf(
      "test_dlm_obs: %d adjoints take seed times gradient where "
      "Stan Math's tape gives NaN\n",
      g_seed_nan_excused);
  return finish("test_dlm_obs");
}
