// The accelerated dense kernels (STANLI_ACCELERATE): threshold-gated BLAS and
// LAPACK dispatch inside the six canonical dense kernels, and how close they
// come to the plain Eigen/Stan Math paths they replace.
//
//  * Below an operation's threshold the canonical kernel runs its plain path
//    with zero BLAS/LAPACK calls, so its results are bitwise those of a build
//    without the option. At the threshold it dispatches to Accelerate.
//  * Above the threshold the accelerated paths agree with the plain paths
//    (selected via STANLI_NO_ACCELERATE=1) to rounding. The Cholesky adjoint is
//    also checked against central finite differences of the factor, which
//    neither path shares.
//
// In a build without the option accelerated_kernels_active() is false and
// blas::prefers_direct_normal_glm() is false.
//
// Argument: the MIR of tests/accelerate/dense_model.stan.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <Eigen/Dense>

#ifdef __APPLE__
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace {

using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;

#ifdef STANLI_ACCELERATE
struct NoAccelerateScope {
  NoAccelerateScope() { test_setenv("STANLI_NO_ACCELERATE", "1"); }
  ~NoAccelerateScope() { test_unsetenv("STANLI_NO_ACCELERATE"); }
  NoAccelerateScope(const NoAccelerateScope&) = delete;
  NoAccelerateScope& operator=(const NoAccelerateScope&) = delete;
};

// The largest difference relative to the largest magnitude of `want`.
// Any unexpected non-finite entry fails the tolerance check.
double scaled_error(const double* got, const double* want, int64_t len) {
  double worst = 0, scale = 0;
  for (int64_t i = 0; i < len; ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(want[i]))
      return std::numeric_limits<double>::infinity();
    scale = std::max(scale, std::abs(want[i]));
  }
  for (int64_t i = 0; i < len; ++i)
    worst = std::max(worst, std::abs(got[i] - want[i]));
  return scale > 0 ? worst / scale : worst;
}

Mat spd(int64_t n) {
  Mat m(n, n);
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j < n; ++j)
      m(i, j) = std::sin(0.13 * double(i + 1) * double(j + 2));
  Mat a = (m * m.transpose()).eval() / double(n);
  a.diagonal().array() += 1.0;
  return a;
}

Mat seed(int64_t r, int64_t c, double phase) {
  Mat s(r, c);
  for (int64_t i = 0; i < r; ++i)
    for (int64_t j = 0; j < c; ++j)
      s(i, j) = std::cos(phase + 0.21 * double(i + 2) * double(j + 1));
  return s;
}

bool registered(const stanli::Kernel* k, uint16_t opcode) {
  expect_true(
      std::string("kernel registered for ") + stanli::opcode_name(opcode),
      k != nullptr && k->forward != nullptr);
  return k != nullptr && k->forward != nullptr;
}

struct Run {
  Mat out, adj0, adj1;
  uint64_t calls = 0;
};

Run run_gemm(const Mat& a, const Mat& b) {
  using namespace stanli;
  const int dims[] = {(int)a.rows(), (int)a.cols(), (int)b.cols()};
  Run r;
  r.out = Mat::Zero(a.rows(), b.cols());
  r.adj0 = Mat::Constant(a.rows(), a.cols(), 0.25);
  r.adj1 = Mat::Constant(b.rows(), b.cols(), -0.5);
  Mat dO = seed(a.rows(), b.cols(), 0.3);
  KernelCtx ctx;
  ctx.n_in = 2;
  ctx.idata = dims;
  ctx.n_idata = 3;
  ctx.in[0] = {const_cast<double*>(a.data()), a.size()};
  ctx.in[1] = {const_cast<double*>(b.data()), b.size()};
  ctx.out = {r.out.data(), r.out.size()};
  ctx.in_adj[0] = {r.adj0.data(), r.adj0.size()};
  ctx.in_adj[1] = {r.adj1.data(), r.adj1.size()};
  ctx.out_adj_vec = {dO.data(), dO.size()};
  const Kernel* k = find_kernel(OP_GEMM);
  if (!registered(k, OP_GEMM)) return r;
  const uint64_t before = blas::call_count();
  k->forward(ctx);
  k->backward(ctx);
  r.calls = blas::call_count() - before;
  return r;
}

Run run_matvec(const Mat& x, const Vec& b) {
  using namespace stanli;
  const int dims[] = {(int)x.rows(), (int)x.cols()};
  Run r;
  r.out = Mat::Zero(x.rows(), 1);
  r.adj1 = Mat::Constant(b.size(), 1, 0.5);
  Mat dO = seed(x.rows(), 1, 0.7);
  KernelCtx ctx;
  ctx.n_in = 2;
  ctx.idata = dims;
  ctx.n_idata = 2;
  ctx.in[0] = {const_cast<double*>(x.data()), x.size()};
  ctx.in[1] = {const_cast<double*>(b.data()), b.size()};
  ctx.out = {r.out.data(), r.out.size()};
  ctx.in_adj[0] = {nullptr, x.size()};
  ctx.in_adj[1] = {r.adj1.data(), r.adj1.size()};
  ctx.out_adj_vec = {dO.data(), dO.size()};
  const Kernel* k = find_kernel(OP_MATVEC);
  if (!registered(k, OP_MATVEC)) return r;
  const uint64_t before = blas::call_count();
  k->forward(ctx);
  k->backward(ctx);
  r.calls = blas::call_count() - before;
  return r;
}

Run run_cholesky(const Mat& a, const Mat& seed_adj) {
  using namespace stanli;
  const int64_t n = a.rows();
  const int dims[] = {(int)n};
  Run r;
  r.out = Mat::Zero(n, n);
  r.adj0 = Mat::Constant(n, n, 0.125);
  std::vector<double> scratch((size_t)(n * n));
  KernelCtx ctx;
  ctx.n_in = 1;
  ctx.idata = dims;
  ctx.n_idata = 1;
  ctx.in[0] = {const_cast<double*>(a.data()), n * n};
  ctx.in_adj[0] = {r.adj0.data(), n * n};
  ctx.out = {r.out.data(), n * n};
  ctx.out_adj_vec = {const_cast<double*>(seed_adj.data()), n * n};
  ctx.scratch = scratch.data();
  const Kernel* k = find_kernel(OP_CHOLESKY);
  if (!registered(k, OP_CHOLESKY)) return r;
  const uint64_t before = blas::call_count();
  k->forward(ctx);
  k->backward(ctx);
  r.calls = blas::call_count() - before;
  return r;
}

// multi_normal_cholesky with the given variant (default 0x84: propto, only L
// active, the shape of a Gaussian process likelihood).
Run run_mnc(const Vec& y, const Vec& mu, const Mat& L, double* lp,
            uint8_t variant = 0x84) {
  using namespace stanli;
  const int64_t n = y.size();
  // The vector layout: width, one y, one mu, no arrays.
  const int dims[] = {(int)n, 1, 1, 0};
  Run r;
  r.adj0 = Mat::Constant(n, n, 0.25);
  const Kernel* k = find_kernel(OP_MULTI_NORMAL_CHOL_LPDF);
  if (!registered(k, OP_MULTI_NORMAL_CHOL_LPDF)) return r;
  KernelShape op;
  op.in_len[0] = n;
  op.in_len[1] = n;
  op.in_len[2] = n * n;
  op.out_len = 1;
  op.opcode = OP_MULTI_NORMAL_CHOL_LPDF;
  op.variant = variant;
  op.n_in = 3;
  op.idata = dims;
  op.n_idata = 4;
  std::vector<double> scratch(
      (size_t)std::max<int64_t>(1, k->scratch_size(op)));
  double out = 0;
  Vec dy = Vec::Zero(n), dmu = Vec::Zero(n);
  KernelCtx ctx;
  ctx.n_in = 3;
  ctx.idata = dims;
  ctx.n_idata = 4;
  ctx.variant = variant;
  ctx.in[0] = {const_cast<double*>(y.data()), n};
  ctx.in[1] = {const_cast<double*>(mu.data()), n};
  ctx.in[2] = {const_cast<double*>(L.data()), n * n};
  ctx.in_adj[0] = {(variant & 1) ? dy.data() : nullptr, n};
  ctx.in_adj[1] = {(variant & 2) ? dmu.data() : nullptr, n};
  ctx.in_adj[2] = {(variant & 4) ? r.adj0.data() : nullptr, n * n};
  ctx.out = {&out, 1};
  ctx.out_adj = 1.0;
  ctx.scratch = scratch.data();
  const uint64_t before = blas::call_count();
  k->forward(ctx);
  k->backward(ctx);
  r.calls = blas::call_count() - before;
  *lp = out;
  return r;
}

// multi_normal(y | mu, Sigma) for one vector, with the activity in
// `variant`. Returns the log density and fills the three partials (the
// backward with out_adj 1), or reports the exception's message.
struct MnRun {
  double lp = 0;
  Vec dy, dmu;
  Mat dsigma;
  std::string error;
  uint64_t calls = 0;
};
MnRun run_mn(const Vec& y, const Vec& mu, const Mat& sigma, uint8_t variant) {
  using namespace stanli;
  const int64_t n = y.size();
  const int dims[] = {(int)n, 1, 1, 0};
  MnRun r;
  r.dy = Vec::Zero(n);
  r.dmu = Vec::Zero(n);
  r.dsigma = Mat::Zero(n, n);
  std::vector<double> scratch((size_t)(2 * n + n * n));
  double out = 0;
  KernelCtx ctx;
  ctx.n_in = 3;
  ctx.idata = dims;
  ctx.n_idata = 4;
  ctx.variant = variant;
  ctx.in[0] = {const_cast<double*>(y.data()), n};
  ctx.in[1] = {const_cast<double*>(mu.data()), n};
  ctx.in[2] = {const_cast<double*>(sigma.data()), n * n};
  ctx.in_adj[0] = {(variant & 1) ? r.dy.data() : nullptr, n};
  ctx.in_adj[1] = {(variant & 2) ? r.dmu.data() : nullptr, n};
  ctx.in_adj[2] = {(variant & 4) ? r.dsigma.data() : nullptr, n * n};
  ctx.out = {&out, 1};
  ctx.out_adj = 1.0;
  ctx.scratch = scratch.data();
  const Kernel* k = find_kernel(OP_MULTI_NORMAL_LPDF);
  if (!registered(k, OP_MULTI_NORMAL_LPDF)) return r;
  const uint64_t before = blas::call_count();
  try {
    k->forward(ctx);
    k->backward(ctx);
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  r.calls = blas::call_count() - before;
  r.lp = out;
  return r;
}

// normal_id_glm(y | X, alpha, beta, sigma) with data y and X: the log
// density and the partials of alpha, beta and sigma, or the error. A y of
// length 1 is a scalar.
struct GlmRun {
  double lp = 0;
  Vec dalpha, dbeta, dsigma;
  std::string error;
  uint64_t calls = 0;
};
GlmRun run_glm(const Vec& y, const Mat& x, const Vec& alpha, const Vec& beta,
               const Vec& sigma, uint8_t variant) {
  using namespace stanli;
  const int64_t rows = x.rows(), cols = x.cols();
  const int dims[] = {(int)rows, (int)cols, 0};
  GlmRun r;
  r.dalpha = Vec::Zero(alpha.size());
  r.dbeta = Vec::Zero(cols);
  r.dsigma = Vec::Zero(sigma.size());
  Vec dy = Vec::Zero(y.size());
  Mat dx = Mat::Zero(rows, cols);
  std::vector<double> scratch(
      (size_t)(y.size() + rows * cols + alpha.size() + cols + sigma.size()));
  double out = 0;
  KernelCtx ctx;
  ctx.n_in = 5;
  ctx.idata = dims;
  ctx.n_idata = 3;
  ctx.variant = variant;
  ctx.in[0] = {const_cast<double*>(y.data()), y.size()};
  ctx.in[1] = {const_cast<double*>(x.data()), rows * cols};
  ctx.in[2] = {const_cast<double*>(alpha.data()), alpha.size()};
  ctx.in[3] = {const_cast<double*>(beta.data()), cols};
  ctx.in[4] = {const_cast<double*>(sigma.data()), sigma.size()};
  ctx.in_adj[0] = {(variant & 1) ? dy.data() : nullptr, y.size()};
  ctx.in_adj[1] = {(variant & 2) ? dx.data() : nullptr, rows * cols};
  ctx.in_adj[2] = {(variant & 4) ? r.dalpha.data() : nullptr, alpha.size()};
  ctx.in_adj[3] = {(variant & 8) ? r.dbeta.data() : nullptr, cols};
  ctx.in_adj[4] = {(variant & 16) ? r.dsigma.data() : nullptr, sigma.size()};
  ctx.out = {&out, 1};
  ctx.out_adj = 1.0;
  ctx.scratch = scratch.data();
  const Kernel* k = find_kernel(OP_NORMAL_ID_GLM_LPDF);
  if (!registered(k, OP_NORMAL_ID_GLM_LPDF)) return r;
  const uint64_t before = blas::call_count();
  try {
    k->forward(ctx);
    k->backward(ctx);
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  r.calls = blas::call_count() - before;
  r.lp = out;
  return r;
}

void check_close(const std::string& what, const Mat& got, const Mat& want,
                 double tolerance) {
  const double e = scaled_error(got.data(), want.data(), got.size());
  std::printf("%-44s scaled error %.2e\n", what.c_str(), e);
  expect_true(what + " within " + std::to_string(tolerance), e <= tolerance);
}
#endif

void prefers_direct_normal_glm_policy() {
  using namespace stanli;
#ifdef STANLI_ACCELERATE
  const blas::Thresholds& t = blas::thresholds();
  const int64_t gr = t.glm_min_rows, gc = t.glm_min_cols;
  const bool active = accelerated_kernels_active();
  expect_true(
      "prefers_direct_normal_glm at threshold",
      blas::prefers_direct_normal_glm(gr, gc, false, false, true) == active);
  expect_true("prefers_direct_normal_glm fewer rows",
              !blas::prefers_direct_normal_glm(gr - 1, gc, false, false, true));
  expect_true("prefers_direct_normal_glm fewer cols",
              !blas::prefers_direct_normal_glm(gr, gc - 1, false, false, true));
  expect_true("prefers_direct_normal_glm data beta",
              !blas::prefers_direct_normal_glm(gr, gc, false, false, false));
  expect_true("prefers_direct_normal_glm active X",
              !blas::prefers_direct_normal_glm(gr, gc, false, true, true));
  expect_true("prefers_direct_normal_glm active y",
              !blas::prefers_direct_normal_glm(gr, gc, true, false, true));
#else
  expect_true("prefers_direct_normal_glm false without STANLI_ACCELERATE",
              !blas::prefers_direct_normal_glm(8192, 64, false, false, true));
#endif
}

#ifdef STANLI_ACCELERATE
void thresholds_dispatch_blas() {
  using namespace stanli;
  if (!accelerated_kernels_active()) return;
  const blas::Thresholds& t = blas::thresholds();
  {
    const int64_t g = t.gemm_min_dim;
    expect_true("gemm below threshold makes no BLAS call",
                run_gemm(seed(g, g, 0.1), seed(g, g - 1, 0.2)).calls == 0);
    expect_true("gemm at threshold calls BLAS",
                run_gemm(seed(g, g, 0.1), seed(g, g, 0.2)).calls == 3);
  }
  {
    const int64_t vr = t.gemv_min_rows, vc = t.gemv_min_cols;
    expect_true(
        "matvec below threshold makes no BLAS call",
        run_matvec(seed(vr, vc - 1, 0.1), seed(vc - 1, 1, 0.2)).calls == 0);
    expect_true("matvec at threshold calls BLAS",
                run_matvec(seed(vr, vc, 0.1), seed(vc, 1, 0.2)).calls == 2);
  }
  {
    const int64_t c = t.cholesky_min_n;
    expect_true("cholesky below threshold makes no BLAS call",
                run_cholesky(spd(c - 1), seed(c - 1, c - 1, 0.5)).calls == 0);
    expect_true("cholesky at threshold calls LAPACK",
                run_cholesky(spd(c), seed(c, c, 0.5)).calls > 0);
  }
  {
    const int64_t m = t.tri_inverse_min_n;
    double lp = 0;
    expect_true("multi_normal_cholesky below threshold makes no BLAS call",
                run_mnc(seed(m - 1, 1, 0.2), seed(m - 1, 1, 1.7) * 0.1,
                        spd(m - 1).llt().matrixL(), &lp)
                        .calls == 0);
    const Mat L = spd(m).llt().matrixL();
    const Vec y = seed(m, 1, 0.2), mu = seed(m, 1, 1.7) * 0.1;
    expect_true("multi_normal_cholesky at threshold calls BLAS",
                run_mnc(y, mu, L, &lp, 0x84).calls == 3);
    // The BLAS path computes only the propto density with only L active.
    for (uint8_t variant :
         {uint8_t(0x04), uint8_t(0x00), uint8_t(0x81), uint8_t(0x82),
          uint8_t(0x85), uint8_t(0x86), uint8_t(0x87)})
      expect_true("multi_normal_cholesky variant " +
                      std::to_string(int(variant)) + " makes no BLAS call",
                  run_mnc(y, mu, L, &lp, variant).calls == 0);
  }
  {
    const int64_t v = t.mn_cov_min_n;
    expect_true(
        "multi_normal below threshold makes no BLAS call",
        run_mn(seed(v - 1, 1, 0.2), seed(v - 1, 1, 1.7) * 0.1, spd(v - 1), 0x86)
                .calls == 0);
    const Mat sigma = spd(v);
    const Vec y = seed(v, 1, 0.2), mu = seed(v, 1, 1.7) * 0.1;
    expect_true("multi_normal at threshold calls LAPACK",
                run_mn(y, mu, sigma, 0x86).calls == 4);
    expect_true("multi_normal with data covariance makes no BLAS call",
                run_mn(y, mu, sigma, 0x82).calls == 0);
    // Data-only propto (variant 0x80) must still validate PD before returning
    // 0.0.
    Mat bad = Mat::Zero(2, 2);
    bad(0, 0) = 1.0;
    bad(1, 1) = -1.0;
    const MnRun bad0 = run_mn(Vec::Zero(2), Vec::Zero(2), bad, 0x80);
    expect_true("multi_normal propto mask=0 rejects non-PD covariance",
                bad0.calls == 0 && bad0.error.find("not positive definite") !=
                                       std::string::npos);
    const MnRun ok0 =
        run_mn(Vec::Zero(2), Vec::Zero(2), Mat::Identity(2, 2), 0x80);
    expect_true("multi_normal propto mask=0 accepts PD covariance",
                ok0.calls == 0 && ok0.error.empty() && ok0.lp == 0.0);
    // Ill-conditioned 2x2 covariance (l11^2 / s11 ~= 2e-10) must fall back to
    // LDLT rather than amplifying LLT's sqrt(2) rounding error to ~1e-6.
    Mat ill(2, 2);
    ill << 2.0, 1.0, 1.0, 0.5000000001;
    Vec y_ill(2);
    y_ill << 0.0, 1.0;
    const MnRun ill_r = run_mn(y_ill, Vec::Zero(2), ill, 0x87);
    const double lp_truth = -4999999575.1318274;
    expect_true("multi_normal ill-conditioned 2x2 matches LDLT truth",
                ill_r.calls == 0 && ill_r.error.empty() &&
                    std::abs(ill_r.lp - lp_truth) / std::abs(lp_truth) < 1e-14);
  }
  {
    const int64_t gr = t.glm_min_rows, gc = t.glm_min_cols;
    const Mat x = seed(gr, gc, 0.3) * 0.5;
    const Vec beta = seed(gc, 1, 1.1) * 0.2;
    const Vec y = (x * beta + seed(gr, 1, 2.0) * 0.3).eval();
    const Vec a1 = Vec::Constant(1, 0.1), s1 = Vec::Constant(1, 0.7);
    expect_true("normal_id_glm at threshold calls BLAS",
                run_glm(y, x, a1, beta, s1, 0x1c).calls == 2);
    expect_true("normal_id_glm propto beta only calls BLAS",
                run_glm(y, x, a1, beta, s1, 0x88).calls == 2);
    expect_true(
        "normal_id_glm fewer rows makes no BLAS call",
        run_glm(y.head(gr - 1), x.topRows(gr - 1), a1, beta, s1, 0x1c).calls ==
            0);
    expect_true(
        "normal_id_glm fewer cols makes no BLAS call",
        run_glm(y, x.leftCols(gc - 1), a1, beta.head(gc - 1), s1, 0x1c).calls ==
            0);
    expect_true("normal_id_glm data beta makes no BLAS call",
                run_glm(y, x, a1, beta, s1, 0x14).calls == 0);
    expect_true("normal_id_glm active X makes no BLAS call",
                run_glm(y, x, a1, beta, s1, 0x1e).calls == 0);
    expect_true("normal_id_glm active y makes no BLAS call",
                run_glm(y, x, a1, beta, s1, 0x1d).calls == 0);
  }
}

void accelerated_kernels_agree() {
  using namespace stanli;
  if (!accelerated_kernels_active()) return;
  const blas::Thresholds& t = blas::thresholds();
  {
    // Directional derivative along a symmetric E of sum(W .* chol(A)):
    // the adjoint, which reads only the lower triangle, against a central
    // difference of the plain factor.
    const int64_t n = t.cholesky_min_n + 9;
    const Mat a = spd(n), w = seed(n, n, 0.5);
    Mat e = seed(n, n, 2.3);
    e = ((e + e.transpose()) * 0.5).eval();
    const Run fast = run_cholesky(a, w);
    if (fast.adj0.size() == 0) return;
    double analytic = 0;
    for (int64_t c = 0; c < n; ++c)
      for (int64_t r = c; r < n; ++r)
        analytic += (fast.adj0(r, c) - 0.125) * e(r, c);
    const double h = 1e-6;
    const auto objective = [&](double step) {
      const Mat ap = (a + step * e).eval();
      const Mat l = ap.llt().matrixL();
      return (w.triangularView<Eigen::Lower>().toDenseMatrix().array() *
              l.array())
          .sum();
    };
    const double numeric = (objective(h) - objective(-h)) / (2 * h);
    const double rel = std::abs(analytic - numeric) / std::abs(numeric);
    std::printf(
        "%-44s relative error %.2e (analytic %.17g, central "
        "difference %.17g)\n",
        ("cholesky adjoint vs finite differences n=" + std::to_string(n))
            .c_str(),
        rel, analytic, numeric);
    expect_true("cholesky adjoint matches finite differences", rel <= 1e-6);
  }

  if (skip_without_debug_switches("STANLI_NO_ACCELERATE")) return;

  {
    const int64_t n = t.gemm_min_dim;
    const Mat a = seed(n + 3, n, 0.1), b = seed(n, n + 5, 0.9);
    const Run fast = run_gemm(a, b);
    Run plain;
    {
      const NoAccelerateScope off;
      plain = run_gemm(a, b);
    }
    expect_true("plain gemm makes no BLAS call", plain.calls == 0);
    expect_true("accelerated gemm calls BLAS", fast.calls == 3);
    check_close("gemm value", fast.out, plain.out, 1e-14);
    check_close("gemm adjoint of A", fast.adj0, plain.adj0, 1e-14);
    check_close("gemm adjoint of B", fast.adj1, plain.adj1, 1e-14);
    // Aliased output (out == A) must stay on Eigen and match A * B.
    const Mat sq_a = seed(n, n, 0.2), sq_b = seed(n, n, 0.8);
    const Mat want_sq = (sq_a * sq_b).eval();
    Mat aliased = sq_a;
    const int sq_dims[] = {(int)n, (int)n, (int)n};
    KernelCtx actx;
    actx.n_in = 2;
    actx.idata = sq_dims;
    actx.n_idata = 3;
    actx.in[0] = {aliased.data(), aliased.size()};
    actx.in[1] = {const_cast<double*>(sq_b.data()), sq_b.size()};
    actx.out = {aliased.data(), aliased.size()};
    const Kernel* gk = find_kernel(OP_GEMM);
    const uint64_t b_alias = blas::call_count();
    gk->forward(actx);
    expect_true("aliased gemm makes no BLAS call",
                blas::call_count() - b_alias == 0);
    check_close("aliased gemm value", aliased, want_sq, 1e-14);
  }
  {
    const Mat x = seed(t.gemv_min_rows, t.gemv_min_cols, 0.4);
    const Vec b = seed(t.gemv_min_cols, 1, 1.1);
    const Run fast = run_matvec(x, b);
    Run plain;
    {
      const NoAccelerateScope off;
      plain = run_matvec(x, b);
    }
    expect_true("plain matvec makes no BLAS call", plain.calls == 0);
    expect_true("accelerated matvec calls BLAS", fast.calls == 2);
    check_close("matvec value", fast.out, plain.out, 1e-14);
    check_close("matvec adjoint", fast.adj1, plain.adj1, 1e-14);
  }
  for (int64_t n : {t.cholesky_min_n, t.cholesky_min_n + 1, int64_t(200),
                    int64_t(257), int64_t(512)}) {
    const Mat a = spd(n);
    const Mat w = seed(n, n, 0.5);
    const Run fast = run_cholesky(a, w);
    Run plain;
    {
      const NoAccelerateScope off;
      plain = run_cholesky(a, w);
    }
    expect_true("plain cholesky makes no BLAS call", plain.calls == 0);
    expect_true("accelerated cholesky calls LAPACK", fast.calls > 0);
    const std::string at = " n=" + std::to_string(n);
    check_close("cholesky factor" + at, fast.out, plain.out, 1e-14);
    check_close("cholesky adjoint vs cholesky_lambda" + at, fast.adj0,
                plain.adj0, 1e-12);
  }
  // multi_normal with an active covariance: the accelerated path against
  // the plain one, for each activity that keeps the covariance active.
  for (int64_t n : {t.mn_cov_min_n, int64_t(151)}) {
    const Mat sigma = spd(n);
    const Vec y = seed(n, 1, 0.2), mu = seed(n, 1, 1.7) * 0.1;
    for (uint8_t variant : {uint8_t(0x84), uint8_t(0x86), uint8_t(0x87),
                            uint8_t(0x04), uint8_t(0x06), uint8_t(0x07)}) {
      const MnRun fast = run_mn(y, mu, sigma, variant);
      MnRun plain;
      {
        const NoAccelerateScope off;
        plain = run_mn(y, mu, sigma, variant);
      }
      const std::string at = " n=" + std::to_string(n) +
                             " variant=" + std::to_string(int(variant));
      expect_true("plain multi_normal succeeds" + at, plain.error.empty());
      expect_true("plain multi_normal makes no BLAS call" + at,
                  plain.calls == 0);
      expect_true("accelerated multi_normal succeeds" + at, fast.error.empty());
      expect_true("accelerated multi_normal calls LAPACK" + at, fast.calls > 0);
      const double lp_rel =
          std::abs(fast.lp - plain.lp) / std::max(1.0, std::abs(plain.lp));
      std::printf("%-44s relative error %.2e\n",
                  ("multi_normal lp" + at).c_str(), lp_rel);
      expect_true("multi_normal lp" + at,
                  std::isfinite(fast.lp) && lp_rel <= 1e-13);
      check_close("multi_normal adjoint of Sigma" + at, fast.dsigma,
                  plain.dsigma, 1e-12);
      check_close("multi_normal adjoint of mu" + at, fast.dmu, plain.dmu,
                  1e-12);
      check_close("multi_normal adjoint of y" + at, fast.dy, plain.dy, 1e-12);
    }
  }
  // Rejections: whenever the plain path throws, the accelerated one throws
  // the same message, and a covariance that the Cholesky path cannot vouch for
  // gets the plain path's result exactly.
  {
    const int64_t n = t.mn_cov_min_n;
    const Vec y = seed(n, 1, 0.2), mu = seed(n, 1, 1.7) * 0.1;
    Vec low = seed(n, 1, 0.9);
    struct Bad {
      const char* what;
      Mat sigma;
    };
    std::vector<Bad> bad;
    Mat asym = spd(n);
    asym(0, n - 1) += 1e-3;
    bad.push_back({"asymmetric", asym});
    Mat indefinite = spd(n);
    indefinite(n / 2, n / 2) = -1.0;
    bad.push_back({"indefinite", indefinite});
    Mat nan = spd(n);
    nan(1, 1) = std::numeric_limits<double>::quiet_NaN();
    bad.push_back({"nan", nan});
    Mat inf = spd(n);
    inf(2, 3) = inf(3, 2) = std::numeric_limits<double>::infinity();
    bad.push_back({"infinite", inf});
    bad.push_back({"singular", (low * low.transpose()).eval()});
    Mat near = (low * low.transpose()).eval();
    near.diagonal().array() += 1e-13;
    bad.push_back({"nearly singular", near});
    bad.push_back({"zero", Mat::Zero(n, n)});
    for (const Bad& b : bad) {
      const MnRun fast = run_mn(y, mu, b.sigma, 0x86);
      MnRun plain;
      {
        const NoAccelerateScope off;
        plain = run_mn(y, mu, b.sigma, 0x86);
      }
      const std::string what = std::string("multi_normal, ") + b.what;
      std::printf("%-44s plain: %s\n", what.c_str(),
                  plain.error.empty() ? "accepted" : plain.error.c_str());
      expect_true(what + ": same error", fast.error == plain.error);
      if (plain.error.empty()) {
        expect_true(what + ": same lp bits", same_bits(fast.lp, plain.lp));
        bool same = true;
        for (int64_t i = 0; i < n * n; ++i)
          same =
              same && same_bits(fast.dsigma.data()[i], plain.dsigma.data()[i]);
        expect_true(what + ": same adjoint bits", same);
      }
    }
  }
  // normal_id_glm: the accelerated path against the plain one for each
  // activity with an active beta, scalar and vector y, alpha and sigma, and
  // the plain path's errors for a non-positive or non-finite scale and
  // non-finite data.
  {
    const int64_t rows = t.glm_min_rows, cols = t.glm_min_cols;
    const Mat x = seed(rows, cols, 0.3) * 0.5;
    const Vec beta = seed(cols, 1, 1.1) * 0.2;
    const Vec y = (x * beta + seed(rows, 1, 2.0) * 0.3).eval();
    const Vec a1 = Vec::Constant(1, 0.1), av = seed(rows, 1, 0.4) * 0.1;
    const Vec s1 = Vec::Constant(1, 0.7),
              sv = (seed(rows, 1, 0.8).array().abs() + 0.5).matrix();
    const Vec y1 = Vec::Constant(1, y.mean());
    for (uint8_t variant : {uint8_t(0x1c), uint8_t(0x9c), uint8_t(0x88),
                            uint8_t(0x08), uint8_t(0x18), uint8_t(0x8c)})
      for (int shape = 0; shape < 8; ++shape) {
        const Vec& alpha = (shape & 1) ? av : a1;
        const Vec& sigma = (shape & 2) ? sv : s1;
        const Vec& y_arg = (shape & 4) ? y1 : y;
        const GlmRun fast = run_glm(y_arg, x, alpha, beta, sigma, variant);
        GlmRun plain;
        {
          const NoAccelerateScope off;
          plain = run_glm(y_arg, x, alpha, beta, sigma, variant);
        }
        const std::string at = " variant=" + std::to_string(int(variant)) +
                               ((shape & 1) ? " alpha vector" : "") +
                               ((shape & 2) ? " sigma vector" : "") +
                               ((shape & 4) ? " y scalar" : "");
        expect_true("plain normal_id_glm succeeds" + at, plain.error.empty());
        expect_true("plain normal_id_glm makes no BLAS call" + at,
                    plain.calls == 0);
        expect_true("accelerated normal_id_glm succeeds" + at,
                    fast.error.empty());
        expect_true("accelerated normal_id_glm calls BLAS" + at,
                    fast.calls > 0);
        const double lp_rel =
            std::abs(fast.lp - plain.lp) / std::max(1.0, std::abs(plain.lp));
        std::printf("%-44s relative error %.2e\n",
                    ("normal_id_glm lp" + at).c_str(), lp_rel);
        expect_true("normal_id_glm lp" + at,
                    std::isfinite(fast.lp) && lp_rel <= 1e-13);
        check_close("normal_id_glm adjoint of beta" + at, fast.dbeta,
                    plain.dbeta, 1e-13);
        check_close("normal_id_glm adjoint of alpha" + at, fast.dalpha,
                    plain.dalpha, 1e-13);
        check_close("normal_id_glm adjoint of sigma" + at, fast.dsigma,
                    plain.dsigma, 1e-13);
      }
    // Value-only GLM with null scratch must not dereference or offset nullptr.
    {
      const int vdims[] = {(int)rows, (int)cols, 0};
      double vout_fast = 0.0, vout_plain = 0.0;
      EvalState vstate;
      vstate.values_only = true;
      KernelCtx vctx;
      vctx.n_in = 5;
      vctx.idata = vdims;
      vctx.n_idata = 3;
      vctx.variant = 0x1c;
      vctx.in[0] = {const_cast<double*>(y.data()), rows};
      vctx.in[1] = {const_cast<double*>(x.data()), rows * cols};
      vctx.in[2] = {const_cast<double*>(a1.data()), a1.size()};
      vctx.in[3] = {const_cast<double*>(beta.data()), cols};
      vctx.in[4] = {const_cast<double*>(s1.data()), s1.size()};
      vctx.out = {&vout_fast, 1};
      vctx.scratch = nullptr;
      vctx.eval_state = &vstate;
      const Kernel* glm_k = find_kernel(OP_NORMAL_ID_GLM_LPDF);
      const uint64_t bv = blas::call_count();
      glm_k->forward(vctx);
      expect_true("value-only normal_id_glm calls BLAS once",
                  blas::call_count() - bv == 1);
      vctx.out = {&vout_plain, 1};
      {
        const NoAccelerateScope off;
        glm_k->forward(vctx);
      }
      const double vrel = std::abs(vout_fast - vout_plain) /
                          std::max(1.0, std::abs(vout_plain));
      expect_true("value-only normal_id_glm matches plain",
                  std::isfinite(vout_fast) && vrel <= 1e-13);
    }
    const double nan = std::numeric_limits<double>::quiet_NaN(),
                 inf = std::numeric_limits<double>::infinity();
    struct Bad {
      const char* what;
      Vec y, sigma;
      Mat x;
    };
    std::vector<Bad> bad;
    bad.push_back({"zero scale", y, Vec::Constant(1, 0.0), x});
    bad.push_back({"negative scale", y, Vec::Constant(1, -1.0), x});
    bad.push_back({"infinite scale", y, Vec::Constant(1, inf), x});
    Vec ynan = y;
    ynan(3) = nan;
    bad.push_back({"nan in y", ynan, s1, x});
    bad.push_back({"nan scalar y", Vec::Constant(1, nan), s1, x});
    Mat xinf = x;
    xinf(5, 2) = inf;
    bad.push_back({"infinite x", y, s1, xinf});
    Mat xnan = x;
    xnan(7, 1) = nan;
    bad.push_back({"nan in x", y, s1, xnan});
    for (const Bad& b : bad) {
      const GlmRun fast = run_glm(b.y, b.x, a1, beta, b.sigma, 0x1c);
      GlmRun plain;
      {
        const NoAccelerateScope off;
        plain = run_glm(b.y, b.x, a1, beta, b.sigma, 0x1c);
      }
      const std::string what = std::string("normal_id_glm, ") + b.what;
      std::printf("%-44s plain: %s\n", what.c_str(),
                  plain.error.empty() ? "accepted" : plain.error.c_str());
      expect_true(what + ": same error", fast.error == plain.error);
    }
  }
  for (int64_t n : {t.tri_inverse_min_n, int64_t(200)}) {
    const Mat L = spd(n).llt().matrixL();
    const Vec y = seed(n, 1, 0.2), mu = seed(n, 1, 1.7) * 0.1;
    double lp_plain = 0, lp_fast = 0;
    const Run fast = run_mnc(y, mu, L, &lp_fast);
    Run plain;
    {
      const NoAccelerateScope off;
      plain = run_mnc(y, mu, L, &lp_plain);
    }
    expect_true("plain multi_normal_cholesky makes no BLAS call",
                plain.calls == 0);
    expect_true("accelerated multi_normal_cholesky calls BLAS", fast.calls > 0);
    const std::string at = " n=" + std::to_string(n);
    const double lp_rel = std::abs(lp_fast - lp_plain) / std::abs(lp_plain);
    std::printf("%-44s relative error %.2e\n",
                ("multi_normal_cholesky lp" + at).c_str(), lp_rel);
    expect_true("multi_normal_cholesky lp" + at,
                std::isfinite(lp_fast) && lp_rel <= 1e-13);
    check_close("multi_normal_cholesky adjoint of L" + at, fast.adj0,
                plain.adj0, 1e-12);
  }
}

bool same_bits(const Mat& a, const Mat& b) {
  return a.rows() == b.rows() && a.cols() == b.cols() &&
         std::equal(a.data(), a.data() + a.size(), b.data(),
                    [](double x, double y) {
                      return std::memcmp(&x, &y, sizeof x) == 0;
                    });
}
bool same_bits(const Run& a, const Run& b) {
  return same_bits(a.out, b.out) && same_bits(a.adj0, b.adj0) &&
         same_bits(a.adj1, b.adj1);
}

// The calls of one kernel's forward and backward for which BlasCallThreads
// asked for Accelerate's threads.
template <class F>
uint64_t threaded_calls(F&& run) {
  const uint64_t before = stanli::BlasCallThreads::threaded_count();
  run();
  return stanli::BlasCallThreads::threaded_count() - before;
}

// With the default options, no accelerated call asks for Accelerate's
// threads. With parallel_blas every one does while the chains leave cores
// free, and none does when they fill them.
void default_threads() {
  using namespace stanli;
  const Mat a = seed(64, 64, 0.1), b = seed(64, 64, 0.9);
  const Mat x = seed(256, 64, 0.4);
  const Vec beta = seed(64, 1, 1.1);
  const Mat factor_in = spd(64), w = seed(64, 64, 0.5);
  const int64_t n = 128;
  const Mat sigma = spd(n);
  const Mat L = sigma.llt().matrixL();
  const Vec y = seed(n, 1, 0.2), mu = seed(n, 1, 1.7) * 0.1;
  const Vec gy = seed(4096, 1, 0.3), galpha = Vec::Constant(1, 0.2),
            gbeta = seed(16, 1, 0.6), gsigma = Vec::Constant(1, 1.3);
  const Mat gx = seed(4096, 16, 0.8);
  double lp = 0;
  struct KernelCase {
    const char* name;
    std::function<void()> run;
    uint64_t by_default;   // calls that may use threads without parallel_blas
    uint64_t with_option;  // calls that may use them with parallel_blas
  };
  // The Cholesky adjoint at n = 64 has 8 blocks of 8. Each makes one dtrmm
  // and two dtrsm, and the 7 below the first make one more dtrsm: 31 calls.
  // Add its dpotrf (1), and in the blocks with a block above (7: D_adj * R
  // via mirrored dgemm), below (7: C_adj' * C), or both (6: C_adj * R and
  // C_adj' * B): 27 more (the k = 0 update on the bottom block is skipped). The
  // product makes 3 dgemm, the matrix-vector product 2 dgemv,
  // multi_normal_cholesky 1 dtrtri and 2 dtrmv, multi_normal dpotrf, dtrsm,
  // dsyrk and 1 dgemv, and normal_id_glm 2 dgemv.
  const KernelCase kernels[] = {
      {"gemm", [&] { run_gemm(a, b); }, 0, 3},
      {"matvec", [&] { run_matvec(x, beta); }, 0, 2},
      {"cholesky", [&] { run_cholesky(factor_in, w); }, 0, 31 + 27},
      {"multi_normal_cholesky", [&] { run_mnc(y, mu, L, &lp); }, 0, 3},
      {"multi_normal", [&] { run_mn(y, mu, sigma, 0x84); }, 0, 4},
      {"normal_id_glm", [&] { run_glm(gy, gx, galpha, gbeta, gsigma, 0x08); },
       0, 2},
  };
  const int cores = performance_cores();
  for (const KernelCase& k : kernels) {
    const std::string at = std::string(k.name) + ": ";
    {
      const ParallelChainsScope chains(1);
      const uint64_t got = threaded_calls(k.run);
      std::printf("%-40s threaded calls by default %llu\n", k.name,
                  (unsigned long long)got);
      expect_true(at + "default with cores free threads " +
                      std::to_string(k.by_default) + " calls (got " +
                      std::to_string(got) + ")",
                  got == (cores >= 2 ? k.by_default : 0));
    }
    {
      const ParallelChainsScope chains(1);
      const ParallelBlasScope program(true);
      const uint64_t got = threaded_calls(k.run);
      expect_true(at + "parallel_blas with cores free threads " +
                      std::to_string(k.with_option) + " calls (got " +
                      std::to_string(got) + ")",
                  got == (cores >= 2 ? k.with_option : 0));
    }
    for (bool option : {false, true}) {
      // chains * 2 > performance cores.
      const ParallelChainsScope chains(cores / 2 + 1);
      const ParallelBlasScope program(option);
      const uint64_t got = threaded_calls(k.run);
      expect_true(at + "no threads with the cores full, parallel_blas " +
                      std::to_string(option) + " (got " + std::to_string(got) +
                      ")",
                  got == 0);
    }
  }
}

// With the default options, many runs of the accelerated kernels give
// exactly the bits of runs that are kept on one thread. The product of
// 100 x 4096 by 4096 x 200 is a shape whose result changes with
// Accelerate's threads on an M3 Ultra, so it checks that dgemm stays on one
// thread; the Cholesky adjoint at n = 512 and multi_normal_cholesky at
// n = 1024 make calls of every other routine at sizes where Accelerate
// uses threads when it may.
void default_threads_keep_bits() {
  using namespace stanli;
  const Mat pa = seed(100, 4096, 0.3), pb = seed(4096, 200, 1.4);
  const int64_t n = 512, m = 1024;
  const Mat ca = spd(n), cw = seed(n, n, 0.5);
  const Mat sigma = spd(m);
  const Mat L = sigma.llt().matrixL();
  const Vec y = seed(m, 1, 0.2), mu = seed(m, 1, 1.7) * 0.1;
  const auto all = [&] {
    std::vector<Run> runs;
    runs.push_back(run_gemm(pa, pb));
    runs.push_back(run_cholesky(ca, cw));
    double lp = 0;
    runs.push_back(run_mnc(y, mu, L, &lp));
    runs.back().out = Mat::Constant(1, 1, lp);
    return runs;
  };
  std::vector<Run> one;
  {
    const ParallelChainsScope alone(ParallelChainsScope::kUnknownParallelism);
    one = all();
  }
  const char* names[] = {"gemm 100x4096x200", "cholesky n=512",
                         "multi_normal_cholesky n=1024"};
  const int repeats = 40;
  int differ[3] = {};
  const uint64_t threaded_before = BlasCallThreads::threaded_count();
  for (int r = 0; r < repeats; ++r) {
    const ParallelChainsScope chains(1);
    const std::vector<Run> got = all();
    for (size_t k = 0; k < got.size(); ++k)
      differ[k] += !same_bits(got[k], one[k]);
  }
  const uint64_t threaded = BlasCallThreads::threaded_count() - threaded_before;
  std::printf("default options: %llu threaded calls in %d repeats\n",
              (unsigned long long)threaded, repeats);
  for (int k = 0; k < 3; ++k)
    expect_true(std::string(names[k]) + ": " + std::to_string(differ[k]) +
                    " of " + std::to_string(repeats) +
                    " default runs differ from one thread",
                differ[k] == 0);
  expect_true("the default runs never asked for threads", threaded == 0);
}
#endif

// The data of the dense test model: N x N factors, an N x N by N x P
// product and an M x K by K matrix-vector product.
stanli::DataMap dense_model_data(int n, int p, int m, int k) {
  stanli::DataMap d;
  d.set_int("N", n);
  d.set_int("K", k);
  d.set_int("M", m);
  d.set_int("P", p);
  std::vector<double> x((size_t)n), y((size_t)n), big((size_t)(n * n)),
      z((size_t)(m * k));
  for (int i = 0; i < n; ++i) x[(size_t)i] = double(i) / n;
  for (int i = 0; i < n; ++i) y[(size_t)i] = std::sin(double(i));
  for (size_t i = 0; i < big.size(); ++i) big[i] = std::sin(0.3 * double(i));
  for (size_t i = 0; i < z.size(); ++i) z[i] = std::cos(0.1 * double(i));
  d.set_real_array("x", x);
  d.set_real_array("y", y);
  d.set_real_array("X", big, {n, n});
  d.set_real_array("Z", z, {m, k});
  return d;
}

// parallel_blas is a property of the lowered program: both programs carry
// the compile option.
void parallel_blas_flag(const std::string& mir) {
  using namespace stanli;
  for (bool on : {false, true}) {
    CompileOptions options;
    options.parallel_blas = on;
    const CompiledModel cm =
        compile_model(mir, dense_model_data(64, 32, 256, 64), 1, options);
    const std::string what = on ? "parallel_blas on" : "parallel_blas off";
    expect_true(what + ": log density program", cm.program.parallel_blas == on);
    expect_true(what + ": write_array program",
                !cm.write_array || cm.write_array->program.parallel_blas == on);
  }
}

void lowered_programs(const char* mir_path) {
  using namespace stanli;
  if (mir_path == nullptr) {
    expect_true("test_dense_blas needs the dense model's MIR", false);
    return;
  }
  const std::string mir = slurp(mir_path);
  parallel_blas_flag(mir);
  const auto eval_model = [&](int n, int p, int m, int k) {
    const CompiledModel cm = compile_model(mir, dense_model_data(n, p, m, k));
    Executor exec(cm.program);
    std::fill_n(exec.params_data(), exec.n_params(), 0.1);
    std::vector<double> grad((size_t)exec.n_params(), 0.0);
    const double lp = exec.gradient(grad.data());
    expect_true("dense model gradient is finite", std::isfinite(lp));
  };
#ifdef STANLI_ACCELERATE
  const uint64_t b_small = blas::call_count();
  eval_model(16, 8, 64, 16);
  const uint64_t small_calls = blas::call_count() - b_small;
  const uint64_t b_large = blas::call_count();
  eval_model(64, 32, 256, 64);
  const uint64_t large_calls = blas::call_count() - b_large;
  std::printf("dense model: %llu BLAS calls above thresholds, %llu below\n",
              (unsigned long long)large_calls, (unsigned long long)small_calls);
  expect_true("no BLAS calls below the thresholds", small_calls == 0);
  expect_true("accelerated_kernels_active matches BLAS dispatch on large model",
              accelerated_kernels_active() == (large_calls > 0));
  if (skip_without_debug_switches("STANLI_NO_ACCELERATE")) return;
  // Toggle STANLI_NO_ACCELERATE without calling accelerated_kernels_active()
  // first, and verify restoring it immediately re-enables BLAS dispatch.
  uint64_t off_calls = 0;
  bool active_off = true;
  {
    const NoAccelerateScope off;
    const uint64_t b_off = blas::call_count();
    eval_model(64, 32, 256, 64);
    off_calls = blas::call_count() - b_off;
    active_off = accelerated_kernels_active();
  }
  const uint64_t b_restored = blas::call_count();
  eval_model(64, 32, 256, 64);
  const uint64_t restored_calls = blas::call_count() - b_restored;
  expect_true("STANLI_NO_ACCELERATE makes no BLAS calls", off_calls == 0);
  expect_true("STANLI_NO_ACCELERATE turns accelerated_kernels_active off",
              !active_off);
  expect_true("unsetting STANLI_NO_ACCELERATE re-enables BLAS calls",
              accelerated_kernels_active() == (restored_calls > 0));
#else
  eval_model(16, 8, 64, 16);
  eval_model(64, 32, 256, 64);
  expect_true("a build without STANLI_ACCELERATE has no accelerated kernels",
              !accelerated_kernels_active());
#endif
}

// Where BLASSetThreading exists every accelerated call runs on its own
// thread. Without it the accelerated kernels stay off by policy
// (kAccelerateWithoutThreadControl); the choice of kernels reads nothing
// else about the system.
void thread_policy() {
  using namespace stanli;
  expect_true("accelerated kernels with thread control",
              accelerated_kernels_enabled(true));
  expect_true("no accelerated kernels without thread control",
              !accelerated_kernels_enabled(false));
  for (bool control : {true, false}) {
    const bool on = std::string(blas_provider()) != "none";
    expect_true(std::string("accelerated_kernels_active ") +
                    (control ? "with" : "without") + " thread control",
                accelerated_kernels_active(control) == (on && control));
  }
  // Accelerate's own threads: only for a program with parallel_blas, and
  // only while the chains that run in parallel leave cores free.
  struct Case {
    bool flag;
    int chains, cores;
    bool threads;
  };
  const Case cases[] = {
      {false, 1, 24, false}, {true, 1, 24, true}, {true, 12, 24, true},
      {true, 13, 24, false}, {true, 1, 1, false}, {true, 2, 4, true},
      {true, 3, 4, false},   {true, 4, 4, false}, {false, 2, 64, false},
  };
  for (const Case& c : cases)
    expect_true("parallel_blas " + std::to_string(c.flag) + ", " +
                    std::to_string(c.chains) + " chains on " +
                    std::to_string(c.cores) + " cores",
                blas_may_thread(c.flag, c.chains, c.cores) == c.threads);
  expect_true("at least one performance core", performance_cores() >= 1);
#if defined(STANLI_ACCELERATE) && defined(__APPLE__)
  // A BlasCallThreads sets the thread's mode for one call and then gives it
  // back the setting it had, read through the same entry points by name.
  using Get = unsigned (*)();
  using Set = int (*)(unsigned);
  const auto get =
      reinterpret_cast<Get>(dlsym(RTLD_DEFAULT, "BLASGetThreading"));
  const auto set =
      reinterpret_cast<Set>(dlsym(RTLD_DEFAULT, "BLASSetThreading"));
  expect_true(
      "BLASSetThreading found exactly when thread control is available",
      (get != nullptr && set != nullptr) == blas_thread_control_available());
  if (get && set) {
    set(0);  // BLAS_THREADING_MULTI_THREADED
    unsigned inside = 99;
    {
      const BlasCallThreads one;
      inside = get();
    }
    expect_true("a call outside a parallel_blas program is single-threaded",
                inside == 1);
    expect_true("the multi-threaded setting comes back", get() == 0);
    set(1);
    {
      const ParallelBlasScope program(true);
      const BlasCallThreads call;
      inside = get();
    }
    expect_true("a parallel_blas call with cores free may thread", inside == 0);
    expect_true("the single-threaded setting comes back", get() == 1);
    {
      const ParallelBlasScope program(true);
      const ParallelChainsScope chains(1 << 20);
      const BlasCallThreads call;
      inside = get();
    }
    expect_true("a parallel_blas call with the cores full is single-threaded",
                inside == 1);
    set(0);
  }
#endif
}

void portable_fallback_agrees() {
  using namespace stanli;
  auto p_seed = [](int64_t r, int64_t c, double phase) {
    Mat s(r, c);
    for (int64_t i = 0; i < r; ++i)
      for (int64_t j = 0; j < c; ++j)
        s(i, j) = std::cos(phase + 0.21 * double(i + 2) * double(j + 1));
    return s;
  };
  auto p_spd = [](int64_t d) {
    Mat m(d, d);
    for (int64_t i = 0; i < d; ++i)
      for (int64_t j = 0; j < d; ++j)
        m(i, j) = std::sin(0.13 * double(i + 1) * double(j + 2));
    Mat a = (m * m.transpose()).eval() / double(d);
    a.diagonal().array() += 1.0;
    return a;
  };
  auto p_close = [](const std::string& what, const Mat& got, const Mat& want,
                    double tol) {
    double worst = 0.0, scale = 0.0;
    for (int64_t i = 0; i < want.size(); ++i) {
      if (!std::isfinite(got.data()[i]) || !std::isfinite(want.data()[i])) {
        expect_true(what, false);
        return;
      }
      scale = std::max(scale, std::abs(want.data()[i]));
    }
    for (int64_t i = 0; i < want.size(); ++i)
      worst = std::max(worst, std::abs(got.data()[i] - want.data()[i]));
    const double rel = scale > 0 ? worst / scale : worst;
    expect_true(what + " (rel=" + std::to_string(rel) + ")", rel <= tol);
  };
  const int64_t m = 19, n = 13, k = 11;
  const Mat A = p_seed(m, k, 0.1), B = p_seed(k, n, 0.2),
            C0 = p_seed(m, n, 0.3);
  // gemm (beta=0 NaN guard + beta!=0)
  {
    Mat C = Mat::Constant(m, n, std::numeric_limits<double>::quiet_NaN());
    dense_blas::portable::gemm(false, false, m, n, k, 1.5, A.data(), m,
                               B.data(), k, 0.0, C.data(), m);
    p_close("portable gemm beta=0", C, (1.5 * A * B).eval(), 1e-13);
    C = C0;
    dense_blas::portable::gemm(false, false, m, n, k, -0.5, A.data(), m,
                               B.data(), k, 0.25, C.data(), m);
    p_close("portable gemm beta!=0", C, (-0.5 * A * B + 0.25 * C0).eval(),
            1e-13);
  }
  // gemv + ger
  {
    const Vec x = p_seed(k, 1, 0.4), y0 = p_seed(m, 1, 0.5);
    Vec y = Vec::Constant(m, std::numeric_limits<double>::quiet_NaN());
    dense_blas::portable::gemv(false, m, k, 2.0, A.data(), m, x.data(), 0.0,
                               y.data());
    p_close("portable gemv N beta=0", y, (2.0 * A * x).eval(), 1e-13);
    Vec yt = Vec::Constant(k, std::numeric_limits<double>::quiet_NaN());
    dense_blas::portable::gemv(true, m, k, -1.0, A.data(), m, y0.data(), 0.0,
                               yt.data());
    p_close("portable gemv T beta=0", yt, (-1.0 * A.transpose() * y0).eval(),
            1e-13);
    Mat G = A;
    dense_blas::portable::ger(m, k, 0.5, y0.data(), x.data(), G.data(), m);
    p_close("portable ger", G, (A + 0.5 * y0 * x.transpose()).eval(), 1e-13);
  }
  // trmv/trsv/trmm/trsm + IEEE 0/0->NaN
  {
    const int64_t d = 12;
    Mat L = p_seed(d, d, 0.6).triangularView<Eigen::Lower>();
    L.diagonal().array() = L.diagonal().array().abs() + 1.5;
    const Vec x0 = p_seed(d, 1, 0.7);
    Vec x = x0;
    dense_blas::portable::trmv(true, false, false, d, L.data(), d, x.data());
    p_close("portable trmv", x, (L * x0).eval(), 1e-13);
    dense_blas::portable::trsv(true, false, false, d, L.data(), d, x.data());
    p_close("portable trsv roundtrip", x, x0, 1e-12);
    Mat I = Mat::Identity(3, 3);
    I(1, 1) = 0.0;
    Vec z = Vec::Ones(3);
    z(1) = 0.0;
    dense_blas::portable::trsv(true, false, false, 3, I.data(), 3, z.data());
    expect_true("portable trsv IEEE 0/0->NaN", std::isnan(z(1)));
    Mat M = p_seed(d, 5, 0.8);
    const Mat M0 = M;
    dense_blas::portable::trmm(true, true, false, false, d, 5, 1.5, L.data(), d,
                               M.data(), d);
    p_close("portable trmm", M, (1.5 * L * M0).eval(), 1e-13);
    dense_blas::portable::trsm(true, true, false, false, d, 5, 1.0 / 1.5,
                               L.data(), d, M.data(), d);
    p_close("portable trsm roundtrip", M, M0, 1e-12);
  }
  // potrf_lower + syrk
  {
    const int64_t d = 10;
    Mat S = p_spd(d);
    Mat L = S;
    expect_true("portable potrf_lower",
                dense_blas::portable::potrf_lower(d, L.data(), d) == 0);
    L.triangularView<Eigen::StrictlyUpper>().setZero();
    Mat R = Mat::Constant(d, d, std::numeric_limits<double>::quiet_NaN());
    dense_blas::portable::syrk(true, false, d, d, 1.0, L.data(), d, 0.0,
                               R.data(), d);
    p_close("portable syrk+potrf lower",
            R.triangularView<Eigen::Lower>().toDenseMatrix(),
            S.triangularView<Eigen::Lower>().toDenseMatrix(), 1e-12);
  }
  // ormqr via *_or_portable (uses Eigen Householder reflectors to verify)
  {
    const int64_t rm = 15, rk = 10, rn = 6;
    const Mat X = p_seed(rm, rk, 0.9);
    Eigen::HouseholderQR<Mat> hqr(X);
    const Mat Q = hqr.householderQ();
    const Mat C0 = p_seed(rm, rn, 1.1);
    Mat C = C0;
    expect_true("ormqr_or_portable left N",
                dense_blas::ormqr_or_portable(
                    true, false, rm, rn, rk, hqr.matrixQR().data(), rm,
                    hqr.hCoeffs().data(), C.data(), rm) == 0);
    p_close("ormqr_or_portable left N value", C, (Q * C0).eval(), 1e-12);
    Mat Ct = C0;
    expect_true("ormqr_or_portable left T",
                dense_blas::ormqr_or_portable(
                    true, true, rm, rn, rk, hqr.matrixQR().data(), rm,
                    hqr.hCoeffs().data(), Ct.data(), rm) == 0);
    p_close("ormqr_or_portable left T value", Ct, (Q.transpose() * C0).eval(),
            1e-12);
  }
  // getrf / getrs (portable and *_or_portable): square, rectangular, aliasing,
  // singular, zero, and NaN.
  {
    for (int64_t n : {1, 4, 8, 24, 48}) {
      const Mat A = p_seed(n, n, 2.1) + Mat::Identity(n, n) * double(n);
      const Mat B = p_seed(n, 3, 2.2);
      const Eigen::PartialPivLU<Mat> lu_ref(A);
      const Mat want_n = lu_ref.solve(B);
      const Mat want_t = lu_ref.transpose().solve(B);

      Mat lu_p = A;
      std::vector<int64_t> piv_p(static_cast<size_t>(n));
      expect_true(
          "portable::getrf square n=" + std::to_string(n),
          dense_blas::portable::getrf(n, n, lu_p.data(), n, piv_p.data()) == 0);
      Mat x_pn = B;
      dense_blas::portable::getrs(false, n, 3, lu_p.data(), n, piv_p.data(),
                                  x_pn.data(), n);
      p_close("portable::getrs N n=" + std::to_string(n), x_pn, want_n, 1e-12);
      Mat x_pt = B;
      dense_blas::portable::getrs(true, n, 3, lu_p.data(), n, piv_p.data(),
                                  x_pt.data(), n);
      p_close("portable::getrs T n=" + std::to_string(n), x_pt, want_t, 1e-12);

      Mat lu_o = A;
      std::vector<int64_t> piv_o(static_cast<size_t>(n));
      expect_true("getrf_or_portable square n=" + std::to_string(n),
                  dense_blas::getrf_or_portable(n, n, lu_o.data(), n,
                                                piv_o.data()) == 0);
      Mat x_on = B;
      dense_blas::getrs_or_portable(false, n, 3, lu_o.data(), n, piv_o.data(),
                                    x_on.data(), n);
      p_close("getrs_or_portable N n=" + std::to_string(n), x_on, want_n,
              1e-12);
      Mat x_ot = B;
      dense_blas::getrs_or_portable(true, n, 3, lu_o.data(), n, piv_o.data(),
                                    x_ot.data(), n);
      p_close("getrs_or_portable T n=" + std::to_string(n), x_ot, want_t,
              1e-12);
    }
    // Rectangular getrf (m > n and m < n) matches P * A = L * U.
    for (auto [m, n] : {std::pair<int64_t, int64_t>{9, 5}, {5, 9}}) {
      const Mat A = p_seed(m, n, 2.3);
      Mat lu = A;
      const int64_t p = std::min(m, n);
      std::vector<int64_t> piv(static_cast<size_t>(p));
      expect_true(
          "portable::getrf rect",
          dense_blas::portable::getrf(m, n, lu.data(), m, piv.data()) == 0);
      Mat L = Mat::Identity(m, p);
      for (int64_t j = 0; j < p; ++j)
        for (int64_t i = j + 1; i < m; ++i) L(i, j) = lu(i, j);
      Mat U = Mat::Zero(p, n);
      for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i <= std::min(j, p - 1); ++i) U(i, j) = lu(i, j);
      Mat PA = A;
      for (int64_t k = 0; k < p; ++k)
        if (piv[k] != k) PA.row(k).swap(PA.row(piv[k]));
      p_close("portable::getrf rect PA=LU", (L * U).eval(), PA, 1e-12);
    }
    // Singular / zero / NaN getrf and IEEE 0/0 in portable::getrs.
    {
      Mat Z = Mat::Zero(3, 3);
      int64_t piv[3] = {};
      expect_true("portable::getrf zero info>0",
                  dense_blas::portable::getrf(3, 3, Z.data(), 3, piv) == 1);
      Mat rhs = Mat::Zero(3, 1);
      dense_blas::portable::getrs(false, 3, 1, Z.data(), 3, piv, rhs.data(), 3);
      expect_true("portable::getrs 0/0 -> NaN", std::isnan(rhs(2, 0)));

      Mat S = Mat::Identity(3, 3);
      S(1, 1) = 0.0;
      expect_true("portable::getrf singular info==2",
                  dense_blas::portable::getrf(3, 3, S.data(), 3, piv) == 2);

      Mat N = Mat::Identity(3, 3);
      N(1, 0) = std::numeric_limits<double>::quiet_NaN();
      dense_blas::portable::getrf(3, 3, N.data(), 3, piv);
      expect_true("portable::getrf NaN propagates",
                  std::isnan(N(1, 0)) || std::isnan(N(2, 2)));

      // Zero pivot with +inf off-diagonal must still apply trailing update so
      // 0 * inf -> NaN propagates (matching Eigen's PartialPivLU).
      Mat ZI(2, 2);
      ZI << 0.0, std::numeric_limits<double>::infinity(), 0.0, 1.0;
      int64_t piv2[2] = {};
      expect_true("portable::getrf zero+inf info==1",
                  dense_blas::portable::getrf(2, 2, ZI.data(), 2, piv2) == 1);
      Mat rhs2 = Mat::Zero(2, 1);
      dense_blas::portable::getrs(false, 2, 1, ZI.data(), 2, piv2, rhs2.data(),
                                  2);
      expect_true("portable::getrf zero+inf propagates NaN",
                  std::isnan(rhs2(0, 0)) && std::isnan(rhs2(1, 0)));
    }
  }
  // geqrf (portable and *_or_portable): square, rectangular, zero, NaN, and
  // orthogonality with ormqr.
  {
    for (auto [m, n] :
         {std::pair<int64_t, int64_t>{5, 5}, {9, 5}, {5, 9}, {12, 8}}) {
      const Mat A = p_seed(m, n, 2.5);
      const int64_t k = std::min(m, n);
      Mat qr = A;
      std::vector<double> tau(static_cast<size_t>(k));
      expect_true(
          "geqrf_or_portable ok",
          dense_blas::geqrf_or_portable(m, n, qr.data(), m, tau.data()) == 0);
      // Reconstruct R and apply Q^T * A via ormqr; must equal R.
      Mat QtA = A;
      expect_true("geqrf+ormqr Q^T A", dense_blas::ormqr_or_portable(
                                           true, true, m, n, k, qr.data(), m,
                                           tau.data(), QtA.data(), m) == 0);
      Mat R = Mat::Zero(m, n);
      for (int64_t j = 0; j < n; ++j)
        for (int64_t i = 0; i <= std::min(j, k - 1); ++i) R(i, j) = qr(i, j);
      p_close("geqrf+ormqr Q^T A == R", QtA, R, 1e-12);
    }
    // Zero matrix: tau == 0 and Q == I.
    {
      Mat Z = Mat::Zero(4, 3);
      double tau[3] = {1.0, 1.0, 1.0};
      expect_true("portable::geqrf zero",
                  dense_blas::portable::geqrf(4, 3, Z.data(), 4, tau) == 0);
      expect_true("portable::geqrf zero tau==0",
                  tau[0] == 0.0 && tau[1] == 0.0 && tau[2] == 0.0);
    }
    // NaN matrix propagates NaN.
    {
      Mat N = p_seed(4, 4, 2.6);
      N(2, 1) = std::numeric_limits<double>::quiet_NaN();
      double tau[4] = {};
      dense_blas::portable::geqrf(4, 4, N.data(), 4, tau);
      expect_true("portable::geqrf NaN propagates",
                  std::isnan(N(1, 1)) || std::isnan(N(2, 1)));
    }
  }
  // Portable aliasing safety (gemm C==A with beta==0, gemv y==x, ger x==A[:,0])
  {
    const int64_t d = 9;
    const Mat X = p_seed(d, d, 1.2), Y = p_seed(d, d, 1.3);
    Mat C = X;
    dense_blas::portable::gemm(false, false, d, d, d, 1.5, C.data(), d,
                               Y.data(), d, 0.0, C.data(), d);
    p_close("portable gemm alias C==A beta=0", C, (1.5 * X * Y).eval(), 1e-12);

    const Vec v0 = p_seed(d, 1, 1.4);
    Vec v = v0;
    dense_blas::portable::gemv(false, d, d, 1.2, X.data(), d, v.data(), 0.0,
                               v.data());
    p_close("portable gemv N alias y==x", v, (1.2 * X * v0).eval(), 1e-12);

    Mat G = X;
    const Vec yv = p_seed(d, 1, 1.5);
    dense_blas::portable::ger(d, d, 0.7, G.data(), yv.data(), G.data(), d);
    p_close("portable ger alias x==A[:,0]", G,
            (X + 0.7 * X.col(0) * yv.transpose()).eval(), 1e-12);
  }
  // Portable gemv alpha scaling without premature overflow/underflow (all 4
  // extreme regimes for both N and T).
  for (bool trans : {false, true}) {
    const int64_t m = trans ? 4 : 1;
    const int64_t n = trans ? 1 : 4;
    double y[1];

    const double a_ov1[4] = {0.25, 0.0, 0.0, 0.0};
    const double x_ov1[4] = {1e308, 0.0, 0.0, 0.0};
    y[0] = std::numeric_limits<double>::quiet_NaN();
    dense_blas::portable::gemv(trans, m, n, 2.0, a_ov1, m, x_ov1, 0.0, y);
    expect_true("portable gemv alpha*x overflow-safe",
                std::isfinite(y[0]) && std::abs(y[0] - 5e307) < 1e295);

    const double a_un1[4] = {1e100, 0.0, 0.0, 0.0};
    const double x_un1[4] = {1e-100, 0.0, 0.0, 0.0};
    y[0] = std::numeric_limits<double>::quiet_NaN();
    dense_blas::portable::gemv(trans, m, n, 1e-308, a_un1, m, x_un1, 0.0, y);
    expect_true("portable gemv alpha*x underflow-safe", y[0] == 1e-308);

    const double a_ov2[4] = {1e308, 0.0, 0.0, 0.0};
    const double x_ov2[4] = {2.0, 0.0, 0.0, 0.0};
    y[0] = std::numeric_limits<double>::quiet_NaN();
    dense_blas::portable::gemv(trans, m, n, 0.25, a_ov2, m, x_ov2, 0.0, y);
    expect_true("portable gemv A*x overflow-safe",
                std::isfinite(y[0]) && std::abs(y[0] - 5e307) < 1e295);

    const double a_un2[4] = {1e-200, 0.0, 0.0, 0.0};
    const double x_un2[4] = {1e-200, 0.0, 0.0, 0.0};
    y[0] = std::numeric_limits<double>::quiet_NaN();
    dense_blas::portable::gemv(trans, m, n, 1e200, a_un2, m, x_un2, 0.0, y);
    expect_true("portable gemv A*x underflow-safe", y[0] == 1e-200);
  }
}

// Regression test: reciprocal rounding in the 2x2 mnc_direct_fwd fast path
// leaves h1 ~ 1.7e184 whose square overflows for y=(49, 1e200), L=[[49,0],
// [1e200,1]] with mask=1, propto=true; must fall back to exact division.
void mnc_2x2_reciprocal_overflow_fallback() {
  using namespace stanli;
  const Kernel* k = find_kernel(OP_MULTI_NORMAL_CHOL_LPDF);
  if (!k || !k->forward || !k->backward) {
    expect_true("OP_MULTI_NORMAL_CHOL_LPDF registered", false);
    return;
  }
  const int dims[] = {2, 1, 1, 0};
  double y[2] = {49.0, 1e200};
  double mu[2] = {0.0, 0.0};
  double L[4] = {49.0, 1e200, 0.0, 1.0};
  double dy[2] = {0.0, 0.0};
  double out = 0.0;
  KernelShape op;
  op.in_len[0] = 2;
  op.in_len[1] = 2;
  op.in_len[2] = 4;
  op.out_len = 1;
  op.opcode = OP_MULTI_NORMAL_CHOL_LPDF;
  op.variant = 0x81;  // propto = true, mask = 1 (y active only)
  op.n_in = 3;
  op.idata = dims;
  op.n_idata = 4;
  std::vector<double> scratch(
      (size_t)std::max<int64_t>(1, k->scratch_size(op)));
  KernelCtx ctx;
  ctx.n_in = 3;
  ctx.idata = dims;
  ctx.n_idata = 4;
  ctx.variant = 0x81;
  ctx.in[0] = {y, 2};
  ctx.in[1] = {mu, 2};
  ctx.in[2] = {L, 4};
  ctx.in_adj[0] = {dy, 2};
  ctx.out = {&out, 1};
  ctx.out_adj = 1.0;
  ctx.scratch = scratch.data();
  k->forward(ctx);
  k->backward(ctx);
  expect_true("mnc 2x2 reciprocal overflow fallback lp", out == -0.5);
  expect_true("mnc 2x2 reciprocal overflow fallback dy0",
              std::isfinite(dy[0]) && std::abs(dy[0] - (-1.0 / 49.0)) < 1e-15);
  expect_true("mnc 2x2 reciprocal overflow fallback dy1",
              std::isfinite(dy[1]) && dy[1] == 0.0);
}

}  // namespace

int main(int argc, char** argv) {
  mnc_2x2_reciprocal_overflow_fallback();
  prefers_direct_normal_glm_policy();
  thread_policy();
  portable_fallback_agrees();
  lowered_programs(argc > 1 ? argv[1] : nullptr);
#ifdef STANLI_ACCELERATE
  thresholds_dispatch_blas();
  accelerated_kernels_agree();
  if (stanli::blas_thread_control_available()) {
    default_threads();
    default_threads_keep_bits();
  }
#endif
  return finish("test_dense_blas");
}
