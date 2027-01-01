// Differential checks against the previously used nested Stan Math tape.
#include "expect.hpp"

#include "../runtime/kernels/matrix_exp_impl.hpp"
#include <stanli/avx2_dispatch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/eigen_instances.hpp>
#include <stanli/gp_dist_table.hpp>
#include <stanli/jit_small_linalg.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_matprop.hpp>
#include <stan/math.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <vector>
#include <string>

using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using Var = stan::math::var;
using VarVec = Eigen::Matrix<Var, -1, 1>;
static void check(double got, double want, const char* tag,
                  bool exact = false) {
  if (got == want || (std::isnan(got) && std::isnan(want))) return;
  // GP summation order changes; Cholesky reuses the exact pinned pullback.
  if (!exact && std::isfinite(got) && std::isfinite(want) &&
      std::abs(got - want) <= 2e-12 * (1 + std::abs(want)))
    return;
  if (++failures < 12) std::printf("FAIL %s %.17g != %.17g\n", tag, got, want);
}

// active bits: 1 x, 2 sigma, 4 length scale, 8 jitter, 16 period.
static void gp(int n, int d, int active, uint8_t variant, bool repeated,
               double rho = 0.7, double sigma = 1.3, double seed_scale = 0.7,
               bool diagonal_update = false) {
  using namespace stanli;
  std::vector<double> x(n * d), xadj(n * d, 0.125), out(n * n), seed(n * n);
  double sadj = 0.125, radj = 0.125, period = 2.7, padj = 0.125;
  // Distinct from the period, so reading one in place of the other shows.
  double jitter = 0.3, jadj = 0.125;
  for (int i = 0; i < n * d; ++i) x[i] = repeated ? 0.2 : std::sin(0.31 * i);
  for (int i = 0; i < n * n; ++i) seed[i] = std::cos(0.43 * i) * seed_scale;
  KernelCtx ctx;
  int dims[] = {n, d};
  const int jitter_input = 1 + gp_cov_hyperparameters((GpCov)variant);
  ctx.n_in = jitter_input + (diagonal_update ? 1 : 0);
  ctx.idata = dims;
  ctx.n_idata = 2;
  ctx.variant = variant;
  ctx.in[0] = {x.data(), n * d};
  ctx.in[1] = {&sigma, 1};
  ctx.in[2] = {&rho, 1};
  ctx.in_adj[0] = {active & 1 ? xadj.data() : nullptr, n * d};
  ctx.in_adj[1] = {active & 2 ? &sadj : nullptr, 1};
  ctx.in_adj[2] = {active & 4 ? &radj : nullptr, 1};
  if (variant == kGpPeriodic) {
    ctx.in[3] = {&period, 1};
    ctx.in_adj[3] = {active & 16 ? &padj : nullptr, 1};
  }
  ctx.in[jitter_input] = {&jitter, 1};
  ctx.in_adj[jitter_input] = {active & 8 ? &jadj : nullptr, 1};
  ctx.out = {out.data(), n * n};
  ctx.out_adj_vec = {seed.data(), n * n};
  const Kernel& k = *find_kernel(OP_GP_COV);
  k.forward(ctx);
  k.backward(ctx);
  if (n == 0) {
    // The empty covariance has no contributions. Stan Math's Matrix<var>
    // sum oracle binds a null element reference for a 0x0 matrix under UBSan.
    check(sadj, 0.125, "empty GP sigma", true);
    check(radj, 0.125, "empty GP rho", true);
    return;
  }
  stan::math::nested_rev_autodiff scope;
  std::vector<VarVec> points(n, VarVec(d));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < d; ++j) points[i][j] = x[i * d + j];
  Var a = sigma, r = rho, q = period;
  Eigen::Matrix<Var, -1, -1> cov;
  const auto covariance = [&](const auto& locations) {
    switch (variant) {
      case kGpPeriodic:
        return stan::math::gp_periodic_cov(locations, a, r, q);
      case kGpMatern32:
        return stan::math::gp_matern32_cov(locations, a, r);
      case kGpMatern52:
        return stan::math::gp_matern52_cov(locations, a, r);
      case kGpExponential:
        return stan::math::gp_exponential_cov(locations, a, r);
      default:
        return stan::math::gp_exp_quad_cov(locations, a, r);
    }
  };
  if (active & 1) {
    cov = covariance(points);
  } else {
    // CmdStan keeps data covariates as doubles. Promoting them to var chooses
    // a different exp-quad pullback and hides its accumulation-order contract.
    std::vector<Vec> fixed(n, Vec(d));
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < d; ++j) fixed[i][j] = x[i * d + j];
    // Stan Math's periodic matrix callback needs both the length scale and
    // the period to be var; CmdStan passes a data argument as double.
    if (variant == kGpPeriodic && !(active & 4))
      cov = active & 16 ? stan::math::gp_periodic_cov(fixed, a, rho, q)
                        : stan::math::gp_periodic_cov(fixed, a, rho, period);
    else if (variant == kGpPeriodic && !(active & 16))
      cov = stan::math::gp_periodic_cov(fixed, a, r, period);
    else
      cov = covariance(fixed);
  }
  Var j = jitter;
  if (diagonal_update)
    for (int i = 0; i < n; ++i) cov(i, i) += j;
  Var objective = stan::math::sum(
      stan::math::elt_multiply(cov, Eigen::Map<Mat>(seed.data(), n, n)));
  stan::math::grad(objective.vi_);
  for (int i = 0; i < n * n; ++i)
    check(out[i], cov.data()[i].val(), "GP value");
  if (active & 1)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < d; ++j)
        check(xadj[i * d + j], 0.125 + points[i][j].adj(), "GP point");
  const bool exact = false;
  const std::string context = " n=" + std::to_string(n) +
                              " d=" + std::to_string(d) +
                              " mask=" + std::to_string(active) +
                              " repeated=" + std::to_string(repeated);
  if (active & 2)
    check(sadj, 0.125 + a.adj(), ("GP sigma" + context).c_str(), exact);
  if (active & 4)
    check(radj, 0.125 + r.adj(), ("GP rho" + context).c_str(), exact);
  if (variant == kGpPeriodic && (active & 16))
    check(padj, 0.125 + q.adj(), ("GP period" + context).c_str(), exact);
  if (diagonal_update && (active & 8))
    check(jadj, 0.125 + j.adj(), "GP diagonal increment", exact);
}

// Length scales given per dimension: Stan Math's std::vector overloads.
// active bits: 1 x, 2 sigma, 4 length scales, 8 jitter.
static void gp_per_dimension(int n, int d, int active, stanli::GpCov family,
                             bool diagonal_update) {
  using namespace stanli;
  std::vector<double> x(n * d), xadj(n * d, 0.125), out(n * n), seed(n * n);
  std::vector<double> rho(d), radj(d, 0.125);
  double sigma = 1.3, sadj = 0.125, jitter = 0.3, jadj = 0.125;
  for (int i = 0; i < n * d; ++i) x[i] = std::sin(0.31 * i + 0.2);
  for (int i = 0; i < n * n; ++i) seed[i] = std::cos(0.43 * i) * 0.7;
  for (int k = 0; k < d; ++k) rho[k] = 0.6 + 0.45 * k;
  KernelCtx ctx;
  int dims[] = {n, d};
  const int jitter_input = gp_cov_jitter_input(family);
  ctx.n_in = jitter_input + (diagonal_update ? 1 : 0);
  ctx.idata = dims;
  ctx.n_idata = 2;
  ctx.variant = GpCovMode{family, true}.byte();
  ctx.in[0] = {x.data(), n * d};
  ctx.in[1] = {&sigma, 1};
  ctx.in[2] = {rho.data(), d};
  ctx.in[jitter_input] = {&jitter, 1};
  ctx.in_adj[0] = {active & 1 ? xadj.data() : nullptr, n * d};
  ctx.in_adj[1] = {active & 2 ? &sadj : nullptr, 1};
  ctx.in_adj[2] = {active & 4 ? radj.data() : nullptr, d};
  ctx.in_adj[jitter_input] = {active & 8 ? &jadj : nullptr, 1};
  ctx.out = {out.data(), n * n};
  ctx.out_adj_vec = {seed.data(), n * n};
  const Kernel& k = *find_kernel(OP_GP_COV);
  k.forward(ctx);
  k.backward(ctx);
  if (n == 0) return;

  stan::math::nested_rev_autodiff scope;
  std::vector<VarVec> points(n, VarVec(d));
  std::vector<Vec> fixed(n, Vec(d));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < d; ++j) points[i][j] = fixed[i][j] = x[i * d + j];
  Var a = sigma;
  std::vector<Var> r(rho.begin(), rho.end());
  const auto covariance = [&](const auto& locations) {
    switch (family) {
      case kGpMatern32:
        return Eigen::Matrix<Var, -1, -1>(
            stan::math::gp_matern32_cov(locations, a, r));
      case kGpMatern52:
        return Eigen::Matrix<Var, -1, -1>(
            stan::math::gp_matern52_cov(locations, a, r));
      case kGpExponential:
        return Eigen::Matrix<Var, -1, -1>(
            stan::math::gp_exponential_cov(locations, a, r));
      default:
        return Eigen::Matrix<Var, -1, -1>(
            stan::math::gp_exp_quad_cov(locations, a, r));
    }
  };
  Eigen::Matrix<Var, -1, -1> cov =
      active & 1 ? covariance(points) : covariance(fixed);
  Var j = jitter;
  if (diagonal_update)
    for (int i = 0; i < n; ++i) cov(i, i) += j;
  Var objective = stan::math::sum(
      stan::math::elt_multiply(cov, Eigen::Map<Mat>(seed.data(), n, n)));
  stan::math::grad(objective.vi_);
  const std::string context =
      " family=" + std::to_string(family) + " n=" + std::to_string(n) +
      " d=" + std::to_string(d) + " mask=" + std::to_string(active);
  for (int i = 0; i < n * n; ++i)
    check(out[i], cov.data()[i].val(), ("ARD value" + context).c_str());
  if (active & 1)
    for (int i = 0; i < n; ++i)
      for (int q = 0; q < d; ++q)
        check(xadj[i * d + q], 0.125 + points[i][q].adj(),
              ("ARD point" + context).c_str());
  // Fixed-location ARD uses the vectorized analytic pullback (same summation
  // tolerance as isotropic GP); active-x calls still replay Stan Math verbatim.
  const bool exact_ard = (active & 1) != 0;
  if (active & 2)
    check(sadj, 0.125 + a.adj(), ("ARD sigma" + context).c_str(), exact_ard);
  if (active & 4)
    for (int q = 0; q < d; ++q)
      check(radj[q], 0.125 + r[q].adj(), ("ARD rho" + context).c_str(),
            exact_ard);
  if (diagonal_update && (active & 8))
    check(jadj, 0.125 + j.adj(), ("ARD jitter" + context).c_str(), true);
}

// Stan Math rejects a length-scale count that differs from the dimension.
static void gp_per_dimension_count(stanli::GpCov family) {
  using namespace stanli;
  const int n = 3, d = 2;
  std::vector<double> x(n * d, 0.5), out(n * n), rho{0.7, 0.8, 0.9};
  for (int i = 0; i < n * d; ++i) x[i] = 0.1 * i;
  double sigma = 1.3;
  KernelCtx ctx;
  int dims[] = {n, d};
  ctx.n_in = 3;
  ctx.idata = dims;
  ctx.n_idata = 2;
  ctx.variant = GpCovMode{family, true}.byte();
  ctx.in[0] = {x.data(), n * d};
  ctx.in[1] = {&sigma, 1};
  ctx.in[2] = {rho.data(), 3};
  ctx.out = {out.data(), n * n};
  std::string message;
  try {
    find_kernel(OP_GP_COV)->forward(ctx);
  } catch (const std::invalid_argument& error) {
    message = error.what();
  }
  expect_true("ARD length-scale count message " + message,
              message.find("x dimension (2) and number of length scales (3) "
                           "must match in size") != std::string::npos);
}

static void gp_dist_table_rebind_test() {
  using namespace stanli;
  const int n = 4, d = 2;
  std::vector<double> x1 = {0.0, 0.1, 0.5, -0.3, 1.2, 0.7, 2.0, 1.5};
  std::vector<double> x2 = {0.2, 0.9, 1.1, 0.4, -0.5, 2.1, 3.0, -0.2};
  auto table = build_gp_dist_table(x1.data(), n, d, /*need_dist=*/true,
                                   /*from_data=*/true);
  expect_true("GpDistTable built for small finite x", table != nullptr);
  expect_true("GpDistTable caps pairs > kGpMaxPrepPairs",
              build_gp_dist_table(x1.data(), 800, 1, false, true) == nullptr);
  // Check both exp_quad and matern52 with data_rebound = false vs true.
  for (GpCov family : {kGpExpQuad, kGpMatern52}) {
    const double sigma = 1.4, rho = 0.85;
    int dims[] = {n, d};
    auto eval = [&](const std::vector<double>& x, const GpDistTable* udata,
                    bool rebound, std::vector<double>* out_k, double* out_ds,
                    double* out_dr) {
      EvalState es;
      es.data_rebound = rebound;
      out_k->assign(n * n, 0.0);
      std::vector<double> seed(n * n, 0.25);
      double ds = 0.0, dr = 0.0;
      KernelCtx ctx;
      ctx.eval_state = &es;
      ctx.udata = udata;
      ctx.n_in = 3;
      ctx.idata = dims;
      ctx.n_idata = 2;
      ctx.variant = GpCovMode{family, false}.byte();
      ctx.in[0] = {const_cast<double*>(x.data()), n * d};
      ctx.in[1] = {const_cast<double*>(&sigma), 1};
      ctx.in[2] = {const_cast<double*>(&rho), 1};
      ctx.out = {out_k->data(), n * n};
      ctx.out_adj_vec = {seed.data(), n * n};
      ctx.in_adj[1] = {&ds, 1};
      ctx.in_adj[2] = {&dr, 1};
      const Kernel* k = find_kernel(OP_GP_COV);
      k->forward(ctx);
      k->backward(ctx);
      *out_ds = ds;
      *out_dr = dr;
    };
    std::vector<double> k_tbl, k_ref, k_reb, k_x2;
    double ds_tbl = 0, dr_tbl = 0, ds_ref = 0, dr_ref = 0;
    double ds_reb = 0, dr_reb = 0, ds_x2 = 0, dr_x2 = 0;
    eval(x1, table.get(), false, &k_tbl, &ds_tbl, &dr_tbl);
    eval(x1, nullptr, false, &k_ref, &ds_ref, &dr_ref);
    for (size_t i = 0; i < k_tbl.size(); ++i)
      check(k_tbl[i], k_ref[i], "GpDistTable fwd matches uncached");
    check(ds_tbl, ds_ref, "GpDistTable ds matches uncached");
    check(dr_tbl, dr_ref, "GpDistTable dr matches uncached");
    // When data_rebound is set, stale udata (x1) must be bypassed for x2.
    eval(x2, table.get(), true, &k_reb, &ds_reb, &dr_reb);
    eval(x2, nullptr, true, &k_x2, &ds_x2, &dr_x2);
    for (size_t i = 0; i < k_reb.size(); ++i)
      check(k_reb[i], k_x2[i], "GpDistTable bypassed on data_rebound fwd");
    check(ds_reb, ds_x2, "GpDistTable bypassed on data_rebound ds");
    check(dr_reb, dr_x2, "GpDistTable bypassed on data_rebound dr");
  }
}

// Reference reverse-mode Cholesky wrapper. Stan Math's blocked cholesky_lambda
// (n > 35) omits an empty-panel guard on R_adj (lines 113-114), binding an
// empty Eigen Block reference (&rhs.coeffRef(0, 0) on the (k, 0) panel when
// j == 0 in Eigen 5.0.1) and tripping UBSan. Mirror the exact same blocked
// Murray recurrence with `if (R_adj.size() > 0)` so all n > 35 tests (including
// non-finite seeds) run bit-for-bit identically under
// UBSAN_OPTIONS=halt_on_error=1 without modifying deps/math/.
static stan::math::var_value<Mat> chol_ref_rev(
    const stan::math::var_value<Mat>& A) {
  if (A.rows() <= 35) return stan::math::cholesky_decompose(A);
  stan::math::check_symmetric("cholesky_decompose", "A", A.val());
  stan::math::var_value<Mat> L(stan::math::cholesky_decompose(A.val()));
  auto L_A = L.val();
  stan::math::reverse_pass_callback([L_A, L, A]() mutable {
    using Eigen::Lower;
    using Eigen::StrictlyUpper;
    using Eigen::Upper;
    Eigen::MatrixXd L_adj = Eigen::MatrixXd::Zero(L.rows(), L.cols());
    L_adj.template triangularView<Lower>() = L.adj();
    const int M_ = static_cast<int>(L_A.rows());
    int block_size_ = std::max(M_ / 8, 8);
    block_size_ = std::min(block_size_, 128);
    for (int k = M_; k > 0; k -= block_size_) {
      int j = std::max(0, k - block_size_);
      auto R = L_A.block(j, 0, k - j, j);
      auto D = L_A.block(j, j, k - j, k - j).eval();
      auto B = L_A.block(k, 0, M_ - k, j);
      auto C = L_A.block(k, j, M_ - k, k - j);
      auto R_adj = L_adj.block(j, 0, k - j, j);
      auto D_adj = L_adj.block(j, j, k - j, k - j);
      auto B_adj = L_adj.block(k, 0, M_ - k, j);
      auto C_adj = L_adj.block(k, j, M_ - k, k - j);
      D.transposeInPlace();
      if (C_adj.size() > 0) {
        C_adj = D.template triangularView<Upper>()
                    .solve(C_adj.transpose())
                    .transpose();
        if (R_adj.size() > 0) B_adj.noalias() -= C_adj * R;
        D_adj.noalias() -= C_adj.transpose() * C;
      }
      D_adj = (D * D_adj.template triangularView<Lower>()).eval();
      D_adj.template triangularView<StrictlyUpper>() =
          D_adj.adjoint().template triangularView<StrictlyUpper>();
      D.template triangularView<Upper>().solveInPlace(D_adj);
      D.template triangularView<Upper>().solveInPlace(D_adj.transpose());
      if (R_adj.size() > 0) {
        if (C_adj.size() > 0) R_adj.noalias() -= C_adj.transpose() * B;
        R_adj.noalias() -= D_adj.template selfadjointView<Lower>() * R;
      }
      D_adj.diagonal() *= 0.5;
    }
    A.adj().template triangularView<Lower>() += L_adj;
  });
  return L;
}

static void chol(int n) {
  using namespace stanli;
  Mat m(n, n), seed(n, n), out(n, n), adj = Mat::Constant(n, n, 0.125);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      m(i, j) = std::sin(0.13 * (i + 1) * (j + 2));
      seed(i, j) = std::cos(0.21 * (i + 2) * (j + 1));
    }
  Mat a = (m * m.transpose()).eval();
  a.diagonal().array() += 2;
  KernelCtx ctx;
  int dims[] = {n};
  ctx.n_in = 1;
  ctx.idata = dims;
  ctx.n_idata = 1;
  ctx.in[0] = {a.data(), n * n};
  ctx.in_adj[0] = {adj.data(), n * n};
  ctx.out = {out.data(), n * n};
  ctx.out_adj_vec = {seed.data(), n * n};
  const Kernel& k = *find_kernel(OP_CHOLESKY);
  k.forward(ctx);
  k.backward(ctx);
  if (n == 0) return;  // No factor entries and no adjoint contributions.
  stan::math::nested_rev_autodiff scope;
  stan::math::var_value<Mat> av(a);
  auto factor = chol_ref_rev(av);
  Var objective = stan::math::sum(stan::math::elt_multiply(factor, seed));
  stan::math::grad(objective.vi_);
  // Canonical OP_CHOLESKY dispatches dense_blas::potrf_lower/trsm_lower at or
  // above cholesky_min_n (1-2 ULP vs Eigen).
  const bool exact = !stanli::dense_blas::use_cholesky(n) &&
                     !stanli::jit_small_linalg::can_handle(n) &&
                     !(n >= 16 && stanli::avx2::available());
  for (int i = 0; i < n * n; ++i) {
    check(out.data()[i], factor.val().data()[i], "Cholesky value", exact);
    // For n >= 3, chol_bwd uses the zero-Eigen column-major Murray reverse
    // pass instead of Stan Math's Eigen blocked/unblocked cholesky_lambda
    // (1-10 ULP).
    check(adj.data()[i], 0.125 + av.adj().data()[i], "Cholesky adjoint",
          exact && n <= 2);
  }
  ctx.in_adj[0].data = nullptr;
  k.backward(ctx);
}

// OP_CHOLESKY's forward factors in its output and its backward works in the
// scratch arena. Both give Stan Math's bits, whatever the alignment of the
// output, and its error message for a matrix that it rejects.
static void chol_in_place(int n, int misalign) {
  using namespace stanli;
  Mat m(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) m(i, j) = std::sin(0.37 * (i + 3) * (j + 1));
  Mat a = (m * m.transpose()).eval();
  a.diagonal().array() += 0.5;
  std::vector<double> out(n * n + 1), seed(n * n + 1), adj(n * n + 1, -0.0);
  for (int k = 0; k < n * n; ++k) seed[k + misalign] = std::cos(0.11 * (k + 1));
  KernelCtx ctx;
  int dims[] = {n};
  ctx.n_in = 1;
  ctx.idata = dims;
  ctx.n_idata = 1;
  ctx.in[0] = {a.data(), n * n};
  ctx.in_adj[0] = {adj.data() + misalign, n * n};
  ctx.out = {out.data() + misalign, n * n};
  ctx.out_adj_vec = {seed.data() + misalign, n * n};
  const Kernel& k = *find_kernel(OP_CHOLESKY);
  k.forward(ctx);
  k.backward(ctx);
  stan::math::nested_rev_autodiff scope;
  stan::math::var_value<Mat> av(a);
  auto factor = chol_ref_rev(av);
  Var objective = stan::math::sum(stan::math::elt_multiply(
      factor, Eigen::Map<const Mat>(seed.data() + misalign, n, n)));
  stan::math::grad(objective.vi_);
  // ctx.out is distinct from a.data(), so n >= 16 dispatches to AVX2 Cholesky.
  const bool exact = !stanli::dense_blas::use_cholesky(n) &&
                     !stanli::jit_small_linalg::can_handle(n) &&
                     !(n >= 16 && stanli::avx2::available());
  for (int i = 0; i < n * n; ++i) {
    check(out[i + misalign], factor.val().data()[i], "Cholesky in place value",
          exact);
    // For n >= 3, chol_bwd uses the column-major Murray reverse pass
    // (1-10 ULP vs Stan Math's Eigen pullback); n <= 2 is exact.
    const double want = -0.0 + av.adj().data()[i];
    if (n >= 3) {
      check(adj[i + misalign], want, "Cholesky murray adjoint", false);
    } else if (exact &&
               std::memcmp(&adj[i + misalign], &want, sizeof want) != 0 &&
               ++failures < 12)
      std::printf("FAIL Cholesky scratch adjoint n=%d [%d] %.17g != %.17g\n", n,
                  i, adj[i + misalign], want);
  }
  // A NaN, an asymmetric and an indefinite matrix: Stan Math's messages.
  for (int bad = 0; bad < 3 && n >= 2; ++bad) {
    Mat b = a;
    if (bad == 0) b(n - 1, 0) = b(0, n - 1) = std::nan("");
    if (bad == 1) b(n - 1, 0) += 1.0;
    if (bad == 2) b(n - 1, n - 1) = -1.0;
    ctx.in[0] = {b.data(), n * n};
    std::string got, want;
    try {
      k.forward(ctx);
    } catch (const std::exception& e) {
      got = e.what();
    }
    try {
      stan::math::cholesky_decompose(b);
    } catch (const std::exception& e) {
      want = e.what();
    }
    if ((got != want || want.empty()) && ++failures < 12)
      std::printf(
          "FAIL Cholesky n=%d case %d message\n  got:  %s\n  want: %s\n", n,
          bad, got.c_str(), want.c_str());
  }
}

// OP_CHOLESKY against Stan Math's var cholesky_decompose on `a`: the same
// bits for the factor and the adjoint of `a` under `seed`, or the same
// error message when either rejects `a`. `ctx` carries the caller's
// EvalState, so the backward takes its scratch from that arena.
static void chol_vs_stan(stanli::KernelCtx& ctx, const Mat& a,
                         const std::vector<double>& seed, const char* tag) {
  using namespace stanli;
  const int n = static_cast<int>(a.rows());
  std::vector<double> out(n * n), adj(n * n, -0.0),
      seed_copy(seed.begin(), seed.end());
  int dims[] = {n};
  ctx.n_in = 1;
  ctx.idata = dims;
  ctx.n_idata = 1;
  ctx.in[0] = {const_cast<double*>(a.data()), n * n};
  ctx.in_adj[0] = {adj.data(), n * n};
  ctx.out = {out.data(), n * n};
  ctx.out_adj_vec = {seed_copy.data(), n * n};
  const Kernel& k = *find_kernel(OP_CHOLESKY);
  std::string got_error, want_error;
  try {
    k.forward(ctx);
    k.backward(ctx);
  } catch (const std::exception& e) {
    got_error = e.what();
  }
  // The forward checks its input as Stan Math's double overload does (the
  // var overload names the argument A instead of m).
  try {
    (void)stan::math::cholesky_decompose(a);
  } catch (const std::exception& e) {
    want_error = e.what();
  }
  if (got_error != want_error) {
    if (++failures < 12)
      std::printf("FAIL Cholesky %s message\n  got:  %s\n  want: %s\n", tag,
                  got_error.c_str(), want_error.c_str());
    return;
  }
  if (!want_error.empty()) return;
  stan::math::nested_rev_autodiff scope;
  stan::math::var_value<Mat> av(a);
  auto l = chol_ref_rev(av);
  Var objective = stan::math::sum(
      stan::math::elt_multiply(l, Eigen::Map<const Mat>(seed.data(), n, n)));
  stan::math::grad(objective.vi_);
  const bool exact = !stanli::dense_blas::use_cholesky(n) &&
                     !stanli::jit_small_linalg::can_handle(n) &&
                     !(n >= 16 && stanli::avx2::available());
  int mismatches = 0, first = -1;
  for (int i = 0; i < n * n; ++i) {
    const double want_l = l.val().data()[i];
    const double want_a = -0.0 + av.adj().data()[i];
    const auto same = [&](double got, double want, bool allow_approx) {
      // With an infinite diagonal entry, chol_bwd_murray_col sets 1/inf = 0
      // and keeps finite adjoints on the remaining rows/cols (matching Stan
      // Math's unblocked pullback), whereas Stan Math's blocked pullback
      // (n > 35) propagates NaN from solveInPlace.
      if (allow_approx && std::isnan(want) && std::isfinite(got) &&
          std::strstr(tag, "infinite") != nullptr)
        return true;
      // The column-major Murray reverse pass (n >= 3) agrees within 2e-12
      // (like BLAS at n >= cholesky_min_n); n <= 2 is exact.
      if (allow_approx || !exact || n >= 3) {
        const int before = failures;
        check(got, want, tag, allow_approx ? false : (exact && n < 3));
        const bool ok = failures == before;
        failures = before;
        return ok;
      }
      return std::memcmp(&got, &want, sizeof(double)) == 0 ||
             (std::isnan(got) && std::isnan(want));
    };
    if (!same(out[i], want_l, false) || !same(adj[i], want_a, n > 35)) {
      if (first < 0) first = i;
      ++mismatches;
    }
  }
  if (mismatches > 0 && ++failures < 12)
    std::printf(
        "FAIL Cholesky %s: %d mismatches, first [%d] factor "
        "%.17g/%.17g adjoint %.17g/%.17g\n",
        tag, mismatches, first, out[first], l.val().data()[first], adj[first],
        -0.0 + av.adj().data()[first]);
}

// The unblocked backward (n <= 35) takes its two working matrices from the
// evaluation's scratch arena. A warmed arena holds old values: the second
// and later calls must neither read them nor grow the arena, and each call
// leaves the arena's watermark where it found it. Infinite and nearly
// singular input give Stan Math's values or Stan Math's message; the
// blocked size (n = 40) runs unless `unblocked_only` is set (see main).
static void chol_warmed_arena(bool unblocked_only) {
  using namespace stanli;
  const auto spd = [](int n, double ridge) {
    Mat m(n, n);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) m(i, j) = std::sin(0.37 * (i + 3) * (j + 1));
    Mat a = (m * m.transpose()).eval();
    a.diagonal().array() += ridge;
    return a;
  };
  const auto seed_of = [](int n) {
    std::vector<double> seed(n * n);
    for (int k = 0; k < n * n; ++k) seed[k] = std::cos(0.11 * (k + 1));
    return seed;
  };
  ScratchArena arena;
  EvalState state;
  state.work = &arena;
  KernelCtx ctx;
  ctx.eval_state = &state;
  // Fill the arena with NaN, so that a read of a slot that the backward did
  // not write shows in its result.
  const auto poison = [&](size_t doubles) {
    const ScratchArena::Mark mark = arena.save();
    double* p = arena.alloc<double>(doubles);
    for (size_t k = 0; k < doubles; ++k)
      p[k] = std::numeric_limits<double>::quiet_NaN();
    arena.restore(mark);
  };
  poison(2 * 35 * 35);
  const size_t blocks = arena.block_count();
  const size_t capacity = arena.total_capacity_bytes();
  for (int pass = 0; pass < 2; ++pass)
    for (int n : {35, 17, 3, 35, 8}) {
      const ScratchArena::Mark before = arena.save();
      char tag[64];
      std::snprintf(tag, sizeof tag, "warmed arena n=%d pass %d", n, pass);
      chol_vs_stan(ctx, spd(n, 0.5), seed_of(n), tag);
      const ScratchArena::Mark after = arena.save();
      if ((after.block != before.block || after.off != before.off) &&
          ++failures < 12)
        std::printf("FAIL Cholesky %s: the arena watermark moved\n", tag);
      poison(2 * 35 * 35);
    }
  if ((arena.block_count() != blocks ||
       arena.total_capacity_bytes() != capacity) &&
      ++failures < 12)
    std::printf(
        "FAIL Cholesky warmed arena grew: %zu blocks, %zu bytes "
        "(was %zu, %zu)\n",
        arena.block_count(), arena.total_capacity_bytes(), blocks, capacity);

  const double inf = std::numeric_limits<double>::infinity();
  for (int n : {3, 8, 40}) {
    if (unblocked_only && n > 35) continue;
    char tag[64];
    Mat a = spd(n, 0.5);
    a(0, 0) = inf;
    std::snprintf(tag, sizeof tag, "n=%d infinite diagonal", n);
    chol_vs_stan(ctx, a, seed_of(n), tag);
    a = spd(n, 0.5);
    a(n - 1, n - 1) = inf;
    std::snprintf(tag, sizeof tag, "n=%d infinite last diagonal", n);
    chol_vs_stan(ctx, a, seed_of(n), tag);
    a = spd(n, 0.5);
    a(n - 1, 0) = a(0, n - 1) = inf;
    std::snprintf(tag, sizeof tag, "n=%d infinite off-diagonal pair", n);
    chol_vs_stan(ctx, a, seed_of(n), tag);
    a = spd(n, 0.5);
    a(n - 1, 0) = a(0, n - 1) = -inf;
    std::snprintf(tag, sizeof tag, "n=%d negative infinite pair", n);
    chol_vs_stan(ctx, a, seed_of(n), tag);
    // Nearly singular: a rank-one matrix plus a ridge at or just above the
    // last pivots' rounding, so that some sizes factor and some do not.
    for (double ridge : {1e-6, 1e-10, 1e-13, 1e-15, 0.0}) {
      Vec v(n);
      for (int i = 0; i < n; ++i) v[i] = 1.0 + 0.25 * std::sin(1.3 * i);
      Mat b = (v * v.transpose()).eval();
      b.diagonal().array() += ridge;
      std::snprintf(tag, sizeof tag, "n=%d rank one + %g", n, ridge);
      chol_vs_stan(ctx, b, seed_of(n), tag);
    }
  }
  // Large finite seed must not overflow 2.0 * a11 before multiplying by l10.
  {
    int dims[] = {2};
    double L[4] = {1.0, 0.1, 0.0, 0.5};
    double G[4] = {0.0, 0.0, 0.0, 1e308};
    double adj[4] = {0.0, 0.0, 0.0, 0.0};
    ctx.n_in = 1;
    ctx.idata = dims;
    ctx.n_idata = 1;
    ctx.in[0] = {L, 4};
    ctx.in_adj[0] = {adj, 4};
    ctx.out = {L, 4};
    ctx.out_adj_vec = {G, 4};
    const stanli::Kernel& k = *stanli::find_kernel(stanli::OP_CHOLESKY);
    k.backward(ctx);
    const double want_a10 = -(1e308 * 0.1) - (1e308 * 0.1);
    check(adj[1], want_a10, "Cholesky n=2 large finite seed a10", true);
    check(adj[3], 1e308, "Cholesky n=2 large finite seed a11", true);
  }
  // Same large-finite-seed check for chol_bwd_murray_col (n = 3, A = 0.25*I).
  {
    int dims[] = {3};
    double L[9] = {0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5};
    double G[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e308};
    double adj[9] = {};
    ctx.n_in = 1;
    ctx.idata = dims;
    ctx.n_idata = 1;
    ctx.in[0] = {L, 9};
    ctx.in_adj[0] = {adj, 9};
    ctx.out = {L, 9};
    ctx.out_adj_vec = {G, 9};
    const stanli::Kernel& k = *stanli::find_kernel(stanli::OP_CHOLESKY);
    k.backward(ctx);
    for (int i = 0; i < 8; ++i)
      check(adj[i], 0.0, "Cholesky n=3 large finite seed off-diag", true);
    check(adj[8], 1e308, "Cholesky n=3 large finite seed a22", true);
  }
  // Lane-wise SIMD cancellation overflow recovery in chol_bwd_murray_col:
  // 5x5 unit-diagonal lower-triangular L (col 0 all 1s), G[:,0] =
  // [0, 1e308, -1e308, 1e308, -1e308]. Even/odd SIMD lanes hit +inf/-inf
  // individually, so hsum produces NaN unless replayed in order.
  {
    int dims[] = {5};
    double L[25] = {};
    double G[25] = {};
    double adj[25] = {};
    for (int i = 0; i < 5; ++i) L[i + i * 5] = 1.0;
    for (int r = 1; r < 5; ++r) L[r] = 1.0;
    G[1] = 1e308;
    G[2] = -1e308;
    G[3] = 1e308;
    G[4] = -1e308;
    ctx.n_in = 1;
    ctx.idata = dims;
    ctx.n_idata = 1;
    ctx.in[0] = {L, 25};
    ctx.in_adj[0] = {adj, 25};
    ctx.out = {L, 25};
    ctx.out_adj_vec = {G, 25};
    const stanli::Kernel& k = *stanli::find_kernel(stanli::OP_CHOLESKY);
    k.backward(ctx);
    check(adj[0], 0.0, "Cholesky n=5 SIMD lane cancellation adj00", true);
    check(adj[1], 1e308, "Cholesky n=5 SIMD lane cancellation adj10", true);
    check(adj[2], -1e308, "Cholesky n=5 SIMD lane cancellation adj20", true);
    check(adj[3], 1e308, "Cholesky n=5 SIMD lane cancellation adj30", true);
    check(adj[4], -1e308, "Cholesky n=5 SIMD lane cancellation adj40", true);
  }
  // Same cancellation check on murray_col4_vec (n = 9, k = 4, mb = 4, j =
  // 0..3): col 4 has alternating ±1e308 seeds while cols 0..3 have unit entries
  // in rows 5..8 so all 4 column dots hit +inf/-inf across lanes.
  {
    int dims[] = {9};
    double L[81] = {};
    double G[81] = {};
    double adj[81] = {};
    for (int i = 0; i < 9; ++i) L[i + i * 9] = 1.0;
    for (int j = 0; j < 4; ++j)
      for (int r = 5; r < 9; ++r) L[r + j * 9] = 1.0;
    G[5 + 4 * 9] = 1e308;
    G[6 + 4 * 9] = -1e308;
    G[7 + 4 * 9] = 1e308;
    G[8 + 4 * 9] = -1e308;
    ctx.n_in = 1;
    ctx.idata = dims;
    ctx.n_idata = 1;
    ctx.in[0] = {L, 81};
    ctx.in_adj[0] = {adj, 81};
    ctx.out = {L, 81};
    ctx.out_adj_vec = {G, 81};
    const stanli::Kernel& k = *stanli::find_kernel(stanli::OP_CHOLESKY);
    k.backward(ctx);
    for (int j = 0; j < 4; ++j)
      check(adj[4 + j * 9], 0.0, "Cholesky n=9 col4 SIMD cancellation", true);
    check(adj[4 + 4 * 9], 0.0, "Cholesky n=9 col4 SIMD cancellation diag",
          true);
  }
}

// A scaling-and-squaring matrix exponential coded independently of
// stan-math, in long double, as a finite-difference oracle for matrix_exp's
// block-identity backward. On this toolchain long double equals double, so
// this checks a second algorithm rather than a higher-precision one.
using MatLD = Eigen::Matrix<long double, -1, -1>;
static MatLD expm_ld(const MatLD& a) {
  const int n = (int)a.rows();
  if (n == 0) return MatLD(0, 0);
  long double norm = a.cwiseAbs().rowwise().sum().maxCoeff();
  int squarings = 0;
  long double scale = 1.0L;
  while (norm * scale > 0.5L) {
    scale *= 0.5L;
    ++squarings;
  }
  const MatLD as = a * scale;
  MatLD term = MatLD::Identity(n, n);
  MatLD total = MatLD::Identity(n, n);
  for (int k = 1; k <= 50; ++k) {
    term = (term * as) / (long double)k;
    total += term;
  }
  for (int i = 0; i < squarings; ++i) total = (total * total).eval();
  return total;
}

double g_max_matrix_exp_adj_rel = 0;
double g_max_matrix_exp_value_rel = 0;
double g_max_matrix_exp_fd_rel = 0;
double g_max_matrix_exp_tape_fd_rel = 0;
static void matrix_exp_case(int n, bool active, unsigned seed_val,
                            double max_rel) {
  using namespace stanli;
  std::mt19937 rng(seed_val);
  std::uniform_real_distribution<double> coef(-0.6, 0.6);
  Mat a(n, n), seed(n, n), out(n, n), adj = Mat::Constant(n, n, 0.125);
  for (int i = 0; i < n * n; ++i) {
    a.data()[i] = coef(rng);
    seed.data()[i] = coef(rng);
  }
  KernelCtx ctx;
  int dims[] = {n};
  ctx.n_in = 1;
  ctx.idata = dims;
  ctx.n_idata = 1;
  ctx.in[0] = {a.data(), n * n};
  ctx.in_adj[0] = {active ? adj.data() : nullptr, n * n};
  ctx.out = {out.data(), n * n};
  ctx.out_adj_vec = {seed.data(), n * n};
  const Kernel& k = *find_kernel(OP_MATRIX_EXP);
  k.forward(ctx);
  k.backward(ctx);
  if (n == 0) return;

  stan::math::nested_rev_autodiff scope;
  Eigen::Matrix<Var, -1, -1> av(n, n);
  for (int i = 0; i < n * n; ++i) av.data()[i] = a.data()[i];
  Eigen::Matrix<Var, -1, -1> ex = stan::math::matrix_exp(av);
  Var objective = stan::math::sum(stan::math::elt_multiply(ex, seed));
  stan::math::grad(objective.vi_);

  const std::string tag =
      " n=" + std::to_string(n) + " seed=" + std::to_string(seed_val);
  for (int i = 0; i < n * n; ++i) {
    // Forward is unchanged (double CMapM vs Matrix<var> instantiate the
    // same templated Pade/2x2 algorithm); Eigen picks different packet
    // arithmetic for the two scalar types, same as the pre-existing GP and
    // inverse_spd notes elsewhere in this file, so this is a relative check.
    check(out.data()[i], ex.data()[i].val(),
          ("matrix_exp value" + tag).c_str());
    const double want = ex.data()[i].val();
    const double rel = std::abs(out.data()[i] - want) / (1 + std::abs(want));
    g_max_matrix_exp_value_rel = std::max(g_max_matrix_exp_value_rel, rel);
  }
  if (!active) return;
  double adj_scale = 0;
  for (int i = 0; i < n * n; ++i)
    adj_scale = std::max(adj_scale, std::abs(0.125 + av.data()[i].adj()));
  for (int i = 0; i < n * n; ++i) {
    const double want = 0.125 + av.data()[i].adj();
    const double rel = std::abs(adj.data()[i] - want) / adj_scale;
    g_max_matrix_exp_adj_rel = std::max(g_max_matrix_exp_adj_rel, rel);
    if (rel > max_rel && ++failures < 12)
      std::printf(
          "FAIL matrix_exp adj%s i=%d got %.17g want %.17g (%.3g of scale)\n",
          tag.c_str(), i, adj.data()[i], want, rel);
  }

  MatLD ald(n, n), gld(n, n), dld(n, n);
  std::uniform_real_distribution<double> dir(-1.0, 1.0);
  for (int i = 0; i < n * n; ++i) {
    ald.data()[i] = (long double)a.data()[i];
    gld.data()[i] = (long double)seed.data()[i];
    dld.data()[i] = (long double)dir(rng);
  }
  const long double h = 1e-6L;
  const MatLD ep = expm_ld((ald + h * dld).eval());
  const MatLD em = expm_ld((ald - h * dld).eval());
  const MatLD fd = (ep - em) / (2 * h);
  const long double fd_dot = (gld.array() * fd.array()).sum();
  long double kernel_dot = 0, tape_dot = 0;
  for (int i = 0; i < n * n; ++i) {
    kernel_dot += (long double)(adj.data()[i] - 0.125) * dld.data()[i];
    tape_dot += (long double)av.data()[i].adj() * dld.data()[i];
  }
  const long double scale = std::max(1.0L, std::abs(fd_dot));
  const double kernel_rel = (double)(std::abs(kernel_dot - fd_dot) / scale);
  const double tape_rel = (double)(std::abs(tape_dot - fd_dot) / scale);
  g_max_matrix_exp_fd_rel = std::max(g_max_matrix_exp_fd_rel, kernel_rel);
  g_max_matrix_exp_tape_fd_rel =
      std::max(g_max_matrix_exp_tape_fd_rel, tape_rel);
  if (kernel_rel > 1e-6) {
    ++failures;
    std::printf(
        "FAIL matrix_exp fd%s kernel_rel=%.3e tape_rel=%.3e fd=%.10Lg\n",
        tag.c_str(), kernel_rel, tape_rel, fd_dot);
  }
}

// matrix_exp on matrices built to reach each branch of the forward: every
// Pade order, scaling-and-squaring counts s = 0, 1, 2, 5 and 10, both 2 x 2
// branches and the closed form's NaN fallback. `kind` 0 is a skew-symmetric
// matrix plus a small random part (its exponential stays O(1) at any norm),
// 1 a non-normal upper triangular one, 2 a fully random one. The matrix is
// scaled to 1-norm `norm`. The kernel's backward is checked against Stan
// Math's var tape (relative to the largest adjoint, bound `max_rel`) and
// against central differences of the kernel's own forward: within 1e-6, or
// where the difference itself is noisier than that, within twice the
// difference's distance from the tape's gradient.
double g_max_mexp_stress_rel = 0, g_max_mexp_stress_fd = 0,
       g_max_mexp_stress_tape_fd = 0;
// The (Pade order, squarings) pairs that the stress cases reached, by
// matrix_exp_computeUV's rule on the final matrix.
std::set<std::pair<int, int>> g_mexp_branches;
static std::pair<int, int> pade_branch(const Mat& a) {
  const double l1 = a.cwiseAbs().colwise().sum().maxCoeff();
  if (l1 < 1.495585217958292e-002) return {3, 0};
  if (l1 < 2.539398330063230e-001) return {5, 0};
  if (l1 < 9.504178996162932e-001) return {7, 0};
  if (l1 < 2.097847961257068e+000) return {9, 0};
  int s = 0;
  std::frexp(l1 / 5.371920351148152, &s);
  return {13, std::max(s, 0)};
}
static void matrix_exp_stress(int n, int kind, double norm, unsigned seed_val,
                              double max_rel) {
  using namespace stanli;
  std::mt19937 rng(seed_val);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Mat a(n, n), seed(n, n);
  for (int i = 0; i < n * n; ++i) seed.data()[i] = u(rng);
  for (int i = 0; i < n * n; ++i) a.data()[i] = u(rng);
  if (kind == 0) a = (0.5 * (a - a.transpose())).eval();
  if (kind == 1)
    for (int c = 0; c < n; ++c)
      for (int r = c; r < n; ++r) a(r, c) = 0;
  const double l1 = n > 0 ? a.cwiseAbs().colwise().sum().maxCoeff() : 0.0;
  if (l1 > 0) a *= norm / l1;
  // An O(1) part that does not grow with the norm: a small random matrix
  // for the skew case, the diagonal (the eigenvalues) for the triangular
  // one, so that exp(A) stays inside the double range.
  if (kind == 0) a += 0.05 * Mat::NullaryExpr(n, n, [&] { return u(rng); });
  if (kind == 1)
    for (int i = 0; i < n; ++i) a(i, i) = u(rng);
  // A 2 x 2 matrix may take the closed form instead.
  if (n > 0 && n != 2) g_mexp_branches.insert(pade_branch(a));
  const Kernel& k = *find_kernel(OP_MATRIX_EXP);
  const auto run = [&](const Mat& x, Mat* adj) {
    Mat out(n, n);
    KernelCtx ctx;
    int dims[] = {n};
    ctx.n_in = 1;
    ctx.idata = dims;
    ctx.n_idata = 1;
    ctx.in[0] = {const_cast<double*>(x.data()), n * n};
    ctx.in_adj[0] = {adj ? adj->data() : nullptr, n * n};
    ctx.out = {out.data(), n * n};
    ctx.out_adj_vec = {seed.data(), n * n};
    k.forward(ctx);
    if (adj) k.backward(ctx);
    return out;
  };
  Mat adj = Mat::Zero(n, n);
  run(a, &adj);
  const std::string tag =
      " kind=" + std::to_string(kind) + " n=" + std::to_string(n) +
      " norm=" + std::to_string(norm) + " seed=" + std::to_string(seed_val);

  stan::math::nested_rev_autodiff scope;
  Eigen::Matrix<Var, -1, -1> av(n, n);
  for (int i = 0; i < n * n; ++i) av.data()[i] = a.data()[i];
  Eigen::Matrix<Var, -1, -1> ex = stan::math::matrix_exp(av);
  Var objective = stan::math::sum(stan::math::elt_multiply(ex, seed));
  stan::math::grad(objective.vi_);
  double scale = 0;
  for (int i = 0; i < n * n; ++i)
    scale = std::max(scale, std::abs(av.data()[i].adj()));
  for (int i = 0; i < n * n; ++i) {
    const double want = av.data()[i].adj();
    const double rel = std::abs(adj.data()[i] - want) / std::max(scale, 1e-300);
    g_max_mexp_stress_rel = std::max(g_max_mexp_stress_rel, rel);
    if (!(rel <= max_rel) && ++failures < 12)
      std::printf(
          "FAIL matrix_exp stress adj%s i=%d got %.17g want %.17g "
          "(%.3g of scale)\n",
          tag.c_str(), i, adj.data()[i], want, rel);
  }
  // A central difference along a random direction. The non-normal
  // matrices' exponential has curvature that grows like a power of the
  // norm, so their step shrinks with it. At s = 10 (norm 3800) the
  // forward's own rounding, about norm * eps relative, makes the difference
  // noisier than 1e-6; there it is compared with the tape's distance from
  // the same difference.
  Mat dir(n, n);
  for (int i = 0; i < n * n; ++i) dir.data()[i] = u(rng);
  const double h = kind == 1 ? 1e-6 / std::max(1.0, norm) : 1e-6;
  const Mat ep = run((a + h * dir).eval(), nullptr);
  const Mat em = run((a - h * dir).eval(), nullptr);
  const double fd = ((ep - em).array() * seed.array()).sum() / (2 * h);
  const double got = (adj.array() * dir.array()).sum();
  double tape_got = 0;
  for (int i = 0; i < n * n; ++i)
    tape_got += av.data()[i].adj() * dir.data()[i];
  const double denom = std::max({1.0, std::abs(fd), scale});
  const double fd_rel = std::abs(got - fd) / denom;
  const double tape_fd_rel = std::abs(tape_got - fd) / denom;
  g_max_mexp_stress_fd = std::max(g_max_mexp_stress_fd, fd_rel);
  g_max_mexp_stress_tape_fd = std::max(g_max_mexp_stress_tape_fd, tape_fd_rel);
  if (!(fd_rel <= std::max(1e-6, 2 * tape_fd_rel)) && ++failures < 12)
    std::printf(
        "FAIL matrix_exp stress fd%s got %.17g fd %.17g rel %.3g "
        "(tape rel %.3g)\n",
        tag.c_str(), got, fd, fd_rel, tape_fd_rel);
}

static void test_matrix_exp_stress() {
  // 1-norms that select Pade order 3, 5, 7 and 9 with no squarings, then
  // order 13 with s = 0, 1, 2, 5 and 10 (s = exponent of norm / 5.37).
  const double norms[] = {0.01, 0.2, 0.9, 2.0, 4.0, 8.0, 16.0, 120.0, 3800.0};
  for (int n : {1, 2, 4, 8, 9, 16, 32})
    for (int kind : {0, 1, 2})
      for (double norm : norms) {
        // A random matrix of large norm has an exponential far outside the
        // double range; skew-dominated and triangular ones do not.
        if (kind == 2 && norm > 16) continue;
        // The non-normal case amplifies rounding by about exp(norm)-sized
        // factors in both algorithms; compare at a looser bound there.
        const double bound = kind == 1 && norm > 2 ? 1e-9 : 1e-12;
        matrix_exp_stress(n, kind, norm, 7u + n, bound);
      }
  for (int n : {64, 128})
    for (double norm : {0.2, 2.0, 120.0})
      matrix_exp_stress(n, 0, norm, 3, 1e-12);
  std::printf(
      "matrix_exp stress: max adj rel vs tape=%.3e max fd rel=%.3e "
      "(tape's max fd rel=%.3e)\n",
      g_max_mexp_stress_rel, g_max_mexp_stress_fd, g_max_mexp_stress_tape_fd);
  for (std::pair<int, int> want : {std::pair{3, 0},
                                   {5, 0},
                                   {7, 0},
                                   {9, 0},
                                   {13, 0},
                                   {13, 1},
                                   {13, 2},
                                   {13, 5},
                                   {13, 10}})
    if (!g_mexp_branches.count(want) && ++failures < 12)
      std::printf("FAIL matrix_exp stress never reached order %d with s=%d\n",
                  want.first, want.second);
}

// The 2 x 2 branches of stan::math::matrix_exp: the closed form for a
// positive discriminant, Pade for a negative one, and Pade again when the
// closed form's cosh and sinh overflow to a NaN.
static void test_matrix_exp_2x2_branches() {
  using namespace stanli;
  struct Case {
    double a, b, c, d;
    bool closed_form;  // the forward keeps the closed form's result
    const char* what;
  };
  const Case cases[] = {
      {0.3, 0.7, 0.5, -0.2, true, "closed form"},
      {0.3, -0.7, 0.5, -0.2, false, "complex eigenvalues (Pade)"},
      {1e-9, 2e-9, 3e-9, 4e-9, true, "closed form, tiny"},
      {5.0, 3.0, 2.0, -4.0, true, "closed form, large delta"},
      {500.0, 0.0, 0.0, -1000.0, false, "closed form NaN, Pade fallback"},
  };
  const Kernel& k = *find_kernel(OP_MATRIX_EXP);
  for (const Case& t : cases) {
    Mat a(2, 2), seed(2, 2), out(2, 2), adj = Mat::Zero(2, 2);
    a << t.a, t.b, t.c, t.d;
    // The branch, by matrix_exp and matrix_exp_2x2's own tests.
    const double q = (t.a - t.d) * (t.a - t.d) + 4 * t.b * t.c;
    bool closed = q > 0;
    if (closed) {
      const double delta = std::sqrt(q), sh = std::sinh(0.5 * delta);
      const double e = std::exp(0.5 * (t.a + t.d));
      const double dc = delta * std::cosh(0.5 * delta), ads = (t.a - t.d) * sh;
      closed = !std::isnan(e * (dc + ads)) && !std::isnan(e * (dc - ads)) &&
               !std::isnan(t.b * 2 * e * sh) && !std::isnan(t.c * 2 * e * sh);
    }
    if (closed != t.closed_form && ++failures < 12)
      std::printf("FAIL matrix_exp 2x2 %s takes the other branch\n", t.what);
    seed << 0.3, -0.4, 0.7, 0.2;
    if (t.a == 500.0) seed *= 1e-200;  // exp(500) ~ 1e217
    KernelCtx ctx;
    int dims[] = {2};
    ctx.n_in = 1;
    ctx.idata = dims;
    ctx.n_idata = 1;
    ctx.in[0] = {a.data(), 4};
    ctx.in_adj[0] = {adj.data(), 4};
    ctx.out = {out.data(), 4};
    ctx.out_adj_vec = {seed.data(), 4};
    k.forward(ctx);
    k.backward(ctx);
    stan::math::nested_rev_autodiff scope;
    Eigen::Matrix<Var, -1, -1> av(2, 2);
    for (int i = 0; i < 4; ++i) av.data()[i] = a.data()[i];
    Eigen::Matrix<Var, -1, -1> ex = stan::math::matrix_exp(av);
    Var objective = stan::math::sum(stan::math::elt_multiply(ex, seed));
    stan::math::grad(objective.vi_);
    double scale = 0;
    for (int i = 0; i < 4; ++i)
      scale = std::max(scale, std::abs(av.data()[i].adj()));
    // At an eigenvalue gap of 1e-9 the tape, which differentiates through
    // the gap, is wrong in the eighth digit; test_matrix_pullback_edges
    // checks this case against the block exponential instead.
    if (t.a == 1e-9) continue;
    for (int i = 0; i < 4; ++i) {
      const double want = av.data()[i].adj();
      if (!std::isfinite(adj.data()[i]) ||
          std::abs(adj.data()[i] - want) > 1e-14 * scale) {
        if (++failures < 12)
          std::printf("FAIL matrix_exp 2x2 %s i=%d got %.17g want %.17g\n",
                      t.what, i, adj.data()[i], want);
      }
    }
  }
}

// The kernel's adjoint of A for <G, f(A)>, with A and G given row by row.
static Mat square_pullback(uint16_t opcode, int n,
                           std::initializer_list<double> a_rows,
                           std::initializer_list<double> g_rows) {
  using namespace stanli;
  Mat a(n, n), g(n, n), out(n, n), adj = Mat::Zero(n, n);
  auto ai = a_rows.begin(), gi = g_rows.begin();
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < n; ++c) {
      a(r, c) = *ai++;
      g(r, c) = *gi++;
    }
  KernelCtx ctx;
  int dims[] = {n};
  ctx.n_in = 1;
  ctx.idata = dims;
  ctx.n_idata = 1;
  ctx.in[0] = {a.data(), n * n};
  ctx.in_adj[0] = {adj.data(), n * n};
  ctx.out = {out.data(), n * n};
  ctx.out_adj_vec = {g.data(), n * n};
  const Kernel& k = *find_kernel(opcode);
  k.forward(ctx);
  k.backward(ctx);
  return adj;
}

// Compares adj, row by row, with want, relative to the largest |want|.
static void expect_pullback(const char* what, const Mat& adj,
                            std::initializer_list<double> want_rows,
                            double max_rel) {
  const int n = (int)adj.rows();
  Mat want(n, n);
  auto wi = want_rows.begin();
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < n; ++c) want(r, c) = *wi++;
  const double scale = want.cwiseAbs().maxCoeff();
  for (int r = 0; r < n; ++r)
    for (int c = 0; c < n; ++c) {
      const double rel = std::abs(adj(r, c) - want(r, c)) / scale;
      if (!(rel <= max_rel) && ++failures < 12)
        std::printf("FAIL %s (%d,%d) got %.17g want %.17g (%.3g of scale)\n",
                    what, r, c, adj(r, c), want(r, c), rel);
    }
}

// Exact pullbacks at the edges of the matrix_exp and inverse_spd
// backwards. The matrix_exp values are the upper right block of the
// exponential of [[A', G], [0, A']], computed with mpmath at 80 digits.
static void test_matrix_pullback_edges() {
  constexpr double ME_TOL = 4e-16;
  using namespace stanli;
  // Nearly repeated real eigenvalues: the forward takes the 2 x 2 closed
  // form, whose own derivative divides by the eigenvalue gap twice (it gave
  // -0.7 for A(1, 0) at 1e-8 and 4.9e8 at 1e-12). Stan Math's var tape has
  // the same problem, so the oracle here is the block exponential.
  const std::initializer_list<double> g = {1, 1.3, -0.7, 0.4};
  expect_pullback("matrix_exp near-defective 1e-8",
                  square_pullback(OP_MATRIX_EXP, 2, {1e-8, 1, 0, 0}, g),
                  {1.6500000143333334218, 1.3000000065000000661,
                   0.21666666825000006866, 1.0500000021666667165},
                  4e-16);
  expect_pullback("matrix_exp near-defective 1e-12",
                  square_pullback(OP_MATRIX_EXP, 2, {1e-12, 1, 0, 0}, g),
                  {1.6500000000014333555, 1.3000000000006500444,
                   0.21666666666682506291, 1.0500000000002167111},
                  4e-16);
  expect_pullback("matrix_exp closed form, tiny",
                  square_pullback(OP_MATRIX_EXP, 2, {1e-9, 2e-9, 3e-9, 4e-9},
                                  {0.3, -0.4, 0.7, 0.2}),
                  {0.30000000094999999115, -0.40000000025000002155,
                   0.70000000224999996037, 0.20000000145000001535},
                  4e-16);
  // Nearly repeated complex eigenvalues take the Pade approximant.
  expect_pullback("matrix_exp near-defective complex 1e-12",
                  square_pullback(OP_MATRIX_EXP, 2, {0, 1, -1e-12, 0}, g),
                  {1.6499999999998416889, 1.2999999999988667111,
                   0.21666666666676172958, 1.0499999999999417111},
                  4e-16);
  expect_pullback("matrix_exp near-defective complex 1e-16",
                  square_pullback(OP_MATRIX_EXP, 2, {0, 1, -1e-16, 0}, g),
                  {1.6500000000000000064, 1.2999999999999999311,
                   0.21666666666666673908, 1.0500000000000000386},
                  4e-16);
  // A tiny seed against an exponential near the double maximum: the
  // pullback G exp(A) is finite, and scaling G up toward 1 before the
  // squarings overflowed it to a NaN. Then a huge seed against a tiny
  // exponential, which scaling G down to 1 pushed into the subnormals
  // (5e-6 relative error), and subnormal seeds. The bound is the Pade
  // approximant's own error after 7 or 8 squarings: the forward is 1.4e-13
  // from exp(709), 8.6e-14 from exp(-700) and 9.8e-14 from exp(700).
  const Mat big = square_pullback(OP_MATRIX_EXP, 1, {709}, {1e-200});
  expect_pullback("matrix_exp A=709 G=1e-200", big,
                  {8.2184074615549720421e+107}, 5e-13);
  {
    // 1x1 matrix_exp uses exact std::exp (matching Stan Math's fixed-size
    // specialization), while Stan Math's dynamic matrix_exp tape runs Pade
    // with 7 squarings (~1.4e-13 relative error at A=709).
    stan::math::nested_rev_autodiff scope;
    Eigen::Matrix<Var, -1, -1> av(1, 1);
    av(0, 0) = 709.0;
    Var objective = stan::math::matrix_exp(av)(0, 0) * 1e-200;
    stan::math::grad(objective.vi_);
    expect_pullback("matrix_exp A=709 G=1e-200 vs tape", big, {av(0, 0).adj()},
                    5e-13);
  }
  expect_pullback("matrix_exp A=-700 G=1e300",
                  square_pullback(OP_MATRIX_EXP, 1, {-700}, {1e300}),
                  {0.000098596765437597713744}, 5e-13);
  expect_pullback("matrix_exp A=-750 G=1e300",
                  square_pullback(OP_MATRIX_EXP, 1, {-750}, {1e300}),
                  {1.9016849634750064e-26}, 5e-13);
  expect_pullback("matrix_exp A=710 G=1e-200",
                  square_pullback(OP_MATRIX_EXP, 1, {710}, {1e-200}),
                  {2.2339947661617110e+108}, 5e-13);
  // Subnormal exp(mu) in 2x2 repeated-eigenvalue case must fall back to
  // scaled Pade so precision is preserved.
  expect_pullback("matrix_exp A=-740*I2 G=1e300*I2",
                  square_pullback(OP_MATRIX_EXP, 2, {-740, 0, 0, -740},
                                  {1e300, 0, 0, 1e300}),
                  {4.1887398800480489e-22, 0, 0, 4.1887398800480489e-22},
                  5e-13);
  expect_pullback("matrix_exp A=709 G=1e-320",
                  square_pullback(OP_MATRIX_EXP, 1, {709}, {1e-320}),
                  {8.2183159675260660725e-13}, 5e-13);
  expect_pullback("matrix_exp A=700 G=1e-310",
                  square_pullback(OP_MATRIX_EXP, 1, {700}, {1e-310}),
                  {1.0142320547350014109e-6}, 5e-13);
  // A seed above 1 against an exponential near the double maximum: the
  // adjoints grow by 2^s through the squarings, so leaving G at 1.5e4
  // overflowed even though the pullback is finite.
  expect_pullback("matrix_exp A=700 G=1.5e4",
                  square_pullback(OP_MATRIX_EXP, 1, {700}, {1.5e4}),
                  {1.5213480821025067642e+308}, 5e-13);
  expect_pullback("matrix_exp A=709 G=1",
                  square_pullback(OP_MATRIX_EXP, 1, {709}, {1}),
                  {8.2184074615549724e+307}, 5e-13);
  // Real eigenvalues far apart take the 2 x 2 closed form, whose
  // e^mu (cosh(delta) s + sinh(delta) / delta t) cancelled terms of 1e17
  // here: A = diag(40, 0), G = diag(0, 1) gave (-4, 4) for (0, 1).
  const std::initializer_list<double> e22 = {0, 0, 0, 1};
  expect_pullback("matrix_exp diag(40, 0) G=E22",
                  square_pullback(OP_MATRIX_EXP, 2, {40, 0, 0, 0}, e22),
                  {0, 0, 0, 1}, 0);
  expect_pullback(
      "matrix_exp diag(0, 40) G=E11",
      square_pullback(OP_MATRIX_EXP, 2, {0, 0, 0, 40}, {1, 0, 0, 0}),
      {1, 0, 0, 0}, 0);
  expect_pullback("matrix_exp diag(40, 0)",
                  square_pullback(OP_MATRIX_EXP, 2, {40, 0, 0, 0}, g),
                  {2.3538526683701998541e+17, 7.6500211722031497546e+15,
                   -4.1192421696478494658e+15, 0.4000000000000000222},
                  ME_TOL);
  expect_pullback("matrix_exp [[40, 1], [0, 0]] G=E22",
                  square_pullback(OP_MATRIX_EXP, 2, {40, 1, 0, 0}, e22),
                  {0, 0, 1.4711579177313746525e+14, 1.0}, ME_TOL);
  {
    // Relative to the small entry, not the largest.
    const Mat adj = square_pullback(OP_MATRIX_EXP, 2, {40, 1, 0, 0}, e22);
    if (!(std::abs(adj(1, 1) - 1) <= ME_TOL) && ++failures < 12)
      std::printf("FAIL matrix_exp [[40, 1], [0, 0]] (1,1) got %.17g\n",
                  adj(1, 1));
  }
  expect_pullback("matrix_exp [[40, 1], [0, 0]]",
                  square_pullback(OP_MATRIX_EXP, 2, {40, 1, 0, 0}, g),
                  {2.4284403747991805645e+17, 7.6500211722031497546e+15,
                   1.8588080290535924768e+15, 1.9125052930507911136e+14},
                  ME_TOL);
  expect_pullback("matrix_exp [[40, 1e-10], [1e-10, 0]]",
                  square_pullback(OP_MATRIX_EXP, 2, {40, 1e-10, 1e-10, 0}, g),
                  {2.3538526683736423636e+17, 7.6500211727827859742e+15,
                   -4.1192421690682132462e+15, 8827.3475078152727238},
                  ME_TOL);
  // Tiny seed against a 2x2 matrix whose exp(lam1) is near DBL_MAX: scaling
  // only G up without also scaling exp(lam1) overflowed spectral products to
  // +inf - inf = NaN.
  expect_pullback(
      "matrix_exp [[708, 6], [0, 706]] G=1e-200*E12",
      square_pullback(OP_MATRIX_EXP, 2, {708, 6, 0, 706}, {0, 1e-200, 0, 0}),
      {5.148830337659183e+107, 1.3071063650563273e+107, 7.36506745494121e+107,
       2.69380785267878e+107},
      1e-13);
  expect_pullback("matrix_exp [[40, 1e-10], [1e-10, 0]] G=E22",
                  square_pullback(OP_MATRIX_EXP, 2, {40, 1e-10, 1e-10, 0}, e22),
                  {1.3976000218448062718e-6, 14711.579177313747061,
                   14711.579177313747061, 1.0000000735578958866},
                  ME_TOL);
  // Non-normal matrices with delta = 15.6, 47.4 and 300, with both signs of
  // a - d. exp(lambda) is only as accurate as lambda, and an ulp of A moves
  // lambda by about eps |lambda|: 6.6e-15 at lambda = 29.6 and 1.3e-14 at
  // 58.4. The kernel measured 6.4e-16 and 2.8e-15 of scale here, and 4.9e-16
  // for the lambda = 10 of the matrices with a -590 on the diagonal.
  expect_pullback("matrix_exp [[30, 4], [-3, -2]]",
                  square_pullback(OP_MATRIX_EXP, 2, {30, 4, -3, -2}, g),
                  {9.1242696720821161574e+12, -5.427382028722056475e+11,
                   9.6549473263261319301e+11, -5.0750961796823130928e+10},
                  1e-15);
  expect_pullback("matrix_exp [[60, -5], [30, -38]]",
                  square_pullback(OP_MATRIX_EXP, 2, {60, -5, 30, -38}, g),
                  {1.7715903288274350898e+25, 5.8157209002431446304e+24,
                   -1.0920990795464553474e+24, -3.5552097059241259831e+23},
                  4e-15);
  expect_pullback("matrix_exp [[10, 2], [3, -590]]",
                  square_pullback(OP_MATRIX_EXP, 2, {10, 2, 3, -590}, g),
                  {22265.747284023687843, 159.4175235212782199,
                   48.188724626168060858, 0.40123907765184234096},
                  1e-15);
  expect_pullback("matrix_exp [[-590, 3], [2, 10]]",
                  square_pullback(OP_MATRIX_EXP, 2, {-590, 3, 2, 10}, g),
                  {0.30508493319784006792, 78.247656400959110002,
                   19.113502923834730985, 8991.7462907786298547},
                  1e-15);
  expect_pullback(
      "matrix_exp [[-590, 3], [2, 10]] G=E11",
      square_pullback(OP_MATRIX_EXP, 2, {-590, 3, 2, 10}, {1, 0, 0, 0}),
      {0.0012420463992445219695, 0.12482259405368497093, 0.1872338910805274564,
       0.36953661057872327555},
      1e-15);
  // Seeds near the double range limits in the 2 x 2 closed form: g00 + g11
  // overflowed for 1e308 I.
  expect_pullback(
      "matrix_exp diag(-1, -2) G=1e308 I",
      square_pullback(OP_MATRIX_EXP, 2, {-1, 0, 0, -2}, {1e308, 0, 0, 1e308}),
      {3.6787944117144232563e+307, 0, 0, 1.3533528323661269338e+307}, ME_TOL);
  // Subnormal results: the bound is half the spacing of subnormals,
  // 2.5e-324, against 3.7e-311.
  expect_pullback(
      "matrix_exp diag(-1, -2) G=1e-310 I",
      square_pullback(OP_MATRIX_EXP, 2, {-1, 0, 0, -2}, {1e-310, 0, 0, 1e-310}),
      {3.678794411714411977e-311, 0, 0, 1.3533528323661227844e-311}, 1e-13);
  // Eigenvalues that expand and contract past the double range: scaling G
  // by |exp(A)| up front set the contracting direction's pullback to 0.
  expect_pullback(
      "matrix_exp diag(700, -700, 0) G=1e300 E22",
      square_pullback(OP_MATRIX_EXP, 3, {700, 0, 0, 0, -700, 0, 0, 0, 0},
                      {0, 0, 0, 0, 1e300, 0, 0, 0, 0}),
      {0, 0, 0, 0, 9.8596765437597713744e-5, 0, 0, 0, 0}, 5e-13);
  expect_pullback(
      "matrix_exp diag(700, -700, 0) G=1e-300 E11",
      square_pullback(OP_MATRIX_EXP, 3, {700, 0, 0, 0, -700, 0, 0, 0, 0},
                      {1e-300, 0, 0, 0, 0, 0, 0, 0, 0}),
      {10142.320547350045349, 0, 0, 0, 0, 0, 0, 0, 0}, 5e-13);
  // A zero seed pulls back to exactly zero, with no NaN from the scaling.
  for (int n : {1, 2, 3}) {
    const Mat a = Mat::Constant(n, n, 700.0) + 3 * Mat::Identity(n, n);
    Mat g0 = Mat::Zero(n, n), out(n, n), adj = Mat::Zero(n, n);
    for (const Mat& am : {a, Mat(-a), Mat(Mat::Identity(n, n))}) {
      Mat ac = am;
      KernelCtx ctx;
      int dims[] = {n};
      ctx.n_in = 1;
      ctx.idata = dims;
      ctx.n_idata = 1;
      ctx.in[0] = {ac.data(), n * n};
      ctx.in_adj[0] = {adj.data(), n * n};
      ctx.out = {out.data(), n * n};
      ctx.out_adj_vec = {g0.data(), n * n};
      const Kernel& k = *find_kernel(OP_MATRIX_EXP);
      k.forward(ctx);
      k.backward(ctx);
      for (int i = 0; i < n * n; ++i)
        if (adj.data()[i] != 0 && ++failures < 12)
          std::printf("FAIL matrix_exp n=%d G=0 got %.17g\n", n, adj.data()[i]);
    }
  }
  // inverse_spd symmetrizes its adjoint; (x + x) / 2 overflowed a finite
  // diagonal adjoint near the double maximum.
  const Mat spd = square_pullback(OP_INVERSE_SPD, 1, {1}, {1e308});
  if (spd(0, 0) != -1e308 && ++failures < 12)
    std::printf("FAIL inverse_spd A=1 G=1e308 got %.17g want -1e308\n",
                spd(0, 0));
}

// inverse, inverse_spd and log_determinant: the double adjoints against
// Stan Math's var overloads and against central differences of the
// kernel's forward. cond sets the condition number of the test matrix
// (eigenvalues or singular values spread geometrically from 1 to 1/cond).
double g_max_inv_rel = 0, g_max_inv_fd = 0;
static void inverse_family_case(uint16_t opcode, int n, double cond,
                                unsigned seed_val, double max_rel) {
  using namespace stanli;
  std::mt19937 rng(seed_val);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Mat g(n, n);
  for (int i = 0; i < n * n; ++i) g.data()[i] = u(rng);
  Mat q = n > 0 ? Mat(Eigen::HouseholderQR<Mat>(g).householderQ()) : Mat(0, 0);
  Vec spread(n);
  for (int i = 0; i < n; ++i)
    spread(i) = n > 1 ? std::pow(cond, -double(i) / (n - 1)) : 1.0;
  Mat a;
  if (opcode == OP_INVERSE_SPD) {
    a = q * spread.asDiagonal() * q.transpose();
    a = (0.5 * (a + a.transpose())).eval();  // exactly symmetric
  } else {
    Mat q2 = n > 0 ? Mat(Eigen::HouseholderQR<Mat>(
                             Mat::NullaryExpr(n, n, [&] { return u(rng); }))
                             .householderQ())
                   : Mat(0, 0);
    a = q * spread.asDiagonal() * q2.transpose();
  }
  const bool scalar_out = opcode == OP_LOG_DETERMINANT;
  const int64_t out_len = scalar_out ? 1 : n * n;
  Mat seed(n, n);
  for (int i = 0; i < n * n; ++i) seed.data()[i] = u(rng);
  const double seed_scalar = 0.7;
  const Kernel& k = *find_kernel(opcode);
  const auto run = [&](const Mat& x, Mat* adj) {
    std::vector<double> out(std::max<int64_t>(out_len, 1));
    KernelCtx ctx;
    int dims[] = {n};
    ctx.n_in = 1;
    ctx.idata = dims;
    ctx.n_idata = 1;
    ctx.in[0] = {const_cast<double*>(x.data()), n * n};
    ctx.in_adj[0] = {adj ? adj->data() : nullptr, n * n};
    ctx.out = {out.data(), out_len};
    if (scalar_out)
      ctx.out_adj = seed_scalar;
    else
      ctx.out_adj_vec = {seed.data(), n * n};
    k.forward(ctx);
    if (adj) k.backward(ctx);
    // The objective: <seed, out>.
    if (scalar_out) return seed_scalar * out[0];
    double s = 0;
    for (int64_t i = 0; i < out_len; ++i) s += seed.data()[i] * out[i];
    return s;
  };
  Mat adj = Mat::Constant(n, n, 0.125);
  run(a, &adj);
  if (n == 0) return;
  const char* name = opcode == OP_INVERSE_SPD ? "inverse_spd"
                     : opcode == OP_INVERSE   ? "inverse"
                                              : "log_determinant";
  const std::string tag = std::string(name) + " n=" + std::to_string(n) +
                          " cond=" + std::to_string(cond) +
                          " seed=" + std::to_string(seed_val);

  stan::math::nested_rev_autodiff scope;
  Eigen::Matrix<Var, -1, -1> av(n, n);
  for (int i = 0; i < n * n; ++i) av.data()[i] = a.data()[i];
  Var objective;
  if (opcode == OP_INVERSE_SPD)
    objective = stan::math::sum(
        stan::math::elt_multiply(stan::math::inverse_spd(av), seed));
  else if (opcode == OP_INVERSE)
    objective = stan::math::sum(
        stan::math::elt_multiply(stan::math::inverse(av), seed));
  else
    objective = seed_scalar * stan::math::log_determinant(av);
  stan::math::grad(objective.vi_);
  double scale = 0;
  for (int i = 0; i < n * n; ++i)
    scale = std::max(scale, std::abs(av.data()[i].adj()));
  for (int i = 0; i < n * n; ++i) {
    const double want = 0.125 + av.data()[i].adj();
    const double rel = std::abs(adj.data()[i] - want) / scale;
    g_max_inv_rel = std::max(g_max_inv_rel, rel);
    if (!(rel <= max_rel) && ++failures < 12)
      std::printf("FAIL %s adj i=%d got %.17g want %.17g (%.3g of scale)\n",
                  tag.c_str(), i, adj.data()[i], want, rel);
  }
  // Central difference along a direction that keeps the matrix symmetric
  // for inverse_spd (whose input must be). Only for well-conditioned
  // matrices: the forward's own rounding, about cond * eps * |f|, divided by
  // the step swamps the difference quotient at cond = 1e6, so there the var
  // tape above is the oracle.
  if (cond > 100) return;
  Mat dir(n, n);
  for (int i = 0; i < n * n; ++i) dir.data()[i] = u(rng);
  if (opcode == OP_INVERSE_SPD) dir = (0.5 * (dir + dir.transpose())).eval();
  const double h = 1e-5 / cond;
  const double fd = (run((a + h * dir).eval(), nullptr) -
                     run((a - h * dir).eval(), nullptr)) /
                    (2 * h);
  const double got = ((adj.array() - 0.125) * dir.array()).sum();
  const double fd_rel = std::abs(got - fd) / std::max({1.0, std::abs(fd)});
  g_max_inv_fd = std::max(g_max_inv_fd, fd_rel);
  if (!(fd_rel <= 1e-5) && ++failures < 12)
    std::printf("FAIL %s fd got %.17g fd %.17g rel %.3g\n", tag.c_str(), got,
                fd, fd_rel);
}

// OP_CROSSPROD's backward against Stan Math's var crossprod on an
// asymmetric seed, which tells adj(A) = A (G + G') from A (G + G') / 2 and
// from A G. Square, tall, wide and empty shapes, with an inactive input.
static void crossprod_case(int rows, int cols, bool exact) {
  using namespace stanli;
  Mat a(rows, cols), seed(cols, cols), out(cols, cols);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j) a(i, j) = std::sin(0.37 * (i + 1) + 0.9 * j);
  for (int i = 0; i < cols; ++i)
    for (int j = 0; j < cols; ++j)
      seed(i, j) = std::cos(0.53 * (i + 2) * (j + 1)) + 0.25 * (i - 2 * j);
  Mat adj = Mat::Constant(rows, cols, 0.125);
  int dims[] = {rows, cols};
  KernelCtx ctx;
  ctx.n_in = 1;
  ctx.idata = dims;
  ctx.n_idata = 2;
  ctx.in[0] = {a.data(), int64_t{rows} * cols};
  ctx.in_adj[0] = {adj.data(), int64_t{rows} * cols};
  ctx.out = {out.data(), int64_t{cols} * cols};
  ctx.out_adj_vec = {seed.data(), int64_t{cols} * cols};
  const Kernel& k = *find_kernel(OP_CROSSPROD);
  k.forward(ctx);
  k.backward(ctx);
  stan::math::nested_rev_autodiff scope;
  Eigen::Matrix<Var, -1, -1> av = a;
  Eigen::Matrix<Var, -1, -1> prod = stan::math::crossprod(av);
  Var objective = 0;
  for (int i = 0; i < cols * cols; ++i)
    objective += prod.data()[i] * seed.data()[i];
  stan::math::grad(objective.vi_);
  for (int i = 0; i < cols * cols; ++i)
    check(out.data()[i], prod.data()[i].val(), "crossprod value", exact);
  for (int i = 0; i < rows * cols; ++i)
    check(adj.data()[i], 0.125 + av.data()[i].adj(), "crossprod adjoint",
          exact);
  ctx.in_adj[0].data = nullptr;
  k.backward(ctx);
}

static void test_crossprod() {
  for (auto [r, c] :
       {std::pair{0, 0}, std::pair{3, 0}, std::pair{0, 3}, std::pair{1, 1},
        std::pair{3, 3}, std::pair{5, 2}, std::pair{2, 5}, std::pair{40, 17}})
    crossprod_case(r, c, true);
}

static void test_inverse_family() {
  using namespace stanli;
  for (uint16_t op : {OP_INVERSE_SPD, OP_INVERSE, OP_LOG_DETERMINANT})
    for (int n : {0, 1, 2, 4, 8, 9, 16, 32, 64, 128}) {
      inverse_family_case(op, n, 10.0, 11u + n, 1e-13);
      // Ill-conditioned: both algorithms lose about cond * eps relative to
      // the largest adjoint.
      if (n >= 2) inverse_family_case(op, n, 1e6, 13u + n, 1e-9);
    }
  std::printf("inverse family: max adj rel vs tape=%.3e max fd rel=%.3e\n",
              g_max_inv_rel, g_max_inv_fd);
}

enum class SolveKindTag { Plain, Spd, TriLow };
double g_max_solve_ulp = 0;
static void solve_case(bool left, SolveKindTag kind, uint16_t opcode, int n,
                       int k, bool vec, int activity, unsigned seed_val,
                       int64_t max_ulp) {
  using namespace stanli;
  using stan::math::var;
  std::mt19937 rng(seed_val);
  std::uniform_real_distribution<double> off(-0.3, 0.3);
  Mat a(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) a(i, j) = off(rng);
  if (kind == SolveKindTag::Spd) {
    a = (a * a.transpose()).eval();
    a.diagonal().array() += n + 1.0;
  } else {
    a.diagonal().array() += n + 1.0;
  }
  const int64_t br = left ? n : k, bc = left ? k : n;
  Mat b(br, bc);
  for (int i = 0; i < br * bc; ++i) b.data()[i] = off(rng) + 0.4;
  const int64_t outr = left ? n : k, outc = left ? k : n;
  Mat out(outr, outc), seed(outr, outc);
  for (int i = 0; i < outr * outc; ++i) seed.data()[i] = off(rng);
  Mat a_adj = Mat::Constant(n, n, 0.125);
  Mat b_adj = Mat::Constant(br, bc, 0.125);
  const bool divisor_var = activity != 2, dividend_var = activity != 1;

  KernelCtx ctx;
  int dims[] = {n, k};
  ctx.n_in = 2;
  ctx.idata = dims;
  ctx.n_idata = 2;
  const int ai = left ? 0 : 1, bi = left ? 1 : 0;
  ctx.in[ai] = {a.data(), n * n};
  ctx.in[bi] = {b.data(), br * bc};
  ctx.in_adj[ai] = {divisor_var ? a_adj.data() : nullptr, n * n};
  ctx.in_adj[bi] = {dividend_var ? b_adj.data() : nullptr, br * bc};
  ctx.out = {out.data(), outr * outc};
  ctx.out_adj_vec = {seed.data(), outr * outc};
  const uint8_t detail = static_cast<uint8_t>(activity);
  ctx.variant = 1u | (vec ? 2u : 0u) | (detail << 2);
  const Kernel& kern = *find_kernel(opcode);
  KernelShape shape;
  shape.variant = ctx.variant;
  shape.idata = dims;
  shape.n_idata = 2;
  std::vector<double> scratch(kern.scratch_size ? kern.scratch_size(shape) : 0);
  ctx.scratch = scratch.empty() ? nullptr : scratch.data();
  kern.forward(ctx);
  kern.backward(ctx);
  if (!scratch.empty()) {
    const Mat cached_a = a_adj, cached_b = b_adj;
    a_adj.setConstant(0.125);
    b_adj.setConstant(0.125);
    ctx.scratch = nullptr;
    kern.backward(ctx);
    if (std::memcmp(cached_a.data(), a_adj.data(), n * n * sizeof(double)) ||
        std::memcmp(cached_b.data(), b_adj.data(), br * bc * sizeof(double))) {
      ++failures;
      std::printf("FAIL saved QR differs from recomputation n=%d k=%d\n", n, k);
    }
  }

  stan::math::nested_rev_autodiff scope;
  Eigen::Matrix<var, -1, -1> av(n, n), bv(br, bc);
  for (int i = 0; i < n * n; ++i) av.data()[i] = a.data()[i];
  for (int i = 0; i < br * bc; ++i) bv.data()[i] = b.data()[i];
  Eigen::Matrix<var, -1, -1> result;
  if (kind == SolveKindTag::Plain)
    result = left ? stan::math::mdivide_left(av, bv)
                  : stan::math::mdivide_right(bv, av);
  else if (kind == SolveKindTag::Spd)
    result = left ? stan::math::mdivide_left_spd(av, bv)
                  : stan::math::mdivide_right_spd(bv, av);
  else
    result = left ? stan::math::mdivide_left_tri_low(av, bv)
                  : stan::math::mdivide_right_tri_low(bv, av);
  if (result.size() > 0) {
    var objective = stan::math::sum(stan::math::elt_multiply(
        result, Eigen::Map<Mat>(seed.data(), outr, outc)));
    stan::math::grad(objective.vi_);
  }

  const std::string tag =
      " left=" + std::to_string(left) + " kind=" + std::to_string((int)kind) +
      " n=" + std::to_string(n) + " k=" + std::to_string(k) +
      " vec=" + std::to_string(vec) + " act=" + std::to_string(activity) +
      " seed=" + std::to_string(seed_val);
  if (divisor_var)
    for (int i = 0; i < n * n; ++i) {
      const double want = 0.125 + av.data()[i].adj();
      expect_ulp("solve A adj" + tag + " i=" + std::to_string(i),
                 a_adj.data()[i], want, max_ulp);
      g_max_solve_ulp = std::max(g_max_solve_ulp,
                                 (double)ulp_distance(a_adj.data()[i], want));
    }
  if (dividend_var)
    for (int i = 0; i < br * bc; ++i) {
      const double want = 0.125 + bv.data()[i].adj();
      expect_ulp("solve B adj" + tag + " i=" + std::to_string(i),
                 b_adj.data()[i], want, max_ulp);
      g_max_solve_ulp = std::max(g_max_solve_ulp,
                                 (double)ulp_distance(b_adj.data()[i], want));
    }
}

static void solve_family(bool left, SolveKindTag kind, uint16_t opcode,
                         int64_t max_ulp) {
  for (int n : {1, 2, 5, 8, 9, 10, 20})
    for (int k : {1, n})
      for (bool vec :
           (k == 1 ? std::vector<bool>{false, true} : std::vector<bool>{false}))
        for (int activity : {0, 1, 2, 3})
          for (unsigned s = 1; s <= 2; ++s)
            solve_case(left, kind, opcode, n, k, vec, activity, s, max_ulp);
  // Each side of the cutoff for bounded storage (kSmallSolve = 8), so that
  // one extent is small and the other is not, and empty operands.
  for (auto [n, k] : {std::pair{8, 9}, {9, 8}, {0, 0}, {0, 3}, {3, 0}})
    for (int activity : {0, 1, 2, 3})
      solve_case(left, kind, opcode, n, k, false, activity, 3, max_ulp);
}

double g_max_qf_ulp = 0;
static void qf_case(bool sym, uint16_t opcode, int n, int m, bool vec,
                    int activity, unsigned seed_val, int64_t max_ulp) {
  using namespace stanli;
  using stan::math::var;
  std::mt19937 rng(seed_val);
  std::uniform_real_distribution<double> off(-0.4, 0.4);
  Mat a(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) a(i, j) = off(rng);
  if (sym) a = (a + a.transpose()).eval();
  Mat b(n, m);
  for (int i = 0; i < n * m; ++i) b.data()[i] = off(rng);
  Mat out(m, m), seed(m, m);
  for (int i = 0; i < m * m; ++i) seed.data()[i] = off(rng);
  Mat a_adj = Mat::Constant(n, n, 0.125);
  Mat b_adj = Mat::Constant(n, m, 0.125);
  const bool a_var = activity != 2, b_var = activity != 1;

  KernelCtx ctx;
  int dims[] = {n, m};
  ctx.n_in = 2;
  ctx.idata = dims;
  ctx.n_idata = 2;
  ctx.in[0] = {a.data(), n * n};
  ctx.in[1] = {b.data(), (int64_t)n * m};
  ctx.in_adj[0] = {a_var ? a_adj.data() : nullptr, n * n};
  ctx.in_adj[1] = {b_var ? b_adj.data() : nullptr, (int64_t)n * m};
  ctx.variant = vec ? 1u : 0u;
  if (vec) {
    ctx.out = {out.data(), 1};
    ctx.out_adj = seed.data()[0];
  } else {
    ctx.out = {out.data(), (int64_t)m * m};
    ctx.out_adj_vec = {seed.data(), (int64_t)m * m};
  }
  const Kernel& kern = *find_kernel(opcode);
  kern.forward(ctx);
  kern.backward(ctx);

  stan::math::nested_rev_autodiff scope;
  Eigen::Matrix<var, -1, -1> av(n, n), bv(n, m);
  for (int i = 0; i < n * n; ++i) av.data()[i] = a.data()[i];
  for (int i = 0; i < n * m; ++i) bv.data()[i] = b.data()[i];
  var objective;
  std::vector<double> ref_val;
  if (vec) {
    Eigen::Matrix<var, -1, 1> bvec = bv.col(0);
    var r = sym ? stan::math::quad_form_sym(av, bvec)
                : stan::math::quad_form(av, bvec);
    objective = r * seed.data()[0];
    ref_val = {r.val()};
  } else {
    Eigen::Matrix<var, -1, -1> r =
        sym ? stan::math::quad_form_sym(av, bv) : stan::math::quad_form(av, bv);
    objective = stan::math::sum(
        stan::math::elt_multiply(r, Eigen::Map<Mat>(seed.data(), m, m)));
    ref_val.resize((size_t)r.size());
    for (Eigen::Index i = 0; i < r.size(); ++i)
      ref_val[(size_t)i] = r.data()[i].val();
  }
  stan::math::grad(objective.vi_);

  const std::string tag =
      " sym=" + std::to_string(sym) + " n=" + std::to_string(n) +
      " m=" + std::to_string(m) + " vec=" + std::to_string(vec) +
      " act=" + std::to_string(activity) + " seed=" + std::to_string(seed_val);
  const int64_t out_len = vec ? 1 : m * m;
  for (int i = 0; i < out_len; ++i)
    check(out.data()[i], ref_val[i], ("qf value" + tag).c_str());
  // Comparing (0.125 + got_adj) vs (0.125 + want_adj) amplifies a 1-ULP
  // difference in the summand when 0.125 cancels want_adj (e.g. -0.130).
  // Allow up to 8 ULPs of the uncancelled magnitude (0.125 + |want_adj|),
  // matching the zero-heap scratch / reused A*B rounding difference.
  const auto check_qf_adj = [&](const std::string& label, double got,
                                double adj_want) {
    const double want = 0.125 + adj_want;
    const double scale = 0.125 + std::abs(adj_want);
    const double tol = 8.0 * std::numeric_limits<double>::epsilon() * scale;
    const int64_t u = ulp_distance(got, want);
    if (u > max_ulp && !(std::isfinite(got) && std::isfinite(want) &&
                         std::abs(got - want) <= tol)) {
      if (++failures < 12)
        std::printf(
            "FAIL %s got %.17g want %.17g (diff %.3e > tol %.3e, %lld ulp)\n",
            label.c_str(), got, want, std::abs(got - want), tol, (long long)u);
    }
    g_max_qf_ulp = std::max(g_max_qf_ulp, (double)u);
  };
  if (a_var)
    for (int i = 0; i < n * n; ++i)
      check_qf_adj("qf A adj" + tag + " i=" + std::to_string(i),
                   a_adj.data()[i], av.data()[i].adj());
  if (b_var)
    for (int i = 0; i < n * m; ++i)
      check_qf_adj("qf B adj" + tag + " i=" + std::to_string(i),
                   b_adj.data()[i], bv.data()[i].adj());
}

static void qf_family(bool sym, uint16_t opcode, int64_t max_ulp) {
  for (int n : {1, 2, 5, 10, 20})
    for (int m : {1, n})
      for (bool vec :
           (m == 1 ? std::vector<bool>{false, true} : std::vector<bool>{false}))
        for (int activity : {1, 2, 3})
          for (unsigned s = 1; s <= 2; ++s)
            qf_case(sym, opcode, n, m, vec, activity, s, max_ulp);
}

// quad_form_sym of a vector near DBL_MAX. Stan Math's var overload returns
// 0.5 * (C + C') of C = B' A B, whose sum overflows: A = [1e308] and B = [1]
// give +inf. Its double overload returns B.dot(A * B), 1e308. An active
// result (variant bit 1) must take the first, a double one the second.
static void test_quad_form_sym_vector_overflow() {
  using namespace stanli;
  const Kernel& kern = *find_kernel(OP_QUAD_FORM_SYM);
  for (const double a_value : {1e308, -1e308, 8e307, 1e307}) {
    for (const bool active : {false, true}) {
      double a[1] = {a_value}, b[1] = {1.0}, out[1] = {0.0};
      int dims[] = {1, 1};
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.idata = dims;
      ctx.n_idata = 2;
      ctx.in[0] = {a, 1};
      ctx.in[1] = {b, 1};
      ctx.out = {out, 1};
      ctx.variant = active ? 3u : 1u;
      kern.forward(ctx);
      double want;
      if (active) {
        stan::math::nested_rev_autodiff scope;
        Eigen::Matrix<stan::math::var, -1, -1> av(1, 1);
        Eigen::Matrix<stan::math::var, -1, 1> bv(1);
        av(0, 0) = a_value;
        bv(0) = 1.0;
        want = stan::math::quad_form_sym(av, bv).val();
      } else {
        want =
            stan::math::quad_form_sym(Eigen::MatrixXd::Constant(1, 1, a_value),
                                      Eigen::VectorXd::Constant(1, 1.0));
      }
      char label[64];
      std::snprintf(label, sizeof label, "quad_form_sym vector A=%g %s",
                    a_value, active ? "active" : "double");
      const std::string tag = label;
      check(out[0], want, tag.c_str(), true);
      if (std::fabs(a_value) > 0.5 * std::numeric_limits<double>::max())
        expect_true(tag + ": " + (active ? "overflows" : "stays finite"),
                    std::isinf(out[0]) == active);
    }
  }
}

// A scalar add_diag argument receives one contribution per diagonal entry.
// The additions are created from the first coefficient to the last, so the
// reverse tape accumulates a deliberately cancellation-sensitive seed in
// the opposite order.
static void test_add_diag_scalar_reverse_order() {
  using namespace stanli;
  const Kernel* add_diag = find_kernel(OP_ADD_DIAG);
  expect_true("add_diag scalar kernel registration",
              add_diag && add_diag->forward && add_diag->backward);
  if (add_diag && add_diag->forward && add_diag->backward) {
    constexpr int n = 3;
    double a[n * n] = {};
    double diagonal = 0.0;
    double out[n * n] = {};
    double out_adj[n * n] = {};
    out_adj[0] = 1e16;
    out_adj[4] = -1e16;
    out_adj[8] = 1.0;
    double diagonal_adj = 0.0;
    const int dims[] = {n, n};
    KernelCtx ctx;
    ctx.in[0] = Desc{a, n * n};
    ctx.in[1] = Desc{&diagonal, 1};
    ctx.n_in = 2;
    ctx.out = Desc{out, n * n};
    ctx.variant = 1;
    ctx.idata = dims;
    ctx.n_idata = 2;
    add_diag->forward(ctx);
    ctx.in_adj[0] = Desc{nullptr, n * n};
    ctx.in_adj[1] = Desc{&diagonal_adj, 1};
    ctx.out_adj_vec = Desc{out_adj, n * n};
    add_diag->backward(ctx);

    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd seed = Eigen::MatrixXd::Zero(n, n);
    seed(0, 0) = 1e16;
    seed(1, 1) = -1e16;
    seed(2, 2) = 1.0;
    stan::math::var d_ref = 0.0;
    stan::math::var reference = stan::math::sum(
        stan::math::elt_multiply(stan::math::add_diag(matrix, d_ref), seed));
    reference.grad();
    expect_eq("add_diag scalar reverse order", diagonal_adj, d_ref.adj());
    stan::math::recover_memory();
  }
}

// The triangular pullback must match the old nested-tape weighted sum,
// including rectangular matrices, ignored upper entries, asymmetric seeds,
// overflow, and accumulation into existing input adjoints.
static void test_mult_lower_tri_self_transpose_pullback() {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_MULT_LOWER_TRI_SELF_TRANSPOSE);
  for (int nr : {1, 2, 3, 8})
    for (int nc : {1, 2, 3, 8})
      for (double scale : {0.0, 1.0, 1e-100, 1e100})
        for (double weight : {0.0, -0.0, 1.0, -1.3, 1e308, 1e-308,
                              std::numeric_limits<double>::infinity()}) {
          stan::math::nested_rev_autodiff nested;
          Eigen::MatrixXd a(nr, nc), seed(nr, nr), adj(nr, nc);
          for (int i = 0; i < a.size(); ++i) {
            a.data()[i] = scale * std::sin(0.3 * (i + 1));
            adj.data()[i] = i % 2 ? -0.0 : 0.3125;
          }
          for (int i = 0; i < seed.size(); ++i)
            seed.data()[i] = (i % 3 == 0 ? -1.0 : 1.0) * weight;
          auto ref_a = a.cast<stan::math::var>().eval();
          auto result = stan::math::multiply_lower_tri_self_transpose(ref_a);
          stan::math::var loss =
              stan::math::sum(stan::math::elt_multiply(result, seed));
          stan::math::grad(loss.vi_);
          std::vector<double> expected(a.size());
          for (int i = 0; i < a.size(); ++i)
            expected[i] = adj.data()[i] + ref_a.data()[i].adj();
          int idata[] = {nr, nc};
          KernelCtx ctx{};
          ctx.n_in = 1;
          ctx.in[0] = Desc{a.data(), a.size()};
          ctx.in_adj[0] = Desc{adj.data(), adj.size()};
          ctx.out_adj_vec = Desc{seed.data(), seed.size()};
          ctx.idata = idata;
          ctx.n_idata = 2;
          kernel->backward(ctx);
          for (int i = 0; i < a.size(); ++i)
            expect_true(
                "triangular native pullback bits",
                (std::isnan(adj.data()[i]) && std::isnan(expected[i])) ||
                    std::memcmp(&adj.data()[i], &expected[i], sizeof(double)) ==
                        0);
          ctx.in_adj[0].data = nullptr;
          kernel->backward(ctx);
        }
}

// ---- pure-double library pullbacks (stanli-tux) ---------------------------
// Each case runs the kernel forward and backward and compares the value and
// input adjoints with Stan Math's reverse mode on Matrix<var> inputs, for
// every pattern of active and data inputs. A second backward call must add
// the same adjoint again (the kernels accumulate with +=).
using VarMat = Eigen::Matrix<Var, -1, -1>;
using LibRef = std::function<std::vector<Var>(std::vector<VarVec>&)>;
struct LibRun {
  std::vector<double> out;
  std::vector<std::vector<double>> adj;
};
static LibRun run_lib(uint16_t opcode, const std::vector<int>& idata,
                      std::vector<std::vector<double>> in, int64_t out_len,
                      const std::vector<double>& seed, unsigned active) {
  using namespace stanli;
  const Kernel* k = find_kernel(opcode);
  LibRun r;
  r.out.assign(out_len, 0.0);
  r.adj.resize(in.size());
  if (!k || !k->forward || !k->backward) {
    expect_true("library kernel registered", false);
    return r;
  }
  KernelCtx ctx{};
  ctx.n_in = static_cast<int>(in.size());
  for (size_t i = 0; i < in.size(); ++i)
    ctx.in[i] = Desc{in[i].data(), static_cast<int64_t>(in[i].size())};
  ctx.out = Desc{r.out.data(), out_len};
  ctx.idata = idata.data();
  ctx.n_idata = static_cast<int64_t>(idata.size());
  std::vector<double> scratch;
  if (k->scratch_size) {
    KernelShape sh{};
    sh.n_in = ctx.n_in;
    for (int i = 0; i < ctx.n_in; ++i) sh.in_len[i] = ctx.in[i].len;
    sh.out_len = out_len;
    sh.idata = idata.data();
    sh.n_idata = static_cast<int64_t>(idata.size());
    const int64_t need = k->scratch_size(sh);
    if (need > 0) {
      scratch.assign(static_cast<size_t>(need), 0.0);
      ctx.scratch = scratch.data();
    }
  }
  k->forward(ctx);
  std::vector<double> seed_copy = seed;
  // Matrix and vector results take a seed vector even when they have one
  // entry.
  const bool vector_out =
      opcode == OP_CHOL2INV || opcode == OP_HMM_HIDDEN_STATE_PROB;
  if (!vector_out)
    ctx.out_adj = seed[0];
  else
    ctx.out_adj_vec = Desc{seed_copy.data(), out_len};
  std::vector<std::vector<double>> twice(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    r.adj[i].assign(in[i].size(), 0.0);
    const bool on = (active >> i) & 1u;
    ctx.in_adj[i] = Desc{on ? r.adj[i].data() : nullptr,
                         static_cast<int64_t>(in[i].size())};
  }
  k->backward(ctx);
  for (size_t i = 0; i < in.size(); ++i) {
    twice[i] = r.adj[i];
    if (ctx.in_adj[i].data) ctx.in_adj[i].data = twice[i].data();
  }
  k->backward(ctx);
  // Not bitwise: the second call may contract adj + w * x into an FMA.
  for (size_t i = 0; i < in.size(); ++i)
    for (size_t j = 0; j < in[i].size(); ++j) {
      const double g = twice[i][j], want = 2 * r.adj[i][j];
      if (g == want || (std::isnan(g) && std::isnan(want)) ||
          std::abs(g - want) <= 1e-15 * std::abs(want))
        continue;
      report_mismatch("library pullback accumulates op " +
                          std::to_string(opcode) + " d" + std::to_string(i),
                      g, want, "second call");
    }
  return r;
}
// Relative to the largest reference entry of the same input: the native
// pullbacks reassociate products, so entries near zero differ absolutely.
static void lib_close(const std::string& tag, const std::vector<double>& got,
                      const std::vector<double>& want, double rel = 1e-11) {
  double scale = 0.0;
  for (double w : want)
    if (std::isfinite(w)) scale = std::max(scale, std::abs(w));
  for (size_t i = 0; i < want.size(); ++i) {
    const double g = got[i], w = want[i];
    if (g == w || (std::isnan(g) && std::isnan(w))) continue;
    if (std::isfinite(g) && std::isfinite(w) && std::abs(g - w) <= rel * scale)
      continue;
    report_mismatch(tag + "[" + std::to_string(i) + "]", g, w, "library");
  }
}
static void lib_case(const std::string& tag, uint16_t opcode,
                     const std::vector<int>& idata,
                     const std::vector<std::vector<double>>& in,
                     int64_t out_len, const LibRef& ref,
                     unsigned adjoint_inputs = ~0u, double rel = 1e-11) {
  std::vector<double> seed(out_len);
  for (int64_t i = 0; i < out_len; ++i)
    seed[i] = out_len == 1 ? 1.25 : std::cos(0.7 * i + 0.3);
  const unsigned n = static_cast<unsigned>(in.size());
  for (unsigned active = 1; active < (1u << n); ++active) {
    if ((active & adjoint_inputs) != active) continue;
    stan::math::nested_rev_autodiff nested;
    std::vector<VarVec> xs(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
      xs[i].resize(in[i].size());
      for (size_t j = 0; j < in[i].size(); ++j) xs[i](j) = in[i][j];
    }
    const std::vector<Var> outs = ref(xs);
    Var loss = 0;
    for (int64_t i = 0; i < out_len; ++i) loss += outs[i] * seed[i];
    stan::math::grad(loss.vi_);
    const LibRun got = run_lib(opcode, idata, in, out_len, seed, active);
    const std::string t = tag + " mask " + std::to_string(active);
    std::vector<double> want_out(out_len);
    for (int64_t i = 0; i < out_len; ++i) want_out[i] = outs[i].val();
    lib_close(t + " value", got.out, want_out);
    for (unsigned k = 0; k < n; ++k) {
      std::vector<double> want(in[k].size(), 0.0);
      if ((active >> k) & 1u)
        for (size_t j = 0; j < in[k].size(); ++j) want[j] = xs[k](j).adj();
      lib_close(t + " d" + std::to_string(k), got.adj[k], want, rel);
    }
  }
}
static VarMat as_mat(VarVec& v, int r, int c) {
  return Eigen::Map<VarMat>(v.data(), r, c);
}
static std::vector<Var> flat(const VarMat& m) {
  return std::vector<Var>(m.data(), m.data() + m.size());
}
static std::vector<double> wave(int n, double phase, double scale = 1.0) {
  std::vector<double> v(n);
  for (int i = 0; i < n; ++i) v[i] = scale * std::sin(1.3 * i + phase);
  return v;
}
// Pinned value and adjoints from one kernel run, all inputs active.
static void lib_expect(
    const std::string& tag, uint16_t opcode, const std::vector<int>& idata,
    const std::vector<std::vector<double>>& in, double seed, double value,
    const std::vector<std::pair<std::pair<int, int>, double>>& adjoints) {
  const LibRun r = run_lib(opcode, idata, in, 1, {seed}, ~0u);
  lib_close(tag + " value", r.out, {value});
  // Relative to the largest pinned adjoint, so that a pinned 0 allows
  // rounding noise from the SVD.
  std::vector<double> got, want;
  for (const auto& [at, w] : adjoints) {
    got.push_back(r.adj[at.first][at.second]);
    want.push_back(w);
  }
  lib_close(tag + " adjoint", got, want, 1e-13);
}

static void test_library_pullbacks() {
  using namespace stanli;
  for (int n : {1, 2, 3, 5}) {
    const std::string N = std::to_string(n);
    std::vector<double> a = wave(n * n, 0.4);
    for (int i = 0; i < n; ++i) a[i * n + i] += 2.0;
    lib_case("determinant n" + N, OP_DETERMINANT, {n}, {a}, 1, [n](auto& xs) {
      return std::vector<Var>{stan::math::determinant(as_mat(xs[0], n, n))};
    });
    Mat g = Eigen::Map<Mat>(a.data(), n, n);
    Mat spd = g * g.transpose() + Mat::Identity(n, n);
    std::vector<double> s(spd.data(), spd.data() + spd.size());
    lib_case("log_determinant_spd n" + N, OP_LOG_DETERMINANT_SPD, {n}, {s}, 1,
             [n](auto& xs) {
               return std::vector<Var>{
                   stan::math::log_determinant_spd(as_mat(xs[0], n, n))};
             });
    if (n >= 4) {
      // Force nontrivial LDLT row/col pivoting by making diagonal entries
      // increase sharply toward the bottom-right corner.
      Mat pspd = Mat::Zero(n, n);
      for (int i = 0; i < n; ++i) {
        pspd(i, i) = 0.25 + 12.0 * i * i;
        if (i + 1 < n) {
          pspd(i, i + 1) = 0.1 * (i + 1);
          pspd(i + 1, i) = 0.1 * (i + 1);
        }
      }
      std::vector<double> ps(pspd.data(), pspd.data() + pspd.size());
      lib_case("log_determinant_spd_piv n" + N, OP_LOG_DETERMINANT_SPD, {n},
               {ps}, 1, [n](auto& xs) {
                 return std::vector<Var>{
                     stan::math::log_determinant_spd(as_mat(xs[0], n, n))};
               });
      // Reuse one scratch buffer across multiple distinct SPD matrices and
      // repeated backward sweeps to exercise the cached LDLT overwrite path.
      const Kernel* kspd = find_kernel(OP_LOG_DETERMINANT_SPD);
      expect_true("log_det_spd scratch registered",
                  kspd && kspd->scratch_size != nullptr);
      KernelShape sh{};
      sh.n_in = 1;
      sh.in_len[0] = n * n;
      sh.out_len = 1;
      const int id = n;
      sh.idata = &id;
      sh.n_idata = 1;
      std::vector<double> scratch(static_cast<size_t>(kspd->scratch_size(sh)),
                                  0.0);
      for (int iter = 0; iter < 3; ++iter) {
        std::vector<double> a_i = (iter == 1) ? ps : s;
        for (int j = 0; j < n; ++j) a_i[j * n + j] += 0.5 * iter;
        double out_v = 0.0;
        std::vector<double> adj_i(static_cast<size_t>(n * n), 0.0);
        KernelCtx ctx{};
        ctx.n_in = 1;
        ctx.in[0] = Desc{a_i.data(), n * n};
        ctx.out = Desc{&out_v, 1};
        ctx.idata = &id;
        ctx.n_idata = 1;
        ctx.scratch = scratch.data();
        kspd->forward(ctx);
        ctx.out_adj = 1.0;
        ctx.in_adj[0] = Desc{adj_i.data(), n * n};
        kspd->backward(ctx);
        kspd->backward(ctx);
        Eigen::Matrix<Var, -1, -1> vm = Eigen::Map<Mat>(a_i.data(), n, n);
        Var ref = stan::math::log_determinant_spd(vm);
        ref.grad();
        expect_true("log_det_spd_reuse val " + std::to_string(iter),
                    std::fabs(out_v - ref.val()) <=
                        1e-12 * (1.0 + std::fabs(ref.val())));
        double max_d = 0.0;
        for (int j = 0; j < n * n; ++j)
          max_d =
              std::max(max_d, std::fabs(adj_i[j] - 2.0 * vm.data()[j].adj()));
        expect_true("log_det_spd_reuse grad " + std::to_string(iter),
                    max_d <= 1e-11 * (1.0 + std::fabs(ref.val())));
        stan::math::recover_memory();
      }
    }
    std::vector<double> L(n * n, 0.0);
    for (int c = 0; c < n; ++c)
      for (int r = c; r < n; ++r)
        L[c * n + r] = r == c ? 1.5 + 0.1 * r : std::sin(r + 2.0 * c);
    lib_case("chol2inv n" + N, OP_CHOL2INV, {n}, {L}, n * n, [n](auto& xs) {
      return flat(stan::math::chol2inv(as_mat(xs[0], n, n)));
    });
    for (int m : {1, 2, 4}) {
      const std::string NM = N + "x" + std::to_string(m);
      const std::vector<double> B = wave(n * m, 0.9);
      const std::vector<double> C = wave(m * n, 1.7);
      lib_case("trace_dot " + NM, OP_TRACE_DOT, {n, m, m, n}, {B, C}, 1,
               [n, m](auto& xs) {
                 return std::vector<Var>{stan::math::trace_dot(
                     as_mat(xs[0], n, m), as_mat(xs[1], m, n))};
               });
      lib_case("trace " + NM, OP_TRACE, {n, m}, {B}, 1, [n, m](auto& xs) {
        return std::vector<Var>{stan::math::trace(as_mat(xs[0], n, m))};
      });
    }
    std::vector<double> x = wave(n, 0.2), y = wave(n, 1.1);
    x[0] = 0.0;  // norm1 takes sign(0) = 0
    lib_case("norm1 n" + N, OP_NORM1, {}, {x}, 1, [](auto& xs) {
      return std::vector<Var>{stan::math::norm1(xs[0])};
    });
    lib_case("norm2 n" + N, OP_NORM2, {}, {y}, 1, [](auto& xs) {
      return std::vector<Var>{stan::math::norm2(xs[0])};
    });
    lib_case("distance n" + N, OP_DISTANCE, {}, {x, y}, 1, [](auto& xs) {
      return std::vector<Var>{stan::math::distance(xs[0], xs[1])};
    });
    // log_mix over one vector and over arrays of vectors: lambda[a] is the
    // a-th block of n entries, one per component of theta.
    std::vector<double> theta(n);
    for (int i = 0; i < n; ++i) theta[i] = (i + 1.0) / (n * (n + 1) / 2.0);
    lib_case("log_mix vector n" + N, OP_LOG_MIX_VEC, {-1, n},
             {theta, wave(n, 0.5, 3.0)}, 1, [](auto& xs) {
               return std::vector<Var>{stan::math::log_mix(xs[0], xs[1])};
             });
    for (int arrays : {1, 2, 3, 7}) {
      lib_case("log_mix arrays n" + N + " a" + std::to_string(arrays),
               OP_LOG_MIX_VEC, {arrays, n}, {theta, wave(n * arrays, 0.8, 4.0)},
               1, [n, arrays](auto& xs) {
                 std::vector<VarVec> lam(arrays);
                 for (int a = 0; a < arrays; ++a)
                   lam[a] = xs[1].segment(a * n, n);
                 return std::vector<Var>{stan::math::log_mix(xs[0], lam)};
               });
    }
  }
  {
    const int k = 3, steps = 4;
    std::vector<double> lo = wave(k * steps, 0.3), gamma(k * k),
                        rho(k, 1.0 / k);
    for (int r = 0; r < k; ++r)
      for (int c = 0; c < k; ++c) gamma[c * k + r] = r == c ? 0.6 : 0.2;
    const Mat want = stan::math::hmm_hidden_state_prob(
        Eigen::Map<Mat>(lo.data(), k, steps),
        Eigen::Map<Mat>(gamma.data(), k, k), Eigen::Map<Vec>(rho.data(), k));
    const LibRun r =
        run_lib(OP_HMM_HIDDEN_STATE_PROB, {k, steps}, {lo, gamma, rho},
                k * steps, std::vector<double>(k * steps, 1.0), ~0u);
    lib_close("hmm_hidden_state_prob value", r.out,
              std::vector<double>(want.data(), want.data() + want.size()));
    for (const auto& a : r.adj)
      lib_close("hmm_hidden_state_prob adj", a, std::vector<double>(a.size()));
  }

  // Reproducers from review. Each pins the true derivative; where Stan Math
  // is finite it agrees.
  // trace_dot(A, B) = sum_ij A_ij B_ji, so dA = B^T and dB = A^T. With
  // column-major B = {7, 9, 10, 11}, dA(1, 0) is B(0, 1) = 10, not B[1] = 9.
  lib_expect("trace_dot 2x2", OP_TRACE_DOT, {2, 2, 2, 2},
             {{1, 2, 3, 4}, {7, 9, 10, 11}}, 1.0,
             1 * 7 + 3 * 9 + 2 * 10 + 4 * 11,
             {{{0, 1}, 10}, {{0, 2}, 9}, {{1, 1}, 3}, {{1, 2}, 2}});
  // log_mix with theta = [0, 1], lambda = [1000, 0]: the value is 0,
  // d/dlambda = [0, 1] and d/dtheta[1] = 1. Normalizing by
  // sum theta_m exp(lambda_m - 1000) underflows to 0 and gave NaN, and
  // theta[0] * exp(1000) gives 0 * inf = NaN (as in Stan Math).
  lib_expect("log_mix underflow", OP_LOG_MIX_VEC, {-1, 2}, {{0, 1}, {1000, 0}},
             1.0, 0.0, {{{1, 0}, 0.0}, {{1, 1}, 1.0}, {{0, 1}, 1.0}});
  // distance(x, x) gives 0 in Stan Math; norm2(0) gives 0/0 = NaN in Stan Math.
  lib_expect("distance zero", OP_DISTANCE, {}, {{1, 2}, {1, 2}}, 1.0, 0.0,
             {{{0, 0}, 0.0}, {{0, 1}, 0.0}, {{1, 0}, 0.0}});
  lib_case("norm2 zero", OP_NORM2, {}, {{0, 0, 0}}, 1,
           [](auto& xs) { return std::vector<Var>{stan::math::norm2(xs[0])}; });
  // Singular determinants match Stan Math's partialPivLu inverse transpose.
  lib_case(
      "determinant singular", OP_DETERMINANT, {3},
      {{1, 0, 0, 0, 1, 0, 0, 0, 0}}, 1, [](auto& xs) {
        return std::vector<Var>{stan::math::determinant(as_mat(xs[0], 3, 3))};
      });
  // chol2inv with L = [[1e-155, 0], [1e-130, 1]]: Y00 = 1e310 overflows,
  // and the seed is on Y11 alone. dL = -L^{-T} M (dY + dY^T) M^T with
  // M = L^{-1} is finite (dL11 = -2); forming Y (dY + dY^T) first gave
  // inf * 0 = NaN.
  {
    const std::vector<double> L = {1e-155, 1e-130, 0, 1};
    const std::vector<double> seed = {0, 0, 0, 1};
    const LibRun r = run_lib(OP_CHOL2INV, {2}, {L}, 4, seed, 1u);
    stan::math::nested_rev_autodiff nested;
    VarVec x(4);
    for (int i = 0; i < 4; ++i) x(i) = L[i];
    VarMat y = stan::math::chol2inv(as_mat(x, 2, 2));
    Var loss = y(1, 1);
    stan::math::grad(loss.vi_);
    lib_close("chol2inv extreme value", r.out,
              {y.data()[0].val(), y.data()[1].val(), y.data()[2].val(),
               y.data()[3].val()});
    for (int i : {0, 1, 3}) {
      expect_true("chol2inv extreme finite", std::isfinite(r.adj[0][i]));
      if (std::isfinite(x(i).adj()))
        lib_close("chol2inv extreme d" + std::to_string(i), {r.adj[0][i]},
                  {x(i).adj()}, 1e-14);
    }
    expect_true("chol2inv ignores upper", r.adj[0][2] == 0.0);
  }
}

// chol2inv over scales where Y = L^{-T} L^{-1} overflows or underflows
// while M = L^{-1} does not: a unit seed on each Y entry in turn, at two
// weights. Wherever Stan Math's tape is finite the kernel must agree, and
// must itself be finite.
static void test_chol2inv_scales() {
  using namespace stanli;
  int checked = 0;
  int skipped_nonfinite_ref = 0;
  int inf_ref_checked = 0;
  for (int n : {2, 3})
    for (double diag : {1e-150, 1.0, 1e140})
      for (double off : {0.0, 1e-130, 1.0, 1e120})
        for (int at = 0; at < n * n; ++at)
          for (double weight : {1.0, 1e300}) {
            std::vector<double> L(n * n, 0.0);
            for (int c = 0; c < n; ++c)
              for (int r = c; r < n; ++r)
                L[c * n + r] = r == c ? diag * (1 + 0.25 * r) : off * (r - c);
            std::vector<double> seed(n * n, 0.0);
            seed[at] = weight;
            stan::math::nested_rev_autodiff nested;
            VarVec x(n * n);
            for (int i = 0; i < n * n; ++i) x(i) = L[i];
            VarMat y = stan::math::chol2inv(as_mat(x, n, n));
            Var loss = y.data()[at] * weight;
            stan::math::grad(loss.vi_);
            const LibRun r = run_lib(OP_CHOL2INV, {n}, {L}, n * n, seed, 1u);
            char tag[96];
            std::snprintf(tag, sizeof tag,
                          "chol2inv scales n%d diag %g off %g seed %d w %g", n,
                          diag, off, at, weight);
            std::vector<double> got, want;
            for (int c = 0; c < n; ++c)
              for (int i = c; i < n; ++i) {
                const double w = x(c * n + i).adj();
                const double g = r.adj[0][c * n + i];
                if (!std::isfinite(w)) {
                  ++skipped_nonfinite_ref;
                  if (std::isinf(w)) {
                    const bool ok_inf =
                        std::isfinite(g) ||
                        (std::isinf(g) && std::signbit(g) == std::signbit(w));
                    if (!ok_inf) {
                      std::fprintf(stderr,
                                   "FAIL %s inf-ref got=%.17g ref=%.17g\n", tag,
                                   g, w);
                      ++failures;
                    } else {
                      ++inf_ref_checked;
                    }
                  }
                  continue;
                }
                expect_true(std::string(tag) + " finite got", std::isfinite(g));
                if ((w > 0.0 && g < 0.0) || (w < 0.0 && g > 0.0)) {
                  expect_true(std::string(tag) + " sign parity", false);
                }
                got.push_back(g);
                want.push_back(w);
                ++checked;
              }
            lib_close(tag, got, want, 1e-12);
          }
  expect_true("chol2inv scales checked > 100 finite adjoints", checked > 100);
  expect_true("chol2inv scales inf-ref asserted > 0", inf_ref_checked > 0);
  std::printf(
      "chol2inv scales: %d finite Stan adjoints compared, %d nonfinite ref "
      "skipped (%d inf-ref asserted)\n",
      checked, skipped_nonfinite_ref, inf_ref_checked);
}

static void test_gemm_tri_variants_and_nonfinite() {
  using namespace stanli;
  const Kernel& gemm_k = *find_kernel(OP_GEMM);
  const Kernel& qfs_k = *find_kernel(OP_QUAD_FORM_SYM);
  std::mt19937_64 rng(20261223);
  std::normal_distribution<double> nd(0.0, 1.0);
  ScratchArena arena;
  EvalState es;
  es.work = &arena;

  const auto run_gemm =
      [&](uint8_t variant, int64_t ra, int64_t ca, int64_t cb,
          const std::vector<double>& A, const std::vector<double>& B,
          const std::vector<double>& dO, std::vector<double>& out,
          std::vector<double>& dA, std::vector<double>& dB) {
        out.assign((size_t)(ra * cb), 0.0);
        dA.assign((size_t)(ra * ca), 0.0);
        dB.assign((size_t)(ca * cb), 0.0);
        int dims[] = {(int)ra, (int)ca, (int)cb};
        KernelCtx ctx;
        ctx.n_in = 2;
        ctx.idata = dims;
        ctx.n_idata = 3;
        ctx.variant = variant;
        ctx.eval_state = &es;
        ctx.in[0] = {const_cast<double*>(A.data()), ra * ca};
        ctx.in[1] = {const_cast<double*>(B.data()), ca * cb};
        ctx.in_adj[0] = {dA.data(), ra * ca};
        ctx.in_adj[1] = {dB.data(), ca * cb};
        ctx.out = {out.data(), ra * cb};
        ctx.out_adj_vec = {const_cast<double*>(dO.data()), ra * cb};
        gemm_k.forward(ctx);
        gemm_k.backward(ctx);
      };

  const uint8_t tri_variants[] = {
      kGemmLeftLowerTri,
      kGemmLeftUpperTri,
      kGemmRightLowerTri,
      kGemmRightUpperTri,
      static_cast<uint8_t>(kGemmLeftLowerTri | kGemmFullTriAdj),
      static_cast<uint8_t>(kGemmLeftUpperTri | kGemmFullTriAdj),
      static_cast<uint8_t>(kGemmRightLowerTri | kGemmFullTriAdj),
      static_cast<uint8_t>(kGemmRightUpperTri | kGemmFullTriAdj),
  };

  for (int n : {1, 4, 8, 16, 24, 32, 48}) {
    for (int m : {1, 4, 8}) {
      for (uint8_t v : tri_variants) {
        const bool is_left = (v & (kGemmLeftLowerTri | kGemmLeftUpperTri)) != 0;
        const bool is_lower =
            (v & (kGemmLeftLowerTri | kGemmRightLowerTri)) != 0;
        const bool full_adj = (v & kGemmFullTriAdj) != 0;
        const int64_t ra = is_left ? n : m;
        const int64_t ca = n;
        const int64_t cb = is_left ? m : n;
        std::vector<double> A((size_t)(ra * ca)), B((size_t)(ca * cb)),
            dO((size_t)(ra * cb));
        for (double& x : A) x = nd(rng);
        for (double& x : B) x = nd(rng);
        for (double& x : dO) x = nd(rng);
        auto& tri_mat = is_left ? A : B;
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i)
            if ((is_lower && i < j) || (!is_lower && i > j))
              tri_mat[(size_t)(i + j * n)] = 0.0;
        std::vector<double> o0, da0, db0, o1, da1, db1;
        run_gemm(0, ra, ca, cb, A, B, dO, o0, da0, db0);
        run_gemm(v, ra, ca, cb, A, B, dO, o1, da1, db1);
        for (size_t i = 0; i < o0.size(); ++i)
          check(o1[i], o0[i], "gemm tri fwd");
        const auto& dt0 = is_left ? da0 : db0;
        const auto& dt1 = is_left ? da1 : db1;
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i)
            if (full_adj || (is_lower && i >= j) || (!is_lower && i <= j))
              check(dt1[(size_t)(i + j * n)], dt0[(size_t)(i + j * n)],
                    "gemm tri dTri");
        const auto& df0 = is_left ? db0 : da0;
        const auto& df1 = is_left ? db1 : da1;
        for (size_t i = 0; i < df0.size(); ++i)
          check(df1[i], df0[i], "gemm tri dOther");
      }
    }
  }

  // Non-finite 0 * Inf = NaN preservation with kGemmCheck*Finite.
  {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> L = {2.0, 1.0, 0.0, 3.0};
    std::vector<double> L_nan = {2.0, 1.0, nan, 3.0};  // Inf * 0.0 upper entry
    std::vector<double> B_inf = {1.0, inf, 0.0, 2.0};
    std::vector<double> B_fin = {1.0, 2.0, 3.0, 4.0};
    std::vector<double> dO = {1.0, 1.0, 1.0, 1.0};
    std::vector<double> o0, da0, db0, o1, da1, db1;
    // LeftLower with Inf in B
    run_gemm(0, 2, 2, 2, L, B_inf, dO, o0, da0, db0);
    run_gemm(kGemmLeftLowerTri, 2, 2, 2, L, B_inf, dO, o1, da1, db1);
    for (size_t i = 0; i < 4; ++i) {
      check(o1[i], o0[i], "gemm left-lower Inf B fwd", true);
      check(da1[i], da0[i], "gemm left-lower Inf B dA", true);
      check(db1[i], db0[i], "gemm left-lower Inf B dB", true);
    }
    // LeftLower with NaN in strict upper triangle (e.g. Inf * L) + check bit
    run_gemm(0, 2, 2, 2, L_nan, B_fin, dO, o0, da0, db0);
    run_gemm(static_cast<uint8_t>(kGemmLeftLowerTri | kGemmCheckLeftFinite |
                                  kGemmFullTriAdj),
             2, 2, 2, L_nan, B_fin, dO, o1, da1, db1);
    for (size_t i = 0; i < 4; ++i) {
      check(o1[i], o0[i], "gemm left-lower NaN upper fwd", true);
      check(db1[i], db0[i], "gemm left-lower NaN upper dB", true);
    }
    // RightUpper with NaN in strict lower triangle + check bit
    std::vector<double> U_nan = {2.0, nan, 1.0, 3.0};
    run_gemm(0, 2, 2, 2, B_fin, U_nan, dO, o0, da0, db0);
    run_gemm(static_cast<uint8_t>(kGemmRightUpperTri | kGemmCheckRightFinite |
                                  kGemmFullTriAdj),
             2, 2, 2, B_fin, U_nan, dO, o1, da1, db1);
    for (size_t i = 0; i < 4; ++i) {
      check(o1[i], o0[i], "gemm right-upper NaN lower fwd", true);
      check(da1[i], da0[i], "gemm right-upper NaN lower dA", true);
    }
  }

  // kQfsExactSym parity for exact symmetric matrices (vector and matrix B).
  for (int n : {2, 4, 8, 16, 32}) {
    std::vector<double> A((size_t)(n * n));
    for (int j = 0; j < n; ++j)
      for (int i = j; i < n; ++i) {
        const double val = nd(rng);
        A[(size_t)(i + j * n)] = val;
        A[(size_t)(j + i * n)] = val;
      }
    for (int m : {1, 4}) {
      const bool vec = (m == 1);
      std::vector<double> B((size_t)(n * m)), dO((size_t)(m * m));
      for (double& x : B) x = nd(rng);
      for (double& x : dO) x = nd(rng);
      std::vector<double> o0((size_t)(m * m)), o1((size_t)(m * m));
      std::vector<double> da0((size_t)(n * n), 0.0), da1((size_t)(n * n), 0.0);
      std::vector<double> db0((size_t)(n * m), 0.0), db1((size_t)(n * m), 0.0);
      int dims[] = {n, m};
      uint8_t base_v = vec ? 3u : 2u;
      for (int pass = 0; pass < 2; ++pass) {
        KernelCtx ctx;
        ctx.n_in = 2;
        ctx.idata = dims;
        ctx.n_idata = 2;
        ctx.variant = pass == 0 ? base_v : (uint8_t)(base_v | kQfsExactSym);
        ctx.eval_state = &es;
        ctx.in[0] = {A.data(), n * n};
        ctx.in[1] = {B.data(), n * m};
        ctx.in_adj[0] = {pass == 0 ? da0.data() : da1.data(), n * n};
        ctx.in_adj[1] = {pass == 0 ? db0.data() : db1.data(), n * m};
        ctx.out = {pass == 0 ? o0.data() : o1.data(), m * m};
        ctx.out_adj = dO[0];
        ctx.out_adj_vec = {dO.data(), m * m};
        qfs_k.forward(ctx);
        qfs_k.backward(ctx);
      }
      for (size_t i = 0; i < o0.size(); ++i)
        check(o1[i], o0[i], "qfs exact sym fwd", true);
      for (size_t i = 0; i < da0.size(); ++i)
        check(da1[i], da0[i], "qfs exact sym dA", true);
      for (size_t i = 0; i < db0.size(); ++i)
        check(db1[i], db0[i], "qfs exact sym dB", true);
    }
  }
}

static void test_midsize_linalg_parity() {
  using namespace stanli;
  const Kernel& chol_k = *find_kernel(OP_CHOLESKY);
  const Kernel& expm_k = *find_kernel(OP_MATRIX_EXP_MULTIPLY);
  const Kernel& sexpm_k = *find_kernel(OP_SCALE_MATRIX_EXP_MULTIPLY);
  std::mt19937_64 rng(99887766);
  std::normal_distribution<double> nd(0.0, 1.0);
  ScratchArena arena;
  EvalState es;
  es.work = &arena;

  // Cholesky fwd/bwd across n = 8, 16, 24, 32, 40, 48 against Stan Math.
  for (int n : {8, 16, 24, 32, 40, 48}) {
    Mat R(n, n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) R(i, j) = nd(rng);
    Mat A = R * R.transpose() + Mat::Identity(n, n) * (double)n;
    for (int j = 0; j < n; ++j)
      for (int i = j + 1; i < n; ++i) A(j, i) = A(i, j);
    std::vector<double> out((size_t)(n * n)), seed((size_t)(n * n)),
        adj((size_t)(n * n), 0.0);
    for (double& x : seed) x = nd(rng);
    int dims[] = {n};
    KernelCtx ctx;
    ctx.n_in = 1;
    ctx.idata = dims;
    ctx.n_idata = 1;
    ctx.variant = kCholKnownSymmetric;
    ctx.eval_state = &es;
    ctx.in[0] = {A.data(), n * n};
    ctx.in_adj[0] = {adj.data(), n * n};
    ctx.out = {out.data(), n * n};
    ctx.out_adj_vec = {seed.data(), n * n};
    chol_k.forward(ctx);
    chol_k.backward(ctx);

    const Mat ref = stan::math::cholesky_decompose(A);
    for (int i = 0; i < n * n; ++i)
      check(out[i], ref.data()[i], "mid chol fwd");
    stan::math::nested_rev_autodiff scope;
    stan::math::var_value<Mat> Av(A);
    auto Lv = chol_ref_rev(Av);
    Var obj = stan::math::sum(
        stan::math::elt_multiply(Lv, Eigen::Map<Mat>(seed.data(), n, n)));
    stan::math::grad(obj.vi_);
    for (int i = 0; i < n * n; ++i)
      check(adj[i], Av.adj().data()[i], "mid chol bwd");
  }

  // matrix_exp_multiply & scale_matrix_exp_multiply for n = 2..32 with scratch
  // cache populated (matching StanLIR forward->backward contract).
  for (int n : {2, 4, 8, 12, 16, 20, 24, 32}) {
    const int cols = (n <= 4) ? 2 : (n >= 20 ? 1 : 3);
    Mat A(n, n), B(n, cols), G(n, cols);
    for (int i = 0; i < n * n; ++i) A.data()[i] = 0.20 * nd(rng);
    for (int i = 0; i < n * cols; ++i) {
      B.data()[i] = nd(rng);
      G.data()[i] = nd(rng);
    }
    const double t = 0.7;
    std::vector<double> out((size_t)(n * cols)), a_adj((size_t)(n * n), 0.0),
        b_adj((size_t)(n * cols), 0.0);
    double t_adj = 0.0;
    int dims[] = {n, n, n, cols};
    KernelShape kshape;
    kshape.n_in = 2;
    kshape.in_len[0] = n * n;
    kshape.in_len[1] = n * cols;
    kshape.out_len = n * cols;
    kshape.idata = dims;
    kshape.n_idata = 4;
    std::vector<double> expm_scratch((size_t)std::max<int64_t>(
        0, expm_k.scratch_size ? expm_k.scratch_size(kshape) : 0));
    std::vector<double> sexpm_scratch((size_t)std::max<int64_t>(
        0, sexpm_k.scratch_size ? sexpm_k.scratch_size(kshape) : 0));

    // Unscaled matrix_exp_multiply
    {
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.idata = dims;
      ctx.n_idata = 4;
      ctx.eval_state = &es;
      ctx.scratch = expm_scratch.empty() ? nullptr : expm_scratch.data();
      ctx.in[0] = {A.data(), n * n};
      ctx.in[1] = {B.data(), n * cols};
      ctx.in_adj[0] = {a_adj.data(), n * n};
      ctx.in_adj[1] = {b_adj.data(), n * cols};
      ctx.out = {out.data(), n * cols};
      ctx.out_adj_vec = {G.data(), n * cols};
      expm_k.forward(ctx);
      expect_true("mid expm scratch valid",
                  !expm_scratch.empty() && expm_scratch[0] == 1.0);
      expm_k.backward(ctx);
      const Mat ref = stan::math::matrix_exp_multiply(A, B);
      for (int i = 0; i < n * cols; ++i)
        check(out[i], ref.data()[i], "mid expm fwd");
      stan::math::nested_rev_autodiff scope;
      Eigen::Matrix<Var, -1, -1> Av(n, n), Bv(n, cols);
      for (int i = 0; i < n * n; ++i) Av.data()[i] = A.data()[i];
      for (int i = 0; i < n * cols; ++i) Bv.data()[i] = B.data()[i];
      Var obj = stan::math::sum(
          stan::math::elt_multiply(stan::math::matrix_exp_multiply(Av, Bv), G));
      stan::math::grad(obj.vi_);
      for (int i = 0; i < n * n; ++i)
        check(a_adj[i], Av.data()[i].adj(), "mid expm dA");
      for (int i = 0; i < n * cols; ++i)
        check(b_adj[i], Bv.data()[i].adj(), "mid expm dB");
    }

    // Scaled scale_matrix_exp_multiply
    std::fill(a_adj.begin(), a_adj.end(), 0.0);
    std::fill(b_adj.begin(), b_adj.end(), 0.0);
    t_adj = 0.0;
    {
      KernelCtx ctx;
      ctx.n_in = 3;
      ctx.idata = dims;
      ctx.n_idata = 4;
      ctx.eval_state = &es;
      ctx.scratch = sexpm_scratch.empty() ? nullptr : sexpm_scratch.data();
      ctx.in[0] = {const_cast<double*>(&t), 1};
      ctx.in[1] = {A.data(), n * n};
      ctx.in[2] = {B.data(), n * cols};
      ctx.in_adj[0] = {&t_adj, 1};
      ctx.in_adj[1] = {a_adj.data(), n * n};
      ctx.in_adj[2] = {b_adj.data(), n * cols};
      ctx.out = {out.data(), n * cols};
      ctx.out_adj_vec = {G.data(), n * cols};
      sexpm_k.forward(ctx);
      expect_true("mid sexpm scratch valid",
                  !sexpm_scratch.empty() && sexpm_scratch[0] == 1.0);
      sexpm_k.backward(ctx);
      const Mat ref = stan::math::scale_matrix_exp_multiply(t, A, B);
      for (int i = 0; i < n * cols; ++i)
        check(out[i], ref.data()[i], "mid sexpm fwd");
      stan::math::nested_rev_autodiff scope;
      Var tv = t;
      Eigen::Matrix<Var, -1, -1> Av(n, n), Bv(n, cols);
      for (int i = 0; i < n * n; ++i) Av.data()[i] = A.data()[i];
      for (int i = 0; i < n * cols; ++i) Bv.data()[i] = B.data()[i];
      Var obj = stan::math::sum(stan::math::elt_multiply(
          stan::math::scale_matrix_exp_multiply(tv, Av, Bv), G));
      stan::math::grad(obj.vi_);
      check(t_adj, tv.adj(), "mid sexpm dt");
      for (int i = 0; i < n * n; ++i)
        check(a_adj[i], Av.data()[i].adj(), "mid sexpm dA");
      for (int i = 0; i < n * cols; ++i)
        check(b_adj[i], Bv.data()[i].adj(), "mid sexpm dB");
    }
  }

  // Repeated eigenvalues / Jordan blocks for matrix_exp_multiply.
  {
    const int n = 4;
    Mat A = Mat::Zero(n, n);
    A(0, 0) = 2.0;
    A(1, 1) = 2.0;
    A(0, 1) = 1.0;
    A(2, 2) = -5.0;
    A(3, 3) = -5.0;
    A(2, 3) = 0.5;
    Mat B = Mat::Identity(n, n);
    std::vector<double> out((size_t)(n * n));
    int dims[] = {n, n, n, n};
    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.idata = dims;
    ctx.n_idata = 4;
    ctx.eval_state = &es;
    ctx.in[0] = {A.data(), n * n};
    ctx.in[1] = {B.data(), n * n};
    ctx.out = {out.data(), n * n};
    expm_k.forward(ctx);
    const Mat ref = stan::math::matrix_exp_multiply(A, B);
    for (int i = 0; i < n * n; ++i)
      check(out[i], ref.data()[i], "expm jordan fwd");
  }

  // Overflowing exp(A) with finite action exp(A) * B must fall back to Stan's
  // action algorithm instead of returning Inf (both unscaled and scaled).
  {
    const int n = 2;
    Mat A = Mat::Zero(n, n);
    A(0, 0) = 710.0;
    A(1, 1) = -710.0;
    Mat B(n, 1);
    B(0, 0) = 1e-300;
    B(1, 0) = 0.0;
    std::vector<double> out(2, 0.0);
    int dims[] = {n, n, n, 1};
    {
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.idata = dims;
      ctx.n_idata = 4;
      ctx.eval_state = &es;
      ctx.in[0] = {A.data(), n * n};
      ctx.in[1] = {B.data(), n};
      ctx.out = {out.data(), n};
      expm_k.forward(ctx);
      const Mat ref = stan::math::matrix_exp_multiply(A, B);
      expect_true("expm overflow exp(A) finite action", std::isfinite(out[0]));
      check(out[0], ref(0, 0), "expm overflow exp(A) action[0]");
      check(out[1], ref(1, 0), "expm overflow exp(A) action[1]");
    }
    {
      double t = 1.0;
      std::fill(out.begin(), out.end(), 0.0);
      KernelCtx ctx;
      ctx.n_in = 3;
      ctx.idata = dims;
      ctx.n_idata = 4;
      ctx.eval_state = &es;
      ctx.in[0] = {&t, 1};
      ctx.in[1] = {A.data(), n * n};
      ctx.in[2] = {B.data(), n};
      ctx.out = {out.data(), n};
      sexpm_k.forward(ctx);
      const Mat ref = stan::math::scale_matrix_exp_multiply(t, A, B);
      expect_true("sexpm overflow exp(tA) finite action",
                  std::isfinite(out[0]));
      check(out[0], ref(0, 0), "sexpm overflow exp(tA) action[0]");
      check(out[1], ref(1, 0), "sexpm overflow exp(tA) action[1]");
    }
  }

  // Underflowing exp(A) with extreme-magnitude B must preserve the finite
  // action (A = diag(-750, 0), B = [1e300, 0]' -> ~1.90168e-26, not 0).
  {
    const int n = 2;
    Mat A = Mat::Zero(n, n);
    A(0, 0) = -750.0;
    A(1, 1) = 0.0;
    Mat B(n, 1);
    B(0, 0) = 1e300;
    B(1, 0) = 0.0;
    std::vector<double> out(2, 0.0);
    int dims[] = {n, n, n, 1};
    {
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.idata = dims;
      ctx.n_idata = 4;
      ctx.eval_state = &es;
      ctx.in[0] = {A.data(), n * n};
      ctx.in[1] = {B.data(), n};
      ctx.out = {out.data(), n};
      expm_k.forward(ctx);
      const Mat ref = stan::math::matrix_exp_multiply(A, B);
      expect_true("expm underflow exp(A) nonzero action", out[0] > 0.0);
      check(out[0], ref(0, 0), "expm underflow exp(A) action[0]");
      check(out[1], ref(1, 0), "expm underflow exp(A) action[1]");
    }
    {
      double t = 1.0;
      std::fill(out.begin(), out.end(), 0.0);
      KernelCtx ctx;
      ctx.n_in = 3;
      ctx.idata = dims;
      ctx.n_idata = 4;
      ctx.eval_state = &es;
      ctx.in[0] = {&t, 1};
      ctx.in[1] = {A.data(), n * n};
      ctx.in[2] = {B.data(), n};
      ctx.out = {out.data(), n};
      sexpm_k.forward(ctx);
      const Mat ref = stan::math::scale_matrix_exp_multiply(t, A, B);
      expect_true("sexpm underflow exp(tA) nonzero action", out[0] > 0.0);
      check(out[0], ref(0, 0), "sexpm underflow exp(tA) action[0]");
      check(out[1], ref(1, 0), "sexpm underflow exp(tA) action[1]");
    }
  }

  // High-norm scale_matrix_exp_multiply(t, A, B) with t > 1 (||t*A||_1 ~ 143):
  // Stan Math's matrix_exp_action_handler forgets to scale normA by |t|, losing
  // ~5% accuracy; stanli's Pade scaling-and-squaring matches exp(t*A)*B
  // closely.
  {
    const int n = 6, cols = 2;
    double t = 4.7624413555373675;
    Mat A(n, n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) A(i, j) = 2.5 + 0.5 * ((i * 3 + j * 5) % 9);
    Mat B(n, cols);
    for (int j = 0; j < cols; ++j)
      for (int i = 0; i < n; ++i) B(i, j) = 0.1 * (i + 1) - 0.15 * j;
    int dims[4] = {n, n, n, cols};
    std::vector<double> out((size_t)(n * cols), 0.0);
    KernelCtx ctx;
    ctx.n_in = 3;
    ctx.idata = dims;
    ctx.n_idata = 4;
    ctx.eval_state = &es;
    ctx.in[0] = {&t, 1};
    ctx.in[1] = {A.data(), n * n};
    ctx.in[2] = {B.data(), n * cols};
    ctx.out = {out.data(), n * cols};
    sexpm_k.forward(ctx);
    const Mat exact = stan::math::matrix_exp((t * A).eval()) * B;
    for (int i = 0; i < n * cols; ++i)
      check(out[(size_t)i], exact.data()[i], "sexpm high-norm vs matrix_exp*B");
  }

  // n = 40, ||t*Q||_1 ~ 304 (above old kExpMulPadeMax = 32): verifies both
  // value and reverse-mode gradients (t, A, B) match matrix_exp(t*A)*B and
  // central finite differences accurately while reusing cached exp(t*A).
  // Also tests a smaller t where dt is strictly O(1).
  {
    const int n = 40, cols = 2;
    Mat Q = Mat::Zero(n, n);
    for (int i = 0; i < n; ++i) {
      double row_sum = 0.0;
      for (int j = 0; j < n; ++j) {
        if (i == j) continue;
        const double v = ((i + j) % 5 == 0) ? 3.5 : 1.0;
        Q(i, j) = v;
        row_sum += v;
      }
      Q(i, i) = -row_sum;
    }
    const double q_l1 = Q.cwiseAbs().colwise().sum().maxCoeff();
    Mat B(n, cols);
    for (int j = 0; j < cols; ++j)
      for (int i = 0; i < n; ++i)
        B(i, j) = std::sin(0.17 * (i + 1) + 0.31 * (j + 1));
    Mat G(n, cols);
    for (int j = 0; j < cols; ++j)
      for (int i = 0; i < n; ++i)
        G(i, j) = std::cos(0.13 * (i + 2) - 0.23 * (j + 1));
    int dims[4] = {n, n, n, cols};
    KernelShape shape;
    shape.n_in = 3;
    shape.idata = dims;
    shape.n_idata = 4;
    auto check_tol = [&](double got, double want, const char* tag, double tol) {
      const double scale = std::max(1.0, std::abs(want));
      if (!(std::abs(got - want) <= tol * scale)) {
        ++failures;
        std::printf("FAIL %s: got=%.17g want=%.17g rel=%.3e tol=%.3e\n", tag,
                    got, want, std::abs(got - want) / scale, tol);
      }
    };
    for (double target_norm : {304.0, 2.0}) {
      double t = target_norm / q_l1;
      std::vector<double> out((size_t)(n * cols), 0.0);
      double dt = 0.0;
      std::vector<double> dQ((size_t)(n * n), 0.0);
      std::vector<double> dB((size_t)(n * cols), 0.0);
      std::vector<double> scratch_buf(
          (size_t)std::max<int64_t>(0, sexpm_k.scratch_size(shape)), 0.0);
      KernelCtx ctx;
      ctx.n_in = 3;
      ctx.idata = dims;
      ctx.n_idata = 4;
      ctx.eval_state = &es;
      ctx.scratch = scratch_buf.empty() ? nullptr : scratch_buf.data();
      ctx.in[0] = {&t, 1};
      ctx.in[1] = {Q.data(), n * n};
      ctx.in[2] = {B.data(), n * cols};
      ctx.in_adj[0] = {&dt, 1};
      ctx.in_adj[1] = {dQ.data(), n * n};
      ctx.in_adj[2] = {dB.data(), n * cols};
      ctx.out = {out.data(), n * cols};
      ctx.out_adj_vec = {G.data(), n * cols};
      sexpm_k.forward(ctx);
      sexpm_k.backward(ctx);
      expect_true("sexpm n=40 caches exp(tA)",
                  !scratch_buf.empty() && scratch_buf[0] == 1.0);
      const Mat exact = stan::math::matrix_exp((t * Q).eval()) * B;
      for (int i = 0; i < n * cols; ++i)
        check_tol(out[(size_t)i], exact.data()[i], "sexpm n=40 value", 1e-11);
      const double eps = (target_norm > 10.0) ? 1e-6 : 1e-7;
      auto eval_loss = [&](double tt, Mat QQ, Mat BB) {
        std::vector<double> tmp((size_t)(n * cols), 0.0);
        KernelCtx c2;
        c2.n_in = 3;
        c2.idata = dims;
        c2.n_idata = 4;
        c2.eval_state = &es;
        c2.in[0] = {&tt, 1};
        c2.in[1] = {QQ.data(), n * n};
        c2.in[2] = {BB.data(), n * cols};
        c2.out = {tmp.data(), n * cols};
        sexpm_k.forward(c2);
        return Eigen::Map<const Mat>(tmp.data(), n, cols).cwiseProduct(G).sum();
      };
      const double fd_t =
          (eval_loss(t + eps, Q, B) - eval_loss(t - eps, Q, B)) / (2.0 * eps);
      check_tol(dt, fd_t, "sexpm n=40 dt vs fd", 1e-6);
      const Mat dB_ref = stan::math::matrix_exp((t * Q).eval()).transpose() * G;
      for (int i = 0; i < n * cols; ++i)
        check_tol(dB[(size_t)i], dB_ref.data()[i], "sexpm n=40 dB", 1e-11);
      for (int idx : {0, 1, 5, 39, 41, 123, 799, 1599}) {
        Mat Qp = Q, Qm = Q;
        Qp.data()[idx] += eps;
        Qm.data()[idx] -= eps;
        const double fd_q =
            (eval_loss(t, Qp, B) - eval_loss(t, Qm, B)) / (2.0 * eps);
        check_tol(dQ[(size_t)idx], fd_q, "sexpm n=40 dQ vs fd", 1e-6);
      }
    }
  }

  // diag_pre_multiply(v_with_NaN, L) -> 32x32 triangular GEMM backward with
  // kGemmCheckLeftFinite | kGemmFullTriAdj must match full GEMM NaN adjoint.
  {
    const Kernel& gemm_k = *find_kernel(OP_GEMM);
    const int n = 32;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> M((size_t)(n * n), 0.0), B((size_t)(n * n), 1.0),
        dO((size_t)(n * n), 1.0);
    for (int j = 0; j < n; ++j)
      for (int i = j; i < n; ++i) M[(size_t)(i + j * n)] = 1.0;
    // Row 0 scaled by NaN puts NaN in the strict upper triangle too.
    for (int j = 0; j < n; ++j) M[(size_t)(j * n)] = nan;
    std::vector<double> o0((size_t)(n * n)), o1((size_t)(n * n));
    std::vector<double> da0((size_t)(n * n), 0.0), da1((size_t)(n * n), 0.0);
    std::vector<double> db0((size_t)(n * n), 0.0), db1((size_t)(n * n), 0.0);
    int dims[] = {n, n, n};
    for (int pass = 0; pass < 2; ++pass) {
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.idata = dims;
      ctx.n_idata = 3;
      ctx.variant = pass == 0 ? 0
                              : static_cast<uint8_t>(kGemmLeftLowerTri |
                                                     kGemmCheckLeftFinite |
                                                     kGemmFullTriAdj);
      ctx.eval_state = &es;
      ctx.in[0] = {M.data(), n * n};
      ctx.in[1] = {B.data(), n * n};
      ctx.in_adj[0] = {pass == 0 ? da0.data() : da1.data(), n * n};
      ctx.in_adj[1] = {pass == 0 ? db0.data() : db1.data(), n * n};
      ctx.out = {pass == 0 ? o0.data() : o1.data(), n * n};
      ctx.out_adj_vec = {dO.data(), n * n};
      gemm_k.forward(ctx);
      gemm_k.backward(ctx);
    }
    for (size_t i = 0; i < o0.size(); ++i) {
      check(o1[i], o0[i], "diag_pre_mul NaN 32x32 fwd", true);
      check(da1[i], da0[i], "diag_pre_mul NaN 32x32 dA", true);
      check(db1[i], db0[i], "diag_pre_mul NaN 32x32 dB", true);
    }
  }

  // mdivide_left_spd must validate positive definiteness even when k == 0, and
  // must reject LLT factors whose diagonal contains NaN/Inf.
  {
    const Kernel& spd_k = *find_kernel(OP_MDIVIDE_LEFT_SPD);
    const int n = 24;
    auto expect_throws = [&](const Mat& A, int k, const char* tag) {
      std::vector<double> b((size_t)(n * k), 0.0), out((size_t)(n * k), 0.0);
      int dims[] = {n, k};
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.idata = dims;
      ctx.n_idata = 2;
      ctx.eval_state = &es;
      ctx.in[0] = {const_cast<double*>(A.data()), n * n};
      ctx.in[1] = {b.data(), n * k};
      ctx.out = {out.data(), n * k};
      bool threw = false;
      try {
        spd_k.forward(ctx);
      } catch (const std::domain_error&) {
        threw = true;
      }
      expect_true(tag, threw);
    };
    Mat neg_id = -Mat::Identity(n, n);
    expect_throws(neg_id, 0, "mdivide_left_spd(-I_24, 24x0) throws");
    Mat inf_nan = Mat::Identity(n, n);
    inf_nan(1, 1) = std::numeric_limits<double>::infinity();
    inf_nan(0, 1) = 1e200;
    inf_nan(1, 0) = 1e200;
    expect_throws(inf_nan, 1, "mdivide_left_spd Inf/NaN pivot throws");
  }
}

static void test_eigen_dgemm_into() {
  std::mt19937_64 rng(0xC44AULL);
  std::uniform_real_distribution<double> dist(-1.5, 1.5);
  const int64_t shapes[][3] = {
      {1, 1, 1},    {3, 5, 7},    {4, 4, 4},    {5, 7, 6},    {8, 6, 4},
      {10, 10, 10}, {16, 16, 16}, {20, 10, 20}, {20, 20, 20}, {33, 19, 32},
  };
  for (const auto& s : shapes) {
    const int64_t m = s[0], n = s[1], k = s[2];
    for (bool ta : {false, true}) {
      for (bool tb : {false, true}) {
        const int64_t ar = ta ? k : m, ac = ta ? m : k;
        const int64_t br = tb ? n : k, bc = tb ? k : n;
        const int64_t lda = ar + 2, ldb = br + 3;
        std::vector<double> abuf(lda * ac, 99.0), bbuf(ldb * bc, -99.0);
        Mat A(ar, ac), B(br, bc), C0(m, n);
        for (int64_t j = 0; j < ac; ++j)
          for (int64_t i = 0; i < ar; ++i)
            abuf[i + j * lda] = A(i, j) = dist(rng);
        for (int64_t j = 0; j < bc; ++j)
          for (int64_t i = 0; i < br; ++i)
            bbuf[i + j * ldb] = B(i, j) = dist(rng);
        for (int64_t j = 0; j < n; ++j)
          for (int64_t i = 0; i < m; ++i) C0(i, j) = dist(rng);
        const Mat opA = ta ? Mat(A.transpose()) : A;
        const Mat opB = tb ? Mat(B.transpose()) : B;
        const Mat prod = opA * opB;
        for (double alpha : {0.0, -1.7}) {
          for (double beta : {0.0, 1.0, -0.5}) {
            Mat out = (beta == 0.0)
                          ? Mat::Constant(
                                m, n, std::numeric_limits<double>::quiet_NaN())
                          : C0;
            stanli::eigen_dgemm_into(out.data(), m, n, k, abuf.data(), lda, ta,
                                     bbuf.data(), ldb, tb, alpha, beta);
            const Mat want =
                (beta == 0.0 ? Mat::Zero(m, n) : Mat(beta * C0)) + alpha * prod;
            for (int64_t i = 0; i < m * n; ++i)
              check(out.data()[i], want.data()[i], "eigen_dgemm_into");
          }
        }
      }
    }
  }
  // Aliasing with beta == 1.0 must skip Accelerate/JIT fast paths; k <= stack
  // path packs operands in eigen_dgemm_into's Eigen fallback before writing.
  {
    const int64_t n = 16;
    Mat A(n, n), B(n, n);
    for (int64_t i = 0; i < n * n; ++i) {
      A.data()[i] = dist(rng);
      B.data()[i] = dist(rng);
    }
    Mat C = A;
    const Mat ref_a = 1.5 * A * B + A;
    stanli::eigen_dgemm_into(C.data(), n, n, n, C.data(), n, false, B.data(), n,
                             false, 1.5, 1.0);
    for (int64_t i = 0; i < n * n; ++i)
      check(C.data()[i], ref_a.data()[i], "eigen_dgemm_into alias out==a");
    C = B;
    const Mat ref_b = 1.5 * A * B + B;
    stanli::eigen_dgemm_into(C.data(), n, n, n, A.data(), n, false, C.data(), n,
                             false, 1.5, 1.0);
    for (int64_t i = 0; i < n * n; ++i)
      check(C.data()[i], ref_b.data()[i], "eigen_dgemm_into alias out==b");
  }
  // k == 0, beta == 0 with NaN output.
  {
    Mat out = Mat::Constant(6, 5, std::numeric_limits<double>::quiet_NaN());
    stanli::eigen_dgemm_into(out.data(), 6, 5, 0, nullptr, 6, false, nullptr, 5,
                             false, 2.0, 0.0);
    for (int64_t i = 0; i < 30; ++i)
      check(out.data()[i], 0.0, "eigen_dgemm_into k==0 beta==0", true);
  }
}

static void test_matrix_exp_3x3_block_and_getrs() {
  using namespace stanli;
  ScratchArena arena;
  std::mt19937_64 rng(4646ULL);
  std::uniform_real_distribution<double> udist(-3.0, 3.0);
  int used_block = 0;
  double max_rel = 0.0;
  auto check_mat = [&](const double a[9], const char* tag, bool expect_ok) {
    double fast[9]{}, pade[9]{};
    Eigen::Map<const Mat> am(a, 3, 3);
    Eigen::Map<Mat> fm(fast, 3, 3), pm(pade, 3, 3);
    const bool ok = matrix_exp_detail::matrix_exp_3x3_block_fwd(a, fast);
    if (expect_ok) expect_true(tag, ok);
    matrix_exp_detail::matrix_exp_pade_fwd(&arena, am, pm);
    if (ok) {
      ++used_block;
      expect_true("mexp3 block zero upper", fast[3] == 0.0 && fast[6] == 0.0);
      const double scale = std::max(1.0, pm.cwiseAbs().maxCoeff());
      for (int i = 0; i < 9; ++i) {
        if (i == 3 || i == 6) continue;
        const double denom =
            std::max({1e-12 * scale, std::abs(pade[i]), std::abs(fast[i])});
        const double rel = std::abs(fast[i] - pade[i]) / denom;
        if (rel > max_rel) max_rel = rel;
        if (rel > 1e-10) {
          std::printf("FAIL %s i=%d fast=%.17g pade=%.17g rel=%.3e\n", tag, i,
                      fast[i], pade[i], rel);
          expect_true(tag, false);
        }
      }
    }
  };
  // PK-shaped (real eig), complex eig, zero coupling, near-singular, extremes.
  const double pk[9] = {-1.2, 1.2, 0.0, 0.0, -0.7, 0.5, 0.0, 0.3, -0.3};
  check_mat(pk, "mexp3 block pk", true);
  const double cplx[9] = {-0.5, 0.4, -0.3, 0.0, -0.2, 1.5, 0.0, -1.5, -0.2};
  check_mat(cplx, "mexp3 block complex", true);
  const double zero_u[9] = {-0.8, 0.0, 0.0, 0.0, -0.2, 0.5, 0.0, 0.3, -0.4};
  check_mat(zero_u, "mexp3 block u==0", true);
  const double near_sing[9] = {-1.0, 1.0, 0.5, 0.0, -1.0 + 1e-9,
                               0.0,  0.0, 0.0, -2.0};
  check_mat(near_sing, "mexp3 near singular", false);
  const double big_a[9] = {705.0, 1.0, 0.0, 0.0, -1.0, 0.5, 0.0, 0.3, -0.3};
  expect_true("mexp3 big a fallback",
              !matrix_exp_detail::matrix_exp_3x3_block_fwd(big_a, nullptr));
  // Tiny coupling with tiny diagonal shift: must not silently underflow to 0.
  {
    const double tiny_c[9] = {0.0, 1e-250, 1e-250, 0.0,   1e-100,
                              0.0, 0.0,    0.0,    2e-100};
    double out[9]{};
    matrix_exp_eval(&arena, Eigen::Map<const Mat>(tiny_c, 3, 3),
                    Eigen::Map<Mat>(out, 3, 3));
    expect_true("mexp3 tiny coupling out[1]",
                std::abs(out[1] - 1e-250) <= 1e-12 * 1e-250);
    expect_true("mexp3 tiny coupling out[2]",
                std::abs(out[2] - 1e-250) <= 1e-12 * 1e-250);
    const double tiny_u[9] = {0.0, 1e-250, 1e-250, 0.0, 1.0,
                              0.0, 0.0,    0.0,    2.0};
    double out2[9]{};
    expect_true("mexp3 tiny u normal B fast",
                matrix_exp_detail::matrix_exp_3x3_block_fwd(tiny_u, out2));
    expect_true(
        "mexp3 tiny u normal B out[1]",
        std::abs(out2[1] - (std::exp(1.0) - 1.0) * 1e-250) <= 1e-12 * 1e-250);
    expect_true("mexp3 tiny u normal B out[2]",
                std::abs(out2[2] - (std::exp(2.0) - 1.0) * 0.5 * 1e-250) <=
                    1e-12 * 1e-250);
    // Decoupled structural zero row stays on the fast path; subnormal x falls
    // back cleanly.
    const double struct_zero[9] = {0.0, 1e-250, 0.0, 0.0, 1.0,
                                   0.0, 0.0,    0.0, 2.0};
    double out3[9]{};
    expect_true("mexp3 structural zero fast",
                matrix_exp_detail::matrix_exp_3x3_block_fwd(struct_zero, out3));
    expect_true(
        "mexp3 structural zero out[1]",
        std::abs(out3[1] - (std::exp(1.0) - 1.0) * 1e-250) <= 1e-12 * 1e-250);
    expect_true("mexp3 structural zero out[2]", out3[2] == 0.0);
    const double sub_x[9] = {0.0, 1e-307, 0.0, 0.0,  100.0,
                             0.0, 0.0,    0.0, 200.0};
    expect_true("mexp3 subnormal x fallback",
                !matrix_exp_detail::matrix_exp_3x3_block_fwd(sub_x, out3));
    // b*c underflow in 2x2 spectral path must fall back (not drop e1*p1_11).
    const double bc_uf[9] = {0.0,    0.0, 0.0,    0.0,   700.0,
                             1e-200, 0.0, 1e-200, -700.0};
    const double bc_uf2[4] = {700.0, 1e-200, 1e-200, -700.0};
    expect_true("mexp2 bc underflow fallback",
                !matrix_exp_detail::matrix_exp_2x2_fwd(bc_uf2, out3));
    expect_true("mexp3 bc underflow fallback",
                !matrix_exp_detail::matrix_exp_3x3_block_fwd(bc_uf, out3));
    matrix_exp_eval(&arena, Eigen::Map<const Mat>(bc_uf, 3, 3),
                    Eigen::Map<Mat>(out3, 3, 3));
    expect_true("mexp3 bc underflow out[8]",
                std::abs(out3[8] - 5.174653340484717e-103) <=
                    1e-9 * 5.174653340484717e-103);
    // Inverse entry s01 underflowing to -0.0 must fall back (Padé matches
    // baseline).
    const double s_uf[9] = {0.0, 1e-305, 1e12,   0.0,   -100.0,
                            0.0, 0.0,    1e-320, -200.0};
    expect_true("mexp3 s underflow fallback",
                !matrix_exp_detail::matrix_exp_3x3_block_fwd(s_uf, out3));
  }
  for (int t = 0; t < 1000; ++t) {
    double a[9] = {udist(rng), udist(rng), udist(rng), 0.0,       udist(rng),
                   udist(rng), 0.0,        udist(rng), udist(rng)};
    check_mat(a, "mexp3 block rand", false);
  }
  expect_true("mexp3 block random hit rate", used_block > 500);
  // getrs_3x3 exact parity vs small_getrs across trans=false/true + pivoting.
  for (int t = 0; t < 50; ++t) {
    double lu[9], rhs1[9], rhs2[9];
    int64_t piv[3]{};
    for (int i = 0; i < 9; ++i) {
      lu[i] = udist(rng) + (i % 4 == 0 ? 4.0 : 0.0);
      rhs1[i] = rhs2[i] = udist(rng);
    }
    const int info = matrix_exp_detail::small_getrf(3, lu, piv);
    expect_true("getrf 3x3 nonsing", info == 0);
    for (bool tr : {false, true}) {
      std::copy_n(rhs2, 9, rhs1);
      matrix_exp_detail::getrs_3x3(tr, lu, piv, rhs1);
      matrix_exp_detail::small_getrs(tr, 3, lu, piv, rhs2);
      for (int i = 0; i < 9; ++i)
        check(rhs1[i], rhs2[i], "getrs_3x3 vs small_getrs", true);
    }
  }
  // Tiny diagonal triggers portable::getrs fallback cleanly.
  {
    double lu[9] = {1e-300, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    int64_t piv[3] = {0, 1, 2};
    double r1[9] = {1e-300, 2.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    double r2[9];
    std::copy_n(r1, 9, r2);
    matrix_exp_detail::getrs_3x3(false, lu, piv, r1);
    dense_blas::portable::getrs(false, 3, 3, lu, 3, piv, r2, 3);
    for (int i = 0; i < 9; ++i) check(r1[i], r2[i], "getrs_3x3 fallback", true);
  }
  std::printf("mexp3 block: used=%d max_rel=%.3e\n", used_block, max_rel);
}

int main(int argc, char** argv) {
  // Optional local UBSan diagnostic: the pinned Stan Math blocked routine
  // itself binds an empty Eigen block reference at its final panel. The
  // default (including CI's ASan-only run) always tests both algorithms.
  const bool unblocked_only =
      argc == 2 && std::strcmp(argv[1], "--unblocked-only") == 0;
  if (argc > 1 && !unblocked_only) return 2;
  for (int n : {0, 1, 5, 9, 10, 11, 12, 21})
    for (int d : {1, 3})
      for (int mask = 0; mask < 8; ++mask) {
        gp(n, d, mask, stanli::kGpExpQuad, false);
        gp(n, d, mask, stanli::kGpExpQuad, true);
      }
  for (auto variant :
       {stanli::kGpMatern32, stanli::kGpMatern52, stanli::kGpExponential})
    for (int n : {0, 1, 5, 12})
      for (int d : {1, 3})
        for (int mask = 0; mask < 8; ++mask) {
          gp(n, d, mask, variant, false);
          gp(n, d, mask, variant, true);
        }
  for (auto family : {stanli::kGpExpQuad, stanli::kGpMatern32,
                      stanli::kGpMatern52, stanli::kGpExponential}) {
    for (int n : {0, 1, 5, 12})
      for (int d : {1, 2, 3})
        for (int active = 0; active < 16; ++active)
          gp_per_dimension(n, d, active, family, (active & 8) != 0);
    gp_per_dimension_count(family);
    gp_dist_table_rebind_test();
  }
  for (auto variant :
       {stanli::kGpMatern32, stanli::kGpMatern52, stanli::kGpExponential})
    for (int n : {1, 7, 30})
      for (int active : {0, 2, 4, 6, 7})
        gp(n, 2, active, variant, false, .7, 1.3, .7, true);
  gp(4, 2, 7, stanli::kGpExpQuad, false, 1e-110);
  gp(4, 2, 7, stanli::kGpExpQuad, false, 1e110);
  for (double sigma : {1e-155, 1e-100, 1e100, 1e150})
    gp(4, 2, 6, stanli::kGpExpQuad, false, 0.7, sigma);
  gp(4, 2, 6, stanli::kGpExpQuad, false, 0.7, 1e150, 1e100);
  for (int n : {0, 1, 2, 4, 5, 8, 9, 16, 32, 35, 36, 40, 63, 64, 80, 101, 128})
    if (!unblocked_only || n <= 35) chol(n);
  // Verify kGemmLeftLowerTri OP_GEMM matches full dense L * X forward and
  // backward (on L's lower triangle and all of X) across Eigen triangularView
  // and Accelerate dtrmm thresholds.
  {
    using namespace stanli;
    const Kernel& k = *find_kernel(OP_GEMM);
    for (const auto shape : {std::pair{4, 3}, {40, 1}, {101, 3}, {70, 12}}) {
      const int n = shape.first, m = shape.second;
      std::mt19937 rng(static_cast<unsigned>(n * 31 + m));
      std::uniform_real_distribution<double> u(-1.0, 1.0);
      Mat L = Mat::Zero(n, n), X(n, m), seed(n, m);
      for (int j = 0; j < n; ++j)
        for (int i = j; i < n; ++i) L(i, j) = u(rng);
      for (int i = 0; i < n * m; ++i) {
        X.data()[i] = u(rng);
        seed.data()[i] = u(rng);
      }
      auto run_gemm = [&](uint8_t variant) {
        Mat out(n, m), dL = Mat::Zero(n, n), dX = Mat::Zero(n, m);
        int dims[] = {n, n, m};
        KernelCtx ctx;
        ctx.n_in = 2;
        ctx.idata = dims;
        ctx.n_idata = 3;
        ctx.variant = variant;
        ctx.in[0] = {L.data(), (int64_t)n * n};
        ctx.in[1] = {X.data(), (int64_t)n * m};
        ctx.in_adj[0] = {dL.data(), (int64_t)n * n};
        ctx.in_adj[1] = {dX.data(), (int64_t)n * m};
        ctx.out = {out.data(), (int64_t)n * m};
        ctx.out_adj_vec = {seed.data(), (int64_t)n * m};
        k.forward(ctx);
        k.backward(ctx);
        return std::tuple{out, dL, dX};
      };
      auto [out_d, dL_d, dX_d] = run_gemm(0);
      auto [out_t, dL_t, dX_t] = run_gemm(kGemmLeftLowerTri);
      for (int i = 0; i < n * m; ++i) {
        check(out_t.data()[i], out_d.data()[i], "gemm_tri fwd");
        check(dX_t.data()[i], dX_d.data()[i], "gemm_tri dX");
      }
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          if (i >= j)
            check(dL_t(i, j), dL_d(i, j), "gemm_tri dL lower");
          else
            check(dL_t(i, j), 0.0, "gemm_tri dL strict upper untouched", true);
        }
    }
    // Non-finite operand parity: 40x40 identity Cholesky factor times a vector
    // containing Inf must preserve dense GEMM's 0 * Inf = NaN propagation.
    {
      constexpr int n = 40;
      Mat L = Mat::Identity(n, n);
      Mat X = Mat::Zero(n, 1);
      X(0, 0) = std::numeric_limits<double>::infinity();
      Mat seed = Mat::Constant(n, 1, 1.0);
      auto run_nonfinite = [&](uint8_t variant) {
        Mat out(n, 1), dL = Mat::Zero(n, n), dX = Mat::Zero(n, 1);
        int dims[] = {n, n, 1};
        KernelCtx ctx;
        ctx.n_in = 2;
        ctx.idata = dims;
        ctx.n_idata = 3;
        ctx.variant = variant;
        ctx.in[0] = {L.data(), (int64_t)n * n};
        ctx.in[1] = {X.data(), n};
        ctx.in_adj[0] = {dL.data(), (int64_t)n * n};
        ctx.in_adj[1] = {dX.data(), n};
        ctx.out = {out.data(), n};
        ctx.out_adj_vec = {seed.data(), n};
        k.forward(ctx);
        k.backward(ctx);
        return std::tuple{out, dL, dX};
      };
      auto [out_d, dL_d, dX_d] = run_nonfinite(0);
      auto [out_t, dL_t, dX_t] = run_nonfinite(kGemmLeftLowerTri);
      for (int i = 0; i < n; ++i) {
        check(out_t.data()[i], out_d.data()[i], "gemm_tri inf fwd", true);
        check(dX_t.data()[i], dX_d.data()[i], "gemm_tri inf dX", true);
      }
      for (int i = 0; i < n * n; ++i)
        check(dL_t.data()[i], dL_d.data()[i], "gemm_tri inf dL", true);
    }
    // Wave 3B R1 regression: gemm_bwd_dynamic cb==1 dB dot reduction must
    // match Eigen's SIMD pairwise dot on extreme canceling terms (0, not Inf).
    {
      Mat A = Mat::Ones(4, 1);
      Mat B = Mat::Ones(1, 1);
      Mat G(4, 1);
      G << 1e308, 1e308, -1e308, -1e308;
      Mat out(4, 1), dA = Mat::Zero(4, 1), dB = Mat::Zero(1, 1);
      int dims[] = {4, 1, 1};
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.idata = dims;
      ctx.n_idata = 3;
      ctx.variant = 0;
      ctx.in[0] = {A.data(), 4};
      ctx.in[1] = {B.data(), 1};
      ctx.in_adj[0] = {dA.data(), 4};
      ctx.in_adj[1] = {dB.data(), 1};
      ctx.out = {out.data(), 4};
      ctx.out_adj_vec = {G.data(), 4};
      k.forward(ctx);
      k.backward(ctx);
      stan::math::nested_rev_autodiff scope;
      stan::math::var_value<Mat> av(A), bv(B);
      auto prod = stan::math::multiply(av, bv);
      Var obj = stan::math::sum(stan::math::elt_multiply(prod, G));
      stan::math::grad(obj.vi_);
      check(dB(0, 0), bv.adj()(0, 0), "gemm cb=1 cancel dB", true);
    }
    // Wave 4B: thin-right left-lower (cb=2,3 incl. Accelerate pad-to-4) and
    // right/upper triangular GEMM forward+backward dispatch against Stan Math.
    for (int n : {16, 32, 101}) {
      for (int cb : {2, 3}) {
        Mat L = Mat::Zero(n, n);
        Mat B(n, cb), seed(n, cb);
        for (int j = 0; j < n; ++j) {
          L(j, j) = 1.2 + 0.01 * j;
          for (int i = j + 1; i < n; ++i)
            L(i, j) = 0.03 * std::sin(0.17 * (i + j));
        }
        for (int j = 0; j < cb; ++j)
          for (int i = 0; i < n; ++i) {
            B(i, j) = std::sin(0.23 * (i + 1) * (j + 1));
            seed(i, j) = std::cos(0.19 * (i + 2 * j + 1));
          }
        Mat out(n, cb), dL = Mat::Zero(n, n), dB = Mat::Zero(n, cb);
        int dims[] = {n, n, cb};
        KernelCtx ctx;
        ctx.n_in = 2;
        ctx.idata = dims;
        ctx.n_idata = 3;
        ctx.variant = kGemmLeftLowerTri;
        ctx.in[0] = {L.data(), (int64_t)n * n};
        ctx.in[1] = {B.data(), (int64_t)n * cb};
        ctx.in_adj[0] = {dL.data(), (int64_t)n * n};
        ctx.in_adj[1] = {dB.data(), (int64_t)n * cb};
        ctx.out = {out.data(), (int64_t)n * cb};
        ctx.out_adj_vec = {seed.data(), (int64_t)n * cb};
        k.forward(ctx);
        k.backward(ctx);
        Mat want_out = L.triangularView<Eigen::Lower>() * B;
        Mat want_dB = L.triangularView<Eigen::Lower>().transpose() * seed;
        Mat want_dL = (seed * B.transpose()).triangularView<Eigen::Lower>();
        double max_o = (out - want_out).cwiseAbs().maxCoeff();
        double max_db = (dB - want_dB).cwiseAbs().maxCoeff();
        double max_dl = (dL - want_dL).cwiseAbs().maxCoeff();
        expect_true("gemm thin-right left-lower fwd", max_o < 1e-11);
        expect_true("gemm thin-right left-lower dB", max_db < 1e-11);
        expect_true("gemm thin-right left-lower dL", max_dl < 1e-11);
      }
    }
    // Right-triangular (lower & upper) and left-upper trmm dispatch (n=32,
    // ra=20)
    for (uint8_t v :
         {kGemmLeftUpperTri, kGemmRightLowerTri, kGemmRightUpperTri}) {
      const bool is_left = (v == kGemmLeftUpperTri);
      const bool is_lower = (v == kGemmRightLowerTri);
      const int n = 32, other = 20;
      const int ra = is_left ? n : other;
      const int ca = is_left ? n : n;
      const int cb = is_left ? other : n;
      Mat A(ra, ca), B(ca, cb), seed(ra, cb);
      for (int j = 0; j < ca; ++j)
        for (int i = 0; i < ra; ++i) A(i, j) = std::sin(0.11 * (i + 3 * j));
      for (int j = 0; j < cb; ++j)
        for (int i = 0; i < ca; ++i) B(i, j) = std::cos(0.13 * (2 * i + j));
      for (int j = 0; j < cb; ++j)
        for (int i = 0; i < ra; ++i) seed(i, j) = std::sin(0.07 * (i + j + 1));
      if (is_left)
        A = A.triangularView<Eigen::Upper>();
      else if (is_lower)
        B = B.triangularView<Eigen::Lower>();
      else
        B = B.triangularView<Eigen::Upper>();
      Mat out(ra, cb), dA = Mat::Zero(ra, ca), dB = Mat::Zero(ca, cb);
      int dims[] = {ra, ca, cb};
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.idata = dims;
      ctx.n_idata = 3;
      ctx.variant = static_cast<uint8_t>(v | kGemmFullTriAdj);
      ctx.in[0] = {A.data(), (int64_t)ra * ca};
      ctx.in[1] = {B.data(), (int64_t)ca * cb};
      ctx.in_adj[0] = {dA.data(), (int64_t)ra * ca};
      ctx.in_adj[1] = {dB.data(), (int64_t)ca * cb};
      ctx.out = {out.data(), (int64_t)ra * cb};
      ctx.out_adj_vec = {seed.data(), (int64_t)ra * cb};
      k.forward(ctx);
      k.backward(ctx);
      Mat want_out = A * B;
      Mat want_dA = seed * B.transpose();
      Mat want_dB = A.transpose() * seed;
      expect_true("gemm tri trmm fwd",
                  (out - want_out).cwiseAbs().maxCoeff() < 1e-11);
      expect_true("gemm tri trmm dA",
                  (dA - want_dA).cwiseAbs().maxCoeff() < 1e-11);
      expect_true("gemm tri trmm dB",
                  (dB - want_dB).cwiseAbs().maxCoeff() < 1e-11);
    }
    // Wave 3B R1 regression: chol_bwd_murray_col (n=36) must fall back to
    // chol_bwd_blocked on non-finite seed entries to match Stan Math's NaNs.
    {
      constexpr int n = 36;
      Mat A = Mat::Identity(n, n);
      Mat G = Mat::Zero(n, n);
      G(0, 0) = std::numeric_limits<double>::infinity();
      Mat out(n, n), adj = Mat::Zero(n, n);
      int dims[] = {n};
      KernelCtx ctx;
      ctx.n_in = 1;
      ctx.idata = dims;
      ctx.n_idata = 1;
      ctx.in[0] = {A.data(), n * n};
      ctx.in_adj[0] = {adj.data(), n * n};
      ctx.out = {out.data(), n * n};
      ctx.out_adj_vec = {G.data(), n * n};
      const Kernel& ck = *find_kernel(OP_CHOLESKY);
      ck.forward(ctx);
      ck.backward(ctx);
      stan::math::nested_rev_autodiff scope;
      stan::math::var_value<Mat> av(A);
      auto fac = chol_ref_rev(av);
      Var obj = stan::math::sum(stan::math::elt_multiply(fac, G));
      stan::math::grad(obj.vi_);
      for (int c = 0; c < n; ++c)
        for (int r = c; r < n; ++r)
          check(adj(r, c), av.adj()(r, c), "chol n=36 inf seed adj", true);
    }
  }
  for (int n : {1, 2, 3, 4, 7, 11, 16, 17, 31, 32, 33, 35, 36, 40, 64})
    for (int misalign : {0, 1})
      if (!unblocked_only || n <= 35) chol_in_place(n, misalign);
  chol_warmed_arena(unblocked_only);
  for (int n : {0, 1, 2, 5, 10, 20})
    for (bool active : {false, true})
      for (unsigned seed_val = 1; seed_val <= 4; ++seed_val)
        matrix_exp_case(n, active, seed_val, 1e-14);
  test_matrix_exp_stress();
  test_matrix_exp_2x2_branches();
  test_matrix_pullback_edges();
  test_inverse_family();
  test_crossprod();
  std::printf(
      "matrix_exp: max adj rel=%.3e max value rel=%.3e "
      "max kernel fd_rel=%.3e max tape fd_rel=%.3e\n",
      g_max_matrix_exp_adj_rel, g_max_matrix_exp_value_rel,
      g_max_matrix_exp_fd_rel, g_max_matrix_exp_tape_fd_rel);

  using namespace stanli;
  solve_family(true, SolveKindTag::Plain, OP_MDIVIDE_LEFT, 16);
  solve_family(false, SolveKindTag::Plain, OP_MDIVIDE_RIGHT, 16);
  solve_family(true, SolveKindTag::Spd, OP_MDIVIDE_LEFT_SPD, 16);
  solve_family(false, SolveKindTag::Spd, OP_MDIVIDE_RIGHT_SPD, 16);
  solve_family(true, SolveKindTag::TriLow, OP_MDIVIDE_LEFT_TRI_LOW, 16);
  solve_family(false, SolveKindTag::TriLow, OP_MDIVIDE_RIGHT_TRI_LOW, 16);
  // Larger orders for the SPD and lower-triangular left solves: past the
  // bounded storage, and at the sizes of the GP and state-space models.
  for (auto [kind, op] : {std::pair{SolveKindTag::Spd, OP_MDIVIDE_LEFT_SPD},
                          {SolveKindTag::TriLow, OP_MDIVIDE_LEFT_TRI_LOW}})
    for (int n : {16, 32, 64, 128})
      for (int k : {1, 4})
        for (int activity : {0, 1, 2})
          solve_case(true, kind, op, n, k, false, activity, 5, 16);
  std::printf("solve: max adj ulp=%.0f\n", g_max_solve_ulp);

  qf_family(false, OP_QUAD_FORM, 2);
  qf_family(true, OP_QUAD_FORM_SYM, 2);
  std::printf("quad_form: max adj ulp=%.0f\n", g_max_qf_ulp);
  test_quad_form_sym_vector_overflow();
  // quad_form_sym allows asymmetry up to CONSTRAINT_TOLERANCE (1e-8); verify
  // backward preserves distinct A*b and A'*b contributions in that case.
  {
    using namespace stanli;
    const Kernel& kern = *find_kernel(OP_QUAD_FORM_SYM);
    double a[4] = {1.0, 0.0, 5e-9, 1.0};  // col-major [[1, 5e-9], [0, 1]]
    double b[2] = {1.0, 0.0};
    double out[1] = {0.0};
    double b_adj[2] = {0.0, 0.0};
    int dims[] = {2, 1};
    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.idata = dims;
    ctx.n_idata = 2;
    ctx.variant = 3u;  // active vector
    ctx.in[0] = {a, 4};
    ctx.in[1] = {b, 2};
    ctx.in_adj[0] = {nullptr, 4};
    ctx.in_adj[1] = {b_adj, 2};
    ctx.out = {out, 1};
    ctx.out_adj = 1.0;
    kern.forward(ctx);
    kern.backward(ctx);
    check(b_adj[0], 2.0, "quad_form_sym near-sym dB[0]", true);
    check(b_adj[1], 5e-9, "quad_form_sym near-sym dB[1]", true);
  }
  // Matrix quad_form forward must associate as (B' * A) * B so B' * (A * B)
  // does not overflow when A * B overflows but B' * A stays unit-scale.
  {
    using namespace stanli;
    const Kernel& kern = *find_kernel(OP_QUAD_FORM);
    double a[4] = {0.0, 1e308, 1e-308,
                   0.0};  // col-major [[0, 1e-308], [1e308, 0]]
    double b[2] = {1e308, 1e-308};
    double out[1] = {0.0};
    int dims[] = {2, 1};
    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.idata = dims;
    ctx.n_idata = 2;
    ctx.variant = 0u;  // matrix B (2 x 1)
    ctx.in[0] = {a, 4};
    ctx.in[1] = {b, 2};
    ctx.out = {out, 1};
    kern.forward(ctx);
    const double want = stan::math::quad_form(
        Eigen::Map<const Mat>(a, 2, 2), Eigen::Map<const Mat>(b, 2, 1))(0, 0);
    expect_true("quad_form matrix (B'*A)*B finite", std::isfinite(out[0]));
    check(out[0], want, "quad_form matrix (B'*A)*B association", true);
  }

  // Vectorized ARD GP pullback parity across all 4 families, shapes, jitter,
  // duplicate points, and non-finite adjoint fallback.
  {
    using namespace stanli;
    const Kernel& gp_k = *find_kernel(OP_GP_COV);
    std::mt19937_64 rng(20270101);
    std::normal_distribution<double> nd(0.0, 1.0);
    ScratchArena arena;
    EvalState es;
    es.work = &arena;
    for (GpCov fam : {kGpExpQuad, kGpExponential, kGpMatern32, kGpMatern52}) {
      for (int d : {1, 4, 8}) {
        for (int n : {1, 2, 16, 40}) {
          for (bool has_jitter : {false, true}) {
            std::vector<double> x((size_t)(n * d));
            for (double& v : x) v = nd(rng);
            if (n >= 4) {
              // Force an exact zero-distance off-diagonal pair.
              for (int k = 0; k < d; ++k) x[(size_t)(2 * d + k)] = x[(size_t)k];
            }
            const double sigma = 1.3;
            const double jitter = 0.05;
            std::vector<double> rho((size_t)d);
            for (int k = 0; k < d; ++k) rho[(size_t)k] = 0.6 + 0.25 * k;
            std::vector<double> out((size_t)(n * n)), seed((size_t)(n * n));
            for (double& v : seed) v = nd(rng);
            double sigma_adj = 0.0, jitter_adj = 0.0;
            std::vector<double> rho_adj((size_t)d, 0.0);
            int dims[] = {n, d};
            KernelCtx ctx;
            ctx.n_in = has_jitter ? 4 : 3;
            ctx.idata = dims;
            ctx.n_idata = 2;
            ctx.variant = GpCovMode{fam, true, false}.byte();
            ctx.eval_state = &es;
            ctx.in[0] = {x.data(), n * d};
            ctx.in[1] = {const_cast<double*>(&sigma), 1};
            ctx.in[2] = {rho.data(), d};
            ctx.in_adj[0] = {nullptr, n * d};
            ctx.in_adj[1] = {&sigma_adj, 1};
            ctx.in_adj[2] = {rho_adj.data(), d};
            if (has_jitter) {
              ctx.in[3] = {const_cast<double*>(&jitter), 1};
              ctx.in_adj[3] = {&jitter_adj, 1};
            }
            ctx.out = {out.data(), n * n};
            ctx.out_adj_vec = {seed.data(), n * n};
            gp_k.forward(ctx);
            gp_k.backward(ctx);

            stan::math::nested_rev_autodiff scope;
            std::vector<Eigen::VectorXd> xv((size_t)n);
            for (int i = 0; i < n; ++i) {
              xv[(size_t)i].resize(d);
              for (int k = 0; k < d; ++k)
                xv[(size_t)i][k] = x[(size_t)(i * d + k)];
            }
            Var sv = sigma, jv = jitter;
            std::vector<Var> rv((size_t)d);
            for (int k = 0; k < d; ++k) rv[(size_t)k] = rho[(size_t)k];
            Eigen::Matrix<Var, -1, -1> K;
            if (fam == kGpExpQuad)
              K = stan::math::gp_exp_quad_cov(xv, sv, rv);
            else if (fam == kGpExponential)
              K = stan::math::gp_exponential_cov(xv, sv, rv);
            else if (fam == kGpMatern32)
              K = stan::math::gp_matern32_cov(xv, sv, rv);
            else
              K = stan::math::gp_matern52_cov(xv, sv, rv);
            if (has_jitter)
              for (int i = 0; i < n; ++i) K(i, i) += jv;
            Var obj = stan::math::sum(stan::math::elt_multiply(
                K, Eigen::Map<Mat>(seed.data(), n, n)));
            stan::math::grad(obj.vi_);
            check(sigma_adj, sv.adj(), "ard gp sigma adj");
            for (int k = 0; k < d; ++k)
              check(rho_adj[(size_t)k], rv[(size_t)k].adj(), "ard gp rho adj");
            if (has_jitter) check(jitter_adj, jv.adj(), "ard gp jitter adj");
          }
        }
      }
    }
    // ARD sigma underflow (off-diagonal K underflows to 0 while sigma*d/dsigma
    // is representable) and sigma-only Matern-3/2 non-finite scaled locations
    // must fall back to replay rather than returning 0 or 2.
    {
      const Kernel& gp_k = *find_kernel(OP_GP_COV);
      // Case A: exp_quad N=2, D=1, sigma=1e-150, rho=[1],
      // x=[0, sqrt(200*log(10))], adj=1e250 => sigma_adj = 2.0.
      {
        const double sigma = 1e-150, rho = 1.0;
        const double x[2] = {0.0, std::sqrt(200.0 * std::log(10.0))};
        double out[4] = {};
        double adj[4] = {0.0, 1e250, 0.0, 0.0};
        double sadj = 0.0;
        int dims[2] = {2, 1};
        KernelCtx ctx;
        ctx.n_in = 3;
        ctx.idata = dims;
        ctx.n_idata = 2;
        ctx.eval_state = &es;
        ctx.variant = GpCovMode{kGpExpQuad, true}.byte();
        ctx.in[0] = {const_cast<double*>(x), 2};
        ctx.in[1] = {const_cast<double*>(&sigma), 1};
        ctx.in[2] = {const_cast<double*>(&rho), 1};
        ctx.out = {out, 4};
        ctx.out_adj_vec = {adj, 4};
        ctx.in_adj[1] = {&sadj, 1};
        gp_k.forward(ctx);
        gp_k.backward(ctx);
        expect_true("ard exp_quad sigma underflow fallback == 2.0",
                    std::fabs(sadj - 2.0) < 1e-12);
      }
      // Case A2: product w = k_ij * adj_sym underflows to 0 while k_ij is
      // normal (sigma=1e-150, rho=[1], x=[0,0], adj=1e-100 => 2e-250).
      {
        const double sigma = 1e-150, rho = 1.0;
        const double x[2] = {0.0, 0.0};
        double out[4] = {};
        double adj[4] = {0.0, 1e-100, 0.0, 0.0};
        double sadj = 0.0;
        int dims[2] = {2, 1};
        KernelCtx ctx;
        ctx.n_in = 3;
        ctx.idata = dims;
        ctx.n_idata = 2;
        ctx.eval_state = &es;
        ctx.variant = GpCovMode{kGpExpQuad, true}.byte();
        ctx.in[0] = {const_cast<double*>(x), 2};
        ctx.in[1] = {const_cast<double*>(&sigma), 1};
        ctx.in[2] = {const_cast<double*>(&rho), 1};
        ctx.out = {out, 4};
        ctx.out_adj_vec = {adj, 4};
        ctx.in_adj[1] = {&sadj, 1};
        gp_k.forward(ctx);
        gp_k.backward(ctx);
        expect_true("ard exp_quad product-w underflow fallback == 2e-250",
                    std::fabs(sadj - 2e-250) <= 1e-262);
      }
      // Case B: sigma-only matern32 with non-finite scaled location must
      // match replay (NaN), not analytic 2.
      for (const double xv : {std::numeric_limits<double>::infinity(), 1e308}) {
        const double sigma = 1.0, rho = 0.1;
        const double x[1] = {xv};
        double out[1] = {};
        double adj[1] = {1.0};
        double sadj = 0.0;
        int dims[2] = {1, 1};
        KernelCtx ctx;
        ctx.n_in = 3;
        ctx.idata = dims;
        ctx.n_idata = 2;
        ctx.eval_state = &es;
        ctx.variant = GpCovMode{kGpMatern32, true}.byte();
        ctx.in[0] = {const_cast<double*>(x), 1};
        ctx.in[1] = {const_cast<double*>(&sigma), 1};
        ctx.in[2] = {const_cast<double*>(&rho), 1};
        ctx.out = {out, 1};
        ctx.out_adj_vec = {adj, 1};
        ctx.in_adj[1] = {&sadj, 1};
        gp_k.forward(ctx);
        gp_k.backward(ctx);
        expect_true("ard matern32 sigma-only non-finite scaled x gives NaN",
                    std::isnan(sadj));
      }
    }
    // 20-state birth-death CTMC at dt=16 (||dt*Q||_1 ~ 304) stays accurate
    // against matrix_exp(dt * Q) * p0.
    {
      const int n = 20;
      const double dt = 16.0;
      const double lam = 1.6, mu_d = 0.25, sat = 0.08;
      Mat Q = Mat::Zero(n, n);
      for (int i = 0; i < n; ++i) {
        if (i + 1 < n) {
          const double b = lam / (1.0 + sat * i);
          Q(i + 1, i) = b;
          Q(i, i) -= b;
        }
        if (i > 0) {
          const double d = mu_d * i;
          Q(i - 1, i) = d;
          Q(i, i) -= d;
        }
      }
      Mat p0 = Mat::Zero(n, 1);
      p0(0, 0) = 1.0;
      std::vector<double> out((size_t)n);
      int dims[] = {n, n, n, 1};
      KernelShape kshape;
      kshape.n_in = 3;
      kshape.in_len[0] = 1;
      kshape.in_len[1] = n * n;
      kshape.in_len[2] = n;
      kshape.out_len = n;
      kshape.idata = dims;
      kshape.n_idata = 4;
      const Kernel& sexpm_k = *find_kernel(OP_SCALE_MATRIX_EXP_MULTIPLY);
      std::vector<double> sc((size_t)sexpm_k.scratch_size(kshape));
      KernelCtx ctx;
      ctx.n_in = 3;
      ctx.idata = dims;
      ctx.n_idata = 4;
      ctx.eval_state = &es;
      ctx.scratch = sc.data();
      ctx.in[0] = {const_cast<double*>(&dt), 1};
      ctx.in[1] = {Q.data(), n * n};
      ctx.in[2] = {p0.data(), n};
      ctx.out = {out.data(), n};
      sexpm_k.forward(ctx);
      const Mat ref = stan::math::matrix_exp(dt * Q) * p0;
      for (int i = 0; i < n; ++i)
        check(out[(size_t)i], ref(i, 0), "ctmc dt=16 vs matrix_exp");
    }
  }

  test_add_diag_scalar_reverse_order();
  test_mult_lower_tri_self_transpose_pullback();
  test_library_pullbacks();
  test_chol2inv_scales();
  test_gemm_tri_variants_and_nonfinite();
  test_midsize_linalg_parity();
  test_eigen_dgemm_into();
  test_matrix_exp_3x3_block_and_getrs();

  // Wave 4A-5 edge cases:
  // 1. scale_matrix_exp_multiply across dims 31/32/33/63/64/65, t=0, negative
  //    t, and multiple RHS columns (forward + pullback).
  {
    using namespace stanli;
    const Kernel& sexpm_k = *find_kernel(OP_SCALE_MATRIX_EXP_MULTIPLY);
    ScratchArena arena;
    EvalState es;
    es.work = &arena;
    for (int n : {31, 32, 33, 63, 64, 65}) {
      for (double t_val : {0.0, -0.7, 0.45}) {
        const int cols = (n == 32 || n == 64) ? 3 : 2;
        Mat A = Mat::Zero(n, n);
        for (int i = 0; i < n; ++i) {
          A(i, i) = -0.15 - 0.003 * i;
          if (i + 1 < n) A(i + 1, i) = 0.08 * std::sin(0.3 * (i + 1));
          if (i > 0) A(i - 1, i) = 0.06 * std::cos(0.4 * i);
        }
        Mat B(n, cols), Y_adj(n, cols);
        for (int c = 0; c < cols; ++c)
          for (int i = 0; i < n; ++i) {
            B(i, c) = std::sin(0.23 * (i + 1) + 0.7 * c);
            Y_adj(i, c) = std::cos(0.19 * (i + 2) - 0.5 * c);
          }
        Mat out = Mat::Zero(n, cols);
        double t_adj = 0.0;
        Mat A_adj = Mat::Zero(n, n), B_adj = Mat::Zero(n, cols);
        int dims[] = {n, n, n, cols};
        KernelShape sh{};
        sh.n_in = 3;
        sh.in_len[0] = 1;
        sh.in_len[1] = n * n;
        sh.in_len[2] = n * cols;
        sh.out_len = n * cols;
        sh.idata = dims;
        sh.n_idata = 4;
        const int64_t sc_len = sexpm_k.scratch_size(sh);
        expect_true("sexpm scratch cutoff at n=64",
                    (n <= 64) ? (sc_len == 1 + n * n) : (sc_len == 0));
        std::vector<double> sc(
            static_cast<size_t>(std::max<int64_t>(1, sc_len)), 0.0);
        KernelCtx ctx{};
        ctx.n_in = 3;
        ctx.idata = dims;
        ctx.n_idata = 4;
        ctx.eval_state = &es;
        ctx.scratch = sc_len > 0 ? sc.data() : nullptr;
        ctx.in[0] = {&t_val, 1};
        ctx.in[1] = {A.data(), n * n};
        ctx.in[2] = {B.data(), n * cols};
        ctx.in_adj[0] = {&t_adj, 1};
        ctx.in_adj[1] = {A_adj.data(), n * n};
        ctx.in_adj[2] = {B_adj.data(), n * cols};
        ctx.out = {out.data(), n * cols};
        ctx.out_adj_vec = {Y_adj.data(), n * cols};
        sexpm_k.forward(ctx);
        sexpm_k.backward(ctx);

        const Mat E_ref = stan::math::matrix_exp(t_val * A);
        const Mat Y_ref = E_ref * B;
        const Mat B_adj_ref = E_ref.transpose() * Y_adj;
        const double y_scale = 1.0 + Y_ref.cwiseAbs().maxCoeff();
        expect_true("sexpm boundary fwd n=" + std::to_string(n) +
                        " t=" + std::to_string(t_val),
                    (out - Y_ref).cwiseAbs().maxCoeff() <= 1e-11 * y_scale);
        const double b_scale = 1.0 + B_adj_ref.cwiseAbs().maxCoeff();
        expect_true(
            "sexpm boundary B_adj n=" + std::to_string(n) +
                " t=" + std::to_string(t_val),
            (B_adj - B_adj_ref).cwiseAbs().maxCoeff() <= 1e-11 * b_scale);
        // Central FD check on t_adj and spot-check on A_adj (including t=0!).
        const double h = 1e-6;
        const double fd_t = ((stan::math::matrix_exp((t_val + h) * A) * B -
                              stan::math::matrix_exp((t_val - h) * A) * B)
                                 .cwiseProduct(Y_adj)
                                 .sum()) /
                            (2.0 * h);
        expect_true("sexpm boundary t_adj n=" + std::to_string(n) +
                        " t=" + std::to_string(t_val),
                    std::fabs(t_adj - fd_t) <= 1e-6 * (1.0 + std::fabs(fd_t)));
        Mat Ap = A, Am = A;
        Ap(0, 0) += h;
        Am(0, 0) -= h;
        const double fd_a00 = ((stan::math::matrix_exp(t_val * Ap) * B -
                                stan::math::matrix_exp(t_val * Am) * B)
                                   .cwiseProduct(Y_adj)
                                   .sum()) /
                              (2.0 * h);
        expect_true("sexpm boundary A_adj(0,0) n=" + std::to_string(n) +
                        " t=" + std::to_string(t_val),
                    std::fabs(A_adj(0, 0) - fd_a00) <=
                        1e-6 * (1.0 + std::fabs(fd_a00)));
        if (t_val == 0.0) {
          expect_true("sexpm t=0 gives zero A_adj",
                      A_adj.cwiseAbs().maxCoeff() == 0.0);
        }
      }
    }
  }

  // 2. log_det_spd: valid -> non-SPD (throws) -> valid reuse on the SAME
  //    scratch buffer, plus zero output adjoint leaves input adjoint untouched.
  {
    using namespace stanli;
    const Kernel* kspd = find_kernel(OP_LOG_DETERMINANT_SPD);
    expect_true("log_det_spd recovery kernel present", kspd != nullptr);
    if (kspd) {
      const int n = 4;
      const int id = n;
      KernelShape sh{};
      sh.n_in = 1;
      sh.in_len[0] = n * n;
      sh.out_len = 1;
      sh.idata = &id;
      sh.n_idata = 1;
      std::vector<double> scratch(static_cast<size_t>(kspd->scratch_size(sh)),
                                  0.0);
      Mat spd1 = Mat::Identity(n, n) * 3.0;
      spd1(0, 1) = spd1(1, 0) = 0.5;
      Mat non_spd = Mat::Identity(n, n);
      non_spd(2, 2) = -2.0;  // indefinite
      Mat spd2 = Mat::Identity(n, n) * 5.0;
      spd2(1, 2) = spd2(2, 1) = -0.7;

      double out_v = 0.0;
      Mat adj = Mat::Zero(n, n);
      KernelCtx ctx{};
      ctx.n_in = 1;
      ctx.idata = &id;
      ctx.n_idata = 1;
      ctx.out = {&out_v, 1};
      ctx.scratch = scratch.data();
      ctx.in_adj[0] = {adj.data(), n * n};

      // Step 1: valid forward + zero-adjoint backward leaves adj unchanged.
      ctx.in[0] = {spd1.data(), n * n};
      kspd->forward(ctx);
      adj.setConstant(0.375);
      ctx.out_adj = 0.0;
      kspd->backward(ctx);
      expect_true("log_det_spd zero out_adj leaves in_adj unchanged",
                  (adj.array() == 0.375).all());

      // Step 2: non-SPD throws domain_error.
      ctx.in[0] = {non_spd.data(), n * n};
      bool threw_non_spd = false;
      try {
        kspd->forward(ctx);
      } catch (const std::domain_error&) {
        threw_non_spd = true;
      }
      expect_true("log_det_spd rejects non-SPD matrix", threw_non_spd);

      // Step 3: valid forward + backward on same scratch matches Stan Math.
      ctx.in[0] = {spd2.data(), n * n};
      out_v = 0.0;
      adj.setZero();
      ctx.out_adj = 1.5;
      kspd->forward(ctx);
      kspd->backward(ctx);
      stan::math::nested_rev_autodiff nested;
      Eigen::Matrix<Var, -1, -1> vm = spd2;
      Var ref = 1.5 * stan::math::log_determinant_spd(vm);
      ref.grad();
      expect_true("log_det_spd post-throw reuse value",
                  std::fabs(out_v - ref.val() / 1.5) <= 1e-12);
      double max_d = 0.0;
      for (int j = 0; j < n * n; ++j)
        max_d = std::max(max_d, std::fabs(adj.data()[j] - vm.data()[j].adj()));
      expect_true("log_det_spd post-throw reuse grad", max_d <= 1e-11);
    }
  }

  return finish("test_native_matrix_pullbacks");
}
