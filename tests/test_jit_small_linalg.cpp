// Unit tests for stanli::jit_small_linalg: register-resident (n=1..4) and
// stack-scratch (n=5..16) veclift-JIT small-matrix kernels.
#include <stanli/jit_small_linalg.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/QR>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                        \
      std::fprintf(stderr, "\n");                               \
      ++g_failures;                                             \
    }                                                           \
  } while (0)

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
namespace sl = stanli::jit_small_linalg;

MatD rand_mat(std::mt19937_64& rng, int64_t r, int64_t c, double lo = -1.5,
              double hi = 1.5) {
  std::uniform_real_distribution<double> dist(lo, hi);
  MatD m(r, c);
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i) m(i, j) = dist(rng);
  return m;
}

MatD rand_spd(std::mt19937_64& rng, int64_t n) {
  MatD a = rand_mat(rng, n, n);
  MatD s = a * a.transpose() + MatD::Identity(n, n) * (0.5 + 0.1 * n);
  return 0.5 * (s + s.transpose());
}

MatD rand_well_cond(std::mt19937_64& rng, int64_t n) {
  MatD a = rand_mat(rng, n, n);
  a += MatD::Identity(n, n) * (1.5 + 0.1 * n);
  return a;
}

double max_rel_err(const MatD& got, const MatD& ref) {
  double max_diff = 0.0;
  double max_ref = 1.0;
  for (int64_t j = 0; j < ref.cols(); ++j) {
    for (int64_t i = 0; i < ref.rows(); ++i) {
      const double g = got(i, j);
      const double r = ref(i, j);
      if (!std::isfinite(g) || !std::isfinite(r))
        return std::numeric_limits<double>::infinity();
      const double d = std::abs(g - r);
      if (!(d <= max_diff)) max_diff = d;
      if (std::abs(r) > max_ref) max_ref = std::abs(r);
    }
  }
  return max_diff / max_ref;
}

void test_info() {
  const auto info = sl::info();
  std::printf(
      "jit_small_linalg: target=%s lanes=%d fma=%d kernels=%d max_spills=%d "
      "bytes=%zu\n",
      info.target_name, info.lanes, info.has_fma ? 1 : 0, info.num_kernels,
      info.max_spills, info.total_code_bytes);
  CHECK(info.available, "jit_small_linalg must be available");
  CHECK(info.num_kernels > 0, "must install kernels");
}

void test_potrf_and_chol_bwd(std::mt19937_64& rng) {
  for (int64_t n = 1; n <= sl::kMaxDim; ++n) {
    const MatD a = rand_spd(rng, n);
    MatD l = MatD::Constant(n, n, -123.0);
    const int rc = sl::potrf_lower(n, a.data(), n, l.data(), n);
    CHECK(rc == 0, "potrf_lower failed for n=%lld rc=%d",
          static_cast<long long>(n), rc);
    const Eigen::LLT<MatD> ref(a);
    CHECK(ref.info() == Eigen::Success, "ref LLT failed");
    const MatD l_ref = ref.matrixL();
    const double err = max_rel_err(l, l_ref);
    CHECK(err < 1e-12, "potrf_lower n=%lld err=%.3e", static_cast<long long>(n),
          err);
    // In-place test.
    MatD a_ip = a;
    CHECK(sl::potrf_lower(n, a_ip.data(), n, a_ip.data(), n) == 0,
          "potrf_lower in-place failed n=%lld", static_cast<long long>(n));
    CHECK(max_rel_err(a_ip, l_ref) < 1e-12, "potrf_lower in-place err n=%lld",
          static_cast<long long>(n));
    // Strided test (for all n).
    const int64_t lda = n + 3, ldl = n + 2;
    MatD a_pad = MatD::Zero(lda, n);
    a_pad.topLeftCorner(n, n) = a;
    MatD l_pad = MatD::Constant(ldl, n, -777.0);
    CHECK(sl::potrf_lower(n, a_pad.data(), lda, l_pad.data(), ldl) == 0,
          "potrf_lower strided failed n=%lld", static_cast<long long>(n));
    CHECK(max_rel_err(l_pad.topLeftCorner(n, n), l_ref) < 1e-12,
          "potrf_lower strided err n=%lld", static_cast<long long>(n));

    // Cholesky backward parity vs Stan Math's unblocked_cholesky_lambda.
    const MatD out_adj = rand_mat(rng, n, n);
    MatD in_adj = rand_mat(rng, n, n);
    MatD in_adj_ref = in_adj;
    CHECK(sl::chol_bwd(n, l_ref.data(), n, out_adj.data(), n, in_adj.data(),
                       n) == 0,
          "chol_bwd failed n=%lld", static_cast<long long>(n));
    // Reference unblocked reverse pass (column-major L, row-major adjL).
    std::vector<double> adjL(static_cast<size_t>(n * n), 0.0);
    MatD adjA = MatD::Zero(n, n);
    for (int64_t i = 0; i < n; ++i)
      for (int64_t j = 0; j <= i; ++j)
        adjL[static_cast<size_t>(i * n + j)] = out_adj(i, j);
    for (int64_t i = n - 1; i >= 0; --i) {
      for (int64_t j = i; j >= 0; --j) {
        double a_ij;
        if (i == j) {
          a_ij = 0.5 * adjL[static_cast<size_t>(i * n + j)] / l_ref(i, j);
        } else {
          a_ij = adjL[static_cast<size_t>(i * n + j)] / l_ref(j, j);
          adjL[static_cast<size_t>(j * n + j)] -=
              adjL[static_cast<size_t>(i * n + j)] * l_ref(i, j) / l_ref(j, j);
        }
        adjA(i, j) = a_ij;
        for (int64_t q = j - 1; q >= 0; --q) {
          adjL[static_cast<size_t>(i * n + q)] -= a_ij * l_ref(j, q);
          adjL[static_cast<size_t>(j * n + q)] -= a_ij * l_ref(i, q);
        }
      }
    }
    in_adj_ref += adjA;
    CHECK(max_rel_err(in_adj, in_adj_ref) < 1e-12, "chol_bwd err n=%lld",
          static_cast<long long>(n));
  }
}

void test_potrf_errors() {
  // Non-symmetric -> return 1
  {
    MatD a(2, 2);
    a << 2.0, 0.5, 0.0, 2.0;
    MatD l(2, 2);
    CHECK(sl::potrf_lower(2, a.data(), 2, l.data(), 2) == 1,
          "non-symmetric 2x2 must return 1");
  }
  // Slightly asymmetric within 1e-8 -> accepted
  {
    MatD a(2, 2);
    a << 2.0, 0.5 + 1e-9, 0.5, 2.0;
    MatD l(2, 2);
    CHECK(sl::potrf_lower(2, a.data(), 2, l.data(), 2) == 0,
          "within 1e-8 tol 2x2 must succeed");
  }
  // Non-PD (negative pivot) -> return 1
  {
    MatD a(2, 2);
    a << 1.0, 2.0, 2.0, 1.0;
    MatD l(2, 2);
    CHECK(sl::potrf_lower(2, a.data(), 2, l.data(), 2) == 1,
          "non-PD 2x2 must return 1");
  }
  // Singular PSD -> return 1
  {
    MatD a(3, 3);
    a << 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0;
    MatD l(3, 3);
    CHECK(sl::potrf_lower(3, a.data(), 3, l.data(), 3) == 1,
          "singular PSD 3x3 must return 1");
  }
  // NaN / Inf -> return 1
  {
    MatD a = MatD::Identity(4, 4);
    a(2, 2) = std::numeric_limits<double>::quiet_NaN();
    MatD l(4, 4);
    CHECK(sl::potrf_lower(4, a.data(), 4, l.data(), 4) == 1,
          "NaN diag must return 1");
    a(2, 2) = std::numeric_limits<double>::infinity();
    CHECK(sl::potrf_lower(4, a.data(), 4, l.data(), 4) == 1,
          "Inf diag must return 1");
    MatD a6 = MatD::Identity(6, 6);
    a6(1, 4) = 1.0;
    MatD l6(6, 6);
    CHECK(sl::potrf_lower(6, a6.data(), 6, l6.data(), 6) == 1,
          "non-sym 6x6 must return 1");
  }
  // Out-of-range -> return -1
  {
    double d = 1.0;
    CHECK(sl::potrf_lower(0, &d, 1, &d, 1) == -1, "n=0 must return -1");
    CHECK(sl::potrf_lower(sl::kMaxDim + 1, &d, sl::kMaxDim + 1, &d,
                          sl::kMaxDim + 1) == -1,
          "n=kMaxDim+1 must return -1");
  }
  // Custom symmetry tolerance (respects STAN_MATH_CONSTRAINT_TOLERANCE).
  {
    for (int64_t n : {int64_t{2}, int64_t{5}}) {
      MatD a = MatD::Identity(n, n) * 2.0;
      a(0, 1) = 0.5 + 1e-9;
      a(1, 0) = 0.5;
      MatD l = MatD::Zero(n, n);
      MatD bl = MatD::Ones(n, 1);
      MatD br = MatD::Ones(1, n);
      MatD xl = MatD::Zero(n, 1);
      MatD xr = MatD::Zero(1, n);
      CHECK(sl::potrf_lower(n, a.data(), n, l.data(), n, 1e-8) == 0,
            "1e-9 asym accepted at sym_tol=1e-8 n=%lld",
            static_cast<long long>(n));
      CHECK(sl::potrf_lower(n, a.data(), n, l.data(), n, 1e-10) == 1,
            "1e-9 asym rejected at sym_tol=1e-10 n=%lld",
            static_cast<long long>(n));
      CHECK(sl::spd_solve_left_fwd(n, 1, a.data(), n, bl.data(), n, xl.data(),
                                   n, 1e-10) == 1,
            "spd_left 1e-9 asym rejected at sym_tol=1e-10 n=%lld",
            static_cast<long long>(n));
      CHECK(sl::spd_solve_right_fwd(n, 1, a.data(), n, br.data(), 1, xr.data(),
                                    1, 1e-10) == 1,
            "spd_right 1e-9 asym rejected at sym_tol=1e-10 n=%lld",
            static_cast<long long>(n));
    }
  }
  // Diagonal cancellation ratio guard: large off-diagonal entries relative to
  // residual pivot (small n=3 and general n=5).
  {
    const double u = 100000000.1;
    const double v = 1.1;
    const double diag = 10000000020000002.0;
    for (int64_t n : {int64_t{3}, int64_t{5}}) {
      MatD a = MatD::Identity(n, n);
      a(0, 2) = u;
      a(2, 0) = u;
      a(1, 2) = v;
      a(2, 1) = v;
      a(2, 2) = diag;
      MatD l = MatD::Zero(n, n);
      CHECK(sl::potrf_lower(n, a.data(), n, l.data(), n) == 1,
            "cancellation potrf must fall back n=%lld",
            static_cast<long long>(n));
      MatD b = MatD::Zero(n, 1);
      b(2, 0) = 1.0;
      MatD x = MatD::Zero(n, 1);
      CHECK(sl::spd_solve_left_fwd(n, 1, a.data(), n, b.data(), n, x.data(),
                                   n) == 1,
            "cancellation spd_left_fwd must fall back n=%lld",
            static_cast<long long>(n));
      MatD br = b.transpose();
      MatD xr = MatD::Zero(1, n);
      CHECK(sl::spd_solve_right_fwd(n, 1, a.data(), n, br.data(), 1, xr.data(),
                                    1) == 1,
            "cancellation spd_right_fwd must fall back n=%lld",
            static_cast<long long>(n));
    }
  }
  // Severe cancellation with unit-order diagonals in Cholesky and SPD solves
  // (forward and backward, small n=3 and general n=5).
  {
    for (int64_t n : {int64_t{3}, int64_t{5}}) {
      MatD a = MatD::Identity(n, n);
      a(0, 2) = 0.6;
      a(2, 0) = 0.6;
      a(1, 2) = 0.8;
      a(2, 1) = 0.8;
      a(2, 2) = 1.000000000001;
      MatD l = MatD::Zero(n, n);
      CHECK(sl::potrf_lower(n, a.data(), n, l.data(), n) == 1,
            "unit-diag cancellation potrf must fall back n=%lld",
            static_cast<long long>(n));
      MatD b = MatD::Zero(n, 1);
      b(2, 0) = 1.0;
      MatD x = MatD::Zero(n, 1);
      MatD g = b;
      MatD ab = MatD::Zero(n, 1);
      CHECK(sl::spd_solve_left_fwd(n, 1, a.data(), n, b.data(), n, x.data(),
                                   n) == 1,
            "unit-diag cancellation spd_left_fwd must fall back n=%lld",
            static_cast<long long>(n));
      CHECK(sl::spd_solve_left_bwd(n, 1, a.data(), n, x.data(), n, g.data(), n,
                                   false, true, nullptr, n, ab.data(), n) == 1,
            "unit-diag cancellation spd_left_bwd must fall back n=%lld",
            static_cast<long long>(n));
      MatD br = b.transpose();
      MatD xr = MatD::Zero(1, n);
      MatD gr = br;
      MatD abr = MatD::Zero(1, n);
      CHECK(sl::spd_solve_right_fwd(n, 1, a.data(), n, br.data(), 1, xr.data(),
                                    1) == 1,
            "unit-diag cancellation spd_right_fwd must fall back n=%lld",
            static_cast<long long>(n));
      CHECK(
          sl::spd_solve_right_bwd(n, 1, a.data(), n, xr.data(), 1, gr.data(), 1,
                                  false, true, nullptr, n, abr.data(), 1) == 1,
          "unit-diag cancellation spd_right_bwd must fall back n=%lld",
          static_cast<long long>(n));
    }
  }
  // Empty SPD solves (k <= 0) must return -1 without touching x.
  {
    for (int64_t n : {int64_t{3}, int64_t{6}}) {
      MatD a = MatD::Identity(n, n);
      MatD b = MatD::Ones(n, 1);
      CHECK(sl::spd_solve_left_fwd(n, 0, a.data(), n, b.data(), n, nullptr,
                                   n) == -1,
            "spd_left_fwd k=0 must return -1 n=%lld",
            static_cast<long long>(n));
      CHECK(sl::spd_solve_right_fwd(n, 0, a.data(), n, b.data(), 1, nullptr,
                                    1) == -1,
            "spd_right_fwd k=0 must return -1 n=%lld",
            static_cast<long long>(n));
      CHECK(sl::spd_solve_left_fwd(n, -1, a.data(), n, b.data(), n, nullptr,
                                   n) == -1,
            "spd_left_fwd k=-1 must return -1 n=%lld",
            static_cast<long long>(n));
      CHECK(sl::spd_solve_right_fwd(n, -1, a.data(), n, b.data(), 1, nullptr,
                                    1) == -1,
            "spd_right_fwd k=-1 must return -1 n=%lld",
            static_cast<long long>(n));
      MatD sentinel = MatD::Constant(n, n, -42.0);
      CHECK(sl::spd_solve_left_fwd(n, 0, a.data(), n, b.data(), n,
                                   sentinel.data(), n) == -1,
            "spd_left_fwd k=0 non-null x must return -1");
      CHECK(sentinel(0, 0) == -42.0, "spd_left_fwd k=0 must not write to x");
    }
  }
}

void test_spd_solves(std::mt19937_64& rng) {
  const int64_t ks[] = {1, 2, 3, 4, 5, 7, 12, 20};
  for (int64_t n = 1; n <= sl::kMaxDim; ++n) {
    const MatD a = rand_spd(rng, n);
    const Eigen::LLT<MatD> llt(a);
    for (int64_t k : ks) {
      // Left forward & backward
      const MatD bl = rand_mat(rng, n, k);
      MatD xl = MatD::Zero(n, k);
      const MatD xl_ref = llt.solve(bl);
      CHECK(sl::spd_solve_left_fwd(n, k, a.data(), n, bl.data(), n, xl.data(),
                                   n) == 0,
            "spd_left_fwd failed n=%lld k=%lld", static_cast<long long>(n),
            static_cast<long long>(k));
      CHECK(max_rel_err(xl, xl_ref) < 1e-11,
            "spd_left_fwd err=%.3e n=%lld k=%lld", max_rel_err(xl, xl_ref),
            static_cast<long long>(n), static_cast<long long>(k));

      // In-place left
      MatD xl_ip = bl;
      CHECK(sl::spd_solve_left_fwd(n, k, a.data(), n, xl_ip.data(), n,
                                   xl_ip.data(), n) == 0,
            "spd_left_fwd in-place failed n=%lld k=%lld",
            static_cast<long long>(n), static_cast<long long>(k));
      CHECK(max_rel_err(xl_ip, xl_ref) < 1e-11, "spd_left_fwd in-place err");

      // Right forward & backward
      const MatD br = rand_mat(rng, k, n);
      MatD xr = MatD::Zero(k, n);
      const MatD xr_ref = llt.solve(br.transpose()).transpose();
      CHECK(sl::spd_solve_right_fwd(n, k, a.data(), n, br.data(), k, xr.data(),
                                    k) == 0,
            "spd_right_fwd failed n=%lld k=%lld", static_cast<long long>(n),
            static_cast<long long>(k));
      CHECK(max_rel_err(xr, xr_ref) < 1e-11,
            "spd_right_fwd err=%.3e n=%lld k=%lld", max_rel_err(xr, xr_ref),
            static_cast<long long>(n), static_cast<long long>(k));

      // Test all 3 non-trivial activity combinations for backward.
      const MatD gl = rand_mat(rng, n, k);
      const MatD gr = rand_mat(rng, k, n);
      const MatD yl_ref = llt.solve(gl);
      const MatD aa_l_ref = -(yl_ref * xl_ref.transpose());
      const MatD yr_ref = llt.solve(gr.transpose()).transpose();
      const MatD aa_r_ref = -(yr_ref.transpose() * xr_ref);
      for (int flags = 1; flags <= 3; ++flags) {
        const bool div = (flags & 1) != 0;
        const bool dvd = (flags & 2) != 0;
        MatD aa = rand_mat(rng, n, n);
        MatD ab = rand_mat(rng, n, k);
        MatD aa0 = aa, ab0 = ab;
        CHECK(sl::spd_solve_left_bwd(
                  n, k, a.data(), n, div ? xl_ref.data() : nullptr, n,
                  gl.data(), n, div, dvd, div ? aa.data() : nullptr, n,
                  dvd ? ab.data() : nullptr, n) == 0,
              "spd_left_bwd failed n=%lld k=%lld flags=%d",
              static_cast<long long>(n), static_cast<long long>(k), flags);
        if (div)
          CHECK(max_rel_err(aa, aa0 + aa_l_ref) < 1e-10,
                "spd_left_bwd adj_a err=%.3e n=%lld k=%lld flags=%d",
                max_rel_err(aa, aa0 + aa_l_ref), static_cast<long long>(n),
                static_cast<long long>(k), flags);
        if (dvd)
          CHECK(max_rel_err(ab, ab0 + yl_ref) < 1e-10,
                "spd_left_bwd adj_b err=%.3e n=%lld k=%lld flags=%d",
                max_rel_err(ab, ab0 + yl_ref), static_cast<long long>(n),
                static_cast<long long>(k), flags);

        MatD raa = rand_mat(rng, n, n);
        MatD rab = rand_mat(rng, k, n);
        MatD raa0 = raa, rab0 = rab;
        CHECK(sl::spd_solve_right_bwd(
                  n, k, a.data(), n, div ? xr_ref.data() : nullptr, k,
                  gr.data(), k, div, dvd, div ? raa.data() : nullptr, n,
                  dvd ? rab.data() : nullptr, k) == 0,
              "spd_right_bwd failed n=%lld k=%lld flags=%d",
              static_cast<long long>(n), static_cast<long long>(k), flags);
        if (div)
          CHECK(max_rel_err(raa, raa0 + aa_r_ref) < 1e-10,
                "spd_right_bwd adj_a err=%.3e n=%lld k=%lld flags=%d",
                max_rel_err(raa, raa0 + aa_r_ref), static_cast<long long>(n),
                static_cast<long long>(k), flags);
        if (dvd)
          CHECK(max_rel_err(rab, rab0 + yr_ref) < 1e-10,
                "spd_right_bwd adj_b err=%.3e n=%lld k=%lld flags=%d",
                max_rel_err(rab, rab0 + yr_ref), static_cast<long long>(n),
                static_cast<long long>(k), flags);
      }
    }
  }
}

void test_trsm(std::mt19937_64& rng) {
  for (int64_t n = 1; n <= sl::kMaxDim; ++n) {
    MatD a = rand_mat(rng, n, n);
    for (int64_t i = 0; i < n; ++i)
      a(i, i) = (a(i, i) >= 0.0 ? 1.0 : -1.0) * (1.0 + std::abs(a(i, i)));
    const int64_t k = (n % 5) + 1;
    for (int left = 0; left <= 1; ++left) {
      for (int lower = 0; lower <= 1; ++lower) {
        for (int trans = 0; trans <= 1; ++trans) {
          for (int unit = 0; unit <= 1; ++unit) {
            MatD b = rand_mat(rng, left ? n : k, left ? k : n);
            MatD got = b;
            const int rc = sl::trsm(left, lower, trans, unit, n, k, a.data(), n,
                                    got.data(), got.rows());
            CHECK(rc == 0, "trsm failed n=%lld", static_cast<long long>(n));
            MatD ref_a = MatD::Zero(n, n);
            if (lower)
              ref_a.triangularView<Eigen::Lower>() =
                  a.triangularView<Eigen::Lower>();
            else
              ref_a.triangularView<Eigen::Upper>() =
                  a.triangularView<Eigen::Upper>();
            if (unit) ref_a.diagonal().setOnes();
            if (trans) ref_a.transposeInPlace();
            const MatD ref =
                left ? MatD(ref_a.inverse() * b) : MatD(b * ref_a.inverse());
            const double err = max_rel_err(got, ref);
            CHECK(err < 1e-10, "trsm err=%.3e n=%lld l=%d lo=%d t=%d u=%d", err,
                  static_cast<long long>(n), left, lower, trans, unit);
          }
        }
      }
    }
    // Zero diagonal must return 1.
    MatD a_zero = a;
    a_zero(n / 2, n / 2) = 0.0;
    MatD b = rand_mat(rng, n, 1);
    CHECK(sl::trsm(true, true, false, false, n, 1, a_zero.data(), n, b.data(),
                   n) == 1,
          "trsm zero diag must return 1");
  }
}

void test_qr_and_solves(std::mt19937_64& rng) {
  // geqrf + orgqr parity across tall and square matrices
  for (int64_t n = 1; n <= sl::kMaxDim; ++n) {
    const int64_t m = n + (n % 4) * 3;
    const MatD a0 = rand_mat(rng, m, n);
    MatD a = a0;
    std::vector<double> tau(static_cast<size_t>(n));
    CHECK(sl::geqrf(m, n, a.data(), m, tau.data()) == 0,
          "geqrf failed m=%lld n=%lld", static_cast<long long>(m),
          static_cast<long long>(n));
    MatD r = a.topLeftCorner(n, n).triangularView<Eigen::Upper>();
    CHECK(sl::orgqr(m, n, a.data(), m, tau.data()) == 0,
          "orgqr failed m=%lld n=%lld", static_cast<long long>(m),
          static_cast<long long>(n));
    const double recon_err = max_rel_err(a * r, a0);
    const double orth_err =
        max_rel_err(a.transpose() * a, MatD::Identity(n, n));
    CHECK(recon_err < 1e-12, "QR recon err=%.3e m=%lld n=%lld", recon_err,
          static_cast<long long>(m), static_cast<long long>(n));
    CHECK(orth_err < 1e-12, "QR orth err=%.3e m=%lld n=%lld", orth_err,
          static_cast<long long>(m), static_cast<long long>(n));
  }

  // qr_solve_fwd & qr_solve_bwd (both saved and recomputed) for n=1..16
  const int64_t ks[] = {1, 2, 3, 5};
  for (int64_t n = 1; n <= sl::kMaxDim; ++n) {
    const MatD a = rand_well_cond(rng, n);
    const Eigen::HouseholderQR<MatD> qr_ref(a);
    for (int64_t k : ks) {
      const MatD b = rand_mat(rng, n, k);
      const MatD x_ref = qr_ref.solve(b);
      MatD x = MatD::Zero(n, k);
      std::vector<double> qr_buf(static_cast<size_t>(n * n));
      std::vector<double> tau_buf(static_cast<size_t>(n));
      CHECK(sl::qr_solve_fwd(n, k, a.data(), n, b.data(), n, x.data(), n,
                             qr_buf.data(), tau_buf.data()) == 0,
            "qr_solve_fwd failed n=%lld k=%lld", static_cast<long long>(n),
            static_cast<long long>(k));
      CHECK(max_rel_err(x, x_ref) < 1e-11,
            "qr_solve_fwd err=%.3e n=%lld k=%lld", max_rel_err(x, x_ref),
            static_cast<long long>(n), static_cast<long long>(k));

      // Verify Eigen's householderSequence can directly consume our saved
      // (qr_buf, tau_buf)!
      Eigen::Map<const MatD> qr_map(qr_buf.data(), n, n);
      Eigen::Map<const VecD> tau_map(tau_buf.data(), n);
      const MatD g = rand_mat(rng, n, k);
      const MatD y_eigen =
          Eigen::householderSequence(qr_map, tau_map) *
          MatD(qr_map.triangularView<Eigen::Upper>().transpose().solve(g));
      const MatD y_ref = a.transpose().householderQr().solve(g);
      CHECK(max_rel_err(y_eigen, y_ref) < 1e-11,
            "Eigen consume saved QR err=%.3e n=%lld k=%lld",
            max_rel_err(y_eigen, y_ref), static_cast<long long>(n),
            static_cast<long long>(k));

      const MatD aa_ref = -(y_ref * x_ref.transpose());
      for (int use_saved = 0; use_saved <= 1; ++use_saved) {
        for (int flags = 1; flags <= 3; ++flags) {
          const bool div = (flags & 1) != 0;
          const bool dvd = (flags & 2) != 0;
          MatD aa = rand_mat(rng, n, n);
          MatD ab = rand_mat(rng, n, k);
          MatD aa0 = aa, ab0 = ab;
          CHECK(sl::qr_solve_bwd(n, k, a.data(), n,
                                 div ? x_ref.data() : nullptr, n, g.data(), n,
                                 use_saved ? qr_buf.data() : nullptr,
                                 use_saved ? tau_buf.data() : nullptr, div, dvd,
                                 div ? aa.data() : nullptr, n,
                                 dvd ? ab.data() : nullptr, n) == 0,
                "qr_solve_bwd failed n=%lld k=%lld saved=%d flags=%d",
                static_cast<long long>(n), static_cast<long long>(k), use_saved,
                flags);
          if (div)
            CHECK(max_rel_err(aa, aa0 + aa_ref) < 1e-10,
                  "qr_solve_bwd adj_a err=%.3e n=%lld k=%lld saved=%d",
                  max_rel_err(aa, aa0 + aa_ref), static_cast<long long>(n),
                  static_cast<long long>(k), use_saved);
          if (dvd)
            CHECK(max_rel_err(ab, ab0 + y_ref) < 1e-10,
                  "qr_solve_bwd adj_b err=%.3e n=%lld k=%lld saved=%d",
                  max_rel_err(ab, ab0 + y_ref), static_cast<long long>(n),
                  static_cast<long long>(k), use_saved);
        }
      }
    }
  }

  // Singular / extreme-scale fallback checks.
  for (int64_t n : {int64_t{1}, int64_t{2}, int64_t{4}, int64_t{8}}) {
    MatD sing = MatD::Zero(n, n);
    MatD b = MatD::Ones(n, 1);
    MatD x(n, 1);
    CHECK(sl::qr_solve_fwd(n, 1, sing.data(), n, b.data(), n, x.data(), n) == 1,
          "singular QR must return 1 for n=%lld", static_cast<long long>(n));
    if (n >= 2) {
      MatD huge = MatD::Identity(n, n) * 1e200;
      CHECK(
          sl::qr_solve_fwd(n, 1, huge.data(), n, b.data(), n, x.data(), n) == 1,
          "extreme huge scale QR must return 1");
      MatD tiny = MatD::Identity(n, n) * 1e-200;
      CHECK(
          sl::qr_solve_fwd(n, 1, tiny.data(), n, b.data(), n, x.data(), n) == 1,
          "extreme tiny scale QR must return 1");
    }
  }
  // Identity Householder reflectors (tau == 0) with +Inf RHS must not
  // contaminate finite entries with NaN (forward and backward, saved Eigen QR).
  {
    const double inf = std::numeric_limits<double>::infinity();
    auto same_or_both_nan = [](double got, double ref) {
      return got == ref || (std::isnan(got) && std::isnan(ref));
    };
    for (int64_t n : {int64_t{2}, int64_t{4}, int64_t{6}}) {
      const MatD a = MatD::Identity(n, n);
      const Eigen::HouseholderQR<MatD> qr_ref(a);
      const MatD qr_saved = qr_ref.matrixQR();
      const VecD tau_saved = qr_ref.hCoeffs();

      // Forward: B = [Inf, 1, ..., 1] has finite entries after Inf in Q^T*B
      // where skipping tau == 0 avoids s = 0 * Inf = NaN.
      MatD b_inf = MatD::Ones(n, 1);
      b_inf(0, 0) = inf;
      MatD x = MatD::Zero(n, 1);
      const MatD x_ref = qr_ref.solve(b_inf);
      CHECK(sl::qr_solve_fwd(n, 1, a.data(), n, b_inf.data(), n, x.data(), n) ==
                0,
            "qr_solve_fwd I_n with Inf must succeed n=%lld",
            static_cast<long long>(n));
      CHECK(std::isinf(x(0, 0)) && x(0, 0) > 0.0 && x(1, 0) == 1.0,
            "qr_solve_fwd I_n with B=[Inf,1,...] must not produce NaN n=%lld "
            "(got %.17g, %.17g)",
            static_cast<long long>(n), x(0, 0), x(1, 0));
      for (int64_t i = 0; i < n; ++i) {
        CHECK(same_or_both_nan(x(i, 0), x_ref(i, 0)),
              "qr_solve_fwd I_n parity mismatch n=%lld i=%lld got=%.17g "
              "ref=%.17g",
              static_cast<long long>(n), static_cast<long long>(i), x(i, 0),
              x_ref(i, 0));
      }

      // Backward: G = [1, Inf, 1, ...] with saved Eigen QR factors where
      // skipping tau == 0 avoids dot = 1 + 0 * Inf = NaN.
      MatD g = MatD::Ones(n, 1);
      g(1, 0) = inf;
      const MatD y_eigen =
          Eigen::householderSequence(qr_saved, tau_saved) *
          MatD(qr_saved.triangularView<Eigen::Upper>().transpose().solve(g));
      MatD ab = MatD::Zero(n, 1);
      CHECK(sl::qr_solve_bwd(n, 1, a.data(), n, nullptr, n, g.data(), n,
                             qr_saved.data(), tau_saved.data(), false, true,
                             nullptr, n, ab.data(), n) == 0,
            "qr_solve_bwd saved Eigen I_n with Inf must succeed n=%lld",
            static_cast<long long>(n));
      CHECK(ab(0, 0) == 1.0 && std::isinf(ab(1, 0)) && ab(1, 0) > 0.0,
            "qr_solve_bwd saved Eigen I_n with G=[1,Inf,...] must not produce "
            "NaN n=%lld (got %.17g, %.17g)",
            static_cast<long long>(n), ab(0, 0), ab(1, 0));
      for (int64_t i = 0; i < n; ++i) {
        CHECK(same_or_both_nan(ab(i, 0), y_eigen(i, 0)),
              "qr_solve_bwd saved Eigen I_n parity mismatch n=%lld i=%lld "
              "got=%.17g ref=%.17g",
              static_cast<long long>(n), static_cast<long long>(i), ab(i, 0),
              y_eigen(i, 0));
      }
    }
  }
}

void test_mnc_fwd(std::mt19937_64& rng) {
  constexpr double kNegLogSqrtTwoPi = -0.91893853320467274178032973640562;
  for (int64_t n = 1; n <= sl::kMaxDim; ++n) {
    const MatD a = rand_spd(rng, n);
    const MatD L = Eigen::LLT<MatD>(a).matrixL();
    const VecD y = rand_mat(rng, n, 1);
    const VecD mu = rand_mat(rng, n, 1);
    const MatD inv_L =
        L.triangularView<Eigen::Lower>().solve(MatD::Identity(n, n));
    const VecD half = inv_L * (y - mu);
    const VecD sdiff = inv_L.transpose() * half;
    const MatD dL_ref = sdiff * half.transpose() - inv_L.transpose();
    const double lp_full = kNegLogSqrtTwoPi * n -
                           L.diagonal().array().log().sum() -
                           0.5 * half.squaredNorm();
    for (int propto = 0; propto <= 1; ++propto) {
      for (unsigned mask = 0; mask <= 7; ++mask) {
        std::vector<double> scratch(static_cast<size_t>(2 * n + n * n), -99.0);
        double lp = 0.0;
        CHECK(sl::mnc_fwd(n, y.data(), mu.data(), L.data(), mask, propto != 0,
                          true, scratch.data(), &lp) == 0,
              "mnc_fwd failed n=%lld", static_cast<long long>(n));
        double lp_ref = 0.0;
        if (propto && mask == 0)
          lp_ref = 0.0;
        else {
          if (!propto) lp_ref += kNegLogSqrtTwoPi * n;
          if (!propto || (mask & 4u))
            lp_ref -= L.diagonal().array().log().sum();
          lp_ref -= 0.5 * half.squaredNorm();
        }
        CHECK(
            std::abs(lp - lp_ref) <= 1e-11 * (1.0 + std::abs(lp_ref)),
            "mnc_fwd lp mismatch n=%lld propto=%d mask=%u got=%.12g ref=%.12g",
            static_cast<long long>(n), propto, mask, lp, lp_ref);
        if (!(propto && mask == 0)) {
          Eigen::Map<const VecD> dy(scratch.data(), n);
          Eigen::Map<const VecD> dmu(scratch.data() + n, n);
          Eigen::Map<const MatD> dL(scratch.data() + 2 * n, n, n);
          CHECK(max_rel_err(dy, (mask & 1u) ? VecD(-sdiff) : VecD::Zero(n)) <
                    1e-10,
                "mnc_fwd dy err n=%lld", static_cast<long long>(n));
          CHECK(max_rel_err(dmu, (mask & 2u) ? sdiff : VecD::Zero(n)) < 1e-10,
                "mnc_fwd dmu err n=%lld", static_cast<long long>(n));
          CHECK(
              max_rel_err(dL, (mask & 4u) ? dL_ref : MatD::Zero(n, n)) < 1e-10,
              "mnc_fwd dL err n=%lld", static_cast<long long>(n));
        }
      }
    }
    (void)lp_full;
    // Singular L with active L -> must return 1 for fallback.
    MatD l_sing = L;
    l_sing(n - 1, n - 1) = 0.0;
    std::vector<double> scratch(static_cast<size_t>(2 * n + n * n), 0.0);
    double lp = 0.0;
    CHECK(sl::mnc_fwd(n, y.data(), mu.data(), l_sing.data(), 7u, false, true,
                      scratch.data(), &lp) == 1,
          "mnc_fwd singular L must return 1 n=%lld", static_cast<long long>(n));
  }
  // Subnormal pivot guard: must fall back so Stan Math's reciprocal-first
  // arithmetic yields NaN rather than division yielding 0 and a finite logp.
  {
    for (int64_t n : {int64_t{1}, int64_t{5}}) {
      VecD y = VecD::Zero(n);
      VecD mu = VecD::Zero(n);
      MatD l = MatD::Identity(n, n);
      l(0, 0) = 1e-310;
      const double rec = 1.0 / l(0, 0);
      const double stan_half0 = (y(0) - mu(0)) * rec;
      CHECK(std::isnan(stan_half0), "expected reciprocal-first NaN");
      std::vector<double> scratch(static_cast<size_t>(2 * n + n * n), 0.0);
      double lp = 0.0;
      CHECK(sl::mnc_fwd(n, y.data(), mu.data(), l.data(), 1u, false, true,
                        scratch.data(), &lp) == 1,
            "mnc_fwd subnormal L (record=true) must return 1 n=%lld",
            static_cast<long long>(n));
      CHECK(sl::mnc_fwd(n, y.data(), mu.data(), l.data(), 1u, false, false,
                        nullptr, &lp) == 1,
            "mnc_fwd subnormal L (record=false) must return 1 n=%lld",
            static_cast<long long>(n));
    }
  }
}

void test_fork_safety() {
#if !defined(_WIN32)
  const pid_t pid = ::fork();
  CHECK(pid >= 0, "fork failed");
  if (pid == 0) {
    MatD a = MatD::Identity(3, 3) * 4.0;
    MatD l = MatD::Zero(3, 3);
    const int rc = sl::potrf_lower(3, a.data(), 3, l.data(), 3);
    _exit((rc == 0 && std::abs(l(0, 0) - 2.0) < 1e-12) ? 0 : 1);
  }
  int status = 0;
  CHECK(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
            WEXITSTATUS(status) == 0,
        "child process post-fork potrf failed");
#endif
}

}  // namespace

int main() {
  std::mt19937_64 rng(0x5A11AB1E12345678ULL);
  test_info();
  test_potrf_and_chol_bwd(rng);
  test_potrf_errors();
  test_spd_solves(rng);
  test_trsm(rng);
  test_qr_and_solves(rng);
  test_mnc_fwd(rng);
  test_fork_safety();
  if (g_failures > 0) {
    std::fprintf(stderr, "FAILED: %d checks\n", g_failures);
    return 1;
  }
  std::printf("test_jit_small_linalg: OK\n");
  return 0;
}
