// Tests for stanli::jit_blas: process-once veclift gebp micro-kernel and
// BLIS-blocked GEMM / SYRK / TRSM / TRMM / SYMM / Cholesky / Householder QR.
#include <stanli/jit_blas.hpp>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/QR>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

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

MatD rand_mat(std::mt19937_64& rng, int64_t r, int64_t c, double lo = -1.5,
              double hi = 1.5) {
  std::uniform_real_distribution<double> dist(lo, hi);
  MatD m(r, c);
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i) m(i, j) = dist(rng);
  return m;
}

std::vector<double> pack_strided(const MatD& m, int64_t ld, double sentinel) {
  std::vector<double> buf(
      static_cast<size_t>(std::max<int64_t>(0, m.cols()) * ld), sentinel);
  for (int64_t j = 0; j < m.cols(); ++j)
    for (int64_t i = 0; i < m.rows(); ++i)
      buf[static_cast<size_t>(i + j * ld)] = m(i, j);
  return buf;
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

double max_rel_err_strided(const std::vector<double>& buf, int64_t ld,
                           const MatD& ref, double sentinel, bool* guard_ok) {
  double max_diff = 0.0;
  double max_ref = 1.0;
  *guard_ok = true;
  for (int64_t j = 0; j < ref.cols(); ++j) {
    for (int64_t i = 0; i < ref.rows(); ++i) {
      const double g = buf[static_cast<size_t>(i + j * ld)];
      const double r = ref(i, j);
      if (!std::isfinite(g) || !std::isfinite(r))
        max_diff = std::numeric_limits<double>::infinity();
      else {
        const double d = std::abs(g - r);
        if (!(d <= max_diff)) max_diff = d;
        if (std::abs(r) > max_ref) max_ref = std::abs(r);
      }
    }
    for (int64_t i = ref.rows(); i < ld; ++i) {
      if (buf[static_cast<size_t>(i + j * ld)] != sentinel) *guard_ok = false;
    }
  }
  return max_diff / max_ref;
}

void test_info() {
  const auto info = stanli::jit_blas::info();
  std::printf(
      "jit_blas: target=%s lanes=%d fma=%d tile=%dx%d "
      "spills=(%d,%d) bytes=(%zu,%zu)\n",
      info.target_name, info.lanes, info.has_fma ? 1 : 0, info.mr, info.nr,
      info.spills_beta0, info.spills_betagen, info.code_bytes_beta0,
      info.code_bytes_betagen);
  CHECK(info.available, "jit_blas must be available");
  CHECK(info.spills_beta0 == 0, "beta0 micro-kernel has %d spills (want 0)",
        info.spills_beta0);
  CHECK(info.spills_betagen == 0, "betagen micro-kernel has %d spills (want 0)",
        info.spills_betagen);
  CHECK(info.mr >= 4 && (info.nr == 4 || info.nr == 6), "unexpected tile %dx%d",
        info.mr, info.nr);
}

void test_gemm_one(std::mt19937_64& rng, bool ta, bool tb, int64_t m, int64_t n,
                   int64_t k, double alpha, double beta, int64_t pad = 3) {
  const int64_t ar = ta ? k : m, ac = ta ? m : k;
  const int64_t br = tb ? n : k, bc = tb ? k : n;
  const int64_t lda = ar + pad, ldb = br + pad, ldc = m + pad;
  const double sentinel = -999999.25;
  const MatD A = rand_mat(rng, ar, ac);
  const MatD B = rand_mat(rng, br, bc);
  const MatD C0 = rand_mat(rng, m, n);
  auto a_buf = pack_strided(A, lda, sentinel);
  auto b_buf = pack_strided(B, ldb, sentinel);
  auto c_buf = pack_strided(C0, ldc, sentinel);
  if (beta == 0.0) {
    // Poison C with NaN to ensure beta == 0 never reads C.
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = 0; i < m; ++i)
        c_buf[static_cast<size_t>(i + j * ldc)] =
            std::numeric_limits<double>::quiet_NaN();
  }
  const MatD opA = ta ? MatD(A.transpose()) : A;
  const MatD opB = tb ? MatD(B.transpose()) : B;
  MatD ref = (beta == 0.0) ? MatD::Zero(m, n) : MatD(beta * C0);
  if (k > 0 && alpha != 0.0) ref += alpha * (opA * opB);

  const bool ok =
      stanli::jit_blas::gemm(ta, tb, m, n, k, alpha, a_buf.data(), lda,
                             b_buf.data(), ldb, beta, c_buf.data(), ldc);
  CHECK(ok, "gemm returned false");
  bool guard_ok = false;
  const double err = max_rel_err_strided(c_buf, ldc, ref, sentinel, &guard_ok);
  CHECK(guard_ok, "gemm overwrote padding (ta=%d tb=%d m=%lld n=%lld k=%lld)",
        ta, tb, (long long)m, (long long)n, (long long)k);
  const double tol = 1e-12 * std::max(1.0, std::sqrt(static_cast<double>(k)));
  CHECK(std::isfinite(err) && err < tol,
        "gemm mismatch (ta=%d tb=%d m=%lld n=%lld k=%lld a=%g b=%g): err=%g",
        ta, tb, (long long)m, (long long)n, (long long)k, alpha, beta, err);
}

void test_gemm() {
  std::mt19937_64 rng(0x12345678ULL);
  const int64_t dims[] = {1,  2,  3,  4,  5,  7,  8,  9,
                          15, 16, 17, 25, 33, 64, 97, 130};
  for (bool ta : {false, true}) {
    for (bool tb : {false, true}) {
      for (int64_t m : {1, 3, 4, 7, 8, 9, 17, 96, 101}) {
        for (int64_t n : {1, 3, 4, 5, 17}) {
          for (int64_t k : {1, 2, 3, 4, 5, 7, 19, 260}) {
            test_gemm_one(rng, ta, tb, m, n, k, 1.0, 0.0, 2);
          }
        }
      }
      // Alpha/beta combinations including beta=0 with NaN in C.
      for (double a : {0.0, 1.0, -2.5}) {
        for (double b : {0.0, 1.0, -0.75}) {
          test_gemm_one(rng, ta, tb, 37, 29, 271, a, b, 3);
        }
      }
    }
  }
  // Sweep every size 1..130 along one axis at a time.
  for (int64_t d = 1; d <= 130; ++d) {
    test_gemm_one(rng, false, false, d, 13, 19, 1.2, -0.5, 1);
    test_gemm_one(rng, true, true, 13, d, 19, -0.8, 0.0, 1);
    test_gemm_one(rng, false, true, 11, 13, d, 1.0, 1.0, 1);
  }
  // Zero dims.
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> c(16, nan);
    CHECK(stanli::jit_blas::gemm(false, false, 0, 4, 4, 1.0, nullptr, 4,
                                 nullptr, 4, 1.0, c.data(), 4),
          "gemm m=0");
    CHECK(stanli::jit_blas::gemm(false, false, 4, 0, 4, 1.0, nullptr, 4,
                                 nullptr, 4, 1.0, c.data(), 4),
          "gemm n=0");
    CHECK(stanli::jit_blas::gemm(false, false, 4, 4, 0, 1.0, nullptr, 4,
                                 nullptr, 4, 0.0, c.data(), 4),
          "gemm k=0 beta=0");
    for (double v : c) CHECK(v == 0.0, "gemm k=0 beta=0 expected 0, got %g", v);
  }
  // NaN / Inf propagation.
  {
    MatD A = rand_mat(rng, 16, 16);
    MatD B = rand_mat(rng, 16, 16);
    MatD C = MatD::Zero(16, 16);
    A(5, 7) = std::numeric_limits<double>::quiet_NaN();
    stanli::jit_blas::gemm(false, false, 16, 16, 16, 1.0, A.data(), 16,
                           B.data(), 16, 0.0, C.data(), 16);
    CHECK(std::isnan(C(5, 0)), "NaN should propagate to row 5");
    CHECK(std::isfinite(C(0, 0)), "NaN should not leak to row 0");

    A(5, 7) = std::numeric_limits<double>::infinity();
    stanli::jit_blas::gemm(false, false, 16, 16, 16, 1.0, A.data(), 16,
                           B.data(), 16, 0.0, C.data(), 16);
    CHECK(std::isinf(C(5, 0)), "Inf should propagate to row 5");
  }
  // Aliasing: C == A and C == B.
  {
    const MatD A = rand_mat(rng, 37, 37);
    const MatD B = rand_mat(rng, 37, 37);
    const MatD C0 = A;
    MatD C = A;
    const MatD ref = 1.5 * A * B - 0.5 * C0;
    CHECK(stanli::jit_blas::gemm(false, false, 37, 37, 37, 1.5, C.data(), 37,
                                 B.data(), 37, -0.5, C.data(), 37),
          "gemm alias C==A");
    CHECK(max_rel_err(C, ref) < 1e-12, "gemm alias C==A mismatch");
    C = B;
    const MatD ref2 = 1.5 * A * B - 0.5 * B;
    CHECK(stanli::jit_blas::gemm(false, false, 37, 37, 37, 1.5, A.data(), 37,
                                 C.data(), 37, -0.5, C.data(), 37),
          "gemm alias C==B");
    CHECK(max_rel_err(C, ref2) < 1e-12, "gemm alias C==B mismatch");
  }
  // Large rectangular (nn_rbm1bJ100-like aspect ratios).
  test_gemm_one(rng, false, false, 513, 100, 785, 1.0, 0.0, 0);
  test_gemm_one(rng, false, true, 513, 785, 100, 1.0, 1.0, 0);
  test_gemm_one(rng, true, false, 785, 100, 513, 1.0, 1.0, 0);
  (void)dims;
}

void test_syrk() {
  std::mt19937_64 rng(0x23456789ULL);
  const double sentinel = -777777.5;
  for (bool lower : {false, true}) {
    for (bool trans : {false, true}) {
      for (int64_t n : {1, 3, 4, 7, 8, 9, 17, 33, 64, 97, 129}) {
        for (int64_t k : {1, 5, 19, 260}) {
          for (double beta : {0.0, 1.0, -0.5}) {
            const double alpha = 1.3;
            const int64_t ar = trans ? k : n, ac = trans ? n : k;
            const int64_t lda = ar + 2, ldc = n + 3;
            const MatD A = rand_mat(rng, ar, ac);
            const MatD C0 = rand_mat(rng, n, n);
            auto a_buf = pack_strided(A, lda, sentinel);
            auto c_buf = pack_strided(C0, ldc, sentinel);
            if (beta == 0.0) {
              for (int64_t j = 0; j < n; ++j)
                for (int64_t i = 0; i < n; ++i)
                  if (lower ? (i >= j) : (i <= j))
                    c_buf[static_cast<size_t>(i + j * ldc)] =
                        std::numeric_limits<double>::quiet_NaN();
            }
            const MatD prod =
                trans ? MatD(A.transpose() * A) : MatD(A * A.transpose());
            const MatD ref = (beta == 0.0) ? MatD(alpha * prod)
                                           : MatD(alpha * prod + beta * C0);
            CHECK(
                stanli::jit_blas::syrk(lower, trans, n, k, alpha, a_buf.data(),
                                       lda, beta, c_buf.data(), ldc),
                "syrk returned false");
            double max_d = 0.0, max_r = 1.0;
            bool tri_ok = true;
            for (int64_t j = 0; j < n; ++j) {
              for (int64_t i = 0; i < n; ++i) {
                const double g = c_buf[static_cast<size_t>(i + j * ldc)];
                if (lower ? (i >= j) : (i <= j)) {
                  const double r = ref(i, j);
                  if (!std::isfinite(g) || !std::isfinite(r)) {
                    max_d = std::numeric_limits<double>::infinity();
                  } else {
                    const double d = std::abs(g - r);
                    if (!(d <= max_d)) max_d = d;
                    if (std::abs(r) > max_r) max_r = std::abs(r);
                  }
                } else {
                  if (g != C0(i, j)) tri_ok = false;
                }
              }
            }
            CHECK(tri_ok, "syrk touched opposite triangle");
            const double rel = max_d / max_r;
            CHECK(std::isfinite(rel) && rel < 1e-11,
                  "syrk mismatch (lo=%d tr=%d n=%lld k=%lld b=%g): err=%g",
                  lower, trans, (long long)n, (long long)k, beta, rel);
          }
        }
      }
    }
  }
}

void test_trsm() {
  std::mt19937_64 rng(0x3456789aULL);
  for (bool left : {false, true}) {
    for (bool lower : {false, true}) {
      for (bool trans : {false, true}) {
        for (bool unit : {false, true}) {
          for (int64_t m : {1, 7, 25, 65}) {
            for (int64_t n : {1, 9, 29, 73}) {
              const int64_t d = left ? m : n;
              MatD A = rand_mat(rng, d, d, -0.3, 0.3);
              for (int64_t i = 0; i < d; ++i) {
                A(i, i) = unit
                              ? 1.0
                              : (A(i, i) >= 0 ? 2.5 + A(i, i) : -2.5 + A(i, i));
                for (int64_t j = 0; j < d; ++j) {
                  if (lower && i < j) A(i, j) = 999.0;  // poison unused tri
                  if (!lower && i > j) A(i, j) = 999.0;
                }
              }
              const MatD B0 = rand_mat(rng, m, n);
              const double alpha = -1.75;
              const int64_t lda = d + 2, ldb = m + 3;
              auto a_buf = pack_strided(A, lda, -555.0);
              auto b_buf = pack_strided(B0, ldb, -555.0);
              CHECK(
                  stanli::jit_blas::trsm(left, lower, trans, unit, m, n, alpha,
                                         a_buf.data(), lda, b_buf.data(), ldb),
                  "trsm returned false");
              MatD X(m, n);
              for (int64_t j = 0; j < n; ++j)
                for (int64_t i = 0; i < m; ++i)
                  X(i, j) = b_buf[static_cast<size_t>(i + j * ldb)];
              MatD T = MatD::Zero(d, d);
              if (lower)
                T.triangularView<Eigen::Lower>() = A;
              else
                T.triangularView<Eigen::Upper>() = A;
              if (unit) T.diagonal().setOnes();
              const MatD opT = trans ? MatD(T.transpose()) : T;
              const MatD recon = left ? MatD(opT * X) : MatD(X * opT);
              const MatD target = alpha * B0;
              const double err = max_rel_err(recon, target);
              CHECK(std::isfinite(err) && err < 1e-11,
                    "trsm mismatch (L=%d lo=%d tr=%d u=%d m=%lld n=%lld): %g",
                    left, lower, trans, unit, (long long)m, (long long)n, err);
            }
          }
        }
      }
    }
  }
  // Right-side TRSM subnormal diagonal: direct division avoids 1/a overflow.
  for (bool lower : {false, true}) {
    for (bool trans : {false, true}) {
      const double tiny = 1e-310;
      double a = tiny;
      double b1 = tiny;
      double b0 = 0.0;
      CHECK(stanli::jit_blas::trsm(false, lower, trans, false, 1, 1, 1.0, &a, 1,
                                   &b1, 1),
            "trsm tiny A=B returned false");
      CHECK(std::isfinite(b1) && std::abs(b1 - 1.0) < 1e-12,
            "trsm tiny A=B=1e-310 (lo=%d tr=%d): got %g (want 1)", lower, trans,
            b1);
      CHECK(stanli::jit_blas::trsm(false, lower, trans, false, 1, 1, 1.0, &a, 1,
                                   &b0, 1),
            "trsm tiny B=0 returned false");
      CHECK(std::isfinite(b0) && b0 == 0.0,
            "trsm tiny A=1e-310 B=0 (lo=%d tr=%d): got %g (want 0)", lower,
            trans, b0);
    }
  }
  // Left-side 8x8 lower !trans fast path edge cases:
  // (1) Inf/NaN in row 0 must not be corrupted by 0.0 * inf on even k.
  // (2) Subnormal and zero diagonals must fall back to exact division.
  // (3) Unit and non-unit with strided ldb > 8 and n = 8, 9.
  {
    const double inf = std::numeric_limits<double>::infinity();
    for (bool unit : {false, true}) {
      for (int64_t n : {4, 8, 9}) {
        MatD A = rand_mat(rng, 8, 8, -0.3, 0.3);
        for (int64_t i = 0; i < 8; ++i) {
          A(i, i) = unit ? 1.0 : (i % 2 == 0 ? 2.5 + 0.1 * i : -2.0 - 0.1 * i);
          for (int64_t j = i + 1; j < 8; ++j) A(i, j) = 999.0;
        }
        MatD B0 = rand_mat(rng, 8, n);
        const int64_t lda = 10, ldb = 11;
        auto a_buf = pack_strided(A, lda, -555.0);
        auto b_buf = pack_strided(B0, ldb, -555.0);
        CHECK(stanli::jit_blas::trsm(true, true, false, unit, 8, n, 1.0,
                                     a_buf.data(), lda, b_buf.data(), ldb),
              "trsm 8xn returned false");
        MatD X(8, n);
        for (int64_t j = 0; j < n; ++j)
          for (int64_t i = 0; i < 8; ++i)
            X(i, j) = b_buf[static_cast<size_t>(i + j * ldb)];
        MatD T = MatD::Zero(8, 8);
        T.triangularView<Eigen::Lower>() = A;
        if (unit) T.diagonal().setOnes();
        const double err = max_rel_err(T * X, B0);
        CHECK(std::isfinite(err) && err < 1e-12,
              "trsm 8x%lld unit=%d mismatch: %g", (long long)n, unit, err);
      }
    }
    // Row 0,2,4,6 = +-inf -> already-solved even lanes must stay +-inf (never
    // corrupted to NaN by a masked 0.0 * inf lane update) and match n = 1
    // scalar trsm across all 8 rows.
    MatD A_inf = MatD::Identity(8, 8);
    A_inf(0, 0) = 2.0;
    MatD B_inf = MatD::Zero(8, 4);
    for (int64_t j = 0; j < 4; ++j) {
      B_inf(0, j) = inf;
      B_inf(1, j) = 3.0;
      B_inf(2, j) = -inf;
      B_inf(3, j) = 5.0;
      B_inf(4, j) = inf;
      B_inf(5, j) = 7.0;
      B_inf(6, j) = -inf;
      B_inf(7, j) = 9.0;
    }
    auto a_buf = pack_strided(A_inf, 8, 0.0);
    auto b_buf = pack_strided(B_inf, 8, 0.0);
    auto b_ref = pack_strided(B_inf.col(0), 8, 0.0);
    CHECK(stanli::jit_blas::trsm(true, true, false, false, 8, 4, 1.0,
                                 a_buf.data(), 8, b_buf.data(), 8),
          "trsm 8x4 inf returned false");
    CHECK(stanli::jit_blas::trsm(true, true, false, false, 8, 1, 1.0,
                                 a_buf.data(), 8, b_ref.data(), 8),
          "trsm 8x1 inf ref returned false");
    for (int64_t j = 0; j < 4; ++j) {
      CHECK(std::isinf(b_buf[static_cast<size_t>(0 + j * 8)]) &&
                b_buf[static_cast<size_t>(0 + j * 8)] > 0,
            "trsm 8x4 row 0 lost +inf");
      for (int64_t i = 0; i < 8; ++i) {
        const double got = b_buf[static_cast<size_t>(i + j * 8)];
        const double want = b_ref[static_cast<size_t>(i)];
        CHECK((std::isnan(got) && std::isnan(want)) || got == want,
              "trsm 8x4 inf row %lld differs from 8x1 ref: %g vs %g",
              (long long)i, got, want);
      }
    }
    // Subnormal diagonal in 8x4 falls back to exact division.
    MatD A_sub = MatD::Identity(8, 8);
    A_sub(3, 3) = 1e-310;
    MatD B_sub = MatD::Zero(8, 4);
    for (int64_t j = 0; j < 4; ++j) B_sub(3, j) = 1e-310;
    auto as_buf = pack_strided(A_sub, 8, 0.0);
    auto bs_buf = pack_strided(B_sub, 8, 0.0);
    CHECK(stanli::jit_blas::trsm(true, true, false, false, 8, 4, 1.0,
                                 as_buf.data(), 8, bs_buf.data(), 8),
          "trsm 8x4 subnormal returned false");
    for (int64_t j = 0; j < 4; ++j)
      CHECK(std::isfinite(bs_buf[static_cast<size_t>(3 + j * 8)]) &&
                std::abs(bs_buf[static_cast<size_t>(3 + j * 8)] - 1.0) < 1e-12,
            "trsm 8x4 subnormal diag mismatch");
    // Zero diagonal with 0/0 -> NaN in 8x4.
    MatD A_zero = MatD::Identity(8, 8);
    A_zero(0, 0) = 0.0;
    MatD B_zero = MatD::Zero(8, 4);
    auto az_buf = pack_strided(A_zero, 8, 0.0);
    auto bz_buf = pack_strided(B_zero, 8, 0.0);
    CHECK(stanli::jit_blas::trsm(true, true, false, false, 8, 4, 1.0,
                                 az_buf.data(), 8, bz_buf.data(), 8),
          "trsm 8x4 zero diag returned false");
    for (int64_t j = 0; j < 4; ++j)
      CHECK(std::isnan(bz_buf[static_cast<size_t>(0 + j * 8)]),
            "trsm 8x4 0/0 must yield NaN");
    // Overflow boundary where rhs * (1/diag) rounds to inf while rhs / diag
    // stays finite (DBL_MAX): check right-side, left tiled, and left 8x4.
    const double ov_diag = 0x1.d67ab9333297ap-1;
    const double ov_rhs = 0x1.d67ab93332979p+1023;
    const double ov_want = ov_rhs / ov_diag;
    CHECK(std::isfinite(ov_want), "expected finite ov_want");
    for (bool left : {false, true}) {
      for (bool lower : {false, true}) {
        for (bool trans : {false, true}) {
          const int64_t dim = 8;
          MatD A_ov = MatD::Identity(dim, dim);
          A_ov(0, 0) = ov_diag;
          MatD B_ov = MatD::Constant(dim, dim, 0.0);
          for (int64_t j = 0; j < dim; ++j) B_ov(0, j) = ov_rhs;
          auto aov = pack_strided(A_ov, dim, 0.0);
          auto bov = pack_strided(B_ov, dim, 0.0);
          CHECK(stanli::jit_blas::trsm(left, lower, trans, false, dim, dim, 1.0,
                                       aov.data(), dim, bov.data(), dim),
                "trsm overflow boundary returned false");
          if (left) {
            for (int64_t j = 0; j < dim; ++j)
              CHECK(std::isfinite(bov[static_cast<size_t>(0 + j * dim)]) &&
                        bov[static_cast<size_t>(0 + j * dim)] == ov_want,
                    "trsm left overflow boundary (lo=%d tr=%d j=%lld): %g vs "
                    "%g",
                    lower, trans, (long long)j,
                    bov[static_cast<size_t>(0 + j * dim)], ov_want);
          } else {
            CHECK(std::isfinite(bov[0]) && bov[0] == ov_want,
                  "trsm right overflow boundary (lo=%d tr=%d): %g vs %g", lower,
                  trans, bov[0], ov_want);
          }
        }
      }
    }
    {
      double a1 = ov_diag, b1 = ov_rhs;
      CHECK(stanli::jit_blas::trsm(false, true, false, false, 1, 1, 1.0, &a1, 1,
                                   &b1, 1),
            "trsm right 1x1 overflow boundary returned false");
      CHECK(std::isfinite(b1) && b1 == ov_want,
            "trsm right 1x1 overflow boundary: %g vs %g", b1, ov_want);
    }
  }
}

void test_trmm_and_symm() {
  std::mt19937_64 rng(0x456789abULL);
  for (bool trans : {false, true}) {
    for (int64_t m : {1, 7, 25, 65, 113}) {
      for (int64_t n : {1, 9, 37}) {
        MatD L = rand_mat(rng, m, m, -0.5, 0.5);
        MatD L_tri = MatD::Zero(m, m);
        L_tri.triangularView<Eigen::Lower>() = L;
        const MatD B0 = rand_mat(rng, m, n);
        MatD B = B0;
        const double alpha = -1.25;
        CHECK(stanli::jit_blas::trmm_lower_left(trans, m, n, alpha, L.data(), m,
                                                B.data(), m),
              "trmm returned false");
        const MatD ref =
            alpha * (trans ? MatD(L_tri.transpose() * B0) : MatD(L_tri * B0));
        CHECK(max_rel_err(B, ref) < 1e-12, "trmm mismatch tr=%d m=%lld n=%lld",
              trans, (long long)m, (long long)n);
      }
    }
  }
  for (int64_t m : {1, 8, 33, 97}) {
    for (int64_t n : {1, 5, 41}) {
      for (double beta : {0.0, 1.0, -0.5}) {
        MatD S = rand_mat(rng, m, m);
        MatD S_full = S.selfadjointView<Eigen::Lower>();
        // Poison strict upper triangle of S.
        for (int64_t j = 1; j < m; ++j)
          for (int64_t i = 0; i < j; ++i)
            S(i, j) = std::numeric_limits<double>::quiet_NaN();
        const MatD B = rand_mat(rng, m, n);
        const MatD C0 = rand_mat(rng, m, n);
        MatD C = C0;
        if (beta == 0.0) C.fill(std::numeric_limits<double>::quiet_NaN());
        CHECK(stanli::jit_blas::symm_lower_left(m, n, 1.5, S.data(), m,
                                                B.data(), m, beta, C.data(), m),
              "symm returned false");
        const MatD ref = (beta == 0.0) ? MatD(1.5 * S_full * B)
                                       : MatD(1.5 * S_full * B + beta * C0);
        CHECK(max_rel_err(C, ref) < 1e-12, "symm mismatch m=%lld n=%lld b=%g",
              (long long)m, (long long)n, beta);
      }
    }
  }
}

void test_cholesky() {
  std::mt19937_64 rng(0x56789abcULL);
  for (int64_t n :
       {0, 1, 2, 7, 8, 15, 31, 32, 33, 47, 48, 49, 64, 97, 151, 200}) {
    if (n == 0) {
      CHECK(stanli::jit_blas::potrf_lower(0, nullptr, 1) == 0, "potrf n=0");
      continue;
    }
    const MatD X = rand_mat(rng, n, n + 10, -0.5, 0.5);
    MatD A = X * X.transpose();
    A.diagonal().array() += 1.0;
    const int64_t lda = n + 3;
    auto a_buf = pack_strided(A, lda, -888.0);
    const int info = stanli::jit_blas::potrf_lower(n, a_buf.data(), lda);
    CHECK(info == 0, "potrf failed on SPD n=%lld info=%d", (long long)n, info);
    MatD L = MatD::Zero(n, n);
    bool upper_untouched = true;
    for (int64_t j = 0; j < n; ++j) {
      for (int64_t i = j; i < n; ++i)
        L(i, j) = a_buf[static_cast<size_t>(i + j * lda)];
      for (int64_t i = 0; i < j; ++i)
        if (a_buf[static_cast<size_t>(i + j * lda)] != A(i, j))
          upper_untouched = false;
    }
    CHECK(upper_untouched, "potrf modified strict upper triangle");
    const double recon_err = (L * L.transpose() - A).norm() / A.norm();
    CHECK(std::isfinite(recon_err) && recon_err < 1e-12,
          "potrf recon mismatch n=%lld err=%g", (long long)n, recon_err);
    Eigen::LLT<MatD> llt(A);
    const MatD L_ref = llt.matrixL();
    const double l_err = (L - L_ref).norm() / L_ref.norm();
    CHECK(std::isfinite(l_err) && l_err < 1e-12,
          "potrf vs Eigen mismatch n=%lld err=%g", (long long)n, l_err);
  }
  // Non-SPD detection.
  {
    MatD A = MatD::Identity(64, 64);
    A(40, 40) = -1.0;
    const int info = stanli::jit_blas::potrf_lower(64, A.data(), 64);
    CHECK(info == 41, "expected failing pivot 41, got %d", info);
  }
}

void test_qr() {
  std::mt19937_64 rng(0x6789abcdULL);
  const std::pair<int64_t, int64_t> shapes[] = {
      {1, 1},   {4, 4},   {8, 3},   {17, 17},  {31, 15},   {32, 32}, {33, 33},
      {64, 33}, {64, 64}, {97, 50}, {129, 73}, {150, 120}, {35, 64},
  };
  for (auto [m, n] : shapes) {
    const MatD A0 = rand_mat(rng, m, n);
    MatD A = A0;
    const int64_t k_min = std::min(m, n);
    std::vector<double> tau(static_cast<size_t>(k_min), 0.0);
    CHECK(stanli::jit_blas::geqrf(m, n, A.data(), m, tau.data()) == 0,
          "geqrf failed (%lldx%lld)", (long long)m, (long long)n);
    if (m >= n) {
      MatD R = A.topLeftCorner(n, n);
      R.triangularView<Eigen::StrictlyLower>().setZero();
      MatD Q = A;
      CHECK(stanli::jit_blas::orgqr(m, n, n, Q.data(), m, tau.data()) == 0,
            "orgqr failed (%lldx%lld)", (long long)m, (long long)n);
      const double orth_err = (Q.transpose() * Q - MatD::Identity(n, n)).norm();
      const double recon_err = (Q * R - A0).norm() / A0.norm();
      CHECK(std::isfinite(orth_err) && orth_err < 1e-12,
            "QR orth mismatch (%lldx%lld): %g", (long long)m, (long long)n,
            orth_err);
      CHECK(std::isfinite(recon_err) && recon_err < 1e-12,
            "QR recon mismatch (%lldx%lld): %g", (long long)m, (long long)n,
            recon_err);
    } else {
      // Wide matrix: verify R matches norms via A^T A = R^T R.
      MatD R = A;
      R.triangularView<Eigen::StrictlyLower>().setZero();
      const double err = (R.transpose() * R - A0.transpose() * A0).norm() /
                         (A0.transpose() * A0).norm();
      CHECK(std::isfinite(err) && err < 1e-11,
            "wide QR R^T R mismatch (%lldx%lld): %g", (long long)m,
            (long long)n, err);
    }
  }
  // Zero-column (rank-deficient) matrix.
  {
    const int64_t m = 70, n = 45;
    MatD A0 = rand_mat(rng, m, n);
    A0.col(10).setZero();
    A0.col(32).setZero();
    A0.col(40) = A0.col(5);
    MatD A = A0;
    std::vector<double> tau(static_cast<size_t>(n), 0.0);
    CHECK(stanli::jit_blas::geqrf(m, n, A.data(), m, tau.data()) == 0,
          "geqrf rank-def");
    MatD R = A.topLeftCorner(n, n);
    R.triangularView<Eigen::StrictlyLower>().setZero();
    MatD Q = A;
    CHECK(stanli::jit_blas::orgqr(m, n, n, Q.data(), m, tau.data()) == 0,
          "orgqr rank-def");
    const double orth_err = (Q.transpose() * Q - MatD::Identity(n, n)).norm();
    const double recon_err = (Q * R - A0).norm() / A0.norm();
    CHECK(std::isfinite(orth_err) && orth_err < 1e-12 &&
              std::isfinite(recon_err) && recon_err < 1e-12,
          "rank-def QR mismatch: orth=%g recon=%g", orth_err, recon_err);
  }
  // Extreme-scale Householder reflectors: [1e200, 1e200], [0, 1e-200],
  // [1e308, 1e-200] (scaled-tail underflow + huge |a0|), and [1e-100, 1e-300].
  for (const std::pair<double, double>& pair :
       {std::pair<double, double>{1e200, 1e200},
        std::pair<double, double>{0.0, 1e-200},
        std::pair<double, double>{1e308, 1e-200},
        std::pair<double, double>{1e-100, 1e-300}}) {
    MatD A0(2, 1);
    A0(0, 0) = pair.first;
    A0(1, 0) = pair.second;
    MatD A = A0;
    double tau = 0.0;
    CHECK(stanli::jit_blas::geqrf(2, 1, A.data(), 2, &tau) == 0,
          "geqrf extreme (%g, %g)", pair.first, pair.second);
    CHECK(std::isfinite(tau), "tau non-finite for (%g, %g): %g", pair.first,
          pair.second, tau);
    CHECK(std::isfinite(A(0, 0)) && std::isfinite(A(1, 0)),
          "QR factor non-finite for (%g, %g)", pair.first, pair.second);
    const double r00 = A(0, 0);
    const double expected_norm = std::hypot(pair.first, pair.second);
    CHECK(std::abs(std::abs(r00) - expected_norm) <= 1e-12 * expected_norm,
          "QR extreme R norm mismatch (%g, %g): got %g want %g", pair.first,
          pair.second, r00, expected_norm);
    MatD Q = A;
    CHECK(stanli::jit_blas::orgqr(2, 1, 1, Q.data(), 2, &tau) == 0,
          "orgqr extreme (%g, %g)", pair.first, pair.second);
    CHECK(std::isfinite(Q(0, 0)) && std::isfinite(Q(1, 0)),
          "Q non-finite for (%g, %g)", pair.first, pair.second);
    const double recon0 = std::abs(Q(0, 0) * r00 - pair.first);
    const double recon1 = std::abs(Q(1, 0) * r00 - pair.second);
    CHECK(recon0 <= 1e-12 * expected_norm && recon1 <= 1e-12 * expected_norm,
          "QR extreme recon mismatch (%g, %g): errs=(%g, %g)", pair.first,
          pair.second, recon0, recon1);
    const double q_norm = std::hypot(Q(0, 0), Q(1, 0));
    CHECK(std::abs(q_norm - 1.0) < 1e-12,
          "QR extreme Q norm mismatch (%g, %g): %g", pair.first, pair.second,
          q_norm);
  }
  // 48x48 identity matrix with A(40,40) = Inf: zero-tau panel must skip the
  // trailing GEMM update so Inf * 0 never produces NaN.
  {
    const int64_t n = 48;
    MatD A = MatD::Identity(n, n);
    A(40, 40) = std::numeric_limits<double>::infinity();
    std::vector<double> tau(static_cast<size_t>(n), -1.0);
    CHECK(stanli::jit_blas::geqrf(n, n, A.data(), n, tau.data()) == 0,
          "geqrf identity+Inf");
    bool any_nan = false;
    bool all_tau_zero = true;
    for (int64_t j = 0; j < n; ++j) {
      if (tau[static_cast<size_t>(j)] != 0.0) all_tau_zero = false;
      for (int64_t i = 0; i < n; ++i) {
        if (std::isnan(A(i, j))) any_nan = true;
      }
    }
    CHECK(!any_nan, "geqrf identity+Inf produced NaN");
    CHECK(all_tau_zero, "geqrf identity+Inf expected all tau == 0");
    CHECK(std::isinf(A(40, 40)) && A(40, 40) > 0.0,
          "geqrf identity+Inf lost +Inf at (40,40): got %g", A(40, 40));
  }
}

void test_blas2_and_ormqr() {
  std::mt19937_64 rng(0x789abcdeULL);
  const double sentinel = -555555.25;

  // GEMV across shapes including prophet (1169x34), GLM (3020x6), panel
  // (256x64)
  for (bool trans : {false, true}) {
    const std::pair<int64_t, int64_t> shapes[] = {
        {1, 1}, {4, 1}, {17, 6}, {65, 19}, {256, 64}, {1169, 34}, {3020, 6},
    };
    for (auto [m, n] : shapes) {
      const int64_t lda = m + 3;
      const int64_t xlen = trans ? m : n;
      const int64_t ylen = trans ? n : m;
      const MatD A = rand_mat(rng, m, n);
      const Eigen::VectorXd x = rand_mat(rng, xlen, 1);
      const Eigen::VectorXd y0 = rand_mat(rng, ylen, 1);
      auto a_buf = pack_strided(A, lda, sentinel);
      for (double alpha : {0.0, 1.0, -1.75}) {
        for (double beta : {0.0, 1.0, 0.5}) {
          Eigen::VectorXd y = y0;
          if (beta == 0.0)
            y.setConstant(std::numeric_limits<double>::quiet_NaN());
          CHECK(stanli::jit_blas::gemv(trans, m, n, alpha, a_buf.data(), lda,
                                       x.data(), beta, y.data()),
                "gemv returned false");
          Eigen::VectorXd ref = (beta == 0.0) ? Eigen::VectorXd::Zero(ylen)
                                              : Eigen::VectorXd(beta * y0);
          if (alpha != 0.0) {
            ref += trans ? Eigen::VectorXd(alpha * A.transpose() * x)
                         : Eigen::VectorXd(alpha * A * x);
          }
          const double rel = (y - ref).norm() / std::max(1.0, ref.norm());
          CHECK(std::isfinite(rel) && rel < 1e-12,
                "gemv mismatch tr=%d %lldx%lld a=%g b=%g: %g", trans,
                (long long)m, (long long)n, alpha, beta, rel);
        }
      }
    }
  }
  // GEMV alias: y == x
  {
    const MatD A = rand_mat(rng, 25, 25);
    Eigen::VectorXd x = rand_mat(rng, 25, 1);
    const Eigen::VectorXd x0 = x;
    const Eigen::VectorXd ref = 1.2 * A * x0 - 0.3 * x0;
    CHECK(stanli::jit_blas::gemv(false, 25, 25, 1.2, A.data(), 25, x.data(),
                                 -0.3, x.data()),
          "gemv alias");
    CHECK((x - ref).norm() / ref.norm() < 1e-12, "gemv alias mismatch");
  }

  // General TRMM (all 16 combinations + alpha=0 NaN guard)
  for (bool left : {false, true}) {
    for (bool lower : {false, true}) {
      for (bool trans : {false, true}) {
        for (bool unit : {false, true}) {
          for (int64_t d : {1, 8, 25, 49}) {
            const int64_t m = left ? d : 19;
            const int64_t n = left ? 19 : d;
            const int64_t lda = d + 2, ldb = m + 3;
            MatD A = rand_mat(rng, d, d, -0.3, 0.3);
            if (lower)
              A.triangularView<Eigen::StrictlyUpper>().setConstant(888.0);
            else
              A.triangularView<Eigen::StrictlyLower>().setConstant(888.0);
            if (unit)
              A.diagonal().setConstant(666.0);
            else
              for (int64_t i = 0; i < d; ++i)
                A(i, i) += (A(i, i) >= 0.0) ? 1.5 : -1.5;
            const MatD B0 = rand_mat(rng, m, n);
            auto a_buf = pack_strided(A, lda, sentinel);
            auto b_buf = pack_strided(B0, ldb, sentinel);
            MatD T = lower ? MatD(A.triangularView<Eigen::Lower>())
                           : MatD(A.triangularView<Eigen::Upper>());
            if (unit) T.diagonal().setOnes();
            const MatD opT = trans ? MatD(T.transpose()) : T;
            const double alpha = -1.25;
            const MatD ref =
                left ? MatD(alpha * opT * B0) : MatD(alpha * B0 * opT);
            CHECK(stanli::jit_blas::trmm(left, lower, trans, unit, m, n, alpha,
                                         a_buf.data(), lda, b_buf.data(), ldb),
                  "trmm returned false");
            bool guard_ok = false;
            const double rel =
                max_rel_err_strided(b_buf, ldb, ref, sentinel, &guard_ok);
            CHECK(guard_ok, "trmm overwrote padding");
            CHECK(std::isfinite(rel) && rel < 1e-12,
                  "trmm mismatch L=%d lo=%d tr=%d u=%d d=%lld: %g", left, lower,
                  trans, unit, (long long)d, rel);
          }
        }
      }
    }
  }
  // TRMM alpha=0 must overwrite NaN without leaking
  {
    MatD A = MatD::Identity(16, 16);
    MatD B = MatD::Constant(16, 8, std::numeric_limits<double>::quiet_NaN());
    CHECK(stanli::jit_blas::trmm(true, true, false, false, 16, 8, 0.0, A.data(),
                                 16, B.data(), 16),
          "trmm alpha=0");
    CHECK(B.array().isFinite().all() && B.isZero(0.0),
          "trmm alpha=0 leaked NaN");
  }

  // ORMQR (all 4 left/trans combinations, single-block and multi-block)
  for (auto [m, k, n] : std::vector<std::tuple<int64_t, int64_t, int64_t>>{
           {12, 8, 5}, {32, 32, 11}, {65, 45, 29}, {80, 80, 17}}) {
    const MatD A0 = rand_mat(rng, m, k);
    MatD qr = A0;
    std::vector<double> tau(static_cast<size_t>(k), 0.0);
    CHECK(stanli::jit_blas::geqrf(m, k, qr.data(), m, tau.data()) == 0,
          "ormqr geqrf");
    MatD Q = MatD::Zero(m, m);
    Q.leftCols(k) = qr;
    CHECK(stanli::jit_blas::orgqr(m, m, k, Q.data(), m, tau.data()) == 0,
          "ormqr orgqr");
    for (bool left : {true, false}) {
      for (bool trans : {false, true}) {
        const int64_t cr = left ? m : n;
        const int64_t cc = left ? n : m;
        const int64_t ldc = cr + 2;
        const MatD C0 = rand_mat(rng, cr, cc);
        auto c_buf = pack_strided(C0, ldc, sentinel);
        CHECK(stanli::jit_blas::ormqr(left, trans, cr, cc, k, qr.data(), m,
                                      tau.data(), c_buf.data(), ldc) == 0,
              "ormqr failed");
        const MatD opQ = trans ? MatD(Q.transpose()) : Q;
        const MatD ref = left ? MatD(opQ * C0) : MatD(C0 * opQ);
        bool guard_ok = false;
        const double rel =
            max_rel_err_strided(c_buf, ldc, ref, sentinel, &guard_ok);
        CHECK(guard_ok, "ormqr overwrote padding");
        CHECK(std::isfinite(rel) && rel < 1e-12,
              "ormqr mismatch L=%d tr=%d %lldx%lldx%lld: %g", left, trans,
              (long long)m, (long long)k, (long long)n, rel);
      }
    }
  }
}

void run_microbench() {
  using clk = std::chrono::steady_clock;
  std::mt19937_64 rng(0xabcdef01ULL);
  auto bench_gemm = [&](const char* label, bool ta, bool tb, int64_t m,
                        int64_t n, int64_t k, int iters) {
    const int64_t ar = ta ? k : m, ac = ta ? m : k;
    const int64_t br = tb ? n : k, bc = tb ? k : n;
    const MatD A = rand_mat(rng, ar, ac);
    const MatD B = rand_mat(rng, br, bc);
    MatD C = MatD::Zero(m, n);
    stanli::jit_blas::gemm(ta, tb, m, n, k, 1.0, A.data(), ar, B.data(), br,
                           0.0, C.data(), m);
    const auto t0 = clk::now();
    for (int i = 0; i < iters; ++i)
      stanli::jit_blas::gemm(ta, tb, m, n, k, 1.0, A.data(), ar, B.data(), br,
                             0.0, C.data(), m);
    const double ms =
        std::chrono::duration<double, std::milli>(clk::now() - t0).count() /
        iters;
    const double gflops = 2.0 * m * n * k / (ms * 1e6);
    std::printf("  gemm %-10s %lldx%lldx%lld: %7.3f ms (%5.1f GF/s)\n", label,
                (long long)m, (long long)n, (long long)k, ms, gflops);
  };
  bench_gemm("fwd1-like", false, false, 2000, 100, 785, 10);
  bench_gemm("bwd1-like", true, false, 785, 100, 2000, 10);
  bench_gemm("nt-like", false, true, 2000, 785, 100, 10);
  bench_gemm("sq-512", false, false, 512, 512, 512, 5);

  const int64_t n = 151;
  const MatD X = rand_mat(rng, n, n + 10, -0.5, 0.5);
  MatD A0 = X * X.transpose();
  A0.diagonal().array() += 1.0;
  MatD A = A0;
  const int iters = 200;
  double best_us = 1e9;
  for (int i = 0; i < iters; ++i) {
    A = A0;
    const auto t0 = clk::now();
    stanli::jit_blas::potrf_lower(n, A.data(), n);
    const double us =
        std::chrono::duration<double, std::micro>(clk::now() - t0).count();
    best_us = std::min(best_us, us);
  }
  std::printf("  chol_151x151 best: %.2f us\n", best_us);
}

void test_small_gemv_empty_cols() {
  double out[2] = {17.0, 23.0};
  CHECK(stanli::jit_blas::small_gemv_fwd(2, 0, nullptr, nullptr, out),
        "small_gemv_fwd empty cols returned false");
  CHECK(out[0] == 0.0 && out[1] == 0.0,
        "small_gemv_fwd empty cols did not zero output: got {%g, %g}", out[0],
        out[1]);
  CHECK(stanli::jit_blas::small_gemv_fwd(0, 0, nullptr, nullptr, nullptr),
        "small_gemv_fwd empty rows/cols returned false");
}

}  // namespace

int main() {
  test_info();
  test_gemm();
  test_syrk();
  test_trsm();
  test_trmm_and_symm();
  test_cholesky();
  test_qr();
  test_blas2_and_ormqr();
  test_small_gemv_empty_cols();
  if (g_failures == 0) {
    std::printf("test_jit_blas: PASS\n");
    run_microbench();
  } else {
    std::printf("test_jit_blas: %d FAILURE(S)\n", g_failures);
  }
  return g_failures == 0 ? 0 : 1;
}
