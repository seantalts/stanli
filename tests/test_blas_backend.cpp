// Which library the large dense kernels call, as the build was configured.
#include <stanli/dense_blas.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#ifndef STANLI_EXPECTED_BLAS
#error "CMake passes STANLI_EXPECTED_BLAS"
#endif

#ifdef STANLI_LU_HAVE_V2
static bool same_bits(double a, double b) {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub || (std::isnan(a) && std::isnan(b));
}
#endif

static bool test_getrf_getrs_parity() {
#ifdef STANLI_LU_HAVE_V2
  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  auto check_case = [&](int64_t m, int64_t n, int64_t lda, int64_t nrhs,
                        int64_t ldb, const std::vector<double>& a0,
                        const std::vector<double>& b0, const char* label) {
    std::vector<double> a_ref = a0, a_got = a0, b_ref = b0, b_got = b0;
    std::vector<int64_t> p_ref(std::min(m, n), -1), p_got(std::min(m, n), -1);
    const int ir = stanli::dense_blas::portable::getrf(m, n, a_ref.data(), lda,
                                                       p_ref.data());
    const int ig = stanli::dense_blas::detail::getrf_v2(m, n, a_got.data(), lda,
                                                        p_got.data());
    if (ir != ig || p_ref != p_got) {
      std::printf("FAIL %s: info %d vs %d or piv mismatch\n", label, ir, ig);
      return false;
    }
    for (size_t i = 0; i < a_ref.size(); ++i) {
      if (!same_bits(a_ref[i], a_got[i])) {
        std::printf("FAIL %s: lu[%zu] %.17g vs %.17g\n", label, i, a_ref[i],
                    a_got[i]);
        return false;
      }
    }
    if (m == n && nrhs > 0) {
      stanli::dense_blas::portable::getrs(false, n, nrhs, a_ref.data(), lda,
                                          p_ref.data(), b_ref.data(), ldb);
      stanli::dense_blas::detail::getrs_n_v2(n, nrhs, a_got.data(), lda,
                                             p_got.data(), b_got.data(), ldb);
      for (size_t i = 0; i < b_ref.size(); ++i) {
        const bool ok = nrhs == 1 ? same_bits(b_ref[i], b_got[i])
                                  : (same_bits(b_ref[i], b_got[i]) ||
                                     std::abs(b_ref[i] - b_got[i]) <=
                                         1e-13 * (1.0 + std::abs(b_ref[i])));
        if (!ok) {
          std::printf("FAIL %s n=%lld nrhs=%lld: x[%zu] %.17g vs %.17g\n",
                      label, (long long)n, (long long)nrhs, i, b_ref[i],
                      b_got[i]);
          return false;
        }
      }
    }
    return true;
  };
  for (int64_t n :
       {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 20, 32, 64}) {
    const int64_t lda = n + 3, ldb = n + 2;
    std::vector<double> a(lda * n, -99.0);
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = 0; i < n; ++i) a[i + j * lda] = dist(rng);
    for (int64_t nrhs : {1, 2, 4}) {
      std::vector<double> b(ldb * nrhs, -77.0);
      for (int64_t j = 0; j < nrhs; ++j)
        for (int64_t i = 0; i < n; ++i) b[i + j * ldb] = dist(rng);
      if (!check_case(n, n, lda, nrhs, ldb, a, b, "square")) return false;
    }
  }
  // Rectangular m > n and m < n
  for (auto [m, n] : {std::pair<int64_t, int64_t>{9, 5}, {5, 9}, {11, 7}}) {
    std::vector<double> a(m * n);
    for (double& v : a) v = dist(rng);
    if (!check_case(m, n, m, 0, 1, a, {}, "rect")) return false;
  }
  // Singular zero-pivot + 0 * inf / NaN propagation
  {
    std::vector<double> a(5 * 5, 0.0), b(5, 1.0);
    a[0] = 0.0;
    a[1 + 0 * 5] = 0.0;
    a[0 + 1 * 5] = std::numeric_limits<double>::infinity();
    a[2 + 2 * 5] = 2.0;
    a[3 + 3 * 5] = 3.0;
    a[4 + 4 * 5] = 4.0;
    if (!check_case(5, 5, 5, 1, 5, a, b, "singular_inf")) return false;
  }
#endif
  return true;
}

int main() {
  const char* got = stanli::blas_provider();
  if (std::strcmp(got, STANLI_EXPECTED_BLAS) != 0) {
    std::printf("FAIL runtime BLAS provider is \"%s\", configured \"%s\"\n",
                got, STANLI_EXPECTED_BLAS);
    return 1;
  }
  if (!test_getrf_getrs_parity()) return 1;
  std::printf("ok: BLAS provider %s\n", got);
  return 0;
}
