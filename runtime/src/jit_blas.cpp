// Stanli wrapper over veclift Layer 2 BLAS/LAPACK primitives
// (libs/veclift/include/veclift/blas.hpp).
//
// Preserves Stanli's environment-variable disable switches while delegating
// all micro-kernels, packing, and blocked factorizations to veclift::blas.
#include <stanli/jit_blas.hpp>
#include <stanli/jit_env.hpp>
#include <stanli/stanli_jit.h>

#include <atomic>
#include <cstdint>

#if defined(STANLI_HAS_JIT) && !defined(__wasm__)
#define STANLI_JIT_BLAS_BACKEND 1
#include <veclift/blas.hpp>
#include <veclift/exec.hpp>
#endif

namespace stanli {
namespace jit_blas {

namespace {

#ifdef STANLI_JIT_BLAS_BACKEND
bool jit_disabled_by_env() noexcept {
  static std::atomic<uint64_t> g_env_cache{0};
  return jit_env::subsystem_disabled(g_env_cache, veclift::epoch_now(),
                                     "STANLI_DISABLE_JIT_BLAS",
                                     "STANLI_NO_JIT_BLAS");
}

Info convert_info(const veclift::blas::Info& src) noexcept {
  Info out{};
  out.available = src.available;
  out.mr = src.mr;
  out.nr = src.nr;
  out.lanes = src.lanes;
  out.has_fma = src.has_fma;
  out.spills_beta0 = src.spills_beta0;
  out.spills_betagen = src.spills_betagen;
  out.code_bytes_beta0 = src.code_bytes_beta0;
  out.code_bytes_betagen = src.code_bytes_betagen;
  out.target_name = src.target_name;
  return out;
}
#endif

}  // namespace

const Thresholds& thresholds() noexcept {
  static const Thresholds t{};
  return t;
}

bool active() noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::active();
#else
  return false;
#endif
}

Info info() noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return Info{};
  return convert_info(veclift::blas::info());
#else
  return Info{};
#endif
}

Info compile_info(const char* target_name, int mr, int nr) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  return convert_info(veclift::blas::compile_info(target_name, mr, nr));
#else
  (void)target_name, (void)mr, (void)nr;
  return Info{};
#endif
}

bool use_gemm(int64_t m, int64_t n, int64_t k) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::use_gemm(m, n, k);
#else
  (void)m, (void)n, (void)k;
  return false;
#endif
}

bool use_gemv(int64_t m, int64_t n) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::use_gemv(m, n);
#else
  (void)m, (void)n;
  return false;
#endif
}

bool use_ger(int64_t m, int64_t n) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::use_ger(m, n);
#else
  (void)m, (void)n;
  return false;
#endif
}

bool use_trmv(int64_t n) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::use_trmv(n);
#else
  (void)n;
  return false;
#endif
}

bool use_trsv(int64_t n) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::use_trsv(n);
#else
  (void)n;
  return false;
#endif
}

bool use_trmm(int64_t m, int64_t n) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::use_trmm(m, n);
#else
  (void)m, (void)n;
  return false;
#endif
}

bool use_cholesky(int64_t n) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::use_cholesky(n);
#else
  (void)n;
  return false;
#endif
}

bool use_tri_solve(int64_t n, int64_t k) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
#if defined(__APPLE__)
  (void)n, (void)k;
  return false;
#else
  // On non-Apple (x86-64 AVX2), veclift trsm beats Eigen across n = 8..256
  // for both left and right solves (1.14x-2.83x).
  return n >= 8 && k >= 1 && veclift::blas::active();
#endif
#else
  (void)n, (void)k;
  return false;
#endif
}

bool use_qr(int64_t m, int64_t n) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::use_qr(m, n);
#else
  (void)m, (void)n;
  return false;
#endif
}

bool use_ormqr(int64_t m, int64_t n, int64_t k) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::use_ormqr(m, n, k);
#else
  (void)m, (void)n, (void)k;
  return false;
#endif
}

bool gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::gemv(trans, m, n, alpha, a, lda, x, beta, y);
#else
  (void)trans, (void)m, (void)n, (void)alpha, (void)a, (void)lda, (void)x;
  (void)beta, (void)y;
  return false;
#endif
}

bool ger(int64_t m, int64_t n, double alpha, const double* x, const double* y,
         double* a, int64_t lda) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::ger(m, n, alpha, x, y, a, lda);
#else
  (void)m, (void)n, (void)alpha, (void)x, (void)y, (void)a, (void)lda;
  return false;
#endif
}

bool trmv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::trmv(lower, trans, unit, n, a, lda, x);
#else
  (void)lower, (void)trans, (void)unit, (void)n, (void)a, (void)lda, (void)x;
  return false;
#endif
}

bool trsv(bool lower, bool trans, bool unit, int64_t n, const double* a,
          int64_t lda, double* x) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::trsv(lower, trans, unit, n, a, lda, x);
#else
  (void)lower, (void)trans, (void)unit, (void)n, (void)a, (void)lda, (void)x;
  return false;
#endif
}

bool gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb,
                             beta, c, ldc);
#else
  (void)trans_a, (void)trans_b, (void)m, (void)n, (void)k, (void)alpha;
  (void)a, (void)lda, (void)b, (void)ldb, (void)beta, (void)c, (void)ldc;
  return false;
#endif
}

bool syrk(bool lower, bool trans, int64_t n, int64_t k, double alpha,
          const double* a, int64_t lda, double beta, double* c, int64_t ldc) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::syrk(lower, trans, n, k, alpha, a, lda, beta, c, ldc);
#else
  (void)lower, (void)trans, (void)n, (void)k, (void)alpha, (void)a, (void)lda;
  (void)beta, (void)c, (void)ldc;
  return false;
#endif
}

bool trsm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::trsm(left, lower, trans, unit, m, n, alpha, a, lda, b,
                             ldb);
#else
  (void)left, (void)lower, (void)trans, (void)unit, (void)m, (void)n;
  (void)alpha, (void)a, (void)lda, (void)b, (void)ldb;
  return false;
#endif
}

bool trmm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::trmm(left, lower, trans, unit, m, n, alpha, a, lda, b,
                             ldb);
#else
  (void)left, (void)lower, (void)trans, (void)unit, (void)m, (void)n;
  (void)alpha, (void)a, (void)lda, (void)b, (void)ldb;
  return false;
#endif
}

bool symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                     int64_t lds, const double* b, int64_t ldb, double beta,
                     double* c, int64_t ldc) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::symm_lower_left(m, n, alpha, s, lds, b, ldb, beta, c,
                                        ldc);
#else
  (void)m, (void)n, (void)alpha, (void)s, (void)lds, (void)b, (void)ldb;
  (void)beta, (void)c, (void)ldc;
  return false;
#endif
}

int potrf_lower(int64_t n, double* a, int64_t lda) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::potrf_lower(n, a, lda);
#else
  (void)n, (void)a, (void)lda;
  return -1;
#endif
}

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::geqrf(m, n, a, lda, tau);
#else
  (void)m, (void)n, (void)a, (void)lda, (void)tau;
  return -1;
#endif
}

int orgqr(int64_t m, int64_t n, int64_t k, double* a, int64_t lda,
          const double* tau) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::orgqr(m, n, k, a, lda, tau);
#else
  (void)m, (void)n, (void)k, (void)a, (void)lda, (void)tau;
  return -1;
#endif
}

int ormqr(bool left, bool trans, int64_t m, int64_t n, int64_t k,
          const double* a, int64_t lda, const double* tau, double* c,
          int64_t ldc) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::ormqr(left, trans, m, n, k, a, lda, tau, c, ldc);
#else
  (void)left, (void)trans, (void)m, (void)n, (void)k, (void)a, (void)lda;
  (void)tau, (void)c, (void)ldc;
  return -1;
#endif
}

}  // namespace jit_blas
}  // namespace stanli
