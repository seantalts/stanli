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

template <typename Ret, typename Fn>
Ret dispatch_if_enabled(Ret fallback, Fn&& fn) {
  if (jit_disabled_by_env()) return fallback;
  return fn();
}
#else
template <typename Ret, typename Fn>
Ret dispatch_if_enabled(Ret fallback, Fn&&) noexcept {
  return fallback;
}
#endif
#define STANLI_JIT_BLAS_CALL(fallback, call) \
  return dispatch_if_enabled((fallback), [&]() { return (call); })

}  // namespace

bool active() noexcept { STANLI_JIT_BLAS_CALL(false, veclift::blas::active()); }

Info info() noexcept { STANLI_JIT_BLAS_CALL(Info{}, veclift::blas::info()); }

Info compile_info(const char* target_name, int mr, int nr) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  return veclift::blas::compile_info(target_name, mr, nr);
#else
  (void)target_name, (void)mr, (void)nr;
  return Info{};
#endif
}

bool use_gemm(int64_t m, int64_t n, int64_t k) noexcept {
  STANLI_JIT_BLAS_CALL(false, veclift::blas::use_gemm(m, n, k));
}

bool use_gemv(int64_t m, int64_t n) noexcept {
  STANLI_JIT_BLAS_CALL(false, veclift::blas::use_gemv(m, n));
}

bool use_trmm(int64_t m, int64_t n) noexcept {
  STANLI_JIT_BLAS_CALL(false, veclift::blas::use_trmm(m, n));
}

bool use_cholesky(int64_t n) noexcept {
  STANLI_JIT_BLAS_CALL(false, veclift::blas::use_cholesky(n));
}

bool use_tri_solve(int64_t n, int64_t k) noexcept {
#if defined(STANLI_JIT_BLAS_BACKEND) && !defined(__APPLE__)
  // On non-Apple (x86-64 AVX2), veclift trsm beats Eigen across n = 8..256
  // for both left and right solves (1.14x-2.83x).
  return dispatch_if_enabled(
      false, [&]() { return n >= 8 && k >= 1 && veclift::blas::active(); });
#else
  (void)n, (void)k;
  return false;
#endif
}

bool use_qr(int64_t m, int64_t n) noexcept {
  STANLI_JIT_BLAS_CALL(false, veclift::blas::use_qr(m, n));
}

bool use_ormqr(int64_t m, int64_t n, int64_t k) noexcept {
  STANLI_JIT_BLAS_CALL(false, veclift::blas::use_ormqr(m, n, k));
}

bool gemv(bool trans, int64_t m, int64_t n, double alpha, const double* a,
          int64_t lda, const double* x, double beta, double* y) {
  STANLI_JIT_BLAS_CALL(
      false, veclift::blas::gemv(trans, m, n, alpha, a, lda, x, beta, y));
}

bool small_gemv_fwd(int64_t rows, int64_t cols, const double* x_mat,
                    const double* x_vec, double* out) noexcept {
  STANLI_JIT_BLAS_CALL(
      false, veclift::blas::small_gemv_fwd(rows, cols, x_mat, x_vec, out));
}

bool small_gemv_bwd(int64_t rows, int64_t cols, const double* x_mat,
                    const double* d, double* adj) noexcept {
  STANLI_JIT_BLAS_CALL(
      false, veclift::blas::small_gemv_bwd(rows, cols, x_mat, d, adj));
}

bool small_gemv_outer(int64_t rows, int64_t cols, const double* u,
                      const double* v, double* adj) noexcept {
  STANLI_JIT_BLAS_CALL(false,
                       veclift::blas::small_gemv_outer(rows, cols, u, v, adj));
}

bool gemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
          double alpha, const double* a, int64_t lda, const double* b,
          int64_t ldb, double beta, double* c, int64_t ldc) {
  STANLI_JIT_BLAS_CALL(
      false, veclift::blas::gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b,
                                 ldb, beta, c, ldc));
}

bool syrk(bool lower, bool trans, int64_t n, int64_t k, double alpha,
          const double* a, int64_t lda, double beta, double* c, int64_t ldc) {
  STANLI_JIT_BLAS_CALL(false, veclift::blas::syrk(lower, trans, n, k, alpha, a,
                                                  lda, beta, c, ldc));
}

bool trsm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb) {
  STANLI_JIT_BLAS_CALL(false, veclift::blas::trsm(left, lower, trans, unit, m,
                                                  n, alpha, a, lda, b, ldb));
}

bool trmm(bool left, bool lower, bool trans, bool unit, int64_t m, int64_t n,
          double alpha, const double* a, int64_t lda, double* b, int64_t ldb) {
  STANLI_JIT_BLAS_CALL(false, veclift::blas::trmm(left, lower, trans, unit, m,
                                                  n, alpha, a, lda, b, ldb));
}

bool symm_lower_left(int64_t m, int64_t n, double alpha, const double* s,
                     int64_t lds, const double* b, int64_t ldb, double beta,
                     double* c, int64_t ldc) {
  STANLI_JIT_BLAS_CALL(false, veclift::blas::symm_lower_left(
                                  m, n, alpha, s, lds, b, ldb, beta, c, ldc));
}

int potrf_lower(int64_t n, double* a, int64_t lda) {
  STANLI_JIT_BLAS_CALL(-1, veclift::blas::potrf_lower(n, a, lda));
}

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) {
  STANLI_JIT_BLAS_CALL(-1, veclift::blas::geqrf(m, n, a, lda, tau));
}

int orgqr(int64_t m, int64_t n, int64_t k, double* a, int64_t lda,
          const double* tau) {
  STANLI_JIT_BLAS_CALL(-1, veclift::blas::orgqr(m, n, k, a, lda, tau));
}

int ormqr(bool left, bool trans, int64_t m, int64_t n, int64_t k,
          const double* a, int64_t lda, const double* tau, double* c,
          int64_t ldc) {
  STANLI_JIT_BLAS_CALL(
      -1, veclift::blas::ormqr(left, trans, m, n, k, a, lda, tau, c, ldc));
}

#undef STANLI_JIT_BLAS_CALL

}  // namespace jit_blas
}  // namespace stanli
