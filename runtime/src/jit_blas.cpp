// Stanli wrapper over veclift Layer 2 BLAS/LAPACK primitives
// (libs/veclift/include/veclift/blas.hpp).
//
// Preserves Stanli's environment-variable disable switches while delegating
// all micro-kernels, packing, and blocked factorizations to veclift::blas.
#include <stanli/jit_blas.hpp>
#include <stanli/stanli_jit.h>

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>

#if defined(STANLI_HAS_JIT) && !defined(__wasm__)
#define STANLI_JIT_BLAS_BACKEND 1
#include <veclift/blas.hpp>
#include <veclift/exec.hpp>
#endif

namespace stanli {
namespace jit_blas {

namespace {

#ifdef STANLI_JIT_BLAS_BACKEND
bool env_truthy(const char* name) noexcept {
  const char* v = std::getenv(name);
  if (!v || *v == '\0') return false;
  if (v[0] == '0' && v[1] == '\0') return false;
  auto eq_ci = [](const char* s, const char* lit) {
    while (*s && *lit) {
      if (std::tolower(static_cast<unsigned char>(*s)) !=
          std::tolower(static_cast<unsigned char>(*lit)))
        return false;
      ++s;
      ++lit;
    }
    return *s == '\0' && *lit == '\0';
  };
  return !eq_ci(v, "false") && !eq_ci(v, "off") && !eq_ci(v, "no");
}

bool jit_disabled_by_env() noexcept {
  // Cache env check per process epoch (1 relaxed load on hot path; forked
  // children re-read env vars automatically).
  static std::atomic<uint64_t> g_env_cache{0};
  const uint64_t ep = veclift::epoch_now();
  const uint64_t cached = g_env_cache.load(std::memory_order_relaxed);
  if ((cached >> 1) == ep) [[likely]]
    return (cached & 1u) != 0;
  // Do not gate on STANLI_DISABLE_JIT: that switch toggles the StanLIR model
  // JIT vs bytecode interpreter, which must share the same matrix kernels to
  // stay bit-identical.
  const bool disabled = env_truthy("STANLI_DISABLE_JIT_BLAS") ||
                        env_truthy("STANLI_NO_JIT_BLAS") ||
                        env_truthy("STANLI_NO_JIT");
  g_env_cache.store((ep << 1) | static_cast<uint64_t>(disabled),
                    std::memory_order_relaxed);
  return disabled;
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

bool use_cholesky(int64_t n) noexcept {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::use_cholesky(n);
#else
  (void)n;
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

bool trmm_lower_left(bool trans, int64_t m, int64_t n, double alpha,
                     const double* l, int64_t ldl, double* b, int64_t ldb) {
#ifdef STANLI_JIT_BLAS_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::trmm_lower_left(trans, m, n, alpha, l, ldl, b, ldb);
#else
  (void)trans, (void)m, (void)n, (void)alpha, (void)l, (void)ldl, (void)b;
  (void)ldb;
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

}  // namespace jit_blas
}  // namespace stanli
