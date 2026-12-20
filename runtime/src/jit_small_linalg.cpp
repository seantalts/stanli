// Stanli wrapper over veclift Layer 2 small-matrix linear algebra kernels
// (libs/veclift/include/veclift/blas.hpp).
//
// Preserves Stanli's environment-variable disable switches while delegating
// all n = 1..16 micro-kernels to veclift::blas::small.
#include <stanli/jit_env.hpp>
#include <stanli/jit_small_linalg.hpp>
#include <stanli/stanli_jit.h>

#include <atomic>
#include <cstdint>

#if defined(STANLI_HAS_JIT) && !defined(__wasm__)
#define STANLI_JIT_SMALL_LINALG_BACKEND 1
#include <veclift/blas.hpp>
#include <veclift/exec.hpp>
#endif

namespace stanli {
namespace jit_small_linalg {

namespace {

#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
bool jit_disabled_by_env() noexcept {
  static std::atomic<uint64_t> g_env_cache{0};
  return jit_env::subsystem_disabled(g_env_cache, veclift::epoch_now(),
                                     "STANLI_DISABLE_JIT_SMALL_LINALG",
                                     "STANLI_NO_JIT_SMALL_LINALG");
}
#endif

}  // namespace

bool active() noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return false;
  return veclift::blas::small::active();
#else
  return false;
#endif
}

Info info() noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return Info{};
  const auto src = veclift::blas::small::info();
  Info out{};
  out.available = src.available;
  out.lanes = src.lanes;
  out.has_fma = src.has_fma;
  out.max_spills = src.max_spills;
  out.total_code_bytes = src.total_code_bytes;
  out.num_kernels = src.num_kernels;
  out.target_name = src.target_name;
  return out;
#else
  return Info{};
#endif
}

bool can_handle(int64_t n) noexcept {
  return n >= 1 && n <= kMaxDim && active();
}

int potrf_lower(int64_t n, const double* a, int64_t lda, double* l, int64_t ldl,
                double sym_tol) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::potrf_lower(n, a, lda, l, ldl, sym_tol);
#else
  (void)n, (void)a, (void)lda, (void)l, (void)ldl, (void)sym_tol;
  return -1;
#endif
}

int spd_solve_left_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* b, int64_t ldb, double* x, int64_t ldx,
                       double sym_tol) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::spd_solve_left_fwd(n, k, a, lda, b, ldb, x, ldx,
                                                  sym_tol);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)x, (void)ldx;
  (void)sym_tol;
  return -1;
#endif
}

int spd_solve_right_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* b, int64_t ldb, double* x, int64_t ldx,
                        double sym_tol) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::spd_solve_right_fwd(n, k, a, lda, b, ldb, x, ldx,
                                                   sym_tol);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)x, (void)ldx;
  (void)sym_tol;
  return -1;
#endif
}

int spd_solve_left_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                       const double* x, int64_t ldx, const double* g,
                       int64_t ldg, bool divisor_var, bool dividend_var,
                       double* adj_a, int64_t ld_aa, double* adj_b,
                       int64_t ld_ab) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::spd_solve_left_bwd(n, k, a, lda, x, ldx, g, ldg,
                                                  divisor_var, dividend_var,
                                                  adj_a, ld_aa, adj_b, ld_ab);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)x, (void)ldx, (void)g, (void)ldg;
  (void)divisor_var, (void)dividend_var, (void)adj_a, (void)ld_aa, (void)adj_b;
  (void)ld_ab;
  return -1;
#endif
}

int spd_solve_right_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                        const double* x, int64_t ldx, const double* g,
                        int64_t ldg, bool divisor_var, bool dividend_var,
                        double* adj_a, int64_t ld_aa, double* adj_b,
                        int64_t ld_ab) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::spd_solve_right_bwd(n, k, a, lda, x, ldx, g, ldg,
                                                   divisor_var, dividend_var,
                                                   adj_a, ld_aa, adj_b, ld_ab);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)x, (void)ldx, (void)g, (void)ldg;
  (void)divisor_var, (void)dividend_var, (void)adj_a, (void)ld_aa, (void)adj_b;
  (void)ld_ab;
  return -1;
#endif
}

int trsm(bool left, bool lower, bool trans, bool unit, int64_t n, int64_t k,
         const double* a, int64_t lda, double* b, int64_t ldb) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::trsm(left, lower, trans, unit, n, k, a, lda, b,
                                    ldb);
#else
  (void)left, (void)lower, (void)trans, (void)unit, (void)n, (void)k;
  (void)a, (void)lda, (void)b, (void)ldb;
  return -1;
#endif
}

int geqrf(int64_t m, int64_t n, double* a, int64_t lda, double* tau) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::geqrf(m, n, a, lda, tau);
#else
  (void)m, (void)n, (void)a, (void)lda, (void)tau;
  return -1;
#endif
}

int orgqr(int64_t m, int64_t n, double* a, int64_t lda,
          const double* tau) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::orgqr(m, n, a, lda, tau);
#else
  (void)m, (void)n, (void)a, (void)lda, (void)tau;
  return -1;
#endif
}

int qr_solve_fwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* b, int64_t ldb, double* x, int64_t ldx,
                 double* qr_out, double* tau_out) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::qr_solve_fwd(n, k, a, lda, b, ldb, x, ldx,
                                            qr_out, tau_out);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)b, (void)ldb, (void)x, (void)ldx;
  (void)qr_out, (void)tau_out;
  return -1;
#endif
}

int qr_solve_bwd(int64_t n, int64_t k, const double* a, int64_t lda,
                 const double* x, int64_t ldx, const double* g, int64_t ldg,
                 const double* qr_in, const double* tau_in, bool divisor_var,
                 bool dividend_var, double* adj_a, int64_t ld_aa, double* adj_b,
                 int64_t ld_ab) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::qr_solve_bwd(n, k, a, lda, x, ldx, g, ldg, qr_in,
                                            tau_in, divisor_var, dividend_var,
                                            adj_a, ld_aa, adj_b, ld_ab);
#else
  (void)n, (void)k, (void)a, (void)lda, (void)x, (void)ldx, (void)g, (void)ldg;
  (void)qr_in, (void)tau_in, (void)divisor_var, (void)dividend_var;
  (void)adj_a, (void)ld_aa, (void)adj_b, (void)ld_ab;
  return -1;
#endif
}

int mnc_fwd(int64_t n, const double* y, const double* mu, const double* l,
            unsigned mask, bool propto, bool record, double* scratch,
            double* out_logp) noexcept {
#ifdef STANLI_JIT_SMALL_LINALG_BACKEND
  if (jit_disabled_by_env()) return -1;
  return veclift::blas::small::mnc_fwd(n, y, mu, l, mask, propto, record,
                                       scratch, out_logp);
#else
  (void)n, (void)y, (void)mu, (void)l, (void)mask, (void)propto, (void)record;
  (void)scratch, (void)out_logp;
  return -1;
#endif
}

}  // namespace jit_small_linalg
}  // namespace stanli
