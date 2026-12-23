#ifndef STANLI_JIT_FUSED_KERNELS_HPP
#define STANLI_JIT_FUSED_KERNELS_HPP

// Process-once veclift f64v micro-kernels for short_lse (mixture rows) and
// fused_glm_gather (BernoulliLogit, PoissonLog, NormalId, linear predictor).
//
// Zero AOT SIMD flags, zero Eigen/Stan Math headers, zero thread_local
// destructors, fork-safe single-compilation atomic cache keyed by
// veclift::fork_epoch() (hot path checks veclift::epoch_now() with zero
// syscalls). Falls back cleanly
// (active() == false, functions return false) when STANLI_NO_JIT /
// STANLI_DISABLE_JIT_FUSED / STANLI_NO_JIT_FUSED is set, or when the native
// JIT is unavailable (e.g. WASM or STANLI_ENABLE_JIT=OFF).
//
// Deliberately NOT gated on STANLI_DISABLE_JIT so the StanLIR interpreter and
// model JIT share identical kernels and remain bit-identical.

#include <cstddef>
#include <cstdint>

#include <stanli/stanli_jit.h>

#if defined(STANLI_HAS_JIT) && !defined(__wasm__) && \
    !defined(STANLI_HAS_JIT_FUSED_KERNELS)
#define STANLI_HAS_JIT_FUSED_KERNELS 1
#endif

namespace stanli {
namespace jit_fused {

struct Info {
  bool available = false;
  int lanes = 0;
  bool has_fma = false;
  const char* target_name = "none";
};

bool backend_compiled() noexcept;
bool active() noexcept;
Info info() noexcept;

// --- short_lse / mixture row micro-kernels ---------------------------------

// out[r] = short_lse_row(x + r * rs, K) for r in [0, R), K in [2, 8].
// Matches short_lse_row bit-for-bit on targets with matching FMA contraction
// and handles NaN/Inf/underflow identically via a cold fallback.
bool short_lse_rows(const double* x, int64_t rs, int64_t K, int64_t R,
                    double* out) noexcept;

// c[r * rs + k] += t[r] * lse_exp(x[r * rs + k] - y[r]) for r in [0, R),
// K in [2, 8]. Fused single-pass register-resident loop with cold std::exp
// fallback for non-normal/NaN lanes.
bool short_lse_rows_pullback(const double* x, int64_t rs, int64_t K, int64_t R,
                             const double* y, const double* t,
                             double* c) noexcept;

// --- fused_glm_gather micro-kernels ----------------------------------------

// Column-major linear predictor: eta[0..m) = X_col * beta[0..K), where column
// k starts at X_col + k * ldX. Does not overwrite the odd-last-row Eigen tail;
// callers that need exact Eigen parity handle that row afterwards.
bool glm_block_eta(const double* X_col, int64_t ldX, int64_t K, int64_t m,
                   const double* beta, double* eta) noexcept;

// Bernoulli-logit GLM element pass (two-loop exp_pass + lp_d) with optional
// fused Redux4 + Pair2 sums (for n_cols in [0, 4]).
// Sets *did_sums = 1 iff do_sums != 0 and all m rows had |yt[i]| <= 20.
// Lanes with |yt[i]| > 20 or NaN are left as placeholders when *did_sums == 0;
// callers run stan_element on those lanes (exact match with fused_glm_math).
bool bernoulli_logit_block(const double* yt, const double* sign, double* lp,
                           double* d, int64_t m, const double* const* x_cols,
                           int64_t n_cols, int do_sums, double* lps4,
                           double* ds4, double* cols_pair2,
                           int* did_sums) noexcept;

// Bernoulli-logit GLM element pass specialized for K == 1 with fused Redux4 +
// Inner8 accumulation (p8 holds 8 doubles: p[4][2]). inner8_end caps the rows
// accumulated into p8 (must be a multiple of 8, <= m).
bool bernoulli_logit_block_k1(const double* yt, const double* sign, double* lp,
                              double* d, int64_t m, const double* x0,
                              int64_t inner8_end, int do_sums, double* lps4,
                              double* ds4, double* p8, int* did_sums) noexcept;

// Single-pass fused Bernoulli-logit GLM block for K == 1 with no gathers or
// scalar offset a: computes sign, eta = x0 * beta0, yt = sign * (eta + base),
// exp(-|yt|), lp, d, Redux4 and Inner8 in one streaming loop with no
// intermediate buffers. When do_sums == 0, returns immediately with
// *did_sums = 0 without writing lp, d, or sums. When do_sums != 0 and
// write_out == 0, lp and d are not stored.
// Returns true iff JIT ran; sets *did_sums = 1 iff do_sums != 0 and all m rows
// had |yt| <= 20 (leaving lps4/ds4/p8 untouched when *did_sums == 0).
bool bernoulli_logit_block_k1_fused(const int32_t* y, const double* x0,
                                    double beta0, const double* base,
                                    int64_t base_step, double* lp, double* d,
                                    int64_t m, int64_t inner8_end, int do_sums,
                                    int write_out, double* lps4, double* ds4,
                                    double* p8, int* did_sums) noexcept;

// Single-pass fused Bernoulli-logit GLM block for K in [1, 4] with Pair2
// column accumulation (no gathers or scalar offset a). Same contract as above;
// callers handle the odd-last-row Eigen tail separately when K >= 2.
bool bernoulli_logit_block_fused(const int32_t* y, const double* const* x_cols,
                                 const double* beta, const double* base,
                                 int64_t base_step, int64_t n_cols, double* lp,
                                 double* d, int64_t m, int do_sums,
                                 int write_out, double* lps4, double* ds4,
                                 double* cols_pair2, int* did_sums) noexcept;

// Poisson-log GLM element pass:
// theta = eta + al; e = exp_tab(theta) for |theta| <= 700 (<= 1 ULP, matching
// vector loop and scalar tail bit-for-bit) and std::exp(theta) outside;
// lp = y*theta - e; d = y - e. Near y*theta == exp(theta) cancellation, lp
// satisfies |lp - (y*theta - exp(theta))| <= 2 ULP relative to
// |y*theta| + exp(theta), consistent with fused_glm_gather.cpp's exp_tab.
bool poisson_log_block(const double* eta, const double* al, const int32_t* y,
                       double* lp, double* d, int64_t m) noexcept;

// Normal-id GLM element pass (scalar sigma, inv_sigma = 1.0 / sigma):
// ys = ((y - eta) - al) * inv_sigma; lp = ys * ys; d = inv_sigma * ys.
bool normal_id_block(const double* y, const double* eta, const double* al,
                     double inv_sigma, double* lp, double* d,
                     int64_t m) noexcept;

}  // namespace jit_fused
}  // namespace stanli

#endif
