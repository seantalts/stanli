#include <stanli/eigen_instances.hpp>  // first: see the header

// multi_normal_lpdf and multi_normal_cholesky_lpdf, split from
// matrix_fns.cpp; see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stanli/block_math_prim.hpp>
#include <stanli/math_checks.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>
#include <stan/math/prim/fun/mdivide_right_tri.hpp>
#include <stan/math/prim/fun/sum.hpp>

#include <algorithm>
#include <cmath>

namespace stanli {
namespace {

// ---- multi_normal_lpdf(y | mu, Sigma) -------------------------------------
// in = {y, mu, Sigma}; idata = {n}. Propto and per-argument activity follow
// the density convention: stan-math drops terms by argument type, so inactive
// arguments must stay double.
//
// These kernels take one y and one mu. A call with an array of either runs
// runtime/stdlib/matrix/multi_normal.stanfunctions or
// multi_normal_cholesky.stanfunctions instead, which factor the matrix once
// and solve every vector as one right-hand side.
enum MnKind { kMnCov, kMnChol };

// A call whose live lengths do not fit the shape that the fast paths need:
// Stan Math's function on the values, in double, raises its error in its
// order. Every such shape is one that Stan Math rejects. (A call with an
// array runs the stdlib, so it never reaches these kernels.)
template <MnKind Kind>
[[noreturn]] void mn_shape_error(const KernelCtx& ctx) {
  const int64_t n = vectorized_layout(ctx.idata, ctx.n_idata, 2).width;
  const int64_t cols = n > 0 ? ctx.in[2].len / n : 0;
  const int64_t size_y = ctx.in[0].len;
  const int64_t size_mu = ctx.in[1].len;
  const char* function =
      Kind == kMnChol ? "multi_normal_cholesky_lpdf" : "multi_normal_lpdf";
  if constexpr (Kind == kMnCov)
    stanli::checks::check_positive(function, "Covariance matrix rows", n);
  stanli::checks::check_size_match(function, "Size of random variable", size_y,
                                   "size of location parameter", size_mu);
  stanli::checks::check_size_match(function, "Size of random variable", size_y,
                                   "rows of covariance parameter", n);
  stanli::checks::check_size_match(function, "Size of random variable", size_y,
                                   "columns of covariance parameter", cols);
  throw std::logic_error("multi_normal kernel: a shape that Stan Math accepts");
}

// Returns the shared dimension n when ctx fits a single-vector call, or -1.
inline int64_t mn_single_shape_n(const KernelCtx& ctx) {
  if (ctx.n_in != 3 || ctx.out.len != 1) return -1;
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 2);
  if (layout.is_array(0) || layout.is_array(1)) return -1;
  const int64_t n = layout.width;
  return (ctx.in[0].len == n && ctx.in[1].len == n && ctx.in[2].len == n * n)
             ? n
             : -1;
}

inline void mn_zero_inactive(double* scratch, int64_t n, unsigned mask) {
  if (!(mask & 1u)) std::fill_n(scratch, n, 0.0);
  if (!(mask & 2u)) std::fill_n(scratch + n, n, 0.0);
  if (!(mask & 4u)) std::fill_n(scratch + 2 * n, n * n, 0.0);
}

template <typename HalfVec, typename InvMat>
inline void mn_deposit_cov_partial(double* __restrict scratch, int64_t n,
                                   const HalfVec& half, const InvMat& inverse) {
  double* __restrict p = scratch + 2 * n;
  const double* __restrict h = half.data();
  const double* __restrict inv = inverse.data();
  for (int64_t j = 0; j < n; ++j) {
    const double hj = h[j];
    double* __restrict col = p + j * n;
    const double* __restrict icol = inv + j * n;
    for (int64_t i = 0; i < n; ++i) col[i] = (h[i] * hj - icol[i]) * 0.5;
  }
}

// Cache-blocked symmetry check matching stanli::checks::check_symmetric;
// callers fall through to check_symmetric on false for the exact message.
// Accumulates violations per row so the inner loop can auto-vectorize.
inline bool mn_is_symmetric_fast(const double* a, int64_t n) noexcept {
  constexpr int64_t kBlock = 16;
  const double tol = stanli::checks::kConstraintTolerance;
  for (int64_t mb = 0; mb < n; mb += kBlock) {
    const int64_t m_end = std::min(n, mb + kBlock);
    for (int64_t nb = mb; nb < n; nb += kBlock) {
      const int64_t n_end = std::min(n, nb + kBlock);
      int bad = 0;
      for (int64_t m = mb; m < m_end; ++m) {
        const int64_t n_start = std::max(nb, m + 1);
        for (int64_t j = n_start; j < n_end; ++j)
          bad |= !(std::fabs(a[m + j * n] - a[j + m * n]) <= tol);
      }
      if (bad) [[unlikely]]
        return false;
    }
  }
  return true;
}

// Copies the lower triangle of src into dst and returns the unscaled symmetric
// Frobenius sum of squares (diag + 2 * off_diag).
inline double mn_copy_lower_ssq(double* __restrict dst,
                                const double* __restrict src,
                                int64_t n) noexcept {
  double diag_sq = 0.0, o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;
  for (int64_t j = 0; j < n; ++j) {
    const double* __restrict sc = src + j * n;
    double* __restrict dc = dst + j * n;
    const double dj = sc[j];
    dc[j] = dj;
    diag_sq += dj * dj;
    int64_t i = j + 1;
    for (; i + 4 <= n; i += 4) {
      const double v0 = sc[i], v1 = sc[i + 1], v2 = sc[i + 2], v3 = sc[i + 3];
      dc[i] = v0;
      dc[i + 1] = v1;
      dc[i + 2] = v2;
      dc[i + 3] = v3;
      o0 += v0 * v0;
      o1 += v1 * v1;
      o2 += v2 * v2;
      o3 += v3 * v3;
    }
    for (; i < n; ++i) {
      const double v = sc[i];
      dc[i] = v;
      o0 += v * v;
    }
  }
  return diag_sq + 2.0 * ((o0 + o1) + (o2 + o3));
}

// Cache-blocked copy from lower triangle to strictly upper triangle while
// returning the unscaled symmetric Frobenius sum of squares.
inline double mn_mirror_lower_to_upper_ssq(double* __restrict a,
                                           int64_t n) noexcept {
  constexpr int64_t kBlock = 16;
  double diag_sq = 0.0, o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;
  for (int64_t j = 0; j < n; ++j) {
    const double dj = a[j + j * n];
    diag_sq += dj * dj;
  }
  for (int64_t jb = 0; jb < n; jb += kBlock) {
    const int64_t j_end = std::min(n, jb + kBlock);
    for (int64_t ib = jb; ib < n; ib += kBlock) {
      const int64_t i_end = std::min(n, ib + kBlock);
      for (int64_t j = jb; j < j_end; ++j) {
        const double* src = a + j * n;
        int64_t i = std::max(ib, j + 1);
        for (; i + 4 <= i_end; i += 4) {
          const double v0 = src[i], v1 = src[i + 1], v2 = src[i + 2],
                       v3 = src[i + 3];
          a[j + i * n] = v0;
          a[j + (i + 1) * n] = v1;
          a[j + (i + 2) * n] = v2;
          a[j + (i + 3) * n] = v3;
          o0 += v0 * v0;
          o1 += v1 * v1;
          o2 += v2 * v2;
          o3 += v3 * v3;
        }
        for (; i < i_end; ++i) {
          const double v = src[i];
          a[j + i * n] = v;
          o0 += v * v;
        }
      }
    }
  }
  return diag_sq + 2.0 * ((o0 + o1) + (o2 + o3));
}

// Writes the lower triangle of (L * L^T)^-1 into `inv` (may alias `l`), using
// memset-backed identity initialization rather than elementwise cmeq loops.
inline int mn_spd_inverse_from_chol(int64_t n, const double* l, int64_t ldl,
                                    double* inv, int64_t ldinv, double* work) {
  if (!work) return -1;
#ifdef STANLI_ACCELERATE
  if (n <= 0) return 0;
  for (int64_t i = 0; i < n; ++i)
    if (l[i + i * ldl] == 0.0) return static_cast<int>(i + 1);
#endif
  std::fill_n(work, static_cast<size_t>(n * n), 0.0);
  for (int64_t j = 0; j < n; ++j) work[j + j * n] = 1.0;
#ifdef STANLI_ACCELERATE
  blas::trsm_lower(true, false, n, n, 1.0, l, ldl, work, n);
  blas::syrk_lower_trans(n, n, 1.0, work, n, 0.0, inv, ldinv);
  return 0;
#else
  if (!dense_blas::trsm_lower(true, false, n, n, 1.0, l, ldl, work, n))
    return -1;
  return dense_blas::syrk(true, true, n, n, 1.0, work, n, 0.0, inv, ldinv) ? 0
                                                                           : -1;
#endif
}

// Computes max |A(i,j)| and ||A / max||_F over the lower triangle of a
// symmetric matrix (diag + 2 * off_diag), returning false if max is
// 0/non-finite.
inline bool mn_sym_scaled_norm(const double* __restrict a, int64_t n,
                               double& max_out, double& norm_out) noexcept {
  double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
  for (int64_t j = 0; j < n; ++j) {
    const double* __restrict col = a + j * n;
    int64_t i = j;
    for (; i + 4 <= n; i += 4) {
      m0 = std::max(m0, std::fabs(col[i]));
      m1 = std::max(m1, std::fabs(col[i + 1]));
      m2 = std::max(m2, std::fabs(col[i + 2]));
      m3 = std::max(m3, std::fabs(col[i + 3]));
    }
    for (; i < n; ++i) m0 = std::max(m0, std::fabs(col[i]));
  }
  const double amax = std::max(std::max(m0, m1), std::max(m2, m3));
  if (!(amax > 0.0 && std::isfinite(amax))) return false;
  const double inv = 1.0 / amax;
  const bool mul = std::isfinite(inv);
  double diag_sq = 0.0, o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;
  for (int64_t j = 0; j < n; ++j) {
    const double* __restrict col = a + j * n;
    const double dj = mul ? (col[j] * inv) : (col[j] / amax);
    diag_sq += dj * dj;
    int64_t i = j + 1;
    if (mul) {
      for (; i + 4 <= n; i += 4) {
        const double s0 = col[i] * inv, s1 = col[i + 1] * inv,
                     s2 = col[i + 2] * inv, s3 = col[i + 3] * inv;
        o0 += s0 * s0;
        o1 += s1 * s1;
        o2 += s2 * s2;
        o3 += s3 * s3;
      }
      for (; i < n; ++i) {
        const double s = col[i] * inv;
        o0 += s * s;
      }
    } else {
      for (; i < n; ++i) {
        const double s = col[i] / amax;
        o0 += s * s;
      }
    }
  }
  const double nrm = std::sqrt(diag_sq + 2.0 * ((o0 + o1) + (o2 + o3)));
  if (!std::isfinite(nrm)) return false;
  max_out = amax;
  norm_out = nrm;
  return true;
}

// Returns true if the Frobenius condition number estimate is below cond_limit,
// using single-pass unscaled sums when safely normal and finite and falling
// back to two-pass scaled norms otherwise.
inline bool mn_cond_ok(const double* __restrict sigma,
                       const double* __restrict inv, int64_t n, double s_ssq,
                       double i_ssq) noexcept {
  const double cond_limit =
      1.0 / (1e4 * double(n) * std::numeric_limits<double>::epsilon());
  if (std::isfinite(s_ssq) && s_ssq >= 1e-250 && s_ssq <= 1e250 &&
      std::isfinite(i_ssq) && i_ssq >= 1e-250 && i_ssq <= 1e250) [[likely]] {
    return std::sqrt(s_ssq) * std::sqrt(i_ssq) < cond_limit;
  }
  double smax = 0.0, snorm = 0.0, imax = 0.0, inorm = 0.0;
  const bool ok_norm = mn_sym_scaled_norm(sigma, n, smax, snorm) &&
                       mn_sym_scaled_norm(inv, n, imax, inorm);
  return ok_norm && ((snorm * inorm) * (smax * imax) < cond_limit);
}

template <typename HalfVec>
inline void mn_deposit_vec_partials(double* scratch, int64_t n, unsigned mask,
                                    const HalfVec& half) {
  if (mask & 1u) Eigen::Map<VecD>(scratch, n) = -half;
  if (mask & 2u) Eigen::Map<VecD>(scratch + n, n) = half;
}

inline void mn_throw_not_pd(double last_d) {
  stanli::checks::throw_domain_error(
      "multi_normal_lpdf", "LDLT_Factor of covariance parameter", last_d,
      "is not positive definite.  last conditional variance is ", ".");
}

template <typename LMat>
inline bool mn_check_llt_diag(const LMat& L, const CMapM& sigma, int64_t n,
                              double* out_log_det_half) {
  double log_det_half = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double lii = L(i, i);
    const double aii = sigma(i, i);
    // Reject near-singular pivots where LLT's sqrt rounding (~1e-16) can be
    // amplified past 1e-10, falling back to the LDLT path for exact parity.
    if (!(lii > 0.0 && std::isfinite(lii)) ||
        !(aii > 0.0 && lii * lii > 1e-6 * aii)) {
      return false;
    }
    log_det_half += std::log(lii);
  }
  if (!std::isfinite(log_det_half)) return false;
  *out_log_det_half = log_det_half;
  return true;
}

// Cold LDLT fallback preserving Stan Math's exact error messages and inf/NaN
// classification (a triangular solve turns an infinite y into NaN, while
// inverse * diff matches CmdStan).
[[gnu::cold]] double mn_single_ldlt_fallback(KernelCtx& ctx, int64_t n,
                                             bool propto, unsigned mask,
                                             bool record, const CMapV& y,
                                             const CMapV& mu,
                                             const CMapM& sigma) {
  ScratchMark mark(ctx_scratch(ctx));
  MapM sigma_copy(mark.alloc<double>(static_cast<size_t>(n * n)), n, n);
  sigma_copy = sigma;
  Eigen::LDLT<Eigen::Ref<MatD>> ldlt(sigma_copy);
  if (!(ldlt.info() == Eigen::Success && ldlt.isPositive() &&
        (ldlt.vectorD().array() > 0).all())) {
    mn_throw_not_pd(ldlt.vectorD().tail(1)(0));
  }
  double logp = propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * n;
  if (mask == 0 && propto) {
    if (record) std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);
    return logp;
  }
  const double log_det_half =
      (!propto || (mask & 4u)) ? 0.5 * ldlt.vectorD().array().log().sum() : 0.0;
  Eigen::Map<VecD> diff(mark.alloc<double>(static_cast<size_t>(n)), n);
  Eigen::Map<VecD> half(mark.alloc<double>(static_cast<size_t>(n)), n);
  diff = y - mu;
  half = diff;
  ldlt.solveInPlace(half);
  if (!propto || (mask & 4u)) logp += -log_det_half;
  if (record && (mask & 4u)) {
    MapM inverse(mark.alloc<double>(static_cast<size_t>(n * n)), n, n);
    inverse.setIdentity();
    ldlt.solveInPlace(inverse);
    if (!inverse.allFinite() || !half.allFinite()) [[unlikely]]
      eigen_dgemm_into(half.data(), n, 1, n, inverse.data(), n, false,
                       diff.data(), n, false, 1.0, 0.0);
    mn_zero_inactive(ctx.scratch, n, mask | 4u);
    mn_deposit_cov_partial(ctx.scratch, n, half, inverse);
  } else if (record) {
    mn_zero_inactive(ctx.scratch, n, mask);
  }
  logp += -0.5 * diff.dot(half);
  if (record) mn_deposit_vec_partials(ctx.scratch, n, mask, half);
  return logp;
}

double mn_single_fwd(KernelCtx& ctx, int64_t n) {
  static constexpr const char* function = "multi_normal_lpdf";
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 7u;
  const bool propto = mode.propto;
  const bool record = !values_only(ctx);
  CMapV y(ctx.in[0].data, n), mu(ctx.in[1].data, n);
  CMapM sigma(ctx.in[2].data, n, n);
  stanli::checks::check_positive(function, "Covariance matrix rows",
                                 sigma.rows());
  stanli::checks::check_finite(function, "Location parameter", mu);
  stanli::checks::check_not_nan(function, "Random variable", y);
  if (n > 1 && !mn_is_symmetric_fast(sigma.data(), n)) [[unlikely]]
    stanli::checks::check_symmetric(function, "Covariance matrix", sigma);

  ScratchMark mark(ctx_scratch(ctx));
  MapM L(mark.alloc<double>(static_cast<size_t>(n * n)), n, n);
  // For an active covariance above the dense BLAS threshold, compute the
  // inverse via potrf + mn_spd_inverse_from_chol (dpotri avoided on Accelerate;
  // scratch-backed trsm + syrk on jit_blas) when well-conditioned; otherwise
  // fall through to the LDLT path for Stan Math's exact result and error.
  if ((mask & 4u) && !mode.elementwise && dense_blas::use_mn_cov(n)) {
    const double s_ssq = mn_copy_lower_ssq(L.data(), sigma.data(), n);
    if (dense_blas::potrf_lower(n, L.data(), n) == 0) {
      double log_det = 0.0;
      for (int64_t i = 0; i < n; ++i) log_det += std::log(L(i, i));
      log_det *= 2.0;
      double* work = nullptr;
      if constexpr (dense_blas::kSpdInverseNeedsWork)
        work = mark.alloc<double>(static_cast<size_t>(n * n));
      if (mn_spd_inverse_from_chol(n, L.data(), n, L.data(), n, work) == 0) {
        const double i_ssq = mn_mirror_lower_to_upper_ssq(L.data(), n);
        if (mn_cond_ok(sigma.data(), L.data(), n, s_ssq, i_ssq) &&
            std::isfinite(log_det)) {
          double logp = propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * n;
          Eigen::Map<VecD> diff(mark.alloc<double>(static_cast<size_t>(n)), n);
          diff = y - mu;
          Eigen::Map<VecD> half(mark.alloc<double>(static_cast<size_t>(n)), n);
          if (!dense_blas::gemv(false, n, n, 1.0, L.data(), n, diff.data(), 0.0,
                                half.data())) {
            eigen_dgemm_into(half.data(), n, 1, n, L.data(), n, false,
                             diff.data(), n, false, 1.0, 0.0);
          }
          logp += -0.5 * log_det - 0.5 * diff.dot(half);
          if (record) {
            mn_zero_inactive(ctx.scratch, n, mask | 4u);
            mn_deposit_cov_partial(ctx.scratch, n, half, L);
            mn_deposit_vec_partials(ctx.scratch, n, mask, half);
          }
          return logp;
        }
      }
    }
    return mn_single_ldlt_fallback(ctx, n, propto, mask, record, y, mu, sigma);
  }
  for (int64_t j = 0; j < n; ++j)
    std::memcpy(L.data() + j * n + j, sigma.data() + j * n + j,
                static_cast<size_t>(n - j) * sizeof(double));

  // Unified zero-heap Cholesky path (dense_blas::portable::potrf_lower +
  // portable::trsm) for all remaining sizes. Fall back to LDLT on failure,
  // numerical rank deficiency, or non-finite outputs.
  double log_det_half = 0.0;
  if (dense_blas::portable::potrf_lower(n, L.data(), n) == 0 &&
      mn_check_llt_diag(L, sigma, n, &log_det_half)) {
    if (mask == 0 && propto) {
      if (record) std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);
      return 0.0;
    }
    Eigen::Map<VecD> diff(mark.alloc<double>(static_cast<size_t>(n)), n);
    Eigen::Map<VecD> half(mark.alloc<double>(static_cast<size_t>(n)), n);
    diff = y - mu;
    half = diff;
    dense_blas::portable::trsm(true, true, false, false, n, 1, 1.0, L.data(), n,
                               half.data(), n);
    dense_blas::portable::trsm(true, true, true, false, n, 1, 1.0, L.data(), n,
                               half.data(), n);
    double logp = propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * n;
    if (!propto || (mask & 4u)) logp += -log_det_half;
    if (record && (mask & 4u)) {
      MapM inverse(mark.alloc<double>(static_cast<size_t>(n * n)), n, n);
      inverse.setIdentity();
      dense_blas::portable::trsm(true, true, false, false, n, n, 1.0, L.data(),
                                 n, inverse.data(), n);
      dense_blas::portable::trsm(true, true, true, false, n, n, 1.0, L.data(),
                                 n, inverse.data(), n);
      if (inverse.allFinite() && half.allFinite()) {
        mn_zero_inactive(ctx.scratch, n, mask | 4u);
        mn_deposit_cov_partial(ctx.scratch, n, half, inverse);
        logp += -0.5 * diff.dot(half);
        mn_deposit_vec_partials(ctx.scratch, n, mask, half);
        return logp;
      }
    } else if (half.allFinite()) {
      if (record) mn_zero_inactive(ctx.scratch, n, mask);
      logp += -0.5 * diff.dot(half);
      if (record) mn_deposit_vec_partials(ctx.scratch, n, mask, half);
      return logp;
    }
  }
  return mn_single_ldlt_fallback(ctx, n, propto, mask, record, y, mu, sigma);
}

void mn_fwd(KernelCtx& ctx) {
  const int64_t n = mn_single_shape_n(ctx);
  if (n < 0) mn_shape_error<kMnCov>(ctx);
  ctx.out.data[0] = mn_single_fwd(ctx, n);
}
void mn_bwd(KernelCtx& ctx) { tail_density_bwd<3>(ctx); }

// The single-vector overload of Stan Math's multi_normal_cholesky_lpdf
// (prim/prob/multi_normal_cholesky_lpdf.hpp) computes double partials and
// hands them to a partials_propagator, whose reverse sweep multiplies the
// output adjoint in once per operand. mnc_direct_fwd transcribes that
// overload for every activity mask and stores the partials in scratch with
// tail_density_fwd's layout, for tail_density_bwd to contract with the
// output's adjoint.
//
// The pinned single-vector Stan Math overload intentionally does not call
// check_cholesky_factor; changing its observable domain here would make the
// native and fallback paths disagree.

// Stan Math's arithmetic for an active L, through the explicit inverse of L.
// mnc_direct_fwd's solves round differently and no worse, but where L has a
// zero, infinite or NaN entry the two give different infinities and NaNs.
// This runs only when the solves give a non-finite result, so that those
// are Stan Math's.
[[gnu::cold]] double mnc_inverse_fwd(KernelCtx& ctx, int64_t n, bool propto,
                                     unsigned mask, bool record) {
  CMapV y(ctx.in[0].data, n), mu(ctx.in[1].data, n);
  CMapM L(ctx.in[2].data, n, n);
  double logp = 0.0;
  if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
  const VecD y_minus_mu = y - mu;
  const MatD inv_L = stan::math::mdivide_left_tri<Eigen::Lower>(L);
  const Eigen::RowVectorXd half =
      (inv_L.triangularView<Eigen::Lower>() * y_minus_mu).transpose();
  logp += stan::math::sum(stan::math::log(inv_L.diagonal()));
  logp -= 0.5 * stan::math::sum(stan::math::dot_self(half));
  if (record) {
    std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);
    const VecD scaled_diff =
        (half * inv_L.triangularView<Eigen::Lower>()).transpose();
    if (mask & 1u) Eigen::Map<VecD>(ctx.scratch, n) -= scaled_diff;
    if (mask & 2u) Eigen::Map<VecD>(ctx.scratch + n, n) += scaled_diff;
    MapM(ctx.scratch + 2 * n, n, n) += scaled_diff * half - inv_L.transpose();
  }
  return logp;
}

// The overload's arithmetic, with its temporaries in the scratch arena so
// that no size allocates. The value takes two triangular solves whatever
// the activity of L, and only L's partial forms the explicit inverse. The
// partials start at zero and are updated with -= and +=, as the
// propagator's are. scaled_diff feeds only the partials, so a value-only
// call skips it.
template <int N>
inline bool mnc_fwd_small(const double* __restrict y,
                          const double* __restrict mu,
                          const double* __restrict l, unsigned mask,
                          bool propto, bool record, double* __restrict scratch,
                          double* out_logp) noexcept {
  double L[N][N];
  double h[N];
  for (int c = 0; c < N; ++c)
    for (int r = c; r < N; ++r) L[r][c] = l[r + c * N];
  for (int i = 0; i < N; ++i) {
    if (!std::isfinite(L[i][i]) || L[i][i] < 1e-300) return false;
    h[i] = y[i] - mu[i];
  }
  for (int r = 0; r < N; ++r) {
    double acc = h[r];
    for (int c = 0; c < r; ++c) acc -= L[r][c] * h[c];
    h[r] = acc / L[r][r];
  }
  double quad = 0.0;
  for (int i = 0; i < N; ++i) quad += h[i] * h[i];
  double logp = propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * N;
  if (!propto || (mask & 4u)) {
    double log_det = 0.0;
    for (int i = 0; i < N; ++i) log_det += block_math::log_scalar(L[i][i]);
    logp -= log_det;
  }
  logp += -0.5 * quad;
  if ((mask & 4u) && !std::isfinite(logp)) return false;
  if (record) {
    double s[N];
    for (int i = 0; i < N; ++i) s[i] = h[i];
    for (int r = N - 1; r >= 0; --r) {
      double acc = s[r];
      for (int c = r + 1; c < N; ++c) acc -= L[c][r] * s[c];
      s[r] = acc / L[r][r];
    }
    if (mask & 4u) {
      double invL[N][N]{};
      for (int c = 0; c < N; ++c) {
        invL[c][c] = 1.0 / L[c][c];
        for (int r = c + 1; r < N; ++r) {
          double acc = 0.0;
          for (int p = c; p < r; ++p) acc += L[r][p] * invL[p][c];
          invL[r][c] = (-acc) / L[r][r];
        }
      }
      double pbuf[N * N];
      for (int c = 0; c < N; ++c)
        for (int r = 0; r < N; ++r) {
          const double pv = s[r] * h[c] - invL[c][r];
          if (!std::isfinite(pv)) return false;
          pbuf[r + c * N] = pv;
        }
      for (int i = 0; i < N; ++i)
        if (!std::isfinite(s[i])) return false;
      std::copy_n(pbuf, N * N, scratch + 2 * N);
    } else {
      std::fill_n(scratch + 2 * N, N * N, 0.0);
    }
    for (int i = 0; i < N; ++i) {
      scratch[i] = (mask & 1u) ? -s[i] : 0.0;
      scratch[N + i] = (mask & 2u) ? s[i] : 0.0;
    }
  }
  *out_logp = logp;
  return true;
}

double mnc_direct_fwd(KernelCtx& ctx, int64_t n) {
  static constexpr const char* function = "multi_normal_cholesky_lpdf";
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 7u;
  const bool propto = mode.propto;
  const bool record = !values_only(ctx);
  CMapV y(ctx.in[0].data, n), mu(ctx.in[1].data, n);
  CMapM L(ctx.in[2].data, n, n);
  stanli::checks::check_finite(function, "Location parameter", mu);
  stanli::checks::check_not_nan(function, "Random variable", y);
  if (n == 0) return 0.0;

  double logp(0.0);
  if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
  // include_summand<propto, T_y, T_loc, T_covar_elem>.
  if (propto && mask == 0) return logp;

  if (propto && !mode.elementwise && mask == 0x4u &&
      dense_blas::use_tri_inverse(n)) {
    ScratchMark mark(ctx_scratch(ctx));
    const size_t ns = static_cast<size_t>(n);
    double* hp = mark.alloc<double>(ns);
    for (int64_t i = 0; i < n; ++i) hp[i] = y.data()[i] - mu.data()[i];
    MapM inv_L(mark.alloc<double>(ns * ns), n, n);
    inv_L.triangularView<Eigen::Lower>() = L.triangularView<Eigen::Lower>();
    // A zero on the diagonal: keep Stan Math's infinities and NaNs.
    if (dense_blas::trtri_lower(n, inv_L.data(), n) != 0)
      inv_L = stan::math::mdivide_left_tri<Eigen::Lower>(L);
    dense_blas::trmv_lower(false, n, inv_L.data(), n, hp);
    const double* inv_Lp = inv_L.data();
    logp += inv_L.diagonal().array().log().sum();
    if (record) {
      std::fill_n(ctx.scratch, 2 * n, 0.0);
      double* sp = mark.alloc<double>(ns);
      std::copy_n(hp, n, sp);
      dense_blas::trmv_lower(true, n, inv_Lp, n, sp);
      // Single-pass partial = s * h' - inv_L' (inv_L is lower-triangular, so
      // inv_L^T is non-zero only for i <= j).
      double* p = ctx.scratch + 2 * n;
      for (int64_t j = 0; j < n; ++j) {
        const double hj = hp[j];
        double* col = p + j * n;
        for (int64_t i = 0; i <= j; ++i)
          col[i] = sp[i] * hj - inv_Lp[i * n + j];
        for (int64_t i = j + 1; i < n; ++i) col[i] = sp[i] * hj;
      }
    }
    logp -= 0.5 * Eigen::Map<const VecD>(hp, n).squaredNorm();
    return logp;
  }

  // Register-resident unrolled multi_normal_cholesky fast path for n <= 4.
  if (n >= 1 && n <= 4) {
    double small_logp = 0.0;
    const double* yp = ctx.in[0].data;
    const double* mp = ctx.in[1].data;
    const double* lp = ctx.in[2].data;
    bool ok = false;
    switch (n) {
      case 1:
        ok = mnc_fwd_small<1>(yp, mp, lp, mask, propto, record, ctx.scratch,
                              &small_logp);
        break;
      case 2:
        ok = mnc_fwd_small<2>(yp, mp, lp, mask, propto, record, ctx.scratch,
                              &small_logp);
        break;
      case 3:
        ok = mnc_fwd_small<3>(yp, mp, lp, mask, propto, record, ctx.scratch,
                              &small_logp);
        break;
      case 4:
        ok = mnc_fwd_small<4>(yp, mp, lp, mask, propto, record, ctx.scratch,
                              &small_logp);
        break;
      default:
        break;
    }
    if (ok) return small_logp;
  }

  ScratchMark mark(ctx_scratch(ctx));
  // Route all triangular solves through dense_blas::portable::trsm (zero
  // heap allocation, exact IEEE 0/0 -> NaN via veclift::blas::unblocked::trsm,
  // and no BLAS calls outside the tri_inverse_min_n fast path above).
  const double* Lp = L.data();
  Eigen::Map<MatD> half(mark.alloc<double>(static_cast<size_t>(n)), n, 1);
  double* hp = half.data();
  for (int64_t i = 0; i < n; ++i) hp[i] = y.data()[i] - mu.data()[i];
  dense_blas::portable::trsm(true, true, false, false, n, 1, 1.0, Lp, n, hp, n);
  if (!propto || (mask & 4u)) {
    double sum_log_diag = 0.0;
    for (int64_t i = 0; i < n; ++i) sum_log_diag += std::log(Lp[i * n + i]);
    logp -= sum_log_diag;
  }
  double sq = 0.0;
  for (int64_t i = 0; i < n; ++i) sq += hp[i] * hp[i];
  logp -= 0.5 * sq;
  if ((mask & 4u) && !std::isfinite(logp))
    return mnc_inverse_fwd(ctx, n, propto, mask, record);
  if (!record) return logp;

  Eigen::Map<MatD> scaled_diff(mark.alloc<double>(static_cast<size_t>(n)), n,
                               1);
  double* sp = scaled_diff.data();
  std::copy_n(hp, n, sp);
  dense_blas::portable::trsm(true, true, true, false, n, 1, 1.0, Lp, n, sp, n);
  if (mask & 1u) {
    for (int64_t i = 0; i < n; ++i) ctx.scratch[i] = -sp[i];
  } else {
    std::fill_n(ctx.scratch, n, 0.0);
  }
  if (mask & 2u) {
    for (int64_t i = 0; i < n; ++i) ctx.scratch[n + i] = sp[i];
  } else {
    std::fill_n(ctx.scratch + n, n, 0.0);
  }
  if (mask & 4u) {
    Eigen::Map<MatD> inv_L(mark.alloc<double>(static_cast<size_t>(n * n)), n,
                           n);
    inv_L.setIdentity();
    dense_blas::portable::trsm(true, true, false, false, n, n, 1.0, Lp, n,
                               inv_L.data(), n);
    // Single-pass partial = s * h' - inv_L' (inv_L is lower-triangular, so
    // inv_L^T is non-zero only for i <= j). No prior zero-fill of p needed.
    const double* inv_Lp = inv_L.data();
    double* p = ctx.scratch + 2 * n;
    for (int64_t j = 0; j < n; ++j) {
      const double hj = hp[j];
      double* col = p + j * n;
      for (int64_t i = 0; i <= j; ++i) col[i] = sp[i] * hj - inv_Lp[i * n + j];
      for (int64_t i = j + 1; i < n; ++i) col[i] = sp[i] * hj;
    }
    MapM partial(p, n, n);
    if (!partial.allFinite() || !scaled_diff.allFinite())
      return mnc_inverse_fwd(ctx, n, propto, mask, record);
  } else {
    std::fill_n(ctx.scratch + 2 * n, n * n, 0.0);
  }
  return logp;
}

void mnc_fwd(KernelCtx& ctx) {
  const int64_t n = mn_single_shape_n(ctx);
  if (n < 0) mn_shape_error<kMnChol>(ctx);
  ctx.out.data[0] = mnc_direct_fwd(ctx, n);
}

}  // namespace

void register_matrix_mvn_kernels() {
  register_kernel(OP_MULTI_NORMAL_CHOL_LPDF,
                  Kernel{mnc_fwd, tail_density_bwd<3>, tail_density_scratch<3>,
                         nullptr, backward_reads_none});
  register_kernel(OP_MULTI_NORMAL_LPDF,
                  Kernel{mn_fwd, mn_bwd, tail_density_scratch<3>, nullptr,
                         backward_reads_none});
}

}  // namespace stanli
