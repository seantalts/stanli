// multi_normal_lpdf and multi_normal_cholesky_lpdf, split from
// matrix_fns.cpp; see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stanli/jit_small_linalg.hpp>
#include <stanli/math_checks.hpp>
#include <stan/math/prim/fun/LDLT_factor.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>
#include <stan/math/prim/fun/mdivide_right_tri.hpp>
#include <stan/math/prim/fun/sum.hpp>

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

bool mn_single_shape(const KernelCtx& ctx) {
  if (ctx.n_in != 3 || ctx.out.len != 1) return false;
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 2);
  if (layout.is_array(0) || layout.is_array(1)) return false;
  const int64_t n = layout.width;
  return ctx.in[0].len == n && ctx.in[1].len == n && ctx.in[2].len == n * n;
}

inline void mn_zero_inactive(double* scratch, int64_t n, unsigned mask) {
  if (!(mask & 1u)) std::fill_n(scratch, n, 0.0);
  if (!(mask & 2u)) std::fill_n(scratch + n, n, 0.0);
  if (!(mask & 4u)) std::fill_n(scratch + 2 * n, n * n, 0.0);
}

template <typename HalfVec, typename InvMat>
inline void mn_deposit_cov_partial(double* scratch, int64_t n,
                                   const HalfVec& half, const InvMat& inverse) {
  MapM partial(scratch + 2 * n, n, n);
  partial.noalias() = half * half.transpose();
  partial -= inverse;
  partial *= 0.5;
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
    if (!(lii > 0.0 && std::isfinite(lii)) ||
        !(aii > 0.0 && lii * lii > 1e-12 * aii)) {
      return false;
    }
    log_det_half += std::log(lii);
  }
  if (!std::isfinite(log_det_half)) return false;
  *out_log_det_half = log_det_half;
  return true;
}

// Shared forward + partial epilogue for all four solve-based multi_normal_lpdf
// paths (stack LDLT/LLT and scratch LDLT/LLT).
template <bool IsLdlt, typename Solver, typename VecT, typename InvT>
double mn_finish_solve(KernelCtx& ctx, int64_t n, bool propto, unsigned mask,
                       bool record, const CMapV& y, const CMapV& mu,
                       const Solver& solver, double log_det_half, VecT& diff,
                       VecT& half, InvT&& make_inverse, bool* ok) {
  double logp = propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * n;
  if (mask == 0 && propto) {
    if (record) std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);
    if (ok) *ok = true;
    return logp;
  }
  diff = y - mu;
  half = diff;
  solver.solveInPlace(half);
  if (!propto || (mask & 4u)) logp += -log_det_half;
  if (record && (mask & 4u)) {
    auto inverse = make_inverse();
    inverse.setIdentity();
    solver.solveInPlace(inverse);
    if (!inverse.allFinite() || !half.allFinite()) [[unlikely]] {
      if constexpr (IsLdlt) {
        // An inverse or solution that is not finite: take Stan Math's product
        // with the inverse so value and partials match CmdStan's inf/NaN
        // classification (a solve turns an infinite y into NaN).
        half.noalias() = inverse * diff;
      } else {
        *ok = false;
        return 0.0;
      }
    }
    mn_zero_inactive(ctx.scratch, n, mask | 4u);
    mn_deposit_cov_partial(ctx.scratch, n, half, inverse);
  } else {
    if constexpr (!IsLdlt) {
      if (!half.allFinite()) [[unlikely]] {
        *ok = false;
        return 0.0;
      }
    }
    if (record) mn_zero_inactive(ctx.scratch, n, mask);
  }
  logp += -0.5 * diff.dot(half);
  if (record) mn_deposit_vec_partials(ctx.scratch, n, mask, half);
  if (ok) *ok = true;
  return logp;
}

template <int MaxN>
double mn_single_fwd_stack(KernelCtx& ctx, int64_t n, bool propto,
                           unsigned mask, bool record) {
  using SMat =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, MaxN, MaxN>;
  using SVec = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, MaxN, 1>;
  CMapV y(ctx.in[0].data, n), mu(ctx.in[1].data, n);
  CMapM sigma(ctx.in[2].data, n, n);
  Eigen::LDLT<SMat> ldlt(sigma);
  if (!(ldlt.info() == Eigen::Success && ldlt.isPositive() &&
        (ldlt.vectorD().array() > 0).all())) {
    mn_throw_not_pd(ldlt.vectorD().tail(1)(0));
  }
  const double log_det_half =
      (!propto || (mask & 4u)) ? 0.5 * ldlt.vectorD().array().log().sum() : 0.0;
  SVec diff(n), half(n);
  return mn_finish_solve<true>(
      ctx, n, propto, mask, record, y, mu, ldlt, log_det_half, diff, half,
      [n]() { return SMat(n, n); }, nullptr);
}

template <int MaxN>
double mn_single_fwd_llt_stack(KernelCtx& ctx, int64_t n, bool propto,
                               unsigned mask, bool record, bool* ok) {
  using SMat =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, MaxN, MaxN>;
  using SVec = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, MaxN, 1>;
  CMapV y(ctx.in[0].data, n), mu(ctx.in[1].data, n);
  CMapM sigma(ctx.in[2].data, n, n);
  SMat sigma_copy = sigma;
  Eigen::LLT<SMat> llt(sigma_copy);
  double log_det_half = 0.0;
  if (llt.info() != Eigen::Success ||
      !mn_check_llt_diag(llt.matrixL(), sigma, n, &log_det_half)) {
    *ok = false;
    return 0.0;
  }
  SVec diff(n), half(n);
  return mn_finish_solve<false>(
      ctx, n, propto, mask, record, y, mu, llt, log_det_half, diff, half,
      [n]() { return SMat(n, n); }, ok);
}

double mn_single_fwd(KernelCtx& ctx) {
  static constexpr const char* function = "multi_normal_lpdf";
  const int64_t n = vectorized_layout(ctx.idata, ctx.n_idata, 2).width;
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
  stanli::checks::check_symmetric(function, "Covariance matrix", sigma);
  if (n <= 4) return mn_single_fwd_stack<4>(ctx, n, propto, mask, record);
  if (n <= 8) return mn_single_fwd_stack<8>(ctx, n, propto, mask, record);
  if (n <= 12) {
    bool llt_ok = false;
    const double lp =
        mn_single_fwd_llt_stack<12>(ctx, n, propto, mask, record, &llt_ok);
    if (llt_ok) return lp;
    return mn_single_fwd_stack<12>(ctx, n, propto, mask, record);
  }
  // For an active covariance above the dense BLAS threshold, compute the
  // inverse via potrf + spd_inverse_from_chol (dpotri on Accelerate,
  // scratch-backed trsm + syrk on jit_blas) when the matrix is well-conditioned
  // enough that Stan Math's LDLT check would also accept it; otherwise fall
  // through to the LDLT path for Stan Math's exact result and error message.
  if ((mask & 4u) && !mode.elementwise && dense_blas::use_mn_cov(n)) {
    ScratchMark mark(ctx_scratch(ctx));
    MapM inverse(mark.alloc<double>(static_cast<size_t>(n * n)), n, n);
    inverse.setZero();
    inverse.triangularView<Eigen::Lower>() =
        sigma.triangularView<Eigen::Lower>();
    if (dense_blas::potrf_lower(n, inverse.data(), n) == 0) {
      double log_det = 0.0;
      for (int64_t i = 0; i < n; ++i) log_det += std::log(inverse(i, i));
      log_det *= 2.0;
      double* work = nullptr;
      if constexpr (dense_blas::kSpdInverseNeedsWork)
        work = mark.alloc<double>(static_cast<size_t>(n * n));
      if (dense_blas::spd_inverse_from_chol(n, inverse.data(), n,
                                            inverse.data(), n, work) == 0) {
        inverse.triangularView<Eigen::StrictlyUpper>() = inverse.transpose();
        const double smax = sigma.cwiseAbs().maxCoeff();
        const double imax = inverse.cwiseAbs().maxCoeff();
        const double cond =
            (smax > 0.0 && imax > 0.0 && std::isfinite(smax) &&
             std::isfinite(imax))
                ? ((sigma / smax).norm() * (inverse / imax).norm()) *
                      (smax * imax)
                : std::numeric_limits<double>::infinity();
        const double cond_limit =
            1.0 / (1e4 * double(n) * std::numeric_limits<double>::epsilon());
        if (cond < cond_limit && std::isfinite(log_det)) {
          double logp = propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * n;
          Eigen::Map<VecD> diff(mark.alloc<double>(static_cast<size_t>(n)), n);
          diff = y - mu;
          Eigen::Map<VecD> half(mark.alloc<double>(static_cast<size_t>(n)), n);
          if (!dense_blas::gemv(false, n, n, 1.0, inverse.data(), n,
                                diff.data(), 0.0, half.data())) {
            half.noalias() = inverse * diff;
          }
          logp += -0.5 * log_det - 0.5 * diff.dot(half);
          if (record) {
            mn_zero_inactive(ctx.scratch, n, mask | 4u);
            mn_deposit_cov_partial(ctx.scratch, n, half, inverse);
            mn_deposit_vec_partials(ctx.scratch, n, mask, half);
          }
          return logp;
        }
      }
    }
  }
  ScratchMark mark(ctx_scratch(ctx));
  MapM sigma_copy(mark.alloc<double>(static_cast<size_t>(n * n)), n, n);
  sigma_copy = sigma;
  auto make_scratch_inv = [&]() {
    return MapM(mark.alloc<double>(static_cast<size_t>(n * n)), n, n);
  };
  // Eigen::LLT<Eigen::Ref<MatD>> stores only the Ref (zero heap allocation),
  // unlike Eigen::LDLT<Eigen::Ref<MatD>> which allocates m_transpositions and
  // m_temporary. Fall back to LDLT on failure, numerical rank deficiency, or
  // non-finite outputs to match Stan Math's exact error messages and handling.
  {
    Eigen::LLT<Eigen::Ref<MatD>> llt(sigma_copy);
    double log_det_half = 0.0;
    if (llt.info() == Eigen::Success &&
        mn_check_llt_diag(sigma_copy, sigma, n, &log_det_half)) {
      ScratchMark smark(ctx_scratch(ctx));
      Eigen::Map<VecD> diff(smark.alloc<double>(static_cast<size_t>(n)), n);
      Eigen::Map<VecD> half(smark.alloc<double>(static_cast<size_t>(n)), n);
      bool llt_ok = false;
      const double lp = mn_finish_solve<false>(
          ctx, n, propto, mask, record, y, mu, llt, log_det_half, diff, half,
          [&]() {
            return MapM(smark.alloc<double>(static_cast<size_t>(n * n)), n, n);
          },
          &llt_ok);
      if (llt_ok) return lp;
    }
  }
  sigma_copy = sigma;
  Eigen::LDLT<Eigen::Ref<MatD>> ldlt(sigma_copy);
  if (!(ldlt.info() == Eigen::Success && ldlt.isPositive() &&
        (ldlt.vectorD().array() > 0).all())) {
    mn_throw_not_pd(ldlt.vectorD().tail(1)(0));
  }
  const double log_det_half =
      (!propto || (mask & 4u)) ? 0.5 * ldlt.vectorD().array().log().sum() : 0.0;
  Eigen::Map<VecD> diff(mark.alloc<double>(static_cast<size_t>(n)), n);
  Eigen::Map<VecD> half(mark.alloc<double>(static_cast<size_t>(n)), n);
  return mn_finish_solve<true>(ctx, n, propto, mask, record, y, mu, ldlt,
                               log_det_half, diff, half, make_scratch_inv,
                               nullptr);
}

void mn_fwd(KernelCtx& ctx) {
  if (!mn_single_shape(ctx)) mn_shape_error<kMnCov>(ctx);
  ctx.out.data[0] = mn_single_fwd(ctx);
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
// The pinned single-vector Stan Math overload's checks. That overload
// intentionally does not call check_cholesky_factor; changing its observable
// domain here would make the native and fallback paths disagree.
void mnc_checks(const CMapV& y, const CMapV& mu, const CMapM& L) {
  static constexpr const char* function = "multi_normal_cholesky_lpdf";
  stanli::checks::check_size_match(function, "Size of random variable",
                                   y.size(), "size of location parameter",
                                   mu.size());
  stanli::checks::check_size_match(function, "Size of random variable",
                                   y.size(), "rows of covariance parameter",
                                   L.rows());
  stanli::checks::check_size_match(function, "Size of random variable",
                                   y.size(), "columns of covariance parameter",
                                   L.cols());
  stanli::checks::check_finite(function, "Location parameter", mu);
  stanli::checks::check_not_nan(function, "Random variable", y);
}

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

// Triangular solves of order n <= kSmallTriSolve in plain loops: x = L \ x
// and x = L' \ x, for L lower triangular (n x n, column-major) and x with m
// columns. They are Eigen's triangular_solve_matrix for one panel
// (trsmKernelL), which a solve of this order is on arm64: each multiplies by
// the reciprocal of the pivot and never skips a zero entry, so 0 / 0 gives
// NaN, and each rounds as Eigen does. At these orders Eigen's blocking and
// packing cost more than the arithmetic.
constexpr int64_t kSmallTriSolve = 8;
void lower_solve_small(const double* L, int64_t n, double* x, int64_t m) {
  for (int64_t i = 0; i < n; ++i) {
    const double a = 1.0 / L[i + i * n];
    for (int64_t j = 0; j < m; ++j) {
      double* xj = x + j * n;
      const double b = (xj[i] *= a);
      for (int64_t r = i + 1; r < n; ++r) xj[r] -= b * L[r + i * n];
    }
  }
}
// L' is upper triangular and row-major, so Eigen's kernel forms each entry
// from a dot product with the entries already solved.
void lower_transpose_solve_small(const double* L, int64_t n, double* x,
                                 int64_t m) {
  for (int64_t i = n; i-- > 0;) {
    const double a = 1.0 / L[i + i * n];
    for (int64_t j = 0; j < m; ++j) {
      double* xj = x + j * n;
      double b = 0;
      for (int64_t r = i + 1; r < n; ++r) b += L[r + i * n] * xj[r];
      xj[i] = (xj[i] - b) * a;
    }
  }
}

// The overload's arithmetic, with its temporaries in the scratch arena so
// that no size allocates. The value takes two triangular solves whatever
// the activity of L, and only L's partial forms the explicit inverse. The
// partials start at zero and are updated with -= and +=, as the
// propagator's are. scaled_diff feeds only the partials, so a value-only
// call skips it.
double mnc_direct_fwd(KernelCtx& ctx) {
  const int64_t n = vectorized_layout(ctx.idata, ctx.n_idata, 2).width;
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 7u;
  const bool propto = mode.propto;
  const bool record = !values_only(ctx);
  CMapV y(ctx.in[0].data, n), mu(ctx.in[1].data, n);
  CMapM L(ctx.in[2].data, n, n);
  mnc_checks(y, mu, L);
  if (n == 0) return 0.0;

  double logp(0.0);
  if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
  // include_summand<propto, T_y, T_loc, T_covar_elem>.
  if (propto && mask == 0) return logp;

  if (propto && !mode.elementwise && mask == 0x4u &&
      dense_blas::use_tri_inverse(n)) {
    VecD y_minus_mu = y - mu;
    MatD inv_L = MatD::Zero(n, n);
    inv_L.triangularView<Eigen::Lower>() = L.triangularView<Eigen::Lower>();
    // A zero on the diagonal: keep Stan Math's infinities and NaNs.
    if (dense_blas::trtri_lower(n, inv_L.data(), n) != 0)
      inv_L = stan::math::mdivide_left_tri<Eigen::Lower>(L);
    VecD half_v = y_minus_mu;
    dense_blas::trmv_lower(false, n, inv_L.data(), n, half_v.data());
    logp += stan::math::sum(stan::math::log(inv_L.diagonal()));
    if (record) {
      std::fill_n(ctx.scratch, 2 * n, 0.0);
      VecD scaled_diff_v = half_v;
      dense_blas::trmv_lower(true, n, inv_L.data(), n, scaled_diff_v.data());
      MapM partial(ctx.scratch + 2 * n, n, n);
      partial.noalias() = scaled_diff_v * half_v.transpose();
      partial -= inv_L.transpose();
    }
    logp -= 0.5 * stan::math::sum(stan::math::dot_self(half_v));
    return logp;
  }

#if defined(STANLI_HAS_JIT_SMALL_LINALG)
  // Register-resident unrolled veclift multi_normal_cholesky covers n <= 4;
  // n = 5..16 already runs zero-heap lower_solve_small on the scratch arena
  // and beats veclift's generic scalar mnc_fwd_gen loop on x86-64.
  if (n >= 1 && n <= 4) {
    double logp = 0.0;
    if (jit_small_linalg::mnc_fwd(n, ctx.in[0].data, ctx.in[1].data,
                                  ctx.in[2].data, mask, propto, record,
                                  ctx.scratch, &logp) == 0) {
      return logp;
    }
  }
#endif

  ScratchMark mark(ctx_scratch(ctx));
  const auto lower = L.triangularView<Eigen::Lower>();
  // Both solves take a one-column matrix, as Stan Math's mdivide_left_tri
  // and mdivide_right_tri do. Eigen's triangular solve of a vector skips a
  // zero entry, which turns 0 / 0 into 0: with L = [0] and y = mu, Stan
  // Math's value is NaN.
  const bool small = n <= kSmallTriSolve;
  Eigen::Map<MatD> half(mark.alloc<double>(static_cast<size_t>(n)), n, 1);
  half = y - mu;
  if (small)
    lower_solve_small(L.data(), n, half.data(), 1);
  else
    lower.solveInPlace(half);
  if (!propto || (mask & 4u))
    logp -= stan::math::sum(stan::math::log(L.diagonal()));
  logp -= 0.5 * half.squaredNorm();
  if ((mask & 4u) && !std::isfinite(logp))
    return mnc_inverse_fwd(ctx, n, propto, mask, record);
  if (!record) return logp;

  std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);
  Eigen::Map<MatD> scaled_diff(mark.alloc<double>(static_cast<size_t>(n)), n,
                               1);
  scaled_diff = half;
  if (small)
    lower_transpose_solve_small(L.data(), n, scaled_diff.data(), 1);
  else
    lower.transpose().solveInPlace(scaled_diff);
  if (mask & 1u) Eigen::Map<VecD>(ctx.scratch, n) -= scaled_diff.col(0);
  if (mask & 2u) Eigen::Map<VecD>(ctx.scratch + n, n) += scaled_diff.col(0);
  if (mask & 4u) {
    Eigen::Map<MatD> inv_L(mark.alloc<double>(static_cast<size_t>(n * n)), n,
                           n);
    inv_L.setIdentity();
    if (small)
      lower_solve_small(L.data(), n, inv_L.data(), n);
    else if (dense_blas::use_solve(n) &&
             dense_blas::trsm_lower(true, false, n, n, 1.0, L.data(), n,
                                    inv_L.data(), n)) {
      // Solved via dense BLAS.
    } else
      lower.solveInPlace(inv_L);
    // partial starts at zero, so this is partial += s h' - inv_L', without
    // the heap temporary that Eigen gives the product inside that sum.
    MapM partial(ctx.scratch + 2 * n, n, n);
    partial.noalias() += scaled_diff * half.transpose();
    partial -= inv_L.transpose();
    if (!partial.allFinite() || !scaled_diff.allFinite())
      return mnc_inverse_fwd(ctx, n, propto, mask, record);
  }
  return logp;
}

void mnc_fwd(KernelCtx& ctx) {
  if (!mn_single_shape(ctx)) mn_shape_error<kMnChol>(ctx);
  ctx.out.data[0] = mnc_direct_fwd(ctx);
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
