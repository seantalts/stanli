// multi_normal_lpdf and multi_normal_cholesky_lpdf, split from
// matrix_fns.cpp; see matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stan/math/prim/fun/LDLT_factor.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log_determinant_ldlt.hpp>
#include <stan/math/prim/fun/mdivide_left_ldlt.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>
#include <stan/math/prim/fun/mdivide_right_tri.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/prob/multi_normal_cholesky_lpdf.hpp>
#include <stan/math/prim/prob/multi_normal_lpdf.hpp>
#include <stan/math/rev/fun/LDLT_factor.hpp>
#include <stan/math/rev/fun/dot_product.hpp>
#include <stan/math/rev/fun/dot_self.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/log_determinant_ldlt.hpp>
#include <stan/math/rev/fun/mdivide_left_ldlt.hpp>
#include <stan/math/rev/fun/mdivide_left_tri.hpp>
#include <stan/math/rev/fun/sum.hpp>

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
  CMapV y(ctx.in[0].data, ctx.in[0].len), mu(ctx.in[1].data, ctx.in[1].len);
  CMapM sigma(ctx.in[2].data, n, cols);
  if constexpr (Kind == kMnChol)
    stan::math::multi_normal_cholesky_lpdf<false>(y, mu, sigma);
  else
    stan::math::multi_normal_lpdf<false>(y, mu, sigma);
  throw std::logic_error("multi_normal kernel: a shape that Stan Math accepts");
}

bool mn_single_shape(const KernelCtx& ctx) {
  if (ctx.n_in != 3 || ctx.out.len != 1) return false;
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 2);
  if (layout.is_array(0) || layout.is_array(1)) return false;
  const int64_t n = layout.width;
  return ctx.in[0].len == n && ctx.in[1].len == n && ctx.in[2].len == n * n;
}

// The single-vector overload in Stan Math's prim/prob/multi_normal_lpdf.hpp
// computes double partials before constructing its autodiff edges. Keep its
// validation and activity-specific arithmetic, depositing those partials in
// scratch instead of allocating three var operands and traversing their tape.
// In particular, active covariance uses an explicit inverse for the value;
// inactive covariance uses the solve. Substituting one for the other changes
// rounding. The shape gate proves the overload's three size comparisons.
double mn_single_fwd(KernelCtx& ctx) {
  static constexpr const char* function = "multi_normal_lpdf";
  const int64_t n = vectorized_layout(ctx.idata, ctx.n_idata, 2).width;
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 7u;
  const bool propto = mode.propto;
  const bool record = !values_only(ctx);
  CMapV y(ctx.in[0].data, n), mu(ctx.in[1].data, n);
  CMapM sigma(ctx.in[2].data, n, n);
  stan::math::check_positive(function, "Covariance matrix rows", sigma.rows());
  stan::math::check_finite(function, "Location parameter", mu);
  stan::math::check_not_nan(function, "Random variable", y);
  stan::math::check_symmetric(function, "Covariance matrix", sigma);
#ifdef STANLI_ACCELERATE
  // For an active covariance above the BLAS threshold, compute the inverse via
  // LAPACK dpotrf + dpotri when the matrix is well-conditioned enough that
  // Stan Math's LDLT check would also accept it; otherwise fall through to the
  // LDLT path for Stan Math's exact result and error message.
  if (!ctx.dyn_lengths && (mask & 4u) && !mode.elementwise &&
      n >= blas::thresholds().mn_cov_min_n && blas::active()) {
    MatD inverse = MatD::Zero(n, n);
    inverse.triangularView<Eigen::Lower>() =
        sigma.triangularView<Eigen::Lower>();
    if (blas::potrf_lower(n, inverse.data(), n) == 0) {
      double log_det = 0;
      for (int64_t i = 0; i < n; ++i) log_det += std::log(inverse(i, i));
      log_det *= 2;
      if (blas::potri_lower(n, inverse.data(), n) == 0) {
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
          if (record) std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);
          double logp = 0.0;
          if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
          VecD difference = (y - mu).eval();
          VecD half(n);
          blas::gemv(false, n, n, 1.0, inverse.data(), n, difference.data(),
                     0.0, half.data());
          logp += -0.5 * log_det;
          if (record)
            MapM(ctx.scratch + 2 * n, n, n) +=
                0.5 * (half * half.transpose() - inverse);
          logp += -0.5 * stan::math::dot_product(difference, half);
          if (record && (mask & 1u)) Eigen::Map<VecD>(ctx.scratch, n) += -half;
          if (record && (mask & 2u))
            Eigen::Map<VecD>(ctx.scratch + n, n) += half;
          return logp;
        }
      }
    }
  }
#endif
  auto factor = stan::math::make_ldlt_factor(sigma);
  stan::math::check_ldlt_factor(function, "LDLT_Factor of covariance parameter",
                                factor);
  if (record) std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);

  double logp = 0.0;
  if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
  if (mask != 0 || !propto) {
    VecD half(n);
    VecD difference = (y - mu).eval();
    if (!(mask & 4u)) {
      half = stan::math::mdivide_left_ldlt(factor, difference);
      if (!propto) logp += -0.5 * stan::math::log_determinant_ldlt(factor);
    } else {
      MatD inverse =
          stan::math::mdivide_left_ldlt(factor, MatD::Identity(n, n));
      half.noalias() = inverse * difference;
      logp += -0.5 * stan::math::log_determinant_ldlt(factor);
      if (record)
        MapM(ctx.scratch + 2 * n, n, n) +=
            0.5 * (half * half.transpose() - inverse);
    }
    logp += -0.5 * stan::math::dot_product(difference, half);
    if (record && (mask & 1u)) Eigen::Map<VecD>(ctx.scratch, n) += -half;
    if (record && (mask & 2u)) Eigen::Map<VecD>(ctx.scratch + n, n) += half;
  }
  return logp;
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
// tail_density_fwd's layout, so tail_density_bwd gives the same bits as the
// tape. kMncSmall keeps the fixed-size N <= 2 copy, which must match the
// dynamic path bit for bit. kMncShapeError is a shape that Stan Math rejects.
enum MncPath { kMncShapeError, kMncDirect, kMncSmall };

inline MncPath mnc_path(uint8_t variant, const int* idata, int64_t n_idata,
                        int64_t n_in, int64_t len_y, int64_t len_mu,
                        int64_t len_l, int64_t len_out) {
  if (n_in != 3 || len_out != 1) return kMncShapeError;
  const VectorizedLayout layout = vectorized_layout(idata, n_idata, 2);
  if (layout.is_array(0) || layout.is_array(1)) return kMncShapeError;
  const int64_t n = layout.width;
  if (len_y != n || len_mu != n || len_l != n * n) return kMncShapeError;
  const unsigned mask = DensityMode::of(variant).active & 7u;
  if (n >= 1 && n <= 2 && mask != 0 && fixed_small_matrices()) return kMncSmall;
  return kMncDirect;
}

MncPath mnc_path(const KernelCtx& ctx) {
  return mnc_path(ctx.variant, ctx.idata, ctx.n_idata, ctx.n_in,
                  ctx.n_in == 3 ? ctx.in[0].len : -1,
                  ctx.n_in == 3 ? ctx.in[1].len : -1,
                  ctx.n_in == 3 ? ctx.in[2].len : -1, ctx.out.len);
}

// The pinned single-vector Stan Math overload's checks. That overload
// intentionally does not call check_cholesky_factor; changing its observable
// domain here would make the native and fallback paths disagree.
void mnc_checks(const CMapV& y, const CMapV& mu, const CMapM& L) {
  static constexpr const char* function = "multi_normal_cholesky_lpdf";
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "size of location parameter", mu.size());
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "rows of covariance parameter", L.rows());
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "columns of covariance parameter", L.cols());
  stan::math::check_finite(function, "Location parameter", mu);
  stan::math::check_not_nan(function, "Random variable", y);
}

// The overload's arithmetic in its order. A data L takes the two triangular
// solves; an active L takes the explicit inverse. The two round differently,
// so the choice follows the activity of L as Stan Math's does. The partials
// start at zero and are updated with -= and +=, as the propagator's are.
// scaled_diff feeds only the partials, so a value-only call skips it.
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

#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && propto && !mode.elementwise && mask == 0x4u &&
      n >= blas::thresholds().tri_inverse_min_n && blas::active()) {
    VecD y_minus_mu = y - mu;
    MatD inv_L = MatD::Zero(n, n);
    inv_L.triangularView<Eigen::Lower>() = L.triangularView<Eigen::Lower>();
    // A zero on the diagonal: keep Stan Math's infinities and NaNs.
    if (blas::trtri_lower(n, inv_L.data(), n) != 0)
      inv_L = stan::math::mdivide_left_tri<Eigen::Lower>(L);
    VecD half_v = y_minus_mu;
    blas::trmv_lower(false, n, inv_L.data(), n, half_v.data());
    logp += stan::math::sum(stan::math::log(inv_L.diagonal()));
    if (record) {
      std::fill_n(ctx.scratch, 2 * n, 0.0);
      VecD scaled_diff_v = half_v;
      blas::trmv_lower(true, n, inv_L.data(), n, scaled_diff_v.data());
      MapM(ctx.scratch + 2 * n, n, n) =
          scaled_diff_v * half_v.transpose() - inv_L.transpose();
    }
    logp -= 0.5 * stan::math::sum(stan::math::dot_self(half_v));
    return logp;
  }
#endif

  if (record) std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);

  Eigen::RowVectorXd half;
  VecD scaled_diff;
  VecD y_minus_mu = y - mu;
  if (!(mask & 4u)) {
    MatD L_val = L;
    half = stan::math::mdivide_left_tri<Eigen::Lower>(L_val, y_minus_mu)
               .transpose();
    if (record)
      scaled_diff =
          stan::math::mdivide_right_tri<Eigen::Lower>(half, L_val).transpose();
    if (!propto) logp -= stan::math::sum(stan::math::log(L_val.diagonal()));
  } else {
    MatD inv_L = stan::math::mdivide_left_tri<Eigen::Lower>(L);
    half = (inv_L.template triangularView<Eigen::Lower>() *
            y_minus_mu.template cast<double>())
               .transpose();
    logp += stan::math::sum(stan::math::log(inv_L.diagonal()));
    if (record) {
      scaled_diff =
          (half * inv_L.template triangularView<Eigen::Lower>()).transpose();
      MapM(ctx.scratch + 2 * n, n, n) += scaled_diff * half - inv_L.transpose();
    }
  }
  logp -= 0.5 * stan::math::sum(stan::math::dot_self(half));
  if (record && (mask & 1u)) Eigen::Map<VecD>(ctx.scratch, n) -= scaled_diff;
  if (record && (mask & 2u))
    Eigen::Map<VecD>(ctx.scratch + n, n) += scaled_diff;
  return logp;
}

template <int N>
double mnc_small_fwd(KernelCtx& ctx) {
  static constexpr const char* function = "multi_normal_cholesky_lpdf";
  const int64_t n = vectorized_layout(ctx.idata, ctx.n_idata, 2).width;
  const unsigned mask = density_mode(ctx).active & 7u;
  const bool propto = density_mode(ctx).propto;
  const bool record = !values_only(ctx);
  const FixM<N, 1> y = FixCMap<N, 1>(ctx.in[0].data, n, 1);
  const FixM<N, 1> mu = FixCMap<N, 1>(ctx.in[1].data, n, 1);
  const FixM<N, N> L = FixCMap<N, N>(ctx.in[2].data, n, n);
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "size of location parameter", mu.size());
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "rows of covariance parameter", L.rows());
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "columns of covariance parameter", L.cols());
  stan::math::check_finite(function, "Location parameter", mu);
  stan::math::check_not_nan(function, "Random variable", y);

  double logp = 0.0;
  if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
  const FixM<N, 1> y_minus_mu = y - mu;
  Eigen::Matrix<double, 1, N> half;
  FixM<N, 1> scaled_diff;
  FixM<N, N> l_partial;
  if (!(mask & 4u)) {
    // Stan Math's mdivide_left_tri and mdivide_right_tri, as Eigen's
    // dynamic triangular solver computes them: it multiplies by the
    // reciprocal of each diagonal entry.
    const double r0 = 1.0 / L(0, 0);
    half(0) = y_minus_mu(0) * r0;
    if constexpr (N == 2) {
      const double r1 = 1.0 / L(1, 1);
      half(1) = (y_minus_mu(1) - half(0) * L(1, 0)) * r1;
      scaled_diff(1) = half(1) * r1;
      scaled_diff(0) = (half(0) - L(1, 0) * scaled_diff(1)) * r0;
    } else {
      scaled_diff(0) = half(0) * r0;
    }
    if (!propto) logp -= stan::math::sum(stan::math::log(L.diagonal()));
  } else {
    const FixM<N, N> inv_L = stan::math::mdivide_left_tri<Eigen::Lower>(L);
    half = (inv_L.template triangularView<Eigen::Lower>() * y_minus_mu)
               .transpose();
    if (record) {
      scaled_diff =
          (half * inv_L.template triangularView<Eigen::Lower>()).transpose();
      l_partial = scaled_diff * half - inv_L.transpose();
    }
    logp += stan::math::sum(stan::math::log(inv_L.diagonal()));
  }
  logp -= 0.5 * stan::math::sum(stan::math::dot_self(half));
  if (record) {
    FixMap<N, 1> py(ctx.scratch, n, 1), pmu(ctx.scratch + n, n, 1);
    FixMap<N, N> pl(ctx.scratch + 2 * n, n, n);
    py.setZero();
    pmu.setZero();
    pl.setZero();
    if (mask & 1u) py -= scaled_diff;
    if (mask & 2u) pmu += scaled_diff;
    if (mask & 4u) pl += l_partial;
  }
  return logp;
}

void mnc_fwd(KernelCtx& ctx) {
  switch (mnc_path(ctx)) {
    case kMncSmall:
      ctx.out.data[0] = vectorized_layout(ctx.idata, ctx.n_idata, 2).width == 1
                            ? mnc_small_fwd<1>(ctx)
                            : mnc_small_fwd<2>(ctx);
      return;
    case kMncDirect:
      ctx.out.data[0] = mnc_direct_fwd(ctx);
      return;
    default:
      mn_shape_error<kMnChol>(ctx);
  }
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
