// Pure-double implementations of Stan Math's structured constraint transforms
// and their inverses, used by bound_transform.hpp so runtime translation units
// do not pull <stan/math/prim/constraint/*.hpp>.
#ifndef STANLI_CONSTRAINT_DOUBLE_HPP
#define STANLI_CONSTRAINT_DOUBLE_HPP
#include <Eigen/Dense>
#include <stanli/math_checks.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace stanli::constraint_double {

inline double inv_sqrt_d(double x) { return 1.0 / std::sqrt(x); }

template <typename LtMat, typename OutMat>
inline void sym_lt_self_product(const LtMat& Lt, OutMat& out, Eigen::Index K,
                                Eigen::Index J) {
  for (Eigen::Index m = 0; m < K; ++m) {
    const Eigen::Index k = (J < m + 1) ? J : m + 1;
    out(m, m) = Lt.col(m).head(k).squaredNorm();
    for (Eigen::Index n = m + 1; n < K; ++n)
      out(n, m) = out(m, n) = Lt.col(m).head(k).dot(Lt.col(n).head(k));
  }
}

inline Eigen::MatrixXd multiply_lower_tri_self_transpose(
    const Eigen::MatrixXd& L) {
  const Eigen::Index K = L.rows();
  if (K == 0) return L;
  if (K == 1) {
    Eigen::MatrixXd result(1, 1);
    const double v = L.coeff(0, 0);
    result.coeffRef(0) = v * v;
    return result;
  }
  Eigen::MatrixXd LLt(K, K);
  const Eigen::MatrixXd Lt = L.transpose();
  sym_lt_self_product(Lt, LLt, K, L.cols());
  return LLt;
}

template <typename EigVec>
inline Eigen::VectorXd corr_constrain(const EigVec& x) {
  return x.array().tanh().matrix();
}

template <typename EigVec>
inline Eigen::VectorXd corr_constrain(const EigVec& x, double& lp) {
  Eigen::VectorXd tanh_x = x.array().tanh().matrix();
  lp += tanh_x.array()
            .square()
            .unaryExpr([](double s) { return std::log1p(-s); })
            .sum();
  return tanh_x;
}

inline double corr_free(double y) {
  stanli::checks::check_bounded("lub_free", "Correlation variable", y, -1.0,
                                1.0);
  return std::atanh(y);
}

inline Eigen::MatrixXd read_corr_L(const Eigen::VectorXd& CPCs, size_t K) {
  if (K == 0) return {};
  if (K == 1) return Eigen::MatrixXd::Identity(1, 1);
  using Idx = Eigen::Index;
  const Idx n = static_cast<Idx>(K);
  Eigen::ArrayXd acc = Eigen::ArrayXd::Ones(n - 1);
  Eigen::MatrixXd L = Eigen::MatrixXd::Zero(n, n);
  size_t position = 0;
  Idx pull = n - 1;
  L(0, 0) = 1.0;
  Eigen::ArrayXd temp = CPCs.head(pull).array();
  L.col(0).tail(pull) = temp.matrix();
  acc.tail(pull) = 1.0 - temp.square();
  for (Idx i = 1; i < n - 1; ++i) {
    position += static_cast<size_t>(pull);
    --pull;
    temp = CPCs.segment(static_cast<Idx>(position), pull).array();
    L(i, i) = std::sqrt(acc(i - 1));
    L.col(i).tail(pull) = (temp * acc.tail(pull).sqrt()).matrix();
    acc.tail(pull) *= 1.0 - temp.square();
  }
  L(n - 1, n - 1) = std::sqrt(acc(n - 2));
  return L;
}

inline double corr_L_log_jac(const double* z, size_t K) {
  size_t pos = 0;
  double acc = 0.0;
  for (size_t k = 1; k <= (K - 2); ++k) {
    for (size_t i = k + 1; i <= K; ++i) {
      const double c = z[pos++];
      acc += static_cast<double>(K - k - 1) * std::log1p(-(c * c));
    }
  }
  return 0.5 * acc;
}

inline Eigen::MatrixXd read_corr_L(const Eigen::VectorXd& CPCs, size_t K,
                                   double& lp) {
  if (K == 0) return {};
  if (K == 1) return Eigen::MatrixXd::Identity(1, 1);
  lp += corr_L_log_jac(CPCs.data(), K);
  return read_corr_L(CPCs, K);
}

inline Eigen::MatrixXd read_corr_matrix(const Eigen::VectorXd& CPCs, size_t K) {
  if (K == 0) return {};
  return multiply_lower_tri_self_transpose(read_corr_L(CPCs, K));
}

inline Eigen::MatrixXd read_corr_matrix(const Eigen::VectorXd& CPCs, size_t K,
                                        double& lp) {
  if (K == 0) return {};
  return multiply_lower_tri_self_transpose(read_corr_L(CPCs, K, lp));
}

inline void factor_U(const Eigen::MatrixXd& U, Eigen::VectorXd& CPCs) {
  using Idx = Eigen::Index;
  const Idx n = U.rows();
  if (n == 2) {
    CPCs(0) = std::atanh(U(0, 1));
    return;
  }
  Idx position = 0;
  Idx pull = n - 1;
  Eigen::ArrayXd temp = U.row(0).tail(pull).transpose().array();
  CPCs.head(pull) = temp.matrix();
  Eigen::ArrayXd acc(n);
  acc(0) = -0.0;
  acc.tail(pull) = 1.0 - temp.square();
  for (Idx i = 1; i < n - 1; ++i) {
    position += pull;
    --pull;
    temp = U.row(i).tail(pull).transpose().array();
    temp /= (acc.tail(pull) / acc(i)).sqrt();
    CPCs.segment(position, pull) = temp.matrix();
    acc.tail(pull) *= 1.0 - temp.square();
  }
  Eigen::ArrayXd c = CPCs.array();
  CPCs = (0.5 * ((1.0 + c) / (1.0 - c)).log()).matrix();
}

inline bool factor_cov_matrix(const Eigen::MatrixXd& Sigma,
                              Eigen::VectorXd& CPCs, Eigen::ArrayXd& sds) {
  const Eigen::Index K = sds.rows();
  sds = Sigma.diagonal().array();
  if ((sds <= 0.0).any()) return false;
  sds = sds.sqrt();

  Eigen::DiagonalMatrix<double, Eigen::Dynamic> D(K);
  D.diagonal() = sds.inverse().matrix();
  sds = sds.log();

  Eigen::MatrixXd R = D * Sigma * D;
  R.diagonal().setOnes();
  Eigen::LDLT<Eigen::MatrixXd> ldlt = R.ldlt();
  if (!ldlt.isPositive()) return false;
  Eigen::MatrixXd U = ldlt.matrixU();
  factor_U(U, CPCs);
  return true;
}

// Direct-write zero-heap variants used by runtime constraint kernels.
template <bool Positive>
inline void ordered_constrain_into(const double* x, Eigen::Index k, double& lp,
                                   double* out, double* exp_out = nullptr) {
  if (k == 0) return;
  if constexpr (Positive) {
    for (Eigen::Index i = 0; i < k; ++i) lp += x[i];
    const double e0 = std::exp(x[0]);
    if (exp_out) exp_out[0] = e0;
    out[0] = e0;
  } else {
    for (Eigen::Index i = 1; i < k; ++i) lp += x[i];
    out[0] = x[0];
  }
  double prev = out[0];
  for (Eigen::Index i = 1; i < k; ++i) {
    const double e = std::exp(x[i]);
    if (exp_out) exp_out[Positive ? i : i - 1] = e;
    prev += e;
    out[i] = prev;
  }
}

template <bool Positive, typename EigVec>
inline Eigen::VectorXd ordered_constrain_impl(const EigVec& x) {
  const Eigen::Index k = x.size();
  Eigen::VectorXd y(k);
  const Eigen::VectorXd xv = x;
  double dummy = 0.0;
  ordered_constrain_into<Positive>(xv.data(), k, dummy, y.data());
  return y;
}

template <typename EigVec>
inline Eigen::VectorXd ordered_constrain(const EigVec& x) {
  return ordered_constrain_impl<false>(x);
}

template <typename EigVec>
inline Eigen::VectorXd ordered_constrain(const EigVec& x, double& lp) {
  if (x.size() > 1) lp += x.tail(x.size() - 1).sum();
  return ordered_constrain_impl<false>(x);
}

template <typename EigVec>
inline Eigen::VectorXd ordered_free(const EigVec& y) {
  stanli::checks::check_ordered("stan::math::ordered_free", "Ordered variable",
                                y);
  const Eigen::Index k = y.size();
  Eigen::VectorXd x(k);
  if (k == 0) return x;
  x[0] = y[0];
  for (Eigen::Index i = 1; i < k; ++i)
    x.coeffRef(i) = std::log(y.coeff(i) - y.coeff(i - 1));
  return x;
}

template <typename EigVec>
inline Eigen::VectorXd positive_ordered_constrain(const EigVec& x) {
  return ordered_constrain_impl<true>(x);
}

template <typename EigVec>
inline Eigen::VectorXd positive_ordered_constrain(const EigVec& x, double& lp) {
  lp += x.sum();
  return ordered_constrain_impl<true>(x);
}

template <typename EigVec>
inline Eigen::VectorXd positive_ordered_free(const EigVec& y) {
  stanli::checks::check_positive_ordered("stan::math::positive_ordered_free",
                                         "Positive ordered variable", y);
  const Eigen::Index k = y.size();
  Eigen::VectorXd x(k);
  if (k == 0) return x;
  x.coeffRef(0) = std::log(y.coeff(0));
  x.tail(k - 1) = (y.tail(k - 1) - y.head(k - 1)).array().log().matrix();
  return x;
}

inline double simplex_inv_sqrt(int i) noexcept {
  static constexpr int kTable = 65;
  static const double* table = []() {
    static double t[kTable];
    for (int k = 1; k < kTable; ++k) {
      const double n = static_cast<double>(k);
      t[k] = 1.0 / std::sqrt(n * (n + 1.0));
    }
    return t;
  }();
  if (i < kTable) return table[i];
  const double n = static_cast<double>(i);
  return inv_sqrt_d(n * (n + 1.0));
}

inline double simplex_half_log_k(Eigen::Index k) noexcept {
  static constexpr int kTable = 65;
  static const double* table = []() {
    static double t[kTable];
    for (int j = 1; j < kTable; ++j)
      t[j] = 0.5 * std::log(static_cast<double>(j));
    return t;
  }();
  return k < kTable ? table[k] : 0.5 * std::log(static_cast<double>(k));
}

// aligned_tmp must be 16-byte aligned with at least N + 1 doubles whenever
// out_stride != 1 or out is not 16-byte aligned.
inline void simplex_constrain_strided_into(const double* y,
                                           Eigen::Index y_stride,
                                           Eigen::Index N, double& lp,
                                           double* out, Eigen::Index out_stride,
                                           double* aligned_tmp = nullptr) {
  if (N == 0) {
    out[0] = 1.0;
    return;
  }
  double* z = (out_stride == 1 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0)
                  ? out
                  : aligned_tmp;
  double sum_w = 0.0;
  double d = 0.0;
  double max_val = 0.0;
  double max_val_old = -std::numeric_limits<double>::infinity();
  auto update_d = [&](double zi) {
    if (zi <= max_val_old && std::isfinite(max_val_old)) {
      max_val = max_val_old;
      d = d + std::exp(zi - max_val);
    } else if (d == 0.0 && std::isfinite(zi)) {
      max_val = zi;
      d = 1.0;
    } else {
      max_val = std::fmax(max_val_old, zi);
      d = d * std::exp(max_val_old - max_val) + std::exp(zi - max_val);
    }
    max_val_old = max_val;
  };
  for (int i = static_cast<int>(N); i > 0; --i) {
    const double n = static_cast<double>(i);
    const double w = y[(i - 1) * y_stride] * simplex_inv_sqrt(i);
    const double zi = sum_w - w * n;
    z[i] = zi;
    sum_w += w;
    update_d(zi);
  }
  z[0] = sum_w;
  update_d(sum_w);
  Eigen::Map<Eigen::ArrayXd, Eigen::Aligned16> zm(z, N + 1);
  zm = (zm - max_val).exp() / d;
  if (z != out) {
    for (Eigen::Index i = 0; i <= N; ++i) out[i * out_stride] = z[i];
  }
  lp += -static_cast<double>(N + 1) * (max_val + std::log(d)) +
        simplex_half_log_k(N + 1);
}

template <typename EigVec>
inline Eigen::VectorXd simplex_constrain_impl(const EigVec& y, double* lp) {
  const Eigen::VectorXd yv = y;
  Eigen::VectorXd z(yv.size() + 1);
  double dummy = 0.0;
  simplex_constrain_strided_into(yv.data(), 1, yv.size(), lp ? *lp : dummy,
                                 z.data(), 1);
  return z;
}

template <typename EigVec>
inline Eigen::VectorXd simplex_constrain(const EigVec& y) {
  return simplex_constrain_impl(y, nullptr);
}

template <typename EigVec>
inline Eigen::VectorXd simplex_constrain(const EigVec& y, double& lp) {
  return simplex_constrain_impl(y, &lp);
}

template <typename EigVec>
inline Eigen::VectorXd simplex_free(const EigVec& x) {
  stanli::checks::check_simplex("stan::math::simplex_free", "Simplex variable",
                                x);
  const Eigen::Index Km1 = x.size() - 1;
  Eigen::VectorXd y(Km1);
  double cumsum = 0.0;
  for (int i = 0; i < static_cast<int>(Km1); ++i) {
    cumsum += std::log(x.coeff(i));
    const double n = static_cast<double>(i + 1);
    y.coeffRef(i) =
        (cumsum - n * std::log(x.coeff(i + 1))) / std::sqrt(n * (n + 1.0));
  }
  return y;
}

inline void unit_vector_constrain_into(const double* y, Eigen::Index n,
                                       double& lp, double* out,
                                       bool check_norm) {
  const Eigen::Map<const Eigen::VectorXd> ym(y, n);
  if (check_norm) {
    stanli::checks::check_nonzero_size("unit_vector_constrain", "y", ym);
  } else {
    stanli::checks::check_nonzero_size("unit_vector", "y", ym);
  }
  const double SN = ym.squaredNorm();
  if (check_norm)
    stanli::checks::check_positive_finite("unit_vector_constrain", "norm", SN);
  lp -= 0.5 * SN;
  const double norm = std::sqrt(SN);
  for (Eigen::Index i = 0; i < n; ++i) out[i] = y[i] / norm;
}

template <typename EigVec>
inline Eigen::VectorXd unit_vector_constrain(const EigVec& y, double& lp) {
  const Eigen::VectorXd yv = y;
  Eigen::VectorXd out(yv.size());
  unit_vector_constrain_into(yv.data(), yv.size(), lp, out.data(), true);
  return out;
}

template <typename EigVec>
inline Eigen::VectorXd unit_vector_constrain(const EigVec& y) {
  double lp = 0.0;
  return unit_vector_constrain(y, lp);
}

template <typename EigVec>
inline Eigen::VectorXd unit_vector_free(const EigVec& x) {
  stanli::checks::check_unit_vector("stan::math::unit_vector_free",
                                    "Unit vector variable", x);
  return x;
}

inline void sum_to_zero_vec_constrain_into(const double* y, Eigen::Index N,
                                           double* out) {
  std::fill_n(out, N + 1, 0.0);
  if (N == 0) return;
  double sum_w = 0.0;
  for (int i = static_cast<int>(N); i > 0; --i) {
    const double n = static_cast<double>(i);
    const double w = y[i - 1] * inv_sqrt_d(n * (n + 1.0));
    sum_w += w;
    out[i - 1] += sum_w;
    out[i] -= w * n;
  }
}

template <typename EigVec>
inline Eigen::VectorXd sum_to_zero_constrain_vec(const EigVec& y) {
  const Eigen::VectorXd yv = y;
  Eigen::VectorXd z(yv.size() + 1);
  sum_to_zero_vec_constrain_into(yv.data(), yv.size(), z.data());
  return z;
}

inline Eigen::MatrixXd sum_to_zero_free_mat(const Eigen::MatrixXd& in) {
  stanli::checks::check_sum_to_zero("stan::math::sum_to_zero_free",
                                    "sum_to_zero variable", in);
  const Eigen::Index N = in.rows() - 1;
  const Eigen::Index M = in.cols() - 1;
  Eigen::MatrixXd out = Eigen::MatrixXd::Zero(N, M);
  if (N == 0 || M == 0) return out;
  Eigen::VectorXd beta = Eigen::VectorXd::Zero(N);
  for (int j = static_cast<int>(M) - 1; j >= 0; --j) {
    double ax_previous = 0.0;
    const double a_j = inv_sqrt_d((j + 1.0) * (j + 2.0));
    const double b_j = (j + 1.0) * a_j;
    for (int i = static_cast<int>(N) - 1; i >= 0; --i) {
      const double a_i = inv_sqrt_d((i + 1.0) * (i + 2.0));
      const double b_i = (i + 1.0) * a_i;
      const double alpha_plus_beta = in.coeff(i, j) + beta.coeff(i);
      const double x_ij = (alpha_plus_beta + b_j * ax_previous) / (b_j * b_i);
      out.coeffRef(i, j) = x_ij;
      beta.coeffRef(i) += a_j * (b_i * x_ij - ax_previous);
      ax_previous += a_i * x_ij;
    }
  }
  return out;
}

// beta_buf must hold at least N doubles when N > 0 && M > 0.
inline void sum_to_zero_mat_constrain_into(const double* in, Eigen::Index N,
                                           Eigen::Index M, Eigen::Index out_r,
                                           Eigen::Index out_c, double* out,
                                           double* beta_buf) {
  std::fill_n(out, static_cast<size_t>(out_r * out_c), 0.0);
  if (N == 0 || M == 0) return;
  std::fill_n(beta_buf, static_cast<size_t>(N), 0.0);
  const Eigen::Index ld = N + 1;
  for (int j = static_cast<int>(M) - 1; j >= 0; --j) {
    double ax_previous = 0.0;
    const double a_j = inv_sqrt_d((j + 1.0) * (j + 2.0));
    const double b_j = (j + 1.0) * a_j;
    for (int i = static_cast<int>(N) - 1; i >= 0; --i) {
      const double a_i = inv_sqrt_d((i + 1.0) * (i + 2.0));
      const double b_i = (i + 1.0) * a_i;
      const double x_ij = in[j * N + i];
      const double b_i_x = b_i * x_ij - ax_previous;
      const double z_ij = (b_j * b_i_x) - beta_buf[i];
      out[j * ld + i] = z_ij;
      beta_buf[i] += a_j * b_i_x;
      out[j * ld + N] -= z_ij;
      out[M * ld + i] -= z_ij;
      ax_previous += a_i * x_ij;
    }
    out[M * ld + N] -= out[j * ld + N];
  }
}

inline Eigen::MatrixXd sum_to_zero_constrain_mat(const Eigen::MatrixXd& x) {
  const Eigen::Index N = x.rows(), M = x.cols();
  Eigen::MatrixXd out(N + 1, M + 1);
  Eigen::VectorXd beta(N > 0 && M > 0 ? N : 0);
  sum_to_zero_mat_constrain_into(x.data(), N, M, N + 1, M + 1, out.data(),
                                 beta.data());
  return out;
}

template <typename EigVec>
inline Eigen::VectorXd sum_to_zero_free_vec(const EigVec& z) {
  stanli::checks::check_sum_to_zero("stan::math::sum_to_zero_free",
                                    "sum_to_zero variable", z);
  const Eigen::Index N = z.size() - 1;
  Eigen::VectorXd y = Eigen::VectorXd::Zero(N);
  if (N == 0) return y;
  const double Nd = static_cast<double>(N);
  y.coeffRef(N - 1) = -z.coeff(N) * std::sqrt(Nd * (Nd + 1.0)) / Nd;
  double sum_w = 0.0;
  for (int i = static_cast<int>(N) - 2; i >= 0; --i) {
    const double n = static_cast<double>(i + 1);
    const double w = y.coeff(i + 1) / std::sqrt((n + 1.0) * (n + 2.0));
    sum_w += w;
    y.coeffRef(i) = (sum_w - z.coeff(i + 1)) * std::sqrt(n * (n + 1.0)) / n;
  }
  return y;
}

template <bool Column, typename EigMat>
inline Eigen::MatrixXd stochastic_constrain_impl(const EigMat& y, double* lp) {
  const Eigen::Index n = Column ? y.cols() : y.rows();
  Eigen::MatrixXd ret(y.rows() + (Column ? 1 : 0), y.cols() + (Column ? 0 : 1));
  for (Eigen::Index i = 0; i < n; ++i) {
    if constexpr (Column)
      ret.col(i) = simplex_constrain_impl(y.col(i), lp);
    else
      ret.row(i) = simplex_constrain_impl(y.row(i), lp);
  }
  return ret;
}

template <bool Column>
inline Eigen::MatrixXd stochastic_free_impl(const Eigen::MatrixXd& y) {
  const Eigen::Index n = Column ? y.cols() : y.rows();
  Eigen::MatrixXd ret(y.rows() - (Column ? 1 : 0), y.cols() - (Column ? 0 : 1));
  for (Eigen::Index i = 0; i < n; ++i) {
    if constexpr (Column)
      ret.col(i) = simplex_free(y.col(i));
    else
      ret.row(i) = simplex_free(y.row(i));
  }
  return ret;
}

template <typename EigMat>
inline Eigen::MatrixXd stochastic_column_constrain(const EigMat& y) {
  return stochastic_constrain_impl<true>(y, nullptr);
}
template <typename EigMat>
inline Eigen::MatrixXd stochastic_column_constrain(const EigMat& y,
                                                   double& lp) {
  return stochastic_constrain_impl<true>(y, &lp);
}
inline Eigen::MatrixXd stochastic_column_free(const Eigen::MatrixXd& y) {
  return stochastic_free_impl<true>(y);
}
template <typename EigMat>
inline Eigen::MatrixXd stochastic_row_constrain(const EigMat& y) {
  return stochastic_constrain_impl<false>(y, nullptr);
}
template <typename EigMat>
inline Eigen::MatrixXd stochastic_row_constrain(const EigMat& y, double& lp) {
  return stochastic_constrain_impl<false>(y, &lp);
}
inline Eigen::MatrixXd stochastic_row_free(const Eigen::MatrixXd& y) {
  return stochastic_free_impl<false>(y);
}

inline double log_cosh_double(double x) {
  const double abs_x = std::fabs(x);
  if (abs_x < 1.0) {
    const double expm1_abs_x = std::expm1(abs_x);
    return std::log1p(expm1_abs_x * expm1_abs_x / (2.0 * (1.0 + expm1_abs_x)));
  }
  const double exp_neg_abs_x = std::exp(-abs_x);
  return abs_x + std::log1p(0.5 * (exp_neg_abs_x * exp_neg_abs_x - 1.0));
}

inline double sech_double(double x) { return 1.0 / std::cosh(x); }

template <typename EigVec>
inline Eigen::MatrixXd cholesky_corr_constrain_impl(const EigVec& y, int K,
                                                    double* lp) {
  const int k_choose_2 = (K * (K - 1)) / 2;
  stanli::checks::check_size_match("cholesky_corr_constrain",
                                   lp ? "y.size()" : "constrain size", y.size(),
                                   "k_choose_2", k_choose_2);
  Eigen::MatrixXd x = Eigen::MatrixXd::Zero(K, K);
  if (K == 0) return x;
  double jac = 0.0;
  x.coeffRef(0, 0) = 1.0;
  for (int row = 1; row < K; ++row) {
    double acc = 0.0;
    for (int col = 0; col < row; ++col) {
      const int pos = (row * (row - 1)) / 2 + col;
      const double yv = y.coeff(pos);
      const double lc = log_cosh_double(yv);
      if (lp) jac += static_cast<double>(row + 1 - col) * lc;
      x.coeffRef(row, col) = std::tanh(yv) * std::exp(-acc);
      acc += lc;
    }
    x.coeffRef(row, row) = std::exp(-acc);
  }
  if (lp) *lp -= jac;
  return x;
}

template <typename EigVec>
inline Eigen::MatrixXd cholesky_corr_constrain(const EigVec& y, int K) {
  return cholesky_corr_constrain_impl(y, K, nullptr);
}

template <typename EigVec>
inline Eigen::MatrixXd cholesky_corr_constrain(const EigVec& y, int K,
                                               double& lp) {
  return cholesky_corr_constrain_impl(y, K, &lp);
}

inline Eigen::VectorXd cholesky_corr_free(const Eigen::MatrixXd& x) {
  stanli::checks::check_cholesky_factor_corr("cholesky_corr_free", "x", x);
  const int K = static_cast<int>((x.rows() * (x.rows() - 1)) / 2);
  Eigen::VectorXd z(K);
  int k = 0;
  for (int i = 1; i < x.rows(); ++i) {
    z.coeffRef(k++) = corr_free(x.coeff(i, 0));
    double sum_sqs = x.coeff(i, 0) * x.coeff(i, 0);
    for (int j = 1; j < i; ++j) {
      z.coeffRef(k++) = corr_free(x.coeff(i, j) / std::sqrt(1.0 - sum_sqs));
      sum_sqs += x.coeff(i, j) * x.coeff(i, j);
    }
  }
  return z;
}

template <typename EigVec>
inline Eigen::MatrixXd cholesky_factor_fill_lower(const EigVec& x,
                                                  Eigen::Index M,
                                                  Eigen::Index N) {
  Eigen::MatrixXd y(M, N);
  int pos = 0;
  for (Eigen::Index m = 0; m < N; ++m) {
    y.row(m).head(m) = x.segment(pos, m);
    pos += static_cast<int>(m);
    y.coeffRef(m, m) = std::exp(x.coeff(pos++));
    y.row(m).tail(N - m - 1).setZero();
  }
  for (Eigen::Index m = N; m < M; ++m) {
    y.row(m) = x.segment(pos, N);
    pos += static_cast<int>(N);
  }
  return y;
}

inline Eigen::VectorXd cholesky_factor_pack_lower(const Eigen::MatrixXd& y,
                                                  int M, int N) {
  Eigen::VectorXd x((N * (N + 1)) / 2 + (M - N) * N);
  int pos = 0;
  for (int m = 0; m < N; ++m) {
    x.segment(pos, m) = y.row(m).head(m);
    pos += m;
    x.coeffRef(pos++) = std::log(y.coeff(m, m));
  }
  for (int m = N; m < M; ++m) {
    x.segment(pos, N) = y.row(m);
    pos += N;
  }
  return x;
}

template <typename EigVec>
inline Eigen::MatrixXd cholesky_factor_constrain(const EigVec& x, int M,
                                                 int N) {
  stanli::checks::check_greater_or_equal(
      "cholesky_factor_constrain",
      "num rows (must be greater or equal to num cols)", M, N);
  stanli::checks::check_size_match(
      "cholesky_factor_constrain", "constrain size", x.size(),
      "((N * (N + 1)) / 2 + (M - N) * N)", ((N * (N + 1)) / 2 + (M - N) * N));
  return cholesky_factor_fill_lower(x, M, N);
}

template <typename EigVec>
inline Eigen::MatrixXd cholesky_factor_constrain(const EigVec& x, int M, int N,
                                                 double& lp) {
  stanli::checks::check_size_match(
      "cholesky_factor_constrain", "x.size()", x.size(),
      "((N * (N + 1)) / 2 + (M - N) * N)", ((N * (N + 1)) / 2 + (M - N) * N));
  int pos = 0;
  for (int n = 0; n < N; ++n) {
    pos += n;
    lp += x.coeff(pos++);
  }
  return cholesky_factor_constrain(x, M, N);
}

inline Eigen::VectorXd cholesky_factor_free(const Eigen::MatrixXd& y) {
  stanli::checks::check_cholesky_factor("cholesky_factor_free", "y", y);
  return cholesky_factor_pack_lower(y, static_cast<int>(y.rows()),
                                    static_cast<int>(y.cols()));
}

// work must hold 2 * raw + K * K doubles when K >= 2.
inline void corr_matrix_constrain_into(const double* y, Eigen::Index y_len,
                                       Eigen::Index K, double* lp, double* out,
                                       double* work) {
  const Eigen::Index k_choose_2 = (K * (K - 1)) / 2;
  stanli::checks::check_size_match("cov_matrix_constrain", "x.size()", y_len,
                                   "k_choose_2", k_choose_2);
  if (K == 0) return;
  if (K == 1) {
    out[0] = 1.0;
    return;
  }
  double* z = work;
  double* lc = z + k_choose_2;
  double* l_buf = lc + k_choose_2;
  for (Eigen::Index i = 0; i < k_choose_2; ++i) {
    z[i] = std::tanh(y[i]);
    lc[i] = log_cosh_double(y[i]);
  }
  if (lp) {
    double jac = 0.0;
    for (Eigen::Index col = 0; col < K - 1; ++col) {
      const double coeff = static_cast<double>(K - col);
      for (Eigen::Index row = col + 1; row < K; ++row) {
        const Eigen::Index pos =
            col * (K - 1) - (col * (col - 1)) / 2 + (row - col - 1);
        jac += coeff * lc[pos];
      }
    }
    *lp -= jac;
  }
  std::fill_n(l_buf, static_cast<size_t>(K * K), 0.0);
  Eigen::Map<Eigen::MatrixXd> Lt(l_buf, K, K);
  Lt(0, 0) = 1.0;
  for (Eigen::Index row = 1; row < K; ++row) {
    double acc = 0.0;
    for (Eigen::Index col = 0; col < row; ++col) {
      const Eigen::Index pos =
          col * (K - 1) - (col * (col - 1)) / 2 + (row - col - 1);
      Lt(col, row) = z[pos] * std::exp(-acc);
      acc += lc[pos];
    }
    Lt(row, row) = std::exp(-acc);
  }
  Eigen::Map<Eigen::MatrixXd> out_m(out, K, K);
  sym_lt_self_product(Lt, out_m, K, K);
}

template <typename EigVec>
inline Eigen::MatrixXd corr_matrix_constrain_impl(const EigVec& x,
                                                  Eigen::Index k, double* lp) {
  const Eigen::VectorXd xv(x);
  Eigen::MatrixXd out(k, k);
  const size_t work_n = k >= 2 ? static_cast<size_t>(k * (k - 1) + k * k) : 0;
  std::vector<double> work(work_n);
  corr_matrix_constrain_into(xv.data(), xv.size(), k, lp, out.data(),
                             work.data());
  return out;
}

template <typename EigVec>
inline Eigen::MatrixXd corr_matrix_constrain(const EigVec& x, Eigen::Index k) {
  return corr_matrix_constrain_impl(x, k, nullptr);
}

template <typename EigVec>
inline Eigen::MatrixXd corr_matrix_constrain(const EigVec& x, Eigen::Index k,
                                             double& lp) {
  return corr_matrix_constrain_impl(x, k, &lp);
}

inline Eigen::VectorXd corr_matrix_free(const Eigen::MatrixXd& y) {
  stanli::checks::check_square("corr_matrix_free", "y", y);
  stanli::checks::check_nonzero_size("corr_matrix_free", "y", y);
  const Eigen::Index k = y.rows();
  const Eigen::Index k_choose_2 = (k * (k - 1)) / 2;
  Eigen::VectorXd x(k_choose_2);
  Eigen::ArrayXd sds(k);
  if (!factor_cov_matrix(y, x, sds)) {
    stanli::checks::throw_domain_error("corr_matrix_free",
                                       "factor_cov_matrix failed on y", y, "");
  }
  stanli::checks::check_bounded("corr_matrix_free", "log(sd)", sds,
                                -stanli::checks::kConstraintTolerance,
                                stanli::checks::kConstraintTolerance);
  return x;
}

template <typename EigVec>
inline Eigen::MatrixXd cov_matrix_constrain_impl(const EigVec& x,
                                                 Eigen::Index K, double* lp) {
  stanli::checks::check_size_match("cov_matrix_constrain", "x.size()", x.size(),
                                   "K + (K choose 2)", (K * (K + 1)) / 2);
  const Eigen::MatrixXd L = cholesky_factor_fill_lower(x, K, K);
  if (lp) {
    *lp += static_cast<double>(K) * 0.693147180559945309417232121458176568;
    for (Eigen::Index k = 0; k < K; ++k)
      *lp += static_cast<double>(K - k + 1) * std::log(L.coeff(k, k));
  }
  return multiply_lower_tri_self_transpose(L);
}

template <typename EigVec>
inline Eigen::MatrixXd cov_matrix_constrain(const EigVec& x, Eigen::Index K) {
  return cov_matrix_constrain_impl(x, K, nullptr);
}

template <typename EigVec>
inline Eigen::MatrixXd cov_matrix_constrain(const EigVec& x, Eigen::Index K,
                                            double& lp) {
  return cov_matrix_constrain_impl(x, K, &lp);
}

inline Eigen::VectorXd cov_matrix_free(const Eigen::MatrixXd& y) {
  stanli::checks::check_cov_matrix("cov_matrix_free", "y", y);
  const int K = static_cast<int>(y.rows());
  stanli::checks::check_positive("cov_matrix_free", "y", y.diagonal());
  Eigen::LLT<Eigen::MatrixXd> llt(K);
  llt.compute(y);
  return cholesky_factor_pack_lower(Eigen::MatrixXd(llt.matrixL()), K, K);
}

inline void cholesky_factor_cov_constrain_into(const double* x,
                                               Eigen::Index x_len,
                                               Eigen::Index M, Eigen::Index N,
                                               double& lp, double* out) {
  const Eigen::Index expected = (N * (N + 1)) / 2 + (M - N) * N;
  stanli::checks::check_size_match("cholesky_factor_constrain", "x.size()",
                                   x_len, "((N * (N + 1)) / 2 + (M - N) * N)",
                                   expected);
  int pos = 0;
  for (Eigen::Index n = 0; n < N; ++n) {
    pos += static_cast<int>(n);
    lp += x[pos++];
  }
  stanli::checks::check_greater_or_equal(
      "cholesky_factor_constrain",
      "num rows (must be greater or equal to num cols)", static_cast<int>(M),
      static_cast<int>(N));
  stanli::checks::check_size_match(
      "cholesky_factor_constrain", "constrain size", x_len,
      "((N * (N + 1)) / 2 + (M - N) * N)", expected);
  pos = 0;
  for (Eigen::Index m = 0; m < N; ++m) {
    for (Eigen::Index j = 0; j < m; ++j) out[j * M + m] = x[pos++];
    out[m * M + m] = std::exp(x[pos++]);
    for (Eigen::Index j = m + 1; j < N; ++j) out[j * M + m] = 0.0;
  }
  for (Eigen::Index m = N; m < M; ++m)
    for (Eigen::Index j = 0; j < N; ++j) out[j * M + m] = x[pos++];
}

}  // namespace stanli::constraint_double

#endif
