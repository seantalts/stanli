// Pure-double implementations of Stan Math's structured constraint transforms
// and their inverses, used by bound_transform.hpp so runtime translation units
// do not pull <stan/math/prim/constraint/*.hpp>.
#ifndef STANLI_CONSTRAINT_DOUBLE_HPP
#define STANLI_CONSTRAINT_DOUBLE_HPP
#include <Eigen/Dense>
#include <stanli/math_checks.hpp>

#include <cmath>
#include <cstddef>
#include <limits>

namespace stanli::constraint_double {

inline double inv_sqrt_d(double x) { return 1.0 / std::sqrt(x); }

inline Eigen::MatrixXd multiply_lower_tri_self_transpose(
    const Eigen::MatrixXd& L) {
  const int K = static_cast<int>(L.rows());
  if (K == 0) return L;
  if (K == 1) {
    Eigen::MatrixXd result(1, 1);
    const double v = L.coeff(0, 0);
    result.coeffRef(0) = v * v;
    return result;
  }
  const int J = static_cast<int>(L.cols());
  Eigen::MatrixXd LLt(K, K);
  const Eigen::MatrixXd Lt = L.transpose();
  for (int m = 0; m < K; ++m) {
    const int k = (J < m + 1) ? J : m + 1;
    LLt(m, m) = Lt.col(m).head(k).squaredNorm();
    for (int n = m + 1; n < K; ++n) {
      LLt(n, m) = LLt(m, n) = Lt.col(m).head(k).dot(Lt.col(n).head(k));
    }
  }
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

  Eigen::ArrayXd temp;
  Eigen::ArrayXd acc = Eigen::ArrayXd::Ones(static_cast<Eigen::Index>(K - 1));
  Eigen::MatrixXd L = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(K),
                                            static_cast<Eigen::Index>(K));

  size_t position = 0;
  size_t pull = K - 1;

  L(0, 0) = 1.0;
  temp = CPCs.head(static_cast<Eigen::Index>(pull)).array();
  L.col(0).tail(static_cast<Eigen::Index>(pull)) = temp.matrix();
  acc.tail(static_cast<Eigen::Index>(pull)) = 1.0 - temp.square();
  for (size_t i = 1; i < (K - 1); ++i) {
    position += pull;
    --pull;
    const auto ip = static_cast<Eigen::Index>(pull);
    temp = CPCs.segment(static_cast<Eigen::Index>(position), ip).array();
    L(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) =
        std::sqrt(acc(static_cast<Eigen::Index>(i - 1)));
    L.col(static_cast<Eigen::Index>(i)).tail(ip) =
        (temp * acc.tail(ip).sqrt()).matrix();
    acc.tail(ip) *= 1.0 - temp.square();
  }
  L(static_cast<Eigen::Index>(K - 1), static_cast<Eigen::Index>(K - 1)) =
      std::sqrt(acc(static_cast<Eigen::Index>(K - 2)));
  return L;
}

inline Eigen::MatrixXd read_corr_L(const Eigen::VectorXd& CPCs, size_t K,
                                   double& lp) {
  if (K == 0) return {};
  if (K == 1) return Eigen::MatrixXd::Identity(1, 1);

  size_t pos = 0;
  double acc = 0.0;
  for (size_t k = 1; k <= (K - 2); ++k) {
    for (size_t i = k + 1; i <= K; ++i) {
      const double c = CPCs(static_cast<Eigen::Index>(pos));
      acc += static_cast<double>(K - k - 1) * std::log1p(-(c * c));
      ++pos;
    }
  }
  lp += 0.5 * acc;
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
  const size_t K = static_cast<size_t>(U.rows());
  if (K == 2) {
    CPCs(0) = std::atanh(U(0, 1));
    return;
  }
  size_t position = 0;
  size_t pull = K - 1;
  Eigen::ArrayXd temp =
      U.row(0).tail(static_cast<Eigen::Index>(pull)).transpose().array();
  CPCs.head(static_cast<Eigen::Index>(pull)) = temp.matrix();

  Eigen::ArrayXd acc(static_cast<Eigen::Index>(K));
  acc(0) = -0.0;
  acc.tail(static_cast<Eigen::Index>(pull)) = 1.0 - temp.square();
  for (size_t i = 1; i < (K - 1); ++i) {
    position += pull;
    --pull;
    const auto ip = static_cast<Eigen::Index>(pull);
    temp = U.row(static_cast<Eigen::Index>(i)).tail(ip).transpose().array();
    temp /= (acc.tail(ip) / acc(static_cast<Eigen::Index>(i))).sqrt();
    CPCs.segment(static_cast<Eigen::Index>(position), ip) = temp.matrix();
    acc.tail(ip) *= 1.0 - temp.square();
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

template <typename EigVec>
inline Eigen::VectorXd ordered_constrain(const EigVec& x) {
  const Eigen::Index k = x.size();
  Eigen::VectorXd y(k);
  if (k == 0) return y;
  y[0] = x[0];
  for (Eigen::Index i = 1; i < k; ++i)
    y.coeffRef(i) = y.coeff(i - 1) + std::exp(x.coeff(i));
  return y;
}

template <typename EigVec>
inline Eigen::VectorXd ordered_constrain(const EigVec& x, double& lp) {
  if (x.size() > 1) lp += x.tail(x.size() - 1).sum();
  return ordered_constrain(x);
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
  const Eigen::Index k = x.size();
  Eigen::VectorXd y(k);
  if (k == 0) return y;
  y.coeffRef(0) = std::exp(x.coeff(0));
  for (Eigen::Index i = 1; i < k; ++i)
    y.coeffRef(i) = y.coeff(i - 1) + std::exp(x.coeff(i));
  return y;
}

template <typename EigVec>
inline Eigen::VectorXd positive_ordered_constrain(const EigVec& x, double& lp) {
  lp += x.sum();
  return positive_ordered_constrain(x);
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

template <typename EigVec>
inline Eigen::VectorXd simplex_constrain_impl(const EigVec& y, double* lp) {
  const Eigen::Index N = y.size();
  Eigen::VectorXd z = Eigen::VectorXd::Zero(N + 1);
  if (N == 0) {
    z.coeffRef(0) = 1.0;
    return z;
  }
  double sum_w = 0.0;
  double d = 0.0;
  double max_val = 0.0;
  double max_val_old = -std::numeric_limits<double>::infinity();
  for (int i = static_cast<int>(N); i > 0; --i) {
    const double n = static_cast<double>(i);
    const double w = y(i - 1) * inv_sqrt_d(n * (n + 1.0));
    sum_w += w;
    z.coeffRef(i - 1) += sum_w;
    z.coeffRef(i) -= w * n;
    max_val = std::fmax(max_val_old, z.coeff(i));
    d = d * std::exp(max_val_old - max_val) + std::exp(z.coeff(i) - max_val);
    max_val_old = max_val;
  }
  max_val = std::fmax(max_val_old, z.coeff(0));
  d = d * std::exp(max_val_old - max_val) + std::exp(z.coeff(0) - max_val);
  z.array() = (z.array() - max_val).exp() / d;
  if (lp != nullptr) {
    *lp += -static_cast<double>(N + 1) * (max_val + std::log(d)) +
           0.5 * std::log(static_cast<double>(N + 1));
  }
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

template <typename EigVec>
inline Eigen::VectorXd unit_vector_constrain(const EigVec& y) {
  stanli::checks::check_nonzero_size("unit_vector_constrain", "y", y);
  const double SN = y.squaredNorm();
  stanli::checks::check_positive_finite("unit_vector_constrain", "norm", SN);
  return (y.array() / std::sqrt(SN)).matrix();
}

template <typename EigVec>
inline Eigen::VectorXd unit_vector_constrain(const EigVec& y, double& lp) {
  stanli::checks::check_nonzero_size("unit_vector_constrain", "y", y);
  const double SN = y.squaredNorm();
  stanli::checks::check_positive_finite("unit_vector_constrain", "norm", SN);
  lp -= 0.5 * SN;
  return (y.array() / std::sqrt(SN)).matrix();
}

template <typename EigVec>
inline Eigen::VectorXd unit_vector_free(const EigVec& x) {
  stanli::checks::check_unit_vector("stan::math::unit_vector_free",
                                    "Unit vector variable", x);
  return x;
}

template <typename EigVec>
inline Eigen::VectorXd sum_to_zero_constrain_vec(const EigVec& y) {
  const Eigen::Index N = y.size();
  Eigen::VectorXd z = Eigen::VectorXd::Zero(N + 1);
  if (N == 0) return z;
  double sum_w = 0.0;
  for (int i = static_cast<int>(N); i > 0; --i) {
    const double n = static_cast<double>(i);
    const double w = y.coeff(i - 1) * inv_sqrt_d(n * (n + 1.0));
    sum_w += w;
    z.coeffRef(i - 1) += sum_w;
    z.coeffRef(i) -= w * n;
  }
  return z;
}

inline Eigen::MatrixXd sum_to_zero_constrain_mat(const Eigen::MatrixXd& x) {
  const Eigen::Index N = x.rows();
  const Eigen::Index M = x.cols();
  Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(N + 1, M + 1);
  if (N == 0 || M == 0) return Z;
  Eigen::VectorXd beta = Eigen::VectorXd::Zero(N);
  for (int j = static_cast<int>(M) - 1; j >= 0; --j) {
    double ax_previous = 0.0;
    const double a_j = inv_sqrt_d((j + 1.0) * (j + 2.0));
    const double b_j = (j + 1.0) * a_j;
    for (int i = static_cast<int>(N) - 1; i >= 0; --i) {
      const double a_i = inv_sqrt_d((i + 1.0) * (i + 2.0));
      const double b_i = (i + 1.0) * a_i;
      const double b_i_x = b_i * x.coeff(i, j) - ax_previous;
      Z.coeffRef(i, j) = (b_j * b_i_x) - beta.coeff(i);
      beta.coeffRef(i) += a_j * b_i_x;
      Z.coeffRef(N, j) -= Z.coeff(i, j);
      Z.coeffRef(i, M) -= Z.coeff(i, j);
      ax_previous += a_i * x.coeff(i, j);
    }
    Z.coeffRef(N, M) -= Z.coeff(N, j);
  }
  return Z;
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

inline Eigen::MatrixXd sum_to_zero_free_mat(const Eigen::MatrixXd& z) {
  stanli::checks::check_sum_to_zero("stan::math::sum_to_zero_free",
                                    "sum_to_zero variable", z);
  const Eigen::Index N = z.rows() - 1;
  const Eigen::Index M = z.cols() - 1;
  Eigen::MatrixXd x = Eigen::MatrixXd::Zero(N, M);
  if (N == 0 || M == 0) return x;
  Eigen::VectorXd beta = Eigen::VectorXd::Zero(N);
  for (int j = static_cast<int>(M) - 1; j >= 0; --j) {
    double ax_previous = 0.0;
    const double a_j = inv_sqrt_d((j + 1.0) * (j + 2.0));
    const double b_j = (j + 1.0) * a_j;
    for (int i = static_cast<int>(N) - 1; i >= 0; --i) {
      const double a_i = inv_sqrt_d((i + 1.0) * (i + 2.0));
      const double b_i = (i + 1.0) * a_i;
      const double alpha_plus_beta = z.coeff(i, j) + beta.coeff(i);
      x.coeffRef(i, j) = (alpha_plus_beta + b_j * ax_previous) / (b_j * b_i);
      beta.coeffRef(i) += a_j * (b_i * x.coeff(i, j) - ax_previous);
      ax_previous += a_i * x.coeff(i, j);
    }
  }
  return x;
}

template <typename EigMat>
inline Eigen::MatrixXd stochastic_column_constrain(const EigMat& y) {
  const Eigen::Index M = y.cols();
  Eigen::MatrixXd ret(y.rows() + 1, M);
  for (Eigen::Index i = 0; i < M; ++i) ret.col(i) = simplex_constrain(y.col(i));
  return ret;
}

template <typename EigMat>
inline Eigen::MatrixXd stochastic_column_constrain(const EigMat& y,
                                                   double& lp) {
  const Eigen::Index M = y.cols();
  Eigen::MatrixXd ret(y.rows() + 1, M);
  for (Eigen::Index i = 0; i < M; ++i)
    ret.col(i) = simplex_constrain(y.col(i), lp);
  return ret;
}

inline Eigen::MatrixXd stochastic_column_free(const Eigen::MatrixXd& y) {
  const Eigen::Index M = y.cols();
  Eigen::MatrixXd ret(y.rows() - 1, M);
  for (Eigen::Index i = 0; i < M; ++i) ret.col(i) = simplex_free(y.col(i));
  return ret;
}

template <typename EigMat>
inline Eigen::MatrixXd stochastic_row_constrain(const EigMat& y) {
  const Eigen::Index N = y.rows();
  Eigen::MatrixXd ret(N, y.cols() + 1);
  for (Eigen::Index i = 0; i < N; ++i) ret.row(i) = simplex_constrain(y.row(i));
  return ret;
}

template <typename EigMat>
inline Eigen::MatrixXd stochastic_row_constrain(const EigMat& y, double& lp) {
  const Eigen::Index N = y.rows();
  Eigen::MatrixXd ret(N, y.cols() + 1);
  for (Eigen::Index i = 0; i < N; ++i)
    ret.row(i) = simplex_constrain(y.row(i), lp);
  return ret;
}

inline Eigen::MatrixXd stochastic_row_free(const Eigen::MatrixXd& y) {
  const Eigen::Index N = y.rows();
  Eigen::MatrixXd ret(N, y.cols() - 1);
  for (Eigen::Index i = 0; i < N; ++i) ret.row(i) = simplex_free(y.row(i));
  return ret;
}

template <typename EigVec>
inline Eigen::MatrixXd cholesky_corr_constrain_impl(const EigVec& y, int K,
                                                    double* lp) {
  const int k_choose_2 = (K * (K - 1)) / 2;
  stanli::checks::check_size_match("cholesky_corr_constrain",
                                   lp ? "y.size()" : "constrain size", y.size(),
                                   "k_choose_2", k_choose_2);
  const Eigen::VectorXd z = lp ? corr_constrain(y, *lp) : corr_constrain(y);
  Eigen::MatrixXd x(K, K);
  if (K == 0) return x;
  x.setZero();
  x.coeffRef(0, 0) = 1.0;
  int k = 0;
  for (int i = 1; i < K; ++i) {
    x.coeffRef(i, 0) = z.coeff(k++);
    double sum_sqs = x.coeff(i, 0) * x.coeff(i, 0);
    for (int j = 1; j < i; ++j) {
      if (lp) *lp += 0.5 * std::log1p(-sum_sqs);
      x.coeffRef(i, j) = z.coeff(k++) * std::sqrt(1.0 - sum_sqs);
      sum_sqs += x.coeff(i, j) * x.coeff(i, j);
    }
    x.coeffRef(i, i) = std::sqrt(1.0 - sum_sqs);
  }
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
inline Eigen::MatrixXd cholesky_factor_constrain(const EigVec& x, int M,
                                                 int N) {
  stanli::checks::check_greater_or_equal(
      "cholesky_factor_constrain",
      "num rows (must be greater or equal to num cols)", M, N);
  stanli::checks::check_size_match(
      "cholesky_factor_constrain", "constrain size", x.size(),
      "((N * (N + 1)) / 2 + (M - N) * N)", ((N * (N + 1)) / 2 + (M - N) * N));
  Eigen::MatrixXd y(M, N);
  int pos = 0;
  for (int m = 0; m < N; ++m) {
    y.row(m).head(m) = x.segment(pos, m);
    pos += m;
    y.coeffRef(m, m) = std::exp(x.coeff(pos++));
    y.row(m).tail(N - m - 1).setZero();
  }
  for (int m = N; m < M; ++m) {
    y.row(m) = x.segment(pos, N);
    pos += N;
  }
  return y;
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
  const int M = static_cast<int>(y.rows());
  const int N = static_cast<int>(y.cols());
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
inline Eigen::MatrixXd corr_matrix_constrain(const EigVec& x, Eigen::Index k) {
  const Eigen::Index k_choose_2 = (k * (k - 1)) / 2;
  stanli::checks::check_size_match("cov_matrix_constrain", "x.size()", x.size(),
                                   "k_choose_2", k_choose_2);
  return read_corr_matrix(corr_constrain(x), static_cast<size_t>(k));
}

template <typename EigVec>
inline Eigen::MatrixXd corr_matrix_constrain(const EigVec& x, Eigen::Index k,
                                             double& lp) {
  const Eigen::Index k_choose_2 = (k * (k - 1)) / 2;
  stanli::checks::check_size_match("cov_matrix_constrain", "x.size()", x.size(),
                                   "k_choose_2", k_choose_2);
  return read_corr_matrix(corr_constrain(x, lp), static_cast<size_t>(k), lp);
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
inline Eigen::MatrixXd cov_matrix_constrain(const EigVec& x, Eigen::Index K) {
  stanli::checks::check_size_match("cov_matrix_constrain", "x.size()", x.size(),
                                   "K + (K choose 2)", (K * (K + 1)) / 2);
  Eigen::MatrixXd L(K, K);
  int i = 0;
  for (Eigen::Index m = 0; m < K; ++m) {
    L.row(m).head(m) = x.segment(i, m);
    i += static_cast<int>(m);
    L.coeffRef(m, m) = std::exp(x.coeff(i++));
    L.row(m).tail(K - m - 1).setZero();
  }
  return multiply_lower_tri_self_transpose(L);
}

template <typename EigVec>
inline Eigen::MatrixXd cov_matrix_constrain(const EigVec& x, Eigen::Index K,
                                            double& lp) {
  stanli::checks::check_size_match("cov_matrix_constrain", "x.size()", x.size(),
                                   "K + (K choose 2)", (K * (K + 1)) / 2);
  Eigen::MatrixXd L(K, K);
  int i = 0;
  for (Eigen::Index m = 0; m < K; ++m) {
    L.row(m).head(m) = x.segment(i, m);
    i += static_cast<int>(m);
    L.coeffRef(m, m) = std::exp(x.coeff(i++));
    L.row(m).tail(K - m - 1).setZero();
  }
  lp += static_cast<double>(K) * 0.693147180559945309417232121458176568;
  for (Eigen::Index k = 0; k < K; ++k) {
    lp += static_cast<double>(K - k + 1) * std::log(L.coeff(k, k));
  }
  return multiply_lower_tri_self_transpose(L);
}

inline Eigen::VectorXd cov_matrix_free(const Eigen::MatrixXd& y) {
  stanli::checks::check_cov_matrix("cov_matrix_free", "y", y);
  const int K = static_cast<int>(y.rows());
  stanli::checks::check_positive("cov_matrix_free", "y", y.diagonal());
  Eigen::VectorXd x((K * (K + 1)) / 2);
  Eigen::LLT<Eigen::MatrixXd> llt(K);
  llt.compute(y);
  const Eigen::MatrixXd L = llt.matrixL();
  int i = 0;
  for (int m = 0; m < K; ++m) {
    x.segment(i, m) = L.row(m).head(m);
    i += m;
    x.coeffRef(i++) = std::log(L.coeff(m, m));
  }
  return x;
}

}  // namespace stanli::constraint_double

#endif
