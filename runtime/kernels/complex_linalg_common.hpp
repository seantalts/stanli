#ifndef STANLI_KERNELS_COMPLEX_LINALG_COMMON_HPP
#define STANLI_KERNELS_COMPLEX_LINALG_COMMON_HPP

#include <stanli/kernel_types.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace stanli::cx_linalg {

using Cplx = std::complex<double>;
using MatXcd = Eigen::MatrixXcd;
using VecXcd = Eigen::VectorXcd;
using MatXd = Eigen::MatrixXd;
using VecXd = Eigen::VectorXd;

// Shared variant bits for OP_COMPLEX_FFT.
inline constexpr uint8_t kFftModeMask = 0x03u;
inline constexpr uint8_t kFft1D = 0u;
inline constexpr uint8_t kInvFft1D = 1u;
inline constexpr uint8_t kFft2D = 2u;
inline constexpr uint8_t kInvFft2D = 3u;

// Shared variant bits for OP_COMPLEX_MDIVIDE_RIGHT.
inline constexpr uint8_t kMdivideBComplex = 1u << 0;
inline constexpr uint8_t kMdivideAComplex = 1u << 1;

// Shared variant bits for OP_COMPLEX_SCHUR / OP_COMPLEX_EIGEN /
// OP_COMPLEX_EIGEN_SYM.
inline constexpr uint8_t kDecompModeMask = 0x03u;
inline constexpr uint8_t kDecompFull = 0u;
inline constexpr uint8_t kDecompFirstOnly = 1u;   // T or eigenvalues
inline constexpr uint8_t kDecompSecondOnly = 2u;  // U or eigenvectors
inline constexpr uint8_t kDecompInputReal = 1u << 2;

inline void check_square(const char* fn, const char* name, int64_t rows,
                         int64_t cols) {
  if (rows != cols) {
    throw std::invalid_argument(std::string(fn) + ": " + name +
                                " must be square (" + std::to_string(rows) +
                                "x" + std::to_string(cols) + ")");
  }
}

inline void check_finite_mat(const char* fn, const char* name,
                             const MatXcd& m) {
  if (!m.allFinite()) {
    throw std::domain_error(std::string(fn) + ": " + name +
                            " contains non-finite values");
  }
}

// Check complex-symmetric tolerance matching Stan Math's check_symmetric
// (|m(i,j) - m(j,i)| <= 1e-8). Not Hermitian.
inline void check_complex_symmetric(const char* fn, const char* name,
                                    const MatXcd& m) {
  constexpr double kTol = 1e-8;
  const Eigen::Index n = m.rows();
  for (Eigen::Index j = 0; j < n; ++j) {
    for (Eigen::Index i = 0; i < j; ++i) {
      const Cplx a = m(i, j);
      const Cplx b = m(j, i);
      if (!std::isfinite(a.real()) || !std::isfinite(a.imag()) ||
          !std::isfinite(b.real()) || !std::isfinite(b.imag()) ||
          std::abs(a.real() - b.real()) > kTol ||
          std::abs(a.imag() - b.imag()) > kTol) {
        throw std::domain_error(std::string(fn) + ": " + name +
                                " is not symmetric");
      }
    }
  }
}

inline MatXcd unpack_mat(const double* re, const double* im, int64_t rows,
                         int64_t cols) {
  MatXcd m(rows, cols);
  const int64_t len = rows * cols;
  if (len == 0) return m;
  Cplx* dst = m.data();
  if (re != nullptr && im != nullptr) {
    for (int64_t i = 0; i < len; ++i) dst[i] = Cplx(re[i], im[i]);
  } else if (re != nullptr) {
    for (int64_t i = 0; i < len; ++i) dst[i] = Cplx(re[i], 0.0);
  } else if (im != nullptr) {
    for (int64_t i = 0; i < len; ++i) dst[i] = Cplx(0.0, im[i]);
  } else {
    m.setZero();
  }
  return m;
}

inline MatXd unpack_real_mat(const double* re, int64_t rows, int64_t cols) {
  MatXd m(rows, cols);
  const int64_t len = rows * cols;
  if (len == 0) return m;
  if (re != nullptr) {
    std::copy_n(re, len, m.data());
  } else {
    m.setZero();
  }
  return m;
}

inline void pack_mat(const MatXcd& m, double* re, double* im) {
  const int64_t len = m.size();
  const Cplx* src = m.data();
  for (int64_t i = 0; i < len; ++i) {
    re[i] = src[i].real();
    im[i] = src[i].imag();
  }
}

inline void accum_mat(const MatXcd& g, double* re_adj, double* im_adj) {
  const int64_t len = g.size();
  const Cplx* src = g.data();
  if (re_adj != nullptr) {
    for (int64_t i = 0; i < len; ++i) re_adj[i] += src[i].real();
  }
  if (im_adj != nullptr) {
    for (int64_t i = 0; i < len; ++i) im_adj[i] += src[i].imag();
  }
}

inline void accum_mat_real(const MatXcd& g, double* re_adj) {
  if (re_adj == nullptr) return;
  const int64_t len = g.size();
  const Cplx* src = g.data();
  for (int64_t i = 0; i < len; ++i) re_adj[i] += src[i].real();
}

inline void pack_vec(const VecXcd& v, double* re, double* im) {
  const int64_t len = v.size();
  const Cplx* src = v.data();
  for (int64_t i = 0; i < len; ++i) {
    re[i] = src[i].real();
    im[i] = src[i].imag();
  }
}

inline VecXcd unpack_vec(const double* re, const double* im, int64_t len) {
  VecXcd v(len);
  if (len == 0) return v;
  Cplx* dst = v.data();
  for (int64_t i = 0; i < len; ++i) {
    dst[i] = Cplx(re ? re[i] : 0.0, im ? im[i] : 0.0);
  }
  return v;
}

inline double spectral_tol(const MatXcd& a, const MatXcd& b) {
  const double a_max = a.size() > 0 ? a.cwiseAbs().maxCoeff() : 0.0;
  const double b_max = b.size() > 0 ? b.cwiseAbs().maxCoeff() : 0.0;
  const double scale = std::max(1.0, a_max + b_max);
  return 64.0 * std::numeric_limits<double>::epsilon() * scale;
}

}  // namespace stanli::cx_linalg

#endif  // STANLI_KERNELS_COMPLEX_LINALG_COMMON_HPP
