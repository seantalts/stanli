// Shared by the gaussian_dlm_obs_lpdf kernel pieces: dlm_obs.cpp (the kernel
// entry points and the non-finite fallback), dlm_obs_mat.cpp (the filter for a
// matrix V) and dlm_obs_vec.cpp (the sequential filter for a vector V). The
// kernel was one translation unit; it is split so that no piece needs more
// than about 3 GB to compile under GCC -g -O2 (the CRAN flags). The pieces
// share these helpers and the DlmDims type by name, in stanli::dlm.
#ifndef STANLI_KERNELS_DLM_OBS_IMPL_HPP
#define STANLI_KERNELS_DLM_OBS_IMPL_HPP

#include "dlm_obs.hpp"

#include <stanli/builtin_registry.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/err/check_nonnegative.hpp>
#include <stan/math/prim/err/check_not_nan.hpp>
#include <stan/math/prim/err/check_pos_semidefinite.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <stan/math/prim/err/throw_domain_error.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace dlm {

static constexpr const char* kDlmFn = "gaussian_dlm_obs_lpdf";

struct DlmDims {
  int64_t r = 0;
  int64_t T = 0;
  int64_t n = 0;
  bool v_matrix = false;
  bool propto = false;
  bool active = false;
  bool include_const = true;
  bool include_body = true;
  int64_t v_size = 0;
  int64_t packed_len = 0;
};

inline bool mul_overflow(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0) return true;
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) return true;
  *out = a * b;
  return false;
}

inline bool add_overflow(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0) return true;
  if (b > std::numeric_limits<int64_t>::max() - a) return true;
  *out = a + b;
  return false;
}

inline DlmDims parse_dims_or_throw(const KernelCtx& ctx) {
  if (ctx.n_in != 2 || ctx.n_idata < 4 || ctx.idata == nullptr) {
    throw std::invalid_argument(
        "gaussian_dlm_obs_lpdf: invalid kernel context");
  }
  DlmDims d;
  d.r = ctx.idata[0];
  d.T = ctx.idata[1];
  d.n = ctx.idata[2];
  d.v_matrix = ctx.idata[3] != 0;
  d.propto = (ctx.variant & 1u) != 0;
  d.active = (ctx.variant & kMatrixActiveForward) != 0;
  d.include_const = !d.propto;
  d.include_body = !d.propto || d.active;

  if (d.r < 0 || d.T < 0 || d.n < 0) {
    throw std::invalid_argument(
        "gaussian_dlm_obs_lpdf: negative matrix dimension");
  }
  int64_t y_len = 0;
  int64_t nr = 0;
  int64_t nn = 0;
  int64_t rr = 0;
  if (mul_overflow(d.r, d.T, &y_len) || mul_overflow(d.n, d.r, &nr) ||
      mul_overflow(d.n, d.n, &nn) || mul_overflow(d.r, d.r, &rr)) {
    throw std::invalid_argument(
        "gaussian_dlm_obs_lpdf: matrix dimension overflow");
  }
  d.v_size = d.v_matrix ? rr : d.r;

  int64_t total = nr;
  if (add_overflow(total, nn, &total) ||
      add_overflow(total, d.v_size, &total) ||
      add_overflow(total, nn, &total) || add_overflow(total, d.n, &total) ||
      add_overflow(total, nn, &total)) {
    throw std::invalid_argument(
        "gaussian_dlm_obs_lpdf: packed parameter size overflow");
  }
  d.packed_len = total;

  if (ctx.in[0].len != y_len || ctx.in[1].len != d.packed_len) {
    throw std::invalid_argument(
        "gaussian_dlm_obs_lpdf: input buffer size does not match dimensions");
  }
  return d;
}

inline int64_t mat_per_step(int64_t n, int64_t r) {
  // Layout per step t:
  //   m_t (n), C_t (n*n), a_t (n), u_t (r), R_t (n*n), Q_inv_t (r*r), A_t (n*r)
  return 2 * n + r + 2 * n * n + r * r + n * r;
}

inline int64_t vec_per_sub(int64_t n) {
  // Layout per (i, j):
  //   m_j (n), C_j (n*n), Q_j (1), Q_inv_j (1), e_j (1), A_j (n)
  return 2 * n + n * n + 3;
}

inline int64_t vec_per_step(int64_t n, int64_t r) {
  // Layout per step i:
  //   m_prev (n), C_prev (n*n), followed by r sub-steps of vec_per_sub(n)
  return n + n * n + r * vec_per_sub(n);
}

template <typename Derived>
inline void symmetrize_inplace(Eigen::MatrixBase<Derived>& m) {
  const Eigen::Index k = m.rows();
  for (Eigen::Index c = 0; c < k; ++c) {
    for (Eigen::Index r = c + 1; r < k; ++r) {
      const double avg = 0.5 * (m(r, c) + m(c, r));
      m(r, c) = avg;
      m(c, r) = avg;
    }
  }
}

inline void check_psd_fast(const char* name, const double* data, int64_t k) {
  if (k == 1) {
    const double v = data[0];
    if (std::isnan(v)) {
      stan::math::throw_domain_error(kDlmFn, name, v, "is nan");
    }
    if (!(v >= 0.0)) {
      stan::math::throw_domain_error(kDlmFn, name,
                                     "is not positive semi-definite.", "");
    }
    return;
  }
  double dummy = 0.0;
  const Eigen::Map<const Eigen::MatrixXd> m(k > 0 ? data : &dummy, k, k);
  if (k == 2) {
    stan::math::check_symmetric(kDlmFn, name, m);
    stan::math::check_not_nan(kDlmFn, name, m);
    const Eigen::Matrix2d mat = m;
    const Eigen::LDLT<Eigen::Matrix2d> ldlt(mat);
    if (ldlt.info() != Eigen::Success || (ldlt.vectorD().array() < 0.0).any()) {
      stan::math::throw_domain_error(kDlmFn, name,
                                     "is not positive semi-definite.", "");
    }
    return;
  }
  if (k == 3) {
    stan::math::check_symmetric(kDlmFn, name, m);
    stan::math::check_not_nan(kDlmFn, name, m);
    const Eigen::Matrix3d mat = m;
    const Eigen::LDLT<Eigen::Matrix3d> ldlt(mat);
    if (ldlt.info() != Eigen::Success || (ldlt.vectorD().array() < 0.0).any()) {
      stan::math::throw_domain_error(kDlmFn, name,
                                     "is not positive semi-definite.", "");
    }
    return;
  }
  stan::math::check_pos_semidefinite(kDlmFn, name, m);
}

inline void validate_inputs(const DlmDims& d, const double* y_ptr,
                            const double* F_ptr, const double* G_ptr,
                            const double* V_ptr, const double* W_ptr,
                            const double* m0_ptr, const double* C0_ptr) {
  double dummy = 0.0;
  const Eigen::Map<const Eigen::MatrixXd> y(d.r * d.T > 0 ? y_ptr : &dummy, d.r,
                                            d.T);
  const Eigen::Map<const Eigen::MatrixXd> F(d.n * d.r > 0 ? F_ptr : &dummy, d.n,
                                            d.r);
  const Eigen::Map<const Eigen::MatrixXd> G(d.n * d.n > 0 ? G_ptr : &dummy, d.n,
                                            d.n);
  const Eigen::Map<const Eigen::MatrixXd> W(d.n * d.n > 0 ? W_ptr : &dummy, d.n,
                                            d.n);
  const Eigen::Map<const Eigen::VectorXd> m0(d.n > 0 ? m0_ptr : &dummy, d.n);
  const Eigen::Map<const Eigen::MatrixXd> C0(d.n * d.n > 0 ? C0_ptr : &dummy,
                                             d.n, d.n);

  stan::math::check_finite(kDlmFn, "y", y);
  stan::math::check_finite(kDlmFn, "F", F);
  stan::math::check_finite(kDlmFn, "G", G);
  if (d.v_matrix) {
    const Eigen::Map<const Eigen::MatrixXd> V(d.r * d.r > 0 ? V_ptr : &dummy,
                                              d.r, d.r);
    stan::math::check_finite(kDlmFn, "V", V);
    check_psd_fast("V", V_ptr, d.r);
    stan::math::check_finite(kDlmFn, "W", W);
    check_psd_fast("W", W_ptr, d.n);
    stan::math::check_finite(kDlmFn, "m0", m0);
    check_psd_fast("C0", C0_ptr, d.n);
    stan::math::check_finite(kDlmFn, "C0", C0);
  } else {
    const Eigen::Map<const Eigen::VectorXd> V(d.r > 0 ? V_ptr : &dummy, d.r);
    stan::math::check_nonnegative(kDlmFn, "V", V);
    stan::math::check_finite(kDlmFn, "V", V);
    check_psd_fast("W", W_ptr, d.n);
    stan::math::check_finite(kDlmFn, "W", W);
    stan::math::check_finite(kDlmFn, "m0", m0);
    check_psd_fast("C0", C0_ptr, d.n);
    stan::math::check_finite(kDlmFn, "C0", C0);
  }
}

// The filters, dispatched on the state and observation sizes. Each takes the
// unpacked arguments of gaussian_dlm_obs_fwd or gaussian_dlm_obs_bwd.
double mat_forward(KernelCtx& ctx, const DlmDims& d, bool need_stash,
                   const double* y_ptr, const double* F_ptr,
                   const double* G_ptr, const double* V_ptr,
                   const double* W_ptr, const double* m0_ptr,
                   const double* C0_ptr);
double vec_forward(KernelCtx& ctx, const DlmDims& d, bool need_stash,
                   const double* y_ptr, const double* F_ptr,
                   const double* G_ptr, const double* V_ptr,
                   const double* W_ptr, const double* m0_ptr,
                   const double* C0_ptr);
void mat_backward(KernelCtx& ctx, const DlmDims& d, const double* F_ptr,
                  const double* G_ptr);
void vec_backward(KernelCtx& ctx, const DlmDims& d, const double* F_ptr,
                  const double* G_ptr);

}  // namespace dlm
}  // namespace stanli

#endif  // STANLI_KERNELS_DLM_OBS_IMPL_HPP
