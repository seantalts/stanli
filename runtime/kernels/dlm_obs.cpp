#include "dlm_obs.hpp"

#include <stanli/builtin_registry.hpp>
#include <stanli/legacy.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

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

// Non-finite fallback (mirrors log_det_spd_bwd / norm2_bwd in library_fns.cpp):
// only reached when out_adj or forward output is non-finite (e.g., NaN/Inf).
void gaussian_dlm_obs_bwd_fallback(KernelCtx& ctx, const DlmDims& d) {
  using stan::math::var;
  using MatV = Eigen::Matrix<var, Eigen::Dynamic, Eigen::Dynamic>;
  using VecV = Eigen::Matrix<var, Eigen::Dynamic, 1>;
  nary_bwd(ctx, [&](std::vector<VecV>& xs) {
    const var* packed = xs[1].data();
    const MatV y = Eigen::Map<const MatV>(xs[0].data(), d.r, d.T);
    const MatV F = Eigen::Map<const MatV>(packed, d.n, d.r);
    packed += d.n * d.r;
    const MatV G = Eigen::Map<const MatV>(packed, d.n, d.n);
    packed += d.n * d.n;
    const var* v = packed;
    packed += d.v_size;
    const MatV W = Eigen::Map<const MatV>(packed, d.n, d.n);
    packed += d.n * d.n;
    const VecV m0 = Eigen::Map<const VecV>(packed, d.n);
    packed += d.n;
    const MatV C0 = Eigen::Map<const MatV>(packed, d.n, d.n);
    const auto call = [&](const auto& V) {
      return d.propto ? stan::math::gaussian_dlm_obs_lpdf<true>(y, F, G, V, W,
                                                                m0, C0)
                      : stan::math::gaussian_dlm_obs_lpdf<false>(y, F, G, V, W,
                                                                 m0, C0);
    };
    return d.v_matrix ? call(MatV(Eigen::Map<const MatV>(v, d.r, d.r)))
                      : call(VecV(Eigen::Map<const VecV>(v, d.r)));
  });
}

[[noreturn]] void throw_inverse_spd_not_pd_1x1(double q) {
  if (q < 0.0) {
    stan::math::throw_domain_error("invese_spd", "matrix not positive definite",
                                   "", "");
  }
  const Eigen::Matrix<double, 1, 1> diag =
      Eigen::Matrix<double, 1, 1>::Constant(q);
  stan::math::check_positive("inverse_spd", "matrix not positive definite",
                             diag);
  stan::math::throw_domain_error("invese_spd", "matrix not positive definite",
                                 "", "");
  // Stan Math does not declare throw_domain_error [[noreturn]].
  throw std::logic_error("throw_domain_error returned");
}

// ============================================================================
// Matrix V overload: scalar fast path (n == 1, r == 1)
// ============================================================================
double forward_mat_1x1(int64_t T, bool include_const, bool need_stash,
                       const double* y, double F, double G, double V, double W,
                       double m0, double C0, double* stash) {
  double lp = include_const
                  ? -(stan::math::HALF_LOG_TWO_PI * static_cast<double>(T))
                  : 0.0;
  double m = m0;
  double C = C0;

  for (int64_t t = 0; t < T; ++t) {
    const double m_prev = m;
    const double C_prev = C;
    const double a = G * m_prev;
    const double R = (G * C_prev) * G + W;
    const double f = F * a;
    const double Q = (F * R) * F + V;
    if (!(Q > 0.0)) throw_inverse_spd_not_pd_1x1(Q);
    if (Q <= 1e-16) {
      stan::math::throw_domain_error("log_determinant_spd", "matrix argument",
                                     0.0, "matrix is negative definite");
    }
    const double Q_inv = 1.0 / Q;
    const double e = y[t] - f;
    const double A = (R * F) * Q_inv;
    const double u = Q_inv * e;
    if (need_stash) {
      // Matches mat_per_step(1, 1) = 7 layout: m, C, a, u, R, Q_inv, A.
      stash[0] = m_prev;
      stash[1] = C_prev;
      stash[2] = a;
      stash[3] = u;
      stash[4] = R;
      stash[5] = Q_inv;
      stash[6] = A;
      stash += 7;
    }
    if (t + 1 < T) {
      m = a + A * e;
      C = R - (A * Q) * A;
    }
    lp -= 0.5 * (std::log(Q) + e * u);
  }
  return lp;
}

void backward_mat_1x1(int64_t T, double out_adj, double F, double G,
                      const double* stash, double* y_adj, double* packed_adj) {
  const bool need_y = y_adj != nullptr;
  const bool need_packed = packed_adj != nullptr;
  const double h = -0.5 * out_adj;

  double bar_m = 0.0;
  if (!need_packed) {
    for (int64_t t = T - 1; t >= 0; --t) {
      const double* s = stash + t * 7;
      const double u = s[3];
      const double A = s[6];
      const double bar_e = A * bar_m - out_adj * u;
      y_adj[t] += bar_e;
      const double bar_a = bar_m - F * bar_e;
      bar_m = G * bar_a;
    }
    return;
  }

  double bar_C = 0.0;
  double bar_F = 0.0;
  double bar_G = 0.0;
  double bar_V = 0.0;
  double bar_W = 0.0;

  for (int64_t t = T - 1; t >= 0; --t) {
    const double* s = stash + t * 7;
    const double m_t = s[0];
    const double C_t = s[1];
    const double a_t = s[2];
    const double u_t = s[3];
    const double R_t = s[4];
    const double Q_inv = s[5];
    const double A_t = s[6];

    const double v = A_t * bar_m;
    const double bar_e = v - out_adj * u_t;
    if (need_y) y_adj[t] += bar_e;

    const double bar_P = bar_m * u_t - 2.0 * bar_C * A_t;
    const double bar_Q = h * (Q_inv - u_t * u_t) - v * u_t + A_t * bar_C * A_t;
    bar_V += bar_Q;

    bar_F += R_t * (bar_P + 2.0 * F * bar_Q) - a_t * bar_e;
    const double bar_a = bar_m - F * bar_e;

    const double bar_R = bar_C + (bar_P + F * bar_Q) * F;
    bar_W += bar_R;
    bar_G += 2.0 * bar_R * (G * C_t) + bar_a * m_t;
    bar_C = (G * bar_R) * G;
    bar_m = G * bar_a;
  }

  // Packed order: F (1), G (1), V (1), W (1), m0 (1), C0 (1).
  packed_adj[0] += bar_F;
  packed_adj[1] += bar_G;
  packed_adj[2] += bar_V;
  packed_adj[3] += bar_W;
  packed_adj[4] += bar_m;
  packed_adj[5] += bar_C;
}

// ============================================================================
// Matrix V overload: general / fixed-size Eigen path
// ============================================================================
template <int N, int R>
double forward_mat(int64_t n, int64_t r, int64_t T, bool include_const,
                   bool need_stash, const double* y_ptr, const double* F_ptr,
                   const double* G_ptr, const double* V_ptr,
                   const double* W_ptr, const double* m0_ptr,
                   const double* C0_ptr, double* stash) {
  using MatNN = Eigen::Matrix<double, N, N>;
  using MatNR = Eigen::Matrix<double, N, R>;
  using MatRN = Eigen::Matrix<double, R, N>;
  using MatRR = Eigen::Matrix<double, R, R>;
  using VecN = Eigen::Matrix<double, N, 1>;
  using VecR = Eigen::Matrix<double, R, 1>;

  const Eigen::Map<const Eigen::Matrix<double, R, Eigen::Dynamic>> y(y_ptr, r,
                                                                     T);
  const Eigen::Map<const MatNR> F(F_ptr, n, r);
  const Eigen::Map<const MatNN> G(G_ptr, n, n);
  const Eigen::Map<const MatRR> V(V_ptr, r, r);
  const Eigen::Map<const MatNN> W(W_ptr, n, n);
  const Eigen::Map<const VecN> m0(m0_ptr, n);
  const Eigen::Map<const MatNN> C0(C0_ptr, n, n);

  double lp = include_const ? -(stan::math::HALF_LOG_TWO_PI *
                                static_cast<double>(r) * static_cast<double>(T))
                            : 0.0;

  VecN m = m0;
  MatNN C = C0;
  VecN a(n);
  MatNN tmp_nn(n, n);
  MatNN R_mat(n, n);
  VecR f(r);
  VecR e(r);
  VecR u(r);
  MatRN tmp_rn(r, n);
  MatRR Q(r, r);
  MatRR Q_sym(r, r);
  MatRR Q_inv(r, r);
  MatNR P(n, r);
  MatNR A(n, r);
  MatNR tmp_nr(n, r);
  Eigen::LDLT<MatRR> ldlt(r);

  const int64_t nn = n * n;
  const int64_t rr = r * r;
  const int64_t nr = n * r;

  for (int64_t t = 0; t < T; ++t) {
    if (need_stash) {
      std::memcpy(stash, m.data(), static_cast<size_t>(n) * sizeof(double));
      stash += n;
      std::memcpy(stash, C.data(), static_cast<size_t>(nn) * sizeof(double));
      stash += nn;
    }

    // Predict state: a_t = G * m_{t-1}, R_t = sym(G * C_{t-1} * G') + W
    a.noalias() = G * m;
    tmp_nn.noalias() = G * C;
    R_mat.noalias() = tmp_nn * G.transpose();
    symmetrize_inplace(R_mat);
    R_mat += W;

    // Predict observation: f_t = F' * a_t, Q_t = sym(F' * R_t * F) + V
    f.noalias() = F.transpose() * a;
    tmp_rn.noalias() = F.transpose() * R_mat;
    Q.noalias() = tmp_rn * F;
    symmetrize_inplace(Q);
    Q += V;

    // Invert Q_t and compute log|Q_t| from one LDLT factorization.
    double log_det = 0.0;
    if constexpr (R == 1) {
      const double q = Q(0, 0);
      if (!(q > 0.0)) throw_inverse_spd_not_pd_1x1(q);
      if (q <= 1e-16) {
        stan::math::throw_domain_error("log_determinant_spd", "matrix argument",
                                       0.0, "matrix is negative definite");
      }
      Q_inv(0, 0) = 1.0 / q;
      log_det = std::log(q);
    } else {
      Q_sym = Q;
      symmetrize_inplace(Q_sym);
      ldlt.compute(Q_sym);
      if (ldlt.info() != Eigen::Success) {
        stan::math::throw_domain_error("invese_spd", "LDLT factor failed", "",
                                       "");
      }
      if (!ldlt.isPositive()) {
        stan::math::throw_domain_error("invese_spd",
                                       "matrix not positive definite", "", "");
      }
      const auto diag = ldlt.vectorD();
      for (Eigen::Index k = 0; k < r; ++k) {
        const double dk = diag[k];
        if (!(dk > 0.0)) {
          stan::math::check_positive("inverse_spd",
                                     "matrix not positive definite", diag);
        }
        if (dk <= 1e-16) {
          stan::math::throw_domain_error("log_determinant_spd",
                                         "matrix argument", 0.0,
                                         "matrix is negative definite");
        }
        log_det += std::log(dk);
      }
      Q_inv.setIdentity(r, r);
      ldlt.solveInPlace(Q_inv);
    }

    // Filtered state: e_t = y_t - f_t, A_t = R_t * F * Q_t^{-1}
    e.noalias() = y.col(t) - f;
    P.noalias() = R_mat * F;
    A.noalias() = P * Q_inv;
    u.noalias() = Q_inv * e;

    if (need_stash) {
      std::memcpy(stash, a.data(), static_cast<size_t>(n) * sizeof(double));
      stash += n;
      std::memcpy(stash, u.data(), static_cast<size_t>(r) * sizeof(double));
      stash += r;
      std::memcpy(stash, R_mat.data(),
                  static_cast<size_t>(nn) * sizeof(double));
      stash += nn;
      std::memcpy(stash, Q_inv.data(),
                  static_cast<size_t>(rr) * sizeof(double));
      stash += rr;
      std::memcpy(stash, A.data(), static_cast<size_t>(nr) * sizeof(double));
      stash += nr;
    }

    if (t + 1 < T) {
      m.noalias() = a + A * e;
      tmp_nr.noalias() = A * Q;
      tmp_nn.noalias() = tmp_nr * A.transpose();
      symmetrize_inplace(tmp_nn);
      C.noalias() = R_mat - tmp_nn;
    }

    lp -= 0.5 * (log_det + e.dot(u));
  }
  return lp;
}

template <int N, int R>
void backward_mat(int64_t n, int64_t r, int64_t T, double out_adj,
                  const double* F_ptr, const double* G_ptr, const double* stash,
                  double* y_adj_ptr, double* packed_adj_ptr) {
  using MatNN = Eigen::Matrix<double, N, N>;
  using MatNR = Eigen::Matrix<double, N, R>;
  using MatRN = Eigen::Matrix<double, R, N>;
  using MatRR = Eigen::Matrix<double, R, R>;
  using VecN = Eigen::Matrix<double, N, 1>;
  using VecR = Eigen::Matrix<double, R, 1>;

  const bool need_y = y_adj_ptr != nullptr;
  const bool need_packed = packed_adj_ptr != nullptr;

  const Eigen::Map<const MatNR> F(F_ptr, n, r);
  const Eigen::Map<const MatNN> G(G_ptr, n, n);

  const int64_t nn = n * n;
  const int64_t rr = r * r;
  const int64_t per_step = mat_per_step(n, r);
  const int64_t off_C = n;
  const int64_t off_a = n + nn;
  const int64_t off_u = 2 * n + nn;
  const int64_t off_R = 2 * n + nn + r;
  const int64_t off_Qinv = 2 * n + 2 * nn + r;
  const int64_t off_A = 2 * n + 2 * nn + r + rr;

  VecN bar_m = VecN::Zero(n);
  VecR bar_e(r);
  VecN bar_a(n);

  if (!need_packed) {
    Eigen::Map<Eigen::Matrix<double, R, Eigen::Dynamic>> y_adj(y_adj_ptr, r, T);
    for (int64_t t = T - 1; t >= 0; --t) {
      const double* s = stash + t * per_step;
      const Eigen::Map<const VecR> u(s + off_u, r);
      const Eigen::Map<const MatNR> A(s + off_A, n, r);
      bar_e.noalias() = A.transpose() * bar_m;
      bar_e.noalias() -= out_adj * u;
      y_adj.col(t).noalias() += bar_e;
      bar_a.noalias() = bar_m - F * bar_e;
      bar_m.noalias() = G.transpose() * bar_a;
    }
    return;
  }

  const double h = -0.5 * out_adj;
  MatNN bar_C = MatNN::Zero(n, n);
  MatNR bar_F = MatNR::Zero(n, r);
  MatNN bar_G = MatNN::Zero(n, n);
  MatRR bar_V = MatRR::Zero(r, r);
  MatNN bar_W = MatNN::Zero(n, n);

  VecR v(r);
  MatNN S_C(n, n);
  MatNN bar_R(n, n);
  MatNN tmp_nn(n, n);
  MatNN tmp_nn2(n, n);
  MatNR bar_P(n, r);
  MatNR tmp_nr(n, r);
  MatRN tmp_rn(r, n);
  MatRR M(r, r);
  MatRR bar_Q(r, r);
  MatRR bar_Q_2sym(r, r);

  double dummy = 0.0;
  Eigen::Map<Eigen::Matrix<double, R, Eigen::Dynamic>> y_adj(
      need_y ? y_adj_ptr : &dummy, r, need_y ? T : 0);

  for (int64_t t = T - 1; t >= 0; --t) {
    const double* s = stash + t * per_step;
    const Eigen::Map<const VecN> m_t(s, n);
    const Eigen::Map<const MatNN> C_t(s + off_C, n, n);
    const Eigen::Map<const VecN> a_t(s + off_a, n);
    const Eigen::Map<const VecR> u_t(s + off_u, r);
    const Eigen::Map<const MatNN> R_t(s + off_R, n, n);
    const Eigen::Map<const MatRR> Q_inv(s + off_Qinv, r, r);
    const Eigen::Map<const MatNR> A_t(s + off_A, n, r);

    v.noalias() = A_t.transpose() * bar_m;
    bar_e.noalias() = v - out_adj * u_t;
    if (need_y) y_adj.col(t).noalias() += bar_e;

    S_C.noalias() = 0.5 * (bar_C + bar_C.transpose());
    bar_P.noalias() = bar_m * u_t.transpose();
    tmp_nr.noalias() = S_C * A_t;
    bar_P.noalias() -= 2.0 * tmp_nr;

    tmp_rn.noalias() = A_t.transpose() * bar_C;
    M.noalias() = tmp_rn * A_t;
    bar_Q.noalias() = h * Q_inv;
    bar_Q.noalias() -= h * (u_t * u_t.transpose());
    bar_Q.noalias() -= 0.5 * (v * u_t.transpose() + u_t * v.transpose());
    bar_Q.noalias() += M.transpose();
    bar_V.noalias() += bar_Q;

    bar_Q_2sym.noalias() = bar_Q + bar_Q.transpose();
    tmp_nr.noalias() = F * bar_Q_2sym;
    tmp_nr.noalias() += bar_P;
    bar_F.noalias() += R_t * tmp_nr;
    bar_F.noalias() -= a_t * bar_e.transpose();

    bar_a.noalias() = bar_m - F * bar_e;

    tmp_nr.noalias() = F * bar_Q;
    tmp_nr.noalias() += bar_P;
    bar_R = bar_C;
    bar_R.noalias() += tmp_nr * F.transpose();
    bar_W.noalias() += bar_R;

    tmp_nn.noalias() = bar_R + bar_R.transpose();
    tmp_nn2.noalias() = G * C_t;
    bar_G.noalias() += tmp_nn * tmp_nn2;
    bar_G.noalias() += bar_a * m_t.transpose();

    tmp_nn.noalias() = G.transpose() * bar_R;
    bar_C.noalias() = tmp_nn * G;
    bar_m.noalias() = G.transpose() * bar_a;
  }

  double* p = packed_adj_ptr;
  Eigen::Map<MatNR>(p, n, r).noalias() += bar_F;
  p += n * r;
  Eigen::Map<MatNN>(p, n, n).noalias() += bar_G;
  p += nn;
  Eigen::Map<MatRR>(p, r, r).noalias() += bar_V;
  p += rr;
  Eigen::Map<MatNN>(p, n, n).noalias() += bar_W;
  p += nn;
  Eigen::Map<VecN>(p, n).noalias() += bar_m;
  p += n;
  Eigen::Map<MatNN>(p, n, n).noalias() += bar_C;
}

// ============================================================================
// Vector V overload (sequential filter): scalar state fast path (n == 1)
// ============================================================================
double forward_vec_n1(int64_t r, int64_t T, bool include_const, bool need_stash,
                      const double* y, const double* F, double G,
                      const double* V, double W, double m0, double C0,
                      double* stash) {
  double lp = include_const ? -(stan::math::HALF_LOG_TWO_PI *
                                static_cast<double>(r) * static_cast<double>(T))
                            : 0.0;
  double m = m0;
  double C = C0;

  for (int64_t i = 0; i < T; ++i) {
    if (need_stash) {
      stash[0] = m;
      stash[1] = C;
      stash += 2;
    }
    m = G * m;
    C = (G * C) * G + W;
    const double* y_col = y + i * r;
    for (int64_t j = 0; j < r; ++j) {
      const double Fj = F[j];
      const double f = Fj * m;
      const double p = C * Fj;
      const double Q = Fj * p + V[j];
      if (i == 0) stan::math::check_positive(kDlmFn, "Q0", Q);
      const double Q_inv = 1.0 / Q;
      const double e = y_col[j] - f;
      const double A = p * Q_inv;
      if (need_stash) {
        // Matches vec_per_sub(1) = 6 layout: m_j, C_j, Q_j, Q_inv, e_j, A.
        stash[0] = m;
        stash[1] = C;
        stash[2] = Q;
        stash[3] = Q_inv;
        stash[4] = e;
        stash[5] = A;
        stash += 6;
      }
      if (i + 1 < T || j + 1 < r) {
        m += A * e;
        C -= Q * (A * A);
      }
      lp -= 0.5 * (std::log(Q) + (e * e) * Q_inv);
    }
  }
  return lp;
}

void backward_vec_n1(int64_t r, int64_t T, double out_adj, const double* F,
                     double G, const double* stash, double* y_adj,
                     double* packed_adj) {
  const bool need_y = y_adj != nullptr;
  const bool need_packed = packed_adj != nullptr;
  const int64_t per_step = vec_per_step(1, r);

  double bar_m = 0.0;
  if (!need_packed) {
    const double h = -0.5 * out_adj;
    for (int64_t i = T - 1; i >= 0; --i) {
      const double* sub_base = stash + i * per_step + 2;
      double* y_col_adj = y_adj + i * r;
      for (int64_t j = r - 1; j >= 0; --j) {
        const double* sj = sub_base + j * 6;
        const double Q_inv = sj[3];
        const double e = sj[4];
        const double A = sj[5];
        const double bar_e = (h * Q_inv) * (2.0 * e) + A * bar_m;
        y_col_adj[j] += bar_e;
        bar_m -= bar_e * F[j];
      }
      bar_m = G * bar_m;
    }
    return;
  }

  const double h = -0.5 * out_adj;
  double bar_C = 0.0;
  double bar_G = 0.0;
  double bar_W = 0.0;

  // Stack-allocated accumulators for common small r; heap fallback for large r.
  double stack_F[16];
  double stack_V[16];
  std::vector<double> heap_F;
  std::vector<double> heap_V;
  double* bar_F = stack_F;
  double* bar_V = stack_V;
  if (r <= 16) {
    std::fill_n(bar_F, r, 0.0);
    std::fill_n(bar_V, r, 0.0);
  } else {
    heap_F.assign(static_cast<size_t>(r), 0.0);
    heap_V.assign(static_cast<size_t>(r), 0.0);
    bar_F = heap_F.data();
    bar_V = heap_V.data();
  }

  for (int64_t i = T - 1; i >= 0; --i) {
    const double* step_base = stash + i * per_step;
    const double* sub_base = step_base + 2;
    double* y_col_adj = need_y ? y_adj + i * r : nullptr;
    for (int64_t j = r - 1; j >= 0; --j) {
      const double* sj = sub_base + j * 6;
      const double m_j = sj[0];
      const double C_j = sj[1];
      const double Q = sj[2];
      const double Q_inv = sj[3];
      const double e = sj[4];
      const double A = sj[5];
      const double Fj = F[j];

      // Mirror Stan Math's reverse-mode operation order to stay within ULP
      // bounds across long time series (T ~ 2500).
      double bar_Q = h / Q;
      double bar_e = (h * Q_inv) * (2.0 * e);
      double bar_Qinv = h * (e * e);

      bar_Q -= bar_C * (A * A);
      double bar_A = (-bar_C * Q) * (2.0 * A);

      bar_A += bar_m * e;
      bar_e += bar_m * A;

      const double p = C_j * Fj;
      const double bar_p = bar_A * Q_inv;
      bar_Qinv += bar_A * p;
      bar_C += bar_p * Fj;
      bar_F[j] += bar_p * C_j;

      if (need_y) y_col_adj[j] += bar_e;
      const double bar_f = -bar_e;

      bar_Q -= bar_Qinv / (Q * Q);

      bar_V[j] += bar_Q;
      // Match rev/fun/trace_quad_form.hpp:45,51 left-to-right association:
      // (bar_Q * Fj) * Fj avoids a 1-ULP divergence under stiff C0/V
      // cancellation (e.g. C0=1e7, V~1e-5).
      bar_C += (bar_Q * Fj) * Fj;
      bar_F[j] += (bar_Q * (C_j + C_j)) * Fj;

      bar_F[j] += bar_f * m_j;
      bar_m += bar_f * Fj;
    }
    const double m_prev = step_base[0];
    const double C_prev = step_base[1];
    bar_W += bar_C;
    const double g_term = (C_prev * G) * bar_C;
    bar_G += g_term + g_term;
    bar_G += bar_m * m_prev;
    bar_C = (G * bar_C) * G;
    bar_m = G * bar_m;
  }

  // Packed order for n == 1, vector V:
  //   F (r), G (1), V (r), W (1), m0 (1), C0 (1).
  double* F_adj = packed_adj;
  double* G_adj = F_adj + r;
  double* V_adj = G_adj + 1;
  double* W_adj = V_adj + r;
  double* m0_adj = W_adj + 1;
  double* C0_adj = m0_adj + 1;
  for (int64_t j = 0; j < r; ++j) F_adj[j] += bar_F[j];
  *G_adj += bar_G;
  for (int64_t j = 0; j < r; ++j) V_adj[j] += bar_V[j];
  *W_adj += bar_W;
  *m0_adj += bar_m;
  *C0_adj += bar_C;
}

// ============================================================================
// Vector V overload (sequential filter): general / fixed-size Eigen path
// ============================================================================
template <int N>
double forward_vec(int64_t n, int64_t r, int64_t T, bool include_const,
                   bool need_stash, const double* y_ptr, const double* F_ptr,
                   const double* G_ptr, const double* V_ptr,
                   const double* W_ptr, const double* m0_ptr,
                   const double* C0_ptr, double* stash) {
  using MatNN = Eigen::Matrix<double, N, N>;
  using MatNR = Eigen::Matrix<double, N, Eigen::Dynamic>;
  using VecN = Eigen::Matrix<double, N, 1>;

  const Eigen::Map<const Eigen::MatrixXd> y(y_ptr, r, T);
  const Eigen::Map<const MatNR> F(F_ptr, n, r);
  const Eigen::Map<const MatNN> G(G_ptr, n, n);
  const Eigen::Map<const Eigen::VectorXd> V(V_ptr, r);
  const Eigen::Map<const MatNN> W(W_ptr, n, n);
  const Eigen::Map<const VecN> m0(m0_ptr, n);
  const Eigen::Map<const MatNN> C0(C0_ptr, n, n);

  double lp = include_const ? -(stan::math::HALF_LOG_TWO_PI *
                                static_cast<double>(r) * static_cast<double>(T))
                            : 0.0;

  VecN m = m0;
  MatNN C = C0;
  MatNN tmp_nn(n, n);
  MatNN R_mat(n, n);
  VecN p(n);
  VecN A(n);
  const int64_t nn = n * n;

  for (int64_t i = 0; i < T; ++i) {
    if (need_stash) {
      std::memcpy(stash, m.data(), static_cast<size_t>(n) * sizeof(double));
      stash += n;
      std::memcpy(stash, C.data(), static_cast<size_t>(nn) * sizeof(double));
      stash += nn;
    }

    p.noalias() = G * m;
    m = p;
    tmp_nn.noalias() = G * C;
    R_mat.noalias() = tmp_nn * G.transpose();
    symmetrize_inplace(R_mat);
    C.noalias() = R_mat + W;

    for (int64_t j = 0; j < r; ++j) {
      const auto Fj = F.col(j);
      const double f = Fj.dot(m);
      p.noalias() = C * Fj;
      const double Q = Fj.dot(p) + V(j);
      if (i == 0) stan::math::check_positive(kDlmFn, "Q0", Q);
      const double Q_inv = 1.0 / Q;
      const double e = y(j, i) - f;
      A.noalias() = p * Q_inv;

      if (need_stash) {
        std::memcpy(stash, m.data(), static_cast<size_t>(n) * sizeof(double));
        stash += n;
        std::memcpy(stash, C.data(), static_cast<size_t>(nn) * sizeof(double));
        stash += nn;
        stash[0] = Q;
        stash[1] = Q_inv;
        stash[2] = e;
        stash += 3;
        std::memcpy(stash, A.data(), static_cast<size_t>(n) * sizeof(double));
        stash += n;
      }

      if (i + 1 < T || j + 1 < r) {
        m.noalias() += A * e;
        tmp_nn.noalias() = A * A.transpose();
        C.noalias() -= Q * tmp_nn;
        symmetrize_inplace(C);
      }
      lp -= 0.5 * (std::log(Q) + (e * e) * Q_inv);
    }
  }
  return lp;
}

template <int N>
void backward_vec(int64_t n, int64_t r, int64_t T, double out_adj,
                  const double* F_ptr, const double* G_ptr, const double* stash,
                  double* y_adj_ptr, double* packed_adj_ptr) {
  using MatNN = Eigen::Matrix<double, N, N>;
  using MatNR = Eigen::Matrix<double, N, Eigen::Dynamic>;
  using VecN = Eigen::Matrix<double, N, 1>;

  const bool need_y = y_adj_ptr != nullptr;
  const bool need_packed = packed_adj_ptr != nullptr;

  const Eigen::Map<const MatNR> F(F_ptr, n, r);
  const Eigen::Map<const MatNN> G(G_ptr, n, n);

  const int64_t nn = n * n;
  const int64_t per_sub = vec_per_sub(n);
  const int64_t per_step = vec_per_step(n, r);
  const int64_t step_hdr = n + nn;
  const int64_t off_C = n;
  const int64_t off_Q = n + nn;
  const int64_t off_Qinv = n + nn + 1;
  const int64_t off_e = n + nn + 2;
  const int64_t off_A = n + nn + 3;

  VecN bar_m = VecN::Zero(n);
  VecN tmp_n(n);

  if (!need_packed) {
    const double h = -0.5 * out_adj;
    Eigen::Map<Eigen::MatrixXd> y_adj(y_adj_ptr, r, T);
    for (int64_t i = T - 1; i >= 0; --i) {
      const double* sub_base = stash + i * per_step + step_hdr;
      for (int64_t j = r - 1; j >= 0; --j) {
        const double* sj = sub_base + j * per_sub;
        const double Q_inv = sj[off_Qinv];
        const double e = sj[off_e];
        const Eigen::Map<const VecN> A_j(sj + off_A, n);
        const double bar_e = (h * Q_inv) * (2.0 * e) + A_j.dot(bar_m);
        y_adj(j, i) += bar_e;
        bar_m.noalias() -= bar_e * F.col(j);
      }
      tmp_n.noalias() = G.transpose() * bar_m;
      bar_m = tmp_n;
    }
    return;
  }

  const double h = -0.5 * out_adj;
  MatNN bar_C = MatNN::Zero(n, n);
  MatNR bar_F = MatNR::Zero(n, r);
  MatNN bar_G = MatNN::Zero(n, n);
  Eigen::VectorXd bar_V = Eigen::VectorXd::Zero(r);
  MatNN bar_W = MatNN::Zero(n, n);

  MatNN S_C(n, n);
  MatNN tmp_nn(n, n);
  MatNN tmp_nn2(n, n);
  VecN bar_p(n);
  VecN bar_A(n);

  double dummy = 0.0;
  Eigen::Map<Eigen::MatrixXd> y_adj(need_y ? y_adj_ptr : &dummy, r,
                                    need_y ? T : 0);

  for (int64_t i = T - 1; i >= 0; --i) {
    const double* step_base = stash + i * per_step;
    const double* sub_base = step_base + step_hdr;
    for (int64_t j = r - 1; j >= 0; --j) {
      const double* sj = sub_base + j * per_sub;
      const Eigen::Map<const VecN> m_j(sj, n);
      const Eigen::Map<const MatNN> C_j(sj + off_C, n, n);
      const double Q = sj[off_Q];
      const double Q_inv = sj[off_Qinv];
      const double e = sj[off_e];
      const Eigen::Map<const VecN> A_j(sj + off_A, n);
      const auto Fj = F.col(j);

      double bar_Q = h / Q;
      double bar_e = (h * Q_inv) * (2.0 * e);
      double bar_Qinv = h * (e * e);

      S_C.noalias() = 0.5 * (bar_C + bar_C.transpose());
      tmp_n.noalias() = S_C * A_j;
      bar_Q -= A_j.dot(tmp_n);
      bar_A.noalias() = (-2.0 * Q) * tmp_n;

      bar_A.noalias() += e * bar_m;
      bar_e += A_j.dot(bar_m);

      tmp_n.noalias() = C_j * Fj;
      bar_p.noalias() = bar_A * Q_inv;
      bar_Qinv += bar_A.dot(tmp_n);

      if (need_y) y_adj(j, i) += bar_e;
      const double bar_f = -bar_e;

      bar_Q -= bar_Qinv / (Q * Q);
      bar_V(j) += bar_Q;

      bar_F.col(j).noalias() += C_j * bar_p;
      bar_F.col(j).noalias() += (2.0 * bar_Q) * tmp_n;
      bar_F.col(j).noalias() += bar_f * m_j;

      bar_C = S_C;
      bar_C.noalias() += bar_p * Fj.transpose();
      bar_C.noalias() += (bar_Q * Fj) * Fj.transpose();
      bar_m.noalias() += bar_f * Fj;
    }

    const Eigen::Map<const VecN> m_prev(step_base, n);
    const Eigen::Map<const MatNN> C_prev(step_base + n, n, n);
    bar_W.noalias() += bar_C;
    tmp_nn.noalias() = bar_C + bar_C.transpose();
    tmp_nn2.noalias() = G * C_prev;
    bar_G.noalias() += tmp_nn * tmp_nn2;
    bar_G.noalias() += bar_m * m_prev.transpose();

    tmp_nn.noalias() = G.transpose() * bar_C;
    bar_C.noalias() = tmp_nn * G;
    tmp_n.noalias() = G.transpose() * bar_m;
    bar_m = tmp_n;
  }

  double* p = packed_adj_ptr;
  Eigen::Map<MatNR>(p, n, r).noalias() += bar_F;
  p += n * r;
  Eigen::Map<MatNN>(p, n, n).noalias() += bar_G;
  p += nn;
  Eigen::Map<Eigen::VectorXd>(p, r).noalias() += bar_V;
  p += r;
  Eigen::Map<MatNN>(p, n, n).noalias() += bar_W;
  p += nn;
  Eigen::Map<VecN>(p, n).noalias() += bar_m;
  p += n;
  Eigen::Map<MatNN>(p, n, n).noalias() += bar_C;
}

}  // namespace

int64_t gaussian_dlm_obs_scratch_size(const KernelShape& shape) {
  if (shape.n_idata < 4 || shape.idata == nullptr) return 0;
  const int64_t r = shape.idata[0];
  const int64_t T = shape.idata[1];
  const int64_t n = shape.idata[2];
  const bool v_matrix = shape.idata[3] != 0;
  const bool propto = (shape.variant & 1u) != 0;
  const bool active = (shape.variant & kMatrixActiveForward) != 0;
  const bool include_body = !propto || active;
  if (!include_body || r <= 0 || T <= 0 || n <= 0) return 0;

  int64_t nn = 0, rr = 0, nr = 0;
  if (mul_overflow(n, n, &nn) || mul_overflow(r, r, &rr) ||
      mul_overflow(n, r, &nr)) {
    throw std::overflow_error("gaussian_dlm_obs_lpdf: scratch size overflow");
  }

  int64_t per_step = 0;
  if (v_matrix) {
    int64_t t1 = 0, t2 = 0, t3 = 0;
    if (mul_overflow(2, n, &t1) || add_overflow(t1, r, &t1) ||
        mul_overflow(2, nn, &t2) || add_overflow(t1, t2, &t3) ||
        add_overflow(t3, rr, &t3) || add_overflow(t3, nr, &per_step)) {
      throw std::overflow_error("gaussian_dlm_obs_lpdf: scratch size overflow");
    }
  } else {
    int64_t sub = 0, rsub = 0, hdr = 0;
    if (mul_overflow(2, n, &sub) || add_overflow(sub, nn, &sub) ||
        add_overflow(sub, 3, &sub) || mul_overflow(r, sub, &rsub) ||
        add_overflow(n, nn, &hdr) || add_overflow(hdr, rsub, &per_step)) {
      throw std::overflow_error("gaussian_dlm_obs_lpdf: scratch size overflow");
    }
  }

  int64_t total = 0;
  if (mul_overflow(T, per_step, &total)) {
    throw std::overflow_error("gaussian_dlm_obs_lpdf: scratch size overflow");
  }
  return total;
}

void gaussian_dlm_obs_fwd(KernelCtx& ctx) {
  const DlmDims d = parse_dims_or_throw(ctx);

  const double* const y_ptr = ctx.in[0].data;
  const double* p = ctx.in[1].data;
  const double* const F_ptr = p;
  p += d.n * d.r;
  const double* const G_ptr = p;
  p += d.n * d.n;
  const double* const V_ptr = p;
  p += d.v_size;
  const double* const W_ptr = p;
  p += d.n * d.n;
  const double* const m0_ptr = p;
  p += d.n;
  const double* const C0_ptr = p;

  validate_inputs(d, y_ptr, F_ptr, G_ptr, V_ptr, W_ptr, m0_ptr, C0_ptr);

  if (d.r == 0 || d.T == 0 || !d.include_body) {
    ctx.out.data[0] = 0.0;
    return;
  }

  const bool need_stash =
      ctx.scratch != nullptr && !values_only(ctx) &&
      !(ctx.eval_state != nullptr && ctx.eval_state->no_reverse);
  double lp = 0.0;

  if (d.v_matrix) {
    if (d.n == 1 && d.r == 1) {
      lp = forward_mat_1x1(d.T, d.include_const, need_stash, y_ptr, F_ptr[0],
                           G_ptr[0], V_ptr[0], W_ptr[0], m0_ptr[0], C0_ptr[0],
                           ctx.scratch);
    } else if (d.n == 2 && d.r == 1) {
      lp = forward_mat<2, 1>(d.n, d.r, d.T, d.include_const, need_stash, y_ptr,
                             F_ptr, G_ptr, V_ptr, W_ptr, m0_ptr, C0_ptr,
                             ctx.scratch);
    } else if (d.n == 2 && d.r == 2) {
      lp = forward_mat<2, 2>(d.n, d.r, d.T, d.include_const, need_stash, y_ptr,
                             F_ptr, G_ptr, V_ptr, W_ptr, m0_ptr, C0_ptr,
                             ctx.scratch);
    } else if (d.n == 3 && d.r == 3) {
      lp = forward_mat<3, 3>(d.n, d.r, d.T, d.include_const, need_stash, y_ptr,
                             F_ptr, G_ptr, V_ptr, W_ptr, m0_ptr, C0_ptr,
                             ctx.scratch);
    } else {
      lp = forward_mat<Eigen::Dynamic, Eigen::Dynamic>(
          d.n, d.r, d.T, d.include_const, need_stash, y_ptr, F_ptr, G_ptr,
          V_ptr, W_ptr, m0_ptr, C0_ptr, ctx.scratch);
    }
  } else {
    if (d.n == 1) {
      lp = forward_vec_n1(d.r, d.T, d.include_const, need_stash, y_ptr, F_ptr,
                          G_ptr[0], V_ptr, W_ptr[0], m0_ptr[0], C0_ptr[0],
                          ctx.scratch);
    } else if (d.n == 2) {
      lp = forward_vec<2>(d.n, d.r, d.T, d.include_const, need_stash, y_ptr,
                          F_ptr, G_ptr, V_ptr, W_ptr, m0_ptr, C0_ptr,
                          ctx.scratch);
    } else if (d.n == 3) {
      lp = forward_vec<3>(d.n, d.r, d.T, d.include_const, need_stash, y_ptr,
                          F_ptr, G_ptr, V_ptr, W_ptr, m0_ptr, C0_ptr,
                          ctx.scratch);
    } else {
      lp = forward_vec<Eigen::Dynamic>(d.n, d.r, d.T, d.include_const,
                                       need_stash, y_ptr, F_ptr, G_ptr, V_ptr,
                                       W_ptr, m0_ptr, C0_ptr, ctx.scratch);
    }
  }

  ctx.out.data[0] = lp;
}

void gaussian_dlm_obs_bwd(KernelCtx& ctx) {
  const bool need_y = ctx.in_adj[0].data != nullptr;
  const bool need_packed = ctx.in_adj[1].data != nullptr;
  if (!need_y && !need_packed) return;

  const DlmDims d = parse_dims_or_throw(ctx);
  if (!d.include_body || d.r == 0 || d.T == 0 || d.n == 0) return;

  if (!std::isfinite(ctx.out_adj) || ctx.out.data == nullptr ||
      !std::isfinite(ctx.out.data[0]) || ctx.scratch == nullptr) {
    gaussian_dlm_obs_bwd_fallback(ctx, d);
    return;
  }
  if (ctx.out_adj == 0.0) return;

  const double* const F_ptr = ctx.in[1].data;
  const double* const G_ptr = F_ptr + d.n * d.r;

  if (d.v_matrix) {
    if (d.n == 1 && d.r == 1) {
      backward_mat_1x1(d.T, ctx.out_adj, F_ptr[0], G_ptr[0], ctx.scratch,
                       ctx.in_adj[0].data, ctx.in_adj[1].data);
    } else if (d.n == 2 && d.r == 1) {
      backward_mat<2, 1>(d.n, d.r, d.T, ctx.out_adj, F_ptr, G_ptr, ctx.scratch,
                         ctx.in_adj[0].data, ctx.in_adj[1].data);
    } else if (d.n == 2 && d.r == 2) {
      backward_mat<2, 2>(d.n, d.r, d.T, ctx.out_adj, F_ptr, G_ptr, ctx.scratch,
                         ctx.in_adj[0].data, ctx.in_adj[1].data);
    } else if (d.n == 3 && d.r == 3) {
      backward_mat<3, 3>(d.n, d.r, d.T, ctx.out_adj, F_ptr, G_ptr, ctx.scratch,
                         ctx.in_adj[0].data, ctx.in_adj[1].data);
    } else {
      backward_mat<Eigen::Dynamic, Eigen::Dynamic>(
          d.n, d.r, d.T, ctx.out_adj, F_ptr, G_ptr, ctx.scratch,
          ctx.in_adj[0].data, ctx.in_adj[1].data);
    }
  } else {
    if (d.n == 1) {
      backward_vec_n1(d.r, d.T, ctx.out_adj, F_ptr, G_ptr[0], ctx.scratch,
                      ctx.in_adj[0].data, ctx.in_adj[1].data);
    } else if (d.n == 2) {
      backward_vec<2>(d.n, d.r, d.T, ctx.out_adj, F_ptr, G_ptr, ctx.scratch,
                      ctx.in_adj[0].data, ctx.in_adj[1].data);
    } else if (d.n == 3) {
      backward_vec<3>(d.n, d.r, d.T, ctx.out_adj, F_ptr, G_ptr, ctx.scratch,
                      ctx.in_adj[0].data, ctx.in_adj[1].data);
    } else {
      backward_vec<Eigen::Dynamic>(d.n, d.r, d.T, ctx.out_adj, F_ptr, G_ptr,
                                   ctx.scratch, ctx.in_adj[0].data,
                                   ctx.in_adj[1].data);
    }
  }
}

Kernel make_gaussian_dlm_obs_kernel() {
  Kernel k{gaussian_dlm_obs_fwd, gaussian_dlm_obs_bwd,
           gaussian_dlm_obs_scratch_size};
  k.derivative_mechanism = "closed form";
  return k;
}

}  // namespace stanli
