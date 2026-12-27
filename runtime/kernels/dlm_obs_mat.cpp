// gaussian_dlm_obs_lpdf with a matrix V: the scalar fast path and the
// general / fixed-size Eigen filter. Split from dlm_obs.cpp; see
// dlm_obs_impl.hpp.
#include "dlm_obs_impl.hpp"

#include <stanli/math_checks.hpp>
#include <stan/math/prim/fun/constants.hpp>

namespace stanli {
namespace dlm {
namespace {

#if defined(__GNUC__) || defined(__clang__)
#define STANLI_DLM_MAT_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define STANLI_DLM_MAT_NOINLINE __declspec(noinline)
#else
#define STANLI_DLM_MAT_NOINLINE
#endif

STANLI_DLM_MAT_NOINLINE void accum_mat_inplace(double* dst, const double* src,
                                               int64_t len) {
  for (int64_t i = 0; i < len; ++i) dst[i] += src[i];
}

STANLI_DLM_MAT_NOINLINE void sym_add_t_mat(double* dst, const double* src,
                                           int64_t n, double scale) {
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t i = 0; i < n; ++i) {
      dst[i + j * n] = scale * (src[i + j * n] + src[j + i * n]);
    }
  }
}

STANLI_DLM_MAT_NOINLINE void rank1_mat_add(double* dst, int64_t m, int64_t n,
                                           const double* a, const double* b,
                                           double scale) {
  for (int64_t j = 0; j < n; ++j) {
    const double bj = b[j];
    for (int64_t i = 0; i < m; ++i) dst[i + j * m] += (scale * a[i]) * bj;
  }
}

[[noreturn]] STANLI_DLM_MAT_NOINLINE void throw_dlm_err(const char* fn,
                                                        const char* msg) {
  stanli::checks::throw_domain_error(fn, msg, "", "");
  throw std::logic_error("throw_domain_error returned");
}

[[noreturn]] STANLI_DLM_MAT_NOINLINE void throw_logdet_neg_def() {
  stanli::checks::throw_domain_error("log_determinant_spd", "matrix argument",
                                     0.0, "matrix is negative definite");
  throw std::logic_error("throw_domain_error returned");
}

[[noreturn]] STANLI_DLM_MAT_NOINLINE void throw_inverse_spd_not_pd_1x1(
    double q) {
  if (q < 0.0) throw_dlm_err("invese_spd", "matrix not positive definite");
  const Eigen::Matrix<double, 1, 1> diag =
      Eigen::Matrix<double, 1, 1>::Constant(q);
  stanli::checks::check_positive("inverse_spd", "matrix not positive definite",
                                 diag);
  throw_dlm_err("invese_spd", "matrix not positive definite");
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
    if (Q <= 1e-16) throw_logdet_neg_def();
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

// Unpivoted 3x3 LDLT + analytical inverse Q_inv = L^{-T} D^{-1} L^{-1}.
// Returns false on non-finite, small (<= 1e-16), or badly cancelled pivots so
// the caller falls back to Eigen::LDLT and its exact error reporting.
bool invert_spd_3x3(const Eigen::Matrix<double, 3, 3>& Q,
                    Eigen::Matrix<double, 3, 3>& Q_inv, double* log_det) {
  const double q00 = Q(0, 0);
  const double q10 = 0.5 * (Q(1, 0) + Q(0, 1));
  const double q20 = 0.5 * (Q(2, 0) + Q(0, 2));
  const double q11 = Q(1, 1);
  const double q21 = 0.5 * (Q(2, 1) + Q(1, 2));
  const double q22 = Q(2, 2);
  if (!(q00 > 1e-16 && std::isfinite(q00))) return false;
  const double id0 = 1.0 / q00;
  const double l10 = q10 * id0;
  const double l20 = q20 * id0;
  const double d1 = q11 - l10 * q10;
  if (!(d1 > 1e-16 && d1 > 1e-3 * q11 && std::isfinite(d1))) return false;
  const double s21 = q21 - l20 * q10;
  const double id1 = 1.0 / d1;
  const double l21 = s21 * id1;
  const double d2 = q22 - l20 * q20 - l21 * s21;
  if (!(d2 > 1e-16 && d2 > 1e-3 * q22 && std::isfinite(d2))) return false;
  const double id2 = 1.0 / d2;
  const double r10 = -l10;
  const double r21 = -l21;
  const double r20 = l21 * l10 - l20;
  const double i21 = r21 * id2;
  const double i20 = r20 * id2;
  const double i10 = r10 * id1 + r20 * i21;
  const double i00 = id0 + r10 * (r10 * id1) + r20 * i20;
  const double i11 = id1 + r21 * i21;
  if (!(i00 < 1e16 && i11 < 1e16 && id2 < 1e16)) return false;
  Q_inv(0, 0) = i00;
  Q_inv(1, 0) = i10;
  Q_inv(0, 1) = i10;
  Q_inv(2, 0) = i20;
  Q_inv(0, 2) = i20;
  Q_inv(1, 1) = i11;
  Q_inv(2, 1) = i21;
  Q_inv(1, 2) = i21;
  Q_inv(2, 2) = id2;
  *log_det = std::log(q00) + std::log(d1) + std::log(d2);
  return true;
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
    if constexpr (N == Eigen::Dynamic && R == Eigen::Dynamic) {
      eigen_dgemm_into(tmp_nn.data(), n, n, n, G.data(), n, false, C.data(), n,
                       false, 1.0, 0.0);
      eigen_dgemm_into(R_mat.data(), n, n, n, tmp_nn.data(), n, false, G.data(),
                       n, true, 1.0, 0.0);
    } else {
      tmp_nn.noalias() = G * C;
      R_mat.noalias() = tmp_nn * G.transpose();
    }
    symmetrize_inplace(R_mat);
    R_mat += W;

    // Predict observation: f_t = F' * a_t, Q_t = sym(F' * R_t * F) + V
    f.noalias() = F.transpose() * a;
    if constexpr (N == Eigen::Dynamic && R == Eigen::Dynamic) {
      eigen_dgemm_into(tmp_rn.data(), r, n, n, F.data(), n, true, R_mat.data(),
                       n, false, 1.0, 0.0);
      eigen_dgemm_into(Q.data(), r, r, n, tmp_rn.data(), r, false, F.data(), n,
                       false, 1.0, 0.0);
    } else {
      tmp_rn.noalias() = F.transpose() * R_mat;
      Q.noalias() = tmp_rn * F;
    }
    symmetrize_inplace(Q);
    Q += V;

    // Invert Q_t and compute log|Q_t| from one LDLT factorization.
    double log_det = 0.0;
    if constexpr (R == 1) {
      const double q = Q(0, 0);
      if (!(q > 0.0)) throw_inverse_spd_not_pd_1x1(q);
      if (q <= 1e-16) throw_logdet_neg_def();
      Q_inv(0, 0) = 1.0 / q;
      log_det = std::log(q);
    } else {
      bool inverted = false;
      if constexpr (R == 3) {
        inverted = invert_spd_3x3(Q, Q_inv, &log_det);
      }
      if (!inverted) {
        Q_sym = Q;
        symmetrize_inplace(Q_sym);
        ldlt.compute(Q_sym);
        if (ldlt.info() != Eigen::Success)
          throw_dlm_err("invese_spd", "LDLT factor failed");
        if (!ldlt.isPositive())
          throw_dlm_err("invese_spd", "matrix not positive definite");
        const auto diag = ldlt.vectorD();
        for (Eigen::Index k = 0; k < r; ++k) {
          const double dk = diag[k];
          if (!(dk > 0.0)) {
            stanli::checks::check_positive(
                "inverse_spd", "matrix not positive definite", diag);
          }
          if (dk <= 1e-16) throw_logdet_neg_def();
          log_det += std::log(dk);
        }
        Q_inv.setIdentity(r, r);
        ldlt.solveInPlace(Q_inv);
      }
    }

    // Filtered state: e_t = y_t - f_t, A_t = R_t * F * Q_t^{-1}
    e.noalias() = y.col(t) - f;
    if constexpr (N == Eigen::Dynamic && R == Eigen::Dynamic) {
      eigen_dgemm_into(P.data(), n, r, n, R_mat.data(), n, false, F.data(), n,
                       false, 1.0, 0.0);
      eigen_dgemm_into(A.data(), n, r, r, P.data(), n, false, Q_inv.data(), r,
                       false, 1.0, 0.0);
    } else {
      P.noalias() = R_mat * F;
      A.noalias() = P * Q_inv;
    }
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
      if constexpr (N == Eigen::Dynamic && R == Eigen::Dynamic) {
        eigen_dgemm_into(tmp_nr.data(), n, r, r, A.data(), n, false, Q.data(),
                         r, false, 1.0, 0.0);
        eigen_dgemm_into(tmp_nn.data(), n, n, r, tmp_nr.data(), n, false,
                         A.data(), n, true, 1.0, 0.0);
      } else {
        tmp_nr.noalias() = A * Q;
        tmp_nn.noalias() = tmp_nr * A.transpose();
      }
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

    if constexpr (N == Eigen::Dynamic && R == Eigen::Dynamic) {
      sym_add_t_mat(S_C.data(), bar_C.data(), n, 0.5);
      for (int64_t j = 0; j < r; ++j) {
        const double uj = u_t[j];
        for (int64_t i = 0; i < n; ++i) bar_P(i, j) = bar_m[i] * uj;
      }
      eigen_dgemm_into(tmp_nr.data(), n, r, n, S_C.data(), n, false, A_t.data(),
                       n, false, 1.0, 0.0);
      for (int64_t k = 0; k < n * r; ++k)
        bar_P.data()[k] -= 2.0 * tmp_nr.data()[k];

      eigen_dgemm_into(tmp_rn.data(), r, n, n, A_t.data(), n, true,
                       bar_C.data(), n, false, 1.0, 0.0);
      eigen_dgemm_into(M.data(), r, r, n, tmp_rn.data(), r, false, A_t.data(),
                       n, false, 1.0, 0.0);
      for (int64_t j = 0; j < r; ++j) {
        const double uj = u_t[j];
        const double vj = v[j];
        for (int64_t i = 0; i < r; ++i) {
          bar_Q(i, j) = h * Q_inv(i, j) - h * (u_t[i] * uj) -
                        0.5 * (v[i] * uj + u_t[i] * vj) + M(j, i);
        }
      }
      accum_mat_inplace(bar_V.data(), bar_Q.data(), rr);
      sym_add_t_mat(bar_Q_2sym.data(), bar_Q.data(), r, 1.0);

      eigen_dgemm_into(tmp_nr.data(), n, r, r, F.data(), n, false,
                       bar_Q_2sym.data(), r, false, 1.0, 0.0);
      accum_mat_inplace(tmp_nr.data(), bar_P.data(), n * r);
      eigen_dgemm_into(bar_F.data(), n, r, n, R_t.data(), n, false,
                       tmp_nr.data(), n, false, 1.0, 1.0);
      rank1_mat_add(bar_F.data(), n, r, a_t.data(), bar_e.data(), -1.0);

      bar_a.noalias() = bar_m - F * bar_e;

      eigen_dgemm_into(tmp_nr.data(), n, r, r, F.data(), n, false, bar_Q.data(),
                       r, false, 1.0, 0.0);
      accum_mat_inplace(tmp_nr.data(), bar_P.data(), n * r);
      std::memcpy(bar_R.data(), bar_C.data(),
                  static_cast<size_t>(nn) * sizeof(double));
      eigen_dgemm_into(bar_R.data(), n, n, r, tmp_nr.data(), n, false, F.data(),
                       n, true, 1.0, 1.0);
      accum_mat_inplace(bar_W.data(), bar_R.data(), nn);

      sym_add_t_mat(tmp_nn.data(), bar_R.data(), n, 1.0);
      eigen_dgemm_into(tmp_nn2.data(), n, n, n, G.data(), n, false, C_t.data(),
                       n, false, 1.0, 0.0);
      eigen_dgemm_into(bar_G.data(), n, n, n, tmp_nn.data(), n, false,
                       tmp_nn2.data(), n, false, 1.0, 1.0);
      rank1_mat_add(bar_G.data(), n, n, bar_a.data(), m_t.data(), 1.0);

      eigen_dgemm_into(tmp_nn.data(), n, n, n, G.data(), n, true, bar_R.data(),
                       n, false, 1.0, 0.0);
      eigen_dgemm_into(bar_C.data(), n, n, n, tmp_nn.data(), n, false, G.data(),
                       n, false, 1.0, 0.0);
      bar_m.noalias() = G.transpose() * bar_a;
    } else {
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
  }

  double* p = packed_adj_ptr;
  accum_mat_inplace(p, bar_F.data(), n * r);
  p += n * r;
  accum_mat_inplace(p, bar_G.data(), nn);
  p += nn;
  accum_mat_inplace(p, bar_V.data(), rr);
  p += rr;
  accum_mat_inplace(p, bar_W.data(), nn);
  p += nn;
  accum_mat_inplace(p, bar_m.data(), n);
  p += n;
  accum_mat_inplace(p, bar_C.data(), nn);
}

#undef STANLI_DLM_MAT_NOINLINE

}  // namespace

double mat_forward(KernelCtx& ctx, const DlmDims& d, bool need_stash,
                   const double* y_ptr, const double* F_ptr,
                   const double* G_ptr, const double* V_ptr,
                   const double* W_ptr, const double* m0_ptr,
                   const double* C0_ptr) {
  double lp = 0.0;
  if (d.n == 1 && d.r == 1) {
    lp = forward_mat_1x1(d.T, d.include_const, need_stash, y_ptr, F_ptr[0],
                         G_ptr[0], V_ptr[0], W_ptr[0], m0_ptr[0], C0_ptr[0],
                         ctx.scratch);
  } else if (d.n == 3 && d.r == 3) {
    lp = forward_mat<3, 3>(d.n, d.r, d.T, d.include_const, need_stash, y_ptr,
                           F_ptr, G_ptr, V_ptr, W_ptr, m0_ptr, C0_ptr,
                           ctx.scratch);
  } else {
    lp = forward_mat<Eigen::Dynamic, Eigen::Dynamic>(
        d.n, d.r, d.T, d.include_const, need_stash, y_ptr, F_ptr, G_ptr, V_ptr,
        W_ptr, m0_ptr, C0_ptr, ctx.scratch);
  }
  return lp;
}

void mat_backward(KernelCtx& ctx, const DlmDims& d, const double* F_ptr,
                  const double* G_ptr) {
  if (d.n == 1 && d.r == 1) {
    backward_mat_1x1(d.T, ctx.out_adj, F_ptr[0], G_ptr[0], ctx.scratch,
                     ctx.in_adj[0].data, ctx.in_adj[1].data);
  } else if (d.n == 3 && d.r == 3) {
    backward_mat<3, 3>(d.n, d.r, d.T, ctx.out_adj, F_ptr, G_ptr, ctx.scratch,
                       ctx.in_adj[0].data, ctx.in_adj[1].data);
  } else {
    backward_mat<Eigen::Dynamic, Eigen::Dynamic>(
        d.n, d.r, d.T, ctx.out_adj, F_ptr, G_ptr, ctx.scratch,
        ctx.in_adj[0].data, ctx.in_adj[1].data);
  }
}

}  // namespace dlm
}  // namespace stanli
