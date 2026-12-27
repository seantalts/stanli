// gaussian_dlm_obs_lpdf with a vector V: the sequential filter, its scalar
// state fast path and the general / fixed-size Eigen filter. Split from
// dlm_obs.cpp; see dlm_obs_impl.hpp.
#include "dlm_obs_impl.hpp"

#include <stanli/math_checks.hpp>
#include <stan/math/prim/fun/constants.hpp>

namespace stanli {
namespace dlm {
namespace {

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
      if (i == 0) stanli::checks::check_positive(kDlmFn, "Q0", Q);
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
                     double* packed_adj, ScratchArena* arena_in) {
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

  // Scratch-allocated accumulators (zero heap in steady state).
  ScratchMark scratch(arena_in);
  double* bar_F = scratch.arena()->alloc_zero<double>(static_cast<size_t>(r));
  double* bar_V = scratch.arena()->alloc_zero<double>(static_cast<size_t>(r));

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
// For tiny n <= 4 (e.g. 3x3 Kalman filters run thousands of steps per grad),
// avoid eigen_dgemm_into's packing/call overhead without pulling in extra
// Eigen generic_product_impl instantiations.
inline void dlm_sq_gemm_into(double* out, int64_t n, const double* a,
                             bool trans_a, const double* b, bool trans_b,
                             double beta) {
  if (n <= 4) {
    for (int64_t j = 0; j < n; ++j) {
      for (int64_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (int64_t k = 0; k < n; ++k) {
          const double av = trans_a ? a[k + i * n] : a[i + k * n];
          const double bv = trans_b ? b[j + k * n] : b[k + j * n];
          s += av * bv;
        }
        out[i + j * n] = (beta == 0.0) ? s : (beta * out[i + j * n] + s);
      }
    }
    return;
  }
  eigen_dgemm_into(out, n, n, n, a, n, trans_a, b, n, trans_b, 1.0, beta);
}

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
    dlm_sq_gemm_into(tmp_nn.data(), n, G.data(), false, C.data(), false, 0.0);
    dlm_sq_gemm_into(R_mat.data(), n, tmp_nn.data(), false, G.data(), true,
                     0.0);
    symmetrize_inplace(R_mat);
    C.noalias() = R_mat + W;

    for (int64_t j = 0; j < r; ++j) {
      const auto Fj = F.col(j);
      const double f = Fj.dot(m);
      p.noalias() = C * Fj;
      const double Q = Fj.dot(p) + V(j);
      if (i == 0) stanli::checks::check_positive(kDlmFn, "Q0", Q);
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
                  double* y_adj_ptr, double* packed_adj_ptr,
                  ScratchArena* arena_in) {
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

  ScratchMark scratch(arena_in);
  ScratchArena* arena = scratch.arena();
  Eigen::Map<VecN> bar_m(arena->alloc_zero<double>(static_cast<size_t>(n)), n);
  Eigen::Map<VecN> tmp_n(arena->alloc<double>(static_cast<size_t>(n)), n);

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
  Eigen::Map<MatNN> bar_C(arena->alloc_zero<double>(static_cast<size_t>(n * n)),
                          n, n);
  Eigen::Map<MatNR> bar_F(arena->alloc_zero<double>(static_cast<size_t>(n * r)),
                          n, r);
  Eigen::Map<MatNN> bar_G(arena->alloc_zero<double>(static_cast<size_t>(n * n)),
                          n, n);
  Eigen::Map<Eigen::VectorXd> bar_V(
      arena->alloc_zero<double>(static_cast<size_t>(r)), r);
  Eigen::Map<MatNN> bar_W(arena->alloc_zero<double>(static_cast<size_t>(n * n)),
                          n, n);

  Eigen::Map<MatNN> S_C(arena->alloc<double>(static_cast<size_t>(n * n)), n, n);
  Eigen::Map<MatNN> tmp_nn(arena->alloc<double>(static_cast<size_t>(n * n)), n,
                           n);
  Eigen::Map<MatNN> tmp_nn2(arena->alloc<double>(static_cast<size_t>(n * n)), n,
                            n);
  Eigen::Map<VecN> bar_p(arena->alloc<double>(static_cast<size_t>(n)), n);
  Eigen::Map<VecN> bar_A(arena->alloc<double>(static_cast<size_t>(n)), n);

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
    dlm_sq_gemm_into(tmp_nn2.data(), n, G.data(), false, C_prev.data(), false,
                     0.0);
    dlm_sq_gemm_into(bar_G.data(), n, tmp_nn.data(), false, tmp_nn2.data(),
                     false, 1.0);
    bar_G.noalias() += bar_m * m_prev.transpose();

    dlm_sq_gemm_into(tmp_nn.data(), n, G.data(), true, bar_C.data(), false,
                     0.0);
    dlm_sq_gemm_into(bar_C.data(), n, tmp_nn.data(), false, G.data(), false,
                     0.0);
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

double vec_forward(KernelCtx& ctx, const DlmDims& d, bool need_stash,
                   const double* y_ptr, const double* F_ptr,
                   const double* G_ptr, const double* V_ptr,
                   const double* W_ptr, const double* m0_ptr,
                   const double* C0_ptr) {
  double lp = 0.0;
  if (d.n == 1) {
    lp = forward_vec_n1(d.r, d.T, d.include_const, need_stash, y_ptr, F_ptr,
                        G_ptr[0], V_ptr, W_ptr[0], m0_ptr[0], C0_ptr[0],
                        ctx.scratch);
  } else {
    lp = forward_vec<Eigen::Dynamic>(d.n, d.r, d.T, d.include_const, need_stash,
                                     y_ptr, F_ptr, G_ptr, V_ptr, W_ptr, m0_ptr,
                                     C0_ptr, ctx.scratch);
  }
  return lp;
}

void vec_backward(KernelCtx& ctx, const DlmDims& d, const double* F_ptr,
                  const double* G_ptr) {
  if (d.n == 1) {
    backward_vec_n1(d.r, d.T, ctx.out_adj, F_ptr, G_ptr[0], ctx.scratch,
                    ctx.in_adj[0].data, ctx.in_adj[1].data, ctx_scratch(ctx));
  } else {
    backward_vec<Eigen::Dynamic>(d.n, d.r, d.T, ctx.out_adj, F_ptr, G_ptr,
                                 ctx.scratch, ctx.in_adj[0].data,
                                 ctx.in_adj[1].data, ctx_scratch(ctx));
  }
}

}  // namespace dlm
}  // namespace stanli
