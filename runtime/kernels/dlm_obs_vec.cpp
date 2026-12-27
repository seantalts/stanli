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
#if defined(__GNUC__) || defined(__clang__)
#define STANLI_DLM_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define STANLI_DLM_NOINLINE __declspec(noinline)
#else
#define STANLI_DLM_NOINLINE
#endif

// For tiny n <= 4 (e.g. 3x3 Kalman filters run thousands of steps per grad),
// avoid eigen_dgemm_into's packing/call overhead without pulling in extra
// Eigen generic_product_impl instantiations. Out-of-line with unroll disabled
// to keep code size tiny across vec_forward and vec_backward.
STANLI_DLM_NOINLINE void dlm_sq_gemm_into(double* out, int64_t n,
                                          const double* a, bool trans_a,
                                          const double* b, bool trans_b,
                                          double beta) {
  if (n <= 4) {
    const int64_t sa_i = trans_a ? n : 1;
    const int64_t sa_k = trans_a ? 1 : n;
    const int64_t sb_k = trans_b ? n : 1;
    const int64_t sb_j = trans_b ? 1 : n;
    for (int64_t j = 0; j < n; ++j) {
      const double* bj = b + j * sb_j;
      double* oj = out + j * n;
      for (int64_t i = 0; i < n; ++i) {
        const double* ai = a + i * sa_i;
        double s = 0.0;
        for (int64_t k = 0; k < n; ++k) s += ai[k * sa_k] * bj[k * sb_k];
        oj[i] = (beta == 0.0) ? s : (beta * oj[i] + s);
      }
    }
    return;
  }
  eigen_dgemm_into(out, n, n, n, a, n, trans_a, b, n, trans_b, 1.0, beta);
}

STANLI_DLM_NOINLINE void accum_vec_inplace(double* dst, const double* src,
                                           int64_t len) {
  for (int64_t i = 0; i < len; ++i) dst[i] += src[i];
}

STANLI_DLM_NOINLINE void sym_vec_into(double* dst, const double* src, int64_t n,
                                      double scale) {
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t i = 0; i < n; ++i) {
      dst[i + j * n] = scale * (src[i + j * n] + src[j + i * n]);
    }
  }
}

STANLI_DLM_NOINLINE void rank1_vec_add(double* dst, int64_t n, const double* a,
                                       const double* b, double scale,
                                       bool scale_product = false) {
  if (scale == 1.0) {
    for (int64_t j = 0; j < n; ++j) {
      const double bj = b[j];
      for (int64_t i = 0; i < n; ++i) dst[i + j * n] += a[i] * bj;
    }
    return;
  }
  if (scale_product) {
    for (int64_t j = 0; j < n; ++j) {
      const double bj = b[j];
      for (int64_t i = 0; i < n; ++i) dst[i + j * n] += scale * (a[i] * bj);
    }
    return;
  }
  for (int64_t j = 0; j < n; ++j) {
    const double bj = b[j];
    for (int64_t i = 0; i < n; ++i) dst[i + j * n] += (scale * a[i]) * bj;
  }
}

STANLI_DLM_NOINLINE void dlm_sq_gemv_into(double* dst, int64_t n,
                                          const double* a, bool trans_a,
                                          const double* x) {
  if (!trans_a) {
    for (int64_t i = 0; i < n; ++i) dst[i] = 0.0;
    for (int64_t j = 0; j < n; ++j) {
      const double xj = x[j];
      for (int64_t i = 0; i < n; ++i) dst[i] += a[i + j * n] * xj;
    }
  } else {
    for (int64_t j = 0; j < n; ++j) {
      double s = 0.0;
      for (int64_t i = 0; i < n; ++i) s += a[i + j * n] * x[i];
      dst[j] = s;
    }
  }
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

    dlm_sq_gemv_into(p.data(), n, G.data(), false, m.data());
    std::memcpy(m.data(), p.data(), static_cast<size_t>(n) * sizeof(double));
    dlm_sq_gemm_into(tmp_nn.data(), n, G.data(), false, C.data(), false, 0.0);
    dlm_sq_gemm_into(R_mat.data(), n, tmp_nn.data(), false, G.data(), true,
                     0.0);
    symmetrize_inplace(R_mat);
    std::memcpy(C.data(), R_mat.data(),
                static_cast<size_t>(nn) * sizeof(double));
    accum_vec_inplace(C.data(), W.data(), nn);

    for (int64_t j = 0; j < r; ++j) {
      const auto Fj = F.col(j);
      const double f = Fj.dot(m);
      dlm_sq_gemv_into(p.data(), n, C.data(), false, Fj.data());
      const double Q = Fj.dot(p) + V(j);
      if (i == 0) stanli::checks::check_positive(kDlmFn, "Q0", Q);
      const double Q_inv = 1.0 / Q;
      const double e = y(j, i) - f;
      for (int64_t k = 0; k < n; ++k) A[k] = p[k] * Q_inv;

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
        for (int64_t k = 0; k < n; ++k) m[k] += A[k] * e;
        rank1_vec_add(C.data(), n, A.data(), A.data(), -Q, true);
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
      dlm_sq_gemv_into(tmp_n.data(), n, G.data(), true, bar_m.data());
      std::memcpy(bar_m.data(), tmp_n.data(),
                  static_cast<size_t>(n) * sizeof(double));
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

      sym_vec_into(S_C.data(), bar_C.data(), n, 0.5);
      dlm_sq_gemv_into(tmp_n.data(), n, S_C.data(), false, A_j.data());
      bar_Q -= A_j.dot(tmp_n);
      for (int64_t k = 0; k < n; ++k)
        bar_A[k] = (-2.0 * Q) * tmp_n[k] + e * bar_m[k];
      bar_e += A_j.dot(bar_m);

      dlm_sq_gemv_into(tmp_n.data(), n, C_j.data(), false, Fj.data());
      for (int64_t k = 0; k < n; ++k) bar_p[k] = bar_A[k] * Q_inv;
      bar_Qinv += bar_A.dot(tmp_n);

      if (need_y) y_adj(j, i) += bar_e;
      const double bar_f = -bar_e;

      bar_Q -= bar_Qinv / (Q * Q);
      bar_V(j) += bar_Q;

      dlm_sq_gemv_into(tmp_n.data(), n, C_j.data(), false, bar_p.data());
      double* bar_Fj = bar_F.data() + j * n;
      for (int64_t k = 0; k < n; ++k) bar_Fj[k] += tmp_n[k];
      dlm_sq_gemv_into(tmp_n.data(), n, C_j.data(), false, Fj.data());
      for (int64_t k = 0; k < n; ++k)
        bar_Fj[k] += (2.0 * bar_Q) * tmp_n[k] + bar_f * m_j[k];

      std::memcpy(bar_C.data(), S_C.data(),
                  static_cast<size_t>(nn) * sizeof(double));
      rank1_vec_add(bar_C.data(), n, bar_p.data(), Fj.data(), 1.0);
      rank1_vec_add(bar_C.data(), n, Fj.data(), Fj.data(), bar_Q);
      for (int64_t k = 0; k < n; ++k) bar_m[k] += bar_f * Fj[k];
    }

    const Eigen::Map<const VecN> m_prev(step_base, n);
    const Eigen::Map<const MatNN> C_prev(step_base + n, n, n);
    accum_vec_inplace(bar_W.data(), bar_C.data(), nn);
    sym_vec_into(tmp_nn.data(), bar_C.data(), n, 1.0);
    dlm_sq_gemm_into(tmp_nn2.data(), n, G.data(), false, C_prev.data(), false,
                     0.0);
    dlm_sq_gemm_into(bar_G.data(), n, tmp_nn.data(), false, tmp_nn2.data(),
                     false, 1.0);
    rank1_vec_add(bar_G.data(), n, bar_m.data(), m_prev.data(), 1.0);

    dlm_sq_gemm_into(tmp_nn.data(), n, G.data(), true, bar_C.data(), false,
                     0.0);
    dlm_sq_gemm_into(bar_C.data(), n, tmp_nn.data(), false, G.data(), false,
                     0.0);
    dlm_sq_gemv_into(tmp_n.data(), n, G.data(), true, bar_m.data());
    std::memcpy(bar_m.data(), tmp_n.data(),
                static_cast<size_t>(n) * sizeof(double));
  }

  double* p = packed_adj_ptr;
  accum_vec_inplace(p, bar_F.data(), n * r);
  p += n * r;
  accum_vec_inplace(p, bar_G.data(), nn);
  p += nn;
  accum_vec_inplace(p, bar_V.data(), r);
  p += r;
  accum_vec_inplace(p, bar_W.data(), nn);
  p += nn;
  accum_vec_inplace(p, bar_m.data(), n);
  p += n;
  accum_vec_inplace(p, bar_C.data(), nn);
}

#undef STANLI_DLM_NOINLINE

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
