// qr, qr_thin and their Q and R parts, and matrix_power, in double. The
// forwards are Stan Math's prim functions.
//
// Stan Math has no reverse-mode QR: it runs Eigen's HouseholderQR on var
// and differentiates the Householder algorithm itself. For a tall matrix the
// last m - n columns of the full Q depend on that algorithm, not only on A,
// and a rank-deficient A has no unique QR at all, so a closed form such as
// Walter and Seeger's covers only part of what Stan Math differentiates.
// qr_reverse below is the reverse sweep of the same algorithm in double:
// Eigen's unblocked Householder QR (the blocked one computes the same
// reflectors), with Eigen's choice of the reflector, its tau = 0 case, the
// accumulation of Q from the reflectors, and Stan Math's sign flips.
//
// matrix_power's backward is the pullback of Stan Math's reverse mode.
#include <stanli/eigen_instances.hpp>  // first: see the header

#include "library_double.hpp"

#include <stanli/dense_blas.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/jit_small_linalg.hpp>
#include <Eigen/QR>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace stanli {
namespace {

using libdbl::MatD;
using libdbl::VecD;

// One Householder QR of A (m x n) in double, with what its reverse sweep
// needs: the column that each reflector was built from, and its tau.
struct HouseholderQr {
  MatD w;                     // Eigen's matrixQR(): R above, reflectors below
  std::vector<VecD> column;   // column k, rows k.., before reflector k
  std::vector<double> tau;    // 0 where Eigen skips the reflector
  std::vector<bool> trivial;  // the tail of column k was zero

  explicit HouseholderQr(const libdbl::CMat& a) : w(a) {
    const int64_t m = w.rows(), n = w.cols(), p = std::min(m, n);
    column.resize(p);
    tau.assign(p, 0.0);
    trivial.assign(p, false);
    for (int64_t k = 0; k < p; ++k) {
      const int64_t r = m - k;
      column[k] = w.col(k).tail(r);
      const VecD& x = column[k];
      const double tail_sq = r == 1 ? 0.0 : x.tail(r - 1).squaredNorm();
      const double c0 = x(0);
      if (tail_sq <= std::numeric_limits<double>::min()) {
        trivial[k] = true;
        tau[k] = 0.0;
        w(k, k) = c0;
        w.col(k).tail(r - 1).setZero();
      } else {
        double beta = std::sqrt(c0 * c0 + tail_sq);
        if (c0 >= 0.0) beta = -beta;
        w.col(k).tail(r - 1) = x.tail(r - 1) / (c0 - beta);
        tau[k] = (beta - c0) / beta;
        w(k, k) = beta;
      }
      const int64_t c = n - k - 1;
      if (c > 0 && tau[k] != 0.0) {
        VecD v(r);
        v(0) = 1.0;
        v.tail(r - 1) = w.col(k).tail(r - 1);
        auto B = w.bottomRightCorner(r, c);
        const Eigen::RowVectorXd z = v.transpose() * B;
        B -= tau[k] * v * z;
      }
    }
  }

  int64_t size() const { return std::min(w.rows(), w.cols()); }
  // Reflector k as a full vector over rows k.. (leading 1).
  VecD reflector(int64_t k) const {
    const int64_t r = w.rows() - k;
    VecD v(r);
    v(0) = 1.0;
    v.tail(r - 1) = w.col(k).tail(r - 1);
    return v;
  }
  // Stan Math flips column i of Q and row i of R where R(i, i) < 0.
  double sign(int64_t i) const { return w(i, i) < 0 ? -1.0 : 1.0; }
};

// Adds to a_adj the adjoint of A given the seeds of Stan Math's Q and R.
// q_adj is m x q_cols (q_cols = m for the full Q, min(m, n) for the thin
// one) or null; r_adj is r_rows x n (m for the full R, min(m, n) for the
// thin one) or null.
void qr_reverse(const libdbl::CMat& a, const libdbl::CMat* q_adj,
                const libdbl::CMat* r_adj, libdbl::AdjMat a_adj) {
  const int64_t m = a.rows(), n = a.cols();
  if (m * n == 0) return;
  HouseholderQr qr(a);
  const int64_t p = qr.size();
  // Adjoints of the reflectors' stored tails and of the taus.
  std::vector<VecD> v_adj(p);
  std::vector<double> tau_adj(p, 0.0);
  for (int64_t k = 0; k < p; ++k) v_adj[k] = VecD::Zero(m - k - 1);
  // The adjoint of the working matrix, starting from R: R(i, j) for
  // i <= j is w(i, j) times the sign of row i.
  MatD w_adj = MatD::Zero(m, n);
  if (r_adj) {
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = 0; i <= std::min(j, p - 1); ++i)
        w_adj(i, j) = qr.sign(i) * (*r_adj)(i, j);
  }
  if (q_adj) {
    // Q = H_0 H_1 ... H_{p-1} I, built as Q_k = H_k Q_{k+1} from Q_p = I.
    // Walk k upwards, recovering Q_{k+1} = H_k Q_k (H_k is its own inverse).
    // The reflectors act from the left, so only the seeded columns of I are
    // needed: the thin Q's reverse sweep costs O(m k^2), not O(m^2 k).
    const int64_t q_cols = q_adj->cols();
    MatD Q = MatD::Identity(m, q_cols);
    for (int64_t k = p - 1; k >= 0; --k) {
      if (qr.tau[k] == 0.0) continue;
      const VecD v = qr.reflector(k);
      auto rows = Q.bottomRows(m - k);
      const Eigen::RowVectorXd z = v.transpose() * rows;
      rows -= qr.tau[k] * v * z;
    }
    MatD Q_adj(m, q_cols);
    for (int64_t j = 0; j < q_cols; ++j)
      Q_adj.col(j) = (j < p ? qr.sign(j) : 1.0) * q_adj->col(j);
    for (int64_t k = 0; k < p; ++k) {
      const double tau = qr.tau[k];
      if (tau == 0.0) continue;
      const int64_t r = m - k;
      const VecD v = qr.reflector(k);
      // Q currently holds Q_k; turn it into Q_{k+1}.
      auto rows = Q.bottomRows(r);
      rows -= tau * v * (v.transpose() * rows);
      const Eigen::RowVectorXd z =
          v.transpose() * rows;  // Q_k = Q_{k+1} - tau v z
      auto G = Q_adj.bottomRows(r);
      const VecD Gz = G * z.transpose();
      tau_adj[k] += -v.dot(Gz);
      VecD v_full_adj = -tau * Gz;
      const Eigen::RowVectorXd z_adj = -tau * (v.transpose() * G);
      G += v * z_adj;
      v_full_adj += rows * z_adj.transpose();
      v_adj[k] += v_full_adj.tail(r - 1);
    }
  }
  // The factorization in reverse: undo reflector k on the trailing block,
  // then the construction of reflector k from column k.
  MatD& w = qr.w;
  for (int64_t k = p - 1; k >= 0; --k) {
    const int64_t r = m - k, c = n - k - 1;
    const double tau = qr.tau[k];
    if (c > 0 && tau != 0.0) {
      const VecD v = qr.reflector(k);
      auto B = w.bottomRightCorner(r, c);  // after: B' = B - tau v (v^T B)
      B -= tau * v * (v.transpose() * B);  // recover B
      const Eigen::RowVectorXd z = v.transpose() * B;
      auto B_adj = w_adj.bottomRightCorner(r, c);
      tau_adj[k] += -(v.transpose() * B_adj * z.transpose())(0);
      VecD v_full_adj = -tau * (B_adj * z.transpose());
      const Eigen::RowVectorXd z_adj = -tau * (v.transpose() * B_adj);
      B_adj += v * z_adj;
      v_full_adj += B * z_adj.transpose();
      v_adj[k] += v_full_adj.tail(r - 1);
    }
    const VecD& x = qr.column[k];
    VecD x_adj = VecD::Zero(r);
    const double beta_adj0 = w_adj(k, k);
    if (qr.trivial[k]) {
      // beta = c0; the zeroed tail and tau = 0 are constants.
      x_adj(0) = beta_adj0;
    } else {
      const double c0 = x(0);
      const auto t = x.tail(r - 1);
      const double tail_sq = t.squaredNorm();
      const double norm = std::sqrt(c0 * c0 + tail_sq);
      const double beta = c0 >= 0.0 ? -norm : norm;
      const double d = c0 - beta;
      // essential = t / d
      const VecD e_adj = v_adj[k] + w_adj.col(k).tail(r - 1);
      VecD t_adj = e_adj / d;
      double d_adj = 0.0;
      for (int64_t i = 0; i < r - 1; ++i) d_adj -= e_adj(i) * t(i) / (d * d);
      // tau = (beta - c0) / beta
      const double num = beta - c0;
      double beta_adj = beta_adj0;
      double c0_adj = 0.0;
      const double num_adj = tau_adj[k] / beta;
      beta_adj -= tau_adj[k] * num / (beta * beta);
      beta_adj += num_adj;
      c0_adj -= num_adj;
      // d = c0 - beta
      c0_adj += d_adj;
      beta_adj -= d_adj;
      // beta = -norm or norm; norm = sqrt(c0^2 + |t|^2)
      const double norm_adj = c0 >= 0.0 ? -beta_adj : beta_adj;
      if (norm != 0.0) {
        const double sum_adj = norm_adj / (2.0 * norm);
        c0_adj += sum_adj * 2.0 * c0;
        t_adj += 2.0 * sum_adj * t;
      }
      x_adj(0) = c0_adj;
      x_adj.tail(r - 1) = t_adj;
    }
    w_adj.col(k).tail(r) = x_adj;
    w.col(k).tail(r) = x;
  }
  a_adj += w_adj;
}

// idata = {m, n} throughout.
template <bool Full>
MatD qr_compute_q(const libdbl::CMat& m) {
  if (m.size() == 0) return MatD(0, 0);
  Eigen::HouseholderQR<MatD> qr(m.rows(), m.cols());
  qr.compute(m);
  const Eigen::Index min_size = std::min(m.rows(), m.cols());
  MatD Q = Full ? MatD(qr.householderQ())
                : MatD(qr.householderQ() * MatD::Identity(m.rows(), min_size));
  for (Eigen::Index i = 0; i < min_size; ++i)
    if (qr.matrixQR().coeff(i, i) < 0.0) Q.col(i) *= -1.0;
  return Q;
}

template <bool Full>
MatD qr_compute_r(const libdbl::CMat& m) {
  if (m.size() == 0) return MatD(0, 0);
  Eigen::HouseholderQR<MatD> qr(m.rows(), m.cols());
  qr.compute(m);
  const Eigen::Index min_size = std::min(m.rows(), m.cols());
  MatD R;
  if constexpr (Full) {
    R = qr.matrixQR();
    if (m.rows() > m.cols()) R.bottomRows(m.rows() - m.cols()).setZero();
  } else {
    R = qr.matrixQR().topLeftCorner(min_size, m.cols());
  }
  R.template triangularView<Eigen::StrictlyLower>().setZero();
  for (Eigen::Index i = 0; i < min_size; ++i)
    if (R(i, i) < 0.0) R.row(i) *= -1.0;
  return R;
}

MatD matrix_power_double(const libdbl::CMat& M, int n) {
  stanli::checks::check_square("matrix_power", "M", M);
  stanli::checks::check_nonnegative("matrix_power", "n", n);
  MatD MM = M;
  stanli::checks::check_finite("matrix_power", "M", MM);
  if (n == 0) return MatD::Identity(M.rows(), M.cols());
  const int64_t dim = M.rows();
  MatD result = MM;
  MatD tmp(dim, dim);
  for (int nn = n - 1; nn > 0; nn /= 2) {
    if (nn % 2 == 1) {
      eigen_dgemm_into(tmp.data(), dim, dim, dim, result.data(), dim, false,
                       MM.data(), dim, false, 1.0, 0.0);
      result.swap(tmp);
      --nn;
    }
    if (nn > 0) {
      eigen_dgemm_into(tmp.data(), dim, dim, dim, MM.data(), dim, false,
                       MM.data(), dim, false, 1.0, 0.0);
      MM.swap(tmp);
    }
  }
  return result;
}

template <bool Full>
void qr_q_fwd(KernelCtx& ctx) {
  const int64_t m = ctx.idata[0], n = ctx.idata[1];
  const auto a = libdbl::in_mat(ctx, 0, m, n);
  if constexpr (!Full) {
    if (m >= n && n > 0) {
#if defined(STANLI_HAS_JIT_SMALL_LINALG)
      if (n <= jit_small_linalg::kMaxDim && jit_small_linalg::active()) {
        MatD q = a;
        double tau_buf[jit_small_linalg::kMaxDim];
        if (jit_small_linalg::geqrf(m, n, q.data(), m, tau_buf) == 0) {
          double max_d = 0.0, min_d = std::abs(q(0, 0));
          for (int64_t i = 0; i < n; ++i) {
            const double d = std::abs(q(i, i));
            if (d > max_d) max_d = d;
            if (d < min_d) min_d = d;
          }
          if (max_d > 0.0 && min_d > 1e-12 * max_d) {
            bool neg[jit_small_linalg::kMaxDim];
            for (int64_t i = 0; i < n; ++i) neg[i] = q(i, i) < 0.0;
            if (jit_small_linalg::orgqr(m, n, q.data(), m, tau_buf) == 0) {
              for (int64_t i = 0; i < n; ++i) {
                if (neg[i]) q.col(i) *= -1.0;
              }
              libdbl::store_out(ctx, 0, q);
              return;
            }
          }
        }
      }
#endif
      if (dense_blas::use_qr(m, n)) {
        MatD q = a;
        std::vector<double> tau(static_cast<size_t>(n));
        if (dense_blas::geqrf(m, n, q.data(), m, tau.data()) == 0) {
          std::vector<bool> neg(static_cast<size_t>(n));
          for (int64_t i = 0; i < n; ++i)
            neg[static_cast<size_t>(i)] = q(i, i) < 0.0;
          if (dense_blas::orgqr(m, n, n, q.data(), m, tau.data()) == 0) {
            for (int64_t i = 0; i < n; ++i) {
              if (neg[static_cast<size_t>(i)]) q.col(i) *= -1.0;
            }
            libdbl::store_out(ctx, 0, q);
            return;
          }
        }
      }
    }
  }
  libdbl::store_out(ctx, 0, qr_compute_q<Full>(a));
}
template <bool Full>
void qr_r_fwd(KernelCtx& ctx) {
  const int64_t m = ctx.idata[0], n = ctx.idata[1];
  const auto a = libdbl::in_mat(ctx, 0, m, n);
  if constexpr (!Full) {
    if (m >= n && n > 0) {
#if defined(STANLI_HAS_JIT_SMALL_LINALG)
      if (n <= jit_small_linalg::kMaxDim && jit_small_linalg::active()) {
        MatD q = a;
        double tau_buf[jit_small_linalg::kMaxDim];
        if (jit_small_linalg::geqrf(m, n, q.data(), m, tau_buf) == 0) {
          double max_d = 0.0, min_d = std::abs(q(0, 0));
          for (int64_t i = 0; i < n; ++i) {
            const double d = std::abs(q(i, i));
            if (d > max_d) max_d = d;
            if (d < min_d) min_d = d;
          }
          if (max_d > 0.0 && min_d > 1e-12 * max_d) {
            MatD r = q.topLeftCorner(n, n);
            r.template triangularView<Eigen::StrictlyLower>().setZero();
            for (int64_t i = 0; i < n; ++i) {
              if (r(i, i) < 0.0) r.row(i) *= -1.0;
            }
            libdbl::store_out(ctx, 0, r);
            return;
          }
        }
      }
#endif
      if (dense_blas::use_qr(m, n)) {
        MatD q = a;
        std::vector<double> tau(static_cast<size_t>(n));
        if (dense_blas::geqrf(m, n, q.data(), m, tau.data()) == 0) {
          MatD r = q.topLeftCorner(n, n);
          r.template triangularView<Eigen::StrictlyLower>().setZero();
          for (int64_t i = 0; i < n; ++i) {
            if (r(i, i) < 0.0) r.row(i) *= -1.0;
          }
          libdbl::store_out(ctx, 0, r);
          return;
        }
      }
    }
  }
  libdbl::store_out(ctx, 0, qr_compute_r<Full>(a));
}
// Output: Q, then R.
template <bool Full>
void qr_fwd(KernelCtx& ctx) {
  const auto a = libdbl::in_mat(ctx, 0, ctx.idata[0], ctx.idata[1]);
  if (a.size() == 0) return;
  Eigen::HouseholderQR<MatD> qr(a.rows(), a.cols());
  qr.compute(a);
  const Eigen::Index min_size = std::min(a.rows(), a.cols());
  MatD Q = Full ? MatD(qr.householderQ())
                : MatD(qr.householderQ() * MatD::Identity(a.rows(), min_size));
  MatD R;
  if constexpr (Full) {
    R = qr.matrixQR();
    if (a.rows() > a.cols()) R.bottomRows(a.rows() - a.cols()).setZero();
  } else {
    R = qr.matrixQR().topLeftCorner(min_size, a.cols());
  }
  R.template triangularView<Eigen::StrictlyLower>().setZero();
  for (Eigen::Index i = 0; i < min_size; ++i) {
    if (qr.matrixQR().coeff(i, i) < 0.0) Q.col(i) *= -1.0;
    if (R(i, i) < 0.0) R.row(i) *= -1.0;
  }
  libdbl::store_out(ctx, 0, Q);
  libdbl::store_out(ctx, Q.size(), R);
}

// The seeds' shapes: the full Q is m x m and the full R m x n; the thin ones
// are m x k and k x n, with k = min(m, n).
template <bool Full, bool WithQ, bool WithR>
void qr_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t m = ctx.idata[0], n = ctx.idata[1];
  if (m * n == 0) return;
  const int64_t q_cols = Full ? m : std::min(m, n);
  const int64_t r_rows = Full ? m : std::min(m, n);
  const libdbl::CMat q_adj = libdbl::seed_mat(ctx, 0, m, WithQ ? q_cols : 0);
  const libdbl::CMat r_adj =
      libdbl::seed_mat(ctx, WithQ ? m * q_cols : 0, r_rows, WithR ? n : 0);
  qr_reverse(libdbl::in_mat(ctx, 0, m, n), WithQ ? &q_adj : nullptr,
             WithR ? &r_adj : nullptr, libdbl::adj_mat(ctx, 0, m, n));
}

// matrix_power(M, n). idata = {rows}; input 1 holds the power.
void matrix_power_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0];
  const int power = static_cast<int>(ctx.in[1].data[0]);
  libdbl::store_out(
      ctx, 0, matrix_power_double(libdbl::in_mat(ctx, 0, rows, rows), power));
}
void matrix_power_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t N = ctx.idata[0];
  const int n = static_cast<int>(ctx.in[1].data[0]);
  if (N == 0 || n == 0) return;
  const libdbl::CMat seed = libdbl::seed_mat(ctx, 0, N, N);
  libdbl::AdjMat M_adj = libdbl::adj_mat(ctx, 0, N, N);
  if (n == 1) {
    M_adj += seed;
    return;
  }
  std::vector<MatD> powers(n + 1);
  powers[0] = MatD::Identity(N, N);
  powers[1] = libdbl::in_mat(ctx, 0, N, N);
  for (int i = 2; i <= n; ++i) {
    powers[i].resize(N, N);
    eigen_dgemm_into(powers[i].data(), N, N, N, powers[1].data(), N, false,
                     powers[i - 1].data(), N, false, 1.0, 0.0);
  }
  const MatD& M_val = powers[1];
  MatD adj_C = seed;
  MatD adj_M = MatD::Zero(N, N);
  MatD tmp(N, N);
  for (int i = n; i > 1; --i) {
    eigen_dgemm_into(adj_M.data(), N, N, N, adj_C.data(), N, false,
                     powers[i - 1].data(), N, true, 1.0, 1.0);
    eigen_dgemm_into(tmp.data(), N, N, N, M_val.data(), N, true, adj_C.data(),
                     N, false, 1.0, 0.0);
    adj_C.swap(tmp);
  }
  M_adj += adj_M + adj_C;
}

}  // namespace

void register_library_qr_kernels() {
  register_kernel(OP_QR_Q,
                  Kernel{qr_q_fwd<true>, qr_bwd<true, true, false>, nullptr});
  register_kernel(OP_QR_R,
                  Kernel{qr_r_fwd<true>, qr_bwd<true, false, true>, nullptr});
  register_kernel(OP_QR_THIN_Q,
                  Kernel{qr_q_fwd<false>, qr_bwd<false, true, false>, nullptr});
  register_kernel(OP_QR_THIN_R,
                  Kernel{qr_r_fwd<false>, qr_bwd<false, false, true>, nullptr});
  register_kernel(OP_QR,
                  Kernel{qr_fwd<true>, qr_bwd<true, true, true>, nullptr});
  register_kernel(OP_QR_THIN,
                  Kernel{qr_fwd<false>, qr_bwd<false, true, true>, nullptr});
  register_kernel(OP_MATRIX_POWER,
                  Kernel{matrix_power_fwd, matrix_power_bwd, nullptr});
}

}  // namespace stanli
