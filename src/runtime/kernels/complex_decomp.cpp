// Pure-double complex decomposition kernels (Families 2, 3, 4, 5):
//   OP_COMPLEX_SCHUR      complex_schur_decompose / _t / _u
//   OP_COMPLEX_EIGEN      eigendecompose / eigenvalues / eigenvectors
//   OP_COMPLEX_EIGEN_SYM  eigendecompose_sym / eigenvalues_sym /
//   eigenvectors_sym OP_COMPLEX_SVD        svd / svd_U / svd_V /
//   singular_values (thin JacobiSVD)
#include <stanli/eigen_instances.hpp>  // first: see the header
#include "complex_linalg_common.hpp"
#include "matrix_fns_impl.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>

namespace stanli {
namespace {

using namespace cx_linalg;

bool all_zero_adj(const double* data, int64_t len) {
  if (!data) return true;
  for (int64_t i = 0; i < len; ++i) {
    if (data[i] != 0.0) return false;
  }
  return true;
}

// ---- Family 2: OP_COMPLEX_SCHUR ------------------------------------------
// A = U T U^H. in = {A_re, A_im}, idata = {rows, cols}.
// variant bits 0..1: kDecompFull (U,T) / kDecompFirstOnly (T) /
//                    kDecompSecondOnly (U); bit 2: kDecompInputReal.
// scratch = {U_re, U_im, T_re, T_im}.

void complex_schur_fwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  if (r == 0 || c == 0) return;  // Preserve empty shape before check_square.
  check_square("complex_schur_decompose", "m", r, c);
  const int64_t n = r;
  const int64_t nn = n * n;
  const uint8_t mode = ctx.variant & kDecompModeMask;
  const bool need_u = !values_only(ctx) || mode != kDecompFirstOnly;

  MatXcd U, T;
  if ((ctx.variant & kDecompInputReal) != 0) {
    MatXd A = unpack_real_mat(ctx.in[0].data, n, n);
    Eigen::ComplexSchur<MatXd> schur(A, need_u);
    if (schur.info() != Eigen::Success)
      throw std::runtime_error("complex_schur: decomposition failed");
    T = schur.matrixT();
    if (need_u) U = schur.matrixU();
  } else {
    MatXcd A = unpack_mat(ctx.in[0].data, ctx.in[1].data, n, n);
    Eigen::ComplexSchur<MatXcd> schur(A, need_u);
    if (schur.info() != Eigen::Success)
      throw std::runtime_error("complex_schur: decomposition failed");
    T = schur.matrixT();
    if (need_u) U = schur.matrixU();
  }

  if (mode == kDecompFull) {
    pack_mat(U, ctx.out.data, ctx.out.data + nn);
    pack_mat(T, ctx.out.data + 2 * nn, ctx.out.data + 3 * nn);
  } else if (mode == kDecompFirstOnly) {
    pack_mat(T, ctx.out.data, ctx.out.data + nn);
  } else {
    pack_mat(U, ctx.out.data, ctx.out.data + nn);
  }

  if (!values_only(ctx)) {
    pack_mat(U, ctx.scratch, ctx.scratch + nn);
    pack_mat(T, ctx.scratch + 2 * nn, ctx.scratch + 3 * nn);
  }
}

void complex_schur_bwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  if (r == 0 || c == 0 || (!ctx.in_adj[0].data && !ctx.in_adj[1].data)) return;
  if (all_zero_adj(ctx.out_adj_vec.data, ctx.out_adj_vec.len)) return;
  const int64_t n = r;
  const int64_t nn = n * n;
  const uint8_t mode = ctx.variant & kDecompModeMask;

  MatXcd U = unpack_mat(ctx.scratch, ctx.scratch + nn, n, n);
  MatXcd T = unpack_mat(ctx.scratch + 2 * nn, ctx.scratch + 3 * nn, n, n);
  MatXcd G_U = MatXcd::Zero(n, n);
  MatXcd G_T = MatXcd::Zero(n, n);
  const double* gp = ctx.out_adj_vec.data;
  if (mode == kDecompFull) {
    G_U = unpack_mat(gp, gp + nn, n, n);
    G_T = unpack_mat(gp + 2 * nn, gp + 3 * nn, n, n);
  } else if (mode == kDecompFirstOnly) {
    G_T = unpack_mat(gp, gp + nn, n, n);
  } else {
    G_U = unpack_mat(gp, gp + nn, n, n);
  }

  MatXcd M = G_T.triangularView<Eigen::Upper>();
  MatXcd Kc = U.adjoint() * G_U + T.adjoint() * M - M * T.adjoint();
  MatXcd R = Kc - Kc.adjoint();

  // Strictly lower-triangular Sylvester solve: (L T^H - T^H L)_{ij} = R_{ij}
  MatXcd L = MatXcd::Zero(n, n);
  for (Eigen::Index i = 1; i < n; ++i) {
    for (Eigen::Index j = i - 1; j >= 0; --j) {
      Cplx sum = R(i, j);
      for (Eigen::Index k = j + 1; k < i; ++k) {
        sum -= L(i, k) * std::conj(T(j, k));
        sum += std::conj(T(k, i)) * L(k, j);
      }
      L(i, j) = sum / (std::conj(T(j, j)) - std::conj(T(i, i)));
    }
  }

  MatXcd A_bar = U * (M + L) * U.adjoint();
  if ((ctx.variant & kDecompInputReal) != 0) {
    accum_mat_real(A_bar, ctx.in_adj[0].data);
  } else {
    accum_mat(A_bar, ctx.in_adj[0].data, ctx.in_adj[1].data);
  }
}

int64_t complex_schur_scratch(const KernelShape& shape) {
  const int64_t r = shape.idata[0], c = shape.idata[1];
  if (r <= 0 || c <= 0) return 0;
  return 4 * r * r;
}

// ---- Family 3: OP_COMPLEX_EIGEN ------------------------------------------
// A V = V diag(D). Real inputs use EigenSolver<MatrixXd>, complex inputs use
// ComplexEigenSolver<MatrixXcd>.
// in = {A_re, A_im}, idata = {rows, cols}.
// variant bits 0..1: kDecompFull (V,D) / kDecompFirstOnly (D) /
//                    kDecompSecondOnly (V); bit 2: kDecompInputReal.
// scratch = {V_re, V_im, D_re, D_im}.

void complex_eigen_fwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  if (r == 0 || c == 0) return;
  check_square("eigendecompose", "m", r, c);
  const int64_t n = r;
  const int64_t nn = n * n;
  const uint8_t mode = ctx.variant & kDecompModeMask;
  const bool need_v = !values_only(ctx) || mode != kDecompFirstOnly;

  MatXcd V;
  VecXcd D;
  if ((ctx.variant & kDecompInputReal) != 0) {
    MatXd A = unpack_real_mat(ctx.in[0].data, n, n);
    Eigen::EigenSolver<MatXd> solver(A, need_v);
    if (solver.info() != Eigen::Success)
      throw std::runtime_error("complex_eigen: decomposition failed");
    D = solver.eigenvalues();
    if (need_v) V = solver.eigenvectors();
  } else {
    MatXcd A = unpack_mat(ctx.in[0].data, ctx.in[1].data, n, n);
    Eigen::ComplexEigenSolver<MatXcd> solver(A, need_v);
    if (solver.info() != Eigen::Success)
      throw std::runtime_error("complex_eigen: decomposition failed");
    D = solver.eigenvalues();
    if (need_v) V = solver.eigenvectors();
  }

  if (mode == kDecompFull) {
    pack_mat(V, ctx.out.data, ctx.out.data + nn);
    pack_vec(D, ctx.out.data + 2 * nn, ctx.out.data + 2 * nn + n);
  } else if (mode == kDecompFirstOnly) {
    pack_vec(D, ctx.out.data, ctx.out.data + n);
  } else {
    pack_mat(V, ctx.out.data, ctx.out.data + nn);
  }

  if (!values_only(ctx)) {
    pack_mat(V, ctx.scratch, ctx.scratch + nn);
    pack_vec(D, ctx.scratch + 2 * nn, ctx.scratch + 2 * nn + n);
  }
}

void complex_eigen_bwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  if (r == 0 || c == 0 || (!ctx.in_adj[0].data && !ctx.in_adj[1].data)) return;
  if (all_zero_adj(ctx.out_adj_vec.data, ctx.out_adj_vec.len)) return;
  const int64_t n = r;
  const int64_t nn = n * n;
  const uint8_t mode = ctx.variant & kDecompModeMask;

  MatXcd V = unpack_mat(ctx.scratch, ctx.scratch + nn, n, n);
  VecXcd D = unpack_vec(ctx.scratch + 2 * nn, ctx.scratch + 2 * nn + n, n);
  MatXcd G_V = MatXcd::Zero(n, n);
  VecXcd G_D = VecXcd::Zero(n);
  const double* gp = ctx.out_adj_vec.data;
  if (mode == kDecompFull) {
    G_V = unpack_mat(gp, gp + nn, n, n);
    G_D = unpack_vec(gp + 2 * nn, gp + 2 * nn + n, n);
  } else if (mode == kDecompFirstOnly) {
    G_D = unpack_vec(gp, gp + n, n);
  } else {
    G_V = unpack_mat(gp, gp + nn, n, n);
  }

  // W = V^{-H}
  MatXcd W = Eigen::PartialPivLU<MatXcd>(V).inverse().adjoint();
  MatXcd core = MatXcd(G_D.asDiagonal());
  if (mode != kDecompFirstOnly && !all_zero_adj(gp, 2 * nn)) {
    // Unit-norm column projection (Eigen normalizes every eigenvector column).
    MatXcd J = V.adjoint() * G_V;
    VecXd diag_re = J.diagonal().real();
    MatXcd G_V_hat = G_V - V * diag_re.asDiagonal();
    MatXcd J_hat = V.adjoint() * G_V_hat;
    MatXcd F_conj = MatXcd::Zero(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
      for (Eigen::Index i = 0; i < n; ++i) {
        if (i != j) {
          F_conj(i, j) = std::conj(Cplx(1.0, 0.0) / (D(j) - D(i)));
        }
      }
    }
    core.noalias() += F_conj.cwiseProduct(J_hat);
  }

  MatXcd A_bar = W * core * V.adjoint();
  if ((ctx.variant & kDecompInputReal) != 0) {
    accum_mat_real(A_bar, ctx.in_adj[0].data);
  } else {
    accum_mat(A_bar, ctx.in_adj[0].data, ctx.in_adj[1].data);
  }
}

int64_t complex_eigen_scratch(const KernelShape& shape) {
  const int64_t r = shape.idata[0], c = shape.idata[1];
  if (r <= 0 || c <= 0) return 0;
  return 2 * r * r + 2 * r;
}

// ---- Family 4: OP_COMPLEX_EIGEN_SYM --------------------------------------
// check_symmetric (NOT Hermitian) + SelfAdjointEigenSolver<MatrixXcd>.
// Eigenvalues are real ascending returned as complex_vector (imag = 0).
// Backward folds Hermitian H into the lower triangle (real diagonal).
// scratch = {V_re, V_im, d_real}.

void complex_eigen_sym_fwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  if (r == 0 || c == 0) return;
  check_square("eigendecompose_sym", "m", r, c);
  const int64_t n = r;
  const int64_t nn = n * n;
  MatXcd A = unpack_mat(ctx.in[0].data, ctx.in[1].data, n, n);
  check_complex_symmetric("eigendecompose_sym", "m", A);

  const uint8_t mode = ctx.variant & kDecompModeMask;
  const bool need_vecs = !values_only(ctx) || mode != kDecompFirstOnly;
  const int opts =
      need_vecs ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly;
  Eigen::SelfAdjointEigenSolver<MatXcd> solver(A, opts);
  if (solver.info() != Eigen::Success)
    throw std::runtime_error(
        "complex_eigendecompose_sym: decomposition failed");
  VecXcd D = solver.eigenvalues().cast<Cplx>();

  if (mode == kDecompFirstOnly) {
    pack_vec(D, ctx.out.data, ctx.out.data + n);
  } else {
    const MatXcd& V = solver.eigenvectors();
    if (mode == kDecompFull) {
      pack_mat(V, ctx.out.data, ctx.out.data + nn);
      pack_vec(D, ctx.out.data + 2 * nn, ctx.out.data + 2 * nn + n);
    } else {
      pack_mat(V, ctx.out.data, ctx.out.data + nn);
    }
  }

  if (!values_only(ctx)) {
    const MatXcd& V = solver.eigenvectors();
    pack_mat(V, ctx.scratch, ctx.scratch + nn);
    const VecXd d = solver.eigenvalues();
    std::copy_n(d.data(), n, ctx.scratch + 2 * nn);
  }
}

void complex_eigen_sym_bwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  if (r == 0 || c == 0 || (!ctx.in_adj[0].data && !ctx.in_adj[1].data)) return;
  if (all_zero_adj(ctx.out_adj_vec.data, ctx.out_adj_vec.len)) return;
  const int64_t n = r;
  const int64_t nn = n * n;
  const uint8_t mode = ctx.variant & kDecompModeMask;

  MatXcd V = unpack_mat(ctx.scratch, ctx.scratch + nn, n, n);
  VecXd d(n);
  std::copy_n(ctx.scratch + 2 * nn, n, d.data());

  MatXcd G_V = MatXcd::Zero(n, n);
  VecXd g_d = VecXd::Zero(n);
  const double* gp = ctx.out_adj_vec.data;
  if (mode == kDecompFull) {
    G_V = unpack_mat(gp, gp + nn, n, n);
    std::copy_n(gp + 2 * nn, n, g_d.data());
  } else if (mode == kDecompFirstOnly) {
    std::copy_n(gp, n, g_d.data());
  } else {
    G_V = unpack_mat(gp, gp + nn, n, n);
  }

  MatXcd core = MatXcd(g_d.cast<Cplx>().asDiagonal());
  if (mode != kDecompFirstOnly && !all_zero_adj(gp, 2 * nn)) {
    MatXcd J = V.adjoint() * G_V;
    MatXcd skew = 0.5 * (J - J.adjoint());
    for (Eigen::Index j = 0; j < n; ++j) {
      for (Eigen::Index i = 0; i < n; ++i) {
        if (i != j) {
          core(i, j) += skew(i, j) / (d(j) - d(i));
        }
      }
    }
  }

  MatXcd H = V * core * V.adjoint();
  // Fold Hermitian H into the lower triangle (real diagonal) matching Eigen's
  // SelfAdjointEigenSolver read pattern.
  double* re_adj = ctx.in_adj[0].data;
  double* im_adj = ctx.in_adj[1].data;
  for (Eigen::Index j = 0; j < n; ++j) {
    if (re_adj != nullptr) re_adj[j * n + j] += H(j, j).real();
    for (Eigen::Index i = j + 1; i < n; ++i) {
      const Cplx v = 2.0 * H(i, j);
      if (re_adj != nullptr) re_adj[j * n + i] += v.real();
      if (im_adj != nullptr) im_adj[j * n + i] += v.imag();
    }
  }
}

int64_t complex_eigen_sym_scratch(const KernelShape& shape) {
  const int64_t r = shape.idata[0], c = shape.idata[1];
  if (r <= 0 || c <= 0) return 0;
  return 2 * r * r + r;
}

// ---- Family 5: OP_COMPLEX_SVD --------------------------------------------
// Thin JacobiSVD<MatrixXcd> (NOT BDCSVD). Singular values are real vector.
// out packing:
//   kSvdModeFull:   [U_re, U_im, d, V_re, V_im]
//   kSvdModeValues: [d]
//   kSvdModeU:      [U_re, U_im]
//   kSvdModeV:      [V_re, V_im]
// scratch = [U_re, U_im, d, V_re, V_im].

void complex_svd_fwd(KernelCtx& ctx) {
  const int64_t m = ctx.idata[0], n = ctx.idata[1];
  if (m == 0 || n == 0) return;
  const int64_t k = std::min(m, n);
  const int64_t mk = m * k;
  const int64_t nk = n * k;
  MatXcd A = unpack_mat(ctx.in[0].data, ctx.in[1].data, m, n);
  const uint8_t mode = ctx.variant & kSvdModeMask;
  const unsigned int opts = (!values_only(ctx) || mode != kSvdModeValues)
                                ? (Eigen::ComputeThinU | Eigen::ComputeThinV)
                                : 0u;
  Eigen::JacobiSVD<MatXcd> svd(A, opts);
  if (svd.info() != Eigen::Success)
    throw std::runtime_error("complex_svd: decomposition failed");
  const VecXd d = svd.singularValues();
  const bool have_uv = (opts != 0u);

  if (mode == kSvdModeFull) {
    pack_mat(svd.matrixU(), ctx.out.data, ctx.out.data + mk);
    std::copy_n(d.data(), k, ctx.out.data + 2 * mk);
    pack_mat(svd.matrixV(), ctx.out.data + 2 * mk + k,
             ctx.out.data + 2 * mk + k + nk);
  } else if (mode == kSvdModeValues) {
    std::copy_n(d.data(), k, ctx.out.data);
  } else if (mode == kSvdModeU) {
    pack_mat(svd.matrixU(), ctx.out.data, ctx.out.data + mk);
  } else {
    pack_mat(svd.matrixV(), ctx.out.data, ctx.out.data + nk);
  }

  if (!values_only(ctx) && have_uv) {
    pack_mat(svd.matrixU(), ctx.scratch, ctx.scratch + mk);
    std::copy_n(d.data(), k, ctx.scratch + 2 * mk);
    pack_mat(svd.matrixV(), ctx.scratch + 2 * mk + k,
             ctx.scratch + 2 * mk + k + nk);
  }
}

void complex_svd_bwd(KernelCtx& ctx) {
  const int64_t m = ctx.idata[0], n = ctx.idata[1];
  if (m == 0 || n == 0 || (!ctx.in_adj[0].data && !ctx.in_adj[1].data)) return;
  if (all_zero_adj(ctx.out_adj_vec.data, ctx.out_adj_vec.len)) return;
  const int64_t k = std::min(m, n);
  const int64_t mk = m * k;
  const int64_t nk = n * k;
  const uint8_t mode = ctx.variant & kSvdModeMask;

  MatXcd U = unpack_mat(ctx.scratch, ctx.scratch + mk, m, k);
  VecXd d(k);
  std::copy_n(ctx.scratch + 2 * mk, k, d.data());
  MatXcd V =
      unpack_mat(ctx.scratch + 2 * mk + k, ctx.scratch + 2 * mk + k + nk, n, k);

  const double* gp = ctx.out_adj_vec.data;
  if (mode == kSvdModeValues) {
    VecXd g_d(k);
    std::copy_n(gp, k, g_d.data());
    MatXcd A_bar = U * g_d.cast<Cplx>().asDiagonal() * V.adjoint();
    accum_mat(A_bar, ctx.in_adj[0].data, ctx.in_adj[1].data);
    return;
  }

  MatXcd G_U = MatXcd::Zero(m, k);
  VecXd g_d = VecXd::Zero(k);
  MatXcd G_V = MatXcd::Zero(n, k);
  if (mode == kSvdModeFull) {
    G_U = unpack_mat(gp, gp + mk, m, k);
    std::copy_n(gp + 2 * mk, k, g_d.data());
    G_V = unpack_mat(gp + 2 * mk + k, gp + 2 * mk + k + nk, n, k);
  } else if (mode == kSvdModeU) {
    G_U = unpack_mat(gp, gp + mk, m, k);
  } else {
    G_V = unpack_mat(gp, gp + nk, n, k);
  }
  if (G_U.isZero(0.0) && G_V.isZero(0.0)) {
    MatXcd A_bar = U * g_d.cast<Cplx>().asDiagonal() * V.adjoint();
    accum_mat(A_bar, ctx.in_adj[0].data, ctx.in_adj[1].data);
    return;
  }

  MatXd F = MatXd::Zero(k, k);
  for (Eigen::Index j = 0; j < k; ++j) {
    const double sj2 = d(j) * d(j);
    for (Eigen::Index i = 0; i < k; ++i) {
      if (i != j) F(i, j) = 1.0 / (sj2 - d(i) * d(i));
    }
  }
  const VecXd d_inv = d.cwiseInverse();
  const MatXcd J_U = U.adjoint() * G_U;
  const MatXcd J_V = V.adjoint() * G_V;
  const MatXcd skew_U = J_U - J_U.adjoint();
  const MatXcd skew_V = J_V - J_V.adjoint();

  MatXcd core = MatXcd(g_d.cast<Cplx>().asDiagonal());
  core.noalias() +=
      F.cast<Cplx>().cwiseProduct(skew_U) * d.cast<Cplx>().asDiagonal();
  core.noalias() +=
      d.cast<Cplx>().asDiagonal() * F.cast<Cplx>().cwiseProduct(skew_V);
  // Complex diagonal phase term for gauge-invariant thin SVD pullbacks.
  for (Eigen::Index i = 0; i < k; ++i) {
    core(i, i) += Cplx(0.0, 0.5 * (J_U(i, i) - J_V(i, i)).imag() * d_inv(i));
  }

  MatXcd A_bar = U * core * V.adjoint();
  if (m > k) {
    A_bar.noalias() +=
        (G_U - U * J_U) * d_inv.cast<Cplx>().asDiagonal() * V.adjoint();
  }
  if (n > k) {
    A_bar.noalias() +=
        U * d_inv.cast<Cplx>().asDiagonal() * (G_V - V * J_V).adjoint();
  }
  accum_mat(A_bar, ctx.in_adj[0].data, ctx.in_adj[1].data);
}

int64_t complex_svd_scratch(const KernelShape& shape) {
  const int64_t m = shape.idata[0], n = shape.idata[1];
  if (m <= 0 || n <= 0) return 0;
  const int64_t k = std::min(m, n);
  return 2 * m * k + k + 2 * n * k;
}

}  // namespace

void register_complex_decomp_kernels() {
  register_kernel(OP_COMPLEX_SCHUR, Kernel{complex_schur_fwd, complex_schur_bwd,
                                           complex_schur_scratch});
  register_kernel(OP_COMPLEX_EIGEN, Kernel{complex_eigen_fwd, complex_eigen_bwd,
                                           complex_eigen_scratch});
  register_kernel(OP_COMPLEX_EIGEN_SYM,
                  Kernel{complex_eigen_sym_fwd, complex_eigen_sym_bwd,
                         complex_eigen_sym_scratch});
  register_kernel(OP_COMPLEX_SVD, Kernel{complex_svd_fwd, complex_svd_bwd,
                                         complex_svd_scratch});
}

}  // namespace stanli
