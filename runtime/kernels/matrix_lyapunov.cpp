// Real continuous Lyapunov equation solver: A X + X A^T = C.
// Forward: fast closed forms for d = 1, 2; real Bartels-Stewart using
// Eigen::RealSchur (single Schur decomposition) for d >= 3.
// Backward: exact implicit-function pullback reusing forward (U, T) with one
// dual quasi-triangular solve A^T Z + Z A = dX (no second Schur), then
//   dC += Z,  dA += -(Z X^T + Z^T X)
// which is exact for both symmetric and non-symmetric C and dX.
#include <stanli/eigen_instances.hpp>  // first: see the header
#include "matrix_fns_impl.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();

void check_finite_mat(const char* name, const CMapM& m) {
  if (!m.allFinite())
    throw std::domain_error(std::string("solve_lyapunov: ") + name +
                            " contains non-finite values");
}

void solve_2x2(double a00, double a01, double a10, double a11, double b0,
               double b1, double& x0, double& x1, double tol) {
  if (std::abs(a10) > std::abs(a00)) {
    std::swap(a00, a10);
    std::swap(a01, a11);
    std::swap(b0, b1);
  }
  if (std::abs(a00) <= tol || !std::isfinite(a00))
    throw std::domain_error("solve_lyapunov: system is singular");
  const double m = a10 / a00;
  const double u11 = a11 - m * a01;
  if (std::abs(u11) <= tol || !std::isfinite(u11))
    throw std::domain_error("solve_lyapunov: system is singular");
  x1 = (b1 - m * b0) / u11;
  x0 = (b0 - a01 * x1) / a00;
  if (!std::isfinite(x0) || !std::isfinite(x1))
    throw std::domain_error("solve_lyapunov: solution is non-finite");
}

// 4x4 Gaussian elimination with partial pivoting (zero heap allocation).
void solve_4x4(double mat[4][4], double rhs[4], double sol[4], double tol) {
  for (int k = 0; k < 4; ++k) {
    int piv = k;
    double best = std::abs(mat[k][k]);
    for (int i = k + 1; i < 4; ++i) {
      const double v = std::abs(mat[i][k]);
      if (v > best) {
        best = v;
        piv = i;
      }
    }
    if (best <= tol || !std::isfinite(best))
      throw std::domain_error("solve_lyapunov: system is singular");
    if (piv != k) {
      for (int j = k; j < 4; ++j) std::swap(mat[k][j], mat[piv][j]);
      std::swap(rhs[k], rhs[piv]);
    }
    const double d = mat[k][k];
    for (int i = k + 1; i < 4; ++i) {
      const double f = mat[i][k] / d;
      for (int j = k + 1; j < 4; ++j) mat[i][j] -= f * mat[k][j];
      rhs[i] -= f * rhs[k];
    }
  }
  for (int i = 3; i >= 0; --i) {
    double s = rhs[i];
    for (int j = i + 1; j < 4; ++j) s -= mat[i][j] * sol[j];
    sol[i] = s / mat[i][i];
    if (!std::isfinite(sol[i]))
      throw std::domain_error("solve_lyapunov: solution is non-finite");
  }
}

void build_2x2_lyap_matrix(double a00, double a01, double a10, double a11,
                           double b00, double b01, double b10, double b11,
                           double m[4][4]) {
  // Solves A Y + Y B^T = R for column-major vec(Y) = [y00, y10, y01, y11].
  const double ak[2][2] = {{a00, a01}, {a10, a11}};
  const double bl[2][2] = {{b00, b01}, {b10, b11}};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) m[i][j] = 0.0;
  for (int p = 0; p < 2; ++p) {
    for (int q = 0; q < 2; ++q) {
      const int row = p + 2 * q;
      for (int a = 0; a < 2; ++a) m[row][a + 2 * q] += ak[p][a];
      for (int b = 0; b < 2; ++b) m[row][p + 2 * b] += bl[q][b];
    }
  }
}

struct SchurBlock {
  Eigen::Index start;
  Eigen::Index size;
};

// Solves T Y + Y T^T = R (Transposed == false) or
//        T^T Z + Z T = R (Transposed == true)
// in-place on R, where T is real quasi-upper-triangular (1x1 and 2x2 blocks).
template <bool Transposed>
void solve_quasi_tri_lyapunov(const CMapM& T, MapM& R, double tol) {
  const Eigen::Index n = T.rows();
  SchurBlock stack_blocks[32];
  std::vector<SchurBlock> heap_blocks;
  SchurBlock* blocks = stack_blocks;
  Eigen::Index nb = 0;
  if (n > 32) {
    heap_blocks.reserve(static_cast<size_t>(n));
    for (Eigen::Index i = 0; i < n;) {
      const Eigen::Index sz = (i + 1 < n && T(i + 1, i) != 0.0) ? 2 : 1;
      heap_blocks.push_back({i, sz});
      i += sz;
    }
    blocks = heap_blocks.data();
    nb = static_cast<Eigen::Index>(heap_blocks.size());
  } else {
    for (Eigen::Index i = 0; i < n;) {
      const Eigen::Index sz = (i + 1 < n && T(i + 1, i) != 0.0) ? 2 : 1;
      blocks[nb++] = {i, sz};
      i += sz;
    }
  }

  for (Eigen::Index step_j = 0; step_j < nb; ++step_j) {
    const Eigen::Index bj = Transposed ? step_j : (nb - 1 - step_j);
    const Eigen::Index l0 = blocks[bj].start;
    const Eigen::Index bl = blocks[bj].size;
    const Eigen::Index l1 = l0 + bl;

    for (Eigen::Index step_i = 0; step_i < nb; ++step_i) {
      const Eigen::Index bi = Transposed ? step_i : (nb - 1 - step_i);
      const Eigen::Index k0 = blocks[bi].start;
      const Eigen::Index bk = blocks[bi].size;
      const Eigen::Index k1 = k0 + bk;

      if (bk == 1 && bl == 1) {
        const double denom = T(k0, k0) + T(l0, l0);
        if (std::abs(denom) <= tol || !std::isfinite(denom))
          throw std::domain_error("solve_lyapunov: system is singular");
        const double y = R(k0, l0) / denom;
        if (!std::isfinite(y))
          throw std::domain_error("solve_lyapunov: solution is non-finite");
        R(k0, l0) = y;
      } else if (bk == 2 && bl == 1) {
        const double tll = T(l0, l0);
        const double a01 = Transposed ? T(k0 + 1, k0) : T(k0, k0 + 1);
        const double a10 = Transposed ? T(k0, k0 + 1) : T(k0 + 1, k0);
        double y0 = 0.0, y1 = 0.0;
        solve_2x2(T(k0, k0) + tll, a01, a10, T(k0 + 1, k0 + 1) + tll, R(k0, l0),
                  R(k0 + 1, l0), y0, y1, tol);
        R(k0, l0) = y0;
        R(k0 + 1, l0) = y1;
      } else if (bk == 1 && bl == 2) {
        const double tkk = T(k0, k0);
        const double b01 = Transposed ? T(l0 + 1, l0) : T(l0, l0 + 1);
        const double b10 = Transposed ? T(l0, l0 + 1) : T(l0 + 1, l0);
        double y0 = 0.0, y1 = 0.0;
        solve_2x2(T(l0, l0) + tkk, b01, b10, T(l0 + 1, l0 + 1) + tkk, R(k0, l0),
                  R(k0, l0 + 1), y0, y1, tol);
        R(k0, l0) = y0;
        R(k0, l0 + 1) = y1;
      } else {
        const double a01 = Transposed ? T(k0 + 1, k0) : T(k0, k0 + 1);
        const double a10 = Transposed ? T(k0, k0 + 1) : T(k0 + 1, k0);
        const double b01 = Transposed ? T(l0 + 1, l0) : T(l0, l0 + 1);
        const double b10 = Transposed ? T(l0, l0 + 1) : T(l0 + 1, l0);
        double m[4][4];
        build_2x2_lyap_matrix(T(k0, k0), a01, a10, T(k0 + 1, k0 + 1), T(l0, l0),
                              b01, b10, T(l0 + 1, l0 + 1), m);
        double rhs[4] = {R(k0, l0), R(k0 + 1, l0), R(k0, l0 + 1),
                         R(k0 + 1, l0 + 1)};
        double sol[4] = {};
        solve_4x4(m, rhs, sol, tol);
        R(k0, l0) = sol[0];
        R(k0 + 1, l0) = sol[1];
        R(k0, l0 + 1) = sol[2];
        R(k0 + 1, l0 + 1) = sol[3];
      }

      if constexpr (!Transposed) {
        if (k0 > 0)
          R.block(0, l0, k0, bl).noalias() -=
              T.block(0, k0, k0, bk) * R.block(k0, l0, bk, bl);
        if (l0 > 0)
          R.block(k0, 0, bk, l0).noalias() -=
              R.block(k0, l0, bk, bl) * T.block(0, l0, l0, bl).transpose();
      } else {
        if (k1 < n)
          R.block(k1, l0, n - k1, bl).noalias() -=
              T.block(k0, k1, bk, n - k1).transpose() * R.block(k0, l0, bk, bl);
        if (l1 < n)
          R.block(k0, l1, bk, n - l1).noalias() -=
              R.block(k0, l0, bk, bl) * T.block(l0, l1, bl, n - l1);
      }
    }
  }
}

void solve_lyapunov_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  const CMapM A(ctx.in[0].data, n, n);
  const CMapM C(ctx.in[1].data, n, n);
  check_finite_mat("A", A);
  check_finite_mat("C", C);
  MapM X(ctx.out.data, n, n);

  if (n == 1) {
    const double a00 = A(0, 0);
    if (a00 == 0.0)
      throw std::domain_error("solve_lyapunov: system is singular");
    const double x00 =
        std::fabs(a00) >= 1.0 ? 0.5 * (C(0, 0) / a00) : C(0, 0) / (2.0 * a00);
    if (!std::isfinite(x00))
      throw std::domain_error("solve_lyapunov: solution is non-finite");
    X(0, 0) = x00;
    if (!values_only(ctx)) ctx.scratch[0] = a00;
    return;
  }

  if (n == 2) {
    const double scale = A.cwiseAbs().maxCoeff();
    const double tol = 4.0 * kEps * scale;
    double m[4][4];
    build_2x2_lyap_matrix(A(0, 0), A(0, 1), A(1, 0), A(1, 1), A(0, 0), A(0, 1),
                          A(1, 0), A(1, 1), m);
    double rhs[4] = {C(0, 0), C(1, 0), C(0, 1), C(1, 1)};
    double sol[4] = {};
    solve_4x4(m, rhs, sol, tol);
    X(0, 0) = sol[0];
    X(1, 0) = sol[1];
    X(0, 1) = sol[2];
    X(1, 1) = sol[3];
    if (!values_only(ctx)) std::copy_n(A.data(), 4, ctx.scratch);
    return;
  }

  Eigen::RealSchur<MatD> schur(A, /*computeU=*/true);
  if (schur.info() != Eigen::Success)
    throw std::domain_error(
        "solve_lyapunov: RealSchur decomposition failed to converge");
  const MatD& U = schur.matrixU();
  const MatD& T = schur.matrixT();
  if (!U.allFinite() || !T.allFinite())
    throw std::domain_error(
        "solve_lyapunov: RealSchur produced non-finite factors");

  const double tol = 4.0 * kEps * T.cwiseAbs().maxCoeff();
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  ScratchMark mark(ctx_scratch(ctx));
  MapM R(mark.alloc<double>(nn), n, n);
  MapM tmp(mark.alloc<double>(nn), n, n);
  tmp.noalias() = U.transpose() * C;
  R.noalias() = tmp * U;
  solve_quasi_tri_lyapunov<false>(CMapM(T.data(), n, n), R, tol);
  tmp.noalias() = U * R;
  X.noalias() = tmp * U.transpose();
  if (!X.allFinite())
    throw std::domain_error("solve_lyapunov: solution is non-finite");

  if (!values_only(ctx)) {
    std::copy_n(U.data(), nn, ctx.scratch);
    std::copy_n(T.data(), nn, ctx.scratch + nn);
  }
}

void solve_lyapunov_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0 || (!ctx.in_adj[0].data && !ctx.in_adj[1].data)) return;
  const int64_t nn = n * n;
  const double* gp = ctx.out_adj_vec.data;
  if (std::all_of(gp, gp + nn, [](double x) { return x == 0.0; })) return;

  const CMapM X(ctx.out.data, n, n);
  const CMapM G(gp, n, n);

  if (n == 1) {
    const double a00 = ctx.scratch[0];
    const double g00 = G(0, 0);
    const bool large = std::fabs(a00) >= 1.0;
    const double z00 = large ? 0.5 * (g00 / a00) : g00 / (2.0 * a00);
    if (ctx.in_adj[1].data) ctx.in_adj[1].data[0] += z00;
    if (ctx.in_adj[0].data) {
      const double x00 = X(0, 0);
      ctx.in_adj[0].data[0] +=
          large ? -(g00 / a00) * x00
                : (std::fabs(x00) <= 1.0 ? -(2.0 * x00) * z00
                                         : -2.0 * (z00 * x00));
    }
    return;
  }

  if (n == 2) {
    const CMapM A(ctx.scratch, 2, 2);
    const double tol = 4.0 * kEps * A.cwiseAbs().maxCoeff();
    double m[4][4];
    build_2x2_lyap_matrix(A(0, 0), A(1, 0), A(0, 1), A(1, 1), A(0, 0), A(1, 0),
                          A(0, 1), A(1, 1), m);
    double rhs[4] = {G(0, 0), G(1, 0), G(0, 1), G(1, 1)};
    double sol[4] = {};
    solve_4x4(m, rhs, sol, tol);
    Eigen::Matrix2d Z;
    Z(0, 0) = sol[0];
    Z(1, 0) = sol[1];
    Z(0, 1) = sol[2];
    Z(1, 1) = sol[3];
    if (ctx.in_adj[1].data) MapM(ctx.in_adj[1].data, 2, 2) += Z;
    if (ctx.in_adj[0].data)
      MapM(ctx.in_adj[0].data, 2, 2).noalias() -=
          Z * X.transpose() + Z.transpose() * X;
    return;
  }

  const CMapM U(ctx.scratch, n, n);
  const CMapM T(ctx.scratch + nn, n, n);
  const double tol = 4.0 * kEps * T.cwiseAbs().maxCoeff();
  ScratchMark mark(ctx_scratch(ctx));
  MapM Zt(mark.alloc<double>(static_cast<size_t>(nn)), n, n);
  MapM tmp(mark.alloc<double>(static_cast<size_t>(nn)), n, n);
  tmp.noalias() = U.transpose() * G;
  Zt.noalias() = tmp * U;
  solve_quasi_tri_lyapunov<true>(T, Zt, tol);
  tmp.noalias() = U * Zt;
  MapM Z(mark.alloc<double>(static_cast<size_t>(nn)), n, n);
  Z.noalias() = tmp * U.transpose();
  if (ctx.in_adj[1].data) MapM(ctx.in_adj[1].data, n, n) += Z;
  if (ctx.in_adj[0].data)
    MapM(ctx.in_adj[0].data, n, n).noalias() -=
        Z * X.transpose() + Z.transpose() * X;
}

int64_t solve_lyapunov_scratch(const KernelShape& shape) {
  const int64_t n = shape.idata[0];
  if (n <= 0) return 0;
  if (n == 1) return 1;
  if (n == 2) return 4;
  return 2 * n * n;
}

}  // namespace

void register_matrix_lyapunov_kernels() {
  register_kernel(
      OP_SOLVE_LYAPUNOV,
      Kernel{solve_lyapunov_fwd, solve_lyapunov_bwd, solve_lyapunov_scratch,
             nullptr, backward_reads_out0_only});
}

}  // namespace stanli
