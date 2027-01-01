// Pure-double complex linear algebra kernels (Families 1, 6, 7):
//   OP_COMPLEX_FFT           fft / inv_fft / fft2 / inv_fft2
//   OP_COMPLEX_MDIVIDE_RIGHT mdivide_right (plain transpose, LU stash)
//   OP_SOLVE_SYLVESTER       A X + X B = C (Bartels-Stewart, implicit dual)
#include <stanli/eigen_instances.hpp>  // first: see the header
#include "complex_linalg_common.hpp"
#include "matrix_fns_impl.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <unsupported/Eigen/FFT>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

using namespace cx_linalg;

// ---- Family 1: OP_COMPLEX_FFT --------------------------------------------
// in = {re, im}, out = {out_re, out_im}, idata = {rows, cols}.
// variant: kFft1D / kInvFft1D / kFft2D / kInvFft2D.

// Keep OP_COMPLEX_FFT stateless (preserving LICM, CSE, parfor, and dynamic
// lowering) while caching Eigen::FFT twiddle plans per thread. MinGW DLLs
// require trivially destructible TLS, so fall back to a local instance there.
#if !defined(__MINGW32__)
inline Eigen::FFT<double>& cached_fft() {
  thread_local Eigen::FFT<double> fft;
  return fft;
}
#endif

// Reset the thread-local plan cache on exception so a partial factorize()
// (which populates twiddles before allocating factors) cannot poison future
// calls on the same thread.
inline void run_fft(bool inverse, Cplx* out, const Cplx* in, int n) {
#if !defined(__MINGW32__)
  Eigen::FFT<double>& fft = cached_fft();
  try {
    if (inverse) {
      fft.inv(out, in, n);
    } else {
      fft.fwd(out, in, n);
    }
  } catch (...) {
    fft = Eigen::FFT<double>();
    throw;
  }
#else
  Eigen::FFT<double> fft;
  if (inverse) {
    fft.inv(out, in, n);
  } else {
    fft.fwd(out, in, n);
  }
#endif
}

void unpack_cplx(const double* re, const double* im, Cplx* dst, int64_t len) {
  for (int64_t i = 0; i < len; ++i) dst[i] = Cplx(re[i], im[i]);
}

void pack_cplx(const Cplx* src, double* re, double* im, int64_t len) {
  for (int64_t i = 0; i < len; ++i) {
    re[i] = src[i].real();
    im[i] = src[i].imag();
  }
}

void accum_cplx(const Cplx* src, double scale, double* re, double* im,
                int64_t len) {
  if (re) {
    for (int64_t i = 0; i < len; ++i) re[i] += scale * src[i].real();
  }
  if (im) {
    for (int64_t i = 0; i < len; ++i) im[i] += scale * src[i].imag();
  }
}

void apply_fft1d_buf(const Cplx* in, Cplx* out, int64_t n, bool inverse) {
  if (n <= 1) {
    if (n == 1) out[0] = in[0];
    return;
  }
  run_fft(inverse, out, in, static_cast<int>(n));
}

void apply_fft2d_buf(const Cplx* in, Cplx* out, int64_t r, int64_t c,
                     bool inverse, ScratchArena* arena) {
  if (r == 0 || c == 0) return;
  if (r == 1 && c == 1) {
    out[0] = in[0];
    return;
  }
  const int64_t len = r * c;
  const int64_t max_dim = std::max(r, c);
  Cplx* tmp = arena->alloc<Cplx>(static_cast<size_t>(len));
  Cplx* line_in = arena->alloc<Cplx>(static_cast<size_t>(max_dim));
  Cplx* line_out = arena->alloc<Cplx>(static_cast<size_t>(max_dim));
  if (!inverse) {
    // fft2: fft on each row first, then fft on each column.
    for (int64_t i = 0; i < r; ++i) {
      if (c <= 1) {
        tmp[i] = in[i];
      } else {
        for (int64_t j = 0; j < c; ++j) line_in[j] = in[i + j * r];
        run_fft(false, line_out, line_in, static_cast<int>(c));
        for (int64_t j = 0; j < c; ++j) tmp[i + j * r] = line_out[j];
      }
    }
    for (int64_t j = 0; j < c; ++j) {
      if (r <= 1) {
        out[j * r] = tmp[j * r];
      } else {
        run_fft(false, out + j * r, tmp + j * r, static_cast<int>(r));
      }
    }
  } else {
    // inv_fft2: inv_fft on each column first, then inv_fft on each row.
    for (int64_t j = 0; j < c; ++j) {
      if (r <= 1) {
        tmp[j * r] = in[j * r];
      } else {
        run_fft(true, tmp + j * r, in + j * r, static_cast<int>(r));
      }
    }
    for (int64_t i = 0; i < r; ++i) {
      if (c <= 1) {
        out[i] = tmp[i];
      } else {
        for (int64_t j = 0; j < c; ++j) line_in[j] = tmp[i + j * r];
        run_fft(true, line_out, line_in, static_cast<int>(c));
        for (int64_t j = 0; j < c; ++j) out[i + j * r] = line_out[j];
      }
    }
  }
}

void complex_fft_fwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0];
  const int64_t c = ctx.idata[1];
  const int64_t len = r * c;
  if (len == 0) return;
  const uint8_t mode = ctx.variant & kFftModeMask;
  const bool is_2d = (mode == kFft2D || mode == kInvFft2D);
  const bool inv = (mode == kInvFft1D || mode == kInvFft2D);
  ScratchMark mark(ctx_scratch(ctx));
  ScratchArena* arena = mark.arena();
  Cplx* in_buf = arena->alloc<Cplx>(static_cast<size_t>(len));
  Cplx* out_buf = arena->alloc<Cplx>(static_cast<size_t>(len));
  unpack_cplx(ctx.in[0].data, ctx.in[1].data, in_buf, len);
  if (is_2d) {
    apply_fft2d_buf(in_buf, out_buf, r, c, inv, arena);
  } else {
    apply_fft1d_buf(in_buf, out_buf, len, inv);
  }
  pack_cplx(out_buf, ctx.out.data, ctx.out.data + len, len);
}

void complex_fft_bwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0];
  const int64_t c = ctx.idata[1];
  const int64_t len = r * c;
  if (len == 0 || (!ctx.in_adj[0].data && !ctx.in_adj[1].data)) return;
  const uint8_t mode = ctx.variant & kFftModeMask;
  const bool is_2d = (mode == kFft2D || mode == kInvFft2D);
  const bool inv = (mode == kInvFft1D || mode == kInvFft2D);
  // Real-coordinate adjoints: F^H = N * F^{-1}, (F^{-1})^H = (1/N) * F.
  // No extra conjugation is applied.
  const double scale =
      inv ? (1.0 / static_cast<double>(len)) : static_cast<double>(len);
  ScratchMark mark(ctx_scratch(ctx));
  ScratchArena* arena = mark.arena();
  Cplx* g_buf = arena->alloc<Cplx>(static_cast<size_t>(len));
  Cplx* bar_buf = arena->alloc<Cplx>(static_cast<size_t>(len));
  unpack_cplx(ctx.out_adj_vec.data, ctx.out_adj_vec.data + len, g_buf, len);
  if (is_2d) {
    apply_fft2d_buf(g_buf, bar_buf, r, c, !inv, arena);
  } else {
    apply_fft1d_buf(g_buf, bar_buf, len, !inv);
  }
  accum_cplx(bar_buf, scale, ctx.in_adj[0].data, ctx.in_adj[1].data, len);
}

// ---- Family 7: OP_COMPLEX_MDIVIDE_RIGHT ----------------------------------
// Solves X A = b via PartialPivLU<MatrixXcd>(A.transpose()), plain transpose.
// in = {b_re, b_im, A_re, A_im}, idata = {b_rows, b_cols, a_rows, a_cols}.
// out = {X_re, X_im}.
// scratch = {lu_re (n*n), lu_im (n*n), perm_indices (n)}.

void complex_mdivide_right_fwd(KernelCtx& ctx) {
  const int64_t b_rows = ctx.idata[0];
  const int64_t b_cols = ctx.idata[1];
  const int64_t a_rows = ctx.idata[2];
  const int64_t a_cols = ctx.idata[3];
  check_square("mdivide_right", "A", a_rows, a_cols);
  if (b_cols != a_rows) {
    throw std::invalid_argument(
        "mdivide_right: columns of b (" + std::to_string(b_cols) +
        ") must match rows of A (" + std::to_string(a_rows) + ")");
  }
  const int64_t m = b_rows;
  const int64_t n = a_rows;
  if (m == 0 || n == 0) return;

  const bool b_cx = (ctx.variant & kMdivideBComplex) != 0;
  const bool a_cx = (ctx.variant & kMdivideAComplex) != 0;
  MatXcd B = unpack_mat(ctx.in[0].data, b_cx ? ctx.in[1].data : nullptr, m, n);
  MatXcd A = unpack_mat(ctx.in[2].data, a_cx ? ctx.in[3].data : nullptr, n, n);

  Eigen::PartialPivLU<MatXcd> lu_AT(A.transpose());
  MatXcd X = lu_AT.solve(B.transpose()).transpose();
  pack_mat(X, ctx.out.data, ctx.out.data + m * n);

  if (!values_only(ctx)) {
    const int64_t nn = n * n;
    pack_mat(lu_AT.matrixLU(), ctx.scratch, ctx.scratch + nn);
    const auto& perm = lu_AT.permutationP().indices();
    double* p_dst = ctx.scratch + 2 * nn;
    for (int64_t i = 0; i < n; ++i) p_dst[i] = static_cast<double>(perm(i));
  }
}

void complex_mdivide_right_bwd(KernelCtx& ctx) {
  const int64_t m = ctx.idata[0];
  const int64_t n = ctx.idata[1];
  if (m == 0 || n == 0) return;
  const bool want_b = ctx.in_adj[0].data || ctx.in_adj[1].data;
  const bool want_a = ctx.in_adj[2].data || ctx.in_adj[3].data;
  if (!want_b && !want_a) return;

  const int64_t mn = m * n;
  const int64_t nn = n * n;
  MatXcd G = unpack_mat(ctx.out_adj_vec.data, ctx.out_adj_vec.data + mn, m, n);
  MatXcd LU = unpack_mat(ctx.scratch, ctx.scratch + nn, n, n);
  Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> P(
      static_cast<Eigen::Index>(n));
  const double* p_src = ctx.scratch + 2 * nn;
  for (int64_t i = 0; i < n; ++i) {
    P.indices()(i) = static_cast<int>(p_src[i]);
  }

  // Solve A^* W^T = G^T reusing stashed P * A^T = L * U (zero second LU):
  //   A^* = U^H * L^H * P  =>  U^H * L^H * (P * W^T) = G^T.
  MatXcd Z = LU.triangularView<Eigen::Upper>().adjoint().solve(G.transpose());
  LU.triangularView<Eigen::UnitLower>().adjoint().solveInPlace(Z);
  MatXcd Wt = P.transpose() * Z;
  MatXcd W = Wt.transpose();

  if (want_b) {
    accum_mat(W, ctx.in_adj[0].data,
              (ctx.variant & kMdivideBComplex) ? ctx.in_adj[1].data : nullptr);
  }
  if (want_a) {
    MatXcd X = unpack_mat(ctx.out.data, ctx.out.data + mn, m, n);
    MatXcd A_bar = -(X.adjoint() * W);
    accum_mat(A_bar, ctx.in_adj[2].data,
              (ctx.variant & kMdivideAComplex) ? ctx.in_adj[3].data : nullptr);
  }
}

int64_t complex_mdivide_right_scratch(const KernelShape& shape) {
  const int64_t n = shape.idata[2];
  if (n <= 0) return 0;
  return 2 * n * n + n;
}

// ---- Family 6: OP_SOLVE_SYLVESTER ----------------------------------------
// Solves A X + X B = C via Bartels-Stewart (Eigen::ComplexSchur<MatrixXcd>).
// in = {A_re, A_im, B_re, B_im, C_re, C_im} (*_im may be null/empty for real).
// idata = {a_rows, a_cols, b_rows, b_cols, c_rows, c_cols}.
// out = {X_re, X_im}.
// scratch = {U_re, U_im, TA_re, TA_im, V_re, V_im, TB_re, TB_im}.

void solve_tri_sylvester_fwd(const MatXcd& TA, const MatXcd& TB, MatXcd& X,
                             double tol) {
  const Eigen::Index m = TA.rows();
  const Eigen::Index n = TB.rows();
  for (Eigen::Index j = 0; j < n; ++j) {
    for (Eigen::Index i = m - 1; i >= 0; --i) {
      Cplx sum = X(i, j);
      for (Eigen::Index k = i + 1; k < m; ++k) sum -= TA(i, k) * X(k, j);
      for (Eigen::Index l = 0; l < j; ++l) sum -= X(i, l) * TB(l, j);
      const Cplx denom = TA(i, i) + TB(j, j);
      if (std::abs(denom) <= tol || !std::isfinite(denom.real()) ||
          !std::isfinite(denom.imag())) {
        throw std::domain_error("solve_sylvester: system is singular");
      }
      const Cplx val = sum / denom;
      if (!std::isfinite(val.real()) || !std::isfinite(val.imag())) {
        throw std::domain_error("solve_sylvester: solution is non-finite");
      }
      X(i, j) = val;
    }
  }
}

void solve_tri_sylvester_adj(const MatXcd& TA, const MatXcd& TB, MatXcd& Y,
                             double tol) {
  const Eigen::Index m = TA.rows();
  const Eigen::Index n = TB.rows();
  // Solves TA^H Y + Y TB^H = RHS (lower-triangular on both sides).
  for (Eigen::Index j = n - 1; j >= 0; --j) {
    for (Eigen::Index i = 0; i < m; ++i) {
      Cplx sum = Y(i, j);
      for (Eigen::Index k = 0; k < i; ++k) sum -= std::conj(TA(k, i)) * Y(k, j);
      for (Eigen::Index l = j + 1; l < n; ++l)
        sum -= Y(i, l) * std::conj(TB(j, l));
      const Cplx denom = std::conj(TA(i, i) + TB(j, j));
      if (std::abs(denom) <= tol || !std::isfinite(denom.real()) ||
          !std::isfinite(denom.imag())) {
        throw std::domain_error("solve_sylvester: system is singular");
      }
      const Cplx val = sum / denom;
      if (!std::isfinite(val.real()) || !std::isfinite(val.imag())) {
        throw std::domain_error("solve_sylvester: adjoint is non-finite");
      }
      Y(i, j) = val;
    }
  }
}

void solve_sylvester_fwd(KernelCtx& ctx) {
  const int64_t a_rows = ctx.idata[0], a_cols = ctx.idata[1];
  const int64_t b_rows = ctx.idata[2], b_cols = ctx.idata[3];
  const int64_t c_rows = ctx.idata[4], c_cols = ctx.idata[5];
  check_square("solve_sylvester", "A", a_rows, a_cols);
  check_square("solve_sylvester", "B", b_rows, b_cols);
  if (c_rows != a_rows || c_cols != b_rows) {
    throw std::invalid_argument(
        "solve_sylvester: C dimensions (" + std::to_string(c_rows) + "x" +
        std::to_string(c_cols) + ") must match (" + std::to_string(a_rows) +
        "x" + std::to_string(b_rows) + ")");
  }
  const int64_t m = a_rows;
  const int64_t n = b_rows;
  if (m == 0 || n == 0) return;

  MatXcd A = unpack_mat(ctx.in[0].data, ctx.in[1].data, m, m);
  MatXcd B = unpack_mat(ctx.in[2].data, ctx.in[3].data, n, n);
  MatXcd C = unpack_mat(ctx.in[4].data, ctx.in[5].data, m, n);
  check_finite_mat("solve_sylvester", "A", A);
  check_finite_mat("solve_sylvester", "B", B);
  check_finite_mat("solve_sylvester", "C", C);

  Eigen::ComplexSchur<MatXcd> schur_A(A, true);
  if (schur_A.info() != Eigen::Success)
    throw std::runtime_error(
        "solve_sylvester: Schur decomposition of A failed");
  Eigen::ComplexSchur<MatXcd> schur_B(B, true);
  if (schur_B.info() != Eigen::Success)
    throw std::runtime_error(
        "solve_sylvester: Schur decomposition of B failed");
  const MatXcd& U = schur_A.matrixU();
  const MatXcd& TA = schur_A.matrixT();
  const MatXcd& V = schur_B.matrixU();
  const MatXcd& TB = schur_B.matrixT();
  const double tol = spectral_tol(TA, TB);

  MatXcd X_tilde = U.adjoint() * C * V;
  solve_tri_sylvester_fwd(TA, TB, X_tilde, tol);
  MatXcd X = U * X_tilde * V.adjoint();
  if (!X.allFinite()) {
    throw std::domain_error("solve_sylvester: solution is non-finite");
  }
  pack_mat(X, ctx.out.data, ctx.out.data + m * n);

  if (!values_only(ctx)) {
    const int64_t mm = m * m;
    const int64_t nn = n * n;
    double* s = ctx.scratch;
    pack_mat(U, s, s + mm);
    pack_mat(TA, s + 2 * mm, s + 3 * mm);
    pack_mat(V, s + 4 * mm, s + 4 * mm + nn);
    pack_mat(TB, s + 4 * mm + 2 * nn, s + 4 * mm + 3 * nn);
  }
}

void solve_sylvester_bwd(KernelCtx& ctx) {
  const int64_t m = ctx.idata[0];
  const int64_t n = ctx.idata[2];
  if (m == 0 || n == 0) return;
  const bool want_a = ctx.in_adj[0].data || ctx.in_adj[1].data;
  const bool want_b = ctx.in_adj[2].data || ctx.in_adj[3].data;
  const bool want_c = ctx.in_adj[4].data || ctx.in_adj[5].data;
  if (!want_a && !want_b && !want_c) return;

  const int64_t mm = m * m;
  const int64_t nn = n * n;
  const int64_t mn = m * n;
  const double* s = ctx.scratch;
  MatXcd U = unpack_mat(s, s + mm, m, m);
  MatXcd TA = unpack_mat(s + 2 * mm, s + 3 * mm, m, m);
  MatXcd V = unpack_mat(s + 4 * mm, s + 4 * mm + nn, n, n);
  MatXcd TB = unpack_mat(s + 4 * mm + 2 * nn, s + 4 * mm + 3 * nn, n, n);
  const double tol = spectral_tol(TA, TB);

  MatXcd G = unpack_mat(ctx.out_adj_vec.data, ctx.out_adj_vec.data + mn, m, n);
  MatXcd Y_tilde = U.adjoint() * G * V;
  solve_tri_sylvester_adj(TA, TB, Y_tilde, tol);
  MatXcd Y = U * Y_tilde * V.adjoint();

  if (want_c) accum_mat(Y, ctx.in_adj[4].data, ctx.in_adj[5].data);
  if (want_a || want_b) {
    MatXcd X = unpack_mat(ctx.out.data, ctx.out.data + mn, m, n);
    if (want_a)
      accum_mat(-(Y * X.adjoint()), ctx.in_adj[0].data, ctx.in_adj[1].data);
    if (want_b)
      accum_mat(-(X.adjoint() * Y), ctx.in_adj[2].data, ctx.in_adj[3].data);
  }
}

int64_t solve_sylvester_scratch(const KernelShape& shape) {
  const int64_t m = shape.idata[0];
  const int64_t n = shape.idata[2];
  if (m <= 0 || n <= 0) return 0;
  return 4 * m * m + 4 * n * n;
}

}  // namespace

void register_complex_fft_solve_kernels() {
  register_kernel(OP_COMPLEX_FFT,
                  Kernel{complex_fft_fwd, complex_fft_bwd, nullptr});
  register_kernel(OP_COMPLEX_MDIVIDE_RIGHT,
                  Kernel{complex_mdivide_right_fwd, complex_mdivide_right_bwd,
                         complex_mdivide_right_scratch});
  register_kernel(OP_SOLVE_SYLVESTER,
                  Kernel{solve_sylvester_fwd, solve_sylvester_bwd,
                         solve_sylvester_scratch});
}

}  // namespace stanli
