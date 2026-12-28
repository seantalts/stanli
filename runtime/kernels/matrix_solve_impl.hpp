// Shared by the matrix solve kernel pieces: matrix_solve.cpp (A \ B forward,
// and the registration of all six solves), matrix_solve_left_bwd.cpp (A \ B
// backward), matrix_solve_right.cpp (B / A) and matrix_solve_spd_tri.cpp (the
// SPD and lower-triangular solves). Zero Eigen or Stan Math includes: all
// dense factorizations and solves go through stanli::dense_blas::*_or_portable
// with stack buffers for small solves (n, k <= 8) and ScratchMark otherwise.
#ifndef STANLI_KERNELS_MATRIX_SOLVE_IMPL_HPP
#define STANLI_KERNELS_MATRIX_SOLVE_IMPL_HPP

#include <stanli/dense_blas.hpp>
#include <stanli/jit_small_linalg.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

#ifndef STAN_MATH_CONSTRAINT_TOLERANCE
#define STAN_MATH_CONSTRAINT_TOLERANCE 1E-8
#endif

namespace stanli {
// Forward-declared to keep this header free of Eigen and Stan Math includes.
void eigen_dgemm_into(double* out, int64_t m, int64_t n, int64_t k,
                      const double* a, int64_t lda, bool trans_a,
                      const double* b, int64_t ldb, bool trans_b, double alpha,
                      double beta);
void mdivide_left_bwd(KernelCtx& ctx);
void register_matrix_solve_right_kernels();
void register_matrix_solve_spd_tri_kernels();

namespace {

constexpr int64_t kSmallSolve = 8;
constexpr int64_t kSmallMatCap = kSmallSolve * kSmallSolve;
constexpr double kConstraintTolerance = STAN_MATH_CONSTRAINT_TOLERANCE;

// Plain left solve scratch layout when (variant & 1u) && n > 0:
//   [0, n*n):        factorization matrix (LU or QR)
//   [n*n, n*n + n):  0-based pivot indices (int64_t, LU) or tau (QR)
//   [n*n + n]:       tag double (0.0 = QR, 1.0 = LU)
// 0.0 denotes QR so zero-initialized buffers match legacy QR scratch.
constexpr double kLeftSolveScratchQR = 0.0;
constexpr double kLeftSolveScratchLU = 1.0;
// Relative pivot tolerance for LU: singular, near-singular, or non-finite
// factorizations fall back to Householder QR to match Stan Math's active
// overload behavior.
constexpr double kLuPivotRelTol = 1e-9;

enum class SolveKind { Plain, Spd, TriLow };

inline bool small_solve(int64_t n, int64_t k) noexcept {
  return n > 0 && k > 0 && n <= kSmallSolve && k <= kSmallSolve;
}

// ---- Validation helpers (matching Stan Math exception types & messages) ----

[[noreturn]] inline void throw_size_match(const char* fn, const char* expr_i,
                                          const char* name_i, int64_t i,
                                          const char* expr_j,
                                          const char* name_j, int64_t j) {
  std::ostringstream msg;
  msg << fn << ": " << expr_i << name_i << " (" << i << ") and " << expr_j
      << name_j << " (" << j << ") must match in size";
  throw std::invalid_argument(msg.str());
}

inline void check_square(const char* fn, const char* name, int64_t rows,
                         int64_t cols) {
  if (rows != cols) {
    throw_size_match(fn, "Expecting a square matrix; rows of ", name, rows,
                     "columns of ", name, cols);
  }
}

inline void check_multiplicable(const char* fn, const char* name1,
                                int64_t cols1, const char* name2,
                                int64_t rows2) {
  if (cols1 != rows2) {
    throw_size_match(fn, "Columns of ", name1, cols1, "Rows of ", name2, rows2);
  }
}

inline void check_symmetric(const char* fn, const char* name, const double* a,
                            int64_t rows, int64_t cols) {
  check_square(fn, name, rows, cols);
  if (rows <= 1) return;
  for (int64_t m = 0; m < rows; ++m) {
    for (int64_t n = m + 1; n < rows; ++n) {
      const double amn = a[m + n * rows];
      const double anm = a[n + m * rows];
      if (!(std::fabs(amn - anm) <= kConstraintTolerance)) {
        std::ostringstream msg;
        msg << fn << ": " << name << " is not symmetric. " << name << "["
            << (m + 1) << "," << (n + 1) << "] = " << amn << ", but " << name
            << "[" << (n + 1) << "," << (m + 1) << "] = " << anm;
        throw std::domain_error(msg.str());
      }
    }
  }
}

inline void check_not_nan(const char* fn, const char* name, const double* a,
                          int64_t rows, int64_t cols) {
  for (int64_t i = 0; i < rows; ++i) {
    for (int64_t j = 0; j < cols; ++j) {
      const double v = a[i + j * rows];
      if (std::isnan(v)) {
        std::ostringstream msg;
        msg << fn << ": " << name << "[" << (i + 1) << ", " << (j + 1)
            << "] is " << v << ", but must be not nan!";
        throw std::domain_error(msg.str());
      }
    }
  }
}

[[noreturn]] inline void throw_not_pos_definite(const char* fn,
                                                const char* name) {
  std::ostringstream msg;
  msg << fn << ": Matrix " << name << " is not positive definite";
  throw std::domain_error(msg.str());
}

// ---- Plain column-major helpers --------------------------------------------

inline bool all_finite(const double* p, int64_t len) noexcept {
  for (int64_t i = 0; i < len; ++i) {
    if (!std::isfinite(p[i])) return false;
  }
  return true;
}

inline bool diag_pos_finite(const double* a, int64_t n, int64_t lda) noexcept {
  for (int64_t i = 0; i < n; ++i) {
    const double d = a[i + i * lda];
    if (!std::isfinite(d) || !(d > 0.0)) return false;
  }
  return true;
}

inline bool diag_pos(const double* a, int64_t n, int64_t lda) noexcept {
  for (int64_t i = 0; i < n; ++i) {
    if (!(a[i + i * lda] > 0.0)) return false;
  }
  return true;
}

inline void copy_mat(double* dst, const double* src, int64_t len) noexcept {
  if (len > 0 && dst != src) {
    std::memcpy(dst, src, static_cast<size_t>(len) * sizeof(double));
  }
}

inline bool copy_and_check_finite(double* dst, const double* src, int64_t len,
                                  int64_t* nnz = nullptr) noexcept {
  int ok = 1;
  int64_t nz = 0;
  for (int64_t i = 0; i < len; ++i) {
    const double v = src[i];
    if (dst != src) dst[i] = v;
    ok &= static_cast<int>(std::isfinite(v));
    nz += (v != 0.0);
  }
  if (nnz != nullptr) *nnz = nz;
  return ok != 0;
}

inline void copy_lower_tri(double* dst, const double* src, int64_t n) noexcept {
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t i = 0; i < j; ++i) dst[i + j * n] = 0.0;
    for (int64_t i = j; i < n; ++i) dst[i + j * n] = src[i + j * n];
  }
}

inline void copy_transpose(double* dst, const double* src, int64_t src_rows,
                           int64_t src_cols) noexcept {
  for (int64_t j = 0; j < src_cols; ++j) {
    for (int64_t i = 0; i < src_rows; ++i) {
      dst[j + i * src_cols] = src[i + j * src_rows];
    }
  }
}

inline void add_inplace(double* dst, const double* src, int64_t len) noexcept {
  for (int64_t i = 0; i < len; ++i) dst[i] += src[i];
}

inline void sub_inplace(double* dst, const double* src, int64_t len) noexcept {
  for (int64_t i = 0; i < len; ++i) dst[i] -= src[i];
}

inline void add_transpose_inplace(double* dst, const double* src,
                                  int64_t src_rows, int64_t src_cols) noexcept {
  for (int64_t j = 0; j < src_cols; ++j) {
    for (int64_t i = 0; i < src_rows; ++i) {
      dst[j + i * src_cols] += src[i + j * src_rows];
    }
  }
}

inline void sub_lower_tri_inplace(double* dst, const double* src, int64_t n,
                                  bool transpose_src = false) noexcept {
  if (!transpose_src) {
    for (int64_t j = 0; j < n; ++j) {
      for (int64_t i = j; i < n; ++i) dst[i + j * n] -= src[i + j * n];
    }
  } else {
    for (int64_t j = 0; j < n; ++j) {
      for (int64_t i = j; i < n; ++i) dst[i + j * n] -= src[j + i * n];
    }
  }
}

// Eigen's vector triangular solve skips zero RHS entries (so 0/0 -> 0 and
// 0/NaN -> 0 rather than IEEE NaN), which Stan Math's vector solves exhibit.
inline void trsv_unit_lower_skip_zero(int64_t n, const double* a, int64_t lda,
                                      double* x) noexcept {
  for (int64_t j = 0; j < n; ++j) {
    if (x[j] == 0.0) continue;
    const double* aj = a + j * lda;
    const double xj = x[j];
    for (int64_t i = j + 1; i < n; ++i) x[i] -= aj[i] * xj;
  }
}

inline void trsv_upper_skip_zero(int64_t n, const double* a, int64_t lda,
                                 double* x) noexcept {
  for (int64_t j = n - 1; j >= 0; --j) {
    if (x[j] == 0.0) continue;
    const double* aj = a + j * lda;
    const double xj = x[j] / aj[j];
    x[j] = xj;
    for (int64_t i = 0; i < j; ++i) x[i] -= aj[i] * xj;
  }
}

inline void trsv_upper_trans_skip_zero(int64_t n, const double* a, int64_t lda,
                                       double* x) noexcept {
  for (int64_t j = 0; j < n; ++j) {
    const double* aj = a + j * lda;
    double s = x[j];
    for (int64_t i = 0; i < j; ++i) s -= aj[i] * x[i];
    x[j] = (s == 0.0) ? 0.0 : (s / aj[j]);
  }
}

// Partial-pivoting LU skipping zero columns (same pivots as LAPACK dgetrf).
inline int getrf_skip_zero(int64_t n, double* a, int64_t* piv) noexcept {
  for (int64_t k = 0; k < n; ++k) {
    double* ak = a + k * n;
    int64_t p = k;
    double best = std::fabs(ak[k]);
    for (int64_t i = k + 1; i < n; ++i)
      if (double v = std::fabs(ak[i]); v > best) best = v, p = i;
    piv[k] = p;
    const double diag = ak[p];
    if (diag == 0.0) return static_cast<int>(k + 1);
    if (p != k)
      for (int64_t j = 0; j < n; ++j) std::swap(a[k + j * n], a[p + j * n]);
    const double inv = 1.0 / diag;
    const bool ok = std::isfinite(inv) && inv != 0.0;
    for (int64_t i = k + 1; i < n; ++i) ak[i] = ok ? ak[i] * inv : ak[i] / diag;
    for (int64_t j = k + 1; j < n; ++j) {
      double* aj = a + j * n;
      if (const double ajk = aj[k]; ajk != 0.0)
        for (int64_t i = k + 1; i < n; ++i) aj[i] -= ak[i] * ajk;
    }
  }
  return 0;
}

inline double dot_sub_u4(double s0, const double* a, const double* x, int64_t i,
                         int64_t hi) noexcept {
  double s1 = 0.0, s2 = 0.0, s3 = 0.0;
  for (; i + 3 < hi; i += 4)
    s0 -= a[i] * x[i], s1 -= a[i + 1] * x[i + 1], s2 -= a[i + 2] * x[i + 2],
        s3 -= a[i + 3] * x[i + 3];
  double s = (s0 + s1) + (s2 + s3);
  for (; i < hi; ++i) s -= a[i] * x[i];
  return s;
}

// Direct stride-1 vector triangular solves for k == 1 LU solutions.
inline void solve_lu_rhs(bool trans, int64_t n, int64_t k, const double* lu,
                         const int64_t* piv, double* x) {
  if (k != 1 || n < 16)
    return dense_blas::getrs_or_portable(trans, n, k, lu, n, piv, x, n);
  if (!trans) {
    for (int64_t i = 0; i < n; ++i)
      if (piv[i] != i) std::swap(x[i], x[piv[i]]);
    trsv_unit_lower_skip_zero(n, lu, n, x);
    trsv_upper_skip_zero(n, lu, n, x);
  } else {
    for (int64_t j = 0; j < n; ++j)
      x[j] = dot_sub_u4(x[j], lu + j * n, x, 0, j) / lu[j + j * n];
    for (int64_t j = n - 1; j >= 0; --j)
      x[j] = dot_sub_u4(x[j], lu + j * n, x, j + 1, n);
    for (int64_t i = n - 1; i >= 0; --i)
      if (piv[i] != i) std::swap(x[i], x[piv[i]]);
  }
}

inline void write_left_solve_tag(double* scratch, int64_t n, double tag) {
  if (scratch != nullptr) scratch[n * (n + 1)] = tag;
}

inline bool is_left_solve_lu_scratch(const double* scratch, int64_t n) {
  return scratch != nullptr && scratch[n * (n + 1)] == kLeftSolveScratchLU;
}

inline bool lu_factor_ok(const double* lu_mat, int64_t n) noexcept {
  if (n <= 0) return false;
  double max_diag = 0.0;
  double min_diag = std::numeric_limits<double>::infinity();
  for (int64_t i = 0; i < n; ++i) {
    const double d = std::abs(lu_mat[i + i * n]);
    if (!std::isfinite(d)) return false;
    if (d > max_diag) max_diag = d;
    if (d < min_diag) min_diag = d;
  }
  return max_diag > 0.0 && min_diag > kLuPivotRelTol * max_diag;
}

inline void solve_spd_in_place(int64_t n, int64_t k, bool left, const double* l,
                               double* b) {
  const int64_t m = left ? n : k;
  const int64_t cols = left ? k : n;
  const int64_t ldb = left ? n : k;
  if (left) {
    if (dense_blas::use_solve(n)) {
      dense_blas::trsm_lower(true, false, m, cols, 1.0, l, n, b, ldb);
      dense_blas::trsm_lower(true, true, m, cols, 1.0, l, n, b, ldb);
      return;
    }
    dense_blas::trsm_or_portable(true, true, false, false, m, cols, 1.0, l, n,
                                 b, ldb);
    dense_blas::trsm_or_portable(true, true, true, false, m, cols, 1.0, l, n, b,
                                 ldb);
  } else {
    // X * L * L^T = B => X = (B * L^{-T}) * L^{-1}.
    if (dense_blas::use_solve(n)) {
      dense_blas::trsm_lower(false, true, m, cols, 1.0, l, n, b, ldb);
      dense_blas::trsm_lower(false, false, m, cols, 1.0, l, n, b, ldb);
      return;
    }
    dense_blas::trsm_or_portable(false, true, true, false, m, cols, 1.0, l, n,
                                 b, ldb);
    dense_blas::trsm_or_portable(false, true, false, false, m, cols, 1.0, l, n,
                                 b, ldb);
  }
}

// Active plain left solve using Householder QR (small solves or LU fallback).
inline void qr_solve_fwd(KernelCtx& ctx, int64_t n, int64_t k, const double* a,
                         const double* b) {
  const bool is_vec = (ctx.variant & 2u) != 0u;
  const bool use_stack = small_solve(n, k);
  double stack_qr[kSmallMatCap];
  double stack_tau[kSmallSolve];
  double stack_rhs[kSmallMatCap];
  ScratchMark mark(use_stack ? nullptr : ctx_scratch(ctx));

  double* qr = use_stack ? stack_qr
               : (ctx.scratch != nullptr)
                   ? ctx.scratch
                   : mark.alloc<double>(static_cast<size_t>(n * n));
  double* tau = use_stack ? stack_tau
                : (ctx.scratch != nullptr)
                    ? (ctx.scratch + n * n)
                    : mark.alloc<double>(static_cast<size_t>(n));
  copy_mat(qr, a, n * n);
  dense_blas::geqrf_or_portable(n, n, qr, n, tau);
  if (ctx.scratch != nullptr) {
    if (qr != ctx.scratch) copy_mat(ctx.scratch, qr, n * n);
    if (tau != ctx.scratch + n * n) copy_mat(ctx.scratch + n * n, tau, n);
    write_left_solve_tag(ctx.scratch, n, kLeftSolveScratchQR);
  }

  double* rhs = use_stack ? stack_rhs
                : !dense_blas::buffers_overlap(ctx.out.data, n * k, a, n * n)
                    ? ctx.out.data
                    : mark.alloc<double>(static_cast<size_t>(n * k));
  copy_mat(rhs, b, n * k);
  dense_blas::ormqr_or_portable(true, true, n, k, n, qr, n, tau, rhs, n);
  if (is_vec && k == 1) {
    trsv_upper_skip_zero(n, qr, n, rhs);
  } else {
    dense_blas::trsm_or_portable(true, false, false, false, n, k, 1.0, qr, n,
                                 rhs, n);
  }
  copy_mat(ctx.out.data, rhs, n * k);
}

// Active plain left solve for matrices above kSmallSolve: partial-pivoting LU
// with transparent fallback to Householder QR for non-finite inputs, singular
// or near-singular pivots, or non-finite results.
inline void lu_or_qr_solve_fwd(KernelCtx& ctx, int64_t n, int64_t k,
                               const double* a, const double* b) {
  ScratchMark mark(ctx_scratch(ctx));
  double* lu = ctx.scratch != nullptr
                   ? ctx.scratch
                   : mark.alloc<double>(static_cast<size_t>(n * n));
  int64_t nnz = 0;
  if (copy_and_check_finite(lu, a, n * n, &nnz)) {
    int64_t* piv = mark.alloc<int64_t>(static_cast<size_t>(n));
    const int info = (n >= 16 && n <= 64 && nnz * 2 <= n * n)
                         ? getrf_skip_zero(n, lu, piv)
                         : dense_blas::getrf_or_portable(n, n, lu, n, piv);
    if (info == 0 && lu_factor_ok(lu, n)) {
      const bool direct_out =
          !dense_blas::buffers_overlap(ctx.out.data, n * k, a, n * n) &&
          !dense_blas::buffers_overlap(ctx.out.data, n * k, b, n * k) &&
          !dense_blas::buffers_overlap(ctx.out.data, n * k, lu, n * n);
      double* x = direct_out ? ctx.out.data
                             : mark.alloc<double>(static_cast<size_t>(n * k));
      if (copy_and_check_finite(x, b, n * k)) {
        solve_lu_rhs(false, n, k, lu, piv, x);
        if (all_finite(x, n * k)) {
          if (ctx.scratch != nullptr) {
            std::memcpy(ctx.scratch + n * n, piv,
                        static_cast<size_t>(n) * sizeof(int64_t));
            write_left_solve_tag(ctx.scratch, n, kLeftSolveScratchLU);
          }
          if (!direct_out) copy_mat(ctx.out.data, x, n * k);
          return;
        }
      }
    }
  }
  qr_solve_fwd(ctx, n, k, a, b);
}

// Plain LU forward (inactive/value-only left solve, or right plain solve).
inline void lu_solve_plain_fwd(KernelCtx& ctx, bool left, int64_t n, int64_t k,
                               const double* a, const double* b) {
  const bool is_vec = (ctx.variant & 2u) != 0u;
  const bool use_stack = small_solve(n, k);
  double stack_lu[kSmallMatCap];
  int64_t stack_piv[kSmallSolve];
  double stack_y[kSmallMatCap];
  ScratchMark mark(use_stack ? nullptr : ctx_scratch(ctx));

  double* lu =
      use_stack ? stack_lu : mark.alloc<double>(static_cast<size_t>(n * n));
  int64_t* piv =
      use_stack ? stack_piv : mark.alloc<int64_t>(static_cast<size_t>(n));
  double* y =
      use_stack ? stack_y : mark.alloc<double>(static_cast<size_t>(n * k));
  if (left) {
    copy_mat(lu, a, n * n);
    const int info = dense_blas::getrf_or_portable(n, n, lu, n, piv);
    copy_mat(y, b, n * k);
    if (is_vec && k == 1 && (info != 0 || !all_finite(lu, n * n))) {
      // Match Eigen::PartialPivLU::solve(Vector) skipping zero entries on 0/0
      // and non-finite factors (e.g. A = [[NaN]], b = [0] -> [0]).
      for (int64_t r = 0; r < n; ++r) {
        if (piv[r] != r) std::swap(y[r], y[piv[r]]);
      }
      trsv_unit_lower_skip_zero(n, lu, n, y);
      trsv_upper_skip_zero(n, lu, n, y);
    } else if (info == 0) {
      dense_blas::getrs_or_portable(false, n, k, lu, n, piv, y, n);
    } else {
      dense_blas::portable::getrs(false, n, k, lu, n, piv, y, n);
    }
    copy_mat(ctx.out.data, y, n * k);
  } else {
    // Match Stan Math's mdivide_right: A^T.lu().solve(b^T).transpose().
    // Factoring A^T directly matches pivot selection and IEEE 0/0 / inf
    // semantics in backward substitution on singular matrices.
    copy_transpose(lu, a, n, n);
    const int info = dense_blas::getrf_or_portable(n, n, lu, n, piv);
    copy_transpose(y, b, k, n);
    if (info == 0) {
      dense_blas::getrs_or_portable(false, n, k, lu, n, piv, y, n);
    } else {
      dense_blas::portable::getrs(false, n, k, lu, n, piv, y, n);
    }
    copy_transpose(ctx.out.data, y, n, k);
  }
}

template <bool Left, SolveKind Kind = SolveKind::Plain>
void solve_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0], k = ctx.idata[1];
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  const int64_t br = Left ? n : k, bc = Left ? k : n;
  const double* a = ctx.in[ai].data;
  const double* b = ctx.in[bi].data;

#if defined(STANLI_HAS_JIT_SMALL_LINALG)
  if (n >= 1 && n <= jit_small_linalg::kMaxDim && k >= 1) {
    if constexpr (Left && Kind == SolveKind::Plain) {
      if ((ctx.variant & 1u) && !values_only(ctx)) {
        check_square("mdivide_left", "A", n, n);
        check_multiplicable("mdivide_left", "A", n, "B", br);
        double* qr_out = ctx.scratch;
        double* tau_out = ctx.scratch ? ctx.scratch + n * n : nullptr;
        if (jit_small_linalg::qr_solve_fwd(n, k, a, n, b, n, ctx.out.data, n,
                                           qr_out, tau_out) == 0) {
          write_left_solve_tag(ctx.scratch, n, kLeftSolveScratchQR);
          return;
        }
      }
    } else if constexpr (Kind == SolveKind::Spd) {
      constexpr const char* fn =
          Left ? "mdivide_left_spd" : "mdivide_right_spd";
      if constexpr (Left)
        check_multiplicable(fn, "A", n, "b", br);
      else
        check_multiplicable(fn, "b", bc, "A", n);
      const int rc =
          Left ? jit_small_linalg::spd_solve_left_fwd(
                     n, k, a, n, b, n, ctx.out.data, n, kConstraintTolerance)
               : jit_small_linalg::spd_solve_right_fwd(
                     n, k, a, n, b, k, ctx.out.data, k, kConstraintTolerance);
      if (rc == 0) return;
    }
  }
#endif

  if constexpr (Kind == SolveKind::TriLow) {
    constexpr const char* fn =
        Left ? "mdivide_left_tri_low" : "mdivide_right_tri";
    check_square(fn, "A", n, n);
    if constexpr (Left)
      check_multiplicable(fn, "A", n, "b", br);
    else
      check_multiplicable(fn, "b", bc, "A", n);
    if (n == 0 || k == 0) return;
    const bool overlap =
        dense_blas::buffers_overlap(ctx.out.data, br * bc, a, n * n);
    if (!overlap) {
      copy_mat(ctx.out.data, b, br * bc);
      dense_blas::trsm_or_portable(Left, true, false, false, br, bc, 1.0, a, n,
                                   ctx.out.data, br);
      return;
    }
    const bool use_stack = small_solve(n, k);
    double stack_y[kSmallMatCap];
    ScratchMark mark(use_stack ? nullptr : ctx_scratch(ctx));
    double* y =
        use_stack ? stack_y : mark.alloc<double>(static_cast<size_t>(br * bc));
    copy_mat(y, b, br * bc);
    dense_blas::trsm_or_portable(Left, true, false, false, br, bc, 1.0, a, n, y,
                                 br);
    copy_mat(ctx.out.data, y, br * bc);
    return;
  }

  if constexpr (Kind == SolveKind::Spd) {
    constexpr const char* fn = Left ? "mdivide_left_spd" : "mdivide_right_spd";
    if constexpr (Left)
      check_multiplicable(fn, "A", n, "b", br);
    else
      check_multiplicable(fn, "b", bc, "A", n);
    check_symmetric(fn, "A", a, n, n);
    check_not_nan(fn, "A", a, n, n);
    if (n == 0) return;
    const bool use_stack = (n <= kSmallSolve);
    double stack_l[kSmallMatCap];
    ScratchMark mark(use_stack ? nullptr : ctx_scratch(ctx));
    double* l_ptr =
        use_stack ? stack_l : mark.alloc<double>(static_cast<size_t>(n * n));
    copy_lower_tri(l_ptr, a, n);
    int info = dense_blas::potrf_lower_or_portable(n, l_ptr, n);
    if (info == 0 && !diag_pos_finite(l_ptr, n, n)) {
      // Accelerate's dpotrf_ can leave +inf on the diagonal where LLT produces
      // NaN (e.g. inf - (1e200)^2), while Stan Math accepts genuine +inf
      // diagonals (diag > 0). Re-factor with portable::potrf_lower to match.
      copy_lower_tri(l_ptr, a, n);
      info = dense_blas::portable::potrf_lower(n, l_ptr, n);
    }
    if (info != 0 || !diag_pos(l_ptr, n, n)) {
      throw_not_pos_definite("mdivide_left_spd", "A");
    }
    if (k == 0) return;
    copy_mat(ctx.out.data, b, br * bc);
    solve_spd_in_place(n, k, Left, l_ptr, ctx.out.data);
    return;
  }

  // Kind == SolveKind::Plain
  constexpr const char* fn = Left ? "mdivide_left" : "mdivide_right";
  check_square(fn, "A", n, n);
  if constexpr (Left)
    check_multiplicable(fn, "A", n, "b", br);
  else
    check_multiplicable(fn, "b", bc, "A", n);
  if (n == 0 || k == 0) return;
  if constexpr (Left) {
    if ((ctx.variant & 1u) && !values_only(ctx)) {
      if (small_solve(n, k))
        qr_solve_fwd(ctx, n, k, a, b);
      else
        lu_or_qr_solve_fwd(ctx, n, k, a, b);
      return;
    }
  }
  lu_solve_plain_fwd(ctx, Left, n, k, a, b);
}

// ---- Backward (adjoint) kernels --------------------------------------------

inline void plain_left_bwd(KernelCtx& ctx, int64_t n, int64_t k,
                           bool divisor_var, bool dividend_var) {
  const double* a = ctx.in[0].data;
  const double* b = ctx.in[1].data;
  const double* x = ctx.out.data;
  const double* g = ctx.out_adj_vec.data;
  double* adj_a = ctx.in_adj[0].data;
  double* adj_b = ctx.in_adj[1].data;
  const bool is_vec = (ctx.variant & 2u) != 0u;
  const double* scratch = (ctx.variant & 1u) && n > 0 ? ctx.scratch : nullptr;

  const bool use_stack = small_solve(n, k);
  double stack_buf[kSmallMatCap];
  double stack_y[kSmallMatCap];
  double stack_tau[kSmallSolve];
  int64_t stack_piv[kSmallSolve];
  ScratchMark mark(use_stack ? nullptr : ctx_scratch(ctx));

  double* y =
      use_stack ? stack_y : mark.alloc<double>(static_cast<size_t>(n * k));
  const auto finish = [&]() {
    if (dividend_var) add_inplace(adj_b, y, n * k);
    if (divisor_var) {
      eigen_dgemm_into(adj_a, n, n, k, y, n, false, x, n, true, -1.0, 1.0);
    }
  };

  bool use_qr_scratch = (scratch != nullptr);
  if (scratch != nullptr && is_left_solve_lu_scratch(scratch, n)) {
    use_qr_scratch = false;
    if (all_finite(g, n * k)) {
      int64_t* piv =
          use_stack ? stack_piv : mark.alloc<int64_t>(static_cast<size_t>(n));
      std::memcpy(piv, scratch + n * n,
                  static_cast<size_t>(n) * sizeof(int64_t));
      copy_mat(y, g, n * k);
      solve_lu_rhs(true, n, k, scratch, piv, y);
      if (all_finite(y, n * k)) {
        finish();
        return;
      }
    }
  } else if (scratch == nullptr && !use_stack) {
    const bool inputs_ok =
        all_finite(a, n * n) && all_finite(g, n * k) &&
        (b != nullptr ? all_finite(b, n * k)
                      : (!divisor_var || all_finite(x, n * k)));
    if (inputs_ok) {
      double* lu = mark.alloc<double>(static_cast<size_t>(n * n));
      int64_t* piv = mark.alloc<int64_t>(static_cast<size_t>(n));
      copy_mat(lu, a, n * n);
      const int info = dense_blas::getrf_or_portable(n, n, lu, n, piv);
      if (info == 0 && lu_factor_ok(lu, n)) {
        bool rhs_ok = true;
        if (b != nullptr) {
          double* tmp = mark.alloc<double>(static_cast<size_t>(n * k));
          copy_mat(tmp, b, n * k);
          dense_blas::getrs_or_portable(false, n, k, lu, n, piv, tmp, n);
          rhs_ok = all_finite(tmp, n * k);
        }
        if (rhs_ok) {
          copy_mat(y, g, n * k);
          solve_lu_rhs(true, n, k, lu, piv, y);
          if (all_finite(y, n * k)) {
            finish();
            return;
          }
        }
      }
    }
  }

  const double* qr = nullptr;
  const double* tau = nullptr;
  if (use_qr_scratch) {
    qr = scratch;
    tau = scratch + n * n;
  } else {
    double* qr_w =
        use_stack ? stack_buf : mark.alloc<double>(static_cast<size_t>(n * n));
    double* tau_w =
        use_stack ? stack_tau : mark.alloc<double>(static_cast<size_t>(n));
    copy_mat(qr_w, a, n * n);
    dense_blas::geqrf_or_portable(n, n, qr_w, n, tau_w);
    qr = qr_w;
    tau = tau_w;
  }

  copy_mat(y, g, n * k);
  if (is_vec && k == 1) {
    trsv_upper_trans_skip_zero(n, qr, n, y);
  } else {
    dense_blas::trsm_or_portable(true, false, true, false, n, k, 1.0, qr, n, y,
                                 n);
  }
  dense_blas::ormqr_or_portable(true, false, n, k, n, qr, n, tau, y, n);
  finish();
}

inline void plain_right_bwd(KernelCtx& ctx, int64_t n, int64_t k,
                            bool divisor_var, bool dividend_var) {
  const double* a = ctx.in[1].data;
  const double* x = ctx.out.data;
  const double* g = ctx.out_adj_vec.data;
  double* adj_a = ctx.in_adj[1].data;
  double* adj_b = ctx.in_adj[0].data;

  const bool use_stack = small_solve(n, k);
  double stack_buf[kSmallMatCap];
  double stack_tau[kSmallSolve];
  double stack_y[kSmallMatCap];
  ScratchMark mark(use_stack ? nullptr : ctx_scratch(ctx));

  double* buf =
      use_stack ? stack_buf : mark.alloc<double>(static_cast<size_t>(n * n));
  double* y =
      use_stack ? stack_y : mark.alloc<double>(static_cast<size_t>(n * k));

  const auto finish = [&]() {
    if (dividend_var) add_transpose_inplace(adj_b, y, n, k);
    if (divisor_var) {
      // dA = -X^T * G * A^{-T} = -X^T * Y^T.
      eigen_dgemm_into(adj_a, n, n, k, x, k, true, y, n, true, -1.0, 1.0);
    }
  };

  if (!use_stack && all_finite(a, n * n) && all_finite(g, n * k)) {
    int64_t* piv = mark.alloc<int64_t>(static_cast<size_t>(n));
    copy_mat(buf, a, n * n);
    const int info = dense_blas::getrf_or_portable(n, n, buf, n, piv);
    if (info == 0 && lu_factor_ok(buf, n)) {
      copy_transpose(y, g, k, n);
      solve_lu_rhs(false, n, k, buf, piv, y);
      if (all_finite(y, n * k)) {
        finish();
        return;
      }
    }
  }

  double* tau =
      use_stack ? stack_tau : mark.alloc<double>(static_cast<size_t>(n));
  copy_transpose(buf, a, n, n);
  dense_blas::geqrf_or_portable(n, n, buf, n, tau);
  copy_transpose(y, g, k, n);
  dense_blas::trsm_or_portable(true, false, true, false, n, k, 1.0, buf, n, y,
                               n);
  dense_blas::ormqr_or_portable(true, false, n, k, n, buf, n, tau, y, n);
  finish();
}

template <bool Left, SolveKind Kind>
void solve_bwd_spd_or_tri(KernelCtx& ctx, int64_t n, int64_t k,
                          bool divisor_var, bool dividend_var) {
  if (n == 0 || k == 0) return;
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  const double* a_in = ctx.in[ai].data;
  const double* x_in = ctx.out.data;
  const double* g_in = ctx.out_adj_vec.data;
  double* adj_a = ctx.in_adj[ai].data;
  double* adj_b = ctx.in_adj[bi].data;

  const bool use_stack = small_solve(n, k);
  double stack_y[kSmallMatCap];
  double stack_buf1[kSmallMatCap];
  double stack_buf2[kSmallMatCap];
  ScratchMark mark(use_stack ? nullptr : ctx_scratch(ctx));

  double* y =
      use_stack ? stack_y : mark.alloc<double>(static_cast<size_t>(n * k));
  if constexpr (Left)
    copy_mat(y, g_in, n * k);
  else
    copy_transpose(y, g_in, k, n);

  if constexpr (Kind == SolveKind::Spd) {
    double* l_ptr =
        use_stack ? stack_buf1 : mark.alloc<double>(static_cast<size_t>(n * n));
    copy_lower_tri(l_ptr, a_in, n);
    dense_blas::potrf_lower_or_portable(n, l_ptr, n);

    if (dividend_var) {
      solve_spd_in_place(n, k, true, l_ptr, y);
      if constexpr (Left)
        add_inplace(adj_b, y, n * k);
      else
        add_transpose_inplace(adj_b, y, n, k);
      if (divisor_var) {
        if constexpr (Left) {
          dense_blas::gemm_or_portable(false, true, n, n, k, -1.0, y, n, x_in,
                                       n, 1.0, adj_a, n);
        } else {
          dense_blas::gemm_or_portable(false, false, n, n, k, -1.0, y, n, x_in,
                                       k, 1.0, adj_a, n);
        }
      }
    } else if (divisor_var) {
      double* rhs = use_stack ? stack_buf2
                              : mark.alloc<double>(static_cast<size_t>(n * n));
      if constexpr (Left) {
        dense_blas::gemm_or_portable(false, true, n, n, k, 1.0, y, n, x_in, n,
                                     0.0, rhs, n);
      } else {
        dense_blas::gemm_or_portable(false, false, n, n, k, 1.0, y, n, x_in, k,
                                     0.0, rhs, n);
      }
      solve_spd_in_place(n, n, true, l_ptr, rhs);
      sub_inplace(adj_a, rhs, n * n);
    }
    return;
  } else {
    // Kind == SolveKind::TriLow
    if (dividend_var) {
      dense_blas::trsm_or_portable(true, true, Left, false, n, k, 1.0, a_in, n,
                                   y, n);
      if constexpr (Left)
        add_inplace(adj_b, y, n * k);
      else
        add_transpose_inplace(adj_b, y, n, k);
      if (divisor_var) {
        double* tmp = use_stack
                          ? stack_buf1
                          : mark.alloc<double>(static_cast<size_t>(n * n));
        if constexpr (Left) {
          dense_blas::gemm_or_portable(false, true, n, n, k, 1.0, y, n, x_in, n,
                                       0.0, tmp, n);
        } else {
          dense_blas::gemm_or_portable(true, true, n, n, k, 1.0, x_in, k, y, n,
                                       0.0, tmp, n);
        }
        sub_lower_tri_inplace(adj_a, tmp, n);
      }
    } else if (divisor_var) {
      double* rhs = use_stack ? stack_buf1
                              : mark.alloc<double>(static_cast<size_t>(n * n));
      if constexpr (Left) {
        dense_blas::gemm_or_portable(false, true, n, n, k, 1.0, y, n, x_in, n,
                                     0.0, rhs, n);
      } else {
        dense_blas::gemm_or_portable(false, false, n, n, k, 1.0, y, n, x_in, k,
                                     0.0, rhs, n);
      }
      dense_blas::trsm_or_portable(true, true, Left, false, n, n, 1.0, a_in, n,
                                   rhs, n);
      sub_lower_tri_inplace(adj_a, rhs, n, /*transpose_src=*/!Left);
    }
  }
}

template <bool Left, SolveKind Kind = SolveKind::Plain>
void solve_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0], k = ctx.idata[1];
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  bool divisor_var = true, dividend_var = true;
  switch ((ctx.variant >> 2u) & 3u) {
    case 1u:
      dividend_var = false;
      break;
    case 2u:
      divisor_var = false;
      break;
    default:
      break;
  }
  divisor_var = divisor_var && ctx.in_adj[ai].data != nullptr;
  dividend_var = dividend_var && ctx.in_adj[bi].data != nullptr;
  if (!divisor_var && !dividend_var) return;

#if defined(STANLI_HAS_JIT_SMALL_LINALG)
  if (n >= 1 && n <= jit_small_linalg::kMaxDim && k >= 1) {
    if constexpr (Kind == SolveKind::Spd) {
      const int64_t ld_b = Left ? n : k;
      const int rc =
          Left ? jit_small_linalg::spd_solve_left_bwd(
                     n, k, ctx.in[ai].data, n, ctx.out.data, ld_b,
                     ctx.out_adj_vec.data, ld_b, divisor_var, dividend_var,
                     ctx.in_adj[ai].data, n, ctx.in_adj[bi].data, ld_b)
               : jit_small_linalg::spd_solve_right_bwd(
                     n, k, ctx.in[ai].data, n, ctx.out.data, ld_b,
                     ctx.out_adj_vec.data, ld_b, divisor_var, dividend_var,
                     ctx.in_adj[ai].data, n, ctx.in_adj[bi].data, ld_b);
      if (rc == 0) return;
    } else if constexpr (Left && Kind == SolveKind::Plain) {
      if (!((ctx.variant & 1u) && is_left_solve_lu_scratch(ctx.scratch, n))) {
        const double* qr_in = (ctx.variant & 1u) ? ctx.scratch : nullptr;
        const double* tau_in = qr_in ? qr_in + n * n : nullptr;
        if (jit_small_linalg::qr_solve_bwd(
                n, k, ctx.in[ai].data, n, ctx.out.data, n, ctx.out_adj_vec.data,
                n, qr_in, tau_in, divisor_var, dividend_var,
                ctx.in_adj[ai].data, n, ctx.in_adj[bi].data, n) == 0) {
          return;
        }
      }
    }
  }
#endif

  if (n == 0 || k == 0) return;
  if constexpr (Kind == SolveKind::Spd || Kind == SolveKind::TriLow) {
    solve_bwd_spd_or_tri<Left, Kind>(ctx, n, k, divisor_var, dividend_var);
  } else if constexpr (Left) {
    plain_left_bwd(ctx, n, k, divisor_var, dividend_var);
  } else {
    plain_right_bwd(ctx, n, k, divisor_var, dividend_var);
  }
}

template <bool Left>
BackwardPrimalReads solve_primal_reads(uint8_t variant, uint8_t in_active,
                                       int n_in) {
  (void)variant;
  if (n_in != 2) return BackwardPrimalReads{};
  if (in_active == 0) return BackwardPrimalReads{0, 0};
  constexpr uint8_t kABit = Left ? 1u : 2u;
  return BackwardPrimalReads{
      kABit, static_cast<uint8_t>((in_active & kABit) ? 1u : 0u)};
}

inline BackwardPrimalReads left_solve_primal_reads(uint8_t variant,
                                                   uint8_t in_active,
                                                   int n_in) {
  (void)variant;
  if (n_in != 2) return BackwardPrimalReads{};
  if (in_active == 0) return BackwardPrimalReads{0, 0};
  // Scratchless recomputation checks B when divisor_var is false so its LU/QR
  // choice matches forward on non-finite or overflowing right-hand sides.
  return BackwardPrimalReads{3u,
                             static_cast<uint8_t>((in_active & 1u) ? 1u : 0u)};
}

}  // namespace
}  // namespace stanli

#endif  // STANLI_KERNELS_MATRIX_SOLVE_IMPL_HPP
