// Shared by the matrix solve kernel pieces: matrix_solve.cpp (A \ B forward,
// and the registration of all six solves), matrix_solve_left_bwd.cpp (A \ B
// backward), matrix_solve_right.cpp (B / A) and matrix_solve_spd_tri.cpp (the
// SPD and lower-triangular solves). The plain left solve alone needs about
// 3.4 GB to compile under GCC -g -O2 (the CRAN flags), so its forward and
// backward are in different files. Everything here has internal linkage
// except the entry points declared below.
#ifndef STANLI_KERNELS_MATRIX_SOLVE_IMPL_HPP
#define STANLI_KERNELS_MATRIX_SOLVE_IMPL_HPP

#include <stanli/dense_blas.hpp>
#include <stanli/jit_small_linalg.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/optable.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/mdivide_left.hpp>
#include <stan/math/prim/fun/mdivide_left_spd.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>
#include <stan/math/prim/fun/mdivide_left_tri_low.hpp>
#include <stan/math/prim/fun/mdivide_right.hpp>
#include <stan/math/prim/fun/mdivide_right_spd.hpp>
#include <stan/math/prim/fun/mdivide_right_tri_low.hpp>
#include <stan/math/prim/err/check_multiplicable.hpp>
#include <stan/math/prim/err/check_not_nan.hpp>
#include <stan/math/prim/err/check_pos_definite.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace stanli {
void mdivide_left_bwd(KernelCtx& ctx);
void register_matrix_solve_right_kernels();
void register_matrix_solve_spd_tri_kernels();

namespace {
using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using MapM = Eigen::Map<MatD>;
using CMapM = Eigen::Map<const MatD>;
using CMapV = Eigen::Map<const VecD>;
constexpr int kDyn = Eigen::Dynamic;
// A solve whose divisor order n and dividend extent k are both at most
// kSmallSolve runs on matrices of bounded storage (FMat<..., kSmallSolve>).
// Eigen keeps such a matrix, and every temporary of its factorisations and
// products, on the stack, where the dynamic types allocate on the heap; the
// algorithms are the same. The hot small solves (state-space models, 2 x 2
// covariances) take no heap allocation.
constexpr int kSmallSolve = 8;
template <int R, int C>
constexpr int fmat_options =
    (R == 1 && C != 1) ? Eigen::RowMajor : Eigen::ColMajor;
// FMat<R, C, B>: a dynamic extent gets the compile-time bound B (none for
// B == kDyn).
template <int R, int C, int B = kDyn>
using FMat = Eigen::Matrix<double, R, C, fmat_options<R, C>, R == kDyn ? B : R,
                           C == kDyn ? B : C>;
template <int R, int C, int B = kDyn>
using FMap = Eigen::Map<FMat<R, C, B>>;
template <int R, int C, int B = kDyn>
using FCMap = Eigen::Map<const FMat<R, C, B>>;

// ---- matrix solves: `A \ B` and `B / A` -----------------------------------
// Argument order is the operator's, so in = {A, B} for the left solve and
// {B, A} for the right one; idata = {n, k} with n the divisor's order and k
// the dividend's other extent. Output has the dividend's shape.
//
// Variant bit 0 says the result is active, bit 1 that the dividend is a
// vector (a column under `\`, a row under `/`), and bits 2 and 3 which of
// the divisor and dividend are data, so that the backward skips their
// adjoints.
//
// The Stan language names three factorisations: the plain solve factors a
// general matrix, `_spd` takes an LLT of a symmetric positive definite one,
// and `_tri_low` reads only the lower triangle and never looks at the rest.
// Each gets its own opcode; `Kind` selects the call.
enum class SolveKind { Plain, Spd, TriLow };

template <bool Left, SolveKind Kind, typename A, typename B>
auto solve_at(const A& a, const B& b) {
  if constexpr (Kind == SolveKind::Spd) {
    if constexpr (Left) {
      return stan::math::mdivide_left_spd(a, b);
    } else {
      return stan::math::mdivide_right_spd(b, a);
    }
  } else if constexpr (Kind == SolveKind::TriLow) {
    if constexpr (Left) {
      return stan::math::mdivide_left_tri_low(a, b);
    } else {
      return stan::math::mdivide_right_tri_low(b, a);
    }
  } else {
    if constexpr (Left) {
      return stan::math::mdivide_left(a, b);
    } else {
      return stan::math::mdivide_right(b, a);
    }
  }
}

// Plain left solve scratch layout when (variant & 1u) && n > 0:
//   [0, n*n):        factorization matrix (m_lu for LU, matrixQR for QR)
//   [n*n, n*n + n):  permutation indices (LU) or hCoeffs/tau (QR)
//   [n*n + n]:       tag double (0.0 = QR, 1.0 = LU)
// 0.0 denotes QR so zero-initialized buffers match legacy QR scratch.
constexpr double kLeftSolveScratchQR = 0.0;
constexpr double kLeftSolveScratchLU = 1.0;
// Relative pivot tolerance for PartialPivLU: well-conditioned and moderately
// ill-conditioned solves fall well above this bound; singular, near-singular,
// or non-finite factorizations fall back to HouseholderQR to match Stan Math's
// active overload behavior.
constexpr double kLuPivotRelTol = 1e-9;

inline void write_left_solve_tag(double* scratch, int64_t n, double tag) {
  if (scratch != nullptr) scratch[n * (n + 1)] = tag;
}

inline bool is_left_solve_lu_scratch(const double* scratch, int64_t n) {
  return scratch != nullptr && scratch[n * (n + 1)] == kLeftSolveScratchLU;
}

inline bool lu_factor_ok(const MatD& lu_mat) {
  const Eigen::Index n = lu_mat.rows();
  if (n <= 0) return false;
  double max_diag = 0.0;
  double min_diag = std::numeric_limits<double>::infinity();
  for (Eigen::Index i = 0; i < n; ++i) {
    const double d = std::abs(lu_mat(i, i));
    if (!std::isfinite(d)) return false;
    if (d > max_diag) max_diag = d;
    if (d < min_diag) min_diag = d;
  }
  return max_diag > 0.0 && min_diag > kLuPivotRelTol * max_diag;
}

inline void write_lu_scratch(
    double* scratch, int64_t n, const MatD& lu_mat,
    const Eigen::PartialPivLU<MatD>::PermutationType::StorageIndex*
        perm_indices) {
  using PermIdx = Eigen::PartialPivLU<MatD>::PermutationType::StorageIndex;
  static_assert(sizeof(PermIdx) <= sizeof(double));
  if (scratch == nullptr) return;
  MapM(scratch, n, n) = lu_mat;
  std::memcpy(scratch + n * n, perm_indices,
              static_cast<size_t>(n) * sizeof(PermIdx));
  write_left_solve_tag(scratch, n, kLeftSolveScratchLU);
}

template <typename Rhs>
auto lu_solve_transpose_from_scratch(const double* scratch, int64_t n,
                                     const Rhs& g) {
  using PermIdx = Eigen::PartialPivLU<MatD>::PermutationType::StorageIndex;
  const CMapM lu_mat(scratch, n, n);
  constexpr int64_t kStackPerm = 64;
  PermIdx stack_perm[kStackPerm];
  std::vector<PermIdx> heap_perm;
  PermIdx* perm_data = stack_perm;
  if (n > kStackPerm) {
    heap_perm.resize(static_cast<size_t>(n));
    perm_data = heap_perm.data();
  }
  std::memcpy(perm_data, scratch + n * n,
              static_cast<size_t>(n) * sizeof(PermIdx));
  const Eigen::Map<const Eigen::Matrix<PermIdx, Eigen::Dynamic, 1>> perm_idx(
      perm_data, n);
  const Eigen::PermutationWrapper<
      const Eigen::Map<const Eigen::Matrix<PermIdx, Eigen::Dynamic, 1>>>
      perm(perm_idx);
  // PA = LU => A^T = U^T L^T P => y = P^T (L^T \ (U^T \ g)).
  auto y = lu_mat.triangularView<Eigen::Upper>().transpose().solve(g).eval();
  lu_mat.triangularView<Eigen::UnitLower>().transpose().solveInPlace(y);
  y = (perm.transpose() * y).eval();
  return y;
}

template <SolveKind Kind, Eigen::UpLoType Tri = Eigen::Lower, int N = kDyn,
          int K = kDyn, int B = kDyn, bool AllowLU = false>
void left_adjoint(const FMat<N, N, B>& a, const FMat<N, K, B>& x,
                  const FMat<N, K, B>& g, bool divisor_var, bool dividend_var,
                  FMat<N, N, B>* adj_a, FMat<N, K, B>* adj_b,
                  const double* qr_scratch = nullptr,
                  const FMat<N, K, B>* b_for_lu_check = nullptr) {
  using Sq = FMat<N, N, B>;
  using Rect = FMat<N, K, B>;
  if constexpr (Kind == SolveKind::Spd) {
    if constexpr (B == kDyn) {
      const int64_t n = a.rows();
      if (dense_blas::use_solve(n)) {
        MatD L = MatD::Zero(n, n);
        L.triangularView<Eigen::Lower>() =
            a.template triangularView<Eigen::Lower>();
        if (dense_blas::potrf_lower(n, L.data(), n) == 0) {
          if (dividend_var) {
            Rect y = g;
            dense_blas::trsm_lower(true, false, n, y.cols(), 1.0, L.data(), n,
                                   y.data(), n);
            dense_blas::trsm_lower(true, true, n, y.cols(), 1.0, L.data(), n,
                                   y.data(), n);
            if (adj_b) *adj_b += y;
            if (divisor_var) adj_a->noalias() -= y * x.transpose();
          } else if (divisor_var) {
            Sq rhs = g * x.transpose();
            dense_blas::trsm_lower(true, false, n, n, 1.0, L.data(), n,
                                   rhs.data(), n);
            dense_blas::trsm_lower(true, true, n, n, 1.0, L.data(), n,
                                   rhs.data(), n);
            *adj_a -= rhs;
          }
          return;
        }
      }
    }
    const Eigen::LLT<Sq> fac(a);
    if (dividend_var) {
      const Rect y = fac.solve(g);
      if (adj_b) *adj_b += y;
      if (divisor_var) adj_a->noalias() -= y * x.transpose();
    } else if (divisor_var) {
      *adj_a -= fac.solve(Sq(g * x.transpose()));
    }
  } else if constexpr (Kind == SolveKind::TriLow) {
    if constexpr (B == kDyn) {
      const int64_t n = a.rows();
      const int64_t cols = dividend_var ? g.cols() : n;
      if (dense_blas::use_tri_solve(n, cols)) {
        constexpr bool kLower = (Tri == Eigen::Lower);
        if (dividend_var) {
          Rect y = g;
          dense_blas::trsm(true, kLower, true, false, n, y.cols(), 1.0,
                           a.data(), n, y.data(), n);
          if (adj_b) *adj_b += y;
          if (divisor_var) {
            Sq full = Sq::Zero(n, n);
            full.template triangularView<Tri>() = -(y * x.transpose());
            *adj_a += full;
          }
        } else if (divisor_var) {
          Sq rhs = g * x.transpose();
          dense_blas::trsm(true, kLower, true, false, n, n, 1.0, a.data(), n,
                           rhs.data(), n);
          Sq full = Sq::Zero(n, n);
          full.template triangularView<Tri>() = -rhs;
          *adj_a += full;
        }
        return;
      }
    }
    const auto tri = a.template triangularView<Tri>();
    if (dividend_var) {
      const Rect y = tri.transpose().solve(g);
      if (adj_b) *adj_b += y;
      if (divisor_var) {
        Sq full = Sq::Zero(a.rows(), a.cols());
        full.template triangularView<Tri>() = -(y * x.transpose());
        *adj_a += full;
      }
    } else if (divisor_var) {
      Sq full = Sq::Zero(a.rows(), a.cols());
      full.template triangularView<Tri>() =
          -Sq(tri.transpose().solve(Sq(g * x.transpose())));
      *adj_a += full;
    }
  } else {
    bool use_qr_scratch = qr_scratch != nullptr;
    if constexpr (AllowLU && B == kDyn) {
      if (qr_scratch) {
        if (is_left_solve_lu_scratch(qr_scratch, a.rows())) {
          // Do not reinterpret LU scratch as QR if we fall back below.
          use_qr_scratch = false;
          if (g.allFinite()) {
            const Rect y =
                lu_solve_transpose_from_scratch(qr_scratch, a.rows(), g);
            if (y.allFinite()) {
              if (dividend_var && adj_b) *adj_b += y;
              if (divisor_var) adj_a->noalias() -= y * x.transpose();
              return;
            }
          }
        }
      } else if (a.allFinite() && g.allFinite() &&
                 (b_for_lu_check ? b_for_lu_check->allFinite()
                                 : (!divisor_var || x.allFinite()))) {
        const Eigen::PartialPivLU<Sq> lu(a);
        if (lu_factor_ok(lu.matrixLU())) {
          const bool rhs_ok =
              b_for_lu_check ? lu.solve(*b_for_lu_check).allFinite() : true;
          if (rhs_ok) {
            const Rect y = lu.transpose().solve(g);
            if (y.allFinite()) {
              if (dividend_var && adj_b) *adj_b += y;
              if (divisor_var) adj_a->noalias() -= y * x.transpose();
              return;
            }
          }
        }
      }
    }
    const auto solve_transpose = [&](const auto& q, const auto& qr) -> Rect {
      if constexpr (B == kDyn && K != 1) {
        const int64_t n = qr.rows();
        if (dense_blas::use_qr(n, n)) {
          Rect rhs = g;
          dense_blas::trsm(true, false, true, false, n, rhs.cols(), 1.0,
                           qr.data(), n, rhs.data(), n);
          return q * rhs;
        }
      }
      return q *
             Rect(qr.template triangularView<Eigen::Upper>().transpose().solve(
                 g));
    };
    Rect y;
    if (use_qr_scratch) {
      const Sq qr = FCMap<N, N, B>(qr_scratch, a.rows(), a.cols());
      const FMat<N, 1, B> coefficients =
          FCMap<N, 1, B>(qr_scratch + a.size(), a.rows());
      y = solve_transpose(Eigen::householderSequence(qr, coefficients), qr);
    } else {
      if constexpr (B == kDyn) {
        const int64_t n = a.rows();
        if (dense_blas::use_qr(n, n)) {
          MatD qr = a;
          VecD tau(n);
          if (dense_blas::geqrf(n, n, qr.data(), n, tau.data()) == 0) {
            y = solve_transpose(Eigen::householderSequence(qr, tau), qr);
            if (dividend_var && adj_b) *adj_b += y;
            if (divisor_var) adj_a->noalias() -= y * x.transpose();
            return;
          }
        }
      }
      // Right plain solves and direct kernel callers without scratch keep
      // the established recomputation path.
      const Eigen::HouseholderQR<Sq> qr(a);
      y = solve_transpose(qr.householderQ(), qr.matrixQR());
    }
    if (dividend_var && adj_b) *adj_b += y;
    if (divisor_var) adj_a->noalias() -= y * x.transpose();
  }
}

template <SolveKind Kind, int B>
void right_adjoint(const FMat<kDyn, kDyn, B>& a, const FMat<kDyn, kDyn, B>& x,
                   const FMat<kDyn, kDyn, B>& g, bool divisor_var,
                   bool dividend_var, FMat<kDyn, kDyn, B>* adj_a,
                   FMat<kDyn, kDyn, B>* adj_b) {
  using Mat = FMat<kDyn, kDyn, B>;
  constexpr Eigen::UpLoType kFlipped =
      Kind == SolveKind::TriLow ? Eigen::Upper : Eigen::Lower;
  Mat adj_a_t = Mat::Zero(a.cols(), a.rows());
  Mat adj_b_t = Mat::Zero(x.cols(), x.rows());
  left_adjoint<Kind, kFlipped, kDyn, kDyn, B>(
      a.transpose(), x.transpose(), g.transpose(), divisor_var, dividend_var,
      divisor_var ? &adj_a_t : nullptr, dividend_var ? &adj_b_t : nullptr);
  if (divisor_var) {
    if constexpr (Kind == SolveKind::Spd) {
      *adj_a += adj_a_t;
    } else {
      *adj_a += adj_a_t.transpose();
    }
  }
  if (dividend_var) *adj_b += adj_b_t.transpose();
}

// Whether a solve of divisor order n and dividend extent k takes the bounded
// storage of kSmallSolve.
inline bool small_solve(int64_t n, int64_t k) {
  return n > 0 && k > 0 && n <= kSmallSolve && k <= kSmallSolve;
}

// The active plain left solve's forward: HouseholderQR of A, as its backward
// does, with the factors kept in scratch for the backward
// (left_solve_scratch). Sq and Vec are the matrix and vector types that it
// works in.
template <typename Sq, typename Vec>
void qr_solve_fwd(KernelCtx& ctx, const CMapM& a, const CMapM& b) {
  const int64_t n = a.rows();
  if constexpr (Sq::MaxRowsAtCompileTime == kDyn) {
    if (dense_blas::use_qr(n, n)) {
      MatD qr_local;
      VecD tau_local;
      double* qr_ptr = nullptr;
      double* tau_ptr = nullptr;
      if (ctx.scratch != nullptr) {
        qr_ptr = ctx.scratch;
        tau_ptr = ctx.scratch + n * n;
      } else {
        qr_local.resize(n, n);
        tau_local.resize(n);
        qr_ptr = qr_local.data();
        tau_ptr = tau_local.data();
      }
      MapM qr_map(qr_ptr, n, n);
      Eigen::Map<VecD> tau_map(tau_ptr, n);
      qr_map = a;
      if (dense_blas::geqrf(n, n, qr_ptr, n, tau_ptr) == 0) {
        write_left_solve_tag(ctx.scratch, n, kLeftSolveScratchQR);
        const auto q = Eigen::householderSequence(qr_map, tau_map);
        if (ctx.variant & 2u) {
          VecD rhs = q.transpose() * Vec(b);
          Eigen::Map<VecD>(ctx.out.data, n) =
              qr_map.triangularView<Eigen::Upper>().solve(rhs);
        } else {
          const int64_t k = b.cols();
          MapM out_map(ctx.out.data, n, k);
          out_map = q.transpose() * MatD(b);
          dense_blas::trsm(/*left=*/true, /*lower=*/false, /*trans=*/false,
                           /*unit=*/false, n, k, 1.0, qr_ptr, n, out_map.data(),
                           n);
        }
        return;
      }
    }
  }
  const Eigen::HouseholderQR<Sq> factor(a);
  if (ctx.scratch != nullptr) {
    MapM(ctx.scratch, n, n) = factor.matrixQR();
    Eigen::Map<VecD>(ctx.scratch + n * n, n) = factor.hCoeffs();
    write_left_solve_tag(ctx.scratch, n, kLeftSolveScratchQR);
  }
  // A vector dividend solves as a vector, as in Stan Math's var overload:
  // Eigen's triangular solve of a vector skips a zero entry, so A = [0],
  // b = [0] gives 0, where a one-column matrix gives NaN.
  // On bounded storage the dividend is copied to Sq first. Eigen's solve
  // copies its right-hand side to the side's plain type and sizes the
  // Householder workspace from it, and the plain type of a map is dynamic.
  if (ctx.variant & 2u)
    Eigen::Map<VecD>(ctx.out.data, n) = factor.solve(Vec(b));
  else if constexpr (Sq::MaxRowsAtCompileTime != kDyn)
    MapM(ctx.out.data, n, b.cols()) = factor.solve(Sq(b));
  else
    MapM(ctx.out.data, n, b.cols()) = factor.solve(b);
}

// Active plain left solve for matrices above kSmallSolve: PartialPivLU with
// transparent fallback to HouseholderQR for non-finite inputs, singular or
// near-singular pivots, or non-finite results.
inline void lu_or_qr_solve_fwd(KernelCtx& ctx, const CMapM& a, const CMapM& b) {
  const int64_t n = a.rows();
  if (a.allFinite() && b.allFinite()) {
    const Eigen::PartialPivLU<MatD> factor(a);
    if (lu_factor_ok(factor.matrixLU())) {
      if (ctx.variant & 2u) {
        const VecD x = factor.solve(VecD(b));
        if (x.allFinite()) {
          write_lu_scratch(ctx.scratch, n, factor.matrixLU(),
                           factor.permutationP().indices().data());
          Eigen::Map<VecD>(ctx.out.data, n) = x;
          return;
        }
      } else {
        const MatD x = factor.solve(b);
        if (x.allFinite()) {
          write_lu_scratch(ctx.scratch, n, factor.matrixLU(),
                           factor.permutationP().indices().data());
          MapM(ctx.out.data, n, b.cols()) = x;
          return;
        }
      }
    }
  }
  qr_solve_fwd<MatD, VecD>(ctx, a, b);
}

// The right-hand side of the factor's solve, as the type Plain: B for A \ B,
// B' for B / A.
template <bool Left, typename Plain>
Plain solve_rhs(const CMapM& b) {
  if constexpr (Left) {
    return Plain(b);
  } else {
    return Plain(b.transpose());
  }
}

// The double overload of Stan Math that solve_at calls, for a small solve:
// its checks, in its order and with its messages, then its factorisation
// and solve, on bounded storage. The dividend takes the type that the
// overload gives it: a vector stays a vector in the SPD solves and the plain
// left solve, and is a one-column matrix in the others (Eigen's triangular
// solve of a vector skips a zero entry, where a matrix's divides it).
template <bool Left, SolveKind Kind>
void small_solve_fwd(KernelCtx& ctx, const CMapM& a, const CMapM& b) {
  using Sq = FMat<kDyn, kDyn, kSmallSolve>;
  using Vec = FMat<kDyn, 1, kSmallSolve>;
  const int64_t n = a.rows();
  const bool vector = ctx.variant & 2u;
  // y solves the factor for solve_rhs: the output for A \ B, its transpose
  // for B / A.
  const auto store = [&](const auto& y) {
    if constexpr (Left) {
      MapM(ctx.out.data, n, y.cols()) = y;
    } else {
      MapM(ctx.out.data, y.cols(), n) = y.transpose();
    }
  };
  if constexpr (Kind == SolveKind::Spd) {
    constexpr const char* fn = Left ? "mdivide_left_spd" : "mdivide_right_spd";
    if constexpr (Left) {
      stan::math::check_multiplicable(fn, "A", a, "b", b);
    } else {
      stan::math::check_multiplicable(fn, "b", b, "A", a);
    }
    stan::math::check_symmetric(fn, "A", a);
    stan::math::check_not_nan(fn, "A", a);
    const Eigen::LLT<Sq> llt(a);
    // mdivide_right_spd factors in mdivide_left_spd, whose name the message
    // carries.
    stan::math::check_pos_definite("mdivide_left_spd", "A", llt);
    if (vector)
      store(Vec(llt.solve(solve_rhs<Left, Vec>(b))));
    else
      store(Sq(llt.solve(solve_rhs<Left, Sq>(b))));
  } else if constexpr (Kind == SolveKind::TriLow) {
    constexpr const char* fn =
        Left ? "mdivide_left_tri_low" : "mdivide_right_tri";
    stan::math::check_square(fn, "A", a);
    if constexpr (Left) {
      stan::math::check_multiplicable(fn, "A", a, "b", b);
    } else {
      stan::math::check_multiplicable(fn, "b", b, "A", a);
    }
    const Sq lower(a);
    Sq y = solve_rhs<Left, Sq>(b);
    if constexpr (Left) {
      lower.template triangularView<Eigen::Lower>().solveInPlace(y);
    } else {
      lower.template triangularView<Eigen::Lower>().transpose().solveInPlace(y);
    }
    store(y);
  } else {
    constexpr const char* fn = Left ? "mdivide_left" : "mdivide_right";
    stan::math::check_square(fn, "A", a);
    if constexpr (Left) {
      stan::math::check_multiplicable(fn, "A", a, "b", b);
      const auto lu = Sq(a).lu();
      if (vector)
        store(Vec(lu.solve(Vec(b))));
      else
        store(Sq(lu.solve(Sq(b))));
    } else {
      stan::math::check_multiplicable(fn, "b", b, "A", a);
      store(Sq(Sq(a).transpose().lu().solve(solve_rhs<false, Sq>(b))));
    }
  }
}

// The solve's value. An active plain left solve runs qr_solve_fwd; every
// other solve runs Stan Math's double overload, or small_solve_fwd, its
// arithmetic on bounded storage.
template <bool Left, SolveKind Kind = SolveKind::Plain>
void solve_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0], k = ctx.idata[1];
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  const int64_t br = Left ? n : k, bc = Left ? k : n;
  const CMapM a(ctx.in[ai].data, n, n);
  const CMapM b(ctx.in[bi].data, br, bc);
#if defined(STANLI_HAS_JIT_SMALL_LINALG)
  if (n >= 1 && n <= jit_small_linalg::kMaxDim && k >= 1) {
    if constexpr (Left && Kind == SolveKind::Plain) {
      if ((ctx.variant & 1u) && !values_only(ctx)) {
        stan::math::check_square("mdivide_left", "A", a);
        stan::math::check_multiplicable("mdivide_left", "A", a, "B", b);
        double* qr_out = ctx.scratch;
        double* tau_out = ctx.scratch ? ctx.scratch + n * n : nullptr;
        if (jit_small_linalg::qr_solve_fwd(n, k, a.data(), n, b.data(), n,
                                           ctx.out.data, n, qr_out,
                                           tau_out) == 0) {
          write_left_solve_tag(ctx.scratch, n, kLeftSolveScratchQR);
          return;
        }
      }
    } else if constexpr (Kind == SolveKind::Spd) {
      constexpr const char* fn =
          Left ? "mdivide_left_spd" : "mdivide_right_spd";
      if constexpr (Left)
        stan::math::check_multiplicable(fn, "A", a, "b", b);
      else
        stan::math::check_multiplicable(fn, "b", b, "A", a);
      const int rc = Left ? jit_small_linalg::spd_solve_left_fwd(
                                n, k, a.data(), n, b.data(), n, ctx.out.data, n,
                                stan::math::CONSTRAINT_TOLERANCE)
                          : jit_small_linalg::spd_solve_right_fwd(
                                n, k, a.data(), n, b.data(), k, ctx.out.data, k,
                                stan::math::CONSTRAINT_TOLERANCE);
      if (rc == 0) return;
    }
  }
#endif
  if constexpr (Kind == SolveKind::TriLow) {
    if (dense_blas::use_tri_solve(n, k)) {
      constexpr const char* fn =
          Left ? "mdivide_left_tri_low" : "mdivide_right_tri";
      stan::math::check_square(fn, "A", a);
      if constexpr (Left)
        stan::math::check_multiplicable(fn, "A", a, "b", b);
      else
        stan::math::check_multiplicable(fn, "b", b, "A", a);
      MapM out(ctx.out.data, br, bc);
      out = b;
      dense_blas::trsm(Left, /*lower=*/true, /*trans=*/false, /*unit=*/false,
                       br, bc, 1.0, a.data(), n, out.data(), br);
      return;
    }
  }
  const bool small = small_solve(n, k);
  if constexpr (Left && Kind == SolveKind::Plain) {
    if ((ctx.variant & 1u) && !values_only(ctx) && n > 0) {
      stan::math::check_square("mdivide_left", "A", a);
      stan::math::check_multiplicable("mdivide_left", "A", a, "B", b);
      if (small)
        qr_solve_fwd<FMat<kDyn, kDyn, kSmallSolve>, FMat<kDyn, 1, kSmallSolve>>(
            ctx, a, b);
      else
        lu_or_qr_solve_fwd(ctx, a, b);
      return;
    }
  }
  if (small) {
    small_solve_fwd<Left, Kind>(ctx, a, b);
    return;
  }
  if constexpr (Kind == SolveKind::TriLow) {
    constexpr const char* fn =
        Left ? "mdivide_left_tri_low" : "mdivide_right_tri";
    stan::math::check_square(fn, "A", a);
    if constexpr (Left) {
      stan::math::check_multiplicable(fn, "A", a, "b", b);
      if (n == 0 || k == 0) return;
      const bool overlap =
          dense_blas::buffers_overlap(ctx.out.data, n * k, a.data(), n * n);
      if (!overlap) {
        // Always use the matrix MapM view rather than VecD: Eigen's vector
        // triangular solver skips 0/0 when b[i] == 0 and a(i,i) == 0, whereas
        // Stan Math's matrix solver produces NaN.
        MapM out(ctx.out.data, n, k);
        if (out.data() != b.data()) out = b;
        a.triangularView<Eigen::Lower>().solveInPlace(out);
        return;
      }
      ScratchMark mark(ctx_scratch(ctx));
      MapM y(
          mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(k)),
          n, k);
      y = b;
      a.triangularView<Eigen::Lower>().solveInPlace(y);
      MapM(ctx.out.data, n, k) = y;
      return;
    } else {
      stan::math::check_multiplicable(fn, "b", b, "A", a);
      if (n == 0 || k == 0) return;
      ScratchMark mark(ctx_scratch(ctx));
      MapM y(
          mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(k)),
          n, k);
      y = b.transpose();
      a.triangularView<Eigen::Lower>().transpose().solveInPlace(y);
      MapM(ctx.out.data, k, n) = y.transpose();
      return;
    }
  }
  if constexpr (Kind == SolveKind::Spd) {
    constexpr const char* fn = Left ? "mdivide_left_spd" : "mdivide_right_spd";
    if constexpr (Left)
      stan::math::check_multiplicable(fn, "A", a, "b", b);
    else
      stan::math::check_multiplicable(fn, "b", b, "A", a);
    stan::math::check_symmetric(fn, "A", a);
    stan::math::check_not_nan(fn, "A", a);
    if (n == 0) return;
    const auto diag_pos_finite = [](const MapM& f) {
      for (Eigen::Index i = 0; i < f.rows(); ++i) {
        const double d = f(i, i);
        if (!std::isfinite(d) || !(d > 0.0)) return false;
      }
      return true;
    };
    ScratchMark mark(ctx_scratch(ctx));
    double* l_ptr =
        mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(n));
    MapM L(l_ptr, n, n);
    if (dense_blas::use_solve(n)) {
      L.setZero();
      L.triangularView<Eigen::Lower>() = a.triangularView<Eigen::Lower>();
      if (dense_blas::potrf_lower(n, l_ptr, n) == 0 && diag_pos_finite(L)) {
        if (k == 0) return;
        MapM y(
            mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(k)),
            n, k);
        if constexpr (Left)
          y = b;
        else
          y = b.transpose();
        dense_blas::trsm_lower(true, false, n, k, 1.0, l_ptr, n, y.data(), n);
        dense_blas::trsm_lower(true, true, n, k, 1.0, l_ptr, n, y.data(), n);
        if constexpr (Left)
          MapM(ctx.out.data, n, k) = y;
        else
          MapM(ctx.out.data, k, n) = y.transpose();
        return;
      }
    }
    L = a;
    const bool ok =
        ((n < 32)
             ? (Eigen::internal::llt_inplace<double, Eigen::Lower>::unblocked(
                    L) == -1)
             : (Eigen::LLT<Eigen::Ref<MatD>>(L).info() == Eigen::Success)) &&
        diag_pos_finite(L);
    if (!ok) {
      // Preserve Stan Math's exact check_pos_definite message on failure.
      const Eigen::LLT<MatD> llt(a);
      stan::math::check_pos_definite("mdivide_left_spd", "A", llt);
    }
    if (k == 0) return;
    MapM y(mark.alloc<double>(static_cast<size_t>(n) * static_cast<size_t>(k)),
           n, k);
    if constexpr (Left)
      y = b;
    else
      y = b.transpose();
    L.triangularView<Eigen::Lower>().solveInPlace(y);
    L.triangularView<Eigen::Lower>().transpose().solveInPlace(y);
    if constexpr (Left)
      MapM(ctx.out.data, n, k) = y;
    else
      MapM(ctx.out.data, k, n) = y.transpose();
    return;
  }
  // A vector dividend (variant bit 1) keeps its Eigen vector type, whose
  // solve rounds differently from a one-column matrix's.
  const auto store = [&](const auto& value) {
    std::copy_n(value.data(), value.size(), ctx.out.data);
  };
  if (!(ctx.variant & 2u))
    store(MatD(solve_at<Left, Kind>(MatD(a), MatD(b))));
  else if constexpr (Left)
    store(VecD(solve_at<Left, Kind>(MatD(a), VecD(b))));
  else
    store(Eigen::RowVectorXd(
        solve_at<Left, Kind>(MatD(a), Eigen::RowVectorXd(b))));
}

// The backward, in matrices of bound B (kDyn for none).
template <bool Left, SolveKind Kind, int B>
void solve_bwd_t(KernelCtx& ctx) {
  using Mat = FMat<kDyn, kDyn, B>;
  const int64_t n = ctx.idata[0], k = ctx.idata[1];
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  const int64_t br = Left ? n : k, bc = Left ? k : n;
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
  const double* qr_scratch =
      (ctx.variant & 1u) && n > 0 ? ctx.scratch : nullptr;
  const Mat a = CMapM(ctx.in[ai].data, n, n);
  if constexpr (Left && Kind == SolveKind::Plain) {
    if (ctx.variant & 2u) {
      // mdivide_left's pullback solves a dynamic vector here. Eigen's
      // dynamic vector triangular solve leaves a zero right-hand side zero,
      // where the matrix and fixed-size solves divide it by a zero pivot.
      using Vec = FMat<kDyn, 1, B>;
      const Vec x = divisor_var ? Vec(CMapV(ctx.out.data, n)) : Vec::Zero(n);
      const Vec g = CMapV(ctx.out_adj_vec.data, n);
      Mat adj_a = Mat::Zero(n, n);
      Vec adj_b = Vec::Zero(n);
      const bool need_b_check =
          B == kDyn && !qr_scratch && ctx.in[bi].data != nullptr;
      const Vec b_check = need_b_check ? Vec(CMapV(ctx.in[bi].data, n)) : Vec();
      left_adjoint<Kind, Eigen::Lower, kDyn, 1, B, Left>(
          a, x, g, divisor_var, dividend_var, divisor_var ? &adj_a : nullptr,
          dividend_var ? &adj_b : nullptr, qr_scratch,
          need_b_check ? &b_check : nullptr);
      if (divisor_var) MapM(ctx.in_adj[ai].data, n, n) += adj_a;
      if (dividend_var) Eigen::Map<VecD>(ctx.in_adj[bi].data, n) += adj_b;
      return;
    }
  }
  const Mat x =
      divisor_var ? Mat(CMapM(ctx.out.data, br, bc)) : Mat(Mat::Zero(br, bc));
  const Mat g = CMapM(ctx.out_adj_vec.data, br, bc);
  Mat adj_a = Mat::Zero(n, n);
  Mat adj_b = Mat::Zero(br, bc);
  if constexpr (Left) {
    const bool need_b_check = Kind == SolveKind::Plain && B == kDyn &&
                              !qr_scratch && ctx.in[bi].data != nullptr;
    const Mat b_check =
        need_b_check ? Mat(CMapM(ctx.in[bi].data, br, bc)) : Mat();
    left_adjoint<Kind, Eigen::Lower, kDyn, kDyn, B, Left>(
        a, x, g, divisor_var, dividend_var, divisor_var ? &adj_a : nullptr,
        dividend_var ? &adj_b : nullptr, qr_scratch,
        need_b_check ? &b_check : nullptr);
  } else {
    right_adjoint<Kind, B>(a, x, g, divisor_var, dividend_var,
                           divisor_var ? &adj_a : nullptr,
                           dividend_var ? &adj_b : nullptr);
  }
  if (divisor_var) MapM(ctx.in_adj[ai].data, n, n) += adj_a;
  if (dividend_var) MapM(ctx.in_adj[bi].data, br, bc) += adj_b;
}

template <bool Left, SolveKind Kind>
void solve_bwd_dyn_scratch(KernelCtx& ctx, int64_t n, int64_t k,
                           bool divisor_var, bool dividend_var) {
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  const int64_t br = Left ? n : k, bc = Left ? k : n;
  if (n == 0 || k == 0) return;
  const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
  const size_t nk = static_cast<size_t>(n) * static_cast<size_t>(k);
  const CMapM a_in(ctx.in[ai].data, n, n);
  const CMapM x_in(ctx.out.data, br, bc);
  const CMapM g_in(ctx.out_adj_vec.data, br, bc);
  ScratchMark mark(ctx_scratch(ctx));
  // Work in the transposed problem for right solves so both sides share one
  // zero-heap implementation.
  MapM y(mark.alloc<double>(nk), n, k);
  if constexpr (Left)
    y = g_in;
  else
    y = g_in.transpose();

  if constexpr (Kind == SolveKind::Spd) {
    MapM L(mark.alloc<double>(nn), n, n);
    bool used_blas = false;
    if (dense_blas::use_solve(n)) {
      L.setZero();
      L.triangularView<Eigen::Lower>() = a_in.triangularView<Eigen::Lower>();
      if (dense_blas::potrf_lower(n, L.data(), n) == 0) used_blas = true;
    }
    if (!used_blas) {
      L = a_in;
      if (n < 32) {
        Eigen::internal::llt_inplace<double, Eigen::Lower>::unblocked(L);
      } else {
        Eigen::LLT<Eigen::Ref<MatD>> llt(L);
        (void)llt;
      }
    }
    const auto solve_llt = [&](MapM& rhs) {
      if (used_blas) {
        dense_blas::trsm_lower(true, false, n, rhs.cols(), 1.0, L.data(), n,
                               rhs.data(), n);
        dense_blas::trsm_lower(true, true, n, rhs.cols(), 1.0, L.data(), n,
                               rhs.data(), n);
      } else {
        L.triangularView<Eigen::Lower>().solveInPlace(rhs);
        L.triangularView<Eigen::Lower>().transpose().solveInPlace(rhs);
      }
    };
    if (dividend_var) {
      solve_llt(y);
      if constexpr (Left)
        MapM(ctx.in_adj[bi].data, n, k) += y;
      else
        MapM(ctx.in_adj[bi].data, k, n) += y.transpose();
      if (divisor_var) {
        MapM tmp(mark.alloc<double>(nn), n, n);
        if constexpr (Left)
          tmp.noalias() = y * x_in.transpose();
        else
          tmp.noalias() = y * x_in;
        MapM(ctx.in_adj[ai].data, n, n) -= tmp;
      }
    } else if (divisor_var) {
      MapM rhs(mark.alloc<double>(nn), n, n);
      if constexpr (Left)
        rhs.noalias() = y * x_in.transpose();
      else
        rhs.noalias() = y * x_in;
      solve_llt(rhs);
      MapM(ctx.in_adj[ai].data, n, n) -= rhs;
    }
    return;
  } else if constexpr (Kind == SolveKind::TriLow) {
    const int64_t cols = dividend_var ? k : n;
    const bool use_blas = dense_blas::use_tri_solve(n, cols);
    if (dividend_var) {
      if (use_blas) {
        dense_blas::trsm(true, /*lower=*/true, /*trans=*/Left, false, n, k, 1.0,
                         a_in.data(), n, y.data(), n);
      } else if constexpr (Left) {
        a_in.triangularView<Eigen::Lower>().transpose().solveInPlace(y);
      } else {
        a_in.triangularView<Eigen::Lower>().solveInPlace(y);
      }
      if constexpr (Left)
        MapM(ctx.in_adj[bi].data, n, k) += y;
      else
        MapM(ctx.in_adj[bi].data, k, n) += y.transpose();
      if (divisor_var) {
        MapM tmp(mark.alloc<double>(nn), n, n);
        if constexpr (Left) {
          tmp.noalias() = y * x_in.transpose();
          MapM(ctx.in_adj[ai].data, n, n).triangularView<Eigen::Lower>() -= tmp;
        } else {
          tmp.noalias() = x_in.transpose() * y.transpose();
          MapM(ctx.in_adj[ai].data, n, n).triangularView<Eigen::Lower>() -= tmp;
        }
      }
    } else if (divisor_var) {
      MapM rhs(mark.alloc<double>(nn), n, n);
      if constexpr (Left)
        rhs.noalias() = y * x_in.transpose();
      else
        rhs.noalias() = y * x_in;
      if (use_blas) {
        dense_blas::trsm(true, /*lower=*/true, /*trans=*/Left, false, n, n, 1.0,
                         a_in.data(), n, rhs.data(), n);
      } else if constexpr (Left) {
        a_in.triangularView<Eigen::Lower>().transpose().solveInPlace(rhs);
      } else {
        a_in.triangularView<Eigen::Lower>().solveInPlace(rhs);
      }
      if constexpr (Left)
        MapM(ctx.in_adj[ai].data, n, n).triangularView<Eigen::Lower>() -= rhs;
      else
        MapM(ctx.in_adj[ai].data, n, n).triangularView<Eigen::Lower>() -=
            rhs.transpose();
    }
    return;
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
  if (small_solve(n, k)) {
    solve_bwd_t<Left, Kind, kSmallSolve>(ctx);
    return;
  }
  if constexpr (Kind == SolveKind::Spd || Kind == SolveKind::TriLow) {
    solve_bwd_dyn_scratch<Left, Kind>(ctx, n, k, divisor_var, dividend_var);
    return;
  }
  solve_bwd_t<Left, Kind, kDyn>(ctx);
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
