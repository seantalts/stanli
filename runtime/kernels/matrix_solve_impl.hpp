// Shared by the matrix solve kernel pieces: matrix_solve.cpp (A \ B forward,
// and the registration of all six solves), matrix_solve_left_bwd.cpp (A \ B
// backward), matrix_solve_right.cpp (B / A) and matrix_solve_spd_tri.cpp (the
// SPD and lower-triangular solves). The plain left solve alone needs about
// 3.4 GB to compile under GCC -g -O2 (the CRAN flags), so its forward and
// backward are in different files. Everything here has internal linkage
// except the entry points declared below.
#ifndef STANLI_KERNELS_MATRIX_SOLVE_IMPL_HPP
#define STANLI_KERNELS_MATRIX_SOLVE_IMPL_HPP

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
#include <stan/math/prim/err.hpp>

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
template <int R, int C>
constexpr int fmat_options =
    (R == 1 && C != 1) ? Eigen::RowMajor : Eigen::ColMajor;
// A dynamic extent next to a fixed 2 gets a compile-time bound of 2: Eigen
// then picks the same product algorithm as the all-dynamic type, without heap.
template <int Self, int Other>
constexpr int fmat_bound = (Self == kDyn && Other == 2) ? 2 : Self;
template <int R, int C, int B = kDyn>
using FMat = Eigen::Matrix<double, R, C, fmat_options<R, C>,
                           (R == kDyn && B != kDyn) ? B : fmat_bound<R, C>,
                           (C == kDyn && B != kDyn) ? B : fmat_bound<C, R>>;
template <int R, int C>
using FMap = Eigen::Map<FMat<R, C>>;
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

template <SolveKind Kind, Eigen::UpLoType Tri = Eigen::Lower, int N = kDyn,
          int K = kDyn, int B = kDyn>
void left_adjoint(const FMat<N, N, B>& a, const FMat<N, K, B>& x,
                  const FMat<N, K, B>& g, bool divisor_var, bool dividend_var,
                  FMat<N, N, B>* adj_a, FMat<N, K, B>* adj_b,
                  const double* qr_scratch = nullptr) {
  using Sq = FMat<N, N, B>;
  using Rect = FMat<N, K, B>;
  if constexpr (Kind == SolveKind::Spd) {
    const Eigen::LLT<Sq> fac(a);
    if (dividend_var) {
      const Rect y = fac.solve(g);
      if (adj_b) *adj_b += y;
      if (divisor_var) *adj_a -= y * x.transpose();
    } else if (divisor_var) {
      *adj_a -= fac.solve(Sq(g * x.transpose()));
    }
  } else if constexpr (Kind == SolveKind::TriLow) {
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
    const auto solve_transpose = [&](const auto& q, const auto& qr) -> Rect {
      return q *
             Rect(qr.template triangularView<Eigen::Upper>().transpose().solve(
                 g));
    };
    Rect y;
    if (qr_scratch) {
      const Sq qr = FCMap<N, N, B>(qr_scratch, a.rows(), a.cols());
      const FMat<N, 1, B> coefficients =
          FCMap<N, 1, B>(qr_scratch + a.size(), a.rows());
      y = solve_transpose(Eigen::householderSequence(qr, coefficients), qr);
    } else {
      // Right plain solves and direct kernel callers without scratch keep
      // the established recomputation path.
      const Eigen::HouseholderQR<Sq> qr(a);
      y = solve_transpose(qr.householderQ(), qr.matrixQR());
    }
    if (dividend_var && adj_b) *adj_b += y;
    if (divisor_var) *adj_a -= y * x.transpose();
  }
}

template <SolveKind Kind, int N = kDyn, int K = kDyn>
void right_adjoint(const FMat<N, N>& a, const FMat<K, N>& x,
                   const FMat<K, N>& g, bool divisor_var, bool dividend_var,
                   FMat<N, N>* adj_a, FMat<K, N>* adj_b) {
  constexpr Eigen::UpLoType kFlipped =
      Kind == SolveKind::TriLow ? Eigen::Upper : Eigen::Lower;
  FMat<N, N> adj_a_t = FMat<N, N>::Zero(a.cols(), a.rows());
  FMat<N, K> adj_b_t = FMat<N, K>::Zero(x.cols(), x.rows());
  left_adjoint<Kind, kFlipped, N, K>(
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

// The solve's value. An active plain left solve factors A with HouseholderQR,
// as its backward does, keeps the factors in scratch for the backward
// (left_solve_scratch) and solves with them; every other solve calls Stan
// Math's double overload.
template <bool Left, SolveKind Kind = SolveKind::Plain>
void solve_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0], k = ctx.idata[1];
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  const int64_t br = Left ? n : k, bc = Left ? k : n;
  const CMapM a(ctx.in[ai].data, n, n);
  const CMapM b(ctx.in[bi].data, br, bc);
  MapM out(ctx.out.data, br, bc);
  if constexpr (Left && Kind == SolveKind::Plain) {
    if ((ctx.variant & 1u) && !values_only(ctx) && n > 0) {
      stan::math::check_square("mdivide_left", "A", a);
      stan::math::check_multiplicable("mdivide_left", "A", a, "B", b);
      const Eigen::HouseholderQR<MatD> factor(a);
      if (ctx.scratch != nullptr) {
        MapM(ctx.scratch, n, n) = factor.matrixQR();
        Eigen::Map<VecD>(ctx.scratch + n * n, n) = factor.hCoeffs();
      }
      // A vector dividend solves as a vector, as in Stan Math's var
      // overload: Eigen's triangular solve of a vector skips a zero entry,
      // so A = [0], b = [0] gives 0, where a one-column matrix gives NaN.
      if (ctx.variant & 2u)
        Eigen::Map<VecD>(ctx.out.data, n) =
            factor.solve(VecD(CMapV(ctx.in[bi].data, n)));
      else
        out = factor.solve(b);
      return;
    }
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

template <bool Left, SolveKind Kind, int N, int K>
void solve_bwd_t(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0], k = ctx.idata[1];
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  constexpr int BR = Left ? N : K, BC = Left ? K : N;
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
  if constexpr (Left && Kind == SolveKind::Plain && K == kDyn) {
    if (ctx.variant & 2u) {
      // mdivide_left's pullback solves a dynamic vector here. Eigen's
      // dynamic vector triangular solve leaves a zero right-hand side zero,
      // where the matrix and fixed-size solves divide it by a zero pivot.
      using Sq = FMat<kDyn, kDyn, N>;
      using Vec = FMat<kDyn, 1, N>;
      const Sq a = FCMap<kDyn, kDyn, N>(ctx.in[ai].data, n, n);
      const Vec x = divisor_var ? Vec(FCMap<kDyn, 1, N>(ctx.out.data, n, 1))
                                : Vec::Zero(n);
      const Vec g = FCMap<kDyn, 1, N>(ctx.out_adj_vec.data, n, 1);
      Sq adj_a = Sq::Zero(n, n);
      Vec adj_b = Vec::Zero(n);
      left_adjoint<Kind, Eigen::Lower, kDyn, 1, N>(
          a, x, g, divisor_var, dividend_var, divisor_var ? &adj_a : nullptr,
          dividend_var ? &adj_b : nullptr, qr_scratch);
      if (divisor_var && ctx.in_adj[ai].data)
        FMap<N, N>(ctx.in_adj[ai].data, n, n) += adj_a;
      if (dividend_var && ctx.in_adj[bi].data)
        FMap<BR, BC>(ctx.in_adj[bi].data, br, bc) += adj_b;
      return;
    }
  }
  const FMat<N, N> a = FCMap<N, N>(ctx.in[ai].data, n, n);
  const FMat<BR, BC> x = divisor_var
                             ? FMat<BR, BC>(FCMap<BR, BC>(ctx.out.data, br, bc))
                             : FMat<BR, BC>::Zero(br, bc);
  const FMat<BR, BC> g = FCMap<BR, BC>(ctx.out_adj_vec.data, br, bc);
  FMat<N, N> adj_a = FMat<N, N>::Zero(n, n);
  FMat<BR, BC> adj_b = FMat<BR, BC>::Zero(br, bc);
  if constexpr (Left) {
    left_adjoint<Kind, Eigen::Lower, N, K>(
        a, x, g, divisor_var, dividend_var, divisor_var ? &adj_a : nullptr,
        dividend_var ? &adj_b : nullptr, qr_scratch);
  } else {
    right_adjoint<Kind, N, K>(a, x, g, divisor_var, dividend_var,
                              divisor_var ? &adj_a : nullptr,
                              dividend_var ? &adj_b : nullptr);
  }
  if (divisor_var && ctx.in_adj[ai].data)
    FMap<N, N>(ctx.in_adj[ai].data, n, n) += adj_a;
  if (dividend_var && ctx.in_adj[bi].data)
    FMap<BR, BC>(ctx.in_adj[bi].data, br, bc) += adj_b;
}

template <bool Left, SolveKind Kind = SolveKind::Plain>
void solve_bwd(KernelCtx& ctx) {
  solve_bwd_t<Left, Kind, kDyn, kDyn>(ctx);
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
}  // namespace
}  // namespace stanli

#endif  // STANLI_KERNELS_MATRIX_SOLVE_IMPL_HPP
