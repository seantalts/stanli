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
#include <stanli/packet.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/mdivide_left.hpp>
#include <stan/math/prim/fun/mdivide_left_spd.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>
#include <stan/math/prim/fun/mdivide_left_tri_low.hpp>
#include <stan/math/prim/fun/mdivide_right.hpp>
#include <stan/math/prim/fun/mdivide_right_spd.hpp>
#include <stan/math/prim/fun/mdivide_right_tri_low.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
// var::operator/= calls the scalar divide(var, var), which Stan Math's
// rev/core/operator_divide_equal.hpp does not include. Eigen 3.4 (the
// CRAN build's RcppEigen) instantiates it for var matrices, so make it
// visible here.
#include <stan/math/prim/fun/divide.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/abs.hpp>
#include <stan/math/rev/fun/mdivide_left.hpp>
#include <stan/math/rev/fun/mdivide_left_spd.hpp>
#include <stan/math/rev/fun/mdivide_left_tri.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/meta.hpp>
#include <type_traits>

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
template <int V>
using IntC = std::integral_constant<int, V>;

// ---- matrix solves: `A \ B` and `B / A` -----------------------------------
// Argument order is the operator's, so in = {A, B} for the left solve and
// {B, A} for the right one; idata = {n, k} with n the divisor's order and k
// the dividend's other extent. Output has the dividend's shape.
//
// Both operand types are part of the answer here, not just of the speed,
// because stan-math solves through whatever it is handed:
//
//   * scalar type. mdivide_left at double is prim, a FullPivLU solve; at var
//     it is the hand-written rev overload, whose value is a HouseholderQR
//     solve instead. mdivide_right has no rev overload at all, so the prim
//     template runs at whatever scalar type reaches it. Variant bit 0 says
//     the result is active, bits 2 and 3 preserve the divisor and dividend
//     scalar types independently. That distinction also selects stan-math's
//     vv/vd/dv SPD and triangular pullbacks, whose floating-point association
//     is observably different.
//   * Eigen shape. A vector dividend passed as a one-column matrix takes
//     Eigen's matrix code paths, which reassociate: 1 ULP on the value and
//     on the adjoint, measured on `A \ v`. Variant bit 1 says the dividend
//     is a vector (a column under `\`, a row under `/`) rather than a
//     matrix that happens to be narrow.
//
// The MIR interpreter makes both distinctions too -- the scalar one falls
// out of overload resolution on its own T -- which is what keeps the two
// halves of the runtime answering the same thing.
//   * factorisation family. The Stan language names three, and they are
//     different answers rather than different speeds: the plain solve
//     factors a general matrix, `_spd` takes an LLT of a symmetric positive
//     definite one, and `_tri_low` reads only the lower triangle and never
//     looks at the rest. Each gets its own opcode; `Kind` selects the call.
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

// The Eigen type of a dividend: a matrix, or the vector its side implies.
template <bool Left, bool Vec, typename T, int BR = kDyn, int BC = kDyn>
using Dividend = std::conditional_t<
    !Vec, Eigen::Matrix<T, BR, BC>,
    std::conditional_t<Left, Eigen::Matrix<T, BR, 1>, Eigen::Matrix<T, 1, BC>>>;

// Numerical part of the pinned Matrix<var> left overloads. In particular,
// calling the prim plain solve here would change QR to LU. Keep both the
// dividend's Eigen shape and the vv/dv versus vd evaluation style: these
// select different Eigen paths even when the mathematical result is equal.
template <SolveKind Kind, bool DividendVar, int N = kDyn, typename B>
auto solve_active_left_values(const FMat<N, N>& a, const B& b,
                              double* qr_scratch = nullptr) {
  using Result = typename B::PlainObject;
  if constexpr (Kind == SolveKind::Spd) {
    constexpr const char* function = "mdivide_left_spd";
    stan::math::check_multiplicable(function, "A", a, "b", b);
    stan::math::check_symmetric(function, "A", a);
    stan::math::check_not_nan(function, "A", a);
    if constexpr (N == kDyn) {
      if (a.size() == 0) return Result(0, b.cols());
    }
    const Eigen::LLT<FMat<N, N>> factor(a);
    stan::math::check_pos_definite(function, "A", factor);
    Result result;
    if constexpr (DividendVar) {
      result = b;
      factor.solveInPlace(result);
    } else {
      result = factor.solve(b);
    }
    return result;
  } else if constexpr (Kind == SolveKind::TriLow) {
    constexpr const char* function = "mdivide_left_tri";
    stan::math::check_square(function, "A", a);
    stan::math::check_multiplicable(function, "A", a, "b", b);
    if (a.rows() == 0) return MatD(0, b.cols());
    // The rev overload always solves into a dynamic matrix map, including
    // vector dividends. Its vd overload instead reads the original B type.
    MatD result(b.rows(), b.cols());
    MapM out(result.data(), result.rows(), result.cols());
    const CMapM divisor(a.data(), a.rows(), a.cols());
    if constexpr (DividendVar) {
      out = b;
      out = divisor.template triangularView<Eigen::Lower>().solve(out);
    } else {
      out = divisor.template triangularView<Eigen::Lower>().solve(b);
    }
    return result;
  } else {
    constexpr const char* function = "mdivide_left";
    stan::math::check_square(function, "A", a);
    stan::math::check_multiplicable(function, "A", a, "B", b);
    if constexpr (N == kDyn) {
      if (a.size() == 0) return Result(0, b.cols());
    }
    const Eigen::HouseholderQR<FMat<N, N>> factor(a);
    if (qr_scratch) {
      // Per-execution scratch is retained and rebound by the executor and
      // numerical frames. It must not be shared by repeated calls at a site.
      FMap<N, N>(qr_scratch, a.rows(), a.cols()) = factor.matrixQR();
      FMap<N, 1>(qr_scratch + a.size(), a.rows()) = factor.hCoeffs();
    }
    if constexpr (N == 2 && B::ColsAtCompileTime == 2) {
      Result x = b;
      Eigen::Map<MatD> xm(x.data(), 2, 2);
      Eigen::Map<const MatD> qr(factor.matrixQR().data(), 2, 2);
      Eigen::Map<const VecD> tau(factor.hCoeffs().data(), 2);
      Eigen::Matrix<double, 1, kDyn, Eigen::RowMajor, 1, 2> workspace;
      Eigen::HouseholderSequence<Eigen::Map<const MatD>, Eigen::Map<const VecD>>
          q(qr, tau);
      q.setLength(2).transpose().applyThisOnTheLeft(xm, workspace);
      factor.matrixQR().template triangularView<Eigen::Upper>().solveInPlace(x);
      return x;
    } else {
      return Result(factor.solve(b));
    }
  }
}

template <bool Left, SolveKind Kind, bool DividendVar, bool Vec, int N = kDyn,
          int BR = kDyn, int BC = kDyn>
void solve_active_values(KernelCtx& ctx) {
  static_assert(Left || Kind == SolveKind::Spd);
  const int64_t n = ctx.idata[0], k = ctx.idata[1];
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  const FMat<N, N> a = FCMap<N, N>(ctx.in[ai].data, n, n);
  const Dividend<Left, Vec, double, BR, BC> b =
      FCMap<BR, BC>(ctx.in[bi].data, Left ? n : k, Left ? k : n);
  if constexpr (Left) {
    const auto result =
        solve_active_left_values<Kind, DividendVar, N>(a, b, ctx.scratch);
    std::copy_n(result.data(), result.size(), ctx.out.data);
  } else {
    // The right-SPD wrapper checks under its own name, then invokes the
    // left-SPD rev overload with A unchanged and the dividend transposed.
    constexpr const char* function = "mdivide_right_spd";
    stan::math::check_multiplicable(function, "b", b, "A", a);
    stan::math::check_symmetric(function, "A", a);
    stan::math::check_not_nan(function, "A", a);
    if (a.size() == 0) return;
    const Dividend<true, Vec, double, BC, BR> bt = b.transpose();
    const auto result = solve_active_left_values<Kind, DividendVar, N>(a, bt);
    FMap<BR, BC>(ctx.out.data, k, n) = result.transpose();
  }
}

// Replay the exact operand scalar types on a nested tape and write the
// value out only for the right plain/triangular templates, which perform
// scalar-var arithmetic. Eligible left/SPD overloads already factor doubles;
// execute that numerical work without constructing an unused reverse tape.
template <bool Left, SolveKind Kind, bool DivisorVar, bool DividendVar,
          bool Vec, int N = kDyn, int BR = kDyn, int BC = kDyn>
void solve_var(KernelCtx& ctx) {
  if constexpr (Left || Kind == SolveKind::Spd) {
    solve_active_values<Left, Kind, DividendVar, Vec, N, BR, BC>(ctx);
    return;
  }
  using stan::math::var;
  static_assert(DivisorVar || DividendVar);
  using DivisorScalar = std::conditional_t<DivisorVar, var, double>;
  using DividendScalar = std::conditional_t<DividendVar, var, double>;
  const int64_t n = ctx.idata[0], k = ctx.idata[1];
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  const int64_t br = Left ? n : k, bc = Left ? k : n;
  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<DivisorScalar, -1, -1> a(n, n);
  for (int64_t i = 0; i < n * n; ++i) a.data()[i] = ctx.in[ai].data[i];
  Dividend<Left, Vec, DividendScalar> b(br, bc);
  for (int64_t i = 0; i < br * bc; ++i) b.data()[i] = ctx.in[bi].data[i];
  auto out = solve_at<Left, Kind>(a, b);
  for (Eigen::Index i = 0; i < out.size(); ++i)
    ctx.out.data[i] = out.data()[i].val();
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

template <bool Left, SolveKind Kind, bool Vec>
void solve_double(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0], k = ctx.idata[1];
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  const int64_t br = Left ? n : k, bc = Left ? k : n;
  MatD a = CMapM(ctx.in[ai].data, n, n);
  Dividend<Left, Vec, double> b(br, bc);
  for (int64_t i = 0; i < br * bc; ++i) b.data()[i] = ctx.in[bi].data[i];
  auto out = solve_at<Left, Kind>(a, b);
  for (Eigen::Index i = 0; i < out.size(); ++i) ctx.out.data[i] = out.data()[i];
}

template <bool Left, SolveKind Kind, bool DV, bool DD, bool Vec>
void solve_var_sized(KernelCtx& ctx) {
  if constexpr (Kind != SolveKind::TriLow && (Left || Kind == SolveKind::Spd)) {
    if (!fixed_small_matrices()) return solve_var<Left, Kind, DV, DD, Vec>(ctx);
    const int64_t n = ctx.idata[0], k = ctx.idata[1];
    if constexpr (Vec) {
      if (n == 2 && k == 1) {
        if constexpr (Left)
          return solve_var<Left, Kind, DV, DD, Vec, 2, 2, 1>(ctx);
        else
          return solve_var<Left, Kind, DV, DD, Vec, 2, 1, 2>(ctx);
      }
    } else {
      if (n == 2 && k == 2)
        return solve_var<Left, Kind, DV, DD, Vec, 2, 2, 2>(ctx);
    }
  }
  solve_var<Left, Kind, DV, DD, Vec>(ctx);
}

template <bool Left, SolveKind Kind = SolveKind::Plain>
void solve_active_fwd(KernelCtx& ctx, bool vec) {
  // Bits 2 and 3 are the exact divisor/dividend scalar types. Activity 0 on
  // an active result is the pre-detail encoding; retain its old vv behavior
  // for an in-memory graph built by an older caller.
  switch ((ctx.variant >> 2u) & 3u) {
    case 1u:
      vec ? solve_var_sized<Left, Kind, true, false, true>(ctx)
          : solve_var_sized<Left, Kind, true, false, false>(ctx);
      return;
    case 2u:
      vec ? solve_var_sized<Left, Kind, false, true, true>(ctx)
          : solve_var_sized<Left, Kind, false, true, false>(ctx);
      return;
    default:
      vec ? solve_var_sized<Left, Kind, true, true, true>(ctx)
          : solve_var_sized<Left, Kind, true, true, false>(ctx);
      return;
  }
}

template <bool Left, SolveKind Kind = SolveKind::Plain>
void solve_fwd(KernelCtx& ctx) {
  const bool vec = (ctx.variant & 2u) != 0;
  // forward_value_only() is CmdStan's log_prob<double> path. Even when the
  // same graph carries adjoints for gradient(), it must take the prim solve:
  // mdivide_left's active overload uses HouseholderQR while its double
  // overload uses FullPivLU, and those are observably different answers on
  // ill-conditioned inputs.
  if ((ctx.variant & 1u) && !values_only(ctx)) {
    solve_active_fwd<Left, Kind>(ctx, vec);
  } else {
    vec ? solve_double<Left, Kind, true>(ctx)
        : solve_double<Left, Kind, false>(ctx);
  }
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
  const int64_t n = ctx.idata[0], k = ctx.idata[1];
  if constexpr (Kind != SolveKind::TriLow) {
    if (!fixed_small_matrices())
      return solve_bwd_t<Left, Kind, kDyn, kDyn>(ctx);
    if (n == 2 && k == 1) return solve_bwd_t<Left, Kind, 2, kDyn>(ctx);
    if (n == 2 && k == 2) return solve_bwd_t<Left, Kind, 2, 2>(ctx);
  }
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
