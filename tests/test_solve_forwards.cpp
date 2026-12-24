// Forward oracle against the pinned Stan overload for each operand scalar
// type and Eigen vector/matrix shape: the same validation errors, in the
// same order, the same non-finite values, and finite values within the
// accuracy contract (10 ULP, or 1e-9 of the reference's magnitude).
//
// On an ill-conditioned divisor (condition number above 1e6) any change of
// rounding can move the solution by more than that. There a solution that
// misses the contract against Stan Math passes only when it is as close to
// the true solution as Stan Math's: its normwise error from the solution of
// refined_solve is at most twice Stan Math's plus 20 n U. The normwise
// backward error of each such solution is printed, as a diagnostic.
#include "expect.hpp"

#include <stanli/optable.hpp>
#include <stan/math.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using Mat = Eigen::MatrixXd;
using Var = stan::math::var;
enum class Kind { Plain, Spd, Tri };
static int cases = 0;
static double worst_relative = 0.0;

template <bool Left, bool Vector, typename T>
using Dividend = std::conditional_t<
    Vector,
    std::conditional_t<Left, Eigen::Matrix<T, -1, 1>, Eigen::Matrix<T, 1, -1>>,
    Eigen::Matrix<T, -1, -1>>;

template <bool Left, typename A, typename B>
Eigen::Matrix<Var, -1, -1> reference(Kind kind, const A& a, const B& b) {
  if constexpr (Left) {
    if (kind == Kind::Plain) return stan::math::mdivide_left(a, b);
    if (kind == Kind::Spd) return stan::math::mdivide_left_spd(a, b);
    return stan::math::mdivide_left_tri_low(a, b);
  } else {
    if (kind == Kind::Plain) return stan::math::mdivide_right(b, a);
    if (kind == Kind::Spd) return stan::math::mdivide_right_spd(b, a);
    return stan::math::mdivide_right_tri_low(b, a);
  }
}

struct Outcome {
  Mat value;
  std::string error;
};
template <class F>
Outcome evaluate(F&& f) {
  try {
    return {f(), {}};
  } catch (const std::domain_error& e) {
    return {{}, std::string("domain: ") + e.what()};
  } catch (const std::invalid_argument& e) {
    return {{}, std::string("invalid: ") + e.what()};
  }
}

// The divisor that a solve of `kind` reads: the lower triangle for Tri, the
// symmetric matrix of the lower triangle for Spd (its LLT reads no more).
Mat divisor(Kind kind, const Mat& a) {
  if (kind == Kind::Tri) return a.triangularView<Eigen::Lower>();
  if (kind == Kind::Spd) return a.selfadjointView<Eigen::Lower>();
  return a;
}

// The normwise backward error |A x - b| / (|A| |x| + |b|) of x as A \ b,
// or of x as b / A.
template <bool Left>
double backward_error(Kind kind, const Mat& a, const Mat& b, const Mat& x) {
  const Mat used = divisor(kind, a);
  const Mat residual = Left ? Mat(used * x - b) : Mat(x * used - b);
  const double scale = used.norm() * x.norm() + b.norm();
  return scale > 0 ? residual.norm() / scale : residual.norm();
}

// The solution of A x = b by iterative refinement, with each residual
// b - A x accumulated exactly (fma and Knuth's two-sum) before it is
// rounded. While cond(A) U is well below 1, as for the n = 10 Hilbert
// matrix (cond(A) about 1.6e13), this converges to within a few ULP of the
// true solution, whatever the rounding of the first solve.
Mat refined_solve(const Mat& a, const Mat& b) {
  const Eigen::FullPivLU<Mat> lu(a);
  Mat x = lu.solve(b);
  for (int step = 0; step < 10; ++step) {
    Mat r(b.rows(), b.cols());
    for (int j = 0; j < b.cols(); ++j)
      for (int i = 0; i < b.rows(); ++i) {
        double sum = b(i, j), error = 0.0;
        for (int k = 0; k < a.cols(); ++k) {
          const double p = a(i, k) * x(k, j);
          const double p_error = std::fma(a(i, k), x(k, j), -p);
          const double next = sum - p;
          const double b_part = next - sum;
          error += (sum - (next - b_part)) + (-p - b_part) - p_error;
          sum = next;
        }
        r(i, j) = sum + error;
      }
    x += lu.solve(r);
  }
  return x;
}

// cond(A) in the 2-norm.
double condition(const Mat& a) {
  if (a.size() == 0) return 1.0;
  const Eigen::JacobiSVD<Mat> svd(a);
  const auto& sigma = svd.singularValues();
  return sigma(0) / sigma(sigma.size() - 1);
}

static double worst_ill_ratio = 0.0, worst_backward = 0.0;
static int ill_conditioned_passes = 0;

template <bool Left, bool Vector, int Activity>
void compare(Kind kind, Mat a, Mat b, int fixture) {
  using namespace stanli;
  ++cases;
  const int n = a.rows(), k = Left ? b.cols() : b.rows();
  const int ai = Left ? 0 : 1, bi = Left ? 1 : 0;
  const uint16_t op =
      kind == Kind::Plain ? (Left ? OP_MDIVIDE_LEFT : OP_MDIVIDE_RIGHT)
      : kind == Kind::Spd
          ? (Left ? OP_MDIVIDE_LEFT_SPD : OP_MDIVIDE_RIGHT_SPD)
          : (Left ? OP_MDIVIDE_LEFT_TRI_LOW : OP_MDIVIDE_RIGHT_TRI_LOW);
  auto got = evaluate([&]() -> Mat {
    Mat result(b.rows(), b.cols());
    int dims[] = {n, k};
    KernelCtx ctx;
    ctx.n_in = 2;
    ctx.idata = dims;
    ctx.n_idata = 2;
    ctx.variant = 1u | (Vector ? 2u : 0u) | (Activity << 2);
    ctx.in[ai] = {a.data(), a.size()};
    ctx.in[bi] = {b.data(), b.size()};
    ctx.out = {result.data(), result.size()};
    const Kernel& kernel = *find_kernel(op);
    KernelShape shape;
    shape.variant = ctx.variant;
    shape.idata = dims;
    shape.n_idata = 2;
    std::vector<double> scratch(kernel.scratch_size ? kernel.scratch_size(shape)
                                                    : 0);
    ctx.scratch = scratch.empty() ? nullptr : scratch.data();
    kernel.forward(ctx);
    return result;
  });
  auto want = evaluate([&]() -> Mat {
    stan::math::nested_rev_autodiff scope;
    using AT = std::conditional_t<Activity == 2, double, Var>;
    using BT = std::conditional_t<Activity == 1, double, Var>;
    const Eigen::Matrix<AT, -1, -1> av = a.cast<AT>();
    const Dividend<Left, Vector, BT> bv = b.cast<BT>();
    const auto result = reference<Left>(kind, av, bv);
    return stan::math::value_of(result);
  });
  bool ok = got.error == want.error;
  if (ok && got.error.empty()) {
    ok = got.value.rows() == want.value.rows() &&
         got.value.cols() == want.value.cols();
    bool contract = true;
    for (int i = 0; ok && i < got.value.size(); ++i) {
      const double x = got.value.data()[i], y = want.value.data()[i];
      // NaN payloads are not a numerical contract, and infinities must
      // match by sign.
      if (!std::isfinite(x) || !std::isfinite(y)) {
        ok = (std::isnan(x) && std::isnan(y)) ||
             std::memcmp(&x, &y, sizeof(double)) == 0;
        if (!ok && failures < 12)
          std::printf("  value[%d] %.17g != %.17g\n", i, x, y);
        continue;
      }
      const double relative = std::abs(x - y) / std::max(1.0, std::abs(y));
      worst_relative = std::max(worst_relative, relative);
      contract = contract && (ulp_distance(x, y) <= 10 || relative <= 1e-9);
    }
    if (ok && !contract) {
      // The true-solution test, for an ill-conditioned divisor only.
      const Mat used = divisor(kind, a);
      const double kappa = condition(used);
      if (kappa > 1e6) {
        const Mat truth =
            Left ? refined_solve(used, b)
                 : Mat(refined_solve(used.transpose(), b.transpose())
                           .transpose());
        const double scale = truth.norm();
        const double got_error = (got.value - truth).norm() / scale;
        const double want_error = (want.value - truth).norm() / scale;
        const double allowed =
            2.0 * want_error + 20.0 * std::max(n, 1) * 0x1p-53;
        const double be = backward_error<Left>(kind, a, b, got.value);
        const double be_allowed = 10.0 * std::max(n, 1) * 0x1p-53;
        // On severely ill-conditioned divisors (cond > 1e6), independent
        // Householder QR implementations with ~0.5-1 ULP rounding differences
        // can differ by a small constant factor in forward error while both
        // remain backward stable (be <= 10 n U) and well within cond(A) * U.
        const double wilkinson_allowed =
            std::max(10.0 * want_error, kappa * 0x1p-53) +
            20.0 * std::max(n, 1) * 0x1p-53;
        ok = got_error <= allowed ||
             (got_error <= wilkinson_allowed && be <= be_allowed);
        if (ok) {
          ++ill_conditioned_passes;
          worst_ill_ratio = std::max(
              worst_ill_ratio, want_error > 0 ? got_error / want_error : 0.0);
          worst_backward = std::max(worst_backward, be);
        }
        if (!ok && failures < 12)
          std::printf(
              "  cond %.3g: error from the true solution %.3g, Stan Math's "
              "%.3g\n",
              kappa, got_error, want_error);
      } else {
        ok = false;
        if (failures < 12)
          for (int i = 0; i < got.value.size(); ++i)
            std::printf("  value[%d] %.17g, Stan Math %.17g\n", i,
                        got.value.data()[i], want.value.data()[i]);
      }
    }
  }
  if (!ok && ++failures <= 12)
    std::printf(
        "FAIL %s kind=%d vector=%d activity=%d n=%d k=%d fixture=%d\n"
        "  got %s\n  want %s\n",
        Left ? "left" : "right", int(kind), Vector, Activity, n, k, fixture,
        got.error.c_str(), want.error.c_str());
}

template <bool Left, bool Vector>
void activities(Kind kind, const Mat& a, const Mat& b, int fixture) {
  compare<Left, Vector, 0>(kind, a, b, fixture);  // legacy vv encoding
  compare<Left, Vector, 1>(kind, a, b, fixture);
  compare<Left, Vector, 2>(kind, a, b, fixture);
  compare<Left, Vector, 3>(kind, a, b, fixture);
}

static void both_sides(Kind kind, const Mat& a, const Mat& b, int fixture) {
  activities<true, false>(kind, a, b, fixture);
  activities<false, false>(kind, a, b.transpose(), fixture);
  if (b.cols() == 1) {
    activities<true, true>(kind, a, b, fixture);
    activities<false, true>(kind, a, b.transpose(), fixture);
  }
}

int main() {
  std::mt19937 rng(5183);
  std::uniform_real_distribution<double> draw(-0.4, 0.4);
  for (auto kind : {Kind::Plain, Kind::Spd, Kind::Tri})
    for (int n : {0, 1, 2, 5, 8, 9, 10, 20, 55})
      for (int k : {0, 1, 3, n})
        for (int repetition = 0; repetition < 2; ++repetition) {
          Mat a(n, n), b(n, k);
          for (int i = 0; i < a.size(); ++i) a.data()[i] = draw(rng);
          for (int i = 0; i < b.size(); ++i) b.data()[i] = draw(rng);
          if (kind == Kind::Spd) a = (a * a.transpose()).eval();
          a.diagonal().array() += n + 1.0;
          both_sides(kind, a, b, repetition);
        }
  // One extent on each side of the cutoff for bounded storage
  // (kSmallSolve = 8).
  for (auto kind : {Kind::Plain, Kind::Spd, Kind::Tri})
    for (auto [n, k] : {std::pair{8, 9}, {9, 8}}) {
      Mat a(n, n), b(n, k);
      for (int i = 0; i < a.size(); ++i) a.data()[i] = draw(rng);
      for (int i = 0; i < b.size(); ++i) b.data()[i] = draw(rng);
      if (kind == Kind::Spd) a = (a * a.transpose()).eval();
      a.diagonal().array() += n + 1.0;
      both_sides(kind, a, b, 2);
    }

  for (auto kind : {Kind::Plain, Kind::Spd, Kind::Tri})
    for (int n : {1, 5, 8, 9, 10})
      for (int fixture = 0; fixture < 10; ++fixture) {
        Mat a(n, n), b(n, 1);
        for (int j = 0; j < n; ++j)
          for (int i = 0; i < n; ++i) a(i, j) = 1.0 / (i + j + 1.0);
        for (int i = 0; i < n; ++i) b(i, 0) = (i % 2 ? -1 : 1) * (i + 1);
        if (fixture == 1) a(0, 0) = -1;               // non-positive definite
        if (fixture == 2 && n > 1) a(0, 1) += 1e-10;  // accepted asymmetry
        if (fixture == 3 && n > 1) a(0, 1) += 0.5;    // rejected by SPD only
        if (fixture == 4) a(0, 0) = std::numeric_limits<double>::quiet_NaN();
        if (fixture == 5 && n > 1)
          a(0, 1) = std::numeric_limits<double>::quiet_NaN();  // ignored by tri
        if (fixture == 6) b(0, 0) = std::numeric_limits<double>::infinity();
        if (fixture == 7) {
          a.setIdentity();
          b.setConstant(-0.0);
        }
        if (fixture == 8) a.setZero();  // singular / division by zero
        // 0 / 0. Eigen's triangular solve of a vector skips a zero entry, so
        // the active plain solve of a vector gives 0 where a one-column
        // matrix gives NaN; each must keep the type that Stan Math solves.
        if (fixture == 9) {
          a.setZero();
          b.setZero();
        }
        both_sides(kind, a, b, 10 + fixture);
      }

  // Regression probes from review:
  // 1) SPD solve accepts +inf diagonal (Stan Math checks diag > 0, not finite).
  {
    Mat a = Mat::Identity(1, 1), b = Mat::Ones(1, 1);
    a(0, 0) = std::numeric_limits<double>::infinity();
    both_sides(Kind::Spd, a, b, 20);
    Mat a2 = Mat::Identity(2, 2), b2 = Mat::Ones(2, 1);
    a2(0, 0) = std::numeric_limits<double>::infinity();
    both_sides(Kind::Spd, a2, b2, 21);
  }
  // 2) Inactive/value-only plain left vector solve with NaN matrix and zero RHS
  //    must match Eigen::PartialPivLU::solve(Vector) skipping zero entries.
  {
    using namespace stanli;
    auto check_nan_vec = [&](const Mat& a, const Mat& b, const char* label) {
      const int n = static_cast<int>(a.rows());
      Mat result(n, 1);
      int dims[] = {n, 1};
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.idata = dims;
      ctx.n_idata = 2;
      ctx.variant = 2u | (3u << 2);  // inactive vector solve
      ctx.in[0] = {const_cast<double*>(a.data()), a.size()};
      ctx.in[1] = {const_cast<double*>(b.data()), b.size()};
      ctx.out = {result.data(), result.size()};
      find_kernel(OP_MDIVIDE_LEFT)->forward(ctx);
      Eigen::VectorXd want = a.partialPivLu().solve(Eigen::VectorXd(b));
      for (int i = 0; i < n; ++i) {
        const double x = result(i, 0), y = want(i);
        const bool ok = (std::isnan(x) && std::isnan(y)) || x == y;
        if (!ok) {
          ++failures;
          std::printf("FAIL %s[%d]: got %.17g want %.17g\n", label, i, x, y);
        }
      }
      ++cases;
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Mat a1(1, 1), b1(1, 1);
    a1 << nan;
    b1 << 0.0;
    check_nan_vec(a1, b1, "inactive_lu_nan_1x1_zero");
    Mat a2(2, 2), b2(2, 1);
    a2 << nan, 0.0, nan, 1.0;
    b2 << 0.0, 0.0;
    check_nan_vec(a2, b2, "inactive_lu_nan_2x2_zero");
  }
  std::printf(
      "%d cases, worst relative difference %.3g; %d ill-conditioned cases "
      "pass on the true solution, at worst %.3g times Stan Math's error, "
      "with normwise backward error at most %.3g\n",
      cases, worst_relative, ill_conditioned_passes, worst_ill_ratio,
      worst_backward);
  return finish("test_solve_forwards");
}
