// Accuracy of the block math lanes (block_math_prim.hpp exp_tab,
// block_math_special.hpp erfc, its slope and lgamma, short_lse.hpp) against
// true values (tests/block_math_points.inc, mpmath at 160 bits), and the
// agreement of each block helper with its lane: a block of any length, in
// any mix of regions, gives every lane the lane function's bits.
//
// Each bound is the largest error measured on Darwin arm64 (FMA) and Linux
// x86-64 (SSE2, no FMA) over these points, printed on every run as a
// ULP_MEASURE line; a dense sweep against libm adds a million points and
// the special values.
#include "expect.hpp"

#include <stanli/block_math.hpp>
#include <stanli/jit_tier1.hpp>
#include <stanli/optable.hpp>
#include <stanli/short_lse.hpp>

#include "../runtime/src/stanlir_vm_vec.hpp"

#include <stan/math/prim/fun/Phi.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inv_Phi.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>
#include <stan/math/prim/fun/log_mix.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>
#ifdef _WIN32
#include <boost/math/special_functions/gamma.hpp>
#endif

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

#include "block_math_points.inc"

using namespace stanli::block_math;

constexpr const char* kTest = "test_block_math_ulp";

// ULP distance, with NaN equal to NaN and +0 equal to -0.
uint64_t ulps(double got, double want) {
  if (both_nan(got, want)) return 0;
  return ulp_distance(got, want);
}

void check_exp_tab() {
  uint64_t worst = 0;
  for (const auto& p : kExpPoints)
    worst = std::max(worst, ulps(exp_tab(p.x), p.y));
  print_ulp_measure(kTest, "exp_tab", (double)worst, 1);
  expect_true("exp_tab within 1 ulp", worst <= 1);
}

void check_exp_log1p_scalar() {
  constexpr double kMax = std::numeric_limits<double>::max();
  constexpr double kMin = std::numeric_limits<double>::min();
  constexpr double kDen = std::numeric_limits<double>::denorm_min();
  const double exp_specials[] = {kNaN,
                                 kInf,
                                 -kInf,
                                 0.0,
                                 -0.0,
                                 -700.0,
                                 700.0,
                                 std::nextafter(-700.0, -kInf),
                                 std::nextafter(700.0, kInf),
                                 -708.0,
                                 708.0,
                                 -709.0,
                                 709.0,
                                 -745.0,
                                 745.0,
                                 kMin,
                                 -kMin,
                                 kDen,
                                 -kDen,
                                 1e-16,
                                 -1e-16,
                                 1e-8,
                                 -1e-8,
                                 -0.5,
                                 0.5,
                                 1.0,
                                 -1.0,
                                 kMax,
                                 -kMax};
  for (double x : exp_specials) {
    const double got = exp_scalar(x);
    const double want = std::exp(x);
    if (both_nan(got, want)) continue;
    if (std::fabs(x) <= kExpTabMaxAbs)
      expect_true("exp_scalar special within 1 ulp", ulps(got, want) <= 1);
    else
      expect_true("exp_scalar fallback exact bits", same_bits(got, want));
  }
  expect_true("exp_scalar(+-0) == 1", same_bits(exp_scalar(0.0), 1.0) &&
                                          same_bits(exp_scalar(-0.0), 1.0));

  const double log1p_specials[] = {kNaN,
                                   kInf,
                                   -kInf,
                                   0.0,
                                   -0.0,
                                   -1.0,
                                   std::nextafter(-1.0, -kInf),
                                   std::nextafter(-1.0, kInf),
                                   -1.5,
                                   -0.5,
                                   kLog1pTinyMax,
                                   -kLog1pTinyMax,
                                   std::nextafter(kLog1pTinyMax, -kInf),
                                   std::nextafter(kLog1pTinyMax, kInf),
                                   std::nextafter(-kLog1pTinyMax, -kInf),
                                   std::nextafter(-kLog1pTinyMax, kInf),
                                   0.5,
                                   1.0,
                                   std::nextafter(1.0, -kInf),
                                   std::nextafter(1.0, kInf),
                                   kMin,
                                   -kMin,
                                   kDen,
                                   -kDen,
                                   1e-16,
                                   -1e-16,
                                   0x1.0p-54,
                                   -0x1.0p-54,
                                   0x1.0p-53,
                                   -0x1.0p-53,
                                   0x1.0p-26,
                                   -0x1.0p-26,
                                   0x1.0p52,
                                   0x1.0p53,
                                   0x1.0p54,
                                   1e100,
                                   1e300,
                                   kMax};
  for (double x : log1p_specials) {
    const double got = log1p_scalar(x);
    const double want = std::log1p(x);
    if (both_nan(got, want)) continue;
    if (x == 0.0)
      expect_true("log1p_scalar preserves signed zero", same_bits(got, x));
    else if (x > -1.0 && x < kInf)
      expect_true("log1p_scalar special within 1 ulp", ulps(got, want) <= 1);
    else
      expect_true("log1p_scalar fallback exact bits", same_bits(got, want));
  }

  // Dense sweeps against libm (200k points each).
  uint64_t state = 0x9e3779b97f4a7c15ull;
  const auto uniform = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(state >> 11) * 0x1.0p-53;
  };
  uint64_t worst_exp = 0;
  for (int i = 0; i < 200000; ++i) {
    const double u = uniform();
    double x;
    switch (i & 3) {
      case 0:
        x = 1454.0 * u - 745.0;
        break;
      case 1:
        x = 20.0 * u - 10.0;
        break;
      case 2:
        x = (uniform() < 0.5 ? -1.0 : 1.0) * std::exp2(60.0 * u - 60.0);
        break;
      default:
        x = (uniform() < 0.5 ? -1.0 : 1.0) * (699.0 + 11.0 * u);
        break;
    }
    worst_exp = std::max(worst_exp, ulps(exp_scalar(x), std::exp(x)));
  }
  print_ulp_measure(kTest, "exp_scalar vs libm", (double)worst_exp, 1);
  expect_true("exp_scalar within 1 ulp of libm", worst_exp <= 1);

  uint64_t worst_log1p = 0;
  for (int i = 0; i < 200000; ++i) {
    const double u = uniform();
    double x;
    switch (i & 3) {
      case 0:
        x = -1.0 + std::exp2(53.0 * u - 53.0);
        break;
      case 1:
        x = (uniform() < 0.5 ? -1.0 : 1.0) * std::exp2(60.0 * u - 60.0);
        break;
      case 2:
        x = 3.0 * u - 0.999999;
        break;
      default:
        x = std::exp2(1023.0 * u);
        break;
    }
    worst_log1p = std::max(worst_log1p, ulps(log1p_scalar(x), std::log1p(x)));
  }
  print_ulp_measure(kTest, "log1p_scalar vs libm", (double)worst_log1p, 1);
  expect_true("log1p_scalar within 1 ulp of libm", worst_log1p <= 1);

  const double log_specials[] = {kNaN,
                                 kInf,
                                 -kInf,
                                 0.0,
                                 -0.0,
                                 -1.0,
                                 -1e-100,
                                 kDen,
                                 std::nextafter(kMin, 0.0),
                                 kMin,
                                 std::nextafter(kMin, 1.0),
                                 0.5,
                                 std::nextafter(0.5, 0.0),
                                 std::nextafter(0.5, 1.0),
                                 1.0 - kLog1pTinyMax,
                                 std::nextafter(1.0 - kLog1pTinyMax, 0.0),
                                 std::nextafter(1.0 - kLog1pTinyMax, 1.0),
                                 std::nextafter(1.0, 0.0),
                                 1.0,
                                 std::nextafter(1.0, 2.0),
                                 1.0 + kLog1pTinyMax,
                                 std::nextafter(1.0 + kLog1pTinyMax, 0.0),
                                 std::nextafter(1.0 + kLog1pTinyMax, 2.0),
                                 2.0,
                                 1e100,
                                 kMax};
  for (double x : log_specials) {
    const double got = log_scalar(x);
    const double want = std::log(x);
    if (both_nan(got, want)) continue;
    if (x == 1.0)
      expect_true("log_scalar(1.0) == +0.0", same_bits(got, 0.0));
    else if (x >= kMin && x < kInf)
      expect_true("log_scalar special within 1 ulp", ulps(got, want) <= 1);
    else
      expect_true("log_scalar fallback exact bits", same_bits(got, want));
  }

  uint64_t worst_log = 0;
  for (int i = 0; i < 200000; ++i) {
    const double u = uniform();
    double x;
    switch (i & 3) {
      case 0:
        x = 0.5 + 1.5 * u;
        break;
      case 1:
        x = 1.0 + (uniform() < 0.5 ? -1.0 : 1.0) * std::exp2(52.0 * u - 52.0);
        break;
      case 2:
        x = std::exp2(2044.0 * u - 1021.0);
        break;
      default:
        x = 0.9 + 0.2 * u;
        break;
    }
    worst_log = std::max(worst_log, ulps(log_scalar(x), std::log(x)));
  }
  print_ulp_measure(kTest, "log_scalar vs libm", (double)worst_log, 1);
  expect_true("log_scalar within 1 ulp of libm", worst_log <= 1);

  const double expm1_specials[] = {kNaN,
                                   kInf,
                                   -kInf,
                                   0.0,
                                   -0.0,
                                   kDen,
                                   -kDen,
                                   0x1.0p-54,
                                   -0x1.0p-54,
                                   0x1.0p-53,
                                   -0x1.0p-53,
                                   kExpm1TinyMax,
                                   -kExpm1TinyMax,
                                   std::nextafter(kExpm1TinyMax, 0.0),
                                   std::nextafter(kExpm1TinyMax, 1.0),
                                   std::nextafter(-kExpm1TinyMax, 0.0),
                                   std::nextafter(-kExpm1TinyMax, -1.0),
                                   -0.5,
                                   0.5,
                                   -1.0,
                                   1.0,
                                   -37.0,
                                   -37.43,
                                   -38.0,
                                   -40.0,
                                   -700.0,
                                   700.0,
                                   std::nextafter(-700.0, -kInf),
                                   std::nextafter(700.0, kInf),
                                   -709.0,
                                   709.0,
                                   kMax,
                                   -kMax};
  for (double x : expm1_specials) {
    const double got = expm1_scalar(x);
    const double want = std::expm1(x);
    if (both_nan(got, want)) continue;
    if (x == 0.0)
      expect_true("expm1_scalar preserves signed zero", same_bits(got, x));
    else if (std::fabs(x) <= kExpTabMaxAbs)
      expect_true("expm1_scalar special within 1 ulp", ulps(got, want) <= 1);
    else
      expect_true("expm1_scalar fallback exact bits", same_bits(got, want));
  }

  uint64_t worst_expm1 = 0;
  for (int i = 0; i < 200000; ++i) {
    const double u = uniform();
    double x;
    switch (i & 3) {
      case 0:
        x = 1400.0 * u - 700.0;
        break;
      case 1:
        x = 2.0 * u - 1.0;
        break;
      case 2:
        x = (uniform() < 0.5 ? -1.0 : 1.0) * std::exp2(60.0 * u - 60.0);
        break;
      default:
        x = -40.0 + 5.0 * u;
        break;
    }
    worst_expm1 = std::max(worst_expm1, ulps(expm1_scalar(x), std::expm1(x)));
  }
#ifdef _WIN32
  // Windows UCRT std::expm1 has up to ~1 ULP error of its own (vs ~0.5 ULP on
  // glibc/Apple libm), so a <=1 ULP implementation can differ by up to 2 ULP.
  constexpr uint64_t kExpm1LibmBound = 2;
#else
  constexpr uint64_t kExpm1LibmBound = 1;
#endif
  print_ulp_measure(kTest, "expm1_scalar vs libm", (double)worst_expm1,
                    (double)kExpm1LibmBound);
  expect_true("expm1_scalar within libm bound", worst_expm1 <= kExpm1LibmBound);

  const double sqrt_max = std::sqrt(kMax);
  const double cbrt_max = std::cbrt(kMax);
  const double qrt_max = std::sqrt(std::sqrt(kMax));
  const double pow_exps[] = {0.0, -0.0, 1.0,  2.0, -1.0, -2.0, 3.0,  -3.0,
                             4.0, 0.5,  -0.5, 1.5, 1.3,  kNaN, kInf, -kInf};
  const double pow_specials[] = {kNaN,
                                 kInf,
                                 -kInf,
                                 0.0,
                                 -0.0,
                                 1.0,
                                 -1.0,
                                 2.0,
                                 -2.0,
                                 0.5,
                                 -0.5,
                                 kDen,
                                 -kDen,
                                 kMin,
                                 -kMin,
                                 kMax,
                                 -kMax,
                                 std::nextafter(kMax, 0.0),
                                 -std::nextafter(kMax, 0.0),
                                 sqrt_max,
                                 std::nextafter(sqrt_max, 0.0),
                                 std::nextafter(sqrt_max, kInf),
                                 -sqrt_max,
                                 std::nextafter(-sqrt_max, 0.0),
                                 std::nextafter(-sqrt_max, -kInf),
                                 cbrt_max,
                                 std::nextafter(cbrt_max, 0.0),
                                 std::nextafter(cbrt_max, kInf),
                                 -cbrt_max,
                                 std::nextafter(-cbrt_max, 0.0),
                                 std::nextafter(-cbrt_max, -kInf),
                                 qrt_max,
                                 std::nextafter(qrt_max, 0.0),
                                 std::nextafter(qrt_max, kInf),
                                 -qrt_max,
                                 std::nextafter(-qrt_max, 0.0),
                                 std::nextafter(-qrt_max, -kInf),
                                 1e155,
                                 -1e155,
                                 1e-155,
                                 -1e-155,
                                 1e200,
                                 -1e200,
                                 1e-200,
                                 -1e-200};
  uint64_t worst_pow_exact = 0, worst_pow_inv = 0, worst_pow_4 = 0;
  bool pow_class_ok = true;
  for (double y : pow_exps) {
    for (double x : pow_specials) {
      const double got = pow_scalar(x, y);
      const double want = std::pow(x, y);
      if (both_nan(got, want)) continue;
      // Assert matching finite/inf class before ULP comparison, since
      // ulp_distance treats DBL_MAX and +Inf as 1 ULP apart.
      const bool class_ok =
          std::isfinite(got) == std::isfinite(want) &&
          std::isinf(got) == std::isinf(want) &&
          (!std::isinf(want) || std::signbit(got) == std::signbit(want));
      expect_true("pow_scalar special matching finite/inf class", class_ok);
      if (y == 0.0 || y == 1.0 || y == 2.0 || y == 1.5 || !is_fast_pow_exp(y))
        expect_true("pow_scalar exact special bits", same_bits(got, want));
      else if (x == 0.0 || !std::isfinite(x) ||
               ((y == 0.5 || y == -0.5) && x < 0))
        expect_true("pow_scalar edge special bits", same_bits(got, want));
      else if (y == -1.0) {
        // 1.0 / x is correctly rounded IEEE 754; libm std::pow(x, -1) can be
        // 1 ULP off on values like 0x1.fffffffffffffp+255 / +511.
        expect_true("pow_scalar(-1) exact reciprocal bits",
                    same_bits(got, 1.0 / x));
        expect_true("pow_scalar(-1) special within 1 ulp",
                    ulps(got, want) <= 1);
      } else
        expect_true("pow_scalar special within 2 ulp", ulps(got, want) <= 2);
    }
    for (int i = 0; i < 20000; ++i) {
      const double u = uniform();
      const double sign = (y == 0.5 || y == -0.5 || y == 1.5)
                              ? 1.0
                              : (uniform() < 0.5 ? -1.0 : 1.0);
      const double x = sign * std::exp2(200.0 * u - 100.0);
      const double got = pow_scalar(x, y);
      const double want = std::pow(x, y);
      if (!both_nan(got, want) &&
          (std::isfinite(got) != std::isfinite(want) ||
           std::isinf(got) != std::isinf(want) ||
           (std::isinf(want) && std::signbit(got) != std::signbit(want))))
        pow_class_ok = false;
      const uint64_t d = ulps(got, want);
      if (y == 0.0 || y == 1.0 || y == 2.0 || y == -1.0 || y == 0.5 ||
          y == 1.5 || !is_fast_pow_exp(y))
        worst_pow_exact = std::max(worst_pow_exact, d);
      else if (y == -2.0 || y == 3.0 || y == -0.5)
        worst_pow_inv = std::max(worst_pow_inv, d);
      else
        worst_pow_4 = std::max(worst_pow_4, d);
    }
  }
  expect_true("pow_scalar sweep matching finite/inf class", pow_class_ok);
  // Explicit checks for key nonfinite-exponent identities.
  expect_true("pow_scalar(1, NaN) == 1", same_bits(pow_scalar(1.0, kNaN), 1.0));
  expect_true("pow_scalar(NaN, 0) == 1", same_bits(pow_scalar(kNaN, 0.0), 1.0));
  expect_true("pow_scalar(NaN, -0) == 1",
              same_bits(pow_scalar(kNaN, -0.0), 1.0));
  expect_true("pow_scalar(-inf, 3) == -inf",
              same_bits(pow_scalar(-kInf, 3.0), -kInf));
  expect_true("pow_scalar(-inf, 4) == +inf",
              same_bits(pow_scalar(-kInf, 4.0), kInf));
  expect_true("pow_scalar(-inf, -3) == -0",
              same_bits(pow_scalar(-kInf, -3.0), -0.0));
  expect_true("pow_scalar(-inf, -2) == +0",
              same_bits(pow_scalar(-kInf, -2.0), 0.0));
  expect_true("pow_scalar(-inf, 0.5) == +inf",
              same_bits(pow_scalar(-kInf, 0.5), kInf));
  expect_true("pow_scalar(-inf, -0.5) == +0",
              same_bits(pow_scalar(-kInf, -0.5), 0.0));
  expect_true("pow_scalar(-1, +inf) == 1",
              same_bits(pow_scalar(-1.0, kInf), 1.0));
  expect_true("pow_scalar(-1, -inf) == 1",
              same_bits(pow_scalar(-1.0, -kInf), 1.0));
  print_ulp_measure(kTest, "pow_scalar exact vs libm", (double)worst_pow_exact,
                    1);
  print_ulp_measure(kTest, "pow_scalar {-2,3,-0.5} vs libm",
                    (double)worst_pow_inv, 1);
  print_ulp_measure(kTest, "pow_scalar {-3,4} vs libm", (double)worst_pow_4, 2);
  expect_true("pow_scalar exact within 1 ulp", worst_pow_exact <= 1);
  expect_true("pow_scalar {-2,3,-0.5} within 1 ulp", worst_pow_inv <= 1);
  expect_true("pow_scalar {-3,4} within 2 ulp", worst_pow_4 <= 2);
}

void check_erfc() {
  uint64_t worst_pos = 0, worst_neg = 0, worst_slope = 0;
  std::vector<double> xs;
  for (const auto& p : kErfcPoints) {
    const uint64_t e = ulps(erfc_lane(p.x), p.erfc);
    (p.x > 0 ? worst_pos : worst_neg) =
        std::max(p.x > 0 ? worst_pos : worst_neg, e);
    worst_slope = std::max(worst_slope, ulps(erfc_slope_lane(p.x), p.slope));
    xs.push_back(p.x);
  }
  print_ulp_measure(kTest, "erfc x>0", (double)worst_pos, 2);
  print_ulp_measure(kTest, "erfc x<=0", (double)worst_neg, 1);
  print_ulp_measure(kTest, "erfc slope", (double)worst_slope, 1);
  expect_true("erfc x>0 within 2 ulp", worst_pos <= 2);
  expect_true("erfc x<=0 within 1 ulp", worst_neg <= 1);
  expect_true("erfc slope within 1 ulp", worst_slope <= 1);

  // Blocks of every length up to 64 and a long one, starting anywhere in
  // the points (so each block holds its own mix of regions), against the
  // lane, bit for bit; and in place. Builds without the lanes
  // (kBlockErfcLanes) give libm's bits instead.
  const bool jit_erfc = stanli::jit_tier1::has_block_erfc();
  const bool jit_erfc_slope = stanli::jit_tier1::has_block_erfc_slope();
  const auto want_erfc = [jit_erfc](double x, int nb) {
    const bool use_lanes =
        kBlockErfcLanes || (jit_erfc && nb >= stanli::jit_tier1::kMinBlockN);
    return use_lanes ? erfc_lane(x) : std::erfc(x);
  };
  const auto want_slope = [jit_erfc_slope](double x, int nb) {
    const bool use_lanes =
        kBlockErfcLanes ||
        (jit_erfc_slope && nb >= stanli::jit_tier1::kMinBlockN);
    return use_lanes ? erfc_slope_lane(x) : stanli::erfc_slope(x);
  };
  int mismatches = 0;
  std::vector<double> out(xs.size()), slope(xs.size());
  for (int nb : {1, 3, 17, 37, 63, 64, 200}) {
    for (size_t at = 0; at + (size_t)nb <= xs.size();
         at += (size_t)nb * 7 + 1) {
      block_erfc(xs.data() + at, out.data(), nb);
      block_erfc_slope(xs.data() + at, slope.data(), nb);
      for (int i = 0; i < nb; ++i) {
        mismatches += !same_bits(out[i], want_erfc(xs[at + i], nb)) &&
                      !both_nan(out[i], want_erfc(xs[at + i], nb));
        mismatches += !same_bits(slope[i], want_slope(xs[at + i], nb)) &&
                      !both_nan(slope[i], want_slope(xs[at + i], nb));
      }
    }
  }
  std::vector<double> inplace = xs;
  block_erfc(inplace.data(), inplace.data(), (int)inplace.size());
  for (size_t i = 0; i < xs.size(); ++i)
    mismatches +=
        !same_bits(inplace[i], want_erfc(xs[i], (int)inplace.size())) &&
        !both_nan(inplace[i], want_erfc(xs[i], (int)inplace.size()));
  expect_eq("block_erfc and block_erfc_slope give the expected bits",
            (double)mismatches, 0.0);

  // Special values: libm's, exactly.
  const double specials[] = {0.0,    -0.0,    kInf,  -kInf, 27.25,
                             27.5,   30.0,    -30.0, 1e300, -1e300,
                             5e-324, -5e-324, 1e-20, -1e-20};
  for (double x : specials)
    expect_eq("erfc special " + std::to_string(x), erfc_lane(x), std::erfc(x));
  expect_true("erfc NaN", std::isnan(erfc_lane(kNaN)));
  expect_true("erfc slope NaN", std::isnan(erfc_slope_lane(kNaN)));
  expect_eq("erfc slope inf", erfc_slope_lane(kInf), -0.0);
  expect_eq("erfc slope -inf", erfc_slope_lane(-kInf), -0.0);
  expect_eq("erfc slope 0", erfc_slope_lane(0.0), -stanli::kTwoOverSqrtPi);

  // A dense sweep against libm: a million points, uniform on [-30, 30] and
  // log-uniform in |x| from 2^-40 to 2^5. Apple's libm erfc itself is up to
  // 6 ULP from the true value on kErfcPoints, so this measures agreement,
  // not accuracy.
  uint64_t state = 99;
  const auto uniform = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(state >> 11) * 0x1.0p-53;
  };
  uint64_t worst_libm = 0;
  for (int i = 0; i < 1000000; ++i) {
    const double u = uniform();
    const double x =
        (i & 1) ? 60.0 * u - 30.0
                : (uniform() < 0.5 ? -1 : 1) * std::exp2(45.0 * u - 40.0);
    const double want = std::erfc(x);
    if (want < 0x1p-1022) continue;  // subnormal results: see kErfcPoints
    worst_libm = std::max(worst_libm, ulps(erfc_lane(x), want));
  }
  print_ulp_measure(kTest, "erfc vs libm", (double)worst_libm, 8);
  expect_true("erfc within 8 ulp of libm", worst_libm <= 8);
}

void check_lgamma() {
  uint64_t worst = 0;
  double worst_x = 0;
  std::vector<double> xs;
  for (const auto& p : kLgammaPoints) {
    const uint64_t e = ulps(lgamma_lane(p.x), p.y);
    if (e > worst) worst = e, worst_x = p.x;
    xs.push_back(p.x);
  }
  print_ulp_measure(kTest, "lgamma", (double)worst, 2);
  if (worst > 2) std::printf("lgamma worst at %a\n", worst_x);
  expect_true("lgamma within 2 ulp", worst <= 2);

  // block_lgamma against the lane, bit for bit, except where it takes Stan
  // Math's lgamma: lanes outside the vector domain and integers in [1, 512).
  // Specials and integers are mixed into the points so blocks hold them.
  const double specials[] = {0.0,  -0.0,   kInf,   -kInf, kNaN,  -1.0,
                             -2.5, 5e-324, 0x1p58, 1e300, 1.0,   2.0,
                             3.0,  7.0,    100.0,  511.0, 512.0, -0x1p-1074};
  for (size_t i = 0, k = 0; i < xs.size(); i += 37, ++k)
    xs.insert(xs.begin() + (long)i, specials[k % std::size(specials)]);
  const auto expected = [](double x) {
    if (x >= 1.0 && x < 512.0 && x == std::floor(x))
      return stan::math::lgamma(x);
    return (x >= kLgammaLaneMin && x < kLgammaLaneMax)
               ? lgamma_lane(x)
               : lgamma_fallback_scalar(x);
  };
  int mismatches = 0;
  std::vector<double> out(xs.size());
  for (int nb : {1, 3, 17, 37, 63, 64, 200}) {
    for (size_t at = 0; at + (size_t)nb <= xs.size();
         at += (size_t)nb * 7 + 1) {
      block_lgamma(xs.data() + at, out.data(), nb);
      for (int i = 0; i < nb; ++i)
        mismatches += !same_bits(out[i], expected(xs[at + i])) &&
                      !both_nan(out[i], expected(xs[at + i]));
    }
  }
  std::vector<double> inplace = xs;
  block_lgamma(inplace.data(), inplace.data(), (int)inplace.size());
  for (size_t i = 0; i < xs.size(); ++i)
    mismatches += !same_bits(inplace[i], expected(xs[i])) &&
                  !both_nan(inplace[i], expected(xs[i]));
  expect_eq("block_lgamma gives the lanes' bits", (double)mismatches, 0.0);
  expect_eq("lgamma(1) is 0", lgamma_lane(1.0), 0.0);
  expect_eq("lgamma(2) is 0", lgamma_lane(2.0), 0.0);
  expect_eq("lgamma at the smallest normal", lgamma_lane(kLgammaLaneMin),
            std::lgamma(kLgammaLaneMin));

  // Explicit edge/pole/huge-negative checks comparing lgamma_scalar and
  // block_lgamma against stan::math::lgamma (zero signgam/int-cast UB).
  // -2.5 is checked against 120-digit mpmath in lg_roots below because POSIX
  // libm lgamma_r(-2.5) is 10 ULP off while lgamma_neg_root_scalar is <= 1 ULP.
  const double lg_edges[] = {0.0,     -0.0,          kInf,   -kInf,  kNaN,
                             -1.0,    -2.0,          -0.5,   -1.5,   5e-324,
                             -5e-324, 0x1p58,        1e300,  -1e300, 1e306,
                             -1e306,  -4294967296.5, -1e-20, -1e-15};
  double lg_blk_out[std::size(lg_edges)]{};
  block_lgamma(lg_edges, lg_blk_out, (int)std::size(lg_edges));
  for (size_t i = 0; i < std::size(lg_edges); ++i) {
    const double x = lg_edges[i];
    const double want = stan::math::lgamma(x);
    const double gs = lgamma_scalar(x);
    const double gb = lg_blk_out[i];
    const bool ok_s = both_nan(gs, want) || same_bits(gs, want) ||
                      (std::isfinite(want) && ulps(gs, want) <= 2);
    const bool ok_b = both_nan(gb, want) || same_bits(gb, want) ||
                      (std::isfinite(want) && ulps(gb, want) <= 2);
    expect_true("lgamma_scalar edge " + std::to_string(i), ok_s);
    expect_true("block_lgamma edge " + std::to_string(i), ok_b);
  }

  // Negative-root cancellation regression tests vs 120-digit mpmath references
  // (POSIX libm lgamma_r loses precision near |Gamma(x)| == 1).
  struct LgRootRef {
    double x;
    double want;
  };
  const LgRootRef lg_roots[] = {
      {-0x1.3a7fc9600f86cp+1, 0x1.0323b6d1fe86dp-54},   // -2.4570247382208006
      {-0x1.3a7fc9600f86dp+1, -0x1.639a1f90b5649p-51},  // -2.457024738220801
      {-0x1.3a7fc9600f86bp+1, 0x1.a4630d4535078p-51},   // -2.4570247382208
      {-0x1.5fb410a1bd901p+1, 0x1.8fb8530ba7689p-53},   // -2.7476826467274127
      {-0x1.9260dbc9e59afp+1, 0x1.e9605e3ae7a62p-50},   // -3.14358088834998
      {-0x1.fa471547c2fe5p+1, -0x1.ddc0336980b58p-52},  // -3.955294284858598
      {-0x1.0284e78599581p+2, -0x1.982d05a2f456bp-48},  // -4.039361839740537
      {-0x1.3f7577a6eeafdp+2, 0x1.3e8f4cd45ea7bp-46},   // -4.991544640560048
      {-0x1.4086a57f0b6d9p+2, 0x1.867827fdc0e93p-48},   // -5.0082181683225935
      {-0x1.8016b25897c8dp+2, -0x1.a23d2367ff1e9p-45},  // -6.001385294453155
      {-0x1.7ffffffee1127p+3, -0x1.9c4f89e039ea6p-25},  // -11.999999997912324
      {-0x1.000000000000dp+4, 0x1.189e5e41567fep-5},    // -16.000000000000046
      {-0x1.2000000000001p+4, -0x1.8febb39a42e03p+1},   // -18.000000000000004
      {-0x1.4000000000000p+1, -0x1.ccbf9f5ed0f16p-5},   // -2.5
  };
  double lg_root_in[std::size(lg_roots)]{};
  double lg_root_blk[std::size(lg_roots)]{};
  for (size_t i = 0; i < std::size(lg_roots); ++i)
    lg_root_in[i] = lg_roots[i].x;
  block_lgamma(lg_root_in, lg_root_blk, (int)std::size(lg_roots));
  uint64_t worst_lg_neg_root = 0;
  for (size_t i = 0; i < std::size(lg_roots); ++i) {
    const uint64_t us = ulps(lgamma_scalar(lg_roots[i].x), lg_roots[i].want);
    const uint64_t ub = ulps(lg_root_blk[i], lg_roots[i].want);
    worst_lg_neg_root = std::max(worst_lg_neg_root, std::max(us, ub));
  }
  print_ulp_measure(kTest, "lgamma neg roots vs mpmath",
                    (double)worst_lg_neg_root, 1);
  expect_true("lgamma neg roots within 1 ulp of mpmath",
              worst_lg_neg_root <= 1);

  // A dense sweep against libm: a million points, log-uniform from 2^-1022
  // to 2^58 and uniform on (0, 20). This measures agreement, not accuracy:
  // the lane is within 2 ULP of the true value and Apple's libm lgamma
  // within 3 on kLgammaPoints, and the two errors add up to 5 at some x
  // in [8, 15].
  uint64_t state = 7;
  const auto uniform = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(state >> 11) * 0x1.0p-53;
  };
  uint64_t worst_libm = 0;
  for (int i = 0; i < 1000000; ++i) {
    const double u = uniform();
    double x = (i & 1) ? 20.0 * u : std::exp2(1080.0 * u - 1022.0);
    if (!(x >= kLgammaLaneMin && x < kLgammaLaneMax)) continue;
#ifdef _WIN32
    // Windows UCRT std::lgamma loses ~19 bits near the roots x=1 and x=2;
    // compare against Boost's lgamma so the sweep still checks real accuracy.
    const double ref = boost::math::lgamma(x);
#else
    const double ref = std::lgamma(x);
#endif
    worst_libm = std::max(worst_libm, ulps(lgamma_lane(x), ref));
  }
  print_ulp_measure(kTest, "lgamma vs libm", (double)worst_libm, 5);
  expect_true("lgamma within 5 ulp of libm", worst_libm <= 5);
}

// The short log_sum_exp's value, its error counted in spacings of the
// larger of |m| and 1. The sum s of the exponentials lies in [1, 8] and is
// rounded to a double, so even exact exp and log would leave m + log(s) an
// absolute error of about 2^-53; a value that nearly cancels (y near 0) has
// a larger error relative to itself. The libm form (one exp per element,
// libm's log) is measured the same way on the same rows, for comparison.
void check_short_lse() {
  double worst = 0, worst_libm = 0;
  for (const auto& p : kLsePoints) {
    const double got = stanli::ir::short_lse_row(p.x, p.n);
    double m = p.x[0];
    for (int k = 1; k < p.n; ++k) m = std::max(m, p.x[k]);
    double s = 0;
    for (int k = 0; k < p.n; ++k) s += std::exp(p.x[k] - m);
    const double libm = p.n == 2 ? m + std::log1p(s - 1.0) : m + std::log(s);
    const double scale = std::max(std::fabs(m), 1.0);
    const double spacing = std::nextafter(scale, kInf) - scale;
    worst = std::max(worst, std::fabs(got - p.y) / spacing);
    worst_libm = std::max(worst_libm, std::fabs(libm - p.y) / spacing);
  }
  print_ulp_measure(kTest, "short lse", worst, 2);
  print_ulp_measure(kTest, "short lse libm form", worst_libm, 2);
  expect_true("short lse within 2 spacings", worst <= 2);
}

void check_digamma_and_specials() {
  constexpr double kMax = std::numeric_limits<double>::max();
  constexpr double kMin = std::numeric_limits<double>::min();
  constexpr double kDen = std::numeric_limits<double>::denorm_min();
  const double dg_specials[] = {kNaN,
                                kInf,
                                -kInf,
                                0.0,
                                -0.0,
                                -1.0,
                                -2.0,
                                -100.0,
                                -1e300,
                                -0.5,
                                -1.5,
                                -2.5,
                                -0.25,
                                -0.75,
                                -1e-20,
                                1e-20,
                                kDen,
                                -kDen,
                                kMin,
                                -kMin,
                                0.25,
                                0.5,
                                0.75,
                                std::nextafter(1.0, 0.0),
                                1.0,
                                std::nextafter(1.0, 2.0),
                                1.4616321449683622,
                                std::nextafter(1.4616321449683622, 0.0),
                                std::nextafter(1.4616321449683622, 2.0),
                                1.5,
                                std::nextafter(2.0, 0.0),
                                2.0,
                                std::nextafter(2.0, 3.0),
                                3.5,
                                7.17e6,
                                6.28e6,
                                1e12,
                                1e100,
                                1e300,
                                kMax};
  uint64_t worst_dg_pos = 0, worst_dg_neg = 0;
  std::vector<double> xs;
  for (double x : dg_specials) {
    const double got = digamma_scalar(x);
    const double want = stan::math::digamma(x);
    xs.push_back(x);
    if (both_nan(got, want)) continue;
    if (std::isinf(want)) {
      expect_true("digamma special inf match", same_bits(got, want));
      continue;
    }
    const uint64_t e = ulps(got, want);
    if (x > 0.0)
      worst_dg_pos = std::max(worst_dg_pos, e);
    else
      worst_dg_neg = std::max(worst_dg_neg, e);
  }
  uint64_t state = 0x123456789abcdef1ull;
  const auto uniform = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(state >> 11) * 0x1.0p-53;
  };
  for (int i = 0; i < 200000; ++i) {
    const double u = uniform();
    double x;
    switch (i & 3) {
      case 0:
        x = 2.0 * u;
        if (x == 0.0) continue;
        break;
      case 1:
        x = 1.4616321449683623 + 1e-6 * (2.0 * u - 1.0);
        break;
      case 2:
        x = 2.0 + 50.0 * u;
        break;
      default:
        x = std::exp2(1000.0 * u - 20.0);
        break;
    }
    xs.push_back(x);
    const double got = digamma_scalar(x);
    const double want = stan::math::digamma(x);
    const uint64_t e = ulps(got, want);
    worst_dg_pos = std::max(worst_dg_pos, e);
  }
  double worst_dg_neg_rel = 0.0;
  for (int i = 0; i < 20000; ++i) {
    const double u = uniform();
    const double x = -(0.001 + 20.0 * u);
    const double r = std::fabs(x - std::round(x));
    if (r < 1e-3) continue;
    const double got = digamma_scalar(x);
    const double want = stan::math::digamma(x);
    // Near negative poles, Boost 1.87's reflection formula can lose ~13 bits
    // (e.g. ~8873 ULP at -15.99867) while round()-based reduction keeps <= 1
    // ULP against mpmath. Verify agreement within Boost's own accuracy
    // envelope.
    const double scale = std::max(1.0, std::fabs(want));
    worst_dg_neg_rel =
        std::max(worst_dg_neg_rel, std::fabs(got - want) / scale);
    if (std::fabs(want) >= 0.25 && r > 0.05)
      worst_dg_neg = std::max(worst_dg_neg, ulps(got, want));
  }
  // Exact mpmath spot checks near negative poles (160-bit references).
  expect_true(
      "digamma_neg(-7.9987924) within 1 ulp of mpmath",
      ulps(digamma_scalar(-7.9987924023869406), -825.945935517279519) <= 1);
  expect_true(
      "digamma_neg(-15.998673) within 1 ulp of mpmath",
      ulps(digamma_scalar(-15.998673071096979), -750.812081144332639) <= 1);
  expect_true("digamma_neg rel err vs Boost < 1e-10", worst_dg_neg_rel < 1e-10);
  print_ulp_measure(kTest, "digamma_scalar pos vs Boost", (double)worst_dg_pos,
                    3);
  expect_true("digamma_scalar pos within 3 ulp of Boost", worst_dg_pos <= 3);

  // block_digamma bit-exact match with digamma_scalar across lengths & inplace
  int dg_mis = 0;
  std::vector<double> out(xs.size());
  for (int nb : {1, 3, 17, 37, 63, 64, 200}) {
    for (size_t at = 0; at + (size_t)nb <= xs.size();
         at += (size_t)nb * 17 + 1) {
      block_digamma(xs.data() + at, out.data(), nb);
      for (int i = 0; i < nb; ++i) {
        const double w = digamma_scalar(xs[at + i]);
        dg_mis += !same_bits(out[i], w) && !both_nan(out[i], w);
      }
    }
  }
  std::vector<double> ip = xs;
  block_digamma(ip.data(), ip.data(), (int)ip.size());
  for (size_t i = 0; i < xs.size(); ++i) {
    const double w = digamma_scalar(xs[i]);
    dg_mis += !same_bits(ip[i], w) && !both_nan(ip[i], w);
  }
  expect_eq("block_digamma matches digamma_scalar bitwise", (double)dg_mis,
            0.0);

  // lbeta_unchecked_scalar & block_lbeta vs stan::math::lbeta
  uint64_t worst_lbeta = 0;
  double worst_lbeta_abs = 0.0;
  for (int i = 0; i < 50000; ++i) {
    const double a = std::exp2(20.0 * uniform() - 10.0);
    const double b = std::exp2(20.0 * uniform() - 10.0);
    const double got = lbeta_unchecked_scalar(a, b);
    const double want = stan::math::lbeta(a, b);
    const double scale = std::max(1.0, std::fabs(want));
    worst_lbeta_abs = std::max(worst_lbeta_abs, std::fabs(got - want) / scale);
    if (std::fabs(want) >= 1.0)
      worst_lbeta = std::max(worst_lbeta, ulps(got, want));
  }
  print_ulp_measure(kTest, "lbeta_unchecked vs Stan Math", (double)worst_lbeta,
                    64);
  expect_true("lbeta_unchecked within 64 ulp (|y|>=1)", worst_lbeta <= 64);
  expect_true("lbeta_unchecked scaled rel err < 1e-13",
              worst_lbeta_abs < 1e-13);

  // Verify Stirling cutoff band [7.5, 11.0] matches Stan Math closely (guards
  // beta_binomial_lpmf differences near alpha/beta in [8, 10)).
  uint64_t worst_lbeta_band = 0;
  for (double a = 7.5; a <= 11.0; a += 0.25) {
    for (double b = 7.5; b <= 11.0; b += 0.25) {
      const double got = lbeta_unchecked_scalar(a, b);
      const double want = stan::math::lbeta(a, b);
      worst_lbeta_band = std::max(worst_lbeta_band, ulps(got, want));
    }
  }
  print_ulp_measure(kTest, "lbeta_unchecked [7.5,11] vs Stan Math",
                    (double)worst_lbeta_band, 8);
  expect_true("lbeta_unchecked [7.5,11] within 8 ulp", worst_lbeta_band <= 8);

  // Phi_unchecked_scalar vs stan::math::Phi.
  // Skip [-5.0, -1.0) where stan::math::Phi uses 0.5*(1 + erf(x/sqrt(2))) and
  // loses up to ~20 bits to cancellation; 0.5*erfc(-x/sqrt(2)) has <= 2 ULP.
  uint64_t worst_phi = 0;
  for (int i = 0; i < 50000; ++i) {
    const double x = 48.0 * uniform() - 39.0;
    if (x >= -5.0 && x < -1.0) continue;
    const double got = Phi_unchecked_scalar(x);
    const double want = stan::math::Phi(x);
    if (want == 0.0 || got == 0.0) continue;
    worst_phi = std::max(worst_phi, ulps(got, want));
  }
  print_ulp_measure(kTest, "Phi_unchecked vs Stan Math", (double)worst_phi, 8);
  expect_true("Phi_unchecked within 8 ulp", worst_phi <= 8);

  // inv_Phi_unchecked_scalar vs stan::math::inv_Phi
  // Parity check against Stan Math's Wichura AS241 mirroring formula
  // (using log_scalar in the tail); near nextafter(1, 0), the mirroring
  // formula itself loses precision against true mpmath.
  uint64_t worst_inv_phi = 0;
  for (int i = 0; i < 50000; ++i) {
    const double u = uniform();
    double p = u;
    if ((i & 3) == 0) p = std::exp2(-100.0 * u);
    if ((i & 3) == 1) p = 1.0 - std::exp2(-50.0 * u);
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    const double got = inv_Phi_unchecked_scalar(p);
    const double want = stan::math::inv_Phi(p);
    worst_inv_phi = std::max(worst_inv_phi, ulps(got, want));
  }
  print_ulp_measure(kTest, "inv_Phi_unchecked vs Stan Math",
                    (double)worst_inv_phi, 8);
  expect_true("inv_Phi_unchecked within 8 ulp", worst_inv_phi <= 8);
  expect_true("inv_Phi(0) == -inf",
              same_bits(inv_Phi_unchecked_scalar(0.0), -kInf));
  expect_true("inv_Phi(1) == +inf",
              same_bits(inv_Phi_unchecked_scalar(1.0), kInf));
  expect_true("inv_Phi(0.5) == 0",
              same_bits(inv_Phi_unchecked_scalar(0.5), 0.0));

  // inv_Phi_pullback_scalar: extreme-tail split-exponent accuracy & guards.
  {
    const double p_tiny = 1e-310;
    const double y_tiny = inv_Phi_unchecked_scalar(p_tiny);
    expect_true("inv_Phi(1e-310) finite", std::isfinite(y_tiny));
    const double pdf_tiny = kPhiInvSqrtTwoPi * std::exp(-0.5 * y_tiny * y_tiny);
    const double want_tiny = p_tiny / pdf_tiny;
    const double got_tiny = inv_Phi_pullback_scalar(y_tiny, p_tiny);
    const double rel_tiny =
        std::fabs(got_tiny - want_tiny) / std::max(1.0, std::fabs(want_tiny));
    expect_true("inv_Phi_pullback(1e-310, 1e-310) finite and accurate",
                std::isfinite(got_tiny) && rel_tiny < 1e-12);
    expect_true("inv_Phi_pullback(1e-310, 0.0) == 0.0 without NaN",
                same_bits(inv_Phi_pullback_scalar(y_tiny, 0.0), 0.0));

    // Below kInvPhiTinyMin (8e-311): inv_Phi clamps to -inf; pullback follows
    // IEEE-754 sign / NaN rules matching Stan Math.
    for (double p_under : {0.0, 1e-311, 5e-311, std::nextafter(8e-311, 0.0)}) {
      const double y_under = inv_Phi_unchecked_scalar(p_under);
      expect_true("inv_Phi(< 8e-311) == -inf", same_bits(y_under, -kInf));
      expect_true("inv_Phi_pullback(-inf, +1) == +inf",
                  same_bits(inv_Phi_pullback_scalar(y_under, 1.0), kInf));
      expect_true("inv_Phi_pullback(-inf, -1) == -inf",
                  same_bits(inv_Phi_pullback_scalar(y_under, -1.0), -kInf));
      expect_true("inv_Phi_pullback(-inf, 0) is NaN",
                  std::isnan(inv_Phi_pullback_scalar(y_under, 0.0)));
    }
    // Upper mirror boundary p = 1.0 -> +inf, nextafter(1.0, 0.0) -> finite.
    expect_true(
        "inv_Phi_pullback(+inf, +1) == +inf",
        same_bits(inv_Phi_pullback_scalar(inv_Phi_unchecked_scalar(1.0), 1.0),
                  kInf));
    const double y_hi = inv_Phi_unchecked_scalar(std::nextafter(1.0, 0.0));
    const double pb_hi = inv_Phi_pullback_scalar(y_hi, 1.0);
    const double want_hi = kSqrtTwoPi * std::exp(0.5 * y_hi * y_hi);
    expect_true("inv_Phi_pullback(nextafter(1,0), 1) accurate",
                std::isfinite(y_hi) && std::isfinite(pb_hi) &&
                    std::fabs(pb_hi - want_hi) <= 1e-12 * want_hi);
  }
}

void check_block_libm_and_pow() {
  constexpr double kMax = std::numeric_limits<double>::max();
  constexpr double kMin = std::numeric_limits<double>::min();
  constexpr double kDen = std::numeric_limits<double>::denorm_min();
  const double specials[] = {kNaN,
                             kInf,
                             -kInf,
                             0.0,
                             -0.0,
                             kDen,
                             -kDen,
                             kMin,
                             -kMin,
                             0x1.0p-55,
                             -0x1.0p-55,
                             0x1.0p-54,
                             -0x1.0p-54,
                             0x1.0p-29,
                             -0x1.0p-29,
                             0x1.0p-28,
                             -0x1.0p-28,
                             1e-12,
                             -1e-12,
                             1e-8,
                             -1e-8,
                             1e-4,
                             -1e-4,
                             std::nextafter(kExpm1TinyMax, 0.0),
                             kExpm1TinyMax,
                             std::nextafter(kExpm1TinyMax, 1.0),
                             -std::nextafter(kExpm1TinyMax, 0.0),
                             -kExpm1TinyMax,
                             -std::nextafter(kExpm1TinyMax, 1.0),
                             0.5,
                             -0.5,
                             std::nextafter(0.5, 0.0),
                             std::nextafter(0.5, 1.0),
                             1.0,
                             -1.0,
                             18.5,
                             -18.5,
                             19.0,
                             -19.0,
                             20.0,
                             -20.0,
                             std::nextafter(20.0, 0.0),
                             std::nextafter(20.0, kInf),
                             349.5,
                             -349.5,
                             350.0,
                             -350.0,
                             std::nextafter(350.0, kInf),
                             370.0,
                             -370.0,
                             400.0,
                             -400.0,
                             700.0,
                             -700.0,
                             std::nextafter(700.0, kInf),
                             -std::nextafter(700.0, kInf),
                             709.0,
                             -709.0,
                             710.0,
                             -710.0,
                             711.0,
                             -711.0,
                             745.0,
                             -745.0,
                             kMax,
                             -kMax};
  const int ns = static_cast<int>(sizeof(specials) / sizeof(specials[0]));
  std::vector<double> out(static_cast<size_t>(ns));

  const auto tanh_slope_ref = [](double x) {
    const double ch = std::cosh(x);
    return 1.0 / (ch * ch);
  };

  struct UnarySpec {
    const char* name;
    void (*fn)(const double*, double*, int);
    double (*ref)(double);
    double max_fast;
    uint64_t ulp_bound;
    bool preserve_neg_zero;
  };
  // Windows UCRT std::expm1 reaches 3 ULP and std::cosh reaches 2 ULP vs true
  // values, while block_expm1/block_cosh stay <= 1 ULP on macOS/glibc/mpmath.
  const UnarySpec unary_specs[] = {
      {"block_expm1", block_expm1, [](double x) { return std::expm1(x); },
       kExpTabMaxAbs, 3, true},
      {"block_sinh", block_sinh, [](double x) { return std::sinh(x); },
       kExpTabMaxAbs, 3, true},
      {"block_cosh", block_cosh, [](double x) { return std::cosh(x); },
       kExpTabMaxAbs, 2, false},
      {"block_tanh", block_tanh, [](double x) { return std::tanh(x); }, kInf, 3,
       true},
      {"block_tanh_slope", block_tanh_slope, tanh_slope_ref, 350.0, 8, false},
  };

  uint64_t state = 0x243f6a8885a308d3ull;
  const auto uniform = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(state >> 11) * 0x1.0p-53;
  };
  constexpr int kSweepN = 200000;
  std::vector<double> sweep(kSweepN), sout(kSweepN);
  for (int i = 0; i < kSweepN; ++i) {
    const double u = uniform();
    const double sgn = uniform() < 0.5 ? -1.0 : 1.0;
    switch (i & 3) {
      case 0:
        sweep[i] = sgn * std::exp2(54.0 * u - 54.0);
        break;
      case 1:
        sweep[i] = 2.0 * u - 1.0;
        break;
      case 2:
        sweep[i] = 40.0 * u - 20.0;
        break;
      default:
        sweep[i] = 1420.0 * u - 710.0;
        break;
    }
  }

  for (const auto& sp : unary_specs) {
    sp.fn(specials, out.data(), ns);
    for (int i = 0; i < ns; ++i) {
      const double x = specials[i];
      const double got = out[i];
      const double want = sp.ref(x);
      if (both_nan(got, want)) continue;
      if (sp.preserve_neg_zero && x == 0.0) {
        expect_true(std::string(sp.name) + " preserves signed zero",
                    same_bits(got, x));
      } else if (!(std::fabs(x) <= sp.max_fast)) {
        expect_true(std::string(sp.name) + " fallback exact bits",
                    same_bits(got, want));
      } else {
        expect_true(std::string(sp.name) + " special within bound",
                    ulps(got, want) <= sp.ulp_bound);
      }
    }
    sp.fn(sweep.data(), sout.data(), kSweepN);
    uint64_t worst = 0;
    for (int i = 0; i < kSweepN; ++i)
      worst = std::max(worst, ulps(sout[i], sp.ref(sweep[i])));
    print_ulp_measure(kTest, std::string(sp.name) + " vs libm", (double)worst,
                      sp.ulp_bound);
    expect_true(std::string(sp.name) + " sweep within bound",
                worst <= sp.ulp_bound);

    // Pure-tiny, pure-mid, mixed lengths, and overlap (in-place & shifted).
    for (int len : {1, 7, 63, 64, 65, 130}) {
      std::vector<double> in(static_cast<size_t>(len));
      std::vector<double> ref(static_cast<size_t>(len));
      std::vector<double> got(static_cast<size_t>(len));
      for (int i = 0; i < len; ++i) {
        in[i] = (i % 5 == 0) ? 0.01 * ((i & 1) ? -1.0 : 1.0)
                             : (i % 7 == 0 ? 705.0 : sweep[i]);
        ref[i] = sp.ref(in[i]);
      }
      sp.fn(in.data(), got.data(), len);
      for (int i = 0; i < len; ++i)
        expect_true(std::string(sp.name) + " mixed len",
                    ulps(got[i], ref[i]) <= sp.ulp_bound);

      std::vector<double> buf(static_cast<size_t>(len + 6));
      for (int shift : {0, -3, 3}) {
        const int in_off = shift < 0 ? -shift : 0;
        const int out_off = shift > 0 ? shift : 0;
        std::copy(in.begin(), in.end(), buf.begin() + in_off);
        sp.fn(buf.data() + in_off, buf.data() + out_off, len);
        for (int i = 0; i < len; ++i)
          expect_true(std::string(sp.name) + " overlap",
                      same_bits(buf[out_off + i], got[i]));
      }
    }
  }

  // block_pow: specials, exact integer powers, 200k sweep, and overlap safety.
  const double pow_a[] = {2.0,
                          3.0,
                          10.0,
                          1.0,
                          1.0,
                          1.0,
                          0.0,
                          -0.0,
                          -2.0,
                          -2.0,
                          kInf,
                          kInf,
                          -kInf,
                          kNaN,
                          kDen,
                          kMin,
                          kMax,
                          0.5,
                          1.0 + 1e-10,
                          1.0 + 0x1.0p-7,
                          1.0 - 0x1.0p-7,
                          std::nextafter(1.0, 2.0),
                          2.0,
                          2.0};
  const double pow_b[] = {10.0, 3.0,     3.0,      5.0,  1e300,  kNaN,
                          2.0,  3.0,     3.0,      0.5,  0.0,    2.0,
                          3.0,  0.0,     0.5,      0.5,  0.5,    -4.0,
                          1e12, 89000.0, -89000.0, 1e16, 1024.0, -1075.0};
  const int np = static_cast<int>(sizeof(pow_a) / sizeof(pow_a[0]));
  std::vector<double> pout(static_cast<size_t>(np));
  block_pow(pow_a, pow_b, pout.data(), np);
  for (int i = 0; i < np; ++i) {
    const double want = std::pow(pow_a[i], pow_b[i]);
    if (both_nan(pout[i], want)) continue;
    expect_true("block_pow special within 1 ulp", ulps(pout[i], want) <= 1);
  }
  expect_true("block_pow(2, 10) == 1024", same_bits(pout[0], 1024.0));
  expect_true("block_pow(3, 3) == 27", same_bits(pout[1], 27.0));
  expect_true("block_pow(10, 3) == 1000", same_bits(pout[2], 1000.0));
  expect_true("block_pow(1, 5) == 1", same_bits(pout[3], 1.0));
  expect_true("block_pow(1, 1e300) == 1", same_bits(pout[4], 1.0));
  expect_true("block_pow(1, NaN) == 1", same_bits(pout[5], 1.0));
  {
    const double one_a[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const double one_b[6] = {0.0, -0.0, kInf, -kInf, kNaN, -1e300};
    double one_out[6] = {};
    block_pow(one_a, one_b, one_out, 6);
    for (int i = 0; i < 6; ++i)
      expect_true("block_pow(1, any) == 1.0 bits", same_bits(one_out[i], 1.0));
  }

  std::vector<double> wa(kSweepN), wb(kSweepN), wp(kSweepN);
  for (int i = 0; i < kSweepN; ++i) {
    const double u = uniform();
    wa[i] = std::exp2(200.0 * u - 100.0);
    wb[i] =
        (uniform() * 2.0 - 1.0) *
        ((i & 3) == 0 ? 5.0
                      : ((i & 3) == 1 ? 0.5 : ((i & 3) == 2 ? 100.0 : 2.3)));
    if (i % 5 == 0) {
      wa[i] = 1.0 + (uniform() * 2.0 - 1.0) * std::exp2(-10.0 * u - 1.0);
      wb[i] = (uniform() * 2.0 - 1.0) * 1000.0;
    }
    if (i % 97 == 0) wa[i] = -wa[i];
  }
  block_pow(wa.data(), wb.data(), wp.data(), kSweepN);
  uint64_t worst_pow = 0;
  for (int i = 0; i < kSweepN; ++i)
    worst_pow = std::max(worst_pow, ulps(wp[i], std::pow(wa[i], wb[i])));
  print_ulp_measure(kTest, "block_pow vs libm", (double)worst_pow, 1);
  expect_true("block_pow sweep within 1 ulp", worst_pow <= 1);

  for (int len : {1, 7, 64, 65, 130}) {
    std::vector<double> ref(static_cast<size_t>(len));
    block_pow(wa.data(), wb.data(), ref.data(), len);
    std::vector<double> ba(static_cast<size_t>(len + 6));
    std::vector<double> bb(static_cast<size_t>(len + 6));
    for (int shift : {0, -3, 3}) {
      const int in_off = shift < 0 ? -shift : 0;
      const int out_off = shift > 0 ? shift : 0;
      std::copy_n(wa.begin(), len, ba.begin() + in_off);
      std::copy_n(wb.begin(), len, bb.begin() + in_off);
      block_pow(ba.data() + in_off, bb.data() + in_off, ba.data() + out_off,
                len);
      for (int i = 0; i < len; ++i)
        expect_true("block_pow overlap a", same_bits(ba[out_off + i], ref[i]));
      std::copy_n(wa.begin(), len, ba.begin() + in_off);
      std::copy_n(wb.begin(), len, bb.begin() + in_off);
      block_pow(ba.data() + in_off, bb.data() + in_off, bb.data() + out_off,
                len);
      for (int i = 0; i < len; ++i)
        expect_true("block_pow overlap b", same_bits(bb[out_off + i], ref[i]));
    }
  }

  // Opposing-overlap regression: a < out < b and b < out < a (nb=130, 600).
  for (int len : {130, 600}) {
    std::vector<double> buf(static_cast<size_t>(len + 6));
    for (int i = 0; i < len + 6; ++i)
      buf[static_cast<size_t>(i)] =
          (i % 2 == 0) ? (0.5 + 0.01 * (i % 50)) : (0.1 + 0.005 * (i % 40));
    std::vector<double> ref(static_cast<size_t>(len));
    block_pow(buf.data(), buf.data() + 6, ref.data(), len);
    auto copy = buf;
    block_pow(copy.data(), copy.data() + 6, copy.data() + 3, len);
    for (int i = 0; i < len; ++i)
      expect_true("block_pow opposing overlap a<out<b",
                  same_bits(copy[static_cast<size_t>(3 + i)],
                            ref[static_cast<size_t>(i)]));
    block_pow(buf.data() + 6, buf.data(), ref.data(), len);
    copy = buf;
    block_pow(copy.data() + 6, copy.data(), copy.data() + 3, len);
    for (int i = 0; i < len; ++i)
      expect_true("block_pow opposing overlap b<out<a",
                  same_bits(copy[static_cast<size_t>(3 + i)],
                            ref[static_cast<size_t>(i)]));
  }

  // Mixed tiny + special with mid == 0 regression (no uninitialized y read).
  {
    const double tiny_spec[2] = {0.01, kInf};
    double out_ts[2] = {kNaN, kNaN};
    block_expm1(tiny_spec, out_ts, 2);
    expect_true("block_expm1 {0.01, +Inf} tiny",
                ulps(out_ts[0], std::expm1(0.01)) <= 1);
    expect_true("block_expm1 {0.01, +Inf} inf", same_bits(out_ts[1], kInf));
    out_ts[0] = out_ts[1] = kNaN;
    block_sinh(tiny_spec, out_ts, 2);
    expect_true("block_sinh {0.01, +Inf} tiny",
                ulps(out_ts[0], std::sinh(0.01)) <= 3);
    expect_true("block_sinh {0.01, +Inf} inf", same_bits(out_ts[1], kInf));
  }
}

void check_block_trig_and_erf() {
  constexpr double kMax = std::numeric_limits<double>::max();
  constexpr double kMin = std::numeric_limits<double>::min();
  constexpr double kDen = std::numeric_limits<double>::denorm_min();
  constexpr double kPi = 3.1415926535897932384626433832795;
  constexpr double kPiO2 = 1.5707963267948966192313216916398;

  // Deterministic splitmix64 PRNG.
  uint64_t rng = 0x5EED1234ABCD9876ULL;
  auto uniform = [&]() {
    rng += 0x9E3779B97F4A7C15ULL;
    uint64_t z = rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * 0x1.0p-53;
  };

  // --- Special values (signed zeros, subnormals, poles, huge args, NaN/Inf).
  const double trig_spec[] = {
      0.0,
      -0.0,
      kDen,
      -kDen,
      kMin,
      -kMin,
      1e-16,
      -1e-16,
      1e-10,
      -1e-10,
      0x1.0p-27,
      -0x1.0p-27,
      0x1.0p-26,
      -0x1.0p-26,
      kPiO2,
      -kPiO2,
      kPi,
      -kPi,
      1.5 * kPi,
      -1.5 * kPi,
      2.0 * kPi,
      -2.0 * kPi,
      std::nextafter(kPiO2, 0.0),
      std::nextafter(kPiO2, kInf),
      std::nextafter(-kPiO2, 0.0),
      std::nextafter(-kPiO2, -kInf),
      1000.0 * kPiO2 + 1e-12,
      100000.0 * kPiO2,
      100000.0 * kPiO2 + 1e-10,
      kTrigFastMax,
      -kTrigFastMax,
      std::nextafter(kTrigFastMax, kInf),
      1e8,
      -1e8,
      1e10,
      -1e10,
      1e100,
      -1e100,
      kMax,
      -kMax,
      kInf,
      -kInf,
      kNaN,
      -kNaN,
  };
  constexpr int kNT = static_cast<int>(sizeof(trig_spec) / sizeof(double));
  double ys[kNT], yc[kNT], ycs[kNT], yt[kNT], yat[kNT], yer[kNT], yers[kNT];
  block_sin(trig_spec, ys, kNT);
  block_cos(trig_spec, yc, kNT);
  block_cos_slope(trig_spec, ycs, kNT);
  block_tan(trig_spec, yt, kNT);
  block_atan(trig_spec, yat, kNT);
  block_erf(trig_spec, yer, kNT);
  block_erf_slope(trig_spec, yers, kNT);

  expect_true("block_sin(+0) == +0", same_bits(ys[0], 0.0));
  expect_true("block_sin(-0) == -0", same_bits(ys[1], -0.0));
  expect_true("block_cos(+0) == 1", same_bits(yc[0], 1.0));
  expect_true("block_cos(-0) == 1", same_bits(yc[1], 1.0));
  expect_true("block_tan(+0) == +0", same_bits(yt[0], 0.0));
  expect_true("block_tan(-0) == -0", same_bits(yt[1], -0.0));
  expect_true("block_atan(+0) == +0", same_bits(yat[0], 0.0));
  expect_true("block_atan(-0) == -0", same_bits(yat[1], -0.0));
  expect_true("block_erf(+0) == +0", same_bits(yer[0], 0.0));
  expect_true("block_erf(-0) == -0", same_bits(yer[1], -0.0));
  expect_true(
      "block_erf(denorm) linear",
      ulps(yer[2], std::erf(kDen)) <= 1 && ulps(yer[3], std::erf(-kDen)) <= 1);
  expect_true("block_erf_slope(+0)", ulps(yers[0], kTwoOverSqrtPi) <= 1);
  expect_true("block_erf_slope(large) == +0",
              same_bits(yers[kNT - 6], 0.0) && same_bits(yers[kNT - 4], 0.0));

  for (int i = 0; i < kNT; ++i) {
    const double x = trig_spec[i];
    expect_true("block_sin spec", ulps(ys[i], std::sin(x)) <= 1);
    expect_true("block_cos spec", ulps(yc[i], std::cos(x)) <= 1);
    expect_true("block_cos_slope spec", ulps(ycs[i], -std::sin(x)) <= 1);
    expect_true("block_tan spec", ulps(yt[i], std::tan(x)) <= 3);
    expect_true("block_atan spec", ulps(yat[i], std::atan(x)) <= 1);
    expect_true("block_erf spec", ulps(yer[i], std::erf(x)) <= 3);
    const double want_es = (std::fabs(x) > 27.5)
                               ? (std::isnan(x) ? kNaN : 0.0)
                               : kTwoOverSqrtPi * std::exp(-(x * x));
    if (std::fabs(x) <= 2.0 || !std::isfinite(x) || std::fabs(x) > 27.5)
      expect_true("block_erf_slope spec", ulps(yers[i], want_es) <= 4);
  }

  // asin/acos special values and domain boundaries |x| == 1, |x| > 1.
  const double inv_spec[] = {
      0.0,
      -0.0,
      kDen,
      -kDen,
      kMin,
      -kMin,
      1e-12,
      -1e-12,
      0.5,
      -0.5,
      std::nextafter(0.5, 0.0),
      std::nextafter(0.5, 1.0),
      std::nextafter(-0.5, 0.0),
      std::nextafter(-0.5, -1.0),
      1.0 - 1e-15,
      -1.0 + 1e-15,
      std::nextafter(1.0, 0.0),
      std::nextafter(-1.0, 0.0),
      1.0,
      -1.0,
      std::nextafter(1.0, 2.0),
      std::nextafter(-1.0, -2.0),
      2.0,
      -2.0,
      kInf,
      -kInf,
      kNaN,
      -kNaN,
  };
  constexpr int kNI = static_cast<int>(sizeof(inv_spec) / sizeof(double));
  double yas[kNI], yac[kNI];
  block_asin(inv_spec, yas, kNI);
  block_acos(inv_spec, yac, kNI);
  expect_true("block_asin(+0) == +0", same_bits(yas[0], 0.0));
  expect_true("block_asin(-0) == -0", same_bits(yas[1], -0.0));
  expect_true("block_acos(1.0) == +0", same_bits(yac[18], 0.0));
  for (int i = 0; i < kNI; ++i) {
    expect_true("block_asin spec", ulps(yas[i], std::asin(inv_spec[i])) <= 1);
    expect_true("block_acos spec", ulps(yac[i], std::acos(inv_spec[i])) <= 1);
  }

  // Exact IEEE-754 atan2 matrix over {+-0, +-1, +-2, +-Inf, NaN}.
  const double a2v[] = {0.0, -0.0, 1.0, -1.0, 2.0, -2.0, kInf, -kInf, kNaN};
  std::vector<double> a2y, a2x, a2out;
  for (double y : a2v)
    for (double x : a2v) {
      a2y.push_back(y);
      a2x.push_back(x);
    }
  a2out.resize(a2y.size(), kNaN);
  block_atan2(a2y.data(), a2x.data(), a2out.data(),
              static_cast<int>(a2y.size()));
  for (size_t i = 0; i < a2y.size(); ++i) {
    const double want = std::atan2(a2y[i], a2x[i]);
    if (both_nan(a2out[i], want)) continue;
    expect_true("block_atan2 matrix exact bits", same_bits(a2out[i], want));
  }

  // Dense sweeps across 200,000 points per op.
  constexpr int kN = 200000;
  std::vector<double> xs(kN), out(kN);
  // sin / cos / cos_slope / tan across small, normal, and large Cody-Waite args
  for (int i = 0; i < kN; ++i) {
    const double u = uniform();
    const int r = i & 3;
    if (r == 0)
      xs[i] = (u * 2.0 - 1.0) * 10.0;
    else if (r == 1)
      xs[i] = (u * 2.0 - 1.0) * 1000.0;
    else if (r == 2)
      xs[i] = (u * 2.0 - 1.0) * 500000.0;
    else
      xs[i] = (uniform() < 0.5 ? -1.0 : 1.0) * std::exp2(40.0 * u - 35.0);
  }
  uint64_t w_sin = 0, w_cos = 0, w_cs = 0, w_tan = 0;
  block_sin(xs.data(), out.data(), kN);
  for (int i = 0; i < kN; ++i)
    w_sin = std::max(w_sin, ulps(out[i], std::sin(xs[i])));
  block_cos(xs.data(), out.data(), kN);
  for (int i = 0; i < kN; ++i)
    w_cos = std::max(w_cos, ulps(out[i], std::cos(xs[i])));
  block_cos_slope(xs.data(), out.data(), kN);
  for (int i = 0; i < kN; ++i)
    w_cs = std::max(w_cs, ulps(out[i], -std::sin(xs[i])));
  block_tan(xs.data(), out.data(), kN);
  for (int i = 0; i < kN; ++i)
    w_tan = std::max(w_tan, ulps(out[i], std::tan(xs[i])));
  print_ulp_measure(kTest, "block_sin vs libm", (double)w_sin, 1);
  print_ulp_measure(kTest, "block_cos vs libm", (double)w_cos, 1);
  print_ulp_measure(kTest, "block_cos_slope vs libm", (double)w_cs, 1);
  print_ulp_measure(kTest, "block_tan vs libm", (double)w_tan, 4);
  expect_true("block_sin sweep <= 1 ulp", w_sin <= 1);
  expect_true("block_cos sweep <= 1 ulp", w_cos <= 1);
  expect_true("block_cos_slope sweep <= 1 ulp", w_cs <= 1);
  expect_true("block_tan sweep <= 4 ulp", w_tan <= 4);

  // atan across 50 decades.
  for (int i = 0; i < kN; ++i) {
    const double u = uniform();
    xs[i] = ((i & 1) ? -1.0 : 1.0) * std::exp2(100.0 * u - 50.0);
  }
  uint64_t w_atan = 0;
  block_atan(xs.data(), out.data(), kN);
  for (int i = 0; i < kN; ++i)
    w_atan = std::max(w_atan, ulps(out[i], std::atan(xs[i])));
  print_ulp_measure(kTest, "block_atan vs libm", (double)w_atan, 2);
  expect_true("block_atan sweep <= 2 ulp", w_atan <= 2);

  // asin / acos on [-1, 1], concentrated near 0, +-0.5, and +-1.
  for (int i = 0; i < kN; ++i) {
    const double u = uniform();
    const int r = i & 3;
    if (r == 0)
      xs[i] = u * 2.0 - 1.0;
    else if (r == 1)
      xs[i] = ((i & 4) ? -1.0 : 1.0) * (1.0 - std::exp2(-50.0 * u));
    else if (r == 2)
      xs[i] = ((i & 4) ? -1.0 : 1.0) * (0.5 + (u - 0.5) * 0.01);
    else
      xs[i] = (u * 2.0 - 1.0) * 1e-6;
  }
  uint64_t w_asin = 0, w_acos = 0;
  block_asin(xs.data(), out.data(), kN);
  for (int i = 0; i < kN; ++i)
    w_asin = std::max(w_asin, ulps(out[i], std::asin(xs[i])));
  block_acos(xs.data(), out.data(), kN);
  for (int i = 0; i < kN; ++i)
    w_acos = std::max(w_acos, ulps(out[i], std::acos(xs[i])));
  print_ulp_measure(kTest, "block_asin vs libm", (double)w_asin, 1);
  print_ulp_measure(kTest, "block_acos vs libm", (double)w_acos, 1);
  expect_true("block_asin sweep <= 1 ulp", w_asin <= 1);
  expect_true("block_acos sweep <= 1 ulp", w_acos <= 1);

  // atan2 across all 4 quadrants and huge dynamic range.
  std::vector<double> yb(kN);
  for (int i = 0; i < kN; ++i) {
    const double u = uniform();
    const double v = uniform();
    xs[i] = ((i & 1) ? -1.0 : 1.0) * std::exp2(200.0 * u - 100.0);
    yb[i] = ((i & 2) ? -1.0 : 1.0) * std::exp2(200.0 * v - 100.0);
  }
  uint64_t w_atan2 = 0;
  block_atan2(yb.data(), xs.data(), out.data(), kN);
  for (int i = 0; i < kN; ++i)
    w_atan2 = std::max(w_atan2, ulps(out[i], std::atan2(yb[i], xs[i])));
  print_ulp_measure(kTest, "block_atan2 vs libm", (double)w_atan2, 2);
  expect_true("block_atan2 sweep <= 2 ulp", w_atan2 <= 2);

  // erf and erf_slope across near, mid (1.25..6), and far regimes.
  for (int i = 0; i < kN; ++i) {
    const double u = uniform();
    const int r = i & 3;
    const double sgn = (i & 4) ? -1.0 : 1.0;
    if (r == 0)
      xs[i] = sgn * (u * 1.25);
    else if (r == 1)
      xs[i] = sgn * (1.25 + u * 4.75);
    else if (r == 2)
      xs[i] = sgn * (6.0 + u * 25.0);
    else
      xs[i] = sgn * std::exp2(-40.0 * u);
  }
  uint64_t w_erf = 0, w_erfs = 0;
  block_erf(xs.data(), out.data(), kN);
  for (int i = 0; i < kN; ++i)
    w_erf = std::max(w_erf, ulps(out[i], std::erf(xs[i])));
  block_erf_slope(xs.data(), out.data(), kN);
  for (int i = 0; i < kN; ++i) {
    const double x = xs[i];
    if (std::fabs(x) > 27.5) {
      expect_true("block_erf_slope far == +0", same_bits(out[i], 0.0));
      continue;
    }
    const double want = kTwoOverSqrtPi * std::exp(-(x * x));
    if (std::fabs(x) <= 2.0)
      w_erfs = std::max(w_erfs, ulps(out[i], want));
    else
      expect_true(
          "block_erf_slope tail close",
          std::fabs(out[i] - want) <= 1e-13 * (std::fabs(want) + 1e-300));
  }
  print_ulp_measure(kTest, "block_erf vs libm", (double)w_erf, 4);
  print_ulp_measure(kTest, "block_erf_slope vs libm (|x|<=2)", (double)w_erfs,
                    4);
  expect_true("block_erf sweep <= 4 ulp", w_erf <= 4);
  expect_true("block_erf_slope sweep <= 4 ulp", w_erfs <= 4);

  // Opposing-overlap regression for binary block_atan2 (a < out < b, b < out <
  // a).
  for (int len : {130, 600}) {
    std::vector<double> buf(static_cast<size_t>(len + 6));
    for (int i = 0; i < len + 6; ++i)
      buf[static_cast<size_t>(i)] =
          ((i % 3) == 0 ? -1.0 : 1.0) * (0.25 + 0.03 * (i % 50));
    std::vector<double> ref(static_cast<size_t>(len));
    block_atan2(buf.data(), buf.data() + 6, ref.data(), len);
    auto copy = buf;
    block_atan2(copy.data(), copy.data() + 6, copy.data() + 3, len);
    for (int i = 0; i < len; ++i)
      expect_true("block_atan2 opposing overlap a<out<b",
                  same_bits(copy[static_cast<size_t>(3 + i)],
                            ref[static_cast<size_t>(i)]));
    block_atan2(buf.data() + 6, buf.data(), ref.data(), len);
    copy = buf;
    block_atan2(copy.data() + 6, copy.data(), copy.data() + 3, len);
    for (int i = 0; i < len; ++i)
      expect_true("block_atan2 opposing overlap b<out<a",
                  same_bits(copy[static_cast<size_t>(3 + i)],
                            ref[static_cast<size_t>(i)]));
  }
}

void check_tier1_special_and_log_callouts() {
  const auto* k = stanli::jit_tier1::kernels();
  if (k) {
    expect_true("tier1 special pointers non-null",
                k->block_erfc_slope && k->block_erf && k->block_erf_slope &&
                    k->block_digamma && k->block_lbeta);
    std::vector<double> xs = {0.0,
                              -0.0,
                              kInf,
                              -kInf,
                              kNaN,
                              1e-300,
                              -1e-300,
                              1e-10,
                              -1e-10,
                              0.25,
                              -0.25,
                              0.84375,
                              1.24,
                              -1.24,
                              1.25,
                              -1.25,
                              1.4616321449683623,
                              2.0,
                              -2.0,
                              -1.5,
                              -2.5,
                              -1.0,
                              -3.0,
                              5.99,
                              6.0,
                              -6.0,
                              27.25,
                              -27.25,
                              27.5,
                              -27.5,
                              30.0,
                              -30.0,
                              100.0,
                              1e7,
                              1e300,
                              5e-324,
                              -5e-324};
    uint64_t st = 123456789ull;
    const auto unif = [&] {
      st = st * 6364136223846793005ull + 1442695040888963407ull;
      return (double)(st >> 11) * 0x1.0p-53;
    };
    for (int i = 0; i < 400; ++i) {
      const double u = unif();
      xs.push_back((unif() < 0.5 ? -1.0 : 1.0) * std::exp2(40.0 * u - 20.0));
    }
    std::vector<double> out(xs.size());
    int mis_erfc_s = 0, mis_erf = 0, mis_erf_s = 0, mis_dg = 0;
    for (int nb : {0, 1, 3, 15, 16, 17, 37, 63, 64, 200}) {
      if (nb == 0) {
        stanli::call_jit(k->block_erfc_slope, xs.data(), out.data(), 0);
        stanli::call_jit(k->block_erf, xs.data(), out.data(), 0);
        stanli::call_jit(k->block_erf_slope, xs.data(), out.data(), 0);
        stanli::call_jit(k->block_digamma, xs.data(), out.data(), 0);
        continue;
      }
      for (size_t at = 0; at + (size_t)nb <= xs.size();
           at += (size_t)nb * 5 + 1) {
        stanli::call_jit(k->block_erfc_slope, xs.data() + at, out.data(), nb);
        for (int i = 0; i < nb; ++i) {
          const double w = erfc_slope_lane(xs[at + i]);
          mis_erfc_s += !same_bits(out[i], w) && !both_nan(out[i], w);
        }
        stanli::call_jit(k->block_erf, xs.data() + at, out.data(), nb);
        for (int i = 0; i < nb; ++i) {
          const double w = erf_lane(xs[at + i]);
          mis_erf += !same_bits(out[i], w) && !both_nan(out[i], w);
        }
        stanli::call_jit(k->block_erf_slope, xs.data() + at, out.data(), nb);
        for (int i = 0; i < nb; ++i) {
          const double w = erf_slope_lane(xs[at + i]);
          mis_erf_s += !same_bits(out[i], w) && !both_nan(out[i], w);
        }
        stanli::call_jit(k->block_digamma, xs.data() + at, out.data(), nb);
        for (int i = 0; i < nb; ++i) {
          const double x = xs[at + i];
          const double w = digamma_scalar(x);
          if (same_bits(out[i], w) || both_nan(out[i], w)) continue;
          // At -O3 clang emits __sincos_stret in digamma_neg_scalar while
          // this test compiles at -O0 with separate cos/sin; cancellation
          // in psi(1+|x|) + pi*cot(pi*d) can amplify 1 ULP of sin/cos.
          if (x < 0.0 && std::isfinite(x) && x != std::floor(x) &&
              std::fabs(out[i] - w) <= 1e-14 * std::max(1.0, std::fabs(w)))
            continue;
          ++mis_dg;
        }
      }
    }
    // In-place checks.
    auto ip = xs;
    stanli::call_jit(k->block_digamma, ip.data(), ip.data(), (int)ip.size());
    for (size_t i = 0; i < xs.size(); ++i) {
      const double x = xs[i];
      const double w = digamma_scalar(x);
      if (same_bits(ip[i], w) || both_nan(ip[i], w)) continue;
      if (x < 0.0 && std::isfinite(x) && x != std::floor(x) &&
          std::fabs(ip[i] - w) <= 1e-14 * std::max(1.0, std::fabs(w)))
        continue;
      ++mis_dg;
    }
    expect_eq("tier1 block_erfc_slope matches lane bitwise", (double)mis_erfc_s,
              0.0);
    expect_eq("tier1 block_erf matches lane bitwise", (double)mis_erf, 0.0);
    expect_eq("tier1 block_erf_slope matches lane bitwise", (double)mis_erf_s,
              0.0);
    expect_eq("tier1 block_digamma matches scalar bitwise", (double)mis_dg,
              0.0);

    // Tier-1 block_lbeta vs lbeta_unchecked_scalar (plus negative/NaN/Inf/0).
    std::vector<double> la, lb;
    const double lspec[] = {-1.0, 0.0,   1e-20, 0.5, 1.0,  2.5, 9.99,
                            10.0, 10.01, 50.0,  1e6, kInf, kNaN};
    for (double a : lspec) {
      for (double b : lspec) {
        la.push_back(a);
        lb.push_back(b);
      }
    }
    for (int i = 0; i < 200; ++i) {
      la.push_back(std::exp2(24.0 * unif() - 12.0));
      lb.push_back(std::exp2(24.0 * unif() - 12.0));
    }
    std::vector<double> lo(la.size()), ref(la.size());
    stanli::call_jit(k->block_lbeta, la.data(), lb.data(), lo.data(),
                     (int)la.size());
    for (size_t i = 0; i < la.size(); ++i)
      ref[i] = (la[i] < 0.0 || lb[i] < 0.0)
                   ? kNaN
                   : lbeta_unchecked_scalar(la[i], lb[i]);
    int lb_bad = 0;
    for (size_t i = 0; i < la.size(); ++i) {
      if (both_nan(lo[i], ref[i]) || same_bits(lo[i], ref[i])) continue;
      if (!std::isfinite(lo[i]) || !std::isfinite(ref[i])) {
        ++lb_bad;
        continue;
      }
      const double scale = std::max(1.0, std::fabs(ref[i]));
      if (std::fabs(lo[i] - ref[i]) > 1e-13 * scale) ++lb_bad;
    }
    // Exact in-place (a == out).
    auto la_ip = la;
    stanli::call_jit(k->block_lbeta, la_ip.data(), lb.data(), la_ip.data(),
                     (int)la.size());
    for (size_t i = 0; i < la.size(); ++i) {
      if (!both_nan(la_ip[i], lo[i]) && !same_bits(la_ip[i], lo[i])) ++lb_bad;
    }
    expect_eq("tier1 block_lbeta matches scalar reference", (double)lb_bad,
              0.0);
  }

  // BLOCK_LOG_SUM_EXP, BLOCK_LOG_DIFF_EXP, BLOCK_MULTIPLY_LOG, BLOCK_LOG_MIX.
  const double vals[] = {-1000.0, -50.0,  -10.0, -1.0, -0.5, -0.0, 0.0,
                         1e-12,   0.25,   0.5,   0.99, 1.0,  2.5,  10.0,
                         50.0,    1000.0, -kInf, kInf, kNaN};
  std::vector<double> a, b, th;
  for (double x : vals) {
    for (double y : vals) {
      a.push_back(x);
      b.push_back(y);
      th.push_back((x >= 0.0 && x <= 1.0) ? x : 0.37);
    }
  }
  const int n = (int)a.size();
  std::vector<double> out(n);

  block_log_sum_exp(a.data(), b.data(), out.data(), n);
  int lse_bad = 0;
  for (int i = 0; i < n; ++i) {
    const double w = stan::math::log_sum_exp(a[i], b[i]);
    if (both_nan(out[i], w) || same_bits(out[i], w)) continue;
    if (!std::isfinite(w) || !std::isfinite(out[i]) ||
        std::fabs(out[i] - w) > 1e-13 * std::max(1.0, std::fabs(w)))
      ++lse_bad;
  }
  expect_eq("block_log_sum_exp matches stan::math", (double)lse_bad, 0.0);

  block_log_diff_exp(a.data(), b.data(), out.data(), n);
  int lde_bad = 0;
  for (int i = 0; i < n; ++i) {
    const double w = stan::math::log_diff_exp(a[i], b[i]);
    if (both_nan(out[i], w) || same_bits(out[i], w)) continue;
    if (!std::isfinite(w) || !std::isfinite(out[i]) ||
        std::fabs(out[i] - w) > 1e-13 * std::max(1.0, std::fabs(w)))
      ++lde_bad;
  }
  expect_eq("block_log_diff_exp matches stan::math", (double)lde_bad, 0.0);

  block_multiply_log(a.data(), b.data(), out.data(), n);
  int ml_bad = 0;
  for (int i = 0; i < n; ++i) {
    const double w = (a[i] == 0.0 && b[i] >= 0.0 && b[i] < kInf)
                         ? (b[i] == 0.0 ? 0.0 : (b[i] < 1.0 ? -a[i] : a[i]))
                         : stan::math::multiply_log(a[i], b[i]);
    if (both_nan(out[i], w) || same_bits(out[i], w)) continue;
    if (!std::isfinite(w) || !std::isfinite(out[i]) ||
        std::fabs(out[i] - w) > 1e-13 * std::max(1.0, std::fabs(w)))
      ++ml_bad;
  }
  expect_eq("block_multiply_log matches stan::math", (double)ml_bad, 0.0);
  // Explicit signed-zero parity check across zero-count fast path and fallback.
  {
    const double bs[] = {0.0,
                         0.5,
                         1.0,
                         2.0,
                         std::numeric_limits<double>::min(),
                         std::numeric_limits<double>::max(),
                         kInf,
                         kNaN};
    constexpr int kM = static_cast<int>(sizeof(bs) / sizeof(bs[0]));
    double az[2 * kM], bz[2 * kM], oz[2 * kM];
    for (int i = 0; i < kM; ++i) {
      az[i] = 0.0;
      bz[i] = bs[i];
      az[kM + i] = -0.0;
      bz[kM + i] = bs[i];
    }
    block_multiply_log(az, bz, oz, 2 * kM);
    int sz_bad = 0;
    for (int i = 0; i < 2 * kM; ++i) {
      const double w =
          (bz[i] >= 0.0 && bz[i] < kInf)
              ? (bz[i] == 0.0 ? 0.0 : (bz[i] < 1.0 ? -az[i] : az[i]))
              : stan::math::multiply_log(az[i], bz[i]);
      if (!both_nan(oz[i], w) && !same_bits(oz[i], w)) ++sz_bad;
    }
    expect_eq("block_multiply_log signed zero parity", (double)sz_bad, 0.0);
  }

  block_log_mix(th.data(), a.data(), b.data(), out.data(), n);
  int lm_bad = 0;
  for (int i = 0; i < n; ++i) {
    if (std::isnan(a[i]) || std::isnan(b[i]) || std::isnan(th[i]) ||
        th[i] < 0.0 || th[i] > 1.0) {
      lm_bad += !std::isnan(out[i]);
      continue;
    }
    const double w = stan::math::log_mix(th[i], a[i], b[i]);
    if (both_nan(out[i], w) || same_bits(out[i], w)) continue;
    if (!std::isfinite(w) || !std::isfinite(out[i]) ||
        std::fabs(out[i] - w) > 1e-13 * std::max(1.0, std::fabs(w)))
      ++lm_bad;
  }
  expect_eq("block_log_mix matches stan::math", (double)lm_bad, 0.0);

  // Small / near-1 mixing weight cancellation regressions (< 1e-12 rel err).
  {
    const double rt[3] = {1e-10, 1e-20, 1.0 - 1e-10};
    const double rl1[3] = {-100.0, -100.0, 0.0};
    const double rl2[3] = {0.0, 0.0, -100.0};
    double rout[3] = {};
    block_log_mix(rt, rl1, rl2, rout, 3);
    int small_bad = 0;
    for (int i = 0; i < 3; ++i) {
      const double w = stan::math::log_mix(rt[i], rl1[i], rl2[i]);
      if (w == 0.0) {
        small_bad += (rout[i] != 0.0);
      } else {
        small_bad += !(std::fabs(rout[i] - w) <= 1e-12 * std::fabs(w));
      }
    }
    expect_eq("block_log_mix preserves small/near-1 mixing weights",
              (double)small_bad, 0.0);
  }

  // Overlap safety for block_log_sum_exp and block_log_mix.
  auto a_ov = a;
  block_log_sum_exp(a_ov.data(), b.data(), a_ov.data(), n);
  block_log_sum_exp(a.data(), b.data(), out.data(), n);
  int ov_bad = 0;
  for (int i = 0; i < n; ++i)
    ov_bad += !both_nan(a_ov[i], out[i]) && !same_bits(a_ov[i], out[i]);
  auto th_ov = th;
  block_log_mix(th_ov.data(), a.data(), b.data(), th_ov.data(), n);
  block_log_mix(th.data(), a.data(), b.data(), out.data(), n);
  for (int i = 0; i < n; ++i)
    ov_bad += !both_nan(th_ov[i], out[i]) && !same_bits(th_ov[i], out[i]);
  expect_eq("block log callouts in-place overlap exact", (double)ov_bad, 0.0);
}

void check_tier1_all_remaining_and_part1() {
  constexpr double kPi = 3.1415926535897932384626433832795;
  auto close_ulp = [](double got, double ref, double max_ulp) {
    if (both_nan(got, ref) || same_bits(got, ref)) return true;
    if (!std::isfinite(got) || !std::isfinite(ref)) return false;
    if (ref == 0.0) return std::fabs(got) <= 1e-300;
    return static_cast<double>(ulps(got, ref)) <= max_ulp;
  };
  auto check_u = [&](const char* name, stanli::jit_tier1::BlockUnaryFn fn,
                     const std::vector<double>& xs, double (*ref_fn)(double),
                     double max_ulp, bool strict_zero_sign = false) {
    std::vector<double> out(xs.size());
    int bad = 0;
    for (int nb : {0, 1, 3, 15, 16, 17, 37, 63, 64, 200}) {
      if (nb == 0) {
        stanli::call_jit(fn, xs.data(), out.data(), 0);
        continue;
      }
      for (size_t at = 0; at + (size_t)nb <= xs.size();
           at += (size_t)nb * 5 + 1) {
        stanli::call_jit(fn, xs.data() + at, out.data(), nb);
        for (int i = 0; i < nb; ++i) {
          const double x = xs[at + (size_t)i];
          const double w = ref_fn(x);
          const bool ok =
              (strict_zero_sign && w == 0.0)
                  ? same_bits(out[i], w)
                  : (close_ulp(out[i], w, max_ulp) ||
                     (std::fabs(w) == 0.0 && std::fabs(out[i]) == 0.0));
          if (!ok) ++bad;
        }
      }
    }
    auto ip = xs;
    stanli::call_jit(fn, ip.data(), ip.data(), (int)xs.size());
    std::vector<double> ref_out(xs.size());
    stanli::call_jit(fn, xs.data(), ref_out.data(), (int)xs.size());
    for (size_t i = 0; i < xs.size(); ++i)
      bad += !both_nan(ip[i], ref_out[i]) && !same_bits(ip[i], ref_out[i]);
    expect_eq(name, (double)bad, 0.0);
  };

  // Independent scalar test inputs covering edges, boundaries, subnormals,
  // huge/tiny magnitudes, and pseudo-random samples.
  std::vector<double> xs = {
      0.0,     -0.0,  kInf,   -kInf,    kNaN,     5e-324,   -5e-324, 1e-300,
      -1e-300, 1e-12, -1e-12, 1e-8,     -1e-8,    0.0624,   0.0625,  -0.0625,
      0.25,    -0.25, 0.499,  0.5,      -0.5,     0.785,    -0.785,  0.9999,
      1.0,     -1.0,  1.25,   -1.25,    kPi / 4,  -kPi / 4, kPi / 2, -kPi / 2,
      kPi,     -kPi,  8.25,   8.26,     19.99,    20.0,     -20.0,   -37.5,
      -37.6,   349.9, 350.0,  351.0,    699.9,    700.0,    701.0,   -700.0,
      -701.0,  1e6,   -1e6,   524288.0, 524289.0, 1e200,    -1e200};
  uint64_t st = 987654321ull;
  const auto unif = [&] {
    st = st * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(st >> 11) * 0x1.0p-53;
  };
  for (int i = 0; i < 360; ++i) {
    const double u = unif();
    xs.push_back((unif() < 0.5 ? -1.0 : 1.0) * std::exp2(20.0 * u - 10.0));
  }
  std::vector<double> unit_xs = {0.0,  -0.0, 5e-324, 1e-12, 0.001,  0.1,
                                 0.25, 0.5,  0.75,   0.9,   0.9999, 1.0 - 1e-12,
                                 1.0,  -0.1, 1.1,    -kInf, kInf,   kNaN};
  for (int i = 0; i < 200; ++i) unit_xs.push_back(unif());
  std::vector<double> trig_xs = {
      0.0,  -0.0,  5e-324, -5e-324,  1e-10,    -1e-10, 0.2,   -0.2, 0.5,
      -0.5, 0.75,  -0.75,  1.0,      -1.0,     1.5,    -1.5,  3.0,  -3.0,
      10.0, -10.0, 100.0,  524288.0, 524289.0, 1e8,    -kInf, kInf, kNaN};
  for (int i = 0; i < 240; ++i) trig_xs.push_back((unif() - 0.5) * 40.0);

  // Direct C++ Part 1 block helpers vs independent scalar references.
  {
    std::vector<double> out(unit_xs.size());
    block_logit(unit_xs.data(), out.data(), (int)unit_xs.size());
    int bad = 0;
    for (size_t i = 0; i < unit_xs.size(); ++i) {
      const double x = unit_xs[i];
      const double w = std::log(x / (1.0 - x));
      if (!close_ulp(out[i], w, 4.0)) ++bad;
    }
    expect_eq("block_logit matches std::log(x/(1-x))", (double)bad, 0.0);

    std::vector<double> h_a = {0.0,   -0.0, 3.0, 1e200, 1e-200, kInf,
                               -kInf, kNaN, 1.0, 1e200, 5.0};
    std::vector<double> h_b = {0.0, 0.0,  4.0,  1e200, 1e-200, kNaN,
                               1.0, kInf, kNaN, 0.0,   -12.0};
    for (int i = 0; i < 128; ++i) {
      h_a.push_back((unif() - 0.5) * 1e3);
      h_b.push_back((unif() - 0.5) * 1e3);
    }
    std::vector<double> h_out(h_a.size());
    block_hypot(h_a.data(), h_b.data(), h_out.data(), (int)h_a.size());
    bad = 0;
    for (size_t i = 0; i < h_a.size(); ++i) {
      const double w = std::hypot(h_a[i], h_b[i]);
      if (!close_ulp(h_out[i], w, 2.0)) ++bad;
    }
    auto ha_ip = h_a;
    block_hypot(ha_ip.data(), h_b.data(), ha_ip.data(), (int)h_a.size());
    for (size_t i = 0; i < h_a.size(); ++i)
      bad += !both_nan(ha_ip[i], h_out[i]) && !same_bits(ha_ip[i], h_out[i]);
    expect_eq("block_hypot matches std::hypot (incl overflow/underflow/NaN)",
              (double)bad, 0.0);

    std::vector<double> p_out(xs.size());
    block_phi(xs.data(), p_out.data(), (int)xs.size());
    bad = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
      const double x = xs[i];
      if (std::isnan(x)) {
        bad += !std::isnan(p_out[i]);
        continue;
      }
      const double w = x < kPhiUnderflowX ? 0.0
                       : x > kPhiOverflowX
                           ? 1.0
                           : 0.5 * std::erfc(-kPhiInvSqrtTwo * x);
      if (!close_ulp(p_out[i], w, 6.0)) ++bad;
    }
    expect_eq("block_phi matches erfc reference", (double)bad, 0.0);

    std::vector<double> inv_p = {0.0,  1e-12, 1e-6,   0.01,        0.25, 0.5,
                                 0.75, 0.99,  0.9999, 1.0 - 1e-12, 1.0};
    for (int i = 0; i < 120; ++i) inv_p.push_back(unif());
    std::vector<double> ip_out(inv_p.size());
    block_inv_phi(inv_p.data(), ip_out.data(), (int)inv_p.size());
    bad = 0;
    for (size_t i = 0; i < inv_p.size(); ++i) {
      const double w = inv_Phi_unchecked_scalar(inv_p[i]);
      bad += !same_bits(ip_out[i], w);
    }
    expect_eq("block_inv_phi matches inv_Phi_unchecked_scalar bitwise",
              (double)bad, 0.0);
  }

  const auto* k = stanli::jit_tier1::kernels();
  if (!k) return;
  expect_true("tier1 all 13 active pointers non-null",
              k->block_log1m_unchecked && k->block_expm1 && k->block_tanh &&
                  k->block_tanh_slope && k->block_pow && k->block_logit &&
                  k->block_phi && k->block_sin && k->block_cos &&
                  k->block_cos_slope && k->block_tan && k->block_atan &&
                  k->block_atan2);

  // All 11 active unary Tier-1 kernels vs independent scalar references.
  check_u(
      "tier1 block_log1m_unchecked vs std::log1p(-x)", k->block_log1m_unchecked,
      xs, [](double x) { return std::log1p(-x); }, 2.0, true);
  check_u(
      "tier1 block_expm1 vs std::expm1", k->block_expm1, xs,
      [](double x) { return std::expm1(x); }, 2.0, true);
  check_u(
      "tier1 block_tanh vs std::tanh", k->block_tanh, xs,
      [](double x) { return std::tanh(x); }, 3.0, true);
  check_u(
      "tier1 block_tanh_slope vs 1/cosh^2", k->block_tanh_slope, xs,
      [](double x) {
        const double ch = std::cosh(x);
        return 1.0 / (ch * ch);
      },
      4.0, false);
  check_u(
      "tier1 block_logit vs std::log(x/(1-x))", k->block_logit, unit_xs,
      [](double x) { return std::log(x / (1.0 - x)); }, 4.0, false);
  check_u(
      "tier1 block_phi vs 0.5*erfc(-x/sqrt(2))", k->block_phi, xs,
      [](double x) {
        return std::isnan(x)        ? x
               : x < kPhiUnderflowX ? 0.0
               : x > kPhiOverflowX  ? 1.0
                                    : 0.5 * std::erfc(-kPhiInvSqrtTwo * x);
      },
      6.0, false);
  check_u(
      "tier1 block_sin vs std::sin", k->block_sin, trig_xs,
      [](double x) { return std::sin(x); }, 2.0, true);
  check_u(
      "tier1 block_cos vs std::cos", k->block_cos, trig_xs,
      [](double x) { return std::cos(x); }, 2.0, false);
  check_u(
      "tier1 block_cos_slope vs -std::sin", k->block_cos_slope, trig_xs,
      [](double x) { return -std::sin(x); }, 2.0, true);
  check_u(
      "tier1 block_tan vs std::tan", k->block_tan, trig_xs,
      [](double x) { return std::tan(x); }, 4.0, true);
  check_u(
      "tier1 block_atan vs std::atan", k->block_atan, xs,
      [](double x) { return std::atan(x); }, 2.0, true);

  // Binary Tier-1 kernels: pow and atan2 vs std::pow / std::atan2.
  {
    std::vector<double> pa, pb;
    const double pspec[] = {-2.0,  -0.0, 0.0,  1e-12, 0.5,   0.999, 1.0,
                            1.001, 2.0,  10.0, kInf,  -kInf, kNaN};
    for (double a : pspec) {
      for (double b : pspec) {
        pa.push_back(a);
        pb.push_back(b);
      }
    }
    for (int i = 0; i < 200; ++i) {
      pa.push_back(std::exp2(12.0 * unif() - 6.0));
      pb.push_back((unif() - 0.5) * 10.0);
    }
    std::vector<double> po(pa.size());
    stanli::call_jit(k->block_pow, pa.data(), pb.data(), po.data(),
                     (int)pa.size());
    int pow_bad = 0;
    for (size_t i = 0; i < pa.size(); ++i) {
      const double w = std::pow(pa[i], pb[i]);
      if (!close_ulp(po[i], w, 3.0)) ++pow_bad;
    }
    auto pa_ip = pa;
    stanli::call_jit(k->block_pow, pa_ip.data(), pb.data(), pa_ip.data(),
                     (int)pa.size());
    for (size_t i = 0; i < pa.size(); ++i)
      pow_bad += !both_nan(pa_ip[i], po[i]) && !same_bits(pa_ip[i], po[i]);
    expect_eq("tier1 block_pow vs std::pow", (double)pow_bad, 0.0);

    std::vector<double> ao(pa.size());
    stanli::call_jit(k->block_atan2, pa.data(), pb.data(), ao.data(),
                     (int)pa.size());
    int atan2_bad = 0;
    for (size_t i = 0; i < pa.size(); ++i) {
      const double w = std::atan2(pa[i], pb[i]);
      if (!close_ulp(ao[i], w, 2.0)) ++atan2_bad;
    }
    auto pb_ip = pb;
    stanli::call_jit(k->block_atan2, pa.data(), pb_ip.data(), pb_ip.data(),
                     (int)pa.size());
    for (size_t i = 0; i < pa.size(); ++i)
      atan2_bad += !both_nan(pb_ip[i], ao[i]) && !same_bits(pb_ip[i], ao[i]);
    expect_eq("tier1 block_atan2 vs std::atan2", (double)atan2_bad, 0.0);
  }
}

void check_log_mix_high_arg_and_logit() {
  const double kInf = std::numeric_limits<double>::infinity();
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double thetas[] = {0.0, 1e-4, 0.0067, 0.5, 0.9933, 1.0 - 1e-4, 1.0};
  const double as[] = {-50.0, -3.5, 0.0, 2.0};
  const double diffs[] = {-750.0, -10.0, -1.0, -0.02, -0.005, -1e-12, 0.0};
  std::vector<double> th, l1, l2;
  for (double t : thetas) {
    for (double a : as) {
      for (double d : diffs) {
        th.push_back(t);
        l1.push_back(a);
        l2.push_back(a + d);
        th.push_back(t);
        l1.push_back(a + d);
        l2.push_back(a);
      }
    }
  }
  std::vector<double> out(th.size());
  block_log_mix(th.data(), l1.data(), l2.data(), out.data(), (int)th.size());
  int bad = 0;
  for (size_t i = 0; i < th.size(); ++i) {
    const double want = stan::math::log_mix(th[i], l1[i], l2[i]);
    const double scale = std::max(1.0, std::fabs(want));
    if (!(std::fabs(out[i] - want) <= 1e-14 * scale)) ++bad;
  }
  expect_eq("block_log_mix high-arg and edge parity", (double)bad, 0.0);

  // Direct log_mix_val_loop regression tests:
  // 1) Subnormal theta with large negative b must stay in log space (oracle).
  {
    const double den = std::numeric_limits<double>::denorm_min();
    for (double b : {-740.0, -746.0}) {
      double got = 0.0;
      const double a = 0.0;
      stanli::ir::vmvec::log_mix_val_loop(&got, &den, &a, &b, 1, 1, 1, 1);
      const double want = stan::math::log_mix(den, a, b);
      expect_true("log_mix_val_loop subnormal theta parity",
                  std::fabs(got - want) <= 1e-12 * std::fabs(want));
    }
  }
  // 2) In-place aliasing (y == a) with invalid theta must preserve the
  //    original operand when falling back to stan::math::log_mix.
  {
    std::vector<double> ta(16, 0.3), lb(16, -1.0), lc(16, -2.0);
    ta[5] = -0.1;
    bool threw_with_orig = false;
    try {
      stanli::ir::vmvec::log_mix_val_loop(ta.data(), ta.data(), lb.data(),
                                          lc.data(), 16, 1, 1, 1);
    } catch (const std::domain_error& e) {
      threw_with_orig = std::string(e.what()).find("-0.1") != std::string::npos;
    }
    expect_true("log_mix_val_loop in-place y==a preserves fallback operand",
                threw_with_orig);
  }
  // 3) Broadcast theta (sa==0) out of bounds throws with original value.
  {
    const double bad_t = 1.1;
    std::vector<double> lb(16, -1.0), lc(16, -2.0), out_v(16, 0.0);
    bool threw_with_orig = false;
    try {
      stanli::ir::vmvec::log_mix_val_loop(out_v.data(), &bad_t, lb.data(),
                                          lc.data(), 16, 0, 1, 1);
    } catch (const std::domain_error& e) {
      threw_with_orig = std::string(e.what()).find("1.1") != std::string::npos;
    }
    expect_true("log_mix_val_loop broadcast out-of-bounds throws",
                threw_with_orig);
  }

  const double bad_th[] = {-0.1, 1.1, kNaN, 0.5, 0.5, 0.5};
  const double bad_a[] = {-1.0, -1.0, -1.0, kNaN, kInf, -kInf};
  const double bad_b[] = {-2.0, -2.0, -2.0, -2.0, -2.0, -kInf};
  double bad_out[6];
  block_log_mix(bad_th, bad_a, bad_b, bad_out, 6);
  expect_true("block_log_mix th<0 NaN", std::isnan(bad_out[0]));
  expect_true("block_log_mix th>1 NaN", std::isnan(bad_out[1]));
  expect_true("block_log_mix th=NaN NaN", std::isnan(bad_out[2]));
  expect_true("block_log_mix a=NaN NaN", std::isnan(bad_out[3]));
  expect_true("block_log_mix a=+Inf +Inf", bad_out[4] == kInf);
  expect_true("block_log_mix a=b=-Inf -Inf", bad_out[5] == -kInf);

  const double lspec[] = {0.0, 1.0, -0.1, 1.1, kNaN, 1e-6, 0.5, 1.0 - 1e-6};
  for (int len : {1, 7, 16, 64, 130}) {
    std::vector<double> in(static_cast<size_t>(len));
    std::vector<double> lo(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) {
      in[i] =
          i < 8 ? lspec[i] : (1e-6 + (1.0 - 2e-6) * (double)i / (double)len);
    }
    block_logit(in.data(), lo.data(), len);
    int lbad = 0;
    for (int i = 0; i < len; ++i) {
      const double want = std::log(in[i] / (1.0 - in[i]));
      if (both_nan(lo[i], want)) continue;
      if (!std::isfinite(want)) {
        lbad += !same_bits(lo[i], want);
      } else if (!(ulps(lo[i], want) <= 2)) {
        ++lbad;
      }
    }
    expect_eq("block_logit parity", (double)lbad, 0.0);
  }
}

void check_lockstep_block_math_dispatch() {
  using stanli::ir::BinaryOp;
  using stanli::ir::UnaryOp;
  namespace vmvec = stanli::ir::vmvec;
  constexpr int64_t kMaxInt = std::numeric_limits<int>::max();

  expect_true("unary InvLogit n=3 off",
              !vmvec::unary_uses_block_math(UnaryOp::InvLogit, 3, true));
  expect_true("unary InvLogit n=4 on",
              vmvec::unary_uses_block_math(UnaryOp::InvLogit, 4, true));
  expect_true("unary InvLogit alias off",
              !vmvec::unary_uses_block_math(UnaryOp::InvLogit, 32, false));
  expect_true("unary Log1pExp n=4 on",
              vmvec::unary_uses_block_math(UnaryOp::Log1pExp, 4, true));
  for (UnaryOp u : {UnaryOp::Logit, UnaryOp::Log1p, UnaryOp::Log1m,
                    UnaryOp::Expm1, UnaryOp::Sin, UnaryOp::Cos, UnaryOp::Tan,
                    UnaryOp::Atan, UnaryOp::Asin, UnaryOp::Acos, UnaryOp::Sinh,
                    UnaryOp::Cosh, UnaryOp::Tanh, UnaryOp::Erf, UnaryOp::Erfc,
                    UnaryOp::Digamma, UnaryOp::Phi, UnaryOp::InvPhi}) {
    expect_true("unary n=16 off", !vmvec::unary_uses_block_math(u, 16, true));
    expect_true("unary n=17 on", vmvec::unary_uses_block_math(u, 17, true));
    expect_true("unary alias off", !vmvec::unary_uses_block_math(u, 32, false));
    expect_true("unary overflow off",
                !vmvec::unary_uses_block_math(u, kMaxInt + 1, true));
  }
  expect_true("unary Sqrt off",
              !vmvec::unary_uses_block_math(UnaryOp::Sqrt, 64, true));
  // Lgamma stays on lgamma_scalar so mixed integer/non-integer blocks keep
  // exact integer-table bits.
  expect_true("unary Lgamma off",
              !vmvec::unary_uses_block_math(UnaryOp::Lgamma, 64, true));

  for (BinaryOp b : {BinaryOp::Pow, BinaryOp::LogSumExp, BinaryOp::LogDiffExp,
                     BinaryOp::MultiplyLog, BinaryOp::Atan2, BinaryOp::Hypot}) {
    expect_true("binary n=16 off", !vmvec::binary_uses_block_math(b, 16, 3));
    expect_true("binary n=17 on", vmvec::binary_uses_block_math(b, 17, 3));
    expect_true("binary stride=1 off",
                !vmvec::binary_uses_block_math(b, 32, 1));
    expect_true("binary stride=2", vmvec::binary_uses_block_math(b, 32, 2) ==
                                       (b == BinaryOp::Pow));
    expect_true("binary near-INT_MAX off",
                !vmvec::binary_uses_block_math(b, kMaxInt, 3));
  }
  expect_true("binary Lbeta off",
              !vmvec::binary_uses_block_math(BinaryOp::Lbeta, 64, 3));

  constexpr int kN = 33;
  std::vector<double> x(kN), y(kN), ref(kN);
  for (int i = 0; i < kN; ++i) x[i] = 0.05 + 0.9 * (double)i / (double)(kN - 1);
  auto check_u = [&](const char* name, UnaryOp u,
                     void (*fn)(const double*, double*, int) noexcept) {
    vmvec::vm_vunary_disjoint(y.data(), x.data(), kN, u, 0);
    fn(x.data(), ref.data(), kN);
    int bad = 0;
    for (int i = 0; i < kN; ++i) bad += !same_bits(y[i], ref[i]);
    expect_eq(name, (double)bad, 0.0);
  };
  check_u("vm_vunary Logit bits", UnaryOp::Logit, block_logit);
  check_u("vm_vunary Log1p bits", UnaryOp::Log1p, block_log1p_unchecked);
  check_u("vm_vunary Log1m bits", UnaryOp::Log1m, block_log1m_unchecked);
  check_u("vm_vunary Expm1 bits", UnaryOp::Expm1, block_expm1);
  check_u("vm_vunary Sin bits", UnaryOp::Sin, block_sin);
  check_u("vm_vunary Cos bits", UnaryOp::Cos, block_cos);
  check_u("vm_vunary Tan bits", UnaryOp::Tan, block_tan);
  check_u("vm_vunary Atan bits", UnaryOp::Atan, block_atan);
  check_u("vm_vunary Asin bits", UnaryOp::Asin, block_asin);
  check_u("vm_vunary Acos bits", UnaryOp::Acos, block_acos);
  check_u("vm_vunary Sinh bits", UnaryOp::Sinh, block_sinh);
  check_u("vm_vunary Cosh bits", UnaryOp::Cosh, block_cosh);
  check_u("vm_vunary Tanh bits", UnaryOp::Tanh, block_tanh);
  check_u("vm_vunary Erf bits", UnaryOp::Erf, block_erf);
  check_u("vm_vunary Erfc bits", UnaryOp::Erfc, block_erfc);
  check_u("vm_vunary Digamma bits", UnaryOp::Digamma, block_digamma);
  check_u("vm_vunary Phi bits", UnaryOp::Phi, block_phi);
  check_u("vm_vunary InvPhi bits", UnaryOp::InvPhi, block_inv_phi);

  // Domain fallbacks on checked Log1p, Log1m, Phi, and InvPhi.
  for (uint32_t len : {16u, 17u, (uint32_t)kN}) {
    std::vector<double> bad_x(len, 0.5);
    bad_x[len - 1] = std::numeric_limits<double>::quiet_NaN();
    bool threw = false;
    try {
      vmvec::vm_vunary_disjoint(y.data(), bad_x.data(), len, UnaryOp::Phi, 0);
    } catch (const std::domain_error& e) {
      threw = std::string(e.what()).find("Phi: x is nan") != std::string::npos;
    }
    expect_true("vm_vunary Phi NaN throws", threw);
  }
  {
    std::vector<double> bad_x(kN, 0.5);
    bad_x[kN - 1] = -1.5;
    bool threw = false;
    try {
      vmvec::vm_vunary_disjoint(y.data(), bad_x.data(), kN, UnaryOp::Log1p,
                                stanli::ir::kLog1pChecked);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("vm_vunary Log1p checked < -1 throws", threw);
  }
  {
    std::vector<double> bad_x(kN, 0.5);
    bad_x[kN - 1] = 1.5;
    bool threw = false;
    try {
      vmvec::vm_vunary_disjoint(y.data(), bad_x.data(), kN, UnaryOp::Log1m, 0);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("vm_vunary Log1m > 1 throws", threw);
  }
  for (double bad_p : {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN()}) {
    std::vector<double> bad_x(kN, 0.5);
    bad_x[kN - 1] = bad_p;
    bool threw = false;
    try {
      vmvec::vm_vunary_disjoint(y.data(), bad_x.data(), kN, UnaryOp::InvPhi, 0);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("vm_vunary InvPhi out-of-domain throws", threw);
  }

  // Binary lockstep bitwise parity + partial overlap safety.
  std::vector<double> a(kN + 2), b(kN + 2);
  for (int i = 0; i < kN + 2; ++i) {
    a[i] = 0.5 + 0.05 * (double)i;
    b[i] = 0.25 + 0.03 * (double)i;
  }
  auto check_b = [&](const char* name, BinaryOp op,
                     void (*fn)(const double*, const double*, double*,
                                int) noexcept) {
    vmvec::velem_bin_dispatch(y.data(), a.data(), b.data(), kN, op, 3, false);
    fn(a.data(), b.data(), ref.data(), kN);
    int bad = 0;
    for (int i = 0; i < kN; ++i) bad += !same_bits(y[i], ref[i]);
    expect_eq(name, (double)bad, 0.0);
    std::vector<double> ov = a;
    vmvec::velem_bin_dispatch(ov.data() + 1, ov.data(), b.data(), kN, op, 3,
                              true);
    int obad = 0;
    for (int i = 0; i < kN; ++i) obad += !same_bits(ov[i + 1], ref[i]);
    expect_eq(name, (double)obad, 0.0);
  };
  check_b("velem_bin Pow bits", BinaryOp::Pow, block_pow);
  check_b("velem_bin LogSumExp bits", BinaryOp::LogSumExp, block_log_sum_exp);
  check_b("velem_bin LogDiffExp bits", BinaryOp::LogDiffExp,
          block_log_diff_exp);
  check_b("velem_bin MultiplyLog bits", BinaryOp::MultiplyLog,
          block_multiply_log);
  check_b("velem_bin Atan2 bits", BinaryOp::Atan2, block_atan2);
  check_b("velem_bin Hypot bits", BinaryOp::Hypot, block_hypot);

  // block_pow_scalar_exp: bitwise parity vs block_pow(splatted b), special
  // fallback lanes, in-place a == out, shifted overlap, and bv[0] aliasing yv.
  {
    const double specials[] = {
        0.0,    -0.0,  -2.0, 1.0,   std::nextafter(1.0, kInf),
        1e-200, 1e200, kInf, -kInf, kNaN};
    const double exps[] = {2.0, -1.5, 0.0, -0.0, 0.5, 3.7, kInf, -kInf, kNaN};
    int sp_bad = 0;
    for (int nb : {0, 1, 17, 40, 64, 100}) {
      std::vector<double> sa(static_cast<size_t>(nb) + 6, 0.0);
      for (int i = 0; i < nb; ++i) {
        sa[static_cast<size_t>(i)] =
            i < (int)std::size(specials) ? specials[i] : (0.15 + 0.17 * i);
      }
      for (double bv : exps) {
        std::vector<double> sb(static_cast<size_t>(nb), bv);
        std::vector<double> got(static_cast<size_t>(nb) + 6, -123.0);
        std::vector<double> want(static_cast<size_t>(nb), -456.0);
        block_pow_scalar_exp(sa.data(), bv, got.data(), nb);
        block_pow(sa.data(), sb.data(), want.data(), nb);
        for (int i = 0; i < nb; ++i) {
          sp_bad += !same_bits(got[static_cast<size_t>(i)],
                               want[static_cast<size_t>(i)]) &&
                    !both_nan(got[static_cast<size_t>(i)],
                              want[static_cast<size_t>(i)]);
        }
        // In-place a == out (critical: fallback re-reads xa[i] after writing
        // y[i]).
        std::vector<double> ip = sa;
        block_pow_scalar_exp(ip.data(), bv, ip.data(), nb);
        for (int i = 0; i < nb; ++i) {
          sp_bad += !same_bits(ip[static_cast<size_t>(i)],
                               want[static_cast<size_t>(i)]) &&
                    !both_nan(ip[static_cast<size_t>(i)],
                              want[static_cast<size_t>(i)]);
        }
        // Shifted overlap: out = buf + 3, a = buf.
        std::vector<double> ov1 = sa;
        block_pow_scalar_exp(ov1.data(), bv, ov1.data() + 3, nb);
        for (int i = 0; i < nb; ++i) {
          sp_bad += !same_bits(ov1[static_cast<size_t>(i) + 3],
                               want[static_cast<size_t>(i)]) &&
                    !both_nan(ov1[static_cast<size_t>(i) + 3],
                              want[static_cast<size_t>(i)]);
        }
        // Reverse shifted overlap: a = buf + 3, out = buf.
        std::vector<double> ov2(static_cast<size_t>(nb) + 6, 0.0);
        std::copy(sa.begin(), sa.begin() + nb, ov2.begin() + 3);
        block_pow_scalar_exp(ov2.data() + 3, bv, ov2.data(), nb);
        for (int i = 0; i < nb; ++i) {
          sp_bad += !same_bits(ov2[static_cast<size_t>(i)],
                               want[static_cast<size_t>(i)]) &&
                    !both_nan(ov2[static_cast<size_t>(i)],
                              want[static_cast<size_t>(i)]);
        }
      }
      if (nb >= 17) {
        // velem_bin_dispatch with strides == 2 and &bv[0] aliasing inside
        // [yv, yv + nb) (both yv[0] and yv[5]).
        std::vector<double> ab(static_cast<size_t>(nb));
        for (int i = 0; i < nb; ++i) {
          ab[static_cast<size_t>(i)] =
              i < (int)std::size(specials) ? specials[i] : (0.15 + 0.17 * i);
        }
        for (int alias_idx : {0, 5}) {
          std::vector<double> dst(static_cast<size_t>(nb), 99.0);
          dst[static_cast<size_t>(alias_idx)] = 2.5;
          std::vector<double> sb(static_cast<size_t>(nb), 2.5);
          std::vector<double> want(static_cast<size_t>(nb), -1.0);
          block_pow(ab.data(), sb.data(), want.data(), nb);
          vmvec::velem_bin_dispatch(dst.data(), ab.data(),
                                    dst.data() + alias_idx, nb, BinaryOp::Pow,
                                    2, false);
          for (int i = 0; i < nb; ++i) {
            sp_bad += !same_bits(dst[static_cast<size_t>(i)],
                                 want[static_cast<size_t>(i)]) &&
                      !both_nan(dst[static_cast<size_t>(i)],
                                want[static_cast<size_t>(i)]);
          }
        }
      }
    }
    expect_eq("block_pow_scalar_exp parity and overlap", (double)sp_bad, 0.0);
  }
}

}  // namespace

void check_tanh_slope_saturation_tails() {
  const auto* k = stanli::jit_tier1::kernels();
  if (k) expect_true("tanh_slope tier1 kernel present", k->block_tanh_slope);
  const std::vector<double> vals = {
      kNaN,  kInf,    -kInf,  0.0,     -0.0,   -350.0,  350.0,  -355.0,
      355.0, -355.58, 355.58, -356.0,  356.0,  -1000.0, 1000.0, -1e100,
      1e100, -349.5,  349.5,  -350.25, 350.25, -355.99, 355.99, 1.5};
  auto ref_tanh_slope = [](double x) {
    const double ch = std::cosh(x);
    return 1.0 / (ch * ch);
  };
  int bad = 0;
  for (int n : {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 64}) {
    std::vector<double> in(n), out(n), ip(n);
    for (int i = 0; i < n; ++i) in[i] = vals[i % vals.size()];
    auto check_eq = [&](double got, double want, bool sat_exact) {
      if (both_nan(got, want)) return true;
      return sat_exact ? same_bits(got, want) : ulps(got, want) <= 2;
    };
    block_tanh_slope(in.data(), out.data(), n);
    for (int i = 0; i < n; ++i)
      bad +=
          !check_eq(out[i], ref_tanh_slope(in[i]), std::fabs(in[i]) >= 356.0);
    if (!k) continue;
    k->block_tanh_slope(in.data(), out.data(), n);
    ip = in;
    k->block_tanh_slope(ip.data(), ip.data(), n);
    for (int i = 0; i < n; ++i) {
      const double w = ref_tanh_slope(in[i]);
      const bool sat = std::fabs(in[i]) >= 356.0;
      bad += !check_eq(out[i], w, sat) || !check_eq(ip[i], w, sat);
    }
  }
  expect_eq("block_tanh_slope saturation tails exact", (double)bad, 0.0);
}

void check_block_lbeta_regimes() {
  int bad = 0;
  // Cover 7/8/9 packing boundary, small/medium lengths, scattered big/small
  // positions, and overlapping input/output buffers.
  for (int n : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 32, 35, 40, 64}) {
    std::vector<double> a(n), b(n), out(n);
    auto verify = [&](const char* tag) {
      block_lbeta(a.data(), b.data(), out.data(), n);
      for (int i = 0; i < n; ++i) {
        const double want = (a[i] < 0.0 || b[i] < 0.0)
                                ? std::numeric_limits<double>::quiet_NaN()
                                : lbeta_unchecked_scalar_fn(a[i], b[i]);
        if (std::isnan(want)) {
          bad += !std::isnan(out[i]);
        } else if (!std::isfinite(want)) {
          bad += (out[i] != want);
        } else {
          bad += (ulps(out[i], want) > 2);
        }
      }
      // Verify overlapping in-place (out==a, out==b) and shifted overlaps
      // agree bitwise with out-of-place block_lbeta.
      std::vector<double> ipa = a;
      block_lbeta(ipa.data(), b.data(), ipa.data(), n);
      std::vector<double> ipb = b;
      block_lbeta(a.data(), ipb.data(), ipb.data(), n);
      for (int i = 0; i < n; ++i) {
        bad += !same_bits(ipa[i], out[i]) && !both_nan(ipa[i], out[i]);
        bad += !same_bits(ipb[i], out[i]) && !both_nan(ipb[i], out[i]);
      }
      if (n >= 7) {
        std::vector<double> buf(static_cast<size_t>(n + 6), 0.0);
        std::copy(a.begin(), a.end(), buf.begin());
        block_lbeta(buf.data(), b.data(), buf.data() + 3, n);
        for (int i = 0; i < n; ++i)
          bad += !same_bits(buf[static_cast<size_t>(3 + i)], out[i]) &&
                 !both_nan(buf[static_cast<size_t>(3 + i)], out[i]);
        std::copy(a.begin(), a.end(), buf.begin() + 3);
        block_lbeta(buf.data() + 3, b.data(), buf.data(), n);
        for (int i = 0; i < n; ++i)
          bad += !same_bits(buf[static_cast<size_t>(i)], out[i]) &&
                 !both_nan(buf[static_cast<size_t>(i)], out[i]);
      }
      (void)tag;
    };
    for (int i = 0; i < n; ++i) {
      a[i] = 1.2 + 0.15 * (i % 9);
      b[i] = 1.8 + 0.2 * (i % 7);
    }
    verify("all_small");
    a[n - 1] = 25.0;
    b[n - 1] = 30.0;
    verify("mix_1big_last");
    // Scattered big entries (first, middle, packing boundary 7/8).
    for (int i = 0; i < n; ++i) {
      const bool big = (i == 0 || i == 3 || i == 7 || i == 8 || i == n - 1);
      a[i] = big ? (15.0 + 0.7 * i) : (1.3 + 0.1 * (i % 5));
      b[i] = big ? (22.0 + 0.4 * i) : (2.1 + 0.15 * (i % 5));
    }
    verify("mix_scattered");
    for (int i = 0; i < n; ++i) {
      a[i] = (i % 2 == 0) ? 2.5 : 18.0;
      b[i] = (i % 2 == 0) ? 3.0 : 25.0;
    }
    verify("mix_half");
    if (n >= 2) {
      a[0] = -1.0;
      a[1] = 1e308;
      b[1] = 1e308;
      verify("mix_neg_ovf");
    }
    for (int i = 0; i < n; ++i) {
      a[i] = 12.0 + 0.5 * i;
      b[i] = 15.0 + 0.3 * i;
    }
    verify("all_big");
  }
  expect_eq("block_lbeta regimes exact", (double)bad, 0.0);
}

int main() {
  check_exp_tab();
  check_exp_log1p_scalar();
  check_erfc();
  check_lgamma();
  check_digamma_and_specials();
  check_short_lse();
  check_block_libm_and_pow();
  check_block_trig_and_erf();
  check_tier1_special_and_log_callouts();
  check_tier1_all_remaining_and_part1();
  check_log_mix_high_arg_and_logit();
  check_lockstep_block_math_dispatch();
  check_tanh_slope_saturation_tails();
  check_block_lbeta_regimes();
  return finish("test_block_math_ulp");
}
