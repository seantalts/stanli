// Pure-double std_normal_lcdf value and derivative, for ordered_probit
// (matrix_ordered.cpp). runtime/stdlib/special/std_normal_lcdf.stanfunctions
// defines the same function for every other caller; keep the two in step.
// ordered_probit stays in C++ because, measured on 2026-12-18, the stdlib form
// ran its large-N gradients 1.7x slower (78 vs 136 us for N = 2000) on macOS
// arm64.
// Matches deps/math/stan/math/prim/prob/{std_normal,normal}_lcdf.hpp:
// Cody (1969) far-tail value, piecewise degree-6 Taylor polynomials, and
// Abramowitz & Stegun (1964) 7.1.26 derivative.
#ifndef STANLI_KERNELS_STD_NORMAL_LCDF_HPP
#define STANLI_KERNELS_STD_NORMAL_LCDF_HPP

#include <stan/math/prim/fun/constants.hpp>

#include <cmath>
#include <limits>

namespace stanli {

// Cold far-tail Cody (1969) value for std_normal_lcdf (scaled_y <= -4.0).
// Kept out of line so Clang under -fno-math-errno never speculates pow()/log()
// on ordinary inputs (scaled_y > -4.0). Value branches match Stan Math
// bit-for-bit; derivative polynomials use t2*t2 / t4*t2 rather than pow(t,4/6).
[[gnu::noinline]] inline double std_normal_lcdf_far_tail_val(double scaled_y,
                                                             double x2) {
  static const double kLogMax = std::log(std::numeric_limits<double>::max());
  if (10.0 * std::log(std::fabs(scaled_y)) < kLogMax) {
    const double x4 = std::pow(scaled_y, 4);
    const double x6 = std::pow(scaled_y, 6);
    const double x8 = std::pow(scaled_y, 8);
    const double x10 = std::pow(scaled_y, 10);
    const double temp_p =
        0.000658749161529837803157 + 0.0160837851487422766278 / x2 +
        0.125781726111229246204 / x4 + 0.360344899949804439429 / x6 +
        0.305326634961232344035 / x8 + 0.0163153871373020978498 / x10;
    const double temp_q =
        -0.00233520497626869185443 - 0.0605183413124413191178 / x2 -
        0.527905102951428412248 / x4 - 1.87295284992346047209 / x6 -
        2.56852019228982242072 / x8 - 1.0 / x10;
    return stan::math::LOG_HALF +
           std::log(stan::math::INV_SQRT_PI + (temp_p / temp_q) / x2) -
           std::log(-scaled_y) - x2;
  }
  return stan::math::negative_infinity();
}

// Cold upper-tail derivative w.r.t. scaled_y (scaled_y > 2.9). Out of line
// so Clang never speculates exp(-x2) on ordinary inputs.
[[gnu::noinline]] inline double std_normal_lcdf_upper_tail_dncdf(
    double scaled_y, double x2) {
  const double t = 1.0 / (1.0 + 0.3275911 * scaled_y);
  const double t2 = t * t;
  const double t4 = t2 * t2;
  const double exp_m_x2 = std::exp(-x2);
  return stan::math::INV_SQRT_PI * exp_m_x2 /
         (1.0 - exp_m_x2 * (0.254829592 - 0.284496736 * t + 1.421413741 * t2 -
                            1.453152027 * t2 * t + 1.061405429 * t4));
}

// Value given scaled_y = argument * INV_SQRT_TWO (or (y - mu)/(sigma*SQRT_TWO))
// and x2 = scaled_y * scaled_y.
inline double std_normal_lcdf_val_scaled(double scaled_y, double x2) {
  if (scaled_y > -4.0) {
    const double e = std::erfc(std::fabs(scaled_y));
    if (scaled_y > 0.0) {
      double val = std::log1p(-0.5 * e);
      if (std::isnan(val)) val = 0.0;
      return val;
    }
    return std::log(e) + stan::math::LOG_HALF;
  }
  return std_normal_lcdf_far_tail_val(scaled_y, x2);
}

// Derivative w.r.t. scaled_y (dncdf_log in Stan Math) given scaled_y and x2.
// The branches follow runtime/stdlib/special/std_normal_lcdf.stanfunctions:
// the common range [-29, 0.1] is tested first, so that it does not pass the
// tests of the seven other pieces, and one test guards the cubic corrections
// below -2.1. NaN fails every test, as in Stan Math's chain.
inline double std_normal_lcdf_dncdf_scaled(double scaled_y, double x2) {
  double dnlcdf;
  if (scaled_y <= 0.1 && scaled_y >= -29.0) {
    const double t = 1.0 / (1.0 - 0.3275911 * scaled_y);
    const double t2 = t * t;
    const double t4 = t2 * t2;
    dnlcdf = 2.0 * stan::math::INV_SQRT_PI /
             (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t -
              1.453152027 * t4 + 1.061405429 * t4 * t);
    if (scaled_y < -2.1) {
      if (scaled_y < -17.0) {
        dnlcdf += 0.0001263257217272 * x2 * scaled_y + 0.0123586859488623 * x2 -
                  0.0860505264736028 * scaled_y - 1.252783383752970;
      } else if (scaled_y < -7.0) {
        dnlcdf += 0.000471585349920831 * x2 * scaled_y +
                  0.0296839305424034 * x2 + 0.207402143352332 * scaled_y +
                  0.425316974683324;
      } else if (scaled_y < -3.9) {
        dnlcdf += -0.0006972280656443 * x2 * scaled_y +
                  0.0068218494628567 * x2 + 0.0585761964460277 * scaled_y +
                  0.1034397670201370;
      } else {
        dnlcdf += -0.0018742199480885 * x2 * scaled_y -
                  0.0097119598291202 * x2 - 0.0170137970924080 * scaled_y -
                  0.0100428567412041;
      }
    }
  } else if (scaled_y > 2.9) {
    dnlcdf = std_normal_lcdf_upper_tail_dncdf(scaled_y, x2);
  } else if (scaled_y > 2.5) {
    const double t = scaled_y - 2.7;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    dnlcdf = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2 -
             0.008029540137 * t2 * t + 0.008232190507 * t4 -
             0.005692364250 * t4 * t + 0.002399496363 * t6;
  } else if (scaled_y > 2.1) {
    const double t = scaled_y - 2.3;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    dnlcdf = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2 -
             0.03326906904 * t2 * t + 0.02482478940 * t4 -
             0.009883071924 * t4 * t - 0.0002771362254 * t6;
  } else if (scaled_y > 1.5) {
    const double t = scaled_y - 1.85;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    dnlcdf = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2 -
             0.09274533184 * t2 * t + 0.03543327418 * t4 +
             0.005644855518 * t4 * t - 0.01111434424 * t6;
  } else if (scaled_y > 0.8) {
    const double t = scaled_y - 1.15;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    dnlcdf = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2 -
             0.09748053605 * t2 * t - 0.04347986191 * t4 +
             0.02182506378 * t4 * t + 0.01074751427 * t6;
  } else if (scaled_y > 0.1) {
    const double t = scaled_y - 0.45;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    const double t6 = t4 * t2;
    dnlcdf = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2 +
             0.04700850676 * t2 * t - 0.03478651979 * t4 -
             0.01772675404 * t4 * t + 0.0006577254811 * t6;
  } else if (scaled_y < -29.0) {
    const double inv_x2 = 1.0 / x2;
    dnlcdf = -2.0 * scaled_y /
             (1.0 + inv_x2 * (-0.5 + inv_x2 * (0.75 + inv_x2 * -1.875)));
  } else {
    // NaN.
    dnlcdf = stan::math::positive_infinity();
  }
  return dnlcdf;
}

inline double std_normal_lcdf_val_deriv(double x, double* deriv) {
  const double scaled_y = x * stan::math::INV_SQRT_TWO;
  const double x2 = scaled_y * scaled_y;
  const double val = std_normal_lcdf_val_scaled(scaled_y, x2);
  if (deriv) {
    *deriv =
        std_normal_lcdf_dncdf_scaled(scaled_y, x2) * stan::math::INV_SQRT_TWO;
  }
  return val;
}

}  // namespace stanli

#endif  // STANLI_KERNELS_STD_NORMAL_LCDF_HPP
