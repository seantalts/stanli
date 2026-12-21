// prod() of a container, without overflow or underflow in its partial
// products.
#ifndef STANLI_SCALED_PRODUCT_HPP
#define STANLI_SCALED_PRODUCT_HPP

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace stanli {

// x[0] * ... * x[n - 1], 1 when n == 0. The factors multiply in ascending
// order. When a partial product leaves the normal range although the final
// one need not, the product is taken again on the factors' significands, with
// the exponents summed apart, so [1e200, 1e200, 1e-200, 1e-200, 3] gives 3,
// as Stan Math's Eigen reduction does, where a plain product gives +inf.
// (Eigen's packets can leave the range themselves: Stan Math gives +inf for
// [1e300, 1e300, 1e-300], and this gives 1e300.)
// Scaling by a power of two is exact, so where no partial leaves the normal
// range both give the same bits. A zero, infinite or NaN factor makes the
// plain product the answer, with its IEEE sign, infinity or NaN.
inline double scaled_product(const double* x, int64_t n) {
  double product = 1.0;
  bool normal = true;
  for (int64_t i = 0; i < n; ++i) {
    product *= x[i];
    const double magnitude = std::fabs(product);
    normal &= magnitude >= DBL_MIN && magnitude <= DBL_MAX;
  }
  if (normal) return product;
  for (int64_t i = 0; i < n; ++i)
    if (x[i] == 0.0 || !std::isfinite(x[i])) return product;
  double significand = 1.0;
  int64_t exponent = 0;
  for (int64_t i = 0; i < n; ++i) {
    int e = 0;
    significand *= std::frexp(x[i], &e);
    exponent += e;
    significand = std::frexp(significand, &e);
    exponent += e;
  }
  // Far enough past either limit that ldexp still gives +-inf or +-0.
  constexpr int64_t kLimit = 4096;
  if (exponent > kLimit) exponent = kLimit;
  if (exponent < -kLimit) exponent = -kLimit;
  return std::ldexp(significand, static_cast<int>(exponent));
}

}  // namespace stanli

#endif  // STANLI_SCALED_PRODUCT_HPP
