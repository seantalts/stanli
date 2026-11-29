// stanli's own exp and log on doubles.
//
// The algorithms are the scalar exp and log of ARM Optimized Routines, which
// glibc also uses. They take no fused multiply-add, so every form below gives
// the same bits for the same input on every platform and compiler: the one
// value form, and the 2 and 4 lane forms that the span functions use. A
// value's result does not depend on its position in a span or on its
// neighbours. The largest errors measured against MPFR are 0.509 ULP for exp
// and 0.517 ULP for log.
//
// Special values give the classes that libm gives: exp(-inf) = 0,
// exp(inf) = inf, log(0) = -inf, log(inf) = inf, log of a negative number
// is NaN, and NaN gives NaN. They do not set errno.
#ifndef STANLI_VMATH_HPP
#define STANLI_VMATH_HPP

#include <stanli/detail/vmath_inline.hpp>

#include <cstddef>
#include <cstdint>

namespace stanli::vmath {

namespace detail {
// Spans of this length or less loop over the one-value form in the caller's
// code: a call costs more than packets save on a few values.
inline constexpr std::size_t kShortSpan = 4;

void exp_span(const double* x, double* y, std::size_t n);
void log_span(const double* x, double* y, std::size_t n);
}  // namespace detail

inline double exp(double x) { return detail::exp_one(x); }
inline double log(double x) { return detail::log_one(x); }

// y[i] = exp(x[i]) for i < n. y may be x itself; the two must not overlap
// otherwise.
inline void exp(const double* x, double* y, std::size_t n) {
  if (n > detail::kShortSpan) return detail::exp_span(x, y, n);
  for (std::size_t i = 0; i < n; ++i) y[i] = detail::exp_one(x[i]);
}
inline void log(const double* x, double* y, std::size_t n) {
  if (n > detail::kShortSpan) return detail::log_span(x, y, n);
  for (std::size_t i = 0; i < n; ++i) y[i] = detail::log_one(x[i]);
}

// The span functions at a given number of lanes (1, 2 or 4), for the tests
// that compare them. They return false, and write nothing, when this build
// or this CPU lacks that width.
bool exp_lanes(int width, const double* x, double* y, std::size_t n);
bool log_lanes(int width, const double* x, double* y, std::size_t n);

// The widest form that the span functions use in this process.
int lanes();

// The packets of 2 or 4 values that left the fast path in this thread, for
// tests: a packet goes there when one of its values is zero, negative,
// subnormal, infinite or NaN (log) or outside the main range (exp).
inline std::uint64_t rare_path_packets() { return detail::rare_path_count(); }

}  // namespace stanli::vmath

#endif
