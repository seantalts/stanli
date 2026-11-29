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

#include <cstddef>

namespace stanli::vmath {

double exp(double x);
double log(double x);

// y[i] = exp(x[i]) for i < n. y may be x itself; the two must not overlap
// otherwise.
void exp(const double* x, double* y, std::size_t n);
void log(const double* x, double* y, std::size_t n);

// The span functions at a given number of lanes (1, 2 or 4), for the tests
// that compare them. They return false, and write nothing, when this build
// or this CPU lacks that width.
bool exp_lanes(int width, const double* x, double* y, std::size_t n);
bool log_lanes(int width, const double* x, double* y, std::size_t n);

// The widest form that the span functions use in this process.
int lanes();

}  // namespace stanli::vmath

#endif
