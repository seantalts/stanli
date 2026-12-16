// exp and log1p over a span of any length, for C++ kernels that loop
// over elements. They run the 64-lane helpers of block_math.hpp, which
// these out-of-line entry points keep out of the kernel files: some kernel
// files are compiled a second time for AVX2 (STANLI_AVX2_KERNELS), and an
// inline block_math helper there would be a second, different definition
// of the same function. This header includes no Eigen or Stan Math.
//
// The bits of out[i] depend on in[i] alone, not on n or on where the
// element sits in the span: every element takes the same vector path.
// (Eigen's array functions take a scalar libm call for the elements before
// the first aligned packet and after the last whole one.) Kernels can
// therefore split rows across threads, or call these on a row or on many
// rows, and get the same bits. in and out may be the same buffer, but must
// not overlap otherwise.
#ifndef STANLI_BLOCK_SPANS_HPP
#define STANLI_BLOCK_SPANS_HPP

#include <cstdint>

namespace stanli {
namespace block_math {

// out[i] = exp(in[i]).
void exp_span(const double* in, double* out, int64_t n) noexcept;
// out[i] = log1p(in[i]), with no check that in[i] >= -1: fastest for
// in[i] in [0, 1], the range of log1p(exp(-|z|)).
void log1p_span(const double* in, double* out, int64_t n) noexcept;

}  // namespace block_math
}  // namespace stanli

#endif
