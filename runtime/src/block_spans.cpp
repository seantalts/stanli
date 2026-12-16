// Span entry points of block_spans.hpp, compiled for the baseline ISA only.
#include <stanli/block_spans.hpp>
#include <stanli/block_math.hpp>

#include <cstring>

namespace stanli {
namespace block_math {

namespace {

using BlockFn = void (*)(const double*, double*, int);

// fn over in[0, n) in chunks of kB lanes. The polynomials of a
// STANLI_BLOCK_POLY build treat each lane alone, so a chunk goes straight
// through. Eigen's array functions do not: the elements before out's first
// aligned packet, and those after the last whole packet, take a scalar libm
// call. There each chunk goes through aligned buffers, padded with 1.0 to
// whole packets, so every element takes the packet function.
inline void run_span(BlockFn fn, const double* in, double* out,
                     int64_t n) noexcept {
#if STANLI_BLOCK_POLY
  for (int64_t off = 0; off < n; off += kB) {
    const int m = static_cast<int>(n - off < kB ? n - off : kB);
    fn(in + off, out + off, m);
  }
#else
  constexpr int kPacket = Eigen::internal::packet_traits<double>::size;
  static_assert(kB % kPacket == 0, "a block holds whole packets");
  alignas(64) double a[kB];
  alignas(64) double b[kB];
  for (int64_t off = 0; off < n; off += kB) {
    const int m = static_cast<int>(n - off < kB ? n - off : kB);
    const int padded = (m + kPacket - 1) / kPacket * kPacket;
    std::memcpy(a, in + off, static_cast<size_t>(m) * sizeof(double));
    for (int i = m; i < padded; ++i) a[i] = 1.0;
    fn(a, b, padded);
    std::memcpy(out + off, b, static_cast<size_t>(m) * sizeof(double));
  }
#endif
}

void exp_block(const double* in, double* out, int nb) noexcept {
  block_exp(in, out, nb);
}
void log1p_block(const double* in, double* out, int nb) noexcept {
  block_log1p_unchecked(in, out, nb);
}

}  // namespace

void exp_span(const double* in, double* out, int64_t n) noexcept {
  run_span(exp_block, in, out, n);
}
void log1p_span(const double* in, double* out, int64_t n) noexcept {
  run_span(log1p_block, in, out, n);
}

}  // namespace block_math
}  // namespace stanli
