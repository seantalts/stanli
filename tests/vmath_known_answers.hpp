// The known-answer inputs and hash of stanli::vmath's exp and log, which
// test_vmath and test_exp_log_sites share: 2^20 inputs per function from the
// spike that measured them, FNV-1a over the result bits, every NaN counted as
// one NaN. A compiler that fuses a multiply and an add changes both hashes.
#ifndef STANLI_TESTS_VMATH_KNOWN_ANSWERS_HPP
#define STANLI_TESTS_VMATH_KNOWN_ANSWERS_HPP

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace vmath_known_answers {

constexpr uint64_t kExpHash = 0x2dc5f4713256795bull;
constexpr uint64_t kLogHash = 0x5a9d64f101b0e756ull;

inline uint64_t bits(double d) {
  uint64_t u;
  std::memcpy(&u, &d, 8);
  return u;
}
inline double from_bits(uint64_t u) {
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

struct Rng {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  // Uniform in [a, b). t * s is exact (s is a power of two), so the inputs do
  // not depend on whether the compiler fuses a + t * s.
  double uniform(double a, double b) {
    const double s = std::ldexp(1.0, std::ilogb(b - a) + 1 - 53);
    for (;;) {
      const double x = a + double(next() >> 11) * s;
      if (x < b) return x;
    }
  }
};

inline std::vector<double> inputs(bool is_log) {
  std::vector<double> x;
  Rng g{is_log ? 0x10611ull : 0xe4911ull};
  const int n = 1 << 18;
  if (!is_log) {
    for (int i = 0; i < n; ++i) x.push_back(g.uniform(-30, 30));
    for (int i = 0; i < n; ++i) x.push_back(g.uniform(-750, 715));
    for (int i = 0; i < n / 2; ++i) x.push_back(g.uniform(-1e-6, 1e-6));
  } else {
    for (int i = 0; i < n; ++i) x.push_back(g.uniform(0.5, 2.0));
    for (int i = 0; i < n; ++i) x.push_back(g.uniform(1e-3, 1e3));
    for (int i = 0; i < n / 2; ++i) x.push_back(g.uniform(1 - 1e-3, 1 + 1e-3));
  }
  for (int i = 0; i < n / 2; ++i) x.push_back(from_bits(g.next()));
  const double special[] = {0.0,
                            -0.0,
                            std::numeric_limits<double>::denorm_min(),
                            -std::numeric_limits<double>::denorm_min(),
                            0x1p-1022,
                            -0x1p-1022,
                            1.0,
                            -1.0,
                            std::numeric_limits<double>::max(),
                            -std::numeric_limits<double>::max(),
                            std::numeric_limits<double>::infinity(),
                            -std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN(),
                            709.782712893384,
                            -745.1332191019411,
                            -708.3964185322641,
                            0x1p-54,
                            -0x1p-54};
  const size_t k = sizeof special / sizeof special[0];
  while (x.size() < (1u << 20)) x.push_back(special[x.size() % k]);
  return x;
}

inline uint64_t fnv(const std::vector<double>& y) {
  uint64_t h = 1469598103934665603ull;
  for (double v : y) {
    const uint64_t b = std::isnan(v) ? 0x7ff8000000000000ull : bits(v);
    for (int k = 0; k < 8; ++k) {
      h ^= (b >> (8 * k)) & 0xff;
      h *= 1099511628211ull;
    }
  }
  return h;
}

}  // namespace vmath_known_answers

#endif
