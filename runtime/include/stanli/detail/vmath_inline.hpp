// The one-value exp and log of stanli::vmath, inline so that a kernel that
// takes the log of a few values pays no call. vmath.cpp compiles the same
// kernels at 2 and 4 lanes; see there for the algorithms and the reason that
// every form gives the same bits.
//
// That holds only if no compiler fuses a multiply into an add in the code
// that this header is inlined into. Clang would not fuse it by default,
// because each multiply and add is its own function, but GCC fuses across
// statements on any target with fused multiply-add. So every translation
// unit that includes this header must be compiled with -ffp-contract=off:
// CMake sets that flag, and STANLI_FP_CONTRACT_OFF beside it, on every
// target that links stanmath, and this check stops any other.
#ifndef STANLI_DETAIL_VMATH_INLINE_HPP
#define STANLI_DETAIL_VMATH_INLINE_HPP

#if !defined(STANLI_FP_CONTRACT_OFF)
#error "stanli/vmath.hpp needs -ffp-contract=off and STANLI_FP_CONTRACT_OFF"
#endif

#include <stanli/detail/vmath_tables.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace stanli::vmath::detail {

// Packets that left the fast path in this thread (vmath.cpp), for tests.
std::uint64_t& rare_path_count();

// Each translation unit gets its own copy of the code below, so a unit that
// is compiled for AVX2 cannot lend its copy to baseline code.
namespace {

using namespace tables;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kMax = std::numeric_limits<double>::max();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

inline uint64_t as_bits(double d) {
  uint64_t u;
  std::memcpy(&u, &d, 8);
  return u;
}
inline double as_double(uint64_t u) {
  double d;
  std::memcpy(&d, &u, 8);
  return d;
}

// The operations on one value. mul_add(a, b, c) is a * b + c with two
// roundings.
struct S1 {
  using P = double;
  using U = uint64_t;
  using M = bool;
  static P set(double v) { return v; }
  static U setu(uint64_t v) { return v; }
  static P load(const double* p) { return *p; }
  static void store(double* p, P v) { *p = v; }
  static P add(P a, P b) { return a + b; }
  static P sub(P a, P b) { return a - b; }
  static P mul(P a, P b) { return a * b; }
  static P mul_add(P a, P b, P c) { return add(mul(a, b), c); }
  static P abs(P a) { return std::fabs(a); }
  static U asU(P a) { return as_bits(a); }
  static P asP(U a) { return as_double(a); }
  static U addu(U a, U b) { return a + b; }
  static U subu(U a, U b) { return a - b; }
  static U andu(U a, U b) { return a & b; }
  static U oru(U a, U b) { return a | b; }
  static U xoru(U a, U b) { return a ^ b; }
  template <int K>
  static U shr(U a) {
    return a >> K;
  }
  template <int K>
  static U shl(U a) {
    return a << K;
  }
  static M lt(P a, P b) { return a < b; }
  static M le(P a, P b) { return a <= b; }
  static M eq(P a, P b) { return a == b; }
  static M ngt(P a, P b) { return !(a > b); }
  static M both(M a, M b) { return a && b; }
  static P sel(M m, P a, P b) { return m ? a : b; }
  static bool all(M m) { return m; }
  static bool any(M m) { return m; }
  // a = base[2 i], b = base[2 i + 1], for i < 128.
  static void pair(const double* base, U i, P& a, P& b) {
    a = base[2 * i];
    b = base[2 * i + 1];
  }
};

// The rare paths stay out of line, so that the hot loop keeps its constants
// in registers.
#define STANLI_VMATH_COLD __attribute__((noinline))
#define STANLI_VMATH_FN inline
#include <stanli/detail/vmath_kernels.inc>
#undef STANLI_VMATH_FN
#undef STANLI_VMATH_COLD

}  // namespace
}  // namespace stanli::vmath::detail

#endif
