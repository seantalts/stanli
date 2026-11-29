// stanli::vmath's exp and log: a known-answer hash, the same bits at every
// width, position and length, the classes of special values, and the error
// against MPFR. The test uses only the standard library, so the WebAssembly
// build runs it too.
#include <stanli/vmath.hpp>

#include "expect.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kMax = std::numeric_limits<double>::max();
constexpr double kMinSub = std::numeric_limits<double>::denorm_min();

struct VmathReference {
  double x, r, lo;
};
#include "vmath_reference.inc"

constexpr int kWidths[] = {1, 2, 4};

uint64_t bits(double d) {
  uint64_t u;
  std::memcpy(&u, &d, 8);
  return u;
}
double from_bits(uint64_t u) {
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

double scalar(bool is_log, double x) {
  return is_log ? stanli::vmath::log(x) : stanli::vmath::exp(x);
}

bool lanes(bool is_log, int width, const double* x, double* y, size_t n) {
  return is_log ? stanli::vmath::log_lanes(width, x, y, n)
                : stanli::vmath::exp_lanes(width, x, y, n);
}

const char* name(bool is_log) { return is_log ? "log" : "exp"; }

// ---- known answers ---------------------------------------------------------
// The inputs and the hash of the spike that measured these functions: 2^20
// inputs per function, FNV-1a over the result bits, every NaN counted as one
// NaN. A compiler that fuses a multiply and an add changes both hashes.
constexpr uint64_t kExpHash = 0x2dc5f4713256795bull;
constexpr uint64_t kLogHash = 0x5a9d64f101b0e756ull;

std::vector<double> known_answer_inputs(bool is_log) {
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
                            kMinSub,
                            -kMinSub,
                            0x1p-1022,
                            -0x1p-1022,
                            1.0,
                            -1.0,
                            kMax,
                            -kMax,
                            kInf,
                            -kInf,
                            kNaN,
                            709.782712893384,
                            -745.1332191019411,
                            -708.3964185322641,
                            0x1p-54,
                            -0x1p-54};
  const size_t k = sizeof special / sizeof special[0];
  while (x.size() < (1u << 20)) x.push_back(special[x.size() % k]);
  return x;
}

uint64_t fnv(const std::vector<double>& y) {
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

void check_hash(const std::string& what, const std::vector<double>& y,
                uint64_t want) {
  const uint64_t got = fnv(y);
  if (got != want) {
    ++failures;
    std::printf("FAIL %s: hash %016llx, want %016llx\n", what.c_str(),
                (unsigned long long)got, (unsigned long long)want);
  }
}

void test_known_answers() {
  for (bool is_log : {false, true}) {
    const std::vector<double> x = known_answer_inputs(is_log);
    const uint64_t want = is_log ? kLogHash : kExpHash;
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = scalar(is_log, x[i]);
    check_hash(std::string(name(is_log)) + " one value", y, want);
    if (is_log)
      stanli::vmath::log(x.data(), y.data(), x.size());
    else
      stanli::vmath::exp(x.data(), y.data(), x.size());
    check_hash(std::string(name(is_log)) + " span", y, want);
    for (int w : kWidths)
      if (lanes(is_log, w, x.data(), y.data(), x.size()))
        check_hash(
            std::string(name(is_log)) + " " + std::to_string(w) + " lanes", y,
            want);
  }
}

// ---- every width, position and length -------------------------------------
// Values from every path of both functions: ordinary arguments, the bounds
// where exp changes path, subnormal numbers, zeros, infinities and NaN.
std::vector<double> mixed_values(bool is_log, Rng& g, size_t n) {
  std::vector<double> v(n);
  for (auto& x : v) {
    const uint64_t r = g.next() % 16;
    if (!is_log) {
      if (r < 6)
        x = g.uniform(-30, 30);
      else if (r < 8)
        x = g.uniform(-746, -670);
      else if (r < 10)
        x = g.uniform(700, 1030);
      else if (r < 11)
        x = g.uniform(-1e-15, 1e-15);
      else if (r < 12)
        x = from_bits(g.next());
      else
        x = g.uniform(-2000, 2000);
    } else {
      if (r < 6)
        x = g.uniform(0.5, 2);
      else if (r < 8)
        x = g.uniform(1 - 0x1p-4, 1 + 0x1.09p-4);
      else if (r < 10)
        x = from_bits(g.next() >> 12);  // subnormal or zero
      else if (r < 12)
        x = from_bits(g.next());
      else
        x = g.uniform(1e-300, 1e300);
    }
  }
  return v;
}

std::vector<double> special_values(bool is_log) {
  std::vector<double> s = {
      0.0,      -0.0,   kMinSub, -kMinSub, 0x1p-1022, kMax,   -kMax,
      kInf,     -kInf,  kNaN,    -kNaN,    1.0,       -1.0,   0x1p-54,
      -0x1p-54, 1024.0, -1024.0, 709.78,   -745.2,    -708.0, 0x1p-1040};
  if (is_log) s.push_back(1.0 - 0x1p-4);
  return s;
}

void expect_same(const std::string& what, const double* got, const double* want,
                 size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!(same_bits(got[i], want[i]) ||
          (std::isnan(got[i]) && std::isnan(want[i])))) {
      ++failures;
      if (failures < 30)
        std::printf("FAIL %s at %zu of %zu: x gives %a, want %a\n",
                    what.c_str(), i, n, got[i], want[i]);
      return;
    }
}

// Each width against the one value form, for every length from 1 to 130 at
// four start offsets, in place and not.
void check_spans(bool is_log, const std::vector<double>& x,
                 const std::string& what) {
  const size_t n = x.size();
  std::vector<double> want(n);
  for (size_t i = 0; i < n; ++i) want[i] = scalar(is_log, x[i]);
  for (size_t off = 0; off < 4; ++off) {
    std::vector<double> in(n + off), out(n + off);
    std::copy(x.begin(), x.end(), in.begin() + off);
    for (int w : kWidths) {
      if (!lanes(is_log, w, in.data() + off, out.data() + off, n)) continue;
      const std::string at = what + " " + std::to_string(w) +
                             " lanes n=" + std::to_string(n) + " offset " +
                             std::to_string(off);
      expect_same(at, out.data() + off, want.data(), n);
      std::vector<double> inplace = in;
      lanes(is_log, w, inplace.data() + off, inplace.data() + off, n);
      expect_same(at + " in place", inplace.data() + off, want.data(), n);
    }
    if (is_log)
      stanli::vmath::log(in.data() + off, out.data() + off, n);
    else
      stanli::vmath::exp(in.data() + off, out.data() + off, n);
    expect_same(what + " span n=" + std::to_string(n), out.data() + off,
                want.data(), n);
  }
}

void test_widths_agree() {
  for (bool is_log : {false, true}) {
    Rng g{is_log ? 7u : 11u};
    const std::vector<double> special = special_values(is_log);
    for (size_t n = 1; n <= 130; ++n) {
      check_spans(is_log, mixed_values(is_log, g, n),
                  std::string(name(is_log)) + " mixed");
      // One special value at each position among ordinary values.
      for (size_t p = 0; p < n; ++p) {
        std::vector<double> x(n);
        for (auto& v : x) v = is_log ? g.uniform(0.5, 2) : g.uniform(-30, 30);
        x[p] = special[(n + p) % special.size()];
        check_spans(is_log, x, std::string(name(is_log)) + " special");
      }
    }
  }
}

// ---- special values ---------------------------------------------------------
enum class Kind { NaN, PosInf, NegInf, PosZero, NegZero, Finite };

Kind kind(double v) {
  if (std::isnan(v)) return Kind::NaN;
  if (std::isinf(v)) return v > 0 ? Kind::PosInf : Kind::NegInf;
  if (v == 0) return std::signbit(v) ? Kind::NegZero : Kind::PosZero;
  return Kind::Finite;
}

void test_special_classes() {
  for (bool is_log : {false, true}) {
    for (double x : special_values(is_log)) {
      const double libm = is_log ? std::log(x) : std::exp(x);
      const double ours = scalar(is_log, x);
      char at[96];
      std::snprintf(at, sizeof at, "%s(%a) class", name(is_log), x);
      expect_true(at, kind(ours) == kind(libm));
      std::vector<double> span(8, x), y(8);
      for (int w : kWidths)
        if (lanes(is_log, w, span.data(), y.data(), span.size()))
          expect_true(std::string(at) + " at " + std::to_string(w) + " lanes",
                      kind(y[7]) == kind(libm));
    }
  }
  expect_eq("exp(0)", stanli::vmath::exp(0.0), 1.0);
  expect_eq("exp(-0)", stanli::vmath::exp(-0.0), 1.0);
  expect_eq("exp(-inf)", stanli::vmath::exp(-kInf), 0.0);
  expect_eq("exp(inf)", stanli::vmath::exp(kInf), kInf);
  expect_eq("log(1)", stanli::vmath::log(1.0), 0.0);
  expect_eq("log(0)", stanli::vmath::log(0.0), -kInf);
  expect_eq("log(-0)", stanli::vmath::log(-0.0), -kInf);
  expect_eq("log(inf)", stanli::vmath::log(kInf), kInf);
}

// ---- error against MPFR
// ------------------------------------------------------
int ulp_exponent(double r) {
  if (r == 0 || std::fabs(r) < 0x1p-1022) return -1074;
  return std::ilogb(r) - 52;
}

// |got - f(x)| in ULP of the correctly rounded value, or -1 when the classes
// differ. got - r is exact here, because the two are within a few ULP.
double ulp_error(double got, const VmathReference& ref) {
  if (std::isnan(ref.r) || std::isnan(got))
    return std::isnan(ref.r) && std::isnan(got) ? 0.0 : -1.0;
  if (std::isinf(ref.r) || std::isinf(got)) return got == ref.r ? 0.0 : -1.0;
  if (ref.r == 0 && got == 0 && std::signbit(ref.r) != std::signbit(got))
    return -1.0;
  return std::fabs(std::ldexp(got - ref.r, -ulp_exponent(ref.r)) - ref.lo);
}

constexpr double kMaxUlp = 0.52;

template <size_t N>
void check_reference(bool is_log, const VmathReference (&table)[N]) {
  std::vector<double> x(N), y(N);
  for (size_t i = 0; i < N; ++i) x[i] = table[i].x;
  double worst = 0;
  const auto check = [&](const std::string& form, const double* got) {
    for (size_t i = 0; i < N; ++i) {
      const double e = ulp_error(got[i], table[i]);
      worst = std::max(worst, e);
      if (e < 0 || e > kMaxUlp) {
        ++failures;
        std::printf("FAIL %s(%a) %s: %a, want %a (error %g ULP)\n",
                    name(is_log), table[i].x, form.c_str(), got[i], table[i].r,
                    e);
      }
    }
  };
  for (size_t i = 0; i < N; ++i) y[i] = scalar(is_log, x[i]);
  check("one value", y.data());
  for (int w : kWidths)
    if (lanes(is_log, w, x.data(), y.data(), N))
      check(std::to_string(w) + " lanes", y.data());
  std::printf("%s: %zu MPFR values, largest error %.4f ULP\n", name(is_log), N,
              worst);
}

// ---- exp's bounds
// ------------------------------------------------------------ exp takes
// another path beyond each of these bounds (vmath.cpp). Every width must give
// the one value form's bits for the 1000 doubles on either side of each bound,
// next to ordinary arguments in the same packet, and beside each other.
void test_exp_bounds() {
  const double bounds[] = {0x1.62e3d73697a3p+9,
                           -0x1.4f2354fd98bf3p+9,
                           0x1.ffbcd12f288b1p+9,
                           -0x1.61da5d84bbe02p+9,
                           0x1p-54,
                           -0x1p-54,
                           1024.0,
                           -1024.0,
                           709.782712893384,
                           -745.1332191019411,
                           -708.3964185322641};
  Rng g{3};
  for (double b : bounds) {
    std::vector<double> near, mixed;
    double lo = b, hi = b;
    for (int k = 0; k < 1000; ++k) {
      lo = std::nextafter(lo, -kInf);
      hi = std::nextafter(hi, kInf);
      near.push_back(lo);
      near.push_back(hi);
      mixed.push_back(lo);
      mixed.push_back(g.uniform(-30, 30));
      mixed.push_back(g.uniform(-30, 30));
      mixed.push_back(hi);
    }
    char at[64];
    std::snprintf(at, sizeof at, "exp near %a", b);
    check_spans(false, near, at);
    check_spans(false, mixed, std::string(at) + " mixed");
  }
}

}  // namespace

int main() {
  std::printf("vmath: %d lanes\n", stanli::vmath::lanes());
#if defined(__x86_64__) && !defined(STANLI_VMATH_NO_SIMD)
  __builtin_cpu_init();
  expect_true("a CPU with AVX2 uses 4 lanes",
              !__builtin_cpu_supports("avx2") || stanli::vmath::lanes() == 4);
#endif
  test_known_answers();
  test_widths_agree();
  test_special_classes();
  check_reference(false, kExpReference);
  check_reference(true, kLogReference);
  test_exp_bounds();
  return finish("test_vmath");
}
