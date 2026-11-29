// Writes tests/vmath_reference.inc: inputs for exp and log with their
// correctly rounded values from MPFR at 320 bits, and how far the true value
// is from that double. test_vmath reads the file to measure the error of
// stanli::vmath in ULP.
//
//   c++ -O2 -std=c++17 tools/vmath_reference.cpp -o vmath_reference \
//     $(pkg-config --cflags --libs mpfr)
//   ./vmath_reference > tests/vmath_reference.inc
//
// The inputs are fixed: a seeded generator, the bounds at which stanli's exp
// changes path, and the inputs where an earlier measurement found the
// largest errors.
#include <mpfr.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kMax = std::numeric_limits<double>::max();
constexpr double kMinSub = std::numeric_limits<double>::denorm_min();
constexpr long kPrec = 320;

struct Rng {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  // Uniform in [a, b). t * s is exact, so a compiler that fuses a + t * s
  // gives the same inputs.
  double uniform(double a, double b) {
    const double s = std::ldexp(1.0, std::ilogb(b - a) + 1 - 53);
    for (;;) {
      const double x = a + double(next() >> 11) * s;
      if (x < b) return x;
    }
  }
  // A random significand in a binade drawn uniformly from [lo, hi].
  double binade(int lo, int hi) {
    const int e = lo + static_cast<int>(next() % uint64_t(hi - lo + 1));
    const double m = 1.0 + double(next() >> 12) * 0x1p-52;
    return std::ldexp(m, e);
  }
};

int ulp_exponent(double r) {
  if (r == 0 || std::fabs(r) < 0x1p-1022) return -1074;
  return std::ilogb(r) - 52;
}

// The correctly rounded value of f(x), and (true value - r) / ulp(r).
void reference(bool is_log, double x, double* r, double* lo) {
  mpfr_t v, a, d;
  mpfr_inits2(kPrec, v, a, (mpfr_ptr)0);
  mpfr_init2(d, kPrec + 64);
  mpfr_set_d(a, x, MPFR_RNDN);
  if (is_log)
    mpfr_log(v, a, MPFR_RNDN);
  else
    mpfr_exp(v, a, MPFR_RNDN);
  *r = mpfr_get_d(v, MPFR_RNDN);
  *lo = 0;
  if (std::isfinite(*r)) {
    mpfr_sub_d(d, v, *r, MPFR_RNDN);
    mpfr_mul_2si(d, d, -ulp_exponent(*r), MPFR_RNDN);
    *lo = mpfr_get_d(d, MPFR_RNDN);
  }
  mpfr_clears(v, a, d, (mpfr_ptr)0);
}

// b and the 8 doubles on either side of it.
void around(std::vector<double>& x, double b) {
  double lo = b, hi = b;
  for (int k = 0; k < 8; ++k) {
    lo = std::nextafter(lo, -kInf);
    hi = std::nextafter(hi, kInf);
    x.push_back(lo);
    x.push_back(hi);
  }
  x.push_back(b);
}

std::vector<double> exp_inputs() {
  std::vector<double> x;
  Rng g{0xe4911ull};
  for (int i = 0; i < 600; ++i) x.push_back(g.uniform(-30, 30));
  for (int i = 0; i < 200; ++i) x.push_back(g.uniform(-745.2, -700));
  for (int i = 0; i < 200; ++i) x.push_back(g.uniform(700, 709.8));
  for (int i = 0; i < 200; ++i) x.push_back(g.uniform(-708.4, -670.2));
  for (int i = 0; i < 200; ++i)
    x.push_back((i & 1 ? -1 : 1) * g.binade(-60, -27));
  for (int i = 0; i < 100; ++i) x.push_back(g.uniform(-1100, 1100));
  // The bounds of the single-step path, of the two-step path, of the
  // near-zero case and of the scalar code, and where the result overflows,
  // turns subnormal and underflows to 0.
  for (double b : {0x1.62e3d73697a3p+9, -0x1.4f2354fd98bf3p+9,
                   0x1.ffbcd12f288b1p+9, -0x1.61da5d84bbe02p+9, 0x1p-54,
                   -0x1p-54, 1024.0, -1024.0, 709.782712893384,
                   -745.1332191019411, -708.3964185322641, 512.0, -512.0})
    around(x, b);
  // The largest errors in an earlier measurement of 1e6 inputs per range,
  // and an input where a single rounding step would round twice.
  for (double w :
       {0x1.5cbfc99b822ep+0, -0x1.19bd10ebdcd0fp+1, 0x1.358e1df38307fp+5,
        0x1.5e61c0e32205fp+9, -0x1.624c11b877ab1p+9, -0x1.854f1000a1326p-34,
        -0x1.61d95359986c5p+9})
    x.push_back(w);
  for (double s : {0.0, -0.0, kMinSub, -kMinSub, 0x1p-1022, -0x1p-1022, 1.0,
                   -1.0, kMax, -kMax, kInf, -kInf})
    x.push_back(s);
  return x;
}

std::vector<double> log_inputs() {
  std::vector<double> x;
  Rng g{0x10611ull};
  for (int i = 0; i < 600; ++i) x.push_back(g.uniform(0.5, 2.0));
  for (int i = 0; i < 400; ++i)
    x.push_back(g.uniform(1.0 - 0x1p-4, 1.0 + 0x1.09p-4));
  for (int i = 0; i < 400; ++i) x.push_back(g.binade(-1022, 1023));
  for (int i = 0; i < 200; ++i)
    x.push_back(double(g.next() >> 12) * kMinSub + kMinSub);
  for (int i = 0; i < 200; ++i) x.push_back(g.uniform(1e-3, 1e3));
  // 1, the bounds of the near-1 polynomial, the smallest normal number and
  // the largest finite one.
  for (double b : {1.0, 1.0 - 0x1p-4, 1.0 + 0x1.09p-4, 0x1p-1022}) around(x, b);
  double top = kMax;
  for (int k = 0; k < 8; ++k, top = std::nextafter(top, 0.0)) x.push_back(top);
  for (double w :
       {0x1.da0aac48e615cp-1, 0x1.1a52e31c53daap+0, 0x1.c3e8644dea282p-1,
        0x1.22052dfc83b32p+0, 0x1.ff81db12bfc8ap-1, 0x1.17655e4p-1047,
        0x1.ff8185026e657p-1})
    x.push_back(w);
  for (double s : {0.0, -0.0, kMinSub, -kMinSub, -1.0, -kMax, kInf, -kInf})
    x.push_back(s);
  return x;
}

void print_double(double v) {
  if (std::isnan(v))
    std::printf("kNaN");
  else if (std::isinf(v))
    std::printf(v > 0 ? "kInf" : "-kInf");
  else
    std::printf("%a", v);
}

void table(const char* name, bool is_log, const std::vector<double>& xs) {
  std::printf("const VmathReference %s[] = {\n", name);
  for (double x : xs) {
    double r, lo;
    reference(is_log, x, &r, &lo);
    std::printf("    {");
    print_double(x);
    std::printf(", ");
    print_double(r);
    std::printf(", %.17g},\n", lo);
  }
  std::printf("};\n");
}

}  // namespace

int main() {
  mpfr_set_emin(mpfr_get_emin_min());
  mpfr_set_emax(mpfr_get_emax_max());
  std::printf(
      "// Generated by tools/vmath_reference.cpp with MPFR %s at %ld bits.\n"
      "// Each row is {x, r, lo}: r is f(x) correctly rounded, and lo is\n"
      "// (f(x) - r) / ulp(r). Do not edit by hand.\n",
      mpfr_get_version(), kPrec);
  table("kExpReference", false, exp_inputs());
  table("kLogReference", true, log_inputs());
  return 0;
}
