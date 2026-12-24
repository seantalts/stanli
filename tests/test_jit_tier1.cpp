// Direct unit tests for process-once veclift-JIT Tier 1 kernels:
//   - dot_value, dot_pullback, bulk_add_adj
//   - block_exp, block_log, block_log1p_unchecked, block_inv_logit,
//     block_log1p_exp, block_erfc, block_lgamma
//
// Tests lengths 0..257, exact in-place aliasing, guard sentinels past n,
// NaN/Inf/+-0.0/subnormals/boundary points, ULP and bit-exactness, fork safety,
// multi-threaded access, and STANLI_DISABLE_JIT=1 fallback.
#include "expect.hpp"

#include <stanli/block_math.hpp>
#include <stanli/jit_env.hpp>
#include <stanli/jit_tier1.hpp>
#include <stanli/stanlir.hpp>

#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

extern "C" void jit_bulk_add_adj(double* __restrict dst,
                                 const double* __restrict src,
                                 int64_t n) noexcept;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kMinNorm = std::numeric_limits<double>::min();
constexpr double kMaxNorm = std::numeric_limits<double>::max();
constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
constexpr double kSentinel = -98765.4321;

uint64_t ulps(double got, double want) {
  if (both_nan(got, want)) return 0;
  return ulp_distance(got, want);
}

bool env_is_disabled() {
  return stanli::jit_env::env_truthy("STANLI_DISABLE_JIT_TIER1") ||
         stanli::jit_env::env_truthy("STANLI_NO_JIT_TIER1") ||
         stanli::jit_env::env_truthy("STANLI_NO_JIT");
}

const int kLengths[] = {0,  1,  2,  3,  4,  5,  7,  8,   9,   15,  16,
                        17, 31, 32, 33, 63, 64, 65, 127, 128, 200, 257};

double fb_inv_logit(double x) noexcept { return stan::math::inv_logit(x); }
double fb_log1p_exp(double x) noexcept { return stan::math::log1p_exp(x); }
double fb_lgamma(double x) noexcept { return stan::math::lgamma(x); }

void test_disabled_fallback() {
  expect_true("disabled: available() is false",
              !stanli::jit_tier1::available());
  expect_true("disabled: dispatch_active() is false",
              !stanli::jit_tier1::dispatch_active());
  expect_true("disabled: kernels() is null",
              stanli::jit_tier1::kernels() == nullptr);
#ifndef _WIN32
  std::fflush(nullptr);
  pid_t dpid = ::fork();
  expect_true("disabled fork succeeded", dpid >= 0);
  if (dpid == 0) {
    if (stanli::jit_tier1::kernels() != nullptr) ::_exit(2);
    if (stanli::jit_tier1::dispatch_epoch() != 0) ::_exit(3);
    if (stanli::jit_tier1::dispatch_op<stanli::jit_tier1::BlockUnaryFn>(
            stanli::jit_tier1::Op::block_exp) != nullptr)
      ::_exit(4);
    ::_exit(0);
  }
  int dstatus = 0;
  expect_true("disabled waitpid succeeded",
              ::waitpid(dpid, &dstatus, 0) == dpid);
  expect_true("disabled child exited cleanly",
              WIFEXITED(dstatus) && WEXITSTATUS(dstatus) == 0);
#endif

  double a[5] = {1.0, 2.0, 3.0, -4.0, 0.5};
  double b[5] = {0.5, -1.0, 2.0, 1.5, 4.0};
  double c[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
  expect_eq("disabled dot_value", stanli::ir::dot_value(a, b, 5, 0), 0.5);
  stanli::ir::dot_pullback(c, b, 5, 2.0);
  expect_eq("disabled dot_pullback[0]", c[0], 2.0);
  jit_bulk_add_adj(c, a, 5);
  expect_eq("disabled bulk_add_adj[0]", c[0], 3.0);

  double out[5] = {};
  stanli::block_math::block_exp(a, out, 5);
  expect_true("disabled block_exp", ulps(out[0], std::exp(1.0)) <= 2);
  stanli::block_math::block_log(c, out, 5);
  expect_true("disabled block_log", ulps(out[0], std::log(3.0)) <= 1);
  stanli::block_math::block_log1p_unchecked(b, out, 5);
  expect_true("disabled block_log1p_unchecked",
              ulps(out[0], std::log1p(0.5)) <= 2);
  stanli::block_math::block_inv_logit(a, out, 5);
  expect_true("disabled block_inv_logit",
              ulps(out[0], stan::math::inv_logit(1.0)) <= 4);
  stanli::block_math::block_log1p_exp(a, out, 5);
  expect_true("disabled block_log1p_exp",
              ulps(out[0], stan::math::log1p_exp(1.0)) <= 4);
  stanli::block_math::block_erfc(a, out, 5);
  expect_true("disabled block_erfc", ulps(out[0], std::erfc(1.0)) <= 8);
  stanli::block_math::block_lgamma(c, out, 5);
  expect_true("disabled block_lgamma",
              ulps(out[0], stan::math::lgamma(3.0)) <= 2);
}

#if STANLI_JIT_TIER1_DECL

void test_dot_and_bulk(const stanli::jit_tier1::Kernels* k) {
  uint64_t rng = 0x123456789abcdef0ULL;
  auto next = [&]() {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(static_cast<int64_t>(rng >> 11)) * 0x1.0p-52 -
           1.0;
  };

  for (int n : kLengths) {
    std::vector<double> a(n + 8, kSentinel), b(n + 8, kSentinel);
    std::vector<double> dst(n + 8, kSentinel), dst_ref(n + 8, kSentinel);
    for (int i = 0; i < n; ++i) {
      a[i] = next() * 3.0;
      b[i] = next() * 3.0;
      dst[i] = next() * 2.0;
      dst_ref[i] = dst[i];
    }

    // dot_value: general and self-aliasing.
    double got = k->dot_value(a.data(), b.data(), n);
    double ref = 0.0;
    for (int i = 0; i < n; ++i) ref += a[i] * b[i];
    if (n == 0) {
      expect_true("dot_value n=0 is +0.0", same_bits(got, 0.0));
    } else {
      const double scale = std::max(1.0, std::fabs(ref));
      expect_true("dot_value n=" + std::to_string(n),
                  std::fabs(got - ref) <= 1e-12 * scale);
    }

    double got_self = k->dot_value(a.data(), a.data(), n);
    double ref_self = 0.0;
    for (int i = 0; i < n; ++i) ref_self += a[i] * a[i];
    const double sscale = std::max(1.0, std::fabs(ref_self));
    expect_true("dot_value self n=" + std::to_string(n),
                std::fabs(got_self - ref_self) <= 1e-12 * sscale);

    // dot_pullback + sentinels (exact bitwise match with unfused scalar loop
    // at every length, preserving non-finite overflow classification).
    const double seed = -1.75;
    k->dot_pullback(dst.data(), b.data(), n, seed);
    for (int i = 0; i < n; ++i) dst_ref[i] = dst_ref[i] + seed * b[i];
    for (int i = 0; i < n; ++i)
      expect_true("dot_pullback n=" + std::to_string(n),
                  same_bits(dst[i], dst_ref[i]));
    for (int i = n; i < n + 8; ++i)
      expect_true("dot_pullback sentinel", same_bits(dst[i], kSentinel));

    // dot_pullback exact in-place (dst == x).
    std::vector<double> ip = b;
    std::vector<double> ip_ref = b;
    k->dot_pullback(ip.data(), ip.data(), n, 0.25);
    for (int i = 0; i < n; ++i) ip_ref[i] = ip_ref[i] + 0.25 * ip_ref[i];
    for (int i = 0; i < n; ++i)
      expect_true("dot_pullback in-place", same_bits(ip[i], ip_ref[i]));

    // bulk_add_adj: 100% bitwise identical to scalar.
    std::vector<double> ba = a, ba_ref = a;
    k->bulk_add_adj(ba.data(), b.data(), n);
    for (int i = 0; i < n; ++i) ba_ref[i] += b[i];
    for (int i = 0; i < n; ++i)
      expect_true("bulk_add_adj bits n=" + std::to_string(n),
                  same_bits(ba[i], ba_ref[i]));
    for (int i = n; i < n + 8; ++i)
      expect_true("bulk_add_adj sentinel", same_bits(ba[i], kSentinel));

    // bulk_add_adj exact in-place.
    std::vector<double> ba_ip = a, ba_ip_ref = a;
    k->bulk_add_adj(ba_ip.data(), ba_ip.data(), n);
    for (int i = 0; i < n; ++i) ba_ip_ref[i] += ba_ip_ref[i];
    for (int i = 0; i < n; ++i)
      expect_true("bulk_add_adj in-place bits",
                  same_bits(ba_ip[i], ba_ip_ref[i]));
  }

  // Signed-zero preservation for dot_pullback.
  for (int n : {1, 3, 4, 7, 8, 17}) {
    std::vector<double> dst(n, -0.0), ones(n, 1.0);
    k->dot_pullback(dst.data(), ones.data(), n, -0.0);
    for (int i = 0; i < n; ++i)
      expect_true("dot_pullback signed zero",
                  dst[i] == 0.0 && std::signbit(dst[i]));
  }

  // Signed-zero preservation for dot_value: empty returns +0.0, nonempty
  // preserves -0.0 when all products are -0.0, and turns +0.0 on mixed signs.
  {
    const double neg0 = -0.0;
    const double pos0 = 0.0;
    const double one = 1.0;
    expect_true("dot_value {-0}*{1}",
                same_bits(k->dot_value(&neg0, &one, 1), -0.0));
    expect_true("dot_value {+0}*{1}",
                same_bits(k->dot_value(&pos0, &one, 1), 0.0));
    for (int n : {1, 2, 3, 4, 7, 8, 9, 16, 17, 32, 33}) {
      std::vector<double> az(n, -0.0), ones(n, 1.0);
      expect_true("dot_value all -0 n=" + std::to_string(n),
                  same_bits(k->dot_value(az.data(), ones.data(), n), -0.0));
      if (n >= 2) {
        az[n - 1] = 0.0;
        expect_true("dot_value mixed -0/+0 n=" + std::to_string(n),
                    same_bits(k->dot_value(az.data(), ones.data(), n), 0.0));
      }
    }
  }

  // Extreme DBL_MAX overflow classification (unfused Mul + Add must overflow
  // to +Inf rather than cancelling inside a fused FMA).
  {
    const double da[3] = {-kMaxNorm, 0.0, kMaxNorm};
    const double db[3] = {1.0, 1.0, 2.0};
    expect_true("dot_value DBL_MAX overflow -> +Inf",
                same_bits(k->dot_value(da, db, 3), kInf));
    for (int n : {1, 3, 4, 7, 8, 17}) {
      std::vector<double> dst(n, -kMaxNorm), x(n, kMaxNorm);
      k->dot_pullback(dst.data(), x.data(), n, 2.0);
      for (int i = 0; i < n; ++i)
        expect_true("dot_pullback DBL_MAX overflow n=" + std::to_string(n),
                    same_bits(dst[i], kInf));
    }
  }

  // Non-finite dot_value / bulk_add_adj.
  double nf_a[4] = {1.0, kInf, 2.0, 3.0};
  double nf_b[4] = {1.0, 1.0, 1.0, 1.0};
  expect_true("dot_value +Inf", std::isinf(k->dot_value(nf_a, nf_b, 4)) &&
                                    k->dot_value(nf_a, nf_b, 4) > 0);
  nf_a[1] = kNaN;
  expect_true("dot_value NaN", std::isnan(k->dot_value(nf_a, nf_b, 4)));
}

void test_block_kernels(const stanli::jit_tier1::Kernels* k) {
  const double above700 = std::nextafter(700.0, kInf);
  const double below700 = std::nextafter(-700.0, -kInf);
  const std::vector<double> vals = {-0.0,
                                    0.0,
                                    kDenorm,
                                    -kDenorm,
                                    0.5 * kMinNorm,
                                    kMinNorm,
                                    std::nextafter(kMinNorm, 0.0),
                                    1e-300,
                                    1e-16,
                                    -1e-16,
                                    1e-8,
                                    -1e-8,
                                    0.1,
                                    0.25,
                                    0.5,
                                    0.84375,
                                    0.9,
                                    1.0,
                                    std::nextafter(1.0, 2.0),
                                    1.25,
                                    std::nextafter(1.25, 0.0),
                                    std::nextafter(1.25, 2.0),
                                    1.4616321449683622,
                                    2.0,
                                    2.5,
                                    2.857142857142857,
                                    3.0,
                                    7.0,
                                    7.99,
                                    8.0,
                                    15.5,
                                    27.25,
                                    27.5,
                                    30.0,
                                    -0.5,
                                    -1.0,
                                    std::nextafter(-1.0, -kInf),
                                    std::nextafter(-1.0, kInf),
                                    -1.25,
                                    -2.0,
                                    -2.5,
                                    -30.0,
                                    36.0,
                                    -36.0,
                                    100.0,
                                    511.0,
                                    512.0,
                                    700.0,
                                    -700.0,
                                    701.0,
                                    -701.0,
                                    above700,
                                    below700,
                                    709.0,
                                    -740.0,
                                    -745.0,
                                    0x1p58,
                                    1e300,
                                    kMaxNorm,
                                    kInf,
                                    -kInf,
                                    kNaN};
  const int nv = static_cast<int>(vals.size());
  const double* lg_tbl = stanli::block_math::stan_lgamma_int_table();

  for (int n : kLengths) {
    std::vector<double> in(n + 8, kSentinel), out(n + 8, kSentinel);
    for (int i = 0; i < n; ++i) in[i] = vals[(i * 7 + n) % nv];

    // block_exp
    std::fill(out.begin(), out.end(), kSentinel);
    k->block_exp(in.data(), out.data(), n);
    for (int i = 0; i < n; ++i) {
      const double want = std::exp(in[i]);
      expect_true("block_exp n=" + std::to_string(n), ulps(out[i], want) <= 2);
      if (!(std::fabs(in[i]) <= 700.0) && !std::isnan(in[i]))
        expect_true("block_exp fallback bits", same_bits(out[i], want));
    }
    for (int i = n; i < n + 8; ++i)
      expect_true("block_exp sentinel", same_bits(out[i], kSentinel));

    // block_exp in-place
    std::vector<double> ip = in;
    k->block_exp(ip.data(), ip.data(), n);
    for (int i = 0; i < n; ++i)
      expect_true("block_exp in-place",
                  same_bits(ip[i], out[i]) || both_nan(ip[i], out[i]));

    // block_log
    std::fill(out.begin(), out.end(), kSentinel);
    k->block_log(in.data(), out.data(), n);
    for (int i = 0; i < n; ++i) {
      const double want = std::log(in[i]);
      expect_true("block_log n=" + std::to_string(n), ulps(out[i], want) <= 1);
      if (!(in[i] >= kMinNorm && in[i] <= kMaxNorm) && !std::isnan(in[i]))
        expect_true("block_log fallback bits", same_bits(out[i], want));
    }
    for (int i = n; i < n + 8; ++i)
      expect_true("block_log sentinel", same_bits(out[i], kSentinel));

    // block_log in-place
    ip = in;
    k->block_log(ip.data(), ip.data(), n);
    for (int i = 0; i < n; ++i)
      expect_true("block_log in-place",
                  same_bits(ip[i], out[i]) || both_nan(ip[i], out[i]));

    // block_log1p_unchecked
    std::fill(out.begin(), out.end(), kSentinel);
    k->block_log1p_unchecked(in.data(), out.data(), n);
    for (int i = 0; i < n; ++i) {
      const double want = std::log1p(in[i]);
      expect_true("block_log1p n=" + std::to_string(n),
                  ulps(out[i], want) <= 2);
      if (in[i] == 0.0)
        expect_true("block_log1p signed zero", same_bits(out[i], in[i]));
      if (!(in[i] >= 0.0 && in[i] <= 1.0) && !std::isnan(in[i]))
        expect_true("block_log1p fallback bits", same_bits(out[i], want));
    }
    for (int i = n; i < n + 8; ++i)
      expect_true("block_log1p sentinel", same_bits(out[i], kSentinel));

    // block_log1p_unchecked in-place
    ip = in;
    k->block_log1p_unchecked(ip.data(), ip.data(), n);
    for (int i = 0; i < n; ++i)
      expect_true("block_log1p in-place",
                  same_bits(ip[i], out[i]) || both_nan(ip[i], out[i]));

    // block_inv_logit
    std::fill(out.begin(), out.end(), kSentinel);
    k->block_inv_logit(in.data(), out.data(), n, &fb_inv_logit);
    for (int i = 0; i < n; ++i) {
      const double want = stan::math::inv_logit(in[i]);
      expect_true("block_inv_logit n=" + std::to_string(n),
                  ulps(out[i], want) <= 4);
      if (!(std::fabs(in[i]) <= 700.0) && !std::isnan(in[i]))
        expect_true("block_inv_logit fallback bits", same_bits(out[i], want));
    }
    for (int i = n; i < n + 8; ++i)
      expect_true("block_inv_logit sentinel", same_bits(out[i], kSentinel));

    // block_inv_logit in-place.
    ip = in;
    k->block_inv_logit(ip.data(), ip.data(), n, &fb_inv_logit);
    for (int i = 0; i < n; ++i)
      expect_true("block_inv_logit in-place",
                  same_bits(ip[i], out[i]) || both_nan(ip[i], out[i]));

    // block_inv_logit with null default fallback (finite tails preserved).
    std::fill(out.begin(), out.end(), kSentinel);
    k->block_inv_logit(in.data(), out.data(), n, nullptr);
    for (int i = 0; i < n; ++i) {
      const double want = stan::math::inv_logit(in[i]);
      expect_true("block_inv_logit nullptr n=" + std::to_string(n),
                  ulps(out[i], want) <= 4);
      if (!(std::fabs(in[i]) <= 700.0) && !std::isnan(in[i]))
        expect_true("block_inv_logit nullptr tail", ulps(out[i], want) <= 1);
    }

    // block_log1p_exp
    std::fill(out.begin(), out.end(), kSentinel);
    k->block_log1p_exp(in.data(), out.data(), n, &fb_log1p_exp);
    for (int i = 0; i < n; ++i) {
      const double want = stan::math::log1p_exp(in[i]);
      expect_true("block_log1p_exp n=" + std::to_string(n),
                  ulps(out[i], want) <= 4);
      if (!(std::fabs(in[i]) <= 700.0) && !std::isnan(in[i]))
        expect_true("block_log1p_exp fallback bits", same_bits(out[i], want));
    }
    for (int i = n; i < n + 8; ++i)
      expect_true("block_log1p_exp sentinel", same_bits(out[i], kSentinel));

    // block_log1p_exp in-place
    ip = in;
    k->block_log1p_exp(ip.data(), ip.data(), n, &fb_log1p_exp);
    for (int i = 0; i < n; ++i)
      expect_true("block_log1p_exp in-place",
                  same_bits(ip[i], out[i]) || both_nan(ip[i], out[i]));

    // block_log1p_exp with null default fallback (finite tails preserved).
    std::fill(out.begin(), out.end(), kSentinel);
    k->block_log1p_exp(in.data(), out.data(), n, nullptr);
    for (int i = 0; i < n; ++i) {
      const double want = stan::math::log1p_exp(in[i]);
      expect_true("block_log1p_exp nullptr n=" + std::to_string(n),
                  ulps(out[i], want) <= 4);
      if (!(std::fabs(in[i]) <= 700.0) && !std::isnan(in[i]))
        expect_true("block_log1p_exp nullptr tail", ulps(out[i], want) <= 1);
    }

    // block_erfc: exact bit match with erfc_lane!
    std::fill(out.begin(), out.end(), kSentinel);
    k->block_erfc(in.data(), out.data(), n);
    for (int i = 0; i < n; ++i) {
      const double want = stanli::block_math::erfc_lane(in[i]);
      expect_true("block_erfc bits n=" + std::to_string(n),
                  same_bits(out[i], want) || both_nan(out[i], want));
    }
    for (int i = n; i < n + 8; ++i)
      expect_true("block_erfc sentinel", same_bits(out[i], kSentinel));

    // block_erfc in-place
    ip = in;
    k->block_erfc(ip.data(), ip.data(), n);
    for (int i = 0; i < n; ++i)
      expect_true("block_erfc in-place",
                  same_bits(ip[i], out[i]) || both_nan(ip[i], out[i]));

    // block_lgamma: exact bit match with lgamma_lane / int table / fallback!
    std::fill(out.begin(), out.end(), kSentinel);
    k->block_lgamma(in.data(), out.data(), n, lg_tbl, &fb_lgamma);
    for (int i = 0; i < n; ++i) {
      const double x = in[i];
      const bool lane = x >= stanli::block_math::kLgammaLaneMin &&
                        x < stanli::block_math::kLgammaLaneMax &&
                        !(x >= 1.0 && x < 512.0 && x == std::floor(x));
      const double want =
          lane ? stanli::block_math::lgamma_lane(x) : stan::math::lgamma(x);
      expect_true("block_lgamma bits n=" + std::to_string(n),
                  same_bits(out[i], want) || both_nan(out[i], want));
    }
    for (int i = n; i < n + 8; ++i)
      expect_true("block_lgamma sentinel", same_bits(out[i], kSentinel));

    // block_lgamma in-place
    ip = in;
    k->block_lgamma(ip.data(), ip.data(), n, lg_tbl, &fb_lgamma);
    for (int i = 0; i < n; ++i)
      expect_true("block_lgamma in-place",
                  same_bits(ip[i], out[i]) || both_nan(ip[i], out[i]));
  }
}

void test_unaligned_and_exact_size(const stanli::jit_tier1::Kernels* k) {
  const double* lg_tbl = stanli::block_math::stan_lgamma_int_table();
  // Unaligned (8-byte offset) buffers and exact-size heap allocations (zero
  // padding) to catch alignment faults and over-reads/over-writes under ASan.
  for (int n : {1, 3, 4, 7, 8, 9, 15, 16, 17, 33, 64}) {
    std::vector<double> a_pad(n + 1), b_pad(n + 1), d_pad(n + 1), o_pad(n + 1);
    double* a = a_pad.data() + 1;
    double* b = b_pad.data() + 1;
    double* d = d_pad.data() + 1;
    double* o = o_pad.data() + 1;
    for (int i = 0; i < n; ++i) {
      a[i] = 0.25 + 0.05 * i;
      b[i] = -0.5 + 0.1 * i;
      d[i] = 1.0 - 0.02 * i;
    }
    double ref_dot = -0.0;
    for (int i = 0; i < n; ++i) ref_dot += a[i] * b[i];
    expect_true("unaligned dot_value n=" + std::to_string(n),
                std::fabs(k->dot_value(a, b, n) - ref_dot) <= 1e-12);
    std::vector<double> d_ref(d, d + n);
    k->dot_pullback(d, b, n, 1.5);
    for (int i = 0; i < n; ++i)
      expect_true("unaligned dot_pullback",
                  same_bits(d[i], d_ref[i] + 1.5 * b[i]));
    std::vector<double> ba_ref(d, d + n);
    k->bulk_add_adj(d, a, n);
    for (int i = 0; i < n; ++i)
      expect_true("unaligned bulk_add_adj", same_bits(d[i], ba_ref[i] + a[i]));
    k->block_exp(a, o, n);
    expect_true("unaligned block_exp", ulps(o[0], std::exp(a[0])) <= 2);
    k->block_log(a, o, n);
    expect_true("unaligned block_log", ulps(o[0], std::log(a[0])) <= 1);
    k->block_log1p_unchecked(a, o, n);
    expect_true("unaligned block_log1p", ulps(o[0], std::log1p(a[0])) <= 2);
    k->block_inv_logit(b, o, n, nullptr);
    expect_true("unaligned block_inv_logit",
                ulps(o[0], stan::math::inv_logit(b[0])) <= 4);
    k->block_log1p_exp(b, o, n, nullptr);
    expect_true("unaligned block_log1p_exp",
                ulps(o[0], stan::math::log1p_exp(b[0])) <= 4);
    k->block_erfc(b, o, n);
    expect_true("unaligned block_erfc",
                same_bits(o[0], stanli::block_math::erfc_lane(b[0])));
    k->block_lgamma(a, o, n, lg_tbl, &fb_lgamma);
    expect_true("unaligned block_lgamma",
                ulps(o[0], stan::math::lgamma(a[0])) <= 2);

    // Exact-size heap allocations (no trailing padding).
    auto* ea = new double[n];
    auto* eb = new double[n];
    auto* ed = new double[n];
    auto* eo = new double[n];
    for (int i = 0; i < n; ++i) {
      ea[i] = 0.25 + 0.05 * i;
      eb[i] = -0.5 + 0.1 * i;
      ed[i] = 1.0 - 0.02 * i;
    }
    expect_true("exact dot_value n=" + std::to_string(n),
                std::fabs(k->dot_value(ea, eb, n) - ref_dot) <= 1e-12);
    k->dot_pullback(ed, eb, n, -0.5);
    k->bulk_add_adj(ed, ea, n);
    k->block_exp(ea, eo, n);
    k->block_log(ea, eo, n);
    k->block_log1p_unchecked(ea, eo, n);
    k->block_inv_logit(eb, eo, n, nullptr);
    k->block_log1p_exp(eb, eo, n, nullptr);
    k->block_erfc(eb, eo, n);
    k->block_lgamma(ea, eo, n, lg_tbl, &fb_lgamma);
    delete[] ea;
    delete[] eb;
    delete[] ed;
    delete[] eo;
  }

  // Verify explicit -701 and -740 finite tails with null fallback.
  const double tails[2] = {-701.0, -740.0};
  double out[2] = {};
  k->block_inv_logit(tails, out, 2, nullptr);
  expect_true("inv_logit nullptr -701 finite",
              out[0] > 0.0 && ulps(out[0], stan::math::inv_logit(-701.0)) <= 1);
  expect_true("inv_logit nullptr -740 finite",
              out[1] > 0.0 && ulps(out[1], stan::math::inv_logit(-740.0)) <= 1);
  k->block_log1p_exp(tails, out, 2, nullptr);
  expect_true("log1p_exp nullptr -701 finite",
              out[0] > 0.0 && ulps(out[0], stan::math::log1p_exp(-701.0)) <= 1);
  expect_true("log1p_exp nullptr -740 finite",
              out[1] > 0.0 && ulps(out[1], stan::math::log1p_exp(-740.0)) <= 1);

  // Verify cold +/-Inf lanes are masked before exp_normal and raise no
  // spurious FE_INVALID exceptions.
  const double pos_inf[4] = {kInf, kInf, kInf, kInf};
  const double neg_inf[4] = {-kInf, -kInf, -kInf, -kInf};
  double inf_out[4] = {};
  std::feclearexcept(FE_INVALID);
  k->block_log1p_exp(pos_inf, inf_out, 4, nullptr);
  expect_true("log1p_exp +Inf no FE_INVALID",
              std::fetestexcept(FE_INVALID) == 0);
  expect_true("log1p_exp +Inf value", std::isinf(inf_out[0]) && inf_out[0] > 0);
  std::feclearexcept(FE_INVALID);
  k->block_log1p_exp(neg_inf, inf_out, 4, nullptr);
  expect_true("log1p_exp -Inf no FE_INVALID",
              std::fetestexcept(FE_INVALID) == 0);
  expect_true("log1p_exp -Inf value", same_bits(inf_out[0], 0.0));
  std::feclearexcept(FE_INVALID);
  k->block_inv_logit(pos_inf, inf_out, 4, nullptr);
  expect_true("inv_logit +Inf no FE_INVALID",
              std::fetestexcept(FE_INVALID) == 0);
  expect_true("inv_logit +Inf value", same_bits(inf_out[0], 1.0));
  std::feclearexcept(FE_INVALID);
  k->block_inv_logit(neg_inf, inf_out, 4, nullptr);
  expect_true("inv_logit -Inf no FE_INVALID",
              std::fetestexcept(FE_INVALID) == 0);
  expect_true("inv_logit -Inf value", same_bits(inf_out[0], 0.0));
}

void test_threads_and_fork() {
  std::vector<std::thread> threads;
  std::atomic<int> bad{0};
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&bad, t]() {
      const auto* k = stanli::jit_tier1::kernels();
      if (!k) {
        bad.fetch_add(1);
        return;
      }
      double x[16], y[16];
      for (int i = 0; i < 16; ++i) x[i] = 0.1 * (i + t);
      k->block_exp(x, y, 16);
      for (int i = 0; i < 16; ++i) {
        if (ulps(y[i], std::exp(x[i])) > 2) bad.fetch_add(1);
      }
    });
  }
  for (auto& th : threads) th.join();
  expect_eq("multithreaded tier1 errors", static_cast<double>(bad.load()), 0.0);

#ifndef _WIN32
  const auto* kp = stanli::jit_tier1::kernels();
  const uint64_t dp = stanli::jit_tier1::dispatch_epoch();
  const uint64_t parent_pid = static_cast<uint64_t>(::getpid());
  expect_true("parent kernels epoch matches pid",
              kp != nullptr && kp->epoch == parent_pid);
  if (dp != 0) {
    expect_true("parent dispatch epoch matches pid", dp == parent_pid);
  }
  std::fflush(nullptr);
  pid_t pid = ::fork();
  expect_true("fork succeeded", pid >= 0);
  if (pid == 0) {
    const uint64_t child_pid = static_cast<uint64_t>(::getpid());
    if (child_pid == parent_pid) ::_exit(10);
    // Before kernels(), verify lazy dispatch compiles only requested ops.
    if (stanli::jit_tier1::compiled_count() != 0) ::_exit(11);
    if (dp != 0) {
      const uint64_t kd = stanli::jit_tier1::dispatch_epoch();
      if (kd == 0 || kd == dp || kd != child_pid) ::_exit(5);
      if (stanli::jit_tier1::compiled_count() != 0) ::_exit(12);
      double bx[16], by[16];
      for (int i = 0; i < 16; ++i) bx[i] = -0.5 + 0.05 * i;
      stanli::block_math::block_exp(bx, by, 16);
      for (int i = 0; i < 16; ++i) {
        if (ulps(by[i], std::exp(bx[i])) > 2) ::_exit(6);
      }
      if (stanli::jit_tier1::compiled_count() != 1) ::_exit(13);
    }
    const auto* kc = stanli::jit_tier1::kernels();
    if (!kc || kc == kp || kc->epoch != child_pid) ::_exit(2);
    if (stanli::jit_tier1::compiled_count() != stanli::jit_tier1::kNumOps)
      ::_exit(14);
    double x[12], y[12];
    for (int i = 0; i < 12; ++i) x[i] = -0.5 + 0.1 * i;
    kc->block_exp(x, y, 12);
    for (int i = 0; i < 12; ++i) {
      if (ulps(y[i], std::exp(x[i])) > 2) ::_exit(3);
    }
    double a[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    if (std::fabs(kc->dot_value(a, a, 8) - 204.0) > 1e-12) ::_exit(4);
    ::_exit(0);
  }
  int status = 0;
  expect_true("waitpid succeeded", ::waitpid(pid, &status, 0) == pid);
  expect_true("child exited cleanly",
              WIFEXITED(status) && WEXITSTATUS(status) == 0);

  // Verify STANLI_NO_JIT and tier1-specific disable switches consistently
  // disable both kernels() and dispatch() in a fresh fork epoch.
#ifndef STANLI_NO_DEBUG_SWITCHES
  for (const char* env_name :
       {"STANLI_NO_JIT", "STANLI_DISABLE_JIT_TIER1", "STANLI_NO_JIT_TIER1"}) {
    std::fflush(nullptr);
    pid_t dpid = ::fork();
    expect_true("env-disable fork succeeded", dpid >= 0);
    if (dpid == 0) {
      ::setenv(env_name, "1", 1);
      if (stanli::jit_tier1::kernels() != nullptr) ::_exit(2);
      if (stanli::jit_tier1::dispatch_epoch() != 0) ::_exit(3);
      if (stanli::jit_tier1::available()) ::_exit(4);
      if (stanli::jit_tier1::dispatch_active()) ::_exit(5);
      ::_exit(0);
    }
    int dstatus = 0;
    expect_true("env-disable waitpid succeeded",
                ::waitpid(dpid, &dstatus, 0) == dpid);
    expect_true(std::string("env-disable child ") + env_name,
                WIFEXITED(dstatus) && WEXITSTATUS(dstatus) == 0);
  }
#endif
#endif
}

#endif  // STANLI_JIT_TIER1_DECL

}  // namespace

int main() {
  if (env_is_disabled()) {
    test_disabled_fallback();
    return finish("test_jit_tier1 (disabled)");
  }

#if STANLI_JIT_TIER1_DECL
  // Test concurrent initialization racing against fork() before parent init.
  std::atomic<int> cold_bad{0};
  std::atomic<int> cold_in_flight{0};
  std::atomic<bool> cold_go{false};
  std::vector<std::thread> cold_threads;
  for (int t = 0; t < 4; ++t) {
    cold_threads.emplace_back([&]() {
      while (!cold_go.load(std::memory_order_acquire))
        std::this_thread::yield();
      cold_in_flight.fetch_add(1, std::memory_order_release);
      const auto* kt = stanli::jit_tier1::kernels();
      if (!kt) cold_bad.fetch_add(1, std::memory_order_relaxed);
    });
  }
  std::fflush(nullptr);
  cold_go.store(true, std::memory_order_release);
  while (cold_in_flight.load(std::memory_order_acquire) < 2)
    std::this_thread::yield();
#ifndef _WIN32
  pid_t cold_pid = ::fork();
  expect_true("cold fork succeeded", cold_pid >= 0);
  if (cold_pid == 0) {
    const uint64_t child_pid = static_cast<uint64_t>(::getpid());
    const auto* kc = stanli::jit_tier1::kernels();
    if (!kc || kc->epoch != child_pid) ::_exit(2);
    double a[4] = {1, 2, 3, 4};
    if (std::fabs(kc->dot_value(a, a, 4) - 30.0) > 1e-12) ::_exit(3);
#if STANLI_JIT_TIER1_DISPATCH
    const uint64_t kd = stanli::jit_tier1::dispatch_epoch();
    if (kd != 0 && kd != child_pid) ::_exit(4);
#endif
    ::_exit(0);
  }
#endif
  for (auto& th : cold_threads) th.join();
  expect_eq("cold multithreaded init errors",
            static_cast<double>(cold_bad.load()), 0.0);
#ifndef _WIN32
  int cold_status = 0;
  expect_true("cold waitpid succeeded",
              ::waitpid(cold_pid, &cold_status, 0) == cold_pid);
  expect_true("cold child exited cleanly",
              WIFEXITED(cold_status) && WEXITSTATUS(cold_status) == 0);
#endif

  const auto* k = stanli::jit_tier1::kernels();
  expect_true("tier1 kernels compiled on supported JIT host", k != nullptr);
  if (!k) return finish("test_jit_tier1");
  expect_true("tier1 lanes >= 2", stanli::jit_tier1::target_lanes() >= 2);
  std::printf("test_jit_tier1: target_lanes=%d has_fma=%d dispatch=%d\n",
              stanli::jit_tier1::target_lanes(),
              stanli::jit_tier1::target_has_fma() ? 1 : 0,
              stanli::jit_tier1::dispatch_active() ? 1 : 0);
  test_dot_and_bulk(k);
  test_block_kernels(k);
  test_unaligned_and_exact_size(k);
  test_threads_and_fork();
#else
  expect_true("tier1 unavailable in non-JIT build",
              !stanli::jit_tier1::available());
#endif
  return finish("test_jit_tier1");
}
