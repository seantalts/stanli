// Out-of-line implementations of the 64-lane block transcendental helpers
// declared in <stanli/block_math.hpp>, plus the span entry points (exp_span,
// log1p_span) and the scalar erfc_slope / log1p_exp_slope helpers declared in
// <stanli/optable.hpp>.
//
// Compiled once with -fno-trapping-math and baseline ISA flags.
#include <stanli/block_math.hpp>
#include <stanli/jit_tier1.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>
#include <stan/math/prim/fun/log_mix.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>

namespace stanli {

double erfc_slope(double x) noexcept {
  return block_math::erfc_slope_scalar(x);
}

double log1p_exp_slope(double x) noexcept {
  return std::fabs(x) <= 700.0 ? block_math::inv_logit_lane(x)
                               : stan::math::inv_logit(x);
}

double pairwise_sum(const double* x, int64_t n) {
  return pairwise_sum(0, n, [x](int64_t i) { return x[i]; });
}

double pairwise_dot(const double* a, const double* b, int64_t n) {
  return pairwise_sum(0, n, [a, b](int64_t i) { return a[i] * b[i]; });
}

double pairwise_neg_sum(const double* x, int64_t n) {
  return pairwise_sum(0, n, [x](int64_t i) { return -x[i]; });
}

double pairwise_masked_rev_dot(const double* a, const double* b,
                               const double* mask, int64_t n) {
  return pairwise_sum(0, n, [a, b, mask, n](int64_t j) {
    const int64_t k = n - 1 - j;
    return mask[k] != 0.0 ? a[k] * b[k] : 0.0;
  });
}

double pairwise_sum_fn(int64_t begin, int64_t end,
                       double (*fn)(const void*, int64_t), const void* ctx) {
  return pairwise_sum(begin, end, [fn, ctx](int64_t i) { return fn(ctx, i); });
}

namespace block_math {

static_assert(::stanli::kTwoOverSqrtPi == kTwoOverSqrtPi,
              "kTwoOverSqrtPi mismatch between optable.hpp and "
              "block_math_formulas.hpp");

namespace {

// UB-free pointer-range overlap test using std::less<const double*>.
inline bool buffers_overlap(const double* a, const double* b, int nb) noexcept {
  if (nb <= 0) return false;
  const std::less<const double*> lt{};
  return lt(a, b + nb) && lt(b, a + nb);
}

// Run a unary block helper safely over overlapping (in-place or shifted)
// buffers of arbitrary length nb by staging kB-lane chunks in memmove order.
template <typename Fn>
inline void run_unary_overlap(const double* in, double* out, int nb, Fn fn) {
  alignas(64) double saved[kB];
  const std::less<const double*> lt{};
  if (lt(in, out)) {
    for (int end = nb; end > 0;) {
      const int off = end > kB ? end - kB : 0;
      const int m = end - off;
      std::memcpy(saved, in + off, static_cast<size_t>(m) * sizeof(double));
      fn(saved, out + off, m);
      end = off;
    }
  } else {
    for (int off = 0; off < nb; off += kB) {
      const int m = (nb - off) < kB ? (nb - off) : kB;
      std::memcpy(saved, in + off, static_cast<size_t>(m) * sizeof(double));
      fn(saved, out + off, m);
    }
  }
}

// Run a binary block helper safely over overlapping buffers of arbitrary
// length nb by staging kB-lane chunks in memmove order. When out lies between
// a and b (opposing overlaps), stage the entire output in a temp buffer first.
template <typename Fn>
inline void run_binary_overlap(const double* a, const double* b, double* out,
                               int nb, Fn fn) {
  const std::less<const double*> lt{};
  const bool ov_a = buffers_overlap(a, out, nb);
  const bool ov_b = buffers_overlap(b, out, nb);
  const bool rev_a = ov_a && lt(a, out);
  const bool rev_b = ov_b && lt(b, out);
  const bool fwd_a = ov_a && lt(out, a);
  const bool fwd_b = ov_b && lt(out, b);
  if ((rev_a || rev_b) && (fwd_a || fwd_b)) {
    alignas(64) double stack_tmp[512];
    double* heap_tmp = nb > 512 ? new double[static_cast<size_t>(nb)] : nullptr;
    double* tmp = nb <= 512 ? stack_tmp : heap_tmp;
    fn(a, b, tmp, nb);
    std::memcpy(out, tmp, static_cast<size_t>(nb) * sizeof(double));
    delete[] heap_tmp;
    return;
  }
  alignas(64) double sa[kB];
  alignas(64) double sb[kB];
  const bool rev = rev_a || rev_b;
  if (rev) {
    for (int end = nb; end > 0;) {
      const int off = end > kB ? end - kB : 0;
      const int m = end - off;
      std::memcpy(sa, a + off, static_cast<size_t>(m) * sizeof(double));
      std::memcpy(sb, b + off, static_cast<size_t>(m) * sizeof(double));
      fn(sa, sb, out + off, m);
      end = off;
    }
  } else {
    for (int off = 0; off < nb; off += kB) {
      const int m = (nb - off) < kB ? (nb - off) : kB;
      std::memcpy(sa, a + off, static_cast<size_t>(m) * sizeof(double));
      std::memcpy(sb, b + off, static_cast<size_t>(m) * sizeof(double));
      fn(sa, sb, out + off, m);
    }
  }
}

// Run a ternary block helper safely over overlapping buffers by staging kB-lane
// chunks in memmove order, or a full temp buffer on opposing overlaps.
template <typename Fn>
inline void run_ternary_overlap(const double* a, const double* b,
                                const double* c, double* out, int nb, Fn fn) {
  const std::less<const double*> lt{};
  const bool ov_a = buffers_overlap(a, out, nb);
  const bool ov_b = buffers_overlap(b, out, nb);
  const bool ov_c = buffers_overlap(c, out, nb);
  const bool rev =
      (ov_a && lt(a, out)) || (ov_b && lt(b, out)) || (ov_c && lt(c, out));
  const bool fwd =
      (ov_a && lt(out, a)) || (ov_b && lt(out, b)) || (ov_c && lt(out, c));
  if (rev && fwd) {
    alignas(64) double stack_tmp[512];
    double* heap_tmp = nb > 512 ? new double[static_cast<size_t>(nb)] : nullptr;
    double* tmp = nb <= 512 ? stack_tmp : heap_tmp;
    fn(a, b, c, tmp, nb);
    std::memcpy(out, tmp, static_cast<size_t>(nb) * sizeof(double));
    delete[] heap_tmp;
    return;
  }
  alignas(64) double sa[kB], sb[kB], sc[kB];
  if (rev) {
    for (int end = nb; end > 0;) {
      const int off = end > kB ? end - kB : 0;
      const int m = end - off;
      std::memcpy(sa, a + off, static_cast<size_t>(m) * sizeof(double));
      std::memcpy(sb, b + off, static_cast<size_t>(m) * sizeof(double));
      std::memcpy(sc, c + off, static_cast<size_t>(m) * sizeof(double));
      fn(sa, sb, sc, out + off, m);
      end = off;
    }
  } else {
    for (int off = 0; off < nb; off += kB) {
      const int m = (nb - off) < kB ? (nb - off) : kB;
      std::memcpy(sa, a + off, static_cast<size_t>(m) * sizeof(double));
      std::memcpy(sb, b + off, static_cast<size_t>(m) * sizeof(double));
      std::memcpy(sc, c + off, static_cast<size_t>(m) * sizeof(double));
      fn(sa, sb, sc, out + off, m);
    }
  }
}

// Unified Tier-1 JIT unary dispatch: checks dispatch_op() first, then stages
// non-identical overlapping buffers safely through run_unary_overlap.
template <class Fn, typename Invoke>
inline bool dispatch_unary_call(const double* in, double* out, int nb,
                                jit_tier1::Op op, Invoke&& invoke) noexcept {
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto fp = jit_tier1::dispatch_op<Fn>(op)) {
      if (in != out && buffers_overlap(in, out, nb)) [[unlikely]] {
        run_unary_overlap(in, out, nb, [&](const double* s, double* d, int m) {
          return invoke(fp, s, d, m);
        });
        return true;
      }
      return invoke(fp, in, out, nb);
    }
  }
  return false;
}

inline bool try_dispatch_unary(const double* in, double* out, int nb,
                               jit_tier1::Op op) noexcept {
  return dispatch_unary_call<jit_tier1::BlockUnaryFn>(
      in, out, nb, op,
      [](jit_tier1::BlockUnaryFn fp, const double* s, double* d, int m) {
        call_jit(fp, s, d, m);
        return true;
      });
}

inline bool try_dispatch_binary(const double* a, const double* b, double* out,
                                int nb, jit_tier1::Op op) noexcept {
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto fp = jit_tier1::dispatch_op<jit_tier1::BlockBinaryFn>(op)) {
      if ((a != out && buffers_overlap(a, out, nb)) ||
          (b != out && buffers_overlap(b, out, nb))) [[unlikely]] {
        run_binary_overlap(a, b, out, nb,
                           [fp](const double* sa, const double* sb, double* d,
                                int m) { call_jit(fp, sa, sb, d, m); });
      } else {
        call_jit(fp, a, b, out, nb);
      }
      return true;
    }
  }
  return false;
}

STANLI_BLOCK_NOINLINE double stan_inv_logit_fallback(double x) noexcept {
  return stan::math::inv_logit(x);
}

STANLI_BLOCK_NOINLINE double stan_log1p_exp_fallback(double x) noexcept {
  return stan::math::log1p_exp(x);
}

STANLI_BLOCK_NOINLINE double stan_lgamma_fallback(double x) noexcept {
  return lgamma_fallback_scalar(x);
}

// Shared 3-region (|x| < kExpm1TinyMax / <= kExpTabMaxAbs / outside) chunked
// dispatcher for block_expm1 and block_sinh.
template <typename Policy>
STANLI_BLOCK_ALWAYS_INLINE void run_hyperbolic_3region(const double* in,
                                                       double* out,
                                                       int nb) noexcept {
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int tiny = 0, mid = 0, other = 0;
    for (int i = 0; i < m; ++i) {
      const double a = std::fabs(x[i]);
      const bool ok = a <= kExpTabMaxAbs;
      const bool t = a < kExpm1TinyMax;
      tiny |= t ? 1 : 0;
      mid |= (ok && !t) ? 1 : 0;
      other |= ok ? 0 : 1;
    }
    if (!tiny && !other) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = Policy::tab(x[i]);
    } else if (!mid && !other) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = Policy::tiny(x[i]);
    } else {
      if (mid) {
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double v = x[i];
          y[i] = Policy::tab(std::fabs(v) <= kExpTabMaxAbs ? v : 0.0);
        }
      }
      if (tiny) {
        if (!mid) {
          STANLI_LANES
          for (int i = 0; i < m; ++i) {
            const double v = x[i];
            y[i] = Policy::tiny(std::fabs(v) < kExpm1TinyMax ? v : 0.0);
          }
        } else {
          STANLI_LANES
          for (int i = 0; i < m; ++i) {
            const double v = x[i];
            const double tv =
                Policy::tiny(std::fabs(v) < kExpm1TinyMax ? v : 0.0);
            y[i] = std::fabs(v) < kExpm1TinyMax ? tv : y[i];
          }
        }
      }
      if (other) {
        for (int i = 0; i < m; ++i) {
          if (!(std::fabs(x[i]) <= kExpTabMaxAbs))
            y[i] = Policy::fallback(x[i]);
        }
      }
    }
  }
}

// Shared Cody-Waite trig block dispatcher for sin, cos, cos_slope, and tan.
template <typename SmallFn, typename FastOkFn, typename FastFn,
          typename FallbackFn>
inline void run_trig_block(const double* in, double* out, int nb,
                           SmallFn small_fn, FastOkFn fast_ok_fn,
                           FastFn fast_fn, FallbackFn fallback_fn) noexcept {
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = fallback_fn(in[i]);
    return;
  }
  int big = 0;
  for (int i = 0; i < nb; ++i) big |= !(std::fabs(in[i]) <= kTrigPiO4);
  if (!big) {
    STANLI_LANES
    for (int i = 0; i < nb; ++i) {
      const double r = in[i];
      const double r2 = r * r;
      const double r4 = r2 * r2;
      out[i] = small_fn(r, r2, r4);
    }
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool range_ok = std::fabs(v) <= kTrigFastMax;
    const double vx = range_ok ? v : 0.0;
    const TrigRed t = trig_reduce(vx);
    const bool ok = range_ok & fast_ok_fn(vx, t);
    special |= ok ? 0 : 1;
    out[i] = fast_fn(ok, vx, t);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double v = in[i];
      const bool range_ok = std::fabs(v) <= kTrigFastMax;
      if (!range_ok || !fast_ok_fn(v, trig_reduce(v))) out[i] = fallback_fn(v);
    }
  }
}

// Shared |x| <= 1.0 masked dispatcher for block_asin and block_acos.
template <typename FastFn, typename FallbackFn>
inline void run_unit_domain_unary(const double* in, double* out, int nb,
                                  FastFn fast_fn,
                                  FallbackFn fallback_fn) noexcept {
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool ok = std::fabs(v) <= 1.0;
    special |= ok ? 0 : 1;
    out[i] = fast_fn(ok ? v : 0.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= 1.0)) out[i] = fallback_fn(in[i]);
    }
  }
}

// Span runner over in[0, n) in chunks of kB lanes.
using BlockFn = void (*)(const double*, double*, int);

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

}  // namespace

// ---------------------------------------------------------------------------
// lgamma integer table
// ---------------------------------------------------------------------------

const double* stan_lgamma_int_table() noexcept {
  struct Table {
    double v[kLgammaIntTableN];
  };
  static const Table kTable = []() {
    Table t{};
    t.v[0] = std::numeric_limits<double>::infinity();
    for (int k = 1; k < kLgammaIntTableN; ++k)
      t.v[k] = stan::math::lgamma(static_cast<double>(k));
    return t;
  }();
  return kTable.v;
}

// ---------------------------------------------------------------------------
// Canonical 64-lane block transcendental helpers
// ---------------------------------------------------------------------------

STANLI_BLOCK_NOINLINE void block_log(const double* in, double* out,
                                     int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_log)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_log);
    return;
  }
#if STANLI_BLOCK_POLY
  constexpr double kMinNorm = 2.2250738585072014e-308;
  constexpr double kMaxNorm = 1.7976931348623157e+308;
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const bool ok = (x >= kMinNorm) & (x <= kMaxNorm);
    special |= ok ? 0 : 1;
    out[i] = log_normal(ok ? x : 1.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      if (!(x >= kMinNorm && x <= kMaxNorm)) out[i] = std::log(x);
    }
  }
#else
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1> > y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1> >(in).log();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).log();
#endif
}

STANLI_BLOCK_NOINLINE void block_exp(const double* in, double* out,
                                     int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_exp)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_exp);
    return;
  }
#if STANLI_BLOCK_POLY
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const bool ok = std::fabs(x) <= 700.0;
    special |= ok ? 0 : 1;
    out[i] = exp_normal(ok ? x : 0.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      if (!(std::fabs(x) <= 700.0)) out[i] = std::exp(x);
    }
  }
#else
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1> > y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1> >(in).exp();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).exp();
#endif
}

STANLI_BLOCK_NOINLINE void block_log1p_unchecked(const double* in, double* out,
                                                 int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_log1p_unchecked))
    return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_log1p_unchecked);
    return;
  }
#if STANLI_BLOCK_POLY
  int special = 0;
  for (int i = 0; i < nb; ++i) {
    const double u = in[i];
    special |= ((u >= 0.0) & (u <= 1.0)) ? 0 : 1;
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double u = in[i];
      out[i] = !(u >= 0.0 && u <= 1.0) ? std::log1p(u)
               : u == 0.0              ? u
                                       : log1p_unit(u);
    }
    return;
  }
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double u = in[i];
    const double r = log1p_unit(u);
    out[i] = (u == 0.0) ? u : r;
  }
#else
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1> > y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1> >(in).log1p();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).log1p();
#endif
}

STANLI_BLOCK_NOINLINE void block_log1m_unchecked(const double* in, double* out,
                                                 int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_log1m_unchecked))
    return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_log1m_unchecked);
    return;
  }
#if defined(__wasm_simd128__)
  formulas::ScalarOpsBase ops;
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const bool ok = (x >= -1.0) & (x < 1.0);
    special |= ok ? 0 : 1;
    const double r = formulas::log1m_fast(ops, ok ? x : 0.0);
    out[i] = (x == 0.0) ? -x : r;
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      if (!(x >= -1.0 && x < 1.0)) out[i] = std::log1p(-x);
    }
  }
#elif STANLI_BLOCK_POLY
  for (int i = 0; i < nb; ++i) out[i] = std::log1p(-in[i]);
#else
  alignas(64) double neg[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    STANLI_LANES
    for (int i = 0; i < m; ++i) neg[i] = -in[off + i];
    if (m == kB) {
      Eigen::Map<Eigen::Array<double, kB, 1> > y(out + off);
      y = Eigen::Map<const Eigen::Array<double, kB, 1> >(neg).log1p();
    } else {
      Eigen::Map<Eigen::ArrayXd> y(out + off, m);
      y = Eigen::Map<const Eigen::ArrayXd>(neg, m).log1p();
    }
  }
#endif
}

template <bool ScalarExp>
STANLI_BLOCK_ALWAYS_INLINE void block_pow_lanes(const double* a,
                                                const double* b, double b_val,
                                                double* out, int nb) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64) || \
    (defined(__AVX2__) && defined(__FMA__))
  alignas(64) double ph[kB];
  alignas(64) double pl[kB];
  alignas(64) uint8_t bad[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* xa = a + off;
    const double* xb = ScalarExp ? nullptr : (b + off);
    double* y = out + off;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double x = xa[i];
      const double e = ScalarExp ? b_val : xb[i];
      const bool x_ok =
          (x >= kMinNorm) & (x <= kMaxNorm) & (std::fabs(x - 1.0) >= 0x1.0p-7);
      const Dd la = log_dd_pow_lane(x_ok ? x : 2.0);
      Dd prod = two_prod(e, la.hi);
      prod.lo += e * la.lo;
      prod = quick_two_sum(prod.hi, prod.lo);
      const bool is_one = (x == 1.0);
      const bool fast_ok = x_ok & (std::fabs(prod.hi) <= 700.0);
      const bool ok = fast_ok | is_one;
      special |= ok ? 0 : 1;
      bad[i] = ok ? 0 : 1;
      // exp(0.0 + 0.0) == 1.0 exactly, so x == 1.0 reuses the exp lane cleanly.
      ph[i] = fast_ok ? prod.hi : 0.0;
      pl[i] = fast_ok ? prod.lo : 0.0;
    }
    STANLI_LANES
    for (int i = 0; i < m; ++i) y[i] = exp_dd_pow_lane(ph[i], pl[i]);
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        if (bad[i]) y[i] = std::pow(xa[i], ScalarExp ? b_val : xb[i]);
      }
    }
  }
#else
  for (int i = 0; i < nb; ++i)
    out[i] = std::pow(a[i], ScalarExp ? b_val : b[i]);
#endif
}

STANLI_BLOCK_NOINLINE void block_pow(const double* a, const double* b,
                                     double* out, int nb) noexcept {
  if (try_dispatch_binary(a, b, out, nb, jit_tier1::Op::block_pow)) return;
  if (buffers_overlap(a, out, nb) || buffers_overlap(b, out, nb)) [[unlikely]] {
    run_binary_overlap(a, b, out, nb, block_pow);
    return;
  }
  block_pow_lanes<false>(a, b, 0.0, out, nb);
}

STANLI_BLOCK_NOINLINE void block_pow_scalar_exp(const double* a, double b,
                                                double* out, int nb) noexcept {
  if (buffers_overlap(a, out, nb)) [[unlikely]] {
    run_unary_overlap(a, out, nb, [b](const double* s, double* d, int m) {
      block_pow_scalar_exp(s, b, d, m);
    });
    return;
  }
  if (nb >= jit_tier1::kMinBlockN) {
    if (const auto fp = jit_tier1::dispatch_op<jit_tier1::BlockBinaryFn>(
            jit_tier1::Op::block_pow)) {
      alignas(64) double bbuf[kB];
      const int fill = nb < kB ? nb : kB;
      for (int i = 0; i < fill; ++i) bbuf[i] = b;
      for (int off = 0; off < nb; off += kB) {
        const int m = (nb - off) < kB ? (nb - off) : kB;
        call_jit(fp, a + off, bbuf, out + off, m);
      }
      return;
    }
  }
  block_pow_lanes<true>(a, nullptr, b, out, nb);
}

STANLI_BLOCK_NOINLINE void block_expm1(const double* in, double* out,
                                       int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_expm1)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_expm1);
    return;
  }
  struct Expm1Policy {
    static double tiny(double v) noexcept { return expm1_tiny_lane(v); }
    static double tab(double v) noexcept { return expm1_tab_lane(v); }
    static double fallback(double v) noexcept { return std::expm1(v); }
  };
  run_hyperbolic_3region<Expm1Policy>(in, out, nb);
}

STANLI_BLOCK_NOINLINE void block_sinh(const double* in, double* out,
                                      int nb) noexcept {
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_sinh);
    return;
  }
  struct SinhPolicy {
    static double tiny(double v) noexcept { return sinh_tiny_lane(v); }
    static double tab(double v) noexcept { return sinh_tab_lane(v); }
    static double fallback(double v) noexcept { return std::sinh(v); }
  };
  run_hyperbolic_3region<SinhPolicy>(in, out, nb);
}

STANLI_BLOCK_NOINLINE void block_cosh(const double* in, double* out,
                                      int nb) noexcept {
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_cosh);
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool ok = std::fabs(v) <= kExpTabMaxAbs;
    special |= ok ? 0 : 1;
    out[i] = cosh_tab_lane(ok ? v : 0.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= kExpTabMaxAbs)) out[i] = std::cosh(in[i]);
    }
  }
}

STANLI_BLOCK_NOINLINE void block_tanh(const double* in, double* out,
                                      int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_tanh)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_tanh);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int tiny = 0, mid = 0, nan_flag = 0;
    for (int i = 0; i < m; ++i) {
      const double a = std::fabs(x[i]);
      tiny |= (a < kExpm1TinyMax) ? 1 : 0;
      mid |= (a >= kExpm1TinyMax) ? 1 : 0;
      nan_flag |= (a == a) ? 0 : 1;
    }
    if (!tiny && !nan_flag) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = tanh_tab_lane(x[i]);
    } else if (!mid && !nan_flag) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = tanh_tiny_lane(x[i]);
    } else {
      STANLI_LANES
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        const double a = std::fabs(v);
        const double rv = a < kExpm1TinyMax ? tanh_tiny_lane(v)
                                            : tanh_tab_lane(a == a ? v : 0.0);
        y[i] = (a == a) ? rv : v;
      }
    }
  }
}

STANLI_BLOCK_NOINLINE void block_tanh_slope(const double* in, double* out,
                                            int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_tanh_slope)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_tanh_slope);
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double v = in[i];
    const bool ok = std::fabs(v) <= 350.0;
    special |= ok ? 0 : 1;
    out[i] = tanh_slope_lane(ok ? v : 0.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= 350.0)) {
        const double ch = std::cosh(in[i]);
        out[i] = 1.0 / (ch * ch);
      }
    }
  }
}

#if defined(__aarch64__) || defined(_M_ARM64) || \
    (defined(__AVX2__) && defined(__FMA__))
// Partition small-domain lanes by (lo, i0/i1/u) so each sub-polynomial and
// log_normal runs once in a branchless SIMD loop (bitwise identical to
// lgamma_lane_small).
STANLI_BLOCK_NOINLINE void block_lgamma_small_chunk(const double* x, double* y,
                                                    int m,
                                                    bool all_small) noexcept {
  alignas(64) double lo_buf[kB], a_buf[kB], t_buf[kB], u_buf[kB];
  uint8_t tag[kB];
  int nlo = 0, na = 0, nt = 0, nu = 0;
  for (int i = 0; i < m; ++i) {
    const double xi = x[i];
    if (!all_small && !(xi >= kLgammaLaneMin && xi < 2.0)) {
      tag[i] = 0xff;
      continue;
    }
    const uint32_t ix = static_cast<uint32_t>(double_bits(xi) >> 32);
    const bool lo = ix <= veclift::math_tables::kLgammaLoMaxHi;
    const bool i0 = lo ? ix >= veclift::math_tables::kLgammaLoI0Hi
                       : ix >= veclift::math_tables::kLgammaHiI0Hi;
    const bool i1 = !i0 && (lo ? ix >= veclift::math_tables::kLgammaLoI1Hi
                               : ix >= veclift::math_tables::kLgammaHiI1Hi);
    if (lo) lo_buf[nlo++] = xi;
    const uint8_t kind = i0 ? 0 : i1 ? 1 : 2;
    tag[i] = static_cast<uint8_t>((lo ? 4u : 0u) | kind);
    if (i0)
      a_buf[na++] = lo ? 1.0 - xi : 2.0 - xi;
    else if (i1)
      t_buf[nt++] = lo ? xi - (veclift::math_tables::kLgammaTC - 1.0)
                       : xi - veclift::math_tables::kLgammaTC;
    else
      u_buf[nu++] = lo ? xi : xi - 1.0;
  }
  formulas::CoreScalarOps ops;
  if (nlo) {
    STANLI_LANES
    for (int i = 0; i < nlo; ++i) lo_buf[i] = -log_normal(lo_buf[i]);
  }
  if (na) {
    STANLI_LANES
    for (int i = 0; i < na; ++i)
      a_buf[i] = veclift::math_formulas::lgamma_small_a(ops, a_buf[i],
                                                        a_buf[i] * a_buf[i]);
  }
  if (nt) {
    STANLI_LANES
    for (int i = 0; i < nt; ++i)
      t_buf[i] = veclift::math_formulas::lgamma_small_t(ops, t_buf[i],
                                                        t_buf[i] * t_buf[i]);
  }
  if (nu) {
    STANLI_LANES
    for (int i = 0; i < nu; ++i)
      u_buf[i] = veclift::math_formulas::lgamma_small_u(ops, u_buf[i]);
  }
  int klo = 0, ka = 0, kt = 0, ku = 0;
  for (int i = 0; i < m; ++i) {
    const uint8_t tg = tag[i];
    if (tg == 0xff) {
      y[i] = 0.0;
      continue;
    }
    const double r0 = (tg & 4u) ? lo_buf[klo++] : 0.0;
    const uint8_t kind = tg & 3u;
    const double ri = kind == 0   ? a_buf[ka++]
                      : kind == 1 ? t_buf[kt++]
                                  : u_buf[ku++];
    y[i] = r0 + ri;
  }
}
#endif

STANLI_BLOCK_NOINLINE void block_lgamma(const double* in, double* out,
                                        int nb) noexcept {
  const double* tbl = stan_lgamma_int_table();
  if (dispatch_unary_call<jit_tier1::BlockLgammaFn>(
          in, out, nb, jit_tier1::Op::block_lgamma,
          [tbl](jit_tier1::BlockLgammaFn fp, const double* s, double* d,
                int m) {
            call_jit(fp, s, d, m, tbl, &stan_lgamma_fallback);
            return true;
          }))
    return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_lgamma);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int small = 0, mid = 0, big = 0, other = 0, whole = 0;
    for (int i = 0; i < m; ++i) {
      const double v = x[i];
      const bool in_domain = v >= kLgammaLaneMin && v < kLgammaLaneMax;
      small |= (in_domain && v < 2.0) ? 1 : 0;
      mid |= (v >= 2.0 && v < 8.0) ? 1 : 0;
      big |= (v >= 8.0 && v < kLgammaLaneMax) ? 1 : 0;
      other |= in_domain ? 0 : 1;
      whole |= (v >= 1.0 && v < 512.0 && v == std::floor(v)) ? 1 : 0;
    }
    bool first = true;
    if (small) {
#if defined(__aarch64__) || defined(_M_ARM64) || \
    (defined(__AVX2__) && defined(__FMA__))
      block_lgamma_small_chunk(x, y, m, !mid && !big && !other);
#else
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = lgamma_lane_small(x[i]);
#endif
      first = false;
    }
    if (mid) {
      if (first) {
        STANLI_LANES
        for (int i = 0; i < m; ++i) y[i] = lgamma_lane_mid(x[i]);
      } else {
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double v = lgamma_lane_mid(x[i]);
          y[i] = x[i] >= 2.0 ? v : y[i];
        }
      }
      first = false;
    }
    if (big) {
      if (first) {
        STANLI_LANES
        for (int i = 0; i < m; ++i) y[i] = lgamma_lane_big(x[i]);
      } else {
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double v = lgamma_lane_big(x[i]);
          y[i] = x[i] >= 8.0 ? v : y[i];
        }
      }
    }
    if (other) {
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        if (!(v >= kLgammaLaneMin && v < kLgammaLaneMax))
          y[i] = lgamma_fallback_scalar(v);
      }
    }
    if (whole) {
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        if (v >= 1.0 && v < 512.0 && v == std::floor(v))
          y[i] = tbl[static_cast<size_t>(v)];
      }
    }
  }
}

STANLI_BLOCK_NOINLINE void block_lbeta(const double* a, const double* b,
                                       double* out, int nb) noexcept {
  if ((a != out && buffers_overlap(a, out, nb)) ||
      (b != out && buffers_overlap(b, out, nb))) [[unlikely]] {
    run_binary_overlap(a, b, out, nb, block_lbeta);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* sa = a + off;
    const double* sb = b + off;
    double* dst = out + off;
    if (m >= jit_tier1::kMinBlockN) {
      bool all_small_y = true;
      bool all_both_big = true;
      for (int i = 0; i < m; ++i) {
        const double av = sa[i], bv = sb[i];
        if (all_small_y &&
            !(av > 0.0 && bv > 0.0 && av < kLbetaStirlingUseful &&
              bv < kLbetaStirlingUseful))
          all_small_y = false;
        if (all_both_big &&
            !(av >= kLbetaStirlingUseful && bv >= kLbetaStirlingUseful &&
              std::isfinite(av + bv)))
          all_both_big = false;
        if (!all_small_y && !all_both_big) break;
      }
      if (all_small_y) {
        alignas(64) double ab[kB], t1[kB], t2[kB], t3[kB];
        for (int i = 0; i < m; ++i) ab[i] = sa[i] + sb[i];
        block_lgamma(sa, t1, m);
        block_lgamma(sb, t2, m);
        block_lgamma(ab, t3, m);
        for (int i = 0; i < m; ++i) dst[i] = (t1[i] + t2[i]) - t3[i];
        continue;
      }
      if (all_both_big) {
        if (const auto fp = jit_tier1::dispatch_op<jit_tier1::BlockBinaryFn>(
                jit_tier1::Op::block_lbeta)) {
          call_jit(fp, sa, sb, dst, m);
          continue;
        }
      }
    }
    for (int i = 0; i < m; ++i) {
      if (sa[i] < 0.0 || sb[i] < 0.0) {
        dst[i] = std::numeric_limits<double>::quiet_NaN();
        continue;
      }
      dst[i] = lbeta_unchecked_scalar(sa[i], sb[i]);
    }
  }
}

STANLI_BLOCK_NOINLINE double lbeta_unchecked_scalar_fn(double a,
                                                       double b) noexcept {
  return lbeta_unchecked_scalar(a, b);
}

STANLI_BLOCK_NOINLINE void block_digamma(const double* in, double* out,
                                         int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_digamma)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_digamma);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int small = 0, big = 0, other = 0;
    for (int i = 0; i < m; ++i) {
      const double v = x[i];
      const bool pos_fin = v > 0.0 && std::isfinite(v);
      small |= (pos_fin && v < 2.0) ? 1 : 0;
      big |= (pos_fin && v >= 2.0) ? 1 : 0;
      other |= pos_fin ? 0 : 1;
    }
    bool first = true;
    if (small) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = digamma_lane_small(x[i]);
      first = false;
    }
    if (big) {
      if (first) {
        STANLI_LANES
        for (int i = 0; i < m; ++i) y[i] = digamma_lane_big(x[i]);
      } else {
        STANLI_LANES
        for (int i = 0; i < m; ++i) {
          const double v = digamma_lane_big(x[i]);
          y[i] = x[i] >= 2.0 ? v : y[i];
        }
      }
    }
    if (other) {
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        if (!(v > 0.0 && std::isfinite(v))) y[i] = digamma_scalar(v);
      }
    }
  }
}

STANLI_BLOCK_NOINLINE void block_log1p_exp(const double* in, double* out,
                                           int nb) noexcept {
  if (dispatch_unary_call<jit_tier1::BlockUnaryFallbackFn>(
          in, out, nb, jit_tier1::Op::block_log1p_exp,
          [](jit_tier1::BlockUnaryFallbackFn fp, const double* s, double* d,
             int m) {
            call_jit(fp, s, d, m, &stan_log1p_exp_fallback);
            return true;
          }))
    return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_log1p_exp);
    return;
  }
  alignas(64) double u[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double x = in[off + i];
      const double a = std::fabs(x);
      const bool ok = a <= 700.0;
      special |= ok ? 0 : 1;
      u[i] = exp_normal(ok ? -a : 0.0);
    }
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double x = in[off + i];
      out[off + i] = (x > 0.0 ? x : 0.0) + log1p_unit(u[i]);
    }
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        if (!(std::fabs(in[off + i]) <= 700.0))
          out[off + i] = stan::math::log1p_exp(in[off + i]);
      }
    }
  }
}

STANLI_BLOCK_NOINLINE void block_inv_logit(const double* in, double* out,
                                           int nb) noexcept {
  if (dispatch_unary_call<jit_tier1::BlockUnaryFallbackFn>(
          in, out, nb, jit_tier1::Op::block_inv_logit,
          [](jit_tier1::BlockUnaryFallbackFn fp, const double* s, double* d,
             int m) {
            call_jit(fp, s, d, m, &stan_inv_logit_fallback);
            return true;
          }))
    return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_inv_logit);
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    special |= std::fabs(x) <= 700.0 ? 0 : 1;
    out[i] = inv_logit_lane(x);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      if (!(std::fabs(in[i]) <= 700.0)) out[i] = stan::math::inv_logit(in[i]);
    }
  }
}

STANLI_BLOCK_NOINLINE void block_erfc(const double* in, double* out,
                                      int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_erfc)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_erfc);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = std::erfc(in[i]);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int near = 0, far = 0;
    for (int i = 0; i < m; ++i) {
      const bool n = std::fabs(x[i]) < kErfcNearMax;
      near |= n ? 1 : 0;
      far |= n ? 0 : 1;
    }
    if (!far) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = erfc_near(x[i]);
    } else if (!near) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = erfc_far(x[i]);
    } else {
      alignas(64) double near_x[kB], near_y[kB], far_x[kB], far_y[kB];
      int nn = 0, nf = 0;
      for (int i = 0; i < m; ++i) {
        const double xi = x[i];
        if (std::fabs(xi) < kErfcNearMax)
          near_x[nn++] = xi;
        else
          far_x[nf++] = xi;
      }
      STANLI_LANES
      for (int i = 0; i < nn; ++i) near_y[i] = erfc_near(near_x[i]);
      STANLI_LANES
      for (int i = 0; i < nf; ++i) far_y[i] = erfc_far(far_x[i]);
      int kn = 0, kf = 0;
      for (int i = 0; i < m; ++i)
        y[i] = std::fabs(x[i]) < kErfcNearMax ? near_y[kn++] : far_y[kf++];
    }
  }
}

STANLI_BLOCK_NOINLINE void block_erfc_slope(const double* in, double* out,
                                            int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_erfc_slope)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_erfc_slope);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = erfc_slope(in[i]);
    return;
  }
  STANLI_LANES
  for (int i = 0; i < nb; ++i) out[i] = erfc_slope_lane(in[i]);
}

STANLI_BLOCK_NOINLINE void block_sin(const double* in, double* out,
                                     int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_sin)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_sin);
    return;
  }
  run_trig_block(
      in, out, nb,
      [](double r, double r2, double r4) {
        const double sv = sin_estrin_lane(r, r2, r4, 0.0);
        return std::fabs(r) < kTrigNearZeroMax ? r : sv;
      },
      [](double vx, const TrigRed& t) { return trig_fast_ok(vx, t); },
      [](bool, double vx, const TrigRed& t) { return sin_fast_lane(vx, t); },
      [](double v) { return std::sin(v); });
}

STANLI_BLOCK_NOINLINE void block_cos(const double* in, double* out,
                                     int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_cos)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_cos);
    return;
  }
  run_trig_block(
      in, out, nb,
      [](double r, double r2, double r4) {
        return cos_estrin_lane(r, r2, r4, 0.0);
      },
      [](double vx, const TrigRed& t) { return trig_fast_ok(vx, t); },
      [](bool, double, const TrigRed& t) { return cos_fast_lane(t); },
      [](double v) { return std::cos(v); });
}

STANLI_BLOCK_NOINLINE void block_cos_slope(const double* in, double* out,
                                           int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_cos_slope)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_cos_slope);
    return;
  }
  run_trig_block(
      in, out, nb,
      [](double r, double r2, double r4) {
        const double sv = sin_estrin_lane(r, r2, r4, 0.0);
        return -(std::fabs(r) < kTrigNearZeroMax ? r : sv);
      },
      [](double vx, const TrigRed& t) { return trig_fast_ok(vx, t); },
      [](bool, double vx, const TrigRed& t) { return -sin_fast_lane(vx, t); },
      [](double v) { return -std::sin(v); });
}

STANLI_BLOCK_NOINLINE void block_tan(const double* in, double* out,
                                     int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_tan)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_tan);
    return;
  }
  run_trig_block(
      in, out, nb,
      [](double r, double r2, double r4) {
        const double sv = sin_estrin_lane(r, r2, r4, 0.0);
        const double cv = cos_estrin_lane(r, r2, r4, 0.0);
        return std::fabs(r) < kTrigNearZeroMax ? r : (sv / cv);
      },
      [](double vx, const TrigRed& t) {
        const bool pole = ((t.q & 1u) != 0) & (std::fabs(t.r_hi) < 1e-6);
        return trig_fast_ok(vx, t) & !pole;
      },
      [](bool ok, double vx, const TrigRed& t) {
        return tan_fast_lane(ok ? vx : 0.0,
                             ok ? t : TrigRed{0.0, 0.0, 0.0, 0u});
      },
      [](double v) { return std::tan(v); });
}

STANLI_BLOCK_NOINLINE void block_atan(const double* in, double* out,
                                      int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_atan)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_atan);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = std::atan(in[i]);
    return;
  }
  STANLI_LANES
  for (int i = 0; i < nb; ++i) out[i] = atan_lane(in[i]);
}

STANLI_BLOCK_NOINLINE void block_asin(const double* in, double* out,
                                      int nb) noexcept {
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_asin);
    return;
  }
  run_unit_domain_unary(
      in, out, nb, [](double v) { return asin_fast_lane(v); },
      [](double v) { return std::asin(v); });
}

STANLI_BLOCK_NOINLINE void block_acos(const double* in, double* out,
                                      int nb) noexcept {
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_acos);
    return;
  }
  run_unit_domain_unary(
      in, out, nb, [](double v) { return acos_fast_lane(v); },
      [](double v) { return std::acos(v); });
}

STANLI_BLOCK_NOINLINE void block_atan2(const double* a, const double* b,
                                       double* out, int nb) noexcept {
  if (try_dispatch_binary(a, b, out, nb, jit_tier1::Op::block_atan2)) return;
  if (buffers_overlap(a, out, nb) || buffers_overlap(b, out, nb)) [[unlikely]] {
    run_binary_overlap(a, b, out, nb, block_atan2);
    return;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  int special = 0;
  for (int i = 0; i < nb; ++i) {
    const double ay = std::fabs(a[i]);
    const double ax = std::fabs(b[i]);
    special |= ((ay > 0.0) & (ax > 0.0) & (ay < kInf) & (ax < kInf)) ? 0 : 1;
  }
  if (!special) [[likely]] {
#if defined(__aarch64__) || defined(__AVX2__)
    STANLI_LANES
#endif
    for (int i = 0; i < nb; ++i) out[i] = atan2_fast_lane(a[i], b[i]);
    return;
  }
  for (int i = 0; i < nb; ++i) {
    const double y = a[i];
    const double x = b[i];
    const double ay = std::fabs(y);
    const double ax = std::fabs(x);
    if ((ay > 0.0) && (ax > 0.0) && (ay < kInf) && (ax < kInf))
      out[i] = atan2_fast_lane(y, x);
    else
      out[i] = std::atan2(y, x);
  }
}

STANLI_BLOCK_NOINLINE void block_erf(const double* in, double* out,
                                     int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_erf)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_erf);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = std::erf(in[i]);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    int near = 0, mid = 0, far = 0;
    for (int i = 0; i < m; ++i) {
      const double a = std::fabs(x[i]);
      near |= (a < kErfNearMax) ? 1 : 0;
      mid |= (a >= kErfNearMax && a < kErfOneMax) ? 1 : 0;
      far |= !(a < kErfOneMax) ? 1 : 0;
    }
    if (!mid && !far) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) y[i] = erf_near_lane(x[i]);
    } else if (!near && !far) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        y[i] = std::copysign(1.0 - erfc_far(std::fabs(v)), v);
      }
    } else if (!mid) {
      STANLI_LANES
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        const double a = std::fabs(v);
        const double nv = erf_near_lane(a < kErfNearMax ? v : 0.0);
        const double fv = (a == a) ? std::copysign(1.0, v) : v;
        y[i] = (a < kErfNearMax) ? nv : fv;
      }
    } else {
      alignas(64) double mid_x[kB], mid_y[kB];
      int nm = 0;
      for (int i = 0; i < m; ++i) {
        const double a = std::fabs(x[i]);
        if (a >= kErfNearMax && a < kErfOneMax) mid_x[nm++] = x[i];
      }
      STANLI_LANES
      for (int i = 0; i < nm; ++i) {
        const double v = mid_x[i];
        mid_y[i] = std::copysign(1.0 - erfc_far(std::fabs(v)), v);
      }
      int km = 0;
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        const double a = std::fabs(v);
        if (a < kErfNearMax)
          y[i] = erf_near_lane(v);
        else if (a < kErfOneMax)
          y[i] = mid_y[km++];
        else
          y[i] = (a == a) ? std::copysign(1.0, v) : v;
      }
    }
  }
}

STANLI_BLOCK_NOINLINE void block_erf_slope(const double* in, double* out,
                                           int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_erf_slope)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_erf_slope);
    return;
  }
  if constexpr (!kBlockErfcLanes) {
    for (int i = 0; i < nb; ++i) out[i] = -erfc_slope(in[i]);
    return;
  }
  STANLI_LANES
  for (int i = 0; i < nb; ++i) out[i] = erf_slope_lane(in[i]);
}

STANLI_BLOCK_NOINLINE void block_log_sum_exp(const double* a, const double* b,
                                             double* out, int nb) noexcept {
  if (buffers_overlap(a, out, nb) || buffers_overlap(b, out, nb)) [[unlikely]] {
    run_binary_overlap(a, b, out, nb, block_log_sum_exp);
    return;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  alignas(64) double u[kB], hi[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double ai = a[off + i];
      const double bi = b[off + i];
      const double mx = ai > bi ? ai : bi;
      const double d = -std::fabs(ai - bi);
      const bool ok = (mx > -kInf) & (mx < kInf) & (d >= -700.0);
      special |= ok ? 0 : 1;
      hi[i] = mx;
      u[i] = exp_normal(ok ? d : 0.0);
    }
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      out[off + i] = hi[i] + log1p_unit(u[i]);
    }
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        const double ai = a[off + i];
        const double bi = b[off + i];
        const double mx = ai > bi ? ai : bi;
        const double d = -std::fabs(ai - bi);
        if (!((mx > -kInf) && (mx < kInf) && (d >= -700.0)))
          out[off + i] = stan::math::log_sum_exp(ai, bi);
      }
    }
  }
}

STANLI_BLOCK_NOINLINE void block_log_diff_exp(const double* a, const double* b,
                                              double* out, int nb) noexcept {
  if (buffers_overlap(a, out, nb) || buffers_overlap(b, out, nb)) [[unlikely]] {
    run_binary_overlap(a, b, out, nb, block_log_diff_exp);
    return;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  alignas(64) double e[kB], l1m[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double ai = a[off + i];
      const double bi = b[off + i];
      const double d = bi - ai;
      const bool ok = (ai > -kInf) & (ai < kInf) & (bi > -kInf) &
                      (d >= -700.0) & (d <= -0.7);
      special |= ok ? 0 : 1;
      e[i] = exp_normal(ok ? d : -1.0);
    }
    block_log1m_unchecked(e, l1m, m);
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      out[off + i] = a[off + i] + l1m[i];
    }
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        const double ai = a[off + i];
        const double bi = b[off + i];
        const double d = bi - ai;
        if (!((ai > -kInf) && (ai < kInf) && (bi > -kInf) && (d >= -700.0) &&
              (d <= -0.7))) {
          if ((ai > -kInf) && (ai < kInf) && (d < -745.0))
            out[off + i] = ai;
          else
            out[off + i] = stan::math::log_diff_exp(ai, bi);
        }
      }
    }
  }
}

STANLI_BLOCK_NOINLINE void block_multiply_log(const double* a, const double* b,
                                              double* out, int nb) noexcept {
  if (buffers_overlap(a, out, nb) || buffers_overlap(b, out, nb)) [[unlikely]] {
    run_binary_overlap(a, b, out, nb, block_multiply_log);
    return;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  alignas(64) double lb[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double bi = b[off + i];
      const bool ok = (bi >= kMinNorm) & (bi <= kMaxNorm);
      special |= ok ? 0 : 1;
      lb[i] = log_normal(ok ? bi : 1.0);
    }
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      out[off + i] = a[off + i] * lb[i];
    }
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        const double ai = a[off + i];
        const double bi = b[off + i];
        if (!((bi >= kMinNorm) && (bi <= kMaxNorm))) {
          if (ai == 0.0 && bi >= 0.0 && bi < kInf)
            out[off + i] = bi == 0.0 ? 0.0 : (bi < 1.0 ? -ai : ai);
          else
            out[off + i] = stan::math::multiply_log(ai, bi);
        }
      }
    }
  }
}

STANLI_BLOCK_NOINLINE void block_log_mix(const double* th, const double* l1,
                                         const double* l2, double* out,
                                         int nb) noexcept {
  if (buffers_overlap(th, out, nb) || buffers_overlap(l1, out, nb) ||
      buffers_overlap(l2, out, nb)) [[unlikely]] {
    run_ternary_overlap(th, l1, l2, out, nb, block_log_mix);
    return;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  alignas(64) double hi[kB], p[kB], e[kB];
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    int special = 0;
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double ti = th[off + i];
      const double a = l1[off + i];
      const double b = l2[off + i];
      const bool ag = a > b;
      const double mx = ag ? a : b;
      const double mn = ag ? b : a;
      const double pi = ag ? ti : 1.0 - ti;
      const double d = mn - mx;
      const bool ok = log_mix_interior_ok(ti, mx, mn, d);
      special |= ok ? 0 : 1;
      hi[i] = mx;
      p[i] = ok ? pi : 0.5;
      e[i] = exp_normal(ok ? d : 0.0);
    }
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double pi = p[i];
      const double arg = pi + (1.0 - pi) * e[i];
      const bool arg_ok = (arg >= kMinNorm) & (arg <= kLogMixHighArg);
      special |= arg_ok ? 0 : 1;
      out[off + i] = hi[i] + log_normal(arg_ok ? arg : 1.0);
    }
    if (special) [[unlikely]] {
      for (int i = 0; i < m; ++i) {
        const double ti = th[off + i];
        const double a = l1[off + i];
        const double b = l2[off + i];
        const bool ag = a > b;
        const double mx = ag ? a : b;
        const double mn = ag ? b : a;
        const double pi = ag ? ti : 1.0 - ti;
        const double d = mn - mx;
        const bool ok = log_mix_interior_ok(ti, mx, mn, d);
        const double e_d = ok ? exp_normal(d) : 0.0;
        const double arg = ok ? (pi + (1.0 - pi) * e_d) : 0.0;
        if (!(ok && arg >= kMinNorm && arg <= kLogMixHighArg)) {
          if (std::isnan(ti) || std::isnan(a) || std::isnan(b) || ti < 0.0 ||
              ti > 1.0)
            out[off + i] = std::numeric_limits<double>::quiet_NaN();
          else if (ok && arg > kLogMixHighArg && arg <= 1.0) {
            const double qi = ag ? (1.0 - ti) : ti;
            out[off + i] = log_mix_high_arg_scalar(mx, qi, d, e_d);
          } else
            out[off + i] = stan::math::log_mix(ti, a, b);
        }
      }
    }
  }
}

STANLI_BLOCK_NOINLINE void block_logit(const double* in, double* out,
                                       int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_logit)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_logit);
    return;
  }
  int special = 0;
  STANLI_LANES
  for (int i = 0; i < nb; ++i) {
    const double x = in[i];
    const double q = x / (1.0 - x);
    const bool ok = (q >= kMinNorm) & (q <= kMaxNorm);
    special |= ok ? 0 : 1;
    out[i] = log_normal(ok ? q : 1.0);
  }
  if (special) [[unlikely]] {
    for (int i = 0; i < nb; ++i) {
      const double x = in[i];
      const double q = x / (1.0 - x);
      if (!(q >= kMinNorm && q <= kMaxNorm)) out[i] = std::log(q);
    }
  }
}

STANLI_BLOCK_NOINLINE void block_hypot(const double* a, const double* b,
                                       double* out, int nb) noexcept {
  if (buffers_overlap(a, out, nb) || buffers_overlap(b, out, nb)) [[unlikely]] {
    run_binary_overlap(a, b, out, nb, block_hypot);
    return;
  }
  for (int i = 0; i < nb; ++i) out[i] = std::hypot(a[i], b[i]);
}

STANLI_BLOCK_NOINLINE void block_phi(const double* in, double* out,
                                     int nb) noexcept {
  if (try_dispatch_unary(in, out, nb, jit_tier1::Op::block_phi)) return;
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_phi);
    return;
  }
  for (int off = 0; off < nb; off += kB) {
    const int m = (nb - off) < kB ? (nb - off) : kB;
    const double* x = in + off;
    double* y = out + off;
    if constexpr (!kBlockErfcLanes) {
      for (int i = 0; i < m; ++i) {
        const double v = x[i];
        y[i] = v < kPhiUnderflowX  ? 0.0
               : v > kPhiOverflowX ? 1.0
                                   : 0.5 * std::erfc(-kPhiInvSqrtTwo * v);
      }
      continue;
    }
    alignas(64) double arg[kB];
    STANLI_LANES
    for (int i = 0; i < m; ++i) arg[i] = -kPhiInvSqrtTwo * x[i];
    block_erfc(arg, y, m);
    STANLI_LANES
    for (int i = 0; i < m; ++i) {
      const double v = x[i];
      y[i] = v < kPhiUnderflowX ? 0.0 : (v > kPhiOverflowX ? 1.0 : 0.5 * y[i]);
    }
  }
}

STANLI_BLOCK_NOINLINE void block_inv_phi(const double* in, double* out,
                                         int nb) noexcept {
  if (buffers_overlap(in, out, nb)) [[unlikely]] {
    run_unary_overlap(in, out, nb, block_inv_phi);
    return;
  }
  for (int i = 0; i < nb; ++i) out[i] = inv_Phi_unchecked_scalar(in[i]);
}

// ---------------------------------------------------------------------------
// Span entry points (previously block_spans.cpp)
// ---------------------------------------------------------------------------

void exp_span(const double* in, double* out, int64_t n) noexcept {
  run_span(block_exp, in, out, n);
}

void log1p_span(const double* in, double* out, int64_t n) noexcept {
  run_span(block_log1p_unchecked, in, out, n);
}

}  // namespace block_math
}  // namespace stanli
