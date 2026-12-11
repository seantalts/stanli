// Runtime helpers for C++ emitted by tools/stdlib_emit/core_cpp_printer.py
// (the 1-to-1 StanLIR-Core -> C++ fallback printer for WASM / JIT-off builds).
//
// Kept separate from stdlib_density.hpp so both headers compose cleanly with
// zero symbol/macro conflicts. Portable C++17 (Clang, Emscripten WASM, Linux
// GCC, Windows UCRT64 GCC, MSVC).
#ifndef STANLI_KERNELS_STDLIB_CORE_EMIT_HPP
#define STANLI_KERNELS_STDLIB_CORE_EMIT_HPP

#include <stanli/message.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_semantics.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// JIT-off / WASM gating helpers.
#if defined(STANLI_HAS_JIT) && STANLI_HAS_JIT
#define STANLI_CORE_HAS_JIT 1
#define STANLI_CORE_IF_NO_JIT(...)
#else
#define STANLI_CORE_HAS_JIT 0
#define STANLI_CORE_IF_NO_JIT(...) __VA_ARGS__
#endif

// Portable auto-vectorization hint for independent kForBlock lanes.
#ifndef STANLI_LANES
#if defined(__clang__)
#define STANLI_LANES _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define STANLI_LANES _Pragma("GCC ivdep")
#else
#define STANLI_LANES
#endif
#endif

// Portable function attributes (safe on GCC, Clang, Emscripten, and MSVC).
#if defined(__clang__) || defined(__GNUC__)
#define STANLI_CORE_NOINLINE __attribute__((noinline))
#define STANLI_CORE_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define STANLI_CORE_NOINLINE __declspec(noinline)
#define STANLI_CORE_ALWAYS_INLINE __forceinline
#else
#define STANLI_CORE_NOINLINE
#define STANLI_CORE_ALWAYS_INLINE inline
#endif

namespace stanli {
namespace stdlib_core {

inline constexpr bool kHasJit = (STANLI_CORE_HAS_JIT != 0);
inline constexpr int kB = 64;

// Knuth two-sum addition matching stanlir_interp.cpp::fold_add, including
// cold scaled TwoSum error recovery when |c + x| overflows the unscaled error
// term while remaining finite.
inline void fold_add(double& c, double x, double& e) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double s = c + x;
  if (std::isfinite(s)) {
    double err = two_sum_error(c, x, s);
    if (!std::isfinite(err)) {
      err = 2.0 * two_sum_error(0.5 * c, 0.5 * x, 0.5 * s);
    }
    e += err;
  }
  c = s;
}

// Canonical 64-lane 4xF64X2 interleaved plain fadd tree reduction, matching
// stanlir_interp.cpp::chunk_reduce_64_plain and rust/stanli_jit/src/lower.rs
// bit-for-bit.
inline double chunk_reduce_64_plain(const double* buf) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  double s[8] = {-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0};
  for (int k = 0; k < kB; k += 8) {
    for (int j = 0; j < 8; ++j) s[j] += buf[k + j];
  }
  const double s02 = s[0] + s[2];
  const double s13 = s[1] + s[3];
  const double s46 = s[4] + s[6];
  const double s57 = s[5] + s[7];
  const double sl0 = s02 + s46;
  const double sl1 = s13 + s57;
  return sl0 + sl1;
}

inline double block_sum(const double* v, int m) {
  if (m == kB) return chunk_reduce_64_plain(v);
  double s = 0.0;
  for (int i = 0; i < m; ++i) s += v[i];
  return s;
}

inline bool try_combine_chunk_comp(double dst, double dst_comp, double cs,
                                   double& out_dst, double& out_comp) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double ns = dst + cs;
  const double ne = dst_comp + two_sum_error(dst, cs, ns);
  if (!std::isfinite(ns) || !std::isfinite(ne)) return false;
  out_dst = ns;
  out_comp = ne;
  return true;
}

// M1 chunk-tree + outer two_sum accumulator with cold !isfinite scalar-order
// replay in Default mode, and plain reduction in Fast mode.
struct CompensatedSum {
  double sum = 0.0;
  double comp = 0.0;

  void add(double x, bool fast_mode = false) {
    if (fast_mode) {
      sum += x;
    } else {
      fold_add(sum, x, comp);
    }
  }

  void add_chunk_64(const double* buf, bool fast_mode = false) {
    const double cs = chunk_reduce_64_plain(buf);
    if (fast_mode) {
      sum += cs;
      return;
    }
    if (!try_combine_chunk_comp(sum, comp, cs, sum, comp)) {
      for (int i = 0; i < kB; ++i) fold_add(sum, buf[i], comp);
    }
  }

  void add_block(const double* buf, int nb, bool fast_mode = false) {
    if (nb == kB) {
      add_chunk_64(buf, fast_mode);
      return;
    }
    for (int i = 0; i < nb; ++i) add(buf[i], fast_mode);
  }

  double value() const { return std::isfinite(sum) ? (sum + comp) : sum; }
};

// ---------------------------------------------------------------------------
// 64-lane block transcendental helpers (isolated out of arithmetic loops so
// surrounding STANLI_LANES loops auto-vectorize to NEON / AVX2 / WASM f64x2).
// ---------------------------------------------------------------------------

STANLI_CORE_NOINLINE inline void block_log(const double* in, double* out,
                                           int nb) noexcept {
#if defined(__x86_64__) && !defined(__AVX2__)
  for (int i = 0; i < nb; ++i) out[i] = std::log(in[i]);
#else
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1>> y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1>>(in).log();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).log();
#endif
}

STANLI_CORE_NOINLINE inline void block_exp(const double* in, double* out,
                                           int nb) noexcept {
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1>> y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1>>(in).exp();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).exp();
}

STANLI_CORE_NOINLINE inline void block_log1p(const double* in, double* out,
                                             int nb) {
  bool below = false;
  for (int i = 0; i < nb; ++i) below |= (in[i] < -1.0);
  if (below) {
    for (int i = 0; i < nb; ++i)
      out[i] = ir::unary_value_of<ir::UnaryOp::Log1p>(ir::kLog1pChecked, in[i]);
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).log1p();
}

STANLI_CORE_NOINLINE inline void block_log1p_unchecked(const double* in,
                                                       double* out,
                                                       int nb) noexcept {
#if defined(__x86_64__) && !defined(__AVX2__)
  for (int i = 0; i < nb; ++i) out[i] = std::log1p(in[i]);
#else
  if (nb == kB) {
    Eigen::Map<Eigen::Array<double, kB, 1>> y(out);
    y = Eigen::Map<const Eigen::Array<double, kB, 1>>(in).log1p();
    return;
  }
  Eigen::Map<Eigen::ArrayXd> y(out, nb);
  y = Eigen::Map<const Eigen::ArrayXd>(in, nb).log1p();
#endif
}

STANLI_CORE_NOINLINE inline void block_log1m(const double* in, double* out,
                                             int nb) {
  bool above = false;
  for (int i = 0; i < nb; ++i) above |= (in[i] > 1.0);
  if (above) {
    for (int i = 0; i < nb; ++i)
      out[i] = ir::unary_value_of<ir::UnaryOp::Log1m>(0u, in[i]);
    return;
  }
  alignas(64) double neg[kB];
  STANLI_LANES
  for (int i = 0; i < nb; ++i) neg[i] = -in[i];
  block_log1p_unchecked(neg, out, nb);
}

STANLI_CORE_NOINLINE inline void block_log1m_unchecked(const double* in,
                                                       double* out,
                                                       int nb) noexcept {
#if defined(__x86_64__) && !defined(__AVX2__)
  for (int i = 0; i < nb; ++i) out[i] = std::log1p(-in[i]);
#else
  alignas(64) double neg[kB];
  STANLI_LANES
  for (int i = 0; i < nb; ++i) neg[i] = -in[i];
  block_log1p_unchecked(neg, out, nb);
#endif
}

STANLI_CORE_NOINLINE inline void block_pow(const double* a, const double* b,
                                           double* out, int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = std::pow(a[i], b[i]);
}

STANLI_CORE_NOINLINE inline void block_lgamma(const double* in, double* out,
                                              int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = stan::math::lgamma(in[i]);
}

STANLI_CORE_NOINLINE inline void block_digamma(const double* in, double* out,
                                               int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = stan::math::digamma(in[i]);
}

STANLI_CORE_NOINLINE inline void block_erfc(const double* in, double* out,
                                            int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = std::erfc(in[i]);
}

STANLI_CORE_NOINLINE inline void block_log1p_exp(const double* in, double* out,
                                                 int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = stan::math::log1p_exp(in[i]);
}

STANLI_CORE_NOINLINE inline void block_inv_logit(const double* in, double* out,
                                                 int nb) noexcept {
  for (int i = 0; i < nb; ++i) out[i] = stan::math::inv_logit(in[i]);
}

// Reject / FatalError helper preserving exact Stan MessageSpec formatting and
// 1-based indices.
[[noreturn]] inline void reject(MessageError error,
                                std::initializer_list<const char*> chunks,
                                std::initializer_list<bool> integer,
                                std::initializer_list<double> values,
                                bool bound_to_string = false) {
  MessageSpec spec;
  spec.error = error;
  for (const char* c : chunks) spec.chunks.emplace_back(c);
  for (bool i : integer) {
    spec.shapes.emplace_back();
    spec.shapes.back().integer = i;
  }
  std::vector<double> v(values);
  std::string tail;
  if (bound_to_string && !v.empty()) {
    tail = std::to_string(v.back()) + spec.chunks.back();
    v.pop_back();
    spec.shapes.pop_back();
    spec.chunks.pop_back();
  }
  throw_message(error, render_message(
                           spec, v.size(),
                           [&](size_t k) -> const MessageShape& {
                             return spec.shapes[k];
                           },
                           [&](size_t k, int64_t) { return v[k]; }) +
                           tail);
}

// Execution context for generated StanLIR-Core C++ functions.
// Accumulates into local `lp`/`lp_comp` so a thrown Reject leaves the caller's
// `frame.lp` and gradient completely untouched. When `any_oos` is set, the
// caller receives `-inf` and the discarded contribution's pullback is skipped
// (never relying on a `0.0` seed over singular `0*Inf`/`0/0` derivatives).
struct CoreContext {
  double lp = 0.0;
  double lp_comp = 0.0;
  double lp_adj = 1.0;
  bool fast_mode = false;
  bool any_oos = false;
  std::vector<double> tape_f64;
  std::vector<uint8_t> tape_bit;
  std::vector<int64_t> tape_trip;

  void add_target(double x, bool compensated) {
    if (compensated && !fast_mode) {
      fold_add(lp, x, lp_comp);
    } else {
      lp += x;
    }
  }

  void add_target_block(const double* buf, int nb, bool compensated) {
    if (nb == kB) {
      const double cs = chunk_reduce_64_plain(buf);
      if (!compensated || fast_mode) {
        lp += cs;
        return;
      }
      if (!try_combine_chunk_comp(lp, lp_comp, cs, lp, lp_comp)) {
        for (int i = 0; i < kB; ++i) fold_add(lp, buf[i], lp_comp);
      }
      return;
    }
    for (int i = 0; i < nb; ++i) add_target(buf[i], compensated);
  }

  double finalized_lp() const {
    if (any_oos) return -std::numeric_limits<double>::infinity();
    return std::isfinite(lp) ? (lp + lp_comp) : lp;
  }

  void push_f64(const double* p, int64_t n) {
    tape_f64.insert(tape_f64.end(), p, p + n);
  }
  void pop_f64(double* p, int64_t n) {
    const size_t sz = tape_f64.size();
    const size_t off = sz - static_cast<size_t>(n);
    std::copy_n(tape_f64.data() + off, n, p);
    tape_f64.resize(off);
  }
  void push_bit(bool b) { tape_bit.push_back(b ? 1u : 0u); }
  double pop_bit() {
    const uint8_t b = tape_bit.back();
    tape_bit.pop_back();
    return b ? 1.0 : 0.0;
  }
  void push_trip(int64_t t) { tape_trip.push_back(t); }
  double pop_trip() {
    const int64_t t = tape_trip.back();
    tape_trip.pop_back();
    return static_cast<double>(t);
  }
};

}  // namespace stdlib_core
}  // namespace stanli

#endif
