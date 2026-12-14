// Runtime helpers for C++ emitted by tools/stdlib_emit/core_cpp_printer.py
// (the 1-to-1 StanLIR-Core -> C++ fallback printer for WASM / JIT-off builds).
//
// Kept separate from stdlib_density.hpp so both headers compose cleanly with
// zero symbol/macro conflicts. Portable C++17 (Clang, Emscripten WASM, Linux
// GCC, Windows UCRT64 GCC, MSVC).
#ifndef STANLI_KERNELS_STDLIB_CORE_EMIT_HPP
#define STANLI_KERNELS_STDLIB_CORE_EMIT_HPP

#include <stanli/block_math.hpp>
#include <stanli/message.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_semantics.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>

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

// Shared 64-lane block_* helpers and CompensatedSum come from
// <stanli/block_math.hpp>. On WASM SIMD128 builds, block_{log,exp,log1p*,
// log1m*,log1p_exp,inv_logit} intentionally use the shared branch-free
// polynomial fast paths (<= 1-2 ULP for log/exp/log1p/log1m, up to 3 ULP for
// log1p_exp and 4 ULP for inv_logit, matching stdlib_density.hpp).
using block_math::block_digamma;
using block_math::block_erfc;
using block_math::block_exp;
using block_math::block_inv_logit;
using block_math::block_lbeta;
using block_math::block_lgamma;
using block_math::block_log;
using block_math::block_log1m;
using block_math::block_log1m_unchecked;
using block_math::block_log1p;
using block_math::block_log1p_exp;
using block_math::block_log1p_unchecked;
using block_math::block_pow;
using block_math::chunk_reduce_64_plain;
using block_math::CompensatedSum;
using block_math::kB;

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

// Execution context for generated StanLIR-Core C++ functions.
// Accumulates into local `lp`/`lp_comp` so a thrown Reject leaves the caller's
// `frame.lp` and gradient completely untouched. When `any_oos` is set, the
// caller receives `-inf` and the discarded contribution's pullback is skipped
// (never relying on a `0.0` seed over singular `0*Inf`/`0/0` derivatives).
struct CoreContext {
  double lp = 0.0;
  double lp_comp = 0.0;
  double lp_adj = 1.0;
  bool any_oos = false;
  std::vector<double> tape_f64;
  std::vector<uint8_t> tape_bit;
  std::vector<int64_t> tape_trip;

  void add_target(double x, bool compensated) {
    if (compensated) {
      fold_add(lp, x, lp_comp);
    } else {
      lp += x;
    }
  }

  void add_target_block(const double* buf, int nb, bool compensated) {
    if (nb == kB) {
      const double cs = chunk_reduce_64_plain(buf);
      if (!compensated) {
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
