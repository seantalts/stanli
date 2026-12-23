// Process-once veclift-JIT Tier 1 micro-kernels for portable builds:
//   - dot_value, dot_pullback, bulk_add_adj
//   - block_exp, block_log, block_log1p_unchecked, block_log1m_unchecked,
//     block_expm1, block_tanh, block_tanh_slope, block_sinh, block_cosh,
//     block_pow, block_inv_logit, block_log1p_exp, block_logit, block_phi,
//     block_sin, block_cos, block_cos_slope, block_tan, block_atan, block_asin,
//     block_acos, block_atan2, block_erfc, block_erfc_slope, block_erf,
//     block_erf_slope, block_lgamma, block_digamma, block_lbeta
//
// Zero AOT SIMD bloat, zero -m compiler flags, zero Stan Math / Eigen / Boost
// / veclift headers exposed here. Fork-safe on POSIX via getpid()-keyed atomic
// state (zero std::call_once, zero pthread_atfork, zero mutexes) and zero
// thread_local destructors (Windows Rtools45 safe).
//
// On ARM64, Emscripten/WASM, STANLI_NO_JIT, and STANLI_ENABLE_JIT=OFF builds,
// dispatch() is a compile-time nullptr (zero atomic loads, zero branches).
// On x86-64 JIT-enabled builds, dispatch() performs relaxed epoch validation
// plus an atomic pointer load (zero syscalls) checked after a minimum length
// threshold at call sites.
#ifndef STANLI_JIT_TIER1_HPP
#define STANLI_JIT_TIER1_HPP

#include <stanli/stanli_jit.h>

#include <atomic>
#include <cstdint>

#if !defined(STANLI_NO_JIT) && !defined(STANLI_NO_JIT_TIER1_BUILD) &&    \
    !defined(__EMSCRIPTEN__) &&                                          \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(__x86_64__) || \
     defined(_M_X64))
#define STANLI_JIT_TIER1_DECL 1
#else
#define STANLI_JIT_TIER1_DECL 0
#endif

#if STANLI_JIT_TIER1_DECL && (defined(__x86_64__) || defined(_M_X64))
#define STANLI_JIT_TIER1_DISPATCH 1
#else
#define STANLI_JIT_TIER1_DISPATCH 0
#endif

namespace stanli {
namespace jit_tier1 {

// Minimum vector lengths before jumping through the runtime-dispatched table
// on x86-64, keeping short-vector paths inline without indirect call overhead.
constexpr int64_t kMinDotN = 16;
constexpr int64_t kMinPullbackN = 8;
constexpr int64_t kMinBulkAddN = 16;
constexpr int32_t kMinBlockN = 16;

using DotValueFn = double (*)(const double* a, const double* b, int64_t n);
using DotPullbackFn = void (*)(double* dst, const double* x, int64_t n,
                               double seed);
using BulkAddAdjFn = void (*)(double* dst, const double* src, int64_t n);
using BlockUnaryFn = void (*)(const double* in, double* out, int32_t nb);
using BlockBinaryFn = void (*)(const double* a, const double* b, double* out,
                               int32_t nb);
using BlockUnaryFallbackFn = void (*)(const double* in, double* out, int32_t nb,
                                      double (*fallback)(double));
using BlockLgammaFn = void (*)(const double* in, double* out, int32_t nb,
                               const double* int_tbl,
                               double (*fallback)(double));

struct Kernels {
  DotValueFn dot_value = nullptr;
  DotPullbackFn dot_pullback = nullptr;
  BulkAddAdjFn bulk_add_adj = nullptr;
  BlockUnaryFn block_exp = nullptr;
  BlockUnaryFn block_log = nullptr;
  BlockUnaryFn block_log1p_unchecked = nullptr;
  BlockUnaryFn block_log1m_unchecked = nullptr;
  BlockUnaryFn block_expm1 = nullptr;
  BlockUnaryFn block_tanh = nullptr;
  BlockUnaryFn block_tanh_slope = nullptr;
  BlockUnaryFn block_sinh = nullptr;
  BlockUnaryFn block_cosh = nullptr;
  BlockBinaryFn block_pow = nullptr;
  BlockUnaryFallbackFn block_inv_logit = nullptr;
  BlockUnaryFallbackFn block_log1p_exp = nullptr;
  BlockUnaryFn block_logit = nullptr;
  BlockUnaryFn block_phi = nullptr;
  BlockUnaryFn block_sin = nullptr;
  BlockUnaryFn block_cos = nullptr;
  BlockUnaryFn block_cos_slope = nullptr;
  BlockUnaryFn block_tan = nullptr;
  BlockUnaryFn block_atan = nullptr;
  BlockUnaryFn block_asin = nullptr;
  BlockUnaryFn block_acos = nullptr;
  BlockBinaryFn block_atan2 = nullptr;
  BlockUnaryFn block_erfc = nullptr;
  BlockUnaryFn block_erfc_slope = nullptr;
  BlockUnaryFn block_erf = nullptr;
  BlockUnaryFn block_erf_slope = nullptr;
  BlockLgammaFn block_lgamma = nullptr;
  BlockUnaryFn block_digamma = nullptr;
  BlockBinaryFn block_lbeta = nullptr;
  uint64_t epoch = 0;  // owning process epoch (getpid() on POSIX)
};

#if STANLI_JIT_TIER1_DECL

namespace detail {
const Kernels* kernels_impl() noexcept;
int target_lanes_impl() noexcept;
bool target_has_fma_impl() noexcept;

#if STANLI_JIT_TIER1_DISPATCH
constexpr uintptr_t kDispatchUninit = 0;
constexpr uintptr_t kDispatchDisabled = 1;
extern std::atomic<uintptr_t> g_dispatch_ptr;
extern std::atomic<uint64_t> g_dispatch_epoch;
extern const std::atomic<uint64_t>* const g_live_epoch_ptr;
const Kernels* init_slow(bool for_dispatch) noexcept;
#endif
}  // namespace detail

// Compiled Tier 1 kernels for direct calls/tests on any native JIT host
// (ARM64 NEON, x86-64 AVX2/SSE4.1/SSE2). Respects STANLI_DISABLE_JIT_TIER1,
// STANLI_NO_JIT_TIER1, and STANLI_NO_JIT.
inline const Kernels* kernels() noexcept { return detail::kernels_impl(); }

// Runtime-dispatched Tier 1 kernels for hot C++ entry points. Active only
// when compiled for x86-64 with JIT enabled and veclift targets a wider or
// FMA-capable ISA than the AOT baseline (e.g. portable x86-64 builds on
// AVX2+FMA hosts). Compile-time nullptr on ARM64, WASM, and non-JIT builds.
// Respects STANLI_DISABLE_JIT_TIER1, STANLI_NO_JIT_TIER1, and STANLI_NO_JIT.
#if STANLI_JIT_TIER1_DISPATCH
inline const Kernels* dispatch() noexcept {
  const uint64_t now =
      detail::g_live_epoch_ptr->load(std::memory_order_relaxed);
  const uintptr_t raw = detail::g_dispatch_ptr.load(std::memory_order_acquire);
  if (raw > detail::kDispatchDisabled) {
    const auto* k = reinterpret_cast<const Kernels*>(raw);
    if (k->epoch == now) [[likely]]
      return k;
  } else if (raw == detail::kDispatchDisabled) {
    if (detail::g_dispatch_epoch.load(std::memory_order_relaxed) == now)
        [[likely]]
      return nullptr;
  }
  return detail::init_slow(/*for_dispatch=*/true);
}
#else
inline constexpr const Kernels* dispatch() noexcept { return nullptr; }
#endif

inline bool available() noexcept { return kernels() != nullptr; }
inline bool dispatch_active() noexcept { return dispatch() != nullptr; }
inline bool has_block_erfc() noexcept {
  const Kernels* k = dispatch();
  return k != nullptr && k->block_erfc != nullptr;
}
inline bool has_block_erfc_slope() noexcept {
  const Kernels* k = dispatch();
  return k != nullptr && k->block_erfc_slope != nullptr;
}
inline bool has_block_erf() noexcept {
  const Kernels* k = dispatch();
  return k != nullptr && k->block_erf != nullptr;
}
inline bool has_block_erf_slope() noexcept {
  const Kernels* k = dispatch();
  return k != nullptr && k->block_erf_slope != nullptr;
}
inline bool has_block_digamma() noexcept {
  const Kernels* k = dispatch();
  return k != nullptr && k->block_digamma != nullptr;
}
inline bool has_block_lbeta() noexcept {
  const Kernels* k = dispatch();
  return k != nullptr && k->block_lbeta != nullptr;
}
inline int target_lanes() noexcept { return detail::target_lanes_impl(); }
inline bool target_has_fma() noexcept { return detail::target_has_fma_impl(); }

#else

inline constexpr const Kernels* kernels() noexcept { return nullptr; }
inline constexpr const Kernels* dispatch() noexcept { return nullptr; }
inline constexpr bool available() noexcept { return false; }
inline constexpr bool dispatch_active() noexcept { return false; }
inline constexpr bool has_block_erfc() noexcept { return false; }
inline constexpr bool has_block_erfc_slope() noexcept { return false; }
inline constexpr bool has_block_erf() noexcept { return false; }
inline constexpr bool has_block_erf_slope() noexcept { return false; }
inline constexpr bool has_block_digamma() noexcept { return false; }
inline constexpr bool has_block_lbeta() noexcept { return false; }
inline constexpr int target_lanes() noexcept { return 0; }
inline constexpr bool target_has_fma() noexcept { return false; }

#endif  // STANLI_JIT_TIER1_DECL

}  // namespace jit_tier1
}  // namespace stanli

#endif  // STANLI_JIT_TIER1_HPP
