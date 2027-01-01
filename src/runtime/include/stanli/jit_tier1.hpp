// Lazy per-op veclift-JIT Tier 1 micro-kernels for portable builds:
//   - dot_value, dot_pullback, bulk_add_adj
//   - block_exp, block_log, block_log1p_unchecked, block_log1m_unchecked,
//     block_expm1, block_tanh, block_tanh_slope, block_pow, block_inv_logit,
//     block_log1p_exp, block_logit, block_phi, block_sin, block_cos,
//     block_cos_slope, block_tan, block_atan, block_atan2, block_erfc,
//     block_erfc_slope, block_erf, block_erf_slope, block_lgamma,
//     block_digamma, block_lbeta
//
// Zero AOT SIMD bloat, zero -m compiler flags, zero Stan Math / Eigen / Boost
// / veclift headers exposed here. Fork-safe on POSIX via getpid()-keyed atomic
// state (zero std::call_once, zero pthread_atfork, zero mutexes) and zero
// thread_local destructors (Windows Rtools45 safe).
//
// On ARM64, Emscripten/WASM, STANLI_NO_JIT, and STANLI_ENABLE_JIT=OFF builds,
// dispatch_op() is a compile-time nullptr (zero atomic loads, zero branches).
// On x86-64 JIT-enabled builds, dispatch_op() performs relaxed epoch
// validation plus an atomic pointer load (zero syscalls) and compiles only
// the requested kernel on first use.
#ifndef STANLI_JIT_TIER1_HPP
#define STANLI_JIT_TIER1_HPP

#include <stanli/stanli_jit.h>

#include <atomic>
#include <cstddef>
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

#define STANLI_TIER1_OPS(X)                \
  X(dot_value, DotValueFn)                 \
  X(dot_pullback, DotPullbackFn)           \
  X(bulk_add_adj, BulkAddAdjFn)            \
  X(block_exp, BlockUnaryFn)               \
  X(block_log, BlockUnaryFn)               \
  X(block_log1p_unchecked, BlockUnaryFn)   \
  X(block_log1m_unchecked, BlockUnaryFn)   \
  X(block_expm1, BlockUnaryFn)             \
  X(block_tanh, BlockUnaryFn)              \
  X(block_tanh_slope, BlockUnaryFn)        \
  X(block_pow, BlockBinaryFn)              \
  X(block_inv_logit, BlockUnaryFallbackFn) \
  X(block_log1p_exp, BlockUnaryFallbackFn) \
  X(block_logit, BlockUnaryFn)             \
  X(block_phi, BlockUnaryFn)               \
  X(block_sin, BlockUnaryFn)               \
  X(block_cos, BlockUnaryFn)               \
  X(block_cos_slope, BlockUnaryFn)         \
  X(block_tan, BlockUnaryFn)               \
  X(block_atan, BlockUnaryFn)              \
  X(block_atan2, BlockBinaryFn)            \
  X(block_erfc, BlockUnaryFn)              \
  X(block_erfc_slope, BlockUnaryFn)        \
  X(block_erf, BlockUnaryFn)               \
  X(block_erf_slope, BlockUnaryFn)         \
  X(block_lgamma, BlockLgammaFn)           \
  X(block_digamma, BlockUnaryFn)           \
  X(block_lbeta, BlockBinaryFn)

enum class Op : uint8_t {
#define STANLI_TIER1_ENUM(field, ty) field,
  STANLI_TIER1_OPS(STANLI_TIER1_ENUM)
#undef STANLI_TIER1_ENUM
      Count
};

constexpr size_t kNumOps = static_cast<size_t>(Op::Count);

struct Kernels {
#define STANLI_TIER1_FIELD(field, ty) ty field = nullptr;
  STANLI_TIER1_OPS(STANLI_TIER1_FIELD)
#undef STANLI_TIER1_FIELD
  uint64_t epoch = 0;  // owning process epoch (getpid() on POSIX)
};

#if STANLI_JIT_TIER1_DECL

namespace detail {
const Kernels* kernels_impl() noexcept;
uint64_t dispatch_epoch_impl() noexcept;
size_t compiled_count_impl() noexcept;
int target_lanes_impl() noexcept;
bool target_has_fma_impl() noexcept;

#if STANLI_JIT_TIER1_DISPATCH
constexpr uintptr_t kDispatchUninit = 0;
constexpr uintptr_t kDispatchDisabled = 1;
struct DispatchSlot {
  uintptr_t fn = 0;
  uint64_t epoch = 0;
};
extern std::atomic<uintptr_t> g_op_ptr[kNumOps];
extern std::atomic<uint64_t> g_op_epoch[kNumOps];
extern const std::atomic<uint64_t>* const g_live_epoch_ptr;
uintptr_t init_op_slow(Op op, bool for_dispatch) noexcept;
#endif
}  // namespace detail

// Compiled Tier 1 kernels for direct calls/tests on any native JIT host
// (ARM64 NEON, x86-64 AVX2/SSE4.1/SSE2). Respects STANLI_DISABLE_JIT_TIER1,
// STANLI_NO_JIT_TIER1, and STANLI_NO_JIT. Eagerly compiles any uncached ops.
inline const Kernels* kernels() noexcept { return detail::kernels_impl(); }

// Owning process epoch if runtime Tier 1 dispatch is eligible on this host
// and not disabled by env switches (0 otherwise). Does NOT compile any ops.
inline uint64_t dispatch_epoch() noexcept {
#if STANLI_JIT_TIER1_DISPATCH
  return detail::dispatch_epoch_impl();
#else
  return 0;
#endif
}

// Runtime-dispatched single Tier 1 kernel for hot C++ entry points. Active
// only when compiled for x86-64 with JIT enabled and veclift targets a wider
// or FMA-capable ISA than the AOT baseline (e.g. portable x86-64 builds on
// AVX2+FMA hosts). Compiles only `op` on first use. Compile-time nullptr on
// ARM64, WASM, and non-JIT builds.
template <class Fn>
inline Fn dispatch_op(Op op) noexcept {
#if STANLI_JIT_TIER1_DISPATCH
  const size_t idx = static_cast<size_t>(op);
  const uint64_t now =
      detail::g_live_epoch_ptr->load(std::memory_order_relaxed);
  const uintptr_t raw = detail::g_op_ptr[idx].load(std::memory_order_acquire);
  if (raw > detail::kDispatchDisabled) {
    const auto* slot = reinterpret_cast<const detail::DispatchSlot*>(raw);
    if (slot->epoch == now) [[likely]]
      return reinterpret_cast<Fn>(slot->fn);
  } else if (raw == detail::kDispatchDisabled) {
    if (detail::g_op_epoch[idx].load(std::memory_order_acquire) == now)
        [[likely]]
      return nullptr;
  }
  return reinterpret_cast<Fn>(detail::init_op_slow(op, /*for_dispatch=*/true));
#else
  (void)op;
  return nullptr;
#endif
}

inline bool available() noexcept { return detail::target_lanes_impl() >= 2; }
inline bool dispatch_active() noexcept { return dispatch_epoch() != 0; }
inline size_t compiled_count() noexcept {
  return detail::compiled_count_impl();
}
inline bool has_block_erfc() noexcept {
  return dispatch_op<BlockUnaryFn>(Op::block_erfc) != nullptr;
}
inline bool has_block_erfc_slope() noexcept {
  return dispatch_op<BlockUnaryFn>(Op::block_erfc_slope) != nullptr;
}
inline int target_lanes() noexcept { return detail::target_lanes_impl(); }
inline bool target_has_fma() noexcept { return detail::target_has_fma_impl(); }

#else

inline constexpr const Kernels* kernels() noexcept { return nullptr; }
inline constexpr uint64_t dispatch_epoch() noexcept { return 0; }
template <class Fn>
inline constexpr Fn dispatch_op(Op) noexcept {
  return nullptr;
}
inline constexpr bool available() noexcept { return false; }
inline constexpr bool dispatch_active() noexcept { return false; }
inline constexpr size_t compiled_count() noexcept { return 0; }
inline constexpr bool has_block_erfc() noexcept { return false; }
inline constexpr bool has_block_erfc_slope() noexcept { return false; }
inline constexpr int target_lanes() noexcept { return 0; }
inline constexpr bool target_has_fma() noexcept { return false; }

#endif  // STANLI_JIT_TIER1_DECL

}  // namespace jit_tier1
}  // namespace stanli

#endif  // STANLI_JIT_TIER1_HPP
