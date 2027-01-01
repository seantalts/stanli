// Cross-platform deterministic poisoning for per-eval scratch, tape, frame,
// adjoint, and output buffers. Compiles to zero instructions in shipped
// Release builds (STANLI_DEBUG_SWITCHES=OFF without ASan).
//
// Zero Stan Math / Eigen / Boost / stdio / thread_local dependencies
// (Windows Rtools45 / CRAN / WASM safe).
#ifndef STANLI_POISON_SCRATCH_HPP
#define STANLI_POISON_SCRATCH_HPP

#include <stanli/jit_env.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__SANITIZE_ADDRESS__)
#define STANLI_POISON_SCRATCH_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define STANLI_POISON_SCRATCH_ASAN 1
#endif
#endif

#if !defined(STANLI_NO_DEBUG_SWITCHES) || defined(STANLI_POISON_SCRATCH_ASAN)
#define STANLI_HAVE_POISON_SCRATCH 1
#endif

namespace stanli {

// Canonical quiet NaN as double (0x7ff8deadbeefcafe) and nonzero as
// int32/int64, so any uninitialized read propagates loudly in both floating-
// point and integer paths.
inline constexpr uint64_t kPoisonU64 = 0x7ff8deadbeefcafeULL;
inline constexpr unsigned char kPoisonByte = 0xCD;

#ifdef STANLI_HAVE_POISON_SCRATCH
namespace poison_detail {

inline bool read_env_enabled() noexcept {
  const char* v = std::getenv("STANLI_POISON_SCRATCH");
#ifdef STANLI_POISON_SCRATCH_ASAN
  // Enabled by default under ASan unless explicitly disabled.
  return !jit_env::env_matches_any(v, "0", "false", "no", "off");
#else
  // Opt-in under non-ASan STANLI_DEBUG_SWITCHES=ON builds.
  return jit_env::env_truthy_value(v);
#endif
}

}  // namespace poison_detail
#endif  // STANLI_HAVE_POISON_SCRATCH

inline bool poison_scratch_enabled() noexcept {
#ifdef STANLI_HAVE_POISON_SCRATCH
  static std::atomic<int> cached{-1};
  int v = cached.load(std::memory_order_relaxed);
  if (v < 0) {
    v = poison_detail::read_env_enabled() ? 1 : 0;
    cached.store(v, std::memory_order_relaxed);
  }
  return v != 0;
#else
  return false;
#endif
}

#ifdef STANLI_HAVE_POISON_SCRATCH
inline void poison_bytes_unchecked(void* ptr, size_t n_bytes) noexcept {
  if (ptr && n_bytes > 0) std::memset(ptr, kPoisonByte, n_bytes);
}
inline void poison_bytes(void* ptr, size_t n_bytes) noexcept {
  if (ptr && n_bytes > 0 && poison_scratch_enabled())
    std::memset(ptr, kPoisonByte, n_bytes);
}
inline void poison_u64_unchecked(void* ptr, size_t n) noexcept {
  if (!ptr || n == 0) return;
  auto* dst = static_cast<unsigned char*>(ptr);
  for (size_t i = 0; i < n; ++i)
    std::memcpy(dst + i * sizeof(uint64_t), &kPoisonU64, sizeof(uint64_t));
}
inline void poison_u64_if_enabled(void* ptr, size_t n) noexcept {
  if (ptr && n > 0 && poison_scratch_enabled()) poison_u64_unchecked(ptr, n);
}
inline void poison_double_unchecked(double& x) noexcept {
  std::memcpy(&x, &kPoisonU64, sizeof(double));
}
inline void poison_double(double& x) noexcept {
  if (poison_scratch_enabled()) std::memcpy(&x, &kPoisonU64, sizeof(double));
}
#else
inline void poison_bytes_unchecked(void*, size_t) noexcept {}
inline void poison_bytes(void*, size_t) noexcept {}
inline void poison_u64_unchecked(void*, size_t) noexcept {}
inline void poison_u64_if_enabled(void*, size_t) noexcept {}
inline void poison_double_unchecked(double&) noexcept {}
inline void poison_double(double&) noexcept {}
#endif

inline void poison_doubles_unchecked(double* ptr, size_t n) noexcept {
  poison_u64_unchecked(ptr, n);
}
inline void poison_doubles(double* ptr, size_t n) noexcept {
  poison_u64_if_enabled(ptr, n);
}
inline void poison_i64_unchecked(int64_t* ptr, size_t n) noexcept {
  poison_u64_unchecked(ptr, n);
}
inline void poison_i64(int64_t* ptr, size_t n) noexcept {
  poison_u64_if_enabled(ptr, n);
}

// True when [a, a + na) and [b, b + nb) overlap. Used to avoid poisoning an
// output buffer when a caller aliases it with an input buffer.
inline bool poison_ranges_overlap(const double* a, size_t na, const double* b,
                                  size_t nb) noexcept {
  if (!a || !b || na == 0 || nb == 0) return false;
  const uintptr_t sa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t ea = sa + na * sizeof(double);
  const uintptr_t sb = reinterpret_cast<uintptr_t>(b);
  const uintptr_t eb = sb + nb * sizeof(double);
  return sa < eb && sb < ea;
}

}  // namespace stanli

#endif  // STANLI_POISON_SCRATCH_HPP
