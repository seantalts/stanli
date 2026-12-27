// Shared internal helpers for per-epoch cached JIT micro-kernel env gating.
//
// Zero Stan Math / Eigen / Boost / stdio / thread_local dependencies
// (Windows Rtools45 / CRAN safe).
#ifndef STANLI_JIT_ENV_HPP
#define STANLI_JIT_ENV_HPP

#include <stanli/debug_switch.hpp>

#include <atomic>
#include <cctype>
#include <cstdint>

namespace stanli {
namespace jit_env {

// Canonical case-insensitive ASCII-trimmed env matcher against 4 literals.
inline bool env_matches_any(const char* v, const char* a, const char* b,
                            const char* c, const char* d) noexcept {
  if (!v) return false;
  auto is_space = [](unsigned char ch) noexcept {
    return std::isspace(ch) != 0;
  };
  while (*v && is_space(static_cast<unsigned char>(*v))) ++v;
  if (*v == '\0') return false;
  const char* end = v;
  while (*end) ++end;
  while (end > v && is_space(static_cast<unsigned char>(end[-1]))) --end;
  auto eq_ci = [v, end](const char* lit) noexcept {
    const char* p = v;
    while (p < end && *lit) {
      if (std::tolower(static_cast<unsigned char>(*p)) !=
          static_cast<unsigned char>(*lit))
        return false;
      ++p;
      ++lit;
    }
    return p == end && *lit == '\0';
  };
  return eq_ci(a) || eq_ci(b) || eq_ci(c) || eq_ci(d);
}

// Canonical boolean env parser: 1, true, yes or on (ASCII whitespace trimmed,
// case-insensitive); unset, empty, and anything else are false.
inline bool env_truthy_value(const char* v) noexcept {
  return env_matches_any(v, "1", "true", "yes", "on");
}

// Developer-switch read routed through debug_env() so shipped builds
// (STANLI_DEBUG_SWITCHES=OFF) ignore STANLI_DISABLE_JIT_* / STANLI_NO_JIT_* /
// STANLI_NO_JIT.
inline bool env_truthy(const char* name) noexcept {
  return env_truthy_value(debug_env(name));
}

// Cache the subsystem disable check per process epoch (1 relaxed load on the
// hot path; forked children observe a new epoch and re-read env vars
// automatically). Deliberately NOT gated on STANLI_DISABLE_JIT so the bytecode
// interpreter and model JIT share identical micro-kernels for bit-exact
// parity.
inline bool subsystem_disabled(std::atomic<uint64_t>& cache, uint64_t epoch,
                               const char* disable_var,
                               const char* no_var) noexcept {
  const uint64_t cached = cache.load(std::memory_order_relaxed);
  if ((cached >> 1) == epoch) [[likely]]
    return (cached & 1u) != 0;
  const bool disabled = env_truthy(disable_var) || env_truthy(no_var) ||
                        env_truthy("STANLI_NO_JIT");
  cache.store((epoch << 1) | static_cast<uint64_t>(disabled),
              std::memory_order_relaxed);
  return disabled;
}

}  // namespace jit_env
}  // namespace stanli

#endif  // STANLI_JIT_ENV_HPP
