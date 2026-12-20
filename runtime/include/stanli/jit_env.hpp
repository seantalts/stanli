// Shared internal helpers for per-epoch cached JIT micro-kernel env gating.
//
// Zero Stan Math / Eigen / Boost / stdio / thread_local dependencies
// (Windows Rtools45 / CRAN safe).
#ifndef STANLI_JIT_ENV_HPP
#define STANLI_JIT_ENV_HPP

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>

namespace stanli {
namespace jit_env {

inline bool env_truthy(const char* name) noexcept {
  const char* v = std::getenv(name);
  if (!v || *v == '\0') return false;
  if (v[0] == '0' && v[1] == '\0') return false;
  auto eq_ci = [](const char* s, const char* lit) noexcept {
    while (*s && *lit) {
      if (std::tolower(static_cast<unsigned char>(*s)) !=
          std::tolower(static_cast<unsigned char>(*lit)))
        return false;
      ++s;
      ++lit;
    }
    return *s == '\0' && *lit == '\0';
  };
  return !eq_ci(v, "false") && !eq_ci(v, "off") && !eq_ci(v, "no");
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
