#ifndef STANLI_THREADING_HPP
#define STANLI_THREADING_HPP

#include <cctype>
#include <cstdlib>

namespace stanli {

// Stan Math's autodiff stack is thread_local only in STAN_THREADS builds.
// Sharing it between workers otherwise corrupts their tapes.
inline bool thread_safe_build() {
#ifdef STAN_THREADS
  return true;
#else
  return false;
#endif
}

// Parses an R CMD check _R_CHECK_LIMIT_CORES_ value: active when non-null,
// non-empty, and not case-insensitively "false" or "0".
inline bool cran_limit_cores_value(const char* v) noexcept {
  if (v == nullptr || *v == '\0') return false;
  if (v[0] == '0' && v[1] == '\0') return false;
  const char* lit = "false";
  for (int i = 0; v[i] != '\0' || lit[i] != '\0'; ++i) {
    if (std::tolower(static_cast<unsigned char>(v[i])) !=
        static_cast<unsigned char>(lit[i]))
      return true;
  }
  return false;
}

// True when R CMD check's 2-core thread budget (_R_CHECK_LIMIT_CORES_) is on.
inline bool cran_limit_cores() noexcept {
  return cran_limit_cores_value(std::getenv("_R_CHECK_LIMIT_CORES_"));
}

}  // namespace stanli

#endif
