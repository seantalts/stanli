// Shared exception barrier and error-buffer helpers for extern "C" entry
// points (capi.cpp and function.cpp).
#ifndef STANLI_CAPI_ERROR_HPP
#define STANLI_CAPI_ERROR_HPP

#include "service_poll.hpp"

#include <cstddef>
#include <cstring>
#include <exception>
#include <utility>

namespace stanli {
namespace capi_detail {

inline void put_err(char* err, size_t err_len, const char* what) noexcept {
  if (err == nullptr || err_len == 0) return;
  if (what == nullptr) what = "unexpected internal error";
  std::strncpy(err, what, err_len - 1);
  err[err_len - 1] = '\0';
}

inline void put_err_pair(char* err, size_t err_len, const char* prefix,
                         const char* suffix) noexcept {
  if (err == nullptr || err_len == 0) return;
  size_t pos = 0;
  const size_t cap = err_len - 1;
  if (prefix != nullptr) {
    for (; prefix[pos] != '\0' && pos < cap; ++pos) err[pos] = prefix[pos];
  }
  if (suffix != nullptr) {
    for (size_t i = 0; suffix[i] != '\0' && pos < cap; ++i, ++pos)
      err[pos] = suffix[i];
  }
  err[pos] = '\0';
}

// Exception barrier for extern "C" entry points. Catches detail::Interrupted
// (which does not derive from std::exception), std::exception, and anything
// else so no C++ exception can ever cross the C ABI.
template <typename R, typename Body>
R guarded_impl(char* err, size_t err_len, R fail_val, bool has_interrupt_flag,
               int* interrupted, Body&& body) noexcept {
  try {
    return body();
  } catch (const stanli::detail::Interrupted&) {
    if (has_interrupt_flag) {
      if (interrupted != nullptr) *interrupted = 1;
      return R{};
    }
    put_err(err, err_len, "interrupted");
    return fail_val;
  } catch (const std::exception& e) {
    put_err(err, err_len, e.what());
    return fail_val;
  } catch (...) {
    put_err(err, err_len, "unexpected internal error");
    return fail_val;
  }
}

template <typename R, typename Body>
R guarded(char* err, size_t err_len, R fail_val, Body&& body) noexcept {
  return guarded_impl(err, err_len, fail_val, false, nullptr,
                      std::forward<Body>(body));
}

template <typename R, typename Body>
R guarded_interruptible(char* err, size_t err_len, R fail_val, int* interrupted,
                        Body&& body) noexcept {
  return guarded_impl(err, err_len, fail_val, true, interrupted,
                      std::forward<Body>(body));
}

// Runs an extern "C" body under the shared exception barrier and invokes
// `on_exit()` unconditionally afterward without letting sink failures mask the
// original C-API outcome.
template <typename R, typename Body, typename OnExit>
R guarded_with_cleanup(char* err, size_t err_len, R fail_val, Body&& body,
                       OnExit&& on_exit) noexcept {
  const R rc = guarded(err, err_len, fail_val, std::forward<Body>(body));
  try {
    on_exit();
  } catch (...) {
  }
  return rc;
}

}  // namespace capi_detail
}  // namespace stanli

#endif  // STANLI_CAPI_ERROR_HPP
