// The reference interpreter: runs a Function lane by lane through
// semantics.hpp. It defines what every backend must compute.
#ifndef VECLIFT_INTERP_HPP
#define VECLIFT_INTERP_HPP

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "veclift/ir.hpp"
#include "veclift/semantics.hpp"

namespace veclift {

// A call target as the interpreter sees it: arguments and the result as
// 64-bit lane bits (an i32 sign-extended, an f64 as its bits).
using Thunk = uint64_t (*)(const uint64_t* args);

struct InterpOptions {
  // Maps each called function pointer to a thunk (see thunk_for).
  std::vector<std::pair<const void*, Thunk>> thunks;
  uint64_t max_steps = 0;  // 0: unlimited
  // Testing/verification aid: record per-byte alias classes and readonly /
  // written state, failing on alias-class conflicts, writes to readonly bytes,
  // or readonly loads of previously written bytes.
  bool check_mem_tags = false;
};

// Runs fn with W lanes (which must equal fn.lanes) on scalar arguments
// given as lane bits; *ret receives the result bits. False with err on a
// missing thunk, the step limit, or W != fn.lanes.
bool interp(const Function& fn, int W, const uint64_t* args, uint64_t* ret,
            std::string* err, const InterpOptions& opt = {});

namespace detail {
template <class T>
T from_bits(uint64_t b) {
  if constexpr (std::is_pointer<T>::value) {
    return (T)(uintptr_t)b;
  } else if constexpr (sizeof(T) == 8 && !std::is_integral<T>::value) {
    return sem::f64(b);
  } else {
    return (T)b;
  }
}
template <class T>
uint64_t to_bits(T v) {
  if constexpr (std::is_pointer<T>::value) {
    return (uint64_t)(uintptr_t)v;
  } else if constexpr (std::is_same<T, double>::value) {
    return sem::bits(v);
  } else if constexpr (sizeof(T) == 4) {
    return sem::i32((uint32_t)v);
  } else {
    return (uint64_t)v;
  }
}
template <auto F, class R, class... A, size_t... I>
uint64_t call_unpacked(const uint64_t* a, R (*)(A...),
                       std::index_sequence<I...>) {
  if constexpr (std::is_void<R>::value) {
    F(from_bits<A>(a[I])...);
    return 0;
  } else {
    return to_bits<R>(F(from_bits<A>(a[I])...));
  }
}
template <auto F, class R, class... A>
uint64_t thunk_impl(const uint64_t* a, R (*f)(A...)) {
  return call_unpacked<F>(a, f, std::index_sequence_for<A...>{});
}
}  // namespace detail

// A thunk for a C function of int32_t / int64_t / double / pointer
// arguments:
// opt.thunks.push_back({(const void*)&f, thunk_for<&f>});
template <auto F>
uint64_t thunk_for(const uint64_t* a) {
  return detail::thunk_impl<F>(a, F);
}

}  // namespace veclift

#endif
