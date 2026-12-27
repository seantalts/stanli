#ifndef STANLI_FUNCTION_REF_HPP
#define STANLI_FUNCTION_REF_HPP

#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>

namespace stanli {

// Lightweight non-owning reference to a synchronous callable.
// Stores two pointers with no heap allocation, vtable, or typeinfo overhead.
// Callers must ensure the referenced callable outlives this FunctionRef.
template <typename Signature>
class FunctionRef;

template <typename R, typename... Args>
class FunctionRef<R(Args...)> {
 public:
  FunctionRef() noexcept = default;
  FunctionRef(std::nullptr_t) noexcept {}

  template <
      typename F,
      std::enable_if_t<
          !std::is_same_v<std::decay_t<F>, FunctionRef> &&
              !std::is_same_v<std::decay_t<F>, std::nullptr_t> &&
              !std::is_pointer_v<std::decay_t<F>> &&
              std::is_invocable_r_v<R, std::remove_reference_t<F>&, Args...>,
          int> = 0>
  FunctionRef(F&& f) noexcept
      : obj_(const_cast<void*>(static_cast<const void*>(std::addressof(f)))),
        fn_(&invoke_obj<std::remove_reference_t<F>>) {}

  template <typename Fn,
            std::enable_if_t<std::is_function_v<Fn> &&
                                 std::is_invocable_r_v<R, Fn*, Args...>,
                             int> = 0>
  FunctionRef(Fn* f) noexcept
      : obj_(reinterpret_cast<void*>(f)), fn_(f ? &invoke_fn<Fn> : nullptr) {}

  explicit operator bool() const noexcept { return fn_ != nullptr; }
  bool operator==(std::nullptr_t) const noexcept { return fn_ == nullptr; }
  bool operator!=(std::nullptr_t) const noexcept { return fn_ != nullptr; }

  R operator()(Args... args) const {
    return fn_(obj_, std::forward<Args>(args)...);
  }

 private:
  template <typename F>
  static R invoke_obj(void* obj, Args... args) {
    F& f = *static_cast<F*>(obj);
    if constexpr (std::is_void_v<R>) {
      f(std::forward<Args>(args)...);
    } else {
      return f(std::forward<Args>(args)...);
    }
  }

  template <typename Fn>
  static R invoke_fn(void* obj, Args... args) {
    Fn* f = reinterpret_cast<Fn*>(obj);
    if constexpr (std::is_void_v<R>) {
      f(std::forward<Args>(args)...);
    } else {
      return f(std::forward<Args>(args)...);
    }
  }

  void* obj_ = nullptr;
  R (*fn_)(void*, Args...) = nullptr;
};

}  // namespace stanli

#endif
