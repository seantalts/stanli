// The stop request that a long-running service polls for, without the model
// adapter that the services need: the C API includes only this, so it does
// not parse all of Stan Math (see service_model.hpp).
#ifndef STANLI_SERVICE_POLL_HPP
#define STANLI_SERVICE_POLL_HPP

#include <chrono>
#include <functional>

namespace stanli {
namespace detail {

// Thrown to abandon a run the caller asked to stop. Deliberately not a
// std::exception: the services catch those and turn them into error codes.
struct Interrupted {};

// Asks the host's poll at most every 100 ms; the first call asks at once, so
// a run that ends within one period still sees a stop that is already
// pending.
class ThrottledPoll {
 public:
  explicit ThrottledPoll(const std::function<bool()>* poll) : poll_(poll) {}
  bool stop_requested() {
    if (poll_ == nullptr || !*poll_) return false;
    const auto now = std::chrono::steady_clock::now();
    if (asked_ && now - last_ < std::chrono::milliseconds(100)) return false;
    asked_ = true;
    last_ = now;
    return (*poll_)();
  }
  // Throws Interrupted when the host asked to stop.
  void check() {
    if (stop_requested()) throw Interrupted{};
  }

 private:
  const std::function<bool()>* poll_;
  bool asked_ = false;
  std::chrono::steady_clock::time_point last_{};
};

}  // namespace detail
}  // namespace stanli

#endif  // STANLI_SERVICE_POLL_HPP
