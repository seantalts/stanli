// Where a model's print() statements go.
//
// A Stan program's print() is the one thing the runtime emits that is
// neither a return value nor an exception, and a host embedding the
// runtime has to be able to catch it: redirect it into its own logging,
// interleave it with its own output, or drop it. Two paths produce it --
// StanLIR Message ops for the model block and the MIR interpreter for
// transformed data and interpreted generated quantities -- and they used
// to write to stdout independently, so there was nothing to redirect.
//
// Both now call emit_message. The default sink writes the line to stdout,
// which is what they did before, so nothing changes for a caller that
// installs nothing.
//
// The sink is process-global, which is what the hosts asking for it want
// (BridgeStan's bs_set_print_callback has the same scope) and what a
// kernel deep in a forward sweep can reach without threading a handle
// through every call. Installing and emitting are serialized, so a
// concurrent sampler's chains cannot interleave halves of two lines or
// call a sink that is being replaced.
#ifndef STANLI_MESSAGE_SINK_HPP
#define STANLI_MESSAGE_SINK_HPP

#include <atomic>
#include <cstddef>
#include <functional>
#include <mutex>
#include <string>

// Thread-safe message buffer used by thread-scoped message capture (C API
// stanli_message_queue). Owned by the calling scope; installed on the current
// thread via set_thread_message_queue() / ScopedThreadMessageQueue.
// Synchronous worker threads (multi-chain sampling, ParForTeam for reduce_sum
// and parallel loops, large-stack trampoline, LowerWorker) inherit the
// caller's pointer via ScopedThreadMessageQueue.
// Defined in the global namespace as struct stanli_message_queue so the C ABI
// and C++ runtime share one concrete type with no downcasting.
struct stanli_message_queue {
 public:
  stanli_message_queue() = default;
  stanli_message_queue(const stanli_message_queue&) = delete;
  stanli_message_queue& operator=(const stanli_message_queue&) = delete;

  void append(const std::string& text);
  std::string take();

 private:
  std::mutex mu_;
  std::string text_;
  std::atomic<bool> pending_{false};
};

namespace stanli {

using MessageQueue = ::stanli_message_queue;

// text is NOT null-terminated and carries no trailing newline: a sink
// writing to a stream adds one, a sink collecting lines does not have to
// strip one.
using MessageSink = std::function<void(const char* text, std::size_t len)>;

// Install a sink, or pass nullptr to restore the stdout default.
void set_message_sink(MessageSink sink);

// One print() line, from either path.
void emit_message(const std::string& text);

// Hold messages instead of writing them to stdout, for a host that prints
// them itself. The sampler emits from worker threads, which a host such as
// R or Python must not print from, so the host calls take_captured_messages
// on its own thread: each message comes back as its line plus a newline, in
// the order it was emitted. An installed sink still takes precedence.
void set_message_capture(bool on);
std::string take_captured_messages();

// Returns the queue installed on the current thread, or nullptr.
MessageQueue* current_thread_message_queue() noexcept;

// Installs q on the current thread and returns the previously installed queue.
// Pass nullptr to uninstall.
MessageQueue* set_thread_message_queue(MessageQueue* q) noexcept;

// Raw thread-local pointer swap without prev-link tracking, used by C++ RAII
// ScopedThreadMessageQueue (whose destructor unconditionally restores prev_).
MessageQueue* swap_thread_message_queue_raw(MessageQueue* q) noexcept;

// If q is currently installed on the current thread, restores the queue that
// was active immediately before q was installed on this thread (or nullptr).
void detach_thread_message_queue(MessageQueue* q) noexcept;

// RAII guard that installs q on the current thread and restores the previous
// queue on scope exit.
class ScopedThreadMessageQueue {
 public:
  explicit ScopedThreadMessageQueue(MessageQueue* q) noexcept
      : prev_(swap_thread_message_queue_raw(q)) {}
  ~ScopedThreadMessageQueue() { swap_thread_message_queue_raw(prev_); }
  ScopedThreadMessageQueue(const ScopedThreadMessageQueue&) = delete;
  ScopedThreadMessageQueue& operator=(const ScopedThreadMessageQueue&) = delete;

 private:
  MessageQueue* prev_;
};

// Install a sink for emit_diagnostic, or pass nullptr to restore the
// stderr default.
void set_diagnostic_sink(MessageSink sink);

// One operator-facing trace line: STANLI_DEBUG_* traces, the preparation
// profiler, and structured-loop diagnostics.
void emit_diagnostic(const std::string& text);

// emit_diagnostic with printf formatting, for trace lines built from
// numbers. fmt carries no trailing newline.
#if defined(__MINGW32__) && !defined(__clang__)
// MinGW GCC checks plain printf against msvcrt, which lacks %zu and %lld;
// libstdc++ routes vsnprintf to MinGW's C99 implementation.
__attribute__((format(gnu_printf, 1, 2)))
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 1, 2)))
#endif
void emit_diagnosticf(const char* fmt, ...);

}  // namespace stanli

#endif
