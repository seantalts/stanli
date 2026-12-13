#include <stanli/message_sink.hpp>

#include <stanli/debug_switch.hpp>

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <utility>

namespace stanli {

namespace {

std::mutex& sink_mutex() {
  static std::mutex m;
  return m;
}

MessageSink& current_sink() {
  static MessageSink s;
  return s;
}

bool& capturing() {
  static bool on = false;
  return on;
}

std::string& captured() {
  static std::string text;
  return text;
}

std::atomic<bool>& captured_pending() {
  static std::atomic<bool> pending{false};
  return pending;
}

// Raw pointer (trivially destructible: zero thread_local destructor, safe on
// MinGW/Windows TLS). Callers ensure the pointed-to MessageQueue outlives any
// thread scope that installs it.
thread_local MessageQueue* t_message_queue = nullptr;

// Never destroyed: a JIT worker thread may print while the process exits.
std::mutex& diagnostic_mutex() {
  static std::mutex* m = new std::mutex();
  return *m;
}

MessageSink& current_diagnostic_sink() {
  static MessageSink* s = new MessageSink();
  return *s;
}

}  // namespace

void set_message_sink(MessageSink s) {
  std::lock_guard<std::mutex> lock(sink_mutex());
  current_sink() = std::move(s);
}

void MessageQueue::append(const std::string& text) {
  std::lock_guard<std::mutex> lock(mu_);
  text_.append(text);
  text_ += '\n';
  pending_.store(true, std::memory_order_release);
}

std::string MessageQueue::take() {
  if (!pending_.load(std::memory_order_acquire)) return {};
  std::lock_guard<std::mutex> lock(mu_);
  std::string out;
  out.swap(text_);
  pending_.store(false, std::memory_order_relaxed);
  return out;
}

MessageQueue* current_thread_message_queue() noexcept {
  return t_message_queue;
}

MessageQueue* set_thread_message_queue(MessageQueue* q) noexcept {
  MessageQueue* prev = t_message_queue;
  t_message_queue = q;
  return prev;
}

void emit_message(const std::string& text) {
  if (MessageQueue* q = t_message_queue) {
    q->append(text);
    return;
  }
  std::lock_guard<std::mutex> lock(sink_mutex());
  if (current_sink()) {
    current_sink()(text.data(), text.size());
    return;
  }
  if (capturing()) {
    captured().append(text);
    captured() += '\n';
    captured_pending().store(true, std::memory_order_release);
    return;
  }
#ifndef STANLI_NO_STDIO
  // The default, and what both paths did before there was a sink: the
  // line and its newline to stdout. One fwrite per call rather than two,
  // so a line cannot be split by another thread's output.
  std::string line = text;
  line += '\n';
  std::fwrite(line.data(), 1, line.size(), stdout);
#endif
}

void set_message_capture(bool on) {
  std::lock_guard<std::mutex> lock(sink_mutex());
  capturing() = on;
}

std::string take_captured_messages() {
  if (!captured_pending().load(std::memory_order_acquire)) return {};
  std::lock_guard<std::mutex> lock(sink_mutex());
  std::string out;
  out.swap(captured());
  captured_pending().store(false, std::memory_order_relaxed);
  return out;
}

void set_diagnostic_sink(MessageSink s) {
  std::lock_guard<std::mutex> lock(diagnostic_mutex());
  current_diagnostic_sink() = std::move(s);
}

void emit_diagnostic(const std::string& text) {
  std::lock_guard<std::mutex> lock(diagnostic_mutex());
  if (current_diagnostic_sink()) {
    current_diagnostic_sink()(text.data(), text.size());
    return;
  }
#ifndef STANLI_NO_STDIO
  std::string line = text;
  line += '\n';
  std::fwrite(line.data(), 1, line.size(), stderr);
#endif
}

void emit_diagnosticf(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  va_list again;
  va_copy(again, ap);
  const int n = std::vsnprintf(nullptr, 0, fmt, ap);
  va_end(ap);
  std::string text;
  if (n > 0) {
    text.resize(static_cast<std::size_t>(n) + 1);
    std::vsnprintf(&text[0], text.size(), fmt, again);
    text.resize(static_cast<std::size_t>(n));
  }
  va_end(again);
  emit_diagnostic(text);
}

void debug_switch_ignored(const char* name) {
  static std::atomic<bool> said{false};
  if (said.exchange(true)) return;
  emit_diagnostic(std::string("stanli: ") + name +
                  " is ignored: this build has no developer switches (CMake "
                  "option STANLI_DEBUG_SWITCHES=OFF)");
}

}  // namespace stanli
