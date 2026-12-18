#include <stanli/message_sink.hpp>

#include <stanli/debug_switch.hpp>

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>

void stanli_message_queue::append(const std::string& text) {
  std::lock_guard<std::mutex> lock(mu_);
  text_.append(text);
  text_ += '\n';
  pending_.store(true, std::memory_order_release);
}

std::string stanli_message_queue::take() {
  if (!pending_.load(std::memory_order_acquire)) return {};
  std::lock_guard<std::mutex> lock(mu_);
  std::string out;
  out.swap(text_);
  pending_.store(false, std::memory_order_relaxed);
  return out;
}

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

// The stack of queues to restore, one entry {installed, previous} per
// set_thread_message_queue that did not undo the one before it. The first
// kInlinePrev entries live in a fixed thread_local array, so the usual
// nesting depth needs no heap allocation. Deeper entries spill to a
// malloc'd array, which is freed once the stack is back within the inline
// part. Everything here is trivially destructible: no thread_local
// destructor runs (safe on MinGW/Windows TLS), and no state is shared
// across threads. Callers ensure the pointed-to MessageQueue outlives any
// thread scope that installs it.
struct PrevQueueEntry {
  MessageQueue* key;
  MessageQueue* val;
};
constexpr std::size_t kInlinePrev = 8;
thread_local MessageQueue* t_message_queue = nullptr;
thread_local PrevQueueEntry t_prev_inline[kInlinePrev];
thread_local PrevQueueEntry* t_prev_spill = nullptr;
thread_local std::size_t t_prev_spill_cap = 0;
thread_local std::size_t t_prev_depth = 0;

PrevQueueEntry& prev_at(std::size_t i) noexcept {
  return i < kInlinePrev ? t_prev_inline[i] : t_prev_spill[i - kInlinePrev];
}

// False, leaving the stack unchanged, when the spill array cannot grow.
bool prev_push(PrevQueueEntry e) noexcept {
  if (t_prev_depth >= kInlinePrev) {
    const std::size_t need = t_prev_depth - kInlinePrev + 1;
    if (need > t_prev_spill_cap) {
      const std::size_t cap = t_prev_spill_cap ? 2 * t_prev_spill_cap : 8;
      void* grown = std::realloc(t_prev_spill, cap * sizeof(PrevQueueEntry));
      if (grown == nullptr) return false;
      t_prev_spill = static_cast<PrevQueueEntry*>(grown);
      t_prev_spill_cap = cap;
    }
  }
  prev_at(t_prev_depth++) = e;
  return true;
}

void prev_shrink_to(std::size_t depth) noexcept {
  t_prev_depth = depth;
  if (depth <= kInlinePrev && t_prev_spill != nullptr) {
    std::free(t_prev_spill);
    t_prev_spill = nullptr;
    t_prev_spill_cap = 0;
  }
}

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

MessageQueue* current_thread_message_queue() noexcept {
  return t_message_queue;
}

MessageQueue* swap_thread_message_queue_raw(MessageQueue* q) noexcept {
  MessageQueue* prev = t_message_queue;
  t_message_queue = q;
  return prev;
}

MessageQueue* set_thread_message_queue(MessageQueue* q) noexcept {
  MessageQueue* prev = t_message_queue;
  if (q == prev) return prev;
  if (t_prev_depth > 0) {
    const PrevQueueEntry& top = prev_at(t_prev_depth - 1);
    if (top.key == prev && top.val == q) {
      prev_shrink_to(t_prev_depth - 1);
      t_message_queue = q;
      return prev;
    }
  }
  prev_push({q, prev});
  t_message_queue = q;
  return prev;
}

void detach_thread_message_queue(MessageQueue* q) noexcept {
  if (q == nullptr) return;
  if (t_message_queue == q) {
    MessageQueue* restore = nullptr;
    if (t_prev_depth > 0 && prev_at(t_prev_depth - 1).key == q) {
      restore = prev_at(t_prev_depth - 1).val;
      prev_shrink_to(t_prev_depth - 1);
    }
    t_message_queue = restore;
  }
  // Drop any stale entry referencing q, keeping the others in order, so a
  // freed pointer is never restored if a queue is freed out of order or
  // after a permanent uninstall.
  std::size_t kept = 0;
  for (std::size_t i = 0; i < t_prev_depth; ++i) {
    PrevQueueEntry e = prev_at(i);
    if (e.key == q || (e.key == nullptr && e.val == q)) continue;
    if (e.val == q) e.val = nullptr;
    prev_at(kept++) = e;
  }
  prev_shrink_to(kept);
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
