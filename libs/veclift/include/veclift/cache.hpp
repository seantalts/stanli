// Optional Layer 2: fork-safe, lock-free process-once caching and RAII
// executable memory ownership for veclift consumers.
//
// Zero std::call_once, zero std::mutex, zero thread_local destructors, and
// zero syscalls on the hot path (keyed by veclift::epoch_now(), updated by
// the load-time fork handler in exec.cpp).
//
// A child process created by fork() observes a new epoch and immediately takes
// over initialization instead of spinning on a parent thread that no longer
// exists. Released mappings check ExecMem::epoch == fork_epoch() so a child
// never unmaps its parent's pages.
#ifndef VECLIFT_CACHE_HPP
#define VECLIFT_CACHE_HPP

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "veclift/exec.hpp"

namespace veclift {

// Move-only RAII owner for one veclift::ExecMem mapping.
class OwnedExecMem {
 public:
  OwnedExecMem() noexcept = default;
  explicit OwnedExecMem(ExecMem m) noexcept : mem_(m) {}
  OwnedExecMem(const OwnedExecMem&) = delete;
  OwnedExecMem& operator=(const OwnedExecMem&) = delete;
  OwnedExecMem(OwnedExecMem&& other) noexcept : mem_(other.release()) {}
  OwnedExecMem& operator=(OwnedExecMem&& other) noexcept {
    if (this != &other) {
      reset();
      mem_ = other.release();
    }
    return *this;
  }
  ~OwnedExecMem() noexcept { reset(); }

  bool install(const Code& code, std::string* err = nullptr) {
    reset();
    return veclift::install(code, mem_, err);
  }

  void reset() noexcept {
    if (mem_.mem != nullptr || mem_.unwind_table != nullptr) {
      veclift::release(mem_);
    }
  }

  ExecMem release() noexcept {
    ExecMem out = mem_;
    mem_ = ExecMem();
    return out;
  }

  const ExecMem& get() const noexcept { return mem_; }
  void* entry() const noexcept { return mem_.entry(); }
  bool valid() const noexcept { return mem_.mem != nullptr; }
  bool current() const noexcept { return veclift::current(mem_); }

  template <class F>
  F entry_as() const noexcept {
    return veclift::entry_as<F>(mem_);
  }

 private:
  ExecMem mem_{};
};

// Move-only RAII owner for a batch of compiled functions packed into one
// veclift::ExecMem slab.
class OwnedExecSlab {
 public:
  OwnedExecSlab() noexcept = default;
  OwnedExecSlab(const OwnedExecSlab&) = delete;
  OwnedExecSlab& operator=(const OwnedExecSlab&) = delete;
  OwnedExecSlab(OwnedExecSlab&& other) noexcept
      : mem_(other.mem_), offsets_(std::move(other.offsets_)) {
    other.mem_ = ExecMem();
  }
  OwnedExecSlab& operator=(OwnedExecSlab&& other) noexcept {
    if (this != &other) {
      reset();
      mem_ = other.mem_;
      offsets_ = std::move(other.offsets_);
      other.mem_ = ExecMem();
    }
    return *this;
  }
  ~OwnedExecSlab() noexcept { reset(); }

  bool install(const Code* codes, size_t n, std::string* err = nullptr) {
    reset();
    return veclift::install_batch(codes, n, mem_, offsets_, err);
  }
  bool install(const std::vector<Code>& codes, std::string* err = nullptr) {
    return install(codes.data(), codes.size(), err);
  }

  void reset() noexcept {
    if (mem_.mem != nullptr || mem_.unwind_table != nullptr) {
      veclift::release(mem_);
    }
    offsets_.clear();
  }

  const ExecMem& get() const noexcept { return mem_; }
  size_t count() const noexcept { return offsets_.size(); }
  size_t offset(size_t i) const noexcept { return offsets_[i]; }
  void* entry(size_t i) const noexcept {
    return static_cast<uint8_t*>(mem_.mem) + offsets_[i];
  }
  bool valid() const noexcept { return mem_.mem != nullptr; }
  bool current() const noexcept { return veclift::current(mem_); }

  template <class F>
  F entry_as(size_t i) const noexcept {
    return reinterpret_cast<F>(entry(i));
  }

 private:
  ExecMem mem_{};
  std::vector<size_t> offsets_;
};

// Fork-safe atomic initialization state machine encoded as (epoch << 2) | kind.
//   Uninit    (0): not yet claimed for this epoch
//   Compiling (1): one thread in this epoch is actively building
//   Ready     (2): published and ready for this epoch
//   Failed    (3): permanently failed for this epoch
//
// Threads observing Compiling in the same epoch yield until the owner commits
// or aborts; threads observing a stale epoch (after fork()) immediately take
// over via CAS.
class EpochInitState {
 public:
  enum Kind : uint64_t {
    kUninit = 0,
    kCompiling = 1,
    kReady = 2,
    kFailed = 3,
  };

  static constexpr uint64_t pack(uint64_t epoch, Kind kind) noexcept {
    return (epoch << 2) | (static_cast<uint64_t>(kind) & 3u);
  }
  static constexpr uint64_t state_epoch(uint64_t s) noexcept { return s >> 2; }
  static constexpr Kind state_kind(uint64_t s) noexcept {
    return static_cast<Kind>(s & 3u);
  }

  // Hot-path state query (relaxed/acquire load, zero syscalls).
  Kind peek(uint64_t epoch) const noexcept {
    const uint64_t s = state_.load(std::memory_order_acquire);
    if (state_epoch(s) != epoch) return kUninit;
    return state_kind(s);
  }

  // RAII guard for a thread that won try_begin(epoch). Unless commit() or
  // fail() is called, destruction resets the state back to kUninit (only if
  // this epoch still owns kCompiling).
  class Guard {
   public:
    Guard(EpochInitState& owner, uint64_t epoch) noexcept
        : owner_(&owner), epoch_(epoch) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    ~Guard() noexcept { finish(final_kind_); }

    void set_final(Kind k) noexcept { final_kind_ = k; }
    void commit() noexcept { final_kind_ = kReady; }
    void fail() noexcept { final_kind_ = kFailed; }
    void abort() noexcept { final_kind_ = kUninit; }
    uint64_t epoch() const noexcept { return epoch_; }

   private:
    void finish(Kind k) noexcept {
      if (!owner_) return;
      const uint64_t next = (k == kUninit) ? 0 : pack(epoch_, k);
      uint64_t expected = pack(epoch_, kCompiling);
      owner_->state_.compare_exchange_strong(
          expected, next, std::memory_order_release, std::memory_order_relaxed);
      owner_ = nullptr;
    }

    EpochInitState* owner_;
    uint64_t epoch_;
    Kind final_kind_ = kUninit;
  };

  // Attempts to transition into kCompiling for `epoch`. Returns true iff this
  // caller won ownership and must construct a Guard(state, epoch).
  bool try_begin(uint64_t epoch, Kind& observed) noexcept {
    uint64_t s = state_.load(std::memory_order_acquire);
    if (state_epoch(s) == epoch) {
      observed = state_kind(s);
      if (observed != kUninit) return false;
    } else {
      observed = kUninit;
    }
    return state_.compare_exchange_weak(s, pack(epoch, kCompiling),
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire);
  }

  void reset_for_test() noexcept { state_.store(0, std::memory_order_release); }

 private:
  std::atomic<uint64_t> state_{0};
};

// Fork-safe, lock-free process-once cache for a compiled kernel bundle.
//
// `Entry` may hold OwnedExecMem members and be non-copyable / non-movable.
// Published nodes are chained on an intrusive list. By default
// (ReleaseOnExit = true), ~OnceCache() releases all cached nodes and their
// OwnedExecMem mappings on process exit or DSO unload (veclift::release()
// checks ExecMem::epoch == fork_epoch(), so a forked child never unmaps its
// parent's pages). Pass ReleaseOnExit = false to keep nodes immortal if
// detached threads can outlive static destruction. Call reset() only when no
// caller can hold a returned pointer.
template <class Entry, bool ReleaseOnExit = true>
class OnceCache {
 public:
  constexpr OnceCache() noexcept = default;
  OnceCache(const OnceCache&) = delete;
  OnceCache& operator=(const OnceCache&) = delete;
  ~OnceCache() noexcept {
    if (ReleaseOnExit) reset();
  }

  // Hot-path lookup (zero syscalls). Returns nullptr if not yet initialized
  // or if initialization failed for the current epoch.
  const Entry* get_fast() const noexcept {
    const uint64_t now = epoch_now();
    if (state_.peek(now) != EpochInitState::kReady) return nullptr;
    const Node* n = active_.load(std::memory_order_acquire);
    if (n != nullptr && n->epoch == now) return n->value.get();
    return nullptr;
  }

  // Returns true if initialization already permanently failed for this epoch.
  bool failed_now() const noexcept {
    return state_.peek(epoch_now()) == EpochInitState::kFailed;
  }

  // Returns the process-once Entry for the current fork epoch, invoking
  // `build(epoch)` (returning std::unique_ptr<Entry>) or
  // `build(epoch, Entry&)` (returning bool) at most once per epoch. If `build`
  // returns nullptr/false or throws, marks this epoch Failed and returns
  // nullptr.
  template <class BuildFn>
  const Entry* get_or_init(BuildFn&& build) noexcept {
    const uint64_t fast_epoch = epoch_now();
    const EpochInitState::Kind fast_kind = state_.peek(fast_epoch);
    if (fast_kind == EpochInitState::kReady) {
      const Node* n = active_.load(std::memory_order_acquire);
      if (n != nullptr && n->epoch == fast_epoch) return n->value.get();
    } else if (fast_kind == EpochInitState::kFailed) {
      return nullptr;
    }
    return get_or_init_slow(std::forward<BuildFn>(build));
  }

  // Releases all cached nodes. Caller must guarantee no concurrent users.
  void reset() noexcept {
    active_.store(nullptr, std::memory_order_release);
    state_.reset_for_test();
    Node* cur = all_.exchange(nullptr, std::memory_order_acq_rel);
    while (cur != nullptr) {
      Node* prev = cur->prev;
      delete cur;
      cur = prev;
    }
  }

 private:
  struct Node {
    uint64_t epoch = 0;
    std::unique_ptr<Entry> value;
    Node* prev = nullptr;
    Node(uint64_t ep, std::unique_ptr<Entry> v)
        : epoch(ep), value(std::move(v)) {}
  };

  template <class BuildFn>
  const Entry* get_or_init_slow(BuildFn&& build) noexcept {
    for (;;) {
      const uint64_t epoch = fork_epoch();
      EpochInitState::Kind kind = EpochInitState::kUninit;
      if (!state_.try_begin(epoch, kind)) {
        if (kind == EpochInitState::kReady) {
          const Node* n = active_.load(std::memory_order_acquire);
          if (n != nullptr && n->epoch == epoch) return n->value.get();
          continue;
        }
        if (kind == EpochInitState::kFailed) return nullptr;
        if (kind == EpochInitState::kCompiling) {
          std::this_thread::yield();
        }
        continue;
      }

      EpochInitState::Guard guard(state_, epoch);
      try {
        std::unique_ptr<Node> node = make_node(epoch, build);
        if (!node) {
          guard.fail();
          return nullptr;
        }
        Node* raw = node.get();
        Node* head = all_.load(std::memory_order_acquire);
        do {
          raw->prev = head;
        } while (!all_.compare_exchange_weak(
            head, raw, std::memory_order_acq_rel, std::memory_order_acquire));
        node.release();
        active_.store(raw, std::memory_order_release);
        guard.commit();
        return raw->value.get();
      } catch (...) {
        guard.fail();
        return nullptr;
      }
    }
  }

  template <class BuildFn>
  static auto make_node(uint64_t epoch, BuildFn& build)
      -> std::unique_ptr<Node> {
    // Allow build(uint64_t epoch, Entry&) -> bool (works for non-movable
    // Entry types containing OwnedExecMem arrays) or build(uint64_t epoch) ->
    // std::unique_ptr<Entry>.
    return make_node_impl(epoch, build, 0);
  }

  template <class BuildFn>
  static auto make_node_impl(uint64_t epoch, BuildFn& build, int)
      -> decltype(build(epoch, std::declval<Entry&>()),
                  std::unique_ptr<Node>{}) {
    auto entry = std::make_unique<Entry>();
    if (!build(epoch, *entry)) return nullptr;
    return std::make_unique<Node>(epoch, std::move(entry));
  }

  template <class BuildFn>
  static auto make_node_impl(uint64_t epoch, BuildFn& build, long)
      -> std::unique_ptr<Node> {
    std::unique_ptr<Entry> entry = build(epoch);
    if (!entry) return nullptr;
    return std::make_unique<Node>(epoch, std::move(entry));
  }

  EpochInitState state_{};
  std::atomic<const Node*> active_{nullptr};
  std::atomic<Node*> all_{nullptr};
};

}  // namespace veclift

#endif
