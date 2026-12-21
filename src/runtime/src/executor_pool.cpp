#include <stanli/executor_pool.hpp>

#include <atomic>
#include <type_traits>

namespace stanli {

namespace {

constexpr size_t kSlots = 4;

std::atomic<uint64_t> next_generation{1};

}  // namespace

struct ExecutorPool::Entry {
  alignas(128) std::atomic<bool> busy{true};
  std::unique_ptr<Executor> ex;

  Entry() = default;
  Entry(const Entry&) = delete;
  Entry& operator=(const Entry&) = delete;
};

struct ExecutorPool::Slot {
  uint64_t gen;
  Entry* entry;
  bool held;
};

struct ExecutorPool::Tls {
  Slot slots[kSlots];
  size_t next;
};

ExecutorPool::Tls& ExecutorPool::tls() {
  static_assert(
      std::is_trivially_destructible_v<Tls>,
      "MinGW/Windows DLL thread_local state must be trivially destructible");
  static thread_local Tls t;
  return t;
}

ExecutorPool::ExecutorPool(const Executor& proto)
    : gen_(next_generation.fetch_add(1, std::memory_order_relaxed)),
      proto_(&proto) {}
ExecutorPool::~ExecutorPool() = default;

ExecutorPool::Entry* ExecutorPool::acquire_slow() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& e : entries_) {
      if (!e->busy.load(std::memory_order_relaxed) &&
          !e->busy.exchange(true, std::memory_order_acquire))
        return e.get();
    }
  }
  auto e = std::make_unique<Entry>();
  e->ex = std::make_unique<Executor>(*proto_);
  Entry* raw = e.get();
  std::lock_guard<std::mutex> lock(mu_);
  entries_.push_back(std::move(e));
  return raw;
}

ExecutorPool::Lease ExecutorPool::acquire() {
  Tls& t = tls();
  Slot* hit = nullptr;
  for (Slot& s : t.slots) {
    if (s.gen == gen_) {
      hit = &s;
      break;
    }
  }

  Entry* e = nullptr;
  Slot* slot = nullptr;
  if (hit && !hit->held) {
    Entry* c = hit->entry;
    if (!c->busy.load(std::memory_order_relaxed) &&
        !c->busy.exchange(true, std::memory_order_acquire))
      e = c;
  }
  if (e) {
    slot = hit;
  } else {
    e = acquire_slow();
    if (hit) {
      if (!hit->held) {
        hit->entry = e;
        slot = hit;
      }
    } else {
      Slot* victim = nullptr;
      for (Slot& s : t.slots) {
        if (s.gen == 0) {
          victim = &s;
          break;
        }
      }
      for (size_t i = 0; !victim && i < kSlots; ++i) {
        Slot& s = t.slots[(t.next + i) % kSlots];
        if (!s.held) {
          victim = &s;
          t.next = (t.next + i + 1) % kSlots;
        }
      }
      if (victim) {
        *victim = Slot{gen_, e, false};
        slot = victim;
      }
    }
  }
  if (slot) slot->held = true;
  return Lease(e->ex.get(), e, slot);
}

ExecutorPool::Lease::Lease(Lease&& o) noexcept
    : ex_(o.ex_), entry_(o.entry_), slot_(o.slot_) {
  o.entry_ = nullptr;
}

ExecutorPool::Lease::~Lease() {
  if (!entry_) return;
  if (slot_) slot_->held = false;
  entry_->busy.store(false, std::memory_order_release);
}

}  // namespace stanli
