#include <stanli/executor_pool.hpp>

#include "lent_stack.hpp"

#include <atomic>
#include <type_traits>

namespace stanli {

namespace {

constexpr size_t kSlots = 4;

std::atomic<uint64_t> next_generation{1};

using stan::math::ChainableStack;

}  // namespace

// The autodiff stack that an entry lends to a thread without one, for the
// span of that thread's leases. The thread may still be using it after it
// has given the entry back, and after the entry's pool is gone, so the
// stack is counted: the entry holds one reference and the thread that has
// it installed holds another. Whichever lets go last frees it. `lent` is
// set while a thread has it installed, so that no second thread installs
// the same stack.
struct ExecutorPool::Stack {
  LentStack lent_stack;
  std::atomic<int> refs{1};
  std::atomic<bool> lent{false};

  void unref() {
    if (refs.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this;
  }
};

struct ExecutorPool::Entry {
  alignas(128) std::atomic<bool> busy{true};
  std::unique_ptr<Executor> ex;
  // One reference, or null until a stackless thread first leases this entry.
  Stack* stack = nullptr;

  Entry() = default;
  Entry(const Entry&) = delete;
  Entry& operator=(const Entry&) = delete;
  ~Entry() {
    if (stack) stack->unref();
  }
};

struct ExecutorPool::Slot {
  uint64_t gen;
  Entry* entry;
  bool held;
};

struct ExecutorPool::Tls {
  Slot slots[kSlots];
  size_t next;
  // The stack installed on this thread, with this thread's reference, and
  // the number of leases sharing it. Only the stack is shared between those
  // leases: each gives its own entry back when it ends, so an entry's pool
  // can be destroyed while another pool's lease still uses the stack.
  Stack* stack;
  size_t stack_leases;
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
      // Held means a lease of this thread's own: leave it that entry.
      // Otherwise another thread took the entry, so move to this one.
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

  bool counted = false;
  if (t.stack) {
    ++t.stack_leases;
    counted = true;
  } else if (ChainableStack::instance_ == nullptr) {
    Stack* s = e->stack;
    // A stack still lent is installed on a thread that gave this entry back
    // before its last lease ended. Leave it to that thread and start a new
    // one here.
    if (s == nullptr || s->lent.exchange(true, std::memory_order_acquire)) {
      e->stack = nullptr;
      if (s) s->unref();
      try {
        s = new Stack;
      } catch (...) {
        if (slot) slot->held = false;
        e->busy.store(false, std::memory_order_release);
        throw;
      }
      s->lent.store(true, std::memory_order_relaxed);
      e->stack = s;
    }
    s->refs.fetch_add(1, std::memory_order_relaxed);
    ChainableStack::instance_ = &s->lent_stack.storage;
    t.stack = s;
    t.stack_leases = 1;
    counted = true;
  }
  return Lease(e->ex.get(), e, slot, counted);
}

ExecutorPool::Lease::Lease(Lease&& o) noexcept
    : ex_(o.ex_), entry_(o.entry_), slot_(o.slot_), counted_(o.counted_) {
  o.entry_ = nullptr;
}

// Must run on the thread that acquired the lease.
ExecutorPool::Lease::~Lease() {
  if (!entry_) return;
  Tls& t = tls();
  if (slot_) slot_->held = false;
  if (counted_ && --t.stack_leases == 0) {
    Stack* s = t.stack;
    t.stack = nullptr;
    ChainableStack::instance_ = nullptr;
    s->lent_stack.recover();
    // Before the entry goes back, so that the next lease of this entry
    // finds its stack free.
    s->lent.store(false, std::memory_order_release);
    s->unref();
  }
  entry_->busy.store(false, std::memory_order_release);
}

}  // namespace stanli
