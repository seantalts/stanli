// The executor pool: one model, many threads.
//
// A sampler that runs chains concurrently evaluates one model handle from
// several threads at once. An Executor cannot be shared -- it owns the
// mutable value and adjoint arenas a sweep writes through -- so the pool
// hands each caller its own clone for the duration of one evaluation and
// takes it back afterwards.
//
// The failure this guards against is silent: two threads sharing one
// executor, or sharing stan-math's autodiff tape, produce numbers rather
// than crashes. So the test compares concurrent results against a
// sequential baseline BITWISE, and does it with enough threads and
// iterations to lose a race if there is one.
#include <stanli/compile.hpp>
#include <stanli/executor_pool.hpp>
#include <stan/math/rev/core/chainable_alloc.hpp>
#include <stan/math/rev/core/chainablestack.hpp>

#include <atomic>
#include <cstdio>
#include <new>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

struct CountingAlloc : stan::math::chainable_alloc {
  explicit CountingAlloc(int* count) : count_(count) {}
  ~CountingAlloc() override { ++*count_; }
  int* count_;
};

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// A point that depends on the index, so a mixed-up executor shows up as a
// wrong number rather than as the same number everywhere.
double point(int64_t i, int k) {
  return 0.1 + 0.05 * (double)(i % 7) + 0.01 * k;
}

}  // namespace

int main() {
  using namespace stanli;
  DataMap data = DataMap::from_json_file("tests/fixtures/eight_schools.json");
  CompiledModel cm = compile_model(slurp("tests/fixtures/es.mir"), data);
  Executor proto(std::move(cm.program));
  const int64_t n = proto.n_params();
  const int kIters = 64;

  // Sequential baseline: what every concurrent answer has to match.
  std::vector<double> want_lp(kIters);
  std::vector<std::vector<double>> want_g(kIters);
  {
    for (int k = 0; k < kIters; ++k) {
      for (int64_t i = 0; i < n; ++i) proto.params_data()[i] = point(i, k);
      want_g[(size_t)k].resize((size_t)n);
      want_lp[(size_t)k] = proto.gradient(want_g[(size_t)k].data());
    }
  }

  ExecutorPool pool(proto);
  const int kThreads = 8;
  std::vector<std::vector<double>> got_lp((size_t)kThreads);
  std::vector<std::vector<std::vector<double>>> got_g((size_t)kThreads);
  std::vector<int> tape_lifetime_ok(kThreads, 0);
  std::vector<std::thread> ts;
  for (int t = 0; t < kThreads; ++t) {
    got_lp[(size_t)t].resize((size_t)kIters);
    got_g[(size_t)t].resize((size_t)kIters);
    ts.emplace_back([&, t] {
      auto* initial_tape = stan::math::ChainableStack::instance_;
      int destructor_calls = 0;
      {
        ExecutorPool scope_pool(proto);
        auto first =
            std::make_unique<ExecutorPool::Lease>(scope_pool.acquire());
        auto second = scope_pool.acquire();
        auto moved = std::move(second);
        new CountingAlloc(&destructor_calls);
        auto* tape = stan::math::ChainableStack::instance_;
        first.reset();
        tape_lifetime_ok[t] = tape &&
                              stan::math::ChainableStack::instance_ == tape &&
                              destructor_calls == 0;
      }
      tape_lifetime_ok[t] &=
          stan::math::ChainableStack::instance_ == initial_tape &&
          destructor_calls == 1;
      for (int k = 0; k < kIters; ++k) {
        auto lease = pool.acquire();
        for (int64_t i = 0; i < n; ++i) lease->params_data()[i] = point(i, k);
        got_g[(size_t)t][(size_t)k].resize((size_t)n);
        got_lp[(size_t)t][(size_t)k] =
            lease->gradient(got_g[(size_t)t][(size_t)k].data());
      }
      tape_lifetime_ok[t] &=
          stan::math::ChainableStack::instance_ == initial_tape;
    });
  }
  for (auto& th : ts) th.join();

  for (int t = 0; t < kThreads; ++t) {
    if (!tape_lifetime_ok[t]) {
      ++failures;
      std::printf(
          "FAIL thread %d: autodiff tape outlived or died before its leases\n",
          t);
    }
  }

  for (int t = 0; t < kThreads; ++t)
    for (int k = 0; k < kIters; ++k) {
      if (got_lp[(size_t)t][(size_t)k] != want_lp[(size_t)k]) {
        ++failures;
        std::printf("FAIL thread %d iter %d: lp %.17g want %.17g\n", t, k,
                    got_lp[(size_t)t][(size_t)k], want_lp[(size_t)k]);
        break;
      }
      if (got_g[(size_t)t][(size_t)k] != want_g[(size_t)k]) {
        ++failures;
        std::printf("FAIL thread %d iter %d: gradient differs\n", t, k);
        break;
      }
    }

  // The pool reuses what it is given back rather than cloning per call:
  // eight threads that have all finished leave at most eight clones, and
  // another pass on this thread allocates none.
  const size_t after_threads = pool.size();
  for (int k = 0; k < 3; ++k) {
    auto lease = pool.acquire();
  }
  if (pool.size() != after_threads) {
    ++failures;
    std::printf("FAIL sequential leases cloned (%zu -> %zu)\n", after_threads,
                pool.size());
  }
  if (after_threads > (size_t)kThreads) {
    ++failures;
    std::printf("FAIL pool grew past the number of concurrent callers: %zu\n",
                after_threads);
  }

  // Overlapping leases on one thread are different executors, and the
  // second pass finds both again.
  {
    ExecutorPool nested(proto);
    for (int pass = 0; pass < 3; ++pass) {
      auto a = nested.acquire();
      auto b = nested.acquire();
      auto c = nested.acquire();
      if (&*a == &*b || &*b == &*c || &*a == &*c) {
        ++failures;
        std::printf("FAIL nested leases share an executor\n");
      }
      if (nested.size() != 3) {
        ++failures;
        std::printf("FAIL pass %d: %zu executors for 3 nested leases\n", pass,
                    nested.size());
      }
    }
  }

  // A thread that exits leaves its executor for the next caller instead of
  // pinning it.
  {
    ExecutorPool churn(proto);
    for (int i = 0; i < 24; ++i) {
      std::thread([&] { auto lease = churn.acquire(); }).join();
    }
    if (churn.size() != 1) {
      ++failures;
      std::printf("FAIL 24 short-lived threads left %zu executors\n",
                  churn.size());
    }
  }

  // A pool constructed where a dead one stood must not inherit its entry
  // from this thread's cache.
  {
    alignas(ExecutorPool) unsigned char buf[sizeof(ExecutorPool)];
    uint64_t prev_gen = 0;
    for (int round = 0; round < 4; ++round) {
      auto* p = new (buf) ExecutorPool(proto);
      if (p->generation() == prev_gen) {
        ++failures;
        std::printf("FAIL round %d: generation reused\n", round);
      }
      prev_gen = p->generation();
      if (p->size() != 0) {
        ++failures;
        std::printf("FAIL round %d: new pool starts with %zu executors\n",
                    round, p->size());
      }
      {
        auto lease = p->acquire();
        for (int64_t i = 0; i < n; ++i) lease->params_data()[i] = point(i, 3);
        std::vector<double> g((size_t)n);
        if (lease->gradient(g.data()) != want_lp[3] || g != want_g[3]) {
          ++failures;
          std::printf("FAIL round %d: wrong answer from a recycled address\n",
                      round);
        }
      }
      if (p->size() != 1) {
        ++failures;
        std::printf("FAIL round %d: %zu executors after one lease\n", round,
                    p->size());
      }
      p->~ExecutorPool();
    }
  }

  // A thread with no autodiff stack has one only while it holds a lease,
  // across two pools and leases released in either order.
  for (int order = 0; order < 2; ++order) {
    ExecutorPool other(proto);
    int good = 0;
    std::thread([&] {
      using stan::math::ChainableStack;
      bool ok = ChainableStack::instance_ == nullptr;
      auto a = std::make_unique<ExecutorPool::Lease>(pool.acquire());
      auto* stack = ChainableStack::instance_;
      ok &= stack != nullptr;
      auto b = std::make_unique<ExecutorPool::Lease>(other.acquire());
      auto c = std::make_unique<ExecutorPool::Lease>(pool.acquire());
      ok &= ChainableStack::instance_ == stack;
      std::unique_ptr<ExecutorPool::Lease>* seq[3] = {&a, &b, &c};
      if (order == 1) std::swap(seq[0], seq[2]);
      seq[0]->reset();
      seq[1]->reset();
      ok &= ChainableStack::instance_ == stack;
      seq[2]->reset();
      ok &= ChainableStack::instance_ == nullptr;
      good = ok;
    }).join();
    if (!good) {
      ++failures;
      std::printf("FAIL order %d: stackless thread's stack not scoped\n",
                  order);
    }
  }

  // The stack that a stackless thread borrows comes from the entry of the
  // pool it leased from first. That pool can be destroyed while a lease of
  // another pool still uses the stack: the stack must stay alive until the
  // last lease ends, and freeing the pool must not leave anything that the
  // surviving lease touches later. Under ASan the old layout failed here
  // with a heap-use-after-free.
  {
    int good = 0;
    std::thread([&] {
      using stan::math::ChainableStack;
      bool ok = ChainableStack::instance_ == nullptr;
      int destructor_calls = 0;
      auto p1 = std::make_unique<ExecutorPool>(proto);
      auto p2 = std::make_unique<ExecutorPool>(proto);
      auto a = std::make_unique<ExecutorPool::Lease>(p1->acquire());
      auto* stack = ChainableStack::instance_;
      auto b = std::make_unique<ExecutorPool::Lease>(p2->acquire());
      a.reset();
      p1.reset();
      ok &= stack != nullptr && ChainableStack::instance_ == stack;
      new CountingAlloc(&destructor_calls);
      std::vector<double> g((size_t)n);
      for (int64_t i = 0; i < n; ++i) (*b)->params_data()[i] = point(i, 5);
      ok &= (*b)->gradient(g.data()) == want_lp[5] && g == want_g[5];
      b.reset();
      ok &= ChainableStack::instance_ == nullptr && destructor_calls == 1;
      {
        auto c = p2->acquire();
        for (int64_t i = 0; i < n; ++i) c->params_data()[i] = point(i, 6);
        ok &= c->gradient(g.data()) == want_lp[6] && g == want_g[6];
      }
      p2.reset();
      ok &= ChainableStack::instance_ == nullptr;
      good = ok;
    }).join();
    if (!good) {
      ++failures;
      std::printf("FAIL a lease outlived the pool that lent its stack\n");
    }
  }

  // The same with many threads at once and a shared pool. A thread that
  // leases the shared pool first borrows the stack of a shared entry, then
  // gives that entry back while the stack is still in use, so another
  // thread may take the entry before the stack comes back.
  {
    ExecutorPool shared(proto);
    std::atomic<int> bad{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 16; ++t) {
      workers.emplace_back([&, t] {
        std::vector<double> g((size_t)n);
        for (int it = 0; it < 100; ++it) {
          const int k = (it * 5 + t) % kIters;
          auto local = std::make_unique<ExecutorPool>(proto);
          const bool shared_first = (it + t) % 2 == 0;
          auto first = std::make_unique<ExecutorPool::Lease>(
              (shared_first ? shared : *local).acquire());
          auto second = std::make_unique<ExecutorPool::Lease>(
              (shared_first ? *local : shared).acquire());
          first.reset();
          if (!shared_first) local.reset();
          for (int64_t i = 0; i < n; ++i)
            (*second)->params_data()[i] = point(i, k);
          if ((*second)->gradient(g.data()) != want_lp[(size_t)k] ||
              g != want_g[(size_t)k])
            ++bad;
          second.reset();
          if (stan::math::ChainableStack::instance_ != nullptr) ++bad;
        }
      });
    }
    for (auto& w : workers) w.join();
    if (bad != 0) {
      ++failures;
      std::printf("FAIL pools destroyed under shared stacks: %d bad\n",
                  bad.load());
    }
  }

  // Many threads, leases on two pools at once, every answer checked.
  {
    ExecutorPool p2(proto);
    std::atomic<int> bad{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 16; ++t) {
      workers.emplace_back([&, t] {
        std::vector<double> g((size_t)n), g2((size_t)n);
        for (int it = 0; it < 400; ++it) {
          const int k = (it * 7 + t) % kIters;
          auto a = pool.acquire();
          for (int64_t i = 0; i < n; ++i) a->params_data()[i] = point(i, k);
          double lp = a->gradient(g.data());
          {
            auto b = (it % 3 == 0 ? p2 : pool).acquire();
            const int k2 = (k + 1) % kIters;
            for (int64_t i = 0; i < n; ++i) b->params_data()[i] = point(i, k2);
            if (b->gradient(g2.data()) != want_lp[(size_t)k2] ||
                g2 != want_g[(size_t)k2])
              ++bad;
          }
          if (lp != want_lp[(size_t)k] || g != want_g[(size_t)k]) ++bad;
        }
      });
    }
    for (auto& w : workers) w.join();
    if (bad != 0) {
      ++failures;
      std::printf("FAIL stress: %d wrong answers\n", bad.load());
    }
  }

  if (failures == 0) std::printf("test_pool OK\n");
  return failures == 0 ? 0 : 1;
}
