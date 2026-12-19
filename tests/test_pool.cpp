// The executor pool: one model, many threads.
//
// A sampler that runs chains concurrently evaluates one model handle from
// several threads at once. An Executor cannot be shared -- it owns the
// mutable value and adjoint arenas a sweep writes through -- so the pool
// hands each caller its own clone for the duration of one evaluation and
// takes it back afterwards.
//
// The test compares concurrent results against a sequential baseline BITWISE,
// with enough threads and iterations to lose a race if there is one.
#include <stanli/compile.hpp>
#include <stanli/executor_pool.hpp>

#include <atomic>
#include <cstdio>
#include <fstream>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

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
  std::vector<std::thread> ts;
  for (int t = 0; t < kThreads; ++t) {
    got_lp[(size_t)t].resize((size_t)kIters);
    got_g[(size_t)t].resize((size_t)kIters);
    ts.emplace_back([&, t] {
      for (int k = 0; k < kIters; ++k) {
        auto lease = pool.acquire();
        for (int64_t i = 0; i < n; ++i) lease->params_data()[i] = point(i, k);
        got_g[(size_t)t][(size_t)k].resize((size_t)n);
        got_lp[(size_t)t][(size_t)k] =
            lease->gradient(got_g[(size_t)t][(size_t)k].data());
      }
    });
  }
  for (auto& th : ts) th.join();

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

  // The pool reuses what it is given back rather than cloning per call.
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
