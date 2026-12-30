// Multi-threaded isolation test for dynamic containers (Phase 1, TSan gate):
// shares one immutable Module + AdResult across 1/2/8 workers, each with its
// own InterpRunner / DynStoragePool, synchronized via barriers, with distinct
// per-worker shapes, failure injection on one worker, and subsequent reuse.
#include "dyn_test_support.hpp"
#include <stanli/stanlir_jit_runner.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using namespace stanli::ir;
using stanli_dyn_test::EvidenceReporter;

class Barrier {
 public:
  explicit Barrier(size_t n) : total_(n), count_(n) {}
  void wait() {
    std::unique_lock<std::mutex> lk(mu_);
    const size_t gen = gen_;
    if (--count_ == 0) {
      ++gen_;
      count_ = total_;
      cv_.notify_all();
    } else {
      cv_.wait(lk, [&] { return gen_ != gen; });
    }
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  size_t total_;
  size_t count_;
  size_t gen_ = 0;
};

struct SharedModel {
  Module m;
  uint32_t fn = 0;
  AdResult ad;
  std::shared_ptr<const JitRunner> jit;

  explicit SharedModel(EvidenceReporter& rep) {
    Builder b(m);
    fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n_d = b.param(Type::scalar());
    const ValueId s = b.param(Type::scalar());
    const ValueId bad = b.param(Type::scalar());
    const ValueId n = b.cast(CastOp::ToI32, n_d);
    const ValueId d0 = b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill, s);
    b.if_else(
        b.cmp(CmpOp::Lt, bad, b.constant(0.0)),
        [&]() -> std::vector<ValueId> {
          b.reject("worker injected reject");
          return {};
        },
        [&]() -> std::vector<ValueId> { return {}; });
    const std::vector<ValueId> acc = b.for_loop(
        b.constant_i32(0), b.binary(BinaryOp::ISub, n, b.constant_i32(1)),
        {b.constant(0.0), d0}, [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId cur = b.dyn_load(c[1], {i});
          const ValueId nv = b.binary(BinaryOp::Mul, cur, s);
          const ValueId d1 = b.dyn_store(c[1], {i}, nv);
          return std::vector<ValueId>{
              b.binary(BinaryOp::Add, c[0], b.dyn_load(d1, {i})), d1};
        });
    b.target_add(acc[0]);
    ad = stanli_dyn_test::prepare_ad(rep, m, fn);
    if (jit_available()) {
      JitEntries je;
      if (ad.fwdbwd_fn != kNone) {
        je.fwd = ad.fwdbwd_fn;
      } else {
        je.fwd = ad.fwd_fn;
        je.bwd = ad.bwd_fn;
      }
      JitPolicy jp;
      jp.mode = JitMode::Force;
      jit = JitRunner::compile(m, je, jp, "dyn_threaded");
      rep.record_check(jit && jit->compiled() && jit->fallback().empty(),
                       "dyn_threaded jit compiled (fallback==0)");
    }
  }
};

void run_workers(EvidenceReporter& rep, const SharedModel& sm, size_t n_threads,
                 const std::string& case_id, bool use_jit = false) {
  rep.begin_case(case_id, use_jit ? "jit-mt" : "interp-mt");
  Barrier bar(n_threads);
  std::atomic<int> ok_checks{0};
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(n_threads);

  for (size_t tid = 0; tid < n_threads; ++tid) {
    threads.emplace_back([&, tid] {
      try {
        InterpRunner r(sm.m, sm.ad, sm.fn);
        if (use_jit && sm.jit) r.set_jit(sm.jit);
        bar.wait();

        const double n = static_cast<double>(3 + tid * 5);
        const double s = 1.5 + 0.25 * static_cast<double>(tid);
        const double x_ok[3] = {n, s, 1.0};
        double g[3] = {0.0, 0.0, 0.0};

        for (int it = 0; it < 20; ++it) {
          const double lp = r.gradient(x_ok, 1.0, g);
          if (std::fabs(lp - n * s * s) > 1e-10 ||
              std::fabs(g[1] - 2.0 * n * s) > 1e-10) {
            ++failures;
          } else {
            ok_checks += 2;
          }
        }
        bar.wait();

        if (tid == 0) {
          const double x_bad[3] = {n, s, -1.0};
          bool threw = false;
          try {
            (void)r.gradient(x_bad, 1.0, g);
          } catch (const std::exception&) {
            threw = true;
          }
          if (!threw)
            ++failures;
          else
            ++ok_checks;
        } else {
          const double n2 = static_cast<double>(1 + (tid % 4) * 7);
          const double s2 = -2.0 + 0.5 * static_cast<double>(tid);
          const double x2[3] = {n2, s2, 1.0};
          const double lp = r.gradient(x2, 1.0, g);
          if (std::fabs(lp - n2 * s2 * s2) > 1e-10 ||
              std::fabs(g[1] - 2.0 * n2 * s2) > 1e-10) {
            ++failures;
          } else {
            ok_checks += 2;
          }
        }
        bar.wait();

        const double x3[3] = {n + 4.0, s + 0.5, 1.0};
        const double lp3 = r.gradient(x3, 1.0, g);
        const double want_lp3 = (n + 4.0) * (s + 0.5) * (s + 0.5);
        const double want_gs3 = 2.0 * (n + 4.0) * (s + 0.5);
        if (std::fabs(lp3 - want_lp3) > 1e-10 ||
            std::fabs(g[1] - want_gs3) > 1e-10) {
          ++failures;
        } else {
          ok_checks += 2;
        }
      } catch (const std::exception& e) {
        std::fprintf(stderr, "worker %zu exception: %s\n", tid, e.what());
        ++failures;
      }
    });
  }
  for (auto& t : threads) t.join();
  rep.record_check(failures.load() == 0, case_id,
                   "failures=" + std::to_string(failures.load()));
  rep.record_check(ok_checks.load() > 0, case_id + " nonzero checks");
  rep.end_case();
}

}  // namespace

int main() {
  EvidenceReporter rep;
  rep.begin_case("p1.threaded.compile", "interp-mt");
  SharedModel sm(rep);
  rep.end_case();
  run_workers(rep, sm, 1, "p1.threaded.1w");
  run_workers(rep, sm, 2, "p1.threaded.2w");
  run_workers(rep, sm, 8, "p1.threaded.8w");
  if (sm.jit && sm.jit->compiled()) {
    run_workers(rep, sm, 1, "p2.threaded.jit.1w", true);
    run_workers(rep, sm, 2, "p2.threaded.jit.2w", true);
    run_workers(rep, sm, 8, "p2.threaded.jit.8w", true);
  }
  const bool io_ok = rep.write_jsonl_if_requested();
  if (rep.total_failures() == 0 && io_ok) {
    std::printf("test_dyn_threaded: ALL PASSED\n");
    return 0;
  }
  std::fprintf(stderr, "test_dyn_threaded: %d FAILED\n", rep.total_failures());
  return 1;
}
