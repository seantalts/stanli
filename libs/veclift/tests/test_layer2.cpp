// Standalone unit tests for veclift Layer 2 headers and BLAS/small_linalg:
//   - veclift/cache.hpp       (OwnedExecMem, EpochInitState, OnceCache)
//   - veclift/loop.hpp        (emit_for_simd, strided/hsum)
//   - veclift/math_tables.hpp (kExpTab, kLogTab sanity)
//   - veclift/math.hpp        (F64 & F64V emitters across W = 2, 4, 8)
//   - veclift/blas.hpp        (0-spill codegen across all targets + native ops)
#ifdef VECLIFT_TEST_BLAS
#include <veclift/blas.hpp>
#endif
#include <veclift/cache.hpp>
#include <veclift/codegen.hpp>
#include <veclift/exec.hpp>
#include <veclift/interp.hpp>
#include <veclift/ir.hpp>
#include <veclift/loop.hpp>
#include <veclift/math.hpp>
#include <veclift/math_tables.hpp>
#include <veclift/target.hpp>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if (defined(__APPLE__) || defined(__linux__)) && defined(VECLIFT_TEST_NATIVE)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                             \
  do {                                                                    \
    const double _a = (a), _b = (b), _t = (tol);                          \
    if (!(std::fabs(_a - _b) <= _t)) {                                    \
      std::fprintf(stderr, "FAIL %s:%d: |%.17g - %.17g| = %.3e > %.3e\n", \
                   __FILE__, __LINE__, _a, _b, std::fabs(_a - _b), _t);   \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

double ref_exp(double x) { return std::exp(x); }
double ref_log(double x) { return std::log(x); }
double ref_log1p(double x) { return std::log1p(x); }
double ref_expm1(double x) { return std::expm1(x); }

// ---------------------------------------------------------------------------
// 1. cache.hpp
// ---------------------------------------------------------------------------
void test_cache() {
  // EpochInitState RAII transitions.
  veclift::EpochInitState st;
  const uint64_t ep = veclift::fork_epoch();
  CHECK(st.peek(ep) == veclift::EpochInitState::kUninit);

  veclift::EpochInitState::Kind obs = veclift::EpochInitState::kReady;
  CHECK(st.try_begin(ep, obs));
  CHECK(obs == veclift::EpochInitState::kUninit);
  CHECK(st.peek(ep) == veclift::EpochInitState::kCompiling);
  {
    veclift::EpochInitState::Guard g(st, ep);
    g.abort();
  }
  CHECK(st.peek(ep) == veclift::EpochInitState::kUninit);

  CHECK(st.try_begin(ep, obs));
  {
    veclift::EpochInitState::Guard g(st, ep);
    g.commit();
  }
  CHECK(st.peek(ep) == veclift::EpochInitState::kReady);
  CHECK(!st.try_begin(ep, obs));
  CHECK(obs == veclift::EpochInitState::kReady);

  st.reset_for_test();
  CHECK(st.try_begin(ep, obs));
  {
    veclift::EpochInitState::Guard g(st, ep);
    g.fail();
  }
  CHECK(st.peek(ep) == veclift::EpochInitState::kFailed);

  // OnceCache single-build across threads (in-place builder).
  struct NonMovableEntry {
    int value = 0;
    veclift::OwnedExecMem mem;
    NonMovableEntry() = default;
    NonMovableEntry(const NonMovableEntry&) = delete;
    NonMovableEntry& operator=(const NonMovableEntry&) = delete;
  };
  veclift::OnceCache<NonMovableEntry> cache;
  CHECK(cache.get_fast() == nullptr);
  std::atomic<int> builds{0};
  std::vector<std::thread> threads;
  const NonMovableEntry* ptrs[8] = {};
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([&, i]() {
      ptrs[i] = cache.get_or_init([&](uint64_t, NonMovableEntry& e) -> bool {
        builds.fetch_add(1, std::memory_order_relaxed);
        e.value = 42;
        return true;
      });
    });
  }
  for (auto& t : threads) t.join();
  CHECK(builds.load() == 1);
  for (int i = 0; i < 8; ++i) {
    CHECK(ptrs[i] != nullptr);
    CHECK(ptrs[i] == ptrs[0]);
    CHECK(ptrs[i]->value == 42);
  }
  CHECK(cache.get_fast() == ptrs[0]);
  cache.reset();
  CHECK(cache.get_fast() == nullptr);

  // OnceCache failure / exception caching.
  veclift::OnceCache<int> fail_cache;
  int fail_builds = 0;
  CHECK(fail_cache.get_or_init([&](uint64_t) -> std::unique_ptr<int> {
    ++fail_builds;
    return nullptr;
  }) == nullptr);
  CHECK(fail_cache.failed_now());
  CHECK(fail_cache.get_or_init([&](uint64_t) -> std::unique_ptr<int> {
    ++fail_builds;
    return std::make_unique<int>(7);
  }) == nullptr);
  CHECK(fail_builds == 1);
  fail_cache.reset();

  CHECK(fail_cache.get_or_init([&](uint64_t) -> std::unique_ptr<int> {
    throw std::runtime_error("boom");
  }) == nullptr);
  CHECK(fail_cache.failed_now());
  fail_cache.reset();

  // OnceCache with unique_ptr builder.
  CHECK(*fail_cache.get_or_init(
            [](uint64_t) { return std::make_unique<int>(99); }) == 99);
  fail_cache.reset();

  // Default OnceCache (ReleaseOnExit = true) destroys entries in ~OnceCache().
  static int s_alive = 0;
  struct CountingEntry {
    int id = 0;
    explicit CountingEntry(int v) : id(v) { ++s_alive; }
    ~CountingEntry() { --s_alive; }
  };
  {
    veclift::OnceCache<CountingEntry> scoped;
    const CountingEntry* e = scoped.get_or_init(
        [](uint64_t) { return std::make_unique<CountingEntry>(123); });
    CHECK(e != nullptr && e->id == 123);
    CHECK(s_alive == 1);
  }
  CHECK(s_alive == 0);

#if (defined(__APPLE__) || defined(__linux__)) && defined(VECLIFT_TEST_NATIVE)
  // Fork safety: child sees stale epoch, builds its own OwnedExecMem, and runs
  // ~OnceCache() without unmapping parent's executable pages.
  {
    using Ret7Fn = int64_t (*)();
    struct ExecEntry {
      veclift::OwnedExecMem mem;
      Ret7Fn fn = nullptr;
    };
    auto build_ret7 = [](uint64_t, ExecEntry& e) -> bool {
      const auto target = veclift::Target::host();
      if (!veclift::host_can_run(target) || !veclift::install_supported())
        return false;
      veclift::Function fn;
      veclift::Builder b(fn, target.f64_lanes(),
                         veclift::Sig{veclift::Type::I64, {}, 0});
      b.ret(b.ci64(7));
      veclift::Code code;
      std::string err;
      if (!veclift::compile(fn, target, code, &err)) return false;
      if (!e.mem.install(code, &err)) return false;
      e.fn = e.mem.entry_as<Ret7Fn>();
      return true;
    };

    int child_status = -1;
    pid_t pid = -1;
    {
      veclift::OnceCache<ExecEntry> fork_cache;
      const ExecEntry* p = fork_cache.get_or_init(build_ret7);
      CHECK(p != nullptr && p->fn != nullptr && p->fn() == 7);
      std::fflush(nullptr);
      pid = ::fork();
      CHECK(pid >= 0);
      if (pid == 0) {
        bool ok = (fork_cache.get_fast() == nullptr);
        const ExecEntry* c = fork_cache.get_or_init(build_ret7);
        ok = ok && (c != nullptr) && (c != p) && (c->fn != nullptr) &&
             (c->fn() == 7);
        fork_cache.reset();
        ::_exit(ok ? 0 : 1);
      }
      if (pid > 0) {
        (void)::waitpid(pid, &child_status, 0);
        CHECK(WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
        CHECK(fork_cache.get_fast() == p);
        CHECK(p != nullptr && p->fn != nullptr && p->fn() == 7);
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 2. loop.hpp (W = 2, 4, 8 via interpreter + native host)
// ---------------------------------------------------------------------------
void test_loop() {
  for (int W : {2, 4, 8}) {
    veclift::Function fn;
    veclift::Builder b(fn, W,
                       veclift::Sig{veclift::Type::F64,
                                    {veclift::Type::I64, veclift::Type::I64,
                                     veclift::Type::I64},
                                    0b011});
    const auto px = b.arg(0);
    const auto py = b.arg(1);
    const auto n = b.arg(2);
    const auto z = b.splat(b.cf64(0.0));
    const auto tag = veclift::loop::may_alias_ro();
    veclift::loop::SimdLoopConfig cfg{W, /*unroll4=*/true, /*unroll2=*/true};
    auto out = veclift::loop::emit_for_simd(
        b, n, cfg, {veclift::Type::F64V}, {z},
        [&](veclift::Value i, int unroll,
            const std::vector<veclift::Value>& c) {
          veclift::Value acc = c[0];
          const veclift::Value off = b.shl(i, b.ci64(3));
          const veclift::Value xp = b.add(px, off);
          const veclift::Value yp = b.add(py, off);
          for (int u = 0; u < unroll; ++u) {
            const int32_t disp = u * W * 8;
            const auto xv = b.load(veclift::Type::F64V, xp, disp, tag);
            const auto yv = b.load(veclift::Type::F64V, yp, disp, tag);
            acc = b.add(acc, b.mul(xv, yv));
          }
          return std::vector<veclift::Value>{acc};
        },
        [&](veclift::Value i, const std::vector<veclift::Value>& c) {
          const auto xv = b.load_idx(veclift::Type::F64, px, i, 3, tag);
          const auto yv = b.load_idx(veclift::Type::F64, py, i, 3, tag);
          const auto acc =
              b.insert(c[0], b.add(b.extract(c[0], 0), b.mul(xv, yv)), 0);
          return std::vector<veclift::Value>{acc};
        });
    b.ret(veclift::loop::hsum_f64v(b, W, out[0]));

    std::string err;
    CHECK(veclift::verify(fn, &err));

    std::vector<double> x(73), y(73);
    double expected = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = 0.25 * static_cast<double>(i + 1);
      y[i] = 0.5 * static_cast<double>(73 - i);
      expected += x[i] * y[i];
    }
    for (int64_t len : {int64_t{0}, int64_t{1}, int64_t{7}, int64_t{15},
                        int64_t{31}, int64_t{37}, int64_t{73}}) {
      double ref = 0.0;
      for (int64_t i = 0; i < len; ++i) ref += x[i] * y[i];
      uint64_t args[3] = {
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x.data())),
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(y.data())),
          static_cast<uint64_t>(len)};
      uint64_t res = 0;
      CHECK(veclift::interp(fn, W, args, &res, &err));
      CHECK_NEAR(veclift::sem::f64(res), ref, 1e-11);
    }
    (void)expected;
  }

  // Test strided load/store + hmax_f64v via interpreter.
  {
    const int W = 4;
    veclift::Function fn;
    veclift::Builder b(fn, W,
                       veclift::Sig{veclift::Type::F64,
                                    {veclift::Type::I64, veclift::Type::I64,
                                     veclift::Type::I64},
                                    0b011});
    const auto tag = veclift::loop::may_alias_rw();
    const auto v =
        veclift::loop::load_strided_col(b, W, b.arg(0), b.arg(2), 1, tag);
    veclift::loop::store_strided_col(b, W, v, b.arg(1), b.arg(2), 0, tag);
    b.ret(veclift::loop::hmax_f64v(b, W, v));
    std::string err;
    CHECK(veclift::verify(fn, &err));
    double src[12] = {0, 1.5, 9, 0, 3.25, 9, 0, -2.0, 9, 0, 7.5, 9};
    double dst[12] = {};
    uint64_t args[3] = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)),
                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)),
                        static_cast<uint64_t>(3 * 8)};
    uint64_t res = 0;
    CHECK(veclift::interp(fn, W, args, &res, &err));
    CHECK_NEAR(veclift::sem::f64(res), 7.5, 0.0);
    CHECK_NEAR(dst[0], 1.5, 0.0);
    CHECK_NEAR(dst[3], 3.25, 0.0);
    CHECK_NEAR(dst[6], -2.0, 0.0);
    CHECK_NEAR(dst[9], 7.5, 0.0);
  }

  // Test hmax_f64v NaN propagation across every lane for W = 2, 4, 8.
  for (int W : {2, 4, 8}) {
    veclift::Function fn;
    veclift::Builder b(
        fn, W, veclift::Sig{veclift::Type::F64, {veclift::Type::I64}, 0b1});
    const auto v = b.load(veclift::Type::F64V, b.arg(0), 0);
    b.ret(veclift::loop::hmax_f64v(b, W, v));
    std::string err;
    CHECK(veclift::verify(fn, &err));

    std::vector<double> vals(static_cast<size_t>(W));
    // All finite, varying positions.
    for (int i = 0; i < W; ++i) vals[static_cast<size_t>(i)] = -5.0 + i * 2.0;
    uint64_t arg =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vals.data()));
    uint64_t res = 0;
    CHECK(veclift::interp(fn, W, &arg, &res, &err));
    CHECK_NEAR(veclift::sem::f64(res), -5.0 + (W - 1) * 2.0, 0.0);

    // All negative.
    for (int i = 0; i < W; ++i) vals[static_cast<size_t>(i)] = -10.0 - i;
    CHECK(veclift::interp(fn, W, &arg, &res, &err));
    CHECK_NEAR(veclift::sem::f64(res), -10.0, 0.0);

    // NaN in EVERY lane 0..W-1 must propagate NaN.
    for (int nan_lane = 0; nan_lane < W; ++nan_lane) {
      for (int i = 0; i < W; ++i) {
        vals[static_cast<size_t>(i)] = 1.0 + i;
      }
      vals[static_cast<size_t>(nan_lane)] =
          std::numeric_limits<double>::quiet_NaN();
      CHECK(veclift::interp(fn, W, &arg, &res, &err));
      CHECK(std::isnan(veclift::sem::f64(res)));
    }
  }
}

// ---------------------------------------------------------------------------
// 3. math_tables.hpp & math.hpp (scalar + vector W = 2, 4, 8)
// ---------------------------------------------------------------------------
void test_math() {
  CHECK(veclift::math_tables::kExpTab[0].sbits == 0x3ff0000000000000ULL);
  CHECK(veclift::math_tables::kExpTab[0].tail == 0.0);
  CHECK(veclift::math_tables::kLogTab[0].inv_c > 0.99 &&
        veclift::math_tables::kLogTab[0].inv_c < 1.0);

  auto run_scalar = [](auto emit_fn, double x) -> double {
    veclift::Function fn;
    veclift::Builder b(
        fn, 2, veclift::Sig{veclift::Type::F64, {veclift::Type::F64}, 0});
    auto me = veclift::math::MathEmitter::scalar(b, /*fma=*/false);
    b.ret(emit_fn(me, b.arg(0)));
    std::string err;
    CHECK(veclift::verify(fn, &err));
    veclift::InterpOptions opt;
    opt.thunks.push_back(
        {(const void*)&ref_exp, &veclift::thunk_for<&ref_exp>});
    opt.thunks.push_back(
        {(const void*)&ref_log, &veclift::thunk_for<&ref_log>});
    opt.thunks.push_back(
        {(const void*)&ref_log1p, &veclift::thunk_for<&ref_log1p>});
    opt.thunks.push_back(
        {(const void*)&ref_expm1, &veclift::thunk_for<&ref_expm1>});
    uint64_t arg = veclift::sem::bits(x);
    uint64_t res = 0;
    CHECK(veclift::interp(fn, 2, &arg, &res, &err, opt));
    return veclift::sem::f64(res);
  };

  for (double x : {-3.5, -0.5, -1e-4, 0.0, 1e-4, 0.5, 2.3, 10.0}) {
    CHECK_NEAR(run_scalar(
                   [](auto& me, auto v) {
                     return me.exp_scalar(v, (const void*)&ref_exp);
                   },
                   x),
               std::exp(x), 1e-12 * (1.0 + std::exp(x)));
    CHECK_NEAR(run_scalar([](auto& me, auto v) { return me.exp_normal(v); }, x),
               std::exp(x), 1e-12 * (1.0 + std::exp(x)));
    CHECK_NEAR(run_scalar(
                   [](auto& me, auto v) {
                     return me.expm1_scalar(v, (const void*)&ref_expm1);
                   },
                   x),
               std::expm1(x), 1e-12 * (1.0 + std::fabs(std::expm1(x))));
    CHECK_NEAR(
        run_scalar([](auto& me, auto v) { return me.inv_logit_lane(v); }, x),
        1.0 / (1.0 + std::exp(-x)), 1e-12);
    CHECK_NEAR(
        run_scalar([](auto& me, auto v) { return me.log1p_exp_lane(v); }, x),
        std::log1p(std::exp(x)), 1e-12 * (1.0 + std::fabs(x)));
    CHECK_NEAR(run_scalar([](auto& me, auto v) { return me.erfc(v); }, x),
               std::erfc(x), 1e-12);
  }
  for (double x : {0.01, 0.25, 0.99, 1.0, 1.01, 2.5, 50.0}) {
    CHECK_NEAR(run_scalar(
                   [](auto& me, auto v) {
                     return me.log_scalar(v, (const void*)&ref_log);
                   },
                   x),
               std::log(x), 1e-12 * (1.0 + std::fabs(std::log(x))));
    CHECK_NEAR(run_scalar(
                   [](auto& me, auto v) {
                     return me.log1p_scalar(v, (const void*)&ref_log1p);
                   },
                   x),
               std::log1p(x), 1e-12 * (1.0 + std::fabs(std::log1p(x))));
  }
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.lgamma_small(v); }, 1.25),
      std::lgamma(1.25), 1e-12);
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.lgamma_mid(v); }, 4.75),
      std::lgamma(4.75), 1e-12);
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.lgamma_big(v); }, 12.5),
      std::lgamma(12.5), 1e-12);

  // Vector math across W = 2, 4, 8 via interpreter.
  for (int W : {2, 4, 8}) {
    veclift::Function fn;
    veclift::Builder b(fn, W,
                       veclift::Sig{veclift::Type::Void,
                                    {veclift::Type::I64, veclift::Type::I64},
                                    0b11});
    const auto xv = b.load(veclift::Type::F64V, b.arg(0), 0);
    auto me = veclift::math::MathEmitter::vec(b, W, /*fma=*/false);
    b.store(me.erfc(me.exp_tab(xv)), b.arg(1), 0);
    b.ret();
    std::string err;
    CHECK(veclift::verify(fn, &err));
    std::vector<double> in(W), out(W);
    for (int i = 0; i < W; ++i) in[i] = -1.0 + 0.3 * i;
    uint64_t args[2] = {
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(in.data())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out.data()))};
    CHECK(veclift::interp(fn, W, args, nullptr, &err));
    for (int i = 0; i < W; ++i) {
      CHECK_NEAR(out[i], std::erfc(std::exp(in[i])), 1e-12);
    }
  }
}

#ifdef VECLIFT_TEST_BLAS
// ---------------------------------------------------------------------------
// 4. blas.hpp (0-spill codegen on all targets + native execution)
// ---------------------------------------------------------------------------
void test_blas() {
  const char* targets[] = {
      "x64-avx512", "x64-avx512-win64", "x64-avx2", "x64-avx2-win64",
      "x64-sse41",  "x64-sse2",         "a64-neon",
  };
  for (const char* name : targets) {
    const auto info = veclift::blas::compile_info(name);
    CHECK(info.available);
    CHECK(info.spills_beta0 == 0);
    CHECK(info.spills_betagen == 0);
  }

#if defined(VECLIFT_TEST_NATIVE)
  CHECK(veclift::blas::active());
  CHECK(veclift::blas::small::active());

  // gemm with beta=0 and NaN guard
  {
    const int64_t m = 19, n = 13, k = 17;
    std::vector<double> a(m * k), b(k * n),
        c(m * n, std::numeric_limits<double>::quiet_NaN());
    for (int64_t i = 0; i < m * k; ++i) a[i] = std::sin(0.1 * i);
    for (int64_t i = 0; i < k * n; ++i) b[i] = std::cos(0.13 * i);
    CHECK(veclift::blas::gemm(false, false, m, n, k, 1.5, a.data(), m, b.data(),
                              k, 0.0, c.data(), m));
    for (int64_t j = 0; j < n; ++j) {
      for (int64_t i = 0; i < m; ++i) {
        double s = 0.0;
        for (int64_t p = 0; p < k; ++p) s += a[i + p * m] * b[p + j * k];
        CHECK_NEAR(c[i + j * m], 1.5 * s, 1e-12);
      }
    }
  }

  // small_linalg potrf_lower: n = 1..4 supported, n = 5..16 and strided return
  // -1.
  CHECK(veclift::blas::small::info().num_kernels == 41);
  for (int64_t n = 1; n <= 16; ++n) {
    std::vector<double> a(n * n, 0.0), l(n * n, 0.0);
    for (int64_t j = 0; j < n; ++j) {
      a[j + j * n] = static_cast<double>(n) + 1.0;
      for (int64_t i = j + 1; i < n; ++i) {
        const double v = 0.1 / static_cast<double>(i - j + 1);
        a[i + j * n] = v;
        a[j + i * n] = v;
      }
    }
    if (n <= 4) {
      CHECK(veclift::blas::small::potrf_lower(n, a.data(), n, l.data(), n) ==
            0);
      for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = j; i < n; ++i) {
          double s = 0.0;
          for (int64_t p = 0; p <= j; ++p) s += l[i + p * n] * l[j + p * n];
          CHECK_NEAR(s, a[i + j * n], 1e-11);
        }
      }
      CHECK(veclift::blas::small::potrf_lower(n, a.data(), n + 1, l.data(),
                                              n) == -1);
      CHECK(veclift::blas::small::potrf_lower(n, a.data(), n, l.data(),
                                              n + 1) == -1);
    } else {
      CHECK(veclift::blas::small::potrf_lower(n, a.data(), n, l.data(), n) ==
            -1);
    }
  }

  // trsm reciprocal overflow/subnormal guard:
  //   (0.9 * DBL_MAX) / 0.9 must return finite DBL_MAX (not +Inf/NaN), and
  //   (25 * denorm_min) / 10 must match exact IEEE division bit-for-bit.
  for (bool left : {true, false}) {
    for (bool lower : {true, false}) {
      for (bool trans : {true, false}) {
        for (int64_t other : {int64_t(1), int64_t(4), int64_t(8)}) {
          const int64_t n = 4;
          const int64_t br = left ? n : other;
          const int64_t bc = left ? other : n;
          std::vector<double> a(static_cast<size_t>(n * n), 0.0);
          for (int64_t i = 0; i < n; ++i) a[i + i * n] = 0.9;
          std::vector<double> b(static_cast<size_t>(br * bc), 0.9 * DBL_MAX);
          CHECK(veclift::blas::trsm(left, lower, trans, false, br, bc, 1.0,
                                    a.data(), n, b.data(), br));
          for (double v : b) {
            CHECK(std::isfinite(v));
            CHECK(v == DBL_MAX);
          }

          for (int64_t i = 0; i < n; ++i) a[i + i * n] = 10.0;
          const double num = 25.0 * std::numeric_limits<double>::denorm_min();
          const double want = num / 10.0;
          std::fill(b.begin(), b.end(), num);
          CHECK(veclift::blas::trsm(left, lower, trans, false, br, bc, 1.0,
                                    a.data(), n, b.data(), br));
          for (double v : b) {
            CHECK(std::memcmp(&v, &want, sizeof(double)) == 0);
          }
        }
      }
    }
  }
#endif
}
#endif  // VECLIFT_TEST_BLAS

void test_exec_slab() {
  std::string err;
  veclift::ExecMem mem;
  std::vector<size_t> offs{99};

  // Empty batch and nullptr rejection.
  CHECK(!veclift::install_batch(nullptr, 0, mem, offs, &err));
  CHECK(mem.mem == nullptr && offs.empty() && !err.empty());

  veclift::Code dummy;
  CHECK(!veclift::install_batch(&dummy, 0, mem, offs, &err));
  CHECK(mem.mem == nullptr && offs.empty());

  // Empty code rejection.
  dummy.target = veclift::Target::host();
  err.clear();
  CHECK(!veclift::install_batch(&dummy, 1, mem, offs, &err));
  CHECK(mem.mem == nullptr && offs.empty() && !err.empty());

  // Wasm target rejection.
  veclift::Code wasm_code;
  wasm_code.target.isa = veclift::Isa::Wasm;
  wasm_code.bytes = {0};
  err.clear();
  CHECK(!veclift::install_batch(&wasm_code, 1, mem, offs, &err));
  CHECK(mem.mem == nullptr && offs.empty() && !err.empty());

  // Invalid entry_align rejection (non-power-of-two and > 4096).
  veclift::Code bad_align;
  bad_align.target = veclift::Target::host();
  bad_align.bytes = {0};
  bad_align.entry_align = 96;
  err.clear();
  CHECK(!veclift::install_batch(&bad_align, 1, mem, offs, &err));
  CHECK(mem.mem == nullptr && offs.empty() && !err.empty());
  bad_align.entry_align = 8192;
  err.clear();
  CHECK(!veclift::install_batch(&bad_align, 1, mem, offs, &err));
  CHECK(mem.mem == nullptr && offs.empty() && !err.empty());

#if defined(VECLIFT_TEST_NATIVE)
  const auto target = veclift::Target::host();
  if (!veclift::host_can_run(target) || !veclift::install_supported()) return;

  // Build 4 heterogeneous functions with different loop_align settings.
  const int aligns[4] = {0, 64, 256, 32};
  std::vector<veclift::Code> codes(4);
  for (int i = 0; i < 4; ++i) {
    veclift::Function fn;
    veclift::Builder b(fn, target.f64_lanes(),
                       veclift::Sig{veclift::Type::I64, {}, 0});
    veclift::Value acc = b.ci64(100 * (i + 1));
    for (int k = 0; k <= i * 3; ++k) acc = b.add(acc, b.ci64(k + 1));
    b.ret(acc);
    veclift::CompileOptions opt;
    opt.loop_align = aligns[i];
    CHECK(veclift::compile(fn, target, codes[i], &err, opt));
    const uint16_t expected_align =
        static_cast<uint16_t>(aligns[i] > 64 ? aligns[i] : 64);
    CHECK(codes[i].entry_align == expected_align);
  }

  veclift::OwnedExecSlab slab;
  CHECK(slab.install(codes, &err));
  CHECK(slab.valid() && slab.current() && slab.count() == 4);
  // All 4 small functions must pack into a single OS page.
#if defined(__APPLE__) || defined(__linux__)
  const long ps = ::sysconf(_SC_PAGESIZE);
  const size_t page = ps > 0 ? static_cast<size_t>(ps) : 16384;
  CHECK(slab.get().len == page);
#endif
  using RetI64 = int64_t (*)();
  for (size_t i = 0; i < 4; ++i) {
    const size_t req = codes[i].entry_align < 64 ? 64 : codes[i].entry_align;
    CHECK((slab.offset(i) % req) == 0);
    if (i > 0) {
      CHECK(slab.offset(i) >= slab.offset(i - 1) + codes[i - 1].bytes.size());
    }
    const int64_t n = static_cast<int64_t>(i * 3 + 1);
    const int64_t want = 100 * static_cast<int64_t>(i + 1) + n * (n + 1) / 2;
    CHECK(slab.entry_as<RetI64>(i)() == want);
  }

  // Move semantics.
  veclift::OwnedExecSlab moved(std::move(slab));
  CHECK(!slab.valid() && slab.count() == 0);
  CHECK(moved.valid() && moved.count() == 4);
  CHECK(moved.entry_as<RetI64>(2)() == 328);

#if defined(__APPLE__) || defined(__linux__)
  // Fork safety: child sees stale epoch on parent's slab and installs its own.
  std::fflush(nullptr);
  const pid_t pid = ::fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    bool ok = moved.valid() && !moved.current();
    veclift::OwnedExecSlab child_slab;
    std::string cerr;
    ok = ok && child_slab.install(codes, &cerr) && child_slab.current() &&
         child_slab.entry_as<RetI64>(3)() == 455;
    moved.reset();       // must not unmap parent slab
    child_slab.reset();  // unmaps child slab
    ::_exit(ok ? 0 : 1);
  }
  if (pid > 0) {
    int status = -1;
    (void)::waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(moved.current() && moved.entry_as<RetI64>(3)() == 455);
  }
#endif
#endif
}

}  // namespace

int main() {
  test_cache();
  test_exec_slab();
  test_loop();
  test_math();
#ifdef VECLIFT_TEST_BLAS
  test_blas();
#endif
  if (g_failures != 0) {
    std::fprintf(stderr, "veclift_layer2: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("veclift_layer2: PASS\n");
  return 0;
}
