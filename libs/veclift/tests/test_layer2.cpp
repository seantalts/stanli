// Standalone unit tests for veclift Layer 2 headers and BLAS/small_linalg:
//   - veclift/cache.hpp       (OwnedExecMem, EpochInitState, OnceCache)
//   - veclift/loop.hpp        (load_strided_col, store_strided_col)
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
// 2. loop.hpp (strided load/store for W = 2, 4, 8 via interpreter)
// ---------------------------------------------------------------------------
void test_loop() {
  for (int W : {2, 4, 8}) {
    veclift::Function fn;
    veclift::Builder b(fn, W,
                       veclift::Sig{veclift::Type::Void,
                                    {veclift::Type::I64, veclift::Type::I64,
                                     veclift::Type::I64},
                                    0b011});
    const veclift::MemTag tag{0, /*readonly=*/false, /*movable=*/false};
    const auto v =
        veclift::loop::load_strided_col(b, W, b.arg(0), b.arg(2), 1, tag);
    veclift::loop::store_strided_col(b, W, v, b.arg(1), b.arg(2), 0, tag);
    b.ret();
    std::string err;
    CHECK(veclift::verify(fn, &err));

    std::vector<double> src(static_cast<size_t>(W * 3), 0.0);
    std::vector<double> dst(static_cast<size_t>(W * 3), -99.0);
    for (int r = 0; r < W; ++r) {
      src[static_cast<size_t>(r * 3 + 1)] = 1.5 + 2.25 * r - (r == 2 ? 7.5 : 0);
      src[static_cast<size_t>(r * 3 + 2)] = 9.0;
    }
    uint64_t args[3] = {
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src.data())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst.data())),
        static_cast<uint64_t>(3 * 8)};
    CHECK(veclift::interp(fn, W, args, nullptr, &err));
    for (int r = 0; r < W; ++r) {
      CHECK_NEAR(dst[static_cast<size_t>(r * 3)],
                 src[static_cast<size_t>(r * 3 + 1)], 0.0);
      CHECK_NEAR(dst[static_cast<size_t>(r * 3 + 1)], -99.0, 0.0);
      CHECK_NEAR(dst[static_cast<size_t>(r * 3 + 2)], -99.0, 0.0);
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
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.lgamma_pos(v); }, 1.25),
      std::lgamma(1.25), 1e-12);
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.lgamma_pos(v); }, 4.75),
      std::lgamma(4.75), 1e-12);
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.lgamma_pos(v); }, 12.5),
      std::lgamma(12.5), 1e-12);
  // digamma (small, big, and branch-free pos selector).
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.digamma_small(v); }, 0.5),
      -1.9635100260214235, 1e-12);
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.digamma_small(v); }, 1.0),
      -0.5772156649015329, 1e-12);
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.digamma_big(v); }, 10.0),
      2.2517525890667211, 1e-12);
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.digamma_pos(v); }, 0.5),
      -1.9635100260214235, 1e-12);
  CHECK_NEAR(
      run_scalar([](auto& me, auto v) { return me.digamma_pos(v); }, 10.0),
      2.2517525890667211, 1e-12);

  // Scalar pow_fast: verifies value and ok flag for valid and out-of-domain.
  for (const auto& tc : {std::pair<double, double>{2.0, 3.5},
                         {0.25, -2.5},
                         {10.0, 0.3},
                         {1.0, 5.0},
                         {1.0, std::numeric_limits<double>::infinity()},
                         {1.0, std::numeric_limits<double>::quiet_NaN()}}) {
    veclift::Function fn;
    veclift::Builder b(fn, 1,
                       veclift::Sig{veclift::Type::F64,
                                    {veclift::Type::F64, veclift::Type::F64,
                                     veclift::Type::I64},
                                    0b100});
    auto me = veclift::math::MathEmitter::scalar(b, /*fma=*/false);
    veclift::Value ok;
    const auto y = me.pow_fast(b.arg(0), b.arg(1), ok);
    b.store(b.zext(ok), b.arg(2), 0);
    b.ret(y);
    std::string err;
    CHECK(veclift::verify(fn, &err));
    int64_t ok_val = -1;
    uint64_t a_bits = 0, b_bits = 0;
    std::memcpy(&a_bits, &tc.first, 8);
    std::memcpy(&b_bits, &tc.second, 8);
    uint64_t args[3] = {
        a_bits, b_bits,
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&ok_val))};
    uint64_t res_bits = 0;
    CHECK(veclift::interp(fn, 1, args, &res_bits, &err));
    double res = 0.0;
    std::memcpy(&res, &res_bits, 8);
    CHECK(ok_val == 1);
    const double want = std::pow(tc.first, tc.second);
    CHECK_NEAR(res, want, 1e-12 * (1.0 + std::fabs(want)));
  }
  {
    // Negative base and near-1 base (excluding exact 1.0) must clear ok.
    for (const auto& tc :
         {std::pair<double, double>{-2.0, 3.0}, {1.001, 5.0}, {2.0, 2000.0}}) {
      veclift::Function fn;
      veclift::Builder b(fn, 1,
                         veclift::Sig{veclift::Type::F64,
                                      {veclift::Type::F64, veclift::Type::F64,
                                       veclift::Type::I64},
                                      0b100});
      auto me = veclift::math::MathEmitter::scalar(b, /*fma=*/false);
      veclift::Value ok;
      const auto y = me.pow_fast(b.arg(0), b.arg(1), ok);
      b.store(b.zext(ok), b.arg(2), 0);
      b.ret(y);
      std::string err;
      CHECK(veclift::verify(fn, &err));
      int64_t ok_val = -1;
      uint64_t a_bits = 0, b_bits = 0;
      std::memcpy(&a_bits, &tc.first, 8);
      std::memcpy(&b_bits, &tc.second, 8);
      uint64_t args[3] = {
          a_bits, b_bits,
          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&ok_val))};
      uint64_t res_bits = 0;
      CHECK(veclift::interp(fn, 1, args, &res_bits, &err));
      CHECK(ok_val == 0);
    }
  }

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

    // Vector digamma_pos, lgamma_pos, and pow_fast.
    veclift::Function fn2;
    veclift::Builder b2(fn2, W,
                        veclift::Sig{veclift::Type::Void,
                                     {veclift::Type::I64, veclift::Type::I64,
                                      veclift::Type::I64, veclift::Type::I64,
                                      veclift::Type::I64},
                                     0b11111});
    const auto av = b2.load(veclift::Type::F64V, b2.arg(0), 0);
    const auto bv = b2.load(veclift::Type::F64V, b2.arg(1), 0);
    auto me2 = veclift::math::MathEmitter::vec(b2, W, /*fma=*/false);
    veclift::Value ok_v;
    const auto pv = me2.pow_fast(av, bv, ok_v);
    b2.store(me2.digamma_pos(av), b2.arg(2), 0);
    b2.store(pv, b2.arg(3), 0);
    b2.store(b2.zext(b2.all(ok_v)), b2.arg(4), 0);
    b2.ret();
    CHECK(veclift::verify(fn2, &err));
    std::vector<double> ain(W), bin(W), dg_out(W), pw_out(W);
    for (int i = 0; i < W; ++i) {
      ain[i] = 1.5 + 0.7 * i;
      bin[i] = 0.5 + 0.25 * i;
    }
    int64_t all_ok = 0;
    uint64_t args2[5] = {
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ain.data())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bin.data())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dg_out.data())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pw_out.data())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&all_ok))};
    CHECK(veclift::interp(fn2, W, args2, nullptr, &err));
    CHECK(all_ok == 1);
    for (int i = 0; i < W; ++i) {
      CHECK(std::isfinite(dg_out[i]));
      const double want_pw = std::pow(ain[i], bin[i]);
      CHECK_NEAR(pw_out[i], want_pw, 1e-12 * (1.0 + std::fabs(want_pw)));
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
  for (const char* name : {"x64-avx2", "x64-avx2-win64"}) {
    const auto info = veclift::blas::compile_info(name);
    CHECK(info.mr == 8 && info.nr == 6);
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
  CHECK(veclift::blas::small::info().num_kernels == 21);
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

  // gemv (trans=false/true, beta=0 NaN guard, alpha/beta scaling, aliasing)
  for (bool trans : {false, true}) {
    for (int64_t m : {1, 3, 17, 65}) {
      for (int64_t n : {1, 3, 4, 7, 19}) {
        const int64_t lda = m + 3;
        const int64_t xlen = trans ? m : n;
        const int64_t ylen = trans ? n : m;
        std::vector<double> a(static_cast<size_t>(lda * n), 0.0);
        std::vector<double> x(static_cast<size_t>(xlen));
        std::vector<double> y0(static_cast<size_t>(ylen));
        for (int64_t j = 0; j < n; ++j)
          for (int64_t i = 0; i < m; ++i)
            a[static_cast<size_t>(i + j * lda)] =
                std::sin(0.11 * (i + 1) * (j + 2));
        for (int64_t i = 0; i < xlen; ++i)
          x[static_cast<size_t>(i)] = std::cos(0.17 * i);
        for (int64_t i = 0; i < ylen; ++i)
          y0[static_cast<size_t>(i)] = std::sin(0.23 * i);

        for (double beta : {0.0, 1.0, -0.5}) {
          std::vector<double> y = y0;
          if (beta == 0.0)
            std::fill(y.begin(), y.end(),
                      std::numeric_limits<double>::quiet_NaN());
          CHECK(veclift::blas::gemv(trans, m, n, 1.25, a.data(), lda, x.data(),
                                    beta, y.data()));
          for (int64_t i = 0; i < ylen; ++i) {
            double s = 0.0;
            for (int64_t k = 0; k < xlen; ++k) {
              const double av = trans ? a[static_cast<size_t>(k + i * lda)]
                                      : a[static_cast<size_t>(i + k * lda)];
              s += av * x[static_cast<size_t>(k)];
            }
            const double ref =
                (beta == 0.0) ? (1.25 * s)
                              : (1.25 * s + beta * y0[static_cast<size_t>(i)]);
            CHECK_NEAR(y[static_cast<size_t>(i)], ref, 1e-11);
          }
        }
      }
    }
  }

  // ger (strided lda)
  {
    const int64_t m = 23, n = 11, lda = m + 4;
    std::vector<double> a0(static_cast<size_t>(lda * n), -1.0);
    std::vector<double> x(static_cast<size_t>(m)), y(static_cast<size_t>(n));
    for (int64_t i = 0; i < m; ++i) x[static_cast<size_t>(i)] = 0.1 * (i + 1);
    for (int64_t j = 0; j < n; ++j) y[static_cast<size_t>(j)] = -0.2 * (j + 2);
    std::vector<double> a = a0;
    veclift::blas::unblocked::ger(m, n, 1.5, x.data(), y.data(), a.data(), lda);
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = 0; i < m; ++i)
        CHECK_NEAR(
            a[static_cast<size_t>(i + j * lda)],
            a0[static_cast<size_t>(i + j * lda)] +
                1.5 * x[static_cast<size_t>(i)] * y[static_cast<size_t>(j)],
            1e-12);
  }

  // trsv exact IEEE 0/0 -> NaN (all 4 lower/trans combinations)
  for (bool lower : {true, false}) {
    for (bool trans : {false, true}) {
      double a[4] = {0.0, 0.0, 0.0, 0.0};
      a[0] = 0.0;
      a[3] = 2.0;
      double x[2] = {0.0, 4.0};
      veclift::blas::unblocked::trsv(lower, trans, false, 2, a, 2, x);
      CHECK(std::isnan(x[0]));
    }
  }

  // trmv + trsv roundtrip (all 8 combinations)
  for (bool lower : {true, false}) {
    for (bool trans : {false, true}) {
      for (bool unit : {false, true}) {
        const int64_t n = 67;
        std::vector<double> a(static_cast<size_t>(n * n), 0.0);
        for (int64_t j = 0; j < n; ++j) {
          a[static_cast<size_t>(j + j * n)] = unit ? 999.0 : (2.0 + 0.05 * j);
          for (int64_t i = 0; i < n; ++i) {
            if (lower && i > j)
              a[static_cast<size_t>(i + j * n)] =
                  0.02 * std::sin(0.1 * (i + j));
            else if (!lower && i < j)
              a[static_cast<size_t>(i + j * n)] =
                  0.02 * std::sin(0.1 * (i + j));
          }
        }
        std::vector<double> x0(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i)
          x0[static_cast<size_t>(i)] = std::cos(0.3 * i);
        std::vector<double> x = x0;
        veclift::blas::unblocked::trmv(lower, trans, unit, n, a.data(), n,
                                       x.data());
        veclift::blas::unblocked::trsv(lower, trans, unit, n, a.data(), n,
                                       x.data());
        for (int64_t i = 0; i < n; ++i)
          CHECK_NEAR(x[static_cast<size_t>(i)], x0[static_cast<size_t>(i)],
                     1e-11);
      }
    }
  }

  // general trmm (all 16 combinations)
  for (bool left : {false, true}) {
    for (bool lower : {false, true}) {
      for (bool trans : {false, true}) {
        for (bool unit : {false, true}) {
          const int64_t m = 33, n = 29;
          const int64_t d = left ? m : n;
          std::vector<double> a(static_cast<size_t>(d * d), 0.0);
          for (int64_t j = 0; j < d; ++j) {
            a[static_cast<size_t>(j + j * d)] = unit ? 777.0 : (1.5 + 0.03 * j);
            for (int64_t i = 0; i < d; ++i) {
              if (lower && i > j)
                a[static_cast<size_t>(i + j * d)] =
                    0.05 * std::sin(0.2 * (i + j));
              else if (!lower && i < j)
                a[static_cast<size_t>(i + j * d)] =
                    0.05 * std::sin(0.2 * (i + j));
            }
          }
          std::vector<double> b0(static_cast<size_t>(m * n));
          for (int64_t i = 0; i < m * n; ++i)
            b0[static_cast<size_t>(i)] = std::sin(0.13 * i);
          std::vector<double> b = b0;
          CHECK(veclift::blas::trmm(left, lower, trans, unit, m, n, 1.5,
                                    a.data(), d, b.data(), m));
          CHECK(veclift::blas::trsm(left, lower, trans, unit, m, n, 1.0 / 1.5,
                                    a.data(), d, b.data(), m));
          for (int64_t i = 0; i < m * n; ++i)
            CHECK_NEAR(b[static_cast<size_t>(i)], b0[static_cast<size_t>(i)],
                       1e-10);
        }
      }
    }
  }

  // thin-right left trmm (n = 2, 3, all lower/trans/unit combos, incl. m >
  // kBase)
  for (int64_t m : {8, 15, 32, 101}) {
    for (int64_t n : {2, 3}) {
      CHECK(!veclift::blas::use_trmm(m, n));
      for (bool lower : {false, true}) {
        for (bool trans : {false, true}) {
          for (bool unit : {false, true}) {
            std::vector<double> a(static_cast<size_t>(m * m), 0.0);
            for (int64_t j = 0; j < m; ++j) {
              a[static_cast<size_t>(j + j * m)] =
                  unit ? 777.0 : (1.5 + 0.02 * j);
              for (int64_t i = 0; i < m; ++i) {
                if (lower && i > j)
                  a[static_cast<size_t>(i + j * m)] =
                      0.03 * std::sin(0.17 * (i + j));
                else if (!lower && i < j)
                  a[static_cast<size_t>(i + j * m)] =
                      0.03 * std::sin(0.17 * (i + j));
              }
            }
            std::vector<double> b0(static_cast<size_t>(m * n));
            for (int64_t i = 0; i < m * n; ++i)
              b0[static_cast<size_t>(i)] = std::sin(0.19 * i);
            for (double alpha : {1.0, 1.5}) {
              std::vector<double> b = b0;
              CHECK(veclift::blas::trmm(true, lower, trans, unit, m, n, alpha,
                                        a.data(), m, b.data(), m));
              CHECK(veclift::blas::trsm(true, lower, trans, unit, m, n,
                                        1.0 / alpha, a.data(), m, b.data(), m));
              for (int64_t i = 0; i < m * n; ++i)
                CHECK_NEAR(b[static_cast<size_t>(i)],
                           b0[static_cast<size_t>(i)], 1e-10);
            }
          }
        }
      }
    }
  }

  // Deferring alpha prevents spurious overflow when A shrinks large B.
  {
    double a[64] = {}, b[16];
    for (int64_t i = 0; i < 8; ++i) a[i + 8 * i] = 0.5;
    for (double& v : b) v = 1.5e308;
    CHECK(veclift::blas::trmm(true, true, false, false, 8, 2, 1.5, a, 8, b, 8));
    for (double v : b) CHECK_NEAR(v, 1.125e308, 1e295);
  }

  // ormqr matches orgqr (all 4 left/trans combinations, multi-block k=45)
  {
    const int64_t m = 53, k = 45, n = 17;
    std::vector<double> a0(static_cast<size_t>(m * k));
    for (int64_t i = 0; i < m * k; ++i)
      a0[static_cast<size_t>(i)] = std::sin(0.19 * i);
    std::vector<double> qr = a0;
    std::vector<double> tau(static_cast<size_t>(k), 0.0);
    CHECK(veclift::blas::geqrf(m, k, qr.data(), m, tau.data()) == 0);
    std::vector<double> q_full(static_cast<size_t>(m * m), 0.0);
    for (int64_t j = 0; j < k; ++j)
      std::memcpy(q_full.data() + j * m, qr.data() + j * m,
                  static_cast<size_t>(m) * sizeof(double));
    CHECK(veclift::blas::orgqr(m, m, k, q_full.data(), m, tau.data()) == 0);

    for (bool left : {true, false}) {
      for (bool trans : {false, true}) {
        const int64_t cr = left ? m : n;
        const int64_t cc = left ? n : m;
        std::vector<double> c0(static_cast<size_t>(cr * cc));
        for (int64_t i = 0; i < cr * cc; ++i)
          c0[static_cast<size_t>(i)] = std::cos(0.29 * i);
        std::vector<double> c = c0;
        CHECK(veclift::blas::ormqr(left, trans, cr, cc, k, qr.data(), m,
                                   tau.data(), c.data(), cr) == 0);
        std::vector<double> ref(static_cast<size_t>(cr * cc), 0.0);
        if (left) {
          CHECK(veclift::blas::gemm(trans, false, cr, cc, m, 1.0, q_full.data(),
                                    m, c0.data(), cr, 0.0, ref.data(), cr));
        } else {
          CHECK(veclift::blas::gemm(false, trans, cr, cc, m, 1.0, c0.data(), cr,
                                    q_full.data(), m, 0.0, ref.data(), cr));
        }
        for (int64_t i = 0; i < cr * cc; ++i)
          CHECK_NEAR(c[static_cast<size_t>(i)], ref[static_cast<size_t>(i)],
                     1e-11);
      }
    }
  }

  // gemv alpha scaling must not prematurely overflow or underflow in any of
  // the 4 extreme regimes (alpha*x or A*x overflow/underflow).
  for (bool trans : {false, true}) {
    const double a_ov1[4] = {0.25, 0.0, 0.0, 0.0};
    const double x_ov1[4] = {1e308, 0.0, 0.0, 0.0};
    const int64_t m = trans ? 4 : 1;
    const int64_t n = trans ? 1 : 4;
    double y[1] = {std::numeric_limits<double>::quiet_NaN()};
    CHECK(veclift::blas::gemv(trans, m, n, 2.0, a_ov1, m, x_ov1, 0.0, y));
    CHECK(std::isfinite(y[0]));
    CHECK_NEAR(y[0], 5e307, 1e295);

    const double a_un1[4] = {1e100, 0.0, 0.0, 0.0};
    const double x_un1[4] = {1e-100, 0.0, 0.0, 0.0};
    y[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(veclift::blas::gemv(trans, m, n, 1e-308, a_un1, m, x_un1, 0.0, y));
    CHECK(y[0] == 1e-308);

    const double a_ov2[4] = {1e308, 0.0, 0.0, 0.0};
    const double x_ov2[4] = {2.0, 0.0, 0.0, 0.0};
    y[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(veclift::blas::gemv(trans, m, n, 0.25, a_ov2, m, x_ov2, 0.0, y));
    CHECK(std::isfinite(y[0]));
    CHECK_NEAR(y[0], 5e307, 1e295);

    const double a_un2[4] = {1e-200, 0.0, 0.0, 0.0};
    const double x_un2[4] = {1e-200, 0.0, 0.0, 0.0};
    y[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(veclift::blas::gemv(trans, m, n, 1e200, a_un2, m, x_un2, 0.0, y));
    CHECK(y[0] == 1e-200);
  }

  // ormqr mixed zero/nonzero tau block with Inf must not form 0 * Inf = NaN.
  {
    // Reflector 0 is identity (tau=0). Reflector 1 has v = [1, 1]^T, tau = 1
    // (on rows/cols 1..2): H1 * (Inf, 2, 3) = (Inf, 2 - 5, 3 - 5) = (Inf, -3,
    // -2).
    const double a[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    const double tau[2] = {0.0, 1.0};
    const double inf = std::numeric_limits<double>::infinity();
    for (bool left : {true, false}) {
      for (bool trans : {false, true}) {
        double c[3] = {inf, 2.0, 3.0};
        const int64_t cr = left ? 3 : 1;
        const int64_t cc = left ? 1 : 3;
        CHECK(veclift::blas::ormqr(left, trans, cr, cc, 2, a, 3, tau, c, cr) ==
              0);
        CHECK(std::isinf(c[0]) && c[0] > 0.0);
        CHECK_NEAR(c[1], -3.0, 1e-14);
        CHECK_NEAR(c[2], -2.0, 1e-14);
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

  // Single-function batch (n == 1) and move-assignment.
  veclift::OwnedExecSlab single;
  CHECK(single.install(&codes[1], 1, &err));
  CHECK(single.valid() && single.count() == 1 && single.offset(0) == 0);
  CHECK(single.entry_as<RetI64>(0)() == 210);

  // Move semantics (move construction and move assignment).
  veclift::OwnedExecSlab moved(std::move(slab));
  CHECK(!slab.valid() && slab.count() == 0);
  CHECK(moved.valid() && moved.count() == 4);
  CHECK(moved.entry_as<RetI64>(2)() == 328);

  single = std::move(moved);
  CHECK(!moved.valid() && moved.count() == 0);
  CHECK(single.valid() && single.count() == 4);
  CHECK(single.entry_as<RetI64>(2)() == 328);
  moved = std::move(single);
  CHECK(!single.valid() && moved.valid());

  // Failed re-install leaves the slab cleanly reset.
  {
    veclift::OwnedExecSlab temp;
    CHECK(temp.install(&codes[0], 1, &err));
    CHECK(temp.valid());
    CHECK(!temp.install(&bad_align, 1, &err));
    CHECK(!temp.valid() && temp.count() == 0);
    temp.reset();  // idempotent
  }

  // Multi-page slab spanning at least two OS pages.
#if defined(__APPLE__) || defined(__linux__)
  {
    const long ps_mp = ::sysconf(_SC_PAGESIZE);
    const size_t page_mp = ps_mp > 0 ? static_cast<size_t>(ps_mp) : 16384;
    std::vector<veclift::Code> mp_codes(2);
    for (int i = 0; i < 2; ++i) {
      mp_codes[i] = codes[i];
      // Trailing bytes after ret keep entry 0 valid while forcing entry 1
      // past the first OS page boundary.
      mp_codes[i].bytes.resize(page_mp + 64, 0x00);
    }
    veclift::OwnedExecSlab mp_slab;
    CHECK(mp_slab.install(mp_codes, &err));
    CHECK(mp_slab.valid() && mp_slab.count() == 2);
    CHECK(mp_slab.get().len >= 2 * page_mp);
    CHECK(mp_slab.offset(1) >= page_mp + 64);
    CHECK((mp_slab.offset(1) % 64) == 0);
    CHECK(mp_slab.entry_as<RetI64>(0)() == 101);
    CHECK(mp_slab.entry_as<RetI64>(1)() == 210);
  }
#endif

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
