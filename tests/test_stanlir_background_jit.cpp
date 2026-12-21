// Background compiles of StanLIR programs (stanlir_runner.hpp): a runner
// keeps interpreting while a worker thread compiles its program, and takes
// the code at the start of a later evaluation. Each case compares bits with
// a runner that only interprets, since the switch point depends on timing.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/message_sink.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace stanli;
using namespace stanli::ir;

namespace {

// y = x * c^ops, target += y: enough ops that JitMode::Auto compiles it at
// its first run (kJitEagerWork).
std::shared_ptr<StanLirProgram> chain_program(int ops) {
  auto m = std::make_shared<Module>();
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  ValueId y = b.param(Type::scalar());
  const ValueId c = b.constant(0.999);
  for (int k = 0; k < ops; ++k) y = b.binary(BinaryOp::Mul, y, c);
  b.target_add(y);
  b.set_results({});
  auto p = make_program(m, fn, true, false);
  p->ins = {LiveIn{"x", 1, true, true}};
  return p;
}

std::shared_ptr<StanLirProgram> heavy_program() {
  return chain_program(2 * (int)kJitEagerWork);
}

struct Grad {
  double lp = 0, g = 0;
  bool operator==(const Grad& o) const { return lp == o.lp && g == o.g; }
};

Grad gradient(StanLirRunner& r, double x) {
  Grad out;
  out.lp = r.gradient(nullptr, &x, nullptr, &out.g);
  return out;
}

// The interpreter's bits at x.
Grad reference(double x) {
  StanLirRunner r(heavy_program(), false);
  return gradient(r, x);
}

// Counts the compile lines of STANLI_JIT_STATS while it lives.
class CompileCount {
 public:
  CompileCount() {
    test_setenv("STANLI_JIT_STATS", "1");
    set_diagnostic_sink([this](const char* text, std::size_t len) {
      const std::string line(text, len);
      std::lock_guard<std::mutex> lock(mu_);
      if (line.find(" compiled ops=") != std::string::npos) ++n_;
    });
  }
  ~CompileCount() {
    set_diagnostic_sink(nullptr);
    test_unsetenv("STANLI_JIT_STATS");
  }
  int n() {
    std::lock_guard<std::mutex> lock(mu_);
    return n_;
  }

 private:
  std::mutex mu_;
  int n_ = 0;
};

// Holds the worker while it lives, so that a queued compile stays queued.
struct Hold {
  Hold() { hold_background_jit(true); }
  ~Hold() { hold_background_jit(false); }
};

bool runnable() {
  const char* off = std::getenv("STANLI_DISABLE_JIT");
  if (off && off[0] == '1') return false;
  if (!jit_available() || !background_jit_supported() ||
      jit_cores_available() < 2) {
    std::printf("SKIP: no background compiles in this build\n");
    return false;
  }
  return true;
}

// The first gradient queues the compile and interprets; a later one runs
// the code, with the same bits.
void test_switch_between_gradients() {
  if (!runnable()) return;
  const Grad want = reference(1.5);
  CompileCount count;
  auto prog = heavy_program();
  StanLirRunner r(prog, true);
  {
    Hold hold;
    expect_true("first gradient bits", gradient(r, 1.5) == want);
    expect_true("interprets while the compile is queued",
                r.engine() == Engine::Interp);
    expect_true("second gradient bits", gradient(r, 1.5) == want);
    expect_true("still interprets", r.engine() == Engine::Interp);
    expect_true("the gradient interprets",
                r.gradient_engine() == Engine::Interp);
    expect_eq("nothing compiled yet", (double)count.n(), 0.0);
  }
  wait_for_background_jit();
  expect_eq("compiled once", (double)count.n(), 1.0);
  expect_true("bits after the switch", gradient(r, 1.5) == want);
  expect_true("runs the code", r.engine() == Engine::Native);
  expect_true("the gradient runs the code",
              r.gradient_engine() == Engine::Native);
  // Another runner of the program takes the code at its first run.
  StanLirRunner r2(prog, true);
  expect_true("new runner bits", gradient(r2, 1.5) == want);
  expect_true("new runner runs the code", r2.engine() == Engine::Native);
  expect_eq("still one compile", (double)count.n(), 1.0);
}

// Code that arrives between a forward and its reverse waits for the next
// forward: the reverse sweep reads the interpreter's tape.
void test_switch_waits_for_the_tape() {
  if (!runnable()) return;
  StanLirRunner ref(heavy_program(), false);
  const double x = 0.75, seed = 1.0;
  double lp_want = ref.forward(&x, nullptr), g_want = 0;
  ref.reverse(nullptr, seed, &g_want);
  auto prog = heavy_program();
  StanLirRunner r(prog, true);
  double lp = 0, g = 0;
  {
    Hold hold;
    lp = r.forward(&x, nullptr);
  }
  wait_for_background_jit();
  r.reverse(nullptr, seed, &g);
  expect_true("interpreted sweeps", r.engine() == Engine::Interp);
  expect_true("forward and reverse bits", lp == lp_want && g == g_want);
  double lp2 = r.forward(&x, nullptr), g2 = 0;
  r.reverse(nullptr, seed, &g2);
  expect_true("the next forward runs the code", r.engine() == Engine::Native);
  expect_true("bits after the switch", lp2 == lp_want && g2 == g_want);
}

// Destroying the program while its compile is queued or running is safe:
// the worker owns what it reads.
void test_destroy_during_compile() {
  if (!runnable()) return;
  CompileCount count;
  {
    Hold hold;
    auto prog = heavy_program();
    StanLirRunner r(prog, true);
    gradient(r, 1.0);
    expect_true("queued, not compiled",
                count.n() == 0 && r.engine() == Engine::Interp);
  }  // the runner and the program go before the compile starts
  wait_for_background_jit();
  expect_eq("a dropped program is not compiled", (double)count.n(), 0.0);
  for (int k = 0; k < 2; ++k) {
    auto prog = chain_program(5000);
    StanLirRunner r(prog, true);
    gradient(r, 1.0);
    expect_true("the compile runs in the background",
                r.engine() == Engine::Interp);
  }  // the compile is running
  wait_for_background_jit();
}

// Many threads, each with its own runner of one program, reach the
// threshold together: one compile, and every gradient, before and after the
// switch, has the interpreter's bits.
void test_threads_race() {
  if (!runnable()) return;
  const Grad want = reference(1.25);
  CompileCount count;
  auto prog = heavy_program();
  // Fewer runners than cores, so that the compile goes to the worker.
  const int n_threads = std::max(1, std::min(16, jit_cores_available() - 1));
  std::vector<std::unique_ptr<StanLirRunner>> runners;
  for (int t = 0; t < n_threads; ++t)
    runners.push_back(std::make_unique<StanLirRunner>(prog, true));
  std::atomic<int> bad{0}, native{0};
  const auto race = [&](int n_grads) {
    std::vector<std::thread> threads;
    for (int t = 0; t < n_threads; ++t)
      threads.emplace_back([&, t] {
        for (int k = 0; k < n_grads; ++k)
          if (!(gradient(*runners[(size_t)t], 1.25) == want)) ++bad;
        if (runners[(size_t)t]->engine() == Engine::Native) ++native;
      });
    for (std::thread& t : threads) t.join();
  };
  {
    Hold hold;
    race(20);
    expect_true("held: every runner interprets, nothing compiled",
                native.load() == 0 && count.n() == 0);
  }
  race(200);  // the code arrives while the threads run
  wait_for_background_jit();
  native = 0;
  race(1);
  expect_eq("every gradient has the bits", (double)bad.load(), 0.0);
  expect_eq("one compile", (double)count.n(), 1.0);
  expect_eq("every runner runs the code", (double)native.load(),
            (double)n_threads);
}

// JitCompile::Inline compiles on the caller's thread at the threshold, as
// STANLI_JIT_SYNC=1 and STANLI_JIT_FORCE=1 do.
void test_inline_mode() {
  if (!runnable()) return;
  const Grad want = reference(2.0);
  {
    set_jit_compile_default(JitCompile::Inline);
    StanLirRunner r(heavy_program(), true);
    expect_true("inline bits", gradient(r, 2.0) == want);
    expect_true("inline: the first gradient runs the code",
                r.engine() == Engine::Native);
    set_jit_compile_default(JitCompile::Background);
  }
  for (const char* var : {"STANLI_JIT_SYNC", "STANLI_JIT_FORCE"}) {
    test_setenv(var, "1");
    StanLirRunner r(heavy_program(), true);
    expect_true(std::string(var) + " bits", gradient(r, 2.0) == want);
    expect_true(std::string(var) + ": the first gradient runs the code",
                r.engine() == Engine::Native);
    test_unsetenv(var);
  }
}

// With a runner for every core the process may use (sampler chains that
// fill the machine), no core is idle for the worker, so the runner that
// reaches the count compiles inline and the others keep interpreting.
void test_inline_when_cores_are_busy() {
  if (!runnable()) return;
  const Grad want = reference(0.25);
  auto prog = heavy_program();
  const int cores = jit_cores_available();
  expect_true("at least one core", cores >= 1);
  std::vector<std::unique_ptr<StanLirRunner>> runners;
  for (int k = 0; k < cores; ++k)
    runners.push_back(std::make_unique<StanLirRunner>(prog, true));
  Hold hold;  // a queued compile would stay queued
  expect_true("busy cores: bits", gradient(*runners[0], 0.25) == want);
  expect_true("busy cores: the first gradient runs the code",
              runners[0]->engine() == Engine::Native);
  // One runner fewer than the cores leaves the worker a core.
  auto spare = heavy_program();
  std::vector<std::unique_ptr<StanLirRunner>> fewer;
  for (int k = 0; k + 1 < cores; ++k)
    fewer.push_back(std::make_unique<StanLirRunner>(spare, true));
  if (!fewer.empty()) {
    expect_true("a spare core: bits", gradient(*fewer[0], 0.25) == want);
    expect_true("a spare core: the compile goes to the worker",
                fewer[0]->engine() == Engine::Interp);
  }
}

#ifndef _WIN32
// Waits for `pid` up to a minute; a child that hangs is killed and fails.
bool child_ok(pid_t pid, const std::string& what) {
  for (int k = 0; k < 600; ++k) {
    int status = 0;
    const pid_t got = waitpid(pid, &status, WNOHANG);
    if (got == pid) {
      const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
      if (!ok) std::printf("FAIL %s: child status %d\n", what.c_str(), status);
      return ok;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  kill(pid, SIGKILL);
  waitpid(pid, nullptr, 0);
  std::printf("FAIL %s: the child hung\n", what.c_str());
  return false;
}

// The child of a fork has no worker thread. A compile that was queued or
// running in the parent is compiled again on the child's own thread, and
// the child exits through exit(), which must not wait for the parent's
// worker.
void test_fork() {
  if (!runnable()) return;
  const Grad want = reference(0.5);
  for (const bool queued : {true, false}) {
    auto prog = queued ? heavy_program() : chain_program(5000);
    StanLirRunner r(prog, true);
    StanLirRunner ref(prog, false);
    const Grad prog_want = gradient(ref, 0.5);
    std::unique_ptr<Hold> hold(queued ? new Hold() : nullptr);
    gradient(r, 0.5);  // queues the compile
    expect_true("interprets before the fork", r.engine() == Engine::Interp);
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
      int bad = 0;
      for (int k = 0; k < 3; ++k) bad += !(gradient(r, 0.5) == prog_want);
      bad += r.engine() != Engine::Native;
      StanLirRunner fresh(heavy_program(), true);
      bad += !(gradient(fresh, 0.5) == want);
      std::exit(bad ? 1 : 0);
    }
    hold.reset();
    expect_true(
        queued ? "fork with a queued compile" : "fork with a running compile",
        pid > 0 && child_ok(pid, "fork child"));
    wait_for_background_jit();
    gradient(r, 0.5);
    expect_true("the parent runs the code", r.engine() == Engine::Native);
  }
}
#endif

void test_cran_limit_cores_compiles_inline() {
  if (!runnable()) return;
  const char* prev = std::getenv("_R_CHECK_LIMIT_CORES_");
  const std::string saved = prev ? prev : "";
  const bool had_prev = prev != nullptr;
  test_setenv("_R_CHECK_LIMIT_CORES_", "true");
  expect_true("jit_cores_available <= 2 under _R_CHECK_LIMIT_CORES_=true",
              jit_cores_available() <= 2);
  const Grad want = reference(1.25);
  auto prog = heavy_program();
  StanLirRunner r(prog, true);
  {
    Hold hold;
    expect_true("inline compile produces exact bits under held worker",
                gradient(r, 1.25) == want);
    expect_true("compiled inline without queuing on background worker",
                r.engine() == Engine::Native);
  }
  wait_for_background_jit();
  if (had_prev) {
    test_setenv("_R_CHECK_LIMIT_CORES_", saved.c_str());
  } else {
    test_unsetenv("_R_CHECK_LIMIT_CORES_");
  }
}

}  // namespace

int main() {
  const std::pair<const char*, void (*)()> cases[] = {
      {"switch_between_gradients", test_switch_between_gradients},
      {"switch_waits_for_the_tape", test_switch_waits_for_the_tape},
      {"destroy_during_compile", test_destroy_during_compile},
      {"threads_race", test_threads_race},
      {"inline_mode", test_inline_mode},
      {"inline_when_cores_are_busy", test_inline_when_cores_are_busy},
      {"cran_limit_cores_compiles_inline",
       test_cran_limit_cores_compiles_inline},
#ifndef _WIN32
      {"fork", test_fork},
#endif
  };
  for (const auto& c : cases) {
    const int before = failures;
    try {
      c.second();
    } catch (const std::exception& e) {
      ++failures;
      std::printf("FAIL %s threw: %s\n", c.first, e.what());
    }
    std::printf("%s %s\n", failures == before ? "ok" : "FAILED", c.first);
  }
  return finish("test_stanlir_background_jit");
}
