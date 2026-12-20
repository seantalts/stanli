// The JIT (runtime/src/jit_veclift.hpp) through JitRunner, on modules that
// the Builder makes: what the process and the build can run, one compiled
// module on many threads at once, fork(), modules with many ops or many
// loop-carried values, tapes that grow while generated code runs, and the
// bits of pow's pullback at the edges of its range. Every case compares
// the JIT with the interpreter bit for bit (NaNs by class: see "Known
// differences" in jit_veclift.hpp) and checks that the code ran natively.
// test_stanlir and test_stanlir_lower cover the ops one by one.
#include "expect.hpp"

#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace stanli;
using namespace stanli::ir;

namespace {

struct Model {
  Module m;
  uint32_t lp = kNone;
  AdResult ad;
};

std::unique_ptr<Model> make(const std::function<void(Builder&)>& body) {
  auto M = std::make_unique<Model>();
  Builder b(M->m);
  M->lp = b.begin_function(FunctionRole::LogProb);
  body(b);
  M->ad = build_reverse_ad(M->m, M->lp);
  lower_to_core(M->m);
  return M;
}

std::unique_ptr<InterpRunner> runner(const Model& M) {
  return std::make_unique<InterpRunner>(M.m, M.ad, M.lp);
}

// The forward and backward functions of M, compiled whatever their size.
std::shared_ptr<const JitRunner> compile(const Model& M,
                                         const std::string& label) {
  JitPolicy policy;
  policy.mode = JitMode::Force;
  JitEntries e;
  e.fwd = M.ad.fwd_fn;
  e.bwd = M.ad.bwd_fn;
  return JitRunner::compile(M.m, e, policy, label);
}

struct Grad {
  double lp = 0;
  std::vector<double> g;
};

Grad gradient(InterpRunner& r, const std::vector<double>& x) {
  Grad out;
  out.lp = r.forward(x.data());
  out.g.assign(x.size(), 0.0);
  r.backward(out.g.data());
  return out;
}

bool same_value(double a, double b) {
  return same_bits(a, b) || both_nan(a, b);
}

bool same_grad(const Grad& a, const Grad& b) {
  if (!same_value(a.lp, b.lp) || a.g.size() != b.g.size()) return false;
  for (size_t k = 0; k < a.g.size(); ++k)
    if (!same_value(a.g[k], b.g[k])) return false;
  return true;
}

// The interpreter's gradient of M at x, and the JIT's, which must run
// natively and give the same bits.
void same_on_jit(const std::string& what, const Model& M,
                 const std::vector<double>& x) {
  auto ri = runner(M);
  const Grad want = gradient(*ri, x);
  const auto code = compile(M, what);
  expect_true(what + " compiles: " + code->fallback(), code->compiled());
  if (!code->compiled()) return;
  expect_true(what + " runs the forward natively",
              code->runs_native(M.ad.fwd_fn));
  expect_true(what + " runs the backward natively",
              code->runs_native(M.ad.bwd_fn));
  auto rj = runner(M);
  rj->set_jit(code);
  const Grad got = gradient(*rj, x);
  expect_true(what + " same bits", same_grad(got, want));
}

// lp = sum_{i=1}^{n} sqrt(i) * theta. With `from_data`, n comes from the
// data, so only the data knows the loop's trip count.
std::unique_ptr<Model> sqrt_sum(double n, bool from_data = true) {
  return make([&](Builder& b) {
    if (from_data) b.module().data_pool = {n};
    const ValueId th = b.param(Type::scalar());
    const ValueId hi = from_data
                           ? b.cast(CastOp::ToI32, b.data(Type::scalar(), 0))
                           : b.constant_i32((int32_t)n);
    const auto out = b.for_loop(
        b.constant_i32(1), hi, {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId s = b.unary(UnaryOp::Sqrt, b.cast(CastOp::ToF64, i));
          return std::vector<ValueId>{
              b.binary(BinaryOp::Add, c[0], b.binary(BinaryOp::Mul, s, th))};
        });
    b.target_add(out[0]);
  });
}

// ---------------------------------------------------------------------------

void test_available() {
  expect_true("the build has a JIT", jit_compiled_in());
  expect_true("this process can map executable memory", jit_available());
  // Unchanged within a process.
  expect_true(
      "process token is stable",
      jit_process_token() == jit_process_token() && jit_process_token() != 0);
  auto M = sqrt_sum(10);
  // STANLI_DISABLE_JIT is the switch that turns it off.
  JitPolicy off;
  off.mode = JitMode::Off;
  const auto none = JitRunner::compile(M->m, JitEntries{}, off, "off");
  expect_true("JitMode::Off interprets",
              !none->compiled() && none->fallback() == "disabled");
  same_on_jit("sqrt sum", *M, {0.75});
}

// One compiled module run at once on several threads, each with its own
// frame (on macOS arm64 the write protection of MAP_JIT memory is per
// thread).
void test_threads() {
  auto M = sqrt_sum(1000);
  const auto code = compile(*M, "threads");
  expect_true("threads compiles", code->compiled());
  if (!code->compiled()) return;
  auto ri = runner(*M);
  constexpr int kThreads = 8;
  std::vector<Grad> want(kThreads), got(kThreads);
  for (int t = 0; t < kThreads; ++t) want[(size_t)t] = gradient(*ri, {0.5 + t});
  std::vector<std::thread> pool;
  for (int t = 0; t < kThreads; ++t)
    pool.emplace_back([&, t] {
      auto rj = runner(*M);
      rj->set_jit(code);
      for (int rep = 0; rep < 200; ++rep)
        got[(size_t)t] = gradient(*rj, {0.5 + t});
    });
  for (auto& th : pool) th.join();
  for (int t = 0; t < kThreads; ++t)
    expect_true("thread " + std::to_string(t) + " same bits",
                same_grad(got[(size_t)t], want[(size_t)t]));
}

#ifndef _WIN32
// After fork() the child never runs the parent's mapping: its first run
// installs the code again, and direct entries from before the fork stop
// being current. The parent's code is untouched.
void test_fork() {
  // Constant bounds: a module that reads no data has direct entries.
  auto M = sqrt_sum(50, false);
  const auto code = compile(*M, "fork");
  expect_true("fork compiles", code->compiled());
  if (!code->compiled()) return;
  auto ri = runner(*M);
  const Grad want = gradient(*ri, {1.25});
  const JitDirect before = code->direct(M->ad.fwd_fn, M->ad.bwd_fn);
  expect_true("direct entries before the fork",
              before && JitRunner::current(before));
  const uint64_t token = jit_process_token();
  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t pid = fork();
  if (pid == 0) {
    // Child: every failure is a distinct exit code, with no output.
    if (jit_process_token() == token) _exit(10);
    if (JitRunner::current(before)) _exit(11);
    if (!jit_available()) _exit(12);
    auto rj = runner(*M);
    rj->set_jit(code);
    if (!same_grad(gradient(*rj, {1.25}), want)) _exit(13);
    const JitDirect after = code->direct(M->ad.fwd_fn, M->ad.bwd_fn);
    if (!after || !JitRunner::current(after) || after.exec == before.exec)
      _exit(14);
    // A fresh compile in the child works too.
    const auto fresh = compile(*M, "fork child");
    if (!fresh->compiled()) _exit(15);
    auto rf = runner(*M);
    rf->set_jit(fresh);
    if (!same_grad(gradient(*rf, {1.25}), want)) _exit(16);
    _exit(0);
  }
  expect_true("fork succeeded", pid > 0);
  int status = 0;
  expect_true("waitpid", waitpid(pid, &status, 0) == pid);
  expect_true("fork child exits normally", WIFEXITED(status));
  if (WIFEXITED(status) && WEXITSTATUS(status) != 0)
    expect_true("fork child status " + std::to_string(WEXITSTATUS(status)),
                false);
  expect_true("parent's direct entries are still current",
              JitRunner::current(before));
  auto rj = runner(*M);
  rj->set_jit(code);
  expect_true("parent same bits after the fork",
              same_grad(gradient(*rj, {1.25}), want));
}
#endif

// A straight-line module of several thousand ops.
void test_large_function() {
  constexpr int kTerms = 3000;
  auto M = make([&](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    ValueId acc = b.constant(0.0);
    for (int k = 0; k < kTerms; ++k) {
      const ValueId t = b.binary(BinaryOp::Mul, th, b.constant(1.0 + 1e-3 * k));
      acc = b.binary(BinaryOp::Add, acc, b.unary(UnaryOp::Sin, t));
    }
    b.target_add(acc);
  });
  expect_true("large function has many ops", M->m.num_ops() > 3 * kTerms);
  same_on_jit("large function", *M, {0.3});
}

// A loop that carries more values than any target has registers, so the
// generated code keeps most of them in its stack frame.
void test_many_carried_values() {
  constexpr int kCarried = 200;
  auto M = make([&](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    std::vector<ValueId> init;
    for (int k = 0; k < kCarried; ++k) init.push_back(b.constant(0.01 * k));
    const auto out = b.for_loop(
        b.constant_i32(1), b.constant_i32(25), init,
        [&](ValueId, const std::vector<ValueId>& c) {
          std::vector<ValueId> next;
          for (int k = 0; k < kCarried; ++k)
            next.push_back(b.binary(BinaryOp::Add,
                                    b.binary(BinaryOp::Mul, c[(size_t)k], th),
                                    c[(size_t)((k + 1) % kCarried)]));
          return next;
        });
    ValueId acc = b.constant(0.0);
    for (ValueId v : out) acc = b.binary(BinaryOp::Add, acc, v);
    b.target_add(acc);
  });
  same_on_jit("many carried values", *M, {0.5});
}

// A While whose trips push many tape entries: the tape grows while the
// generated forward runs, and the backward reads it all back.
void test_tape_growth() {
  for (const double limit : {10.0, 1e5}) {
    auto M = make([&](Builder& b) {
      b.module().data_pool = {limit};
      const ValueId th = b.param(Type::scalar());
      const ValueId lim = b.data(Type::scalar(), 0);
      const auto out = b.while_loop(
          {b.constant(0.0), b.constant(0.0)},
          [&](const std::vector<ValueId>& c) {
            return std::make_pair(b.cmp(CmpOp::Lt, c[0], lim), c);
          },
          [&](const std::vector<ValueId>& c) {
            const ValueId i = b.binary(BinaryOp::Add, c[0], b.constant(1.0));
            const ValueId s =
                b.unary(UnaryOp::Sin, b.binary(BinaryOp::Mul, th, i));
            return std::vector<ValueId>{i, b.binary(BinaryOp::Add, c[1], s)};
          });
      b.target_add(out[1]);
    });
    same_on_jit("tape growth " + std::to_string((long long)limit), *M, {0.001});
  }
}

// A For loop whose yield swaps its two carried vectors of width w, so that
// each trip must read both before it writes either. With constant bounds
// and 3 trips the JIT unrolls the loop; with 1001 trips, or bounds from
// the data, it emits a loop. A vector longer than the JIT holds in
// registers makes the compile fail, and the runner interprets.
// lp = 3 * sum(a) + sum(b) after the trips, from a = theta * (1..w) and
// b = 2 * a.
std::unique_ptr<Model> swap_loop(int w, int trips, bool from_data) {
  return make([&](Builder& b) {
    if (from_data) b.module().data_pool = {(double)trips - 1};
    const ValueId th = b.param(Type::scalar());
    std::vector<double> ramp((size_t)w);
    for (int k = 0; k < w; ++k) ramp[(size_t)k] = k + 1.0;
    const ValueId a0 = b.binary(BinaryOp::Mul, b.broadcast(th, Type::vec(w)),
                                b.constant_vec(ramp));
    const ValueId b0 = b.binary(BinaryOp::Mul, a0, b.constant(2.0));
    const ValueId hi = from_data
                           ? b.cast(CastOp::ToI32, b.data(Type::scalar(), 0))
                           : b.constant_i32(trips - 1);
    const auto out = b.for_loop(b.constant_i32(0), hi, {a0, b0},
                                [&](ValueId, const std::vector<ValueId>& c) {
                                  return std::vector<ValueId>{c[1], c[0]};
                                });
    b.target_add(b.binary(BinaryOp::Mul, b.reduce(ReduceOp::Sum, out[0]),
                          b.constant(3.0)));
    b.target_add(b.reduce(ReduceOp::Sum, out[1]));
  });
}

void test_permuted_yields() {
  for (const int w : {1, 2, 40})
    for (const int trips : {3, 1001})
      for (const bool from_data : {false, true}) {
        const std::string what = "swap w=" + std::to_string(w) +
                                 " trips=" + std::to_string(trips) +
                                 (from_data ? " data" : "");
        auto M = swap_loop(w, trips, from_data);
        const std::vector<double> x = {0.75};
        // An odd trip count swaps the two: lp = 3 * 2s + s = 7s, where
        // s = theta * w (w + 1) / 2.
        const Grad want = gradient(*runner(*M), x);
        const double s = 0.75 * w * (w + 1) / 2.0;
        expect_true(what + " interpreter lp", same_bits(want.lp, 7.0 * s));
        if (w <= 2) {
          same_on_jit(what, *M, x);
          continue;
        }
        const auto code = compile(*M, what);
        expect_true(
            what + " refuses: " + code->fallback(),
            !code->compiled() &&
                code->fallback().find("parallel yield") != std::string::npos);
        auto rj = runner(*M);
        rj->set_jit(code);
        expect_true(what + " interpreted", same_grad(gradient(*rj, x), want));
      }
}

// pow's pullback at the edges of its range: underflow, subnormal bases,
// overflowing powers and seeds. lp = sum_k t[k] * pow(a[k], b[k]), so the
// pullback of lane k gets the seed t[k].
void test_pow_pullback_edges() {
  const double min_sub = std::numeric_limits<double>::denorm_min();
  const std::vector<double> as = {0.5,     1e-160,  1e-301,  1e-160, 0.5,
                                  0.5,     0.0,     0.5,     -2.0,   1e155,
                                  min_sub, min_sub, min_sub, min_sub};
  const std::vector<double> bs = {1e308, 2.0,  2.0,    1e308, 1e308,
                                  1e308, 2.0,  0.0,    3.0,   -2.0,
                                  0.0,   0.01, 1e-200, 1e-200};
  const std::vector<double> ts = {2.0,
                                  1.0,
                                  1.0,
                                  1e-300,
                                  std::numeric_limits<double>::quiet_NaN(),
                                  std::numeric_limits<double>::infinity(),
                                  1.0,
                                  1.0,
                                  1.0,
                                  1e300,
                                  1e-320,
                                  1e-320,
                                  1e-320,
                                  -1e-320};
  const int n = (int)as.size();
  auto M = make([&](Builder& b) {
    b.module().data_pool = ts;
    const ValueId a = b.param(Type::vec(n));
    const ValueId e = b.param(Type::vec(n));
    const ValueId t = b.data(Type::vec(n), 0);
    const ValueId y = b.binary(BinaryOp::Pow, a, e);
    b.target_add(b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Mul, t, y)));
  });
  std::vector<double> x = as;
  x.insert(x.end(), bs.begin(), bs.end());
  same_on_jit("pow pullback edges", *M, x);
  // The bits that test_adjoint requires of adjoint_rules.hpp's pow_rule.
  const auto code = compile(*M, "pow pullback bits");
  if (!code->compiled()) return;
  auto rj = runner(*M);
  rj->set_jit(code);
  const Grad g = gradient(*rj, x);
  uint64_t bits = 0;
  std::memcpy(&bits, &g.g[11], sizeof bits);
  expect_true("pow b = 0.01 at the smallest subnormal",
              bits == 0x3f883ca9ffc9a724ULL);
  expect_true("pow b = 0 at the smallest subnormal", g.g[10] == 0.0);
  for (const int k : {12, 13}) {
    std::memcpy(&bits, &g.g[(size_t)k], sizeof bits);
    const uint64_t want = 0x171835165f0f0ac5ULL |
                          (ts[(size_t)k] < 0.0 ? 0x8000000000000000ULL : 0);
    expect_true("pow b = 1e-200 lane " + std::to_string(k), bits == want);
  }
}

// Verify interpreter vs JIT bitwise parity (values, pullbacks, and domain
// rejections) for the pure-double special functions: Phi, inv_Phi, erfc,
// digamma, lgamma, and lbeta (scalar + vector, aliased + non-aliased).
void test_special_fn_parity_and_rejections() {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

  auto check_throw = [](const std::string& what, const Model& M,
                        const std::vector<double>& x) {
    bool ithrew = false, jthrew = false;
    std::string imsg, jmsg;
    try {
      auto ri = runner(M);
      (void)ri->forward(x.data());
    } catch (const std::exception& e) {
      ithrew = true;
      imsg = e.what();
    }
    const auto code = compile(M, what);
    expect_true(what + " compiles: " + code->fallback(), code->compiled());
    if (!code->compiled()) return;
    try {
      auto rj = runner(M);
      rj->set_jit(code);
      (void)rj->forward(x.data());
    } catch (const std::exception& e) {
      jthrew = true;
      jmsg = e.what();
    }
    expect_true(what + " both throw", ithrew && jthrew);
    expect_true(what + " same error", imsg == jmsg);
  };

  // Scalar + block UnaryOp::Lgamma, Digamma, Erfc
  for (const auto& entry :
       std::vector<std::tuple<UnaryOp, const char*, std::vector<double>>>{
           {UnaryOp::Lgamma,
            "lgamma",
            {0.25, 1.0, 1.5, 2.0, 5.5, 10.25, 100.5, 511.0, 512.5, 1e300, -0.5,
             -2.5, -4294967296.5}},
           {UnaryOp::Digamma,
            "digamma",
            {0.25, 0.99, 1.0, 1.4616321449683622, 1.5, 2.0, 7.17e6, 1e12, -0.5,
             -7.9987924023869406, -15.998673071096979}},
           {UnaryOp::Erfc,
            "erfc",
            {-30.0, -5.0, -1.25, -0.5, 0.0, 0.5, 1.25, 3.0, 27.5}},
       }) {
    const UnaryOp uop = std::get<0>(entry);
    const char* name = std::get<1>(entry);
    const auto& vals = std::get<2>(entry);
    const int64_t n = (int64_t)vals.size();
    auto M_scalar = make([&](Builder& b) {
      const ValueId p = b.param(Type::scalar());
      b.target_add(b.unary(uop, p));
    });
    for (double v : vals) {
      same_on_jit(std::string(name) + " scalar " + std::to_string(v), *M_scalar,
                  {v});
    }
    auto M_vec = make([&](Builder& b) {
      const ValueId p = b.param(Type::vec(n));
      b.target_add(b.reduce(ReduceOp::Sum, b.unary(uop, p)));
    });
    same_on_jit(std::string(name) + " vec", *M_vec, vals);
  }

  // Scalar OP_PHI: values, pullbacks, and NaN rejection
  auto M_phi = make([&](Builder& b) {
    const ValueId p = b.param(Type::scalar());
    b.target_add(b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Table, {p},
                         Type::scalar(), OP_PHI));
  });
  for (double v : {-40.0, -37.5, -5.0, -4.9817816031746318, -1.0, 0.0, 1.5,
                   8.25, 10.0, -kInf, kInf}) {
    same_on_jit("Phi scalar " + std::to_string(v), *M_phi, {v});
  }
  check_throw("Phi NaN", *M_phi, {kNaN});

  // Scalar OP_INV_PHI: values, pullbacks, and out-of-domain rejections
  auto M_inv_phi = make([&](Builder& b) {
    const ValueId p = b.param(Type::scalar());
    b.target_add(b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Table, {p},
                         Type::scalar(), OP_INV_PHI));
  });
  for (double v : {1e-12, 0.01, 0.075, 0.5, 0.925, 0.9999, 0.99999999986}) {
    same_on_jit("inv_Phi scalar " + std::to_string(v), *M_inv_phi, {v});
  }
  for (double bad : {-0.1, 1.1, kNaN, -kInf, kInf}) {
    check_throw("inv_Phi reject " + std::to_string(bad), *M_inv_phi, {bad});
  }

  // Scalar BinaryOp::Lbeta (non-aliased and aliased), NaN passthrough, and
  // negative-input rejections
  auto M_lbeta = make([&](Builder& b) {
    const ValueId a = b.param(Type::scalar());
    const ValueId c = b.param(Type::scalar());
    b.target_add(b.binary(BinaryOp::Lbeta, a, c));
  });
  for (const auto& [a, c] :
       std::vector<std::pair<double, double>>{{0.39, 8.62},
                                              {1.5, 2.5},
                                              {12.0, 34.0},
                                              {0.5, 50.0},
                                              {0.0, 1.0},
                                              {1.0, kInf},
                                              {kNaN, -1.0},
                                              {-1.0, kNaN}}) {
    same_on_jit("lbeta " + std::to_string(a) + "," + std::to_string(c),
                *M_lbeta, {a, c});
  }
  check_throw("lbeta neg a", *M_lbeta, {-0.5, 1.0});
  check_throw("lbeta neg b", *M_lbeta, {1.0, -0.5});

  auto M_lbeta_alias = make([&](Builder& b) {
    const ValueId a = b.param(Type::scalar());
    b.target_add(b.binary(BinaryOp::Lbeta, a, a));
  });
  same_on_jit("lbeta aliased", *M_lbeta_alias, {2.5});
}

}  // namespace

int main() {
  const std::pair<const char*, void (*)()> cases[] = {
      {"available", test_available},
      {"threads", test_threads},
#ifndef _WIN32
      {"fork", test_fork},
#endif
      {"large_function", test_large_function},
      {"many_carried_values", test_many_carried_values},
      {"tape_growth", test_tape_growth},
      {"permuted_yields", test_permuted_yields},
      {"pow_pullback_edges", test_pow_pullback_edges},
      {"special_fn_parity_and_rejections",
       test_special_fn_parity_and_rejections},
  };
  for (const auto& c : cases) {
    const int before = failures;
    c.second();
    std::printf("%s %s\n", failures == before ? "ok  " : "FAIL", c.first);
  }
  return finish("test_stanli_jit");
}
