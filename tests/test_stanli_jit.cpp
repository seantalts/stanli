// The JIT (runtime/src/jit_veclift.hpp) through JitRunner, on modules that
// the Builder makes: what the process and the build can run, one compiled
// module on many threads at once, fork(), modules with many ops or many
// loop-carried values, tapes that grow while generated code runs, and the
// bits of pow's pullback at the edges of its range. Every case compares
// the JIT with the interpreter bit for bit (NaNs by class: see "Known
// differences" in jit_veclift.hpp) and checks that the code ran natively.
// test_stanlir and test_stanlir_lower cover the ops one by one.
#include "expect.hpp"

#include <stanli/adjoint_rules.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_block_plan.hpp>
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
// the data, it emits a loop. Short vectors swap in registers; longer ones
// swap via h_copy_parallel and still compile and run natively.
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
        same_on_jit(what, *M, x);
      }
}

// pow's pullback at the edges of its range: underflow, subnormal bases,
// overflowing powers and seeds. lp = sum_k t[k] * pow(a[k], b[k]), so the
// pullback of lane k gets the seed t[k].
void test_log_diff_exp_edges() {
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  struct Case {
    double a, b, t;
    const char* name;
  };
  const Case cases[] = {
      {-0.2, -0.4, 1.0, "hi_branch"},
      {-0.2, -2.0, 1.0, "lo_branch"},
      {1e308, -1e308, 1.0, "huge_gap"},
      {-1.0, -1.0, 1.0, "equal_finite"},
      {0.0, 0.0, 1.0, "equal_zero"},
      {inf, inf, 1.0, "equal_pinf"},
      {-inf, -inf, 1.0, "equal_ninf"},
      {-2.0, -1.0, 1.0, "a_lt_b"},
      {inf, 0.0, 1.0, "pinf_finite"},
      {0.0, -inf, 1.0, "finite_ninf"},
      {inf, -inf, 1.0, "pinf_ninf"},
      {qnan, 0.0, 1.0, "nan_a"},
      {0.0, qnan, 1.0, "nan_b"},
      {-0.2, -0.4, 0.0, "ow_pos_zero_t"},
      {-0.2, -0.4, -0.0, "ow_neg_zero_t"},
      {-0.2, -2.0, 0.0, "ow_lo_pos_zero_t"},
      {-0.4, -0.2, 0.0, "ow_lt_pos_zero_t"},
  };
  // Scalar forward + backward with kAdjOverwrite (single use of a and b).
  auto M_ow = make([&](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId y = b.param(Type::scalar());
    const ValueId t = b.param(Type::scalar());
    b.target_add(
        b.binary(BinaryOp::Mul, t, b.binary(BinaryOp::LogDiffExp, x, y)));
  });
  // Scalar forward + backward accumulating into existing adjoints (ow ==
  // false).
  auto M_acc = make([&](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId y = b.param(Type::scalar());
    const ValueId t = b.param(Type::scalar());
    const ValueId z = b.binary(BinaryOp::LogDiffExp, x, y);
    b.target_add(b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, t, z),
                          b.binary(BinaryOp::Mul, b.constant(0.25),
                                   b.binary(BinaryOp::Add, x, y))));
  });
  // Compare scalar JIT directly against interpreter (both lp and grad bits).
  for (const Case& c : cases) {
    same_on_jit(std::string("log_diff_exp ow ") + c.name, *M_ow,
                {c.a, c.b, c.t});
    same_on_jit(std::string("log_diff_exp acc ") + c.name, *M_acc,
                {c.a, c.b, c.t});
  }
  // Explicitly check raw AdjAccum BinaryRule with kAdjOverwrite on scalar
  // LogDiffExp (exercises the ow == true signed-zero path directly).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId a = b.param(Type::scalar());
    const ValueId bv = b.param(Type::scalar());
    const ValueId t = b.param(Type::scalar());
    const ValueId y = b.binary(BinaryOp::LogDiffExp, a, bv);
    b.target_add(y);
    const uint32_t aux =
        (uint32_t)BinaryOp::LogDiffExp | (1u << 16) | (1u << 17);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::BinaryRule,
           {a, bv, a, bv, y, t}, {}, aux, 0, kEffect | kAdjOverwrite);
    m.functions[fn].val_to_adj_cell.assign(m.types.size(), kNone);
    m.functions[fn].val_to_adj_cell[a.v] = 0;
    m.functions[fn].val_to_adj_cell[bv.v] = 1;
    m.functions[fn].adj_cell_offset = {0, 1};
    m.functions[fn].n_adj_cells = 2;
    m.functions[fn].n_adj = 2;
    lower_to_core(m);
    layout_values(m);
    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.plain = fn;
    const auto code = JitRunner::compile(m, e, policy, "log_diff_exp_raw_ow");
    expect_true("log_diff_exp_raw_ow compiles: " + code->fallback(),
                code->compiled());
    if (code->compiled()) {
      expect_true("log_diff_exp_raw_ow runs natively", code->runs_native(fn));
      for (const Case& c : {Case{-0.2, -0.4, 0.0, "raw_ow_pz"},
                            Case{-0.2, -0.4, -0.0, "raw_ow_nz"},
                            Case{-0.4, -0.2, 0.0, "raw_ow_lt_pz"},
                            Case{-0.2, -0.4, 1.5, "raw_ow_pos"},
                            Case{-0.2, -2.0, -2.5, "raw_ow_neg"},
                            Case{inf, -inf, 1.0, "raw_ow_inf"}}) {
        auto run_one = [&](const std::shared_ptr<const JitRunner>& jit,
                           double* out_lp, double* da, double* db) {
          SiteStorage storage(m);
          EvalState eval;
          IrFrame f;
          std::vector<double> vals((size_t)m.n_vals, 0.0);
          std::vector<double> adj(2, -0.0);
          vals[(size_t)m.val_offset[a.v]] = c.a;
          vals[(size_t)m.val_offset[bv.v]] = c.b;
          vals[(size_t)m.val_offset[t.v]] = c.t;
          f.vals = vals.data();
          f.n_vals = m.n_vals;
          f.adj = adj.data();
          f.n_adj = 2;
          storage.bind(m, f, eval);
          JitRunner::bind_sites(m, f);
          const int rc = jit ? jit->run(m, fn, f) : interpret(m, fn, f);
          *out_lp = f.lp;
          *da = adj[0];
          *db = adj[1];
          return rc;
        };
        double ilp = 0, jlp = 0, ida = 0, idb = 0, jda = 0, jdb = 0;
        const int irc = run_one(nullptr, &ilp, &ida, &idb);
        const int jrc = run_one(code, &jlp, &jda, &jdb);
        expect_true(std::string(c.name) + " rc", irc == 0 && jrc == 0);
        expect_true(std::string(c.name) + " lp", same_bits(ilp, jlp));
        expect_true(std::string(c.name) + " da", same_bits(ida, jda));
        expect_true(std::string(c.name) + " db", same_bits(idb, jdb));
      }
    }
  }
}

void test_inv_cloglog_edges() {
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  struct Case {
    double x, t;
    const char* name;
  };
  const Case cases[] = {
      {-100.0, 1.0, "neg_large"}, {-1.0, 1.0, "neg_one"},
      {-0.0, 1.0, "neg_zero"},    {0.0, 1.0, "pos_zero"},
      {0.7, 1.0, "pos_mid"},      {3.0, 1.0, "pos_three"},
      {20.0, 1.0, "pos_twenty"},  {1000.0, 1.0, "pos_overflow"},
      {inf, 1.0, "pinf"},         {-inf, 1.0, "ninf"},
      {qnan, 1.0, "nan"},         {0.5, 0.0, "pos_zero_t"},
      {0.5, -0.0, "neg_zero_t"},  {-0.5, -2.5, "neg_t"},
  };
  auto run_raw = [&](bool overwrite) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId t = b.param(Type::scalar());
    const ValueId y = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Table, {x},
                              Type::scalar(), OP_INV_CLOGLOG);
    b.target_add(y);
    const uint32_t aux = (uint32_t)UnaryOp::Table | (OP_INV_CLOGLOG << 16);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::UnaryRule, {x, x, y, t}, {},
           aux, 0, kEffect | (overwrite ? kAdjOverwrite : 0));
    m.functions[fn].val_to_adj_cell.assign(m.types.size(), kNone);
    m.functions[fn].val_to_adj_cell[x.v] = 0;
    m.functions[fn].adj_cell_offset = {0};
    m.functions[fn].n_adj_cells = 1;
    m.functions[fn].n_adj = 1;
    lower_to_core(m);
    layout_values(m);
    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.plain = fn;
    const auto code = JitRunner::compile(
        m, e, policy, overwrite ? "inv_cloglog_ow" : "inv_cloglog_acc");
    expect_true("inv_cloglog compiles: " + code->fallback(), code->compiled());
    if (!code->compiled()) return;
    expect_true("inv_cloglog runs natively", code->runs_native(fn));
    for (const Case& c : cases) {
      auto run_one = [&](const std::shared_ptr<const JitRunner>& jit,
                         double* out_lp, double* dx) {
        SiteStorage storage(m);
        EvalState eval;
        IrFrame f;
        std::vector<double> vals((size_t)m.n_vals, 0.0);
        std::vector<double> adj(1, -0.0);
        vals[(size_t)m.val_offset[x.v]] = c.x;
        vals[(size_t)m.val_offset[t.v]] = c.t;
        f.vals = vals.data();
        f.n_vals = m.n_vals;
        f.adj = adj.data();
        f.n_adj = 1;
        storage.bind(m, f, eval);
        JitRunner::bind_sites(m, f);
        const int rc = jit ? jit->run(m, fn, f) : interpret(m, fn, f);
        *out_lp = f.lp;
        *dx = adj[0];
        return rc;
      };
      double ilp = 0, jlp = 0, idx = 0, jdx = 0;
      const int irc = run_one(nullptr, &ilp, &idx);
      const int jrc = run_one(code, &jlp, &jdx);
      const std::string tag =
          std::string(overwrite ? "inv_cloglog ow " : "inv_cloglog acc ") +
          c.name;
      expect_true(tag + " rc", irc == 0 && jrc == 0);
      expect_true(tag + " lp", same_bits(ilp, jlp));
      expect_true(tag + " dx", same_bits(idx, jdx));
    }
  };
  run_raw(true);
  run_raw(false);
}

void test_ordinal_table_edges() {
  constexpr double inf = std::numeric_limits<double>::infinity();
  constexpr double qnan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> xs = {
      -1000.0, -700.0, -37.5,  -36.5, -10.0, -2.0, -0.6931471805599453,
      -0.5,    -1e-8,  -1e-16, -0.0,  0.0,   1e-8, 0.5,
      2.0,     37.5,   1000.0, inf};
  const std::vector<double> xs_tail = {
      -inf,  qnan,  1.0,   -1.5,  -0.25,  -40.0, 0.0,    -0.0,  -0.7,
      -0.69, -37.0, -36.9, -37.1, -500.0, 500.0, -750.0, 750.0, -0.1};
  const std::vector<double> ts(18, 1.25);
  const std::vector<double> ts_zero(18, -0.0);
  auto check_vec = [&](uint32_t table_op, const char* name, bool alias,
                       bool overwrite, const std::vector<double>& xv,
                       const std::vector<double>& tv) {
    const int64_t n = (int64_t)xv.size();
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(n));
    const ValueId t = b.param(Type::vec(n));
    const ValueId y = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Table, {x},
                              Type::vec(n), table_op);
    b.target_add(b.reduce(ReduceOp::Sum, y));
    const uint32_t aux = (uint32_t)UnaryOp::Table | (table_op << 16);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::UnaryRule, {x, x, y, t}, {},
           aux, 0, kEffect | (overwrite ? kAdjOverwrite : 0));
    m.functions[fn].val_to_adj_cell.assign(m.types.size(), kNone);
    m.functions[fn].val_to_adj_cell[x.v] = 0;
    m.functions[fn].adj_cell_offset = {0};
    m.functions[fn].n_adj_cells = 1;
    m.functions[fn].n_adj = n;
    lower_to_core(m);
    layout_values(m);
    if (alias) m.val_offset[y.v] = m.val_offset[x.v];
    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.plain = fn;
    const auto code = JitRunner::compile(m, e, policy, name);
    expect_true(std::string(name) + " compiles: " + code->fallback(),
                code->compiled());
    if (!code->compiled()) return;
    expect_true(std::string(name) + " runs natively", code->runs_native(fn));
    auto run_one = [&](const std::shared_ptr<const JitRunner>& jit,
                       double* out_lp, std::vector<double>* dx) {
      SiteStorage storage(m);
      EvalState eval;
      IrFrame f;
      std::vector<double> vals((size_t)m.n_vals, 0.0);
      dx->assign((size_t)n, -0.0);
      std::copy(xv.begin(), xv.end(), vals.begin() + m.val_offset[x.v]);
      std::copy(tv.begin(), tv.end(), vals.begin() + m.val_offset[t.v]);
      f.vals = vals.data();
      f.n_vals = m.n_vals;
      f.adj = dx->data();
      f.n_adj = n;
      storage.bind(m, f, eval);
      JitRunner::bind_sites(m, f);
      const int rc = jit ? jit->run(m, fn, f) : interpret(m, fn, f);
      *out_lp = f.lp;
      return rc;
    };
    double ilp = 0, jlp = 0;
    std::vector<double> idx, jdx;
    const int irc = run_one(nullptr, &ilp, &idx);
    const int jrc = run_one(code, &jlp, &jdx);
    expect_true(std::string(name) + " rc", irc == 0 && jrc == 0);
    expect_true(std::string(name) + " lp", same_value(ilp, jlp));
    for (int64_t i = 0; i < n; ++i)
      expect_true(std::string(name) + " dx[" + std::to_string(i) + "]",
                  same_value(idx[(size_t)i], jdx[(size_t)i]));
  };
  for (bool ow : {true, false}) {
    for (bool alias : {false, true}) {
      check_vec(OP_LOG_INV_LOGIT, "vtab_lil", alias, ow, xs, ts);
      check_vec(OP_LOG1M_INV_LOGIT, "vtab_l1mil", alias, ow, xs, ts_zero);
      check_vec(OP_LOG1M_EXP, "vtab_l1me", alias, ow, xs_tail, ts);
    }
  }
  // Scalar OP_LOG1M_EXP forward + backward bitwise parity (hi/lo/cold).
  auto check_scalar_l1me = [&](bool overwrite) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId t = b.param(Type::scalar());
    const ValueId y = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Table, {x},
                              Type::scalar(), OP_LOG1M_EXP);
    b.target_add(y);
    const uint32_t aux = (uint32_t)UnaryOp::Table | (OP_LOG1M_EXP << 16);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::UnaryRule, {x, x, y, t}, {},
           aux, 0, kEffect | (overwrite ? kAdjOverwrite : 0));
    m.functions[fn].val_to_adj_cell.assign(m.types.size(), kNone);
    m.functions[fn].val_to_adj_cell[x.v] = 0;
    m.functions[fn].adj_cell_offset = {0};
    m.functions[fn].n_adj_cells = 1;
    m.functions[fn].n_adj = 1;
    lower_to_core(m);
    layout_values(m);
    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.plain = fn;
    const auto code = JitRunner::compile(m, e, policy, "scalar_l1me");
    expect_true("scalar_l1me compiles", code->compiled());
    if (!code->compiled()) return;
    for (double xv : {-1000.0, -700.0, -37.5, -36.5, -2.0, -0.6931471805599453,
                      -0.5, -1e-8, -1e-16, -0.0, 0.0, 1.0, -inf, inf, qnan}) {
      for (double tv : {1.5, 0.0, -0.0}) {
        auto run_one = [&](const std::shared_ptr<const JitRunner>& jit,
                           double* out_lp, double* dx) {
          SiteStorage storage(m);
          EvalState eval;
          IrFrame f;
          std::vector<double> vals((size_t)m.n_vals, 0.0);
          std::vector<double> adj(1, -0.0);
          vals[(size_t)m.val_offset[x.v]] = xv;
          vals[(size_t)m.val_offset[t.v]] = tv;
          f.vals = vals.data();
          f.n_vals = m.n_vals;
          f.adj = adj.data();
          f.n_adj = 1;
          storage.bind(m, f, eval);
          JitRunner::bind_sites(m, f);
          const int rc = jit ? jit->run(m, fn, f) : interpret(m, fn, f);
          *out_lp = f.lp;
          *dx = adj[0];
          return rc;
        };
        double ilp = 0, jlp = 0, idx = 0, jdx = 0;
        const int irc = run_one(nullptr, &ilp, &idx);
        const int jrc = run_one(code, &jlp, &jdx);
        expect_true("scalar_l1me rc", irc == 0 && jrc == 0);
        expect_true("scalar_l1me lp", same_value(ilp, jlp));
        expect_true("scalar_l1me dx", same_value(idx, jdx));
      }
    }
  };
  check_scalar_l1me(true);
  check_scalar_l1me(false);
}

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
  // Normal 64-lane block and mixed block with a = 0.003 must both match
  // pow_rule's std::log(a) bit-for-bit.
  for (bool mixed : {false, true}) {
    constexpr int m = 64;
    std::vector<double> ma(m, 0.003), mb(m, 1.5), mt(m, 1.0);
    if (mixed) ma[0] = 0.0;
    auto M2 = make([&](Builder& b) {
      b.module().data_pool = mt;
      const ValueId a = b.param(Type::vec(m));
      const ValueId e = b.param(Type::vec(m));
      const ValueId t = b.data(Type::vec(m), 0);
      const ValueId y = b.binary(BinaryOp::Pow, a, e);
      b.target_add(b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Mul, t, y)));
    });
    std::vector<double> mx = ma;
    mx.insert(mx.end(), mb.begin(), mb.end());
    const std::string tag =
        mixed ? "pow block mixed 0.003" : "pow block normal 0.003";
    same_on_jit(tag, *M2, mx);
    double want_a = 0.0, want_b = 0.0;
    stanli::pow_rule(0, mt[1], ma[1], mb[1], std::pow(ma[1], mb[1]), want_a,
                     want_b);
    auto ri = runner(*M2);
    const Grad gi = gradient(*ri, mx);
    expect_true(tag + " db bits", same_bits(gi.g[m + 1], want_b));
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

  // Scalar UnaryOp::Phi: values, pullbacks, and NaN rejection
  auto M_phi = make([&](Builder& b) {
    const ValueId p = b.param(Type::scalar());
    b.target_add(b.unary(UnaryOp::Phi, p));
  });
  for (double v : {-40.0, -37.5, -5.0, -4.9817816031746318, -1.0, 0.0, 1.5,
                   8.25, 10.0, -kInf, kInf}) {
    same_on_jit("Phi scalar " + std::to_string(v), *M_phi, {v});
  }
  check_throw("Phi NaN", *M_phi, {kNaN});

  // Scalar UnaryOp::InvPhi: values, pullbacks, and out-of-domain rejections
  auto M_inv_phi = make([&](Builder& b) {
    const ValueId p = b.param(Type::scalar());
    b.target_add(b.unary(UnaryOp::InvPhi, p));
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

void prefill_frame(const Module& m, std::vector<double>& vals) {
  for (uint32_t oi = 0; oi < (uint32_t)m.num_ops(); ++oi) {
    const Op op = m.op(OpId{oi});
    if (op.n_out != 1) continue;
    const ValueId y = m.out(op, 0);
    const int64_t off = m.val_offset[y.v], len = m.types[y.v].size();
    if (op.kind == OpKind::Const &&
        (size_t)op.aux + (size_t)len <= m.pool.size())
      std::memcpy(vals.data() + off, m.pool.data() + op.aux,
                  (size_t)len * sizeof(double));
    else if (op.kind == OpKind::Arg &&
             (size_t)op.aux + (size_t)len <= m.data_pool.size())
      std::memcpy(vals.data() + off, m.data_pool.data() + op.aux,
                  (size_t)len * sizeof(double));
  }
}

// Helper: verify both interpreter and JIT throw the same exception message
// (and leave frame.lp bit-identical when inspect_lp is true).
void same_throw_on_jit(const std::string& what, const Model& M,
                       const std::vector<double>& x,
                       bool check_lp_on_throw = false) {
  bool ithrew = false, jthrew = false;
  std::string imsg, jmsg;
  double ilp = 0.0, jlp = 0.0;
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
  expect_true(what + " runs forward natively", code->runs_native(M.ad.fwd_fn));
  try {
    auto rj = runner(M);
    rj->set_jit(code);
    (void)rj->forward(x.data());
  } catch (const std::exception& e) {
    jthrew = true;
    jmsg = e.what();
  }
  expect_true(what + " both throw", ithrew && jthrew);
  expect_true(what + " same error (" + imsg + " vs " + jmsg + ")",
              imsg == jmsg);
  if (check_lp_on_throw) {
    // Run raw frame directly to compare frame.lp after exception.
    auto run_raw = [&](const std::shared_ptr<const JitRunner>& jit,
                       double* out_lp) {
      SiteStorage storage(M.m);
      EvalState eval;
      IrFrame f;
      std::vector<double> vals((size_t)M.m.n_vals, 0.0);
      prefill_frame(M.m, vals);
      f.vals = vals.data();
      f.n_vals = M.m.n_vals;
      storage.bind(M.m, f, eval);
      JitRunner::bind_sites(M.m, f);
      // Copy params into param storage slots.
      const auto& fn = M.m.functions[M.ad.fwd_fn];
      size_t pos = 0;
      for (ValueId p : fn.params) {
        const int64_t len = M.m.type(p).size();
        const int64_t off = M.m.val_offset[p.v];
        for (int64_t k = 0; k < len && pos < x.size(); ++k)
          vals[(size_t)(off + k)] = x[pos++];
      }
      const int rc =
          jit ? jit->run(M.m, M.ad.fwd_fn, f) : interpret(M.m, M.ad.fwd_fn, f);
      expect_true(what + " raw rc != 0", rc != 0 && (bool)f.exception);
      *out_lp = f.lp;
    };
    run_raw(nullptr, &ilp);
    run_raw(code, &jlp);
    expect_true(what + " same frame.lp on throw", same_value(ilp, jlp));
  }
}

// OpKind::Select for L > 16 (broadcast & vector cond/arms, plus compensated
// SelectRoute in reverse AD inside a loop).
void test_select_wide() {
  constexpr int N = 40;
  auto M = make([&](Builder& b) {
    const ValueId a = b.param(Type::vec(N));
    const ValueId v = b.param(Type::vec(N));
    const ValueId s = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    // Vector cond, vec/vec arms (L = 40 > 16).
    const ValueId cvec = b.cmp(CmpOp::Gt, a, v);
    const ValueId r1 = b.select(cvec, a, v);
    // Vector cond, scalar/vec and vec/scalar arms.
    const ValueId r2 = b.select(cvec, s, v);
    const ValueId r3 = b.select(cvec, a, s);
    // Scalar cond, vec/vec arms.
    const ValueId csc = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    const ValueId r4 = b.select(csc, r1, r2);
    // Loop with >= 100 trips to trigger compensated SelectRoute on r4 / s.
    const auto out = b.for_loop(
        b.constant_i32(1), b.constant_i32(120), {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& c) {
          const ValueId fiv = b.cast(CastOp::ToF64, iv);
          const ValueId lc = b.cmp(
              CmpOp::Gt, b.binary(BinaryOp::Mul, flag, fiv), b.constant(10.0));
          const ValueId sel = b.select(lc, r4, r3);
          const ValueId pick = b.select(lc, b.reduce(ReduceOp::Sum, sel), s);
          return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], pick)};
        });
    b.target_add(out[0]);
  });
  std::vector<double> x;
  for (int i = 0; i < N; ++i) x.push_back(0.1 * (i - 20));
  for (int i = 0; i < N; ++i) x.push_back(0.05 * (15 - i));
  x.push_back(1.25);  // s
  x.push_back(0.5);   // flag > 0
  same_on_jit("select wide flag>0", *M, x);
  x.back() = -0.5;
  same_on_jit("select wide flag<0", *M, x);
}

// Multi-index (2D & 3D) Extract, Insert, AdjRead, AdjZero, AdjAccum(Index,
// InsertPull) in both plain and compensated (in-loop) forms, plus OOB checks.
void test_multi_index_ops() {
  // 2D [4, 5] and 3D [2, 3, 4] extract & insert inside a 100-trip loop.
  auto M = make([&](Builder& b) {
    Type t3;
    t3.rank = 3;
    t3.dims = {2, 3, 4, 1};
    const ValueId m2 = b.param(Type::mat(4, 5));
    const ValueId a3 = b.param(t3);
    const ValueId v = b.param(Type::scalar());
    const auto out = b.for_loop(
        b.constant_i32(1), b.constant_i32(100), {m2, a3, b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& c) {
          // 0-based indices cycling through valid extents.
          const ValueId i0 = b.binary(BinaryOp::IMod, iv, b.constant_i32(4));
          const ValueId i1 = b.binary(BinaryOp::IMod, iv, b.constant_i32(5));
          const ValueId d0 = b.binary(BinaryOp::IMod, iv, b.constant_i32(2));
          const ValueId d1 = b.binary(BinaryOp::IMod, iv, b.constant_i32(3));
          const ValueId d2 = b.binary(BinaryOp::IMod, iv, b.constant_i32(4));
          const ValueId e2 = b.extract(c[0], {i0, i1});
          const ValueId e3 = b.extract(c[1], {d0, d1, d2});
          const ValueId nv2 = b.binary(
              BinaryOp::Add, b.binary(BinaryOp::Mul, e2, v), b.constant(0.1));
          const ValueId nv3 =
              b.binary(BinaryOp::Add, e3, b.binary(BinaryOp::Mul, v, e2));
          const ValueId nm2 = b.insert(c[0], {i0, i1}, nv2);
          const ValueId na3 = b.insert(c[1], {d0, d1, d2}, nv3);
          const ValueId acc =
              b.binary(BinaryOp::Add, c[2], b.binary(BinaryOp::Add, e2, e3));
          return std::vector<ValueId>{nm2, na3, acc};
        });
    b.target_add(out[2]);
    b.target_add(b.reduce(ReduceOp::Sum, out[0]));
    b.target_add(b.reduce(ReduceOp::Sum, out[1]));
  });
  std::vector<double> x;
  for (int i = 0; i < 20; ++i) x.push_back(0.05 * (i + 1));
  for (int i = 0; i < 24; ++i) x.push_back(-0.03 * (i + 1));
  x.push_back(0.75);
  same_on_jit("multi-index 2d/3d extract+insert", *M, x);

  // OOB on 2nd dimension of 2D extract and 3rd dimension of 3D insert.
  auto M_oob = make([&](Builder& b) {
    const ValueId m2 = b.param(Type::mat(4, 5));
    const ValueId bad_j = b.param(Type::scalar());
    const ValueId e =
        b.extract(m2, {b.constant_i32(2), b.cast(CastOp::ToI32, bad_j)});
    b.target_add(e);
  });
  std::vector<double> xo(21, 1.0);
  xo[20] = 6.0;
  same_throw_on_jit("multi-index 2d oob", *M_oob, xo, true);
}

// Insert with vector index (scalar & vector v, with & without kInsertSaveOld),
// Insert with kInsertRun | kInsertSaveOld in a loop, and OOB throws.
void test_insert_vec_and_save_old() {
  // Vector-index insert (both scalar v and vector v) inside a loop so AD sets
  // kInsertSaveOld and runs InsertPull with vector indices!
  auto M_vec = make([&](Builder& b) {
    const ValueId base = b.param(Type::vec(12));
    const ValueId vvec = b.param(Type::vec(4));
    const ValueId vsc = b.param(Type::scalar());
    const ValueId idx1 = b.constant_ivec({1, 4, 7, 10});
    const ValueId idx2 = b.constant_ivec({0, 3, 6, 9});
    const auto out = b.for_loop(b.constant_i32(1), b.constant_i32(5), {base},
                                [&](ValueId, const std::vector<ValueId>& c) {
                                  const ValueId t1 =
                                      b.insert(c[0], {idx1}, vvec);
                                  const ValueId t2 = b.insert(t1, {idx2}, vsc);
                                  return std::vector<ValueId>{t2};
                                });
    b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Square, out[0])));
  });
  std::vector<double> xv;
  for (int i = 0; i < 12; ++i) xv.push_back(0.2 * (i + 1));
  for (int i = 0; i < 4; ++i) xv.push_back(-0.3 * (i + 1));
  xv.push_back(1.5);
  same_on_jit("insert vec-idx with save_old", *M_vec, xv);

  // kInsertRun with kInsertSaveOld inside a loop (writing a 4-element run at
  // shifting starts) + reverse AD InsertPull.
  auto M_run = make([&](Builder& b) {
    const ValueId base = b.param(Type::vec(20));
    const ValueId chunk = b.param(Type::vec(4));
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(9), {base},
                   [&](ValueId iv, const std::vector<ValueId>& c) {
                     const ValueId scaled = b.binary(BinaryOp::Mul, chunk,
                                                     b.cast(CastOp::ToF64, iv));
                     const ValueId next = b.insert_run(c[0], iv, scaled);
                     return std::vector<ValueId>{next};
                   });
    b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Square, out[0])));
  });
  std::vector<double> xr;
  for (int i = 0; i < 20; ++i) xr.push_back(0.1 * (i + 1));
  for (int i = 0; i < 4; ++i) xr.push_back(0.25 * (i + 1));
  same_on_jit("insert run with save_old", *M_run, xr);

  // Vector-index insert (kInsertSaveOld, pushing 40 old values via
  // h_insert_vec) between two 20-element run inserts in the same region:
  // exceeds initial 64-element tape cap (20 + 40 + 20 = 80 > 64) and must not
  // reuse stale tape credit after h_insert_vec.
  std::vector<int32_t> idx40_v;
  for (int32_t i = 0; i < 40; ++i) idx40_v.push_back(i);
  std::vector<double> xb;
  for (int i = 0; i < 48; ++i) xb.push_back(0.05 * (i + 1));
  for (int i = 0; i < 20; ++i) xb.push_back(-0.07 * (i + 1));
  for (int i = 0; i < 40; ++i) xb.push_back(0.03 * (i + 1));
  for (bool dynamic_hi : {false, true}) {
    auto M_bnd = make([&](Builder& b) {
      if (dynamic_hi) b.module().data_pool = {2.0};
      const ValueId base = b.param(Type::vec(48));
      const ValueId run20 = b.param(Type::vec(20));
      const ValueId vec40 = b.param(Type::vec(40));
      const ValueId idx40 = b.constant_ivec(idx40_v);
      const ValueId hi = dynamic_hi
                             ? b.cast(CastOp::ToI32, b.data(Type::scalar(), 0))
                             : b.constant_i32(2);
      const auto out = b.for_loop(
          b.constant_i32(1), hi, {base},
          [&](ValueId iv, const std::vector<ValueId>& c) {
            const ValueId s = b.cast(CastOp::ToF64, iv);
            const ValueId r1 = b.binary(BinaryOp::Mul, run20, s);
            const ValueId t1 = b.insert_run(c[0], b.constant_i32(0), r1);
            const ValueId t2 = b.insert(t1, {idx40}, vec40);
            const ValueId t3 = b.insert_run(t2, b.constant_i32(20), r1);
            return std::vector<ValueId>{t3};
          });
      b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Square, out[0])));
    });
    same_on_jit(dynamic_hi ? "insert vec-idx tape boundary (plain loop)"
                           : "insert vec-idx tape boundary (unrolled)",
                *M_bnd, xb);
  }

  // OOB vector index insert.
  auto M_oob = make([&](Builder& b) {
    const ValueId base = b.param(Type::vec(6));
    const ValueId vvec = b.param(Type::vec(2));
    const ValueId idx = b.constant_ivec({2, 9});
    const ValueId r = b.insert(base, {idx}, vvec);
    b.target_add(b.reduce(ReduceOp::Sum, r));
  });
  same_throw_on_jit("insert vec-idx oob", *M_oob, {1, 2, 3, 4, 5, 6, 7, 8},
                    true);
}

// OpKind::ScatterAdd (ascending & descending, scalar & vector v) and
// AdjAccum(GatherFrom) in both plain and compensated (in-loop) forms.
void test_scatter_add_and_gather_from() {
  for (bool desc : {false, true}) {
    auto M = make([&](Builder& b) {
      const ValueId base = b.param(Type::vec(10));
      const ValueId vvec = b.param(Type::vec(6));
      const ValueId vsc = b.param(Type::scalar());
      const ValueId idx = b.constant_ivec({2, 0, 2, 6, 9, 2});
      const auto out = b.for_loop(
          b.constant_i32(1), b.constant_i32(120), {base},
          [&](ValueId, const std::vector<ValueId>& c) {
            const ValueId s1 = b.scatter_add(c[0], idx, vvec);
            if (desc) {
              const OpId oi = b.module().region(b.current_region()).ops.back();
              b.module().or_op_law(oi, kDescending);
            }
            const ValueId s2 = b.scatter_add(s1, idx, vsc);
            if (desc) {
              const OpId oi = b.module().region(b.current_region()).ops.back();
              b.module().or_op_law(oi, kDescending);
            }
            return std::vector<ValueId>{s2};
          });
      b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Square, out[0])));
    });
    std::vector<double> x;
    for (int i = 0; i < 10; ++i) x.push_back(0.05 * (i + 1));
    for (int i = 0; i < 6; ++i) x.push_back(-0.02 * (i + 1));
    x.push_back(0.01);
    same_on_jit(desc ? "scatter_add desc" : "scatter_add asc", *M, x);
  }

  // OOB index in ScatterAdd.
  auto M_oob = make([&](Builder& b) {
    const ValueId base = b.param(Type::vec(4));
    const ValueId v = b.param(Type::vec(2));
    const ValueId r = b.scatter_add(base, b.constant_ivec({1, 5}), v);
    b.target_add(b.reduce(ReduceOp::Sum, r));
  });
  same_throw_on_jit("scatter_add oob", *M_oob, {1, 2, 3, 4, 5, 6}, true);
}

// Compensated AD variants: BinaryRule (Div, Pow, wide Add n=40), aliased Fma
// (fma(x, x, y)), Lp, and DensityBackward inside a loop.
void test_compensated_ad_variants() {
  constexpr int N = 40;
  auto M = make([&](Builder& b) {
    const ValueId a = b.param(Type::vec(N));
    const ValueId p = b.param(Type::scalar());
    const ValueId q = b.param(Type::scalar());
    const ValueId y_obs = b.constant_vec({0.3, -1.1, 2.0});
    const ValueId mu = b.param(Type::vec(3));
    const ValueId ls = b.param(Type::scalar());
    const ValueId sig = b.unary(UnaryOp::Exp, ls);
    // Build skew_normal_lcdf site for DensityBackward inside a loop.
    KernelSite ds;
    const bool ok = bind_kernel_site(OP_SKEW_NORMAL_LCDF,
                                     DensityMode{0x6, false, false}.byte(),
                                     {3, 3, 1, 1}, 1, {}, nullptr, &ds);
    expect_true("skew_normal_lcdf site binds", ok);
    ds.adjoint_mask = 0x6;
    const uint32_t dsite = b.add_site(std::move(ds));
    const ValueId alpha = b.constant(0.5);

    const auto out = b.for_loop(
        b.constant_i32(1), b.constant_i32(160), {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& c) {
          const ValueId fiv = b.binary(BinaryOp::Mul, b.cast(CastOp::ToF64, iv),
                                       b.constant(0.005));
          // Wide BinaryRule Add (n = 40 > 16)
          const ValueId wide =
              b.binary(BinaryOp::Add, a, b.broadcast(fiv, Type::vec(N)));
          const ValueId wsum = b.reduce(ReduceOp::Sum, wide);
          // Non-Add/Sub/Mul BinaryRule: Div & Pow
          const ValueId dv = b.binary(BinaryOp::Div, p, q);
          const ValueId pw = b.binary(BinaryOp::Pow, q, p);
          // Aliased FMA: fma(p, p, q) -> hits h_adj_fma_fold_alias
          const ValueId fm = b.fma(p, p, q);
          // DensityBackward (kCompensated inside 160-trip loop)
          const ValueId lp_d = b.call_kernel(dsite, {y_obs, mu, sig, alpha},
                                             {Type::scalar()})[0];
          // TargetAdd inside loop (triggers compensated AdjAccum::Lp)
          b.target_add(lp_d);
          const ValueId term = b.binary(
              BinaryOp::Add,
              b.binary(BinaryOp::Add, wsum, b.binary(BinaryOp::Add, dv, pw)),
              fm);
          return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], term)};
        });
    b.target_add(out[0]);
  });
  std::vector<double> x;
  for (int i = 0; i < N; ++i) x.push_back(0.02 * (i + 1));
  x.push_back(1.2);   // p
  x.push_back(2.3);   // q
  x.push_back(0.9);   // mu[0]
  x.push_back(-0.4);  // mu[1]
  x.push_back(1.3);   // mu[2]
  x.push_back(0.4);   // ls
  same_on_jit("compensated ad variants", *M, x);
}

// Block-eligible kForChunkReduce loop: tests 64-lane chunking + tail and
// mid-chunk Reject prefix replay on both interpreter and JIT (plus verifying
// that STANLI_CPP_JIT_NO_BLOCK does not silently fall back to sequential
// accumulation).
void test_block_chunk_reduce() {
  auto make_chunk_model = [&](bool reject_mid_chunk) {
    auto M = std::make_unique<Model>();
    Builder b(M->m);
    M->lp = b.begin_function(FunctionRole::LogProb);
    const ValueId arr = b.param(Type::vec(150));
    b.for_loop(b.constant_i32(0), b.constant_i32(149), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId v = b.extract(arr, {iv});
                 if (reject_mid_chunk) {
                   const ValueId is79 =
                       b.cmp(CmpOp::Eq, iv, b.constant_i32(79));
                   b.if_else(
                       is79,
                       [&]() {
                         b.reject("mid-chunk reject");
                         return std::vector<ValueId>{};
                       },
                       [&]() { return std::vector<ValueId>{}; });
                 }
                 b.target_add(b.binary(BinaryOp::Mul, v, b.constant(1.5)));
                 return std::vector<ValueId>{};
               });
    const OpId for_oi = M->m.region(M->m.functions[M->lp].body).ops.back();
    M->m.or_op_law(for_oi, kForBlock | kForChunkReduce);
    layout_values(M->m);
    expect_true("block chunk_reduce is block-planner eligible",
                plan_block_loop(M->m, M->m.functions[M->lp],
                                M->m.op(for_oi).first_region, nullptr));
    M->ad.fwd_fn = M->lp;
    return M;
  };

  std::vector<double> x(150, 0.0);
  // Put cancellation values in chunk 0 (1e16, 1.0, -1e16) and chunk 1 (1e16,
  // 2.0, -1e16) plus tail values so chunk reduction differs from naive sum.
  x[0] = 1e16;
  x[1] = 1.0;
  x[2] = -1e16;
  x[64] = 1e16;
  x[65] = 2.0;
  x[66] = -1e16;
  for (int i = 128; i < 150; ++i) x[(size_t)i] = 0.25;

  auto run_lp = [&](const Model& M, const std::shared_ptr<const JitRunner>& jit,
                    std::string* err, double* out_lp) {
    SiteStorage storage(M.m);
    EvalState eval;
    IrFrame f;
    std::vector<double> vals((size_t)M.m.n_vals, 0.0);
    prefill_frame(M.m, vals);
    f.vals = vals.data();
    f.n_vals = M.m.n_vals;
    storage.bind(M.m, f, eval);
    JitRunner::bind_sites(M.m, f);
    const ValueId p = M.m.functions[M.lp].params[0];
    const int64_t off = M.m.val_offset[p.v];
    for (size_t k = 0; k < x.size(); ++k) vals[(size_t)off + k] = x[k];
    const int rc = jit ? jit->run(M.m, M.lp, f) : interpret(M.m, M.lp, f);
    *out_lp = f.lp;
    if (rc != 0) {
      if (f.exception) {
        try {
          std::rethrow_exception(f.exception);
        } catch (const std::exception& e) {
          *err = e.what();
        }
      } else {
        *err = "non-zero rc without exception";
      }
    }
    return rc;
  };

  auto M_ok = make_chunk_model(false);
  const auto code_ok = compile(*M_ok, "block chunk_reduce normal");
  expect_true("block chunk_reduce normal compiles: " + code_ok->fallback(),
              code_ok->compiled());
  if (code_ok->compiled()) {
    expect_true("block chunk_reduce normal runs native",
                code_ok->runs_native(M_ok->lp));
    std::string ierr, jerr;
    double ilp = 0.0, jlp = 0.0;
    const int irc = run_lp(*M_ok, nullptr, &ierr, &ilp);
    const int jrc = run_lp(*M_ok, code_ok, &jerr, &jlp);
    expect_true("block chunk_reduce normal rc == 0", irc == 0 && jrc == 0);
    expect_true("block chunk_reduce normal lp == 12.75",
                same_value(ilp, 12.75));
    expect_true("block chunk_reduce normal interp == jit",
                same_value(ilp, jlp));
  }

  auto M_err = make_chunk_model(true);
  const auto code_err = compile(*M_err, "block chunk_reduce mid-chunk reject");
  expect_true(
      "block chunk_reduce mid-chunk reject compiles: " + code_err->fallback(),
      code_err->compiled());
  if (code_err->compiled()) {
    expect_true("block chunk_reduce mid-chunk reject runs native",
                code_err->runs_native(M_err->lp));
    std::string ierr, jerr;
    double ilp = 0.0, jlp = 0.0;
    const int irc = run_lp(*M_err, nullptr, &ierr, &ilp);
    const int jrc = run_lp(*M_err, code_err, &jerr, &jlp);
    expect_true("block chunk_reduce mid-chunk reject both throw",
                irc != 0 && jrc != 0);
    expect_true("block chunk_reduce mid-chunk reject same error", ierr == jerr);
    expect_true("block chunk_reduce mid-chunk reject same lp",
                same_value(ilp, jlp));
  }

  // Guarded Extract shorter than trip count (fails contig_checks): 128-trip
  // kForBlock | kForChunkReduce loop guarded by iv < 64 adding a[iv] from a
  // 64-element array [1e16, 1, -1e16, 0, ...] must preserve 64-lane chunk
  // reduction (lp == 1.0) on both interpreter and JIT (via fallback).
  {
    Model M_g;
    Builder b(M_g.m);
    M_g.lp = b.begin_function(FunctionRole::LogProb);
    const ValueId arr = b.param(Type::vec(64));
    const ValueId c64 = b.constant_i32(64);
    b.for_loop(b.constant_i32(0), b.constant_i32(127), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId in_range = b.cmp(CmpOp::Lt, iv, c64);
                 b.if_else(
                     in_range,
                     [&]() {
                       b.target_add(b.extract(arr, {iv}));
                       return std::vector<ValueId>{};
                     },
                     [&]() { return std::vector<ValueId>{}; });
                 return std::vector<ValueId>{};
               });
    const OpId for_oi = M_g.m.region(M_g.m.functions[M_g.lp].body).ops.back();
    M_g.m.or_op_law(for_oi, kForBlock | kForChunkReduce);
    layout_values(M_g.m);
    expect_true("guarded contig chunk_reduce is block-planner eligible",
                plan_block_loop(M_g.m, M_g.m.functions[M_g.lp],
                                M_g.m.op(for_oi).first_region, nullptr));
    M_g.ad.fwd_fn = M_g.lp;
    std::vector<double> gx(64, 0.0);
    gx[0] = 1e16;
    gx[1] = 1.0;
    gx[2] = -1e16;
    auto run_g = [&](const std::shared_ptr<const JitRunner>& jit,
                     double* out_lp) {
      SiteStorage storage(M_g.m);
      EvalState eval;
      IrFrame f;
      std::vector<double> vals((size_t)M_g.m.n_vals, 0.0);
      prefill_frame(M_g.m, vals);
      f.vals = vals.data();
      f.n_vals = M_g.m.n_vals;
      storage.bind(M_g.m, f, eval);
      JitRunner::bind_sites(M_g.m, f);
      const int64_t off = M_g.m.val_offset[arr.v];
      for (size_t k = 0; k < gx.size(); ++k) vals[(size_t)off + k] = gx[k];
      const int rc =
          jit ? jit->run(M_g.m, M_g.lp, f) : interpret(M_g.m, M_g.lp, f);
      *out_lp = f.lp;
      return rc;
    };
    const auto code_g = compile(M_g, "guarded contig chunk_reduce");
    double ilp = 0.0, jlp = 0.0;
    const int irc = run_g(nullptr, &ilp);
    const int jrc =
        code_g->compiled() ? run_g(code_g, &jlp) : run_g(nullptr, &jlp);
    expect_true("guarded contig chunk_reduce rc == 0", irc == 0 && jrc == 0);
    expect_true("guarded contig chunk_reduce interp lp == 1.0",
                same_value(ilp, 1.0));
    expect_true("guarded contig chunk_reduce interp == jit",
                same_value(ilp, jlp));
  }
}

// While loop carrying two wide (L = 40 > 16) vectors swapped each trip,
// exercising h_copy_parallel on While yields and reverse AD.
void test_while_parallel_yield_wide() {
  constexpr int W = 40;
  auto M = make([&](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    std::vector<double> ramp((size_t)W);
    for (int k = 0; k < W; ++k) ramp[(size_t)k] = (k + 1) * 0.1;
    const ValueId a0 = b.binary(BinaryOp::Mul, b.broadcast(th, Type::vec(W)),
                                b.constant_vec(ramp));
    const ValueId b0 = b.binary(BinaryOp::Mul, a0, b.constant(2.0));
    const auto out = b.while_loop(
        {b.constant_i32(0), a0, b0},
        [&](const std::vector<ValueId>& c) {
          return std::make_pair(b.cmp(CmpOp::Lt, c[0], b.constant_i32(5)),
                                std::vector<ValueId>{c[0], c[2], c[1]});
        },
        [&](const std::vector<ValueId>& f) {
          const ValueId ni = b.binary(BinaryOp::IAdd, f[0], b.constant_i32(1));
          return std::vector<ValueId>{ni, f[1], f[2]};
        });
    b.target_add(b.binary(BinaryOp::Mul, b.reduce(ReduceOp::Sum, out[1]),
                          b.constant(3.0)));
    b.target_add(b.reduce(ReduceOp::Sum, out[2]));
  });
  same_on_jit("while parallel yield w=40", *M, {0.75});
}

// OpKind::Rng in a WriteArray function, and non-fill-once OpKind::Arg inside a
// loop.
void test_rng_and_non_fill_once_arg() {
  // 1. OpKind::Rng via a deterministic kernel site.
  static auto det_rng =
      +[](KernelCtx& ctx) { ctx.out.data[0] = ctx.in[0].data[0] * 2.0 + 0.5; };
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId p = b.param(Type::scalar(), false, false);
    KernelSite s;
    s.n_in = 1;
    s.forward = det_rng;
    s.may_throw = false;
    s.in_len[0] = 1;
    s.out_len = 1;
    const uint32_t sid = b.add_site(std::move(s));
    const ValueId draw = b.rng(sid, {p}, {Type::scalar()})[0];
    b.set_results({draw});
    lower_to_core(m);
    layout_values(m);
    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.plain = fn;
    const auto code = JitRunner::compile(m, e, policy, "rng_op");
    expect_true("rng compiles: " + code->fallback(), code->compiled());
    if (code->compiled()) {
      expect_true("rng runs natively", code->runs_native(fn));
      auto run_fn = [&](const std::shared_ptr<const JitRunner>& jit) {
        SiteStorage storage(m);
        EvalState eval;
        IrFrame f;
        std::vector<double> vals((size_t)m.n_vals, 0.0);
        prefill_frame(m, vals);
        f.vals = vals.data();
        f.n_vals = m.n_vals;
        storage.bind(m, f, eval);
        JitRunner::bind_sites(m, f);
        vals[(size_t)m.val_offset[p.v]] = 3.25;
        const int rc = jit ? jit->run(m, fn, f) : interpret(m, fn, f);
        expect_true("rng rc == 0", rc == 0);
        return vals[(size_t)m.val_offset[draw.v]];
      };
      const double want = run_fn(nullptr);
      const double got = run_fn(code);
      expect_true("rng exact value",
                  same_bits(want, 7.0) && same_bits(got, want));
    }
  }

  // 2. Non-fill-once OpKind::Arg inside a For loop (also exercising Data).
  {
    Module m;
    Builder b(m);
    m.data_pool = {2.5, 4.5};
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar());
    const auto out =
        b.for_loop(b.constant_i32(1), b.constant_i32(4), {b.constant(0.0)},
                   [&](ValueId, const std::vector<ValueId>& c) {
                     // Emit a nested OpKind::Arg referencing data_pool[1] (aux
                     // = 1).
                     const ValueId d =
                         b.emit1(OpKind::Arg, 0, {}, Type::scalar(), /*aux=*/1);
                     return std::vector<ValueId>{b.binary(
                         BinaryOp::Add, c[0], b.binary(BinaryOp::Mul, p, d))};
                   });
    b.target_add(out[0]);
    layout_values(m);
    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.plain = fn;
    const auto code = JitRunner::compile(m, e, policy, "non_fill_once_arg");
    expect_true("non_fill_once_arg compiles: " + code->fallback(),
                code->compiled());
    if (code->compiled()) {
      expect_true("non_fill_once_arg runs natively", code->runs_native(fn));
      auto run_fn = [&](const std::shared_ptr<const JitRunner>& jit) {
        SiteStorage storage(m);
        EvalState eval;
        IrFrame f;
        std::vector<double> vals((size_t)m.n_vals, 0.0);
        prefill_frame(m, vals);
        f.vals = vals.data();
        f.n_vals = m.n_vals;
        storage.bind(m, f, eval);
        JitRunner::bind_sites(m, f);
        vals[(size_t)m.val_offset[p.v]] = 2.0;
        const int rc = jit ? jit->run(m, fn, f) : interpret(m, fn, f);
        expect_true("non_fill_once_arg rc == 0", rc == 0);
        return f.lp;
      };
      const double want = run_fn(nullptr);
      const double got = run_fn(code);
      expect_true("non_fill_once_arg exact lp",
                  same_bits(want, 36.0) && same_bits(got, want));
    }
  }
}

// Cold Print, Reject, FatalError, CheckIndex, Cast::ToI32 overflow,
// kAdjZeroRange, and explicit TapePushBit/Trip + underflow.
void test_inline_unary_pullback_edges() {
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const struct Case {
    const char* name;
    UnaryOp op;
    std::vector<double> vals;
    std::vector<double> seeds;
    bool skip_vec_block;
  } cases[] = {
      {"sqrt",
       UnaryOp::Sqrt,
       {0.0, 1e-300, 0.25, 1.0, 4.0, 1e200, inf, 9.0},
       {1.0, -2.0, 0.5, 3.0, -0.25, 1.0, 2.0, 0.0},
       false},
      {"inv",
       UnaryOp::Inv,
       {0.0, -0.0, 1e-200, 1e200, 0.5, -2.0, inf, qnan},
       {0.0, 1.0, 1.0, 1.0, -3.0, 2.0, 1.0, 1.0},
       false},
      {"fabs",
       UnaryOp::Fabs,
       {-2.0, -0.0, 0.0, 3.0, -1e-300, 1e300, inf, qnan},
       {1.5, 2.0, -2.0, 3.0, 1.0, -1.0, 0.5, 1.0},
       false},
      {"log1p",
       UnaryOp::Log1p,
       {-0.5, -1e-12, 0.0, 1e-12, 1.0, 10.0, 1e20, 0.25},
       {1.0, -1.0, 2.0, 0.5, -3.0, 4.0, 1.0, 0.25},
       false},
      {"tan",
       UnaryOp::Tan,
       {-1.2, -0.5, -0.0, 0.0, 0.5, 0.7, 1.2, 0.1},
       {1.0, -2.0, 0.5, 3.0, -0.5, 1.5, 2.0, -1.0},
       false},
      {"logit",
       UnaryOp::Logit,
       {0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.3},
       {1.0, -1.0, 0.5, 2.0, -3.0, 1.5, 0.25, -0.5},
       false},
      {"inv_logit",
       UnaryOp::InvLogit,
       {-20.0, -1.0, 0.0, 0.74, 0.75, 0.76, 20.0, 750.0},
       {1.0, 2.0, -1.5, 3.0, 1.0, -2.0, 4.0, 5.0},
       true},
      {"log1m",
       UnaryOp::Log1m,
       {-2.0, -0.5, -0.0, 0.0, 0.5, 0.99, 0.25, qnan},
       {1.0, -1.0, 2.0, 0.5, -3.0, 4.0, -0.25, 1.0},
       false},
      {"atan",
       UnaryOp::Atan,
       {-1e200, -10.0, -1.0, 0.0, 1.0, 10.0, 1e200, inf},
       {1.0, -1.0, 2.0, 3.0, -2.0, 0.5, 1.0, 1.0},
       false},
      {"asin",
       UnaryOp::Asin,
       {-0.99, -0.5, -0.0, 0.0, 0.5, 0.99, 1.0, qnan},
       {1.0, -2.0, 0.5, 3.0, -0.5, 1.5, 2.0, 1.0},
       false},
      {"acos",
       UnaryOp::Acos,
       {-0.99, -0.5, -0.0, 0.0, 0.5, 0.99, 1.0, qnan},
       {1.0, -2.0, 0.5, 3.0, -0.5, 1.5, 2.0, 1.0},
       false},
      {"expm1",
       UnaryOp::Expm1,
       {-100.0, -0.7, -std::log(2.0), -0.5, -0.0, 0.0, 1.0, qnan},
       {1.0, -2.0, 0.5, 3.0, -1.5, 2.0, 0.25, 1.0},
       true},
      {"phi",
       UnaryOp::Phi,
       {-10.0, -2.0, -0.0, 0.0, 1.0, 5.0, 40.0, -40.0},
       {1.0, -1.0, 2.0, 0.5, -3.0, 1.5, 2.0, 1.0},
       true},
      {"inv_phi",
       UnaryOp::InvPhi,
       {1e-6, 0.01, 0.1, 0.25, 0.5, 0.9, 0.99, 1.0 - 1e-6},
       {1.0, -1.0, 2.0, 0.5, -3.0, 1.5, 0.25, -0.5},
       true},
      {"log1p_exp",
       UnaryOp::Log1pExp,
       {-800.0, -700.0, -10.0, -0.0, 0.0, 10.0, 700.0, 800.0},
       {1.0, -1.0, 2.0, 0.5, -3.0, 1.5, 0.25, -0.5},
       true},
  };
  for (const Case& c : cases) {
    // Scalar (exercises Emitter::unary_pullback_into).
    for (size_t i = 0; i < c.vals.size(); ++i) {
      auto M = make([&](Builder& b) {
        b.module().data_pool = {c.seeds[i]};
        const ValueId p = b.param(Type::scalar());
        const ValueId t = b.data(Type::scalar(), 0);
        b.target_add(b.binary(BinaryOp::Mul, t, b.unary(c.op, p)));
      });
      same_on_jit(std::string("inline pb scalar ") + c.name + "[" +
                      std::to_string(i) + "]",
                  *M, {c.vals[i]});
    }
    // Vector (exercises VecLower::adj_unary_rule and inline_unary).
    const int n = (int)c.vals.size();
    auto Mv = make([&](Builder& b) {
      b.module().data_pool = c.seeds;
      const ValueId p = b.param(Type::vec(n));
      const ValueId t = b.data(Type::vec(n), 0);
      b.target_add(b.reduce(ReduceOp::Sum,
                            b.binary(BinaryOp::Mul, t, b.unary(c.op, p))));
    });
    same_on_jit(std::string("inline pb vec ") + c.name, *Mv, c.vals);

    // Block loop (exercises BlockGen inline_unary_pb fused SIMD path).
    if (!c.skip_vec_block) {
      constexpr int m = 64;
      std::vector<double> mv(m), ms(m);
      for (int i = 0; i < m; ++i) {
        mv[(size_t)i] = c.vals[(size_t)(i % n)];
        ms[(size_t)i] = c.seeds[(size_t)(i % n)];
      }
      auto Mb = make([&](Builder& b) {
        b.module().data_pool = ms;
        const ValueId p = b.param(Type::vec(m));
        const ValueId t = b.data(Type::vec(m), 0);
        const ValueId sum = b.for_loop(
            b.constant_i32(0), b.constant_i32(m - 1), {b.constant(0.0)},
            [&](ValueId i, const std::vector<ValueId>& acc) {
              const ValueId pi = b.extract(p, {i});
              const ValueId ti = b.extract(t, {i});
              return std::vector<ValueId>{
                  b.binary(BinaryOp::Add, acc[0],
                           b.binary(BinaryOp::Mul, ti, b.unary(c.op, pi)))};
            })[0];
        b.target_add(sum);
      });
      same_on_jit(std::string("inline pb block ") + c.name, *Mb, mv);
    }
  }
  // Pure-math kCallNoMem loop: verifies LICM/GVN stays bit-exact when
  // pure math calls (lgamma, erfc, pow) sit inside a carried loop.
  auto Ml = make([&](Builder& b) {
    const ValueId p = b.param(Type::scalar());
    const ValueId q = b.param(Type::scalar());
    const auto out = b.for_loop(
        b.constant_i32(1), b.constant_i32(16), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& acc) {
          const ValueId fi = b.cast(CastOp::ToF64, i);
          const ValueId lg =
              b.unary(UnaryOp::Lgamma, b.binary(BinaryOp::Add, p, fi));
          const ValueId er = b.unary(
              UnaryOp::Erfc, b.binary(BinaryOp::Mul, q, b.constant(0.1)));
          const ValueId term = b.binary(BinaryOp::Add, lg, er);
          return std::vector<ValueId>{b.binary(BinaryOp::Add, acc[0], term)};
        });
    b.target_add(out[0]);
  });
  same_on_jit("nomem pure math loop", *Ml, {1.75, 0.4});
}

void test_cold_messages_and_errors() {
  // 1. Print with print_sink parity.
  {
    auto M = make([&](Builder& b) {
      const ValueId p = b.param(Type::scalar());
      b.print("val=", {p});
      b.target_add(p);
    });
    const auto code = compile(*M, "print_msg");
    expect_true("print compiles: " + code->fallback(), code->compiled());
    if (code->compiled()) {
      auto run_print = [&](const std::shared_ptr<const JitRunner>& jit) {
        SiteStorage storage(M->m);
        EvalState eval;
        IrFrame f;
        std::string sink;
        std::vector<double> vals((size_t)M->m.n_vals, 0.0);
        prefill_frame(M->m, vals);
        f.vals = vals.data();
        f.n_vals = M->m.n_vals;
        f.print_sink = &sink;
        storage.bind(M->m, f, eval);
        JitRunner::bind_sites(M->m, f);
        vals[(size_t)
                 M->m.val_offset[M->m.functions[M->ad.fwd_fn].params[0].v]] =
            3.5;
        const int rc = jit ? jit->run(M->m, M->ad.fwd_fn, f)
                           : interpret(M->m, M->ad.fwd_fn, f);
        expect_true("print rc == 0", rc == 0);
        return sink;
      };
      const std::string want = run_print(nullptr);
      const std::string got = run_print(code);
      expect_true("print sink matches (" + got + ")",
                  !want.empty() && got == want);
    }
  }

  // 2. Reject and FatalError after target_add (check exact message & frame.lp).
  {
    auto M_rej = make([&](Builder& b) {
      const ValueId p = b.param(Type::scalar());
      b.target_add(b.binary(BinaryOp::Mul, p, b.constant(2.0)));
      b.reject("bad param ", {p});
    });
    same_throw_on_jit("cold reject", *M_rej, {1.5}, true);

    auto M_fat = make([&](Builder& b) {
      const ValueId p = b.param(Type::scalar());
      b.target_add(b.binary(BinaryOp::Mul, p, b.constant(3.0)));
      b.fatal_error("fatal param ", {p});
    });
    same_throw_on_jit("cold fatal_error", *M_fat, {2.5}, true);
  }

  // 3. CheckIndex (with label) and CastOp::ToI32 out-of-range throws.
  {
    auto M_chk = make([&](Builder& b) {
      const ValueId p = b.param(Type::scalar());
      b.target_add(p);
      const ValueId i = b.cast(CastOp::ToI32, p);
      (void)b.check_index(i, 5, "vector[uni] indexing");
    });
    same_throw_on_jit("check_index labeled oob", *M_chk, {6.0}, true);
    same_throw_on_jit("cast_to_i32 overflow", *M_chk, {1e20}, true);
  }

  // 4. Explicit TapePushBit/TapePopBit, TapePushTrip/TapePopTrip, and
  // kAdjZeroRange (normal & OOB throw).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    const ValueId x = b.param(Type::vec(6));
    const ValueId lo = b.param(Type::scalar(), false, false);
    const ValueId hi = b.param(Type::scalar(), false, false);
    // Push a bit and a trip, then pop them back.
    b.emit(OpKind::TapePushBit, 0, {b.constant_i32(1)}, {});
    b.emit(OpKind::TapePushTrip, 0, {b.constant_i32(7)}, {});
    const ValueId bit =
        b.emit1(OpKind::TapePopBit, 0, {}, Type::scalar(Elem::I32));
    const ValueId trip =
        b.emit1(OpKind::TapePopTrip, 0, {}, Type::scalar(Elem::I32));
    // Seed x adjoint, zero [lo..hi], read back via AdjRead.
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole,
           {x, b.constant_vec({1, 2, 3, 4, 5, 6})}, {});
    b.emit(OpKind::AdjZero, 0,
           {x, b.cast(CastOp::ToI32, lo), b.cast(CastOp::ToI32, hi)}, {}, 0,
           kAdjZeroRange);
    const ValueId r = b.emit1(OpKind::AdjRead, 0, {x}, Type::vec(6));
    b.target_add(b.binary(BinaryOp::Add, b.reduce(ReduceOp::Sum, r),
                          b.binary(BinaryOp::Add, b.cast(CastOp::ToF64, bit),
                                   b.cast(CastOp::ToF64, trip))));
    // Build adjoint cell for x manually.
    m.functions[fn].val_to_adj_cell.assign(m.types.size(), kNone);
    m.functions[fn].val_to_adj_cell[x.v] = 0;
    m.functions[fn].adj_cell_offset = {0};
    m.functions[fn].n_adj_cells = 1;
    m.functions[fn].n_adj = 6;
    lower_to_core(m);
    layout_values(m);

    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.plain = fn;
    const auto code = JitRunner::compile(m, e, policy, "tape_and_adj_range");
    expect_true("tape_and_adj_range compiles: " + code->fallback(),
                code->compiled());
    if (code->compiled()) {
      expect_true("tape_and_adj_range runs natively", code->runs_native(fn));
      auto run_case = [&](double lo_v, double hi_v, bool expect_err) {
        auto run_one = [&](const std::shared_ptr<const JitRunner>& jit,
                           double* out_lp, std::string* err) {
          SiteStorage storage(m);
          EvalState eval;
          IrFrame f;
          std::vector<double> vals((size_t)m.n_vals, 0.0);
          prefill_frame(m, vals);
          std::vector<double> adj(6, 0.0);
          f.vals = vals.data();
          f.n_vals = m.n_vals;
          f.adj = adj.data();
          f.n_adj = 6;
          storage.bind(m, f, eval);
          JitRunner::bind_sites(m, f);
          vals[(size_t)m.val_offset[lo.v]] = lo_v;
          vals[(size_t)m.val_offset[hi.v]] = hi_v;
          const int rc = jit ? jit->run(m, fn, f) : interpret(m, fn, f);
          *out_lp = f.lp;
          if (rc != 0 && f.exception) {
            try {
              std::rethrow_exception(f.exception);
            } catch (const std::exception& ex) {
              *err = ex.what();
            }
          }
          return rc;
        };
        double ilp = 0, jlp = 0;
        std::string ierr, jerr;
        const int irc = run_one(nullptr, &ilp, &ierr);
        const int jrc = run_one(code, &jlp, &jerr);
        if (expect_err) {
          expect_true("adj_range oob both fail", irc != 0 && jrc != 0);
          expect_true("adj_range oob same msg", ierr == jerr);
        } else {
          expect_true("adj_range ok", irc == 0 && jrc == 0);
          expect_true("adj_range same lp", same_bits(ilp, jlp));
        }
      };
      run_case(2.0, 4.0, false);  // zeroes indices 2..4 -> sum = 1+5+6+1+7 = 20
      run_case(5.0, 2.0, false);  // empty range -> sum = 21+1+7 = 29
      run_case(2.0, 8.0, true);   // hi > 6 -> throws out_of_range
    }
  }
}

void test_inline_extremum_and_pow_pb() {
  const double inf = std::numeric_limits<double>::infinity();
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> as = {-2.0, -0.0, +0.0, 1.5, qnan, qnan, 3.0, 1.0};
  const std::vector<double> bs = {1.0, +0.0, -0.0, 1.5, 2.0, qnan, qnan, 1.0};
  const std::vector<double> ts = {1.0, -2.0, 3.0, 0.5, -1.5, 2.0, 4.0, -0.5};
  for (BinaryOp bo : {BinaryOp::Fmax, BinaryOp::Fmin}) {
    for (uint8_t law : {uint8_t{0}, uint8_t{1}, uint8_t{3}}) {
      for (size_t i = 0; i < as.size(); ++i) {
        auto Ms = make([&](Builder& b) {
          b.module().data_pool = {ts[i], bs[i]};
          const ValueId p = b.param(Type::scalar());
          const ValueId q =
              law == 1 ? b.data(Type::scalar(), 1) : b.param(Type::scalar());
          const ValueId t = b.data(Type::scalar(), 0);
          b.target_add(b.binary(BinaryOp::Mul, t, b.binary(bo, p, q, law)));
        });
        same_on_jit(std::string("ext scalar ") +
                        (bo == BinaryOp::Fmax ? "fmax" : "fmin") + " law=" +
                        std::to_string(law) + "[" + std::to_string(i) + "]",
                    *Ms,
                    law == 1 ? std::vector<double>{as[i]}
                             : std::vector<double>{as[i], bs[i]});
      }
    }
    const int n = (int)as.size();
    auto Mv = make([&](Builder& b) {
      b.module().data_pool = ts;
      const ValueId p = b.param(Type::vec(n));
      const ValueId q = b.param(Type::vec(n));
      const ValueId t = b.data(Type::vec(n), 0);
      b.target_add(b.reduce(ReduceOp::Sum,
                            b.binary(BinaryOp::Mul, t, b.binary(bo, p, q, 3))));
    });
    std::vector<double> both = as;
    both.insert(both.end(), bs.begin(), bs.end());
    same_on_jit(
        std::string("ext vec ") + (bo == BinaryOp::Fmax ? "fmax" : "fmin"), *Mv,
        both);
  }
  // Scalar Pow pullback edges incl. a == 0, subnormal, and ca == cb aliasing.
  const std::pair<double, double> pcases[] = {{2.0, 3.0},  {0.5, 2.0},
                                              {0.0, 2.0},  {1e-300, 2.0},
                                              {1.5, -1.0}, {3.0, inf}};
  for (size_t i = 0; i < std::size(pcases); ++i) {
    auto Mp = make([&](Builder& b) {
      const ValueId p = b.param(Type::scalar());
      const ValueId q = b.param(Type::scalar());
      b.target_add(b.binary(BinaryOp::Pow, p, q));
    });
    same_on_jit("scalar pow pb[" + std::to_string(i) + "]", *Mp,
                {pcases[i].first, pcases[i].second});
  }
  auto Malias = make([&](Builder& b) {
    const ValueId p = b.param(Type::scalar());
    b.target_add(b.binary(BinaryOp::Pow, p, p));
  });
  same_on_jit("scalar pow pb alias", *Malias, {2.5});
}

}  // namespace

// Regression: emit_unary_chunk_fast() must not read an uninitialized p.iv bank
// tile when a 64-lane block loop evaluates exp(iv) directly on the loop index.
void test_exp_of_iv_block_loop() {
  auto M = make([&](Builder& b) {
    const ValueId scale = b.param(Type::scalar());
    b.for_loop(b.constant_i32(1), b.constant_i32(64), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId fiv = b.cast(CastOp::ToF64, iv);
                 const ValueId e = b.unary(UnaryOp::Exp, fiv);
                 b.target_add(b.binary(BinaryOp::Mul, e, scale));
                 return std::vector<ValueId>{};
               });
  });
  const OpId for_oi = M->m.region(M->m.functions[M->lp].body).ops.back();
  M->m.or_op_law(for_oi, kForBlock);
  layout_values(M->m);
  expect_true("exp(iv) block loop is block-planner eligible",
              plan_block_loop(M->m, M->m.functions[M->lp],
                              M->m.op(for_oi).first_region, nullptr));
  M->ad.fwd_fn = M->lp;

  const auto code = compile(*M, "exp(iv) block loop");
  expect_true("exp(iv) block loop compiles: " + code->fallback(),
              code->compiled());
  if (!code->compiled()) return;
  expect_true("exp(iv) block loop runs native", code->runs_native(M->lp));

  auto run_lp = [&](const std::shared_ptr<const JitRunner>& jit, double* out) {
    SiteStorage storage(M->m);
    EvalState eval;
    IrFrame f;
    std::vector<double> vals((size_t)M->m.n_vals, 0.0);
    prefill_frame(M->m, vals);
    f.vals = vals.data();
    f.n_vals = M->m.n_vals;
    storage.bind(M->m, f, eval);
    JitRunner::bind_sites(M->m, f);
    const ValueId p = M->m.functions[M->lp].params[0];
    vals[(size_t)M->m.val_offset[p.v]] = 1e-28;
    const int rc = jit ? jit->run(M->m, M->lp, f) : interpret(M->m, M->lp, f);
    *out = f.lp;
    return rc;
  };
  double ilp = 0.0, jlp = 0.0;
  const int irc = run_lp(nullptr, &ilp);
  const int jrc = run_lp(code, &jlp);
  expect_true("exp(iv) block loop rc == 0", irc == 0 && jrc == 0);
  double ref = 0.0;
  for (int i = 1; i <= 64; ++i) ref += std::exp((double)i) * 1e-28;
  expect_true("exp(iv) block loop interp matches ref",
              std::fabs(ilp - ref) <= 1e-12 * std::fabs(ref));
  expect_true("exp(iv) block loop jit matches ref",
              std::fabs(jlp - ref) <= 1e-12 * std::fabs(ref));
}

// Bit-exact interp == JIT parity across every unary op governed by
// BlockMathPolicy (Exp, Log, Log1p, Log1m) in a 64-lane kForBlock loop.
void test_block_math_policy_unary_parity() {
  constexpr int N = 64;
  struct OpCase {
    const char* name;
    UnaryOp op;
    double lo;
    double hi;
  };
  const OpCase ops[] = {
      {"Exp", UnaryOp::Exp, -3.5, 3.5},
      {"Log", UnaryOp::Log, 0.05, 8.0},
      {"Log1p", UnaryOp::Log1p, 0.0, 1.0},
      {"Log1m", UnaryOp::Log1m, -0.8, 0.9},
  };
  for (const OpCase& oc : ops) {
    auto M = make([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N));
      b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId xi = b.extract(x, {iv});
                   b.target_add(b.unary(oc.op, xi));
                   return std::vector<ValueId>{};
                 });
    });
    const OpId for_oi = M->m.region(M->m.functions[M->lp].body).ops.back();
    M->m.or_op_law(for_oi, kForBlock);
    AdOptions aopt;
    aopt.joint = true;
    M->ad = build_reverse_ad(M->m, M->lp, aopt);
    lower_to_core(M->m);
    const std::string tag = std::string("block_math_policy ") + oc.name;
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries en;
    en.fwd = M->ad.fwdbwd_fn;
    const auto code = JitRunner::compile(M->m, en, pol, tag.c_str());
    expect_true(tag + " compiles: " + (code ? code->fallback() : "null"),
                code && code->compiled());
    if (!code || !code->compiled()) continue;
    expect_true(tag + " runs native", code->runs_native(M->ad.fwdbwd_fn));
    std::vector<double> pt(N);
    for (int i = 0; i < N; ++i)
      pt[(size_t)i] = oc.lo + (oc.hi - oc.lo) * ((double)i / (double)(N - 1));
    auto eval = [&](const std::shared_ptr<const JitRunner>& jit,
                    std::vector<double>& g) {
      SiteStorage storage(M->m);
      EvalState eval_state;
      IrFrame f;
      std::vector<double> vals((size_t)M->m.n_vals, 0.0);
      std::vector<double> adj((size_t)M->m.functions[M->ad.fwdbwd_fn].n_adj,
                              0.0);
      prefill_frame(M->m, vals);
      f.vals = vals.data();
      f.n_vals = M->m.n_vals;
      f.adj = adj.data();
      f.lp_adj = 1.0;
      storage.bind(M->m, f, eval_state);
      JitRunner::bind_sites(M->m, f);
      const ValueId p = M->m.functions[M->ad.fwdbwd_fn].params[0];
      std::memcpy(vals.data() + M->m.val_offset[p.v], pt.data(),
                  (size_t)N * sizeof(double));
      const int rc = jit ? jit->run(M->m, M->ad.fwdbwd_fn, f)
                         : interpret(M->m, M->ad.fwdbwd_fn, f);
      expect_true(tag + (jit ? " jit" : " interp") + " rc == 0", rc == 0);
      g.resize(N);
      const uint32_t cell =
          M->m.functions[M->ad.fwdbwd_fn].val_to_adj_cell[p.v];
      std::memcpy(
          g.data(),
          adj.data() + M->m.functions[M->ad.fwdbwd_fn].adj_cell_offset[cell],
          (size_t)N * sizeof(double));
      return f.lp;
    };
    std::vector<double> gi, gj;
    const double ilp = eval(nullptr, gi);
    const double jlp = eval(code, gj);
    expect_true(tag + " lp interp==JIT", std::memcmp(&ilp, &jlp, 8) == 0);
    expect_true(tag + " grad interp==JIT",
                std::memcmp(gi.data(), gj.data(), (size_t)N * 8) == 0);
  }
}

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
      {"log_diff_exp_edges", test_log_diff_exp_edges},
      {"inv_cloglog_edges", test_inv_cloglog_edges},
      {"ordinal_table_edges", test_ordinal_table_edges},
      {"special_fn_parity_and_rejections",
       test_special_fn_parity_and_rejections},
      {"select_wide", test_select_wide},
      {"multi_index_ops", test_multi_index_ops},
      {"insert_vec_and_save_old", test_insert_vec_and_save_old},
      {"scatter_add_and_gather_from", test_scatter_add_and_gather_from},
      {"compensated_ad_variants", test_compensated_ad_variants},
      {"block_chunk_reduce", test_block_chunk_reduce},
      {"while_parallel_yield_wide", test_while_parallel_yield_wide},
      {"rng_and_non_fill_once_arg", test_rng_and_non_fill_once_arg},
      {"cold_messages_and_errors", test_cold_messages_and_errors},
      {"inline_unary_pullback_edges", test_inline_unary_pullback_edges},
      {"inline_extremum_and_pow_pb", test_inline_extremum_and_pow_pb},
      {"exp_of_iv_block_loop", test_exp_of_iv_block_loop},
      {"block_math_policy_unary_parity", test_block_math_policy_unary_parity},
  };
  for (const auto& c : cases) {
    const int before = failures;
    c.second();
    std::printf("%s %s\n", failures == before ? "ok  " : "FAIL", c.first);
  }
  return finish("test_stanli_jit");
}
