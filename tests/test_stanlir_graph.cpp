// The outer graph as one StanLIR program (stanli/stanlir_lower_graph.hpp).
//
// For a hand-built graph, four ways of running it must produce the same
// bits: the dispatch plan and the StanLIR interpreter, each over the
// lowering with native ops and over the lowering where every op is a
// CallKernel leaf. The leaf lowering calls exactly the kernels that the
// executor called before StanLIR ran the outer graph, so it is the reference
// for the other three. The hand-built cases cover each native op family at
// edge values, the evaluation modes, the reverse gate, exceptions in both
// sweeps, copies on several threads, and shared data. compile_model lowers
// MIR straight to a whole-model program instead (Graph::direct), so the
// fixture sweep runs every MIR fixture with data through the executor and
// through an interpreter of that program, gradient and write_array alike.
#include "density_ops.hpp"
#include "env_helpers.hpp"
#include "expect.hpp"
#include "stanlir_census.hpp"

#include <stan/math/rev.hpp>
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/graph.hpp>
#include <stanli/optable.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/stanlir_lower_graph.hpp>
#include <stanli/stanlir_parfor.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/threading.hpp>
#include <stanli/rng_draw.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <typeinfo>
#include <vector>

using namespace stanli;

namespace {

const double kInf = std::numeric_limits<double>::infinity();
const double kNan = std::numeric_limits<double>::quiet_NaN();

// One evaluation: its value and gradient, or the exception it threw.
struct Outcome {
  bool threw = false;
  std::string type;
  std::string what;
  std::vector<double> values;  // the result, then the gradient
};

bool same(const Outcome& a, const Outcome& b) {
  if (a.threw != b.threw || a.type != b.type || a.what != b.what ||
      a.values.size() != b.values.size())
    return false;
  for (size_t i = 0; i < a.values.size(); ++i)
    if (!same_bits(a.values[i], b.values[i]) &&
        !both_nan(a.values[i], b.values[i]))
      return false;
  return true;
}

std::string describe(const Outcome& o) {
  if (o.threw) return o.type + ": " + o.what;
  std::ostringstream s;
  s.precision(17);
  for (double v : o.values) s << v << ' ';
  return s.str();
}

void expect_same(const std::string& what, const Outcome& got,
                 const Outcome& want) {
  if (same(got, want)) return;
  ++failures;
  std::printf("FAIL %s\n  got  %s\n  want %s\n", what.c_str(),
              describe(got).c_str(), describe(want).c_str());
}

template <class F>
Outcome capture(F&& f) {
  Outcome o;
  try {
    f(o.values);
  } catch (const std::exception& e) {
    o.threw = true;
    o.type = typeid(e).name();
    o.what = e.what();
    o.values.clear();
  }
  return o;
}

// A second runner of an executor's graph, lowered with or without native
// ops, over a copy of the executor's data.
struct Twin {
  std::shared_ptr<const ir::StanLirProgram> program;
  std::unique_ptr<ir::StanLirRunner> runner;
  ir::GraphRunner* run = nullptr;
  std::vector<double> data;

  Twin(const Executor& ex, bool natives) {
    const Graph& g = ex.graph();
    ir::GraphLowerOptions opt;
    opt.native_ops = natives;
    program = ir::lower_graph(g, {}, opt);
    runner = std::make_unique<ir::StanLirRunner>(program, false);
    run = runner->graph_runner();
    const ir::GraphProgram& p = *program->graph;
    data.assign((size_t)p.n_data, 0.0);
    for (size_t s = 0; s < g.slots.size(); ++s)
      if (p.data_offsets[s] >= 0)
        std::memcpy(data.data() + p.data_offsets[s], ex.value_ptr((int)s),
                    sizeof(double) * (size_t)g.slots[s].len);
    run->bind(data.data(), {});
  }

  size_t natives() const { return program->graph->n_native; }

  Outcome gradient(const std::vector<double>& q) {
    return capture([&](std::vector<double>& out) {
      std::copy(q.begin(), q.end(), run->values());
      EvalState state;
      state.unit_reverse_follows = true;
      out.assign(q.size() + 1, 0.0);
      out[0] = run->run_gradient(state, out.data() + 1);
    });
  }
  Outcome value_only(const std::vector<double>& q) {
    return capture([&](std::vector<double>& out) {
      std::copy(q.begin(), q.end(), run->values());
      EvalState state;
      state.values_only = true;
      run->run_forward(state);
      out = {run->slot_data(program->graph->graph.result_slot)[0]};
    });
  }
  // A forward-only graph: every written slot after a run with `seed`.
  Outcome write_array(const std::vector<double>& q, unsigned seed,
                      const std::vector<CompiledModel::ParamView>& cols) {
    return capture([&](std::vector<double>& out) {
      std::copy(q.begin(), q.end(), run->values());
      WaRng rng(seed);
      EvalState state;
      state.wa_rng = &rng;
      state.no_reverse = true;
      run->run_forward(state);
      for (const auto& c : cols)
        out.insert(out.end(), run->slot_data(c.slot),
                   run->slot_data(c.slot) + c.len);
    });
  }
};

Outcome executor_gradient(Executor& ex, const std::vector<double>& q) {
  return capture([&](std::vector<double>& out) {
    std::copy(q.begin(), q.end(), ex.params_data());
    out.assign(q.size() + 1, 0.0);
    out[0] = ex.gradient(out.data() + 1);
  });
}

Outcome executor_value_only(Executor& ex, const std::vector<double>& q) {
  return capture([&](std::vector<double>& out) {
    std::copy(q.begin(), q.end(), ex.params_data());
    out = {ex.forward_value_only()};
  });
}

Outcome executor_write_array(Executor& ex, const std::vector<double>& q,
                             unsigned seed,
                             const std::vector<CompiledModel::ParamView>& c) {
  return capture([&](std::vector<double>& out) {
    std::copy(q.begin(), q.end(), ex.params_data());
    WaRng rng(seed);
    ex.run_forward_only(EvalState{&rng});
    for (const auto& v : c) {
      const Executor& cex = ex;
      out.insert(out.end(), cex.value_ptr(v.slot),
                 cex.value_ptr(v.slot) + v.len);
    }
  });
}

// The executor (plan, then interpreter) and both twins at q: all four must
// agree with the leaf lowering's plan.
void expect_four_agree(const std::string& what, Executor& ex, Twin& leaves,
                       Twin& natives, const std::vector<double>& q) {
  const Outcome want = leaves.gradient(q);
  expect_same(what + " gradient, native plan", executor_gradient(ex, q), want);
  ex.runner().set_interpret(true);
  expect_same(what + " gradient, native interpreter", executor_gradient(ex, q),
              want);
  ex.runner().set_interpret(false);
  leaves.run->set_interpret(true);
  expect_same(what + " gradient, leaf interpreter", leaves.gradient(q), want);
  leaves.run->set_interpret(false);
  natives.run->set_interpret(true);
  expect_same(what + " gradient, twin native interpreter", natives.gradient(q),
              want);
  natives.run->set_interpret(false);
  const Outcome value = leaves.value_only(q);
  expect_same(what + " value only", executor_value_only(ex, q), value);
}

// ---------------------------------------------------------------------------
// Hand-built graphs

// Every native family over two scalar parameters, summed.
struct NativeGraph {
  Graph g;
  int a, b;
};

NativeGraph native_graph() {
  NativeGraph n;
  Graph& g = n.g;
  n.a = g.add_slot(1, true);
  n.b = g.add_slot(1, true);
  const auto s = [&] { return g.add_slot(1, false); };
  const int add = s(), sub = s(), mul = s(), neg = s(), sin_a = s();
  const int abs_b = s(), floor_a = s(), lt = s(), pick = s(), lg = s();
  const int part1 = s(), part2 = s(), lp = s();
  g.add_op(OP_ADD, {n.a, n.b}, add);
  g.add_op(OP_SUB, {n.a, n.b}, sub);
  g.add_op(OP_MUL, {n.a, n.b}, mul);
  g.add_op(OP_NEG, {n.a}, neg);
  g.add_op(OP_SIN, {n.a}, sin_a);
  g.add_op(OP_ABS, {n.b}, abs_b);        // Nonzero topology
  g.add_op(OP_FLOOR, {n.a}, floor_a);    // Disconnected topology
  g.add_op(OP_COMPARE, {n.a, n.b}, lt);  // variant 0: a < b
  g.add_op(OP_SELECT, {lt, add, mul}, pick);
  g.add_op(OP_LOG1P_EXP, {mul}, lg);
  g.add_op(OP_ADD_N, {sub, neg, sin_a, abs_b, floor_a}, part1);
  g.add_op(OP_ADD_N, {pick, lg, mul}, part2);
  g.add_op(OP_ADD_N, {part1, part2}, lp);
  g.result_slot = lp;
  return n;
}

void test_native_ops() {
  NativeGraph n = native_graph();
  Executor ex(n.g);
  Twin leaves(ex, false), natives(ex, true);
  expect_true("leaf lowering has no native op", leaves.natives() == 0);
  expect_true("every scalar family lowers natively", natives.natives() == 10);
  expect_true("the executor lowers natively",
              ex.program().graph->n_native == natives.natives());
  // The forward function holds native Binary, Unary, Cmp and Select ops,
  // and CallKernel leaves for the three sums.
  const ir::Module& m = *ex.program().module;
  const ir::Region& body =
      m.regions[m.functions[ex.program().graph->fwd_fn].body];
  int kinds[(int)ir::OpKind::Count_] = {};
  for (uint32_t oi : body.ops) ++kinds[(int)m.ops[oi].kind];
  expect_true("native binaries", kinds[(int)ir::OpKind::Binary] == 3);
  expect_true("native unaries", kinds[(int)ir::OpKind::Unary] == 5);
  expect_true("native compare", kinds[(int)ir::OpKind::Cmp] == 1);
  expect_true("native select", kinds[(int)ir::OpKind::Select] == 1);
  expect_true("kernel leaves", kinds[(int)ir::OpKind::CallKernel] == 3);
  for (const ir::KernelSite& site : m.sites)
    expect_true("outer sites are prebound", site.prebound);
  const std::vector<std::vector<double>> points = {
      {0.3, -1.1}, {0.0, -0.0}, {-0.0, 2.0},     {kInf, 1.0},  {kNan, 1.0},
      {1.0, 1.0},  {-2.5, 0.0}, {1e300, -1e300}, {-kInf, kNan}};
  for (const auto& q : points)
    expect_four_agree("natives at (" + std::to_string(q[0]) + ", " +
                          std::to_string(q[1]) + ")",
                      ex, leaves, natives, q);
  // A value the expressions spell out: the gradient sweep's own result.
  const double a = 0.3, b = -1.1;
  const Outcome o = executor_gradient(ex, {a, b});
  const double mul = a * b;
  const double want =
      ((((a - b) + -a) + std::sin(a)) + std::fabs(b) + std::floor(a)) +
      ((((a < b) ? a + b : mul) + stan::math::log1p_exp(mul)) + mul);
  expect_true("native value",
              std::fabs(o.values[0] - want) <= 1e-15 * std::fabs(want));
}

// A density with unit_seed and propto against Stan Math's var evaluation.
void test_density_oracle() {
  for (const bool propto : {false, true}) {
    Graph g;
    const int mu = g.add_slot(1, true), sigma = g.add_slot(1, true);
    const int y = g.add_slot(4, false);
    const int lp = g.add_slot(1, false), total = g.add_slot(1, false);
    const int sq = g.add_slot(1, false);
    testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
    g.ops.back().variant = DensityMode{0x06, false, propto}.byte();
    g.ops.back().unit_seed = 1;
    g.add_op(OP_MUL, {mu, mu}, sq);
    g.add_op(OP_SUB, {lp, sq}, total);
    g.result_slot = total;
    Executor ex(g);
    const double yv[] = {0.5, -1.25, 2.0, 0.125};
    ex.set_values(y, yv, 4);
    Twin leaves(ex, false), natives(ex, true);
    const std::string tag = propto ? "propto" : "full";
    expect_four_agree("density " + tag, ex, leaves, natives, {0.4, 1.7});

    // Stan Math's var overload, which CmdStan runs.
    stan::math::var m = 0.4, s = 1.7;
    Eigen::VectorXd yy(4);
    yy << 0.5, -1.25, 2.0, 0.125;
    stan::math::var t = propto ? stan::math::normal_lpdf<true>(yy, m, s)
                               : stan::math::normal_lpdf<false>(yy, m, s);
    t -= m * m;
    t.grad();
    std::copy_n(std::vector<double>{0.4, 1.7}.data(), 2, ex.params_data());
    double grad[2];
    const double v = ex.gradient(grad);
    // The strict tier: within 10 ULP of CmdStan.
    expect_true("density value within 10 ulp of Stan Math",
                ulp_distance(v, t.val()) <= 10);
    expect_true("density dmu within 10 ulp of Stan Math",
                ulp_distance(grad[0], m.adj()) <= 10);
    expect_true("density dsigma within 10 ulp of Stan Math",
                ulp_distance(grad[1], s.adj()) <= 10);
    stan::math::recover_memory();

    // A forward without the unit seed, reversed with seed 1, takes the
    // kernel's replayed pullback and must reach the same oracle.
    ex.forward();
    double replay[2];
    ex.reverse(replay, 1.0);
    expect_true("replayed dmu within 10 ulp",
                ulp_distance(replay[0], grad[0]) <= 10);
    expect_true("replayed dsigma within 10 ulp",
                ulp_distance(replay[1], grad[1]) <= 10);
    // A seed other than 1 scales the gradient.
    ex.forward();
    double twice[2];
    ex.reverse(twice, 2.0);
    expect_true("seeded dmu", std::fabs(twice[0] - 2.0 * grad[0]) <=
                                  1e-12 * std::fabs(grad[0]));
    expect_true("seeded dsigma", std::fabs(twice[1] - 2.0 * grad[1]) <=
                                     1e-12 * std::fabs(grad[1]));
  }
}

// The reverse gate and the exceptions of both sweeps.
void throwing_backward(KernelCtx&) {
  throw std::domain_error("backward sweep rejected");
}

void test_exceptions() {
  // A forward that throws: sigma < 0.
  Graph g;
  const int mu = g.add_slot(1, true), sigma = g.add_slot(1, true);
  const int y = g.add_slot(1, false), lp = g.add_slot(1, false);
  testutil::add_density(g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
  g.ops.back().variant = 0x06;
  g.result_slot = lp;
  Executor ex(g);
  Twin leaves(ex, false), natives(ex, true);
  const Outcome bad = leaves.gradient({0.0, -1.0});
  expect_true("a negative scale throws", bad.threw);
  expect_true("as std::domain_error",
              bad.type == typeid(std::domain_error).name());
  expect_four_agree("forward exception", ex, leaves, natives, {0.0, -1.0});

  double grad[2];
  const auto gate = [&](const std::string& what) {
    try {
      ex.reverse(grad, 1.0);
      ++failures;
      std::printf("FAIL %s: reverse ran\n", what.c_str());
    } catch (const std::logic_error& e) {
      expect_true(what + " message",
                  std::string(e.what()) == "reverse requires a fresh forward");
    }
  };
  Executor fresh(g);
  try {
    fresh.reverse(grad, 1.0);
    ++failures;
    std::printf("FAIL reverse before any forward ran\n");
  } catch (const std::logic_error& e) {
    expect_true("reverse before any forward",
                std::string(e.what()) == "reverse requires a fresh forward");
  }
  ex.params_data()[0] = 0.0;
  ex.params_data()[1] = -1.0;
  try {
    ex.forward();
  } catch (const std::domain_error&) {
  }
  gate("reverse after a failed forward");
  ex.params_data()[1] = 1.0;
  ex.forward();
  ex.reverse(grad, 1.0);
  gate("a second reverse");
  ex.forward_value_only();
  gate("reverse after a value-only forward");
  ex.gradient(grad);
  gate("reverse after a gradient");

  // A backward that throws (an adjoint ODE solve can reject in its
  // pullback): the exception reaches the caller with its type and message
  // from the plan and from the interpreter, and the gate stays closed.
  Kernel& expv = kernel(OP_EXPV);
  const Kernel saved = expv;
  expv.backward = throwing_backward;
  expv.cached_micro = nullptr;
  Graph h;
  const int x = h.add_slot(1, true), e = h.add_slot(1, false);
  h.add_op(OP_EXPV, {x}, e);
  h.result_slot = e;
  Executor bex(h);
  expv = saved;
  for (const bool interp : {false, true}) {
    bex.runner().set_interpret(interp);
    bex.params_data()[0] = 0.5;
    const Outcome o = executor_gradient(bex, {0.5});
    expect_true("backward exception type",
                o.threw && o.type == typeid(std::domain_error).name());
    expect_true("backward exception message",
                o.what == "backward sweep rejected");
    try {
      bex.reverse(grad, 1.0);
      ++failures;
      std::printf("FAIL reverse after a failed backward ran\n");
    } catch (const std::logic_error&) {
    }
  }

  // A forward-only graph has no gradient.
  Graph w;
  const int wi = w.add_slot(1, true), wo = w.add_slot(1, false);
  w.add_op(OP_EXPV, {wi}, wo);
  w.result_slot = wo;
  w.forward_only = true;
  Executor wex(w);
  try {
    wex.gradient(grad);
    ++failures;
    std::printf("FAIL a forward-only gradient ran\n");
  } catch (const std::logic_error& err) {
    expect_true(
        "forward-only gradient message",
        std::string(err.what()) == "a forward-only graph has no gradient");
  }
  expect_true(
      "a forward-only program has no reverse function",
      wex.program().ad.bwd_fn == ir::kNone && wex.program().wa_fn != ir::kNone);
}

// Copies share the program and run on their own frames, on many threads.
void test_clones_on_threads() {
  NativeGraph n = native_graph();
  Executor ex(n.g);
  constexpr int kThreads = 4;
  std::vector<std::unique_ptr<Executor>> copies;
  for (int t = 0; t < kThreads; ++t)
    copies.push_back(std::make_unique<Executor>(ex));
  for (const auto& c : copies)
    expect_true("copies share the lowered program",
                &c->program() == &ex.program() &&
                    c->graph().ops.data() == ex.graph().ops.data());
  const auto point = [](int t, int k) {
    return std::vector<double>{0.1 * t - 0.7 + 0.01 * k, 0.3 - 0.05 * k};
  };
  std::vector<std::vector<Outcome>> want(kThreads);
  for (int t = 0; t < kThreads; ++t)
    for (int k = 0; k < 100; ++k)
      want[(size_t)t].push_back(executor_gradient(ex, point(t, k)));
  std::atomic<int> mismatches{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t)
    threads.emplace_back([&, t] {
      for (int k = 0; k < 100; ++k)
        if (!same(executor_gradient(*copies[(size_t)t], point(t, k)),
                  want[(size_t)t][(size_t)k]))
          ++mismatches;
    });
  for (auto& th : threads) th.join();
  expect_true("copies on threads reproduce the serial results",
              mismatches == 0);
}

// Copies share unwritten data until a writable pointer escapes; a rebound
// input reads the caller's storage. Fused micro-ops follow both.
void test_shared_data() {
  Graph g;
  const int x = g.add_slot(1, true), data = g.add_slot(3, false);
  const int selected = g.add_slot(1, false), result = g.add_slot(1, false);
  g.add_op(OP_INDEX, {data}, selected, {1});  // a leaf with fused pullback
  g.add_op(OP_MUL, {x, selected}, result);    // native
  g.result_slot = result;
  Executor src(g);
  const double initial[] = {2, 3, 4};
  src.set_values(data, initial, 3);
  src.params_data()[0] = 2;
  Executor clone(src);
  double grad[1];
  expect_eq("shared value", clone.gradient(grad), 6.0);
  expect_eq("shared gradient", grad[0], 3.0);
  // Detach the copy and change its data; the source keeps its own.
  clone.value_ptr(data)[1] = 10.0;
  expect_eq("detached value", clone.gradient(grad), 20.0);
  expect_eq("detached gradient", grad[0], 10.0);
  expect_eq("source value", src.gradient(grad), 6.0);
  expect_eq("source gradient", grad[0], 3.0);
  // An input rebound to external storage.
  const double external[] = {0, 7, 0};
  expect_true("data slot rebinds", src.rebind_read_only_slot(data, external));
  expect_eq("rebound value", src.gradient(grad), 14.0);
  expect_eq("rebound gradient", grad[0], 7.0);
  expect_true("a written slot does not rebind",
              !src.rebind_read_only_slot(selected, external));
  expect_true("the result does not rebind",
              !src.rebind_read_only_slot(result, external));
  src.runner().set_interpret(true);
  expect_eq("rebound value, interpreted", src.gradient(grad), 14.0);
  expect_eq("rebound gradient, interpreted", grad[0], 7.0);
}

void test_profile() {
  NativeGraph n = native_graph();
  Executor ex(n.g);
  ex.set_profile(true);
  double grad[2];
  ex.params_data()[0] = 0.3;
  ex.params_data()[1] = -1.1;
  const double v = ex.gradient(grad);
  const std::string report = ex.profile_report();
  expect_true("profile names a native op",
              report.find("OP_MUL") != std::string::npos);
  expect_true("profile names a kernel",
              report.find("OP_ADD_N") != std::string::npos);
  ex.set_profile(false);
  double plain[2];
  expect_eq("profiled value", ex.gradient(plain), v);
  expect_eq("profiled gradient", plain[0], grad[0]);
}

// ---------------------------------------------------------------------------
// Every MIR fixture with data.

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  std::ostringstream s;
  s << f.rdbuf();
  return s.str();
}

std::vector<double> point_for(int64_t n, int k) {
  std::vector<double> q((size_t)n);
  for (int64_t i = 0; i < n; ++i)
    q[(size_t)i] = 0.4 * std::sin(1.3 * (double)(i + 1) + 0.7 * k) - 0.1 * k;
  return q;
}

// The whole-model program's outputs, slot by slot: slot k + 1 starts after
// the lengths of slots 1..k, as Executor::bind_direct_ lays them out.
std::vector<int64_t> direct_offsets(const Graph& g) {
  std::vector<int64_t> at(g.slots.size(), 0);
  int64_t next = 0;
  for (size_t k = 1; k < g.slots.size(); ++k) {
    at[k] = next;
    next += g.slots[k].len;
  }
  return at;
}

// compile_model lowers each fixture straight to one StanLIR program for
// log_prob and one for write_array (Graph::direct). The executor runs that
// program through its runner, which STANLI_JIT_FORCE compiles with the
// Cranelift JIT on its first run in a build that has it; an interpreter
// backend of the same program is the reference for gradients, value-only
// forwards and write_array rows.
void test_fixtures() {
  const char* forced = std::getenv("STANLI_JIT_FORCE");
  const std::string saved = forced ? forced : "";
  test_setenv("STANLI_JIT_FORCE", "1");
  std::vector<std::string> names;
  if (DIR* dir = opendir("tests/fixtures")) {
    while (dirent* e = readdir(dir)) {
      const std::string f = e->d_name;
      if (f.size() > 4 && f.compare(f.size() - 4, 4, ".mir") == 0) {
        const std::string base = f.substr(0, f.size() - 4);
        if (std::ifstream("tests/fixtures/" + base + ".json"))
          names.push_back(base);
      }
    }
    closedir(dir);
  }
  std::sort(names.begin(), names.end());
  int compiled = 0, gradients = 0, write_arrays = 0, threw = 0;
  size_t n_native = 0, n_sites = 0, unit_seed = 0;
  for (const std::string& name : names) {
    std::unique_ptr<CompiledModel> cm;
    try {
      const DataMap data =
          DataMap::from_json_file("tests/fixtures/" + name + ".json");
      cm = std::make_unique<CompiledModel>(
          compile_model(slurp("tests/fixtures/" + name + ".mir"), data));
    } catch (const std::exception&) {
      continue;
    }
    ++compiled;
    try {
      expect_true(name + " lowers to a whole-model program",
                  cm->graph.direct != nullptr);
      if (!cm->graph.direct) continue;
      const auto program = cm->graph.direct;
      for (const ir::Op& op : program->module->ops)
        n_native += op.kind != ir::OpKind::CallKernel;
      n_sites += program->module->sites.size();
      for (const ir::KernelSite& s : program->module->sites)
        unit_seed += s.unit_seed;
      Executor ex(cm->graph);
      cm->bind(ex);
      auto interp = ir::make_interp_backend(program);
      std::vector<double> out((size_t)program->n_outputs());
      // The interpreter reads the program's own parameters; a whitened
      // model's executor reads whitened coordinates instead.
      const bool comparable = !cm->graph.whiten;
      for (int k = 0; k < 2; ++k) {
        const std::vector<double> q = point_for(ex.n_params(), k);
        const std::string what = name + " point " + std::to_string(k);
        const Outcome got = executor_gradient(ex, q);
        threw += got.threw;
        ++gradients;
        if (!comparable) continue;
        const Outcome want = capture([&](std::vector<double>& o) {
          o.assign(q.size() + 1, 0.0);
          o[0] = interp->forward(q.data(), out.data());
          interp->reverse(nullptr, 1.0, o.data() + 1);
        });
        expect_same(what + " gradient", got, want);
        expect_same(what + " value only", executor_value_only(ex, q),
                    capture([&](std::vector<double>& o) {
                      o = {interp->forward_values(q.data(), out.data())};
                    }));
      }
      if (cm->write_array && !cm->write_array->truncated &&
          cm->write_array->graph.direct) {
        const Graph& wg = cm->write_array->graph;
        Executor wex(wg);
        cm->write_array->bind(wex);
        auto winterp = ir::make_interp_backend(wg.direct);
        std::vector<double> wout((size_t)wg.direct->n_outputs());
        const std::vector<int64_t> at = direct_offsets(wg);
        const auto& cols = cm->write_array->columns;
        for (int k = 0; k < 2; ++k) {
          const std::vector<double> q = point_for(wex.n_params(), k);
          const unsigned seed = 1234u + (unsigned)k;
          const Outcome got = executor_write_array(wex, q, seed, cols);
          ++write_arrays;
          if (wg.whiten) continue;
          const Outcome want = capture([&](std::vector<double>& o) {
            WaRng rng(seed);
            winterp->write_array(q.data(), wout.data(), &rng);
            for (const auto& c : cols) {
              const double* v =
                  c.slot == 0 ? q.data() : wout.data() + at[(size_t)c.slot];
              o.insert(o.end(), v, v + c.len);
            }
          });
          expect_same(name + " write_array " + std::to_string(k), got, want);
        }
      }
    } catch (const std::exception& e) {
      ++failures;
      std::printf("FAIL %s: %s\n", name.c_str(), e.what());
    }
  }
  std::printf(
      "fixtures: %d compiled of %zu, %d gradient points (%d threw), %d "
      "write_array rows; %zu native ops, %zu kernel sites (%zu unit-seed "
      "densities)\n",
      compiled, names.size(), gradients, threw, write_arrays, n_native, n_sites,
      unit_seed);
  expect_true("fixtures compile", compiled > 100);
  expect_true("fixtures lower natives", n_native > 0);
  if (forced)
    test_setenv("STANLI_JIT_FORCE", saved.c_str());
  else
    test_unsetenv("STANLI_JIT_FORCE");
}

// The kernel calls of a whole-model program that call `opcode`.
int count_opcode(const Graph& g, uint16_t opcode) {
  return testutil::count_direct_sites(g, opcode);
}

// reduce_sum, retained as OP_REDUCE_SUM when the model may use threads: the
// executor and an interpreter of the same program agree.
void test_reduce_sum() {
  const DataMap data =
      DataMap::from_json_file("tests/fixtures/reduce_sum.json");
  CompileOptions options;
  options.reduce_sum_threads = 4;
  options.reduce_sum_min_chunk_ns = 0;
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/reduce_sum.mir"), data, 1, options);
  expect_true("reduce_sum is a kernel leaf",
              count_opcode(cm.graph, OP_REDUCE_SUM) > 0);
  if (!cm.graph.direct) return;
  Executor ex(cm.graph);
  cm.bind(ex);
  auto interp = ir::make_interp_backend(cm.graph.direct);
  std::vector<double> out((size_t)cm.graph.direct->n_outputs());
  for (int k = 0; k < 3; ++k) {
    const std::vector<double> q = point_for(ex.n_params(), k);
    const Outcome want = capture([&](std::vector<double>& o) {
      o.assign(q.size() + 1, 0.0);
      o[0] = interp->forward(q.data(), out.data());
      interp->reverse(nullptr, 1.0, o.data() + 1);
    });
    expect_same("reduce_sum point " + std::to_string(k),
                executor_gradient(ex, q), want);
  }
}

// The ParFor partition depends only on the slice length and grainsize.
void test_parfor_partition() {
  for (int64_t n : {int64_t(1), int64_t(7), int64_t(256), int64_t(4096),
                    int64_t(4097), int64_t(100000), int64_t(1000000)})
    for (int64_t grain : {int64_t(1), int64_t(16), int64_t(5000)}) {
      const ir::ParForPartition part = ir::parfor_partition(n, grain);
      const std::string at =
          " n=" + std::to_string(n) + " grain=" + std::to_string(grain);
      expect_true("partition has a chunk" + at, part.chunks >= 1);
      expect_true("partition covers the slice" + at,
                  part.begin(0) == 0 && part.end(part.chunks - 1) == n);
      bool contiguous = true, bounded = true, nonempty = true;
      for (int64_t p = 0; p < part.chunks; ++p) {
        if (p > 0 && part.begin(p) != part.end(p - 1)) contiguous = false;
        if (part.end(p) - part.begin(p) > ir::kParForMaxChunkLen)
          bounded = false;
        if (part.end(p) <= part.begin(p)) nonempty = false;
      }
      expect_true("chunks are contiguous" + at, contiguous);
      expect_true("chunks hold at most 4096 elements" + at, bounded);
      expect_true("chunks are not empty" + at, nonempty);
      if (n <= ir::kParForMaxChunks * ir::kParForMaxChunkLen)
        expect_true("chunks stay within the cap" + at,
                    part.chunks <= ir::kParForMaxChunks);
    }
  expect_true("256 elements at grainsize 1 make 32 chunks",
              ir::parfor_partition(256, 1).chunks == 32);
  expect_true("a large grainsize keeps one chunk",
              ir::parfor_partition(100, 1000).chunks == 1);
  expect_true("long slices split into 4096-element chunks",
              ir::parfor_partition(100000, 100000).chunks == 25);
  bool rejected = false;
  try {
    ir::parfor_partition(10, 0);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect_true("grainsize zero is rejected", rejected);
}

struct ParForProbe {
  std::vector<double> partial;
  std::vector<int> throws;  // chunk indices that throw
};

void parfor_probe_work(void* state, size_t chunk) {
  auto& probe = *static_cast<ParForProbe*>(state);
  // Later chunks finish first, so the scheduling order differs from the
  // chunk order whenever more than one thread runs.
  std::this_thread::sleep_for(
      std::chrono::microseconds(20 * (probe.partial.size() - chunk)));
  if (std::find(probe.throws.begin(), probe.throws.end(), int(chunk)) !=
      probe.throws.end())
    throw std::domain_error("chunk " + std::to_string(chunk));
  double sum = 0;
  for (int i = 0; i < 1000; ++i)
    sum += std::sin(0.001 * double(i) + double(chunk)) / (1.0 + double(i));
  probe.partial[chunk] = sum;
}

// Every team size gives the same bits and the same exception: the lowest
// chunk index that throws, whichever chunk throws first in time.
void test_parfor_team() {
  constexpr size_t kChunks = 29;
  ParForProbe reference;
  reference.partial.assign(kChunks, 0.0);
  ir::parfor(nullptr, kChunks, &reference, parfor_probe_work);
  const double want = ir::parfor_sum(reference.partial.data(), kChunks);
  if (!thread_safe_build()) return;
  for (int threads : {1, 2, 4, 8}) {
    ir::ParForTeam team(threads);
    for (int repeat = 0; repeat < 5; ++repeat) {
      ParForProbe probe;
      probe.partial.assign(kChunks, 0.0);
      ir::parfor(&team, kChunks, &probe, parfor_probe_work);
      expect_true(
          "ParFor partials match with " + std::to_string(threads) + " threads",
          probe.partial == reference.partial);
      expect_true("ParFor sum is bitwise equal with " +
                      std::to_string(threads) + " threads",
                  ir::parfor_sum(probe.partial.data(), kChunks) == want);
    }
  }
  for (int threads : {1, 2, 4}) {
    ir::ParForTeam team(threads);
    for (int repeat = 0; repeat < 20; ++repeat) {
      ParForProbe probe;
      probe.partial.assign(kChunks, 0.0);
      probe.throws = {25, 11, 4, 17};
      std::string message;
      try {
        ir::parfor(&team, kChunks, &probe, parfor_probe_work);
      } catch (const std::domain_error& error) {
        message = error.what();
      }
      expect_true("ParFor rethrows the lowest chunk's error with " +
                      std::to_string(threads) + " threads",
                  message == "chunk 4");
    }
    // The team is still usable after an error.
    ParForProbe after;
    after.partial.assign(kChunks, 0.0);
    ir::parfor(&team, kChunks, &after, parfor_probe_work);
    expect_true("team recovers after an error",
                after.partial == reference.partial);
  }
  ir::ParForTeam team(2);
  struct Reentry {
    ir::ParForTeam* team;
    bool refused = false;
  } reentry{&team};
  ir::parfor(&team, 1, &reentry, [](void* state, size_t) {
    auto& r = *static_cast<Reentry*>(state);
    try {
      r.team->run(2, &r, [](void*, size_t) {});
    } catch (const std::logic_error&) {
      r.refused = true;
    }
  });
  expect_true("a team refuses a nested run", reentry.refused);
}

std::string parallel_probe_data(int n) {
  std::ostringstream json;
  json << "{\"N\":" << n << ",\"P\":3,\"active_slice\":1,\"kind\":1,"
       << "\"chunk\":0,\"start\":1,\"end\":" << n << ",\"y\":[";
  for (int i = 0; i < n; ++i) json << (i ? "," : "") << 0.3;
  json << "],\"x\":[";
  for (int i = 0; i < n; ++i) json << (i ? "," : "") << std::sin(0.37 * i);
  json << "]}";
  return json.str();
}

struct Eval {
  double lp = 0;
  std::vector<double> grad;
  bool operator==(const Eval& o) const { return lp == o.lp && grad == o.grad; }
};

Eval evaluate_at(Executor& ex, int point) {
  Eval e;
  e.grad.assign(size_t(ex.n_params()), 0.0);
  for (int64_t i = 0; i < ex.n_params(); ++i)
    ex.params_data()[i] = 0.4 * std::sin(0.11 * double(i) + point);
  e.lp = ex.gradient(e.grad.data());
  return e;
}

// OP_REDUCE_SUM through ParFor: lp and gradient are bitwise identical for
// every threads_per_chain, at compile time and at run time, and four chains
// that share one compiled program agree while they run concurrently. The
// sliced argument is a 20000-element parameter, so the per-element partials
// are merged in parallel tiles.
void test_reduce_sum_parfor() {
  if (!thread_safe_build()) return;
  const std::string mir = slurp("tests/fixtures/reduce_sum_parallel_probe.mir");
  const DataMap data = DataMap::from_json(parallel_probe_data(20000));
  std::vector<Eval> want;
  for (int tpc : {1, 2, 4, 8}) {
    CompileOptions options;
    options.reduce_sum_threads = tpc;
    options.reduce_sum_min_chunk_ns = 0;
    CompiledModel cm = compile_model(mir, data, 1, options);
    expect_true("reduce_sum is retained at tpc=" + std::to_string(tpc),
                count_opcode(cm.graph, OP_REDUCE_SUM) == 1);
    Executor ex(cm.graph);
    cm.bind(ex);
    for (int team_size : {0, 1, 2, 4, 8}) {
      std::unique_ptr<ReduceExecutionContext> team;
      if (team_size > 0)
        team = std::make_unique<ReduceExecutionContext>(team_size);
      ex.set_reduce_context(team.get());
      for (int point = 0; point < 2; ++point) {
        const Eval got = evaluate_at(ex, point);
        if (want.size() <= size_t(point)) want.push_back(got);
        expect_true(
            "reduce_sum is bitwise identical at tpc=" + std::to_string(tpc) +
                " team=" + std::to_string(team_size),
            got == want[size_t(point)]);
      }
      ex.set_reduce_context(nullptr);
    }
  }

  CompileOptions options;
  options.reduce_sum_threads = 4;
  options.reduce_sum_min_chunk_ns = 0;
  CompiledModel cm = compile_model(mir, data, 1, options);
  Executor plain(cm.graph);
  cm.bind(plain);
  std::vector<std::unique_ptr<Executor>> chains;
  std::vector<std::unique_ptr<ReduceExecutionContext>> teams;
  for (int c = 0; c < 4; ++c) {
    chains.push_back(std::make_unique<Executor>(plain));
    teams.push_back(std::make_unique<ReduceExecutionContext>(4));
    chains.back()->set_reduce_context(teams.back().get());
  }
  std::atomic<bool> agree{true};
  std::vector<std::thread> threads;
  for (int c = 0; c < 4; ++c)
    threads.emplace_back([&, c] {
      for (int repeat = 0; repeat < 25; ++repeat)
        for (int point = 0; point < 2; ++point)
          if (!(evaluate_at(*chains[size_t(c)], point) == want[size_t(point)]))
            agree = false;
    });
  for (auto& t : threads) t.join();
  expect_true("four concurrent chains agree bitwise", agree);
}

std::string domain_data(int n) {
  std::ostringstream json;
  json << "{\"N\":" << n << ",\"chunk\":0,\"lo\":1,\"hi\":" << n << ",\"y\":[";
  for (int i = 0; i < n; ++i)
    json << (i ? "," : "") << std::sin(0.31 * i) - 0.4 + 0.01 * i;
  json << "],\"x\":[";
  for (int i = 0; i < n; ++i)
    json << (i ? "," : "") << -2.0 + 4.0 * i / (n - 1.0);
  json << "]}";
  return json.str();
}

// Every chunk past element 170 rejects its scale, each with its own value
// in the message. The error is always the lowest chunk's, as in the
// whole-slice call.
void test_reduce_sum_parfor_error() {
  if (!thread_safe_build()) return;
  const std::string mir =
      slurp("tests/fixtures/reduce_sum_region_map_domain.mir");
  const DataMap data = DataMap::from_json(domain_data(2000));
  CompileOptions options;
  options.reduce_sum_threads = 4;
  options.reduce_sum_min_chunk_ns = 0;
  CompiledModel serial = compile_model(mir, data);
  CompiledModel cm = compile_model(mir, data, 1, options);
  expect_true("domain model retains the reduction",
              count_opcode(cm.graph, OP_REDUCE_SUM) == 1);
  Executor reference(serial.graph), ex(cm.graph);
  serial.bind(reference);
  cm.bind(ex);
  const auto message = [](Executor& e) {
    e.params_data()[0] = 0.8;
    e.params_data()[1] = -0.3;
    e.params_data()[2] = 1.7;
    std::vector<double> grad(3);
    try {
      e.gradient(grad.data());
    } catch (const std::domain_error& error) {
      return std::string(error.what());
    }
    return std::string();
  };
  const std::string expected = message(reference);
  expect_true("whole slice rejects", !expected.empty());
  for (int team_size : {1, 2, 4}) {
    ReduceExecutionContext team(team_size);
    ex.set_reduce_context(&team);
    bool same = true;
    for (int repeat = 0; repeat < 20; ++repeat)
      same = same && message(ex) == expected;
    expect_true(
        "lowest chunk's error with " + std::to_string(team_size) + " threads",
        same);
    ex.set_reduce_context(nullptr);
  }
}

}  // namespace

int main() {
  test_native_ops();
  test_density_oracle();
  test_exceptions();
  test_clones_on_threads();
  test_shared_data();
  test_profile();
  test_fixtures();
  test_reduce_sum();
  test_parfor_partition();
  test_parfor_team();
  test_reduce_sum_parfor();
  test_reduce_sum_parfor_error();
  return finish("test_stanlir_graph");
}
