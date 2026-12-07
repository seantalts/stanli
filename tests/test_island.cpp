// Tape islands: a compiled region must match the op-by-op graph it
// replaces (values and gradients), and everything the carver cannot prove
// safe must stay untouched.
#include "density_ops.hpp"
#include "env_helpers.hpp"
#include "graph_helpers.hpp"
#include <stanli/compile.hpp>
#include <stanli/cse.hpp>
#include <stanli/graph.hpp>
#include <stanli/graph_print.hpp>
#include <stanli/island.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/structured_loop.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static int failures = 0;
static void expect(const char* what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what);
  }
}
static void expect(const std::string& what, bool ok) {
  expect(what.c_str(), ok);
}
static void expect_exact(const std::string& what, double got, double want) {
  if (got == want) return;
  ++failures;
  std::printf("FAIL %-24s got %.17g want %.17g\n", what.c_str(), got, want);
}

static void expect_close(const std::string& what, double got, double want) {
  const double rel = std::abs(got - want) / std::max(std::abs(want), 1e-300);
  if (!(rel < 1e-12)) {
    ++failures;
    std::printf("FAIL %-24s got %.17g want %.17g rel %.2e\n", what.c_str(), got,
                want, rel);
  }
}

using namespace stanli;
using stanli::testutil::Fills;

static double fill_at(int64_t i) { return 0.3 + 0.15 * (i % 4); }
static std::vector<double> run_grad(Graph g, const Fills& fills) {
  return testutil::run_grad(std::move(g), fills, fill_at);
}

// The island kernel reuses its executor-owned compact adjoint file. Running the
// same executor twice catches a stale cell beyond the shortened zeroed range.
static std::vector<double> run_grad_twice(Graph g, const Fills& fills) {
  Executor ex(std::move(g));
  for (const auto& f : fills) {
    double* p = ex.value_ptr(f.first);
    for (size_t j = 0; j < f.second.size(); ++j) p[j] = f.second[j];
  }
  for (int64_t i = 0; i < ex.n_params(); ++i) ex.params_data()[i] = fill_at(i);
  std::vector<double> first(1 + (size_t)ex.n_params());
  std::vector<double> second(1 + (size_t)ex.n_params());
  first[0] = ex.gradient(first.data() + 1);
  second[0] = ex.gradient(second.data() + 1);
  expect("repeat sizes", first.size() == second.size());
  for (size_t i = 0; i < first.size(); ++i)
    expect_close("repeat v" + std::to_string(i), second[i], first[i]);
  return second;
}

static std::string slurp(const std::string& path) {
  std::ifstream f(path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// A necessity island whose live-out is written only inside the branch:
// `sum(a) > 0 ? ident(b + c) : c` inlines to an assignment of the --O1
// inliner's zero-length return symbol under `if (sum(a) > 0)`, and the
// lowering sizes that symbol where it is assigned. At the zero point the
// condition is false, so the island's result is the arm that ran, and
// only c's entries receive an adjoint.
static void test_branch_bound_live_out() {
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/branchudf.mir"), DataMap());
  Executor ex(std::move(cm.graph));
  cm.bind(ex);
  const int64_t n = ex.n_params();
  expect("branchudf params", n == 150);
  for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = 0.0;
  std::vector<double> grad((size_t)n, 0.0);
  const double lp = ex.gradient(grad.data());
  // The untaken arm contributes nothing: mix is c, so the target is
  // sum(c) = 0 and only c's 50 entries carry an adjoint.
  expect("branchudf lp", lp == 0.0);
  int64_t wrong = 0;
  for (int64_t i = 0; i < n; ++i)
    if (grad[(size_t)i] != (i < 100 ? 0.0 : 1.0)) ++wrong;
  expect("branchudf grad", wrong == 0);
}

// Returning the region's own fresh slot must not alias a live-in or collapse
// distinct live-outs. The old extraction path is a bitwise oracle; the simple
// piecewise polynomial also gives independent values and derivatives.
static void test_region_direct_output() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const std::string mir = slurp("tests/fixtures/region_direct_output.mir");
  for (int n : {0, 1, 5}) {
    const DataMap data =
        DataMap::from_json("{\"N\":" + std::to_string(n) + "}");
    test_setenv("STANLI_NO_REGION_DIRECT_OUTPUT", "1", 1);
    CompiledModel before = compile_model(mir, data);
    test_unsetenv("STANLI_NO_REGION_DIRECT_OUTPUT");
    CompiledModel after = compile_model(mir, data);
    expect("direct output removes extraction",
           after.graph.ops.size() < before.graph.ops.size());
    bool multi_output = false;
    for (const auto& op : after.graph.ops) {
      if (op.opcode != OP_ISLAND) continue;
      multi_output = multi_output || after.graph.slots[op.out].len > 1;
      for (int k = 0; k < op.n_in; ++k)
        expect("direct output distinct from live-ins", op.out != op.in[k]);
    }
    expect("multi-output region retained", multi_output);
    Executor old_ex(std::move(before.graph)), new_ex(std::move(after.graph));
    before.bind(old_ex);
    after.bind(new_ex);
    expect("direct output parameter count", new_ex.n_params() == n + 1);
    for (double selector : {-2., -.5, -0., 0., .5, 2., -.5}) {
      double sum = 0;
      for (int i = 0; i < n; ++i) {
        const double x = .25 * (i + 1);
        old_ex.params_data()[i + 1] = new_ex.params_data()[i + 1] = x;
        sum += x;
      }
      old_ex.params_data()[0] = new_ex.params_data()[0] = selector;
      std::vector<double> old_value(n + 2), new_value(n + 2);
      old_value[0] = old_ex.gradient(old_value.data() + 1);
      new_value[0] = new_ex.gradient(new_value.data() + 1);
      expect("direct output bitwise oracle",
             std::memcmp(old_value.data(), new_value.data(),
                         old_value.size() * sizeof(double)) == 0);
      const double expected =
          selector > 0
              ? 2 * selector * sum + selector * selector + 2 * selector + 9
          : selector < 0 ? 2 * sum + (n + 13) * selector + 26
                         : 2 * sum + 9;
      const double derivative = selector > 0   ? 2 * sum + 2 * selector + 2
                                : selector < 0 ? n + 13
                                               : n + 1;
      expect_exact("direct output density", new_value[0], expected);
      expect_exact("direct output selector derivative", new_value[1],
                   derivative);
      for (int i = 0; i < n; ++i)
        expect_exact("direct output vector derivative", new_value[i + 2],
                     selector > 0 ? 2 * selector : 2);
    }
  }
}

// A mini HMM forward pass: per step, index the previous state pair, take
// their log-sum-exp, add per-state emission lps (scalar NORMAL, propto
// off), SET_INDEX the new pair into a zero-backed template vector. The
// final step's pair feeds one LSE2 whose out is the target term, which
// ends the region: the pair slots become the island's live-outs.
struct HmmGraph {
  Graph g;
  Fills fills;
  std::vector<int> terms;
  size_t body_ops = 0;
};

static HmmGraph build_hmm(int T) {
  constexpr int W = 2;
  HmmGraph h;
  Graph& g = h.g;
  const int gp0 = g.add_slot(W, true);  // initial log-state
  const int mu = g.add_slot(2, true);
  const int sigma = g.add_slot(1, true);
  const int z2 = g.add_slot(W, false);  // fill-backed template
  h.fills.emplace_back(z2, std::vector<double>((size_t)W, 0.0));
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    h.fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  int gp = gp0;
  const size_t start = g.ops.size();
  for (int t = 0; t < T; ++t) {
    const int y = cslot(0.35 * t - 0.8);
    const int g0 = g.add_slot(1, false);
    g.add_op(OP_INDEX, {gp}, g0, {0});
    const int g1 = g.add_slot(1, false);
    g.add_op(OP_INDEX, {gp}, g1, {1});
    const int s0 = g.add_slot(1, false);
    g.add_op(OP_LSE2, {g0, g1}, s0);
    int next = -1;
    for (int k = 0; k < 2; ++k) {
      const int mk = g.add_slot(1, false);
      g.add_op(OP_INDEX, {mu}, mk, {k});
      const int em = g.add_slot(1, false);
      const int id =
          stanli::testutil::add_density(g, OP_NORMAL_LPDF, {y, mk, sigma}, em);
      g.ops[id].variant = 0x06;  // y data, mu/sigma active; propto OFF
      const int nk = g.add_slot(1, false);
      g.add_op(OP_ADD, {s0, em}, nk);
      const int dst = g.add_slot(W, false);
      // The first step fills the zero template; later steps overwrite the
      // previous step's state, which is what a forward algorithm does.
      g.add_op(OP_SET_INDEX, {k == 0 ? (t == 0 ? z2 : gp) : next, nk}, dst,
               {k});
      next = dst;
    }
    gp = next;
  }
  h.body_ops = g.ops.size() - start;
  const int f0 = g.add_slot(1, false);
  g.add_op(OP_INDEX, {gp}, f0, {0});
  const int f1 = g.add_slot(1, false);
  g.add_op(OP_INDEX, {gp}, f1, {1});
  const int lp = g.add_slot(1, false);
  g.add_op(OP_LSE2, {f0, f1}, lp);
  h.terms.push_back(lp);
  g.result_slot = lp;
  return h;
}

static void expect_eq(const std::string& what, const std::string& got,
                      const std::string& want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %s: got [%s] want [%s]\n", what.c_str(), got.c_str(),
                want.c_str());
  }
}

static void expect_eq(const std::string& what, int got, int want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %s: got %d want %d\n", what.c_str(), got, want);
  }
}

static void expect_eq(const std::string& what, int64_t got, int64_t want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %s: got %lld want %lld\n", what.c_str(), (long long)got,
                (long long)want);
  }
}

static void test_hmm_parity() {
  HmmGraph ref = build_hmm(8);  // 8*11 = 88 body ops, above threshold
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);

  HmmGraph isl = build_hmm(8);
  const size_t before = isl.g.ops.size();
  const int carved = carve_islands(isl.g, isl.fills, isl.terms, {});
  expect("hmm carved==1", carved == 1);
  // The run swallows the two trailing INDEX ops too (non-term); their
  // outs feed the term LSE2 outside, so they are the live-outs. The fill
  // slots are constants that the island holds, so its inputs are the three
  // parameters: the island + 2 extractions + the LSE2.
  expect_eq("hmm ops", (int)isl.g.ops.size(), 4);
  expect("hmm shrank", isl.g.ops.size() < before);
  expect("hmm island first", isl.g.ops[0].opcode == OP_ISLAND);
  expect_eq("hmm island inputs", isl.g.ops[0].n_in, 3);
  const std::vector<double> got = run_grad(std::move(isl.g), isl.fills);
  expect("hmm sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("hmm v" + std::to_string(i), got[i], want[i]);
}

// STANLI_NO_ISLAND switches the carver off, even under STANLI_ISLAND_ALWAYS.
// The no_island configuration of the cross-path tests (cross_path.hpp) is
// this switch, so a rename here would leave it comparing the graph against
// itself.
static void test_env_disable() {
  HmmGraph h = build_hmm(8);
  const size_t before = h.g.ops.size();
  test_setenv("STANLI_NO_ISLAND", "1", 1);
  expect("disabled: nothing carved",
         carve_islands(h.g, h.fills, h.terms, {}) == 0);
  expect("disabled: graph untouched", h.g.ops.size() == before);
  test_unsetenv("STANLI_NO_ISLAND");
  expect("enabled: one island", carve_islands(h.g, h.fills, h.terms, {}) == 1);
}

// A run shorter than four ops stays as graph ops.
static void test_short_run_untouched() {
  Graph g;
  const int p = g.add_slot(1, true);
  int acc = p;
  for (int k = 0; k < 3; ++k) {
    const int next = g.add_slot(1, false);
    g.add_op(OP_SIN, {acc}, next);
    acc = next;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_SQUARE, {acc}, lp);
  g.result_slot = lp;
  const size_t before = g.ops.size();
  const int carved = carve_islands(g, {}, {lp}, {});
  expect("short none carved", carved == 0);
  expect("short ops unchanged", g.ops.size() == before);
}

static void test_propto_density_refused() {
  HmmGraph h = build_hmm(8);
  for (auto& op : h.g.ops)
    if (op.opcode == OP_NORMAL_LPDF) op.variant = 0x86;  // propto ON
  // A propto density ends a run: every one stays a graph op, and only the
  // runs between them carve.
  const std::vector<double> want = run_grad(h.g, h.fills);
  const int carved = carve_islands(h.g, h.fills, h.terms, {});
  expect("propto runs between densities carve", carved > 0);
  int densities = 0;
  for (const Op& op : h.g.ops) densities += op.opcode == OP_NORMAL_LPDF;
  expect_eq("propto densities stay graph ops", densities, 16);
  const std::vector<double> got = run_grad(std::move(h.g), h.fills);
  expect("propto sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("propto v" + std::to_string(i), got[i], want[i]);
}

// A short elementwise op between two scalar runs, as the vectorize pass
// leaves in iohmm_reg.
struct VectorBinaryGraph {
  Graph g;
  Fills fills;
  std::vector<int> terms;
};

static HmmGraph build_softmax_island() {
  HmmGraph h;
  Graph& g = h.g;
  const int logits = g.add_slot(3, true);
  int acc = -1;
  const size_t start = g.ops.size();
  for (int k = 0; k < 32; ++k) {
    const int probs = g.add_slot(3, false);
    g.add_op(OP_SOFTMAX, {logits}, probs);
    const int lane = g.add_slot(1, false);
    g.add_op(OP_INDEX, {probs}, lane, {k % 3});
    if (acc < 0) {
      acc = lane;
    } else {
      const int next = g.add_slot(1, false);
      g.add_op(OP_ADD, {acc, lane}, next);
      acc = next;
    }
  }
  h.body_ops = g.ops.size() - start;
  const int lp = g.add_slot(1, false);
  g.add_op(OP_SQUARE, {acc}, lp);
  h.terms.push_back(lp);
  g.result_slot = lp;
  return h;
}

// The island calls the grouped softmax kernel with the op's group
// metadata, including one-element leaves, so the values match bit for bit.
static void test_grouped_softmax_island() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  for (int width : {1, 3}) {
    HmmGraph h;
    const int logits = h.g.add_slot(2 * width, true);
    const int probs = h.g.add_slot(2 * width, false);
    h.g.add_op(OP_SOFTMAX, {logits}, probs, {2, width, 0});
    int acc = h.g.add_slot(1, false);
    h.g.add_op(OP_INDEX, {probs}, acc, {0});
    for (int i = 0; i < 40; ++i) {
      const int next = h.g.add_slot(1, false);
      h.g.add_op(OP_SIN, {acc}, next);
      acc = next;
    }
    h.g.result_slot = acc;
    h.terms.push_back(acc);
    const auto want = run_grad(h.g, h.fills);
    const int carved = carve_islands(h.g, h.fills, h.terms, {});
    expect_eq("grouped softmax carves with its run", carved, 1);
    int grouped = 0;
    for (const auto& op : h.g.ops)
      if (op.opcode == OP_SOFTMAX) ++grouped;
    expect_eq("grouped softmax moves into the island", grouped, 0);
    const auto got = run_grad_twice(std::move(h.g), h.fills);
    expect("grouped softmax result size", got.size() == want.size());
    for (size_t i = 0; i < got.size() && i < want.size(); ++i)
      expect_exact("grouped softmax island value/gradient", got[i], want[i]);
  }
}

static void test_softmax_island_executor() {
  HmmGraph ref = build_softmax_island();
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);

  HmmGraph carved = build_softmax_island();
  expect("softmax e2e body above island threshold", carved.body_ops >= 32);
  expect("softmax e2e carved",
         carve_islands(carved.g, carved.fills, carved.terms, {}) == 1);
  const std::vector<double> got =
      run_grad_twice(std::move(carved.g), carved.fills);
  expect("softmax e2e result size", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("softmax e2e v" + std::to_string(i), got[i], want[i]);
}

// pow at a base of exactly zero, over the exponents stan-math dispatches on
// plus one that stays a parameter. Against the values, not just the ops:
// both engines used to agree on the same wrong zero. `law` is what the
// lowering would have read off the exponent's static type.
static Graph build_pow_zero(Fills& fills, std::vector<int>& terms,
                            uint8_t law) {
  Graph g;
  const int base = g.add_slot(1, true);
  const int vexp = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  auto pw = [&](int e, uint8_t v) {
    const int s = g.add_slot(1, false);
    g.add_op(OP_POW, {base, e}, s);
    g.ops.back().variant = v;
    return s;
  };
  int acc = -1;
  auto add = [&](int x) {
    if (acc < 0) {
      acc = x;
      return;
    }
    const int s = g.add_slot(1, false);
    g.add_op(OP_ADD, {acc, x}, s);
    acc = s;
  };
  for (int t = 0; t < 8; ++t) {
    add(pw(cslot(1.0), law));
    add(pw(cslot(2.0), law));
    add(pw(cslot(0.5), law));
    add(pw(vexp, kPowZeroBaseGuarded));
  }
  g.result_slot = acc;
  terms = {acc};
  return g;
}

static void check_pow_zero_law(const std::string& tag, uint8_t law,
                               const std::vector<double>& want) {
  auto at_zero = [](int64_t) { return 0.0; };

  Fills ref_fills;
  std::vector<int> ref_terms;
  Graph ref = build_pow_zero(ref_fills, ref_terms, law);
  const std::vector<double> ops =
      testutil::run_grad(std::move(ref), ref_fills, at_zero);
  expect((tag + " ops sizes").c_str(), ops.size() == want.size());
  for (size_t i = 0; i < want.size() && i < ops.size(); ++i)
    expect_close(tag + " ops v" + std::to_string(i), ops[i], want[i]);

  // The island calls the graph kernel, so it takes the same law.
  {
    const std::string what = tag + " island";
    Fills fills;
    std::vector<int> terms;
    Graph g = build_pow_zero(fills, terms, law);
    const int carved = carve_islands(g, fills, terms, {});
    expect((what + " carved==1").c_str(), carved == 1);
    const std::vector<double> got =
        testutil::run_grad(std::move(g), fills, at_zero);
    expect((what + " sizes").c_str(), got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close(what + " v" + std::to_string(i), got[i], want[i]);
  }
}

// Scalar division follows Stan's scalar reverse operation; vector division
// retains the vector kernel's overflow-safe grouping. Carving must preserve
// both rules, including their different behavior when b squared overflows.
static void test_div_extreme_matches_graph_kernel() {
  const double points[2][2] = {{1e200, 1e200}, {1e-200, 1e-200}};
  for (const auto& pt : points) {
    const double av = pt[0], bv = pt[1];
    const std::string tag = "div extreme a=" + std::to_string(av);
    // A StanLIR function whose target is a / b, scalar or over two lanes,
    // with the given law.
    const auto run = [&](int64_t lanes, uint8_t law, std::vector<double> x,
                         std::vector<double>* grad) {
      ir::Module m;
      ir::Builder b(m);
      const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
      const ir::Type t =
          lanes == 1 ? ir::Type::scalar() : ir::Type::vec((int32_t)lanes);
      const ir::ValueId a = b.param(t), c = b.param(t);
      b.target_add(b.binary(ir::BinaryOp::Div, a, c, law));
      const ir::AdResult ad = ir::build_reverse_ad(m, fn);
      ir::InterpRunner r(m, ad, fn);
      const double lp = r.forward(x.data());
      grad->assign(x.size(), 0.0);
      r.backward(grad->data());
      return lp;
    };
    {
      const testutil::RunResult graph =
          testutil::run_one_op(OP_DIV, {{av}, {bv}}, {true, true});
      std::vector<double> grad;
      const double value = run(1, kDivReplayGrouping, {av, bv}, &grad);
      expect_exact(tag + " scalar value", value, graph.value);
      expect_exact(tag + " scalar da", grad[0], graph.grad[0]);
      expect_exact(tag + " scalar db", grad[1], graph.grad[1]);
    }
    {
      const testutil::RunResult graph =
          testutil::run_op_sum(OP_DIV, 2, {{av, av}, {bv, bv}}, {true, true});
      std::vector<double> grad;
      const double value = run(2, kDivSafeGrouping, {av, av, bv, bv}, &grad);
      expect_exact(tag + " ranged value", value, av / bv + av / bv);
      for (int k = 0; k < 4; ++k)
        expect_exact(tag + " ranged d" + std::to_string(k), grad[(size_t)k],
                     graph.grad[(size_t)k]);
    }
  }
}

// fmax/fmin at ties, signed zeros and NaN, with data scalars broadcast.
// The graph kernel (scalar_binary.cpp) routes adjoints directly, and the
// island calls the same kernel. The two must agree in every bit. Each op's
// variant is the activity that lowering would record, since the graph kernel
// reads activity from its adjoint slots and the island reads it from the law.
static Graph build_extremum_edges(Fills& fills, std::vector<int>& terms,
                                  bool both_nan) {
  Graph g;
  const int p = g.add_slot(4, true);  // 0.3, 0.45, 0.6, 0.75
  const int s = g.add_slot(1, true);  // 0.3
  auto data = [&](std::vector<double> v) {
    const int slot = g.add_slot((int64_t)v.size(), false);
    fills.emplace_back(slot, std::move(v));
    return slot;
  };
  auto op = [&](uint16_t code, int a, int b, int64_t len, uint8_t law) {
    const int out = g.add_slot(len, false);
    g.add_op(code, {a, b}, out);
    g.ops.back().variant = law;
    return out;
  };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const int w = data({1e16, 1.0, -1e16, 0.5});
  std::vector<int> outs;
  auto weigh = [&](int x) { outs.push_back(op(OP_MUL, x, w, 4, 0)); };
  // The carver needs a run of at least kMinIslandOps (32) compilable ops,
  // so the block repeats until it is long enough.
  for (int rep = 0; rep < (both_nan ? 4 : 2); ++rep) {
    if (both_nan) {
      // Active NaN on both sides in lane 2 only, then NaN against data.
      const int pn = op(OP_MUL, p, data({1.0, 1.0, nan, 1.0}), 4, 0);
      const int sn = op(OP_MUL, s, data({nan}), 1, 0);
      weigh(op(OP_FMAX, pn, pn, 4, 0x3));
      // An active broadcast is safe here: NaN makes the order moot.
      weigh(op(OP_FMIN, sn, pn, 4, 0x3));
      weigh(op(OP_FMAX, pn, data({nan, nan, nan, nan}), 4, 0x1));
      weigh(op(OP_FMIN, data({nan}), pn, 4, 0x2));
    } else {
      const int d = data({0.3, 0.45, nan, -1.0});
      const int q = op(OP_MUL, p, data({1.0}), 4, 0);  // active copy of p
      weigh(op(OP_FMAX, p, d, 4, 0x1));  // var,data: ties to the var
      weigh(op(OP_FMIN, d, p, 4, 0x2));  // data,var: ties to the var
      weigh(op(OP_FMAX, p, q, 4, 0x3));  // var,var: ties to b
      weigh(op(OP_FMIN, q, p, 4, 0x3));
      // Broadcast data scalars only. An active broadcast operand sums its
      // lanes in ascending order in the island's RANGE rule (island.cpp,
      // the DIV kDivScalarLanes refusal) but in descending order in the
      // graph kernel, as Stan's tape does; main already differs there.
      // test_scalar_binary checks that order against stan-math.
      weigh(op(OP_FMIN, data({0.45}), p, 4, 0x2));
      weigh(op(OP_FMAX, p, data({0.6}), 4, 0x1));
      // Active +0 and -0: fmax(+0, -0) hands var,var to b.
      const int zp = op(OP_MUL, p, data({0.0}), 4, 0);
      const int zn = op(OP_MUL, p, data({-0.0}), 4, 0);
      weigh(op(OP_FMAX, zp, zn, 4, 0x3));
      weigh(op(OP_FMIN, zn, zp, 4, 0x3));
      weigh(op(OP_FMAX, zn, data({0.0}), 4, 0x1));
    }
  }
  for (int x : outs) {
    const int t = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {x}, t);
    terms.push_back(t);
  }
  testutil::reduce_into_result(g, terms);
  return g;
}

// run_grad compares its two evaluations with !=, which a NaN result never
// passes. This runner compares them bit for bit instead.
static std::vector<double> run_grad_bits(Graph g, const Fills& fills) {
  Executor ex(std::move(g));
  for (const auto& f : fills) {
    double* p = ex.value_ptr(f.first);
    for (size_t j = 0; j < f.second.size(); ++j) p[j] = f.second[j];
  }
  for (int64_t i = 0; i < ex.n_params(); ++i) ex.params_data()[i] = fill_at(i);
  std::vector<double> out(1 + (size_t)ex.n_params());
  out[0] = ex.gradient(out.data() + 1);
  std::vector<double> again(out.size());
  again[0] = ex.gradient(again.data() + 1);
  expect(
      "extremum second evaluation",
      std::memcmp(out.data(), again.data(), out.size() * sizeof(double)) == 0);
  return out;
}

static void test_extremum_cross_path() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  for (const bool both_nan : {false, true}) {
    const std::string tag = both_nan ? "extremum nan" : "extremum edges";
    Fills ref_fills;
    std::vector<int> ref_terms;
    Graph ref = build_extremum_edges(ref_fills, ref_terms, both_nan);
    const std::vector<double> want = run_grad_bits(std::move(ref), ref_fills);
    // want = {lp, p[0..3], s}. Only lane 2 and s meet two NaNs.
    if (both_nan) {
      expect((tag + " sizes").c_str(), want.size() == 6);
      for (size_t i : {size_t{3}, size_t{5}})
        expect((tag + " graph poisoned " + std::to_string(i)).c_str(),
               i < want.size() && std::isnan(want[i]));
      for (size_t i : {size_t{1}, size_t{2}, size_t{4}})
        expect((tag + " graph routed " + std::to_string(i)).c_str(),
               i < want.size() && std::isfinite(want[i]));
    } else {
      for (double v : want)
        expect((tag + " graph finite").c_str(), std::isfinite(v));
    }
    {
      const std::string what = tag + " island";
      Fills fills;
      std::vector<int> terms;
      Graph g = build_extremum_edges(fills, terms, both_nan);
      const int carved = carve_islands(g, fills, terms, {});
      expect((what + " carved").c_str(), carved >= 1);
      // Every fmax/fmin must sit inside an island, or the comparison would
      // run the graph kernel on both sides.
      for (const Op& o : g.ops)
        expect((what + " no graph extremum").c_str(),
               o.opcode != OP_FMAX && o.opcode != OP_FMIN);
      const std::vector<double> got = run_grad_bits(std::move(g), fills);
      expect((what + " sizes").c_str(), got.size() == want.size());
      for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
        const bool same = std::memcmp(&got[i], &want[i], sizeof(double)) == 0 ||
                          (std::isnan(got[i]) && std::isnan(want[i]));
        if (!same) {
          ++failures;
          std::printf("FAIL %s v%zu got %.17g want %.17g\n", what.c_str(), i,
                      got[i], want[i]);
        }
      }
    }
  }
}

static void test_pow_zero_base_carved() {
  check_pow_zero_law("pow zero scalar law", kPowZeroBaseScalar,
                     {8.0, 8.0, 0.0});
  check_pow_zero_law("pow zero guarded", kPowZeroBaseGuarded, {8.0, 0.0, 0.0});
}

// An island over `n_in` scalar inputs whose outputs `body` returns, built
// directly with ir::Builder. Input k reads descriptor `slots[k]` (default:
// input k) at offset `offsets[k]`.
static std::shared_ptr<SlrIsland> built_island(
    size_t n_in,
    const std::function<std::vector<ir::ValueId>(
        ir::Builder&, const std::vector<ir::ValueId>&)>& body,
    std::vector<int> slots = {}, std::vector<int64_t> offsets = {}) {
  auto m = std::make_shared<ir::Module>();
  ir::Builder b(*m);
  const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
  std::vector<ir::ValueId> params;
  for (size_t k = 0; k < n_in; ++k)
    params.push_back(b.param(ir::Type::scalar()));
  const std::vector<ir::ValueId> outs = body(b, params);
  b.set_results(outs);
  auto prog = ir::make_program(m, fn, true, false);
  prog->kind = ir::ProgramKind::Island;
  auto island = std::make_shared<SlrIsland>();
  for (size_t k = 0; k < n_in; ++k) {
    prog->ins.push_back(ir::LiveIn{"x" + std::to_string(k), 1, true, true});
    island->ins.push_back(SlrIsland::Input{k < slots.size() ? slots[k] : (int)k,
                                           k < offsets.size() ? offsets[k] : 0,
                                           1});
  }
  for (size_t k = 0; k < outs.size(); ++k)
    prog->outs.push_back(ir::LiveOut{"y" + std::to_string(k), 1, false});
  island->program = prog;
  return island;
}

static void test_incoming_gradient_accumulation() {
  // The island's adjoints add into the gradient that the rest of the graph
  // already gave x, in source order: x + x*1e16 + x*-1e16 is not x.
  auto p =
      built_island(1, [](ir::Builder& b, const std::vector<ir::ValueId>& x) {
        return std::vector<ir::ValueId>{
            b.binary(ir::BinaryOp::Mul, x[0], b.constant(1e16)),
            b.binary(ir::BinaryOp::Mul, x[0], b.constant(-1e16))};
      });
  Graph g;
  const int x = g.add_slot(1, true), output = g.add_slot(2, false);
  const int first = g.add_slot(1, false), second = g.add_slot(1, false);
  const int result = g.add_slot(1, false);
  g.add_op(OP_ISLAND, {x}, output);
  g.ops.back().udata = p.get();
  g.udata_pool.push_back(p);
  g.add_op(OP_INDEX, {output}, first, {0});
  g.add_op(OP_INDEX, {output}, second, {1});
  g.add_op(OP_ADD_N, {x, first, second}, result);
  g.result_slot = result;
  Executor ex(std::move(g));
  for (double value : {.3, -.71, 1.13}) {
    ex.params_data()[0] = value;
    stan::math::nested_rev_autodiff scope;
    stan::math::var parameter = value;
    stan::math::var a = parameter * 1e16, b = parameter * -1e16;
    stan::math::var total = (parameter + a) + b;
    stan::math::grad(total.vi_);
    for (int repetition = 0; repetition < 2; ++repetition) {
      double gradient;
      expect_exact("incoming gradient value", ex.gradient(&gradient),
                   total.val());
      expect_exact("incoming gradient source order", gradient, parameter.adj());
    }
  }
}

static void test_incoming_gradient_aliases() {
  // One graph slot feeds the island twice, or the island and three other
  // terms: every use adds its adjoint.
  for (bool shared_input : {false, true}) {
    auto p = built_island(
        shared_input ? 2 : 1,
        [&](ir::Builder& b, const std::vector<ir::ValueId>& x) {
          return std::vector<ir::ValueId>{
              shared_input ? b.binary(ir::BinaryOp::Mul, x[0], x[1])
                           : b.binary(ir::BinaryOp::Mul, x[0], b.constant(2))};
        });
    Graph g;
    const int x = g.add_slot(1, true), output = g.add_slot(1, false);
    const int result = g.add_slot(1, false);
    if (shared_input)
      g.add_op(OP_ISLAND, {x, x}, output);
    else
      g.add_op(OP_ISLAND, {x}, output);
    g.ops.back().udata = p.get();
    g.udata_pool.push_back(p);
    g.add_op(OP_ADD_N, {x, x, x, output}, result);
    g.result_slot = result;
    Executor ex(std::move(g));
    for (double value : {.25, -.5, 1.0}) {
      ex.params_data()[0] = value;
      double gradient;
      const double lp = ex.gradient(&gradient);
      expect_exact("aliased input value", lp,
                   3 * value + (shared_input ? value * value : 2 * value));
      expect_exact("aliased input existing gradient", gradient,
                   3 + (shared_input ? 2 * value : 2));
    }
  }
}

// A recurrence threaded through ATAN2, a unary from the generated list, a
// cdf and an integer-outcome lpmf. Each runs as a call of the graph's own
// kernel, so the reference is the same graph uncarved, bit for bit.
static void test_kernel_call_ops_carved() {
  Graph g;
  Fills fills;
  const int p0 = g.add_slot(1, true);
  const int p1 = g.add_slot(1, true);
  const int seed_vec = g.add_slot(2, true);
  const int seed = g.add_slot(1, false);
  g.add_op(OP_INDEX, {seed_vec}, seed, {0});
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  int acc = seed;
  for (int t = 0; t < 12; ++t) {
    // inv_logit keeps the recurrence in (0, 1), and tanh below goes negative.
    const int il = g.add_slot(1, false);
    g.add_op(OP_INV_LOGIT, {acc}, il);
    const int pw = g.add_slot(1, false);
    g.add_op(OP_ATAN2, {il, p1}, pw);
    const int sq = g.add_slot(1, false);
    g.add_op(OP_SQUARE, {pw}, sq);
    const int lg = g.add_slot(1, false);
    g.add_op(OP_LGAMMA, {sq}, lg);  // generated-unary list
    const int sm = g.add_slot(1, false);
    g.add_op(OP_ADD, {lg, cslot(0.15 * t + 0.4)}, sm);
    const int cd = g.add_slot(1, false);
    stanli::testutil::add_density(g, OP_NORMAL_LCDF,
                                  {cslot(0.3), sm, cslot(2.0)}, cd);  // cdf
    const int pm = g.add_slot(1, false);
    {
      Op lp;  // poisson_lpmf(2 | exp-ish rate): int outcome rides in idata
      lp.opcode = OP_POISSON_LPMF;
      lp.n_in = 1;
      lp.in[0] = sq;
      lp.out = pm;
      lp.variant = 0x01;  // rate active; propto OFF
      g.idata_pool.push_back({2});
      lp.idata = g.idata_pool.back().data();
      lp.n_idata = 1;
      g.ops.push_back(lp);
    }
    const int nx = g.add_slot(1, false);
    g.add_op(OP_ADD, {cd, pm}, nx);
    const int th = g.add_slot(1, false);
    g.add_op(OP_TANHV, {nx}, th);
    acc = th;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {acc, p0}, lp);
  g.result_slot = lp;
  std::vector<int> terms{lp};

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  const int carved = carve_islands(g, fills, terms, {});
  expect("callops carved==1", carved == 1);
  // The kernel-call ops run inside the island as kernel sites, each bound
  // to its kernel.
  for (const Op& op : g.ops) {
    if (op.opcode != OP_ISLAND) continue;
    const auto& island = *static_cast<const SlrIsland*>(op.udata);
    int calls = 0;
    for (const ir::Op& o : island.program->module->ops)
      calls += o.kind == ir::OpKind::CallKernel;
    expect("call ops run as kernel sites", calls > 0);
    for (const ir::KernelSite& site : island.program->module->sites)
      expect("call site bound to its kernel",
             site.forward != nullptr && site.backward != nullptr);
  }
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  expect("callops sizes", got.size() == want.size());
  expect("callops forward/reverse bitwise",
         got.size() == want.size() &&
             std::memcmp(got.data(), want.data(),
                         got.size() * sizeof(double)) == 0);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("callops v" + std::to_string(i), got[i], want[i]);
}

// More live-ins than Op::in holds: the carver packs the leading ones with a
// CONCAT2 chain, as necessity islands do, and the gradient matches the ops.
static void test_packed_live_ins_carve(int n) {
  const std::string what = "livein" + std::to_string(n);
  Graph g;
  Fills fills;
  std::vector<int> ps;
  for (int k = 0; k < n; ++k) ps.push_back(g.add_slot(1, true));
  int acc = ps[0];
  for (int k = 1; k < n; ++k) {
    const int s = g.add_slot(1, false);
    g.add_op(k % 2 ? OP_ADD : OP_MUL, {acc, ps[k]}, s);
    acc = s;
  }
  for (int k = 0; k < 200; ++k) {
    const int s = g.add_slot(1, false);
    g.add_op(OP_TANHV, {acc}, s);
    acc = s;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_SQUARE, {acc}, lp);
  g.result_slot = lp;
  std::vector<int> terms{lp};
  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  const int carved = carve_islands(g, fills, terms, {});
  expect((what + " carved==1").c_str(), carved == 1);
  int concats = 0, island_inputs = -1;
  for (const Op& op : g.ops) {
    concats += op.opcode == OP_CONCAT2;
    if (op.opcode == OP_ISLAND) island_inputs = op.n_in;
  }
  expect((what + " packs the leading live-ins").c_str(), concats == n - 6);
  expect((what + " island reads six inputs").c_str(), island_inputs == 6);
  const std::vector<double> got = run_grad(std::move(g), fills);
  expect((what + " gradient size").c_str(), got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(what + " v" + std::to_string(i), got[i], want[i]);
}

static void test_six_live_ins_ok() {
  Graph g;
  Fills fills;
  std::vector<int> ps;
  for (int k = 0; k < 6; ++k) ps.push_back(g.add_slot(1, true));
  int acc = ps[0];
  for (int k = 1; k < 6; ++k) {
    const int s = g.add_slot(1, false);
    g.add_op(OP_ADD, {acc, ps[k]}, s);
    acc = s;
  }
  for (int k = 0; k < 40; ++k) {
    const int s = g.add_slot(1, false);
    g.add_op(OP_TANHV, {acc}, s);
    acc = s;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_SQUARE, {acc}, lp);
  g.result_slot = lp;
  std::vector<int> terms{lp};

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  const int carved = carve_islands(g, fills, terms, {});
  expect("livein6 carved==1", carved == 1);
  const std::vector<double> got = run_grad(std::move(g), fills);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("livein6 v" + std::to_string(i), got[i], want[i]);
}

// Necessity-region lowering can need more logical live-ins than Op::in can
// name.  It concatenates a leading group into one graph descriptor, while
// the program's inputs keep their offsets in it.  The CONCAT2 backward must
// then distribute the packed adjoints to the original parameters.
static Graph build_packed_live_ins() {
  Graph g;
  std::vector<int> params;
  for (int k = 0; k < 7; ++k) params.push_back(g.add_slot(1, true));
  const int packed = g.add_slot(2, false);
  g.add_op(OP_CONCAT2, {params[0], params[1]}, packed);
  // Inputs 0 and 1 read the packed descriptor at offsets 0 and 1; inputs 2
  // to 6 read descriptors 1 to 5.
  auto p = built_island(7,
                        [](ir::Builder& b, const std::vector<ir::ValueId>& x) {
                          ir::ValueId acc = x[0];
                          for (int k = 1; k < 7; ++k)
                            acc = b.binary(ir::BinaryOp::Add, acc, x[k]);
                          return std::vector<ir::ValueId>{acc};
                        },
                        {0, 0, 1, 2, 3, 4, 5}, {0, 1, 0, 0, 0, 0, 0});

  Op island;
  island.opcode = OP_ISLAND;
  island.n_in = 6;
  island.in[0] = packed;
  for (int k = 1; k < 6; ++k) island.in[k] = params[k + 1];
  island.out = g.add_slot(1, false);
  island.udata = p.get();
  g.udata_pool.push_back(p);
  g.ops.push_back(island);
  g.result_slot = island.out;
  return g;
}

static void test_packed_live_ins() {
  double want_lp = 0.0;
  for (int k = 0; k < 7; ++k) want_lp += fill_at(k);
  const std::vector<double> got = run_grad(build_packed_live_ins(), {});
  expect("packed live-ins result width", got.size() == 8);
  if (got.size() != 8) return;
  expect_close("packed value", got[0], want_lp);
  for (int k = 0; k < 7; ++k)
    expect_close("packed gradient", got[(size_t)k + 1], 1.0);
}

// A slot PRODUCED BEFORE the region, then read and updated in place inside
// it, and read again after: it is a live-in and a live-out at once. If the
// island's extraction wrote that same slot, its adjoint buffer would hold
// two different quantities at once -- the extraction's backward leaves
// d(lp)/d(slot-after-region) there, and the island's backward then adds
// d(lp)/d(slot-before-region) on top. The producer's backward, which runs
// later in the reverse sweep, would read the sum and double-count. The
// extraction gets a fresh slot instead, so this checks the gradient with
// respect to the producer's own parameter. The carver now lets in-place
// updates join a run that produced their vector, so here the producer joins
// the island too, and the gradient check covers that case.
static void test_live_in_and_out_slot() {
  Graph g;
  Fills fills;
  const int seedp = g.add_slot(1, true);  // feeds the producer
  const int a = g.add_slot(1, true);
  const int vec = g.add_slot(10, false);
  g.add_op(OP_REP_VEC, {seedp}, vec);  // the producer, before the region
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  // Each lane reads vec[k] (the producer's value), and writes vec[k]
  // destructively, exactly as an unrolled `x[k] = f(x[k])` loop lowers.
  for (int k = 0; k < 10; ++k) {
    const int e = g.add_slot(1, false);
    g.add_op(OP_INDEX, {vec}, e, {k});
    const int m = g.add_slot(1, false);
    g.add_op(OP_MUL, {e, a}, m);
    const int s1 = g.add_slot(1, false);
    g.add_op(OP_ADD, {m, cslot(0.2 * k)}, s1);
    const int t = g.add_slot(1, false);
    g.add_op(OP_TANHV, {s1}, t);
    Op si;  // destructive, as make_inplace_updates emits
    si.opcode = OP_SET_INDEX_INPLACE;
    si.n_in = 2;
    si.in[0] = vec;
    si.in[1] = t;
    si.out = vec;
    g.idata_pool.push_back({k});
    si.idata = g.idata_pool.back().data();
    si.n_idata = 1;
    g.ops.push_back(si);
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_LOG_SUM_EXP, {vec}, lp);
  g.result_slot = lp;
  std::vector<int> terms{lp};

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  const int carved = carve_islands(g, fills, terms, {});
  // The run produces vec (REP_VEC), so its in-place updates join it: one
  // island holds the producer, every lane and every update.
  expect_eq("liveinout carved", carved, 1);
  int inplace = 0;
  for (const Op& op : g.ops) inplace += op.opcode == OP_SET_INDEX_INPLACE;
  expect_eq("liveinout updates join the island", inplace, 0);
  const std::vector<double> got = run_grad(std::move(g), fills);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("liveinout v" + std::to_string(i), got[i], want[i]);
}

static Graph build_slice_island(int n_updates, int width,
                                std::vector<int>& terms) {
  Graph g;
  const int seed = g.add_slot(1, true);
  const int rhs = g.add_slot(2, true);
  const int vec = g.add_slot(width, false);
  g.add_op(OP_REP_VEC, {seed}, vec);  // vector-out barrier before the region
  for (int k = 0; k < n_updates; ++k)
    // Repeated overlapping windows exercise last-write-wins in the generated
    // adjoint: each later MOVR must consume the cells before an earlier one.
    g.add_op(OP_SET_SLICE_INPLACE, {vec, rhs}, vec, {k % 5});
  const int lp = g.add_slot(1, false);
  g.add_op(OP_LOG_SUM_EXP, {vec}, lp);
  g.result_slot = lp;
  terms.push_back(lp);
  return g;
}

// An in-place update ends a run, so a chain of them stays graph ops.
static void test_inplace_slices_stay() {
  std::vector<int> ref_terms;
  Graph ref = build_slice_island(36, 40, ref_terms);
  const std::vector<double> want = run_grad(std::move(ref), {});

  std::vector<int> terms;
  Graph g = build_slice_island(36, 40, terms);
  Fills fills;
  const size_t before = g.ops.size();
  expect_eq("slice inplace none carved", carve_islands(g, fills, terms, {}), 0);
  expect("slice inplace ops unchanged", g.ops.size() == before);
  const std::vector<double> got = run_grad(std::move(g), {});
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("slice island v" + std::to_string(i), got[i], want[i]);
}

// The hmm region's densities are `normal_lpdf(y | mu, sigma)` with y a fill
// slot and mu/sigma parameters, so the generated adjoint should ask
// stan-math for two partials out of three.
static std::vector<uint8_t> hmm_density_masks(Graph& g, const Fills& fills,
                                              const std::vector<int>& terms) {
  std::vector<uint8_t> masks;
  if (carve_islands(g, fills, terms, {}) != 1) return masks;
  for (const Op& op : g.ops) {
    if (op.opcode != OP_ISLAND) continue;
    const ir::Module& m =
        *static_cast<const SlrIsland*>(op.udata)->program->module;
    for (const ir::KernelSite& site : m.sites)
      if (site.opcode == OP_NORMAL_LPDF) masks.push_back(site.adjoint_mask);
  }
  return masks;
}

static void test_density_mask_data_argument() {
  HmmGraph h = build_hmm(8);
  const std::vector<uint8_t> masks = hmm_density_masks(h.g, h.fills, h.terms);
  expect_eq("mask: densities differentiated", (int)masks.size(), 16);
  int wrong = 0;
  for (uint8_t m : masks)
    if (m != 0x6) ++wrong;
  expect_eq("mask: data outcome dropped", wrong, 0);
}

// The masks remove partials the graph discards, so lp and every gradient
// must come out to the bit of the uncarved graph -- not close, identical.
static void test_density_mask_gradient_identical() {
  HmmGraph on = build_hmm(8);
  expect("mask: carved", carve_islands(on.g, on.fills, on.terms, {}) == 1);
  const std::vector<double> got = run_grad(std::move(on.g), on.fills);
  HmmGraph off = build_hmm(8);
  const std::vector<double> want = run_grad(std::move(off.g), off.fills);
  expect("mask: sizes", got.size() == want.size());
  int wrong = 0;
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    if (got[i] != want[i]) ++wrong;
  expect_eq("mask: bitwise identical", wrong, 0);
}

// Statement and ternary islands mark a live-in active only when a parameter
// reaches its slot (lower_stmt.cpp, mark_live_in_activity). The fixture mixes
// data and parameters in a reject() guard, an if/else, a ternary whose value
// feeds a later island, a local that holds data before a parameter, and a
// region with more live-ins than an op has inputs.
struct LiveInCensus {
  int islands = 0, live_ins = 0, inactive = 0, packed_mixed = 0, native = 0;
  // Islands with neither a live-out nor a target term (checks that may
  // reject), and how many of them have an adjoint program anyway.
  int checks = 0, checks_with_adjoint = 0;
  size_t adjoint = 0;
  // Each island's plain function: its op kinds and subkinds, in order.
  std::vector<std::vector<int>> forward;
};
// The ops of a function, nested regions included.
static int64_t function_ops(const ir::Module& m, uint32_t region) {
  int64_t n = 0;
  for (uint32_t oi : m.regions[region].ops) {
    ++n;
    const ir::Op& op = m.ops[oi];
    for (int r = 0; r < op.n_regions; ++r)
      n += function_ops(m, op.first_region + (uint32_t)r);
  }
  return n;
}
static void forward_kinds(const ir::Module& m, uint32_t region,
                          std::vector<int>* kinds) {
  for (uint32_t oi : m.regions[region].ops) {
    const ir::Op& op = m.ops[oi];
    kinds->push_back((int)op.kind * 256 + op.sub);
    for (int r = 0; r < op.n_regions; ++r)
      forward_kinds(m, op.first_region + (uint32_t)r, kinds);
  }
}
static LiveInCensus live_in_census(const CompiledModel& cm) {
  LiveInCensus c;
  for (const Op& op : cm.graph.ops) {
    if (op.opcode != OP_ISLAND) continue;
    const auto& island = *static_cast<const SlrIsland*>(op.udata);
    const ir::StanLirProgram& p = *island.program;
    const ir::Module& m = *p.module;
    ++c.islands;
    // A check runs values only: it has nothing to differentiate.
    const bool check = p.outs.empty() && !p.has_target;
    c.checks += check;
    c.checks_with_adjoint += check && p.ad.bwd_fn != ir::kNone;
    c.native += p.ad.bwd_fn != ir::kNone || (check && p.plain_fn != ir::kNone);
    if (p.ad.bwd_fn != ir::kNone)
      c.adjoint += function_ops(m, m.functions[p.ad.bwd_fn].body);
    std::map<int, std::pair<bool, bool>> by_input;  // any active, any data
    for (size_t k = 0; k < p.ins.size(); ++k) {
      ++c.live_ins;
      c.inactive += !p.ins[k].active;
      auto& seen = by_input[island.ins[k].input];
      (p.ins[k].active ? seen.first : seen.second) = true;
    }
    for (const auto& [input, seen] : by_input)
      c.packed_mixed += seen.first && seen.second;
    std::vector<int> kinds;
    forward_kinds(m, m.functions[p.plain_fn].body, &kinds);
    c.forward.push_back(std::move(kinds));
  }
  return c;
}
// The fixture's target in Stan Math's var arithmetic, as CmdStan would
// evaluate it; throws std::domain_error where the model rejects.
static double live_in_reference(const DataMap& d, const double* x,
                                double* grad) {
  using stan::math::var;
  stan::math::nested_rev_autodiff nested;
  const auto& yv = d.at("y").r;
  const auto vec = [&](const char* name) {
    const auto& r = d.at(name).r;
    return Eigen::Map<const Eigen::VectorXd>(r.data(), (Eigen::Index)r.size())
        .eval();
  };
  const Eigen::VectorXd y = vec("y"), z = vec("z"), w = vec("w"), u = vec("u"),
                        v = vec("v");
  const double ymin = d.at("ymin").r[0];
  const int N = (int)yv.size();
  var ls = x[0], k = x[1], mu = x[2];
  var sigma = stan::math::exp(ls);
  var inv_k = stan::math::inv(k);
  if (k < 0 && stan::math::max(stan::math::subtract(y, ymin)) / sigma > -inv_k)
    throw std::domain_error("guard");
  var lp = 0;
  if (stan::math::abs(k) > 1e-15)
    lp += -(1 + inv_k) * stan::math::sum(stan::math::log1p(stan::math::multiply(
                             stan::math::subtract(y, ymin), k / sigma))) -
          N * stan::math::log(sigma);
  else
    lp += -stan::math::sum(stan::math::subtract(y, ymin)) / sigma -
          N * stan::math::log(sigma);
  var t = mu > 0 ? var(stan::math::dot_product(z, y)) : mu * z[0];
  if (t > sigma)
    lp += -0.5 * stan::math::square(t - mu);
  else
    lp += stan::math::normal_lpdf(z, mu, sigma);
  var acc = ymin;
  for (int n = 0; n < 2; ++n) {
    if (mu > y[n])
      acc = acc * z[n];
    else
      acc = acc + mu;
    lp += -0.5 * stan::math::square(acc);
  }
  if (stan::math::sum(stan::math::multiply(w, mu)) < sigma)
    lp += stan::math::sum(stan::math::multiply(y, mu)) +
          stan::math::sum(stan::math::multiply(z, k)) +
          stan::math::sum(stan::math::multiply(w, sigma)) +
          stan::math::sum(stan::math::multiply(u, mu)) +
          stan::math::sum(stan::math::multiply(v, k)) + mu * k * sigma;
  lp.grad();
  grad[0] = ls.adj();
  grad[1] = k.adj();
  grad[2] = mu.adj();
  return lp.val();
}
// lp and gradient at each point, or the reject message in place of lp.
struct LiveInRun {
  std::vector<double> values;
  std::vector<std::string> rejects;
};
static LiveInRun run_live_in_points(
    CompiledModel& cm, const std::vector<std::array<double, 3>>& pts) {
  Executor ex(std::move(cm.graph));
  cm.bind(ex);
  LiveInRun out;
  expect("live-in activity: three parameters", ex.n_params() == 3);
  for (const auto& pt : pts) {
    for (int i = 0; i < 3; ++i) ex.params_data()[i] = pt[(size_t)i];
    double g[3] = {};
    try {
      const double lp = ex.gradient(g);
      out.values.insert(out.values.end(), {lp, g[0], g[1], g[2]});
      out.rejects.emplace_back();
    } catch (const std::exception& e) {
      out.rejects.emplace_back(e.what());
    }
  }
  return out;
}
// Ternaries lowered to OP_COMPARE + OP_SELECT (lower_stmt.cpp,
// try_lower_select). tests/fixtures/select_ternary.stan has a changepoint
// loop and an arm that overflows to NaN, both of which lower to a select,
// and three ternaries that keep their island: one arm calls log, one divides,
// and one condition short-circuits.
struct SelectCensus {
  int selects = 0, wide_selects = 0, compares = 0, islands = 0, loops = 0,
      loop_selects = 0;
};
static SelectCensus select_census(const CompiledModel& cm) {
  SelectCensus c;
  for (const Op& op : cm.graph.ops) {
    if (op.opcode == OP_SELECT) {
      ++c.selects;
      c.wide_selects += cm.graph.slots[(size_t)op.out].len > 1;
    }
    c.compares += op.opcode == OP_COMPARE;
    c.islands += op.opcode == OP_ISLAND;
    if (op.opcode == OP_LOOP) {
      ++c.loops;
      const auto& loop = *static_cast<const StructuredLoop*>(op.udata);
      for (const Op& body : loop.body.ops) {
        c.loop_selects += body.opcode == OP_SELECT;
        c.islands += body.opcode == OP_ISLAND;
      }
    }
  }
  return c;
}
// The fixture's target as CmdStan evaluates it: only the taken arm runs.
static double select_reference(const DataMap& d, const double* p,
                               double* grad) {
  using stan::math::var;
  stan::math::nested_rev_autodiff nested;
  const auto& x = d.at("x").r;
  const auto& yr = d.at("y").r;
  const int N = (int)x.size();
  var b1 = p[0], b2 = p[1], xc = p[2], theta = p[3];
  std::vector<var> beta{b1, b2};
  var lp = 0;
  lp += stan::math::normal_lpdf<true>(beta, 0, 1);
  lp += stan::math::normal_lpdf<true>(theta, 0, 1);
  Eigen::Matrix<var, Eigen::Dynamic, 1> mu(N);
  for (int n = 0; n < N; ++n) mu[n] = (x[n] < xc ? b1 : b2) * x[n];
  const Eigen::VectorXd y =
      Eigen::Map<const Eigen::VectorXd>(yr.data(), (Eigen::Index)N);
  lp += stan::math::normal_lpdf<true>(y, mu, 1);
  lp += theta > -50 ? var(-theta) : var(stan::math::NOT_A_NUMBER);
  lp += theta > 1 ? stan::math::log(theta) : -0.5 * theta;
  lp += theta > 0 ? 1 / (1 + theta) : 1 / theta;
  lp += (theta > 0 && xc > 0) ? b1 : b2;
  lp.grad();
  grad[0] = b1.adj();
  grad[1] = b2.adj();
  grad[2] = xc.adj();
  grad[3] = theta.adj();
  return lp.val();
}
static std::vector<double> run_select_points(
    CompiledModel& cm, const std::vector<std::array<double, 4>>& pts) {
  Executor ex(std::move(cm.graph));
  cm.bind(ex);
  std::vector<double> out;
  expect("select: four parameters", ex.n_params() == 4);
  for (const auto& pt : pts) {
    for (int i = 0; i < 4; ++i) ex.params_data()[i] = pt[(size_t)i];
    double g[4] = {};
    const double lp = ex.gradient(g);
    out.insert(out.end(), {lp, g[0], g[1], g[2], g[3]});
  }
  return out;
}
static void test_select_ternary() {
  const std::string mir = slurp("tests/fixtures/select_ternary.mir");
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/select_ternary.json"));
  // The changepoint xc falls between different x at each point, and theta
  // takes every arm of the island ternaries.
  const std::vector<std::array<double, 4>> pts = {{0.3, -0.7, -0.6, 0.7},
                                                  {-1.1, 0.4, 0.5, 1.4},
                                                  {0.8, 1.9, 1.7, -0.3},
                                                  {0.2, 0.25, 0.25, 2.5}};
  CompiledModel cm = compile_model(mir, data);
  const SelectCensus got = select_census(cm);
  // The loop's first lane stays scalar; the other five widen.
  expect_eq("select: selects", got.selects, 3);
  expect_eq("select: one widened select", got.wide_selects, 1);
  expect("select: compares", got.compares >= 3);
  expect_eq("select: unsafe ternaries keep islands", got.islands, 3);
  {
    // At 32 trips and more a loop whose ternary needs an island stays a
    // retained loop. With the select it unrolls, and reroll widens it.
    std::string json = "{\"N\": 40, \"big\": 1e308, \"x\": [";
    for (int n = 0; n < 40; ++n)
      json += (n ? ", " : "") + std::to_string(0.1 * n - 2.0);
    json += "], \"y\": [";
    for (int n = 0; n < 40; ++n)
      json += (n ? ", " : "") + std::to_string(0.05 * n);
    json += "]}";
    const SelectCensus wide =
        select_census(compile_model(mir, DataMap::from_json(json)));
    expect_eq("select 40 trips: no retained loop", wide.loops, 0);
    expect_eq("select 40 trips: one widened select", wide.wide_selects, 1);
  }
  const std::vector<double> run = run_select_points(cm, pts);
  size_t at = 0;
  for (size_t i = 0; i < pts.size(); ++i) {
    double g[4];
    const double lp = select_reference(data, pts[i].data(), g);
    const std::string tag = "select point " + std::to_string(i);
    expect((tag + " finite").c_str(), std::isfinite(run[at]));
    expect_close(tag + " lp", run[at++], lp);
    for (int j = 0; j < 4; ++j)
      expect_close(tag + " grad " + std::to_string(j), run[at++], g[j]);
  }
  if (!debug_switches_available()) return;
  // Every other route computes the same values bit for bit: the islands
  // the select replaces, the scalar lanes before reroll, and a structured
  // loop whose body now keeps the select instead of refusing.
  const auto bitwise = [&](const char* what,
                           std::vector<const char*> switches) {
    for (const char* sw : switches) test_setenv(sw, "1", 1);
    CompiledModel other = compile_model(mir, data);
    for (const char* sw : switches) test_unsetenv(sw);
    const SelectCensus census = select_census(other);
    const std::vector<double> values = run_select_points(other, pts);
    expect((std::string("select bitwise ") + what).c_str(), values == run);
    return census;
  };
  const SelectCensus islands = bitwise("against islands", {"STANLI_NO_SELECT"});
  expect_eq("select off: no selects", islands.selects, 0);
  expect_eq("select off: islands", islands.islands, 6 + 1 + 3);
  const SelectCensus scalar = bitwise(
      "without lane passes", {"STANLI_NO_REROLL", "STANLI_NO_PARTITION"});
  expect_eq("select scalar lanes", scalar.selects, 6 + 1);
  const SelectCensus loop =
      bitwise("in a structured loop", {"STANLI_STRUCTURED_LOOPS"});
  expect_eq("select structured: one loop", loop.loops, 1);
  // A loop body lowers the changepoint to an if node that runs the taken
  // arm only (region_expr), so it needs neither a select nor an island.
  expect_eq("select structured: no select in the body", loop.loop_selects, 0);
  expect_eq("select structured: no island in the body", loop.islands, 3);
}

static void test_live_in_activity() {
  const std::string mir = slurp("tests/fixtures/island_live_in_activity.mir");
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/island_live_in_activity.json"));
  // Every branch of every island is taken at some point; the last point
  // fails the guard (k < 0 and max(y - ymin) / sigma = 2.5 > -1/k = 2).
  const std::vector<std::array<double, 3>> pts = {{0.1, 0.3, 0.7},
                                                  {-0.4, -0.05, -0.3},
                                                  {0.2, 1e-17, 2.0},
                                                  {0.3, 0.2, 1.75},
                                                  {0.0, -0.5, 0.3}};
  CompiledModel cm = compile_model(mir, data);
  const LiveInCensus got = live_in_census(cm);
  expect("live-in activity: islands", got.islands >= 6);
  expect("live-in activity: every island native", got.native == got.islands);
  expect_eq("live-in activity: check islands run values only",
            got.checks_with_adjoint, 0);
  expect("live-in activity: data live-ins inactive", got.inactive >= 8);
  expect("live-in activity: parameter live-ins active",
         got.inactive < got.live_ins);
  expect("live-in activity: a packed descriptor mixes activity",
         got.packed_mixed > 0);
  const LiveInRun run = run_live_in_points(cm, pts);
  expect_eq("live-in activity: one guard reject",
            (int)std::count_if(run.rejects.begin(), run.rejects.end(),
                               [](const std::string& m) { return !m.empty(); }),
            1);
  expect("live-in activity: reject message",
         run.rejects.back().find("guard: found k, sigma = -0.51") !=
             std::string::npos);
  size_t at = 0;
  for (size_t i = 0; i + 1 < pts.size(); ++i) {
    double g[3];
    const double lp = live_in_reference(data, pts[i].data(), g);
    const std::string tag = "live-in activity point " + std::to_string(i);
    expect_close(tag + " lp", run.values[at++], lp);
    for (int j = 0; j < 3; ++j)
      expect_close(tag + " grad " + std::to_string(j), run.values[at++], g[j]);
  }
  bool reference_rejects = false;
  try {
    double g[3];
    live_in_reference(data, pts.back().data(), g);
  } catch (const std::domain_error&) {
    reference_rejects = true;
  }
  expect("live-in activity: reference rejects too", reference_rejects);

  // Against the all-active binding: the same forward ops in the same order,
  // less adjoint code, and the same values bit for bit.
  if (!debug_switches_available()) return;
  test_setenv("STANLI_NO_LIVE_IN_ACTIVITY", "1", 1);
  CompiledModel all = compile_model(mir, data);
  test_unsetenv("STANLI_NO_LIVE_IN_ACTIVITY");
  const LiveInCensus want = live_in_census(all);
  expect_eq("live-in activity off: islands", want.islands, got.islands);
  expect_eq("live-in activity off: every live-in active", want.inactive, 0);
  expect("live-in activity: forward ops unchanged",
         want.forward == got.forward);
  expect("live-in activity: less adjoint code", got.adjoint < want.adjoint);
  const LiveInRun base = run_live_in_points(all, pts);
  expect("live-in activity: same rejects", base.rejects == run.rejects);
  expect("live-in activity: sizes", base.values.size() == run.values.size());
  expect("live-in activity: bitwise identical",
         base.values.size() == run.values.size() &&
             std::memcmp(base.values.data(), run.values.data(),
                         run.values.size() * sizeof(double)) == 0);
}

// Guard chains: statements that reject on parameters, each lowered to its
// own island.
struct GuardRun {
  std::vector<double> values;        // lp and gradient at each point that ran
  std::vector<std::string> rejects;  // exception type and text, or empty
};
static GuardRun run_guard_points(const CompiledModel& cm,
                                 const std::vector<std::vector<double>>& pts) {
  Executor ex(cm.graph);
  cm.bind(ex);
  GuardRun out;
  for (const auto& pt : pts) {
    expect("guard chain: parameter count", ex.n_params() == (int64_t)pt.size());
    for (size_t i = 0; i < pt.size(); ++i) ex.params_data()[i] = pt[i];
    std::vector<double> g(pt.size());
    try {
      const double lp = ex.gradient(g.data());
      out.values.push_back(lp);
      out.values.insert(out.values.end(), g.begin(), g.end());
      out.rejects.emplace_back();
    } catch (const std::domain_error& e) {
      out.rejects.emplace_back(std::string("domain_error: ") + e.what());
    } catch (const std::exception& e) {
      out.rejects.emplace_back(std::string("exception: ") + e.what());
    }
  }
  return out;
}
static int count_opcode(const Graph& g, int opcode) {
  return (int)std::count_if(g.ops.begin(), g.ops.end(),
                            [&](const Op& op) { return op.opcode == opcode; });
}
// Each guard rejects in its own place, with the first failing statement's
// exception: its type and its text.
static void test_guard_chain_reject_order() {
  const std::string mir = slurp("tests/fixtures/island_guard_chain.mir");
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/island_guard_chain.json"));
  const std::vector<std::vector<double>> pts = {
      {20.0, -1.0}, {20.0, 1.0}, {0.5, 11.0}, {9.7, 1.0}, {0.5, 1.0}};
  const GuardRun run = run_guard_points(compile_model(mir, data), pts);
  const char* want[] = {"b out of range; found b = -1",
                        "a out of range; found a = 20", "log1p",
                        "a too close to the edge; found a = 9.7"};
  for (size_t i = 0; i < 4; ++i)
    expect("guard chain reject " + std::to_string(i) + ": " + run.rejects[i],
           run.rejects[i].find(want[i]) != std::string::npos);
  expect("guard chain: the last point runs", run.rejects[4].empty());
}

// A parameter-dependent while loop holding poisson_log_lpmf and log2()
// against the same terms written outside one, where the flat path unrolls a
// data-bounded for. The trip count is 2 below zero and 3 above it.
static void test_while_lpmf_region_matches_flat() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const auto observations = [] {
    DataMap data;
    data.set_int("N", 3);
    data.set_int_array("y", {2, 0, 5});
    return data;
  };
  CompiledModel region = compile_model(
      slurp("tests/fixtures/while_lpmf_region.mir"), observations());
  // Also turn structured loops off, so that the loop becomes a StanLIR
  // island.
  test_setenv("STANLI_STRUCTURED_LOOPS", "0", 1);
  CompiledModel island_region = compile_model(
      slurp("tests/fixtures/while_lpmf_region.mir"), observations());
  test_unsetenv("STANLI_STRUCTURED_LOOPS");
  expect("while fixture lowers an island",
         count_opcode(island_region.graph, OP_ISLAND) > 0);
  Executor region_ex(std::move(region.graph));
  region.bind(region_ex);
  Executor island_ex(std::move(island_region.graph));
  island_region.bind(island_ex);

  for (double eta : {-0.3, -1.25, 0.4, 1.5}) {
    DataMap data = observations();
    data.set_int("reps", eta > 0 ? 3 : 2);
    CompiledModel flat =
        compile_model(slurp("tests/fixtures/while_lpmf_flat.mir"), data);
    Executor flat_ex(std::move(flat.graph));
    flat.bind(flat_ex);

    const std::string tag = "while lpmf eta=" + std::to_string(eta);
    double region_grad = 0, flat_grad = 0;
    region_ex.params_data()[0] = eta;
    flat_ex.params_data()[0] = eta;
    const double region_lp = region_ex.gradient(&region_grad);
    island_ex.params_data()[0] = eta;
    double island_grad;
    const double island_lp = island_ex.gradient(&island_grad);
    const double flat_lp = flat_ex.gradient(&flat_grad);
    expect_exact(tag + " lp", region_lp, flat_lp);
    expect_exact(tag + " grad", region_grad, flat_grad);
    expect_exact(tag + " island lp", island_lp, flat_lp);
    expect_exact(tag + " island grad", island_grad, flat_grad);
  }
}

// Run islands on short-lived workers that share the graph's payloads while
// each executor owns its scratch.
static void test_worker_lifetimes() {
  {
    const Graph graph = build_packed_live_ins();
    std::vector<int> ok(4, 1);
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t] {
        stan::math::ChainableStack tape;
        Executor ex(graph);
        for (int repeat = 0; repeat < 6; ++repeat) {
          for (int64_t i = 0; i < ex.n_params(); ++i)
            ex.params_data()[i] = t + repeat + 1;
          std::vector<double> grad((size_t)ex.n_params());
          const double value = ex.gradient(grad.data());
          ok[t] &= value == 7.0 * (t + repeat + 1);
          for (double derivative : grad) ok[t] &= derivative == 1.0;
        }
      });
    }
    for (auto& worker : workers) worker.join();
    for (int result : ok) expect("island worker values and gradients", result);
  }
}

// lp and gradient, or nothing if the executor refuses the graph.
static std::vector<double> try_run_grad(Graph g, const Fills& fills) {
  try {
    return run_grad(std::move(g), fills);
  } catch (const std::exception& e) {
    std::printf("  executor refused the graph: %s\n", e.what());
    return {};
  }
}

// An op the island would run as a call to its graph kernel stays on the
// graph when CSE shares it: the call costs what the op costs, and on the
// graph a copy skips its forward. The native runs between the copies are
// still carved.
static void test_shared_calls_stay_on_graph() {
  constexpr int kSegments = 3, kSegmentSteps = 12;
  Graph g;
  Fills fills;
  const int p0 = g.add_slot(1, true), p1 = g.add_slot(1, true);
  const int x = g.add_slot(1, false);
  g.add_op(OP_EXPV, {p1}, x);
  std::vector<int> lgammas;
  int acc = p0;
  for (int s = 0; s < kSegments; ++s) {
    lgammas.push_back(g.add_slot(1, false));
    g.add_op(OP_LGAMMA, {x}, lgammas.back());
    const int joined = g.add_slot(1, false);
    g.add_op(OP_ADD, {acc, lgammas.back()}, joined);
    acc = joined;
    for (int t = 0; t < kSegmentSteps; ++t) {
      const int m = g.add_slot(1, false), a = g.add_slot(1, false);
      const int next = g.add_slot(1, false);
      g.add_op(OP_MUL, {acc, p1}, m);
      g.add_op(OP_ADD, {m, p0}, a);
      g.add_op(OP_TANHV, {a}, next);
      acc = next;
    }
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {acc, p0}, lp);
  g.result_slot = lp;
  std::vector<int> terms{lp};

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  const CseStats st = cse(g, fills, terms, {});
  expect("lgamma copies share a primal", st.primals_shared == kSegments - 1);
  const int carved = carve_islands(g, fills, terms, {});
  expect("native runs carved", carved == kSegments);
  int lgamma_ops = 0;
  for (const Op& op : g.ops) {
    if (op.opcode != OP_LGAMMA) continue;
    ++lgamma_ops;
    expect("lgamma keeps its shared primal", op.primal_source == lgammas[0]);
  }
  expect("every lgamma stays on the graph", lgamma_ops == kSegments);
  const std::vector<double> got = try_run_grad(std::move(g), fills);
  expect("shared calls sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("shared calls v" + std::to_string(i), got[i], want[i]);
}

// Each step reads element t and element t - 1, as a moving window does,
// and one read of the last element follows the target term. Every step
// boundary has a shared op with a copy in the next step, so the run is cut
// only before the last element's first read.
static void test_sliding_window_reads_carved() {
  constexpr int kSteps = 16;
  Graph g;
  Fills fills;
  const int p0 = g.add_slot(1, true), pv = g.add_slot(kSteps, true);
  int acc = p0, last_read = -1;
  for (int t = 1; t < kSteps; ++t) {
    const int cur = g.add_slot(1, false), prev = g.add_slot(1, false);
    const int m = g.add_slot(1, false), a = g.add_slot(1, false);
    const int next = g.add_slot(1, false);
    g.add_op(OP_INDEX, {pv}, cur, {t});
    g.add_op(OP_MUL, {acc, cur}, m);
    g.add_op(OP_INDEX, {pv}, prev, {t - 1});
    g.add_op(OP_ADD, {m, prev}, a);
    g.add_op(OP_TANHV, {a}, next);
    last_read = cur;
    acc = next;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {acc, p0}, lp);
  const int tail = g.add_slot(1, false), t1 = g.add_slot(1, false);
  g.add_op(OP_INDEX, {pv}, tail, {kSteps - 1});
  g.add_op(OP_MUL, {tail, p0}, t1);
  std::vector<int> terms{lp, t1};
  testutil::reduce_into_result(g, terms);

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  const CseStats st = cse(g, fills, terms, {});
  expect("window reads share primals", st.primals_shared == 15);
  expect("window recursion carved==1", carve_islands(g, fills, terms, {}) == 1);
  bool last_on_graph = false, tail_shares = false;
  for (const Op& op : g.ops) {
    if (op.out == last_read) last_on_graph = op.primal_source == last_read;
    if (op.out == tail) tail_shares = op.primal_source == last_read;
  }
  expect("last element's read stays on the graph", last_on_graph);
  expect("tail read shares it", tail_shares);
  const std::vector<double> got = try_run_grad(std::move(g), fills);
  expect("window sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("window v" + std::to_string(i), got[i], want[i]);
}

int main() {
  test_worker_lifetimes();
  // What the compiler does with a region, on graphs small enough to
  // reason about.
  test_branch_bound_live_out();
  test_region_direct_output();
  test_while_lpmf_region_matches_flat();
  test_live_in_activity();
  test_guard_chain_reject_order();
  test_select_ternary();
  test_incoming_gradient_accumulation();
  test_incoming_gradient_aliases();
  test_div_extreme_matches_graph_kernel();

  // The carver outlines runs only under STANLI_ISLAND_ALWAYS (island.cpp),
  // a debug switch that release builds ignore.
  if (debug_switches_available()) {
    test_setenv("STANLI_ISLAND_ALWAYS", "1", 1);
    test_hmm_parity();
    test_env_disable();
    test_live_in_and_out_slot();
    test_inplace_slices_stay();
    test_short_run_untouched();
    test_propto_density_refused();
    test_six_live_ins_ok();
    test_packed_live_ins();
    test_kernel_call_ops_carved();
    test_density_mask_data_argument();
    test_density_mask_gradient_identical();
    test_packed_live_ins_carve(7);
    test_packed_live_ins_carve(12);
    test_grouped_softmax_island();
    test_softmax_island_executor();
    test_extremum_cross_path();
    test_pow_zero_base_carved();
    test_sliding_window_reads_carved();
    test_shared_calls_stay_on_graph();
    test_unsetenv("STANLI_ISLAND_ALWAYS");
  }
  if (failures) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::printf("test_island: all passed\n");
  return 0;
}
