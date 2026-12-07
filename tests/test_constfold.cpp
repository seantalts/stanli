// Constant folding: ops no parameter reaches run once at lowering and become
// data, without changing any value the surviving graph computes.
//
// The pass had no dedicated unit test when it landed (the corpus A/B and the
// CmdStan verifications covered it); these pin its three load-bearing
// properties directly:
//   * a pure-data subgraph folds, and the folded value is what the ops
//     would have computed,
//   * a slot that a surviving op reads MID-CHAIN -- before a later constant
//     op overwrites it -- is refused, since folding keeps only the final
//     contents (the destructive update chains make this reachable),
//   * STANLI_NO_CONSTFOLD=1 disables the pass.
#include "density_ops.hpp"
#include "env_helpers.hpp"
#include "graph_helpers.hpp"
#include <stanli/constfold.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/graph.hpp>
#include <stanli/island.hpp>
#include <stanli/optable.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

static int failures = 0;
static void expect(const char* what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what);
  }
}
static void expect_close(const char* what, double got, double want) {
  const double rel = std::abs(got - want) / std::max(std::abs(want), 1e-300);
  if (!(rel < 1e-14)) {
    ++failures;
    std::printf("FAIL %-30s got %.17g want %.17g rel %.2e\n", what, got, want,
                rel);
  }
}

using namespace stanli;
using stanli::testutil::Fills;

static double fill_at(int64_t i) { return 0.3 + 0.2 * (i % 2); }
static std::vector<double> run_grad(Graph g, const Fills& fills) {
  return testutil::run_grad(std::move(g), fills, fill_at);
}

// p * (a + b) with a, b data: the ADD folds, the MUL survives.
static void test_folds_data_arithmetic() {
  Graph g;
  Fills fills;
  const int p = g.add_slot(1, true);
  const int a = g.add_slot(1, false), b = g.add_slot(1, false);
  fills.emplace_back(a, std::vector<double>{2.0});
  fills.emplace_back(b, std::vector<double>{3.0});
  const int ab = g.add_slot(1, false);
  g.add_op(OP_ADD, {a, b}, ab);
  const int m = g.add_slot(1, false);
  g.add_op(OP_MUL, {p, ab}, m);
  g.result_slot = m;

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);

  Fills f2 = fills;
  ConstFoldStats st = const_fold(g, f2, {m});
  expect("one op folded", st.ops_removed == 1);
  expect("one slot filled", st.slots_folded == 1);
  bool have_fill = false;
  for (const auto& f : f2)
    if (f.first == ab && f.second.size() == 1 && f.second[0] == 5.0)
      have_fill = true;
  expect("folded slot carries 2+3", have_fill);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect_close("value", got[0], want[0]);
  expect_close("gradient", got[1], want[1]);
}

// A surviving op reads the chain's buffer between two constant writes.
// Folding would hand it the FINAL contents; the pass must refuse.
static void test_refuses_midchain_reader() {
  Graph g;
  Fills fills;
  const int p = g.add_slot(1, true);
  const int v0 = g.add_slot(2, false);
  fills.emplace_back(v0, std::vector<double>{0.0, 0.0});
  const int c1 = g.add_slot(1, false), c2 = g.add_slot(1, false);
  fills.emplace_back(c1, std::vector<double>{4.0});
  fills.emplace_back(c2, std::vector<double>{9.0});
  // write v[0] = 4 into a fresh copy of the base, as lowering's chain
  // heads do; writing in place into the fill itself would leak state
  // into the next evaluation
  const int v = g.add_slot(2, false);
  g.add_op(OP_SET_INDEX, {v0, c1}, v, {0});
  // a PARAMETER op reads v now: v = [4, 0]
  const int d = g.add_slot(2, false);
  g.add_op(OP_MUL, {p, v}, d);
  // then a constant write lands v[1] = 9, so v's final contents are [4, 9]
  g.add_op(OP_SET_INDEX_INPLACE, {v, c2}, v, {1});
  // and the final v feeds the result too, through the parameter
  const int e = g.add_slot(2, false);
  g.add_op(OP_MUL, {p, v}, e);
  const int s1 = g.add_slot(1, false), s2 = g.add_slot(1, false);
  g.add_op(OP_SUM_VEC, {d}, s1);
  g.add_op(OP_SUM_VEC, {e}, s2);
  const int r = g.add_slot(1, false);
  g.add_op(OP_ADD_N, {s1, s2}, r);
  g.result_slot = r;

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  // want = p*4 + p*(4+9): the mid-chain reader sees [4, 0], not [4, 9].

  Fills f2 = fills;
  const ConstFoldStats st = const_fold(g, f2, {r});
  expect("mid-chain reader refuses the fold",
         st.ops_removed == 0 && st.slots_folded == 0);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect_close("mid-chain value", got[0], want[0]);
  expect_close("mid-chain gradient", got[1], want[1]);
}

// A compiled region that reads no slot at all, as an inlined loop over
// literals lowers, is as constant as one that reads only data.
static void test_folds_region_without_inputs() {
  Graph g;
  Fills fills;
  const int p = g.add_slot(1, true);
  auto prog = testutil::make_island(
      {}, [](ir::Builder& b, const std::vector<ir::ValueId>&) {
        return std::vector<ir::ValueId>{
            b.binary(ir::BinaryOp::Add, b.constant(2.0), b.constant(3.0))};
      });
  const int c = g.add_slot(1, false);
  const int island = g.add_op(OP_ISLAND, {}, c);
  g.ops[(size_t)island].udata = prog.get();
  g.udata_pool.push_back(prog);
  const int m = g.add_slot(1, false);
  g.add_op(OP_MUL, {p, c}, m);
  g.result_slot = m;

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  expect_close("region value before folding", want[0], 0.3 * 5.0);

  Fills f2 = fills;
  const ConstFoldStats st = const_fold(g, f2, {m});
  expect("region without inputs folded", st.ops_removed == 1);
  const std::vector<double> got = run_grad(std::move(g), f2);
  expect_close("folded region value", got[0], want[0]);
  expect_close("folded region gradient", got[1], want[1]);
}

static void test_env_disable() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  test_setenv("STANLI_NO_CONSTFOLD", "1", 1);
  Graph g;
  Fills fills;
  const int a = g.add_slot(1, false), b = g.add_slot(1, false);
  fills.emplace_back(a, std::vector<double>{1.0});
  fills.emplace_back(b, std::vector<double>{2.0});
  const int ab = g.add_slot(1, false);
  g.add_op(OP_ADD, {a, b}, ab);
  g.result_slot = ab;
  ConstFoldStats st = const_fold(g, fills, {ab});
  expect("disabled: nothing folded", st.ops_removed == 0);
  test_unsetenv("STANLI_NO_CONSTFOLD");
}

static void test_keeps_categorical_op() {
  Graph g;
  Fills fills;
  const int outcome = g.add_slot(1, false);
  const int theta = g.add_slot(3, false);
  fills.emplace_back(outcome, std::vector<double>{2.0});
  fills.emplace_back(theta, std::vector<double>{0.2, 0.3, 0.5});
  const int checked = g.add_slot(1, false);
  const int op = g.add_op(OP_CATEGORICAL, {outcome, theta}, checked);
  g.ops[(size_t)op].variant = kCategoricalScalarOutcome | 0x80u;
  g.result_slot = checked;

  ConstFoldStats st = const_fold(g, fills, {checked});
  expect("categorical op is not folded", st.ops_removed == 0);
  expect("categorical op survives", g.ops.size() == 1);
  expect("categorical op still runs", run_grad(std::move(g), fills)[0] == 0);
}

// A recorded value replaces the op it was recorded for, and only that op.
static void test_known_outputs() {
  for (bool same : {true, false}) {
    Graph g;
    Fills fills;
    const int a = g.add_slot(1, false), b = g.add_slot(1, false);
    fills.emplace_back(a, std::vector<double>{2.0});
    fills.emplace_back(b, std::vector<double>{3.0});
    const int ab = g.add_slot(1, false);
    g.add_op(OP_ADD, {a, b}, ab);
    KnownOutput known{g.ops.back(), {7.0}};
    if (!same) known.op.in[1] = a;
    const ConstFoldStats st = const_fold(g, fills, {ab}, {known});
    expect("known output folded", st.ops_removed == 1);
    double value = 0;
    for (const auto& f : fills)
      if (f.first == ab) value = f.second.at(0);
    expect(
        same ? "matching op takes the recorded value" : "different op is run",
        value == (same ? 7.0 : 5.0));
  }
}

// sigma = -1 makes normal_lpdf throw, which must not stop the independent
// a + b from folding. The density and the sum that reads it stay.
static void test_one_throw_keeps_the_rest() {
  Graph g;
  Fills fills;
  const int p = g.add_slot(1, true);
  const int a = g.add_slot(1, false), b = g.add_slot(1, false);
  const int bad_sigma = g.add_slot(1, false);
  fills.emplace_back(a, std::vector<double>{2.0});
  fills.emplace_back(b, std::vector<double>{3.0});
  fills.emplace_back(bad_sigma, std::vector<double>{-1.0});
  const int ab = g.add_slot(1, false);
  g.add_op(OP_ADD, {a, b}, ab);
  const int lp = g.add_slot(1, false);
  testutil::add_density(g, OP_NORMAL_LPDF, {a, b, bad_sigma}, lp);
  const int m = g.add_slot(1, false);
  g.add_op(OP_MUL, {p, ab}, m);
  const int r = g.add_slot(1, false);
  g.add_op(OP_ADD, {m, lp}, r);
  g.result_slot = r;

  const ConstFoldStats st = const_fold(g, fills, {r});
  expect("the sum folds past a throwing density", st.ops_removed == 1);
  bool density_kept = false;
  for (const Op& op : g.ops) density_kept |= op.opcode == OP_NORMAL_LPDF;
  expect("the throwing density stays in the graph", density_kept);
  bool have_fill = false;
  for (const auto& f : fills)
    if (f.first == ab && f.second.size() == 1 && f.second[0] == 5.0)
      have_fill = true;
  expect("the folded sum carries 2+3", have_fill);
}

// p .* c with c = [2, 2, 2] reads one scalar 2; [2, 3, 2] stays a vector, and
// so does a uniform vector that would have to give the result its length.
static void test_scalarizes_uniform_constant() {
  for (const bool is_uniform : {true, false}) {
    Graph g;
    Fills fills;
    const int p = g.add_slot(3, true);
    const int c = g.add_slot(3, false);
    fills.emplace_back(c,
                       std::vector<double>{2.0, is_uniform ? 2.0 : 3.0, 2.0});
    const int m = g.add_slot(3, false);
    g.add_op(OP_MUL, {p, c}, m);
    const int s = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {m}, s);
    g.result_slot = s;
    Graph ref = g;
    const std::vector<double> want = run_grad(std::move(ref), fills);
    const int replaced = scalarize_uniform_constants(g, fills);
    expect("uniform operand replaced", replaced == (is_uniform ? 1 : 0));
    expect("operand length",
           g.slots[(size_t)g.ops[0].in[1]].len == (is_uniform ? 1 : 3));
    const std::vector<double> got = run_grad(std::move(g), fills);
    expect("same outputs", got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect("scalarized value and gradient", got[i] == want[i]);
  }
  Graph g;
  Fills fills;
  const int p = g.add_slot(1, true);
  const int c = g.add_slot(3, false);
  fills.emplace_back(c, std::vector<double>{2.0, 2.0, 2.0});
  const int m = g.add_slot(3, false);
  g.add_op(OP_MUL, {p, c}, m);
  expect("a uniform vector beside a scalar stays",
         scalarize_uniform_constants(g, fills) == 0);
}

// Additive identity folding: 0.0 + x, x + 0.0, and x - 0.0 fold to x while
// 0.0 - x, -0.0 + x, mutated x, and root outputs are left intact.
static void test_fold_additive_identities() {
  auto make_zero_add = [](uint16_t opcode, bool zero_lhs, double zero_val,
                          int64_t len, bool mutate_x) {
    Graph g;
    Fills fills;
    const int p = g.add_slot(len, true);
    const int x = g.add_slot(len, false);
    g.add_op(OP_EXPV, {p}, x);
    const int z = g.add_slot(len, false);
    fills.emplace_back(z, std::vector<double>((size_t)len, zero_val));
    const int y = g.add_slot(len, false);
    if (zero_lhs)
      g.add_op(opcode, {z, x}, y);
    else
      g.add_op(opcode, {x, z}, y);
    if (mutate_x) {
      const int one = g.add_slot(1, false);
      fills.emplace_back(one, std::vector<double>{1.0});
      g.add_op(OP_SET_INDEX_INPLACE, {x, one}, x, {0});
    }
    const int out = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {y}, out);
    g.result_slot = out;
    return std::pair<Graph, Fills>{std::move(g), std::move(fills)};
  };

  struct Case {
    const char* label;
    uint16_t opcode;
    bool zero_lhs;
    double zero_val;
    int64_t len;
    bool mutate_x;
    bool root_y;
    int want_removed;
  };
  const Case cases[] = {
      {"0.0 + x scalar", OP_ADD, true, 0.0, 1, false, false, 1},
      {"x + 0.0 vector", OP_ADD, false, 0.0, 3, false, false, 1},
      {"x - 0.0 vector", OP_SUB, false, 0.0, 3, false, false, 1},
      {"0.0 - x kept", OP_SUB, true, 0.0, 3, false, false, 0},
      {"-0.0 + x kept", OP_ADD, true, -0.0, 3, false, false, 0},
      {"mutated x kept", OP_ADD, true, 0.0, 3, true, false, 0},
      {"root output kept", OP_ADD, true, 0.0, 3, false, true, 0},
  };
  for (const Case& c : cases) {
    auto [g, fills] =
        make_zero_add(c.opcode, c.zero_lhs, c.zero_val, c.len, c.mutate_x);
    Graph ref = g;
    const std::vector<double> want = run_grad(std::move(ref), fills);
    std::vector<int> roots = {g.result_slot};
    if (c.root_y) roots.push_back(g.ops[1].out);
    const ConstFoldStats st = const_fold(g, fills, roots);
    expect(c.label, st.ops_removed == c.want_removed);
    const std::vector<double> got = run_grad(std::move(g), fills);
    expect("additive identity output size", got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect(c.label, got[i] == want[i]);
  }

  // NaN preservation: 0.0 + NaN must still evaluate to NaN after folding.
  {
    Graph g;
    Fills fills;
    const int p = g.add_slot(1, true);
    const int z = g.add_slot(1, false);
    fills.emplace_back(z, std::vector<double>{0.0});
    const int y = g.add_slot(1, false);
    g.add_op(OP_ADD, {z, p}, y);
    const int out = g.add_slot(1, false);
    g.add_op(OP_SQUARE, {y}, out);
    g.result_slot = out;
    const ConstFoldStats st = const_fold(g, fills, {out});
    expect("0.0 + param folded", st.ops_removed == 1);
    Executor ex(std::move(g));
    for (const auto& f : fills)
      std::copy(f.second.begin(), f.second.end(), ex.value_ptr(f.first));
    ex.params_data()[0] = std::numeric_limits<double>::quiet_NaN();
    double grad = 0.0;
    const double val = ex.gradient(&grad);
    expect("0.0 + NaN stays NaN", std::isnan(val));
  }
}

int main() {
  {  // kernels register through the first Executor
    Graph g;
    const int a = g.add_slot(1, true), o = g.add_slot(1, false);
    g.add_op(OP_EXPV, {a}, o);
    g.result_slot = o;
    Executor warm(std::move(g));
    (void)warm.n_params();
  }
  test_folds_data_arithmetic();
  test_refuses_midchain_reader();
  test_folds_region_without_inputs();
  test_keeps_categorical_op();
  test_env_disable();
  test_known_outputs();
  test_one_throw_keeps_the_rest();
  test_scalarizes_uniform_constant();
  test_fold_additive_identities();
  if (failures == 0) std::printf("test_constfold OK\n");
  return failures == 0 ? 0 : 1;
}
