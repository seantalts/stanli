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
// program compiler sizes that symbol where it is assigned. At the zero
// point the condition is false, so those registers are the arm that did
// not run -- and the live-out harvest reads them regardless. Before the
// prologue fill (mir_prog.hpp) the backward's var replay read a register
// file no one had written and dereferenced a null vari: SIGSEGV, not a
// wrong number. Each replay now starts with an empty register file.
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

// W widens the state vector without changing what is computed: only two
// of its elements are ever read. What it does change is what the ops
// COPY -- each SET_INDEX rewrites the whole vector -- which is the shape
// the cost estimate is looking for (test_vector_copies_carved).
// `cdf` adds normal_lcdf(y | mu[k], sigma) beside each density, as a
// truncated or censored observation would.
static HmmGraph build_hmm(int T, int W = 2, bool cdf = false) {
  HmmGraph h;
  Graph& g = h.g;
  const int gp0 = g.add_slot(W, true);  // initial log-state
  const int mu = g.add_slot(2, true);
  const int sigma = g.add_slot(1, true);
  const int z2 = g.add_slot(W, false);  // fill-backed template (absorbed)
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
      int nk = g.add_slot(1, false);
      g.add_op(OP_ADD, {s0, em}, nk);
      if (cdf) {
        const int c = g.add_slot(1, false);
        const int cid =
            stanli::testutil::add_density(g, OP_NORMAL_LCDF, {y, mk, sigma}, c);
        g.ops[cid].variant = 0x06;
        const int both = g.add_slot(1, false);
        g.add_op(OP_ADD, {nk, c}, both);
        nk = both;
      }
      const int dst = g.add_slot(W, false);
      // The first step fills the zero template (absorbed as a constant);
      // later steps overwrite the previous step's state, which is what a
      // forward algorithm does and what lets the registers alias.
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

// compact_program (program.cpp) on programs small enough to write down.
// The gradients the removals must not move are covered by every other case
// in this file; these pin which instructions survive.
static std::string opcodes(const Program& p) {
  std::string out;
  for (const auto& I : p.code) {
    if (!out.empty()) out += ' ';
    out += program_code_spec(I.code).name;
  }
  return out;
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

// A branch bypasses a large local vector; the other initializes it before a
// dynamic loop. Exercise zero/one/many iterations and alternating paths on a
// reused executor, against the original bytecode and its Stan Math replay.
static Program fill_sink_program() {
  Program p;
  p.n_regs = 12;
  p.pool = {std::numeric_limits<double>::quiet_NaN(), 0., 1.};
  p.code = {{Program::FILL, 3, 0, 0, 0, 4},
            {Program::CONST, 7, 1},
            {Program::CONST, 8, 2},
            {Program::GT, 9, 2, 7},
            {Program::JZ, 7, 9},
            {Program::SQUARE, 10, 0},
            {Program::JMP, 15},
            {Program::MOV, 3, 7},
            {Program::LT, 9, 7, 1},
            {Program::JZ, 14, 9},
            {Program::ADD, 7, 7, 8},
            {Program::MUL, 11, 0, 7},
            {Program::DYN_SET, 3, 3, 11, 7, 4},
            {Program::JMP, 8},
            {Program::DYN_LSE_RANGE, 10, 3, 8, 7, 4}};
  p.out_regs = {10};
  return p;
}

static Graph fill_sink_graph(const Program& program) {
  Graph g;
  const int input = g.add_slot(3, true);
  const int out = g.add_slot(1, false);
  auto p = std::make_shared<IslandProg>();
  static_cast<Program&>(*p) = program;
  p->ins = {{0, 3}};
  const int op = g.add_op(OP_ISLAND, {input}, out);
  g.ops[op].udata = p.get();
  g.udata_pool.push_back(p);
  g.result_slot = out;
  return g;
}

static void test_fill_sink() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  Program original = fill_sink_program(), optimized = original;
  expect("fill sinks across unused branch", sink_program_fills(optimized));
  expect("fill moved after branch", optimized.code[6].code == Program::FILL);
  expect_eq("fill sinking retains instruction count",
            (int)optimized.code.size(), (int)original.code.size());
  Executor before(fill_sink_graph(original)), after(fill_sink_graph(optimized));
  for (double mode : {-1., 1., -1., 1.}) {
    for (double n : {0., 1., 4., 2.}) {
      for (double x : {-0.7, 0.2, 1.3}) {
        for (Executor* ex : {&before, &after}) {
          ex->params_data()[0] = x;
          ex->params_data()[1] = n;
          ex->params_data()[2] = mode;
        }
        double a[3], b[3];
        expect_exact("sunk fill value", after.gradient(a), before.gradient(b));
        for (int k = 0; k < 3; ++k) {
          expect("sunk fill gradient",
                 a[k] == b[k] || (std::isnan(a[k]) && std::isnan(b[k])));
        }
      }
    }
  }
  {
    Program p = original;
    p.out_regs.push_back(6);
    sink_program_fills(p);
    auto fill = std::find_if(p.code.begin(), p.code.end(), [](const auto& i) {
      return i.code == Program::FILL;
    });
    auto branch = std::find_if(p.code.begin(), p.code.end(), [](const auto& i) {
      return i.code == Program::JZ;
    });
    expect("direct output requires initialization on bypass", fill < branch);
  }
  {
    Program p = original;
    // An early partial write must not be erased by the delayed initializer.
    p.code[3] = {Program::MOV, 4, 0};
    p.code[4] = {Program::JMP, 7};
    expect("early partial write permits only earlier sink",
           sink_program_fills(p));
    auto fill = std::find_if(p.code.begin(), p.code.end(), [](const auto& i) {
      return i.code == Program::FILL;
    });
    auto write = std::find_if(p.code.begin(), p.code.end(), [](const auto& i) {
      return i.code == Program::MOV && i.dst == 4;
    });
    expect("fill precedes partial write", fill < write);
  }
  {
    Program p = original;
    p.code[3] = {Program::DYN_INDEX, 11, 3, 8, 1, 3};
    p.code[4] = {Program::JMP, 7};
    expect("indexed window constrains sink", sink_program_fills(p));
    auto fill = std::find_if(p.code.begin(), p.code.end(), [](const auto& i) {
      return i.code == Program::FILL;
    });
    auto read = std::find_if(p.code.begin(), p.code.end(), [](const auto& i) {
      return i.code == Program::DYN_INDEX;
    });
    expect("fill precedes offset indexed read", fill < read);
  }
  {
    Program p = original;
    p.code[13].dst = 0;
    expect("cyclic fill stays in place", !sink_program_fills(p));
  }
  {
    Program p = original;
    p.code[7] = {Program::FILL, 4, 1, 0, 0, 2};
    expect("overlapping fills stay in place", !sink_program_fills(p));
  }
  {
    Program p = original;
    p.code[7] = {Program::DIAG_PRE_MULTIPLY, 3, 0, 1, 2, 2};
    expect("unmodelled spans refuse fill sinking", !sink_program_fills(p));
    expect("refusal keeps original fill", p.code.front().code == Program::FILL);
  }
  {
    // Both disjoint fills move to the exit sentinel. An exit jump must land
    // on the inserted fills, not skip them; both zero and nonzero trips matter.
    Program p;
    p.n_regs = 9;
    p.pool = {-0., 7., 0., 1.};
    p.code = {{Program::FILL, 2, 0, 0, 0, 2}, {Program::FILL, 4, 1, 0, 0, 2},
              {Program::CONST, 6, 2},         {Program::CONST, 7, 3},
              {Program::LT, 8, 6, 0},         {Program::JZ, 8, 8},
              {Program::ADD, 6, 6, 7},        {Program::JMP, 4}};
    p.out_regs = {2, 3, 4, 5};
    const Program original_exit = p;
    expect("multiple fills sink to exit", sink_program_fills(p));
    expect("jump lands on appended fills",
           p.code[3].code == Program::JZ && p.code[3].dst == 6);
    expect("both fills appended",
           p.code[6].code == Program::FILL && p.code[7].code == Program::FILL);
    for (double count : {0., 3., 1.}) {
      std::vector<double> before_regs(9, 42.), after_regs(9, -17.);
      before_regs[0] = after_regs[0] = count;
      run_program(original_exit, before_regs.data());
      run_program(p, after_regs.data());
      for (int r : p.out_regs) {
        expect_exact("exit fill values", after_regs[r], before_regs[r]);
        expect("exit fill signed zero",
               std::signbit(after_regs[r]) == std::signbit(before_regs[r]));
      }
    }
  }
  {
    Program p = original;
    for (auto& I : p.code)
      if ((I.code == Program::JZ || I.code == Program::JMP) && I.dst > 7)
        ++I.dst;
    p.code.insert(p.code.begin() + 7, {Program::IDIV, 11, 8, 0});
    const Program throwing = p;
    expect("fill sinks after potentially throwing instruction",
           sink_program_fills(p));
    Executor before_throw(fill_sink_graph(throwing)),
        after_throw(fill_sink_graph(p));
    for (Executor* ex : {&before_throw, &after_throw}) {
      ex->params_data()[0] = 0.;
      ex->params_data()[1] = 2.;
      ex->params_data()[2] = -1.;
      double gradient[3];
      bool threw = false;
      try {
        (void)ex->gradient(gradient);
      } catch (const std::exception&) {
        threw = true;
      }
      expect("sinking preserves integer division exception", threw);
      ex->params_data()[0] = 2.;
    }
    double a[3], b[3];
    expect_exact("reused executor after exception", after_throw.gradient(a),
                 before_throw.gradient(b));
    for (int k = 0; k < 3; ++k)
      expect_exact("gradient after exception", a[k], b[k]);
  }
  test_setenv("STANLI_NO_FILL_SINK", "1", 1);
  Program disabled = original;
  expect("fill sink ablation", !sink_program_fills(disabled));
  test_unsetenv("STANLI_NO_FILL_SINK");
}

static void test_compact_copy_chain() {
  Program p;
  p.n_regs = 4;
  p.pool = {2.0};
  p.code = {
      {Program::CONST, 1, 0}, {Program::MOV, 2, 1}, {Program::ADD, 3, 0, 2}};
  p.out_regs = {3};
  std::vector<std::pair<int, int>> seeded{{0, 1}};
  compact_program(p, seeded);
  expect_eq("copy chain code", opcodes(p), "CONST ADD");
  expect_eq("copy chain regs", p.n_regs, 3);
  expect_eq("copy chain add reads the source", p.code[1].b, 1);
  expect_eq("copy chain live-out", p.out_regs[0], 2);
}

static void test_compact_dead_fill() {
  Program p;
  p.n_regs = 5;
  p.pool = {0.0, 0.0};
  p.code = {{Program::CONSTR, 2, 0, 0, 0, 2},
            {Program::EXP_RANGE, 2, 0, 0, 0, 2},
            {Program::DOT, 4, 2, 0, 0, 2}};
  p.out_regs = {4};
  std::vector<std::pair<int, int>> seeded{{0, 2}};
  compact_program(p, seeded);
  expect_eq("dead fill code", opcodes(p), "EXP_RANGE DOT");
  expect_eq("dead fill regs", p.n_regs, 5);
}

static void test_compact_rewritten_source_kept() {
  Program p;
  p.n_regs = 4;
  p.pool = {2.0, 3.0};
  p.code = {{Program::CONST, 1, 0},
            {Program::MOV, 2, 1},
            {Program::CONST, 1, 1},
            {Program::ADD, 3, 2, 1}};
  p.out_regs = {3};
  std::vector<std::pair<int, int>> seeded{{0, 1}};
  compact_program(p, seeded);
  expect_eq("rewritten source keeps the copy", opcodes(p),
            "CONST MOV CONST ADD");
}

static void test_compact_second_writer_kept() {
  Program p;
  p.n_regs = 4;
  p.pool = {2.0, 3.0};
  p.code = {{Program::CONST, 1, 0},
            {Program::MOV, 2, 1},
            {Program::CONST, 2, 1},
            {Program::ADD, 3, 2, 1}};
  p.out_regs = {3};
  std::vector<std::pair<int, int>> seeded{{0, 1}};
  compact_program(p, seeded);
  expect_eq("second writer keeps the copy", opcodes(p), "CONST MOV CONST ADD");
}

static void test_compact_range_copy() {
  Program p;
  p.n_regs = 10;
  p.code = {{Program::MOVR, 4, 0, 0, 0, 4},
            {Program::LSE_RANGE, 8, 4, 0, 0, 4}};
  p.out_regs = {8};
  std::vector<std::pair<int, int>> seeded{{0, 4}};
  compact_program(p, seeded);
  expect_eq("range copy code", opcodes(p), "LSE_RANGE");
  expect_eq("range copy reads the source", p.code[0].a, 0);
  expect_eq("range copy regs", p.n_regs, 5);
}

// A scalar producer per lane followed by three copies constructs one ranged
// value. The ordinary source-alias pass must retain those copies because each
// destination is an interior boundary; destination forwarding can instead
// make the producers write the contiguous range directly.
static void test_compact_forwards_producers_into_range() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  auto make = [] {
    Program p;
    p.n_regs = 13;
    p.code = {{Program::ADD, 6, 0, 3},
              {Program::MOV, 9, 6},
              {Program::ADD, 7, 1, 4},
              {Program::MOV, 10, 7},
              {Program::ADD, 8, 2, 5},
              {Program::MOV, 11, 8},
              {Program::LSE_RANGE, 12, 9, 0, 0, 3}};
    p.out_regs = {12};
    return p;
  };
  std::vector<std::pair<int, int>> seeded{{0, 6}};

  Program forwarded = make();
  compact_program(forwarded, seeded);
  expect_eq("destination forwarding code", opcodes(forwarded),
            "ADD ADD ADD LSE_RANGE");

  test_setenv("STANLI_NO_PROGRAM_DEST_FORWARD", "1", 1);
  Program ordinary = make();
  std::vector<std::pair<int, int>> ordinary_seeded{{0, 6}};
  compact_program(ordinary, ordinary_seeded);
  test_unsetenv("STANLI_NO_PROGRAM_DEST_FORWARD");
  expect_eq("destination forwarding opt-out", opcodes(ordinary),
            "ADD MOV ADD MOV ADD MOV LSE_RANGE");
}

static void test_compact_destination_forwarding_refuses_input_alias() {
  Program p;
  p.n_regs = 4;
  p.code = {
      {Program::ADD, 2, 0, 1}, {Program::MOV, 0, 2}, {Program::ADD, 3, 0, 1}};
  p.out_regs = {3};
  std::vector<std::pair<int, int>> seeded{{0, 2}};
  compact_program(p, seeded);
  expect_eq("destination forwarding input alias", opcodes(p), "ADD MOV ADD");
}

static void test_compact_destination_forwarding_refusals() {
  {
    Program p;
    p.n_regs = 11;
    p.code = {{Program::LOG_RANGE, 6, 0, 0, 0, 4},
              {Program::MOVR, 2, 6, 0, 0, 4},
              {Program::LSE_RANGE, 10, 2, 0, 0, 4}};
    p.out_regs = {10};
    std::vector<std::pair<int, int>> seeded{{0, 4}};
    compact_program(p, seeded);
    expect_eq("destination forwarding partial input overlap", opcodes(p),
              "LOG_RANGE MOVR LSE_RANGE");
  }
  {
    Program p;
    p.n_regs = 6;
    p.code = {
        {Program::ADD, 4, 0, 1}, {Program::MOV, 2, 4}, {Program::ADD, 5, 4, 2}};
    p.out_regs = {5};
    std::vector<std::pair<int, int>> seeded{{0, 3}};
    compact_program(p, seeded);
    expect_eq("destination forwarding extra temporary read", opcodes(p),
              "ADD MOV ADD");
  }
  {
    Program p;
    p.n_regs = 5;
    p.code = {
        {Program::ADD, 2, 0, 1}, {Program::MOV, 3, 2}, {Program::MUL, 4, 3, 1}};
    p.out_regs = {4};
    std::vector<std::pair<int, int>> seeded{{0, 4}};
    compact_program(p, seeded);
    expect_eq("destination forwarding seeded temporary", opcodes(p),
              "ADD MOV MUL");
  }
  {
    Program p;
    p.n_regs = 6;
    p.code = {
        {Program::ADD, 4, 0, 1}, {Program::MOV, 2, 4}, {Program::MUL, 5, 2, 1}};
    p.out_regs = {4, 5};
    std::vector<std::pair<int, int>> seeded{{0, 3}};
    compact_program(p, seeded);
    expect_eq("destination forwarding live-out temporary", opcodes(p),
              "ADD MOV MUL");
  }
  {
    Program p;
    p.n_regs = 6;
    p.code = {{Program::ADD, 4, 0, 1},
              {Program::MOV, 2, 4},
              {Program::JZ, 3, 3},
              {Program::ADD, 5, 2, 1}};
    p.out_regs = {5};
    std::vector<std::pair<int, int>> seeded{{0, 4}};
    compact_program(p, seeded);
    expect_eq("destination forwarding branch program", opcodes(p),
              "ADD MOV JZ ADD");
  }
}

// A read that spans two copies must not be split across their sources.
static void test_compact_straddling_range_kept() {
  Program p;
  p.n_regs = 12;
  p.code = {{Program::MOVR, 4, 0, 0, 0, 2},
            {Program::MOVR, 6, 2, 0, 0, 2},
            {Program::LSE_RANGE, 8, 5, 0, 0, 2}};
  p.out_regs = {8};
  std::vector<std::pair<int, int>> seeded{{0, 4}};
  compact_program(p, seeded);
  expect_eq("straddling range keeps both copies", opcodes(p),
            "MOVR MOVR LSE_RANGE");
}

static void test_compact_call_ranges() {
  Program p;
  p.n_regs = 8;
  Program::Call c;
  c.opcode = OP_ADD;
  c.n_in = 1;
  c.in[0] = 2;
  c.in_len[0] = 2;
  c.out = 4;
  c.out_len = 1;
  c.scratch = 5;
  c.scratch_len = 2;
  p.calls = {c};
  p.code = {{Program::MOVR, 2, 0, 0, 0, 2},
            {Program::CALL, 0, 0},
            {Program::MOV, 7, 4}};
  p.out_regs = {7};
  std::vector<std::pair<int, int>> seeded{{0, 2}};
  compact_program(p, seeded);
  expect_eq("call input range keeps its copy", opcodes(p), "MOVR CALL");
  expect_eq("call regs", p.n_regs, 7);
  expect_eq("call live-out", p.out_regs[0], 4);
}

static size_t hmm_island_instrs(const char* what) {
  HmmGraph h = build_hmm(8);
  if (carve_islands(h.g, h.fills, h.terms, {}) != 1) {
    ++failures;
    std::printf("FAIL %s: no island carved\n", what);
    return 0;
  }
  for (const Op& op : h.g.ops)
    if (op.opcode == OP_ISLAND)
      return static_cast<const IslandProg*>(op.udata)->code.size();
  return 0;
}

static void test_compact_env_disable() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  test_setenv("STANLI_NO_ISLAND_COMPACT", "1", 1);
  const size_t off = hmm_island_instrs("compaction off");
  test_unsetenv("STANLI_NO_ISLAND_COMPACT");
  const size_t on = hmm_island_instrs("compaction on");
  expect("compaction shrinks the hmm island", on < off);
}

static void test_hmm_parity() {
  HmmGraph ref = build_hmm(8);  // 8*11 = 88 body ops, above threshold
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);

  HmmGraph isl = build_hmm(8);
  const size_t before = isl.g.ops.size();
  const int carved = carve_islands(isl.g, isl.fills, isl.terms, {});
  expect("hmm carved==1", carved == 1);
  // The run swallows the two trailing INDEX ops too (in vocab, non-term);
  // their outs feed the term LSE2 outside, so they are the live-outs:
  // island + 2 extractions + the final LSE2.
  expect("hmm ops==4", isl.g.ops.size() == 4);
  expect("hmm shrank", isl.g.ops.size() < before);
  expect("hmm island first", isl.g.ops[0].opcode == OP_ISLAND);
  expect("hmm 3 live-ins", isl.g.ops[0].n_in == 3);
  const std::vector<double> got = run_grad(std::move(isl.g), isl.fills);
  expect("hmm sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("hmm v" + std::to_string(i), got[i], want[i]);
}

// STANLI_NO_ISLAND switches the carver off entirely. harnesses/ab_corpus.py
// builds its whole A side out of this and the three sibling switches, so a
// rename here would leave that oracle comparing the optimized graph against
// itself, green, with no ctest to catch it.
static void test_env_disable() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  HmmGraph h = build_hmm(8);
  const size_t before = h.g.ops.size();

  test_setenv("STANLI_NO_ISLAND", "1", 1);
  expect("disabled: nothing carved",
         carve_islands(h.g, h.fills, h.terms, {}) == 0);
  expect("disabled: graph untouched", h.g.ops.size() == before);
  test_unsetenv("STANLI_NO_ISLAND");

  // The same graph with the switch off: the run carves.
  expect("enabled: one island", carve_islands(h.g, h.fills, h.terms, {}) == 1);
}

static void test_short_run_untouched() {
  HmmGraph h = build_hmm(2);  // 22 body ops, under threshold
  const size_t before = h.g.ops.size();
  const int carved = carve_islands(h.g, h.fills, h.terms, {});
  expect("short none carved", carved == 0);
  expect("short ops unchanged", h.g.ops.size() == before);
}

static void test_propto_density_refused() {
  HmmGraph h = build_hmm(8);
  for (auto& op : h.g.ops)
    if (op.opcode == OP_NORMAL_LPDF) op.variant = 0x86;  // propto ON
  const size_t before = h.g.ops.size();
  const int carved = carve_islands(h.g, h.fills, h.terms, {});
  expect("propto none carved", carved == 0);
  expect("propto ops unchanged", h.g.ops.size() == before);
}

static void test_unsupported_op_splits() {
  // A vector-out op mid-region splits the run into halves below the
  // threshold. It used to be POW, but POW -- and every scalar-out op with
  // a kernel -- now compiles as a CALL; what still refuses is an output
  // wider than one register (phase 2 of the kernel-call plan).
  HmmGraph h = build_hmm(5);  // 55 body ops
  Graph& g = h.g;
  const size_t mid = g.ops.size() / 2;
  Op pw;
  pw.opcode = OP_REP_VEC;
  pw.n_in = 1;
  pw.in[0] = g.ops[mid].in[0];
  pw.out = g.add_slot(3, false);
  g.ops.insert(g.ops.begin() + (long)mid, pw);
  h.terms.back() = h.g.result_slot;  // unchanged, re-anchor after insert
  const size_t before = g.ops.size();
  const int carved = carve_islands(g, h.fills, h.terms, {});
  expect("split none carved", carved == 0);
  expect("split ops unchanged", g.ops.size() == before);
}

// A short elementwise op between two scalar runs, as the vectorize pass
// leaves in iohmm_reg.
struct VectorBinaryGraph {
  Graph g;
  Fills fills;
  std::vector<int> terms;
};

// Operand domains: 'b' is a chain value plus 1.5 to 4.5, 's' a chain value
// in (0, 1).
struct VectorOpSpec {
  uint16_t opcode;
  const char* name;
  int n_in;
  const char* domains;
};

static const VectorOpSpec kVectorOps[] = {
    {OP_ADD, "add", 2, "bb"},
    {OP_SUB, "sub", 2, "bb"},
    {OP_MUL, "mul", 2, "bb"},
    {OP_DIV, "div", 2, "bb"},
    {OP_POW, "pow", 2, "bs"},
    {OP_FMAX, "fmax", 2, "bb"},
    {OP_FMIN, "fmin", 2, "bb"},
    {OP_LSE2, "lse2", 2, "bb"},
    {OP_LOG_DIFF_EXP, "log_diff_exp", 2, "bs"},
    {OP_LMULTIPLY, "lmultiply", 2, "bb"},
    {OP_FMA, "fma", 3, "bbb"},
    {OP_LOG_MIX, "log_mix", 3, "sbb"},
    {OP_NEG, "neg", 1, "b"},
    {OP_EXPV, "exp", 1, "s"},
    {OP_LOGV, "log", 1, "b"},
    {OP_SQRT, "sqrt", 1, "b"},
    {OP_SQUARE, "square", 1, "b"},
    {OP_INV_LOGIT, "inv_logit", 1, "b"},
    {OP_LOG1M, "log1m", 1, "s"},
    {OP_TANHV, "tanh", 1, "b"},
    {OP_INV, "inv", 1, "b"},
    {OP_ABS, "abs", 1, "b"},
    {OP_LOG1P_EXP, "log1p_exp", 1, "b"},
};

// `vec` bit k makes operand k a length-n vector built element by element
// from the first run; a clear bit makes it one scalar from that run.
static VectorBinaryGraph build_vector_op(const VectorOpSpec& spec, int vec,
                                         int n) {
  VectorBinaryGraph h;
  Graph& g = h.g;
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    h.fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  auto chain = [&](int t, int steps, std::vector<int>* taps) {
    for (int i = 0; i < steps; ++i) {
      const int m = g.add_slot(1, false);
      g.add_op(OP_MUL, {t, cslot(0.7 + 0.05 * i)}, m);
      const int s = g.add_slot(1, false);
      g.add_op(OP_ADD, {m, cslot(0.1 * i - 0.4)}, s);
      t = g.add_slot(1, false);
      g.add_op(OP_INV_LOGIT, {s}, t);
      if (taps) taps->push_back(t);
    }
    return t;
  };
  const int p = g.add_slot(1, true);
  std::vector<int> taps;
  chain(p, 12, &taps);
  size_t next_tap = 0;
  auto value = [&](char domain) {
    const int tap = taps[next_tap++ % taps.size()];
    if (domain == 's') return tap;
    const int e = g.add_slot(1, false);
    g.add_op(OP_ADD, {tap, cslot(1.5 + 0.5 * (double)(next_tap % 7))}, e);
    return e;
  };
  int operands[3] = {0, 0, 0};
  for (int k = 0; k < spec.n_in; ++k) {
    if (!((vec >> k) & 1)) {
      operands[k] = value(spec.domains[k]);
      continue;
    }
    const int z = g.add_slot(n, false);
    h.fills.emplace_back(z, std::vector<double>((size_t)n, 0.0));
    int cur = z;
    for (int e = 0; e < n; ++e) {
      const int dst = g.add_slot(n, false);
      g.add_op(OP_SET_INDEX, {cur, value(spec.domains[k])}, dst, {e});
      cur = dst;
    }
    operands[k] = cur;
  }
  const int v = g.add_slot(n, false);
  if (spec.n_in == 1)
    g.add_op(spec.opcode, {operands[0]}, v);
  else if (spec.n_in == 2)
    g.add_op(spec.opcode, {operands[0], operands[1]}, v);
  else
    g.add_op(spec.opcode, {operands[0], operands[1], operands[2]}, v);
  int t = -1;
  for (int k = 0; k < 3; ++k) {
    const int e = g.add_slot(1, false);
    g.add_op(OP_INDEX, {v}, e, {k % n});
    if (t < 0) {
      t = e;
      continue;
    }
    const int m = g.add_slot(1, false);
    g.add_op(OP_MUL, {t, e}, m);
    t = m;
  }
  const int scaled = g.add_slot(1, false);
  g.add_op(OP_MUL, {t, cslot(1e-3)}, scaled);
  t = chain(scaled, 12, nullptr);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {t, cslot(0.25)}, lp);
  g.result_slot = lp;
  h.terms.push_back(lp);
  return h;
}

static void check_vector_op_joins(const std::string& tag, VectorBinaryGraph ref,
                                  VectorBinaryGraph isl, uint16_t opcode,
                                  int n) {
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);
  expect((tag + " grad nonzero").c_str(), want.size() == 2 && want[1] != 0.0);
  const int carved = carve_islands(isl.g, isl.fills, isl.terms, {});
  expect_eq(tag + " carved", carved, 1);
  int islands = 0, vector_ops = 0;
  for (const Op& op : isl.g.ops) {
    if (op.opcode == OP_ISLAND) ++islands;
    if (op.opcode == opcode && isl.g.slots[op.out].len == n) ++vector_ops;
  }
  expect_eq(tag + " islands", islands, 1);
  expect_eq(tag + " vector ops left", vector_ops, 0);
  // One island, one extraction of the live-out, the term-producing op.
  expect_eq(tag + " ops", (int)isl.g.ops.size(), 3);
  const std::vector<double> got = run_grad_twice(std::move(isl.g), isl.fills);
  expect((tag + " sizes").c_str(), got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(tag + " v" + std::to_string(i), got[i], want[i]);
}

static void test_vector_op_joins_runs() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  for (const VectorOpSpec& spec : kVectorOps) {
    for (int vec = 1; vec < (1 << spec.n_in); ++vec) {
      // Every operand a vector, then each single operand a vector with the
      // rest broadcast scalars.
      const bool all = vec == (1 << spec.n_in) - 1;
      const bool one = (vec & (vec - 1)) == 0;
      if (!all && !one) continue;
      const std::string tag =
          std::string("vecop ") + spec.name + " vec=" + std::to_string(vec);
      check_vector_op_joins(tag, build_vector_op(spec, vec, 3),
                            build_vector_op(spec, vec, 3), spec.opcode, 3);
    }
  }
}

// Wider than any per-element cap, with the vector operand a live-in.
static void test_wide_vector_op_joins_runs() {
  for (const VectorOpSpec& spec : kVectorOps) {
    check_vector_op_joins(std::string("wide ") + spec.name,
                          build_vector_op(spec, 3, 200),
                          build_vector_op(spec, 3, 200), spec.opcode, 200);
  }
}

// The estimate's choice between a run carved whole and carved at its
// vector ops. Priced, so these run outside the STANLI_ISLAND_ALWAYS batch.
// Two scalar runs joined by a length-3 add of two vectors the first run
// built: whole, the add's operands never leave the island.
static VectorBinaryGraph build_join_wins() {
  VectorBinaryGraph h;
  Graph& g = h.g;
  const int p = g.add_slot(1, true);
  const int q = g.add_slot(1, true);
  auto chain = [&](int t, int steps, std::vector<int>* taps) {
    for (int i = 0; i < steps; ++i) {
      const int m = g.add_slot(1, false);
      g.add_op(OP_MUL, {t, q}, m);
      t = g.add_slot(1, false);
      g.add_op(OP_INV_LOGIT, {m}, t);
      if (taps) taps->push_back(t);
    }
    return t;
  };
  std::vector<int> taps;
  chain(p, 18, &taps);
  int vecs[2];
  for (int k = 0; k < 2; ++k) {
    const int z = g.add_slot(3, false);
    h.fills.emplace_back(z, std::vector<double>(3, 0.0));
    int cur = z;
    for (int e = 0; e < 3; ++e) {
      const int dst = g.add_slot(3, false);
      g.add_op(OP_SET_INDEX, {cur, taps[(size_t)(3 * k + e)]}, dst, {e});
      cur = dst;
    }
    vecs[k] = cur;
  }
  const int v = g.add_slot(3, false);
  g.add_op(OP_ADD, {vecs[0], vecs[1]}, v);
  int t = -1;
  for (int k = 0; k < 3; ++k) {
    const int e = g.add_slot(1, false);
    g.add_op(OP_INDEX, {v}, e, {k});
    if (t < 0) {
      t = e;
      continue;
    }
    const int m = g.add_slot(1, false);
    g.add_op(OP_MUL, {t, e}, m);
    t = m;
  }
  t = chain(t, 18, nullptr);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_SUB, {t, q}, lp);
  g.result_slot = lp;
  h.terms.push_back(lp);
  return h;
}

static void test_join_wins_by_estimate() {
  VectorBinaryGraph ref = build_join_wins();
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);
  expect("join grad nonzero", want.size() == 3 && want[1] != 0.0);
  VectorBinaryGraph isl = build_join_wins();
  expect_eq("join carved", carve_islands(isl.g, isl.fills, isl.terms, {}), 1);
  expect_eq("join ops", (int)isl.g.ops.size(), 3);
  const std::vector<double> got = run_grad_twice(std::move(isl.g), isl.fills);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("join v" + std::to_string(i), got[i], want[i]);
}

// A profitable scalar run, a length-40 add, then a run the estimate refuses
// on its own (one 64-wide template copied per step).
// Whole, the refused half drags the run under; split, the first half is
// carved and the add and the wide steps stay graph ops.
static VectorBinaryGraph build_split_wins() {
  VectorBinaryGraph h;
  Graph& g = h.g;
  const int p = g.add_slot(1, true);
  const int q = g.add_slot(1, true);
  const int v = g.add_slot(40, true);
  const int c = g.add_slot(40, false);
  std::vector<double> cv(40);
  for (int k = 0; k < 40; ++k) cv[(size_t)k] = 0.5 + 0.01 * k;
  h.fills.emplace_back(c, cv);
  int t = p;
  for (int i = 0; i < 18; ++i) {
    const int m = g.add_slot(1, false);
    g.add_op(OP_MUL, {t, q}, m);
    t = g.add_slot(1, false);
    g.add_op(OP_INV_LOGIT, {m}, t);
  }
  const int w = g.add_slot(40, false);
  g.add_op(OP_ADD, {v, c}, w);
  const int e = g.add_slot(1, false);
  g.add_op(OP_INDEX, {w}, e, {0});
  int prev = g.add_slot(1, false);
  g.add_op(OP_MUL, {t, e}, prev);
  const int W = 64;
  for (int step = 0; step < 12; ++step) {
    const int sq = g.add_slot(1, false);
    g.add_op(OP_MUL, {prev, q}, sq);
    const int tmpl = g.add_slot(W, false);
    h.fills.emplace_back(tmpl, std::vector<double>((size_t)W, 0.0));
    const int wide = g.add_slot(W, false);
    g.add_op(OP_SET_INDEX, {tmpl, sq}, wide, {0});
    const int back = g.add_slot(1, false);
    g.add_op(OP_INDEX, {wide}, back, {0});
    prev = back;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_SUB, {prev, q}, lp);
  g.result_slot = lp;
  h.terms.push_back(lp);
  return h;
}

static void test_split_wins_by_estimate() {
  VectorBinaryGraph ref = build_split_wins();
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);
  expect("split grad nonzero",
         want.size() == 43 && want[1] != 0.0 && want[3] != 0.0);
  VectorBinaryGraph isl = build_split_wins();
  const size_t before = isl.g.ops.size();
  expect_eq("split carved", carve_islands(isl.g, isl.fills, isl.terms, {}), 1);
  // The 36-op chain became one island and one extraction; the add, the 38
  // wide-state ops and the term op remain.
  expect_eq("split ops", (int)isl.g.ops.size(), (int)before - 36 + 2);
  expect("split island first",
         !isl.g.ops.empty() && isl.g.ops[0].opcode == OP_ISLAND);
  int vector_adds = 0;
  for (const Op& op : isl.g.ops)
    if (op.opcode == OP_ADD && isl.g.slots[op.out].len == 40) ++vector_adds;
  expect_eq("split add stays", vector_adds, 1);
  const std::vector<double> got = run_grad_twice(std::move(isl.g), isl.fills);
  expect("split sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("split v" + std::to_string(i), got[i], want[i]);
}

// Runs `fn` with STANLI_DEBUG_ISLAND set and a diagnostic sink installed,
// and returns the captured lines.
static std::vector<std::string> capture_island_debug(
    const std::function<void()>& fn) {
  std::vector<std::string> lines;
  test_setenv("STANLI_DEBUG_ISLAND", "1", 1);
  set_diagnostic_sink(
      [&](const char* text, size_t len) { lines.emplace_back(text, len); });
  fn();
  set_diagnostic_sink(nullptr);
  test_unsetenv("STANLI_DEBUG_ISLAND");
  return lines;
}

static int64_t parse_field(const std::string& line, const std::string& key) {
  const size_t pos = line.find(key + "=");
  if (pos == std::string::npos) return -1;
  return std::atoll(line.c_str() + pos + key.size() + 1);
}

static bool ops_match(const Op& x, const Op& y) {
  if (x.opcode != y.opcode || x.out != y.out || x.out2 != y.out2 ||
      x.n_in != y.n_in || x.variant != y.variant || x.n_idata != y.n_idata)
    return false;
  for (int k = 0; k < x.n_in; ++k)
    if (x.in[k] != y.in[k]) return false;
  for (int64_t k = 0; k < x.n_idata; ++k)
    if (x.idata[k] != y.idata[k]) return false;
  return true;
}

static VectorBinaryGraph build_join_guard_fires() {
  VectorBinaryGraph h;
  Graph& g = h.g;
  const int p = g.add_slot(1, true);
  const int q = g.add_slot(1, true);
  const int v = g.add_slot(40, true);
  const int c = g.add_slot(40, false);
  std::vector<double> cv(40);
  for (int k = 0; k < 40; ++k) cv[(size_t)k] = 0.5 + 0.01 * k;
  h.fills.emplace_back(c, cv);
  int t = p;
  for (int i = 0; i < 18; ++i) {
    const int m = g.add_slot(1, false);
    g.add_op(OP_MUL, {t, q}, m);
    t = g.add_slot(1, false);
    g.add_op(OP_INV_LOGIT, {m}, t);
  }
  const int w = g.add_slot(40, false);
  g.add_op(OP_ADD, {v, c}, w);
  const int e = g.add_slot(1, false);
  g.add_op(OP_INDEX, {w}, e, {0});
  const int lp = g.add_slot(1, false);
  g.add_op(OP_MUL, {t, e}, lp);
  g.result_slot = lp;
  h.terms.push_back(lp);
  return h;
}

static void test_join_guard_skips_a_joined_compile_split_would_lose() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  bool skipped = false;
  for (const std::string& l : capture_island_debug([] {
         VectorBinaryGraph h = build_join_guard_fires();
         carve_islands(h.g, h.fills, h.terms, {});
       }))
    if (l.rfind("island? ops=", 0) == 0 &&
        l.find("skip=1") != std::string::npos)
      skipped = true;
  expect("join guard fired", skipped);

  VectorBinaryGraph guarded = build_join_guard_fires();
  const int guarded_carved =
      carve_islands(guarded.g, guarded.fills, guarded.terms, {});

  test_setenv("STANLI_NO_ISLAND_JOIN_GUARD", "1", 1);
  VectorBinaryGraph unguarded = build_join_guard_fires();
  const int unguarded_carved =
      carve_islands(unguarded.g, unguarded.fills, unguarded.terms, {});
  test_unsetenv("STANLI_NO_ISLAND_JOIN_GUARD");

  expect_eq("guarded carved count matches unguarded", guarded_carved,
            unguarded_carved);
  expect_eq("guarded op count matches unguarded", (int)guarded.g.ops.size(),
            (int)unguarded.g.ops.size());
  const size_t n = guarded.g.ops.size() < unguarded.g.ops.size()
                       ? guarded.g.ops.size()
                       : unguarded.g.ops.size();
  for (size_t k = 0; k < n; ++k)
    expect(("op " + std::to_string(k) + " matches unguarded").c_str(),
           ops_match(guarded.g.ops[k], unguarded.g.ops[k]));
}

static VectorBinaryGraph build_two_piece_split_loses() {
  VectorBinaryGraph h;
  Graph& g = h.g;
  const int p = g.add_slot(1, true);
  int qs[4];
  for (int& q : qs) q = g.add_slot(1, true);
  const int v = g.add_slot(2, true);
  const int c = g.add_slot(2, false);
  h.fills.emplace_back(c, std::vector<double>{0.5, 0.6});
  const auto chain = [&](int t0, int steps) {
    int t = t0;
    for (int i = 0; i < steps; ++i) {
      const int m = g.add_slot(1, false);
      g.add_op(OP_MUL, {t, qs[i % 4]}, m);
      t = g.add_slot(1, false);
      g.add_op(OP_INV_LOGIT, {m}, t);
    }
    return t;
  };
  const int t1 = chain(p, 18);
  const int w = g.add_slot(2, false);
  g.add_op(OP_ADD, {v, c}, w);
  const int e = g.add_slot(1, false);
  g.add_op(OP_INDEX, {w}, e, {0});
  const int t2 = chain(e, 18);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_MUL, {t1, t2}, lp);
  g.result_slot = lp;
  h.terms.push_back(lp);
  return h;
}

static void test_split_skip_avoids_compiling_split_pieces() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  bool skipped = false;
  int piece_estimate_lines = 0;
  for (const std::string& l : capture_island_debug([] {
         VectorBinaryGraph h = build_two_piece_split_loses();
         carve_islands(h.g, h.fills, h.terms, {});
       })) {
    if (l.rfind("island? ops=", 0) == 0 &&
        l.find("split_skip=1") != std::string::npos)
      skipped = true;
    if (l.rfind("island? ops=", 0) == 0 &&
        l.find("graph=") != std::string::npos)
      ++piece_estimate_lines;
  }
  expect("split skip fired", skipped);
  expect_eq("one estimate line", piece_estimate_lines, 1);

  VectorBinaryGraph ref = build_two_piece_split_loses();
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);
  VectorBinaryGraph isl = build_two_piece_split_loses();
  expect_eq("two-piece carved", carve_islands(isl.g, isl.fills, isl.terms, {}),
            1);
  expect("two-piece island first",
         !isl.g.ops.empty() && isl.g.ops[0].opcode == OP_ISLAND);
  const std::vector<double> got = run_grad_twice(std::move(isl.g), isl.fills);
  expect("two-piece sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("two-piece v" + std::to_string(i), got[i], want[i]);
}

static void test_split_skip_off_by_guard() {
  VectorBinaryGraph guarded = build_two_piece_split_loses();
  const int guarded_carved =
      carve_islands(guarded.g, guarded.fills, guarded.terms, {});

  test_setenv("STANLI_NO_ISLAND_JOIN_GUARD", "1", 1);
  VectorBinaryGraph unguarded = build_two_piece_split_loses();
  const int unguarded_carved =
      carve_islands(unguarded.g, unguarded.fills, unguarded.terms, {});
  test_unsetenv("STANLI_NO_ISLAND_JOIN_GUARD");

  expect_eq("split-skip carved count matches unguarded", guarded_carved,
            unguarded_carved);
  expect_eq("split-skip op count matches unguarded", (int)guarded.g.ops.size(),
            (int)unguarded.g.ops.size());
  const size_t n = guarded.g.ops.size() < unguarded.g.ops.size()
                       ? guarded.g.ops.size()
                       : unguarded.g.ops.size();
  for (size_t k = 0; k < n; ++k)
    expect(
        ("op " + std::to_string(k) + " matches unguarded (split-skip)").c_str(),
        ops_match(guarded.g.ops[k], unguarded.g.ops[k]));
}

// join_cost_floor and split_cost_floor are meant to be bounds on one cost
// function, not their own arithmetic: a refactor that expresses them that
// way must leave every number here untouched. build_join_guard_fires hits
// the single-run path (join_cost_floor); build_two_piece_split_loses hits
// the multi-piece path (split_cost_floor and split_has_multiple_pieces).
static void test_join_and_split_floor_values_pinned() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  std::string join_line;
  for (const std::string& l : capture_island_debug([] {
         VectorBinaryGraph h = build_join_guard_fires();
         carve_islands(h.g, h.fills, h.terms, {});
       }))
    if (l.find("join_floor=") != std::string::npos) join_line = l;
  expect("join floor line captured", !join_line.empty());
  expect_eq("join_floor value", parse_field(join_line, "join_floor"),
            (int64_t)441);
  expect_eq("join floor's split value", parse_field(join_line, "split"),
            (int64_t)249);

  std::string split_line;
  for (const std::string& l : capture_island_debug([] {
         VectorBinaryGraph h = build_two_piece_split_loses();
         carve_islands(h.g, h.fills, h.terms, {});
       }))
    if (l.find("split_floor=") != std::string::npos) split_line = l;
  expect("split floor line captured", !split_line.empty());
  // The joined program omits one private constant's terminal adjoint clear.
  // Both bounds charge that same one-instruction reduction.
  expect_eq("split_floor value", parse_field(split_line, "split_floor"),
            (int64_t)433);
  expect_eq("split floor's joined value", parse_field(split_line, "joined"),
            (int64_t)428);
}

// A wide-state chain (every one of its ops must carry the whole `width`-
// element state across, the same shape test_inplace_slices_carved shows
// is a profitable island on its own) collapsing to a scalar, then a
// plain scalar chain of comparable length (build_split_wins's own
// profitable shape): the cheap crossing is the collapse point, and any
// cut inside the wide chain is expensive by construction, since it drags
// the whole state across instead of the one reduced scalar. A single
// two-element ADD at the very front is the only op the strict vocabulary
// refuses, so liveness must judge everything after it unaided.
static VectorBinaryGraph build_wide_then_narrow(int width, int n_updates,
                                                int chain_len) {
  VectorBinaryGraph h;
  Graph& g = h.g;
  const int slice_rhs = g.add_slot(2, true);
  const int q = g.add_slot(1, true);
  const int vec = g.add_slot(width, true);

  const int marker_a = g.add_slot(2, false);
  h.fills.emplace_back(marker_a, std::vector<double>{0.3, 0.7});
  const int marker_w = g.add_slot(2, false);
  g.add_op(OP_ADD, {marker_a, marker_a}, marker_w);
  const int marker_e = g.add_slot(1, false);
  g.add_op(OP_INDEX, {marker_w}, marker_e, {0});

  for (int k = 0; k < n_updates; ++k)
    g.add_op(OP_SET_SLICE_INPLACE, {vec, slice_rhs}, vec, {k % (width - 2)});
  const int reduced = g.add_slot(1, false);
  g.add_op(OP_LOG_SUM_EXP, {vec}, reduced);

  int t = g.add_slot(1, false);
  g.add_op(OP_ADD, {reduced, marker_e}, t);
  for (int i = 0; i < chain_len; ++i) {
    const int m = g.add_slot(1, false);
    g.add_op(OP_MUL, {t, q}, m);
    t = g.add_slot(1, false);
    g.add_op(OP_INV_LOGIT, {m}, t);
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_MUL, {t, t}, lp);
  g.result_slot = lp;
  h.terms.push_back(lp);
  return h;
}

// Liveness must not fragment the wide-state chain, where every position
// is expensive to cut, when the cheap cut right after its own reduction
// to a scalar is available: no accepted (graph >= island) liveness piece
// may be shorter than the wide chain while starting inside it.
static void test_liveness_prefers_the_cheap_cut_over_the_expensive_one() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const int width = 40, n_updates = 36, chain_len = 40;
  const int64_t wide_ops = 2 + n_updates;  // the two marker ops, then the
                                           // slice-update chain
  bool saw_accepted_piece = false;
  for (const std::string& l : capture_island_debug([&] {
         VectorBinaryGraph h =
             build_wide_then_narrow(width, n_updates, chain_len);
         carve_islands(h.g, h.fills, h.terms, {});
       })) {
    if (l.rfind("island-liveness? ops=", 0) != 0) continue;
    const int64_t ops = parse_field(l, "ops");
    const int64_t graph = parse_field(l, "graph");
    const int64_t island = parse_field(l, "island");
    const int64_t boundary = parse_field(l, "boundary");
    if (graph < island) continue;  // refused, not a real carving option
    saw_accepted_piece = true;
    // A width-element value crossing the boundary costs at least
    // 2 * width in the live-in charge alone (joined_boundary); a piece
    // shorter than the wide chain with a boundary anywhere near that
    // would mean a fragment of the wide chain itself was carved,
    // dragging most of its state across instead of the one reduced
    // scalar the cheap cut after it carries.
    expect("accepted liveness piece is not an expensive wide-chain fragment",
           ops >= wide_ops || boundary < (int64_t)width);
  }
  expect("at least one accepted liveness piece appeared", saw_accepted_piece);

  VectorBinaryGraph ref = build_wide_then_narrow(width, n_updates, chain_len);
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);
  VectorBinaryGraph isl = build_wide_then_narrow(width, n_updates, chain_len);
  carve_islands(isl.g, isl.fills, isl.terms, {});
  const std::vector<double> got = run_grad_twice(std::move(isl.g), isl.fills);
  expect("wide-then-narrow sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("wide-then-narrow v" + std::to_string(i), got[i], want[i]);
}

// A scalar fan (strict-admissible on its own) reduced to one value,
// immediately followed by a length-2 vector op the strict vocabulary
// refuses, then a plain scalar chain: the strict cut and the pressure
// minimum both land right after the fan's own reduction, since nothing
// is live across that point but the one reduced value.
static VectorBinaryGraph build_fan_reduce_forced_then_chain(int width,
                                                            int chain_len) {
  VectorBinaryGraph h;
  Graph& g = h.g;
  const int p = g.add_slot(1, true);
  std::vector<int> c(width);
  for (int k = 0; k < width; ++k) {
    c[k] = g.add_slot(1, false);
    h.fills.emplace_back(c[k], std::vector<double>{0.3 + 0.01 * (double)k});
  }
  std::vector<int> t(width);
  for (int k = 0; k < width; ++k) {
    t[k] = g.add_slot(1, false);
    g.add_op(OP_MUL, {p, c[k]}, t[k]);
  }
  int acc = t[0];
  for (int k = 1; k < width; ++k) {
    const int nacc = g.add_slot(1, false);
    g.add_op(OP_ADD, {acc, t[k]}, nacc);
    acc = nacc;
  }
  const int v = g.add_slot(2, true);
  const int cc = g.add_slot(2, false);
  h.fills.emplace_back(cc, std::vector<double>{0.4, 0.6});
  const int w = g.add_slot(2, false);
  g.add_op(OP_ADD, {v, cc}, w);
  const int e = g.add_slot(1, false);
  g.add_op(OP_INDEX, {w}, e, {0});
  int chain = g.add_slot(1, false);
  g.add_op(OP_ADD, {acc, e}, chain);
  for (int k = 0; k < chain_len; ++k) {
    const int nchain = g.add_slot(1, false);
    g.add_op(OP_ADD, {chain, c[k % width]}, nchain);
    chain = nchain;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_MUL, {chain, chain}, lp);
  g.result_slot = lp;
  h.terms.push_back(lp);
  return h;
}

// With nothing but the strict-forced boundary to recommend itself as a
// cut, liveness's pressure search agrees with it: the two carvings must
// match op for op.
static void test_liveness_cut_coincides_with_strict_cut() {
  VectorBinaryGraph ref = build_fan_reduce_forced_then_chain(40, 60);
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);

  VectorBinaryGraph h = build_fan_reduce_forced_then_chain(40, 60);
  const int carved = carve_islands(h.g, h.fills, h.terms, {});
  expect_eq("coincide carved one", carved, 1);
  int islands = 0;
  for (const Op& op : h.g.ops)
    if (op.opcode == OP_ISLAND) ++islands;
  expect_eq("coincide island ops", islands, 1);
  const std::vector<double> got = run_grad_twice(std::move(h.g), h.fills);
  expect("coincide sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("coincide v" + std::to_string(i), got[i], want[i]);
}

// build_join_guard_fires naturally decides kSplit (join_floor exceeds
// split, test_join_guard_skips_a_joined_compile_split_would_lose): with
// no split path at all, STANLI_NO_ISLAND_LIVENESS=1 must change what
// gets carved here, since nothing else can recover the accepted island
// splitting would have found.
static void test_no_island_liveness_disables_splitting() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  VectorBinaryGraph with_split = build_join_guard_fires();
  const int carved_with_split =
      carve_islands(with_split.g, with_split.fills, with_split.terms, {});
  expect_eq("split path carves one", carved_with_split, 1);

  test_setenv("STANLI_NO_ISLAND_LIVENESS", "1", 1);
  VectorBinaryGraph no_split = build_join_guard_fires();
  const int carved_no_split =
      carve_islands(no_split.g, no_split.fills, no_split.terms, {});
  test_unsetenv("STANLI_NO_ISLAND_LIVENESS");

  expect("STANLI_NO_ISLAND_LIVENESS changes this carving",
         carved_no_split != carved_with_split ||
             with_split.g.ops.size() != no_split.g.ops.size());
}

// build_two_piece_split_loses has two strict sub-runs the estimate would
// carve on their own, joined by a length-2 vector op; strict can only
// offer two separately-boundaried islands, but liveness recognizes the
// whole 74-op span compiles as one piece under the run's own (non-strict)
// vocabulary and prices that instead, at a lower cost than the two-piece
// floor test_join_and_split_floor_values_pinned pins (433).
static void test_liveness_finds_a_cheaper_split_than_strict() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  int64_t joined_cost = -1;
  int matches = 0;
  int carved = 0;
  for (const std::string& l : capture_island_debug([&] {
         VectorBinaryGraph h = build_two_piece_split_loses();
         carved = carve_islands(h.g, h.fills, h.terms, {});
       })) {
    if (l.rfind("island? ops=", 0) != 0 ||
        l.find("graph=") == std::string::npos)
      continue;
    ++matches;
    joined_cost = parse_field(l, "island") + parse_field(l, "boundary");
  }
  expect_eq("cheaper-split carved one", carved, 1);
  expect_eq("cheaper-split estimate line captured once", matches, 1);
  expect("cheaper-split cost beats the pinned strict-piece floor",
         joined_cost < 434);
}

// Caching changes the amount of search, never its chosen partition or tape.
// Include wide state, strict/pressure disagreement, a joined winner, and a
// coincident cut. Rendering includes the compiled forward and adjoint bodies.
static void test_liveness_cached_matches_uncached() {
  const std::vector<std::function<VectorBinaryGraph()>> builders = {
      [] { return build_wide_then_narrow(40, 36, 40); },
      [] { return build_fan_reduce_forced_then_chain(40, 60); },
      [] { return build_two_piece_split_loses(); },
      [] { return build_join_guard_fires(); }};
  for (const auto& build : builders) {
    auto cached = build();
    auto uncached = build();
    const int cached_count =
        carve_islands(cached.g, cached.fills, cached.terms, {});
    test_setenv("STANLI_NO_ISLAND_PRICING_CACHE", "1", 1);
    const int uncached_count =
        carve_islands(uncached.g, uncached.fills, uncached.terms, {});
    test_unsetenv("STANLI_NO_ISLAND_PRICING_CACHE");
    expect_eq("pricing cache chosen count", cached_count, uncached_count);
    std::string cached_graph, uncached_graph;
    print_graph(cached_graph, cached.g);
    print_graph(uncached_graph, uncached.g);
    expect("pricing cache compiled graph", cached_graph == uncached_graph);
    const auto got = run_grad_twice(std::move(cached.g), cached.fills);
    const auto want = run_grad_twice(std::move(uncached.g), uncached.fills);
    expect("pricing cache bitwise gradients", got == want);
  }
}

static void test_liveness_search_budget() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  // Many overlapping cuts exceed the work allowance. The budget changes
  // which proven partitions are considered, never the graph's semantics.
  const auto build = [] { return build_wide_then_narrow(40, 1200, 1200); };
  auto plain = build();
  const auto want = run_grad_twice(std::move(plain.g), plain.fills);
  auto bounded = build();
  test_setenv("STANLI_ISLAND_PRICING_BUDGET", "1", 1);
  const auto lines = capture_island_debug(
      [&] { carve_islands(bounded.g, bounded.fills, bounded.terms, {}); });
  test_unsetenv("STANLI_ISLAND_PRICING_BUDGET");
  bool skipped = false;
  for (const auto& line : lines) {
    if (line.rfind("island-pricing work=", 0) != 0) continue;
    expect("pricing work bounded",
           parse_field(line, "work") <= parse_field(line, "limit"));
    skipped |= parse_field(line, "skipped") > 0;
  }
  expect("large partition search reached budget", skipped);
  const auto got = run_grad_twice(std::move(bounded.g), bounded.fills);
  expect("budget result size", got.size() == want.size());
  for (size_t i = 0; i < got.size() && i < want.size(); ++i)
    expect_close("budget preserves gradient", got[i], want[i]);

  // A small search completes under the allowance and keeps exactly the
  // original chosen programs, including their forward and reverse bodies.
  auto original = build_wide_then_narrow(40, 36, 40);
  auto limited = build_wide_then_narrow(40, 36, 40);
  test_setenv("STANLI_ISLAND_PRICING_BUDGET", "0", 1);
  carve_islands(original.g, original.fills, original.terms, {});
  test_setenv("STANLI_ISLAND_PRICING_BUDGET", "1", 1);
  carve_islands(limited.g, limited.fills, limited.terms, {});
  test_unsetenv("STANLI_ISLAND_PRICING_BUDGET");
  std::string a, b;
  print_graph(a, original.g);
  print_graph(b, limited.g);
  expect("unexhausted budget preserves compiled graph", a == b);
}

// Many length-`width` DOT ops feeding a scalar chain.
static VectorBinaryGraph build_dot_heavy(int width) {
  VectorBinaryGraph h;
  Graph& g = h.g;
  const int p = g.add_slot(1, true);
  auto cvec = [&](double base) {
    const int s = g.add_slot(width, false);
    std::vector<double> v((size_t)width);
    for (int k = 0; k < width; ++k) v[(size_t)k] = base + 0.01 * (double)k;
    h.fills.emplace_back(s, v);
    return s;
  };
  int t = p;
  for (int i = 0; i < 40; ++i) {
    const int scaled = g.add_slot(width, false);
    g.add_op(OP_MUL, {cvec(0.3 + 0.01 * (double)i), t}, scaled);
    const int d = g.add_slot(1, false);
    g.add_op(OP_DOT, {scaled, cvec(0.6 + 0.01 * (double)i)}, d);
    const int nt = g.add_slot(1, false);
    g.add_op(OP_ADD, {t, d}, nt);
    t = nt;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {t, t}, lp);
  g.result_slot = lp;
  h.terms.push_back(lp);
  return h;
}

// The single "ops=... graph=... island=... boundary=..." line evaluate()
// prints for the joined candidate, or empty if none appeared.
static std::string capture_estimate_line(const std::function<void()>& fn) {
  std::string line;
  int matches = 0;
  for (const std::string& l : capture_island_debug(fn))
    if (l.rfind("island? ops=", 0) == 0 &&
        l.find("graph=") != std::string::npos &&
        l.find("boundary=") != std::string::npos) {
      line = l;
      ++matches;
    }
  expect_eq("one estimate line", matches, 1);
  return line;
}

// A DOT's width feeds both the graph side of the estimate (graph_cost's
// element correction) and the island side (touches_width), so doubling it
// should move both, not just one.
static void test_dot_width_estimate_moves_together() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  test_setenv("STANLI_NO_ISLAND_JOIN_GUARD", "1", 1);
  const std::string at40 = capture_estimate_line([] {
    VectorBinaryGraph h = build_dot_heavy(40);
    carve_islands(h.g, h.fills, h.terms, {});
  });
  const std::string at80 = capture_estimate_line([] {
    VectorBinaryGraph h = build_dot_heavy(80);
    carve_islands(h.g, h.fills, h.terms, {});
  });
  test_unsetenv("STANLI_NO_ISLAND_JOIN_GUARD");
  expect("dot estimate at width 40 captured", !at40.empty());
  expect("dot estimate at width 80 captured", !at80.empty());
  if (at40.empty() || at80.empty()) return;
  const int64_t graph40 = parse_field(at40, "graph");
  const int64_t island40 = parse_field(at40, "island");
  const int64_t graph80 = parse_field(at80, "graph");
  const int64_t island80 = parse_field(at80, "island");
  expect("dot width graph cost grows", graph80 > graph40);
  expect("dot width island cost grows", island80 > island40);
}

// A fixed-length scalar ADD chain (n steps) reading `k_distinct` constant
// slots round-robin: `k_distinct == 1` shares one constant across every
// step, `k_distinct == n` gives every step its own. The op count, and so
// the instruction count both sides of the chain pay, stays the same
// either way; only the number of distinct absorbed constants changes.
static VectorBinaryGraph build_const_chain(int n, int k_distinct) {
  VectorBinaryGraph h;
  Graph& g = h.g;
  const int p = g.add_slot(1, true);
  std::vector<int> consts((size_t)k_distinct);
  for (int k = 0; k < k_distinct; ++k) {
    consts[(size_t)k] = g.add_slot(1, false);
    h.fills.emplace_back(consts[(size_t)k],
                         std::vector<double>{0.01 + 0.001 * (double)k});
  }
  int t = p;
  for (int i = 0; i < n; ++i) {
    const int c = consts[(size_t)(i % k_distinct)];
    const int nt = g.add_slot(1, false);
    g.add_op(OP_ADD, {t, c}, nt);
    t = nt;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {t, t}, lp);
  g.result_slot = lp;
  h.terms.push_back(lp);
  return h;
}

// Reading many distinct constants must not cost the register-file weight a
// live-in or a computed value costs: it may only cost each constant's own
// materializing instruction, forward and backward.
static void test_const_count_does_not_grow_island_cost() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  constexpr int kSteps = 40;
  const std::string one_const = capture_estimate_line([] {
    VectorBinaryGraph h = build_const_chain(kSteps, 1);
    carve_islands(h.g, h.fills, h.terms, {});
  });
  const std::string many_consts = capture_estimate_line([] {
    VectorBinaryGraph h = build_const_chain(kSteps, kSteps);
    carve_islands(h.g, h.fills, h.terms, {});
  });
  expect("const chain one captured", !one_const.empty());
  expect("const chain many captured", !many_consts.empty());
  if (one_const.empty() || many_consts.empty()) return;
  const int64_t island_one = parse_field(one_const, "island");
  const int64_t island_many = parse_field(many_consts, "island");
  // kSteps - 1 extra distinct constants, each paying its own instructions
  // (CONST forward, a zeroing adjoint backward, one adjoint cell) but not
  // a register-file charge, which would add kValueRegWeight (2) more.
  const int64_t grew = island_many - island_one;
  const int64_t want_max = 4 * (kSteps - 1);
  expect("island cost grows only by the constants' instructions",
         grew >= 0 && grew <= want_max);
}

// A region that carries far more state than it computes: each step drops
// one scalar into its own wide template, so the register file grows by a
// whole vector per three instructions, and the file is written by the
// forward and read back by the backward every call. This is the one shape
// the estimate still has to refuse once the backward stops building vars:
// `bones_model` is it (36 ops behind 4,024 registers) and islands cost it
// 19x replayed, 4x with a generated adjoint.
static Graph build_wide_state(Fills& fills, std::vector<int>& terms) {
  Graph g;
  const int W = 64;
  int prev = g.add_slot(1, true);
  for (int t = 0; t < 12; ++t) {
    const int sq = g.add_slot(1, false);
    g.add_op(OP_MUL, {prev, prev}, sq);
    const int tmpl = g.add_slot(W, false);
    fills.emplace_back(tmpl, std::vector<double>((size_t)W, 0.0));
    const int wide = g.add_slot(W, false);
    g.add_op(OP_SET_INDEX, {tmpl, sq}, wide, {0});
    const int back = g.add_slot(1, false);
    g.add_op(OP_INDEX, {wide}, back, {0});
    prev = back;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {prev, prev}, lp);
  g.result_slot = lp;
  terms = {lp};
  return g;
}

static void test_wide_state_refused() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  Fills fills;
  std::vector<int> terms;
  Graph g = build_wide_state(fills, terms);
  const size_t before = g.ops.size();  // 36 in vocab, above kMinIslandOps
  const int carved = carve_islands(g, fills, terms, {});
  expect("wide none carved", carved == 0);
  expect("wide ops unchanged", g.ops.size() == before);

  // Pin the override directly instead of relying on the cross-path fixture
  // corpus to retain a model on exactly the losing side of the cost model.
  Fills forced_fills;
  std::vector<int> forced_terms;
  Graph forced = build_wide_state(forced_fills, forced_terms);
  test_setenv("STANLI_ISLAND_ALWAYS", "1", 1);
  expect("wide forced carve",
         carve_islands(forced, forced_fills, forced_terms, {}) == 1);
  test_unsetenv("STANLI_ISLAND_ALWAYS");
}

// The cost estimate, on the two shapes it has to tell apart. A wide
// state vector copied per step is `iohmm_reg`: the ops move far more
// than the register file does, and the island is the cheaper form.
static void test_vector_copies_carved() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  HmmGraph ref = build_hmm(8, 128);
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);

  HmmGraph ordinary = build_hmm(8, 128);
  test_setenv("STANLI_NO_PROGRAM_DEST_FORWARD", "1", 1);
  const int ordinary_carved =
      carve_islands(ordinary.g, ordinary.fills, ordinary.terms, {});
  test_unsetenv("STANLI_NO_PROGRAM_DEST_FORWARD");

  HmmGraph isl = build_hmm(8, 128);
  const int carved = carve_islands(isl.g, isl.fills, isl.terms, {});
  expect("copies carved==1", carved == 1);
  expect("copies opt-out also carved==1", ordinary_carved == 1);
  expect("copies ops==4", isl.g.ops.size() == 4);
  auto island_instructions = [](const Graph& g) {
    size_t n = 0;
    for (const Op& op : g.ops)
      if (op.opcode == OP_ISLAND)
        n += static_cast<const IslandProg*>(op.udata)->code.size();
    return n;
  };
  expect("copies forwarding shrinks an already profitable island",
         island_instructions(isl.g) < island_instructions(ordinary.g));
  const std::vector<double> got = run_grad_twice(std::move(isl.g), isl.fills);
  expect("copies sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("copies v" + std::to_string(i), got[i], want[i]);
}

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

// Group metadata must survive island carving, including one-element leaves.
static void test_grouped_softmax_island_refusal() {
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
    test_setenv("STANLI_ISLAND_ALWAYS", "1", 1);
    const int carved = carve_islands(h.g, h.fills, h.terms, {});
    test_unsetenv("STANLI_ISLAND_ALWAYS");
    expect("grouped softmax surrounding island carves", carved > 0);
    int grouped = 0;
    for (const auto& op : h.g.ops)
      if (op.opcode == OP_SOFTMAX && op.n_idata == 3) ++grouped;
    expect_eq("grouped softmax remains graph-visible", grouped, 1);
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

// A measured-cost boundary made from the same two facts as iohmm_reg:
// INDEX copies share their source's adjoint cell, while ADD_N expands to a
// short instruction chain. Charging one adjoint cell per forward register
// refuses this region; charging the compact file carves it. Constants keep
// the boundary honest by adding real value/adjoint work without a graph op.
static HmmGraph build_compact_cost_boundary() {
  HmmGraph h;
  Graph& g = h.g;
  constexpr int W = 4;
  const int x = g.add_slot(W, true);
  int last = -1;
  for (int t = 0; t < 8; ++t) {
    int e[W];
    for (int k = 0; k < W; ++k) {
      e[k] = g.add_slot(1, false);
      g.add_op(OP_INDEX, {x}, e[k], {k});
    }
    const int c = g.add_slot(1, false);
    h.fills.emplace_back(c, std::vector<double>{0.1 * (t + 1)});
    last = g.add_slot(1, false);
    g.add_op(OP_ADD_N, {e[0], e[1], e[2], e[3], c}, last);
  }
  h.body_ops = g.ops.size();  // 40 scalar ops, all one maximal run
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {last, last}, lp);  // target term ends the run
  h.terms.push_back(lp);
  g.result_slot = lp;
  return h;
}

// The adjoint file is what the boundary is about, so this runs with
// compaction off: with it on the copies never reach gen_adjoint, and the
// region clears the estimate by a margin instead of sitting on it.
static void test_compact_adjoint_cost_boundary() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  test_setenv("STANLI_NO_ISLAND_COMPACT", "1", 1);
  HmmGraph forced = build_compact_cost_boundary();
  const int64_t graph_cost = 6 * (int64_t)forced.body_ops;
  test_setenv("STANLI_ISLAND_ALWAYS", "1", 1);
  expect("compact boundary forced carve",
         carve_islands(forced.g, forced.fills, forced.terms, {}) == 1);
  test_unsetenv("STANLI_ISLAND_ALWAYS");
  const IslandProg* p = nullptr;
  for (const Op& op : forced.g.ops)
    if (op.opcode == OP_ISLAND) p = static_cast<const IslandProg*>(op.udata);
  expect("compact boundary has island", p != nullptr);
  if (p) {
    const int64_t streams =
        (int64_t)p->code.size() + (int64_t)p->adj.code.size();
    const int64_t old_sparse_cost = 3 * (int64_t)p->n_regs + streams;
    const int64_t compact_cost =
        2 * (int64_t)p->n_regs + p->adj.n_regs + streams;
    expect("compact boundary new wins", compact_cost < graph_cost);
    expect("compact boundary old loses", graph_cost < old_sparse_cost);
    expect("compact boundary actually smaller",
           p->adj.n_regs < (int)p->adj.adj_reg.size());
  }

  HmmGraph normal = build_compact_cost_boundary();
  expect("compact boundary default carve",
         carve_islands(normal.g, normal.fills, normal.terms, {}) == 1);
  test_unsetenv("STANLI_NO_ISLAND_COMPACT");

  HmmGraph compacted = build_compact_cost_boundary();
  expect("compact boundary carves compacted too",
         carve_islands(compacted.g, compacted.fills, compacted.terms, {}) == 1);
}

// The same recurrence on a two-element state: nothing is copied, so the
// island buys no data movement at all -- only the per-op tax. The estimate
// refused this shape while the backward replayed under var, because a var
// replay of the same arithmetic cost more than the ops did; with a
// generated adjoint the corpus regions it stands for measure 1.5-1.7x
// (`hmm_example`, `hmm_gaussian`, both `hmm_drive`s). So it carves now --
// and the gradient still has to be the one the ops produced.
static void test_scalar_chain_carved() {
  HmmGraph ref = build_hmm(8);
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);

  HmmGraph isl = build_hmm(8);
  const int carved = carve_islands(isl.g, isl.fills, isl.terms, {});
  expect("scalar chain carved==1", carved == 1);
  const std::vector<double> got = run_grad(std::move(isl.g), isl.fills);
  expect("scalar chain sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("scalar chain v" + std::to_string(i), got[i], want[i]);
}

static Graph build_native_extras(Fills& fills, std::vector<int>& terms) {
  Graph g;
  const int p0 = g.add_slot(1, true);
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  int acc = p0;
  for (int t = 0; t < 6; ++t) {
    const int il = g.add_slot(1, false);
    g.add_op(OP_INV_LOGIT, {acc}, il);
    const int pw = g.add_slot(1, false);
    g.add_op(OP_POW, {il, cslot(1.5)}, pw);
    const int iv = g.add_slot(1, false);
    g.add_op(OP_INV, {pw}, iv);
    const int fx = g.add_slot(1, false);
    g.add_op(OP_FMAX, {iv, cslot(0.2)}, fx);
    const int fn = g.add_slot(1, false);
    g.add_op(OP_FMIN, {fx, cslot(5.0)}, fn);
    const int ab = g.add_slot(1, false);
    g.add_op(OP_ABS, {fn}, ab);
    const int ld = g.add_slot(1, false);
    g.add_op(OP_LOG_DIFF_EXP, {ab, cslot(-1.0)}, ld);
    const int lm = g.add_slot(1, false);
    g.add_op(OP_LMULTIPLY, {ld, ab}, lm);
    const int l1 = g.add_slot(1, false);
    g.add_op(OP_LOG1P_EXP, {lm}, l1);
    acc = l1;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {acc, p0}, lp);
  g.result_slot = lp;
  terms = {lp};
  return g;
}

static void test_native_extras_carved() {
  Fills ref_fills;
  std::vector<int> ref_terms;
  Graph ref = build_native_extras(ref_fills, ref_terms);
  const std::vector<double> want = run_grad(std::move(ref), ref_fills);

  Fills fills;
  std::vector<int> terms;
  Graph g = build_native_extras(fills, terms);
  test_setenv("STANLI_ISLAND_ALWAYS", "1", 1);
  const int carved = carve_islands(g, fills, terms, {});
  test_unsetenv("STANLI_ISLAND_ALWAYS");
  expect("native extras carved==1", carved == 1);

  bool has_pow = false, has_fmax = false, has_fmin = false, has_inv = false,
       has_fabs = false, has_log_diff_exp = false, has_lmultiply = false,
       has_log1p_exp = false, has_call = false;
  for (const Op& op : g.ops) {
    if (op.opcode != OP_ISLAND) continue;
    const auto& p = *static_cast<const IslandProg*>(op.udata);
    for (const auto& I : p.code) {
      switch (I.code) {
        case Program::POW:
          has_pow = true;
          break;
        case Program::FMAX:
          has_fmax = true;
          break;
        case Program::FMIN:
          has_fmin = true;
          break;
        case Program::INV:
          has_inv = true;
          break;
        case Program::FABS:
          has_fabs = true;
          break;
        case Program::LOG_DIFF_EXP:
          has_log_diff_exp = true;
          break;
        case Program::LMULTIPLY:
          has_lmultiply = true;
          break;
        case Program::LOG1P_EXP:
          has_log1p_exp = true;
          break;
        case Program::CALL:
          has_call = true;
          break;
        default:
          break;
      }
    }
  }
  expect("native extras has POW", has_pow);
  expect("native extras has FMAX", has_fmax);
  expect("native extras has FMIN", has_fmin);
  expect("native extras has INV", has_inv);
  expect("native extras has FABS", has_fabs);
  expect("native extras has LOG_DIFF_EXP", has_log_diff_exp);
  expect("native extras has LMULTIPLY", has_lmultiply);
  expect("native extras has LOG1P_EXP", has_log1p_exp);
  expect("native extras no CALL", !has_call);

  const std::vector<double> got = run_grad(std::move(g), fills);
  expect("native extras sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("native extras v" + std::to_string(i), got[i], want[i]);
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

  // Both island engines: the generated adjoint reads the law off the
  // instruction, the var replay off the overload it calls.
  for (const bool replay : {false, true}) {
    const std::string what = tag + (replay ? " replay" : " island");
    Fills fills;
    std::vector<int> terms;
    Graph g = build_pow_zero(fills, terms, law);
    test_setenv("STANLI_ISLAND_ALWAYS", "1", 1);
    if (replay) test_setenv("STANLI_NO_NATIVE_ADJ", "1", 1);
    const int carved = carve_islands(g, fills, terms, {});
    test_unsetenv("STANLI_ISLAND_ALWAYS");
    test_unsetenv("STANLI_NO_NATIVE_ADJ");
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

    {
      const testutil::RunResult graph =
          testutil::run_one_op(OP_DIV, {{av}, {bv}}, {true, true});

      IslandProg p;
      p.n_regs = 3;
      p.code.push_back(
          Program::Instr{Program::DIV, 2, 0, 1, 0, kDivReplayGrouping});
      p.out_regs = {2};
      expect((tag + " scalar gen_adjoint").c_str(), gen_adjoint(p));

      std::vector<double> values(3);
      values[0] = av;
      values[1] = bv;
      run_program(p, values);
      expect_exact(tag + " scalar value", values[2], graph.value);

      std::vector<double> adjoints((size_t)p.adj.n_regs, 0.0);
      adjoints[(size_t)p.adj.adj_reg[2]] = 1.0;
      run_adjoint(p, p.adj, values.data(), adjoints.data());
      expect_exact(tag + " scalar da", adjoints[(size_t)p.adj.adj_reg[0]],
                   graph.grad[0]);
      expect_exact(tag + " scalar db", adjoints[(size_t)p.adj.adj_reg[1]],
                   graph.grad[1]);
    }

    {
      const testutil::RunResult graph =
          testutil::run_op_sum(OP_DIV, 2, {{av, av}, {bv, bv}}, {true, true});

      IslandProg p;
      p.n_regs = 6;
      Program::Instr I(Program::RANGE, 4, 0, 2, 0, 2);
      I.sub = static_cast<uint8_t>(Program::DIV);
      I.law = kDivSafeGrouping;
      p.code.push_back(I);
      p.out_regs = {4, 5};
      expect((tag + " ranged gen_adjoint").c_str(), gen_adjoint(p));

      std::vector<double> values(6);
      values[0] = values[1] = av;
      values[2] = values[3] = bv;
      run_program(p, values);
      expect_exact(tag + " ranged value 0", values[4], av / bv);
      expect_exact(tag + " ranged value 1", values[5], av / bv);

      std::vector<double> adjoints((size_t)p.adj.n_regs, 0.0);
      adjoints[(size_t)p.adj.adj_reg[4]] = 1.0;
      adjoints[(size_t)p.adj.adj_reg[5]] = 1.0;
      run_adjoint(p, p.adj, values.data(), adjoints.data());
      expect_exact(tag + " ranged da0", adjoints[(size_t)p.adj.adj_reg[0]],
                   graph.grad[0]);
      expect_exact(tag + " ranged da1", adjoints[(size_t)p.adj.adj_reg[1]],
                   graph.grad[1]);
      expect_exact(tag + " ranged db0", adjoints[(size_t)p.adj.adj_reg[2]],
                   graph.grad[2]);
      expect_exact(tag + " ranged db1", adjoints[(size_t)p.adj.adj_reg[3]],
                   graph.grad[3]);
    }
  }
}

// The full reviewer reproducer: an unrolled multiply chain feeding a vector
// division, at operand magnitudes that overflow b^2 under the old rule. The
// default carver picks this region up (checked below), and whether it does
// must not change the gradient.
static void test_div_range_model_matches_uncarved() {
  const std::string mir = slurp("tests/fixtures/div_range_extreme.mir");
  const std::vector<double> point = {1e200, 1e200, 1e200, 1e200, 11.0};

  test_setenv("STANLI_NO_ISLAND", "1", 1);
  CompiledModel off = compile_model(mir, DataMap());
  test_unsetenv("STANLI_NO_ISLAND");
  Executor off_ex(std::move(off.graph));
  off.bind(off_ex);
  expect("div range model params", off_ex.n_params() == (int64_t)point.size());
  std::copy(point.begin(), point.end(), off_ex.params_data());
  std::vector<double> off_grad(point.size());
  const double off_lp = off_ex.gradient(off_grad.data());

  CompiledModel on = compile_model(mir, DataMap());
  bool carved = false;
  for (const Op& op : on.graph.ops)
    if (op.opcode == OP_ISLAND) carved = true;
  expect("div range model carves by default", carved);
  Executor on_ex(std::move(on.graph));
  on.bind(on_ex);
  std::copy(point.begin(), point.end(), on_ex.params_data());
  std::vector<double> on_grad(point.size());
  const double on_lp = on_ex.gradient(on_grad.data());

  expect_exact("div range model lp", on_lp, off_lp);
  for (size_t i = 0; i < point.size(); ++i)
    expect_exact("div range model g" + std::to_string(i), on_grad[i],
                 off_grad[i]);
}

// fmax/fmin at ties, signed zeros and NaN, with data scalars broadcast.
// The graph kernel (scalar_binary.cpp) routes adjoints directly, and both
// island engines route them through extremum_rule or the var replay. All
// three must agree in every bit. Each op's variant is the activity that
// lowering would record, since the graph kernel reads activity from its
// adjoint slots and the island reads it from the law.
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
    for (const bool replay : {false, true}) {
      const std::string what = tag + (replay ? " replay" : " island");
      Fills fills;
      std::vector<int> terms;
      Graph g = build_extremum_edges(fills, terms, both_nan);
      test_setenv("STANLI_ISLAND_ALWAYS", "1", 1);
      if (replay) test_setenv("STANLI_NO_NATIVE_ADJ", "1", 1);
      const int carved = carve_islands(g, fills, terms, {});
      test_unsetenv("STANLI_ISLAND_ALWAYS");
      test_unsetenv("STANLI_NO_NATIVE_ADJ");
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

static void test_incoming_gradient_accumulation() {
  for (bool native : {false, true}) {
    auto p = std::make_shared<IslandProg>();
    p->n_regs = 5;
    p->ins = {{0, 1}};
    p->pool = {1e16, -1e16};
    p->code = {{Program::CONST, 1, 0},
               {Program::MUL, 2, 0, 1},
               {Program::CONST, 3, 1},
               {Program::MUL, 4, 0, 3}};
    p->out_regs = {2, 4};
    expect("incoming gradient adjoint generated", gen_adjoint(*p));
    p->native_adj = native;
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
        expect_exact("incoming gradient source order", gradient,
                     parameter.adj());
      }
    }
  }
}

static void test_incoming_gradient_aliases() {
  for (bool native : {false, true}) {
    for (bool shared_input : {false, true}) {
      auto p = std::make_shared<IslandProg>();
      p->n_regs = 3;
      p->ins = {{0, 1}};
      if (shared_input) {
        p->ins.push_back({1, 1});
        p->code = {{Program::MUL, 2, 0, 1}};
        p->out_regs = {2};
      } else {
        p->pool = {2};
        p->code = {{Program::CONST, 1, 0}, {Program::MUL, 0, 0, 1}};
        p->out_regs = {0};
      }
      expect("aliased input adjoint generated", gen_adjoint(*p));
      p->native_adj = native;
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
}

// A recurrence threaded through ops the register machine has no
// instruction for -- ATAN2, a unary from the generated list, a cdf, an
// integer-outcome lpmf. Each compiles as a CALL to the graph's own
// kernel, so one op the machine cannot say stops ending the run, and
// the derivative is the kernel's own backward. The reference is the
// same graph uncarved: a CALL runs the identical kernel, so the graph
// is the arbiter, not the var replay (which cannot execute a CALL and
// never meets one).
static void test_kernel_call_ops_carved(bool compact) {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  if (!compact) test_setenv("STANLI_NO_ISLAND_COMPACT", "1", 1);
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
  // INDEX compiles to an aliasable MOV before the first CALL. Compacting
  // that shared cell shifts the CALL's later ranges, so the assertions
  // below exercise mapped addressing rather than identity by accident.
  int acc = seed;
  for (int t = 0; t < 12; ++t) {
    // inv_logit keeps the recurrence in (0, 1), and tanh below goes negative.
    const int il = g.add_slot(1, false);
    g.add_op(OP_INV_LOGIT, {acc}, il);
    const int pw = g.add_slot(1, false);
    g.add_op(OP_ATAN2, {il, p1}, pw);  // out of vocabulary until CALL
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
  bool shifted_call_range = false;
  for (const Op& op : g.ops) {
    if (op.opcode != OP_ISLAND) continue;
    expect("call island dispatch variant", op.variant == kIslandCallVariant);
    const auto& p = *static_cast<const IslandProg*>(op.udata);
    for (const Program::Call& call : p.calls) {
      expect("call forward dispatch prebound", call.forward != nullptr);
      expect("call backward dispatch prebound", call.backward != nullptr);
      auto check_range = [&](int reg, int len) {
        if (len == 0) return;
        const int base = p.adj.adj_reg[(size_t)reg];
        expect("call compact base", base >= 0 && base + len <= p.adj.n_regs);
        for (int k = 1; k < len; ++k)
          expect("call compact contiguous",
                 p.adj.adj_reg[(size_t)(reg + k)] == base + k);
        if (base != reg) shifted_call_range = true;
      };
      for (int k = 0; k < call.n_in; ++k)
        check_range(call.in[k], call.in_len[k]);
      check_range(call.out, call.out_len);
    }
    const size_t call_instrs =
        std::count_if(p.code.begin(), p.code.end(),
                      [](const auto& I) { return I.code == Program::CALL; });
    expect("call reverse packet count", p.calls.size() == call_instrs);
    for (const Program::Call& call : p.calls)
      expect("call reverse packet prebound", call.backward != nullptr);
  }
  // With compaction on, the copies gen_adjoint used to share a cell for are
  // gone before it runs, so the mapping is an identity it never built.
  if (!compact) expect("call range actually compacted", shifted_call_range);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  expect("callops sizes", got.size() == want.size());
  expect("callops forward/reverse bitwise",
         got.size() == want.size() &&
             std::memcmp(got.data(), want.data(),
                         got.size() * sizeof(double)) == 0);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("callops v" + std::to_string(i), got[i], want[i]);
  if (!compact) test_unsetenv("STANLI_NO_ISLAND_COMPACT");
}

// More live-ins than Op::in holds: the carver packs the leading ones with a
// CONCAT2 chain, as necessity islands do, and the gradient matches the ops.
// The tanh chain is long enough that the island wins on the carver's cost
// estimate, which charges for the chain, so no switch has to force it.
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
// name.  It concatenates a leading group into one graph descriptor, while the
// program retains the original register ranges and offsets.  Exercise both
// backward implementations through that exact mapping: the CONCAT2 backward
// must then distribute the packed adjoints to the original parameters.
static Graph build_packed_live_ins(bool native) {
  Graph g;
  std::vector<int> params;
  for (int k = 0; k < 7; ++k) params.push_back(g.add_slot(1, true));
  const int packed = g.add_slot(2, false);
  g.add_op(OP_CONCAT2, {params[0], params[1]}, packed);

  auto p = std::make_shared<IslandProg>();
  p->n_regs = 13;
  p->ins.push_back(IslandProg::LiveIn{0, 1, 0, 0});
  p->ins.push_back(IslandProg::LiveIn{1, 1, 0, 1});
  for (int k = 2; k < 7; ++k)
    p->ins.push_back(IslandProg::LiveIn{k, 1, k - 1, 0});
  int acc = 0;
  for (int k = 1; k < 7; ++k) {
    const int dst = 6 + k;
    p->code.push_back(Program::Instr{Program::ADD, dst, acc, k});
    acc = dst;
  }
  p->out_regs = {acc};
  expect("packed live-ins adjoint generated", gen_adjoint(*p));
  p->native_adj = native;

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
  for (bool native : {false, true}) {
    const std::vector<double> got = run_grad(build_packed_live_ins(native), {});
    expect("packed live-ins result width", got.size() == 8);
    if (got.size() != 8) continue;
    expect_close(native ? "packed native value" : "packed replay value", got[0],
                 want_lp);
    for (int k = 0; k < 7; ++k)
      expect_close(native ? "packed native gradient" : "packed replay gradient",
                   got[(size_t)k + 1], 1.0);
  }
}

// Trim windows within a packed descriptor, preserving branches and a direct
// live-out. Both backwards must leave unused parameter cells at zero adjoint.
static void test_acyclic_constant_elision() {
  IslandProg original;
  original.n_regs = 6;
  original.ins = {{0, 1}, {1, 1}};
  original.pool = {std::numeric_limits<double>::quiet_NaN(), 1., 99.};
  original.code = {
      {Program::CONST, 2, 0},  {Program::CONST, 3, 1},  {Program::LT, 4, 0, 3},
      {Program::JZ, 7, 4},     {Program::MUL, 2, 1, 1}, {Program::JMP, 8},
      {Program::DIV, 2, 1, 0}, {Program::ADD, 2, 1, 1}, {Program::CONST, 5, 2}};
  original.out_regs = {2};
  for (bool optimized : {false, true}) {
    for (bool native : {false, true}) {
      auto p = std::make_shared<IslandProg>(original);
      if (optimized) {
        expect("CFG removes unused and overwritten constants",
               elide_acyclic_program_constants(*p));
        expect("CFG removes only three dead instructions", p->code.size() == 6);
        compact_island(*p);
      }
      expect("CFG adjoint generation", gen_adjoint(*p));
      p->native_adj = native;
      Graph g;
      const int condition = g.add_slot(1, true), x = g.add_slot(1, true);
      const int out = g.add_slot(1, false);
      const int op = g.add_op(OP_ISLAND, {condition, x}, out);
      g.ops[op].udata = p.get();
      g.udata_pool.push_back(p);
      g.result_slot = out;
      Executor ex(std::move(g));
      for (double control : {0., 2., -1.}) {
        ex.params_data()[0] = control;
        ex.params_data()[1] = -0.75;
        double gradient[2];
        expect_exact("CFG selected value", ex.gradient(gradient),
                     control < 1 ? 0.5625 : -1.5);
        expect_exact("CFG comparison has no gradient", gradient[0], 0.);
        expect_exact("CFG selected derivative", gradient[1],
                     control < 1 ? -1.5 : 2.);
      }
    }
  }
  Program partial = original;
  partial.code[7] = {Program::ADD, 2, 1, 2};
  elide_acyclic_program_constants(partial);
  expect("CFG keeps initializer read by either branch",
         partial.code.front().code == Program::CONST &&
             partial.code.front().dst == 2);
  Program loop = original;
  loop.code[5].dst = 2;
  expect("CFG declines back edges", !elide_acyclic_program_constants(loop));
  Program arithmetic = original;
  arithmetic.code.insert(arithmetic.code.end(), {Program::DIV, 5, 1, 0});
  elide_acyclic_program_constants(arithmetic);
  expect("CFG preserves unused arithmetic and its exceptional pullback",
         arithmetic.code.back().code == Program::DIV);
}

static void test_input_windows() {
  {
    Program p;
    p.n_regs = 12;
    p.code = {{Program::DOT, 11, 1, 6, 0, 3}};
    p.out_regs = {11};
    const std::vector<std::pair<int, int>> inputs{{0, 6}, {6, 5}, {12, 0}};
    expect("window keeps full operand ranges",
           used_program_inputs(p, inputs) ==
               std::vector<std::pair<int, int>>{{1, 3}, {6, 3}, {12, 0}});
    Program::Call call;
    call.n_in = 2;
    call.in[0] = 2;
    call.in_len[0] = 4;
    call.in[1] = 7;
    call.in_len[1] = 2;
    call.out = 11;
    call.out_len = 1;
    p.calls = {call};
    p.code = {{Program::CALL, 0, 0}};
    expect("window keeps CALL operand ranges",
           used_program_inputs(p, inputs) ==
               std::vector<std::pair<int, int>>{{2, 4}, {7, 2}, {12, 0}});
  }
  for (bool compact : {false, true}) {
    for (bool native : {false, true}) {
      Graph g;
      const int values = g.add_slot(24, true);
      const int control = g.add_slot(1, true);
      auto p = std::make_shared<IslandProg>();
      p->n_regs = 20;
      p->ins = {{0, 8, 0, 2}, {8, 8, 0, 12}, {16, 1, 1, 0}};
      p->pool = {0.};
      p->code = {{Program::CONST, 17, 0}, {Program::LT, 18, 16, 17},
                 {Program::JZ, 5, 18},    {Program::MUL, 19, 3, 10},
                 {Program::JMP, 6},       {Program::ADD, 19, 5, 12}};
      p->out_regs = {19, 7};
      const std::vector<std::pair<int, int>> ranges{{0, 8}, {8, 8}, {16, 1}};
      const auto used = used_program_inputs(*p, ranges);
      expect(
          "window bounds include both branches and direct output",
          used == std::vector<std::pair<int, int>>{{3, 5}, {10, 3}, {16, 1}});
      for (size_t k = 0; k < p->ins.size(); ++k) {
        p->ins[k].offset += used[k].first - p->ins[k].reg;
        p->ins[k].reg = used[k].first;
        p->ins[k].len = used[k].second;
      }
      if (compact) {
        compact_island(*p);
        expect("input windows release unused register storage", p->n_regs < 20);
      }
      expect("window adjoint generated", gen_adjoint(*p));
      p->native_adj = native;
      const int out = g.add_slot(2, false);
      const int op = g.add_op(OP_ISLAND, {values, control}, out);
      g.ops[op].udata = p.get();
      g.udata_pool.push_back(p);
      const int sum = g.add_slot(1, false);
      g.add_op(OP_SUM_VEC, {out}, sum);
      g.result_slot = sum;
      Executor ex(std::move(g));
      for (double sign : {-1., 1., -1.}) {
        for (int i = 0; i < 24; ++i) ex.params_data()[i] = .25 * (i + 1);
        ex.params_data()[24] = sign;
        std::vector<double> gradient(25), want(25, 0.);
        const auto* x = ex.params_data();
        const double expected = (sign < 0 ? x[5] * x[14] : x[7] + x[16]) + x[9];
        want[9] = 1.;
        if (sign < 0) {
          want[5] = x[14];
          want[14] = x[5];
        } else {
          want[7] = want[16] = 1.;
        }
        expect_exact("window value", ex.gradient(gradient.data()), expected);
        for (int i = 0; i < 25; ++i)
          expect_exact("window gradient", gradient[i], want[i]);
      }
      Program unmodelled = *p;
      unmodelled.code.push_back({Program::DYN_SET, 19, 0, 16, 0, 8});
      expect("window refuses unmodelled spans",
             used_program_inputs(unmodelled, ranges) == ranges);
    }
  }
}

// A slot PRODUCED BEFORE the region, then read and updated in place inside
// it, and read again after: it is a live-in and a live-out at once. If the
// island's extraction wrote that same slot, its adjoint buffer would hold
// two different quantities at once -- the extraction's backward leaves
// d(lp)/d(slot-after-region) there, and the island's backward then adds
// d(lp)/d(slot-before-region) on top. The producer's backward, which runs
// later in the reverse sweep, would read the sum and double-count. The
// extraction gets a fresh slot instead, so this checks the gradient with
// respect to the producer's own parameter.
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
  expect("liveinout carved==1", carved == 1);
  expect("liveinout vec is live-in",
         g.ops[1].opcode == OP_ISLAND && g.ops[1].n_in >= 1);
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

static void test_inplace_slices_carved() {
  std::vector<int> ref_terms;
  Graph ref = build_slice_island(36, 40, ref_terms);
  const std::vector<double> want = run_grad(std::move(ref), {});

  std::vector<int> terms;
  Graph g = build_slice_island(36, 40, terms);
  Fills fills;
  expect("slice inplace island carved",
         carve_islands(g, fills, terms, {}) == 1);
  const std::vector<double> got = run_grad(std::move(g), {});
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("slice island v" + std::to_string(i), got[i], want[i]);
}

// In-place slice cost is the RHS window, not the wide aliased output. If it
// were charged as a full-vector copy, this register-heavy region would look
// profitable and the carver would build a 4K-register island for tiny writes.
static void test_inplace_slice_cost_refuses_wide_state() {
  std::vector<int> terms;
  Graph g = build_slice_island(36, 4096, terms);
  Fills fills;
  const size_t before = g.ops.size();
  expect("wide inplace slices not carved",
         carve_islands(g, fills, terms, {}) == 0);
  expect("wide inplace slice graph unchanged", g.ops.size() == before);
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
    for (const AdjInstr& I : static_cast<const IslandProg*>(op.udata)->adj.code)
      if (I.code == Program::DENSITY) masks.push_back(I.mask);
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

// A distribution function in a carved island runs as a call to the graph's
// kernel, evaluated once, not as a density instruction whose adjoint would
// evaluate it a second time. The densities beside it stay instructions.
static void test_distribution_function_is_a_call() {
  HmmGraph h = build_hmm(8, 2, true);
  Graph ref = h.g;
  const std::vector<double> want = run_grad(std::move(ref), h.fills);
  expect("cdf: carved", carve_islands(h.g, h.fills, h.terms, {}) == 1);
  int calls = 0, cdf_calls = 0, densities = 0;
  for (const Op& op : h.g.ops) {
    if (op.opcode != OP_ISLAND) continue;
    const auto* prog = static_cast<const IslandProg*>(op.udata);
    for (const auto& I : prog->code) densities += I.code == Program::DENSITY;
    for (const auto& call : prog->calls) {
      ++calls;
      cdf_calls += call.opcode == OP_NORMAL_LCDF;
    }
  }
  expect_eq("cdf: one call per distribution function", cdf_calls, 16);
  expect_eq("cdf: no other calls", calls, 16);
  expect_eq("cdf: the densities stay instructions", densities, 16);
  const std::vector<double> got = run_grad(std::move(h.g), h.fills);
  expect("cdf: sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("cdf island v" + std::to_string(i), got[i], want[i]);
}

// STANLI_NO_DENSITY_MASK restores the all-active binding. ab_corpus.py's A
// side is built out of switches like this one.
static void test_density_mask_env_disable() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  test_setenv("STANLI_NO_DENSITY_MASK", "1", 1);
  HmmGraph h = build_hmm(8);
  const std::vector<uint8_t> masks = hmm_density_masks(h.g, h.fills, h.terms);
  test_unsetenv("STANLI_NO_DENSITY_MASK");
  expect_eq("mask off: densities differentiated", (int)masks.size(), 16);
  int masked = 0;
  for (uint8_t m : masks)
    if (m != 0xf) ++masked;
  expect_eq("mask off: nothing dropped", masked, 0);
}

// The masks remove partials the executor discards, so lp and every gradient
// must come out to the bit -- not close, identical.
static void test_density_mask_gradient_identical() {
  HmmGraph on = build_hmm(8);
  expect("mask: carved", carve_islands(on.g, on.fills, on.terms, {}) == 1);
  const std::vector<double> got = run_grad(std::move(on.g), on.fills);
  test_setenv("STANLI_NO_DENSITY_MASK", "1", 1);
  HmmGraph off = build_hmm(8);
  expect("mask off: carved",
         carve_islands(off.g, off.fills, off.terms, {}) == 1);
  const std::vector<double> want = run_grad(std::move(off.g), off.fills);
  test_unsetenv("STANLI_NO_DENSITY_MASK");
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
  size_t adjoint = 0;
  // Each island's forward opcodes, without the moves gen_adjoint adds to
  // save a primal that a backward reads.
  std::vector<std::vector<int>> forward;
};
static LiveInCensus live_in_census(const CompiledModel& cm) {
  LiveInCensus c;
  for (const Op& op : cm.graph.ops) {
    if (op.opcode != OP_ISLAND) continue;
    const auto& p = *static_cast<const IslandProg*>(op.udata);
    ++c.islands;
    c.native += p.native_adj;
    c.adjoint += p.adj.code.size();
    std::map<int, std::pair<bool, bool>> by_input;  // any active, any data
    for (size_t k = 0; k < p.ins.size(); ++k) {
      ++c.live_ins;
      c.inactive += !p.ins[k].active;
      auto& seen = by_input[p.ins[k].input >= 0 ? p.ins[k].input : (int)k];
      (p.ins[k].active ? seen.first : seen.second) = true;
    }
    for (const auto& [input, seen] : by_input)
      c.packed_mixed += seen.first && seen.second;
    std::vector<int> codes;
    for (const auto& I : p.code)
      if (I.code != Program::MOV && I.code != Program::MOVR)
        codes.push_back((int)I.code);
    c.forward.push_back(std::move(codes));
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

// Guard chains (lower_stmt.cpp, lower_guard_chain). A merged island must
// give the same values, gradients and rejects as the separate islands that
// STANLI_NO_ISLAND_MERGE keeps, bit for bit, and the refused chains must
// lower exactly as they did before the merge existed.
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
static bool same_guard_runs(const GuardRun& x, const GuardRun& y) {
  return x.rejects == y.rejects && x.values.size() == y.values.size() &&
         std::memcmp(x.values.data(), y.values.data(),
                     x.values.size() * sizeof(double)) == 0;
}
static int count_opcode(const Graph& g, int opcode) {
  return (int)std::count_if(g.ops.begin(), g.ops.end(),
                            [&](const Op& op) { return op.opcode == opcode; });
}
static CompiledModel compile_with(const char* name, const std::string& mir,
                                  const DataMap& data) {
  test_setenv(name, "1", 1);
  CompiledModel cm = compile_model(mir, data);
  test_unsetenv(name);
  return cm;
}

// island_guard_chain.stan in Stan Math's var arithmetic, as CmdStan would
// evaluate it.
static double guard_chain_reference(const DataMap& d, const double* x,
                                    double* grad) {
  using stan::math::var;
  stan::math::nested_rev_autodiff nested;
  const auto& r = d.at("y").r;
  const Eigen::VectorXd y =
      Eigen::Map<const Eigen::VectorXd>(r.data(), (Eigen::Index)r.size());
  const double c = d.at("c").r[0];
  const int N = (int)r.size();
  var a = x[0], b = x[1];
  if (b <= 0 || stan::math::log1p(9 - b) < -3)
    throw std::domain_error("b out of range");
  if (a < -10 || a > 10) throw std::domain_error("a out of range");
  var lp = 0;
  if (a > 0) {
    if (a > 9.5) throw std::domain_error("edge");
    lp += c *
          (stan::math::sum(stan::math::log1p(stan::math::multiply(y, a / b))) -
           N * stan::math::log(b));
  } else {
    lp += c * (-stan::math::sum(y) / b * a);
  }
  lp.grad();
  grad[0] = a.adj();
  grad[1] = b.adj();
  return lp.val();
}

// The guards are close to firing at the third, fourth and fifth points. At
// the last one, the derivative for b overflows: the native adjoint gives
// -1.2e301 where the var replay gives -inf. The build before the merge
// (f6df3de1) gives the same two values; the cause is not investigated here.
// That point is compared only against the separate islands.
static const std::vector<std::vector<double>> kGuardChainPoints = {
    {0.5, 1.0},  {-0.3, 2.0},   {9.4, 9.9},
    {3.0, 9.95}, {-9.99, 0.01}, {9.49, 1e-300}};
static const size_t kGuardChainReplayPoints = 5;

static void test_guard_chain_merge() {
  const std::string mir = slurp("tests/fixtures/island_guard_chain.mir");
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/island_guard_chain.json"));
  CompiledModel cm = compile_model(mir, data);
  expect_eq("guard chain: one island", count_opcode(cm.graph, OP_ISLAND), 1);
  for (const Op& op : cm.graph.ops)
    if (op.opcode == OP_ISLAND)
      expect("guard chain: native adjoint",
             static_cast<const IslandProg*>(op.udata)->native_adj);
  const GuardRun run = run_guard_points(cm, kGuardChainPoints);
  expect("guard chain: the extreme point runs", run.rejects.back().empty());
  size_t at = 0;
  for (size_t i = 0; i < kGuardChainReplayPoints; ++i) {
    const std::string tag = "guard chain point " + std::to_string(i);
    expect(tag + " runs", run.rejects[i].empty());
    if (!run.rejects[i].empty()) return;
    double g[2];
    const double lp =
        guard_chain_reference(data, kGuardChainPoints[i].data(), g);
    expect_close(tag + " lp", run.values[at++], lp);
    expect_close(tag + " grad a", run.values[at++], g[0]);
    expect_close(tag + " grad b", run.values[at++], g[1]);
  }

  if (!debug_switches_available()) return;
  for (const char* off : {"STANLI_NO_ISLAND_MERGE", "STANLI_NO_NATIVE_ADJ"}) {
    CompiledModel base = compile_with(off, mir, data);
    if (std::string(off) == "STANLI_NO_ISLAND_MERGE")
      expect_eq("guard chain separate: three islands",
                count_opcode(base.graph, OP_ISLAND), 3);
    const bool all = std::string(off) == "STANLI_NO_ISLAND_MERGE";
    const std::vector<std::vector<double>> pts(
        kGuardChainPoints.begin(),
        kGuardChainPoints.begin() +
            (all ? kGuardChainPoints.size() : kGuardChainReplayPoints));
    expect(std::string("guard chain: bitwise against ") + off,
           same_guard_runs(run_guard_points(base, pts),
                           run_guard_points(cm, pts)));
  }
}

// Each guard rejects in its own place, and the merged island keeps the
// first failing statement's exception: its type and its text.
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
  if (!debug_switches_available()) return;
  const GuardRun base =
      run_guard_points(compile_with("STANLI_NO_ISLAND_MERGE", mir, data), pts);
  expect("guard chain rejects: same as separate islands",
         same_guard_runs(base, run));
}

// c = 0.0 and c = -0.0 make every target term a signed zero.
static void test_guard_chain_zero_seed() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const std::string mir = slurp("tests/fixtures/island_guard_chain.mir");
  for (double c : {0.0, -0.0}) {
    DataMap data =
        DataMap::from_json(slurp("tests/fixtures/island_guard_chain.json"));
    data.set_real("c", c);
    const GuardRun run =
        run_guard_points(compile_model(mir, data), kGuardChainPoints);
    const GuardRun base = run_guard_points(
        compile_with("STANLI_NO_ISLAND_MERGE", mir, data), kGuardChainPoints);
    expect(std::string("guard chain zero seed ") +
               (std::signbit(c) ? "-0.0" : "0.0"),
           same_guard_runs(base, run));
  }
}

// Every case in island_guard_chain_refusals.stan keeps its islands: the
// graph, the write_array graph and the gradient match the build without
// the merge. Two of the cases reach the merged lowering and say why they
// were refused; test_guard_chain_copies covers a refusal by the adjoint
// check.
static void test_guard_chain_refusals() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const std::string mir =
      slurp("tests/fixtures/island_guard_chain_refusals.mir");
  const DataMap data = DataMap::from_json(
      slurp("tests/fixtures/island_guard_chain_refusals.json"));
  std::optional<CompiledModel> cm;
  const auto lines =
      capture_island_debug([&] { cm.emplace(compile_model(mir, data)); });
  CompiledModel base = compile_with("STANLI_NO_ISLAND_MERGE", mir, data);
  std::string got, want;
  print_graph(got, cm->graph);
  print_graph(want, base.graph);
  expect("guard refusals: same graph", got == want);
  expect("guard refusals: write_array lowered",
         cm->write_array.has_value() && base.write_array.has_value());
  if (cm->write_array && base.write_array) {
    got.clear();
    want.clear();
    print_graph(got, cm->write_array->graph);
    print_graph(want, base.write_array->graph);
    expect("guard refusals: same write_array graph", got == want);
  }
  for (const char* why : {"two names on one slot", "more than six inputs"}) {
    bool seen = false;
    for (const std::string& l : lines)
      seen |= l.find("kept separate") != std::string::npos &&
              l.find(why) != std::string::npos;
    expect(std::string("guard refusals: diagnostic ") + why, seen);
  }
  const std::vector<std::vector<double>> pts = {{0.5, 1.5, 0.1, -0.2, 0.3},
                                                {-0.3, 2.0, 0.0, 1.0, -1.0},
                                                {2.0, 0.5, 0.5, 0.5, 0.5},
                                                {9.7, 1.0, 0.0, 0.0, 0.0},
                                                {0.5, -1.0, 0.0, 0.0, 0.0}};
  expect(
      "guard refusals: same gradients and rejects",
      same_guard_runs(run_guard_points(base, pts), run_guard_points(*cm, pts)));
}

// island_guard_chain_copies.stan: the guards hold a max() and rejects, and
// the last statement, alone, gets copy propagation. The merged lowering
// propagates copies across the guards' opcodes too, so the chain merges and
// gives the separate islands' values, gradients and rejects bit for bit,
// with c = 0.0 and c = -0.0. Without that (STANLI_NO_GUARD_CHAIN_COPY_PROP)
// the check refuses the chain and the graph is the separate one.
static const std::vector<std::vector<double>> kGuardCopyPoints = {
    {0.5, 1.5, 0.1, -0.2, 0.3},    // a > 0: c * sum(w)
    {-0.5, 2.0, 0.0, 1.0, -1.0},   // a <= 0: c * (b - a)
    {-5.0, 0.1, 0.0, 0.0, 0.0},    // both guards fire: the first one wins
    {-5.0, 100.0, 0.0, 0.0, 0.0},  // only the second guard fires
    {-0.5, -1.0, 0.0, 0.0, 0.0}};  // max(...) / b < 0: no reject
static void test_guard_chain_copies() {
  const std::string mir = slurp("tests/fixtures/island_guard_chain_copies.mir");
  for (double c : {1.0, 0.0, -0.0}) {
    DataMap data = DataMap::from_json(
        slurp("tests/fixtures/island_guard_chain_copies.json"));
    data.set_real("c", c);
    const std::string tag =
        std::string("guard copies c=") +
        (c == 0 && std::signbit(c) ? "-0.0" : std::to_string(c));
    std::optional<CompiledModel> cm;
    const auto lines =
        capture_island_debug([&] { cm.emplace(compile_model(mir, data)); });
    const GuardRun run = run_guard_points(*cm, kGuardCopyPoints);
    expect(tag + ": first guard's reject wins: " + run.rejects[2],
           run.rejects[2].find("max too far; found a, b = -50.1") !=
               std::string::npos);
    expect(tag + ": second guard's reject: " + run.rejects[3],
           run.rejects[3].find("a too low; found a = -5") != std::string::npos);
    expect(tag + ": other points run", run.rejects[0].empty() &&
                                           run.rejects[1].empty() &&
                                           run.rejects[4].empty());
    // values: lp and five gradients per point that ran; point 0 first. At
    // c = -0.0 the gradient of w is +0.0, as in Stan Math, where an adjoint
    // starts at 0.0 and 0.0 + -0.0 is +0.0. So a sign inside the island
    // does not reach the gradient; the merge's adjoint check, which matches
    // the separate statements instruction for instruction, covers it.
    expect(tag + ": three points ran", run.values.size() == 18);
    if (c == 0 && run.values.size() == 18)
      for (int k = 3; k < 6; ++k)
        expect(
            tag + ": w gradient is +0.0",
            run.values[(size_t)k] == 0 && !std::signbit(run.values[(size_t)k]));
    if (!debug_switches_available()) continue;
    for (const std::string& l : lines)
      expect(tag + ": merged, not " + l,
             l.find("kept separate") == std::string::npos);
    const CompiledModel base =
        compile_with("STANLI_NO_ISLAND_MERGE", mir, data);
    expect(tag + ": fewer islands", count_opcode(cm->graph, OP_ISLAND) <
                                        count_opcode(base.graph, OP_ISLAND));
    expect(tag + ": bitwise against separate islands",
           same_guard_runs(run_guard_points(base, kGuardCopyPoints), run));
    std::optional<CompiledModel> refused;
    test_setenv("STANLI_NO_GUARD_CHAIN_COPY_PROP", "1", 1);
    const auto refusal = capture_island_debug(
        [&] { refused.emplace(compile_model(mir, data)); });
    test_unsetenv("STANLI_NO_GUARD_CHAIN_COPY_PROP");
    bool seen = false;
    for (const std::string& l : refusal)
      seen |= l.find("kept separate: adjoint of statement 3 differs") !=
              std::string::npos;
    expect(tag + ": without the propagation the check refuses", seen);
    std::string got, want;
    print_graph(got, refused->graph);
    print_graph(want, base.graph);
    expect(tag + ": refused chain lowers as separate islands", got == want);
    expect(tag + ": refused chain gives the same results",
           same_guard_runs(run_guard_points(*refused, kGuardCopyPoints), run));
  }
}

// A merged chain ahead of a loop of densities that the partition fuses:
// every op outside the islands stays as it was.
static void test_guard_chain_then_lanes() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const std::string mir = slurp("tests/fixtures/island_guard_chain_lanes.mir");
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/island_guard_chain_lanes.json"));
  CompiledModel cm = compile_model(mir, data);
  CompiledModel base = compile_with("STANLI_NO_ISLAND_MERGE", mir, data);
  expect("guard lanes: fewer islands", count_opcode(cm.graph, OP_ISLAND) <
                                           count_opcode(base.graph, OP_ISLAND));
  std::vector<int> ops, base_ops;
  for (const Op& op : cm.graph.ops)
    if (op.opcode != OP_ISLAND) ops.push_back(op.opcode);
  for (const Op& op : base.graph.ops)
    if (op.opcode != OP_ISLAND) base_ops.push_back(op.opcode);
  expect("guard lanes: same ops outside the islands", ops == base_ops);
  const std::vector<std::vector<double>> pts = {
      {0.5, 0.5}, {-0.3, 0.2}, {9.7, 1.0}, {20.0, 1.0}, {3.0, 1e-3}};
  expect(
      "guard lanes: same gradients and rejects",
      same_guard_runs(run_guard_points(base, pts), run_guard_points(cm, pts)));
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
  // Also select the register-loop representation to compare workspace reuse
  // against fresh buffers while keeping its arithmetic grouping unchanged.
  test_setenv("STANLI_STRUCTURED_LOOPS", "0", 1);
  CompiledModel replay_region = compile_model(
      slurp("tests/fixtures/while_lpmf_region.mir"), observations());
  test_unsetenv("STANLI_STRUCTURED_LOOPS");
  int proved = 0;
  for (const Op& op : replay_region.graph.ops) {
    if (op.opcode != OP_ISLAND) continue;
    const auto& p = *static_cast<const IslandProg*>(op.udata);
    if (!p.native_adj) {
      expect("lowered loop caches initialization proof",
             p.replay_initialized.has_value() && *p.replay_initialized);
      ++proved;
    }
  }
  expect("while fixture exercises proved replay", proved > 0);
  Executor region_ex(std::move(region.graph));
  region.bind(region_ex);
  Executor replay_ex(std::move(replay_region.graph));
  replay_region.bind(replay_ex);
  test_setenv("STANLI_NO_REPLAY_REUSE", "1", 1);
  Executor fresh(replay_ex);
  test_unsetenv("STANLI_NO_REPLAY_REUSE");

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
    replay_ex.params_data()[0] = eta;
    fresh.params_data()[0] = eta;
    double fresh_grad, replay_grad;
    const double replay_lp = replay_ex.gradient(&replay_grad);
    expect_exact(tag + " reuse off value", fresh.gradient(&fresh_grad),
                 replay_lp);
    expect_exact(tag + " reuse off gradient", fresh_grad, replay_grad);
    const double flat_lp = flat_ex.gradient(&flat_grad);
    expect_exact(tag + " lp", region_lp, flat_lp);
    expect_exact(tag + " grad", region_grad, flat_grad);
  }
}

// Exercise both island buffer paths on short-lived workers, sharing graph
// payloads while each executor owns its scratch and each replay owns its vars.
static void test_worker_lifetimes() {
  for (bool native : {false, true}) {
    const Graph graph = build_packed_live_ins(native);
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

// A reentrant CALL evaluates another replayed island before the outer program
// reads its earlier registers. A thread-local cache must transfer ownership,
// not let the nested evaluation resize or overwrite an active register file.
static Graph replay_scalar_graph(const std::shared_ptr<IslandProg>& p) {
  Graph g;
  const int input = g.add_slot(1, true), out = g.add_slot(1, false);
  const int op = g.add_op(OP_ISLAND, {input}, out);
  g.ops[op].udata = p.get();
  g.udata_pool.push_back(p);
  g.result_slot = out;
  return g;
}

static void test_dead_constants_in_loops() {
  auto before = std::make_shared<IslandProg>();
  before->n_regs = 5;
  before->ins = {{0, 1}};
  before->out_regs = {3};
  before->pool = {0., 1., std::numeric_limits<double>::quiet_NaN()};
  before->code = {{Program::CONST, 1, 0},  {Program::CONST, 2, 1},
                  {Program::CONST, 3, 2},  {Program::SQUARE, 3, 0},
                  {Program::ADD, 1, 1, 2}, {Program::LT, 4, 1, 0},
                  {Program::JZ, 8, 4},     {Program::JMP, 2}};
  auto after = std::make_shared<IslandProg>(*before);
  expect("dead constant removed inside loop",
         elide_program_dead_constants(*after));
  expect_eq("one dead constant", (int)after->code.size(),
            (int)before->code.size() - 1);
  expect_eq("backedge lands on replacement", after->code.back().dst, 2);
  expect_eq("exit remaps to new end", after->code[5].dst, 7);
  Executor a(replay_scalar_graph(before)), b(replay_scalar_graph(after));
  for (double x : {0., 1., 5., 2., -1.}) {
    a.params_data()[0] = b.params_data()[0] = x;
    double ga, gb;
    expect_exact("dead constant loop value", b.gradient(&gb), a.gradient(&ga));
    expect_exact("dead constant loop gradient", gb, ga);
  }
  for (auto barrier : {Program::Instr{Program::ADD, 4, 3, 0},
                       Program::Instr{Program::JZ, 3, 0},
                       Program::Instr{Program::DYN_INDEX, 4, 3, 2, 0, 1}}) {
    Program p;
    p.n_regs = 5;
    p.pool = {7.};
    p.code = {{Program::CONST, 3, 0}, barrier, {Program::SQUARE, 3, 0}};
    p.out_regs = {3};
    expect("read or control flow retains constant",
           !elide_program_dead_constants(p));
  }
  // A CALL's scratch is not a var-register write. Treating it as one could
  // erase a value the replay still reads after that call.
  Program p;
  p.n_regs = 5;
  p.pool = {7.};
  Program::Call call;
  call.out = 2;
  call.out_len = 1;
  call.scratch = 3;
  call.scratch_len = 1;
  p.calls = {call};
  p.code = {
      {Program::CONST, 3, 0}, {Program::CALL, 0, 0}, {Program::ADD, 4, 3, 2}};
  p.out_regs = {4};
  expect("CALL scratch does not kill replay value",
         !elide_program_dead_constants(p));
  p.calls.clear();
  p.pool = {7., 9.};
  p.code = {{Program::JZ, 2, 0},
            {Program::CONST, 1, 0},
            {Program::CONST, 2, 0},
            {Program::CONST, 1, 1},
            {Program::MOV, 3, 1}};
  p.out_regs = {3};
  expect("incoming label between dead constant and kill is safe",
         elide_program_dead_constants(p));
  expect_eq("incoming label remapped", p.code[0].dst, 1);
  for (double take : {0., 1.}) {
    double registers[5] = {take};
    run_program(p, registers);
    expect_exact("incoming label keeps value", registers[3], 9.);
  }
}

static void test_replay_initialization_proof() {
  Program p;
  p.n_regs = 4;
  p.pool = {7.};
  p.out_regs = {2};
  p.code = {{Program::JZ, 3, 0},
            {Program::CONST, 1, 0},
            {Program::JMP, 4},
            {Program::MOV, 1, 0},
            {Program::ADD, 2, 1, 0}};
  expect("both arms initialize read", program_initializes_reads(p, {{0, 1}}));
  p.code[3] = {Program::CONST, 3, 0};
  expect("one uninitialized arm refuses reuse",
         !program_initializes_reads(p, {{0, 1}}));
  expect("seed covers untaken initializer",
         program_initializes_reads(p, {{0, 2}}));
  auto island = std::make_shared<IslandProg>();
  static_cast<Program&>(*island) = p;
  island->ins = {{0, 1}};
  const Graph graph = replay_scalar_graph(island);
  Executor initialize_kernels(graph);
  const auto factory = kernel(OP_ISLAND).make_state;
  expect("island has workspace factory", factory != nullptr);
  std::unique_ptr<KernelState> refused(
      factory(graph.ops[0], graph.slots.data()));
  expect("failed proof selects fresh-buffer fallback", !refused);
  initialize_kernels.params_data()[0] = 2.;
  double fallback_grad;
  expect_exact("refused program executes valid branch with fresh buffer",
               initialize_kernels.gradient(&fallback_grad), 9.);
  auto safe = std::make_shared<IslandProg>(*island);
  safe->code[3] = {Program::MOV, 1, 0};
  const Graph safe_graph = replay_scalar_graph(safe);
  std::unique_ptr<KernelState> accepted(
      factory(safe_graph.ops[0], safe_graph.slots.data()));
  expect("proved initialization enables reuse", !!accepted);
  Executor safe_executor(safe_graph);
  safe_executor.params_data()[0] = 2.;
  double safe_grad;
  expect_exact("accepted program matches fallback branch",
               safe_executor.gradient(&safe_grad), 9.);
  expect_exact("fallback gradient matches accepted", fallback_grad, safe_grad);
  p.code = {{Program::ADD, 1, 1, 0}, {Program::JMP, 0}};
  p.out_regs.clear();
  expect("backedge does not initialize first iteration",
         !program_initializes_reads(p, {{0, 1}}));
  p.code = {{Program::CONST, 1, 0}, {Program::ADD, 1, 1, 0}, {Program::JMP, 1}};
  expect("loop carry initialized before loop",
         program_initializes_reads(p, {{0, 1}}));
  p.code = {{Program::CONST, 1, 0}, {Program::DYN_INDEX, 3, 1, 0, 0, 2}};
  p.out_regs = {3};
  expect("dynamic read needs entire possible window",
         !program_initializes_reads(p, {{0, 1}}));
  Program::Call call;
  call.out = 1;
  call.out_len = 1;
  call.scratch = 2;
  call.scratch_len = 1;
  p.calls = {call};
  p.code = {{Program::CALL, 0, 0}, {Program::ADD, 3, 1, 2}};
  expect("private CALL scratch cannot prove initialization",
         !program_initializes_reads(p, {{0, 1}}));
}

static void test_replay_workspace_lifetimes() {
  struct Reentrant {
    Executor inner;
    int calls = 0;
    int throw_on = 0;
    explicit Reentrant(Graph graph) : inner(std::move(graph)) {}
  };
  for (int width : {2, 20000, 3}) {
    auto inner = std::make_shared<IslandProg>();
    inner->n_regs = width;
    inner->ins = {{0, 1}};
    inner->out_regs = {width - 1};
    inner->code = {{Program::SQUARE, width - 1, 0}};
    auto state = std::make_shared<Reentrant>(replay_scalar_graph(inner));
    auto outer = std::make_shared<IslandProg>();
    outer->n_regs = 4;
    outer->ins = {{0, 1}};
    outer->out_regs = {3};
    outer->code = {{Program::SQUARE, 1, 0},
                   {Program::CALL, 0, 0},
                   {Program::ADD, 3, 1, 2}};
    Program::Call call;
    call.n_in = 1;
    call.in[0] = 0;
    call.in_len[0] = 1;
    call.out = 2;
    call.out_len = 1;
    call.udata_owner = state;
    call.forward = [](KernelCtx& ctx) {
      auto& state = *static_cast<Reentrant*>(const_cast<void*>(ctx.udata));
      state.inner.params_data()[0] = ctx.in[0].data[0];
      double grad;
      ctx.out.data[0] = state.inner.gradient(&grad);
      if (++state.calls == state.throw_on)
        throw std::runtime_error("reentrant replay test");
    };
    call.backward = [](KernelCtx& ctx) {
      ctx.in_adj[0].data[0] += 2. * ctx.in[0].data[0] * ctx.out_adj_vec.data[0];
    };
    outer->calls = {call};
    Executor ex(replay_scalar_graph(outer));
    ex.params_data()[0] = 3.;
    double initial_grad;
    expect_exact("populate workspace before copy", ex.gradient(&initial_grad),
                 18.);
    Executor copy(ex);
    for (Executor* current : {&ex, &copy}) {
      for (double x : {0., 2., -3., 1.}) {
        current->params_data()[0] = x;
        double grad;
        expect_exact("reentrant replay value", current->gradient(&grad),
                     2. * x * x);
        expect_exact("reentrant replay gradient", grad, 4. * x);
      }
      // The second CALL is in the outer var replay, after it has acquired its
      // workspace. Throw there, then recover and evaluate the same executor.
      state->throw_on = state->calls + 2;
      double grad;
      bool threw = false;
      try {
        (void)current->gradient(&grad);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      expect("replay throws after acquiring workspace", threw);
      state->throw_on = 0;
      expect_exact("replay workspace recovers after throw",
                   current->gradient(&grad), 2.);
      expect_exact("replay gradient recovers after throw", grad, 4.);
    }
  }
}

static void test_register_fill_alignment() {
  alignas(64) double buf[160];
  for (int offset = 0; offset < 9; ++offset)
    for (int len : {0, 1, 7, 8, 15, 16, 17, 31, 63, 64, 100}) {
      std::fill(buf, buf + 160, 7.0);
      double* dst = buf + 8 + offset;
      stanli::fill_registers(dst, len, 1.5);
      bool exact = true;
      for (int i = 0; i < 160; ++i) {
        const bool inside = i >= 8 + offset && i < 8 + offset + len;
        exact = exact && buf[i] == (inside ? 1.5 : 7.0);
      }
      expect("fill_registers writes exactly the range", exact);
      const int head = stanli::fill_head_elements(dst, len);
      expect("fill head stays inside the range", head >= 0 && head <= len);
      expect(
          "fill body starts on a cache line or the head is the range",
          head == len || (reinterpret_cast<uintptr_t>(dst + head) & 63u) == 0u);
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

static bool same_bits(const std::vector<double>& a,
                      const std::vector<double>& b) {
  return !a.empty() && a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

static int count_shared(const Graph& g) {
  int n = 0;
  for (const Op& op : g.ops) n += op.primal_source >= 0;
  return n;
}

// A recurrence that reads each element of a parameter vector twice per
// step, as an HMM's forward step reads logA[t][i] once for each j. CSE
// makes the first read of each element the shared op and the second its
// copy, so a shared op comes every five ops. With `tail`, two more reads of
// element 0 follow the target term, where no island reaches them.
struct RepeatedReads {
  Graph g;
  Fills fills;
  std::vector<int> terms;
  int first_read = -1, tail_a = -1, tail_b = -1;
};

static RepeatedReads build_repeated_reads(bool tail) {
  constexpr int kSteps = 16;
  RepeatedReads r;
  Graph& g = r.g;
  const int p0 = g.add_slot(1, true), pv = g.add_slot(kSteps, true);
  int acc = p0;
  for (int t = 0; t < kSteps; ++t) {
    const int first = g.add_slot(1, false), again = g.add_slot(1, false);
    const int m = g.add_slot(1, false), a = g.add_slot(1, false);
    const int next = g.add_slot(1, false);
    g.add_op(OP_INDEX, {pv}, first, {t});
    g.add_op(OP_MUL, {acc, first}, m);
    g.add_op(OP_INDEX, {pv}, again, {t});
    g.add_op(OP_ADD, {m, again}, a);
    g.add_op(OP_TANHV, {a}, next);
    if (t == 0) r.first_read = first;
    acc = next;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {acc, p0}, lp);
  r.terms = {lp};
  if (tail) {
    r.tail_a = g.add_slot(1, false);
    r.tail_b = g.add_slot(1, false);
    const int t1 = g.add_slot(1, false), t2 = g.add_slot(1, false);
    g.add_op(OP_INDEX, {pv}, r.tail_a, {0});
    g.add_op(OP_MUL, {r.tail_a, p0}, t1);
    g.add_op(OP_INDEX, {pv}, r.tail_b, {0});
    g.add_op(OP_MUL, {r.tail_b, lp}, t2);
    r.terms.push_back(t1);
    r.terms.push_back(t2);
  }
  testutil::reduce_into_result(g, r.terms);
  return r;
}

static int count_opcode(const Graph& g, uint16_t oc) {
  int n = 0;
  for (const Op& op : g.ops) n += op.opcode == oc;
  return n;
}

// A shared op does not end a run. The island recomputes each copy inside
// it, which is what the graph without CSE does, so the two agree bit for
// bit.
static void test_shared_primals_carved() {
  RepeatedReads plain = build_repeated_reads(false);
  expect("no-CSE reference carved==1",
         carve_islands(plain.g, plain.fills, plain.terms, {}) == 1);
  const std::vector<double> want = run_grad(std::move(plain.g), plain.fills);

  RepeatedReads r = build_repeated_reads(false);
  const CseStats st = cse(r.g, r.fills, r.terms, {});
  expect("repeated reads share primals",
         st.primals_shared == 16 && st.ops_removed == 0);
  expect("shared reads carved==1",
         carve_islands(r.g, r.fills, r.terms, {}) == 1);
  expect("one island holds the recurrence", count_opcode(r.g, OP_ISLAND) == 1);
  expect("no sharing is left on the graph", count_shared(r.g) == 0);
  const std::vector<double> got = try_run_grad(std::move(r.g), r.fills);
  expect("shared reads bitwise against no CSE", same_bits(got, want));
}

// A shared op with a copy past the run stays on the graph, where that copy
// still shares its value, and the run starts after it.
static void test_shared_primal_with_later_copy_stays() {
  RepeatedReads ref = build_repeated_reads(true);
  const std::vector<double> want = run_grad(std::move(ref.g), ref.fills);

  RepeatedReads r = build_repeated_reads(true);
  const CseStats st = cse(r.g, r.fills, r.terms, {});
  expect("tail reads share the first read", st.primals_shared == 18);
  expect("tail run carved==1", carve_islands(r.g, r.fills, r.terms, {}) == 1);
  bool first_on_graph = false, tail_a_shares = false, tail_b_shares = false;
  for (const Op& op : r.g.ops) {
    if (op.out == r.first_read)
      first_on_graph = op.primal_source == r.first_read;
    if (op.out == r.tail_a) tail_a_shares = op.primal_source == r.first_read;
    if (op.out == r.tail_b) tail_b_shares = op.primal_source == r.first_read;
  }
  expect("first read stays on the graph", first_on_graph);
  expect("tail reads share the first read", tail_a_shares && tail_b_shares);
  expect("only the first read's group is shared", count_shared(r.g) == 3);
  const std::vector<double> got = try_run_grad(std::move(r.g), r.fills);
  expect("tail run sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("tail run v" + std::to_string(i), got[i], want[i]);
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

// A run that the liveness search splits: a scalar chain, a wide vector
// update that stays on the graph, then a second scalar chain. The first
// chain starts with a shared op whose copy sits in the wide part, so the
// island takes the shared op and leaves the copy on the graph, where it
// computes the value itself.
static void test_split_run_reshares_primal() {
  constexpr int kWidth = 120, kUpdates = 60, kChain = 40;
  VectorBinaryGraph h;
  Graph& g = h.g;
  Fills& fills = h.fills;
  const int slice_rhs = g.add_slot(2, true), q = g.add_slot(1, true);
  const int vec = g.add_slot(kWidth, true), c = g.add_slot(1, false);
  fills.emplace_back(c, std::vector<double>{0.7});
  const int shared = g.add_slot(1, false);
  g.add_op(OP_MUL, {q, c}, shared);
  int t = shared;
  for (int k = 0; k < kChain; ++k) {
    const int m = g.add_slot(1, false);
    g.add_op(OP_MUL, {t, q}, m);
    t = g.add_slot(1, false);
    g.add_op(OP_INV_LOGIT, {m}, t);
  }
  const int marker_a = g.add_slot(2, false);
  fills.emplace_back(marker_a, std::vector<double>{0.3, 0.7});
  const int marker_w = g.add_slot(2, false);
  g.add_op(OP_ADD, {marker_a, marker_a}, marker_w);
  const int marker_e = g.add_slot(1, false);
  g.add_op(OP_INDEX, {marker_w}, marker_e, {0});
  for (int k = 0; k < kUpdates; ++k)
    g.add_op(OP_SET_SLICE_INPLACE, {vec, slice_rhs}, vec, {k % (kWidth - 2)});
  const int copy = g.add_slot(1, false);
  g.add_op(OP_MUL, {q, c}, copy);
  const int reduced = g.add_slot(1, false);
  g.add_op(OP_LOG_SUM_EXP, {vec}, reduced);
  const int joined = g.add_slot(1, false);
  g.add_op(OP_ADD, {reduced, copy}, joined);
  int u = g.add_slot(1, false);
  g.add_op(OP_ADD, {joined, t}, u);
  for (int k = 0; k < kChain; ++k) {
    const int m = g.add_slot(1, false);
    g.add_op(OP_MUL, {u, q}, m);
    u = g.add_slot(1, false);
    g.add_op(OP_INV_LOGIT, {m}, u);
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_MUL, {u, marker_e}, lp);
  g.result_slot = lp;
  h.terms.push_back(lp);

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  const CseStats st = cse(g, fills, h.terms, {});
  expect("split run shares one primal", st.primals_shared == 1);
  const int carved = carve_islands(g, fills, h.terms, {});
  bool copy_leads = false, shared_on_graph = false;
  for (const Op& op : g.ops) {
    if (op.out == copy) copy_leads = op.primal_source == copy;
    if (op.out == shared) shared_on_graph = true;
  }
  expect("split run carves both chains", carved == 2);
  expect("shared op is in an island", !shared_on_graph);
  expect("copy on the graph computes the value", copy_leads);
  const std::vector<double> got = try_run_grad(std::move(g), fills);
  expect("split run sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close("split run v" + std::to_string(i), got[i], want[i]);
}

// A chain that takes exp(p1) twice at every step. On the graph each copy
// runs only its backward, so CSE leaves the chain cheaper than its island,
// while without CSE the island wins.
static Graph build_repeated_exp(std::vector<int>& terms) {
  constexpr int kSteps = 24;
  Graph g;
  const int p0 = g.add_slot(1, true), p1 = g.add_slot(1, true);
  int acc = p0;
  for (int t = 0; t < kSteps; ++t) {
    const int e = g.add_slot(1, false), m = g.add_slot(1, false);
    const int again = g.add_slot(1, false), next = g.add_slot(1, false);
    g.add_op(OP_EXPV, {p1}, e);
    g.add_op(OP_MUL, {acc, e}, m);
    g.add_op(OP_EXPV, {p1}, again);
    g.add_op(OP_SUB, {m, again}, next);
    acc = next;
  }
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ADD, {acc, p0}, lp);
  g.result_slot = lp;
  terms = {lp};
  return g;
}

static void test_shared_copies_priced_at_half() {
  Fills fills;
  std::vector<int> plain_terms;
  Graph plain = build_repeated_exp(plain_terms);
  expect("chain without CSE carved",
         carve_islands(plain, fills, plain_terms, {}) == 1);
  std::vector<int> terms;
  Graph g = build_repeated_exp(terms);
  const CseStats st = cse(g, fills, terms, {});
  expect("exp copies share a primal", st.primals_shared == 47);
  expect("chain with shared copies stays on the graph",
         carve_islands(g, fills, terms, {}) == 0);
  expect("every exp stays shared", count_shared(g) == 48);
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

// The carver leaves a run on the graph without generating its adjoint when
// the forward part of the island's price already exceeds the graph's. With
// STANLI_DEBUG_ISLAND set it prices every run in full, so the two carvings
// must be the same, op for op, on runs that are left alone and on runs that
// become islands.
static std::string carved_ops(Graph g, Fills fills, std::vector<int> terms,
                              bool cse_first) {
  if (cse_first) cse(g, fills, terms, {});
  const int carved = carve_islands(g, fills, terms, {});
  std::string text = "carved=" + std::to_string(carved);
  for (const Op& op : g.ops) {
    text += "\n" + std::to_string((int)op.opcode) +
            " out=" + std::to_string(op.out) +
            " src=" + std::to_string(op.primal_source);
    for (int k = 0; k < op.n_in; ++k) text += " " + std::to_string(op.in[k]);
    if (op.opcode == OP_ISLAND) {
      const auto* prog = static_cast<const IslandProg*>(op.udata);
      text += " regs=" + std::to_string(prog->n_regs) +
              " code=" + std::to_string(prog->code.size()) +
              " adj=" + std::to_string(prog->adj.code.size());
    }
  }
  return text;
}

static void test_forward_bound_carves_as_full_price() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  struct Case {
    const char* name;
    std::function<Graph(Fills&, std::vector<int>&)> build;
    bool cse_first;
  };
  const std::vector<Case> cases = {
      {"wide state", build_wide_state, false},
      {"wide slices",
       [](Fills&, std::vector<int>& terms) {
         return build_slice_island(36, 4096, terms);
       },
       false},
      {"narrow slices",
       [](Fills&, std::vector<int>& terms) {
         return build_slice_island(36, 40, terms);
       },
       false},
      {"repeated exp with CSE",
       [](Fills&, std::vector<int>& terms) {
         return build_repeated_exp(terms);
       },
       true},
      {"repeated exp",
       [](Fills&, std::vector<int>& terms) {
         return build_repeated_exp(terms);
       },
       false},
      {"hmm",
       [](Fills& fills, std::vector<int>& terms) {
         HmmGraph h = build_hmm(8, 128);
         fills = h.fills;
         terms = h.terms;
         return h.g;
       },
       false},
  };
  for (const Case& c : cases) {
    Fills fills;
    std::vector<int> terms;
    const Graph g = c.build(fills, terms);
    const std::string bounded = carved_ops(g, fills, terms, c.cse_first);
    std::string full;
    capture_island_debug(
        [&] { full = carved_ops(g, fills, terms, c.cse_first); });
    const std::string what =
        std::string("forward bound carves as the full price: ") + c.name;
    expect(what.c_str(), bounded == full);
  }
}

int main() {
  test_register_fill_alignment();
  test_fill_sink();
  test_worker_lifetimes();
  test_replay_workspace_lifetimes();
  test_dead_constants_in_loops();
  test_replay_initialization_proof();
  // What the compiler does with a region, on graphs small enough to
  // reason about. The cost estimate would refuse most of them -- it is
  // policy, tested separately below, and these are about correctness.
  test_branch_bound_live_out();
  test_region_direct_output();
  test_setenv("STANLI_NO_NATIVE_ADJ", "1", 1);
  test_region_direct_output();
  test_unsetenv("STANLI_NO_NATIVE_ADJ");
  test_while_lpmf_region_matches_flat();
  test_compact_copy_chain();
  test_compact_dead_fill();
  test_compact_rewritten_source_kept();
  test_compact_second_writer_kept();
  test_compact_range_copy();
  test_compact_forwards_producers_into_range();
  test_compact_destination_forwarding_refuses_input_alias();
  test_compact_destination_forwarding_refusals();
  test_compact_straddling_range_kept();
  test_compact_call_ranges();
  test_compact_env_disable();
  test_setenv("STANLI_ISLAND_ALWAYS", "1", 1);
  test_hmm_parity();
  test_env_disable();
  test_live_in_and_out_slot();
  test_inplace_slices_carved();
  test_short_run_untouched();
  test_propto_density_refused();
  test_unsupported_op_splits();
  test_vector_op_joins_runs();
  test_wide_vector_op_joins_runs();
  test_six_live_ins_ok();
  test_packed_live_ins();
  test_input_windows();
  test_acyclic_constant_elision();
  test_kernel_call_ops_carved(true);
  test_kernel_call_ops_carved(false);
  test_density_mask_data_argument();
  test_density_mask_env_disable();
  test_density_mask_gradient_identical();
  test_distribution_function_is_a_call();

  test_unsetenv("STANLI_ISLAND_ALWAYS");
  test_live_in_activity();
  test_guard_chain_merge();
  test_guard_chain_reject_order();
  test_guard_chain_zero_seed();
  test_guard_chain_refusals();
  test_guard_chain_copies();
  test_guard_chain_then_lanes();
  test_select_ternary();
  test_packed_live_ins_carve(7);
  test_packed_live_ins_carve(12);
  test_wide_state_refused();
  test_vector_copies_carved();
  test_grouped_softmax_island_refusal();
  test_join_wins_by_estimate();
  test_split_wins_by_estimate();
  test_join_guard_skips_a_joined_compile_split_would_lose();
  test_split_skip_avoids_compiling_split_pieces();
  test_split_skip_off_by_guard();
  test_join_and_split_floor_values_pinned();
  test_liveness_prefers_the_cheap_cut_over_the_expensive_one();
  test_liveness_cut_coincides_with_strict_cut();
  test_no_island_liveness_disables_splitting();
  test_liveness_finds_a_cheaper_split_than_strict();
  test_liveness_cached_matches_uncached();
  test_liveness_search_budget();
  test_dot_width_estimate_moves_together();
  test_const_count_does_not_grow_island_cost();
  test_softmax_island_executor();
  test_compact_adjoint_cost_boundary();
  test_scalar_chain_carved();
  test_native_extras_carved();
  test_pow_zero_base_carved();
  test_extremum_cross_path();
  test_incoming_gradient_accumulation();
  test_incoming_gradient_aliases();
  test_div_extreme_matches_graph_kernel();
  test_div_range_model_matches_uncarved();
  test_inplace_slice_cost_refuses_wide_state();
  test_shared_primals_carved();
  test_shared_primal_with_later_copy_stays();
  test_sliding_window_reads_carved();
  test_shared_calls_stay_on_graph();
  test_split_run_reshares_primal();
  test_shared_copies_priced_at_half();
  test_forward_bound_carves_as_full_price();
  if (failures) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::printf("test_island: all passed\n");
  return 0;
}
