// The same solve site executes with a different divisor on every iteration.
// Compare retained factors with recomputation across replay, frames and clones.
#include "expect.hpp"
#include "env_helpers.hpp"
#include "graph_helpers.hpp"
#include "stdout_capture.hpp"
#include <stanli/graph.hpp>
#include <stanli/island.hpp>
#include <stanli/optable.hpp>
#include <stanli/structured_loop.hpp>
#include <Eigen/Dense>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace stanli;
using Node = StructuredLoop::Node;
static Kernel original;
static void check(bool ok, const char* message) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", message);
  }
}
static void recompute_forward(KernelCtx& ctx) {
  KernelCtx copy = ctx;
  copy.scratch = nullptr;
  original.forward(copy);
}
static void recompute_backward(KernelCtx& ctx) {
  KernelCtx copy = ctx;
  copy.scratch = nullptr;
  original.backward(copy);
}

static Graph graph(int n, int k, int rows, bool vec) {
  auto plan = std::make_shared<StructuredLoop>();
  auto slot = [&](int len) { return plan->body.add_slot(len, false); };
  const int a = slot(n * n), b = slot(n * k), next = slot(n * n);
  const int delta = slot(n * n), solved = slot(n * k), total = slot(1);
  const int lo = slot(1), hi = slot(1), iterator = slot(1);
  const int first = slot(1), zero = slot(1), condition = slot(1);
  const int alternate = slot(n * n);
  std::vector<double> d(n * n, 0.0);
  for (int i = 0; i < n; ++i) d[i * (n + 1)] = 0.125;
  plan->fills = {{delta, d}, {lo, {1}}, {hi, {double(rows)}}, {zero, {0}}};
  plan->imports = {{a, 0, 0, true, false}, {b, 1, 0, true, false}};
  const auto call = [&](uint16_t opcode, std::initializer_list<int> ins,
                        int out, std::initializer_list<int> dims = {}) {
    Node node;
    node.kind = Node::KernelCall;
    node.op = plan->body.add_op(opcode, ins, out, dims);
    return node;
  };
  Node add = call(OP_ADD, {a, delta}, next);
  Node update;
  update.kind = Node::Alias;
  update.dst = a;
  update.src = next;
  Node read = call(OP_INDEX, {b}, first, {0});
  Node compare = call(OP_COMPARE, {first, zero}, condition);  // variant 0: <
  Node extra = call(OP_ADD, {a, delta}, alternate);
  Node extra_update = update;
  extra_update.src = alternate;
  Node yes;
  yes.children = {extra, extra_update};
  Node branch;
  branch.kind = Node::If;
  branch.condition = condition;
  branch.children = {yes, Node{}};
  Node solve = call(OP_MDIVIDE_LEFT, {a, b}, solved, {n, k});
  plan->body.ops[solve.op].variant = 13u | (vec ? 2u : 0u);
  Node sum = call(OP_SUM_VEC, {solved}, total);
  Node target;
  target.kind = Node::Target;
  target.src = total;
  Node body;
  body.children = {add, update, read, compare, branch, solve, sum, target};
  plan->root.kind = Node::For;
  plan->root.lower = lo;
  plan->root.upper = hi;
  plan->root.iterator = iterator;
  plan->root.children = {body};
  plan->has_target = true;
  plan->prepare();
  Graph outer;
  const int pa = outer.add_slot(n * n, true), pb = outer.add_slot(n * k, true);
  outer.result_slot = outer.add_slot(1, false);
  outer.add_op(OP_LOOP, {pa, pb}, outer.result_slot);
  outer.ops.back().udata = plan.get();
  outer.udata_pool.push_back(plan);
  return outer;
}

static std::vector<double> evaluate(Executor& ex, int n, int k, int point) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      ex.params_data()[j * n + i] =
          i == j ? n + 1.0 + 0.1 * point : 0.01 * (i - 2 * j + point);
  for (int i = 0; i < n * k; ++i)
    ex.params_data()[n * n + i] = 0.02 * (i % 7 - point);
  std::vector<double> result(1 + ex.n_params());
  result[0] = ex.gradient(result.data() + 1);
  return result;
}
static bool identical(const std::vector<double>& a,
                      const std::vector<double>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

// Cover Executor scratch directly, and a StanLIR region that calls the solve
// once and repeatedly, with a new divisor on each trip.
static Graph call_graph(int n, int k, int path) {
  Graph g;
  const int a = g.add_slot(n * n, true), b = g.add_slot(n * k, true);
  g.result_slot = g.add_slot(1, false);
  const uint8_t variant = 13u | (k == 1 ? 2u : 0u);
  if (path == 0) {
    const int solved = g.add_slot(n * k, false);
    g.add_op(OP_MDIVIDE_LEFT, {a, b}, solved, {n, k});
    g.ops.back().variant = variant;
    g.add_op(OP_SUM_VEC, {solved}, g.result_slot);
    return g;
  }
  // A StanLIR region calls the solve kernel and sums its result: once
  // (path 1), or in a loop whose every trip shifts the matrix's diagonal and
  // solves again, adding each sum to a total (path 2). The loop's reverse
  // sweep gives each trip's backward the factor its own forward saved.
  const auto sites = [&](ir::Builder& bld) {
    ir::KernelSite solve, reduce;
    check(ir::bind_kernel_site(OP_MDIVIDE_LEFT, variant, {n * n, n * k}, n * k,
                               {n, k}, nullptr, &solve),
          "solve kernel binds in a region");
    check(ir::bind_kernel_site(OP_SUM_VEC, 0, {n * k}, 1, {}, nullptr, &reduce),
          "sum kernel binds in a region");
    return std::make_pair(bld.add_site(std::move(solve)),
                          bld.add_site(std::move(reduce)));
  };
  const auto solve_sum = [&](ir::Builder& bld, std::pair<uint32_t, uint32_t> at,
                             ir::ValueId A, ir::ValueId B) {
    const ir::ValueId solved =
        bld.call_kernel(at.first, {A, B}, {ir::Type::vec(n * k)})[0];
    return bld.call_kernel(at.second, {solved}, {ir::Type::scalar()})[0];
  };
  auto p = testutil::make_island(
      {(int64_t)n * n, (int64_t)n * k},
      [&](ir::Builder& bld, const std::vector<ir::ValueId>& x) {
        const auto at = sites(bld);
        if (path == 1)
          return std::vector<ir::ValueId>{solve_sum(bld, at, x[0], x[1])};
        const std::vector<ir::ValueId> out = bld.for_loop(
            bld.constant_i32(1), bld.constant_i32(3), {x[0], bld.constant(0.0)},
            [&](ir::ValueId, const std::vector<ir::ValueId>& carried) {
              const ir::ValueId total =
                  bld.binary(ir::BinaryOp::Add, carried[1],
                             solve_sum(bld, at, carried[0], x[1]));
              ir::ValueId A = carried[0];
              for (int i = 0; i < n; ++i) {
                const std::vector<ir::ValueId> at_diag{
                    bld.constant_i32(i * (n + 1))};
                A = bld.insert(
                    A, at_diag,
                    bld.binary(ir::BinaryOp::Add, bld.extract(A, at_diag),
                               bld.constant(0.125)));
              }
              return std::vector<ir::ValueId>{A, total};
            });
        return std::vector<ir::ValueId>{out[1]};
      });
  g.add_op(OP_ISLAND, {a, b}, g.result_slot);
  g.ops.back().udata = p.get();
  g.udata_pool.push_back(p);
  return g;
}

static void direct_and_island_calls() {
  for (int n : {2, 10, 55})
    for (int k : {1, 3})
      for (int path : {0, 1, 2}) {
        Kernel without = original;
        without.forward = recompute_forward;
        without.backward = recompute_backward;
        without.scratch_size = nullptr;
        kernel(OP_MDIVIDE_LEFT) = without;
        Executor expected(call_graph(n, k, path));
        kernel(OP_MDIVIDE_LEFT) = original;
        Executor actual(call_graph(n, k, path));
        for (int point : {0, 1, 2, 0}) {
          check(identical(evaluate(actual, n, k, point),
                          evaluate(expected, n, k, point)),
                "top-level and island CALL factors match recomputation");
          const double v = actual.forward_value_only();
          const double w = expected.forward_value_only();
          check(std::memcmp(&v, &w, sizeof(double)) == 0,
                "CALL value-only interleave preserves prim arithmetic");
        }
        Executor copy(actual);
        check(identical(evaluate(copy, n, k, 3), evaluate(expected, n, k, 3)),
              "top-level and island copies own their factors");
        check(identical(evaluate(actual, n, k, 4), evaluate(expected, n, k, 4)),
              "CALL copy evaluation leaves source factors independent");
      }
}

int main() {
  original = *find_kernel(OP_MDIVIDE_LEFT);
  check(original.scratch_size != nullptr, "plain-left solve retains its QR");
  direct_and_island_calls();
  for (int n : {2, 10, 55})
    for (int k : {1, 3})
      for (int rows : {0, 1, 33})
        for (bool frames : {false, true}) {
          if (frames && !debug_switches_available()) continue;
          Kernel without = original;
          without.forward = recompute_forward;
          without.backward = recompute_backward;
          without.scratch_size = nullptr;
          kernel(OP_MDIVIDE_LEFT) = without;
          const Graph reference = graph(n, k, rows, k == 1);
          kernel(OP_MDIVIDE_LEFT) = original;
          const Graph candidate = graph(n, k, rows, k == 1);
          test_setenv("STANLI_STRUCTURED_FRAMES", frames ? "1" : "0");
          Executor expected(reference);
          test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
          Executor actual(candidate);
          test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
          stanli_test::StdoutCapture captured(stderr);
          for (int point : {0, 1, 2, 0}) {
            check(identical(evaluate(actual, n, k, point),
                            evaluate(expected, n, k, point)),
                  "each backward reads its own forward factor");
            const double v = actual.forward_value_only();
            const double w = expected.forward_value_only();
            check(std::memcmp(&v, &w, sizeof(double)) == 0,
                  "value-only retains the prim solve arithmetic");
          }
          Executor copy(actual);
          check(identical(evaluate(copy, n, k, 3), evaluate(expected, n, k, 3)),
                "copied executor independently records factors");
          check(
              identical(evaluate(actual, n, k, 4), evaluate(expected, n, k, 4)),
              "copy leaves the original factor storage independent");
          const auto diagnostics = captured.finish();
          if (frames && rows == 33 && debug_switches_available())
            check(diagnostics.find("stanli_structured frames:") !=
                      std::string::npos,
                  "factor lifetime check reaches numerical frames");
          if (rows > 0 && debug_switches_available()) {
            // Frames return before the stream's respecialized counter is
            // printed. Count their completed recordings instead: the first
            // recording plus the two parameter-controlled branch changes.
            size_t recordings = 0, position = 0;
            while ((position = diagnostics.find("stanli_structured frames:",
                                                position)) !=
                   std::string::npos) {
              ++recordings;
              ++position;
            }
            const bool respecialized =
                frames
                    ? recordings >= 3
                    : diagnostics.find("respecialized=2") != std::string::npos;
            if (!respecialized && failures < 2)
              std::printf("n=%d k=%d rows=%d frames=%d\n%s\n", n, k, rows,
                          frames, diagnostics.c_str());
            check(respecialized,
                  "changed branches re-record factors at least twice");
          }
          test_unsetenv("STANLI_STRUCTURED_FRAMES");
        }
  return finish("test_solve_reuse");
}
