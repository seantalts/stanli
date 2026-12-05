#include "env_helpers.hpp"
#include "stdout_capture.hpp"

#include <stanli/compile.hpp>
#include <stanli/graph.hpp>
#include <stanli/graph_print.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/optable.hpp>
#include <stanli/rng_family.hpp>
#include <stanli/structured_loop.hpp>
#include <stanli/wa_interp.hpp>
#include <stan/math.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <typeinfo>
#include <utility>
#include <vector>

using namespace stanli;
using Node = StructuredLoop::Node;

static int failures = 0;

static bool near(double actual, double expected) {
  const double tolerance =
      1e-12 * std::max({1.0, std::fabs(actual), std::fabs(expected)});
  return actual == expected ||
         (std::isfinite(actual) && std::isfinite(expected) &&
          std::fabs(actual - expected) <= tolerance);
}

static void check(bool ok, const char* name) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", name);
  }
}

static void close(double actual, double expected, const char* name) {
  if (!near(actual, expected)) {
    std::printf("  %.17g != %.17g\n", actual, expected);
    check(false, name);
  }
}

template <class E, class F>
static bool throws(F&& body, const char* message = nullptr) {
  try {
    body();
  } catch (const E& error) {
    return message == nullptr || std::string(error.what()) == message;
  }
  return false;
}

static Node sequence(std::vector<Node> children) {
  Node node;
  node.children = std::move(children);
  return node;
}

static Node call(StructuredLoop& plan, uint16_t opcode,
                 std::initializer_list<int> inputs, int output) {
  Node node;
  node.kind = Node::KernelCall;
  node.op = plan.body.add_op(opcode, inputs, output);
  return node;
}

static Node alias(int destination, int source) {
  Node node;
  node.kind = Node::Alias;
  node.dst = destination;
  node.src = source;
  return node;
}

static Node target(int source) {
  Node node;
  node.kind = Node::Target;
  node.src = source;
  return node;
}

static int scalar(StructuredLoop& plan, double value) {
  const int slot = plan.body.add_slot(1, false);
  plan.fills.push_back({slot, {value}});
  return slot;
}

static Node counted(int lower, int upper, int iterator, Node body) {
  Node node;
  node.kind = Node::For;
  node.lower = lower;
  node.upper = upper;
  node.iterator = iterator;
  node.children.push_back(std::move(body));
  return node;
}

static Node branch(int condition, Node yes, Node no) {
  Node node;
  node.kind = Node::If;
  node.condition = condition;
  node.children = {std::move(yes), std::move(no)};
  return node;
}

static Node while_loop(int condition, Node condition_body, Node body) {
  Node node;
  node.kind = Node::While;
  node.condition = condition;
  node.children = {std::move(condition_body), std::move(body)};
  return node;
}

static Node* find_call(Node& node, int op) {
  if (node.kind == Node::KernelCall && node.op == op) return &node;
  for (auto& child : node.children)
    if (Node* found = find_call(child, op)) return found;
  return nullptr;
}

static bool set_forward(Node& node, int op, void (*forward)(KernelCtx&)) {
  Node* found = find_call(node, op);
  if (found) found->forward = forward;
  return found != nullptr;
}

static bool set_backward(Node& node, int op, void (*backward)(KernelCtx&)) {
  Node* found = find_call(node, op);
  if (found) found->backward = backward;
  return found != nullptr;
}

static void attach(StructuredLoop& plan, int op,
                   std::shared_ptr<DynamicIndexSpec> spec) {
  plan.body.ops[static_cast<size_t>(op)].udata = spec.get();
  plan.body.udata_pool.push_back(std::move(spec));
}

static std::shared_ptr<DynamicIndexSpec> single_spec(int64_t extent) {
  auto spec = std::make_shared<DynamicIndexSpec>();
  spec->axes = {{DynamicIndexSpec::Axis::Single, extent, 1, 1, 0}};
  spec->selected_size = 1;
  return spec;
}

static Graph outer(std::shared_ptr<StructuredLoop> plan,
                   std::vector<int64_t> param_lens = {1, 1},
                   std::vector<int64_t> data_lens = {}) {
  Graph graph;
  std::vector<int> inputs;
  for (int64_t len : param_lens) inputs.push_back(graph.add_slot(len, true));
  for (int64_t len : data_lens) inputs.push_back(graph.add_slot(len, false));
  int64_t output_len = plan->has_target ? 1 : 0;
  for (int slot : plan->outputs) output_len += plan->body.slots[slot].len;
  const int output = graph.add_slot(output_len, false);
  Op op;
  op.opcode = OP_LOOP;
  op.out = output;
  for (int input : inputs) op.in[op.n_in++] = input;
  op.udata = plan.get();
  graph.ops.push_back(op);
  graph.udata_pool.push_back(std::move(plan));
  graph.result_slot = output;
  if (output_len != 1) {
    graph.result_slot = graph.add_slot(1, false);
    graph.add_op(OP_INDEX, {output}, graph.result_slot, {0});
  }
  return graph;
}

static void prepare_kernels(StructuredLoop& plan) { plan.prepare(); }

struct Evaluation {
  double value = 0;
  double gradient[2] = {0, 0};
};

static Evaluation evaluate(Executor& executor, double theta, double beta) {
  executor.params_data()[0] = theta;
  executor.params_data()[1] = beta;
  Evaluation result;
  result.value = executor.gradient(result.gradient);
  return result;
}

static std::atomic<int> counted_forward_calls{0};
static std::atomic<int> counted_backward_calls{0};
static void count_mul_forward(KernelCtx& context) {
  ++counted_forward_calls;
  find_kernel(OP_MUL)->forward(context);
}
static void count_mul_backward(KernelCtx& context) {
  ++counted_backward_calls;
  find_kernel(OP_MUL)->backward(context);
}

static void transient_classification_tests() {
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int lower = scalar(*plan, 1);
    const int upper = scalar(*plan, 3);
    const int iterator = plan->body.add_slot(1, false);
    const int zero = scalar(*plan, 0);
    const int two = scalar(*plan, 2);
    const int condition = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    const int updated = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node compare = call(*plan, OP_COMPARE, {iterator, two}, condition);
    const int compare_op = compare.op;
    Node update = call(*plan, OP_ADD, {result, theta}, updated);
    const int update_op = update.op;
    plan->root =
        sequence({alias(result, zero),
                  counted(lower, upper, iterator,
                          sequence({std::move(compare),
                                    branch(condition,
                                           sequence({std::move(update),
                                                     alias(result, updated)}),
                                           sequence({}))}))});
    plan->outputs = {result};
    plan->prepare();
    const Node* compare_node = find_call(plan->root, compare_op);
    const Node* update_node = find_call(plan->root, update_op);
    check(compare_node && compare_node->storage == Node::Transient &&
              !compare_node->active,
          "compare feeding a branch is transient");
    check(update_node && update_node->storage == Node::Retained &&
              update_node->active,
          "active add feeding an alias is retained");
    Executor executor(outer(plan));
    const Evaluation result_value = evaluate(executor, .25, 0);
    close(result_value.value, .25, "transient compare branch value");
    close(result_value.gradient[0], 1, "transient compare branch gradient");
  }
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int lower = scalar(*plan, 1);
    const int upper = scalar(*plan, 3);
    const int iterator = plan->body.add_slot(1, false);
    const int two = scalar(*plan, 2);
    const int condition = plan->body.add_slot(1, false);
    const int flag = plan->body.add_slot(1, false);
    Node compare = call(*plan, OP_COMPARE, {iterator, two}, condition);
    const int compare_op = compare.op;
    plan->root =
        counted(lower, upper, iterator,
                sequence({std::move(compare), alias(flag, condition)}));
    plan->outputs = {flag};
    plan->prepare();
    const Node* compare_node = find_call(plan->root, compare_op);
    check(compare_node && compare_node->storage == Node::Retained,
          "compare feeding an alias is retained");
    Executor executor(outer(plan));
    close(evaluate(executor, 0, 0).value, 0, "aliased compare final value");
  }
}

static void invariant_active_reuse_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int two = scalar(*plan, 2);
  const int scaled = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node scale = call(*plan, OP_MUL, {theta, two}, scaled);
  const int scale_op = scale.op;
  plan->root =
      sequence({alias(result, zero),
                counted(lower, upper, iterator,
                        sequence({std::move(scale),
                                  call(*plan, OP_ADD, {result, scaled}, next),
                                  alias(result, next)}))});
  plan->outputs = {result};
  plan->prepare();
  const Node* scale_node = find_call(plan->root, scale_op);
  check(scale_node && scale_node->active && scale_node->invariant_loop >= 0,
        "active loop-invariant kernel preserves separate pullbacks");
  check(set_forward(plan->root, scale_op, count_mul_forward) &&
            set_backward(plan->root, scale_op, count_mul_backward),
        "find invariant callbacks");
  counted_forward_calls = counted_backward_calls = 0;
  Executor executor(outer(plan));
  const Evaluation result_value = evaluate(executor, .25, 0);
  close(result_value.value, 1.5, "active invariant value");
  close(result_value.gradient[0], 6, "active invariant gradient");
  check(counted_forward_calls == 1 && counted_backward_calls == 3,
        "active invariant caches its value with separate source pullbacks");
  const Evaluation again = evaluate(executor, .25, 0);
  check(counted_forward_calls == 2 && counted_backward_calls == 6,
        "repeated evaluation refreshes the value and preserves each pullback");
  check(std::memcmp(&result_value, &again, sizeof(Evaluation)) == 0,
        "repeated invariant evaluation is bitwise stable");
}

// The two-tape densities take scratch only for an op that preparation marked
// as feeding the target with a unit seed (Op::unit_seed), which no loop body
// op is. A density in a loop body therefore keeps no scratch and keeps its
// cached invariant primal, as before it had a scratch callback.
static void unit_seed_density_in_loop_test() {
  auto plan = std::make_shared<StructuredLoop>();
  const int eta = plan->body.add_slot(1, false);
  const int factor = plan->body.add_slot(4, false);
  const int lower = scalar(*plan, 1), upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int lp = plan->body.add_slot(1, false);
  plan->fills.push_back({factor, {1, 0.6, 0, 0.8}});
  plan->imports = {{eta, 0, 0, true}};
  plan->has_target = true;
  Node density;
  density.kind = Node::KernelCall;
  density.op = plan->body.add_op(OP_LKJ_CORR_CHOL_LPDF, {factor, eta}, lp, {2});
  plan->body.ops[static_cast<size_t>(density.op)].variant = 0x02;
  const int density_op = density.op;
  plan->root = counted(lower, upper, iterator,
                       sequence({std::move(density), target(lp)}));
  plan->prepare();
  const Node* node = find_call(plan->root, density_op);
  check(node && node->kernel_scratch == 0,
        "unmarked loop-body density has no scratch");
  check(node && node->active && node->invariant_loop >= 0,
        "unmarked loop-body density keeps its invariant primal");
  Executor executor(outer(plan));
  const Evaluation got = evaluate(executor, 1.75, 0);
  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<double, 2, 2> L;
  L << 1, 0, 0.6, 0.8;
  stan::math::var shape = 1.75;
  stan::math::var single = stan::math::lkj_corr_cholesky_lpdf<false>(L, shape);
  single.grad();
  close(got.value, 3 * single.val(), "loop-body density value");
  close(got.gradient[0], 3 * shape.adj(), "loop-body density gradient");
}

static void invariant_gradient_order_test() {
  for (int trips : {3, 40, 129}) {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int lower = scalar(*plan, 1), upper = scalar(*plan, trips);
    const int iterator = plan->body.add_slot(1, false);
    const int scaled = plan->body.add_slot(1, false);
    const int reciprocal = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    plan->has_target = true;
    plan->root =
        counted(lower, upper, iterator,
                sequence({call(*plan, OP_MUL, {theta, iterator}, scaled),
                          call(*plan, OP_DIV, {lower, theta}, reciprocal),
                          call(*plan, OP_MUL, {scaled, reciprocal}, result),
                          target(result)}));
    plan->prepare();
    Executor executor(outer(plan));
    for (double point : {0.17, 0.04820923213628131, 1.3}) {
      stan::math::nested_rev_autodiff nested;
      stan::math::var q = point;
      stan::math::accumulator<stan::math::var> sum;
      for (int i = 1; i <= trips; ++i) {
        stan::math::var scaled_ref = q * i;
        stan::math::var inverse_ref = 1.0 / q;
        sum.add(scaled_ref * inverse_ref);
      }
      stan::math::var reference = sum.sum();
      reference.grad();
      const double expected = q.adj();
      // Exercise recording, replay, and a changed parameter on one executor.
      for (int repeat = 0; repeat < 2; ++repeat) {
        const Evaluation got = evaluate(executor, point, 0);
        check(got.value == reference.val(), "invariant value matches Stan");
        check(got.gradient[0] == expected,
              "cancelling invariant pullbacks match Stan's source order");
      }
    }
  }
}

// Transitive invariance: a call whose input is written in the loop is still
// invariant when the reaching write dominates the read and is itself
// invariant. Each case also checks values, since a wrongly cached read would
// keep a stale value.
static std::atomic<int> chain_head_calls{0};
static std::atomic<int> chain_tail_calls{0};
static void count_chain_head_add(KernelCtx& context) {
  ++chain_head_calls;
  find_kernel(OP_ADD)->forward(context);
}
static void count_chain_tail_mul(KernelCtx& context) {
  ++chain_tail_calls;
  find_kernel(OP_MUL)->forward(context);
}
static void count_chain_tail_div(KernelCtx& context) {
  ++chain_tail_calls;
  find_kernel(OP_DIV)->forward(context);
}

// result += term inside a loop body.
static std::vector<Node> accumulate(StructuredLoop& plan, int result,
                                    int term) {
  const int next = plan.body.add_slot(1, false);
  std::vector<Node> nodes;
  nodes.push_back(call(plan, OP_ADD, {result, term}, next));
  nodes.push_back(alias(result, next));
  return nodes;
}
static Node sequence_of(std::vector<Node> head, std::vector<Node> tail) {
  for (auto& n : tail) head.push_back(std::move(n));
  return sequence(std::move(head));
}

static void transitive_invariance_tests() {
  {
    // An inactive chain whose head reads the outer iterator: cached once per
    // entry into the inner loop, refreshed on each outer trip.
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), two = scalar(*plan, 2);
    const int three = scalar(*plan, 3), zero = scalar(*plan, 0);
    const int i = plan->body.add_slot(1, false);
    const int j = plan->body.add_slot(1, false);
    const int head = plan->body.add_slot(1, false);
    const int tail = plan->body.add_slot(1, false);
    const int term = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node head_call = call(*plan, OP_ADD, {i, two}, head);
    Node tail_call = call(*plan, OP_MUL, {head, two}, tail);
    const int head_op = head_call.op, tail_op = tail_call.op;
    std::vector<Node> body;
    body.push_back(std::move(head_call));
    body.push_back(std::move(tail_call));
    body.push_back(call(*plan, OP_MUL, {tail, theta}, term));
    plan->root = sequence(
        {alias(result, zero),
         counted(one, two, i,
                 counted(one, three, j,
                         sequence_of(std::move(body),
                                     accumulate(*plan, result, term))))});
    plan->outputs = {result};
    plan->prepare();
    check(find_call(plan->root, head_op)->invariant_loop == 1 &&
              find_call(plan->root, tail_op)->invariant_loop == 1,
          "an inactive chain is invariant in the inner loop");
    check(set_forward(plan->root, head_op, count_chain_head_add) &&
              set_forward(plan->root, tail_op, count_chain_tail_mul),
          "find inactive chain callbacks");
    chain_head_calls = chain_tail_calls = 0;
    Executor executor(outer(plan));
    const Evaluation first = evaluate(executor, .25, 0);
    // sum_i 3 * 2 * (i + 2) * theta = 42 theta
    close(first.value, 10.5, "inactive chain value");
    close(first.gradient[0], 42, "inactive chain gradient");
    check(chain_head_calls == 2 && chain_tail_calls == 2,
          "an inactive chain runs once per outer trip");
    const Evaluation again = evaluate(executor, .25, 0);
    check(std::memcmp(&first, &again, sizeof(Evaluation)) == 0,
          "repeated inactive chain evaluation is bitwise stable");
    const Evaluation moved = evaluate(executor, .5, 0);
    close(moved.value, 21, "inactive chain value at a new point");
    Graph graph = outer(plan);
    const int result_slot = graph.result_slot;
    Executor forward_only(std::move(graph));
    chain_head_calls = chain_tail_calls = 0;
    for (double point : {.25, .5}) {
      forward_only.params_data()[0] = point;
      forward_only.run_forward_only();
      close(*forward_only.value_ptr(result_slot), 42 * point,
            "inactive chain forward-only value");
    }
    check(chain_head_calls <= 4 && chain_tail_calls <= 4,
          "a forward-only inactive chain runs at most once per outer trip");
  }
  {
    // An alias carries invariance, and a call below one-trip loops alone is
    // not cached but still feeds a cached reader in a repeating loop.
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), two = scalar(*plan, 2);
    const int three = scalar(*plan, 3), zero = scalar(*plan, 0);
    const int i = plan->body.add_slot(1, false);
    const int k = plan->body.add_slot(1, false);
    const int j = plan->body.add_slot(1, false);
    const int head = plan->body.add_slot(1, false);
    const int copy = plan->body.add_slot(1, false);
    const int tail = plan->body.add_slot(1, false);
    const int term = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node head_call = call(*plan, OP_ADD, {i, two}, head);
    Node tail_call = call(*plan, OP_MUL, {copy, two}, tail);
    const int head_op = head_call.op, tail_op = tail_call.op;
    std::vector<Node> inner;
    inner.push_back(std::move(tail_call));
    inner.push_back(call(*plan, OP_MUL, {tail, theta}, term));
    plan->root = sequence(
        {alias(result, zero),
         counted(one, three, i,
                 counted(one, one, k,
                         sequence({std::move(head_call), alias(copy, head),
                                   counted(one, three, j,
                                           sequence_of(std::move(inner),
                                                       accumulate(*plan, result,
                                                                  term)))})))});
    plan->outputs = {result};
    plan->prepare();
    check(find_call(plan->root, head_op)->invariant_loop == -1,
          "a call below one-trip loops alone is not cached");
    check(find_call(plan->root, tail_op)->invariant_loop == 1,
          "an alias of a one-trip invariant value stays invariant");
    check(set_forward(plan->root, head_op, count_chain_head_add) &&
              set_forward(plan->root, tail_op, count_chain_tail_mul),
          "find one-trip chain callbacks");
    chain_head_calls = chain_tail_calls = 0;
    Executor executor(outer(plan));
    const Evaluation first = evaluate(executor, .25, 0);
    // sum_i 3 * 2 * (i + 2) * theta = 72 theta
    close(first.value, 18, "one-trip chain value");
    close(first.gradient[0], 72, "one-trip chain gradient");
    check(chain_head_calls == 3 && chain_tail_calls == 3,
          "a one-trip chain runs once per outer trip");
  }
  {
    // A loop-carried read before the write. The first inner trip sees the
    // value set before the inner loop, so the read must not be cached in the
    // inner loop even though that earlier write is invariant in the outer
    // loop.
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), two = scalar(*plan, 2);
    const int three = scalar(*plan, 3), zero = scalar(*plan, 0);
    const int i = plan->body.add_slot(1, false);
    const int j = plan->body.add_slot(1, false);
    const int carried = plan->body.add_slot(1, false);
    const int fresh = plan->body.add_slot(1, false);
    const int term = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node read = call(*plan, OP_MUL, {carried, theta}, term);
    Node write = call(*plan, OP_ADD, {two, three}, fresh);
    const int read_op = read.op, write_op = write.op;
    std::vector<Node> body;
    body.push_back(std::move(read));
    auto acc = accumulate(*plan, result, term);
    for (auto& n : acc) body.push_back(std::move(n));
    body.push_back(std::move(write));
    body.push_back(alias(carried, fresh));
    plan->root = sequence(
        {alias(result, zero),
         counted(
             one, two, i,
             sequence({alias(carried, zero),
                       counted(one, three, j, sequence(std::move(body)))}))});
    plan->outputs = {result};
    plan->prepare();
    check(find_call(plan->root, read_op)->invariant_loop == -1,
          "a loop-carried read before its write is not invariant");
    check(find_call(plan->root, write_op)->invariant_loop == 0,
          "the loop-carried write itself is invariant");
    Executor executor(outer(plan));
    const Evaluation got = evaluate(executor, .25, 0);
    // Each outer trip reads 0, 5 and 5.
    close(got.value, 5, "loop-carried read value");
    close(got.gradient[0], 20, "loop-carried read gradient");
  }
  {
    // An active scalar read whose selector comes from an invariant chain.
    // The read is invariant in the inner loop, but its cached primal would
    // replay as a generic adjoint call instead of a gather, so it is not
    // cached. Its selector still is.
    auto plan = std::make_shared<StructuredLoop>();
    const int base = plan->body.add_slot(3, false);
    const int theta = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), two = scalar(*plan, 2);
    const int three = scalar(*plan, 3), zero = scalar(*plan, 0);
    const int i = plan->body.add_slot(1, false);
    const int j = plan->body.add_slot(1, false);
    const int selector = plan->body.add_slot(1, false);
    const int selected = plan->body.add_slot(1, false);
    const int term = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{base, 0, 0, true}, {theta, 1, 0, true}};
    Node select_call = call(*plan, OP_ADD, {i, zero}, selector);
    Node index = call(*plan, OP_INDEX_DYNAMIC, {base, selector}, selected);
    const int select_op = select_call.op, index_op = index.op;
    attach(*plan, index_op, single_spec(3));
    std::vector<Node> body;
    body.push_back(std::move(select_call));
    body.push_back(std::move(index));
    body.push_back(call(*plan, OP_MUL, {selected, theta}, term));
    plan->root = sequence(
        {alias(result, zero),
         counted(one, two, i,
                 counted(one, three, j,
                         sequence_of(std::move(body),
                                     accumulate(*plan, result, term))))});
    plan->outputs = {result};
    plan->prepare();
    const Node* index_node = find_call(plan->root, index_op);
    check(find_call(plan->root, select_op)->invariant_loop == 1,
          "a gather selector is invariant in the inner loop");
    check(index_node->active && index_node->invariant_loop == -1,
          "an active gather is not cached");
    Executor executor(outer(plan, {3, 1}));
    const double point[] = {10, 20, 30, .5};
    std::copy(std::begin(point), std::end(point), executor.params_data());
    double gradient[4] = {};
    // sum_i 3 * base[i] * theta over i = 1, 2
    close(executor.gradient(gradient), 45, "invariant gather value");
    close(gradient[0], 1.5, "invariant gather gradient of base[1]");
    close(gradient[1], 1.5, "invariant gather gradient of base[2]");
    close(gradient[2], 0, "invariant gather gradient of base[3]");
    close(gradient[3], 90, "invariant gather gradient of theta");
  }
  {
    // A varying reassignment between the invariant write and the read.
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), two = scalar(*plan, 2);
    const int three = scalar(*plan, 3), zero = scalar(*plan, 0);
    const int i = plan->body.add_slot(1, false);
    const int value = plan->body.add_slot(1, false);
    const int fresh = plan->body.add_slot(1, false);
    const int term = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node read = call(*plan, OP_MUL, {value, theta}, term);
    const int read_op = read.op;
    std::vector<Node> body;
    body.push_back(call(*plan, OP_ADD, {two, three}, fresh));
    body.push_back(alias(value, fresh));
    body.push_back(alias(value, i));
    body.push_back(std::move(read));
    plan->root =
        sequence({alias(result, zero),
                  counted(one, three, i,
                          sequence_of(std::move(body),
                                      accumulate(*plan, result, term)))});
    plan->outputs = {result};
    plan->prepare();
    check(find_call(plan->root, read_op)->invariant_loop == -1,
          "a read after a varying reassignment is not invariant");
    Executor executor(outer(plan));
    const Evaluation got = evaluate(executor, .25, 0);
    close(got.value, 1.5, "reassigned read value");
    close(got.gradient[0], 6, "reassigned read gradient");
  }
  {
    // An inner loop that writes the slot after the read: its back edge
    // carries the other value to the next trip.
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), two = scalar(*plan, 2);
    const int three = scalar(*plan, 3), zero = scalar(*plan, 0);
    const int i = plan->body.add_slot(1, false);
    const int k = plan->body.add_slot(1, false);
    const int value = plan->body.add_slot(1, false);
    const int fresh = plan->body.add_slot(1, false);
    const int term = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node read = call(*plan, OP_MUL, {value, theta}, term);
    const int read_op = read.op;
    std::vector<Node> inner;
    inner.push_back(std::move(read));
    auto acc = accumulate(*plan, result, term);
    for (auto& n : acc) inner.push_back(std::move(n));
    inner.push_back(alias(value, k));
    plan->root = sequence(
        {alias(result, zero),
         counted(
             one, two, i,
             sequence({call(*plan, OP_ADD, {two, three}, fresh),
                       alias(value, fresh),
                       counted(one, two, k, sequence(std::move(inner)))}))});
    plan->outputs = {result};
    plan->prepare();
    check(find_call(plan->root, read_op)->invariant_loop == -1,
          "a read that an inner back edge reaches is not invariant");
    Executor executor(outer(plan));
    const Evaluation got = evaluate(executor, .25, 0);
    // Each outer trip reads 5 and then 1.
    close(got.value, 3, "inner back edge value");
    close(got.gradient[0], 12, "inner back edge gradient");
  }
  {
    // A write inside an inner loop does not dominate a read after that loop,
    // which could run zero trips.
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), two = scalar(*plan, 2);
    const int three = scalar(*plan, 3), zero = scalar(*plan, 0);
    const int i = plan->body.add_slot(1, false);
    const int k = plan->body.add_slot(1, false);
    const int fresh = plan->body.add_slot(1, false);
    const int term = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node write = call(*plan, OP_ADD, {two, three}, fresh);
    Node read = call(*plan, OP_MUL, {fresh, theta}, term);
    const int write_op = write.op, read_op = read.op;
    std::vector<Node> body;
    body.push_back(counted(one, two, k, sequence_of({}, [&] {
                             std::vector<Node> v;
                             v.push_back(std::move(write));
                             return v;
                           }())));
    body.push_back(std::move(read));
    plan->root =
        sequence({alias(result, zero),
                  counted(one, three, i,
                          sequence_of(std::move(body),
                                      accumulate(*plan, result, term)))});
    plan->outputs = {result};
    plan->prepare();
    check(find_call(plan->root, write_op)->invariant_loop == 0,
          "a constant write in an inner loop is invariant");
    check(find_call(plan->root, read_op)->invariant_loop == -1,
          "a read after the inner loop that wrote it is not invariant");
    Executor executor(outer(plan));
    const Evaluation got = evaluate(executor, .25, 0);
    close(got.value, 3.75, "inner loop write value");
    close(got.gradient[0], 15, "inner loop write gradient");
  }
}

// An active chain theta * 2 -> 1 / that, both cached, feeds a varying active
// product. Value and gradient must equal Stan's in every bit, through
// recording, replay and a changed point.
static void transitive_active_chain_test() {
  for (int trips : {3, 40}) {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), two = scalar(*plan, 2);
    const int upper = scalar(*plan, trips);
    const int i = plan->body.add_slot(1, false);
    const int scaled = plan->body.add_slot(1, false);
    const int doubled = plan->body.add_slot(1, false);
    const int inverse = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    plan->has_target = true;
    Node doubled_call = call(*plan, OP_MUL, {theta, two}, doubled);
    Node inverse_call = call(*plan, OP_DIV, {one, doubled}, inverse);
    const int doubled_op = doubled_call.op, inverse_op = inverse_call.op;
    plan->root =
        counted(one, upper, i,
                sequence({call(*plan, OP_MUL, {theta, i}, scaled),
                          std::move(doubled_call), std::move(inverse_call),
                          call(*plan, OP_MUL, {scaled, inverse}, result),
                          target(result)}));
    plan->prepare();
    const Node* doubled_node = find_call(plan->root, doubled_op);
    const Node* inverse_node = find_call(plan->root, inverse_op);
    check(doubled_node->active && doubled_node->invariant_loop == 0 &&
              inverse_node->active && inverse_node->invariant_loop == 0,
          "an active chain is invariant");
    check(set_forward(plan->root, inverse_op, count_chain_tail_div),
          "find active chain callback");
    Executor executor(outer(plan));
    for (double point : {0.17, 0.04820923213628131, 1.3}) {
      stan::math::nested_rev_autodiff nested;
      stan::math::var q = point;
      stan::math::accumulator<stan::math::var> sum;
      for (int n = 1; n <= trips; ++n) {
        stan::math::var scaled_ref = q * n;
        stan::math::var doubled_ref = q * 2.0;
        stan::math::var inverse_ref = 1.0 / doubled_ref;
        sum.add(scaled_ref * inverse_ref);
      }
      stan::math::var reference = sum.sum();
      reference.grad();
      for (int repeat = 0; repeat < 2; ++repeat) {
        chain_tail_calls = 0;
        const Evaluation got = evaluate(executor, point, 0);
        check(got.value == reference.val(), "active chain value matches Stan");
        check(got.gradient[0] == q.adj(),
              "active chain gradient matches Stan bitwise");
        check(chain_tail_calls <= 1,
              "an active chain tail computes its primal at most once");
      }
    }
  }
}

static void inplace_import_base_tests() {
  for (int trips : {2, 3}) {
    auto plan = std::make_shared<StructuredLoop>();
    const int base = plan->body.add_slot(3, false);
    const int theta = plan->body.add_slot(1, false);
    const int lower = scalar(*plan, 1);
    const int upper = scalar(*plan, trips);
    const int iterator = plan->body.add_slot(1, false);
    const int rhs = plan->body.add_slot(1, false);
    const int updated = plan->body.add_slot(3, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{base, 0, 0, true}, {theta, 1, 0, true}};
    Node update =
        call(*plan, OP_SET_INDEX_DYNAMIC, {base, iterator, rhs}, updated);
    const int update_op = update.op;
    attach(*plan, update_op, single_spec(3));
    plan->root =
        sequence({counted(lower, upper, iterator,
                          sequence({call(*plan, OP_MUL, {theta, iterator}, rhs),
                                    std::move(update), alias(base, updated)})),
                  call(*plan, OP_SUM_VEC, {base}, result)});
    plan->outputs = {result};
    plan->prepare();
    const Node* update_node = find_call(plan->root, update_op);
    check(update_node && update_node->storage == Node::InPlace,
          "indexed update followed by its alias is in place");
    Executor executor(outer(plan, {3, 1}));
    const double point[] = {10, 20, 30, .5};
    std::copy(std::begin(point), std::end(point), executor.params_data());
    double gradient[4] = {};
    const double value = executor.gradient(gradient);
    close(value, trips == 2 ? 31.5 : 3, "in-place import base value");
    check(
        std::equal(std::begin(point), std::end(point), executor.params_data()),
        "in-place update leaves the parent value untouched");
    const double expected[] = {0, 0, trips == 2 ? 1.0 : 0.0,
                               trips == 2 ? 3.0 : 6.0};
    for (size_t i = 0; i < std::size(expected); ++i)
      close(gradient[i], expected[i], "in-place import base gradient");
  }
}

static void inplace_promotion_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1);
  const int two = scalar(*plan, 2);
  const int inactive_rhs = scalar(*plan, 7);
  const int base = plan->body.add_slot(3, false);
  plan->fills.push_back({base, {10, 20, 30}});
  const int current = plan->body.add_slot(3, false);
  const int updated1 = plan->body.add_slot(3, false);
  const int updated2 = plan->body.add_slot(3, false);
  const int observed1 = plan->body.add_slot(1, false);
  const int observed2 = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node update1 =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, one, inactive_rhs}, updated1);
  Node update2 =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, two, theta}, updated2);
  const int update_ops[] = {update1.op, update2.op};
  attach(*plan, update1.op, single_spec(3));
  attach(*plan, update2.op, single_spec(3));
  plan->root = sequence(
      {alias(current, base), std::move(update1), alias(current, updated1),
       call(*plan, OP_SUM_VEC, {current}, observed1), std::move(update2),
       alias(current, updated2), call(*plan, OP_SUM_VEC, {current}, observed2),
       call(*plan, OP_SUM_VEC, {current}, result)});
  plan->outputs = {result};
  plan->prepare();
  for (int op : update_ops) {
    const Node* node = find_call(plan->root, op);
    check(node && node->storage == Node::InPlace,
          "promotion plan updates are in place");
  }
  const Node* first = find_call(plan->root, update_ops[0]);
  const Node* second = find_call(plan->root, update_ops[1]);
  check(first && first->active && second && second->active,
        "static activity covers every update of an active container");
  Executor executor(outer(plan));
  const Evaluation result_value = evaluate(executor, .25, 0);
  close(result_value.value, 37.25, "promoted in-place value");
  close(result_value.gradient[0], 1, "promoted in-place gradient");
}

static void inplace_duplicate_position_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int beta = plan->body.add_slot(1, false);
  const int base = plan->body.add_slot(4, false);
  plan->fills.push_back({base, {1, 2, 3, 4}});
  const int current = plan->body.add_slot(4, false);
  const int selectors = plan->body.add_slot(2, false);
  plan->fills.push_back({selectors, {2, 2}});
  const int rhs = plan->body.add_slot(2, false);
  const int updated = plan->body.add_slot(4, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}, {beta, 1, 0, true}};
  auto spec = std::make_shared<DynamicIndexSpec>();
  spec->axes = {{DynamicIndexSpec::Axis::Multi, 4, 1, 2, 0}};
  spec->selected_size = 2;
  Node update =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, selectors, rhs}, updated);
  const int update_op = update.op;
  attach(*plan, update_op, spec);
  plan->root = sequence({alias(current, base),
                         call(*plan, OP_CONCAT2, {theta, beta}, rhs),
                         std::move(update), alias(current, updated),
                         call(*plan, OP_SUM_VEC, {current}, result)});
  plan->outputs = {result};
  plan->prepare();
  const Node* node = find_call(plan->root, update_op);
  check(node && node->storage == Node::InPlace,
        "duplicate-position update is in place");
  Executor executor(outer(plan));
  const Evaluation result_value = evaluate(executor, .25, .75);
  close(result_value.value, 8.75, "duplicate positions keep the last write");
  close(result_value.gradient[0], 0,
        "earlier duplicate write receives no adjoint");
  close(result_value.gradient[1], 1, "last duplicate write receives adjoint");
}

static void inplace_lifo_undo_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const int base = plan->body.add_slot(3, false);
  const int theta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int squares = plan->body.add_slot(3, false);
  const int sum = plan->body.add_slot(1, false);
  const int total = plan->body.add_slot(1, false);
  const int next = plan->body.add_slot(1, false);
  const int rhs = plan->body.add_slot(1, false);
  const int updated = plan->body.add_slot(3, false);
  plan->imports = {{base, 0, 0, true}, {theta, 1, 0, true}};
  Node update =
      call(*plan, OP_SET_INDEX_DYNAMIC, {base, iterator, rhs}, updated);
  attach(*plan, update.op, single_spec(3));
  plan->root =
      sequence({alias(total, zero),
                counted(lower, upper, iterator,
                        sequence({call(*plan, OP_SQUARE, {base}, squares),
                                  call(*plan, OP_SUM_VEC, {squares}, sum),
                                  call(*plan, OP_ADD, {total, sum}, next),
                                  alias(total, next),
                                  call(*plan, OP_MUL, {theta, iterator}, rhs),
                                  std::move(update), alias(base, updated)}))});
  plan->outputs = {total};
  plan->prepare();
  Executor executor(outer(plan, {3, 1}));
  const double point[] = {1, 2, 3, .5};
  std::copy(std::begin(point), std::end(point), executor.params_data());
  double gradient[4] = {};
  close(executor.gradient(gradient), 37.5,
        "reads before in-place writes value");
  const double expected[] = {2, 8, 18, 6};
  for (size_t i = 0; i < std::size(expected); ++i)
    close(gradient[i], expected[i],
          "LIFO undo restores the values each backward saw");
}

static std::shared_ptr<StructuredLoop> recurrence(int trips) {
  auto plan = std::make_shared<StructuredLoop>();
  for (int i = 0; i < 7; ++i) plan->body.add_slot(1, false);
  plan->imports = {{0, 0, 0, true}, {1, 1, 0, true}};
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, trips);
  plan->root = sequence(
      {alias(2, 0),
       counted(lower, upper, 3,
               sequence({call(*plan, OP_MUL, {2, 1}, 4),
                         call(*plan, OP_ADD, {4, 0}, 5),
                         call(*plan, OP_TANHV, {5}, 6), alias(2, 6)}))});
  plan->outputs = {2};
  plan->prepare();
  return plan;
}

static void runtime_trip_tests() {
  for (int trips : {0, 1, 8}) {
    auto plan = recurrence(trips);
    check(plan->node_count < 16, "loop code size is independent of trips");
    Executor executor(outer(plan));
    for (const auto& point :
         std::vector<std::pair<double, double>>{{.1, .7}, {-.2, .3}}) {
      executor.params_data()[0] = point.first;
      executor.params_data()[1] = point.second;
      double gradient[2];
      const double value = executor.gradient(gradient);

      stan::math::nested_rev_autodiff nested;
      stan::math::var theta = point.first;
      stan::math::var beta = point.second;
      stan::math::var state = theta;
      for (int i = 0; i < trips; ++i)
        state = stan::math::tanh(state * beta + theta);
      state.grad();
      close(value, state.val(), "zero/one/many trip value");
      close(gradient[0], theta.adj(), "zero/one/many theta gradient");
      close(gradient[1], beta.adj(), "zero/one/many beta gradient");
    }
  }
}

static void import_reference_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const int left = plan->body.add_slot(1, false);
  const int right = plan->body.add_slot(1, false);
  const int repeated = plan->body.add_slot(1, false);
  const int product = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {
      {repeated, 0, 1, true}, {left, 1, 2, true}, {right, 0, 1, true}};
  plan->root = sequence({call(*plan, OP_MUL, {left, right}, product),
                         call(*plan, OP_ADD, {product, repeated}, result)});
  plan->outputs = {result};
  plan->prepare();
  Executor executor(outer(plan, {3, 3}));
  const double point[] = {1, 2, 3, 4, 5, 6};
  std::copy(std::begin(point), std::end(point), executor.params_data());
  double gradient[6] = {};
  close(executor.gradient(gradient), 14, "import ordinals preserve value");
  const double expected[] = {0, 7, 0, 0, 0, 2};
  for (size_t i = 0; i < std::size(expected); ++i)
    close(gradient[i], expected[i], "import ordinals preserve outer gradient");
}

static std::string fixture_mir(const std::string& name) {
  std::ifstream input("tests/fixtures/" + name + ".mir");
  check(bool(input), "generated MIR fixture is readable");
  std::ostringstream text;
  text << input.rdbuf();
  return text.str();
}

enum class Mode { Auto, Off, Prefer, Force };

static CompiledModel compile_fixture(const std::string& name, DataMap data,
                                     Mode mode) {
  if (mode == Mode::Auto)
    test_unsetenv("STANLI_STRUCTURED_LOOPS");
  else
    test_setenv("STANLI_STRUCTURED_LOOPS", mode == Mode::Off      ? "0"
                                           : mode == Mode::Prefer ? "1"
                                                                  : "force");
  return compile_model(fixture_mir(name), data);
}

static CompiledModel compile_fixture(const std::string& name, int trips,
                                     Mode mode) {
  DataMap data;
  data.set_int("N", trips);
  return compile_fixture(name, std::move(data), mode);
}

static DataMap observed_data(int trips) {
  DataMap data;
  data.set_int("N", trips);
  std::vector<double> y(static_cast<size_t>(trips));
  for (int n = 0; n < trips; ++n) y[static_cast<size_t>(n)] = 2 * std::sin(n);
  data.set_real_array("y", std::move(y));
  return data;
}

static const StructuredLoop* retained(const CompiledModel& model) {
  for (const auto& op : model.graph.ops)
    if (op.opcode == OP_LOOP)
      return static_cast<const StructuredLoop*>(op.udata);
  return nullptr;
}

static bool has_kind(const Node& node, Node::Kind kind) {
  if (node.kind == kind) return true;
  for (const auto& child : node.children)
    if (has_kind(child, kind)) return true;
  return false;
}

static void check_native_only(const StructuredLoop& plan, const char* name) {
  for (const auto& op : plan.body.ops) check(op.opcode != OP_ISLAND, name);
}

static void compare_gradients(const CompiledModel& native,
                              const CompiledModel& legacy,
                              const std::vector<std::vector<double>>& points,
                              const char* value_name,
                              const char* gradient_name) {
  check(native.n_unconstrained == legacy.n_unconstrained,
        "differential parameter count");
  Executor a(native.graph), b(legacy.graph);
  native.bind(a);
  legacy.bind(b);
  std::vector<double> ga(static_cast<size_t>(native.n_unconstrained));
  std::vector<double> gb(static_cast<size_t>(legacy.n_unconstrained));
  for (const auto& point : points) {
    check(point.size() == ga.size(), "differential point width");
    std::copy(point.begin(), point.end(), a.params_data());
    std::copy(point.begin(), point.end(), b.params_data());
    close(a.gradient(ga.data()), b.gradient(gb.data()), value_name);
    for (size_t i = 0; i < ga.size(); ++i) close(ga[i], gb[i], gradient_name);
  }
}

static bool same_graph_shape(const Graph& a, const Graph& b) {
  if (a.slots.size() != b.slots.size() || a.ops.size() != b.ops.size() ||
      a.result_slot != b.result_slot ||
      a.integer_storage_size() != b.integer_storage_size())
    return false;
  for (size_t i = 0; i < a.slots.size(); ++i)
    if (a.slots[i].offset != b.slots[i].offset ||
        a.slots[i].len != b.slots[i].len ||
        a.slots[i].is_param != b.slots[i].is_param)
      return false;
  for (size_t i = 0; i < a.ops.size(); ++i) {
    const auto& x = a.ops[i];
    const auto& y = b.ops[i];
    if (x.opcode != y.opcode || x.variant != y.variant || x.out != y.out ||
        x.out2 != y.out2 || x.n_in != y.n_in || x.n_idata != y.n_idata ||
        bool(x.udata) != bool(y.udata))
      return false;
    for (int input = 0; input < x.n_in; ++input)
      if (x.in[input] != y.in[input]) return false;
    for (int64_t data = 0; data < x.n_idata; ++data)
      if (x.idata[data] != y.idata[data]) return false;
  }
  return true;
}

static void forced_control_tests() {
  const auto nested = compile_fixture("structured_nested", 5, Mode::Force);
  const auto nested_legacy = compile_fixture("structured_nested", 5, Mode::Off);
  const StructuredLoop* nested_plan = retained(nested);
  check(nested_plan != nullptr, "forced nested control retains OP_LOOP");
  if (nested_plan) {
    check(has_kind(nested_plan->root, Node::For), "native nested for");
    check(has_kind(nested_plan->root, Node::While), "native nested while");
    check(has_kind(nested_plan->root, Node::If), "native nested if");
    check_native_only(*nested_plan, "nested body has no replay op");
  }
  compare_gradients(nested, nested_legacy, {{.1, .7}, {-.2, .3}, {0, .5}},
                    "nested target parity", "nested gradient parity");

  const auto exits = compile_fixture("structured_exits", 6, Mode::Force);
  const auto exits_legacy = compile_fixture("structured_exits", 6, Mode::Off);
  const StructuredLoop* exits_plan = retained(exits);
  check(exits_plan != nullptr, "forced exits retain OP_LOOP");
  if (exits_plan) {
    check(has_kind(exits_plan->root, Node::For), "native nested counted loop");
    check(has_kind(exits_plan->root, Node::Break), "native break");
    check(has_kind(exits_plan->root, Node::Continue), "native continue");
    check_native_only(*exits_plan, "exit body has no replay op");
  }
  compare_gradients(exits, exits_legacy, {{.1, .7}, {-.2, .3}},
                    "exit target parity", "exit gradient parity");

  const auto counted = compile_fixture("structured_counted", 4, Mode::Force);
  const auto counted_legacy =
      compile_fixture("structured_counted", 4, Mode::Off);
  check(retained(counted) != nullptr, "forced counted loop retains OP_LOOP");
  compare_gradients(counted, counted_legacy, {{.1, .7}, {-.2, .3}, {0, .5}},
                    "counted-iterator target parity",
                    "counted-iterator gradient parity");
}

static std::vector<double> iterator_forward_values;
static std::vector<double> iterator_reverse_values;
static std::vector<std::array<double, 6>> range_update_reverse_values;
static bool iterator_throw_once = false;
static int duplicate_site_backward_calls = 0;

static void trace_iterator_forward(KernelCtx& context) {
  iterator_forward_values.push_back(context.in[1].data[0]);
  if (iterator_throw_once && context.in[1].data[0] == 0) {
    iterator_throw_once = false;
    throw std::runtime_error("injected iterator callback failure");
  }
  find_kernel(OP_MUL)->forward(context);
}

static void trace_iterator_backward(KernelCtx& context) {
  iterator_reverse_values.push_back(context.in[1].data[0]);
  find_kernel(OP_MUL)->backward(context);
}

static void duplicate_site_backward(KernelCtx& context) {
  ++duplicate_site_backward_calls;
  find_kernel(OP_MUL)->backward(context);
}

static void trace_range_sum_backward(KernelCtx& context) {
  std::array<double, 6> values{};
  std::copy_n(context.in[0].data, values.size(), values.data());
  range_update_reverse_values.push_back(values);
  find_kernel(OP_SUM_VEC)->backward(context);
}

static std::shared_ptr<StructuredLoop> iterator_history_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, -1);
  const int upper = scalar(*plan, 1);
  const int iterator = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int result = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node multiply = call(*plan, OP_MUL, {theta, iterator}, term);
  const int multiply_op = multiply.op;
  plan->root =
      sequence({alias(result, zero),
                counted(lower, upper, iterator,
                        sequence({std::move(multiply),
                                  call(*plan, OP_ADD, {result, term}, next),
                                  alias(result, next)}))});
  plan->outputs = {result};
  prepare_kernels(*plan);
  check(set_forward(plan->root, multiply_op, trace_iterator_forward) &&
            set_backward(plan->root, multiply_op, trace_iterator_backward),
        "find iterator trace callbacks");
  return plan;
}

static std::shared_ptr<StructuredLoop> iterator_escape_plan(
    int32_t lower_value, int32_t upper_value) {
  auto plan = std::make_shared<StructuredLoop>();
  const int lower = scalar(*plan, lower_value);
  const int upper = scalar(*plan, upper_value);
  const int iterator = plan->body.add_slot(1, false);
  const int initial = scalar(*plan, 7);
  const int result = plan->body.add_slot(1, false);
  plan->root =
      sequence({alias(result, initial),
                counted(lower, upper, iterator, alias(result, iterator))});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> iterator_target_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  plan->root = counted(lower, upper, iterator, target(iterator));
  plan->has_target = true;
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> nested_iterator_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int two = scalar(*plan, 2);
  const int outer_iterator = plan->body.add_slot(1, false);
  const int inner_iterator = plan->body.add_slot(1, false);
  const int sum = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  plan->root = sequence(
      {alias(result, zero),
       counted(zero, two, outer_iterator,
               counted(zero, outer_iterator, inner_iterator,
                       sequence({call(*plan, OP_ADD,
                                      {outer_iterator, inner_iterator}, sum),
                                 call(*plan, OP_MUL, {theta, sum}, term),
                                 call(*plan, OP_ADD, {result, term}, next),
                                 alias(result, next)})))});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> iterator_update_plan(
    bool direct = false, bool separate_extent = false) {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int extent = scalar(*plan, 3);
  const int base = plan->body.add_slot(3, false);
  plan->fills.push_back({base, {10, 20, 30}});
  const int current = plan->body.add_slot(3, false);
  const int rhs = plan->body.add_slot(1, false);
  const int updated = plan->body.add_slot(3, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  auto spec = single_spec(3);
  spec->input_count = direct ? (separate_extent ? 4 : 3) : 0;
  spec->rhs_input = direct ? spec->input_count - 1 : -1;
  if (separate_extent) {
    spec->axes[0].extent_input = 2;
    spec->axes[0].extent_input_offset = 0;
  }
  Node update = separate_extent
                    ? call(*plan, OP_SET_INDEX_DYNAMIC,
                           {current, iterator, extent, rhs}, updated)
                    : call(*plan, OP_SET_INDEX_DYNAMIC,
                           {current, iterator, rhs}, updated);
  attach(*plan, update.op, spec);
  plan->root =
      sequence({alias(current, base),
                counted(lower, upper, iterator,
                        sequence({call(*plan, OP_MUL, {theta, iterator}, rhs),
                                  std::move(update), alias(current, updated)})),
                call(*plan, OP_SUM_VEC, {current}, result)});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> range_update_plan(
    bool direct = false, bool separate_extent = false) {
  auto plan = std::make_shared<StructuredLoop>();
  const int base = plan->body.add_slot(6, false);
  const int theta = plan->body.add_slot(1, false);
  const int beta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int selector = scalar(*plan, 1);
  const int extent = scalar(*plan, 6);
  const int weights = plan->body.add_slot(6, false);
  plan->fills.push_back({weights, {1, 2, 4, 8, 16, 32}});
  const int current = plan->body.add_slot(6, false);
  const int theta_term = plan->body.add_slot(1, false);
  const int beta_term = plan->body.add_slot(1, false);
  const int rhs = plan->body.add_slot(2, false);
  const int updated = plan->body.add_slot(6, false);
  const int zero_selector = plan->body.add_slot(2, false);
  plan->fills.push_back({zero_selector, {1, 0}});
  const int zero_updated = plan->body.add_slot(6, false);
  const int observed = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{base, 0, 0, true}, {theta, 1, 0, true}, {beta, 2, 0, true}};

  auto spec = std::make_shared<DynamicIndexSpec>();
  spec->axes = {{DynamicIndexSpec::Axis::Range, 6, 1, 2, 0}};
  spec->selected_size = 2;
  spec->input_count = direct ? (separate_extent ? 4 : 3) : 0;
  spec->rhs_input = direct ? spec->input_count - 1 : -1;
  if (separate_extent) {
    spec->axes[0].extent_input = 2;
    spec->axes[0].extent_input_offset = 0;
  }
  Node update = separate_extent
                    ? call(*plan, OP_SET_INDEX_DYNAMIC,
                           {current, selector, extent, rhs}, updated)
                    : call(*plan, OP_SET_INDEX_DYNAMIC,
                           {current, selector, rhs}, updated);
  attach(*plan, update.op, spec);
  auto zero_spec = std::make_shared<DynamicIndexSpec>();
  zero_spec->axes = {{DynamicIndexSpec::Axis::Range, 6, 1, 2, 0}};
  zero_spec->axes[0].count_input_offset = 1;
  zero_spec->selected_size = 2;
  Node zero_update = call(*plan, OP_SET_INDEX_DYNAMIC,
                          {current, zero_selector, rhs}, zero_updated);
  attach(*plan, zero_update.op, zero_spec);
  Node observe = call(*plan, OP_SUM_VEC, {current}, observed);
  const int observe_op = observe.op;
  plan->root = sequence(
      {alias(current, base),
       counted(lower, upper, iterator,
               sequence({call(*plan, OP_MUL, {theta, iterator}, theta_term),
                         call(*plan, OP_MUL, {beta, iterator}, beta_term),
                         call(*plan, OP_CONCAT2, {theta_term, beta_term}, rhs),
                         std::move(update), alias(current, updated),
                         std::move(observe)})),
       std::move(zero_update), alias(current, zero_updated),
       call(*plan, OP_DOT, {current, weights}, result)});
  plan->outputs = {result};
  plan->prepare();
  check(set_backward(plan->root, observe_op, trace_range_sum_backward),
        "find ordered range observer");
  return plan;
}

static std::shared_ptr<StructuredLoop> inactive_range_update_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int base = plan->body.add_slot(16, false);
  plan->fills.push_back(
      {base, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}});
  const int current = plan->body.add_slot(16, false);
  const int selector = scalar(*plan, 1);
  const int rhs = plan->body.add_slot(2, false);
  plan->fills.push_back({rhs, {10, 20}});
  const int updated = plan->body.add_slot(16, false);
  const int total = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  auto spec = std::make_shared<DynamicIndexSpec>();
  spec->axes = {{DynamicIndexSpec::Axis::Range, 16, 1, 2, 0}};
  spec->selected_size = 2;
  Node update =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, selector, rhs}, updated);
  attach(*plan, update.op, spec);
  plan->root =
      sequence({alias(current, base),
                counted(lower, upper, iterator,
                        sequence({std::move(update), alias(current, updated)})),
                call(*plan, OP_SUM_VEC, {current}, total),
                call(*plan, OP_MUL, {theta, total}, result)});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> aliased_update_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1);
  const int two = scalar(*plan, 2);
  const int three = scalar(*plan, 3);
  const int base = plan->body.add_slot(3, false);
  plan->fills.push_back({base, {10, 20, 30}});
  const int current = plan->body.add_slot(3, false);
  const int snapshot1 = plan->body.add_slot(3, false);
  const int snapshot2 = plan->body.add_slot(3, false);
  const int rhs1 = plan->body.add_slot(1, false);
  const int rhs2 = plan->body.add_slot(1, false);
  const int rhs3 = plan->body.add_slot(1, false);
  const int updated1 = plan->body.add_slot(3, false);
  const int updated2 = plan->body.add_slot(3, false);
  const int updated3 = plan->body.add_slot(3, false);
  const int observed1 = plan->body.add_slot(1, false);
  const int observed2 = plan->body.add_slot(1, false);
  const int observed3 = plan->body.add_slot(1, false);
  const int snapshot_sum1 = plan->body.add_slot(1, false);
  const int snapshot_sum2 = plan->body.add_slot(1, false);
  const int current_sum = plan->body.add_slot(1, false);
  const int snapshot_total = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node update1 =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, one, rhs1}, updated1);
  Node update2 =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, two, rhs2}, updated2);
  Node update3 =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, three, rhs3}, updated3);
  for (int op : {update1.op, update2.op, update3.op})
    attach(*plan, op, single_spec(3));
  plan->root = sequence(
      {alias(current, base),
       call(*plan, OP_MUL, {theta, one}, rhs1),
       std::move(update1),
       alias(current, updated1),
       call(*plan, OP_SUM_VEC, {current}, observed1),
       alias(snapshot1, current),
       alias(snapshot2, current),
       call(*plan, OP_MUL, {theta, two}, rhs2),
       std::move(update2),
       alias(current, updated2),
       call(*plan, OP_SUM_VEC, {current}, observed2),
       call(*plan, OP_MUL, {theta, three}, rhs3),
       std::move(update3),
       alias(current, updated3),
       call(*plan, OP_SUM_VEC, {current}, observed3),
       call(*plan, OP_SUM_VEC, {snapshot1}, snapshot_sum1),
       call(*plan, OP_SUM_VEC, {snapshot2}, snapshot_sum2),
       call(*plan, OP_SUM_VEC, {current}, current_sum),
       call(*plan, OP_ADD, {snapshot_sum1, snapshot_sum2}, snapshot_total),
       call(*plan, OP_ADD, {snapshot_total, current_sum}, result)});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> loop_aliased_update_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int base = plan->body.add_slot(3, false);
  plan->fills.push_back({base, {10, 20, 30}});
  const int current = plan->body.add_slot(3, false);
  const int snapshot = plan->body.add_slot(3, false);
  const int rhs = plan->body.add_slot(1, false);
  const int updated = plan->body.add_slot(3, false);
  const int observed = plan->body.add_slot(1, false);
  const int first = plan->body.add_slot(1, false);
  const int snapshot_sum = plan->body.add_slot(1, false);
  const int current_sum = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node update =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, iterator, rhs}, updated);
  attach(*plan, update.op, single_spec(3));
  Node is_first = call(*plan, OP_COMPARE, {iterator, lower}, first);
  plan->body.ops[static_cast<size_t>(is_first.op)].variant = 4;
  plan->root = sequence(
      {alias(current, base),
       counted(
           lower, upper, iterator,
           sequence({call(*plan, OP_MUL, {theta, iterator}, rhs),
                     std::move(update), alias(current, updated),
                     call(*plan, OP_SUM_VEC, {current}, observed),
                     std::move(is_first),
                     branch(first, alias(snapshot, current), sequence({}))})),
       call(*plan, OP_SUM_VEC, {snapshot}, snapshot_sum),
       call(*plan, OP_SUM_VEC, {current}, current_sum),
       call(*plan, OP_ADD, {snapshot_sum, current_sum}, result)});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> duplicate_node_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int beta = plan->body.add_slot(1, false);
  const int product = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}, {beta, 1, 0, true}};
  Node first = call(*plan, OP_MUL, {theta, beta}, product);
  Node second = first;
  plan->root = sequence({std::move(first), std::move(second)});
  plan->outputs = {product};
  check(throws<std::invalid_argument>([&] { plan->prepare(); }),
        "duplicate output slots are rejected");
  const int second_product = plan->body.add_slot(1, false);
  Node replacement = call(*plan, OP_MUL, {theta, beta}, second_product);
  plan->root = sequence(
      {call(*plan, OP_MUL, {theta, beta}, product), std::move(replacement)});
  plan->outputs = {second_product};
  prepare_kernels(*plan);
  plan->root.children[1].backward = duplicate_site_backward;
  return plan;
}

static void iterator_history_tests() {
  iterator_forward_values.clear();
  iterator_reverse_values.clear();
  Executor history(outer(iterator_history_plan()));
  const Evaluation traced = evaluate(history, .25, 0);
  close(traced.value, 0, "iterator history value");
  close(traced.gradient[0], 0, "iterator history theta gradient");
  check(iterator_forward_values == std::vector<double>({-1, 0, 1}),
        "iterator forward values are exact");
  check(iterator_reverse_values == std::vector<double>({1, 0, -1}),
        "iterator reverse values preserve history");

  Executor retry(outer(iterator_history_plan()));
  iterator_throw_once = true;
  check(throws<std::runtime_error>([&] { (void)evaluate(retry, .25, 0); },
                                   "injected iterator callback failure"),
        "forward preserves a callback exception");
  iterator_forward_values.clear();
  iterator_reverse_values.clear();
  const Evaluation retried = evaluate(retry, .25, 0);
  close(retried.value, traced.value, "retry after failure value");
  close(retried.gradient[0], traced.gradient[0],
        "retry after failure theta gradient");
  check(iterator_forward_values == std::vector<double>({-1, 0, 1}) &&
            iterator_reverse_values == std::vector<double>({1, 0, -1}),
        "retry rebuilds historical values");

  for (const auto& bounds : std::vector<std::pair<int32_t, int32_t>>{
           {std::numeric_limits<int32_t>::min(),
            std::numeric_limits<int32_t>::min() + 1},
           {std::numeric_limits<int32_t>::max() - 1,
            std::numeric_limits<int32_t>::max()},
           {1, 0}}) {
    Executor escaped(outer(iterator_escape_plan(bounds.first, bounds.second)));
    const Evaluation result = evaluate(escaped, 0, 0);
    const double expected = bounds.second >= bounds.first ? bounds.second : 7;
    close(result.value, expected, "iterator boundary escape value");
    close(result.gradient[0], 0, "iterator boundary escape theta gradient");
  }

  Executor targeted(outer(iterator_target_plan()));
  const Evaluation target_result = evaluate(targeted, 0, 0);
  close(target_result.value, 6, "iterator target keeps reached values");
  close(target_result.gradient[0], 0, "iterator target theta gradient");

  Executor nested(outer(nested_iterator_plan()));
  const Evaluation nested_result = evaluate(nested, .25, 0);
  close(nested_result.value, 3, "nested iterator value");
  close(nested_result.gradient[0], 12, "nested iterator theta gradient");
  close(nested_result.gradient[1], 0, "nested iterator beta gradient");

  Executor update(outer(iterator_update_plan()));
  const Evaluation updated = evaluate(update, .25, 0);
  close(updated.value, 1.5, "iterator update value");
  close(updated.gradient[0], 6, "iterator update theta gradient");
  close(updated.gradient[1], 0, "iterator update beta gradient");
  Executor direct_update(outer(iterator_update_plan(true)));
  Executor extent_update(outer(iterator_update_plan(true, true)));
  const Evaluation direct = evaluate(direct_update, .25, 0);
  const Evaluation extent = evaluate(extent_update, .25, 0);
  check(std::memcmp(&updated, &direct, sizeof(Evaluation)) == 0 &&
            std::memcmp(&updated, &extent, sizeof(Evaluation)) == 0,
        "direct-input updates match the packed update bitwise");
  const Evaluation repeated = evaluate(update, .25, 0);
  check(std::memcmp(&updated, &repeated, sizeof(Evaluation)) == 0,
        "in-place update resets between evaluations");

  struct RangeEvaluation {
    double value = 0;
    double gradient[8] = {};
    std::vector<std::array<double, 6>> reverse_values;
  };
  const auto run_range = [](bool direct, bool separate_extent) {
    range_update_reverse_values.clear();
    Executor executor(
        outer(range_update_plan(direct, separate_extent), {6, 1, 1}));
    const double point[] = {10, 20, 30, 40, 50, 60, .25, -.5};
    std::copy(std::begin(point), std::end(point), executor.params_data());
    RangeEvaluation result;
    result.value = executor.gradient(result.gradient);
    result.reverse_values = range_update_reverse_values;
    return result;
  };
  const RangeEvaluation packed = run_range(false, false);
  const RangeEvaluation direct_range = run_range(true, true);
  check(std::memcmp(&packed.value, &direct_range.value, sizeof(double)) == 0 &&
            std::memcmp(packed.gradient, direct_range.gradient,
                        sizeof(packed.gradient)) == 0,
        "multi-descriptor range update matches packed bitwise");
  close(packed.value, 3157.75, "ordered range update result");
  const double expected_gradient[] = {0, 0, 4, 8, 16, 32, 3, 6};
  for (size_t i = 0; i < std::size(expected_gradient); ++i)
    close(packed.gradient[i], expected_gradient[i],
          "ordered range update gradient");
  const std::vector<std::array<double, 6>> expected_reverse = {
      {{.75, -1.5, 30, 40, 50, 60}},
      {{.5, -1, 30, 40, 50, 60}},
      {{.25, -.5, 30, 40, 50, 60}},
  };
  check(packed.reverse_values == expected_reverse &&
            direct_range.reverse_values == expected_reverse,
        "range update restores historical primals in LIFO order");

  Executor inactive(outer(inactive_range_update_plan()));
  const Evaluation inactive_result = evaluate(inactive, .25, 0);
  close(inactive_result.value, 40.75, "inactive range update result");
  close(inactive_result.gradient[0], 163, "inactive range update gradient");

  Executor aliased(outer(aliased_update_plan()));
  const Evaluation aliased_result = evaluate(aliased, .25, 0);
  close(aliased_result.value, 102, "outgoing aliases preserve snapshot values");
  close(aliased_result.gradient[0], 8,
        "outgoing aliases preserve snapshot gradients");

  Executor loop_aliased(outer(loop_aliased_update_plan()));
  const Evaluation loop_aliased_result = evaluate(loop_aliased, .25, 0);
  close(loop_aliased_result.value, 51.75,
        "loop-backedge alias preserves snapshot value");
  close(loop_aliased_result.gradient[0], 7,
        "loop-backedge alias preserves snapshot gradient");

  duplicate_site_backward_calls = 0;
  Executor duplicate(outer(duplicate_node_plan()));
  const Evaluation duplicate_result = evaluate(duplicate, 2, 3);
  close(duplicate_result.value, 6, "duplicate operation value");
  close(duplicate_result.gradient[0], 3, "duplicate operation theta gradient");
  close(duplicate_result.gradient[1], 2, "duplicate operation beta gradient");
  check(duplicate_site_backward_calls == 1,
        "reverse resolves the exact duplicate operation node");
}

static std::shared_ptr<StructuredLoop> scalar_index_loop_plan(bool direct) {
  auto plan = std::make_shared<StructuredLoop>();
  const int base = plan->body.add_slot(3, false);
  const int theta = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1);
  const int three = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int selected = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int total = plan->body.add_slot(1, false);
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{base, 0, 1, true}, {theta, 1, 0, true}};
  auto spec = single_spec(3);
  spec->input_count = direct ? 2 : 0;
  Node index = call(*plan, OP_INDEX_DYNAMIC, {base, iterator}, selected);
  attach(*plan, index.op, spec);
  plan->root =
      sequence({alias(total, zero),
                counted(one, three, iterator,
                        sequence({std::move(index),
                                  call(*plan, OP_MUL, {selected, theta}, term),
                                  call(*plan, OP_ADD, {total, term}, next),
                                  alias(total, next)}))});
  plan->outputs = {total};
  plan->prepare();
  return plan;
}

static void routed_add_backward(KernelCtx& context) {
  find_kernel(OP_ADD)->backward(context);
}

// Select the same element on every trip. The selector is refreshed by an
// alias at the end of each trip, after the read, so the read sees a
// loop-carried value and is not loop-invariant. The ADD consumer's backward
// routes adjoints without rereading the selected primal.
static std::shared_ptr<StructuredLoop> repeated_index_retention_plan(
    bool alias_selected = false, bool replace_consumer_after_prepare = false) {
  auto plan = std::make_shared<StructuredLoop>();
  const int base = plan->body.add_slot(1, false);
  const int theta = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1);
  const int eight = scalar(*plan, 8);
  const int iterator = plan->body.add_slot(1, false);
  const int selector = plan->body.add_slot(1, false);
  const int selected = plan->body.add_slot(1, false);
  const int held = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  plan->imports = {{base, 0, 0, true}, {theta, 1, 0, true}};
  Node index = call(*plan, OP_INDEX_DYNAMIC, {base, selector}, selected);
  const int index_op = index.op;
  attach(*plan, index.op, single_spec(1));
  Node consume =
      call(*plan, OP_ADD, {alias_selected ? held : selected, theta}, term);
  const int consume_op = consume.op;
  std::vector<Node> body;
  body.push_back(std::move(index));
  if (alias_selected) body.push_back(alias(held, selected));
  body.push_back(std::move(consume));
  body.push_back(target(term));
  body.push_back(alias(selector, one));
  plan->root =
      sequence({alias(selector, one),
                counted(one, eight, iterator, sequence(std::move(body)))});
  plan->has_target = true;
  prepare_kernels(*plan);
  Node* indexed = find_call(plan->root, index_op);
  check(indexed && indexed->reuse_primal_output == !alias_selected,
        alias_selected ? "alias keeps indexed primal retained"
                       : "repeated index reuses one primal workspace");
  if (replace_consumer_after_prepare)
    check(set_backward(plan->root, consume_op, routed_add_backward),
          "replace retention consumer backward");
  return plan;
}

static void primal_retention_tests() {
  test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
  Executor executor(outer(repeated_index_retention_plan(), {1, 1}));
  test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
  executor.params_data()[0] = 2;
  executor.params_data()[1] = .5;
  double gradient[2] = {};
  stanli_test::StdoutCapture captured(stderr);
  close(executor.gradient(gradient), 20,
        "repeated index retained-primal result");
  executor.params_data()[0] = 3;
  close(executor.gradient(gradient), 28,
        "reused primals refresh on next evaluation");
  const std::string diagnostics = captured.finish();
  check(diagnostics.find("reused_primal_cells=8") != std::string::npos,
        "repeated index saves eight arena cells");
  close(gradient[0], 8, "repeated index scatter accumulation");
  close(gradient[1], 8, "value-free consumer adjoint accumulation");

  Executor aliased(outer(repeated_index_retention_plan(true), {1, 1}));
  aliased.params_data()[0] = 2;
  aliased.params_data()[1] = .5;
  std::fill(std::begin(gradient), std::end(gradient), 0.0);
  close(aliased.gradient(gradient), 20, "aliased indexed primal result");
  close(gradient[0], 8, "aliased indexed primal gradient");

  // The plan was proved with the registered ADD backward, then mutated to a
  // private callback. Runtime identity validation must disable workspace
  // reuse while preserving the answer.
  test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
  Executor replaced(outer(repeated_index_retention_plan(false, true), {1, 1}));
  test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
  replaced.params_data()[0] = 2;
  replaced.params_data()[1] = .5;
  std::fill(std::begin(gradient), std::end(gradient), 0.0);
  stanli_test::StdoutCapture fallback_captured(stderr);
  close(replaced.gradient(gradient), 20,
        "replaced consumer falls back to retained primals");
  replaced.params_data()[0] = 3;
  close(replaced.gradient(gradient), 28,
        "fallback refreshes on next evaluation");
  const std::string fallback_diagnostics = fallback_captured.finish();
  check(fallback_diagnostics.find("reused_primal_cells=0") != std::string::npos,
        "replaced consumer saves no arena cells");
  close(gradient[0], 8, "replaced consumer fallback gradient");
}

static std::shared_ptr<StructuredLoop> zero_scalar_index_plan(bool invalid) {
  auto plan = std::make_shared<StructuredLoop>();
  const int base = plan->body.add_slot(4, false);
  const int selectors = plan->body.add_slot(3, false);
  plan->fills.push_back({selectors, {1, 0, invalid ? 3.0 : 2.0}});
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{base, 0, 0, true}};
  auto spec = std::make_shared<DynamicIndexSpec>();
  spec->axes = {
      {DynamicIndexSpec::Axis::Range, 2, 2, 1, 0},
      {DynamicIndexSpec::Axis::Single, 2, 1, 1, 2},
  };
  spec->axes[0].count_input_offset = 1;
  spec->selected_size = 1;
  Node index = call(*plan, OP_INDEX_DYNAMIC, {base, selectors}, result);
  attach(*plan, index.op, spec);
  plan->root = std::move(index);
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> selector_only_scalar_index_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int selector = plan->body.add_slot(1, false);
  const int base = plan->body.add_slot(3, false);
  plan->fills.push_back({base, {10, 20, 30}});
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{selector, 0, 0, true}};
  Node index = call(*plan, OP_INDEX_DYNAMIC, {base, selector}, result);
  attach(*plan, index.op, single_spec(3));
  plan->root = std::move(index);
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> scalar_index_after_updates_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int base = plan->body.add_slot(3, false);
  const int theta = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1);
  const int two = scalar(*plan, 2);
  const int iterator = plan->body.add_slot(1, false);
  const int current = plan->body.add_slot(3, false);
  const int rhs = plan->body.add_slot(1, false);
  const int updated = plan->body.add_slot(3, false);
  const int selected = plan->body.add_slot(1, false);
  plan->imports = {{base, 0, 0, true}, {theta, 1, 0, true}};
  Node update =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, iterator, rhs}, updated);
  attach(*plan, update.op, single_spec(3));
  Node index = call(*plan, OP_INDEX_DYNAMIC, {current, two}, selected);
  attach(*plan, index.op, single_spec(3));
  plan->root =
      sequence({alias(current, base),
                counted(one, two, iterator,
                        sequence({call(*plan, OP_MUL, {theta, iterator}, rhs),
                                  std::move(update), alias(current, updated)})),
                std::move(index)});
  plan->outputs = {selected};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> scalar_index_target_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int base = plan->body.add_slot(3, false);
  const int one = scalar(*plan, 1);
  const int selected = plan->body.add_slot(1, false);
  plan->imports = {{base, 0, 0, true}};
  Node index = call(*plan, OP_INDEX_DYNAMIC, {base, one}, selected);
  attach(*plan, index.op, single_spec(3));
  plan->root = sequence({std::move(index), target(selected)});
  plan->has_target = true;
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> scalar_index_update_rhs_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int base = plan->body.add_slot(3, false);
  const int one = scalar(*plan, 1);
  const int two = scalar(*plan, 2);
  const int iterator = plan->body.add_slot(1, false);
  const int current = plan->body.add_slot(3, false);
  const int updated = plan->body.add_slot(3, false);
  const int selected = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{base, 0, 0, true}};
  Node update =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, iterator, selected}, updated);
  attach(*plan, update.op, single_spec(3));
  Node index = call(*plan, OP_INDEX_DYNAMIC, {base, one}, selected);
  attach(*plan, index.op, single_spec(3));
  plan->root =
      sequence({std::move(index), alias(current, base),
                counted(one, two, iterator,
                        sequence({std::move(update), alias(current, updated)})),
                call(*plan, OP_SUM_VEC, {current}, result)});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static void scalar_index_tests() {
  const double point[] = {7, 1e16, -1e16, 1, 9, .25};
  const double expected_gradient[] = {0, .25, .25, .25, 0, 0};
  Evaluation previous;
  for (bool direct : {false, true}) {
    Executor executor(outer(scalar_index_loop_plan(direct), {5, 1}));
    std::copy(std::begin(point), std::end(point), executor.params_data());
    double gradient[6] = {};
    const double value = executor.gradient(gradient);
    close(value, .25, "scalar index loop value");
    for (size_t i = 0; i < std::size(expected_gradient); ++i)
      close(gradient[i], expected_gradient[i], "scalar index loop gradient");
    Evaluation current;
    current.value = value;
    current.gradient[0] = gradient[1];
    current.gradient[1] = gradient[2];
    if (direct)
      check(std::memcmp(&previous, &current, sizeof(Evaluation)) == 0,
            "direct scalar index matches packed bitwise");
    previous = current;
  }

  Executor zero(outer(zero_scalar_index_plan(false), {4}));
  const double zero_point[] = {1, 2, 3, 4};
  std::copy(std::begin(zero_point), std::end(zero_point), zero.params_data());
  double zero_gradient[4] = {};
  close(zero.gradient(zero_gradient), 0,
        "scalar index supports an empty reached selection");
  check(std::all_of(std::begin(zero_gradient), std::end(zero_gradient),
                    [](double value) { return value == 0; }),
        "empty scalar index does not scatter an adjoint");

  Executor invalid(outer(zero_scalar_index_plan(true), {4}));
  std::copy(std::begin(zero_point), std::end(zero_point),
            invalid.params_data());
  try {
    (void)invalid.gradient(zero_gradient);
    check(false, "empty scalar index validates every other selector");
  } catch (const std::out_of_range&) {
  }

  Executor selector_only(outer(selector_only_scalar_index_plan()));
  const Evaluation selector_result = evaluate(selector_only, 2, 0);
  close(selector_result.value, 20, "selector-only scalar index value");
  close(selector_result.gradient[0], 0,
        "scalar index does not differentiate its selector");

  Executor updated(outer(scalar_index_after_updates_plan(), {3, 1}));
  const double updated_point[] = {10, 20, 30, .25};
  std::copy(std::begin(updated_point), std::end(updated_point),
            updated.params_data());
  double updated_gradient[4] = {};
  close(updated.gradient(updated_gradient), .5,
        "scalar index reads an in-place updated value");
  const double expected_updated_gradient[] = {0, 0, 0, 2};
  for (size_t i = 0; i < std::size(expected_updated_gradient); ++i)
    close(updated_gradient[i], expected_updated_gradient[i],
          "scalar index routes through the update adjoint");

  Executor targeted(outer(scalar_index_target_plan(), {3}));
  const double target_point[] = {2, 3, 4};
  std::copy(std::begin(target_point), std::end(target_point),
            targeted.params_data());
  double target_gradient[3] = {};
  close(targeted.gradient(target_gradient), 2,
        "indexed value contributes a target leaf");
  close(target_gradient[0], 1, "indexed target leaf scatters its adjoint");
  close(target_gradient[1], 0, "indexed target leaves other inputs unchanged");
  close(target_gradient[2], 0, "indexed target leaves final input unchanged");

  Executor update_rhs(outer(scalar_index_update_rhs_plan(), {3}));
  std::copy(std::begin(target_point), std::end(target_point),
            update_rhs.params_data());
  double update_rhs_gradient[3] = {};
  close(update_rhs.gradient(update_rhs_gradient), 8,
        "indexed right-hand side update value");
  const double expected_rhs_gradient[] = {2, 0, 1};
  for (size_t i = 0; i < std::size(expected_rhs_gradient); ++i)
    close(update_rhs_gradient[i], expected_rhs_gradient[i],
          "indexed right-hand side update gradient");
}

static std::shared_ptr<StructuredLoop> integer_history_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, -1);
  const int upper = scalar(*plan, 1);
  const int iterator = plan->body.add_slot(1, false);
  const int two = scalar(*plan, 2);
  const int integer_result = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int result = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node arithmetic = call(*plan, OP_INT_ARITH, {iterator, two}, integer_result);
  plan->body.ops[static_cast<size_t>(arithmetic.op)].variant = 2;
  Node multiply = call(*plan, OP_MUL, {theta, integer_result}, term);
  const int multiply_op = multiply.op;
  plan->root =
      sequence({alias(result, zero),
                counted(lower, upper, iterator,
                        sequence({std::move(arithmetic), std::move(multiply),
                                  call(*plan, OP_ADD, {result, term}, next),
                                  alias(result, next)}))});
  plan->outputs = {result};
  prepare_kernels(*plan);
  check(set_forward(plan->root, multiply_op, trace_iterator_forward) &&
            set_backward(plan->root, multiply_op, trace_iterator_backward),
        "find integer-result trace callbacks");
  return plan;
}

static std::shared_ptr<StructuredLoop> comparison_target_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int lower = scalar(*plan, -1);
  const int upper = scalar(*plan, 1);
  const int iterator = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int compared = plan->body.add_slot(1, false);
  Node comparison = call(*plan, OP_COMPARE, {iterator, zero}, compared);
  plan->body.ops[static_cast<size_t>(comparison.op)].variant = 0;
  plan->root = counted(lower, upper, iterator,
                       sequence({std::move(comparison), target(compared)}));
  plan->has_target = true;
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> computed_nested_bound_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int one = scalar(*plan, 1);
  const int two = scalar(*plan, 2);
  const int outer_iterator = plan->body.add_slot(1, false);
  const int inner_iterator = plan->body.add_slot(1, false);
  const int inner_upper = plan->body.add_slot(1, false);
  Node arithmetic =
      call(*plan, OP_INT_ARITH, {outer_iterator, one}, inner_upper);
  plan->body.ops[static_cast<size_t>(arithmetic.op)].variant = 0;
  plan->root = counted(
      one, two, outer_iterator,
      sequence({std::move(arithmetic), counted(one, inner_upper, inner_iterator,
                                               target(inner_iterator))}));
  plan->has_target = true;
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> integer_output_plan(double a, double b) {
  auto plan = std::make_shared<StructuredLoop>();
  const int left = scalar(*plan, a);
  const int right = scalar(*plan, b);
  const int integer_result = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  Node arithmetic = call(*plan, OP_INT_ARITH, {left, right}, integer_result);
  plan->body.ops[static_cast<size_t>(arithmetic.op)].variant = 0;
  plan->root = sequence({std::move(arithmetic), alias(result, integer_result)});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> imported_integer_output_plan(
    int variant = 0) {
  auto plan = std::make_shared<StructuredLoop>();
  const int left = plan->body.add_slot(1, false);
  const int right = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{left, 0, 0, true}, {right, 1, 0, true}};
  Node arithmetic = call(*plan, OP_INT_ARITH, {left, right}, result);
  plan->body.ops[static_cast<size_t>(arithmetic.op)].variant = variant;
  plan->root = std::move(arithmetic);
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static int custom_integer_calls = 0;
static void custom_integer_forward(KernelCtx& context) {
  ++custom_integer_calls;
  find_kernel(OP_INT_ARITH)->forward(context);
  context.out.data[0] += 0.5;
}

static void registered_custom_integer_forward(KernelCtx& context) {
  ++custom_integer_calls;
  context.out.data[0] = 5.5;
}

struct ScopedKernelOverride {
  uint16_t opcode;
  Kernel saved;

  ScopedKernelOverride(uint16_t opcode, Kernel replacement)
      : opcode(opcode), saved(*find_kernel(opcode)) {
    kernel(opcode) = replacement;
  }
  ~ScopedKernelOverride() { kernel(opcode) = saved; }
};

static int inactive_workspace_calls = 0;
static double* inactive_workspace_address = nullptr;
static bool inactive_workspace_stable = true;
static bool inactive_workspace_disjoint = true;
static bool inactive_workspace_throw_once = false;
static bool workspace_producer_throw_once = false;

static int64_t inactive_workspace_size(const Op&, const Slot*) { return 3; }

static void inactive_workspace_forward(KernelCtx& context) {
  ++inactive_workspace_calls;
  if (!inactive_workspace_address) {
    inactive_workspace_address = context.scratch;
  } else {
    inactive_workspace_stable &= inactive_workspace_address == context.scratch;
  }
  inactive_workspace_disjoint &=
      context.scratch && context.scratch != context.in[0].data &&
      context.scratch != context.in[1].data &&
      context.scratch != context.out.data &&
      (!context.out2.data || context.scratch != context.out2.data) &&
      (context.out.len == 0 || !context.out2.data || context.out2.len == 0 ||
       context.out.data != context.out2.data);
  context.scratch[0] = context.in[0].data[0];
  context.scratch[1] = context.in[1].data[0];
  context.scratch[2] = context.scratch[0] + context.scratch[1];
  if (inactive_workspace_throw_once && context.scratch[0] == 2) {
    inactive_workspace_throw_once = false;
    throw std::runtime_error("injected inactive workspace failure");
  }
  if (context.out.len > 0) context.out.data[0] = context.scratch[2];
  if (context.out2.data)
    context.out2.data[0] = context.scratch[0] * context.scratch[1];
}

static std::shared_ptr<StructuredLoop> inactive_workspace_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int two = scalar(*plan, 2);
  const int first = plan->body.add_slot(1, false);
  const int second = plan->body.add_slot(1, false);
  const int combined = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int result = plan->body.add_slot(1, false);
  Node workspace = call(*plan, OP_INT_ARITH, {iterator, two}, first);
  plan->body.ops[static_cast<size_t>(workspace.op)].out2 = second;
  const int workspace_op = workspace.op;
  plan->root = sequence(
      {alias(result, zero),
       counted(lower, upper, iterator,
               sequence({std::move(workspace),
                         call(*plan, OP_ADD, {first, second}, combined),
                         alias(result, combined)}))});
  plan->outputs = {result};
  plan->prepare();
  const Node* node = find_call(plan->root, workspace_op);
  check(node && node->storage == Node::Transient,
        "inactive two-output kernel read by inactive work is transient");
  return plan;
}

static std::shared_ptr<StructuredLoop> inactive_zero_output_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int two = scalar(*plan, 2);
  const int empty = plan->body.add_slot(0, false);
  const int second_empty = plan->body.add_slot(0, false);
  const int second = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int result = plan->body.add_slot(1, false);
  Node empty_call = call(*plan, OP_INT_ARITH, {iterator, two}, empty);
  Node second_call = call(*plan, OP_INT_ARITH, {iterator, two}, second_empty);
  plan->body.ops[static_cast<size_t>(second_call.op)].out2 = second;
  plan->root =
      sequence({alias(result, zero),
                counted(lower, upper, iterator,
                        sequence({std::move(empty_call), std::move(second_call),
                                  alias(result, second)}))});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> inactive_target_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int two = scalar(*plan, 2);
  const int three = scalar(*plan, 3);
  const int result = plan->body.add_slot(1, false);
  plan->root =
      sequence({call(*plan, OP_ADD, {two, three}, result), target(result)});
  plan->has_target = true;
  plan->prepare();
  return plan;
}

static std::shared_ptr<StructuredLoop> computed_bound_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int one = scalar(*plan, 1);
  const int two = scalar(*plan, 2);
  const int upper = plan->body.add_slot(1, false);
  const int iterator = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  Node bound = call(*plan, OP_ADD, {one, two}, upper);
  const int bound_op = bound.op;
  plan->root = sequence({std::move(bound), counted(one, upper, iterator,
                                                   alias(result, iterator))});
  plan->outputs = {result};
  plan->prepare();
  const Node* node = find_call(plan->root, bound_op);
  check(node && node->storage == Node::Transient,
        "loop bound read only by control is transient");
  return plan;
}

static std::shared_ptr<StructuredLoop> repeated_output_plan(
    int upper_value = 4) {
  auto plan = std::make_shared<StructuredLoop>();
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, upper_value);
  const int iterator = plan->body.add_slot(1, false);
  const int two = scalar(*plan, 2);
  const int result = plan->body.add_slot(1, false);
  plan->fills.push_back({result, {99}});
  plan->root = counted(lower, upper, iterator,
                       call(*plan, OP_ADD, {iterator, two}, result));
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static void throwing_producer(KernelCtx& context) {
  if (workspace_producer_throw_once && context.in[0].data[0] == 2) {
    workspace_producer_throw_once = false;
    throw std::runtime_error("injected producer failure");
  }
  context.out.data[0] = context.in[0].data[0] + context.in[1].data[0];
}

static std::shared_ptr<StructuredLoop> inactive_input_reverse_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int two = scalar(*plan, 2);
  const int three = scalar(*plan, 3);
  const int inactive = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node sum = call(*plan, OP_ADD, {two, three}, inactive);
  const int sum_op = sum.op;
  plan->root = sequence(
      {std::move(sum), call(*plan, OP_MUL, {theta, inactive}, result)});
  plan->outputs = {result};
  prepare_kernels(*plan);
  const Node* node = find_call(plan->root, sum_op);
  check(node && node->storage == Node::Retained && !node->active,
        "inactive value read by active work is retained");
  return plan;
}

static std::shared_ptr<StructuredLoop> inactive_update_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int base = plan->body.add_slot(3, false);
  plan->fills.push_back({base, {10, 20, 30}});
  const int current = plan->body.add_slot(3, false);
  const int rhs = scalar(*plan, 7);
  const int updated = plan->body.add_slot(3, false);
  const int result = plan->body.add_slot(1, false);
  Node update =
      call(*plan, OP_SET_INDEX_DYNAMIC, {current, iterator, rhs}, updated);
  attach(*plan, update.op, single_spec(3));
  plan->root =
      sequence({alias(current, base),
                counted(lower, upper, iterator,
                        sequence({std::move(update), alias(current, updated)})),
                call(*plan, OP_SUM_VEC, {current}, result)});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static int active_workspace_forward_calls = 0;
static int active_workspace_backward_calls = 0;
static bool active_workspace_history_ok = true;

static void active_workspace_forward(KernelCtx& context) {
  ++active_workspace_forward_calls;
  context.scratch[0] = context.in[0].data[0];
  context.scratch[1] = context.in[1].data[0];
  context.scratch[2] = context.scratch[0] * context.scratch[1];
  context.out.data[0] = context.scratch[2];
  context.out2.data[0] = context.scratch[0] + context.scratch[1];
}

static void active_workspace_backward(KernelCtx& context) {
  ++active_workspace_backward_calls;
  active_workspace_history_ok &=
      context.scratch[0] == context.in[0].data[0] &&
      context.scratch[1] == context.in[1].data[0] &&
      context.scratch[2] == context.in[0].data[0] * context.in[1].data[0];
  if (context.in_adj[0].data)
    context.in_adj[0].data[0] +=
        context.scratch[1] * context.out_adj + context.out2_adj;
  if (context.in_adj[1].data)
    context.in_adj[1].data[0] +=
        context.scratch[0] * context.out_adj + context.out2_adj;
}

static std::shared_ptr<StructuredLoop> active_workspace_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int two = scalar(*plan, 2);
  const int product = plan->body.add_slot(1, false);
  const int sum = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node workspace = call(*plan, OP_INT_ARITH, {theta, two}, product);
  plan->body.ops[static_cast<size_t>(workspace.op)].out2 = sum;
  plan->root = sequence(
      {std::move(workspace), call(*plan, OP_ADD, {product, sum}, result)});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static void integer_result_tests() {
  iterator_forward_values.clear();
  iterator_reverse_values.clear();
  Executor history(outer(integer_history_plan()));
  const Evaluation traced = evaluate(history, .25, 0);
  close(traced.value, 0, "integer history value");
  close(traced.gradient[0], 0, "integer history theta gradient");
  check(iterator_forward_values == std::vector<double>({-2, 0, 2}),
        "integer forward values are exact");
  check(iterator_reverse_values == std::vector<double>({2, 0, -2}),
        "integer reverse values preserve history");

  Executor comparison_target(outer(comparison_target_plan()));
  const Evaluation compared = evaluate(comparison_target, 0, 0);
  close(compared.value, 1, "comparison target keeps reached values");
  close(compared.gradient[0], 0, "comparison target theta gradient");

  Executor nested_bound(outer(computed_nested_bound_plan()));
  const Evaluation nested = evaluate(nested_bound, 0, 0);
  close(nested.value, 9, "integer result supplies nested loop bound");

  for (const auto& point : std::vector<std::pair<double, double>>{
           {static_cast<double>(std::numeric_limits<int32_t>::min()), 0},
           {static_cast<double>(std::numeric_limits<int32_t>::max()) - 1, 1}}) {
    Executor boundary(outer(integer_output_plan(point.first, point.second)));
    const Evaluation result = evaluate(boundary, 0, 0);
    close(result.value, point.first + point.second,
          "integer boundary escapes through output alias");
  }

  Executor retry(outer(imported_integer_output_plan()));
  check(throws<std::domain_error>(
            [&] {
              (void)evaluate(
                  retry,
                  static_cast<double>(std::numeric_limits<int32_t>::max()) + 1,
                  1);
            },
            "integer arithmetic exceeds Stan integer range"),
        "integer arithmetic exception is preserved");
  const Evaluation retried = evaluate(retry, 2, 3);
  close(retried.value, 5, "integer retry value");
  close(retried.gradient[0], 0, "integer retry theta gradient");

  Executor division_retry(outer(imported_integer_output_plan(3)));
  check(throws<std::domain_error>([&] { (void)evaluate(division_retry, 4, 0); },
                                  "divide: denominator is 0"),
        "integer division exception is preserved");
  close(evaluate(division_retry, 4, 2).value, 2,
        "integer division retry value");

  custom_integer_calls = 0;
  {
    auto plan = integer_output_plan(2, 3);
    check(set_forward(plan->root, 0, custom_integer_forward),
          "find custom integer callback");
    Executor custom(outer(plan));
    close(evaluate(custom, 0, 0).value, 5.5,
          "node forward override is honoured");
  }
  check(custom_integer_calls == 1, "node forward override runs once");

  custom_integer_calls = 0;
  {
    Kernel replacement = *find_kernel(OP_INT_ARITH);
    replacement.forward = registered_custom_integer_forward;
    ScopedKernelOverride overridden(OP_INT_ARITH, replacement);
    Executor registered_custom(outer(integer_output_plan(2, 3)));
    close(evaluate(registered_custom, 0, 0).value, 5.5,
          "registered kernel override is honoured");
  }
  check(custom_integer_calls == 1, "registered kernel override runs once");

  inactive_workspace_calls = 0;
  inactive_workspace_address = nullptr;
  inactive_workspace_stable = true;
  inactive_workspace_disjoint = true;
  inactive_workspace_throw_once = true;
  {
    Kernel replacement = *find_kernel(OP_INT_ARITH);
    replacement.forward = inactive_workspace_forward;
    replacement.scratch_size = inactive_workspace_size;
    ScopedKernelOverride overridden(OP_INT_ARITH, replacement);
    Executor workspace(outer(inactive_workspace_plan()));
    check(throws<std::runtime_error>([&] { (void)evaluate(workspace, 0, 0); },
                                     "injected inactive workspace failure"),
          "transient kernel exception is preserved");
    const Evaluation workspace_result = evaluate(workspace, 0, 0);
    close(workspace_result.value, 11,
          "transient kernel preserves second output and retry");
  }
  check(inactive_workspace_calls == 5,
        "transient kernel executes reached calls only");
  check(inactive_workspace_stable,
        "transient scratch is reused across calls and retry");
  check(inactive_workspace_disjoint,
        "transient workspace descriptors remain disjoint");

  inactive_workspace_calls = 0;
  inactive_workspace_address = nullptr;
  inactive_workspace_stable = true;
  inactive_workspace_disjoint = true;
  inactive_workspace_throw_once = false;
  {
    Kernel replacement = *find_kernel(OP_INT_ARITH);
    replacement.forward = inactive_workspace_forward;
    replacement.scratch_size = inactive_workspace_size;
    ScopedKernelOverride overridden(OP_INT_ARITH, replacement);
    Executor zero_output(outer(inactive_zero_output_plan()));
    close(evaluate(zero_output, 0, 0).value, 6,
          "zero-length primary output keeps the second output");
  }
  check(inactive_workspace_calls == 6, "zero-length outputs execute");

  Executor inactive_target(outer(inactive_target_plan()));
  close(evaluate(inactive_target, 0, 0).value, 5,
        "inactive value reaches the target reduction");

  Executor computed_bound(outer(computed_bound_plan()));
  close(evaluate(computed_bound, 0, 0).value, 3,
        "computed value supplies a counted-loop bound");

  Executor repeated_output(outer(repeated_output_plan()));
  close(evaluate(repeated_output, 0, 0).value, 6,
        "forward-only loop output keeps its final value");
  Executor zero_trip(outer(repeated_output_plan(0)));
  close(evaluate(zero_trip, 0, 0).value, 99,
        "zero-trip loop preserves its initial output");

  {
    Kernel replacement = *find_kernel(OP_ADD);
    replacement.forward = throwing_producer;
    ScopedKernelOverride overridden(OP_ADD, replacement);
    Executor retry_producer(outer(repeated_output_plan(3)));
    workspace_producer_throw_once = true;
    check(throws<std::runtime_error>(
              [&] { (void)evaluate(retry_producer, 0, 0); },
              "injected producer failure"),
          "producer preserves its forward exception");
    close(evaluate(retry_producer, 0, 0).value, 5,
          "producer retry rebuilds its output");
  }

  Executor inactive_reverse(outer(inactive_input_reverse_plan()));
  const Evaluation reversed = evaluate(inactive_reverse, 4, 0);
  close(reversed.value, 20, "active operation reads an inactive primal");
  close(reversed.gradient[0], 5, "reverse reads the inactive primal");
  close(reversed.gradient[1], 0, "inactive input has no adjoint");

  Executor inactive_update(outer(inactive_update_plan()));
  close(evaluate(inactive_update, 0, 0).value, 21,
        "inactive in-place update value");

  active_workspace_forward_calls = 0;
  active_workspace_backward_calls = 0;
  active_workspace_history_ok = true;
  {
    Kernel replacement = *find_kernel(OP_INT_ARITH);
    replacement.forward = active_workspace_forward;
    replacement.backward = active_workspace_backward;
    replacement.scratch_size = inactive_workspace_size;
    ScopedKernelOverride overridden(OP_INT_ARITH, replacement);
    Executor active_workspace(outer(active_workspace_plan()));
    const Evaluation active = evaluate(active_workspace, 3, 0);
    close(active.value, 11, "active scratchful callback value");
    close(active.gradient[0], 3, "active scratchful callback gradient");
  }
  check(active_workspace_forward_calls == 1 &&
            active_workspace_backward_calls == 1,
        "active scratchful callback retains one reverse record");
  check(active_workspace_history_ok,
        "active scratchful callback retains forward scratch for reverse");
}

static std::atomic<int> invariant_first_calls{0};
static std::atomic<int> invariant_second_calls{0};
static std::atomic<int> invariant_active_calls{0};
static std::atomic<int> invariant_variant_calls{0};
static std::atomic<int> dependent_compare_calls{0};

static void count_invariant_first(KernelCtx& context) {
  ++invariant_first_calls;
  find_kernel(OP_ADD)->forward(context);
}
static void count_invariant_second(KernelCtx& context) {
  ++invariant_second_calls;
  find_kernel(OP_MUL)->forward(context);
}
static void count_invariant_second_add(KernelCtx& context) {
  ++invariant_second_calls;
  find_kernel(OP_ADD)->forward(context);
}
static void count_invariant_active(KernelCtx& context) {
  ++invariant_active_calls;
  find_kernel(OP_ADD)->forward(context);
}
static void count_invariant_variant(KernelCtx& context) {
  ++invariant_variant_calls;
  find_kernel(OP_ADD)->forward(context);
}
static void count_dependent_compare(KernelCtx& context) {
  ++dependent_compare_calls;
  find_kernel(OP_COMPARE)->forward(context);
}

static std::shared_ptr<StructuredLoop> invariant_plan(int trips) {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, trips);
  const int iterator = plan->body.add_slot(1, false);
  const int two = scalar(*plan, 2);
  const int three = scalar(*plan, 3);
  const int invariant_first = plan->body.add_slot(1, false);
  const int invariant_second = plan->body.add_slot(1, false);
  const int active = plan->body.add_slot(1, false);
  const int variant = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node first = call(*plan, OP_ADD, {two, three}, invariant_first);
  const int first_op = first.op;
  Node second = call(*plan, OP_MUL, {invariant_first, two}, invariant_second);
  const int second_op = second.op;
  Node active_call = call(*plan, OP_ADD, {result, invariant_second}, active);
  const int active_op = active_call.op;
  Node variant_call = call(*plan, OP_ADD, {iterator, two}, variant);
  const int variant_op = variant_call.op;
  plan->root =
      sequence({alias(result, theta),
                counted(lower, upper, iterator,
                        sequence({std::move(first), std::move(second),
                                  std::move(active_call), alias(result, active),
                                  std::move(variant_call)}))});
  plan->outputs = {result};
  prepare_kernels(*plan);
  check(find_call(plan->root, first_op)->invariant_loop == 0 &&
            find_call(plan->root, second_op)->invariant_loop == 0 &&
            find_call(plan->root, active_op)->invariant_loop == -1 &&
            find_call(plan->root, variant_op)->invariant_loop == -1,
        "invariance follows the written set of the enclosing loop");
  check(set_forward(plan->root, first_op, count_invariant_first) &&
            set_forward(plan->root, second_op, count_invariant_second) &&
            set_forward(plan->root, active_op, count_invariant_active) &&
            set_forward(plan->root, variant_op, count_invariant_variant),
        "find invariant plan callbacks");
  return plan;
}

static std::shared_ptr<StructuredLoop> dependent_guard_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1);
  const int three = scalar(*plan, 3);
  const int threshold = scalar(*plan, .3);
  const int zero = scalar(*plan, 0);
  const int iterator = plan->body.add_slot(1, false);
  const int base = plan->body.add_slot(1, false);
  plan->fills.push_back({base, {0}});
  const int current = plan->body.add_slot(1, false);
  const int rhs = plan->body.add_slot(1, false);
  const int updated = plan->body.add_slot(1, false);
  const int compared = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node update = call(*plan, OP_SET_INDEX_DYNAMIC, {current, one, rhs}, updated);
  attach(*plan, update.op, single_spec(1));
  Node comparison = call(*plan, OP_COMPARE, {current, threshold}, compared);
  const int comparison_op = comparison.op;
  plan->body.ops[static_cast<size_t>(comparison_op)].variant = 2;
  plan->root =
      sequence({alias(current, base), alias(result, zero),
                counted(one, three, iterator,
                        sequence({call(*plan, OP_MUL, {theta, iterator}, rhs),
                                  std::move(update), alias(current, updated),
                                  std::move(comparison),
                                  call(*plan, OP_MUL, {theta, compared}, term),
                                  call(*plan, OP_ADD, {result, term}, next),
                                  alias(result, next)}))});
  plan->outputs = {result};
  prepare_kernels(*plan);
  check(find_call(plan->root, comparison_op)->invariant_loop == -1,
        "a read of an in-place updated container is not invariant");
  check(set_forward(plan->root, comparison_op, count_dependent_compare),
        "find dependent comparison callback");
  return plan;
}

static Evaluation evaluate_invariant(Executor& executor, double theta) {
  return evaluate(executor, theta, 0);
}

static void loop_invariant_reuse_tests() {
  auto plan = invariant_plan(3);
  Executor enabled(outer(plan));
  invariant_first_calls = invariant_second_calls = 0;
  invariant_active_calls = invariant_variant_calls = 0;
  const Evaluation first = evaluate_invariant(enabled, .25);
  close(first.value, 30.25, "invariant plan value");
  close(first.gradient[0], 1, "invariant plan gradient");
  check(invariant_first_calls == 1,
        "inactive invariant executes once per loop entry");
  check(invariant_second_calls == 1,
        "a kernel reading a dominating invariant write executes once");
  check(invariant_active_calls == 3, "active loop work runs every iteration");
  check(invariant_variant_calls == 3, "iterator-dependent work is not reused");
  const Evaluation second = evaluate_invariant(enabled, .25);
  check(std::memcmp(&first, &second, sizeof(Evaluation)) == 0,
        "repeated invariant evaluation is bitwise stable");

  dependent_compare_calls = 0;
  Executor dependent(outer(dependent_guard_plan()));
  const Evaluation dependent_result = evaluate_invariant(dependent, .25);
  check(dependent_compare_calls == 3,
        "work reading an in-place container recomputes every iteration");
  close(dependent_result.value, .5, "dependent guard value");
  close(dependent_result.gradient[0], 2, "dependent guard gradient");

  auto zero = invariant_plan(0);
  Executor zero_executor(outer(zero));
  invariant_first_calls = 0;
  const Evaluation zero_result = evaluate_invariant(zero_executor, .25);
  check(invariant_first_calls == 0,
        "zero-trip loop does not pre-execute invariants");
  close(zero_result.value, .25, "zero-trip invariant value");

  auto late = std::make_shared<StructuredLoop>();
  const int late_theta = late->body.add_slot(1, false);
  const int late_lower = scalar(*late, 1);
  const int late_upper = scalar(*late, 3);
  const int late_iterator = late->body.add_slot(1, false);
  const int late_one = scalar(*late, 1);
  const int late_condition = late->body.add_slot(1, false);
  const int late_source = late->body.add_slot(1, false);
  const int late_result = late->body.add_slot(1, false);
  late->imports = {{late_theta, 0, 0, true}};
  Node comparison =
      call(*late, OP_COMPARE, {late_iterator, late_one}, late_condition);
  late->body.ops[static_cast<size_t>(comparison.op)].variant = 2;
  Node late_definition = call(*late, OP_ADD, {late_one, late_one}, late_source);
  const int late_definition_op = late_definition.op;
  Node late_use = call(*late, OP_ADD, {late_source, late_one}, late_result);
  const int late_use_op = late_use.op;
  late->root = counted(
      late_lower, late_upper, late_iterator,
      sequence(
          {std::move(comparison),
           branch(late_condition, std::move(late_definition), sequence({})),
           std::move(late_use)}));
  late->outputs = {late_result};
  prepare_kernels(*late);
  check(set_forward(late->root, late_definition_op, count_invariant_first) &&
            set_forward(late->root, late_use_op, count_invariant_second_add),
        "find late invariant callbacks");
  invariant_first_calls = invariant_second_calls = 0;
  Executor late_executor(outer(late));
  close(evaluate_invariant(late_executor, 0).value, 3,
        "late conditional definition value");
  check(invariant_first_calls == 1 && invariant_second_calls == 3,
        "late definition is cached and its non-dominated consumer is not");

  auto while_plan = std::make_shared<StructuredLoop>();
  const int while_theta = while_plan->body.add_slot(1, false);
  const int while_counter = scalar(*while_plan, 0);
  const int while_one = scalar(*while_plan, 1);
  const int while_three = scalar(*while_plan, 3);
  const int while_condition = while_plan->body.add_slot(1, false);
  const int while_next = while_plan->body.add_slot(1, false);
  const int while_invariant = while_plan->body.add_slot(1, false);
  const int while_result = while_plan->body.add_slot(1, false);
  while_plan->imports = {{while_theta, 0, 0, true}};
  Node while_compare = call(*while_plan, OP_COMPARE,
                            {while_three, while_counter}, while_condition);
  while_plan->body.ops[static_cast<size_t>(while_compare.op)].variant = 2;
  Node while_constant =
      call(*while_plan, OP_ADD, {while_one, while_one}, while_invariant);
  const int while_constant_op = while_constant.op;
  while_plan->root = while_loop(
      while_condition, std::move(while_compare),
      sequence(
          {std::move(while_constant),
           call(*while_plan, OP_ADD, {while_counter, while_one}, while_next),
           alias(while_counter, while_next),
           alias(while_result, while_invariant)}));
  while_plan->outputs = {while_result};
  prepare_kernels(*while_plan);
  check(set_forward(while_plan->root, while_constant_op, count_invariant_first),
        "find while invariant callback");
  invariant_first_calls = 0;
  Executor while_executor(outer(while_plan));
  close(evaluate_invariant(while_executor, 0).value, 2,
        "while invariant result");
  check(invariant_first_calls == 1,
        "while body reuses its inactive invariant result");
}

static std::vector<double*> control_first_outputs;
static std::vector<double*> control_second_outputs;
static std::atomic<int> control_backward_calls{0};
static std::atomic<bool> control_throw_once{false};

static void record_control_add(KernelCtx& context) {
  control_first_outputs.push_back(context.out.data);
  find_kernel(OP_ADD)->forward(context);
}
static void record_control_compare(KernelCtx& context) {
  control_second_outputs.push_back(context.out.data);
  find_kernel(OP_COMPARE)->forward(context);
}
static void record_control_add_backward(KernelCtx& context) {
  ++control_backward_calls;
  find_kernel(OP_ADD)->backward(context);
}
static void throw_then_record_control_add(KernelCtx& context) {
  if (control_throw_once.exchange(false))
    throw std::runtime_error("injected control failure");
  record_control_add(context);
}

static bool one_address(const std::vector<double*>& addresses) {
  return !addresses.empty() &&
         std::all_of(addresses.begin(), addresses.end(), [&](double* address) {
           return address == addresses.front();
         });
}

static bool distinct_addresses(const std::vector<double*>& addresses) {
  for (size_t i = 0; i < addresses.size(); ++i)
    for (size_t j = 0; j < i; ++j)
      if (addresses[i] == addresses[j]) return false;
  return true;
}

static std::shared_ptr<StructuredLoop> control_cone_plan(bool active_control) {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int limit = scalar(*plan, 3);
  const int first = plan->body.add_slot(1, false);
  const int active_middle = plan->body.add_slot(1, false);
  const int condition = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  const int updated = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true}};
  Node first_call = call(*plan, OP_ADD, {iterator, zero}, first);
  const int first_op = first_call.op;
  std::vector<Node> control;
  control.push_back(std::move(first_call));
  int compare_input = first;
  int active_middle_op = -1;
  if (active_control) {
    Node middle = call(*plan, OP_ADD, {first, theta}, active_middle);
    active_middle_op = middle.op;
    compare_input = active_middle;
    control.push_back(std::move(middle));
  }
  Node compare = call(*plan, OP_COMPARE, {compare_input, limit}, condition);
  plan->body.ops[static_cast<size_t>(compare.op)].variant = 0;
  const int compare_op = compare.op;
  control.push_back(std::move(compare));
  Node update = call(*plan, OP_ADD, {result, theta}, updated);
  control.push_back(
      branch(condition, sequence({std::move(update), alias(result, updated)}),
             sequence({})));
  plan->root =
      sequence({alias(result, zero),
                counted(lower, upper, iterator, sequence(std::move(control)))});
  plan->outputs = {result};
  prepare_kernels(*plan);
  check(find_call(plan->root, first_op)->storage ==
            (active_control ? Node::Retained : Node::Transient),
        "control-cone head storage follows its readers' activity");
  check(find_call(plan->root, compare_op)->storage == Node::Transient,
        "control-cone comparison is transient");
  check(set_forward(plan->root, first_op, record_control_add) &&
            set_forward(plan->root, compare_op, record_control_compare),
        "find control-cone callbacks");
  if (active_control)
    check(
        set_backward(plan->root, active_middle_op, record_control_add_backward),
        "find active control-cone backward callback");
  return plan;
}

static void control_tests() {
  auto plan = control_cone_plan(false);
  Executor inactive(outer(plan));
  control_first_outputs.clear();
  control_second_outputs.clear();
  const Evaluation direct = evaluate_invariant(inactive, .25);
  close(direct.value, .5, "inactive-control branch result");
  close(direct.gradient[0], 2, "inactive-control branch gradient");
  check(control_first_outputs.size() == 3 &&
            control_second_outputs.size() == 3 &&
            one_address(control_first_outputs) &&
            one_address(control_second_outputs),
        "transient control cone reuses one workspace cell per kernel");

  auto active_plan = control_cone_plan(true);
  Executor active_executor(outer(active_plan));
  control_first_outputs.clear();
  control_second_outputs.clear();
  control_backward_calls = 0;
  const Evaluation active = evaluate_invariant(active_executor, .25);
  close(active.value, .5, "active control-cone result");
  close(active.gradient[0], 2, "active control-cone gradient");
  check(control_first_outputs.size() == 3 &&
            distinct_addresses(control_first_outputs),
        "a value read by active work keeps every version");
  check(control_backward_calls == 3,
        "active control member runs its backward every iteration");

  auto while_plan = std::make_shared<StructuredLoop>();
  const int while_theta = while_plan->body.add_slot(1, false);
  const int counter = scalar(*while_plan, 0);
  const int zero = scalar(*while_plan, 0);
  const int one = scalar(*while_plan, 1);
  const int three = scalar(*while_plan, 3);
  const int first = while_plan->body.add_slot(1, false);
  const int condition = while_plan->body.add_slot(1, false);
  const int next = while_plan->body.add_slot(1, false);
  while_plan->imports = {{while_theta, 0, 0, true}};
  Node first_call = call(*while_plan, OP_ADD, {counter, zero}, first);
  const int first_op = first_call.op;
  Node compare = call(*while_plan, OP_COMPARE, {three, first}, condition);
  while_plan->body.ops[static_cast<size_t>(compare.op)].variant = 2;
  const int compare_op = compare.op;
  while_plan->root = while_loop(
      condition, sequence({std::move(first_call), std::move(compare)}),
      sequence({call(*while_plan, OP_ADD, {counter, one}, next),
                alias(counter, next)}));
  while_plan->outputs = {counter};
  prepare_kernels(*while_plan);
  check(set_forward(while_plan->root, first_op, record_control_add) &&
            set_forward(while_plan->root, compare_op, record_control_compare),
        "find while control-cone callbacks");
  control_first_outputs.clear();
  control_second_outputs.clear();
  Executor while_executor(outer(while_plan));
  close(evaluate_invariant(while_executor, 0).value, 3,
        "while without capacity proof runs to its guard");
  check(control_first_outputs.size() == 4 &&
            control_second_outputs.size() == 4 &&
            one_address(control_first_outputs),
        "while guard evaluates once more than its body");

  auto escaped_plan = std::make_shared<StructuredLoop>();
  const int escaped_theta = escaped_plan->body.add_slot(1, false);
  const int escaped_lower = scalar(*escaped_plan, 1);
  const int escaped_upper = scalar(*escaped_plan, 3);
  const int escaped_iterator = escaped_plan->body.add_slot(1, false);
  const int escaped_zero = scalar(*escaped_plan, 0);
  const int escaped_limit = scalar(*escaped_plan, 3);
  const int escaped_first = escaped_plan->body.add_slot(1, false);
  const int escaped_condition = escaped_plan->body.add_slot(1, false);
  const int escaped_output = escaped_plan->body.add_slot(1, false);
  escaped_plan->imports = {{escaped_theta, 0, 0, true}};
  Node escaped_add = call(*escaped_plan, OP_ADD,
                          {escaped_iterator, escaped_zero}, escaped_first);
  const int escaped_add_op = escaped_add.op;
  Node escaped_compare =
      call(*escaped_plan, OP_COMPARE, {escaped_first, escaped_limit},
           escaped_condition);
  escaped_plan->body.ops[static_cast<size_t>(escaped_compare.op)].variant = 0;
  escaped_plan->root =
      counted(escaped_lower, escaped_upper, escaped_iterator,
              sequence({std::move(escaped_add), std::move(escaped_compare),
                        branch(escaped_condition, sequence({}), sequence({})),
                        alias(escaped_output, escaped_first)}));
  escaped_plan->outputs = {escaped_output};
  prepare_kernels(*escaped_plan);
  check(set_forward(escaped_plan->root, escaped_add_op, record_control_add),
        "find escaping control value callback");
  control_first_outputs.clear();
  Executor escaped_executor(outer(escaped_plan));
  close(evaluate_invariant(escaped_executor, 0).value, 3,
        "escaping control value result");
  check(control_first_outputs.size() == 3 &&
            distinct_addresses(control_first_outputs),
        "an aliased control value is retained");

  auto retry_plan = control_cone_plan(false);
  int retry_op = -1;
  std::function<void(const Node&)> find_first = [&](const Node& node) {
    if (retry_op >= 0) return;
    if (node.kind == Node::KernelCall &&
        retry_plan->body.ops[static_cast<size_t>(node.op)].opcode == OP_ADD) {
      const Op& op = retry_plan->body.ops[static_cast<size_t>(node.op)];
      if (op.in[0] == 3) retry_op = node.op;
    }
    for (const auto& child : node.children) find_first(child);
  };
  find_first(retry_plan->root);
  check(retry_op >= 0 && set_forward(retry_plan->root, retry_op,
                                     throw_then_record_control_add),
        "find retry control-cone callback");
  Executor retry_executor(outer(retry_plan));
  control_throw_once = true;
  check(throws<std::runtime_error>(
            [&] { (void)evaluate_invariant(retry_executor, .25); },
            "injected control failure"),
        "transient callback preserves its forward exception");
  const Evaluation retry = evaluate_invariant(retry_executor, .25);
  check(std::memcmp(&direct, &retry, sizeof(Evaluation)) == 0,
        "retry after a transient failure rebuilds clean state");
}

static std::vector<double*> iterator_inputs;
static void record_iterator_add(KernelCtx& context) {
  iterator_inputs.push_back(context.in[0].data);
  find_kernel(OP_ADD)->forward(context);
}
static void record_iterator_mul(KernelCtx& context) {
  iterator_inputs.push_back(context.in[1].data);
  find_kernel(OP_MUL)->forward(context);
}

static void iterator_cell_tests() {
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int lower = scalar(*plan, 1);
    const int upper = scalar(*plan, 3);
    const int iterator = plan->body.add_slot(1, false);
    const int zero = scalar(*plan, 0);
    const int first = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node read = call(*plan, OP_ADD, {iterator, zero}, first);
    const int read_op = read.op;
    plan->root = counted(lower, upper, iterator,
                         sequence({std::move(read), alias(result, first)}));
    plan->outputs = {result};
    plan->prepare();
    check(plan->root.storage == Node::Transient,
          "iterator read only in place keeps one cell");
    check(set_forward(plan->root, read_op, record_iterator_add),
          "find iterator cell callback");
    iterator_inputs.clear();
    Executor executor(outer(plan));
    close(evaluate(executor, 0, 0).value, 3, "iterator cell final value");
    check(iterator_inputs.size() == 3 && one_address(iterator_inputs),
          "iterator cell is reused across iterations");
  }
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int lower = scalar(*plan, 1);
    const int upper = scalar(*plan, 3);
    const int iterator = plan->body.add_slot(1, false);
    const int zero = scalar(*plan, 0);
    const int term = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    const int next = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node scale = call(*plan, OP_MUL, {theta, iterator}, term);
    const int scale_op = scale.op;
    plan->root =
        sequence({alias(result, zero),
                  counted(lower, upper, iterator,
                          sequence({std::move(scale),
                                    call(*plan, OP_ADD, {result, term}, next),
                                    alias(result, next)}))});
    plan->outputs = {result};
    prepare_kernels(*plan);
    check(plan->root.children[1].storage == Node::Retained,
          "iterator read by active work keeps every version");
    check(set_forward(plan->root, scale_op, record_iterator_mul),
          "find retained iterator callback");
    iterator_inputs.clear();
    Executor executor(outer(plan));
    const Evaluation traced = evaluate(executor, .25, 0);
    close(traced.value, 1.5, "retained iterator value");
    close(traced.gradient[0], 6, "retained iterator gradient");
    check(iterator_inputs.size() == 3 && distinct_addresses(iterator_inputs),
          "retained iterator has one version per iteration");
  }
}

static void concurrency_tests() {
  auto reference_plan = recurrence(64);
  Executor reference(outer(reference_plan));
  const Evaluation expected_a = evaluate(reference, .1, .7);
  const Evaluation expected_b = evaluate(reference, -.2, .3);

  const Graph graph = outer(recurrence(64));
  Executor first(graph), second(graph);
  std::atomic<bool> start{false};
  std::atomic<bool> correct{true};
  const auto run = [&](Executor& executor, double theta, double beta,
                       const Evaluation& expected) {
    while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
    for (int repetition = 0; repetition < 16; ++repetition) {
      const Evaluation actual = evaluate(executor, theta, beta);
      if (!near(actual.value, expected.value) ||
          !near(actual.gradient[0], expected.gradient[0]) ||
          !near(actual.gradient[1], expected.gradient[1]))
        correct.store(false, std::memory_order_relaxed);
    }
  };
  std::thread a(run, std::ref(first), .1, .7, std::cref(expected_a));
  std::thread b(run, std::ref(second), -.2, .3, std::cref(expected_b));
  start.store(true, std::memory_order_release);
  a.join();
  b.join();
  check(correct.load(std::memory_order_relaxed),
        "executor state is isolated across concurrent executors");
}

static std::atomic<bool> fail_forward{false};
static std::atomic<bool> fail_backward{false};

static void failure_test_forward(KernelCtx& context) {
  if (fail_forward.exchange(false))
    throw std::runtime_error("injected structured forward failure");
  find_kernel(OP_TANHV)->forward(context);
}

static void failure_test_backward(KernelCtx& context) {
  if (fail_backward.exchange(false))
    throw std::runtime_error("injected structured backward failure");
  find_kernel(OP_TANHV)->backward(context);
}

static bool install_failure_callbacks(StructuredLoop& plan, Node& node) {
  if (node.kind == Node::KernelCall &&
      plan.body.ops[static_cast<size_t>(node.op)].opcode == OP_TANHV) {
    node.forward = failure_test_forward;
    node.backward = failure_test_backward;
    return true;
  }
  for (auto& child : node.children)
    if (install_failure_callbacks(plan, child)) return true;
  return false;
}

static void failure_tests() {
  auto plan = recurrence(8);
  check(install_failure_callbacks(*plan, plan->root),
        "failure test finds a native callback");
  Executor executor(outer(plan));
  executor.params_data()[0] = .1;
  executor.params_data()[1] = .7;
  double gradient[2];

  fail_forward.store(true);
  check(throws<std::runtime_error>([&] { (void)executor.gradient(gradient); },
                                   "injected structured forward failure"),
        "forward exception is preserved");

  fail_backward.store(true);
  check(throws<std::runtime_error>([&] { (void)executor.gradient(gradient); },
                                   "injected structured backward failure"),
        "backward exception is preserved");

  check(throws<std::logic_error>([] {
          KernelCtx stale{};
          structured_loop_backward(stale);
        }),
        "reverse without a forward is refused");

  auto reference_plan = recurrence(8);
  Executor reference(outer(reference_plan));
  const Evaluation expected = evaluate(reference, .1, .7);
  const Evaluation actual = evaluate(executor, .1, .7);
  close(actual.value, expected.value, "retry after failures value");
  close(actual.gradient[0], expected.gradient[0],
        "retry after failures theta gradient");
  close(actual.gradient[1], expected.gradient[1],
        "retry after failures beta gradient");
}

static void refusal_tests() {
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node exit;
    exit.kind = Node::Break;
    plan->root = sequence({std::move(exit)});
    plan->outputs = {theta};
    check(throws<std::invalid_argument>([&] { plan->prepare(); }),
          "break outside a loop is rejected");
  }
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int wide = plan->body.add_slot(2, false);
    plan->imports = {{theta, 0, 0, true}};
    plan->root = alias(wide, theta);
    plan->outputs = {wide};
    check(throws<std::invalid_argument>([&] { plan->prepare(); }),
          "alias between different lengths is rejected");
  }
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    plan->root = call(*plan, OP_LOOP, {theta}, result);
    plan->outputs = {result};
    check(throws<std::invalid_argument>([&] { plan->prepare(); }),
          "nested OP_LOOP is rejected");
  }
}

// The "unrolled" diagnostic line for the outer loop named `loop`.
static std::string unrolled_line(const std::string& diagnostics,
                                 const std::string& loop) {
  std::istringstream lines(diagnostics);
  std::string line;
  while (std::getline(lines, line))
    if (line.find("stanli_structured unrolled loop=" + loop + " ") !=
        std::string::npos)
      return line;
  return {};
}

static void loop_carry_tests() {
  const int trips = 40, states = 3;
  DataMap data;
  data.set_int("T", trips);
  data.set_int("K", states);
  std::vector<double> x(static_cast<size_t>(trips * states));
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i));
  data.set_real_array("x", std::move(x), {trips, states});
  data.set_real_array("w", {.2, .3, .5});
  test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
  stanli_test::StdoutCapture captured(stderr);
  (void)compile_fixture("structured_loop_carries", data, Mode::Auto);
  const std::string diagnostics = captured.finish();
  test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
  const auto has = [&](const std::string& loop, const std::string& field) {
    return unrolled_line(diagnostics, loop).find(" " + field) !=
           std::string::npos;
  };
  check(has("r", "carries=0"),
        "a row read beside writes of its elements carries nothing");
  check(has("u", "carries=1") && has("u", "dep=1"),
        "a recurrence on the previous element carries a value");
  check(has("s", "carries=1") && has("s", "dep=0"),
        "an array overwritten in full each iteration carries nothing");
  check(has("p", "dep=1"),
        "an array read before its last element is rewritten carries it");
  check(has("m", "carries=1"),
        "a read of the previous row carries what that iteration wrote");
  check(has("n", "carries=1"),
        "a row read carries a write that another iteration made into it");
  check(has("v", "dep=1"),
        "a recurrence inside the loop over a scratch array still carries");

  // 120 nested loops: asking each one must not ask its inner loops again.
  test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
  stanli_test::StdoutCapture deep_captured(stderr);
  DataMap deep;
  deep.set_int("flag", 1);
  std::vector<double> small(250);
  for (size_t i = 0; i < small.size(); ++i) small[i] = 1e-3 * double(i + 1);
  deep.set_real_array("x", std::move(small));
  (void)compile_fixture("wapar_deep", deep, Mode::Auto);
  check(deep_captured.finish().find("unrolled loop=") != std::string::npos,
        "deeply nested loops report their carries");
  test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
}

static DataMap large_loop_data(const char* length, int trips, int states) {
  DataMap data;
  data.set_int(length, trips);
  data.set_int("K", states);
  std::vector<double> y(static_cast<size_t>(trips));
  for (int t = 0; t < trips; ++t)
    y[static_cast<size_t>(t)] = 2 * std::sin(.37 * t);
  data.set_real_array("y", std::move(y));
  return data;
}

// A serial recursion large enough that unrolling it is slower than keeping
// it as a loop, and a loop of the same size whose iterations are
// independent once its scratch array is accounted for.
static DataMap large_recursion_data(int trips) {
  const int states = 5;
  DataMap data = large_loop_data("T", trips, states);
  std::vector<double> log_gamma;
  for (int k = 0; k < states; ++k)
    for (int j = 0; j < states; ++j)
      log_gamma.push_back(std::log(j == k ? .6 : .1));
  data.set_real_array("log_gamma", std::move(log_gamma), {states, states});
  return data;
}

static DataMap large_grouped_data() {
  DataMap grouped = large_recursion_data(4500);
  std::vector<int> group(4500);
  for (size_t t = 0; t < group.size(); ++t) group[t] = 1 + int(t * t % 5);
  grouped.set_int_array("group", std::move(group));
  return grouped;
}

static void large_recursion_tests() {
  const auto small = compile_fixture("structured_large_recursion",
                                     large_recursion_data(200), Mode::Auto);
  check(retained(small) == nullptr, "a small recursion is unrolled");
  test_setenv("STANLI_PROFILE_PREP", "1");
  stanli_test::StdoutCapture prep_captured(stderr);
  const auto large = compile_fixture("structured_large_recursion",
                                     large_recursion_data(4500), Mode::Auto);
  const std::string prep_log = prep_captured.finish();
  test_unsetenv("STANLI_PROFILE_PREP");
  check(retained(large) != nullptr, "a large recursion is kept as a loop");
  check(prep_log.find("graph=budget_log_prob") == std::string::npos,
        "large recursion retains early without budget_log_prob discard");
  const auto unrolled = compile_fixture("structured_large_recursion",
                                        large_recursion_data(4500), Mode::Off);
  check(retained(unrolled) == nullptr, "structured loops off unrolls it");
  compare_gradients(large, unrolled,
                    {{.1, -.2, .3, .5, -.4, .2}, {1, 0, -1, 2, -2, -.5}},
                    "retained recursion target matches unrolled",
                    "retained recursion gradient matches unrolled");
}

static void large_refused_tests() {
  const DataMap grouped = large_grouped_data();
  // A slice of varying length makes the retained loop refuse, so the loop
  // is unrolled a second time. That must start from the data accumulator's
  // value before the loop, not after it.
  compare_gradients(
      compile_fixture("structured_large_refused", grouped, Mode::Auto),
      compile_fixture("structured_large_refused", grouped, Mode::Off),
      {{.1, -.2, .3, .5, -.4, .2}},
      "target after a refused large loop matches unrolled",
      "gradient after a refused large loop matches unrolled");
}

static void large_sized_tests() {
  const DataMap grouped = large_grouped_data();
  // Counts kept by a retained loop would exist only at run time, too late
  // to size the vector declared after it.
  const auto sized =
      compile_fixture("structured_large_sized", grouped, Mode::Auto);
  check(retained(sized) == nullptr,
        "a large loop that counts into an outer integer is unrolled");
  compare_gradients(
      sized, compile_fixture("structured_large_sized", grouped, Mode::Off),
      {{.1, -.2, .3, .5, -.4, .2}}, "target sized by loop counts",
      "gradient sized by loop counts");
}

static void large_scratch_tests() {
  const int trips = 13000;
  DataMap mixture = large_loop_data("N", trips, 6);
  mixture.set_real_array("w", std::vector<double>(6, 1.0 / 6));
  test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
  stanli_test::StdoutCapture captured(stderr);
  const auto scratch =
      compile_fixture("structured_large_scratch", mixture, Mode::Auto);
  const std::string line = unrolled_line(captured.finish(), "n");
  test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
  const auto field = [&](const std::string& name) -> size_t {
    const size_t at = line.find(" " + name + "=");
    return at == std::string::npos
               ? 0
               : std::stoul(line.substr(at + name.size() + 2));
  };
  check(retained(scratch) == nullptr,
        "a large loop over a scratch array is unrolled");
  check(field("dep") == 0 && field("ops") >= size_t{1} << 19 &&
            field("delta") >= 32 * size_t(trips),
        "the scratch loop is large enough to be kept otherwise");
}

struct LargeLoopCase {
  const char* name;
  void (*run)();
};
static const LargeLoopCase large_loop_cases[] = {
    {"recursion", large_recursion_tests},
    {"refused", large_refused_tests},
    {"sized", large_sized_tests},
    {"scratch", large_scratch_tests}};

static void automatic_policy_tests() {
  const auto small_auto = compile_fixture("structured_counted", 4, Mode::Auto);
  const auto small_off = compile_fixture("structured_counted", 4, Mode::Off);
  check(retained(small_auto) == nullptr,
        "small scalar loop stays on the legacy path by default");
  check(same_graph_shape(small_auto.graph, small_off.graph),
        "small automatic graph matches the legacy graph");
  compare_gradients(small_auto, small_off, {{.1, .7}},
                    "small auto target parity", "small auto gradient parity");

  const auto hazard_auto = compile_fixture("structured_nested", 32, Mode::Auto);
  const auto hazard_off = compile_fixture("structured_nested", 32, Mode::Off);
  const StructuredLoop* hazard_plan = retained(hazard_auto);
  check(hazard_plan != nullptr,
        "outer repeated nested-control hazard selects OP_LOOP");
  if (hazard_plan) check_native_only(*hazard_plan, "auto body is native-only");
  compare_gradients(hazard_auto, hazard_off, {{.1, .7}, {-.2, .3}},
                    "auto hazard target parity", "auto hazard gradient parity");

  std::string renamed = fixture_mir("structured_nested");
  size_t position = 0;
  while ((position = renamed.find("state", position)) != std::string::npos) {
    renamed.replace(position, 5, "accumulation");
    position += 12;
  }
  test_unsetenv("STANLI_STRUCTURED_LOOPS");
  DataMap renamed_data;
  renamed_data.set_int("N", 32);
  const auto renamed_auto = compile_model(renamed, renamed_data);
  check(retained(renamed_auto) != nullptr,
        "alpha-renaming preserves automatic structural selection");

  check(throws<CompileError>([] {
          (void)compile_fixture("structured_auto_refusal", 32, Mode::Force);
        }),
        "unsupported native candidate is identified");
  const auto refused_auto =
      compile_fixture("structured_auto_refusal", 32, Mode::Auto);
  const auto refused_off =
      compile_fixture("structured_auto_refusal", 32, Mode::Off);
  check(retained(refused_auto) == nullptr,
        "unsupported automatic candidate falls back to legacy");
  check(same_graph_shape(refused_auto.graph, refused_off.graph),
        "refused candidate leaves no partial graph state");
  compare_gradients(refused_auto, refused_off, {{.25}, {-1.5}},
                    "refusal target parity", "refusal gradient parity");

  const auto recurrence_auto =
      compile_fixture("structured_counted", 64, Mode::Auto);
  const auto recurrence_off =
      compile_fixture("structured_counted", 64, Mode::Off);
  check(retained(recurrence_auto) == nullptr,
        "control-free recurrence stays on the legacy path");
  check(same_graph_shape(recurrence_auto.graph, recurrence_off.graph),
        "control-free automatic graph matches the legacy graph");

  const auto param_if_auto =
      compile_fixture("structured_param_if", observed_data(64), Mode::Auto);
  const auto param_if_off =
      compile_fixture("structured_param_if", observed_data(64), Mode::Off);
  const StructuredLoop* param_if_plan = retained(param_if_auto);
  check(param_if_plan != nullptr,
        "parameter-dependent branch in a data loop selects OP_LOOP");
  if (param_if_plan) {
    check(has_kind(param_if_plan->root, Node::If), "retained parameter branch");
    check_native_only(*param_if_plan, "parameter branch body is native-only");
  }
  compare_gradients(
      param_if_auto, param_if_off, {{.4, .2}, {-.3, -.1}, {1.5, .7}},
      "parameter branch target parity", "parameter branch gradient parity");

  const auto data_if_auto =
      compile_fixture("structured_data_if", observed_data(64), Mode::Auto);
  const auto data_if_off =
      compile_fixture("structured_data_if", observed_data(64), Mode::Off);
  check(retained(data_if_auto) == nullptr,
        "data-only branch in a data loop stays on the legacy path");
  check(same_graph_shape(data_if_auto.graph, data_if_off.graph),
        "data-only branch automatic graph matches the legacy graph");

  const auto while_auto =
      compile_fixture("structured_while_top", 40, Mode::Auto);
  const auto while_off = compile_fixture("structured_while_top", 40, Mode::Off);
  const StructuredLoop* while_plan = retained(while_auto);
  check(while_plan != nullptr, "top-level while selects OP_LOOP");
  if (while_plan) {
    check(has_kind(while_plan->root, Node::While), "retained top-level while");
    check_native_only(*while_plan, "top-level while body is native-only");
  }
  compare_gradients(while_auto, while_off, {{.3}, {-.8}},
                    "top-level while target parity",
                    "top-level while gradient parity");
}

static std::string graph_text(const CompiledModel& cm) {
  std::string text;
  GraphPrintInfo info;
  info.fills = &cm.fills;
  print_graph(text, cm.graph, info);
  return text;
}

static void region_range_cache_tests() {
  struct Case {
    const char* name;
    Mode mode;
    DataMap data;
  };
  auto counted = [](const char* n, int64_t v) {
    DataMap d;
    d.set_int(n, v);
    return d;
  };
  std::vector<Case> cases;
  cases.push_back(
      {"structured_arrays", Mode::Auto,
       DataMap::from_json_file("tests/fixtures/structured_arrays.json")});
  cases.push_back(
      {"structured_checks", Mode::Auto,
       DataMap::from_json_file("tests/fixtures/structured_checks.json")});
  cases.push_back({"structured_counted", Mode::Auto, counted("N", 64)});
  cases.push_back({"structured_data_if", Mode::Auto, observed_data(64)});
  cases.push_back({"structured_direct_index", Mode::Force, counted("N", 4)});
  cases.push_back({"structured_exits", Mode::Force, counted("N", 6)});
  cases.push_back({"structured_matrix_ops", Mode::Auto, DataMap{}});
  cases.push_back({"structured_nested", Mode::Auto, counted("N", 32)});
  cases.push_back({"structured_param_if", Mode::Auto, observed_data(64)});
  cases.push_back(
      {"structured_prefer_shape", Mode::Prefer,
       DataMap::from_json_file("tests/fixtures/structured_prefer_shape.json")});
  cases.push_back({"structured_while_top", Mode::Auto, counted("N", 40)});
  cases.push_back({"structured_auto_refusal", Mode::Auto, counted("N", 32)});
  {
    DataMap d;
    d.set_int("N", 40);
    std::vector<int> gap(40);
    for (int i = 0; i < 40; ++i)
      gap[static_cast<size_t>(i)] = ((i * 3 + 2) % 8) + 1;
    d.set_int_array("gap", std::move(gap));
    cases.push_back({"structured_carried_span", Mode::Auto, std::move(d)});
  }

  for (const auto& c : cases) {
    test_unsetenv("STANLI_NO_REGION_RANGE_CACHE");
    const auto cache_on = compile_fixture(c.name, c.data, c.mode);
    test_setenv("STANLI_NO_REGION_RANGE_CACHE", "1");
    const auto cache_off = compile_fixture(c.name, c.data, c.mode);
    test_unsetenv("STANLI_NO_REGION_RANGE_CACHE");
    check(
        graph_text(cache_on) == graph_text(cache_off),
        (std::string("region range cache byte-identical: ") + c.name).c_str());
  }
}

// logA[t] in a retained loop reads one whole row whose index changes every
// trip, so the read cannot become a fixed gather.
static void row_index_tests() {
  auto data = [](int rows, int last) {
    DataMap d;
    d.set_int("N", rows);
    d.set_int("L", last);
    return d;
  };
  const auto native =
      compile_fixture("structured_row_index", data(12, 12), Mode::Prefer);
  const auto legacy =
      compile_fixture("structured_row_index", data(12, 12), Mode::Off);
  check(retained(native) != nullptr, "row index fixture retains OP_LOOP");
  bool row_read = false;
  for (const auto& loop : native.graph.ops) {
    if (loop.opcode != OP_LOOP) continue;
    const auto& plan = *static_cast<const StructuredLoop*>(loop.udata);
    std::function<void(const Node&)> visit = [&](const Node& node) {
      if (node.kind == Node::KernelCall && node.active) {
        const Op& op = plan.body.ops[static_cast<size_t>(node.op)];
        const auto* spec = static_cast<const DynamicIndexSpec*>(op.udata);
        row_read |= op.opcode == OP_INDEX_DYNAMIC && spec &&
                    spec->axes.size() == 2 && !spec->matrix_leaf &&
                    spec->axes[0].kind == DynamicIndexSpec::Axis::Single &&
                    spec->axes[1].kind == DynamicIndexSpec::Axis::All &&
                    spec->axes[1].extent == 3;
      }
      for (const auto& child : node.children) visit(child);
    };
    visit(plan.root);
  }
  check(row_read, "row index fixture reads whole rows by a dynamic index");
  compare_gradients(native, legacy, {{.1, -.4, .9}, {-1.2, .3, .5}, {0, 0, 0}},
                    "row index target parity", "row index gradient parity");

  std::string error;
  try {
    const auto past_end =
        compile_fixture("structured_row_index", data(6, 7), Mode::Prefer);
    check(retained(past_end) != nullptr,
          "row index past the end still retains OP_LOOP");
    Executor executor(past_end.graph);
    past_end.bind(executor);
    std::vector<double> gradient(3);
    std::fill(executor.params_data(), executor.params_data() + 3, .2);
    (void)executor.gradient(gradient.data());
  } catch (const std::exception& e) {
    error = e.what();
  }
  check(error ==
            "array[uni, ...] index: accessing element out of range. index 7 "
            "out of range; expecting index to be between 1 and 6",
        "row index past the end reports Stan's error, as unrolled");
  test_unsetenv("STANLI_STRUCTURED_LOOPS");
}

static void prefer_parent_tests() {
  DataMap data;
  data.set_int("N", 1);
  std::optional<CompiledModel> prefer;
  try {
    prefer = compile_fixture("structured_prefer_shape", data, Mode::Prefer);
  } catch (const CompileError& error) {
    std::printf("  %s\n", error.what());
  }
  check(prefer.has_value(),
        "prefer compiles a shape query on an indexed value");
  if (!prefer) return;
  const auto legacy =
      compile_fixture("structured_prefer_shape", data, Mode::Off);
  check(retained(*prefer) == nullptr, "prefer finds no loop to retain");
  check(same_graph_shape(prefer->graph, legacy.graph),
        "prefer leaves loop-free lowering on the legacy path");
  compare_gradients(*prefer, legacy, {{.5, -.2, .1}, {-1.0, .4, .3}},
                    "prefer target parity", "prefer gradient parity");
}

static void direct_index_lowering_tests() {
  test_unsetenv("STANLI_NO_STRUCTURED_DIRECT_INDEX_INPUTS");
  const auto direct =
      compile_fixture("structured_direct_index", 4, Mode::Force);
  test_setenv("STANLI_NO_STRUCTURED_DIRECT_INDEX_INPUTS", "1");
  const auto packed =
      compile_fixture("structured_direct_index", 4, Mode::Force);
  test_unsetenv("STANLI_NO_STRUCTURED_DIRECT_INDEX_INPUTS");
  const StructuredLoop* direct_plan = retained(direct);
  const StructuredLoop* packed_plan = retained(packed);
  check(direct_plan && packed_plan,
        "direct-index ablation keeps structured execution");
  size_t direct_reads = 0, direct_updates = 0, direct_concats = 0,
         packed_reads = 0, packed_updates = 0, packed_concats = 0;
  bool direct_multi_selector = false;
  size_t in_place = 0;
  std::function<void(const Node&)> count_in_place = [&](const Node& node) {
    in_place += node.kind == Node::KernelCall && node.storage == Node::InPlace;
    for (const auto& child : node.children) count_in_place(child);
  };
  if (direct_plan) {
    count_in_place(direct_plan->root);
    for (const auto& op : direct_plan->body.ops) {
      direct_concats += op.opcode == OP_CONCAT2;
      if (op.opcode == OP_SET_INDEX_DYNAMIC) {
        const auto* spec = static_cast<const DynamicIndexSpec*>(op.udata);
        if (spec && spec->input_count > 0) {
          ++direct_updates;
          check(op.n_in == spec->input_count && op.n_in >= 4 && op.n_in <= 6 &&
                    spec->rhs_input == op.n_in - 1,
                "indexed updates bind direct selectors before the RHS");
        }
      } else if (op.opcode == OP_INDEX_DYNAMIC) {
        const auto* spec = static_cast<const DynamicIndexSpec*>(op.udata);
        if (spec && spec->input_count > 0) {
          ++direct_reads;
          check(op.n_in == spec->input_count && op.n_in == 3,
                "two-axis read binds direct selector inputs");
          direct_multi_selector |=
              direct_plan->body.slots[static_cast<size_t>(op.in[1])].len > 1 ||
              direct_plan->body.slots[static_cast<size_t>(op.in[2])].len > 1;
        }
      }
    }
  }
  check(in_place > 0, "lowered indexed assignment is fused in place");
  if (packed_plan)
    for (const auto& op : packed_plan->body.ops) {
      packed_concats += op.opcode == OP_CONCAT2;
      if (op.opcode == OP_INDEX_DYNAMIC) {
        ++packed_reads;
        const auto* spec = static_cast<const DynamicIndexSpec*>(op.udata);
        check(spec && spec->input_count == 0 && spec->rhs_input == -1 &&
                  op.n_in == 2,
              "direct-index ablation preserves packed read ABI");
      } else if (op.opcode == OP_SET_INDEX_DYNAMIC) {
        ++packed_updates;
        const auto* spec = static_cast<const DynamicIndexSpec*>(op.udata);
        check(spec && spec->input_count == 0 && spec->rhs_input == -1 &&
                  op.n_in == 3,
              "direct-index ablation preserves packed update ABI");
      }
    }
  check(direct_reads > 0 && packed_reads >= direct_reads,
        "structured model exposes direct-index read sites");
  check(direct_multi_selector,
        "fixed-capacity multi-index binds a direct data operand");
  check(direct_updates > 0 && packed_updates >= direct_updates,
        "structured model exposes direct-index update sites");
  check(direct_concats < packed_concats,
        "direct selectors remove packing operations");
  compare_gradients(direct, packed, {{.1, .7}, {-.2, .3}, {0, .5}},
                    "direct-index value parity",
                    "direct-index gradient parity");
  const auto legacy = compile_fixture("structured_direct_index", 4, Mode::Off);
  compare_gradients(direct, legacy, {{.1, .7}, {-.2, .3}},
                    "direct-index legacy value parity",
                    "direct-index legacy gradient parity");
}

static DataMap runtime_slice_data(int op) {
  DataMap data;
  data.set_int("N", 5);
  data.set_int_array("nobs", {3, 1, 2});
  data.set_int("op", op);
  return data;
}

using Var = stan::math::var;

static std::optional<CompiledModel> try_compile_fixture(const char* name,
                                                        const DataMap& data,
                                                        Mode mode) {
  try {
    return compile_fixture(name, data, mode);
  } catch (const std::exception& e) {
    std::printf("  %s: %s\n", name, e.what());
    return std::nullopt;
  }
}

static void check_reference_point(
    const CompiledModel& model, const std::vector<double>& point,
    const std::function<Var(const std::vector<Var>&)>& lp, const char* name) {
  std::vector<Var> inputs(point.begin(), point.end());
  Var value = lp(inputs);
  std::vector<double> expected;
  value.grad(inputs, expected);
  Executor ex(model.graph);
  model.bind(ex);
  std::copy(point.begin(), point.end(), ex.params_data());
  std::vector<double> gradient(point.size());
  close(ex.gradient(gradient.data()), value.val(), name);
  for (size_t i = 0; i < point.size(); ++i)
    close(gradient[i], expected[i], name);
  stan::math::recover_memory();
}

static void zero_length_matrix_udf_tests() {
  const DataMap data =
      DataMap::from_json_file("tests/fixtures/structured_zero_matrix_udf.json");
  const auto& y = data.at("y").r;
  const auto lp = [&](const std::vector<Var>& u) {
    using namespace stan::math;
    const Var mu = u[0], sigma = exp(u[1]);
    Var s = 0, total = u[1];
    for (const double yn : y) {
      s = tanh(0.8 * s + u[2] * yn + u[3] * 0.5);
      total += normal_lpdf(yn, mu + s, sigma);
    }
    return total + normal_lpdf(mu, 0, 2) + lognormal_lpdf(sigma, 0, 1) +
           normal_lpdf(u[2], 0, 1) + normal_lpdf(u[3], 0, 1);
  };
  const std::vector<std::vector<double>> points = {
      {.2, -.3, .5, -.4}, {-.1, .4, 1.1, .3}, {.7, 0., -.6, .9}};
  const auto structured =
      try_compile_fixture("structured_zero_matrix_udf", data, Mode::Prefer);
  size_t loops = 0;
  if (structured)
    for (const auto& op : structured->graph.ops) loops += op.opcode == OP_LOOP;
  check(loops == 1 && structured->graph.ops.size() < 64,
        "zero-length matrix assigned from a UDF keeps its loop structured");
  if (loops != 1) return;
  for (const auto& point : points)
    check_reference_point(*structured, point, lp,
                          "zero-length matrix UDF reference");
  const auto legacy =
      try_compile_fixture("structured_zero_matrix_udf", data, Mode::Off);
  check(legacy.has_value() && retained(*legacy) == nullptr,
        "zero-length matrix UDF unrolled lowering");
  if (legacy)
    compare_gradients(*structured, *legacy, points,
                      "zero-length matrix UDF value parity",
                      "zero-length matrix UDF gradient parity");
}

static void sequence_local_tests() {
  const DataMap data =
      DataMap::from_json_file("tests/fixtures/structured_sequence_local.json");
  const auto& y = data.at("y").r;
  const auto lp = [&](const std::vector<Var>& u) {
    using namespace stan::math;
    const Var mu = u[0], sigma = exp(u[1]);
    Var s = 0, total = u[1];
    for (const double yn : y) {
      for (const int k : {0, 2, 1, 3}) s = 0.9 * s + 0.1 * k * yn - 0.05 * mu;
      total += normal_lpdf(yn, mu + s, sigma);
    }
    return total + normal_lpdf(mu, 0, 2) + lognormal_lpdf(sigma, 0, 1);
  };
  const auto model =
      try_compile_fixture("structured_sequence_local", data, Mode::Prefer);
  size_t loops = 0;
  if (model)
    for (const auto& op : model->graph.ops) loops += op.opcode == OP_LOOP;
  check(loops == 1 && model->graph.ops.size() < 64,
        "a for-loop sequence local keeps its loop structured");
  if (loops != 1) return;
  for (const auto& point :
       std::vector<std::vector<double>>{{.2, -.3}, {-.1, .4}, {.7, 0.}})
    check_reference_point(*model, point, lp, "for-loop sequence reference");
}

static void ambiguous_return_shape_tests() {
  const DataMap data = DataMap::from_json_file(
      "tests/fixtures/structured_ambiguous_return.json");
  const auto& y = data.at("y").r;
  const auto lp = [&](const std::vector<Var>& u) {
    using namespace stan::math;
    Var total = 0;
    for (size_t n = 1; n <= y.size(); ++n)
      total += -0.5 * (n % 2 == 0 ? 2 : 3) * square(y[n - 1] - u[0]);
    return total;
  };
  const auto model =
      try_compile_fixture("structured_ambiguous_return", data, Mode::Prefer);
  check(model.has_value(), "ambiguous return shape compiles");
  if (!model) return;
  check(retained(*model) == nullptr,
        "return shapes that differ between iterations refuse the structured "
        "loop");
  for (const double mu : {-.4, .3, 1.2})
    check_reference_point(*model, {mu}, lp, "ambiguous return shape reference");
}

// Retains every loop of the fixture under Prefer and checks the log density,
// gradient and write_array output `fit` against the unrolled loops.
static void ragged_parity_tests(const std::string& fixture,
                                const std::string& label) {
  const DataMap data =
      DataMap::from_json_file("tests/fixtures/" + fixture + ".json");
  test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
  stanli_test::StdoutCapture captured(stderr);
  const auto native = try_compile_fixture(fixture.c_str(), data, Mode::Prefer);
  const std::string diagnostics = captured.finish();
  test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
  check(native.has_value(), (label + " model compiles").c_str());
  if (!native) return;
  check(diagnostics.find("stanli_structured selected") != std::string::npos,
        (label + " loop is selected for retention").c_str());
  check(diagnostics.find("refused") == std::string::npos,
        (label + " refuses no loop").c_str());
  check(retained(*native) != nullptr,
        (label + " loop retains OP_LOOP").c_str());
  const auto legacy = compile_fixture(fixture, data, Mode::Off);
  const size_t width = static_cast<size_t>(native->n_unconstrained);
  std::vector<std::vector<double>> points;
  for (double shift : {0.0, .3, -.7}) {
    std::vector<double> point(width);
    for (size_t i = 0; i < width; ++i)
      point[i] = shift + .4 * std::sin(1.7 * double(i) + shift);
    points.push_back(std::move(point));
  }
  compare_gradients(*native, legacy, points, (label + " target parity").c_str(),
                    (label + " gradient parity").c_str());

  check(native->write_array && !native->write_array->interp &&
            legacy.write_array && !legacy.write_array->interp,
        (label + " outputs compile").c_str());
  if (!native->write_array || native->write_array->interp ||
      !legacy.write_array || legacy.write_array->interp)
    return;
  check(std::any_of(native->write_array->graph.ops.begin(),
                    native->write_array->graph.ops.end(),
                    [](const Op& op) { return op.opcode == OP_LOOP; }),
        (label + " write_array retains OP_LOOP").c_str());
  // One executor per model, so later points replay the recorded loop.
  Executor native_wa(native->write_array->graph),
      legacy_wa(legacy.write_array->graph);
  native->write_array->bind(native_wa);
  legacy.write_array->bind(legacy_wa);
  const auto fit = [&](const CompiledModel& model, Executor& ex,
                       const std::vector<double>& point) {
    std::copy(point.begin(), point.end(), ex.params_data());
    ex.run_forward_only();
    for (const auto& column : model.write_array->columns)
      if (column.name == "fit") return ex.value_ptr(column.slot)[0];
    check(false, (label + " write_array has fit").c_str());
    return 0.0;
  };
  for (const auto& point : points)
    close(fit(*native, native_wa, point), fit(legacy, legacy_wa, point),
          (label + " write_array parity").c_str());
}

// Ragged models build each group's row range from per-group data inside the
// loop, so the extent and endpoints of linspaced_int_array are only known at
// run time.
static void ragged_linspaced_tests() {
  ragged_parity_tests("structured_ragged_linspaced", "ragged linspaced");
}

// A matrix indexed by such a range has a runtime row count, and its product
// with a vector inherits it.
static void ragged_matvec_tests() {
  ragged_parity_tests("structured_ragged_matvec", "ragged matvec");
}

// A square leading block of an array of matrices, L[g, :m[g], :m[g]], has
// runtime rows and columns. Its product with a vector of runtime length must
// check at execution time that the inner extents agree.
static void ragged_square_matvec_tests() {
  ragged_parity_tests("structured_ragged_square_matvec",
                      "ragged square matvec");
}

// After stanc inlines a user function into the loop, a local sized by an
// integer computed from a data argument needs a capacity from that data. A
// call that stanc leaves in place needs the same capacity from its argument.
static void udf_local_capacity_tests() {
  ragged_parity_tests("structured_udf_local_capacity", "udf local capacity");
  ragged_parity_tests("structured_udf_local_capacity_o0",
                      "udf call local capacity");
}

// When the inner extents differ on one trip, the retained product reports the
// mismatch as Stan's multiply does.
static void ragged_square_matvec_mismatch_tests() {
  const DataMap data = DataMap::from_json_file(
      "tests/fixtures/structured_ragged_matvec_mismatch.json");
  const auto native = try_compile_fixture("structured_ragged_matvec_mismatch",
                                          data, Mode::Prefer);
  check(native && retained(*native) != nullptr,
        "mismatched square matvec retains OP_LOOP");
  if (!native || !retained(*native)) return;
  Executor ex(native->graph);
  native->bind(ex);
  std::fill_n(ex.params_data(), native->n_unconstrained, 0.25);
  std::vector<double> gradient(static_cast<size_t>(native->n_unconstrained));
  check(throws<std::invalid_argument>(
            [&] { (void)ex.gradient(gradient.data()); },
            "multiply: Columns of m1 (3) and Rows of m2 (1) must match in "
            "size"),
        "mismatched square matvec reports Stan's size error");
}

static void runtime_local_shape_tests() {
  for (Mode mode : {Mode::Auto, Mode::Force}) {
    const auto model =
        compile_fixture("structured_local_shape", DataMap{}, mode);
    check(retained(model) != nullptr,
          "runtime local shape uses the existing structured engine");
    check(model.write_array && !model.write_array->interp,
          "runtime local shape outputs compile");
    if (!model.write_array || model.write_array->interp) continue;
    Executor ex(model.graph), wa(model.write_array->graph);
    model.bind(ex);
    model.write_array->bind(wa);
    for (double x : {-.3, .2, 0., -.4, .3}) {
      const double n = x > 0 ? 1 : (x < 0 ? 2 : 0);
      const double s = 32 * n * (x + 2);
      ex.params_data()[0] = wa.params_data()[0] = x;
      double gradient = 0;
      close(ex.gradient(&gradient), s - .5 * x * x,
            "local size and num_elements use logical extent");
      close(gradient, 32 * n - x,
            "runtime local shape preserves gradients across calls");
      wa.run_forward_only();
      bool found = false;
      for (const auto& column : model.write_array->columns) {
        if (column.name != "s") continue;
        found = true;
        close(wa.value_ptr(column.slot)[0], s,
              "runtime local shape preserves output values across calls");
      }
      check(found, "runtime local shape has its scalar output");
    }
  }
}

// A slice whose upper bound is a loop-carried integer keeps the declared
// capacity as its storage, so every consumer of one has to be told where the
// live values stop. The flat model spells the same arithmetic over a
// compile-time trip count, where the extents fold.
static double written_s(const CompiledModel& model,
                        const std::vector<double>& point) {
  Executor ex(model.graph);
  model.bind(ex);
  std::copy(point.begin(), point.end(), ex.params_data());
  ex.run_forward_only();
  if (model.write_array && model.write_array->interp) {
    WaRng rng(1234);
    const std::vector<double> row =
        model.write_array->interp->eval(model.constrained_env(ex), rng);
    const std::vector<std::string> names =
        CompiledModel::csv_names(model.write_array->interp->columns());
    for (size_t i = 0; i < names.size() && i < row.size(); ++i)
      if (names[i] == "s") return row[i];
  } else if (model.write_array && !model.write_array->truncated) {
    Executor wex(model.write_array->graph);
    model.write_array->bind(wex);
    std::copy(point.begin(), point.end(), wex.params_data());
    wex.run_forward_only();
    for (const auto& column : model.write_array->columns)
      if (column.name == "s") return wex.value_ptr(column.slot)[0];
  }
  check(false, "runtime slice write_array has s");
  return 0;
}

static void runtime_slice_tests() {
  static const char* const names[] = {"",
                                      "log_sum_exp",
                                      "extrema",
                                      "num_elements",
                                      "sum and prod",
                                      "normal_lpdf",
                                      "elementwise product",
                                      "dot product",
                                      "moments",
                                      "reduction of an elementwise result",
                                      "matrix_exp of a runtime submatrix"};
  std::vector<double> point(14);
  for (size_t i = 0; i < point.size(); ++i) point[i] = 0.2 * double(i) - 0.9;
  for (int op = 1; op <= 10; ++op) {
    const auto loop =
        compile_fixture("dynslice", runtime_slice_data(op), Mode::Auto);
    const auto flat =
        compile_fixture("dynsliceflat", runtime_slice_data(op), Mode::Auto);
    check(retained(loop) != nullptr, "runtime slice model runs the loop");
    check(retained(flat) == nullptr, "flat runtime slice model has no loop");
    Executor a(loop.graph), b(flat.graph);
    loop.bind(a);
    flat.bind(b);
    std::vector<double> ga(14), gb(14);
    for (int again = 0; again < 2; ++again) {
      std::vector<double> at = point;
      if (again)
        for (double& q : at) q = 0.3 - q;
      std::copy(at.begin(), at.end(), a.params_data());
      std::copy(at.begin(), at.end(), b.params_data());
      const double va = a.gradient(ga.data()), vb = b.gradient(gb.data());
      if (va != vb) {
        std::printf("  %s: %.17g != %.17g\n", names[op], va, vb);
        check(false, "runtime slice value");
      }
      for (size_t i = 0; i < ga.size(); ++i)
        if (!near(ga[i], gb[i])) {
          std::printf("  %s g%zu: %.17g != %.17g\n", names[op], i, ga[i],
                      gb[i]);
          check(false, "runtime slice gradient");
        }
      close(written_s(loop, at), written_s(flat, at),
            "runtime slice write_array");
    }
  }

  // The series whose `while` advances k past two terms, against the value
  // CmdStan computes for it.
  DataMap theta;
  theta.set_real("theta", std::exp(0.1));
  const auto series =
      compile_fixture("dynseries", std::move(theta), Mode::Force);
  Executor ex(series.graph);
  series.bind(ex);
  ex.params_data()[0] = 0.5;
  std::vector<double> g(static_cast<size_t>(series.n_unconstrained));
  close(ex.gradient(g.data()), -0.81912447467137883, "runtime slice series");
}

// A runtime-length selector reaches the index kernel as a fixed-capacity
// buffer with its live count beside it. The packing route and the direct one
// have to agree about that.
static void runtime_index_tests() {
  static const char* const names[] = {"", "gather", "matrix slice shape",
                                      "array slice size"};
  std::vector<double> point(14);
  for (size_t i = 0; i < point.size(); ++i) point[i] = 0.15 * double(i) - 0.8;
  for (int packed = 0; packed < 2; ++packed) {
    if (packed)
      test_setenv("STANLI_NO_STRUCTURED_DIRECT_INDEX_INPUTS", "1");
    else
      test_unsetenv("STANLI_NO_STRUCTURED_DIRECT_INDEX_INPUTS");
    for (int op = 1; op <= 3; ++op) {
      const auto loop =
          compile_fixture("dynindex", runtime_slice_data(op), Mode::Auto);
      const auto flat =
          compile_fixture("dynindexflat", runtime_slice_data(op), Mode::Auto);
      check(retained(loop) != nullptr, "runtime index model runs the loop");
      check(retained(flat) == nullptr, "flat runtime index model has no loop");
      Executor a(loop.graph), b(flat.graph);
      loop.bind(a);
      flat.bind(b);
      std::vector<double> ga(14), gb(14);
      std::copy(point.begin(), point.end(), a.params_data());
      std::copy(point.begin(), point.end(), b.params_data());
      const double va = a.gradient(ga.data()), vb = b.gradient(gb.data());
      if (va != vb) {
        std::printf("  %s: %.17g != %.17g\n", names[op], va, vb);
        check(false, "runtime index value");
      }
      for (size_t i = 0; i < ga.size(); ++i)
        if (!near(ga[i], gb[i])) {
          std::printf("  %s g%zu: %.17g != %.17g\n", names[op], i, ga[i],
                      gb[i]);
          check(false, "runtime index gradient");
        }
      close(written_s(loop, point), written_s(flat, point),
            "runtime index write_array");
    }
  }
  test_unsetenv("STANLI_NO_STRUCTURED_DIRECT_INDEX_INPUTS");

  std::string leaf_width;
  try {
    (void)compile_fixture("dynindex", runtime_slice_data(7), Mode::Force);
  } catch (const CompileError& e) {
    leaf_width = e.what();
  }
  check(leaf_width.find("num_elements") != std::string::npos,
        "num_elements declines a rank-2 runtime view");

  for (int op = 4; op <= 6; ++op) {
    std::string mixed;
    try {
      (void)compile_fixture("dynindex", runtime_slice_data(op), Mode::Force);
    } catch (const CompileError& e) {
      mixed = e.what();
    }
    if (mixed.find("full-extent operand") == std::string::npos) {
      std::printf("  op %d: %s\n", op, mixed.c_str());
      check(false, "a full-width operand beside a runtime-length one refuses");
    }
  }
}

static void memo_int_forward(KernelCtx& context) {
  find_kernel(OP_INT_ARITH)->forward(context);
}
static void memo_compare_forward(KernelCtx& context) {
  find_kernel(OP_COMPARE)->forward(context);
}
static void memo_index_forward(KernelCtx& context) {
  find_kernel(OP_INDEX_DYNAMIC)->forward(context);
}

// theta * sum(1..n) where the sum is an integer chain on the data import n.
static std::shared_ptr<StructuredLoop> memo_counter_plan(bool with_break) {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int n = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1);
  const int three = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int acc = plan->body.add_slot(1, false);
  plan->fills.push_back({acc, {0}});
  const int next = plan->body.add_slot(1, false);
  const int stop = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false}, {n, 2, 0, false, true}};
  Node step = call(*plan, OP_INT_ARITH, {acc, iterator}, next);
  const int step_op = step.op;
  std::vector<Node> body;
  if (with_break) {
    Node compare = call(*plan, OP_COMPARE, {iterator, three}, stop);
    plan->body.ops[static_cast<size_t>(compare.op)].variant = 2;
    Node exit;
    exit.kind = Node::Break;
    body.push_back(std::move(compare));
    body.push_back(branch(stop, std::move(exit), sequence({})));
  }
  body.push_back(std::move(step));
  body.push_back(alias(acc, next));
  plan->root = sequence({counted(one, n, iterator, sequence(std::move(body))),
                         call(*plan, OP_MUL, {theta, acc}, result)});
  plan->outputs = {result};
  plan->prepare();
  check(set_forward(plan->root, step_op, memo_int_forward),
        "find memo counter callback");
  return plan;
}

static Evaluation evaluate_memo(Executor& executor, double theta, double n) {
  executor.value_ptr(2)[0] = n;
  return evaluate(executor, theta, 0);
}

// index table[k] > 0 selects the active arm; `active_compare` swaps the
// comparison threshold for theta so the condition depends on a parameter.
static std::shared_ptr<StructuredLoop> memo_branch_plan(bool active_compare) {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int table = plan->body.add_slot(3, false);
  const int k = plan->body.add_slot(1, false);
  const int zero = scalar(*plan, 0);
  const int three = scalar(*plan, 3);
  const int picked = plan->body.add_slot(1, false);
  const int condition = plan->body.add_slot(1, false);
  const int scaled = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false},
                   {table, 2, 0, false, true},
                   {k, 3, 0, false, true}};
  Node index = call(*plan, OP_INDEX_DYNAMIC, {table, k}, picked);
  attach(*plan, index.op, single_spec(3));
  const int index_op = index.op;
  Node compare = call(*plan, OP_COMPARE,
                      {picked, active_compare ? theta : zero}, condition);
  plan->body.ops[static_cast<size_t>(compare.op)].variant = 2;
  const int compare_op = compare.op;
  plan->root =
      sequence({std::move(index), std::move(compare),
                branch(condition,
                       sequence({call(*plan, OP_MUL, {theta, three}, scaled),
                                 alias(result, scaled)}),
                       alias(result, zero))});
  plan->outputs = {result};
  plan->prepare();
  check(set_forward(plan->root, index_op, memo_index_forward) &&
            set_forward(plan->root, compare_op, memo_compare_forward),
        "find memo branch callbacks");
  return plan;
}

static Evaluation evaluate_branch(Executor& executor, double theta,
                                  double table_at_two) {
  executor.value_ptr(2)[0] = 0;
  executor.value_ptr(2)[1] = table_at_two;
  executor.value_ptr(2)[2] = 0;
  executor.value_ptr(3)[0] = 2;
  return evaluate(executor, theta, 0);
}

static void memo_tests() {
  {
    auto plan = memo_counter_plan(false);
    Executor executor(outer(plan, {1, 1}, {1}));
    const Evaluation first = evaluate_memo(executor, .25, 4);
    close(first.value, 2.5, "memo loop first value");
    close(first.gradient[0], 10, "memo loop first gradient");
    const Evaluation second = evaluate_memo(executor, .5, 4);
    close(second.value, 5, "memo loop replayed value");
    close(second.gradient[0], 10, "memo loop replayed gradient");
    const Evaluation third = evaluate_memo(executor, .5, 4);
    check(std::memcmp(&second, &third, sizeof(Evaluation)) == 0,
          "memo replay is bitwise stable");
  }
  {
    auto plan = memo_branch_plan(false);
    Executor executor(outer(plan, {1, 1}, {3, 1}));
    const Evaluation first = evaluate_branch(executor, .25, 5);
    close(first.value, .75, "memo branch first value");
    close(first.gradient[0], 3, "memo branch first gradient");
    const Evaluation second = evaluate_branch(executor, .5, 5);
    close(second.value, 1.5, "memo branch replayed value");
    close(second.gradient[0], 3, "memo branch replayed gradient");
    Executor other(outer(memo_branch_plan(false), {1, 1}, {3, 1}));
    const Evaluation no_arm = evaluate_branch(other, .25, 0);
    close(no_arm.value, 0, "memo branch takes the data-selected arm");
    close(no_arm.gradient[0], 0, "memo branch inactive arm gradient");
  }
  {
    auto plan = memo_branch_plan(true);
    Executor executor(outer(plan, {1, 1}, {3, 1}));
    const Evaluation first = evaluate_branch(executor, .25, 5);
    close(first.value, .75, "dependent branch first value");
    close(first.gradient[0], 3, "dependent branch first gradient");
    const Evaluation second = evaluate_branch(executor, 10, 5);
    close(second.value, 0, "dependent branch switches arms");
    close(second.gradient[0], 0, "dependent branch switched gradient");
  }
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int n = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1);
    const int two = scalar(*plan, 2);
    const int zero = scalar(*plan, 0);
    const int iterator = plan->body.add_slot(1, false);
    const int positive = plan->body.add_slot(1, false);
    const int doubled = plan->body.add_slot(1, false);
    const int acc = plan->body.add_slot(1, false);
    plan->fills.push_back({acc, {0}});
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true, false}, {n, 2, 0, false, true}};
    Node compare = call(*plan, OP_COMPARE, {theta, zero}, positive);
    plan->body.ops[static_cast<size_t>(compare.op)].variant = 2;
    Node step = call(*plan, OP_INT_ARITH, {two, two}, doubled);
    plan->body.ops[static_cast<size_t>(step.op)].variant = 2;
    const int step_op = step.op;
    plan->root = sequence(
        {std::move(compare),
         branch(positive,
                counted(one, n, iterator,
                        sequence({std::move(step), alias(acc, doubled)})),
                sequence({})),
         call(*plan, OP_MUL, {theta, acc}, result)});
    plan->outputs = {result};
    plan->prepare();
    check(set_forward(plan->root, step_op, memo_int_forward),
          "find guarded loop callback");
    Executor executor(outer(plan, {1, 1}, {1}));
    const Evaluation skipped = evaluate_memo(executor, -.5, 3);
    close(skipped.value, 0, "guarded loop skipped value");
    close(skipped.gradient[0], 0, "guarded loop skipped gradient");
    const Evaluation first = evaluate_memo(executor, .25, 3);
    close(first.value, 1, "guarded loop taken value");
    close(first.gradient[0], 4, "guarded loop taken gradient");
    const Evaluation second = evaluate_memo(executor, .5, 3);
    close(second.value, 2, "guarded loop second value");
    close(second.gradient[0], 4, "guarded loop second gradient");
  }
  {
    auto plan = memo_counter_plan(true);
    Executor executor(outer(plan, {1, 1}, {1}));
    const Evaluation first = evaluate_memo(executor, .25, 10);
    close(first.value, 1.5, "memo break loop first value");
    close(first.gradient[0], 6, "memo break loop first gradient");
    const Evaluation second = evaluate_memo(executor, .5, 10);
    close(second.value, 3, "memo break loop replayed value");
    close(second.gradient[0], 6, "memo break loop replayed gradient");

    auto escaping = std::make_shared<StructuredLoop>();
    const int theta = escaping->body.add_slot(1, false);
    const int n = escaping->body.add_slot(1, false);
    const int one = scalar(*escaping, 1);
    const int three = scalar(*escaping, 3);
    const int iterator = escaping->body.add_slot(1, false);
    const int stop = escaping->body.add_slot(1, false);
    const int term = escaping->body.add_slot(1, false);
    const int acc = escaping->body.add_slot(1, false);
    escaping->fills.push_back({acc, {0}});
    const int next = escaping->body.add_slot(1, false);
    escaping->imports = {{theta, 0, 0, true, false}, {n, 2, 0, false, true}};
    Node compare = call(*escaping, OP_COMPARE, {iterator, three}, stop);
    escaping->body.ops[static_cast<size_t>(compare.op)].variant = 2;
    const int compare_op = compare.op;
    Node exit;
    exit.kind = Node::Break;
    escaping->root = counted(
        one, n, iterator,
        sequence(
            {std::move(compare), branch(stop, std::move(exit), sequence({})),
             call(*escaping, OP_MUL, {theta, iterator}, term),
             call(*escaping, OP_ADD, {acc, term}, next), alias(acc, next)}));
    escaping->outputs = {acc};
    prepare_kernels(*escaping);
    check(set_forward(escaping->root, compare_op, memo_compare_forward),
          "find escaping break callback");
    Executor escaping_executor(outer(escaping, {1, 1}, {1}));
    const Evaluation escaped = evaluate_memo(escaping_executor, .25, 10);
    close(escaped.value, 1.5, "escaping break value");
    close(escaped.gradient[0], 6, "escaping break gradient");
    const Evaluation replayed = evaluate_memo(escaping_executor, .5, 10);
    close(replayed.value, 3, "escaping break replayed value");
    close(replayed.gradient[0], 6, "escaping break replayed gradient");
  }
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int k = plan->body.add_slot(1, false);
    const int zero = scalar(*plan, 0);
    const int one = scalar(*plan, 1);
    const int two = scalar(*plan, 2);
    const int three = scalar(*plan, 3);
    const int x = plan->body.add_slot(1, false);
    const int scaled = plan->body.add_slot(1, false);
    const int condition = plan->body.add_slot(1, false);
    const int result = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true, false}, {k, 2, 0, false, true}};
    Node compare = call(*plan, OP_COMPARE, {k, two}, condition);
    plan->body.ops[static_cast<size_t>(compare.op)].variant = 4;
    plan->root = sequence({call(*plan, OP_MUL, {theta, three}, scaled),
                           alias(x, scaled), std::move(compare),
                           branch(condition, sequence({}), alias(x, zero)),
                           call(*plan, OP_MUL, {x, one}, result)});
    plan->outputs = {result};
    plan->prepare();
    Executor executor(outer(plan, {1, 1}, {1}));
    const Evaluation first = evaluate_memo(executor, .25, 2);
    close(first.value, .75, "untaken data-only overwrite first value");
    close(first.gradient[0], 3, "untaken data-only overwrite first gradient");
    const Evaluation second = evaluate_memo(executor, .5, 2);
    close(second.value, 1.5, "untaken data-only overwrite second value");
    close(second.gradient[0], 3, "untaken data-only overwrite second gradient");
  }
  {
    const Graph graph = outer(memo_counter_plan(false), {1, 1}, {1});
    Executor first(graph), second(graph);
    const Evaluation a = evaluate_memo(first, .25, 4);
    const Evaluation b = evaluate_memo(second, .25, 4);
    check(std::memcmp(&a, &b, sizeof(Evaluation)) == 0,
          "independent executors agree");
    const Evaluation a2 = evaluate_memo(first, .5, 4);
    const Evaluation b2 = evaluate_memo(second, .5, 4);
    check(std::memcmp(&a2, &b2, sizeof(Evaluation)) == 0,
          "independent executors replay to the same result");
  }
}

static std::vector<double> traced_arm_iterators;
static void record_arm_mul(KernelCtx& context) {
  traced_arm_iterators.push_back(context.in[1].data[0]);
  find_kernel(OP_MUL)->forward(context);
}

// theta * sum of the iterators whose table entry is positive over `rows`
// rows; `param_guard` also adds theta per row while theta > 0, and
// `reuse_guard` adds theta * guard after the branch so the guard value stays
// live.
static std::shared_ptr<StructuredLoop> row_scan_plan(int rows, bool param_guard,
                                                     bool reuse_guard = false) {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int table = plan->body.add_slot(rows, false);
  const int one = scalar(*plan, 1);
  const int last = scalar(*plan, rows);
  const int zero = scalar(*plan, 0);
  const int iterator = plan->body.add_slot(1, false);
  const int picked = plan->body.add_slot(1, false);
  const int guard = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int acc = plan->body.add_slot(1, false);
  plan->fills.push_back({acc, {0}});
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false}, {table, 2, 0, false, true}};
  Node index = call(*plan, OP_INDEX_DYNAMIC, {table, iterator}, picked);
  attach(*plan, index.op, single_spec(rows));
  const int index_op = index.op;
  Node compare = call(*plan, OP_COMPARE, {picked, zero}, guard);
  plan->body.ops[static_cast<size_t>(compare.op)].variant = 2;
  const int compare_op = compare.op;
  Node scale = call(*plan, OP_MUL, {theta, iterator}, term);
  const int scale_op = scale.op;
  std::vector<Node> body;
  body.push_back(std::move(index));
  body.push_back(std::move(compare));
  body.push_back(
      branch(guard,
             sequence({std::move(scale), call(*plan, OP_ADD, {acc, term}, next),
                       alias(acc, next)}),
             sequence({})));
  if (reuse_guard) {
    const int bonus = plan->body.add_slot(1, false);
    const int bumped = plan->body.add_slot(1, false);
    body.push_back(call(*plan, OP_MUL, {theta, guard}, bonus));
    body.push_back(call(*plan, OP_ADD, {acc, bonus}, bumped));
    body.push_back(alias(acc, bumped));
  }
  if (param_guard) {
    const int positive = plan->body.add_slot(1, false);
    const int bumped = plan->body.add_slot(1, false);
    Node sign = call(*plan, OP_COMPARE, {theta, zero}, positive);
    plan->body.ops[static_cast<size_t>(sign.op)].variant = 2;
    body.push_back(std::move(sign));
    body.push_back(branch(positive,
                          sequence({call(*plan, OP_ADD, {acc, theta}, bumped),
                                    alias(acc, bumped)}),
                          sequence({})));
  }
  plan->root = counted(one, last, iterator, sequence(std::move(body)));
  plan->outputs = {acc};
  prepare_kernels(*plan);
  check(set_forward(plan->root, index_op, memo_index_forward) &&
            set_forward(plan->root, compare_op, memo_compare_forward) &&
            set_forward(plan->root, scale_op, record_arm_mul),
        "find row scan callbacks");
  return plan;
}

static Evaluation evaluate_traced(Executor& executor, double theta,
                                  std::array<double, 3> table) {
  std::copy(table.begin(), table.end(), executor.value_ptr(2));
  traced_arm_iterators.clear();
  return evaluate(executor, theta, 0);
}

// theta^(k+1): x starts at theta and is multiplied by theta while j < k.
// `param_break` leaves the loop early once x exceeds 10.
static std::shared_ptr<StructuredLoop> traced_while_plan(bool param_break) {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int k = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1);
  const int ten = scalar(*plan, 10);
  const int j = plan->body.add_slot(1, false);
  plan->fills.push_back({j, {0}});
  const int more = plan->body.add_slot(1, false);
  const int x = plan->body.add_slot(1, false);
  const int grown = plan->body.add_slot(1, false);
  const int bumped = plan->body.add_slot(1, false);
  const int large = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false}, {k, 2, 0, false, true}};
  Node compare = call(*plan, OP_COMPARE, {j, k}, more);
  const int compare_op = compare.op;
  Node grow = call(*plan, OP_MUL, {x, theta}, grown);
  const int grow_op = grow.op;
  std::vector<Node> body;
  body.push_back(std::move(grow));
  body.push_back(alias(x, grown));
  if (param_break) {
    Node limit = call(*plan, OP_COMPARE, {x, ten}, large);
    plan->body.ops[static_cast<size_t>(limit.op)].variant = 2;
    Node exit;
    exit.kind = Node::Break;
    body.push_back(std::move(limit));
    body.push_back(branch(large, std::move(exit), sequence({})));
  }
  body.push_back(call(*plan, OP_INT_ARITH, {j, one}, bumped));
  body.push_back(alias(j, bumped));
  plan->root = sequence(
      {alias(x, theta), while_loop(more, sequence({std::move(compare)}),
                                   sequence(std::move(body)))});
  plan->outputs = {x};
  prepare_kernels(*plan);
  check(set_forward(plan->root, compare_op, memo_compare_forward) &&
            set_forward(plan->root, grow_op, count_mul_forward),
        "find traced while callbacks");
  return plan;
}

// theta * sum of the iterators with 0 < table entry < 3; the guard is the
// short-circuit chain `table[i] > 0 && table[i] < 3` lowered as a branch.
static std::shared_ptr<StructuredLoop> traced_chain_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int table = plan->body.add_slot(3, false);
  const int one = scalar(*plan, 1);
  const int three = scalar(*plan, 3);
  const int zero = scalar(*plan, 0);
  const int iterator = plan->body.add_slot(1, false);
  const int picked = plan->body.add_slot(1, false);
  const int positive = plan->body.add_slot(1, false);
  const int again = plan->body.add_slot(1, false);
  const int small = plan->body.add_slot(1, false);
  const int guard = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int acc = plan->body.add_slot(1, false);
  plan->fills.push_back({acc, {0}});
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false}, {table, 2, 0, false, true}};
  Node index = call(*plan, OP_INDEX_DYNAMIC, {table, iterator}, picked);
  attach(*plan, index.op, single_spec(3));
  const int index_op = index.op;
  Node compare = call(*plan, OP_COMPARE, {picked, zero}, positive);
  plan->body.ops[static_cast<size_t>(compare.op)].variant = 2;
  const int compare_op = compare.op;
  Node index2 = call(*plan, OP_INDEX_DYNAMIC, {table, iterator}, again);
  attach(*plan, index2.op, single_spec(3));
  const int index2_op = index2.op;
  Node compare2 = call(*plan, OP_COMPARE, {again, three}, small);
  const int compare2_op = compare2.op;
  Node scale = call(*plan, OP_MUL, {theta, iterator}, term);
  const int scale_op = scale.op;
  plan->root =
      counted(one, three, iterator,
              sequence({std::move(index), std::move(compare),
                        branch(positive,
                               sequence({std::move(index2), std::move(compare2),
                                         alias(guard, small)}),
                               alias(guard, zero)),
                        branch(guard,
                               sequence({std::move(scale),
                                         call(*plan, OP_ADD, {acc, term}, next),
                                         alias(acc, next)}),
                               sequence({}))}));
  plan->outputs = {acc};
  prepare_kernels(*plan);
  check(set_forward(plan->root, index_op, memo_index_forward) &&
            set_forward(plan->root, compare_op, memo_compare_forward) &&
            set_forward(plan->root, index2_op, memo_index_forward) &&
            set_forward(plan->root, compare2_op, memo_compare_forward) &&
            set_forward(plan->root, scale_op, record_arm_mul),
        "find traced chain callbacks");
  return plan;
}

static void trace_tests() {
  {
    auto plan = traced_chain_plan();
    Executor executor(outer(plan, {1, 1}, {3}));
    const Evaluation first = evaluate_traced(executor, .25, {1, 0, 2});
    close(first.value, 1, "guard chain first value");
    close(first.gradient[0], 4, "guard chain first gradient");
    const Evaluation second = evaluate_traced(executor, .5, {1, 0, 2});
    close(second.value, 2, "guard chain replayed value");
    close(second.gradient[0], 4, "guard chain replayed gradient");
    check(traced_arm_iterators == std::vector<double>{1, 3},
          "guard chain replays the recorded arms");
  }
  {
    auto plan = row_scan_plan(3, false);
    Executor executor(outer(plan, {1, 1}, {3}));
    const Evaluation first = evaluate_traced(executor, .25, {1, 0, 2});
    close(first.value, 1, "traced branch first value");
    close(first.gradient[0], 4, "traced branch first gradient");
    check(traced_arm_iterators == std::vector<double>{1, 3},
          "traced branch records the data-selected arms");
    const Evaluation second = evaluate_traced(executor, .5, {1, 0, 2});
    close(second.value, 2, "traced branch replayed value");
    close(second.gradient[0], 4, "traced branch replayed gradient");
    check(traced_arm_iterators == std::vector<double>{1, 3},
          "traced branch replays the recorded arms");
  }
  {
    auto plan = traced_while_plan(false);
    Executor executor(outer(plan, {1, 1}, {1}));
    const Evaluation first = evaluate_memo(executor, .5, 3);
    close(first.value, .0625, "traced while first value");
    close(first.gradient[0], .5, "traced while first gradient");
    const Evaluation second = evaluate_memo(executor, .25, 3);
    close(second.value, .00390625, "traced while replayed value");
    close(second.gradient[0], .0625, "traced while replayed gradient");
  }
  {
    auto escaping = traced_while_plan(true);
    Executor executor(outer(escaping, {1, 1}, {1}));
    const Evaluation full = evaluate_memo(executor, .5, 3);
    close(full.value, .0625, "untraced while full value");
    close(full.gradient[0], .5, "untraced while full gradient");
    const Evaluation early = evaluate_memo(executor, 3, 3);
    close(early.value, 27, "untraced while breaks on the second evaluation");
    close(early.gradient[0], 27, "untraced while early gradient");
  }
  {
    auto plan = row_scan_plan(3, false, true);
    Executor executor(outer(plan, {1, 1}, {3}));
    const Evaluation first = evaluate_traced(executor, .25, {1, 0, 2});
    close(first.value, 1.5, "live guard first value");
    close(first.gradient[0], 6, "live guard first gradient");
    const Evaluation second = evaluate_traced(executor, .5, {1, 0, 2});
    close(second.value, 3, "live guard replayed value");
    close(second.gradient[0], 6, "live guard replayed gradient");
    check(traced_arm_iterators == std::vector<double>{1, 3},
          "live guard replays the recorded arms");
  }
  {
    const Graph graph = outer(row_scan_plan(3, false), {1, 1}, {3});
    Executor first(graph), second(graph);
    const Evaluation a = evaluate_traced(first, .25, {1, 0, 2});
    close(a.value, 1, "first executor traced value");
    const Evaluation b = evaluate_traced(second, .25, {0, 1, 0});
    close(b.value, .5, "second executor traced value");
    close(b.gradient[0], 2, "second executor traced gradient");
    check(traced_arm_iterators == std::vector<double>{2},
          "second executor records its own arms");
    const Evaluation a2 = evaluate_traced(first, .5, {1, 0, 2});
    close(a2.value, 2, "first executor replayed value");
    check(traced_arm_iterators == std::vector<double>{1, 3},
          "first executor replays its own arms");
    const Evaluation b2 = evaluate_traced(second, .5, {0, 1, 0});
    close(b2.value, 1, "second executor replayed value");
    check(traced_arm_iterators == std::vector<double>{2},
          "second executor replays its own arms");
  }
}

// theta * sum of k over the cells (k, i) of a 3 x 100 table holding a
// positive entry, scanned by nested loops through a data-only flat index.
static std::shared_ptr<StructuredLoop> nested_scan_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int table = plan->body.add_slot(300, false);
  const int one = scalar(*plan, 1);
  const int three = scalar(*plan, 3);
  const int hundred = scalar(*plan, 100);
  const int zero = scalar(*plan, 0);
  const int k = plan->body.add_slot(1, false);
  const int i = plan->body.add_slot(1, false);
  const int previous = plan->body.add_slot(1, false);
  const int base = plan->body.add_slot(1, false);
  const int flat = plan->body.add_slot(1, false);
  const int picked = plan->body.add_slot(1, false);
  const int guard = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int acc = plan->body.add_slot(1, false);
  plan->fills.push_back({acc, {0}});
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false}, {table, 2, 0, false, true}};
  Node decrement = call(*plan, OP_INT_ARITH, {k, one}, previous);
  plan->body.ops[static_cast<size_t>(decrement.op)].variant = 1;
  Node stride = call(*plan, OP_INT_ARITH, {previous, hundred}, base);
  plan->body.ops[static_cast<size_t>(stride.op)].variant = 2;
  Node offset = call(*plan, OP_INT_ARITH, {base, i}, flat);
  Node index = call(*plan, OP_INDEX_DYNAMIC, {table, flat}, picked);
  attach(*plan, index.op, single_spec(300));
  const int index_op = index.op;
  Node compare = call(*plan, OP_COMPARE, {picked, zero}, guard);
  plan->body.ops[static_cast<size_t>(compare.op)].variant = 2;
  Node scale = call(*plan, OP_MUL, {theta, k}, term);
  const int scale_op = scale.op;
  Node inner =
      counted(one, hundred, i,
              sequence({std::move(decrement), std::move(stride),
                        std::move(offset), std::move(index), std::move(compare),
                        branch(guard,
                               sequence({std::move(scale),
                                         call(*plan, OP_ADD, {acc, term}, next),
                                         alias(acc, next)}),
                               sequence({}))}));
  plan->root = counted(one, three, k, sequence({std::move(inner)}));
  plan->outputs = {acc};
  prepare_kernels(*plan);
  check(set_forward(plan->root, index_op, memo_index_forward) &&
            set_forward(plan->root, scale_op, record_arm_mul),
        "find nested scan callbacks");
  return plan;
}

// theta * sum of the iterators before the first row whose entry is positive.
static std::shared_ptr<StructuredLoop> break_scan_plan(int rows) {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int table = plan->body.add_slot(rows, false);
  const int one = scalar(*plan, 1);
  const int last = scalar(*plan, rows);
  const int zero = scalar(*plan, 0);
  const int iterator = plan->body.add_slot(1, false);
  const int picked = plan->body.add_slot(1, false);
  const int guard = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int acc = plan->body.add_slot(1, false);
  plan->fills.push_back({acc, {0}});
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false}, {table, 2, 0, false, true}};
  Node index = call(*plan, OP_INDEX_DYNAMIC, {table, iterator}, picked);
  attach(*plan, index.op, single_spec(rows));
  const int index_op = index.op;
  Node compare = call(*plan, OP_COMPARE, {picked, zero}, guard);
  plan->body.ops[static_cast<size_t>(compare.op)].variant = 2;
  Node scale = call(*plan, OP_MUL, {theta, iterator}, term);
  const int scale_op = scale.op;
  Node exit;
  exit.kind = Node::Break;
  plan->root = counted(
      one, last, iterator,
      sequence({std::move(index), std::move(compare),
                branch(guard, std::move(exit), sequence({})), std::move(scale),
                call(*plan, OP_ADD, {acc, term}, next), alias(acc, next)}));
  plan->outputs = {acc};
  prepare_kernels(*plan);
  check(set_forward(plan->root, index_op, memo_index_forward) &&
            set_forward(plan->root, scale_op, record_arm_mul),
        "find break scan callbacks");
  return plan;
}

static Evaluation evaluate_rows(Executor& executor, double theta,
                                const std::vector<double>& table) {
  std::copy(table.begin(), table.end(), executor.value_ptr(2));
  traced_arm_iterators.clear();
  return evaluate(executor, theta, 0);
}

static std::vector<double> sparse_rows(int rows, std::vector<int> positive) {
  std::vector<double> table(static_cast<size_t>(rows), 0.0);
  for (int row : positive) table[static_cast<size_t>(row - 1)] = 1;
  return table;
}

static size_t reported_field(const std::string& diagnostics,
                             const std::string& name) {
  const size_t at = diagnostics.find(name);
  return at == std::string::npos
             ? std::numeric_limits<size_t>::max()
             : std::stoul(diagnostics.substr(at + name.size()));
}

static Executor diagnosed_executor(Graph graph) {
  test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
  Executor executor(std::move(graph));
  test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
  return executor;
}

static void memo_release_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1);
  const int rows = scalar(*plan, 200);
  const int columns = scalar(*plan, 50);
  const int row = plan->body.add_slot(1, false);
  const int column = plan->body.add_slot(1, false);
  const int seen = plan->body.add_slot(1, false);
  const int acc = plan->body.add_slot(1, false);
  plan->fills.push_back({acc, {0}});
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false}};
  const int half = scalar(*plan, 100);
  const int guard = plan->body.add_slot(1, false);
  Node scan = counted(one, columns, column, sequence({alias(seen, column)}));
  Node compare = call(*plan, OP_COMPARE, {row, half}, guard);
  plan->body.ops[static_cast<size_t>(compare.op)].variant = 2;
  plan->root = counted(
      one, rows, row,
      sequence({std::move(scan), std::move(compare),
                branch(guard,
                       sequence({call(*plan, OP_ADD, {acc, theta}, next),
                                 alias(acc, next)}),
                       sequence({}))}));
  plan->outputs = {acc};
  prepare_kernels(*plan);

  Executor executor = diagnosed_executor(outer(plan, {1, 1}));
  const Evaluation first = evaluate(executor, .25, 0);
  close(first.value, 25, "scan recording value");
  close(first.gradient[0], 100, "scan recording gradient");
  const Evaluation second = evaluate(executor, .5, 0);
  close(second.value, 50, "scan replayed value");
  close(second.gradient[0], 100, "scan replayed gradient");
}

static void for_trace_tests() {
  {
    auto plan = row_scan_plan(1000, false);
    const std::vector<double> table = sparse_rows(1000, {7, 500, 1000});
    Executor executor = diagnosed_executor(outer(plan, {1, 1}, {1000}));
    const Evaluation first = evaluate_rows(executor, .25, table);
    close(first.value, 1507 * .25, "row scan first value");
    close(first.gradient[0], 1507, "row scan first gradient");
    check(traced_arm_iterators == std::vector<double>{7, 500, 1000},
          "row scan records every effective row once");
    const Evaluation second = evaluate_rows(executor, .5, table);
    close(second.value, 1507 * .5, "row scan replayed value");
    close(second.gradient[0], 1507, "row scan replayed gradient");
    check(traced_arm_iterators == std::vector<double>{7, 500, 1000},
          "row scan replays only the effective rows");
  }
  {
    auto plan = row_scan_plan(1000, true);
    const std::vector<double> table = sparse_rows(1000, {7, 500, 1000});
    Executor executor = diagnosed_executor(outer(plan, {1, 1}, {1000}));
    const Evaluation first = evaluate_rows(executor, -.5, table);
    close(first.value, 1507 * -.5, "parameter branch first value");
    close(first.gradient[0], 1507, "parameter branch first gradient");
    const Evaluation second = evaluate_rows(executor, .25, table);
    close(second.value, 2507 * .25, "parameter branch switched value");
    close(second.gradient[0], 2507, "parameter branch switched gradient");
    check(traced_arm_iterators == std::vector<double>{7, 500, 1000},
          "data branch still replays under a parameter-dependent branch");
  }
  {
    auto plan = nested_scan_plan();
    const std::vector<double> table = sparse_rows(300, {5, 250});
    Executor executor = diagnosed_executor(outer(plan, {1, 1}, {300}));
    const Evaluation first = evaluate_rows(executor, .25, table);
    close(first.value, 1, "nested scan first value");
    close(first.gradient[0], 4, "nested scan first gradient");
    check(traced_arm_iterators == std::vector<double>{1, 3},
          "nested scan records every effective cell once");
    const Evaluation second = evaluate_rows(executor, .5, table);
    close(second.value, 2, "nested scan replayed value");
    close(second.gradient[0], 4, "nested scan replayed gradient");
    check(traced_arm_iterators == std::vector<double>{1, 3},
          "nested scan replays only the effective cells");
  }
  {
    auto plan = break_scan_plan(100);
    const std::vector<double> table = sparse_rows(100, {5});
    Executor executor = diagnosed_executor(outer(plan, {1, 1}, {100}));
    const Evaluation first = evaluate_rows(executor, .25, table);
    close(first.value, 2.5, "break scan first value");
    close(first.gradient[0], 10, "break scan first gradient");
    check(traced_arm_iterators == std::vector<double>{1, 2, 3, 4},
          "break scan stops at the breaking row");
    const Evaluation second = evaluate_rows(executor, .5, table);
    close(second.value, 5, "break scan replayed value");
    close(second.gradient[0], 10, "break scan replayed gradient");
    check(traced_arm_iterators == std::vector<double>{1, 2, 3, 4},
          "break scan replays through the breaking row");
  }
  {
    const Graph graph = outer(row_scan_plan(1000, false), {1, 1}, {1000});
    Executor first(graph), second(graph);
    const std::vector<double> a = sparse_rows(1000, {7, 500, 1000});
    const std::vector<double> b = sparse_rows(1000, {1, 2});
    close(evaluate_rows(first, .25, a).value, 1507 * .25,
          "first executor row scan value");
    close(evaluate_rows(second, .25, b).value, 3 * .25,
          "second executor row scan value");
    close(evaluate_rows(first, .5, a).value, 1507 * .5,
          "first executor replayed row scan value");
    check(traced_arm_iterators == std::vector<double>{7, 500, 1000},
          "first executor replays its own rows");
    close(evaluate_rows(second, .5, b).value, 3 * .5,
          "second executor replayed row scan value");
    check(traced_arm_iterators == std::vector<double>{1, 2},
          "second executor replays its own rows");
  }
}

static void replay_parity_tests() {
  const char* fixtures[] = {"structured_param_if", "structured_nested",
                            "structured_exits", "structured_counted",
                            "structured_direct_index"};
  for (const char* name : fixtures) {
    const bool needs_y = std::strcmp(name, "structured_param_if") == 0;
    const auto native =
        needs_y ? compile_fixture(name, observed_data(24), Mode::Force)
                : compile_fixture(name, 24, Mode::Force);
    const auto legacy =
        needs_y ? compile_fixture(name, observed_data(24), Mode::Off)
                : compile_fixture(name, 24, Mode::Off);
    check(retained(native) != nullptr, name);
    Executor a = diagnosed_executor(native.graph);
    native.bind(a);
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor ref(native.graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    native.bind(ref);
    Executor b(legacy.graph);
    legacy.bind(b);
    std::vector<double> ga(static_cast<size_t>(native.n_unconstrained));
    std::vector<double> gref(ga.size());
    std::vector<double> gb(static_cast<size_t>(legacy.n_unconstrained));
    std::vector<std::vector<double>> points(3, std::vector<double>(ga.size()));
    for (size_t p = 0; p < points.size(); ++p)
      for (size_t k = 0; k < ga.size(); ++k)
        points[p][k] =
            .3 + .1 * static_cast<double>(p) + .05 * static_cast<double>(k);
    int call_index = 0;
    for (const auto& point : points) {
      std::copy(point.begin(), point.end(), ref.params_data());
      const double vref = ref.gradient(gref.data());
      std::copy(point.begin(), point.end(), b.params_data());
      close(b.gradient(gb.data()), vref, name);
      for (size_t k = 0; k < gb.size(); ++k) close(gb[k], gref[k], name);
      for (int repeat = 0; repeat < 2; ++repeat) {
        ++call_index;
        std::copy(point.begin(), point.end(), a.params_data());
        stanli_test::StdoutCapture captured(stderr);
        const double va = a.gradient(ga.data());
        const std::string diagnostics = captured.finish();
        check(va == vref, name);
        for (size_t k = 0; k < ga.size(); ++k) check(ga[k] == gref[k], name);
        if (call_index >= 3)
          check(reported_field(diagnostics, "replay=") == 1, name);
      }
    }
  }
}

static void replay_guard_flip_tests() {
  const auto native =
      compile_fixture("structured_param_if", observed_data(24), Mode::Force);
  check(retained(native) != nullptr, "guard flip fixture retains OP_LOOP");
  Executor a = diagnosed_executor(native.graph);
  native.bind(a);
  test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
  Executor ref(native.graph);
  test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
  native.bind(ref);
  std::vector<double> ga(static_cast<size_t>(native.n_unconstrained));
  std::vector<double> gref(ga.size());
  const std::vector<std::vector<double>> points = {
      {.4, .2}, {.9, .5}, {-.3, .2}, {-.7, .4}};
  for (size_t i = 0; i < points.size(); ++i) {
    std::copy(points[i].begin(), points[i].end(), ref.params_data());
    const double vref = ref.gradient(gref.data());
    std::copy(points[i].begin(), points[i].end(), a.params_data());
    stanli_test::StdoutCapture captured(stderr);
    const double va = a.gradient(ga.data());
    const std::string diagnostics = captured.finish();
    check(va == vref, "guard flip target bitwise");
    for (size_t k = 0; k < ga.size(); ++k)
      check(ga[k] == gref[k], "guard flip gradient bitwise");
    if (i == 2)
      check(reported_field(diagnostics, "respecialized=") >= 1,
            "sign flip triggers a guard respecialization");
    else if (i == 1)
      check(reported_field(diagnostics, "respecialized=") == 0,
            "same-sign evaluation does not respecialize");
    else if (i == 3)
      check(reported_field(diagnostics, "replay=") == 1,
            "post-flip same-sign evaluation replays without a further "
            "respecialization");
  }
}

static void selector_guard_tests() {
  const auto native =
      compile_fixture("structured_param_index", observed_data(24), Mode::Force);
  check(retained(native) != nullptr, "selector guard fixture retains OP_LOOP");
  Executor a = diagnosed_executor(native.graph);
  native.bind(a);
  test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
  Executor ref(native.graph);
  test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
  native.bind(ref);
  std::vector<double> ga(static_cast<size_t>(native.n_unconstrained));
  std::vector<double> gref(ga.size());
  const std::vector<std::vector<double>> points = {{.4}, {.7}, {-.5}};
  for (size_t i = 0; i < points.size(); ++i) {
    std::copy(points[i].begin(), points[i].end(), ref.params_data());
    const double vref = ref.gradient(gref.data());
    std::copy(points[i].begin(), points[i].end(), a.params_data());
    stanli_test::StdoutCapture captured(stderr);
    const double va = a.gradient(ga.data());
    const std::string diagnostics = captured.finish();
    check(va == vref, "selector guard target bitwise");
    for (size_t k = 0; k < ga.size(); ++k)
      check(ga[k] == gref[k], "selector guard gradient bitwise");
    if (i == 2)
      check(reported_field(diagnostics, "respecialized=") >= 1,
            "selector flip triggers a respecialization");
  }
}

static void import_activity_independence_tests() {
  const auto native =
      compile_fixture("structured_param_if", observed_data(24), Mode::Force);
  check(retained(native) != nullptr,
        "import independence fixture retains OP_LOOP");
  Executor a = diagnosed_executor(native.graph);
  native.bind(a);
  test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
  Executor ref(native.graph);
  test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
  native.bind(ref);
  const std::vector<double> point = {.4, .2};
  std::copy(point.begin(), point.end(), a.params_data());
  for (int i = 0; i < 2; ++i) {
    stanli_test::StdoutCapture captured(stderr);
    a.run_forward_only();
    captured.finish();
  }
  {
    stanli_test::StdoutCapture captured(stderr);
    a.run_forward_only();
    const std::string diagnostics = captured.finish();
    check(reported_field(diagnostics, "replay=") == 1,
          "third value-only evaluation replays");
    check(reported_field(diagnostics, "respecialized=") == 0,
          "value-only replay after value-only recording does not "
          "respecialize");
  }
  std::vector<double> grad(static_cast<size_t>(native.n_unconstrained));
  std::vector<double> gref(grad.size());
  std::copy(point.begin(), point.end(), ref.params_data());
  const double vref = ref.gradient(gref.data());
  {
    stanli_test::StdoutCapture captured(stderr);
    const double va = a.gradient(grad.data());
    const std::string diagnostics = captured.finish();
    check(reported_field(diagnostics, "replay=") == 1,
          "a gradient after value-only evaluations replays");
    check(reported_field(diagnostics, "respecialized=") == 0,
          "a gradient after value-only evaluations does not respecialize");
    check(va == vref, "gradient after value-only evaluations bitwise");
    for (size_t k = 0; k < grad.size(); ++k)
      check(grad[k] == gref[k],
            "gradient after value-only evaluations bitwise");
  }
  {
    stanli_test::StdoutCapture captured(stderr);
    a.run_forward_only();
    const std::string diagnostics = captured.finish();
    check(reported_field(diagnostics, "replay=") == 1,
          "a value-only evaluation after a gradient replays");
    check(reported_field(diagnostics, "respecialized=") == 0,
          "a value-only evaluation after a gradient does not respecialize");
  }
}

// One Transient node visited three times inside a single retained loop: its
// version id is reused every visit, so its constant bit must be recomputed
// each time rather than carried over from an earlier one.
static void transient_constancy_toggle_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int two = scalar(*plan, 2);
  const int zero = scalar(*plan, 0);
  const int condition = plan->body.add_slot(1, false);
  const int select = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int acc = plan->body.add_slot(1, false);
  plan->fills.push_back({acc, {0}});
  const int next = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false}};
  // OP_COMPARE's default variant is "less than": true only at iterator==1,
  // so the constant arm runs first and the parameter arm runs on the later,
  // repeated visits (iterator==2 and iterator==3).
  Node compare = call(*plan, OP_COMPARE, {iterator, two}, condition);
  plan->root = counted(
      lower, upper, iterator,
      sequence({std::move(compare),
                branch(condition, sequence({alias(select, zero)}),
                       sequence({alias(select, theta)})),
                call(*plan, OP_MUL, {select, iterator}, term),
                call(*plan, OP_ADD, {acc, term}, next), alias(acc, next)}));
  plan->outputs = {acc};
  prepare_kernels(*plan);
  Executor executor = diagnosed_executor(outer(plan));
  test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
  Executor ref(outer(plan));
  test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
  stanli_test::StdoutCapture captured(stderr);
  const Evaluation observed = evaluate(executor, .25, 0);
  const std::string diagnostics = captured.finish();
  const Evaluation reference = evaluate(ref, .25, 0);
  close(observed.value, 1.25, "toggled transient visit value");
  check(observed.gradient[0] == 5.0,
        "toggled transient visit logs the parameter-dependent visits' "
        "contribution");
  check(observed.gradient[0] == reference.gradient[0],
        "toggled transient visit gradient matches the no-replay walk");
  check(reported_field(diagnostics, "instructions=") >= 1,
        "the parameter-dependent visit is logged into the stream");
}

// A data-only array built one element at a time inside a retained loop, then
// read by a parameter-dependent call. Every element write has a constant
// base, rhs and selector, so none of them belongs in the replay stream.
static void inplace_constant_base_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int base = plan->body.add_slot(3, false);
  const int lower = scalar(*plan, 1);
  const int upper = scalar(*plan, 3);
  const int iterator = plan->body.add_slot(1, false);
  const int updated = plan->body.add_slot(3, false);
  const int total = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false}, {base, 2, 0, false, true}};
  Node update =
      call(*plan, OP_SET_INDEX_DYNAMIC, {base, iterator, iterator}, updated);
  attach(*plan, update.op, single_spec(3));
  plan->root =
      sequence({counted(lower, upper, iterator,
                        sequence({std::move(update), alias(base, updated)})),
                call(*plan, OP_SUM_VEC, {base}, total),
                call(*plan, OP_MUL, {theta, total}, result)});
  plan->outputs = {result};
  prepare_kernels(*plan);
  Executor executor = diagnosed_executor(outer(plan, {1, 1}, {3}));
  std::fill_n(executor.value_ptr(2), 3, 0.0);
  test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
  Executor ref(outer(plan, {1, 1}, {3}));
  test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
  std::fill_n(ref.value_ptr(2), 3, 0.0);
  stanli_test::StdoutCapture captured(stderr);
  const Evaluation observed = evaluate(executor, 2, 0);
  const std::string diagnostics = captured.finish();
  const Evaluation reference = evaluate(ref, 2, 0);
  close(observed.value, 12, "constant-base element writes value");
  close(observed.gradient[0], 6, "constant-base element writes gradient");
  check(observed.value == reference.value &&
            observed.gradient[0] == reference.gradient[0],
        "constant-base element writes gradient matches the no-replay walk");
  check(reported_field(diagnostics, "pool=inplaces bytes=") == 0,
        "constant-base element writes are not logged as InPlace");
  check(reported_field(diagnostics, "pool=copies bytes=") == 0,
        "constant-base element writes leave no logged copy either");
}

// A recurrence with mixed data/parameter cells. Reads of the untouched cell
// may fold; overlapping reads and a parameter-selected read must remain live.
static std::shared_ptr<StructuredLoop> mixed_cell_plan(int read_mode) {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int selector = plan->body.add_slot(1, false);
  const int data = plan->body.add_slot(3, false);
  const int state = plan->body.add_slot(3, false);
  const int before = plan->body.add_slot(3, false);
  const int one = scalar(*plan, 1), two = scalar(*plan, 2);
  const int trips = scalar(*plan, 40), zero = scalar(*plan, 0);
  const int row = plan->body.add_slot(1, false);
  const int updated = plan->body.add_slot(3, false);
  const int overwritten = plan->body.add_slot(3, false);
  const int picked = plan->body.add_slot(1, false);
  const int guard = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int acc = plan->body.add_slot(1, false);
  const int next = plan->body.add_slot(1, false);
  const int old = plan->body.add_slot(1, false);
  const int result = plan->body.add_slot(1, false);
  plan->imports = {{theta, 0, 0, true, false},
                   {selector, 1, 0, true, false},
                   {data, 2, 0, false, true}};
  plan->fills.push_back({acc, {0}});
  Node write = call(*plan, OP_SET_INDEX_DYNAMIC, {state, one, theta}, updated);
  attach(*plan, write.op, single_spec(3));
  const int three = scalar(*plan, 3);
  Node conditional_update = sequence({});
  if (read_mode == 3) {
    const int negative = scalar(*plan, -3);
    const int decision = plan->body.add_slot(1, false);
    const int yes_value = plan->body.add_slot(3, false);
    const int no_value = plan->body.add_slot(3, false);
    Node control = call(*plan, OP_COMPARE, {theta, zero}, decision);
    plan->body.ops[control.op].variant = 2;
    Node yes =
        call(*plan, OP_SET_INDEX_DYNAMIC, {state, three, two}, yes_value);
    Node no =
        call(*plan, OP_SET_INDEX_DYNAMIC, {state, three, negative}, no_value);
    attach(*plan, yes.op, single_spec(3));
    attach(*plan, no.op, single_spec(3));
    conditional_update = sequence(
        {std::move(control),
         branch(decision, sequence({std::move(yes), alias(state, yes_value)}),
                sequence({std::move(no), alias(state, no_value)}))});
  }
  Node read = call(*plan, OP_INDEX_DYNAMIC,
                   {state, read_mode == 0   ? two
                           : read_mode == 1 ? one
                           : read_mode == 2 ? selector
                                            : three},
                   picked);
  attach(*plan, read.op, single_spec(3));
  Node compare = call(*plan, OP_COMPARE, {picked, zero}, guard);
  plan->body.ops[compare.op].variant = 2;
  Node overwrite =
      call(*plan, OP_SET_INDEX_DYNAMIC, {state, two, theta}, overwritten);
  attach(*plan, overwrite.op, single_spec(3));
  Node read_old = call(*plan, OP_INDEX_DYNAMIC, {before, two}, old);
  attach(*plan, read_old.op, single_spec(3));
  plan->root = sequence(
      {counted(one, trips, row,
               sequence(
                   {alias(state, data), std::move(write), alias(state, updated),
                    std::move(conditional_update), alias(before, state),
                    std::move(read), std::move(overwrite),
                    alias(state, overwritten), std::move(compare),
                    branch(guard, call(*plan, OP_MUL, {theta, picked}, term),
                           alias(term, picked)),
                    call(*plan, OP_ADD, {acc, term}, next), alias(acc, next)})),
       std::move(read_old), call(*plan, OP_ADD, {acc, old}, result)});
  plan->outputs = {result};
  plan->prepare();
  return plan;
}

static void mixed_cell_replay_tests() {
  for (int mode : {0, 1, 2, 3}) {
    const Graph graph = outer(mixed_cell_plan(mode), {1, 1}, {3});
    Executor candidate = diagnosed_executor(graph);
    test_setenv("STANLI_NO_STRUCTURED_CELL_CONSTANTS", "1");
    Executor baseline = diagnosed_executor(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_CELL_CONSTANTS");
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor tree(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    size_t candidate_instructions = 0, baseline_instructions = 0;
    size_t candidate_guards = 0, baseline_guards = 0;
    for (int step = 0; step < 8; ++step) {
      // Repeat before changing parameters; flip a branch, change a dynamic
      // selector, and invalidate the data-import guard on the final steps.
      const double theta = step < 3 ? .25 : -.5;
      const double selector = step < 5 ? 2 : 1;
      const double table[] = {4, step < 6 ? 5.0 : -3.0, 6};
      for (Executor* ex : {&candidate, &baseline, &tree})
        std::copy_n(table, 3, ex->value_ptr(2));
      const Evaluation expected = evaluate(tree, theta, selector);
      for (Executor* ex : {&candidate, &baseline}) {
        stanli_test::StdoutCapture captured(stderr);
        const Evaluation actual = evaluate(*ex, theta, selector);
        const std::string diag = captured.finish();
        check(
            std::memcmp(&actual.value, &expected.value, sizeof(double)) == 0 &&
                std::memcmp(actual.gradient, expected.gradient,
                            sizeof(actual.gradient)) == 0,
            "mixed cells preserve tree-walk values and gradients bitwise");
        if (step == 0) {
          auto& count =
              ex == &candidate ? candidate_instructions : baseline_instructions;
          count = reported_field(diag, "instructions=");
          auto& guards = ex == &candidate ? candidate_guards : baseline_guards;
          guards = reported_field(diag, "guards=");
        }
        if (step == 1)
          check(reported_field(diag, "replay=") == 1,
                "mixed cells actually replay");
      }
    }
    if (mode == 0)
      check(candidate_instructions < baseline_instructions,
            "disjoint constant-cell read removes replay work");
    else if (mode == 3)
      check(candidate_guards > 0 && candidate_guards < baseline_guards,
            "constant writes under parameter control retain their guard");
    else
      check(candidate_guards == baseline_guards && candidate_guards > 0,
            "overlapping and parameter-selected reads stay live");
  }

  for (int trips : {1, 33, 128}) {
    for (const char* positions : {"[2,2]", "[1,2]", "[3,1]"}) {
      const auto data = DataMap::from_json(
          "{\"N\":" + std::to_string(trips) +
          ",\"initial\":[4,5,6],\"positions\":" + positions + "}");
      const auto model = compile_fixture("structured_mixed_cells", data,
                                         trips == 1 ? Mode::Force : Mode::Auto);
      check(retained(model) != nullptr, "mixed-cell canary retains its loop");
      Executor candidate(model.graph);
      test_setenv("STANLI_NO_STRUCTURED_CELL_CONSTANTS", "1");
      Executor baseline(model.graph);
      test_unsetenv("STANLI_NO_STRUCTURED_CELL_CONSTANTS");
      test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
      Executor tree(model.graph);
      test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
      for (Executor* ex : {&candidate, &baseline, &tree}) model.bind(*ex);
      for (double theta : {.25, .25, -.5, -.5, 5.0, .0, .25}) {
        tree.params_data()[0] = theta;
        double expected_grad = 0;
        const double expected = tree.gradient(&expected_grad);
        for (Executor* ex : {&candidate, &baseline}) {
          ex->params_data()[0] = theta;
          ex->run_forward_only();
          double grad = 0;
          const double actual = ex->gradient(&grad);
          check(std::memcmp(&actual, &expected, sizeof(double)) == 0 &&
                    std::memcmp(&grad, &expected_grad, sizeof(double)) == 0,
                "mixed-cell slices, duplicate writes, aliases, and guard "
                "changes match tree walk bitwise");
        }
      }
    }
  }
}

static int frame_failure_calls = 0;
static void frame_late_failure(KernelCtx& ctx) {
  if (++frame_failure_calls == 10)
    throw std::runtime_error("injected failure after frame selection");
  find_kernel(OP_TANHV)->forward(ctx);
}

static void frame_program_tests() {
  const auto same = [](const Evaluation& a, const Evaluation& b) {
    return std::memcmp(&a.value, &b.value, sizeof(double)) == 0 &&
           std::memcmp(a.gradient, b.gradient, sizeof(a.gradient)) == 0;
  };
  for (int mode : {0, 1, 2, 3}) {
    const auto graph = outer(mixed_cell_plan(mode), {1, 1}, {3});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor framed = diagnosed_executor(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    Executor stream(graph);
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor tree(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    for (int step = 0; step < 9; ++step) {
      const double theta = step < 3 ? .25 : step < 6 ? -.5 : .75;
      const double selector = step < 5 ? 2 : 1;
      const double data[] = {4, step < 7 ? 5.0 : -3.0, 6};
      for (auto* ex : {&framed, &stream, &tree})
        std::copy_n(data, 3, ex->value_ptr(2));
      const auto expected = evaluate(tree, theta, selector);
      check(same(evaluate(stream, theta, selector), expected),
            "mixed-cell stream is the frame oracle");
      stanli_test::StdoutCapture captured(stderr);
      const auto actual = evaluate(framed, theta, selector);
      const auto diagnostics = captured.finish();
      check(same(actual, expected),
            "frames preserve aliases, guards and indexed writes bitwise");
      if (step == 0) {
        check(reported_field(diagnostics, "frames=") == 42,
              "frames record prologue, iterations and epilogue");
        check(reported_field(diagnostics, "programs=") < 10,
              "different executions share relative instruction programs");
      }
      framed.run_forward_only();
      check(same(evaluate(framed, theta, selector), expected),
            "frames preserve forward-only then reverse execution");
    }
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor copied(framed);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    check(same(evaluate(copied, .75, 1), evaluate(framed, .75, 1)),
          "copied executor owns independent frame state");
  }

  size_t small_words = 0, small_versions = 0;
  for (int rows : {0, 1, 33, 400}) {
    const auto graph = outer(row_scan_plan(rows, true), {1, 1}, {rows});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor framed = diagnosed_executor(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    Executor baseline(graph);
    for (auto* ex : {&framed, &baseline})
      std::fill_n(ex->value_ptr(2), rows, 1.0);
    for (double theta : {.25, .25, -.5, -.5, .75}) {
      const auto expected = evaluate(baseline, theta, 0);
      stanli_test::StdoutCapture captured(stderr);
      const auto actual = evaluate(framed, theta, 0);
      const auto diagnostics = captured.finish();
      check(same(actual, expected),
            "row-bound frames match ordinary replay across branch changes");
      if (theta == .75 && rows == 33) {
        small_words = reported_field(diagnostics, "code_words=");
        small_versions = reported_field(diagnostics, "peak_versions=");
      }
      if (theta == .75 && rows == 400) {
        check(small_words > 0 &&
                  reported_field(diagnostics, "code_words=") == small_words,
              "shared code size stays fixed as row count grows");
        check(reported_field(diagnostics, "peak_versions=") == small_versions,
              "working version table stays bounded as row count grows");
      }
    }
  }
  for (bool exits : {false, true}) {
    const auto graph = outer(traced_while_plan(exits), {1, 1}, {1});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor framed(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    Executor baseline(graph);
    for (int count : {0, 1, 5, 5, 2}) {
      for (auto* ex : {&framed, &baseline}) ex->value_ptr(2)[0] = count;
      for (double theta : {.75, 2.0, 2.0})
        check(same(evaluate(framed, theta, 0), evaluate(baseline, theta, 0)),
              "while frames preserve changed trip counts and early exits");
    }
  }

  {
    // Invariant sites coexist with bindings to two generations of varying
    // values. Their live handles outnumber the initial bindings. On a branch
    // change, the prologue must
    // not retain handles belonging to the discarded recording's untaken arm.
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int choose = plan->body.add_slot(1, false);
    const int row = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), forty = scalar(*plan, 40);
    plan->imports = {{theta, 0, 0, true, false}, {choose, 1, 0, true, false}};
    Node many = sequence({});
    for (int i = 0; i < 50; ++i) {
      const int value = plan->body.add_slot(1, false);
      const int varying = plan->body.add_slot(1, false);
      many.children.push_back(call(*plan, OP_MUL, {theta, theta}, value));
      many.children.push_back(target(value));
      many.children.push_back(alias(value, varying));
      many.children.push_back(call(*plan, OP_ADD, {theta, row}, varying));
    }
    plan->root = counted(one, forty, row,
                         branch(choose, std::move(many), target(theta)));
    plan->has_target = true;
    plan->prepare();
    const auto graph = outer(plan);
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor framed(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor baseline(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    for (double choose_value : {1.0, 0.0, 0.0, 1.0, 0.0}) {
      const auto expected = evaluate(baseline, .25, choose_value);
      check(same(evaluate(framed, .25, choose_value), expected),
            "respecialization discards untaken-arm invariant memo handles");
      close(expected.value, choose_value ? 125.0 : 10.0,
            "memo fixture executes both branch histories");
    }
  }

  {
    // The container is varying but initially inactive. Its first update
    // owns it without an adjoint; a later iteration promotes that same
    // identity. Earlier frames must observe the promotion and undo writes
    // in their original order.
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int data = plan->body.add_slot(3, false);
    const int state = plan->body.add_slot(3, false);
    const int row = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), three = scalar(*plan, 3);
    const int seven = scalar(*plan, 7);
    const int first = plan->body.add_slot(1, false);
    const int cold = plan->body.add_slot(3, false);
    const int hot = plan->body.add_slot(3, false);
    const int sum = plan->body.add_slot(1, false);
    const int term = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true, false}, {data, 2, 0, false, false}};
    Node compare = call(*plan, OP_COMPARE, {row, one}, first);
    plan->body.ops[compare.op].variant = 4;
    Node inactive =
        call(*plan, OP_SET_INDEX_DYNAMIC, {state, one, seven}, cold);
    Node active = call(*plan, OP_SET_INDEX_DYNAMIC, {state, one, theta}, hot);
    attach(*plan, inactive.op, single_spec(3));
    attach(*plan, active.op, single_spec(3));
    plan->root = sequence(
        {alias(state, data),
         counted(
             one, three, row,
             sequence(
                 {std::move(compare),
                  branch(first,
                         sequence({std::move(inactive), alias(state, cold)}),
                         sequence({std::move(active), alias(state, hot)})),
                  call(*plan, OP_SUM_VEC, {state}, sum),
                  call(*plan, OP_MUL, {sum, theta}, term), target(term)}))});
    plan->has_target = true;
    plan->prepare();
    const auto graph = outer(plan, {1, 1}, {3});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor framed(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor baseline(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    const double values[] = {10, 20, 30};
    for (auto* ex : {&framed, &baseline})
      std::copy_n(values, 3, ex->value_ptr(2));
    for (double theta_value : {.25, .25, -.5, 2.0}) {
      const auto expected = evaluate(baseline, theta_value, 0);
      check(same(evaluate(framed, theta_value, 0), expected),
            "frame boundaries preserve promotion and target accumulation");
      close(expected.value, theta_value * (157 + 2 * theta_value),
            "promotion fixture reaches its inactive first iteration");
    }
  }

  for (bool substantial : {false, true}) {
    auto plan = recurrence(400);
    auto& loop = plan->root.children[1];
    const int bound = loop.upper;
    const int inner_upper = scalar(*plan, 20000);
    const int inner_iterator = plan->body.add_slot(1, false);
    const int inner_snapshot = plan->body.add_slot(1, false);
    // Retaining this data iterator creates recording metadata but leaves
    // no replay instructions. Keep the actual outer bound modest so the
    // ordinary prefix-reservation path needs no large allocation.
    loop.children[0].children.insert(
        loop.children[0].children.begin(),
        counted(loop.lower, inner_upper, inner_iterator,
                alias(inner_snapshot, inner_iterator)));
    if (substantial) {
      // The loop index prevents invariant-call memoization. These calls
      // distinguish replay work from a large potential iteration count.
      for (int i = 0; i < 128; ++i) {
        const int out = plan->body.add_slot(1, false);
        loop.children[0].children.push_back(
            call(*plan, OP_ADD, {0, loop.iterator}, out));
      }
    }
    plan->imports.push_back({bound, 2, 0, false, true});
    plan->prepare();
    for (const auto& op : plan->body.ops)
      if (op.opcode == OP_TANHV)
        check(set_forward(plan->root, &op - plan->body.ops.data(),
                          frame_late_failure),
              "install failure after automatic frame selection");
    Executor automatic = diagnosed_executor(outer(plan, {1, 1}, {1}));
    automatic.value_ptr(2)[0] = 400;
    frame_failure_calls = 0;
    stanli_test::StdoutCapture captured(stderr);
    const bool threw =
        throws<std::runtime_error>([&] { (void)evaluate(automatic, .1, .7); },
                                   "injected failure after frame selection");
    const auto diagnostics = captured.finish();
    check(
        threw && (diagnostics.find("frame_selection:") != std::string::npos) ==
                     substantial,
        "automatic frames require substantial replay work as well as storage");
    automatic.value_ptr(2)[0] = 3;
    Executor baseline(outer(recurrence(3)));
    check(same(evaluate(automatic, .1, .7), evaluate(baseline, .1, .7)),
          "retry discards a partially recorded automatic frame tape");
  }

  // Run the established semantic suites through the forced frame path too.
  // Tests that assert the old recorder's storage statistics remain outside
  // here.
  test_setenv("STANLI_STRUCTURED_FRAMES", "1");
  inplace_import_base_tests();
  inplace_duplicate_position_tests();
  inplace_lifo_undo_tests();
  runtime_trip_tests();
  concurrency_tests();
  failure_tests();
  runtime_slice_tests();
  runtime_index_tests();
  test_unsetenv("STANLI_STRUCTURED_FRAMES");
}

static std::vector<double> recording_call_order;
static void recording_ordered_mul(KernelCtx& ctx) {
  recording_call_order.push_back(ctx.in[0].data[0]);
  recording_call_order.push_back(ctx.in[1].data[0]);
  find_kernel(OP_MUL)->forward(ctx);
}

static void compiled_recording_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), choose = fresh(), rows = fresh(), upper = fresh();
  const int row = fresh(), inner = fresh(), counter = fresh();
  const int zero = scalar(*plan, 0), one = scalar(*plan, 1);
  const int two = scalar(*plan, 2), three = scalar(*plan, 3);
  const int skip_row = fresh(), skip_inner = fresh(), stop_inner = fresh();
  const int stop_row = fresh(), condition = fresh(), condition_exit = fresh();
  const int next_counter = fresh(), skip_body = fresh();
  const int inner_product = fresh(), row_product = fresh(),
            while_product = fresh();
  const auto compare = [&](int a, int b, int out, int variant) {
    Node n = call(*plan, OP_COMPARE, {a, b}, out);
    plan->body.ops[n.op].variant = variant;
    return n;
  };
  const auto flow = [](Node::Kind kind) {
    Node n;
    n.kind = kind;
    return n;
  };
  plan->imports = {{theta, 0, 0, true, false},
                   {choose, 1, 0, true, false},
                   {rows, 2, 0, false, true},
                   {upper, 3, 0, false, true}};
  plan->root = counted(
      one, rows, row,
      sequence(
          {compare(row, two, skip_row, 4),
           branch(skip_row, flow(Node::Continue), sequence({})),
           counted(
               one, upper, inner,
               sequence({compare(inner, two, skip_inner, 4),
                         branch(skip_inner, flow(Node::Continue), sequence({})),
                         compare(inner, three, stop_inner, 2),
                         branch(stop_inner, flow(Node::Break), sequence({})),
                         call(*plan, OP_MUL, {theta, inner}, inner_product),
                         call(*plan, OP_MUL, {inner_product, row}, row_product),
                         target(row_product)})),
           alias(counter, zero),
           while_loop(
               condition,
               sequence({compare(counter, three, condition, 0),
                         compare(counter, one, condition_exit, 4),
                         branch(condition_exit,
                                branch(choose, flow(Node::Break),
                                       flow(Node::Continue)),
                                sequence({}))}),
               sequence({call(*plan, OP_ADD, {counter, one}, next_counter),
                         alias(counter, next_counter),
                         compare(counter, two, skip_body, 4),
                         branch(skip_body, flow(Node::Continue), sequence({})),
                         call(*plan, OP_MUL, {theta, counter}, while_product),
                         target(while_product)})),
           compare(row, three, stop_row, 2),
           branch(stop_row, flow(Node::Break), sequence({}))}));
  plan->has_target = true;
  plan->prepare();
  for (const auto& op : plan->body.ops)
    if (op.opcode == OP_MUL)
      check(set_forward(plan->root, &op - plan->body.ops.data(),
                        recording_ordered_mul),
            "install ordered recording callback");
  const auto graph = outer(plan, {1, 1}, {1, 1});
  test_setenv("STANLI_STRUCTURED_FRAMES", "1");
  Executor candidate = diagnosed_executor(graph);
  Executor interpreted(graph);
  test_unsetenv("STANLI_STRUCTURED_FRAMES");
  test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
  Executor tree(graph);
  test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
  bool compiled = false;
  for (int n : {0, 1, 6, 6, 3}) {
    for (int bound : {0, 1, 5}) {
      for (auto* ex : {&candidate, &interpreted, &tree}) {
        ex->value_ptr(2)[0] = n;
        ex->value_ptr(3)[0] = bound;
      }
      for (double choose_value : {0.0, 1.0, 0.0}) {
        for (double theta_value : {.25, .25, -.5}) {
          recording_call_order.clear();
          const auto expected = evaluate(tree, theta_value, choose_value);
          std::vector<double> order;
          for (auto* ex : {&interpreted, &candidate}) {
            test_setenv("STANLI_STRUCTURED_COMPILED_RECORDING",
                        ex == &candidate ? "1" : "0");
            recording_call_order.clear();
            stanli_test::StdoutCapture capture(stderr);
            const auto actual = evaluate(*ex, theta_value, choose_value);
            const auto diagnostics = capture.finish();
            compiled |=
                ex == &candidate &&
                diagnostics.find("compiled_recording:") != std::string::npos;
            check(
                std::memcmp(&actual, &expected, sizeof(Evaluation)) == 0,
                "compiled nested loops preserve values and gradients bitwise");
            // A guard failure may run a pure prefix before re-recording.
            // Compare call order with the same frame executor and its tree
            // recorder, while the fully interpreted executor checks values.
            if (ex == &interpreted)
              order = recording_call_order;
            else
              check(recording_call_order == order,
                    "compiled break and continue preserve kernel evaluation "
                    "order");
          }
        }
      }
    }
  }
  check(compiled, "nested-control fixture executes the compiled recorder");
  for (double invalid :
       {1.5, std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(), 2147483648.0}) {
    for (auto* ex : {&candidate, &interpreted, &tree}) {
      ex->value_ptr(2)[0] = 3;
      ex->value_ptr(3)[0] = invalid;
      test_setenv("STANLI_STRUCTURED_COMPILED_RECORDING",
                  ex == &candidate ? "1" : "0");
      check(throws<std::logic_error>([&] { (void)evaluate(*ex, .25, 0); },
                                     "structured loop invalid integer bounds"),
            "compiled nested bounds retain validation failures");
      ex->value_ptr(3)[0] = 5;
    }
    const auto expected = evaluate(tree, .25, 0);
    test_setenv("STANLI_STRUCTURED_COMPILED_RECORDING", "1");
    const auto retried = evaluate(candidate, .25, 0);
    check(std::memcmp(&retried, &expected, sizeof(Evaluation)) == 0,
          "compiled recorder discards partial execution after failure");
  }
  test_unsetenv("STANLI_STRUCTURED_COMPILED_RECORDING");
}

// A forward that is not the registered kernel's, as an extension would install.
static void data_recording_custom_index(KernelCtx& ctx) {
  find_kernel(OP_INDEX_DYNAMIC)->forward(ctx);
}

static void data_recording_tests() {
  for (int mode : {0, 1, 2, 3, 4}) {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int threshold = plan->body.add_slot(1, false);
    const int table = plan->body.add_slot(3, false);
    const int rows = plan->body.add_slot(1, false);
    const int row = plan->body.add_slot(1, false);
    const int picked = plan->body.add_slot(1, false);
    const int condition = plan->body.add_slot(1, false);
    const int one = scalar(*plan, 1), zero = scalar(*plan, 0);
    plan->imports = {{theta, 0, 0, true, false},
                     {threshold, 1, 0, true, false},
                     {table, 2, 0, false, true},
                     {rows, 3, 0, false, true}};
    Node read = call(*plan, OP_INDEX_DYNAMIC, {table, row}, picked);
    attach(*plan, read.op, single_spec(3));
    if (mode == 3) read.forward = data_recording_custom_index;
    Node compare = call(*plan, OP_COMPARE,
                        {picked, mode == 1   ? threshold
                                 : mode == 4 ? condition
                                             : zero},
                        condition);
    plan->body.ops[compare.op].variant = 2;
    std::vector<Node> body;
    if (mode == 2) {
      body.push_back(alias(picked, zero));
      body.push_back(alias(condition, zero));
    }
    body.push_back(std::move(read));
    body.push_back(std::move(compare));
    body.push_back(branch(condition, target(theta), sequence({})));
    plan->root = counted(one, rows, row, sequence(std::move(body)));
    plan->has_target = true;
    plan->prepare();
    const auto graph = outer(plan, {1, 1}, {3, 1});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor candidate = diagnosed_executor(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor tree(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    test_setenv("STANLI_STRUCTURED_COMPILED_RECORDING", "1");
    for (int step = 0; step < 6; ++step) {
      const double values[] = {5, step < 4 ? -2.0 : 3.0, 7};
      for (auto* ex : {&candidate, &tree}) {
        std::copy_n(values, 3, ex->value_ptr(2));
        ex->value_ptr(3)[0] = 3;
      }
      const double cutoff = step < 2 ? 0 : 6;
      const auto expected = evaluate(tree, .25, cutoff);
      stanli_test::StdoutCapture capture(stderr);
      const auto actual = evaluate(candidate, .25, cutoff);
      const auto diagnostics = capture.finish();
      check(
          std::memcmp(&actual, &expected, sizeof(Evaluation)) == 0,
          "data recording preserves values and gradients across guard changes");
      if (step == 0) {
        check(reported_field(diagnostics, "data_branches=") ==
                  (mode == 0 ? 1 : 0),
              "data branches fuse only adjacent proven immutable producers");
        check(reported_field(diagnostics, "data_kernels=") ==
                  (mode == 0                ? 2
                   : mode == 1 || mode == 4 ? 1
                                            : 0),
              "data recording refuses alternate writers, overrides and "
              "self-reads");
        check(reported_field(diagnostics, "data_published=") ==
                  (mode == 0                ? 2
                   : mode == 1 || mode == 4 ? 1
                                            : 0),
              "data recording executes only with proven constant live inputs");
      }
    }
    for (auto* ex : {&candidate, &tree}) {
      ex->value_ptr(3)[0] = 4;
      check(throws<std::out_of_range>([&] { (void)evaluate(*ex, .25, 0); },
                                      "structured index out of range"),
            "data recording preserves a later-iteration index failure");
      ex->value_ptr(3)[0] = 3;
    }
    const auto expected = evaluate(tree, -.5, 0);
    const auto retried = evaluate(candidate, -.5, 0);
    check(std::memcmp(&expected, &retried, sizeof(Evaluation)) == 0,
          "data recording retries after a partially evaluated block");
  }
  test_unsetenv("STANLI_STRUCTURED_COMPILED_RECORDING");
}

static void data_branch_entry_tests() {
  for (int mode : {0, 1}) {
    auto plan = std::make_shared<StructuredLoop>();
    const auto fresh = [&]() { return plan->body.add_slot(1, false); };
    const int theta = fresh(), beta = fresh(), row = fresh();
    const int table = plan->body.add_slot(5, false);
    const int condition = fresh();
    const int zero = scalar(*plan, 0), one = scalar(*plan, 1);
    const int five = scalar(*plan, 5);
    plan->imports = {{theta, 0, 0, true, false},
                     {beta, 1, 0, true, false},
                     {table, 2, 0, false, true}};
    Node body;
    if (mode == 0) {
      const int choose = fresh(), minus_two = scalar(*plan, -2);
      Node read = call(*plan, OP_INDEX_DYNAMIC, {table, row}, choose);
      attach(*plan, read.op, single_spec(5));
      // The then-arm jumps directly into the retained sibling Branch,
      // both before the producer's first publication and on later trips.
      body = sequence({std::move(read),
                       branch(choose, sequence({}),
                              call(*plan, OP_ADD, {row, minus_two}, condition)),
                       branch(condition, target(theta), sequence({}))});
    } else {
      const int counter = fresh(), next = fresh(), skip = fresh();
      const int three = scalar(*plan, 3);
      Node skip_test = call(*plan, OP_COMPARE, {counter, one}, skip);
      plan->body.ops[skip_test.op].variant = 4;
      Node test = call(*plan, OP_COMPARE, {counter, three}, condition);
      plan->body.ops[test.op].variant = 0;
      Node skip_condition;
      skip_condition.kind = Node::Continue;
      // Continue in the condition block enters the retained WhileTest
      // directly, reusing the true condition from counter == 0.
      body = sequence(
          {alias(counter, zero),
           while_loop(condition,
                      sequence({std::move(skip_test),
                                branch(skip, skip_condition, sequence({})),
                                std::move(test)}),
                      sequence({target(theta),
                                call(*plan, OP_ADD, {counter, one}, next),
                                alias(counter, next)}))});
    }
    plan->root = counted(one, five, row, std::move(body));
    plan->has_target = true;
    plan->prepare();
    const auto graph = outer(plan, {1, 1}, {5});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor candidate = diagnosed_executor(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor tree(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    test_setenv("STANLI_STRUCTURED_COMPILED_RECORDING", "1");
    for (int step = 0; step < 4; ++step) {
      for (auto* ex : {&candidate, &tree})
        for (int i = 0; i < 5; ++i)
          ex->value_ptr(2)[i] = (i + (step >= 2)) % 2 == 0;
      const double theta_value = step % 2 == 0 ? .25 : -.5;
      const auto expected = evaluate(tree, theta_value, 0);
      const int count = mode == 1 ? 15 : step < 2 ? 2 : 5;
      close(expected.value, count * theta_value,
            "branch-entry fixture visits the expected targets");
      close(expected.gradient[0], count,
            "branch-entry fixture has the expected gradient");
      stanli_test::StdoutCapture capture(stderr);
      const auto actual = evaluate(candidate, theta_value, 0);
      const auto diagnostics = capture.finish();
      check(std::memcmp(&actual, &expected, sizeof(Evaluation)) == 0,
            "fused data branches preserve independent control-flow entries");
      if (step == 0)
        check(reported_field(diagnostics, "data_branches=") ==
                  (mode == 0 ? 1 : 2),
              "branch-entry fixture fuses its Branch and WhileTest producers");
    }
  }
  test_unsetenv("STANLI_STRUCTURED_COMPILED_RECORDING");
}

static void conditional_data_recording_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), choose = fresh(), rows = fresh(), row = fresh();
  const int table = plan->body.add_slot(12, false);
  const int picked = fresh(), cutoff = fresh();
  const int before = fresh(), read_now = fresh(), after = fresh();
  const int one = scalar(*plan, 1), zero = scalar(*plan, 0);
  const int eight = scalar(*plan, 8), twelve = scalar(*plan, 12);
  plan->imports = {{theta, 0, 0, true, false},
                   {choose, 1, 0, true, false},
                   {table, 2, 0, false, true},
                   {rows, 3, 0, false, true}};
  const auto compare = [&](int a, int b, int out) {
    auto n = call(*plan, OP_COMPARE, {a, b}, out);
    plan->body.ops[n.op].variant = 2;
    return n;
  };
  Node read = call(*plan, OP_INDEX_DYNAMIC, {table, row}, picked);
  attach(*plan, read.op, single_spec(12));
  plan->root = counted(
      one, rows, row,
      sequence({compare(picked, zero, before),
                branch(before, target(theta), sequence({})),
                branch(choose, alias(cutoff, twelve), alias(cutoff, eight)),
                compare(row, cutoff, read_now),
                branch(read_now, std::move(read), sequence({})),
                compare(picked, cutoff, after),
                branch(after, target(theta), sequence({}))}));
  plan->has_target = true;
  plan->prepare();
  const auto graph = outer(plan, {1, 1}, {12, 1});
  test_setenv("STANLI_STRUCTURED_FRAMES", "1");
  Executor candidate = diagnosed_executor(graph);
  test_unsetenv("STANLI_STRUCTURED_FRAMES");
  test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
  Executor tree(graph);
  test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
  test_setenv("STANLI_STRUCTURED_COMPILED_RECORDING", "1");
  bool specialized = false;
  for (int n : {0, 1, 12, 12, 0, 12}) {
    for (int sign : {1, -1}) {
      for (auto* ex : {&candidate, &tree}) {
        for (int i = 0; i < 12; ++i) ex->value_ptr(2)[i] = sign * (i + 2);
        ex->value_ptr(3)[0] = n;
      }
      for (double choose_value : {1.0, 0.0, 0.0, 1.0}) {
        const auto expected = evaluate(tree, -.25, choose_value);
        stanli_test::StdoutCapture capture(stderr);
        const auto actual = evaluate(candidate, -.25, choose_value);
        const auto diagnostics = capture.finish();
        specialized |= reported_field(diagnostics, "data_kernels=") == 4;
        check(std::memcmp(&actual, &expected, sizeof(Evaluation)) == 0,
              "conditional data instructions preserve initial reads and "
              "guarded assignments");
        double value_only = 0;
        for (auto* ex : {&tree, &candidate}) {
          ex->params_data()[0] = .75;
          ex->params_data()[1] = 1 - choose_value;
          const double value = ex->forward_value_only();
          if (ex == &tree)
            value_only = value;
          else
            check(std::memcmp(&value, &value_only, sizeof(double)) == 0,
                  "conditional data recording permits interleaved value-only "
                  "execution");
        }
      }
    }
  }
  check(specialized,
        "conditional constancy fixture exercises data instructions");
  test_unsetenv("STANLI_STRUCTURED_COMPILED_RECORDING");
}

static void mutable_data_recording_tests() {
  for (bool parameter_write : {false, true}) {
    auto plan = std::make_shared<StructuredLoop>();
    const auto fresh = [&]() { return plan->body.add_slot(1, false); };
    const int theta = fresh(), beta = fresh(), rows = fresh(), row = fresh();
    const int base = plan->body.add_slot(2, false);
    const int current = plan->body.add_slot(2, false);
    const int updated = plan->body.add_slot(2, false);
    const int changed = plan->body.add_slot(2, false);
    const int picked = fresh(), condition = fresh();
    const int one = scalar(*plan, 1), two = scalar(*plan, 2);
    plan->imports = {{theta, 0, 0, true, false},
                     {beta, 1, 0, true, false},
                     {base, 2, 0, false, true},
                     {rows, 3, 0, false, true}};
    Node write =
        call(*plan, OP_SET_INDEX_DYNAMIC, {current, one, row}, updated);
    attach(*plan, write.op, single_spec(2));
    Node write_later =
        call(*plan, OP_SET_INDEX_DYNAMIC,
             {current, two, parameter_write ? beta : row}, changed);
    attach(*plan, write_later.op, single_spec(2));
    Node read = call(*plan, OP_INDEX_DYNAMIC, {current, one}, picked);
    attach(*plan, read.op, single_spec(2));
    Node compare = call(*plan, OP_COMPARE, {picked, row}, condition);
    plan->body.ops[compare.op].variant = 4;
    plan->root = sequence(
        {alias(current, base),
         counted(one, rows, row,
                 sequence({std::move(write), alias(current, updated),
                           std::move(read), std::move(compare),
                           branch(condition, target(theta), sequence({})),
                           std::move(write_later), alias(current, changed)}))});
    plan->has_target = true;
    plan->prepare();
    const auto graph = outer(plan, {1, 1}, {2, 1});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor candidate = diagnosed_executor(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor tree(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    bool checked_proof = false;
    for (int n : {0, 1, 12, 12, 2}) {
      for (auto* ex : {&candidate, &tree}) {
        ex->value_ptr(2)[0] = -3;
        ex->value_ptr(2)[1] = 7;
        ex->value_ptr(3)[0] = n;
      }
      for (double beta_value : {.25, -.5, .25}) {
        const auto expected = evaluate(tree, .5, beta_value);
        stanli_test::StdoutCapture capture(stderr);
        const auto actual = evaluate(candidate, .5, beta_value);
        const auto diagnostics = capture.finish();
        check(std::memcmp(&actual, &expected, sizeof(Evaluation)) == 0,
              "data recorder tracks in-place writes across cells and frames");
        if (n > 0 && !checked_proof) {
          check(
              reported_field(diagnostics, "data_kernels=") ==
                  (parameter_write ? 0 : 2),
              "static data proof refuses a container with any parameter write");
          checked_proof = true;
        }
      }
    }
  }
}

static std::shared_ptr<StructuredLoop> prepared_index_plan(
    int rank, bool matrix, int mode = 0, int malformed = 0, bool late = false) {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh(), rows = fresh(), row = fresh();
  const int base = plan->body.add_slot(int64_t{1} << rank, false);
  const int first = plan->body.add_slot(rank + 1, false);
  const int second = plan->body.add_slot(rank + 1, false);
  const int selectors = plan->body.add_slot(rank + 1, false);
  const int picked = fresh(), choose = fresh(), gate = fresh(), after = fresh();
  const int condition = fresh();
  const int one = scalar(*plan, 1), eight = scalar(*plan, 8);
  const int zero = scalar(*plan, 0);
  plan->fills.push_back({picked, {-19}});
  plan->imports = {{theta, 0, 0, true, false},  {beta, 1, 0, true, false},
                   {base, 2, 0, false, true},   {first, 3, 0, false, mode != 5},
                   {second, 4, 0, false, true}, {rows, 5, 0, false, true}};
  auto spec = std::make_shared<DynamicIndexSpec>();
  spec->selected_size = 1;
  spec->matrix_leaf = matrix;
  for (int d = 0; d < rank; ++d) {
    int64_t stride = int64_t{1} << (rank - 1 - d);
    if (matrix && d == rank - 2) stride = 1;
    if (matrix && d == rank - 1) stride = 2;
    spec->axes.push_back({DynamicIndexSpec::Axis::Single, 2, stride, 1, d});
  }
  if (mode == 1) spec->axes[0].extent_input_offset = rank;
  if (mode == 2) spec->axes[0].count_input_offset = rank;
  if (mode == 3) spec->axes[0].kind = DynamicIndexSpec::Axis::Multi;
  if (malformed == 1) spec->axes[0].stride += 1;
  if (malformed == 2) spec->axes[0].input_offset = rank + 1;
  if (malformed == 3) spec->axes[0].selector_input = 6;
  if (malformed == 4) spec->axes[0].extent += 1;
  Node read =
      mode == 6
          ? call(*plan, OP_INDEX_DYNAMIC, {base, selectors, second}, picked)
          : call(*plan, OP_INDEX_DYNAMIC, {base, selectors}, picked);
  if (mode == 6) {
    spec->input_count = 3;
    for (int d = 1; d < rank; d += 2) spec->axes[d].selector_input = 2;
  }
  attach(*plan, read.op, spec);
  if (mode == 4) read.forward = data_recording_custom_index;
  Node pick = call(*plan, OP_COMPARE, {row, eight}, choose);
  plan->body.ops[pick.op].variant = 1;
  Node enabled = call(*plan, OP_COMPARE, {theta, zero}, gate);
  plan->body.ops[enabled.op].variant = 2;
  Node delayed = call(*plan, OP_COMPARE, {row, eight}, after);
  plan->body.ops[delayed.op].variant = 2;
  Node compare = call(*plan, OP_COMPARE, {picked, beta}, condition);
  plan->body.ops[compare.op].variant = 2;
  if (late) read = branch(after, std::move(read), sequence({}));
  plan->root = counted(
      one, rows, row,
      sequence(
          {std::move(pick),
           branch(choose, alias(selectors, first), alias(selectors, second)),
           std::move(enabled), std::move(delayed),
           branch(gate, std::move(read), sequence({})), std::move(compare),
           branch(condition, target(theta), target(beta))}));
  plan->has_target = true;
  plan->prepare();
  return plan;
}

static void prepared_index_inputs(Executor& ex, int rank, int mode, int trips) {
  for (int i = 0; i < (1 << rank); ++i) ex.value_ptr(2)[i] = i - 2.5;
  for (int d = 0; d < rank; ++d) {
    ex.value_ptr(3)[d] = 1 + d % 2;
    ex.value_ptr(4)[d] = 2 - d % 2;
  }
  ex.value_ptr(3)[rank] = ex.value_ptr(4)[rank] = mode == 2 ? 1 : 2;
  ex.value_ptr(5)[0] = trips;
}

static void prepared_index_tests() {
  for (int rank : {1, 2, 3, 9}) {
    for (int mode = 0; mode < 7; ++mode) {
      const bool matrix = rank == 3;
      const bool late = rank == 9;
      const auto graph =
          outer(prepared_index_plan(rank, matrix, mode, 0, late), {1, 1},
                {int64_t{1} << rank, rank + 1, rank + 1, 1});
      test_setenv("STANLI_STRUCTURED_FRAMES", "1");
      Executor candidate = diagnosed_executor(graph);
      test_unsetenv("STANLI_STRUCTURED_FRAMES");
      test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
      Executor tree(graph);
      test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
      for (int step = 0; step < 6; ++step) {
        const int trips = step == 0 ? 0 : 12;
        for (auto* ex : {&candidate, &tree}) {
          prepared_index_inputs(*ex, rank, mode, trips);
          // Changes physical bindings inside a recording and import values
          // between recordings. Mode 2 also visits a logically empty read.
          ex->value_ptr(4)[0] = step == 4 ? 1 : 2;
          if (mode == 1 && step == 4) ex->value_ptr(4)[rank] = 1;
          if (mode == 2 && step == 4) ex->value_ptr(4)[rank] = 0;
          ex->value_ptr(2)[0] += step;
        }
        const double theta = step == 1 || step == 3 ? -.25 : .25;
        const double beta = step == 5 ? 100 : .5;
        const auto expected = evaluate(tree, theta, beta);
        stanli_test::StdoutCapture capture(stderr);
        const auto actual = evaluate(candidate, theta, beta);
        const auto diagnostics = capture.finish();
        check(std::memcmp(&actual, &expected, sizeof(Evaluation)) == 0,
              "prepared point reads preserve rank, aliases, guards and retry");
        if (trips &&
            diagnostics.find("recording_proofs:") != std::string::npos) {
          check(reported_field(diagnostics, "index_sites=") ==
                    (mode == 0 || mode == 6),
                "index preparation refuses dynamic geometry and custom calls");
          check(reported_field(diagnostics, "index_prepared=") ==
                    ((mode == 0 || mode == 6) && theta > 0),
                "index preparation publishes only after an executed read");
        }
        if (step == 2) {
          candidate.params_data()[0] = -.5;
          candidate.params_data()[1] = beta;
          const auto forward_expected = evaluate(tree, -.5, beta);
          close(candidate.forward_value_only(), forward_expected.value,
                "prepared indices permit interleaved value-only evaluation");
        }
      }
    }
  }
}

static void prepared_index_failure_tests() {
  const auto outcome = [](Executor& ex, double theta) {
    try {
      (void)evaluate(ex, theta, .5);
      return std::string();
    } catch (const std::out_of_range& e) {
      return std::string("range:") + e.what();
    } catch (const std::logic_error& e) {
      return std::string("logic:") + e.what();
    }
  };
  for (int malformed = 0; malformed < 5; ++malformed) {
    const int rank = 3;
    const auto graph = outer(prepared_index_plan(rank, true, 0, malformed),
                             {1, 1}, {8, 4, 4, 1});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor candidate = diagnosed_executor(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor tree(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    for (auto* ex : {&candidate, &tree})
      prepared_index_inputs(*ex, rank, 0, 12);
    check(outcome(candidate, -.25).empty(),
          "untaken malformed index does not fail during recording compilation");
    for (double bad :
         {0.0, -1.0, 1.5, 3.0, std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::quiet_NaN()}) {
      for (auto* ex : {&candidate, &tree}) {
        prepared_index_inputs(*ex, rank, 0, 12);
        ex->value_ptr(4)[2] = bad;
      }
      const auto expected = outcome(tree, .25);
      const auto actual = outcome(candidate, .25);
      check(!expected.empty() && actual == expected,
            "prepared indices preserve first-use and later-iteration errors");
      if (!malformed) {
        for (auto* ex : {&candidate, &tree})
          prepared_index_inputs(*ex, rank, 0, 12);
        const auto expected_retry = evaluate(tree, .25, .5);
        const auto actual_retry = evaluate(candidate, .25, .5);
        check(std::memcmp(&expected_retry, &actual_retry, sizeof(Evaluation)) ==
                  0,
              "prepared indices discard failed-recording state before retry");
      }
    }
  }
}

static void prepared_iterator_tests() {
  for (int mode = 0; mode < 7; ++mode) {
    auto plan = std::make_shared<StructuredLoop>();
    const auto fresh = [&]() { return plan->body.add_slot(1, false); };
    const int theta = fresh(), beta = fresh(), rows = fresh(), limit = fresh();
    const int row = fresh(), iterator = fresh(), lower = fresh(),
              upper = fresh();
    const int gate = fresh();
    const int zero = scalar(*plan, 0), one = scalar(*plan, 1);
    const int two = scalar(*plan, 2), three = scalar(*plan, 3);
    plan->imports = {{theta, 0, 0, true, false},
                     {beta, 1, 0, true, false},
                     {rows, 2, 0, false, true},
                     {limit, 3, 0, false, true}};
    const auto comparison_body = [&]() {
      const int condition = fresh();
      Node compare = call(*plan, OP_COMPARE, {iterator, beta}, condition);
      plan->body.ops[compare.op].variant = 2;
      return sequence(
          {std::move(compare), branch(condition, target(theta), target(beta))});
    };
    std::vector<Node> body;
    if (mode == 6) {
      const int condition = fresh();
      Node compare = call(*plan, OP_COMPARE, {iterator, zero}, condition);
      plan->body.ops[compare.op].variant = 4;
      Node next;
      next.kind = Node::Continue;
      body.push_back(std::move(compare));
      body.push_back(branch(condition, std::move(next), sequence({})));
    }
    body.push_back(comparison_body());
    if (mode == 1) body.push_back(alias(iterator, zero));
    if (mode == 2) body.push_back(call(*plan, OP_ADD, {zero, one}, iterator));
    if (mode == 3)
      body.push_back(counted(one, two, iterator, comparison_body()));
    if (mode == 5) body.push_back(target(iterator));
    if (mode == 6) {
      const int condition = fresh();
      Node compare = call(*plan, OP_COMPARE, {iterator, one}, condition);
      plan->body.ops[compare.op].variant = 4;
      Node stop;
      stop.kind = Node::Break;
      body.push_back(std::move(compare));
      body.push_back(branch(condition, std::move(stop), sequence({})));
    }
    Node bounds = call(*plan, OP_INT_ARITH, {row, three}, lower);
    plan->body.ops[bounds.op].variant = 1;
    Node choose = call(*plan, OP_COMPARE, {theta, zero}, gate);
    plan->body.ops[choose.op].variant = 2;
    plan->root = counted(
        one, rows, row,
        sequence({std::move(bounds), std::move(choose),
                  branch(gate, alias(upper, limit), alias(upper, three)),
                  counted(lower, mode == 4 ? beta : upper, iterator,
                          sequence(std::move(body)))}));
    plan->has_target = true;
    plan->prepare();
    const auto graph = outer(plan, {1, 1}, {1, 1});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor candidate = diagnosed_executor(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor tree(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    for (int trips : {0, 1, 12, 12, 2}) {
      for (auto* ex : {&candidate, &tree}) {
        ex->value_ptr(2)[0] = trips;
        ex->value_ptr(3)[0] = trips == 2 ? 0 : 4;
      }
      for (double theta : {.25, -.25, .25}) {
        const auto expected = evaluate(tree, theta, 2);
        stanli_test::StdoutCapture capture(stderr);
        const auto actual = evaluate(candidate, theta, 2);
        const auto diagnostics = capture.finish();
        check(std::memcmp(&actual, &expected, sizeof(Evaluation)) == 0,
              "prepared iterators preserve re-entry, guards, zero trips and "
              "break/continue");
        if (trips && diagnostics.find("recording_proofs:") != std::string::npos)
          check(reported_field(diagnostics, "data_iterators=") ==
                    (mode == 0 || mode == 6),
                "prepared iterators require a unique writer, data bounds and "
                "transient storage");
      }
    }
  }
}

static void frame_layout_tests() {
  for (int mode : {0, 1, 2}) {
    auto plan = std::make_shared<StructuredLoop>();
    const auto fresh = [&]() { return plan->body.add_slot(1, false); };
    const int theta = fresh(), beta = fresh(), row = fresh(), choose = fresh();
    const int table = plan->body.add_slot(6, false);
    const int one = scalar(*plan, 1), six = scalar(*plan, 6);
    plan->imports = {{theta, 0, 0, true, false},
                     {beta, 1, 0, true, false},
                     {table, 2, 0, false, true}};
    Node read = call(*plan, OP_INDEX_DYNAMIC, {table, row}, choose);
    attach(*plan, read.op, single_spec(6));
    std::vector<Node> body{std::move(read)};
    if (mode == 0) {
      const int rhs = fresh(), sum = fresh();
      // The same external binding first serves both operands, then splits.
      // The reverse transition safely permits two external indices to alias.
      body.push_back(branch(choose, alias(rhs, theta), alias(rhs, beta)));
      body.push_back(call(*plan, OP_ADD, {theta, rhs}, sum));
      body.push_back(target(sum));
    } else {
      const int initial = plan->body.add_slot(3, false);
      const int current = plan->body.add_slot(3, false);
      const int updated = plan->body.add_slot(3, false);
      const int selectors = plan->body.add_slot(2, false);
      const int first = plan->body.add_slot(2, false);
      const int second = plan->body.add_slot(2, false);
      const int picked = plan->body.add_slot(2, false), sum = fresh();
      plan->fills.push_back({initial, {4, 5, 6}});
      plan->fills.push_back({first, {1, 2}});
      plan->fills.push_back({second, mode == 1 ? std::vector<double>{1, 3}
                                               : std::vector<double>{2, 3}});
      Node write =
          call(*plan, OP_SET_INDEX_DYNAMIC, {current, one, theta}, updated);
      attach(*plan, write.op, single_spec(3));
      Node gather = call(*plan, OP_INDEX_DYNAMIC, {current, selectors}, picked);
      auto spec = std::make_shared<DynamicIndexSpec>();
      spec->axes = {{DynamicIndexSpec::Axis::Multi, 3, 1, 2, 0}};
      spec->selected_size = 2;
      attach(*plan, gather.op, spec);
      body.push_back(alias(current, initial));
      body.push_back(std::move(write));
      body.push_back(alias(current, updated));
      body.push_back(
          branch(choose, alias(selectors, first), alias(selectors, second)));
      body.push_back(std::move(gather));
      body.push_back(call(*plan, OP_SUM_VEC, {picked}, sum));
      body.push_back(target(sum));
    }
    plan->root = counted(one, six, row, sequence(std::move(body)));
    plan->has_target = true;
    plan->prepare();
    const auto graph = outer(plan, {1, 1}, {6});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    Executor candidate = diagnosed_executor(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor tree(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    for (int step = 0; step < 4; ++step) {
      for (auto* ex : {&candidate, &tree})
        for (int i = 0; i < 6; ++i)
          ex->value_ptr(2)[i] = (i / 2 + step / 2) % 2 == 0;
      const double theta_value = step % 2 ? -.5 : .25;
      const auto expected = evaluate(tree, theta_value, 2);
      stanli_test::StdoutCapture capture(stderr);
      const auto actual = evaluate(candidate, theta_value, 2);
      const auto diagnostics = capture.finish();
      check(std::memcmp(&actual, &expected, sizeof(Evaluation)) == 0,
            "checked layouts preserve alias splits, merges and index geometry");
      if (step == 0) {
        const auto attempts = reported_field(diagnostics, "layout_attempts=");
        const auto matches = reported_field(diagnostics, "layout_matches=");
        // Prefix establishes the empty code, the first row establishes one
        // body layout, and the changed alias/geometry establishes another.
        // Four body trips and the empty epilogue then reuse certified layouts.
        const bool exercised = attempts == 7 && matches == 5;
        if (!exercised)
          std::printf("layout mode=%d attempts=%zu matches=%zu\n", mode,
                      attempts, matches);
        check(exercised,
              "layout fixtures exercise both successful binding and refusal");
      }
      candidate.run_forward_only();
      const auto repeated = evaluate(candidate, theta_value, 2);
      check(std::memcmp(&repeated, &expected, sizeof(Evaluation)) == 0,
            "checked layouts retain state after a forward-only call");
    }
    Executor copied(candidate);
    const auto expected = evaluate(tree, .75, 2);
    const auto actual = evaluate(copied, .75, 2);
    check(std::memcmp(&actual, &expected, sizeof(Evaluation)) == 0,
          "checked layouts do not share mutable bindings across copies");
  }
}

static double frame_foreign_scratch = 0;
static void frame_foreign_scratch_mul(KernelCtx& ctx) {
  find_kernel(OP_MUL)->forward(ctx);
  // Emulate an extension kernel that publishes storage outside the tape.
  // Multiplication ignores scratch, so the numerical oracle is unchanged.
  ctx.scratch = &frame_foreign_scratch;
}
static int frame_backward_calls = 100;
static void frame_failing_tanh_backward(KernelCtx& ctx) {
  find_kernel(OP_TANHV)->backward(ctx);
  if (++frame_backward_calls == 2)
    throw std::runtime_error("injected frame backward failure");
}

static void frame_clone_tests() {
  const auto same = [](const Evaluation& a, const Evaluation& b) {
    return std::memcmp(&a, &b, sizeof(Evaluation)) == 0;
  };
  const auto copy = [](const Executor& source, bool expected,
                       bool automatic = false) {
    if (automatic)
      test_unsetenv("STANLI_STRUCTURED_FRAMES");
    else
      test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
    stanli_test::StdoutCapture capture(stderr);
    auto clone = std::make_unique<Executor>(source);
    const auto diagnostic = capture.finish();
    test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    check((diagnostic.find("frame_clone:") != std::string::npos) == expected,
          "recorded clone accepts only a completed owned frame tape");
    return clone;
  };
  for (int mode : {0, 1, 2, 3}) {
    const auto graph = outer(mixed_cell_plan(mode), {1, 1}, {3});
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    auto source = std::make_unique<Executor>(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
    Executor tree(graph);
    test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
    const double data[] = {4, 5, 6};
    for (auto* ex : {source.get(), &tree})
      std::copy_n(data, 3, ex->value_ptr(2));
    auto cold = copy(*source, false);
    const auto expected = evaluate(tree, .25, 2);
    check(same(evaluate(*source, .25, 2), expected), "clone source oracle");
    if (mode % 2) source->run_forward_only();
    auto clone = copy(*source, true);
    auto chain = copy(*clone, true);
    stanli_test::StdoutCapture capture(stderr);
    const auto actual = evaluate(*clone, .25, 2);
    const auto diagnostics = capture.finish();
    check(same(actual, expected) &&
              diagnostics.find("frames:") == std::string::npos,
          "recorded clone replays its first gradient without recording");
    check(same(evaluate(*chain, .25, 2), expected),
          "copy of an unused recorded copy relocates every binding again");
    check(same(evaluate(*cold, .25, 2), expected),
          "a refused clone records afresh");

    // Mutating and destroying the source cannot invalidate the copied tape.
    source->value_ptr(2)[1] = -3;
    (void)evaluate(*source, -.5, 1);
    source.reset();
    check(same(evaluate(*clone, .25, 2), expected),
          "recorded copy outlives source mutation and destruction");
    for (auto* ex : {clone.get(), &tree}) ex->value_ptr(2)[1] = -7;
    const auto changed = evaluate(tree, -.5, 1);
    check(same(evaluate(*clone, -.5, 1), changed),
          "changed data and guards re-record only the copied tape");
    check(same(evaluate(*chain, .25, 2), expected),
          "guard fallback leaves another copy independent");

    // Copies execute with private values, undo history, scratch and adjoints.
    auto concurrent = copy(*clone, true);
    const auto a_expected = evaluate(tree, -.25, 1);
    const auto b_expected = evaluate(tree, -.75, 1);
    Evaluation a{}, b{};
    stanli_test::StdoutCapture replay_capture(stderr);
    std::thread first([&] { a = evaluate(*clone, -.25, 1); });
    std::thread second([&] { b = evaluate(*concurrent, -.75, 1); });
    first.join();
    second.join();
    const auto replay_diagnostics = replay_capture.finish();
    check(same(a, a_expected) && same(b, b_expected) &&
              replay_diagnostics.find("frames:") == std::string::npos,
          "recorded copies replay independently on concurrent threads");
  }

  // A replay can throw after modifying private values. Such a partially
  // evaluated source must not publish its tape to a copy.
  auto plan = recurrence(20);
  plan->prepare();
  for (const auto& op : plan->body.ops)
    if (op.opcode == OP_TANHV)
      check(set_forward(plan->root, &op - plan->body.ops.data(),
                        frame_late_failure),
            "install recorded-clone failure injection");
  test_setenv("STANLI_STRUCTURED_FRAMES", "1");
  Executor failed(outer(plan));
  test_unsetenv("STANLI_STRUCTURED_FRAMES");
  frame_failure_calls = 100;
  (void)evaluate(failed, .1, .7);
  frame_failure_calls = 0;
  check(throws<std::runtime_error>([&] { (void)evaluate(failed, .1, .7); }),
        "clone fixture reaches a failure during recorded replay");
  auto recovered = copy(failed, false);
  frame_failure_calls = 100;
  Executor oracle(outer(recurrence(20)));
  check(same(evaluate(*recovered, .1, .7), evaluate(oracle, .1, .7)),
        "copy of failed replay starts from fresh state");

  auto backward_plan = recurrence(4);
  for (size_t i = 0; i < backward_plan->body.ops.size(); ++i)
    if (backward_plan->body.ops[i].opcode == OP_TANHV)
      check(set_backward(backward_plan->root, static_cast<int>(i),
                         frame_failing_tanh_backward),
            "install recorded-clone backward failure injection");
  test_setenv("STANLI_STRUCTURED_FRAMES", "1");
  Executor backward_failed(outer(backward_plan));
  test_unsetenv("STANLI_STRUCTURED_FRAMES");
  const auto backward_expected = evaluate(backward_failed, .1, .7);
  frame_backward_calls = 0;
  check(throws<std::runtime_error>(
            [&] { (void)evaluate(backward_failed, .1, .7); }),
        "clone fixture reaches a partially executed backward pass");
  auto backward_recovered = copy(backward_failed, false);
  frame_backward_calls = 100;
  check(same(evaluate(*backward_recovered, .1, .7), backward_expected),
        "copy of failed backward starts from fresh state");

  auto foreign_plan = recurrence(4);
  for (size_t i = 0; i < foreign_plan->body.ops.size(); ++i)
    if (foreign_plan->body.ops[i].opcode == OP_MUL) {
      auto* node = find_call(foreign_plan->root, static_cast<int>(i));
      node->kernel_scratch = 1;
      node->forward = frame_foreign_scratch_mul;
      check(!node->reuse_primal_output,
            "foreign-pointer fixture allocates retained scratch");
    }
  test_setenv("STANLI_STRUCTURED_FRAMES", "1");
  Executor foreign(outer(foreign_plan));
  test_unsetenv("STANLI_STRUCTURED_FRAMES");
  const auto foreign_expected = evaluate(foreign, .1, .7);
  auto refused_foreign = copy(foreign, false);
  check(same(evaluate(*refused_foreign, .1, .7), foreign_expected) &&
            same(evaluate(foreign, .1, .7), foreign_expected),
        "unknown pointer refuses transactionally without changing the source");

  Executor streamed(outer(recurrence(4)));
  const auto streamed_expected = evaluate(streamed, .1, .7);
  auto refused_stream = copy(streamed, false);
  check(same(evaluate(*refused_stream, .1, .7), streamed_expected),
        "stream source remains on the fresh-recording path");
  // The copied stream is now a completed frame tape. Destination policy still
  // controls admission, and non-target outputs must relocate like targets.
  auto output_copy = copy(*refused_stream, true);
  auto automatic_copy = copy(*refused_stream, true, true);
  test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
  auto no_replay_copy = copy(*refused_stream, false);
  test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
  const auto output_expected = evaluate(*no_replay_copy, .2, .3);
  check(same(evaluate(*output_copy, .2, .3), output_expected) &&
            same(evaluate(*automatic_copy, .2, .3), output_expected),
        "recorded output relocation agrees with destination replay refusal");
}

static void recording_shape_tests() {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), unused = fresh(), row = fresh(), inner = fresh();
  const int later = fresh(), bound = fresh(), product = fresh(),
            later_product = fresh();
  const int counts = plan->body.add_slot(4, false);
  const int one = scalar(*plan, 1), four = scalar(*plan, 4),
            twenty = scalar(*plan, 20);
  plan->imports = {{theta, 0, 0, true, false},
                   {unused, 1, 0, true, false},
                   {counts, 2, 0, false, true}};
  Node read = call(*plan, OP_INDEX_DYNAMIC, {counts, row}, bound);
  attach(*plan, read.op, single_spec(4));
  plan->root = sequence(
      {counted(one, four, row,
               sequence({std::move(read),
                         counted(one, bound, inner,
                                 sequence({call(*plan, OP_MUL, {theta, inner},
                                                product),
                                           target(product)}))})),
       counted(one, twenty, later,
               sequence({call(*plan, OP_MUL, {theta, later}, later_product),
                         target(later_product)}))});
  plan->has_target = true;
  plan->prepare();
  const auto graph = outer(plan, {1, 1}, {4});
  test_setenv("STANLI_STRUCTURED_FRAMES", "1");
  Executor candidate = diagnosed_executor(graph);
  test_unsetenv("STANLI_STRUCTURED_FRAMES");
  test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
  Executor tree(graph);
  test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
  for (int shift : {0, 1, 0}) {
    const double data[] = {0.0, 3.0 + shift, 1.0, 5.0};
    for (auto* ex : {&candidate, &tree}) std::copy_n(data, 4, ex->value_ptr(2));
    for (double theta_value : {.25, -.5}) {
      const auto expected = evaluate(tree, theta_value, 0);
      stanli_test::StdoutCapture capture(stderr);
      const auto actual = evaluate(candidate, theta_value, 0);
      const auto diagnostics = capture.finish();
      check(std::memcmp(&actual, &expected, sizeof(Evaluation)) == 0,
            "multiple outer loops and row-dependent inner shapes remain "
            "bitwise correct");
      if (theta_value == .25)
        check(reported_field(diagnostics, "programs=") >= 3,
              "row-dependent shape fixture records distinct frame programs");
    }
  }
}

struct RunResult {
  std::vector<std::vector<double>> evaluations;
  std::string diagnostics, error;
};

static std::vector<double> value_and_gradient(Executor& executor,
                                              double theta) {
  executor.params_data()[0] = theta;
  executor.params_data()[1] = .5;
  std::vector<double> gradient(static_cast<size_t>(executor.n_params()));
  const double value = executor.gradient(gradient.data());
  gradient.insert(gradient.begin(), value);
  return gradient;
}

static Node compare_node(StructuredLoop& plan, int a, int b, int out,
                         int variant) {
  Node n = call(plan, OP_COMPARE, {a, b}, out);
  plan.body.ops[n.op].variant = variant;
  return n;
}

static Node arith_node(StructuredLoop& plan, int a, int b, int out,
                       int variant) {
  Node n = call(plan, OP_INT_ARITH, {a, b}, out);
  plan.body.ops[n.op].variant = variant;
  return n;
}

static Node read_node(StructuredLoop& plan, int table, int64_t extent,
                      int selector, int out) {
  Node n = call(plan, OP_INDEX_DYNAMIC, {table, selector}, out);
  attach(plan, n.op, single_spec(extent));
  return n;
}

static Node flow_node(Node::Kind kind) {
  Node n;
  n.kind = kind;
  return n;
}

static RunResult memo_run(const std::shared_ptr<StructuredLoop>& plan,
                          const std::vector<int64_t>& data_lens,
                          const std::vector<std::vector<double>>& data,
                          bool memo, size_t extra_params = 0,
                          const std::vector<std::vector<double>>& changed = {},
                          bool shipped = false, bool tree = false,
                          bool frames = true) {
  std::vector<int64_t> param_lens = {1, 1};
  if (extra_params) param_lens.push_back(static_cast<int64_t>(extra_params));
  const Graph graph = outer(plan, param_lens, data_lens);
  if (frames) test_setenv("STANLI_STRUCTURED_FRAMES", "1");
  if (tree) test_setenv("STANLI_NO_STRUCTURED_REPLAY", "1");
  if (!shipped) {
    test_setenv("STANLI_DATA_LOOP_MEMO_MIN_WORK", "0");
    test_setenv("STANLI_DATA_LOOP_MEMO_MIN_RATIO", "0");
  }
  Executor executor = diagnosed_executor(graph);
  test_unsetenv("STANLI_STRUCTURED_FRAMES");
  test_unsetenv("STANLI_NO_STRUCTURED_REPLAY");
  const size_t first_data = param_lens.size();
  for (size_t i = 0; i < data.size(); ++i)
    std::copy(data[i].begin(), data[i].end(),
              executor.value_ptr(first_data + i));
  if (memo)
    test_unsetenv("STANLI_NO_DATA_LOOP_MEMO");
  else
    test_setenv("STANLI_NO_DATA_LOOP_MEMO", "1");
  RunResult result;
  for (double theta : {.25, -.5, .25, .75, -.25}) {
    if (result.evaluations.size() == 3 && !changed.empty())
      for (size_t i = 0; i < changed.size(); ++i)
        std::copy(changed[i].begin(), changed[i].end(),
                  executor.value_ptr(first_data + i));
    for (size_t k = 0; k < extra_params; ++k)
      executor.params_data()[2 + k] = .3 + .17 * static_cast<double>(k) * theta;
    stanli_test::StdoutCapture capture(stderr);
    try {
      result.evaluations.push_back(value_and_gradient(executor, theta));
    } catch (const std::exception& error) {
      result.error = error.what();
    }
    const auto diagnostics = capture.finish();
    if (result.diagnostics.empty()) result.diagnostics = diagnostics;
    if (!result.error.empty()) break;
  }
  test_unsetenv("STANLI_NO_DATA_LOOP_MEMO");
  test_unsetenv("STANLI_DATA_LOOP_MEMO_MIN_WORK");
  test_unsetenv("STANLI_DATA_LOOP_MEMO_MIN_RATIO");
  return result;
}

static bool same_runs(const RunResult& a, const RunResult& b) {
  if (a.error != b.error || a.evaluations.size() != b.evaluations.size())
    return false;
  for (size_t i = 0; i < a.evaluations.size(); ++i)
    if (a.evaluations[i].size() != b.evaluations[i].size() ||
        std::memcmp(a.evaluations[i].data(), b.evaluations[i].data(),
                    a.evaluations[i].size() * sizeof(double)) != 0)
      return false;
  return true;
}

static size_t memo_field(const RunResult& result, const char* name) {
  return reported_field(result.diagnostics, name);
}

// Compares memo on and off bitwise. A negative expectation skips that count.
static RunResult memo_check(const char* name,
                            const std::shared_ptr<StructuredLoop>& plan,
                            const std::vector<int64_t>& data_lens,
                            const std::vector<std::vector<double>>& data,
                            long hits, long misses = -1,
                            size_t extra_params = 0) {
  const RunResult on = memo_run(plan, data_lens, data, true, extra_params);
  const RunResult off = memo_run(plan, data_lens, data, false, extra_params);
  const std::string label = std::string("data loop memo ") + name;
  check(on.error == off.error, (label + " preserves the error").c_str());
  check(same_runs(on, off),
        (label + " is bitwise identical to memo off").c_str());
  const auto counts = [&]() {
    std::printf(
        "  candidates=%zu hits=%zu misses=%zu aborted=%zu skipped=%zu\n",
        memo_field(on, "memo_candidates="), memo_field(on, "memo_hits="),
        memo_field(on, "memo_misses="), memo_field(on, "memo_aborted="),
        memo_field(on, "memo_skipped="));
  };
  if (hits >= 0 && memo_field(on, "memo_hits=") != static_cast<size_t>(hits)) {
    counts();
    check(false, (label + " hit count").c_str());
  }
  if (misses >= 0 &&
      memo_field(on, "memo_misses=") != static_cast<size_t>(misses)) {
    counts();
    check(false, (label + " miss count").c_str());
  }
  if (off.error.empty())
    check(memo_field(off, "memo_hits=") == 0 &&
              memo_field(off, "memo_candidates=") == 0,
          (label + " is inert when disabled").c_str());
  return on;
}

struct ScanFixture {
  std::shared_ptr<StructuredLoop> plan;
  std::vector<int64_t> lens;
};

enum class ScanKey { Modulo, Trip, Flag, FlagAndRaw };

static ScanFixture scan_plan(ScanKey key_mode, bool flag_after = false,
                             bool exits = false) {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh(), trips = fresh(), rows = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int trip = fresh(), key = fresh(), row = fresh(), picked = fresh();
  const int same = fresh(), hot = fresh(), changed = fresh();
  const int gate = fresh(), shifted = fresh(), shifted_hot = fresh();
  const int skip = fresh(), stop = fresh();
  const int one = scalar(*plan, 1), zero = scalar(*plan, 0);
  const int three = scalar(*plan, 3), five = scalar(*plan, 5);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true},
                   {trips, 3, 0, false, true},
                   {rows, 4, 0, false, true}};
  std::vector<Node> head;
  if (key_mode == ScanKey::Modulo)
    head.push_back(arith_node(*plan, trip, three, key, 4));
  else
    head.push_back(arith_node(*plan, trip, zero, key, 0));
  std::vector<Node> body;
  body.push_back(read_node(*plan, tab, 6, row, picked));
  if (key_mode == ScanKey::Flag || key_mode == ScanKey::FlagAndRaw) {
    body.push_back(compare_node(*plan, trip, three, gate, 2));
    body.push_back(compare_node(*plan, picked, zero, same, 2));
  } else {
    body.push_back(compare_node(*plan, picked, key, same, 4));
  }
  if (exits) {
    body.push_back(compare_node(*plan, row, one, skip, 4));
    body.push_back(branch(skip, flow_node(Node::Continue), sequence({})));
    body.push_back(compare_node(*plan, row, five, stop, 4));
    body.push_back(branch(stop, flow_node(Node::Break), sequence({})));
  }
  std::vector<Node> then;
  then.push_back(call(*plan, OP_MUL, {theta, picked}, hot));
  then.push_back(target(hot));
  if (flag_after) then.push_back(alias(changed, one));
  if (key_mode == ScanKey::FlagAndRaw) {
    then.push_back(arith_node(*plan, trip, row, shifted, 0));
    then.push_back(call(*plan, OP_MUL, {theta, shifted}, shifted_hot));
    then.push_back(target(shifted_hot));
  }
  if (key_mode == ScanKey::Flag || key_mode == ScanKey::FlagAndRaw) {
    body.push_back(branch(gate,
                          branch(same, sequence(std::move(then)), sequence({})),
                          sequence({})));
  } else {
    body.push_back(branch(same, sequence(std::move(then)), sequence({})));
  }
  head.push_back(counted(one, rows, row, sequence(std::move(body))));
  if (flag_after) {
    head.insert(head.begin(), alias(changed, zero));
    head.push_back(branch(changed, target(theta), target(beta)));
  }
  plan->root = counted(one, trips, trip, sequence(std::move(head)));
  plan->has_target = true;
  plan->prepare();
  return {plan, {6, 1, 1}};
}

static void data_loop_memo_basic_tests() {
  const std::vector<double> table = {0, 1, 0, 1, 1, 0};
  {
    const auto f = scan_plan(ScanKey::Modulo);
    memo_check("repeated keys", f.plan, f.lens, {table, {6}, {6}}, 3, 3);
  }
  {
    const auto f = scan_plan(ScanKey::Trip);
    memo_check("outer-varying control", f.plan, f.lens,
               {{1, 2, 3, 1, 2, 3}, {6}, {6}}, 0, 6);
  }
  {
    const auto f = scan_plan(ScanKey::Trip);
    memo_check("keys that never repeat stop being traced", f.plan, f.lens,
               {{1, 2, 3, 1, 2, 3}, {40}, {6}}, 0, 32);
  }
  {
    const auto f = scan_plan(ScanKey::Modulo, true);
    memo_check("loop-written local read after the loop", f.plan, f.lens,
               {table, {6}, {6}}, 3, 3);
  }
  {
    const auto f = scan_plan(ScanKey::Modulo, false, true);
    memo_check("break and continue", f.plan, f.lens, {table, {6}, {6}}, 3, 3);
  }
  {
    const auto f = scan_plan(ScanKey::Flag);
    memo_check("invariant comparison keys on its result", f.plan, f.lens,
               {table, {6}, {6}}, 4, 2);
  }
  {
    const auto f = scan_plan(ScanKey::FlagAndRaw);
    memo_check("raw and invariant read of one outer value", f.plan, f.lens,
               {table, {6}, {6}}, 0, 6);
  }
}

static ScanFixture nested_memo_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh(), trips = fresh(), rows = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int inner_tab = plan->body.add_slot(3, false);
  const int trip = fresh(), key = fresh(), row = fresh(), picked = fresh();
  const int count = fresh(), next_count = fresh(), q = fresh(), qv = fresh();
  const int match = fresh(), counter = fresh(), next_counter = fresh();
  const int running = fresh(), positive = fresh(), hot = fresh();
  const int one = scalar(*plan, 1), zero = scalar(*plan, 0);
  const int two = scalar(*plan, 2), three = scalar(*plan, 3);
  plan->imports = {{theta, 0, 0, true, false}, {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true},   {trips, 3, 0, false, true},
                   {rows, 4, 0, false, true},  {inner_tab, 5, 0, false, true}};
  Node inner = counted(
      one, three, q,
      sequence({read_node(*plan, inner_tab, 3, q, qv),
                compare_node(*plan, qv, key, match, 4),
                branch(match,
                       sequence({arith_node(*plan, count, one, next_count, 0),
                                 alias(count, next_count)}),
                       sequence({}))}));
  Node spin = while_loop(
      running, sequence({compare_node(*plan, counter, two, running, 0)}),
      sequence({arith_node(*plan, counter, one, next_counter, 0),
                alias(counter, next_counter)}));
  Node scan = counted(
      one, rows, row,
      sequence({read_node(*plan, tab, 6, row, picked), alias(count, zero),
                std::move(inner), alias(counter, zero), std::move(spin),
                compare_node(*plan, count, zero, positive, 2),
                branch(positive,
                       sequence({call(*plan, OP_MUL, {theta, count}, hot),
                                 target(hot)}),
                       sequence({}))}));
  plan->root = counted(
      one, trips, trip,
      sequence({arith_node(*plan, trip, three, key, 4), std::move(scan)}));
  plan->has_target = true;
  plan->prepare();
  return {plan, {6, 1, 1, 3}};
}

static ScanFixture limit_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh(), trips = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int limits = plan->body.add_slot(6, false);
  const int trip = fresh(), limit = fresh(), row = fresh(), picked = fresh();
  const int hot = fresh();
  const int one = scalar(*plan, 1);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true},
                   {trips, 3, 0, false, true},
                   {limits, 4, 0, false, true}};
  Node scan = counted(
      one, limit, row,
      sequence({read_node(*plan, tab, 6, row, picked),
                call(*plan, OP_MUL, {theta, picked}, hot), target(hot)}));
  plan->root = counted(
      one, trips, trip,
      sequence({read_node(*plan, limits, 6, trip, limit), std::move(scan)}));
  plan->has_target = true;
  plan->prepare();
  return {plan, {6, 1, 6}};
}

static Node matrix_read(StructuredLoop& plan, int table, int64_t rows,
                        int64_t columns, int row, int column, int out) {
  Node n = call(plan, OP_INDEX_DYNAMIC, {table, row, column}, out);
  auto spec = std::make_shared<DynamicIndexSpec>();
  spec->selected_size = 1;
  spec->input_count = 3;
  spec->axes.push_back({DynamicIndexSpec::Axis::Single, rows, columns, 1, 0});
  spec->axes.push_back({DynamicIndexSpec::Axis::Single, columns, 1, 1, 0});
  spec->axes[0].selector_input = 1;
  spec->axes[1].selector_input = 2;
  attach(plan, n.op, spec);
  return n;
}

static Node cell_write(StructuredLoop& plan, int base, int r, int c, int value,
                       int out, int64_t rows, int64_t columns) {
  Node n = call(plan, OP_SET_INDEX_DYNAMIC, {base, r, c, value}, out);
  auto spec = std::make_shared<DynamicIndexSpec>();
  spec->selected_size = 1;
  spec->input_count = 4;
  spec->rhs_input = 3;
  spec->axes.push_back({DynamicIndexSpec::Axis::Single, rows, columns, 1, 0});
  spec->axes.push_back({DynamicIndexSpec::Axis::Single, columns, 1, 1, 0});
  spec->axes[0].selector_input = 1;
  spec->axes[1].selector_input = 2;
  attach(plan, n.op, spec);
  return n;
}

static ScanFixture matrix_step_plan() {
  constexpr int rows_count = 6, matrix_rows = 3, matrix_cols = 2;
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int row_table = plan->body.add_slot(rows_count, false);
  const int col_table = plan->body.add_slot(rows_count, false);
  const int kind_table = plan->body.add_slot(rows_count, false);
  const int matrix = plan->body.add_slot(matrix_rows * matrix_cols, false);
  const int updated = plan->body.add_slot(matrix_rows * matrix_cols, false);
  const int trip = fresh(), key = fresh(), row = fresh(), r = fresh();
  const int c = fresh(), kind = fresh(), same = fresh(), value = fresh();
  const int cell = fresh(), cells = fresh();
  const int one = scalar(*plan, 1), three = scalar(*plan, 3);
  const int six = scalar(*plan, matrix_rows * matrix_cols);
  const int trips = scalar(*plan, 6), rows = scalar(*plan, rows_count);
  plan->fills.push_back({matrix, std::vector<double>(6, 0.0)});
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {row_table, 2, 0, false, true},
                   {col_table, 3, 0, false, true},
                   {kind_table, 4, 0, false, true}};
  Node write =
      cell_write(*plan, matrix, r, c, value, updated, matrix_rows, matrix_cols);
  Node scan = counted(
      one, rows, row,
      sequence(
          {read_node(*plan, kind_table, rows_count, row, kind),
           compare_node(*plan, kind, key, same, 4),
           branch(same,
                  sequence({read_node(*plan, row_table, rows_count, row, r),
                            read_node(*plan, col_table, rows_count, row, c),
                            call(*plan, OP_MUL, {theta, kind}, value),
                            std::move(write), alias(matrix, updated)}),
                  sequence({}))}));
  Node sum = counted(
      one, six, cells,
      sequence(
          {read_node(*plan, matrix, matrix_rows * matrix_cols, cells, cell),
           target(cell)}));
  plan->root = counted(
      one, trips, trip,
      sequence({arith_node(*plan, trip, three, key, 4), std::move(scan)}));
  Node whole = sequence({std::move(plan->root), std::move(sum)});
  plan->root = std::move(whole);
  plan->has_target = true;
  plan->prepare();
  return {plan, {rows_count, rows_count, rows_count}};
}

static void data_loop_memo_retry_tests() {
  const auto f = limit_plan();
  std::vector<double> results[2];
  for (int memo = 0; memo < 2; ++memo) {
    const Graph graph = outer(f.plan, {1, 1}, f.lens);
    test_setenv("STANLI_STRUCTURED_FRAMES", "1");
    test_setenv("STANLI_DATA_LOOP_MEMO_MIN_WORK", "0");
    test_setenv("STANLI_DATA_LOOP_MEMO_MIN_RATIO", "0");
    Executor executor(graph);
    test_unsetenv("STANLI_STRUCTURED_FRAMES");
    if (memo)
      test_unsetenv("STANLI_NO_DATA_LOOP_MEMO");
    else
      test_setenv("STANLI_NO_DATA_LOOP_MEMO", "1");
    const double table[] = {1, 2, 3, 4, 5, 6};
    std::copy_n(table, 6, executor.value_ptr(2));
    executor.value_ptr(3)[0] = 6;
    for (int attempt = 0; attempt < 3; ++attempt) {
      const double bad[] = {3, 3, 3, 3, 7, 3}, good[] = {3, 3, 3, 3, 3, 3};
      std::copy_n(attempt == 1 ? good : bad, 6, executor.value_ptr(4));
      bool threw = false;
      try {
        const auto value = evaluate(executor, .25 * (attempt + 1), .5);
        results[memo].push_back(value.value);
        results[memo].push_back(value.gradient[0]);
      } catch (const std::out_of_range&) {
        threw = true;
        results[memo].push_back(-1);
      }
      check(threw == (attempt != 1),
            "data loop memo recording retries after a failed recording");
    }
    test_unsetenv("STANLI_NO_DATA_LOOP_MEMO");
    test_unsetenv("STANLI_DATA_LOOP_MEMO_MIN_WORK");
    test_unsetenv("STANLI_DATA_LOOP_MEMO_MIN_RATIO");
  }
  check(results[0].size() == results[1].size() &&
            std::memcmp(results[0].data(), results[1].data(),
                        results[0].size() * sizeof(double)) == 0,
        "data loop memo failed recordings leave no stale state");
}

static std::vector<double> memo_call_log;
static void memo_logged_mul(KernelCtx& context) {
  memo_call_log.push_back(context.in[0].data[0]);
  memo_call_log.push_back(context.in[1].data[0]);
  find_kernel(OP_MUL)->forward(context);
}

static void data_loop_memo_order_tests() {
  auto f = scan_plan(ScanKey::Modulo);
  int mul_op = -1;
  for (size_t i = 0; i < f.plan->body.ops.size(); ++i)
    if (f.plan->body.ops[i].opcode == OP_MUL) mul_op = static_cast<int>(i);
  check(set_forward(f.plan->root, mul_op, memo_logged_mul),
        "data loop memo order fixture installs its callback");
  std::vector<double> logs[2];
  for (int memo = 0; memo < 2; ++memo) {
    memo_call_log.clear();
    const auto result =
        memo_run(f.plan, f.lens, {{0, 1, 0, 1, 1, 0}, {6}, {6}}, memo != 0);
    logs[memo] = memo_call_log;
    check(memo == 0 || memo_field(result, "memo_hits=") == 3,
          "data loop memo order fixture still memoizes its loop");
  }
  check(!logs[0].empty() && logs[0] == logs[1],
        "data loop memo preserves the order and operands of effectful steps");
}

static void data_loop_memo_structure_tests() {
  {
    const auto f = nested_memo_plan();
    memo_check("nested for and while loops", f.plan, f.lens,
               {{0, 1, 2, 1, 1, 0}, {6}, {6}, {0, 1, 1}}, 3, 3);
  }
  {
    const auto f = limit_plan();
    const std::vector<double> table = {1, 2, 3, 4, 5, 6};
    memo_check("repeated bounds", f.plan, f.lens,
               {table, {6}, {3, 3, 3, 3, 3, 3}}, 5, 1);
    memo_check("bounds that vary with the outer iteration", f.plan, f.lens,
               {table, {6}, {1, 2, 3, 4, 5, 6}}, 0, 6);
    memo_check("index failure on the first outer iteration", f.plan, f.lens,
               {table, {6}, {7, 6, 6, 6, 6, 6}}, -1);
    memo_check("index failure on a later outer iteration", f.plan, f.lens,
               {table, {6}, {6, 6, 6, 6, 7, 6}}, -1);
    memo_check("index failure after repeated keys", f.plan, f.lens,
               {table, {6}, {3, 3, 3, 3, 7, 3}}, -1);
  }
  {
    const auto f = matrix_step_plan();
    memo_check(
        "updates whose data operands change with the row", f.plan, f.lens,
        {{1, 2, 3, 1, 2, 3}, {1, 2, 1, 2, 1, 2}, {0, 1, 2, 0, 1, 2}}, 3, 3);
  }
}

// A scan over a setup table in the shape of a generated model: a per-row
// boolean chain built from folded kernels and aliases, a population/individual
// test on the outer subject, a counting loop, and parameter-dependent matrix
// updates addressed by table columns.
static ScanFixture setup_scan_plan() {
  constexpr int setup_rows = 8, setup_columns = 5, out_rows = 3, out_cols = 2;
  constexpr int pars = 3, trips_count = 6;
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int tf = plan->body.add_slot(pars, false);
  const int setup = plan->body.add_slot(setup_rows * setup_columns, false);
  const int subjects = plan->body.add_slot(trips_count, false);
  const int base = plan->body.add_slot(out_rows * out_cols, false);
  const int matrix = plan->body.add_slot(out_rows * out_cols, false);
  const int updated = plan->body.add_slot(out_rows * out_cols, false);
  const int trip = fresh(), si = fresh(), row = fresh(), id = fresh();
  const int wanted = fresh(), population = fresh(), varied = fresh();
  const int allowed = fresh(), go = fresh(), changed = fresh();
  const int dest_row = fresh(), dest_col = fresh(), par = fresh();
  const int value = fresh(), cell = fresh(), cells = fresh(), flag = fresh();
  const int counter = fresh(), next_counter = fresh();
  const int running = fresh(), seen = fresh();
  const int one = scalar(*plan, 1), zero = scalar(*plan, 0);
  const int two = scalar(*plan, 2), three = scalar(*plan, 3);
  const int four = scalar(*plan, 4), five = scalar(*plan, 5);
  const int rows_literal = scalar(*plan, setup_rows);
  const int trips = scalar(*plan, trips_count);
  const int matrix_cells = scalar(*plan, out_rows * out_cols);
  const int wanted_id = scalar(*plan, 2);
  plan->fills.push_back({base, std::vector<double>(out_rows * out_cols, 0.0)});
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tf, 2, 0, true, false},
                   {setup, 3, 0, false, true},
                   {subjects, 4, 0, false, true}};
  const auto column = [&](int col, int out) {
    return matrix_read(*plan, setup, setup_rows, setup_columns, row,
                       col == 1   ? one
                       : col == 2 ? two
                       : col == 3 ? three
                       : col == 4 ? four
                                  : five,
                       out);
  };
  Node pick_par = call(*plan, OP_INDEX_DYNAMIC, {tf, par}, value);
  attach(*plan, pick_par.op, single_spec(pars));
  Node individual =
      sequence({column(5, varied), compare_node(*plan, varied, zero, flag, 2),
                alias(allowed, flag)});
  Node update =
      sequence({alias(changed, one), column(4, par), column(2, dest_row),
                column(3, dest_col), std::move(pick_par),
                cell_write(*plan, matrix, dest_row, dest_col, value, updated,
                           out_rows, out_cols),
                alias(matrix, updated)});
  Node scan = counted(
      one, rows_literal, row,
      sequence({column(1, id), compare_node(*plan, id, wanted_id, wanted, 4),
                branch(wanted,
                       sequence({compare_node(*plan, si, zero, population, 4),
                                 branch(population, alias(allowed, one),
                                        std::move(individual)),
                                 alias(counter, zero),
                                 while_loop(
                                     running,
                                     sequence({compare_node(*plan, counter, two,
                                                            running, 0)}),
                                     sequence({arith_node(*plan, counter, one,
                                                          next_counter, 0),
                                               alias(counter, next_counter)})),
                                 compare_node(*plan, counter, two, seen, 4),
                                 arith_node(*plan, allowed, seen, go, 2),
                                 branch(go, std::move(update), sequence({}))}),
                       sequence({}))}));
  Node reduce = counted(
      one, matrix_cells, cells,
      sequence({read_node(*plan, matrix, out_rows * out_cols, cells, cell),
                target(cell)}));
  plan->root = counted(
      one, trips, trip,
      sequence({read_node(*plan, subjects, trips_count, trip, si),
                alias(changed, zero), alias(matrix, base), std::move(scan),
                branch(changed, std::move(reduce), sequence({}))}));
  plan->has_target = true;
  plan->prepare();
  return {plan, {setup_rows * setup_columns, trips_count}};
}

static void data_loop_memo_setup_scan_tests() {
  const std::vector<double> setup = {2, 1, 1, 1, 1, 1, 1, 2, 2, 0, 2, 2, 1, 3,
                                     1, 2, 3, 2, 2, 0, 3, 1, 1, 1, 1, 2, 2, 2,
                                     1, 1, 2, 3, 1, 3, 0, 1, 2, 2, 2, 1};
  const auto f = setup_scan_plan();
  memo_check("setup-table scan with a population test", f.plan, f.lens,
             {setup, {0, 5, 7, 0, 9, 3}}, 9, 3, 3);
  memo_check("setup-table scan with all-population subjects", f.plan, f.lens,
             {setup, {0, 0, 0, 0, 0, 0}}, 10, 2, 3);
}

struct FuzzRandom {
  uint64_t state;
  uint32_t next() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(state >> 33);
  }
  int below(int n) {
    return static_cast<int>(next() % static_cast<uint32_t>(n));
  }
  bool chance(int percent) { return below(100) < percent; }
};

struct FuzzPlan {
  std::shared_ptr<StructuredLoop> plan;
  FuzzRandom random;
  std::vector<int> pool, variables;
  int theta = 0, beta = 0, table = 0, vector = 0, vector_next = 0;
  int store = 0, store_next = 0, base = 0;
  int zero = 0, one = 0, six = 0;
  std::vector<int> hots, carried;
  std::vector<int> literals;
  std::vector<int> copies;
  bool carry = false;
  bool aliasing = false;
  bool inplace_reads = false;
  int loop_depth = 0;

  int fresh() { return plan->body.add_slot(1, false); }
  int pick() { return pool[static_cast<size_t>(random.below(pool.size()))]; }
  int literal() {
    return literals[static_cast<size_t>(random.below(literals.size()))];
  }
  int operand() { return random.chance(25) ? literal() : pick(); }

  int safe_index(std::vector<Node>& out, int source, int extent_literal) {
    const int a = fresh(), b = fresh(), c = fresh(), d = fresh();
    out.push_back(arith_node(*plan, source, extent_literal, a, 4));
    out.push_back(arith_node(*plan, a, extent_literal, b, 0));
    out.push_back(arith_node(*plan, b, extent_literal, c, 4));
    out.push_back(arith_node(*plan, c, one, d, 0));
    return d;
  }

  int condition(std::vector<Node>& out) {
    const int slot = fresh();
    out.push_back(
        compare_node(*plan, operand(), operand(), slot, random.below(6)));
    return slot;
  }

  void data_statement(std::vector<Node>& out) {
    int slot;
    if (carry && !carried.empty() && random.chance(30)) {
      slot = carried.back();
      carried.pop_back();
    } else {
      slot = fresh();
    }
    switch (random.below(5)) {
      case 0:
        out.push_back(
            compare_node(*plan, operand(), operand(), slot, random.below(6)));
        break;
      case 1:
        out.push_back(
            arith_node(*plan, pick(), operand(), slot, random.below(2)));
        break;
      case 2:
        out.push_back(arith_node(*plan, pick(),
                                 literals[static_cast<size_t>(random.below(3))],
                                 slot, 4));
        break;
      case 3: {
        const int index = safe_index(out, pick(), six);
        out.push_back(read_node(*plan, table, 6, index, slot));
        break;
      }
      default:
        out.push_back(arith_node(*plan, pick(), literals[0], slot, 2));
        break;
    }
    pool.push_back(slot);
  }

  void store_statement(std::vector<Node>& out) {
    const int index = safe_index(out, pick(), six);
    Node write = call(*plan, OP_SET_INDEX_DYNAMIC, {store, index, operand()},
                      store_next);
    attach(*plan, write.op, single_spec(6));
    out.push_back(std::move(write));
    out.push_back(alias(store, store_next));
    store_next = plan->body.add_slot(6, false);
    const int read_index = safe_index(out, pick(), six);
    const int slot = fresh();
    out.push_back(read_node(*plan, store, 6, read_index, slot));
    pool.push_back(slot);
  }

  void step_statement(std::vector<Node>& out) {
    const int hot = fresh();
    hots.push_back(hot);
    out.push_back(
        call(*plan, OP_MUL, {random.chance(70) ? theta : beta, pick()}, hot));
    if (random.chance(3)) pool.push_back(hot);
    if (random.chance(50)) {
      out.push_back(target(hot));
      return;
    }
    const int index = safe_index(out, pick(), six);
    Node write =
        call(*plan, OP_SET_INDEX_DYNAMIC, {vector, index, hot}, vector_next);
    attach(*plan, write.op, single_spec(6));
    out.push_back(std::move(write));
    out.push_back(alias(vector, vector_next));
    vector_next = plan->body.add_slot(6, false);
  }

  Node block(int depth) {
    std::vector<Node> out;
    const int count = 1 + random.below(4);
    for (int i = 0; i < count; ++i) statement(out, depth);
    return sequence(std::move(out));
  }

  void carry_statement(std::vector<Node>& out) {
    const int slot = fresh(), hot = fresh();
    out.push_back(
        call(*plan, OP_MUL, {random.chance(70) ? theta : beta, slot}, hot));
    out.push_back(target(hot));
    std::vector<Node> write;
    switch (random.below(3)) {
      case 0:
        write.push_back(arith_node(*plan, pick(), operand(), slot, 0));
        break;
      case 1: {
        const int index = safe_index(write, pick(), six);
        write.push_back(read_node(*plan, table, 6, index, slot));
        break;
      }
      default:
        write.push_back(
            compare_node(*plan, operand(), operand(), slot, random.below(6)));
        break;
    }
    if (random.chance(40)) {
      const int cond = condition(out);
      out.push_back(branch(cond, sequence(std::move(write)), sequence({})));
    } else {
      for (auto& node : write) out.push_back(std::move(node));
    }
    pool.push_back(slot);
  }

  void alias_write_statement(std::vector<Node>& out) {
    const bool use_store = random.chance(50);
    const int source = use_store ? store : vector;
    int& next = use_store ? store_next : vector_next;
    const int write_index = safe_index(out, pick(), six);
    Node write = call(
        *plan, OP_SET_INDEX_DYNAMIC,
        {source, write_index, random.chance(50) ? pool[1] : operand()}, next);
    attach(*plan, write.op, single_spec(6));
    out.push_back(std::move(write));
    out.push_back(alias(source, next));
    next = plan->body.add_slot(6, false);
    const int hot = plan->body.add_slot(6, false), dot = fresh();
    out.push_back(
        call(*plan, OP_MUL, {random.chance(70) ? theta : beta, source}, hot));
    out.push_back(call(*plan, OP_DOT, {hot, source}, dot));
    out.push_back(target(dot));
    const int copy = copies[static_cast<size_t>(random.below(copies.size()))];
    if (random.chance(70)) {
      const int iterator = fresh(), cond = fresh();
      std::vector<Node> inside;
      inside.push_back(
          compare_node(*plan, iterator, literal(), cond, random.below(6)));
      inside.push_back(
          branch(cond, sequence({alias(copy, source)}), sequence({})));
      out.push_back(counted(one, six, iterator, sequence(std::move(inside))));
    } else {
      out.push_back(alias(copy, source));
    }
    const int index = safe_index(out, pick(), six);
    const int slot = fresh();
    out.push_back(read_node(*plan, copy, 6, index, slot));
    pool.push_back(slot);
  }

  void inplace_read_statement(std::vector<Node>& out) {
    const bool use_store = random.chance(50);
    const int source = use_store ? store : vector;
    int& next = use_store ? store_next : vector_next;
    const int hot = plan->body.add_slot(6, false), dot = fresh();
    out.push_back(
        call(*plan, OP_MUL, {random.chance(70) ? theta : beta, source}, hot));
    out.push_back(call(*plan, OP_DOT, {hot, source}, dot));
    out.push_back(target(dot));
    const int write_index = safe_index(out, pick(), six);
    const int value = random.chance(30) && !hots.empty()
                          ? hots[static_cast<size_t>(random.below(hots.size()))]
                          : operand();
    Node write =
        call(*plan, OP_SET_INDEX_DYNAMIC, {source, write_index, value}, next);
    attach(*plan, write.op, single_spec(6));
    out.push_back(std::move(write));
    out.push_back(alias(source, next));
    next = plan->body.add_slot(6, false);
  }

  void statement(std::vector<Node>& out, int depth) {
    if (carry && random.chance(15)) {
      carry_statement(out);
      return;
    }
    if (inplace_reads && random.chance(30)) {
      inplace_read_statement(out);
      return;
    }
    if (aliasing && random.chance(20)) {
      alias_write_statement(out);
      return;
    }
    const int kind = random.below(depth >= 3 ? 5 : 11);
    switch (kind) {
      case 0:
      case 1:
      case 2:
        data_statement(out);
        break;
      case 3:
        if (random.chance(15)) {
          out.push_back(alias(random.chance(50) ? store : vector, base));
        } else if (!variables.empty()) {
          const int variable =
              variables[static_cast<size_t>(random.below(variables.size()))];
          out.push_back(alias(variable, operand()));
          pool.push_back(variable);
        } else {
          data_statement(out);
        }
        break;
      case 4:
        if (random.chance(25)) {
          store_statement(out);
        } else if (random.chance(20) && !hots.empty()) {
          if (!variables.empty()) {
            const int variable =
                variables[static_cast<size_t>(random.below(variables.size()))];
            out.push_back(
                alias(variable,
                      hots[static_cast<size_t>(random.below(hots.size()))]));
          }
        } else if (random.chance(15)) {
          out.push_back(target(pick()));
        } else {
          step_statement(out);
        }
        break;
      case 5:
      case 6: {
        const int cond = condition(out);
        out.push_back(
            branch(cond, block(depth + 1),
                   random.chance(50) ? block(depth + 1) : sequence({})));
        break;
      }
      case 7:
      case 8: {
        const int bound = fresh(), iterator = fresh();
        out.push_back(arith_node(*plan, pick(), literals[0], bound, 4));
        const int saved = static_cast<int>(pool.size());
        pool.push_back(iterator);
        ++loop_depth;
        Node body = block(depth + 1);
        --loop_depth;
        out.push_back(counted(one, bound, iterator, std::move(body)));
        pool.resize(static_cast<size_t>(saved));
        pool.push_back(bound);
        break;
      }
      case 9: {
        const int counter = fresh(), next = fresh(), running = fresh();
        out.push_back(alias(counter, zero));
        ++loop_depth;
        std::vector<Node> inside;
        inside.push_back(arith_node(*plan, counter, one, next, 0));
        inside.push_back(alias(counter, next));
        inside.push_back(block(depth + 1));
        --loop_depth;
        out.push_back(while_loop(
            running,
            sequence({compare_node(*plan, counter, literals[1], running, 0)}),
            sequence(std::move(inside))));
        break;
      }
      default: {
        if (!loop_depth) {
          data_statement(out);
          break;
        }
        const int cond = condition(out);
        out.push_back(branch(
            cond, flow_node(random.chance(50) ? Node::Break : Node::Continue),
            sequence({})));
        break;
      }
    }
  }
};

static std::optional<ScanFixture> fuzz_plan(uint64_t seed, bool carry,
                                            bool aliasing = false,
                                            bool inplace_reads = false) {
  FuzzPlan f;
  f.carry = carry;
  f.aliasing = aliasing;
  f.inplace_reads = inplace_reads;
  f.random.state = seed * 2654435761ULL + 12345;
  f.plan = std::make_shared<StructuredLoop>();
  auto& plan = *f.plan;
  f.theta = f.fresh();
  f.beta = f.fresh();
  f.table = plan.body.add_slot(6, false);
  f.vector = plan.body.add_slot(6, false);
  f.vector_next = plan.body.add_slot(6, false);
  const int base = plan.body.add_slot(6, false);
  f.base = base;
  f.store = plan.body.add_slot(6, false);
  f.store_next = plan.body.add_slot(6, false);
  f.zero = scalar(plan, 0);
  f.one = scalar(plan, 1);
  f.six = scalar(plan, 6);
  f.literals = {f.six, scalar(plan, 3), scalar(plan, 2),
                f.one, f.zero,          scalar(plan, 5)};
  for (int i = 0; i < 4; ++i) f.variables.push_back(f.fresh());
  plan.fills.push_back({base, std::vector<double>(6, 0.0)});
  plan.imports = {{f.theta, 0, 0, true, false},
                  {f.beta, 1, 0, true, false},
                  {f.table, 2, 0, false, true}};
  const int trip = f.fresh(), key = f.fresh(), aux = f.fresh();
  f.pool = {trip, key, aux, f.one, f.zero};
  if (carry) {
    for (int v : f.variables) f.pool.push_back(v);
    for (int i = 0; i < 4; ++i) {
      f.carried.push_back(f.fresh());
      f.pool.push_back(f.carried.back());
    }
  }
  std::vector<Node> head;
  head.push_back(alias(f.vector, base));
  head.push_back(alias(f.store, base));
  if (aliasing)
    for (int i = 0; i < 2; ++i) {
      f.copies.push_back(plan.body.add_slot(6, false));
      head.push_back(alias(f.copies.back(), base));
    }
  head.push_back(arith_node(plan, trip, f.literals[1], key, 4));
  {
    const int index = f.safe_index(head, trip, f.six);
    head.push_back(read_node(plan, f.table, 6, index, aux));
  }
  const int count = 2 + f.random.below(4);
  for (int i = 0; i < count; ++i) f.statement(head, 0);
  const int cells = f.fresh(), cell = f.fresh();
  head.push_back(counted(
      f.one, f.six, cells,
      sequence({read_node(plan, f.vector, 6, cells, cell), target(cell)})));
  for (int copy : f.copies) {
    const int hot = plan.body.add_slot(6, false), dot = f.fresh();
    head.push_back(call(plan, OP_MUL, {f.theta, copy}, hot));
    head.push_back(call(plan, OP_DOT, {hot, copy}, dot));
    head.push_back(target(dot));
  }
  const int trips = scalar(plan, 6);
  if (seed % 3 == 0) {
    const int counter = f.fresh(), next = f.fresh(), running = f.fresh();
    head.insert(head.begin(), alias(trip, counter));
    head.push_back(arith_node(plan, counter, f.one, next, 0));
    head.push_back(alias(counter, next));
    plan.root = sequence(
        {alias(counter, f.zero),
         while_loop(running,
                    sequence({compare_node(plan, counter, trips, running, 0)}),
                    sequence(std::move(head)))});
  } else {
    plan.root = counted(f.one, trips, trip, sequence(std::move(head)));
  }
  if (carry) {
    std::vector<Node> init;
    for (int v : f.variables) init.push_back(alias(v, f.zero));
    init.push_back(std::move(plan.root));
    plan.root = sequence(std::move(init));
  }
  plan.has_target = true;
  try {
    plan.prepare();
  } catch (const std::exception&) {
    return std::nullopt;
  }
  return ScanFixture{f.plan, {6}};
}

static ScanFixture carried_read_plan(bool kernel_write) {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int trip = fresh(), j = fresh(), last = fresh(), hot = fresh(),
            picked = fresh();
  const int one = scalar(*plan, 1), zero = scalar(*plan, 0),
            six = scalar(*plan, 6), trips = scalar(*plan, 4);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true}};
  std::vector<Node> inner;
  inner.push_back(call(*plan, OP_MUL, {theta, last}, hot));
  inner.push_back(target(hot));
  if (kernel_write) {
    inner.push_back(read_node(*plan, tab, 6, j, picked));
    inner.push_back(arith_node(*plan, picked, zero, last, 0));
  } else {
    inner.push_back(read_node(*plan, tab, 6, j, last));
  }
  plan->root = sequence(
      {alias(last, zero),
       counted(one, trips, trip,
               sequence({counted(one, six, j, sequence(std::move(inner)))}))});
  plan->has_target = true;
  plan->prepare();
  return {plan, {6}};
}

static ScanFixture carried_fill_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int trip = fresh(), j = fresh(), hot = fresh();
  const int last = scalar(*plan, 0);
  const int one = scalar(*plan, 1), six = scalar(*plan, 6),
            trips = scalar(*plan, 4);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true}};
  plan->root = counted(
      one, trips, trip,
      sequence({counted(
          one, six, j,
          sequence({call(*plan, OP_MUL, {theta, last}, hot), target(hot),
                    read_node(*plan, tab, 6, j, last)}))}));
  plan->has_target = true;
  plan->prepare();
  return {plan, {6}};
}

static ScanFixture carried_keyed_write_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int trip = fresh(), key = fresh(), j = fresh(), last = fresh(),
            hot = fresh(), picked = fresh(), even = fresh();
  const int one = scalar(*plan, 1), zero = scalar(*plan, 0),
            two = scalar(*plan, 2), six = scalar(*plan, 6),
            trips = scalar(*plan, 6);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true}};
  Node inner = counted(
      one, six, j,
      sequence({call(*plan, OP_MUL, {theta, last}, hot), target(hot),
                compare_node(*plan, key, zero, even, 4),
                branch(even,
                       sequence({read_node(*plan, tab, 6, j, picked),
                                 arith_node(*plan, picked, zero, last, 0)}),
                       sequence({}))}));
  plan->root = sequence({alias(last, zero),
                         counted(one, trips, trip,
                                 sequence({arith_node(*plan, trip, two, key, 4),
                                           std::move(inner)}))});
  plan->has_target = true;
  plan->prepare();
  return {plan, {6}};
}

static ScanFixture lag_scan_plan(int rows_count) {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int tab = plan->body.add_slot(rows_count, false);
  const int trip = fresh(), row = fresh(), picked = fresh(), match = fresh(),
            hot = fresh(), prev = fresh();
  const int one = scalar(*plan, 1), zero = scalar(*plan, 0),
            seven = scalar(*plan, 7), rows = scalar(*plan, rows_count),
            trips = scalar(*plan, 4);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true}};
  Node scan = counted(
      one, rows, row,
      sequence({read_node(*plan, tab, rows_count, row, picked),
                compare_node(*plan, picked, seven, match, 4),
                branch(match,
                       sequence({call(*plan, OP_MUL, {theta, prev}, hot),
                                 target(hot)}),
                       sequence({})),
                arith_node(*plan, picked, zero, prev, 0)}));
  plan->root =
      sequence({alias(prev, zero),
                counted(one, trips, trip, sequence({std::move(scan)}))});
  plan->has_target = true;
  plan->prepare();
  return {plan, {rows_count}};
}

static ScanFixture alias_of_index_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int trip = fresh(), j = fresh(), v = fresh(), z = fresh(),
            hot = fresh(), is3 = fresh();
  const int one = scalar(*plan, 1), zero = scalar(*plan, 0),
            three = scalar(*plan, 3), six = scalar(*plan, 6),
            trips = scalar(*plan, 4);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true}};
  Node inner =
      counted(one, six, j,
              sequence({read_node(*plan, tab, 6, j, v),
                        compare_node(*plan, j, three, is3, 4),
                        branch(is3, alias(z, v), sequence({})),
                        call(*plan, OP_MUL, {theta, z}, hot), target(hot)}));
  plan->root =
      counted(one, trips, trip, sequence({alias(z, zero), std::move(inner)}));
  plan->has_target = true;
  plan->prepare();
  return {plan, {6}};
}

static ScanFixture target_of_data_plan(bool with_parameter) {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int trip = fresh(), j = fresh(), v = fresh(), hot = fresh(),
            is2 = fresh();
  const int one = scalar(*plan, 1), two = scalar(*plan, 2),
            six = scalar(*plan, 6), trips = scalar(*plan, 4);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true}};
  std::vector<Node> then;
  then.push_back(target(v));
  if (with_parameter) {
    then.push_back(call(*plan, OP_MUL, {theta, v}, hot));
    then.push_back(target(hot));
  }
  Node inner =
      counted(one, six, j,
              sequence({read_node(*plan, tab, 6, j, v),
                        compare_node(*plan, j, two, is2, 4),
                        branch(is2, sequence(std::move(then)), sequence({}))}));
  plan->root = counted(one, trips, trip, sequence({std::move(inner)}));
  plan->has_target = true;
  plan->prepare();
  return {plan, {6}};
}

static ScanFixture wide_rows_plan(int rows_count, int columns,
                                  int trips_count) {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int matrix = plan->body.add_slot(int64_t{rows_count} * columns, false);
  const int trip = fresh(), row = fresh(), shifted = fresh(), hot = fresh(),
            product = fresh();
  const int row_values = plan->body.add_slot(columns, false);
  const int weights = plan->body.add_slot(columns, false);
  const int one = scalar(*plan, 1), rows = scalar(*plan, rows_count),
            trips = scalar(*plan, trips_count);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {weights, 2, 0, true, false},
                   {matrix, 3, 0, false, true}};
  Node read = call(*plan, OP_INDEX_DYNAMIC, {matrix, row}, row_values);
  auto spec = std::make_shared<DynamicIndexSpec>();
  spec->selected_size = columns;
  spec->axes.push_back(
      {DynamicIndexSpec::Axis::Single, rows_count, columns, 1, 0});
  spec->axes.push_back({DynamicIndexSpec::Axis::All, columns, 1, columns, 0});
  attach(*plan, read.op, spec);
  Node scan = counted(
      one, rows, row,
      sequence({arith_node(*plan, row, trip, shifted, 0), std::move(read),
                call(*plan, OP_DOT, {row_values, weights}, product),
                target(product)}));
  plan->root = counted(one, trips, trip,
                       sequence({call(*plan, OP_MUL, {theta, theta}, hot),
                                 target(hot), std::move(scan)}));
  plan->has_target = true;
  plan->prepare();
  return {plan, {int64_t{rows_count} * columns}};
}

static void data_loop_memo_carry_tests() {
  const std::vector<double> table = {1, 2, 3, 4, 5, 6};
  const auto engaged = [](const RunResult& result) {
    const size_t hits = memo_field(result, "memo_hits=");
    return hits != std::numeric_limits<size_t>::max() && hits > 0;
  };
  {
    const auto f = carried_read_plan(false);
    check(engaged(memo_check("carried local read by a step, index write",
                             f.plan, f.lens, {table}, -1)),
          "data loop memo carried index write still memoizes");
  }
  {
    const auto f = carried_read_plan(true);
    check(engaged(memo_check("carried local read by a step, kernel write",
                             f.plan, f.lens, {table}, -1)),
          "data loop memo carried kernel write still memoizes");
  }
  {
    const auto f = carried_fill_plan();
    memo_check("carried fill read by a step", f.plan, f.lens, {table}, -1);
  }
  {
    const auto f = carried_keyed_write_plan();
    memo_check("carried local written under one key", f.plan, f.lens, {table},
               -1);
  }
  {
    const auto f = alias_of_index_plan();
    memo_check("alias of an indexed data value", f.plan, f.lens, {table}, -1);
  }
  for (const bool with_parameter : {false, true}) {
    const auto f = target_of_data_plan(with_parameter);
    memo_check("target of a workspace data value", f.plan, f.lens, {table}, -1);
  }
  {
    std::vector<double> rows(300);
    for (size_t i = 0; i < rows.size(); ++i)
      rows[i] = static_cast<double>((i * 37) % 11);
    rows[0] = 7;
    rows[200] = 7;
    for (size_t i = 0; i < rows.size(); ++i)
      if (i != 0 && i != 200 && rows[i] == 7) rows[i] = 8;
    rows[299] = 5;
    rows[199] = 3;
    const auto f = lag_scan_plan(300);
    const RunResult on = memo_run(f.plan, f.lens, {rows}, true, 0, {}, true);
    const RunResult off = memo_run(f.plan, f.lens, {rows}, false, 0, {}, true);
    check(same_runs(on, off),
          "data loop memo lag scan at the shipped thresholds matches memo off");
    check(engaged(on),
          "data loop memo lag scan at the shipped thresholds hits");
  }
}

static void data_loop_memo_memory_tests() {
  constexpr int rows = 20000, columns = 50;
  const auto f = wide_rows_plan(rows, columns, 6);
  std::vector<double> matrix(static_cast<size_t>(rows) * columns);
  for (size_t i = 0; i < matrix.size(); ++i)
    matrix[i] = static_cast<double>(i % 7);
  const RunResult on =
      memo_run(f.plan, f.lens, {matrix}, true, columns, {}, true);
  const RunResult off =
      memo_run(f.plan, f.lens, {matrix}, false, columns, {}, true);
  check(same_runs(on, off), "data loop memo wide scan matches memo off");
  check(memo_field(on, "memo_aborted=") > 0 &&
            memo_field(on, "memo_bytes=") < (size_t{1} << 20),
        "data loop memo releases the storage of refused traces");
}

static ScanFixture nested_carry_plan(int trips_count) {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int trip = fresh(), k = fresh(), j = fresh(), last = fresh(),
            hot = fresh(), picked = fresh(), tk = fresh(), big = fresh(),
            hot2 = fresh();
  const int one = scalar(*plan, 1), zero = scalar(*plan, 0),
            three = scalar(*plan, 3), six = scalar(*plan, 6),
            thousand = scalar(*plan, 1000), trips = scalar(*plan, trips_count);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true}};
  Node inner =
      counted(one, six, j,
              sequence({call(*plan, OP_MUL, {theta, last}, hot), target(hot),
                        read_node(*plan, tab, 6, j, picked),
                        arith_node(*plan, picked, k, last, 0)}));
  Node middle =
      counted(one, three, k,
              sequence({arith_node(*plan, trip, k, tk, 0),
                        compare_node(*plan, tk, thousand, big, 2),
                        branch(big,
                               sequence({call(*plan, OP_MUL, {beta, tk}, hot2),
                                         target(hot2)}),
                               sequence({})),
                        std::move(inner)}));
  plan->root = counted(one, trips, trip,
                       sequence({alias(last, zero), std::move(middle)}));
  plan->has_target = true;
  plan->prepare();
  return {plan, {6}};
}

static ScanFixture while_carry_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int trip = fresh(), key = fresh(), limit = fresh(), counter = fresh(),
            next = fresh(), running = fresh(), prev = fresh(), hot = fresh(),
            picked = fresh();
  const int one = scalar(*plan, 1), zero = scalar(*plan, 0),
            two = scalar(*plan, 2), three = scalar(*plan, 3),
            trips = scalar(*plan, 8);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true}};
  Node loop = while_loop(
      running, sequence({compare_node(*plan, counter, limit, running, 0)}),
      sequence({arith_node(*plan, counter, one, next, 0), alias(counter, next),
                call(*plan, OP_MUL, {theta, prev}, hot), target(hot),
                read_node(*plan, tab, 6, counter, picked),
                arith_node(*plan, picked, key, prev, 0)}));
  plan->root =
      sequence({alias(prev, zero),
                counted(one, trips, trip,
                        sequence({arith_node(*plan, trip, two, key, 4),
                                  arith_node(*plan, key, three, limit, 0),
                                  alias(counter, zero), std::move(loop)}))});
  plan->has_target = true;
  plan->prepare();
  return {plan, {6}};
}

static ScanFixture alias_liveout_plan() {
  auto plan = std::make_shared<StructuredLoop>();
  const auto fresh = [&]() { return plan->body.add_slot(1, false); };
  const int theta = fresh(), beta = fresh();
  const int tab = plan->body.add_slot(6, false);
  const int va = plan->body.add_slot(6, false),
            vb = plan->body.add_slot(6, false);
  const int found = plan->body.add_slot(6, false);
  const int trip = fresh(), key = fresh(), j = fresh(), picked = fresh(),
            match = fresh(), x = fresh(), hot = fresh(), pos = fresh();
  const int one = scalar(*plan, 1), two = scalar(*plan, 2),
            six = scalar(*plan, 6), trips = scalar(*plan, 6);
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {tab, 2, 0, false, true},
                   {va, 3, 0, false, true},
                   {vb, 4, 0, false, true}};
  Node inner =
      counted(one, six, j,
              sequence({read_node(*plan, tab, 6, j, picked),
                        compare_node(*plan, picked, key, match, 4),
                        branch(match, alias(found, va), alias(found, vb))}));
  plan->root =
      counted(one, trips, trip,
              sequence({arith_node(*plan, trip, two, key, 4), std::move(inner),
                        arith_node(*plan, trip, one, pos, 2),
                        read_node(*plan, found, 6, pos, x),
                        call(*plan, OP_MUL, {theta, x}, hot), target(hot)}));
  plan->has_target = true;
  plan->prepare();
  return {plan, {6, 6, 6}};
}

static void data_loop_memo_sibling_tests() {
  const std::vector<double> table = {1, 2, 3, 4, 5, 6};
  {
    const auto f = nested_carry_plan(40);
    memo_check("nested loops carrying a value, outer loop retires", f.plan,
               f.lens, {table}, 21, 35);
  }
  {
    const auto f = nested_carry_plan(6);
    memo_check("nested loops carrying a value", f.plan, f.lens, {table}, 0, 6);
  }
  {
    const auto f = while_carry_plan();
    memo_check("while loop with a key-dependent trip count and a carry", f.plan,
               f.lens, {table}, 6, 2);
  }
  {
    const auto f = alias_liveout_plan();
    memo_check(
        "live-out through an alias chosen under the key", f.plan, f.lens,
        {{0, 1, 0, 1, 1, 0}, {10, 20, 30, 40, 50, 60}, {1, 2, 3, 4, 5, 6}}, 4,
        2);
  }
}

static const uint64_t CARRY_SEEDS[] = {461, 903, 909, 932, 1837};

static void data_loop_memo_fuzz_tests() {
  const char* seeds_option = std::getenv("STANLI_FUZZ_SEEDS");
  const uint64_t seeds =
      seeds_option ? std::strtoull(seeds_option, nullptr, 10) : 400;
  struct Case {
    uint64_t seed;
    bool carry;
    bool aliasing;
    bool inplace_reads = false;
  };
  // Plans that a stale-step read of a cached folded kernel, and a carried
  // local that a step reads before the loop rewrites it, once made wrong.
  std::vector<Case> order = {{5028, false, false},
                             {5361, false, false},
                             {8431, false, false},
                             {12243, false, false},
                             {14265, false, false}};
  for (const uint64_t seed : CARRY_SEEDS) order.push_back({seed, true, false});
  for (const Case mode : {Case{0, false, false}, Case{0, true, false},
                          Case{0, false, true}, Case{0, false, false, true}})
    for (uint64_t seed = 1; seed <= seeds; ++seed)
      order.push_back({seed, mode.carry, mode.aliasing, mode.inplace_reads});
  size_t built = 0, hits = 0;
  for (const auto& [seed, carry, aliasing, inplace_reads] : order) {
    const auto f = fuzz_plan(seed, carry, aliasing, inplace_reads);
    if (!f) continue;
    ++built;
    std::vector<double> table(6);
    for (size_t i = 0; i < table.size(); ++i)
      table[i] = static_cast<double>((seed + i * 7) % 4);
    const std::vector<double> changed(table.rbegin(), table.rend());
    const RunResult on =
        memo_run(f->plan, f->lens, {table}, true, 0, {changed});
    const RunResult off =
        memo_run(f->plan, f->lens, {table}, false, 0, {changed});
    if (!same_runs(on, off))
      std::printf("  fuzz seed %llu%s\n", static_cast<unsigned long long>(seed),
                  carry           ? " (carry)"
                  : aliasing      ? " (aliasing)"
                  : inplace_reads ? " (inplace reads)"
                                  : "");
    check(same_runs(on, off),
          "data loop memo fuzz plan matches memo off bitwise");
    if (inplace_reads) {
      const RunResult tree =
          memo_run(f->plan, f->lens, {table}, false, 0, {changed}, false, true);
      const RunResult stream = memo_run(f->plan, f->lens, {table}, false, 0,
                                        {changed}, false, false, false);
      if (!same_runs(off, tree) || !same_runs(stream, tree))
        std::printf("  fuzz seed %llu (inplace reads) frames=%d stream=%d\n",
                    static_cast<unsigned long long>(seed), same_runs(off, tree),
                    same_runs(stream, tree));
      check(same_runs(off, tree),
            "framed replay after in-place writes matches the tree walk");
      check(same_runs(stream, tree),
            "stream replay after in-place writes matches the tree walk");
    }
    const size_t seen = memo_field(on, "memo_hits=");
    hits += seen != std::numeric_limits<size_t>::max() && seen > 0;
  }
  check(built > order.size() * 3 / 4, "data loop memo fuzz builds most plans");
  check(hits > order.size() / 10, "data loop memo fuzz exercises hits");
}

struct InstanceFixture {
  std::shared_ptr<StructuredLoop> plan;
  std::vector<int64_t> params = {1, 1};
  std::vector<int64_t> lens;
  std::vector<std::vector<double>> data;
  std::vector<std::vector<double>> changed;
};

static size_t total_field(const std::string& diagnostics,
                          const std::string& name) {
  size_t total = 0;
  for (size_t at = diagnostics.find(name); at != std::string::npos;
       at = diagnostics.find(name, at + name.size()))
    total += std::stoul(diagnostics.substr(at + name.size()));
  return total;
}

static std::atomic<int> instance_effects{0};

static RunResult instance_run(const InstanceFixture& f, bool instance,
                              bool checked,
                              const std::vector<double>& thetas = {
                                  .25, -.5, .25, .75, -.25}) {
  test_setenv("STANLI_STRUCTURED_FRAMES", "1");
  test_setenv("STANLI_DATA_LOOP_MEMO_MIN_WORK", "0");
  test_setenv("STANLI_DATA_LOOP_MEMO_MIN_RATIO", "0");
  if (!instance) test_setenv("STANLI_NO_STRUCTURED_FRAME_INSTANCE", "1");
  if (checked) test_setenv("STANLI_STRUCTURED_CHECK_FRAME_INSTANCE", "1");
  Executor executor = diagnosed_executor(outer(f.plan, f.params, f.lens));
  test_unsetenv("STANLI_STRUCTURED_FRAMES");
  test_unsetenv("STANLI_NO_STRUCTURED_FRAME_INSTANCE");
  test_unsetenv("STANLI_STRUCTURED_CHECK_FRAME_INSTANCE");
  const size_t first_data = f.params.size();
  for (size_t i = 0; i < f.data.size(); ++i)
    std::copy(f.data[i].begin(), f.data[i].end(),
              executor.value_ptr(first_data + i));
  RunResult result;
  instance_effects = 0;
  for (size_t step = 0; step < thetas.size(); ++step) {
    if (step == 3)
      for (size_t i = 0; i < f.changed.size(); ++i)
        std::copy(f.changed[i].begin(), f.changed[i].end(),
                  executor.value_ptr(first_data + i));
    const double theta = thetas[step];
    int64_t extra = 0;
    for (size_t k = 2; k < f.params.size(); ++k) extra += f.params[k];
    for (int64_t j = 0; j < extra; ++j)
      executor.params_data()[2 + j] = .3 + .17 * static_cast<double>(j) * theta;
    stanli_test::StdoutCapture capture(stderr);
    try {
      auto gradient = value_and_gradient(executor, theta);
      gradient.push_back(static_cast<double>(instance_effects.load()));
      result.evaluations.push_back(std::move(gradient));
    } catch (const std::exception& error) {
      result.error = error.what();
    }
    result.diagnostics += capture.finish();
    if (!result.error.empty()) break;
  }
  test_unsetenv("STANLI_DATA_LOOP_MEMO_MIN_WORK");
  test_unsetenv("STANLI_DATA_LOOP_MEMO_MIN_RATIO");
  return result;
}

struct InstanceExpect {
  long instantiated = -1;
  long fallback = -1;
  long refused = -1;
  long restarts = -1;
  bool some = false;
};

// Runs instantiation off, on, and on with the per-frame checker. Returns the
// counts of the unchecked run.
static RunResult instance_check(const char* name, const InstanceFixture& f,
                                InstanceExpect expect = {}) {
  const RunResult off = instance_run(f, false, false);
  const RunResult on = instance_run(f, true, false);
  const RunResult checked = instance_run(f, true, true);
  const std::string label = std::string("frame instance ") + name;
  if (!same_runs(on, off) || !same_runs(checked, off))
    std::printf("  on: %s | checked: %s | off: %s\n", on.error.c_str(),
                checked.error.c_str(), off.error.c_str());
  check(same_runs(on, off),
        (label + " is bitwise identical to instantiation off").c_str());
  check(same_runs(checked, off),
        (label + " passes the frame instance checker").c_str());
  check(total_field(off.diagnostics, "instantiated=") == 0,
        (label + " is inert when disabled").c_str());
  const auto count = [&](long expected, const char* field) {
    if (expected < 0) return;
    const size_t actual = total_field(on.diagnostics, field);
    if (actual != static_cast<size_t>(expected)) {
      std::printf("  %s%zu, expected %ld\n", field, actual, expected);
      check(false, (label + " " + field).c_str());
    }
  };
  count(expect.instantiated, "instantiated=");
  count(expect.fallback, "fallback=");
  count(expect.refused, "refused=");
  count(expect.restarts, "restarts=");
  if (expect.some)
    check(total_field(on.diagnostics, "instantiated=") > 0,
          (label + " instantiates frames").c_str());
  return on;
}

static Node mul_node(StructuredLoop& plan, int a, int b, int out) {
  return call(plan, OP_MUL, {a, b}, out);
}

static Node write_node(StructuredLoop& plan, int base, int extent, int index,
                       int value, int out) {
  Node write = call(plan, OP_SET_INDEX_DYNAMIC, {base, index, value}, out);
  attach(plan, write.op, single_spec(extent));
  return write;
}

struct RowPlan {
  std::shared_ptr<StructuredLoop> plan = std::make_shared<StructuredLoop>();
  int rows = 0;
  int theta = 0, beta = 0, tab = 0, row = 0, one = 0, zero = 0, count = 0;
  explicit RowPlan(int rows_count) : rows(rows_count) {
    theta = fresh();
    beta = fresh();
    tab = plan->body.add_slot(rows, false);
    row = fresh();
    one = scalar(*plan, 1);
    zero = scalar(*plan, 0);
    count = scalar(*plan, rows);
    plan->imports = {{theta, 0, 0, true, false},
                     {beta, 1, 0, true, false},
                     {tab, 2, 0, false, true}};
  }
  int fresh() { return plan->body.add_slot(1, false); }
  int vec(int64_t len) { return plan->body.add_slot(len, false); }
  int read(std::vector<Node>& out, int table, int extent, int index) {
    const int slot = fresh();
    out.push_back(read_node(*plan, table, extent, index, slot));
    return slot;
  }
  int compare(std::vector<Node>& out, int a, int b, int variant) {
    const int slot = fresh();
    out.push_back(compare_node(*plan, a, b, slot, variant));
    return slot;
  }
  int step(std::vector<Node>& out, int param, int value) {
    const int hot = fresh();
    out.push_back(mul_node(*plan, param, value, hot));
    out.push_back(target(hot));
    return hot;
  }
  InstanceFixture finish(std::vector<Node> head, std::vector<Node> body,
                         std::vector<double> table,
                         std::vector<Node> tail = {}) {
    head.push_back(counted(one, count, row, sequence(std::move(body))));
    for (auto& node : tail) head.push_back(std::move(node));
    plan->root = sequence(std::move(head));
    plan->has_target = true;
    plan->prepare();
    InstanceFixture f;
    f.plan = plan;
    f.lens = {rows};
    f.data = {std::move(table)};
    return f;
  }
};

static std::vector<double> periodic_table(int rows, int period,
                                          std::vector<int> anomalies = {},
                                          double anomaly = 7) {
  std::vector<double> table(static_cast<size_t>(rows));
  for (int i = 0; i < rows; ++i) table[i] = static_cast<double>(i % period);
  for (int at : anomalies) table[static_cast<size_t>(at)] = anomaly;
  return table;
}

static InstanceFixture folded_rows_fixture() {
  RowPlan r(24);
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  r.step(body, r.theta, x);
  return r.finish({}, std::move(body), periodic_table(24, 5));
}

static InstanceFixture data_branch_fixture(int period, bool nan_rows) {
  RowPlan r(30);
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  const int z =
      nan_rows ? r.compare(body, x, x, 7) : r.compare(body, x, r.zero, 4);
  std::vector<Node> yes, no;
  r.step(yes, r.theta, r.row);
  r.step(no, r.beta, x);
  const int y = r.fresh();
  no.push_back(mul_node(*r.plan, x, x, y));
  r.step(no, r.theta, y);
  body.push_back(branch(z, sequence(std::move(yes)), sequence(std::move(no))));
  auto table = periodic_table(30, period, {7, 19}, period == 1 ? 0 : 5);
  if (nan_rows)
    for (int at : {4, 5, 17})
      table[at] = std::numeric_limits<double>::quiet_NaN();
  return r.finish({}, std::move(body), std::move(table));
}

static InstanceFixture carried_counter_fixture() {
  RowPlan r(24);
  const int counter = r.fresh(), next = r.fresh();
  std::vector<Node> head = {alias(counter, r.zero)};
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  body.push_back(arith_node(*r.plan, counter, x, next, 0));
  body.push_back(alias(counter, next));
  r.step(body, r.theta, counter);
  return r.finish(std::move(head), std::move(body), periodic_table(24, 3));
}

static InstanceFixture memo_key_fixture() {
  RowPlan r(30);
  const int small = r.vec(6);
  r.plan->imports.push_back({small, 3, 0, false, true});
  const int j = r.fresh();
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  const int key = r.fresh();
  body.push_back(arith_node(*r.plan, x, r.zero, key, 0));
  std::vector<Node> scan;
  const int v = r.read(scan, small, 6, j);
  const int match = r.compare(scan, v, key, 4);
  std::vector<Node> then;
  r.step(then, r.theta, v);
  scan.push_back(branch(match, sequence(std::move(then)), sequence({})));
  const int six = scalar(*r.plan, 6);
  body.push_back(counted(r.one, six, j, sequence(std::move(scan))));
  auto f = r.finish({}, std::move(body), periodic_table(30, 1, {11, 17}, 2));
  f.lens.push_back(6);
  f.data.push_back({0, 1, 2, 1, 0, 2});
  return f;
}

// A constant container read by logged code is copied before a later
// constant write (#508), in every frame.
static InstanceFixture held_container_fixture() {
  RowPlan r(20);
  const int acc = r.vec(6), next = r.vec(6), hot = r.vec(6), dot = r.fresh();
  const int base = r.vec(6);
  r.plan->fills.push_back({base, std::vector<double>(6, 1.0)});
  std::vector<Node> head = {alias(acc, base)};
  std::vector<Node> body;
  body.push_back(mul_node(*r.plan, r.theta, acc, hot));
  body.push_back(call(*r.plan, OP_DOT, {hot, acc}, dot));
  body.push_back(target(dot));
  const int x = r.read(body, r.tab, r.rows, r.row);
  const int six = scalar(*r.plan, 6);
  const int a = r.fresh(), b = r.fresh();
  body.push_back(arith_node(*r.plan, r.row, six, a, 4));
  body.push_back(arith_node(*r.plan, a, r.one, b, 0));
  body.push_back(write_node(*r.plan, acc, 6, b, x, next));
  body.push_back(alias(acc, next));
  return r.finish(std::move(head), std::move(body), periodic_table(20, 4));
}

// The ctsem likelihood pattern: ll[row] += parameter term, then sum(ll).
static InstanceFixture row_accumulator_fixture(bool parameter_selector) {
  RowPlan r(24);
  const int ll = r.vec(24), next = r.vec(24), base = r.vec(24);
  r.plan->fills.push_back({base, std::vector<double>(24, 0.0)});
  const int sum = r.fresh(), old = r.fresh(), added = r.fresh();
  std::vector<Node> head = {alias(ll, base)};
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  int index = r.row;
  if (parameter_selector) {
    index = r.fresh();
    const int big = r.compare(body, r.theta, r.one, 2);
    body.push_back(branch(big, alias(index, r.one), alias(index, r.row)));
  }
  body.push_back(read_node(*r.plan, ll, 24, index, old));
  const int hot = r.fresh();
  body.push_back(mul_node(*r.plan, r.theta, x, hot));
  body.push_back(call(*r.plan, OP_ADD, {old, hot}, added));
  body.push_back(write_node(*r.plan, ll, 24, index, added, next));
  body.push_back(alias(ll, next));
  std::vector<Node> tail;
  tail.push_back(call(*r.plan, OP_SUM_VEC, {ll}, sum));
  tail.push_back(target(sum));
  return r.finish(std::move(head), std::move(body), periodic_table(24, 4),
                  std::move(tail));
}

// An inactive container owned without an adjoint is promoted by a later
// parameter write; earlier frames observe the promotion.
static InstanceFixture promotion_fixture() {
  RowPlan r(24);
  const int state = r.vec(3), cold = r.vec(3), hot = r.vec(3);
  const int base = r.vec(3), sum = r.fresh(), term = r.fresh();
  const int seven = scalar(*r.plan, 7), three = scalar(*r.plan, 3);
  r.plan->fills.push_back({base, {10, 20, 30}});
  std::vector<Node> head = {alias(state, base)};
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  const int a = r.fresh(), b = r.fresh();
  body.push_back(arith_node(*r.plan, r.row, three, a, 4));
  body.push_back(arith_node(*r.plan, a, r.one, b, 0));
  const int quiet = r.compare(body, x, r.zero, 4);
  body.push_back(
      branch(quiet,
             sequence({write_node(*r.plan, state, 3, b, seven, cold),
                       alias(state, cold)}),
             sequence({write_node(*r.plan, state, 3, b, r.theta, hot),
                       alias(state, hot)})));
  body.push_back(call(*r.plan, OP_SUM_VEC, {state}, sum));
  body.push_back(mul_node(*r.plan, sum, r.theta, term));
  body.push_back(target(term));
  return r.finish(std::move(head), std::move(body),
                  periodic_table(24, 6, {2, 3}, 0));
}

static InstanceFixture invariant_fixture() {
  RowPlan r(24);
  const int j = r.fresh(), three = scalar(*r.plan, 3);
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  std::vector<Node> inner;
  const int square = r.fresh(), scaled = r.fresh(), both = r.fresh();
  inner.push_back(mul_node(*r.plan, r.theta, r.theta, square));
  inner.push_back(mul_node(*r.plan, r.beta, x, scaled));
  inner.push_back(call(*r.plan, OP_ADD, {square, scaled}, both));
  inner.push_back(target(both));
  body.push_back(counted(r.one, three, j, sequence(std::move(inner))));
  return r.finish({}, std::move(body), periodic_table(24, 2));
}

static InstanceFixture outer_break_fixture(bool continue_rows) {
  RowPlan r(24);
  const int nine = scalar(*r.plan, 9);
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  const int stop = r.compare(body, x, nine, 4);
  body.push_back(branch(stop,
                        flow_node(continue_rows ? Node::Continue : Node::Break),
                        sequence({})));
  r.step(body, r.theta, x);
  auto table = periodic_table(24, 3, {17}, 9);
  if (continue_rows) table[9] = 9;
  return r.finish({}, std::move(body), std::move(table));
}

static InstanceFixture parameter_guard_fixture() {
  RowPlan r(30);
  const int limit = scalar(*r.plan, .3);
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  const int hot = r.step(body, r.theta, x);
  const int big = r.compare(body, hot, limit, 2);
  std::vector<Node> yes, no;
  r.step(yes, r.theta, r.theta);
  r.step(no, r.beta, x);
  body.push_back(
      branch(big, sequence(std::move(yes)), sequence(std::move(no))));
  return r.finish({}, std::move(body), periodic_table(30, 1, {6, 13, 21}, 3),
                  {});
}

static void instance_parameter_error(KernelCtx& context) {
  const double value = context.in[0].data[0] * context.in[1].data[0];
  if (value < -2) throw std::domain_error("parameter term below -2");
  context.out.data[0] = value;
}

static void instance_effect(KernelCtx& context) {
  ++instance_effects;
  context.out.data[0] = 0;
}

// Row `parameter_row` throws in a parameter kernel and row `data_row` reads
// out of range. Either order must report the earlier row's error.
static InstanceFixture error_order_fixture(int parameter_row, int data_row) {
  RowPlan r(24);
  const int column = r.vec(24), other = r.vec(4);
  r.plan->imports.push_back({column, 3, 0, false, true});
  r.plan->imports.push_back({other, 4, 0, false, true});
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  const int hot = r.fresh();
  Node term = mul_node(*r.plan, r.theta, x, hot);
  term.forward = instance_parameter_error;
  body.push_back(std::move(term));
  body.push_back(target(hot));
  const int y = r.read(body, column, r.rows, r.row);
  const int picked = r.read(body, other, 4, y);
  r.step(body, r.beta, picked);
  auto table = periodic_table(24, 2);
  table[static_cast<size_t>(parameter_row)] = -9;
  auto selectors = periodic_table(24, 4);
  for (auto& v : selectors) v += 1;
  selectors[static_cast<size_t>(data_row)] = 9;
  auto f = r.finish({}, std::move(body), std::move(table));
  f.lens.push_back(24);
  f.lens.push_back(4);
  f.data.push_back(std::move(selectors));
  f.data.push_back({1, 2, 3, 4});
  return f;
}

static InstanceFixture effect_fixture() {
  RowPlan r(24);
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  const int loud = r.compare(body, x, r.zero, 4);
  const int printed = r.fresh();
  Node effect = call(*r.plan, OP_PRINT, {x}, printed);
  effect.forward = instance_effect;
  body.push_back(branch(loud, std::move(effect), sequence({})));
  r.step(body, r.theta, x);
  std::vector<double> table(24, 1.0);
  table[15] = 0;
  return r.finish({}, std::move(body), std::move(table));
}

static InstanceFixture while_rows_fixture() {
  RowPlan r(24);
  const int counter = r.fresh(), next = r.fresh(), running = r.fresh();
  std::vector<Node> body;
  body.push_back(arith_node(*r.plan, counter, r.one, next, 0));
  body.push_back(alias(counter, next));
  const int x = r.read(body, r.tab, r.rows, counter);
  r.step(body, r.theta, x);
  r.plan->root = sequence(
      {alias(counter, r.zero),
       while_loop(
           running,
           sequence({compare_node(*r.plan, counter, r.count, running, 0)}),
           sequence(std::move(body)))});
  r.plan->has_target = true;
  r.plan->prepare();
  InstanceFixture f;
  f.plan = r.plan;
  f.lens = {r.rows};
  f.data = {periodic_table(24, 3)};
  return f;
}

// A parameter vector gathered at a data-chosen row moves its binding every
// frame; so does the adjoint of a row-indexed in-place write.
static InstanceFixture moving_binding_fixture() {
  RowPlan r(20);
  const int weights = r.vec(20), dot = r.fresh();
  const int ll = r.vec(20), next = r.vec(20), base = r.vec(20);
  r.plan->fills.push_back({base, std::vector<double>(20, 0.0)});
  r.plan->imports.push_back({weights, 2, 0, true, false});
  r.plan->imports[2].input = 3;
  std::vector<Node> head = {alias(ll, base)};
  std::vector<Node> body;
  const int x = r.read(body, r.tab, r.rows, r.row);
  const int w = r.read(body, weights, 20, r.row);
  body.push_back(mul_node(*r.plan, w, x, dot));
  body.push_back(target(dot));
  body.push_back(write_node(*r.plan, ll, 20, r.row, dot, next));
  body.push_back(alias(ll, next));
  const int sum = r.fresh();
  std::vector<Node> tail = {call(*r.plan, OP_SUM_VEC, {ll}, sum), target(sum)};
  auto f = r.finish(std::move(head), std::move(body), periodic_table(20, 3),
                    std::move(tail));
  f.params = {1, 1, 20};
  return f;
}

// Scalar normal_lpdf leaves some scratch cells unwritten; they hold what an
// earlier trip left in the arena.
static InstanceFixture kernel_scratch_fixture(int rows) {
  RowPlan r(rows);
  const int column = r.vec(rows), mean = r.fresh(), next = r.fresh();
  r.plan->imports.push_back({column, 3, 0, false, true});
  std::vector<Node> head = {alias(mean, r.zero)};
  std::vector<Node> body;
  const int y = r.read(body, r.tab, r.rows, r.row);
  const int g = r.read(body, column, r.rows, r.row);
  const int odd = r.compare(body, g, r.zero, 4);
  body.push_back(branch(odd,
                        sequence({call(*r.plan, OP_ADD, {mean, r.theta}, next),
                                  alias(mean, next)}),
                        sequence({})));
  const int lp = r.fresh();
  Node density = call(*r.plan, OP_NORMAL_LPDF, {y, mean, r.one}, lp);
  r.plan->body.ops[density.op].variant = 2;
  body.push_back(std::move(density));
  body.push_back(target(lp));
  std::vector<double> table(static_cast<size_t>(rows));
  for (int i = 0; i < rows; ++i) table[i] = std::pow(10.0, i % 6);
  auto f = r.finish(std::move(head), std::move(body), std::move(table));
  f.lens.push_back(rows);
  f.data.push_back(periodic_table(rows, 2));
  return f;
}

static void frame_instance_tests() {
  const InstanceExpect instantiates{-1, -1, -1, 0, true};
  instance_check("on row-indexed folded reads", folded_rows_fixture(),
                 {-1, 0, -1, 0, true});
  instance_check("on a row-dependent data branch",
                 data_branch_fixture(1, false), instantiates);
  instance_check("on programs repeating every 2 frames",
                 data_branch_fixture(2, false), instantiates);
  instance_check("on programs repeating every 3 frames",
                 data_branch_fixture(3, false), instantiates);
  instance_check("on NaN rows", data_branch_fixture(2, true), instantiates);
  instance_check("on a data counter carried across frames",
                 carried_counter_fixture(), instantiates);
  instance_check("on row-dependent memo keys", memo_key_fixture(),
                 instantiates);
  instance_check("on a held container written in later frames",
                 held_container_fixture(), instantiates);
  instance_check("on a row accumulator", row_accumulator_fixture(false),
                 instantiates);
  instance_check("on a parameter-chosen write selector",
                 row_accumulator_fixture(true), {-1, -1, -1, -1});
  instance_check("on a later adjoint promotion", promotion_fixture(),
                 instantiates);
  instance_check("on loop-invariant sites", invariant_fixture(), instantiates);
  instance_check("on an outer break", outer_break_fixture(false), instantiates);
  instance_check("on outer continues", outer_break_fixture(true), instantiates);
  instance_check("on moving gather and adjoint bindings",
                 moving_binding_fixture(), {-1, 0, -1, 0, true});
  instance_check("on a while outer loop", while_rows_fixture(), instantiates);
  instance_check("on partly written kernel scratch", kernel_scratch_fixture(24),
                 instantiates);
  {
    const auto on = instance_check("on parameter guards flipping between rows",
                                   parameter_guard_fixture(), {});
    check(total_field(on.diagnostics, "restarts=") > 0,
          "frame instance parameter guard flip restarts the recording");
  }
  for (const auto& rows : {std::pair<int, int>{5, 14}, {14, 5}, {9, 9}}) {
    const auto f = error_order_fixture(rows.first, rows.second);
    const auto on = instance_check("on errors in row order", f, {});
    check(on.error == (rows.first <= rows.second
                           ? "parameter term below -2"
                           : "structured index out of range"),
          "frame instance error fixture reports the earlier row");
  }
  {
    const auto on = instance_check("on effectful sites", effect_fixture(), {});
    check(total_field(on.diagnostics, "refused=") > 0,
          "frame instance refuses templates with effects");
  }
  {
    // Frame cloning copies instantiated frames like recorded ones.
    const auto f = row_accumulator_fixture(false);
    for (bool instance : {false, true}) {
      test_setenv("STANLI_STRUCTURED_FRAMES", "1");
      if (!instance) test_setenv("STANLI_NO_STRUCTURED_FRAME_INSTANCE", "1");
      Executor source(outer(f.plan, f.params, f.lens));
      std::copy(f.data[0].begin(), f.data[0].end(), source.value_ptr(2));
      (void)evaluate(source, .25, .5);
      Executor copied(source);
      test_unsetenv("STANLI_NO_STRUCTURED_FRAME_INSTANCE");
      test_unsetenv("STANLI_STRUCTURED_FRAMES");
      static Evaluation reference[2];
      reference[instance] = evaluate(copied, -.5, .5);
      if (instance)
        check(
            std::memcmp(&reference[0], &reference[1], sizeof(Evaluation)) == 0,
            "frame instance clone matches instantiation off");
    }
  }
}

// Fuzzed outer loops over data rows. Each arm enables a family of hazards.
struct InstanceFuzz {
  RowPlan r;
  FuzzRandom random;
  bool carry = false, memo = false, guards = false, errors = false,
       effects = false, moving = false;
  std::vector<int> pool;
  int other = -1, small = -1, weights = -1, ll = -1, store = -1;
  std::vector<int> carried;
  int depth = 0, loop_depth = 0;

  explicit InstanceFuzz(int rows) : r(rows) {}
  int pick() { return pool[static_cast<size_t>(random.below(pool.size()))]; }
  int literal(int max) { return scalar(*r.plan, random.below(max)); }
  int bounded(std::vector<Node>& out, int value, int extent) {
    const int e = scalar(*r.plan, extent);
    const int a = r.fresh(), b = r.fresh(), c = r.fresh(), d = r.fresh();
    out.push_back(arith_node(*r.plan, value, e, a, 4));
    out.push_back(arith_node(*r.plan, a, e, b, 0));
    out.push_back(arith_node(*r.plan, b, e, c, 4));
    out.push_back(arith_node(*r.plan, c, r.one, d, 0));
    return d;
  }
  int row_read(std::vector<Node>& out) {
    const int offset = random.below(3);
    int index = r.row;
    if (offset) {
      const int shifted = r.fresh();
      out.push_back(
          arith_node(*r.plan, r.row, scalar(*r.plan, offset), shifted, 0));
      index = bounded(out, shifted, r.rows);
    }
    return r.read(out, r.tab, r.rows, index);
  }
  int hot(std::vector<Node>& out) {
    const int slot = r.fresh();
    out.push_back(
        mul_node(*r.plan, random.chance(70) ? r.theta : r.beta, pick(), slot));
    return slot;
  }
  Node block() {
    std::vector<Node> out;
    const int n = 1 + random.below(3);
    ++depth;
    for (int i = 0; i < n; ++i) statement(out);
    --depth;
    return sequence(std::move(out));
  }
  void statement(std::vector<Node>& out) {
    const int kinds = depth >= 2 ? 6 : 13;
    switch (random.below(kinds)) {
      case 0:
        pool.push_back(row_read(out));
        break;
      case 1: {
        const int slot = r.fresh();
        out.push_back(
            arith_node(*r.plan, pick(), literal(4), slot, random.below(3)));
        pool.push_back(slot);
        break;
      }
      case 2:
      case 3: {
        const int h = hot(out);
        if (random.chance(60) || ll < 0) {
          out.push_back(target(h));
        } else {
          const int old = r.fresh(), sum = r.fresh(), next = r.vec(r.rows);
          out.push_back(read_node(*r.plan, ll, r.rows, r.row, old));
          out.push_back(call(*r.plan, OP_ADD, {old, h}, sum));
          out.push_back(write_node(*r.plan, ll, r.rows, r.row, sum, next));
          out.push_back(alias(ll, next));
        }
        break;
      }
      case 4: {
        const int index = bounded(out, pick(), 6);
        const int next = r.vec(6);
        out.push_back(write_node(*r.plan, store, 6, index,
                                 random.chance(30) ? hot(out) : pick(), next));
        out.push_back(alias(store, next));
        const int read_index = bounded(out, pick(), 6);
        pool.push_back(r.read(out, store, 6, read_index));
        break;
      }
      case 5: {
        if (!carry || carried.empty()) {
          pool.push_back(row_read(out));
          break;
        }
        const int c =
            carried[static_cast<size_t>(random.below(carried.size()))];
        const int next = r.fresh();
        out.push_back(arith_node(*r.plan, c, pick(), next, random.below(2)));
        const int bounded_next = bounded(out, next, 50);
        out.push_back(alias(c, bounded_next));
        break;
      }
      case 6:
      case 7: {
        const int cond = r.compare(out, pick(), literal(4), random.below(6));
        out.push_back(
            branch(cond, block(), random.chance(50) ? block() : sequence({})));
        break;
      }
      case 8: {
        if (!guards) {
          pool.push_back(row_read(out));
          break;
        }
        const int h = hot(out);
        const int cond = r.compare(
            out, h, scalar(*r.plan, .2 * random.below(5)), random.below(4));
        out.push_back(branch(cond, block(), block()));
        break;
      }
      case 9: {
        const int bound = r.fresh(), j = r.fresh();
        out.push_back(
            arith_node(*r.plan, pick(), scalar(*r.plan, 3), bound, 4));
        const size_t saved = pool.size();
        pool.push_back(j);
        ++loop_depth;
        Node inner = block();
        --loop_depth;
        pool.resize(saved);
        out.push_back(counted(r.one, bound, j, std::move(inner)));
        break;
      }
      case 10: {
        if (!memo) {
          pool.push_back(row_read(out));
          break;
        }
        const int key = r.fresh(), j = r.fresh();
        out.push_back(arith_node(*r.plan, pick(), scalar(*r.plan, 3), key, 4));
        std::vector<Node> scan;
        const int v = r.read(scan, small, 6, j);
        const int match = r.compare(scan, v, key, 4);
        std::vector<Node> then;
        const int h = r.fresh();
        then.push_back(mul_node(*r.plan, r.theta, v, h));
        then.push_back(target(h));
        scan.push_back(branch(match, sequence(std::move(then)), sequence({})));
        out.push_back(
            counted(r.one, scalar(*r.plan, 6), j, sequence(std::move(scan))));
        break;
      }
      case 11: {
        if (moving) {
          const int index = bounded(out, pick(), r.rows);
          const int w = r.read(out, weights, r.rows, index);
          const int h = r.fresh();
          out.push_back(mul_node(*r.plan, w, pick(), h));
          out.push_back(target(h));
        } else if (errors) {
          const int h = r.fresh();
          Node term = mul_node(*r.plan, r.theta, pick(), h);
          term.forward = instance_parameter_error;
          out.push_back(std::move(term));
          out.push_back(target(h));
          const int index = r.fresh();
          out.push_back(arith_node(*r.plan, pick(), r.zero, index, 0));
          pool.push_back(r.read(out, other, 4, index));
        } else if (effects) {
          const int printed = r.fresh();
          Node effect = call(*r.plan, OP_PRINT, {pick()}, printed);
          effect.forward = instance_effect;
          const int cond = r.compare(out, pick(), literal(4), 4);
          out.push_back(branch(cond, std::move(effect), sequence({})));
        } else {
          pool.push_back(row_read(out));
        }
        break;
      }
      default: {
        if (depth == 0 || random.chance(50)) {
          pool.push_back(row_read(out));
          break;
        }
        const int cond = r.compare(out, pick(), literal(4), 4);
        out.push_back(branch(
            cond, flow_node(random.chance(50) ? Node::Break : Node::Continue),
            sequence({})));
        break;
      }
    }
  }
};

enum class InstanceArm { Base, Carry, Guards, Errors, Effects, Moving };

static std::optional<InstanceFixture> instance_fuzz_plan(uint64_t seed,
                                                         InstanceArm arm) {
  const int rows = 12 + static_cast<int>(seed % 13);
  InstanceFuzz f(rows);
  f.random.state = seed * 2862933555777941757ULL + 3037000493ULL;
  f.carry = arm == InstanceArm::Carry;
  f.memo = arm == InstanceArm::Carry || arm == InstanceArm::Base;
  f.guards = arm == InstanceArm::Guards;
  f.errors = arm == InstanceArm::Errors;
  f.effects = arm == InstanceArm::Effects;
  f.moving = arm == InstanceArm::Moving;
  auto& r = f.r;
  InstanceFixture fixture;
  fixture.lens = {rows};
  std::vector<Node> head, body, tail;
  f.other = r.vec(4);
  r.plan->imports.push_back({f.other, 3, 0, false, true});
  fixture.lens.push_back(4);
  f.small = r.vec(6);
  r.plan->imports.push_back({f.small, 4, 0, false, true});
  fixture.lens.push_back(6);
  if (f.moving) {
    f.weights = r.vec(rows);
    r.plan->imports.push_back({f.weights, 2, 0, true, false});
    for (int i = 2; i < 5; ++i) ++r.plan->imports[static_cast<size_t>(i)].input;
    fixture.params = {1, 1, rows};
  }
  const int ll_base = r.vec(rows), store_base = r.vec(6);
  r.plan->fills.push_back({ll_base, std::vector<double>(rows, 0.0)});
  r.plan->fills.push_back({store_base, std::vector<double>(6, 1.0)});
  f.ll = r.vec(rows);
  f.store = r.vec(6);
  head.push_back(alias(f.ll, ll_base));
  head.push_back(alias(f.store, store_base));
  if (f.carry)
    for (int i = 0; i < 3; ++i) {
      f.carried.push_back(r.fresh());
      head.push_back(alias(f.carried.back(), r.zero));
    }
  f.pool = {r.row, r.one, r.zero};
  for (int c : f.carried) f.pool.push_back(c);
  f.pool.push_back(f.row_read(body));
  const int count = 2 + f.random.below(5);
  for (int i = 0; i < count; ++i) f.statement(body);
  const int total = r.fresh();
  tail.push_back(call(*r.plan, OP_SUM_VEC, {f.ll}, total));
  tail.push_back(target(total));
  if (f.random.chance(40)) {
    const int value = r.fresh();
    tail.push_back(read_node(*r.plan, f.store, 6, r.one, value));
    tail.push_back(target(value));
  }
  try {
    auto made = r.finish(std::move(head), std::move(body), {}, std::move(tail));
    fixture.plan = made.plan;
  } catch (const std::exception&) {
    return std::nullopt;
  }
  const int period = 1 + static_cast<int>(seed % 3);
  std::vector<double> table(static_cast<size_t>(rows));
  for (int i = 0; i < rows; ++i)
    table[static_cast<size_t>(i)] =
        static_cast<double>((i % period) + (seed % 2));
  for (int k = 0; k < 2; ++k)
    if (f.random.chance(50))
      table[static_cast<size_t>(f.random.below(rows))] = f.random.below(4);
  if (arm == InstanceArm::Errors && f.random.chance(50))
    table[static_cast<size_t>(f.random.below(rows))] = 9;
  fixture.data = {table, {1, 2, 3, 4}, {0, 1, 2, 1, 0, 2}};
  std::vector<double> changed = table;
  changed[static_cast<size_t>(f.random.below(rows))] = f.random.below(4);
  fixture.changed = {changed};
  return fixture;
}

// Plans that once failed the instance checker.
static const std::pair<uint64_t, InstanceArm> INSTANCE_SEEDS[] = {
    {1177, InstanceArm::Base},   {398, InstanceArm::Carry},
    {334, InstanceArm::Guards},  {863, InstanceArm::Guards},
    {1642, InstanceArm::Guards}, {863, InstanceArm::Errors},
    {863, InstanceArm::Effects}, {863, InstanceArm::Moving},
    {18186, InstanceArm::Base}};

static void frame_instance_fuzz_tests() {
  const char* option = std::getenv("STANLI_INSTANCE_FUZZ_SEEDS");
  const uint64_t seeds = option ? std::strtoull(option, nullptr, 10) : 60;
  const char* first_option = std::getenv("STANLI_INSTANCE_FUZZ_FIRST");
  const uint64_t first =
      first_option ? std::strtoull(first_option, nullptr, 10) : 1;
  const char* arm_option = std::getenv("STANLI_INSTANCE_FUZZ_ARM");
  std::vector<std::pair<uint64_t, InstanceArm>> order(
      std::begin(INSTANCE_SEEDS), std::end(INSTANCE_SEEDS));
  if (option) order.clear();
  for (int arm = 0; arm < 6; ++arm) {
    if (arm_option && std::atoi(arm_option) != arm) continue;
    for (uint64_t seed = first; seed < first + seeds; ++seed)
      order.push_back({seed, static_cast<InstanceArm>(arm)});
  }
  size_t built = 0, instanced = 0;
  for (const auto& [seed, arm] : order) {
    const auto f = instance_fuzz_plan(seed, arm);
    if (!f) continue;
    ++built;
    const RunResult off = instance_run(*f, false, false);
    const RunResult on = instance_run(*f, true, false);
    const RunResult checked = instance_run(*f, true, true);
    const bool ok = same_runs(on, off) && same_runs(checked, off);
    if (!ok)
      std::printf(
          "  instance fuzz seed %llu arm %d: on '%s' checked '%s' off '%s'\n",
          static_cast<unsigned long long>(seed), static_cast<int>(arm),
          on.error.c_str(), checked.error.c_str(), off.error.c_str());
    check(ok, "frame instance fuzz plan matches instantiation off bitwise");
    instanced += total_field(on.diagnostics, "instantiated=") > 0;
  }
  check(built > order.size() * 3 / 4, "frame instance fuzz builds most plans");
  check(instanced > built / 3, "frame instance fuzz instantiates frames");
  std::printf("  frame instance fuzz: built=%zu instanced=%zu\n", built,
              instanced);
}

static int bounded_cholesky_calls = 0;
static void counted_bounded_cholesky(KernelCtx& context) {
  ++bounded_cholesky_calls;
  find_kernel(OP_CHOLESKY)->forward(context);
}

// Exercise the shipped bounded path without a developer environment switch.
// Cacheable plans deliberately retain the ordinary recording/replay policy.
static Graph bounded_outer(std::shared_ptr<StructuredLoop> plan,
                           std::vector<int64_t> param_lens = {1, 1}) {
  plan->cache_execution_path = false;
  return outer(std::move(plan), std::move(param_lens));
}

static void bounded_invariant_cholesky_test() {
  auto plan = std::make_shared<StructuredLoop>();
  const int matrix = plan->body.add_slot(4, false);
  const int zero_matrix = plan->body.add_slot(4, false);
  const int scaled = plan->body.add_slot(4, false);
  const int factor = plan->body.add_slot(4, false);
  const int total = plan->body.add_slot(1, false);
  const int outer_iterator = plan->body.add_slot(1, false);
  const int inner_iterator = plan->body.add_slot(1, false);
  const int condition = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1), two = scalar(*plan, 2);
  const int three = scalar(*plan, 3);
  plan->fills.push_back({matrix, {1, 0, 0, 1}});
  plan->fills.push_back({zero_matrix, {0, 0, 0, 0}});
  Node cholesky;
  cholesky.kind = Node::KernelCall;
  cholesky.op = plan->body.add_op(OP_CHOLESKY, {scaled}, factor, {2});
  const int cholesky_op = cholesky.op;
  Node is_two = call(*plan, OP_COMPARE, {outer_iterator, two}, condition);
  plan->body.ops[static_cast<size_t>(is_two.op)].variant = 4;
  plan->root = counted(
      one, three, outer_iterator,
      sequence(
          {call(*plan, OP_MUL, {matrix, outer_iterator}, scaled),
           std::move(is_two),
           branch(condition, sequence({}),
                  counted(one, three, inner_iterator,
                          sequence({std::move(cholesky),
                                    call(*plan, OP_SUM_VEC, {factor}, total),
                                    target(total),
                                    alias(factor, zero_matrix)})))}));
  plan->outputs = {factor};
  plan->has_target = true;
  plan->cache_execution_path = false;
  plan->prepare();
  Node* node = find_call(plan->root, cholesky_op);
  check(node && node->invariant_loop >= 0,
        "data Cholesky is invariant inside the inner loop");
  check(set_forward(plan->root, cholesky_op, counted_bounded_cholesky),
        "install bounded Cholesky call counter");
  const Graph graph = outer(plan, {});
  Executor retained_executor(graph), bounded(graph);
  bounded_cholesky_calls = 0;
  retained_executor.run_forward_only();
  check(bounded_cholesky_calls == 2,
        "retained Cholesky runs once per entered inner loop");
  EvalState state;
  state.no_reverse = true;
  for (int repeat = 0; repeat < 2; ++repeat) {
    bounded_cholesky_calls = 0;
    bounded.run_forward_only(state);
    check(bounded_cholesky_calls == 2,
          "nonreplayable container invariant retains its old recording path");
    const int output = graph.ops[0].out;
    check(std::memcmp(retained_executor.value_ptr(output),
                      bounded.value_ptr(output), 5 * sizeof(double)) == 0,
          "fallback restores overwritten output across loop reentry");
    close(bounded.value_ptr(output)[4], 6 * (1 + std::sqrt(3.0)),
          "fallback target uses the restored Cholesky factor");
  }
}

static int bounded_vector_calls = 0;
static std::vector<double*> bounded_fill_outputs;
static std::vector<double*> bounded_refusal_vector_outputs;
static std::vector<double*> bounded_refusal_scalar_outputs;
static void counted_bounded_vector_tanh(KernelCtx& context) {
  ++bounded_vector_calls;
  bounded_refusal_vector_outputs.push_back(context.out.data);
  find_kernel(OP_TANHV)->forward(context);
}
static void counted_bounded_vector_mul(KernelCtx& context) {
  ++bounded_vector_calls;
  bounded_refusal_vector_outputs.push_back(context.out.data);
  find_kernel(OP_MUL)->forward(context);
}
static void traced_bounded_refusal_scalar(KernelCtx& context) {
  bounded_refusal_scalar_outputs.push_back(context.out.data);
  find_kernel(OP_MUL)->forward(context);
}
static void traced_bounded_fill_tanh(KernelCtx& context) {
  bounded_fill_outputs.push_back(context.out.data);
  find_kernel(OP_TANHV)->forward(context);
}

static void bounded_forward_selection_tests() {
  for (bool repeated_alias : {false, true}) {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int input = plan->body.add_slot(4, false);
    const int output = plan->body.add_slot(4, false);
    const int snapshot = plan->body.add_slot(4, false);
    const int scaled = plan->body.add_slot(1, false);
    const int iterator = plan->body.add_slot(1, false);
    const int lower = scalar(*plan, 1), upper = scalar(*plan, 3);
    plan->fills.push_back({input, {1, 2, 3, 4}});
    plan->imports = {{theta, 0, 0, true}};
    Node work = repeated_alias ? call(*plan, OP_MUL, {input, iterator}, output)
                               : call(*plan, OP_TANHV, {input}, output);
    const int work_op = work.op;
    Node scale = call(*plan, OP_MUL, {theta, iterator}, scaled);
    const int scale_op = scale.op;
    std::vector<Node> body{std::move(work), std::move(scale), target(scaled)};
    if (repeated_alias) body.push_back(alias(snapshot, output));
    plan->root = counted(lower, upper, iterator, sequence(std::move(body)));
    plan->outputs = {repeated_alias ? snapshot : output};
    plan->has_target = true;
    plan->cache_execution_path = false;
    plan->prepare();
    Node* node = find_call(plan->root, work_op);
    check(node && (repeated_alias ? node->invariant_loop < 0
                                  : node->invariant_loop >= 0),
          "refusal cases independently isolate alias and container invariant");
    check(set_forward(plan->root, work_op,
                      repeated_alias ? counted_bounded_vector_mul
                                     : counted_bounded_vector_tanh),
          "install observable fallback counter");
    check(set_forward(plan->root, scale_op, traced_bounded_refusal_scalar),
          "install independent fallback output-address trace");
    Executor executor(outer(plan, {1}));
    executor.params_data()[0] = .25;
    EvalState state;
    state.no_reverse = true;
    for (int repeat = 0; repeat < 2; ++repeat) {
      bounded_vector_calls = 0;
      bounded_refusal_vector_outputs.clear();
      bounded_refusal_scalar_outputs.clear();
      executor.run_forward_only(state);
      check(bounded_vector_calls == (repeated_alias ? 3 : 1),
            "nonreplayable cost refusal preserves old callback counts");
      check(!bounded_refusal_vector_outputs.empty() &&
                !bounded_refusal_scalar_outputs.empty() &&
                bounded_refusal_vector_outputs[0] !=
                    bounded_refusal_scalar_outputs[0],
            "cost refusal keeps separate retained outputs instead of one "
            "temporary");
      if (repeated_alias)
        check(distinct_addresses(bounded_refusal_vector_outputs),
              "repeated container Alias refuses bounded temporary reuse");
    }
  }
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int input = scalar(*plan, .5);
    const int output = plan->body.add_slot(1, false);
    const int iterator = plan->body.add_slot(1, false);
    const int lower = scalar(*plan, 1), upper = scalar(*plan, 3);
    plan->imports = {{theta, 0, 0, true}};
    Node work = call(*plan, OP_TANHV, {input}, output);
    const int work_op = work.op;
    plan->root = counted(lower, upper, iterator,
                         sequence({std::move(work), target(theta)}));
    plan->outputs = {output};
    plan->has_target = true;
    plan->prepare();
    check(plan->cache_execution_path,
          "ordinary scalar loop keeps its default cacheable policy");
    check(set_forward(plan->root, work_op, counted_bounded_vector_tanh),
          "install cacheable scalar invariant counter");
    Executor executor(outer(plan, {1}));
    executor.params_data()[0] = .25;
    EvalState state;
    state.no_reverse = true;
    for (int repeat = 0; repeat < 2; ++repeat) {
      bounded_vector_calls = 0;
      executor.run_forward_only(state);
      check(bounded_vector_calls == (repeat == 0 ? 1 : 0),
            "cacheable no-reverse evaluation preserves warm constant replay");
    }
  }
  // An active indexed fill keeps the bounded path: the update's container
  // assignment is fused away, and only its scalar RHS is staged per write.
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int base = plan->body.add_slot(16, false);
  const int updated = plan->body.add_slot(16, false);
  const int scaled = plan->body.add_slot(1, false);
  const int rhs = plan->body.add_slot(1, false);
  const int iterator = plan->body.add_slot(1, false);
  const int lower = scalar(*plan, 1), upper = scalar(*plan, 16);
  plan->imports = {{theta, 0, 0, true}};
  Node transform = call(*plan, OP_TANHV, {scaled}, rhs);
  const int transform_op = transform.op;
  Node update =
      call(*plan, OP_SET_INDEX_DYNAMIC, {base, iterator, rhs}, updated);
  const int update_op = update.op;
  attach(*plan, update_op, single_spec(16));
  plan->root = counted(lower, upper, iterator,
                       sequence({call(*plan, OP_MUL, {theta, iterator}, scaled),
                                 std::move(transform), std::move(update),
                                 alias(base, updated)}));
  plan->outputs = {base};
  plan->prepare();
  check(find_call(plan->root, update_op)->storage == Node::InPlace,
        "positive indexed fill has no repeated container Alias");
  check(!find_call(plan->root, transform_op)->reuse_primal_output,
        "retained tanh needs its historical output primal");
  check(set_forward(plan->root, transform_op, traced_bounded_fill_tanh),
        "install indexed fill output-address trace");
  const Graph graph = bounded_outer(plan, {1});
  Executor retained_executor(graph), bounded(graph);
  retained_executor.params_data()[0] = bounded.params_data()[0] = .125;
  bounded_fill_outputs.clear();
  retained_executor.run_forward_only();
  check(bounded_fill_outputs.size() == 16 &&
            distinct_addresses(bounded_fill_outputs),
        "retained active indexed fill records per-trip output primals");
  EvalState state;
  state.no_reverse = true;
  for (int repeat = 0; repeat < 2; ++repeat) {
    bounded_fill_outputs.clear();
    bounded.run_forward_only(state);
    check(
        bounded_fill_outputs.size() == 16 && one_address(bounded_fill_outputs),
        "bounded indexed fill reuses one primal instead of reverse history");
    const int output = graph.ops[0].out;
    check(std::memcmp(retained_executor.value_ptr(output),
                      bounded.value_ptr(output), 16 * sizeof(double)) == 0,
          "bounded indexed fill preserves all matrix cells exactly");
  }
}

static void cacheable_varying_output_carry_tests() {
  // 0 varying seed, 1 data seed, 2 data overwrite, 3 Alias chain,
  // 4 ambiguous branch initialization, 5 ordinary prefix overwrite,
  // 6 ordinary loop overwrite. Every import is inactive, as in write_array.
  for (int mode = 0; mode < 7; ++mode) {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int varying = plan->body.add_slot(8, false);
    const int data = plan->body.add_slot(8, false);
    const int bridge = plan->body.add_slot(8, false);
    const int base = plan->body.add_slot(8, false);
    const int updated = plan->body.add_slot(8, false);
    const int rhs = plan->body.add_slot(1, false);
    const int iterator = plan->body.add_slot(1, false);
    const int invariant = plan->body.add_slot(1, false);
    const int constant = scalar(*plan, .5);
    const int lower = scalar(*plan, 1), upper = scalar(*plan, 3);
    plan->imports = {{theta, 0, 0, false, false},
                     {varying, 1, 0, false, false},
                     {data, 2, 0, false, true}};
    std::vector<Node> prefix;
    if (mode == 3) {
      prefix.push_back(alias(bridge, varying));
      prefix.push_back(alias(base, bridge));
    } else if (mode == 4) {
      prefix.push_back(branch(theta, alias(base, varying), alias(base, data)));
    } else {
      prefix.push_back(alias(base, mode == 1 ? data : varying));
    }
    if (mode == 2) prefix.push_back(alias(base, data));
    if (mode == 5) prefix.push_back(call(*plan, OP_ADD, {data, data}, base));
    Node invariant_call = call(*plan, OP_TANHV, {constant}, invariant);
    const int invariant_op = invariant_call.op;
    std::vector<Node> body{std::move(invariant_call)};
    if (mode == 6) body.push_back(call(*plan, OP_MUL, {data, iterator}, base));
    body.push_back(call(*plan, OP_ADD, {theta, iterator}, rhs));
    Node update =
        call(*plan, OP_SET_INDEX_DYNAMIC, {base, iterator, rhs}, updated);
    const int update_op = update.op;
    attach(*plan, update_op, single_spec(8));
    body.push_back(std::move(update));
    body.push_back(alias(base, updated));
    prefix.push_back(
        counted(lower, upper, iterator, sequence(std::move(body))));
    plan->root = sequence(std::move(prefix));
    plan->outputs = {base};
    plan->prepare();
    check(plan->cache_execution_path,
          "varying output carry test retains a cacheable plan");
    check(find_call(plan->root, update_op)->storage == Node::InPlace,
          "varying output carry is updated in place");
    check(set_forward(plan->root, invariant_op, counted_bounded_vector_tanh),
          "install cacheable carry path-selection discriminator");
    Graph graph = outer(plan, {1, 8}, {8});
    graph.forward_only = true;
    Executor executor(graph);
    const std::vector<double> fixed(8, .125);
    executor.set_values(2, fixed.data(), fixed.size());
    const bool expect_bounded = mode == 0 || mode == 3;
    for (int repeat = 0; repeat < 2; ++repeat) {
      const double theta_value = .25 * (repeat + 1);
      executor.params_data()[0] = theta_value;
      for (int i = 0; i < 8; ++i)
        executor.params_data()[i + 1] = 10 * (repeat + 1) + i;
      bounded_vector_calls = 0;
      executor.run_forward_only();
      check(
          bounded_vector_calls == (repeat == 0 || expect_bounded ? 1 : 0),
          "cacheable carry selects bounded only for unambiguous varying seed");
      const double* output = executor.value_ptr(graph.ops[0].out);
      for (int i = 0; i < 8; ++i) {
        double expected = 10 * (repeat + 1) + i;
        if (mode == 1 || mode == 2) expected = .125;
        if (mode == 5) expected = .25;
        if (mode == 6) expected = i == 2 ? theta_value + 3 : .375;
        if (mode != 6 && i < 3) expected = theta_value + i + 1;
        check(output[i] == expected,
              "cacheable carry preserves seed snapshots and indexed updates");
      }
    }
  }
}

static void forward_without_history_tests() {
  const auto compare = [](const Graph& graph, const std::vector<double>& point,
                          const char* message) {
    Executor retained_executor(graph), bounded(graph);
    std::copy(point.begin(), point.end(), retained_executor.params_data());
    std::copy(point.begin(), point.end(), bounded.params_data());
    retained_executor.run_forward_only();
    EvalState state;
    state.no_reverse = true;
    bounded.run_forward_only(state);
    for (const auto& op : graph.ops) {
      if (op.opcode != OP_LOOP) continue;
      const auto len = graph.slots[op.out].len;
      check(std::memcmp(retained_executor.value_ptr(op.out),
                        bounded.value_ptr(op.out),
                        static_cast<size_t>(len) * sizeof(double)) == 0,
            message);
    }
    // No state, history or scratch from a preceding call or clone may leak.
    Executor clone(bounded);
    clone.run_forward_only(state);
    bounded.run_forward_only(state);
    for (const auto& op : graph.ops) {
      if (op.opcode != OP_LOOP) continue;
      const auto bytes =
          static_cast<size_t>(graph.slots[op.out].len) * sizeof(double);
      check(std::memcmp(clone.value_ptr(op.out), bounded.value_ptr(op.out),
                        bytes) == 0,
            "forward-only loop clone has independent scratch");
    }
    for (double first : {-point[0], point[0]}) {
      retained_executor.params_data()[0] = first;
      bounded.params_data()[0] = first;
      retained_executor.run_forward_only();
      bounded.run_forward_only(state);
      for (const auto& op : graph.ops) {
        if (op.opcode != OP_LOOP) continue;
        check(std::memcmp(retained_executor.value_ptr(op.out),
                          bounded.value_ptr(op.out),
                          static_cast<size_t>(graph.slots[op.out].len) *
                              sizeof(double)) == 0,
              "bounded loop changed-point A-B-A has no stale state");
      }
    }
  };
  for (int trips : {0, 1, 4, 256}) {
    compare(bounded_outer(recurrence(trips)), {.1, .7},
            "bounded recurrence matches retained forward bitwise");
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int base = plan->body.add_slot(4, false);
    const int snapshot = plan->body.add_slot(4, false);
    const int updated = plan->body.add_slot(4, false);
    const int rhs = plan->body.add_slot(2, false);
    const int selectors = plan->body.add_slot(2, false);
    const int iterator = plan->body.add_slot(1, false);
    const int lower = scalar(*plan, 1), upper = scalar(*plan, trips);
    const int large = scalar(*plan, 1e16), one = scalar(*plan, 1);
    const int negative = scalar(*plan, -1e16);
    plan->fills.push_back({base, {1, 2, 3, 4}});
    plan->fills.push_back({selectors, {2, 2}});
    plan->imports = {{theta, 0, 0, true}};
    Node update =
        call(*plan, OP_SET_INDEX_DYNAMIC, {base, selectors, rhs}, updated);
    auto spec = std::make_shared<DynamicIndexSpec>();
    spec->axes = {{DynamicIndexSpec::Axis::Multi, 4, 1, 2, 0}};
    spec->selected_size = 2;
    attach(*plan, update.op, spec);
    plan->root = sequence(
        {alias(snapshot, base),
         counted(
             lower, upper, iterator,
             sequence({call(*plan, OP_CONCAT2, {theta, iterator}, rhs),
                       std::move(update), alias(base, updated), target(large),
                       target(one), target(negative), target(theta)}))});
    plan->outputs = {base, snapshot};
    plan->has_target = true;
    plan->prepare();
    compare(bounded_outer(plan), {.25, 0},
            "bounded snapshots, duplicate writes and target order match");
  }
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int base = plan->body.add_slot(4, false);
    const int selectors = plan->body.add_slot(4, false);
    const int updated = plan->body.add_slot(4, false);
    plan->imports = {{base, 0, 0, true}};
    plan->fills.push_back({selectors, {4, 3, 2, 1}});
    auto spec = std::make_shared<DynamicIndexSpec>();
    spec->axes = {{DynamicIndexSpec::Axis::Multi, 4, 1, 4, 0}};
    spec->selected_size = 4;
    Node update =
        call(*plan, OP_SET_INDEX_DYNAMIC, {base, selectors, base}, updated);
    const int update_op = update.op;
    attach(*plan, update_op, spec);
    plan->root = sequence({std::move(update), alias(base, updated)});
    plan->outputs = {base};
    plan->prepare();
    const Node* node = find_call(plan->root, update_op);
    check(node && node->storage != Node::InPlace,
          "same-base RHS refuses in-place fusion");
    compare(bounded_outer(plan, {4}), {1, 2, 3, 4},
            "bounded staged ordinary kernel preserves overlapping RHS");
  }
  for (int len : {3, 5, 7, 17, 33, 65}) {
    auto plan = std::make_shared<StructuredLoop>();
    const int mean = plan->body.add_slot(len, false);
    const int scale = plan->body.add_slot(1, false);
    const int y = plan->body.add_slot(len, false);
    const int density = plan->body.add_slot(1, false);
    const int dot = plan->body.add_slot(1, false);
    const int sum = plan->body.add_slot(1, false);
    const int lower = scalar(*plan, 1), upper = scalar(*plan, 3);
    const int iterator = plan->body.add_slot(1, false);
    std::vector<double> observed(static_cast<size_t>(len));
    std::vector<double> point(static_cast<size_t>(len) + 1);
    for (int i = 0; i < len; ++i) {
      observed[static_cast<size_t>(i)] = i % 3 == 0   ? 1e8
                                         : i % 3 == 1 ? .25
                                                      : -1e8;
      point[static_cast<size_t>(i)] = .125 * (i + 1);
    }
    point.back() = 1.25;
    plan->fills.push_back({y, observed});
    plan->imports = {{mean, 0, 0, true}, {scale, 1, 0, true}};
    Node normal = call(*plan, OP_NORMAL_LPDF, {y, mean, scale}, density);
    plan->body.ops[static_cast<size_t>(normal.op)].variant =
        DensityMode::all_active(3).byte();
    plan->root = counted(
        lower, upper, iterator,
        sequence({std::move(normal), call(*plan, OP_DOT, {y, mean}, dot),
                  call(*plan, OP_SUM_VEC, {y}, sum), target(density)}));
    plan->outputs = {density, dot, sum};
    plan->has_target = true;
    plan->prepare();
    compare(bounded_outer(plan, {len, 1}), point,
            "bounded awkward-length reduction and density scratch parity");
  }
  // Hand-built trees also exercise native control in the shipped build,
  // without relying on environment-only lowering switches.
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int counter = scalar(*plan, 0), zero = scalar(*plan, 0);
    const int one = scalar(*plan, 1), two = scalar(*plan, 2);
    const int four = scalar(*plan, 4), five = scalar(*plan, 5);
    const int next = plan->body.add_slot(1, false);
    const int positive = plan->body.add_slot(1, false);
    const int condition = plan->body.add_slot(1, false);
    const int is_two = plan->body.add_slot(1, false);
    const int is_four = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    Node positive_test = call(*plan, OP_COMPARE, {theta, zero}, positive);
    plan->body.ops[static_cast<size_t>(positive_test.op)].variant = 2;
    Node two_test = call(*plan, OP_COMPARE, {counter, two}, is_two);
    plan->body.ops[static_cast<size_t>(two_test.op)].variant = 4;
    Node four_test = call(*plan, OP_COMPARE, {counter, four}, is_four);
    plan->body.ops[static_cast<size_t>(four_test.op)].variant = 4;
    Node continue_node, break_node;
    continue_node.kind = Node::Continue;
    break_node.kind = Node::Break;
    Node loop = while_loop(
        condition, call(*plan, OP_COMPARE, {counter, five}, condition),
        sequence({call(*plan, OP_ADD, {counter, one}, next),
                  alias(counter, next), std::move(two_test),
                  branch(is_two, continue_node, sequence({})),
                  std::move(four_test),
                  branch(is_four, break_node, sequence({})), target(theta)}));
    plan->root = sequence({std::move(positive_test),
                           branch(positive, std::move(loop), sequence({}))});
    plan->outputs = {counter};
    plan->has_target = true;
    plan->prepare();
    compare(bounded_outer(plan), {.1, .7},
            "bounded while, exits and branch flips match retained bitwise");
  }
  auto retry_plan = recurrence(8);
  check(install_failure_callbacks(*retry_plan, retry_plan->root),
        "bounded failure test finds native callback");
  Executor retry(bounded_outer(retry_plan));
  retry.params_data()[0] = .1;
  retry.params_data()[1] = .7;
  EvalState state;
  state.no_reverse = true;
  fail_forward.store(true);
  check(throws<std::runtime_error>([&] { retry.run_forward_only(state); },
                                   "injected structured forward failure"),
        "bounded loop preserves callback failure");
  retry.run_forward_only(state);
  const double retried = retry.value_ptr(retry.graph().result_slot)[0];
  double gradient[2];
  check(retry.gradient(gradient) == retried,
        "bounded failure retry can transition back to differentiable work");
  {
    auto plan = std::make_shared<StructuredLoop>();
    const int theta = plan->body.add_slot(1, false);
    const int first = plan->body.add_slot(1, false);
    const int second = plan->body.add_slot(1, false);
    const int transformed = plan->body.add_slot(1, false);
    const int lower = scalar(*plan, 1), upper = scalar(*plan, 3);
    const int iterator = plan->body.add_slot(1, false);
    plan->imports = {{theta, 0, 0, true}};
    plan->root = counted(lower, upper, iterator,
                         sequence({call(*plan, OP_RNG, {}, first),
                                   call(*plan, OP_TANHV, {theta}, transformed),
                                   call(*plan, OP_RNG, {}, second),
                                   target(first), target(second)}));
    for (auto& op : plan->body.ops)
      if (op.opcode == OP_RNG)
        op.variant = static_cast<uint8_t>(ScalarRng::StdNormal);
    plan->outputs = {first, second, transformed};
    plan->has_target = true;
    plan->prepare();
    check(install_failure_callbacks(*plan, plan->root),
          "bounded RNG test finds failure callback");
    const Graph graph = bounded_outer(plan, {1});
    Executor retained_executor(graph), bounded(graph);
    retained_executor.params_data()[0] = bounded.params_data()[0] = .25;
    WaRng reference_rng(991), bounded_rng(991);
    EvalState reference_state{&reference_rng}, bounded_state{&bounded_rng};
    bounded_state.no_reverse = true;
    fail_forward.store(true);
    check(throws<std::runtime_error>(
              [&] { retained_executor.run_forward_only(reference_state); },
              "injected structured forward failure"),
          "retained RNG evaluation fails at injected source position");
    fail_forward.store(true);
    check(throws<std::runtime_error>(
              [&] { bounded.run_forward_only(bounded_state); },
              "injected structured forward failure"),
          "bounded RNG evaluation preserves error position");
    check(stan::math::std_normal_rng(reference_rng.gen()) ==
              stan::math::std_normal_rng(bounded_rng.gen()),
          "bounded failure consumes exactly preceding RNG draws");
    retained_executor.run_forward_only(reference_state);
    bounded.run_forward_only(bounded_state);
    const int output = graph.ops[0].out;
    check(
        std::memcmp(
            retained_executor.value_ptr(output), bounded.value_ptr(output),
            static_cast<size_t>(graph.slots[output].len) * sizeof(double)) == 0,
        "bounded RNG retry preserves draws and target source order");
    check(stan::math::std_normal_rng(reference_rng.gen()) ==
              stan::math::std_normal_rng(bounded_rng.gen()),
          "bounded successful evaluation preserves RNG stream position");
  }
}

// OP_COMPARE and OP_SELECT as kernel calls in a loop body. The condition
// i < theta depends on a parameter, so a recorded or replayed evaluation
// must recompute both at every point; the second select's untaken arm is
// NaN and must reach neither the value nor a gradient.
static void select_in_loop_test() {
  auto plan = std::make_shared<StructuredLoop>();
  const int theta = plan->body.add_slot(1, false);
  const int beta = plan->body.add_slot(1, false);
  const int n = plan->body.add_slot(1, false);
  const int one = scalar(*plan, 1);
  const int floor = scalar(*plan, -50);
  const int nan = scalar(*plan, std::numeric_limits<double>::quiet_NaN());
  const int iterator = plan->body.add_slot(1, false);
  const int below = plan->body.add_slot(1, false);
  const int above = plan->body.add_slot(1, false);
  const int picked = plan->body.add_slot(1, false);
  const int guarded = plan->body.add_slot(1, false);
  const int term = plan->body.add_slot(1, false);
  const int partial = plan->body.add_slot(1, false);
  const int next = plan->body.add_slot(1, false);
  const int acc = plan->body.add_slot(1, false);
  plan->fills.push_back({acc, {0}});
  plan->imports = {{theta, 0, 0, true, false},
                   {beta, 1, 0, true, false},
                   {n, 2, 0, false, true}};
  Node less = call(*plan, OP_COMPARE, {iterator, theta}, below);
  Node greater = call(*plan, OP_COMPARE, {theta, floor}, above);
  plan->body.ops[static_cast<size_t>(greater.op)].variant = 2;
  plan->root = counted(
      one, n, iterator,
      sequence({std::move(less), std::move(greater),
                call(*plan, OP_SELECT, {below, theta, beta}, picked),
                call(*plan, OP_SELECT, {above, theta, nan}, guarded),
                call(*plan, OP_MUL, {picked, iterator}, term),
                call(*plan, OP_ADD, {term, guarded}, partial),
                call(*plan, OP_ADD, {acc, partial}, next), alias(acc, next)}));
  plan->outputs = {acc};
  plan->prepare();
  Executor executor(outer(plan, {1, 1}, {1}));
  struct Point {
    double theta, value, d_theta, d_beta;
  };
  // value = sum_i (i < theta ? theta : beta) * i + n * theta, n = 4.
  const Point points[] = {
      {2.5, 21, 7, 7}, {3.5, 37, 10, 4}, {0.5, 7, 4, 10}, {2.5, 21, 7, 7}};
  for (const Point& p : points) {
    executor.value_ptr(2)[0] = 4;
    const Evaluation e = evaluate(executor, p.theta, 0.5);
    check(e.value == p.value, "select in loop value");
    check(e.gradient[0] == p.d_theta, "select in loop theta gradient");
    check(e.gradient[1] == p.d_beta, "select in loop beta gradient");
  }
}

// ---- micro-ops in the frozen stream
// ------------------------------------------ structured_micro's loop replays
// its scalar calls as micro-ops from the second evaluation of a stream (the
// backward) and the third (the forward). Every case compares bits with
// STANLI_NO_STRUCTURED_MICRO, which runs the same stream as kernel calls, and
// often with STANLI_NO_STRUCTURED_REPLAY.

// y spans both arms of `z > 0` at the points below.
static const std::vector<double> kMicroY = {-6, -3, -1.2, 0.3, 0.7, 2, 4, 7, 9};
// Unconstrained mu, log(sigma), a, c.
static const std::vector<double> kMicroPoint = {.2, 0, .3, .1};
static const std::vector<double> kMicroNearby = {.21, .01, .29, .12};
// Moves w, and so the sign of z on several trips.
static const std::vector<double> kMicroFlipped = {3, 0, .3, .1};
// c * r < -1: log1p rejects on every trip, with the guards of kMicroPoint.
static const std::vector<double> kMicroRejected = {.2, 0, .3, -2};

static CompiledModel micro_model(const std::vector<double>& y) {
  DataMap data;
  data.set_int("N", static_cast<int>(y.size()));
  data.set_real_array("y", y);
  return compile_fixture("structured_micro", std::move(data), Mode::Force);
}

static Executor micro_executor(const CompiledModel& model, const char* flag,
                               bool diagnosed = false) {
  if (flag) test_setenv(flag, "1");
  if (diagnosed) test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
  Executor executor(model.graph);
  if (flag) test_unsetenv(flag);
  if (diagnosed) test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
  model.bind(executor);
  return executor;
}

struct MicroResult {
  bool threw = false;
  std::string error;
  double value = 0;
  std::vector<double> gradient;
};

static MicroResult micro_gradient(Executor& executor,
                                  const std::vector<double>& point) {
  MicroResult result;
  std::copy(point.begin(), point.end(), executor.params_data());
  result.gradient.assign(point.size(), 0.0);
  try {
    result.value = executor.gradient(result.gradient.data());
  } catch (const std::exception& error) {
    result.threw = true;
    result.error = std::string(typeid(error).name()) + ": " + error.what();
  }
  return result;
}

static bool same_bits(const MicroResult& a, const MicroResult& b) {
  if (a.threw || b.threw) return a.threw == b.threw && a.error == b.error;
  return std::memcmp(&a.value, &b.value, sizeof(double)) == 0 &&
         a.gradient.size() == b.gradient.size() &&
         std::memcmp(a.gradient.data(), b.gradient.data(),
                     a.gradient.size() * sizeof(double)) == 0;
}

// The forward and backward fused counts of `opcode` in a micro_opcodes line
// (calls/fused/calls/fused), or {0, 0} if it is absent.
static std::pair<size_t, size_t> micro_fused(const std::string& diagnostics,
                                             const std::string& opcode) {
  const size_t at = diagnostics.find(" " + opcode + "=");
  if (at == std::string::npos) return {0, 0};
  size_t fields[4] = {};
  std::istringstream in(diagnostics.substr(at + opcode.size() + 2));
  char slash = 0;
  in >> fields[0] >> slash >> fields[1] >> slash >> fields[2] >> slash >>
      fields[3];
  return {fields[1], fields[3]};
}

static void micro_replay_parity_test() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const auto model = micro_model(kMicroY);
  check(retained(model) != nullptr, "micro fixture retains OP_LOOP");
  Executor fused = micro_executor(model, nullptr, true);
  Executor generic = micro_executor(model, "STANLI_NO_STRUCTURED_MICRO");
  Executor walked = micro_executor(model, "STANLI_NO_STRUCTURED_REPLAY");
  std::string diagnostics;
  for (const auto* point : {&kMicroPoint, &kMicroNearby, &kMicroPoint}) {
    for (int evaluation = 1; evaluation <= 5; ++evaluation) {
      stanli_test::StdoutCapture captured(stderr);
      const MicroResult a = micro_gradient(fused, *point);
      diagnostics += captured.finish();
      const MicroResult b = micro_gradient(generic, *point);
      const MicroResult c = micro_gradient(walked, *point);
      check(!a.threw, "micro parity point is valid");
      check(same_bits(a, b), "micro-ops match generic stream calls bitwise");
      check(same_bits(a, c), "micro-ops match the tree walk bitwise");
    }
  }
  check(reported_field(diagnostics, "fwd_fused=") > 0,
        "micro parity fuses forward calls");
  check(reported_field(diagnostics, "bwd_fused=") > 0,
        "micro parity fuses backward calls");
  for (const char* opcode :
       {"OP_ADD", "OP_SUB", "OP_MUL", "OP_NEG", "OP_DIV", "OP_SQUARE",
        "OP_SQRT", "OP_LOG1P", "OP_ERFC", "OP_COMPARE"}) {
    const bool fused_forward = micro_fused(diagnostics, opcode).first > 0;
    if (!fused_forward) std::printf("  opcode %s\n", opcode);
    check(fused_forward, "micro parity fuses the forward of each opcode");
  }
  for (const char* opcode : {"OP_ADD", "OP_SUB", "OP_MUL", "OP_LOG1P"}) {
    const bool fused_backward = micro_fused(diagnostics, opcode).second > 0;
    if (!fused_backward) std::printf("  opcode %s\n", opcode);
    check(fused_backward, "micro parity fuses the backward of each opcode");
  }
}

static void micro_guard_flip_test() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const auto model = micro_model(kMicroY);
  Executor fused = micro_executor(model, nullptr, true);
  Executor generic = micro_executor(model, "STANLI_NO_STRUCTURED_MICRO");
  for (int evaluation = 0; evaluation < 3; ++evaluation)
    check(same_bits(micro_gradient(fused, kMicroPoint),
                    micro_gradient(generic, kMicroPoint)),
          "guard flip warm-up matches");
  stanli_test::StdoutCapture flip_capture(stderr);
  const MicroResult flipped = micro_gradient(fused, kMicroFlipped);
  const std::string flip = flip_capture.finish();
  check(same_bits(flipped, micro_gradient(generic, kMicroFlipped)),
        "a failed fused guard records the new path");
  check(reported_field(flip, "replay=") == 0,
        "a failed fused guard does not replay");
  check(reported_field(flip, "respecialized=") == 1,
        "a failed fused guard respecializes once");
  stanli_test::StdoutCapture again_capture(stderr);
  for (int evaluation = 0; evaluation < 3; ++evaluation)
    check(same_bits(micro_gradient(fused, kMicroFlipped),
                    micro_gradient(generic, kMicroFlipped)),
          "the new stream matches after a guard flip");
  const std::string again = again_capture.finish();
  check(reported_field(again, "fwd_fused=") > 0 &&
            reported_field(again, "bwd_fused=") > 0,
        "the new stream is fused again");
}

static Kernel micro_saved_mul;
static size_t micro_mul_forwards = 0, micro_mul_backwards = 0;
static void counting_mul_forward(KernelCtx& context) {
  ++micro_mul_forwards;
  micro_saved_mul.forward(context);
}
static void counting_mul_backward(KernelCtx& context) {
  ++micro_mul_backwards;
  micro_saved_mul.backward(context);
}

// Each evaluation's MUL kernel calls, with and without micro-ops.
static void check_mul_counts(const CompiledModel& model, const char* name) {
  Executor fused = micro_executor(model, nullptr);
  Executor generic = micro_executor(model, "STANLI_NO_STRUCTURED_MICRO");
  for (int evaluation = 1; evaluation <= 5; ++evaluation) {
    micro_mul_forwards = micro_mul_backwards = 0;
    const MicroResult a = micro_gradient(fused, kMicroPoint);
    const size_t forwards = micro_mul_forwards, backwards = micro_mul_backwards;
    micro_mul_forwards = micro_mul_backwards = 0;
    const MicroResult b = micro_gradient(generic, kMicroPoint);
    check(same_bits(a, b), name);
    check(forwards > 0 && forwards == micro_mul_forwards, name);
    check(backwards > 0 && backwards == micro_mul_backwards, name);
  }
}

static void micro_swapped_kernel_test() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  micro_saved_mul = *find_kernel(OP_MUL);
  {
    // A copy of the table entry keeps fwd_micro and cached_micro; they
    // describe the old forward and backward and must not replace the calls.
    Kernel replacement = micro_saved_mul;
    replacement.forward = counting_mul_forward;
    replacement.backward = counting_mul_backward;
    ScopedKernelOverride overridden(OP_MUL, replacement);
    check_mul_counts(micro_model(kMicroY),
                     "a replaced table entry runs every MUL call");
  }
  {
    // Only the loop's nodes change; the table keeps the registered MUL.
    auto model = micro_model(kMicroY);
    auto* plan = const_cast<StructuredLoop*>(retained(model));
    size_t replaced = 0;
    for (size_t op = 0; plan && op < plan->body.ops.size(); ++op) {
      if (plan->body.ops[op].opcode != OP_MUL) continue;
      Node* node = find_call(plan->root, static_cast<int>(op));
      if (!node) continue;
      node->forward = counting_mul_forward;
      node->backward = counting_mul_backward;
      ++replaced;
    }
    check(replaced > 0, "micro fixture has MUL nodes in its loop");
    check_mul_counts(model, "replaced nodes run every MUL call");
  }
}

static void micro_exception_test() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const auto model = micro_model(kMicroY);
  Executor fused = micro_executor(model, nullptr, true);
  Executor generic = micro_executor(model, "STANLI_NO_STRUCTURED_MICRO");
  MicroResult valid;
  for (int evaluation = 0; evaluation < 3; ++evaluation)
    valid = micro_gradient(fused, kMicroPoint);
  for (int evaluation = 0; evaluation < 3; ++evaluation)
    (void)micro_gradient(generic, kMicroPoint);
  stanli_test::StdoutCapture captured(stderr);
  const MicroResult a = micro_gradient(fused, kMicroRejected);
  const std::string diagnostics = captured.finish();
  const MicroResult b = micro_gradient(generic, kMicroRejected);
  check(a.threw && b.threw, "log1p below -1 throws from the stream");
  check(a.error == b.error, "a fused log1p throws the same exception");
  check(diagnostics.find("replay=1") == std::string::npos,
        "the rejecting evaluation stops inside the replay");
  const MicroResult after = micro_gradient(fused, kMicroPoint);
  check(same_bits(after, micro_gradient(generic, kMicroPoint)),
        "the evaluation after a rejection matches");
  check(same_bits(after, valid), "the evaluation after a rejection repeats");
}

static void micro_special_values_test() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double tiny = std::numeric_limits<double>::denorm_min();
  // Finite data keeps most results finite, so a wrong operation shows; the
  // non-finite data makes infinite and NaN values and adjoints.
  const std::vector<std::vector<double>> data = {
      {0.0, -0.0, tiny, -tiny, 1e308, -1e308, -2, 3},
      {0.0, inf, -inf, nan, -nan, 1, -1}};
  const std::vector<std::vector<double>> points = {kMicroPoint,
                                                   {-0.0, 0.0, 0.0, tiny},
                                                   {1e300, -700, -1e300, -0.0},
                                                   {-1e-310, 700, 2.5, 1e-300},
                                                   {.2, 0, -tiny, inf},
                                                   {nan, 0, .3, .1}};
  for (const auto& y : data) {
    const auto model = micro_model(y);
    Executor fused = micro_executor(model, nullptr);
    Executor generic = micro_executor(model, "STANLI_NO_STRUCTURED_MICRO");
    Executor walked = micro_executor(model, "STANLI_NO_STRUCTURED_REPLAY");
    for (const auto& point : points)
      for (int evaluation = 0; evaluation < 4; ++evaluation) {
        const MicroResult a = micro_gradient(fused, point);
        check(same_bits(a, micro_gradient(generic, point)),
              "special values match generic stream calls bitwise");
        check(same_bits(a, micro_gradient(walked, point)),
              "special values match the tree walk bitwise");
      }
  }
}

static void micro_adjoint_call_and_reuse_test() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const auto model = micro_model(kMicroY);
  Executor fused = micro_executor(model, nullptr, true);
  Executor generic = micro_executor(model, "STANLI_NO_STRUCTURED_MICRO");
  std::string diagnostics;
  for (int evaluation = 0; evaluation < 4; ++evaluation) {
    stanli_test::StdoutCapture captured(stderr);
    const MicroResult a = micro_gradient(fused, kMicroNearby);
    diagnostics += captured.finish();
    check(same_bits(a, micro_gradient(generic, kMicroNearby)),
          "fused invariant chain and reused primals match");
  }
  check(reported_field(diagnostics, "reused_primal_cells=") > 0,
        "micro fixture reuses primal cells");
  check(reported_field(diagnostics, "bwd_adjoint_calls_fused=") > 0,
        "an invariant active chain replays as micro-ops");
  check(reported_field(diagnostics, "bwd_reused_primals_fused=") > 0,
        "a call with a reused primal replays as micro-ops");
}

static void micro_diagnostics_test() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const auto model = micro_model(kMicroY);
  test_setenv("STANLI_NO_STRUCTURED_MICRO", "1");
  Executor generic = diagnosed_executor(model.graph);
  test_unsetenv("STANLI_NO_STRUCTURED_MICRO");
  model.bind(generic);
  Executor fused = diagnosed_executor(model.graph);
  model.bind(fused);
  for (int evaluation = 1; evaluation <= 4; ++evaluation) {
    stanli_test::StdoutCapture a_capture(stderr);
    (void)micro_gradient(fused, kMicroPoint);
    const std::string a = a_capture.finish();
    stanli_test::StdoutCapture b_capture(stderr);
    (void)micro_gradient(generic, kMicroPoint);
    const std::string b = b_capture.finish();
    for (const char* field :
         {"replay=", "instructions=", "guards=", "cells=", "backward="})
      check(reported_field(a, field) == reported_field(b, field),
            "micro-ops keep the logical replay counts");
    check(evaluation < 2 || reported_field(a, "replay=") == 1,
          "the micro fixture replays");
  }
}

static void micro_values_only_test() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const auto model = micro_model(kMicroY);
  Executor fused = micro_executor(model, nullptr, true);
  Executor generic = micro_executor(model, "STANLI_NO_STRUCTURED_MICRO");
  std::string diagnostics;
  for (const auto* point : {&kMicroPoint, &kMicroNearby}) {
    for (int evaluation = 0; evaluation < 4; ++evaluation) {
      std::copy(point->begin(), point->end(), fused.params_data());
      std::copy(point->begin(), point->end(), generic.params_data());
      stanli_test::StdoutCapture captured(stderr);
      const double a = fused.forward_value_only();
      diagnostics += captured.finish();
      const double b = generic.forward_value_only();
      check(std::memcmp(&a, &b, sizeof(double)) == 0,
            "values-only micro-ops match bitwise");
    }
    for (int evaluation = 0; evaluation < 2; ++evaluation)
      check(same_bits(micro_gradient(fused, *point),
                      micro_gradient(generic, *point)),
            "a gradient after values-only evaluations matches");
  }
  check(reported_field(diagnostics, "fwd_fused=") > 0,
        "values-only evaluations build the micro-ops");
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--forward-without-history") {
    bounded_invariant_cholesky_test();
    bounded_forward_selection_tests();
    cacheable_varying_output_carry_tests();
    forward_without_history_tests();
    if (failures == 0)
      std::printf("test_structured_loop forward-without-history OK\n");
    return failures != 0;
  }
  const bool without_large_loops =
      argc == 2 && std::string(argv[1]) == "--without-large-loops";
  const bool large_loop_case =
      argc == 3 && std::string(argv[1]) == "--large-loop-case";
  if (argc != 1 && !without_large_loops && !large_loop_case) {
    std::fprintf(stderr,
                 "usage: test_structured_loop [--forward-without-history | "
                 "--without-large-loops | --large-loop-case "
                 "recursion|refused|sized|scratch]\n");
    return 2;
  }
  // This suite exercises retained plans, including their automatic selector.
  // Whole-program specialization has its own differential tests in test_lower.
  test_setenv("STANLI_BOUNDED_SPECIALIZATION", "0");
  test_setenv("STANLI_REGION_MAP", "0");
  test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
  test_unsetenv("STANLI_STRUCTURED_FRAMES");
  test_setenv("STANLI_STRUCTURED_CHECK_REMAP", "1");
  if (large_loop_case) {
    for (const auto& test : large_loop_cases) {
      if (test.name != std::string(argv[2])) continue;
      test.run();
      if (failures == 0)
        std::printf("test_structured_loop large %s OK\n", test.name);
      return failures != 0;
    }
    std::fprintf(stderr, "unknown large-loop case: %s\n", argv[2]);
    return 2;
  }
  if (std::getenv("STANLI_FUZZ_SEEDS")) {
    data_loop_memo_fuzz_tests();
    return failures != 0;
  }
  if (std::getenv("STANLI_INSTANCE_FUZZ_SEEDS")) {
    frame_instance_fuzz_tests();
    return failures != 0;
  }
  transient_classification_tests();
  bounded_invariant_cholesky_test();
  bounded_forward_selection_tests();
  cacheable_varying_output_carry_tests();
  forward_without_history_tests();
  invariant_active_reuse_tests();
  invariant_gradient_order_test();
  unit_seed_density_in_loop_test();
  select_in_loop_test();
  for (const char* flag :
       {"STANLI_NO_STRUCTURED_REPLAY", "STANLI_STRUCTURED_FRAMES"}) {
    test_setenv(flag, "1");
    select_in_loop_test();
    invariant_active_reuse_tests();
    invariant_gradient_order_test();
    transitive_invariance_tests();
    transitive_active_chain_test();
    test_unsetenv(flag);
  }
  micro_replay_parity_test();
  micro_guard_flip_test();
  micro_swapped_kernel_test();
  micro_exception_test();
  micro_special_values_test();
  micro_adjoint_call_and_reuse_test();
  micro_diagnostics_test();
  micro_values_only_test();
  inplace_import_base_tests();
  inplace_promotion_tests();
  inplace_duplicate_position_tests();
  inplace_lifo_undo_tests();
  runtime_trip_tests();
  import_reference_tests();
  forced_control_tests();
  iterator_history_tests();
  primal_retention_tests();
  scalar_index_tests();
  integer_result_tests();
  loop_invariant_reuse_tests();
  transitive_invariance_tests();
  transitive_active_chain_test();
  control_tests();
  iterator_cell_tests();
  concurrency_tests();
  failure_tests();
  refusal_tests();
  automatic_policy_tests();
  loop_carry_tests();
  if (!without_large_loops)
    for (const auto& test : large_loop_cases) test.run();
  region_range_cache_tests();
  row_index_tests();
  prefer_parent_tests();
  direct_index_lowering_tests();
  runtime_local_shape_tests();
  ragged_linspaced_tests();
  ragged_matvec_tests();
  ragged_square_matvec_tests();
  ragged_square_matvec_mismatch_tests();
  udf_local_capacity_tests();
  zero_length_matrix_udf_tests();
  sequence_local_tests();
  ambiguous_return_shape_tests();
  runtime_slice_tests();
  runtime_index_tests();
  memo_tests();
  trace_tests();
  for_trace_tests();
  memo_release_tests();
  replay_parity_tests();
  replay_guard_flip_tests();
  selector_guard_tests();
  import_activity_independence_tests();
  transient_constancy_toggle_tests();
  inplace_constant_base_tests();
  mixed_cell_replay_tests();
  frame_program_tests();
  frame_layout_tests();
  frame_clone_tests();
  compiled_recording_tests();
  data_recording_tests();
  data_branch_entry_tests();
  conditional_data_recording_tests();
  mutable_data_recording_tests();
  prepared_index_tests();
  prepared_index_failure_tests();
  prepared_iterator_tests();
  recording_shape_tests();
  data_loop_memo_basic_tests();
  data_loop_memo_structure_tests();
  data_loop_memo_order_tests();
  data_loop_memo_retry_tests();
  data_loop_memo_carry_tests();
  data_loop_memo_sibling_tests();
  data_loop_memo_memory_tests();
  data_loop_memo_setup_scan_tests();
  data_loop_memo_fuzz_tests();
  frame_instance_tests();
  frame_instance_fuzz_tests();
  test_unsetenv("STANLI_STRUCTURED_LOOPS");
  test_unsetenv("STANLI_NO_STRUCTURED_DIRECT_INDEX_INPUTS");
  if (failures == 0) std::printf("test_structured_loop OK\n");
  return failures != 0;
}
