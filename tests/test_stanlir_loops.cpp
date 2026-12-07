// The StanLIR loop engine (stanlir_lower_loop.cpp) on hand-built plans and on
// a compiled Kalman filter.
//
// Most cases drive a LoopEngine directly with explicit LoopLowerOptions, so
// they run in builds without developer switches. Each plan runs with the
// data-only table pass and native scalars on and off; the four programs must
// agree bit for bit, and the gradient must agree with central finite
// differences. The compiled fixture is also compared with the same model
// unrolled into the flat graph.
//
// The engines use the default runner with JitMode::Force, so wherever the
// Cranelift JIT is available every plan also runs as native code, and
// check_plan compares it bit for bit with an explicit InterpLoopRunner.
#include "env_helpers.hpp"
#include "stdout_capture.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/graph.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_lower_loop.hpp>
#include <stanli/structured_loop.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace stanli;
using Node = StructuredLoop::Node;
using ir::InterpLoopRunner;
using ir::JitMode;
using ir::JitRunner;
using ir::LoopEngine;
using ir::LoopLowerOptions;
using ir::LoopProgram;
using ir::LoopProgramKind;
using ir::LoopTableMode;

static int failures = 0;

static void check(bool ok, const std::string& name) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", name.c_str());
  }
}

// ---------------------------------------------------------------------------
// Plan builders

static Node sequence(std::vector<Node> children) {
  Node node;
  node.children = std::move(children);
  return node;
}

static Node call(StructuredLoop& plan, uint16_t opcode,
                 std::initializer_list<int> inputs, int output,
                 uint8_t variant = 0) {
  Node node;
  node.kind = Node::KernelCall;
  node.op = plan.body.add_op(opcode, inputs, output);
  plan.body.ops[static_cast<size_t>(node.op)].variant = variant;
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

static Node counted(int lower, int upper, int iterator, Node body) {
  Node node;
  node.kind = Node::For;
  node.lower = lower;
  node.upper = upper;
  node.iterator = iterator;
  node.children.push_back(std::move(body));
  return node;
}

static Node branch(int condition, Node yes, Node no = sequence({})) {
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

static Node flow(Node::Kind kind) {
  Node node;
  node.kind = kind;
  return node;
}

// OP_COMPARE variants: 0 <, 1 <=, 2 >, 3 >=, 4 ==, 5 !=.
enum Cmp : uint8_t { kLt = 0, kLe = 1, kGt = 2, kGe = 3, kEq = 4, kNe = 5 };

struct Builder {
  std::shared_ptr<StructuredLoop> plan = std::make_shared<StructuredLoop>();
  std::vector<int64_t> input_lens;
  std::vector<bool> input_params;

  StructuredLoop& p() { return *plan; }
  int slot(int64_t len = 1) { return plan->body.add_slot(len, false); }
  int constant(double value) {
    const int s = slot();
    plan->fills.push_back({s, {value}});
    return s;
  }
  int constant(std::vector<double> values) {
    const int s = slot(static_cast<int64_t>(values.size()));
    plan->fills.push_back({s, std::move(values)});
    return s;
  }
  // An import of a whole graph input.
  int param(int64_t len = 1) { return import(len, true); }
  int data(int64_t len = 1) { return import(len, false); }
  int import(int64_t len, bool active) {
    const int s = slot(len);
    const int input = static_cast<int>(input_lens.size());
    plan->imports.push_back({s, input, 0, active, !active});
    input_lens.push_back(len);
    input_params.push_back(active);
    return s;
  }
  Node op(uint16_t opcode, std::initializer_list<int> inputs, int output,
          uint8_t variant = 0) {
    return call(*plan, opcode, inputs, output, variant);
  }
  // x[i], 1-based, for a vector x of `extent` cells.
  Node read(int x, int64_t extent, int i, int output) {
    Node n = call(*plan, OP_INDEX_DYNAMIC, {x, i}, output);
    auto spec = std::make_shared<DynamicIndexSpec>();
    spec->axes = {{DynamicIndexSpec::Axis::Single, extent, 1, 1, 0}};
    spec->selected_size = 1;
    plan->body.ops[static_cast<size_t>(n.op)].udata = spec.get();
    plan->body.udata_pool.push_back(std::move(spec));
    return n;
  }
  // x[i] = v, written into `output`.
  Node write(int x, int64_t extent, int i, int v, int output) {
    Node n = call(*plan, OP_SET_INDEX_DYNAMIC, {x, i, v}, output);
    auto spec = std::make_shared<DynamicIndexSpec>();
    spec->axes = {{DynamicIndexSpec::Axis::Single, extent, 1, 1, 0}};
    spec->selected_size = 1;
    plan->body.ops[static_cast<size_t>(n.op)].udata = spec.get();
    plan->body.udata_pool.push_back(std::move(spec));
    return n;
  }
  std::shared_ptr<StructuredLoop> finish(Node root) {
    plan->root = std::move(root);
    plan->prepare();
    return plan;
  }
};

// ---------------------------------------------------------------------------
// Driving a LoopEngine

struct Result {
  bool threw = false;
  std::string error;
  std::vector<double> out;   // the outputs, then the target
  double objective = 0;      // sum of weight[i] * out[i]
  std::vector<double> grad;  // d objective / d params, inputs in order
};

static double weight(size_t i) { return 1.0 + 0.25 * static_cast<double>(i); }

class Harness {
 public:
  Harness(std::shared_ptr<StructuredLoop> plan, std::vector<int64_t> lens,
          std::vector<bool> params, LoopLowerOptions options,
          std::unique_ptr<ir::LoopRunner> runner = nullptr)
      : plan_(std::move(plan)),
        lens_(std::move(lens)),
        params_(std::move(params)),
        engine_(*plan_, options, std::move(runner)) {}

  LoopEngine& engine() { return engine_; }

  int64_t out_len() const {
    int64_t n = plan_->has_target ? 1 : 0;
    for (int s : plan_->outputs) n += plan_->body.slots[(size_t)s].len;
    return n;
  }

  // One evaluation. `mode` 0 is a gradient, 1 values only, 2 no reverse.
  Result run(const std::vector<std::vector<double>>& inputs, int mode = 0) {
    Result r;
    r.out.assign((size_t)out_len(), 0.0);
    KernelCtx ctx;
    std::vector<std::vector<double>> in = inputs;
    for (size_t k = 0; k < in.size(); ++k)
      ctx.in[k] = Desc{in[k].data(), (int64_t)in[k].size()};
    ctx.n_in = (int)in.size();
    ctx.out = Desc{r.out.data(), (int64_t)r.out.size()};
    ctx.udata = plan_.get();
    ctx.state = &engine_;
    EvalState state;
    state.values_only = mode == 1;
    state.no_reverse = mode != 0;
    ctx.eval_state = mode == 0 ? nullptr : &state;
    try {
      engine_.forward(ctx);
      for (size_t i = 0; i < r.out.size(); ++i)
        r.objective += weight(i) * r.out[i];
      if (mode != 0) return r;
      std::vector<double> seeds(r.out.size());
      for (size_t i = 0; i < seeds.size(); ++i) seeds[i] = weight(i);
      std::vector<std::vector<double>> adj(in.size());
      for (size_t k = 0; k < in.size(); ++k)
        if (params_[k]) {
          adj[k].assign(in[k].size(), 0.0);
          ctx.in_adj[k] = Desc{adj[k].data(), (int64_t)adj[k].size()};
        }
      ctx.out_adj_vec = Desc{seeds.data(), (int64_t)seeds.size()};
      ctx.out_adj = seeds.empty() ? 0.0 : seeds[0];
      engine_.backward(ctx);
      for (size_t k = 0; k < in.size(); ++k)
        if (params_[k])
          r.grad.insert(r.grad.end(), adj[k].begin(), adj[k].end());
    } catch (const std::exception& e) {
      r.threw = true;
      r.error = e.what();
    }
    return r;
  }

 private:
  std::shared_ptr<StructuredLoop> plan_;
  std::vector<int64_t> lens_;
  std::vector<bool> params_;
  LoopEngine engine_;
};

static LoopLowerOptions options(bool tables, bool native) {
  LoopLowerOptions o;
  o.data_tables = tables;
  o.native_scalars = native;
  o.jit.mode = JitMode::Force;
  o.jit.count_runs = true;
  return o;
}

// Whether an engine with options() runs native code: the JIT is built in,
// the process may map executable memory, and STANLI_DISABLE_JIT is unset.
static bool expect_jit() {
  ir::JitPolicy policy;
  policy.mode = JitMode::Force;
  policy.apply_env();
  return policy.mode != JitMode::Off && ir::jit_available();
}

static std::unique_ptr<ir::LoopRunner> interp_runner() {
  return std::make_unique<InterpLoopRunner>();
}

static bool same_bits(double a, double b) {
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}
static bool same_bits(const std::vector<double>& a,
                      const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}
static bool same(const Result& a, const Result& b) {
  if (a.threw || b.threw) return a.threw == b.threw && a.error == b.error;
  return same_bits(a.out, b.out) && same_bits(a.grad, b.grad);
}

static void print(const char* label, const Result& r) {
  std::printf("  %s:%s%s", label, r.threw ? " threw " : "",
              r.threw ? r.error.c_str() : "");
  for (double v : r.out) std::printf(" %.17g", v);
  std::printf(" |");
  for (double g : r.grad) std::printf(" %.17g", g);
  std::printf("\n");
}

// The positions of the parameter inputs in `inputs`, flattened as the
// gradient is.
static std::vector<std::pair<size_t, size_t>> param_cells(const Builder& b) {
  std::vector<std::pair<size_t, size_t>> cells;
  for (size_t k = 0; k < b.input_lens.size(); ++k)
    if (b.input_params[k])
      for (int64_t i = 0; i < b.input_lens[k]; ++i)
        cells.push_back({k, (size_t)i});
  return cells;
}

struct CaseOptions {
  bool finite_differences = true;
  bool expect_tables = false;  // the table pass must be on
  bool expect_native = false;  // some calls must become native ops
};

// Runs `points` through the four programs of the plan and checks that they
// agree bit for bit, that values-only and no-reverse forwards give the same
// outputs, that the gradient matches central differences, and that a second
// pass over the points repeats the first.
static void check_plan(
    const std::string& name, const Builder& b,
    const std::vector<std::vector<std::vector<double>>>& points,
    CaseOptions co = {}) {
  std::vector<std::unique_ptr<Harness>> hs;
  for (bool tables : {true, false})
    for (bool native : {true, false})
      hs.push_back(std::make_unique<Harness>(
          b.plan, b.input_lens, b.input_params, options(tables, native)));
  // The reference: the interpreter, with both passes on.
  hs.push_back(std::make_unique<Harness>(b.plan, b.input_lens, b.input_params,
                                         options(true, true), interp_runner()));
  const auto cells = param_cells(b);
  for (int pass = 0; pass < 2; ++pass)
    for (size_t p = 0; p < points.size(); ++p) {
      const auto& point = points[p];
      const std::string at = name + " point " + std::to_string(p);
      const Result base = hs[0]->run(point);
      check(!base.threw, at + " evaluates: " + base.error);
      for (size_t h = 1; h < 4; ++h) {
        const Result other = hs[h]->run(point);
        if (!same(base, other)) {
          print("tables+native", base);
          print(h == 1 ? "tables" : h == 2 ? "native" : "plain", other);
        }
        check(same(base, other),
              at + ": tables and native scalars change no bits (program " +
                  std::to_string(h) + ")");
      }
      const Result interp = hs[4]->run(point);
      if (!same(base, interp)) {
        print("runner", base);
        print("interp", interp);
      }
      check(same(base, interp),
            at + ": the default runner matches the interpreter bit for bit");
      for (int mode : {1, 2}) {
        const Result primal = hs[0]->run(point, mode);
        check(same_bits(primal.out, base.out),
              at + (mode == 1 ? ": values-only" : ": no-reverse") +
                  " forward matches the gradient's");
        check(same_bits(hs[4]->run(point, mode).out, primal.out),
              at + ": the interpreter's primal forward matches");
      }
      if (!co.finite_differences || pass > 0 || base.threw) continue;
      for (size_t c = 0; c < cells.size(); ++c) {
        auto plus = point, minus = point;
        double& x = plus[cells[c].first][cells[c].second];
        const double h = 1e-6 * std::max(1.0, std::fabs(x));
        x += h;
        minus[cells[c].first][cells[c].second] -= h;
        const double fd =
            (hs[3]->run(plus, 1).objective - hs[3]->run(minus, 1).objective) /
            (2 * h);
        const double g = base.grad[c];
        const bool ok = std::fabs(fd - g) <= 1e-6 * std::max(1.0, std::fabs(g));
        if (!ok) std::printf("  cell %zu: fd %.12g ad %.12g\n", c, fd, g);
        check(ok, at + ": gradient matches finite differences");
      }
    }
  const LoopProgram* prog = hs[0]->engine().program(LoopProgramKind::Gradient);
  check(prog != nullptr, name + " builds a gradient program");
  if (!prog) return;
  check(hs[4]->engine().jit(LoopProgramKind::Gradient) == nullptr,
        name + ": an explicit InterpLoopRunner compiles nothing");
  if (expect_jit())
    for (size_t h = 0; h < 4; ++h) {
      const JitRunner* jit = hs[h]->engine().jit(LoopProgramKind::Gradient);
      if (jit && !jit->compiled())
        std::printf("  jit fallback: %s\n", jit->fallback().c_str());
      check(jit && jit->compiled() && jit->jit_runs() > 0,
            name + ": the gradient program runs as native code (program " +
                std::to_string(h) + ")");
    }
  if (co.expect_tables) {
    if (prog->tables.mode != LoopTableMode::Tables)
      std::printf("  fallback %s\n",
                  prog->tables.fallback ? prog->tables.fallback : "none");
    check(prog->tables.mode == LoopTableMode::Tables &&
              prog->tables.data_only_calls > 0,
          name + " computes data-only calls ahead");
  }
  if (co.expect_native)
    check(prog->native_ops > 0, name + " lowers scalar calls to native ops");
  const LoopProgram* off = hs[3]->engine().program(LoopProgramKind::Gradient);
  check(off && off->tables.mode == LoopTableMode::Off && off->native_ops == 0,
        name + " honours the options that turn both passes off");
}

// ---------------------------------------------------------------------------
// Control flow

// sum over t in 1:T, i in lo:t of (theta * x[i])^2, with lo a data import.
// The inner bounds change with the outer iterator, and both depend only on
// data, so the table pass computes the reads of x ahead.
static void for_bounds_tests() {
  for (bool param_bound : {false, true}) {
    Builder b;
    const int theta = b.param();
    const int x = b.data(6);
    const int lo = b.data();
    const int one = b.constant(1), four = b.constant(4), five = b.constant(5);
    const int t = b.slot(), i = b.slot(), xi = b.slot(), term = b.slot(),
              sq = b.slot();
    int upper = t;
    std::vector<Node> head;
    if (param_bound) {
      // The inner upper bound is 4 or 5 depending on the sign of theta, so
      // the inner loop's control depends on a parameter.
      const int positive = b.slot();
      upper = b.slot();
      head.push_back(b.op(OP_COMPARE, {theta, one}, positive, kLt));
      head.push_back(b.op(OP_SELECT, {positive, four, five}, upper));
    }
    Node inner =
        counted(lo, upper, i,
                sequence({b.read(x, 6, i, xi), b.op(OP_MUL, {theta, xi}, term),
                          b.op(OP_MUL, {term, term}, sq), target(sq)}));
    head.push_back(std::move(inner));
    b.p().has_target = true;
    b.finish(counted(one, five, t, sequence(std::move(head))));
    const std::vector<double> xs = {.5, -1, 1.5, 2, -.25, .75};
    check_plan(
        param_bound ? "for with a parameter bound" : "for with data bounds", b,
        {{{.3}, xs, {1}}, {{-.7}, xs, {2}}, {{1.4}, xs, {1}}},
        {true, !param_bound, true});
  }
}

// A data-controlled while that walks x and a parameter-controlled while that
// halves a value until it falls below theta.
static void while_tests() {
  {
    Builder b;
    const int theta = b.param();
    const int x = b.data(5);
    const int one = b.constant(1), five = b.constant(5), zero = b.constant(0);
    const int i = b.slot(), next = b.slot(), more = b.slot(), xi = b.slot(),
              term = b.slot(), acc = b.slot(), acc_next = b.slot();
    b.p().outputs = {acc};
    b.finish(sequence(
        {alias(i, one), alias(acc, zero),
         while_loop(
             more, sequence({b.op(OP_COMPARE, {i, five}, more, kLe)}),
             sequence({b.read(x, 5, i, xi), b.op(OP_MUL, {theta, xi}, term),
                       b.op(OP_MUL, {term, acc}, acc_next),
                       b.op(OP_ADD, {acc_next, term}, acc),
                       b.op(OP_ADD, {i, one}, next), alias(i, next)}))}));
    check_plan("data-controlled while", b,
               {{{.3}, {1, 2, -1, .5, 3}}, {{-1.2}, {1, 2, -1, .5, 3}}});
  }
  {
    Builder b;
    const int theta = b.param();
    const int scale = b.data();
    const int half = b.constant(.5);
    const int v = b.slot(), more = b.slot(), next = b.slot(), sq = b.slot();
    b.p().outputs = {v};
    b.p().has_target = true;
    b.finish(sequence(
        {alias(v, scale),
         while_loop(more, sequence({b.op(OP_COMPARE, {theta, v}, more, kLt)}),
                    sequence({b.op(OP_MUL, {v, half}, next), alias(v, next),
                              b.op(OP_MUL, {v, theta}, sq), target(sq)}))}));
    check_plan("parameter-controlled while", b,
               {{{.3}, {10}}, {{1.7}, {10}}, {{.05}, {3}}});
  }
}

// for i in 1:N: skip negative x[i] (a data continue), stop once the running
// sum passes a parameter threshold (a parameter break), else add theta*x[i].
// Nested in an outer loop, so a break leaves only the inner loop.
static void break_continue_tests() {
  Builder b;
  const int theta = b.param();
  const int limit = b.param();
  const int x = b.data(6);
  const int one = b.constant(1), two = b.constant(2), six = b.constant(6),
            zero = b.constant(0);
  const int t = b.slot(), i = b.slot(), xi = b.slot(), negative = b.slot(),
            over = b.slot(), term = b.slot(), acc = b.slot(),
            acc_next = b.slot(), sq = b.slot();
  b.p().has_target = true;
  b.finish(counted(
      one, two, t,
      sequence({alias(acc, zero),
                counted(one, six, i,
                        sequence({b.read(x, 6, i, xi),
                                  b.op(OP_COMPARE, {xi, zero}, negative, kLt),
                                  branch(negative, flow(Node::Continue)),
                                  b.op(OP_COMPARE, {acc, limit}, over, kGt),
                                  branch(over, flow(Node::Break)),
                                  b.op(OP_MUL, {theta, xi}, term),
                                  b.op(OP_ADD, {acc, term}, acc_next),
                                  alias(acc, acc_next)})),
                b.op(OP_MUL, {acc, acc}, sq), target(sq)})));
  const std::vector<double> xs = {1, -2, 2, 3, -1, 4};
  check_plan("break and continue", b,
             {{{.5}, {2.2}, xs},
              {{.5}, {100}, xs},
              {{-.4}, {.1}, xs},
              {{1.1}, {3.7}, xs}});
}

// A data branch inside a parameter branch inside a data loop inside a
// parameter-bounded loop, with a carried value that each level updates.
static void nesting_tests() {
  Builder b;
  const int theta = b.param();
  const int x = b.data(4);
  const int one = b.constant(1), three = b.constant(3), four = b.constant(4),
            zero = b.constant(0), half = b.constant(.5);
  const int t = b.slot(), i = b.slot(), xi = b.slot(), up = b.slot(),
            positive = b.slot(), outer_hi = b.slot(), pick = b.slot(),
            term = b.slot(), acc = b.slot(), next = b.slot(), halved = b.slot(),
            lowered = b.slot(), scaled = b.slot();
  b.p().outputs = {acc};
  b.p().has_target = true;
  b.finish(sequence(
      {alias(acc, zero), b.op(OP_COMPARE, {theta, zero}, positive, kGt),
       b.op(OP_SELECT, {positive, three, four}, outer_hi),
       counted(
           one, outer_hi, t,
           counted(
               one, four, i,
               sequence(
                   {b.read(x, 4, i, xi), b.op(OP_COMPARE, {xi, half}, up, kGt),
                    branch(positive,
                           branch(up,
                                  sequence({b.op(OP_MUL, {theta, xi}, term),
                                            b.op(OP_ADD, {acc, term}, next),
                                            alias(acc, next)}),
                                  sequence({b.op(OP_MUL, {acc, half}, halved),
                                            alias(acc, halved)})),
                           sequence({b.op(OP_SUB, {acc, xi}, lowered),
                                     alias(acc, lowered)})),
                    b.op(OP_MUL, {acc, theta}, scaled), target(scaled),
                    b.op(OP_SELECT, {up, xi, theta}, pick), target(pick)}))),
       target(acc)}));
  check_plan("nested control", b,
             {{{.6}, {1, .2, .9, -1}}, {{-.6}, {1, .2, .9, -1}}});
}

// ---------------------------------------------------------------------------
// Scalars

// select(c, -0.0, theta): the selected -0.0 keeps its sign through an output,
// in native and kernel form, and only the selected input gets an adjoint.
static void select_signed_zero_tests() {
  Builder b;
  const int theta = b.param();
  const int flag = b.data();
  const int negative_zero = b.constant(-0.0), zero = b.constant(0);
  const int c = b.slot(), y = b.slot(), z = b.slot();
  b.p().outputs = {y, z};
  b.finish(sequence({b.op(OP_COMPARE, {flag, zero}, c, kNe),
                     b.op(OP_SELECT, {c, negative_zero, theta}, y),
                     b.op(OP_NEG, {y}, z)}));
  for (bool native : {true, false}) {
    Harness h(b.plan, b.input_lens, b.input_params, options(true, native));
    const Result on = h.run({{2.5}, {1}});
    check(!on.threw && same_bits(on.out[0], -0.0) && same_bits(on.out[1], 0.0),
          "select keeps a selected -0.0 and its negation");
    check(same_bits(on.grad[0], 0.0),
          "an unselected parameter gets a +0.0 adjoint");
    const Result off = h.run({{2.5}, {0}});
    check(!off.threw && off.out[0] == 2.5 && off.grad[0] == 1 - 1.25,
          "select passes the selected parameter's adjoint");
  }
  check_plan("select with -0.0", b, {{{2.5}, {1}}, {{-3}, {0}}});
}

// A native scalar must keep the exact bits of the kernel on values that
// round: a sum of terms of very different size, products that underflow,
// and comparisons on -0.0.
static void native_rounding_tests() {
  Builder b;
  const int theta = b.param();
  const int x = b.data(5);
  const int one = b.constant(1), five = b.constant(5), zero = b.constant(-0.0);
  const int i = b.slot(), xi = b.slot(), p = b.slot(), s = b.slot(),
            d = b.slot(), n = b.slot(), c = b.slot(), y = b.slot(),
            acc = b.slot(), next = b.slot();
  b.p().outputs = {acc};
  b.p().has_target = true;
  b.finish(sequence(
      {alias(acc, zero),
       counted(
           one, five, i,
           sequence({b.read(x, 5, i, xi), b.op(OP_MUL, {theta, xi}, p),
                     b.op(OP_ADD, {p, acc}, s), b.op(OP_SUB, {s, xi}, d),
                     b.op(OP_NEG, {d}, n), b.op(OP_COMPARE, {n, zero}, c, kGe),
                     b.op(OP_SELECT, {c, n, p}, y), target(y),
                     b.op(OP_ADD, {acc, d}, next), alias(acc, next)}))}));
  const std::vector<double> xs = {1e300, -1e-300, 3.0000000000000004, 1e-17,
                                  -0.0};
  check_plan("native rounding", b, {{{1e-10}, xs}, {{-7.5}, xs}, {{0.0}, xs}},
             {false, false, true});
}

// ---------------------------------------------------------------------------
// Activity

// acc starts from data and stays inactive on trips where a data flag is off;
// on the others it takes theta * x[i]. The If joins an active and an
// inactive value, and the loop head joins them again.
static void dual_activity_tests() {
  Builder b;
  const int theta = b.param();
  const int x = b.data(5), flags = b.data(5), start = b.data();
  const int one = b.constant(1), five = b.constant(5), zero = b.constant(0);
  const int i = b.slot(), xi = b.slot(), fi = b.slot(), on = b.slot(),
            acc = b.slot(), scaled = b.slot(), shifted = b.slot(),
            sq = b.slot();
  b.p().outputs = {acc};
  b.p().has_target = true;
  b.finish(sequence(
      {alias(acc, start),
       counted(one, five, i,
               sequence({b.read(x, 5, i, xi), b.read(flags, 5, i, fi),
                         b.op(OP_COMPARE, {fi, zero}, on, kNe),
                         branch(on,
                                sequence({b.op(OP_MUL, {theta, xi}, scaled),
                                          alias(acc, scaled)}),
                                sequence({b.op(OP_ADD, {xi, acc}, shifted),
                                          alias(acc, shifted)})),
                         b.op(OP_MUL, {acc, acc}, sq), target(sq)}))}));
  const std::vector<double> xs = {1, 2, 3, 4, 5};
  check_plan("dual activity", b,
             {{{.7}, xs, {0, 1, 0, 0, 1}, {3}},
              {{.7}, xs, {1, 0, 0, 0, 0}, {3}},
              {{.7}, xs, {0, 0, 0, 0, 0}, {3}}},
             {true, true, false});
  // With every flag off, theta never reaches the result.
  Harness h(b.plan, b.input_lens, b.input_params, options(true, true));
  const Result r = h.run({{.7}, xs, {0, 0, 0, 0, 0}, {3}});
  check(!r.threw && r.grad.size() == 1 && same_bits(r.grad[0], 0.0),
        "an inactive path leaves a zero gradient");
}

// ---------------------------------------------------------------------------
// Kernel calls: scratch and primal reads

static int scratch_mismatches = 0;
static int primal_reads_mode = 0;  // 0: none read, 1: all read

static int64_t square_scratch(const Op&, const Slot*) { return 2; }
static void square_forward(KernelCtx& c) {
  const double x = c.in[0].data[0];
  c.scratch[0] = x;
  c.scratch[1] = 2 * x;
  c.out.data[0] = x * x;
}
static void square_backward(KernelCtx& c) {
  if (primal_reads_mode == 1 && c.scratch[0] != c.in[0].data[0])
    ++scratch_mismatches;
  if (c.in_adj[0].data) c.in_adj[0].data[0] += c.out_adj * c.scratch[1];
}
static BackwardPrimalReads square_reads(uint8_t) {
  BackwardPrimalReads r;
  if (primal_reads_mode == 0) {
    r.input_mask = 0;
    r.output_mask = 0;
  }
  return r;
}

struct ScopedKernel {
  uint16_t opcode;
  Kernel saved;
  ScopedKernel(uint16_t op, Kernel replacement)
      : opcode(op), saved(*find_kernel(op)) {
    kernel(op) = replacement;
  }
  ~ScopedKernel() { kernel(opcode) = saved; }
};

// A kernel with scratch in a loop: the backward of each trip must see the
// scratch of its own forward, and the tape must hold only the primals that
// the kernel's primal_reads declares.
static void scratch_and_primal_reads_tests() {
  int64_t tape[2] = {0, 0};
  for (int mode : {0, 1}) {
    primal_reads_mode = mode;
    scratch_mismatches = 0;
    Kernel replacement = *find_kernel(OP_SQUARE);
    replacement.forward = square_forward;
    replacement.backward = square_backward;
    replacement.scratch_size = square_scratch;
    replacement.primal_reads = square_reads;
    ScopedKernel scoped(OP_SQUARE, replacement);
    Builder b;
    const int theta = b.param();
    const int x = b.data(8);
    const int one = b.constant(1), eight = b.constant(8);
    const int i = b.slot(), xi = b.slot(), p = b.slot(), sq = b.slot();
    b.p().has_target = true;
    b.finish(
        counted(one, eight, i,
                sequence({b.read(x, 8, i, xi), b.op(OP_MUL, {theta, xi}, p),
                          b.op(OP_SQUARE, {p}, sq), target(sq)})));
    const std::vector<double> xs = {1, -2, 3, .5, -1, 2, 4, -.5};
    Harness h(b.plan, b.input_lens, b.input_params, options(true, true));
    const Result r = h.run({{.75}, xs});
    double expected = 0, value = 0;
    for (double v : xs) {
      expected += 2 * .75 * v * v;
      value += (.75 * v) * (.75 * v);
    }
    check(!r.threw && std::fabs(r.out[0] - value) <= 1e-12 * value &&
              std::fabs(r.grad[0] - expected) <= 1e-12 * expected,
          "a scratch kernel in a loop gives the right value and gradient");
    check(scratch_mismatches == 0,
          "each backward sees the scratch of its own trip");
    tape[mode] = h.engine().last_tape_doubles();
  }
  check(tape[0] > 0 && tape[0] < tape[1],
        "the tape keeps only the primals that primal_reads declares");
}

// ---------------------------------------------------------------------------
// The data-only table pass

// A matrix-free version of ctsem's bookkeeping: per-subject row ranges and
// time steps from data, a data-only running index into the rows, and a
// parameter-dependent state that each row updates in place.
static void table_pass_tests() {
  Builder b;
  const int theta = b.param(), noise = b.param();
  const int first = b.data(3), last = b.data(3), y = b.data(9), dt = b.data(9);
  const int one = b.constant(1), three = b.constant(3), zero = b.constant(0);
  const int s = b.slot(), lo = b.slot(), hi = b.slot(), i = b.slot(),
            step = b.slot(), yi = b.slot(), decay = b.slot(), m = b.slot(),
            m_next = b.slot(), v = b.slot(), sq = b.slot(), scaled = b.slot(),
            var = b.slot(), lp = b.slot(), state = b.slot(3),
            state_next = b.slot(3), seen = b.slot(), count = b.slot(),
            count_next = b.slot();
  b.p().outputs = {state, count};
  b.p().has_target = true;
  b.finish(sequence(
      {alias(state, b.constant(std::vector<double>{0, 0, 0})),
       alias(count, zero),
       counted(
           one, three, s,
           sequence(
               {b.read(first, 3, s, lo), b.read(last, 3, s, hi), alias(m, zero),
                counted(lo, hi, i,
                        sequence({b.read(dt, 9, i, step), b.read(y, 9, i, yi),
                                  b.op(OP_MUL, {theta, step}, decay),
                                  b.op(OP_MUL, {decay, m}, m_next),
                                  b.op(OP_SUB, {yi, m_next}, v),
                                  b.op(OP_MUL, {v, v}, sq),
                                  b.op(OP_MUL, {noise, noise}, var),
                                  b.op(OP_MUL, {sq, var}, scaled),
                                  b.op(OP_NEG, {scaled}, lp), target(lp),
                                  b.op(OP_ADD, {m_next, yi}, m),
                                  b.op(OP_ADD, {count, one}, count_next),
                                  alias(count, count_next)})),
                b.op(OP_COMPARE, {m, zero}, seen, kGt),
                branch(seen, sequence({b.write(state, 3, s, m, state_next),
                                       alias(state, state_next)}))}))}));
  const std::vector<double> ys = {.5, -1, 2, .25, 1.5, -.5, 3, 1, -2};
  const std::vector<double> dts = {.1, .2, .1, .3, .2, .1, .4, .1, .2};
  check_plan("table pass", b,
             {{{.8}, {.6}, {1, 4, 7}, {3, 6, 9}, ys, dts},
              {{-.3}, {1.2}, {1, 4, 7}, {3, 6, 9}, ys, dts},
              {{.8}, {.6}, {1, 2, 5}, {1, 4, 9}, ys, dts}},
             {true, true, true});
  // A change of data rebuilds the table, and a run with the old data again
  // repeats the first result.
  Harness h(b.plan, b.input_lens, b.input_params, options(true, true));
  const auto a = std::vector<std::vector<double>>{{.8},      {.6}, {1, 4, 7},
                                                  {3, 6, 9}, ys,   dts};
  auto changed = a;
  changed[4][2] = 7;
  const Result r1 = h.run(a);
  const int64_t built = h.engine().programs_built();
  const Result r2 = h.run(changed);
  const Result r3 = h.run(a);
  check(!same(r1, r2), "changed data changes the result");
  check(same(r1, r3), "the table follows the data back");
  check(h.engine().programs_built() == built + 2,
        "each change of data rebuilds the program");
  (void)h.run(a);
  check(h.engine().programs_built() == built + 2,
        "the same data reuses the program");
  // A cap smaller than the table turns the pass off.
  LoopLowerOptions tiny = options(true, true);
  tiny.table_cap_bytes = 8;
  Harness capped(b.plan, b.input_lens, b.input_params, tiny);
  const Result r4 = capped.run(a);
  const LoopProgram* prog = capped.engine().program(LoopProgramKind::Gradient);
  check(prog && prog->tables.mode == LoopTableMode::Off &&
            std::string(prog->tables.fallback) == "table_cap",
        "a table over the cap turns the pass off");
  check(same(r1, r4), "the capped program gives the same bits");
}

// The probe throws (an index past the end of the data): the loop runs
// without tables and throws the same error at the same point.
static void probe_failure_tests() {
  Builder b;
  const int theta = b.param();
  const int x = b.data(3), at = b.data();
  const int one = b.constant(1), three = b.constant(3);
  const int i = b.slot(), j = b.slot(), xi = b.slot(), p = b.slot();
  b.p().has_target = true;
  b.finish(counted(one, three, i,
                   sequence({b.op(OP_ADD, {i, at}, j), b.read(x, 3, j, xi),
                             b.op(OP_MUL, {theta, xi}, p), target(p)})));
  Harness on(b.plan, b.input_lens, b.input_params, options(true, true));
  Harness off(b.plan, b.input_lens, b.input_params, options(false, true));
  const Result a = on.run({{.5}, {1, 2, 3}, {1}});
  const Result c = off.run({{.5}, {1, 2, 3}, {1}});
  check(a.threw && same(a, c), "a failing probe leaves the loop's own error");
  const LoopProgram* prog = on.engine().program(LoopProgramKind::Gradient);
  check(prog && std::string(prog->tables.fallback) == "probe_failed",
        "a failing probe turns the pass off");
  const Result good = on.run({{.5}, {1, 2, 3}, {0}});
  check(!good.threw && good.out[0] == .5 * 6,
        "the next data binds a table again");
}

// Regression: an inner loop with no reverse sweep inside a reversed loop.
// The inner loop's branch tests a table value and copies a vector that a
// parameter branch chose, so it runs at run time but has no adjoints. The
// forward once saved the table cursor for that branch on every trip, while
// the reverse sweep never popped it, and later pops read the wrong values.
static void inactive_inner_loop_tests() {
  Builder b;
  const int theta = b.param();
  const int x = b.data(4), keys = b.data(4);
  const int one = b.constant(1), four = b.constant(4), two = b.constant(2),
            zero = b.constant(0);
  const int t = b.slot(), i = b.slot(), xi = b.slot(), k = b.slot(),
            big = b.slot(), positive = b.slot(), chosen = b.slot(4),
            copy = b.slot(4), base = b.slot(4), p = b.slot(), sq = b.slot(),
            c = b.slot();
  b.p().fills.push_back({base, {0, 0, 0, 0}});
  b.p().has_target = true;
  b.finish(
      counted(one, four, t,
              sequence({b.read(x, 4, t, xi), b.op(OP_MUL, {theta, xi}, p),
                        b.op(OP_MUL, {p, p}, sq), target(sq),
                        b.op(OP_COMPARE, {theta, zero}, positive, kGt),
                        branch(positive, alias(chosen, x), alias(chosen, base)),
                        alias(copy, base),
                        counted(one, four, i,
                                sequence({b.read(keys, 4, i, k),
                                          b.op(OP_COMPARE, {k, two}, big, kGt),
                                          branch(big, alias(copy, chosen))})),
                        b.read(copy, 4, t, c), target(c)})));
  check_plan("inactive inner loop in a reversed loop", b,
             {{{.4}, {1, -2, 3, .5}, {1, 3, 2, 4}},
              {{-1.1}, {1, -2, 3, .5}, {0, 0, 0, 0}},
              {{.9}, {1, -2, 3, .5}, {3, 3, 3, 3}}},
             {true, true, false});
}

// Regression: an alias of a slot to itself inside a subtree that the table
// pass skips once left the slot without a value in the loop program.
static void self_alias_tests() {
  Builder b;
  const int theta = b.param();
  const int x = b.data(3);
  const int one = b.constant(1), three = b.constant(3), zero = b.constant(0);
  const int t = b.slot(), xi = b.slot(), held = b.slot(), p = b.slot(),
            positive = b.slot(), q = b.slot();
  b.p().has_target = true;
  b.finish(sequence(
      {alias(held, zero),
       counted(one, three, t,
               sequence({b.read(x, 3, t, xi),
                         b.op(OP_COMPARE, {xi, zero}, positive, kGt),
                         branch(positive, alias(held, held)),
                         b.op(OP_MUL, {theta, held}, p), target(p),
                         b.op(OP_MUL, {theta, xi}, q), alias(held, q)}))}));
  check_plan("self alias in a skipped subtree", b,
             {{{.4}, {1, -2, 3}}, {{2}, {-1, -1, 5}}});
}

// ---------------------------------------------------------------------------
// The compensated target

// With more than kPlainSumMax terms, a compensated plan returns
// CompensatedSum's result, bit for bit; with fewer it returns the plain sum.
static void compensated_target_tests() {
  for (int n : {20, 300}) {
    Builder b;
    const int theta = b.param();
    const int x = b.data(n);
    const int one = b.constant(1), last = b.constant(n);
    const int i = b.slot(), xi = b.slot(), p = b.slot();
    b.p().has_target = true;
    b.p().compensated_target = true;
    b.finish(counted(one, last, i,
                     sequence({b.read(x, n, i, xi),
                               b.op(OP_MUL, {theta, xi}, p), target(p)})));
    std::vector<double> xs((size_t)n);
    for (int k = 0; k < n; ++k)
      xs[(size_t)k] = (k % 3 == 0 ? 1e16 : 1.0) * std::sin(k + 1.0) +
                      (k % 7 == 0 ? -1e16 : 0.0);
    const double theta_value = 1.0000000000000002;
    CompensatedSum sum;
    double plain = 0;
    for (double v : xs) {
      sum.add(theta_value * v);
      plain += theta_value * v;
    }
    const double expected = n > kPlainSumMax ? sum.result() : plain;
    for (bool tables : {true, false}) {
      Harness h(b.plan, b.input_lens, b.input_params, options(tables, true));
      const Result r = h.run({{theta_value}, xs});
      if (!r.threw && !same_bits(r.out[0], expected))
        std::printf("  n=%d: %.17g != %.17g\n", n, r.out[0], expected);
      check(!r.threw && same_bits(r.out[0], expected),
            "the compensated target adds as CompensatedSum does");
      const Result v = h.run({{theta_value}, xs}, 1);
      check(same_bits(v.out[0], expected),
            "a values-only compensated target matches");
    }
  }
}

// ---------------------------------------------------------------------------
// Bounded memory

static bool pushes_tape(const ir::Module& m, uint32_t region) {
  for (uint32_t oi : m.regions[region].ops) {
    const ir::Op& op = m.ops[oi];
    switch (op.kind) {
      case ir::OpKind::TapePushF64:
      case ir::OpKind::TapePushBit:
      case ir::OpKind::TapePushTrip:
        return true;
      case ir::OpKind::CallKernel:
        if (op.sub == (uint16_t)ir::KernelCall::ForwardSaveScratch) return true;
        break;
      case ir::OpKind::For:
      case ir::OpKind::While:
        if (op.law & ir::kLoopPushTrip) return true;
        break;
      case ir::OpKind::If:
        if (op.law & ir::kIfPushBit) return true;
        break;
      case ir::OpKind::Insert:
        if (op.law & ir::kInsertSaveOld) return true;
        break;
      default:
        break;
    }
    for (int r = 0; r < op.n_regions; ++r)
      if (pushes_tape(m, op.first_region + (uint32_t)r)) return true;
  }
  return false;
}

// Values-only and no-reverse evaluations run a program that saves nothing,
// so their memory does not grow with the trip count; a gradient's tape
// grows linearly.
static void bounded_memory_tests() {
  int64_t tape[2] = {0, 0};
  int k = 0;
  for (int n : {50, 100}) {
    Builder b;
    const int theta = b.param();
    const int x = b.data(n);
    const int one = b.constant(1), last = b.constant(n), zero = b.constant(0);
    const int i = b.slot(), xi = b.slot(), p = b.slot(), acc = b.slot(),
              next = b.slot(), positive = b.slot(), sq = b.slot();
    b.p().has_target = true;
    b.finish(sequence(
        {alias(acc, zero),
         counted(
             one, last, i,
             sequence({b.read(x, n, i, xi), b.op(OP_MUL, {theta, xi}, p),
                       b.op(OP_COMPARE, {p, acc}, positive, kGt),
                       branch(positive, sequence({b.op(OP_ADD, {acc, p}, next),
                                                  alias(acc, next)})),
                       b.op(OP_MUL, {acc, p}, sq), target(sq)}))}));
    std::vector<double> xs((size_t)n);
    for (int j = 0; j < n; ++j) xs[(size_t)j] = std::cos(j * 1.7);
    Harness h(b.plan, b.input_lens, b.input_params, options(true, true));
    (void)h.run({{.5}, xs});
    tape[k] = h.engine().last_tape_doubles();
    (void)h.run({{.5}, xs}, 2);
    check(h.engine().last_tape_doubles() == tape[k],
          "a no-reverse forward records no tape");
    (void)h.run({{.5}, xs}, 1);
    const LoopProgram* g = h.engine().program(LoopProgramKind::Gradient);
    const LoopProgram* v = h.engine().program(LoopProgramKind::Values);
    check(g && !pushes_tape(g->m, g->m.functions[g->primal_fn].body),
          "the no-reverse program saves nothing");
    check(v && !pushes_tape(v->m, v->m.functions[v->primal_fn].body),
          "the values-only program saves nothing");
    check(g && pushes_tape(g->m, g->m.functions[g->ad.fwd_fn].body),
          "the gradient's forward saves the reverse sweep's values");
    ++k;
  }
  // Twice the trips, twice the per-trip saves; only a few fixed doubles
  // differ.
  check(tape[0] > 0 && std::llabs(tape[1] - 2 * tape[0]) <= 16,
        "the gradient's tape grows linearly with the trips");
}

// A no-reverse forward before any gradient builds a program without
// reverse-mode functions; the first gradient replaces it, and from then on
// the gradient program runs the no-reverse forwards too. A values-only
// program has no reverse-mode functions either.
static void program_kind_tests() {
  Builder b;
  const int theta = b.param();
  const int x = b.data(4);
  const int one = b.constant(1), four = b.constant(4);
  const int i = b.slot(), xi = b.slot(), p = b.slot(), sq = b.slot();
  b.p().has_target = true;
  b.finish(counted(one, four, i,
                   sequence({b.read(x, 4, i, xi), b.op(OP_MUL, {theta, xi}, p),
                             b.op(OP_MUL, {p, p}, sq), target(sq)})));
  Harness h(b.plan, b.input_lens, b.input_params, options(true, true));
  const std::vector<std::vector<double>> point = {{.5}, {1, 2, 3, 4}};
  const Result forward = h.run(point, 2);
  LoopEngine& e = h.engine();
  const LoopProgram* no_reverse = e.program(LoopProgramKind::NoReverse);
  check(no_reverse && no_reverse->ad.fwd_fn == ir::kNone &&
            no_reverse->ad.bwd_fn == ir::kNone && e.programs_built() == 1,
        "a first no-reverse forward builds a program without AD");
  const Result gradient = h.run(point);
  check(same_bits(forward.out, gradient.out),
        "the no-reverse and gradient programs give the same value");
  check(e.program(LoopProgramKind::NoReverse) == nullptr &&
            e.program(LoopProgramKind::Gradient) != nullptr &&
            e.programs_built() == 2,
        "the gradient program replaces the no-reverse one");
  const Result again = h.run(point, 2);
  check(same_bits(again.out, gradient.out) && e.programs_built() == 2,
        "a later no-reverse forward runs the gradient program");
  const Result values = h.run(point, 1);
  const LoopProgram* v = e.program(LoopProgramKind::Values);
  check(v && v->ad.fwd_fn == ir::kNone && e.programs_built() == 3 &&
            same_bits(values.out, gradient.out),
        "a values-only program has no AD and the same value");
}

// ---------------------------------------------------------------------------
// Native scalars keep the kernel when it was replaced

static int replaced_mul_calls = 0;
static void counting_mul_forward(KernelCtx& c) {
  ++replaced_mul_calls;
  find_kernel(OP_MUL)->forward(c);
}
// For a replaced table entry, which find_kernel returns: the built-in MUL
// forward that the entry kept in fwd_micro_forward.
static void counting_mul_forward_saved(KernelCtx& c) {
  ++replaced_mul_calls;
  find_kernel(OP_MUL)->fwd_micro_forward(c);
}

static void replaced_kernel_tests() {
  {
    // A copy of the table entry with another forward keeps the description
    // of the built-in MUL (fwd_micro_forward), which must not make the call
    // native.
    Kernel replacement = *find_kernel(OP_MUL);
    replacement.forward = counting_mul_forward_saved;
    ScopedKernel scoped(OP_MUL, replacement);
    Builder b;
    const int theta = b.param();
    const int one = b.constant(1), three = b.constant(3);
    const int i = b.slot(), p = b.slot();
    b.p().has_target = true;
    b.finish(counted(one, three, i,
                     sequence({b.op(OP_MUL, {theta, i}, p), target(p)})));
    Harness h(b.plan, b.input_lens, b.input_params, options(true, true));
    replaced_mul_calls = 0;
    const Result r = h.run({{.5}});
    check(!r.threw && r.out[0] == 3 && r.grad[0] == 6,
          "a replaced MUL table entry gives the right value and gradient");
    check(replaced_mul_calls == 3, "a replaced MUL table entry runs its calls");
    const LoopProgram* prog = h.engine().program(LoopProgramKind::Gradient);
    check(prog && prog->native_ops == 0,
          "a replaced MUL table entry is not native");
  }
  Builder b;
  const int theta = b.param();
  const int one = b.constant(1), three = b.constant(3);
  const int i = b.slot(), p = b.slot();
  b.p().has_target = true;
  Node mul = b.op(OP_MUL, {theta, i}, p);
  b.finish(counted(one, three, i, sequence({std::move(mul), target(p)})));
  Node* node = &b.plan->root.children[0].children[0];
  check(node->kind == Node::KernelCall, "find the MUL node");
  node->forward = counting_mul_forward;
  Harness h(b.plan, b.input_lens, b.input_params, options(true, true));
  replaced_mul_calls = 0;
  const Result r = h.run({{.5}});
  check(!r.threw && r.out[0] == 3 && r.grad[0] == 6,
        "a replaced MUL gives the right value and gradient");
  check(replaced_mul_calls == 3, "a replaced MUL runs as a kernel call");
  const LoopProgram* prog = h.engine().program(LoopProgramKind::Gradient);
  check(prog && prog->native_ops == 0, "a replaced MUL is not native");
}

// ---------------------------------------------------------------------------
// The JIT runner: policy, sharing and errors

// sum over i in 1:5 of (theta * x[i])^2, plus theta when theta < 1: a
// kernel, a branch on a parameter and a loop-carried sum.
static Builder jit_plan() {
  Builder b;
  const int theta = b.param();
  const int x = b.data(5);
  const int one = b.constant(1), five = b.constant(5);
  const int i = b.slot(), xi = b.slot(), term = b.slot(), sq = b.slot(),
            small = b.slot();
  b.p().has_target = true;
  b.finish(sequence(
      {counted(one, five, i,
               sequence({b.read(x, 5, i, xi), b.op(OP_MUL, {theta, xi}, term),
                         b.op(OP_MUL, {term, term}, sq), target(sq)})),
       b.op(OP_COMPARE, {theta, one}, small, kLt),
       branch(small, sequence({target(theta)}))}));
  return b;
}

static const std::vector<std::vector<double>> kJitPoint = {
    {.3}, {.5, -1, 1.5, 2, -.25}};

// Sets an environment variable for one scope and restores it after.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name)) {
      had_ = true;
      old_ = old;
    }
    test_setenv(name, value);
  }
  ~ScopedEnv() {
    if (had_)
      test_setenv(name_, old_.c_str());
    else
      test_unsetenv(name_);
  }

 private:
  const char* name_;
  bool had_ = false;
  std::string old_;
};

static void jit_policy_tests() {
  Builder b = jit_plan();
  Harness interp(b.plan, b.input_lens, b.input_params, options(true, true),
                 interp_runner());
  const Result ref = interp.run(kJitPoint);
  check(!ref.threw, "the JIT plan evaluates");
  {
    // STANLI_DISABLE_JIT beats JitMode::Force.
    ScopedEnv off("STANLI_DISABLE_JIT", "1");
    Harness h(b.plan, b.input_lens, b.input_params, options(true, true));
    const Result r = h.run(kJitPoint);
    const JitRunner* jit = h.engine().jit(LoopProgramKind::Gradient);
    check(same(r, ref), "STANLI_DISABLE_JIT gives the interpreter's bits");
    check(jit && !jit->compiled() && jit->fallback() == "disabled" &&
              jit->jit_runs() == 0 && jit->interp_runs() == 2,
          "STANLI_DISABLE_JIT runs the interpreter");
  }
  {
    ScopedEnv off("STANLI_DISABLE_JIT", "no");
    LoopLowerOptions o = options(true, true);
    o.jit.mode = JitMode::Off;
    Harness h(b.plan, b.input_lens, b.input_params, o);
    const Result r = h.run(kJitPoint);
    const JitRunner* jit = h.engine().jit(LoopProgramKind::Gradient);
    check(same(r, ref) && jit && jit->fallback() == "disabled",
          "JitMode::Off runs the interpreter");
  }
  if (!expect_jit()) {
    std::printf("SKIP jit_policy_tests' native cases: no JIT here\n");
    return;
  }
  {
    // The default threshold compiles a small module that has a loop, at
    // its min_runs-th forward.
    ir::JitPolicy env;
    env.apply_env();
    const bool forced = env.mode == JitMode::Force;
    LoopLowerOptions o = options(true, true);
    o.jit.mode = JitMode::Auto;
    o.jit.min_runs = 3;
    Harness h(b.plan, b.input_lens, b.input_params, o);
    for (int k = 0; k < 2; ++k) {
      check(same(h.run(kJitPoint), ref), "Auto's interpreted runs match");
      check(forced == (h.engine().jit(LoopProgramKind::Gradient) != nullptr),
            "JitMode::Auto interprets before min_runs, unless forced");
    }
    const Result r = h.run(kJitPoint);
    const JitRunner* jit = h.engine().jit(LoopProgramKind::Gradient);
    check(jit && jit->compiled() && jit->ops() < STANLI_JIT_DEFAULT_MIN_OPS &&
              jit->code_bytes() > 0 && jit->jit_runs() == (forced ? 6 : 2),
          "JitMode::Auto compiles a small loop at min_runs");
    check(same(r, ref), "JitMode::Auto gives the interpreter's bits");
    // A no-reverse forward on the gradient program runs its primal, which
    // the write_array slot holds.
    const int64_t before = jit ? jit->jit_runs() : 0;
    const Result nr = h.run(kJitPoint, 2);
    check(jit && same_bits(nr.out, ref.out) && jit->jit_runs() == before + 1 &&
              jit->interp_runs() == 0,
          "the gradient program's primal runs as native code");
    // With the loop threshold raised to the straight-line one, the module
    // falls below it, unless STANLI_JIT_FORCE overrides the threshold.
    o.jit.min_runs = 1;
    o.jit.loop_min_ops = STANLI_JIT_DEFAULT_MIN_OPS;
    Harness big(b.plan, b.input_lens, b.input_params, o);
    big.run(kJitPoint);
    const JitRunner* j2 = big.engine().jit(LoopProgramKind::Gradient);
    check(j2 && (forced ? j2->compiled() : j2->fallback() == "below_threshold"),
          "a module under the threshold is interpreted, unless forced");
  }
}

static void jit_clone_tests() {
  Builder b = jit_plan();
  Harness a(b.plan, b.input_lens, b.input_params, options(true, true));
  const Result ra = a.run(kJitPoint);
  a.run(kJitPoint, 1);
  Harness c(b.plan, b.input_lens, b.input_params, options(true, true));
  check(c.engine().clone_from(a.engine()), "a copy of the engine clones");
  check(c.engine().jit(LoopProgramKind::Gradient) ==
                a.engine().jit(LoopProgramKind::Gradient) &&
            c.engine().jit(LoopProgramKind::Values) ==
                a.engine().jit(LoopProgramKind::Values),
        "a clone shares the compiled programs");
  const Result rc = c.run(kJitPoint);
  check(same(ra, rc) && c.engine().programs_built() == 0,
        "a clone runs the shared program without lowering it");
  Harness i(b.plan, b.input_lens, b.input_params, options(true, true),
            interp_runner());
  check(i.engine().clone_from(a.engine()) &&
            i.engine().jit(LoopProgramKind::Gradient) == nullptr &&
            same(i.run(kJitPoint), ra),
        "an interpreter clone shares the program but not the code");
  // Threads run one compiled program at once, each on its own frame.
  std::vector<std::unique_ptr<Harness>> hs;
  for (int t = 0; t < 4; ++t) {
    hs.push_back(std::make_unique<Harness>(b.plan, b.input_lens, b.input_params,
                                           options(true, true)));
    hs.back()->engine().clone_from(a.engine());
  }
  std::vector<int> bad(hs.size(), 0);
  std::vector<std::thread> threads;
  for (size_t t = 0; t < hs.size(); ++t)
    threads.emplace_back([&, t] {
      for (int k = 0; k < 200; ++k) {
        auto point = kJitPoint;
        point[0][0] = .1 * (double)(k % 7) - .2;
        Result r = hs[t]->run(point);
        Result again = hs[t]->run(point);
        if (!same(r, again) || r.threw) ++bad[t];
      }
    });
  for (auto& th : threads) th.join();
  int total = 0;
  for (int x : bad) total += x;
  check(total == 0, "clones on four threads agree with themselves");
  Harness ref(b.plan, b.input_lens, b.input_params, options(true, true),
              interp_runner());
  auto point = kJitPoint;
  point[0][0] = .1 * 3 - .2;
  check(same(hs[0]->run(point), ref.run(point)),
        "a threaded clone matches the interpreter");
  if (expect_jit()) {
    const JitRunner* jit = a.engine().jit(LoopProgramKind::Gradient);
    check(jit && jit->jit_runs() >= 4 * 400,
          "the threads ran the shared native code");
  }
  // Copies count their forwards together toward min_runs.
  LoopLowerOptions o = options(true, true);
  o.jit.mode = JitMode::Auto;
  o.jit.min_runs = 2;
  ir::JitPolicy env;
  env.apply_env();
  Harness x(b.plan, b.input_lens, b.input_params, o);
  x.run(kJitPoint);
  check((x.engine().jit(LoopProgramKind::Gradient) != nullptr) ==
            (env.mode != JitMode::Auto),
        "one forward is below min_runs");
  Harness y(b.plan, b.input_lens, b.input_params, o);
  y.engine().clone_from(x.engine());
  y.run(kJitPoint);
  const JitRunner* jx = x.engine().jit(LoopProgramKind::Gradient);
  check(jx && jx == y.engine().jit(LoopProgramKind::Gradient),
        "a copy's forward completes min_runs for both");
}

static void throwing_mul_forward(KernelCtx& c) {
  if (c.in[0].data[0] > 1) throw std::domain_error("mul: theta is above 1");
  find_kernel(OP_MUL)->fwd_micro_forward(c);
}

static void jit_error_tests() {
  {
    // An index past the end of x, from the loop's own reads.
    Builder b;
    const int theta = b.param();
    const int x = b.data(3), at = b.data();
    const int one = b.constant(1), three = b.constant(3);
    const int i = b.slot(), j = b.slot(), xi = b.slot(), p = b.slot();
    b.p().has_target = true;
    b.finish(counted(one, three, i,
                     sequence({b.op(OP_ADD, {i, at}, j), b.read(x, 3, j, xi),
                               b.op(OP_MUL, {theta, xi}, p), target(p)})));
    for (bool tables : {true, false}) {
      Harness jit(b.plan, b.input_lens, b.input_params, options(tables, true));
      Harness interp(b.plan, b.input_lens, b.input_params,
                     options(tables, true), interp_runner());
      const Result r = jit.run({{.5}, {1, 2, 3}, {1}});
      const Result q = interp.run({{.5}, {1, 2, 3}, {1}});
      if (!same(r, q)) {
        print("runner", r);
        print("interp", q);
      }
      check(r.threw && same(r, q),
            std::string("an index error matches the interpreter's") +
                (tables ? " (tables)" : ""));
      const Result good = jit.run({{.5}, {1, 2, 3}, {0}});
      check(same(good, interp.run({{.5}, {1, 2, 3}, {0}})) && !good.threw,
            "the runner recovers after an index error");
    }
  }
  // A kernel that throws std::domain_error inside the loop.
  Kernel replacement = *find_kernel(OP_MUL);
  replacement.forward = throwing_mul_forward;
  ScopedKernel scoped(OP_MUL, replacement);
  Builder b = jit_plan();
  Harness jit(b.plan, b.input_lens, b.input_params, options(true, true));
  Harness interp(b.plan, b.input_lens, b.input_params, options(true, true),
                 interp_runner());
  for (double theta : {.5, 2.0, .25}) {
    auto point = kJitPoint;
    point[0][0] = theta;
    for (int mode : {0, 1}) {
      const Result r = jit.run(point, mode);
      const Result q = interp.run(point, mode);
      check(same(r, q) && r.threw == (theta > 1) &&
                (!r.threw || r.error == "mul: theta is above 1"),
            "a kernel's domain error matches the interpreter's (theta " +
                std::to_string(theta) + ", mode " + std::to_string(mode) + ")");
    }
  }
  if (expect_jit()) {
    const JitRunner* j = jit.engine().jit(LoopProgramKind::Gradient);
    check(j && j->compiled() && j->interp_runs() == 0,
          "the throwing kernel ran through native code");
  }
}

// ---------------------------------------------------------------------------
// JitRunner on its own, on hand-built StanLIR modules

// Drives a module's Fwd and Bwd as InterpRunner does, with each sweep
// through a JitRunner or (null) the interpreter.
struct IrDriver {
  const ir::Module& m;
  ir::AdResult ad;
  std::vector<double> vals, adj;
  std::vector<KernelCtx> ctxs;
  std::vector<const void*> site_fns;
  EvalState eval;
  ir::IrFrame f;

  IrDriver(const ir::Module& module, ir::AdResult pair) : m(module), ad(pair) {
    vals.assign((size_t)m.n_vals, 0.0);
    adj.assign((size_t)m.functions[ad.bwd_fn].n_adj, 0.0);
    ctxs.resize(m.sites.size());
    for (const ir::KernelSite& site : m.sites) {
      site_fns.push_back(reinterpret_cast<const void*>(site.forward));
      site_fns.push_back(reinterpret_cast<const void*>(site.backward));
    }
    f.vals = vals.data();
    f.n_vals = (int64_t)vals.size();
    f.adj = adj.data();
    f.n_adj = (int64_t)adj.size();
    f.data = m.data_pool.empty() ? nullptr : m.data_pool.data();
    f.pool = m.pool.data();
    f.ctxs = ctxs.data();
    f.n_ctxs = (int64_t)ctxs.size();
    f.fns = stanli_jit_default_fns();
    f.site_fns = site_fns.data();
    f.eval_state = &eval;
    JitRunner::bind_sites(m, f);
  }

  int32_t call(const JitRunner* jit, uint32_t fn) {
    return jit ? jit->run(m, fn, f) : ir::interpret(m, fn, f);
  }

  // lp and the gradient, or the error.
  Result gradient(const JitRunner* fwd, const JitRunner* bwd, double theta) {
    Result r;
    auto fail = [&] {
      r.threw = true;
      try {
        std::rethrow_exception(f.exception);
      } catch (const std::domain_error& e) {
        r.error = std::string("domain_error: ") + e.what();
      } catch (const std::exception& e) {
        r.error = std::string("other: ") + e.what();
      }
      f.exception = nullptr;
      return r;
    };
    f.tape.reset();
    f.lp = 0.0;
    f.exception = nullptr;
    f.mode = 0;
    const ir::Function& fw = m.functions[ad.fwd_fn];
    vals[(size_t)m.val_offset[fw.params[0].v]] = theta;
    if (call(fwd, ad.fwd_fn) != 0) return fail();
    r.out = {f.lp};
    std::fill(adj.begin(), adj.end(), 0.0);
    f.lp_adj = 1.0;
    if (call(bwd, ad.bwd_fn) != 0) return fail();
    const ir::Function& bw = m.functions[ad.bwd_fn];
    const uint32_t cell = bw.val_to_adj_cell[fw.params[0].v];
    r.grad = {cell == ir::kNone ? 0.0 : adj[(size_t)bw.adj_cell_offset[cell]]};
    return r;
  }
};

struct IrModel {
  ir::Module m;
  uint32_t lp = ir::kNone;
  ir::AdResult ad;
};

static std::unique_ptr<IrModel> ir_model(
    const std::function<void(ir::Builder&, ir::ValueId)>& body) {
  auto M = std::make_unique<IrModel>();
  ir::Builder b(M->m);
  M->lp = b.begin_function(ir::FunctionRole::LogProb);
  body(b, b.param(ir::Type::scalar()));
  M->ad = ir::build_reverse_ad(M->m, M->lp);
  return M;
}

// lp = sum over i in 0:4 of exp(theta * i) * i, then a reject when
// theta > 2: a loop-carried value, a tape and an error without operands.
static std::unique_ptr<IrModel> loop_model() {
  return ir_model([](ir::Builder& b, ir::ValueId th) {
    using ir::ValueId;
    const auto acc = b.for_loop(
        b.constant_i32(0), b.constant_i32(4), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId x = b.cast(ir::CastOp::ToF64, i);
          const ValueId e =
              b.unary(ir::UnaryOp::Exp, b.binary(ir::BinaryOp::Mul, th, x));
          return std::vector<ValueId>{b.binary(
              ir::BinaryOp::Add, c[0], b.binary(ir::BinaryOp::Mul, e, x))};
        });
    b.if_else(
        b.cmp(ir::CmpOp::Gt, th, b.constant(2.0)),
        [&] {
          b.reject("theta is above 2");
          return std::vector<ValueId>{};
        },
        [] { return std::vector<ValueId>{}; });
    b.target_add(acc[0]);
  });
}

static ir::JitPolicy forced_policy() {
  ir::JitPolicy policy;
  policy.mode = JitMode::Force;
  policy.count_runs = true;
  policy.apply_env();
  return policy;
}

static void jit_runner_direct_tests() {
  const auto M = loop_model();
  ir::JitEntries e;
  e.fwd = M->ad.fwd_fn;
  e.bwd = M->ad.bwd_fn;
  const auto jit = JitRunner::compile(M->m, e, forced_policy(), "loop_model");
  check(jit != nullptr, "JitRunner::compile returns a runner");
  if (expect_jit()) {
    if (!jit->compiled())
      std::printf("  loop_model fallback: %s\n", jit->fallback().c_str());
    check(jit->compiled(), "the hand-built loop compiles");
  }
  IrDriver d(M->m, M->ad);
  for (double theta : {.3, -1.25, 2.5}) {
    const Result ref = d.gradient(nullptr, nullptr, theta);
    const std::string at = " (theta " + std::to_string(theta) + ")";
    check(ref.threw == (theta > 2), "the interpreter's reference" + at);
    // Every mix of paths: generated code writes the interpreter's tape.
    const JitRunner* j = jit.get();
    const std::pair<const JitRunner*, const JitRunner*> mixes[] = {
        {j, j}, {j, nullptr}, {nullptr, j}};
    for (const auto& mix : mixes) {
      const Result r = d.gradient(mix.first, mix.second, theta);
      if (!same(r, ref)) {
        print("mix", r);
        print("interp", ref);
      }
      check(same(r, ref), std::string("Fwd ") + (mix.first ? "jit" : "interp") +
                              ", Bwd " + (mix.second ? "jit" : "interp") +
                              " matches the interpreter" + at);
    }
    if (theta > 2)
      check(ref.error == "domain_error: theta is above 2",
            "a reject without operands is a domain_error");
  }
  if (expect_jit())
    check(jit->jit_runs() > 0 && jit->interp_runs() == 0,
          "the direct runs used native code");

  // ABI 2: ops whose bits come from the runtime (atan2, fmax and
  // log_sum_exp, values and pullbacks) compile and call the interpreter's
  // own functions, so every mix of paths matches it bit for bit.
  const auto U = ir_model([](ir::Builder& b, ir::ValueId th) {
    const ir::ValueId a = b.binary(ir::BinaryOp::Atan2, th, b.constant(2.0));
    const ir::ValueId m = b.binary(ir::BinaryOp::Fmax, a, b.constant(0.25));
    b.target_add(b.binary(ir::BinaryOp::LogSumExp, m, th));
  });
  ir::JitEntries ue;
  ue.fwd = U->ad.fwd_fn;
  ue.bwd = U->ad.bwd_fn;
  const auto ujit = JitRunner::compile(U->m, ue, forced_policy(), "atan2");
  if (expect_jit())
    check(ujit->compiled(),
          "atan2, fmax and log_sum_exp compile: " + ujit->fallback());
  IrDriver ud(U->m, U->ad);
  for (double theta : {.7, -3.0}) {
    const Result uref = ud.gradient(nullptr, nullptr, theta);
    const Result ur = ud.gradient(ujit.get(), ujit.get(), theta);
    check(same(ur, uref), "runtime callouts match the interpreter");
  }

  // A module that the policy refuses: the runner says why and interprets.
  ir::JitPolicy small = forced_policy();
  small.max_ir_bytes = 1;
  const auto big = JitRunner::compile(U->m, ue, small, "too large");
  if (expect_jit())
    check(!big->compiled() && big->fallback() == "too_large",
          "a module over max_ir_bytes is refused: " + big->fallback());
  const Result br = ud.gradient(big.get(), big.get(), .7);
  check(same(br, ud.gradient(nullptr, nullptr, .7)) &&
            big->interp_runs() == 2 && big->jit_runs() == 0,
        "a refused module runs the interpreter");

  // A light loop inside a loop that is not light: an inlined early return
  // (a While that runs once) in a region map's element loop, whose body is
  // too long to be light. Code after the While reads its result from
  // memory, so the While's exit must store it there rather than leave it
  // for the outer loop's end of iteration.
  const auto N = ir_model([](ir::Builder& b, ir::ValueId th) {
    using ir::ValueId;
    const auto acc = b.for_loop(
        b.constant_i32(0), b.constant_i32(2), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          ValueId x =
              b.binary(ir::BinaryOp::Add, th, b.cast(ir::CastOp::ToF64, i));
          for (int k = 0; k < 1100; ++k)
            x = b.binary(ir::BinaryOp::Mul, x, b.constant(1.0));
          const auto once = b.while_loop(
              {b.constant(0.0), b.constant(0.0)},
              [&](const std::vector<ValueId>& w) {
                return std::make_pair(
                    b.cmp(ir::CmpOp::Lt, w[0], b.constant(1.0)),
                    std::vector<ValueId>{w[0], w[1]});
              },
              [&](const std::vector<ValueId>& w) {
                return std::vector<ValueId>{
                    b.binary(ir::BinaryOp::Add, w[0], b.constant(1.0)),
                    b.binary(ir::BinaryOp::Mul, x, b.constant(2.0))};
              });
          // A second light loop reads the first one's result, so that
          // result's slot is promoted.
          const auto twice = b.while_loop(
              {b.constant(0.0), b.constant(0.0)},
              [&](const std::vector<ValueId>& w) {
                return std::make_pair(
                    b.cmp(ir::CmpOp::Lt, w[0], b.constant(1.0)),
                    std::vector<ValueId>{w[0], w[1]});
              },
              [&](const std::vector<ValueId>& w) {
                return std::vector<ValueId>{
                    b.binary(ir::BinaryOp::Add, w[0], b.constant(1.0)),
                    b.binary(ir::BinaryOp::Mul, once[1], b.constant(3.0))};
              });
          return std::vector<ValueId>{
              b.binary(ir::BinaryOp::Add,
                       b.binary(ir::BinaryOp::Add, c[0], once[1]), twice[1])};
        });
    b.target_add(acc[0]);
  });
  ir::JitEntries ne;
  ne.fwd = N->ad.fwd_fn;
  ne.bwd = N->ad.bwd_fn;
  const auto njit = JitRunner::compile(N->m, ne, forced_policy(), "nested");
  if (expect_jit())
    check(njit->compiled(),
          "the nested light loop compiles: " + njit->fallback());
  IrDriver nd(N->m, N->ad);
  for (double theta : {.4, -1.5}) {
    const Result nref = nd.gradient(nullptr, nullptr, theta);
    const Result nr = nd.gradient(njit.get(), njit.get(), theta);
    if (!same(nr, nref)) {
      print("nested jit", nr);
      print("nested interp", nref);
    }
    check(same(nr, nref),
          "a light loop's result reaches the code after it, inside a loop "
          "that is not light");
  }

#ifndef _WIN32
  // fork(): the child installs the kept code again and keeps running it.
  if (!expect_jit()) return;
  const Result parent = d.gradient(jit.get(), jit.get(), .3);
  const int64_t jit_before = jit->jit_runs(),
                interp_before = jit->interp_runs();
  std::fflush(stdout);
  std::fflush(stderr);
  const pid_t pid = fork();
  if (pid == 0) {
    const Result child = d.gradient(jit.get(), jit.get(), .3);
    const Result again = d.gradient(jit.get(), jit.get(), .3);
    const bool ok = same(child, parent) && same(again, parent) &&
                    jit->jit_runs() == jit_before + 4 &&
                    jit->interp_runs() == interp_before;
    _exit(ok ? 0 : 1);
  }
  int status = -1;
  check(pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
            WEXITSTATUS(status) == 0,
        "a forked child runs the native code again");
  check(same(d.gradient(jit.get(), jit.get(), .3), parent) &&
            jit->jit_runs() == jit_before + 2,
        "the parent keeps its native code after a fork");
#endif
}

// ---------------------------------------------------------------------------
// A compiled Kalman filter against the unrolled graph

static std::string slurp(const std::string& path) {
  std::ifstream in(path);
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

static CompiledModel compile_kalman(const char* structured) {
  test_setenv("STANLI_STRUCTURED_LOOPS", structured);
  CompiledModel model = compile_model(
      slurp("tests/fixtures/stanlir_loop_kalman.mir"),
      DataMap::from_json_file("tests/fixtures/stanlir_loop_kalman.json"));
  test_unsetenv("STANLI_STRUCTURED_LOOPS");
  return model;
}

// STANLI_STRUCTURED_LOOPS forces the loop to be retained; a build without
// developer switches would unroll it.
// The static work estimate that picks the compile count (jit_compile_after):
// constant-length loops count their trips, other loops are dynamic.
static void work_estimate_tests() {
  using ir::ValueId;
  ir::JitPolicy auto_policy;
  auto_policy.mode = JitMode::Auto;
  auto_policy.min_runs = 16;
  auto estimate = [](const IrModel& M) {
    const uint32_t fns[] = {M.ad.fwd_fn};
    return ir::estimate_work(M.m, fns, 1);
  };
  auto chain = [](int n) {
    return ir_model([n](ir::Builder& b, ValueId th) {
      ValueId x = th;
      for (int k = 0; k < n; ++k) x = b.binary(ir::BinaryOp::Mul, x, th);
      b.target_add(x);
    });
  };
  auto counted_loop = [](int32_t hi) {
    return ir_model([hi](ir::Builder& b, ValueId th) {
      const auto acc = b.for_loop(
          b.constant_i32(1), b.constant_i32(hi), {b.constant(0.0)},
          [&](ValueId, const std::vector<ValueId>& c) {
            return std::vector<ValueId>{b.binary(ir::BinaryOp::Add, c[0], th)};
          });
      b.target_add(acc[0]);
    });
  };
  {
    const auto M = chain(10);
    const ir::WorkEstimate w = estimate(*M);
    check(!w.dynamic_loop && w.ops > 10 && w.ops < ir::kJitEagerWork &&
              ir::jit_compile_after(w, auto_policy) == 16,
          "a short straight-line program waits for min_runs");
  }
  {
    const auto M = chain((int)ir::kJitEagerWork);
    const ir::WorkEstimate w = estimate(*M);
    check(!w.dynamic_loop && w.ops >= ir::kJitEagerWork &&
              ir::jit_compile_after(w, auto_policy) == 1,
          "a long straight-line program compiles on its first run");
  }
  {
    const auto small = counted_loop(5), big = counted_loop(1000);
    const ir::WorkEstimate ws = estimate(*small), wb = estimate(*big);
    check(!ws.dynamic_loop && ws.ops >= 5 && ws.ops < ir::kJitEagerWork &&
              ir::jit_compile_after(ws, auto_policy) == 16,
          "a short constant loop waits for min_runs");
    check(!wb.dynamic_loop && wb.ops >= 1000 &&
              ir::jit_compile_after(wb, auto_policy) == 1,
          "a long constant loop counts its trips and compiles at once");
    // The reverse sweep takes its trip counts off the tape.
    const uint32_t bwd[] = {big->ad.bwd_fn};
    check(ir::estimate_work(big->m, bwd, 1).dynamic_loop,
          "a reverse sweep's loop looks dynamic");
  }
  {
    const auto M = ir_model([](ir::Builder& b, ValueId th) {
      const ValueId hi = b.cast(ir::CastOp::ToI32, th);
      const auto acc = b.for_loop(
          b.constant_i32(1), hi, {b.constant(0.0)},
          [&](ValueId, const std::vector<ValueId>& c) {
            return std::vector<ValueId>{b.binary(ir::BinaryOp::Add, c[0], th)};
          });
      b.target_add(acc[0]);
    });
    const ir::WorkEstimate w = estimate(*M);
    check(w.dynamic_loop && ir::jit_compile_after(w, auto_policy) == 1,
          "a loop of unknown length compiles at once");
  }
  {
    const auto M = ir_model([](ir::Builder& b, ValueId th) {
      const auto out = b.while_loop(
          {th},
          [&](const std::vector<ValueId>& c) {
            return std::make_pair(b.cmp(ir::CmpOp::Lt, c[0], b.constant(1.0)),
                                  c);
          },
          [&](const std::vector<ValueId>& f) {
            return std::vector<ValueId>{
                b.binary(ir::BinaryOp::Add, f[0], b.constant(1.0))};
          });
      b.target_add(out[0]);
    });
    const ir::WorkEstimate w = estimate(*M);
    check(w.dynamic_loop && ir::jit_compile_after(w, auto_policy) == 1,
          "a While compiles at once");
  }
  {
    ir::JitPolicy p = auto_policy;
    const ir::WorkEstimate small{3, false};
    p.mode = JitMode::Force;
    check(ir::jit_compile_after(small, p) == 1, "Force compiles at once");
    p.mode = JitMode::Off;
    check(ir::jit_compile_after(small, p) == 1,
          "Off decides (and records why) at once");
  }
}

static void kalman_tests() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const CompiledModel retained = compile_kalman("force");
  const CompiledModel unrolled = compile_kalman("0");
  size_t loops = 0;
  for (const auto& op : retained.graph.ops) loops += op.opcode == OP_LOOP;
  check(loops == 1, "the Kalman filter keeps one retained loop");
  check(retained.n_unconstrained == unrolled.n_unconstrained,
        "both Kalman graphs have the same parameters");
  const size_t n = static_cast<size_t>(retained.n_unconstrained);
  Executor a(retained.graph), b(unrolled.graph);
  retained.bind(a);
  unrolled.bind(b);
  std::vector<double> ga(n), gb(n);
  double worst = 0;
  for (int p = 0; p < 4; ++p) {
    for (size_t k = 0; k < n; ++k)
      a.params_data()[k] = b.params_data()[k] =
          0.3 * std::sin(1.7 * static_cast<double>(k) + p) - 0.1 * p;
    const double va = a.gradient(ga.data()), vb = b.gradient(gb.data());
    auto rel = [](double x, double y) {
      return std::fabs(x - y) /
             std::max(1.0, std::max(std::fabs(x), std::fabs(y)));
    };
    worst = std::max(worst, rel(va, vb));
    for (size_t k = 0; k < n; ++k) worst = std::max(worst, rel(ga[k], gb[k]));
  }
  if (worst > 1e-13) std::printf("  largest scaled difference %.3g\n", worst);
  check(worst <= 1e-13,
        "the retained Kalman filter agrees with the unrolled graph");
  // The same program without tables and without native scalars.
  test_setenv("STANLI_NO_LOOP_TABLES", "1");
  test_setenv("STANLI_NO_LOOP_NATIVE_SCALARS", "1");
  Executor plain(retained.graph);
  test_unsetenv("STANLI_NO_LOOP_TABLES");
  test_unsetenv("STANLI_NO_LOOP_NATIVE_SCALARS");
  retained.bind(plain);
  test_setenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS", "1");
  Executor shipped(retained.graph);
  test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
  retained.bind(shipped);
  std::vector<double> gp(n), gs(n);
  std::string diagnostics;
  for (int p = 0; p < 3; ++p) {
    for (size_t k = 0; k < n; ++k)
      plain.params_data()[k] = shipped.params_data()[k] =
          0.2 * std::cos(0.9 * static_cast<double>(k) + p);
    stanli_test::StdoutCapture captured(stderr);
    const double vs = shipped.gradient(gs.data());
    diagnostics += captured.finish();
    const double vp = plain.gradient(gp.data());
    check(same_bits(vs, vp) && same_bits(gs, gp),
          "the Kalman filter's table pass and native scalars change no bits");
  }
  check(diagnostics.find("tables=on") != std::string::npos,
        "the Kalman filter's loop uses the table pass");
}

int main() {
  // This suite checks that program variants agree bit for bit, which only
  // the strict tier promises: contracting multiply-adds (the default tier)
  // fuses different pairs in different variants.
  if (!std::getenv("STANLI_STRICT")) test_setenv("STANLI_STRICT", "1");
  test_unsetenv("STANLI_NO_LOOP_TABLES");
  test_unsetenv("STANLI_NO_LOOP_NATIVE_SCALARS");
  test_unsetenv("STANLI_STRUCTURED_LOOP_DIAGNOSTICS");
  test_unsetenv("STANLI_LOOP_DUMP");
  for_bounds_tests();
  while_tests();
  break_continue_tests();
  nesting_tests();
  select_signed_zero_tests();
  native_rounding_tests();
  dual_activity_tests();
  scratch_and_primal_reads_tests();
  table_pass_tests();
  probe_failure_tests();
  inactive_inner_loop_tests();
  self_alias_tests();
  compensated_target_tests();
  bounded_memory_tests();
  program_kind_tests();
  replaced_kernel_tests();
  jit_policy_tests();
  jit_clone_tests();
  jit_error_tests();
  jit_runner_direct_tests();
  work_estimate_tests();
  kalman_tests();
  if (failures == 0) std::printf("test_stanlir_loops OK\n");
  return failures != 0;
}
