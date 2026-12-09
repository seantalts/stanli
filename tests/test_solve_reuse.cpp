// The solve kernel keeps its QR factor in scratch between the forward and
// the backward. Compare that with recomputing the factor: at top level, in a
// program, and at one site that runs with a different divisor on every trip
// of a loop, and across executor copies.
#include "expect.hpp"
#include "oplist.hpp"
#include <stanli/optable.hpp>
#include <Eigen/Dense>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace stanli;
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

// Cover a top-level kernel call, and a StanLIR program that calls the solve
// once and repeatedly, with a new divisor on each trip.
static ModelProgram call_program(int n, int k, int path) {
  const uint8_t variant = 13u | (k == 1 ? 2u : 0u);
  if (path == 0) {
    OpList g;
    const int a = g.add_slot(n * n, true), b = g.add_slot(n * k, true);
    g.result_slot = g.add_slot(1, false);
    const int solved = g.add_slot(n * k, false);
    g.add_op(OP_MDIVIDE_LEFT, {a, b}, solved, {n, k});
    g.ops.back().variant = variant;
    g.add_op(OP_SUM_VEC, {solved}, g.result_slot);
    return lower_oplist(g, {});
  }
  // The program calls the solve kernel and sums its result: once (path 1),
  // or in a loop whose every trip shifts the matrix's diagonal and solves
  // again, adding each sum to a total (path 2). The loop's reverse sweep
  // gives each trip's backward the factor that its own forward saved.
  ensure_kernels_registered();
  auto m = std::make_shared<ir::Module>();
  ir::Builder bld(*m);
  const uint32_t fn = bld.begin_function(ir::FunctionRole::LogProb);
  const int64_t n_par = (int64_t)n * n + (int64_t)n * k;
  const ir::ValueId q = bld.param(ir::Type::vec((int32_t)n_par), true, true);
  const auto range = [&](int64_t from, int64_t len) {
    std::vector<int32_t> idx;
    for (int64_t i = 0; i < len; ++i) idx.push_back((int32_t)(from + i));
    return bld.gather(q, bld.constant_ivec(idx));
  };
  const ir::ValueId A0 = range(0, (int64_t)n * n);
  const ir::ValueId B = range((int64_t)n * n, (int64_t)n * k);
  ir::KernelSite solve_site, reduce_site;
  check(ir::bind_kernel_site(OP_MDIVIDE_LEFT, variant, {n * n, n * k}, n * k,
                             {n, k}, nullptr, &solve_site),
        "solve kernel binds in a program");
  check(ir::bind_kernel_site(OP_SUM_VEC, 0, {n * k}, 1, {}, nullptr,
                             &reduce_site),
        "sum kernel binds in a program");
  const uint32_t solve_at = bld.add_site(std::move(solve_site));
  const uint32_t reduce_at = bld.add_site(std::move(reduce_site));
  const auto solve_sum = [&](ir::ValueId A) {
    const ir::ValueId solved =
        bld.call_kernel(solve_at, {A, B}, {ir::Type::vec(n * k)})[0];
    return bld.call_kernel(reduce_at, {solved}, {ir::Type::scalar()})[0];
  };
  ir::ValueId total;
  if (path == 1) {
    total = solve_sum(A0);
  } else {
    const std::vector<ir::ValueId> out = bld.for_loop(
        bld.constant_i32(1), bld.constant_i32(3), {A0, bld.constant(0.0)},
        [&](ir::ValueId, const std::vector<ir::ValueId>& carried) {
          const ir::ValueId sum =
              bld.binary(ir::BinaryOp::Add, carried[1], solve_sum(carried[0]));
          ir::ValueId A = carried[0];
          for (int i = 0; i < n; ++i) {
            const std::vector<ir::ValueId> at_diag{
                bld.constant_i32(i * (n + 1))};
            A = bld.insert(
                A, at_diag,
                bld.binary(ir::BinaryOp::Add, bld.extract(A, at_diag),
                           bld.constant(0.125)));
          }
          return std::vector<ir::ValueId>{A, sum};
        });
    total = out[1];
  }
  bld.target_add(total);
  bld.set_results({});
  auto prog = ir::make_program(m, fn, true, false);
  prog->kind = ir::ProgramKind::Function;
  prog->ins = {ir::LiveIn{"params", n_par, true, true}};
  prog->has_target = true;
  ModelProgram mp;
  mp.add_slot(n_par);
  mp.program = std::move(prog);
  return mp;
}

static void direct_and_program_calls() {
  for (int n : {2, 10, 55})
    for (int k : {1, 3})
      for (int path : {0, 1, 2}) {
        Kernel without = original;
        without.forward = recompute_forward;
        without.backward = recompute_backward;
        without.scratch_size = nullptr;
        kernel(OP_MDIVIDE_LEFT) = without;
        Executor expected(call_program(n, k, path));
        kernel(OP_MDIVIDE_LEFT) = original;
        Executor actual(call_program(n, k, path));
        for (int point : {0, 1, 2, 0}) {
          check(identical(evaluate(actual, n, k, point),
                          evaluate(expected, n, k, point)),
                "top-level and program call factors match recomputation");
          const double v = actual.forward_value_only();
          const double w = expected.forward_value_only();
          check(std::memcmp(&v, &w, sizeof(double)) == 0,
                "CALL value-only interleave preserves prim arithmetic");
        }
        Executor copy(actual);
        check(identical(evaluate(copy, n, k, 3), evaluate(expected, n, k, 3)),
              "top-level and program copies own their factors");
        check(identical(evaluate(actual, n, k, 4), evaluate(expected, n, k, 4)),
              "CALL copy evaluation leaves source factors independent");
      }
}

int main() {
  original = *find_kernel(OP_MDIVIDE_LEFT);
  check(original.scratch_size != nullptr, "plain-left solve retains its QR");
  direct_and_program_calls();
  return finish("test_solve_reuse");
}
