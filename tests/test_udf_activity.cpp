// A kernel call inside a user function takes its variant and adjoint mask
// from the types that CmdStan instantiates the function with, which come
// from the call's actual arguments, not from the formals' declarations. A
// formal that is not declared data but receives data, transformed data or
// a literal is data inside the body, as it is in CmdStan.
//
// kernel_udf_activity.stan and its _data twin do the same for library
// functions whose variant or mask depends on the arguments' types.
//
// solver_udf_activity.stan calls each solver family through functions
// whose formals are not declared data; solver_udf_activity_data.stan is the
// same model with those formals declared data. Both must lower to the same
// sites and give bitwise the same log density and gradient.
// solver_udf_activity_mixed.stan calls each function once with data and
// once with parameters.
#include "expect.hpp"
#include "stanlir_census.hpp"

#include <stanli/callback.hpp>
#include <stanli/compile.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace stanli;

namespace {

const std::vector<uint16_t> kSolvers = {OP_ODE, OP_ODE_ADJOINT, OP_DAE,
                                        OP_ALGEBRA_SOLVER, OP_QUADRATURE};

bool is_solver(uint16_t opcode) {
  for (uint16_t s : kSolvers)
    if (s == opcode) return true;
  return false;
}

struct SolverSite {
  uint16_t opcode = 0;
  uint8_t variant = 0;
  uint8_t adjoint_mask = 0;
  // The callback's real arguments that travel in theta, and the length of
  // its constant x_r.
  int theta_len = 0;
  size_t x_r_len = 0;

  bool operator==(const SolverSite& o) const {
    return opcode == o.opcode && variant == o.variant &&
           adjoint_mask == o.adjoint_mask && theta_len == o.theta_len &&
           x_r_len == o.x_r_len;
  }
};

std::string describe(const SolverSite& s) {
  return "opcode " + std::to_string(s.opcode) + " variant " +
         std::to_string(s.variant) + " mask " + std::to_string(s.adjoint_mask) +
         " theta " + std::to_string(s.theta_len) + " x_r " +
         std::to_string(s.x_r_len);
}

std::vector<SolverSite> solver_sites(const ModelProgram& g) {
  std::vector<SolverSite> out;
  for (const ir::KernelSite* site : testutil::direct_sites(g)) {
    if (!is_solver(site->opcode)) continue;
    SolverSite s;
    s.opcode = site->opcode;
    s.variant = site->variant;
    s.adjoint_mask = site->adjoint_mask;
    if (const RetainedCallback* cb =
            solver_callback(site->opcode, site->udata.get())) {
      for (const RhsArg& a : cb->args)
        if (a.is_param) s.theta_len += a.len;
      s.x_r_len = cb->x_r.size();
    }
    out.push_back(s);
  }
  return out;
}

CompiledModel compile_fixture(const std::string& name) {
  return compile_model(
      slurp("tests/fixtures/" + name + ".mir"),
      DataMap::from_json_file("tests/fixtures/" + name + ".json"));
}

int count(const std::vector<SolverSite>& sites, uint16_t opcode,
          uint8_t variant) {
  int n = 0;
  for (const SolverSite& s : sites)
    n += s.opcode == opcode && s.variant == variant;
  return n;
}

void check_against_annotated() {
  CompiledModel plain = compile_fixture("solver_udf_activity");
  CompiledModel data = compile_fixture("solver_udf_activity_data");
  const std::vector<SolverSite> got = solver_sites(plain.program);
  const std::vector<SolverSite> want = solver_sites(data.program);
  expect_true("the annotated model has 18 solver sites, got " +
                  std::to_string(want.size()),
              want.size() == 18);
  expect_true("both models have the same solver sites",
              got.size() == want.size());
  for (size_t k = 0; k < got.size() && k < want.size(); ++k)
    expect_true("site " + std::to_string(k) + ": " + describe(got[k]) +
                    ", annotated " + describe(want[k]),
                got[k] == want[k]);

  // Only k is a parameter: each ODE (eight variadic, two legacy, one
  // through two functions) has theta active and data y0, t0 and ts, so the
  // explicit solvers take their direct paths.
  expect_true("eleven ODE sites with only theta active",
              count(got, OP_ODE, 0x2) == 11);
  expect_true("adjoint ODE with only theta active",
              count(got, OP_ODE_ADJOINT, 0x8) == 1);
  expect_true("two DAE sites with only theta active",
              count(got, OP_DAE, 0x4) == 2);
  expect_true("two algebra sites with an active theta",
              count(got, OP_ALGEBRA_SOLVER, 0x1) == 2);
  expect_true("legacy algebra site with data parameters",
              count(got, OP_ALGEBRA_SOLVER, 0x0) == 1);
  expect_true("quadrature with data bounds",
              count(got, OP_QUADRATURE, 0x4) == 1);
  // The legacy algebra solver always passes y in theta.
  for (const SolverSite& s : got)
    if (s.opcode != OP_ALGEBRA_SOLVER || s.variant != 0)
      expect_true("only k travels in theta: " + describe(s), s.theta_len == 1);

  Executor a(std::move(plain.program));
  Executor b(std::move(data.program));
  expect_true("one parameter", a.n_params() == 1 && b.n_params() == 1);
  for (double q : {-0.4, 0.1, 0.7}) {
    a.params_data()[0] = q;
    b.params_data()[0] = q;
    double ga = 0, gb = 0;
    const double la = a.gradient(&ga);
    const double lb = b.gradient(&gb);
    const std::string at = " at " + std::to_string(q);
    expect_true("finite log density" + at, std::isfinite(la));
    expect_eq("log density" + at, la, lb);
    expect_eq("gradient" + at, ga, gb);
  }
}

// Every kernel site of the two programs, in order, has the same opcode,
// variant and adjoint mask, and the log density and gradient agree bitwise.
void check_same_program(const std::string& name) {
  CompiledModel plain = compile_fixture(name);
  CompiledModel data = compile_fixture(name + "_data");
  const auto got = testutil::direct_sites(plain.program);
  const auto want = testutil::direct_sites(data.program);
  expect_true(name + ": same number of kernel sites",
              got.size() == want.size());
  for (size_t k = 0; k < got.size() && k < want.size(); ++k)
    expect_true(name + " site " + std::to_string(k) + ": opcode " +
                    std::to_string(got[k]->opcode) + " variant " +
                    std::to_string(got[k]->variant) + " mask " +
                    std::to_string(got[k]->adjoint_mask) +
                    ", annotated opcode " + std::to_string(want[k]->opcode) +
                    " variant " + std::to_string(want[k]->variant) + " mask " +
                    std::to_string(want[k]->adjoint_mask),
                got[k]->opcode == want[k]->opcode &&
                    got[k]->variant == want[k]->variant &&
                    got[k]->adjoint_mask == want[k]->adjoint_mask);
  // The ops too: a Binary op's law (pow, fmax) follows the operands' types.
  const auto got_ops = testutil::direct_ops(plain.program);
  const auto want_ops = testutil::direct_ops(data.program);
  expect_true(name + ": same number of ops", got_ops.size() == want_ops.size());
  for (size_t k = 0; k < got_ops.size() && k < want_ops.size(); ++k) {
    const ir::Op& x = *got_ops[k];
    const ir::Op& y = *want_ops[k];
    expect_true(
        name + " op " + std::to_string(k) + ": kind " +
            std::to_string((int)x.kind) + " sub " + std::to_string(x.sub) +
            " law " + std::to_string(x.law) + ", annotated kind " +
            std::to_string((int)y.kind) + " sub " + std::to_string(y.sub) +
            " law " + std::to_string(y.law),
        x.kind == y.kind && x.sub == y.sub && x.law == y.law &&
            x.flags == y.flags && x.n_in == y.n_in && x.n_out == y.n_out);
  }
  Executor a(std::move(plain.program));
  Executor b(std::move(data.program));
  const int64_t n = a.n_params();
  expect_true(name + ": same parameters", n == b.n_params());
  if (n != b.n_params()) return;
  std::vector<double> ga((size_t)n), gb((size_t)n);
  for (double q : {-0.4, 0.1, 0.7}) {
    for (int64_t i = 0; i < n; ++i) {
      a.params_data()[i] = q + 0.1 * (double)i;
      b.params_data()[i] = q + 0.1 * (double)i;
    }
    const double la = a.gradient(ga.data());
    const double lb = b.gradient(gb.data());
    const std::string at = " at " + std::to_string(q);
    expect_true(name + ": finite log density" + at, std::isfinite(la));
    expect_eq(name + ": log density" + at, la, lb);
    for (int64_t i = 0; i < n; ++i)
      expect_eq(name + ": gradient " + std::to_string(i) + at, ga[(size_t)i],
                gb[(size_t)i]);
  }
}

void check_mixed_calls() {
  CompiledModel m = compile_fixture("solver_udf_activity_mixed");
  const std::vector<SolverSite> sites = solver_sites(m.program);
  for (const SolverSite& s : sites) std::printf("  %s\n", describe(s).c_str());
  expect_true("ODE called with data: only theta active",
              count(sites, OP_ODE, 0x2) == 1);
  expect_true("ODE called with parameters: all active",
              count(sites, OP_ODE, 0xF) == 1);
  expect_true("DAE called with data: only theta active",
              count(sites, OP_DAE, 0x4) == 1);
  expect_true("DAE called with parameters: states active",
              count(sites, OP_DAE, 0x7) == 1);
  expect_true("quadrature with data bounds",
              count(sites, OP_QUADRATURE, 0x4) == 1);
  expect_true("quadrature with an active lower bound",
              count(sites, OP_QUADRATURE, 0x5) == 1);
  int narrow = 0, wide = 0;
  for (const SolverSite& s : sites) {
    if (s.opcode != OP_ALGEBRA_SOLVER && s.opcode != OP_ODE) continue;
    narrow += s.theta_len == 1;
    wide += s.theta_len == 3;
  }
  expect_true("data c stays out of theta in one ODE and one algebra call",
              narrow == 2);
  expect_true("parameter c travels in theta in the others", wide == 2);

  Executor ex(std::move(m.program));
  std::vector<double> grad((size_t)ex.n_params());
  for (int64_t i = 0; i < ex.n_params(); ++i)
    ex.params_data()[i] = 0.1 - 0.05 * (double)i;
  const double lp = ex.gradient(grad.data());
  expect_true("finite mixed log density", std::isfinite(lp));
  for (double g : grad) expect_true("finite mixed gradient", std::isfinite(g));
}

}  // namespace

int main() {
  check_against_annotated();
  check_mixed_calls();
  check_same_program("solver_udf_activity");
  check_same_program("kernel_udf_activity");
  return finish("test_udf_activity");
}
