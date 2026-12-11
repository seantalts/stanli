#include "expect.hpp"
#include "env_helpers.hpp"
#include "stanlir_census.hpp"
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/optable.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace stanli;

// Kernel calls of the log density's StanLIR program. A call inside a loop
// runs once per trip, so the Bernoulli calls are counted apart there.
struct Run {
  size_t ops = 0;
  int bernoulli = 0;
  int bernoulli_in_loops = 0;
  int normal = 0;
  int normal_in_loops = 0;
  int quadratic = 0;
  double lp = 0;
  std::vector<double> grad;
};

int count_opcode(const ModelProgram& g, uint16_t opcode) {
  const testutil::CallCount c = testutil::count_direct_calls(g, opcode);
  return c.outside + c.inside;
}

Run run(const std::string& name, const CompileOptions& options) {
  const std::string stem = "tests/fixtures/" + name;
  const DataMap data = DataMap::from_json(slurp(stem + ".json"));
  CompiledModel cm = compile_model(slurp(stem + ".mir"), data, 1, options);
  Run r;
  r.ops = testutil::direct_ops(cm.program).size();
  const testutil::CallCount bernoulli =
      testutil::count_direct_calls(cm.program, OP_BERNOULLI_LPMF);
  r.bernoulli = bernoulli.outside;
  r.bernoulli_in_loops = bernoulli.inside;
  r.normal = count_opcode(cm.program, OP_NORMAL_LPDF);
  r.normal_in_loops =
      testutil::count_direct_calls(cm.program, OP_NORMAL_LPDF).inside;
  r.quadratic = count_opcode(cm.program, OP_LINEAR_GAUSSIAN_LPDF);
  Executor ex(std::move(cm.program));
  const int64_t n = ex.n_params();
  r.grad.assign((size_t)n, 0.0);
  for (int64_t i = 0; i < n; ++i)
    ex.params_data()[i] = 0.3 - 0.45 * (double)(i % 3) + 0.1 * (double)i;
  r.lp = ex.gradient(r.grad.data());
  return r;
}

bool same_bits(const Run& a, const Run& b) {
  return a.ops == b.ops && a.grad.size() == b.grad.size() &&
         std::memcmp(&a.lp, &b.lp, sizeof(double)) == 0 &&
         std::memcmp(a.grad.data(), b.grad.data(),
                     a.grad.size() * sizeof(double)) == 0;
}

bool close(const Run& a, const Run& b) {
  if (a.grad.size() != b.grad.size()) return false;
  const auto near = [](double x, double y) {
    return std::abs(x - y) <= 1e-12 * std::max(1.0, std::abs(y));
  };
  bool ok = near(a.lp, b.lp);
  for (size_t i = 0; i < a.grad.size(); ++i) ok &= near(a.grad[i], b.grad[i]);
  return ok;
}

// fast_math_shared on Stan Math vars, at run()'s point: mu = 0.3 and
// sigma = exp(-0.05), with the log Jacobian of sigma's lower bound and the
// density's constants, as the compiled model's gradient includes them.
Run shared_reference() {
  using stan::math::var;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/fast_math_shared.json"));
  const std::vector<double> x = data.at("x").r;
  const std::vector<double> y = data.at("y").r;
  var mu = 0.3, u = -0.05;
  const var sigma = stan::math::exp(u);
  var lp = u;
  for (size_t n = 0; n < x.size(); ++n)
    lp += stan::math::normal_lpdf<false>(y[n], mu * x[n] + mu, sigma);
  lp.grad();
  Run r;
  r.lp = lp.val();
  r.grad = {mu.adj(), u.adj()};
  stan::math::recover_memory();
  return r;
}

void test_active_duplicates_merge() {
  CompileOptions off, on;
  on.fast_math = true;
  const Run base = run("fast_math_cse", CompileOptions{});
  const Run slow = run("fast_math_cse", off);
  const Run fast = run("fast_math_cse", on);
  expect_true("default options match explicit false", same_bits(base, slow));
  // Default keeps CmdStan's order: the loop stays, and each trip evaluates
  // its branch's Bernoulli call and pulls its gradient back on its own
  // (merging them would add their adjoints in another order). Fast mode
  // unrolls the twelve trips (pass_unroll_density_loops), so the branches
  // fold on the data and CSE leaves two Bernoulli evaluations.
  expect_true("default keeps a Bernoulli call per branch in the loop",
              slow.bernoulli == 0 && slow.bernoulli_in_loops == 2);
  expect_true("fast merges Bernoulli duplicates",
              fast.bernoulli == 2 && fast.bernoulli_in_loops == 0);
  expect_true("fast program is no larger", fast.ops <= slow.ops);
  expect_true("fast cse gradient matches default", close(fast, slow));
}

// The fusion on its own. The default tier vectorizes the loop into one
// call (pass_vectorize_for_interp), whose gradient agrees with Stan Math's
// loop of scalar calls on vars. Fast
// mode unrolls the small density loop (pass_unroll_density_loops) for the
// observation collapse, which test_observations_collapse checks; with the
// collapse switched off, its gradient still agrees.
void test_shared_parameter_fuses() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  CompileOptions off, on;
  on.fast_math = true;
  const Run base = run("fast_math_shared", CompileOptions{});
  const Run slow = run("fast_math_shared", off);
  test_setenv("STANLI_NO_COLLAPSE", "1");
  const Run fast = run("fast_math_shared", on);
  test_unsetenv("STANLI_NO_COLLAPSE");
  expect_true("default options match explicit false", same_bits(base, slow));
  expect_true("default fuses the loop",
              slow.normal == 1 && slow.normal_in_loops == 0);
  expect_true("default fused gradient matches Stan Math",
              close(slow, shared_reference()));
  expect_true("fast gradient without the collapse matches default",
              close(fast, slow));
  // With the collapse, as fast mode ships, the sixteen terms become one
  // quadratic form, in a program no larger than default's fused loop.
  const Run collapsed = run("fast_math_shared", on);
  expect_true("fast fuses the loop",
              collapsed.normal == 0 && collapsed.quadratic == 1);
  expect_true("fast program is no larger", collapsed.ops <= slow.ops);
}

// Sixteen observations whose locations are mu * x[n] + mu: once fused, one
// quadratic form in mu.
void test_observations_collapse() {
  CompileOptions off, on;
  on.fast_math = true;
  const Run slow = run("fast_math_shared", off);
  const Run fast = run("fast_math_shared", on);
  expect_true("default has no quadratic form", slow.quadratic == 0);
  expect_true("fast collapses the fused density",
              fast.normal == 0 && fast.quadratic == 1);
  expect_true("fast collapsed gradient matches default", close(fast, slow));
}

// Unrolled scalar density runs that pass_collapse leaves uncollapsed must
// still be rerolled in fast-math mode so downstream GLM fusion and the JIT
// see the compact vector/rows form instead of thousands of scalar calls.
void test_uncollapsed_densities_reroll() {
  CompileOptions off, on;
  on.fast_math = true;
  const std::string stem = "tests/fixtures/partial_credit_glm_unrolled";
  const DataMap data = DataMap::from_json(slurp(stem + ".json"));
  const std::string mir = slurp(stem + ".mir");
  CompiledModel slow_cm = compile_model(mir, data, 1, off);
  CompiledModel fast_cm = compile_model(mir, data, 1, on);
  expect_true(
      "default rerolls and fuses unrolled categorical_lpmf",
      count_opcode(slow_cm.program, OP_CATEGORICAL) == 0 &&
          count_opcode(slow_cm.program, OP_CATEGORICAL_LOGIT_GLM_LPMF) > 0);
  expect_true(
      "fast rerolls and fuses uncollapsed categorical_lpmf",
      count_opcode(fast_cm.program, OP_CATEGORICAL) == 0 &&
          count_opcode(fast_cm.program, OP_CATEGORICAL_LOGIT_GLM_LPMF) > 0);
  const Run slow = run("partial_credit_glm_unrolled", off);
  const Run fast = run("partial_credit_glm_unrolled", on);
  expect_true("fast uncollapsed reroll gradient matches default",
              close(fast, slow));
}

}  // namespace

int main() {
  test_active_duplicates_merge();
  test_shared_parameter_fuses();
  test_observations_collapse();
  test_uncollapsed_densities_reroll();
  return finish("test_fast_math");
}
