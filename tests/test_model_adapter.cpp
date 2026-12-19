// PureExecutorModel's double log_prob_value, value_and_grad, and log_prob_grad
// against the bare Executor::gradient they wrap: same value, same adjoints,
// bitwise, plus the rejected-point path and internal-error propagation.
#include "models.hpp"

#include "../runtime/src/pure_executor_model.hpp"
#include <stanli/compile.hpp>

#include <stan/callbacks/logger.hpp>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int failures = 0;
static void expect(const std::string& what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}
static void expect_eq(const std::string& what, double got, double want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %-20s got %.17g want %.17g\n", what.c_str(), got, want);
  }
}
static std::string slurp(const std::string& p) {
  std::ifstream f(p);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int main() {
  using namespace stanli;

  // A rejected point is -inf. An internal invariant failing is a bug, and
  // it reaches the caller instead of passing as a rejection.
  {
    OpList g;
    const int x = g.add_slot(1, true);
    const int lp = g.add_slot(1, false);
    g.add_op(OP_CATEGORICAL, {x}, lp);  // malformed: one input
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    PureExecutorModel model(ex.executor());
    Eigen::VectorXd q(1);
    q(0) = 0.5;
    bool escaped = false;
    try {
      (void)model.log_prob_value(q);
    } catch (const std::logic_error&) {
      escaped = true;
    }
    expect("internal error escapes log_prob_value", escaped);
    Eigen::VectorXd grad;
    double f = 0;
    escaped = false;
    try {
      model.value_and_grad(q, f, grad);
    } catch (const std::logic_error&) {
      escaped = true;
    }
    expect("internal error escapes value_and_grad", escaped);
    stan::callbacks::logger logger;
    escaped = false;
    try {
      model.log_prob_grad(q, f, grad, logger);
    } catch (const std::logic_error&) {
      escaped = true;
    }
    expect("internal error escapes log_prob_grad", escaped);
  }

  {
    auto m = testmodels::eight_schools();
    OpListRunner ex(std::move(m.graph));
    testmodels::fill_eight_schools_data(m, ex);
    const int NP = 10;
    PureExecutorModel model(ex.executor());

    const double qs[3][NP] = {
        {4.0, 1.0, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8},
        {0.0, -1.5, 1.2, 0.8, -1.1, 0.05, -0.3, 0.9, -1.4, 0.2},
        {-2.5, 0.3, -0.7, 1.5, 0.6, -0.9, 1.1, 0.4, -0.2, -1.3}};

    for (int c = 0; c < 3; ++c) {
      ex.param_ptr(m.mu)[0] = qs[c][0];
      ex.param_ptr(m.log_tau)[0] = qs[c][1];
      for (int i = 0; i < 8; ++i) ex.param_ptr(m.theta_tilde)[i] = qs[c][2 + i];
      double grad_bare[NP];
      const double lp_bare = ex.gradient(grad_bare);

      Eigen::VectorXd q(NP);
      for (int i = 0; i < NP; ++i) q(i) = qs[c][i];
      double f = 0.0;
      Eigen::VectorXd g;
      model.value_and_grad(q, f, g);

      const std::string tag = "case" + std::to_string(c);
      expect_eq(tag + " vg lp", f, lp_bare);
      for (int i = 0; i < NP; ++i)
        expect_eq(tag + " vg g" + std::to_string(i), g(i), grad_bare[i]);

      stan::callbacks::logger logger;
      model.log_prob_grad(q, f, g, logger);
      expect_eq(tag + " direct lp", f, lp_bare);
      for (int i = 0; i < NP; ++i)
        expect_eq(tag + " direct g" + std::to_string(i), g(i), grad_bare[i]);
      const double lp_val = model.log_prob_value(q);
      expect_eq(tag + " direct value", lp_val, lp_bare);
    }
  }

  {
    const std::string mir = slurp("tests/fixtures/rejectprint.mir");
    DataMap d = DataMap::from_json("{\"N\": 200, \"lim\": 2.5}");
    CompiledModel cm = compile_model(mir, d);
    Executor ex(std::move(cm.program));
    PureExecutorModel model(ex);
    const int64_t n = ex.n_params();

    Eigen::VectorXd q(n);
    for (int64_t i = 0; i < n; ++i) q(i) = 0.1;
    double f = 0.0;
    Eigen::VectorXd g;
    model.value_and_grad(q, f, g);
    expect("rejected point is -inf", std::isinf(f) && f < 0);
    for (int64_t i = 0; i < n; ++i)
      expect_eq("rejected g" + std::to_string(i), g(i), 0.0);

    stan::callbacks::logger logger;
    model.log_prob_grad(q, f, g, logger);
    expect("rejected direct lp is -inf", std::isinf(f) && f < 0);
    for (int64_t i = 0; i < n; ++i)
      expect_eq("rejected direct g" + std::to_string(i), g(i), 0.0);
    const double lp_val = model.log_prob_value(q);
    expect("rejected direct value is -inf", std::isinf(lp_val) && lp_val < 0);
  }

  // Reuse one pre-sized gradient vector across valid, rejected, and valid
  // proposals. The rejected proposal must be -inf with every component zero,
  // and the valid proposal after it must match a fresh executor bit for bit.
  {
    const std::string mir = slurp("tests/fixtures/island_guard_chain.mir");
    const std::string data = slurp("tests/fixtures/island_guard_chain.json");
    CompiledModel cm = compile_model(mir, DataMap::from_json(data));
    Executor ex(std::move(cm.program));
    PureExecutorModel model(ex);
    const int64_t n = ex.n_params();
    expect("reuse: two parameters", n == 2);

    const double points[3][2] = {{-1.5, 2.0}, {0.0, -1.0}, {3.0, 1.5}};
    auto fresh = [&](const double* p, double& f, Eigen::VectorXd& g) {
      CompiledModel cm2 = compile_model(mir, DataMap::from_json(data));
      Executor ex2(std::move(cm2.program));
      PureExecutorModel model2(ex2);
      Eigen::VectorXd q(n);
      for (int64_t i = 0; i < n; ++i) q(i) = p[i];
      stan::callbacks::logger logger;
      model2.log_prob_grad(q, f, g, logger);
    };

    Eigen::VectorXd grad(n);
    const double* storage = grad.data();
    stan::callbacks::logger logger;
    for (int k = 0; k < 3; ++k) {
      const std::string tag = "reuse point" + std::to_string(k);
      Eigen::VectorXd q(n);
      for (int64_t i = 0; i < n; ++i) q(i) = points[k][i];
      double f = 0;
      model.log_prob_grad(q, f, grad, logger);
      expect(tag + " kept the vector's storage",
             grad.data() == storage && grad.size() == n);
      if (k == 1) {
        expect(tag + " rejected is -inf", std::isinf(f) && f < 0);
        for (int64_t i = 0; i < n; ++i)
          expect_eq(tag + " g" + std::to_string(i), grad(i), 0.0);
        continue;
      }
      double f_fresh = 0;
      Eigen::VectorXd g_fresh;
      fresh(points[k], f_fresh, g_fresh);
      expect(tag + " is finite", std::isfinite(f));
      expect_eq(tag + " lp", f, f_fresh);
      for (int64_t i = 0; i < n; ++i) {
        expect(tag + " g" + std::to_string(i) + " nonzero", grad(i) != 0.0);
        expect_eq(tag + " g" + std::to_string(i), grad(i), g_fresh(i));
      }
    }
  }

  if (failures == 0) std::printf("test_model_adapter OK\n");
  return failures == 0 ? 0 : 1;
}
