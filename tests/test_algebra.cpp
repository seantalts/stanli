// Legacy algebra_solver end to end and at the kernel seam.  This pins the
// easy-to-miss contract that the initial guess can select a root but receives
// no adjoint; only the y/theta vector is differentiated.  It also exercises
// the compiled MIR callback, the refusal of a system without one, explicit
// tolerances, data-only y, and map_rect's zero-job early return from stanc3's
// mother model.
#include <stanli/algebra.hpp>
#include <stanli/compile.hpp>
#include <stanli/optable.hpp>

#include "expect.hpp"
#include "stanlir_census.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect_close(const std::string& what, double got, double want,
                  double rel = 2e-8) {
  const double scale = std::max(1.0, std::fabs(want));
  if (!(std::fabs(got - want) <= rel * scale)) {
    ++failures;
    std::printf("FAIL %s: got %.17g want %.17g\n", what.c_str(), got, want);
  }
}

struct KernelRun {
  std::vector<double> value{0.0, 0.0};
  std::vector<double> jacobian{0.0, 0.0, 0.0, 0.0};
  std::vector<double> guess_adj{11.0, 12.0};
  std::vector<double> theta_adj{0.0, 0.0};
};

KernelRun run_kernel(const stanli::AlgebraSpec& spec, bool active,
                     const std::vector<double>& guess,
                     const std::vector<double>& theta,
                     const std::vector<double>& weights) {
  using namespace stanli;
  KernelRun out;
  KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] = Desc{const_cast<double*>(guess.data()), (int64_t)guess.size()};
  ctx.in[1] = Desc{const_cast<double*>(theta.data()), (int64_t)theta.size()};
  ctx.out = Desc{out.value.data(), (int64_t)out.value.size()};
  ctx.variant = active ? 1u : 0u;
  ctx.scratch = out.jacobian.data();
  ctx.udata = &spec;
  ctx.in_adj[0] = Desc{out.guess_adj.data(), (int64_t)out.guess_adj.size()};
  ctx.in_adj[1] = Desc{out.theta_adj.data(), (int64_t)out.theta_adj.size()};
  ctx.out_adj_vec =
      Desc{const_cast<double*>(weights.data()), (int64_t)weights.size()};
  const Kernel* kernel = find_kernel(OP_ALGEBRA_SOLVER);
  expect_true("algebra kernel is registered", kernel != nullptr);
  if (!kernel) return out;
  kernel->forward(ctx);
  kernel->backward(ctx);
  return out;
}

void check_kernel(const stanli::AlgebraSpec& spec, const char* path) {
  const std::vector<double> guess{0.4, 1.2};
  const std::vector<double> theta{0.3, -0.2};
  const std::vector<double> weights{0.7, -0.2};
  const double x2 = std::exp(theta[1]);
  const double x1 = 6.0 - theta[0] * x2;
  const KernelRun got = run_kernel(spec, true, guess, theta, weights);
  expect_close(std::string(path) + " solution x1", got.value[0], x1);
  expect_close(std::string(path) + " solution x2", got.value[1], x2);
  expect_close(std::string(path) + " d/dtheta1", got.theta_adj[0],
               -weights[0] * x2);
  expect_close(std::string(path) + " d/dtheta2", got.theta_adj[1],
               (-weights[0] * theta[0] + weights[1]) * x2);
  expect_true(std::string(path) + " never changes guess adjoint 1",
              got.guess_adj[0] == 11.0);
  expect_true(std::string(path) + " never changes guess adjoint 2",
              got.guess_adj[1] == 12.0);

  const KernelRun inactive = run_kernel(spec, false, guess, theta, weights);
  expect_close(std::string(path) + " inactive solution x1", inactive.value[0],
               x1);
  expect_close(std::string(path) + " inactive solution x2", inactive.value[1],
               x2);
  expect_true(std::string(path) + " inactive Jacobian is zero",
              std::all_of(inactive.jacobian.begin(), inactive.jacobian.end(),
                          [](double x) { return x == 0.0; }));
  expect_true(std::string(path) + " inactive theta adjoint stays zero",
              inactive.theta_adj[0] == 0.0 && inactive.theta_adj[1] == 0.0);
}

}  // namespace

int main() {
  using namespace stanli;
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/algebra.mir"),
                    DataMap::from_json_file("tests/fixtures/algebra.json"));

  // The solver calls and rejections of the log density's StanLIR program.
  int n_solver = 0, n_active = 0, n_inactive = 0, n_reject = 0;
  const AlgebraSpec* active_spec = nullptr;
  for (const ir::Op& op : testutil::direct_ops(cm.program))
    n_reject +=
        op.kind == ir::OpKind::Reject || op.kind == ir::OpKind::FatalError;
  for (const ir::KernelSite* site : testutil::direct_sites(cm.program)) {
    if (site->opcode != OP_ALGEBRA_SOLVER) continue;
    ++n_solver;
    if (site->variant & 1u) {
      ++n_active;
      if (!active_spec)
        active_spec = static_cast<const AlgebraSpec*>(site->udata.get());
    } else {
      ++n_inactive;
    }
  }
  expect_true("three algebra_solver calls survive lowering", n_solver == 3);
  expect_true("two theta-active algebra_solver calls", n_active == 2);
  expect_true("one data-theta algebra_solver call", n_inactive == 1);
  expect_true("empty map_rect never lowers its rejecting UDF", n_reject == 0);
  expect_true("active algebra spec is retained", active_spec != nullptr);
  if (active_spec) {
    expect_true("algebraic MIR system compiles to a StanLIR program",
                active_spec->prog != nullptr);
    check_kernel(*active_spec, "compiled callback");

    AlgebraSpec fallback;
    fallback.system_name = active_spec->system_name;
    fallback.x_r = active_spec->x_r;
    fallback.x_i = active_spec->x_i;
    fallback.relative_tolerance = active_spec->relative_tolerance;
    fallback.function_tolerance = active_spec->function_tolerance;
    fallback.max_num_steps = active_spec->max_num_steps;
    expect_true("fallback spec deliberately has no StanLIR program",
                fallback.prog == nullptr);
    // The kernel has no interpreter fallback: a system without a compiled
    // program is a lowering bug, and the kernel says so.
    bool refused = false;
    try {
      check_kernel(fallback, "interpreter callback");
    } catch (const std::logic_error& e) {
      refused =
          std::string(e.what()).find("no StanLIR program") != std::string::npos;
    }
    expect_true("a system without a StanLIR program is refused", refused);
  }

  Executor ex(std::move(cm.program));
  expect_true("guess and theta contribute four parameters", ex.n_params() == 4);
  const std::vector<double> q{0.4, 1.2, 0.3, -0.2};
  for (size_t i = 0; i < q.size(); ++i) ex.params_data()[i] = q[i];
  std::vector<double> grad(q.size(), 0.0);
  const double lp = ex.gradient(grad.data());

  const double x2 = std::exp(q[3]);
  const double x1 = 6.0 - q[2] * x2;
  const double data_x2 = std::exp(-0.1);
  const double data_x1 = 6.0 - 0.15 * data_x2;
  const double want_lp = x1 + 0.2 * x2 + 0.1 * (data_x1 + data_x2);
  expect_close("compiled model lp", lp, want_lp);
  expect_true("initial guess gradient 1 is exactly zero", grad[0] == 0.0);
  expect_true("initial guess gradient 2 is exactly zero", grad[1] == 0.0);
  expect_close("compiled model d/dtheta1", grad[2], -x2);
  expect_close("compiled model d/dtheta2", grad[3], (-q[2] + 0.2) * x2);

  // A value-only solve leaves the Jacobian scratch unused; the next full
  // gradient must refill it and reproduce the same answer.
  for (size_t i = 0; i < q.size(); ++i) ex.params_data()[i] = q[i] + 0.05;
  expect_true("value-only algebra solve is finite",
              std::isfinite(ex.forward_value_only()));
  for (size_t i = 0; i < q.size(); ++i) ex.params_data()[i] = q[i];
  std::vector<double> grad2(q.size(), 0.0);
  const double lp2 = ex.gradient(grad2.data());
  expect_close("lp after value-only solve", lp2, lp);
  for (size_t i = 0; i < grad.size(); ++i)
    expect_close("gradient after value-only solve " + std::to_string(i),
                 grad2[i], grad[i]);

  // generate_quantities recomputes the algebra_solver transformed
  // parameters before it writes them, so the compiled write_array must
  // reproduce the solutions above.
  expect_true("algebra fixture compiles write_array",
              cm.write_array && !cm.write_array->truncated);
  if (cm.write_array) {
    const std::vector<std::string> names =
        CompiledModel::csv_names(cm.write_array->columns);
    std::vector<double> row;
    Executor wex(cm.write_array->program);
    for (size_t i = 0; i < q.size(); ++i) wex.params_data()[i] = q[i];
    wex.run_forward_only();
    for (const auto& c : cm.write_array->columns) {
      const double* p = wex.value_ptr(c.slot);
      for (int64_t k = 0; k < c.len; ++k) row.push_back(p[k]);
    }
    const auto wa_value = [&](const std::string& name) {
      const auto it = std::find(names.begin(), names.end(), name);
      expect_true("write_array has " + name, it != names.end());
      return it == names.end() || row.size() != names.size()
                 ? NAN
                 : row.at(static_cast<size_t>(it - names.begin()));
    };
    expect_close("write_array default solve x1", wa_value("z.1"), x1);
    expect_close("write_array default solve x2", wa_value("z.2"), x2);
    expect_close("write_array tolerance solve x1", wa_value("z_tol.1"), x1);
    expect_close("write_array tolerance solve x2", wa_value("z_tol.2"), x2);
    expect_close("write_array data solve x1", wa_value("z_data.1"), data_x1);
    expect_close("write_array data solve x2", wa_value("z_data.2"), data_x2);
  }

  // Regression: variadic solve_newton_tol / solve_powell_tol must not leak
  // CallbackRunner / StanLirProgram strong refs inside Stan Math's arena
  // reverse_pass_callback across repeated gradient evaluations.
  {
    CompiledModel vcm =
        compile_model(slurp("tests/fixtures/algebra_shared.mir"), DataMap{});
    const AlgebraSpec* newton_spec = nullptr;
    const AlgebraSpec* powell_spec = nullptr;
    for (const ir::KernelSite* site : testutil::direct_sites(vcm.program)) {
      if (site->opcode != OP_ALGEBRA_SOLVER || (site->variant & 1u) == 0)
        continue;
      const auto* sp = static_cast<const AlgebraSpec*>(site->udata.get());
      if (sp && sp->variadic) {
        if (sp->solver == AlgebraSpec::Newton && !newton_spec)
          newton_spec = sp;
        else if (sp->solver == AlgebraSpec::Powell && !powell_spec)
          powell_spec = sp;
      }
    }
    expect_true("found active variadic newton spec",
                newton_spec && newton_spec->prog != nullptr);
    expect_true("found active variadic powell spec",
                powell_spec && powell_spec->prog != nullptr);
    if (newton_spec && powell_spec) {
      long after_first_newton = -1;
      long after_first_powell = -1;
      Executor vex(std::move(vcm.program));
      for (int rep = 0; rep < 20; ++rep) {
        const double gate = 1.0;
        const double w = 0.5 + 0.1 * rep;
        vex.params_data()[0] = gate;
        vex.params_data()[1] = w;
        double g[2] = {0.0, 0.0};
        const double lp = vex.gradient(g);
        // gate > 0 -> 8 solver calls each returning w, plus -0.5*(gate^2 + w^2)
        expect_close("variadic lp", lp, -0.5 * (gate * gate + w * w) + 8.0 * w);
        expect_close("variadic d/dgate", g[0], -gate);
        expect_close("variadic d/dwanted", g[1], -w + 8.0);
        if (rep == 0) {
          after_first_newton = newton_spec->prog.use_count();
          after_first_powell = powell_spec->prog.use_count();
        }
      }
      expect_true("variadic value-only finite",
                  std::isfinite(vex.forward_value_only()));
      expect_true("variadic newton prog.use_count stable",
                  newton_spec->prog.use_count() == after_first_newton);
      expect_true("variadic powell prog.use_count stable",
                  powell_spec->prog.use_count() == after_first_powell);

      // Regression: non-finite theta (NaN / +-Inf) must make KINSOL's
      // f_system/jacobian throw domain_error immediately rather than hanging
      // inside KINLineSearch (where NaN <= alpha_cond is always false).
      const Kernel* n_kernel = find_kernel(OP_ALGEBRA_SOLVER);
      const int64_t n_out = newton_spec->prog->n_outputs();
      const int64_t n_th = newton_spec->prog->callback.n_theta;
      for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity()}) {
        for (uint32_t var : {0u, 1u}) {
          std::vector<double> guess(static_cast<size_t>(n_out), 1.0);
          std::vector<double> theta(
              static_cast<size_t>(std::max<int64_t>(1, n_th)), 0.5);
          theta[0] = bad;
          std::vector<double> sol(static_cast<size_t>(n_out), 0.0);
          std::vector<double> scratch(static_cast<size_t>(n_out * n_out), 0.0);
          KernelCtx kctx;
          kctx.n_in = 2;
          kctx.in[0] = Desc{guess.data(), n_out};
          kctx.in[1] = Desc{theta.data(), static_cast<int64_t>(theta.size())};
          kctx.out = Desc{sol.data(), n_out};
          kctx.variant = var;
          kctx.scratch = scratch.data();
          kctx.udata = newton_spec;
          bool threw_domain = false;
          try {
            n_kernel->forward(kctx);
          } catch (const std::domain_error&) {
            threw_domain = true;
          }
          expect_true(
              "newton rejects non-finite system output with domain_error",
              threw_domain);
        }
      }
    }
  }

  // Regression: algebra_bwd matches Stan Math's partialPivLu().solve(adj) on
  // a singular Jacobian without throwing (solve_newton.hpp / solve_powell.hpp).
  {
    CompiledModel scm =
        compile_model(slurp("tests/fixtures/algebra_shared.mir"), DataMap{});
    const AlgebraSpec* sing_spec = nullptr;
    for (const ir::KernelSite* site : testutil::direct_sites(scm.program)) {
      if (site->opcode != OP_ALGEBRA_SOLVER || (site->variant & 1u) == 0)
        continue;
      const auto* sp = static_cast<const AlgebraSpec*>(site->udata.get());
      if (sp && sp->prog != nullptr) {
        sing_spec = sp;
        break;
      }
    }
    expect_true("found active algebra spec for singular-J test",
                sing_spec != nullptr);
    if (sing_spec) {
      const int64_t n = sing_spec->prog->n_outputs();
      const int64_t n_th = sing_spec->prog->callback.n_theta;
      const Kernel* kernel = find_kernel(OP_ALGEBRA_SOLVER);
      std::vector<double> guess(static_cast<size_t>(n), 0.5);
      std::vector<double> theta(static_cast<size_t>(std::max<int64_t>(1, n_th)),
                                1.0);
      std::vector<double> sol(static_cast<size_t>(n), 0.5);
      // Singular J: rank-1 all-ones (or 0 for n == 1).
      std::vector<double> J_sing(static_cast<size_t>(n * n),
                                 n == 1 ? 0.0 : 1.0);
      std::vector<double> g_adj(static_cast<size_t>(n), 0.0);
      std::vector<double> th_adj(theta.size(), 0.0);
      std::vector<double> w(static_cast<size_t>(n), 0.0);
      w[0] = 1.0;
      KernelCtx ctx;
      ctx.n_in = 2;
      ctx.in[0] = Desc{guess.data(), n};
      ctx.in[1] = Desc{theta.data(), static_cast<int64_t>(theta.size())};
      ctx.out = Desc{sol.data(), n};
      ctx.variant = 1u;
      ctx.scratch = J_sing.data();
      ctx.udata = sing_spec;
      ctx.in_adj[0] = Desc{g_adj.data(), n};
      ctx.in_adj[1] = Desc{th_adj.data(), static_cast<int64_t>(th_adj.size())};
      ctx.out_adj_vec = Desc{w.data(), n};
      bool threw = false;
      try {
        kernel->backward(ctx);
      } catch (...) {
        threw = true;
      }
      expect_true("singular J algebra_bwd matches Stan Math (does not throw)",
                  !threw);
      expect_true("singular J guess_adj untouched",
                  std::all_of(g_adj.begin(), g_adj.end(),
                              [](double v) { return v == 0.0; }));
    }
  }

  return finish("test_algebra");
}
