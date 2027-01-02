// Runtime solver controls, runtime callback integer/data arguments, runtime
// DAE times, map_rect runtime integer data, nested/reduce_sum solvers, and
// truthful @vjp calls inside solver callbacks — checked on both InterpRunner
// and JitRunner (when ir::jit_available()) under STANLI_VERIFY_IR=1 and
// STANLI_POISON_SCRATCH=1.
#include "model_test.hpp"

#include <stanli/algebra.hpp>
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/laplace_marginal.hpp>
#include <stanli/ode.hpp>
#include <stanli/optable.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

using Eval = stanli::test::ModelEval;

CompiledModel compile_source(const std::string& name, const std::string& src,
                             const std::string& data_json = "{}",
                             const CompileOptions& opts = {}) {
  return stanli::test::compile_model_source(name, src, data_json, opts);
}
Eval eval_interp(const ir::StanLirProgram& prog, const std::vector<double>& p,
                 ReduceExecutionContext* team = nullptr) {
  return stanli::test::eval_model_interp(prog, p, team);
}
Eval eval_jit(const ir::StanLirProgram& prog, const std::vector<double>& p,
              const std::string& label,
              ReduceExecutionContext* team = nullptr) {
  return stanli::test::eval_model_jit(prog, p, label, false, team);
}
std::vector<double> central_fd(const ir::StanLirProgram& prog,
                               const std::vector<double>& p,
                               double eps = 1e-6) {
  return stanli::test::model_central_fd(prog, p, eps);
}
void check_close(const std::string& label, double got, double want,
                 double rel_tol) {
  stanli::test::check_model_close(label, got, want, rel_tol);
}

int max_kernel_n_in(const ir::StanLirProgram& prog, uint16_t opcode) {
  int best = -1;
  const ir::Module& m = *prog.module;
  const uint32_t fn =
      prog.ad.fwdbwd_fn != ir::kNone ? prog.ad.fwdbwd_fn : prog.plain_fn;
  std::vector<ir::RegionId> stack{m.functions[fn].body};
  while (!stack.empty()) {
    const ir::Region& r = m.region(stack.back());
    stack.pop_back();
    for (ir::OpId oi : r.ops) {
      const ir::Op op = m.op(oi);
      if (op.kind == ir::OpKind::CallKernel && op.aux < m.sites.size() &&
          m.sites[op.aux].opcode == opcode)
        best = std::max(best, (int)m.sites[op.aux].n_in);
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
    }
  }
  return best;
}

void check_model(const std::string& label, const std::string& src,
                 const std::string& data_json, const std::vector<double>& p,
                 double want_lp, const std::vector<double>& want_grad,
                 double tol = 1e-6, bool check_fd = true,
                 const CompileOptions& opts = {},
                 ReduceExecutionContext* team = nullptr,
                 uint16_t check_opcode = 0, int want_n_in = -1) {
  CompiledModel cm = compile_source(label, src, data_json, opts);
  const ir::StanLirProgram& prog = *cm.program.program;
  if (want_n_in >= 0) {
    const int got = max_kernel_n_in(prog, check_opcode);
    if (got != want_n_in) {
      std::fprintf(stderr, "FAIL %s kernel n_in: got=%d want=%d\n",
                   label.c_str(), got, want_n_in);
      ++failures;
    }
  }
  const Eval interp = eval_interp(prog, p, team);
  check_close(label + " interp lp", interp.lp, want_lp, tol);
  expect_true(label + " interp grad size",
              interp.grad.size() == want_grad.size());
  for (size_t i = 0; i < want_grad.size() && i < interp.grad.size(); ++i)
    check_close(label + " interp grad[" + std::to_string(i) + "]",
                interp.grad[i], want_grad[i], tol);
  if (ir::jit_available()) {
    const Eval jit = eval_jit(prog, p, label, team);
    check_close(label + " jit==interp lp", jit.lp, interp.lp, 1e-12);
    for (size_t i = 0; i < interp.grad.size() && i < jit.grad.size(); ++i)
      check_close(label + " jit==interp grad[" + std::to_string(i) + "]",
                  jit.grad[i], interp.grad[i], 1e-12);
  }
  if (check_fd) {
    const std::vector<double> fd = central_fd(prog, p);
    for (size_t i = 0; i < interp.grad.size() && i < fd.size(); ++i)
      check_close(label + " grad vs fd[" + std::to_string(i) + "]",
                  interp.grad[i], fd[i], 1e-4);
  }
}

// Runtime int scalar, runtime array[] int, and runtime data-only real arguments
// inside model callbacks (with compile_model's default log(k) Jacobian).
void test_runtime_callback_args() {
  const double k = 0.5;
  const double jac_lp = std::log(k);
  const double jac_g = 1.0;

  check_model("ode_runtime_int_and_real_args",
              R"(
functions {
  vector rhs(real t, vector y, real k, int m, real scale) {
    return -(m * scale) * k * y;
  }
}
parameters { real<lower=0> k; }
model {
  real s = 0.0;
  for (m in 1:2) {
    int mm = k > 100.0 ? m + 1 : m;
    real r = k > 100.0 ? 0.5 : 1.0;
    array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0.0, {1.0}, k, mm, r);
    s += ys[1][1];
  }
  target += s;
})",
              "{}", {std::log(k)}, std::exp(-k) + std::exp(-2.0 * k) + jac_lp,
              {(-std::exp(-k) - 2.0 * std::exp(-2.0 * k)) * k + jac_g}, 1e-6);

  // Runtime array[] int packed into theta.
  check_model("ode_runtime_int_array_arg",
              R"(
functions {
  vector rhs(real t, vector y, real k, array[] int ws) {
    return -(ws[1] + ws[2]) * k * y;
  }
}
parameters { real<lower=0> k; }
model {
  array[2] int ws = k > 100.0 ? {1, 1} : {1, 2};
  array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0.0, {1.0}, k, ws);
  target += ys[1][1];
})",
              "{}", {std::log(k)}, std::exp(-3.0 * k) + jac_lp,
              {-3.0 * k * std::exp(-3.0 * k) + jac_g}, 1e-6);

  // Runtime int arg in solve_newton and integrate_1d.
  check_model("algebra_runtime_int_arg",
              R"(
functions {
  vector sys(vector x, real k, int p) {
    return [x[1] - p * k]';
  }
}
parameters { real<lower=0> k; }
model {
  int p = k > 100.0 ? 1 : 3;
  vector[1] x = solve_newton(sys, [1.0]', k, p);
  target += x[1];
})",
              "{}", {std::log(k)}, 3.0 * k + jac_lp, {3.0 * k + jac_g}, 1e-6);

  check_model("quadrature_runtime_int_arg",
              R"(
functions {
  real integrand(real x, real xc, array[] real theta, array[] real x_r,
                 array[] int x_i) {
    return theta[1] * x_i[1] * x;
  }
}
parameters { real<lower=0> k; }
model {
  array[1] int x_i = k > 100.0 ? {1} : {4};
  real q = integrate_1d(integrand, 0.0, 1.0, {k}, rep_array(0.0, 0), x_i);
  target += q;
})",
              "{}", {std::log(k)}, 2.0 * k + jac_lp, {2.0 * k + jac_g}, 1e-6);

  // Effectful integer-returning _lp argument passed directly into ode_rk45
  // must execute exactly once (not once in get_ints and again in get_active).
  check_model("ode_effectful_int_lp_arg_once",
              R"(
functions {
  int pick_rate_lp(real x) {
    target += x;
    return x > 0.0 ? 2 : 1;
  }
  vector rhs(real t, vector y, int m) {
    return -m * y;
  }
}
parameters { real x; }
model {
  array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0.0, {1.0}, pick_rate_lp(x));
  target += ys[1][1];
})",
              "{}", {0.25}, 0.25 + std::exp(-2.0), {1.0}, 1e-6);
  check_model("ode_effectful_int_array_lp_arg_once",
              R"(
functions {
  array[] int pick_rates_lp(real x) {
    target += 3.0 * x;
    return x > 0.0 ? {1, 2} : {1, 1};
  }
  vector rhs(real t, vector y, array[] int ws) {
    return -(ws[1] + ws[2]) * y;
  }
}
parameters { real x; }
model {
  array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0.0, {1.0}, pick_rates_lp(x));
  target += ys[1][1];
})",
              "{}", {0.25}, 0.75 + std::exp(-3.0), {3.0}, 1e-6);
}

// Runtime data-only solver tolerances and max_steps inside model rolled loops
// across all 5 solver families (asserting kernel n_in carries controls!).
void test_runtime_controls() {
  const double k = 0.6;
  const double jac_lp = std::log(k);
  const double jac_g = 1.0;
  const double y = std::exp(-k);
  const double gy = -k * y;
  const double y_half = std::exp(-0.5 * k);
  const double gy_half = -0.5 * k * y_half;

  // Rolled loops over data arrays produce runtime data expressions that stanc3
  // accepts as `data` and StanlIR lowers to runtime solver control inputs.
  check_model("ode_rk45_runtime_tol",
              R"(
functions {
  vector rhs(real t, vector y, real k) { return -k * y; }
}
data { int<lower=1> M; array[M] real rtols; array[M] int steps; }
parameters { real<lower=0> k; }
model {
  for (i in 1:M) {
    array[1] vector[1] ys = ode_rk45_tol(rhs, [1.0]', 0.0, {1.0},
                                         rtols[i], rtols[i], steps[i], k);
    target += ys[1][1];
  }
})",
              R"({"M": 2, "rtols": [1e-8, 1e-7], "steps": [10000, 9000]})",
              {std::log(k)}, 2.0 * y + jac_lp, {2.0 * gy + jac_g}, 1e-6, true,
              {}, nullptr, OP_ODE, 5);

  check_model("ode_adjoint_runtime_tol",
              R"(
functions {
  vector rhs(real t, vector y, real k) { return -k * y; }
}
data { int<lower=1> M; array[M] real rtols; array[M] int steps; }
parameters { real<lower=0> k; }
model {
  for (i in 1:M) {
    array[1] vector[1] ys = ode_adjoint_tol_ctl(
        rhs, [1.0]', 0.0, {1.0}, rtols[i], rep_vector(rtols[i], 1),
        rtols[i], rep_vector(rtols[i], 1), rtols[i], rtols[i],
        steps[i], 100, 1, 1, 1, k);
    target += ys[1][1];
  }
})",
              R"({"M": 2, "rtols": [1e-8, 1e-7], "steps": [10000, 9000]})",
              {std::log(k)}, 2.0 * y + jac_lp, {2.0 * gy + jac_g}, 1e-5, true,
              {}, nullptr, OP_ODE_ADJOINT, 5);

  check_model(
      "dae_runtime_tol",
      R"(
functions {
  vector res(real t, vector yy, vector yp, real k) {
    return yp + k * yy;
  }
}
data { int<lower=1> M; array[M] real rtols; array[M] int steps;
       array[M] real t0s; array[M] real t1s; }
parameters { real<lower=0> k; }
model {
  for (i in 1:M) {
    array[1] vector[1] ys = dae_tol(res, [1.0]', [-k]', t0s[i], {t1s[i]},
                                    rtols[i], rtols[i], steps[i], k);
    target += ys[1][1];
  }
})",
      R"({"M": 2, "rtols": [1e-8, 1e-7], "steps": [10000, 9000], "t0s": [0.0, 0.5], "t1s": [1.0, 1.0]})",
      {std::log(k)}, y + y_half + jac_lp, {gy + gy_half + jac_g}, 1e-5, true,
      {}, nullptr, OP_DAE, 6);

  check_model("solve_newton_runtime_tol",
              R"(
functions {
  vector sys(vector x, real k) { return [x[1] * x[1] - k]'; }
}
data { int<lower=1> M; array[M] real ftols; array[M] int steps; }
parameters { real<lower=0> k; }
model {
  for (i in 1:M) {
    vector[1] x = solve_newton_tol(sys, [1.0]', 1e-3, ftols[i], steps[i], k);
    target += x[1];
  }
})",
              R"({"M": 2, "ftols": [1e-8, 1e-7], "steps": [200, 180]})",
              {std::log(k)}, 2.0 * std::sqrt(k) + jac_lp,
              {k / std::sqrt(k) + jac_g}, 1e-6, true, {}, nullptr,
              OP_ALGEBRA_SOLVER, 3);

  check_model("integrate_1d_runtime_tol",
              R"(
functions {
  real integrand(real x, real xc, array[] real theta, array[] real x_r,
                 array[] int x_i) {
    return exp(-theta[1] * x);
  }
}
data { int<lower=1> M; array[M] real rtols; }
parameters { real<lower=0> k; }
model {
  for (i in 1:M) {
    real q = integrate_1d(integrand, 0.0, 1.0, {k}, rep_array(0.0, 0),
                          rep_array(0, 0), rtols[i]);
    target += q;
  }
})",
              R"({"M": 2, "rtols": [1e-8, 1e-7]})", {std::log(k)},
              2.0 * (1.0 - y) / k + jac_lp,
              {2.0 * (k * y - (1.0 - y)) / k + jac_g}, 1e-6, true, {}, nullptr,
              OP_QUADRATURE, 4);
}

// Runtime t0 and ts in dae() (without tolerances, n_in == 5).
void test_dae_runtime_times() {
  const double k = 0.7;
  const double jac_lp = std::log(k);
  const double jac_g = 1.0;
  const double y0 = std::exp(-k * 1.0);
  const double y1 = std::exp(-k * 0.6);
  const double g0 = -k * 1.0 * y0;
  const double g1 = -k * 0.6 * y1;
  check_model("dae_runtime_t0_ts",
              R"(
functions {
  vector res(real t, vector yy, vector yp, real k) {
    return yp + k * yy;
  }
}
data { int<lower=1> M; array[M] real t0s; array[M] real t1s; }
parameters { real<lower=0> k; }
model {
  for (i in 1:M) {
    array[1] vector[1] ys = dae(res, [1.0]', [-k]', t0s[i], {t1s[i]}, k);
    target += ys[1][1];
  }
})",
              R"({"M": 2, "t0s": [0.2, 0.4], "t1s": [1.2, 1.0]})",
              {std::log(k)}, y0 + y1 + jac_lp, {g0 + g1 + jac_g}, 1e-5, true,
              {}, nullptr, OP_DAE, 5);
}

// map_rect with runtime 2D integer data inside a rolled loop.
void test_map_rect_runtime_int_data() {
  const double a = 0.5;
  const double b0 = 1.2;
  const double b1 = -0.3;
  // Iter 1: {{2, 3}, {4, 1}} -> 5a + 2b0 + 5a + 4b1 = 10a + 2b0 + 4b1
  // Iter 2: {{1, 2}, {3, 2}} -> 3a + 1b0 + 5a + 3b1 =  8a + 1b0 + 3b1
  const double lp = 18.0 * a + 3.0 * b0 + 7.0 * b1;
  check_model(
      "map_rect_runtime_xi",
      R"(
functions {
  vector job(vector phi, vector theta, data array[] real x_r,
             data array[] int x_i) {
    return [(x_i[1] + x_i[2]) * phi[1] + x_i[1] * theta[1] * x_r[1]]';
  }
}
data {
  int<lower=1> M;
  array[2, 1] real x_r;
  array[M, 2, 2] int x_is;
}
parameters { real a; array[2] real b; }
model {
  vector[1] phi = [a]';
  array[2] vector[1] thetas = {[b[1]]', [b[2]]'};
  for (m in 1:M) {
    vector[2] r = map_rect(job, phi, thetas, x_r, x_is[m]);
    target += sum(r);
  }
})",
      R"({"M": 2, "x_r": [[1.0], [1.0]], "x_is": [[[2, 3], [4, 1]], [[1, 2], [3, 2]]]})",
      {a, b0, b1}, lp, {18.0, 3.0, 7.0}, 1e-10);
}

// Nested solver (ODE RHS calling solve_newton) and multi-threaded reduce_sum
// containing an ODE solver.
void test_higher_order_composition() {
  const double k = 0.4;
  const double jac_lp = std::log(k);
  const double jac_g = 1.0;
  const double y = std::exp(-k);
  const double gy = -k * y;
  check_model("nested_ode_solve_newton",
              R"(
functions {
  vector inner_sys(vector r, real k, real y1) {
    return [r[1] - k * y1]';
  }
  vector outer_rhs(real t, vector y, real k) {
    vector[1] r = solve_newton(inner_sys, [k * y[1]]', k, y[1]);
    return -r;
  }
}
parameters { real<lower=0> k; }
model {
  array[1] vector[1] ys = ode_rk45(outer_rhs, [1.0]', 0.0, {1.0}, k);
  target += ys[1][1];
})",
              "{}", {std::log(k)}, y + jac_lp, {gy + jac_g}, 1e-5);

  // Nested solver inside generated quantities: solve_newton still needs the
  // inner ode_rk45 Jacobian to solve exp(-x) - 0.5 = 0 -> x = log(2).
  {
    CompiledModel cm = compile_source("gq_nested_solve_newton_ode", R"(
functions {
  vector rhs(real t, vector y, real x) { return -x * y; }
  vector sys(vector x, real target_y) {
    array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0.0, {1.0}, x[1]);
    return [ys[1][1] - target_y]';
  }
}
parameters { real theta; }
model { target += -0.5 * square(theta); }
generated quantities {
  real root = solve_newton(sys, [0.5]', 0.5)[1];
})");
    expect_true("gq_nested_solve_newton_ode write_array present",
                cm.write_array && !cm.write_array->truncated);
    if (cm.write_array && cm.write_array->program.program) {
      const ir::StanLirProgram& wa = *cm.write_array->program.program;
      const double p[1] = {0.0};
      const auto run_wa = [&](bool with_jit) {
        ir::InterpRunner runner(*wa.module, wa.ad, ir::kNone, wa.plain_fn);
        std::shared_ptr<const ir::JitRunner> jit;
        if (with_jit) {
          ir::JitPolicy policy;
          policy.mode = ir::JitMode::Force;
          policy.count_runs = true;
          ir::JitEntries e;
          e.write_array = wa.plain_fn;
          jit = ir::JitRunner::compile(*wa.module, e, policy,
                                       "gq_nested_solve_newton_ode");
          expect_true("gq_nested_solve_newton_ode JIT compiled",
                      jit && jit->compiled());
          runner.set_jit(jit);
        }
        std::vector<double> out((size_t)wa.n_outputs(), 0.0);
        runner.write_array(p, out.data());
        if (with_jit)
          expect_true("gq_nested_solve_newton_ode JIT ran",
                      jit && jit->jit_runs() > 0);
        return out.back();
      };
      const double got_i = run_wa(false);
      check_close("gq_nested_solve_newton_ode interp root", got_i,
                  std::log(2.0), 1e-5);
      if (ir::jit_available()) {
        const double got_j = run_wa(true);
        check_close("gq_nested_solve_newton_ode jit==interp root", got_j, got_i,
                    1e-12);
      }
    }
  }

  CompileOptions opts;
  opts.reduce_sum_threads = 4;
  opts.reduce_sum_min_chunk_ns = 0;
  ReduceExecutionContext team(4);
  double want_lp = jac_lp;
  double want_g = jac_g;
  for (int i = 1; i <= 4; ++i) {
    const double t = 0.25 * i;
    want_lp += std::exp(-k * t);
    want_g += -k * t * std::exp(-k * t);
  }
  check_model("reduce_sum_with_ode",
              R"(
functions {
  vector rhs(real t, vector y, real k) { return -k * y; }
  real partial(array[] real ts, int start, int end, real k) {
    real s = 0.0;
    for (i in 1:size(ts)) {
      array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0.0, {ts[i]}, k);
      s += ys[1][1];
    }
    return s;
  }
}
data { array[4] real ts; }
parameters { real<lower=0> k; }
model {
  target += reduce_sum(partial, ts, 1, k);
})",
              R"({"ts": [0.25, 0.5, 0.75, 1.0]})", {std::log(k)}, want_lp,
              {want_g}, 1e-5, true, opts, &team, OP_REDUCE_SUM, 1);
}

// Truthful @vjp inside an ODE callback agrees with central FD and exact
// formula.
void test_truthful_vjp_in_ode() {
  const double k = 0.5;
  const double y = 1.0 / std::sqrt(1.0 + 2.0 * k);
  const double gy = -k / std::pow(1.0 + 2.0 * k, 1.5);
  check_model("ode_truthful_vjp",
              R"(
functions {
  real sq_vjp(real x, real z, real dz) { return dz * 2.0 * x; }
  @vjp(sq_vjp)
  real sq(real x) { return x * x; }
  vector rhs(real t, vector y, real k) { return -k * sq(y[1]) * y; }
}
parameters { real<lower=0> k; }
model {
  array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0.0, {1.0}, k);
  target += ys[1][1];
})",
              "{}", {std::log(k)}, y + std::log(k), {gy + 1.0}, 1e-6);
}

// RK45 step limit resets after each output observation (matching Boost.Odeint's
// checked_observer), so max_num_steps = 5 succeeds across 6 output times.
void test_rk45_step_budget_resets_per_observation() {
  const double k = 1.0;
  double want_lp = 0.0;
  double want_g = 0.0;
  for (int i = 1; i <= 6; ++i) {
    const double t = 0.5 * i;
    const double y = std::exp(k * t);
    want_lp += y;
    want_g += t * y;
  }
  check_model("ode_rk45_step_budget_per_obs",
              R"(
functions {
  vector rhs(real t, vector y, real k) { return k * y; }
}
parameters { real k; }
model {
  array[6] vector[1] ys = ode_rk45_tol(
      rhs, [1.0]', 0.0, {0.5, 1.0, 1.5, 2.0, 2.5, 3.0}, 1e-6, 1e-6, 5, k);
  target += sum(ys[:, 1]);
})",
              "{}", {k}, want_lp, {want_g}, 1e-5);
}

// Repeated cached KINSOL solves must match fresh solves bitwise (no leaked
// internal monitoring state such as kin_omega or kin_update_fnorm_sub).
void test_kinsol_repeated_solves_bitwise_fresh() {
  CompiledModel cm = compile_source("kinsol_repeated_fresh", R"(
functions {
  vector sys(vector x, real y) {
    return [x[1] * x[1] * x[1] - y]';
  }
}
parameters { real y; }
model {
  vector[1] x = solve_newton_tol(sys, [1.0]', 1e-10, 1e-6, 100, y);
  target += x[1];
})");
  const ir::StanLirProgram& prog = *cm.program.program;
  const std::vector<double> p{0.032614444693064362};

  // Fresh runner baseline.
  const Eval fresh = eval_interp(prog, p);

  // Reuse the same runner (and AlgebraState/KinsolCache) repeatedly.
  ir::InterpRunner reused(*prog.module, prog.ad, prog.plain_fn);
  for (int rep = 0; rep < 3; ++rep) {
    std::vector<double> g(p.size(), 0.0);
    const double lp = reused.gradient(p.data(), 1.0, g.data());
    expect_true(
        "kinsol repeated lp bitwise == fresh (rep " + std::to_string(rep) + ")",
        lp == fresh.lp);
    expect_true("kinsol repeated grad bitwise == fresh (rep " +
                    std::to_string(rep) + ")",
                g.size() == fresh.grad.size() && g[0] == fresh.grad[0]);
  }
}

void test_dae_direct_jac_and_parity() {
  // 1. Nonlinear 3-state Robertson-style DAE: verify interp and JIT are
  //    bit-identical (both take the analytical IDASetJacFn path).
  {
    CompiledModel cm = compile_source("dae_direct_jac_robertson", R"(
functions {
  vector robertson_res(real t, vector yy, vector yp, vector k) {
    vector[3] res;
    res[1] = yp[1] + k[1] * yy[1] - k[2] * yy[2] * yy[3];
    res[2] = yp[2] - k[1] * yy[1] + k[2] * yy[2] * yy[3] + k[3] * square(yy[2]);
    res[3] = yy[1] + yy[2] + yy[3] - 1.0;
    return res;
  }
}
parameters {
  vector<lower=-0.5, upper=0.5>[3] log_k;
}
model {
  vector[3] k = [0.04, 1.0e4, 3.0e7]' .* exp(log_k);
  vector[3] yy0 = [1.0, 0.0, 0.0]';
  vector[3] yp0 = [-k[1], k[1], 0.0]';
  array[3] vector[3] sol = dae_tol(robertson_res, yy0, yp0, 0.0,
                                   {0.4, 4.0, 40.0}, 1e-10, 1e-10, 10000, k);
  target += sol[1, 1] + 1e4 * sol[2, 2] + sol[3, 3];
})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const std::vector<double> p{0.1, -0.05, 0.08};
    const Eval interp = eval_interp(prog, p);
    if (ir::jit_available()) {
      const Eval jit = eval_jit(prog, p, "dae_direct_jac_robertson");
      expect_true("dae direct jac interp/jit lp bitwise equal",
                  interp.lp == jit.lp && std::isfinite(jit.lp));
      expect_true("dae direct jac interp/jit grad size match",
                  interp.grad.size() == jit.grad.size());
      for (size_t i = 0; i < interp.grad.size() && i < jit.grad.size(); ++i) {
        expect_true(
            "dae direct jac interp/jit grad[" + std::to_string(i) +
                "] bitwise equal",
            interp.grad[i] == jit.grad[i] && std::isfinite(jit.grad[i]));
      }
    } else {
      expect_true("dae direct jac interp lp finite", std::isfinite(interp.lp));
    }
  }

  // 2. Callback reject() thrown inside a DAE solve unwinds cleanly as a
  //    StanliRejectionError / runtime_error without crashing or poisoning
  //    state.
  {
    CompiledModel cm = compile_source("dae_direct_jac_reject", R"(
functions {
  vector bad_res(real t, vector yy, vector yp, real k) {
    if (t > 0.05) reject("boom");
    vector[1] res;
    res[1] = yp[1] - k * yy[1];
    return res;
  }
}
parameters { real k; }
model {
  array[2] vector[1] sol = dae_tol(bad_res, [1.0]', [k]', 0.0,
                                   {0.2, 0.5}, 1e-8, 1e-8, 1000, k);
  target += sol[2, 1];
})");
    const ir::StanLirProgram& prog = *cm.program.program;
    bool threw_reject = false;
    try {
      if (ir::jit_available())
        (void)eval_jit(prog, {-0.5}, "dae_direct_jac_reject");
      else
        (void)eval_interp(prog, {-0.5});
    } catch (const std::exception& e) {
      threw_reject = std::string(e.what()).find("boom") != std::string::npos;
    }
    expect_true("dae reject propagates cleanly through IDAS callbacks",
                threw_reject);
  }

  // 3. Algebra solver with retained data-only x_r and zero active theta
  //    (n_theta == 0, n_xr > 0) checks direct Jacobian input slot packing.
  {
    CompiledModel cm = compile_source("algebra_no_theta_with_xr", R"(
functions {
  vector sys(vector x, vector y, data array[] real x_r, data array[] int x_i) {
    return [x[1] * x[1] - x_r[1]]';
  }
}
data { real a; }
transformed data {
  array[1] real x_r = {a};
  array[0] int x_i;
}
parameters { real z; }
model {
  vector[0] y_empty;
  vector[1] x = algebra_solver(sys, [1.5]', y_empty, x_r, x_i);
  vector[1] y = algebra_solver_newton(sys, [1.5]', y_empty, x_r, x_i);
  target += -0.5 * square(z) + x[1] + y[1];
})",
                                      R"({"a": 4.0})");
    const ir::StanLirProgram& prog = *cm.program.program;
    bool saw_xr_only = false;
    for (const ir::KernelSite& site : prog.module->sites) {
      if (site.opcode == OP_ALGEBRA_SOLVER && site.udata) {
        const auto* sp = static_cast<const AlgebraSpec*>(site.udata.get());
        if (sp && sp->prog && sp->prog->callback.n_theta == 0 &&
            sp->prog->callback.n_xr > 0)
          saw_xr_only = true;
      }
    }
    expect_true("algebra test actually has n_theta == 0 && n_xr > 0",
                saw_xr_only);
    const Eval interp = eval_interp(prog, {0.3});
    // Legacy algebra_solver defaults to function_tolerance = 1e-6.
    expect_true("algebra n_theta=0 xr>0 interp lp == -0.045 + 4",
                std::fabs(interp.lp - (-0.5 * 0.09 + 4.0)) < 1e-5);
    if (ir::jit_available()) {
      const Eval jit = eval_jit(prog, {0.3}, "algebra_no_theta_with_xr");
      expect_true("algebra n_theta=0 xr>0 interp/jit lp bitwise equal",
                  interp.lp == jit.lp);
      expect_true("algebra n_theta=0 xr>0 interp/jit grad bitwise equal",
                  interp.grad.size() == 1 && jit.grad.size() == 1 &&
                      interp.grad[0] == jit.grad[0]);
    }
  }
}

void test_direct_callback_expansion_and_runtime_data_cache() {
  // 1. Expanded exact_direct_callback whitelist: trig, hyperbolic, inverse
  //    trig, log1p/expm1, fmax/fmin, atan2, hypot, log_diff_exp, multiply_log.
  {
    CompiledModel cm = compile_source("ode_direct_expanded_ops", R"(
functions {
  vector rhs(real t, vector y, real a) {
    real u = 0.2 * y[1];
    real v = 0.1 * a;
    real s = sin(u + 0.1 * t) + cos(u + 0.2 * t) + tan(u)
             + sinh(u) + cosh(u)
             + asin(u) + acos(u) + atan(u + v)
             + log1p(u) + expm1(u);
    real b = fmax(y[1], 0.5) + fmin(y[1], 1.5)
             + atan2(u + 0.3, v + 0.7) + hypot(u + 0.3, v + 0.4)
             + log_diff_exp(v + 1.0, u + 0.1) + lmultiply(v + 0.2, y[1] + 0.5);
    return [-a * (0.01 * s + 0.01 * b) * y[1]]';
  }
}
parameters { real<lower=0> a; }
model {
  array[2] vector[1] sol = ode_rk45_tol(rhs, [1.0]', 0.0, {0.2, 0.5},
                                        1e-10, 1e-10, 10000, a);
  target += sol[2, 1];
})");
    const ir::StanLirProgram& prog = *cm.program.program;
    bool saw_direct_rk = false;
    for (const ir::KernelSite& site : prog.module->sites) {
      if (site.opcode == OP_ODE && site.udata) {
        const auto* sp = static_cast<const OdeSpec*>(site.udata.get());
        if (sp && sp->direct_rk_enabled) saw_direct_rk = true;
      }
    }
    expect_true("expanded trig/min/max/etc ODE enables direct_rk",
                saw_direct_rk);
    const std::vector<double> p{std::log(0.8)};
    const Eval interp = eval_interp(prog, p);
    const std::vector<double> fd = central_fd(prog, p);
    expect_true("expanded direct_rk interp finite",
                std::isfinite(interp.lp) && interp.grad.size() == 1 &&
                    std::isfinite(interp.grad[0]));
    expect_true("expanded direct_rk grad matches central FD",
                fd.size() == 1 && std::fabs(interp.grad[0] - fd[0]) <=
                                      1e-5 * std::max(1.0, std::fabs(fd[0])));
    if (ir::jit_available()) {
      const Eval jit = eval_jit(prog, p, "ode_direct_expanded_ops");
      expect_true("expanded direct_rk interp/jit lp bitwise equal",
                  interp.lp == jit.lp);
      expect_true("expanded direct_rk interp/jit grad bitwise equal",
                  jit.grad.size() == 1 && interp.grad[0] == jit.grad[0]);
    }
  }

  // 2. Runtime-varying non-autodiff data inside a rolled ODE loop stays out of
  //    sensitivity lanes (theta_active == false, is_runtime_data == true).
  {
    CompiledModel cm = compile_source("ode_runtime_data_no_sens", R"(
functions {
  vector rhs(real t, vector y, real k_data) {
    return [-k_data * y[1]]';
  }
}
data { int N; array[N] real k_arr; }
parameters { real z; }
model {
  for (i in 1:N) {
    array[1] vector[1] sol = ode_rk45_tol(rhs, [1.0]', 0.0, {1.0},
                                          1e-10, 1e-10, 10000, k_arr[i]);
    target += sol[1, 1];
  }
  target += -0.5 * square(z);
})",
                                      R"({"N": 2, "k_arr": [0.5, 1.0]})");
    const ir::StanLirProgram& prog = *cm.program.program;
    bool checked = false;
    for (const ir::KernelSite& site : prog.module->sites) {
      if (site.opcode == OP_ODE && site.udata) {
        const auto* sp = static_cast<const OdeSpec*>(site.udata.get());
        expect_true("runtime data ODE marks arg is_runtime_data",
                    sp && sp->args.size() == 1 && sp->args[0].is_runtime_data);
        expect_true("runtime data ODE clears theta sensitivity bit",
                    (site.variant & 0x2u) == 0u);
        checked = true;
      }
    }
    expect_true("runtime data ODE site inspected", checked);
    const Eval interp = eval_interp(prog, {0.2});
    const double want = std::exp(-0.5) + std::exp(-1.0) - 0.5 * 0.04;
    expect_true("runtime data ODE lp matches exact",
                std::fabs(interp.lp - want) < 1e-8);
    expect_true(
        "runtime data ODE grad == -0.2",
        interp.grad.size() == 1 && std::fabs(interp.grad[0] - (-0.2)) < 1e-12);
    if (ir::jit_available()) {
      const Eval jit = eval_jit(prog, {0.2}, "ode_runtime_data_no_sens");
      expect_true("runtime data ODE interp/jit bitwise equal",
                  interp.lp == jit.lp && jit.grad.size() == 1 &&
                      interp.grad[0] == jit.grad[0]);
    }
  }

  // 3. Mixed active param + runtime-varying data: only the active param is
  //    differentiated inside the callback.
  {
    CompiledModel cm = compile_source("ode_mixed_param_and_runtime_data", R"(
functions {
  vector rhs(real t, vector y, real k_param, real scale_data) {
    return [-k_param * scale_data * y[1]]';
  }
}
data { int N; array[N] real scales; }
parameters { real<lower=0> k; }
model {
  for (i in 1:N) {
    array[1] vector[1] sol = ode_rk45_tol(rhs, [1.0]', 0.0, {1.0},
                                          1e-10, 1e-10, 10000, k, scales[i]);
    target += sol[1, 1];
  }
})",
                                      R"({"N": 2, "scales": [0.5, 1.5]})");
    const ir::StanLirProgram& prog = *cm.program.program;
    bool checked = false;
    for (const ir::KernelSite& site : prog.module->sites) {
      if (site.opcode == OP_ODE && site.udata) {
        const auto* sp = static_cast<const OdeSpec*>(site.udata.get());
        expect_true("mixed ODE arg[0] active, arg[1] runtime_data",
                    sp && sp->args.size() == 2 &&
                        !sp->args[0].is_runtime_data &&
                        sp->args[1].is_runtime_data);
        checked = true;
      }
    }
    expect_true("mixed ODE site inspected", checked);
    const double k = 0.7;
    const Eval interp = eval_interp(prog, {std::log(k)});
    const double want_lp =
        std::exp(-0.5 * k) + std::exp(-1.5 * k) + std::log(k);
    const double want_g =
        k * (-0.5 * std::exp(-0.5 * k) - 1.5 * std::exp(-1.5 * k)) + 1.0;
    expect_true("mixed ODE lp matches exact",
                std::fabs(interp.lp - want_lp) < 1e-7);
    expect_true(
        "mixed ODE grad matches exact",
        interp.grad.size() == 1 && std::fabs(interp.grad[0] - want_g) < 1e-6);
  }

  // 4. Unrolled identical solver calls share one compiled StanLirProgram.
  {
    CompiledModel cm = compile_source("ode_callback_dedup_cache", R"(
functions {
  vector rhs(real t, vector y, real k) { return [-k * y[1]]'; }
}
parameters { real<lower=0> k; }
model {
  array[1] vector[1] s1 = ode_rk45_tol(rhs, [1.0]', 0.0, {0.5}, 1e-8, 1e-8, 1000, k);
  array[1] vector[1] s2 = ode_rk45_tol(rhs, [1.0]', 0.0, {1.0}, 1e-8, 1e-8, 1000, k);
  array[1] vector[1] s3 = ode_rk45_tol(rhs, [1.0]', 0.0, {1.5}, 1e-8, 1e-8, 1000, k);
  array[1] vector[1] s4 = ode_rk45_tol(rhs, [1.0]', 0.0, {2.0}, 1e-8, 1e-8, 1000, k);
  target += s1[1, 1] + s2[1, 1] + s3[1, 1] + s4[1, 1];
})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const ir::StanLirProgram* first = nullptr;
    int count = 0;
    for (const ir::KernelSite& site : prog.module->sites) {
      if (site.opcode == OP_ODE && site.udata) {
        const auto* sp = static_cast<const OdeSpec*>(site.udata.get());
        if (sp && sp->prog) {
          if (!first) first = sp->prog.get();
          expect_true("unrolled ODE callback shares cached program",
                      sp->prog.get() == first);
          ++count;
        }
      }
    }
    expect_true("found 4 unrolled ODE sites sharing one program", count == 4);
  }

  // 5. ops_work_ns counts solver kernels conservatively so a serial reduce_sum
  //    with 2 ODE calls emits the serial-fallback notice.
  {
    const std::string src = R"(
functions {
  vector rhs(real t, vector y, real k) { return [-k * y[1]]'; }
  real ps(array[] int ids, int start, int end, real k) {
    array[1] vector[1] s1 = ode_rk45_tol(rhs, [1.0]', 0.0, {0.5}, 1e-8, 1e-8, 1000, k);
    array[1] vector[1] s2 = ode_rk45_tol(rhs, [1.0]', 0.0, {1.0}, 1e-8, 1e-8, 1000, k);
    return s1[1, 1] + s2[1, 1];
  }
}
data { array[4] int ids; }
parameters { real<lower=0> k; }
model {
  target += reduce_sum(ps, ids, 1, k);
})";
    CompileOptions opts;
    opts.reduce_sum_min_chunk_ns = 30000;
    CompiledModel cm =
        compile_source("ode_rs_notice", src, R"({"ids": [1, 2, 3, 4]})", opts);
#if defined(STAN_THREADS) && !defined(__EMSCRIPTEN__)
    expect_true("serial reduce_sum with 2 ODE calls reports notice",
                !cm.reduce_sum_notice.empty());
#else
    (void)cm;
#endif
  }
}

void test_ode_bdf_sparse_16_state_and_adjoint_10_state() {
  // 16-state sparse chain via ode_bdf_tol exercises make_fast_dense_linsol
  // (n=16) and flat sparse sensitivity RHS (nz_cols/nz_vals).
  {
    const CompiledModel cm = compile_source("ode_bdf_sparse_16", R"(
functions {
  vector chain16(real t, vector y, real k1, real k2) {
    vector[16] dydt;
    real drive = k1 * (1.0 + 0.1 * cos(t));
    dydt[1] = -drive * y[1];
    for (i in 2:16) {
      real rate = (i % 2 == 0) ? k2 : k1;
      dydt[i] = rate * (y[i - 1] - 0.5 * y[i]);
    }
    return dydt;
  }
}
parameters {
  real<lower=0.05, upper=2.0> k1;
  real<lower=0.05, upper=2.0> k2;
  real<lower=0.1, upper=5.0> y0_1;
}
model {
  vector[16] y0 = rep_vector(0.0, 16);
  y0[1] = y0_1;
  array[3] real ts = {0.5, 1.0, 1.5};
  array[3] vector[16] sol =
      ode_bdf_tol(chain16, y0, 0.0, ts, 1e-10, 1e-10, 10000, k1, k2);
  target += sum(sol[3]) + 0.5 * sol[2, 4] - 0.2 * square(k1 - 0.4)
            - 0.2 * square(k2 - 0.6) - 0.1 * square(y0_1 - 1.5);
})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const std::vector<double> p{std::log(0.4), std::log(0.6), std::log(1.5)};
    const Eval interp = eval_interp(prog, p);
    const std::vector<double> fd = central_fd(prog, p, 1e-6);
    for (size_t i = 0; i < p.size(); ++i)
      check_close("ode_bdf_sparse_16 fd[" + std::to_string(i) + "]",
                  interp.grad[i], fd[i], 1e-4);
    if (ir::jit_available()) {
      const Eval jit = eval_jit(prog, p, "ode_bdf_sparse_16");
      expect_true("ode_bdf_sparse_16 jit==interp lp", jit.lp == interp.lp);
      for (size_t i = 0; i < p.size(); ++i)
        expect_true(
            "ode_bdf_sparse_16 jit==interp grad[" + std::to_string(i) + "]",
            jit.grad[i] == interp.grad[i]);
    }
  }
  // 10-state (> 8) adjoint ODE with cos/sin forcing exercises lifted
  // kMaxCachedJacStates=32, make_fast_dense_linsol (n=10), and row-major
  // adjoint/quadrature RHS products.
  {
    const CompiledModel cm = compile_source("ode_adj_10_state", R"(
functions {
  vector chain10(real t, vector y, real k1, real k2) {
    vector[10] dydt;
    real f = k1 * (1.0 + 0.15 * sin(t) + 0.1 * cos(2.0 * t));
    dydt[1] = -f * y[1];
    for (i in 2:10) {
      dydt[i] = k2 * y[i - 1] - 0.3 * k1 * y[i];
    }
    return dydt;
  }
}
parameters {
  real<lower=0.05, upper=2.0> k1;
  real<lower=0.05, upper=2.0> k2;
  real<lower=0.1, upper=5.0> y0_1;
}
model {
  vector[10] y0 = rep_vector(0.0, 10);
  y0[1] = y0_1;
  array[3] real ts = {0.4, 0.8, 1.2};
  array[3] vector[10] sol = ode_adjoint_tol_ctl(
      chain10, y0, 0.0, ts, 1e-10, rep_vector(1e-10, 10), 1e-10,
      rep_vector(1e-10, 10), 1e-10, 1e-10, 10000, 100, 1, 2, 2, k1, k2);
  target += sum(sol[3]) + 0.25 * sol[1, 3];
})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const std::vector<double> p{std::log(0.45), std::log(0.55), std::log(1.3)};
    const Eval interp = eval_interp(prog, p);
    const std::vector<double> fd = central_fd(prog, p, 1e-6);
    for (size_t i = 0; i < p.size(); ++i)
      check_close("ode_adj_10_state fd[" + std::to_string(i) + "]",
                  interp.grad[i], fd[i], 1e-4);
    if (ir::jit_available()) {
      const Eval jit = eval_jit(prog, p, "ode_adj_10_state");
      expect_true("ode_adj_10_state jit==interp lp", jit.lp == interp.lp);
      for (size_t i = 0; i < p.size(); ++i)
        expect_true(
            "ode_adj_10_state jit==interp grad[" + std::to_string(i) + "]",
            jit.grad[i] == interp.grad[i]);
    }
  }

  // Throw-then-retry regression: if a callback throws mid-Jacobian, seed[r]
  // must be reset so a subsequent same-sized solve on a reused runner is exact.
  {
    const CompiledModel cm = compile_source("ode_bdf_throw_retry", R"(
functions {
  vector rhs_throw(real t, vector y, real k1, real k2) {
    if (k1 > 1.0 && t > 0.25) reject("boom");
    vector[3] dydt;
    real f = k1 * (1.0 + 0.1 * cos(t));
    dydt[1] = -f * y[1];
    dydt[2] = k2 * y[1] - 0.5 * y[2];
    dydt[3] = 0.5 * y[2];
    return dydt;
  }
}
parameters {
  real<lower=0.05, upper=3.0> k1;
  real<lower=0.05, upper=3.0> k2;
}
model {
  vector[3] y0 = [1.0, 0.2, 0.0]';
  array[2] real ts = {0.5, 1.0};
  array[2] vector[3] sol =
      ode_bdf_tol(rhs_throw, y0, 0.0, ts, 1e-10, 1e-10, 10000, k1, k2);
  target += sum(sol[2]);
})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const std::vector<double> bad{std::log(2.0), std::log(0.5)};
    const std::vector<double> good{std::log(0.4), std::log(0.5)};
    const Eval fresh = eval_interp(prog, good);
    ir::InterpRunner reused(*prog.module, prog.ad, prog.plain_fn);
    std::vector<double> g(good.size(), 0.0);
    bool threw = false;
    try {
      (void)reused.gradient(bad.data(), 1.0, g.data());
    } catch (const std::exception&) {
      threw = true;
    }
    expect_true("ode_bdf_throw_retry threw on bad point", threw);
    g.assign(good.size(), 0.0);
    const double lp = reused.gradient(good.data(), 1.0, g.data());
    expect_true("ode_bdf_throw_retry retry lp == fresh", lp == fresh.lp);
    for (size_t i = 0; i < good.size(); ++i)
      expect_true(
          "ode_bdf_throw_retry retry grad == fresh[" + std::to_string(i) + "]",
          g[i] == fresh.grad[i]);
  }
}

void test_direct_callback_matvec_and_callback_loop_roll() {
  auto bits_eq = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
  };
  auto check_ode_cb_jac_parity = [&](const std::string& label,
                                     const OdeSpec& spec,
                                     const std::vector<double>& y,
                                     const std::vector<double>& theta) {
    const ir::StanLirProgram& cb = *spec.prog;
    const size_t n_y = y.size();
    const size_t n_th = theta.size();
    double t = 0.35;
    const double* inputs[4] = {&t, y.data(), nullptr, nullptr};
    size_t nin = 2;
    if (n_th > 0) inputs[nin++] = theta.data();
    if (!spec.x_r.empty()) inputs[nin++] = spec.x_r.data();

    std::vector<double> f_i(n_y, 0.0), jy_i(n_y * n_y, 0.0),
        jth_i(n_y * std::max<size_t>(1, n_th), 0.0);
    double* cols_i[4] = {nullptr, jy_i.data(), n_th ? jth_i.data() : nullptr,
                         nullptr};
    int64_t stride[4] = {0, (int64_t)n_y, (int64_t)n_th, 0};
    ir::JacobianIo io_i{inputs, f_i.data(), cols_i, stride};
    ir::InterpRunner interp_cb(*cb.module, cb.ad, cb.plain_fn);
    expect_true(label + " cb interp engine",
                interp_cb.gradient_jit() == nullptr);
    interp_cb.callback_jacobian(io_i);

    if (ir::jit_available()) {
      ir::JitPolicy jp;
      jp.mode = ir::JitMode::Force;
      jp.min_ops = 1;
      jp.loop_min_ops = 1;
      jp.compile = ir::JitCompile::Inline;
      ir::JitEntries entries;
      entries.fwd = cb.ad.fwd_fn;
      entries.bwd = cb.ad.bwd_fn;
      entries.jacobian = true;
      auto jit = ir::JitRunner::compile(*cb.module, entries, jp, label);
      expect_true(label + " cb forced JIT compiled", jit && jit->compiled());
      ir::InterpRunner jit_cb(*cb.module, cb.ad, cb.plain_fn);
      jit_cb.set_jit(jit);
      expect_true(label + " cb native jacobian entry",
                  jit_cb.gradient_jit() == jit.get() &&
                      jit_cb.fast_callback().has_jac());
      std::vector<double> f_j(n_y, 0.0), jy_j(n_y * n_y, 0.0),
          jth_j(n_y * std::max<size_t>(1, n_th), 0.0);
      double* cols_j[4] = {nullptr, jy_j.data(), n_th ? jth_j.data() : nullptr,
                           nullptr};
      ir::JacobianIo io_j{inputs, f_j.data(), cols_j, stride};
      jit_cb.callback_jacobian(io_j);
      for (size_t k = 0; k < n_y; ++k)
        expect_true(label + " cb jac f bitwise", bits_eq(f_i[k], f_j[k]));
      for (size_t k = 0; k < jy_i.size(); ++k)
        expect_true(label + " cb jac jy bitwise", bits_eq(jy_i[k], jy_j[k]));
      for (size_t k = 0; k < n_y * n_th; ++k)
        expect_true(label + " cb jac jth bitwise", bits_eq(jth_i[k], jth_j[k]));
    }
  };

  // 1. OP_MATVEC (data matrix * active vector) qualifies for direct_rk,
  //    matches central FD, and agrees bitwise between pure-interpreter and
  //    forced-JIT native callback Jacobian execution.
  {
    const CompiledModel cm = compile_source(
        "ode_direct_matvec", R"(
functions {
  vector rhs(real t, vector y, real beta, matrix C) {
    vector[4] r = beta * (C * y);
    return -r;
  }
}
data {
  matrix[4, 4] C;
}
parameters { real<lower=0.05, upper=3.0> beta; }
model {
  array[2] vector[4] sol = ode_bdf_tol(rhs, [1.0, 0.5, 0.25, 0.1]', 0.0,
                                       {0.3, 0.7}, 1e-10, 1e-10, 10000, beta, C);
  target += sum(sol[2]);
})",
        R"({"C":[[0.4,0.1,0.0,0.0],[0.1,0.3,0.1,0.0],[0.0,0.1,0.2,0.1],[0.0,0.0,0.1,0.3]]})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const OdeSpec* ode_spec = nullptr;
    for (const ir::KernelSite& site : prog.module->sites) {
      if (site.opcode == OP_ODE && site.udata)
        ode_spec = static_cast<const OdeSpec*>(site.udata.get());
    }
    expect_true("OP_MATVEC ODE enables direct_rk",
                ode_spec && ode_spec->direct_rk_enabled && ode_spec->prog);
    if (ode_spec && ode_spec->prog)
      check_ode_cb_jac_parity("OP_MATVEC", *ode_spec, {1.0, 0.5, 0.25, 0.1},
                              {0.7});
    const std::vector<double> p{0.1};
    const Eval interp = eval_interp(prog, p);
    const std::vector<double> fd = central_fd(prog, p);
    expect_true("OP_MATVEC direct_rk interp finite",
                std::isfinite(interp.lp) && interp.grad.size() == 1 &&
                    std::isfinite(interp.grad[0]));
    expect_true("OP_MATVEC direct_rk grad matches central FD",
                fd.size() == 1 && std::fabs(interp.grad[0] - fd[0]) <=
                                      1e-5 * std::max(1.0, std::fabs(fd[0])));
    if (ir::jit_available()) {
      const Eval jit = eval_jit(prog, p, "ode_direct_matvec");
      expect_true("OP_MATVEC direct_rk jit==interp lp",
                  bits_eq(interp.lp, jit.lp));
      expect_true("OP_MATVEC direct_rk jit==interp grad",
                  jit.grad.size() == 1 && bits_eq(interp.grad[0], jit.grad[0]));
    }
  }

  // 2. 1-column OP_GEMM (active matrix * active vector) also qualifies for
  //    direct_rk, while multi-column OP_GEMM still refuses cleanly.
  {
    const CompiledModel cm = compile_source("ode_direct_gemv_active", R"(
functions {
  vector rhs(real t, vector y, real a) {
    matrix[2, 2] A = [[a, 0.2], [0.1, a + 0.3]];
    return -(A * y);
  }
}
parameters { real<lower=0.05, upper=3.0> a; }
model {
  array[2] vector[2] sol = ode_rk45_tol(rhs, [1.0, 0.5]', 0.0, {0.2, 0.6},
                                        1e-10, 1e-10, 10000, a);
  target += sum(sol[2]);
})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const OdeSpec* ode_spec = nullptr;
    for (const ir::KernelSite& site : prog.module->sites) {
      if (site.opcode == OP_ODE && site.udata)
        ode_spec = static_cast<const OdeSpec*>(site.udata.get());
    }
    expect_true("1-column OP_GEMM ODE enables direct_rk",
                ode_spec && ode_spec->direct_rk_enabled && ode_spec->prog);
    if (ode_spec && ode_spec->prog)
      check_ode_cb_jac_parity("1-col OP_GEMM", *ode_spec, {1.0, 0.5}, {0.8});
    const std::vector<double> p{0.2};
    const Eval interp = eval_interp(prog, p);
    const std::vector<double> fd = central_fd(prog, p);
    expect_true("1-column OP_GEMM direct_rk grad matches FD",
                fd.size() == 1 && std::fabs(interp.grad[0] - fd[0]) <=
                                      1e-5 * std::max(1.0, std::fabs(fd[0])));
    if (ir::jit_available()) {
      const Eval jit = eval_jit(prog, p, "ode_direct_gemv_active");
      expect_true("1-column OP_GEMM direct_rk jit==interp",
                  bits_eq(interp.lp, jit.lp) && jit.grad.size() == 1 &&
                      bits_eq(interp.grad[0], jit.grad[0]));
    }
  }
  {
    const CompiledModel cm = compile_source("ode_gemm_2col_refuses_direct", R"(
functions {
  vector rhs(real t, vector y, real a) {
    matrix[2, 2] A = [[a, 0.1], [0.2, a]];
    matrix[2, 2] B = [[y[1], 0.0], [0.0, y[2]]];
    matrix[2, 2] C = A * B;
    return [-(C[1, 1] + C[1, 2]), -(C[2, 1] + C[2, 2])]';
  }
}
parameters { real<lower=0.05, upper=3.0> a; }
model {
  array[2] vector[2] sol = ode_rk45_tol(rhs, [1.0, 0.5]', 0.0, {0.2, 0.6},
                                        1e-10, 1e-10, 10000, a);
  target += sum(sol[2]);
})");
    const ir::StanLirProgram& prog = *cm.program.program;
    bool saw_direct_rk = false;
    for (const ir::KernelSite& site : prog.module->sites) {
      if (site.opcode == OP_ODE && site.udata) {
        const auto* sp = static_cast<const OdeSpec*>(site.udata.get());
        if (sp && sp->direct_rk_enabled) saw_direct_rk = true;
      }
    }
    expect_true("multi-column OP_GEMM refuses direct_rk", !saw_direct_rk);
  }

  // 3. Nested covariance callback loops (18x18x2x2 Kronecker assembly) stay
  //    rolled instead of exploding to ~15,000 ops, while staying accurate and
  //    bitwise identical between pure-interpreter and forced-JIT execution.
  {
    const CompiledModel cm = compile_source(
        "laplace_cov_nested_loop_compact", R"(
functions {
  matrix K_kron(array[] real x, real alpha, real rho, real r_cat) {
    int N = size(x);
    matrix[N, N] K_sp = gp_exp_quad_cov(x, alpha, rho)
                        + diag_matrix(rep_vector(0.2, N));
    matrix[2, 2] C = [[1.0, r_cat], [r_cat, 1.0]];
    matrix[2 * N, 2 * N] K_full;
    for (i in 1:N) {
      for (j in 1:N) {
        real kij = K_sp[i, j];
        int ri = (i - 1) * 2;
        int rj = (j - 1) * 2;
        for (a in 1:2) {
          for (b in 1:2) {
            K_full[ri + a, rj + b] = kij * C[a, b];
          }
        }
      }
    }
    return K_full;
  }
}
data {
  int<lower=1> N;
  array[N] real x;
  array[2 * N] int<lower=0> y;
}
transformed data {
  array[2 * N] int y_idx;
  for (k in 1:(2 * N)) y_idx[k] = k;
}
parameters {
  real<lower=0.2, upper=3.0> alpha;
  real<lower=0.2, upper=3.0> rho;
  real<lower=-0.5, upper=0.5> r_cat;
}
model {
  target += laplace_marginal_poisson_log_lpmf(
      y | y_idx, rep_vector(0.0, 2 * N), 1, K_kron, (x, alpha, rho, r_cat));
})",
        R"({"N":18,"x":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8],"y":[1,2,1,0,2,1,3,1,0,2,1,2,1,1,0,2,1,3,2,1,0,1,2,1,1,0,2,1,2,1,1,2,0,1,2,1]})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const LaplaceMarginalSpec* lap_spec = nullptr;
    for (const ir::KernelSite& site : prog.module->sites) {
      if (site.opcode == OP_LAPLACE_MARGINAL && site.udata)
        lap_spec = static_cast<const LaplaceMarginalSpec*>(site.udata.get());
    }
    const size_t cov_ops =
        (lap_spec && lap_spec->prog) ? lap_spec->prog->module->num_ops() : 0;
    expect_true(
        "nested 18x18x2x2 covariance callback stays compact (<1000 ops)",
        cov_ops > 0 && cov_ops < 1000);
    if (lap_spec && lap_spec->prog) {
      const ir::StanLirProgram& cb = *lap_spec->prog;
      // CallbackFamily::Covariance packs two dummy lead slots (t, y) before
      // theta and x_r.
      std::vector<double> cb_in{0.0, 0.0, 1.1, 0.9, 0.15};
      cb_in.insert(cb_in.end(), lap_spec->x_r.begin(), lap_spec->x_r.end());
      const size_t n_out = (size_t)cb.n_outputs();
      std::vector<double> out_i(n_out, 0.0), seed(n_out, 0.0),
          grad_i(cb_in.size(), 0.0);
      for (size_t k = 0; k < n_out; ++k) seed[k] = 0.01 * (double)((k % 7) + 1);
      ir::InterpRunner interp_cb(*cb.module, cb.ad, cb.plain_fn);
      expect_true("K_kron cb interp engine",
                  interp_cb.gradient_jit() == nullptr);
      interp_cb.callback_forward(cb_in.data(), out_i.data());
      interp_cb.callback_backward(seed.data(), grad_i.data());
      if (ir::jit_available()) {
        ir::JitPolicy jp;
        jp.mode = ir::JitMode::Force;
        jp.min_ops = 1;
        jp.loop_min_ops = 1;
        jp.compile = ir::JitCompile::Inline;
        jp.count_runs = true;
        ir::JitEntries entries;
        entries.fwd = cb.ad.fwd_fn;
        entries.bwd = cb.ad.bwd_fn;
        auto jit = ir::JitRunner::compile(*cb.module, entries, jp, "K_kron_cb");
        expect_true("K_kron cb forced JIT compiled", jit && jit->compiled());
        ir::InterpRunner jit_cb(*cb.module, cb.ad, cb.plain_fn);
        jit_cb.set_jit(jit);
        const int64_t before = jit->jit_runs();
        std::vector<double> out_j(n_out, 0.0), grad_j(cb_in.size(), 0.0);
        jit_cb.callback_forward(cb_in.data(), out_j.data());
        jit_cb.callback_backward(seed.data(), grad_j.data());
        expect_true("K_kron cb JIT ran natively",
                    jit->jit_runs() >= before + 2);
        for (size_t k = 0; k < n_out; ++k)
          expect_true("K_kron cb out bitwise", bits_eq(out_i[k], out_j[k]));
        for (size_t k = 2; k < 5; ++k)
          expect_true("K_kron cb grad bitwise", bits_eq(grad_i[k], grad_j[k]));
      }
    }
    const std::vector<double> p{0.0, 0.0, 0.1};
    const Eval interp = eval_interp(prog, p);
    const std::vector<double> fd = central_fd(prog, p);
    expect_true("compact covariance callback interp finite",
                std::isfinite(interp.lp) && interp.grad.size() == 3);
    for (size_t i = 0; i < 3; ++i)
      expect_true("compact covariance callback grad matches FD[" +
                      std::to_string(i) + "]",
                  std::fabs(interp.grad[i] - fd[i]) <=
                      1e-4 * std::max(1.0, std::fabs(fd[i])));
    if (ir::jit_available()) {
      const Eval jit = eval_jit(prog, p, "laplace_cov_nested_loop_compact");
      expect_true("compact covariance callback jit==interp lp",
                  bits_eq(interp.lp, jit.lp));
      for (size_t i = 0; i < 3; ++i)
        expect_true("compact covariance callback jit==interp grad[" +
                        std::to_string(i) + "]",
                    bits_eq(interp.grad[i], jit.grad[i]));
    }
  }

  // 4. Local LoopSnapshot retry in a callback still updates
  //    unroll_trip_product_, preventing inner loops from unrolling past the
  //    cumulative trip budget.
  {
    const CompiledModel cm = compile_source("ode_cb_local_retry_unroll_cap", R"(
functions {
  vector rhs(real t, vector y, real a) {
    real acc = 0.0;
    for (i in 1:5) {
      real s = sum(head(y, i));
      for (j in 1:6) {
        acc += a * s * (0.01 * j);
      }
    }
    return [-acc, -0.1 * y[2], -0.1 * y[3], -0.1 * y[4], -0.1 * y[5]]';
  }
}
parameters { real<lower=0.05, upper=3.0> a; }
model {
  array[2] vector[5] sol = ode_rk45_tol(rhs, [1.0, 0.8, 0.6, 0.4, 0.2]', 0.0,
                                        {0.2, 0.5}, 1e-10, 1e-10, 10000, a);
  target += sol[2, 1];
})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const OdeSpec* ode_spec = nullptr;
    for (const ir::KernelSite& site : prog.module->sites) {
      if (site.opcode == OP_ODE && site.udata)
        ode_spec = static_cast<const OdeSpec*>(site.udata.get());
    }
    expect_true("local-retry callback compiled", ode_spec && ode_spec->prog);
    if (ode_spec && ode_spec->prog) {
      const ir::Module& m = *ode_spec->prog->module;
      int for_ops = 0;
      std::vector<ir::RegionId> st{m.functions[ode_spec->prog->plain_fn].body};
      while (!st.empty()) {
        const ir::Region& r = m.region(st.back());
        st.pop_back();
        for (ir::OpId oi : r.ops) {
          const ir::Op op = m.op(oi);
          if (op.kind == ir::OpKind::For) ++for_ops;
          for (int k = 0; k < op.n_regions; ++k) st.push_back(op.region_id(k));
        }
      }
      expect_true(
          "local-retry outer loop bounds unroll_trip_product_ (for_ops=" +
              std::to_string(for_ops) + ")",
          for_ops == 5);
      check_ode_cb_jac_parity("local-retry-cap", *ode_spec,
                              {1.0, 0.8, 0.6, 0.4, 0.2}, {0.7});
    }
  }
}

void test_mixed_active_runtime_data_density_in_solvers() {
  auto bits_eq = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
  };
  // 1. ODE callback calling an inlinable stdlib density (normal_lpdf) whose
  //    arguments mix active parameters/state with runtime-data callback args
  //    (regression for callback activity dropping a.is_runtime_data).
  {
    const CompiledModel cm =
        compile_source("ode_mixed_active_rtdata_density", R"(
functions {
  vector rhs_dens(real t, vector y, real mu, real sigma, vector x_obs) {
    real lp = normal_lpdf(x_obs | mu + 0.1 * y[1], sigma);
    return [-0.2 * y[1] + 0.05 * lp]';
  }
}
data {
  vector[3] x_obs;
}
parameters {
  real mu;
  real<lower=0.1, upper=5.0> sigma;
}
model {
  array[2] vector[1] sol_rk = ode_rk45_tol(
      rhs_dens, [1.0]', 0.0, {0.4, 0.8}, 1e-10, 1e-10, 10000, mu, sigma, x_obs);
  array[2] vector[1] sol_bdf = ode_bdf_tol(
      rhs_dens, [1.0]', 0.0, {0.4, 0.8}, 1e-10, 1e-10, 10000, mu, sigma, x_obs);
  target += sol_rk[2, 1] + 0.5 * sol_bdf[2, 1];
})",
                       R"({"x_obs": [0.2, -0.5, 0.9]})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const std::vector<double> pt{0.35, -0.2};
    const Eval interp = eval_interp(prog, pt);
    const std::vector<double> fd = central_fd(prog, pt, 1e-6);
    expect_true("ode_mixed_rtdata_density finite",
                std::isfinite(interp.lp) && interp.grad.size() == 2 &&
                    std::isfinite(interp.grad[0]) &&
                    std::isfinite(interp.grad[1]));
    for (size_t i = 0; i < pt.size(); ++i)
      check_close("ode_mixed_rtdata_density fd[" + std::to_string(i) + "]",
                  interp.grad[i], fd[i], 1e-5);
    if (ir::jit_available()) {
      const Eval jit = eval_jit(prog, pt, "ode_mixed_active_rtdata_density");
      expect_true("ode_mixed_rtdata_density jit==interp lp",
                  bits_eq(interp.lp, jit.lp));
      for (size_t i = 0; i < pt.size(); ++i)
        expect_true("ode_mixed_rtdata_density jit==interp grad[" +
                        std::to_string(i) + "]",
                    bits_eq(interp.grad[i], jit.grad[i]));
    }
  }

  // 2. Laplace marginal likelihood calling normal_lpdf with mixed active
  //    latent theta + active sigma + runtime-data vector y_obs and x_off.
  {
    const CompiledModel cm = compile_source(
        "laplace_mixed_active_rtdata_density", R"(
functions {
  real lik_fn(vector theta, real sigma, vector y_obs, vector x_off) {
    return normal_lpdf(y_obs | theta + x_off, sigma);
  }
  matrix cov_fn(real alpha, real rho, array[] real x) {
    return add_diag(gp_exp_quad_cov(x, alpha, rho), 1e-6);
  }
}
data {
  array[3] real x;
  vector[3] y_obs;
  vector[3] x_off;
}
parameters {
  real<lower=0.1, upper=5.0> alpha;
  real<lower=0.1, upper=5.0> rho;
  real<lower=0.1, upper=5.0> sigma;
}
model {
  target += laplace_marginal(lik_fn, (sigma, y_obs, x_off), 1,
                             cov_fn, (alpha, rho, x));
})",
        R"({"x": [0.0, 1.0, 2.0], "y_obs": [0.4, -0.2, 0.7], "x_off": [0.1, -0.1, 0.2]})");
    const ir::StanLirProgram& prog = *cm.program.program;
    const std::vector<double> pt{0.1, -0.15, -0.3};
    const Eval interp = eval_interp(prog, pt);
    const std::vector<double> fd = central_fd(prog, pt, 1e-5);
    expect_true("laplace_mixed_rtdata_density finite",
                std::isfinite(interp.lp) && interp.grad.size() == 3);
    for (size_t i = 0; i < pt.size(); ++i)
      check_close("laplace_mixed_rtdata_density fd[" + std::to_string(i) + "]",
                  interp.grad[i], fd[i], 1e-4);
    if (ir::jit_available()) {
      const Eval jit =
          eval_jit(prog, pt, "laplace_mixed_active_rtdata_density");
      expect_true("laplace_mixed_rtdata_density jit==interp lp",
                  bits_eq(interp.lp, jit.lp));
      for (size_t i = 0; i < pt.size(); ++i)
        expect_true("laplace_mixed_rtdata_density jit==interp grad[" +
                        std::to_string(i) + "]",
                    bits_eq(interp.grad[i], jit.grad[i]));
    }
  }
}

void test_kinsol_nonfinite_guards_and_reuse() {
  // 1) Finite residual with non-finite Jacobian at y = 0:
  //    (0 * 1e200) * 1e200 - theta is -theta (finite) while its reverse-mode
  //    derivative is (1 * 1e200) * 1e200 = +Inf. Both value-only and gradient
  //    calls must throw domain_error promptly inside KinsolSolve::jacobian.
  {
    const std::string src = R"(
      functions {
        vector sys(vector y, vector theta) {
          return [(y[1] * 1e200) * 1e200 - theta[1]]';
        }
      }
      data { real guess; }
      parameters { real<lower=0.1> theta; }
      model {
        vector[1] sol = solve_newton(sys, [guess]', [theta]');
        target += sol[1];
      }
    )";
    CompiledModel cm =
        compile_source("kinsol_inf_jac", src, "{\"guess\": 0.0}");
    Executor ex(std::move(cm.program));
    ex.params_data()[0] = 1.5;
    bool threw_val = false, threw_grad = false;
    try {
      (void)ex.forward_value_only();
    } catch (const std::domain_error&) {
      threw_val = true;
    }
    std::vector<double> g(1, 0.0);
    try {
      (void)ex.gradient(g.data());
    } catch (const std::domain_error&) {
      threw_grad = true;
    }
    expect_true("kinsol_inf_jac val threw domain_error", threw_val);
    expect_true("kinsol_inf_jac grad threw domain_error", threw_grad);
  }

  // 2) Finite residual/Jacobian overflowing KINSOL's internal norm/dot product
  //    into a NaN trial x while the else branch returns a finite value (1e200):
  //    only the trial-x finiteness check prevents an infinite KINLineSearch
  //    loop. Then flip theta > 0 on the SAME Executor to verify clean reuse
  //    after the callback exception.
  {
    const std::string src = R"(
      functions {
        vector sys(vector y, vector theta) {
          vector[1] r;
          if (theta[1] > 0.0) {
            r[1] = y[1] * y[1] - theta[1];
          } else {
            r[1] = y[1] < 0.0 ? 1e200 * (y[1] - 1.0) : 1e200;
          }
          return r;
        }
      }
      parameters { real theta; }
      model {
        vector[1] sol = solve_newton(sys, [-1.0]', [theta]');
        target += sol[1];
      }
    )";
    CompiledModel cm = compile_source("kinsol_trial_nan_and_reuse", src);
    Executor ex(std::move(cm.program));
    ex.params_data()[0] = -1.0;
    bool threw_val = false, threw_grad = false;
    try {
      (void)ex.forward_value_only();
    } catch (const std::domain_error&) {
      threw_val = true;
    }
    std::vector<double> g(1, 0.0);
    try {
      (void)ex.gradient(g.data());
    } catch (const std::domain_error&) {
      threw_grad = true;
    }
    expect_true("kinsol_trial_nan val threw domain_error", threw_val);
    expect_true("kinsol_trial_nan grad threw domain_error", threw_grad);

    // Reuse the exact same Executor on a valid smooth solve.
    ex.params_data()[0] = 4.0;
    const double lp = ex.gradient(g.data());
    check_close("kinsol_reuse_after_throw lp", lp, -2.0, 1e-6);
    check_close("kinsol_reuse_after_throw grad", g[0], -0.25, 1e-6);
  }
}

}  // namespace

int main() {
  test_runtime_callback_args();
  test_runtime_controls();
  test_dae_runtime_times();
  test_map_rect_runtime_int_data();
  test_higher_order_composition();
  test_truthful_vjp_in_ode();
  test_rk45_step_budget_resets_per_observation();
  test_kinsol_repeated_solves_bitwise_fresh();
  test_kinsol_nonfinite_guards_and_reuse();
  test_dae_direct_jac_and_parity();
  test_direct_callback_expansion_and_runtime_data_cache();
  test_ode_bdf_sparse_16_state_and_adjoint_10_state();
  test_direct_callback_matvec_and_callback_loop_roll();
  test_mixed_active_runtime_data_density_in_solvers();
  return finish("test_solver_runtime");
}
