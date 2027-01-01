// Stateful solver kernels (ode_rk45, ode_bdf, ode_adams, ode_adjoint_tol_ctl,
// algebra_solver, dae_tol) inside loops with parameter arguments: per-site
// LIFO state stack matching across For, While, nested loops, and conditional
// branches; clean reset on reject() and callback errors; parity against
// unrolled models and finite differences; non-loop single-slot preservation;
// and OP_PAR_FOR keeping stateful loops sequential.
#include "expect.hpp"
#include "stanlir_census.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

std::string stanc(const std::string& name, const std::string& src) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name.c_str(), r.error.c_str());
    throw std::runtime_error(name + " did not compile");
  }
  return *r.mir;
}

CompiledModel compile_source(const std::string& name, const std::string& src,
                             const std::string& data_json = "{}") {
  return compile_model(stanc(name, src), DataMap::from_json(data_json));
}

struct Eval {
  double lp = 0.0;
  std::vector<double> grad;
};

Eval eval_grad(Executor& ex, const std::vector<double>& params) {
  Eval out;
  out.grad.assign(params.size(), 0.0);
  ex.set_values(0, params.data(), params.size());
  out.lp = ex.gradient(out.grad.data());
  return out;
}

double eval_values_only(Executor& ex, const std::vector<double>& params) {
  ex.set_values(0, params.data(), params.size());
  return ex.forward_value_only();
}

std::vector<double> finite_diff_grad(Executor& ex,
                                     const std::vector<double>& params,
                                     double h = 1e-6) {
  std::vector<double> g(params.size(), 0.0);
  std::vector<double> p = params;
  for (size_t i = 0; i < params.size(); ++i) {
    p[i] = params[i] + h;
    const double lp_plus = eval_values_only(ex, p);
    p[i] = params[i] - h;
    const double lp_minus = eval_values_only(ex, p);
    p[i] = params[i];
    g[i] = (lp_plus - lp_minus) / (2.0 * h);
  }
  return g;
}

void check_close_vec(const std::string& label, const std::vector<double>& got,
                     const std::vector<double>& want, double tol) {
  if (got.size() != want.size()) {
    expect_true(label + " size mismatch", false);
    return;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    const double scale = 1.0 + std::fabs(want[i]);
    const double err = std::fabs(got[i] - want[i]);
    if (!(err <= tol * scale)) {
      std::fprintf(stderr, "  %s[%zu]: got=%.17g want=%.17g err=%.3e\n",
                   label.c_str(), i, got[i], want[i], err);
      expect_true(label + " within tolerance", false);
      return;
    }
  }
  expect_true(label + " within tolerance", true);
}

void check_close_scalar(const std::string& label, double got, double want,
                        double tol) {
  const double err = std::fabs(got - want);
  const double scale = 1.0 + std::fabs(want);
  if (!(err <= tol * scale)) {
    std::fprintf(stderr, "  %s: got=%.17g want=%.17g err=%.3e\n", label.c_str(),
                 got, want, err);
  }
  expect_true(label + " within tolerance", err <= tol * scale);
}

bool any_site_has_state_stack(const CompiledModel& cm, uint16_t opcode) {
  for (const ir::KernelSite* s : testutil::direct_sites(cm.program))
    if (s->opcode == opcode && s->state_stack) return true;
  return false;
}

std::string make_decay_data(int n) {
  std::string ts = "[";
  std::string y = "[";
  for (int i = 0; i < n; ++i) {
    if (i > 0) {
      ts += ", ";
      y += ", ";
    }
    const double t = 0.1 * (i + 1);
    const double val = std::exp(-0.4 * t) + 0.02 * std::sin(1.3 * i);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.12g", t);
    ts += buf;
    std::snprintf(buf, sizeof(buf), "%.12g", val);
    y += buf;
  }
  ts += "]";
  y += "]";
  return "{\"N\": " + std::to_string(n) + ", \"ts\": " + ts +
         ", \"yobs\": " + y + "}";
}

std::string make_decay_loop_stan(const std::string& solver_call) {
  return R"(
functions {
  vector decay(real t, vector y, real k) {
    vector[1] dy;
    dy[1] = -k * y[1];
    return dy;
  }
}
data {
  int<lower=1> N;
  array[N] real ts;
  array[N] real yobs;
}
parameters {
  real<lower=0> k;
  real<lower=0> s;
}
model {
  vector[1] y0 = [1.0]';
  k ~ normal(0.5, 1.0);
  s ~ normal(0.2, 0.5);
  for (n in 1:N) {
    array[1] vector[1] yh = )" +
         solver_call + R"(;
    yobs[n] ~ normal(yh[1][1], s);
  }
}
)";
}

std::string make_decay_unrolled_stan(int n, const std::string& solver_call) {
  // Replace ts[n] with ts[i] inside each unrolled block.
  std::string unrolled;
  for (int i = 1; i <= n; ++i) {
    std::string call = solver_call;
    const std::string needle = "ts[n]";
    const size_t pos = call.find(needle);
    if (pos != std::string::npos)
      call.replace(pos, needle.size(), "ts[" + std::to_string(i) + "]");
    unrolled += "  {\n    array[1] vector[1] yh = " + call + ";\n    yobs[" +
                std::to_string(i) + "] ~ normal(yh[1][1], s);\n  }\n";
  }
  return R"(
functions {
  vector decay(real t, vector y, real k) {
    vector[1] dy;
    dy[1] = -k * y[1];
    return dy;
  }
}
data {
  int<lower=1> N;
  array[N] real ts;
  array[N] real yobs;
}
parameters {
  real<lower=0> k;
  real<lower=0> s;
}
model {
  vector[1] y0 = [1.0]';
  k ~ normal(0.5, 1.0);
  s ~ normal(0.2, 0.5);
)" + unrolled +
         "}\n";
}

void test_ode_for_loop(const std::string& label, const std::string& call, int n,
                       double unroll_tol, double fd_tol,
                       bool check_not_parfor = false, double vo_lp_tol = 1e-6) {
  const std::string data = make_decay_data(n);
  CompiledModel loop_cm = [&] {
    if (!check_not_parfor)
      return compile_source(label + "_loop", make_decay_loop_stan(call), data);
    // Force aggressive loop outlining threshold to confirm stateful ODE loops
    // are still kept sequential.
    ChunkScope force(ChunkLayer::Loop, 4);
    return compile_source(label + "_loop", make_decay_loop_stan(call), data);
  }();
  expect_true(label + " enables state_stack",
              any_site_has_state_stack(loop_cm, OP_ODE) ||
                  any_site_has_state_stack(loop_cm, OP_ODE_ADJOINT));
  if (check_not_parfor)
    expect_true(label + " stays sequential (not outlined into OP_PAR_FOR)",
                loop_cm.parfor_chunks.empty());

  CompiledModel unrolled_cm = compile_source(
      label + "_unrolled", make_decay_unrolled_stan(n, call), data);
  expect_true(label + " unrolled stays single-slot (state_stack == false)",
              !any_site_has_state_stack(unrolled_cm, OP_ODE) &&
                  !any_site_has_state_stack(unrolled_cm, OP_ODE_ADJOINT));

  Executor loop_ex(std::move(loop_cm.program));
  Executor unrolled_ex(std::move(unrolled_cm.program));

  const std::vector<std::vector<double>> pts = {
      {std::log(0.45), std::log(0.15)},
      {std::log(1.2), std::log(0.3)},
      {std::log(0.12), std::log(0.08)},
  };
  for (size_t i = 0; i < pts.size(); ++i) {
    const std::string tag = label + " pt" + std::to_string(i);
    // Interleave values-only log_prob calls with gradient calls to confirm
    // plain Forward calls do not push or corrupt the state stack.
    const double lp_only = eval_values_only(loop_ex, pts[i]);
    const Eval got = eval_grad(loop_ex, pts[i]);
    const Eval want = eval_grad(unrolled_ex, pts[i]);
    check_close_scalar(tag + " values_only vs grad lp", lp_only, got.lp,
                       vo_lp_tol);
    check_close_scalar(tag + " lp vs unrolled", got.lp, want.lp, unroll_tol);
    check_close_vec(tag + " grad vs unrolled", got.grad, want.grad, unroll_tol);
    if (i == 0) {
      const std::vector<double> fd = finite_diff_grad(loop_ex, pts[i]);
      check_close_vec(tag + " grad vs fd", got.grad, fd, fd_tol);
    }
  }
}

void test_conditional_if_in_loop() {
  const std::string src = R"(
functions {
  vector decay(real t, vector y, real k) {
    vector[1] dy;
    dy[1] = -k * y[1];
    return dy;
  }
}
data {
  int<lower=1> N;
  array[N] int use_ode;
  array[N] real ts;
  array[N] real yobs;
}
parameters {
  real<lower=0> k;
  real<lower=0> s;
}
model {
  vector[1] y0 = [1.0]';
  k ~ normal(0.5, 1.0);
  s ~ normal(0.2, 0.5);
  for (n in 1:N) {
    if (use_ode[n]) {
      array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[n]}, k);
      yobs[n] ~ normal(yh[1][1] * (1.0 + 0.1 * n), s);
    } else {
      yobs[n] ~ normal(exp(-0.3 * ts[n]), s);
    }
  }
}
)";
  const std::string unrolled_src = R"(
functions {
  vector decay(real t, vector y, real k) {
    vector[1] dy;
    dy[1] = -k * y[1];
    return dy;
  }
}
data {
  int<lower=1> N;
  array[N] int use_ode;
  array[N] real ts;
  array[N] real yobs;
}
parameters {
  real<lower=0> k;
  real<lower=0> s;
}
model {
  vector[1] y0 = [1.0]';
  k ~ normal(0.5, 1.0);
  s ~ normal(0.2, 0.5);
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[1]}, k); yobs[1] ~ normal(yh[1][1] * 1.1, s); }
  yobs[2] ~ normal(exp(-0.3 * ts[2]), s);
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[3]}, k); yobs[3] ~ normal(yh[1][1] * 1.3, s); }
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[4]}, k); yobs[4] ~ normal(yh[1][1] * 1.4, s); }
  yobs[5] ~ normal(exp(-0.3 * ts[5]), s);
  yobs[6] ~ normal(exp(-0.3 * ts[6]), s);
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[7]}, k); yobs[7] ~ normal(yh[1][1] * 1.7, s); }
  yobs[8] ~ normal(exp(-0.3 * ts[8]), s);
}
)";
  const std::string data =
      R"({"N": 8, "use_ode": [1, 0, 1, 1, 0, 0, 1, 0],
           "ts": [0.15, 0.3, 0.45, 0.7, 0.9, 1.1, 1.4, 1.6],
           "yobs": [0.95, 0.91, 0.85, 0.78, 0.74, 0.70, 0.65, 0.60]})";
  CompiledModel loop_cm = compile_source("if_ode_loop", src, data);
  CompiledModel unrolled_cm =
      compile_source("if_ode_unrolled", unrolled_src, data);
  Executor loop_ex(std::move(loop_cm.program));
  Executor unrolled_ex(std::move(unrolled_cm.program));

  const std::vector<double> p = {std::log(0.6), std::log(0.2)};
  const Eval got = eval_grad(loop_ex, p);
  const Eval want = eval_grad(unrolled_ex, p);
  const std::vector<double> fd = finite_diff_grad(loop_ex, p);
  check_close_scalar("if_in_loop lp vs unrolled", got.lp, want.lp, 1e-12);
  check_close_vec("if_in_loop grad vs unrolled", got.grad, want.grad, 1e-12);
  check_close_vec("if_in_loop grad vs fd", got.grad, fd, 1e-5);
}

void test_nested_loops() {
  const std::string src = R"(
functions {
  vector decay(real t, vector y, real k) {
    vector[1] dy;
    dy[1] = -k * y[1];
    return dy;
  }
}
data {
  int<lower=1> G;
  int<lower=1> N;
  array[G, N] real ts;
  array[G, N] real yobs;
}
parameters {
  vector<lower=0>[G] k;
  real<lower=0> s;
}
model {
  vector[1] y0 = [1.0]';
  k ~ normal(0.5, 1.0);
  s ~ normal(0.2, 0.5);
  for (g in 1:G) {
    for (n in 1:N) {
      array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[g, n]}, k[g]);
      yobs[g, n] ~ normal(yh[1][1], s);
    }
  }
}
)";
  const std::string unrolled_src = R"(
functions {
  vector decay(real t, vector y, real k) {
    vector[1] dy;
    dy[1] = -k * y[1];
    return dy;
  }
}
data {
  int<lower=1> G;
  int<lower=1> N;
  array[G, N] real ts;
  array[G, N] real yobs;
}
parameters {
  vector<lower=0>[G] k;
  real<lower=0> s;
}
model {
  vector[1] y0 = [1.0]';
  k ~ normal(0.5, 1.0);
  s ~ normal(0.2, 0.5);
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[1, 1]}, k[1]); yobs[1, 1] ~ normal(yh[1][1], s); }
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[1, 2]}, k[1]); yobs[1, 2] ~ normal(yh[1][1], s); }
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[1, 3]}, k[1]); yobs[1, 3] ~ normal(yh[1][1], s); }
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[2, 1]}, k[2]); yobs[2, 1] ~ normal(yh[1][1], s); }
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[2, 2]}, k[2]); yobs[2, 2] ~ normal(yh[1][1], s); }
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[2, 3]}, k[2]); yobs[2, 3] ~ normal(yh[1][1], s); }
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[3, 1]}, k[3]); yobs[3, 1] ~ normal(yh[1][1], s); }
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[3, 2]}, k[3]); yobs[3, 2] ~ normal(yh[1][1], s); }
  { array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[3, 3]}, k[3]); yobs[3, 3] ~ normal(yh[1][1], s); }
}
)";
  const std::string data =
      R"({"G": 3, "N": 3,
           "ts": [[0.2, 0.5, 0.9], [0.1, 0.4, 0.8], [0.3, 0.7, 1.2]],
           "yobs": [[0.92, 0.82, 0.70], [0.95, 0.80, 0.63], [0.78, 0.55, 0.36]]})";
  CompiledModel loop_cm = compile_source("nested_ode_loop", src, data);
  CompiledModel unrolled_cm =
      compile_source("nested_ode_unrolled", unrolled_src, data);
  Executor loop_ex(std::move(loop_cm.program));
  Executor unrolled_ex(std::move(unrolled_cm.program));

  const std::vector<double> p = {std::log(0.35), std::log(0.55), std::log(0.85),
                                 std::log(0.18)};
  const Eval got = eval_grad(loop_ex, p);
  const Eval want = eval_grad(unrolled_ex, p);
  const std::vector<double> fd = finite_diff_grad(loop_ex, p);
  check_close_scalar("nested_loops lp vs unrolled", got.lp, want.lp, 1e-12);
  check_close_vec("nested_loops grad vs unrolled", got.grad, want.grad, 1e-12);
  check_close_vec("nested_loops grad vs fd", got.grad, fd, 1e-5);
}

void test_while_loop() {
  const std::string src = R"(
functions {
  vector decay(real t, vector y, real k) {
    vector[1] dy;
    dy[1] = -k * y[1];
    return dy;
  }
}
data {
  int<lower=1> N;
  array[N] real ts;
  array[N] real yobs;
}
parameters {
  real<lower=0> k;
  real<lower=0> s;
}
model {
  vector[1] y0 = [1.0]';
  k ~ normal(0.5, 1.0);
  s ~ normal(0.2, 0.5);
  int n = 1;
  while (n <= N) {
    array[1] vector[1] yh = ode_rk45(decay, y0, 0.0, {ts[n]}, k);
    yobs[n] ~ normal(yh[1][1], s);
    n += 1;
  }
}
)";
  const std::string data = make_decay_data(6);
  CompiledModel loop_cm = compile_source("while_ode_loop", src, data);
  CompiledModel unrolled_cm = compile_source(
      "while_ode_unrolled",
      make_decay_unrolled_stan(6, "ode_rk45(decay, y0, 0.0, {ts[n]}, k)"),
      data);
  Executor loop_ex(std::move(loop_cm.program));
  Executor unrolled_ex(std::move(unrolled_cm.program));

  const std::vector<double> p = {std::log(0.5), std::log(0.2)};
  const Eval got = eval_grad(loop_ex, p);
  const Eval want = eval_grad(unrolled_ex, p);
  const std::vector<double> fd = finite_diff_grad(loop_ex, p);
  check_close_scalar("while_loop lp vs unrolled", got.lp, want.lp, 1e-12);
  check_close_vec("while_loop grad vs unrolled", got.grad, want.grad, 1e-12);
  check_close_vec("while_loop grad vs fd", got.grad, fd, 1e-5);
}

void test_reject_and_recovery(const std::string& label,
                              const std::string& solver_call, bool use_rhs_fail,
                              double tol) {
  const std::string src =
      R"(
functions {
  vector decay(real t, vector y, real k, int fail_now) {
    if (fail_now && k > 1.5)
      reject("rhs rejected mid-loop");
    vector[1] dy;
    dy[1] = -k * y[1];
    return dy;
  }
}
data {
  int<lower=1> N;
  array[N] real ts;
  array[N] real yobs;
}
parameters {
  real<lower=0> k;
  real<lower=0> s;
}
model {
  vector[1] y0 = [1.0]';
  k ~ normal(0.5, 1.0);
  s ~ normal(0.2, 0.5);
  for (n in 1:N) {
    int fail_now = )" +
      std::string(use_rhs_fail ? "n == 5" : "0") +
      R"(;
    array[1] vector[1] yh = )" +
      solver_call + R"(;
)" +
      (use_rhs_fail
           ? ""
           : "    if (n == 5 && k > 1.5) reject(\"mid-loop reject\");\n") +
      R"(    yobs[n] ~ normal(yh[1][1], s);
  }
}
)";
  const std::string data = make_decay_data(10);
  CompiledModel cm = compile_source(label, src, data);
  Executor ex(std::move(cm.program));

  const std::vector<double> good_p = {std::log(0.45), std::log(0.15)};
  const std::vector<double> bad_p = {std::log(2.5), std::log(0.15)};

  const Eval baseline = eval_grad(ex, good_p);
  const double baseline_val = eval_values_only(ex, good_p);
  // Trigger mid-loop rejection multiple times (both grad and values-only).
  for (int rep = 0; rep < 3; ++rep) {
    bool threw_val = false;
    try {
      (void)eval_values_only(ex, bad_p);
    } catch (const std::exception&) {
      threw_val = true;
    }
    expect_true(
        label + " values_only throws on bad_p rep " + std::to_string(rep),
        threw_val);

    const double lp_after_val = eval_values_only(ex, good_p);
    check_close_scalar(
        label + " values_only recovered rep " + std::to_string(rep),
        lp_after_val, baseline_val, tol);

    bool threw_grad = false;
    try {
      (void)eval_grad(ex, bad_p);
    } catch (const std::exception&) {
      threw_grad = true;
    }
    expect_true(label + " grad throws on bad_p rep " + std::to_string(rep),
                threw_grad);

    const Eval after = eval_grad(ex, good_p);
    check_close_scalar(label + " lp recovered rep " + std::to_string(rep),
                       after.lp, baseline.lp, tol);
    check_close_vec(label + " grad recovered rep " + std::to_string(rep),
                    after.grad, baseline.grad, tol);
  }
}

void test_algebra_solver_in_loop() {
  const std::string src = R"(
functions {
  vector sys(vector y, vector theta, data array[] real x_r,
             data array[] int x_i) {
    vector[1] res;
    res[1] = y[1] * y[1] - theta[1];
    return res;
  }
}
data {
  int<lower=1> N;
  array[N] real scale;
  array[N] real yobs;
}
transformed data {
  array[0] real x_r;
  array[0] int x_i;
}
parameters {
  real<lower=0> a;
  real<lower=0> s;
}
model {
  a ~ normal(2.0, 1.0);
  s ~ normal(0.2, 0.5);
  vector[1] y_guess = [1.5]';
  for (n in 1:N) {
    vector[1] sol = algebra_solver(sys, y_guess, [a * scale[n]]', x_r, x_i);
    yobs[n] ~ normal(sol[1], s);
  }
}
)";
  const std::string data =
      R"({"N": 5, "scale": [0.5, 1.0, 1.5, 2.0, 2.5],
           "yobs": [1.0, 1.41, 1.73, 2.0, 2.24]})";
  CompiledModel cm = compile_source("algebra_in_loop", src, data);
  expect_true("algebra_solver enables state_stack",
              any_site_has_state_stack(cm, OP_ALGEBRA_SOLVER));
  Executor ex(std::move(cm.program));
  const std::vector<double> p = {std::log(2.1), std::log(0.2)};
  const Eval got = eval_grad(ex, p);
  const std::vector<double> fd = finite_diff_grad(ex, p);
  check_close_vec("algebra_in_loop grad vs fd", got.grad, fd, 1e-5);
}

void test_dae_in_loop() {
  const std::string src = R"(
functions {
  vector res_fn(real t, vector yy, vector yp, real k) {
    vector[1] r;
    r[1] = yp[1] + k * yy[1];
    return r;
  }
}
data {
  int<lower=1> N;
  array[N] real yobs;
}
parameters {
  real<lower=0> k;
  real<lower=0> s;
}
model {
  k ~ normal(0.5, 1.0);
  s ~ normal(0.2, 0.5);
  for (n in 1:N) {
    vector[1] yy0 = [1.0 + 0.1 * n]';
    vector[1] yp0 = [-k * (1.0 + 0.1 * n)]';
    array[1] vector[1] sol = dae(res_fn, yy0, yp0, 0.0, {0.5}, k);
    yobs[n] ~ normal(sol[1][1], s);
  }
}
)";
  const std::string data = R"({"N": 4, "yobs": [0.85, 0.92, 1.01, 1.09]})";
  CompiledModel cm = compile_source("dae_in_loop", src, data);
  expect_true("dae enables state_stack", any_site_has_state_stack(cm, OP_DAE));
  Executor ex(std::move(cm.program));
  const std::vector<double> p = {std::log(0.5), std::log(0.2)};
  const Eval got = eval_grad(ex, p);
  const std::vector<double> fd = finite_diff_grad(ex, p);
  check_close_vec("dae_in_loop grad vs fd", got.grad, fd, 1e-5);
}

// Instrumented stateful kernel that records a unique trip marker per forward
// call into its KernelState and verifies strict LIFO matching on backward, as
// well as discard_pending() on reject/reset unwind.
struct TripLog {
  std::vector<int64_t> pushed;
  std::vector<int64_t> popped;
  int64_t discarded = 0;
  int64_t mismatch = 0;

  void reset() {
    pushed.clear();
    popped.clear();
    discarded = 0;
    mismatch = 0;
  }
};

struct TripState : KernelState {
  TripLog* log = nullptr;
  int64_t marker = -1;
  bool active = false;

  explicit TripState(TripLog* l) : log(l) {}

  void discard_pending() noexcept override {
    if (active) {
      if (log) ++log->discarded;
      active = false;
      marker = -1;
    }
  }
};

KernelState* make_trip_state(const KernelShape& shape) {
  auto* log = static_cast<TripLog*>(const_cast<void*>(shape.udata));
  return new TripState(log);
}

void trip_fwd(KernelCtx& ctx) {
  const double x = ctx.in[0].data[0];
  const double tag = ctx.in[1].data[0];
  ctx.out.data[0] = x * tag;
  if (ctx.state && !values_only(ctx)) {
    auto* st = static_cast<TripState*>(ctx.state);
    const int64_t marker = static_cast<int64_t>(std::llround(tag));
    st->marker = marker;
    st->active = true;
    if (st->log) st->log->pushed.push_back(marker);
  }
}

void trip_bwd(KernelCtx& ctx) {
  const double tag = ctx.in[1].data[0];
  const int64_t expected = static_cast<int64_t>(std::llround(tag));
  if (ctx.state) {
    auto* st = static_cast<TripState*>(ctx.state);
    if (!st->active || st->marker != expected) {
      std::fprintf(stderr,
                   "trip_bwd LIFO mismatch: active=%d got=%lld want=%lld\n",
                   (int)st->active, (long long)st->marker, (long long)expected);
      if (st->log) ++st->log->mismatch;
    }
    if (st->log) st->log->popped.push_back(st->marker);
  } else {
    std::fprintf(stderr, "trip_bwd missing KernelState\n");
  }
  if (ctx.in_adj[0].data) ctx.in_adj[0].data[0] += ctx.out_adj * tag;
}

uint32_t add_trip_site(ir::Builder& b, TripLog* log) {
  ir::KernelSite site;
  site.opcode = OP_ADD;
  site.n_in = 2;
  site.in_len[0] = 1;
  site.in_len[1] = 1;
  site.out_len = 1;
  site.scratch_len = 0;
  site.adjoint_mask = 0x1;
  site.stateful = true;
  site.forward = trip_fwd;
  site.backward = trip_bwd;
  site.make_state = make_trip_state;
  site.udata = std::shared_ptr<const void>(log, [](const void*) {});
  return b.add_site(std::move(site));
}

void expect_lifo_order(const std::string& label, const TripLog& log,
                       const std::vector<int64_t>& want_pushed,
                       size_t sweeps = 1) {
  expect_true(label + " no LIFO mismatch", log.mismatch == 0);
  expect_true(label + " pushed sequence matches", log.pushed == want_pushed);
  std::vector<int64_t> want_popped;
  want_popped.reserve(want_pushed.size() * sweeps);
  for (size_t s = 0; s < sweeps; ++s)
    for (auto it = want_pushed.rbegin(); it != want_pushed.rend(); ++it)
      want_popped.push_back(*it);
  expect_true(label + " popped LIFO sequence matches",
              log.popped == want_popped);
}

void attach_jit_if_enabled(ir::InterpRunner& runner, const ir::Module& m,
                           const ir::AdResult& ad, uint32_t plain_fn,
                           const char* label, bool jacobian = false) {
  const char* force = std::getenv("STANLI_JIT_FORCE");
  if (!force || std::string(force) == "0" || !ir::jit_available()) return;
  ir::JitPolicy pol;
  pol.mode = ir::JitMode::Force;
  ir::JitEntries e;
  e.fwd = ad.fwdbwd_fn != ir::kNone ? ad.fwdbwd_fn : ad.fwd_fn;
  e.bwd = ad.fwdbwd_fn != ir::kNone ? ir::kNone : ad.bwd_fn;
  e.write_array = plain_fn;
  e.jacobian = jacobian;
  auto code = ir::JitRunner::compile(m, e, pol, label);
  expect_true(std::string(label) + " JIT compiled", code && code->compiled());
  if (code) runner.set_jit(std::move(code));
}

void test_instrumented_break_continue() {
  using namespace ir;
  TripLog log;
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::scalar(), true, true);
  const uint32_t sid = add_trip_site(b, &log);
  const ValueId zero = b.constant_i32(0);
  const ValueId one = b.constant_i32(1);
  const ValueId two = b.constant_i32(2);
  const ValueId five = b.constant_i32(5);
  const ValueId six = b.constant_i32(6);
  const ValueId eight = b.constant_i32(8);
  const ValueId base = b.constant(100.0);

  // while (i < 8 && active):
  //   if (i == 2 || i == 5) continue;
  //   if (i == 6) break;
  //   target += trip(x, 100 + i);
  b.while_loop(
      {zero, one},
      [&](const std::vector<ValueId>& c)
          -> std::pair<ValueId, std::vector<ValueId>> {
        const ValueId lt = b.cmp(CmpOp::Lt, c[0], eight);
        const ValueId act = b.cmp(CmpOp::Ne, c[1], zero);
        const ValueId go = b.select(lt, act, lt);
        return {go, c};
      },
      [&](const std::vector<ValueId>& c) -> std::vector<ValueId> {
        const ValueId i = c[0];
        const ValueId active = c[1];
        const ValueId is_break = b.cmp(CmpOp::Eq, i, six);
        const ValueId next_active = b.select(is_break, zero, active);
        const ValueId skip2 = b.cmp(CmpOp::Eq, i, two);
        const ValueId skip5 = b.cmp(CmpOp::Eq, i, five);
        const ValueId skip = b.select(skip2, skip2, skip5);
        const ValueId suppress = b.select(skip, skip, is_break);
        b.if_else(
            suppress, [&] { return std::vector<ValueId>{}; },
            [&] {
              const ValueId tag =
                  b.binary(BinaryOp::Add, base, b.cast(CastOp::ToF64, i));
              const ValueId y =
                  b.call_kernel(sid, {x, tag}, {Type::scalar()})[0];
              b.target_add(y);
              return std::vector<ValueId>{};
            });
        return {b.binary(BinaryOp::IAdd, i, one), next_active};
      });
  b.set_results({});
  const AdResult ad = build_reverse_ad(m, fn);
  lower_to_core(m);
  expect_true("break_continue enables state_stack", m.sites[sid].state_stack);

  InterpRunner runner(m, ad, fn);
  attach_jit_if_enabled(runner, m, ad, fn, "break_continue");
  const double p = 1.7;
  double grad = 0.0;
  log.reset();
  const double lp = runner.gradient(&p, 1.0, &grad);
  const std::vector<int64_t> want = {100, 101, 103, 104};
  expect_lifo_order("break_continue", log, want);
  expect_true("break_continue normal completion has 0 discards",
              log.discarded == 0);
  const double sum_tags = 100.0 + 101.0 + 103.0 + 104.0;
  check_close_scalar("break_continue lp", lp, p * sum_tags, 1e-12);
  check_close_scalar("break_continue grad", grad, sum_tags, 1e-12);
}

void test_instrumented_zero_trip() {
  using namespace ir;
  TripLog log;
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::scalar(), true, true);
  const uint32_t sid = add_trip_site(b, &log);
  const ValueId zero = b.constant_i32(0);
  const ValueId one = b.constant_i32(1);

  // Zero-trip for_loop (1:0).
  b.for_loop(one, zero, {}, [&](ValueId iv, const std::vector<ValueId>&) {
    const ValueId tag =
        b.binary(BinaryOp::Add, b.constant(200.0), b.cast(CastOp::ToF64, iv));
    b.target_add(b.call_kernel(sid, {x, tag}, {Type::scalar()})[0]);
    return std::vector<ValueId>{};
  });
  // Zero-trip while_loop (condition false on entry).
  b.while_loop(
      {zero},
      [&](const std::vector<ValueId>& c)
          -> std::pair<ValueId, std::vector<ValueId>> {
        return {b.cmp(CmpOp::Lt, c[0], zero), c};
      },
      [&](const std::vector<ValueId>& c) -> std::vector<ValueId> {
        b.target_add(
            b.call_kernel(sid, {x, b.constant(300.0)}, {Type::scalar()})[0]);
        return c;
      });
  b.target_add(b.binary(BinaryOp::Mul, x, b.constant(2.5)));
  b.set_results({});
  const AdResult ad = build_reverse_ad(m, fn);
  lower_to_core(m);
  expect_true("zero_trip enables state_stack", m.sites[sid].state_stack);

  InterpRunner runner(m, ad, fn);
  attach_jit_if_enabled(runner, m, ad, fn, "zero_trip");
  const double p = 3.0;
  double grad = 0.0;
  log.reset();
  const double lp = runner.gradient(&p, 1.0, &grad);
  expect_lifo_order("zero_trip", log, {});
  expect_true("zero_trip has 0 discards", log.discarded == 0);
  check_close_scalar("zero_trip lp", lp, 7.5, 1e-12);
  check_close_scalar("zero_trip grad", grad, 2.5, 1e-12);
}

void test_instrumented_shared_site() {
  using namespace ir;
  TripLog log;
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::scalar(), true, true);
  const uint32_t sid = add_trip_site(b, &log);

  // Non-repeated call BEFORE any repeated region: exercises plan_rev flipping
  // state_stack from false to true mid-analysis and clone_into updating it.
  b.target_add(b.call_kernel(sid, {x, b.constant(10.0)}, {Type::scalar()})[0]);

  // Repeated for_loop (20, 21, 22).
  b.for_loop(b.constant_i32(0), b.constant_i32(2), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               const ValueId tag = b.binary(BinaryOp::Add, b.constant(20.0),
                                            b.cast(CastOp::ToF64, iv));
               b.target_add(b.call_kernel(sid, {x, tag}, {Type::scalar()})[0]);
               return std::vector<ValueId>{};
             });

  // Parameter-dependent branch with shared site on both arms (30 vs 40).
  const ValueId take_then = b.cmp(CmpOp::Gt, x, b.constant(0.0));
  b.if_else(
      take_then,
      [&] {
        b.target_add(
            b.call_kernel(sid, {x, b.constant(30.0)}, {Type::scalar()})[0]);
        return std::vector<ValueId>{};
      },
      [&] {
        b.target_add(
            b.call_kernel(sid, {x, b.constant(40.0)}, {Type::scalar()})[0]);
        return std::vector<ValueId>{};
      });

  // Nested repeated loop sharing the same site (50, 51, 60, 61).
  b.for_loop(
      b.constant_i32(0), b.constant_i32(1), {},
      [&](ValueId g, const std::vector<ValueId>&) {
        const ValueId gbase = b.binary(BinaryOp::Add, b.constant(50.0),
                                       b.binary(BinaryOp::Mul, b.constant(10.0),
                                                b.cast(CastOp::ToF64, g)));
        b.for_loop(
            b.constant_i32(0), b.constant_i32(1), {},
            [&](ValueId n, const std::vector<ValueId>&) {
              const ValueId tag =
                  b.binary(BinaryOp::Add, gbase, b.cast(CastOp::ToF64, n));
              b.target_add(b.call_kernel(sid, {x, tag}, {Type::scalar()})[0]);
              return std::vector<ValueId>{};
            });
        return std::vector<ValueId>{};
      });

  b.set_results({});
  const AdResult ad = build_reverse_ad(m, fn);
  lower_to_core(m);
  expect_true("shared_site enables state_stack", m.sites[sid].state_stack);

  InterpRunner runner(m, ad, fn);
  attach_jit_if_enabled(runner, m, ad, fn, "shared_site");
  {
    const double p = 1.5;
    double grad = 0.0;
    log.reset();
    const double lp = runner.gradient(&p, 1.0, &grad);
    const std::vector<int64_t> want = {10, 20, 21, 22, 30, 50, 51, 60, 61};
    expect_lifo_order("shared_site then-branch", log, want);
    const double sum = 10 + 20 + 21 + 22 + 30 + 50 + 51 + 60 + 61;
    check_close_scalar("shared_site then lp", lp, p * sum, 1e-12);
    check_close_scalar("shared_site then grad", grad, sum, 1e-12);
  }
  {
    const double p = -1.5;
    double grad = 0.0;
    log.reset();
    const double lp = runner.gradient(&p, 1.0, &grad);
    const std::vector<int64_t> want = {10, 20, 21, 22, 40, 50, 51, 60, 61};
    expect_lifo_order("shared_site else-branch", log, want);
    const double sum = 10 + 20 + 21 + 22 + 40 + 50 + 51 + 60 + 61;
    check_close_scalar("shared_site else lp", lp, p * sum, 1e-12);
    check_close_scalar("shared_site else grad", grad, sum, 1e-12);
  }
}

void test_instrumented_multi_sweep_jacobian() {
  using namespace ir;
  TripLog log;
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::Callback);
  const ValueId x0 = b.param(Type::scalar(), true, true);
  const ValueId x1 = b.param(Type::scalar(), true, true);
  const uint32_t sid = add_trip_site(b, &log);

  // Compute y0 from a loop over x0 (tags 11, 12, 13), y1 from a loop over x1
  // (tags 21, 22), and y2 = y0 * 2 + y1.
  const ValueId y0 = b.for_loop(
      b.constant_i32(1), b.constant_i32(3), {b.constant(0.0)},
      [&](ValueId iv, const std::vector<ValueId>& acc) {
        const ValueId tag = b.binary(BinaryOp::Add, b.constant(10.0),
                                     b.cast(CastOp::ToF64, iv));
        const ValueId t = b.call_kernel(sid, {x0, tag}, {Type::scalar()})[0];
        return std::vector<ValueId>{b.binary(BinaryOp::Add, acc[0], t)};
      })[0];
  const ValueId y1 = b.for_loop(
      b.constant_i32(1), b.constant_i32(2), {b.constant(0.0)},
      [&](ValueId iv, const std::vector<ValueId>& acc) {
        const ValueId tag = b.binary(BinaryOp::Add, b.constant(20.0),
                                     b.cast(CastOp::ToF64, iv));
        const ValueId t = b.call_kernel(sid, {x1, tag}, {Type::scalar()})[0];
        return std::vector<ValueId>{b.binary(BinaryOp::Add, acc[0], t)};
      })[0];
  const ValueId y2 =
      b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, y0, b.constant(2.0)), y1);
  b.set_results({y0, y1, y2});

  AdOptions opt;
  opt.multi_sweep = true;
  const AdResult ad = build_reverse_ad(m, fn, opt);
  lower_to_core(m);
  expect_true("multi_sweep enables state_stack", m.sites[sid].state_stack);

  InterpRunner runner(m, ad, fn);
  attach_jit_if_enabled(runner, m, ad, fn, "multi_sweep_jac", true);
  const double in0 = 1.25, in1 = -0.5;
  const double* inputs[2] = {&in0, &in1};
  double res[3] = {};
  double col0[3] = {}, col1[3] = {};
  double* cols[2] = {col0, col1};
  const int64_t strides[2] = {1, 1};
  JacobianIo io{inputs, res, cols, strides};

  const std::vector<int64_t> want_pushed = {11, 12, 13, 21, 22};
  for (int call = 0; call < 2; ++call) {
    log.reset();
    runner.callback_jacobian(io);
    expect_lifo_order("multi_sweep_jac call" + std::to_string(call), log,
                      want_pushed, /*sweeps=*/3);
    // On the second call, prepare() must discard the 5 slots retained from
    // call 0's multi-sweep forward.
    expect_true("multi_sweep_jac call" + std::to_string(call) + " discards",
                log.discarded == (call == 0 ? 0 : (int64_t)want_pushed.size()));
    check_close_scalar("jac res[0]", res[0], in0 * 36.0, 1e-12);
    check_close_scalar("jac res[1]", res[1], in1 * 43.0, 1e-12);
    check_close_scalar("jac res[2]", res[2], in0 * 72.0 + in1 * 43.0, 1e-12);
    check_close_scalar("jac (0,0)", col0[0], 36.0, 1e-12);
    check_close_scalar("jac (0,1)", col1[0], 0.0, 1e-12);
    check_close_scalar("jac (1,0)", col0[1], 0.0, 1e-12);
    check_close_scalar("jac (1,1)", col1[1], 43.0, 1e-12);
    check_close_scalar("jac (2,0)", col0[2], 72.0, 1e-12);
    check_close_scalar("jac (2,1)", col1[2], 43.0, 1e-12);
  }
}

void test_instrumented_reject_discards_pending() {
  using namespace ir;
  TripLog log;
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::scalar(), true, true);
  const uint32_t sid = add_trip_site(b, &log);

  // Push 5 trips (0..4); reject when iv == 3 && x < 0 (after pushing 0, 1, 2).
  b.for_loop(b.constant_i32(0), b.constant_i32(4), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               const ValueId is_trip3 = b.cmp(CmpOp::Eq, iv, b.constant_i32(3));
               const ValueId is_bad_x = b.cmp(CmpOp::Lt, x, b.constant(0.0));
               const ValueId fail = b.select(is_trip3, is_bad_x, is_trip3);
               b.if_else(
                   fail,
                   [&] {
                     b.reject("mid-loop instrumented reject");
                     return std::vector<ValueId>{};
                   },
                   [&] { return std::vector<ValueId>{}; });
               const ValueId tag = b.binary(BinaryOp::Add, b.constant(40.0),
                                            b.cast(CastOp::ToF64, iv));
               b.target_add(b.call_kernel(sid, {x, tag}, {Type::scalar()})[0]);
               return std::vector<ValueId>{};
             });
  b.set_results({});
  const AdResult ad = build_reverse_ad(m, fn);
  lower_to_core(m);
  expect_true("reject_discard enables state_stack", m.sites[sid].state_stack);

  InterpRunner runner(m, ad, fn);
  attach_jit_if_enabled(runner, m, ad, fn, "reject_discards");
  log.reset();
  const double bad_p = -1.0;
  double grad = 0.0;
  bool threw = false;
  try {
    (void)runner.gradient(&bad_p, 1.0, &grad);
  } catch (const std::exception&) {
    threw = true;
  }
  expect_true("reject_discard throws mid-loop", threw);
  expect_true("reject_discard pushed 3 slots",
              log.pushed == std::vector<int64_t>({40, 41, 42}));
  expect_true("reject_discard called discard_pending on all 3 unconsumed slots",
              log.discarded == 3);
  expect_true("reject_discard popped 0 slots", log.popped.empty());

  // Subsequent good evaluation must run cleanly with exact LIFO order.
  log.reset();
  const double good_p = 2.0;
  const double lp = runner.gradient(&good_p, 1.0, &grad);
  expect_lifo_order("reject_discard recovery", log, {40, 41, 42, 43, 44});
  expect_true("reject_discard recovery has 0 discards", log.discarded == 0);
  check_close_scalar("reject_discard recovery lp", lp, 2.0 * 210.0, 1e-12);
  check_close_scalar("reject_discard recovery grad", grad, 210.0, 1e-12);
}

Eval eval_grad_interp(const ir::StanLirProgram& prog, double eta) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  Eval out;
  out.grad.assign(1, 0.0);
  out.lp = runner.gradient(&eta, 1.0, out.grad.data());
  return out;
}

Eval eval_grad_jit(const ir::StanLirProgram& prog, double eta,
                   const std::string& label, bool expect_domain_error = false) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  ir::JitPolicy policy;
  policy.mode = ir::JitMode::Force;
  policy.count_runs = true;
  ir::JitEntries e;
  e.fwd = prog.ad.fwdbwd_fn != ir::kNone ? prog.ad.fwdbwd_fn : prog.ad.fwd_fn;
  e.bwd = prog.ad.fwdbwd_fn != ir::kNone ? ir::kNone : prog.ad.bwd_fn;
  e.write_array = prog.plain_fn;
  auto jit = ir::JitRunner::compile(*prog.module, e, policy, label);
  const bool expect_native = ir::jit_available();
  if (expect_native)
    expect_true(label + " JIT compiled", jit && jit->compiled());
  runner.set_jit(jit);
  Eval out;
  out.grad.assign(1, 0.0);
  try {
    out.lp = runner.gradient(&eta, 1.0, out.grad.data());
  } catch (const std::domain_error&) {
    if (!expect_domain_error) throw;
    if (expect_native)
      expect_true(label + " JIT executed native entry", jit->jit_runs() > 0);
    throw;
  }
  if (expect_native)
    expect_true(label + " JIT executed native entry", jit->jit_runs() > 0);
  return out;
}

void check_interp_and_jit_vs_ref(const std::string& label,
                                 const std::string& src,
                                 const std::string& ref_src,
                                 const std::string& data_json,
                                 const std::vector<double>& etas,
                                 double tol = 1e-11) {
  CompiledModel cm = compile_source(label, src, data_json);
  CompiledModel ref_cm = compile_source(label + "_ref", ref_src, data_json);
  Executor ref_ex(std::move(ref_cm.program));
  for (double eta : etas) {
    const std::string tag = label + " eta=" + std::to_string(eta);
    const Eval want = eval_grad(ref_ex, {eta});
    const Eval got_interp = eval_grad_interp(*cm.program.program, eta);
    const Eval got_jit = eval_grad_jit(*cm.program.program, eta, label);
    check_close_scalar(tag + " interp lp vs ref", got_interp.lp, want.lp, tol);
    check_close_vec(tag + " interp grad vs ref", got_interp.grad, want.grad,
                    tol);
    check_close_scalar(tag + " jit lp vs ref", got_jit.lp, want.lp, tol);
    check_close_vec(tag + " jit grad vs ref", got_jit.grad, want.grad, tol);
    check_close_scalar(tag + " jit vs interp lp", got_jit.lp, got_interp.lp,
                       1e-12);
    check_close_vec(tag + " jit vs interp grad", got_jit.grad, got_interp.grad,
                    1e-12);
  }
}

void test_runtime_int_density_in_adaptive_while() {
  // 1. Exact adaptive while-loop repro (short loop with break).
  const std::string repro_src = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int n = start;
  int terms_done = 0;
  while (terms_done < 5) {
    if (terms_done == 0) {
      target += neg_binomial_2_log_lpmf(n | eta, 2.0);
    } else {
      target += normal_lpdf(eta | n, 1.0);
    }
    if (eta > 0) break;
    n += 1;
    terms_done += 1;
  }
}
)";
  const std::string repro_ref = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  target += neg_binomial_2_log_lpmf(start | eta, 2.0);
  if (eta <= 0) {
    target += normal_lpdf(eta | start + 1, 1.0);
    target += normal_lpdf(eta | start + 2, 1.0);
    target += normal_lpdf(eta | start + 3, 1.0);
    target += normal_lpdf(eta | start + 4, 1.0);
  }
}
)";
  check_interp_and_jit_vs_ref("adaptive_while_repro", repro_src, repro_ref,
                              R"({"start": 2})", {-0.2, 0.5});
  {
    CompiledModel cm = compile_source("adaptive_while_repro_exact", repro_src,
                                      R"({"start": 2})");
    const Eval got =
        eval_grad_jit(*cm.program.program, -0.2, "adaptive_while_repro_exact");
    check_close_scalar("adaptive_while_repro lp=-52.41599", got.lp, -52.41599,
                       1e-4);
    check_close_scalar("adaptive_while_repro grad=19.63816", got.grad[0],
                       19.63816, 1e-4);
  }

  // 2. neg_binomial_2_log_lpmf(n | ...) on every iteration (short loop).
  const std::string nb_every_short = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int n = start;
  int terms_done = 0;
  while (terms_done < 5) {
    int shadow_n = 999;
    target += neg_binomial_2_log_lpmf(n | eta, 2.0);
    if (eta > 0) break;
    n += 1;
    terms_done += 1;
  }
}
)";
  const std::string nb_every_short_ref = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  target += neg_binomial_2_log_lpmf(start | eta, 2.0);
  if (eta <= 0) {
    for (k in 1:4)
      target += neg_binomial_2_log_lpmf(start + k | eta, 2.0);
  }
}
)";
  check_interp_and_jit_vs_ref("nb_every_short", nb_every_short,
                              nb_every_short_ref, R"({"start": 2})",
                              {-0.2, 0.5});

  // 3. Long adaptive while loop (> kUnrollFlagsMax = 32) forcing rolled
  // while_loop + runtime_outcome_density.
  const std::string nb_long = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int n = start;
  int terms_done = 0;
  while (terms_done < 50) {
    target += neg_binomial_2_log_lpmf(n | eta, 2.0);
    if (eta > 0) break;
    n += 1;
    terms_done += 1;
  }
}
)";
  const std::string nb_long_ref = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  target += neg_binomial_2_log_lpmf(start | eta, 2.0);
  if (eta <= 0) {
    for (k in 1:49)
      target += neg_binomial_2_log_lpmf(start + k | eta, 2.0);
  }
}
)";
  check_interp_and_jit_vs_ref("nb_long_while50", nb_long, nb_long_ref,
                              R"({"start": 2})", {-0.2, 0.5});

  // 4. Runtime-if modifying integer outcome outside any loop.
  const std::string runtime_if_src = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int n = start;
  if (eta > 0) n += 1;
  target += neg_binomial_2_log_lpmf(n | eta, 2.0);
}
)";
  const std::string runtime_if_ref = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  if (eta > 0)
    target += neg_binomial_2_log_lpmf(start + 1 | eta, 2.0);
  else
    target += neg_binomial_2_log_lpmf(start | eta, 2.0);
}
)";
  check_interp_and_jit_vs_ref("runtime_if_nb", runtime_if_src, runtime_if_ref,
                              R"({"start": 2})", {-0.2, 0.5});

  // 5. poisson_lpmf, binomial_lpmf, and bernoulli_lpmf with runtime int
  // outcomes inside runtime branches and rolled while (> 32).
  const std::string other_discrete_src = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int n = start;
  int b = 0;
  if (eta > 0) {
    n += 1;
    b = 1;
  }
  target += poisson_lpmf(n | exp(eta));
  target += binomial_lpmf(n | 10, inv_logit(eta));
  target += bernoulli_lpmf(b | inv_logit(eta));
  int k = 0;
  while (k < 40) {
    if (eta > 0.25) break;
    target += poisson_lpmf(k | exp(eta));
    k += 1;
  }
}
)";
  const std::string other_discrete_ref = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  if (eta > 0) {
    target += poisson_lpmf(start + 1 | exp(eta));
    target += binomial_lpmf(start + 1 | 10, inv_logit(eta));
    target += bernoulli_lpmf(1 | inv_logit(eta));
  } else {
    target += poisson_lpmf(start | exp(eta));
    target += binomial_lpmf(start | 10, inv_logit(eta));
    target += bernoulli_lpmf(0 | inv_logit(eta));
  }
  if (eta <= 0.25) {
    for (k in 0:39)
      target += poisson_lpmf(k | exp(eta));
  }
}
)";
  check_interp_and_jit_vs_ref("other_discrete_runtime_int", other_discrete_src,
                              other_discrete_ref, R"({"start": 2})",
                              {-0.2, 0.1, 0.5});

  // 6. Adaptive while with both continue and break.
  const std::string break_continue_src = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int n = start;
  int terms_done = 0;
  while (terms_done < 5) {
    if (eta > 0) break;
    if (terms_done == 1 && eta < -1.0) {
      terms_done += 1;
      continue;
    }
    target += neg_binomial_2_log_lpmf(n | eta, 2.0);
    n += 1;
    terms_done += 1;
  }
}
)";
  const std::string break_continue_ref = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  if (eta <= 0) {
    target += neg_binomial_2_log_lpmf(start | eta, 2.0);
    if (eta < -1.0) {
      target += neg_binomial_2_log_lpmf(start + 1 | eta, 2.0);
      target += neg_binomial_2_log_lpmf(start + 2 | eta, 2.0);
      target += neg_binomial_2_log_lpmf(start + 3 | eta, 2.0);
    } else {
      target += neg_binomial_2_log_lpmf(start + 1 | eta, 2.0);
      target += neg_binomial_2_log_lpmf(start + 2 | eta, 2.0);
      target += neg_binomial_2_log_lpmf(start + 3 | eta, 2.0);
      target += neg_binomial_2_log_lpmf(start + 4 | eta, 2.0);
    }
  }
}
)";
  check_interp_and_jit_vs_ref("break_continue_while", break_continue_src,
                              break_continue_ref, R"({"start": 2})",
                              {-1.5, -0.2, 0.5});

  // 7. Invalid negative n inside runtime branch: must stay valid when skipped
  // and reject cleanly when taken (under both interp and JIT).
  const std::string neg_n_src = R"(
parameters { real eta; }
model {
  int n = 2;
  if (eta > 0) n = -1;
  target += neg_binomial_2_log_lpmf(n | eta, 2.0);
}
)";
  {
    CompiledModel cm = compile_source("runtime_neg_n", neg_n_src);
    const Eval ok_i = eval_grad_interp(*cm.program.program, -0.2);
    const Eval ok_j =
        eval_grad_jit(*cm.program.program, -0.2, "runtime_neg_n_ok");
    expect_true("runtime_neg_n skipped interp finite",
                std::isfinite(ok_i.lp) && std::isfinite(ok_i.grad[0]));
    expect_true("runtime_neg_n skipped jit finite",
                std::isfinite(ok_j.lp) && std::isfinite(ok_j.grad[0]));
    bool threw_interp = false;
    try {
      (void)eval_grad_interp(*cm.program.program, 0.5);
    } catch (const std::domain_error&) {
      threw_interp = true;
    }
    bool threw_jit = false;
    try {
      (void)eval_grad_jit(*cm.program.program, 0.5, "runtime_neg_n_bad",
                          /*expect_domain_error=*/true);
    } catch (const std::domain_error&) {
      threw_jit = true;
    }
    expect_true("runtime_neg_n taken interp throws domain_error", threw_interp);
    expect_true("runtime_neg_n taken jit throws domain_error", threw_jit);
  }

  // 8. Effectful integer arguments must not be double-evaluated when density()
  // dispatches to runtime_outcome_density / runtime_int_density.
  const std::string effect_arg_src = R"(
functions {
  int outcome_lp(real x) {
    target += x;
    return x > 0 ? 1 : 2;
  }
}
parameters { real eta; }
model {
  target += poisson_lpmf(outcome_lp(eta) | exp(eta));
}
)";
  const std::string effect_arg_ref = R"(
parameters { real eta; }
model {
  target += eta;
  target += poisson_lpmf((eta > 0 ? 1 : 2) | exp(eta));
}
)";
  check_interp_and_jit_vs_ref("effect_arg_single", effect_arg_src,
                              effect_arg_ref, "{}", {-0.2, 0.1, 0.5});

  const std::string effect_arg_binom_src = R"(
functions {
  int y_lp(real x) {
    target += 0.5 * x;
    return 1;
  }
  int n_lp(real x) {
    target += 0.25 * x;
    return x > 0 ? 4 : 5;
  }
}
parameters { real eta; }
model {
  target += binomial_lpmf(y_lp(eta) | n_lp(eta), inv_logit(eta));
}
)";
  const std::string effect_arg_binom_ref = R"(
parameters { real eta; }
model {
  target += 0.75 * eta;
  if (eta > 0)
    target += binomial_lpmf(1 | 4, inv_logit(eta));
  else
    target += binomial_lpmf(1 | 5, inv_logit(eta));
}
)";
  check_interp_and_jit_vs_ref("effect_arg_binom_second", effect_arg_binom_src,
                              effect_arg_binom_ref, "{}", {-0.2, 0.1, 0.5});
}

void test_u1_runtime_int_and_data_fixes() {
  // Helper for multi-parameter models (InterpRunner + JitRunner guarded on
  // ir::jit_available()).
  auto check_multi = [](const std::string& label, const std::string& src,
                        const std::string& ref_src,
                        const std::string& data_json,
                        const std::vector<std::vector<double>>& pts,
                        double tol = 1e-10) {
    CompiledModel cm = compile_source(label, src, data_json);
    CompiledModel ref_cm = compile_source(label + "_ref", ref_src, data_json);
    Executor ref_ex(std::move(ref_cm.program));
    const auto& prog = *cm.program.program;
    ir::JitPolicy policy;
    policy.mode = ir::JitMode::Force;
    policy.count_runs = true;
    ir::JitEntries e;
    e.fwd = prog.ad.fwdbwd_fn != ir::kNone ? prog.ad.fwdbwd_fn : prog.ad.fwd_fn;
    e.bwd = prog.ad.fwdbwd_fn != ir::kNone ? ir::kNone : prog.ad.bwd_fn;
    e.write_array = prog.plain_fn;
    auto jit = ir::JitRunner::compile(*prog.module, e, policy, label);
    const bool expect_native = ir::jit_available();
    if (expect_native)
      expect_true(label + " JIT compiled", jit && jit->compiled());
    for (size_t pi = 0; pi < pts.size(); ++pi) {
      const auto& pt = pts[pi];
      const std::string tag = label + " pt=" + std::to_string(pi);
      const Eval want = eval_grad(ref_ex, pt);
      ir::InterpRunner r_i(*prog.module, prog.ad, prog.plain_fn);
      Eval gi;
      gi.grad.assign(pt.size(), 0.0);
      gi.lp = r_i.gradient(pt.data(), 1.0, gi.grad.data());
      ir::InterpRunner r_j(*prog.module, prog.ad, prog.plain_fn);
      r_j.set_jit(jit);
      Eval gj;
      gj.grad.assign(pt.size(), 0.0);
      gj.lp = r_j.gradient(pt.data(), 1.0, gj.grad.data());
      if (expect_native) expect_true(tag + " JIT ran", jit->jit_runs() > 0);
      check_close_scalar(tag + " interp lp", gi.lp, want.lp, tol);
      check_close_vec(tag + " interp grad", gi.grad, want.grad, tol);
      check_close_scalar(tag + " jit lp", gj.lp, want.lp, tol);
      check_close_vec(tag + " jit grad", gj.grad, want.grad, tol);
      check_close_scalar(tag + " jit==interp lp", gj.lp, gi.lp, 1e-12);
      check_close_vec(tag + " jit==interp grad", gj.grad, gi.grad, 1e-12);
    }
  };

  // 1. A1.1: rolled for-loop with exits exceeding kUnrollMax (no refusal).
  {
    const std::string src = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int y = start;
  for (i in 1:40) {
    if (i > 10 && eta > 100.0) continue;
    if (i == 1) y += 1;
    target += poisson_lpmf(y | exp(eta));
  }
}
)";
    const std::string ref = R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  target += 40 * poisson_lpmf(start + 1 | exp(eta));
}
)";
    check_interp_and_jit_vs_ref("u1_a1_1_unroll_cap_poisson", src, ref,
                                R"({"start": 2})", {-0.3, 0.4});
  }

  // 2. A1.2: 1D array[] int runtime outcomes (poisson_lpmf + binomial_lpmf)
  // plus negative outcome domain error.
  {
    const std::string src = R"(
parameters { real eta; }
model {
  array[3] int ys = {0, 1, 2};
  array[3] int ns = {3, 4, 5};
  if (eta > 0) {
    ys[2] = 3;
    ns[1] = 4;
  }
  target += poisson_lpmf(ys | exp(eta));
  target += binomial_lpmf(ys | ns, inv_logit(eta));
}
)";
    const std::string ref = R"(
parameters { real eta; }
model {
  if (eta > 0) {
    target += poisson_lpmf({0, 3, 2} | exp(eta));
    target += binomial_lpmf({0, 3, 2} | {4, 4, 5}, inv_logit(eta));
  } else {
    target += poisson_lpmf({0, 1, 2} | exp(eta));
    target += binomial_lpmf({0, 1, 2} | {3, 4, 5}, inv_logit(eta));
  }
}
)";
    check_interp_and_jit_vs_ref("u1_a1_2_array_int_outcomes", src, ref, "{}",
                                {-0.4, 0.4});
    const std::string bad_src = R"(
parameters { real eta; }
model {
  array[3] int ys = {0, 1, 2};
  if (eta > 0) ys[1] = -1;
  target += poisson_lpmf(ys | exp(eta));
}
)";
    CompiledModel bad_cm = compile_source("u1_a1_2_neg", bad_src, "{}");
    const Eval ok = eval_grad_jit(*bad_cm.program.program, -0.3, "u1_a1_2_ok");
    expect_true("u1_a1_2_ok finite", std::isfinite(ok.lp));
    bool threw_i = false, threw_j = false;
    try {
      (void)eval_grad_interp(*bad_cm.program.program, 0.3);
    } catch (const std::domain_error&) {
      threw_i = true;
    }
    try {
      (void)eval_grad_jit(*bad_cm.program.program, 0.3, "u1_a1_2_neg",
                          /*expect_domain_error=*/true);
    } catch (const std::domain_error&) {
      threw_j = true;
    }
    expect_true("u1_a1_2_neg interp throws", threw_i);
    expect_true("u1_a1_2_neg jit throws", threw_j);
  }

  // 3. A1.3: All 5 GLM densities with runtime integer outcomes (both array[]
  // int and scalar int broadcast).
  {
    const std::string glm_data = R"({
      "X": [[1.0, -0.5], [0.2, 0.8], [-0.4, 0.3], [0.7, -0.2]]
    })";
    const std::string bern_src = R"(
data { matrix[4, 2] X; }
parameters { real alpha; vector[2] beta; }
model {
  array[4] int y = {0, 1, 0, 1};
  int ys = 0;
  if (alpha > 0) {
    y[1] = 1;
    ys = 1;
  }
  target += bernoulli_logit_glm_lpmf(y | X, alpha, beta);
  target += bernoulli_logit_glm_lpmf(ys | X, alpha, beta);
}
)";
    const std::string bern_ref = R"(
data { matrix[4, 2] X; }
parameters { real alpha; vector[2] beta; }
model {
  if (alpha > 0) {
    target += bernoulli_logit_glm_lpmf({1, 1, 0, 1} | X, alpha, beta);
    target += bernoulli_logit_glm_lpmf(1 | X, alpha, beta);
  } else {
    target += bernoulli_logit_glm_lpmf({0, 1, 0, 1} | X, alpha, beta);
    target += bernoulli_logit_glm_lpmf(0 | X, alpha, beta);
  }
}
)";
    check_multi("u1_a1_3_bern_glm", bern_src, bern_ref, glm_data,
                {{-0.2, 0.3, -0.1}, {0.3, -0.2, 0.4}});

    const std::string pois_src = R"(
data { matrix[4, 2] X; }
parameters { real alpha; vector[2] beta; }
model {
  array[4] int y = {1, 2, 0, 3};
  int ys = 1;
  if (alpha > 0) {
    y[3] = 2;
    ys = 2;
  }
  target += poisson_log_glm_lpmf(y | X, alpha, beta);
  target += poisson_log_glm_lpmf(ys | X, alpha, beta);
}
)";
    const std::string pois_ref = R"(
data { matrix[4, 2] X; }
parameters { real alpha; vector[2] beta; }
model {
  if (alpha > 0) {
    target += poisson_log_glm_lpmf({1, 2, 2, 3} | X, alpha, beta);
    target += poisson_log_glm_lpmf(2 | X, alpha, beta);
  } else {
    target += poisson_log_glm_lpmf({1, 2, 0, 3} | X, alpha, beta);
    target += poisson_log_glm_lpmf(1 | X, alpha, beta);
  }
}
)";
    check_multi("u1_a1_3_pois_glm", pois_src, pois_ref, glm_data,
                {{-0.2, 0.3, -0.1}, {0.3, -0.2, 0.4}});

    const std::string nb_src = R"(
data { matrix[4, 2] X; }
parameters { real alpha; vector[2] beta; real<lower=0> phi; }
model {
  array[4] int y = {1, 0, 2, 3};
  int ys = 1;
  if (alpha > 0) {
    y[2] = 4;
    ys = 0;
  }
  target += neg_binomial_2_log_glm_lpmf(y | X, alpha, beta, phi);
  target += neg_binomial_2_log_glm_lpmf(ys | X, alpha, beta, phi);
}
)";
    const std::string nb_ref = R"(
data { matrix[4, 2] X; }
parameters { real alpha; vector[2] beta; real<lower=0> phi; }
model {
  if (alpha > 0) {
    target += neg_binomial_2_log_glm_lpmf({1, 4, 2, 3} | X, alpha, beta, phi);
    target += neg_binomial_2_log_glm_lpmf(0 | X, alpha, beta, phi);
  } else {
    target += neg_binomial_2_log_glm_lpmf({1, 0, 2, 3} | X, alpha, beta, phi);
    target += neg_binomial_2_log_glm_lpmf(1 | X, alpha, beta, phi);
  }
}
)";
    check_multi("u1_a1_3_nb2_glm", nb_src, nb_ref, glm_data,
                {{-0.2, 0.3, -0.1, 0.5}, {0.3, -0.2, 0.4, 0.8}});

    const std::string cat_src = R"(
data { matrix[4, 2] X; }
parameters { real s; vector[3] alpha; matrix[2, 3] beta; }
model {
  array[4] int y = {1, 2, 3, 1};
  int ys = 2;
  if (s > 0) {
    y[1] = 3;
    ys = 1;
  }
  target += categorical_logit_glm_lpmf(y | X, alpha, beta);
  target += categorical_logit_glm_lpmf(ys | X, alpha, beta);
  target += normal_lpdf(s | 0, 1);
}
)";
    const std::string cat_ref = R"(
data { matrix[4, 2] X; }
parameters { real s; vector[3] alpha; matrix[2, 3] beta; }
model {
  if (s > 0) {
    target += categorical_logit_glm_lpmf({3, 2, 3, 1} | X, alpha, beta);
    target += categorical_logit_glm_lpmf(1 | X, alpha, beta);
  } else {
    target += categorical_logit_glm_lpmf({1, 2, 3, 1} | X, alpha, beta);
    target += categorical_logit_glm_lpmf(2 | X, alpha, beta);
  }
  target += normal_lpdf(s | 0, 1);
}
)";
    check_multi("u1_a1_3_cat_glm", cat_src, cat_ref, glm_data,
                {{-0.2, 0.1, -0.1, 0.2, 0.3, -0.2, 0.1, -0.3, 0.2, 0.05},
                 {0.3, -0.1, 0.2, -0.2, 0.1, 0.3, -0.2, 0.1, -0.1, 0.2}});

    const std::string ord_src = R"(
data { matrix[4, 2] X; }
parameters { real s; vector[2] beta; ordered[2] c; }
model {
  array[4] int y = {1, 2, 3, 2};
  int ys = 1;
  if (s > 0) {
    y[4] = 3;
    ys = 3;
  }
  target += ordered_logistic_glm_lpmf(y | X, beta, c);
  target += ordered_logistic_glm_lpmf(ys | X, beta, c);
  target += normal_lpdf(s | 0, 1);
}
)";
    const std::string ord_ref = R"(
data { matrix[4, 2] X; }
parameters { real s; vector[2] beta; ordered[2] c; }
model {
  if (s > 0) {
    target += ordered_logistic_glm_lpmf({1, 2, 3, 3} | X, beta, c);
    target += ordered_logistic_glm_lpmf(3 | X, beta, c);
  } else {
    target += ordered_logistic_glm_lpmf({1, 2, 3, 2} | X, beta, c);
    target += ordered_logistic_glm_lpmf(1 | X, beta, c);
  }
  target += normal_lpdf(s | 0, 1);
}
)";
    check_multi("u1_a1_3_ord_glm", ord_src, ord_ref, glm_data,
                {{-0.2, 0.3, -0.1, -0.5, 0.2}, {0.3, -0.2, 0.4, -0.3, 0.5}});
  }

  // 4. A3: 7-param wiener_lpdf and wiener_{lcdf,lccdf}_unnorm reject length-1
  // containers alongside length-N vectors, and broadcast actual scalars.
  {
    const std::string bad_src = R"(
data { vector[3] y; }
parameters {
  real<lower=0.1> alpha;
  real<lower=0.01, upper=0.2> tau;
  real<lower=0.1, upper=0.9> beta;
  real delta;
  real<lower=0.0, upper=0.5> sv;
  real<lower=0.0, upper=0.2> sz;
  real<lower=0.0, upper=0.2> st0;
}
model {
  vector[1] a1 = rep_vector(alpha, 1);
  vector[1] t1 = rep_vector(tau, 1);
  vector[1] b1 = rep_vector(beta, 1);
  vector[1] d1 = rep_vector(delta, 1);
  vector[1] sv1 = rep_vector(sv, 1);
  vector[1] sz1 = rep_vector(sz, 1);
  vector[1] st1 = rep_vector(st0, 1);
  target += wiener_lpdf(y | a1, t1, b1, d1, sv1, sz1, st1);
  target += wiener_lcdf_unnorm(y, a1, t1, b1, d1, sv1, sz1, st1);
  target += wiener_lccdf_unnorm(y, a1, t1, b1, d1, sv1, sz1, st1);
}
)";
    bool threw_vec1 = false;
    try {
      (void)compile_source("u1_a3_wiener7_vec1_reject", bad_src,
                           R"({"y": [0.6, 0.85, 1.1]})");
    } catch (const CompileError& err) {
      threw_vec1 = std::string(err.what()).find("arguments differ in length") !=
                   std::string::npos;
    }
    expect_true("u1_a3_wiener7 rejects vector[1] with vector[3]", threw_vec1);

    // Rewrite the decoded MIR so the 7 parameter args are actual scalars
    // (alpha..st0) beside vector[3] y, matching Stan Math's scalar broadcast.
    const std::string ref_src = R"(
data { vector[3] y; }
parameters {
  real<lower=0.1> alpha;
  real<lower=0.01, upper=0.2> tau;
  real<lower=0.1, upper=0.9> beta;
  real delta;
  real<lower=0.0, upper=0.5> sv;
  real<lower=0.0, upper=0.2> sz;
  real<lower=0.0, upper=0.2> st0;
}
model {
  for (i in 1:3) {
    target += wiener_lpdf(y[i] | alpha, tau, beta, delta, sv, sz, st0);
    target += wiener_lcdf_unnorm(y[i], alpha, tau, beta, delta, sv, sz, st0);
    target += wiener_lccdf_unnorm(y[i], alpha, tau, beta, delta, sv, sz, st0);
  }
}
)";
    const std::string data_json = R"({"y": [0.6, 0.85, 1.1]})";
    mir::Program prog = decode_program(stanc("u1_a3_wiener7_bcast", bad_src));
    const std::vector<std::pair<std::string, std::string>> scalar_map = {
        {"a1", "alpha"}, {"t1", "tau"}, {"b1", "beta"}, {"d1", "delta"},
        {"sv1", "sv"},   {"sz1", "sz"}, {"st1", "st0"},
    };
    auto rewrite_expr = [&](auto&& self, mir::Expr& ex) -> void {
      if (ex.kind == mir::Expr::FunApp &&
          (ex.name == "wiener_lpdf" || ex.name == "wiener_lcdf_unnorm" ||
           ex.name == "wiener_lccdf_unnorm")) {
        for (size_t k = 1; k < ex.args.size(); ++k) {
          for (const auto& [from, to] : scalar_map) {
            if (ex.args[k].kind == mir::Expr::Var && ex.args[k].name == from) {
              ex.args[k].name = to;
              ex.args[k].unsized.depth = 0;
              ex.args[k].unsized.leaf = mir::UnsizedLeaf::Real;
            }
          }
        }
      }
      for (mir::Expr& a : ex.args) self(self, a);
    };
    auto rewrite_stmt = [&](auto&& self, mir::Stmt& st) -> void {
      if (st.kind == mir::Stmt::TargetPE) rewrite_expr(rewrite_expr, st.target);
      if (st.kind == mir::Stmt::Assignment) rewrite_expr(rewrite_expr, st.rhs);
      if (st.kind == mir::Stmt::Decl && st.has_init)
        rewrite_expr(rewrite_expr, st.init);
      for (mir::Expr& ex : st.fn_args) rewrite_expr(rewrite_expr, ex);
      for (mir::Stmt& sub : st.body) self(self, sub);
    };
    for (mir::Stmt& st : prog.log_prob) rewrite_stmt(rewrite_stmt, st);

    ir::ModelLowerOptions mlo;
    mlo.params_len = 7;
    std::map<std::string, int64_t> pidx = {
        {"alpha", 0}, {"tau", 1}, {"beta", 2}, {"delta", 3},
        {"sv", 4},    {"sz", 5},  {"st0", 6},
    };
    mlo.read_param = [&](const mir::Stmt& st, ir::ParamRead* out) -> bool {
      if (st.decl_id.empty() || !pidx.count(st.decl_id)) return false;
      *out = ir::ParamRead{};
      out->offset = pidx[st.decl_id];
      out->raw_len = 1;
      out->con.len = 1;
      out->con.active = true;
      out->con.static_var = true;
      return true;
    };
    mlo.bind_data = [&](const std::string& name, ir::OuterValue* ov,
                        std::vector<double>* vals) -> bool {
      if (name != "y") return false;
      *ov = ir::OuterValue{};
      ov->kind = ViewKind::Vector;
      ov->len = 3;
      ov->dims = {3};
      ov->active = false;
      ov->static_var = false;
      *vals = {0.6, 0.85, 1.1};
      return true;
    };
    ir::ModelPasses mp;
    mp.vectorize_for_interp = true;
    ir::LowerResult lr = ir::lower_mir_model(prog.log_prob, mlo, mp);
    expect_true("u1_a3_wiener7_bcast scalar lowers: " + lr.why, lr.ok);
    const std::vector<double> pt = {0.2, 0.0, 0.0, 0.3, -1.0, -1.2, -1.2};
    const std::vector<double> c_pt = {
        std::exp(pt[0]),
        0.01 + 0.19 / (1.0 + std::exp(-pt[1])),
        0.1 + 0.8 / (1.0 + std::exp(-pt[2])),
        pt[3],
        0.5 / (1.0 + std::exp(-pt[4])),
        0.2 / (1.0 + std::exp(-pt[5])),
        0.2 / (1.0 + std::exp(-pt[6])),
    };
    mir::Program sref = decode_program(stanc("u1_a3_wiener7_sref", ref_src));
    ir::LowerResult sr = ir::lower_mir_model(sref.log_prob, mlo, mp);
    expect_true("u1_a3_wiener7_sref lowers: " + sr.why, sr.ok);
    ir::InterpRunner r_ref(*sr.program->module, sr.program->ad,
                           sr.program->plain_fn);
    Eval want_s;
    want_s.grad.assign(7, 0.0);
    want_s.lp = r_ref.gradient(c_pt.data(), 1.0, want_s.grad.data());
    ir::InterpRunner r_i(*lr.program->module, lr.program->ad,
                         lr.program->plain_fn);
    Eval gi;
    gi.grad.assign(7, 0.0);
    gi.lp = r_i.gradient(c_pt.data(), 1.0, gi.grad.data());
    ir::JitPolicy policy;
    policy.mode = ir::JitMode::Force;
    policy.count_runs = true;
    ir::JitEntries je;
    je.fwd = lr.program->ad.fwdbwd_fn != ir::kNone ? lr.program->ad.fwdbwd_fn
                                                   : lr.program->ad.fwd_fn;
    je.bwd = lr.program->ad.fwdbwd_fn != ir::kNone ? ir::kNone
                                                   : lr.program->ad.bwd_fn;
    je.write_array = lr.program->plain_fn;
    auto jit = ir::JitRunner::compile(*lr.program->module, je, policy,
                                      "u1_a3_wiener7_bcast");
    if (ir::jit_available())
      expect_true("u1_a3_wiener7_bcast JIT compiled", jit && jit->compiled());
    ir::InterpRunner r_j(*lr.program->module, lr.program->ad,
                         lr.program->plain_fn);
    r_j.set_jit(jit);
    Eval gj;
    gj.grad.assign(7, 0.0);
    gj.lp = r_j.gradient(c_pt.data(), 1.0, gj.grad.data());
    if (ir::jit_available())
      expect_true("u1_a3_wiener7_bcast JIT ran", jit->jit_runs() > 0);
    check_close_scalar("u1_a3_wiener7_bcast interp lp", gi.lp, want_s.lp, 1e-8);
    check_close_vec("u1_a3_wiener7_bcast interp grad", gi.grad, want_s.grad,
                    1e-8);
    check_close_scalar("u1_a3_wiener7_bcast jit lp", gj.lp, want_s.lp, 1e-8);
    check_close_vec("u1_a3_wiener7_bcast jit grad", gj.grad, want_s.grad, 1e-8);
  }

  // 5. A4: integer data array first read in promoted real context under control
  // flow (with extern_ints enabled via write_array / lower_model).
  {
    const std::string src = R"(
data { array[4] int y; }
parameters { real s; }
model {
  real acc = 0.0;
  if (s > 0) {
    acc = dot_product(to_vector(y), rep_vector(s, 4));
  }
  target += acc + normal_lpdf(s | 0, 1);
}
)";
    const std::string ref = R"(
data { array[4] int y; }
parameters { real s; }
model {
  real total = y[1] + y[2] + y[3] + y[4];
  if (s > 0) target += total * s;
  target += normal_lpdf(s | 0, 1);
}
)";
    check_interp_and_jit_vs_ref("u1_a4_int_data_under_cf", src, ref,
                                R"({"y": [1, 2, 3, 4]})", {-0.3, 0.5});

    // Speculative rolled loop that refuses and retries unrolled after a
    // promoted int-data array read under control flow (must not corrupt
    // root ops across LoopSnapshot / Builder::rollback()).
    const std::string retry_src = R"(
data { array[4] int y; }
parameters { real s; }
model {
  real acc = 0.0;
  for (i in 1:4) {
    if (s > 0 && i == 2) {
      acc += dot_product(to_vector(y), rep_vector(s, 4));
    }
    if (i == 3) {
      vector[i] tmp = rep_vector(s, i);
      acc += sum(tmp);
    }
  }
  target += acc + normal_lpdf(s | 0, 1);
}
)";
    const std::string retry_ref = R"(
data { array[4] int y; }
parameters { real s; }
model {
  real total = y[1] + y[2] + y[3] + y[4];
  if (s > 0) target += total * s;
  target += 3.0 * s + normal_lpdf(s | 0, 1);
}
)";
    check_interp_and_jit_vs_ref("u1_a4_int_data_speculative_retry", retry_src,
                                retry_ref, R"({"y": [1, 2, 3, 4]})",
                                {-0.3, 0.5});
  }

  // 6. B10: poisson_binomial_{lpmf,cdf,lcdf,lccdf} with runtime scalar int and
  // runtime array[] int outcomes.
  {
    const std::string src = R"(
parameters { real eta; }
model {
  vector[4] theta = inv_logit([eta - 0.5, eta, eta + 0.3, eta - 0.2]');
  int y = 1;
  array[2] int ys = {1, 2};
  if (eta > 0) {
    y = 3;
    ys[2] = 3;
  }
  target += poisson_binomial_lpmf(y | theta);
  target += poisson_binomial_cdf(y | theta);
  target += poisson_binomial_lcdf(y | theta);
  target += poisson_binomial_lccdf(y | theta);
  target += poisson_binomial_lpmf(ys | theta);
  target += poisson_binomial_cdf(ys | theta);
  target += poisson_binomial_lcdf(ys | theta);
  target += poisson_binomial_lccdf(ys | theta);
}
)";
    const std::string ref = R"(
parameters { real eta; }
model {
  vector[4] theta = inv_logit([eta - 0.5, eta, eta + 0.3, eta - 0.2]');
  if (eta > 0) {
    target += poisson_binomial_lpmf(3 | theta);
    target += poisson_binomial_cdf(3 | theta);
    target += poisson_binomial_lcdf(3 | theta);
    target += poisson_binomial_lccdf(3 | theta);
    target += poisson_binomial_lpmf({1, 3} | theta);
    target += poisson_binomial_cdf({1, 3} | theta);
    target += poisson_binomial_lcdf({1, 3} | theta);
    target += poisson_binomial_lccdf({1, 3} | theta);
  } else {
    target += poisson_binomial_lpmf(1 | theta);
    target += poisson_binomial_cdf(1 | theta);
    target += poisson_binomial_lcdf(1 | theta);
    target += poisson_binomial_lccdf(1 | theta);
    target += poisson_binomial_lpmf({1, 2} | theta);
    target += poisson_binomial_cdf({1, 2} | theta);
    target += poisson_binomial_lcdf({1, 2} | theta);
    target += poisson_binomial_lccdf({1, 2} | theta);
  }
}
)";
    check_interp_and_jit_vs_ref("u1_b10_poisson_binomial_rt", src, ref, "{}",
                                {-0.4, 0.4}, 1e-10);
  }
}

void test_poisson_binomial_thresholds_and_dp() {
  // Independent double-precision log-space Poisson-Binomial DP oracle:
  // returns log P(S = y) for y in [0, n].
  auto ref_pb_lpmf = [](int y, const std::vector<double>& p) -> double {
    const int n = static_cast<int>(p.size());
    const double ninf = -std::numeric_limits<double>::infinity();
    std::vector<double> dp(static_cast<size_t>(n + 1), ninf);
    dp[0] = 0.0;
    auto lse2 = [](double a, double b) -> double {
      if (std::isinf(a) && a < 0.0) return b;
      if (std::isinf(b) && b < 0.0) return a;
      const double m = std::max(a, b);
      return m + std::log1p(std::exp(-std::fabs(a - b)));
    };
    for (int i = 0; i < n; ++i) {
      const double lp1 = std::log(p[(size_t)i]);
      const double lp0 = std::log1p(-p[(size_t)i]);
      for (int j = i + 1; j >= 1; --j) {
        dp[(size_t)j] = lse2(dp[(size_t)j] + lp0, dp[(size_t)(j - 1)] + lp1);
      }
      dp[0] += lp0;
    }
    return dp[(size_t)y];
  };

  // 1. -600 threshold crossing (n = 100):
  //    eta = -5.0 => theta ~ 0.00669 => sum(log(theta)) ~ -500.7 > -600 (linear
  //    DP) eta = -6.5 => theta ~ 0.00150 => sum(log(theta)) ~ -650.1 < -600
  //    (log DP) Test y = 0, y = 1, and y = n (100) across both regimes + interp
  //    == JIT.
  {
    const std::string src = R"(
parameters { real eta; }
model {
  vector[100] theta = rep_vector(inv_logit(eta), 100);
  target += poisson_binomial_lpmf(0 | theta);
  target += poisson_binomial_lpmf(1 | theta);
  target += poisson_binomial_lpmf(100 | theta);
}
)";
    CompiledModel cm = compile_source("pb_thresh_600", src, "{}");
    const auto& prog = *cm.program.program;
    for (double eta : {-5.0, -6.5}) {
      const double p = 1.0 / (1.0 + std::exp(-eta));
      const std::vector<double> tv(100, p);
      const double want_lp =
          ref_pb_lpmf(0, tv) + ref_pb_lpmf(1, tv) + ref_pb_lpmf(100, tv);
      const double h = 1e-6;
      const double pp = 1.0 / (1.0 + std::exp(-(eta + h)));
      const double pm = 1.0 / (1.0 + std::exp(-(eta - h)));
      const std::vector<double> tvp(100, pp), tvm(100, pm);
      const double want_grad =
          ((ref_pb_lpmf(0, tvp) + ref_pb_lpmf(1, tvp) + ref_pb_lpmf(100, tvp)) -
           (ref_pb_lpmf(0, tvm) + ref_pb_lpmf(1, tvm) +
            ref_pb_lpmf(100, tvm))) /
          (2.0 * h);
      const Eval gi = eval_grad_interp(prog, eta);
      const Eval gj = eval_grad_jit(prog, eta, "pb_thresh_600");
      const std::string tag = "pb_thresh_600 eta=" + std::to_string(eta);
      check_close_scalar(tag + " interp lp", gi.lp, want_lp, 1e-9);
      check_close_scalar(tag + " interp grad", gi.grad[0], want_grad, 1e-5);
      check_close_scalar(tag + " jit==interp lp", gj.lp, gi.lp, 1e-11);
      check_close_scalar(tag + " jit==interp grad", gj.grad[0], gi.grad[0],
                         1e-11);
    }
  }

  // 2. Single tiny probability (p_1 = 1e-6 < 1e-3 triggers log-space DP) with
  //    endpoints y = 0, y = n (4) and interior y = 2: value & grad vs DP!
  {
    const std::string src = R"(
parameters { real s; }
model {
  vector[4] theta = [1e-6 * exp(s), 0.35 + 0.05 * s, 0.55 - 0.05 * s,
                     0.8 + 0.04 * s]';
  target += poisson_binomial_lpmf(0 | theta);
  target += poisson_binomial_lpmf(2 | theta);
  target += poisson_binomial_lpmf(4 | theta);
}
)";
    CompiledModel cm = compile_source("pb_single_small", src, "{}");
    const auto& prog = *cm.program.program;
    const double s = 0.25;
    auto eval_dp = [&](double sv) {
      const std::vector<double> tv = {1e-6 * std::exp(sv), 0.35 + 0.05 * sv,
                                      0.55 - 0.05 * sv, 0.8 + 0.04 * sv};
      return ref_pb_lpmf(0, tv) + ref_pb_lpmf(2, tv) + ref_pb_lpmf(4, tv);
    };
    const double h = 1e-6;
    const double want_lp = eval_dp(s);
    const double want_grad = (eval_dp(s + h) - eval_dp(s - h)) / (2.0 * h);
    const Eval gi = eval_grad_interp(prog, s);
    const Eval gj = eval_grad_jit(prog, s, "pb_single_small");
    check_close_scalar("pb_single_small interp lp", gi.lp, want_lp, 1e-10);
    check_close_scalar("pb_single_small interp grad", gi.grad[0], want_grad,
                       1e-6);
    check_close_scalar("pb_single_small jit==interp lp", gj.lp, gi.lp, 1e-12);
    check_close_scalar("pb_single_small jit==interp grad", gj.grad[0],
                       gi.grad[0], 1e-12);
  }
}

}  // namespace

int main() {
  // Under ARKODE default rtol=atol=1e-6, Stan Math's own ode_rk45 differs by
  // ~4.8e-7 per state (~2.1e-4 summed across 24 terms at s=0.08) between
  // double (uncoupled) and var (coupled sensitivity) solves.
  test_ode_for_loop("ode_rk45_n24", "ode_rk45(decay, y0, 0.0, {ts[n]}, k)", 24,
                    1e-12, 1e-5, /*check_not_parfor=*/true,
                    /*vo_lp_tol=*/3e-4);
  test_ode_for_loop("ode_bdf_n24", "ode_bdf(decay, y0, 0.0, {ts[n]}, k)", 24,
                    1e-12, 1e-5, /*check_not_parfor=*/true);
  test_ode_for_loop("ode_adams_n8", "ode_adams(decay, y0, 0.0, {ts[n]}, k)", 8,
                    1e-12, 1e-5);
  test_ode_for_loop(
      "ode_adjoint_n8",
      "ode_adjoint_tol_ctl(decay, y0, 0.0, {ts[n]}, 1e-9, [1e-9]', 1e-9, "
      "[1e-9]', 1e-9, 1e-9, 10000, 10, 1, 2, 2, k)",
      8, 1e-7, 1e-5);
  test_conditional_if_in_loop();
  test_nested_loops();
  test_while_loop();
  test_reject_and_recovery("rk45_body_reject",
                           "ode_rk45(decay, y0, 0.0, {ts[n]}, k, fail_now)",
                           /*use_rhs_fail=*/false, 1e-12);
  test_reject_and_recovery("rk45_rhs_reject",
                           "ode_rk45(decay, y0, 0.0, {ts[n]}, k, fail_now)",
                           /*use_rhs_fail=*/true, 1e-12);
  test_reject_and_recovery("bdf_body_reject",
                           "ode_bdf(decay, y0, 0.0, {ts[n]}, k, fail_now)",
                           /*use_rhs_fail=*/false, 1e-12);
  test_reject_and_recovery(
      "adjoint_body_reject",
      "ode_adjoint_tol_ctl(decay, y0, 0.0, {ts[n]}, 1e-9, [1e-9]', 1e-9, "
      "[1e-9]', 1e-9, 1e-9, 10000, 10, 1, 2, 2, k, fail_now)",
      /*use_rhs_fail=*/false, 1e-7);
  test_algebra_solver_in_loop();
  test_dae_in_loop();
  test_instrumented_break_continue();
  test_instrumented_zero_trip();
  test_instrumented_shared_site();
  test_instrumented_multi_sweep_jacobian();
  test_instrumented_reject_discards_pending();
  test_runtime_int_density_in_adaptive_while();
  test_u1_runtime_int_and_data_fixes();
  test_poisson_binomial_thresholds_and_dp();
  return finish("test_stateful_loops");
}
