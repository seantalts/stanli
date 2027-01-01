// The solver kernels (ODE, adjoint ODE, algebra, DAE) against Stan Math's own
// var solvers. The kernels run on doubles only; the oracle calls Stan Math's
// solver with every activity pattern, the callback run as a var call
// (callback_var_oracle.hpp), which is what the kernels did before they became
// pure double. For each solver this checks the values, the input adjoints of
// a weighted sum of the outputs, and the error of each failing call:
//
// - ODE (rk45, ckrk, bdf, adams, their _tol forms and the legacy integrate_*
//   forms): all 16 activity patterns of y0, theta, t0 and ts, on a
//   right-hand side whose program has an exact direct Jacobian and on one
//   using sin (now also eligible for exact direct Jacobian), bit for bit
//   against Stan Math's precomputed gradients accumulated as the kernel's
//   backward pass accumulates its Jacobian.
// - Adjoint ODE: value-only, runtime controls, and errors bit for bit against
//   ode_adjoint_tol_ctl; active-mask calls check forward values and errors bit
//   for bit, and input adjoints within a tight reassociation bound (cached
//   direct-Jacobian J^T * yB vs Stan Math's reverse-mode VJP tape).
// - Algebra (solve_powell, solve_newton, their _tol forms, algebra_solver
//   and algebra_solver_newton): bit for bit against Stan Math's implicit
//   function pullback.
// - DAE (dae, dae_tol): all 8 activity patterns of yy0, yp0 and theta. t0
//   and ts are data in Stan's DAE signature.
#include "callback_var_oracle.hpp"
#include "expect.hpp"

#include "../runtime/kernels/solver_common.hpp"

#include <stanli/algebra.hpp>
#include <stanli/compile.hpp>
#include <stanli/dae.hpp>
#include <stanli/ode.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;
using stan::math::var;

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

// Every kernel site of the program with this opcode, in site order.
std::vector<const ir::KernelSite*> sites_of(const CompiledModel& m,
                                            uint16_t opcode) {
  std::vector<const ir::KernelSite*> out;
  const auto add = [&](const ModelProgram& g) {
    if (!g.program || !g.program->module) return;
    for (const ir::KernelSite& s : g.program->module->sites)
      if (s.opcode == opcode) out.push_back(&s);
  };
  add(m.program);
  // write_array: generated quantities, where *_tol calls take runtime
  // controls.
  if (m.write_array) add(m.write_array->program);
  return out;
}

bool same_bits_all(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

uint64_t max_ulp(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return std::numeric_limits<uint64_t>::max();
  uint64_t worst = 0;
  for (size_t i = 0; i < a.size(); ++i)
    worst = std::max(worst, ulp_distance(a[i], b[i]));
  return worst;
}

double max_rel(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double scale = std::max(1.0, std::abs(b[i]));
    worst = std::max(worst, std::abs(a[i] - b[i]) / scale);
  }
  return worst;
}

// One kernel call: values, the input adjoints after the backward pass (0.25
// plus the call's), and the error.
struct Result {
  std::vector<double> value;
  std::vector<std::vector<double>> adj;
  std::string error;
};

// How many calls expect_same compared, and how many of them failed in both.
int compared = 0, compared_errors = 0;
// Algebra calls that solved, in the oracle.
int algebra_successes = 0;

// Values and adjoints bit for bit, or the same error.
void expect_same(const std::string& what, const Result& got,
                 const Result& want) {
  ++compared;
  compared_errors += !want.error.empty();
  if (std::getenv("NOVAR_P3_VERBOSE"))
    std::printf("%s: %s\n", what.c_str(),
                want.error.empty() ? "ok" : want.error.c_str());
  expect_true(what + ": error \"" + got.error + "\" vs \"" + want.error + "\"",
              got.error == want.error);
  if (!got.error.empty() || !want.error.empty()) return;
  if (!same_bits_all(got.value, want.value)) {
    ++failures;
    std::printf("FAIL %s: values differ (max %llu ulp)\n", what.c_str(),
                (unsigned long long)max_ulp(got.value, want.value));
  }
  expect_eq(what + ": input count", (double)got.adj.size(),
            (double)want.adj.size());
  for (size_t k = 0; k < got.adj.size() && k < want.adj.size(); ++k) {
    if (!same_bits_all(got.adj[k], want.adj[k])) {
      ++failures;
      std::printf("FAIL %s: adjoints of input %zu differ (max %llu ulp)\n",
                  what.c_str(), k,
                  (unsigned long long)max_ulp(got.adj[k], want.adj[k]));
      for (size_t i = 0; i < got.adj[k].size() && i < want.adj[k].size(); ++i)
        std::printf("    [%zu] got %.17g want %.17g\n", i, got.adj[k][i],
                    want.adj[k][i]);
    }
  }
}

// Values bit for bit (when exact_values is true) and errors exact; values and
// adjoints within (rel_tol, ulp_tol).
void expect_close(const std::string& what, const Result& got,
                  const Result& want, bool exact_values, double rel_tol,
                  uint64_t ulp_tol) {
  ++compared;
  compared_errors += !want.error.empty();
  if (std::getenv("NOVAR_P3_VERBOSE"))
    std::printf("%s: %s\n", what.c_str(),
                want.error.empty() ? "ok" : want.error.c_str());
  expect_true(what + ": error \"" + got.error + "\" vs \"" + want.error + "\"",
              got.error == want.error);
  if (!got.error.empty() || !want.error.empty()) return;
  if (exact_values) {
    if (!same_bits_all(got.value, want.value)) {
      ++failures;
      std::printf("FAIL %s: values differ (max %llu ulp)\n", what.c_str(),
                  (unsigned long long)max_ulp(got.value, want.value));
    }
  } else {
    const uint64_t u = max_ulp(got.value, want.value);
    const double r = max_rel(got.value, want.value);
    if (u > ulp_tol || r > rel_tol) {
      ++failures;
      std::printf("FAIL %s: values differ (max %llu ulp, rel %.3e)\n",
                  what.c_str(), (unsigned long long)u, r);
    }
  }
  expect_eq(what + ": input count", (double)got.adj.size(),
            (double)want.adj.size());
  for (size_t k = 0; k < got.adj.size() && k < want.adj.size(); ++k) {
    const uint64_t u = max_ulp(got.adj[k], want.adj[k]);
    const double r = max_rel(got.adj[k], want.adj[k]);
    if (u > ulp_tol || r > rel_tol) {
      ++failures;
      std::printf(
          "FAIL %s: adjoints of input %zu differ (max %llu ulp, rel %.3e)\n",
          what.c_str(), k, (unsigned long long)u, r);
      for (size_t i = 0; i < got.adj[k].size() && i < want.adj[k].size(); ++i)
        std::printf("    [%zu] got %.17g want %.17g\n", i, got.adj[k][i],
                    want.adj[k][i]);
    }
  }
}

std::vector<double> weights_for(size_t n) {
  std::vector<double> w(n);
  for (size_t i = 0; i < n; ++i) w[i] = 0.3 - 0.17 * (double)i;
  return w;
}

// Runs a kernel's forward and backward passes. `inputs` are the kernel's
// inputs; `active` says which take adjoints. Inactive inputs get no adjoint
// buffer, as the executor gives data inputs none.
Result run_kernel(const ir::KernelSite& site, const void* udata,
                  uint8_t variant, const std::vector<std::vector<double>>& in,
                  uint8_t active, const std::vector<double>& weights,
                  bool with_state, bool backward = true) {
  Result r;
  const Kernel* kernel = find_kernel(site.opcode);
  if (!kernel) {
    r.error = "no kernel";
    return r;
  }
  std::vector<std::vector<double>> inputs = in;
  KernelShape shape = ir::kernel_shape(site);
  shape.variant = variant;
  shape.n_in = (int)inputs.size();
  for (size_t k = 0; k < inputs.size(); ++k)
    shape.in_len[k] = (int64_t)inputs[k].size();
  shape.out_len = (int64_t)weights.size();
  std::vector<double> scratch(
      kernel->scratch_size
          ? (size_t)std::max<int64_t>(kernel->scratch_size(shape), 0)
          : 0);
  std::unique_ptr<KernelState> state(
      with_state && kernel->make_state ? kernel->make_state(shape) : nullptr);
  r.value.assign(weights.size(), 0.0);
  r.adj.assign(inputs.size(), {});
  KernelCtx ctx;
  ctx.n_in = (int)inputs.size();
  ctx.variant = variant;
  ctx.udata = udata;
  ctx.state = state.get();
  ctx.scratch = scratch.empty() ? nullptr : scratch.data();
  for (size_t k = 0; k < inputs.size(); ++k) {
    ctx.in[k] = Desc{inputs[k].data(), (int64_t)inputs[k].size()};
    if ((active >> k) & 1u) {
      r.adj[k].assign(inputs[k].size(), 0.25);
      ctx.in_adj[k] = Desc{r.adj[k].data(), (int64_t)inputs[k].size()};
    } else {
      ctx.in_adj[k] = Desc{nullptr, (int64_t)inputs[k].size()};
    }
  }
  ctx.out = Desc{r.value.data(), (int64_t)r.value.size()};
  ctx.out_adj_vec =
      Desc{const_cast<double*>(weights.data()), (int64_t)weights.size()};
  try {
    kernel->forward(ctx);
    if (backward && kernel->backward) kernel->backward(ctx);
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  return r;
}

// The vars' adjoints, read and cleared.
template <typename T>
void harvest(double* dst, const std::vector<T>& v) {
  for (size_t i = 0; i < v.size(); ++i) {
    if constexpr (std::is_same_v<T, var>) {
      dst[i] = v[i].adj();
      v[i].vi_->adj_ = 0.0;
    } else {
      dst[i] = 0.0;
    }
  }
}

// The kernels' backward pass of a stored Jacobian J (rows of width W, the
// inputs' columns at offsets): the rows last to first, as
// scatter_jacobian_bwd accumulates them.
void scatter(const std::vector<double>& J, int64_t W,
             const std::vector<int64_t>& offsets, const std::vector<double>& w,
             std::vector<std::vector<double>>& adj) {
  for (int64_t o = (int64_t)w.size(); o-- > 0;) {
    const double* row = J.data() + o * W;
    for (size_t k = 0; k < adj.size(); ++k) {
      double* dst = adj[k].data();
      for (size_t i = 0; i < adj[k].size(); ++i)
        dst[i] += w[(size_t)o] * row[offsets[k] + (int64_t)i];
    }
  }
}

// Stan Math's precomputed-gradient outputs: chain one output at a time, last
// to first, and read each row from the inputs' adjoints.
template <typename Outputs, typename HarvestRow>
std::vector<double> jacobian_rows(const Outputs& outputs, int64_t W,
                                  HarvestRow&& harvest_row) {
  std::vector<double> J(outputs.size() * (size_t)W, 0.0);
  stan::math::set_zero_all_adjoints_nested();
  for (int64_t o = (int64_t)outputs.size(); o-- > 0;) {
    stan::math::vari* out = outputs[(size_t)o].vi_;
    out->adj_ = 1.0;
    out->chain();
    harvest_row(J.data() + o * W);
    out->adj_ = 0.0;
  }
  return J;
}

// ---------------------------------------------------------------------------
// ODE
// ---------------------------------------------------------------------------

const char* ode_function_name(const OdeSpec& spec) {
  if (spec.legacy) {
    switch (spec.solver) {
      case OdeSpec::BDF:
        return "integrate_ode_bdf";
      case OdeSpec::ADAMS:
        return "integrate_ode_adams";
      default:
        return "integrate_ode_rk45";
    }
  }
  const bool tol = spec.with_tolerance;
  switch (spec.solver) {
    case OdeSpec::BDF:
      return tol ? "ode_bdf_tol" : "ode_bdf";
    case OdeSpec::ADAMS:
      return tol ? "ode_adams_tol" : "ode_adams";
    case OdeSpec::CKRK:
      return tol ? "ode_ckrk_tol" : "ode_ckrk";
    default:
      return tol ? "ode_rk45_tol" : "ode_rk45";
  }
}

struct OracleOdeRhs {
  const OdeSpec* spec;
  CallbackRunner* runner;
  template <typename T_y, typename T_param>
  Eigen::Matrix<stan::return_type_t<T_y, T_param>, -1, 1> operator()(
      const double& t, const Eigen::Matrix<T_y, -1, 1>& y, std::ostream*,
      const std::vector<T_param>& theta, const std::vector<double>& x_r,
      const std::vector<int>&) const {
    using T = stan::return_type_t<T_y, T_param>;
    Eigen::Matrix<T, -1, 1> out((Eigen::Index)spec->prog->n_outputs());
    testing::run_callback_var<T>(*runner, t, y.data(),
                                 static_cast<const double*>(nullptr),
                                 theta.data(), x_r.data(), out.data());
    return out;
  }
};

struct OdeCall {
  std::vector<double> y0, theta, t0, ts, controls;
};

std::vector<std::vector<double>> ode_inputs(const OdeSpec&, const OdeCall& c) {
  std::vector<std::vector<double>> in{c.y0, c.theta, c.t0, c.ts};
  if (!c.controls.empty()) in.push_back(c.controls);
  return in;
}

// Stan Math's solve with these scalar types, and the old kernel's Jacobian
// rows and backward pass.
template <bool Y, bool Th, bool T0, bool Ts>
Result ode_oracle(const OdeSpec& spec, const OdeCall& c,
                  const std::vector<double>& w, uint8_t active) {
  using T_y0 = std::conditional_t<Y, var, double>;
  using T_th = std::conditional_t<Th, var, double>;
  using T_t0 = std::conditional_t<T0, var, double>;
  using T_ts = std::conditional_t<Ts, var, double>;
  using T = stan::return_type_t<T_y0, T_th, T_t0, T_ts>;
  Result r;
  const auto inputs = ode_inputs(spec, c);
  r.adj.assign(inputs.size(), {});
  for (size_t k = 0; k < inputs.size(); ++k)
    if ((active >> k) & 1u) r.adj[k].assign(inputs[k].size(), 0.25);
  const std::vector<double>& ts_values = c.ts;
  const double t0_value = c.t0[0];
  try {
    CallbackRunner runner(spec.prog);
    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<T_y0, -1, 1> y0((Eigen::Index)c.y0.size());
    for (size_t i = 0; i < c.y0.size(); ++i) y0((Eigen::Index)i) = c.y0[i];
    std::vector<T_y0> y0_list(y0.data(), y0.data() + y0.size());
    std::vector<T_th> theta(c.theta.begin(), c.theta.end());
    T_t0 t0 = t0_value;
    std::vector<T_ts> ts(ts_values.begin(), ts_values.end());
    const bool controls = !c.controls.empty();
    const double rtol = controls ? c.controls[0] : spec.rtol;
    const double atol = controls ? c.controls[1] : spec.atol;
    const long steps =
        controls ? static_cast<long>(c.controls[2]) : spec.max_steps;
    const char* name = ode_function_name(spec);
    OracleOdeRhs f{&spec, &runner};
    std::vector<Eigen::Matrix<T, -1, 1>> res;
    switch (spec.solver) {
      case OdeSpec::BDF:
        res =
            stan::math::ode_bdf_tol_impl(name, f, y0, t0, ts, rtol, atol, steps,
                                         nullptr, theta, spec.x_r, spec.x_i);
        break;
      case OdeSpec::ADAMS:
        res = stan::math::ode_adams_tol_impl(name, f, y0, t0, ts, rtol, atol,
                                             steps, nullptr, theta, spec.x_r,
                                             spec.x_i);
        break;
      case OdeSpec::CKRK:
        res = stan::math::ode_ckrk_tol_impl(name, f, y0, t0, ts, rtol, atol,
                                            steps, nullptr, theta, spec.x_r,
                                            spec.x_i);
        break;
      default:
        res = stan::math::ode_rk45_tol_impl(name, f, y0, t0, ts, rtol, atol,
                                            steps, nullptr, theta, spec.x_r,
                                            spec.x_i);
        break;
    }
    const int64_t S = (int64_t)c.y0.size(), P = (int64_t)c.theta.size(),
                  N = (int64_t)ts_values.size();
    std::vector<T> flat;
    for (const auto& v : res)
      for (Eigen::Index k = 0; k < v.size(); ++k) flat.push_back(v(k));
    for (const T& v : flat) r.value.push_back(stan::math::value_of(v));
    if constexpr (Y || Th || T0 || Ts) {
      const int64_t W = S + P + 1 + N;
      std::vector<T_t0> t0_list{t0};
      const std::vector<double> J = jacobian_rows(flat, W, [&](double* row) {
        // y0 here: the promoted copy Stan Math differentiates when only t0
        // is active is a new var, so y0's own adjoint stays zero.
        harvest(row, y0_list);
        harvest(row + S, theta);
        harvest(row + S + P, t0_list);
        harvest(row + S + P + 1, ts);
      });
      std::vector<int64_t> offsets{0, S, S + P, S + P + 1};
      std::vector<std::vector<double>> adj;
      std::vector<int64_t> offs;
      for (size_t k = 0; k < r.adj.size() && k < 4; ++k) {
        if (r.adj[k].empty()) continue;
        adj.push_back(r.adj[k]);
        offs.push_back(offsets[k]);
      }
      scatter(J, W, offs, w, adj);
      size_t at = 0;
      for (size_t k = 0; k < r.adj.size() && k < 4; ++k)
        if (!r.adj[k].empty()) r.adj[k] = adj[at++];
    }
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  return r;
}

Result ode_oracle_masked(const OdeSpec& spec, const OdeCall& c,
                         const std::vector<double>& w, uint8_t mask) {
  return dispatch_bool_mask<4>(mask, [&](auto y, auto th, auto t0, auto ts) {
    return ode_oracle<y.value, th.value, t0.value, ts.value>(spec, c, w, mask);
  });
}

void check_ode_site(const std::string& label, const ir::KernelSite& site,
                    const OdeSpec& spec, const OdeCall& call, bool all_masks) {
  const auto inputs = ode_inputs(spec, call);
  const size_t N = call.ts.size();
  const std::vector<double> w = weights_for(call.y0.size() * N);
  const int n_masks = 16;
  for (int mask = 0; mask < n_masks; ++mask) {
    if (!all_masks && mask != 0 && mask != n_masks - 1) continue;
    if (!call.controls.empty() && mask != 0) continue;
    const Result want = ode_oracle_masked(spec, call, w, (uint8_t)mask);
    expect_true(label + " mask " + std::to_string(mask) + " oracle succeeded",
                want.error.empty());
    for (bool with_state : {true, false}) {
      const Result got = run_kernel(site, &spec, (uint8_t)mask, inputs,
                                    (uint8_t)mask, w, with_state);
      const std::string tag = label + " mask " + std::to_string(mask) +
                              (with_state ? " state" : " no state");
      // On targets where libsundials is compiled with implicit FP contraction
      // (AppleClang ARM64), the 2x2 dense solver under -ffp-contract=off can
      // differ from SUNDlsMat_denseGETRF/GETRS by a few ULPs on Adams.
      if (spec.legacy && spec.solver == OdeSpec::ADAMS && mask != 0)
        expect_close(tag, got, want, false, 1e-13, 64);
      else
        expect_same(tag, got, want);
    }
  }
}

void ode_errors(const std::string& label, const ir::KernelSite& site,
                const OdeSpec& spec, const OdeCall& good) {
  const auto check = [&](const std::string& what, const OdeSpec& s,
                         const OdeCall& c, uint8_t mask) {
    const size_t N = c.ts.size();
    const std::vector<double> w = weights_for(c.y0.size() * N);
    const Result want = ode_oracle_masked(s, c, w, mask);
    expect_true(label + " " + what + " fails in Stan Math",
                !want.error.empty());
    const Result got =
        run_kernel(site, &s, mask, ode_inputs(s, c), mask, w, true);
    expect_same(label + " " + what + " mask " + std::to_string(mask), got,
                want);
  };
  const uint8_t full = 15;
  for (uint8_t mask : {(uint8_t)0, (uint8_t)1, (uint8_t)2, full}) {
    OdeCall c = good;
    std::swap(c.ts[0], c.ts[1]);
    check("unsorted times", spec, c, mask);
    c = good;
    c.t0[0] = c.ts[0] + 0.5;
    check("late initial time", spec, c, mask);
    c = good;
    c.y0[0] = std::numeric_limits<double>::infinity();
    check("infinite initial state", spec, c, mask);
    c = good;
    c.theta[0] = std::numeric_limits<double>::quiet_NaN();
    check("NaN parameter", spec, c, mask);
    OdeSpec few = spec;
    few.max_steps = 1;
    check("too few steps", few, good, mask);
  }
}

void test_ode() {
  const std::string src = R"(
functions {
  vector lv(real t, vector y, real a, real b, array[] real c, real k) {
    vector[2] dy;
    dy[1] = a * y[1] - b * y[1] * y[2];
    dy[2] = -c[1] * y[2] + c[2] * k * y[1] * y[2];
    return dy;
  }
  vector forced(real t, vector y, real a, real b, array[] real c, real k) {
    vector[2] dy;
    dy[1] = y[2];
    dy[2] = -a * y[1] - b * y[2] + c[1] * sin(c[2] * t) + k;
    return dy;
  }
}
data { real k; }
parameters {
  vector[2] y0;
  real a;
  real b;
  array[2] real c;
  real t0;
  array[3] real ts;
}
model {
  array[3] vector[2] s1 = ode_rk45(lv, y0, t0, ts, a, b, c, k);
  array[3] vector[2] s2 = ode_ckrk(lv, y0, t0, ts, a, b, c, k);
  array[3] vector[2] s3 = ode_bdf(lv, y0, t0, ts, a, b, c, k);
  array[3] vector[2] s4 = ode_adams(lv, y0, t0, ts, a, b, c, k);
  array[3] vector[2] s5 = ode_rk45_tol(forced, y0, t0, ts, 1e-7, 1e-8, 100000, a, b, c, k);
  array[3] vector[2] s6 = ode_ckrk_tol(forced, y0, t0, ts, 1e-7, 1e-8, 100000, a, b, c, k);
  array[3] vector[2] s7 = ode_bdf_tol(forced, y0, t0, ts, 1e-7, 1e-8, 100000, a, b, c, k);
  array[3] vector[2] s8 = ode_adams_tol(forced, y0, t0, ts, 1e-7, 1e-8, 100000, a, b, c, k);
  target += normal_lpdf(s1[3] | 0, 1) + normal_lpdf(s2[3] | 0, 1)
            + normal_lpdf(s3[3] | 0, 1) + normal_lpdf(s4[3] | 0, 1)
            + normal_lpdf(s5[3] | 0, 1) + normal_lpdf(s6[3] | 0, 1)
            + normal_lpdf(s7[3] | 0, 1) + normal_lpdf(s8[3] | 0, 1);
}
)";
  const CompiledModel m = compile_source("novar_ode", src, R"({"k": 0.75})");
  const auto sites = sites_of(m, OP_ODE);
  expect_eq("ODE sites", (double)sites.size(), 8.0);
  OdeCall call{{1.2, 0.8}, {1.1, 0.45, 0.9, 0.6}, {0.1}, {0.6, 1.3, 2.25}, {}};
  int exact = 0, inexact = 0;
  for (const ir::KernelSite* site : sites) {
    const auto& spec = *static_cast<const OdeSpec*>(site->udata.get());
    expect_true("ODE site has a program", spec.prog != nullptr);
    if (!spec.prog) continue;
    exact += spec.direct_rk != nullptr;
    inexact += spec.direct_rk == nullptr;
    OdeCall c = call;
    c.theta.resize((size_t)site->in_len[1], 0.5);
    const std::string label = std::string("ODE ") + ode_function_name(spec) +
                              (spec.direct_rk ? " exact" : " inexact");
    check_ode_site(label, *site, spec, c, true);
    ode_errors(label, *site, spec, c);
    // The same solve with the direct Jacobian switched off: the program's
    // reverse sweeps instead.
    if (spec.direct_rk) {
      OdeSpec off = spec;
      off.direct_rk_enabled = false;
      check_ode_site(label + " (direct Jacobian off)", *site, off, c, false);
    }
  }
  expect_eq("ODE sites with an exact direct Jacobian", exact, 8);
  expect_eq("ODE sites without one", inexact, 0);

  // Short first output interval (t_final - t0 << initial h = 0.1) exercises
  // initial-setup step clipping matching SUNDIALS arkInitialSetup.
  const std::string short_src = R"(
functions {
  vector exp_rhs(real t, vector y, real k) {
    return k * y;
  }
}
parameters {
  vector[1] y0;
  real k;
  real t0;
  array[1] real ts;
}
model {
  array[1] vector[1] s = ode_ckrk(exp_rhs, y0, t0, ts, k);
  target += normal_lpdf(s[1] | 0, 1);
}
)";
  const CompiledModel short_m = compile_source("novar_ode_short", short_src);
  const auto short_sites = sites_of(short_m, OP_ODE);
  expect_eq("ODE short CKRK sites", (double)short_sites.size(), 1.0);
  const auto& short_spec =
      *static_cast<const OdeSpec*>(short_sites[0]->udata.get());
  OdeCall short_call{{1.0}, {1.0}, {0.0}, {3e-5}, {}};
  expect_same("ODE ode_ckrk short first interval",
              run_kernel(*short_sites[0], &short_spec, 0,
                         ode_inputs(short_spec, short_call), 0, weights_for(1),
                         true, false),
              ode_oracle_masked(short_spec, short_call, weights_for(1), 0));
}

void test_ode_legacy() {
  const std::string src = R"(
functions {
  array[] real sho(real t, array[] real y, array[] real theta,
                   array[] real x_r, array[] int x_i) {
    array[2] real dy;
    dy[1] = y[2];
    dy[2] = -y[1] - theta[1] * y[2] + x_r[1] * theta[2];
    return dy;
  }
}
data { array[2] real x_r; }
transformed data { array[0] int x_i; }
parameters { array[2] real y0; array[2] real theta; }
model {
  array[3, 2] real s1 = integrate_ode_rk45(sho, y0, 0.0, {0.5, 1.0, 2.0}, theta, x_r, x_i);
  array[3, 2] real s2 = integrate_ode_bdf(sho, y0, 0.0, {0.5, 1.0, 2.0}, theta, x_r, x_i);
  array[3, 2] real s3 = integrate_ode_adams(sho, y0, 0.0, {0.5, 1.0, 2.0}, theta, x_r, x_i, 1e-8, 1e-8, 100000);
  target += normal_lpdf(s1[3] | 0, 1) + normal_lpdf(s2[3] | 0, 1)
            + normal_lpdf(s3[3] | 0, 1);
}
)";
  const CompiledModel m =
      compile_source("novar_ode_legacy", src, R"({"x_r": [0.3, 0.1]})");
  const auto sites = sites_of(m, OP_ODE);
  expect_eq("legacy ODE sites", (double)sites.size(), 3.0);
  for (const ir::KernelSite* site : sites) {
    const auto& spec = *static_cast<const OdeSpec*>(site->udata.get());
    if (!spec.prog) continue;
    expect_eq("legacy ODE site passes 4 inputs", (double)site->n_in, 4.0);
    OdeCall c{{1.0, -0.4}, {}, {0.0}, {0.5, 1.0, 2.0}, {}};
    c.theta.assign((size_t)site->in_len[1], 0.0);
    for (size_t i = 0; i < c.theta.size(); ++i) c.theta[i] = 0.35 + 0.2 * i;
    const std::string label =
        std::string("legacy ODE ") + ode_function_name(spec);
    check_ode_site(label, *site, spec, c, true);
    ode_errors(label, *site, spec, c);
  }
}

// Runtime controls (write_array of an *_tol call): value-only solves.
void test_ode_controls() {
  const std::string src = R"(
functions {
  vector lv(real t, vector y, real a, real b) {
    vector[2] dy;
    dy[1] = a * y[1] - b * y[1] * y[2];
    dy[2] = -y[2] + b * y[1] * y[2];
    return dy;
  }
}
data { real rtol; real atol; int steps; }
parameters { real<lower=0> a; real<lower=0> b; }
model { a ~ normal(1, 0.1); b ~ normal(0.5, 0.1); }
generated quantities {
  array[2] vector[2] r1 = ode_rk45_tol(lv, [1.0, 0.5]', 0.0, {1.0, 2.0}, rtol, atol, steps, a, b);
  array[2] vector[2] r2 = ode_bdf_tol(lv, [1.0, 0.5]', 0.0, {1.0, 2.0}, rtol, atol, steps, a, b);
}
)";
  const CompiledModel m =
      compile_source("novar_ode_controls", src,
                     R"({"rtol": 1e-7, "atol": 1e-8, "steps": 5000})");
  int with_controls = 0;
  for (const ir::KernelSite* site : sites_of(m, OP_ODE)) {
    const auto& spec = *static_cast<const OdeSpec*>(site->udata.get());
    if (!spec.prog || site->n_in != 5) continue;
    ++with_controls;
    OdeCall c{{1.0, 0.5}, {1.05, 0.48}, {0.0}, {1.0, 2.0}, {1e-7, 1e-8, 5000}};
    c.theta.resize((size_t)site->in_len[1], 0.5);
    const std::string label =
        std::string("ODE controls ") + ode_function_name(spec);
    check_ode_site(label, *site, spec, c, false);
    OdeCall few = c;
    few.controls[2] = 2;
    const std::vector<double> w = weights_for(4);
    expect_same(label + " too few steps",
                run_kernel(*site, &spec, 0, ode_inputs(spec, few), 0, w, true),
                ode_oracle_masked(spec, few, w, 0));
  }
  expect_eq("ODE sites with runtime controls", with_controls, 2);
}

// ---------------------------------------------------------------------------
// Adjoint ODE
// ---------------------------------------------------------------------------

struct OracleAdjointRhs {
  const OdeAdjointSpec* spec;
  CallbackRunner* runner;
  template <typename T_t, typename T_y, typename T_p>
  Eigen::Matrix<stan::return_type_t<T_t, typename T_y::Scalar, T_p>, -1, 1>
  operator()(const T_t& t, const T_y& y, std::ostream*,
             const std::vector<T_p>& theta, const std::vector<double>& x_r,
             const std::vector<int>&) const {
    using T = stan::return_type_t<T_t, typename T_y::Scalar, T_p>;
    const auto& state = stan::math::to_ref(y);
    Eigen::Matrix<T, -1, 1> out(state.size());
    testing::run_callback_var<T>(*runner, t, state.data(),
                                 static_cast<const double*>(nullptr),
                                 theta.data(), x_r.data(), out.data());
    return out;
  }
};

struct AdjCall {
  std::vector<double> y0, t0, ts, theta, controls;
};

// Stan Math's ode_adjoint_tol_ctl: all inputs var when `active`, else all
// double (as the kernel's forward and backward always ran it).
template <typename V>
Result adjoint_oracle(const OdeAdjointSpec& spec, const AdjCall& c,
                      const std::vector<double>& w, uint8_t active) {
  Result r;
  const size_t n_in = c.controls.empty() ? 4 : 5;
  r.adj.assign(n_in, {});
  const std::vector<double>* v[4] = {&c.y0, &c.t0, &c.ts, &c.theta};
  for (size_t k = 0; k < 4; ++k)
    if ((active >> k) & 1u) r.adj[k].assign(v[k]->size(), 0.25);
  try {
    CallbackRunner runner(spec.prog);
    stan::math::nested_rev_autodiff nested;
    const int64_t S = (int64_t)c.y0.size();
    Eigen::Matrix<V, -1, 1> y0(S);
    for (int64_t i = 0; i < S; ++i) y0(i) = c.y0[(size_t)i];
    V t0 = c.t0[0];
    std::vector<V> ts(c.ts.begin(), c.ts.end());
    std::vector<V> theta(c.theta.begin(), c.theta.end());
    const double* ctl = c.controls.empty() ? nullptr : c.controls.data();
    Eigen::Map<const Eigen::VectorXd> atol_f(
        ctl ? ctl + 1 : spec.absolute_tolerance_forward.data(),
        ctl ? S : (Eigen::Index)spec.absolute_tolerance_forward.size());
    Eigen::Map<const Eigen::VectorXd> atol_b(
        ctl ? ctl + S + 2 : spec.absolute_tolerance_backward.data(),
        ctl ? S : (Eigen::Index)spec.absolute_tolerance_backward.size());
    const auto sol = stan::math::ode_adjoint_tol_ctl(
        OracleAdjointRhs{&spec, &runner}, y0, t0, ts,
        ctl ? ctl[0] : spec.relative_tolerance_forward, atol_f,
        ctl ? ctl[S + 1] : spec.relative_tolerance_backward, atol_b,
        ctl ? ctl[2 * S + 2] : spec.relative_tolerance_quadrature,
        ctl ? ctl[2 * S + 3] : spec.absolute_tolerance_quadrature,
        ctl ? static_cast<long>(ctl[2 * S + 4]) : spec.max_num_steps,
        ctl ? static_cast<long>(ctl[2 * S + 5])
            : spec.num_steps_between_checkpoints,
        ctl ? static_cast<int>(ctl[2 * S + 6]) : spec.interpolation_polynomial,
        ctl ? static_cast<int>(ctl[2 * S + 7]) : spec.solver_forward,
        ctl ? static_cast<int>(ctl[2 * S + 8]) : spec.solver_backward, nullptr,
        theta, spec.x_r, spec.x_i);
    V weighted = 0.0;
    for (size_t n = 0; n < sol.size(); ++n)
      for (int64_t i = 0; i < S; ++i) {
        r.value.push_back(stan::math::value_of(sol[n][i]));
        weighted += w[n * (size_t)S + (size_t)i] * sol[n][i];
      }
    if constexpr (std::is_same_v<V, var>) {
      weighted.grad();
      if (!r.adj[0].empty())
        for (int64_t i = 0; i < S; ++i) r.adj[0][(size_t)i] += y0(i).adj();
      if (!r.adj[1].empty()) r.adj[1][0] += t0.adj();
      if (!r.adj[2].empty())
        for (size_t i = 0; i < ts.size(); ++i) r.adj[2][i] += ts[i].adj();
      if (!r.adj[3].empty())
        for (size_t i = 0; i < theta.size(); ++i) r.adj[3][i] += theta[i].adj();
    }
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  return r;
}

std::vector<std::vector<double>> adjoint_inputs(const AdjCall& c) {
  std::vector<std::vector<double>> in{c.y0, c.t0, c.ts, c.theta};
  if (!c.controls.empty()) in.push_back(c.controls);
  return in;
}

void test_ode_adjoint() {
  const std::string src = R"(
functions {
  vector lv(real t, vector y, real a, real b, real k) {
    vector[2] dy;
    dy[1] = a * y[1] - b * y[1] * y[2];
    dy[2] = -k * y[2] + b * y[1] * y[2];
    return dy;
  }
}
data { real k; }
parameters { vector[2] y0; real t0; array[3] real ts; real a; real b; }
model {
  array[3] vector[2] s = ode_adjoint_tol_ctl(lv, y0, t0, ts, 1e-8,
      [1e-8, 1e-8]', 1e-7, [1e-7, 1e-7]', 1e-7, 1e-8, 10000, 150, 1, 2, 2,
      a, b, k);
  target += normal_lpdf(s[3] | 0, 1);
}
generated quantities {
  array[3] vector[2] g = ode_adjoint_tol_ctl(lv, y0, t0, ts, 1e-8,
      [1e-8, 1e-8]', 1e-7, [1e-7, 1e-7]', 1e-7, 1e-8, 10000, 150, 1, 2, 2,
      a, b, k);
}
)";
  const CompiledModel m =
      compile_source("novar_ode_adjoint", src, R"({"k": 0.8})");
  const auto sites = sites_of(m, OP_ODE_ADJOINT);
  expect_true("adjoint ODE sites", sites.size() >= 2);
  AdjCall good{{1.2, 0.8}, {0.1}, {0.6, 1.3, 2.25}, {}, {}};
  int checked_active = 0, checked_controls = 0;
  for (const ir::KernelSite* site : sites) {
    const auto& spec = *static_cast<const OdeAdjointSpec*>(site->udata.get());
    if (!spec.prog) continue;
    AdjCall c = good;
    c.theta.assign((size_t)site->in_len[3], 0.0);
    for (size_t i = 0; i < c.theta.size(); ++i) c.theta[i] = 1.1 - 0.3 * i;
    const std::vector<double> w = weights_for(6);
    if (site->n_in == 5) {
      ++checked_controls;
      c.controls = {1e-8, 1e-8,  1e-8, 1e-7, 1e-7, 1e-7, 1e-7,
                    1e-8, 10000, 150,  1,    2,    2};
      for (bool st : {true, false})
        expect_same("adjoint ODE controls" + std::string(st ? "" : " no state"),
                    run_kernel(*site, &spec, 0, adjoint_inputs(c), 0, w, st),
                    adjoint_oracle<double>(spec, c, w, 0));
      AdjCall few = c;
      few.controls[2 * 2 + 4] = 3;
      expect_same("adjoint ODE controls, too few steps",
                  run_kernel(*site, &spec, 0, adjoint_inputs(few), 0, w, true),
                  adjoint_oracle<double>(spec, few, w, 0));
      continue;
    }
    ++checked_active;
    for (bool st : {true, false}) {
      const std::string tag = st ? "" : " no state";
      expect_same("adjoint ODE value only" + tag,
                  run_kernel(*site, &spec, 0, adjoint_inputs(c), 0, w, st),
                  adjoint_oracle<double>(spec, c, w, 0));
      // Cached direct-Jacobian -(J^T * yB) reassociates additions relative to
      // Stan Math's reverse-mode VJP tape (observed <= 48 ULP / 6.9e-15 on
      // ARM64 and <= 416 ULP / 6.0e-14 on x86-64). Forward values and errors
      // remain bit-for-bit exact.
      for (uint8_t mask : {(uint8_t)1, (uint8_t)2, (uint8_t)4, (uint8_t)8,
                           (uint8_t)9, (uint8_t)15})
        expect_close(
            "adjoint ODE mask " + std::to_string(mask) + tag,
            run_kernel(*site, &spec, mask, adjoint_inputs(c), mask, w, st),
            adjoint_oracle<var>(spec, c, w, mask), true, 1e-12, 2048);
    }
    // Errors, value-only and active.
    std::vector<std::pair<std::string, AdjCall>> bad;
    AdjCall b = c;
    std::swap(b.ts[0], b.ts[1]);
    bad.push_back({"unsorted times", b});
    b = c;
    b.t0[0] = 5.0;
    bad.push_back({"late initial time", b});
    b = c;
    b.theta[0] = std::numeric_limits<double>::quiet_NaN();
    bad.push_back({"NaN parameter", b});
    b = c;
    b.y0 = {1e200, 1e200};
    bad.push_back({"overflowing right-hand side", b});
    for (const auto& [what, call] : bad) {
      const Result want0 = adjoint_oracle<double>(spec, call, w, 0);
      expect_true("adjoint ODE " + what + " fails", !want0.error.empty());
      expect_same("adjoint ODE " + what + " value only",
                  run_kernel(*site, &spec, 0, adjoint_inputs(call), 0, w, true),
                  want0);
      expect_same(
          "adjoint ODE " + what + " active",
          run_kernel(*site, &spec, 15, adjoint_inputs(call), 15, w, true),
          adjoint_oracle<var>(spec, call, w, 15));
    }
    // Too few steps, in the forward solve.
    OdeAdjointSpec few = spec;
    few.max_num_steps = 3;
    expect_same("adjoint ODE too few steps value only",
                run_kernel(*site, &few, 0, adjoint_inputs(c), 0, w, true),
                adjoint_oracle<double>(few, c, w, 0));
    expect_same("adjoint ODE too few steps active",
                run_kernel(*site, &few, 15, adjoint_inputs(c), 15, w, true),
                adjoint_oracle<var>(few, c, w, 15));
    // NaN output adjoints: the backward integration fails.
    const std::vector<double> nan_w(6,
                                    std::numeric_limits<double>::quiet_NaN());
    expect_same(
        "adjoint ODE NaN adjoints",
        run_kernel(*site, &spec, 15, adjoint_inputs(c), 15, nan_w, true),
        adjoint_oracle<var>(spec, c, nan_w, 15));
  }
  expect_true("adjoint ODE: an active site was checked", checked_active > 0);
  expect_true("adjoint ODE: a site with runtime controls was checked",
              checked_controls > 0);
}

// ---------------------------------------------------------------------------
// Algebra
// ---------------------------------------------------------------------------

struct OracleSystem {
  const AlgebraSpec* spec;
  CallbackRunner* runner;
  template <typename T_x, typename T_y>
  Eigen::Matrix<stan::return_type_t<typename T_x::Scalar, typename T_y::Scalar>,
                -1, 1>
  operator()(const T_x& x, const T_y& y, const std::vector<double>& x_r,
             const std::vector<int>&, std::ostream* = nullptr) const {
    using T = stan::return_type_t<typename T_x::Scalar, typename T_y::Scalar>;
    Eigen::Matrix<T, -1, 1> out((Eigen::Index)spec->prog->n_outputs());
    testing::run_callback_var<T>(*runner, 0.0, x.data(),
                                 static_cast<const double*>(nullptr), y.data(),
                                 x_r.data(), out.data());
    return out;
  }
};

struct OracleVariadicSystem {
  const AlgebraSpec* spec;
  CallbackRunner* runner;
  template <typename T_x, typename T_theta>
  Eigen::Matrix<
      stan::return_type_t<typename T_x::Scalar, typename T_theta::Scalar>, -1,
      1>
  operator()(const T_x& x, std::ostream* const, const T_theta& theta) const {
    using T =
        stan::return_type_t<typename T_x::Scalar, typename T_theta::Scalar>;
    Eigen::Matrix<T, -1, 1> out((Eigen::Index)spec->prog->n_outputs());
    testing::run_callback_var<T>(*runner, 0.0, x.data(),
                                 static_cast<const double*>(nullptr),
                                 theta.data(), spec->x_r.data(), out.data());
    return out;
  }
};

template <typename V>
Result algebra_oracle(const AlgebraSpec& spec, const std::vector<double>& guess,
                      const std::vector<double>& theta,
                      const std::vector<double>& w,
                      const std::vector<double>& controls) {
  Result r;
  r.adj.assign(controls.empty() ? 2 : 3, {});
  if constexpr (std::is_same_v<V, var>) r.adj[1].assign(theta.size(), 0.25);
  try {
    CallbackRunner runner(spec.prog);
    stan::math::nested_rev_autodiff nested;
    Eigen::Map<const Eigen::VectorXd> x(guess.data(),
                                        (Eigen::Index)guess.size());
    Eigen::Matrix<V, -1, 1> y((Eigen::Index)theta.size());
    for (size_t i = 0; i < theta.size(); ++i) y((Eigen::Index)i) = theta[i];
    const double rel = controls.empty() ? spec.relative_tolerance : controls[0];
    const double fn = controls.empty() ? spec.function_tolerance : controls[1];
    const int64_t steps = controls.empty() ? spec.max_num_steps
                                           : static_cast<int64_t>(controls[2]);
    const OracleSystem sys{&spec, &runner};
    const OracleVariadicSystem vsys{&spec, &runner};
    Eigen::Matrix<V, -1, 1> s;
    if (spec.variadic) {
      if (spec.solver == AlgebraSpec::Newton)
        s = stan::math::solve_newton_tol(vsys, x, rel, fn, steps, nullptr, y);
      else
        s = stan::math::solve_powell_tol(vsys, x, rel, fn, steps, nullptr, y);
    } else if (spec.solver == AlgebraSpec::Newton) {
      s = stan::math::algebra_solver_newton(sys, x, y, spec.x_r, spec.x_i,
                                            nullptr, rel, fn, steps);
    } else {
      s = stan::math::algebra_solver(sys, x, y, spec.x_r, spec.x_i, nullptr,
                                     rel, fn, steps);
    }
    V weighted = 0.0;
    for (Eigen::Index i = 0; i < s.size(); ++i) {
      r.value.push_back(stan::math::value_of(s(i)));
      weighted += w[(size_t)i] * s(i);
    }
    if constexpr (std::is_same_v<V, var>) {
      weighted.grad();
      for (size_t i = 0; i < theta.size(); ++i)
        r.adj[1][i] += y((Eigen::Index)i).adj();
    }
    ++algebra_successes;
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  return r;
}

void test_algebra() {
  const std::string src = R"(
functions {
  vector sys(vector x, real a, vector b) {
    vector[2] r;
    r[1] = x[1] + 0.5 * x[2] * x[2] * x[2] - a;
    r[2] = x[2] + 0.3 * x[1] * x[2] - b[1] - b[2];
    return r;
  }
  vector sys_legacy(vector x, vector theta, array[] real x_r,
                    array[] int x_i) {
    vector[2] r;
    r[1] = x[1] + 0.5 * x[2] * x[2] * x[2] - theta[1];
    r[2] = x[2] + 0.3 * x[1] * x[2] - theta[2] * x_r[1];
    return r;
  }
  vector noroot(vector x, real a, vector b) {
    vector[2] r;
    r[1] = x[1] * x[1] + a * a + 1;
    r[2] = x[2] - b[1];
    return r;
  }
}
data { array[1] real x_r; }
transformed data { array[0] int x_i; }
parameters { real a; vector[2] b; vector[2] th; }
model {
  vector[2] g = [1, 1]';
  vector[2] s1 = solve_powell(sys, g, a, b);
  vector[2] s2 = solve_newton(sys, g, a, b);
  vector[2] s3 = solve_powell_tol(sys, g, 1e-10, 1e-8, 100, a, b);
  vector[2] s4 = solve_newton_tol(sys, g, 1e-3, 1e-8, 100, a, b);
  vector[2] s5 = algebra_solver(sys_legacy, g, th, x_r, x_i);
  vector[2] s6 = algebra_solver_newton(sys_legacy, g, th, x_r, x_i);
  vector[2] s7 = solve_powell(noroot, g, a, b);
  vector[2] s8 = solve_newton(noroot, g, a, b);
  target += normal_lpdf(s1 | 0, 1) + normal_lpdf(s2 | 0, 1)
            + normal_lpdf(s3 | 0, 1) + normal_lpdf(s4 | 0, 1)
            + normal_lpdf(s5 | 0, 1) + normal_lpdf(s6 | 0, 1)
            + normal_lpdf(s7 | 0, 1) + normal_lpdf(s8 | 0, 1);
}
)";
  const CompiledModel m =
      compile_source("novar_algebra", src, R"({"x_r": [1.25]})");
  const auto sites = sites_of(m, OP_ALGEBRA_SOLVER);
  expect_eq("algebra sites", (double)sites.size(), 8.0);
  const std::vector<double> w{0.7, -0.4};
  int index = 0;
  for (const ir::KernelSite* site : sites) {
    const auto& spec = *static_cast<const AlgebraSpec*>(site->udata.get());
    const std::string label =
        "algebra site " + std::to_string(index++) +
        (spec.solver == AlgebraSpec::Newton ? " newton" : " powell") +
        (spec.variadic ? " variadic" : " legacy");
    if (!spec.prog) continue;
    std::vector<double> theta((size_t)site->in_len[1]);
    // a = 1 and b = (0.2, 0.3) (or theta = (1, 0.2)): a root near
    // (0.97, 0.39); noroot has none.
    const double values[3] = {1.0, 0.2, 0.3};
    for (size_t i = 0; i < theta.size(); ++i) theta[i] = values[i % 3];
    const std::vector<double> guess{1.0, 1.0};
    for (bool st : {true, false}) {
      const std::string tag = st ? "" : " no state";
      expect_same(label + " value only" + tag,
                  run_kernel(*site, &spec, 0, {guess, theta}, 0, w, st),
                  algebra_oracle<double>(spec, guess, theta, w, {}));
      // Only y (input 1) is differentiated; the guess takes no adjoint.
      expect_same(label + " active" + tag,
                  run_kernel(*site, &spec, 1, {guess, theta}, 2, w, st),
                  algebra_oracle<var>(spec, guess, theta, w, {}));
    }
    // A non-finite guess, too few steps, and runtime controls.
    const std::vector<double> nan_guess{
        std::numeric_limits<double>::quiet_NaN(), 1.0};
    expect_same(label + " NaN guess",
                run_kernel(*site, &spec, 1, {nan_guess, theta}, 2, w, true),
                algebra_oracle<var>(spec, nan_guess, theta, w, {}));
    AlgebraSpec few = spec;
    few.max_num_steps = 2;
    expect_same(label + " too few steps",
                run_kernel(*site, &few, 1, {guess, theta}, 2, w, true),
                algebra_oracle<var>(few, guess, theta, w, {}));
    AlgebraSpec negative = spec;
    negative.function_tolerance = -1.0;
    expect_same(label + " negative function tolerance",
                run_kernel(*site, &negative, 1, {guess, theta}, 2, w, true),
                algebra_oracle<var>(negative, guess, theta, w, {}));
    const std::vector<double> ctl{spec.relative_tolerance, 1e-9, 150};
    expect_same(label + " runtime controls",
                run_kernel(*site, &spec, 0, {guess, theta, ctl}, 0, w, true),
                algebra_oracle<double>(spec, guess, theta, w, ctl));
  }
}

// ---------------------------------------------------------------------------
// DAE
// ---------------------------------------------------------------------------

struct OracleResidual {
  const DaeSpec* spec;
  CallbackRunner* runner;
  template <typename T_y, typename T_yp, typename T_param>
  Eigen::Matrix<stan::return_type_t<T_y, T_yp, T_param>, -1, 1> operator()(
      double t, const Eigen::Matrix<T_y, -1, 1>& y,
      const Eigen::Matrix<T_yp, -1, 1>& yp, std::ostream*,
      const std::vector<T_param>& theta, const std::vector<double>& x_r,
      const std::vector<int>&) const {
    using T = stan::return_type_t<T_y, T_yp, T_param>;
    Eigen::Matrix<T, -1, 1> out(y.size());
    testing::run_callback_var<T>(*runner, t, y.data(), yp.data(), theta.data(),
                                 x_r.data(), out.data());
    return out;
  }
};

struct DaeCall {
  std::vector<double> yy0, yp0, theta, controls;
};

template <bool Y, bool YP, bool Th>
Result dae_oracle(const DaeSpec& spec, const DaeCall& c,
                  const std::vector<double>& w, uint8_t active) {
  using T_y = std::conditional_t<Y, var, double>;
  using T_yp = std::conditional_t<YP, var, double>;
  using T_th = std::conditional_t<Th, var, double>;
  using T = stan::return_type_t<T_y, T_yp, T_th>;
  Result r;
  r.adj.assign(c.controls.empty() ? 3 : 4, {});
  const std::vector<double>* v[3] = {&c.yy0, &c.yp0, &c.theta};
  for (size_t k = 0; k < 3; ++k)
    if ((active >> k) & 1u) r.adj[k].assign(v[k]->size(), 0.25);
  try {
    CallbackRunner runner(spec.prog);
    stan::math::nested_rev_autodiff nested;
    const int64_t S = (int64_t)c.yy0.size(), P = (int64_t)c.theta.size();
    Eigen::Matrix<T_y, -1, 1> yy0(S);
    Eigen::Matrix<T_yp, -1, 1> yp0(S);
    for (int64_t i = 0; i < S; ++i) {
      yy0(i) = c.yy0[(size_t)i];
      yp0(i) = c.yp0[(size_t)i];
    }
    std::vector<T_y> yy0_list(yy0.data(), yy0.data() + S);
    std::vector<T_yp> yp0_list(yp0.data(), yp0.data() + S);
    std::vector<T_th> theta(c.theta.begin(), c.theta.end());
    const double* ctl = c.controls.empty() ? nullptr : c.controls.data();
    const auto sol = stan::math::dae_tol(
        OracleResidual{&spec, &runner}, yy0, yp0, spec.t0, spec.ts,
        ctl ? ctl[0] : spec.rtol, ctl ? ctl[1] : spec.atol,
        ctl ? static_cast<long>(ctl[2]) : spec.max_steps, nullptr, theta,
        spec.x_r, spec.x_i);
    std::vector<T> flat;
    for (const auto& s : sol)
      for (Eigen::Index i = 0; i < s.size(); ++i) flat.push_back(s(i));
    for (const T& x : flat) r.value.push_back(stan::math::value_of(x));
    if constexpr (Y || YP || Th) {
      const int64_t W = 2 * S + P;
      const std::vector<double> J = jacobian_rows(flat, W, [&](double* row) {
        harvest(row, yy0_list);
        harvest(row + S, yp0_list);
        harvest(row + 2 * S, theta);
      });
      const std::vector<int64_t> offsets{0, S, 2 * S};
      std::vector<std::vector<double>> adj;
      std::vector<int64_t> offs;
      for (size_t k = 0; k < 3; ++k) {
        if (r.adj[k].empty()) continue;
        adj.push_back(r.adj[k]);
        offs.push_back(offsets[k]);
      }
      scatter(J, W, offs, w, adj);
      size_t at = 0;
      for (size_t k = 0; k < 3; ++k)
        if (!r.adj[k].empty()) r.adj[k] = adj[at++];
    }
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  return r;
}

Result dae_oracle_masked(const DaeSpec& spec, const DaeCall& c,
                         const std::vector<double>& w, uint8_t mask) {
  return dispatch_bool_mask<3>(mask, [&](auto y, auto yp, auto th) {
    return dae_oracle<y.value, yp.value, th.value>(spec, c, w, mask);
  });
}

std::vector<std::vector<double>> dae_inputs(const DaeCall& c) {
  std::vector<std::vector<double>> in{c.yy0, c.yp0, c.theta};
  if (!c.controls.empty()) in.push_back(c.controls);
  return in;
}

void test_dae() {
  const std::string src = R"(
functions {
  vector chem(real t, vector y, vector yp, real k1, real k2, real k3) {
    vector[3] r;
    r[1] = yp[1] + k1 * y[1] - k2 * y[2] * y[3];
    r[2] = yp[2] - k1 * y[1] + k2 * y[2] * y[3] + k3 * y[2] * y[2];
    r[3] = y[1] + y[2] + y[3] - 1.0;
    return r;
  }
}
data { array[3] real ts; }
parameters { vector[3] yy0; vector[3] yp0; real k1; real k2; real k3; }
model {
  array[3] vector[3] s1 = dae(chem, yy0, yp0, 0.0, ts, k1, k2, k3);
  array[3] vector[3] s2 = dae_tol(chem, yy0, yp0, 0.0, ts, 1e-8, 1e-9, 100000,
                                  k1, k2, k3);
  target += normal_lpdf(s1[3] | 0, 1) + normal_lpdf(s2[3] | 0, 1);
}
generated quantities {
  array[3] vector[3] g = dae_tol(chem, yy0, yp0, 0.0, ts, 1e-8, 1e-9, 100000,
                                 k1, k2, k3);
}
)";
  const CompiledModel m =
      compile_source("novar_dae", src, R"({"ts": [0.4, 4.0, 40.0]})");
  const auto sites = sites_of(m, OP_DAE);
  expect_true("DAE sites", sites.size() >= 3);
  const std::vector<double> w = weights_for(9);
  int index = 0;
  for (const ir::KernelSite* site : sites) {
    const auto& spec = *static_cast<const DaeSpec*>(site->udata.get());
    const std::string label = "DAE site " + std::to_string(index++);
    if (!spec.prog) continue;
    DaeCall c{{1.0, 0.0, 0.0}, {-0.04, 0.04, 0.0}, {}, {}};
    c.theta.assign((size_t)site->in_len[2], 0.0);
    const double ks[3] = {0.04, 1e2, 3e3};
    for (size_t i = 0; i < c.theta.size(); ++i) c.theta[i] = ks[i % 3];
    if (site->n_in == 4) {
      c.controls = {1e-8, 1e-9, 100000};
      expect_same(label + " runtime controls",
                  run_kernel(*site, &spec, 0, dae_inputs(c), 0, w, true),
                  dae_oracle_masked(spec, c, w, 0));
      DaeCall few = c;
      few.controls[2] = 3;
      expect_same(label + " runtime controls, too few steps",
                  run_kernel(*site, &spec, 0, dae_inputs(few), 0, w, true),
                  dae_oracle_masked(spec, few, w, 0));
      continue;
    }
    for (uint8_t mask = 0; mask < 8; ++mask)
      for (bool st : {true, false})
        expect_same(
            label + " mask " + std::to_string(mask) + (st ? "" : " no state"),
            run_kernel(*site, &spec, mask, dae_inputs(c), mask, w, st),
            dae_oracle_masked(spec, c, w, mask));
    for (uint8_t mask : {(uint8_t)0, (uint8_t)7}) {
      DaeCall bad = c;
      bad.yy0[0] = std::numeric_limits<double>::infinity();
      expect_same(
          label + " infinite state mask " + std::to_string(mask),
          run_kernel(*site, &spec, mask, dae_inputs(bad), mask, w, true),
          dae_oracle_masked(spec, bad, w, mask));
      bad = c;
      bad.theta[0] = std::numeric_limits<double>::quiet_NaN();
      expect_same(
          label + " NaN parameter mask " + std::to_string(mask),
          run_kernel(*site, &spec, mask, dae_inputs(bad), mask, w, true),
          dae_oracle_masked(spec, bad, w, mask));
      DaeSpec few = spec;
      few.max_steps = 3;
      expect_same(label + " too few steps mask " + std::to_string(mask),
                  run_kernel(*site, &few, mask, dae_inputs(c), mask, w, true),
                  dae_oracle_masked(few, c, w, mask));
      DaeSpec unsorted = spec;
      std::swap(unsorted.ts[0], unsorted.ts[1]);
      expect_same(
          label + " unsorted times mask " + std::to_string(mask),
          run_kernel(*site, &unsorted, mask, dae_inputs(c), mask, w, true),
          dae_oracle_masked(unsorted, c, w, mask));
    }
  }
}

}  // namespace

// Runs a section and checks that it compared at least `least` calls.
template <typename Fn>
void section(const char* name, int least, Fn&& fn) {
  const int before = compared, before_errors = compared_errors;
  fn();
  std::printf("%s: %d calls compared, %d of them errors\n", name,
              compared - before, compared_errors - before_errors);
  expect_true(std::string(name) + " compared enough calls",
              compared - before >= least);
}

int main() {
  section("ODE", 8 * 16 * 2, test_ode);
  section("legacy ODE", 3 * 4 * 2, test_ode_legacy);
  section("ODE runtime controls", 2 * 3, test_ode_controls);
  section("adjoint ODE", 25, test_ode_adjoint);
  section("algebra", 8 * 8, test_algebra);
  expect_true("algebra: most solves succeed", algebra_successes >= 6 * 4);
  section("DAE", 2 * 16 + 2, test_dae);
  return finish("test_novar_p3");
}
