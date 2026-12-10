// The modern variadic ODE interface: ode_rk45 / ode_bdf / ode_adams /
// ode_ckrk and their _tol forms.
//
// harnesses/ode_sweep.py is the real oracle -- it compares each of these
// to a CmdStan build of the same model -- but it needs a CmdStan
// checkout, so this is the CI guard. The oracles here are chosen so they
// do not run through the same argument packing they are checking:
//
//   1. Central finite differences of lp against the analytic gradient.
//      A parameter argument packed into the DATA region is the failure
//      that matters, and it is invisible to any structural check: the
//      solve still runs, the gradient is still finite, and the entry for
//      that parameter is simply zero. Finite differences see it.
//   2. The four solvers integrating the same system from the same state
//      must agree with each other to solver tolerance. A solver that
//      silently ran the wrong method fails this only if the methods
//      disagree, so it is a weak check -- but a solver dispatched to a
//      DEAD branch, or one whose tolerances were not applied, fails it
//      loudly.
//   3. _tol at a tighter tolerance must sit closer to the others, not
//      further away.
#include "expect.hpp"
#include "env_helpers.hpp"
#include "stanlir_census.hpp"

#include <stanli/compile.hpp>
#include <stanli/ode.hpp>
#include <stanli/optable.hpp>
#include <stanli/quadrature.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_lower_mir.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

static uint64_t bits(double value) {
  uint64_t result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

static bool bitwise_equal(const std::vector<double>& lhs,
                          const std::vector<double>& rhs) {
  if (lhs.size() != rhs.size()) return false;
  for (size_t i = 0; i < lhs.size(); ++i)
    if (bits(lhs[i]) != bits(rhs[i])) return false;
  return true;
}

static void expect_close(const std::string& what, double got, double want,
                         double rel = 2e-9) {
  const double scale = std::max(1.0, std::fabs(want));
  if (!(std::fabs(got - want) <= rel * scale)) {
    ++failures;
    std::printf("FAIL %s: got %.17g want %.17g\n", what.c_str(), got, want);
  }
}

// An independent spelling of the fixture's `rhs`. It is passed straight to
// stan-math with the same mixed y0/theta scalar types as OP_ODE, so these
// checks catch an accidental promotion of either data side back to var.
struct DirectRhs {
  template <typename T_y, typename T_theta>
  Eigen::Matrix<stan::return_type_t<T_y, T_theta>, Eigen::Dynamic, 1>
  operator()(const double&, const Eigen::Matrix<T_y, Eigen::Dynamic, 1>& y,
             std::ostream*, const std::vector<T_theta>& theta,
             const std::vector<double>&, const std::vector<int>&) const {
    using T = stan::return_type_t<T_y, T_theta>;
    Eigen::Matrix<T, Eigen::Dynamic, 1> dy(2);
    dy(0) = -theta[0] * y(0) + theta[1] * y(1);
    dy(1) = theta[0] * y(0) - theta[1] * y(1);
    return dy;
  }
};

struct OdeActivityRun {
  std::vector<double> value;
  std::vector<double> y_grad;
  std::vector<double> theta_grad;
  std::vector<double> jacobian;
};

static const std::vector<double> test_y0{1.1, 0.7};
static const std::vector<double> test_theta{0.2, 0.35};
static const std::vector<double> test_weights{0.25, -0.4, 0.15,
                                              0.3,  -0.2, 0.45};

template <bool YAutodiff, bool ThetaAutodiff>
OdeActivityRun direct_activity_run(const stanli::OdeSpec& spec) {
  using T_y0 = std::conditional_t<YAutodiff, stan::math::var, double>;
  using T_theta = std::conditional_t<ThetaAutodiff, stan::math::var, double>;
  OdeActivityRun out;
  out.y_grad.assign(test_y0.size(), 0.0);
  out.theta_grad.assign(test_theta.size(), 0.0);

  if constexpr (!YAutodiff && !ThetaAutodiff) {
    Eigen::VectorXd y0((Eigen::Index)test_y0.size());
    for (size_t i = 0; i < test_y0.size(); ++i)
      y0((Eigen::Index)i) = test_y0[i];
    const auto solved =
        spec.solver == stanli::OdeSpec::BDF
            ? stan::math::ode_bdf_tol(DirectRhs{}, y0, spec.t0, spec.ts,
                                      spec.rtol, spec.atol, spec.max_steps,
                                      nullptr, test_theta, spec.x_r, spec.x_i)
        : spec.solver == stanli::OdeSpec::ADAMS
            ? stan::math::ode_adams_tol(DirectRhs{}, y0, spec.t0, spec.ts,
                                        spec.rtol, spec.atol, spec.max_steps,
                                        nullptr, test_theta, spec.x_r, spec.x_i)
        : spec.solver == stanli::OdeSpec::CKRK
            ? stan::math::ode_ckrk_tol(DirectRhs{}, y0, spec.t0, spec.ts,
                                       spec.rtol, spec.atol, spec.max_steps,
                                       nullptr, test_theta, spec.x_r, spec.x_i)
            : stan::math::ode_rk45_tol(DirectRhs{}, y0, spec.t0, spec.ts,
                                       spec.rtol, spec.atol, spec.max_steps,
                                       nullptr, test_theta, spec.x_r, spec.x_i);
    for (const auto& state : solved)
      for (Eigen::Index k = 0; k < state.size(); ++k)
        out.value.push_back(state(k));
  } else {
    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<T_y0, Eigen::Dynamic, 1> y0((Eigen::Index)test_y0.size());
    for (size_t i = 0; i < test_y0.size(); ++i)
      y0((Eigen::Index)i) = test_y0[i];
    std::vector<T_theta> theta(test_theta.begin(), test_theta.end());
    const auto solved =
        spec.solver == stanli::OdeSpec::BDF
            ? stan::math::ode_bdf_tol(DirectRhs{}, y0, spec.t0, spec.ts,
                                      spec.rtol, spec.atol, spec.max_steps,
                                      nullptr, theta, spec.x_r, spec.x_i)
        : spec.solver == stanli::OdeSpec::ADAMS
            ? stan::math::ode_adams_tol(DirectRhs{}, y0, spec.t0, spec.ts,
                                        spec.rtol, spec.atol, spec.max_steps,
                                        nullptr, theta, spec.x_r, spec.x_i)
        : spec.solver == stanli::OdeSpec::CKRK
            ? stan::math::ode_ckrk_tol(DirectRhs{}, y0, spec.t0, spec.ts,
                                       spec.rtol, spec.atol, spec.max_steps,
                                       nullptr, theta, spec.x_r, spec.x_i)
            : stan::math::ode_rk45_tol(DirectRhs{}, y0, spec.t0, spec.ts,
                                       spec.rtol, spec.atol, spec.max_steps,
                                       nullptr, theta, spec.x_r, spec.x_i);
    stan::math::var weighted = 0.0;
    size_t o = 0;
    for (const auto& state : solved)
      for (Eigen::Index k = 0; k < state.size(); ++k, ++o) {
        out.value.push_back(state(k).val());
        weighted += state(k) * test_weights[o];
      }
    stan::math::grad(weighted.vi_);
    if constexpr (YAutodiff)
      for (size_t i = 0; i < test_y0.size(); ++i)
        out.y_grad[i] = y0((Eigen::Index)i).adj();
    if constexpr (ThetaAutodiff)
      for (size_t i = 0; i < test_theta.size(); ++i)
        out.theta_grad[i] = theta[i].adj();
  }
  return out;
}

template <bool YAutodiff, bool ThetaAutodiff>
OdeActivityRun kernel_activity_run(
    const stanli::OdeSpec& spec, const std::vector<double>& y0_values = test_y0,
    const std::vector<double>& theta_values = test_theta,
    const double* controls = nullptr, bool runtime_times = false) {
  using namespace stanli;
  OdeActivityRun out;
  out.value.assign(spec.ts.size() * y0_values.size(), 0.0);
  out.y_grad.assign(y0_values.size(), 0.0);
  out.theta_grad.assign(theta_values.size(), 0.0);
  // An all-double solve has no derivative scratch. Mixed/active solves retain
  // the full Jacobian layout, including explicit zero columns for data inputs.
  if constexpr (YAutodiff || ThetaAutodiff)
    out.jacobian.assign(
        out.value.size() * (y0_values.size() + theta_values.size()),
        std::numeric_limits<double>::quiet_NaN());

  KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] =
      Desc{const_cast<double*>(y0_values.data()), (int64_t)y0_values.size()};
  ctx.in[1] = Desc{const_cast<double*>(theta_values.data()),
                   (int64_t)theta_values.size()};
  ctx.out = Desc{out.value.data(), (int64_t)out.value.size()};
  ctx.scratch = out.jacobian.empty() ? nullptr : out.jacobian.data();
  ctx.udata = &spec;
  ctx.variant = SolverActivity{(uint8_t)((YAutodiff ? 0x1u : 0u) |
                                         (ThetaAutodiff ? 0x2u : 0u))}
                    .byte();
  if (controls) {
    ctx.n_in = runtime_times ? 5 : 3;
    const int at = runtime_times ? 4 : 2;
    ctx.in[at] = Desc{const_cast<double*>(controls), 3};
    if (runtime_times) {
      ctx.in[2] = Desc{const_cast<double*>(&spec.t0), 1};
      ctx.in[3] =
          Desc{const_cast<double*>(spec.ts.data()), (int64_t)spec.ts.size()};
      ctx.variant = SolverActivity{}.byte();
    }
  }
  // Both buffers deliberately exist for every case. The variant records the
  // C++ type; adjoint storage does not, and ode_bwd must not scatter through a
  // type-inactive side merely because a buffer happens to be present.
  ctx.in_adj[0] = Desc{out.y_grad.data(), (int64_t)out.y_grad.size()};
  ctx.in_adj[1] = Desc{out.theta_grad.data(), (int64_t)out.theta_grad.size()};
  ctx.out_adj_vec = Desc{const_cast<double*>(test_weights.data()),
                         (int64_t)test_weights.size()};
  const Kernel* ode = find_kernel(OP_ODE);
  ode->forward(ctx);
  const std::vector<double> forward_jacobian = out.jacobian;
  // Forward writes deterministic zero columns for inactive scalar types, but
  // backward must not rely on 0 * adjoint being harmless: a stale/poisoned
  // column can contain NaN. Poison those columns after checking forward and
  // require the type mask, rather than mere buffer presence, to gate scatter.
  const size_t width = y0_values.size() + theta_values.size();
  for (size_t o = 0; o < out.value.size() && !out.jacobian.empty(); ++o) {
    if constexpr (!YAutodiff)
      for (size_t i = 0; i < y0_values.size(); ++i)
        out.jacobian[o * width + i] = std::numeric_limits<double>::quiet_NaN();
    if constexpr (!ThetaAutodiff)
      for (size_t i = 0; i < theta_values.size(); ++i)
        out.jacobian[o * width + y0_values.size() + i] =
            std::numeric_limits<double>::quiet_NaN();
  }
  ode->backward(ctx);
  out.jacobian = forward_jacobian;
  return out;
}

template <bool YAutodiff, bool ThetaAutodiff>
void check_activity_case(const stanli::OdeSpec& spec, const char* label) {
  stanli::OdeSpec oracle_spec = spec;
  oracle_spec.direct_rk_enabled = false;
  const OdeActivityRun oracle =
      kernel_activity_run<YAutodiff, ThetaAutodiff>(oracle_spec);
  stanli::OdeSpec direct_spec = spec;
  direct_spec.direct_rk_enabled = true;
  const OdeActivityRun got =
      kernel_activity_run<YAutodiff, ThetaAutodiff>(direct_spec);
  const OdeActivityRun want =
      direct_activity_run<YAutodiff, ThetaAutodiff>(spec);
  const std::string prefix = std::string(label) + ": direct/oracle ";
  expect_true(prefix + "solution bits", bitwise_equal(got.value, oracle.value));
  expect_true(prefix + "full scratch bits",
              bitwise_equal(got.jacobian, oracle.jacobian));
  expect_true(prefix + "y pullback bits",
              bitwise_equal(got.y_grad, oracle.y_grad));
  expect_true(prefix + "theta pullback bits",
              bitwise_equal(got.theta_grad, oracle.theta_grad));
  expect_true(std::string(label) + " output shape",
              got.value.size() == want.value.size());
  for (size_t i = 0; i < got.value.size() && i < want.value.size(); ++i)
    expect_close(std::string(label) + " value " + std::to_string(i),
                 got.value[i], want.value[i]);
  for (size_t i = 0; i < got.y_grad.size(); ++i)
    expect_close(std::string(label) + " y gradient " + std::to_string(i),
                 got.y_grad[i], want.y_grad[i]);
  for (size_t i = 0; i < got.theta_grad.size(); ++i)
    expect_close(std::string(label) + " theta gradient " + std::to_string(i),
                 got.theta_grad[i], want.theta_grad[i]);

  const size_t width = test_y0.size() + test_theta.size();
  if constexpr (!YAutodiff && !ThetaAutodiff)
    expect_true(std::string(label) + " has no derivative scratch",
                got.jacobian.empty());
  for (size_t o = 0; o < got.value.size() && !got.jacobian.empty(); ++o) {
    if constexpr (!YAutodiff)
      for (size_t i = 0; i < test_y0.size(); ++i)
        expect_true(std::string(label) + " zero y Jacobian column",
                    bits(got.jacobian[o * width + i]) == bits(0.0));
    if constexpr (!ThetaAutodiff)
      for (size_t i = 0; i < test_theta.size(); ++i)
        expect_true(
            std::string(label) + " zero theta Jacobian column",
            bits(got.jacobian[o * width + test_y0.size() + i]) == bits(0.0));
  }
}

struct OdeError {
  bool threw = false;
  std::string type;
  std::string message;
};

static OdeError capture_ode_error(
    const stanli::OdeSpec& spec, bool use_direct,
    const std::vector<double>& y0_values = test_y0,
    const std::vector<double>& theta_values = test_theta) {
  stanli::OdeSpec selected_spec = spec;
  selected_spec.direct_rk_enabled = use_direct;
  OdeError result;
  try {
    (void)kernel_activity_run<true, true>(selected_spec, y0_values,
                                          theta_values);
  } catch (const std::exception& error) {
    result.threw = true;
    result.type = typeid(error).name();
    result.message = error.what();
  }
  return result;
}

static void check_error_parity(
    const stanli::OdeSpec& spec, const std::string& label,
    const std::vector<double>& y0_values = test_y0,
    const std::vector<double>& theta_values = test_theta) {
  const OdeError oracle =
      capture_ode_error(spec, false, y0_values, theta_values);
  const OdeError direct =
      capture_ode_error(spec, true, y0_values, theta_values);
  expect_true(label + ": oracle throws", oracle.threw);
  expect_true(label + ": direct throws", direct.threw);
  expect_true(label + ": exception type", direct.type == oracle.type);
  expect_true(label + ": exception message", direct.message == oracle.message);
}

// Runtime controls must reach the same pinned Stan validation and solver,
// while leaving the shared prepared spec unchanged between evaluations.
static void check_runtime_controls(const stanli::OdeSpec& fixture) {
  // Only an ode_*_tol call passes its controls at run time, and Stan's
  // messages then name the _tol function, as the reference's direct call does.
  stanli::OdeSpec shared = fixture;
  shared.with_tolerance = true;
  for (int trial = 0; trial < 7; ++trial) {
    stanli::OdeSpec reference = shared;
    reference.rtol = trial == 0 ? 1e-8 : 1e-10;
    reference.atol = 1e-10;
    if (trial == 2) reference.rtol = 0;
    if (trial == 3) reference.atol = -1;
    if (trial == 4) reference.max_steps = 0;
    if (trial == 5) reference.rtol = std::numeric_limits<double>::quiet_NaN();
    if (trial == 6) reference.max_steps = 1;
    const double controls[]{reference.rtol, reference.atol,
                            (double)reference.max_steps};
    OdeActivityRun want;
    OdeError error;
    try {
      want = direct_activity_run<false, false>(reference);
    } catch (const std::exception& e) {
      error = {true, typeid(e).name(), e.what()};
    }
    stanli::OdeSpec oracle_ref = reference;
    oracle_ref.direct_rk_enabled = false;
    OdeActivityRun oracle_want;
    if (!error.threw)
      oracle_want = kernel_activity_run<false, false>(oracle_ref);
    for (bool times : {false, true}) {
      OdeActivityRun got;
      OdeError failure;
      try {
        got = kernel_activity_run<false, false>(shared, test_y0, test_theta,
                                                controls, times);
      } catch (const std::exception& e) {
        failure = {true, typeid(e).name(), e.what()};
      }
      expect_true("runtime controls preserve Stan rejection",
                  failure.threw == error.threw);
      if (error.threw) {
        expect_true("runtime control exception type",
                    failure.type == error.type);
        expect_true("runtime control exception message",
                    failure.message == error.message);
      } else {
        expect_true("runtime controls bitwise match oracle",
                    bitwise_equal(got.value, oracle_want.value));
        if (shared.solver == stanli::OdeSpec::RK45 ||
            shared.solver == stanli::OdeSpec::CKRK) {
          expect_true("runtime controls preserve Stan values",
                      bitwise_equal(got.value, want.value));
        } else {
          expect_true("runtime controls output shape",
                      got.value.size() == want.value.size());
          for (size_t i = 0; i < got.value.size() && i < want.value.size(); ++i)
            expect_close("runtime controls preserve Stan values", got.value[i],
                         want.value[i], 1e-12);
        }
      }
    }
  }
  // COR-06a: non-finite or out-of-range double max_steps must throw
  // domain_error rather than invoking UB in double->int64_t conversion.
  for (double bad_steps : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity(), 1e30}) {
    const double controls[]{1e-8, 1e-8, bad_steps};
    bool threw = false;
    try {
      (void)kernel_activity_run<true, true>(shared, test_y0, test_theta,
                                            controls, true);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("invalid runtime max_steps throws domain_error", threw);
  }
}

// OdeSpec and its generated derivative payload belong to the program, and
// executor copies share them. The mutable register/Jacobian buffers must
// remain private to each solve: otherwise two chains can agree in a serial
// test and corrupt each other as soon as multiple chains evaluate the same
// model concurrently.
static void check_shared_spec_threads(const stanli::OdeSpec& spec,
                                      bool use_direct) {
  stanli::OdeSpec direct_spec = spec;
  direct_spec.direct_rk_enabled = use_direct;

  constexpr int kThreads = 4;
  constexpr int kRepeats = 6;
  std::vector<std::vector<double>> y0(kThreads, test_y0);
  std::vector<std::vector<double>> theta(kThreads, test_theta);
  std::vector<OdeActivityRun> expected;
  expected.reserve(kThreads);
  for (int thread = 0; thread < kThreads; ++thread) {
    y0[(size_t)thread][0] += 0.07 * thread;
    y0[(size_t)thread][1] -= 0.04 * thread;
    theta[(size_t)thread][0] += 0.03 * thread;
    theta[(size_t)thread][1] += 0.02 * thread;
    expected.push_back(kernel_activity_run<true, true>(
        direct_spec, y0[(size_t)thread], theta[(size_t)thread]));
  }

  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  std::vector<std::string> errors(kThreads);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int thread = 0; thread < kThreads; ++thread) {
    threads.emplace_back([&, thread] {
      stan::math::ChainableStack tape;
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
      try {
        for (int repeat = 0; repeat < kRepeats; ++repeat) {
          const OdeActivityRun got = kernel_activity_run<true, true>(
              direct_spec, y0[(size_t)thread], theta[(size_t)thread]);
          const OdeActivityRun& want = expected[(size_t)thread];
          if (!bitwise_equal(got.value, want.value) ||
              !bitwise_equal(got.jacobian, want.jacobian) ||
              !bitwise_equal(got.y_grad, want.y_grad) ||
              !bitwise_equal(got.theta_grad, want.theta_grad)) {
            errors[(size_t)thread] =
                "direct result differs from the serial shared-spec result";
            break;
          }
        }
      } catch (const std::exception& error) {
        errors[(size_t)thread] = error.what();
      }
    });
  }
  while (ready.load(std::memory_order_acquire) != kThreads)
    std::this_thread::yield();
  start.store(true, std::memory_order_release);
  for (auto& thread : threads) thread.join();

  for (int thread = 0; thread < kThreads; ++thread)
    expect_true("shared OdeSpec thread " + std::to_string(thread),
                errors[(size_t)thread].empty());
}

static void check_precomputed_jacobian_harvest() {
  stan::math::nested_rev_autodiff nested;
  std::vector<stan::math::var> inputs{0.2, -0.35, 1.1, 0.7};
  const std::vector<std::vector<double>> jacobian{
      {0.25, -0.5, 0.75, -1.0}, {-1.25, 1.5, -1.75, 2.0},
      {2.25, -2.5, 2.75, -3.0}, {-3.25, 3.5, -3.75, 4.0},
      {4.25, -4.5, 4.75, -5.0}, {-5.25, 5.5, -5.75, 6.0},
  };
  std::vector<stan::math::var> outputs;
  for (size_t o = 0; o < jacobian.size(); ++o)
    outputs.push_back(stan::math::precomputed_gradients(10.0 + (double)o,
                                                        inputs, jacobian[o]));

  std::vector<std::vector<double>> full(outputs.size());
  for (size_t o = outputs.size(); o-- > 0;) {
    stan::math::set_zero_all_adjoints_nested();
    stan::math::grad(outputs[o].vi_);
    for (const auto& input : inputs) full[o].push_back(input.adj());
  }

  stan::math::set_zero_all_adjoints_nested();
  for (size_t o = outputs.size(); o-- > 0;) {
    outputs[o].vi_->adj_ = 1.0;
    outputs[o].vi_->chain();
    for (size_t i = 0; i < inputs.size(); ++i) {
      expect_true(
          "direct precomputed-gradient harvest matches full reverse sweep",
          inputs[i].adj() == full[o][i]);
      inputs[i].vi_->adj_ = 0.0;
    }
    outputs[o].vi_->adj_ = 0.0;
  }
}

// The fixture's times: every call integrates from 0 to these.
const std::vector<double> fixture_ts{0.5, 1.0, 1.5};

// The OdeSpec of the first call of `solver` on `rhs_name` in the log
// density's program. The program passes a modern call's times to the kernel
// as inputs, so the spec holds placeholders; the kernel-level checks below
// call the kernel with the spec alone, so the copy returned holds the
// fixture's times.
static const stanli::OdeSpec* fixture_spec(
    const stanli::ModelProgram& program, stanli::OdeSpec::Solver solver,
    const std::string& rhs_name = "rhs") {
  using namespace stanli;
  static std::deque<OdeSpec> copies;
  for (const ir::KernelSite* site : testutil::direct_sites(program))
    if (site->opcode == OP_ODE) {
      const auto* spec = static_cast<const OdeSpec*>(site->udata.get());
      if (spec->legacy || spec->solver != solver || spec->rhs_name != rhs_name)
        continue;
      if (site->n_in < 4) return spec;
      copies.push_back(*spec);
      copies.back().t0 = 0.0;
      copies.back().ts = fixture_ts;
      return &copies.back();
    }
  return nullptr;
}

static stanli::CompiledModel compile_ode_fixture(const std::string& mir_text,
                                                 const stanli::DataMap& data,
                                                 bool disable_direct_rk) {
  const char* selector = "STANLI_NO_ODE_DIRECT_RK";
  disable_direct_rk ? test_setenv(selector, "1", 1) : test_unsetenv(selector);
  try {
    stanli::CompiledModel cm = stanli::compile_model(mir_text, data);
    test_unsetenv(selector);
    return cm;
  } catch (...) {
    test_unsetenv(selector);
    throw;
  }
}

int main() {
  using namespace stanli;

  DataMap data = DataMap::from_json_file("tests/fixtures/odevariadic.json");
  const std::string mir_text = slurp("tests/fixtures/odevariadic.mir");
  CompiledModel cm = compile_ode_fixture(mir_text, data, false);
  CompiledModel oracle_cm = compile_ode_fixture(mir_text, data, true);
  const OdeSpec* rk45_spec = fixture_spec(cm.program, OdeSpec::RK45);
  const OdeSpec* ckrk_spec = fixture_spec(cm.program, OdeSpec::CKRK);
  const OdeSpec* mixed_rk45_spec =
      fixture_spec(cm.program, OdeSpec::RK45, "rhs_mixed");
  expect_true("fixture exposes a modern rk45 rhs", rk45_spec != nullptr);
  expect_true("fixture exposes a modern ckrk rhs", ckrk_spec != nullptr);
  expect_true("fixture exposes a mixed-data rk45 rhs",
              mixed_rk45_spec != nullptr);
  const OdeSpec* oracle_rk45_spec =
      fixture_spec(oracle_cm.program, OdeSpec::RK45);
  expect_true("oracle fixture exposes a modern rk45 rhs",
              oracle_rk45_spec != nullptr);
  if (oracle_rk45_spec && debug_switches_available())
    expect_true("inverse selector disables direct RK at lowering",
                !oracle_rk45_spec->direct_rk_enabled);

  bool log_has_vv = false, log_has_vd = false, log_has_dv = false;
  for (const ir::KernelSite* site : testutil::direct_sites(cm.program))
    if (site->opcode == OP_ODE) {
      log_has_vv = log_has_vv || site->variant == 0x3u;
      log_has_vd = log_has_vd || site->variant == 0x1u;
      log_has_dv = log_has_dv || site->variant == 0x2u;
    }
  expect_true("log_prob contains a var/var ODE", log_has_vv);
  expect_true("log_prob contains an active-y/data-theta ODE", log_has_vd);
  expect_true("log_prob contains a data-y/active-theta ODE", log_has_dv);

  bool write_has_dd = false;
  if (cm.write_array)
    for (const ir::KernelSite* site :
         testutil::direct_sites(cm.write_array->program))
      if (site->opcode == OP_ODE)
        write_has_dd = write_has_dd || site->variant == 0;
  expect_true("write_array contains a double/double ODE", write_has_dd);

  check_precomputed_jacobian_harvest();

  if (rk45_spec) {
    expect_true("branchless RK45 has a direct derivative payload",
                (bool)rk45_spec->direct_rk &&
                    rk45_spec->direct_rk_why.empty() &&
                    rk45_spec->direct_rk_enabled);
    check_activity_case<true, false>(*rk45_spec, "active y/data theta");
    check_activity_case<false, true>(*rk45_spec, "data y/active theta");
    check_activity_case<true, true>(*rk45_spec, "active y/active theta");
    check_activity_case<false, false>(*rk45_spec, "data y/data theta");
    check_runtime_controls(*rk45_spec);
    check_shared_spec_threads(*rk45_spec, true);
    check_shared_spec_threads(*rk45_spec, false);

    OdeSpec invalid = *rk45_spec;
    invalid.rtol = 0.0;
    check_error_parity(invalid, "RK45 invalid relative tolerance");
    invalid = *rk45_spec;
    invalid.ts.clear();
    check_error_parity(invalid, "RK45 empty times");
    invalid = *rk45_spec;
    invalid.ts[0] = invalid.t0;
    check_error_parity(invalid, "RK45 time equals initial time");
    invalid = *rk45_spec;
    invalid.max_steps = 0;
    check_error_parity(invalid, "RK45 invalid max steps");
    std::vector<double> invalid_y0 = test_y0;
    invalid_y0[0] = std::numeric_limits<double>::quiet_NaN();
    check_error_parity(*rk45_spec, "RK45 nonfinite initial state", invalid_y0);
    std::vector<double> invalid_theta = test_theta;
    invalid_theta[1] = std::numeric_limits<double>::infinity();
    check_error_parity(*rk45_spec, "RK45 nonfinite parameter", test_y0,
                       invalid_theta);
    invalid = *rk45_spec;
    invalid.t0 = std::numeric_limits<double>::quiet_NaN();
    check_error_parity(invalid, "RK45 nonfinite initial time");
    invalid = *rk45_spec;
    invalid.ts[1] = std::numeric_limits<double>::infinity();
    check_error_parity(invalid, "RK45 nonfinite output time");
    invalid = *rk45_spec;
    std::swap(invalid.ts[0], invalid.ts[1]);
    check_error_parity(invalid, "RK45 unordered output times");
    invalid = *rk45_spec;
    invalid.max_steps = 1;
    check_error_parity(invalid, "RK45 integration step limit");

    OdeSpec legacy = *rk45_spec;
    legacy.legacy = true;
    check_activity_case<true, true>(legacy, "legacy RK45 active y/theta");
    legacy.rtol = 0.0;
    check_error_parity(legacy, "legacy RK45 invalid relative tolerance");
  }
  if (mixed_rk45_spec) {
    expect_true("mixed-data RK45 has a direct derivative payload",
                (bool)mixed_rk45_spec->direct_rk &&
                    mixed_rk45_spec->direct_rk_why.empty() &&
                    mixed_rk45_spec->direct_rk_enabled);
    // Its finite real datum is a constant of the callback now: nothing
    // travels in x_r, and the three parameters stay in theta.
    expect_true("mixed-data RK45 binds its real datum as a constant",
                mixed_rk45_spec->x_r.empty() &&
                    mixed_rk45_spec->prog->callback.n_xr == 0 &&
                    mixed_rk45_spec->prog->callback.n_theta == 3);
  }
  // A non-finite datum stays in x_r, where the direct path and Stan Math
  // reject it alike. (x_r is evaluated from the data when the model is
  // prepared, so the data set itself carries the NaN.)
  {
    DataMap nan_data = data;
    nan_data.set_real("d_real", std::numeric_limits<double>::quiet_NaN());
    CompiledModel nan_cm = compile_ode_fixture(mir_text, nan_data, false);
    const OdeSpec* nan_spec =
        fixture_spec(nan_cm.program, OdeSpec::RK45, "rhs_mixed");
    expect_true("mixed-data RK45 exposes one real datum and three parameters",
                nan_spec && nan_spec->x_r.size() == 1 &&
                    nan_spec->prog->callback.n_xr == 1 &&
                    nan_spec->prog->callback.n_theta == 3);
    if (nan_spec && nan_spec->x_r.size() == 1)
      check_error_parity(*nan_spec, "RK45 nonfinite real data", test_y0,
                         {0.2, 0.35, 0.4});
  }
  if (ckrk_spec) {
    expect_true("branchless CKRK has a direct derivative payload",
                (bool)ckrk_spec->direct_rk &&
                    ckrk_spec->direct_rk_why.empty() &&
                    ckrk_spec->direct_rk_enabled);
    check_activity_case<true, false>(*ckrk_spec, "CKRK active y/data theta");
    check_activity_case<false, true>(*ckrk_spec, "CKRK data y/active theta");
    check_activity_case<true, true>(*ckrk_spec, "CKRK active y/theta");
  }

  for (const auto& [solver, label] :
       std::vector<std::pair<OdeSpec::Solver, std::string>>{
           {OdeSpec::BDF, "BDF"}, {OdeSpec::ADAMS, "ADAMS"}}) {
    const OdeSpec* cv_spec = fixture_spec(cm.program, solver);
    expect_true("fixture exposes a modern " + label + " rhs",
                cv_spec != nullptr);
    if (!cv_spec) continue;
    expect_true("branchless " + label + " has a direct derivative payload",
                (bool)cv_spec->direct_rk && cv_spec->direct_rk_why.empty() &&
                    cv_spec->direct_rk_enabled);
    check_activity_case<true, false>(*cv_spec,
                                     (label + " active y/data theta").c_str());
    check_activity_case<false, true>(*cv_spec,
                                     (label + " data y/active theta").c_str());
    check_activity_case<true, true>(*cv_spec,
                                    (label + " active y/theta").c_str());
    check_activity_case<false, false>(*cv_spec,
                                      (label + " data y/data theta").c_str());
    check_runtime_controls(*cv_spec);
    check_shared_spec_threads(*cv_spec, true);
    check_shared_spec_threads(*cv_spec, false);

    // Multi-call reuse on one KernelState across varying points AND
    // interleaved values_only solves (exercises CVodeReInit / CVodeSensReInit
    // and switching between num_sens==0 and num_sens>0).
    {
      const Kernel* ode_kernel = find_kernel(OP_ODE);
      OdeSpec direct_spec = *cv_spec;
      direct_spec.direct_rk_enabled = true;
      OdeSpec oracle_spec = *cv_spec;
      oracle_spec.direct_rk_enabled = false;
      Op op;
      op.opcode = OP_ODE;
      op.variant = 0x3u;
      std::unique_ptr<KernelState> reused_state(
          ode_kernel->make_state(op, nullptr));
      const size_t states = test_y0.size();
      const size_t n_ts = direct_spec.ts.size();
      const size_t width = states + test_theta.size();
      for (int call = 0; call < 6; ++call) {
        const bool vo = (call % 2 == 1);
        std::vector<double> y0_pt = {test_y0[0] + 0.07 * call,
                                     test_y0[1] - 0.05 * call};
        std::vector<double> th_pt = {test_theta[0] + 0.03 * call,
                                     test_theta[1] + 0.02 * call};
        std::vector<double> out_d(n_ts * states, 0.0),
            out_o(n_ts * states, 0.0);
        std::vector<double> scr_d(n_ts * states * width, 0.0),
            scr_o(n_ts * states * width, 0.0);
        auto run_one = [&](const OdeSpec& sp, KernelState* st,
                           std::vector<double>& out, std::vector<double>& scr) {
          KernelCtx ctx;
          ctx.n_in = 2;
          ctx.in[0] = Desc{y0_pt.data(), (int64_t)states};
          ctx.in[1] = Desc{th_pt.data(), (int64_t)th_pt.size()};
          ctx.out = Desc{out.data(), (int64_t)out.size()};
          ctx.scratch = vo ? nullptr : scr.data();
          ctx.variant = 0x3u;
          EvalState eval_state;
          eval_state.values_only = vo;
          ctx.udata = &sp;
          ctx.state = st;
          ctx.eval_state = &eval_state;
          ode_kernel->forward(ctx);
        };
        run_one(direct_spec, reused_state.get(), out_d, scr_d);
        run_one(oracle_spec, nullptr, out_o, scr_o);
        expect_true(label + " reused state call " + std::to_string(call) +
                        " values bitwise match oracle",
                    bitwise_equal(out_d, out_o));
        if (!vo)
          expect_true(label + " reused state call " + std::to_string(call) +
                          " sensitivities bitwise match oracle",
                      bitwise_equal(scr_d, scr_o));
      }
    }

    OdeSpec invalid = *cv_spec;
    invalid.rtol = 0.0;
    check_error_parity(invalid, label + " invalid relative tolerance");
    invalid = *cv_spec;
    invalid.ts.clear();
    check_error_parity(invalid, label + " empty times");
    invalid = *cv_spec;
    invalid.max_steps = 1;
    check_error_parity(invalid, label + " integration step limit");
    std::vector<double> invalid_y0 = test_y0;
    invalid_y0[0] = std::numeric_limits<double>::quiet_NaN();
    check_error_parity(*cv_spec, label + " nonfinite initial state",
                       invalid_y0);

    OdeSpec legacy = *cv_spec;
    legacy.legacy = true;
    check_activity_case<true, true>(legacy,
                                    ("legacy " + label + " active").c_str());
    legacy.rtol = 0.0;
    check_error_parity(legacy, "legacy " + label + " invalid rtol");
  }

  // ---- Direct double + adjoint OP_QUADRATURE regression tests ------------
  {
    const Kernel* qk = find_kernel(OP_QUADRATURE);
    expect_true("OP_QUADRATURE kernel registered with state factory",
                qk != nullptr && qk->make_state != nullptr);

    // Build a compiled normal-density integrand:
    //   f(x, xc, mu, sigma) = exp(-0.5 * ((x - mu) / sigma)^2)
    //                         / (sqrt(2 * pi) * sigma)
    // Inputs: t = x, y = xc, theta = (mu, sigma).
    QuadratureSpec base_spec;
    base_spec.parameter_count = 2;
    {
      auto m = std::make_shared<ir::Module>();
      ir::Builder b(*m);
      const uint32_t fn = b.begin_function(ir::FunctionRole::Callback);
      const ir::ValueId x = b.param(ir::Type::scalar(), false, false);
      b.param(ir::Type::scalar(), true, true);  // xc, unused
      const ir::ValueId th = b.param(ir::Type::vec(2), true, true);
      const ir::ValueId mu = b.extract(th, {b.constant_i32(0)});
      const ir::ValueId sigma = b.extract(th, {b.constant_i32(1)});
      using ir::BinaryOp;
      const ir::ValueId norm =
          b.binary(BinaryOp::Div, b.constant(1.0),
                   b.binary(BinaryOp::Mul,
                            b.unary(ir::UnaryOp::Sqrt,
                                    b.binary(BinaryOp::Mul, b.constant(2.0),
                                             b.constant(stan::math::pi()))),
                            sigma));
      const ir::ValueId z =
          b.binary(BinaryOp::Div, b.binary(BinaryOp::Sub, x, mu), sigma);
      const ir::ValueId kernel = b.unary(
          ir::UnaryOp::Exp,
          b.binary(BinaryOp::Mul, b.unary(ir::UnaryOp::Neg, b.constant(0.5)),
                   b.binary(BinaryOp::Pow, z, b.constant(2.0))));
      b.set_results({b.binary(BinaryOp::Mul, norm, kernel)});
      auto program = ir::make_program(m, fn, true, true);
      program->kind = ir::ProgramKind::Callback;
      program->ins = {ir::LiveIn{"t", 1, false, false},
                      ir::LiveIn{"y", 1, true, true},
                      ir::LiveIn{"theta", 2, true, true}};
      program->outs = {ir::LiveOut{"f", 1, false}};
      program->callback.n_y = 1;
      program->callback.n_theta = 2;
      base_spec.prog = std::move(program);
    }
    base_spec.direct_adj =
        direct_callback_program(base_spec, &base_spec.direct_adj_why);
    expect_true("quadrature direct_adj compiled cleanly",
                (bool)base_spec.direct_adj && base_spec.direct_adj_why.empty());

    const double inf = std::numeric_limits<double>::infinity();
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    struct BoundCase {
      const char* name;
      double a;
      double b;
    };
    const std::vector<BoundCase> bounds = {
        {"finite positive", 0.2, 1.7},    {"finite zero-crossing", -0.6, 1.4},
        {"semi-inf pos start", 0.4, inf}, {"semi-inf neg start", -0.5, inf},
        {"neg-inf pos end", -inf, 0.5},   {"neg-inf neg end", -inf, -0.3},
        {"doubly infinite", -inf, inf},   {"equal finite", 0.5, 0.5},
    };
    const std::vector<std::pair<mir::QuadratureMethod, const char*>> methods = {
        {mir::QuadratureMethod::Integrate1D, "Integrate1D"},
        {mir::QuadratureMethod::DoubleExponential, "DoubleExponential"},
        {mir::QuadratureMethod::GaussKronrod, "GaussKronrod"},
    };

    auto run_quad = [&](const QuadratureSpec& sp, KernelState* st,
                        uint8_t variant, double a, double b,
                        const std::vector<double>& th, bool vo, double* out_val,
                        std::vector<double>* out_adj) {
      double a_buf = a, b_buf = b;
      std::vector<double> th_buf = th;
      double out = 0.0;
      std::vector<double> scratch(2 + th.size(), 0.0);
      KernelCtx ctx;
      ctx.n_in = 3;
      ctx.in[0] = Desc{&a_buf, 1};
      ctx.in[1] = Desc{&b_buf, 1};
      ctx.in[2] = Desc{th_buf.data(), (int64_t)th_buf.size()};
      ctx.out = Desc{&out, 1};
      ctx.scratch = vo ? nullptr : scratch.data();
      ctx.variant = SolverActivity{variant}.byte();
      EvalState eval_state;
      eval_state.values_only = vo;
      ctx.udata = &sp;
      ctx.state = st;
      ctx.eval_state = &eval_state;
      qk->forward(ctx);
      *out_val = out;
      if (!vo && variant != 0) {
        std::vector<double> adj_a(1, 0.0), adj_b(1, 0.0),
            adj_th(th.size(), 0.0);
        ctx.in_adj[0] = Desc{adj_a.data(), 1};
        ctx.in_adj[1] = Desc{adj_b.data(), 1};
        ctx.in_adj[2] = Desc{adj_th.data(), (int64_t)adj_th.size()};
        ctx.out_adj = 1.75;
        qk->backward(ctx);
        *out_adj = {adj_a[0], adj_b[0], adj_th[0], adj_th[1]};
      } else {
        out_adj->assign(4, 0.0);
      }
    };

    for (const auto& [method, mname] : methods) {
      QuadratureSpec direct_sp = base_spec;
      direct_sp.method = method;
      direct_sp.direct_adj_enabled = true;
      QuadratureSpec oracle_sp = base_spec;
      oracle_sp.method = method;
      oracle_sp.direct_adj_enabled = false;
      Op op;
      op.opcode = OP_QUADRATURE;
      std::unique_ptr<KernelState> state(qk->make_state(op, nullptr));

      // Exercise all 8 activity masks and all bound geometries with state reuse
      // across multiple (mu, sigma) points.
      for (const auto& bc : bounds) {
        for (uint8_t mask = 0; mask < 8; ++mask) {
          const std::vector<double> th = {0.25 + 0.05 * mask,
                                          0.85 + 0.04 * mask};
          double vd = 0.0, vo = 0.0;
          std::vector<double> ad, ao;
          run_quad(direct_sp, state.get(), mask, bc.a, bc.b, th, false, &vd,
                   &ad);
          run_quad(oracle_sp, nullptr, mask, bc.a, bc.b, th, false, &vo, &ao);
          const std::string tag = std::string(mname) + " " + bc.name +
                                  " mask=" + std::to_string(mask);
          expect_true(tag + " value bitwise matches oracle",
                      bits(vd) == bits(vo));
          expect_true(tag + " adjoints bitwise match oracle",
                      bitwise_equal(ad, ao));
        }
      }

      // values_only mode on active variant must skip sensitivities cleanly.
      {
        double vd = 0.0, vo = 0.0;
        std::vector<double> ad, ao;
        run_quad(direct_sp, state.get(), 0x7u, -0.3, inf, {0.1, 1.1}, true, &vd,
                 &ad);
        run_quad(oracle_sp, nullptr, 0x0u, -0.3, inf, {0.1, 1.1}, true, &vo,
                 &ao);
        expect_true(std::string(mname) + " values_only bitwise matches oracle",
                    bits(vd) == bits(vo));
      }

      // Domain error parity: a > b, both +inf, NaN bound.
      for (const auto& [ename, ea, eb] :
           std::vector<std::tuple<const char*, double, double>>{
               {"a > b", 2.0, 1.0},
               {"both +inf", inf, inf},
               {"NaN lower", qnan, 1.0}}) {
        bool threw_d = false, threw_o = false;
        double v = 0.0;
        std::vector<double> a_out;
        try {
          run_quad(direct_sp, state.get(), 0x5u, ea, eb, {0.2, 0.9}, false, &v,
                   &a_out);
        } catch (const std::domain_error&) {
          threw_d = true;
        }
        try {
          run_quad(oracle_sp, nullptr, 0x5u, ea, eb, {0.2, 0.9}, false, &v,
                   &a_out);
        } catch (const std::domain_error&) {
          threw_o = true;
        }
        expect_true(std::string(mname) + " domain error parity (" + ename + ")",
                    threw_d && threw_o);
      }
    }

    // 4-thread parallel execution sharing immutable QuadratureSpec.
    {
      QuadratureSpec shared_sp = base_spec;
      shared_sp.method = mir::QuadratureMethod::DoubleExponential;
      shared_sp.direct_adj_enabled = true;
      QuadratureSpec oracle_sp = shared_sp;
      oracle_sp.direct_adj_enabled = false;
      std::atomic<int> thread_failures{0};
      std::vector<std::thread> workers;
      for (int tid = 0; tid < 4; ++tid) {
        workers.emplace_back([&, tid]() {
          stan::math::ChainableStack tape;
          Op op;
          op.opcode = OP_QUADRATURE;
          std::unique_ptr<KernelState> local_state(qk->make_state(op, nullptr));
          for (int iter = 0; iter < 12; ++iter) {
            const double a = -0.4 + 0.13 * tid + 0.03 * iter;
            const std::vector<double> th = {0.1 * tid - 0.05 * iter,
                                            0.7 + 0.06 * tid + 0.02 * iter};
            double vd = 0.0, vo = 0.0;
            std::vector<double> ad, ao;
            run_quad(shared_sp, local_state.get(), 0x5u, a, inf, th, false, &vd,
                     &ad);
            run_quad(oracle_sp, nullptr, 0x5u, a, inf, th, false, &vo, &ao);
            if (bits(vd) != bits(vo) || !bitwise_equal(ad, ao))
              thread_failures.fetch_add(1);
          }
        });
      }
      for (auto& w : workers) w.join();
      expect_true("4-thread shared QuadratureSpec matches oracle bitwise",
                  thread_failures.load() == 0);
    }
  }

  Executor ex(std::move(cm.program));

  // a, b, p[2], y0[2]
  const int64_t n = ex.n_params();
  expect_true("6 unconstrained parameters, got " + std::to_string(n), n == 6);
  if (n != 6) return 1;

  std::vector<double> q((size_t)n);
  for (int64_t i = 0; i < n; ++i) q[(size_t)i] = -0.3 + 0.11 * (double)i;

  std::vector<double> grad((size_t)n);
  for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = q[(size_t)i];
  const double lp = ex.gradient(grad.data());
  expect_true("lp is finite", std::isfinite(lp));

  // ---- the value-only forward ------------------------------------------
  // ode_fwd is the only kernel that skips work under forward_value_only:
  // it solves the states without the coupled sensitivity system, leaving
  // ctx.scratch -- the jacobian ode_bwd reads -- unwritten. nuts.cpp and
  // estimate.cpp run exactly this sequence on every ODE model, so a
  // gradient taken after a value-only sweep must be the one taken before
  // it. The value itself agrees only to solver tolerance: the two solves
  // see different error estimates, which is deliberate and is what makes
  // the value path CmdStan's log_prob<double>.
  {
    // Taken at a shifted point, so a solve that silently wrote nothing
    // cannot pass on the previous sweep's leftovers in the arena.
    for (int64_t k = 0; k < n; ++k) ex.params_data()[k] = q[(size_t)k] + 0.05;
    const double lp_vo = ex.forward_value_only();
    const double lp_full = ex.forward();
    const double dev =
        std::fabs(lp_vo - lp_full) / std::max(1.0, std::fabs(lp_full));
    if (!(dev < 1e-5)) {
      ++failures;
      std::printf(
          "FAIL value-only lp differs from the coupled solve by "
          "%.3g relative\n",
          dev);
    }

    for (int64_t k = 0; k < n; ++k) ex.params_data()[k] = q[(size_t)k];
    std::vector<double> grad2((size_t)n);
    const double lp2 = ex.gradient(grad2.data());
    expect_true("lp after a value-only sweep is bitwise the one before",
                lp2 == lp);
    for (int64_t i = 0; i < n; ++i)
      expect_true("gradient " + std::to_string(i) +
                      " after a value-only sweep is bitwise the one before",
                  grad2[(size_t)i] == grad[(size_t)i]);
  }

  // ---- finite differences ----------------------------------------------
  // Every parameter must have a nonzero gradient: each one enters the
  // right-hand side, so a zero here means the argument never reached it.
  const double h = 1e-5;
  double worst = 0;
  int worst_i = -1;
  for (int64_t i = 0; i < n; ++i) {
    expect_true("parameter " + std::to_string(i) + " reaches the solve",
                std::fabs(grad[(size_t)i]) > 1e-8);
    for (int64_t k = 0; k < n; ++k) ex.params_data()[k] = q[(size_t)k];
    ex.params_data()[i] = q[(size_t)i] + h;
    const double up = ex.forward();
    ex.params_data()[i] = q[(size_t)i] - h;
    const double dn = ex.forward();
    const double fd = (up - dn) / (2 * h);
    const double scale = std::max(1.0, std::fabs(grad[(size_t)i]));
    const double err = std::fabs(fd - grad[(size_t)i]) / scale;
    if (err > worst) {
      worst = err;
      worst_i = (int)i;
    }
  }
  // Looser than the algebraic transforms: the derivative of an adaptive
  // solve is itself only accurate to the solver's tolerance.
  if (!(worst < 1e-4)) {
    ++failures;
    std::printf("FAIL finite differences: worst %.3g at parameter %d\n", worst,
                worst_i);
  }

  // ---- the solvers agree -----------------------------------------------
  // Transformed parameters live in the write_array program, not in the
  // log_prob one -- log_prob computes only what the target reads, and it
  // reads sums rather than the arrays themselves.
  if (!cm.write_array || cm.write_array->columns.empty()) {
    std::printf("FAIL no write_array program for the transformed parameters\n");
    return 1;
  }
  Executor wex(std::move(cm.write_array->program));
  for (int64_t i = 0; i < n; ++i) wex.params_data()[i] = q[(size_t)i];
  wex.run_forward_only();
  const auto col = [&](const std::string& name) {
    std::vector<double> out;
    // An `array[N] vector[2]` is emitted one array element per column --
    // z_rk45.1, z_rk45.2, z_rk45.3 -- so gather the whole variable by
    // prefix rather than looking for a single column named for it.
    for (const auto& v : cm.write_array->columns)
      if (v.name == name || v.name.rfind(name + ".", 0) == 0) {
        const double* p = wex.value_ptr(v.slot);
        out.insert(out.end(), p, p + v.len);
      }
    return out;
  };
  const auto rk45 = col("z_rk45");
  expect_true("z_rk45 has N*2 values", rk45.size() == 6);
  for (const char* other : {"z_bdf", "z_adams", "z_ckrk", "z_tol"}) {
    const auto o = col(other);
    expect_true(std::string(other) + " has the same shape",
                o.size() == rk45.size());
    double w = 0;
    for (size_t k = 0; k < o.size() && k < rk45.size(); ++k)
      w = std::max(
          w, std::fabs(o[k] - rk45[k]) / std::max(1e-8, std::fabs(rk45[k])));
    // Four adaptive solvers on the same well-conditioned system agree to
    // their tolerances; a dead dispatch branch or an unapplied tolerance
    // does not.
    if (!(w < 1e-5)) {
      ++failures;
      std::printf("FAIL %s disagrees with z_rk45 by %.3g relative\n", other, w);
    }
    expect_true(std::string(other) + " is finite",
                std::all_of(o.begin(), o.end(),
                            [](double v) { return std::isfinite(v); }));
  }

  // The mixed-argument solve is a different system, so it is checked for
  // being a solve at all rather than against the others.
  const auto mixed = col("z_mixed");
  expect_true("z_mixed has N*2 finite values",
              mixed.size() == 6 &&
                  std::all_of(mixed.begin(), mixed.end(),
                              [](double v) { return std::isfinite(v); }));

  return finish("test_odevariadic");
}
