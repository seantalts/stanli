// The adjoint ODE op's direct solve (ode_adjoint.cpp, DirectAdjoint) with a
// kernel state against the same op without one, which solves on its own
// memory: the same input adjoints, bit for bit, and the values of Stan
// Math's checkpointed forward solve (cvodes_integrator_adjoint_vari with var
// inputs) rather than of a separate value-only one; also when the site runs
// again with other inputs before its backward pass, and the same error. And
// a var call of a callback (callback_var_oracle.hpp): the adjoints that one
// grad() with every output's adjoint set leaves are one reverse sweep of the
// program seeded with those adjoints. test_novar_p3 checks the op against
// Stan Math's own solver.
#include "../runtime/kernels/solver_common.hpp"
#include "callback_var_oracle.hpp"
#include "env_helpers.hpp"
#include "expect.hpp"
#include "stanlir_census.hpp"

#include <stanli/callback_runner.hpp>
#include <stanli/compile.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/ode.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>

#include <stan/math.hpp>

#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace stanli;

bool same_bits_all(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

struct Inputs {
  std::vector<double> y0, t0, ts, theta;
};

struct Run {
  std::vector<double> value;
  std::vector<std::vector<double>> adj;
  std::string error;
};

struct Site {
  const ir::KernelSite* site = nullptr;
  const Kernel* kernel = nullptr;
  KernelShape shape;
};

KernelCtx context(const Site& s, Inputs& in, Run& r,
                  const std::vector<double>& weights) {
  KernelCtx ctx;
  ctx.n_in = 4;
  ctx.variant = s.site->variant;
  ctx.udata = s.site->udata.get();
  std::vector<double>* v[4] = {&in.y0, &in.t0, &in.ts, &in.theta};
  r.adj.assign(4, {});
  for (int k = 0; k < 4; ++k) {
    ctx.in[k] = Desc{v[k]->data(), (int64_t)v[k]->size()};
    r.adj[(size_t)k].assign(v[k]->size(), 0.25);
    ctx.in_adj[k] = Desc{r.adj[(size_t)k].data(), (int64_t)v[k]->size()};
  }
  r.value.assign(in.y0.size() * in.ts.size(), 0.0);
  ctx.out = Desc{r.value.data(), (int64_t)r.value.size()};
  ctx.out_adj_vec =
      Desc{const_cast<double*>(weights.data()), (int64_t)weights.size()};
  return ctx;
}

// Forward then backward of one call; `state` null solves on the call's own
// memory.
Run run(const Site& s, Inputs in, const std::vector<double>& weights,
        KernelState* state, const Inputs* between = nullptr) {
  Run r;
  try {
    KernelCtx ctx = context(s, in, r, weights);
    ctx.state = state;
    s.kernel->forward(ctx);
    if (between) {
      // The site runs again with other inputs before this call's backward.
      Inputs other = *between;
      Run scratch;
      KernelCtx again = context(s, other, scratch, weights);
      again.state = state;
      s.kernel->forward(again);
    }
    s.kernel->backward(ctx);
  } catch (const std::exception& e) {
    r.error = e.what();
  }
  return r;
}

// The right-hand side as the op hands it to stan-math.
struct Rhs {
  const OdeAdjointSpec* spec;
  CallbackRunner* runner = nullptr;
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
static_assert(std::is_trivially_destructible_v<Rhs>);

// stan-math's adjoint solve with var y0 and theta: its values.
std::vector<double> var_solution(const OdeAdjointSpec& spec, const Inputs& in) {
  CallbackRunner runner(spec.prog);
  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<stan::math::var, -1, 1> y0((Eigen::Index)in.y0.size());
  for (size_t i = 0; i < in.y0.size(); ++i) y0((Eigen::Index)i) = in.y0[i];
  std::vector<stan::math::var> theta(in.theta.begin(), in.theta.end());
  std::vector<stan::math::var> ts(in.ts.begin(), in.ts.end());
  stan::math::var t0 = in.t0[0];
  const auto sol = stan::math::ode_adjoint_tol_ctl(
      Rhs{&spec, &runner}, y0, t0, ts, spec.relative_tolerance_forward,
      Eigen::Map<const Eigen::VectorXd>(
          spec.absolute_tolerance_forward.data(),
          (Eigen::Index)spec.absolute_tolerance_forward.size()),
      spec.relative_tolerance_backward,
      Eigen::Map<const Eigen::VectorXd>(
          spec.absolute_tolerance_backward.data(),
          (Eigen::Index)spec.absolute_tolerance_backward.size()),
      spec.relative_tolerance_quadrature, spec.absolute_tolerance_quadrature,
      spec.max_num_steps, spec.num_steps_between_checkpoints,
      spec.interpolation_polynomial, spec.solver_forward, spec.solver_backward,
      nullptr, theta, spec.x_r, spec.x_i);
  std::vector<double> out;
  for (const auto& state : sol)
    for (Eigen::Index k = 0; k < state.size(); ++k)
      out.push_back(state(k).val());
  return out;
}

void check_direct(const Site& s) {
  const OdeAdjointSpec& spec =
      *static_cast<const OdeAdjointSpec*>(s.site->udata.get());
  Inputs in{{0.9, -0.3}, {0.0}, {0.5, 1.0, 2.0, 3.5}, {}};
  in.theta.assign((size_t)s.site->in_len[3], 0.0);
  for (size_t i = 0; i < in.theta.size(); ++i) in.theta[i] = 1.1 - 0.7 * i;
  std::vector<double> weights(in.y0.size() * in.ts.size());
  for (size_t i = 0; i < weights.size(); ++i)
    weights[i] = 0.3 - 0.17 * (double)i;

  expect_true("the adjoint ODE kernel keeps a state", s.kernel->make_state);
  if (!s.kernel->make_state) return;
  std::unique_ptr<KernelState> state(s.kernel->make_state(s.shape));
  const Run want = run(s, in, weights, nullptr);
  expect_true("stan-math solve runs: " + want.error, want.error.empty());
  const Run got = run(s, in, weights, state.get());
  expect_true("direct solve runs: " + got.error, got.error.empty());
  // The values are those of the checkpointed forward solve that the
  // backward pass differentiates (stan-math with var inputs), not of a
  // separate value-only solve.
  const std::vector<double> checkpointed = var_solution(spec, in);
  expect_true("solution bits", same_bits_all(got.value, checkpointed));
  for (int k = 0; k < 4; ++k)
    expect_true("adjoint bits of input " + std::to_string(k),
                same_bits_all(got.adj[(size_t)k], want.adj[(size_t)k]));
  const auto expect_counts = [&](const std::string& what, int64_t created,
                                 int64_t reused) {
    const OdeAdjointMemoryCounts c = ode_adjoint_memory_counts(*state);
    expect_eq(what + ": created", (double)c.created, (double)created);
    expect_eq(what + ": reused", (double)c.reused, (double)reused);
  };
  expect_counts("first call creates CVODES' memory", 1, 0);
  // Again on the same state, and with another forward in between.
  const Run again = run(s, in, weights, state.get());
  expect_true("solution bits, state reused",
              same_bits_all(again.value, checkpointed));
  expect_counts("second call reuses CVODES' memory", 1, 1);
  Inputs other = in;
  other.y0 = {0.4, 0.6};
  other.theta[0] = 0.5;
  const Run interleaved = run(s, in, weights, state.get(), &other);
  for (int k = 0; k < 4; ++k)
    expect_true(
        "adjoint bits after another forward, input " + std::to_string(k),
        same_bits_all(interleaved.adj[(size_t)k], want.adj[(size_t)k]));
  // Its own forward, the one in between, and the backward pass's new
  // forward solve of its own inputs.
  expect_counts("an interleaved call reuses CVODES' memory", 1, 4);

  // An invalid call raises stan-math's error.
  Inputs bad = in;
  bad.ts = {0.5, 0.2, 2.0, 3.5};
  const Run bad_want = run(s, bad, weights, nullptr);
  const Run bad_got = run(s, bad, weights, state.get());
  expect_true("unsorted times throw", !bad_want.error.empty());
  expect_true("same error: " + bad_got.error, bad_got.error == bad_want.error);

  // The state keeps CVODES' memory from call to call. A call gives the bits
  // of the same call on a new state, whatever ran on the state before it:
  // solves of other inputs, an invalid call, a forward without its backward,
  // and CVODES failures in the forward and in the backward integration, after
  // which the state frees its memory and the next call creates it again.
  Inputs later = in;
  later.ts = {0.25, 1.5, 2.5, 4.0};
  later.theta[0] = 2.3;
  // y0[0]^2 overflows in the right-hand side, so the forward integration
  // fails at its first step.
  Inputs overflow = in;
  overflow.y0 = {1e200, 1.0};
  // NaN output adjoints make every error test of the backward integration
  // fail, after a forward integration that succeeds.
  const std::vector<double> nan_weights(
      weights.size(), std::numeric_limits<double>::quiet_NaN());
  struct Step {
    const Inputs* in;
    const std::vector<double>* weights;
    // Changes of the used state's counts over the call and the forward
    // without a backward after it.
    int64_t created, reused;
  };
  const std::vector<Step> history = {
      {&other, &weights, 1, 1}, {&bad, &weights, 0, 0},
      {&later, &weights, 0, 2}, {&overflow, &weights, 1, 1},
      {&in, &weights, 1, 1},    {&in, &nan_weights, 1, 1},
      {&other, &weights, 0, 2}, {&later, &weights, 0, 2},
  };
  std::unique_ptr<KernelState> used(s.kernel->make_state(s.shape));
  // A forward with no backward pass after it: its error, or its values.
  const auto forward_only = [&](const Inputs& x, KernelState* st) {
    Inputs y = x;
    Run r;
    KernelCtx ctx = context(s, y, r, weights);
    ctx.state = st;
    try {
      s.kernel->forward(ctx);
    } catch (const std::exception& e) {
      r.error = e.what();
    }
    return r;
  };
  for (size_t h = 0; h < history.size(); ++h) {
    const Step& step = history[h];
    const Inputs& x = *step.in;
    const std::string at = "call " + std::to_string(h) + " on a used state";
    std::unique_ptr<KernelState> fresh(s.kernel->make_state(s.shape));
    const Run want_h = run(s, x, *step.weights, fresh.get());
    const OdeAdjointMemoryCounts before = ode_adjoint_memory_counts(*used);
    const Run got_h = run(s, x, *step.weights, used.get());
    expect_true(at + ": same error: " + got_h.error,
                got_h.error == want_h.error);
    expect_true(at + ": solution bits",
                same_bits_all(got_h.value, want_h.value));
    for (int k = 0; k < 4; ++k)
      expect_true(at + ": adjoint bits of input " + std::to_string(k),
                  same_bits_all(got_h.adj[(size_t)k], want_h.adj[(size_t)k]));
    std::unique_ptr<KernelState> fresh_forward(s.kernel->make_state(s.shape));
    const Run want_f = forward_only(x, fresh_forward.get());
    const Run got_f = forward_only(x, used.get());
    expect_true(at + ": same forward-only error: " + got_f.error,
                got_f.error == want_f.error);
    expect_true(at + ": forward-only solution bits",
                same_bits_all(got_f.value, want_f.value));
    const OdeAdjointMemoryCounts after = ode_adjoint_memory_counts(*used);
    expect_eq(at + ": memory created", (double)(after.created - before.created),
              (double)step.created);
    expect_eq(at + ": memory reused", (double)(after.reused - before.reused),
              (double)step.reused);
  }
  // Which calls fail, so that the history above runs the cases it names.
  expect_true("an invalid call throws",
              !forward_only(bad, nullptr).error.empty());
  expect_true("an overflowing forward integration throws",
              !forward_only(overflow, nullptr).error.empty());
  expect_true("other inputs solve", forward_only(other, nullptr).error.empty());
  expect_true("later inputs solve", forward_only(later, nullptr).error.empty());
  (void)spec;
}

// A vector-Jacobian product through a var call of the callback is one
// reverse sweep seeded with the outputs' adjoints.
void check_vjp(const Site& s) {
  const OdeAdjointSpec& spec =
      *static_cast<const OdeAdjointSpec*>(s.site->udata.get());
  const ir::CallbackLayout& L = spec.prog->callback;
  const int64_t n_in = 1 + L.n_y + L.n_theta + L.n_xr;
  uint64_t state = 11;
  const auto uniform = [&] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(state >> 11) * 0x1.0p-53 * 4 - 2;
  };
  int differ = 0;
  for (int trial = 0; trial < 200; ++trial) {
    std::vector<double> y(L.n_y), th(L.n_theta), seed(L.n_y);
    for (double& v : y) v = uniform();
    for (double& v : th) v = uniform();
    for (double& v : seed) v = uniform();
    const double t = uniform();
    std::vector<double> want_grad(n_in);
    {
      CallbackRunner cb(spec.prog);
      std::vector<double> in(n_in, 0.0), out(L.n_y);
      in[0] = t;
      std::copy(y.begin(), y.end(), in.begin() + 1);
      std::copy(th.begin(), th.end(), in.begin() + 1 + L.n_y);
      for (int64_t i = 0; i < L.n_xr; ++i)
        in[(size_t)(1 + L.n_y + L.n_theta + i)] = spec.x_r[(size_t)i];
      cb.runner().callback_forward(in.data(), out.data());
      cb.runner().callback_backward(seed.data(), want_grad.data());
    }
    stan::math::nested_rev_autodiff nested;
    CallbackRunner cb(spec.prog);
    std::vector<stan::math::var> yv(y.begin(), y.end()),
        thv(th.begin(), th.end()), out(L.n_y);
    testing::run_callback_var<stan::math::var>(
        cb, t, yv.data(), static_cast<const double*>(nullptr), thv.data(),
        spec.x_r.data(), out.data());
    for (int64_t r = 0; r < L.n_y; ++r) out[(size_t)r].adj() = seed[(size_t)r];
    stan::math::grad();
    for (int64_t i = 0; i < L.n_y; ++i)
      differ +=
          !same_bits(yv[(size_t)i].adj(), 0.0 + want_grad[(size_t)(1 + i)]);
    for (int64_t i = 0; i < L.n_theta; ++i)
      differ += !same_bits(thv[(size_t)i].adj(),
                           0.0 + want_grad[(size_t)(1 + L.n_y + i)]);
  }
  expect_eq("vector-Jacobian product bits differ", differ, 0);
}

// Direct CVODES solvers (BDF and Adams) with data y0 and parameter
// array[0] real theta (YAutodiff == false, ThetaAutodiff == true, n_sens == 0)
// must skip CVodeSensInit/CVodeGetSens and match the analytic solution.
void check_cvodes_empty_theta() {
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/ode_empty_theta.mir"),
                    DataMap::from_json("{\"y0\": [2.0], \"ts\": [1.0]}"));
  Executor ex(std::move(cm.program));
  expect_eq("cvodes empty theta num_params", ex.n_params(), 0);
  const double want = 4.0 * std::exp(-0.5);
  const double lp_grad = ex.gradient(nullptr);
  const double lp_val = ex.forward_value_only();
  expect_true("cvodes empty theta gradient value",
              std::fabs(lp_grad - want) <= 1e-6);
  expect_true("cvodes empty theta value-only",
              std::fabs(lp_val - want) <= 1e-6);
}

// Adjoint callback caching must stay off when the callback has observable
// effects (e.g. print()), so native/JIT emits the exact same print count and
// results as the interpreter.
void check_print_effect_parity(const Site& s) {
  const OdeAdjointSpec& base_spec =
      *static_cast<const OdeAdjointSpec*>(s.site->udata.get());
  auto make_print_prog = [&](bool has_effect) {
    auto mod = std::make_shared<ir::Module>(*base_spec.prog->module);
    const uint32_t msg_id = static_cast<uint32_t>(mod->messages.size());
    mod->messages.push_back("rhs_tick");
    ir::Op print_op;
    print_op.kind = ir::OpKind::Print;
    print_op.aux = msg_id;
    print_op.flags = ir::kEffect;
    const ir::OpId oi = mod->add_op(print_op);
    if (base_spec.prog->plain_fn != ir::kNone) {
      auto& ops =
          mod->region(mod->functions[base_spec.prog->plain_fn].body).ops;
      ops.insert(ops.begin(), oi);
    }
    if (base_spec.prog->ad.fwd_fn != ir::kNone) {
      auto& ops =
          mod->region(mod->functions[base_spec.prog->ad.fwd_fn].body).ops;
      ops.insert(ops.begin(), oi);
    }
    auto prog = std::make_shared<ir::StanLirProgram>(*base_spec.prog);
    prog->module = std::move(mod);
    prog->has_effect = has_effect;
    prog->native_code.reset();
    return prog;
  };
  auto count_lines = [](const std::string& text) {
    size_t n = 0;
    for (char c : text)
      if (c == '\n') ++n;
    return n;
  };

  auto run_with_prog = [&](std::shared_ptr<ir::StanLirProgram> prog,
                           bool disable_jit, Run& out_run) {
    SavedEnv guard({"STANLI_DISABLE_JIT"});
    if (disable_jit)
      test_setenv("STANLI_DISABLE_JIT", "1");
    else
      test_unsetenv("STANLI_DISABLE_JIT");
    OdeAdjointSpec spec = base_spec;
    spec.prog = std::move(prog);
    ir::KernelSite fake_site = *s.site;
    fake_site.udata = std::make_shared<OdeAdjointSpec>(spec);
    Site ps{&fake_site, s.kernel, s.shape};
    Inputs in{{1.0, 0.25}, {0.0}, {0.25, 0.5, 0.8}, {0.4, 0.3}};
    std::vector<double> weights(in.y0.size() * in.ts.size(), 0.5);
    MessageQueue queue;
    std::unique_ptr<KernelState> state(ps.kernel->make_state(ps.shape));
    {
      ScopedThreadMessageQueue q_guard(&queue);
      out_run = run(ps, in, weights, state.get());
    }
    return queue.take();
  };

  Run native_run, interp_run, cached_run;
  const std::string native_prints = run_with_prog(
      make_print_prog(/*has_effect=*/true), /*disable_jit=*/false, native_run);
  const std::string interp_prints = run_with_prog(
      make_print_prog(/*has_effect=*/true), /*disable_jit=*/true, interp_run);
  const std::string cached_prints = run_with_prog(
      make_print_prog(/*has_effect=*/false), /*disable_jit=*/false, cached_run);

  expect_true("print effect native no error: " + native_run.error,
              native_run.error.empty());
  expect_true("print effect interp no error: " + interp_run.error,
              interp_run.error.empty());
  expect_true("print effect cached no error: " + cached_run.error,
              cached_run.error.empty());
  const size_t n_native = count_lines(native_prints);
  const size_t n_interp = count_lines(interp_prints);
  const size_t n_cached = count_lines(cached_prints);
  expect_true("print effect emits prints", n_interp > 0);
  expect_true("print effect disables cache", n_native > n_cached);
  expect_eq("print effect native vs interp count", (double)n_native,
            (double)n_interp);
  expect_true("print effect solution bits",
              same_bits_all(native_run.value, interp_run.value));
  for (int k = 0; k < 4; ++k)
    expect_true(
        "print effect adjoint bits of input " + std::to_string(k),
        same_bits_all(native_run.adj[(size_t)k], interp_run.adj[(size_t)k]));
}

// Differential regression tests for direct RK45/CKRK fast path (ode.cpp)
// against pinned Stan Math ERKStep across edge cases, augmented
// sensitivities, repeated cache reuse, and failure recovery.
void check_direct_rk_fast_edges() {
  auto model = compile_model(slurp("tests/fixtures/ode_active_times.mir"),
                             DataMap::from_json("{}"));
  const ir::KernelSite* ode_site = nullptr;
  for (const ir::KernelSite* site : testutil::direct_sites(model.program)) {
    if (site->opcode == OP_ODE && site->udata) {
      const auto* sp = static_cast<const OdeSpec*>(site->udata.get());
      if (sp->direct_rk_enabled && sp->solver == OdeSpec::RK45) {
        ode_site = site;
        break;
      }
    }
  }
  expect_true("ode_active_times has a direct RK45 site", ode_site != nullptr);
  if (!ode_site) return;

  const OdeSpec base_spec = *static_cast<const OdeSpec*>(ode_site->udata.get());
  const Kernel* k_ode = find_kernel(OP_ODE);
  expect_true("OP_ODE kernel registered", k_ode != nullptr);
  if (!k_ode) return;

  struct OdeRun {
    std::vector<double> values;
    std::vector<double> jac;  // N * W (S=1)
    std::string domain_err;
    std::string other_err;
    bool ok() const { return domain_err.empty() && other_err.empty(); }
  };

  auto run_kernel = [&](OdeSpec::Solver solver, double y0, double rate,
                        double t0, std::vector<double> ts, double rtol,
                        double atol, long max_steps, KernelState* state,
                        uint8_t variant = 0x3) -> OdeRun {
    OdeSpec spec = base_spec;
    spec.solver = solver;
    spec.with_tolerance = true;
    spec.rtol = rtol;
    spec.atol = atol;
    spec.max_steps = max_steps;
    std::vector<double> y0_v{y0}, th_v{rate}, t0_v{t0};
    std::vector<double> ctrl_v{rtol, atol, static_cast<double>(max_steps)};
    const int64_t N = static_cast<int64_t>(ts.size());
    const int64_t W = 1 + 1 + 1 + N;
    OdeRun r;
    r.values.assign(static_cast<size_t>(N), 0.0);
    r.jac.assign(static_cast<size_t>(N * W), 0.0);
    KernelCtx ctx;
    ctx.n_in = 5;
    ctx.variant = variant;
    ctx.udata = &spec;
    ctx.state = state;
    ctx.in[0] = Desc{y0_v.data(), 1};
    ctx.in[1] = Desc{th_v.data(), 1};
    ctx.in[2] = Desc{t0_v.data(), 1};
    ctx.in[3] = Desc{ts.data(), N};
    ctx.in[4] = Desc{ctrl_v.data(), 3};
    ctx.out = Desc{r.values.data(), N};
    ctx.scratch = r.jac.data();
    try {
      k_ode->forward(ctx);
    } catch (const std::domain_error& e) {
      r.domain_err = e.what();
    } catch (const std::exception& e) {
      r.other_err = e.what();
    }
    return r;
  };

  auto run_ref = [&](OdeSpec::Solver solver, double y0, double rate, double t0,
                     const std::vector<double>& ts, double rtol, double atol,
                     long max_steps) -> OdeRun {
    OdeRun r;
    auto rhs = [](const auto& t, const auto& y, auto* /*msgs*/,
                  const auto& th) {
      using T = stan::return_type_t<decltype(t), decltype(y), decltype(th)>;
      Eigen::Matrix<T, Eigen::Dynamic, 1> dy(y.size());
      for (Eigen::Index i = 0; i < y.size(); ++i) dy[i] = th + 0.0 * t;
      return dy;
    };
    try {
      stan::math::nested_rev_autodiff nested;
      stan::math::var vy0(y0), vth(rate);
      Eigen::Matrix<stan::math::var, Eigen::Dynamic, 1> vy(1);
      vy(0) = vy0;
      const char* fn =
          solver == OdeSpec::CKRK ? "ode_ckrk_tol" : "ode_rk45_tol";
      std::vector<Eigen::Matrix<stan::math::var, Eigen::Dynamic, 1>> sol =
          solver == OdeSpec::CKRK
              ? stan::math::ode_ckrk_tol_impl(fn, rhs, vy, t0, ts, rtol, atol,
                                              max_steps, nullptr, vth)
              : stan::math::ode_rk45_tol_impl(fn, rhs, vy, t0, ts, rtol, atol,
                                              max_steps, nullptr, vth);
      r.values.resize(ts.size());
      r.jac.assign(ts.size() * 2, 0.0);
      for (size_t i = 0; i < ts.size(); ++i) {
        r.values[i] = sol[i](0).val();
        stan::math::set_zero_all_adjoints_nested();
        sol[i](0).grad();
        r.jac[i * 2 + 0] = vy0.adj();
        r.jac[i * 2 + 1] = vth.adj();
      }
    } catch (const std::domain_error& e) {
      r.domain_err = e.what();
    } catch (const std::exception& e) {
      r.other_err = e.what();
    }
    return r;
  };

  KernelShape shape;
  shape.n_in = 5;
  shape.variant = 0x3;
  std::unique_ptr<KernelState> state(k_ode->make_state(shape));
  const double qnan = std::numeric_limits<double>::quiet_NaN();

  // 1. Step limit resets per output interval (nstloc), not cumulative.
  {
    const std::vector<double> ts{0.1, 0.2};
    const OdeRun ref = run_ref(OdeSpec::RK45, 1.0, 0.0, 0.0, ts, 1e-6, 1e-6, 1);
    const OdeRun cached = run_kernel(OdeSpec::RK45, 1.0, 0.0, 0.0, ts, 1e-6,
                                     1e-6, 1, state.get());
    const OdeRun fresh =
        run_kernel(OdeSpec::RK45, 1.0, 0.0, 0.0, ts, 1e-6, 1e-6, 1, nullptr);
    expect_true("rk45 nstloc ref ok: " + ref.domain_err + ref.other_err,
                ref.ok());
    expect_true(
        "rk45 nstloc cached ok: " + cached.domain_err + cached.other_err,
        cached.ok());
    expect_true("rk45 nstloc fresh ok: " + fresh.domain_err + fresh.other_err,
                fresh.ok());
    if (ref.ok() && cached.ok() && fresh.ok()) {
      expect_true("rk45 nstloc cached==fresh bits",
                  same_bits_all(cached.values, fresh.values));
      for (size_t i = 0; i < ts.size(); ++i)
        expect_true("rk45 nstloc value matches ref",
                    std::abs(cached.values[i] - ref.values[i]) <= 1e-12);
    }
    // Single interval exceeding max_steps=1 must throw domain_error.
    const OdeRun ref_fail =
        run_ref(OdeSpec::RK45, 1.0, 0.0, 0.0, {1.0}, 1e-6, 1e-6, 1);
    const OdeRun fast_fail = run_kernel(OdeSpec::RK45, 1.0, 0.0, 0.0, {1.0},
                                        1e-6, 1e-6, 1, state.get());
    expect_true("rk45 max_steps=1 ref throws domain_error",
                !ref_fail.domain_err.empty());
    expect_true("rk45 max_steps=1 fast throws domain_error",
                !fast_fail.domain_err.empty() && fast_fail.other_err.empty());

    // Exact reached/passed dense-output test: nextafter(0.1, 1.0) is strictly
    // past h=0.1, so both SUNDIALS and fast path must take a 2nd step and hit
    // max_steps=1 rather than extrapolating prematurely.
    const double t_past = std::nextafter(0.1, 1.0);
    const OdeRun ref_past =
        run_ref(OdeSpec::RK45, 1.0, 1.0, 0.0, {t_past}, 1e-6, 1e-6, 1);
    const OdeRun fast_past = run_kernel(OdeSpec::RK45, 1.0, 1.0, 0.0, {t_past},
                                        1e-6, 1e-6, 1, state.get());
    expect_true("rk45 nextafter(0.1) ref hits max_steps",
                ref_past.domain_err.find("max_num_steps") != std::string::npos);
    expect_true(
        "rk45 nextafter(0.1) fast hits max_steps: " + fast_past.domain_err +
            fast_past.other_err,
        fast_past.domain_err.find("max_num_steps") != std::string::npos &&
            fast_past.other_err.empty());
  }

  // 2. Short valid CKRK integration (t_final - t0 <= troundoff) must still
  // step.
  {
    const std::vector<double> ts{1e-20};
    const OdeRun ref =
        run_ref(OdeSpec::CKRK, 0.0, 1e20, 0.0, ts, 1e-6, 1e-6, 1000);
    const OdeRun cached = run_kernel(OdeSpec::CKRK, 0.0, 1e20, 0.0, ts, 1e-6,
                                     1e-6, 1000, state.get());
    expect_true("ckrk short ref ok: " + ref.domain_err + ref.other_err,
                ref.ok());
    expect_true("ckrk short cached ok: " + cached.domain_err + cached.other_err,
                cached.ok());
    if (ref.ok() && cached.ok()) {
      expect_true("ckrk short does not return 0",
                  std::abs(cached.values[0] - 1.0) <= 1e-6);
      expect_true("ckrk short matches ref",
                  std::abs(cached.values[0] - ref.values[0]) <= 1e-12);
    }
  }

  // 3. Excessive accuracy rejection (ARK_TOO_MUCH_ACC = -2) before & after
  // output 0. For after_obs, y0=0 gives uround*norm==0 at t0, then after
  // stepping to t=0.1 with rate=1 and rtol=1e-16, atol=1e-30, output 0 (0.01)
  // is emitted and output 1 (0.5) hits uround*norm > 1.
  for (OdeSpec::Solver solver : {OdeSpec::RK45, OdeSpec::CKRK}) {
    const std::string tag = solver == OdeSpec::CKRK ? "ckrk" : "rk45";
    struct AccCase {
      const char* when;
      double y0, rate, rtol, atol;
      std::vector<double> ts;
      uint8_t variant;
      bool check_obs0;
    };
    const AccCase cases[] = {
        {"before_obs", 1.0, 0.0, 1e-30, 1e-30, {0.5}, 0x3, false},
        {"after_obs", 0.0, 1.0, 1e-16, 1e-17, {0.01, 0.5}, 0x2, true},
    };
    for (const AccCase& c : cases) {
      // For parameter-only ref (variant=0x2), keep y0 as double so initial
      // sensitivity norm is 0 and output 0 completes before ARK_TOO_MUCH_ACC.
      std::string ref_derr, ref_oerr;
      try {
        stan::math::nested_rev_autodiff nested;
        stan::math::var vth(c.rate);
        auto rhs = [](const auto& t, const auto& y, auto* /*msgs*/,
                      const auto& th) {
          using T = stan::return_type_t<decltype(t), decltype(y), decltype(th)>;
          Eigen::Matrix<T, Eigen::Dynamic, 1> dy(y.size());
          for (Eigen::Index i = 0; i < y.size(); ++i) dy[i] = th + 0.0 * t;
          return dy;
        };
        const char* fn =
            solver == OdeSpec::CKRK ? "ode_ckrk_tol" : "ode_rk45_tol";
        if (c.variant == 0x2) {
          Eigen::Matrix<double, Eigen::Dynamic, 1> dy0(1);
          dy0(0) = c.y0;
          if (solver == OdeSpec::CKRK)
            (void)stan::math::ode_ckrk_tol_impl(fn, rhs, dy0, 0.0, c.ts, c.rtol,
                                                c.atol, 1000, nullptr, vth);
          else
            (void)stan::math::ode_rk45_tol_impl(fn, rhs, dy0, 0.0, c.ts, c.rtol,
                                                c.atol, 1000, nullptr, vth);
        } else {
          stan::math::var vy0(c.y0);
          Eigen::Matrix<stan::math::var, Eigen::Dynamic, 1> vy(1);
          vy(0) = vy0;
          if (solver == OdeSpec::CKRK)
            (void)stan::math::ode_ckrk_tol_impl(fn, rhs, vy, 0.0, c.ts, c.rtol,
                                                c.atol, 1000, nullptr, vth);
          else
            (void)stan::math::ode_rk45_tol_impl(fn, rhs, vy, 0.0, c.ts, c.rtol,
                                                c.atol, 1000, nullptr, vth);
        }
      } catch (const std::domain_error& e) {
        ref_derr = e.what();
      } catch (const std::exception& e) {
        ref_oerr = e.what();
      }
      const OdeRun fast = run_kernel(solver, c.y0, c.rate, 0.0, c.ts, c.rtol,
                                     c.atol, 1000, state.get(), c.variant);
      expect_true(std::string(tag) + " too_much_acc ref " + c.when + ": " +
                      ref_derr + ref_oerr,
                  ref_derr.find("error flag -2") != std::string::npos);
      expect_true(std::string(tag) + " too_much_acc fast " + c.when + ": " +
                      fast.domain_err + fast.other_err,
                  fast.domain_err.find("error flag -2") != std::string::npos &&
                      fast.other_err.empty());
      if (c.check_obs0) {
        expect_true(std::string(tag) + " too_much_acc emitted obs0",
                    std::abs(fast.values[0] - 0.01) <= 1e-6);
      }
    }
  }

  // 4 & 6. NaN RHS propagates non-finite error (never silently returns NaN) and
  // throws std::domain_error (ARK_ERR_FAILURE = -3) both before and after
  // output 0. Build a cloned callback that returns NaN once t >= t_nan.
  auto make_nan_spec = [&](OdeSpec::Solver solver, double t_nan) {
    auto mod = std::make_shared<ir::Module>(*base_spec.prog->module);
    const auto add_val = [&](const ir::Type& ty) -> ir::ValueId {
      const ir::ValueId id{static_cast<uint32_t>(mod->types.size())};
      mod->types.push_back(ty);
      mod->storage_of.push_back(id.v);
      mod->val_offset.push_back(mod->n_vals);
      mod->n_vals += ty.storage_doubles();
      return id;
    };
    const auto patch_fn = [&](uint32_t fid) {
      if (fid == ir::kNone) return;
      ir::Region& body = mod->region(mod->functions[fid].body);
      const auto& params = mod->functions[fid].params;
      auto& results = mod->functions[fid].results;
      if (params.empty() || results.empty() || body.ops.empty()) return;
      const ir::ValueId t_val = params[0];
      const ir::ValueId orig_y = results[0];
      ir::Type scalar_f64;
      scalar_f64.elem = ir::Elem::F64;
      ir::ValueId t_scalar = t_val;

      ir::Type scalar_i1 = scalar_f64;
      scalar_i1.elem = ir::Elem::I1;
      const ir::Type y_type = mod->type(orig_y);
      auto add_const = [&](const ir::Type& ty, double val) {
        ir::Op c;
        c.kind = ir::OpKind::Const;
        c.aux = static_cast<uint32_t>(mod->pool.size());
        mod->pool.push_back(val);
        const ir::ValueId out = add_val(ty);
        c.first_in = static_cast<uint32_t>(mod->operands.size());
        c.first_out = static_cast<uint32_t>(mod->operands.size());
        mod->operands.push_back(out);
        c.n_out = 1;
        return std::pair<ir::OpId, ir::ValueId>{mod->add_op(c), out};
      };
      const auto [op_tn, v_tn] = add_const(scalar_f64, t_nan);
      const auto [op_nan, v_nan] = add_const(y_type, qnan);
      ir::Op cmp;
      cmp.kind = ir::OpKind::Cmp;
      cmp.sub = static_cast<uint16_t>(ir::CmpOp::Ge);
      const ir::ValueId v_cond = add_val(scalar_i1);
      cmp.first_in = static_cast<uint32_t>(mod->operands.size());
      mod->operands.push_back(t_scalar);
      mod->operands.push_back(v_tn);
      cmp.n_in = 2;
      cmp.first_out = static_cast<uint32_t>(mod->operands.size());
      mod->operands.push_back(v_cond);
      cmp.n_out = 1;
      const ir::OpId op_cmp = mod->add_op(cmp);
      ir::Op sel;
      sel.kind = ir::OpKind::Select;
      const ir::ValueId v_sel = add_val(y_type);
      sel.first_in = static_cast<uint32_t>(mod->operands.size());
      mod->operands.push_back(v_cond);
      mod->operands.push_back(v_nan);
      mod->operands.push_back(orig_y);
      sel.n_in = 3;
      sel.first_out = static_cast<uint32_t>(mod->operands.size());
      mod->operands.push_back(v_sel);
      sel.n_out = 1;
      const ir::OpId op_sel = mod->add_op(sel);
      body.ops.push_back(op_tn);
      body.ops.push_back(op_nan);
      body.ops.push_back(op_cmp);
      body.ops.push_back(op_sel);
      results[0] = v_sel;
    };
    patch_fn(base_spec.prog->plain_fn);
    if (base_spec.prog->ad.fwd_fn != ir::kNone &&
        base_spec.prog->ad.fwd_fn != base_spec.prog->plain_fn)
      patch_fn(base_spec.prog->ad.fwd_fn);
    auto prog = std::make_shared<ir::StanLirProgram>(*base_spec.prog);
    prog->module = std::move(mod);
    prog->native_code.reset();
    OdeSpec sp = base_spec;
    sp.solver = solver;
    sp.prog = prog;
    sp.direct_rk = nullptr;
    sp.direct_rk_enabled = false;
    sp.with_tolerance = true;
    sp.rtol = 1e-6;
    sp.atol = 1e-6;
    sp.max_steps = 1000;
    return sp;
  };
  for (OdeSpec::Solver solver : {OdeSpec::RK45, OdeSpec::CKRK}) {
    const std::string tag = solver == OdeSpec::CKRK ? "ckrk" : "rk45";
    struct NanCase {
      const char* when;
      double t_nan;
      std::vector<double> ts;
    };
    const NanCase cases[] = {
        {"before_obs", 0.0, {0.5}},
        {"after_obs", 0.25, {0.05, 0.5}},
    };
    for (const NanCase& c : cases) {
      // Compare directly against pinned Stan Math ERKStep with the same
      // piecewise NaN RHS (note: a discontinuity at t_nan = 0.25 can cause
      // RK45 to repeatedly halve into ARK_TOO_MUCH_WORK rather than
      // ARK_ERR_FAILURE — both must throw std::domain_error and match).
      auto ref_nan_rhs = [t_nan = c.t_nan, qnan](const auto& t, const auto& y,
                                                 auto* /*msgs*/,
                                                 const auto& th) {
        using T = stan::return_type_t<decltype(t), decltype(y), decltype(th)>;
        Eigen::Matrix<T, Eigen::Dynamic, 1> dy(y.size());
        const bool bad = stan::math::value_of(t) >= t_nan;
        for (Eigen::Index i = 0; i < y.size(); ++i)
          dy[i] = bad ? T(qnan) : T(th + 0.0 * t);
        return dy;
      };
      std::string ref_derr, ref_oerr;
      try {
        stan::math::nested_rev_autodiff nested;
        stan::math::var vy0(1.0), vth(1.0);
        Eigen::Matrix<stan::math::var, Eigen::Dynamic, 1> vy(1);
        vy(0) = vy0;
        if (solver == OdeSpec::CKRK)
          (void)stan::math::ode_ckrk_tol_impl("ode_ckrk_tol", ref_nan_rhs, vy,
                                              0.0, c.ts, 1e-6, 1e-6, 1000,
                                              nullptr, vth);
        else
          (void)stan::math::ode_rk45_tol_impl("ode_rk45_tol", ref_nan_rhs, vy,
                                              0.0, c.ts, 1e-6, 1e-6, 1000,
                                              nullptr, vth);
      } catch (const std::domain_error& e) {
        ref_derr = e.what();
      } catch (const std::exception& e) {
        ref_oerr = e.what();
      }
      OdeSpec nan_spec = make_nan_spec(solver, c.t_nan);
      std::unique_ptr<KernelState> nan_state(k_ode->make_state(shape));
      std::vector<double> y0_v{1.0}, th_v{1.0}, t0_v{0.0};
      std::vector<double> ctrl_v{1e-6, 1e-6, 1000.0};
      const int64_t N = static_cast<int64_t>(c.ts.size());
      const int64_t W = 1 + 1 + 1 + N;
      std::vector<double> vals(static_cast<size_t>(N), 0.0);
      std::vector<double> jac(static_cast<size_t>(N * W), 0.0);
      std::vector<double> ts_mut = c.ts;
      KernelCtx ctx;
      ctx.n_in = 5;
      ctx.variant = 0x3;
      ctx.udata = &nan_spec;
      ctx.state = nan_state.get();
      ctx.in[0] = Desc{y0_v.data(), 1};
      ctx.in[1] = Desc{th_v.data(), 1};
      ctx.in[2] = Desc{t0_v.data(), 1};
      ctx.in[3] = Desc{ts_mut.data(), N};
      ctx.in[4] = Desc{ctrl_v.data(), 3};
      ctx.out = Desc{vals.data(), N};
      ctx.scratch = jac.data();
      std::string derr, oerr;
      try {
        k_ode->forward(ctx);
      } catch (const std::domain_error& e) {
        derr = e.what();
      } catch (const std::exception& e) {
        oerr = e.what();
      }
      const bool ref_err_fail =
          ref_derr.find("error flag -3") != std::string::npos;
      const bool fast_err_fail =
          derr.find("error flag -3") != std::string::npos;
      const bool ref_max_steps =
          ref_derr.find("max_num_steps") != std::string::npos;
      const bool fast_max_steps =
          derr.find("max_num_steps") != std::string::npos;
      expect_true(std::string(tag) + " nan_rhs ref throws domain_error " +
                      c.when + ": " + ref_derr + ref_oerr,
                  !ref_derr.empty() && ref_oerr.empty());
      const bool same_kind =
          (ref_err_fail && fast_err_fail) || (ref_max_steps && fast_max_steps);
      expect_true(std::string(tag) + " nan_rhs fast matches ref " + c.when +
                      " ref=[" + ref_derr + "] fast=[" + derr + oerr + "]",
                  !derr.empty() && oerr.empty() && same_kind);
      if (c.t_nan > 0.0) {
        expect_true(std::string(tag) + " nan_rhs emitted obs0",
                    std::abs(vals[0] - 1.05) <= 1e-6);
      }
    }
  }

  // 5. Fallback before obs 0 restores observer state (no double-observe) and
  // leaves the cached KernelState usable on the next valid solve.
  {
    const OdeRun fb = run_kernel(OdeSpec::RK45, 1.0, 0.0, 0.0, {0.5}, 1e-30,
                                 1e-30, 1000, state.get());
    expect_true("rk45 fallback before obs throws ARK_TOO_MUCH_ACC: " +
                    fb.domain_err + fb.other_err,
                fb.domain_err.find("error flag -2") != std::string::npos &&
                    fb.other_err.empty());
    expect_true(
        "rk45 fallback no double-observe",
        fb.other_err.find("too many states") == std::string::npos &&
            fb.domain_err.find("too many states") == std::string::npos &&
            !fb.values.empty() && fb.values[0] == 0.0);
  }

  // 7. Augmented sensitivities, repeated cache reuse, and recovery after fail.
  for (OdeSpec::Solver solver : {OdeSpec::RK45, OdeSpec::CKRK}) {
    const std::string tag = solver == OdeSpec::CKRK ? "ckrk" : "rk45";
    const std::vector<double> ts{0.25, 0.5, 1.0};
    const OdeRun ref = run_ref(solver, 1.5, 0.7, 0.0, ts, 1e-9, 1e-9, 10000);
    const OdeRun fresh =
        run_kernel(solver, 1.5, 0.7, 0.0, ts, 1e-9, 1e-9, 10000, nullptr);
    expect_true(tag + " sens ref ok: " + ref.domain_err + ref.other_err,
                ref.ok());
    expect_true(tag + " sens fresh ok: " + fresh.domain_err + fresh.other_err,
                fresh.ok());
    const int64_t W = 1 + 1 + 1 + static_cast<int64_t>(ts.size());
    for (int rep = 0; rep < 3; ++rep) {
      const OdeRun cached =
          run_kernel(solver, 1.5, 0.7, 0.0, ts, 1e-9, 1e-9, 10000, state.get());
      expect_true(tag + " sens cached ok rep " + std::to_string(rep) + ": " +
                      cached.domain_err + cached.other_err,
                  cached.ok());
      if (cached.ok() && fresh.ok() && ref.ok()) {
        expect_true(
            tag + " cached==fresh values bits rep " + std::to_string(rep),
            same_bits_all(cached.values, fresh.values));
        expect_true(tag + " cached==fresh jac bits rep " + std::to_string(rep),
                    same_bits_all(cached.jac, fresh.jac));
        for (size_t i = 0; i < ts.size(); ++i) {
          expect_true(tag + " value matches ref",
                      std::abs(cached.values[i] - ref.values[i]) <= 1e-12);
          expect_true(tag + " dy/dy0 matches ref",
                      std::abs(cached.jac[i * static_cast<size_t>(W) + 0] -
                               ref.jac[i * 2 + 0]) <= 1e-12);
          expect_true(tag + " dy/dtheta matches ref",
                      std::abs(cached.jac[i * static_cast<size_t>(W) + 1] -
                               ref.jac[i * 2 + 1]) <= 1e-12);
        }
      }
    }
  }
}

void check_fast_dense_linsol_edges() {
  SUNContext ctx = nullptr;
  expect_eq("fast_dense ctx", SUNContext_Create(nullptr, &ctx), 0);
  auto same_bits_val = [](double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(double));
    std::memcpy(&ub, &b, sizeof(double));
    return ua == ub;
  };
  auto check_case = [&](const std::string& name,
                        const std::vector<double>& col_major,
                        const std::vector<double>& rhs, sunindextype n,
                        bool in_place, bool exact_bits) {
    SUNMatrix A_ref = SUNDenseMatrix(n, n, ctx);
    SUNMatrix A_fast = SUNDenseMatrix(n, n, ctx);
    std::memcpy(SM_DATA_D(A_ref), col_major.data(),
                col_major.size() * sizeof(double));
    std::memcpy(SM_DATA_D(A_fast), col_major.data(),
                col_major.size() * sizeof(double));
    N_Vector b_ref = N_VNew_Serial(n, ctx);
    N_Vector x_ref = in_place ? b_ref : N_VNew_Serial(n, ctx);
    N_Vector b_fast = N_VNew_Serial(n, ctx);
    N_Vector x_fast = in_place ? b_fast : N_VNew_Serial(n, ctx);
    std::memcpy(NV_DATA_S(b_ref), rhs.data(), rhs.size() * sizeof(double));
    std::memcpy(NV_DATA_S(b_fast), rhs.data(), rhs.size() * sizeof(double));
    SUNLinearSolver ls_ref = SUNLinSol_Dense(b_ref, A_ref, ctx);
    SUNLinearSolver ls_fast =
        stanli::make_fast_dense_linsol(b_fast, A_fast, ctx, n);
    expect_eq(name + " setup ref", SUNLinSolSetup(ls_ref, A_ref),
              SUNLS_SUCCESS);
    expect_eq(name + " setup fast", SUNLinSolSetup(ls_fast, A_fast),
              SUNLS_SUCCESS);
    long int lr_ref = 0, li_ref = 0, lr_fast = 0, li_fast = 0;
    expect_eq(name + " space ref", SUNLinSolSpace(ls_ref, &lr_ref, &li_ref),
              SUNLS_SUCCESS);
    expect_eq(name + " space fast", SUNLinSolSpace(ls_fast, &lr_fast, &li_fast),
              SUNLS_SUCCESS);
    if (n >= 3 && n <= 64) {
      const bool bailed = name.find("subnormal") != std::string::npos;
      expect_true(
          name + " space reports wrapper storage",
          lr_fast > lr_ref && (bailed ? li_fast >= li_ref : li_fast > li_ref));
    }
    expect_eq(name + " solve ref",
              SUNLinSolSolve(ls_ref, A_ref, x_ref, b_ref, 0.0), SUNLS_SUCCESS);
    expect_eq(name + " solve fast",
              SUNLinSolSolve(ls_fast, A_fast, x_fast, b_fast, 0.0),
              SUNLS_SUCCESS);
    for (sunindextype i = 0; i < n; ++i) {
      const double got = NV_Ith_S(x_fast, i);
      const double want = NV_Ith_S(x_ref, i);
      if (exact_bits) {
        expect_true(name + " x[" + std::to_string(i) + "] matches GETRS bits",
                    same_bits_val(got, want));
      } else {
        const double tol = 64.0 * std::numeric_limits<double>::epsilon() *
                           std::max(1.0, std::abs(want));
        expect_true(name + " x[" + std::to_string(i) + "] within 64 eps",
                    std::abs(got - want) <= tol);
      }
    }
    SUNLinSolFree(ls_fast);
    SUNLinSolFree(ls_ref);
    if (!in_place) {
      N_VDestroy_Serial(x_fast);
      N_VDestroy_Serial(x_ref);
    }
    N_VDestroy_Serial(b_fast);
    N_VDestroy_Serial(b_ref);
    SUNMatDestroy(A_fast);
    SUNMatDestroy(A_ref);
  };
  const double dmax = std::numeric_limits<double>::max();
  const double inf = std::numeric_limits<double>::infinity();
  // Non-finite output from finite RHS: diag(1, 1, 0.5) * x = (1, 1, DBL_MAX).
  const std::vector<double> diag_half{1, 0, 0, 0, 1, 0, 0, 0, 0.5};
  check_case("diag_half_dblmax_oop", diag_half, {1.0, 1.0, dmax}, 3, false,
             true);
  check_case("diag_half_dblmax_ip", diag_half, {1.0, 1.0, dmax}, 3, true, true);
  // Non-finite RHS: diag(1, 1, 1) * x = (1, 1, Inf).
  const std::vector<double> eye3{1, 0, 0, 0, 1, 0, 0, 0, 1};
  check_case("eye3_inf_oop", eye3, {1.0, 1.0, inf}, 3, false, true);
  check_case("eye3_inf_ip", eye3, {1.0, 1.0, inf}, 3, true, true);
  // Pivoted 3x3 matrix (b == x and b != x; reciprocal pivot allows few-ULP
  // gap).
  const std::vector<double> piv3{0, 2, 1, 3, -1, 4, 1, 2, -2};
  check_case("piv3_oop", piv3, {1.0, -2.0, 3.0}, 3, false, false);
  check_case("piv3_ip", piv3, {1.0, -2.0, 3.0}, 3, true, false);

  // Dimension boundary sweep: n = 2 (fixed 2x2), n = 3 (wrapper min),
  // n = 63, 64 (wrapper max), n = 65 (inner SUNLinSol_Dense fallback).
  for (sunindextype dim : {sunindextype{2}, sunindextype{3}, sunindextype{63},
                           sunindextype{64}, sunindextype{65}}) {
    std::vector<double> mat((size_t)(dim * dim), 0.0);
    std::vector<double> rhs((size_t)dim, 0.0);
    for (sunindextype c = 0; c < dim; ++c) {
      rhs[(size_t)c] = std::sin(0.7 * (double)(c + 1));
      for (sunindextype r = 0; r < dim; ++r) {
        if (r == c)
          mat[(size_t)(c * dim + r)] = (r == 0 ? 0.5 : (double)dim + 2.0);
        else if (r == c + 1 || c == r + 1)
          mat[(size_t)(c * dim + r)] = 0.25 * (r > c ? 1.0 : -1.0);
      }
    }
    // Force nontrivial pivot swap on column 0.
    mat[1] = (double)dim + 5.0;
    const std::string tag = "dim" + std::to_string(dim);
    check_case(tag + "_oop", mat, rhs, dim, false, dim == 65);
    check_case(tag + "_ip", mat, rhs, dim, true, dim == 65);
  }

  // Subnormal pivot (1.0 / 1e-315 overflows to +Inf): fast_dense_setup clears
  // fast_ok and falls back to inner GETRS bit-for-bit.
  {
    const std::vector<double> sub_diag{1.0, 0.0, 0.0, 0.0, 1e-315,
                                       0.0, 0.0, 0.0, 2.0};
    check_case("subnormal_pivot_oop", sub_diag, {1.0, 1e-315, 4.0}, 3, false,
               true);
    check_case("subnormal_pivot_ip", sub_diag, {1.0, 1e-315, 4.0}, 3, true,
               true);
  }

  // Valid -> singular -> valid reuse on the SAME make_fast_dense_linsol
  // instance (n = 4 and n = 16): ensures fast_ok resets on LU failure and
  // recovers cleanly on subsequent valid matrices.
  for (sunindextype dim : {sunindextype{4}, sunindextype{16}}) {
    SUNMatrix A_reuse = SUNDenseMatrix(dim, dim, ctx);
    SUNMatrix A_ref = SUNDenseMatrix(dim, dim, ctx);
    N_Vector b = N_VNew_Serial(dim, ctx);
    N_Vector x_fast = N_VNew_Serial(dim, ctx);
    N_Vector x_ref = N_VNew_Serial(dim, ctx);
    SUNLinearSolver ls_fast =
        stanli::make_fast_dense_linsol(b, A_reuse, ctx, dim);
    SUNLinearSolver ls_ref = SUNLinSol_Dense(b, A_ref, ctx);

    auto fill_valid = [&](SUNMatrix M, double shift) {
      double* d = SM_DATA_D(M);
      std::fill_n(d, (size_t)(dim * dim), 0.0);
      for (sunindextype c = 0; c < dim; ++c) {
        for (sunindextype r = 0; r < dim; ++r) {
          if (r == c)
            d[c * dim + r] = shift + (double)(c + 2);
          else if (r + 1 == c || c + 1 == r)
            d[c * dim + r] = 0.3;
        }
      }
    };
    for (sunindextype i = 0; i < dim; ++i) NV_Ith_S(b, i) = 1.0 + 0.1 * i;

    // Step 1: valid setup + solve.
    fill_valid(A_reuse, 2.0);
    expect_eq("reuse_valid1 setup", SUNLinSolSetup(ls_fast, A_reuse),
              SUNLS_SUCCESS);
    expect_eq("reuse_valid1 solve",
              SUNLinSolSolve(ls_fast, A_reuse, x_fast, b, 0.0), SUNLS_SUCCESS);

    // Step 2: singular matrix (all-zero column 1) must fail LU cleanly.
    std::fill_n(SM_DATA_D(A_reuse), (size_t)(dim * dim), 0.0);
    expect_true("reuse_singular fails LU",
                SUNLinSolSetup(ls_fast, A_reuse) == SUNLS_LUFACT_FAIL);

    // Step 3: fresh valid matrix on the same solver must match fresh GETRS.
    fill_valid(A_reuse, 5.0);
    fill_valid(A_ref, 5.0);
    expect_eq("reuse_valid2 setup fast", SUNLinSolSetup(ls_fast, A_reuse),
              SUNLS_SUCCESS);
    expect_eq("reuse_valid2 setup ref", SUNLinSolSetup(ls_ref, A_ref),
              SUNLS_SUCCESS);
    expect_eq("reuse_valid2 solve fast",
              SUNLinSolSolve(ls_fast, A_reuse, x_fast, b, 0.0), SUNLS_SUCCESS);
    expect_eq("reuse_valid2 solve ref",
              SUNLinSolSolve(ls_ref, A_ref, x_ref, b, 0.0), SUNLS_SUCCESS);
    for (sunindextype i = 0; i < dim; ++i) {
      const double got = NV_Ith_S(x_fast, i), want = NV_Ith_S(x_ref, i);
      expect_true("reuse_valid2 x[" + std::to_string(i) + "] matches ref",
                  std::abs(got - want) <=
                      64.0 * std::numeric_limits<double>::epsilon() *
                          std::max(1.0, std::abs(want)));
    }
    SUNLinSolFree(ls_fast);
    SUNLinSolFree(ls_ref);
    N_VDestroy_Serial(x_ref);
    N_VDestroy_Serial(x_fast);
    N_VDestroy_Serial(b);
    SUNMatDestroy(A_ref);
    SUNMatDestroy(A_reuse);
  }
  SUNContext_Free(&ctx);
}

}  // namespace

int main() {
  auto model = compile_model(
      slurp("tests/fixtures/ode_adjoint_direct.mir"),
      DataMap::from_json_file("tests/fixtures/ode_adjoint_direct.json"));
  Site s;
  for (const ir::KernelSite* site : testutil::direct_sites(model.program))
    if (site->opcode == OP_ODE_ADJOINT) s.site = site;
  expect_true("log_prob has an adjoint ODE site", s.site != nullptr);
  if (!s.site) return finish("test_ode_adjoint_direct");
  expect_true("the site's y0 and theta are active",
              SolverActivity::of(s.site->variant).is_active(0) &&
                  SolverActivity::of(s.site->variant).is_active(3));
  s.kernel = find_kernel(OP_ODE_ADJOINT);
  s.shape = ir::kernel_shape(*s.site);
  check_direct(s);
  check_vjp(s);
  check_print_effect_parity(s);
  check_cvodes_empty_theta();
  check_direct_rk_fast_edges();
  check_fast_dense_linsol_edges();
  return finish("test_ode_adjoint_direct");
}
