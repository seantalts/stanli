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
#include "callback_var_oracle.hpp"
#include "env_helpers.hpp"
#include "expect.hpp"
#include "stanlir_census.hpp"

#include <stanli/callback_runner.hpp>
#include <stanli/compile.hpp>
#include <stanli/message_sink.hpp>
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
  return finish("test_ode_adjoint_direct");
}
