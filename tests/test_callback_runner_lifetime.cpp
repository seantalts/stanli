// Regression tests for CallbackRunner lifetime, and for the var call of a
// callback that the solver tests use as their oracle (callback_var_oracle.hpp,
// CallbackVjpVari) across Stan Math autodiff arena boundaries.
//
// 1. Compile-time invariants: CallbackRunner is non-copyable and non-movable,
//    and rvalue CallbackRunner&& calls to CallbackVjpVari / run_callback are
//    deleted so temporary runners cannot be bound into arena varis.
// 2. Binding invariants: same-program bind() preserves execution state, cross-
//    program bind() throws std::logic_error, and reset() while a
//    CallbackVjpVari is live on the tape causes chain() to throw.
// 3. Copying and destroying temporary non-owning solver functors before
//    stan::math::grad() produces exact gradients cleanly (including multiple
//    interleaved calls forcing forward reruns).
// 4. Repeated gradient evaluations across algebra, DAE, ODE, adjoint ODE
//    (both state-backed and fallback), and quadrature (forced state-backed
//    fallback) produce exact gradients and return StanLirProgram::use_count()
//    to its exact pre-run baseline after Executor destruction.
#include "callback_var_oracle.hpp"
#include "expect.hpp"
#include "stanlir_census.hpp"

#include <stanli/algebra.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/compile.hpp>
#include <stanli/dae.hpp>
#include <stanli/ode.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>
#include <stanli/quadrature.hpp>
#include <stanli/stanlir_jit_runner.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using stanli::CallbackRunner;
using stanli::CompiledModel;
using stanli::DataMap;
using stanli::Executor;
using stanli::OP_ALGEBRA_SOLVER;
using stanli::OP_DAE;
using stanli::OP_ODE;
using stanli::OP_ODE_ADJOINT;
using stanli::OP_QUADRATURE;

static_assert(!std::is_copy_constructible_v<CallbackRunner>);
static_assert(!std::is_copy_assignable_v<CallbackRunner>);
static_assert(!std::is_move_constructible_v<CallbackRunner>);
static_assert(!std::is_move_assignable_v<CallbackRunner>);
static_assert(
    !std::is_constructible_v<stanli::testing::CallbackVjpVari, CallbackRunner&&,
                             int64_t, int64_t, int64_t>);
static_assert(!std::is_constructible_v<stanli::testing::CallbackVjpVari,
                                       const CallbackRunner&&, int64_t, int64_t,
                                       int64_t>);

template <typename RunnerRef, typename = void>
struct CanRunCallbackVar : std::false_type {};

template <typename RunnerRef>
struct CanRunCallbackVar<
    RunnerRef,
    std::void_t<decltype(stanli::testing::run_callback_var<stan::math::var>(
        std::declval<RunnerRef>(), 0.0,
        static_cast<const stan::math::var*>(nullptr),
        static_cast<const double*>(nullptr),
        static_cast<const stan::math::var*>(nullptr),
        static_cast<const double*>(nullptr),
        static_cast<stan::math::var*>(nullptr)))>> : std::true_type {};

static_assert(CanRunCallbackVar<CallbackRunner&>::value);
static_assert(!CanRunCallbackVar<CallbackRunner&&>::value);
static_assert(!CanRunCallbackVar<const CallbackRunner&&>::value);

void expect_close(const std::string& what, double got, double want,
                  double tol = 1e-6) {
  const double scale = std::max(1.0, std::fabs(want));
  if (!(std::fabs(got - want) <= tol * scale)) {
    ++failures;
    std::printf("FAIL %s: got %.17g want %.17g\n", what.c_str(), got, want);
  }
}

struct NonOwningFunctor {
  CallbackRunner* runner = nullptr;
  const double* x_r = nullptr;

  stan::math::var eval_scalar(double t, const stan::math::var& y,
                              const stan::math::var& theta) const {
    stan::math::var out = 0.0;
    stanli::testing::run_callback_var<stan::math::var>(
        *runner, t, &y, static_cast<const double*>(nullptr), &theta, x_r, &out);
    return out;
  }
};
static_assert(std::is_trivially_destructible_v<NonOwningFunctor>);

// Copy and destroy temporary non-owning functors before stan::math::grad()
// runs, including two interleaved calls that force CallbackVjpVari to rerun
// the first call's forward pass during chain(). Also verify bind() and reset()
// lifetime invariants.
void test_temporary_functor_and_bind_invariants() {
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/quadrature_region.mir"), DataMap{});
  const stanli::QuadratureSpec* spec_a = nullptr;
  const stanli::QuadratureSpec* spec_b = nullptr;
  for (const stanli::ir::KernelSite* site :
       stanli::testutil::direct_sites(cm.program)) {
    if (site->opcode != OP_QUADRATURE) continue;
    const auto* sp =
        static_cast<const stanli::QuadratureSpec*>(site->udata.get());
    if (!sp || !sp->prog) continue;
    if (!spec_a) {
      spec_a = sp;
    } else if (sp->prog.get() != spec_a->prog.get()) {
      spec_b = sp;
      break;
    }
  }
  expect_true("found two distinct quadrature callback programs",
              spec_a && spec_a->prog && spec_b && spec_b->prog);
  if (!spec_a || !spec_a->prog || !spec_b || !spec_b->prog) return;

  CallbackRunner runner;
  runner.bind(spec_a->prog);
  const auto* runner_ptr_before = &runner.runner();
  const uint64_t gen_before = runner.bind_generation();

  {
    stan::math::nested_rev_autodiff nested;
    const stan::math::var xc1 = 0.0;
    const stan::math::var xc2 = 0.0;
    const stan::math::var s1 = 2.5;
    const stan::math::var s2 = -1.75;
    stan::math::var f1 = 0.0;
    stan::math::var f2 = 0.0;
    {
      // Both functors are copied and destroyed before grad() executes.
      const NonOwningFunctor proto{&runner, spec_a->x_r.data()};
      auto copy1 = proto;
      f1 = copy1.eval_scalar(0.3, xc1, s1);
      // Same-program bind() must preserve execution state (forwards, gen,
      // runner instance).
      const uint64_t fwd_after_first = runner.forwards;
      expect_true("forward counter advanced", fwd_after_first > 0);
      runner.bind(spec_a->prog);
      expect_true("bind same program reuses runner",
                  &runner.runner() == runner_ptr_before);
      expect_true("bind same program preserves forwards",
                  runner.forwards == fwd_after_first);
      expect_true("bind same program preserves bind_generation",
                  runner.bind_generation() == gen_before);
      auto copy2 = copy1;
      f2 = copy2.eval_scalar(0.8, xc2, s2);
    }
    stan::math::var loss = 3.0 * f1 - 2.0 * f2;
    loss.grad();
    // legacy_integrand(x, xc, theta) = theta[1] * x
    expect_close("temp functor f1 val", f1.val(), 2.5 * 0.3, 1e-12);
    expect_close("temp functor f2 val", f2.val(), -1.75 * 0.8, 1e-12);
    expect_close("temp functor dloss/ds1", s1.adj(), 3.0 * 0.3, 1e-12);
    expect_close("temp functor dloss/ds2", s2.adj(), -2.0 * 0.8, 1e-12);
  }

  // Null program and missing-module program must throw std::logic_error
  // before touching interpreter arguments.
  {
    bool threw_null = false;
    try {
      stanli::ir::StanLirRunner bad(nullptr);
    } catch (const std::logic_error&) {
      threw_null = true;
    }
    expect_true("StanLirRunner(nullptr) throws logic_error", threw_null);

    bool threw_no_mod = false;
    try {
      auto empty = std::make_shared<stanli::ir::StanLirProgram>();
      stanli::ir::StanLirRunner bad(empty);
    } catch (const std::logic_error&) {
      threw_no_mod = true;
    }
    expect_true("StanLirRunner(empty module) throws logic_error", threw_no_mod);
  }

  // Rebinding an already-bound CallbackRunner to a different program must
  // throw and leave the original binding and state untouched.
  {
    const uint64_t fwd_before = runner.forwards;
    bool threw_rebind = false;
    try {
      runner.bind(spec_b->prog);
    } catch (const std::logic_error&) {
      threw_rebind = true;
    }
    expect_true("cross-program bind throws logic_error", threw_rebind);
    expect_true("failed bind preserves program",
                &runner.program() == spec_a->prog.get());
    expect_true("failed bind preserves forwards",
                runner.forwards == fwd_before);
    expect_true("failed bind preserves bind_generation",
                runner.bind_generation() == gen_before);
  }

  // Calling reset() while a CallbackVjpVari is still live on the tape must
  // cause chain() to throw rather than running the wrong program.
  {
    stan::math::nested_rev_autodiff nested;
    const stan::math::var xc = 0.0;
    const stan::math::var s = 1.5;
    stan::math::var out =
        NonOwningFunctor{&runner, spec_a->x_r.data()}.eval_scalar(0.5, xc, s);
    runner.reset(spec_b->prog);
    bool threw_chain = false;
    try {
      out.grad();
    } catch (const std::logic_error&) {
      threw_chain = true;
    }
    expect_true("reset with live CallbackVjpVari throws in chain()",
                threw_chain);
  }
}

void test_algebra_lifetime_and_baseline_use_count() {
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/algebra_shared.mir"), DataMap{});
  std::shared_ptr<const stanli::ir::StanLirProgram> prog_ref;
  for (const stanli::ir::KernelSite* site :
       stanli::testutil::direct_sites(cm.program)) {
    if (site->opcode != OP_ALGEBRA_SOLVER || (site->variant & 1u) == 0)
      continue;
    const auto* sp = static_cast<const stanli::AlgebraSpec*>(site->udata.get());
    if (sp && sp->variadic && sp->prog) {
      prog_ref = sp->prog;
      break;
    }
  }
  expect_true("found variadic algebra prog", prog_ref != nullptr);
  if (!prog_ref) return;

  {
    long after_first = -1;
    Executor ex(std::move(cm.program));
    for (int rep = 0; rep < 10; ++rep) {
      const double gate = 1.0;
      const double w = 0.5 + 0.1 * rep;
      ex.params_data()[0] = gate;
      ex.params_data()[1] = w;
      double g[2] = {0.0, 0.0};
      const double lp = ex.gradient(g);
      expect_close("algebra lp", lp, -0.5 * (gate * gate + w * w) + 8.0 * w,
                   1e-6);
      expect_close("algebra d/dgate", g[0], -gate, 1e-6);
      expect_close("algebra d/dw", g[1], -w + 8.0, 1e-6);
      if (rep == 0) after_first = prog_ref.use_count();
    }
    expect_true("algebra prog.use_count stable across reps",
                prog_ref.use_count() == after_first);
  }
  expect_true("algebra prog.use_count returns to baseline after Executor dtor",
              prog_ref.use_count() == 1);
}

void test_dae_lifetime_and_gradients() {
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/dae_region.mir"), DataMap{});
  std::shared_ptr<const stanli::ir::StanLirProgram> prog_ref;
  for (const stanli::ir::KernelSite* site :
       stanli::testutil::direct_sites(cm.program)) {
    if (site->opcode == OP_DAE) {
      const auto* sp = static_cast<const stanli::DaeSpec*>(site->udata.get());
      if (sp && sp->prog) {
        prog_ref = sp->prog;
        break;
      }
    }
  }
  expect_true("found DAE spec", prog_ref != nullptr);
  if (!prog_ref) return;

  {
    long after_first = -1;
    Executor ex(std::move(cm.program));
    for (int rep = 0; rep < 10; ++rep) {
      const double gate = 1.0;
      const double initial = 0.5 + 0.1 * rep;
      const double rate = 1.2 - 0.05 * rep;
      ex.params_data()[0] = gate;
      ex.params_data()[1] = initial;
      ex.params_data()[2] = rate;
      double g[3] = {0.0, 0.0, 0.0};
      const double lp = ex.gradient(g);
      const double y = initial + 0.2 * rate;
      expect_close(
          "dae lp", lp,
          -0.5 * (gate * gate + initial * initial + rate * rate) + 2.0 * y,
          1e-6);
      expect_close("dae d/dgate", g[0], -gate, 1e-6);
      expect_close("dae d/dinitial", g[1], -initial + 2.0, 1e-6);
      expect_close("dae d/drate", g[2], -rate + 0.4, 1e-6);
      if (rep == 0) after_first = prog_ref.use_count();
    }
    expect_true("dae prog.use_count stable",
                prog_ref.use_count() == after_first);
  }
  expect_true("dae prog.use_count returns to baseline after Executor dtor",
              prog_ref.use_count() == 1);
}

void test_ode_fallback_lifetime_and_gradients() {
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/ode_active_times.mir"), DataMap{});
  std::shared_ptr<const stanli::ir::StanLirProgram> prog_ref;
  for (const stanli::ir::KernelSite* site :
       stanli::testutil::direct_sites(cm.program)) {
    if (site->opcode == OP_ODE) {
      const auto* sp = static_cast<const stanli::OdeSpec*>(site->udata.get());
      if (sp && sp->prog) {
        prog_ref = sp->prog;
        break;
      }
    }
  }
  expect_true("found ODE spec", prog_ref != nullptr);
  if (!prog_ref) return;

  {
    long after_first = -1;
    Executor ex(std::move(cm.program));
    for (int rep = 0; rep < 10; ++rep) {
      const double gate = 1.0;
      const double initial = 0.4 + 0.05 * rep;
      const double start = 0.2;
      const double duration = -0.5 + 0.02 * rep;
      const double rate = 0.8 + 0.03 * rep;
      const double dt = std::exp(duration);
      ex.params_data()[0] = gate;
      ex.params_data()[1] = initial;
      ex.params_data()[2] = start;
      ex.params_data()[3] = duration;
      ex.params_data()[4] = rate;
      double g[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
      const double lp = ex.gradient(g);
      const double y = initial + rate * dt;
      expect_close("ode lp", lp,
                   -0.5 * (gate * gate + initial * initial + start * start +
                           duration * duration + rate * rate) +
                       2.0 * y,
                   1e-5);
      expect_close("ode d/dinitial", g[1], -initial + 2.0, 1e-5);
      expect_close("ode d/dstart", g[2], -start, 1e-5);
      expect_close("ode d/dduration", g[3], -duration + 2.0 * rate * dt, 1e-5);
      expect_close("ode d/drate", g[4], -rate + 2.0 * dt, 1e-5);
      if (rep == 0) after_first = prog_ref.use_count();
    }
    expect_true("ode prog.use_count stable",
                prog_ref.use_count() == after_first);
  }
  expect_true("ode prog.use_count returns to baseline after Executor dtor",
              prog_ref.use_count() == 1);
}

void test_ode_adjoint_lifetime_and_fallback() {
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/ode_adjoint_region.mir"), DataMap{});
  const stanli::ir::KernelSite* adjoint_site = nullptr;
  const stanli::OdeAdjointSpec* spec = nullptr;
  for (const stanli::ir::KernelSite* site :
       stanli::testutil::direct_sites(cm.program)) {
    if (site->opcode == OP_ODE_ADJOINT) {
      const auto* sp =
          static_cast<const stanli::OdeAdjointSpec*>(site->udata.get());
      if (sp && sp->prog) {
        adjoint_site = site;
        spec = sp;
        break;
      }
    }
  }
  expect_true("found ODE adjoint spec", adjoint_site && spec && spec->prog);
  if (!adjoint_site || !spec || !spec->prog) return;
  std::shared_ptr<const stanli::ir::StanLirProgram> prog_ref = spec->prog;

  // 1. Direct kernel call with ctx.state == nullptr forces Stan Math's
  //    ode_adjoint_tol_ctl(AdjointRhs{&spec, &runner}, ...) fallback path.
  {
    const stanli::Kernel* k = stanli::find_kernel(OP_ODE_ADJOINT);
    expect_true("found OP_ODE_ADJOINT kernel", k != nullptr);
    if (k) {
      const long before = prog_ref.use_count();
      for (int rep = 0; rep < 5; ++rep) {
        double y0 = 0.3 + 0.05 * rep;
        double t0 = 0.1;
        double ts = 0.6 + 0.02 * rep;
        double rate = 0.9 - 0.03 * rep;
        double out = 0.0;
        double out_adj = 1.0;
        double dy0 = 0.0, dt0 = 0.0, dts = 0.0, drate = 0.0;
        stanli::KernelCtx ctx{};
        ctx.n_in = 4;
        ctx.variant = adjoint_site->variant;
        ctx.udata = spec;
        ctx.state = nullptr;
        ctx.in[0] = {&y0, 1};
        ctx.in[1] = {&t0, 1};
        ctx.in[2] = {&ts, 1};
        ctx.in[3] = {&rate, 1};
        ctx.out = {&out, 1};
        ctx.out_adj_vec = {&out_adj, 1};
        ctx.in_adj[0] = {&dy0, 1};
        ctx.in_adj[1] = {&dt0, 1};
        ctx.in_adj[2] = {&dts, 1};
        ctx.in_adj[3] = {&drate, 1};
        k->forward(ctx);
        k->backward(ctx);
        expect_close("ode_adjoint fallback val", out, y0 + rate * (ts - t0),
                     1e-5);
        expect_close("ode_adjoint fallback dy0", dy0, 1.0, 1e-5);
        expect_close("ode_adjoint fallback dt0", dt0, -rate, 1e-5);
        expect_close("ode_adjoint fallback dts", dts, rate, 1e-5);
        expect_close("ode_adjoint fallback drate", drate, ts - t0, 1e-5);
      }
      expect_true("ode_adjoint fallback prog.use_count unchanged",
                  prog_ref.use_count() == before);
    }
  }

  // 1b. State-backed OdeAdjointState::fallback_runner path (ctx.state != null,
  //     variant = 0 bypasses DirectAdjoint and binds fallback_runner).
  {
    const stanli::Kernel* k = stanli::find_kernel(OP_ODE_ADJOINT);
    expect_true("found OP_ODE_ADJOINT kernel with make_state",
                k != nullptr && k->make_state != nullptr);
    if (k && k->make_state) {
      const long before = prog_ref.use_count();
      {
        stanli::KernelShape shape{};
        shape.opcode = OP_ODE_ADJOINT;
        std::unique_ptr<stanli::KernelState> state(k->make_state(shape));
        long after_first = -1;
        for (int rep = 0; rep < 5; ++rep) {
          double y0 = 0.3 + 0.05 * rep;
          double t0 = 0.1;
          double ts = 0.6 + 0.02 * rep;
          double rate = 0.9 - 0.03 * rep;
          double out = 0.0;
          stanli::KernelCtx ctx{};
          ctx.n_in = 4;
          ctx.variant = 0;
          ctx.udata = spec;
          ctx.state = state.get();
          ctx.in[0] = {&y0, 1};
          ctx.in[1] = {&t0, 1};
          ctx.in[2] = {&ts, 1};
          ctx.in[3] = {&rate, 1};
          ctx.out = {&out, 1};
          k->forward(ctx);
          expect_close("ode_adjoint state fallback val", out,
                       y0 + rate * (ts - t0), 1e-5);
          if (rep == 0) {
            after_first = prog_ref.use_count();
            expect_true("ode_adjoint state fallback bound prog",
                        after_first > before);
          }
        }
        expect_true("ode_adjoint state fallback prog.use_count stable",
                    prog_ref.use_count() == after_first);
      }
      expect_true(
          "ode_adjoint state fallback prog.use_count returns to baseline",
          prog_ref.use_count() == before);
    }
  }

  // 2. State-backed Executor path + baseline use_count after destruction.
  {
    long after_first = -1;
    Executor ex(std::move(cm.program));
    for (int rep = 0; rep < 10; ++rep) {
      const double gate = 1.0;
      const double initial = 0.3 + 0.05 * rep;
      const double start = 0.1;
      const double finish_t = 0.6 + 0.02 * rep;
      const double rate = 0.9 - 0.03 * rep;
      ex.params_data()[0] = gate;
      ex.params_data()[1] = initial;
      ex.params_data()[2] = start;
      ex.params_data()[3] = finish_t;
      ex.params_data()[4] = rate;
      double g[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
      const double lp = ex.gradient(g);
      const double y = initial + rate * (finish_t - start);
      expect_close("ode_adjoint lp", lp,
                   -0.5 * (gate * gate + initial * initial + start * start +
                           finish_t * finish_t + rate * rate) +
                       2.0 * y,
                   1e-5);
      expect_close("ode_adjoint d/dinitial", g[1], -initial + 2.0, 1e-5);
      expect_close("ode_adjoint d/dstart", g[2], -start - 2.0 * rate, 1e-5);
      expect_close("ode_adjoint d/dfinish", g[3], -finish_t + 2.0 * rate, 1e-5);
      expect_close("ode_adjoint d/drate", g[4],
                   -rate + 2.0 * (finish_t - start), 1e-5);
      if (rep == 0) after_first = prog_ref.use_count();
    }
    expect_true("ode_adjoint prog.use_count stable",
                prog_ref.use_count() == after_first);
  }
  expect_true(
      "ode_adjoint prog.use_count returns to baseline after Executor dtor",
      prog_ref.use_count() == 1);
}

void test_quadrature_state_fallback_lifetime_and_gradients() {
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/quadrature_region.mir"), DataMap{});
  std::shared_ptr<const stanli::ir::StanLirProgram> prog_ref;
  int disabled_direct = 0;
  for (const stanli::ir::KernelSite* site :
       stanli::testutil::direct_sites(cm.program)) {
    if (site->opcode != OP_QUADRATURE) continue;
    auto* sp = const_cast<stanli::QuadratureSpec*>(
        static_cast<const stanli::QuadratureSpec*>(site->udata.get()));
    if (!sp || !sp->prog) continue;
    // Force every quadrature site onto the state-backed Stan Math fallback
    // path (QuadratureState::workspace.fallback + MirIntegrand).
    sp->direct_adj_enabled = false;
    ++disabled_direct;
    if (!prog_ref) prog_ref = sp->prog;
  }
  expect_true("disabled direct path on quadrature sites",
              disabled_direct > 0 && prog_ref != nullptr);
  if (!prog_ref) return;

  {
    long after_first = -1;
    Executor ex(std::move(cm.program));
    for (int rep = 0; rep < 10; ++rep) {
      const double gate = 1.0;
      const double bound = 1.2 + 0.05 * rep;
      const double scale = 0.7 + 0.04 * rep;
      ex.params_data()[0] = gate;
      ex.params_data()[1] = bound;
      ex.params_data()[2] = scale;
      double g[3] = {0.0, 0.0, 0.0};
      const double lp = ex.gradient(g);
      const double one = 0.5 * scale * bound * bound;
      expect_close("quadrature fallback lp", lp, 5.0 * one, 1e-6);
      expect_close("quadrature fallback d/dgate", g[0], 0.0, 1e-6);
      expect_close("quadrature fallback d/dbound", g[1], 5.0 * scale * bound,
                   1e-6);
      expect_close("quadrature fallback d/dscale", g[2],
                   5.0 * 0.5 * bound * bound, 1e-6);
      if (rep == 0) after_first = prog_ref.use_count();
    }
    expect_true("quadrature fallback prog.use_count stable",
                prog_ref.use_count() == after_first);
  }
  expect_true(
      "quadrature prog.use_count returns to baseline after Executor dtor",
      prog_ref.use_count() == 1);
}

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
void test_fork_after_fast_callback() {
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/ode_active_times.mir"), DataMap{});
  const stanli::OdeSpec* spec = nullptr;
  for (const stanli::ir::KernelSite* site :
       stanli::testutil::direct_sites(cm.program)) {
    if (site->opcode == OP_ODE) {
      const auto* sp = static_cast<const stanli::OdeSpec*>(site->udata.get());
      if (sp && sp->prog) {
        spec = sp;
        break;
      }
    }
  }
  expect_true("fork-cb: found ODE spec", spec && spec->prog);
  if (!spec || !spec->prog) return;

  CallbackRunner cb(spec->prog);
  const stanli::ir::CallbackLayout& L = spec->prog->callback;
  const double t = 0.25;
  std::vector<double> y((size_t)L.n_y, 0.4);
  std::vector<double> th((size_t)L.n_theta, 0.8);
  const double* xr = spec->x_r.data();
  std::vector<double> ref_val((size_t)spec->prog->n_outputs(), 0.0);
  cb.pack(t, y.data(), nullptr, th.data(), xr);
  cb.values(ref_val.data());

  const stanli::ir::FastCallbackFn fc = cb.fast();
  stanli::ir::JitPolicy policy;
  policy.apply_env();
  if (stanli::ir::jit_compiled_in() && stanli::ir::jit_available() &&
      policy.mode != stanli::ir::JitMode::Off) {
    expect_true("fork-cb: has_values under JIT", fc.has_values());
    expect_true("fork-cb: has_vjp under JIT", fc.has_vjp());
    expect_true("fork-cb: has_jac under JIT", fc.has_jac());
  }
  std::vector<double> ref_jy((size_t)(L.n_y * L.n_y), 0.0);
  std::vector<double> ref_jth((size_t)(L.n_y * std::max<int64_t>(L.n_theta, 1)),
                              0.0);
  std::vector<double> ref_f((size_t)L.n_y, 0.0);
  std::vector<double> ref_seed((size_t)L.n_y, 1.0);
  std::vector<double> ref_grad((size_t)spec->prog->n_inputs(), 0.0);

  const double* inputs[4] = {&t, y.data(), nullptr, nullptr};
  size_t n_in = 2;
  if (L.n_theta) inputs[n_in++] = th.data();
  if (L.n_xr) inputs[n_in++] = xr;
  double* cols[4] = {nullptr, ref_jy.data(),
                     L.n_theta ? ref_jth.data() : nullptr, nullptr};
  const int64_t strides[4] = {0, L.n_y, L.n_theta, 0};
  const stanli::ir::JacobianIo ref_io{inputs, ref_f.data(), cols, strides};
  cb.jacobian(ref_io);

  if (fc.has_vjp()) {
    const bool ok = CallbackRunner::call_vjp_flat(fc, inputs, ref_seed.data(),
                                                  ref_grad.data(), false);
    expect_true("fork-cb: parent vjp succeeded", ok);
  }

  const pid_t pid = fork();
  expect_true("fork-cb: fork succeeded", pid >= 0);
  if (pid == 0) {
    bool ok = true;
    // Across fork(), a previously hoisted FastCallbackFn must detect the
    // stale fork epoch and return false instead of executing stale native code.
    if (fc.has_values()) {
      std::vector<double> out(ref_val.size(), 0.0);
      ok = ok && !CallbackRunner::call_values_flat(fc, L, t, y.data(), nullptr,
                                                   th.data(), xr, out.data());
      cb.pack(t, y.data(), nullptr, th.data(), xr);
      cb.values(out.data());
      for (size_t i = 0; i < ref_val.size(); ++i)
        ok = ok && std::fabs(out[i] - ref_val[i]) <= 1e-12;
    }
    if (fc.has_vjp()) {
      std::vector<double> cg(ref_grad.size(), 0.0);
      ok = ok && !CallbackRunner::call_vjp_flat(fc, inputs, ref_seed.data(),
                                                cg.data(), false);
    }
    if (fc.has_jac()) {
      std::vector<double> cf(ref_f.size(), 0.0);
      std::vector<double> cjy(ref_jy.size(), 0.0);
      std::vector<double> cjth(ref_jth.size(), 0.0);
      double* ccols[4] = {nullptr, cjy.data(),
                          L.n_theta ? cjth.data() : nullptr, nullptr};
      const stanli::ir::JacobianIo cio{inputs, cf.data(), ccols, strides};
      // call_jac_flat falls back automatically to cb.jacobian(cio) when stale,
      // recovering valid post-fork results and refreshing fast_callback().
      CallbackRunner::call_jac_flat(fc, cio, cb);
      for (size_t i = 0; i < ref_f.size(); ++i)
        ok = ok && std::fabs(cf[i] - ref_f[i]) <= 1e-12;
      for (size_t i = 0; i < ref_jy.size(); ++i)
        ok = ok && std::fabs(cjy[i] - ref_jy[i]) <= 1e-12;
      for (size_t i = 0; i < ref_jth.size(); ++i)
        ok = ok && std::fabs(cjth[i] - ref_jth[i]) <= 1e-12;
    }
    _exit(ok ? 0 : 1);
  } else if (pid > 0) {
    int status = 0;
    waitpid(pid, &status, 0);
    expect_true("fork-cb: child detected stale fast callback and recovered",
                WIFEXITED(status) && WEXITSTATUS(status) == 0);
  }
}
#endif

}  // namespace

int main() {
  test_temporary_functor_and_bind_invariants();
  test_algebra_lifetime_and_baseline_use_count();
  test_dae_lifetime_and_gradients();
  test_ode_fallback_lifetime_and_gradients();
  test_ode_adjoint_lifetime_and_fallback();
  test_quadrature_state_fallback_lifetime_and_gradients();
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  test_fork_after_fast_callback();
#endif
  return finish("test_callback_runner_lifetime");
}
