// ODE integrator ops. The right-hand side is the model's own user-defined
// function, evaluated at runtime by its compiled StanLIR program because the
// integrator picks the times, so the body cannot be inlined at compile time.
// Everything runs on doubles: Boost odeint (RK45, CKRK) and CVODES (BDF,
// Adams) integrate the states and the forward sensitivities, with the
// right-hand side's Jacobian taken from the program (DirectRkDerivative).
// The arithmetic, steps, tolerances and checks are those of Stan Math's
// ode_*_tol_impl with the same inputs as vars, so the values and the
// derivatives are its values to the last bit.
//
// One solve per gradient, in the forward sweep, with the solution's Jacobian
// stashed for the backward one.
//
// A differentiated forward pass has to solve the states plus the active
// sensitivities rather than the plain state system: the adaptive step
// controller sees the coupled error estimate, so at the loose tolerances
// these models use a states-only solve lands on visibly different values
// (measured 3e-2 relative on lotka_volterra, whose atol is 1e-3). Since it
// pays for those sensitivities anyway, it keeps them -- the backward is then
// a matrix-vector product instead of a second solve. Which sensitivities it
// solves is Stan Math's choice for the same scalar types: one lane per y0
// element when y0 or t0 is active (an active t0 makes Stan Math's y0 a var),
// and one per theta element when theta is. An active ts adds no lane. A fully
// data-only call has no sensitivities and takes the plain double solve.
//
// The columns of t0 and ts are ode_store_sensitivities': d y(ts[n]) / d ts[n]
// is f(ts[n], y(ts[n])), and d y(ts[n]) / d t0 is -(d y(ts[n]) / d y0)
// f(t0, y0), which reads the y0 lanes.
#include "solver_common.hpp"

#include <stanli/stanlir_model_runner.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/fixed_nvector.hpp>
#include <stanli/ode.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/optable.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
// Some Stan Math headers below call these without including them.
#include <stan/math/prim/fun/eval.hpp>

#include <stan/math/prim/err/check_flag_sundials.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>

// Include only the Boost.Odeint steppers, algebras, and integrators used by
// ode.cpp, ode_ckrk.hpp, and ode_rk45.hpp, and guard out the umbrella
// <boost/numeric/odeint.hpp> that Stan Math's ode_{ckrk,rk45}.hpp include.
#include <boost/numeric/odeint/algebra/default_operations.hpp>
#include <boost/numeric/odeint/algebra/range_algebra.hpp>
#include <boost/numeric/odeint/algebra/vector_space_algebra.hpp>
#include <boost/numeric/odeint/integrate/integrate_times.hpp>
#include <boost/numeric/odeint/integrate/max_step_checker.hpp>
#include <boost/numeric/odeint/stepper/controlled_runge_kutta.hpp>
#include <boost/numeric/odeint/stepper/dense_output_runge_kutta.hpp>
#include <boost/numeric/odeint/stepper/generation/generation_controlled_runge_kutta.hpp>
#include <boost/numeric/odeint/stepper/generation/generation_dense_output_runge_kutta.hpp>
#include <boost/numeric/odeint/stepper/generation/generation_runge_kutta_cash_karp54.hpp>
#include <boost/numeric/odeint/stepper/generation/generation_runge_kutta_dopri5.hpp>
#include <boost/numeric/odeint/stepper/generation/make_controlled.hpp>
#include <boost/numeric/odeint/stepper/generation/make_dense_output.hpp>
#include <boost/numeric/odeint/stepper/runge_kutta_cash_karp54.hpp>
#include <boost/numeric/odeint/stepper/runge_kutta_dopri5.hpp>
#include <boost/numeric/odeint/util/resizer.hpp>
#include <boost/numeric/odeint/util/unit_helper.hpp>
#ifndef BOOST_NUMERIC_ODEINT_HPP_INCLUDED
#define BOOST_NUMERIC_ODEINT_HPP_INCLUDED
#endif

#include <stan/math/prim/functor/ode_ckrk.hpp>
#include <stan/math/prim/functor/ode_rk45.hpp>
#include <stan/math/prim/functor/ode_store_sensitivities.hpp>

#include <algorithm>
#include <cvodes/cvodes.h>
#include <exception>
#include <functional>
#include <limits>
#include <nvector/nvector_serial.h>
#include <optional>
#include <stdexcept>
#include <sundials/sundials_context.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <type_traits>
#include <vector>

namespace stanli {
namespace {

// The right-hand side as Stan Math's value-only RK45 and CKRK solves call
// it: f(t, y) on doubles.
struct OdeValueRhs {
  const OdeSpec* spec;
  CallbackRunner* runner = nullptr;

  Eigen::VectorXd operator()(const double& t, const Eigen::VectorXd& y,
                             std::ostream*, const std::vector<double>& theta,
                             const std::vector<double>& x_r,
                             const std::vector<int>&) const {
    if (!spec->prog) missing_callback_program("ODE function");
    Eigen::VectorXd out(static_cast<Eigen::Index>(spec->prog->n_outputs()));
    run_callback(*runner, t, y.data(), nullptr, theta.data(), x_r.data(),
                 out.data());
    return out;
  }
};
static_assert(std::is_trivially_destructible_v<OdeValueRhs>);

long checked_max_steps(const char* function_name, const double* controls,
                       int64_t fallback) {
  if (!controls) return static_cast<long>(fallback);
  const double raw = controls[2];
  stanli::checks::check_finite(function_name, "max_num_steps", raw);
  const double min_val =
      static_cast<double>(std::numeric_limits<int32_t>::min());
  const double max_val =
      static_cast<double>(std::numeric_limits<int32_t>::max());
  if (raw < min_val || raw > max_val)
    stanli::checks::throw_domain_error(
        function_name, "max_num_steps", raw,
        "is outside the supported step count range");
  return static_cast<long>(raw);
}

// The Stan function that the model called; its checks and messages use this
// name.
const char* direct_rk_function_name(const OdeSpec& spec) {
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

// Stan Math's value-only RK45 or CKRK solve (Stan Math's prim functions,
// on doubles). in = {z_init, theta} for fixed times, or {z_init, theta, t0,
// ts} when modern solve times are runtime operands; data x_r / x_i and
// tolerances live in the spec. out = N_ts * S, array-major (time outer,
// state inner), matching Stan's array[N, S] layout.
std::vector<Eigen::VectorXd> solve_values_rk(
    const OdeSpec& s, CallbackRunner* runner, const double* z0, int64_t S,
    const std::vector<double>& theta, double t0, const std::vector<double>& ts,
    const double* controls) {
  const double rtol = controls ? controls[0] : s.rtol;
  const double atol = controls ? controls[1] : s.atol;
  const long max_steps = checked_max_steps(s.legacy ? "integrate_ode" : "ode",
                                           controls, s.max_steps);
  OdeValueRhs f{&s, runner};
  const Eigen::Map<const Eigen::VectorXd> y0(z0, (Eigen::Index)S);
  // The public integrate_ode_* wrappers adapt Eigen state to std::vector for
  // every RHS call and convert the result back. Our RHS already implements
  // the Eigen convention, so call the same underlying solver implementation
  // with the legacy function name retained for validation and error messages.
  // The ode_* and ode_*_tol wrappers also call *_tol_impl and differ only in
  // the name that validation and error messages use.
  const char* name = direct_rk_function_name(s);
  if (s.solver == OdeSpec::CKRK)
    return stan::math::ode_ckrk_tol_impl(name, f, y0, t0, ts, rtol, atol,
                                         max_steps, nullptr, theta, s.x_r,
                                         s.x_i);
  return stan::math::ode_rk45_tol_impl(name, f, y0, t0, ts, rtol, atol,
                                       max_steps, nullptr, theta, s.x_r, s.x_i);
}

// Mutable storage owned by one direct solve and reused by its RK callbacks.
// OdeSpec stays immutable and can be shared by concurrent solves.
struct DirectRkTolerances {
  double atol = 0.0;
  double rtol = 0.0;
};

struct DirectRkErrorChecker {
  const DirectRkTolerances* tol = nullptr;

  template <class State, class Deriv, class Err, class Time>
  double error(const State& x_old, const Deriv& dxdt_old, Err& x_err,
               Time dt) const {
    return error(boost::numeric::odeint::range_algebra(), x_old, dxdt_old,
                 x_err, dt);
  }

  template <class Algebra, class State, class Deriv, class Err, class Time>
  double error(Algebra& algebra, const State& x_old, const Deriv& dxdt_old,
               Err& x_err, Time dt) const {
    using ops = boost::numeric::odeint::default_operations;
    using std::abs;
    algebra.for_each3(
        x_err, x_old, dxdt_old,
        ops::rel_error<double>(
            tol->atol, tol->rtol, 1.0,
            1.0 * abs(boost::numeric::odeint::get_unit_value(dt))));
    return algebra.norm_inf(x_err);
  }
};

using DirectRkCkrkBase = boost::numeric::odeint::runge_kutta_cash_karp54<
    std::vector<double>, double, std::vector<double>, double,
    boost::numeric::odeint::range_algebra,
    boost::numeric::odeint::default_operations,
    boost::numeric::odeint::initially_resizer>;
using DirectRkCkrkControlled = boost::numeric::odeint::controlled_runge_kutta<
    DirectRkCkrkBase, DirectRkErrorChecker,
    boost::numeric::odeint::default_step_adjuster<double, double>,
    boost::numeric::odeint::initially_resizer>;

struct DirectRkWorkspace {
  CallbackRunner callback;
  std::vector<double> f;
  std::vector<double> J_y;
  std::vector<double> J_theta;
  std::vector<double> state;
  std::vector<double> times;
  std::vector<double> dopri5_buf;
  std::vector<double> jac_seed;
  std::vector<double> jac_grad;
  std::vector<size_t> nz_offsets;
  std::vector<uint16_t> nz_cols;
  std::vector<double> nz_vals;
  DirectRkTolerances tol;
  std::optional<DirectRkCkrkControlled> ckrk;
  size_t ckrk_size = 0;

  DirectRkWorkspace() = default;
  DirectRkWorkspace(const DirectRkWorkspace&) = delete;
  DirectRkWorkspace& operator=(const DirectRkWorkspace&) = delete;
  DirectRkWorkspace(DirectRkWorkspace&&) = delete;
  DirectRkWorkspace& operator=(DirectRkWorkspace&&) = delete;

  void reset_steppers() {
    ckrk.reset();
    ckrk_size = 0;
  }
};

struct DirectCvodesUserData {
  const OdeSpec* spec = nullptr;
  DirectRkWorkspace* workspace = nullptr;
  ir::FastCallbackFn fast_cb;
  size_t states = 0;
  size_t theta_source = 0;
  const double* theta = nullptr;
  const double* x_r = nullptr;
  bool use_jac_cache = false;
  bool jac_cache_valid = false;
  bool jac_has_theta = false;
  double jac_t = 0.0;
  std::vector<double> jac_y;
  CallbackError cb_err;
};

struct DirectCvodesCache {
  sundials::Context sundials_context;
  DirectCvodesUserData user_data;
  void* cvodes_mem = nullptr;
  N_Vector nv_state = nullptr;
  N_Vector* nv_state_sens = nullptr;
  SUNMatrix A = nullptr;
  SUNLinearSolver LS = nullptr;
  int lmm = 0;
  sunindextype states = 0;
  int num_sens = 0;
  bool y_autodiff = false;
  bool theta_autodiff = false;
  bool initialized = false;
  bool sens_initialized = false;

  DirectCvodesCache() = default;
  DirectCvodesCache(const DirectCvodesCache&) = delete;
  DirectCvodesCache& operator=(const DirectCvodesCache&) = delete;

  void reset() {
    if (cvodes_mem) CVodeFree(&cvodes_mem);
    if (LS) {
      SUNLinSolFree(LS);
      LS = nullptr;
    }
    if (A) {
      SUNMatDestroy(A);
      A = nullptr;
    }
    if (nv_state_sens) {
      N_VDestroyVectorArray(nv_state_sens, num_sens);
      nv_state_sens = nullptr;
    }
    if (nv_state) {
      N_VDestroy_Serial(nv_state);
      nv_state = nullptr;
    }
    lmm = 0;
    states = 0;
    num_sens = 0;
    y_autodiff = false;
    theta_autodiff = false;
    initialized = false;
    sens_initialized = false;
  }

  ~DirectCvodesCache() { reset(); }
};

struct DirectRkAdapter;

struct DirectArkodeUserData {
  const DirectRkAdapter* adapter = nullptr;
  CallbackError cb_err;
};

struct DirectArkodeCache {
  std::optional<sundials::Context> sundials_context;
  DirectArkodeUserData user_data;
  void* arkode_mem = nullptr;
  N_Vector nv_state = nullptr;
  size_t size = 0;
  ARKODE_ERKTableID table = ARKODE_ERK_NONE;
  bool dense_output = false;
  double rtol = 0.0;
  double atol = 0.0;
  long max_steps = 0;
  bool initialized = false;
  std::vector<double> fast_buf;

  DirectArkodeCache() = default;
  DirectArkodeCache(const DirectArkodeCache&) = delete;
  DirectArkodeCache& operator=(const DirectArkodeCache&) = delete;

  void reset() {
    if (arkode_mem) ERKStepFree(&arkode_mem);
    if (nv_state) {
      N_VDestroy_Serial(nv_state);
      nv_state = nullptr;
    }
    user_data = {};
    size = 0;
    table = ARKODE_ERK_NONE;
    dense_output = false;
    rtol = 0.0;
    atol = 0.0;
    max_steps = 0;
    initialized = false;
  }

  ~DirectArkodeCache() { reset(); }
};

struct OdeState : KernelState {
  DirectRkWorkspace direct_rk;
  DirectCvodesCache direct_cvodes;
  DirectArkodeCache direct_arkode;
  CallbackRunner fallback_runner;
  std::vector<double> dyn_scratch;
  int64_t dyn_hdr_len = 0;
  int64_t dyn_theta_len = 0;
};

KernelState* make_ode_state(const KernelShape&) { return new OdeState(); }

// Evaluate f, J_y and (when needed) J_theta: one forward of the compiled
// right-hand side, then its Jacobian rows. When the program rounds exactly
// as a var evaluation does (exact_direct_callback, spec.direct_rk) and the
// lowering left the direct Jacobian on, the program's own Jacobian gives
// them; otherwise one reverse sweep per output with a unit seed
// (CallbackRunner::jacobian_rows), which is how Stan Math's var evaluation
// took each row, with each derivative read as a var's adjoint is (0 plus
// the sweep's value).
template <bool ThetaAutodiff>
ir::JacobianIo make_jac_io(const ir::CallbackLayout& L, double& t,
                           const double* y, const double* theta,
                           const double* x_r, size_t states,
                           size_t theta_source, double* f_out, double* jy_out,
                           double* jth_out, const double* inputs[4],
                           double* cols[4], int64_t stride[4]) {
  const size_t n_th = static_cast<size_t>(L.n_theta);
  inputs[0] = &t;
  inputs[1] = y;
  inputs[2] = nullptr;
  inputs[3] = nullptr;
  size_t n_inputs = 2;
  if (n_th) inputs[n_inputs++] = theta;
  if (L.n_xr) inputs[n_inputs++] = x_r;
  cols[0] = nullptr;
  cols[1] = jy_out;
  cols[2] = nullptr;
  cols[3] = nullptr;
  stride[0] = 0;
  stride[1] = static_cast<int64_t>(states);
  stride[2] = static_cast<int64_t>(theta_source);
  stride[3] = 0;
  if constexpr (ThetaAutodiff) {
    if (n_th) cols[2] = jth_out;
  }
  return ir::JacobianIo{inputs, f_out, cols, stride};
}

inline void eval_rhs_values(CallbackRunner& cb, const ir::FastCallbackFn& fast,
                            const ir::CallbackLayout& layout, double t,
                            const double* y, const double* theta,
                            const double* x_r, double* out) {
  if (!CallbackRunner::call_values_flat(fast, layout, t, y, nullptr, theta, x_r,
                                        out))
    run_callback(cb, t, y, nullptr, theta, x_r, out);
}

template <bool YAutodiff, bool ThetaAutodiff>
inline void store_ode_state(KernelCtx& ctx, const double* state,
                            size_t time_index, size_t states,
                            size_t theta_source, size_t y_lanes, size_t width) {
  for (size_t output_state = 0; output_state < states; ++output_state) {
    const size_t output = time_index * states + output_state;
    ctx.out.data[output] = state[output_state];
    if constexpr (YAutodiff)
      for (size_t lane = 0; lane < states; ++lane)
        ctx.scratch[output * width + lane] =
            state[states + states * lane + output_state];
    if constexpr (ThetaAutodiff)
      for (size_t lane = 0; lane < theta_source; ++lane)
        ctx.scratch[output * width + states + lane] =
            state[states + states * y_lanes + states * lane + output_state];
  }
}

class DirectRkDerivative {
 public:
  DirectRkDerivative(const OdeSpec& spec, size_t theta_source,
                     DirectRkWorkspace& workspace,
                     const ir::FastCallbackFn& fast_cb = ir::FastCallbackFn{})
      : program_(*spec.prog),
        exact_(spec.direct_rk_enabled && spec.direct_rk != nullptr),
        theta_source_(theta_source),
        workspace_(workspace),
        fast_cb_(fast_cb) {
    if (!workspace_.callback) workspace_.callback.reset(spec.prog);
  }

  template <bool ThetaAutodiff, bool NeedF = true>
  void evaluate(double t, const double* y, const double* theta,
                const double* x_r) {
    const ir::CallbackLayout& L = program_.callback;
    const size_t n_y = (size_t)L.n_y;
    const size_t n_th = (size_t)L.n_theta;
    if (workspace_.f.size() != n_y) workspace_.f.resize(n_y);
    if (workspace_.J_y.size() != n_y * n_y) workspace_.J_y.resize(n_y * n_y);
    if constexpr (ThetaAutodiff) {
      if (workspace_.J_theta.size() != n_y * theta_source_)
        workspace_.J_theta.assign(n_y * theta_source_, 0.0);
    }
    if (!exact_) {
      double* jy = workspace_.J_y.data();
      double* jth = workspace_.J_theta.data();
      const size_t stride = theta_source_;
      if constexpr (!NeedF) {
        if (L.dyn_args.empty() && fast_cb_.has_vjp()) {
          const double* inputs[4] = {&t, y, nullptr, nullptr};
          size_t n_in = 2;
          if (n_th) inputs[n_in++] = theta;
          if (L.n_xr) inputs[n_in++] = x_r;
          const size_t grad_len = 1 + n_y + n_th + static_cast<size_t>(L.n_xr);
          workspace_.jac_seed.assign(n_y, 0.0);
          if (workspace_.jac_grad.size() != grad_len)
            workspace_.jac_grad.resize(grad_len);
          bool all_ok = true;
          for (size_t r = 0; r < n_y; ++r) {
            struct SeedGuard {
              double& s;
              ~SeedGuard() { s = 0.0; }
            } seed_guard{workspace_.jac_seed[r]};
            workspace_.jac_seed[r] = 1.0;
            const bool ok = CallbackRunner::call_vjp_flat(
                fast_cb_, inputs, workspace_.jac_seed.data(),
                workspace_.jac_grad.data(), /*reuse_fwd=*/r > 0);
            if (!ok) {
              all_ok = false;
              break;
            }
            const double* g = workspace_.jac_grad.data();
            for (size_t c = 0; c < n_y; ++c) jy[r * n_y + c] = 0.0 + g[1 + c];
            if constexpr (ThetaAutodiff) {
              for (size_t c = 0; c < n_th; ++c)
                jth[r * stride + c] = 0.0 + g[1 + n_y + c];
            }
          }
          if (all_ok) return;
        }
      }
      workspace_.callback.pack(t, y, nullptr, theta, x_r);
      workspace_.callback.jacobian_rows(
          workspace_.f.data(), [&](size_t r, const double* g) {
            for (size_t c = 0; c < n_y; ++c) jy[r * n_y + c] = 0.0 + g[1 + c];
            if constexpr (ThetaAutodiff) {
              for (size_t c = 0; c < n_th; ++c)
                jth[r * stride + c] = 0.0 + g[1 + n_y + c];
              if (!L.dyn_args.empty()) {
                for (size_t c = 0;
                     c < workspace_.callback.dyn_grad_buf.size() &&
                     n_th + c < stride;
                     ++c)
                  jth[r * stride + n_th + c] =
                      0.0 + workspace_.callback.dyn_grad_buf[c];
              }
            }
          });
      return;
    }
    const double* inputs[4];
    double* cols[4];
    int64_t stride[4];
    const ir::JacobianIo io = make_jac_io<ThetaAutodiff>(
        L, t, y, theta, x_r, n_y, theta_source_, workspace_.f.data(),
        workspace_.J_y.data(), workspace_.J_theta.data(), inputs, cols, stride);
    if (fast_cb_.has_jac())
      CallbackRunner::call_jac_flat(fast_cb_, io, workspace_.callback);
    else
      workspace_.callback.jacobian(io);
  }

 private:
  const ir::StanLirProgram& program_;
  bool exact_;
  size_t theta_source_;
  DirectRkWorkspace& workspace_;
  ir::FastCallbackFn fast_cb_;
};

// Left-to-right dot product base + sum_i s_in[i] * jy_row[i], matching
// Stan Math's coupled sensitivity RHS grouping to the last bit.
inline double sens_rhs_dot(const double* jy_row, const double* s_in, size_t n,
                           double base) {
  double deriv = base;
  for (size_t input = 0; input < n; ++input)
    deriv += s_in[input] * jy_row[input];
  return deriv;
}

inline void build_jy_nz(const double* jy, size_t n,
                        std::vector<size_t>& offsets,
                        std::vector<uint16_t>& cols,
                        std::vector<double>& vals) {
  offsets.resize(n + 1);
  cols.clear();
  vals.clear();
  for (size_t r = 0; r < n; ++r) {
    offsets[r] = cols.size();
    const double* row = jy + r * n;
    for (size_t c = 0; c < n; ++c) {
      const double v = row[c];
      if (v != 0.0) {
        cols.push_back(static_cast<uint16_t>(c));
        vals.push_back(v);
      }
    }
  }
  offsets[n] = cols.size();
}

inline bool all_finite(const double* v, size_t n) {
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += v[i];
  return std::isfinite(sum);
}

inline double sens_rhs_dot_sparse(const double* s_in, const uint16_t* nz_cols,
                                  const double* nz_vals, size_t nz_count,
                                  double base) {
  double deriv = base;
  for (size_t k = 0; k < nz_count; ++k) deriv += s_in[nz_cols[k]] * nz_vals[k];
  return 0.0 + deriv;
}

inline bool ode_bits_equal(double a, double b) noexcept {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub;
}

inline bool ode_doubles_bits_equal(const double* a, const double* b,
                                   size_t n) noexcept {
  for (size_t i = 0; i < n; ++i)
    if (!ode_bits_equal(a[i], b[i])) return false;
  return true;
}

// The state layout and arithmetic grouping are the pinned Stan Math coupled
// system's: base states, one S-vector per active y0 lane, then one per active
// theta lane. In particular the parameter lane starts with J_theta and adds
// the J_y product left-to-right, which is observable in the last bit.
template <bool YAutodiff, bool ThetaAutodiff>
class DirectRkSystem {
 public:
  DirectRkSystem(const OdeSpec& spec, size_t states, size_t theta_source,
                 const double* theta, DirectRkWorkspace& workspace,
                 const ir::FastCallbackFn& fast_cb)
      : derivative_(spec, theta_source, workspace, fast_cb),
        layout_(spec.prog->callback),
        exact_(spec.direct_rk_enabled && spec.direct_rk != nullptr),
        states_(states),
        theta_source_(theta_source),
        theta_(theta),
        x_r_(spec.x_r.data()),
        workspace_(workspace),
        fast_cb_(fast_cb) {}

  void operator()(const std::vector<double>& z, std::vector<double>& dz,
                  double t) const {
    const size_t expected = expected_size();
    if (z.size() != expected)
      throw std::runtime_error("coupled RK state has unexpected size");
    if (dz.size() != expected) dz.resize(expected);
    eval_raw(z.data(), dz.data(), t);
  }

  size_t expected_size() const {
    const size_t y_lanes = YAutodiff ? states_ : 0;
    const size_t theta_lanes = ThetaAutodiff ? theta_source_ : 0;
    return states_ * (1 + y_lanes + theta_lanes);
  }

  void eval_raw(const double* z, double* dz, double t) const {
    const size_t y_lanes = YAutodiff ? states_ : 0;
    if constexpr (!YAutodiff && !ThetaAutodiff) {
      // Stan Math's double system: f alone, on doubles.
      eval_rhs_values(workspace_.callback, fast_cb_, layout_, t, z, theta_,
                      x_r_, dz);
      return;
    }

    const size_t states = states_;
    const size_t theta_source = theta_source_;
    double f_s[4];
    double jy_s[16];
    double jth_s[24];
    const double* f = nullptr;
    const double* jy = nullptr;
    const double* jth = nullptr;
    if (exact_ && fast_cb_.has_jac() && states <= 16 &&
        (!ThetaAutodiff || theta_source <= 32)) {
      const double* inputs[4];
      double* cols[4];
      int64_t stride[4];
      double* f_dst = f_s;
      double* jy_dst = jy_s;
      double* jth_dst = jth_s;
      if (states > 4 || (ThetaAutodiff && theta_source > 6)) {
        if (workspace_.f.size() != states) workspace_.f.resize(states);
        if (workspace_.J_y.size() != states * states)
          workspace_.J_y.resize(states * states);
        f_dst = workspace_.f.data();
        jy_dst = workspace_.J_y.data();
        if constexpr (ThetaAutodiff) {
          if (workspace_.J_theta.size() != states * theta_source)
            workspace_.J_theta.assign(states * theta_source, 0.0);
          else if (static_cast<size_t>(layout_.n_theta) < theta_source)
            std::fill_n(workspace_.J_theta.data(), states * theta_source, 0.0);
          jth_dst = workspace_.J_theta.data();
        }
      } else if constexpr (ThetaAutodiff) {
        if (static_cast<size_t>(layout_.n_theta) < theta_source)
          std::fill_n(jth_s, states * theta_source, 0.0);
      }
      const ir::JacobianIo io = make_jac_io<ThetaAutodiff>(
          layout_, t, z, theta_, x_r_, states, theta_source, f_dst, jy_dst,
          jth_dst, inputs, cols, stride);
      CallbackRunner::call_jac_flat(fast_cb_, io, workspace_.callback);
      f = f_dst;
      jy = jy_dst;
      jth = jth_dst;
    } else {
      derivative_.template evaluate<ThetaAutodiff>(t, z, theta_, x_r_);
      f = workspace_.f.data();
      jy = workspace_.J_y.data();
      jth = ThetaAutodiff ? workspace_.J_theta.data() : nullptr;
    }
    auto emit_fixed_states = [&](auto s_tag) {
      constexpr size_t S = decltype(s_tag)::value;
      double jy_r[S * S];
      for (size_t i = 0; i < S; ++i) dz[i] = f[i];
      for (size_t i = 0; i < S * S; ++i) jy_r[i] = jy[i];
      auto fill_lanes = [&](size_t first_lane, size_t count, auto base_fn) {
        for (size_t lane = 0; lane < count; ++lane) {
          const size_t off = S + S * (first_lane + lane);
          for (size_t out = 0; out < S; ++out)
            dz[off + out] =
                sens_rhs_dot(jy_r + out * S, z + off, S, base_fn(out, lane));
        }
      };
      if constexpr (YAutodiff)
        fill_lanes(0, S, [](size_t, size_t) { return 0.0; });
      if constexpr (ThetaAutodiff)
        fill_lanes(y_lanes, theta_source, [&](size_t out, size_t lane) {
          return jth[out * theta_source + lane];
        });
    };
    switch (states) {
      case 1:
        emit_fixed_states(std::integral_constant<size_t, 1>{});
        return;
      case 2:
        emit_fixed_states(std::integral_constant<size_t, 2>{});
        return;
      case 3:
        emit_fixed_states(std::integral_constant<size_t, 3>{});
        return;
      case 4:
        emit_fixed_states(std::integral_constant<size_t, 4>{});
        return;
      default:
        break;
    }
    for (size_t i = 0; i < states; ++i) dz[i] = f[i];
    if (states <= 65536) {
      build_jy_nz(jy, states, workspace_.nz_offsets, workspace_.nz_cols,
                  workspace_.nz_vals);
      const bool dense_fallback =
          workspace_.nz_cols.size() * 2 >= states * states;
      if (!dense_fallback) {
        const size_t* offs = workspace_.nz_offsets.data();
        const uint16_t* cols = workspace_.nz_cols.data();
        const double* vals = workspace_.nz_vals.data();
        if constexpr (YAutodiff) {
          for (size_t lane = 0; lane < states; ++lane) {
            const size_t off = states + states * lane;
            const double* s_in = z + off;
            double* s_out = dz + off;
            if (all_finite(s_in, states)) {
              for (size_t out = 0; out < states; ++out)
                s_out[out] = sens_rhs_dot_sparse(
                    s_in, cols + offs[out], vals + offs[out],
                    offs[out + 1] - offs[out], 0.0);
            } else {
              for (size_t out = 0; out < states; ++out)
                s_out[out] = sens_rhs_dot(jy + out * states, s_in, states, 0.0);
            }
          }
        }
        if constexpr (ThetaAutodiff) {
          for (size_t lane = 0; lane < theta_source; ++lane) {
            const size_t off = states + states * (y_lanes + lane);
            const double* s_in = z + off;
            double* s_out = dz + off;
            if (all_finite(s_in, states)) {
              for (size_t out = 0; out < states; ++out)
                s_out[out] = sens_rhs_dot_sparse(
                    s_in, cols + offs[out], vals + offs[out],
                    offs[out + 1] - offs[out], jth[out * theta_source + lane]);
            } else {
              for (size_t out = 0; out < states; ++out)
                s_out[out] = sens_rhs_dot(jy + out * states, s_in, states,
                                          jth[out * theta_source + lane]);
            }
          }
        }
        return;
      }
    }
    for (size_t output = 0; output < states; ++output) {
      const double* jy_row = jy + output * states;
      if constexpr (YAutodiff) {
        for (size_t lane = 0; lane < states; ++lane) {
          const size_t off = states + states * lane;
          dz[off + output] = sens_rhs_dot(jy_row, z + off, states, 0.0);
        }
      }
      if constexpr (ThetaAutodiff) {
        for (size_t lane = 0; lane < theta_source; ++lane) {
          const size_t off = states + states * (y_lanes + lane);
          dz[off + output] = sens_rhs_dot(jy_row, z + off, states,
                                          jth[output * theta_source + lane]);
        }
      }
    }
  }

 private:
  mutable DirectRkDerivative derivative_;
  ir::CallbackLayout layout_;
  bool exact_;
  size_t states_;
  size_t theta_source_;
  const double* theta_;
  const double* x_r_;
  DirectRkWorkspace& workspace_;
  ir::FastCallbackFn fast_cb_;
};

void validate_direct_rk(const char* function_name, const OdeSpec& spec,
                        const double* y0, size_t states, const double* theta,
                        size_t theta_source, double t0, const double* ts_values,
                        size_t n_ts, double rtol, double atol,
                        int64_t max_steps) {
  const Eigen::Map<const Eigen::VectorXd> y0_map(y0, (Eigen::Index)states);
  const Eigen::Map<const Eigen::VectorXd> theta_map(theta,
                                                    (Eigen::Index)theta_source);
  const Eigen::Map<const Eigen::VectorXd> ts_map(ts_values, (Eigen::Index)n_ts);
  stanli::checks::check_finite(function_name, "initial state", y0_map);
  stanli::checks::check_finite(function_name, "initial time", t0);
  stanli::checks::check_finite(function_name, "times", ts_map);
  stanli::checks::check_finite(function_name, "ode parameters and data",
                               theta_map);
  stanli::checks::check_finite(function_name, "ode parameters and data",
                               spec.x_r);
  stanli::checks::check_finite(function_name, "ode parameters and data",
                               spec.x_i);
  stanli::checks::check_nonzero_size(function_name, "initial state", y0_map);
  stanli::checks::check_nonzero_size(function_name, "times", ts_map);
  stanli::checks::check_sorted(function_name, "times", ts_map);
  stanli::checks::check_less(function_name, "initial time", t0, ts_values[0]);
  stanli::checks::check_positive_finite(function_name, "relative_tolerance",
                                        rtol);
  stanli::checks::check_positive_finite(function_name, "absolute_tolerance",
                                        atol);
  stanli::checks::check_positive(function_name, "max_num_steps", max_steps);
}

// The call's sizes against the program's layout, after Stan Math's own
// checks of the arguments. A right-hand side of the wrong length raises
// Stan Math's error (coupled_ode_system for RK45 and CKRK,
// cvodes_integrator for BDF and Adams); anything else is an inconsistent
// lowering.
void check_direct_layout(const KernelCtx& ctx, const OdeSpec& spec, size_t n_ts,
                         size_t width, size_t lane_count) {
  const ir::CallbackLayout& layout = spec.prog->callback;
  const size_t states = (size_t)ctx.in[0].len;
  const size_t theta_source = (size_t)ctx.in[1].len;
  const bool cvodes =
      spec.solver == OdeSpec::BDF || spec.solver == OdeSpec::ADAMS;
  stanli::checks::check_size_match(
      cvodes ? "cvodes_integrator" : "coupled_ode_system", "dy_dt",
      (size_t)spec.prog->n_outputs(), "states", states);
  if ((size_t)layout.n_y != states || (size_t)layout.n_theta > theta_source ||
      (size_t)layout.n_xr != spec.x_r.size())
    throw std::logic_error("ODE right-hand side program and call disagree");
  const size_t max = std::numeric_limits<size_t>::max();
  if ((n_ts != 0 && states > max / n_ts) || states > max / lane_count ||
      (size_t)ctx.out.len > max / std::max<size_t>(1, width))
    throw std::length_error("ODE solve is too large");
  if ((size_t)ctx.out.len != n_ts * states)
    throw std::runtime_error("OP_ODE output shape does not match solve times");
}

struct DirectSolveSetup {
  size_t states;
  size_t theta_source;
  size_t y_lanes;
  size_t num_sens;
  const char* function_name;
  double rtol;
  double atol;
  long max_steps;
};

// Checks the call as Stan Math does, and sets up the coupled state: the
// states, then one S-vector per y0 lane (the identity), then one per theta
// lane (zero). With `jacobian`, zeroes the Jacobian rows in scratch.
template <bool YAutodiff, bool ThetaAutodiff>
DirectSolveSetup prepare_direct_solve(KernelCtx& ctx, const OdeSpec& spec,
                                      double t0, const double* ts_values,
                                      size_t n_ts, size_t width,
                                      const double* controls, bool jacobian,
                                      DirectRkWorkspace& workspace) {
  const size_t states = static_cast<size_t>(ctx.in[0].len);
  const size_t theta_source = static_cast<size_t>(ctx.in[1].len);
  const size_t y_lanes = YAutodiff ? states : 0;
  const size_t theta_lanes = ThetaAutodiff ? theta_source : 0;
  const size_t num_sens = y_lanes + theta_lanes;
  const size_t coupled_size = states * (1 + num_sens);
  const char* function_name = direct_rk_function_name(spec);
  const double rtol = controls ? controls[0] : spec.rtol;
  const double atol = controls ? controls[1] : spec.atol;
  const long max_steps =
      checked_max_steps(function_name, controls, spec.max_steps);
  validate_direct_rk(function_name, spec, ctx.in[0].data, states,
                     ctx.in[1].data, theta_source, t0, ts_values, n_ts, rtol,
                     atol, max_steps);
  check_direct_layout(ctx, spec, n_ts, width, 1 + num_sens);
  workspace.state.assign(coupled_size, 0.0);
  for (size_t i = 0; i < states; ++i) workspace.state[i] = ctx.in[0].data[i];
  if constexpr (YAutodiff)
    for (size_t i = 0; i < states; ++i)
      workspace.state[states + states * i + i] = 1.0;
  if (jacobian)
    std::fill(ctx.scratch,
              ctx.scratch + static_cast<size_t>(ctx.out.len) * width, 0.0);
  return DirectSolveSetup{states,        theta_source, y_lanes, num_sens,
                          function_name, rtol,         atol,    max_steps};
}

// Contiguous flat-buffer Dormand-Prince 5(4) dense-output integrator matching
// Boost.Odeint's runge_kutta_dopri5 + controlled_runge_kutta +
// dense_output_runge_kutta + integrate_times arithmetic and control flow
// bit-for-bit without instantiating a per-(S, P, K) Boost.Odeint template
// grid. Uses stack storage for small coupled systems (K <= 24) and reuses
// workspace.dopri5_buf for larger ones.
template <size_t FixedN, class Rhs, class ObserveRaw>
void integrate_dopri5_impl(size_t n_arg, const double* y0,
                           const std::vector<double>& times, double atol,
                           double rtol, int64_t max_steps,
                           std::vector<double>& heap_buf, const Rhs& rhs,
                           const ObserveRaw& observe_raw) {
  const size_t n = FixedN ? FixedN : n_arg;
  using boost::numeric::odeint::no_progress_error;
  using boost::numeric::odeint::step_adjustment_error;
  using boost::numeric::odeint::detail::less_eq_with_sign;

  constexpr size_t kNumBufs = 10;
  constexpr size_t kStackMaxN = FixedN ? FixedN : 24;
  double stack_buf[kNumBufs * kStackMaxN];
  double* base = nullptr;
  if constexpr (FixedN != 0) {
    base = stack_buf;
  } else if (n <= kStackMaxN) {
    base = stack_buf;
  } else {
    const size_t need = kNumBufs * n;
    if (heap_buf.size() < need) heap_buf.resize(need);
    base = heap_buf.data();
  }
  double* x1 = base + 0 * n;
  double* x2 = base + 1 * n;
  double* d1 = base + 2 * n;
  double* d2 = base + 3 * n;
  double* x_tmp = base + 4 * n;
  double* k2 = base + 5 * n;
  double* k3 = base + 6 * n;
  double* k4 = base + 7 * n;
  double* k5 = base + 8 * n;
  double* k6 = base + 9 * n;

  constexpr double a2 = 1.0 / 5.0;
  constexpr double a3 = 3.0 / 10.0;
  constexpr double a4 = 4.0 / 5.0;
  constexpr double a5 = 8.0 / 9.0;

  constexpr double b21 = 1.0 / 5.0;
  constexpr double b31 = 3.0 / 40.0;
  constexpr double b32 = 9.0 / 40.0;
  constexpr double b41 = 44.0 / 45.0;
  constexpr double b42 = -56.0 / 15.0;
  constexpr double b43 = 32.0 / 9.0;
  constexpr double b51 = 19372.0 / 6561.0;
  constexpr double b52 = -25360.0 / 2187.0;
  constexpr double b53 = 64448.0 / 6561.0;
  constexpr double b54 = -212.0 / 729.0;
  constexpr double b61 = 9017.0 / 3168.0;
  constexpr double b62 = -355.0 / 33.0;
  constexpr double b63 = 46732.0 / 5247.0;
  constexpr double b64 = 49.0 / 176.0;
  constexpr double b65 = -5103.0 / 18656.0;

  constexpr double c1 = 35.0 / 384.0;
  constexpr double c3 = 500.0 / 1113.0;
  constexpr double c4 = 125.0 / 192.0;
  constexpr double c5 = -2187.0 / 6784.0;
  constexpr double c6 = 11.0 / 84.0;

  constexpr double dc1 = c1 - 5179.0 / 57600.0;
  constexpr double dc3 = c3 - 7571.0 / 16695.0;
  constexpr double dc4 = c4 - 393.0 / 640.0;
  constexpr double dc5 = c5 - (-92097.0) / 339200.0;
  constexpr double dc6 = c6 - 187.0 / 2100.0;
  constexpr double dc7 = -1.0 / 40.0;

  const size_t n_times = times.size();
  if (n_times == 0) return;
  const double last_t = times[n_times - 1];

  bool cur_x1 = true;
  bool deriv_init = false;
  double t = times[0];
  double t_old = 0.0;
  double dt = 0.1;
  std::copy_n(y0, n, x1);
  observe_raw(y0);

  size_t ti = 1;
  int64_t step_count = 0;

  while (ti < n_times) {
    while (ti < n_times && less_eq_with_sign(times[ti], t, dt)) {
      const double* x_old = cur_x1 ? x2 : x1;
      const double* d_old = cur_x1 ? d2 : d1;
      const double* d_new = cur_x1 ? d1 : d2;
      const double h = t - t_old;
      const double theta = (times[ti] - t_old) / h;
      const double X1 =
          5.0 * (2558722523.0 - 31403016.0 * theta) / 11282082432.0;
      const double X3 =
          100.0 * (882725551.0 - 15701508.0 * theta) / 32700410799.0;
      const double X4 =
          25.0 * (443332067.0 - 31403016.0 * theta) / 1880347072.0;
      const double X5 =
          32805.0 * (23143187.0 - 3489224.0 * theta) / 199316789632.0;
      const double X6 = 55.0 * (29972135.0 - 7076736.0 * theta) / 822651844.0;
      const double X7 = 10.0 * (7414447.0 - 829305.0 * theta) / 29380423.0;
      const double theta_m_1 = theta - 1.0;
      const double theta_sq = theta * theta;
      const double A = theta_sq * (3.0 - 2.0 * theta);
      const double B = theta_sq * theta_m_1;
      const double C = theta_sq * theta_m_1 * theta_m_1;
      const double D = theta * theta_m_1 * theta_m_1;
      const double h1 = h * (A * c1 - C * X1 + D);
      const double h3 = h * (A * c3 + C * X3);
      const double h4 = h * (A * c4 - C * X4);
      const double h5 = h * (A * c5 + C * X5);
      const double h6 = h * (A * c6 - C * X6);
      const double h7 = h * (B + C * X7);
      for (size_t i = 0; i < n; ++i) {
        x_tmp[i] = 1.0 * x_old[i] + h1 * d_old[i] + h3 * k3[i] + h4 * k4[i] +
                   h5 * k5[i] + h6 * k6[i] + h7 * d_new[i];
      }
      observe_raw(x_tmp);
      step_count = 0;
      ++ti;
    }
    if (ti >= n_times) break;

    if (!less_eq_with_sign(t + dt, last_t, dt)) {
      dt = last_t - t;
      deriv_init = false;
    }
    if (step_count++ >= max_steps)
      throw no_progress_error("Max number of iterations exceeded.");

    double* x_cur = cur_x1 ? x1 : x2;
    double* d_cur = cur_x1 ? d1 : d2;
    double* x_out = cur_x1 ? x2 : x1;
    double* d_out = cur_x1 ? d2 : d1;

    if (!deriv_init) {
      rhs.eval_raw(x_cur, d_cur, t);
      deriv_init = true;
    }
    t_old = t;
    int failed_steps = 0;
    for (;;) {
      const double db21 = dt * b21;
      for (size_t i = 0; i < n; ++i)
        x_tmp[i] = 1.0 * x_cur[i] + db21 * d_cur[i];
      rhs.eval_raw(x_tmp, k2, t + dt * a2);

      const double db31 = dt * b31, db32 = dt * b32;
      for (size_t i = 0; i < n; ++i)
        x_tmp[i] = 1.0 * x_cur[i] + db31 * d_cur[i] + db32 * k2[i];
      rhs.eval_raw(x_tmp, k3, t + dt * a3);

      const double db41 = dt * b41, db42 = dt * b42, db43 = dt * b43;
      for (size_t i = 0; i < n; ++i)
        x_tmp[i] =
            1.0 * x_cur[i] + db41 * d_cur[i] + db42 * k2[i] + db43 * k3[i];
      rhs.eval_raw(x_tmp, k4, t + dt * a4);

      const double db51 = dt * b51, db52 = dt * b52, db53 = dt * b53,
                   db54 = dt * b54;
      for (size_t i = 0; i < n; ++i)
        x_tmp[i] = 1.0 * x_cur[i] + db51 * d_cur[i] + db52 * k2[i] +
                   db53 * k3[i] + db54 * k4[i];
      rhs.eval_raw(x_tmp, k5, t + dt * a5);

      const double db61 = dt * b61, db62 = dt * b62, db63 = dt * b63,
                   db64 = dt * b64, db65 = dt * b65;
      for (size_t i = 0; i < n; ++i)
        x_tmp[i] = 1.0 * x_cur[i] + db61 * d_cur[i] + db62 * k2[i] +
                   db63 * k3[i] + db64 * k4[i] + db65 * k5[i];
      rhs.eval_raw(x_tmp, k6, t + dt);

      const double dc1_s = dt * c1, dc3_s = dt * c3, dc4_s = dt * c4,
                   dc5_s = dt * c5, dc6_s = dt * c6;
      for (size_t i = 0; i < n; ++i)
        x_out[i] = 1.0 * x_cur[i] + dc1_s * d_cur[i] + dc3_s * k3[i] +
                   dc4_s * k4[i] + dc5_s * k5[i] + dc6_s * k6[i];
      rhs.eval_raw(x_out, d_out, t + dt);

      const double e1 = dt * dc1, e3 = dt * dc3, e4 = dt * dc4, e5 = dt * dc5,
                   e6 = dt * dc6, e7 = dt * dc7;
      const double abs_dt = 1.0 * std::abs(dt);
      double max_rel_err = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const double err = e1 * d_cur[i] + e3 * k3[i] + e4 * k4[i] +
                           e5 * k5[i] + e6 * k6[i] + e7 * d_out[i];
        const double scaled =
            std::abs(err) / (atol + rtol * (1.0 * std::abs(x_cur[i]) +
                                            abs_dt * std::abs(d_cur[i])));
        if (scaled > max_rel_err) max_rel_err = scaled;
      }

      if (max_rel_err > 1.0) {
        dt *= std::max(0.9 * std::pow(max_rel_err, -1.0 / 3.0), 0.2);
        if (failed_steps++ >= 500)
          throw step_adjustment_error(
              "Max number of iterations exceeded (500). A new step size was "
              "not found.");
        continue;
      }
      t += dt;
      if (max_rel_err < 0.5) {
        constexpr double kMinErr = 1.0 / 3125.0;  // pow(5.0, -5)
        const double clamped = std::max(kMinErr, max_rel_err);
        dt *= 0.9 * std::pow(clamped, -1.0 / 5.0);
      }
      break;
    }
    cur_x1 = !cur_x1;
  }
}

struct DirectRkAdapter {
  void* rhs_ctx;
  void (*eval)(void*, const double*, double*, double);
  size_t state_size;
  void* obs_ctx;
  void (*observe)(void*, const double*);

  void eval_raw(const double* z, double* dz, double t) const {
    eval(rhs_ctx, z, dz, t);
  }
  void operator()(const std::vector<double>& z, std::vector<double>& dz,
                  double t) const {
    if (z.size() != state_size)
      throw std::runtime_error("coupled RK state has unexpected size");
    if (dz.size() != state_size) dz.resize(state_size);
    eval(rhs_ctx, z.data(), dz.data(), t);
  }
  void operator()(const double* state) const { observe(obs_ctx, state); }
  void operator()(const std::vector<double>& state, double) const {
    observe(obs_ctx, state.data());
  }
};

realtype direct_arkode_max_norm(N_Vector x, N_Vector w) {
  const realtype* xp = NV_DATA_S(x);
  const realtype* wp = NV_DATA_S(w);
  const sunindextype n = NV_LENGTH_S(x);
  realtype mx = 0.0;
  for (sunindextype i = 0; i < n; ++i) {
    const realtype v = std::abs(xp[i] * wp[i]);
    if (std::isnan(v)) return v;
    if (v > mx) mx = v;
  }
  return mx;
}

int direct_arkode_rhs(realtype t, N_Vector y, N_Vector ydot, void* user_data) {
  auto* self = static_cast<DirectArkodeUserData*>(user_data);
  return self->cb_err.guard(
      [&] { self->adapter->eval_raw(NV_DATA_S(y), NV_DATA_S(ydot), t); });
}

// Inlined, zero-allocation fast path matching SUNDIALS 6.1.1 ARKODE ERKStep
// (DORMAND_PRINCE_7_4_5 with quartic Hermite dense output — matching
// arkode_erkstep.c:581 degree -(q-1) = -4 — and CASH_KARP_6_4_5
// with tstop = t_final, ARK_ADAPT_I, init_step = 0.1, max-norm error test).
// Returns false on error/edge conditions so caller falls back to SUNDIALS
// ERKStep for identical diagnostics and failure handling.
bool try_run_arkode_erk_fast(const OdeSpec& spec, const DirectSolveSetup& setup,
                             DirectRkWorkspace& workspace,
                             DirectArkodeCache& cache,
                             const DirectRkAdapter& adapter, size_t n_ts,
                             size_t& time_index) {
  const size_t n = workspace.state.size();
  if (n == 0 || n_ts == 0) return false;
  const bool is_ckrk = spec.solver == OdeSpec::CKRK;
  const bool dense_output = !is_ckrk;
  const double rtol = setup.rtol;
  const double atol = setup.atol;
  const long max_steps = static_cast<long>(setup.max_steps);
  if (!(rtol > 0.0) || !(atol > 0.0) || max_steps <= 0) return false;
  for (size_t k = 0; k < n_ts; ++k) {
    if (workspace.times[k + 1] < workspace.times[k]) return false;
  }

  // Exact constants from SUNDIALS 6.1.1 arkode_impl.h / arkode_adapt_impl.h.
  constexpr double kSafety = 0.9;
  constexpr double kMaxGrowth = 4.5;
  constexpr double kMinReduction = 0.2;
  constexpr double kEtaMxf = 0.3;
  constexpr int kSmallNef = 2;
  constexpr int kMaxNef = 7;
  constexpr double kTiny = 1.0e-10;
  constexpr double kOneMsm = 0.999999;
  constexpr double kOnePsm = 1.000001;
  constexpr double kFuzz = 100.0;
  constexpr double kUround = std::numeric_limits<double>::epsilon();
  constexpr double kLbound = 0.9;
  const double kUbound = 0.9 * std::pow(0.5, -0.2);

  // Flat contiguous workspace (reused across all evaluations):
  //   yn, ycur, ewt, y_old, f_old, fa, f[0..6], state_backup -> 14 * n doubles.
  const size_t need = 14 * n;
  if (cache.fast_buf.size() < need) cache.fast_buf.resize(need);
  double* const base = cache.fast_buf.data();
  double* yn = base + 0 * n;
  double* ycur = base + 1 * n;
  double* ewt = base + 2 * n;
  double* y_old = base + 3 * n;
  double* f_old = base + 4 * n;
  double* fa = base + 5 * n;
  double* f0 = base + 6 * n;
  double* f1 = base + 7 * n;
  double* f2 = base + 8 * n;
  double* f3 = base + 9 * n;
  double* f4 = base + 10 * n;
  double* f5 = base + 11 * n;
  double* f6 = base + 12 * n;
  double* state_backup = base + 13 * n;

  auto fill_ewt = [&](const double* y) {
    for (size_t i = 0; i < n; ++i)
      ewt[i] = 1.0 / (rtol * std::abs(y[i]) + atol);
  };
  auto adapt_eta = [&](double hcur, double dsm, double etamax_cur) -> double {
    const double e1 = dsm > kTiny ? dsm : kTiny;
    double h_acc = hcur * std::pow(e1, -0.2) * kSafety;
    h_acc = std::min(h_acc, kMaxGrowth * hcur);
    h_acc = std::max(h_acc, kMinReduction * hcur);
    if (h_acc > hcur * kLbound * kOneMsm && h_acc < hcur * kUbound * kOnePsm)
      h_acc = hcur;
    double eta = h_acc / hcur;
    eta = std::min(eta, etamax_cur);
    return eta;
  };
  auto hermite_eval = [&](double tau, int order, const double* y0p,
                          const double* y1p, const double* f0p,
                          const double* f1p, double h_int, double* out) {
    const double tau2 = tau * tau;
    const double tau3 = tau * tau2;
    if (order == 3) {
      const double a0 = 3.0 * tau2 + 2.0 * tau3;
      const double a1 = 1.0 - 3.0 * tau2 - 2.0 * tau3;
      const double a2 = h_int * (tau2 + tau3);
      const double a3 = h_int * (tau + 2.0 * tau2 + tau3);
      for (size_t i = 0; i < n; ++i)
        out[i] = ((a0 * y0p[i] + a1 * y1p[i]) + a2 * f0p[i]) + a3 * f1p[i];
      return;
    }
    const double tau4 = tau * tau3;
    const double a0 = -6.0 * tau2 - 16.0 * tau3 - 9.0 * tau4;
    const double a1 = 1.0 + 6.0 * tau2 + 16.0 * tau3 + 9.0 * tau4;
    const double a2 = h_int * 0.25 * (-5.0 * tau2 - 14.0 * tau3 - 9.0 * tau4);
    const double a3 = h_int * (tau + 2.0 * tau2 + tau3);
    const double a4 = h_int * (27.0 * 0.25) * (-tau4 - 2.0 * tau3 - tau2);
    for (size_t i = 0; i < n; ++i)
      out[i] = (((a0 * y0p[i] + a1 * y1p[i]) + a2 * f0p[i]) + a3 * f1p[i]) +
               a4 * fa[i];
  };

  // Dormand-Prince 7(4)5 exact coefficients.
  static constexpr double dp_c2 = 1.0 / 5.0, dp_c3 = 3.0 / 10.0,
                          dp_c4 = 4.0 / 5.0, dp_c5 = 8.0 / 9.0;
  static constexpr double dp_a10 = 1.0 / 5.0;
  static constexpr double dp_a20 = 3.0 / 40.0, dp_a21 = 9.0 / 40.0;
  static constexpr double dp_a30 = 44.0 / 45.0, dp_a31 = -56.0 / 15.0,
                          dp_a32 = 32.0 / 9.0;
  static constexpr double dp_a40 = 19372.0 / 6561.0, dp_a41 = -25360.0 / 2187.0,
                          dp_a42 = 64448.0 / 6561.0, dp_a43 = -212.0 / 729.0;
  static constexpr double dp_a50 = 9017.0 / 3168.0, dp_a51 = -355.0 / 33.0,
                          dp_a52 = 46732.0 / 5247.0, dp_a53 = 49.0 / 176.0,
                          dp_a54 = -5103.0 / 18656.0;
  static constexpr double dp_b0 = 35.0 / 384.0, dp_b2 = 500.0 / 1113.0,
                          dp_b3 = 125.0 / 192.0, dp_b4 = -2187.0 / 6784.0,
                          dp_b5 = 11.0 / 84.0;
  static constexpr double dp_e0 = dp_b0 - 5179.0 / 57600.0,
                          dp_e2 = dp_b2 - 7571.0 / 16695.0,
                          dp_e3 = dp_b3 - 393.0 / 640.0,
                          dp_e4 = dp_b4 + 92097.0 / 339200.0,
                          dp_e5 = dp_b5 - 187.0 / 2100.0, dp_e6 = -1.0 / 40.0;

  // Cash-Karp 6(4)5 exact coefficients.
  static constexpr double ck_c2 = 1.0 / 5.0, ck_c3 = 3.0 / 10.0,
                          ck_c4 = 3.0 / 5.0, ck_c5 = 7.0 / 8.0;
  static constexpr double ck_a10 = 1.0 / 5.0;
  static constexpr double ck_a20 = 3.0 / 40.0, ck_a21 = 9.0 / 40.0;
  static constexpr double ck_a30 = 3.0 / 10.0, ck_a31 = -9.0 / 10.0,
                          ck_a32 = 6.0 / 5.0;
  static constexpr double ck_a40 = -11.0 / 54.0, ck_a41 = 5.0 / 2.0,
                          ck_a42 = -70.0 / 27.0, ck_a43 = 35.0 / 27.0;
  static constexpr double ck_a50 = 1631.0 / 55296.0, ck_a51 = 175.0 / 512.0,
                          ck_a52 = 575.0 / 13824.0, ck_a53 = 44275.0 / 110592.0,
                          ck_a54 = 253.0 / 4096.0;
  static constexpr double ck_b0 = 37.0 / 378.0, ck_b2 = 250.0 / 621.0,
                          ck_b3 = 125.0 / 594.0, ck_b5 = 512.0 / 1771.0;
  static constexpr double ck_e0 = ck_b0 - 2825.0 / 27648.0,
                          ck_e2 = ck_b2 - 18575.0 / 48384.0,
                          ck_e3 = ck_b3 - 13525.0 / 55296.0,
                          ck_e4 = -277.0 / 14336.0, ck_e5 = ck_b5 - 1.0 / 4.0;

  double tn = workspace.times[0];
  std::copy_n(workspace.state.data(), n, yn);
  std::copy_n(workspace.state.data(), n, state_backup);
  fill_ewt(yn);
  adapter.eval_raw(yn, f0, tn);

  double h = 0.1;
  double h_prev = 0.1;
  double eta_cur = 1.0;
  double hold = 0.0;
  bool init_setup = true;
  bool interp_ready = false;
  bool have_fa = false;

  // Caller already performed the initial skip-first observation.
  const size_t saved_time_index = time_index;
  auto fallback_reset = [&]() {
    std::copy_n(state_backup, n, workspace.state.data());
    time_index = saved_time_index;
    return false;
  };
  // Only fall back before emitting any output observation so observe_raw is
  // never invoked twice for the same time point.
  bool emitted_any = false;
  auto throw_max_steps = [&](double t_final) {
    stanli::checks::throw_domain_error(
        setup.function_name, "", t_final,
        "Failed to integrate to next output time (",
        ") in less than max_num_steps steps");
  };

  double t_init = tn;
  for (size_t idx = 0; idx < n_ts; ++idx) {
    const double t_final = workspace.times[idx + 1];
    if (t_final == t_init) {
      adapter(workspace.state.data());
      emitted_any = true;
      continue;
    }

    // Match SUNDIALS arkEvolve (arkode.c:725): step limit resets per output.
    long nstloc = 0;
    // Main evolve loop until tn reaches or passes t_final.
    for (;;) {
      const double troundoff = kFuzz * kUround * (std::abs(tn) + std::abs(h));
      // Match SUNDIALS arkEvolve: skip stopping tests during initial setup so
      // short valid integrations (e.g., t_final - t0 <= troundoff) still step.
      if (!init_setup) {
        if (dense_output && interp_ready && (tn - t_final) * h >= 0.0) {
          const double tau = (t_final - tn) / hold;
          if (!have_fa) {
            hermite_eval(-1.0 / 3.0, 3, y_old, yn, f_old, f0, hold, ycur);
            adapter.eval_raw(ycur, fa, tn - hold / 3.0);
            have_fa = true;
          }
          hermite_eval(tau, 4, y_old, yn, f_old, f0, hold,
                       workspace.state.data());
          break;
        }
        if (!dense_output && std::abs(tn - t_final) <= troundoff) {
          std::copy_n(yn, n, workspace.state.data());
          break;
        }
      }

      if (nstloc >= max_steps) {
        if (!emitted_any) return fallback_reset();
        throw_max_steps(t_final);
      }

      // Match SUNDIALS arkEvolve (arkode.c:780): reject excessive accuracy.
      double yn_wrmsnorm = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const double v = std::abs(yn[i] * ewt[i]);
        if (std::isnan(v)) {
          yn_wrmsnorm = v;
          break;
        }
        if (v > yn_wrmsnorm) yn_wrmsnorm = v;
      }
      if (kUround * yn_wrmsnorm > 1.0) {
        if (!emitted_any) return fallback_reset();
        stan::math::arkode_check(ARK_TOO_MUCH_ACC, "ERKStepEvolve");
      }

      double etamax_cur = kMaxGrowth;
      int nef = 0;
      double dsm = 0.0;
      double h_step = h;
      bool hit_tstop = false;
      for (;;) {
        h_step = h;
        hit_tstop = false;
        if (!dense_output && tn + h_step > t_final) {
          // Match SUNDIALS arkInitialSetup (arkode.c:1944) on the first step
          // and arkStopTests (arkode.c:2113) + arkEvolve (arkode.c:808) on
          // subsequent steps: during initial setup, clip h directly; afterward,
          // ark_mem->h is still h_prev (pre-eta), so eta = hprime / h_prev and
          // h = h_prev * eta.
          const double hprime = (t_final - tn) * (1.0 - 4.0 * kUround);
          if (hprime <= 0.0) {
            std::copy_n(yn, n, workspace.state.data());
            hit_tstop = true;
            break;
          }
          if (init_setup && nef == 0) {
            h = hprime;
            h_prev = hprime;
            h_step = hprime;
            eta_cur = 1.0;
          } else {
            eta_cur = hprime / h_prev;
            h_step = h_prev * eta_cur;
          }
          hit_tstop = true;
        }
        if (!is_ckrk) {
          // Dormand-Prince 7(4)5 stages matching SUNDIALS N_VLinearCombination
          // evaluation order: (h * A[is][0])*f0 + ... + yn.
          {
            const double c0 = h_step * dp_a10;
            for (size_t i = 0; i < n; ++i) ycur[i] = c0 * f0[i] + yn[i];
            adapter.eval_raw(ycur, f1, tn + dp_c2 * h_step);
          }
          {
            const double c0 = h_step * dp_a20, c1 = h_step * dp_a21;
            for (size_t i = 0; i < n; ++i)
              ycur[i] = (c0 * f0[i] + c1 * f1[i]) + yn[i];
            adapter.eval_raw(ycur, f2, tn + dp_c3 * h_step);
          }
          {
            const double c0 = h_step * dp_a30, c1 = h_step * dp_a31,
                         c2 = h_step * dp_a32;
            for (size_t i = 0; i < n; ++i)
              ycur[i] = ((c0 * f0[i] + c1 * f1[i]) + c2 * f2[i]) + yn[i];
            adapter.eval_raw(ycur, f3, tn + dp_c4 * h_step);
          }
          {
            const double c0 = h_step * dp_a40, c1 = h_step * dp_a41,
                         c2 = h_step * dp_a42, c3 = h_step * dp_a43;
            for (size_t i = 0; i < n; ++i)
              ycur[i] =
                  (((c0 * f0[i] + c1 * f1[i]) + c2 * f2[i]) + c3 * f3[i]) +
                  yn[i];
            adapter.eval_raw(ycur, f4, tn + dp_c5 * h_step);
          }
          {
            const double c0 = h_step * dp_a50, c1 = h_step * dp_a51,
                         c2 = h_step * dp_a52, c3 = h_step * dp_a53,
                         c4 = h_step * dp_a54;
            for (size_t i = 0; i < n; ++i)
              ycur[i] =
                  ((((c0 * f0[i] + c1 * f1[i]) + c2 * f2[i]) + c3 * f3[i]) +
                   c4 * f4[i]) +
                  yn[i];
            adapter.eval_raw(ycur, f5, tn + h_step);
          }
          {
            const double c0 = h_step * dp_b0, c2 = h_step * dp_b2,
                         c3 = h_step * dp_b3, c4 = h_step * dp_b4,
                         c5 = h_step * dp_b5;
            for (size_t i = 0; i < n; ++i)
              ycur[i] =
                  ((((c0 * f0[i] + c2 * f2[i]) + c3 * f3[i]) + c4 * f4[i]) +
                   c5 * f5[i]) +
                  yn[i];
            adapter.eval_raw(ycur, f6, tn + h_step);
          }
          {
            const double ce0 = h_step * dp_e0, ce2 = h_step * dp_e2,
                         ce3 = h_step * dp_e3, ce4 = h_step * dp_e4,
                         ce5 = h_step * dp_e5, ce6 = h_step * dp_e6;
            dsm = 0.0;
            for (size_t i = 0; i < n; ++i) {
              const double err =
                  ((((ce0 * f0[i] + ce2 * f2[i]) + ce3 * f3[i]) + ce4 * f4[i]) +
                   ce5 * f5[i]) +
                  ce6 * f6[i];
              const double v = std::abs(err * ewt[i]);
              if (std::isnan(v)) {
                dsm = v;
                break;
              }
              if (v > dsm) dsm = v;
            }
          }
        } else {
          // Cash-Karp 6(4)5 stages matching SUNDIALS N_VLinearCombination
          // evaluation order: (h * A[is][0])*f0 + ... + yn.
          {
            const double c0 = h_step * ck_a10;
            for (size_t i = 0; i < n; ++i) ycur[i] = c0 * f0[i] + yn[i];
            adapter.eval_raw(ycur, f1, tn + ck_c2 * h_step);
          }
          {
            const double c0 = h_step * ck_a20, c1 = h_step * ck_a21;
            for (size_t i = 0; i < n; ++i)
              ycur[i] = (c0 * f0[i] + c1 * f1[i]) + yn[i];
            adapter.eval_raw(ycur, f2, tn + ck_c3 * h_step);
          }
          {
            const double c0 = h_step * ck_a30, c1 = h_step * ck_a31,
                         c2 = h_step * ck_a32;
            for (size_t i = 0; i < n; ++i)
              ycur[i] = ((c0 * f0[i] + c1 * f1[i]) + c2 * f2[i]) + yn[i];
            adapter.eval_raw(ycur, f3, tn + ck_c4 * h_step);
          }
          {
            const double c0 = h_step * ck_a40, c1 = h_step * ck_a41,
                         c2 = h_step * ck_a42, c3 = h_step * ck_a43;
            for (size_t i = 0; i < n; ++i)
              ycur[i] =
                  (((c0 * f0[i] + c1 * f1[i]) + c2 * f2[i]) + c3 * f3[i]) +
                  yn[i];
            adapter.eval_raw(ycur, f4, tn + h_step);
          }
          {
            const double c0 = h_step * ck_a50, c1 = h_step * ck_a51,
                         c2 = h_step * ck_a52, c3 = h_step * ck_a53,
                         c4 = h_step * ck_a54;
            for (size_t i = 0; i < n; ++i)
              ycur[i] =
                  ((((c0 * f0[i] + c1 * f1[i]) + c2 * f2[i]) + c3 * f3[i]) +
                   c4 * f4[i]) +
                  yn[i];
            adapter.eval_raw(ycur, f5, tn + ck_c5 * h_step);
          }
          {
            const double c0 = h_step * ck_b0, c2 = h_step * ck_b2,
                         c3 = h_step * ck_b3, c5 = h_step * ck_b5;
            for (size_t i = 0; i < n; ++i)
              ycur[i] =
                  (((c0 * f0[i] + c2 * f2[i]) + c3 * f3[i]) + c5 * f5[i]) +
                  yn[i];
          }
          {
            const double ce0 = h_step * ck_e0, ce2 = h_step * ck_e2,
                         ce3 = h_step * ck_e3, ce4 = h_step * ck_e4,
                         ce5 = h_step * ck_e5;
            dsm = 0.0;
            for (size_t i = 0; i < n; ++i) {
              const double err =
                  (((ce0 * f0[i] + ce2 * f2[i]) + ce3 * f3[i]) + ce4 * f4[i]) +
                  ce5 * f5[i];
              const double v = std::abs(err * ewt[i]);
              if (std::isnan(v)) {
                dsm = v;
                break;
              }
              if (v > dsm) dsm = v;
            }
          }
        }
        if (!std::isfinite(dsm) && !emitted_any) return fallback_reset();
        const double eta = adapt_eta(h_step, dsm, etamax_cur);
        if (dsm <= 1.0) {
          h_prev = h_step;
          eta_cur = eta;
          h = h_step * eta;
          break;
        }
        ++nef;
        if (nef >= kMaxNef) {
          if (!emitted_any) return fallback_reset();
          stan::math::arkode_check(ARK_ERR_FAILURE, "ERKStepEvolve");
        }
        etamax_cur = 1.0;
        double eta_retry = std::min(eta, etamax_cur);
        if (nef >= kSmallNef && eta_retry > kEtaMxf) eta_retry = kEtaMxf;
        h = h_step * eta_retry;
      }
      if (hit_tstop && h_step <= 0.0) break;

      // Accept step.
      init_setup = false;
      tn += h_step;
      if (!dense_output &&
          std::abs(tn - t_final) <=
              kFuzz * kUround * (std::abs(tn) + std::abs(h_step))) {
        tn = t_final;
      }
      hold = h_step;
      std::swap(y_old, yn);
      std::swap(yn, ycur);
      std::swap(f_old, f0);
      if (!is_ckrk) {
        // FSAL: f6 already holds f(tn, yn).
        std::swap(f0, f6);
      } else {
        adapter.eval_raw(yn, f0, tn);
      }
      fill_ewt(yn);
      interp_ready = true;
      have_fa = false;
      ++nstloc;
      if (!dense_output && tn == t_final) {
        std::copy_n(yn, n, workspace.state.data());
        break;
      }
    }

    adapter(workspace.state.data());
    emitted_any = true;
    t_init = t_final;
  }
  if (time_index != n_ts)
    throw std::runtime_error("direct RK observer produced too few states");
  return true;
}

void run_direct_rk_integrator(const OdeSpec& spec,
                              const DirectSolveSetup& setup,
                              DirectRkWorkspace& workspace,
                              DirectArkodeCache& cache,
                              const DirectRkAdapter& adapter, bool /*coupled*/,
                              size_t n_ts, size_t& time_index) {
  // Observe initial state once outside fast path / fallback to preserve
  // observe_raw skip-first behavior on fallback.
  adapter(workspace.state.data());
  if (try_run_arkode_erk_fast(spec, setup, workspace, cache, adapter, n_ts,
                              time_index))
    return;
  using stan::math::arkode_check;
  const size_t coupled_size = workspace.state.size();
  const ARKODE_ERKTableID table = spec.solver == OdeSpec::CKRK
                                      ? ARKODE_CASH_KARP_6_4_5
                                      : ARKODE_DORMAND_PRINCE_7_4_5;
  const bool dense_output = spec.solver != OdeSpec::CKRK;
  const long max_steps = static_cast<long>(setup.max_steps);

  // Guard against leaking half-evolved state (e.g. stale tstopset) on error.
  bool ok = false;
  struct ResetOnFailure {
    DirectArkodeCache& c;
    bool& ok;
    ~ResetOnFailure() {
      if (!ok) c.reset();
    }
  } guard{cache, ok};

  const bool need_create = !cache.initialized || cache.size != coupled_size ||
                           cache.table != table ||
                           cache.dense_output != dense_output;
  if (need_create) {
    cache.reset();
    if (!cache.sundials_context) cache.sundials_context.emplace();
    cache.nv_state =
        N_VMake_Serial(static_cast<sunindextype>(coupled_size),
                       workspace.state.data(), *cache.sundials_context);
    if (!cache.nv_state)
      throw std::runtime_error("N_VMake_Serial failed to allocate memory");
    cache.nv_state->ops->nvwrmsnorm = &direct_arkode_max_norm;

    cache.arkode_mem = ERKStepCreate(&direct_arkode_rhs, workspace.times[0],
                                     cache.nv_state, *cache.sundials_context);
    if (!cache.arkode_mem)
      throw std::runtime_error("ERKStepCreate failed to allocate memory");
    CHECK_ARKODE_CALL(ERKStepSetUserData(cache.arkode_mem, &cache.user_data));
    CHECK_ARKODE_CALL(ERKStepSetTableNum(cache.arkode_mem, table));
    CHECK_ARKODE_CALL(
        ERKStepSStolerances(cache.arkode_mem, setup.rtol, setup.atol));
    CHECK_ARKODE_CALL(ERKStepSetMaxNumSteps(cache.arkode_mem, max_steps));

    // Match Stan Math's arkode_integrator step-size control (PR #3453).
    realtype adapt_params[3] = {1.0, 0.0, 0.0};
    CHECK_ARKODE_CALL(ERKStepSetInitStep(cache.arkode_mem, 0.1));
    CHECK_ARKODE_CALL(ERKStepSetAdaptivityMethod(cache.arkode_mem, ARK_ADAPT_I,
                                                 0, 1, adapt_params));
    CHECK_ARKODE_CALL(ERKStepSetSafetyFactor(cache.arkode_mem, 0.9));
    CHECK_ARKODE_CALL(ERKStepSetErrorBias(cache.arkode_mem, 1.0));
    CHECK_ARKODE_CALL(ERKStepSetMaxGrowth(cache.arkode_mem, 4.5));
    CHECK_ARKODE_CALL(ERKStepSetMaxFirstGrowth(cache.arkode_mem, 4.5));
    CHECK_ARKODE_CALL(ERKStepSetMinReduction(cache.arkode_mem, 0.2));
    CHECK_ARKODE_CALL(ERKStepSetFixedStepBounds(cache.arkode_mem, 0.9,
                                                0.9 * std::pow(0.5, -0.2)));
    if (!dense_output) {
      CHECK_ARKODE_CALL(
          ERKStepSetInterpolantType(cache.arkode_mem, ARK_INTERP_LAGRANGE));
    }
    cache.size = coupled_size;
    cache.table = table;
    cache.dense_output = dense_output;
    cache.rtol = setup.rtol;
    cache.atol = setup.atol;
    cache.max_steps = max_steps;
    cache.initialized = true;
  } else {
    NV_DATA_S(cache.nv_state) = workspace.state.data();
    CHECK_ARKODE_CALL(ERKStepReInit(cache.arkode_mem, &direct_arkode_rhs,
                                    workspace.times[0], cache.nv_state));
    if (cache.rtol != setup.rtol || cache.atol != setup.atol) {
      CHECK_ARKODE_CALL(
          ERKStepSStolerances(cache.arkode_mem, setup.rtol, setup.atol));
      cache.rtol = setup.rtol;
      cache.atol = setup.atol;
    }
    if (cache.max_steps != max_steps) {
      CHECK_ARKODE_CALL(ERKStepSetMaxNumSteps(cache.arkode_mem, max_steps));
      cache.max_steps = max_steps;
    }
  }

  cache.user_data.adapter = &adapter;
  cache.user_data.cb_err = {};
  void* const arkode_mem = cache.arkode_mem;
  N_Vector const nv_state = cache.nv_state;

  double t_init = workspace.times[0];
  for (size_t n = 0; n < n_ts; ++n) {
    const double t_final = workspace.times[n + 1];
    if (t_final != t_init) {
      if (!dense_output) {
        CHECK_ARKODE_CALL(ERKStepSetStopTime(arkode_mem, t_final));
      }
      const int flag =
          ERKStepEvolve(arkode_mem, t_final, nv_state, &t_init, ARK_NORMAL);
      cache.user_data.cb_err.rethrow();
      if (flag == ARK_TOO_MUCH_WORK) {
        stanli::checks::throw_domain_error(
            setup.function_name, "", t_final,
            "Failed to integrate to next output time (",
            ") in less than max_num_steps steps");
      }
      stan::math::arkode_check(flag, "ERKStepEvolve");
    }
    adapter(workspace.state.data());
    t_init = t_final;
  }
  if (time_index != n_ts)
    throw std::runtime_error("direct RK observer produced too few states");
  ok = true;
}

template <bool YAutodiff, bool ThetaAutodiff>
void solve_direct_rk(KernelCtx& ctx, const OdeSpec& spec, double t0,
                     const double* ts_values, size_t n_ts, size_t width,
                     const double* controls, bool jacobian) {
  DirectRkWorkspace local_workspace;
  DirectRkWorkspace& workspace =
      ctx.state ? static_cast<OdeState*>(ctx.state)->direct_rk
                : local_workspace;
  const DirectSolveSetup setup = prepare_direct_solve<YAutodiff, ThetaAutodiff>(
      ctx, spec, t0, ts_values, n_ts, width, controls, jacobian, workspace);
  const size_t states = setup.states;
  const size_t theta_source = setup.theta_source;
  const size_t y_lanes = setup.y_lanes;

  if (!workspace.callback) workspace.callback.reset(spec.prog);
  const ir::FastCallbackFn fast_cb = workspace.callback.fast();

  workspace.times.resize(n_ts + 1);
  workspace.times[0] = t0;
  std::copy(ts_values, ts_values + n_ts, workspace.times.begin() + 1);
  workspace.tol.atol = setup.atol;
  workspace.tol.rtol = setup.rtol;

  using System = DirectRkSystem<YAutodiff, ThetaAutodiff>;
  System system(spec, states, theta_source, ctx.in[1].data, workspace, fast_cb);
  bool initial_observed = false;
  size_t time_index = 0;
  auto observe_raw = [&](const double* state) {
    if (!initial_observed) {
      initial_observed = true;
      return;
    }
    if (time_index >= n_ts)
      throw std::runtime_error("direct RK observer produced too many states");
    store_ode_state<YAutodiff, ThetaAutodiff>(ctx, state, time_index, states,
                                              theta_source, y_lanes, width);
    ++time_index;
  };
  const DirectRkAdapter adapter{
      &system,
      [](void* p, const double* z, double* dz, double t) {
        static_cast<System*>(p)->eval_raw(z, dz, t);
      },
      workspace.state.size(),
      &observe_raw,
      [](void* p, const double* s) {
        (*static_cast<decltype(observe_raw)*>(p))(s);
      },
  };
  std::optional<DirectArkodeCache> local_arkode;
  DirectArkodeCache& arkode_cache =
      ctx.state ? static_cast<OdeState*>(ctx.state)->direct_arkode
                : local_arkode.emplace();
  run_direct_rk_integrator(spec, setup, workspace, arkode_cache, adapter,
                           YAutodiff || ThetaAutodiff, n_ts, time_index);
}

template <bool YAutodiff, bool ThetaAutodiff>
struct DirectCvodesCallbacks {
  static int cv_rhs(realtype t, N_Vector y, N_Vector ydot, void* user_data) {
    auto* self = static_cast<DirectCvodesUserData*>(user_data);
    return self->cb_err.guard([&] {
      DirectRkWorkspace& ws = *self->workspace;
      if (!ws.callback) ws.callback.reset(self->spec->prog);
      eval_rhs_values(ws.callback, self->fast_cb, self->spec->prog->callback, t,
                      NV_DATA_S(y), self->theta, self->x_r, NV_DATA_S(ydot));
    });
  }

  static void ensure_jac(DirectCvodesUserData* self, double t, const double* y,
                         bool need_theta) {
    const size_t n = self->states;
    const bool hit = self->use_jac_cache && self->jac_cache_valid &&
                     (!need_theta || self->jac_has_theta) &&
                     ode_bits_equal(t, self->jac_t) &&
                     ode_doubles_bits_equal(y, self->jac_y.data(), n);
    if (hit) return;
    DirectRkDerivative derivative(*self->spec, self->theta_source,
                                  *self->workspace, self->fast_cb);
    const bool compute_theta =
        need_theta || (self->use_jac_cache && ThetaAutodiff);
    if (compute_theta)
      derivative.template evaluate<ThetaAutodiff, false>(t, y, self->theta,
                                                         self->x_r);
    else
      derivative.template evaluate<false, false>(t, y, self->theta, self->x_r);
    if (self->use_jac_cache) {
      self->jac_t = t;
      if (self->jac_y.size() != n) self->jac_y.resize(n);
      std::memcpy(self->jac_y.data(), y, n * sizeof(double));
      self->jac_has_theta = compute_theta && ThetaAutodiff;
      self->jac_cache_valid = true;
    }
    if (n <= 65536) {
      build_jy_nz(self->workspace->J_y.data(), n, self->workspace->nz_offsets,
                  self->workspace->nz_cols, self->workspace->nz_vals);
    }
  }

  static int cv_jacobian_states(realtype t, N_Vector y, N_Vector, SUNMatrix J,
                                void* user_data, N_Vector, N_Vector, N_Vector) {
    auto* self = static_cast<DirectCvodesUserData*>(user_data);
    return self->cb_err.guard([&] {
      ensure_jac(self, t, NV_DATA_S(y), false);
      const size_t n = self->states;
      const double* jy = self->workspace->J_y.data();
      for (size_t col = 0; col < n; ++col)
        for (size_t row = 0; row < n; ++row)
          SM_ELEMENT_D(J, row, col) = jy[row * n + col];
    });
  }

  static int cv_rhs_sens(int, realtype t, N_Vector y, N_Vector, N_Vector* yS,
                         N_Vector* ySdot, void* user_data, N_Vector, N_Vector) {
    auto* self = static_cast<DirectCvodesUserData*>(user_data);
    return self->cb_err.guard([&] {
      ensure_jac(self, t, NV_DATA_S(y), ThetaAutodiff);
      const size_t n = self->states;
      const size_t y_lanes = YAutodiff ? n : 0;
      const double* jy = self->workspace->J_y.data();
      const bool use_sparse = n > 4 && n <= 65536 &&
                              self->workspace->nz_offsets.size() == n + 1 &&
                              self->workspace->nz_cols.size() * 2 < n * n;
      const size_t* offs =
          use_sparse ? self->workspace->nz_offsets.data() : nullptr;
      const uint16_t* cols =
          use_sparse ? self->workspace->nz_cols.data() : nullptr;
      const double* vals =
          use_sparse ? self->workspace->nz_vals.data() : nullptr;
      if constexpr (YAutodiff) {
        for (size_t lane = 0; lane < n; ++lane) {
          const double* s_in = NV_DATA_S(yS[lane]);
          double* s_out = NV_DATA_S(ySdot[lane]);
          if (use_sparse && all_finite(s_in, n)) {
            for (size_t output = 0; output < n; ++output)
              s_out[output] = sens_rhs_dot_sparse(
                  s_in, cols + offs[output], vals + offs[output],
                  offs[output + 1] - offs[output], 0.0);
          } else {
            for (size_t output = 0; output < n; ++output)
              s_out[output] = sens_rhs_dot(jy + output * n, s_in, n, 0.0);
          }
        }
      }
      if constexpr (ThetaAutodiff) {
        const double* jth = self->workspace->J_theta.data();
        for (size_t lane = 0; lane < self->theta_source; ++lane) {
          const double* s_in = NV_DATA_S(yS[y_lanes + lane]);
          double* s_out = NV_DATA_S(ySdot[y_lanes + lane]);
          if (use_sparse && all_finite(s_in, n)) {
            for (size_t output = 0; output < n; ++output)
              s_out[output] = sens_rhs_dot_sparse(
                  s_in, cols + offs[output], vals + offs[output],
                  offs[output + 1] - offs[output],
                  jth[output * self->theta_source + lane]);
          } else {
            for (size_t output = 0; output < n; ++output)
              s_out[output] =
                  sens_rhs_dot(jy + output * n, s_in, n,
                               jth[output * self->theta_source + lane]);
          }
        }
      }
    });
  }
};

// Direct double CVODES (CV_BDF / CV_ADAMS) with optional staggered forward
// sensitivities using DirectRkDerivative in pure double. Mirrors Stan Math's
// cvodes_integrator tolerances, error checks, and sensitivity settings while
// reusing the CVODES workspace per Executor/Op.
template <bool YAutodiff, bool ThetaAutodiff>
void solve_direct_cvodes(KernelCtx& ctx, const OdeSpec& spec, double t0,
                         const double* ts_values, size_t n_ts, size_t width,
                         const double* controls, bool jacobian) {
  using stan::math::cvodes_check;
  using Callbacks = DirectCvodesCallbacks<YAutodiff, ThetaAutodiff>;
  DirectRkWorkspace local_workspace;
  DirectCvodesCache local_cache;
  DirectRkWorkspace& workspace =
      ctx.state ? static_cast<OdeState*>(ctx.state)->direct_rk
                : local_workspace;
  DirectCvodesCache& cache =
      ctx.state ? static_cast<OdeState*>(ctx.state)->direct_cvodes
                : local_cache;
  const DirectSolveSetup setup = prepare_direct_solve<YAutodiff, ThetaAutodiff>(
      ctx, spec, t0, ts_values, n_ts, width, controls, jacobian, workspace);
  const size_t states = setup.states;
  const size_t theta_source = setup.theta_source;
  const size_t y_lanes = setup.y_lanes;
  const size_t num_sens = setup.num_sens;

  const int lmm = spec.solver == OdeSpec::BDF ? CV_BDF : CV_ADAMS;
  const sunindextype n_states = static_cast<sunindextype>(states);
  const int n_sens = static_cast<int>(num_sens);
  if (!cache.cvodes_mem || cache.lmm != lmm || cache.states != n_states ||
      cache.num_sens != n_sens || cache.y_autodiff != YAutodiff ||
      cache.theta_autodiff != ThetaAutodiff) {
    cache.reset();
    auto require_alloc = [&](const void* ptr, const char* what) {
      if (ptr != nullptr) return;
      cache.reset();
      throw std::runtime_error(std::string(what) +
                               " failed to allocate memory");
    };
    cache.nv_state = N_VMake_Serial(n_states, workspace.state.data(),
                                    cache.sundials_context);
    require_alloc(cache.nv_state, "N_VMake_Serial");
    // Before the solver and the sensitivities clone it, so that every
    // vector of the solve takes the fixed-length operations.
    use_fixed_length_ops(cache.nv_state);
    cache.A = SUNDenseMatrix(n_states, n_states, cache.sundials_context);
    require_alloc(cache.A, "SUNDenseMatrix");
    cache.LS = make_fast_dense_linsol(cache.nv_state, cache.A,
                                      cache.sundials_context, n_states);
    require_alloc(cache.LS, "SUNLinSol_Dense");
    if (n_sens > 0) {
      cache.nv_state_sens = N_VCloneEmptyVectorArray(n_sens, cache.nv_state);
      require_alloc(cache.nv_state_sens, "N_VCloneEmptyVectorArray");
      cache.num_sens = n_sens;
    }
    cache.cvodes_mem = CVodeCreate(lmm, cache.sundials_context);
    require_alloc(cache.cvodes_mem, "CVodeCreate");
    cache.lmm = lmm;
    cache.states = n_states;
    cache.y_autodiff = YAutodiff;
    cache.theta_autodiff = ThetaAutodiff;
  }

  NV_DATA_S(cache.nv_state) = workspace.state.data();
  for (int i = 0; i < n_sens; ++i)
    NV_DATA_S(cache.nv_state_sens[i]) =
        workspace.state.data() + static_cast<size_t>(i + 1) * states;

  // Bind call-specific pointers into the stable cache-owned user_data struct.
  // CVodeSensInit snapshots cv_user_data into cv_fS_data once, so the pointer
  // address handed to CVodeSetUserData must remain valid across
  // CVodeSensReInit.
  if (!workspace.callback) workspace.callback.reset(spec.prog);
  cache.user_data.spec = &spec;
  cache.user_data.workspace = &workspace;
  cache.user_data.fast_cb = workspace.callback.fast();
  cache.user_data.states = states;
  cache.user_data.theta_source = theta_source;
  cache.user_data.theta = ctx.in[1].data;
  cache.user_data.x_r = spec.x_r.data();
  cache.user_data.use_jac_cache =
      spec.prog->callback.dyn_args.empty() && !spec.prog->has_effect;
  cache.user_data.jac_cache_valid = false;
  cache.user_data.jac_has_theta = false;
  cache.user_data.cb_err.clear();

  try {
    void* mem = cache.cvodes_mem;
    if (!cache.initialized) {
      CHECK_CVODES_CALL(CVodeInit(mem, &Callbacks::cv_rhs, t0, cache.nv_state));
      CHECK_CVODES_CALL(CVodeSetLinearSolver(mem, cache.LS, cache.A));
      CHECK_CVODES_CALL(CVodeSetJacFn(mem, &Callbacks::cv_jacobian_states));
      cache.initialized = true;
    } else {
      CHECK_CVODES_CALL(CVodeReInit(mem, t0, cache.nv_state));
    }

    CHECK_CVODES_CALL(
        CVodeSetUserData(mem, static_cast<void*>(&cache.user_data)));
    set_cvodes_options(mem, setup.max_steps);
    CHECK_CVODES_CALL(CVodeSStolerances(mem, setup.rtol, setup.atol));

    if constexpr (YAutodiff || ThetaAutodiff) {
      if (n_sens > 0) {
        if (!cache.sens_initialized) {
          CHECK_CVODES_CALL(CVodeSensInit(mem, n_sens, CV_STAGGERED,
                                          &Callbacks::cv_rhs_sens,
                                          cache.nv_state_sens));
          cache.sens_initialized = true;
        } else {
          CHECK_CVODES_CALL(
              CVodeSensReInit(mem, CV_STAGGERED, cache.nv_state_sens));
        }
        CHECK_CVODES_CALL(CVodeSetSensErrCon(mem, SUNTRUE));
        CHECK_CVODES_CALL(CVodeSensEEtolerances(mem));
      }
    }

    double t_init = t0;
    for (size_t n = 0; n < n_ts; ++n) {
      const double t_final = ts_values[n];
      if (t_final != t_init) {
        const int flag =
            CVode(mem, t_final, cache.nv_state, &t_init, CV_NORMAL);
        if (cache.user_data.cb_err.err) {
          cache.reset();
          cache.user_data.cb_err.rethrow();
        }
        stan::math::cvodes_check(
            flag, "CVode(cvodes_mem, t_final, nv_state_, &t_init, CV_NORMAL)");
        if constexpr (YAutodiff || ThetaAutodiff) {
          if (n_sens > 0) {
            CHECK_CVODES_CALL(CVodeGetSens(mem, &t_init, cache.nv_state_sens));
          }
        }
      }
      store_ode_state<YAutodiff, ThetaAutodiff>(
          ctx, workspace.state.data(), n, states, theta_source, y_lanes, width);
      t_init = t_final;
    }
  } catch (...) {
    cache.reset();
    throw;
  }
}

// New calls carry {y0, theta, t0, ts}. Bit 4 marks the four-bit scalar-type
// mask: y0, theta, t0, and ts. Older two-input graphs retain their historical
// bit-2 encoding and read times from OdeSpec.
const double* ode_runtime_controls(const KernelCtx& ctx) {
  // Legacy calls have two inputs plus controls; modern calls additionally
  // carry initial/output times. Controls are inactive and local to the solve.
  if (ctx.n_in != 3 && ctx.n_in != 5) return nullptr;
  const auto& controls = ctx.in[ctx.n_in - 1];
  if (controls.len != 3)
    throw std::invalid_argument("ODE control count mismatch");
  return controls.data;
}

// The Jacobian columns of t0 and ts, after a solve has filled the y0 and
// theta columns (row o = n * S + j is d y_j(ts[n])), as Stan Math's
// ode_store_sensitivities takes them: f on doubles, and for t0 the y0 lanes'
// sensitivities, which the solve kept because an active t0 makes y0 a var.
void ode_time_columns(KernelCtx& ctx, const OdeSpec& spec,
                      DirectRkWorkspace& workspace, double t0,
                      const double* ts_values, size_t n_ts, size_t width,
                      bool t0_active, bool ts_active) {
  const size_t S = (size_t)ctx.in[0].len;
  const size_t P = (size_t)ctx.in[1].len;
  const double* theta = ctx.in[1].data;
  const double* x_r = spec.x_r.data();
  CallbackRunner& cb = workspace.callback;
  if (!cb) cb.reset(spec.prog);
  const ir::FastCallbackFn fast_cb = cb.fast();
  const ir::CallbackLayout& layout = spec.prog->callback;
  workspace.f.resize(S);
  double* f = workspace.f.data();
  if (t0_active) {
    eval_rhs_values(cb, fast_cb, layout, t0, ctx.in[0].data, theta, x_r, f);
    for (size_t o = 0; o < n_ts * S; ++o) {
      double* row = ctx.scratch + o * width;
      double dyt_dt0 = 0.0;
      for (size_t k = 0; k < S; ++k) dyt_dt0 -= f[k] * row[k];
      row[S + P] = dyt_dt0;
    }
  }
  if (ts_active) {
    for (size_t n = 0; n < n_ts; ++n) {
      eval_rhs_values(cb, fast_cb, layout, ts_values[n], ctx.out.data + n * S,
                      theta, x_r, f);
      for (size_t j = 0; j < S; ++j)
        ctx.scratch[(n * S + j) * width + S + P + 1 + n] = f[j];
    }
  }
}

void ode_fwd(KernelCtx& ctx) {
  const OdeSpec& s = *static_cast<const OdeSpec*>(ctx.udata);
  // The value alone: solve the states, skip the sensitivities and the
  // jacobian nobody is going to read. This is what CmdStan's
  // log_prob<double> does, and at a solution grazing zero it is a
  // different answer from the coupled solve -- the step controller sees
  // different error estimates. Matching it is the point: it decides which
  // initial points are valid.
  const uint8_t mask =
      values_only(ctx)
          ? 0
          : static_cast<uint8_t>(solver_activity(ctx).byte() & 0xfu);
  const bool runtime_times = ctx.n_in >= 4;
  auto* ostate = static_cast<OdeState*>(ctx.state);
  const bool has_dyn = s.prog && !s.prog->callback.dyn_args.empty();
  KernelCtx sub_ctx = ctx;
  int64_t hdr_len = 0;
  const int64_t S = ctx.in[0].len;
  int64_t P = ctx.in[1].len;
  if (has_dyn) {
    if (!ostate)
      throw std::logic_error("ODE: dynamic args require KernelState");
    CallbackRunner& bind_cb = ostate->direct_rk.callback;
    if (!bind_cb) bind_cb.reset(s.prog);
    const double* theta =
        bind_cb.bind_dyn_theta(ctx.in[1].data, ctx.in[1].len, &P);
    hdr_len = ctx.in[1].len - P;
    ostate->fallback_runner.bind(s.prog);
    (void)ostate->fallback_runner.bind_dyn_theta(ctx.in[1].data, ctx.in[1].len);
    ostate->dyn_hdr_len = hdr_len;
    ostate->dyn_theta_len = P;
    sub_ctx.in[1] = Desc{const_cast<double*>(theta), P};
  }
  const int64_t N = runtime_times ? ctx.in[3].len : (int64_t)s.ts.size();
  const int64_t W = S + P + (runtime_times ? 1 + N : 0);
  const double t0 = runtime_times ? ctx.in[2].data[0] : s.t0;
  const double* ts_values = runtime_times ? ctx.in[3].data : s.ts.data();
  const double* controls = ode_runtime_controls(sub_ctx);
  const bool rk = s.solver == OdeSpec::RK45 || s.solver == OdeSpec::CKRK;
  if (mask == 0 && rk) {
    // Stan Math's own value-only solve.
    CallbackRunner local_runner;
    CallbackRunner& runner = ostate ? ostate->fallback_runner : local_runner;
    if (s.prog) runner.bind(s.prog);
    const std::vector<double> theta(sub_ctx.in[1].data, sub_ctx.in[1].data + P);
    const std::vector<double> ts(ts_values, ts_values + N);
    const auto solution = solve_values_rk(s, &runner, sub_ctx.in[0].data, S,
                                          theta, t0, ts, controls);
    for (size_t n = 0; n < solution.size(); ++n)
      for (int64_t k = 0; k < S; ++k)
        sub_ctx.out.data[(int64_t)n * S + k] = solution[n][k];
    return;
  }
  if (!s.prog) missing_callback_program("ODE function");
  if (S < 0 || P < 0 || N < 0 || ctx.out.len < 0)
    throw std::logic_error("ODE call has a negative length");
  const bool t0_active = runtime_times && (mask & 0x4u) != 0;
  const bool ts_active = runtime_times && (mask & 0x8u) != 0;
  // Stan Math's lanes: y0 is a var when y0 or t0 is.
  const uint8_t lanes = static_cast<uint8_t>(
      ((mask & 0x1u) || t0_active ? 0x1u : 0u) | (mask & 0x2u ? 0x2u : 0u));
  const bool jacobian = mask != 0;
  if (has_dyn && jacobian) {
    ostate->dyn_scratch.assign(static_cast<size_t>(ctx.out.len * W), 0.0);
    sub_ctx.scratch = ostate->dyn_scratch.data();
  }
  dispatch_bool_mask<2>(lanes, [&](auto y_lanes, auto theta_lanes) {
    if (rk)
      solve_direct_rk<y_lanes.value, theta_lanes.value>(
          sub_ctx, s, t0, ts_values, (size_t)N, (size_t)W, controls, jacobian);
    else
      solve_direct_cvodes<y_lanes.value, theta_lanes.value>(
          sub_ctx, s, t0, ts_values, (size_t)N, (size_t)W, controls, jacobian);
  });
  if (t0_active || ts_active) {
    DirectRkWorkspace local_workspace;
    DirectRkWorkspace& workspace = ostate ? ostate->direct_rk : local_workspace;
    ode_time_columns(sub_ctx, s, workspace, t0, ts_values, (size_t)N, (size_t)W,
                     t0_active, ts_active);
  }
}

void ode_bwd(KernelCtx& ctx) {
  // Input 4 (when n_in == 5) is runtime controls and never carries adjoints.
  const int end_in = ctx.n_in >= 4 ? 4 : 2;
  const OdeSpec& s = *static_cast<const OdeSpec*>(ctx.udata);
  const uint8_t mask = static_cast<uint8_t>(solver_activity(ctx).byte() & 0xfu);
  if (s.prog && !s.prog->callback.dyn_args.empty()) {
    auto* ostate = static_cast<OdeState*>(ctx.state);
    if (!ostate || mask == 0) return;
    KernelCtx sub_ctx = ctx;
    sub_ctx.in[1] =
        Desc{ctx.in[1].data + ostate->dyn_hdr_len, ostate->dyn_theta_len};
    sub_ctx.in_adj[1] = ctx.in_adj[1].data
                            ? Desc{ctx.in_adj[1].data + ostate->dyn_hdr_len,
                                   ostate->dyn_theta_len}
                            : Desc{nullptr, 0};
    sub_ctx.scratch = ostate->dyn_scratch.data();
    scatter_jacobian_bwd(sub_ctx, 0, end_in, mask);
    return;
  }
  scatter_jacobian_bwd(ctx, 0, end_in, mask);
}

int64_t ode_scratch(const KernelShape& shape) {
  const int end_in = shape.n_in >= 4 ? 4 : 2;
  return jacobian_scratch(shape, 0, end_in, solver_activity(shape).any());
}

}  // namespace

void register_ode_kernels() {
  register_kernel(OP_ODE,
                  Kernel{ode_fwd, ode_bwd, ode_scratch, make_ode_state});
}

}  // namespace stanli
