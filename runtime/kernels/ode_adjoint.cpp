// CVODES adjoint-sensitivity ODE op.
//
// With a compiled right-hand side, the op runs CVODES itself
// (DirectAdjoint): the forward pass integrates with checkpoints and keeps
// them in the op's state, and the backward pass integrates the adjoint
// problem from them, its right-hand sides and quadratures being reverse
// sweeps of the program seeded with -yB. It takes the same steps, options
// and arithmetic as stan-math's cvodes_integrator_adjoint_vari with every
// input a var, which ran the forward solve again on a nested tape in the
// backward pass; its vectors have fixed-length operations
// (fixed_nvector.hpp). CVODES' memory, the vectors, the linear solvers, the
// checkpoint interpolation workspace and the backward problem live in the
// op's state and are reinitialized for each call (DirectAdjoint::start).
// CVodeF still allocates a checkpoint list for each solve; the backward pass
// frees it with CVodeAdjReInit once it has used it. Anything that solve
// would reject or fail on (invalid arguments, a CVODES error, a throwing
// right-hand side) runs stan-math's solve instead, which raises its error.
#include <stanli/fixed_nvector.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/optable.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/adjoint_of.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/functor/cvodes_utils.hpp>
#include <stan/math/rev/functor/ode_adjoint.hpp>
#include <stan/math/rev/meta.hpp>

#include <cvodes/cvodes.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>

#include <type_traits>
#include <vector>

namespace stanli {
namespace {

using stan::math::var;

struct AdjointRhs {
  const OdeAdjointSpec* spec;
  CallbackRunner* runner = nullptr;

  template <typename T_time, typename T_y, typename T_param>
  Eigen::Matrix<
      stan::return_type_t<T_time, typename std::decay_t<T_y>::Scalar, T_param>,
      Eigen::Dynamic, 1>
  operator()(const T_time& t, const T_y& y, std::ostream* msgs,
             const std::vector<T_param>& theta, const std::vector<double>& x_r,
             const std::vector<int>& x_i) const {
    using T = stan::return_type_t<T_time, typename std::decay_t<T_y>::Scalar,
                                  T_param>;
    // y is a plain vector in every call stan-math makes; evaluate anything
    // else once.
    const auto& state = stan::math::to_ref(y);
    Eigen::Matrix<T, Eigen::Dynamic, 1> out(state.size());
    if (spec->prog) {
      run_callback<T>(*runner, t, state.data(),
                      static_cast<const double*>(nullptr), theta.data(),
                      x_r.data(), out.data());
      return out;
    }
    missing_callback_program("adjoint ODE function");
  }
};
static_assert(std::is_trivially_destructible_v<AdjointRhs>);

// stan-math's cvodes_integrator_adjoint_vari, for y0, t0, ts and theta all
// vars and the right-hand side a compiled callback, with CVODES' memory and
// vectors owned by the op's state.
class DirectAdjoint {
 public:
  ~DirectAdjoint() { release(); }

  // The forward solve with checkpoints; false when stan-math's solve must
  // run instead (it then raises the error).
  bool forward(const OdeAdjointSpec& spec, const double* y0, int64_t S,
               double t0, const double* ts, int64_t N, const double* theta,
               int64_t P) {
    valid_ = false;
    if (!spec.prog || !arguments_valid(spec, y0, S, t0, ts, N, theta, P))
      return false;
    spec_ = &spec;
    S_ = S;
    N_ = N;
    P_ = P;
    y0_.assign(y0, y0 + S);
    t0_ = t0;
    ts_.assign(ts, ts + N);
    theta_.assign(theta, theta + P);
    if (!cb_) cb_.reset(spec.prog);
    const ir::CallbackLayout& L = spec.prog->callback;
    if (L.n_y != S || L.n_yp != 0 || L.n_theta > P ||
        L.n_xr != (int64_t)spec.x_r.size())
      return false;
    n_in_ = 1 + L.n_y + L.n_theta + L.n_xr;
    cb_.in.assign((size_t)n_in_, 0.0);
    for (int64_t i = 0; i < L.n_theta; ++i)
      cb_.in[(size_t)(1 + S + i)] = theta[i];
    for (int64_t i = 0; i < L.n_xr; ++i)
      cb_.in[(size_t)(1 + S + L.n_theta + i)] = spec.x_r[(size_t)i];
    cb_.out.resize((size_t)S);
    cb_.seed.resize((size_t)S);
    cb_.grad.resize((size_t)n_in_);
    error_ = nullptr;
    try {
      start(spec);
      double t_init = t0;
      y_.assign((size_t)(N * S), 0.0);
      for (int64_t n = 0; n < N; ++n) {
        const double t_final = ts[n];
        if (t_final != t_init) {
          int ncheck;
          if (CVodeF(mem_, t_final, nv_forward_, &t_init, CV_NORMAL, &ncheck) <
              0)
            return release(), false;
        }
        std::copy(state_forward_.begin(), state_forward_.end(),
                  y_.begin() + n * S);
        t_init = t_final;
      }
    } catch (...) {
      release();
      return false;
    }
    valid_ = true;
    return true;
  }

  bool holds(const double* y0, int64_t S, double t0, const double* ts,
             int64_t N, const double* theta, int64_t P) const {
    return valid_ && S == S_ && N == N_ && P == P_ && t0 == t0_ &&
           same(y0_, y0) && same(ts_, ts) && same(theta_, theta);
  }
  const double* solution() const { return y_.data(); }
  std::vector<double>& adjoint_buffer(int64_t n) {
    adjoint_.resize((size_t)n);
    return adjoint_;
  }

  // The backward pass of cvodes_integrator_adjoint_vari::chain, the output
  // adjoints in out_adj (N * S). Writes the inputs' adjoints, each 0 plus
  // its integral as the var's adjoint was; false when stan-math must run.
  bool backward(const double* out_adj, double* y0_adj, double* t0_adj,
                double* ts_adj, double* theta_adj) {
    if (!valid_) return false;
    valid_ = false;
    try {
      // ts: d/dts[i] = adj(y(ts[i])) . f(ts[i], y(ts[i])).
      step_sens_.assign((size_t)S_, 0.0);
      for (int64_t i = 0; i < N_; ++i) {
        for (int64_t j = 0; j < S_; ++j)
          step_sens_[(size_t)j] += out_adj[i * S_ + j];
        rhs(ts_[(size_t)i], y_.data() + i * S_, f_.data());
        ts_adj[i] =
            0.0 + Eigen::Map<const Eigen::VectorXd>(step_sens_.data(), S_)
                      .dot(Eigen::Map<const Eigen::VectorXd>(f_.data(), S_));
        std::fill(step_sens_.begin(), step_sens_.end(), 0.0);
      }
      std::fill(state_backward_.begin(), state_backward_.end(), 0.0);
      std::fill(quad_.begin(), quad_.end(), 0.0);
      double t_init = ts_.back();
      for (int64_t i = N_ - 1; i >= 0; --i) {
        for (int64_t j = 0; j < S_; ++j)
          state_backward_[(size_t)j] += out_adj[i * S_ + j];
        const double t_final = i > 0 ? ts_[(size_t)(i - 1)] : t0_;
        if (t_final != t_init) {
          if (!backward_initialized_) {
            if (CVodeCreateB(mem_, spec_->solver_backward, &index_backward_) <
                    0 ||
                CVodeSetUserDataB(mem_, index_backward_, this) < 0 ||
                CVodeInitB(mem_, index_backward_, &cv_rhs_adj, t_init,
                           nv_backward_) < 0 ||
                CVodeSVtolerancesB(mem_, index_backward_,
                                   spec_->relative_tolerance_backward,
                                   nv_atol_backward_) < 0 ||
                CVodeSetMaxNumStepsB(mem_, index_backward_,
                                     spec_->max_num_steps) < 0 ||
                CVodeSetLinearSolverB(mem_, index_backward_, ls_backward_,
                                      a_backward_) < 0 ||
                CVodeSetJacFnB(mem_, index_backward_, &cv_jacobian_adj) < 0 ||
                CVodeQuadInitB(mem_, index_backward_, &cv_quad_rhs_adj,
                               nv_quad_) < 0 ||
                CVodeQuadSStolerancesB(
                    mem_, index_backward_, spec_->relative_tolerance_quadrature,
                    spec_->absolute_tolerance_quadrature) < 0 ||
                CVodeSetQuadErrConB(mem_, index_backward_, SUNTRUE) < 0)
              return release(), false;
            backward_initialized_ = true;
          } else if (CVodeReInitB(mem_, index_backward_, t_init, nv_backward_) <
                         0 ||
                     CVodeQuadReInitB(mem_, index_backward_, nv_quad_) < 0) {
            return release(), false;
          }
          if (CVodeB(mem_, t_final, CV_NORMAL) < 0 ||
              CVodeGetB(mem_, index_backward_, &t_init, nv_backward_) < 0 ||
              CVodeGetQuadB(mem_, index_backward_, &t_init, nv_quad_) < 0)
            return release(), false;
        }
      }
      // The checkpoints are used up: free them now rather than at the next
      // call's start, keeping the interpolation workspace and the backward
      // problem for that call.
      if (error_ || CVodeAdjReInit(mem_) < 0) return release(), false;
      rhs(t_init, y0_.data(), f_.data());
      *t0_adj =
          0.0 + -Eigen::Map<const Eigen::VectorXd>(state_backward_.data(), S_)
                     .dot(Eigen::Map<const Eigen::VectorXd>(f_.data(), S_));
      for (int64_t j = 0; j < S_; ++j)
        y0_adj[j] = 0.0 + state_backward_[(size_t)j];
      for (int64_t s = 0; s < P_; ++s) theta_adj[s] = 0.0 + quad_[(size_t)s];
    } catch (...) {
      release();
      return false;
    }
    return true;
  }

  OdeAdjointMemoryCounts counts() const { return counts_; }

 private:
  static bool same(const std::vector<double>& a, const double* b) {
    return a.empty() ||
           std::memcmp(a.data(), b, a.size() * sizeof(double)) == 0;
  }
  // The checks of cvodes_integrator_adjoint_vari's constructor, as a test.
  static bool arguments_valid(const OdeAdjointSpec& spec, const double* y0,
                              int64_t S, double t0, const double* ts, int64_t N,
                              const double* theta, int64_t P) {
    const auto finite = [](const double* x, size_t n) {
      return std::all_of(x, x + n, [](double v) { return std::isfinite(v); });
    };
    const auto positive_finite = [](const std::vector<double>& x) {
      return std::all_of(x.begin(), x.end(),
                         [](double v) { return std::isfinite(v) && v > 0; });
    };
    const auto pf = [](double v) { return std::isfinite(v) && v > 0; };
    return S > 0 && N > 0 && finite(y0, (size_t)S) && std::isfinite(t0) &&
           finite(ts, (size_t)N) && std::is_sorted(ts, ts + N) && t0 < ts[0] &&
           pf(spec.relative_tolerance_forward) &&
           positive_finite(spec.absolute_tolerance_forward) &&
           (int64_t)spec.absolute_tolerance_forward.size() == S &&
           pf(spec.relative_tolerance_backward) &&
           positive_finite(spec.absolute_tolerance_backward) &&
           (int64_t)spec.absolute_tolerance_backward.size() == S &&
           pf(spec.relative_tolerance_quadrature) &&
           pf(spec.absolute_tolerance_quadrature) && spec.max_num_steps > 0 &&
           spec.num_steps_between_checkpoints > 0 &&
           (spec.interpolation_polynomial == 1 ||
            spec.interpolation_polynomial == 2) &&
           (spec.solver_forward == 1 || spec.solver_forward == 2) &&
           (spec.solver_backward == 1 || spec.solver_backward == 2) &&
           finite(theta, (size_t)P) && finite(spec.x_r.data(), spec.x_r.size());
  }

  // CVODES' memory at (t0_, y0_). The first call creates it; later calls
  // for the same spec and sizes reinitialize it in place. CVodeReInit and
  // CVodeAdjReInit set every field of the step, its counters and the
  // checkpoint list as CVodeInit and CVodeAdjInit do, and keep the
  // tolerances, the linear solvers, the interpolation data that each step
  // overwrites, and the backward problem, which CVodeReInitB and
  // CVodeQuadReInitB restart. They also keep the optional inputs, and the
  // backward pass changes one: replaying the forward solve from its first
  // checkpoint sets the initial step to the last solve's (CVAckpntGet), so
  // the options are set again as on new memory. A solve then gives the bits
  // of a solve on new memory, without its allocations.
  void start(const OdeAdjointSpec& spec) {
    if (mem_ && created_for_ == &spec && created_S_ == S_ && created_P_ == P_) {
      std::copy(y0_.begin(), y0_.end(), state_forward_.begin());
      stan::math::cvodes_set_options(mem_, spec.max_num_steps);
      if (CVodeReInit(mem_, t0_, nv_forward_) < 0 || CVodeAdjReInit(mem_) < 0)
        throw std::runtime_error("CVODES reinitialization failed");
      ++counts_.reused;
      return;
    }
    create(spec);
  }

  // CVODES' memory and vectors, as cvodes_solver sets them up.
  void create(const OdeAdjointSpec& spec) {
    release();
    ++counts_.created;
    if (SUNContext_Create(nullptr, &context_) != 0) throw std::bad_alloc();
    state_forward_ = y0_;
    state_backward_.assign((size_t)S_, 0.0);
    quad_.assign((size_t)P_, 0.0);
    f_.assign((size_t)S_, 0.0);
    atol_forward_ = spec.absolute_tolerance_forward;
    atol_backward_ = spec.absolute_tolerance_backward;
    nv_forward_ = vec(state_forward_);
    nv_backward_ = vec(state_backward_);
    nv_quad_ = vec(quad_);
    nv_atol_forward_ = vec(atol_forward_);
    nv_atol_backward_ = vec(atol_backward_);
    a_forward_ = SUNDenseMatrix(S_, S_, context_);
    a_backward_ = SUNDenseMatrix(S_, S_, context_);
    ls_forward_ = SUNLinSol_Dense(nv_forward_, a_forward_, context_);
    ls_backward_ = SUNLinSol_Dense(nv_backward_, a_backward_, context_);
    mem_ = CVodeCreate(spec.solver_forward, context_);
    if (!mem_ || !a_forward_ || !a_backward_ || !ls_forward_ || !ls_backward_)
      throw std::bad_alloc();
    const auto ok = [](int flag) {
      if (flag < 0) throw std::runtime_error("CVODES setup failed");
    };
    ok(CVodeInit(mem_, &cv_rhs, t0_, nv_forward_));
    ok(CVodeSetUserData(mem_, this));
    stan::math::cvodes_set_options(mem_, spec.max_num_steps);
    ok(CVodeSVtolerances(mem_, spec.relative_tolerance_forward,
                         nv_atol_forward_));
    ok(CVodeSetLinearSolver(mem_, ls_forward_, a_forward_));
    ok(CVodeSetJacFn(mem_, &cv_jacobian));
    ok(CVodeAdjInit(mem_, spec.num_steps_between_checkpoints,
                    spec.interpolation_polynomial));
    created_for_ = &spec;
    created_S_ = S_;
    created_P_ = P_;
  }
  N_Vector vec(std::vector<double>& data) {
    N_Vector v =
        N_VMake_Serial((sunindextype)data.size(), data.data(), context_);
    if (!v) throw std::bad_alloc();
    use_fixed_length_ops(v);
    return v;
  }
  void release() {
    if (mem_) CVodeFree(&mem_);
    if (ls_forward_) SUNLinSolFree(ls_forward_);
    if (ls_backward_) SUNLinSolFree(ls_backward_);
    if (a_forward_) SUNMatDestroy(a_forward_);
    if (a_backward_) SUNMatDestroy(a_backward_);
    for (N_Vector* v : {&nv_forward_, &nv_backward_, &nv_quad_,
                        &nv_atol_forward_, &nv_atol_backward_})
      if (*v) N_VDestroy_Serial(*v), *v = nullptr;
    if (context_) SUNContext_Free(&context_);
    mem_ = nullptr;
    ls_forward_ = ls_backward_ = nullptr;
    a_forward_ = a_backward_ = nullptr;
    context_ = nullptr;
    created_for_ = nullptr;
    backward_initialized_ = false;
    valid_ = false;
  }

  // f(t, y) at theta, as run_callback<double>.
  void rhs(double t, const double* y, double* f) {
    cb_.in[0] = t;
    std::copy(y, y + S_, cb_.in.begin() + 1);
    cb_.values(f);
  }
  // seed^T d f / d in after a forward at (t, y): cb_.grad.
  void sweep(double t, const double* y, const double* seed) {
    cb_.in[0] = t;
    std::copy(y, y + S_, cb_.in.begin() + 1);
    cb_.forward(cb_.in.data(), cb_.out.data());
    cb_.backward(seed, cb_.grad.data());
  }

  template <typename Fn>
  static int guarded(void* user, Fn&& fn) {
    auto* self = static_cast<DirectAdjoint*>(user);
    try {
      fn(*self);
      return 0;
    } catch (...) {
      self->error_ = std::current_exception();
      return -1;
    }
  }
  static int cv_rhs(realtype t, N_Vector y, N_Vector ydot, void* user) {
    return guarded(user, [&](DirectAdjoint& a) {
      a.rhs(t, NV_DATA_S(y), NV_DATA_S(ydot));
    });
  }
  // J = d f / d y: one reverse sweep per row with a unit seed.
  void jacobian(double t, const double* y, SUNMatrix J) {
    cb_.in[0] = t;
    std::copy(y, y + S_, cb_.in.begin() + 1);
    cb_.forward(cb_.in.data(), cb_.out.data());
    for (int64_t r = 0; r < S_; ++r) {
      std::fill(cb_.seed.begin(), cb_.seed.end(), 0.0);
      cb_.seed[(size_t)r] = 1.0;
      cb_.backward(cb_.seed.data(), cb_.grad.data());
      for (int64_t c = 0; c < S_; ++c)
        SM_ELEMENT_D(J, r, c) = 0.0 + cb_.grad[(size_t)(1 + c)];
    }
  }
  static int cv_jacobian(realtype t, N_Vector y, N_Vector, SUNMatrix J,
                         void* user, N_Vector, N_Vector, N_Vector) {
    return guarded(user,
                   [&](DirectAdjoint& a) { a.jacobian(t, NV_DATA_S(y), J); });
  }
  // yBdot = -yB^T d f / d y.
  static int cv_rhs_adj(realtype t, N_Vector y, N_Vector yB, N_Vector yBdot,
                        void* user) {
    return guarded(user, [&](DirectAdjoint& a) {
      const double* b = NV_DATA_S(yB);
      for (int64_t i = 0; i < a.S_; ++i) a.cb_.seed[(size_t)i] = -b[i];
      a.sweep(t, NV_DATA_S(y), a.cb_.seed.data());
      double* out = NV_DATA_S(yBdot);
      for (int64_t i = 0; i < a.S_; ++i)
        out[i] = 0.0 + a.cb_.grad[(size_t)(1 + i)];
    });
  }
  // qBdot = -yB^T d f / d theta.
  static int cv_quad_rhs_adj(realtype t, N_Vector y, N_Vector yB,
                             N_Vector qBdot, void* user) {
    return guarded(user, [&](DirectAdjoint& a) {
      const double* b = NV_DATA_S(yB);
      for (int64_t i = 0; i < a.S_; ++i) a.cb_.seed[(size_t)i] = -b[i];
      a.sweep(t, NV_DATA_S(y), a.cb_.seed.data());
      double* out = NV_DATA_S(qBdot);
      const int64_t n_theta = a.spec_->prog->callback.n_theta;
      for (int64_t s = 0; s < a.P_; ++s)
        out[s] = s < n_theta ? 0.0 + a.cb_.grad[(size_t)(1 + a.S_ + s)] : 0.0;
    });
  }
  // The Jacobian of the adjoint problem: -(d f / d y)^T.
  static int cv_jacobian_adj(realtype t, N_Vector y, N_Vector, N_Vector,
                             SUNMatrix J, void* user, N_Vector, N_Vector,
                             N_Vector) {
    return guarded(user, [&](DirectAdjoint& a) {
      a.jacobian(t, NV_DATA_S(y), J);
      Eigen::Map<Eigen::MatrixXd> m(SM_DATA_D(J), a.S_, a.S_);
      m.transposeInPlace();
      m.array() *= -1.0;
    });
  }

  const OdeAdjointSpec* spec_ = nullptr;
  CallbackRunner cb_;
  int64_t S_ = 0, N_ = 0, P_ = 0, n_in_ = 0;
  double t0_ = 0;
  std::vector<double> y0_, ts_, theta_, y_, step_sens_, f_, adjoint_;
  std::vector<double> state_forward_, state_backward_, quad_, atol_forward_,
      atol_backward_;
  SUNContext context_ = nullptr;
  void* mem_ = nullptr;
  N_Vector nv_forward_ = nullptr, nv_backward_ = nullptr, nv_quad_ = nullptr,
           nv_atol_forward_ = nullptr, nv_atol_backward_ = nullptr;
  SUNMatrix a_forward_ = nullptr, a_backward_ = nullptr;
  SUNLinearSolver ls_forward_ = nullptr, ls_backward_ = nullptr;
  // What the memory was created for (start).
  const OdeAdjointSpec* created_for_ = nullptr;
  int64_t created_S_ = 0, created_P_ = 0;
  int index_backward_ = 0;
  bool backward_initialized_ = false;
  bool valid_ = false;
  std::exception_ptr error_;
  OdeAdjointMemoryCounts counts_;
};

struct OdeAdjointState : KernelState {
  DirectAdjoint direct;
  CallbackRunner fallback_runner;
};

KernelState* make_ode_adjoint_state(const KernelShape&) {
  return new OdeAdjointState();
}

template <typename T_y0, typename T_t0, typename T_ts, typename T_theta>
auto solve(const OdeAdjointSpec& spec, CallbackRunner* runner, const T_y0& y0,
           const T_t0& t0, const std::vector<T_ts>& ts,
           const std::vector<T_theta>& theta, const double* controls) {
  const Eigen::Index S = y0.size();
  Eigen::Map<const Eigen::VectorXd> atol_forward(
      controls ? controls + 1 : spec.absolute_tolerance_forward.data(),
      controls ? S : (Eigen::Index)spec.absolute_tolerance_forward.size());
  Eigen::Map<const Eigen::VectorXd> atol_backward(
      controls ? controls + S + 2 : spec.absolute_tolerance_backward.data(),
      controls ? S : (Eigen::Index)spec.absolute_tolerance_backward.size());
  return stan::math::ode_adjoint_tol_ctl(
      AdjointRhs{&spec, runner}, y0, t0, ts,
      controls ? controls[0] : spec.relative_tolerance_forward, atol_forward,
      controls ? controls[S + 1] : spec.relative_tolerance_backward,
      atol_backward,
      controls ? controls[2 * S + 2] : spec.relative_tolerance_quadrature,
      controls ? controls[2 * S + 3] : spec.absolute_tolerance_quadrature,
      controls ? static_cast<long>(controls[2 * S + 4]) : spec.max_num_steps,
      controls ? static_cast<long>(controls[2 * S + 5])
               : spec.num_steps_between_checkpoints,
      controls ? static_cast<int>(controls[2 * S + 6])
               : spec.interpolation_polynomial,
      controls ? static_cast<int>(controls[2 * S + 7]) : spec.solver_forward,
      controls ? static_cast<int>(controls[2 * S + 8]) : spec.solver_backward,
      nullptr, theta, spec.x_r, spec.x_i);
}

void ode_adjoint_fwd(KernelCtx& ctx) {
  const OdeAdjointSpec& spec = *static_cast<const OdeAdjointSpec*>(ctx.udata);
  const int64_t S = ctx.in[0].len;
  Eigen::Map<const Eigen::VectorXd> y0(ctx.in[0].data, S);
  const double t0 = ctx.in[1].data[0];
  std::vector<double> ts(ctx.in[2].data, ctx.in[2].data + ctx.in[2].len);
  std::vector<double> theta(ctx.in[3].data, ctx.in[3].data + ctx.in[3].len);
  if (ctx.n_in == 5 &&
      (ctx.in[4].len != 2 * S + 9 || solver_activity(ctx).any()))
    throw std::invalid_argument(
        "runtime adjoint ODE controls require a value-only solve");
  if (ctx.n_in != 5 && ctx.state && solver_activity(ctx).any()) {
    DirectAdjoint& direct = static_cast<OdeAdjointState*>(ctx.state)->direct;
    if (direct.forward(spec, ctx.in[0].data, S, t0, ts.data(),
                       (int64_t)ts.size(), theta.data(),
                       (int64_t)theta.size())) {
      if ((int64_t)ts.size() * S != ctx.out.len)
        throw std::runtime_error(
            "ode_adjoint_tol_ctl: result shape disagrees with output times");
      std::copy(direct.solution(), direct.solution() + ctx.out.len,
                ctx.out.data);
      return;
    }
  }
  CallbackRunner local_runner;
  CallbackRunner& runner =
      ctx.state ? static_cast<OdeAdjointState*>(ctx.state)->fallback_runner
                : local_runner;
  if (spec.prog) runner.bind(spec.prog);
  const auto solution = solve(spec, &runner, y0, t0, ts, theta,
                              ctx.n_in == 5 ? ctx.in[4].data : nullptr);
  if ((int64_t)solution.size() * S != ctx.out.len)
    throw std::runtime_error(
        "ode_adjoint_tol_ctl: result shape disagrees with output times");
  for (size_t n = 0; n < solution.size(); ++n)
    for (int64_t i = 0; i < S; ++i)
      ctx.out.data[(int64_t)n * S + i] = solution[n][i];
}

void ode_adjoint_bwd(KernelCtx& ctx) {
  const SolverActivity active = solver_activity(ctx);
  if (!active.any()) return;
  const OdeAdjointSpec& spec = *static_cast<const OdeAdjointSpec*>(ctx.udata);
  const int64_t S = ctx.in[0].len;
  const int64_t N = ctx.in[2].len;
  const int64_t P = ctx.in[3].len;

  if (ctx.state) {
    DirectAdjoint& direct = static_cast<OdeAdjointState*>(ctx.state)->direct;
    const double* y0v = ctx.in[0].data;
    const double t0v = ctx.in[1].data[0];
    const double* tsv = ctx.in[2].data;
    const double* thv = ctx.in[3].data;
    if (direct.holds(y0v, S, t0v, tsv, N, thv, P) ||
        direct.forward(spec, y0v, S, t0v, tsv, N, thv, P)) {
      std::vector<double>& a = direct.adjoint_buffer(S + 1 + N + P);
      if (direct.backward(ctx.out_adj_vec.data, a.data(), a.data() + S,
                          a.data() + S + 1, a.data() + S + 1 + N)) {
        if (active.is_active(0) && ctx.in_adj[0].data)
          for (int64_t i = 0; i < S; ++i) ctx.in_adj[0].data[i] += a[(size_t)i];
        if (active.is_active(1) && ctx.in_adj[1].data)
          ctx.in_adj[1].data[0] += a[(size_t)S];
        if (active.is_active(2) && ctx.in_adj[2].data)
          for (int64_t i = 0; i < N; ++i)
            ctx.in_adj[2].data[i] += a[(size_t)(S + 1 + i)];
        if (active.is_active(3) && ctx.in_adj[3].data)
          for (int64_t i = 0; i < P; ++i)
            ctx.in_adj[3].data[i] += a[(size_t)(S + 1 + N + i)];
        return;
      }
    }
  }

  CallbackRunner local_runner;
  CallbackRunner& runner =
      ctx.state ? static_cast<OdeAdjointState*>(ctx.state)->fallback_runner
                : local_runner;
  if (spec.prog) runner.bind(spec.prog);
  stan::math::nested_rev_autodiff nested;
  Eigen::Matrix<var, Eigen::Dynamic, 1> y0(S);
  for (int64_t i = 0; i < S; ++i) y0(i) = ctx.in[0].data[i];
  var t0 = ctx.in[1].data[0];
  std::vector<var> ts;
  ts.reserve((size_t)N);
  for (int64_t i = 0; i < N; ++i) ts.emplace_back(ctx.in[2].data[i]);
  std::vector<var> theta;
  theta.reserve((size_t)P);
  for (int64_t i = 0; i < P; ++i) theta.emplace_back(ctx.in[3].data[i]);

  const auto solution = solve(spec, &runner, y0, t0, ts, theta, nullptr);
  var weighted = 0.0;
  for (int64_t n = 0; n < N; ++n)
    for (int64_t i = 0; i < S; ++i)
      weighted += ctx.out_adj_vec.data[n * S + i] * solution[(size_t)n][i];
  weighted.grad();

  if (active.is_active(0) && ctx.in_adj[0].data)
    for (int64_t i = 0; i < S; ++i) ctx.in_adj[0].data[i] += y0(i).adj();
  if (active.is_active(1) && ctx.in_adj[1].data)
    ctx.in_adj[1].data[0] += t0.adj();
  if (active.is_active(2) && ctx.in_adj[2].data)
    for (int64_t i = 0; i < N; ++i)
      ctx.in_adj[2].data[i] += ts[(size_t)i].adj();
  if (active.is_active(3) && ctx.in_adj[3].data)
    for (int64_t i = 0; i < P; ++i)
      ctx.in_adj[3].data[i] += theta[(size_t)i].adj();
}

}  // namespace

OdeAdjointMemoryCounts ode_adjoint_memory_counts(const KernelState& state) {
  return static_cast<const OdeAdjointState&>(state).direct.counts();
}

void register_ode_adjoint_kernels() {
  register_kernel(OP_ODE_ADJOINT, Kernel{ode_adjoint_fwd, ode_adjoint_bwd,
                                         nullptr, make_ode_adjoint_state});
}

}  // namespace stanli
