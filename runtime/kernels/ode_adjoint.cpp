// CVODES adjoint-sensitivity ODE op.
//
// The op runs CVODES itself on doubles (DirectAdjoint), with the right-hand
// side a compiled callback. For a gradient the forward pass integrates with
// checkpoints and keeps them in the op's state, and the backward pass
// integrates the adjoint problem from them, its right-hand sides and
// quadratures being reverse sweeps of the program seeded with -yB. It takes
// the same steps, options, checks, errors and arithmetic as Stan Math's
// cvodes_integrator_adjoint_vari with every input a var. A value-only call
// (no active input, a values-only evaluation, or runtime controls) is Stan
// Math's solve with every input a double: CVode without checkpoints. Its
// vectors have fixed-length operations (fixed_nvector.hpp). CVODES' memory,
// the vectors, the linear solvers, the checkpoint interpolation workspace
// and the backward problem live in the op's state and are reinitialized for
// each call (DirectAdjoint::start); without a state, the call has its own.
// CVodeF still allocates a checkpoint list for each solve; the backward pass
// frees it with CVodeAdjReInit once it has used it. A call that fails frees
// the memory, and the next call creates it again.
#include "solver_common.hpp"

#include <stanli/fixed_nvector.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/optable.hpp>
#include <stan/math/prim/err/check_flag_sundials.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

#include <cvodes/cvodes.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

namespace stanli {
namespace {

constexpr const char* kAdjointFunction = "ode_adjoint_tol_ctl";

// The solve's options: the spec's, or the call's runtime controls.
struct AdjointControls {
  double relative_tolerance_forward = 0;
  std::vector<double> absolute_tolerance_forward;
  double relative_tolerance_backward = 0;
  std::vector<double> absolute_tolerance_backward;
  double relative_tolerance_quadrature = 0;
  double absolute_tolerance_quadrature = 0;
  long max_num_steps = 0;
  long num_steps_between_checkpoints = 0;
  int interpolation_polynomial = 0;
  int solver_forward = 0;
  int solver_backward = 0;

  static AdjointControls of(const OdeAdjointSpec& spec) {
    return {spec.relative_tolerance_forward,
            spec.absolute_tolerance_forward,
            spec.relative_tolerance_backward,
            spec.absolute_tolerance_backward,
            spec.relative_tolerance_quadrature,
            spec.absolute_tolerance_quadrature,
            spec.max_num_steps,
            spec.num_steps_between_checkpoints,
            spec.interpolation_polynomial,
            spec.solver_forward,
            spec.solver_backward};
  }
  // Runtime controls: rtol_f, atol_f[S], rtol_b, atol_b[S], rtol_q, atol_q,
  // max_num_steps, num_steps_between_checkpoints, interpolation_polynomial,
  // solver_forward, solver_backward (2 S + 9 values), as the kernel casts
  // them for ode_adjoint_tol_ctl.
  static AdjointControls of(const double* c, int64_t S) {
    return {c[0],
            std::vector<double>(c + 1, c + 1 + S),
            c[S + 1],
            std::vector<double>(c + S + 2, c + 2 * S + 2),
            c[2 * S + 2],
            c[2 * S + 3],
            static_cast<long>(c[2 * S + 4]),
            static_cast<long>(c[2 * S + 5]),
            static_cast<int>(c[2 * S + 6]),
            static_cast<int>(c[2 * S + 7]),
            static_cast<int>(c[2 * S + 8])};
  }
  auto tied() const {
    return std::tie(relative_tolerance_forward, absolute_tolerance_forward,
                    relative_tolerance_backward, absolute_tolerance_backward,
                    relative_tolerance_quadrature,
                    absolute_tolerance_quadrature, max_num_steps,
                    num_steps_between_checkpoints, interpolation_polynomial,
                    solver_forward, solver_backward);
  }
  bool operator==(const AdjointControls& o) const { return tied() == o.tied(); }
};

// Stan Math's cvodes_integrator_adjoint_vari, with the right-hand side a
// compiled callback and CVODES' memory and vectors owned by the op's state:
// with `checkpoints`, as Stan Math runs it for y0, t0, ts and theta all
// vars; without, as it runs it for all doubles (a plain CVode solve).
class DirectAdjoint {
 public:
  explicit DirectAdjoint(bool checkpoints) : checkpoints_(checkpoints) {}
  DirectAdjoint(const DirectAdjoint&) = delete;
  DirectAdjoint& operator=(const DirectAdjoint&) = delete;
  ~DirectAdjoint() { release(); }

  // The forward solve. Raises Stan Math's error for a call that it rejects
  // or fails on.
  void forward(const OdeAdjointSpec& spec, const AdjointControls& controls,
               const double* y0, int64_t S, double t0, const double* ts,
               int64_t N, const double* raw_theta, int64_t raw_P) {
    valid_ = false;
    if (!spec.prog) missing_callback_program("adjoint ODE function");
    check_arguments(controls, y0, S, t0, ts, N);
    if (!cb_) cb_.reset(spec.prog);
    const ir::CallbackLayout& L = spec.prog->callback;
    int64_t P = raw_P;
    const double* theta = cb_.bind_dyn_theta(raw_theta, raw_P, &P);
    const int64_t hdr_len = raw_P - P;
    if (L.n_y != S || L.n_yp != 0 || L.n_theta > P ||
        L.n_xr != (int64_t)spec.x_r.size())
      throw std::logic_error(
          "adjoint ODE right-hand side program and call disagree");
    spec_ = &spec;
    S_ = S;
    N_ = N;
    P_ = P;
    y0_.assign(y0, y0 + S);
    t0_ = t0;
    ts_.assign(ts, ts + N);
    if (P > 0)
      theta_.assign(theta, theta + P);
    else
      theta_.clear();
    if (!L.dyn_args.empty()) {
      if (hdr_len > 0)
        dyn_hdr_.assign(raw_theta, raw_theta + hdr_len);
      else
        dyn_hdr_.clear();
      // Point CallbackRunner's dynamic side-band at DirectAdjoint-owned
      // buffers so pointers remain valid across forward/backward calls.
      cb_.dyn_hdr = dyn_hdr_.empty() ? nullptr : dyn_hdr_.data();
      cb_.dyn_theta = P > L.n_theta ? theta_.data() + L.n_theta : nullptr;
      cb_.dyn_theta_len = P - L.n_theta;
      cb_.dyn_grad_buf.assign(static_cast<size_t>(cb_.dyn_theta_len), 0.0);
      cb_.dyn_theta_grad =
          cb_.dyn_grad_buf.empty() ? nullptr : cb_.dyn_grad_buf.data();
    } else {
      dyn_hdr_.clear();
      cb_.dyn_theta_grad = nullptr;
    }
    fast_cb_ = cb_.fast();
    vjp_cache_valid_ = false;
    vjp_fwd_valid_ = false;
    n_in_ = 1 + L.n_y + L.n_theta + L.n_xr;
    cb_.in.assign((size_t)n_in_, 0.0);
    if (L.n_theta > 0) std::copy_n(theta, L.n_theta, cb_.in.begin() + 1 + S);
    if (L.n_xr > 0)
      std::copy_n(spec.x_r.data(), L.n_xr, cb_.in.begin() + 1 + S + L.n_theta);
    cb_.out.resize((size_t)S);
    cb_.seed.resize((size_t)S);
    cb_.grad.resize((size_t)n_in_);
    seed_.resize((size_t)S);
    vjp_y_.resize((size_t)S);
    vjp_yB_.resize((size_t)S);
    use_jac_cache_ = L.dyn_args.empty() && !spec.prog->has_effect &&
                     S <= kMaxCachedJacStates;
    jac_cache_valid_ = false;
    if (use_jac_cache_) {
      jac_y_.resize((size_t)S);
      jac_Jy_.resize((size_t)(S * S));
      jac_Jth_.resize((size_t)(S * std::max<int64_t>(1, L.n_theta)));
      jac_f_.resize((size_t)S);
    }
    cb_err_.clear();
    // Stan Math checks the parameters and data once its solver exists, and
    // the right-hand side's length at its first call; neither can fail in
    // between.
    if (P > 0)
      stanli::checks::check_finite(
          kAdjointFunction, "ode parameters and data",
          Eigen::Map<const Eigen::VectorXd>(theta, (Eigen::Index)P));
    stanli::checks::check_finite(kAdjointFunction, "ode parameters and data",
                                 spec.x_r);
    stanli::checks::check_size_match(kAdjointFunction, "dy_dt",
                                     (size_t)spec.prog->n_outputs(), "states",
                                     (size_t)S);
    try {
      start(controls);
      double t_init = t0;
      y_.resize((size_t)(N * S));
      for (int64_t n = 0; n < N; ++n) {
        const double t_final = ts[n];
        if (t_final != t_init) {
          if (checkpoints_) {
            int ncheck;
            check(
                CVodeF(mem_, t_final, nv_forward_, &t_init, CV_NORMAL, &ncheck),
                "CVodeF(solver_->cvodes_mem_, t_final, "
                "solver_->nv_state_forward_, &t_init, CV_NORMAL, &ncheck)");
          } else {
            check(CVode(mem_, t_final, nv_forward_, &t_init, CV_NORMAL),
                  "CVode(solver_->cvodes_mem_, t_final, "
                  "solver_->nv_state_forward_, &t_init, CV_NORMAL)");
          }
        }
        std::copy(state_forward_.begin(), state_forward_.end(),
                  y_.begin() + n * S);
        t_init = t_final;
      }
    } catch (...) {
      release();
      throw;
    }
    valid_ = true;
  }

  bool holds(const AdjointControls& controls, const double* y0, int64_t S,
             double t0, const double* ts, int64_t N, const double* raw_theta,
             int64_t raw_P) const {
    if (!valid_) return false;
    const int64_t hdr_len = static_cast<int64_t>(dyn_hdr_.size());
    if (raw_P < hdr_len) return false;
    const int64_t P = raw_P - hdr_len;
    return S == S_ && N == N_ && P == P_ && t0 == t0_ &&
           controls == created_with_ && same(y0_, y0) && same(ts_, ts) &&
           same(dyn_hdr_, raw_theta) && same(theta_, raw_theta + hdr_len);
  }
  const double* solution() const { return y_.data(); }
  std::vector<double>& adjoint_buffer(int64_t n) {
    adjoint_.resize((size_t)n);
    return adjoint_;
  }

  // The backward pass of cvodes_integrator_adjoint_vari::chain, the output
  // adjoints in out_adj (N * S), after a forward with checkpoints. Writes
  // the inputs' adjoints, each 0 plus its integral as the var's adjoint
  // was. Raises Stan Math's error when the backward integration fails.
  void backward(const AdjointControls& controls, const double* out_adj,
                double* y0_adj, double* t0_adj, double* ts_adj,
                double* theta_adj) {
    if (!valid_ || !checkpoints_)
      throw std::logic_error("adjoint ODE backward pass without its forward");
    valid_ = false;
    fast_cb_ = cb_.fast();
    vjp_cache_valid_ = false;
    vjp_fwd_valid_ = false;
    try {
      // ts: d/dts[i] = adj(y(ts[i])) . f(ts[i], y(ts[i])).
      for (int64_t i = 0; i < N_; ++i) {
        rhs(ts_[(size_t)i], y_.data() + i * S_, f_.data());
        ts_adj[i] =
            0.0 + Eigen::Map<const Eigen::VectorXd>(out_adj + i * S_, S_)
                      .dot(Eigen::Map<const Eigen::VectorXd>(f_.data(), S_));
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
            initialize_backward(controls, t_init);
            backward_initialized_ = true;
          } else {
            check(CVodeReInitB(mem_, index_backward_, t_init, nv_backward_),
                  "CVodeReInitB(solver_->cvodes_mem_, index_backward_, "
                  "t_init, solver_->nv_state_backward_)");
            check(CVodeQuadReInitB(mem_, index_backward_, nv_quad_),
                  "CVodeQuadReInitB(solver_->cvodes_mem_, index_backward_, "
                  "solver_->nv_quad_)");
          }
          check(CVodeB(mem_, t_final, CV_NORMAL),
                "CVodeB(solver_->cvodes_mem_, t_final, CV_NORMAL)");
          check(CVodeGetB(mem_, index_backward_, &t_init, nv_backward_),
                "CVodeGetB(solver_->cvodes_mem_, index_backward_, &t_init, "
                "solver_->nv_state_backward_)");
          check(CVodeGetQuadB(mem_, index_backward_, &t_init, nv_quad_),
                "CVodeGetQuadB(solver_->cvodes_mem_, index_backward_, "
                "&t_init, solver_->nv_quad_)");
        }
      }
      // The checkpoints are used up: free them now rather than at the next
      // call's start, keeping the interpolation workspace and the backward
      // problem for that call.
      if (CVodeAdjReInit(mem_) < 0)
        throw std::runtime_error("CVODES reinitialization failed");
      rhs(t_init, y0_.data(), f_.data());
      *t0_adj =
          0.0 + -Eigen::Map<const Eigen::VectorXd>(state_backward_.data(), S_)
                     .dot(Eigen::Map<const Eigen::VectorXd>(f_.data(), S_));
      for (int64_t j = 0; j < S_; ++j)
        y0_adj[j] = 0.0 + state_backward_[(size_t)j];
      for (int64_t s = 0; s < P_; ++s) theta_adj[s] = 0.0 + quad_[(size_t)s];
    } catch (...) {
      release();
      throw;
    }
  }

  // Release transient checkpoint history left by an unconsumed forward (e.g.
  // reject() or exception unwind), keeping reusable CVODES allocations intact.
  void discard_pending() noexcept {
    if (!valid_) return;
    valid_ = false;
    if (mem_ && CVodeAdjReInit(mem_) < 0) release();
  }

  OdeAdjointMemoryCounts counts() const { return counts_; }

 private:
  static bool same(const std::vector<double>& a, const double* b) {
    return a.empty() ||
           std::memcmp(a.data(), b, a.size() * sizeof(double)) == 0;
  }

  // The checks of cvodes_integrator_adjoint_vari's constructor, in its
  // order, with its messages.
  static void check_arguments(const AdjointControls& c, const double* y0,
                              int64_t S, double t0, const double* ts,
                              int64_t N) {
    using namespace stan::math;
    const char* fn = kAdjointFunction;
    const Eigen::Map<const Eigen::VectorXd> y0_map(y0, (Eigen::Index)S);
    const std::vector<double> ts_vec(ts, ts + N);
    const Eigen::Map<const Eigen::VectorXd> atol_f(
        c.absolute_tolerance_forward.data(),
        (Eigen::Index)c.absolute_tolerance_forward.size());
    const Eigen::Map<const Eigen::VectorXd> atol_b(
        c.absolute_tolerance_backward.data(),
        (Eigen::Index)c.absolute_tolerance_backward.size());
    check_finite(fn, "initial state", y0_map);
    check_finite(fn, "initial time", t0);
    check_finite(fn, "times", ts_vec);
    check_nonzero_size(fn, "times", ts_vec);
    check_nonzero_size(fn, "initial state", y0_map);
    check_sorted(fn, "times", ts_vec);
    check_less(fn, "initial time", t0, ts_vec[0]);
    check_positive_finite(fn, "relative_tolerance_forward",
                          c.relative_tolerance_forward);
    check_positive_finite(fn, "absolute_tolerance_forward", atol_f);
    check_size_match(fn, "absolute_tolerance_forward", atol_f.size(), "states",
                     (size_t)S);
    check_positive_finite(fn, "relative_tolerance_backward",
                          c.relative_tolerance_backward);
    check_positive_finite(fn, "absolute_tolerance_backward", atol_b);
    check_size_match(fn, "absolute_tolerance_backward", atol_b.size(), "states",
                     (size_t)S);
    check_positive_finite(fn, "relative_tolerance_quadrature",
                          c.relative_tolerance_quadrature);
    check_positive_finite(fn, "absolute_tolerance_quadrature",
                          c.absolute_tolerance_quadrature);
    check_positive(fn, "max_num_steps", c.max_num_steps);
    check_positive(fn, "num_steps_between_checkpoints",
                   c.num_steps_between_checkpoints);
    // for polynomial: 1=CV_HERMITE / 2=CV_POLYNOMIAL
    if (c.interpolation_polynomial != 1 && c.interpolation_polynomial != 2)
      invalid_argument(fn, "interpolation_polynomial",
                       c.interpolation_polynomial, "",
                       ", must be 1 for Hermite or 2 for polynomial "
                       "interpolation of ODE solution");
    // 1=Adams=CV_ADAMS, 2=BDF=CV_BDF
    if (c.solver_forward != 1 && c.solver_forward != 2)
      invalid_argument(fn, "solver_forward", c.solver_forward, "",
                       ", must be 1 for Adams or 2 for BDF forward solver");
    if (c.solver_backward != 1 && c.solver_backward != 2)
      invalid_argument(fn, "solver_backward", c.solver_backward, "",
                       ", must be 1 for Adams or 2 for BDF backward solver");
  }

  // A CVODES call's flag, as Stan Math's CHECK_CVODES_CALL reports it, after
  // the exception that a callback raised inside it: Stan Math's callbacks
  // throw through CVODES, ours return -1 and keep the exception.
  void check(int flag, const char* call) {
    cb_err_.rethrow();
    stan::math::cvodes_check(flag, call);
  }

  // CVODES' memory at (t0_, y0_). The first call creates it; later calls
  // with the same controls and sizes reinitialize it in place. CVodeReInit
  // and CVodeAdjReInit set every field of the step, its counters and the
  // checkpoint list as CVodeInit and CVodeAdjInit do, and keep the
  // tolerances, the linear solvers, the interpolation data that each step
  // overwrites, and the backward problem, which CVodeReInitB and
  // CVodeQuadReInitB restart. They also keep the optional inputs, and the
  // backward pass changes one: replaying the forward solve from its first
  // checkpoint sets the initial step to the last solve's (CVAckpntGet), so
  // the options are set again as on new memory. A solve then gives the bits
  // of a solve on new memory, without its allocations.
  void start(const AdjointControls& controls) {
    if (mem_ && controls == created_with_ && created_S_ == S_ &&
        created_P_ == P_) {
      std::copy(y0_.begin(), y0_.end(), state_forward_.begin());
      set_cvodes_options(mem_, controls.max_num_steps);
      if (CVodeReInit(mem_, t0_, nv_forward_) < 0 ||
          (checkpoints_ && CVodeAdjReInit(mem_) < 0))
        throw std::runtime_error("CVODES reinitialization failed");
      ++counts_.reused;
      return;
    }
    create(controls);
  }

  template <typename T>
  static T require_alloc(T p) {
    if (!p) throw std::bad_alloc();
    return p;
  }

  // CVODES' memory and vectors, as cvodes_solver sets them up.
  void create(const AdjointControls& c) {
    using stan::math::cvodes_check;
    release();
    ++counts_.created;
    if (SUNContext_Create(nullptr, &context_) != 0) throw std::bad_alloc();
    state_forward_ = y0_;
    state_backward_.assign((size_t)S_, 0.0);
    quad_.assign((size_t)P_, 0.0);
    f_.assign((size_t)S_, 0.0);
    atol_forward_ = c.absolute_tolerance_forward;
    atol_backward_ = c.absolute_tolerance_backward;
    nv_forward_ = vec(state_forward_);
    nv_backward_ = vec(state_backward_);
    nv_quad_ = vec(quad_);
    nv_atol_forward_ = vec(atol_forward_);
    nv_atol_backward_ = vec(atol_backward_);
    a_forward_ = require_alloc(SUNDenseMatrix(S_, S_, context_));
    a_backward_ = require_alloc(SUNDenseMatrix(S_, S_, context_));
    ls_forward_ = require_alloc(
        make_fast_dense_linsol(nv_forward_, a_forward_, context_, S_));
    ls_backward_ = require_alloc(
        make_fast_dense_linsol(nv_backward_, a_backward_, context_, S_));
    mem_ = CVodeCreate(c.solver_forward, context_);
    if (!mem_)
      throw std::runtime_error("CVodeCreate failed to allocate memory");
    CHECK_CVODES_CALL(CVodeInit(mem_, &cv_rhs, t0_, nv_forward_));
    CHECK_CVODES_CALL(CVodeSetUserData(mem_, this));
    set_cvodes_options(mem_, c.max_num_steps);
    CHECK_CVODES_CALL(CVodeSVtolerances(mem_, c.relative_tolerance_forward,
                                        nv_atol_forward_));
    CHECK_CVODES_CALL(CVodeSetLinearSolver(mem_, ls_forward_, a_forward_));
    CHECK_CVODES_CALL(CVodeSetJacFn(mem_, &cv_jacobian));
    if (checkpoints_)
      CHECK_CVODES_CALL(CVodeAdjInit(mem_, c.num_steps_between_checkpoints,
                                     c.interpolation_polynomial));
    created_with_ = c;
    created_S_ = S_;
    created_P_ = P_;
  }
  // The backward problem, as cvodes_integrator_adjoint_vari::chain sets it
  // up at its first backward integration.
  void initialize_backward(const AdjointControls& c, double t_init) {
    check(CVodeCreateB(mem_, c.solver_backward, &index_backward_),
          "CVodeCreateB(solver_->cvodes_mem_, solver_backward_, "
          "&index_backward_)");
    check(CVodeSetUserDataB(mem_, index_backward_, this),
          "CVodeSetUserDataB(solver_->cvodes_mem_, index_backward_, "
          "reinterpret_cast<void*>(this))");
    check(CVodeInitB(mem_, index_backward_, &cv_rhs_adj, t_init, nv_backward_),
          "CVodeInitB(solver_->cvodes_mem_, index_backward_, "
          "&cvodes_integrator_adjoint_vari::cv_rhs_adj, t_init, "
          "solver_->nv_state_backward_)");
    check(CVodeSVtolerancesB(mem_, index_backward_,
                             c.relative_tolerance_backward, nv_atol_backward_),
          "CVodeSVtolerancesB(solver_->cvodes_mem_, index_backward_, "
          "relative_tolerance_backward_, "
          "solver_->nv_absolute_tolerance_backward_)");
    check(CVodeSetMaxNumStepsB(mem_, index_backward_, c.max_num_steps),
          "CVodeSetMaxNumStepsB(solver_->cvodes_mem_, index_backward_, "
          "max_num_steps_)");
    check(
        CVodeSetLinearSolverB(mem_, index_backward_, ls_backward_, a_backward_),
        "CVodeSetLinearSolverB(solver_->cvodes_mem_, index_backward_, "
        "solver_->LS_backward_, solver_->A_backward_)");
    check(CVodeSetJacFnB(mem_, index_backward_, &cv_jacobian_adj),
          "CVodeSetJacFnB(solver_->cvodes_mem_, index_backward_, "
          "&cvodes_integrator_adjoint_vari::cv_jacobian_rhs_adj_states)");
    check(CVodeQuadInitB(mem_, index_backward_, &cv_quad_rhs_adj, nv_quad_),
          "CVodeQuadInitB(solver_->cvodes_mem_, index_backward_, "
          "&cvodes_integrator_adjoint_vari::cv_quad_rhs_adj, "
          "solver_->nv_quad_)");
    check(CVodeQuadSStolerancesB(mem_, index_backward_,
                                 c.relative_tolerance_quadrature,
                                 c.absolute_tolerance_quadrature),
          "CVodeQuadSStolerancesB(solver_->cvodes_mem_, index_backward_, "
          "relative_tolerance_quadrature_, absolute_tolerance_quadrature_)");
    check(CVodeSetQuadErrConB(mem_, index_backward_, SUNTRUE),
          "CVodeSetQuadErrConB(solver_->cvodes_mem_, index_backward_, "
          "SUNTRUE)");
  }
  N_Vector vec(std::vector<double>& data) {
    N_Vector v = require_alloc(
        N_VMake_Serial((sunindextype)data.size(), data.data(), context_));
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
    created_S_ = created_P_ = -1;
    backward_initialized_ = false;
    valid_ = false;
  }

  static bool bits_equal(double a, double b) noexcept {
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(double));
    std::memcpy(&ub, &b, sizeof(double));
    return ua == ub;
  }
  static bool doubles_bits_equal(const double* a, const double* b,
                                 int64_t n) noexcept {
    for (int64_t i = 0; i < n; ++i)
      if (!bits_equal(a[i], b[i])) return false;
    return true;
  }
  static void doubles_copy(double* dst, const double* src, int64_t n) noexcept {
    if (n <= 4) {
      for (int64_t i = 0; i < n; ++i) dst[i] = src[i];
    } else {
      std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(double));
    }
  }
  static constexpr int64_t kMaxCachedJacStates = 32;
  void fill_inputs(const double* t, const double* y,
                   const double* inputs[4]) const {
    const ir::CallbackLayout& L = spec_->prog->callback;
    inputs[0] = t;
    inputs[1] = y;
    inputs[2] = nullptr;
    inputs[3] = nullptr;
    size_t n_in = 2;
    if (L.n_theta) inputs[n_in++] = theta_.data();
    if (L.n_xr) inputs[n_in++] = spec_->x_r.data();
  }
  void load_cb_in(double t, const double* y) {
    cb_.in[0] = t;
    std::copy(y, y + S_, cb_.in.begin() + 1);
  }
  void fill_dense_jacobian(SUNMatrix J, const double* jy) const {
    for (int64_t c = 0; c < S_; ++c)
      for (int64_t r = 0; r < S_; ++r)
        SM_ELEMENT_D(J, (sunindextype)r, c) = 0.0 + jy[r * S_ + c];
  }
  // Populate (jac_Jy_, jac_Jth_) at (t, y) via direct Jacobian (or
  // interpreter callback_jacobian), reusing cached entries on bitwise (t, y).
  void ensure_jac(double t, const double* y) {
    if (jac_cache_valid_ && bits_equal(t, jac_t_) &&
        doubles_bits_equal(y, jac_y_.data(), S_))
      return;
    const ir::CallbackLayout& L = spec_->prog->callback;
    const double* inputs[4];
    fill_inputs(&t, y, inputs);
    double* cols[4] = {nullptr, jac_Jy_.data(), nullptr, nullptr};
    const int64_t stride[4] = {0, S_, L.n_theta, 0};
    if (L.n_theta) cols[2] = jac_Jth_.data();
    if (L.dyn_args.empty() && !fast_cb_.has_jac() && fast_cb_.has_vjp()) {
      const size_t grad_len = static_cast<size_t>(1 + S_ + L.n_theta + L.n_xr);
      cb_.seed.assign(static_cast<size_t>(S_), 0.0);
      if (cb_.grad.size() != grad_len) cb_.grad.resize(grad_len);
      bool all_ok = true;
      for (int64_t r = 0; r < S_; ++r) {
        struct SeedGuard {
          double& s;
          ~SeedGuard() { s = 0.0; }
        } seed_guard{cb_.seed[static_cast<size_t>(r)]};
        cb_.seed[static_cast<size_t>(r)] = 1.0;
        const bool ok = CallbackRunner::call_vjp_flat(
            fast_cb_, inputs, cb_.seed.data(), cb_.grad.data(),
            /*reuse_fwd=*/r > 0);
        if (!ok) {
          all_ok = false;
          break;
        }
        for (int64_t c = 0; c < S_; ++c)
          jac_Jy_[static_cast<size_t>(r * S_ + c)] =
              0.0 + cb_.grad[static_cast<size_t>(1 + c)];
        for (int64_t c = 0; c < L.n_theta; ++c)
          jac_Jth_[static_cast<size_t>(r * L.n_theta + c)] =
              0.0 + cb_.grad[static_cast<size_t>(1 + S_ + c)];
      }
      if (all_ok) {
        jac_t_ = t;
        doubles_copy(jac_y_.data(), y, S_);
        jac_cache_valid_ = true;
        return;
      }
    }
    const ir::JacobianIo io{inputs, jac_f_.data(), cols, stride};
    CallbackRunner::call_jac_flat(fast_cb_, io, cb_);
    jac_t_ = t;
    doubles_copy(jac_y_.data(), y, S_);
    jac_cache_valid_ = true;
  }
  // f(t, y) at theta, on doubles.
  void rhs(double t, const double* y, double* f) {
    vjp_fwd_valid_ = false;
    if (CallbackRunner::call_values_flat(fast_cb_, spec_->prog->callback, t, y,
                                         nullptr, theta_.data(),
                                         spec_->x_r.data(), f))
      return;
    load_cb_in(t, y);
    cb_.values(f);
  }
  // (-yB)^T d f / d in at (t, y): cb_.grad. Caches the full VJP for identical
  // bitwise (t, y, yB), and reuses the forward tape for identical bitwise
  // (t, y) across consecutive cv_rhs_adj / cv_quad_rhs_adj calls. Disabled
  // when the callback has observable effects (e.g. print) so every call runs.
  void sweep_cached(double t, const double* y, const double* yB) {
    const bool allow_cache = !spec_->prog->has_effect;
    const bool same_ty = allow_cache && (vjp_cache_valid_ || vjp_fwd_valid_) &&
                         bits_equal(t, vjp_t_) &&
                         doubles_bits_equal(y, vjp_y_.data(), S_);
    if (allow_cache && vjp_cache_valid_ && same_ty &&
        doubles_bits_equal(yB, vjp_yB_.data(), S_))
      return;
    const bool reuse_fwd = allow_cache && vjp_fwd_valid_ && same_ty;
    for (int64_t i = 0; i < S_; ++i) seed_[(size_t)i] = -yB[i];
    const double* inputs[4];
    fill_inputs(&t, y, inputs);
    if (CallbackRunner::call_vjp_flat(fast_cb_, inputs, seed_.data(),
                                      cb_.grad.data(), reuse_fwd)) {
      vjp_fwd_valid_ = allow_cache;
    } else {
      load_cb_in(t, y);
      cb_.forward(cb_.in.data(), cb_.out.data());
      cb_.backward(seed_.data(), cb_.grad.data());
      vjp_fwd_valid_ = false;
    }
    if (allow_cache) {
      vjp_t_ = t;
      if (!same_ty) doubles_copy(vjp_y_.data(), y, S_);
      doubles_copy(vjp_yB_.data(), yB, S_);
      vjp_cache_valid_ = true;
    } else {
      vjp_cache_valid_ = false;
    }
  }

  template <typename Fn>
  static int guarded(void* user, Fn&& fn) {
    auto* self = static_cast<DirectAdjoint*>(user);
    return self->cb_err_.guard([&] { fn(*self); });
  }
  static int cv_rhs(realtype t, N_Vector y, N_Vector ydot, void* user) {
    return guarded(user, [&](DirectAdjoint& a) {
      a.rhs(t, NV_DATA_S(y), NV_DATA_S(ydot));
    });
  }
  // J = d f / d y: cached direct Jacobian for small pure callbacks, otherwise
  // direct Jacobian when available or one reverse sweep per row.
  void jacobian(double t, const double* y, SUNMatrix J) {
    if (use_jac_cache_) {
      ensure_jac(t, y);
      fill_dense_jacobian(J, jac_Jy_.data());
      return;
    }
    vjp_cache_valid_ = false;
    vjp_fwd_valid_ = false;
    if (fast_cb_.has_jac()) {
      jac_Jy_.resize((size_t)(S_ * S_));
      jac_f_.resize((size_t)S_);
      const double* inputs[4];
      fill_inputs(&t, y, inputs);
      double* cols[4] = {nullptr, jac_Jy_.data(), nullptr, nullptr};
      const int64_t stride[4] = {0, S_, 0, 0};
      const ir::JacobianIo io{inputs, jac_f_.data(), cols, stride};
      CallbackRunner::call_jac_flat(fast_cb_, io, cb_);
      fill_dense_jacobian(J, jac_Jy_.data());
      return;
    }
    load_cb_in(t, y);
    cb_.jacobian_rows(cb_.out.data(), [&](size_t r, const double* g) {
      for (int64_t c = 0; c < S_; ++c)
        SM_ELEMENT_D(J, (sunindextype)r, c) = 0.0 + g[1 + c];
    });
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
      double* out = NV_DATA_S(yBdot);
      if (a.use_jac_cache_) {
        a.ensure_jac(t, NV_DATA_S(y));
        const double* yb = NV_DATA_S(yB);
        const double* jy = a.jac_Jy_.data();
        const int64_t S = a.S_;
        if (S == 1) {
          out[0] = 0.0 + (-yb[0]) * jy[0];
        } else if (S == 2) {
          const double s0 = -yb[0], s1 = -yb[1];
          out[0] = 0.0 + (s0 * jy[0] + s1 * jy[2]);
          out[1] = 0.0 + (s0 * jy[1] + s1 * jy[3]);
        } else {
          std::fill_n(out, S, 0.0);
          for (int64_t r = 0; r < S; ++r) {
            const double sr = -yb[r];
            const double* row = jy + r * S;
            for (int64_t c = 0; c < S; ++c) out[c] += sr * row[c];
          }
          for (int64_t c = 0; c < S; ++c) out[c] = 0.0 + out[c];
        }
        return;
      }
      a.sweep_cached(t, NV_DATA_S(y), NV_DATA_S(yB));
      for (int64_t i = 0; i < a.S_; ++i)
        out[i] = 0.0 + a.cb_.grad[(size_t)(1 + i)];
    });
  }
  // qBdot = -yB^T d f / d theta.
  static int cv_quad_rhs_adj(realtype t, N_Vector y, N_Vector yB,
                             N_Vector qBdot, void* user) {
    return guarded(user, [&](DirectAdjoint& a) {
      double* out = NV_DATA_S(qBdot);
      const int64_t n_theta = a.spec_->prog->callback.n_theta;
      if (a.use_jac_cache_) {
        if (n_theta > 0) {
          a.ensure_jac(t, NV_DATA_S(y));
          const double* yb = NV_DATA_S(yB);
          const double* jth = a.jac_Jth_.data();
          std::fill_n(out, n_theta, 0.0);
          for (int64_t r = 0; r < a.S_; ++r) {
            const double sr = -yb[r];
            const double* row = jth + r * n_theta;
            for (int64_t s = 0; s < n_theta; ++s) out[s] += sr * row[s];
          }
          for (int64_t s = 0; s < n_theta; ++s) out[s] = 0.0 + out[s];
        }
        std::fill(out + n_theta, out + a.P_, 0.0);
        return;
      }
      a.sweep_cached(t, NV_DATA_S(y), NV_DATA_S(yB));
      for (int64_t s = 0; s < a.P_; ++s) {
        if (s < n_theta)
          out[s] = 0.0 + a.cb_.grad[(size_t)(1 + a.S_ + s)];
        else if (a.cb_.dyn_theta_grad && (s - n_theta) < a.cb_.dyn_theta_len)
          out[s] = 0.0 + a.cb_.dyn_theta_grad[s - n_theta];
        else
          out[s] = 0.0;
      }
    });
  }
  // The Jacobian of the adjoint problem: -(d f / d y)^T.
  static int cv_jacobian_adj(realtype t, N_Vector y, N_Vector, N_Vector,
                             SUNMatrix J, void* user, N_Vector, N_Vector,
                             N_Vector) {
    return guarded(user, [&](DirectAdjoint& a) {
      if (a.use_jac_cache_) {
        a.ensure_jac(t, NV_DATA_S(y));
        const double* jy = a.jac_Jy_.data();
        const int64_t S = a.S_;
        for (int64_t c = 0; c < S; ++c)
          for (int64_t r = 0; r < S; ++r)
            SM_ELEMENT_D(J, (sunindextype)c, r) = -(0.0 + jy[r * S + c]);
        return;
      }
      a.jacobian(t, NV_DATA_S(y), J);
      Eigen::Map<Eigen::MatrixXd> m(SM_DATA_D(J), a.S_, a.S_);
      m.transposeInPlace();
      m.array() *= -1.0;
    });
  }

  const bool checkpoints_;
  const OdeAdjointSpec* spec_ = nullptr;
  CallbackRunner cb_;
  ir::FastCallbackFn fast_cb_;
  int64_t S_ = 0, N_ = 0, P_ = 0, n_in_ = 0;
  double t0_ = 0;
  double vjp_t_ = 0;
  double jac_t_ = 0;
  bool vjp_cache_valid_ = false;
  bool vjp_fwd_valid_ = false;
  bool use_jac_cache_ = false;
  bool jac_cache_valid_ = false;
  std::vector<double> y0_, ts_, theta_, dyn_hdr_, y_, f_, adjoint_, seed_,
      vjp_y_, vjp_yB_, jac_y_, jac_Jy_, jac_Jth_, jac_f_;
  std::vector<double> state_forward_, state_backward_, quad_, atol_forward_,
      atol_backward_;
  SUNContext context_ = nullptr;
  void* mem_ = nullptr;
  N_Vector nv_forward_ = nullptr, nv_backward_ = nullptr, nv_quad_ = nullptr,
           nv_atol_forward_ = nullptr, nv_atol_backward_ = nullptr;
  SUNMatrix a_forward_ = nullptr, a_backward_ = nullptr;
  SUNLinearSolver ls_forward_ = nullptr, ls_backward_ = nullptr;
  // What the memory was created for (start).
  AdjointControls created_with_;
  int64_t created_S_ = -1, created_P_ = -1;
  int index_backward_ = 0;
  bool backward_initialized_ = false;
  bool valid_ = false;
  CallbackError cb_err_;
  OdeAdjointMemoryCounts counts_;
};

struct OdeAdjointState : KernelState {
  // The gradient's solves, with checkpoints, and the value-only ones.
  DirectAdjoint direct{true};
  DirectAdjoint values{false};
  void discard_pending() noexcept override { direct.discard_pending(); }
};

KernelState* make_ode_adjoint_state(const KernelShape&) {
  return new OdeAdjointState();
}

// The solve's controls: the call's runtime controls (input 4), else the
// spec's.
AdjointControls adjoint_controls(const KernelCtx& ctx,
                                 const OdeAdjointSpec& spec) {
  const int64_t S = ctx.in[0].len;
  if (ctx.n_in != 5) return AdjointControls::of(spec);
  if (ctx.in[4].len != 2 * S + 9)
    throw std::invalid_argument("adjoint ODE control count mismatch");
  return AdjointControls::of(ctx.in[4].data, S);
}

DirectAdjoint& acquire_solver(KernelCtx& ctx, bool gradient,
                              std::unique_ptr<DirectAdjoint>& local) {
  auto* state = static_cast<OdeAdjointState*>(ctx.state);
  if (!state) {
    local = std::make_unique<DirectAdjoint>(gradient);
    return *local;
  }
  return gradient ? state->direct : state->values;
}

void ode_adjoint_fwd(KernelCtx& ctx) {
  const OdeAdjointSpec& spec = *static_cast<const OdeAdjointSpec*>(ctx.udata);
  const int64_t S = ctx.in[0].len;
  const bool active = solver_activity(ctx).any();
  const AdjointControls controls = adjoint_controls(ctx, spec);
  // A gradient's forward solve keeps checkpoints, as Stan Math's does with
  // var inputs; a value-only one is Stan Math's all-double solve.
  std::unique_ptr<DirectAdjoint> local;
  DirectAdjoint& solver =
      acquire_solver(ctx, active && !values_only(ctx), local);
  const int64_t N = ctx.in[2].len;
  solver.forward(spec, controls, ctx.in[0].data, S, ctx.in[1].data[0],
                 ctx.in[2].data, N, ctx.in[3].data, ctx.in[3].len);
  if (N * S != ctx.out.len)
    throw std::runtime_error(
        "ode_adjoint_tol_ctl: result shape disagrees with output times");
  std::copy(solver.solution(), solver.solution() + ctx.out.len, ctx.out.data);
}

void ode_adjoint_bwd(KernelCtx& ctx) {
  const SolverActivity active = solver_activity(ctx);
  if (!active.any()) return;
  const OdeAdjointSpec& spec = *static_cast<const OdeAdjointSpec*>(ctx.udata);
  const int64_t S = ctx.in[0].len, N = ctx.in[2].len;
  const double* raw_th = ctx.in[3].data;
  const int64_t raw_P = ctx.in[3].len;
  int64_t hdr_len = 0, P = raw_P;
  if (spec.prog && !spec.prog->callback.dyn_args.empty()) {
    for (const ir::CallbackArgLayout& a : spec.prog->callback.dyn_args)
      hdr_len += a.rank;
    if (raw_P < hdr_len + spec.prog->callback.n_theta)
      throw std::invalid_argument(
          "dynamic callback packed theta buffer is too short");
    P = raw_P - hdr_len;
  }
  const AdjointControls controls = adjoint_controls(ctx, spec);
  std::unique_ptr<DirectAdjoint> local;
  DirectAdjoint& direct = acquire_solver(ctx, true, local);
  const double *y0v = ctx.in[0].data, *tsv = ctx.in[2].data;
  const double t0v = ctx.in[1].data[0];
  // The forward solve of these inputs, unless the state still holds it
  // (another call of the site may have run since).
  if (!direct.holds(controls, y0v, S, t0v, tsv, N, raw_th, raw_P))
    direct.forward(spec, controls, y0v, S, t0v, tsv, N, raw_th, raw_P);
  std::vector<double>& a = direct.adjoint_buffer(S + 1 + N + P);
  direct.backward(controls, ctx.out_adj_vec.data, a.data(), a.data() + S,
                  a.data() + S + 1, a.data() + S + 1 + N);
  auto accum = [&](int slot, int64_t off, int64_t n, int64_t dst_off = 0) {
    if (active.is_active(slot) && ctx.in_adj[slot].data && n > 0)
      for (int64_t i = 0; i < n; ++i)
        ctx.in_adj[slot].data[dst_off + i] += a[(size_t)(off + i)];
  };
  accum(0, 0, S);
  accum(1, S, 1);
  accum(2, S + 1, N);
  accum(3, S + 1 + N, P, hdr_len);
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
