// DAE solve op, on doubles. SUNDIALS' IDAS solves the states and, for a
// gradient, the forward sensitivities of the active inputs; the residual is
// the model's compiled StanLIR program. The solve is Stan Math's dae_tol
// (dae_tol_impl, idas_integrator, idas_service, dae_system): the same
// checks, IDAS calls, options and errors. IDAS forms the residual's
// Jacobian itself by difference quotients, as it does for Stan Math. The
// sensitivity residual takes the residual's Jacobian rows from the program
// (one forward, one reverse sweep per output with a unit seed), the numbers
// that Stan Math takes from a var evaluation of the residual, and combines
// them in dae_system::idas_sens_res's order.
//
// Stan's DAE signature takes t0 and ts as data, so only yy0, yp0 and theta
// can be active. One solve per gradient, in the forward sweep, with the
// solution's Jacobian stashed for the backward one.
#include "solver_common.hpp"

#include <stanli/dae.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/err/check_flag_sundials.hpp>
#include <stan/math/prim/err/check_less.hpp>
#include <stan/math/prim/err/check_nonzero_size.hpp>
#include <stan/math/prim/err/check_positive.hpp>
#include <stan/math/prim/err/check_positive_finite.hpp>
#include <stan/math/prim/err/check_sorted.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

#include <idas/idas.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#include <exception>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

constexpr const char* kDaeFunction = "dae_tol";

struct DaeState : KernelState {
  CallbackRunner runner;
};

KernelState* make_dae_state(const KernelShape&) { return new DaeState(); }

// One IDAS solve: Stan Math's idas_service (memory, vectors, initial
// sensitivities) and dae_system (residual and sensitivity residual). The
// sensitivity lanes are yy0's when active, then yp0's, then theta's.
class DaeSolve {
 public:
  DaeSolve(const DaeSpec& spec, CallbackRunner& cb, const double* theta,
           int64_t N, bool yy_lanes, bool yp_lanes, bool theta_lanes, int64_t M)
      : spec_(spec),
        cb_(cb),
        theta_(theta),
        N_(N),
        M_(theta_lanes ? M : 0),
        ns_((yy_lanes ? N : 0) + (yp_lanes ? N : 0) + M_),
        yy_lanes_(yy_lanes),
        yp_lanes_(yp_lanes),
        theta_var_(theta_lanes) {}
  DaeSolve(const DaeSolve&) = delete;
  DaeSolve& operator=(const DaeSolve&) = delete;
  ~DaeSolve() {
    if (LS_) SUNLinSolFree(LS_);
    if (A_) SUNMatDestroy(A_);
    if (mem_) IDAFree(&mem_);
    if (nv_yy_) N_VDestroy(nv_yy_);
    if (nv_yp_) N_VDestroy(nv_yp_);
    if (nv_yys_) N_VDestroyVectorArray(nv_yys_, (int)ns_);
    if (nv_yps_) N_VDestroyVectorArray(nv_yps_, (int)ns_);
  }

  // Solves from (yy0, yp0) at t0 to each of ts. Writes the states into
  // out (ts.size() * N) and, with sensitivities, each output's row of the
  // Jacobian into J (rows of width W, yy0's columns at 0, yp0's at N and
  // theta's at 2 N; inactive inputs' columns are left as they are).
  void run(const double* yy0, const double* yp0, double t0,
           const std::vector<double>& ts, double rtol, double atol,
           int64_t max_num_steps, double* out, double* J, int64_t W) {
    using stan::math::idas_check;
    const int n = (int)N_;
    nv_yy_ = N_VNew_Serial(n, context_);
    if (!nv_yy_) throw std::bad_alloc();
    nv_yp_ = N_VNew_Serial(n, context_);
    if (!nv_yp_) throw std::bad_alloc();
    mem_ = IDACreate(context_);
    if (!mem_) throw std::bad_alloc();
    A_ = SUNDenseMatrix(n, n, context_);
    if (!A_) throw std::bad_alloc();
    LS_ = SUNLinSol_Dense(nv_yy_, A_, context_);
    if (!LS_) throw std::bad_alloc();
    for (int i = 0; i < n; ++i) {
      NV_Ith_S(nv_yy_, i) = yy0[i];
      NV_Ith_S(nv_yp_, i) = yp0[i];
    }
    CHECK_IDAS_CALL(IDAInit(mem_, idas_res, t0, nv_yy_, nv_yp_));
    CHECK_IDAS_CALL(IDASetUserData(mem_, static_cast<void*>(this)));
    CHECK_IDAS_CALL(IDASetLinearSolver(mem_, LS_, A_));
    const int ns = (int)ns_;
    if (ns > 0) {
      nv_yys_ = N_VCloneVectorArray(ns, nv_yy_);
      nv_yps_ = N_VCloneVectorArray(ns, nv_yp_);
      if (!nv_yys_ || !nv_yps_) throw std::bad_alloc();
      for (int is = 0; is < ns; ++is) {
        N_VConst(RCONST(0.0), nv_yys_[is]);
        N_VConst(RCONST(0.0), nv_yps_[is]);
      }
      if (yy_lanes_)
        for (int i = 0; i < n; ++i) NV_Ith_S(nv_yys_[i], i) = 1.0;
      if (yp_lanes_) {
        const int first = yy_lanes_ ? n : 0;
        for (int i = 0; i < n; ++i) NV_Ith_S(nv_yps_[i + first], i) = 1.0;
      }
      CHECK_IDAS_CALL(IDASensInit(mem_, ns, IDA_STAGGERED, idas_sens_res,
                                  nv_yys_, nv_yps_));
    }

    // idas_integrator::operator().
    void* mem = mem_;
    N_Vector& yy = nv_yy_;
    N_Vector& yp = nv_yp_;
    N_Vector* yys = nv_yys_;
    N_Vector* yps = nv_yps_;
    CHECK_IDAS_CALL(IDASStolerances(mem, rtol, atol));
    CHECK_IDAS_CALL(IDASetMaxNumSteps(mem, max_num_steps));
    if (ns > 0) {
      CHECK_IDAS_CALL(IDASensEEtolerances(mem));
      CHECK_IDAS_CALL(IDAGetSensConsistentIC(mem, yys, yps));
    }
    double t1 = t0;
    for (size_t i = 0; i < ts.size(); ++i) {
      check(IDASolve(mem, ts[i], &t1, yy, yp, IDA_NORMAL),
            "IDASolve(mem, ts[i], &t1, yy, yp, IDA_NORMAL)");
      if (ns > 0) check(IDAGetSens(mem, &t1, yys), "IDAGetSens(mem, &t1, yys)");
      for (int k = 0; k < n; ++k) {
        const int64_t o = (int64_t)i * N_ + k;
        out[o] = NV_Ith_S(yy, k);
        for (int j = 0; j < ns; ++j) J[o * W + column(j)] = NV_Ith_S(yys[j], k);
      }
    }
  }

 private:
  // The Jacobian column of sensitivity lane j.
  int64_t column(int j) const {
    const int64_t n_y = yy_lanes_ ? N_ : 0;
    const int64_t n_yp = yp_lanes_ ? N_ : 0;
    if (j < n_y) return j;
    if (j < n_y + n_yp) return N_ + (j - n_y);
    return 2 * N_ + (j - n_y - n_yp);
  }

  // An IDAS call's flag, as Stan Math's CHECK_IDAS_CALL reports it, after
  // the exception that a callback raised inside it: Stan Math's callbacks
  // throw through IDAS, ours return -1 and keep the exception.
  void check(int flag, const char* call) {
    if (error_) {
      std::exception_ptr e = error_;
      error_ = nullptr;
      std::rethrow_exception(e);
    }
    stan::math::idas_check(flag, call);
  }

  template <typename Fn>
  static int guarded(void* user, Fn&& fn) {
    auto* self = static_cast<DaeSolve*>(user);
    try {
      fn(*self);
      return 0;
    } catch (...) {
      self->error_ = std::current_exception();
      return -1;
    }
  }

  // dae_system::idas_res: the residual on doubles.
  static int idas_res(double t, N_Vector yy, N_Vector yp, N_Vector rr,
                      void* user) {
    return guarded(user, [&](DaeSolve& d) {
      run_callback(d.cb_, t, NV_DATA_S(yy), NV_DATA_S(yp), d.theta_,
                   d.spec_.x_r.data(), NV_DATA_S(rr));
    });
  }

  // dae_system::idas_sens_res. Row i of each lane j's residual is
  // sum_k (dF_i/dyy_k yys_j[k] + dF_i/dyp_k yps_j[k]), plus dF_i/dtheta_j
  // for a theta lane, each derivative read as a var's adjoint is (0 plus
  // the sweep's value).
  static int idas_sens_res(int ns, double t, N_Vector yy, N_Vector yp, N_Vector,
                           N_Vector* yys, N_Vector* yps, N_Vector* ress,
                           void* user, N_Vector, N_Vector, N_Vector) {
    return guarded(user, [&](DaeSolve& d) {
      const int n = (int)d.N_;
      const int m = (int)d.M_;
      for (int i = 0; i < ns; ++i) N_VConst(0.0, ress[i]);
      d.cb_.pack(t, NV_DATA_S(yy), NV_DATA_S(yp), d.theta_, d.spec_.x_r.data());
      d.f_.resize((size_t)d.spec_.prog->n_outputs());
      d.yy_adj_.resize((size_t)n);
      d.yp_adj_.resize((size_t)n);
      d.g_.resize((size_t)m);
      const int64_t n_theta = d.spec_.prog->callback.n_theta;
      d.cb_.jacobian_rows(d.f_.data(), [&](size_t row, const double* grad) {
        const int i = (int)row;
        for (int k = 0; k < n; ++k) {
          d.yy_adj_[(size_t)k] = 0.0 + grad[1 + k];
          d.yp_adj_[(size_t)k] = 0.0 + grad[1 + n + k];
        }
        for (int j = 0; j < ns; ++j) {
          auto yysp = N_VGetArrayPointer(yys[j]);
          auto ypsp = N_VGetArrayPointer(yps[j]);
          auto ressp = N_VGetArrayPointer(ress[j]);
          for (int k = 0; k < n; ++k) {
            ressp[i] +=
                d.yy_adj_[(size_t)k] * yysp[k] + d.yp_adj_[(size_t)k] * ypsp[k];
          }
        }
        if (d.theta_var_) {
          for (int j = 0; j < m; ++j)
            d.g_[(size_t)j] = j < n_theta ? 0.0 + grad[1 + 2 * n + j] : 0.0;
          for (int j = 0; j < m; ++j) {
            auto ressp = N_VGetArrayPointer(ress[ns - m + j]);
            ressp[i] += d.g_[(size_t)j];
          }
        }
      });
    });
  }

  const DaeSpec& spec_;
  CallbackRunner& cb_;
  const double* theta_;
  const int64_t N_, M_, ns_;
  const bool yy_lanes_, yp_lanes_, theta_var_;
  sundials::Context context_;
  N_Vector nv_yy_ = nullptr, nv_yp_ = nullptr;
  N_Vector* nv_yys_ = nullptr;
  N_Vector* nv_yps_ = nullptr;
  void* mem_ = nullptr;
  SUNMatrix A_ = nullptr;
  SUNLinearSolver LS_ = nullptr;
  std::vector<double> f_, yy_adj_, yp_adj_, g_;
  std::exception_ptr error_;
};

// dae_tol_impl's checks, in its order, with its messages.
void check_dae_arguments(const double* yy0, const double* yp0, int64_t S,
                         double t0, const std::vector<double>& ts, double rtol,
                         double atol, int64_t max_num_steps,
                         const double* theta, int64_t P,
                         const std::vector<double>& x_r) {
  using namespace stan::math;
  const char* func = kDaeFunction;
  const Eigen::Map<const Eigen::VectorXd> yy(yy0, (Eigen::Index)S);
  const Eigen::Map<const Eigen::VectorXd> yp(yp0, (Eigen::Index)S);
  check_finite(func, "initial state", yy);
  check_finite(func, "initial state derivative", yp);
  check_nonzero_size(func, "initial state", yy);
  check_nonzero_size(func, "initial state derivative", yp);
  check_finite(func, "initial time", t0);
  check_finite(func, "times", ts);
  check_nonzero_size(func, "times", ts);
  check_sorted(func, "times", ts);
  check_less(func, "initial time", t0, ts[0]);
  check_positive_finite(func, "relative_tolerance", rtol);
  check_positive_finite(func, "absolute_tolerance", atol);
  check_positive(func, "max_num_steps", max_num_steps);
  const std::vector<double> theta_values(theta, theta + P);
  check_finite("dae", "DAE parameters and data", theta_values);
  check_finite("dae", "DAE parameters and data", x_r);
}

void dae_fwd(KernelCtx& ctx) {
  const DaeSpec& spec = *static_cast<const DaeSpec*>(ctx.udata);
  const int64_t S = ctx.in[0].len;
  const int64_t P = ctx.in[2].len;
  if (ctx.n_in == 4 &&
      (ctx.in[3].len != 3 || (!values_only(ctx) && solver_activity(ctx).any())))
    throw std::invalid_argument(
        "runtime DAE controls require a value-only solve");
  if (ctx.in[1].len != S)
    throw std::invalid_argument(
        "dae: initial state and derivative differ in size");
  const uint8_t mask =
      values_only(ctx)
          ? 0
          : static_cast<uint8_t>(solver_activity(ctx).byte() & 0x7u);
  const double* controls = ctx.n_in == 4 ? ctx.in[3].data : nullptr;
  const double rtol = controls ? controls[0] : spec.rtol;
  const double atol = controls ? controls[1] : spec.atol;
  const int64_t max_steps =
      controls ? static_cast<int64_t>(controls[2]) : spec.max_steps;
  check_dae_arguments(ctx.in[0].data, ctx.in[1].data, S, spec.t0, spec.ts, rtol,
                      atol, max_steps, ctx.in[2].data, P, spec.x_r);
  if (!spec.prog) missing_callback_program("DAE residual");
  const ir::CallbackLayout& L = spec.prog->callback;
  if (L.n_y != S || L.n_yp != S || L.n_theta > P ||
      L.n_xr != (int64_t)spec.x_r.size() || spec.prog->n_outputs() != S)
    throw std::logic_error("DAE residual program and call disagree");
  if (ctx.out.len != (int64_t)spec.ts.size() * S)
    throw std::runtime_error("OP_DAE output shape does not match solve times");

  CallbackRunner local_runner;
  CallbackRunner& runner =
      ctx.state ? static_cast<DaeState*>(ctx.state)->runner : local_runner;
  runner.bind(spec.prog);
  const bool yy_lanes = (mask & 0x1u) != 0;
  const bool yp_lanes = (mask & 0x2u) != 0;
  const bool theta_lanes = (mask & 0x4u) != 0;
  const int64_t W = 2 * S + P;
  if (mask != 0) std::fill(ctx.scratch, ctx.scratch + ctx.out.len * W, 0.0);
  DaeSolve solve(spec, runner, ctx.in[2].data, S, yy_lanes, yp_lanes,
                 theta_lanes, P);
  solve.run(ctx.in[0].data, ctx.in[1].data, spec.t0, spec.ts, rtol, atol,
            max_steps, ctx.out.data, ctx.scratch, W);
}

void dae_bwd(KernelCtx& ctx) {
  scatter_jacobian_bwd(
      ctx, 0, 3, static_cast<uint8_t>(solver_activity(ctx).byte() & 0x7u));
}

int64_t dae_scratch(const KernelShape& shape) {
  return jacobian_scratch(shape, 0, 3, solver_activity(shape).any());
}

}  // namespace

void register_dae_kernels() {
  register_kernel(OP_DAE,
                  Kernel{dae_fwd, dae_bwd, dae_scratch, make_dae_state});
}

}  // namespace stanli
