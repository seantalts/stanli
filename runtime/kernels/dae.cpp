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
#include <stanli/math_checks.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stan/math/prim/err/check_flag_sundials.hpp>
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

// Reusable IDAS solver workspace cached in DaeState so repeated gradient calls
// skip SUNDIALS context/memory/matrix/linear-solver creation.
struct DaeUserData {
  const DaeSpec* spec = nullptr;
  CallbackRunner* cb = nullptr;
  ir::FastCallbackFn fast_cb;
  const double* theta = nullptr;
  int64_t N = 0;
  int64_t M = 0;
  int64_t ns = 0;
  bool yy_lanes = false;
  bool yp_lanes = false;
  bool theta_var = false;
  std::vector<double> f, yy_adj, yp_adj, g;
  std::vector<double> J_yy, J_yp, J_th;
  CallbackError cb_err;
};

struct DaeCache {
  sundials::Context context;
  DaeUserData user_data;
  N_Vector nv_yy = nullptr;
  N_Vector nv_yp = nullptr;
  N_Vector* nv_yys = nullptr;
  N_Vector* nv_yps = nullptr;
  void* mem = nullptr;
  SUNMatrix A = nullptr;
  SUNLinearSolver LS = nullptr;
  int n_states = 0;
  int n_sens = 0;
  bool initialized = false;
  bool sens_initialized = false;
  bool jac_set = false;
  bool jac_enabled = false;

  DaeCache() = default;
  DaeCache(const DaeCache&) = delete;
  DaeCache& operator=(const DaeCache&) = delete;
  ~DaeCache() { reset(); }

  void reset() {
    if (LS) {
      SUNLinSolFree(LS);
      LS = nullptr;
    }
    if (A) {
      SUNMatDestroy(A);
      A = nullptr;
    }
    if (mem) IDAFree(&mem);
    if (nv_yys) {
      N_VDestroyVectorArray(nv_yys, n_sens);
      nv_yys = nullptr;
    }
    if (nv_yps) {
      N_VDestroyVectorArray(nv_yps, n_sens);
      nv_yps = nullptr;
    }
    if (nv_yy) {
      N_VDestroy(nv_yy);
      nv_yy = nullptr;
    }
    if (nv_yp) {
      N_VDestroy(nv_yp);
      nv_yp = nullptr;
    }
    n_states = 0;
    n_sens = 0;
    initialized = false;
    sens_initialized = false;
    jac_set = false;
    jac_enabled = false;
  }
};

struct DaeState : KernelState {
  CallbackRunner runner;
  DaeCache cache;
  std::vector<double> dyn_scratch;
  int64_t dyn_hdr_len = 0;
  int64_t dyn_theta_len = 0;
};

KernelState* make_dae_state(const KernelShape&) { return new DaeState(); }

// One IDAS solve: Stan Math's idas_service (memory, vectors, initial
// sensitivities) and dae_system (residual and sensitivity residual). The
// sensitivity lanes are yy0's when active, then yp0's, then theta's.
class DaeSolve {
 public:
  DaeSolve(DaeCache& cache, const DaeSpec& spec, CallbackRunner& cb,
           const double* theta, int64_t N, bool yy_lanes, bool yp_lanes,
           bool theta_lanes, int64_t M)
      : cache_(cache),
        N_(N),
        M_(theta_lanes ? M : 0),
        ns_((yy_lanes ? N : 0) + (yp_lanes ? N : 0) + M_),
        yy_lanes_(yy_lanes),
        yp_lanes_(yp_lanes),
        theta_var_(theta_lanes) {
    DaeUserData& ud = cache_.user_data;
    ud.spec = &spec;
    ud.cb = &cb;
    ud.fast_cb = cb.fast();
    ud.theta = theta;
    ud.N = N_;
    ud.M = M_;
    ud.ns = ns_;
    ud.yy_lanes = yy_lanes_;
    ud.yp_lanes = yp_lanes_;
    ud.theta_var = theta_var_;
    ud.cb_err.clear();
  }
  DaeSolve(const DaeSolve&) = delete;
  DaeSolve& operator=(const DaeSolve&) = delete;

  // Solves from (yy0, yp0) at t0 to each of ts. Writes the states into
  // out (ts.size() * N) and, with sensitivities, each output's row of the
  // Jacobian into J (rows of width W, yy0's columns at 0, yp0's at N and
  // theta's at 2 N; inactive inputs' columns are left as they are).
  void run(const double* yy0, const double* yp0, double t0,
           const std::vector<double>& ts, double rtol, double atol,
           int64_t max_num_steps, double* out, double* J, int64_t W) {
    using stan::math::idas_check;
    const int n = (int)N_;
    const int ns = (int)ns_;
    if (!cache_.mem || cache_.n_states != n || cache_.n_sens != ns) {
      cache_.reset();
      cache_.nv_yy = N_VNew_Serial(n, cache_.context);
      if (!cache_.nv_yy) throw std::bad_alloc();
      cache_.nv_yp = N_VNew_Serial(n, cache_.context);
      if (!cache_.nv_yp) {
        cache_.reset();
        throw std::bad_alloc();
      }
      cache_.mem = IDACreate(cache_.context);
      if (!cache_.mem) {
        cache_.reset();
        throw std::bad_alloc();
      }
      cache_.A = SUNDenseMatrix(n, n, cache_.context);
      if (!cache_.A) {
        cache_.reset();
        throw std::bad_alloc();
      }
      cache_.LS = SUNLinSol_Dense(cache_.nv_yy, cache_.A, cache_.context);
      if (!cache_.LS) {
        cache_.reset();
        throw std::bad_alloc();
      }
      if (ns > 0) {
        cache_.nv_yys = N_VCloneVectorArray(ns, cache_.nv_yy);
        cache_.nv_yps = N_VCloneVectorArray(ns, cache_.nv_yp);
        if (!cache_.nv_yys || !cache_.nv_yps) {
          cache_.reset();
          throw std::bad_alloc();
        }
      }
      cache_.n_states = n;
      cache_.n_sens = ns;
    }

    try {
      void* mem = cache_.mem;
      N_Vector& yy = cache_.nv_yy;
      N_Vector& yp = cache_.nv_yp;
      N_Vector* yys = cache_.nv_yys;
      N_Vector* yps = cache_.nv_yps;
      for (int i = 0; i < n; ++i) {
        NV_Ith_S(yy, i) = yy0[i];
        NV_Ith_S(yp, i) = yp0[i];
      }
      if (!cache_.initialized) {
        CHECK_IDAS_CALL(IDAInit(mem, idas_res, t0, yy, yp));
        CHECK_IDAS_CALL(IDASetLinearSolver(mem, cache_.LS, cache_.A));
        cache_.initialized = true;
      } else {
        CHECK_IDAS_CALL(IDAReInit(mem, t0, yy, yp));
      }
      // IDASensInit snapshots ida_user_data once, so pass the stable address
      // inside DaeCache. Register the analytical Jacobian whenever the callback
      // supports reverse AD on static args so interpreted and native runs take
      // the exact same solver path (bit-identical results).
      CHECK_IDAS_CALL(
          IDASetUserData(mem, static_cast<void*>(&cache_.user_data)));
      const bool want_jac =
          cache_.user_data.spec->prog->callback.dyn_args.empty() &&
          cache_.user_data.spec->prog->ad.bwd_fn != ir::kNone;
      if (!cache_.jac_set || cache_.jac_enabled != want_jac) {
        CHECK_IDAS_CALL(IDASetJacFn(mem, want_jac ? idas_jac : nullptr));
        cache_.jac_set = true;
        cache_.jac_enabled = want_jac;
      }
      if (ns > 0) {
        for (int is = 0; is < ns; ++is) {
          N_VConst(RCONST(0.0), yys[is]);
          N_VConst(RCONST(0.0), yps[is]);
        }
        if (yy_lanes_)
          for (int i = 0; i < n; ++i) NV_Ith_S(yys[i], i) = 1.0;
        if (yp_lanes_) {
          const int first = yy_lanes_ ? n : 0;
          for (int i = 0; i < n; ++i) NV_Ith_S(yps[i + first], i) = 1.0;
        }
        if (!cache_.sens_initialized) {
          CHECK_IDAS_CALL(
              IDASensInit(mem, ns, IDA_STAGGERED, idas_sens_res, yys, yps));
          cache_.sens_initialized = true;
        } else {
          CHECK_IDAS_CALL(IDASensReInit(mem, IDA_STAGGERED, yys, yps));
        }
      }

      // idas_integrator::operator().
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
        if (ns > 0)
          check(IDAGetSens(mem, &t1, yys), "IDAGetSens(mem, &t1, yys)");
        for (int k = 0; k < n; ++k) {
          const int64_t o = (int64_t)i * N_ + k;
          out[o] = NV_Ith_S(yy, k);
          for (int j = 0; j < ns; ++j)
            J[o * W + column(j)] = NV_Ith_S(yys[j], k);
        }
      }
    } catch (...) {
      cache_.reset();
      throw;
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
    cache_.user_data.cb_err.rethrow();
    stan::math::idas_check(flag, call);
  }

  template <typename Fn>
  static int guarded(void* user, Fn&& fn) {
    auto* self = static_cast<DaeUserData*>(user);
    return self->cb_err.guard([&] { fn(*self); });
  }

  // dae_system::idas_res: the residual on doubles.
  static int idas_res(double t, N_Vector yy, N_Vector yp, N_Vector rr,
                      void* user) {
    return guarded(user, [&](DaeUserData& d) {
      if (CallbackRunner::call_values_flat(
              d.fast_cb, d.spec->prog->callback, t, NV_DATA_S(yy),
              NV_DATA_S(yp), d.theta, d.spec->x_r.data(), NV_DATA_S(rr)))
        return;
      run_callback(*d.cb, t, NV_DATA_S(yy), NV_DATA_S(yp), d.theta,
                   d.spec->x_r.data(), NV_DATA_S(rr));
    });
  }

  // Analytical residual Jacobian J = dF/dyy + cj * dF/dyp via the callback's
  // compiled Jacobian entry, avoiding IDAS finite-difference residual calls.
  static int idas_jac(double t, double cj, N_Vector yy, N_Vector yp, N_Vector,
                      SUNMatrix J, void* user, N_Vector, N_Vector, N_Vector) {
    return guarded(user, [&](DaeUserData& d) {
      const int n = (int)d.N;
      const ir::CallbackLayout& L = d.spec->prog->callback;
      d.f.resize((size_t)n);
      d.J_yy.resize((size_t)n * (size_t)n);
      d.J_yp.resize((size_t)n * (size_t)n);
      const double* inputs[5] = {&t, NV_DATA_S(yy), NV_DATA_S(yp), nullptr,
                                 nullptr};
      double* cols[5] = {nullptr, d.J_yy.data(), d.J_yp.data(), nullptr,
                         nullptr};
      const int64_t stride[5] = {0, n, n, 0, 0};
      size_t n_in = 3;
      if (L.n_theta > 0) inputs[n_in++] = d.theta;
      if (L.n_xr > 0) inputs[n_in++] = d.spec->x_r.data();
      const ir::JacobianIo io{inputs, d.f.data(), cols, stride};
      CallbackRunner::call_jac_flat(d.fast_cb, io, *d.cb);
      for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r)
          SM_ELEMENT_D(J, r, c) =
              d.J_yy[(size_t)r * (size_t)n + (size_t)c] +
              cj * d.J_yp[(size_t)r * (size_t)n + (size_t)c];
    });
  }

  // dae_system::idas_sens_res. Row i of each lane j's residual is
  // sum_k (dF_i/dyy_k yys_j[k] + dF_i/dyp_k yps_j[k]), plus dF_i/dtheta_j
  // for a theta lane, each derivative read as a var's adjoint is (0 plus
  // the sweep's value).
  static int idas_sens_res(int ns, double t, N_Vector yy, N_Vector yp, N_Vector,
                           N_Vector* yys, N_Vector* yps, N_Vector* ress,
                           void* user, N_Vector, N_Vector, N_Vector) {
    return guarded(user, [&](DaeUserData& d) {
      const int n = (int)d.N;
      const int m = (int)d.M;
      for (int i = 0; i < ns; ++i) N_VConst(0.0, ress[i]);
      const ir::CallbackLayout& L = d.spec->prog->callback;
      const int64_t n_theta = L.n_theta;
      if (d.fast_cb.has_jac()) {
        d.f.resize((size_t)n);
        d.J_yy.resize((size_t)n * (size_t)n);
        d.J_yp.resize((size_t)n * (size_t)n);
        const bool want_th = d.theta_var && n_theta > 0;
        if (want_th) d.J_th.resize((size_t)n * (size_t)n_theta);
        const double* inputs[5] = {&t, NV_DATA_S(yy), NV_DATA_S(yp), nullptr,
                                   nullptr};
        double* cols[5] = {nullptr, d.J_yy.data(), d.J_yp.data(), nullptr,
                           nullptr};
        int64_t stride[5] = {0, n, n, 0, 0};
        size_t n_in = 3;
        if (n_theta > 0) {
          if (want_th) {
            cols[n_in] = d.J_th.data();
            stride[n_in] = n_theta;
          }
          inputs[n_in++] = d.theta;
        }
        if (L.n_xr > 0) inputs[n_in++] = d.spec->x_r.data();
        const ir::JacobianIo io{inputs, d.f.data(), cols, stride};
        CallbackRunner::call_jac_flat(d.fast_cb, io, *d.cb);
        for (int i = 0; i < n; ++i) {
          const double* jy_row = d.J_yy.data() + (size_t)i * (size_t)n;
          const double* jp_row = d.J_yp.data() + (size_t)i * (size_t)n;
          for (int j = 0; j < ns; ++j) {
            const auto yysp = N_VGetArrayPointer(yys[j]);
            const auto ypsp = N_VGetArrayPointer(yps[j]);
            auto ressp = N_VGetArrayPointer(ress[j]);
            for (int k = 0; k < n; ++k)
              ressp[i] += jy_row[k] * yysp[k] + jp_row[k] * ypsp[k];
          }
          if (d.theta_var) {
            const double* jt_row =
                want_th ? d.J_th.data() + (size_t)i * (size_t)n_theta : nullptr;
            for (int j = 0; j < m; ++j) {
              auto ressp = N_VGetArrayPointer(ress[ns - m + j]);
              ressp[i] += (j < n_theta) ? jt_row[j] : 0.0;
            }
          }
        }
        return;
      }
      d.cb->pack(t, NV_DATA_S(yy), NV_DATA_S(yp), d.theta, d.spec->x_r.data());
      d.f.resize((size_t)d.spec->prog->n_outputs());
      d.yy_adj.resize((size_t)n);
      d.yp_adj.resize((size_t)n);
      d.g.resize((size_t)m);
      d.cb->jacobian_rows(d.f.data(), [&](size_t row, const double* grad) {
        const int i = (int)row;
        for (int k = 0; k < n; ++k) {
          d.yy_adj[(size_t)k] = 0.0 + grad[1 + k];
          d.yp_adj[(size_t)k] = 0.0 + grad[1 + n + k];
        }
        for (int j = 0; j < ns; ++j) {
          auto yysp = N_VGetArrayPointer(yys[j]);
          auto ypsp = N_VGetArrayPointer(yps[j]);
          auto ressp = N_VGetArrayPointer(ress[j]);
          for (int k = 0; k < n; ++k) {
            ressp[i] +=
                d.yy_adj[(size_t)k] * yysp[k] + d.yp_adj[(size_t)k] * ypsp[k];
          }
        }
        if (d.theta_var) {
          const int64_t dyn_n = (int64_t)d.cb->dyn_grad_buf.size();
          for (int j = 0; j < m; ++j) {
            if (j < n_theta)
              d.g[(size_t)j] = 0.0 + grad[1 + 2 * n + j];
            else if (j - n_theta < dyn_n)
              d.g[(size_t)j] = 0.0 + d.cb->dyn_grad_buf[(size_t)(j - n_theta)];
            else
              d.g[(size_t)j] = 0.0;
          }
          for (int j = 0; j < m; ++j) {
            auto ressp = N_VGetArrayPointer(ress[ns - m + j]);
            ressp[i] += d.g[(size_t)j];
          }
        }
      });
    });
  }

  DaeCache& cache_;
  const int64_t N_, M_, ns_;
  const bool yy_lanes_, yp_lanes_, theta_var_;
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
  int64_t P = ctx.in[2].len;
  const bool runtime_times = ctx.n_in >= 5;
  const bool has_controls = ctx.n_in == 4 || ctx.n_in == 6;
  const double* controls = has_controls ? ctx.in[ctx.n_in - 1].data : nullptr;
  if (controls && ctx.in[ctx.n_in - 1].len != 3)
    throw std::invalid_argument("DAE control count mismatch");
  if (ctx.in[1].len != S)
    throw std::invalid_argument(
        "dae: initial state and derivative differ in size");
  const uint8_t mask =
      values_only(ctx)
          ? 0
          : static_cast<uint8_t>(solver_activity(ctx).byte() & 0x7u);
  const double t0 = runtime_times ? ctx.in[3].data[0] : spec.t0;
  std::vector<double> ts_buf;
  if (runtime_times)
    ts_buf.assign(ctx.in[4].data, ctx.in[4].data + ctx.in[4].len);
  const std::vector<double>& ts = runtime_times ? ts_buf : spec.ts;
  const double rtol = controls ? controls[0] : spec.rtol;
  const double atol = controls ? controls[1] : spec.atol;
  const int64_t max_steps =
      controls ? static_cast<int64_t>(controls[2]) : spec.max_steps;
  if (!spec.prog) missing_callback_program("DAE residual");
  CallbackRunner local_runner;
  DaeCache local_cache;
  auto* dstate = static_cast<DaeState*>(ctx.state);
  CallbackRunner& runner = dstate ? dstate->runner : local_runner;
  DaeCache& cache = dstate ? dstate->cache : local_cache;
  runner.bind(spec.prog);
  const bool has_dyn = !spec.prog->callback.dyn_args.empty();
  const double* theta =
      runner.bind_dyn_theta(ctx.in[2].data, ctx.in[2].len, &P);
  const int64_t hdr_len = ctx.in[2].len - P;
  check_dae_arguments(ctx.in[0].data, ctx.in[1].data, S, t0, ts, rtol, atol,
                      max_steps, theta, P, spec.x_r);
  const ir::CallbackLayout& L = spec.prog->callback;
  if (L.n_y != S || L.n_yp != S || L.n_theta > P ||
      L.n_xr != (int64_t)spec.x_r.size() || spec.prog->n_outputs() != S)
    throw std::logic_error("DAE residual program and call disagree");
  if (ctx.out.len != (int64_t)ts.size() * S)
    throw std::runtime_error("OP_DAE output shape does not match solve times");

  const bool yy_lanes = (mask & 0x1u) != 0;
  const bool yp_lanes = (mask & 0x2u) != 0;
  const bool theta_lanes = (mask & 0x4u) != 0;
  const int64_t W = 2 * S + P;
  double* scratch = ctx.scratch;
  if (has_dyn) {
    if (!dstate)
      throw std::logic_error("DAE: dynamic args require KernelState");
    dstate->dyn_hdr_len = hdr_len;
    dstate->dyn_theta_len = P;
    if (mask != 0) {
      dstate->dyn_scratch.assign(static_cast<size_t>(ctx.out.len * W), 0.0);
      scratch = dstate->dyn_scratch.data();
    } else {
      scratch = nullptr;
    }
  } else if (mask != 0) {
    std::fill(ctx.scratch, ctx.scratch + ctx.out.len * W, 0.0);
  }
  DaeSolve solve(cache, spec, runner, theta, S, yy_lanes, yp_lanes, theta_lanes,
                 P);
  solve.run(ctx.in[0].data, ctx.in[1].data, t0, ts, rtol, atol, max_steps,
            ctx.out.data, scratch, W);
}

void dae_bwd(KernelCtx& ctx) {
  const DaeSpec& spec = *static_cast<const DaeSpec*>(ctx.udata);
  const uint8_t mask = static_cast<uint8_t>(solver_activity(ctx).byte() & 0x7u);
  if (spec.prog && !spec.prog->callback.dyn_args.empty()) {
    auto* dstate = static_cast<DaeState*>(ctx.state);
    if (!dstate || mask == 0) return;
    KernelCtx sub_ctx = ctx;
    sub_ctx.in[2] =
        Desc{ctx.in[2].data + dstate->dyn_hdr_len, dstate->dyn_theta_len};
    sub_ctx.in_adj[2] = ctx.in_adj[2].data
                            ? Desc{ctx.in_adj[2].data + dstate->dyn_hdr_len,
                                   dstate->dyn_theta_len}
                            : Desc{nullptr, 0};
    sub_ctx.scratch = dstate->dyn_scratch.data();
    scatter_jacobian_bwd(sub_ctx, 0, 3, mask);
    return;
  }
  scatter_jacobian_bwd(ctx, 0, 3, mask);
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
