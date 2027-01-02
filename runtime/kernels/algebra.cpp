#include <stanli/eigen_instances.hpp>  // first: see the header

// Algebra solver ops, on doubles. The model's algebraic system is its
// compiled StanLIR program. Powell's hybrid method is Eigen's
// HybridNonLinearSolver and Newton's is SUNDIALS' KINSOL, set up, checked
// and reported as Stan Math's solve_powell_tol and solve_newton_tol (which
// algebra_solver and algebra_solver_newton call) set them up, check them and
// report them. Where Stan Math takes the system's Jacobian from a var
// evaluation of the system, this takes it from the program: one forward and
// one reverse sweep per output with a unit seed
// (CallbackRunner::jacobian_rows), which are the same numbers.
//
// The derivative is Stan Math's implicit-function pullback. With F(x*, y) =
// 0 and J = dF/dx at the root, the forward pass stores J; the backward pass
// solves J^T eta = -adj(x*) once, with the LU factorization that Stan Math
// uses (partial pivoting, no check for a singular J), and adds one reverse
// sweep of the program at (x*, y) seeded with eta to y's adjoints.
//
// Stan's legacy signature intentionally differentiates only with respect to
// `y`, the parameter vector. The initial guess `x` selects a root but its
// adjoint is always zero, even when its C++ scalar type is var. The lowering
// records y's scalar activity in the variant and this kernel never scatters
// into input 0.
#include "solver_common.hpp"

#include <stanli/algebra.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

#include <unsupported/Eigen/NonLinearOptimization>

#include <kinsol/kinsol.h>
#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>
#include <sunlinsol/sunlinsol_dense.h>
#include <sunmatrix/sunmatrix_dense.h>

#include <algorithm>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

class AlgebraSystem;

struct KinsolUserData {
  AlgebraSystem* system = nullptr;
  int N = 0;
  Eigen::VectorXd f;
  Eigen::MatrixXd Jf_x;
  CallbackError cb_err;
};

struct KinsolCache {
  sundials::Context context;
  KinsolUserData user_data;
  N_Vector nv_template = nullptr;
  SUNMatrix J = nullptr;
  SUNLinearSolver LS = nullptr;
  void* mem = nullptr;
  N_Vector scaling = nullptr;
  N_Vector nv_x = nullptr;
  int N = 0;

  KinsolCache() = default;
  KinsolCache(const KinsolCache&) = delete;
  KinsolCache& operator=(const KinsolCache&) = delete;
  ~KinsolCache() { reset(); }

  void reset() {
    if (mem) KINFree(&mem);
    if (LS) SUNLinSolFree(LS), LS = nullptr;
    if (J) SUNMatDestroy(J), J = nullptr;
    if (nv_template) N_VDestroy_Serial(nv_template), nv_template = nullptr;
    if (scaling) N_VDestroy(scaling), scaling = nullptr;
    if (nv_x) N_VDestroy(nv_x), nv_x = nullptr;
    N = 0;
  }
};

struct AlgebraState : KernelState {
  CallbackRunner runner;
  KinsolCache kinsol;
};

KernelState* make_algebra_state(const KernelShape&) {
  return new AlgebraState();
}

// The system F(x, y) at fixed y. The program's leading time input is the
// synthetic unused formal installed by lowering; the remaining inputs are
// the unknowns, the parameters and the real data.
class AlgebraSystem {
 public:
  AlgebraSystem(const AlgebraSpec& spec, CallbackRunner& cb, const double* y)
      : spec_(spec), cb_(cb), y_(y) {
    if (!spec.prog) missing_callback_program("algebraic system");
    fast_cb_ = cb_.fast();
  }

  // F(x) on doubles: Stan Math's double calls of the system.
  Eigen::VectorXd values(const Eigen::VectorXd& x) {
    Eigen::VectorXd f(static_cast<Eigen::Index>(spec_.prog->n_outputs()));
    if (!CallbackRunner::call_values_flat(fast_cb_, spec_.prog->callback, 0.0,
                                          x.data(), nullptr, y_,
                                          spec_.x_r.data(), f.data())) {
      run_callback(cb_, 0.0, x.data(), nullptr, y_, spec_.x_r.data(), f.data());
    }
    return f;
  }
  // F(x) and J = dF/dx, as Stan Math's jacobian() takes them from a var
  // evaluation: J(r, c) is x_c's adjoint after the sweep of row r.
  void jacobian(const double* x, Eigen::VectorXd& f, Eigen::MatrixXd& J) {
    const ir::CallbackLayout& L = spec_.prog->callback;
    const Eigen::Index n_x = L.n_y;
    const Eigen::Index n_out =
        static_cast<Eigen::Index>(spec_.prog->n_outputs());
    f.resize(n_out);
    J.resize(n_out, n_x);
    if (fast_cb_.has_jac()) {
      J_row_.resize(static_cast<size_t>(n_out * n_x));
      const double t = 0.0;
      const double* inputs[4] = {&t, x, nullptr, nullptr};
      double* cols[4] = {nullptr, J_row_.data(), nullptr, nullptr};
      const int64_t stride[4] = {0, n_x, 0, 0};
      size_t n_in = 2;
      if (L.n_theta > 0) inputs[n_in++] = y_;
      if (L.n_xr > 0) inputs[n_in++] = spec_.x_r.data();
      const ir::JacobianIo io{inputs, f.data(), cols, stride};
      CallbackRunner::call_jac_flat(fast_cb_, io, cb_);
      const Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                           Eigen::Dynamic, Eigen::RowMajor>>
          J_rm(J_row_.data(), n_out, n_x);
      J = J_rm;
      return;
    }
    cb_.pack(0.0, x, nullptr, y_, spec_.x_r.data());
    cb_.jacobian_rows(f.data(), [&](size_t r, const double* g) {
      for (Eigen::Index c = 0; c < n_x; ++c)
        J((Eigen::Index)r, c) = 0.0 + g[1 + c];
    });
  }

 private:
  const AlgebraSpec& spec_;
  CallbackRunner& cb_;
  const double* y_;
  ir::FastCallbackFn fast_cb_;
  std::vector<double> J_row_;
};

// Stan Math's hybrj_functor_solver: every evaluation takes F and its
// Jacobian, and df hands Eigen the Jacobian of the latest evaluation.
struct HybrjFunctor {
  AlgebraSystem* system;
  Eigen::MatrixXd J;

  int operator()(const Eigen::VectorXd& x, Eigen::VectorXd& f) {
    system->jacobian(x.data(), f, J);
    return 0;
  }
  int df(const Eigen::VectorXd&, Eigen::MatrixXd& fjac) const {
    fjac = J;
    return 0;
  }
};

// solve_powell_tol's checks and solve_powell_call_solver.
Eigen::VectorXd solve_powell(AlgebraSystem& system, Eigen::VectorXd x,
                             double relative_tolerance,
                             double function_tolerance, int64_t max_num_steps) {
  using namespace stanli::checks;
  check_nonzero_size("solve_powell", "initial guess", x);
  check_finite("solve_powell", "initial guess", x);
  // Stan Math's name for this check, misspelling included.
  check_nonnegative("alegbra_solver_powell", "relative_tolerance",
                    relative_tolerance);
  check_nonnegative("solve_powell", "function_tolerance", function_tolerance);
  check_positive("solve_powell", "max_num_steps", max_num_steps);
  check_matching_sizes("solve_powell", "the algebraic system's output",
                       system.values(x), "the vector of unknowns, x,", x);

  HybrjFunctor functor{&system, {}};
  Eigen::HybridNonLinearSolver<HybrjFunctor> solver(functor);
  solver.parameters.xtol = relative_tolerance;
  solver.parameters.maxfev = max_num_steps;
  solver.solve(x);
  if (solver.nfev >= max_num_steps)
    throw_domain_error("algebra_solver", "maximum number of iterations",
                       max_num_steps, "(", ") was exceeded in the solve.");
  const double system_norm = system.values(x).stableNorm();
  if (system_norm > function_tolerance) {
    std::ostringstream message;
    message << "the norm of the algebraic function is " << system_norm
            << " but should be lower than the function "
            << "tolerance:";
    throw_domain_error("algebra_solver", message.str().c_str(),
                       function_tolerance, "",
                       ". Consider decreasing the relative tolerance and "
                       "increasing max_num_steps.");
  }
  return x;
}

// Stan Math's kinsol_solve and kinsol_system_data: KINSOL's memory (cached in
// AlgebraState across solves), its callbacks (F on doubles, and F and J from
// the program's sweeps), and the exception that a callback raised, which Stan
// Math's callbacks throw through KINSOL and these keep until KINSOL returns.
class KinsolSolve {
 public:
  KinsolSolve(KinsolCache& cache, AlgebraSystem& system, int N)
      : cache_(cache), N_(N) {
    if (!cache_.nv_template || cache_.N != N) {
      cache_.reset();
      try {
        cache_.nv_template = N_VNew_Serial(N, cache_.context);
        if (!cache_.nv_template) throw std::bad_alloc();
        cache_.J = SUNDenseMatrix(N, N, cache_.context);
        if (!cache_.J) throw std::bad_alloc();
        cache_.LS =
            SUNLinSol_Dense(cache_.nv_template, cache_.J, cache_.context);
        if (!cache_.LS) throw std::bad_alloc();
        cache_.scaling = N_VNew_Serial(N, cache_.context);
        if (!cache_.scaling) throw std::bad_alloc();
        cache_.nv_x = N_VNew_Serial(N, cache_.context);
        if (!cache_.nv_x) throw std::bad_alloc();
        cache_.N = N;
      } catch (...) {
        cache_.reset();
        throw;
      }
    }
    cache_.user_data.system = &system;
    cache_.user_data.N = N;
    cache_.user_data.cb_err.clear();
  }
  KinsolSolve(const KinsolSolve&) = delete;
  KinsolSolve& operator=(const KinsolSolve&) = delete;

  Eigen::VectorXd solve(const Eigen::VectorXd& x, double scaling_step_tol,
                        double function_tolerance, int64_t max_num_steps) {
    using stan::math::kinsol_check;
    const int steps_eval_jacobian = 10;
    try {
      // KINSOL has no KINReInit and mutates internal state across KINSol calls
      // (e.g., kin_omega and kin_update_fnorm_sub, which KINSolInit does not
      // reset). Recreate mem per solve for exact fresh-solver semantics while
      // reusing Context, N_Vectors, SUNMatrix, SUNLinearSolver, and user_data
      // buffers cached in AlgebraState (kinLsFree does not free LS or J).
      if (cache_.mem) KINFree(&cache_.mem);
      cache_.mem = KINCreate(cache_.context);
      if (!cache_.mem) throw std::bad_alloc();
      void* mem = cache_.mem;
      CHECK_KINSOL_CALL(KINInit(mem, &f_system, cache_.nv_template));
      CHECK_KINSOL_CALL(
          KINSetUserData(mem, static_cast<void*>(&cache_.user_data)));
      CHECK_KINSOL_CALL(KINSetLinearSolver(mem, cache_.LS, cache_.J));
      CHECK_KINSOL_CALL(KINSetJacFn(mem, &jacobian));
      N_VConst_Serial(1.0, cache_.scaling);  // no scaling
      CHECK_KINSOL_CALL(KINSetNumMaxIters(mem, max_num_steps));
      CHECK_KINSOL_CALL(KINSetFuncNormTol(mem, function_tolerance));
      CHECK_KINSOL_CALL(KINSetScaledStepTol(mem, scaling_step_tol));
      CHECK_KINSOL_CALL(KINSetMaxSetupCalls(mem, steps_eval_jacobian));
      // KINSOL's default largest Newton step is 1000 ||x0||, which is zero at
      // a zero guess; Stan Math then uses the dimension of x.
      double max_newton_step = (x.norm() == 0) ? x.size() : 0;
      CHECK_KINSOL_CALL(KINSetMaxNewtonStep(mem, max_newton_step));
      for (int i = 0; i < N_; i++) NV_Ith_S(cache_.nv_x, i) = x(i);
      const int flag = KINSol(mem, cache_.nv_x, KIN_LINESEARCH, cache_.scaling,
                              cache_.scaling);
      cache_.user_data.cb_err.rethrow();
      kinsol_check(flag, "KINSol", max_num_steps);
      Eigen::VectorXd solution(N_);
      for (int i = 0; i < N_; i++) solution(i) = NV_Ith_S(cache_.nv_x, i);
      return solution;
    } catch (...) {
      cache_.reset();
      throw;
    }
  }

 private:
  template <typename Fn>
  static int guarded(void* user, Fn&& fn) {
    auto* self = static_cast<KinsolUserData*>(user);
    return self->cb_err.guard([&] { fn(*self); });
  }
  static int f_system(N_Vector x, N_Vector f_eval, void* user) {
    return guarded(user, [&](KinsolUserData& k) {
      const Eigen::VectorXd x_eigen =
          Eigen::Map<const Eigen::VectorXd>(NV_DATA_S(x), k.N);
      // SUNDIALS KINSOL's line search never terminates on NaN/Inf norms
      // (NaN <= alpha_cond is false and SUNMAX(0.1*rl, NaN) stays NaN), and
      // internal norm/dot overflows can produce a NaN trial x even when the
      // callback branches back to a finite output.
      stanli::checks::check_finite("solve_newton",
                                   "the algebraic system's unknowns", x_eigen);
      Eigen::Map<Eigen::VectorXd> f_eval_map(N_VGetArrayPointer(f_eval), k.N);
      const Eigen::VectorXd result = k.system->values(x_eigen);
      stanli::checks::check_matching_sizes("", "the algebraic system's output",
                                           result, "the vector of unknowns, x,",
                                           f_eval_map);
      stanli::checks::check_finite("solve_newton",
                                   "the algebraic system's output", result);
      f_eval_map = result;
    });
  }
  static int jacobian(N_Vector x, N_Vector f_eval, SUNMatrix J, void* user,
                      N_Vector, N_Vector) {
    return guarded(user, [&](KinsolUserData& k) {
      const Eigen::Map<const Eigen::VectorXd> x_map(NV_DATA_S(x), k.N);
      stanli::checks::check_finite("solve_newton",
                                   "the algebraic system's unknowns", x_map);
      Eigen::Map<Eigen::VectorXd> f_eval_map(N_VGetArrayPointer(f_eval), k.N);
      k.system->jacobian(NV_DATA_S(x), k.f, k.Jf_x);
      stanli::checks::check_matching_sizes("", "the algebraic system's output",
                                           k.f, "the vector of unknowns, x,",
                                           f_eval_map);
      stanli::checks::check_finite("solve_newton",
                                   "the algebraic system's output", k.f);
      if (!k.Jf_x.allFinite())
        throw std::domain_error(
            "solve_newton: the algebraic system's Jacobian is not finite");
      f_eval_map = k.f;
      for (int j = 0; j < k.Jf_x.cols(); j++)
        for (int i = 0; i < k.Jf_x.rows(); i++)
          SM_ELEMENT_D(J, i, j) = k.Jf_x(i, j);
    });
  }

  KinsolCache& cache_;
  const int N_;
};

// solve_newton_tol's checks and kinsol_solve.
Eigen::VectorXd solve_newton(KinsolCache& cache, AlgebraSystem& system,
                             const Eigen::VectorXd& x, double scaling_step_size,
                             double function_tolerance, int64_t max_num_steps) {
  using namespace stanli::checks;
  check_nonzero_size("solve_newton", "initial guess", x);
  check_finite("solve_newton", "initial guess", x);
  check_nonnegative("solve_newton", "scaling_step_size", scaling_step_size);
  check_nonnegative("solve_newton", "function_tolerance", function_tolerance);
  check_positive("solve_newton", "max_num_steps", max_num_steps);
  KinsolSolve kinsol(cache, system, static_cast<int>(x.size()));
  return kinsol.solve(x, scaling_step_size, function_tolerance, max_num_steps);
}

void algebra_fwd(KernelCtx& ctx) {
  const AlgebraSpec& spec = *static_cast<const AlgebraSpec*>(ctx.udata);
  const bool y_autodiff = (ctx.variant & 0x1u) != 0;
  const bool gradient = y_autodiff && !values_only(ctx);
  const double* controls = ctx.n_in == 3 ? ctx.in[2].data : nullptr;
  if (controls && ctx.in[2].len != 3)
    throw std::invalid_argument("algebra solver control count mismatch");
  const double relative = controls ? controls[0] : spec.relative_tolerance;
  const double function = controls ? controls[1] : spec.function_tolerance;
  const int64_t steps =
      controls ? static_cast<int64_t>(controls[2]) : spec.max_num_steps;

  CallbackRunner local_runner;
  KinsolCache local_cache;
  CallbackRunner& runner =
      ctx.state ? static_cast<AlgebraState*>(ctx.state)->runner : local_runner;
  KinsolCache& cache =
      ctx.state ? static_cast<AlgebraState*>(ctx.state)->kinsol : local_cache;
  if (spec.prog) runner.bind(spec.prog);
  const double* theta = runner.bind_dyn_theta(ctx.in[1].data, ctx.in[1].len);
  AlgebraSystem system(spec, runner, theta);
  const Eigen::VectorXd guess =
      Eigen::Map<const Eigen::VectorXd>(ctx.in[0].data, ctx.in[0].len);
  const Eigen::VectorXd solved =
      spec.solver == AlgebraSpec::Newton
          ? solve_newton(cache, system, guess, relative, function, steps)
          : solve_powell(system, guess, relative, function, steps);
  if (solved.size() != ctx.out.len)
    throw std::runtime_error("algebra_solver: result size mismatch");
  std::copy(solved.data(), solved.data() + solved.size(), ctx.out.data);
  if (!gradient) return;
  // J = dF/dx at the root, column-major, for the backward pass.
  Eigen::VectorXd f;
  Eigen::MatrixXd J;
  system.jacobian(solved.data(), f, J);
  if (J.rows() != ctx.out.len || J.cols() != ctx.out.len)
    throw std::runtime_error("algebra_solver: Jacobian size mismatch");
  std::copy(J.data(), J.data() + J.size(), ctx.scratch);
}

void algebra_bwd(KernelCtx& ctx) {
  // The guess (input 0) is deliberately absent: algebra_solver's return
  // scalar type and pullback depend only on y (input 1).
  if ((ctx.variant & 0x1u) == 0 || ctx.in_adj[1].data == nullptr) return;
  const AlgebraSpec& spec = *static_cast<const AlgebraSpec*>(ctx.udata);
  const int64_t n = ctx.out.len;
  const Eigen::Map<const Eigen::MatrixXd> J(ctx.scratch, n, n);
  // Stan Math's result is a one-column dynamic matrix of vars, so the right
  // side of its solve is a MatrixXd: Eigen solves it on its blocked matrix
  // path, which rounds differently from the vector path. Likewise it
  // factors Jf_x.transpose().partialPivLu(): the LU of the transpose's plain
  // (row-major) copy, whose elimination order is its own.
  Eigen::MatrixXd adj(n, 1);
  for (int64_t o = 0; o < n; ++o)
    adj(o, 0) = ctx.out_adj_vec.data ? ctx.out_adj_vec.data[o] : ctx.out_adj;
  const auto lu = J.transpose().partialPivLu();
  const Eigen::MatrixXd eta = -lu.solve(adj);

  CallbackRunner local_runner;
  CallbackRunner& cb =
      ctx.state ? static_cast<AlgebraState*>(ctx.state)->runner : local_runner;
  if (!spec.prog) missing_callback_program("algebraic system");
  cb.bind(spec.prog);
  int64_t tlen = 0;
  const double* theta = cb.bind_dyn_theta(ctx.in[1].data, ctx.in[1].len, &tlen);
  const int64_t hdr_len = ctx.in[1].len - tlen;
  const bool has_dyn = !spec.prog->callback.dyn_args.empty();
  if (has_dyn) {
    cb.dyn_grad_buf.assign(static_cast<size_t>(cb.dyn_theta_len), 0.0);
    cb.dyn_theta_grad =
        cb.dyn_grad_buf.empty() ? nullptr : cb.dyn_grad_buf.data();
  } else {
    cb.dyn_theta_grad = nullptr;
  }
  cb.pack(0.0, ctx.out.data, nullptr, theta, spec.x_r.data());
  cb.out.resize((size_t)spec.prog->n_outputs());
  cb.forward(cb.in.data(), cb.out.data());
  cb.grad.resize(cb.in.size());
  cb.backward(eta.data(), cb.grad.data());
  const int64_t n_x = spec.prog->callback.n_y;
  const int64_t n_theta = spec.prog->callback.n_theta;
  double* y_adj = ctx.in_adj[1].data + hdr_len;
  for (int64_t i = 0; i < n_theta && i < tlen; ++i)
    y_adj[i] += cb.grad[(size_t)(1 + n_x + i)];
  if (has_dyn) {
    for (int64_t i = 0; i < cb.dyn_theta_len && n_theta + i < tlen; ++i)
      y_adj[n_theta + i] += cb.dyn_grad_buf[(size_t)i];
  }
}

int64_t algebra_scratch(const KernelShape& shape) {
  return (shape.variant & 0x1u) != 0 ? shape.out_len * shape.out_len : 0;
}

}  // namespace

void register_algebra_kernels() {
  register_kernel(
      OP_ALGEBRA_SOLVER,
      Kernel{algebra_fwd, algebra_bwd, algebra_scratch, make_algebra_state});
}

}  // namespace stanli
