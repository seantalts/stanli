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
#include <stanli/callback_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/err/check_matching_sizes.hpp>
#include <stan/math/prim/err/check_nonnegative.hpp>
#include <stan/math/prim/err/check_nonzero_size.hpp>
#include <stan/math/prim/err/check_positive.hpp>
#include <stan/math/prim/err/throw_domain_error.hpp>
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

struct AlgebraState : KernelState {
  CallbackRunner runner;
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
  }

  // F(x) on doubles: Stan Math's double calls of the system.
  Eigen::VectorXd values(const Eigen::VectorXd& x) {
    Eigen::VectorXd f(static_cast<Eigen::Index>(spec_.prog->n_outputs()));
    run_callback(cb_, 0.0, x.data(), nullptr, y_, spec_.x_r.data(), f.data());
    return f;
  }
  // F(x) and J = dF/dx, as Stan Math's jacobian() takes them from a var
  // evaluation: J(r, c) is x_c's adjoint after the sweep of row r.
  void jacobian(const double* x, Eigen::VectorXd& f, Eigen::MatrixXd& J) {
    const Eigen::Index n_x = spec_.prog->callback.n_y;
    cb_.pack(0.0, x, nullptr, y_, spec_.x_r.data());
    f.resize(static_cast<Eigen::Index>(spec_.prog->n_outputs()));
    J.resize(f.size(), n_x);
    cb_.jacobian_rows(f.data(), [&](size_t r, const double* g) {
      for (Eigen::Index c = 0; c < n_x; ++c)
        J((Eigen::Index)r, c) = 0.0 + g[1 + c];
    });
  }

 private:
  const AlgebraSpec& spec_;
  CallbackRunner& cb_;
  const double* y_;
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
  using namespace stan::math;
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

// Stan Math's kinsol_solve and kinsol_system_data: KINSOL's memory, its
// callbacks (F on doubles, and F and J from the program's sweeps), and the
// exception that a callback raised, which Stan Math's callbacks throw
// through KINSOL and these keep until KINSOL returns.
class KinsolSolve {
 public:
  KinsolSolve(AlgebraSystem& system, int N) : system_(system), N_(N) {
    try {
      nv_template_ = N_VNew_Serial(N, context_);
      if (!nv_template_) throw std::bad_alloc();
      J_ = SUNDenseMatrix(N, N, context_);
      if (!J_) throw std::bad_alloc();
      LS_ = SUNLinSol_Dense(nv_template_, J_, context_);
      if (!LS_) throw std::bad_alloc();
      mem_ = KINCreate(context_);
      if (!mem_) throw std::bad_alloc();
      scaling_ = N_VNew_Serial(N, context_);
      if (!scaling_) throw std::bad_alloc();
      nv_x_ = N_VNew_Serial(N, context_);
      if (!nv_x_) throw std::bad_alloc();
    } catch (...) {
      release();
      throw;
    }
  }
  KinsolSolve(const KinsolSolve&) = delete;
  KinsolSolve& operator=(const KinsolSolve&) = delete;
  ~KinsolSolve() { release(); }

  Eigen::VectorXd solve(const Eigen::VectorXd& x, double scaling_step_tol,
                        double function_tolerance, int64_t max_num_steps) {
    using stan::math::kinsol_check;
    const int steps_eval_jacobian = 10;
    CHECK_KINSOL_CALL(KINInit(mem_, &f_system, nv_template_));
    N_VConst_Serial(1.0, scaling_);  // no scaling
    CHECK_KINSOL_CALL(KINSetNumMaxIters(mem_, max_num_steps));
    CHECK_KINSOL_CALL(KINSetFuncNormTol(mem_, function_tolerance));
    CHECK_KINSOL_CALL(KINSetScaledStepTol(mem_, scaling_step_tol));
    CHECK_KINSOL_CALL(KINSetMaxSetupCalls(mem_, steps_eval_jacobian));
    // KINSOL's default largest Newton step is 1000 ||x0||, which is zero at
    // a zero guess; Stan Math then uses the dimension of x.
    double max_newton_step = (x.norm() == 0) ? x.size() : 0;
    CHECK_KINSOL_CALL(KINSetMaxNewtonStep(mem_, max_newton_step));
    CHECK_KINSOL_CALL(KINSetUserData(mem_, static_cast<void*>(this)));
    CHECK_KINSOL_CALL(KINSetLinearSolver(mem_, LS_, J_));
    CHECK_KINSOL_CALL(KINSetJacFn(mem_, &jacobian));
    for (int i = 0; i < N_; i++) NV_Ith_S(nv_x_, i) = x(i);
    const int flag = KINSol(mem_, nv_x_, KIN_LINESEARCH, scaling_, scaling_);
    if (error_) std::rethrow_exception(error_);
    kinsol_check(flag, "KINSol", max_num_steps);
    Eigen::VectorXd solution(N_);
    for (int i = 0; i < N_; i++) solution(i) = NV_Ith_S(nv_x_, i);
    return solution;
  }

 private:
  void release() {
    if (mem_) KINFree(&mem_);
    if (LS_) SUNLinSolFree(LS_), LS_ = nullptr;
    if (J_) SUNMatDestroy(J_), J_ = nullptr;
    if (nv_template_) N_VDestroy_Serial(nv_template_), nv_template_ = nullptr;
    if (scaling_) N_VDestroy(scaling_), scaling_ = nullptr;
    if (nv_x_) N_VDestroy(nv_x_), nv_x_ = nullptr;
  }
  template <typename Fn>
  static int guarded(void* user, Fn&& fn) {
    auto* self = static_cast<KinsolSolve*>(user);
    try {
      fn(*self);
      return 0;
    } catch (...) {
      self->error_ = std::current_exception();
      return -1;
    }
  }
  static int f_system(N_Vector x, N_Vector f_eval, void* user) {
    return guarded(user, [&](KinsolSolve& k) {
      const Eigen::VectorXd x_eigen =
          Eigen::Map<const Eigen::VectorXd>(NV_DATA_S(x), k.N_);
      Eigen::Map<Eigen::VectorXd> f_eval_map(N_VGetArrayPointer(f_eval), k.N_);
      const Eigen::VectorXd result = k.system_.values(x_eigen);
      stan::math::check_matching_sizes("", "the algebraic system's output",
                                       result, "the vector of unknowns, x,",
                                       f_eval_map);
      f_eval_map = result;
    });
  }
  static int jacobian(N_Vector x, N_Vector f_eval, SUNMatrix J, void* user,
                      N_Vector, N_Vector) {
    return guarded(user, [&](KinsolSolve& k) {
      Eigen::Map<Eigen::VectorXd> f_eval_map(N_VGetArrayPointer(f_eval), k.N_);
      k.system_.jacobian(NV_DATA_S(x), k.f_, k.Jf_x_);
      f_eval_map = k.f_;
      for (int j = 0; j < k.Jf_x_.cols(); j++)
        for (int i = 0; i < k.Jf_x_.rows(); i++)
          SM_ELEMENT_D(J, i, j) = k.Jf_x_(i, j);
    });
  }

  AlgebraSystem& system_;
  const int N_;
  sundials::Context context_;
  N_Vector nv_template_ = nullptr;
  SUNMatrix J_ = nullptr;
  SUNLinearSolver LS_ = nullptr;
  void* mem_ = nullptr;
  N_Vector scaling_ = nullptr;
  N_Vector nv_x_ = nullptr;
  Eigen::VectorXd f_;
  Eigen::MatrixXd Jf_x_;
  std::exception_ptr error_;
};

// solve_newton_tol's checks and kinsol_solve.
Eigen::VectorXd solve_newton(AlgebraSystem& system, const Eigen::VectorXd& x,
                             double scaling_step_size,
                             double function_tolerance, int64_t max_num_steps) {
  using namespace stan::math;
  check_nonzero_size("solve_newton", "initial guess", x);
  check_finite("solve_newton", "initial guess", x);
  check_nonnegative("solve_newton", "scaling_step_size", scaling_step_size);
  check_nonnegative("solve_newton", "function_tolerance", function_tolerance);
  check_positive("solve_newton", "max_num_steps", max_num_steps);
  KinsolSolve kinsol(system, static_cast<int>(x.size()));
  return kinsol.solve(x, scaling_step_size, function_tolerance, max_num_steps);
}

void algebra_fwd(KernelCtx& ctx) {
  const AlgebraSpec& spec = *static_cast<const AlgebraSpec*>(ctx.udata);
  const bool y_autodiff = (ctx.variant & 0x1u) != 0;
  const bool gradient = y_autodiff && !values_only(ctx);
  const double* controls = ctx.n_in == 3 ? ctx.in[2].data : nullptr;
  if (controls && ctx.in[2].len != 3)
    throw std::invalid_argument("algebra solver control count mismatch");
  if (controls && gradient)
    throw std::invalid_argument(
        "runtime algebra controls require a value-only solve");
  const double relative = controls ? controls[0] : spec.relative_tolerance;
  const double function = controls ? controls[1] : spec.function_tolerance;
  const int64_t steps =
      controls ? static_cast<int64_t>(controls[2]) : spec.max_num_steps;

  CallbackRunner local_runner;
  CallbackRunner& runner =
      ctx.state ? static_cast<AlgebraState*>(ctx.state)->runner : local_runner;
  if (spec.prog) runner.bind(spec.prog);
  AlgebraSystem system(spec, runner, ctx.in[1].data);
  const Eigen::VectorXd guess =
      Eigen::Map<const Eigen::VectorXd>(ctx.in[0].data, ctx.in[0].len);
  const Eigen::VectorXd solved =
      spec.solver == AlgebraSpec::Newton
          ? solve_newton(system, guess, relative, function, steps)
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
  cb.pack(0.0, ctx.out.data, nullptr, ctx.in[1].data, spec.x_r.data());
  cb.out.resize((size_t)spec.prog->n_outputs());
  cb.forward(cb.in.data(), cb.out.data());
  cb.grad.resize(cb.in.size());
  cb.backward(eta.data(), cb.grad.data());
  const int64_t n_x = spec.prog->callback.n_y;
  const int64_t n_theta = spec.prog->callback.n_theta;
  double* y_adj = ctx.in_adj[1].data;
  for (int64_t i = 0; i < n_theta && i < ctx.in[1].len; ++i)
    y_adj[i] += cb.grad[(size_t)(1 + n_x + i)];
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
