// Algebra solver ops. stan-math performs the Powell/Newton solve and its
// implicit differentiation; the model's algebraic system is evaluated through
// its compiled StanLIR program.
//
// Stan's legacy signature intentionally differentiates only with respect to
// `y`, the parameter vector.  The initial guess `x` selects a root but its
// adjoint is always zero, even when its C++ scalar type is var.  The lowering
// records y's scalar activity in the variant and this kernel never scatters
// into input 0.
#include "solver_common.hpp"

#include <stanli/algebra.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/functor/algebra_solver_adapter.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/functor/jacobian.hpp>
#include <stan/math/rev/functor/solve_newton.hpp>
#include <stan/math/rev/functor/solve_powell.hpp>
#include <stan/math/rev/meta.hpp>

#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace stanli {
namespace {

struct AlgebraState : KernelState {
  CallbackRunner runner;
};

KernelState* make_algebra_state(const KernelShape&) {
  return new AlgebraState();
}

// Both solver functors are non-owning and trivially destructible: Stan Math's
// reverse_pass_callback captures the functor by value in the autodiff arena,
// where destructors never run. CallbackRunner lives in AlgebraState (or a
// caller-owned fallback frame that outlives the solve and Jacobian sweep).
struct MirSystem {
  const AlgebraSpec* spec;
  CallbackRunner* runner = nullptr;

  template <typename T_x, typename T_y>
  Eigen::Matrix<stan::return_type_t<typename T_x::Scalar, typename T_y::Scalar>,
                Eigen::Dynamic, 1>
  operator()(const T_x& x, const T_y& y, const std::vector<double>& x_r,
             const std::vector<int>&, std::ostream* = nullptr) const {
    using T = stan::return_type_t<typename T_x::Scalar, typename T_y::Scalar>;
    if (!spec->prog) missing_callback_program("algebraic system");
    // The program's leading time input is the synthetic unused formal
    // installed by lowering. The remaining inputs are exactly unknown,
    // parameters, and real data.
    std::vector<T> result(static_cast<size_t>(spec->prog->n_outputs()));
    run_callback<T>(*runner, 0.0, x.data(), static_cast<const double*>(nullptr),
                    y.data(), x_r.data(), result.data());
    Eigen::Matrix<T, Eigen::Dynamic, 1> out(
        static_cast<Eigen::Index>(result.size()));
    for (size_t i = 0; i < result.size(); ++i)
      out(static_cast<Eigen::Index>(i)) = result[i];
    return out;
  }
};
static_assert(std::is_trivially_destructible_v<MirSystem>);

struct MirVariadicSystem {
  const AlgebraSpec* spec;
  CallbackRunner* runner = nullptr;

  template <typename T_x, typename T_theta>
  Eigen::Matrix<
      stan::return_type_t<typename T_x::Scalar, typename T_theta::Scalar>,
      Eigen::Dynamic, 1>
  operator()(const T_x& x, std::ostream* const, const T_theta& theta) const {
    using T =
        stan::return_type_t<typename T_x::Scalar, typename T_theta::Scalar>;
    if (!spec->prog) missing_callback_program("algebraic system");
    std::vector<T> result(static_cast<size_t>(spec->prog->n_outputs()));
    run_callback<T>(*runner, 0.0, x.data(), static_cast<const double*>(nullptr),
                    theta.data(), spec->x_r.data(), result.data());
    Eigen::Matrix<T, Eigen::Dynamic, 1> out(
        static_cast<Eigen::Index>(result.size()));
    for (size_t i = 0; i < result.size(); ++i)
      out(static_cast<Eigen::Index>(i)) = result[i];
    return out;
  }
};
static_assert(std::is_trivially_destructible_v<MirVariadicSystem>);

template <typename YVec>
auto dispatch_algebra_solve(const AlgebraSpec& spec, const MirSystem& system,
                            const MirVariadicSystem& variadic_system,
                            const Eigen::Map<const Eigen::VectorXd>& x,
                            const YVec& y, double relative, double function,
                            int64_t steps) {
  if (spec.variadic) {
    if (spec.solver == AlgebraSpec::Newton)
      return stan::math::solve_newton_tol(variadic_system, x, relative,
                                          function, steps, nullptr, y);
    return stan::math::solve_powell_tol(variadic_system, x, relative, function,
                                        steps, nullptr, y);
  }
  if (spec.solver == AlgebraSpec::Newton)
    return stan::math::algebra_solver_newton(
        system, x, y, spec.x_r, spec.x_i, nullptr, relative, function, steps);
  return stan::math::algebra_solver(system, x, y, spec.x_r, spec.x_i, nullptr,
                                    relative, function, steps);
}

void algebra_fwd(KernelCtx& ctx) {
  const AlgebraSpec& spec = *static_cast<const AlgebraSpec*>(ctx.udata);
  const int64_t P = ctx.in[1].len;
  const bool y_autodiff = (ctx.variant & 0x1u) != 0;
  Eigen::Map<const Eigen::VectorXd> x(ctx.in[0].data, ctx.in[0].len);
  Eigen::Map<const Eigen::VectorXd> y(ctx.in[1].data, ctx.in[1].len);

  // Stan's adapter retains the system by reference or arena copy for its
  // deferred reverse-pass callback, so runner must outlive the complete solve
  // and Jacobian sweep.
  CallbackRunner local_runner;
  CallbackRunner& runner =
      ctx.state ? static_cast<AlgebraState*>(ctx.state)->runner : local_runner;
  if (spec.prog) runner.bind(spec.prog);
  const MirSystem system{&spec, &runner};
  const MirVariadicSystem variadic_system{&spec, &runner};

  if (values_only(ctx) || !y_autodiff) {
    const double* controls = ctx.n_in == 3 ? ctx.in[2].data : nullptr;
    if (controls && ctx.in[2].len != 3)
      throw std::invalid_argument("algebra solver control count mismatch");
    const double relative = controls ? controls[0] : spec.relative_tolerance;
    const double function = controls ? controls[1] : spec.function_tolerance;
    const int64_t steps =
        controls ? static_cast<int64_t>(controls[2]) : spec.max_num_steps;
    const Eigen::VectorXd solved = dispatch_algebra_solve(
        spec, system, variadic_system, x, y, relative, function, steps);
    if (solved.size() != ctx.out.len)
      throw std::runtime_error("algebra_solver: result size mismatch");
    std::copy(solved.data(), solved.data() + solved.size(), ctx.out.data);
    return;
  }

  if (ctx.n_in != 2)
    throw std::invalid_argument(
        "runtime algebra controls require a value-only solve");

  // Evaluate the exact var overload inside stan-math's Jacobian helper.
  // Besides keeping the root solve/checks in one implementation, this invokes
  // stan-math's implicit-function pullback rather than a second local
  // derivation of the solver semantics.
  Eigen::VectorXd solved;
  Eigen::MatrixXd jacobian;
  stan::math::jacobian(
      [&](const auto& y_var) {
        return dispatch_algebra_solve(
            spec, system, variadic_system, x, y_var, spec.relative_tolerance,
            spec.function_tolerance, spec.max_num_steps);
      },
      y, solved, jacobian);
  if (solved.size() != ctx.out.len || jacobian.rows() != ctx.out.len ||
      jacobian.cols() != P)
    throw std::runtime_error("algebra_solver: result Jacobian size mismatch");
  std::copy(solved.data(), solved.data() + solved.size(), ctx.out.data);
  for (int64_t o = 0; o < ctx.out.len; ++o)
    for (int64_t i = 0; i < P; ++i) ctx.scratch[o * P + i] = jacobian(o, i);
}

void algebra_bwd(KernelCtx& ctx) {
  // The guess (input 0) is deliberately absent: algebra_solver's return scalar
  // type and pullback depend only on y (input 1).
  scatter_jacobian_bwd(ctx, 1, 2, static_cast<uint8_t>(ctx.variant & 0x1u));
}

int64_t algebra_scratch(const KernelShape& shape) {
  return jacobian_scratch(shape, 1, 2, (shape.variant & 0x1u) != 0);
}

}  // namespace

void register_algebra_kernels() {
  register_kernel(
      OP_ALGEBRA_SOLVER,
      Kernel{algebra_fwd, algebra_bwd, algebra_scratch, make_algebra_state});
}

}  // namespace stanli
