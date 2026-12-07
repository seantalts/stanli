// Legacy algebra_solver.  stan-math performs the Powell solve and its
// implicit differentiation; the model's algebraic system is evaluated from
// retained MIR, through its compiled StanLIR program when it compiled and the
// MIR interpreter otherwise.
//
// Stan's legacy signature intentionally differentiates only with respect to
// `y`, the parameter vector.  The initial guess `x` selects a root but its
// adjoint is always zero, even when its C++ scalar type is var.  The lowering
// records y's scalar activity in the variant and this kernel never scatters
// into input 0.
#include <stanli/algebra.hpp>
#include <stanli/graph.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace {

struct MirSystem {
  const AlgebraSpec* spec;
  EvalState* eval_state = nullptr;
  mutable CallbackRunner runner{spec->prog};

  template <typename T_x, typename T_y>
  Eigen::Matrix<stan::return_type_t<typename T_x::Scalar, typename T_y::Scalar>,
                Eigen::Dynamic, 1>
  operator()(const T_x& x, const T_y& y, const std::vector<double>& x_r,
             const std::vector<int>& x_i, std::ostream* = nullptr) const {
    using T = stan::return_type_t<typename T_x::Scalar, typename T_y::Scalar>;
    std::vector<T> result;
    if (spec->prog) {
      // The program's leading time input is the synthetic unused formal
      // installed by lowering. The remaining inputs are exactly unknown,
      // parameters, and real data.
      result.resize((size_t)spec->prog->n_outputs());
      run_callback<T>(runner, 0.0, x.data(),
                      static_cast<const double*>(nullptr), y.data(), x_r.data(),
                      result.data());
    } else {
      const mir::FunDef* system = spec->system();
      if (!system)
        throw std::runtime_error("algebra_solver: missing algebraic system");
      std::vector<std::vector<T>> reals(3);
      reals[0].reserve((size_t)x.size());
      reals[1].reserve((size_t)y.size());
      for (Eigen::Index i = 0; i < x.size(); ++i) reals[0].push_back(T(x(i)));
      for (Eigen::Index i = 0; i < y.size(); ++i) reals[1].push_back(T(y(i)));
      reals[2].reserve(x_r.size());
      for (double value : x_r) reals[2].push_back(T(value));
      std::vector<std::vector<int>> ints{x_i};
      MirInterp<T> ev(*spec->funs(), "algebraic system");
      result = ev.call(*system, reals, ints);
    }
    Eigen::Matrix<T, Eigen::Dynamic, 1> out((Eigen::Index)result.size());
    for (size_t i = 0; i < result.size(); ++i) out((Eigen::Index)i) = result[i];
    return out;
  }
};

struct MirVariadicSystem {
  const AlgebraSpec* spec;
  EvalState* eval_state = nullptr;
  mutable CallbackRunner runner{spec->prog};

  template <typename T_x, typename T_theta>
  Eigen::Matrix<
      stan::return_type_t<typename T_x::Scalar, typename T_theta::Scalar>,
      Eigen::Dynamic, 1>
  operator()(const T_x& x, std::ostream* const, const T_theta& theta) const {
    using T =
        stan::return_type_t<typename T_x::Scalar, typename T_theta::Scalar>;
    std::vector<T> result;
    if (spec->prog) {
      result.resize((size_t)spec->prog->n_outputs());
      run_callback<T>(runner, 0.0, x.data(),
                      static_cast<const double*>(nullptr), theta.data(),
                      spec->x_r.data(), result.data());
    } else {
      const mir::FunDef* system = spec->system();
      if (!system) throw std::runtime_error("solve: missing algebraic system");
      std::vector<T> unknown;
      unknown.reserve((size_t)x.size());
      for (Eigen::Index i = 0; i < x.size(); ++i) unknown.push_back(T(x(i)));
      result = interpret_packed_callback<T>(
          *spec->funs(), "algebraic system", *system, {std::move(unknown)},
          spec->args, theta.data(), spec->x_r.data());
    }
    Eigen::Matrix<T, Eigen::Dynamic, 1> out((Eigen::Index)result.size());
    for (size_t i = 0; i < result.size(); ++i) out((Eigen::Index)i) = result[i];
    return out;
  }
};

Eigen::VectorXd solve_double(const AlgebraSpec& spec, const Desc& x_desc,
                             const Desc& y_desc, const double* controls,
                             EvalState* state) {
  const double relative = controls ? controls[0] : spec.relative_tolerance;
  const double function = controls ? controls[1] : spec.function_tolerance;
  const int64_t steps =
      controls ? static_cast<int64_t>(controls[2]) : spec.max_num_steps;
  Eigen::Map<const Eigen::VectorXd> x(x_desc.data, x_desc.len);
  Eigen::Map<const Eigen::VectorXd> y(y_desc.data, y_desc.len);
  if (spec.variadic) {
    if (spec.solver == AlgebraSpec::Newton)
      return stan::math::solve_newton_tol(MirVariadicSystem{&spec, state}, x,
                                          relative, function, steps, nullptr,
                                          y);
    return stan::math::solve_powell_tol(MirVariadicSystem{&spec, state}, x,
                                        relative, function, steps, nullptr, y);
  }
  if (spec.solver == AlgebraSpec::Newton)
    return stan::math::algebra_solver_newton(MirSystem{&spec, state}, x, y,
                                             spec.x_r, spec.x_i, nullptr,
                                             relative, function, steps);
  return stan::math::algebra_solver(MirSystem{&spec, state}, x, y, spec.x_r,
                                    spec.x_i, nullptr, relative, function,
                                    steps);
}

void algebra_fwd(KernelCtx& ctx) {
  const AlgebraSpec& spec = *static_cast<const AlgebraSpec*>(ctx.udata);
  const int64_t P = ctx.in[1].len;
  const bool y_autodiff = (ctx.variant & 0x1u) != 0;

  if (values_only(ctx) || !y_autodiff) {
    const double* controls = ctx.n_in == 3 ? ctx.in[2].data : nullptr;
    if (controls && ctx.in[2].len != 3)
      throw std::invalid_argument("algebra solver control count mismatch");
    const Eigen::VectorXd solved =
        solve_double(spec, ctx.in[0], ctx.in[1], controls, ctx.eval_state);
    if (solved.size() != ctx.out.len)
      throw std::runtime_error("algebra_solver: result size mismatch");
    std::copy(solved.data(), solved.data() + solved.size(), ctx.out.data);
    return;
  }

  if (ctx.n_in != 2)
    throw std::invalid_argument(
        "runtime algebra controls require a value-only solve");

  // Evaluate the exact legacy var overload inside stan-math's Jacobian
  // helper.  Besides keeping the root solve/checks in one implementation,
  // this invokes stan-math's implicit-function pullback rather than a second
  // local derivation of the solver semantics.
  Eigen::Map<const Eigen::VectorXd> x(ctx.in[0].data, ctx.in[0].len);
  Eigen::Map<const Eigen::VectorXd> y(ctx.in[1].data, ctx.in[1].len);
  Eigen::VectorXd solved;
  Eigen::MatrixXd jacobian;
  // Stan's adapter retains a reference to the system for its deferred
  // reverse-pass callback, so it must outlive the complete Jacobian sweep.
  const MirSystem system{&spec, ctx.eval_state};
  stan::math::jacobian(
      [&](const auto& y_var) {
        if (spec.variadic) {
          if (spec.solver == AlgebraSpec::Newton)
            return stan::math::solve_newton_tol(
                MirVariadicSystem{&spec, ctx.eval_state}, x,
                spec.relative_tolerance, spec.function_tolerance,
                spec.max_num_steps, nullptr, y_var);
          return stan::math::solve_powell_tol(
              MirVariadicSystem{&spec, ctx.eval_state}, x,
              spec.relative_tolerance, spec.function_tolerance,
              spec.max_num_steps, nullptr, y_var);
        }
        if (spec.solver == AlgebraSpec::Newton)
          return stan::math::algebra_solver_newton(
              system, x, y_var, spec.x_r, spec.x_i, nullptr,
              spec.relative_tolerance, spec.function_tolerance,
              spec.max_num_steps);
        return stan::math::algebra_solver(system, x, y_var, spec.x_r, spec.x_i,
                                          nullptr, spec.relative_tolerance,
                                          spec.function_tolerance,
                                          spec.max_num_steps);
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
  // The guess is deliberately absent: legacy algebra_solver's return scalar
  // type and pullback depend only on y.
  if ((ctx.variant & 0x1u) == 0 || ctx.in_adj[1].data == nullptr) return;
  const int64_t P = ctx.in[1].len;
  for (int64_t o = ctx.out.len; o-- > 0;) {
    const double adj = ctx.out_adj_vec.data[o];
    for (int64_t i = 0; i < P; ++i)
      ctx.in_adj[1].data[i] += adj * ctx.scratch[o * P + i];
  }
}

int64_t algebra_scratch(const Op& op, const Slot* slots) {
  if ((op.variant & 0x1u) == 0) return 0;
  return slots[op.out].len * slots[op.in[1]].len;
}

}  // namespace

void register_algebra_kernels() {
  register_kernel(OP_ALGEBRA_SOLVER,
                  Kernel{algebra_fwd, algebra_bwd, algebra_scratch});
}

}  // namespace stanli
