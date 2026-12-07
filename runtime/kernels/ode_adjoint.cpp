// CVODES adjoint-sensitivity ODE op. The value pass is a plain double solve.
// Reverse mode reruns the solve on a nested tape and contracts every solution
// with the graph's output adjoints, allowing Stan Math to perform one adjoint
// integration instead of storing a dense forward-sensitivity Jacobian.
#include <stanli/graph.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>

#include <stan/math.hpp>

#include <type_traits>
#include <vector>

namespace stanli {
namespace {

using stan::math::var;

struct AdjointRhs {
  const OdeAdjointSpec* spec;
  EvalState* eval_state = nullptr;
  mutable CallbackRunner runner{spec->prog};

  template <typename T_time, typename T_y, typename T_param>
  Eigen::Matrix<
      stan::return_type_t<T_time, typename std::decay_t<T_y>::Scalar, T_param>,
      Eigen::Dynamic, 1>
  operator()(const T_time& t, const T_y& y, std::ostream* msgs,
             const std::vector<T_param>& theta, const std::vector<double>& x_r,
             const std::vector<int>& x_i) const {
    using T = stan::return_type_t<T_time, typename std::decay_t<T_y>::Scalar,
                                  T_param>;
    using T_state = typename std::decay_t<T_y>::Scalar;
    const Eigen::Matrix<T_state, Eigen::Dynamic, 1> state = y;
    Eigen::Matrix<T, Eigen::Dynamic, 1> out(state.size());
    if (spec->prog) {
      run_callback<T>(runner, t, state.data(),
                      static_cast<const double*>(nullptr), theta.data(),
                      x_r.data(), out.data());
      return out;
    }

    const std::vector<T> rhs = interpret_packed_callback<T>(
        *spec->funs(), "adjoint ODE function", *spec->rhs(),
        {{T(t)}, std::vector<T>(state.data(), state.data() + state.size())},
        spec->args, theta.data(), x_r.data());
    for (size_t i = 0; i < rhs.size(); ++i) out((Eigen::Index)i) = rhs[i];
    return out;
  }
};

template <typename T_y0, typename T_t0, typename T_ts, typename T_theta>
auto solve(const OdeAdjointSpec& spec, const T_y0& y0, const T_t0& t0,
           const std::vector<T_ts>& ts, const std::vector<T_theta>& theta,
           const double* controls, EvalState* state) {
  const Eigen::Index S = y0.size();
  Eigen::Map<const Eigen::VectorXd> atol_forward(
      controls ? controls + 1 : spec.absolute_tolerance_forward.data(),
      controls ? S : (Eigen::Index)spec.absolute_tolerance_forward.size());
  Eigen::Map<const Eigen::VectorXd> atol_backward(
      controls ? controls + S + 2 : spec.absolute_tolerance_backward.data(),
      controls ? S : (Eigen::Index)spec.absolute_tolerance_backward.size());
  return stan::math::ode_adjoint_tol_ctl(
      AdjointRhs{&spec, state}, y0, t0, ts,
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
  const auto solution =
      solve(spec, y0, t0, ts, theta, ctx.n_in == 5 ? ctx.in[4].data : nullptr,
            ctx.eval_state);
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

  const auto solution = solve(spec, y0, t0, ts, theta, nullptr, ctx.eval_state);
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

void register_ode_adjoint_kernels() {
  register_kernel(OP_ODE_ADJOINT,
                  Kernel{ode_adjoint_fwd, ode_adjoint_bwd, nullptr});
}

}  // namespace stanli
