// DAE solve op. Stan Math's IDAS wrapper performs the state solve and forward
// sensitivities; the retained callback is evaluated by its compiled StanLIR
// program.
#include "solver_common.hpp"

#include <stanli/dae.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/functor/dae.hpp>
#include <stan/math/rev/meta.hpp>

#include <type_traits>
#include <vector>

namespace stanli {
namespace {

using stan::math::var;

struct DaeState : KernelState {
  CallbackRunner runner;
};

KernelState* make_dae_state(const KernelShape&) { return new DaeState(); }

struct DaeResidual {
  const DaeSpec* spec;
  CallbackRunner* runner = nullptr;

  template <typename T_y, typename T_yp, typename T_param>
  Eigen::Matrix<stan::return_type_t<T_y, T_yp, T_param>, Eigen::Dynamic, 1>
  operator()(double t, const Eigen::Matrix<T_y, Eigen::Dynamic, 1>& y,
             const Eigen::Matrix<T_yp, Eigen::Dynamic, 1>& yp, std::ostream*,
             const std::vector<T_param>& theta, const std::vector<double>& x_r,
             const std::vector<int>&) const {
    using T = stan::return_type_t<T_y, T_yp, T_param>;
    Eigen::Matrix<T, Eigen::Dynamic, 1> out(y.size());
    if (spec->prog) {
      run_callback<T>(*runner, t, y.data(), yp.data(), theta.data(), x_r.data(),
                      out.data());
      return out;
    }
    missing_callback_program("DAE residual");
  }
};
static_assert(std::is_trivially_destructible_v<DaeResidual>);

template <typename T_y0, typename T_yp0, typename T_theta>
auto solve(const DaeSpec& spec, CallbackRunner* runner, const double* y_values,
           const double* yp_values, int64_t states, const double* theta_values,
           int64_t parameters, const double* controls) {
  Eigen::Matrix<T_y0, Eigen::Dynamic, 1> y0(states);
  Eigen::Matrix<T_yp0, Eigen::Dynamic, 1> yp0(states);
  for (int64_t i = 0; i < states; ++i) {
    y0(static_cast<Eigen::Index>(i)) = y_values[i];
    yp0(static_cast<Eigen::Index>(i)) = yp_values[i];
  }
  std::vector<T_theta> theta(theta_values, theta_values + parameters);
  return stan::math::dae_tol(
      DaeResidual{&spec, runner}, y0, yp0, spec.t0, spec.ts,
      controls ? controls[0] : spec.rtol, controls ? controls[1] : spec.atol,
      controls ? static_cast<long>(controls[2]) : spec.max_steps, nullptr,
      theta, spec.x_r, spec.x_i);
}

void dae_fwd_data(KernelCtx& ctx, const DaeSpec& spec, CallbackRunner* runner) {
  const int64_t S = ctx.in[0].len;
  const int64_t P = ctx.in[2].len;
  const auto solution = solve<double, double, double>(
      spec, runner, ctx.in[0].data, ctx.in[1].data, S, ctx.in[2].data, P,
      ctx.n_in == 4 ? ctx.in[3].data : nullptr);
  for (size_t n = 0; n < solution.size(); ++n)
    for (int64_t i = 0; i < S; ++i)
      ctx.out.data[static_cast<int64_t>(n) * S + i] = solution[n][i];
}

// Keep the typed input containers alive while harvesting their adjoints.
template <bool YAutodiff, bool YpAutodiff, bool ThetaAutodiff>
void dae_fwd_active(KernelCtx& ctx, const DaeSpec& spec,
                    CallbackRunner* runner) {
  using T_y0 = std::conditional_t<YAutodiff, var, double>;
  using T_yp0 = std::conditional_t<YpAutodiff, var, double>;
  using T_theta = std::conditional_t<ThetaAutodiff, var, double>;
  const int64_t S = ctx.in[0].len, P = ctx.in[2].len, W = 2 * S + P;
  Eigen::Matrix<T_y0, Eigen::Dynamic, 1> y0(S);
  Eigen::Matrix<T_yp0, Eigen::Dynamic, 1> yp0(S);
  for (int64_t i = 0; i < S; ++i) {
    y0(i) = ctx.in[0].data[i];
    yp0(i) = ctx.in[1].data[i];
  }
  std::vector<T_theta> theta(ctx.in[2].data, ctx.in[2].data + P);
  stan::math::nested_rev_autodiff nested;
  const auto solution = stan::math::dae_tol(
      DaeResidual{&spec, runner}, y0, yp0, spec.t0, spec.ts, spec.rtol,
      spec.atol, spec.max_steps, nullptr, theta, spec.x_r, spec.x_i);
  for (size_t n = 0; n < solution.size(); ++n)
    for (int64_t i = 0; i < S; ++i)
      ctx.out.data[static_cast<int64_t>(n) * S + i] = solution[n][i].val();
  double* J = ctx.scratch;
  stan::math::set_zero_all_adjoints_nested();
  for (int64_t o = ctx.out.len; o-- > 0;) {
    auto* output =
        solution[static_cast<size_t>(o / S)][static_cast<Eigen::Index>(o % S)]
            .vi_;
    harvest_precomputed_jacobian_row(output, J + o * W, [&](double* row) {
      solver_detail::harvest_var_slice(row, y0, S);
      solver_detail::harvest_var_slice(row + S, yp0, S);
      solver_detail::harvest_var_slice(row + 2 * S, theta, P);
    });
  }
}

void dae_fwd(KernelCtx& ctx) {
  const DaeSpec& spec = *static_cast<const DaeSpec*>(ctx.udata);
  const int64_t S = ctx.in[0].len;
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
  CallbackRunner local_runner;
  CallbackRunner& runner =
      ctx.state ? static_cast<DaeState*>(ctx.state)->runner : local_runner;
  if (spec.prog) runner.bind(spec.prog);
  if (mask == 0) {
    dae_fwd_data(ctx, spec, &runner);
    return;
  }
  dispatch_bool_mask<3>(mask, [&](auto y, auto yp, auto th) {
    if constexpr (y.value || yp.value || th.value)
      dae_fwd_active<y.value, yp.value, th.value>(ctx, spec, &runner);
  });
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
