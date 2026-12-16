// One runtime kernel for the complete one-dimensional quadrature family.
// Algorithm selection and tolerances live in QuadratureSpec; callback
// execution is shared with ODE/algebra through RetainedCallback and its
// compiled StanLIR program (callback_runner.hpp).
#include "quadrature_impl.hpp"

namespace stanli {
namespace quad {

bool direct_quadrature_shape_ok(const KernelCtx& ctx,
                                const QuadratureSpec& spec, bool need_adjoint) {
  if (!spec.prog || spec.parameter_count < 0 ||
      ctx.in[2].len < spec.parameter_count || spec.prog->callback.n_y != 1 ||
      spec.prog->callback.n_theta != spec.parameter_count ||
      static_cast<size_t>(spec.prog->callback.n_xr) != spec.x_r.size() ||
      spec.prog->n_outputs() != 1)
    return false;
  if (need_adjoint && (!spec.direct_adj_enabled || !spec.direct_adj))
    return false;
  return true;
}

}  // namespace quad

using namespace quad;

namespace {

KernelState* make_quadrature_state(const KernelShape&) {
  return new QuadratureState();
}

void quadrature_fwd(KernelCtx& ctx) {
  if ((ctx.n_in != 3 && ctx.n_in != 4) || ctx.out.len != 1 ||
      ctx.in[0].len != 1 || ctx.in[1].len != 1)
    throw std::runtime_error("quadrature: malformed kernel arguments");
  const auto& spec = *static_cast<const QuadratureSpec*>(ctx.udata);
  if (ctx.n_in == 4 &&
      (ctx.in[3].len !=
           (spec.method == mir::QuadratureMethod::Integrate1D ? 1 : 3) ||
       solver_activity(ctx).any()))
    throw std::invalid_argument(
        "runtime quadrature controls require a value-only solve");
  const uint8_t mask =
      values_only(ctx) ? 0
                       : static_cast<uint8_t>(solver_activity(ctx).byte() & 7u);
  // Bit 2 is theta; those four instantiations are in quadrature_theta.cpp.
  if ((mask & 4u) != 0) {
    quadrature_eval_theta(ctx, spec, mask);
    return;
  }
  dispatch_bool_mask<2>(mask, [&](auto a, auto b) {
    quadrature_eval<a.value, b.value, false>(ctx, spec);
  });
}

void quadrature_bwd(KernelCtx& ctx) {
  scatter_jacobian_bwd(
      ctx, 0, std::min(ctx.n_in, 3),
      static_cast<uint8_t>(solver_activity(ctx).byte() & 0x7u));
}

int64_t quadrature_scratch(const KernelShape& shape) {
  return jacobian_scratch(shape, 0, std::min<int>(shape.n_in, 3),
                          solver_activity(shape).any());
}

}  // namespace

void register_quadrature_kernels() {
  register_kernel(OP_QUADRATURE,
                  Kernel{quadrature_fwd, quadrature_bwd, quadrature_scratch,
                         make_quadrature_state});
}

}  // namespace stanli
