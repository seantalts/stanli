// The quadrature instantiations with an active theta, split from
// quadrature.cpp; see quadrature_impl.hpp.
#include "quadrature_impl.hpp"

namespace stanli {
namespace quad {

void quadrature_eval_theta(KernelCtx& ctx, const QuadratureSpec& spec,
                           uint8_t mask) {
  dispatch_bool_mask<2>(mask, [&](auto a, auto b) {
    quadrature_eval<a.value, b.value, true>(ctx, spec);
  });
}

}  // namespace quad
}  // namespace stanli
