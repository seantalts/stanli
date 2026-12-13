// Internal helpers shared by solver kernels (ODE, DAE, algebra, quadrature).
#ifndef STANLI_KERNELS_SOLVER_COMMON_HPP
#define STANLI_KERNELS_SOLVER_COMMON_HPP

#include <stanli/optable.hpp>

#include <stan/math/rev/core.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace stanli {

namespace solver_detail {

template <size_t Remaining, size_t Bit, bool... Bits, typename F>
decltype(auto) dispatch_bool_mask_impl(uint8_t mask, F&& fn) {
  if constexpr (Remaining == 0) {
    return std::forward<F>(fn)(std::bool_constant<Bits>{}...);
  } else {
    if ((mask & (uint8_t{1} << Bit)) != 0) {
      return dispatch_bool_mask_impl<Remaining - 1, Bit + 1, Bits..., true>(
          mask, std::forward<F>(fn));
    }
    return dispatch_bool_mask_impl<Remaining - 1, Bit + 1, Bits..., false>(
        mask, std::forward<F>(fn));
  }
}

template <typename T>
void harvest_var_element(double& dst, const T& x) {
  if constexpr (std::is_same_v<std::decay_t<T>, stan::math::var>) {
    dst = x.adj();
    x.vi_->adj_ = 0.0;
  } else {
    dst = 0.0;
  }
}

template <typename Container>
void harvest_var_slice(double* dst, const Container& values, int64_t len) {
  using Elem = std::decay_t<decltype(values[0])>;
  if constexpr (std::is_same_v<Elem, stan::math::var>) {
    for (int64_t i = 0; i < len; ++i) {
      dst[i] = values[i].adj();
      values[i].vi_->adj_ = 0.0;
    }
  } else {
    std::fill_n(dst, len, 0.0);
  }
}

}  // namespace solver_detail

// Runtime-to-compile-time dispatch over an N-bit boolean activity mask.
// Invokes fn(std::bool_constant<B0>{}, ..., std::bool_constant<B_{N-1}>{}).
template <size_t N, typename F>
decltype(auto) dispatch_bool_mask(uint8_t mask, F&& fn) {
  return solver_detail::dispatch_bool_mask_impl<N, 0>(mask,
                                                      std::forward<F>(fn));
}

// Dense Jacobian scratch size (out.len * sum(in[begin_in..end_in).len)) for
// solver kernels that stash forward sensitivities for reverse-mode pullback.
inline int64_t jacobian_scratch(const Op& op, const Slot* slots, int begin_in,
                                int end_in, bool active) {
  if (!active) return 0;
  int64_t width = 0;
  for (int k = begin_in; k < end_in; ++k) width += slots[op.in[k]].len;
  return slots[op.out].len * width;
}

// Reverse-mode vector-Jacobian product for solver kernels. Preserves exact
// reverse-row accumulation order (o = out.len - 1 down to 0). Bit (k -
// begin_in) of active_mask controls whether input k receives adjoints.
inline void scatter_jacobian_bwd(const KernelCtx& ctx, int begin_in, int end_in,
                                 uint8_t active_mask) {
  if (active_mask == 0) return;
  bool any_dest = false;
  int64_t offsets[sizeof(ctx.in) / sizeof(ctx.in[0])] = {};
  int64_t width = 0;
  for (int k = begin_in; k < end_in; ++k) {
    offsets[k] = width;
    width += ctx.in[k].len;
    if ((active_mask & (uint8_t{1} << (k - begin_in))) != 0 &&
        ctx.in_adj[k].data != nullptr) {
      any_dest = true;
    }
  }
  if (!any_dest) return;
  const double* J = ctx.scratch;
  const double* out_adj_vec = ctx.out_adj_vec.data;
  for (int64_t o = ctx.out.len; o-- > 0;) {
    const double adj = out_adj_vec ? out_adj_vec[o] : ctx.out_adj;
    const double* row = J + o * width;
    for (int k = begin_in; k < end_in; ++k) {
      if ((active_mask & (uint8_t{1} << (k - begin_in))) == 0 ||
          ctx.in_adj[k].data == nullptr)
        continue;
      const int64_t len = ctx.in[k].len;
      const double* src = row + offsets[k];
      double* dst = ctx.in_adj[k].data;
      for (int64_t i = 0; i < len; ++i) dst[i] += adj * src[i];
    }
  }
}

// Harvest one row of a Stan Math precomputed-gradient output vari into `row`.
// Chains only `output` and resets `output->adj_` after `harvest_inputs(row)`
// reads and clears each active input vari's adjoint.
template <typename HarvestInputs>
void harvest_precomputed_jacobian_row(stan::math::vari* output, double* row,
                                      HarvestInputs&& harvest_inputs) {
  output->adj_ = 1.0;
  output->chain();
  harvest_inputs(row);
  output->adj_ = 0.0;
}

}  // namespace stanli

#endif
