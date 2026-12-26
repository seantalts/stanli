#ifndef STANLI_FINITE_DIFF_HESSIAN_HPP
#define STANLI_FINITE_DIFF_HESSIAN_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace stanli {
namespace detail {

// Central finite differences of direct double gradients in O(n) scratch:
// matches stan::math::internal::finite_diff_hessian_auto's stepsize and
// symmetrization without 2n+1 nested reverse-mode var tapes.
//
// Writes T(k, j) = (g+_k[j] - g-_k[j]) / (4 eps_k). Each cell (i, j), i <= j,
// is T(j, i) + T(i, j) in that operand order, matching the dense two-pass form
// bit-for-bit: row k first keeps T(k, j) for j > k, and the later row j adds
// T(j, k) on the left. `eval_val_grad(x, g)` must evaluate log_prob at `x`
// into the return value and its gradient into `g`.
template <class EvalFn>
double finite_diff_hessian_from_grad(int64_t n, const double* q,
                                     double* grad_out, double* hessian,
                                     EvalFn&& eval_val_grad) {
  const double value = eval_val_grad(q, grad_out);
  std::vector<double> x(static_cast<size_t>(n));
  std::vector<double> gp(static_cast<size_t>(n));
  std::vector<double> gm(static_cast<size_t>(n));
  if (n > 0) std::copy_n(q, n, x.data());
  static const double cbrt_epsilon =
      std::cbrt(std::numeric_limits<double>::epsilon());
  for (int64_t k = 0; k < n; ++k) {
    const double eps = cbrt_epsilon * std::fmax(1.0, std::fabs(q[k]));
    x[static_cast<size_t>(k)] = q[k] + eps;
    (void)eval_val_grad(x.data(), gp.data());
    x[static_cast<size_t>(k)] = q[k] - eps;
    (void)eval_val_grad(x.data(), gm.data());
    x[static_cast<size_t>(k)] = q[k];
    const double d = 4.0 * eps;
    double* row =
        hessian + static_cast<size_t>(k) * static_cast<size_t>(n);
    for (int64_t i = 0; i < k; ++i) {
      double& upper =
          hessian[static_cast<size_t>(i) * static_cast<size_t>(n) +
                  static_cast<size_t>(k)];
      const double h =
          (gp[static_cast<size_t>(i)] - gm[static_cast<size_t>(i)]) / d + upper;
      upper = h;
      row[i] = h;
    }
    const double t =
        (gp[static_cast<size_t>(k)] - gm[static_cast<size_t>(k)]) / d;
    row[k] = t + t;
    for (int64_t j = k + 1; j < n; ++j)
      row[j] =
          (gp[static_cast<size_t>(j)] - gm[static_cast<size_t>(j)]) / d;
  }
  return value;
}

}  // namespace detail
}  // namespace stanli

#endif  // STANLI_FINITE_DIFF_HESSIAN_HPP
