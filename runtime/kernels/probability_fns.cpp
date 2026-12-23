// Probability functions with algorithmic reverse-mode implementations in Math.
// The reverse pass below is written in plain doubles and replays the reverse
// sweep of the Stan Math tape that it replaces: the same statements, in the
// same order, accumulating each adjoint from +0 in the order that the tape
// visits it. That keeps every bit of the gradient, signed zeros and non-finite
// values included.
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/optable.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/hypergeometric_2F1.hpp>
#include <stan/math/prim/fun/hypergeometric_pFq.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/inv_inc_beta.hpp>
#include <stan/math/prim/prob/student_t_lpdf.hpp>
#include <stan/math/prim/prob/student_t_qf.hpp>

#include <cmath>
#include <vector>

namespace stanli {
namespace {

void student_t_qf_fwd(KernelCtx& ctx) {
  for (int64_t i = 0; i < ctx.out.len; ++i) {
    double a[4];
    for (int k = 0; k < 4; ++k)
      a[k] = ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i];
    ctx.out.data[i] = stan::math::student_t_qf(a[0], a[1], a[2], a[3]);
  }
}

// ---- student_t_qf -----------------------------------------------------------
// Stan Math's rev student_t_qf (rev/prob/student_t_qf.hpp) makes
// one callback per element, and only for 0 < p < 1 with p != 0.5: at the
// other points it returns a constant, so no input receives anything. An
// input binds as var exactly when it is active, so each partial below is
// computed only for an active input, as the callback's `if constexpr` does.
//
// The former backward summed result[i] * w[i] on the tape. That gives each
// element the adjoint 0 + w[i], and its sweep visits the callbacks in
// reverse element order, so a broadcast input adds its terms from the last
// element to the first.
void stq_element_bwd(const double* a, const bool* active, double vi_adj,
                     double* const* acc) {
  const double p_val = a[0], nu_val = a[1], mu_val = a[2], sigma_val = a[3];
  if (p_val == 0.0 || p_val == 1.0 || p_val == 0.5) return;
  using std::sqrt;
  const double p_val_flip = p_val < 0.5 ? p_val : 1.0 - p_val;
  const double p_sign = p_val < 0.5 ? -1.0 : 1.0;
  const double ibeta_arg =
      stan::math::inv_inc_beta(0.5 * nu_val, 0.5, 2 * p_val_flip);
  const double ret_val =
      mu_val + p_sign * sigma_val * sqrt(nu_val) * sqrt(-1.0 + 1.0 / ibeta_arg);
  const double sqrt_inv_ibeta_m1 = sqrt(stan::math::inv(ibeta_arg) - 1.0);
  if (active[0] && p_val > 0.0 && p_val < 1.0)
    *acc[0] += vi_adj * std::exp(-stan::math::student_t_lpdf(
                            ret_val, nu_val, mu_val, sigma_val));
  if (active[1]) {
    const double half_nu = nu_val / 2.0;
    const double nu_p1_div_2 = (1.0 + nu_val) / 2.0;
    Eigen::Matrix<double, 3, 1> hyper_arg_a{0.5, half_nu, half_nu};
    Eigen::Matrix<double, 2, 1> hyper_arg_b{1.0 + half_nu, 1.0 + half_nu};
    const double hyper_arg =
        stan::math::hypergeometric_pFq(hyper_arg_a, hyper_arg_b, ibeta_arg);
    const double hyper2f1 = stan::math::hypergeometric_2F1(
        1.0, nu_p1_div_2, (2.0 + nu_val) / 2.0, ibeta_arg);
    const double digamma_a1 = stan::math::digamma(half_nu);
    const double digamma_a2 = stan::math::digamma(nu_p1_div_2);
    const double arg_1 = (4.0 * hyper_arg * sqrt(1.0 - ibeta_arg)) / nu_val;
    const double arg_2 = -2.0 * hyper2f1 * (-1.0 + ibeta_arg) *
                         (std::log(ibeta_arg) - digamma_a1 + digamma_a2);
    const double num1 = sigma_val * (-2.0 + (2.0 - arg_1 + arg_2) / ibeta_arg);
    const double den1 = 4.0 * sqrt(nu_val) * sqrt_inv_ibeta_m1;
    *acc[1] += vi_adj * p_sign * num1 / den1;
  }
  if (active[2] && p_val > 0.0 && p_val < 1.0) *acc[2] += vi_adj;
  if (active[3] && p_val > 0.0 && p_val < 1.0)
    *acc[3] += vi_adj * p_sign * sqrt(nu_val) * sqrt_inv_ibeta_m1;
}

void student_t_qf_bwd(KernelCtx& ctx) {
  ScratchMark scratch(ctx_scratch(ctx));
  bool active[4];
  double* acc[4] = {nullptr, nullptr, nullptr, nullptr};
  for (int k = 0; k < 4; ++k) {
    active[k] = ctx.in_adj[k].data != nullptr;
    if (active[k])
      acc[k] = scratch.arena()->alloc_zero<double>(
          static_cast<size_t>(ctx.in[k].len));
  }
  for (int64_t i = ctx.out.len - 1; i >= 0; --i) {
    double a[4];
    double* slot[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int k = 0; k < 4; ++k) {
      const int64_t j = ctx.in[k].len == 1 ? 0 : i;
      a[k] = ctx.in[k].data[j];
      if (active[k]) slot[k] = &acc[k][j];
    }
    const double w = ctx.out.len == 1 ? ctx.out_adj : ctx.out_adj_vec.data[i];
    stq_element_bwd(a, active, 0.0 + w, slot);
  }
  for (int k = 0; k < 4; ++k)
    if (active[k])
      for (int64_t j = 0; j < ctx.in[k].len; ++j)
        ctx.in_adj[k].data[j] += acc[k][j];
}

}  // namespace

void register_probability_fns_kernels() {
  register_kernel(OP_STUDENT_T_QF,
                  {student_t_qf_fwd, student_t_qf_bwd, nullptr});
  // poisson_binomial_{lpmf,cdf,lcdf,lccdf} have no kernel: the MIR lowering
  // and interpreter inline them from
  // runtime/stdlib/matrix/poisson_binomial.stanfunctions.
}
}  // namespace stanli
