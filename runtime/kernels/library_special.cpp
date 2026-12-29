// inc_beta, inv_inc_beta and the hypergeometric functions in double. The
// forwards are Stan Math's prim functions. Stan Math's reverse mode computes
// these partials in double too, with the prim gradient helpers
// (grad_reg_inc_beta, grad_2F1, grad_pFq) or a closed form in double; each
// backward below calls the same helper or formula. The one exception is
// hypergeometric_3F2 at z = 1 with sum(b) < sum(a), where Stan Math sums the
// series on var; hypergeometric_3F2_infsum_grad carries the derivative of
// each term along with the sum instead.
#include "inc_beta_grad.hpp"
#include "library_double.hpp"

#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/eigen_comparisons.hpp>
#include <stan/math/prim/fun/fabs.hpp>
#include <stan/math/prim/fun/grad_2F1.hpp>
#include <stan/math/prim/fun/grad_pFq.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/hypergeometric_2F1.hpp>
#include <stan/math/prim/fun/hypergeometric_3F2.hpp>
#include <stan/math/prim/fun/hypergeometric_pFq.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv_inc_beta.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>

#include <array>
#include <cmath>
#include <tuple>

namespace stanli {
namespace {

using libdbl::VecD;

// Adds seed * partial to the adjoint of scalar input k, if it has one.
void add_scalar_adj(KernelCtx& ctx, int k, double contribution) {
  if (ctx.in_adj[k].data) ctx.in_adj[k].data[0] += contribution;
}
VecD in_vec(const KernelCtx& ctx, int k) {
  return Eigen::Map<const VecD>(ctx.in[k].data, ctx.in[k].len);
}
void add_vec_adj(KernelCtx& ctx, int k, double seed, const VecD& partials) {
  if (!ctx.in_adj[k].data) return;
  for (int64_t i = 0; i < ctx.in[k].len; ++i)
    ctx.in_adj[k].data[i] += seed * partials(i);
}

// ---- inc_beta(a, b, z) ----------------------------------------------------
void inc_beta_fwd(KernelCtx& ctx) {
  ctx.out.data[0] = stan::math::inc_beta(ctx.in[0].data[0], ctx.in[1].data[0],
                                         ctx.in[2].data[0]);
}
// Partial derivatives of I_c(a, b) via dens::log_inc_beta_grad (falling back
// to Stan Math's grad_reg_inc_beta at endpoints or non-finite results).
void inc_beta_bwd(KernelCtx& ctx) {
  const double a = ctx.in[0].data[0], b = ctx.in[1].data[0],
               c = ctx.in[2].data[0];
  const double adj = ctx.out_adj;
  if (a > 0.0 && std::isfinite(a) && b > 0.0 && std::isfinite(b) && c > 0.0 &&
      c < 1.0) {
    const double I =
        ctx.out.data ? ctx.out.data[0] : stan::math::inc_beta(a, b, c);
    double dlog_c = 0.0, dlog_a = 0.0, dlog_b = 0.0;
    if (std::isnormal(I) &&
        dens::log_inc_beta_grad(a, b, c, false, I, dlog_c, dlog_a, dlog_b)) {
      const double d_a = I * dlog_a;
      const double d_b = I * dlog_b;
      if (std::isfinite(d_a) && std::isfinite(d_b)) {
        const double d_c = std::isfinite(dlog_c)
                               ? I * dlog_c
                               : std::pow(1 - c, b - 1) * std::pow(c, a - 1) /
                                     stan::math::beta(a, b);
        add_scalar_adj(ctx, 0, adj * d_a);
        add_scalar_adj(ctx, 1, adj * d_b);
        add_scalar_adj(ctx, 2, adj * d_c);
        return;
      }
    }
  }
  double d_a;
  double d_b;
  const double beta_ab = stan::math::beta(a, b);
  stan::math::grad_reg_inc_beta(d_a, d_b, a, b, c, stan::math::digamma(a),
                                stan::math::digamma(b),
                                stan::math::digamma(a + b), beta_ab);
  add_scalar_adj(ctx, 0, adj * d_a);
  add_scalar_adj(ctx, 1, adj * d_b);
  add_scalar_adj(ctx, 2,
                 adj * std::pow(1 - c, b - 1) * std::pow(c, a - 1) / beta_ab);
}

// ---- inv_inc_beta(a, b, p) ------------------------------------------------
void inv_inc_beta_fwd(KernelCtx& ctx) {
  ctx.out.data[0] = stan::math::inv_inc_beta(
      ctx.in[0].data[0], ctx.in[1].data[0], ctx.in[2].data[0]);
}
// The reverse callback of Stan Math's inv_inc_beta.
void inv_inc_beta_bwd(KernelCtx& ctx) {
  using stan::math::digamma;
  using stan::math::hypergeometric_3F2;
  using stan::math::inc_beta;
  using stan::math::lgamma;
  using std::exp;
  using std::log;
  const double a_val = ctx.in[0].data[0], b_val = ctx.in[1].data[0],
               p_val = ctx.in[2].data[0];
  const double w = stan::math::inv_inc_beta(a_val, b_val, p_val);
  const double vi_adj = ctx.out_adj;
  double log_w = log(w);
  double log1m_w = stan::math::log1m(w);
  double one_m_a = 1 - a_val;
  double one_m_b = 1 - b_val;
  double one_m_w = 1 - w;
  double ap1 = a_val + 1;
  double bp1 = b_val + 1;
  double lbeta_ab = stan::math::lbeta(a_val, b_val);
  double digamma_apb = digamma(a_val + b_val);

  if (ctx.in_adj[0].data) {
    double da1 = exp(one_m_b * log1m_w + one_m_a * log_w);
    double da2 =
        a_val * log_w + 2 * lgamma(a_val) +
        log(hypergeometric_3F2({a_val, a_val, one_m_b}, {ap1, ap1}, w)) -
        2 * lgamma(ap1);
    double da3 = inc_beta(a_val, b_val, w) * exp(lbeta_ab) *
                 (log_w - digamma(a_val) + digamma_apb);
    ctx.in_adj[0].data[0] += vi_adj * da1 * (exp(da2) - da3);
  }
  if (ctx.in_adj[1].data) {
    double db1 = (w - 1) * exp(-b_val * log1m_w + one_m_a * log_w);
    double db2 =
        2 * lgamma(b_val) +
        log(hypergeometric_3F2({b_val, b_val, one_m_a}, {bp1, bp1}, one_m_w)) -
        2 * lgamma(bp1) + b_val * log1m_w;
    double db3 = inc_beta(b_val, a_val, one_m_w) * exp(lbeta_ab) *
                 (log1m_w - digamma(b_val) + digamma_apb);
    ctx.in_adj[1].data[0] += vi_adj * db1 * (exp(db2) - db3);
  }
  if (ctx.in_adj[2].data) {
    ctx.in_adj[2].data[0] +=
        vi_adj * exp(one_m_b * log1m_w + one_m_a * log_w + lbeta_ab);
  }
}

// ---- hypergeometric_2F1(a1, a2, b, z) -------------------------------------
void hypergeometric_2F1_fwd(KernelCtx& ctx) {
  ctx.out.data[0] =
      stan::math::hypergeometric_2F1(ctx.in[0].data[0], ctx.in[1].data[0],
                                     ctx.in[2].data[0], ctx.in[3].data[0]);
}
// Stan Math's reverse callback takes all four partials when every argument
// is a var, which is how the tape version of this kernel called it.
void hypergeometric_2F1_bwd(KernelCtx& ctx) {
  const auto grad = stan::math::internal::grad_2F1_impl<true, true, true, true>(
      ctx.in[0].data[0], ctx.in[1].data[0], ctx.in[2].data[0],
      ctx.in[3].data[0]);
  const double adj = ctx.out_adj;
  add_scalar_adj(ctx, 0, adj * std::get<0>(grad));
  add_scalar_adj(ctx, 1, adj * std::get<1>(grad));
  add_scalar_adj(ctx, 2, adj * std::get<2>(grad));
  add_scalar_adj(ctx, 3, adj * std::get<3>(grad));
}

// ---- hypergeometric_pFq(a, b, z) and hypergeometric_3F2(a, b, z) ----------
void pfq_bwd_from(KernelCtx& ctx, const VecD& a, const VecD& b, double z) {
  const double pfq_val = stan::math::hypergeometric_pFq(a, b, z);
  const auto grad = stan::math::grad_pFq<true, true, true>(pfq_val, a, b, z);
  const double adj = ctx.out_adj;
  add_vec_adj(ctx, 0, adj, std::get<0>(grad));
  add_vec_adj(ctx, 1, adj, std::get<1>(grad));
  add_scalar_adj(ctx, 2, adj * std::get<2>(grad));
}

void hypergeometric_pFq_fwd(KernelCtx& ctx) {
  ctx.out.data[0] = stan::math::hypergeometric_pFq(
      in_vec(ctx, 0), in_vec(ctx, 1), ctx.in[2].data[0]);
}
void hypergeometric_pFq_bwd(KernelCtx& ctx) {
  pfq_bwd_from(ctx, in_vec(ctx, 0), in_vec(ctx, 1), ctx.in[2].data[0]);
}

// The partials of Stan Math's internal::hypergeometric_3F2_infsum (with its
// default precision and step limit): the same loop, carrying the derivative
// of log_t with respect to a (3), b (2) and z, and of the sum.
std::array<double, 6> hypergeometric_3F2_infsum_grad(const VecD& a,
                                                     const VecD& b, double z) {
  const double precision = 1e-6;
  const int max_steps = 1e5;
  Eigen::Array3d a_array = a.array();
  Eigen::Array3d b_array(b(0), b(1), 1.0);
  const auto sign = [](double x) { return (x > 0) - (x < 0); };
  const auto signs_prod = [&](const Eigen::Array3d& x) {
    return sign(x(0)) * sign(x(1)) * sign(x(2));
  };
  std::array<double, 6> d_log_t{}, d_acc{};
  double log_t = 0.0;
  const double log_z = std::log(std::fabs(z));
  const double d_log_z = 1.0 / z;
  int t_sign = sign(z) * signs_prod(a_array) * signs_prod(b_array);
  int k = 0;
  const double log_precision = std::log(precision);
  while (k <= max_steps && log_t >= log_precision) {
    double p = 0.0;
    std::array<double, 6> d_p{};
    for (int i = 0; i < 3; ++i) {
      const bool zero = a_array(i) == 0;
      p += std::log(std::fabs(zero ? 1.0 : a_array(i)));
      d_p[i] = zero ? 0.0 : 1.0 / a_array(i);
    }
    for (int i = 0; i < 3; ++i) {
      const bool zero = b_array(i) == 0;
      p -= std::log(std::fabs(zero ? 1.0 : b_array(i)));
      if (i < 2) d_p[3 + i] = zero ? 0.0 : -1.0 / b_array(i);
    }
    if (p == stan::math::NEGATIVE_INFTY) break;
    log_t += p + log_z;
    d_p[5] = d_log_z;
    const double term = t_sign * std::exp(log_t);
    for (int i = 0; i < 6; ++i) {
      d_log_t[i] += d_p[i];
      d_acc[i] += term * d_log_t[i];
    }
    k++;
    a_array += 1.0;
    b_array += 1.0;
    t_sign = signs_prod(a_array) * signs_prod(b_array) * t_sign;
  }
  return d_acc;
}

void hypergeometric_3F2_fwd(KernelCtx& ctx) {
  ctx.out.data[0] = stan::math::hypergeometric_3F2(
      in_vec(ctx, 0), in_vec(ctx, 1), ctx.in[2].data[0]);
}
// Stan Math's hypergeometric_3F2 checks its arguments (as the forward did)
// and then takes one of two paths, as here.
void hypergeometric_3F2_bwd(KernelCtx& ctx) {
  const VecD a = in_vec(ctx, 0), b = in_vec(ctx, 1);
  const double z = ctx.in[2].data[0];
  if (z == 1.0 && (b.sum() - a.sum()) < 0.0) {
    const auto d = hypergeometric_3F2_infsum_grad(a, b, z);
    const double adj = ctx.out_adj;
    for (int k = 0; k < 2; ++k)
      if (ctx.in_adj[k].data)
        for (int i = 0; i < (k == 0 ? 3 : 2); ++i)
          ctx.in_adj[k].data[i] += adj * d[3 * k + i];
    add_scalar_adj(ctx, 2, adj * d[5]);
    return;
  }
  pfq_bwd_from(ctx, a, b, z);
}

}  // namespace

void register_library_special_kernels() {
  register_kernel(OP_INC_BETA, Kernel{inc_beta_fwd, inc_beta_bwd, nullptr});
  register_kernel(OP_INV_INC_BETA,
                  Kernel{inv_inc_beta_fwd, inv_inc_beta_bwd, nullptr});
  register_kernel(
      OP_HYPERGEOMETRIC_2F1,
      Kernel{hypergeometric_2F1_fwd, hypergeometric_2F1_bwd, nullptr});
  register_kernel(
      OP_HYPERGEOMETRIC_3F2,
      Kernel{hypergeometric_3F2_fwd, hypergeometric_3F2_bwd, nullptr});
  register_kernel(
      OP_HYPERGEOMETRIC_PFQ,
      Kernel{hypergeometric_pFq_fwd, hypergeometric_pFq_bwd, nullptr});
}

}  // namespace stanli
