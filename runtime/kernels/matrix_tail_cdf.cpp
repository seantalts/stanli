// The CDFs that the recorder cannot take (STANLI_TAIL_CDF_LIST and
// STANLI_TAIL_INT_CDF_LIST), split from matrix_fns.cpp.
#include "inc_beta_grad.hpp"

#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/modified_bessel_first_kind.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/prob/neg_binomial_2_lccdf.hpp>
#include <stan/math/prim/prob/neg_binomial_2_lcdf.hpp>
#include <stan/math/prim/prob/neg_binomial_lccdf.hpp>
#include <stan/math/prim/prob/normal_cdf.hpp>
#include <stan/math/prim/prob/von_mises_cdf.hpp>
#include <stan/math/prim/prob/von_mises_lccdf.hpp>
#include <stan/math/prim/prob/von_mises_lcdf.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <variant>
#include <vector>

namespace stanli {
namespace {

using TcdfVecD = Eigen::VectorXd;
using TcdfCMapV = Eigen::Map<const TcdfVecD>;

template <int NArgs>
void tcdf_scaled_bwd(KernelCtx& ctx) {
  const double* s = ctx.scratch;
  const double w = ctx.out_adj;
  const bool ow = (ctx.unit_seed & kCtxAdjOverwrite) != 0;
  for (int k = 0; k < NArgs; ++k) {
    if (ctx.in_adj[k].data) {
      if (ow)
        Eigen::Map<Eigen::ArrayXd>(ctx.in_adj[k].data, ctx.in[k].len) =
            w * Eigen::Map<const Eigen::ArrayXd>(s, ctx.in[k].len);
      else
        Eigen::Map<Eigen::ArrayXd>(ctx.in_adj[k].data, ctx.in[k].len) +=
            w * Eigen::Map<const Eigen::ArrayXd>(s, ctx.in[k].len);
    }
    s += ctx.in[k].len;
  }
}

template <int NArgs>
int64_t tcdf_scratch(const KernelShape& shape) {
  int64_t t = 0;
  for (int k = 0; k < NArgs && k < shape.n_in; ++k) {
    t += shape.in_len[k];
  }
  return t;
}

// ---- the cdfs the recorder cannot take ---------------------------------
// von_mises_cdf writes `res *= 0.0` and compares `x_n == -pi` on the scalar
// type, and neg_binomial_2_lcdf forms `phi / (phi + mu)`. Neither builds its
// result through stan-math's partials propagator, so neither can be handed
// an rvar. See STANLI_TAIL_CDF_LIST in optable.hpp.
//
// The value comes from Stan Math's prim function, which also performs every
// check. The gradient comes from a reverse pass written in doubles. It
// replays the sweep of the tape that the kernel formerly built with every
// argument bound as var: the same statements in the same order, each adjoint
// accumulated from +0 in the order that the sweep visits it. The forward
// takes the gradient with a seed of 1 and stashes it for tail_density_bwd.
// A backward with a non-finite out_adj runs the pass again with that seed,
// so that 0 * inf gives the NaN that Stan Math gives.

// A length-1 slot reaches stan-math as a scalar; see tail_arg.
using TcdfArg = std::variant<double, TcdfCMapV>;
TcdfArg tcdf_arg(const KernelCtx& ctx, int k) {
  if (ctx.in[k].len == 1) return ctx.in[k].data[0];
  return TcdfCMapV(ctx.in[k].data, ctx.in[k].len);
}

// One adjoint per element of each of the first NReal inputs, allocated from
// the caller's ScratchArena.
template <int NReal>
struct TcdfAdj {
  std::array<double*, NReal> data{};
  std::array<int64_t, NReal> len{};
};

template <int NReal>
TcdfAdj<NReal> tcdf_zero_adj(const KernelCtx& ctx, ScratchArena* arena) {
  TcdfAdj<NReal> adj;
  for (int k = 0; k < NReal; ++k) {
    adj.len[k] = ctx.in[k].len;
    adj.data[k] = arena->alloc_zero<double>(static_cast<size_t>(adj.len[k]));
  }
  return adj;
}

// A scalar slot is one variable shared by every element.
inline double& tcdf_at(double* adj, int64_t len, int64_t i) {
  return adj[len == 1 ? 0 : i];
}
inline double tcdf_val(const KernelCtx& ctx, int k, int64_t i) {
  return ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i];
}

// Stashes the gradient with seed 1 in tail_density_fwd's layout.
template <int NReal, typename Reverse>
void tcdf_stash(KernelCtx& ctx, Reverse&& reverse) {
  if (values_only(ctx)) return;
  ScratchMark scratch(ctx_scratch(ctx));
  const TcdfAdj<NReal> adj = reverse(ctx, 1.0, scratch.arena());
  double* s = ctx.scratch;
  for (int k = 0; k < NReal; ++k) {
    if (adj.len[k] > 0) std::copy_n(adj.data[k], adj.len[k], s);
    s += adj.len[k];
  }
}

template <int NReal, typename Reverse>
void tcdf_bwd(KernelCtx& ctx, Reverse&& reverse) {
  if (std::isfinite(ctx.out_adj)) [[likely]] {
    tcdf_scaled_bwd<NReal>(ctx);
    return;
  }
  ScratchMark scratch(ctx_scratch(ctx));
  const TcdfAdj<NReal> adj = reverse(ctx, ctx.out_adj, scratch.arena());
  for (int k = 0; k < NReal; ++k)
    if (ctx.in_adj[k].data)
      for (int64_t i = 0; i < ctx.in[k].len; ++i)
        ctx.in_adj[k].data[i] += adj.data[k][i];
}

// ---- von_mises_{cdf,lcdf,lccdf} --------------------------------------------
// Transcribes stan/math/prim/prob/von_mises_cdf.hpp (and its lcdf, lccdf
// siblings) with x, mu and k all var. floor() of a var is a new constant,
// so the wrapping of x and mu into [-pi, pi] passes adjoints straight
// through, and a clamp to 0 or 1 cuts the gradient of what it replaces.
// Where Stan Math leaves the order of two operands to the compiler, this
// follows Clang, which evaluates them left to right.

// The series expansion for k < 49. Sweeps the loop's nodes backwards from
// the stored trajectory; k_adj is null when k is a double.
void vm_series_bwd(double x, double k, double out_adj, double& x_adj,
                   double* k_adj, ScratchArena* arena) {
  const double pi = stan::math::pi();
  const int p = static_cast<int>(28 + 0.5 * k - 100 / (k + 5) + 1);
  const double s = std::sin(x), c = std::cos(x);
  const double px = p * x;
  // Index t holds the values after iteration t; index 0 is the start.
  const size_t len = (size_t)std::max(p, 1);
  ScratchMark mark(arena);
  ScratchArena* a = mark.arena();
  double* sn = a->alloc<double>(len);
  double* cn = a->alloc<double>(len);
  double* R = a->alloc<double>(len);
  double* V = a->alloc<double>(len);
  double* q = a->alloc<double>(len);
  double* a1 = a->alloc<double>(len);
  double* a2 = a->alloc<double>(len);
  sn[0] = std::sin(px);
  cn[0] = std::cos(px);
  R[0] = 0.0;
  V[0] = 0.0;
  for (int n = 1; n < p; ++n) {
    const size_t t = (size_t)n;
    sn[t] = sn[t - 1] * c - cn[t - 1] * s;
    cn[t] = cn[t - 1] * c + sn[t - 1] * s;
    q[t] = 2.0 * (p - n) / k;
    a1[t] = q[t] + R[t - 1];
    R[t] = 1 / a1[t];
    a2[t] = sn[t] / (p - n) + V[t - 1];
    V[t] = R[t] * a2[t];
  }
  double* sn_adj = a->alloc_zero<double>(len);
  double* cn_adj = a->alloc_zero<double>(len);
  double* R_adj = a->alloc_zero<double>(len);
  double* V_adj = a->alloc_zero<double>(len);
  double s_adj = 0.0, c_adj = 0.0;
  // 0.5 + x / TWO_PI + V / pi
  const double h_adj = 0.0 + out_adj, vd_adj = 0.0 + out_adj;
  V_adj[len - 1] += vd_adj / pi;
  double xd_adj = 0.0;
  xd_adj += h_adj;
  x_adj += xd_adj / stan::math::TWO_PI;
  for (int n = p - 1; n >= 1; --n) {
    const size_t t = (size_t)n;
    // V = R * (sn / (p - n) + V)
    const double gV = V_adj[t];
    R_adj[t] += a2[t] * gV;
    double a2_adj = 0.0;
    a2_adj += R[t] * gV;
    if (p - n == 1) {
      sn_adj[t] += a2_adj;  // sn / 1 is sn itself
    } else {
      double e_adj = 0.0;
      e_adj += a2_adj;
      sn_adj[t] += e_adj / (p - n);
    }
    V_adj[t - 1] += a2_adj;
    // R = 1 / (2.0 * (p - n) / k + R)
    double a1_adj = 0.0;
    a1_adj -= R_adj[t] * 1 / (a1[t] * a1[t]);
    if (k_adj) {
      double q_adj = 0.0;
      q_adj += a1_adj;
      R_adj[t - 1] += a1_adj;
      *k_adj -= q_adj * (2.0 * (p - n)) / (k * k);
    } else {
      R_adj[t - 1] += a1_adj;
    }
    // cn = cn * c + sn * s
    double m3_adj = 0.0, m4_adj = 0.0;
    m3_adj += cn_adj[t];
    m4_adj += cn_adj[t];
    sn_adj[t - 1] += s * m4_adj;
    s_adj += sn[t - 1] * m4_adj;
    cn_adj[t - 1] += c * m3_adj;
    c_adj += cn[t - 1] * m3_adj;
    // sn = sn * c - cn * s
    double m1_adj = 0.0, m2_adj = 0.0;
    m1_adj += sn_adj[t];
    m2_adj -= sn_adj[t];
    cn_adj[t - 1] += s * m2_adj;
    s_adj += cn[t - 1] * m2_adj;
    sn_adj[t - 1] += c * m1_adj;
    c_adj += sn[t - 1] * m1_adj;
  }
  // sin(x), cos(x), sin(p * x), cos(p * x), each p * x its own node.
  double pxb_adj = 0.0;
  pxb_adj -= cn_adj[0] * std::sin(px);
  x_adj += pxb_adj * p;
  double pxa_adj = 0.0;
  pxa_adj += sn_adj[0] * std::cos(px);
  x_adj += pxa_adj * p;
  x_adj -= c_adj * std::sin(x);
  x_adj += s_adj * std::cos(x);
}

double vm_series(double x, double k) {
  return stan::math::internal::von_mises_cdf_series(x, k);
}

// normal_cdf(z, 0, 1) and its partial for z (stan/math/prim/prob/
// normal_cdf.hpp with one autodiff argument).
void vm_normal_cdf(double z, double& cdf, double& partial) {
  using stan::math::INV_SQRT_TWO;
  using stan::math::INV_SQRT_TWO_PI;
  using stan::math::SQRT_TWO;
  const double y_dbl = z, mu_dbl = 0, sigma_dbl = 1;
  const double scaled_diff = (y_dbl - mu_dbl) / (sigma_dbl * SQRT_TWO);
  double cdf_n;
  if (scaled_diff < -37.5 * INV_SQRT_TWO) {
    cdf_n = 0.0;
  } else if (scaled_diff < -5.0 * INV_SQRT_TWO) {
    cdf_n = 0.5 * std::erfc(-scaled_diff);
  } else if (scaled_diff > 8.25 * INV_SQRT_TWO) {
    cdf_n = 1;
  } else {
    cdf_n = 0.5 * (1.0 + std::erf(scaled_diff));
  }
  cdf = 1.0;
  cdf *= cdf_n;
  const double rep_deriv = (scaled_diff < -37.5 * INV_SQRT_TWO)
                               ? 0.0
                               : INV_SQRT_TWO_PI *
                                     std::exp(-scaled_diff * scaled_diff) /
                                     (cdf_n * sigma_dbl);
  partial = 0.0;
  partial += rep_deriv;
  partial *= cdf;
}

// The normal approximation for k >= 50; k_adj is null when k is a double.
void vm_normal_bwd(double x, double k, double out_adj, double& x_adj,
                   double* k_adj) {
  const double c0 = std::sqrt(2 / stan::math::pi());
  double b, E = 0.0, M = 0.0, I = 0.0;
  if (k_adj) {
    E = std::exp(k);
    M = c0 * E;
    I = stan::math::modified_bessel_first_kind(0, k);
    b = M / I;
  } else {
    b = c0 * std::exp(k) / stan::math::modified_bessel_first_kind(0, k);
  }
  const double xh = x / 2;
  const double sx = std::sin(xh);
  const double z = b * sx;
  double cdf, partial;
  vm_normal_cdf(z, cdf, partial);
  double z_adj = 0.0;
  z_adj += out_adj * partial;
  double b_adj = 0.0, sx_adj = 0.0;
  if (k_adj) {
    b_adj += sx * z_adj;
    sx_adj += b * z_adj;
  } else if (b == 1.0) {
    sx_adj += z_adj;  // 1.0 * v is v itself
  } else {
    sx_adj += z_adj * b;
  }
  double xh_adj = 0.0;
  xh_adj += sx_adj * std::cos(xh);
  x_adj += xh_adj / 2;
  if (!k_adj) return;
  // b = sqrt(2 / pi) * exp(k) / modified_bessel_first_kind(0, k)
  double M_adj = 0.0, I_adj = 0.0, E_adj = 0.0;
  M_adj += b_adj / I;
  I_adj -= b_adj * M / (I * I);
  *k_adj +=
      I_adj * (-0.0 * I / k + stan::math::modified_bessel_first_kind(-1, k));
  E_adj += M_adj * c0;
  *k_adj += E_adj * E;
}

double vm_normal(double x, double k) {
  return stan::math::internal::von_mises_cdf_normalapprox(x, k);
}

// von_mises_cdf_centered(x, k) with k var.
void vm_centered_bwd(double x, double k, double out_adj, double& x_adj,
                     double& k_adj, ScratchArena* arena) {
  if (k < 49) {
    const double f = vm_series(x, k);
    // A clamp returns a constant, so the series receives nothing.
    const double g = (f < 0 || f > 1) ? 0.0 : out_adj;
    vm_series_bwd(x, k, g, x_adj, &k_adj, arena);
  } else if (k < 50) {
    // (50.0 - k) * series(x, 49.0) + (k - 49.0) * normalapprox(x, 50.0)
    const double A = 50.0 - k, B = vm_series(x, 49.0);
    const double C = k - 49.0, D = vm_normal(x, 50.0);
    double AB_adj = 0.0, CD_adj = 0.0;
    AB_adj += out_adj;
    CD_adj += out_adj;
    double C_adj = 0.0, D_adj = 0.0, A_adj = 0.0, B_adj = 0.0;
    C_adj += D * CD_adj;
    D_adj += C * CD_adj;
    vm_normal_bwd(x, 50.0, D_adj, x_adj, nullptr);
    k_adj += C_adj;
    A_adj += B * AB_adj;
    B_adj += A * AB_adj;
    vm_series_bwd(x, 49.0, B_adj, x_adj, nullptr, arena);
    k_adj -= A_adj;
  } else {
    vm_normal_bwd(x, k, out_adj, x_adj, &k_adj);
  }
}

// One element away from the ends of [-pi, pi]: its cdf_n before the clamp
// to 0, and its pullback from the adjoint of that cdf_n.
struct VmElement {
  double x2 = 0.0, bound = 0.0, value = 0.0;
  bool below_cut = false, clamped = false;
};

VmElement vm_element(double x_n, double mu_n, double k_n) {
  using stan::math::TWO_PI;
  const double pi = stan::math::pi();
  VmElement e;
  double x2 = x_n - mu_n;
  x2 += pi;
  const double x_floor = std::floor(x2 / TWO_PI);
  const double x_modded = x2 - x_floor * TWO_PI;
  x2 = x_modded - pi;
  double mu2 = mu_n + pi;
  const double mu_floor = std::floor(mu2 / TWO_PI);
  const double mu_modded = mu2 - mu_floor * TWO_PI;
  mu2 = mu_modded - pi;
  double cut = 0.0, bound_val = 0.0;
  if (mu2 < 0) {
    cut = mu2 + pi;
    bound_val = -pi - mu2;
  }
  if (mu2 >= 0) {
    cut = mu2 - pi;
    bound_val = pi - mu2;
  }
  const double f_bound_val =
      stan::math::internal::von_mises_cdf_centered(bound_val, k_n);
  e.below_cut = x_n <= cut;
  if (e.below_cut)
    e.value =
        stan::math::internal::von_mises_cdf_centered(x2, k_n) - f_bound_val;
  else
    e.value =
        stan::math::internal::von_mises_cdf_centered(x2, k_n) + 1 - f_bound_val;
  e.clamped = e.value < 0.0;
  if (e.clamped) e.value = 0.0;
  e.x2 = x2;
  e.bound = bound_val;
  return e;
}

void vm_element_bwd(const VmElement& e, double k_n, double g, double& x_adj,
                    double& mu_adj, double& k_adj, ScratchArena* arena) {
  // cdf_n = centered(x2) [+ 1] - f_bound_val
  double C_adj = 0.0, F_adj = 0.0;
  if (e.below_cut) {
    C_adj += g;
    F_adj -= g;
  } else {
    double t_adj = 0.0;
    t_adj += g;
    F_adj -= g;
    C_adj += t_adj;
  }
  double x2_adj = 0.0, bound_adj = 0.0;
  vm_centered_bwd(e.x2, k_n, C_adj, x2_adj, k_adj, arena);
  vm_centered_bwd(e.bound, k_n, F_adj, bound_adj, k_adj, arena);
  // bound_val = +-pi - mu2, then mu2's wrapping back to mu_n.
  double mu2_adj = 0.0;
  mu2_adj -= bound_adj;
  mu_adj += mu2_adj;
  // x2 = x_n - mu_n, then its wrapping.
  x_adj += x2_adj;
  mu_adj -= x2_adj;
}

enum class VmKind { Cdf, Lcdf, Lccdf };

template <VmKind Kind>
TcdfAdj<3> vm_reverse(const KernelCtx& ctx, double seed, ScratchArena* arena) {
  const double pi = stan::math::pi();
  TcdfAdj<3> adj = tcdf_zero_adj<3>(ctx, arena);
  const int64_t lx = ctx.in[0].len, lm = ctx.in[1].len, lk = ctx.in[2].len;
  if (lx == 0 || lm == 0 || lk == 0) return adj;
  const int64_t N = std::max(lx, std::max(lm, lk));
  VmElement* el = arena->alloc<VmElement>(static_cast<size_t>(N));
  // The running product's values, for the cdf's multiply nodes.
  double* res_before = arena->alloc<double>(static_cast<size_t>(N));
  double res = 1.0;
  for (int64_t n = 0; n < N; ++n) {
    const double x_n = tcdf_val(ctx, 0, n);
    res_before[n] = res;
    if (x_n == -pi) {
      res = res * 0.0;
    } else if (x_n != pi) {
      el[n] = vm_element(x_n, tcdf_val(ctx, 1, n), tcdf_val(ctx, 2, n));
      res = res * el[n].value;
    }
  }
  double res_adj = seed;
  for (int64_t n = N - 1; n >= 0; --n) {
    const double x_n = tcdf_val(ctx, 0, n);
    const VmElement& e = el[n];
    double g = 0.0;
    if constexpr (Kind == VmKind::Cdf) {
      if (x_n == -pi) {
        double before = 0.0;
        before += res_adj * 0.0;
        res_adj = before;
        continue;
      }
      if (x_n == pi) continue;
      double before = 0.0, c_adj = 0.0;
      before += e.value * res_adj;
      c_adj += res_before[n] * res_adj;
      res_adj = before;
      g = e.clamped ? 0.0 : c_adj;
    } else {
      // res += NEGATIVE_INFTY or res += log[1m](cdf_n): the running sum
      // passes its adjoint on unchanged.
      double before = 0.0;
      before += res_adj;
      const double term_adj = before;
      res_adj = before;
      if (x_n == -pi || x_n == pi) continue;
      double c_adj = 0.0;
      if constexpr (Kind == VmKind::Lcdf)
        c_adj += term_adj / e.value;
      else
        c_adj += term_adj / (e.value - 1.0);
      g = e.clamped ? 0.0 : c_adj;
    }
    vm_element_bwd(e, tcdf_val(ctx, 2, n), g, tcdf_at(adj.data[0], adj.len[0], n),
                   tcdf_at(adj.data[1], adj.len[1], n),
                   tcdf_at(adj.data[2], adj.len[2], n), arena);
  }
  return adj;
}

#define STANLI_VM_KERNEL(fn, kind)                                           \
  void fn##_fwd(KernelCtx& ctx) {                                            \
    const TcdfArg a0 = tcdf_arg(ctx, 0), a1 = tcdf_arg(ctx, 1),              \
                  a2 = tcdf_arg(ctx, 2);                                     \
    ctx.out.data[0] = std::visit(                                            \
        [](const auto&... x) -> double { return stan::math::fn(x...); }, a0, \
        a1, a2);                                                             \
    tcdf_stash<3>(ctx, vm_reverse<kind>);                                    \
  }                                                                          \
  void fn##_bwd(KernelCtx& ctx) { tcdf_bwd<3>(ctx, vm_reverse<kind>); }
STANLI_VM_KERNEL(von_mises_cdf, VmKind::Cdf)
STANLI_VM_KERNEL(von_mises_lcdf, VmKind::Lcdf)
STANLI_VM_KERNEL(von_mises_lccdf, VmKind::Lccdf)
#undef STANLI_VM_KERNEL

// ---- neg_binomial_2_{lcdf,lccdf} --------------------------------------------
// in = {mu, phi}; the integer outcomes ride in idata as one whole group, the
// way the other integer-outcome cdfs read theirs; the lowering has already
// replicated a language-level scalar to the lane count.

// neg_binomial_2_lcdf (stan/math/prim/prob/neg_binomial_2_lcdf.hpp): the
// nodes phi / (phi + mu), then beta_lcdf(phi_mu, phi, n + 1) through the
// partials propagator, whose sweep reaches the alpha (phi) edge before the
// y (phi_mu) edge, and then the divisions in reverse.
TcdfAdj<2> nb2_lcdf_reverse(const KernelCtx& ctx, double seed,
                            ScratchArena* arena) {
  TcdfAdj<2> adj = tcdf_zero_adj<2>(ctx, arena);
  const int* n = ctx.idata;
  const int64_t size_n = ctx.n_idata, lm = ctx.in[0].len, lp = ctx.in[1].len;
  if (size_n == 0 || lm == 0 || lp == 0) return adj;
  for (int64_t i = 0; i < size_n; ++i)
    if (n[i] < 0) return adj;  // LOG_ZERO, a constant
  const int64_t size_phi_mu = std::max(lm, lp);
  double* phi_mu = arena->alloc<double>(static_cast<size_t>(size_phi_mu));
  for (int64_t i = 0; i < size_phi_mu; ++i) {
    const double phi = tcdf_val(ctx, 1, i), mu = tcdf_val(ctx, 0, i);
    const double scale = std::max(phi, mu);
    const double phi_s = phi / scale, mu_s = mu / scale;
    phi_mu[i] = phi_s / (phi_s + mu_s);
  }
  // beta_lcdf(y = phi_mu, alpha = phi, beta = n + 1)
  const auto y_val = [&](int64_t i) {
    return phi_mu[size_phi_mu == 1 ? 0 : i];
  };
  const auto beta_val = [&](int64_t i) { return n[size_n == 1 ? 0 : i] + 1.0; };
  const int64_t size_alpha = lp, size_beta = size_n;
  const int64_t size_alpha_beta = std::max(size_alpha, size_beta);
  const int64_t N = std::max(size_phi_mu, size_alpha_beta);
  double* digamma_alpha = nullptr;
  double* digamma_beta = nullptr;
  double* digamma_sum = nullptr;
  auto ensure_digammas = [&]() {
    if (digamma_alpha != nullptr) return;
    digamma_alpha = arena->alloc<double>(static_cast<size_t>(size_alpha));
    digamma_beta = arena->alloc<double>(static_cast<size_t>(size_beta));
    digamma_sum = arena->alloc<double>(static_cast<size_t>(size_alpha_beta));
    for (int64_t i = 0; i < size_alpha; ++i)
      digamma_alpha[i] = stan::math::digamma(tcdf_val(ctx, 1, i));
    for (int64_t i = 0; i < size_beta; ++i)
      digamma_beta[i] = stan::math::digamma(beta_val(i));
    for (int64_t i = 0; i < size_alpha_beta; ++i)
      digamma_sum[i] = stan::math::digamma(tcdf_val(ctx, 1, i) + beta_val(i));
  };
  const auto at = [](const double* v, int64_t len, int64_t i) {
    return v[len == 1 ? 0 : i];
  };
  double* partial_y = arena->alloc_zero<double>(static_cast<size_t>(size_phi_mu));
  double* partial_alpha =
      arena->alloc_zero<double>(static_cast<size_t>(size_alpha));
  for (int64_t i = 0; i < N; ++i) {
    const double y_dbl = y_val(i);
    const double alpha_dbl = tcdf_val(ctx, 1, i);
    const double beta_dbl = beta_val(i);
    const double Pn = stan::math::inc_beta(alpha_dbl, beta_dbl, y_dbl);
    double d_y = 0.0, d_a = 0.0, d_b = 0.0;
    if (Pn > 0.0 && dens::log_inc_beta_grad(alpha_dbl, beta_dbl, y_dbl, false,
                                            Pn, d_y, d_a, d_b)) {
      if (!std::isfinite(d_y)) {
        const double betafunc_dbl = stan::math::beta(alpha_dbl, beta_dbl);
        d_y = std::pow(1 - y_dbl, beta_dbl - 1) *
              std::pow(y_dbl, alpha_dbl - 1) * stan::math::inv(Pn) /
              betafunc_dbl;
      }
      tcdf_at(partial_y, size_phi_mu, i) += d_y;
      tcdf_at(partial_alpha, size_alpha, i) += d_a;
    } else {
      ensure_digammas();
      const double betafunc_dbl = stan::math::beta(alpha_dbl, beta_dbl);
      const double inv_Pn = stan::math::inv(Pn);
      tcdf_at(partial_y, size_phi_mu, i) += std::pow(1 - y_dbl, beta_dbl - 1) *
                                            std::pow(y_dbl, alpha_dbl - 1) *
                                            inv_Pn / betafunc_dbl;
      double g1 = 0;
      double g2 = 0;
      stan::math::grad_reg_inc_beta(g1, g2, alpha_dbl, beta_dbl, y_dbl,
                                    at(digamma_alpha, size_alpha, i),
                                    at(digamma_beta, size_beta, i),
                                    at(digamma_sum, size_alpha_beta, i),
                                    betafunc_dbl);
      tcdf_at(partial_alpha, size_alpha, i) += g1 * inv_Pn;
    }
  }
  double* mu_adj = adj.data[0];
  double* phi_adj = adj.data[1];
  for (int64_t i = 0; i < size_alpha; ++i)
    phi_adj[i] += seed * partial_alpha[i];
  double* phi_mu_adj =
      arena->alloc_zero<double>(static_cast<size_t>(size_phi_mu));
  for (int64_t i = 0; i < size_phi_mu; ++i)
    phi_mu_adj[i] += seed * partial_y[i];
  for (int64_t i = size_phi_mu - 1; i >= 0; --i) {
    const double phi = tcdf_val(ctx, 1, i), mu = tcdf_val(ctx, 0, i);
    const double g = phi_mu_adj[i];
    // Overflow/underflow-safe partial of phi / (phi + mu):
    //   d/dphi =  mu / (phi + mu)^2 =  (g / scale) * (mu_s / sum_s^2)
    //   d/dmu  = -phi / (phi + mu)^2 = -(g / scale) * (phi_s / sum_s^2)
    const double scale = std::max(phi, mu);
    const double phi_s = phi / scale, mu_s = mu / scale;
    const double sum_s = phi_s + mu_s;
    const double factor = (g / scale) / (sum_s * sum_s);
    tcdf_at(phi_adj, adj.len[1], i) += factor * mu_s;
    tcdf_at(mu_adj, adj.len[0], i) -= factor * phi_s;
  }
  return adj;
}

// neg_binomial_2_lccdf (stan/math/prim/prob/neg_binomial_2_lccdf.hpp): the
// nodes phi / mu, then neg_binomial_lccdf(n, phi, beta) through the
// partials propagator, whose sweep reaches the beta edge before the alpha
// (phi) edge, and then the divisions in reverse.
TcdfAdj<2> nb2_lccdf_reverse(const KernelCtx& ctx, double seed,
                             ScratchArena* arena) {
  TcdfAdj<2> adj = tcdf_zero_adj<2>(ctx, arena);
  const int* n = ctx.idata;
  const int64_t size_n = ctx.n_idata, lm = ctx.in[0].len, lp = ctx.in[1].len;
  if (size_n == 0 || lm == 0 || lp == 0) return adj;
  const int64_t size_beta = std::max(lm, lp);
  double* beta_vec = arena->alloc<double>(static_cast<size_t>(size_beta));
  for (int64_t i = 0; i < size_beta; ++i)
    beta_vec[i] = tcdf_val(ctx, 1, i) / tcdf_val(ctx, 0, i);
  // neg_binomial_lccdf(n, alpha = phi, beta = beta_vec)
  const int64_t size_alpha = lp;
  const int64_t size_n_alpha = std::max(size_n, size_alpha);
  const int64_t N = std::max(size_n_alpha, size_beta);
  const auto n_val = [&](int64_t i) -> double {
    return n[size_n == 1 ? 0 : i];
  };
  const auto at = [](const double* v, int64_t len, int64_t i) {
    return v[len == 1 ? 0 : i];
  };
  double* partial_alpha =
      arena->alloc_zero<double>(static_cast<size_t>(size_alpha));
  double* partial_beta =
      arena->alloc_zero<double>(static_cast<size_t>(size_beta));
  bool negative = false;
  for (int64_t i = 0; i < size_n; ++i) negative = negative || n_val(i) < 0;
  if (!negative) {
    double* digamma_n = nullptr;
    double* digamma_alpha = nullptr;
    double* digamma_sum = nullptr;
    auto ensure_digammas = [&]() {
      if (digamma_n != nullptr) return;
      digamma_n = arena->alloc<double>(static_cast<size_t>(size_n));
      digamma_alpha = arena->alloc<double>(static_cast<size_t>(size_alpha));
      digamma_sum = arena->alloc<double>(static_cast<size_t>(size_n_alpha));
      for (int64_t i = 0; i < size_n; ++i)
        digamma_n[i] = stan::math::digamma(n_val(i) + 1);
      for (int64_t i = 0; i < size_alpha; ++i)
        digamma_alpha[i] = stan::math::digamma(tcdf_val(ctx, 1, i));
      for (int64_t i = 0; i < size_n_alpha; ++i) {
        const double n_dbl = n_val(i);
        const double alpha_dbl = tcdf_val(ctx, 1, i);
        digamma_sum[i] = stan::math::digamma(n_dbl + alpha_dbl + 1);
      }
    };
    for (int64_t i = 0; i < N; ++i) {
      // INT_MAX returns -inf with the partials gathered so far.
      if (n_val(i) == std::numeric_limits<int>::max()) break;
      const double n_dbl = n_val(i);
      const double alpha_dbl = tcdf_val(ctx, 1, i);
      const double beta_dbl = at(beta_vec, size_beta, i);
      const double inv_beta_p1 = stan::math::inv(beta_dbl + 1);
      const double p_dbl = beta_dbl * inv_beta_p1;
      const double d_dbl = stan::math::square(inv_beta_p1);
      const double I = stan::math::inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
      const double Pi = 1.0 - I;
      double d_p = 0.0, d_a = 0.0, d_b = 0.0;
      if (Pi > 0.0 && dens::log_inc_beta_grad(alpha_dbl, n_dbl + 1.0, p_dbl,
                                              true, I, d_p, d_a, d_b)) {
        if (!std::isfinite(d_p)) {
          const double beta_func = stan::math::beta(n_dbl + 1, alpha_dbl);
          d_p = -std::pow(1 - p_dbl, n_dbl) * std::pow(p_dbl, alpha_dbl - 1) /
                (beta_func * Pi);
        }
        tcdf_at(partial_alpha, size_alpha, i) += d_a;
        tcdf_at(partial_beta, size_beta, i) += d_dbl * d_p;
      } else {
        ensure_digammas();
        const double beta_func = stan::math::beta(n_dbl + 1, alpha_dbl);
        double g1 = 0;
        double g2 = 0;
        stan::math::grad_reg_inc_beta(g1, g2, alpha_dbl, n_dbl + 1, p_dbl,
                                      at(digamma_alpha, size_alpha, i),
                                      at(digamma_n, size_n, i),
                                      at(digamma_sum, size_n_alpha, i),
                                      beta_func);
        tcdf_at(partial_alpha, size_alpha, i) -= g1 / Pi;
        tcdf_at(partial_beta, size_beta, i) -=
            d_dbl * std::pow(1 - p_dbl, n_dbl) *
            std::pow(p_dbl, alpha_dbl - 1) / (beta_func * Pi);
      }
    }
  }
  double* mu_adj = adj.data[0];
  double* phi_adj = adj.data[1];
  double* beta_adj = arena->alloc_zero<double>(static_cast<size_t>(size_beta));
  for (int64_t i = 0; i < size_beta; ++i)
    beta_adj[i] += seed * partial_beta[i];
  for (int64_t i = 0; i < size_alpha; ++i)
    phi_adj[i] += seed * partial_alpha[i];
  for (int64_t i = size_beta - 1; i >= 0; --i) {
    const double phi = tcdf_val(ctx, 1, i), mu = tcdf_val(ctx, 0, i);
    const double g = beta_adj[i];
    // phi / mu without squaring mu (avoids overflow/underflow at 1e+-155).
    const double g_over_mu = g / mu;
    tcdf_at(phi_adj, adj.len[1], i) += g_over_mu;
    tcdf_at(mu_adj, adj.len[0], i) -= g_over_mu * (phi / mu);
  }
  return adj;
}

// Single-pass forward + unit-seed gradient for neg_binomial_2_{lcdf,lccdf}
// when all inputs are valid positive finite numbers, outcomes are in
// [0, INT_MAX), and inc_beta stays strictly in (0, 1). Eliminates the second
// inc_beta call and heap allocations of the general reverse path.
template <bool Complement>
bool try_nb2_fast_fwd(KernelCtx& ctx) {
  const bool need_grad = !values_only(ctx);
  if (need_grad && ctx.scratch == nullptr) return false;
  const int* n = ctx.idata;
  const int64_t size_n = ctx.n_idata, lm = ctx.in[0].len, lp = ctx.in[1].len;
  if (size_n == 0 || lm == 0 || lp == 0) return false;
  const int64_t N = std::max(size_n, std::max(lm, lp));
  if ((size_n != 1 && size_n != N) || (lm != 1 && lm != N) ||
      (lp != 1 && lp != N))
    return false;
  for (int64_t i = 0; i < lm; ++i) {
    const double v = ctx.in[0].data[i];
    if (!(v > 0.0 && std::isfinite(v))) return false;
  }
  for (int64_t i = 0; i < lp; ++i) {
    const double v = ctx.in[1].data[i];
    if (!(v > 0.0 && std::isfinite(v))) return false;
  }
  for (int64_t i = 0; i < size_n; ++i) {
    if (n[i] < 0 || n[i] == std::numeric_limits<int>::max()) return false;
  }
  double* mu_adj = need_grad ? ctx.scratch : nullptr;
  double* phi_adj = need_grad ? ctx.scratch + lm : nullptr;
  if (need_grad) {
    std::fill_n(mu_adj, lm, 0.0);
    std::fill_n(phi_adj, lp, 0.0);
  }
  double log_p = 0.0;
  for (int64_t i = 0; i < N; ++i) {
    const double mu = ctx.in[0].data[lm == 1 ? 0 : i];
    const double phi = ctx.in[1].data[lp == 1 ? 0 : i];
    const double n_dbl = static_cast<double>(n[size_n == 1 ? 0 : i]);
    const double b_dbl = n_dbl + 1.0;
    double y_dbl = 0.0, scale = 0.0, phi_s = 0.0, mu_s = 0.0, sum_s = 0.0;
    double beta_dbl = 0.0, inv_beta_p1 = 0.0;
    if constexpr (Complement) {
      beta_dbl = phi / mu;
      inv_beta_p1 = 1.0 / (beta_dbl + 1.0);
      y_dbl = beta_dbl * inv_beta_p1;
    } else {
      scale = std::max(phi, mu);
      phi_s = phi / scale;
      mu_s = mu / scale;
      sum_s = phi_s + mu_s;
      y_dbl = phi_s / sum_s;
    }
    if (!(y_dbl > 0.0 && y_dbl < 1.0)) return false;
    const double I = stan::math::inc_beta(phi, b_dbl, y_dbl);
    const double P = Complement ? 1.0 - I : I;
    if (!(P > 0.0)) return false;
    if (need_grad) {
      double d_y = 0.0, d_a = 0.0, d_b = 0.0;
      if (!dens::log_inc_beta_grad(phi, b_dbl, y_dbl, Complement, I, d_y, d_a,
                                   d_b) ||
          !std::isfinite(d_y)) {
        return false;
      }
      if constexpr (Complement) {
        const double g_over_mu = (inv_beta_p1 * inv_beta_p1 * d_y) / mu;
        mu_adj[lm == 1 ? 0 : i] -= g_over_mu * beta_dbl;
        phi_adj[lp == 1 ? 0 : i] += d_a + g_over_mu;
      } else {
        const double factor = (d_y / scale) / (sum_s * sum_s);
        mu_adj[lm == 1 ? 0 : i] -= factor * phi_s;
        phi_adj[lp == 1 ? 0 : i] += d_a + factor * mu_s;
      }
    }
    log_p += std::log(P);
  }
  ctx.out.data[0] = log_p;
  return true;
}

#define STANLI_NB2_KERNEL(fn, reverse, comp)                                 \
  void fn##_fwd(KernelCtx& ctx) {                                            \
    if (try_nb2_fast_fwd<comp>(ctx)) return;                                 \
    Eigen::Map<const Eigen::VectorXi> y(                                     \
        ctx.idata, static_cast<Eigen::Index>(ctx.n_idata));                  \
    const TcdfArg a0 = tcdf_arg(ctx, 0), a1 = tcdf_arg(ctx, 1);              \
    ctx.out.data[0] = std::visit(                                            \
        [&](const auto&... x) -> double { return stan::math::fn(y, x...); }, \
        a0, a1);                                                             \
    tcdf_stash<2>(ctx, reverse);                                             \
  }                                                                          \
  void fn##_bwd(KernelCtx& ctx) { tcdf_bwd<2>(ctx, reverse); }
STANLI_NB2_KERNEL(neg_binomial_2_lcdf, nb2_lcdf_reverse, false)
STANLI_NB2_KERNEL(neg_binomial_2_lccdf, nb2_lccdf_reverse, true)
#undef STANLI_NB2_KERNEL

}  // namespace

void register_matrix_tail_cdf_kernels() {
#define STANLI_REGISTER_TAIL_CDF(code, fn, nreal) \
  register_kernel(code, Kernel{fn##_fwd, fn##_bwd, tcdf_scratch<nreal>});
  STANLI_TAIL_CDF_LIST(STANLI_REGISTER_TAIL_CDF)
  STANLI_TAIL_INT_CDF_LIST(STANLI_REGISTER_TAIL_CDF)
#undef STANLI_REGISTER_TAIL_CDF
}

}  // namespace stanli
