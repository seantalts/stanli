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
// Single-pass forward-mode evaluation of stan/math/prim/prob/von_mises_cdf.hpp
// (and its lcdf, lccdf siblings) with zero heap/arena trajectory arrays and no
// reverse-tape replay. Wrapping x and mu into [-pi, pi] shifts by a constant
// multiple of 2*pi, so derivatives pass straight through; clamps to 0 or 1
// zero the derivatives.

struct VmDual {
  double v = 0.0;
  double dx = 0.0;
  double dk = 0.0;
};

// Series expansion for k < 49, matching von_mises_cdf_series in one pass.
// Disable FP contraction so the rotation recurrence does not drift by 1 ULP
// in the deep lcdf/lccdf tail (where 1 / cdf amplifies O(eps) cancellation).
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
VmDual vm_series_dual(double x, double k) {
  const double pi = stan::math::pi();
  const int p = static_cast<int>(28 + 0.5 * k - 100 / (k + 5) + 1);
  const double s = std::sin(x), c = std::cos(x);
  const double ds = c, dc = -s;
  const double px = p * x;
  double sn = std::sin(px), dsn_x = std::cos(px) * p, dsn_k = 0.0;
  double cn = std::cos(px), dcn_x = -std::sin(px) * p, dcn_k = 0.0;
  double R = 0.0, dR_x = 0.0, dR_k = 0.0;
  double V = 0.0, dV_x = 0.0, dV_k = 0.0;
  for (int n = 1; n < p; ++n) {
    const double pm = p - n;
    const double sn_next = sn * c - cn * s;
    const double dsn_nx = dsn_x * c + sn * dc - (dcn_x * s + cn * ds);
    const double dsn_nk = dsn_k * c - dcn_k * s;
    const double cn_next = cn * c + sn * s;
    const double dcn_nx = dcn_x * c + cn * dc + (dsn_x * s + sn * ds);
    const double dcn_nk = dcn_k * c + dsn_k * s;
    sn = sn_next;
    dsn_x = dsn_nx;
    dsn_k = dsn_nk;
    cn = cn_next;
    dcn_x = dcn_nx;
    dcn_k = dcn_nk;
    // Use Stan Math's exact R_new for normal k so the primal CDF matches
    // forward evaluation bit-for-bit in deep log tails (where 1-ULP drift can
    // round cdf ~ 1e-17 to 0); rewrite as k / (2*pm + k*R) for tiny k and for
    // dR/dk so 1 / (k * k) never overflows (e.g. k = 1e-154).
    const double inv_D = 1.0 / (2.0 * pm + k * R);
    const double R_new = k >= 1e-100 ? 1.0 / (2.0 * pm / k + R) : k * inv_D;
    dR_x = -(R_new * (R_new * dR_x));
    dR_k = inv_D * (2.0 * pm * inv_D) - R_new * (R_new * dR_k);
    R = R_new;
    const double a2 = sn / pm + V;
    const double da2_x = dsn_x / pm + dV_x;
    const double da2_k = dsn_k / pm + dV_k;
    dV_x = dR_x * a2 + R * da2_x;
    dV_k = dR_k * a2 + R * da2_k;
    V = R * a2;
  }
  return {0.5 + x / stan::math::TWO_PI + V / pi,
          1.0 / stan::math::TWO_PI + dV_x / pi, dV_k / pi};
}
#if defined(__clang__)
#pragma clang fp contract(on)
#endif

// Normal approximation for k >= 50.
VmDual vm_normal_dual(double x, double k) {
  using stan::math::INV_SQRT_TWO;
  using stan::math::INV_SQRT_TWO_PI;
  const double c0 = std::sqrt(2.0 / stan::math::pi());
  const double E = std::exp(k);
  const double I0 = stan::math::modified_bessel_first_kind(0, k);
  const double I1 = stan::math::modified_bessel_first_kind(1, k);
  const double b = (c0 * E) / I0;
  // db/dk = b * (1 - I1(k) / I0(k)) without forming b * I1 before dividing.
  const double db_dk = b - b * (I1 / I0);
  const double xh = 0.5 * x;
  const double sx = std::sin(xh);
  const double scaled_diff = (b * sx) * INV_SQRT_TWO;
  double cdf;
  if (scaled_diff < -37.5 * INV_SQRT_TWO)
    cdf = 0.0;
  else if (scaled_diff < -5.0 * INV_SQRT_TWO)
    cdf = 0.5 * std::erfc(-scaled_diff);
  else if (scaled_diff > 8.25 * INV_SQRT_TWO)
    cdf = 1.0;
  else
    cdf = 0.5 * (1.0 + std::erf(scaled_diff));
  const double dz =
      (scaled_diff < -37.5 * INV_SQRT_TWO)
          ? 0.0
          : INV_SQRT_TWO_PI * std::exp(-scaled_diff * scaled_diff);
  return {cdf, dz * b * 0.5 * std::cos(xh), dz * db_dk * sx};
}

VmDual vm_centered_dual(double x, double k) {
  if (k < 49.0) {
    const VmDual d = vm_series_dual(x, k);
    if (d.v < 0.0) return {0.0, 0.0, 0.0};
    if (d.v > 1.0) return {1.0, 0.0, 0.0};
    return d;
  }
  if (k < 50.0) {
    // Match Stan Math's von_mises_cdf_centered: in [49, 50), blend the
    // unclamped series at k = 49 with the normal approximation at k = 50.
    const VmDual s = vm_series_dual(x, 49.0);
    const VmDual n = vm_normal_dual(x, 50.0);
    const double w1 = 50.0 - k, w2 = k - 49.0;
    return {w1 * s.v + w2 * n.v, w1 * s.dx + w2 * n.dx, n.v - s.v};
  }
  return vm_normal_dual(x, k);
}

struct VmElementGrad {
  double value = 0.0;
  double dx = 0.0;
  double dmu = 0.0;
  double dk = 0.0;
};

VmElementGrad vm_element_dual(double x_n, double mu_n, double k_n) {
  using stan::math::TWO_PI;
  const double pi = stan::math::pi();
  double x2 = (x_n - mu_n) + pi;
  x2 = (x2 - std::floor(x2 / TWO_PI) * TWO_PI) - pi;
  double mu2 = mu_n + pi;
  mu2 = (mu2 - std::floor(mu2 / TWO_PI) * TWO_PI) - pi;
  const double cut = mu2 < 0.0 ? mu2 + pi : mu2 - pi;
  const double bound = mu2 < 0.0 ? -pi - mu2 : pi - mu2;
  const VmDual C = vm_centered_dual(x2, k_n);
  const VmDual F = vm_centered_dual(bound, k_n);
  const double v = (x_n <= cut ? C.v : C.v + 1.0) - F.v;
  if (v < 0.0) return {0.0, 0.0, 0.0, 0.0};
  return {v, C.dx, -C.dx + F.dx, C.dk - F.dk};
}

enum class VmKind { Cdf, Lcdf, Lccdf };

template <VmKind Kind>
TcdfAdj<3> vm_reverse(const KernelCtx& ctx, double seed, ScratchArena* arena) {
  const double pi = stan::math::pi();
  TcdfAdj<3> adj = tcdf_zero_adj<3>(ctx, arena);
  const int64_t lx = ctx.in[0].len, lm = ctx.in[1].len, lk = ctx.in[2].len;
  if (lx == 0 || lm == 0 || lk == 0) return adj;
  const int64_t N = std::max(lx, std::max(lm, lk));
  if (!std::isfinite(seed)) {
    // Match Stan Math's seeded var tape, where dead/zero terms inside
    // von_mises_cdf_centered turn 0 * inf into NaN for non-boundary lanes.
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    for (int64_t n = 0; n < N; ++n) {
      const double x_n = tcdf_val(ctx, 0, n);
      if (x_n == -pi || x_n == pi) continue;
      tcdf_at(adj.data[0], adj.len[0], n) = qnan;
      tcdf_at(adj.data[1], adj.len[1], n) = qnan;
      tcdf_at(adj.data[2], adj.len[2], n) = qnan;
    }
    return adj;
  }
  if constexpr (Kind == VmKind::Cdf) {
    VmElementGrad* el = arena->alloc<VmElementGrad>(static_cast<size_t>(N));
    double* prefix = arena->alloc<double>(static_cast<size_t>(N));
    double prod = 1.0;
    for (int64_t n = 0; n < N; ++n) {
      prefix[n] = prod;
      const double x_n = tcdf_val(ctx, 0, n);
      if (x_n == -pi) {
        el[n] = {0.0, 0.0, 0.0, 0.0};
        prod = 0.0;
      } else if (x_n == pi) {
        el[n] = {1.0, 0.0, 0.0, 0.0};
      } else {
        el[n] = vm_element_dual(x_n, tcdf_val(ctx, 1, n), tcdf_val(ctx, 2, n));
        prod *= el[n].value;
      }
    }
    double suffix = 1.0;
    for (int64_t n = N - 1; n >= 0; --n) {
      const double x_n = tcdf_val(ctx, 0, n);
      if (x_n != -pi && x_n != pi) {
        const double g = seed * prefix[n] * suffix;
        tcdf_at(adj.data[0], adj.len[0], n) += g * el[n].dx;
        tcdf_at(adj.data[1], adj.len[1], n) += g * el[n].dmu;
        tcdf_at(adj.data[2], adj.len[2], n) += g * el[n].dk;
      }
      suffix *= el[n].value;
    }
  } else {
    for (int64_t n = 0; n < N; ++n) {
      const double x_n = tcdf_val(ctx, 0, n);
      if (x_n == -pi || x_n == pi) continue;
      const VmElementGrad e =
          vm_element_dual(x_n, tcdf_val(ctx, 1, n), tcdf_val(ctx, 2, n));
      if (e.dx == 0.0 && e.dmu == 0.0 && e.dk == 0.0) continue;
      const double g =
          Kind == VmKind::Lcdf ? seed / e.value : seed / (e.value - 1.0);
      tcdf_at(adj.data[0], adj.len[0], n) += g * e.dx;
      tcdf_at(adj.data[1], adj.len[1], n) += g * e.dmu;
      tcdf_at(adj.data[2], adj.len[2], n) += g * e.dk;
    }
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
  double* partial_y =
      arena->alloc_zero<double>(static_cast<size_t>(size_phi_mu));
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
      stan::math::grad_reg_inc_beta(
          g1, g2, alpha_dbl, beta_dbl, y_dbl, at(digamma_alpha, size_alpha, i),
          at(digamma_beta, size_beta, i), at(digamma_sum, size_alpha_beta, i),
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
        stan::math::grad_reg_inc_beta(
            g1, g2, alpha_dbl, n_dbl + 1, p_dbl,
            at(digamma_alpha, size_alpha, i), at(digamma_n, size_n, i),
            at(digamma_sum, size_n_alpha, i), beta_func);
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
  for (int64_t i = 0; i < size_beta; ++i) beta_adj[i] += seed * partial_beta[i];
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
