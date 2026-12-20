// GP covariance kernels (gp_*_cov) with pure-double forward and reverse
// passes. All pullbacks replay Stan Math's reverse sweeps (prim templates for
// general/cross/ARD/active-location paths, rev callbacks for square
// inactive-location exp_quad and periodic) in plain double arithmetic.
#include <stanli/block_math.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/err/check_positive_finite.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/gp_exp_quad_cov.hpp>
#include <stan/math/prim/fun/gp_exponential_cov.hpp>
#include <stan/math/prim/fun/gp_matern32_cov.hpp>
#include <stan/math/prim/fun/gp_matern52_cov.hpp>
#include <stan/math/prim/fun/gp_periodic_cov.hpp>
#include <stan/math/prim/fun/inv_square.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#ifdef STANLI_ACCELERATE
extern "C" void vvexp(double* y, const double* x, const int* n);
#endif

namespace stanli {
namespace {

constexpr size_t kGpVecExpMinPairs = 16;

inline void gp_vec_exp(const double* in, double* out, size_t n) {
  if (n == 0) return;
#ifdef STANLI_ACCELERATE
  if (n <= static_cast<size_t>(std::numeric_limits<int>::max())) {
    const int count = static_cast<int>(n);
    vvexp(out, in, &count);
  } else {
    size_t off = 0;
    while (off < n) {
      const int chunk = static_cast<int>(std::min<size_t>(
          n - off, static_cast<size_t>(std::numeric_limits<int>::max())));
      block_math::block_exp(in + off, out + off, chunk);
      off += static_cast<size_t>(chunk);
    }
  }
#else
  size_t off = 0;
  while (off < n) {
    const int chunk = static_cast<int>(std::min<size_t>(
        n - off, static_cast<size_t>(std::numeric_limits<int>::max())));
    block_math::block_exp(in + off, out + off, chunk);
    off += static_cast<size_t>(chunk);
  }
#endif
  // Preserve exact std::exp rounding in subnormal/underflow/overflow tails
  // (e.g. exp(-737) scaled by sigma^2 = 1e300).
  uint32_t tail = 0;
  for (size_t i = 0; i < n; ++i) tail |= !(in[i] >= -708.0 && in[i] <= 709.0);
  if (tail) [[unlikely]] {
    for (size_t i = 0; i < n; ++i)
      if (!(in[i] >= -708.0 && in[i] <= 709.0)) out[i] = std::exp(in[i]);
  }
}

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using MapM = Eigen::Map<MatD>;
using CMapM = Eigen::Map<const MatD>;
using CMapV = Eigen::Map<const VecD>;

// ---- gp_*_cov(x, alpha, rho[, period]) ------------------------------------
// in = {x (N*D), alpha, rho, then the period for kGpPeriodic};
// idata = {N, D}; out = N*N column-major. x as array[N] real is D == 1;
// array[N] vector[D] flattens array-major. The variant is a GpCovMode: the
// covariance function, whether rho holds one length scale per dimension
// (D values) instead of one, and whether the call is the cross form. An
// optional scalar input after the hyperparameters adds to each diagonal in
// increasing source order.
//
// The cross form gp_*_cov(x1, x2, alpha, rho[, period]) has
// in = {x1 (N1*D), x2 (N2*D), alpha, rho[, period]}, idata = {N1, D, N2} and
// out = N1*N2 column-major.
std::vector<VecD> gp_points(const KernelCtx& ctx, int input = 0) {
  const int64_t D = ctx.idata[1];
  const int64_t N = input == 0 ? ctx.idata[0] : ctx.idata[2];
  std::vector<VecD> pts;
  pts.reserve(static_cast<size_t>(N));
  const double* base = ctx.in[input].data;
  for (int64_t n = 0; n < N; ++n) {
    pts.emplace_back(D);
    auto& v = pts.back();
    const double* row = base + n * D;
    for (int64_t d = 0; d < D; ++d) v(d) = row[d];
  }
  return pts;
}

template <typename L, typename... P>
MatD gp_cov_call(GpCov family, double sigma, const L& length_scale,
                 const P&... pts) {
  switch (family) {
    case kGpMatern32:
      return stan::math::gp_matern32_cov(pts..., sigma, length_scale);
    case kGpMatern52:
      return stan::math::gp_matern52_cov(pts..., sigma, length_scale);
    case kGpExponential:
      return stan::math::gp_exponential_cov(pts..., sigma, length_scale);
    default:
      return stan::math::gp_exp_quad_cov(pts..., sigma, length_scale);
  }
}

std::vector<double> gp_length_scales(const Desc& rho) {
  return std::vector<double>(rho.data, rho.data + rho.len);
}

template <typename... P>
MatD gp_cross_call(GpCovMode mode, double sigma,
                   const std::vector<double>& length_scales, double period,
                   const P&... pts) {
  if (mode.family == kGpPeriodic)
    return stan::math::gp_periodic_cov(pts..., sigma, length_scales[0], period);
  if (mode.per_dimension)
    return gp_cov_call(mode.family, sigma, length_scales, pts...);
  return gp_cov_call(mode.family, sigma, length_scales[0], pts...);
}

void gp_cross_fwd(KernelCtx& ctx) {
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  const double period = mode.family == kGpPeriodic ? ctx.in[4].data[0] : 0.0;
  const MatD c =
      gp_cross_call(mode, ctx.in[2].data[0], gp_length_scales(ctx.in[3]),
                    period, gp_points(ctx, 0), gp_points(ctx, 1));
  MapM(ctx.out.data, c.rows(), c.cols()) = c;
}

template <typename F>
inline void for_gp_blocks(int64_t n, F&& fn) {
  constexpr int64_t block = 10;
  size_t p = 0;
  for (int64_t jb = 0; jb < n; jb += block) {
    const int64_t j_end = std::min(n, jb + block);
    for (int64_t ib = jb; ib < n; ib += block) {
      const int64_t i_end = std::min(n, ib + block);
      for (int64_t j = jb; j < j_end; ++j) {
        for (int64_t i = std::max(ib, j + 1); i < i_end; ++i, ++p) {
          fn(i, j, p);
        }
      }
    }
  }
}

template <typename F>
inline void for_gp_blocks_rev(int64_t n, bool include_diag, F&& fn) {
  constexpr int64_t block = 10;
  if (n <= 0) return;
  const int64_t last_b = ((n - 1) / block) * block;
  for (int64_t jb = last_b; jb >= 0; jb -= block) {
    const int64_t j_end = std::min(n, jb + block);
    for (int64_t ib = last_b; ib >= jb; ib -= block) {
      const int64_t i_end = std::min(n, ib + block);
      for (int64_t j = j_end - 1; j >= jb; --j) {
        const int64_t i_start =
            include_diag ? std::max(ib, j) : std::max(ib, j + 1);
        for (int64_t i = i_end - 1; i >= i_start; --i) {
          fn(i, j);
        }
      }
    }
  }
}

template <typename F>
inline void for_gp_cross_blocks_rev(int64_t n1, int64_t n2, F&& fn) {
  constexpr int64_t block = 10;
  if (n1 <= 0 || n2 <= 0) return;
  const int64_t ib_last = ((n1 - 1) / block) * block;
  const int64_t jb_last = ((n2 - 1) / block) * block;
  for (int64_t ib = ib_last; ib >= 0; ib -= block) {
    const int64_t i_end = std::min(n1, ib + block);
    for (int64_t jb = jb_last; jb >= 0; jb -= block) {
      const int64_t j_end = std::min(n2, jb + block);
      for (int64_t j = j_end - 1; j >= jb; --j) {
        for (int64_t i = i_end - 1; i >= ib; --i) {
          fn(i, j);
        }
      }
    }
  }
}

inline double gp_sq_dist(const double* a, const double* b, int64_t d) {
  return (CMapV(a, d) - CMapV(b, d)).squaredNorm();
}

// Stan Math's squared_distance_vv_vari / _vd_vari read vari* elements
// indirectly, so Eigen evaluates squaredNorm() as a sequential scalar loop
// rather than packet-vectorizing.
inline double gp_sq_dist_scalar(const double* a, const double* b, int64_t d) {
  double s = 0.0;
  for (int64_t k = 0; k < d; ++k) {
    const double diff = a[k] - b[k];
    s += diff * diff;
  }
  return s;
}

inline void gp_sq_dist_bwd(const double* a, const double* b, int64_t d,
                           double d2_adj, double* a_adj, double* b_adj) {
  if (!a_adj && !b_adj) return;
  const double two_adj = 2.0 * d2_adj;
  for (int64_t k = 0; k < d; ++k) {
    const double di = two_adj * (a[k] - b[k]);
    if (a_adj) a_adj[k] += di;
    if (b_adj) b_adj[k] -= di;
  }
}

inline void gp_scale_points(const double* x, int64_t n, int64_t d,
                            const double* l, std::vector<double>* out) {
  out->resize(static_cast<size_t>(n * d));
  for (int64_t i = 0; i < n; ++i)
    for (int64_t k = 0; k < d; ++k)
      (*out)[static_cast<size_t>(i * d + k)] = x[i * d + k] / l[k];
}

inline void gp_divide_columns_bwd(const double* x, int64_t n, int64_t d,
                                  const double* l, const double* x_new_adj,
                                  double* x_adj, double* l_adj) {
  if (!x_adj && !l_adj) return;
  for (int64_t i = n - 1; i >= 0; --i) {
    for (int64_t k = d - 1; k >= 0; --k) {
      const double g = x_new_adj[i * d + k];
      const double lk = l[k];
      if (x_adj) x_adj[i * d + k] += g / lk;
      if (l_adj) l_adj[k] -= g * x[i * d + k] / (lk * lk);
    }
  }
}

// Per-element backward for one GP covariance entry (excluding sigma_sq * e).
// Accumulates into the hyperparameter scalar adjoints and returns d2_adj for
// the pair's squared distance.
struct GpHyperState {
  GpCov family = kGpExpQuad;
  bool per_dimension = false;
  double rho = 1.0;
  double period = 1.0;
  double q = 0.0;  // exp_quad: -0.5/l^2 or -0.5; exp: -1/l; periodic: -2/l^2
  double a =
      0.0;  // matern32: sqrt(3)/l or sqrt(3); matern52: sqrt(5)/l or sqrt(5)
  double b = 0.0;         // matern52: 5/(3*l^2) or 5/3
  double pi_div_p = 0.0;  // periodic: pi/p
  double q_adj = 0.0;
  double a_adj = 0.0;
  double b_adj = 0.0;
  double pi_div_p_adj = 0.0;
  bool rho_active = false;
  bool period_active = false;

  void init(GpCov fam, bool ard, double l_val, double p_val, bool l_act,
            bool p_act) {
    family = fam;
    per_dimension = ard;
    rho = l_val;
    period = p_val;
    rho_active = l_act;
    period_active = p_act;
    q_adj = a_adj = b_adj = pi_div_p_adj = 0.0;
    switch (fam) {
      case kGpExpQuad:
        q = ard ? -0.5 : -0.5 / (l_val * l_val);
        break;
      case kGpExponential:
        q = ard ? -1.0 : -1.0 / l_val;
        break;
      case kGpMatern32:
        a = ard ? std::sqrt(3.0) : std::sqrt(3.0) / l_val;
        break;
      case kGpMatern52: {
        const double l2 = l_val * l_val;
        a = ard ? std::sqrt(5.0) : std::sqrt(5.0) / l_val;
        b = ard ? (5.0 / 3.0) : (5.0 / (3.0 * l2));
        break;
      }
      case kGpPeriodic:
        q = -2.0 * stan::math::inv_square(l_val);
        pi_div_p = stan::math::pi() / p_val;
        break;
    }
  }

  // Computes e (value factor without sigma_sq) and, if e_adj is non-zero or
  // non-finite, updates hyper adjoints and returns d2_adj. Sets *s_term_out
  // to the exact contribution to sigma_sq.adj() (handling left-associative
  // `(sigma_sq * poly) * exp(-r)` in matern32 and matern52).
  double eval_pair(double d2, bool need_d2_adj, double& s_term_out,
                   double k_adj, double sigma_sq, bool* aliased_sigma) {
    const double d = (family == kGpExpQuad) ? 0.0 : std::sqrt(d2);
    *aliased_sigma = false;
    switch (family) {
      case kGpExpQuad: {
        const double t = d2 * q;
        const double e = std::exp(t);
        s_term_out = e * k_adj;
        if (!need_d2_adj && !rho_active) {
          *aliased_sigma = (e == 1.0);
          return 0.0;
        }
        const double e_adj = 0.0 + sigma_sq * k_adj;
        const double t_adj = 0.0 + e_adj * e;
        if (rho_active && !per_dimension) q_adj += t_adj * d2;
        return need_d2_adj ? (0.0 + t_adj * q) : 0.0;
      }
      case kGpExponential: {
        const double t = per_dimension ? -d : (q * d);
        const double e = std::exp(t);
        s_term_out = e * k_adj;
        if (!need_d2_adj && !rho_active) return 0.0;
        const double e_adj = 0.0 + sigma_sq * k_adj;
        const double t_adj = 0.0 + e_adj * e;
        if (rho_active && !per_dimension) q_adj += t_adj * d;
        if (!need_d2_adj || d == 0.0) return 0.0;
        const double d_adj = per_dimension ? (0.0 - t_adj) : (0.0 + t_adj * q);
        return 0.0 + d_adj / (2.0 * d);
      }
      case kGpMatern32: {
        // Left-associative in Stan Math: (sigma_sq * (1 + r1)) * exp(-r2).
        const double r = a * d;
        const double poly = 1.0 + r;
        const double em = std::exp(-r);
        const double m1 = sigma_sq * poly;
        const double m1_adj = 0.0 + k_adj * em;
        const double em_adj = 0.0 + k_adj * m1;
        s_term_out = m1_adj * poly;
        if (!need_d2_adj && !rho_active) return 0.0;
        const double poly_adj = 0.0 + m1_adj * sigma_sq;
        const double r2_adj = 0.0 - (0.0 + em_adj * em);
        const double r1_adj = 0.0 + poly_adj;
        if (rho_active && !per_dimension) {
          a_adj += r2_adj * d;
          a_adj += r1_adj * d;
        }
        if (!need_d2_adj || d == 0.0) return 0.0;
        double d_adj = 0.0;
        d_adj += r2_adj * a;
        d_adj += r1_adj * a;
        return 0.0 + d_adj / (2.0 * d);
      }
      case kGpMatern52: {
        // Left-associative in Stan Math: (sigma_sq * (1 + r1 + b*d2)) *
        // exp(-r2).
        const double r = a * d;
        const double poly = (1.0 + r) + b * d2;
        const double em = std::exp(-r);
        const double m1 = sigma_sq * poly;
        const double m1_adj = 0.0 + k_adj * em;
        const double em_adj = 0.0 + k_adj * m1;
        s_term_out = m1_adj * poly;
        if (!need_d2_adj && !rho_active) return 0.0;
        const double poly_adj = 0.0 + m1_adj * sigma_sq;
        const double r2_adj = 0.0 - (0.0 + em_adj * em);
        const double r1_adj = 0.0 + poly_adj;
        if (rho_active && !per_dimension) {
          a_adj += r2_adj * d;
          b_adj += poly_adj * d2;
          a_adj += r1_adj * d;
        }
        if (!need_d2_adj) return 0.0;
        // dist = sqrt(sq_distance) accumulates both r1 and r2 into d_adj before
        // dividing by (2 * d) once.
        double d2_adj = 0.0;
        double d_adj = 0.0;
        d_adj += r2_adj * a;
        d2_adj += poly_adj * b;
        d_adj += r1_adj * a;
        if (d != 0.0) d2_adj += d_adj / (2.0 * d);
        return d2_adj;
      }
      default: {  // kGpPeriodic
        const double arg = pi_div_p * d;
        const double s = std::sin(arg);
        const double s2 = s * s;
        const double t = s2 * q;
        const double e = std::exp(t);
        s_term_out = e * k_adj;
        if (!need_d2_adj && !rho_active && !period_active) return 0.0;
        const double e_adj = 0.0 + sigma_sq * k_adj;
        const double t_adj = 0.0 + e_adj * e;
        if (rho_active) q_adj += t_adj * s2;
        if (!need_d2_adj && !period_active) return 0.0;
        const double s2_adj = 0.0 + t_adj * q;
        const double s_adj = 0.0 + s2_adj * 2.0 * s;
        const double arg_adj = 0.0 + s_adj * std::cos(arg);
        if (period_active) pi_div_p_adj += arg_adj * d;
        if (!need_d2_adj || d == 0.0) return 0.0;
        const double d_adj = 0.0 + arg_adj * pi_div_p;
        return 0.0 + d_adj / (2.0 * d);
      }
    }
  }

  void finish_scalar(double* rho_adj_out, double* period_adj_out) const {
    if (rho_active && !per_dimension && rho_adj_out) {
      double l_adj = 0.0;
      switch (family) {
        case kGpExpQuad: {
          const double l2 = rho * rho;
          const double l2_adj = 0.0 - q_adj * (-0.5) / (l2 * l2);
          l_adj = 0.0 + l2_adj * 2.0 * rho;
          break;
        }
        case kGpExponential:
          l_adj = 0.0 - q_adj * (-1.0) / (rho * rho);
          break;
        case kGpMatern32:
          l_adj = 0.0 - a_adj * std::sqrt(3.0) / (rho * rho);
          break;
        case kGpMatern52: {
          const double denom = 3.0 * (rho * rho);
          const double denom_adj = 0.0 - b_adj * 5.0 / (denom * denom);
          const double l2_adj = 0.0 + denom_adj * 3.0;
          l_adj = 0.0 + l2_adj * 2.0 * rho;
          l_adj -= a_adj * std::sqrt(5.0) / (rho * rho);
          break;
        }
        case kGpPeriodic: {
          const double inv_l2_adj = 0.0 + q_adj * (-2.0);
          l_adj = 0.0 - 2.0 * inv_l2_adj / (rho * rho * rho);
          break;
        }
      }
      *rho_adj_out += l_adj;
    }
    if (family == kGpPeriodic && period_active && period_adj_out) {
      const double p_adj =
          0.0 - pi_div_p_adj * stan::math::pi() / (period * period);
      *period_adj_out += p_adj;
    }
  }
};

void gp_cross_prim_bwd(KernelCtx& ctx) {
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  const int64_t N1 = ctx.idata[0], D = ctx.idata[1], N2 = ctx.idata[2];
  if (N1 == 0 || N2 == 0) return;

  const bool x1_active = ctx.in_adj[0].data != nullptr;
  const bool x2_active = ctx.in_adj[1].data != nullptr;
  const bool sigma_active = ctx.in_adj[2].data != nullptr;
  const bool rho_active = ctx.in_adj[3].data != nullptr;
  const bool period_active =
      mode.family == kGpPeriodic && ctx.in_adj[4].data != nullptr;
  if (!x1_active && !x2_active && !sigma_active && !rho_active &&
      !period_active)
    return;

  const double* x1_raw = ctx.in[0].data;
  const double* x2_raw = ctx.in[1].data;
  const double sigma = ctx.in[2].data[0];
  const double sigma_sq = sigma * sigma;
  const double* rho_ptr = ctx.in[3].data;
  const double period = mode.family == kGpPeriodic ? ctx.in[4].data[0] : 0.0;
  const double* adj = ctx.out_adj_vec.data;
  const double* out = ctx.out.data;

  const bool ard = mode.per_dimension;
  const bool need_x1_new = ard && (x1_active || rho_active);
  const bool need_x2_new = ard && (x2_active || rho_active);
  std::vector<double> x1_scaled, x2_scaled;
  if (ard) {
    gp_scale_points(x1_raw, N1, D, rho_ptr, &x1_scaled);
    gp_scale_points(x2_raw, N2, D, rho_ptr, &x2_scaled);
  }
  const double* x1 = ard ? x1_scaled.data() : x1_raw;
  const double* x2 = ard ? x2_scaled.data() : x2_raw;

  std::vector<double> x1_adj_buf, x2_adj_buf;
  if (ard ? need_x1_new : x1_active)
    x1_adj_buf.assign(static_cast<size_t>(N1 * D), 0.0);
  if (ard ? need_x2_new : x2_active)
    x2_adj_buf.assign(static_cast<size_t>(N2 * D), 0.0);
  double* x1_work = x1_adj_buf.empty() ? nullptr : x1_adj_buf.data();
  double* x2_work = x2_adj_buf.empty() ? nullptr : x2_adj_buf.data();
  const bool need_d2_adj = (x1_work != nullptr) || (x2_work != nullptr);

  GpHyperState hs;
  hs.init(mode.family, ard, ard ? 0.0 : rho_ptr[0], period, rho_active && !ard,
          period_active);
  // Note: for exp_quad with scalar l inactive and x1/x2 inactive, Stan Math
  // aliases S when e == 1.0, so those elements contribute during seed arrival
  // (column-major order) before the reverse sweep.
  const bool check_alias =
      mode.family == kGpExpQuad && !ard && !need_d2_adj && !rho_active;
  double s_adj = 0.0;
  if (check_alias && sigma_active) {
    for (int64_t k = 0; k < N1 * N2; ++k) {
      if (out[k] == sigma_sq) {
        const int64_t i = k % N1, j = k / N1;
        const double d2 = gp_sq_dist(x1 + i * D, x2 + j * D, D);
        if (std::exp(d2 * hs.q) == 1.0) s_adj += adj[k];
      }
    }
  }

  for_gp_cross_blocks_rev(N1, N2, [&](int64_t i, int64_t j) {
    const int64_t k = j * N1 + i;
    const double k_adj = 0.0 + adj[k];
    const double d2 = need_d2_adj ? gp_sq_dist_scalar(x1 + i * D, x2 + j * D, D)
                                  : gp_sq_dist(x1 + i * D, x2 + j * D, D);
    double s_term = 0.0;
    bool aliased = false;
    const double d2_adj =
        hs.eval_pair(d2, need_d2_adj, s_term, k_adj, sigma_sq, &aliased);
    if (sigma_active && !(check_alias && aliased)) s_adj += s_term;
    if (need_d2_adj)
      gp_sq_dist_bwd(x1 + i * D, x2 + j * D, D, d2_adj,
                     x1_work ? x1_work + i * D : nullptr,
                     x2_work ? x2_work + j * D : nullptr);
  });

  if (ard) {
    std::vector<double> rho_adj_buf(static_cast<size_t>(rho_active ? D : 0),
                                    0.0);
    double* r_adj = rho_active ? rho_adj_buf.data() : nullptr;
    if (x2_work)
      gp_divide_columns_bwd(x2_raw, N2, D, rho_ptr, x2_work,
                            x2_active ? ctx.in_adj[1].data : nullptr, r_adj);
    if (x1_work)
      gp_divide_columns_bwd(x1_raw, N1, D, rho_ptr, x1_work,
                            x1_active ? ctx.in_adj[0].data : nullptr, r_adj);
    if (rho_active)
      for (int64_t d = 0; d < D; ++d)
        ctx.in_adj[3].data[d] += rho_adj_buf[static_cast<size_t>(d)];
  } else {
    if (x1_active)
      for (int64_t k = 0; k < N1 * D; ++k)
        ctx.in_adj[0].data[k] += x1_adj_buf[static_cast<size_t>(k)];
    if (x2_active)
      for (int64_t k = 0; k < N2 * D; ++k)
        ctx.in_adj[1].data[k] += x2_adj_buf[static_cast<size_t>(k)];
    hs.finish_scalar(rho_active ? ctx.in_adj[3].data : nullptr,
                     period_active ? ctx.in_adj[4].data : nullptr);
  }
  if (sigma_active) ctx.in_adj[2].data[0] += s_adj * 2.0 * sigma;
}

struct GpCovState : KernelState {
  int64_t cached_n = -1;
  int64_t cached_d = -1;
  std::vector<double> cached_x;
  std::vector<double>
      d2;  // strict lower triangle in Stan Math 10x10 block order
  std::vector<double> dist;  // lazy sqrt(d2)
  std::vector<double> exp_arg;
  std::vector<double> exp_val;
  bool has_dist = false;

  void ensure_d2(const double* x, int64_t n, int64_t d, bool need_dist,
                 const char* fn_name) {
    const size_t x_len = static_cast<size_t>(n) * static_cast<size_t>(d);
    const bool same =
        cached_n == n && cached_d == d && cached_x.size() == x_len &&
        (x_len == 0 ||
         std::memcmp(cached_x.data(), x, x_len * sizeof(double)) == 0);
    if (!same) {
      for (size_t k = 0; k < x_len; ++k)
        stan::math::check_finite(fn_name, "x", x[k]);
      cached_n = n;
      cached_d = d;
      cached_x.assign(x, x + x_len);
      const size_t pairs =
          static_cast<size_t>(n) * static_cast<size_t>(n > 0 ? n - 1 : 0) / 2;
      d2.resize(pairs);
      for_gp_blocks(n, [&](int64_t i, int64_t j, size_t p) {
        d2[p] = gp_sq_dist(x + i * d, x + j * d, d);
      });
      has_dist = false;
    }
    if (need_dist && !has_dist) {
      dist.resize(d2.size());
      for (size_t p = 0; p < d2.size(); ++p) dist[p] = std::sqrt(d2[p]);
      has_dist = true;
    }
  }

  int64_t cross_n1 = -1, cross_n2 = -1, cross_d = -1;
  std::vector<double> cross_x1, cross_x2, cross_d2;

  void ensure_cross_d2(const double* x1, int64_t n1, const double* x2,
                       int64_t n2, int64_t d) {
    const size_t len1 = static_cast<size_t>(n1) * static_cast<size_t>(d);
    const size_t len2 = static_cast<size_t>(n2) * static_cast<size_t>(d);
    const auto same_x = [](const std::vector<double>& cached, const double* x,
                           size_t len) {
      return cached.size() == len &&
             (len == 0 ||
              std::memcmp(cached.data(), x, len * sizeof(double)) == 0);
    };
    if (cross_n1 == n1 && cross_n2 == n2 && cross_d == d &&
        same_x(cross_x1, x1, len1) && same_x(cross_x2, x2, len2))
      return;
    cross_n1 = n1;
    cross_n2 = n2;
    cross_d = d;
    cross_x1.assign(x1, x1 + len1);
    cross_x2.assign(x2, x2 + len2);
    cross_d2.resize(static_cast<size_t>(n1) * static_cast<size_t>(n2));
    for (int64_t j = 0; j < n2; ++j)
      for (int64_t i = 0; i < n1; ++i)
        cross_d2[static_cast<size_t>(j * n1 + i)] =
            gp_sq_dist(x1 + i * d, x2 + j * d, d);
  }
};

bool gp_cross_direct(GpCovMode mode) {
  return mode.cross && mode.family == kGpExpQuad && !mode.per_dimension;
}

void gp_cross_exp_quad_fwd(KernelCtx& ctx) {
  const int64_t N1 = ctx.idata[0], D = ctx.idata[1], N2 = ctx.idata[2];
  const double sigma = ctx.in[2].data[0], l = ctx.in[3].data[0];
  const double* x1 = ctx.in[0].data;
  const double* x2 = ctx.in[1].data;
  bool bad = !(sigma > 0) || !(l > 0);
  if (!bad && N1 > 0 && N2 > 0) {
    for (int64_t k = 0; k < N1 * D && !bad; ++k) bad = std::isnan(x1[k]);
    for (int64_t k = 0; k < N2 * D && !bad; ++k) bad = std::isnan(x2[k]);
  }
  if (bad) {
    gp_cross_fwd(ctx);
    return;
  }
  if (N1 == 0 || N2 == 0) return;
  GpCovState local_state;
  GpCovState& st =
      ctx.state ? *static_cast<GpCovState*>(ctx.state) : local_state;
  st.ensure_cross_d2(x1, N1, x2, N2, D);
  const double sigma_sq = sigma * sigma;
  const double neg_half_inv_l_sq = -0.5 / (l * l);
  const double* d2 = st.cross_d2.data();
  double* out = ctx.out.data;
  for (int64_t k = 0; k < N1 * N2; ++k)
    out[k] = sigma_sq * std::exp(d2[k] * neg_half_inv_l_sq);
}

void gp_cross_exp_quad_bwd(KernelCtx& ctx) {
  const bool sigma_active = ctx.in_adj[2].data, l_active = ctx.in_adj[3].data;
  if (!sigma_active && !l_active) return;
  const int64_t N1 = ctx.idata[0], D = ctx.idata[1], N2 = ctx.idata[2];
  if (N1 == 0 || N2 == 0) return;
  GpCovState local_state;
  GpCovState& st =
      ctx.state ? *static_cast<GpCovState*>(ctx.state) : local_state;
  st.ensure_cross_d2(ctx.in[0].data, N1, ctx.in[1].data, N2, D);
  const double sigma = ctx.in[2].data[0], l = ctx.in[3].data[0];
  const double S = sigma * sigma, L2 = l * l, q = -0.5 / L2;
  const double* d2 = st.cross_d2.data();
  const double* adj = ctx.out_adj_vec.data;
  double s_adj = 0.0, q_adj = 0.0;
  if (!l_active) {
    const double* out = ctx.out.data;
    for (int64_t k = 0; k < N1 * N2; ++k)
      if (out[k] == S && std::exp(d2[k] * q) == 1.0) s_adj += adj[k];
  }
  for_gp_cross_blocks_rev(N1, N2, [&](int64_t i, int64_t j) {
    const int64_t k = j * N1 + i;
    const double a = adj[k];
    const double e = std::exp(d2[k] * q);
    if (!l_active && e == 1.0) return;
    s_adj += e * a;
    q_adj += ((S * a) * e) * d2[k];
  });
  double l2_adj = 0.0;
  l2_adj -= q_adj * -0.5 / (L2 * L2);
  const double l_adj = l2_adj * 2.0 * l;
  const double sigma_adj = s_adj * 2.0 * sigma;
  if ((sigma_active && !std::isfinite(sigma_adj)) ||
      (l_active && !std::isfinite(l_adj))) {
    gp_cross_prim_bwd(ctx);
    return;
  }
  if (sigma_active) ctx.in_adj[2].data[0] += sigma_adj;
  if (l_active) ctx.in_adj[3].data[0] += l_adj;
}

KernelState* make_gp_cov_state(const KernelShape&) { return new GpCovState(); }

const char* gp_cov_fn_name(GpCov family) {
  switch (family) {
    case kGpMatern32:
      return "gp_matern32_cov";
    case kGpMatern52:
      return "gp_matern52_cov";
    case kGpExponential:
      return "gp_exponential_cov";
    default:
      return "gp_exp_quad_cov";
  }
}

void gp_cov_fwd(KernelCtx& ctx) {
  const int64_t N = ctx.idata[0], D = ctx.idata[1];
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  if (mode.cross) {
    if (gp_cross_direct(mode))
      gp_cross_exp_quad_fwd(ctx);
    else
      gp_cross_fwd(ctx);
    return;
  }
  const double sigma = ctx.in[1].data[0];
  const bool has_jitter = gp_cov_has_jitter(mode, ctx.n_in);
  const double jitter =
      has_jitter ? ctx.in[gp_cov_jitter_input(mode.family)].data[0] : 0.0;
  if (!mode.per_dimension && mode.family != kGpPeriodic &&
      (mode.family == kGpExpQuad || mode.family == kGpExponential ||
       mode.family == kGpMatern32 || mode.family == kGpMatern52)) {
    const double rho = ctx.in[2].data[0];
    const char* fn = gp_cov_fn_name(mode.family);
    stan::math::check_positive_finite(fn, "magnitude", sigma);
    stan::math::check_positive_finite(fn, "length scale", rho);
    if (N == 0) return;
    GpCovState local_state;
    GpCovState& st =
        ctx.state ? *static_cast<GpCovState*>(ctx.state) : local_state;
    const bool need_dist = mode.family != kGpExpQuad;
    st.ensure_d2(ctx.in[0].data, N, D, need_dist, fn);
    const double sigma_sq = sigma * sigma;
    const double diag_val = has_jitter ? sigma_sq + jitter : sigma_sq;
    double* out = ctx.out.data;
    for (int64_t j = 0; j < N; ++j) out[j * N + j] = diag_val;
    const size_t pairs = st.d2.size();
    if (mode.family == kGpExpQuad) {
      const double neg_half_inv_rho_sq = -0.5 / (rho * rho);
      if (pairs >= kGpVecExpMinPairs) {
        st.exp_arg.resize(pairs);
        st.exp_val.resize(pairs);
        double* __restrict arg = st.exp_arg.data();
        const double* __restrict d2 = st.d2.data();
        for (size_t p = 0; p < pairs; ++p) arg[p] = d2[p] * neg_half_inv_rho_sq;
        gp_vec_exp(arg, st.exp_val.data(), pairs);
        const double* __restrict ev = st.exp_val.data();
        for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
          const double v = sigma_sq * ev[p];
          out[j * N + i] = v;
          out[i * N + j] = v;
        });
      } else {
        for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
          const double v = sigma_sq * std::exp(st.d2[p] * neg_half_inv_rho_sq);
          out[j * N + i] = v;
          out[i * N + j] = v;
        });
      }
    } else if (mode.family == kGpExponential) {
      const double neg_inv_rho = -1.0 / rho;
      if (pairs >= kGpVecExpMinPairs) {
        st.exp_arg.resize(pairs);
        st.exp_val.resize(pairs);
        double* __restrict arg = st.exp_arg.data();
        const double* __restrict dist = st.dist.data();
        for (size_t p = 0; p < pairs; ++p) arg[p] = dist[p] * neg_inv_rho;
        gp_vec_exp(arg, st.exp_val.data(), pairs);
        const double* __restrict ev = st.exp_val.data();
        for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
          const double v = sigma_sq * ev[p];
          out[j * N + i] = v;
          out[i * N + j] = v;
        });
      } else {
        for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
          const double v = sigma_sq * std::exp(st.dist[p] * neg_inv_rho);
          out[j * N + i] = v;
          out[i * N + j] = v;
        });
      }
    } else if (mode.family == kGpMatern32) {
      const double scale = std::sqrt(3.0) / rho;
      if (pairs >= kGpVecExpMinPairs) {
        st.exp_arg.resize(pairs);
        st.exp_val.resize(pairs);
        double* __restrict arg = st.exp_arg.data();
        const double* __restrict dist = st.dist.data();
        for (size_t p = 0; p < pairs; ++p) arg[p] = -(scale * dist[p]);
        gp_vec_exp(arg, st.exp_val.data(), pairs);
        const double* __restrict ev = st.exp_val.data();
        for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
          const double r = -arg[p];
          const double v = sigma_sq * (1.0 + r) * ev[p];
          out[j * N + i] = v;
          out[i * N + j] = v;
        });
      } else {
        for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
          const double r = scale * st.dist[p];
          const double v = sigma_sq * (1.0 + r) * std::exp(-r);
          out[j * N + i] = v;
          out[i * N + j] = v;
        });
      }
    } else {
      const double scale = std::sqrt(5.0) / rho;
      constexpr double kThird = 1.0 / 3.0;
      if (pairs >= kGpVecExpMinPairs) {
        st.exp_arg.resize(pairs);
        st.exp_val.resize(pairs);
        double* __restrict arg = st.exp_arg.data();
        const double* __restrict dist = st.dist.data();
        for (size_t p = 0; p < pairs; ++p) arg[p] = -(scale * dist[p]);
        gp_vec_exp(arg, st.exp_val.data(), pairs);
        const double* __restrict ev = st.exp_val.data();
        for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
          const double r = -arg[p];
          const double v = sigma_sq * (1.0 + r + (r * r) * kThird) * ev[p];
          out[j * N + i] = v;
          out[i * N + j] = v;
        });
      } else {
        for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
          const double r = scale * st.dist[p];
          const double v =
              sigma_sq * (1.0 + r + (r * r) * kThird) * std::exp(-r);
          out[j * N + i] = v;
          out[i * N + j] = v;
        });
      }
    }
    return;
  }
  auto pts = gp_points(ctx);
  MatD c =
      mode.family == kGpPeriodic
          ? MatD(stan::math::gp_periodic_cov(pts, sigma, ctx.in[2].data[0],
                                             ctx.in[3].data[0]))
      : mode.per_dimension
          ? gp_cov_call(mode.family, sigma, gp_length_scales(ctx.in[2]), pts)
          : gp_cov_call(mode.family, sigma, ctx.in[2].data[0], pts);
  if (has_jitter) {
    for (int64_t i = 0; i < N; ++i) c(i, i) += jitter;
  }
  MapM(ctx.out.data, N, N) = c;
}

// Square GP pullback matching Stan Math's rev callbacks (inactive x, scalar
// exp_quad / periodic with both l and p active) and prim templates (all
// remaining cases: ARD, active x, matern32/52, exponential, fixed periodic).
void gp_cov_replay_bwd(KernelCtx& ctx) {
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  const int64_t N = ctx.idata[0], D = ctx.idata[1];
  if (N == 0) return;

  const bool periodic = mode.family == kGpPeriodic;
  const bool ard = mode.per_dimension;
  const bool has_jitter = gp_cov_has_jitter(mode, ctx.n_in);
  const int jitter_input = gp_cov_jitter_input(mode.family);

  const bool x_active = ctx.in_adj[0].data != nullptr;
  const bool sigma_active = ctx.in_adj[1].data != nullptr;
  const bool rho_active = ctx.in_adj[2].data != nullptr;
  const bool period_active = periodic && ctx.in_adj[3].data != nullptr;
  const bool jitter_active = has_jitter && ctx.in_adj[jitter_input].data;
  if (!x_active && !sigma_active && !rho_active && !period_active &&
      !jitter_active)
    return;

  const double* x_raw = ctx.in[0].data;
  const double sigma = ctx.in[1].data[0];
  const double sigma_sq = sigma * sigma;
  const double* rho_ptr = ctx.in[2].data;
  const double rho = ard ? 0.0 : rho_ptr[0];
  const double period = periodic ? ctx.in[3].data[0] : 0.0;
  const double* out = ctx.out.data;
  const double* adj = ctx.out_adj_vec.data;

  if (jitter_active) {
    double jitter_adj = 0.0;
    for (int64_t j = N - 1; j >= 0; --j) jitter_adj += adj[j * N + j];
    ctx.in_adj[jitter_input].data[0] += jitter_adj;
  }

  // Exact rev/fun/gp_periodic_cov.hpp callback: inactive x, both l & p active.
  if (!x_active && periodic && rho_active && period_active) {
    const double l_sq = rho * rho;
    const double neg_two_inv_l_sq = -2.0 / l_sq;
    const double pi_div_p = stan::math::pi() / period;
    const double two_pi_div_p = stan::math::TWO_PI / period;
    double adjl = 0.0, adjsigma = 0.0, adjp = 0.0;
    for_gp_blocks(N, [&](int64_t i, int64_t j, size_t) {
      const double dist =
          std::sqrt(gp_sq_dist(x_raw + i * D, x_raw + j * D, D));
      const double sin_d = std::sin(pi_div_p * dist);
      const double sin_d_sq = sin_d * sin_d;
      const double k_val = sigma_sq * std::exp(sin_d_sq * neg_two_inv_l_sq);
      const double k_adj = (0.0 + adj[j * N + i]) + adj[i * N + j];
      const double prod_add = k_val * k_adj;
      adjl += prod_add * sin_d_sq;
      adjsigma += prod_add;
      adjp += prod_add * std::sin(two_pi_div_p * dist) * dist;
    });
    if (sigma_active) {
      adjsigma += (sigma_sq * CMapM(adj, N, N).diagonal().array()).sum();
      ctx.in_adj[1].data[0] += adjsigma * 2.0 / sigma;
    }
    ctx.in_adj[2].data[0] += adjl * 4.0 / (l_sq * rho);
    ctx.in_adj[3].data[0] +=
        adjp * stan::math::TWO_PI / (l_sq * (period * period));
    return;
  }

  // Exact rev/fun/gp_exp_quad_cov.hpp callback: inactive x, scalar rho.
  if (!x_active && !ard && mode.family == kGpExpQuad) {
    double adjl = 0.0, adjsigma = 0.0;
    for_gp_blocks(N, [&](int64_t i, int64_t j, size_t) {
      const double d2 = (D == 1) ? (x_raw[i] - x_raw[j]) * (x_raw[i] - x_raw[j])
                                 : gp_sq_dist(x_raw + i * D, x_raw + j * D, D);
      const double k_val = out[j * N + i];
      const double k_adj = (0.0 + adj[j * N + i]) + adj[i * N + j];
      const double prod_add = k_val * k_adj;
      adjl += prod_add * d2;
      if (sigma_active) adjsigma += prod_add;
    });
    if (sigma_active) {
      for (int64_t j = 0; j < N; ++j)
        adjsigma += sigma_sq * (0.0 + adj[j * N + j]);
      ctx.in_adj[1].data[0] += adjsigma * 2.0 / sigma;
    }
    if (rho_active) ctx.in_adj[2].data[0] += adjl / (rho * rho * rho);
    return;
  }

  // General prim-template reverse sweep (covers active x, ARD, matern32/52,
  // exponential, and periodic with only one of l/p active).
  const bool need_x_new = ard && (x_active || rho_active);
  std::vector<double> x_scaled;
  if (ard) gp_scale_points(x_raw, N, D, rho_ptr, &x_scaled);
  const double* x = ard ? x_scaled.data() : x_raw;

  std::vector<double> x_adj_buf;
  if (ard ? need_x_new : x_active)
    x_adj_buf.assign(static_cast<size_t>(N * D), 0.0);
  double* x_work = x_adj_buf.empty() ? nullptr : x_adj_buf.data();
  const bool need_d2_adj = x_work != nullptr;

  GpHyperState hs;
  // In prim gp_matern32_cov ARD, the inner loop includes the diagonal i == j.
  const bool include_diag = (mode.family == kGpMatern32 && ard);
  // In the inactive-x oracle, sigma/rho (and period) are always bound as var
  // for non-periodic families; for periodic with inactive x, inactive l or p
  // stays double.
  hs.init(mode.family, ard, rho, period, rho_active && !ard, period_active);

  double s_adj = 0.0;
  // When periodic has inactive x, l, and p, Stan Math's var * double returns
  // sigma_sq itself whenever e == 1.0, so those off-diagonal entries receive
  // their seeds in column-major order before the reverse sweep (alongside any
  // non-jittered diagonal entries, which also alias sigma_sq directly).
  const bool check_alias =
      periodic && !x_active && !rho_active && !period_active;
  if (!include_diag && sigma_active) {
    if (check_alias && has_jitter) {
      for (int64_t c = 0; c < N; ++c)
        for (int64_t r = 0; r < N; ++r)
          if (r != c && out[c * N + r] == sigma_sq) {
            const double d2 = gp_sq_dist(x + r * D, x + c * D, D);
            const double sd = std::sin(hs.pi_div_p * std::sqrt(d2));
            if (std::exp((sd * sd) * hs.q) == 1.0) s_adj += adj[c * N + r];
          }
      for (int64_t j = N - 1; j >= 0; --j) s_adj += adj[j * N + j];
    } else if (!has_jitter) {
      // Diagonal entries alias sigma_sq directly, so their adjoints arrive
      // before the off-diagonal reverse sweep runs, in column-major order.
      for (int64_t j = 0; j < N; ++j) s_adj += adj[j * N + j];
    } else {
      // With jitter, covariance(j, j) += jitter creates nodes after the
      // off-diagonal loop, so their reverse sweep runs first (j = N-1..0).
      for (int64_t j = N - 1; j >= 0; --j) s_adj += adj[j * N + j];
    }
  }
  for_gp_blocks_rev(N, include_diag, [&](int64_t i, int64_t j) {
    const double k_adj = (i == j) ? (0.0 + adj[j * N + i])
                                  : ((0.0 + adj[j * N + i]) + adj[i * N + j]);
    const double d2 = need_d2_adj ? gp_sq_dist_scalar(x + i * D, x + j * D, D)
                                  : gp_sq_dist(x + i * D, x + j * D, D);
    double s_term = 0.0;
    bool aliased = false;
    const double d2_adj =
        hs.eval_pair(d2, need_d2_adj, s_term, k_adj, sigma_sq, &aliased);
    if (check_alias && has_jitter && out[j * N + i] == sigma_sq) {
      const double sd = std::sin(hs.pi_div_p * std::sqrt(d2));
      aliased = (std::exp((sd * sd) * hs.q) == 1.0);
    }
    if (sigma_active && !(check_alias && has_jitter && aliased))
      s_adj += s_term;
    if (need_d2_adj)
      gp_sq_dist_bwd(x + i * D, x + j * D, D, d2_adj, x_work + i * D,
                     x_work + j * D);
  });

  if (ard) {
    std::vector<double> rho_adj_buf(static_cast<size_t>(rho_active ? D : 0),
                                    0.0);
    double* r_adj = rho_active ? rho_adj_buf.data() : nullptr;
    if (x_work)
      gp_divide_columns_bwd(x_raw, N, D, rho_ptr, x_work,
                            x_active ? ctx.in_adj[0].data : nullptr, r_adj);
    if (rho_active)
      for (int64_t d = 0; d < D; ++d)
        ctx.in_adj[2].data[d] += rho_adj_buf[static_cast<size_t>(d)];
  } else {
    if (x_active)
      for (int64_t k = 0; k < N * D; ++k)
        ctx.in_adj[0].data[k] += x_adj_buf[static_cast<size_t>(k)];
    hs.finish_scalar(rho_active ? ctx.in_adj[2].data : nullptr,
                     period_active ? ctx.in_adj[3].data : nullptr);
  }
  if (sigma_active) ctx.in_adj[1].data[0] += s_adj * 2.0 * sigma;
}

// Analytic fixed-location pullbacks for exp_quad, exponential, matern32, and
// matern52 (with optional fused diagonal jitter), reusing cached pairwise
// squared distances / distances from GpCovState.
void gp_cov_bwd(KernelCtx& ctx) {
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  if (mode.cross) {
    if (gp_cross_direct(mode) && !ctx.in_adj[0].data && !ctx.in_adj[1].data)
      gp_cross_exp_quad_bwd(ctx);
    else
      gp_cross_prim_bwd(ctx);
    return;
  }
  const bool has_jitter = gp_cov_has_jitter(mode, ctx.n_in);
  const int jitter_input = gp_cov_jitter_input(mode.family);
  const double sigma = ctx.in[1].data[0];
  if (mode.per_dimension || mode.family == kGpPeriodic || ctx.in_adj[0].data ||
      !std::isnormal(sigma * sigma)) {
    gp_cov_replay_bwd(ctx);
    return;
  }
  const double rho = ctx.in[2].data[0];
  if (!std::isnormal(rho * rho * rho)) {
    gp_cov_replay_bwd(ctx);
    return;
  }
  const int64_t n = ctx.idata[0], d = ctx.idata[1];
  if (n == 0) return;
  GpCovState local_state;
  GpCovState& st =
      ctx.state ? *static_cast<GpCovState*>(ctx.state) : local_state;
  const bool need_dist = mode.family != kGpExpQuad;
  st.ensure_d2(ctx.in[0].data, n, d, need_dist, gp_cov_fn_name(mode.family));

  const double* out = ctx.out.data;
  const double* adj = ctx.out_adj_vec.data;
  double covariance_sum = 0.0;
  double rho_accum = 0.0;
  if (mode.family == kGpExpQuad) {
    for_gp_blocks(n, [&](int64_t i, int64_t j, size_t p) {
      const double seed = adj[i * n + j] + adj[j * n + i];
      const double weighted = out[j * n + i] * seed;
      rho_accum += weighted * st.d2[p];
      covariance_sum += weighted;
    });
    rho_accum /= (rho * rho * rho);
  } else if (mode.family == kGpExponential) {
    for_gp_blocks(n, [&](int64_t i, int64_t j, size_t p) {
      const double seed = adj[i * n + j] + adj[j * n + i];
      const double weighted = out[j * n + i] * seed;
      rho_accum += weighted * st.dist[p];
      covariance_sum += weighted;
    });
    rho_accum /= (rho * rho);
  } else if (mode.family == kGpMatern32) {
    const double scale = std::sqrt(3.0) / rho;
    for_gp_blocks(n, [&](int64_t i, int64_t j, size_t p) {
      const double seed = adj[i * n + j] + adj[j * n + i];
      const double k_ij = out[j * n + i];
      const double weighted = k_ij * seed;
      covariance_sum += weighted;
      const double r = scale * st.dist[p];
      if (r > 0.0 && k_ij > 0.0) rho_accum += weighted * (r * r / (1.0 + r));
    });
    rho_accum /= rho;
  } else {
    const double scale = std::sqrt(5.0) / rho;
    for_gp_blocks(n, [&](int64_t i, int64_t j, size_t p) {
      const double seed = adj[i * n + j] + adj[j * n + i];
      const double k_ij = out[j * n + i];
      const double weighted = k_ij * seed;
      covariance_sum += weighted;
      const double r = scale * st.dist[p];
      if (r > 0.0 && k_ij > 0.0) {
        const double r2 = r * r;
        rho_accum += weighted * (r2 * (1.0 + r) / (3.0 + 3.0 * r + r2));
      }
    });
    rho_accum /= rho;
  }
  const double sigma_sq = sigma * sigma;
  double diag_cov_sum = 0.0;
  double diag_adj_sum = 0.0;
  for (int64_t j = 0; j < n; ++j) {
    const double a_jj = adj[j * n + j];
    diag_cov_sum += sigma_sq * a_jj;
    if (has_jitter) diag_adj_sum += a_jj;
  }
  covariance_sum += diag_cov_sum;
  const double sigma_adj = covariance_sum * 2.0 / sigma;
  if (!std::isfinite(sigma_adj) || !std::isfinite(rho_accum) ||
      (has_jitter && !std::isfinite(diag_adj_sum))) {
    gp_cov_replay_bwd(ctx);
    return;
  }
  if (ctx.in_adj[1].data) ctx.in_adj[1].data[0] += sigma_adj;
  if (ctx.in_adj[2].data) ctx.in_adj[2].data[0] += rho_accum;
  if (has_jitter && ctx.in_adj[jitter_input].data)
    ctx.in_adj[jitter_input].data[0] += diag_adj_sum;
}

}  // namespace

void register_matrix_gp_kernels() {
  register_kernel(OP_GP_COV,
                  Kernel{gp_cov_fwd, gp_cov_bwd, nullptr, make_gp_cov_state});
}

}  // namespace stanli
