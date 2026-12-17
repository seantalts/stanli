// GP covariance kernels (gp_*_cov), split from matrix_fns.cpp; see
// matrix_fns_impl.hpp.
#include "matrix_fns_impl.hpp"

#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/gp_exp_quad_cov.hpp>
#include <stan/math/prim/fun/gp_exponential_cov.hpp>
#include <stan/math/prim/fun/gp_matern32_cov.hpp>
#include <stan/math/prim/fun/gp_matern52_cov.hpp>
#include <stan/math/prim/fun/gp_periodic_cov.hpp>
#include <stan/math/prim/fun/inv_square.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/rev/fun/elt_multiply.hpp>
#include <stan/math/rev/fun/gp_exp_quad_cov.hpp>
#include <stan/math/rev/fun/gp_periodic_cov.hpp>
#include <stan/math/rev/fun/inv_square.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#include <stan/math/rev/fun/sum.hpp>

namespace stanli {
namespace {

// ---- gp_*_cov(x, alpha, rho[, period]) ------------------------------------
// in = {x (data, N*D), alpha, rho, then the period for kGpPeriodic};
// idata = {N, D}; out = N*N column-major. x as array[N] real is D == 1;
// array[N] vector[D] flattens array-major. The variant is a GpCovMode: the
// covariance function, whether rho holds one length scale per dimension
// (D values) instead of one, and whether the call is the cross form. An
// optional scalar input after the hyperparameters adds to each diagonal in
// increasing source order, on this same tape.
//
// The cross form gp_*_cov(x1, x2, alpha, rho[, period]) has
// in = {x1 (N1*D), x2 (N2*D), alpha, rho[, period]}, idata = {N1, D, N2} and
// out = N1*N2 column-major.
template <typename T = double>
std::vector<Eigen::Matrix<T, -1, 1>> gp_points(const KernelCtx& ctx,
                                               int input = 0) {
  const int64_t D = ctx.idata[1];
  const int64_t N = input == 0 ? ctx.idata[0] : ctx.idata[2];
  std::vector<Eigen::Matrix<T, -1, 1>> pts;
  pts.reserve((size_t)N);
  const double* base = ctx.in[input].data;
  for (int64_t n = 0; n < N; ++n) {
    pts.emplace_back(D);
    auto& v = pts.back();
    const double* row = base + n * D;
    for (int64_t d = 0; d < D; ++d) v(d) = row[d];
  }
  return pts;
}
// L is a scalar length scale, or a std::vector of one per dimension. P is
// one location array (the square form) or two (the cross form).
template <typename S, typename L, typename... P>
auto gp_cov_call(GpCov family, const S& sigma, const L& length_scale,
                 const P&... pts) {
  using Result = Eigen::Matrix<stan::return_type_t<P..., S, L>, -1, -1>;
  switch (family) {
    case kGpMatern32:
      return Result(stan::math::gp_matern32_cov(pts..., sigma, length_scale));
    case kGpMatern52:
      return Result(stan::math::gp_matern52_cov(pts..., sigma, length_scale));
    case kGpExponential:
      return Result(
          stan::math::gp_exponential_cov(pts..., sigma, length_scale));
    default:
      return Result(stan::math::gp_exp_quad_cov(pts..., sigma, length_scale));
  }
}
template <typename T>
std::vector<T> gp_length_scales(const Desc& rho) {
  return std::vector<T>(rho.data, rho.data + rho.len);
}
// Stan Math uses its periodic matrix callback only when both the length scale
// and the period are var. CmdStan passes a data argument as double, so pass
// an inactive one as double here too and run the overload CmdStan runs.
VarM gp_periodic_fixed(const KernelCtx& ctx, const std::vector<VecD>& pts,
                       const stan::math::var& sigma,
                       const stan::math::var& length_scale,
                       const stan::math::var& period) {
  const bool length_active = ctx.in_adj[2].data,
             period_active = ctx.in_adj[3].data;
  if (length_active && period_active)
    return stan::math::gp_periodic_cov(pts, sigma, length_scale, period);
  if (length_active)
    return stan::math::gp_periodic_cov(pts, sigma, length_scale,
                                       ctx.in[3].data[0]);
  if (period_active)
    return stan::math::gp_periodic_cov(pts, sigma, ctx.in[2].data[0], period);
  return stan::math::gp_periodic_cov(pts, sigma, ctx.in[2].data[0],
                                     ctx.in[3].data[0]);
}
// The cross form has no upstream matrix callback, so its value and every
// adjoint come from Stan Math's prim functions. Inactive locations stay
// double, as CmdStan passes them.
template <typename T, typename... P>
Eigen::Matrix<T, -1, -1> gp_cross_call(GpCovMode mode, const T& sigma,
                                       const std::vector<T>& length_scales,
                                       const T& period, const P&... pts) {
  if (mode.family == kGpPeriodic)
    return stan::math::gp_periodic_cov(pts..., sigma, length_scales[0], period);
  if (mode.per_dimension)
    return gp_cov_call(mode.family, sigma, length_scales, pts...);
  return gp_cov_call(mode.family, sigma, length_scales[0], pts...);
}
void gp_cross_fwd(KernelCtx& ctx) {
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  const double period = mode.family == kGpPeriodic ? ctx.in[4].data[0] : 0.0;
  const MatD c = gp_cross_call(mode, ctx.in[2].data[0],
                               gp_length_scales<double>(ctx.in[3]), period,
                               gp_points(ctx, 0), gp_points(ctx, 1));
  MapM(ctx.out.data, c.rows(), c.cols()) = c;
}
void gp_cross_bwd(KernelCtx& ctx) {
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  const int64_t N1 = ctx.idata[0], N2 = ctx.idata[2];
  if (N1 == 0 || N2 == 0) return;
  using stan::math::var;
  stan::math::nested_rev_autodiff nested;
  var sigma = ctx.in[2].data[0];
  std::vector<var> length_scales = gp_length_scales<var>(ctx.in[3]);
  var period = mode.family == kGpPeriodic ? ctx.in[4].data[0] : 0.0;
  std::vector<VarV> x1, x2;
  const auto seed = [&](const VarM& covariance) {
    stan::math::grad(
        stan::math::sum(stan::math::elt_multiply(
                            covariance, CMapM(ctx.out_adj_vec.data, N1, N2)))
            .vi_);
  };
  const auto with_x2 = [&](const auto& first) {
    if (ctx.in_adj[1].data) {
      x2 = gp_points<var>(ctx, 1);
      seed(gp_cross_call(mode, sigma, length_scales, period, first, x2));
    } else {
      seed(gp_cross_call(mode, sigma, length_scales, period, first,
                         gp_points(ctx, 1)));
    }
  };
  if (ctx.in_adj[0].data) {
    x1 = gp_points<var>(ctx, 0);
    with_x2(x1);
  } else {
    with_x2(gp_points(ctx, 0));
  }
  const auto harvest = [&](int input, const std::vector<VarV>& pts) {
    if (!ctx.in_adj[input].data) return;
    const int64_t D = ctx.idata[1];
    for (size_t n = 0; n < pts.size(); ++n)
      for (int64_t d = 0; d < D; ++d)
        ctx.in_adj[input].data[n * D + d] += pts[n](d).adj();
  };
  harvest(0, x1);
  harvest(1, x2);
  if (ctx.in_adj[2].data) ctx.in_adj[2].data[0] += sigma.adj();
  if (ctx.in_adj[3].data)
    for (size_t d = 0; d < length_scales.size(); ++d)
      ctx.in_adj[3].data[d] += length_scales[d].adj();
  if (mode.family == kGpPeriodic && ctx.in_adj[4].data)
    ctx.in_adj[4].data[0] += period.adj();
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

struct GpCovState : KernelState {
  int64_t cached_n = -1;
  int64_t cached_d = -1;
  std::vector<double> cached_x;
  std::vector<double>
      d2;  // strict lower triangle in Stan Math 10x10 block order
  std::vector<double> dist;  // lazy sqrt(d2)
  bool has_dist = false;

  void ensure_d2(const double* x, int64_t n, int64_t d, bool need_dist,
                 const char* fn_name) {
    const size_t x_len = (size_t)n * (size_t)d;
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
      const size_t pairs = (size_t)n * (size_t)(n > 0 ? n - 1 : 0) / 2;
      d2.resize(pairs);
      for_gp_blocks(n, [&](int64_t i, int64_t j, size_t p) {
        d2[p] = (CMapV(x + i * d, d) - CMapV(x + j * d, d)).squaredNorm();
      });
      has_dist = false;
    }
    if (need_dist && !has_dist) {
      dist.resize(d2.size());
      for (size_t p = 0; p < d2.size(); ++p) dist[p] = std::sqrt(d2[p]);
      has_dist = true;
    }
  }

  // The cross form's squared distances, column-major N1 x N2. A site is
  // either square or cross, so only one of the two caches is ever filled.
  // The cache keeps N1 * N2 doubles plus copies of both location arrays.
  int64_t cross_n1 = -1, cross_n2 = -1, cross_d = -1;
  std::vector<double> cross_x1, cross_x2, cross_d2;

  void ensure_cross_d2(const double* x1, int64_t n1, const double* x2,
                       int64_t n2, int64_t d) {
    const size_t len1 = (size_t)n1 * (size_t)d, len2 = (size_t)n2 * (size_t)d;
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
    cross_d2.resize((size_t)n1 * (size_t)n2);
    // The same Eigen expression as Stan Math's vector squared_distance.
    for (int64_t j = 0; j < n2; ++j)
      for (int64_t i = 0; i < n1; ++i)
        cross_d2[(size_t)(j * n1 + i)] =
            (CMapV(x1 + i * d, d) - CMapV(x2 + j * d, d)).squaredNorm();
  }
};

// Cross gp_exp_quad_cov(x1, x2, sigma, l) with one length scale. The other
// cross families, the per-dimension length scale and active locations keep
// Stan Math's prim template on a nested tape (gp_cross_fwd, gp_cross_bwd).
bool gp_cross_direct(GpCovMode mode) {
  return mode.cross && mode.family == kGpExpQuad && !mode.per_dimension;
}

void gp_cross_exp_quad_fwd(KernelCtx& ctx) {
  const int64_t N1 = ctx.idata[0], D = ctx.idata[1], N2 = ctx.idata[2];
  const double sigma = ctx.in[2].data[0], l = ctx.in[3].data[0];
  const double* x1 = ctx.in[0].data;
  const double* x2 = ctx.in[1].data;
  // Stan Math checks check_positive(sigma), check_positive(l), returns an
  // empty matrix, then checks check_not_nan on each x1 and x2 point. On any
  // failure, run the prim function so that it throws its own message.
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

// Transcribes the reverse sweep of Stan Math's tape for the prim template:
// square(sigma) -> S, square(l) -> L2, -0.5 / L2 -> q, then for each element
// in creation order (blocks of 10 over ib, jb, then j, i) t = d2 * q,
// e = exp(t), c = S * e. The reverse sweep visits elements in exactly the
// reverse order, so each sum below adds its terms in the tape's order. The
// tape's intermediate adjoints start at +0 and receive one term each, which
// leaves the value unchanged except that -0 becomes +0; a +0 accumulator
// absorbs either zero alike, so the plain products give the same bits.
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
  constexpr int64_t block = 10;
  double s_adj = 0.0, q_adj = 0.0;
  // CmdStan passes a data length scale as double, so e is double too, and
  // Stan Math's var * double returns S itself when e == 1.0. Such an
  // element's adjoint reaches S when the output adjoints arrive, before the
  // reverse sweep; with the seed this kernel receives, that is column-major
  // order. (The retained tape binds l as var and has no such alias.)
  if (!l_active) {
    const double* out = ctx.out.data;
    for (int64_t k = 0; k < N1 * N2; ++k)
      if (out[k] == S && std::exp(d2[k] * q) == 1.0) s_adj += adj[k];
  }
  const int64_t ib_last = ((N1 - 1) / block) * block;
  const int64_t jb_last = ((N2 - 1) / block) * block;
  for (int64_t ib = ib_last; ib >= 0; ib -= block) {
    const int64_t i_end = std::min(N1, ib + block);
    for (int64_t jb = jb_last; jb >= 0; jb -= block) {
      const int64_t j_end = std::min(N2, jb + block);
      for (int64_t j = j_end - 1; j >= jb; --j) {
        for (int64_t i = i_end - 1; i >= ib; --i) {
          const int64_t k = j * N1 + i;
          const double a = adj[k];
          const double e = std::exp(d2[k] * q);
          if (!l_active && e == 1.0) continue;  // aliased S, counted above
          s_adj += e * a;
          q_adj += ((S * a) * e) * d2[k];
        }
      }
    }
  }
  double l2_adj = 0.0;
  l2_adj -= q_adj * -0.5 / (L2 * L2);
  const double l_adj = l2_adj * 2.0 * l;
  const double sigma_adj = s_adj * 2.0 * sigma;
  // An exact transcription propagates non-finite values as the tape does;
  // replaying them on the tape anyway keeps the rare case on the reference.
  if ((sigma_active && !std::isfinite(sigma_adj)) ||
      (l_active && !std::isfinite(l_adj))) {
    gp_cross_bwd(ctx);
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
    if (mode.family == kGpExpQuad) {
      const double neg_half_inv_rho_sq = -0.5 / (rho * rho);
      for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
        const double v = sigma_sq * std::exp(st.d2[p] * neg_half_inv_rho_sq);
        out[j * N + i] = v;
        out[i * N + j] = v;
      });
    } else if (mode.family == kGpExponential) {
      const double neg_inv_rho = -1.0 / rho;
      for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
        const double v = sigma_sq * std::exp(st.dist[p] * neg_inv_rho);
        out[j * N + i] = v;
        out[i * N + j] = v;
      });
    } else if (mode.family == kGpMatern32) {
      const double scale = std::sqrt(3.0) / rho;
      for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
        const double r = scale * st.dist[p];
        const double v = sigma_sq * (1.0 + r) * std::exp(-r);
        out[j * N + i] = v;
        out[i * N + j] = v;
      });
    } else {
      const double scale = std::sqrt(5.0) / rho;
      constexpr double kThird = 1.0 / 3.0;
      for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
        const double r = scale * st.dist[p];
        const double v = sigma_sq * (1.0 + r + (r * r) * kThird) * std::exp(-r);
        out[j * N + i] = v;
        out[i * N + j] = v;
      });
    }
    return;
  }
  auto pts = gp_points(ctx);
  MatD c = mode.family == kGpPeriodic
               ? MatD(stan::math::gp_periodic_cov(pts, sigma, ctx.in[2].data[0],
                                                  ctx.in[3].data[0]))
           : mode.per_dimension
               ? gp_cov_call(mode.family, sigma,
                             gp_length_scales<double>(ctx.in[2]), pts)
               : gp_cov_call(mode.family, sigma, ctx.in[2].data[0], pts);
  if (has_jitter) {
    for (int64_t i = 0; i < N; ++i) c(i, i) += jitter;
  }
  MapM(ctx.out.data, N, N) = c;
}
void gp_cov_replay_bwd(KernelCtx& ctx) {
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  const bool periodic = mode.family == kGpPeriodic;
  const bool has_jitter = gp_cov_has_jitter(mode, ctx.n_in);
  const int jitter_input = gp_cov_jitter_input(mode.family);
  if (!ctx.in_adj[0].data) {
    // Fixed locations need no distance derivatives. Keep the hyperparameters
    // and the weighted matrix reduction on the same Stan Math tape; only the
    // inactive geometry stays double. Active locations retain the full path.
    stan::math::nested_rev_autodiff nested;
    stan::math::var sigma = ctx.in[1].data[0], rho = ctx.in[2].data[0];
    std::vector<stan::math::var> rhos;
    if (mode.per_dimension) rhos = gp_length_scales<stan::math::var>(ctx.in[2]);
    stan::math::var period;
    if (periodic) period = ctx.in[3].data[0];
    VarM covariance =
        periodic ? gp_periodic_fixed(ctx, gp_points(ctx), sigma, rho, period)
        : mode.per_dimension
            ? gp_cov_call(mode.family, sigma, rhos, gp_points(ctx))
            : gp_cov_call(mode.family, sigma, rho, gp_points(ctx));
    const int64_t n = ctx.idata[0];
    if (n == 0) return;
    stan::math::var jitter;
    if (has_jitter) {
      jitter = ctx.in[jitter_input].data[0];
      for (int64_t i = 0; i < n; ++i) covariance(i, i) += jitter;
    }
    const stan::math::var objective = stan::math::sum(stan::math::elt_multiply(
        covariance, CMapM(ctx.out_adj_vec.data, n, n)));
    stan::math::grad(objective.vi_);
    if (ctx.in_adj[1].data) ctx.in_adj[1].data[0] += sigma.adj();
    if (ctx.in_adj[2].data) {
      if (mode.per_dimension)
        for (size_t d = 0; d < rhos.size(); ++d)
          ctx.in_adj[2].data[d] += rhos[d].adj();
      else
        ctx.in_adj[2].data[0] += rho.adj();
    }
    if (periodic && ctx.in_adj[3].data) ctx.in_adj[3].data[0] += period.adj();
    if (has_jitter && ctx.in_adj[jitter_input].data)
      ctx.in_adj[jitter_input].data[0] += jitter.adj();
    return;
  }
  // x may be a parameter: rebuild the points from the promoted xs[0] so its
  // adjoints flow back too. nary_bwd copies back whatever input carries an
  // adjoint slot, so a data x simply contributes nothing here.
  const int64_t N = ctx.idata[0], D = ctx.idata[1];
  nary_bwd(ctx, [&](std::vector<VarV>& xs) {
    std::vector<VarV> pts(N, VarV(D));
    for (int64_t n = 0; n < N; ++n)
      for (int64_t d = 0; d < D; ++d) pts[n](d) = xs[0](n * D + d);
    VarM covariance =
        periodic ? VarM(stan::math::gp_periodic_cov(pts, xs[1](0), xs[2](0),
                                                    xs[3](0)))
        : mode.per_dimension
            ? gp_cov_call(mode.family, xs[1](0),
                          std::vector<stan::math::var>(
                              xs[2].data(), xs[2].data() + xs[2].size()),
                          pts)
            : gp_cov_call(mode.family, xs[1](0), xs[2](0), pts);
    if (has_jitter)
      for (int64_t i = 0; i < N; ++i) covariance(i, i) += xs[jitter_input](0);
    return covariance;
  });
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
      gp_cross_bwd(ctx);
    return;
  }
  const bool has_jitter = gp_cov_has_jitter(mode, ctx.n_in);
  const int jitter_input = gp_cov_jitter_input(mode.family);
  const double sigma = ctx.in[1].data[0], rho = ctx.in[2].data[0];
  if (mode.per_dimension || mode.family == kGpPeriodic || ctx.in_adj[0].data ||
      !std::isnormal(sigma * sigma) || !std::isnormal(rho * rho * rho)) {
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
