// Matrix-valued ops and the densities with matrix arguments: GP covariance,
// cholesky_decompose, diag_matrix, multi_normal(_cholesky), wishart, wiener,
// the ordered and GLM densities, multinomial and the tail CDFs. Most forwards
// run the prim (double) implementation and backwards replay the same call on a
// nested var tape, seeded with the dot trick. The profiled single-vector
// Cholesky density below is the compact native exception: it retains Stan
// Math's closed-form matrix partials from forward to backward.
//
// Matrices live in slots column-major, matching Eigen and the rest of the
// pipeline, so a flat slot maps straight onto Map<MatrixXd>.
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/block_spans.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/recorder.hpp>
#include <stanli/legacy.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/sparse_data_product.hpp>
#include <stanli/stdlib_mir.hpp>

#include "std_normal_lcdf.hpp"
#include "wiener_math.hpp"

#include <stan/math.hpp>
#include <stanli/adjoint_rules.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace stanli {
void register_solve_kernels();

namespace {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using MapM = Eigen::Map<MatD>;
using CMapM = Eigen::Map<const MatD>;
template <int R, int C>
using FixM = Eigen::Matrix<double, R, C>;
template <int R, int C>
using FixMap = Eigen::Map<FixM<R, C>>;
template <int R, int C>
using FixCMap = Eigen::Map<const FixM<R, C>>;
template <int V>
using IntC = std::integral_constant<int, V>;

template <typename F>
void with_small_nm(int64_t n, int64_t m, F&& f) {
  if (fixed_small_matrices()) {
    if (n == 2 && m == 1) return f(IntC<2>{}, IntC<1>{});
    if (n == 2 && m == 2) return f(IntC<2>{}, IntC<2>{});
  }
  f(IntC<-1>{}, IntC<-1>{});
}
using CMapV = Eigen::Map<const VecD>;
using VarV = Eigen::Matrix<stan::math::var, -1, 1>;
using VarM = Eigen::Matrix<stan::math::var, -1, -1>;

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

// ---- diag_matrix(v) -------------------------------------------------------
void diag_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.in[0].len;
  for (int64_t i = 0; i < n * n; ++i) ctx.out.data[i] = 0.0;
  for (int64_t i = 0; i < n; ++i) ctx.out.data[i * n + i] = ctx.in[0].data[i];
}
void diag_bwd(KernelCtx& ctx) {
  if (ctx.in_adj[0].data == nullptr) return;
  const int64_t n = ctx.in[0].len;
  for (int64_t i = 0; i < n; ++i)
    ctx.in_adj[0].data[i] += ctx.out_adj_vec.data[i * n + i];
}

// ---- cholesky_decompose(A) ------------------------------------------------
template <int N>
void chol_fwd_t(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  FixM<N, N> a = FixCMap<N, N>(ctx.in[0].data, n, n);
  FixMap<N, N>(ctx.out.data, n, n) = stan::math::cholesky_decompose(a);
}
#ifdef STANLI_ACCELERATE
inline bool use_blas_cholesky(int64_t n) {
  return n >= blas::thresholds().cholesky_min_n && blas::active();
}

// The blocked reverse pass of Stan Math's cholesky_lambda (Iain Murray,
// "Differentiation of the Cholesky decomposition", 2016), step for step,
// with each block operation a BLAS call. Blocks are views into the n x n
// factor L and the working adjoint W, both column-major with leading
// dimension n; W starts as the lower triangle of the output adjoint.
void chol_blas_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  const double* L = ctx.out.data;
  ScratchMark mark(ctx_scratch(ctx));
  double* W = mark.arena()->alloc<double>(static_cast<size_t>(n * n));
  for (int64_t c = 0; c < n; ++c)
    for (int64_t r = 0; r < n; ++r)
      W[r + c * n] = r >= c ? ctx.out_adj_vec.data[r + c * n] : 0.0;
  const auto at = [n](auto* base, int64_t r, int64_t c) {
    return base + r + c * n;
  };
  int64_t block = std::max<int64_t>(n / 8, 8);
  block = std::min<int64_t>(block, 128);
  for (int64_t k = n; k > 0; k -= block) {
    const int64_t j = std::max<int64_t>(0, k - block);
    const int64_t nb = k - j, mb = n - k;
    const double* R = at(L, j, 0);  // nb x j
    const double* D = at(L, j, j);  // nb x nb, lower
    const double* B = at(L, k, 0);  // mb x j
    const double* C = at(L, k, j);  // mb x nb
    double* R_adj = at(W, j, 0);
    double* D_adj = at(W, j, j);
    double* B_adj = at(W, k, 0);
    double* C_adj = at(W, k, j);
    if (mb > 0) {
      blas::trsm_lower(false, false, mb, nb, 1.0, D, n, C_adj, n);
      blas::gemm(false, false, mb, j, nb, -1.0, C_adj, n, R, n, 1.0, B_adj, n);
      blas::gemm(true, false, nb, nb, mb, -1.0, C_adj, n, C, n, 1.0, D_adj, n);
    }
    // D_adj = D' * tril(D_adj), then copy its lower triangle to the upper.
    for (int64_t c = 1; c < nb; ++c)
      for (int64_t r = 0; r < c; ++r) D_adj[r + c * n] = 0.0;
    blas::trmm_lower_left(true, nb, nb, 1.0, D, n, D_adj, n);
    for (int64_t c = 1; c < nb; ++c)
      for (int64_t r = 0; r < c; ++r) D_adj[r + c * n] = D_adj[c + r * n];
    blas::trsm_lower(true, true, nb, nb, 1.0, D, n, D_adj, n);
    blas::trsm_lower(false, false, nb, nb, 1.0, D, n, D_adj, n);
    blas::gemm(true, false, nb, j, mb, -1.0, C_adj, n, B, n, 1.0, R_adj, n);
    blas::symm_lower_left(nb, j, -1.0, D_adj, n, R, n, 1.0, R_adj, n);
    for (int64_t d = 0; d < nb; ++d) D_adj[d + d * n] *= 0.5;
  }
  double* adj = ctx.in_adj[0].data;
  for (int64_t c = 0; c < n; ++c)
    for (int64_t r = c; r < n; ++r) adj[r + c * n] += W[r + c * n];
}

#endif

void chol_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && use_blas_cholesky(n)) {
    static constexpr const char* function = "cholesky_decompose";
    CMapM a(ctx.in[0].data, n, n);
    stan::math::check_symmetric(function, "m", a);
    stan::math::check_not_nan(function, "m", a);
    double* l = ctx.out.data;
    std::copy(a.data(), a.data() + n * n, l);
    const int info = blas::potrf_lower(n, l, n);
    bool positive = info == 0;
    for (int64_t j = 0; j < n; ++j) {
      positive = positive && l[j + j * n] > 0.0;
      for (int64_t i = 0; i < j; ++i) l[i + j * n] = 0.0;
    }
    if (!positive)
      stan::math::throw_domain_error(function, "Matrix",
                                     " is not positive definite", "m");
    return;
  }
#endif
  if (n == 2 && fixed_small_matrices()) return chol_fwd_t<2>(ctx);
  // Stan Math's cholesky_decompose: the same checks and Eigen's LLT, which
  // here factors the output in place instead of in a new matrix.
  static constexpr const char* function = "cholesky_decompose";
  CMapM a(ctx.in[0].data, n, n);
  stan::math::check_symmetric(function, "m", a);
  stan::math::check_not_nan(function, "m", a);
  MapM l(ctx.out.data, n, n);
  if (l.data() != a.data()) l = a;
  Eigen::LLT<Eigen::Ref<MatD>> llt(l);
  if (llt.info() != Eigen::Success || !(l.diagonal().array() > 0.0).all())
    stan::math::throw_domain_error(function, "Matrix",
                                   " is not positive definite", "m");
  l.triangularView<Eigen::StrictlyUpper>().setZero();
}
// Minimal adjoint views let the pinned Stan Math pullbacks operate directly
// on the saved factor and executor adjoints, with no vari or nested tape.
struct MatrixAdjointView {
  MapM storage;
  Eigen::Index rows() const { return storage.rows(); }
  Eigen::Index cols() const { return storage.cols(); }
  MapM& adj() { return storage; }
};
void chol_bwd_small(KernelCtx& ctx, int n) {
  const double* L_A = ctx.out.data;
  double adjL[4], adjA[4] = {};
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j)
      adjL[i * n + j] = ctx.out_adj_vec.data[j * n + i];
  for (int i = n - 1; i >= 0; --i) {
    for (int j = i; j >= 0; --j) {
      if (i == j) {
        adjA[j * n + i] = 0.5 * adjL[i * n + j] / L_A[j * n + i];
      } else {
        adjA[j * n + i] = adjL[i * n + j] / L_A[j * n + j];
        adjL[j * n + j] -= adjL[i * n + j] * L_A[j * n + i] / L_A[j * n + j];
      }
      for (int k = j - 1; k >= 0; --k) {
        adjL[i * n + k] -= adjA[j * n + i] * L_A[k * n + j];
        adjL[j * n + k] -= adjA[j * n + i] * L_A[k * n + i];
      }
    }
  }
  for (int i = 0; i < n * n; ++i) ctx.in_adj[0].data[i] += adjA[i];
}
// Stan Math's unblocked_cholesky_lambda step for step, with its two working
// matrices in the scratch arena instead of on the heap.
void chol_bwd_unblocked(KernelCtx& ctx, int64_t n) {
  const double* __restrict L_A = ctx.out.data;  // column-major factor
  const double* L_adj = ctx.out_adj_vec.data;
  ScratchMark mark(ctx_scratch(ctx));
  // adjL is row-major and adjA column-major, as in Stan Math.
  double* __restrict adjL = mark.alloc<double>(static_cast<size_t>(n * n));
  double* __restrict adjA = mark.alloc_zero<double>(static_cast<size_t>(n * n));
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = 0; j <= i; ++j) adjL[i * n + j] = L_adj[j * n + i];
  for (int64_t i = n - 1; i >= 0; --i) {
    for (int64_t j = i; j >= 0; --j) {
      double a_ij;
      if (i == j) {
        a_ij = 0.5 * adjL[i * n + j] / L_A[j * n + i];
      } else {
        a_ij = adjL[i * n + j] / L_A[j * n + j];
        adjL[j * n + j] -= adjL[i * n + j] * L_A[j * n + i] / L_A[j * n + j];
      }
      adjA[j * n + i] = a_ij;
      for (int64_t k = j - 1; k >= 0; --k) {
        adjL[i * n + k] -= a_ij * L_A[k * n + j];
        adjL[j * n + k] -= a_ij * L_A[k * n + i];
      }
    }
  }
  double* adj = ctx.in_adj[0].data;
  for (int64_t k = 0; k < n * n; ++k) adj[k] += adjA[k];
}
void chol_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && use_blas_cholesky(n)) {
    chol_blas_bwd(ctx);
    return;
  }
#endif
  if (n <= 2 && fixed_small_matrices())
    return chol_bwd_small(ctx, static_cast<int>(n));
  if (n <= 35) return chol_bwd_unblocked(ctx, n);
  CMapM factor(ctx.out.data, n, n);
  MatrixAdjointView out{MapM(ctx.out_adj_vec.data, n, n)};
  MatrixAdjointView in{MapM(ctx.in_adj[0].data, n, n)};
  stan::math::internal::cholesky_lambda(factor, out, in)();
}

// ---- matrix_exp(A) ---------------------------------------------------------
void matrix_exp_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  MapM(ctx.out.data, n, n) =
      stan::math::matrix_exp(CMapM(ctx.in[0].data, n, n));
}
void matrix_exp_bwd_n(KernelCtx& ctx, int64_t n) {
  if (!ctx.in_adj[0].data || n == 0) return;
  const CMapM a(ctx.in[0].data, n, n);
  const CMapM g(ctx.out_adj_vec.data, n, n);
  const MatD at = a.transpose();
  const double gmax = g.cwiseAbs().maxCoeff();
  // Exact power-of-2 scaling avoids both overflow of gnorm (1e308) and
  // underflow of scale = gnorm / anorm (1e-308 / 1e20) with 0 ULP rounding.
  double scale = 1.0;
  if (gmax > 0.0 && std::isfinite(gmax)) {
    const int exp_g = std::ilogb(gmax);
    scale = std::ldexp(1.0, std::clamp(exp_g, -1000, 1000));
  }
  MatD block = MatD::Zero(2 * n, 2 * n);
  block.topLeftCorner(n, n) = at;
  block.bottomRightCorner(n, n) = at;
  block.topRightCorner(n, n) = g / scale;
  const MatD e = stan::math::matrix_exp(block);
  MapM(ctx.in_adj[0].data, n, n) += e.topRightCorner(n, n) * scale;
}
void matrix_exp_bwd(KernelCtx& ctx) { matrix_exp_bwd_n(ctx, ctx.idata[0]); }

// ---- inverse / inverse_spd / log_determinant -----------------------------
// All three use Stan Math itself in both sweeps. Inverse and log_determinant
// have specialized rev overloads whose forward values are their double
// implementations. inverse_spd is a scalar-templated LDLT, so its active
// forward must run on Matrix<var> too: Eigen can otherwise choose different
// packet arithmetic from the CmdStan expression.
void inverse_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  MapM(ctx.out.data, n, n) = stan::math::inverse(CMapM(ctx.in[0].data, n, n));
}
void inverse_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  nary_bwd(ctx, [n](std::vector<VarV>& xs) {
    Eigen::Map<VarM> a(xs[0].data(), n, n);
    return stan::math::inverse(a);
  });
}

void inverse_spd_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (ctx.variant == 0) {
    MapM(ctx.out.data, n, n) =
        stan::math::inverse_spd(CMapM(ctx.in[0].data, n, n));
    return;
  }
  stan::math::nested_rev_autodiff nested;
  VarM a(n, n);
  for (int64_t i = 0; i < n * n; ++i) a.data()[i] = ctx.in[0].data[i];
  MapM(ctx.out.data, n, n) = stan::math::value_of(stan::math::inverse_spd(a));
}
void inverse_spd_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  nary_bwd(ctx, [n](std::vector<VarV>& xs) {
    Eigen::Map<VarM> a(xs[0].data(), n, n);
    return stan::math::inverse_spd(a);
  });
}

void log_det_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  ctx.out.data[0] = stan::math::log_determinant(CMapM(ctx.in[0].data, n, n));
}
void log_det_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  nary_bwd(ctx, [n](std::vector<VarV>& xs) {
    Eigen::Map<VarM> a(xs[0].data(), n, n);
    return stan::math::log_determinant(a);
  });
}

// ---- quad_form(A, B) ------------------------------------------------------
// in = {A (n x n), B (n x m)}; idata = {n, m}. Variant bits match the
// quad_form_sym convention: bit 0 marks vector B and bit 1 marks an active
// expression. The active vector overload associates B' * A * B, whereas the
// primitive overload uses B.dot(A * B).
template <int N, typename A, typename B>
FixM<N == Eigen::Dynamic ? Eigen::Dynamic : 1,
     N == Eigen::Dynamic ? Eigen::Dynamic : 1>
quad_vec_chain(const A& a, const B& b) {
  if constexpr (N == Eigen::Dynamic) {
    return b.transpose() * a * b;
  } else {
    const FixM<1, N> t = b.transpose() * a + FixM<1, N>::Zero();
    return t * b;
  }
}
template <int N, int M, bool Vec>
void qf_fwd_t(KernelCtx& ctx) {
  constexpr int K = (N == Eigen::Dynamic) ? Eigen::Dynamic : (Vec ? 1 : M);
  const int64_t n = ctx.idata[0], m = ctx.idata[1];
  const FixCMap<N, N> a(ctx.in[0].data, n, n);
  if constexpr (!Vec) {
    const FixCMap<N, M> b(ctx.in[1].data, n, m);
    if constexpr (N == 2) {
      stan::math::check_square("quad_form", "A", a);
      stan::math::check_multiplicable("quad_form", "A", a, "B", b);
      FixMap<M, M>(ctx.out.data, m, m) =
          b.transpose() * a * b + FixM<M, M>::Zero();
    } else {
      FixMap<M, M>(ctx.out.data, m, m) = stan::math::quad_form(a, b);
    }
  } else {
    const FixM<N, 1> b = Eigen::Map<const FixM<N, 1>>(ctx.in[1].data, n);
    if (!(ctx.variant & 2u)) {
      if constexpr (N == Eigen::Dynamic) {
        ctx.out.data[0] = stan::math::quad_form(a, b);
      } else {
        stan::math::check_square("quad_form", "A", a);
        stan::math::check_multiplicable("quad_form", "A", a, "B", b);
        const FixM<N, 1> y = a * b + FixM<N, 1>::Zero();
        ctx.out.data[0] = b.dot(y);
      }
      return;
    }
    stan::math::check_square("quad_form", "A", a);
    stan::math::check_multiplicable("quad_form", "A", a, "B", b);
    const FixM<K, K> c = quad_vec_chain<N>(a, b);
    ctx.out.data[0] = c(0, 0);
  }
}
template <typename F>
void qf_shape_dispatch(const KernelCtx& ctx, F&& f) {
  const int64_t n = ctx.idata[0];
  const bool vec = ctx.variant & 1u;
  if (n == 2 && fixed_small_matrices()) {
    if (vec) return f(IntC<2>{}, IntC<1>{}, std::true_type{});
    if (ctx.idata[1] == 2) return f(IntC<2>{}, IntC<2>{}, std::false_type{});
  }
  if (vec) return f(IntC<-1>{}, IntC<-1>{}, std::true_type{});
  f(IntC<-1>{}, IntC<-1>{}, std::false_type{});
}
void qf_fwd(KernelCtx& ctx) {
  qf_shape_dispatch(
      ctx, [&](auto N, auto M, auto Vec) { qf_fwd_t<N, M, Vec>(ctx); });
}
template <int N, int M>
void qf_bwd_t(KernelCtx& ctx, bool vec) {
  if (!ctx.in_adj[0].data && !ctx.in_adj[1].data) return;
  const int64_t n = ctx.idata[0], m = vec ? 1 : ctx.idata[1];
  const FixCMap<N, N> a(ctx.in[0].data, n, n);
  const FixCMap<N, M> b(ctx.in[1].data, n, m);
  FixM<M, M> g(m, m);
  if (vec) {
    g(0, 0) = ctx.out_adj;
  } else {
    g = FixCMap<M, M>(ctx.out_adj_vec.data, m, m);
  }
  if (ctx.in_adj[0].data)
    FixMap<N, N>(ctx.in_adj[0].data, n, n) += b * g * b.transpose();
  if (ctx.in_adj[1].data)
    FixMap<N, M>(ctx.in_adj[1].data, n, m) +=
        a * b * g.transpose() + a.transpose() * b * g;
}
void qf_bwd_impl(KernelCtx& ctx, bool vec) {
  with_small_nm(ctx.idata[0], vec ? 1 : ctx.idata[1],
                [&](auto N, auto M) { qf_bwd_t<N, M>(ctx, vec); });
}
void qf_bwd(KernelCtx& ctx) { qf_bwd_impl(ctx, ctx.variant & 1u); }

// ---- add_diag(A, d) -------------------------------------------------------
// idata = {rows, cols}; variant 0 is a vector diagonal, 1 is a scalar.
// ---- diag_pre_multiply(v, M) and diag_post_multiply(M, v) ---------------
// Variant bit 0 clear: in = {v (rows), M}; set: in = {M, v (cols)}. Bit 1
// marks the pair that quad_form_diag lowers to, which the kernel runs the
// same way. idata = {rows, cols}. The adjoints follow Stan Math's reverse
// callbacks (rev/fun/diag_*_multiply.hpp). Their operands are var views,
// which Eigen cannot load as packets, so each row or column sum runs in
// coefficient order from the first coefficient; the loops below keep that
// order.
void diag_multiply_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  const bool pre = (ctx.variant & 1u) == 0;
  const double* v = ctx.in[pre ? 0 : 1].data;
  const double* m = ctx.in[pre ? 1 : 0].data;
  for (int64_t j = 0; j < cols; ++j)
    for (int64_t i = 0; i < rows; ++i)
      ctx.out.data[j * rows + i] = (pre ? v[i] : v[j]) * m[j * rows + i];
}
void diag_multiply_bwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  if (rows == 0 || cols == 0) return;
  const bool pre = (ctx.variant & 1u) == 0;
  const double* g = ctx.out_adj_vec.data;
  const double* v = ctx.in[pre ? 0 : 1].data;
  const double* m = ctx.in[pre ? 1 : 0].data;
  double* v_adj = ctx.in_adj[pre ? 0 : 1].data;
  double* m_adj = ctx.in_adj[pre ? 1 : 0].data;
  if (v_adj) {
    if (pre) {
      // m.cwiseProduct(ret.adj()).rowwise().sum()
      for (int64_t i = 0; i < rows; ++i) {
        double sum = m[i] * g[i];
        for (int64_t j = 1; j < cols; ++j)
          sum += m[j * rows + i] * g[j * rows + i];
        v_adj[i] += sum;
      }
    } else {
      // m.cwiseProduct(ret.adj()).colwise().sum()
      for (int64_t j = 0; j < cols; ++j) {
        double sum = m[j * rows] * g[j * rows];
        for (int64_t i = 1; i < rows; ++i)
          sum += m[j * rows + i] * g[j * rows + i];
        v_adj[j] += sum;
      }
    }
  }
  if (m_adj)
    for (int64_t j = 0; j < cols; ++j)
      for (int64_t i = 0; i < rows; ++i)
        m_adj[j * rows + i] += (pre ? v[i] : v[j]) * g[j * rows + i];
}

void add_diag_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  MapM out(ctx.out.data, rows, cols);
  out = CMapM(ctx.in[0].data, rows, cols);
  const int64_t n = std::min(rows, cols);
  for (int64_t i = 0; i < n; ++i)
    out(i, i) += ctx.in[1].data[ctx.variant == 1 ? 0 : i];
}
void add_diag_bwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  if (ctx.in_adj[0].data)
    MapM(ctx.in_adj[0].data, rows, cols) +=
        CMapM(ctx.out_adj_vec.data, rows, cols);
  if (!ctx.in_adj[1].data) return;
  const int64_t n = std::min(rows, cols);
  if (ctx.variant == 1) {
    // Eigen creates the diagonal scalar additions in increasing coefficient
    // order; Stan's tape replays them in reverse.
    for (int64_t i = n; i-- > 0;)
      ctx.in_adj[1].data[0] += ctx.out_adj_vec.data[i * rows + i];
  } else {
    for (int64_t i = 0; i < n; ++i)
      ctx.in_adj[1].data[i] += ctx.out_adj_vec.data[i * rows + i];
  }
}

// ---- quad_form_sym(A, B) --------------------------------------------------
// in = {A (n x n), B (n x m)}; idata = {n, m}. The output is the m x m
// matrix 0.5 * (C + C') with C = B' A B, or the single scalar extracted from
// that 1 x 1 symmetrised matrix when B is a reverse-mode vector. The latter
// still performs the add and multiply: although algebraically redundant,
// those operations affect IEEE overflow and must match CmdStan exactly.
// stan-math checks A for symmetry and throws what CmdStan would when it is
// not.
//
// Variant bit 0 says the second operand is a vector; bit 1 says CmdStan
// would have typed this expression `var`. Only the vector overload needs
// that second bit, because stan-math associates it two ways: prim computes
// B.dot(A * B), a gemv and then a dot, while the rev path builds a
// quad_form_vari over a column vector and evaluates B' * A * B, grouping
// from the other end. The matrix overload has one association in both.
template <int N, int M, bool Vec>
void qfs_fwd_t(KernelCtx& ctx) {
  constexpr int K = (N == Eigen::Dynamic) ? Eigen::Dynamic : (Vec ? 1 : M);
  const int64_t n = ctx.idata[0], m = ctx.idata[1];
  const FixCMap<N, N> a(ctx.in[0].data, n, n);
  if constexpr (!Vec) {
    const FixCMap<N, M> b(ctx.in[1].data, n, m);
    if constexpr (N == 2) {
      stan::math::check_multiplicable("quad_form_sym", "A", a, "B", b);
      stan::math::check_symmetric("quad_form_sym", "A", a);
      const FixM<M, M> ret = b.transpose() * a * b + FixM<M, M>::Zero();
      FixMap<M, M>(ctx.out.data, m, m) = 0.5 * (ret + ret.transpose());
    } else {
      FixMap<M, M>(ctx.out.data, m, m) = stan::math::quad_form_sym(a, b);
    }
  } else {
    const FixM<N, 1> b = Eigen::Map<const FixM<N, 1>>(ctx.in[1].data, n);
    if (!(ctx.variant & 2u)) {
      if constexpr (N == Eigen::Dynamic) {
        ctx.out.data[0] = stan::math::quad_form_sym(a, b);
      } else {
        stan::math::check_multiplicable("quad_form_sym", "A", a, "B", b);
        stan::math::check_symmetric("quad_form_sym", "A", a);
        const FixM<N, 1> y = a * b + FixM<N, 1>::Zero();
        ctx.out.data[0] = b.dot(y);
      }
      return;
    }
    stan::math::check_multiplicable("quad_form_sym", "A", a, "B", b);
    stan::math::check_symmetric("quad_form_sym", "A", a);
    FixM<K, K> c = quad_vec_chain<N>(a, b);
    const FixM<K, K> sym = 0.5 * (c + c.transpose());
    c = sym;
    ctx.out.data[0] = c(0, 0);
  }
}
void qfs_fwd(KernelCtx& ctx) {
  qf_shape_dispatch(
      ctx, [&](auto N, auto M, auto Vec) { qfs_fwd_t<N, M, Vec>(ctx); });
}
void qfs_bwd(KernelCtx& ctx) { qf_bwd_impl(ctx, ctx.variant & 1u); }

// Bind a slot as a var matrix or vector, and scatter the adjoints back
// afterwards. Shared by the multivariate densities below and by the tail
// densities further down.
VarM tail_m(const KernelCtx& ctx, int k, int64_t rows, int64_t cols) {
  assert(rows >= 0 && cols >= 0 && ctx.in[k].len >= rows * cols);
  VarM M(rows, cols);
  for (int64_t j = 0; j < cols; ++j)
    for (int64_t i = 0; i < rows; ++i) M(i, j) = ctx.in[k].data[j * rows + i];
  return M;
}
VarV tail_v(const KernelCtx& ctx, int k, int64_t n) {
  assert(n >= 0 && ctx.in[k].len >= n);
  VarV v(n);
  for (int64_t i = 0; i < n; ++i) v(i) = ctx.in[k].data[i];
  return v;
}
// A length-1 slot enters stan-math as a scalar rather than a
// one-element vector: the sequence views broadcast a scalar but require
// vectors to match sizes. Getting it wrong is not a size error -- it is
// every observation evaluated with element 0's parameters, which is what
// the sweep caught in the old scalar-only wiener tail.
using TailArg = std::variant<stan::math::var, VarV>;
TailArg tail_arg(const KernelCtx& ctx, int k) {
  if (ctx.in[k].len == 1) return stan::math::var(ctx.in[k].data[0]);
  return tail_v(ctx, k, ctx.in[k].len);
}
void tail_scatter(KernelCtx& ctx, int k, const VarM& M) {
  if (!ctx.in_adj[k].data) return;
  const int64_t rows = M.rows(), cols = M.cols();
  for (int64_t j = 0; j < cols; ++j)
    for (int64_t i = 0; i < rows; ++i)
      ctx.in_adj[k].data[j * rows + i] += M(i, j).adj();
}
void tail_scatter(KernelCtx& ctx, int k, const VarV& v) {
  if (!ctx.in_adj[k].data) return;
  for (int64_t i = 0; i < v.size(); ++i) ctx.in_adj[k].data[i] += v(i).adj();
}
void tail_scatter(KernelCtx& ctx, int k, const stan::math::var& x) {
  if (ctx.in_adj[k].data) ctx.in_adj[k].data[0] += x.adj();
}
void tail_scatter(KernelCtx& ctx, int k, const std::vector<VarV>& xs) {
  if (!ctx.in_adj[k].data) return;
  int64_t at = 0;
  for (const auto& x : xs)
    for (int64_t i = 0; i < x.size(); ++i)
      ctx.in_adj[k].data[at++] += x(i).adj();
}

// Complete a compact density and return all argument adjoints in slot order.
template <bool Grad, typename... Args>
[[gnu::always_inline]] inline double finish_tail_density(
    KernelCtx& ctx, const stan::math::var& density, const Args&... args) {
  const double value = density.val();
  if constexpr (Grad) {
    stan::math::var seeded = density * ctx.out_adj;
    stan::math::grad(seeded.vi_);
    int slot = 0;
    (tail_scatter(ctx, slot++, args), ...);
  }
  return value;
}

double* tail_stash(double* s, const VarM& M) {
  for (int64_t i = 0; i < M.size(); ++i) *s++ = M.data()[i].adj();
  return s;
}
double* tail_stash(double* s, const VarV& v) {
  for (int64_t i = 0; i < v.size(); ++i) *s++ = v(i).adj();
  return s;
}
double* tail_stash(double* s, const stan::math::var& x) {
  *s++ = x.adj();
  return s;
}
double* tail_stash(double* s, const std::vector<VarV>& xs) {
  for (const auto& x : xs) s = tail_stash(s, x);
  return s;
}

// ---- one tape per gradient under a unit seed ------------------------------
// The densities that reduce through var arithmetic evaluate on a nested var
// tape in the forward, drop it, and build it again in the backward to grad
// `density * out_adj` (finish_tail_density). When preparation proved that
// the output's adjoint is the sweep's seed (KernelSite::unit_seed), the forward
// also grads its own tape with a seed of 1 and keeps every argument's adjoint.
// The backward adds those adjoints only when out_adj is exactly 1, and
// otherwise replays as before. With out_adj == 1 the replay runs the same
// tape from the same seed, so it computes the same adjoints, and the
// backward adds them in tail_scatter's order: argument by argument, element
// by element, zeros included. The result is the same bits.
//
// The forward grads only when Executor::gradient() runs it
// (EvalState::unit_reverse_follows), so forward() alone, a values-only
// forward and forward() followed by reverse(seed) cost what they did.
//
// Scratch: [ready, adjoints of in[0], ..., adjoints of in[NArgs - 1]]. A
// forward clears `ready` before it evaluates, so a forward that throws or
// does not grad leaves nothing for a backward to use. An op without
// the mark gets no scratch, does no extra work, and replays as before; that
// covers every call that does not carry the mark, such as a call in a nested
// program.
template <int NArgs>
int64_t unit_seed_scratch(const KernelShape& shape) {
  if (!shape.unit_seed || shape.n_in < NArgs) return 0;
  int64_t t = 1;
  for (int k = 0; k < NArgs; ++k) {
    t += shape.in_len[k];
  }
  return t;
}
inline void unit_seed_clear(KernelCtx& ctx) {
  if (ctx.unit_seed & kCtxUnitSeed) ctx.scratch[0] = 0.0;
}
int64_t tail_count(const VarM& M) { return M.size(); }
int64_t tail_count(const VarV& v) { return v.size(); }
int64_t tail_count(const stan::math::var&) { return 1; }
int64_t tail_count(const std::vector<VarV>& xs) {
  int64_t n = 0;
  for (const auto& x : xs) n += x.size();
  return n;
}
// Grads the forward tape with a seed of 1 and stashes the adjoints of the
// arguments, which are in[0], in[1], ... in that order. Each argument must
// cover its slot exactly, as tail_scatter assumes; otherwise nothing is kept
// and the backward replays.
template <typename... Args>
void unit_seed_stash(KernelCtx& ctx, const stan::math::var& density,
                     const Args&... args) {
  // Only a forward that a unit-seed reverse sweep follows (the executor's
  // gradient()) uses the adjoints; any other forward would waste the grad.
  if (!(ctx.unit_seed & kCtxUnitSeed) || !ctx.eval_state ||
      !ctx.eval_state->unit_reverse_follows || ctx.eval_state->values_only ||
      ctx.eval_state->no_reverse)
    return;
  int k = 0;
  bool covers = true;
  ((covers = covers && tail_count(args) == ctx.in[k++].len), ...);
  if (!covers) return;
  stan::math::grad(density.vi_);
  double* s = ctx.scratch + 1;
  ((s = tail_stash(s, args)), ...);
  ctx.scratch[0] = 1.0;
}
// The backward's fast path: true when it added the stashed adjoints.
template <int NArgs>
bool unit_seed_bwd(KernelCtx& ctx) {
  if (!(ctx.unit_seed & kCtxUnitSeed) || ctx.scratch[0] != 1.0 ||
      ctx.out_adj != 1.0)
    return false;
  const double* s = ctx.scratch + 1;
  for (int k = 0; k < NArgs; ++k) {
    if (double* adj = ctx.in_adj[k].data)
      for (int64_t i = 0; i < ctx.in[k].len; ++i) adj[i] += s[i];
    s += ctx.in[k].len;
  }
  return true;
}

// finish_tail_density split across the sweeps: one tape per gradient, gradded
// in the FORWARD with a seed of 1, contracted in the backward. That is only
// bitwise for a density whose reverse sweep multiplies the output adjoint in
// once per operand -- the partials_propagator family. Densities that reduce
// through var arithmetic (wiener, the tail cdfs) round the two orders
// differently and stay on the two-tape form above, except for a seed of
// exactly 1, which needs no scaling (unit_seed_stash).
template <typename... Args>
[[gnu::always_inline]] inline double tail_density_fwd(
    KernelCtx& ctx, const stan::math::var& density, const Args&... args) {
  const double value = density.val();
  if (!values_only(ctx)) {
    stan::math::grad(density.vi_);
    double* s = ctx.scratch;
    ((s = tail_stash(s, args)), ...);
  }
  return value;
}

// Mirror of tail_density_fwd's layout: one partial per element of the first
// NArgs inputs, in slot order.
template <int NArgs>
void tail_density_bwd(KernelCtx& ctx) {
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
int64_t tail_density_scratch(const KernelShape& shape) {
  int64_t t = 0;
  for (int k = 0; k < NArgs && k < shape.n_in; ++k) {
    t += shape.in_len[k];
  }
  return t;
}

template <int NArgs>
sink recorded_tail_sink(KernelCtx& ctx) {
  sink s;
  int64_t offset = 0;
  for (int k = 0; k < NArgs; ++k) {
    s.buf[k] = ctx.scratch + offset;
    s.len[k] = ctx.in[k].len;
    offset += s.len[k];
  }
  s.connected = ctx.scratch + offset;
  return s;
}
template <int NArgs>
void recorded_tail_bwd(KernelCtx& ctx) {
  int64_t offset = 0;
  for (int k = 0; k < NArgs; ++k) offset += ctx.in[k].len;
  if (ctx.scratch[offset] != 0.0) {
    tail_density_bwd<NArgs>(ctx);
  } else if ((ctx.unit_seed & kCtxAdjOverwrite) != 0) {
    for (int k = 0; k < NArgs; ++k)
      if (ctx.in_adj[k].data)
        std::fill_n(ctx.in_adj[k].data, ctx.in[k].len, 0.0);
  }
}
template <int NArgs>
int64_t recorded_tail_scratch(const KernelShape& shape) {
  return tail_density_scratch<NArgs>(shape) + 1;
}

// ---- multi_normal_lpdf(y | mu, Sigma) -------------------------------------
// in = {y, mu, Sigma}; idata = {n}. Propto and per-argument activity follow
// the density convention: stan-math drops terms by argument type, so inactive
// arguments must stay double.
//
// These kernels take one y and one mu. A call with an array of either runs
// runtime/stdlib/matrix/multi_normal.stanfunctions or
// multi_normal_cholesky.stanfunctions instead, which factor the matrix once
// and solve every vector as one right-hand side.
enum MnKind { kMnCov, kMnChol };

// The vectors of a kernel argument, one per `width` values, and the call of
// f with all of them (an array) or with the first. The ordered densities
// read their cutpoints this way.
template <typename Scalar, typename Input>
std::vector<Eigen::Matrix<Scalar, Eigen::Dynamic, 1>> mvt_vectors(
    const Input& input, int64_t width, int64_t count) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  std::vector<Vector> result((size_t)count, Vector(width));
  for (int64_t k = 0; k < count; ++k)
    for (int64_t i = 0; i < width; ++i)
      result[(size_t)k](i) = input.data[k * width + i];
  return result;
}

template <typename Vectors, typename F>
decltype(auto) with_mvt_argument(Vectors& values, bool array, F&& f) {
  return array ? std::forward<F>(f)(values) : std::forward<F>(f)(values[0]);
}

// A call whose live lengths do not fit the shape that the fast paths need:
// Stan Math's function on the values, in double, raises its error in its
// order. Every such shape is one that Stan Math rejects. (A call with an
// array runs the stdlib, so it never reaches these kernels.)
template <MnKind Kind>
[[noreturn]] void mn_shape_error(const KernelCtx& ctx) {
  const int64_t n = vectorized_layout(ctx.idata, ctx.n_idata, 2).width;
  const int64_t cols = n > 0 ? ctx.in[2].len / n : 0;
  CMapV y(ctx.in[0].data, ctx.in[0].len), mu(ctx.in[1].data, ctx.in[1].len);
  CMapM sigma(ctx.in[2].data, n, cols);
  if constexpr (Kind == kMnChol)
    stan::math::multi_normal_cholesky_lpdf<false>(y, mu, sigma);
  else
    stan::math::multi_normal_lpdf<false>(y, mu, sigma);
  throw std::logic_error("multi_normal kernel: a shape that Stan Math accepts");
}

bool mn_single_shape(const KernelCtx& ctx) {
  if (ctx.n_in != 3 || ctx.out.len != 1) return false;
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 2);
  if (layout.is_array(0) || layout.is_array(1)) return false;
  const int64_t n = layout.width;
  return ctx.in[0].len == n && ctx.in[1].len == n && ctx.in[2].len == n * n;
}

// The single-vector overload in Stan Math's prim/prob/multi_normal_lpdf.hpp
// computes double partials before constructing its autodiff edges. Keep its
// validation and activity-specific arithmetic, depositing those partials in
// scratch instead of allocating three var operands and traversing their tape.
// In particular, active covariance uses an explicit inverse for the value;
// inactive covariance uses the solve. Substituting one for the other changes
// rounding. The shape gate proves the overload's three size comparisons.
double mn_single_fwd(KernelCtx& ctx) {
  static constexpr const char* function = "multi_normal_lpdf";
  const int64_t n = vectorized_layout(ctx.idata, ctx.n_idata, 2).width;
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 7u;
  const bool propto = mode.propto;
  const bool record = !values_only(ctx);
  CMapV y(ctx.in[0].data, n), mu(ctx.in[1].data, n);
  CMapM sigma(ctx.in[2].data, n, n);
  stan::math::check_positive(function, "Covariance matrix rows", sigma.rows());
  stan::math::check_finite(function, "Location parameter", mu);
  stan::math::check_not_nan(function, "Random variable", y);
  stan::math::check_symmetric(function, "Covariance matrix", sigma);
#ifdef STANLI_ACCELERATE
  // For an active covariance above the BLAS threshold, compute the inverse via
  // LAPACK dpotrf + dpotri when the matrix is well-conditioned enough that
  // Stan Math's LDLT check would also accept it; otherwise fall through to the
  // LDLT path for Stan Math's exact result and error message.
  if (!ctx.dyn_lengths && (mask & 4u) && !mode.elementwise &&
      n >= blas::thresholds().mn_cov_min_n && blas::active()) {
    MatD inverse = MatD::Zero(n, n);
    inverse.triangularView<Eigen::Lower>() =
        sigma.triangularView<Eigen::Lower>();
    if (blas::potrf_lower(n, inverse.data(), n) == 0) {
      double log_det = 0;
      for (int64_t i = 0; i < n; ++i) log_det += std::log(inverse(i, i));
      log_det *= 2;
      if (blas::potri_lower(n, inverse.data(), n) == 0) {
        inverse.triangularView<Eigen::StrictlyUpper>() = inverse.transpose();
        const double smax = sigma.cwiseAbs().maxCoeff();
        const double imax = inverse.cwiseAbs().maxCoeff();
        const double cond =
            (smax > 0.0 && imax > 0.0 && std::isfinite(smax) &&
             std::isfinite(imax))
                ? ((sigma / smax).norm() * (inverse / imax).norm()) *
                      (smax * imax)
                : std::numeric_limits<double>::infinity();
        const double cond_limit =
            1.0 / (1e4 * double(n) * std::numeric_limits<double>::epsilon());
        if (cond < cond_limit && std::isfinite(log_det)) {
          if (record) std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);
          double logp = 0.0;
          if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
          VecD difference = (y - mu).eval();
          VecD half(n);
          blas::gemv(false, n, n, 1.0, inverse.data(), n, difference.data(),
                     0.0, half.data());
          logp += -0.5 * log_det;
          if (record)
            MapM(ctx.scratch + 2 * n, n, n) +=
                0.5 * (half * half.transpose() - inverse);
          logp += -0.5 * stan::math::dot_product(difference, half);
          if (record && (mask & 1u)) Eigen::Map<VecD>(ctx.scratch, n) += -half;
          if (record && (mask & 2u))
            Eigen::Map<VecD>(ctx.scratch + n, n) += half;
          return logp;
        }
      }
    }
  }
#endif
  auto factor = stan::math::make_ldlt_factor(sigma);
  stan::math::check_ldlt_factor(function, "LDLT_Factor of covariance parameter",
                                factor);
  if (record) std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);

  double logp = 0.0;
  if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
  if (mask != 0 || !propto) {
    VecD half(n);
    VecD difference = (y - mu).eval();
    if (!(mask & 4u)) {
      half = stan::math::mdivide_left_ldlt(factor, difference);
      if (!propto) logp += -0.5 * stan::math::log_determinant_ldlt(factor);
    } else {
      MatD inverse =
          stan::math::mdivide_left_ldlt(factor, MatD::Identity(n, n));
      half.noalias() = inverse * difference;
      logp += -0.5 * stan::math::log_determinant_ldlt(factor);
      if (record)
        MapM(ctx.scratch + 2 * n, n, n) +=
            0.5 * (half * half.transpose() - inverse);
    }
    logp += -0.5 * stan::math::dot_product(difference, half);
    if (record && (mask & 1u)) Eigen::Map<VecD>(ctx.scratch, n) += -half;
    if (record && (mask & 2u)) Eigen::Map<VecD>(ctx.scratch + n, n) += half;
  }
  return logp;
}

void mn_fwd(KernelCtx& ctx) {
  if (!mn_single_shape(ctx)) mn_shape_error<kMnCov>(ctx);
  ctx.out.data[0] = mn_single_fwd(ctx);
}
void mn_bwd(KernelCtx& ctx) { tail_density_bwd<3>(ctx); }

// The single-vector overload of Stan Math's multi_normal_cholesky_lpdf
// (prim/prob/multi_normal_cholesky_lpdf.hpp) computes double partials and
// hands them to a partials_propagator, whose reverse sweep multiplies the
// output adjoint in once per operand. mnc_direct_fwd transcribes that
// overload for every activity mask and stores the partials in scratch with
// tail_density_fwd's layout, so tail_density_bwd gives the same bits as the
// tape. kMncSmall keeps the fixed-size N <= 2 copy, which must match the
// dynamic path bit for bit. kMncShapeError is a shape that Stan Math rejects.
enum MncPath { kMncShapeError, kMncDirect, kMncSmall };

inline MncPath mnc_path(uint8_t variant, const int* idata, int64_t n_idata,
                        int64_t n_in, int64_t len_y, int64_t len_mu,
                        int64_t len_l, int64_t len_out) {
  if (n_in != 3 || len_out != 1) return kMncShapeError;
  const VectorizedLayout layout = vectorized_layout(idata, n_idata, 2);
  if (layout.is_array(0) || layout.is_array(1)) return kMncShapeError;
  const int64_t n = layout.width;
  if (len_y != n || len_mu != n || len_l != n * n) return kMncShapeError;
  const unsigned mask = DensityMode::of(variant).active & 7u;
  if (n >= 1 && n <= 2 && mask != 0 && fixed_small_matrices()) return kMncSmall;
  return kMncDirect;
}

MncPath mnc_path(const KernelCtx& ctx) {
  return mnc_path(ctx.variant, ctx.idata, ctx.n_idata, ctx.n_in,
                  ctx.n_in == 3 ? ctx.in[0].len : -1,
                  ctx.n_in == 3 ? ctx.in[1].len : -1,
                  ctx.n_in == 3 ? ctx.in[2].len : -1, ctx.out.len);
}

// The pinned single-vector Stan Math overload's checks. That overload
// intentionally does not call check_cholesky_factor; changing its observable
// domain here would make the native and fallback paths disagree.
void mnc_checks(const CMapV& y, const CMapV& mu, const CMapM& L) {
  static constexpr const char* function = "multi_normal_cholesky_lpdf";
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "size of location parameter", mu.size());
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "rows of covariance parameter", L.rows());
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "columns of covariance parameter", L.cols());
  stan::math::check_finite(function, "Location parameter", mu);
  stan::math::check_not_nan(function, "Random variable", y);
}

// The overload's arithmetic in its order. A data L takes the two triangular
// solves; an active L takes the explicit inverse. The two round differently,
// so the choice follows the activity of L as Stan Math's does. The partials
// start at zero and are updated with -= and +=, as the propagator's are.
// scaled_diff feeds only the partials, so a value-only call skips it.
double mnc_direct_fwd(KernelCtx& ctx) {
  const int64_t n = vectorized_layout(ctx.idata, ctx.n_idata, 2).width;
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active & 7u;
  const bool propto = mode.propto;
  const bool record = !values_only(ctx);
  CMapV y(ctx.in[0].data, n), mu(ctx.in[1].data, n);
  CMapM L(ctx.in[2].data, n, n);
  mnc_checks(y, mu, L);
  if (n == 0) return 0.0;

  double logp(0.0);
  if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
  // include_summand<propto, T_y, T_loc, T_covar_elem>.
  if (propto && mask == 0) return logp;

#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && propto && !mode.elementwise && mask == 0x4u &&
      n >= blas::thresholds().tri_inverse_min_n && blas::active()) {
    VecD y_minus_mu = y - mu;
    MatD inv_L = MatD::Zero(n, n);
    inv_L.triangularView<Eigen::Lower>() = L.triangularView<Eigen::Lower>();
    // A zero on the diagonal: keep Stan Math's infinities and NaNs.
    if (blas::trtri_lower(n, inv_L.data(), n) != 0)
      inv_L = stan::math::mdivide_left_tri<Eigen::Lower>(L);
    VecD half_v = y_minus_mu;
    blas::trmv_lower(false, n, inv_L.data(), n, half_v.data());
    logp += stan::math::sum(stan::math::log(inv_L.diagonal()));
    if (record) {
      std::fill_n(ctx.scratch, 2 * n, 0.0);
      VecD scaled_diff_v = half_v;
      blas::trmv_lower(true, n, inv_L.data(), n, scaled_diff_v.data());
      MapM(ctx.scratch + 2 * n, n, n) =
          scaled_diff_v * half_v.transpose() - inv_L.transpose();
    }
    logp -= 0.5 * stan::math::sum(stan::math::dot_self(half_v));
    return logp;
  }
#endif

  if (record) std::fill_n(ctx.scratch, 2 * n + n * n, 0.0);

  Eigen::RowVectorXd half;
  VecD scaled_diff;
  VecD y_minus_mu = y - mu;
  if (!(mask & 4u)) {
    MatD L_val = L;
    half = stan::math::mdivide_left_tri<Eigen::Lower>(L_val, y_minus_mu)
               .transpose();
    if (record)
      scaled_diff =
          stan::math::mdivide_right_tri<Eigen::Lower>(half, L_val).transpose();
    if (!propto) logp -= stan::math::sum(stan::math::log(L_val.diagonal()));
  } else {
    MatD inv_L = stan::math::mdivide_left_tri<Eigen::Lower>(L);
    half = (inv_L.template triangularView<Eigen::Lower>() *
            y_minus_mu.template cast<double>())
               .transpose();
    logp += stan::math::sum(stan::math::log(inv_L.diagonal()));
    if (record) {
      scaled_diff =
          (half * inv_L.template triangularView<Eigen::Lower>()).transpose();
      MapM(ctx.scratch + 2 * n, n, n) += scaled_diff * half - inv_L.transpose();
    }
  }
  logp -= 0.5 * stan::math::sum(stan::math::dot_self(half));
  if (record && (mask & 1u)) Eigen::Map<VecD>(ctx.scratch, n) -= scaled_diff;
  if (record && (mask & 2u))
    Eigen::Map<VecD>(ctx.scratch + n, n) += scaled_diff;
  return logp;
}

template <int N>
double mnc_small_fwd(KernelCtx& ctx) {
  static constexpr const char* function = "multi_normal_cholesky_lpdf";
  const int64_t n = vectorized_layout(ctx.idata, ctx.n_idata, 2).width;
  const unsigned mask = density_mode(ctx).active & 7u;
  const bool propto = density_mode(ctx).propto;
  const bool record = !values_only(ctx);
  const FixM<N, 1> y = FixCMap<N, 1>(ctx.in[0].data, n, 1);
  const FixM<N, 1> mu = FixCMap<N, 1>(ctx.in[1].data, n, 1);
  const FixM<N, N> L = FixCMap<N, N>(ctx.in[2].data, n, n);
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "size of location parameter", mu.size());
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "rows of covariance parameter", L.rows());
  stan::math::check_size_match(function, "Size of random variable", y.size(),
                               "columns of covariance parameter", L.cols());
  stan::math::check_finite(function, "Location parameter", mu);
  stan::math::check_not_nan(function, "Random variable", y);

  double logp = 0.0;
  if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
  const FixM<N, 1> y_minus_mu = y - mu;
  Eigen::Matrix<double, 1, N> half;
  FixM<N, 1> scaled_diff;
  FixM<N, N> l_partial;
  if (!(mask & 4u)) {
    // Stan Math's mdivide_left_tri and mdivide_right_tri, as Eigen's
    // dynamic triangular solver computes them: it multiplies by the
    // reciprocal of each diagonal entry.
    const double r0 = 1.0 / L(0, 0);
    half(0) = y_minus_mu(0) * r0;
    if constexpr (N == 2) {
      const double r1 = 1.0 / L(1, 1);
      half(1) = (y_minus_mu(1) - half(0) * L(1, 0)) * r1;
      scaled_diff(1) = half(1) * r1;
      scaled_diff(0) = (half(0) - L(1, 0) * scaled_diff(1)) * r0;
    } else {
      scaled_diff(0) = half(0) * r0;
    }
    if (!propto) logp -= stan::math::sum(stan::math::log(L.diagonal()));
  } else {
    const FixM<N, N> inv_L = stan::math::mdivide_left_tri<Eigen::Lower>(L);
    half = (inv_L.template triangularView<Eigen::Lower>() * y_minus_mu)
               .transpose();
    if (record) {
      scaled_diff =
          (half * inv_L.template triangularView<Eigen::Lower>()).transpose();
      l_partial = scaled_diff * half - inv_L.transpose();
    }
    logp += stan::math::sum(stan::math::log(inv_L.diagonal()));
  }
  logp -= 0.5 * stan::math::sum(stan::math::dot_self(half));
  if (record) {
    FixMap<N, 1> py(ctx.scratch, n, 1), pmu(ctx.scratch + n, n, 1);
    FixMap<N, N> pl(ctx.scratch + 2 * n, n, n);
    py.setZero();
    pmu.setZero();
    pl.setZero();
    if (mask & 1u) py -= scaled_diff;
    if (mask & 2u) pmu += scaled_diff;
    if (mask & 4u) pl += l_partial;
  }
  return logp;
}

void mnc_fwd(KernelCtx& ctx) {
  switch (mnc_path(ctx)) {
    case kMncSmall:
      ctx.out.data[0] = vectorized_layout(ctx.idata, ctx.n_idata, 2).width == 1
                            ? mnc_small_fwd<1>(ctx)
                            : mnc_small_fwd<2>(ctx);
      return;
    case kMncDirect:
      ctx.out.data[0] = mnc_direct_fwd(ctx);
      return;
    default:
      mn_shape_error<kMnChol>(ctx);
  }
}

// ---- general matrix product: out = A * B ----------------------------------
// idata = {rows_a, cols_a, cols_b}; either side may carry adjoints.
// Dynamic lengths can give a matrix-vector product a live row count below
// idata[0]; the left operand then holds its live entries packed at the front.
int64_t gemm_rows(const KernelCtx& ctx, int64_t live) {
  return ctx.dyn_lengths ? live : ctx.idata[0];
}
#ifdef STANLI_ACCELERATE
inline bool buffers_overlap(const double* a, int64_t na, const double* b,
                            int64_t nb) {
  if (na <= 0 || nb <= 0 || a == nullptr || b == nullptr) return false;
  const auto a0 = reinterpret_cast<std::uintptr_t>(a);
  const auto a1 = a0 + static_cast<std::uintptr_t>(na) * sizeof(double);
  const auto b0 = reinterpret_cast<std::uintptr_t>(b);
  const auto b1 = b0 + static_cast<std::uintptr_t>(nb) * sizeof(double);
  return a0 < b1 && b0 < a1;
}
inline bool use_blas_gemm(int64_t ra, int64_t ca, int64_t cb) {
  return std::min({ra, ca, cb}) >= blas::thresholds().gemm_min_dim &&
         blas::active();
}
#endif
void gemm_fwd_dynamic(KernelCtx& ctx) {
  const int64_t ra = gemm_rows(ctx, ctx.out.len),
                ca = live_product_cols(ctx, 3), cb = ctx.idata[2];
#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && use_blas_gemm(ra, ca, cb) &&
      !buffers_overlap(ctx.out.data, ra * cb, ctx.in[0].data, ra * ca) &&
      !buffers_overlap(ctx.out.data, ra * cb, ctx.in[1].data, ca * cb)) {
    blas::gemm(false, false, ra, cb, ca, 1.0, ctx.in[0].data, ra,
               ctx.in[1].data, ca, 0.0, ctx.out.data, ra);
    return;
  }
#endif
  CMapM A(ctx.in[0].data, ra, ca);
  CMapM B(ctx.in[1].data, ca, cb);
  MapM(ctx.out.data, ra, cb) = A * B;
}
void gemm_bwd_dynamic(KernelCtx& ctx) {
  const int64_t ra = gemm_rows(ctx, ctx.out_adj_vec.len),
                ca = live_product_cols(ctx, 3), cb = ctx.idata[2];
#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && use_blas_gemm(ra, ca, cb)) {
    const double* dO = ctx.out_adj_vec.data;
    const bool ok0 =
        !ctx.in_adj[0].data ||
        (!buffers_overlap(ctx.in_adj[0].data, ra * ca, dO, ra * cb) &&
         !buffers_overlap(ctx.in_adj[0].data, ra * ca, ctx.in[1].data,
                          ca * cb));
    const bool ok1 =
        !ctx.in_adj[1].data ||
        (!buffers_overlap(ctx.in_adj[1].data, ca * cb, ctx.in[0].data,
                          ra * ca) &&
         !buffers_overlap(ctx.in_adj[1].data, ca * cb, dO, ra * cb));
    if (ok0 && ok1) {
      if (ctx.in_adj[0].data)
        blas::gemm(false, true, ra, ca, cb, 1.0, dO, ra, ctx.in[1].data, ca,
                   1.0, ctx.in_adj[0].data, ra);
      if (ctx.in_adj[1].data)
        blas::gemm(true, false, ca, cb, ra, 1.0, ctx.in[0].data, ra, dO, ra,
                   1.0, ctx.in_adj[1].data, ca);
      return;
    }
  }
#endif
  CMapM A(ctx.in[0].data, ra, ca);
  CMapM B(ctx.in[1].data, ca, cb);
  CMapM dO(ctx.out_adj_vec.data, ra, cb);
  const auto scalar_adjoint = dO.unaryExpr([](double value) { return value; });
  // The mixed Stan Math overloads consume Matrix<var>::adj_op() directly;
  // only the two-active-input overload evaluates that view into doubles.
  if (ctx.in_adj[0].data) {
    if (ctx.in_adj[1].data)
      MapM(ctx.in_adj[0].data, ra, ca) += dO * B.transpose();
    else
      MapM(ctx.in_adj[0].data, ra, ca) += scalar_adjoint * B.transpose();
  }
  if (ctx.in_adj[1].data) {
    if (ctx.in_adj[0].data)
      MapM(ctx.in_adj[1].data, ca, cb) += A.transpose() * dO;
    else
      MapM(ctx.in_adj[1].data, ca, cb) += A.transpose() * scalar_adjoint;
  }
}
template <int CB>
void gemm_fwd_2x2(KernelCtx& ctx) {
  const int64_t cb = ctx.idata[2];
  FixCMap<2, 2> A(ctx.in[0].data, 2, 2);
  FixCMap<2, CB> B(ctx.in[1].data, 2, cb);
  FixMap<2, CB>(ctx.out.data, 2, cb) = (A * B).eval() + FixM<2, CB>::Zero();
}
template <int CB>
void gemm_bwd_2x2(KernelCtx& ctx) {
  const int64_t cb = ctx.idata[2];
  FixCMap<2, 2> A(ctx.in[0].data, 2, 2);
  FixCMap<2, CB> B(ctx.in[1].data, 2, cb);
  FixCMap<2, CB> dO(ctx.out_adj_vec.data, 2, cb);
  const auto scalar_adjoint = dO.unaryExpr([](double value) { return value; });
  if (ctx.in_adj[0].data) {
    FixMap<2, 2> dA(ctx.in_adj[0].data, 2, 2);
    if (ctx.in_adj[1].data)
      dA += dO * B.transpose();
    else
      dA += scalar_adjoint * B.transpose();
  }
  if (ctx.in_adj[1].data) {
    FixMap<2, CB> dB(ctx.in_adj[1].data, 2, cb);
    if (ctx.in_adj[0].data)
      dB += A.transpose() * dO;
    else
      dB += A.transpose() * scalar_adjoint;
  }
}
bool gemm_is_2x2(const KernelCtx& ctx) {
  return fixed_small_matrices() && !ctx.dyn_lengths && ctx.idata[0] == 2 &&
         ctx.idata[1] == 2 && (ctx.idata[2] == 1 || ctx.idata[2] == 2);
}
void gemm_fwd(KernelCtx& ctx) {
  // A data X that pass_sparse_data_products compressed.
  if (ctx.udata != nullptr && sparse_gemm_forward(ctx)) return;
  if (!gemm_is_2x2(ctx)) return gemm_fwd_dynamic(ctx);
  ctx.idata[2] == 1 ? gemm_fwd_2x2<1>(ctx) : gemm_fwd_2x2<2>(ctx);
}
void gemm_bwd(KernelCtx& ctx) {
  if (ctx.udata != nullptr && sparse_gemm_backward(ctx)) return;
  if (!gemm_is_2x2(ctx)) return gemm_bwd_dynamic(ctx);
  ctx.idata[2] == 1 ? gemm_bwd_2x2<1>(ctx) : gemm_bwd_2x2<2>(ctx);
}

// ---- crossprod(A): out = A' * A ------------------------------------------
// idata = {rows, cols}; variant bit 0 records an autodiff result. Stan Math's
// double overload uses a symmetric rank update, while its reverse-mode
// overload computes the value as a general matrix product. Both groupings are
// observable, so forward-only evaluation takes the former and a gradient
// evaluation takes the latter, matching the overload CmdStan instantiates.
void crossprod_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  const CMapM a(ctx.in[0].data, rows, cols);
  if ((ctx.variant & 1u) && !values_only(ctx))
    MapM(ctx.out.data, cols, cols) = a.transpose() * a;
  else
    MapM(ctx.out.data, cols, cols) = stan::math::crossprod(a);
}
void crossprod_bwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  nary_bwd(ctx, [rows, cols](std::vector<VarV>& xs) {
    Eigen::Map<VarM> a(xs[0].data(), rows, cols);
    return stan::math::crossprod(a);
  });
}

// ---- multiply_lower_tri_self_transpose(L): out = tril(L) * tril(L)' -------
// idata = {rows, cols}; variant bit 0 records an autodiff result. The upper
// triangle is dropped, not read: a plain L * L' agrees only when L already
// has zeros above the diagonal, which a cholesky_factor_* parameter does and
// an ordinary matrix does not. As with crossprod the two stan-math overloads
// group the arithmetic differently -- the double one accumulates each entry
// as a dot product over the shared head of two columns, the reverse-mode one
// masks first and forms a triangular-times-dense product -- so a forward-only
// evaluation takes the former and a gradient evaluation the latter.
void mlt_self_transpose_fwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  const CMapM a(ctx.in[0].data, rows, cols);
  if ((ctx.variant & 1u) && !values_only(ctx)) {
    const MatD masked = a.triangularView<Eigen::Lower>();
    MapM(ctx.out.data, rows, rows) =
        masked.triangularView<Eigen::Lower>() * masked.transpose();
  } else {
    MapM(ctx.out.data, rows, rows) =
        stan::math::multiply_lower_tri_self_transpose(a);
  }
}
void mlt_self_transpose_bwd(KernelCtx& ctx) {
  const int64_t rows = ctx.idata[0], cols = ctx.idata[1];
  if (!ctx.in_adj[0].data || !rows || !cols) return;
  const CMapM a(ctx.in[0].data, rows, cols);
  const MatD masked = a.triangularView<Eigen::Lower>();
  // Match the existing weighted-sum tape's initially zero output adjoints,
  // then its triangular callback and final input scatter. In particular,
  // direct assignment of the seed would change negative-zero behavior.
  const MatD seed =
      (CMapM(ctx.out_adj_vec.data, rows, rows).array() + 0.0).matrix();
  MatD local = MatD::Zero(rows, cols);
  local += ((seed.transpose() + seed) * masked.triangularView<Eigen::Lower>())
               .triangularView<Eigen::Lower>();
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.in_adj[0].data[i] += local.data()[i];
}

// ---- normal_id_glm_lpdf(y | X, alpha, beta, sigma) ------------------------
// Preserve the established activity and broadcast overloads while recording
// Stan Math's analytical partials directly, without a temporary var tape.
double nid_glm_eval(KernelCtx& ctx) {
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const int64_t rows = layout.rows, cols = layout.cols;
  const DensityMode mode = density_mode(ctx);
  const bool propto = mode.propto;
  const bool y_var = mode.is_active(0);
  const bool x_var = mode.is_active(1);
  sink s;
  double* partials = ctx.scratch;
  for (int k = 0; k < 5; ++k) {
    if ((k == 0 && !y_var) || (k == 1 && !x_var)) continue;
    s.len[k] = ctx.in[k].len;
    if (!values_only(ctx)) {
      s.buf[k] = partials;
      partials += ctx.in[k].len;
    }
  }
  sink_scope active(s);
  const bool one_y = ctx.in[0].len == 1;
  CMapV yd(ctx.in[0].data, ctx.in[0].len);
  CMapM Xd(ctx.in[1].data, rows, cols);
  const auto Xv = as_rvar_matrix(ctx.in[1], rows, cols);
  const auto yv = as_rvar(ctx.in[0]);
  const auto alpha = as_rvar(ctx.in[2]);
  const auto beta = as_rvar(ctx.in[3]);
  const auto sigma = as_rvar(ctx.in[4]);
  const bool one_a = ctx.in[2].len == 1, one_s = ctx.in[4].len == 1;
  const bool sigma_data = propto && !mode.is_active(4);
  const bool others_data = propto && (mode.active & 0xfu) == 0;
  if (!values_only(ctx) && sigma_data)
    for (int k = others_data ? 2 : 4; k <= 4; ++k)
      if (s.buf[k]) std::fill_n(s.buf[k], ctx.in[k].len, 0.0);
  auto call = [&](const auto& y, const auto& x, const auto& a,
                  const auto& scale) {
    record_probability_call([&] {
      return propto
                 ? stan::math::normal_id_glm_lpdf<true>(y, x, a, beta, scale)
                 : stan::math::normal_id_glm_lpdf<false>(y, x, a, beta, scale);
    });
  };
  auto call_data_scale = [&](const auto& y, const auto& x, const auto& a,
                             const auto& b, const auto& scale) {
    record_probability_call([&] {
      return stan::math::normal_id_glm_lpdf<true>(y, x, a, b, scale);
    });
  };
  auto with_scale_data = [&](auto&& f) {
    if (one_s)
      f(ctx.in[4].data[0]);
    else
      f(CMapV(ctx.in[4].data, ctx.in[4].len));
  };
  auto dispatch = [&](const auto& y, const auto& x) {
    if (sigma_data) {
      with_scale_data([&](const auto& scale) {
        if (one_a)
          call_data_scale(y, x, alpha(0), beta, scale);
        else
          call_data_scale(y, x, alpha, beta, scale);
      });
    } else if (one_a && one_s) {
      call(y, x, alpha(0), sigma(0));
    } else if (one_a) {
      call(y, x, alpha(0), sigma);
    } else if (one_s) {
      call(y, x, alpha, sigma(0));
    } else {
      call(y, x, alpha, sigma);
    }
  };
  const bool row_x = layout.row_vector_design();
  auto pick_x = [&](const auto& y) {
    if (row_x) {
      if (x_var)
        dispatch(y, Xv.row(0));
      else
        dispatch(y, Xd.row(0));
    } else if (x_var) {
      dispatch(y, Xv);
    } else {
      dispatch(y, Xd);
    }
  };
  if (sigma_data && others_data) {
    const CMapV beta_data(ctx.in[3].data, ctx.in[3].len);
    auto all_data = [&](const auto& y, const auto& x) {
      with_scale_data([&](const auto& scale) {
        if (one_a)
          call_data_scale(y, x, ctx.in[2].data[0], beta_data, scale);
        else
          call_data_scale(y, x, CMapV(ctx.in[2].data, ctx.in[2].len), beta_data,
                          scale);
      });
    };
    auto pick_data_x = [&](const auto& y) {
      if (row_x)
        all_data(y, Xd.row(0));
      else
        all_data(y, Xd);
    };
    if (one_y)
      pick_data_x(ctx.in[0].data[0]);
    else
      pick_data_x(yd);
  } else if (y_var) {
    if (one_y)
      pick_x(yv(0));
    else
      pick_x(yv);
  } else if (one_y) {
    pick_x(ctx.in[0].data[0]);
  } else {
    pick_x(yd);
  }
  // The previous unit reverse accumulated each partial into an initially
  // positive-zero adjoint. Preserve that addition, including signed zero.
  if (!values_only(ctx))
    for (int k = 0; k < 5; ++k)
      if (s.buf[k])
        for (int64_t i = 0; i < s.len[k]; ++i) s.buf[k][i] = 0.0 + s.buf[k][i];
  return s.value;
}

int64_t nid_glm_scratch(const KernelShape& shape) {
  const DensityMode mode = density_mode(shape);
  int64_t n = shape.in_len[2] + shape.in_len[3] + shape.in_len[4];
  if (mode.is_active(0)) n += shape.in_len[0];
  if (mode.is_active(1)) n += shape.in_len[1];
  return n;
}

#ifdef STANLI_ACCELERATE
// normal_id_glm with data y (one per row) and a data design X, and an active
// beta: Stan Math's prim normal_id_glm_lpdf step for step, with X * beta and
// X' * mu_derivative from dgemv. The partials of alpha, beta and sigma go to
// scratch in nid_glm_eval's layout, so nid_glm_bwd reads them.
double nid_glm_blas_value(KernelCtx& ctx) {
  static constexpr const char* function = "normal_id_glm_lpdf";
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const int64_t rows = layout.rows, cols = layout.cols;
  const DensityMode mode = density_mode(ctx);
  const bool propto = mode.propto;
  const bool alpha_var = mode.is_active(2), sigma_var = mode.is_active(4);
  const int64_t na = ctx.in[2].len, ns = ctx.in[4].len;
  CMapV y(ctx.in[0].data, rows), beta(ctx.in[3].data, cols);
  CMapV alpha(ctx.in[2].data, na), sigma(ctx.in[4].data, ns);
  const double* x = ctx.in[1].data;
  if (ns == 1)
    stan::math::check_positive_finite(function, "Scale vector", sigma(0));
  else
    stan::math::check_positive_finite(function, "Scale vector", sigma);
  const bool record = !values_only(ctx);
  if (rows == 0 || ns == 0) {
    if (record) std::fill_n(ctx.scratch, na + cols + ns, 0.0);
    return 0;
  }

  double* d_alpha = nullptr;
  double* d_beta = nullptr;
  double* d_sigma = nullptr;
  if (record) {
    d_alpha = ctx.scratch;
    d_beta = d_alpha + na;
    d_sigma = d_beta + cols;
    std::fill_n(ctx.scratch, na + cols + ns, 0.0);
  }

  Eigen::ArrayXd y_scaled(rows);
  blas::gemv(false, rows, cols, 1.0, x, rows, beta.data(), 0.0,
             y_scaled.data());
  double y_scaled_sq_sum;
  const auto finish = [&](const auto& inv_sigma) {
    if (na == 1)
      y_scaled = (y.array() - y_scaled - alpha(0)) * inv_sigma;
    else
      y_scaled = (y.array() - y_scaled - alpha.array()) * inv_sigma;
    if (!record) {
      y_scaled_sq_sum = (y_scaled * y_scaled).sum();
      return;
    }
    const VecD mu_derivative = (inv_sigma * y_scaled).matrix();
    blas::gemv(true, rows, cols, 1.0, x, rows, mu_derivative.data(), 0.0,
               d_beta);
    if (alpha_var) {
      if (na == 1)
        d_alpha[0] = mu_derivative.sum();
      else
        Eigen::Map<VecD>(d_alpha, na) = mu_derivative;
    }
    if (sigma_var) {
      if constexpr (std::is_same_v<std::decay_t<decltype(inv_sigma)>, double>) {
        y_scaled_sq_sum = (y_scaled * y_scaled).sum();
        d_sigma[0] = (y_scaled_sq_sum - double(rows)) * inv_sigma;
      } else {
        const Eigen::ArrayXd y_scaled_sq = y_scaled * y_scaled;
        y_scaled_sq_sum = y_scaled_sq.sum();
        Eigen::Map<Eigen::ArrayXd>(d_sigma, ns) = (y_scaled_sq - 1) * inv_sigma;
      }
    } else {
      y_scaled_sq_sum = (y_scaled * y_scaled).sum();
    }
  };
  if (ns == 1)
    finish(1.0 / sigma(0));
  else
    finish((1.0 / sigma.array()).eval());

  if (!std::isfinite(y_scaled_sq_sum)) {
    stan::math::check_finite(function, "Vector of dependent variables", y);
    stan::math::check_finite(function, "Weight vector", beta);
    if (na == 1)
      stan::math::check_finite(function, "Intercept", alpha(0));
    else
      stan::math::check_finite(function, "Intercept", alpha);
    stan::math::check_finite(function, "Matrix of independent variables",
                             y_scaled_sq_sum);
  }
  double logp = 0.0;
  if (!propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * rows;
  if (!propto || sigma_var) {
    if (ns == 1)
      logp -= rows * std::log(sigma(0));
    else
      logp -= stan::math::sum(stan::math::log(sigma));
  }
  logp -= 0.5 * y_scaled_sq_sum;
  if (record)
    for (int64_t i = 0; i < na + cols + ns; ++i)
      ctx.scratch[i] = 0.0 + ctx.scratch[i];
  return logp;
}
#endif

void nid_glm_fwd(KernelCtx& ctx) {
#ifdef STANLI_ACCELERATE
  if (!ctx.dyn_lengths && ctx.n_in == 5) {
    const DensityMode mode = density_mode(ctx);
    const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
    const int64_t rows = layout.rows, cols = layout.cols;
    const int64_t na = ctx.in[2].len, ns = ctx.in[4].len;
    const blas::Thresholds& t = blas::thresholds();
    if (!mode.is_active(0) && !mode.is_active(1) && mode.is_active(3) &&
        !mode.elementwise && !layout.row_vector_design() &&
        ctx.in[0].len == rows && ctx.in[1].len == rows * cols &&
        ctx.in[3].len == cols && (na == 1 || na == rows) &&
        (ns == 1 || ns == rows) && rows >= t.glm_min_rows &&
        cols >= t.glm_min_cols && blas::active()) {
      ctx.out.data[0] = nid_glm_blas_value(ctx);
      return;
    }
  }
#endif
  ctx.out.data[0] = nid_glm_eval(ctx);
}

void nid_glm_bwd(KernelCtx& ctx) {
  const DensityMode mode = density_mode(ctx);
  const unsigned mask = mode.active;
  const double* s = ctx.scratch;
  const double w = ctx.out_adj;
  // Mirror of the forward's scratch layout: y's partials are present
  // exactly when y is active.
  if (mode.is_active(0)) {
    if (ctx.in_adj[0].data)
      for (int64_t i = 0; i < ctx.in[0].len; ++i)
        ctx.in_adj[0].data[i] += w * s[i];
    s += ctx.in[0].len;
  }
  if (mode.is_active(1)) {
    if (ctx.in_adj[1].data)
      for (int64_t i = 0; i < ctx.in[1].len; ++i)
        ctx.in_adj[1].data[i] += w * s[i];
    s += ctx.in[1].len;
  }
  for (int k = 2; k <= 4; ++k) {
    const bool active = (mask & (0x4u << (k - 2))) && ctx.in_adj[k].data;
    for (int64_t i = 0; i < ctx.in[k].len; ++i, ++s)
      if (active) ctx.in_adj[k].data[i] += w * *s;
  }
}

// ---- transpose ------------------------------------------------------------
// idata = {rows, cols} of the input; output is cols x rows, col-major.
void transpose_fwd(KernelCtx& ctx) {
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i)
      ctx.out.data[i * c + j] = ctx.in[0].data[j * r + i];
}
void transpose_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t r = ctx.idata[0], c = ctx.idata[1];
  for (int64_t j = 0; j < c; ++j)
    for (int64_t i = 0; i < r; ++i)
      ctx.in_adj[0].data[j * r + i] += ctx.out_adj_vec.data[i * c + j];
}

// ---- symmetric eigendecomposition ----------------------------------------
// idata = {n}. Values ascending, vectors as columns, matching Eigen's
// SelfAdjointEigenSolver, which is what stan-math uses.
//
// When both functions of one matrix run, pass_eigen_share
// (stanlir_passes.cpp) gives the first op an out2 for the half it otherwise
// keeps only in scratch, and makes the second op a reader: variant
// kEigFromPair, in = {A, vectors, values}. Outside values_only both forwards
// run the same statements on a copy of the same input, so the reader copies
// exactly the bytes its own solve would produce. Under values_only the reader
// solves as before and the owner writes no out2. The backwards are unchanged.
bool eigen_from_pair(const KernelCtx& ctx) {
  return (ctx.variant & kEigFromPair) != 0 && !values_only(ctx);
}

void eigvals_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  if (eigen_from_pair(ctx)) {
    std::copy_n(ctx.in[2].data, n, ctx.out.data);
    std::copy_n(ctx.in[1].data, n * n, ctx.scratch);
    return;
  }
  MatD a = CMapM(ctx.in[0].data, n, n);
  if (values_only(ctx)) {
    Eigen::Map<VecD>(ctx.out.data, n) = stan::math::eigenvalues_sym(a);
    return;
  }
  // Keep the decomposition that stan-math's reverse callback would retain.
  // The old backward rebuilt a nested var matrix and decomposed it again;
  // retaining the vectors makes the pullback the same two GEMMs with no
  // second eigensolve or tape.  Use stan-math's exact check spelling before
  // dropping to the Eigen solver its prim implementation wraps.
  stan::math::check_symmetric("eigenvalues_sym", "m", a);
  Eigen::SelfAdjointEigenSolver<MatD> solver(a);
  Eigen::Map<VecD>(ctx.out.data, n) = solver.eigenvalues();
  MapM(ctx.scratch, n, n) = solver.eigenvectors();
  if (ctx.out2.data) std::copy_n(ctx.scratch, n * n, ctx.out2.data);
}
void eigvals_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  CMapM eigenvecs(ctx.scratch, n, n);
  CMapV eigenvals_adj(ctx.out_adj_vec.data, n);
  // stan/math/rev/fun/eigenvalues_sym.hpp, in the same association order.
  MapM(ctx.in_adj[0].data, n, n) +=
      eigenvecs * eigenvals_adj.asDiagonal() * eigenvecs.transpose();
}
void eigvecs_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  if (eigen_from_pair(ctx)) {
    std::copy_n(ctx.in[1].data, n * n, ctx.out.data);
    std::copy_n(ctx.in[2].data, n, ctx.scratch);
    return;
  }
  MatD a = CMapM(ctx.in[0].data, n, n);
  // eigenvectors_sym's prim check deliberately names eigenvalues_sym; retain
  // that observable spelling together with its underlying full solver.
  stan::math::check_symmetric("eigenvalues_sym", "m", a);
  Eigen::SelfAdjointEigenSolver<MatD> solver(a);
  MapM(ctx.out.data, n, n) = solver.eigenvectors();
  if (!values_only(ctx)) {
    Eigen::Map<VecD>(ctx.scratch, n) = solver.eigenvalues();
    if (ctx.out2.data) std::copy_n(ctx.scratch, n, ctx.out2.data);
  }
}
void eigvecs_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const int64_t n = ctx.idata[0];
  if (n == 0) return;
  CMapM eigenvecs(ctx.out.data, n, n);
  CMapV eigenvals(ctx.scratch, n);
  CMapM eigenvecs_adj(ctx.out_adj_vec.data, n, n);
  // stan/math/rev/fun/eigenvectors_sym.hpp, expression for expression.
  // Off-diagonal repeated eigenvalues (diff == 0) are non-differentiable and
  // must propagate non-finite gradients matching Stan Math (kronecker_gp pt 2).
  Eigen::MatrixXd f = (1 / (eigenvals.rowwise().replicate(n).transpose() -
                            eigenvals.rowwise().replicate(n))
                               .array());
  f.diagonal().setZero();
  MapM(ctx.in_adj[0].data, n, n) +=
      eigenvecs * f.cwiseProduct(eigenvecs.transpose() * eigenvecs_adj) *
      eigenvecs.transpose();
}

int64_t eigvals_scratch(const KernelShape& shape) {
  const int64_t n = shape.idata[0];
  return n * n;
}

int64_t eigvecs_scratch(const KernelShape& shape) { return shape.idata[0]; }

// ---- ldlt_d(matrix): the D of Eigen's pivoted LDLT (stdlib_ldlt_d) -----
// in = {a}, idata = {rows}. A runtime/stdlib check reads it: values only.
void ldlt_d_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  Eigen::Map<VecD>(ctx.out.data, n) =
      stdlib_ldlt_d(CMapM(ctx.in[0].data, n, n));
}

// ---- tail densities: one nested var tape, no hand-written derivative ----
// Everything below binds its arguments as var, calls the unmodified
// stan-math template, grads, and scatters the adjoints back. Two
// consequences worth stating.
//
// It has no restriction on what the density does with its scalar type.
// The recorder computes in doubles and carries no tape, so a density that
// does arithmetic on the scalar (ordered_probit's
// `c_vec[i].coeff(0) - lambda_vec[i]`, wiener's `res *= 0.0`) cannot go
// through it at all. stan::math::var has every operator, so those work
// here. That is why this file, not densities.cpp, is where the tail goes.

// ---- the two the recorder cannot take ----------------------------------
// ordered_probit does `c_vec[i].coeff(0) - lambda_vec[i]` and wiener
// `res *= 0.0` on the scalar type. var has those operators; rvar
// deliberately does not (see recorder.hpp), so they live here.
// ordered_logistic/ordered_probit(y | lambda, c): the integer outcomes prefix
// idata and the shared vector-layout payload describes whether c is one
// cutpoint vector or an array containing one vector per observation.
enum OrderedKind { kOrderedLogistic, kOrderedProbit };
// Validate cutpoints and scalar location when y is empty for ordered_probit:
// Stan supports ordered_probit(array[] int | real, vector), whereas Stan Math's
// ordered_probit_lpmf sets N = size(lambda) and would index y[0] out of bounds
// for empty y with scalar lambda.
void validate_oprobit_empty_y(const KernelCtx& ctx,
                              const VectorizedLayout& layout) {
  static constexpr const char* fn = "ordered_probit";
  const int64_t width = layout.width;
  const int64_t cuts_count = layout.count[0];
  const bool cuts_array = layout.is_array(0);
  auto data_cuts = mvt_vectors<double>(ctx.in[1], width, cuts_count);
  with_mvt_argument(data_cuts, cuts_array, [&](const auto& cutpoints) {
    stan::math::check_nonzero_size(fn, "Cut-points", cutpoints);
    const int64_t c_l = stan::math::size_mvt(cutpoints);
    if (c_l > 1)
      stan::math::check_size_match(fn, "Length of location variables ", 1,
                                   "Number of cutpoint vectors ", c_l);
    stan::vector_seq_view<std::decay_t<decltype(cutpoints)>> c_vec(cutpoints);
    const int64_t k_dim = c_vec[0].size() + 1;
    stan::math::check_nonzero_size(fn, "First cutpoint set", c_vec[0]);
    for (int64_t i = 0; i < c_l; ++i) {
      stan::math::check_size_match(fn, "One cutpoint set", k_dim - 1,
                                   "First cutpoint set", c_vec[i].size());
      stan::math::check_ordered(fn, "Cut-points", c_vec[i]);
      if (k_dim > 2)
        stan::math::check_finite(fn, "Final cut point",
                                 c_vec[i].coeff(k_dim - 2));
      stan::math::check_finite(fn, "First cut point", c_vec[i].coeff(0));
    }
  });
  stan::math::check_finite(fn, "Location parameter", ctx.in[0].data[0]);
}

template <bool Grad, OrderedKind Kind>
double ordered_eval(KernelCtx& ctx) {
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 1);
  const int64_t N = layout.n_outcomes;
  const int64_t K = layout.width;
  const int64_t cuts_count = layout.count[0];
  const bool cuts_array = layout.is_array(0);
  const bool propto = density_mode(ctx).propto;
  if (N == 0 && ctx.in[0].len == 1) {
    if constexpr (Kind == kOrderedLogistic) {
      // Stan has no ordered_logistic(array[] int | real, ...) signature, so
      // len == 1 here is vector[1] lambda; match CmdStan's size check before
      // any cutpoint check or indexing of empty y.
      stan::math::check_size_match("ordered_logistic", "Integers", 0,
                                   "Locations", 1);
    }
    if constexpr (Grad) return 0.0;
    validate_oprobit_empty_y(ctx, layout);
    return 0.0;
  }
  std::vector<int> y(ctx.idata, ctx.idata + N);
  if constexpr (Kind == kOrderedLogistic) {
    if (propto && (density_mode(ctx).active & 0x3u) == 0) {
      if constexpr (Grad) return 0.0;
      Eigen::VectorXd location =
          Eigen::Map<const Eigen::VectorXd>(ctx.in[0].data, ctx.in[0].len);
      auto data_cuts = mvt_vectors<double>(ctx.in[1], K, cuts_count);
      double value = 0;
      with_mvt_argument(data_cuts, cuts_array, [&](const auto& cutpoints) {
        value = ctx.in[0].len == 1 ? stan::math::ordered_logistic_lpmf<true>(
                                         y, location(0), cutpoints)
                                   : stan::math::ordered_logistic_lpmf<true>(
                                         y, location, cutpoints);
      });
      return value;
    }
  }
  stan::math::nested_rev_autodiff nested;
  using stan::math::var;
  // ordered_probit does not condition its summands on propto or the scalar
  // activity type. Its forward needs only values; retain the original var
  // replay in backward so weighted adjoint arithmetic stays unchanged.
  using Scalar =
      std::conditional_t<!Grad && Kind == kOrderedProbit, double, var>;
  Eigen::Matrix<Scalar, -1, 1> lambda(ctx.in[0].len);
  for (int64_t i = 0; i < ctx.in[0].len; ++i) lambda(i) = ctx.in[0].data[i];
  auto cuts = mvt_vectors<Scalar>(ctx.in[1], K, cuts_count);
  Scalar out;
  const auto call = [&](const auto& location, const auto& cutpoints) {
    if constexpr (Kind == kOrderedLogistic)
      return propto ? stan::math::ordered_logistic_lpmf<true>(y, location,
                                                              cutpoints)
                    : stan::math::ordered_logistic_lpmf<false>(y, location,
                                                               cutpoints);
    else
      return propto
                 ? stan::math::ordered_probit_lpmf<true>(y, location, cutpoints)
                 : stan::math::ordered_probit_lpmf<false>(y, location,
                                                          cutpoints);
  };
  with_mvt_argument(cuts, cuts_array, [&](const auto& cutpoints) {
    out = ctx.in[0].len == 1 ? call(lambda(0), cutpoints)
                             : call(lambda, cutpoints);
  });
  if constexpr (!Grad && Kind == kOrderedProbit)
    return out;
  else
    return finish_tail_density<Grad>(ctx, out, lambda, cuts);
}

using WienerVar = stan::arena_t<VarV>;
unsigned wiener_activity(const KernelCtx& ctx) {
  return density_mode(ctx).active & 0x1fu;
}
int64_t wiener_extent(const KernelCtx& ctx) {
  int64_t n = 1;
  for (int k = 0; k < 5; ++k)
    if (ctx.in[k].len != 1) n = ctx.in[k].len;
  return n;
}
enum class WienerPass { Value, Partials, Seeded };
void wiener_check_beside_empty(const KernelCtx& ctx) {
  bool empty = false;
  for (int k = 0; k < 5; ++k) {
    if (ctx.in[k].len > 1) return;
    empty = empty || ctx.in[k].len == 0;
  }
  if (!empty) return;
  constexpr const char* fn = "wiener_lpdf";
  const auto value = [&](int k, auto check) {
    if (ctx.in[k].len == 1) check(ctx.in[k].data[0]);
  };
  namespace sm = stan::math;
  value(0, [](double y) { sm::check_positive(fn, "Random variable", y); });
  value(1, [](double a) {
    sm::check_positive_finite(fn, "Boundary separation", a);
  });
  value(2,
        [](double t) { sm::check_positive_finite(fn, "Nondecision time", t); });
  value(3, [](double w) { sm::check_bounded(fn, "A-priori bias", w, 0, 1); });
  value(4, [](double v) { sm::check_finite(fn, "Drift rate", v); });
}
// Every argument is a var, active or not: one instantiation for scalars and
// one for vectors instead of one per activity mask. Inactive partials are
// computed and dropped. With every argument of length 1 the density is called
// on scalars, as CmdStan does, so its error messages carry no index.
// Otherwise a length-1 argument is spread to the common length as one shared
// var: stan-math broadcasts scalars, not one-element vectors.
template <bool Scalar>
double wiener_run_as(KernelCtx& ctx, unsigned active, WienerPass pass) {
  stan::math::nested_rev_autodiff nested;
  using stan::math::var;
  using Arg = std::conditional_t<Scalar, var, WienerVar>;
  const int64_t n = wiener_extent(ctx);
  auto load = [&](int k) -> Arg {
    const double* d = ctx.in[k].data;
    if constexpr (Scalar) {
      return var(d[0]);
    } else {
      const bool spread = ctx.in[k].len == 1;
      const int64_t len = spread ? n : ctx.in[k].len;
      WienerVar v(len);
      if (spread)
        v.setConstant(var(d[0]));
      else
        for (int64_t i = 0; i < len; ++i) v(i) = d[i];
      return v;
    }
  };
  Arg args[5] = {load(0), load(1), load(2), load(3), load(4)};
  var out = stan::math::wiener_lpdf<false>(args[0], args[1], args[2], args[3],
                                           args[4]);
  const double value = out.val();
  if (pass == WienerPass::Value) return value;
  if (pass == WienerPass::Seeded) {
    var seeded = out * ctx.out_adj;
    stan::math::grad(seeded.vi_);
  } else {
    stan::math::grad(out.vi_);
  }
  auto adj = [&](int k, int64_t i) -> double {
    if constexpr (Scalar) {
      (void)i;
      return args[k].adj();
    } else {
      if (args[k].size() == 0) return 0.0;
      return args[k](ctx.in[k].len == 1 ? 0 : i).adj();
    }
  };
  double* stash = ctx.scratch;
  for (int k = 0; k < 5; ++k) {
    const int64_t len = ctx.in[k].len;
    const bool is_act = (active & (1u << k)) != 0;
    if (pass == WienerPass::Partials) {
      for (int64_t i = 0; i < len; ++i) stash[i] = is_act ? adj(k, i) : 0.0;
      stash += len;
    } else if (is_act && ctx.in_adj[k].data) {
      for (int64_t i = 0; i < len; ++i) ctx.in_adj[k].data[i] += adj(k, i);
    }
  }
  return value;
}
// The classic density and its partials in double (wiener_math.hpp), without
// a tape. False when Stan Math would throw, when an argument is empty or on
// the edge of its domain (beta = 0 or 1, y = inf), when the seed or the
// value or a partial is not finite: wiener_run_as then gives Stan Math's own
// message, value or NaN.
bool wiener_run_double(KernelCtx& ctx, unsigned active, WienerPass pass,
                       double* value) {
  // A non-finite seed: the tape's products (0 * inf) decide which entries
  // are NaN.
  if (pass == WienerPass::Seeded && !std::isfinite(ctx.out_adj)) return false;
  const int64_t n = wiener_extent(ctx);
  for (int k = 0; k < 5; ++k)
    if (ctx.in[k].len != 1 && ctx.in[k].len != n) return false;
  if (n == 0) return false;
  const auto at = [&](int k, int64_t i) {
    return ctx.in[k].data[ctx.in[k].len == 1 ? 0 : i];
  };
  for (int64_t i = 0; i < n; ++i) {
    const double y = at(0, i), a = at(1, i), t = at(2, i), b = at(3, i),
                 d = at(4, i);
    if (!(y > t && t > 0 && std::isfinite(y) && a > 0 && std::isfinite(a) &&
          b > 0 && b < 1 && std::isfinite(d)))
      return false;
  }
  double lp = 0.0;
  if (pass == WienerPass::Value) {
    for (int64_t i = 0; i < n; ++i)
      lp += wiener::wiener4_lpdf<false>(at(0, i), at(1, i), at(2, i), at(3, i),
                                        at(4, i), nullptr);
    if (!std::isfinite(lp)) return false;
    *value = lp;
    return true;
  }
  // Per-element partials, argument-major; a length-1 argument gets the sum
  // over elements, as its one shared var would.
  int64_t total = 0;
  for (int k = 0; k < 5; ++k) total += ctx.in[k].len;
  // The partials pass stashes them in scratch for wiener_bwd; the seeded
  // pass must leave that stash alone.
  std::vector<double> seeded;
  if (pass == WienerPass::Seeded) seeded.resize(total);
  double* sums = pass == WienerPass::Seeded ? seeded.data() : ctx.scratch;
  std::fill_n(sums, total, 0.0);
  double* base[5];
  for (int k = 0, off = 0; k < 5; off += (int)ctx.in[k].len, ++k)
    base[k] = sums + off;
  for (int64_t i = 0; i < n; ++i) {
    double g[5];
    lp += wiener::wiener4_lpdf<true>(at(0, i), at(1, i), at(2, i), at(3, i),
                                     at(4, i), g);
    for (int k = 0; k < 5; ++k) base[k][ctx.in[k].len == 1 ? 0 : i] += g[k];
  }
  bool finite = std::isfinite(lp);
  for (int64_t j = 0; finite && j < total; ++j) finite = std::isfinite(sums[j]);
  if (!finite) return false;
  for (int k = 0; k < 5; ++k) {
    const bool is_act = (active & (1u << k)) != 0;
    const int64_t len = ctx.in[k].len;
    if (pass == WienerPass::Partials) {
      if (!is_act) std::fill_n(base[k], len, 0.0);
    } else if (is_act && ctx.in_adj[k].data) {
      for (int64_t i = 0; i < len; ++i)
        ctx.in_adj[k].data[i] += ctx.out_adj * base[k][i];
    }
  }
  *value = lp;
  return true;
}
double wiener_run(KernelCtx& ctx, unsigned active, WienerPass pass) {
  double value;
  if (wiener_run_double(ctx, active, pass, &value)) return value;
  wiener_check_beside_empty(ctx);
  return wiener_extent(ctx) == 1 ? wiener_run_as<true>(ctx, active, pass)
                                 : wiener_run_as<false>(ctx, active, pass);
}

struct OrderedOut {
  double* lambda_buf;
  int64_t lambda_len;
  double* cut_buf;
  int64_t cut_len;
  double* connected;
  double* value;
};

void zero_ordered(const OrderedOut& o) {
  *o.value = 0.0;
  if (o.lambda_buf) {
    std::fill_n(o.lambda_buf, static_cast<std::size_t>(o.lambda_len), 0.0);
    std::fill_n(o.cut_buf, static_cast<std::size_t>(o.cut_len), 0.0);
    *o.connected = 0.0;
  }
}

// The fewest observations in a chunk of ordered_logistic_loop that take
// their exps and log1ps from block_spans.hpp (ordered_chunk_spans); a
// shorter chunk (N alone decides) keeps one libm call per element. On an
// i9-13900K, with 7 classes in random order, a call of N observations took
// per observation 151 ns with libm against 155 with spans at N = 2, 94
// against 94 at 4, 62 against 58 at 8 and 34 against 25 at 64.
constexpr int64_t kOrderedSpanMin = 8;

// ordered_logistic_loop's chunk of observations [base, end), at most 64,
// with its exps in one exp_span call and its log1ps in one log1p_span call
// (block_spans.hpp). Returns the chunk's log probability. Whichever branch
// the per-element loop takes, e1 = exp(-|cut1|) and e2 = exp(-|cut2|) (it
// forms one of them as the other times ediff only to save a libm call), so
// every observation's two exp arguments are gathered without a branch: an
// end class reads the one cutpoint it has twice and uses one result. Only
// the last loop branches on the class, as the per-element loop does once,
// so outcomes in no predictable order cost no more mispredicted branches.
// Every e1 and e2 lies in [0, 1], where log1p_span is fastest.
template <bool NeedGrad, bool ScalarY>
[[gnu::noinline]] double ordered_chunk_spans(
    const double* __restrict loc, const int* __restrict y, int64_t base,
    int64_t end, const double* __restrict cut, int64_t n_cuts,
    const double* __restrict log1m_exp_diff,
    const double* __restrict ediff_ratio, double* __restrict d_loc,
    double* __restrict dst_cuts) {
  const int n_classes = static_cast<int>(n_cuts) + 1;
  const int64_t m = end - base;
  // e1's argument at [0, m), e2's at [m, 2m).
  alignas(64) double xs[128], es[128], ls[128];
  for (int64_t j = 0; j < m; ++j) {
    const int64_t c = ScalarY ? y[0] : y[base + j];
    const double li = loc[base + j];
    xs[j] = -std::fabs(li - cut[std::min<int64_t>(c - 1, n_cuts - 1)]);
    xs[m + j] = -std::fabs(li - cut[std::max<int64_t>(c - 2, 0)]);
  }
  block_math::exp_span(xs, es, 2 * m);
  block_math::log1p_span(es, ls, 2 * m);
  double lp_blk = 0.0;
  for (int64_t j = 0; j < m; ++j) {
    const int64_t i = base + j;
    const int c = ScalarY ? y[0] : y[i];
    const double li = loc[i];
    const double e1 = es[j], e2 = es[m + j];
    if (c == 1) {
      const double cut1 = li - cut[0];
      lp_blk += (cut1 > 0.0 ? -cut1 : 0.0) - ls[j];
      if constexpr (NeedGrad) {
        const double d2 = (cut1 > 0.0 ? 1.0 : e1) / (1.0 + e1);
        d_loc[i] = -d2;
        dst_cuts[0] += d2;
      }
    } else if (c == n_classes) {
      const double cut2 = li - cut[n_cuts - 1];
      lp_blk += (cut2 <= 0.0 ? cut2 : 0.0) - ls[m + j];
      if constexpr (NeedGrad) {
        const double inv2 = (cut2 > 0.0 ? e2 : 1.0) / (1.0 + e2);
        d_loc[i] = inv2;
        dst_cuts[n_cuts - 1] -= inv2;
      }
    } else {
      const int64_t k = static_cast<int64_t>(c - 2);
      const double cut1 = li - cut[c - 1];
      const double cut2 = li - cut[c - 2];
      const double m_lin = cut1 >= 0.0 ? -cut1 : (cut2 <= 0.0 ? cut2 : 0.0);
      lp_blk += (m_lin - ls[m + j]) + log1m_exp_diff[k] - ls[j];
      if constexpr (NeedGrad) {
        const double inv1_pos = (cut1 > 0.0 ? 1.0 : e1) / (1.0 + e1);
        const double inv2 = (cut2 > 0.0 ? e2 : 1.0) / (1.0 + e2);
        const double r = ediff_ratio[k];
        const double d1 = inv2 + r;
        const double d2 = inv1_pos + r;
        d_loc[i] = inv2 - inv1_pos;
        dst_cuts[c - 1] += d2;
        dst_cuts[c - 2] -= d1;
      }
    }
  }
  return lp_blk;
}

template <bool NeedGrad, bool UseComp, bool ScalarY>
double ordered_logistic_loop(
    const double* __restrict loc, const int* __restrict y, int64_t N,
    const double* __restrict cut, int64_t n_cuts,
    const double* __restrict log1m_exp_diff, const double* __restrict ediff_tbl,
    const double* __restrict ediff_ratio, double* __restrict d_loc,
    double* __restrict cut_sum, double* __restrict cut_err,
    double* __restrict cut_chunk) {
  const int n_classes = static_cast<int>(n_cuts) + 1;
  double logp_sum = 0.0;
  double logp_err = 0.0;
  constexpr int64_t kChunk = 64;
  for (int64_t base = 0; base < N; base += kChunk) {
    const int64_t end = std::min(base + kChunk, N);
    double lp_blk = 0.0;
    if constexpr (NeedGrad && UseComp) {
      std::fill_n(cut_chunk, static_cast<std::size_t>(n_cuts), 0.0);
    }
    double* __restrict dst_cuts = (NeedGrad && UseComp) ? cut_chunk : cut_sum;
    if (end - base >= kOrderedSpanMin) {
      lp_blk = ordered_chunk_spans<NeedGrad, ScalarY>(
          loc, y, base, end, cut, n_cuts, log1m_exp_diff, ediff_ratio, d_loc,
          dst_cuts);
    } else {
      for (int64_t i = base; i < end; ++i) {
        const int c = ScalarY ? y[0] : y[i];
        const double li = loc[i];
        if (c == 1) {
          const double cut1 = li - cut[0];
          const double e1 = std::exp(-std::fabs(cut1));
          lp_blk += (cut1 > 0.0 ? -cut1 : 0.0) - std::log1p(e1);
          if constexpr (NeedGrad) {
            const double d2 = (cut1 > 0.0 ? 1.0 : e1) / (1.0 + e1);
            d_loc[i] = -d2;
            dst_cuts[0] += d2;
          }
        } else if (c == n_classes) {
          const double cut2 = li - cut[n_cuts - 1];
          const double e2 = std::exp(-std::fabs(cut2));
          lp_blk += (cut2 <= 0.0 ? cut2 : 0.0) - std::log1p(e2);
          if constexpr (NeedGrad) {
            const double inv2 = (cut2 > 0.0 ? e2 : 1.0) / (1.0 + e2);
            d_loc[i] = inv2;
            dst_cuts[n_cuts - 1] -= inv2;
          }
        } else {
          const int64_t k = static_cast<int64_t>(c - 2);
          const double cut1 = li - cut[c - 1];
          const double cut2 = li - cut[c - 2];
          double e1, e2, m_lin;
          if (cut1 >= 0.0) {
            e1 = std::exp(-cut1);
            e2 = e1 * ediff_tbl[k];
            m_lin = -cut1;
          } else if (cut2 <= 0.0) {
            e2 = std::exp(cut2);
            e1 = e2 * ediff_tbl[k];
            m_lin = cut2;
          } else {
            e1 = std::exp(cut1);
            e2 = std::exp(-cut2);
            m_lin = 0.0;
          }
          lp_blk +=
              (m_lin - std::log1p(e2)) + log1m_exp_diff[k] - std::log1p(e1);
          if constexpr (NeedGrad) {
            const double inv1_pos = (cut1 > 0.0 ? 1.0 : e1) / (1.0 + e1);
            const double inv2 = (cut2 > 0.0 ? e2 : 1.0) / (1.0 + e2);
            const double r = ediff_ratio[k];
            const double d1 = inv2 + r;
            const double d2 = inv1_pos + r;
            d_loc[i] = inv2 - inv1_pos;
            dst_cuts[c - 1] += d2;
            dst_cuts[c - 2] -= d1;
          }
        }
      }
    }
    if constexpr (UseComp) {
      two_sum_finite_into(logp_sum, lp_blk, logp_err);
      if constexpr (NeedGrad) {
        for (int64_t k = 0; k < n_cuts; ++k) {
          two_sum_finite_into(cut_sum[k], cut_chunk[k], cut_err[k]);
        }
      }
    } else {
      logp_sum += lp_blk;
    }
  }
  if constexpr (UseComp) {
    return std::isfinite(logp_sum) ? (logp_sum + logp_err) : logp_sum;
  }
  return logp_sum;
}

double ordered_logistic_core_with_bufs(
    const double* loc, const int* y, int64_t N, bool scalar_y,
    const double* cut, int64_t n_cuts, double* d_loc, double* d_cuts,
    double* log1m_exp_diff, double* ediff_tbl, double* ediff_ratio,
    double* cut_sum, double* cut_err, double* cut_chunk) {
  const bool need_grad = d_loc != nullptr;
  constexpr double kNegLn2 = -0.693147180559945309417232121458176568;
  for (int64_t k = 0; k < n_cuts - 1; ++k) {
    const double diff = cut[k] - cut[k + 1];
    if (diff > kNegLn2) {
      const double em1 = std::expm1(diff);
      log1m_exp_diff[k] = std::log(-em1);
      ediff_tbl[k] = 1.0 + em1;
      ediff_ratio[k] = -(1.0 + em1) / em1;
    } else {
      const double ediff = std::exp(diff);
      log1m_exp_diff[k] = std::log1p(-ediff);
      ediff_tbl[k] = ediff;
      ediff_ratio[k] = ediff / (1.0 - ediff);
    }
  }
  const bool use_comp = N > kPairwiseBlock;
  if (need_grad) {
    std::fill_n(cut_sum, static_cast<std::size_t>(n_cuts), 0.0);
    if (use_comp) std::fill_n(cut_err, static_cast<std::size_t>(n_cuts), 0.0);
  }
  auto dispatch_scalar = [&](auto ng, auto uc) {
    if (scalar_y) {
      return ordered_logistic_loop<ng, uc, true>(
          loc, y, N, cut, n_cuts, log1m_exp_diff, ediff_tbl, ediff_ratio, d_loc,
          cut_sum, cut_err, cut_chunk);
    }
    return ordered_logistic_loop<ng, uc, false>(
        loc, y, N, cut, n_cuts, log1m_exp_diff, ediff_tbl, ediff_ratio, d_loc,
        cut_sum, cut_err, cut_chunk);
  };
  double logp = 0.0;
  if (need_grad) {
    logp = use_comp ? dispatch_scalar(std::true_type{}, std::true_type{})
                    : dispatch_scalar(std::true_type{}, std::false_type{});
    for (int64_t k = 0; k < n_cuts; ++k) {
      d_cuts[k] = (use_comp && std::isfinite(cut_sum[k]))
                      ? (cut_sum[k] + cut_err[k])
                      : cut_sum[k];
    }
  } else {
    logp = use_comp ? dispatch_scalar(std::false_type{}, std::true_type{})
                    : dispatch_scalar(std::false_type{}, std::false_type{});
  }
  return logp;
}

// Single-pass ordered-logistic log-PMF and gradient core shared by
// ordered_logistic_lpmf_fused and olglm_fwd. Precomputes the n_cuts - 1
// interior cutpoint terms once using std::expm1 whenever diff > -ln(2)
// (matching log1m_exp so close cutpoints avoid cancellation), reuses
// exp(cut[k] - cut[k+1]) to halve exp calls on same-sign interior terms,
// computes d_loc directly from inv_logit terms, and accumulates logp / d_cuts
// with chunk-compensated summation for N > kPairwiseBlock. Each chunk of 64
// observations (of at least kOrderedSpanMin) takes its exps in one exp_span
// call and its log1ps in one log1p_span call (block_spans.hpp).
double ordered_logistic_core(const double* loc, const int* y, int64_t N,
                             bool scalar_y, const double* cut, int64_t n_cuts,
                             double* d_loc, double* d_cuts,
                             ScratchArena* arena = nullptr) {
  if (n_cuts == 0) {
    if (d_loc != nullptr) std::fill_n(d_loc, static_cast<std::size_t>(N), 0.0);
    return 0.0;
  }
  ScratchMark scratch(arena);
  const auto nc = static_cast<std::size_t>(n_cuts);
  double* log1m_exp_diff = scratch.alloc<double>(nc);
  double* ediff_tbl = scratch.alloc<double>(nc);
  double* ediff_ratio = scratch.alloc<double>(nc);
  double* cut_sum = d_loc != nullptr ? scratch.alloc<double>(nc) : nullptr;
  double* cut_err = d_loc != nullptr ? scratch.alloc<double>(nc) : nullptr;
  double* cut_chunk = d_loc != nullptr ? scratch.alloc<double>(nc) : nullptr;
  return ordered_logistic_core_with_bufs(
      loc, y, N, scalar_y, cut, n_cuts, d_loc, d_cuts, log1m_exp_diff,
      ediff_tbl, ediff_ratio, cut_sum, cut_err, cut_chunk);
}
void ordered_logistic_lpmf_fused(KernelCtx& ctx,
                                 const VectorizedLayout& layout) {
  static constexpr const char* function = "ordered_logistic";
  const int64_t n = layout.n_outcomes;
  const int* y = ctx.idata;
  const int64_t L = ctx.in[0].len, C = ctx.in[1].len;
  const double* lambda = ctx.in[0].data;
  const double* cut = ctx.in[1].data;
  OrderedOut o{ctx.scratch,         L,           ctx.scratch + L, C,
               ctx.scratch + L + C, ctx.out.data};
  const bool scalar_lambda = L == 1;
  if (n == 0 && scalar_lambda)
    stan::math::check_size_match(function, "Integers", 0, "Locations", 1);
  const Eigen::Map<const Eigen::ArrayXd> lambda_vec(lambda, L);
  const auto yvec = [&] { return std::vector<int>(y, y + n); };
  const auto cut_vec = [&] {
    return Eigen::Map<const Eigen::VectorXd>(cut, C);
  };
  const auto check_lambda = [&] {
    if (scalar_lambda)
      stan::math::check_finite(function, "Location parameter", lambda[0]);
    else
      stan::math::check_finite(function, "Location parameter", lambda_vec);
  };
  if (!scalar_lambda && n != L)
    stan::math::check_consistent_sizes(function, "Integers", yvec(),
                                       "Locations", lambda_vec);
  const bool lambda_ok =
      scalar_lambda ? std::isfinite(lambda[0]) : lambda_vec.isFinite().all();
  if (!lambda_ok) check_lambda();
  if (L == 0) {
    zero_ordered(o);
    return;
  }
  const int K = static_cast<int>(C) + 1;
  bool y_ok = true;
  for (int64_t i = 0; i < n; ++i) y_ok = y_ok && y[i] >= 1 && y[i] <= K;
  if (!y_ok)
    stan::math::check_bounded(function, "Random variable", yvec(), 1, K);
  bool cuts_ok = true;
  for (int64_t i = 1; i < C; ++i) cuts_ok = cuts_ok && cut[i] > cut[i - 1];
  if (C >= 1) cuts_ok = cuts_ok && std::isfinite(cut[0]);
  if (C >= 2) cuts_ok = cuts_ok && std::isfinite(cut[C - 1]);
  if (!cuts_ok) {
    stan::math::check_ordered(function, "Cut-points", cut_vec());
    if (K > 1) {
      if (K > 2)
        stan::math::check_finite(function, "Final cut-point", cut[K - 2]);
      stan::math::check_finite(function, "First cut-point", cut[0]);
    }
  }
  if (n != (scalar_lambda ? 1 : L))
    stan::math::check_size_match(function, "Integers", n, "Locations", L);
  const int64_t N = scalar_lambda ? 1 : L;
  const bool need_grad = !values_only(ctx) && ctx.scratch != nullptr;
  *o.value =
      ordered_logistic_core(lambda, y, N, /*scalar_y=*/false, cut, C,
                            need_grad ? o.lambda_buf : nullptr,
                            need_grad ? o.cut_buf : nullptr, ctx_scratch(ctx));
  if (need_grad) *o.connected = 1.0;
}

void ologistic_fwd(KernelCtx& ctx) {
  // Arrays of cutpoint vectors retain the general nested-tape path. For a
  // shared cutpoint vector, the fused kernel writes its partials straight to
  // scratch; no autodiff tape or second density evaluation is needed.
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 1);
  if (layout.is_array(0) ||
      (density_mode(ctx).propto && (density_mode(ctx).active & 0x3u) == 0)) {
    ctx.out.data[0] = ordered_eval<false, kOrderedLogistic>(ctx);
    return;
  }
  ordered_logistic_lpmf_fused(ctx, layout);
}
void ologistic_bwd(KernelCtx& ctx) {
  if (vectorized_layout(ctx.idata, ctx.n_idata, 1).is_array(0)) {
    ordered_eval<true, kOrderedLogistic>(ctx);
    return;
  }
  recorded_tail_bwd<2>(ctx);
}
// Shared-vector validation follows prim/prob/ordered_probit_lpmf.hpp.
// Called only when the zero-alloc fast path rejects an input.
[[gnu::noinline]] void oprobit_validate_slow(const KernelCtx& ctx,
                                             const VectorizedLayout& layout) {
  const int64_t n = ctx.in[0].len, width = ctx.in[1].len;
  const std::vector<int> outcomes(layout.outcomes,
                                  layout.outcomes + layout.n_outcomes);
  const CMapV cuts(ctx.in[1].data, width), locations(ctx.in[0].data, n);
  constexpr const char* fn = "ordered_probit";
  stan::math::check_nonzero_size(fn, "Cut-points", cuts);
  if (n == 1)
    stan::math::check_consistent_sizes(fn, "Integers", outcomes, "Locations",
                                       locations(0));
  else
    stan::math::check_consistent_sizes(fn, "Integers", outcomes, "Locations",
                                       locations);
  stan::math::check_bounded(fn, "Random variable", outcomes, 1, width + 1);
  stan::math::check_nonzero_size(fn, "First cutpoint set", cuts);
  stan::math::check_ordered(fn, "Cut-points", cuts);
  if (width > 1)
    stan::math::check_finite(fn, "Final cut point", cuts(width - 1));
  stan::math::check_finite(fn, "First cut point", cuts(0));
  if (n == 1)
    stan::math::check_finite(fn, "Location parameter", locations(0));
  else
    stan::math::check_finite(fn, "Location parameter", locations);
}
// For shared cutpoints retain the primitive CDF partials and log-difference
// denominators. The weighted reverse follows rev/fun/log_diff_exp.hpp before
// multiplying the CDF partial, preserving its division/rounding order.
bool oprobit_shared(const KernelCtx& ctx) {
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 1);
  return !layout.is_array(0) && ctx.in[0].len > 0 &&
         layout.width == ctx.in[1].len;
}
void oprobit_fwd(KernelCtx& ctx) {
  if (!oprobit_shared(ctx)) {
    ctx.out.data[0] = ordered_eval<false, kOrderedProbit>(ctx);
    return;
  }
  const int64_t n = ctx.in[0].len, width = ctx.in[1].len;
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 1);
  if (layout.n_outcomes == 0 && n == 1) {
    validate_oprobit_empty_y(ctx, layout);
    ctx.out.data[0] = 0.0;
    return;
  }
  const double* locs = ctx.in[0].data;
  const double* cut = ctx.in[1].data;
  bool ok = width > 0 && layout.n_outcomes > 0 &&
            (n == 1 || layout.n_outcomes == n || layout.n_outcomes == 1);
  if (ok) {
    const int max_y = static_cast<int>(width) + 1;
    for (int64_t i = 0; i < layout.n_outcomes; ++i)
      ok = ok && layout.outcomes[i] >= 1 && layout.outcomes[i] <= max_y;
    for (int64_t k = 1; k < width; ++k) ok = ok && (cut[k] > cut[k - 1]);
    if (width > 1) ok = ok && std::isfinite(cut[width - 1]);
    ok = ok && std::isfinite(cut[0]);
    for (int64_t i = 0; i < n; ++i) ok = ok && std::isfinite(locs[i]);
  }
  if (!ok) oprobit_validate_slow(ctx, layout);
  if (layout.n_outcomes == 0) {
    ctx.out.data[0] = 0.0;
    return;
  }
  const bool need_grad = !values_only(ctx) && ctx.scratch != nullptr;
  const bool scalar_y = layout.n_outcomes == 1;
  // The cumulative probabilities, a chunk of elements at a time, from
  // std_normal_lcdf.hpp (Stan Math's value and dncdf derivative).
  constexpr int64_t kChunk = 64;
  double xs[2 * kChunk], vs[2 * kChunk], ds[2 * kChunk];
  double value = 0;
  for (int64_t i0 = 0; i0 < n; i0 += kChunk) {
    const int64_t i1 = std::min(n, i0 + kChunk);
    int64_t m = 0;
    for (int64_t i = i0; i < i1; ++i) {
      const int outcome = scalar_y ? layout.outcomes[0] : layout.outcomes[i];
      const double location = locs[i];
      if (outcome == 1) {
        xs[m++] = cut[0] - location;
      } else if (outcome == width + 1) {
        xs[m++] = location - cut[width - 1];
      } else {
        xs[m++] = cut[outcome - 1] - location;
        xs[m++] = cut[outcome - 2] - location;
      }
    }
    for (int64_t k = 0; k < m; ++k)
      vs[k] = std_normal_lcdf_val_deriv(xs[k], need_grad ? ds + k : nullptr);
    m = 0;
    for (int64_t i = i0; i < i1; ++i) {
      double* state = need_grad ? (ctx.scratch + 4 * i) : nullptr;
      const int outcome = scalar_y ? layout.outcomes[0] : layout.outcomes[i];
      if (outcome == 1 || outcome == width + 1) {
        value += vs[m];
        if (state) state[0] = ds[m];
        ++m;
        continue;
      }
      const double upper = vs[m], lower = vs[m + 1];
      value += stan::math::log_diff_exp(upper, lower);
      if (state) {
        state[0] = ds[m];
        state[1] = ds[m + 1];
        state[2] = std::expm1(lower - upper);
        state[3] = std::expm1(upper - lower);
      }
      m += 2;
    }
  }
  ctx.out.data[0] = value;
}
void oprobit_bwd(KernelCtx& ctx) {
  if (!oprobit_shared(ctx)) {
    ordered_eval<true, kOrderedProbit>(ctx);
    return;
  }
  const int64_t n = ctx.in[0].len, width = ctx.in[1].len;
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 1);
  if (layout.n_outcomes == 0) return;
  const bool scalar_y = layout.n_outcomes == 1;
  double* locations = ctx.scratch + 4 * n;
  double* cuts = locations + n;
  std::fill_n(locations, n + width, 0.0);
  for (int64_t i = n; i-- > 0;) {
    const double* state = ctx.scratch + 4 * i;
    const int outcome = scalar_y ? layout.outcomes[0] : layout.outcomes[i];
    if (outcome == 1) {
      const double g = 0.0 + ctx.out_adj * state[0];
      cuts[0] += g;
      locations[i] -= g;
    } else if (outcome == width + 1) {
      const double g = 0.0 + ctx.out_adj * state[0];
      locations[i] += g;
      cuts[width - 1] -= g;
    } else {
      const double lower = 0.0 + (0.0 - ctx.out_adj / state[3]) * state[1];
      const double upper = 0.0 + (0.0 - ctx.out_adj / state[2]) * state[0];
      cuts[outcome - 2] += lower;
      locations[i] -= lower;
      cuts[outcome - 1] += upper;
      locations[i] -= upper;
    }
  }
  // Match the replay's final scatter, including aliased caller edges.
  if (ctx.in_adj[0].data)
    for (int64_t i = 0; i < n; ++i) ctx.in_adj[0].data[i] += locations[i];
  if (ctx.in_adj[1].data)
    for (int64_t i = 0; i < width; ++i) ctx.in_adj[1].data[i] += cuts[i];
}
int64_t oprobit_scratch(const KernelShape& shape) {
  return 5 * shape.in_len[0] + shape.in_len[1];
}
void wiener_fwd(KernelCtx& ctx) {
  // Under propto with every argument data, Stan Math keeps no term.
  const DensityMode mode = density_mode(ctx);
  if (mode.propto && mode.active == 0) {
    wiener_run(ctx, 0, WienerPass::Value);
    ctx.out.data[0] = 0;
    return;
  }
  ctx.out.data[0] = values_only(ctx) ? wiener_run(ctx, 0, WienerPass::Value)
                                     : wiener_run(ctx, wiener_activity(ctx),
                                                  WienerPass::Partials);
  // Stan Math's propto density of constants is zero. Evaluate it anyway so
  // invalid arguments still reject.
  if (mode.propto && (mode.active & 0x1fu) == 0) ctx.out.data[0] = 0.0;
}
void wiener_bwd(KernelCtx& ctx) {
  unsigned active = wiener_activity(ctx);
  for (int k = 0; k < 5; ++k)
    if (ctx.in_adj[k].data) active |= 1u << k;
  bool reusable = std::isfinite(ctx.out_adj) && active == wiener_activity(ctx);
  int64_t total = 0;
  for (int k = 0; k < 5; ++k) total += ctx.in[k].len;
  for (int64_t i = 0; reusable && i < total; ++i)
    reusable = std::isfinite(ctx.scratch[i]);
  if (!reusable) {
    wiener_run(ctx, active, WienerPass::Seeded);
    return;
  }
  const double* stash = ctx.scratch;
  for (int k = 0; k < 5; ++k) {
    if (ctx.in_adj[k].data)
      for (int64_t i = 0; i < ctx.in[k].len; ++i)
        ctx.in_adj[k].data[i] += ctx.out_adj * stash[i];
    stash += ctx.in[k].len;
  }
}
int64_t wiener_scratch(const KernelShape& shape) {
  int64_t total = 0;
  for (int k = 0; k < 5; ++k) total += shape.in_len[k];
  return total;
}

// wiener(y | a, t0, w, v, sv[, sw, st0], precision): the five- and
// seven-parameter densities, and the four- and seven-parameter unnormalized
// log cdf and ccdf. Input 0 holds the real arguments argument-major,
// one entry per lane; input 1 is the derivative precision. idata: argument
// count, lane count, active-argument mask, propto, WienerKind. Scratch keeps
// the partials.
// Every argument is a var (one lane) or a vector of var (any other lane
// count), so each function has two instantiations whatever the activity
// mask. One vectorized call keeps Stan Math's argument checks in its order
// over all lanes, and its indexed error messages.
template <typename A>
stan::math::var wiener_packed_call(WienerKind kind, int nargs, const A& y,
                                   const A* p, double precision) {
  namespace sm = stan::math;
  if (kind == WienerKind::Lcdf)
    return nargs == 5
               ? sm::wiener_lcdf_unnorm<false>(y, p[0], p[1], p[2], p[3],
                                               precision)
               : sm::wiener_lcdf_unnorm<false>(y, p[0], p[1], p[2], p[3], p[4],
                                               p[5], p[6], precision);
  if (kind == WienerKind::Lccdf)
    return nargs == 5
               ? sm::wiener_lccdf_unnorm<false>(y, p[0], p[1], p[2], p[3],
                                                precision)
               : sm::wiener_lccdf_unnorm<false>(y, p[0], p[1], p[2], p[3], p[4],
                                                p[5], p[6], precision);
  if (nargs == 6)
    return sm::wiener_lpdf<false>(y, p[0], p[1], p[2], p[3], p[4], precision);
  return sm::wiener_lpdf<false>(y, p[0], p[1], p[2], p[3], p[4], p[5], p[6],
                                precision);
}
// Writes the value and, when `partials` is set, the partial of every packed
// entry (zero for an inactive y, whose var is only there to share the
// instantiation).
template <bool Scalar>
double wiener_packed_eval(const KernelCtx& ctx, double* partials) {
  using stan::math::var;
  using A = std::conditional_t<Scalar, var, VarV>;
  const int nargs = ctx.idata[0];
  const int64_t lanes = ctx.idata[1];
  const bool y_active = (ctx.idata[2] & 1) != 0;
  const WienerKind kind = static_cast<WienerKind>(ctx.idata[4]);
  const double* in = ctx.in[0].data;
  stan::math::nested_rev_autodiff nested;
  auto load = [&](int k) -> A {
    if constexpr (Scalar) {
      return var(in[k]);
    } else {
      VarV v(lanes);
      for (int64_t i = 0; i < lanes; ++i) v(i) = in[k * lanes + i];
      return v;
    }
  };
  A y = load(0);
  A p[7];
  for (int k = 1; k < nargs; ++k) p[k - 1] = load(k);
  var out = wiener_packed_call(kind, nargs, y, p, ctx.in[1].data[0]);
  if (!partials) return out.val();
  stan::math::grad(out.vi_);
  auto adj = [&](const A& a, int64_t i) -> double {
    if constexpr (Scalar) {
      (void)i;
      return a.adj();
    } else {
      return a(i).adj();
    }
  };
  for (int64_t i = 0; i < lanes; ++i) {
    if (y_active) partials[i] = adj(y, i);
    for (int k = 1; k < nargs; ++k) partials[k * lanes + i] = adj(p[k - 1], i);
  }
  return out.val();
}
// The seven-parameter density in double, lane by lane (wiener_math.hpp):
// no tape, the fixed hcubature, and no integral for the partial of an
// inactive argument. A lane with sw = st0 = 0 takes the five-parameter
// density, as in Stan Math, and sums apart from the others in the same order.
// False, with nothing written, when Stan Math would throw: then
// wiener_packed_eval throws its message.
bool wiener7_packed_double(const KernelCtx& ctx, double* partials,
                           double* value) {
  using wiener::kSt0;
  using wiener::kSw;
  const int64_t lanes = ctx.idata[1];
  const unsigned active = (unsigned)ctx.idata[2];
  const double* in = ctx.in[0].data;
  const double precision = ctx.in[1].data[0];
  if (lanes < 1) return false;
  double arg[8];
  const auto load = [&](int64_t i) {
    for (int k = 0; k < 8; ++k) arg[k] = in[k * lanes + i];
  };
  for (int64_t i = 0; i < lanes; ++i) {
    load(i);
    if (!wiener::wiener7_arguments_valid(arg)) return false;
  }
  double five = 0.0, seven = 0.0;
  for (int64_t i = 0; i < lanes; ++i) {
    load(i);
    double g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (arg[kSw] == 0 && arg[kSt0] == 0) {
      if (!partials) {
        five += stan::math::wiener_lpdf<false>(arg[0], arg[1], arg[2], arg[3],
                                               arg[4], arg[5], precision);
        continue;
      }
      using stan::math::var;
      stan::math::nested_rev_autodiff nested;
      var v[6];
      for (int k = 0; k < 6; ++k) v[k] = arg[k];
      var out = stan::math::wiener_lpdf<false>(v[0], v[1], v[2], v[3], v[4],
                                               v[5], precision);
      stan::math::grad(out.vi_);
      for (int k = 0; k < 6; ++k) g[k] = (active >> k) & 1u ? v[k].adj() : 0.0;
      five += out.val();
    } else {
      seven += wiener::wiener7_lpdf_lane(arg, precision, active,
                                         partials ? g : nullptr);
    }
    if (partials)
      for (int k = 0; k < 8; ++k) partials[k * lanes + i] = g[k];
  }
  *value = five + seven;
  return true;
}
void wiener_packed_fwd(KernelCtx& ctx) {
  const int64_t lanes = ctx.idata[1];
  const unsigned active = (unsigned)ctx.idata[2];
  const bool propto = ctx.idata[3] != 0;
  double* partials = values_only(ctx) ? nullptr : ctx.scratch;
  if (partials) std::fill_n(partials, ctx.idata[0] * lanes, 0.0);
  // With propto and no active argument the density is dropped, but it is
  // still evaluated so that Stan's argument checks run.
  const bool drop = propto && active == 0;
  if (drop) partials = nullptr;
  double value;
  const bool seven = ctx.idata[0] == 8 &&
                     static_cast<WienerKind>(ctx.idata[4]) == WienerKind::Lpdf;
  if (!seven || !wiener7_packed_double(ctx, partials, &value))
    value = lanes == 1 ? wiener_packed_eval<true>(ctx, partials)
                       : wiener_packed_eval<false>(ctx, partials);
  ctx.out.data[0] = drop ? 0.0 : value;
}
void wiener_packed_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  for (int64_t i = 0; i < ctx.in[0].len; ++i)
    ctx.in_adj[0].data[i] += ctx.out_adj * ctx.scratch[i];
}
int64_t wiener_packed_scratch(const KernelShape& shape) {
  return shape.in_len[0];
}

// ---- the GLMs on the nested tape ----------------------------------------
// Binomial logit GLM on the nested tape.
// idata is a GlmLayout over n then N.
template <typename F>
decltype(auto) with_glm_integer(std::vector<int>& values, bool scalar, F&& f) {
  return scalar ? std::forward<F>(f)(values[0]) : std::forward<F>(f)(values);
}
double blglm_eval(KernelCtx& ctx) {
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const int64_t rows = layout.rows, cols = layout.cols;
  const bool row_design = layout.row_vector_design();
  const int64_t outcomes = row_design ? layout.n_outcomes / 2 : rows;
  const auto with_design = [&](const auto& X, auto&& f) {
    if (row_design)
      f(X.row(0));
    else
      f(X);
  };
  const bool propto = density_mode(ctx).propto;
  std::vector<int> nn(ctx.idata, ctx.idata + outcomes);
  std::vector<int> NN(ctx.idata + outcomes, ctx.idata + 2 * outcomes);
  if (propto && (density_mode(ctx).active & 0x7u) == 0) {
    const CMapM Xd(ctx.in[0].data, rows, cols);
    const CMapV beta_d(ctx.in[2].data, cols);
    if (!values_only(ctx))
      std::fill_n(ctx.scratch, ctx.in[0].len + ctx.in[1].len + ctx.in[2].len,
                  0.0);
    double lp = 0;
    with_design(Xd, [&](const auto& x) {
      lp = with_glm_integer(
          nn, layout.scalar_outcome(0), [&](const auto& n_arg) {
            return with_glm_integer(
                NN, layout.scalar_outcome(1), [&](const auto& N_arg) {
                  if (ctx.in[1].len == 1)
                    return stan::math::binomial_logit_glm_lpmf<true>(
                        n_arg, N_arg, x, ctx.in[1].data[0], beta_d);
                  return stan::math::binomial_logit_glm_lpmf<true>(
                      n_arg, N_arg, x, CMapV(ctx.in[1].data, ctx.in[1].len),
                      beta_d);
                });
          });
    });
    return lp;
  }
  stan::math::nested_rev_autodiff nested;
  using stan::math::var;
  VarM X = tail_m(ctx, 0, rows, cols);
  var out;
  VarV beta = tail_v(ctx, 2, cols);
  const auto eval = [&](const auto& alpha) {
    with_design(X, [&](const auto& x) {
      with_glm_integer(nn, layout.scalar_outcome(0), [&](const auto& n_arg) {
        with_glm_integer(NN, layout.scalar_outcome(1), [&](const auto& N_arg) {
          out = propto ? stan::math::binomial_logit_glm_lpmf<true>(
                             n_arg, N_arg, x, alpha, beta)
                       : stan::math::binomial_logit_glm_lpmf<false>(
                             n_arg, N_arg, x, alpha, beta);
        });
      });
    });
    return tail_density_fwd(ctx, out, X, alpha, beta);
  };
  if (ctx.in[1].len == 1) return eval(var(ctx.in[1].data[0]));
  return eval(tail_v(ctx, 1, ctx.in[1].len));
}

void blglm_fwd(KernelCtx& ctx) { ctx.out.data[0] = blglm_eval(ctx); }
// d term_i / d x_i(c) = beta(c, y_i) - sum_k p_ik beta(c, k), for every row
// i and column c of the design matrix, into dx (rows x cols, column-major).
// It is formed as -sum_k p_ik (beta(c, k) - beta(c, y_i)), which is equal in
// exact arithmetic because the p_ik sum to 1. When every class's weight for a
// column is the same, a shift of x_i(c) moves all the logits alike, and the
// exact partial is 0. Each difference is then an exact 0, so this form gives
// 0 however the exps round. Stan Math's form leaves beta(c, y_i) times the
// rounding error of sum_k p_ik, which a large beta magnifies. A difference of
// two finite weights can overflow (2^1023 - -2^1023) while the partial is
// finite. That term is then formed as p_ik beta(c, k) - p_ik beta(c, y_i),
// since p_ik <= 1 scales each weight down first. e holds the exps
// (rows x classes) and inv_sum each row's 1 / sum_k e_ik. by is scratch for
// one double per row.
void clglm_design_partials(const double* e, const double* inv_sum,
                           const double* beta, int64_t rows, int64_t cols,
                           int64_t classes, const int* y, bool scalar_y,
                           double* by, double* dx) {
  for (int64_t c = 0; c < cols; ++c) {
    if (scalar_y)
      std::fill_n(by, rows, beta[c + (y[0] - 1) * cols]);
    else
      for (int64_t i = 0; i < rows; ++i) by[i] = beta[c + (y[i] - 1) * cols];
    double* d = dx + c * rows;
    std::fill_n(d, rows, 0.0);
    for (int64_t k = 0; k < classes; ++k) {
      const double bk = beta[c + k * cols];
      const double* ek = e + k * rows;
      for (int64_t i = 0; i < rows; ++i) {
        const double p = ek[i] * inv_sum[i];
        const double diff = bk - by[i];
        d[i] += std::isfinite(diff) ? p * diff : p * bk - p * by[i];
      }
    }
    for (int64_t i = 0; i < rows; ++i) d[i] = 0.0 - d[i];
  }
}

// Stan Math's categorical_logit_glm_lpmf with every operand active, except
// for how the log density is summed. Stan Math adds sum(log normalizer),
// -sum(row max) and sum(selected logit) one after another. When the logits
// sit far from zero the last two cancel, and their rounding errors are left
// at the scale of the result. Here each row's log probability is formed first
// and the rows are added pairwise. The partials for the intercept and the
// weights are Stan Math's expressions. Those for the design matrix come from
// clglm_design_partials, which keeps a shift of every class alike out of them.
void clglm_rows_compensated(KernelCtx& ctx, sink& s, const int* y_data,
                            bool scalar_y, int64_t rows, int64_t cols,
                            unsigned active_mask) {
  using Eigen::Array;
  using Eigen::Dynamic;
  static constexpr const char* function = "categorical_logit_glm_lpmf";
  const int64_t classes = ctx.in[1].len;
  const CMapM x_val(ctx.in[0].data, rows, cols);
  const CMapV alpha_val(ctx.in[1].data, classes);
  const CMapM beta_val(ctx.in[2].data, cols, classes);
  const int64_t n_y = scalar_y ? 1 : rows;
  bool y_ok = true;
  for (int64_t i = 0; i < n_y; ++i)
    y_ok = y_ok && y_data[i] >= 1 && y_data[i] <= classes;
  if (__builtin_expect(!y_ok, 0)) {
    Eigen::ArrayXi outcome(rows);
    if (scalar_y)
      outcome.setConstant(y_data[0]);
    else
      outcome = Eigen::Map<const Eigen::ArrayXi>(y_data, rows);
    stan::math::check_bounded(function, "categorical outcome out of support",
                              outcome, 1, static_cast<int>(classes));
  }

  // Arena-backed scratch buffers keep Stan Math's matrix expressions while
  // vectorizing exp/max/sum along contiguous columns (NEON on arm64, pure
  // baseline SSE2 on x86-64) and skipping inactive parameter derivatives.
  // The exps go through exp_span (block_spans.hpp), as in clglm_rows_fwd,
  // and so differ from Stan Math's std::exp in the last bits.
  if (rows < 0 || classes < 0 ||
      static_cast<uint64_t>(rows) > std::numeric_limits<size_t>::max() ||
      (classes > 0 &&
       static_cast<uint64_t>(rows) > std::numeric_limits<size_t>::max() /
                                         static_cast<uint64_t>(classes))) {
    throw std::bad_alloc();
  }
  ScratchMark scratch(ctx_scratch(ctx));
  const size_t rc = static_cast<size_t>(rows) * static_cast<size_t>(classes);
  const size_t rsz = static_cast<size_t>(rows);
  Eigen::Map<Array<double, Dynamic, Dynamic>> lin(scratch.alloc<double>(rc),
                                                  rows, classes);
  Eigen::Map<Array<double, Dynamic, Dynamic>> exp_lin(scratch.alloc<double>(rc),
                                                      rows, classes);
  Eigen::Map<Array<double, Dynamic, 1>> lin_max(scratch.alloc<double>(rsz),
                                                rows);
  Eigen::Map<Array<double, Dynamic, 1>> sum_exp(scratch.alloc<double>(rsz),
                                                rows);
  Eigen::Map<Array<double, Dynamic, 1>> inv_sum_exp_lin(
      scratch.alloc<double>(rsz), rows);
  Eigen::Map<Array<double, Dynamic, 1>> row_lp(scratch.alloc<double>(rsz),
                                               rows);

  lin.matrix().noalias() = x_val * beta_val;
  lin.rowwise() += alpha_val.transpose().array();

  // Contiguous column-wise max (identical to lin.rowwise().maxCoeff() when
  // finite, avoiding strided row scans).
  lin_max = lin.col(0);
  for (int64_t c = 1; c < classes; ++c) lin_max = lin_max.max(lin.col(c));

  if (__builtin_expect(lin_max.isFinite().all(), 1)) {
    exp_lin = lin.colwise() - lin_max;
    block_math::exp_span(exp_lin.data(), exp_lin.data(),
                         static_cast<int64_t>(rc));
    sum_exp = exp_lin.col(0);
    for (int64_t c = 1; c < classes; ++c) sum_exp += exp_lin.col(c);
    inv_sum_exp_lin = 1.0 / sum_exp;
    row_lp = inv_sum_exp_lin.log();
    if (scalar_y) {
      const int c0 = y_data[0] - 1;
      row_lp += lin.col(c0) - lin_max;
    } else {
      const double* lptr = lin.data();
      const double* lmax = lin_max.data();
      double* rlp = row_lp.data();
      for (int64_t i = 0; i < rows; ++i)
        rlp[i] +=
            lptr[static_cast<int64_t>(y_data[i] - 1) * rows + i] - lmax[i];
    }
  } else {
    lin_max = lin.rowwise().maxCoeff();
    double* row_exp = scratch.alloc<double>(static_cast<size_t>(classes));
    for (int64_t i = 0; i < rows; ++i) {
      if (std::isfinite(lin_max(i))) {
        for (int64_t k = 0; k < classes; ++k)
          row_exp[k] = lin(i, k) - lin_max(i);
        block_math::exp_span(row_exp, row_exp, classes);
        for (int64_t k = 0; k < classes; ++k) exp_lin(i, k) = row_exp[k];
      } else {
        for (int64_t k = 0; k < classes; ++k)
          exp_lin(i, k) = (lin(i, k) == lin_max(i)) ? 1.0 : 0.0;
      }
    }
    inv_sum_exp_lin = 1.0 / exp_lin.rowwise().sum();
    row_lp = inv_sum_exp_lin.log();
    for (int64_t i = 0; i < rows; ++i) {
      const int yi = scalar_y ? y_data[0] : y_data[i];
      const double l = lin(i, yi - 1);
      row_lp(i) +=
          (std::isinf(lin_max(i)) && l == lin_max(i)) ? 0.0 : (l - lin_max(i));
    }
  }

  const double logp = pairwise_sum(row_lp.data(), rows);
  if (__builtin_expect(!std::isfinite(logp), 0)) {
    stan::math::check_finite(function, "Weight vector", beta_val);
    stan::math::check_finite(function, "Intercept", alpha_val);
    stan::math::check_finite(function, "Matrix of independent variables",
                             x_val);
  }
  if (!values_only(ctx) && ctx.scratch != nullptr) {
    if (active_mask & 1u)
      clglm_design_partials(exp_lin.data(), inv_sum_exp_lin.data(),
                            beta_val.data(), rows, cols, classes, y_data,
                            scalar_y, scratch.alloc<double>(rsz), s.buf[0]);
    if (active_mask & 6u) {
      // Reuse exp_lin in place for neg_softmax_lin.
      exp_lin.colwise() *= -inv_sum_exp_lin;
      if (active_mask & 2u) {
        Eigen::Map<Eigen::VectorXd> alpha_partials(s.buf[1], classes);
        alpha_partials = exp_lin.colwise().sum().transpose().matrix();
        if (scalar_y) {
          const int c0 = y_data[0] - 1;
          for (int64_t i = 0; i < rows; ++i) alpha_partials[c0] += 1;
        } else {
          for (int64_t i = 0; i < rows; ++i) alpha_partials[y_data[i] - 1] += 1;
        }
      }
      if (active_mask & 4u) {
        Eigen::Map<Eigen::MatrixXd> beta_derivative(s.buf[2], cols, classes);
        beta_derivative.noalias() = x_val.transpose() * exp_lin.matrix();
        if (scalar_y) {
          const int c0 = y_data[0] - 1;
          for (int64_t i = 0; i < rows; ++i)
            beta_derivative.col(c0) += x_val.row(i).transpose();
        } else {
          for (int64_t i = 0; i < rows; ++i)
            beta_derivative.col(y_data[i] - 1) += x_val.row(i).transpose();
        }
      }
    }
    s.deposited = true;
    *s.connected = 1.0;
  }
  s.value = logp;
}
// The elementwise form (DensityMode::elementwise): out[i] is row i's log
// probability, which clglm_rows_compensated would sum. A TargetAdd then adds
// the rows' terms one at a time, as the loop that pass_fuse_categorical_glm
// fused did, so a large target before them overflows only where the loop's
// does. Row i's term is formed exactly as clglm_rows_compensated forms it.
// Scratch, column-major: d term_i / d x (rows x cols), e_{y_i} - softmax
// (rows x classes) and a copy of x (rows x cols). The backward scales each
// row by its own adjoint.
int64_t clglm_scratch(const KernelShape& shape) {
  if (density_mode(shape).elementwise)
    return 2 * shape.in_len[0] + shape.out_len * shape.in_len[1];
  return recorded_tail_scratch<3>(shape);
}

void clglm_rows_fwd(KernelCtx& ctx, const GlmLayout& layout) {
  static constexpr const char* function = "categorical_logit_glm_lpmf";
  const int64_t rows = layout.rows, cols = layout.cols;
  const int64_t classes = ctx.in[1].len;
  if (ctx.out.len != rows || ctx.in[0].len != rows * cols ||
      ctx.in[2].len != cols * classes)
    throw std::logic_error("malformed categorical_logit_glm rows op");
  const bool scalar_y = layout.scalar_outcome(0);
  const int* y = ctx.idata;
  const int64_t n_y = scalar_y ? 1 : rows;
  bool y_ok = true;
  for (int64_t i = 0; i < n_y; ++i) y_ok = y_ok && y[i] >= 1 && y[i] <= classes;
  if (__builtin_expect(!y_ok, 0)) {
    Eigen::ArrayXi outcome(n_y);
    for (int64_t i = 0; i < n_y; ++i) outcome(i) = y[i];
    stan::math::check_bounded(function, "categorical outcome out of support",
                              outcome, 1, static_cast<int>(classes));
  }
  const DensityMode mode = density_mode(ctx);
  const unsigned active = mode.active & 0x7u;
  if (mode.propto && active == 0) {
    std::fill_n(ctx.out.data, rows, 0.0);
    return;
  }
  const CMapM x(ctx.in[0].data, rows, cols);
  const CMapV alpha(ctx.in[1].data, classes);
  const CMapM beta(ctx.in[2].data, cols, classes);
  ScratchMark scratch(ctx_scratch(ctx));
  const size_t rc = static_cast<size_t>(rows) * static_cast<size_t>(classes);
  Eigen::Map<MatD> lin(scratch.alloc<double>(rc), rows, classes);
  Eigen::Map<MatD> exp_lin(scratch.alloc<double>(rc), rows, classes);
  Eigen::Map<VecD> inv_sum(scratch.alloc<double>(static_cast<size_t>(rows)),
                           rows);
  if (cols == 1) {
    // An outer product, which Eigen runs as a packed GEMM for long x. Each
    // entry is the one rounded product x_i * beta_k either way. (The GEMM
    // adds it to +0, which turns a -0 product into +0; a logit's sign of zero
    // reaches no output, since it only enters exp(l - max) and l - max.)
    for (int64_t k = 0; k < classes; ++k) {
      const double b = beta(0, k);
      double* l = lin.col(k).data();
      for (int64_t i = 0; i < rows; ++i) l[i] = x(i, 0) * b;
    }
  } else {
    lin.noalias() = x * beta;
  }
  lin.rowwise() += alpha.transpose();
  bool finite = true;
  if (__builtin_expect(lin.allFinite(), 1)) {
    // The usual case, one column at a time: the columns are contiguous, so
    // the max, the scaling and the sum vectorize, where the row loop below
    // walks the column-major matrix with a stride. Each row's max, terms and
    // sum are formed in the row loop's order (k = 0, 1, ...), so the bits
    // are the same.
    Eigen::Map<VecD> lin_max(scratch.alloc<double>(static_cast<size_t>(rows)),
                             rows);
    lin_max = lin.col(0);
    for (int64_t k = 1; k < classes; ++k)
      lin_max = lin_max.cwiseMax(lin.col(k));
    for (int64_t k = 0; k < classes; ++k) {
      const double* l = lin.col(k).data();
      double* e = exp_lin.col(k).data();
      for (int64_t i = 0; i < rows; ++i) e[i] = l[i] - lin_max(i);
    }
    block_math::exp_span(exp_lin.data(), exp_lin.data(),
                         static_cast<int64_t>(rc));
    inv_sum = exp_lin.col(0);
    for (int64_t k = 1; k < classes; ++k) inv_sum += exp_lin.col(k);
    inv_sum = inv_sum.cwiseInverse();
    for (int64_t i = 0; i < rows; ++i) {
      const double l = lin(i, (scalar_y ? y[0] : y[i]) - 1);
      const double row = std::log(inv_sum(i)) + (l - lin_max(i));
      ctx.out.data[i] = row;
      finite = finite && std::isfinite(row);
    }
  } else {
    double* row_exp = scratch.alloc<double>(static_cast<size_t>(classes));
    for (int64_t i = 0; i < rows; ++i) {
      const double m = lin.row(i).maxCoeff();
      if (std::isfinite(m)) {
        for (int64_t k = 0; k < classes; ++k) row_exp[k] = lin(i, k) - m;
        block_math::exp_span(row_exp, row_exp, classes);
      } else {
        for (int64_t k = 0; k < classes; ++k)
          row_exp[k] = lin(i, k) == m ? 1.0 : 0.0;
      }
      double sum = 0;
      for (int64_t k = 0; k < classes; ++k) {
        exp_lin(i, k) = row_exp[k];
        sum += exp_lin(i, k);
      }
      inv_sum(i) = 1.0 / sum;
      const double l = lin(i, (scalar_y ? y[0] : y[i]) - 1);
      const double row =
          std::log(inv_sum(i)) + ((std::isinf(m) && l == m) ? 0.0 : (l - m));
      ctx.out.data[i] = row;
      finite = finite && std::isfinite(row);
    }
  }
  if (__builtin_expect(!finite, 0)) {
    stan::math::check_finite(function, "Weight vector", beta);
    stan::math::check_finite(function, "Intercept", alpha);
    stan::math::check_finite(function, "Matrix of independent variables", x);
  }
  if (values_only(ctx) || ctx.scratch == nullptr) return;
  double* dx = ctx.scratch;
  double* g = dx + rows * cols;
  double* xs = g + rows * classes;
  // g(i, k) = (k == y_i ? 1 : 0) - p(i, k), column by column.
  for (int64_t k = 0; k < classes; ++k) {
    const double* e = exp_lin.col(k).data();
    double* gk = g + k * rows;
    for (int64_t i = 0; i < rows; ++i) gk[i] = 0.0 - e[i] * inv_sum(i);
  }
  for (int64_t i = 0; i < rows; ++i) {
    const int64_t yi = (scalar_y ? y[0] : y[i]) - 1;
    g[i + yi * rows] = 1.0 - exp_lin(i, yi) * inv_sum(i);
  }
  if (active & 1u)
    clglm_design_partials(exp_lin.data(), inv_sum.data(), beta.data(), rows,
                          cols, classes, y, scalar_y,
                          scratch.alloc<double>(static_cast<size_t>(rows)), dx);
  if (active & 4u) std::copy_n(ctx.in[0].data, rows * cols, xs);
}

// clglm_rows_fwd's backward: d term_i / d x_i (clglm_design_partials), and
// the intercept and weights add each row's e_{y_i} - p_i, scaled by row i's
// adjoint.
void clglm_rows_bwd(KernelCtx& ctx) {
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const int64_t rows = layout.rows, cols = layout.cols;
  const int64_t classes = ctx.in[1].len;
  const DensityMode mode = density_mode(ctx);
  const unsigned active = mode.active & 0x7u;
  if ((ctx.unit_seed & kCtxAdjOverwrite) != 0)
    for (int k = 0; k < 3; ++k)
      if (ctx.in_adj[k].data)
        std::fill_n(ctx.in_adj[k].data, ctx.in[k].len, 0.0);
  const double* w = ctx.out_adj_vec.data;
  if (w == nullptr || (mode.propto && active == 0)) return;
  const double* dx = ctx.scratch;
  const double* g = dx + rows * cols;
  const double* xs = g + rows * classes;
  if ((active & 1u) && ctx.in_adj[0].data)
    for (int64_t c = 0; c < cols; ++c)
      for (int64_t i = 0; i < rows; ++i)
        ctx.in_adj[0].data[i + c * rows] += w[i] * dx[i + c * rows];
  // The intercept and weights add one term per row. Where the outcome's 1
  // and the probabilities cancel, a plain sum of thousands of rows rounds at
  // the scale of its partial sums, which sit far above the result. The terms
  // of one sum are formed into a buffer first, so that compensated_sum's
  // lanes vectorize.
  const bool alpha_adj = (active & 2u) && ctx.in_adj[1].data;
  const bool beta_adj = (active & 4u) && ctx.in_adj[2].data;
  if (!alpha_adj && !beta_adj) return;
  ScratchMark scratch(ctx_scratch(ctx));
  double* terms = scratch.alloc<double>(static_cast<size_t>(rows));
  if (alpha_adj)
    for (int64_t k = 0; k < classes; ++k) {
      const double* gk = g + k * rows;
      for (int64_t i = 0; i < rows; ++i) terms[i] = w[i] * gk[i];
      ctx.in_adj[1].data[k] += compensated_sum(terms, rows);
    }
  if (beta_adj)
    for (int64_t k = 0; k < classes; ++k)
      for (int64_t c = 0; c < cols; ++c) {
        const double* gk = g + k * rows;
        const double* xc = xs + c * rows;
        for (int64_t i = 0; i < rows; ++i) terms[i] = xc[i] * w[i] * gk[i];
        ctx.in_adj[2].data[c + k * cols] += compensated_sum(terms, rows);
      }
}

void clglm_bwd(KernelCtx& ctx) {
  if (density_mode(ctx).elementwise)
    clglm_rows_bwd(ctx);
  else
    recorded_tail_bwd<3>(ctx);
}

void clglm_fwd(KernelCtx& ctx) {
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  if (density_mode(ctx).elementwise) {
    clglm_rows_fwd(ctx, layout);
    return;
  }
  const int64_t rows = layout.rows, cols = layout.cols;
  const bool scalar_y = layout.scalar_outcome(0);
  const unsigned raw_active = density_mode(ctx).active & 0x7u;
  const bool propto = density_mode(ctx).propto;
  const unsigned active_mask = (!propto && raw_active == 0) ? 0x7u : raw_active;
  sink s = recorded_tail_sink<3>(ctx);
  sink_scope active(s);
  if (propto && raw_active == 0) {
    std::vector<int> y(ctx.idata, ctx.idata + layout.n_outcomes);
    const CMapM Xd(ctx.in[0].data, rows, cols);
    const CMapV alpha_d(ctx.in[1].data, ctx.in[1].len);
    const CMapM beta_d(ctx.in[2].data, cols, ctx.in[2].len / cols);
    with_glm_integer(y, scalar_y, [&](const auto& outcome) {
      record_probability_call([&] {
        return stan::math::categorical_logit_glm_lpmf<true>(outcome, Xd,
                                                            alpha_d, beta_d);
      });
    });
    ctx.out.data[0] = s.value;
    return;
  }
  if (rows > kPlainSumMax && ctx.in[1].len > 1 &&
      (layout.flags & kGlmRowVectorDesign) == 0) {
    clglm_rows_compensated(ctx, s, ctx.idata, scalar_y, rows, cols,
                           active_mask);
    ctx.out.data[0] = s.value;
    return;
  }
  std::vector<int> y(ctx.idata, ctx.idata + layout.n_outcomes);
  const auto X = as_rvar_matrix(ctx.in[0], rows, cols);
  const auto alpha = as_rvar(ctx.in[1]);
  const auto beta = as_rvar_matrix(ctx.in[2], cols, ctx.in[2].len / cols);
  // Preserve the established all-active instantiation, including design
  // matrices supplied as data. Stan Math computes these partials directly;
  // the recorder deposits them without allocating or walking a var tape.
  with_glm_integer(y, scalar_y, [&](const auto& outcome) {
    record_probability_call([&] {
      return propto ? stan::math::categorical_logit_glm_lpmf<true>(outcome, X,
                                                                   alpha, beta)
                    : stan::math::categorical_logit_glm_lpmf<false>(
                          outcome, X, alpha, beta);
    });
  });
  ctx.out.data[0] = s.value;
}
[[gnu::noinline]] void olglm_slow(KernelCtx& ctx, const GlmLayout& layout) {
  const int64_t rows = layout.rows, cols = layout.cols;
  const bool scalar_y = layout.scalar_outcome(0);
  std::vector<int> y(ctx.idata, ctx.idata + layout.n_outcomes);
  sink s = recorded_tail_sink<3>(ctx);
  sink_scope active(s);
  if (density_mode(ctx).propto && (density_mode(ctx).active & 0x7u) == 0) {
    const CMapM Xd(ctx.in[0].data, rows, cols);
    const CMapV beta_d(ctx.in[1].data, ctx.in[1].len);
    const CMapV cuts_d(ctx.in[2].data, ctx.in[2].len);
    with_glm_integer(y, scalar_y, [&](const auto& outcome) {
      record_probability_call([&] {
        return stan::math::ordered_logistic_glm_lpmf<true>(outcome, Xd, beta_d,
                                                           cuts_d);
      });
    });
    ctx.out.data[0] = s.value;
    return;
  }
  const auto X = as_rvar_matrix(ctx.in[0], rows, cols);
  const auto beta = as_rvar(ctx.in[1]), cuts = as_rvar(ctx.in[2]);
  with_glm_integer(y, scalar_y, [&](const auto& outcome) {
    record_probability_call([&] {
      return density_mode(ctx).propto
                 ? stan::math::ordered_logistic_glm_lpmf<true>(outcome, X, beta,
                                                               cuts)
                 : stan::math::ordered_logistic_glm_lpmf<false>(outcome, X,
                                                                beta, cuts);
    });
  });
  ctx.out.data[0] = s.value;
}
// The fast path's scratch: the flag below in the connection slot, one
// derivative of the log density per row's location in the first `rows`
// cells of X's partials, then d/d beta and d/d cuts. The forward cannot see
// which inputs receive an adjoint, so olglm_bwd forms X's partials
// (location derivative times beta, as Stan Math does) only when X has one.
// olglm_slow's sink writes 1.0 there instead, with X's partials in full.
constexpr double kOlglmLocationScratch = 2.0;
void olglm_fwd(KernelCtx& ctx) {
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const int64_t rows = layout.rows, cols = layout.cols;
  const int64_t n_cuts = ctx.in[2].len;
  const unsigned active_mask = density_mode(ctx).active & 0x7u;
  const bool need_grad = !values_only(ctx) && ctx.scratch != nullptr;
  // Single-pass path: avoids allocating 13 Eigen temporaries, precomputes
  // the C-1 interior cutpoint difference terms once, and evaluates
  // exp(-|cut|) once per active bound.
  const bool scalar_y = layout.scalar_outcome(0);
  const int64_t n_y = scalar_y ? 1 : rows;
  if (rows <= 0 || cols <= 0 || n_cuts <= 0 ||
      (layout.flags & kGlmRowVectorDesign) != 0 || layout.n_outcomes != n_y ||
      ctx.in[1].len != cols || ctx.in[0].len != rows * cols) {
    olglm_slow(ctx, layout);
    return;
  }
  const int* y = ctx.idata;
  const double* cut = ctx.in[2].data;
  const int n_classes = static_cast<int>(n_cuts) + 1;
  bool ok = true;
  for (int64_t i = 0; i < n_y; ++i) ok = ok && y[i] >= 1 && y[i] <= n_classes;
  for (int64_t k = 1; k < n_cuts; ++k) ok = ok && (cut[k] > cut[k - 1]);
  if (n_cuts > 1) ok = ok && std::isfinite(cut[n_cuts - 1]);
  ok = ok && std::isfinite(cut[0]);
  if (!ok) {
    olglm_slow(ctx, layout);
    return;
  }
  const int64_t conn_off = ctx.in[0].len + ctx.in[1].len + ctx.in[2].len;
  if (density_mode(ctx).propto && active_mask == 0) {
    ctx.out.data[0] = 0.0;
    if (need_grad) ctx.scratch[conn_off] = 0.0;
    return;
  }
  ScratchMark scratch(ctx_scratch(ctx));
  double* loc = scratch.alloc<double>(static_cast<size_t>(rows));
  const CMapM X(ctx.in[0].data, rows, cols);
  const CMapV beta(ctx.in[1].data, cols);
  Eigen::Map<VecD>(loc, rows) = X * beta;
  double loc_sum = 0.0;
  for (int64_t i = 0; i < rows; ++i) loc_sum += loc[i];
  if (!std::isfinite(loc_sum)) {
    olglm_slow(ctx, layout);
    return;
  }
  // X's partials hold rows * cols >= rows cells.
  double* dloc = need_grad ? ctx.scratch : nullptr;
  double* d_beta = need_grad ? (ctx.scratch + ctx.in[0].len) : nullptr;
  double* d_cuts = need_grad ? (d_beta + ctx.in[1].len) : nullptr;
  const double logp = ordered_logistic_core(loc, y, rows, scalar_y, cut, n_cuts,
                                            dloc, d_cuts, scratch.arena());
  if (need_grad) {
    Eigen::Map<VecD>(d_beta, cols) = X.transpose() * CMapV(dloc, rows);
    ctx.scratch[conn_off] = kOlglmLocationScratch;
  }
  ctx.out.data[0] = logp;
}

void olglm_bwd(KernelCtx& ctx) {
  const int64_t conn_off = ctx.in[0].len + ctx.in[1].len + ctx.in[2].len;
  const double flag = ctx.scratch[conn_off];
  if (flag == 0.0) return;
  if (flag != kOlglmLocationScratch) {
    tail_density_bwd<3>(ctx);
    return;
  }
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const int64_t rows = layout.rows, cols = layout.cols;
  const double w = ctx.out_adj;
  const double* s = ctx.scratch;
  if (ctx.in_adj[0].data) {
    const CMapV dloc(s, rows);
    const CMapV beta(ctx.in[1].data, cols);
    MapM(ctx.in_adj[0].data, rows, cols) +=
        w * (dloc * beta.transpose()).eval();
  }
  s += ctx.in[0].len;
  for (int k = 1; k < 3; ++k) {
    if (ctx.in_adj[k].data)
      Eigen::Map<Eigen::ArrayXd>(ctx.in_adj[k].data, ctx.in[k].len) +=
          w * Eigen::Map<const Eigen::ArrayXd>(s, ctx.in[k].len);
    s += ctx.in[k].len;
  }
}

// ---- the cdfs the recorder cannot take ---------------------------------
// Same reason ordered_probit and wiener are here, one step further out:
// von_mises_cdf writes `res *= 0.0` and compares `x_n == -pi` on the
// scalar type, and neg_binomial_2_lcdf forms `phi / (phi + mu)`. Neither
// builds its result through stan-math's partials propagator, so neither
// can be handed an rvar. See STANLI_TAIL_CDF_LIST in optable.hpp.

// finish_tail_density's shape, over arguments that are variants: one
// visit picks the scalar-or-vector instantiation, a second scatters each
// argument's adjoints back through the overload its own alternative
// selects.
template <bool Grad, typename F, typename... A>
double tail_visit(KernelCtx& ctx, F&& f, const A&... a) {
  stan::math::var out = std::visit(
      [&](const auto&... x) -> stan::math::var { return f(x...); }, a...);
  const double value = out.val();
  if constexpr (Grad) {
    stan::math::var seeded = out * ctx.out_adj;
    stan::math::grad(seeded.vi_);
    int slot = 0;
    ((std::visit([&](const auto& x) { tail_scatter(ctx, slot, x); }, a),
      ++slot),
     ...);
  } else {
    std::visit([&](const auto&... x) { unit_seed_stash(ctx, out, x...); },
               a...);
  }
  return value;
}

#define STANLI_TAIL_CDF_KERNEL(code, fn, nreal)                             \
  template <bool Grad>                                                      \
  double fn##_eval(KernelCtx& ctx) {                                        \
    stan::math::nested_rev_autodiff nested;                                 \
    const TailArg a0 = tail_arg(ctx, 0), a1 = tail_arg(ctx, 1),             \
                  a2 = tail_arg(ctx, 2);                                    \
    return tail_visit<Grad>(                                                \
        ctx, [](const auto&... x) { return stan::math::fn(x...); }, a0, a1, \
        a2);                                                                \
  }                                                                         \
  void fn##_fwd(KernelCtx& ctx) {                                           \
    unit_seed_clear(ctx);                                                   \
    ctx.out.data[0] = fn##_eval<false>(ctx);                                \
  }                                                                         \
  void fn##_bwd(KernelCtx& ctx) {                                           \
    if (!unit_seed_bwd<nreal>(ctx)) fn##_eval<true>(ctx);                   \
  }
STANLI_TAIL_CDF_LIST(STANLI_TAIL_CDF_KERNEL)
#undef STANLI_TAIL_CDF_KERNEL

// The integer outcome rides in idata as one whole group, the way the
// other integer-outcome cdfs read theirs; the lowering has already
// replicated a language-level scalar to the lane count.
#define STANLI_TAIL_INT_CDF_KERNEL(code, fn, nreal)                         \
  template <bool Grad>                                                      \
  double fn##_eval(KernelCtx& ctx) {                                        \
    stan::math::nested_rev_autodiff nested;                                 \
    Eigen::Map<const Eigen::VectorXi> y(                                    \
        ctx.idata, static_cast<Eigen::Index>(ctx.n_idata));                 \
    const TailArg a0 = tail_arg(ctx, 0), a1 = tail_arg(ctx, 1);             \
    return tail_visit<Grad>(                                                \
        ctx, [&](const auto&... x) { return stan::math::fn(y, x...); }, a0, \
        a1);                                                                \
  }                                                                         \
  void fn##_fwd(KernelCtx& ctx) {                                           \
    unit_seed_clear(ctx);                                                   \
    ctx.out.data[0] = fn##_eval<false>(ctx);                                \
  }                                                                         \
  void fn##_bwd(KernelCtx& ctx) {                                           \
    if (!unit_seed_bwd<nreal>(ctx)) fn##_eval<true>(ctx);                   \
  }
STANLI_TAIL_INT_CDF_LIST(STANLI_TAIL_INT_CDF_KERNEL)
#undef STANLI_TAIL_INT_CDF_KERNEL

template <typename F>
void grouped_unary_fwd(KernelCtx& ctx, F&& f) {
  const int64_t groups = ctx.idata[0], width = ctx.idata[1];
  const bool interleaved = ctx.idata[2] != 0;
  const auto cell = [&](int64_t g, int64_t j) {
    return interleaved ? j * groups + g : g * width + j;
  };
  Eigen::VectorXd input(width), output(width);
  for (int64_t g = 0; g < groups; ++g) {
    for (int64_t j = 0; j < width; ++j) input[j] = ctx.in[0].data[cell(g, j)];
    output = f(input);
    for (int64_t j = 0; j < width; ++j) ctx.out.data[cell(g, j)] = output[j];
  }
}

void softmax_fwd(KernelCtx& ctx) {
  if (ctx.n_idata == 3) {
    grouped_unary_fwd(ctx,
                      [](const auto& x) { return stan::math::softmax(x); });
    return;
  }
  Eigen::Map<const Eigen::VectorXd> x(ctx.in[0].data, ctx.in[0].len);
  Eigen::Map<Eigen::VectorXd> out(ctx.out.data, ctx.out.len);
  out = stan::math::softmax(x);
}
void softmax_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  if (ctx.n_idata != 3) {
    softmax_rule(ctx.in[0].len, ctx.out.data, ctx.out_adj_vec.data,
                 ctx.in_adj[0].data);
    return;
  }
  const int64_t groups = ctx.idata[0], width = ctx.idata[1];
  const bool interleaved = ctx.idata[2] != 0;
  const double* out_adj =
      ctx.out.len == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  for (int64_t g = 0; g < groups; ++g) {
    const int64_t base = interleaved ? g : g * width;
    softmax_rule(width, ctx.out.data + base, out_adj + base,
                 ctx.in_adj[0].data + base, interleaved ? groups : 1);
  }
}
void log_softmax_fwd(KernelCtx& ctx) {
  if (ctx.n_idata == 3) {
    grouped_unary_fwd(ctx,
                      [](const auto& x) { return stan::math::log_softmax(x); });
    return;
  }
  Eigen::Map<const Eigen::VectorXd> x(ctx.in[0].data, ctx.in[0].len);
  Eigen::Map<Eigen::VectorXd> out(ctx.out.data, ctx.out.len);
  out = stan::math::log_softmax(x);
}
void log_softmax_bwd(KernelCtx& ctx) {
  if (!ctx.in_adj[0].data) return;
  const double* out_adj =
      ctx.out.len == 1 ? &ctx.out_adj : ctx.out_adj_vec.data;
  if (ctx.n_idata != 3) {
    log_softmax_rule(ctx.in[0].len, ctx.out.data, out_adj, ctx.in_adj[0].data);
    return;
  }
  const int64_t groups = ctx.idata[0], width = ctx.idata[1];
  const bool interleaved = ctx.idata[2] != 0;
  for (int64_t g = 0; g < groups; ++g) {
    const int64_t base = interleaved ? g : g * width;
    log_softmax_rule(width, ctx.out.data + base, out_adj + base,
                     ctx.in_adj[0].data + base, interleaved ? groups : 1);
  }
}

template <int NArgs>
bool adj_overwrite_first_n(uint8_t variant, int k, int64_t orig_len,
                           int64_t out_len, const int64_t* in_len, int n_in,
                           int64_t* written_len) {
  (void)variant;
  (void)out_len;
  (void)in_len;
  if (k < 0 || k >= NArgs || k >= n_in || orig_len <= 0) return false;
  if (written_len) *written_len = orig_len;
  return true;
}

BackwardPrimalReads quad_form_primal_reads(uint8_t variant, uint8_t in_active,
                                           int n_in) {
  (void)variant;
  if (n_in != 2) return BackwardPrimalReads{};
  return BackwardPrimalReads{static_cast<uint8_t>(((in_active & 2u) ? 3u : 0u) |
                                                  ((in_active & 1u) ? 2u : 0u)),
                             0};
}

}  // namespace

void register_matrix_kernels() {
  Kernel log_softmax{log_softmax_fwd, log_softmax_bwd, nullptr};
  log_softmax.derivative_mechanism = "closed form";
  register_kernel(OP_LOG_SOFTMAX, log_softmax);
  Kernel softmax{softmax_fwd, softmax_bwd, nullptr};
  softmax.derivative_mechanism = "closed form";
  register_kernel(OP_SOFTMAX, softmax);
  register_kernel(OP_GP_COV,
                  Kernel{gp_cov_fwd, gp_cov_bwd, nullptr, make_gp_cov_state});
  // The wishart, inv_wishart, lkj_corr, multi_gp, multi_student_t and
  // multi_student_t_cholesky densities, lkj_cov, multi_normal_prec,
  // multinomial, multinomial_logit and dirichlet_multinomial have no kernel:
  // the MIR lowering inlines them from runtime/stdlib (stdlib_mir.hpp) before
  // it would emit one, and so does the interpreter. OP_MULTINOMIAL_SOFTMAX_LPMF
  // has no producer left. The opcodes stay so that later ones keep their
  // numbers.
  register_kernel(OP_LDLT_D, Kernel{ldlt_d_fwd, nullptr, nullptr});

  register_kernel(OP_ORDERED_LOGISTIC_LPMF, Kernel{ologistic_fwd, ologistic_bwd,
                                                   recorded_tail_scratch<2>});
  register_kernel(OP_ORDERED_PROBIT_LPMF,
                  Kernel{oprobit_fwd, oprobit_bwd, oprobit_scratch});
  register_kernel(OP_WIENER_LPDF,
                  Kernel{wiener_fwd, wiener_bwd, wiener_scratch});
  register_kernel(
      OP_WIENER_PACKED_LPDF,
      Kernel{wiener_packed_fwd, wiener_packed_bwd, wiener_packed_scratch});
#define STANLI_REGISTER_TAIL_CDF(code, fn, nreal) \
  register_kernel(code, Kernel{fn##_fwd, fn##_bwd, unit_seed_scratch<nreal>});
  STANLI_TAIL_CDF_LIST(STANLI_REGISTER_TAIL_CDF)
  STANLI_TAIL_INT_CDF_LIST(STANLI_REGISTER_TAIL_CDF)
#undef STANLI_REGISTER_TAIL_CDF

  register_kernel(
      OP_BINOMIAL_LOGIT_GLM_LPMF,
      Kernel{blglm_fwd, tail_density_bwd<3>, tail_density_scratch<3>, nullptr,
             backward_reads_none});
  register_kernel(OP_CATEGORICAL_LOGIT_GLM_LPMF,
                  Kernel{clglm_fwd, clglm_bwd, clglm_scratch, nullptr,
                         backward_reads_none, adj_overwrite_first_n<3>});
  register_kernel(OP_ORDERED_LOGISTIC_GLM_LPMF,
                  Kernel{olglm_fwd, olglm_bwd, recorded_tail_scratch<3>});
  register_kernel(OP_DIAG_MATRIX, Kernel{diag_fwd, diag_bwd, nullptr, nullptr,
                                         backward_reads_none});
  register_kernel(OP_CHOLESKY, Kernel{chol_fwd, chol_bwd, nullptr, nullptr,
                                      backward_reads_out0_only});
  register_kernel(OP_MATRIX_EXP, Kernel{matrix_exp_fwd, matrix_exp_bwd, nullptr,
                                        nullptr, backward_reads_in0_only});
  register_kernel(OP_INVERSE, Kernel{inverse_fwd, inverse_bwd, nullptr, nullptr,
                                     backward_reads_in0_only});
  register_kernel(OP_INVERSE_SPD,
                  Kernel{inverse_spd_fwd, inverse_spd_bwd, nullptr, nullptr,
                         backward_reads_in0_only});
  register_kernel(OP_LOG_DETERMINANT, Kernel{log_det_fwd, log_det_bwd, nullptr,
                                             nullptr, backward_reads_in0_only});
  register_kernel(OP_QUAD_FORM, Kernel{qf_fwd, qf_bwd, nullptr, nullptr,
                                       quad_form_primal_reads});
  register_kernel(OP_ADD_DIAG, Kernel{add_diag_fwd, add_diag_bwd, nullptr,
                                      nullptr, backward_reads_none});
  register_kernel(OP_DIAG_MULTIPLY,
                  Kernel{diag_multiply_fwd, diag_multiply_bwd, nullptr, nullptr,
                         backward_reads_bilinear});
  register_kernel(OP_QUAD_FORM_SYM, Kernel{qfs_fwd, qfs_bwd, nullptr, nullptr,
                                           quad_form_primal_reads});
  register_kernel(OP_MULTI_NORMAL_CHOL_LPDF,
                  Kernel{mnc_fwd, tail_density_bwd<3>, tail_density_scratch<3>,
                         nullptr, backward_reads_none});
  register_kernel(OP_MULTI_NORMAL_LPDF,
                  Kernel{mn_fwd, mn_bwd, tail_density_scratch<3>, nullptr,
                         backward_reads_none});

  register_kernel(OP_GEMM, Kernel{gemm_fwd, gemm_bwd, nullptr, nullptr,
                                  backward_reads_bilinear});
  register_kernel(OP_CROSSPROD, Kernel{crossprod_fwd, crossprod_bwd, nullptr,
                                       nullptr, backward_reads_in0_only});
  register_kernel(OP_MULT_LOWER_TRI_SELF_TRANSPOSE,
                  Kernel{mlt_self_transpose_fwd, mlt_self_transpose_bwd,
                         nullptr, nullptr, backward_reads_in0_only});
  register_solve_kernels();
  register_kernel(OP_EIGENVALUES_SYM,
                  Kernel{eigvals_fwd, eigvals_bwd, eigvals_scratch});
  register_kernel(OP_EIGENVECTORS_SYM,
                  Kernel{eigvecs_fwd, eigvecs_bwd, eigvecs_scratch});
  register_kernel(OP_TRANSPOSE, Kernel{transpose_fwd, transpose_bwd, nullptr,
                                       nullptr, backward_reads_none});
  Kernel normal_glm{nid_glm_fwd, nid_glm_bwd, nid_glm_scratch, nullptr,
                    backward_reads_none};
  normal_glm.derivative_mechanism = "recorded_partials";
  register_kernel(OP_NORMAL_ID_GLM_LPDF, normal_glm);
}

}  // namespace stanli
