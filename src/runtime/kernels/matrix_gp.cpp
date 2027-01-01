// Square GP covariance kernels (gp_exp_quad_cov, gp_exponential_cov,
// gp_matern32_cov, gp_matern52_cov) with pure-double forward and reverse
// passes. Cross forms and gp_periodic_cov live in runtime/stdlib/matrix/.
// Pullbacks reuse cached pairwise squared distances / distances for
// fixed-location isotropic calls and replay Stan Math's reverse sweeps for
// ARD and active-location paths.
#include <stanli/avx2_dispatch.hpp>
#include <stanli/block_math_prim.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/gp_dist_table.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace stanli {
namespace {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using MapM = Eigen::Map<MatD>;
using CMapM = Eigen::Map<const MatD>;
using CMapV = Eigen::Map<const VecD>;

// ---- gp_*_cov(x, alpha, rho) ----------------------------------------------
// in = {x (N*D), alpha, rho}; idata = {N, D}; out = N*N column-major. x as
// array[N] real is D == 1; array[N] vector[D] flattens array-major. The
// variant is a GpCovMode: the covariance function and whether rho holds one
// length scale per dimension (D values) instead of one. An optional scalar
// input after the hyperparameters adds to each diagonal in increasing source
// order.
//
// Cross forms and gp_periodic_cov are implemented in runtime/stdlib/matrix/.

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

inline double gp_sq_dist(const double* a, const double* b, int64_t d) {
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
  if (d >= 8 && avx2::available()) return avx2::gp_sq_dist(a, b, d);
#endif
  return (CMapV(a, d) - CMapV(b, d)).squaredNorm();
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

// Scale points into caller-provided buffer (length n * d).
inline void gp_scale_points(const double* x, int64_t n, int64_t d,
                            const double* l, double* out) {
  for (int64_t i = 0; i < n; ++i)
    for (int64_t k = 0; k < d; ++k) out[i * d + k] = x[i * d + k] / l[k];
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
  double q = 0.0;  // exp_quad: -0.5/l^2 or -0.5; exp: -1/l
  double a =
      0.0;  // matern32: sqrt(3)/l or sqrt(3); matern52: sqrt(5)/l or sqrt(5)
  double b = 0.0;  // matern52: 5/(3*l^2) or 5/3
  double q_adj = 0.0;
  double a_adj = 0.0;
  double b_adj = 0.0;
  bool rho_active = false;

  void init(GpCov fam, bool ard, double l_val, bool l_act) {
    family = fam;
    per_dimension = ard;
    rho = l_val;
    rho_active = l_act;
    q_adj = a_adj = b_adj = 0.0;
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
      default: {  // kGpMatern52
        const double l2 = l_val * l_val;
        a = ard ? std::sqrt(5.0) : std::sqrt(5.0) / l_val;
        b = ard ? (5.0 / 3.0) : (5.0 / (3.0 * l2));
        break;
      }
    }
  }

  // Computes e (value factor without sigma_sq) and, if e_adj is non-zero or
  // non-finite, updates hyper adjoints and returns d2_adj. Sets *s_term_out
  // to the exact contribution to sigma_sq.adj() (handling left-associative
  // `(sigma_sq * poly) * exp(-r)` in matern32 and matern52).
  double eval_pair(double d2, bool need_d2_adj, double& s_term_out,
                   double k_adj, double sigma_sq) {
    const double d = (family == kGpExpQuad) ? 0.0 : std::sqrt(d2);
    switch (family) {
      case kGpExpQuad: {
        const double t = std::isfinite(q)
                             ? (d2 * q)
                             : (d2 == 0.0 ? 0.0
                                          : (-0.5 * (std::sqrt(d2) / rho) *
                                             (std::sqrt(d2) / rho)));
        const double e = std::exp(t);
        s_term_out = e * k_adj;
        if (!need_d2_adj && !rho_active) return 0.0;
        const double e_adj = 0.0 + sigma_sq * k_adj;
        const double t_adj = 0.0 + e_adj * e;
        if (rho_active && !per_dimension && std::isfinite(q))
          q_adj += t_adj * d2;
        return (need_d2_adj && std::isfinite(q)) ? (0.0 + t_adj * q) : 0.0;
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
      default: {  // kGpMatern52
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
    }
  }

  void finish_scalar(double* rho_adj_out) const {
    if (rho_active && !per_dimension && rho_adj_out) {
      double l_adj = 0.0;
      switch (family) {
        case kGpExpQuad: {
          if (!std::isfinite(q)) break;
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
        default: {  // kGpMatern52
          const double denom = 3.0 * (rho * rho);
          const double denom_adj = 0.0 - b_adj * 5.0 / (denom * denom);
          const double l2_adj = 0.0 + denom_adj * 3.0;
          l_adj = 0.0 + l2_adj * 2.0 * rho;
          l_adj -= a_adj * std::sqrt(5.0) / (rho * rho);
          break;
        }
      }
      *rho_adj_out += l_adj;
    }
  }
};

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
    const size_t x_len = static_cast<size_t>(n) * static_cast<size_t>(d);
    const bool same =
        cached_n == n && cached_d == d && cached_x.size() == x_len &&
        (x_len == 0 ||
         std::memcmp(cached_x.data(), x, x_len * sizeof(double)) == 0);
    if (!same) {
      for (size_t k = 0; k < x_len; ++k)
        stanli::checks::check_finite(fn_name, "x", x[k]);
      cached_n = n;
      cached_d = d;
      cached_x.assign(x, x + x_len);
      d2.resize(gp_pair_count(n));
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
};

// Returns the immutable prep-computed GpDistTable when present and still valid
// for the active data binding (respecting EvalState::data_rebound).
inline const GpDistTable* prep_dist_table(const KernelCtx& ctx, int64_t n,
                                          int64_t d, bool need_dist) {
  const auto* table = static_cast<const GpDistTable*>(ctx.udata);
  if (!table || table->n != n || table->d != d) return nullptr;
  if (need_dist && !table->has_dist) return nullptr;
  if (table->from_data && ctx.eval_state != nullptr &&
      ctx.eval_state->data_rebound)
    return nullptr;
  return table;
}

template <GpCov Family>
inline void write_iso_gp_pairs(int64_t n, double sigma_sq,
                               const double* __restrict arg,
                               const double* __restrict ev,
                               double* __restrict out) {
  constexpr double kThird = 1.0 / 3.0;
  for_gp_blocks(n, [&](int64_t i, int64_t j, size_t p) {
    double v = ev[p];
    if constexpr (Family == kGpMatern32) {
      const double r = -arg[p];
      v = sigma_sq * (1.0 + r) * v;
    } else if constexpr (Family == kGpMatern52) {
      const double r = -arg[p];
      v = sigma_sq * (1.0 + r + (r * r) * kThird) * v;
    } else {
      v *= sigma_sq;
    }
    out[j * n + i] = v;
    out[i * n + j] = v;
  });
}

inline void eval_iso_gp_cov(GpCov family, int64_t n, double sigma_sq,
                            double diag_val, double rho,
                            const double* __restrict d2,
                            const double* __restrict dist, size_t pairs,
                            double* __restrict out, ScratchArena* scratch) {
  for (int64_t j = 0; j < n; ++j) out[j * n + j] = diag_val;
  if (pairs == 0) return;
  ScratchMark mark(scratch);
  double* __restrict arg = mark.arena()->alloc<double>(pairs);
  double* __restrict ev = mark.arena()->alloc<double>(pairs);
  switch (family) {
    case kGpExpQuad: {
      const double s = -0.5 / (rho * rho);
      if (!std::isfinite(s)) {
        for (size_t p = 0; p < pairs; ++p) {
          if (d2[p] == 0.0) {
            arg[p] = 0.0;
          } else {
            const double z = std::sqrt(d2[p]) / rho;
            arg[p] = -0.5 * z * z;
          }
        }
        break;
      }
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
      if (pairs >= 8 && avx2::available())
        avx2::gp_iso_eval_arg(0, pairs, s, d2, arg);
      else
#endif
        for (size_t p = 0; p < pairs; ++p) arg[p] = d2[p] * s;
      break;
    }
    case kGpExponential: {
      const double s = -1.0 / rho;
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
      if (pairs >= 8 && avx2::available())
        avx2::gp_iso_eval_arg(1, pairs, s, dist, arg);
      else
#endif
        for (size_t p = 0; p < pairs; ++p) arg[p] = dist[p] * s;
      break;
    }
    case kGpMatern32: {
      const double s = std::sqrt(3.0) / rho;
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
      if (pairs >= 8 && avx2::available())
        avx2::gp_iso_eval_arg(2, pairs, s, dist, arg);
      else
#endif
        for (size_t p = 0; p < pairs; ++p) arg[p] = -(s * dist[p]);
      break;
    }
    default: {
      const double s = std::sqrt(5.0) / rho;
#ifdef STANLI_AVX2_DISPATCH_ACTIVE
      if (pairs >= 8 && avx2::available())
        avx2::gp_iso_eval_arg(3, pairs, s, dist, arg);
      else
#endif
        for (size_t p = 0; p < pairs; ++p) arg[p] = -(s * dist[p]);
      break;
    }
  }
  block_math::exp_tab_vec(arg, ev, pairs);
  switch (family) {
    case kGpExpQuad:
      write_iso_gp_pairs<kGpExpQuad>(n, sigma_sq, arg, ev, out);
      break;
    case kGpExponential:
      write_iso_gp_pairs<kGpExponential>(n, sigma_sq, arg, ev, out);
      break;
    case kGpMatern32:
      write_iso_gp_pairs<kGpMatern32>(n, sigma_sq, arg, ev, out);
      break;
    default:
      write_iso_gp_pairs<kGpMatern52>(n, sigma_sq, arg, ev, out);
      break;
  }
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

MatD gp_cov_eval_double(GpCov family, bool per_dimension, double sigma,
                        const double* rho_ptr, int64_t rho_len,
                        const double* x_raw, int64_t N, int64_t D,
                        ScratchArena* scratch = nullptr) {
  const char* fn = gp_cov_fn_name(family);
  const Eigen::Map<const VecD> x_flat(x_raw, N * D);
  if (per_dimension) {
    if (family == kGpExpQuad) {
      stanli::checks::check_positive_finite(fn, "magnitude", sigma);
      const Eigen::Map<const VecD> l_vec(rho_ptr, rho_len);
      stanli::checks::check_positive_finite(fn, "length scale", l_vec);
      if (N == 0) return MatD(0, 0);
    } else {
      if (N == 0) return MatD(0, 0);
      stanli::checks::check_not_nan(fn, "x", x_flat);
      stanli::checks::check_positive_finite(fn, "magnitude", sigma);
      const Eigen::Map<const VecD> l_vec(rho_ptr, rho_len);
      stanli::checks::check_positive_finite(fn, "length scale", l_vec);
    }
    stanli::checks::check_size_match(fn, "x dimension", D,
                                     "number of length scales", rho_len);
  } else {
    if (family == kGpExpQuad) {
      stanli::checks::check_positive(fn, "magnitude", sigma);
      stanli::checks::check_positive(fn, "length scale", rho_ptr[0]);
      if (N == 0) return MatD(0, 0);
      stanli::checks::check_not_nan(fn, "x", x_flat);
    } else {
      if (N == 0) return MatD(0, 0);
      stanli::checks::check_not_nan(fn, "x", x_flat);
      stanli::checks::check_positive_finite(fn, "magnitude", sigma);
      stanli::checks::check_positive_finite(fn, "length scale", rho_ptr[0]);
    }
  }
  const double sigma_sq = sigma * sigma;
  MatD cov(N, N);
  if (per_dimension) {
    ScratchMark mark(scratch);
    const size_t x_len = static_cast<size_t>(N * D);
    std::vector<double> scaled_heap;
    double* scaled_ptr = nullptr;
    if (scratch) {
      scaled_ptr = mark.arena()->alloc<double>(x_len);
    } else {
      scaled_heap.resize(x_len);
      scaled_ptr = scaled_heap.data();
    }
    gp_scale_points(x_raw, N, D, rho_ptr, scaled_ptr);
    const double root_3 = std::sqrt(3.0);
    const double root_5 = std::sqrt(5.0);
    for (int64_t j = 0; j < N; ++j) {
      if (family != kGpMatern32) cov(j, j) = sigma_sq;
      // Stan Math's ARD gp_matern32_cov evaluates the diagonal through
      // distance(x_scaled[j], x_scaled[j]) (producing NaN when x/rho
      // overflows to Inf), so include i == j for kGpMatern32.
      const int64_t i_start = (family == kGpMatern32) ? j : j + 1;
      for (int64_t i = i_start; i < N; ++i) {
        const double d2 = gp_sq_dist(scaled_ptr + i * D, scaled_ptr + j * D, D);
        double v = sigma_sq;
        if (family == kGpExpQuad) {
          v = sigma_sq * std::exp(-0.5 * d2);
        } else if (family == kGpExponential) {
          v = sigma_sq * std::exp(-std::sqrt(d2));
        } else if (family == kGpMatern32) {
          const double r = root_3 * std::sqrt(d2);
          v = sigma_sq * (1.0 + r) * std::exp(-r);
        } else {
          const double r = root_5 * std::sqrt(d2);
          v = sigma_sq * (1.0 + r + (5.0 / 3.0) * d2) * std::exp(-r);
        }
        cov.coeffRef(j, i) = cov.coeffRef(i, j) = v;
      }
    }
  } else {
    const double l = rho_ptr[0];
    const double neg_half_inv_l_sq = -0.5 / (l * l);
    const double neg_inv_l = -1.0 / l;
    const double root_3_inv_l = std::sqrt(3.0) / l;
    const double root_5_inv_l = std::sqrt(5.0) / l;
    const double five_thirds_inv_l_sq = (5.0 / 3.0) / (l * l);
    for (int64_t j = 0; j < N; ++j) {
      cov(j, j) = sigma_sq;
      for (int64_t i = j + 1; i < N; ++i) {
        const double d2 = gp_sq_dist(x_raw + i * D, x_raw + j * D, D);
        double v = sigma_sq;
        if (family == kGpExpQuad) {
          if (std::isfinite(neg_half_inv_l_sq)) {
            v = sigma_sq * std::exp(d2 * neg_half_inv_l_sq);
          } else {
            double d2_s = 0.0;
            for (int64_t k = 0; k < D; ++k) {
              const double u = (x_raw[i * D + k] - x_raw[j * D + k]) / l;
              d2_s += u * u;
            }
            v = sigma_sq * std::exp(-0.5 * d2_s);
          }
        } else if (family == kGpExponential) {
          v = sigma_sq * std::exp(neg_inv_l * std::sqrt(d2));
        } else if (family == kGpMatern32) {
          const double r = root_3_inv_l * std::sqrt(d2);
          v = sigma_sq * (1.0 + r) * std::exp(-r);
        } else {
          const double r = root_5_inv_l * std::sqrt(d2);
          v = sigma_sq * (1.0 + r + five_thirds_inv_l_sq * d2) * std::exp(-r);
        }
        cov.coeffRef(j, i) = cov.coeffRef(i, j) = v;
      }
    }
  }
  return cov;
}

void gp_cov_fwd(KernelCtx& ctx) {
  const int64_t N = ctx.idata[0], D = ctx.idata[1];
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  if (mode.cross || mode.family == kGpPeriodic)
    throw std::logic_error(
        "OP_GP_COV handles square non-periodic kernels only");
  const double sigma = ctx.in[1].data[0];
  const bool has_jitter = gp_cov_has_jitter(mode, ctx.n_in);
  const double jitter =
      has_jitter ? ctx.in[gp_cov_jitter_input(mode.family)].data[0] : 0.0;
  if (!mode.per_dimension &&
      (mode.family == kGpExpQuad || mode.family == kGpExponential ||
       mode.family == kGpMatern32 || mode.family == kGpMatern52)) {
    const double rho = ctx.in[2].data[0];
    const char* fn = gp_cov_fn_name(mode.family);
    stanli::checks::check_positive_finite(fn, "magnitude", sigma);
    stanli::checks::check_positive_finite(fn, "length scale", rho);
    if (N == 0) return;
    const bool need_dist = mode.family != kGpExpQuad;
    const double sigma_sq = sigma * sigma;
    const double diag_val = has_jitter ? sigma_sq + jitter : sigma_sq;
    if (mode.family == kGpExpQuad && !std::isfinite(-0.5 / (rho * rho))) {
      const double* x_raw = ctx.in[0].data;
      const Eigen::Map<const VecD> x_flat(x_raw, N * D);
      stanli::checks::check_finite(fn, "x", x_flat);
      double* out = ctx.out.data;
      for (int64_t j = 0; j < N; ++j) {
        out[j * N + j] = diag_val;
        for (int64_t i = j + 1; i < N; ++i) {
          double d2_s = 0.0;
          for (int64_t k = 0; k < D; ++k) {
            const double u = (x_raw[i * D + k] - x_raw[j * D + k]) / rho;
            d2_s += u * u;
          }
          const double v = sigma_sq * std::exp(-0.5 * d2_s);
          out[j * N + i] = v;
          out[i * N + j] = v;
        }
      }
      return;
    }
    if (const GpDistTable* table = prep_dist_table(ctx, N, D, need_dist)) {
      eval_iso_gp_cov(mode.family, N, sigma_sq, diag_val, rho, table->d2.data(),
                      need_dist ? table->dist.data() : nullptr,
                      table->d2.size(), ctx.out.data, ctx_scratch(ctx));
      return;
    }
    GpCovState local_state;
    GpCovState& st =
        ctx.state ? *static_cast<GpCovState*>(ctx.state) : local_state;
    st.ensure_d2(ctx.in[0].data, N, D, need_dist, fn);
    eval_iso_gp_cov(mode.family, N, sigma_sq, diag_val, rho, st.d2.data(),
                    need_dist ? st.dist.data() : nullptr, st.d2.size(),
                    ctx.out.data, ctx_scratch(ctx));
    return;
  }
  // Zero-heap ARD fast path for square non-periodic kernels. If any input
  // fails the precondition checks or D == 0, fall through to Stan Math so
  // every domain/size error message matches verbatim.
  if (mode.per_dimension && N > 0 && D > 0 && ctx.in[2].len == D &&
      std::isfinite(sigma) && sigma > 0.0) {
    const double* x_raw = ctx.in[0].data;
    const double* rho_ptr = ctx.in[2].data;
    bool ok = true;
    for (int64_t k = 0; k < D; ++k)
      ok = ok && std::isfinite(rho_ptr[k]) && rho_ptr[k] > 0.0;
    const int64_t x_len = N * D;
    if (mode.family == kGpExpQuad) {
      for (int64_t k = 0; k < x_len; ++k) ok = ok && std::isfinite(x_raw[k]);
    } else {
      for (int64_t k = 0; k < x_len; ++k) ok = ok && !std::isnan(x_raw[k]);
    }
    if (ok) {
      ScratchMark scratch(ctx_scratch(ctx));
      double* x_scaled =
          scratch.arena()->alloc<double>(static_cast<size_t>(x_len));
      gp_scale_points(x_raw, N, D, rho_ptr, x_scaled);
      bool scaled_finite = true;
      for (int64_t k = 0; k < x_len; ++k)
        scaled_finite = scaled_finite && std::isfinite(x_scaled[k]);
      if (scaled_finite) {
        const double sigma_sq = sigma * sigma;
        const double diag_val = has_jitter ? sigma_sq + jitter : sigma_sq;
        double* out = ctx.out.data;
        constexpr int64_t kChunk = 256;
        alignas(64) double arg[kChunk];
        alignas(64) double ev[kChunk];
        alignas(64) double poly[kChunk];
        const double root_3 = std::sqrt(3.0);
        const double root_5 = std::sqrt(5.0);
        constexpr double five_thirds = 5.0 / 3.0;
        for (int64_t j = 0; j < N; ++j) {
          out[j * N + j] = diag_val;
          const double* xj = x_scaled + j * D;
          for (int64_t i0 = j + 1; i0 < N; i0 += kChunk) {
            const int64_t m = std::min<int64_t>(N - i0, kChunk);
            for (int64_t t = 0; t < m; ++t) {
              const double d2 = gp_sq_dist(x_scaled + (i0 + t) * D, xj, D);
              if (mode.family == kGpExpQuad) {
                arg[t] = d2 * -0.5;
              } else if (mode.family == kGpExponential) {
                arg[t] = -std::sqrt(d2);
              } else if (mode.family == kGpMatern32) {
                arg[t] = -(root_3 * std::sqrt(d2));
              } else {
                const double r = root_5 * std::sqrt(d2);
                arg[t] = -r;
                poly[t] = 1.0 + r + five_thirds * d2;
              }
            }
            block_math::exp_tab_vec(arg, ev, static_cast<size_t>(m));
            for (int64_t t = 0; t < m; ++t) {
              const double scale = mode.family == kGpMatern32   ? (1.0 - arg[t])
                                   : mode.family == kGpMatern52 ? poly[t]
                                                                : 1.0;
              const double v = sigma_sq * scale * ev[t];
              out[j * N + i0 + t] = v;
              out[(i0 + t) * N + j] = v;
            }
          }
        }
        return;
      }
    }
  }
  MatD c =
      gp_cov_eval_double(mode.family, mode.per_dimension, sigma, ctx.in[2].data,
                         ctx.in[2].len, ctx.in[0].data, N, D, ctx_scratch(ctx));
  if (has_jitter) {
    for (int64_t i = 0; i < N; ++i) c(i, i) += jitter;
  }
  MapM(ctx.out.data, N, N) = c;
}

// Square GP pullback matching Stan Math's rev callback (inactive x, scalar
// exp_quad) and prim templates (ARD, active x, matern32/52, exponential).
void gp_cov_replay_bwd(KernelCtx& ctx) {
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  const int64_t N = ctx.idata[0], D = ctx.idata[1];
  if (N == 0) return;

  const bool ard = mode.per_dimension;
  const bool has_jitter = gp_cov_has_jitter(mode, ctx.n_in);
  const int jitter_input = gp_cov_jitter_input(mode.family);

  const bool x_active = ctx.in_adj[0].data != nullptr;
  const bool sigma_active = ctx.in_adj[1].data != nullptr;
  const bool rho_active = ctx.in_adj[2].data != nullptr;
  const bool jitter_active = has_jitter && ctx.in_adj[jitter_input].data;
  if (!x_active && !sigma_active && !rho_active && !jitter_active) return;

  const double* x_raw = ctx.in[0].data;
  const double sigma = ctx.in[1].data[0];
  const double sigma_sq = sigma * sigma;
  const double* rho_ptr = ctx.in[2].data;
  const double rho = ard ? 0.0 : rho_ptr[0];
  const double* out = ctx.out.data;
  const double* adj = ctx.out_adj_vec.data;

  if (jitter_active) {
    double jitter_adj = 0.0;
    for (int64_t j = N - 1; j >= 0; --j) jitter_adj += adj[j * N + j];
    ctx.in_adj[jitter_input].data[0] += jitter_adj;
  }

  // Exact scaled-difference path for isotropic exp_quad when -0.5 / rho^2
  // overflows (matching gp_cov_fwd): scales (x_i - x_j) / rho before squaring
  // so distinct tiny points retain full value and x/rho gradients.
  if (!ard && mode.family == kGpExpQuad && !std::isfinite(-0.5 / (rho * rho))) {
    double s_adj = 0.0;
    if (sigma_active)
      for (int64_t j = 0; j < N; ++j) s_adj += adj[j * N + j];
    for_gp_blocks(N, [&](int64_t i, int64_t j, size_t) {
      double d2_s = 0.0;
      for (int64_t k = 0; k < D; ++k) {
        const double u = (x_raw[i * D + k] - x_raw[j * D + k]) / rho;
        d2_s += u * u;
      }
      const double e = std::exp(-0.5 * d2_s);
      const double k_adj = (0.0 + adj[j * N + i]) + adj[i * N + j];
      if (sigma_active) s_adj += e * k_adj;
      if (!std::isfinite(d2_s) || e == 0.0 || k_adj == 0.0) return;
      const double e_adj = sigma_sq * k_adj;
      const double factor = e_adj * e;
      for (int64_t k = 0; k < D; ++k) {
        const double u = (x_raw[i * D + k] - x_raw[j * D + k]) / rho;
        if (u == 0.0) continue;
        if (x_active) {
          const double dx = (-factor * u) / rho;
          ctx.in_adj[0].data[i * D + k] += dx;
          ctx.in_adj[0].data[j * D + k] -= dx;
        }
        if (rho_active) {
          // Use mantissa/exponent separation on this cold tiny-rho path so
          // neither factor*u*u underflows nor u/rho overflows.
          int ef = 0, eu = 0, er = 0;
          const double mf = std::frexp(factor, &ef);
          const double mu = std::frexp(u, &eu);
          const double mr = std::frexp(rho, &er);
          ctx.in_adj[2].data[0] +=
              std::ldexp((mf * mu * mu) / mr, ef + 2 * eu - er);
        }
      }
    });
    if (sigma_active) ctx.in_adj[1].data[0] += s_adj * 2.0 * sigma;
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
    if (rho_active) {
      const double rho3 = rho * rho * rho;
      if (std::isnormal(rho3)) {
        ctx.in_adj[2].data[0] += adjl / rho3;
      } else if (adjl != 0.0) {
        ctx.in_adj[2].data[0] += ((adjl / rho) / rho) / rho;
      }
    }
    return;
  }

  // General prim-template reverse sweep (covers active x, ARD, matern32/52,
  // and exponential).
  ScratchMark scratch(ctx_scratch(ctx));
  const bool need_x_new = ard && (x_active || rho_active);
  double* x_scaled = nullptr;
  if (ard) {
    x_scaled = scratch.arena()->alloc<double>(static_cast<size_t>(N * D));
    gp_scale_points(x_raw, N, D, rho_ptr, x_scaled);
  }
  const double* x = ard ? x_scaled : x_raw;

  double* x_work =
      (ard ? need_x_new : x_active)
          ? scratch.arena()->alloc_zero<double>(static_cast<size_t>(N * D))
          : nullptr;
  const bool need_d2_adj = x_work != nullptr;

  GpHyperState hs;
  // In prim gp_matern32_cov ARD, the inner loop includes the diagonal i == j.
  const bool include_diag = (mode.family == kGpMatern32 && ard);
  // In the inactive-x oracle, sigma/rho are always bound as var for
  // non-periodic families.
  hs.init(mode.family, ard, rho, rho_active && !ard);

  double s_adj = 0.0;
  if (!include_diag && sigma_active) {
    if (!has_jitter) {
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
    const double d2_adj =
        hs.eval_pair(d2, need_d2_adj, s_term, k_adj, sigma_sq);
    if (sigma_active) s_adj += s_term;
    if (need_d2_adj)
      gp_sq_dist_bwd(x + i * D, x + j * D, D, d2_adj, x_work + i * D,
                     x_work + j * D);
  });

  if (ard) {
    double* r_adj =
        rho_active ? scratch.arena()->alloc_zero<double>(static_cast<size_t>(D))
                   : nullptr;
    if (x_work)
      gp_divide_columns_bwd(x_raw, N, D, rho_ptr, x_work,
                            x_active ? ctx.in_adj[0].data : nullptr, r_adj);
    if (rho_active)
      for (int64_t d = 0; d < D; ++d) ctx.in_adj[2].data[d] += r_adj[d];
  } else {
    if (x_active)
      for (int64_t k = 0; k < N * D; ++k) ctx.in_adj[0].data[k] += x_work[k];
    hs.finish_scalar(rho_active ? ctx.in_adj[2].data : nullptr);
  }
  if (sigma_active) ctx.in_adj[1].data[0] += s_adj * 2.0 * sigma;
}

// Vectorized analytic fixed-location ARD pullback for square non-periodic
// kernels, reusing the forward output matrix K (off-diagonal entries have no
// jitter) and unit-stride SoA scaled points so no std::exp replay runs.
// Returns false if preconditions fail or any accumulated adjoint is non-finite.
bool gp_cov_ard_bwd(KernelCtx& ctx, GpCovMode mode, bool has_jitter,
                    int jitter_input) {
  const int64_t N = ctx.idata[0], D = ctx.idata[1];
  if (N <= 0 || D <= 0 || ctx.in[2].len != D) return false;
  const double sigma = ctx.in[1].data[0];
  if (!std::isfinite(sigma) || sigma <= 0.0) return false;
  const double sigma_sq = sigma * sigma;
  if (!std::isnormal(sigma_sq)) return false;
  const double* rho_ptr = ctx.in[2].data;
  for (int64_t k = 0; k < D; ++k) {
    if (!std::isfinite(rho_ptr[k]) || rho_ptr[k] <= 0.0 ||
        !std::isnormal(rho_ptr[k]))
      return false;
  }
  const double* x_raw = ctx.in[0].data;
  const int64_t x_len = N * D;
  if (mode.family == kGpExpQuad) {
    for (int64_t k = 0; k < x_len; ++k)
      if (!std::isfinite(x_raw[k])) return false;
  } else {
    for (int64_t k = 0; k < x_len; ++k)
      if (std::isnan(x_raw[k])) return false;
  }

  const bool sigma_active = ctx.in_adj[1].data != nullptr;
  const bool rho_active = ctx.in_adj[2].data != nullptr;
  const bool jitter_active = has_jitter && ctx.in_adj[jitter_input].data;
  if (!sigma_active && !rho_active && !jitter_active) return true;

  ScratchMark scratch(ctx_scratch(ctx));
  // SoA scaled points x_s[k * N + i] = x_raw[i * D + k] / rho_ptr[k] so inner
  // loops over rows i run unit-stride across every dimension k.
  double* x_s = rho_active
                    ? scratch.arena()->alloc<double>(static_cast<size_t>(x_len))
                    : nullptr;
  double* rho_acc =
      rho_active ? scratch.arena()->alloc_zero<double>(static_cast<size_t>(D))
                 : nullptr;
  if (rho_active) {
    for (int64_t i = 0; i < N; ++i) {
      for (int64_t k = 0; k < D; ++k) {
        const double v = x_raw[i * D + k] / rho_ptr[k];
        if (!std::isfinite(v)) return false;
        x_s[k * N + i] = v;
      }
    }
  } else if (sigma_active) {
    for (int64_t i = 0; i < N; ++i) {
      for (int64_t k = 0; k < D; ++k) {
        const double v = x_raw[i * D + k] / rho_ptr[k];
        if (!std::isfinite(v)) return false;
      }
    }
  }

  const double* __restrict out = ctx.out.data;
  const double* __restrict adj = ctx.out_adj_vec.data;
  double cov_sum = 0.0;

  if (rho_active || sigma_active) {
    constexpr int64_t kChunk = 256;
    alignas(64) double d2_buf[kChunk];
    alignas(64) double coeff_buf[kChunk];
    const double root_3 = std::sqrt(3.0);
    const double root_5 = std::sqrt(5.0);
    auto run_ard = [&](auto fam_tag) -> bool {
      constexpr GpCov Fam = decltype(fam_tag)::value;
      for (int64_t j = 0; j < N; ++j) {
        const double* __restrict out_j = out + j * N;
        const double* __restrict adj_j = adj + j * N;
        for (int64_t i0 = j + 1; i0 < N; i0 += kChunk) {
          const int64_t m = std::min<int64_t>(N - i0, kChunk);
          if constexpr (Fam != kGpExpQuad) {
            if (rho_active) {
              {
                const double x0j = x_s[j];
                const double* __restrict x0 = x_s + i0;
                for (int64_t t = 0; t < m; ++t) {
                  const double u = x0[t] - x0j;
                  d2_buf[t] = u * u;
                }
              }
              for (int64_t k = 1; k < D; ++k) {
                const double xkj = x_s[k * N + j];
                const double* __restrict xk = x_s + k * N + i0;
                for (int64_t t = 0; t < m; ++t) {
                  const double u = xk[t] - xkj;
                  d2_buf[t] += u * u;
                }
              }
            }
          }
          double chunk_cov = 0.0;
          for (int64_t t = 0; t < m; ++t) {
            const int64_t i = i0 + t;
            const double k_ij = out_j[i];
            const double adj_sym = adj[i * N + j] + adj_j[i];
            const double w = k_ij * adj_sym;
            if (sigma_active && adj_sym != 0.0 &&
                (!std::isnormal(k_ij) || !std::isnormal(w)))
              return false;
            chunk_cov += w;
            if (rho_active) {
              if constexpr (Fam == kGpExpQuad) {
                coeff_buf[t] = w;
              } else if constexpr (Fam == kGpExponential) {
                const double d = std::sqrt(d2_buf[t]);
                coeff_buf[t] = d > 0.0 ? (w / d) : 0.0;
              } else if constexpr (Fam == kGpMatern32) {
                const double r = root_3 * std::sqrt(d2_buf[t]);
                coeff_buf[t] = w * (3.0 / (1.0 + r));
              } else {
                const double r = root_5 * std::sqrt(d2_buf[t]);
                coeff_buf[t] = w * (5.0 * (1.0 + r) / (3.0 + 3.0 * r + r * r));
              }
            }
          }
          cov_sum += chunk_cov;
          if (rho_active) {
            for (int64_t k = 0; k < D; ++k) {
              const double xkj = x_s[k * N + j];
              const double* __restrict xk = x_s + k * N + i0;
              double rk = 0.0;
              for (int64_t t = 0; t < m; ++t) {
                const double u = xk[t] - xkj;
                rk += coeff_buf[t] * (u * u);
              }
              rho_acc[k] += rk;
            }
          }
        }
      }
      return true;
    };
    const bool ok =
        mode.family == kGpExpQuad
            ? run_ard(std::integral_constant<GpCov, kGpExpQuad>{})
        : mode.family == kGpExponential
            ? run_ard(std::integral_constant<GpCov, kGpExponential>{})
        : mode.family == kGpMatern32
            ? run_ard(std::integral_constant<GpCov, kGpMatern32>{})
            : run_ard(std::integral_constant<GpCov, kGpMatern52>{});
    if (!ok) return false;
  }

  double diag_adj_sum = 0.0;
  for (int64_t j = N - 1; j >= 0; --j) diag_adj_sum += adj[j * N + j];
  // Match gp_cov_replay_bwd's diagonal term (diag_adj_sum * 2 * sigma) so
  // n == 1 and diagonal-dominated ARD calls agree bit-for-bit.
  const double sigma_adj = (cov_sum * 2.0 / sigma) + diag_adj_sum * 2.0 * sigma;
  if ((sigma_active && !std::isfinite(sigma_adj)) ||
      (jitter_active && !std::isfinite(diag_adj_sum)))
    return false;
  if (rho_active) {
    for (int64_t k = 0; k < D; ++k) {
      rho_acc[k] /= rho_ptr[k];
      if (!std::isfinite(rho_acc[k])) return false;
    }
    for (int64_t k = 0; k < D; ++k) ctx.in_adj[2].data[k] += rho_acc[k];
  }
  if (sigma_active) ctx.in_adj[1].data[0] += sigma_adj;
  if (jitter_active) ctx.in_adj[jitter_input].data[0] += diag_adj_sum;
  return true;
}

// Analytic fixed-location pullbacks for exp_quad, exponential, matern32, and
// matern52 (with optional fused diagonal jitter), reusing cached pairwise
// squared distances / distances from GpCovState for isotropic calls and a
// vectorized SoA pullback for ARD calls.
void gp_cov_bwd(KernelCtx& ctx) {
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  if (mode.cross || mode.family == kGpPeriodic)
    throw std::logic_error(
        "OP_GP_COV handles square non-periodic kernels only");
  const bool has_jitter = gp_cov_has_jitter(mode, ctx.n_in);
  const int jitter_input = gp_cov_jitter_input(mode.family);
  const double sigma = ctx.in[1].data[0];
  if (mode.per_dimension) {
    if (!ctx.in_adj[0].data &&
        gp_cov_ard_bwd(ctx, mode, has_jitter, jitter_input))
      return;
    gp_cov_replay_bwd(ctx);
    return;
  }
  if (ctx.in_adj[0].data || !std::isnormal(sigma * sigma)) {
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
  const bool need_dist = mode.family != kGpExpQuad;
  const double* d2_ptr = nullptr;
  const double* dist_ptr = nullptr;
  GpCovState local_state;
  if (const GpDistTable* table = prep_dist_table(ctx, n, d, need_dist)) {
    d2_ptr = table->d2.data();
    dist_ptr = need_dist ? table->dist.data() : nullptr;
  } else {
    GpCovState& st =
        ctx.state ? *static_cast<GpCovState*>(ctx.state) : local_state;
    st.ensure_d2(ctx.in[0].data, n, d, need_dist, gp_cov_fn_name(mode.family));
    d2_ptr = st.d2.data();
    dist_ptr = need_dist ? st.dist.data() : nullptr;
  }

  const double* __restrict out = ctx.out.data;
  const double* __restrict adj = ctx.out_adj_vec.data;
  double covariance_sum = 0.0;
  double rho_accum = 0.0;
  constexpr int64_t kBlock = 10;
  auto bwd_blocks =
      [&](auto fam_tag, double scale,
          const double* __restrict src) -> std::pair<double, double> {
    constexpr GpCov Fam = decltype(fam_tag)::value;
    double cov_sum = 0.0, rho_sum = 0.0;
    size_t p = 0;
    for (int64_t jb = 0; jb < n; jb += kBlock) {
      const int64_t j_end = std::min(n, jb + kBlock);
      for (int64_t ib = jb; ib < n; ib += kBlock) {
        const int64_t i_end = std::min(n, ib + kBlock);
        for (int64_t j = jb; j < j_end; ++j) {
          int64_t i = std::max(ib, j + 1);
          const double* __restrict out_j = out + j * n;
          const double* __restrict adj_j = adj + j * n;
          size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(n) +
                           static_cast<size_t>(j);
          double col_cov = 0.0, col_rho = 0.0;
          for (; i < i_end; ++i, ++p, row_off += static_cast<size_t>(n)) {
            const double k_ij = out_j[i];
            const double w = k_ij * (adj[row_off] + adj_j[i]);
            col_cov += w;
            if constexpr (Fam == kGpExpQuad || Fam == kGpExponential) {
              col_rho += w * src[p];
            } else if constexpr (Fam == kGpMatern32) {
              const double r = scale * src[p];
              if (r > 0.0 && k_ij > 0.0) col_rho += w * (r * r / (1.0 + r));
            } else {
              const double r = scale * src[p];
              if (r > 0.0 && k_ij > 0.0) {
                const double r2 = r * r;
                col_rho += w * (r2 * (1.0 + r) / (3.0 + 3.0 * r + r2));
              }
            }
          }
          cov_sum += col_cov;
          rho_sum += col_rho;
        }
      }
    }
    return {cov_sum, rho_sum};
  };
  if (mode.family == kGpExpQuad) {
    std::tie(covariance_sum, rho_accum) =
        bwd_blocks(std::integral_constant<GpCov, kGpExpQuad>{}, 1.0, d2_ptr);
    rho_accum /= (rho * rho * rho);
  } else if (mode.family == kGpExponential) {
    std::tie(covariance_sum, rho_accum) = bwd_blocks(
        std::integral_constant<GpCov, kGpExponential>{}, 1.0, dist_ptr);
    rho_accum /= (rho * rho);
  } else if (mode.family == kGpMatern32) {
    std::tie(covariance_sum, rho_accum) =
        bwd_blocks(std::integral_constant<GpCov, kGpMatern32>{},
                   std::sqrt(3.0) / rho, dist_ptr);
    rho_accum /= rho;
  } else {
    std::tie(covariance_sum, rho_accum) =
        bwd_blocks(std::integral_constant<GpCov, kGpMatern52>{},
                   std::sqrt(5.0) / rho, dist_ptr);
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
