// Square GP covariance kernels (gp_exp_quad_cov, gp_exponential_cov,
// gp_matern32_cov, gp_matern52_cov) with pure-double forward and reverse
// passes. Cross forms and gp_periodic_cov live in runtime/stdlib/matrix/.
// Pullbacks reuse cached pairwise squared distances / distances for
// fixed-location isotropic calls and replay Stan Math's reverse sweeps for
// ARD and active-location paths.
#include <stanli/block_math_prim.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math/prim/err/check_finite.hpp>
#include <stan/math/prim/err/check_positive_finite.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/gp_exp_quad_cov.hpp>
#include <stan/math/prim/fun/gp_exponential_cov.hpp>
#include <stan/math/prim/fun/gp_matern32_cov.hpp>
#include <stan/math/prim/fun/gp_matern52_cov.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace stanli {
namespace {

constexpr size_t kGpVecExpMinPairs = 16;

#if defined(__aarch64__) || defined(_M_ARM64)
// 2-lane NEON exp_tab matching block_math::exp_tab (<= 1 ULP, 99.8%
// bit-exact vs Apple libm) for |x| <= kExpTabMaxAbs.
[[gnu::always_inline]] inline float64x2_t gp_exp_tab_f64x2(
    float64x2_t x) noexcept {
  const float64x2_t shift = vdupq_n_f64(block_math::kRoundShift);
  const float64x2_t z =
      vaddq_f64(vmulq_f64(x, vdupq_n_f64(block_math::kExpInvLn2N)), shift);
  const float64x2_t kd = vsubq_f64(z, shift);
  const uint64x2_t ki =
      vsubq_u64(vreinterpretq_u64_f64(z),
                vdupq_n_u64(veclift::math_tables::kRoundShiftBits));
  const float64x2_t r =
      vsubq_f64(vsubq_f64(x, vmulq_f64(kd, vdupq_n_f64(block_math::kExpTabHi))),
                vmulq_f64(kd, vdupq_n_f64(block_math::kExpTabLo)));
  const uint64x2_t idx = vandq_u64(ki, vdupq_n_u64(127));
  const auto* e0 = &block_math::kExpTab[vgetq_lane_u64(idx, 0)];
  const auto* e1 = &block_math::kExpTab[vgetq_lane_u64(idx, 1)];
  const float64x2_t row0 = vld1q_f64(reinterpret_cast<const double*>(e0));
  const float64x2_t row1 = vld1q_f64(reinterpret_cast<const double*>(e1));
  const float64x2_t tail = vtrn1q_f64(row0, row1);
  const uint64x2_t sbits = vreinterpretq_u64_f64(vtrn2q_f64(row0, row1));
  const float64x2_t s =
      vreinterpretq_f64_u64(vaddq_u64(sbits, vshlq_n_u64(ki, 45)));
  const float64x2_t r2 = vmulq_f64(r, r);
  const float64x2_t r4 = vmulq_f64(r2, r2);
  const float64x2_t c23 = vfmaq_f64(vdupq_n_f64(block_math::kExpC2), r,
                                    vdupq_n_f64(block_math::kExpC3));
  const float64x2_t c45 = vfmaq_f64(vdupq_n_f64(block_math::kExpC4), r,
                                    vdupq_n_f64(block_math::kExpC5));
  const float64x2_t p = vaddq_f64(
      vaddq_f64(vaddq_f64(tail, r), vmulq_f64(r2, c23)), vmulq_f64(r4, c45));
  return vfmaq_f64(s, s, p);
}
#endif

inline void gp_vec_exp(const double* __restrict in, double* __restrict out,
                       size_t n) {
  if (n == 0) return;
#if defined(__aarch64__) || defined(_M_ARM64)
  // Vectorized table-driven exp_tab (<= 1 ULP, 0 ULP on 99.8% of inputs vs
  // Apple libm) with exact std::exp fallback for |x| > 700, +-Inf, and NaN so
  // ill-conditioned GP Cholesky factors (e.g. brms_gp) stay well within gate.
  const float64x2_t max_abs = vdupq_n_f64(block_math::kExpTabMaxAbs);
  const float64x2_t zero = vdupq_n_f64(0.0);
  uint64x2_t all_ok = vdupq_n_u64(~uint64_t{0});
  size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const float64x2_t x0 = vld1q_f64(in + i);
    const float64x2_t x1 = vld1q_f64(in + i + 2);
    const uint64x2_t ok0 = vcaleq_f64(x0, max_abs);
    const uint64x2_t ok1 = vcaleq_f64(x1, max_abs);
    all_ok = vandq_u64(all_ok, vandq_u64(ok0, ok1));
    vst1q_f64(out + i, gp_exp_tab_f64x2(vbslq_f64(ok0, x0, zero)));
    vst1q_f64(out + i + 2, gp_exp_tab_f64x2(vbslq_f64(ok1, x1, zero)));
  }
  for (; i + 2 <= n; i += 2) {
    const float64x2_t x0 = vld1q_f64(in + i);
    const uint64x2_t ok0 = vcaleq_f64(x0, max_abs);
    all_ok = vandq_u64(all_ok, ok0);
    vst1q_f64(out + i, gp_exp_tab_f64x2(vbslq_f64(ok0, x0, zero)));
  }
  if (i < n) {
    out[i] = block_math::exp_scalar(in[i]);
  }
  if ((vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) == 0)
      [[unlikely]] {
    for (size_t j = 0; j < n; ++j)
      if (!(std::fabs(in[j]) <= block_math::kExpTabMaxAbs))
        out[j] = std::exp(in[j]);
  }
#else
  // Vectorized table-driven exp_tab (<= 0.501 ULP) rather than block_exp's
  // 2-ULP SSE2 polynomial so ill-conditioned GP Cholesky factors keep
  // sub-1e-9 log-density parity on baseline x86-64 builds.
  uint32_t tail = 0;
  STANLI_LANES
  for (size_t i = 0; i < n; ++i) {
    const double x = in[i];
    const bool ok = std::fabs(x) <= block_math::kExpTabMaxAbs;
    tail |= ok ? 0u : 1u;
    out[i] = block_math::exp_tab(ok ? x : 0.0);
  }
  // Preserve exact std::exp rounding in subnormal/underflow/overflow tails
  // (e.g. exp(-737) scaled by sigma^2 = 1e300).
  if (tail) [[unlikely]] {
    for (size_t i = 0; i < n; ++i)
      if (!(std::fabs(in[i]) <= block_math::kExpTabMaxAbs))
        out[i] = std::exp(in[i]);
  }
#endif
}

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
std::vector<VecD> gp_points(const KernelCtx& ctx) {
  const int64_t D = ctx.idata[1];
  const int64_t N = ctx.idata[0];
  std::vector<VecD> pts;
  pts.reserve(static_cast<size_t>(N));
  const double* base = ctx.in[0].data;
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
        const double t = d2 * q;
        const double e = std::exp(t);
        s_term_out = e * k_adj;
        if (!need_d2_adj && !rho_active) return 0.0;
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
};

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
        if (sigma_sq == 1.0) {
          for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
            const double v = ev[p];
            out[j * N + i] = v;
            out[i * N + j] = v;
          });
        } else {
          for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
            const double v = sigma_sq * ev[p];
            out[j * N + i] = v;
            out[i * N + j] = v;
          });
        }
      } else {
        if (sigma_sq == 1.0) {
          for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
            const double v = std::exp(st.d2[p] * neg_half_inv_rho_sq);
            out[j * N + i] = v;
            out[i * N + j] = v;
          });
        } else {
          for_gp_blocks(N, [&](int64_t i, int64_t j, size_t p) {
            const double v =
                sigma_sq * std::exp(st.d2[p] * neg_half_inv_rho_sq);
            out[j * N + i] = v;
            out[i * N + j] = v;
          });
        }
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
        for (int64_t j = 0; j < N; ++j) out[j * N + j] = diag_val;
        if (mode.family == kGpExpQuad) {
          for_gp_blocks(N, [&](int64_t i, int64_t j, size_t) {
            const double d2 = gp_sq_dist(x_scaled + i * D, x_scaled + j * D, D);
            const double v = sigma_sq * std::exp(d2 * -0.5);
            out[j * N + i] = v;
            out[i * N + j] = v;
          });
        } else if (mode.family == kGpExponential) {
          for_gp_blocks(N, [&](int64_t i, int64_t j, size_t) {
            const double dist =
                std::sqrt(gp_sq_dist(x_scaled + i * D, x_scaled + j * D, D));
            const double v = sigma_sq * std::exp(-dist);
            out[j * N + i] = v;
            out[i * N + j] = v;
          });
        } else if (mode.family == kGpMatern32) {
          const double root_3 = std::sqrt(3.0);
          for_gp_blocks(N, [&](int64_t i, int64_t j, size_t) {
            const double dist =
                std::sqrt(gp_sq_dist(x_scaled + i * D, x_scaled + j * D, D));
            const double r = root_3 * dist;
            const double v = sigma_sq * (1.0 + r) * std::exp(-r);
            out[j * N + i] = v;
            out[i * N + j] = v;
          });
        } else {
          const double root_5 = std::sqrt(5.0);
          constexpr double five_thirds = 5.0 / 3.0;
          for_gp_blocks(N, [&](int64_t i, int64_t j, size_t) {
            const double d2 = gp_sq_dist(x_scaled + i * D, x_scaled + j * D, D);
            const double dist = std::sqrt(d2);
            const double r = root_5 * dist;
            const double v =
                sigma_sq * (1.0 + r + five_thirds * d2) * std::exp(-r);
            out[j * N + i] = v;
            out[i * N + j] = v;
          });
        }
        return;
      }
    }
  }
  auto pts = gp_points(ctx);
  MatD c =
      mode.per_dimension
          ? gp_cov_call(mode.family, sigma, gp_length_scales(ctx.in[2]), pts)
          : gp_cov_call(mode.family, sigma, ctx.in[2].data[0], pts);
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

// Analytic fixed-location pullbacks for exp_quad, exponential, matern32, and
// matern52 (with optional fused diagonal jitter), reusing cached pairwise
// squared distances / distances from GpCovState.
void gp_cov_bwd(KernelCtx& ctx) {
  const GpCovMode mode = GpCovMode::of(ctx.variant);
  if (mode.cross || mode.family == kGpPeriodic)
    throw std::logic_error(
        "OP_GP_COV handles square non-periodic kernels only");
  const bool has_jitter = gp_cov_has_jitter(mode, ctx.n_in);
  const int jitter_input = gp_cov_jitter_input(mode.family);
  const double sigma = ctx.in[1].data[0];
  if (mode.per_dimension || ctx.in_adj[0].data ||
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
