// ordered_logistic, ordered_probit and the GLMs on the nested tape
// (binomial_logit_glm, categorical_logit_glm, ordered_logistic_glm), split
// from matrix_fns.cpp; see matrix_fns_impl.hpp.
#include <stanli/block_spans.hpp>

#include "matrix_fns_impl.hpp"
#include "std_normal_lcdf.hpp"

namespace stanli {
namespace {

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
// here. That is why this file, matrix_wiener.cpp and matrix_tail_cdf.cpp,
// not densities.cpp, are where the tail goes.

// ---- the two the recorder cannot take ----------------------------------
// ordered_probit does `c_vec[i].coeff(0) - lambda_vec[i]` and wiener
// `res *= 0.0` on the scalar type. var has those operators; rvar
// deliberately does not (see recorder.hpp), so they live here (wiener in
// matrix_wiener.cpp).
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

}  // namespace

namespace STANLI_KERNEL_ISA {

void register_matrix_ordered_kernels() {
  register_kernel(OP_ORDERED_LOGISTIC_LPMF, Kernel{ologistic_fwd, ologistic_bwd,
                                                   recorded_tail_scratch<2>});
  register_kernel(OP_ORDERED_PROBIT_LPMF,
                  Kernel{oprobit_fwd, oprobit_bwd, oprobit_scratch});
  register_kernel(
      OP_BINOMIAL_LOGIT_GLM_LPMF,
      Kernel{blglm_fwd, tail_density_bwd<3>, tail_density_scratch<3>, nullptr,
             backward_reads_none});
  register_kernel(OP_CATEGORICAL_LOGIT_GLM_LPMF,
                  Kernel{clglm_fwd, clglm_bwd, clglm_scratch, nullptr,
                         backward_reads_none, adj_overwrite_first_n<3>});
  register_kernel(OP_ORDERED_LOGISTIC_GLM_LPMF,
                  Kernel{olglm_fwd, olglm_bwd, recorded_tail_scratch<3>});
}

}  // namespace STANLI_KERNEL_ISA

}  // namespace stanli
