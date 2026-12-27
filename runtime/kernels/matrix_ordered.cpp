// ordered_logistic and ordered_probit with one cutpoint vector, and
// categorical_logit_glm and ordered_logistic_glm, split from matrix_fns.cpp;
// see matrix_fns_impl.hpp.
#include <stanli/eigen_instances.hpp>  // first: see the header

#include <cmath>
#include <cstdint>
#include <stanli/block_math.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/short_lse.hpp>

#include "matrix_fns_impl.hpp"

// Some Stan Math headers below call these without including them.
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/prim/functor/operands_and_partials.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <stan/math/prim/prob/categorical_logit_glm_lpmf.hpp>
#include <stan/math/prim/prob/ordered_logistic_glm_lpmf.hpp>
#include <stan/math/prim/prob/ordered_logistic_lpmf.hpp>
#include <stan/math/prim/prob/ordered_probit_lpmf.hpp>
#include <stan/math/prim/prob/std_normal_lcdf.hpp>
#include "std_normal_lcdf.hpp"

namespace stanli {
namespace {

// ordered_logistic/ordered_probit(y | lambda, c) with one cutpoint vector:
// the integer outcomes prefix idata, followed by the shared vector-layout
// payload. A call with an array of cutpoint vectors runs
// runtime/stdlib/matrix/ordered_logistic.stanfunctions or
// ordered_probit.stanfunctions instead.
enum OrderedKind { kOrderedLogistic, kOrderedProbit };

VectorizedLayout ordered_layout(const KernelCtx& ctx) {
  const VectorizedLayout layout = vectorized_layout(ctx.idata, ctx.n_idata, 1);
  if (layout.is_array(0) || layout.width != ctx.in[1].len)
    throw std::logic_error(
        "an ordered density with an array of cutpoint vectors runs the "
        "stdlib");
  return layout;
}

// Validate cutpoints and scalar location when y is empty for ordered_probit:
// Stan supports ordered_probit(array[] int | real, vector), whereas Stan Math's
// ordered_probit_lpmf sets N = size(lambda) and would index y[0] out of bounds
// for empty y with scalar lambda.
void validate_oprobit_empty_y(const KernelCtx& ctx) {
  static constexpr const char* fn = "ordered_probit";
  const CMapV cutpoints(ctx.in[1].data, ctx.in[1].len);
  stanli::checks::check_nonzero_size(fn, "Cut-points", cutpoints);
  stanli::checks::check_nonzero_size(fn, "First cutpoint set", cutpoints);
  stanli::checks::check_ordered(fn, "Cut-points", cutpoints);
  if (cutpoints.size() > 1)
    stanli::checks::check_finite(fn, "Final cut point",
                                 cutpoints(cutpoints.size() - 1));
  stanli::checks::check_finite(fn, "First cut point", cutpoints(0));
  stanli::checks::check_finite(fn, "Location parameter", ctx.in[0].data[0]);
}

// Stan Math on doubles, for the calls that the closed forms below leave to
// it: ordered_logistic with every argument data under propto, which gives 0
// after the checks, and ordered_probit with no locations. Neither has a
// derivative to propagate.
template <OrderedKind Kind>
double ordered_prim(const KernelCtx& ctx) {
  const VectorizedLayout layout = ordered_layout(ctx);
  const int64_t N = layout.n_outcomes;
  if (N == 0 && ctx.in[0].len == 1) {
    if constexpr (Kind == kOrderedLogistic) {
      // Stan has no ordered_logistic(array[] int | real, ...) signature, so
      // len == 1 here is vector[1] lambda; match CmdStan's size check before
      // any cutpoint check or indexing of empty y.
      stanli::checks::check_size_match("ordered_logistic", "Integers", 0,
                                       "Locations", 1);
    } else {
      validate_oprobit_empty_y(ctx);
    }
    return 0.0;
  }
  const std::vector<int> y(ctx.idata, ctx.idata + N);
  const CMapV location(ctx.in[0].data, ctx.in[0].len);
  const CMapV cutpoints(ctx.in[1].data, ctx.in[1].len);
  if constexpr (Kind == kOrderedLogistic)
    return location.size() == 1 ? stan::math::ordered_logistic_lpmf<true>(
                                      y, location(0), cutpoints)
                                : stan::math::ordered_logistic_lpmf<true>(
                                      y, location, cutpoints);
  else
    return location.size() == 1
               ? stan::math::ordered_probit_lpmf<false>(y, location(0),
                                                        cutpoints)
               : stan::math::ordered_probit_lpmf<false>(y, location, cutpoints);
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

// Canonical per-class log-probability and pullback helpers shared by
// ordered_logistic_accum_row (HasP = false, evaluates num / (1 + e)) and
// ordered_chunk_spans (HasP = true, using precomputed p = e / (1 + e)).
template <bool NeedGrad, bool HasP, typename Emit>
[[gnu::always_inline]] inline double ordered_logistic_row_first(
    double cut1, double e1, double l1, double p1, Emit&& emit_cut1) {
  if constexpr (NeedGrad) {
    const double d2 = HasP ? (cut1 > 0.0 ? 1.0 - p1 : p1)
                           : ((cut1 > 0.0 ? 1.0 : e1) / (1.0 + e1));
    emit_cut1(d2);
  }
  return (cut1 > 0.0 ? -cut1 : 0.0) - l1;
}

template <bool NeedGrad, bool HasP, typename Emit>
[[gnu::always_inline]] inline double ordered_logistic_row_last(
    double cut2, double e2, double l2, double p2, Emit&& emit_cut2) {
  if constexpr (NeedGrad) {
    const double inv2 = HasP ? (cut2 > 0.0 ? p2 : 1.0 - p2)
                             : ((cut2 > 0.0 ? e2 : 1.0) / (1.0 + e2));
    emit_cut2(inv2);
  }
  return (cut2 <= 0.0 ? cut2 : 0.0) - l2;
}

template <bool NeedGrad, bool HasP, typename Emit>
[[gnu::always_inline]] inline double ordered_logistic_row_interior(
    double cut1, double cut2, double e1, double e2, double l1, double l2,
    double p1, double p2, double ld, double r, Emit&& emit_cuts) {
  const double m_lin = cut1 >= 0.0 ? -cut1 : (cut2 <= 0.0 ? cut2 : 0.0);
  if constexpr (NeedGrad) {
    const double inv1_pos = HasP ? (cut1 > 0.0 ? 1.0 - p1 : p1)
                                 : ((cut1 > 0.0 ? 1.0 : e1) / (1.0 + e1));
    const double inv2 = HasP ? (cut2 > 0.0 ? p2 : 1.0 - p2)
                             : ((cut2 > 0.0 ? e2 : 1.0) / (1.0 + e2));
    emit_cuts(inv1_pos, inv2, r);
  }
  return (m_lin - l2) + ld - l1;
}

// One observation's log probability for ordered_logistic_loop, and with
// NeedGrad its derivatives: the location's goes to d_loc[i], and those of
// the cutpoints are added into dst_cuts. e1 = exp(-|li - cut[c - 1]|) and
// e2 = exp(-|li - cut[c - 2]|), with l1 = log1p(e1) and l2 = log1p(e2); an
// end class reads only the one of them that it has. The callers differ only
// in how they evaluate these exps and log1ps.
template <bool NeedGrad>
[[gnu::always_inline]] inline double ordered_logistic_accum_row(
    int c, int n_classes, double li, const double* __restrict cut,
    int64_t n_cuts, double e1, double e2, double l1, double l2,
    const double* __restrict log1m_exp_diff,
    const double* __restrict ediff_ratio, double* __restrict d_loc, int64_t i,
    double* __restrict dst_cuts) {
  if (c == 1) {
    return ordered_logistic_row_first<NeedGrad, false>(li - cut[0], e1, l1, 0.0,
                                                       [&](double d2) {
                                                         d_loc[i] = -d2;
                                                         dst_cuts[0] += d2;
                                                       });
  }
  if (c == n_classes) {
    return ordered_logistic_row_last<NeedGrad, false>(
        li - cut[n_cuts - 1], e2, l2, 0.0, [&](double inv2) {
          d_loc[i] = inv2;
          dst_cuts[n_cuts - 1] -= inv2;
        });
  }
  const int64_t k = static_cast<int64_t>(c - 2);
  return ordered_logistic_row_interior<NeedGrad, false>(
      li - cut[c - 1], li - cut[c - 2], e1, e2, l1, l2, 0.0, 0.0,
      log1m_exp_diff[k], NeedGrad ? ediff_ratio[k] : 0.0,
      [&](double inv1_pos, double inv2, double r) {
        d_loc[i] = inv2 - inv1_pos;
        dst_cuts[c - 1] += inv1_pos + r;
        dst_cuts[c - 2] -= inv2 + r;
      });
}

// ordered_logistic_loop's and olglm_tiled_inactive_x's chunk of observations
// [base, end), at most 64 (at least kOrderedSpanMin). Returns the chunk's log
// probability. Compacts only active cutpoint differences (1 for end classes, 2
// for interior), since end classes account for 27-64% of typical ordered
// datasets. On AArch64, evaluates exp(-|d|), log1p(e), and (when NeedGrad)
// e / (1 + e) in separate 2-lane NEON loops (avoiding register spills seen
// when fusing exp_tab and log1p_unit), with a cold exp_span/log1p_span
// fallback when any lane falls outside exp_tab's fast domain; other targets
// use block_math::exp_span and log1p_span directly. Every e1 and e2 lies in
// [0, 1].
#if defined(__aarch64__) || defined(_M_ARM64)
[[gnu::noinline, gnu::cold]] void ordered_chunk_exp_log1p_fallback(
    const double* __restrict cs, double* __restrict es, double* __restrict ls,
    int cnt) {
  alignas(64) double xs[128];
  for (int j = 0; j < cnt; ++j) xs[j] = -std::fabs(cs[j]);
  block_math::exp_span(xs, es, cnt);
  block_math::log1p_span(es, ls, cnt);
}
#endif

template <bool NeedGrad, bool ScalarY>
[[gnu::noinline]] double ordered_chunk_spans(
    const double* __restrict loc, const int* __restrict y, int64_t base,
    int64_t end, const double* __restrict cut, int64_t n_cuts,
    const double* __restrict log1m_exp_diff,
    const double* __restrict ediff_ratio, double* __restrict d_loc,
    double* __restrict dst_cuts) {
  const int n_classes = static_cast<int>(n_cuts) + 1;
  const int64_t m = end - base;
#if !(defined(__aarch64__) || defined(_M_ARM64))
  // On non-AArch64 targets, compacting only pays off when end classes are
  // common enough to offset compaction + rs[] overhead; interior-heavy chunks
  // skip compaction and write directly into xs[] for exp_span/log1p_span.
  if constexpr (!ScalarY) {
    int n_ends = 0;
    for (int64_t j = 0; j < m; ++j) {
      const int c = y[base + j];
      n_ends += (c == 1) | (c == n_classes);
    }
    if (n_ends * 2 < m) {
      alignas(64) double xs[128], es[128], ls[128];
      const int last_cut = static_cast<int>(n_cuts) - 1;
      for (int64_t j = 0; j < m; ++j) {
        const int c = y[base + j];
        const double li = loc[base + j];
        const int hi = c == n_classes ? last_cut : c - 1;
        const int lo = c == 1 ? 0 : c - 2;
        xs[j] = -std::fabs(li - cut[hi]);
        xs[m + j] = -std::fabs(li - cut[lo]);
      }
      block_math::exp_span(xs, es, static_cast<int>(2 * m));
      block_math::log1p_span(es, ls, static_cast<int>(2 * m));
      double lp_blk = 0.0;
      for (int64_t j = 0; j < m; ++j) {
        const int64_t i = base + j;
        lp_blk += ordered_logistic_accum_row<NeedGrad>(
            y[i], n_classes, loc[i], cut, n_cuts, es[j], es[m + j], ls[j],
            ls[m + j], log1m_exp_diff, ediff_ratio, d_loc, i, dst_cuts);
      }
      return lp_blk;
    }
  }
#endif
  // Compact only active cutpoint differences (1 for end classes, 2 for
  // interior). End classes are 27-64% of real ordered-logistic datasets.
  alignas(64) double cs[128], es[128], ls[128];
  alignas(64) double rs[NeedGrad ? 128 : 1];
  int pos1[ScalarY ? 1 : 64], pos2[ScalarY ? 1 : 64];
  int cnt = 0;
  if constexpr (ScalarY) {
    const int c = y[0];
    if (c == 1) {
      const double c0 = cut[0];
      for (int64_t j = 0; j < m; ++j) cs[j] = loc[base + j] - c0;
      cnt = static_cast<int>(m);
    } else if (c == n_classes) {
      const double cn = cut[n_cuts - 1];
      for (int64_t j = 0; j < m; ++j) cs[j] = loc[base + j] - cn;
      cnt = static_cast<int>(m);
    } else {
      const double chi = cut[c - 1], clo = cut[c - 2];
      for (int64_t j = 0; j < m; ++j) {
        const double li = loc[base + j];
        cs[j] = li - chi;
        cs[m + j] = li - clo;
      }
      cnt = static_cast<int>(2 * m);
    }
  } else {
    for (int64_t j = 0; j < m; ++j) {
      const int c = y[base + j];
      const double li = loc[base + j];
      if (c == 1) {
        cs[cnt] = li - cut[0];
        pos1[j] = cnt++;
      } else if (c == n_classes) {
        cs[cnt] = li - cut[n_cuts - 1];
        pos2[j] = cnt++;
      } else {
        cs[cnt] = li - cut[c - 1];
        pos1[j] = cnt++;
        cs[cnt] = li - cut[c - 2];
        pos2[j] = cnt++;
      }
    }
  }
  const int cnt_even = (cnt + 1) & ~1;
  if (cnt_even > cnt) cs[cnt] = 0.0;
#if defined(__aarch64__) || defined(_M_ARM64)
  {
    struct OrderedNeonOps : block_math::formulas::NeonF64x2Ops {
      using M = uint64x2_t;
      STANLI_BLOCK_ALWAYS_INLINE static F div(F a, F b) noexcept {
        return vdivq_f64(a, b);
      }
      STANLI_BLOCK_ALWAYS_INLINE static M cmp_ge(F a, F b) noexcept {
        return vcgeq_f64(a, b);
      }
      STANLI_BLOCK_ALWAYS_INLINE static F sel(M mask, F t, F f) noexcept {
        return vbslq_f64(mask, t, f);
      }
    };
    OrderedNeonOps ops;
    uint64x2_t all_ok = vdupq_n_u64(~uint64_t{0});
    // Separate exp_tab, log1p_unit, and 1/(1+e) loops to avoid NEON register
    // spills observed when fusing exp_tab and log1p_unit in a single loop.
    for (int j = 0; j < cnt_even; j += 2) {
      const float64x2_t d = vnegq_f64(vabsq_f64(vld1q_f64(cs + j)));
      vst1q_f64(es + j, block_math::exp_tab_f64x2_checked(d, all_ok));
    }
    if (__builtin_expect(
            (vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) == 0, 0)) {
      ordered_chunk_exp_log1p_fallback(cs, es, ls, cnt);
    } else {
      for (int j = 0; j < cnt_even; j += 2) {
        vst1q_f64(ls + j,
                  veclift::math_formulas::log1p_unit(ops, vld1q_f64(es + j)));
      }
    }
    if constexpr (NeedGrad) {
      const float64x2_t one = vdupq_n_f64(1.0);
      for (int j = 0; j < cnt_even; j += 2) {
        const float64x2_t ev = vld1q_f64(es + j);
        vst1q_f64(rs + j, vdivq_f64(ev, vaddq_f64(one, ev)));
      }
    }
  }
#else
  {
    alignas(64) double xs[128];
    for (int j = 0; j < cnt; ++j) xs[j] = -std::fabs(cs[j]);
    block_math::exp_span(xs, es, cnt);
    block_math::log1p_span(es, ls, cnt);
    if constexpr (NeedGrad) {
      for (int j = 0; j < cnt; ++j) rs[j] = es[j] / (1.0 + es[j]);
    }
  }
#endif
  double lp_blk = 0.0;
  if constexpr (ScalarY) {
    const int c = y[0];
    if (c == 1) {
      double dc = 0.0;
      for (int64_t j = 0; j < m; ++j) {
        lp_blk += ordered_logistic_row_first<NeedGrad, true>(
            cs[j], es[j], ls[j], NeedGrad ? rs[j] : 0.0, [&](double d2) {
              d_loc[base + j] = -d2;
              dc += d2;
            });
      }
      if constexpr (NeedGrad) dst_cuts[0] += dc;
    } else if (c == n_classes) {
      double dc = 0.0;
      for (int64_t j = 0; j < m; ++j) {
        lp_blk += ordered_logistic_row_last<NeedGrad, true>(
            cs[j], es[j], ls[j], NeedGrad ? rs[j] : 0.0, [&](double inv2) {
              d_loc[base + j] = inv2;
              dc += inv2;
            });
      }
      if constexpr (NeedGrad) dst_cuts[n_cuts - 1] -= dc;
    } else {
      const int64_t k = static_cast<int64_t>(c - 2);
      const double ld = log1m_exp_diff[k];
      const double r = NeedGrad ? ediff_ratio[k] : 0.0;
      double dc1 = 0.0, dc2 = 0.0;
      for (int64_t j = 0; j < m; ++j) {
        lp_blk += ordered_logistic_row_interior<NeedGrad, true>(
            cs[j], cs[m + j], es[j], es[m + j], ls[j], ls[m + j],
            NeedGrad ? rs[j] : 0.0, NeedGrad ? rs[m + j] : 0.0, ld, r,
            [&](double inv1_pos, double inv2, double er) {
              d_loc[base + j] = inv2 - inv1_pos;
              dc1 += inv1_pos + er;
              dc2 += inv2 + er;
            });
      }
      if constexpr (NeedGrad) {
        dst_cuts[c - 1] += dc1;
        dst_cuts[c - 2] -= dc2;
      }
    }
    return lp_blk;
  }
  for (int64_t j = 0; j < m; ++j) {
    const int64_t i = base + j;
    const int c = y[i];
    if (c == 1) {
      const int p = pos1[j];
      lp_blk += ordered_logistic_row_first<NeedGrad, true>(
          cs[p], es[p], ls[p], NeedGrad ? rs[p] : 0.0, [&](double d2) {
            d_loc[i] = -d2;
            dst_cuts[0] += d2;
          });
    } else if (c == n_classes) {
      const int p = pos2[j];
      lp_blk += ordered_logistic_row_last<NeedGrad, true>(
          cs[p], es[p], ls[p], NeedGrad ? rs[p] : 0.0, [&](double inv2) {
            d_loc[i] = inv2;
            dst_cuts[n_cuts - 1] -= inv2;
          });
    } else {
      const int p1 = pos1[j], p2 = pos2[j];
      const int64_t k = static_cast<int64_t>(c - 2);
      lp_blk += ordered_logistic_row_interior<NeedGrad, true>(
          cs[p1], cs[p2], es[p1], es[p2], ls[p1], ls[p2],
          NeedGrad ? rs[p1] : 0.0, NeedGrad ? rs[p2] : 0.0, log1m_exp_diff[k],
          NeedGrad ? ediff_ratio[k] : 0.0,
          [&](double inv1_pos, double inv2, double r) {
            d_loc[i] = inv2 - inv1_pos;
            dst_cuts[c - 1] += inv1_pos + r;
            dst_cuts[c - 2] -= inv2 + r;
          });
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
        double e1 = 0.0, e2 = 0.0, l1 = 0.0, l2 = 0.0;
        if (c == 1) {
          e1 = std::exp(-std::fabs(li - cut[0]));
          l1 = std::log1p(e1);
        } else if (c == n_classes) {
          e2 = std::exp(-std::fabs(li - cut[n_cuts - 1]));
          l2 = std::log1p(e2);
        } else {
          // Both exps from one libm call where the two arguments have the
          // same sign: exp(cut[k] - cut[k + 1]) relates them.
          const int64_t k = static_cast<int64_t>(c - 2);
          const double cut1 = li - cut[c - 1];
          const double cut2 = li - cut[c - 2];
          if (cut1 >= 0.0) {
            e1 = std::exp(-cut1);
            e2 = e1 * ediff_tbl[k];
          } else if (cut2 <= 0.0) {
            e2 = std::exp(cut2);
            e1 = e2 * ediff_tbl[k];
          } else {
            e1 = std::exp(cut1);
            e2 = std::exp(-cut2);
          }
          l1 = std::log1p(e1);
          l2 = std::log1p(e2);
        }
        lp_blk += ordered_logistic_accum_row<NeedGrad>(
            c, n_classes, li, cut, n_cuts, e1, e2, l1, l2, log1m_exp_diff,
            ediff_ratio, d_loc, i, dst_cuts);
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

// Precompute interior cutpoint terms once for ordered_logistic_core and
// olglm_tiled_inactive_x.
void ordered_logistic_prep_cuts(const double* cut, int64_t n_cuts,
                                double* log1m_exp_diff, double* ediff_tbl,
                                double* ediff_ratio) {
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
}

double ordered_logistic_core_with_bufs(
    const double* loc, const int* y, int64_t N, bool scalar_y,
    const double* cut, int64_t n_cuts, double* d_loc, double* d_cuts,
    double* log1m_exp_diff, double* ediff_tbl, double* ediff_ratio,
    double* cut_sum, double* cut_err, double* cut_chunk) {
  const bool need_grad = d_loc != nullptr;
  ordered_logistic_prep_cuts(cut, n_cuts, log1m_exp_diff, ediff_tbl,
                             ediff_ratio);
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
    if (d_cuts != nullptr) {
      for (int64_t k = 0; k < n_cuts; ++k) {
        d_cuts[k] = (use_comp && std::isfinite(cut_sum[k]))
                        ? (cut_sum[k] + cut_err[k])
                        : cut_sum[k];
      }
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
    stanli::checks::check_size_match(function, "Integers", 0, "Locations", 1);
  const Eigen::Map<const Eigen::ArrayXd> lambda_vec(lambda, L);
  const auto yvec = [&] { return std::vector<int>(y, y + n); };
  const auto cut_vec = [&] {
    return Eigen::Map<const Eigen::VectorXd>(cut, C);
  };
  const auto check_lambda = [&] {
    if (scalar_lambda)
      stanli::checks::check_finite(function, "Location parameter", lambda[0]);
    else
      stanli::checks::check_finite(function, "Location parameter", lambda_vec);
  };
  if (!scalar_lambda && n != L)
    stanli::checks::check_consistent_sizes(function, "Integers", yvec(),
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
    stanli::checks::check_bounded(function, "Random variable", yvec(), 1, K);
  bool cuts_ok = true;
  for (int64_t i = 1; i < C; ++i) cuts_ok = cuts_ok && cut[i] > cut[i - 1];
  if (C >= 1) cuts_ok = cuts_ok && std::isfinite(cut[0]);
  if (C >= 2) cuts_ok = cuts_ok && std::isfinite(cut[C - 1]);
  if (!cuts_ok) {
    stanli::checks::check_ordered(function, "Cut-points", cut_vec());
    if (K > 1) {
      if (K > 2)
        stanli::checks::check_finite(function, "Final cut-point", cut[K - 2]);
      stanli::checks::check_finite(function, "First cut-point", cut[0]);
    }
  }
  if (n != (scalar_lambda ? 1 : L))
    stanli::checks::check_size_match(function, "Integers", n, "Locations", L);
  const int64_t N = scalar_lambda ? 1 : L;
  const bool need_grad = !values_only(ctx) && ctx.scratch != nullptr;
  *o.value =
      ordered_logistic_core(lambda, y, N, /*scalar_y=*/false, cut, C,
                            need_grad ? o.lambda_buf : nullptr,
                            need_grad ? o.cut_buf : nullptr, ctx_scratch(ctx));
  if (need_grad) *o.connected = 1.0;
}

void ologistic_fwd(KernelCtx& ctx) {
  // The fused kernel writes its partials straight to scratch; no autodiff
  // tape or second density evaluation is needed.
  const VectorizedLayout layout = ordered_layout(ctx);
  if (density_mode(ctx).propto && (density_mode(ctx).active & 0x3u) == 0) {
    ctx.out.data[0] = ordered_prim<kOrderedLogistic>(ctx);
    return;
  }
  ordered_logistic_lpmf_fused(ctx, layout);
}
void ologistic_bwd(KernelCtx& ctx) { recorded_tail_bwd<2>(ctx); }
// Shared-vector validation follows prim/prob/ordered_probit_lpmf.hpp.
// Called only when the zero-alloc fast path rejects an input.
[[gnu::noinline]] void oprobit_validate_slow(const KernelCtx& ctx,
                                             const VectorizedLayout& layout) {
  const int64_t n = ctx.in[0].len, width = ctx.in[1].len;
  const std::vector<int> outcomes(layout.outcomes,
                                  layout.outcomes + layout.n_outcomes);
  const CMapV cuts(ctx.in[1].data, width), locations(ctx.in[0].data, n);
  constexpr const char* fn = "ordered_probit";
  stanli::checks::check_nonzero_size(fn, "Cut-points", cuts);
  if (n == 1)
    stanli::checks::check_consistent_sizes(fn, "Integers", outcomes,
                                           "Locations", locations(0));
  else
    stanli::checks::check_consistent_sizes(fn, "Integers", outcomes,
                                           "Locations", locations);
  stanli::checks::check_bounded(fn, "Random variable", outcomes, 1, width + 1);
  stanli::checks::check_nonzero_size(fn, "First cutpoint set", cuts);
  stanli::checks::check_ordered(fn, "Cut-points", cuts);
  if (width > 1)
    stanli::checks::check_finite(fn, "Final cut point", cuts(width - 1));
  stanli::checks::check_finite(fn, "First cut point", cuts(0));
  if (n == 1)
    stanli::checks::check_finite(fn, "Location parameter", locations(0));
  else
    stanli::checks::check_finite(fn, "Location parameter", locations);
}
// For shared cutpoints retain the primitive CDF partials and log-difference
// denominators. The weighted reverse follows rev/fun/log_diff_exp.hpp before
// multiplying the CDF partial, preserving its division/rounding order.
void oprobit_fwd(KernelCtx& ctx) {
  const VectorizedLayout layout = ordered_layout(ctx);
  // No locations: Stan Math's checks, and nothing to differentiate.
  if (ctx.in[0].len == 0) {
    ctx.out.data[0] = ordered_prim<kOrderedProbit>(ctx);
    return;
  }
  const int64_t n = ctx.in[0].len, width = ctx.in[1].len;
  if (layout.n_outcomes == 0 && n == 1) {
    validate_oprobit_empty_y(ctx);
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
  const unsigned raw_active = density_mode(ctx).active & 0x3u;
  const bool propto = density_mode(ctx).propto;
  // Stan Math's ordered_probit_lpmf<true> has no all-data shortcut: always
  // evaluate the density, but skip gradient scratch work when active_mask == 0.
  const unsigned active_mask = (!propto && raw_active == 0) ? 0x3u : raw_active;
  const bool need_grad =
      !values_only(ctx) && ctx.scratch != nullptr && active_mask != 0;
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
    std_normal_lcdf_val_deriv_block(xs, vs, need_grad ? ds : nullptr,
                                    static_cast<int>(m));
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
      double upper = vs[m], lower = vs[m + 1];
      double d_upper = state ? ds[m] : 0.0;
      double d_lower = state ? ds[m + 1] : 0.0;
      if (upper - lower < 1e-8 && xs[m] > xs[m + 1]) [[unlikely]] {
        // Preserve accurate interval log-probability/gradients when closely
        // spaced cutpoints suffer cancellation after block rounding.
        upper = std_normal_lcdf_val_deriv(xs[m], state ? &d_upper : nullptr);
        lower =
            std_normal_lcdf_val_deriv(xs[m + 1], state ? &d_lower : nullptr);
      }
      value += stan::math::log_diff_exp(upper, lower);
      if (state) {
        state[0] = d_upper;
        state[1] = d_lower;
        state[2] = std::expm1(lower - upper);
        state[3] = std::expm1(upper - lower);
      }
      m += 2;
    }
  }
  ctx.out.data[0] = value;
}
void oprobit_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.in[0].len, width = ctx.in[1].len;
  if (n == 0) return;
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

// ---- categorical_logit_glm and ordered_logistic_glm ----------------------
// Calls Stan Math with the outcome as an int when it is a scalar.
template <typename F>
decltype(auto) with_glm_integer(std::vector<int>& values, bool scalar, F&& f) {
  return scalar ? std::forward<F>(f)(values[0]) : std::forward<F>(f)(values);
}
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

// categorical_logit_glm's outcomes must lie in 1..classes; Stan Math's check
// gives the error.
void clglm_check_outcomes(const int* y, bool scalar_y, int64_t rows,
                          int64_t classes) {
  const int64_t n_y = scalar_y ? 1 : rows;
  const unsigned c_u = classes > 0 ? static_cast<unsigned>(classes) : 0u;
  unsigned bad = 0;
  for (int64_t i = 0; i < n_y; ++i)
    bad |= static_cast<unsigned>(static_cast<unsigned>(y[i]) - 1u >= c_u);
  if (__builtin_expect(bad != 0, 0)) {
    Eigen::ArrayXi outcome(n_y);
    for (int64_t i = 0; i < n_y; ++i) outcome(i) = y[i];
    stanli::checks::check_bounded("categorical_logit_glm_lpmf",
                                  "categorical outcome out of support", outcome,
                                  1, static_cast<int>(classes));
  }
}

// Stan Math's finite checks, in its order, for a log density that is not
// finite.
void clglm_check_finite(const KernelCtx& ctx, int64_t rows, int64_t cols) {
  static constexpr const char* function = "categorical_logit_glm_lpmf";
  const int64_t classes = ctx.in[1].len;
  stanli::checks::check_finite(function, "Weight vector",
                               CMapM(ctx.in[2].data, cols, classes));
  stanli::checks::check_finite(function, "Intercept",
                               CMapV(ctx.in[1].data, classes));
  stanli::checks::check_finite(function, "Matrix of independent variables",
                               CMapM(ctx.in[0].data, rows, cols));
}

// The exps of the logits after each row's max is taken off (rows x classes,
// column-major), and each row's 1 / sum of them.
struct ClglmRows {
  double* exp_lin;
  double* inv_sum;
};

// The forward of categorical_logit_glm, row by row, for
// clglm_rows_compensated and clglm_rows_fwd: forms the logits
// X * beta + alpha, their exps (exp_span, block_spans.hpp, which differs
// from Stan Math's std::exp in the last bits), and row i's log probability
// into row_lp[i]. When a row's log probability is not finite, Stan Math's
// finite checks run. The outcomes must have been checked. The buffers come
// from `scratch` and live as long as it does. Out of line, so that its loops
// get registers of their own (see clglm_rows_fwd).
[[gnu::noinline]] ClglmRows clglm_eval_rows(const KernelCtx& ctx,
                                            ScratchMark& scratch, const int* y,
                                            bool scalar_y, int64_t rows,
                                            int64_t cols, double* row_lp) {
  const int64_t classes = ctx.in[1].len;
  if (rows < 0 || classes < 0 ||
      static_cast<uint64_t>(rows) > std::numeric_limits<size_t>::max() ||
      (classes > 0 &&
       static_cast<uint64_t>(rows) > std::numeric_limits<size_t>::max() /
                                         static_cast<uint64_t>(classes))) {
    throw std::bad_alloc();
  }
  const CMapM x(ctx.in[0].data, rows, cols);
  const CMapV alpha(ctx.in[1].data, classes);
  const CMapM beta(ctx.in[2].data, cols, classes);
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
    eigen_dgemm_into(lin.data(), rows, classes, cols, x.data(), rows, false,
                     beta.data(), cols, false, 1.0, 0.0);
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
      row_lp[i] = std::log(inv_sum(i)) + (l - lin_max(i));
      finite = finite && std::isfinite(row_lp[i]);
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
      row_lp[i] =
          std::log(inv_sum(i)) + ((std::isinf(m) && l == m) ? 0.0 : (l - m));
      finite = finite && std::isfinite(row_lp[i]);
    }
  }
  if (__builtin_expect(!finite, 0)) clglm_check_finite(ctx, rows, cols);
  return {exp_lin.data(), inv_sum.data()};
}

// Zero-heap class-major tiled stack fast path for categorical_logit_glm when
// 2 <= classes <= 8 and cols == 1. Keeping each per-class pass contiguous over
// the 64-row tile eliminates template bloat (one non-templated function and
// one exp_tab call site) while keeping every hot loop branch-free and
// vectorized. Returns false to fall back to clglm_rows_compensated on any
// non-finite input/logit/row_lp or when beta(c, k) - beta(c, y) could overflow.
[[gnu::noinline]] bool clglm_rows_small_k_c1(
    const double* __restrict x, const double* __restrict alpha,
    const double* __restrict beta, const int* __restrict y_data, int64_t rows,
    int classes, bool scalar_y, unsigned active_mask, bool need_grad,
    double* __restrict dx, double* __restrict dalpha, double* __restrict dbeta,
    double& logp_out) {
  constexpr int kMaxK = 8;
  double a[kMaxK], b[kMaxK];
  double b_min = beta[0], b_max = beta[0];
  bool ab_ok = true;
  for (int k = 0; k < classes; ++k) {
    a[k] = alpha[k];
    b[k] = beta[k];
    ab_ok = ab_ok && std::isfinite(a[k]) && std::isfinite(b[k]);
    if (b[k] < b_min) b_min = b[k];
    if (b[k] > b_max) b_max = b[k];
  }
  if (__builtin_expect(
          !ab_ok || ((active_mask & 1u) && !std::isfinite(b_max - b_min)), 0))
    return false;
  constexpr int64_t kTile = 64;
  alignas(64) double dk[kMaxK][kTile];
  alignas(64) double ek[kMaxK][kTile];
  alignas(64) double mx[kTile];
  alignas(64) double sum[kTile];
  alignas(64) double inv_sum[kTile];
  alignas(64) double sel_d[kTile];
  alignas(64) double row_lp[kTile];
  alignas(64) double by_buf[kTile];
  alignas(64) double dx_acc[kTile];
  double da[kMaxK]{};
  double db[kMaxK]{};
  double logp_sum = 0.0;
  double logp_err = 0.0;
  const int c0 = scalar_y ? (y_data[0] - 1) : 0;
  const bool want_dx = need_grad && (active_mask & 1u);
  const bool want_da = need_grad && (active_mask & 2u);
  const bool want_db = need_grad && (active_mask & 4u);
  for (int64_t r0 = 0; r0 < rows; r0 += kTile) {
    const int64_t m = std::min<int64_t>(rows - r0, kTile);
    const double* __restrict xt = x + r0;
    double* __restrict dxt = want_dx ? (dx + r0) : nullptr;
#if defined(__aarch64__) || defined(_M_ARM64)
    const float64x2_t zero_v = vdupq_n_f64(0.0);
    const float64x2_t one_v = vdupq_n_f64(1.0);
    uint64x2_t all_ok = vdupq_n_u64(~uint64_t{0});
    // Pass 1: logits (contiguous) + row max + finiteness mask in NEON.
    {
      const float64x2_t av0 = vdupq_n_f64(a[0]);
      const float64x2_t bv0 = vdupq_n_f64(b[0]);
      int64_t j = 0;
      for (; j + 2 <= m; j += 2) {
        const float64x2_t l = vaddq_f64(vmulq_f64(vld1q_f64(xt + j), bv0), av0);
        all_ok = vandq_u64(all_ok, vceqq_f64(vsubq_f64(l, l), zero_v));
        vst1q_f64(dk[0] + j, l);
        vst1q_f64(mx + j, l);
      }
      for (; j < m; ++j) {
        const double l = xt[j] * b[0] + a[0];
        if (__builtin_expect(!std::isfinite(l), 0)) return false;
        dk[0][j] = l;
        mx[j] = l;
      }
    }
    for (int k = 1; k < classes; ++k) {
      const float64x2_t avk = vdupq_n_f64(a[k]);
      const float64x2_t bvk = vdupq_n_f64(b[k]);
      double* __restrict dkk = dk[k];
      int64_t j = 0;
      for (; j + 2 <= m; j += 2) {
        const float64x2_t l = vaddq_f64(vmulq_f64(vld1q_f64(xt + j), bvk), avk);
        all_ok = vandq_u64(all_ok, vceqq_f64(vsubq_f64(l, l), zero_v));
        vst1q_f64(dkk + j, l);
        const float64x2_t mv = vld1q_f64(mx + j);
        vst1q_f64(mx + j, vbslq_f64(vcgtq_f64(l, mv), l, mv));
      }
      for (; j < m; ++j) {
        const double l = xt[j] * b[k] + a[k];
        if (__builtin_expect(!std::isfinite(l), 0)) return false;
        dkk[j] = l;
        if (l > mx[j]) mx[j] = l;
      }
    }
    // Pass 2: shift by row max, evaluate exp, and accumulate sum(exp) in one
    // contiguous pass per class.
    {
      double* __restrict dk0 = dk[0];
      double* __restrict ek0 = ek[0];
      int64_t j = 0;
      for (; j + 2 <= m; j += 2) {
        const float64x2_t d = vsubq_f64(vld1q_f64(dk0 + j), vld1q_f64(mx + j));
        const float64x2_t e = block_math::exp_tab_f64x2_checked(d, all_ok);
        vst1q_f64(dk0 + j, d);
        vst1q_f64(ek0 + j, e);
        vst1q_f64(sum + j, e);
      }
      for (; j < m; ++j) {
        const double d = dk0[j] - mx[j];
        const double e = ir::lse_exp(d);
        dk0[j] = d;
        ek0[j] = e;
        sum[j] = e;
      }
    }
    for (int k = 1; k < classes; ++k) {
      double* __restrict dkk = dk[k];
      double* __restrict ekk = ek[k];
      int64_t j = 0;
      for (; j + 2 <= m; j += 2) {
        const float64x2_t d = vsubq_f64(vld1q_f64(dkk + j), vld1q_f64(mx + j));
        const float64x2_t e = block_math::exp_tab_f64x2_checked(d, all_ok);
        vst1q_f64(dkk + j, d);
        vst1q_f64(ekk + j, e);
        vst1q_f64(sum + j, vaddq_f64(vld1q_f64(sum + j), e));
      }
      for (; j < m; ++j) {
        const double d = dkk[j] - mx[j];
        const double e = ir::lse_exp(d);
        dkk[j] = d;
        ekk[j] = e;
        sum[j] += e;
      }
    }
    if (__builtin_expect(
            (vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) == 0, 0))
      return false;
    {
      int64_t j = 0;
      for (; j + 2 <= m; j += 2)
        vst1q_f64(inv_sum + j, vdivq_f64(one_v, vld1q_f64(sum + j)));
      for (; j < m; ++j) inv_sum[j] = 1.0 / sum[j];
    }
#else
    int bad = 0;
    for (int64_t j = 0; j < m; ++j) {
      const double l = xt[j] * b[0] + a[0];
      bad |= !std::isfinite(l);
      dk[0][j] = l;
      mx[j] = l;
    }
    for (int k = 1; k < classes; ++k) {
      double* __restrict dkk = dk[k];
      for (int64_t j = 0; j < m; ++j) {
        const double l = xt[j] * b[k] + a[k];
        bad |= !std::isfinite(l);
        dkk[j] = l;
        if (l > mx[j]) mx[j] = l;
      }
    }
    if (__builtin_expect(bad != 0, 0)) return false;
    for (int64_t j = 0; j < m; ++j) {
      const double d = dk[0][j] - mx[j];
      const double e = ir::lse_exp(d);
      dk[0][j] = d;
      ek[0][j] = e;
      sum[j] = e;
    }
    for (int k = 1; k < classes; ++k) {
      double* __restrict dkk = dk[k];
      double* __restrict ekk = ek[k];
      for (int64_t j = 0; j < m; ++j) {
        const double d = dkk[j] - mx[j];
        const double e = ir::lse_exp(d);
        dkk[j] = d;
        ekk[j] = e;
        sum[j] += e;
      }
    }
    for (int64_t j = 0; j < m; ++j) inv_sum[j] = 1.0 / sum[j];
#endif

    if (scalar_y) {
      const double* __restrict dkc = dk[c0];
      for (int64_t j = 0; j < m; ++j) sel_d[j] = dkc[j];
    } else {
      for (int64_t j = 0; j < m; ++j) sel_d[j] = dk[y_data[r0 + j] - 1][j];
    }

    // Pass 3: gradients, contiguous per class across the tile.
    if (need_grad) {
      if (want_dx) {
        if (scalar_y) {
          const double by = b[c0];
          for (int64_t j = 0; j < m; ++j) {
            by_buf[j] = by;
            dx_acc[j] = 0.0;
          }
        } else {
          for (int64_t j = 0; j < m; ++j) {
            by_buf[j] = b[y_data[r0 + j] - 1];
            dx_acc[j] = 0.0;
          }
        }
      }
      for (int k = 0; k < classes; ++k) {
        const double* __restrict ekk = ek[k];
        const double bk = b[k];
#if defined(__aarch64__) || defined(_M_ARM64)
        float64x2_t dakv = zero_v;
        float64x2_t dbkv = zero_v;
        const float64x2_t bkv = vdupq_n_f64(bk);
        double dak = 0.0;
        double dbk = 0.0;
        int64_t j = 0;
        for (; j + 2 <= m; j += 2) {
          const float64x2_t p =
              vmulq_f64(vld1q_f64(ekk + j), vld1q_f64(inv_sum + j));
          if (want_da) dakv = vsubq_f64(dakv, p);
          if (want_db) dbkv = vsubq_f64(dbkv, vmulq_f64(vld1q_f64(xt + j), p));
          if (want_dx)
            vst1q_f64(
                dx_acc + j,
                vaddq_f64(vld1q_f64(dx_acc + j),
                          vmulq_f64(p, vsubq_f64(bkv, vld1q_f64(by_buf + j)))));
        }
        for (; j < m; ++j) {
          const double p = ekk[j] * inv_sum[j];
          if (want_da) dak -= p;
          if (want_db) dbk -= xt[j] * p;
          if (want_dx) dx_acc[j] += p * (bk - by_buf[j]);
        }
        if (want_da) da[k] += dak + vaddvq_f64(dakv);
        if (want_db) db[k] += dbk + vaddvq_f64(dbkv);
#else
        double dak = 0.0;
        double dbk = 0.0;
        for (int64_t j = 0; j < m; ++j) {
          const double p = ekk[j] * inv_sum[j];
          if (want_da) dak -= p;
          if (want_db) dbk -= xt[j] * p;
          if (want_dx) dx_acc[j] += p * (bk - by_buf[j]);
        }
        if (want_da) da[k] += dak;
        if (want_db) db[k] += dbk;
#endif
      }
      if (want_dx) {
        for (int64_t j = 0; j < m; ++j) dxt[j] = 0.0 - dx_acc[j];
      }
    }

    int lp_bad = 0;
    for (int64_t i = 0; i < m; ++i) {
      const double lpj = block_math::log_normal(inv_sum[i]) + sel_d[i];
      lp_bad |= !std::isfinite(lpj);
      row_lp[i] = lpj;
    }
    if (__builtin_expect(lp_bad != 0, 0)) return false;
    const double tile_lp = pairwise_sum(row_lp, m);
    if (rows <= kTile)
      logp_sum = tile_lp;
    else
      two_sum_finite_into(logp_sum, tile_lp, logp_err);
    if (want_da) {
      if (scalar_y)
        da[c0] += static_cast<double>(m);
      else
        for (int64_t i = 0; i < m; ++i) da[y_data[r0 + i] - 1] += 1.0;
    }
    if (want_db) {
      if (scalar_y) {
        double sx = 0.0;
        for (int64_t i = 0; i < m; ++i) sx += xt[i];
        db[c0] += sx;
      } else {
        for (int64_t i = 0; i < m; ++i) db[y_data[r0 + i] - 1] += xt[i];
      }
    }
  }
  const double logp = (rows <= kTile || !std::isfinite(logp_sum))
                          ? logp_sum
                          : (logp_sum + logp_err);
  if (__builtin_expect(!std::isfinite(logp), 0)) return false;
  if (need_grad) {
    if (want_da)
      for (int k = 0; k < classes; ++k) dalpha[k] = da[k];
    if (want_db) {
      for (int k = 0; k < classes; ++k) {
        dbeta[k] = db[k];
        if (__builtin_expect(!std::isfinite(dbeta[k]), 0)) return false;
      }
    }
  }
  logp_out = logp;
  return true;
}

// Class-major 64-row tiled fast path for categorical_logit_glm with general
// cols >= 1 (1 <= cols <= 64), classes >= 2, and inactive X. Uses zero-heap
// stack tiles for classes <= 16 and cols * classes <= 256 (ScratchMark arena
// beyond that), 4-column-blocked unit-stride logits and beta-gradient dots,
// vectorized exp_tab (NEON) / exp_span (other targets), and block log_normal.
// Returns false to fall back to clglm_eval_rows on any non-finite value.
[[gnu::noinline]] bool clglm_rows_tiled(KernelCtx& ctx, TailSink& s,
                                        const int* __restrict y_data,
                                        bool scalar_y, int64_t rows,
                                        int64_t cols, int64_t classes,
                                        unsigned active_mask) {
  const bool need_grad = !values_only(ctx) && ctx.scratch != nullptr;
  const bool want_da = need_grad && (active_mask & 2u);
  const bool want_db = need_grad && (active_mask & 4u);
  const double* __restrict x = ctx.in[0].data;
  const double* __restrict alpha = ctx.in[1].data;
  const double* __restrict beta = ctx.in[2].data;
  for (int64_t k = 0; k < classes; ++k)
    if (__builtin_expect(!std::isfinite(alpha[k]), 0)) return false;
  const int64_t bc = cols * classes;
  for (int64_t i = 0; i < bc; ++i)
    if (__builtin_expect(!std::isfinite(beta[i]), 0)) return false;

  constexpr int64_t kTile = 64;
  constexpr int64_t kStackC = 16;
  constexpr int64_t kStackBC = 256;
  alignas(64) double dk_stack[kStackC * kTile];
  alignas(64) double ek_stack[kStackC * kTile];
  alignas(64) double da_stack[kStackC];
  alignas(64) double db_stack[kStackBC];
  ScratchMark mark(ctx_scratch(ctx));
  double* dk_all = (classes <= kStackC)
                       ? dk_stack
                       : mark.alloc<double>(static_cast<size_t>(classes) *
                                            static_cast<size_t>(kTile));
  double* ek_all = (classes <= kStackC)
                       ? ek_stack
                       : mark.alloc<double>(static_cast<size_t>(classes) *
                                            static_cast<size_t>(kTile));
  double* da = want_da
                   ? ((classes <= kStackC)
                          ? da_stack
                          : mark.alloc<double>(static_cast<size_t>(classes)))
                   : nullptr;
  double* db =
      want_db ? ((bc <= kStackBC) ? db_stack
                                  : mark.alloc<double>(static_cast<size_t>(bc)))
              : nullptr;
  if (want_da) std::fill_n(da, classes, 0.0);
  if (want_db) std::fill_n(db, bc, 0.0);

  alignas(64) double mx[kTile];
  alignas(64) double sum[kTile];
  alignas(64) double inv_sum[kTile];
  alignas(64) double p_buf[kTile];
  alignas(64) double sel_d[kTile];
  alignas(64) double row_lp[kTile];
  int yc[kTile];

  double logp_sum = 0.0;
  double logp_err = 0.0;
  const int c0 = scalar_y ? (y_data[0] - 1) : 0;

  for (int64_t r0 = 0; r0 < rows; r0 += kTile) {
    const int64_t m = std::min<int64_t>(rows - r0, kTile);
#if defined(__aarch64__) || defined(_M_ARM64)
    const float64x2_t zero_v = vdupq_n_f64(0.0);
    const float64x2_t one_v = vdupq_n_f64(1.0);
    uint64x2_t all_ok = vdupq_n_u64(~uint64_t{0});
#endif
    // Pass 1: class-major contiguous logits with 4-column blocking + row max.
    // Accumulate the full predictor dot product (X * beta) before adding
    // alpha[k] once so cancelling predictor terms cannot erase alpha[k].
    for (int64_t k = 0; k < classes; ++k) {
      double* __restrict dkk = dk_all + k * kTile;
      const double* __restrict bk = beta + k * cols;
      const double ak = alpha[k];
      int64_t p = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
      const float64x2_t av = vdupq_n_f64(ak);
      if (p + 4 <= cols) {
        const float64x2_t b0 = vdupq_n_f64(bk[0]);
        const float64x2_t b1 = vdupq_n_f64(bk[1]);
        const float64x2_t b2 = vdupq_n_f64(bk[2]);
        const float64x2_t b3 = vdupq_n_f64(bk[3]);
        const double* __restrict x0 = x + 0 * rows + r0;
        const double* __restrict x1 = x + 1 * rows + r0;
        const double* __restrict x2 = x + 2 * rows + r0;
        const double* __restrict x3 = x + 3 * rows + r0;
        int64_t j = 0;
        for (; j + 2 <= m; j += 2) {
          float64x2_t l = vmulq_f64(vld1q_f64(x0 + j), b0);
          l = vfmaq_f64(l, vld1q_f64(x1 + j), b1);
          l = vfmaq_f64(l, vld1q_f64(x2 + j), b2);
          l = vfmaq_f64(l, vld1q_f64(x3 + j), b3);
          vst1q_f64(dkk + j, l);
        }
        for (; j < m; ++j) {
          double l = x0[j] * bk[0];
          l = std::fma(x1[j], bk[1], l);
          l = std::fma(x2[j], bk[2], l);
          l = std::fma(x3[j], bk[3], l);
          dkk[j] = l;
        }
        p = 4;
      } else {
        const float64x2_t b0 = vdupq_n_f64(bk[0]);
        const double* __restrict x0 = x + r0;
        int64_t j = 0;
        for (; j + 2 <= m; j += 2)
          vst1q_f64(dkk + j, vmulq_f64(vld1q_f64(x0 + j), b0));
        for (; j < m; ++j) dkk[j] = x0[j] * bk[0];
        p = 1;
      }
      for (; p + 4 <= cols; p += 4) {
        const float64x2_t b0 = vdupq_n_f64(bk[p + 0]);
        const float64x2_t b1 = vdupq_n_f64(bk[p + 1]);
        const float64x2_t b2 = vdupq_n_f64(bk[p + 2]);
        const float64x2_t b3 = vdupq_n_f64(bk[p + 3]);
        const double* __restrict x0 = x + (p + 0) * rows + r0;
        const double* __restrict x1 = x + (p + 1) * rows + r0;
        const double* __restrict x2 = x + (p + 2) * rows + r0;
        const double* __restrict x3 = x + (p + 3) * rows + r0;
        int64_t j = 0;
        for (; j + 2 <= m; j += 2) {
          float64x2_t l = vld1q_f64(dkk + j);
          l = vfmaq_f64(l, vld1q_f64(x0 + j), b0);
          l = vfmaq_f64(l, vld1q_f64(x1 + j), b1);
          l = vfmaq_f64(l, vld1q_f64(x2 + j), b2);
          l = vfmaq_f64(l, vld1q_f64(x3 + j), b3);
          vst1q_f64(dkk + j, l);
        }
        for (; j < m; ++j) {
          double l = dkk[j];
          l = std::fma(x0[j], bk[p + 0], l);
          l = std::fma(x1[j], bk[p + 1], l);
          l = std::fma(x2[j], bk[p + 2], l);
          l = std::fma(x3[j], bk[p + 3], l);
          dkk[j] = l;
        }
      }
      for (; p < cols; ++p) {
        const float64x2_t bp = vdupq_n_f64(bk[p]);
        const double* __restrict xp = x + p * rows + r0;
        int64_t j = 0;
        for (; j + 2 <= m; j += 2)
          vst1q_f64(dkk + j,
                    vfmaq_f64(vld1q_f64(dkk + j), vld1q_f64(xp + j), bp));
        for (; j < m; ++j) dkk[j] = std::fma(xp[j], bk[p], dkk[j]);
      }
      int64_t j = 0;
      if (k == 0) {
        for (; j + 2 <= m; j += 2) {
          const float64x2_t l = vaddq_f64(vld1q_f64(dkk + j), av);
          all_ok = vandq_u64(all_ok, vceqq_f64(vsubq_f64(l, l), zero_v));
          vst1q_f64(dkk + j, l);
          vst1q_f64(mx + j, l);
        }
        for (; j < m; ++j) {
          const double l = dkk[j] + ak;
          if (__builtin_expect(!std::isfinite(l), 0)) return false;
          dkk[j] = l;
          mx[j] = l;
        }
      } else {
        for (; j + 2 <= m; j += 2) {
          const float64x2_t l = vaddq_f64(vld1q_f64(dkk + j), av);
          all_ok = vandq_u64(all_ok, vceqq_f64(vsubq_f64(l, l), zero_v));
          vst1q_f64(dkk + j, l);
          const float64x2_t mv = vld1q_f64(mx + j);
          vst1q_f64(mx + j, vbslq_f64(vcgtq_f64(l, mv), l, mv));
        }
        for (; j < m; ++j) {
          const double l = dkk[j] + ak;
          if (__builtin_expect(!std::isfinite(l), 0)) return false;
          dkk[j] = l;
          if (l > mx[j]) mx[j] = l;
        }
      }
#else
      // Match Eigen's pmadd behavior: fused when hardware FMA is available,
      // unfused otherwise (avoiding slow software libm fma in the hot loop).
      const auto fmadd = [](double a, double b, double acc) noexcept {
#if defined(__FMA__)
        return std::fma(a, b, acc);
#else
        return acc + a * b;
#endif
      };
      if (p + 4 <= cols) {
        const double* __restrict x0 = x + 0 * rows + r0;
        const double* __restrict x1 = x + 1 * rows + r0;
        const double* __restrict x2 = x + 2 * rows + r0;
        const double* __restrict x3 = x + 3 * rows + r0;
        const double b0 = bk[0], b1 = bk[1], b2 = bk[2], b3 = bk[3];
        for (int64_t j = 0; j < m; ++j) {
          double l = x0[j] * b0;
          l = fmadd(x1[j], b1, l);
          l = fmadd(x2[j], b2, l);
          l = fmadd(x3[j], b3, l);
          dkk[j] = l;
        }
        p = 4;
      } else {
        const double* __restrict x0 = x + r0;
        const double b0 = bk[0];
        for (int64_t j = 0; j < m; ++j) dkk[j] = x0[j] * b0;
        p = 1;
      }
      for (; p + 4 <= cols; p += 4) {
        const double* __restrict x0 = x + (p + 0) * rows + r0;
        const double* __restrict x1 = x + (p + 1) * rows + r0;
        const double* __restrict x2 = x + (p + 2) * rows + r0;
        const double* __restrict x3 = x + (p + 3) * rows + r0;
        const double b0 = bk[p + 0], b1 = bk[p + 1], b2 = bk[p + 2],
                     b3 = bk[p + 3];
        for (int64_t j = 0; j < m; ++j) {
          double l = dkk[j];
          l = fmadd(x0[j], b0, l);
          l = fmadd(x1[j], b1, l);
          l = fmadd(x2[j], b2, l);
          l = fmadd(x3[j], b3, l);
          dkk[j] = l;
        }
      }
      for (; p < cols; ++p) {
        const double* __restrict xp = x + p * rows + r0;
        const double bp = bk[p];
        for (int64_t j = 0; j < m; ++j) dkk[j] = fmadd(xp[j], bp, dkk[j]);
      }
      int bad = 0;
      if (k == 0) {
        for (int64_t j = 0; j < m; ++j) {
          const double l = dkk[j] + ak;
          bad |= !std::isfinite(l);
          dkk[j] = l;
          mx[j] = l;
        }
      } else {
        for (int64_t j = 0; j < m; ++j) {
          const double l = dkk[j] + ak;
          bad |= !std::isfinite(l);
          dkk[j] = l;
          if (l > mx[j]) mx[j] = l;
        }
      }
      if (__builtin_expect(bad != 0, 0)) return false;
#endif
    }

    // Pass 2: shift by row max, evaluate vectorized exp, accumulate sum.
#if defined(__aarch64__) || defined(_M_ARM64)
    for (int64_t k = 0; k < classes; ++k) {
      double* __restrict dkk = dk_all + k * kTile;
      double* __restrict ekk = ek_all + k * kTile;
      int64_t j = 0;
      if (k == 0) {
        for (; j + 2 <= m; j += 2) {
          const float64x2_t d =
              vsubq_f64(vld1q_f64(dkk + j), vld1q_f64(mx + j));
          const float64x2_t e = block_math::exp_tab_f64x2_checked(d, all_ok);
          vst1q_f64(dkk + j, d);
          vst1q_f64(ekk + j, e);
          vst1q_f64(sum + j, e);
        }
        for (; j < m; ++j) {
          const double d = dkk[j] - mx[j];
          const double e = ir::lse_exp(d);
          dkk[j] = d;
          ekk[j] = e;
          sum[j] = e;
        }
      } else {
        for (; j + 2 <= m; j += 2) {
          const float64x2_t d =
              vsubq_f64(vld1q_f64(dkk + j), vld1q_f64(mx + j));
          const float64x2_t e = block_math::exp_tab_f64x2_checked(d, all_ok);
          vst1q_f64(dkk + j, d);
          vst1q_f64(ekk + j, e);
          vst1q_f64(sum + j, vaddq_f64(vld1q_f64(sum + j), e));
        }
        for (; j < m; ++j) {
          const double d = dkk[j] - mx[j];
          const double e = ir::lse_exp(d);
          dkk[j] = d;
          ekk[j] = e;
          sum[j] += e;
        }
      }
    }
    if (__builtin_expect(
            (vgetq_lane_u64(all_ok, 0) & vgetq_lane_u64(all_ok, 1)) == 0, 0))
      return false;
    {
      int64_t j = 0;
      for (; j + 2 <= m; j += 2)
        vst1q_f64(inv_sum + j, vdivq_f64(one_v, vld1q_f64(sum + j)));
      for (; j < m; ++j) inv_sum[j] = 1.0 / sum[j];
    }
#else
    for (int64_t k = 0; k < classes; ++k) {
      double* __restrict dkk = dk_all + k * kTile;
      double* __restrict ekk = ek_all + k * kTile;
      for (int64_t j = 0; j < m; ++j) dkk[j] -= mx[j];
      block_math::exp_span(dkk, ekk, m);
      if (k == 0)
        for (int64_t j = 0; j < m; ++j) sum[j] = ekk[j];
      else
        for (int64_t j = 0; j < m; ++j) sum[j] += ekk[j];
    }
    for (int64_t j = 0; j < m; ++j) inv_sum[j] = 1.0 / sum[j];
#endif

    // Gather selected class indices and shifted logits once per tile.
    if (scalar_y) {
      const double* __restrict dkc = dk_all + static_cast<int64_t>(c0) * kTile;
      for (int64_t j = 0; j < m; ++j) sel_d[j] = dkc[j];
    } else {
      for (int64_t j = 0; j < m; ++j) {
        const int cj = y_data[r0 + j] - 1;
        yc[j] = cj;
        sel_d[j] = dk_all[static_cast<int64_t>(cj) * kTile + j];
      }
    }

    // Pass 3: gradients for alpha and beta with 4-column-blocked unit-stride
    // dot products against p_buf[0..m).
    if (want_da || want_db) {
      for (int64_t k = 0; k < classes; ++k) {
        const double* __restrict ekk = ek_all + k * kTile;
#if defined(__aarch64__) || defined(_M_ARM64)
        float64x2_t dakv = zero_v;
        double dak = 0.0;
        int64_t j = 0;
        for (; j + 2 <= m; j += 2) {
          const float64x2_t pv =
              vmulq_f64(vld1q_f64(ekk + j), vld1q_f64(inv_sum + j));
          vst1q_f64(p_buf + j, pv);
          if (want_da) dakv = vsubq_f64(dakv, pv);
        }
        for (; j < m; ++j) {
          const double pv = ekk[j] * inv_sum[j];
          p_buf[j] = pv;
          if (want_da) dak -= pv;
        }
        if (want_da) da[k] += dak + vaddvq_f64(dakv);
        if (want_db) {
          double* __restrict dbk = db + k * cols;
          int64_t p = 0;
          for (; p + 4 <= cols; p += 4) {
            const double* __restrict x0 = x + (p + 0) * rows + r0;
            const double* __restrict x1 = x + (p + 1) * rows + r0;
            const double* __restrict x2 = x + (p + 2) * rows + r0;
            const double* __restrict x3 = x + (p + 3) * rows + r0;
            float64x2_t d0 = zero_v, d1 = zero_v, d2 = zero_v, d3 = zero_v;
            int64_t jj = 0;
            for (; jj + 2 <= m; jj += 2) {
              const float64x2_t pv = vld1q_f64(p_buf + jj);
              d0 = vaddq_f64(d0, vmulq_f64(vld1q_f64(x0 + jj), pv));
              d1 = vaddq_f64(d1, vmulq_f64(vld1q_f64(x1 + jj), pv));
              d2 = vaddq_f64(d2, vmulq_f64(vld1q_f64(x2 + jj), pv));
              d3 = vaddq_f64(d3, vmulq_f64(vld1q_f64(x3 + jj), pv));
            }
            double s0 = vaddvq_f64(d0), s1 = vaddvq_f64(d1),
                   s2 = vaddvq_f64(d2), s3 = vaddvq_f64(d3);
            for (; jj < m; ++jj) {
              const double pv = p_buf[jj];
              s0 += x0[jj] * pv;
              s1 += x1[jj] * pv;
              s2 += x2[jj] * pv;
              s3 += x3[jj] * pv;
            }
            dbk[p + 0] -= s0;
            dbk[p + 1] -= s1;
            dbk[p + 2] -= s2;
            dbk[p + 3] -= s3;
          }
          for (; p < cols; ++p) {
            const double* __restrict xp = x + p * rows + r0;
            float64x2_t dv = zero_v;
            int64_t jj = 0;
            for (; jj + 2 <= m; jj += 2)
              dv = vaddq_f64(
                  dv, vmulq_f64(vld1q_f64(xp + jj), vld1q_f64(p_buf + jj)));
            double sv = vaddvq_f64(dv);
            for (; jj < m; ++jj) sv += xp[jj] * p_buf[jj];
            dbk[p] -= sv;
          }
        }
#else
        double dak = 0.0;
        for (int64_t j = 0; j < m; ++j) {
          const double pv = ekk[j] * inv_sum[j];
          p_buf[j] = pv;
          if (want_da) dak -= pv;
        }
        if (want_da) da[k] += dak;
        if (want_db) {
          double* __restrict dbk = db + k * cols;
          int64_t p = 0;
          for (; p + 4 <= cols; p += 4) {
            const double* __restrict x0 = x + (p + 0) * rows + r0;
            const double* __restrict x1 = x + (p + 1) * rows + r0;
            const double* __restrict x2 = x + (p + 2) * rows + r0;
            const double* __restrict x3 = x + (p + 3) * rows + r0;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int64_t jj = 0; jj < m; ++jj) {
              const double pv = p_buf[jj];
              s0 += x0[jj] * pv;
              s1 += x1[jj] * pv;
              s2 += x2[jj] * pv;
              s3 += x3[jj] * pv;
            }
            dbk[p + 0] -= s0;
            dbk[p + 1] -= s1;
            dbk[p + 2] -= s2;
            dbk[p + 3] -= s3;
          }
          for (; p < cols; ++p) {
            const double* __restrict xp = x + p * rows + r0;
            double sv = 0.0;
            for (int64_t jj = 0; jj < m; ++jj) sv += xp[jj] * p_buf[jj];
            dbk[p] -= sv;
          }
        }
#endif
      }
    }

    // Pass 4: row log probabilities and observed-class gradient increments.
    int lp_bad = 0;
    for (int64_t i = 0; i < m; ++i) {
      const double lpj = block_math::log_normal(inv_sum[i]) + sel_d[i];
      lp_bad |= !std::isfinite(lpj);
      row_lp[i] = lpj;
    }
    if (__builtin_expect(lp_bad != 0, 0)) return false;
    const double tile_lp = pairwise_sum(row_lp, m);
    if (rows <= kTile)
      logp_sum = tile_lp;
    else
      two_sum_finite_into(logp_sum, tile_lp, logp_err);
    if (want_da) {
      if (scalar_y)
        da[c0] += static_cast<double>(m);
      else
        for (int64_t i = 0; i < m; ++i) da[yc[i]] += 1.0;
    }
    if (want_db) {
      if (scalar_y) {
        double* __restrict dbc = db + static_cast<int64_t>(c0) * cols;
        for (int64_t p = 0; p < cols; ++p) {
          const double* __restrict xp = x + p * rows + r0;
          double sx = 0.0;
          for (int64_t i = 0; i < m; ++i) sx += xp[i];
          dbc[p] += sx;
        }
      } else {
        for (int64_t p = 0; p < cols; ++p) {
          const double* __restrict xp = x + p * rows + r0;
          for (int64_t i = 0; i < m; ++i)
            db[static_cast<int64_t>(yc[i]) * cols + p] += xp[i];
        }
      }
    }
  }

  const double logp = (rows <= kTile || !std::isfinite(logp_sum))
                          ? logp_sum
                          : (logp_sum + logp_err);
  if (__builtin_expect(!std::isfinite(logp), 0)) return false;
  if (want_da) {
    for (int64_t k = 0; k < classes; ++k)
      if (__builtin_expect(!std::isfinite(da[k]), 0)) return false;
  }
  if (want_db) {
    for (int64_t i = 0; i < bc; ++i)
      if (__builtin_expect(!std::isfinite(db[i]), 0)) return false;
  }
  if (want_da) std::copy_n(da, classes, s.buf[1]);
  if (want_db) std::copy_n(db, bc, s.buf[2]);
  if (need_grad) {
    s.deposited = true;
    *s.connected = 1.0;
  }
  s.value = logp;
  return true;
}

[[gnu::noinline]] bool clglm_rows_small_k(KernelCtx& ctx, TailSink& s,
                                          const int* y_data, bool scalar_y,
                                          int64_t rows, int64_t classes,
                                          unsigned active_mask) {
  if (classes < 2 || classes > 8) return false;
  const bool need_grad = !values_only(ctx) && ctx.scratch != nullptr;
  const double* __restrict x = ctx.in[0].data;
  const double* __restrict alpha = ctx.in[1].data;
  const double* __restrict beta = ctx.in[2].data;
  double logp = 0.0;
  if (!clglm_rows_small_k_c1(x, alpha, beta, y_data, rows,
                             static_cast<int>(classes), scalar_y, active_mask,
                             need_grad, s.buf[0], s.buf[1], s.buf[2], logp))
    return false;
  if (need_grad) {
    s.deposited = true;
    *s.connected = 1.0;
  }
  s.value = logp;
  return true;
}

// Stan Math's categorical_logit_glm_lpmf with every operand active, except
// for how the log density is summed. Stan Math adds sum(log normalizer),
// -sum(row max) and sum(selected logit) one after another. When the logits
// sit far from zero the last two cancel, and their rounding errors are left
// at the scale of the result. Here each row's log probability is formed first
// (clglm_eval_rows) and the rows are added pairwise. The partials for the
// intercept and the weights are Stan Math's expressions. Those for the design
// matrix come from clglm_design_partials, which keeps a shift of every class
// alike out of them.
void clglm_rows_compensated(KernelCtx& ctx, TailSink& s, const int* y_data,
                            bool scalar_y, int64_t rows, int64_t cols,
                            unsigned active_mask) {
  const int64_t classes = ctx.in[1].len;
  clglm_check_outcomes(y_data, scalar_y, rows, classes);
  if (cols == 1 && classes >= 2 && classes <= 8 &&
      clglm_rows_small_k(ctx, s, y_data, scalar_y, rows, classes, active_mask))
    return;
  if (cols >= 1 && cols <= 64 && classes >= 2 && (active_mask & 1u) == 0 &&
      clglm_rows_tiled(ctx, s, y_data, scalar_y, rows, cols, classes,
                       active_mask))
    return;
  ScratchMark scratch(ctx_scratch(ctx));
  double* row_lp = scratch.alloc<double>(static_cast<size_t>(rows));
  const ClglmRows r =
      clglm_eval_rows(ctx, scratch, y_data, scalar_y, rows, cols, row_lp);
  const double logp = pairwise_sum(row_lp, rows);
  if (__builtin_expect(!std::isfinite(logp), 0))
    clglm_check_finite(ctx, rows, cols);
  if (!values_only(ctx) && ctx.scratch != nullptr) {
    const CMapM x_val(ctx.in[0].data, rows, cols);
    if (active_mask & 1u)
      clglm_design_partials(
          r.exp_lin, r.inv_sum, ctx.in[2].data, rows, cols, classes, y_data,
          scalar_y, scratch.alloc<double>(static_cast<size_t>(rows)), s.buf[0]);
    if (active_mask & 6u) {
      // Reuse the exps in place for neg_softmax_lin.
      Eigen::Map<MatD> neg_softmax(r.exp_lin, rows, classes);
      neg_softmax.array().colwise() *=
          -Eigen::Map<const Eigen::ArrayXd>(r.inv_sum, rows);
      if (active_mask & 2u) {
        Eigen::Map<Eigen::VectorXd> alpha_partials(s.buf[1], classes);
        alpha_partials = neg_softmax.colwise().sum().transpose();
        if (scalar_y) {
          const int c0 = y_data[0] - 1;
          for (int64_t i = 0; i < rows; ++i) alpha_partials[c0] += 1;
        } else {
          for (int64_t i = 0; i < rows; ++i) alpha_partials[y_data[i] - 1] += 1;
        }
      }
      if (active_mask & 4u) {
        Eigen::Map<Eigen::MatrixXd> beta_derivative(s.buf[2], cols, classes);
        eigen_dgemm_into(beta_derivative.data(), cols, classes, rows,
                         x_val.data(), rows, true, neg_softmax.data(), rows,
                         false, 1.0, 0.0);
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

// Out of line, so that its loops get registers of their own. Inlined into
// clglm_fwd, next to the Stan Math call, GCC 13 stored a register to the
// stack on every trip of the outer-product loop below, and
// grsm_latent_reg_irt took 5% more cycles per gradient on x86-64.
[[gnu::noinline]] void clglm_rows_fwd(KernelCtx& ctx, const GlmLayout& layout) {
  const int64_t rows = layout.rows, cols = layout.cols;
  const int64_t classes = ctx.in[1].len;
  if (ctx.out.len != rows || ctx.in[0].len != rows * cols ||
      ctx.in[2].len != cols * classes)
    throw std::logic_error("malformed categorical_logit_glm rows op");
  const bool scalar_y = layout.scalar_outcome(0);
  const int* y = ctx.idata;
  clglm_check_outcomes(y, scalar_y, rows, classes);
  const DensityMode mode = density_mode(ctx);
  const unsigned active = mode.active & 0x7u;
  if (mode.propto && active == 0) {
    std::fill_n(ctx.out.data, rows, 0.0);
    return;
  }
  ScratchMark scratch(ctx_scratch(ctx));
  const ClglmRows r =
      clglm_eval_rows(ctx, scratch, y, scalar_y, rows, cols, ctx.out.data);
  if (values_only(ctx) || ctx.scratch == nullptr) return;
  double* dx = ctx.scratch;
  double* g = dx + rows * cols;
  double* xs = g + rows * classes;
  // g(i, k) = (k == y_i ? 1 : 0) - p(i, k), column by column.
  for (int64_t k = 0; k < classes; ++k) {
    const double* e = r.exp_lin + k * rows;
    double* gk = g + k * rows;
    for (int64_t i = 0; i < rows; ++i) gk[i] = 0.0 - e[i] * r.inv_sum[i];
  }
  for (int64_t i = 0; i < rows; ++i) {
    const int64_t yi = (scalar_y ? y[0] : y[i]) - 1;
    g[i + yi * rows] = 1.0 - r.exp_lin[i + yi * rows] * r.inv_sum[i];
  }
  if (active & 1u)
    clglm_design_partials(r.exp_lin, r.inv_sum, ctx.in[2].data, rows, cols,
                          classes, y, scalar_y,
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

void clglm_direct_fwd(KernelCtx& ctx, TailSink& s, const GlmLayout& layout,
                      int64_t classes, bool propto, unsigned active_mask) {
  static constexpr const char* fn = "categorical_logit_glm_lpmf";
  const bool row_vec = (layout.flags & kGlmRowVectorDesign) != 0;
  const bool scalar_y = layout.scalar_outcome(0);
  const int64_t rows = layout.rows, cols = layout.cols;
  const int64_t n_y = scalar_y ? 1 : layout.n_outcomes;
  const int64_t N_instances = row_vec ? n_y : rows;
  const int* y_data = ctx.idata;
  const bool need_grad = !values_only(ctx) && ctx.scratch != nullptr;
  std::vector<int> y_vec(y_data, y_data + layout.n_outcomes);
  if (scalar_y)
    stanli::checks::check_consistent_size(fn, "Vector of dependent variables",
                                          y_data[0], N_instances);
  else
    stanli::checks::check_consistent_size(fn, "Vector of dependent variables",
                                          y_vec, N_instances);
  const CMapM x_val(ctx.in[0].data, rows, cols);
  const CMapV alpha_val(ctx.in[1].data, ctx.in[1].len);
  const int64_t beta_rows =
      classes > 0 ? (ctx.in[2].len / classes) : (ctx.in[2].len == 0 ? cols : 0);
  const CMapM beta_val(ctx.in[2].data, beta_rows, classes);
  stanli::checks::check_consistent_size(fn, "Intercept vector", alpha_val,
                                        classes);
  stanli::checks::check_size_match(fn, "x.cols()", cols, "beta.rows()",
                                   beta_val.rows());
  if (N_instances == 0 || classes == 1) {
    s.value = 0.0;
    if (need_grad) *s.connected = 0.0;
    return;
  }
  with_glm_integer(y_vec, scalar_y, [&](const auto& outcome) {
    stanli::checks::check_bounded(fn, "categorical outcome out of support",
                                  outcome, 1, classes);
  });
  if (propto && active_mask == 0) {
    s.value = 0.0;
    if (need_grad) *s.connected = 0.0;
    return;
  }
  const Eigen::MatrixXd x_mat = x_val;
  const Eigen::MatrixXd beta_mat = beta_val;
  const auto alpha_row = alpha_val.transpose();
  const int64_t x_rows = row_vec ? 1 : rows;
  Eigen::ArrayXXd lin =
      cols > 0 ? Eigen::ArrayXXd((x_mat * beta_mat).rowwise() + alpha_row)
               : Eigen::ArrayXXd(alpha_row.array().replicate(x_rows, 1));
  Eigen::ArrayXd lin_max = lin.rowwise().maxCoeff();
  using std::exp;
  Eigen::ArrayXXd exp_lin = exp(lin.colwise() - lin_max);
  Eigen::ArrayXd inv_sum_exp_lin = 1 / exp_lin.rowwise().sum();
  double logp = inv_sum_exp_lin.log().sum() - lin_max.sum();
  if (row_vec) logp *= static_cast<double>(N_instances);
  for (int64_t i = 0; i < N_instances; ++i) {
    const int yi = (scalar_y ? y_data[0] : y_data[i]) - 1;
    logp += row_vec ? lin(0, yi) : lin(i, yi);
  }
  if (!std::isfinite(logp)) {
    stanli::checks::check_finite(fn, "Weight vector", beta_val);
    stanli::checks::check_finite(fn, "Intercept", alpha_val);
    stanli::checks::check_finite(fn, "Matrix of independent variables", x_val);
  }
  if (need_grad) {
    const double scale = row_vec ? static_cast<double>(N_instances) : 1.0;
    if (cols > 0 && (active_mask & 1u)) {
      Eigen::Map<Eigen::ArrayXXd> dx(s.buf[0], x_rows, cols);
      if (row_vec) {
        Eigen::Array<double, 1, Eigen::Dynamic> beta_y =
            beta_mat.col((scalar_y ? y_data[0] : y_data[0]) - 1)
                .transpose()
                .array();
        for (int64_t i = 1; i < N_instances; ++i)
          beta_y += beta_mat.col((scalar_y ? y_data[0] : y_data[i]) - 1)
                        .transpose()
                        .array();
        dx = beta_y -
             (exp_lin.matrix() * beta_mat.transpose()).array().colwise() *
                 inv_sum_exp_lin * scale;
      } else {
        Eigen::ArrayXXd beta_y(N_instances, cols);
        for (int64_t i = 0; i < N_instances; ++i)
          beta_y.row(i) = beta_mat.col((scalar_y ? y_data[0] : y_data[i]) - 1)
                              .transpose()
                              .array();
        dx = beta_y -
             (exp_lin.matrix() * beta_mat.transpose()).array().colwise() *
                 inv_sum_exp_lin;
      }
    }
    if (active_mask & 6u) {
      Eigen::ArrayXXd neg_softmax = exp_lin.colwise() * -inv_sum_exp_lin;
      if (active_mask & 2u) {
        Eigen::Map<VecD> da(s.buf[1], classes);
        if (row_vec)
          da = neg_softmax.colwise().sum().transpose() * scale;
        else
          da = neg_softmax.colwise().sum().transpose();
        for (int64_t i = 0; i < N_instances; ++i)
          da[(scalar_y ? y_data[0] : y_data[i]) - 1] += 1.0;
      }
      if (active_mask & 4u) {
        Eigen::Map<MatD> db(s.buf[2], cols, classes);
        if (cols > 0) {
          MatD beta_deriv = x_mat.transpose() * neg_softmax.matrix();
          if (row_vec) beta_deriv *= scale;
          for (int64_t i = 0; i < N_instances; ++i) {
            const int yi = (scalar_y ? y_data[0] : y_data[i]) - 1;
            beta_deriv.col(yi) +=
                row_vec ? x_mat.row(0).transpose() : x_mat.row(i).transpose();
          }
          db = std::move(beta_deriv);
        }
      }
    }
    s.deposited = true;
    *s.connected = 1.0;
  }
  s.value = logp;
}

void clglm_fwd(KernelCtx& ctx) {
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  if (density_mode(ctx).elementwise) {
    clglm_rows_fwd(ctx, layout);
    return;
  }
  const int64_t rows = layout.rows, cols = layout.cols;
  // beta is cols by classes. With no covariates beta is empty, and alpha
  // (one intercept per class) gives the class count, as in
  // clglm_rows_compensated and clglm_rows_fwd.
  const int64_t classes = cols > 0 ? ctx.in[2].len / cols : ctx.in[1].len;
  const bool scalar_y = layout.scalar_outcome(0);
  const unsigned raw_active = density_mode(ctx).active & 0x7u;
  const bool propto = density_mode(ctx).propto;
  const unsigned active_mask = (!propto && raw_active == 0) ? 0x7u : raw_active;
  const bool need_grad = !values_only(ctx) && ctx.scratch != nullptr;
  TailSink s = tail_sink<3>(ctx);
  if (propto && raw_active == 0) {
    std::vector<int> y(ctx.idata, ctx.idata + layout.n_outcomes);
    const CMapM Xd(ctx.in[0].data, rows, cols);
    const CMapV alpha_d(ctx.in[1].data, ctx.in[1].len);
    const CMapM beta_d(ctx.in[2].data, cols, classes);
    s.value = with_glm_integer(y, scalar_y, [&](const auto& outcome) {
      return stan::math::categorical_logit_glm_lpmf<true>(outcome, Xd, alpha_d,
                                                          beta_d);
    });
    if (need_grad) *s.connected = 0.0;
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
  clglm_direct_fwd(ctx, s, layout, classes, propto, active_mask);
  ctx.out.data[0] = s.value;
}
[[gnu::noinline]] void olglm_slow(KernelCtx& ctx, const GlmLayout& layout) {
  static constexpr const char* fn = "ordered_logistic_glm_lpmf";
  const bool row_vec = (layout.flags & kGlmRowVectorDesign) != 0;
  const int64_t rows = layout.rows, cols = layout.cols;
  const int64_t n_cuts = ctx.in[2].len;
  const int64_t N_classes = n_cuts + 1;
  const bool scalar_y = layout.scalar_outcome(0);
  const int64_t N_instances =
      row_vec ? (scalar_y ? 1 : layout.n_outcomes) : rows;
  const bool need_grad = !values_only(ctx) && ctx.scratch != nullptr;
  const unsigned active_mask = density_mode(ctx).active & 0x7u;
  const bool propto = density_mode(ctx).propto;
  std::vector<int> y(ctx.idata, ctx.idata + layout.n_outcomes);
  TailSink s = tail_sink<3>(ctx);
  if (scalar_y)
    stanli::checks::check_consistent_size(fn, "Vector of dependent variables",
                                          ctx.idata[0], N_instances);
  else
    stanli::checks::check_consistent_size(fn, "Vector of dependent variables",
                                          y, N_instances);
  const CMapM Xd(ctx.in[0].data, rows, cols);
  const CMapV beta_d(ctx.in[1].data, ctx.in[1].len);
  const CMapV cuts_d(ctx.in[2].data, n_cuts);
  stanli::checks::check_consistent_size(fn, "Weight vector", beta_d, cols);
  with_glm_integer(y, scalar_y, [&](const auto& outcome) {
    stanli::checks::check_bounded(fn, "Vector of dependent variables", outcome,
                                  1, N_classes);
  });
  stanli::checks::check_ordered(fn, "Cut-points", cuts_d);
  if (N_classes > 1) {
    if (N_classes > 2)
      stanli::checks::check_finite(fn, "Final cut-point",
                                   cuts_d[N_classes - 2]);
    stanli::checks::check_finite(fn, "First cut-point", cuts_d[0]);
  }
  if (N_instances == 0 || n_cuts == 0 || (propto && active_mask == 0)) {
    if (need_grad) *s.connected = 0.0;
    ctx.out.data[0] = 0.0;
    return;
  }
  Eigen::ArrayXd cuts_y1(N_instances), cuts_y2(N_instances);
  for (int64_t i = 0; i < N_instances; ++i) {
    const int c = scalar_y ? ctx.idata[0] : ctx.idata[i];
    cuts_y1[i] = (c != N_classes) ? cuts_d[c - 1]
                                  : std::numeric_limits<double>::infinity();
    cuts_y2[i] =
        (c != 1) ? cuts_d[c - 2] : -std::numeric_limits<double>::infinity();
  }
  Eigen::ArrayXd location(N_instances);
  if (row_vec) {
    const double l0 = cols > 0 ? Xd.row(0).dot(beta_d) : 0.0;
    location.setConstant(l0);
  } else if (cols > 0) {
    location = (Xd * beta_d).array();
  } else {
    location.setZero();
  }
  if (!std::isfinite(row_vec ? location[0] : location.sum())) {
    stanli::checks::check_finite(fn, "Weight vector", beta_d);
    stanli::checks::check_finite(fn, "Matrix of independent variables", Xd);
  }
  Eigen::ArrayXd cut2 = location - cuts_y2;
  Eigen::ArrayXd cut1 = location - cuts_y1;
  Eigen::ArrayXd m_log_1p_exp_cut1 =
      (cut1 > 0.0).select(-cut1, 0.0) - (-cut1.abs()).exp().log1p();
  Eigen::ArrayXd m_log_1p_exp_m_cut2 =
      (cut2 <= 0.0).select(cut2, 0.0) - (-cut2.abs()).exp().log1p();
  double logp = 0.0;
  for (int64_t i = 0; i < N_instances; ++i) {
    const int c = scalar_y ? ctx.idata[0] : ctx.idata[i];
    if (c == 1)
      logp += m_log_1p_exp_cut1[i];
    else if (c == N_classes)
      logp += m_log_1p_exp_m_cut2[i];
    else
      logp += m_log_1p_exp_m_cut2[i] +
              stan::math::log1m_exp(cut1[i] - cut2[i]) + m_log_1p_exp_cut1[i];
  }
  if (need_grad) {
    Eigen::ArrayXd e1 = (-cut1.abs()).exp();
    Eigen::ArrayXd e2 = (-cut2.abs()).exp();
    Eigen::ArrayXd exp_cuts_diff = (cuts_y2 - cuts_y1).exp();
    Eigen::ArrayXd inv_neg2 =
        (cut2 > 0.0).select(e2 / (1.0 + e2), 1.0 / (1.0 + e2));
    Eigen::ArrayXd inv_neg1 =
        (cut1 > 0.0).select(e1 / (1.0 + e1), 1.0 / (1.0 + e1));
    Eigen::ArrayXd d1 = inv_neg2 - exp_cuts_diff / (exp_cuts_diff - 1.0);
    Eigen::ArrayXd d2 = 1.0 / (1.0 - exp_cuts_diff) - inv_neg1;
    Eigen::RowVectorXd dloc = (d1 - d2).matrix().transpose();
    if (ctx.in[0].len > 0) {
      Eigen::Map<MatD> dX(s.buf[0], row_vec ? 1 : rows, cols);
      if (row_vec)
        dX = (beta_d * dloc.sum()).transpose();
      else
        dX = (beta_d * dloc).transpose();
    }
    if (ctx.in[1].len > 0) {
      Eigen::Map<VecD> db(s.buf[1], cols);
      if (row_vec)
        db = Xd.row(0).transpose() * dloc.sum();
      else
        db = (dloc * Xd).transpose();
    }
    std::fill_n(s.buf[2], n_cuts, 0.0);
    for (int64_t i = 0; i < N_instances; ++i) {
      const int c = scalar_y ? ctx.idata[0] : ctx.idata[i];
      if (c != N_classes) s.buf[2][c - 1] += d2[i];
      if (c != 1) s.buf[2][c - 2] -= d1[i];
    }
    *s.connected = 1.0;
  }
  ctx.out.data[0] = logp;
}
// The fast path's scratch: the flag below in the connection slot, one
// derivative of the log density per row's location in the first `rows`
// cells of X's partials, then d/d beta and d/d cuts. The forward cannot see
// which inputs receive an adjoint, so olglm_bwd forms X's partials
// (location derivative times beta, as Stan Math does) only when X has one.
// olglm_slow's sink writes 1.0 there instead, with X's partials in full.
constexpr double kOlglmLocationScratch = 2.0;

// 64-row stack-tiled fast path for ordered_logistic_glm_lpmf when X is
// inactive and 1 <= cols <= 16. Fuses X * beta (hardware FMA matching Eigen
// pmadd), ordered logistic evaluation (via ordered_chunk_spans / scalar tail),
// and X^T * dloc inside one L1-resident tile without writing loc[rows] or
// dloc[rows] to memory/scratch. Returns false to fall back to olglm_slow on
// any non-finite location or location sum.
[[gnu::noinline]] bool olglm_tiled_inactive_x(
    const KernelCtx& ctx, int64_t rows, int64_t cols, const int* __restrict y,
    bool scalar_y, const double* __restrict cut, int64_t n_cuts,
    bool want_dbeta, bool want_dcuts, double& logp_out) {
  const double* __restrict x = ctx.in[0].data;
  const double* __restrict beta = ctx.in[1].data;
  const int n_classes = static_cast<int>(n_cuts) + 1;
  const bool tile_grad = want_dbeta || want_dcuts;
  const bool use_comp = rows > kPairwiseBlock;

  constexpr int64_t kChunk = 64;
  constexpr int64_t kStackCuts = 32;
  constexpr int64_t kStackCols = 16;
  alignas(64) double loc[kChunk];
  alignas(64) double dloc_tile[kChunk];
  alignas(64) double db_buf[kStackCols];
  alignas(64) double log1m_stack[kStackCuts];
  alignas(64) double ediff_stack[kStackCuts];
  alignas(64) double ratio_stack[kStackCuts];
  alignas(64) double csum_stack[kStackCuts];
  alignas(64) double cerr_stack[kStackCuts];
  alignas(64) double cchk_stack[kStackCuts];
  ScratchMark scratch(ctx_scratch(ctx));
  const auto nc = static_cast<size_t>(n_cuts);
  double* log1m_exp_diff =
      (n_cuts <= kStackCuts) ? log1m_stack : scratch.alloc<double>(nc);
  double* ediff_tbl =
      (n_cuts <= kStackCuts) ? ediff_stack : scratch.alloc<double>(nc);
  double* ediff_ratio =
      (n_cuts <= kStackCuts) ? ratio_stack : scratch.alloc<double>(nc);
  double* cut_sum =
      tile_grad
          ? ((n_cuts <= kStackCuts) ? csum_stack : scratch.alloc<double>(nc))
          : nullptr;
  double* cut_err =
      (tile_grad && use_comp)
          ? ((n_cuts <= kStackCuts) ? cerr_stack : scratch.alloc<double>(nc))
          : nullptr;
  double* cut_chunk =
      (tile_grad && use_comp)
          ? ((n_cuts <= kStackCuts) ? cchk_stack : scratch.alloc<double>(nc))
          : nullptr;

  ordered_logistic_prep_cuts(cut, n_cuts, log1m_exp_diff, ediff_tbl,
                             ediff_ratio);
  if (tile_grad) {
    std::fill_n(cut_sum, nc, 0.0);
    if (use_comp) std::fill_n(cut_err, nc, 0.0);
  }
  if (want_dbeta) std::fill_n(db_buf, static_cast<size_t>(cols), 0.0);

  double logp_sum = 0.0;
  double logp_err = 0.0;
  double loc_sum = 0.0;

  for (int64_t r0 = 0; r0 < rows; r0 += kChunk) {
    const int64_t m = std::min<int64_t>(rows - r0, kChunk);
    // Step 1: loc[0..m) via 4-column-blocked unit-stride FMA (matches Eigen
    // pmadd order p = 0, 1, 2, ...).
    int64_t p = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
    const float64x2_t zero_v = vdupq_n_f64(0.0);
    if (p + 4 <= cols) {
      const float64x2_t b0 = vdupq_n_f64(beta[0]);
      const float64x2_t b1 = vdupq_n_f64(beta[1]);
      const float64x2_t b2 = vdupq_n_f64(beta[2]);
      const float64x2_t b3 = vdupq_n_f64(beta[3]);
      const double* __restrict x0 = x + 0 * rows + r0;
      const double* __restrict x1 = x + 1 * rows + r0;
      const double* __restrict x2 = x + 2 * rows + r0;
      const double* __restrict x3 = x + 3 * rows + r0;
      int64_t j = 0;
      for (; j + 2 <= m; j += 2) {
        float64x2_t l = vmulq_f64(vld1q_f64(x0 + j), b0);
        l = vfmaq_f64(l, vld1q_f64(x1 + j), b1);
        l = vfmaq_f64(l, vld1q_f64(x2 + j), b2);
        l = vfmaq_f64(l, vld1q_f64(x3 + j), b3);
        vst1q_f64(loc + j, l);
      }
      // Use std::fma to match the NEON vfmaq_f64 vector lanes (avoiding
      // even/odd row discontinuities; more accurate than Eigen's unfused
      // scalar tail).
      for (; j < m; ++j) {
        double l = x0[j] * beta[0];
        l = std::fma(x1[j], beta[1], l);
        l = std::fma(x2[j], beta[2], l);
        l = std::fma(x3[j], beta[3], l);
        loc[j] = l;
      }
      p = 4;
    } else {
      const float64x2_t b0 = vdupq_n_f64(beta[0]);
      const double* __restrict x0 = x + r0;
      int64_t j = 0;
      for (; j + 2 <= m; j += 2)
        vst1q_f64(loc + j, vmulq_f64(vld1q_f64(x0 + j), b0));
      for (; j < m; ++j) loc[j] = x0[j] * beta[0];
      p = 1;
    }
    for (; p + 4 <= cols; p += 4) {
      const float64x2_t b0 = vdupq_n_f64(beta[p + 0]);
      const float64x2_t b1 = vdupq_n_f64(beta[p + 1]);
      const float64x2_t b2 = vdupq_n_f64(beta[p + 2]);
      const float64x2_t b3 = vdupq_n_f64(beta[p + 3]);
      const double* __restrict x0 = x + (p + 0) * rows + r0;
      const double* __restrict x1 = x + (p + 1) * rows + r0;
      const double* __restrict x2 = x + (p + 2) * rows + r0;
      const double* __restrict x3 = x + (p + 3) * rows + r0;
      int64_t j = 0;
      for (; j + 2 <= m; j += 2) {
        float64x2_t l = vld1q_f64(loc + j);
        l = vfmaq_f64(l, vld1q_f64(x0 + j), b0);
        l = vfmaq_f64(l, vld1q_f64(x1 + j), b1);
        l = vfmaq_f64(l, vld1q_f64(x2 + j), b2);
        l = vfmaq_f64(l, vld1q_f64(x3 + j), b3);
        vst1q_f64(loc + j, l);
      }
      for (; j < m; ++j) {
        double l = loc[j];
        l = std::fma(x0[j], beta[p + 0], l);
        l = std::fma(x1[j], beta[p + 1], l);
        l = std::fma(x2[j], beta[p + 2], l);
        l = std::fma(x3[j], beta[p + 3], l);
        loc[j] = l;
      }
    }
    for (; p < cols; ++p) {
      const float64x2_t bp = vdupq_n_f64(beta[p]);
      const double* __restrict xp = x + p * rows + r0;
      int64_t j = 0;
      for (; j + 2 <= m; j += 2)
        vst1q_f64(loc + j,
                  vfmaq_f64(vld1q_f64(loc + j), vld1q_f64(xp + j), bp));
      for (; j < m; ++j) loc[j] = std::fma(xp[j], beta[p], loc[j]);
    }
#else
    const auto fmadd = [](double a, double b, double acc) noexcept {
#if defined(__FMA__)
      return std::fma(a, b, acc);
#else
      return acc + a * b;
#endif
    };
    if (p + 4 <= cols) {
      const double* __restrict x0 = x + 0 * rows + r0;
      const double* __restrict x1 = x + 1 * rows + r0;
      const double* __restrict x2 = x + 2 * rows + r0;
      const double* __restrict x3 = x + 3 * rows + r0;
      const double b0 = beta[0], b1 = beta[1], b2 = beta[2], b3 = beta[3];
      for (int64_t j = 0; j < m; ++j) {
        double l = x0[j] * b0;
        l = fmadd(x1[j], b1, l);
        l = fmadd(x2[j], b2, l);
        l = fmadd(x3[j], b3, l);
        loc[j] = l;
      }
      p = 4;
    } else {
      const double* __restrict x0 = x + r0;
      const double b0 = beta[0];
      for (int64_t j = 0; j < m; ++j) loc[j] = x0[j] * b0;
      p = 1;
    }
    for (; p + 4 <= cols; p += 4) {
      const double* __restrict x0 = x + (p + 0) * rows + r0;
      const double* __restrict x1 = x + (p + 1) * rows + r0;
      const double* __restrict x2 = x + (p + 2) * rows + r0;
      const double* __restrict x3 = x + (p + 3) * rows + r0;
      const double b0 = beta[p + 0], b1 = beta[p + 1], b2 = beta[p + 2],
                   b3 = beta[p + 3];
      for (int64_t j = 0; j < m; ++j) {
        double l = loc[j];
        l = fmadd(x0[j], b0, l);
        l = fmadd(x1[j], b1, l);
        l = fmadd(x2[j], b2, l);
        l = fmadd(x3[j], b3, l);
        loc[j] = l;
      }
    }
    for (; p < cols; ++p) {
      const double* __restrict xp = x + p * rows + r0;
      const double bp = beta[p];
      for (int64_t j = 0; j < m; ++j) loc[j] = fmadd(xp[j], bp, loc[j]);
    }
#endif
    for (int64_t j = 0; j < m; ++j) loc_sum += loc[j];
    if (__builtin_expect(!std::isfinite(loc_sum), 0)) return false;

    // Step 2: evaluate ordered logistic on the 64-row L1 tile.
    double lp_blk = 0.0;
    if (tile_grad && use_comp) std::fill_n(cut_chunk, nc, 0.0);
    double* __restrict dst_cuts = (tile_grad && use_comp) ? cut_chunk : cut_sum;
    const int* __restrict yt = scalar_y ? y : (y + r0);
    if (m >= kOrderedSpanMin) {
      if (tile_grad)
        lp_blk = scalar_y ? ordered_chunk_spans<true, true>(
                                loc, yt, 0, m, cut, n_cuts, log1m_exp_diff,
                                ediff_ratio, dloc_tile, dst_cuts)
                          : ordered_chunk_spans<true, false>(
                                loc, yt, 0, m, cut, n_cuts, log1m_exp_diff,
                                ediff_ratio, dloc_tile, dst_cuts);
      else
        lp_blk = scalar_y ? ordered_chunk_spans<false, true>(
                                loc, yt, 0, m, cut, n_cuts, log1m_exp_diff,
                                ediff_ratio, nullptr, nullptr)
                          : ordered_chunk_spans<false, false>(
                                loc, yt, 0, m, cut, n_cuts, log1m_exp_diff,
                                ediff_ratio, nullptr, nullptr);
    } else {
      for (int64_t j = 0; j < m; ++j) {
        const int c = scalar_y ? yt[0] : yt[j];
        const double li = loc[j];
        double e1 = 0.0, e2 = 0.0, l1 = 0.0, l2 = 0.0;
        if (c == 1) {
          e1 = std::exp(-std::fabs(li - cut[0]));
          l1 = std::log1p(e1);
        } else if (c == n_classes) {
          e2 = std::exp(-std::fabs(li - cut[n_cuts - 1]));
          l2 = std::log1p(e2);
        } else {
          const int64_t k = static_cast<int64_t>(c - 2);
          const double cut1 = li - cut[c - 1];
          const double cut2 = li - cut[c - 2];
          if (cut1 >= 0.0) {
            e1 = std::exp(-cut1);
            e2 = e1 * ediff_tbl[k];
          } else if (cut2 <= 0.0) {
            e2 = std::exp(cut2);
            e1 = e2 * ediff_tbl[k];
          } else {
            e1 = std::exp(cut1);
            e2 = std::exp(-cut2);
          }
          l1 = std::log1p(e1);
          l2 = std::log1p(e2);
        }
        lp_blk += tile_grad
                      ? ordered_logistic_accum_row<true>(
                            c, n_classes, li, cut, n_cuts, e1, e2, l1, l2,
                            log1m_exp_diff, ediff_ratio, dloc_tile, j, dst_cuts)
                      : ordered_logistic_accum_row<false>(
                            c, n_classes, li, cut, n_cuts, e1, e2, l1, l2,
                            log1m_exp_diff, ediff_ratio, nullptr, j, nullptr);
      }
    }
    if (use_comp) {
      two_sum_finite_into(logp_sum, lp_blk, logp_err);
      if (tile_grad)
        for (int64_t k = 0; k < n_cuts; ++k)
          two_sum_finite_into(cut_sum[k], cut_chunk[k], cut_err[k]);
    } else {
      logp_sum += lp_blk;
    }

    // Step 3: accumulate d_beta = X^T * dloc while tile is hot in L1.
    if (want_dbeta) {
      int64_t q = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
      for (; q + 4 <= cols; q += 4) {
        const double* __restrict x0 = x + (q + 0) * rows + r0;
        const double* __restrict x1 = x + (q + 1) * rows + r0;
        const double* __restrict x2 = x + (q + 2) * rows + r0;
        const double* __restrict x3 = x + (q + 3) * rows + r0;
        float64x2_t d0 = zero_v, d1 = zero_v, d2 = zero_v, d3 = zero_v;
        int64_t j = 0;
        for (; j + 2 <= m; j += 2) {
          const float64x2_t g = vld1q_f64(dloc_tile + j);
          d0 = vfmaq_f64(d0, vld1q_f64(x0 + j), g);
          d1 = vfmaq_f64(d1, vld1q_f64(x1 + j), g);
          d2 = vfmaq_f64(d2, vld1q_f64(x2 + j), g);
          d3 = vfmaq_f64(d3, vld1q_f64(x3 + j), g);
        }
        double s0 = vaddvq_f64(d0), s1 = vaddvq_f64(d1), s2 = vaddvq_f64(d2),
               s3 = vaddvq_f64(d3);
        for (; j < m; ++j) {
          const double g = dloc_tile[j];
          s0 = std::fma(x0[j], g, s0);
          s1 = std::fma(x1[j], g, s1);
          s2 = std::fma(x2[j], g, s2);
          s3 = std::fma(x3[j], g, s3);
        }
        db_buf[q + 0] += s0;
        db_buf[q + 1] += s1;
        db_buf[q + 2] += s2;
        db_buf[q + 3] += s3;
      }
      for (; q < cols; ++q) {
        const double* __restrict xp = x + q * rows + r0;
        float64x2_t dv = zero_v;
        int64_t j = 0;
        for (; j + 2 <= m; j += 2)
          dv = vfmaq_f64(dv, vld1q_f64(xp + j), vld1q_f64(dloc_tile + j));
        double sv = vaddvq_f64(dv);
        for (; j < m; ++j) sv = std::fma(xp[j], dloc_tile[j], sv);
        db_buf[q] += sv;
      }
#else
      for (; q + 4 <= cols; q += 4) {
        const double* __restrict x0 = x + (q + 0) * rows + r0;
        const double* __restrict x1 = x + (q + 1) * rows + r0;
        const double* __restrict x2 = x + (q + 2) * rows + r0;
        const double* __restrict x3 = x + (q + 3) * rows + r0;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int64_t j = 0; j < m; ++j) {
          const double g = dloc_tile[j];
          s0 = fmadd(x0[j], g, s0);
          s1 = fmadd(x1[j], g, s1);
          s2 = fmadd(x2[j], g, s2);
          s3 = fmadd(x3[j], g, s3);
        }
        db_buf[q + 0] += s0;
        db_buf[q + 1] += s1;
        db_buf[q + 2] += s2;
        db_buf[q + 3] += s3;
      }
      for (; q < cols; ++q) {
        const double* __restrict xp = x + q * rows + r0;
        double sv = 0.0;
        for (int64_t j = 0; j < m; ++j) sv = fmadd(xp[j], dloc_tile[j], sv);
        db_buf[q] += sv;
      }
#endif
    }
  }

  logp_out =
      (use_comp && std::isfinite(logp_sum)) ? (logp_sum + logp_err) : logp_sum;
  const int64_t conn_off = ctx.in[0].len + ctx.in[1].len + ctx.in[2].len;
  if (want_dbeta) std::copy_n(db_buf, cols, ctx.scratch + ctx.in[0].len);
  if (want_dcuts) {
    double* d_cuts = ctx.scratch + ctx.in[0].len + ctx.in[1].len;
    for (int64_t k = 0; k < n_cuts; ++k)
      d_cuts[k] = (use_comp && std::isfinite(cut_sum[k]))
                      ? (cut_sum[k] + cut_err[k])
                      : cut_sum[k];
  }
  if (!values_only(ctx) && ctx.scratch != nullptr)
    ctx.scratch[conn_off] = tile_grad ? kOlglmLocationScratch : 0.0;
  return true;
}

void olglm_fwd(KernelCtx& ctx) {
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const int64_t rows = layout.rows, cols = layout.cols;
  const int64_t n_cuts = ctx.in[2].len;
  const unsigned raw_active = density_mode(ctx).active & 0x7u;
  const bool propto = density_mode(ctx).propto;
  const unsigned active_mask = (!propto && raw_active == 0) ? 0x7u : raw_active;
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
  const bool want_dloc = need_grad && ((active_mask & 3u) != 0);
  const bool want_dbeta = need_grad && ((active_mask & 2u) != 0);
  const bool want_dcuts = need_grad && ((active_mask & 4u) != 0);
  if ((active_mask & 1u) == 0 && cols <= 16) {
    double logp = 0.0;
    if (olglm_tiled_inactive_x(ctx, rows, cols, y, scalar_y, cut, n_cuts,
                               want_dbeta, want_dcuts, logp)) {
      ctx.out.data[0] = logp;
      return;
    }
    olglm_slow(ctx, layout);
    return;
  }
  ScratchMark scratch(ctx_scratch(ctx));
  double* loc = scratch.alloc<double>(static_cast<size_t>(rows));
  const CMapM X(ctx.in[0].data, rows, cols);
  const CMapV beta(ctx.in[1].data, cols);
  eigen_dgemm_into(loc, rows, 1, cols, X.data(), rows, false, beta.data(), cols,
                   false, 1.0, 0.0);
  double loc_sum = 0.0;
  for (int64_t i = 0; i < rows; ++i) loc_sum += loc[i];
  if (!std::isfinite(loc_sum)) {
    olglm_slow(ctx, layout);
    return;
  }
  // X's partials hold rows * cols >= rows cells. ordered_logistic_core keys
  // gradient computation off dloc != nullptr, so pass dloc when d_cuts is
  // requested even if X and beta are inactive.
  double* dloc = (want_dloc || want_dcuts) ? ctx.scratch : nullptr;
  double* d_beta = want_dbeta ? (ctx.scratch + ctx.in[0].len) : nullptr;
  double* d_cuts =
      want_dcuts ? (ctx.scratch + ctx.in[0].len + ctx.in[1].len) : nullptr;
  const double logp = ordered_logistic_core(loc, y, rows, scalar_y, cut, n_cuts,
                                            dloc, d_cuts, scratch.arena());
  if (need_grad) {
    if (want_dbeta)
      eigen_dgemm_into(d_beta, cols, 1, rows, X.data(), rows, true, dloc, rows,
                       false, 1.0, 0.0);
    ctx.scratch[conn_off] =
        (want_dloc || want_dcuts) ? kOlglmLocationScratch : 0.0;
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
    const double* dloc = s;
    const double* beta = ctx.in[1].data;
    double* dX = ctx.in_adj[0].data;
    for (int64_t j = 0; j < cols; ++j) {
      const double bj = beta[j];
      double* col = dX + j * rows;
      for (int64_t i = 0; i < rows; ++i) col[i] += w * (dloc[i] * bj);
    }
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

void register_matrix_ordered_kernels() {
  register_kernel(OP_ORDERED_LOGISTIC_LPMF, Kernel{ologistic_fwd, ologistic_bwd,
                                                   recorded_tail_scratch<2>});
  register_kernel(OP_ORDERED_PROBIT_LPMF,
                  Kernel{oprobit_fwd, oprobit_bwd, oprobit_scratch});
  register_kernel(OP_CATEGORICAL_LOGIT_GLM_LPMF,
                  Kernel{clglm_fwd, clglm_bwd, clglm_scratch, nullptr,
                         backward_reads_none, adj_overwrite_first_n<3>});
  register_kernel(OP_ORDERED_LOGISTIC_GLM_LPMF,
                  Kernel{olglm_fwd, olglm_bwd, recorded_tail_scratch<3>});
}

}  // namespace stanli
