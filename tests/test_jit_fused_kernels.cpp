// Unit tests for process-once veclift f64v micro-kernels in
// runtime/src/jit_fused_kernels.cpp (short_lse and fused_glm_gather).
#include <stanli/block_math_prim.hpp>
#include <stanli/jit_env.hpp>
#include <stanli/jit_fused_kernels.hpp>
#include <stanli/short_lse.hpp>

#include "expect.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

constexpr int64_t kSizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 64, 257};

struct Rng {
  uint64_t s = 0x9e3779b97f4a7c15ULL;
  double u01() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(s >> 11) * 0x1.0p-53;
  }
  double range(double lo, double hi) { return lo + (hi - lo) * u01(); }
};

bool jit_disabled_by_env() {
  return stanli::jit_env::env_truthy("STANLI_DISABLE_JIT_FUSED") ||
         stanli::jit_env::env_truthy("STANLI_NO_JIT_FUSED") ||
         stanli::jit_env::env_truthy("STANLI_NO_JIT");
}

double ref_poisson_exp(double th) {
  return std::fabs(th) <= 700.0 ? stanli::block_math::exp_tab(th)
                                : std::exp(th);
}

void ref_bernoulli_lp_d(double y, double sg, double& lp, double& d) {
  const double a = std::fabs(y);
  const double u = stanli::block_math::exp_tab(-a);
  const double l = stanli::block_math::log1p_unit(u);
  const bool neg = y < 0.0;
  lp = neg ? y - l : -l;
  d = sg * ((neg ? 1.0 : u) / (1.0 + u));
}

void test_short_lse_rows() {
  Rng rng;
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();

  for (int64_t K = 2; K <= 8; ++K) {
    for (int64_t pad : {int64_t{0}, int64_t{3}}) {
      const int64_t rs = K + pad;
      for (int64_t off : {int64_t{0}, int64_t{1}}) {
        for (int64_t R : kSizes) {
          std::vector<double> x_buf(static_cast<size_t>(R * rs + off + 4), 0.0);
          std::vector<double> y_buf(static_cast<size_t>(R + off + 4), -99.0);
          std::vector<double> t_buf(static_cast<size_t>(R + off + 4), 0.0);
          std::vector<double> c_buf(static_cast<size_t>(R * rs + off + 4), 0.0);
          std::vector<double> w_buf(static_cast<size_t>(R * rs + off + 4), 0.0);
          double* x = x_buf.data() + off;
          double* y = y_buf.data() + off;
          double* t = t_buf.data() + off;
          double* c = c_buf.data() + off;
          double* want_c = w_buf.data() + off;

          for (int64_t r = 0; r < R; ++r) {
            const double spread =
                (r % 4 == 0) ? 2000.0 : ((r % 4 == 1) ? 60.0 : 8.0);
            for (int64_t k = 0; k < K; ++k) {
              double v = rng.range(-0.6 * spread, 0.4 * spread);
              if (r % 19 == 0 && k == 0) v = -inf;
              if (r % 23 == 0 && k == K - 1) v = inf;
              if (r % 29 == 0 && k == (r % K)) v = nan;
              if (r % 31 == 0 && k == 1) v = x[r * rs] - 720.0;  // [-746, -700)
              x[r * rs + k] = v;
              const double init_c = rng.range(-1.0, 1.0);
              c[r * rs + k] = init_c;
              want_c[r * rs + k] = init_c;
            }
            t[r] = rng.range(-2.0, 2.0);
          }

          expect_true("short_lse_rows ok",
                      stanli::jit_fused::short_lse_rows(x, rs, K, R, y));
          for (int64_t r = 0; r < R; ++r) {
            const double want = stanli::ir::short_lse_row(x + r * rs, K);
            const std::string tag =
                "short_lse fwd K=" + std::to_string(K) +
                " rs=" + std::to_string(rs) + " off=" + std::to_string(off) +
                " R=" + std::to_string(R) + " r=" + std::to_string(r);
            expect_eq_or_both_nan(tag, y[r], want);
          }
          expect_eq("short_lse fwd canary", y[R], -99.0);

          expect_true(
              "short_lse_rows_pullback ok",
              stanli::jit_fused::short_lse_rows_pullback(x, rs, K, R, y, t, c));
          for (int64_t r = 0; r < R; ++r) {
            stanli::ir::short_lse_row_pullback(x + r * rs, K, y[r], t[r],
                                               want_c + r * rs);
            for (int64_t k = 0; k < K; ++k) {
              const std::string tag =
                  "short_lse bwd K=" + std::to_string(K) +
                  " rs=" + std::to_string(rs) + " R=" + std::to_string(R) +
                  " r=" + std::to_string(r) + " k=" + std::to_string(k);
              expect_eq_or_both_nan(tag, c[r * rs + k], want_c[r * rs + k]);
            }
          }
        }
      }
    }
  }
}

void test_glm_block_eta() {
  Rng rng;
  for (int64_t K :
       {int64_t{1}, int64_t{3}, int64_t{4}, int64_t{32}, int64_t{35}}) {
    for (int64_t off : {int64_t{0}, int64_t{1}}) {
      for (int64_t m : kSizes) {
        const int64_t ldX = m + 5;
        std::vector<double> X_buf(static_cast<size_t>(ldX * K + off + 4), 0.0);
        std::vector<double> b_buf(static_cast<size_t>(K + off + 4), 0.0);
        std::vector<double> e_buf(static_cast<size_t>(m + off + 4), -77.0);
        double* X = X_buf.data() + off;
        double* beta = b_buf.data() + off;
        double* eta = e_buf.data() + off;

        for (int64_t k = 0; k < K; ++k) {
          beta[k] = rng.range(-1.5, 1.5);
          for (int64_t i = 0; i < m; ++i) X[k * ldX + i] = rng.range(-2.0, 2.0);
        }

        expect_true("glm_block_eta ok",
                    stanli::jit_fused::glm_block_eta(X, ldX, K, m, beta, eta));
        for (int64_t i = 0; i < m; ++i) {
          double want = X[i] * beta[0];
          for (int64_t k = 1; k < K; ++k)
            want = stanli::block_math::madd(X[k * ldX + i], beta[k], want);
          expect_eq("glm_block_eta K=" + std::to_string(K) +
                        " m=" + std::to_string(m) + " i=" + std::to_string(i),
                    eta[i], want);
        }
        expect_eq("glm_block_eta canary", eta[m], -77.0);
      }
    }
  }
}

void test_bernoulli_logit_block() {
  Rng rng;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  for (int64_t nc = 0; nc <= 4; ++nc) {
    for (int64_t off : {int64_t{0}, int64_t{1}}) {
      for (int64_t m : kSizes) {
        std::vector<double> yt_buf(static_cast<size_t>(m + off + 4), 0.0);
        std::vector<double> sg_buf(static_cast<size_t>(m + off + 4), 0.0);
        std::vector<double> lp_buf(static_cast<size_t>(m + off + 4), -55.0);
        std::vector<double> d_buf(static_cast<size_t>(m + off + 4), -66.0);
        std::vector<std::vector<double>> x_bufs(static_cast<size_t>(nc));
        const double* x_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
        for (int64_t c = 0; c < nc; ++c) {
          x_bufs[static_cast<size_t>(c)].resize(
              static_cast<size_t>(m + off + 4), 0.0);
          x_ptrs[c] = x_bufs[static_cast<size_t>(c)].data() + off;
        }
        double* yt = yt_buf.data() + off;
        double* sg = sg_buf.data() + off;
        double* lp = lp_buf.data() + off;
        double* d = d_buf.data() + off;
        for (int64_t i = 0; i < m; ++i) {
          yt[i] = rng.range(-19.5, 19.5);
          sg[i] = (i & 1) ? 1.0 : -1.0;
          for (int64_t c = 0; c < nc; ++c)
            x_bufs[static_cast<size_t>(c)][static_cast<size_t>(i + off)] =
                rng.range(-2.0, 2.0);
        }

        double lps[4] = {}, ds[4] = {}, cols[8] = {};
        int did_sums = -1;
        expect_true(
            "bernoulli_logit_block ok",
            stanli::jit_fused::bernoulli_logit_block(
                yt, sg, lp, d, m, x_ptrs, nc, 1, lps, ds, cols, &did_sums));
        expect_true("bernoulli_logit_block did_sums==1", did_sums == 1);

        double ref_lps[4] = {}, ref_ds[4] = {}, ref_cols[8] = {};
        for (int64_t i = 0; i < m; ++i) {
          double rl = 0.0, rd = 0.0;
          ref_bernoulli_lp_d(yt[i], sg[i], rl, rd);
          expect_ulp(
              "bern lp nc=" + std::to_string(nc) + " m=" + std::to_string(m),
              lp[i], rl, 2);
          expect_ulp(
              "bern d nc=" + std::to_string(nc) + " m=" + std::to_string(m),
              d[i], rd, 2);
          if (i < (m / 4) * 4) {
            ref_lps[i & 3] += lp[i];
            ref_ds[i & 3] += d[i];
          }
          if (i < (m / 2) * 2) {
            for (int64_t c = 0; c < nc; ++c)
              ref_cols[c * 2 + (i & 1)] += x_ptrs[c][i] * d[i];
          }
        }
        for (int l = 0; l < 4; ++l) {
          expect_ulp("bern lps4", lps[l], ref_lps[l], 8);
          expect_ulp("bern ds4", ds[l], ref_ds[l], 8);
        }
        for (int64_t c = 0; c < nc; ++c) {
          const double got = cols[c * 2] + cols[c * 2 + 1];
          const double want = ref_cols[c * 2] + ref_cols[c * 2 + 1];
          const double tol = 1e-12 * (1.0 + std::fabs(want));
          expect_true(
              "bern cols nc=" + std::to_string(nc) + " m=" + std::to_string(m),
              std::fabs(got - want) <= tol);
        }
        expect_eq("bern lp canary", lp[m], -55.0);

        // Out-of-range / NaN / Inf must report did_sums == 0.
        if (m > 0) {
          yt[m - 1] = (m % 3 == 0) ? nan : (m % 3 == 1 ? inf : 25.0);
          did_sums = 99;
          expect_true(
              "bernoulli_logit_block oob ok",
              stanli::jit_fused::bernoulli_logit_block(
                  yt, sg, lp, d, m, x_ptrs, nc, 1, lps, ds, cols, &did_sums));
          expect_true("bernoulli_logit_block oob did_sums==0", did_sums == 0);
        }
      }
    }
  }

  // Regression test for Pair2 sequential even/odd association on W=4 (AVX2):
  // mod-4 lanes would accumulate +Inf and -Inf separately and fold to NaN.
  {
    constexpr int64_t N = 16;
    std::vector<double> yt(N, 0.0), sg(N, 1.0), lp(N, 0.0), d(N, 0.0);
    std::vector<double> x_col(N, 0.0);
    for (int64_t i = 0; i < N; i += 4) {
      x_col[static_cast<size_t>(i + 0)] = DBL_MAX;
      x_col[static_cast<size_t>(i + 1)] = 0.0;
      x_col[static_cast<size_t>(i + 2)] = -DBL_MAX;
      x_col[static_cast<size_t>(i + 3)] = 0.0;
    }
    const double* x_ptrs[4] = {x_col.data(), x_col.data(), x_col.data(),
                               x_col.data()};
    for (int64_t nc = 1; nc <= 4; ++nc) {
      double lps[4] = {}, ds[4] = {}, cols[8] = {};
      int did_sums = -1;
      expect_true("bern pair2 assoc ok",
                  stanli::jit_fused::bernoulli_logit_block(
                      yt.data(), sg.data(), lp.data(), d.data(), N, x_ptrs, nc,
                      1, lps, ds, cols, &did_sums));
      expect_true("bern pair2 assoc did_sums==1", did_sums == 1);
      for (int64_t c = 0; c < nc; ++c) {
        const std::string tag = "bern pair2 assoc nc=" + std::to_string(nc) +
                                " c=" + std::to_string(c);
        expect_eq(tag + " a0", cols[c * 2], 0.0);
        expect_eq(tag + " a1", cols[c * 2 + 1], 0.0);
        expect_eq(tag + " sum", cols[c * 2] + cols[c * 2 + 1], 0.0);
      }
    }
  }

  // K == 1 Inner8 specialized kernel.
  for (int64_t m : kSizes) {
    std::vector<double> yt(static_cast<size_t>(m + 1), 0.0);
    std::vector<double> sg(static_cast<size_t>(m + 1), 1.0);
    std::vector<double> lp(static_cast<size_t>(m + 1), 0.0);
    std::vector<double> d(static_cast<size_t>(m + 1), 0.0);
    std::vector<double> x0(static_cast<size_t>(m + 1), 0.0);
    for (int64_t i = 0; i < m; ++i) {
      yt[static_cast<size_t>(i)] = rng.range(-19.5, 19.5);
      sg[static_cast<size_t>(i)] = (i % 3 == 0) ? -1.0 : 1.0;
      x0[static_cast<size_t>(i)] = rng.range(-3.0, 3.0);
    }
    const int64_t inner8_end = (m / 8) * 8;
    double lps[4] = {}, ds[4] = {}, p8[8] = {};
    int did_sums = -1;
    expect_true("bernoulli_k1 ok",
                stanli::jit_fused::bernoulli_logit_block_k1(
                    yt.data(), sg.data(), lp.data(), d.data(), m, x0.data(),
                    inner8_end, 1, lps, ds, p8, &did_sums));
    expect_true("bernoulli_k1 did_sums==1", did_sums == 1);
    double ref_p8[8] = {};
    for (int64_t i = 0; i < inner8_end; ++i)
      ref_p8[i & 7] += x0[static_cast<size_t>(i)] * d[static_cast<size_t>(i)];
    for (int l = 0; l < 8; ++l) {
      const double tol = 1e-12 * (1.0 + std::fabs(ref_p8[l]));
      expect_true("bern_k1 p8 m=" + std::to_string(m),
                  std::fabs(p8[l] - ref_p8[l]) <= tol);
    }
  }
}

void test_bernoulli_logit_block_fused() {
  Rng rng;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // Single-pass K == 1 fused kernel (Inner8 accumulation).
  for (int base_step : {0, 1}) {
    for (int do_sums : {0, 1}) {
      for (int write_out : {0, 1}) {
        for (int64_t m : kSizes) {
          std::vector<int32_t> y(static_cast<size_t>(m + 1), 0);
          std::vector<double> x0(static_cast<size_t>(m + 1), 0.0);
          std::vector<double> base(static_cast<size_t>(base_step ? m + 1 : 1),
                                   0.0);
          std::vector<double> lp(static_cast<size_t>(m + 1), -55.0);
          std::vector<double> d(static_cast<size_t>(m + 1), -66.0);
          const double beta0 = rng.range(-1.5, 1.5);
          base[0] = rng.range(-2.0, 2.0);
          for (int64_t i = 0; i < m; ++i) {
            y[static_cast<size_t>(i)] = (i % 3 == 0) ? 0 : 1;
            x0[static_cast<size_t>(i)] = rng.range(-3.0, 3.0);
            if (base_step) base[static_cast<size_t>(i)] = rng.range(-2.0, 2.0);
          }
          const int64_t inner8_end = (m / 8) * 8;
          double lps[4] = {1.0, 2.0, 3.0, 4.0};
          double ds[4] = {5.0, 6.0, 7.0, 8.0};
          double p8[8] = {9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0};
          double ref_lps[4] = {1.0, 2.0, 3.0, 4.0};
          double ref_ds[4] = {5.0, 6.0, 7.0, 8.0};
          double ref_p8[8] = {9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0};
          int did_sums = -1;
          expect_true("bern_k1_fused ok",
                      stanli::jit_fused::bernoulli_logit_block_k1_fused(
                          y.data(), x0.data(), beta0, base.data(), base_step,
                          lp.data(), d.data(), m, inner8_end, do_sums,
                          write_out, lps, ds, p8, &did_sums));
          expect_true("bern_k1_fused did_sums", did_sums == do_sums);
          for (int64_t i = 0; i < m; ++i) {
            const double sg = 2.0 * y[static_cast<size_t>(i)] - 1.0;
            const double bv =
                base_step ? base[static_cast<size_t>(i)] : base[0];
            const double yt = sg * (x0[static_cast<size_t>(i)] * beta0 + bv);
            double rl = 0.0, rd = 0.0;
            ref_bernoulli_lp_d(yt, sg, rl, rd);
            if (write_out && do_sums) {
              expect_ulp("bern_k1_fused lp", lp[static_cast<size_t>(i)], rl, 2);
              expect_ulp("bern_k1_fused d", d[static_cast<size_t>(i)], rd, 2);
            } else {
              expect_eq("bern_k1_fused no-write lp", lp[static_cast<size_t>(i)],
                        -55.0);
              expect_eq("bern_k1_fused no-write d", d[static_cast<size_t>(i)],
                        -66.0);
            }
            if (do_sums) {
              if (i < (m / 4) * 4) {
                ref_lps[i & 3] += rl;
                ref_ds[i & 3] += rd;
              }
              if (i < inner8_end)
                ref_p8[i & 7] += x0[static_cast<size_t>(i)] * rd;
            }
          }
          expect_eq("bern_k1_fused lp canary", lp[static_cast<size_t>(m)],
                    -55.0);
          expect_eq("bern_k1_fused d canary", d[static_cast<size_t>(m)], -66.0);
          for (int l = 0; l < 4; ++l) {
            const double lt = 1e-12 * (1.0 + std::fabs(ref_lps[l]));
            const double dt = 1e-12 * (1.0 + std::fabs(ref_ds[l]));
            expect_true("bern_k1_fused lps",
                        std::fabs(lps[l] - ref_lps[l]) <= lt);
            expect_true("bern_k1_fused ds", std::fabs(ds[l] - ref_ds[l]) <= dt);
          }
          for (int l = 0; l < 8; ++l) {
            const double pt = 1e-12 * (1.0 + std::fabs(ref_p8[l]));
            expect_true("bern_k1_fused p8", std::fabs(p8[l] - ref_p8[l]) <= pt);
          }

          // Non-finite / |yt| > 20 must set did_sums == 0 and leave sums
          // intact.
          if (m > 0 && do_sums && write_out) {
            const double saved_lps[4] = {lps[0], lps[1], lps[2], lps[3]};
            const double saved_ds[4] = {ds[0], ds[1], ds[2], ds[3]};
            const double saved_p8[8] = {p8[0], p8[1], p8[2], p8[3],
                                        p8[4], p8[5], p8[6], p8[7]};
            x0[static_cast<size_t>(m - 1)] =
                (m % 3 == 0) ? nan : (m % 3 == 1 ? inf : 25.0);
            const double b_use = (m % 3 == 2) ? 1.5 : beta0;
            did_sums = 99;
            expect_true("bern_k1_fused oob ok",
                        stanli::jit_fused::bernoulli_logit_block_k1_fused(
                            y.data(), x0.data(), b_use, base.data(), base_step,
                            lp.data(), d.data(), m, inner8_end, 1, 1, lps, ds,
                            p8, &did_sums));
            expect_true("bern_k1_fused oob did_sums==0", did_sums == 0);
            for (int l = 0; l < 4; ++l) {
              expect_eq("bern_k1_fused oob lps untouched", lps[l],
                        saved_lps[l]);
              expect_eq("bern_k1_fused oob ds untouched", ds[l], saved_ds[l]);
            }
            for (int l = 0; l < 8; ++l)
              expect_eq("bern_k1_fused oob p8 untouched", p8[l], saved_p8[l]);
          }
        }
      }
    }
  }

  // Single-pass K in [1, 4] fused kernel (Pair2 accumulation).
  for (int64_t nc = 1; nc <= 4; ++nc) {
    for (int base_step : {0, 1}) {
      for (int do_sums : {0, 1}) {
        for (int write_out : {0, 1}) {
          for (int64_t m : kSizes) {
            std::vector<int32_t> y(static_cast<size_t>(m + 1), 0);
            std::vector<std::vector<double>> x_bufs(static_cast<size_t>(nc));
            const double* x_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            double beta[4] = {};
            for (int64_t c = 0; c < nc; ++c) {
              x_bufs[static_cast<size_t>(c)].resize(static_cast<size_t>(m + 1),
                                                    0.0);
              x_ptrs[c] = x_bufs[static_cast<size_t>(c)].data();
              beta[c] = rng.range(-0.8, 0.8);
            }
            std::vector<double> base(static_cast<size_t>(base_step ? m + 1 : 1),
                                     0.0);
            std::vector<double> lp(static_cast<size_t>(m + 1), -55.0);
            std::vector<double> d(static_cast<size_t>(m + 1), -66.0);
            base[0] = rng.range(-1.5, 1.5);
            for (int64_t i = 0; i < m; ++i) {
              y[static_cast<size_t>(i)] = (i & 1);
              if (base_step)
                base[static_cast<size_t>(i)] = rng.range(-1.5, 1.5);
              for (int64_t c = 0; c < nc; ++c)
                x_bufs[static_cast<size_t>(c)][static_cast<size_t>(i)] =
                    rng.range(-2.0, 2.0);
            }
            double lps[4] = {1.0, 2.0, 3.0, 4.0};
            double ds[4] = {5.0, 6.0, 7.0, 8.0};
            double cols[8] = {10, 11, 12, 13, 14, 15, 16, 17};
            double ref_lps[4] = {1.0, 2.0, 3.0, 4.0};
            double ref_ds[4] = {5.0, 6.0, 7.0, 8.0};
            double ref_cols[8] = {10, 11, 12, 13, 14, 15, 16, 17};
            int did_sums = -1;
            expect_true("bern_fused ok",
                        stanli::jit_fused::bernoulli_logit_block_fused(
                            y.data(), x_ptrs, beta, base.data(), base_step, nc,
                            lp.data(), d.data(), m, do_sums, write_out, lps, ds,
                            cols, &did_sums));
            expect_true("bern_fused did_sums", did_sums == do_sums);
            for (int64_t i = 0; i < m; ++i) {
              const double sg = 2.0 * y[static_cast<size_t>(i)] - 1.0;
              double eta = 0.0;
              for (int64_t c = 0; c < nc; ++c)
                eta += x_ptrs[c][static_cast<size_t>(i)] * beta[c];
              const double bv =
                  base_step ? base[static_cast<size_t>(i)] : base[0];
              const double yt = sg * (eta + bv);
              double rl = 0.0, rd = 0.0;
              ref_bernoulli_lp_d(yt, sg, rl, rd);
              if (write_out && do_sums) {
                // Composition of exp_normal + log1p_fdlibm_poly vs libm
                // std::log1p(std::exp(-a)) can differ by up to 3 ULP
                // (~3.8e-16).
                expect_ulp("bern_fused lp", lp[static_cast<size_t>(i)], rl, 4);
                expect_ulp("bern_fused d", d[static_cast<size_t>(i)], rd, 4);
              } else {
                expect_eq("bern_fused no-write lp", lp[static_cast<size_t>(i)],
                          -55.0);
                expect_eq("bern_fused no-write d", d[static_cast<size_t>(i)],
                          -66.0);
              }
              if (do_sums) {
                if (i < (m / 4) * 4) {
                  ref_lps[i & 3] += rl;
                  ref_ds[i & 3] += rd;
                }
                if (i < (m / 2) * 2) {
                  for (int64_t c = 0; c < nc; ++c)
                    ref_cols[c * 2 + (i & 1)] +=
                        x_ptrs[c][static_cast<size_t>(i)] * rd;
                }
              }
            }
            expect_eq("bern_fused lp canary", lp[static_cast<size_t>(m)],
                      -55.0);
            expect_eq("bern_fused d canary", d[static_cast<size_t>(m)], -66.0);
            for (int l = 0; l < 4; ++l) {
              expect_true("bern_fused lps",
                          std::fabs(lps[l] - ref_lps[l]) <=
                              1e-12 * (1.0 + std::fabs(ref_lps[l])));
              expect_true("bern_fused ds",
                          std::fabs(ds[l] - ref_ds[l]) <=
                              1e-12 * (1.0 + std::fabs(ref_ds[l])));
            }
            for (int64_t c = 0; c < nc; ++c) {
              const double got = cols[c * 2] + cols[c * 2 + 1];
              const double want = ref_cols[c * 2] + ref_cols[c * 2 + 1];
              expect_true(
                  "bern_fused cols",
                  std::fabs(got - want) <= 1e-12 * (1.0 + std::fabs(want)));
            }

            if (m > 0 && do_sums && write_out) {
              const double saved_lps[4] = {lps[0], lps[1], lps[2], lps[3]};
              const double saved_ds[4] = {ds[0], ds[1], ds[2], ds[3]};
              double saved_cols[8];
              for (int k = 0; k < 8; ++k) saved_cols[k] = cols[k];
              x_bufs[0][static_cast<size_t>(m - 1)] =
                  (m % 3 == 0) ? nan : (m % 3 == 1 ? inf : 25.0);
              const double old_b0 = beta[0];
              if (m % 3 == 2) beta[0] = 2.0;
              did_sums = 99;
              expect_true(
                  "bern_fused oob ok",
                  stanli::jit_fused::bernoulli_logit_block_fused(
                      y.data(), x_ptrs, beta, base.data(), base_step, nc,
                      lp.data(), d.data(), m, 1, 1, lps, ds, cols, &did_sums));
              beta[0] = old_b0;
              expect_true("bern_fused oob did_sums==0", did_sums == 0);
              for (int l = 0; l < 4; ++l) {
                expect_eq("bern_fused oob lps untouched", lps[l], saved_lps[l]);
                expect_eq("bern_fused oob ds untouched", ds[l], saved_ds[l]);
              }
              for (int k = 0; k < 8; ++k)
                expect_eq("bern_fused oob cols untouched", cols[k],
                          saved_cols[k]);
            }
          }
        }
      }
    }
  }
}

void test_poisson_and_normal() {
  Rng rng;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  for (int64_t m : kSizes) {
    std::vector<double> eta(static_cast<size_t>(m + 1), 0.0);
    std::vector<double> al(static_cast<size_t>(m + 1), 0.0);
    std::vector<double> y_r(static_cast<size_t>(m + 1), 0.0);
    std::vector<int32_t> y_i(static_cast<size_t>(m + 1), 0);
    std::vector<double> lp(static_cast<size_t>(m + 1), 0.0);
    std::vector<double> d(static_cast<size_t>(m + 1), 0.0);
    for (int64_t i = 0; i < m; ++i) {
      eta[static_cast<size_t>(i)] = rng.range(-10.0, 10.0);
      al[static_cast<size_t>(i)] = rng.range(-5.0, 5.0);
      y_r[static_cast<size_t>(i)] = rng.range(-5.0, 5.0);
      y_i[static_cast<size_t>(i)] = static_cast<int32_t>(i % 7);
    }
    if (m >= 5) {
      eta[0] = -800.0;
      eta[1] = 800.0;
      eta[2] = nan;
      eta[3] = -inf;
      eta[4] = inf;
    }
    expect_true("poisson_log_block ok",
                stanli::jit_fused::poisson_log_block(
                    eta.data(), al.data(), y_i.data(), lp.data(), d.data(), m));
    for (int64_t i = 0; i < m; ++i) {
      const double th =
          eta[static_cast<size_t>(i)] + al[static_cast<size_t>(i)];
      const double e_ref = ref_poisson_exp(th);
      const double e_std = std::exp(th);
      const double yd = static_cast<double>(y_i[static_cast<size_t>(i)]);
      const double wlp = yd * th - e_ref;
      const double wd = yd - e_ref;
      // Vector loop and scalar tail must agree bit-for-bit with exp_tab /
      // std::exp outside |theta| <= 700.
      expect_eq_or_both_nan("pois ref lp", lp[static_cast<size_t>(i)], wlp);
      expect_eq_or_both_nan("pois ref d", d[static_cast<size_t>(i)], wd);
      if (std::isfinite(th) && std::fabs(th) <= 700.0) {
        const double slp = yd * th - e_std;
        const double sd = yd - e_std;
        const double eps = std::numeric_limits<double>::epsilon();
        const double lp_tol = 2.0 * eps * (std::fabs(yd * th) + e_std);
        const double d_tol = 2.0 * eps * (std::fabs(yd) + e_std);
        expect_true("pois lp fwd err",
                    std::fabs(lp[static_cast<size_t>(i)] - slp) <= lp_tol);
        expect_true("pois d fwd err",
                    std::fabs(d[static_cast<size_t>(i)] - sd) <= d_tol);
        if (std::fabs(slp) >= 0.5 * e_std)
          expect_ulp("pois lp", lp[static_cast<size_t>(i)], slp, 2);
        if (std::fabs(sd) >= 0.5 * e_std)
          expect_ulp("pois d", d[static_cast<size_t>(i)], sd, 2);
      }
    }

    const double inv_s = 1.0 / 2.5;
    expect_true("normal_id_block ok", stanli::jit_fused::normal_id_block(
                                          y_r.data(), eta.data(), al.data(),
                                          inv_s, lp.data(), d.data(), m));
    for (int64_t i = 0; i < m; ++i) {
      const double ys =
          ((y_r[static_cast<size_t>(i)] - eta[static_cast<size_t>(i)]) -
           al[static_cast<size_t>(i)]) *
          inv_s;
      expect_eq_or_both_nan("norm lp", lp[static_cast<size_t>(i)], ys * ys);
      expect_eq_or_both_nan("norm d", d[static_cast<size_t>(i)], inv_s * ys);
    }
  }

  // Explicit Poisson cancellation sweep (y*theta ~= exp(theta) and
  // y ~= exp(theta)) placed across both vector lanes and scalar tail.
  struct CancelCase {
    int32_t y;
    double theta;
  };
  const CancelCase cases[] = {
      {25, 0x1.55a262ebb9cf5p-5},  // near 0.5 ULP tie on exp(theta)
      {3, 0x1.3cf599d98049cp-1},   // root of 3*theta == exp(theta)
      {10, 0x1.ca10f00373a2ap-4},  // root of 10*theta == exp(theta)
      {10, 0x1.26bb1bbb55516p+1},  // log(10): cancels d = y - exp(theta)
  };
  for (int64_t m :
       {int64_t{1}, int64_t{2}, int64_t{4}, int64_t{5}, int64_t{9}}) {
    for (const CancelCase& cc : cases) {
      std::vector<double> eta(static_cast<size_t>(m), cc.theta);
      std::vector<double> al(static_cast<size_t>(m), 0.0);
      std::vector<int32_t> yi(static_cast<size_t>(m), cc.y);
      std::vector<double> lp(static_cast<size_t>(m), 0.0);
      std::vector<double> d(static_cast<size_t>(m), 0.0);
      expect_true("pois cancel ok", stanli::jit_fused::poisson_log_block(
                                        eta.data(), al.data(), yi.data(),
                                        lp.data(), d.data(), m));
      const double e_ref = ref_poisson_exp(cc.theta);
      const double e_std = std::exp(cc.theta);
      const double yd = static_cast<double>(cc.y);
      const double wlp = yd * cc.theta - e_ref;
      const double wd = yd - e_ref;
      const double slp = yd * cc.theta - e_std;
      const double sd = yd - e_std;
      const double eps = std::numeric_limits<double>::epsilon();
      const double lp_tol = 2.0 * eps * (std::fabs(yd * cc.theta) + e_std);
      const double d_tol = 2.0 * eps * (std::fabs(yd) + e_std);
      for (int64_t i = 0; i < m; ++i) {
        const std::string tag = "pois cancel y=" + std::to_string(cc.y) +
                                " m=" + std::to_string(m) +
                                " i=" + std::to_string(i);
        expect_eq(tag + " ref lp", lp[static_cast<size_t>(i)], wlp);
        expect_eq(tag + " ref d", d[static_cast<size_t>(i)], wd);
        expect_true(tag + " fwd lp",
                    std::fabs(lp[static_cast<size_t>(i)] - slp) <= lp_tol);
        expect_true(tag + " fwd d",
                    std::fabs(d[static_cast<size_t>(i)] - sd) <= d_tol);
      }
      // Mixed cold/hot vector lane: an out-of-range lane (-701) triggers vcold
      // and must still produce bit-identical canonical exp_tab results on
      // in-range lanes and scalar tail alike.
      if (m >= 3) {
        eta[0] = -701.0;
        expect_true(
            "pois mixed cancel ok",
            stanli::jit_fused::poisson_log_block(
                eta.data(), al.data(), yi.data(), lp.data(), d.data(), m));
        for (int64_t i = 1; i < m; ++i) {
          const std::string tag =
              "pois mixed cancel y=" + std::to_string(cc.y) +
              " m=" + std::to_string(m) + " i=" + std::to_string(i);
          expect_eq(tag + " ref lp", lp[static_cast<size_t>(i)], wlp);
          expect_eq(tag + " ref d", d[static_cast<size_t>(i)], wd);
        }
      }
    }
  }
}

void test_fork_safety() {
#if !defined(_WIN32)
  // 1. Fork after initialization.
  const pid_t pid = ::fork();
  expect_true("fork succeeded", pid >= 0);
  if (pid == 0) {
    const double y[4] = {1.0, 2.0, 3.0, 4.0};
    const double eta[4] = {0.5, 1.0, 1.5, 2.0};
    const double al[4] = {0.1, -0.2, 0.3, -0.4};
    double lp[4] = {}, d[4] = {};
    const double inv_s = 0.5;
    const bool ok =
        stanli::jit_fused::normal_id_block(y, eta, al, inv_s, lp, d, 4);
    bool match = ok;
    for (int i = 0; i < 4; ++i) {
      const double ys = ((y[i] - eta[i]) - al[i]) * inv_s;
      match = match && same_bits(lp[i], ys * ys) && same_bits(d[i], inv_s * ys);
    }
    std::_Exit(match ? 0 : 1);
  }
  int status = 0;
  expect_true("waitpid", ::waitpid(pid, &status, 0) == pid);
  expect_true("child exited cleanly",
              WIFEXITED(status) && WEXITSTATUS(status) == 0);

  // 2. Fork while background threads are actively initializing cold caches.
  for (int trial = 0; trial < 4; ++trial) {
    const pid_t sub = ::fork();
    expect_true("fork sub succeeded", sub >= 0);
    if (sub == 0) {
      constexpr int kThreads = 4;
      std::atomic<int> ready{0};
      std::atomic<bool> go{false};
      std::atomic<bool> threads_ok{true};
      std::vector<std::thread> workers;
      workers.reserve(kThreads);
      for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
          ready.fetch_add(1, std::memory_order_release);
          while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
          const double y[4] = {1.0, 2.0, 3.0, 4.0};
          const double eta[4] = {0.25, 0.5, 0.75, 1.0};
          const double al[4] = {0.0, 0.1, -0.1, 0.2};
          double lp[4] = {}, d[4] = {};
          bool ok =
              stanli::jit_fused::normal_id_block(y, eta, al, 0.5, lp, d, 4);
          for (int i = 0; i < 4; ++i) {
            const double ys = ((y[i] - eta[i]) - al[i]) * 0.5;
            ok = ok && same_bits(lp[i], ys * ys) && same_bits(d[i], 0.5 * ys);
          }
          const int64_t K = 2 + (t % 7);
          std::vector<double> x(static_cast<size_t>(K * 4), 0.25);
          double out[4] = {};
          ok = ok && stanli::jit_fused::short_lse_rows(x.data(), K, K, 4, out);
          for (int r = 0; r < 4; ++r)
            ok = ok && same_bits(out[r], stanli::ir::short_lse_row(
                                             x.data() + r * K, K));
          if (!ok) threads_ok.store(false, std::memory_order_release);
        });
      }
      while (ready.load(std::memory_order_acquire) < kThreads)
        std::this_thread::yield();
      go.store(true, std::memory_order_release);

      const pid_t gc = ::fork();
      if (gc == 0) {
        const double y[4] = {1.0, 2.0, 3.0, 4.0};
        const double eta[4] = {0.5, 0.5, 0.5, 0.5};
        const double al[4] = {0.0, 0.0, 0.0, 0.0};
        double lp[4] = {}, d[4] = {};
        bool ok = stanli::jit_fused::normal_id_block(y, eta, al, 0.5, lp, d, 4);
        for (int i = 0; i < 4; ++i) {
          const double ys = ((y[i] - eta[i]) - al[i]) * 0.5;
          ok = ok && same_bits(lp[i], ys * ys) && same_bits(d[i], 0.5 * ys);
        }
        const double x[6] = {0.1, 0.2, 0.3, -0.4, 0.5, -0.6};
        double out[2] = {};
        ok = ok && stanli::jit_fused::short_lse_rows(x, 3, 3, 2, out);
        ok = ok && same_bits(out[0], stanli::ir::short_lse_row(x, 3)) &&
             same_bits(out[1], stanli::ir::short_lse_row(x + 3, 3));
        std::_Exit(ok ? 0 : 2);
      }

      int gc_status = 0;
      const bool gc_ok = (gc > 0) && (::waitpid(gc, &gc_status, 0) == gc) &&
                         WIFEXITED(gc_status) && WEXITSTATUS(gc_status) == 0;
      for (auto& w : workers) w.join();
      std::_Exit((gc_ok && threads_ok.load()) ? 0 : 1);
    }
    int sub_status = 0;
    expect_true("waitpid sub", ::waitpid(sub, &sub_status, 0) == sub);
    expect_true("concurrent fork child exited cleanly",
                WIFEXITED(sub_status) && WEXITSTATUS(sub_status) == 0);
  }
#endif
}

void test_disabled_mode() {
#if !defined(_WIN32)
  for (const char* env_name : {"STANLI_DISABLE_JIT_FUSED", "STANLI_NO_JIT"}) {
    const pid_t pid = ::fork();
    expect_true("disabled fork succeeded", pid >= 0);
    if (pid == 0) {
      ::setenv(env_name, "1", 1);
      const stanli::jit_fused::Info info = stanli::jit_fused::info();
      const double x[4] = {0.1, 0.2, 0.3, 0.4};
      double out[4] = {};
      const int32_t yi[4] = {1, 2, 3, 4};
      int did_sums = -1;
      const bool ok =
          !info.available && !stanli::jit_fused::active() &&
          !stanli::jit_fused::short_lse_rows(x, 2, 2, 2, out) &&
          !stanli::jit_fused::short_lse_rows_pullback(x, 2, 2, 2, x, x, out) &&
          !stanli::jit_fused::glm_block_eta(x, 2, 2, 2, x, out) &&
          !stanli::jit_fused::bernoulli_logit_block(x, x, out, out, 4, nullptr,
                                                    0, 0, nullptr, nullptr,
                                                    nullptr, &did_sums) &&
          !stanli::jit_fused::bernoulli_logit_block_k1(x, x, out, out, 4, x, 0,
                                                       0, nullptr, nullptr,
                                                       nullptr, &did_sums) &&
          !stanli::jit_fused::bernoulli_logit_block_k1_fused(
              yi, x, 1.0, x, 0, out, out, 4, 0, 0, 0, nullptr, nullptr, nullptr,
              &did_sums) &&
          !stanli::jit_fused::bernoulli_logit_block_fused(
              yi, nullptr, x, x, 0, 1, out, out, 4, 0, 0, nullptr, nullptr,
              nullptr, &did_sums) &&
          !stanli::jit_fused::poisson_log_block(x, x, yi, out, out, 4) &&
          !stanli::jit_fused::normal_id_block(x, x, x, 1.0, out, out, 4);
      std::_Exit(ok ? 0 : 1);
    }
    int status = 0;
    expect_true("disabled waitpid", ::waitpid(pid, &status, 0) == pid);
    expect_true("disabled child exited cleanly",
                WIFEXITED(status) && WEXITSTATUS(status) == 0);
  }
#endif
}

}  // namespace

int main() {
#if (defined(__aarch64__) || defined(__x86_64__)) && \
    (defined(__APPLE__) || defined(__linux__) || defined(_WIN32))
  constexpr bool kSupportedNativeHost = true;
#else
  constexpr bool kSupportedNativeHost = false;
#endif
  const bool expect_jit =
      kSupportedNativeHost && stanli::jit_fused::backend_compiled();
  const bool env_disabled = jit_disabled_by_env();
  const stanli::jit_fused::Info info = stanli::jit_fused::info();
  std::printf("jit_fused: available=%d lanes=%d has_fma=%d target=%s\n",
              info.available ? 1 : 0, info.lanes, info.has_fma ? 1 : 0,
              info.target_name);
  if (!expect_jit || env_disabled) {
    expect_true("jit_fused unavailable when disabled or unsupported",
                !info.available);
    expect_true("jit_fused inactive when disabled or unsupported",
                !stanli::jit_fused::active());
    return finish("test_jit_fused_kernels");
  }
  expect_true("jit_fused available on supported native host", info.available);
  if (!info.available) return finish("test_jit_fused_kernels");
  expect_true("jit_fused active", stanli::jit_fused::active());
  test_short_lse_rows();
  test_glm_block_eta();
  test_bernoulli_logit_block();
  test_bernoulli_logit_block_fused();
  test_poisson_and_normal();
  test_fork_safety();
  test_disabled_mode();
  return finish("test_jit_fused_kernels");
}
