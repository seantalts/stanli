// Accuracy, boundary, and kernel-contract tests for pure-double incomplete
// gamma helpers (gamma_inc_double.hpp) and the runtime kernels wired to them:
// OP_GAMMA_P, OP_GAMMA_Q, OP_GAMMA_LCDF, OP_GAMMA_LCCDF, OP_POISSON_LCDF,
// OP_POISSON_LCCDF.
#include "expect.hpp"
#include "oplist.hpp"

#include <stanli/builtin_registry.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/gamma_inc_double.hpp>
#include <stanli/optable.hpp>

#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/prob/gamma_lccdf.hpp>
#include <stan/math/prim/prob/gamma_lcdf.hpp>
#include <stan/math/prim/prob/poisson_lccdf.hpp>
#include <stan/math/prim/prob/poisson_lcdf.hpp>
#include <stan/math/rev.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr const char* kTest = "test_gamma_inc_ulp";

bool close_rel_or_abs(double got, double want, double rtol, double atol = 0.0) {
  if (both_nan(got, want)) return true;
  if (same_bits(got, want)) return true;
  if (!std::isfinite(got) || !std::isfinite(want)) return false;
  const double diff = std::fabs(got - want);
  return diff <= atol + rtol * std::max(std::fabs(got), std::fabs(want));
}

// 50-digit mpmath references for (a, x, P, Q, dP/da, dlogQ/da) covering
// small/medium/large a, x < a+1 vs x >= a+1, and deep-tail points where
// Stan Math's fixed-term asymptotic grad_reg_inc_gamma or Boost differ from
// exact values.
struct MpCase {
  double a, x, p, q, dp_da, dlogq_da;
};

constexpr MpCase kMpCases[] = {
    {0.2, 4.0, 0.99887368143012567, 0.0011263185698743394,
     -0.0077253356745489365, 6.8589259568106336},
    {0.2, 6.0, 0.99988477248086216, 0.00011522751913785792,
     -0.00083121219784906765, 7.2136604525400516},
    {0.2, 9.0, 0.99999571287774136, 4.2871222586420324e-06,
     -3.2499190625756467e-05, 7.5806540296918774},
    {0.2, 15.0, 0.99999999273054907, 7.2694509266542941e-09,
     -5.8570753809932401e-08, 8.0571083567227699},
    {0.5, 6.0, 0.99946799449486079, 0.00053200550513924966,
     -0.0020708697600576253, 3.8925720505760291},
    {0.5, 9.0, 0.99997790950300136, 2.2090496998585441e-05,
     -9.4049524300409004e-05, 4.2574652940778757},
    {0.5, 15.0, 0.99999995679536946, 4.3204630578274975e-08,
     -2.0446879500618893e-07, 4.7325666779107713},
    {0.5, 16.0, 0.99999998458274209, 1.541725790028002e-08,
     -7.3903840474992558e-08, 4.7935787902756859},
    {1.0, 9.0, 0.99987659019591335, 0.00012340980408667956,
     -0.00035484048092276703, 2.8753021978183932},
    {1.0, 15.0, 0.99999969409767953, 3.0590232050182579e-07,
     -1.024156730797464e-06, 3.3479861451111521},
    {2.0, 4.5, 0.93890051903966731, 0.061099480960332686, -0.079248842127479915,
     1.2970460776733972},
    {2.3, 0.05, 0.00036629565729584784, 0.99963370434270415,
     -0.0014780655930193671, 0.0014786072004157257},
    {2.3, 15.0, 0.99999035511265888, 9.6448873411168807e-06,
     -2.0983581481227449e-05, 2.1756170641592525},
    {4.5, 0.05, 2.5630325396624375e-08, 0.99999997436967458,
     -1.1811701595510306e-07, 1.1811701898248069e-07},
    {4.5, 0.3, 6.6381071564799429e-05, 0.99993361892843524,
     -0.00018754598169892068, 0.00018755843202861974},
    {4.5, 35.0, 0.99999999998477307, 1.5226933624788033e-11,
     -3.3454883674225747e-11, 2.1970860646403758},
    {7.9, 0.3, 1.74180126507575e-09, 0.99999999825819874,
     -5.8118211466446629e-09, 5.8118211567677009e-09},
    {7.9, 1.0, 1.2705401436713684e-05, 0.99998729459856328,
     -2.7221486034531712e-05, 2.7221831898833832e-05},
    {7.9, 35.0, 0.99999999147969887, 8.5203011457463217e-09,
     -1.3521799809801302e-08, 1.5870096113389054},
    {8.0, 0.3, 1.2469051960694283e-09, 0.99999999875309475,
     -4.1751464261786696e-09, 4.1751464313846813e-09},
    {8.0, 1.0, 1.0249196674641694e-05, 0.99998975080332531,
     -2.2077008546602535e-05, 2.2077234820524244e-05},
    {8.0, 35.0, 0.99999999002096551, 9.9790344476045873e-09,
     -1.5704140301971651e-08, 1.5737134072867487},
    {12.0, 1.0, 8.3161074268823336e-10, 0.99999999916838922,
     -2.1058808074360005e-09, 2.1058808091872738e-09},
    {12.0, 2.0, 1.3646151596151952e-06, 0.99999863538484035,
     -2.5194667270606292e-06, 2.5194701651678106e-06},
    {12.0, 35.0, 0.99999781350316508, 2.1864968349213223e-06,
     -2.5178380983916356e-06, 1.1515397864649717},
    {30.0, 9.0, 2.7654184231101739e-08, 0.99999997234581572,
     -3.4102128295876521e-08, 3.4102129238943086e-08},
    {30.0, 15.0, 0.00041844966832768697, 0.99958155033167229,
     -0.00030823992647088718, 0.00030836896336132826},
    {105.0, 115.0, 0.83616574012855249, 0.16383425987144751,
     -0.023779791313097084, 0.14514541300309161},
};

struct MpTailCase {
  double a, x, p, q;
};

constexpr MpTailCase kMpTailCases[] = {
    {250.0, 104.0, 6.5107289956384331e-34, 1.0},
    {200.0, 106.5, 4.4238573565763917e-16, 0.99999999999999956},
    {0.5, 300.0, 1.0, 1.6741679846917879e-132},
    {500.0, 105.0, 1.0218855679333106e-169, 1.0},
    {8.0, 12.0, 0.91049550315982419, 0.089504496840175835},
};

void check_mpmath_refs() {
  uint64_t worst_p = 0;
  uint64_t worst_q = 0;
  uint64_t worst_dp = 0;
  uint64_t worst_dlq = 0;
  for (const auto& c : kMpCases) {
    double p = 0.0, q = 0.0, dp = 0.0, pref = 0.0;
    double lq = 0.0, dlq = 0.0, qinv = 0.0;
    expect_true("try_gamma_p covered mp case",
                stanli::gamma_inc::try_gamma_p(c.a, c.x, p));
    expect_true("try_gamma_q covered mp case",
                stanli::gamma_inc::try_gamma_q(c.a, c.x, q));
    expect_true("try_gamma_p_with_grad_a covered mp case",
                stanli::gamma_inc::try_gamma_p_with_grad_a(c.a, c.x, true, p,
                                                           dp, pref));
    expect_true("try_log_gamma_q_with_grad covered mp case",
                stanli::gamma_inc::try_log_gamma_q_with_grad(c.a, c.x, true, lq,
                                                             dlq, qinv));
    worst_p = std::max(worst_p, ulp_distance(p, c.p));
    worst_q = std::max(worst_q, ulp_distance(q, c.q));
    worst_dp = std::max(worst_dp, ulp_distance(dp, c.dp_da));
    worst_dlq = std::max(worst_dlq, ulp_distance(dlq, c.dlogq_da));
    expect_true("mp P within 1e-13 rel",
                close_rel_or_abs(p, c.p, 1e-13, 1e-30));
    expect_true("mp Q within 1e-13 rel",
                close_rel_or_abs(q, c.q, 1e-13, 1e-30));
    expect_true("mp dP/da within 1e-12 rel",
                close_rel_or_abs(dp, c.dp_da, 1e-12, 1e-30));
    expect_true("mp dlogQ/da within 1e-12 rel",
                close_rel_or_abs(dlq, c.dlogq_da, 1e-12, 1e-30));
  }
  for (const auto& c : kMpTailCases) {
    double p = 0.0, q = 0.0;
    expect_true("try_gamma_p covered mp tail",
                stanli::gamma_inc::try_gamma_p(c.a, c.x, p));
    expect_true("try_gamma_q covered mp tail",
                stanli::gamma_inc::try_gamma_q(c.a, c.x, q));
    worst_p = std::max(worst_p, ulp_distance(p, c.p));
    worst_q = std::max(worst_q, ulp_distance(q, c.q));
    expect_true("mp tail P <= 12 ULP", ulp_distance(p, c.p) <= 12);
    expect_true("mp tail Q <= 12 ULP", ulp_distance(q, c.q) <= 12);
  }
  print_ulp_measure(kTest, "mp_gamma_p", static_cast<double>(worst_p), 20);
  print_ulp_measure(kTest, "mp_gamma_q", static_cast<double>(worst_q), 20);
  print_ulp_measure(kTest, "mp_dp_da", static_cast<double>(worst_dp), 64);
  print_ulp_measure(kTest, "mp_dlogq_da", static_cast<double>(worst_dlq), 64);
}

void check_gamma_p_q_grid() {
  const double as[] = {1e-5, 0.01,  0.1,   0.5,   1.0,   1.5,
                       2.5,  5.0,   7.9,   8.0,   8.1,   15.0,
                       50.0, 105.0, 200.0, 250.0, 500.0, 1000.0};
  const double xs[] = {0.0,   1e-8,  0.01,  0.1,   0.5,   1.0,  2.0,  5.0,
                       7.5,   8.0,   9.5,   12.0,  20.0,  50.0, 80.0, 104.0,
                       105.0, 106.5, 120.0, 200.0, 300.0, 600.0};
  int checked_p = 0;
  int checked_q = 0;
  double max_rel_p = 0.0;
  double max_rel_q = 0.0;
  for (double a : as) {
    for (double x : xs) {
      double p = 0.0;
      if (stanli::gamma_inc::try_gamma_p(a, x, p)) {
        const double want = stan::math::gamma_p(a, x);
        ++checked_p;
        if (want > 1e-300) {
          const double rel = std::fabs(p - want) / want;
          max_rel_p = std::max(max_rel_p, rel);
          expect_true("try_gamma_p vs Boost rel <= 1e-12", rel <= 1e-12);
        }
      }
      double q = 0.0;
      if (stanli::gamma_inc::try_gamma_q(a, x, q)) {
        const double want = stan::math::gamma_q(a, x);
        ++checked_q;
        if (want > 1e-300) {
          const double rel = std::fabs(q - want) / want;
          max_rel_q = std::max(max_rel_q, rel);
          expect_true("try_gamma_q vs Boost rel <= 1e-12", rel <= 1e-12);
        }
      }
    }
  }
  std::printf("gamma_p grid: checked=%d max_rel_vs_boost=%.3e\n", checked_p,
              max_rel_p);
  std::printf("gamma_q grid: checked=%d max_rel_vs_boost=%.3e\n", checked_q,
              max_rel_q);
  expect_true("gamma_p grid covered >= 200 points", checked_p >= 200);
  expect_true("gamma_q grid covered >= 200 points", checked_q >= 200);
}

void check_poisson_terms() {
  const int ns[] = {0, 1, 2, 5, 10, 32, 64, 104, 105, 200};
  const double lams[] = {1e-12, 1e-6, 0.01,  0.2,   1.0,   2.0,   8.0,  30.0,
                         80.0,  95.0, 104.0, 105.0, 106.5, 130.0, 250.0};
  int checked_lcdf = 0;
  int checked_lccdf = 0;
  for (int n : ns) {
    for (double lam : lams) {
      {
        double lp = 0.0, dl = 0.0;
        if (stanli::gamma_inc::try_poisson_lcdf_term(n, lam, true, lp, dl)) {
          stan::math::nested_rev_autodiff nested;
          stan::math::var lv = lam;
          stan::math::var ref = stan::math::poisson_lcdf(n, lv);
          ref.grad();
          if (std::isfinite(ref.val()) && std::isfinite(lv.adj())) {
            ++checked_lcdf;
            expect_true("poisson_lcdf_term lp",
                        close_rel_or_abs(lp, ref.val(), 1e-12, 1e-14));
            expect_true("poisson_lcdf_term dl",
                        close_rel_or_abs(dl, lv.adj(), 1e-11, 1e-30));
          }
        }
      }
      {
        double lp = 0.0, dl = 0.0;
        if (stanli::gamma_inc::try_poisson_lccdf_term(n, lam, true, lp, dl)) {
          stan::math::nested_rev_autodiff nested;
          stan::math::var lv = lam;
          stan::math::var ref = stan::math::poisson_lccdf(n, lv);
          ref.grad();
          if (std::isfinite(ref.val()) && std::isfinite(lv.adj())) {
            ++checked_lccdf;
            expect_true("poisson_lccdf_term lp",
                        close_rel_or_abs(lp, ref.val(), 1e-12, 1e-14));
            expect_true("poisson_lccdf_term dl",
                        close_rel_or_abs(dl, lv.adj(), 1e-11, 1e-30));
          }
        }
      }
    }
  }
  std::printf("poisson_lcdf checked=%d poisson_lccdf checked=%d\n",
              checked_lcdf, checked_lccdf);
  expect_true("poisson_lcdf covered >= 100", checked_lcdf >= 100);
  expect_true("poisson_lccdf covered >= 100", checked_lccdf >= 100);
}

void check_domain_and_specials() {
  double out = 0.0, d = 0.0, p = 0.0;
  for (double bad : {kNaN, kInf, -kInf, -1.0, 0.0}) {
    expect_true("try_gamma_p rejects bad a",
                !stanli::gamma_inc::try_gamma_p(bad, 1.0, out));
    expect_true("try_gamma_q rejects bad a",
                !stanli::gamma_inc::try_gamma_q(bad, 1.0, out));
    expect_true(
        "try_gamma_p_with_grad_a rejects bad a",
        !stanli::gamma_inc::try_gamma_p_with_grad_a(bad, 1.0, true, out, d, p));
    expect_true("try_log_gamma_q_with_grad rejects bad a",
                !stanli::gamma_inc::try_log_gamma_q_with_grad(bad, 1.0, true,
                                                              out, d, p));
  }
  for (double bad_x : {kNaN, kInf, -kInf, -1.0}) {
    expect_true("try_gamma_p rejects bad x",
                !stanli::gamma_inc::try_gamma_p(2.0, bad_x, out));
    expect_true("try_gamma_q rejects bad x",
                !stanli::gamma_inc::try_gamma_q(2.0, bad_x, out));
    expect_true(
        "try_poisson_lcdf rejects bad lam",
        !stanli::gamma_inc::try_poisson_lcdf_term(5, bad_x, true, out, d));
    expect_true(
        "try_poisson_lccdf rejects bad lam",
        !stanli::gamma_inc::try_poisson_lccdf_term(5, bad_x, true, out, d));
  }
  expect_true("try_gamma_p(2, 0) == 0",
              stanli::gamma_inc::try_gamma_p(2.0, 0.0, out) && out == 0.0);
  expect_true("try_gamma_q(2, 0) == 1",
              stanli::gamma_inc::try_gamma_q(2.0, 0.0, out) && out == 1.0);
  expect_true("try_poisson_lcdf(-1, 1) returns false",
              !stanli::gamma_inc::try_poisson_lcdf_term(-1, 1.0, true, out, d));
  expect_true("try_poisson_lcdf(0, 0) returns false",
              !stanli::gamma_inc::try_poisson_lcdf_term(0, 0.0, true, out, d));
  expect_true("try_poisson_lcdf(0, 2.5) exact",
              stanli::gamma_inc::try_poisson_lcdf_term(0, 2.5, true, out, d) &&
                  out == -2.5 && d == -1.0);
  expect_true("try_poisson_lcdf(0, denorm_min) falls back",
              !stanli::gamma_inc::try_poisson_lcdf_term(
                  0, std::numeric_limits<double>::denorm_min(), true, out, d));

  // Verify OP_POISSON_LCDF preserves baseline 0.0 / Inf*0==NaN and dlam parity
  // for tiny tails where Boost rounds gamma_q(n+1, lam) to 1.0.
  {
    struct PoisTailCase {
      int n;
      double lam;
      bool expect_fallback;
    };
    const PoisTailCase tail_cases[] = {
        {0, std::numeric_limits<double>::denorm_min(), true},
        {2, 1e-6, true},
        {16, 0.2, true},
        {20, 0.2, false},
        {104, 5.0, false},
    };
    const stanli::Kernel* kernel = stanli::find_kernel(stanli::OP_POISSON_LCDF);
    for (const auto& tc : tail_cases) {
      if (tc.expect_fallback) {
        expect_true("try_poisson_lcdf tiny tail falls back",
                    !stanli::gamma_inc::try_poisson_lcdf_term(tc.n, tc.lam,
                                                              true, out, d));
      }
      stan::math::nested_rev_autodiff nested;
      stan::math::var lv = tc.lam;
      stan::math::var ref = stan::math::poisson_lcdf(tc.n, lv);
      ref.grad();
      for (double seed : {1.0, kInf}) {
        double lam_in = tc.lam, pv = 0.0, padj = 0.0, scratch[2] = {0.0, 0.0};
        int n_in = tc.n;
        stanli::KernelCtx ctx;
        ctx.variant = stanli::DensityMode::all_active(1).byte();
        ctx.n_in = 1;
        ctx.in[0] = stanli::Desc{&lam_in, 1};
        ctx.in_adj[0] = stanli::Desc{&padj, 1};
        ctx.out = stanli::Desc{&pv, 1};
        ctx.out_adj = seed;
        ctx.scratch = scratch;
        ctx.idata = &n_in;
        ctx.n_idata = 1;
        kernel->forward(ctx);
        kernel->backward(ctx);
        expect_true("OP_POISSON_LCDF tiny tail val == 0",
                    same_bits(pv, ref.val()));
        if (std::isinf(seed)) {
          expect_true("OP_POISSON_LCDF tiny tail Inf*val matches baseline",
                      std::isnan(pv * seed) == std::isnan(ref.val() * seed));
          expect_true("OP_POISSON_LCDF tiny tail adj sign/nan matches",
                      (std::isnan(padj) == std::isnan(lv.adj() * seed)) &&
                          (std::isinf(padj) == std::isinf(lv.adj() * seed)));
        } else {
          expect_true("OP_POISSON_LCDF tiny tail dlam matches",
                      close_rel_or_abs(padj, lv.adj(), 1e-12, 0.0));
        }
      }
    }
  }

  // Verify OP_GAMMA_P / OP_GAMMA_Q preserve Stan Math nonfinite shape
  // gradients (reverted scalar_binary.cpp).
  for (double seed : {0.0, 1.0, kInf}) {
    const stanli::Kernel* kq = stanli::find_kernel(stanli::OP_GAMMA_Q);
    double in0 = 200.0, in1 = 400.0, adj0 = 0.0, adj1 = 0.0, ov = 0.0;
    stanli::KernelCtx ctx;
    ctx.variant = 0x3u;
    ctx.n_in = 2;
    ctx.in[0] = stanli::Desc{&in0, 1};
    ctx.in[1] = stanli::Desc{&in1, 1};
    ctx.in_adj[0] = stanli::Desc{&adj0, 1};
    ctx.in_adj[1] = stanli::Desc{&adj1, 1};
    ctx.out = stanli::Desc{&ov, 1};
    ctx.out_adj = seed;
    kq->forward(ctx);
    kq->backward(ctx);
    expect_true("OP_GAMMA_Q(200, 400) shape grad is NaN", std::isnan(adj0));
  }
  {
    const stanli::Kernel* kp = stanli::find_kernel(stanli::OP_GAMMA_P);
    double in0 = 100.0, in1 = 800.0, adj0 = 0.0, adj1 = 0.0, ov = 0.0;
    stanli::KernelCtx ctx;
    ctx.variant = 0x3u;
    ctx.n_in = 2;
    ctx.in[0] = stanli::Desc{&in0, 1};
    ctx.in[1] = stanli::Desc{&in1, 1};
    ctx.in_adj[0] = stanli::Desc{&adj0, 1};
    ctx.in_adj[1] = stanli::Desc{&adj1, 1};
    ctx.out = stanli::Desc{&ov, 1};
    ctx.out_adj = 1.0;
    kp->forward(ctx);
    kp->backward(ctx);
    expect_true("OP_GAMMA_P(100, 800) shape grad is NaN", std::isnan(adj0));
  }

  for (stanli::Opcode op : {stanli::OP_GAMMA_LCDF, stanli::OP_GAMMA_LCCDF}) {
    bool threw = false;
    try {
      (void)stanli::testutil::run_one_op(op, {{1.0}, {-1.0}, {1.0}},
                                         {true, true, true}, {}, 0x7u);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("gamma cdf kernel throws on negative shape", threw);
  }
  for (stanli::Opcode op : {stanli::OP_GAMMA_P, stanli::OP_GAMMA_Q}) {
    bool threw = false;
    try {
      (void)stanli::testutil::run_one_op(op, {{-1.0}, {1.0}}, {true, true}, {},
                                         0x3u);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("gamma_p/q kernel throws on negative a", threw);
  }
}

void check_cdf_kernels_end_to_end() {
  using namespace stanli;
  struct Case3 {
    double y, a, b;
  };
  const Case3 cases[] = {
      {0.5, 2.0, 1.5},     {3.0, 2.0, 1.5},     {10.0, 4.0, 1.2},
      {100.0, 105.0, 1.0}, {115.0, 105.0, 1.0}, {0.1, 0.5, 2.0},
      {8.0, 0.5, 2.0},     {2.0, 8.0, 1.0},
  };
  for (const auto& c : cases) {
    // gamma_lcdf
    {
      auto got = testutil::run_one_op(OP_GAMMA_LCDF, {{c.y}, {c.a}, {c.b}},
                                      {true, true, true}, {}, 0x7u);
      stan::math::nested_rev_autodiff nested;
      stan::math::var y = c.y, a = c.a, b = c.b;
      stan::math::var ref = stan::math::gamma_lcdf(y, a, b);
      ref.grad();
      expect_true("OP_GAMMA_LCDF val",
                  close_rel_or_abs(got.value, ref.val(), 1e-12, 1e-14));
      expect_true("OP_GAMMA_LCDF dy",
                  close_rel_or_abs(got.grad[0], y.adj(), 1e-11, 1e-14));
      expect_true("OP_GAMMA_LCDF da",
                  close_rel_or_abs(got.grad[1], a.adj(), 1e-7, 1e-11));
      expect_true("OP_GAMMA_LCDF db",
                  close_rel_or_abs(got.grad[2], b.adj(), 1e-11, 1e-14));
    }
    // gamma_lccdf: verify value, dy, db against Stan Math; exact dlogQ/da is
    // checked against 50-digit mpmath in check_mpmath_refs() above (Stan Math's
    // fixed-term grad_reg_inc_gamma is inaccurate at (a=105, x=115)).
    {
      auto got = testutil::run_one_op(OP_GAMMA_LCCDF, {{c.y}, {c.a}, {c.b}},
                                      {true, true, true}, {}, 0x7u);
      stan::math::nested_rev_autodiff nested;
      stan::math::var y = c.y, a = c.a, b = c.b;
      stan::math::var ref = stan::math::gamma_lccdf(y, a, b);
      ref.grad();
      expect_true("OP_GAMMA_LCCDF val",
                  close_rel_or_abs(got.value, ref.val(), 1e-12, 1e-14));
      expect_true("OP_GAMMA_LCCDF dy",
                  close_rel_or_abs(got.grad[0], y.adj(), 1e-11, 1e-14));
      expect_true("OP_GAMMA_LCCDF db",
                  close_rel_or_abs(got.grad[2], b.adj(), 1e-11, 1e-14));
      expect_true("OP_GAMMA_LCCDF da finite", std::isfinite(got.grad[1]));
    }
  }
  // Verify OP_GAMMA_LCCDF da matches Stan Math for active shape in the
  // beta_y > alpha + 1 fallback regime (exact CF dlogQ/da is verified against
  // 50-digit mpmath in check_mpmath_refs() above).
  for (const auto& c : cases) {
    if (c.b * c.y > c.a + 1.0) {
      auto got = testutil::run_one_op(OP_GAMMA_LCCDF, {{c.y}, {c.a}, {c.b}},
                                      {true, true, true}, {}, 0x7u);
      stan::math::nested_rev_autodiff nested;
      stan::math::var y = c.y, a = c.a, b = c.b;
      stan::math::var ref = stan::math::gamma_lccdf(y, a, b);
      ref.grad();
      expect_true("OP_GAMMA_LCCDF da matches Stan Math fallback",
                  close_rel_or_abs(got.grad[1], a.adj(), 1e-12, 1e-14));
    }
  }
}

void check_small_shape_log_tails() {
  using namespace stanli;
  struct SmallCase {
    double y, a, b;
    double lcdf, lcdf_dy, lcdf_da, lcdf_db;
    double lccdf, lccdf_dy, lccdf_da, lccdf_db;
  };
  // 80-digit mpmath references for small-shape gamma CDF/CCDF log tails where
  // subtracting the lower series from 1 loses digits.
  constexpr SmallCase cases[] = {
      {1.0, 1e-6, 1.0, -2.1938418293521734e-7, 3.6787973422396332e-7,
       -0.21938443147491538, 3.6787973422396332e-7, -15.332441493760703,
       -1.6768742803080736, 1000001.0232048582, -1.6768742803080736},
      {1.0, 1e-5, 1.0, -2.1938641979257709e-6, 3.6788237168815532e-6,
       -0.21938890518972951, 3.6788237168815532e-6, -13.029847191984462,
       -1.6768675494779552, 100001.02319118488, -1.6768675494779552},
      {1.0, 1e-4, 1.0, -2.1940878837468324e-5, 3.679087454888629e-5,
       -0.21943364236338134, 3.679087454888629e-5, -10.727170017936402,
       -1.6768002417239061, 10001.023054463194, -1.6768002417239061},
  };
  for (const auto& c : cases) {
    auto got_l = testutil::run_one_op(OP_GAMMA_LCDF, {{c.y}, {c.a}, {c.b}},
                                      {true, true, true}, {}, 0x7u);
    expect_true("small-shape OP_GAMMA_LCDF val",
                close_rel_or_abs(got_l.value, c.lcdf, 1e-12, 0.0));
    expect_true("small-shape OP_GAMMA_LCDF dy",
                close_rel_or_abs(got_l.grad[0], c.lcdf_dy, 1e-12, 0.0));
    expect_true("small-shape OP_GAMMA_LCDF da",
                close_rel_or_abs(got_l.grad[1], c.lcdf_da, 1e-12, 0.0));
    expect_true("small-shape OP_GAMMA_LCDF db",
                close_rel_or_abs(got_l.grad[2], c.lcdf_db, 1e-12, 0.0));

    auto got_u = testutil::run_one_op(OP_GAMMA_LCCDF, {{c.y}, {c.a}, {c.b}},
                                      {true, true, true}, {}, 0x7u);
    expect_true("small-shape OP_GAMMA_LCCDF val",
                close_rel_or_abs(got_u.value, c.lccdf, 1e-12, 0.0));
    expect_true("small-shape OP_GAMMA_LCCDF dy",
                close_rel_or_abs(got_u.grad[0], c.lccdf_dy, 1e-12, 0.0));
    expect_true("small-shape OP_GAMMA_LCCDF da",
                close_rel_or_abs(got_u.grad[1], c.lccdf_da, 1e-11, 0.0));
    expect_true("small-shape OP_GAMMA_LCCDF db",
                close_rel_or_abs(got_u.grad[2], c.lccdf_db, 1e-12, 0.0));
  }
}

void check_extreme_tail_shape_grad_parity() {
  using namespace stanli;
  struct ExtremeCase {
    double y, a, b;
    bool expect_lcdf_da_nan;
  };
  const ExtremeCase cases[] = {
      {800.0, 100.0, 1.0, true},  {750.0, 800.0, 1.0, true},
      {100.0, 200.0, 1.0, false}, {20.0, 0.5, 1.0, false},
      {35.0, 5.0, 1.0, false},
  };
  for (const auto& c : cases) {
    {
      auto got = testutil::run_one_op(OP_GAMMA_LCDF, {{c.y}, {c.a}, {c.b}},
                                      {true, true, true}, {}, 0x7u);
      stan::math::nested_rev_autodiff nested;
      stan::math::var y = c.y, a = c.a, b = c.b;
      stan::math::var ref = stan::math::gamma_lcdf(y, a, b);
      ref.grad();
      expect_true("extreme OP_GAMMA_LCDF da NaN parity",
                  std::isnan(got.grad[1]) == std::isnan(a.adj()));
      expect_true("extreme OP_GAMMA_LCDF da expected NaN",
                  std::isnan(got.grad[1]) == c.expect_lcdf_da_nan);
      expect_true("extreme OP_GAMMA_LCDF da Inf parity",
                  std::isinf(got.grad[1]) == std::isinf(a.adj()));
      if (std::isfinite(ref.val())) {
        expect_true("extreme OP_GAMMA_LCDF val parity",
                    close_rel_or_abs(got.value, ref.val(), 1e-12, 1e-14));
      }
      if (std::isfinite(a.adj())) {
        expect_true("extreme OP_GAMMA_LCDF da finite parity",
                    close_rel_or_abs(got.grad[1], a.adj(), 1e-11, 1e-14));
      }
    }
    {
      auto got = testutil::run_one_op(OP_GAMMA_LCCDF, {{c.y}, {c.a}, {c.b}},
                                      {true, true, true}, {}, 0x7u);
      stan::math::nested_rev_autodiff nested;
      stan::math::var y = c.y, a = c.a, b = c.b;
      stan::math::var ref = stan::math::gamma_lccdf(y, a, b);
      ref.grad();
      expect_true("extreme OP_GAMMA_LCCDF da NaN parity",
                  std::isnan(got.grad[1]) == std::isnan(a.adj()));
      expect_true("extreme OP_GAMMA_LCCDF da Inf parity",
                  std::isinf(got.grad[1]) == std::isinf(a.adj()));
      if (std::isfinite(ref.val())) {
        expect_true("extreme OP_GAMMA_LCCDF val parity",
                    close_rel_or_abs(got.value, ref.val(), 1e-12, 1e-14));
      }
      if (std::isfinite(a.adj())) {
        expect_true("extreme OP_GAMMA_LCCDF da finite parity",
                    close_rel_or_abs(got.grad[1], a.adj(), 1e-11, 1e-14));
      }
    }
  }
}

void check_mid_tail_lower_series_accuracy() {
  // For x < a + 1 with 0.5 < P <= 0.9, staying on the strictly-positive lower
  // series avoids the alternating upper CF's precision loss (25-340 ULP) and
  // extra iterations. Kahan accumulation keeps moderate-to-large a <= 4 ULP.
  struct MidCase {
    double a, x, log_p, log_q;
    bool expect_fast;
  };
  const MidCase cases[] = {
      {1.95625, 1.7323242187499999, -0.6342950373861339125547,
       -0.7556806831971375507613, true},
      {0.5, 0.25, -0.6529656256763311606496, -0.7350111298370844030259, true},
      {10.0, 10.5, -0.5060580058572875095124, -0.9234850506591201996413, true},
      {50.0, 50.5, -0.6036579519883580167721, -0.7914389095598720621143, true},
      {229.0, 229.5, -0.6501878866069597871753, -0.7380351394324061024003,
       true},
      {1000.0, 1000.5, -0.6723436603572084283797, -0.7143926986057813688063,
       false},
  };
  for (const MidCase& c : cases) {
    const double lp_ulp = std::fabs(std::nextafter(c.log_p, 0.0) - c.log_p);
    const double lq_ulp = std::fabs(std::nextafter(c.log_q, 0.0) - c.log_q);
    if (c.expect_fast) {
      double p = 0.0, dp = 0.0, pref = 0.0, log_p = 0.0;
      expect_true("mid-tail try_gamma_p_with_grad_a ok",
                  stanli::gamma_inc::try_gamma_p_with_grad_a(c.a, c.x, true, p,
                                                             dp, pref, &log_p));
      expect_true("mid-tail log_p <= 4 ULP",
                  std::fabs(log_p - c.log_p) <= 4.0 * lp_ulp);
      double log_q = 0.0, dlog_q = 0.0, qip = 0.0;
      expect_true("mid-tail try_log_gamma_q_with_grad ok",
                  stanli::gamma_inc::try_log_gamma_q_with_grad(
                      c.a, c.x, true, log_q, dlog_q, qip));
      expect_true("mid-tail log_q <= 4 ULP",
                  std::fabs(log_q - c.log_q) <= 4.0 * lq_ulp);
    }
    const double op_bound = c.expect_fast ? 4.0 : 10.0;
    auto got_p = stanli::testutil::run_one_op(stanli::OP_GAMMA_LCDF,
                                              {{c.x}, {c.a}, {1.0}},
                                              {true, true, true}, {}, 0x7u);
    expect_true("mid-tail OP_GAMMA_LCDF within bound",
                std::fabs(got_p.value - c.log_p) <= op_bound * lp_ulp);
    auto got_q = stanli::testutil::run_one_op(stanli::OP_GAMMA_LCCDF,
                                              {{c.x}, {c.a}, {1.0}},
                                              {true, true, true}, {}, 0x7u);
    expect_true("mid-tail OP_GAMMA_LCCDF within bound",
                std::fabs(got_q.value - c.log_q) <= op_bound * lq_ulp);
  }
}

}  // namespace

int main() {
  check_mpmath_refs();
  check_gamma_p_q_grid();
  check_poisson_terms();
  check_domain_and_specials();
  check_cdf_kernels_end_to_end();
  check_small_shape_log_tails();
  check_extreme_tail_shape_grad_parity();
  check_mid_tail_lower_series_accuracy();
  if (failures == 0) {
    std::printf("test_gamma_inc_ulp: OK\n");
    return 0;
  }
  std::printf("test_gamma_inc_ulp: %d failure(s)\n", failures);
  return 1;
}
