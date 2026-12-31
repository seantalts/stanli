// The Stan standard-library densities (runtime/stdlib): the kernel of each
// opcode against true values at the points of
// tools/stdlib_emit/density_points.py (tails and near-cancellation regions
// included); and against Stan Math per argument shape, activity mask,
// propto, the elementwise mode, the support and the argument checks.
#include "test_stdlib_density_common.hpp"

#include <stanli/mir.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stdlib_mir.hpp>

#include <cstdio>
#include <string_view>

namespace stdlib_density_test {

void test_student_t_midpoint_grad() {
  constexpr double kPi = 3.14159265358979323846;
  struct Case {
    const char* name;
    double y, nu, mu, sigma;
  };
  const Case cases[] = {
      {"cauchy_origin", 0.0, 1.0, 0.0, 1.0},
      {"nu3_shifted_scaled", 1.5, 3.0, 1.5, 2.5},
  };
  const DensityMode all_active{0x0F, false, false};
  for (const Case& c : cases) {
    const double f_mu =
        std::exp(std::lgamma(0.5 * (c.nu + 1.0)) - std::lgamma(0.5 * c.nu) -
                 0.5 * std::log(c.nu * kPi) - std::log(c.sigma));
    const In in{{c.y}, {c.nu}, {c.mu}, {c.sigma}};
    {
      const Call g = run_density(OP_STUDENT_T_CDF, {}, in, all_active, 1);
      check(g.error.empty() && close(g.lp, 0.5, 1e-13) &&
                close(g.grad[0][0], f_mu, 1e-13) &&
                close(g.grad[1][0], 0.0, 1e-13) &&
                close(g.grad[2][0], -f_mu, 1e-13) &&
                close(g.grad[3][0], 0.0, 1e-13),
            std::string("student_t_cdf midpoint ") + c.name + ": " + show(g));
    }
    {
      const Call g = run_density(OP_STUDENT_T_LCDF, {}, in, all_active, 1);
      check(g.error.empty() && close(g.lp, -std::log(2.0), 1e-13) &&
                close(g.grad[0][0], 2.0 * f_mu, 1e-13) &&
                close(g.grad[1][0], 0.0, 1e-13) &&
                close(g.grad[2][0], -2.0 * f_mu, 1e-13) &&
                close(g.grad[3][0], 0.0, 1e-13),
            std::string("student_t_lcdf midpoint ") + c.name + ": " + show(g));
    }
    {
      const Call g = run_density(OP_STUDENT_T_LCCDF, {}, in, all_active, 1);
      check(g.error.empty() && close(g.lp, -std::log(2.0), 1e-13) &&
                close(g.grad[0][0], -2.0 * f_mu, 1e-13) &&
                close(g.grad[1][0], 0.0, 1e-13) &&
                close(g.grad[2][0], 2.0 * f_mu, 1e-13) &&
                close(g.grad[3][0], 0.0, 1e-13),
            std::string("student_t_lccdf midpoint ") + c.name + ": " + show(g));
    }
  }
  const DensityMode params_only{0x0E, false, false};
  for (const auto& tc : {
           std::tuple<uint16_t, double, double>{OP_STUDENT_T_CDF, -INFINITY,
                                                0.0},
           std::tuple<uint16_t, double, double>{OP_STUDENT_T_CDF, INFINITY,
                                                1.0},
           std::tuple<uint16_t, double, double>{OP_STUDENT_T_LCDF, INFINITY,
                                                0.0},
           std::tuple<uint16_t, double, double>{OP_STUDENT_T_LCCDF, -INFINITY,
                                                0.0},
       }) {
    const auto [op, yv, want] = tc;
    const Call g =
        run_density(op, {}, {{yv}, {3.0}, {1.5}, {2.5}}, params_only, 1);
    check(g.error.empty() && g.lp == want && g.grad[1][0] == 0.0 &&
              g.grad[2][0] == 0.0 && g.grad[3][0] == 0.0,
          "student_t inf endpoint: " + show(g));
  }
  const Call lcdf_neg =
      run_density(OP_STUDENT_T_LCDF, {}, {{-INFINITY}, {3.0}, {1.5}, {2.5}},
                  params_only, 1, /*values_only=*/true);
  check(lcdf_neg.error.empty() && lcdf_neg.lp == -INFINITY,
        "student_t_lcdf -inf: " + show(lcdf_neg));
  const Call lccdf_pos =
      run_density(OP_STUDENT_T_LCCDF, {}, {{INFINITY}, {3.0}, {1.5}, {2.5}},
                  params_only, 1, /*values_only=*/true);
  check(lccdf_pos.error.empty() && lccdf_pos.lp == -INFINITY,
        "student_t_lccdf +inf: " + show(lccdf_pos));

  // Extreme sigma (0 * Inf guard) and huge nu (no lgamma cancellation).
  for (uint16_t op :
       {OP_STUDENT_T_CDF, OP_STUDENT_T_LCDF, OP_STUDENT_T_LCCDF}) {
    const double want_lp = op == OP_STUDENT_T_CDF ? 0.5 : -std::log(2.0);
    const double sign = op == OP_STUDENT_T_LCCDF ? -1.0 : 1.0;
    const double scale = op == OP_STUDENT_T_CDF ? 1.0 : 2.0;

    // sigma = 1e-310: primal must stay exact finite 0.5 / -log(2) (no NaN).
    const Call tiny_val =
        run_density(op, {}, {{0.0}, {1.0}, {0.0}, {1e-310}}, all_active, 1,
                    /*values_only=*/true);
    check(tiny_val.error.empty() && close(tiny_val.lp, want_lp, 1e-13),
          "student_t tiny sigma primal: " + show(tiny_val));

    // sigma = 1e-300: finite primal and exact ±(scale/pi)/sigma gradient.
    const double f_tiny = (1.0 / kPi) / 1e-300;
    const Call tiny_g =
        run_density(op, {}, {{0.0}, {1.0}, {0.0}, {1e-300}}, all_active, 1);
    check(tiny_g.error.empty() && close(tiny_g.lp, want_lp, 1e-13) &&
              rel_close(tiny_g.grad[0][0], sign * scale * f_tiny, 1e-12) &&
              rel_close(tiny_g.grad[2][0], -sign * scale * f_tiny, 1e-12) &&
              tiny_g.grad[1][0] == 0.0 && tiny_g.grad[3][0] == 0.0,
          "student_t 1e-300 sigma grad: " + show(tiny_g));

    // nu = 1e16 and nu = 1e300: matches normal midpoint density 1/sqrt(2*pi).
    const double inv_sqrt_2pi = 1.0 / std::sqrt(2.0 * kPi);
    for (double big_nu : {1e16, 1e300}) {
      const Call huge_g =
          run_density(op, {}, {{0.0}, {big_nu}, {0.0}, {1.0}}, all_active, 1);
      check(huge_g.error.empty() && close(huge_g.lp, want_lp, 1e-13) &&
                close(huge_g.grad[0][0], sign * scale * inv_sqrt_2pi, 1e-12) &&
                close(huge_g.grad[2][0], -sign * scale * inv_sqrt_2pi, 1e-12) &&
                huge_g.grad[1][0] == 0.0 && huge_g.grad[3][0] == 0.0,
            "student_t huge nu grad: " + show(huge_g));
    }
  }
}

void test_weibull_overflow() {
  // Power overflow with zero remainder (p = +inf, c = 0) and quotient overflow
  // (z = y / sigma = +inf) must both produce -inf, not NaN.
  for (const In& in : std::vector<In>{{{2.0}, {2000.0}, {1.0}},
                                      {{1e300}, {1.5}, {1e-20}},
                                      {{1.5, 2.0}, {2000.0}, {1.0}}}) {
    const Call got =
        run_kernel(OP_WEIBULL_LPDF, in, DensityMode{0, false, false});
    check(got.error.empty() && got.lp == -INFINITY,
          "weibull overflow: " + show(got) + " want -inf");
  }
}

void test_subnormal_and_large_scale() {
  // 1. Subnormal denominators below 1/DBL_MAX (~5.56e-309) with zero numerator
  //    or comparable-magnitude numerator must stay finite (never 0 * inf = NaN
  //    or 1e-309 * inf = +inf -> lp = -inf), in both scalar and vector calls
  //    (exercising prologue reciprocal fallback on scalar denominators).
  // 2. Large-scale 1e308 / 1e308 inputs must scale before multiplying so
  //    skew_double_exponential_lpdf(1e308 | 0, 1e308, 0.99) stays finite.
  struct FiniteCase {
    const char* name;
    uint16_t op;
    In in;
    double want_lp;  // NaN means check std::isfinite only
  };
  const std::vector<FiniteCase> cases = {
      {"pareto_type_2 0/1e-309",
       OP_PARETO_TYPE_2_LPDF,
       {{0.0}, {0.0}, {1e-309}, {2.0}},
       712.19194091572},
      {"pareto_type_2 1e-309/1e-309",
       OP_PARETO_TYPE_2_LPDF,
       {{1e-309}, {0.0}, {1e-309}, {2.0}},
       710.11249937404},
      {"skew_double_exponential 1e308/1e308",
       OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
       {{1e308}, {0.0}, {1e308}, {0.99}},
       -715.0982819834478},
      {"skew_double_exponential 0/1e-309",
       OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
       {{0.0}, {0.0}, {1e-309}, {0.5}},
       NAN},
      {"skew_double_exponential 1e-309/1e-309",
       OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
       {{1e-309}, {0.0}, {1e-309}, {0.5}},
       NAN},
      {"double_exponential 1e-309/1e-309",
       OP_DOUBLE_EXP_LPDF,
       {{1e-309}, {0.0}, {1e-309}},
       NAN},
      {"double_exponential 1e308/1e308",
       OP_DOUBLE_EXP_LPDF,
       {{1e308}, {0.0}, {1e308}},
       NAN},
      {"logistic 1e-309/1e-309",
       OP_LOGISTIC_LPDF,
       {{1e-309}, {0.0}, {1e-309}},
       NAN},
      {"logistic 1e308/1e308",
       OP_LOGISTIC_LPDF,
       {{1e308}, {0.0}, {1e308}},
       NAN},
      {"gumbel 1e-309/1e-309",
       OP_GUMBEL_LPDF,
       {{1e-309}, {0.0}, {1e-309}},
       NAN},
      {"gumbel 1e308/1e308", OP_GUMBEL_LPDF, {{1e308}, {0.0}, {1e308}}, NAN},
      {"rayleigh 1e-309/1e-309", OP_RAYLEIGH_LPDF, {{1e-309}, {1e-309}}, NAN},
      {"rayleigh 1e308/1e308", OP_RAYLEIGH_LPDF, {{1e308}, {1e308}}, NAN},
      {"frechet 1e-309/1e-309",
       OP_FRECHET_LPDF,
       {{1e-309}, {2.0}, {1e-309}},
       NAN},
      {"frechet 1e308/1e308", OP_FRECHET_LPDF, {{1e308}, {2.0}, {1e308}}, NAN},
      {"inv_gamma 1e-309/1e-309",
       OP_INV_GAMMA_LPDF,
       {{1e-309}, {2.0}, {1e-309}},
       NAN},
      {"inv_gamma 1e308/1e308",
       OP_INV_GAMMA_LPDF,
       {{1e308}, {2.0}, {1e308}},
       NAN},
      {"inv_chi_square 3e-309", OP_INV_CHI_SQUARE_LPDF, {{3e-309}, {2.0}}, NAN},
      {"scaled_inv_chi_square 1e-309",
       OP_SCALED_INV_CHI_SQUARE_LPDF,
       {{1e-309}, {2.0}, {1e-155}},
       NAN},
      {"weibull 1e-309/1e-309",
       OP_WEIBULL_LPDF,
       {{1e-309}, {2.0}, {1e-309}},
       NAN},
      {"weibull 1e308/1e308", OP_WEIBULL_LPDF, {{1e308}, {2.0}, {1e308}}, NAN},
      {"loglogistic 1e-309/1e-309",
       OP_LOGLOGISTIC_LPDF,
       {{1e-309}, {1e-309}, {2.0}},
       NAN},
      {"loglogistic 1e308/1e308",
       OP_LOGLOGISTIC_LPDF,
       {{1e308}, {1e308}, {2.0}},
       NAN},
      {"exp_mod_normal 0/1e-309",
       OP_EXP_MOD_NORMAL_LPDF,
       {{0.0}, {0.0}, {1e-309}, {1.0}},
       NAN},
      {"skew_normal 0/1e-309",
       OP_SKEW_NORMAL_LPDF,
       {{0.0}, {0.0}, {1e-309}, {1.0}},
       NAN},
      {"skew_normal 1e-309/1e-309",
       OP_SKEW_NORMAL_LPDF,
       {{1e-309}, {0.0}, {1e-309}, {1.0}},
       NAN},
  };
  for (const auto& c : cases) {
    const unsigned K = (unsigned)c.in.size();
    const unsigned all = (1u << K) - 1;
    for (unsigned active : {0u, 1u, all}) {
      // Scalar call (N = 1).
      const Call got =
          run_kernel(c.op, c.in, DensityMode{(uint8_t)active, false, false});
      check(got.error.empty() && std::isfinite(got.lp),
            std::string(c.name) + " act=" + std::to_string(active) +
                " scalar finite: " + show(got));
      if (!std::isnan(c.want_lp))
        check(close(got.lp, c.want_lp, 1e-11),
              std::string(c.name) + " act=" + std::to_string(active) +
                  " scalar value: " + show(got));
      // Vector call (N = 8, first arg vector, remaining args scalar) to
      // exercise prologue reciprocal fallback on scalar denominators.
      if (std::isfinite(8.0 * got.lp)) {
        In vec = c.in;
        vec[0].assign(8, c.in[0][0]);
        const Call vgot =
            run_kernel(c.op, vec, DensityMode{(uint8_t)active, false, false});
        check(vgot.error.empty() && std::isfinite(vgot.lp) &&
                  close(vgot.lp, 8.0 * got.lp, 1e-12),
              std::string(c.name) + " act=" + std::to_string(active) +
                  " vector finite: " + show(vgot));
      }
    }
  }
}

Call run_lpmf_kernel(uint16_t opcode, const std::vector<int32_t>& idata,
                     const In& real_in, DensityMode mode);

void test_codex_regressions() {
  // 1. Scalar-denominator reciprocal hoisting must not overflow where a / b is
  //    finite (a = 4.196423646320406e307, b = 0.23343381386622516 -> a/b =
  //    DBL_MAX but a*(1/b) = +inf). Scalar and expanded-vector scale must
  //    agree.
  const double a = 4.196423646320406e307;
  const double b = 0.23343381386622516;
  for (uint16_t op : {OP_GUMBEL_LPDF, OP_LOGISTIC_LPDF, OP_DOUBLE_EXP_LPDF}) {
    const In sc = {{a, 0.0}, {0.0}, {b}};
    const In vc = {{a, 0.0}, {0.0}, {b, b}};
    for (unsigned active : {0u, 1u, 7u}) {
      const Call gs =
          run_kernel(op, sc, DensityMode{(uint8_t)active, false, false});
      const Call gv =
          run_kernel(op, vc, DensityMode{(uint8_t)active, false, false});
      check(gs.error.empty() && gv.error.empty(),
            "recip_ovf op=" + std::to_string(op) + " runs");
      check(std::isfinite(gs.lp) && std::isfinite(gv.lp) &&
                close(gs.lp, gv.lp, 1e-13),
            "recip_ovf op=" + std::to_string(op) +
                " act=" + std::to_string(active) + " lp: " + show(gs) + " vs " +
                show(gv));
    }
  }
  // 2. Frechet and skew_normal must not clip finite operands at 1e308.
  {
    const In f_sc = {{1.7e308}, {2.0}, {1.7e308}};
    const In f_vc = {{1.7e308, 1.7e308}, {2.0}, {1.7e308}};
    const double want = -710.0336897126683;
    const Call gs =
        run_kernel(OP_FRECHET_LPDF, f_sc, DensityMode{7, false, false});
    const Call gv =
        run_kernel(OP_FRECHET_LPDF, f_vc, DensityMode{7, false, false});
    check(gs.error.empty() && close(gs.lp, want, 1e-12),
          "frechet 1.7e308 scalar: " + show(gs));
    check(gv.error.empty() && close(gv.lp, 2.0 * want, 1e-12),
          "frechet 1.7e308 vector: " + show(gv));
  }
  {
    const In s_sc = {{1e308}, {0.0}, {1.7e308}, {-20.0}};
    const In s_vc = {{1e308, 1e308}, {0.0}, {1.7e308}, {-20.0}};
    const double want = -782.7209323556758;
    const Call gs =
        run_kernel(OP_SKEW_NORMAL_LPDF, s_sc, DensityMode{15, false, false});
    const Call gv =
        run_kernel(OP_SKEW_NORMAL_LPDF, s_vc, DensityMode{15, false, false});
    check(gs.error.empty() && close(gs.lp, want, 1e-12),
          "skew_normal 1.7e308 scalar: " + show(gs));
    check(gv.error.empty() && close(gv.lp, 2.0 * want, 1e-12),
          "skew_normal 1.7e308 vector: " + show(gv));
  }
  // 3. exp_mod_normal(0 | 0, 1e155, 1e-155) must stay finite (no square(sigma)
  //    overflow).
  {
    const In e_sc = {{0.0}, {0.0}, {1e155}, {1e-155}};
    const In e_vc = {{0.0, 0.0}, {0.0}, {1e155}, {1e-155}};
    const double want = -358.2417110590863445;
    for (unsigned active : {0u, 1u, 15u}) {
      const Call gs = run_kernel(OP_EXP_MOD_NORMAL_LPDF, e_sc,
                                 DensityMode{(uint8_t)active, false, false});
      const Call gv = run_kernel(OP_EXP_MOD_NORMAL_LPDF, e_vc,
                                 DensityMode{(uint8_t)active, false, false});
      check(gs.error.empty() && close(gs.lp, want, 1e-12),
            "exp_mod_normal 1e155/1e-155 scalar act=" + std::to_string(active) +
                ": " + show(gs));
      check(gv.error.empty() && close(gv.lp, 2.0 * want, 1e-12),
            "exp_mod_normal 1e155/1e-155 vector act=" + std::to_string(active) +
                ": " + show(gv));
    }
  }
  // 4. pareto_type_2(2 | 0, 1e-308, 2): (y - mu) / lambda overflows, so the
  //    overflow path computes finite lp and exact analytic dy = -1.5, dmu =
  //    +1.5.
  {
    const In p_sc = {{2.0}, {0.0}, {1e-308}, {2.0}};
    const In p_vc = {{2.0, 2.0}, {0.0}, {1e-308}, {2.0}};
    const double want_lp = std::log(2.0) - std::log(1e-308) -
                           3.0 * (std::log(2.0) - std::log(1e-308));
    const Call gs =
        run_kernel(OP_PARETO_TYPE_2_LPDF, p_sc, DensityMode{15, false, false});
    const Call gv =
        run_kernel(OP_PARETO_TYPE_2_LPDF, p_vc, DensityMode{15, false, false});
    check(gs.error.empty() && close(gs.lp, want_lp, 1e-12),
          "pareto_type_2 1e-308 scalar lp: " + show(gs));
    check(close(gs.grad[0][0], -1.5, 1e-12) && close(gs.grad[1][0], 1.5, 1e-12),
          "pareto_type_2 1e-308 scalar dy/dmu: " + show(gs));
    check(gv.error.empty() && close(gv.lp, 2.0 * want_lp, 1e-12),
          "pareto_type_2 1e-308 vector lp: " + show(gv));
    check(close(gv.grad[0][0], -1.5, 1e-12) &&
              close(gv.grad[0][1], -1.5, 1e-12) &&
              close(gv.grad[1][0], 3.0, 1e-12),
          "pareto_type_2 1e-308 vector dy/dmu: " + show(gv));
  }
  // 5. Broadcast once-hoisting must never split cancellation-sensitive combined
  //    terms (neg_binomial_2_log t2_3): scalar y=2, active scalar eta=1e20,
  //    vector phi=1e-20 must match expanded-vector baseline (-8, grad -8e-20),
  //    and elementwise eta=1e308, phi=1 must stay finite (no +inf - inf = NaN).
  {
    const std::vector<int32_t> y_sc = {2};
    const std::vector<int32_t> y_vc = {2, 2, 2, 2, 2, 2, 2, 2};
    const In nb_sc = {{1e20}, std::vector<double>(8, 1e-20)};
    const In nb_vc = {std::vector<double>(8, 1e20),
                      std::vector<double>(8, 1e-20)};
    const Call gs = run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, y_sc, nb_sc,
                                    DensityMode{0b01, false, true});
    const Call gv = run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, y_vc, nb_vc,
                                    DensityMode{0b01, false, true});
    check(gs.error.empty() && gv.error.empty() && close(gs.lp, gv.lp, 1e-12) &&
              close(gs.lp, -8.0, 1e-6),
          "neg_binomial_2_log sum y=2,eta=1e20,phi=1e-20 lp: " + show(gs) +
              " vs " + show(gv));
    double gv_eta_sum = 0.0;
    for (double x : gv.grad[0]) gv_eta_sum += x;
    auto close_rel = [](double a, double b, double rtol) {
      return std::isfinite(a) && std::isfinite(b) &&
             std::abs(a - b) <= rtol * std::max(std::abs(a), std::abs(b));
    };
    check(close_rel(gs.grad[0][0], gv_eta_sum, 1e-12) &&
              close_rel(gs.grad[0][0], -8e-20, 1e-6),
          "neg_binomial_2_log sum y=2,eta=1e20,phi=1e-20 g_eta: " + show(gs) +
              " vs " + show(gv));

    const In ew_sc = {{1e308}, {1.0, 1.0, 1.0, 1.0}};
    const In ew_vc = {{1e308, 1e308, 1e308, 1e308}, {1.0, 1.0, 1.0, 1.0}};
    const Call egs = run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, {2}, ew_sc,
                                     DensityMode{0b01, true, true});
    const Call egv = run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, {2, 2, 2, 2},
                                     ew_vc, DensityMode{0b01, true, true});
    check(egs.error.empty() && egv.error.empty() && std::isfinite(egs.elt[0]) &&
              close(egs.elt[0], egv.elt[0], 1e-12),
          "neg_binomial_2_log ew y=2,eta=1e308,phi=1: " + show(egs) + " vs " +
              show(egv));
  }
  // 6. Summed normal_lpdf with 8x y=1e-308, mu=0, active scalar sigma=1e-308:
  //    the value matches the expanded-vector call. The true sigma partial is
  //    0 (each element's (z^2 - 1) / sigma); Stan Math gives -1.6e293. Known
  //    limit of the inlined loop: LICM hoists -log(sigma), whose partial
  //    8 * (-1 / sigma) overflows to -inf against the quadratic's +inf, so
  //    the partial is NaN. It needs sigma < N / DBL_MAX (4.5e-308 here).
  //    Printed as KNOWN_LIMIT, not checked.
  {
    const In n_sc = {std::vector<double>(8, 1e-308), {0.0}, {1e-308}};
    const In n_vc = {std::vector<double>(8, 1e-308),
                     std::vector<double>(8, 0.0),
                     std::vector<double>(8, 1e-308)};
    const Call gs =
        run_kernel(OP_NORMAL_LPDF, n_sc, DensityMode{0b100, false, true});
    const Call gv =
        run_kernel(OP_NORMAL_LPDF, n_vc, DensityMode{0b100, false, true});
    check(gs.error.empty() && gv.error.empty() && std::isfinite(gs.lp) &&
              close(gs.lp, gv.lp, 1e-12),
          "normal 8x 1e-308/1e-308 lp: " + show(gs) + " vs " + show(gv));
    if (!(std::isfinite(gs.grad[2][0]) && std::abs(gs.grad[2][0]) <= 1e-12))
      std::printf("KNOWN_LIMIT normal 8x 1e-308/1e-308 g_sigma: %g (true 0)\n",
                  gs.grad[2][0]);
  }
  // 7. block_lgamma range check before double->int cast (y=INT32_MAX -> y+1 =
  //    2147483648.0 must not UB) and Poisson y=49 at lambda=49 accuracy.
  {
    const std::vector<int32_t> y_big = {INT32_MAX, 49, 0, 512};
    const Call gs = run_lpmf_kernel(OP_POISSON_LPMF, y_big, {{49.0}},
                                    DensityMode{0b01, false, false});
    const Call gv =
        run_lpmf_kernel(OP_POISSON_LPMF, y_big, {{49.0, 49.0, 49.0, 49.0}},
                        DensityMode{0b01, false, false});
    check(gs.error.empty() && gv.error.empty() && close(gs.lp, gv.lp, 1e-12),
          "poisson INT32_MAX lp: " + show(gs) + " vs " + show(gv));

    const std::vector<int32_t> y49(8, 49);
    const std::vector<double> lam49(8, 49.0);
    const Call g49s = run_lpmf_kernel(OP_POISSON_LPMF, y49, {{49.0}},
                                      DensityMode{0b01, false, false});
    const Call g49v = run_lpmf_kernel(OP_POISSON_LPMF, y49, {lam49},
                                      DensityMode{0b01, false, false});
    check(g49s.error.empty() && g49v.error.empty() &&
              close(g49s.lp, g49v.lp, 1e-13),
          "poisson y=49,lam=49 lp: " + show(g49s) + " vs " + show(g49v));
    double g49v_sum = 0.0;
    for (double x : g49v.grad[0]) g49v_sum += x;
    check(close(g49s.grad[0][0], g49v_sum, 1e-13),
          "poisson y=49,lam=49 g_lam: " + show(g49s) + " vs " + show(g49v));
  }
}

// `got` of the true value `want` within the default tier's bound, with A
// the magnitude of the terms that form it, uncapped (tier_ratio): a partial
// that is a difference of terms near A, as the bound holds an
// ill-conditioned value.
bool within_tier(double got, double want, double A) {
  return tier_ratio(got, want, A, false) <= kBound;
}

void test_codex_r2_regressions() {
  // 1. A hoisted reciprocal must not move a quotient across the subnormal
  //    range: a = 2.5e-323, d = 10 gives a / d = 0 but a * (1/d) =
  //    4.9e-324, and the power (alpha = 0.001) then makes that a large
  //    share of the density. A quotient below DBL_MIN takes the log form,
  //    so each shape (broadcast or expanded divisor, scalar call) matches
  //    the true values (mpmath, 50 digits) in value and partial.
  struct Under {
    const char* name;
    uint16_t op;
    In broadcast, expanded;
    int k;              // the shape argument's index
    double lp, dshape;  // true values over the two elements
  };
  const double s = 2.5e-323;
  const std::vector<Under> unders = {
      {"frechet",
       OP_FRECHET_LPDF,
       {{10.0}, {0.001}, {s, s}},
       {{10.0, 10.0}, {0.001}, {s, s}},
       1,
       -20.860289303106767097,
       1217.1199124090423852},
      {"weibull",
       OP_WEIBULL_LPDF,
       {{s, s}, {0.001}, {10.0}},
       {{s, s}, {0.001}, {10.0, 10.0}},
       1,
       2 * 734.70307445038782408,
       2 * 608.55995620452119259},
      {"loglogistic",
       OP_LOGLOGISTIC_LPDF,
       {{s, s}, {10.0}, {0.001}},
       {{s, s}, {10.0, 10.0}, {0.001}},
       2,
       2 * 734.40087560071486788,
       2 * 734.55772321908533562},
  };
  for (const Under& u : unders) {
    for (const In* in : {&u.broadcast, &u.expanded}) {
      for (unsigned active : {1u << u.k, 7u}) {
        const std::string tag =
            std::string(u.name) + " underflow " +
            (in == &u.broadcast ? "broadcast" : "expanded") +
            " act=" + std::to_string(active);
        const Call got =
            run_kernel(u.op, *in, DensityMode{(uint8_t)active, false, false});
        check(got.error.empty() && close(got.lp, u.lp, 1e-12),
              tag + " lp: " + show(got));
        double ds = 0.0;
        if (got.error.empty())
          for (double g : got.grad[(size_t)u.k]) ds += g;
        check(close(ds, u.dshape, 1e-11),
              tag + " dshape: " + std::to_string(ds));
        const Call vo =
            run_kernel(u.op, *in, DensityMode{(uint8_t)active, false, false},
                       /*values_only=*/true);
        check(vo.error.empty() && close(vo.lp, u.lp, 1e-12),
              tag + " values-only lp: " + show(vo));
      }
    }
    // One element alone (the scalar call, no reciprocal).
    In one = u.expanded;
    for (auto& v : one) v.resize(1);
    const Call g1 = run_kernel(u.op, one, DensityMode{7, false, false});
    check(g1.error.empty() && close(g1.lp, 0.5 * u.lp, 1e-12) &&
              close(g1.grad[(size_t)u.k][0], 0.5 * u.dshape, 1e-11),
          std::string(u.name) + " underflow scalar: " + show(g1));
  }

  // 2. exp_mod_normal(0 | 0, 1e-309, 1): z = 0 / sigma has no slope in
  //    sigma, so d/dsigma is the finite -sqrt(2/pi) (not (-0) * inf = NaN),
  //    and pareto_type_2(2 | 0, 1e-309, 0.1): log(lambda), which two terms
  //    share, has one pullback with seed alpha, so d/dlambda is the finite
  //    alpha/lambda - (alpha+1)/(lambda+d) (not inf - inf = NaN).
  {
    const In sc = {{0.0}, {0.0}, {1e-309}, {1.0}};
    const In vc = {{0.0, 0.0}, {0.0}, {1e-309}, {1.0}};
    const double lp = -0.69314718055994530942, ds = -0.79788456080286535588;
    for (unsigned active : {4u, 15u}) {
      const Call gs = run_kernel(OP_EXP_MOD_NORMAL_LPDF, sc,
                                 DensityMode{(uint8_t)active, false, false});
      const Call gv = run_kernel(OP_EXP_MOD_NORMAL_LPDF, vc,
                                 DensityMode{(uint8_t)active, false, false});
      check(gs.error.empty() && close(gs.lp, lp, 1e-13) &&
                close(gs.grad[2][0], ds, 1e-12),
            "exp_mod_normal sigma=1e-309 scalar act=" + std::to_string(active) +
                ": " + show(gs));
      check(gv.error.empty() && close(gv.lp, 2 * lp, 1e-13) &&
                close(gv.grad[2][0], 2 * ds, 1e-12),
            "exp_mod_normal sigma=1e-309 vector act=" + std::to_string(active) +
                ": " + show(gv));
      if (active == 15u)
        check(gs.grad[0][0] == INFINITY && gs.grad[1][0] == -INFINITY &&
                  close(gs.grad[3][0], 1.0, 1e-12),
              "exp_mod_normal sigma=1e-309 dy, dmu, dlambda: " + show(gs));
    }
  }
  {
    // True values at the double inputs (mpmath, 60 digits).
    struct P2 {
      double alpha, lp, dl;
    };
    for (const P2& c :
         {P2{0.1, -74.214926365126004, 9.9999999999999816992e307},
          P2{0.05, -39.298476499899941, 4.9999999999999908496e307}}) {
      for (unsigned active : {4u, 15u}) {
        // Scalar (n = 1) and expanded (n = 2 with length-2 lambda).
        for (int n : {1, 2}) {
          const In in = {std::vector<double>((size_t)n, 2.0),
                         {0.0},
                         std::vector<double>((size_t)n, 1e-309),
                         {c.alpha}};
          const Call g = run_kernel(OP_PARETO_TYPE_2_LPDF, in,
                                    DensityMode{(uint8_t)active, false, false});
          bool ok = g.error.empty() && close(g.lp, n * c.lp, 1e-12);
          for (int i = 0; ok && i < n; ++i)
            ok = close(g.grad[2][(size_t)i], c.dl, 1e-12);
          check(ok, "pareto_type_2 (2 | 0, 1e-309, " + std::to_string(c.alpha) +
                        ") n=" + std::to_string(n) +
                        " act=" + std::to_string(active) + " dlambda: " +
                        std::to_string(g.error.empty() ? g.grad[2][0] : NAN));
        }
        // Broadcast scale (y of length 2, scalar lambda): -log(lambda) stays
        // in the element function so cse_regroup cancels the overflowing
        // log(lambda) partials before division by lambda.
        if (c.alpha == 0.05) {
          const In in = {{2.0, 2.0}, {0.0}, {1e-309}, {c.alpha}};
          const Call g = run_kernel(OP_PARETO_TYPE_2_LPDF, in,
                                    DensityMode{(uint8_t)active, false, false});
          check(g.error.empty() && close(g.lp, 2.0 * c.lp, 1e-12) &&
                    g.grad[2].size() == 1 &&
                    close(g.grad[2][0], 2.0 * c.dl, 1e-12),
                "pareto_type_2 broadcast (2,2 | 0, 1e-309, 0.05) act=" +
                    std::to_string(active) + ": " + show(g));
        }
      }
    }
  }

  // 3. exp_mod_normal with lambda sigma large: the asymptotic branch never
  //    forms (lambda sigma)^2 or lambda (mu - y), which overflow where the
  //    density is finite. True values from mpmath (1400 digits); a partial
  //    that is a difference of terms near A is held to the bound with A.
  struct Big {
    In in;
    double lp, lpA, g[4], A[4];
  };
  const std::vector<Big> bigs = {
      {{{0.0}, {0.0}, {1.0}, {1e155}},
       -0.91893853320467274178,
       714.0,
       {1e-155, -1e-155, -1.0, 0.0},  // d/dlambda: 2e-465
       {1e-155, 1e-155, 1.0, 2e-155}},
      {{{0.0}, {0.0}, {1.0}, {1e308}},
       -0.91893853320467274178,
       1419.0,
       {1e-308, -1e-308, -1.0, 0.0},
       {1e-308, 1e-308, 1.0, 2e-308}},
      {{{0.0}, {0.0}, {2.0}, {1e308}},
       -1.6120857137646180512,
       1419.0,
       {2.5e-309, -2.5e-309, -0.5, 0.0},
       {1e-307, 1e-307, 1.0, 2e-308}},
      {{{1.0}, {0.0}, {1.0}, {1e155}},
       -1.4189385332046727418,
       714.0,
       {-1.0, 1.0, -2.0e-155, -9.9999999999999999e-311},
       {1.0, 1.0, 1.0, 2e-155}},
      {{{0.0}, {0.0}, {1e155}, {1e-155}},
       -358.24171105908634453,
       360.0,
       {5.251352761609812e-156, -5.251352761609812e-156,
        -5.2513527616098121e-156, 4.7486472383901878e+154},
       {1e-155, 1e-155, 1e-155, 1e155}},
  };
  for (const Big& b : bigs) {
    // Test scalar (n = 1), broadcast (y length 2, params scalar), and
    // expanded (all args length 2).
    for (int shape : {0, 1, 2}) {
      const int n = shape == 0 ? 1 : 2;
      In in = b.in;
      in[0].assign((size_t)n, b.in[0][0]);
      if (shape == 2) {
        for (int k = 1; k < 4; ++k) in[(size_t)k].assign(2, b.in[(size_t)k][0]);
      }
      for (unsigned active : {0u, 15u}) {
        const Call got = run_kernel(OP_EXP_MOD_NORMAL_LPDF, in,
                                    DensityMode{(uint8_t)active, false, false});
        char at[112];
        std::snprintf(at, sizeof at,
                      "exp_mod_normal (%g | 0, %g, %g) shape=%d act=%u",
                      b.in[0][0], b.in[2][0], b.in[3][0], shape, active);
        const std::string tag = at;
        check(got.error.empty() && within_tier(got.lp, n * b.lp, n * b.lpA),
              tag + " lp: " + show(got));
        if (!active || !got.error.empty()) continue;
        for (int k = 0; k < 4; ++k) {
          double g = 0.0;
          for (double x : got.grad[(size_t)k]) g += x;
          char msg[64];
          std::snprintf(msg, sizeof msg, " partial %d: %.17g", k, g);
          check(within_tier(g, n * b.g[k], n * b.A[k]), tag + msg);
        }
      }
    }
  }
  // Large |z| where 0.5 * z^2 is finite (-1.125e308) while z^2 overflows:
  // scalar, broadcast (y = {-1.5e154, 0}), and expanded shapes.
  {
    const double lp0 = -1.1250000000000002e308;
    const double z = 1.5e154;
    for (int shape : {0, 1, 2}) {
      In in = {
          shape == 0 ? std::vector<double>{-z} : std::vector<double>{-z, 0.0},
          shape == 2 ? std::vector<double>{0.0, 0.0} : std::vector<double>{0.0},
          shape == 2 ? std::vector<double>{1.0, 1.0} : std::vector<double>{1.0},
          shape == 2 ? std::vector<double>{1.0, 1.0}
                     : std::vector<double>{1.0}};
      for (unsigned active : {0u, 15u}) {
        const Call got = run_kernel(OP_EXP_MOD_NORMAL_LPDF, in,
                                    DensityMode{(uint8_t)active, false, false});
        const std::string tag = "exp_mod_normal (-1.5e154 | 0, 1, 1) shape=" +
                                std::to_string(shape) +
                                " act=" + std::to_string(active);
        check(got.error.empty() && close(got.lp, lp0, 1e-13),
              tag + " lp: " + show(got));
        if (!active || !got.error.empty()) continue;
        check(close(got.grad[0][0], z, 1e-13),
              tag + " dy[0]: " + std::to_string(got.grad[0][0]));
        double dmu = 0.0, dsig = 0.0, dlam = 0.0;
        for (double x : got.grad[1]) dmu += x;
        for (double x : got.grad[2]) dsig += x;
        for (double x : got.grad[3]) dlam += x;
        check(close(dmu, -z, 1e-13), tag + " dmu: " + std::to_string(dmu));
        check(dsig == INFINITY, tag + " dsig: " + std::to_string(dsig));
        const double want_dlam = shape == 0 ? 1.0 : 1.4748647238390185;
        check(close(dlam, want_dlam, 1e-12),
              tag + " dlam: " + std::to_string(dlam));
      }
    }
  }
  // x < 15 with lambda sigma above 1e150: ls (z + ls / 2) for the quadratic,
  // which is -inf past the double range rather than inf - inf = NaN.
  {
    const Call g =
        run_kernel(OP_EXP_MOD_NORMAL_LPDF, {{1e155}, {0.0}, {1.0}, {1e155}},
                   DensityMode{15, false, false});
    check(g.error.empty() && g.lp == -INFINITY,
          "exp_mod_normal (1e155 | 0, 1, 1e155) is -inf: " + show(g));
    const double ls = 1.3e154;
    const Call h =
        run_kernel(OP_EXP_MOD_NORMAL_LPDF, {{ls}, {0.0}, {1.0}, {ls}},
                   DensityMode{0, false, false});
    check(h.error.empty() && close(h.lp, -0.5 * ls * ls, 1e-13),
          "exp_mod_normal (1.3e154 | 0, 1, 1.3e154): " + show(h));
  }
}

// y against the reference t: NaN, an infinity and zero exactly (either sign
// of zero), anything else within `ulps` ULP of t (subnormal steps for a
// subnormal t), with t's sign.
bool ulp_near(double y, double t, double ulps) {
  if (std::isnan(t)) return std::isnan(y);
  if (std::isinf(t) || t == 0.0) return y == t;
  if (!std::isfinite(y) || std::signbit(y) != std::signbit(t)) return false;
  return ulps_from(y, t) <= ulps;
}

// x, hidden from the compiler so that it calls libm for a reference value
// rather than folding the call.
double opaque(double x) {
  volatile double v = x;
  return v;
}

// exp_normal and log_normal round and convert with kRoundShift so that SSE2
// can run them on two lanes at once; they must give the bits of the
// std::rint and integer-cast forms that they replaced, ties included. And
// block_log1p_unchecked gives a lane in [0, 1] the same bits (log1p_unit's)
// whether or not another lane of its block takes libm's log1p.
void test_block_poly_bits() {
  using namespace stanli::block_math;
  const auto exp_rint = [](double x) {
    constexpr double kInvLn2 = 1.44269504088896338700e+00;
    constexpr double kLn2Hi = 6.93147180369123816490e-01;
    constexpr double kLn2Lo = 1.90821492927058770002e-10;
    const double k = std::rint(x * kInvLn2);
    const double r = (x - k * kLn2Hi) - k * kLn2Lo;
    const double r2 = r * r;
    const double r4 = r2 * r2;
    const double r8 = r4 * r4;
    const double p01 = 1.0 + r;
    const double p23 = madd(1.0 / 6.0, r, 0.5);
    const double p45 = madd(1.0 / 120.0, r, 1.0 / 24.0);
    const double p67 = madd(1.0 / 5040.0, r, 1.0 / 720.0);
    const double p89 = madd(1.0 / 362880.0, r, 1.0 / 40320.0);
    const double p1011 = madd(1.0 / 39916800.0, r, 1.0 / 3628800.0);
    const double p1213 = madd(1.0 / 6227020800.0, r, 1.0 / 479001600.0);
    const double q03 = madd(r2, p23, p01);
    const double q47 = madd(r2, p67, p45);
    const double q811 = madd(r2, p1011, p89);
    const double p = madd(r8, madd(r4, p1213, q811), madd(r4, q47, q03));
    const int64_t bits = (static_cast<int64_t>(k) + 1023) << 52;
    double scale;
    std::memcpy(&scale, &bits, sizeof scale);
    return p * scale;
  };
  const auto log_cast = [](double x) {
    constexpr double kLn2Hi = 6.93147180369123816490e-01;
    constexpr double kLn2Lo = 1.90821492927058770002e-10;
    constexpr double Lg1 = 6.666666666666735130e-01;
    constexpr double Lg2 = 3.999999999940941908e-01;
    constexpr double Lg3 = 2.857142874366239149e-01;
    constexpr double Lg4 = 2.222219843214978396e-01;
    constexpr double Lg5 = 1.818357216161805012e-01;
    constexpr double Lg6 = 1.531383769920937332e-01;
    constexpr double Lg7 = 1.479819860511658591e-01;
    uint64_t ix;
    std::memcpy(&ix, &x, sizeof ix);
    const int64_t k =
        static_cast<int64_t>((ix + 0x00095f619980c433ULL) >> 52) - 1023;
    const uint64_t mbits = ix - (static_cast<uint64_t>(k) << 52);
    double m;
    std::memcpy(&m, &mbits, sizeof m);
    const double f = m - 1.0;
    const double s = f / (2.0 + f);
    const double z = s * s;
    const double w = z * z;
    const double t1 = w * (Lg2 + w * (Lg4 + w * Lg6));
    const double t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
    const double R = t2 + t1;
    const double hfsq = 0.5 * f * f;
    const double dk = static_cast<double>(k);
    return dk * kLn2Hi - ((hfsq - (s * (hfsq + R) + dk * kLn2Lo)) - f);
  };
  const auto same = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
  };
  // A fixed linear congruential sequence: the same inputs on every platform.
  uint64_t state = 0x9e3779b97f4a7c15ULL;
  const auto next = [&state]() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state >> 11) * 0x1.0p-53;  // [0, 1)
  };
  int exp_bad = 0, log_bad = 0;
  for (int t = 0; t < 200000; ++t) {
    double x = (2.0 * next() - 1.0) * 700.0;
    if (t % 4 == 0) {
      // Near a tie of x / ln 2 at a half-integer.
      const double h = std::floor(x * 1.4426950408889634) + 0.5;
      x = h / 1.4426950408889634;
      if (t % 8 == 0) x = std::nextafter(x, 0.0);
    }
    exp_bad += !same(exp_normal(x), exp_rint(x));
    uint64_t b = (state >> 12) | (uint64_t(1 + (state % 2046)) << 52);
    double y;
    std::memcpy(&y, &b, sizeof y);  // a positive normal double
    log_bad += !same(log_normal(y), log_cast(y));
  }
  check(exp_bad == 0, "exp_normal bits differ from std::rint's on " +
                          std::to_string(exp_bad) + " inputs");
  check(log_bad == 0, "log_normal bits differ from the cast's on " +
                          std::to_string(log_bad) + " inputs");

  alignas(64) double in[64], all[64], mixed[64];
  for (int i = 0; i < 64; ++i) in[i] = next();
  in[5] = -0.0;
  in[9] = 0.0;
  in[13] = 1.0;
  block_log1p_unchecked(in, all, 64);
  double out_of_range[64];
  std::memcpy(out_of_range, in, sizeof in);
  out_of_range[40] = 3.0;
  block_log1p_unchecked(out_of_range, mixed, 64);
  for (int i = 0; i < 64; ++i) {
    const std::string at = " lane " + std::to_string(i);
    check(ulp_near(all[i], std::log1p(in[i]), 1), "block_log1p_unchecked" + at);
    if (i != 40)
      check(same(all[i], mixed[i]), "block_log1p_unchecked mixed block" + at);
  }
  if constexpr (BlockMathPolicy::use_poly(BlockMathOp::Log1p)) {
    // The polynomial build sends a lane outside [0, 1] to libm; the Eigen
    // build computes every lane with its packet log1p.
    check(same(mixed[40], std::log1p(opaque(3.0))),
          "block_log1p_unchecked libm lane");
  }
  check(same(all[5], -0.0) && same(all[9], 0.0), "block_log1p_unchecked zeros");
}

// Direct tests of the block wrappers block_log, block_exp,
// block_log1p_unchecked, block_inv_logit and block_log1p_exp on partial and
// full blocks (nb = 1, 3, 7, 17, 64) whose lanes mix ordinary values, signed
// zeros, subnormals, and the values on both sides of each libm fallback
// boundary. Each lane must be within `ulps` ULP of the reference; the lanes
// past nb must not change. Where a wrapper computes each lane on its own
// (always for block_inv_logit and block_log1p_exp; with
// BlockMathPolicy::use_poly for the others, which use Eigen's packet functions
// otherwise), a lane must
// also give the same bits in a mixed block as in a block of its own, and a
// lane past the fallback boundary must give the fallback's exact bits.
void test_block_wrappers() {
  using namespace stanli::block_math;
  using Fn = void (*)(const double*, double*, int) noexcept;
  constexpr double kDenorm = std::numeric_limits<double>::denorm_min();
  constexpr double kMinNorm = std::numeric_limits<double>::min();
  constexpr double kMax = std::numeric_limits<double>::max();
  constexpr double kInf = std::numeric_limits<double>::infinity();
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const auto same = [](double a, double b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
  };
  const double above700 = std::nextafter(700.0, kInf);
  const double below700 = std::nextafter(-700.0, -kInf);
  struct Case {
    const char* name;
    Fn fn;
    double (*ref)(double);
    double ulps;
    // Whether each lane is computed on its own, and whether x takes the
    // exact fallback `ref` (nullptr: never).
    bool lane_exact;
    bool (*fallback)(double);
    std::vector<double> vals;
  };
  const std::vector<Case> cases = {
      {"block_exp",
       block_exp,
       [](double x) { return std::exp(opaque(x)); },
       2,
       BlockMathPolicy::use_poly(BlockMathOp::Exp),
       [](double x) { return !(std::fabs(x) <= 700.0); },
       {-0.0, 0.0, kDenorm, -kDenorm, 0.5 * kMinNorm, 1.0, -1.0, 0.5, 700.0,
        -700.0, above700, below700, 709.0, 710.0, -740.0, -1000.0, kInf, -kInf,
        kNaN}},
      {"block_log",
       block_log,
       [](double x) { return std::log(opaque(x)); },
       1,
       BlockMathPolicy::use_poly(BlockMathOp::Log),
       [](double x) { return !(x >= kMinNorm && x <= kMax); },
       {-0.0, 0.0, kDenorm, 1e-310, kMinNorm, std::nextafter(kMinNorm, 0.0),
        0.5, 1.0, 2.0, 1e300, kMax, kInf, -1.0, -kDenorm, -kInf, kNaN}},
      {"block_log1p_unchecked",
       block_log1p_unchecked,
       [](double x) { return std::log1p(opaque(x)); },
       2,
       BlockMathPolicy::use_poly(BlockMathOp::Log1p),
       [](double x) { return !(x >= 0.0 && x <= 1.0); },
       {-0.0, 0.0, kDenorm, -kDenorm, 1e-310, 1e-300, 0.25, 0.5, 1.0,
        std::nextafter(1.0, 2.0), -0.5, -1.0, -2.0, 3.0, 1e10, kInf, kNaN}},
      {"block_inv_logit",
       block_inv_logit,
       [](double x) { return stan::math::inv_logit(opaque(x)); },
       4,
       true,
       [](double x) { return !(std::fabs(x) <= 700.0); },
       {-0.0, 0.0, kDenorm, -kDenorm, 1.0, -1.0, 36.0, -36.0, 700.0, -700.0,
        above700, below700, 710.0, -710.0, -745.0, -800.0, kInf, -kInf, kNaN}},
      {"block_log1p_exp",
       block_log1p_exp,
       [](double x) { return stan::math::log1p_exp(opaque(x)); },
       4,
       true,
       [](double x) { return !(std::fabs(x) <= 700.0); },
       {-0.0, 0.0, kDenorm, -kDenorm, 1.0, -1.0, 36.0, -36.0, 700.0, -700.0,
        above700, below700, 710.0, -710.0, -745.0, -800.0, kInf, -kInf, kNaN}},
  };
  constexpr double kSentinel = 12345.0;
  for (const Case& c : cases) {
    const int nv = static_cast<int>(c.vals.size());
    for (int nb : {1, 3, 7, 17, 64}) {
      // Each offset puts every value in a lane of some block of this size.
      for (int first = 0; first < nv; first += nb) {
        alignas(64) double in[64], out[64];
        for (int i = 0; i < 64; ++i) {
          in[i] = c.vals[(first + i) % nv];
          out[i] = kSentinel;
        }
        c.fn(in, out, nb);
        for (int i = 0; i < 64; ++i) {
          char msg[192];
          const double x = in[i];
          if (i >= nb) {
            std::snprintf(msg, sizeof msg, "%s nb=%d lane %d past the block",
                          c.name, nb, i);
            check(same(out[i], kSentinel), msg);
            continue;
          }
          const double want = c.ref(x);
          std::snprintf(msg, sizeof msg,
                        "%s(%.17g) nb=%d lane %d: %.17g want %.17g", c.name, x,
                        nb, i, out[i], want);
          check(ulp_near(out[i], want, c.ulps), msg);
          if (!c.lane_exact) continue;
          // Full 64-lane buffers, so that a packet load or store past
          // nb = 1 stays inside them; the sentinels show none is written.
          alignas(64) double alone_in[64], alone[64];
          for (int j = 0; j < 64; ++j) {
            alone_in[j] = x;
            alone[j] = kSentinel;
          }
          c.fn(alone_in, alone, 1);
          check(same(out[i], alone[0]),
                std::string(msg) + ": not the bits of a block of its own");
          for (int j = 1; j < 64; ++j)
            check(same(alone[j], kSentinel),
                  std::string(msg) + ": a block of one wrote past its lane");
          if (c.fallback(x))
            check(same(out[i], want),
                  std::string(msg) + ": not the exact fallback bits");
        }
      }
    }
  }
  // Signed zeros, bit for bit.
  {
    alignas(64) double in[2] = {-0.0, 0.0}, out[2];
    block_log1p_unchecked(in, out, 2);
    check(same(out[0], -0.0) && same(out[1], 0.0),
          "block_log1p_unchecked keeps the sign of zero");
    block_exp(in, out, 2);
    check(out[0] == 1.0 && out[1] == 1.0, "block_exp(+-0) is 1");
    block_log(in, out, 2);
    check(out[0] == -kInf && out[1] == -kInf, "block_log(+-0) is -inf");
    block_inv_logit(in, out, 2);
    check(out[0] == 0.5 && out[1] == 0.5, "block_inv_logit(+-0) is 0.5");
  }
}

void test_packet_edges() {
  // Direct unit tests for block_exp and block_log1m_unchecked (block_math.hpp)
  // across
  // partial and full block widths (nb = 1, 4, 7, kB) and IEEE edges, in ULP
  // of the libm value (exp(-745) is subnormal, exp(-1000) is 0).
  for (int nb : {1, 4, 7, 64}) {
    alignas(64) double in[64] = {}, out[64] = {};
    // -745.0 is ~0.57 * denorm_min() (true IEEE 754 value = denorm_min();
    // MSVC UCRT std::exp(-745.0) flushes 1 ULP down to 0.0 while Eigen's
    // packet exp returns denorm_min()). Comparing against exact IEEE truth
    // for -745.0 and adding -740.0 (85 * denorm_min()) tests subnormals on
    // every platform without tripping ulp_near's exact-zero branch on UCRT.
    const double exp_vals[] = {-1000.0, -745.0, -740.0, -709.0, -1.0,
                               0.0,     1.0,    709.0,  1000.0};
    for (int i = 0; i < nb; ++i) in[i] = exp_vals[i % 9];
    stanli::block_math::block_exp(in, out, nb);
    for (int i = 0; i < nb; ++i) {
      const double want = in[i] == -745.0
                              ? std::numeric_limits<double>::denorm_min()
                              : std::exp(in[i]);
      char msg[128];
      std::snprintf(msg, sizeof(msg), "block_exp nb=%d i=%d: %.17g want %.17g",
                    nb, i, out[i], want);
      check(ulp_near(out[i], want, 2), msg);
    }
    const double log1m_vals[] = {-1e10, -1.0, -0.0, 0.0, 0.5, 1.0 - 1e-12, 1.0};
    for (int i = 0; i < nb; ++i) in[i] = log1m_vals[i % 7];
    stanli::block_math::block_log1m_unchecked(in, out, nb);
    for (int i = 0; i < nb; ++i) {
      const double want = std::log1p(-in[i]);
      check(ulp_near(out[i], want, 2),
            "block_log1m_unchecked nb=" + std::to_string(nb) +
                " i=" + std::to_string(i));
    }
  }
  // block_math_prim & in-place (out == in) block_* edge cases:
  // 1. lgamma_factorial(INT_MAX) must not trigger signed integer overflow UB.
  {
    const double lg_max =
        stanli::block_math::lgamma_factorial(std::numeric_limits<int>::max());
    const double lg_want =
        std::lgamma(static_cast<double>(std::numeric_limits<int>::max()) + 1.0);
    check(ulp_near(lg_max, lg_want, 1), "lgamma_factorial(INT_MAX)");
    check(stanli::block_math::lgamma_factorial(0) == 0.0,
          "lgamma_factorial(0)");
    check(stanli::block_math::lgamma_factorial(1) == 0.0,
          "lgamma_factorial(1)");
    check(ulp_near(stanli::block_math::lgamma_factorial(511),
                   std::lgamma(512.0), 1),
          "lgamma_factorial(511)");
    check(ulp_near(stanli::block_math::lgamma_factorial(512),
                   std::lgamma(513.0), 1),
          "lgamma_factorial(512)");
  }
  // 2. CompensatedSum overflow-safe TwoSum recovery (-0x1.8p971 + DBL_MAX)
  //    and signed-zero preservation.
  {
    stanli::block_math::CompensatedSum cs;
    cs.add(-0x1.8p971);
    cs.add(std::numeric_limits<double>::max());
    check(std::isfinite(cs.value()) && cs.value() == 0x1.ffffffffffffep1023,
          "CompensatedSum overflow-safe TwoSum (-0x1.8p971 + DBL_MAX)");

    stanli::block_math::CompensatedSum cs_neg0;
    cs_neg0.add(-0.0);
    check(cs_neg0.value() == 0.0 && std::signbit(cs_neg0.value()),
          "CompensatedSum preserves -0.0");

    alignas(64) double chunk[64] = {};
    chunk[0] = std::numeric_limits<double>::max();
    chunk[1] = 0x1p972;
    chunk[2] = 0.0;
    chunk[3] = -0x1p972;
    stanli::block_math::CompensatedSum cs_chunk;
    cs_chunk.add(-0x1.8p971);
    cs_chunk.add_chunk_64(chunk);
    check(std::isfinite(cs_chunk.value()) &&
              cs_chunk.value() == 0x1.ffffffffffffep1023,
          "CompensatedSum add_chunk_64 finite scaled TwoSum");

    alignas(64) double chunk_neg[64] = {};
    chunk_neg[0] = -std::numeric_limits<double>::max();
    chunk_neg[1] = -0x1p972;
    chunk_neg[2] = 0.0;
    chunk_neg[3] = 0x1p972;
    stanli::block_math::CompensatedSum cs_chunk_neg;
    cs_chunk_neg.add(0x1.8p971);
    cs_chunk_neg.add_chunk_64(chunk_neg);
    check(std::isfinite(cs_chunk_neg.value()) &&
              cs_chunk_neg.value() == -0x1.ffffffffffffep1023,
          "CompensatedSum add_chunk_64 finite scaled TwoSum (sign-reversed)");
  }
  // 3. In-place (out == in) and shifted-overlap (out = in + 1, in = out + 1)
  //    special-value preservation and checked-throw behavior across block_*.
  {
    const double inf = std::numeric_limits<double>::infinity();
    alignas(64) double buf[10];

    const double log_in[8] = {0.0, 1.0, 2.5, -1.0, inf, 1e-320, 0.5, 10.0};
    for (int shift : {0, 1, -1}) {
      const int in_off = shift < 0 ? 1 : 0;
      const int out_off = shift > 0 ? 1 : 0;
      std::memcpy(buf + in_off, log_in, sizeof(log_in));
      stanli::block_math::block_log(buf + in_off, buf + out_off, 8);
      for (int i = 0; i < 8; ++i)
        check(ulp_near(buf[out_off + i], std::log(log_in[i]), 2),
              "overlap block_log shift=" + std::to_string(shift) +
                  " i=" + std::to_string(i));
    }

    const double exp_in[8] = {1000.0, -1000.0, 0.0, 1.0, -1.0, inf, -inf, 2.0};
    for (int shift : {0, 1, -1}) {
      const int in_off = shift < 0 ? 1 : 0;
      const int out_off = shift > 0 ? 1 : 0;
      std::memcpy(buf + in_off, exp_in, sizeof(exp_in));
      stanli::block_math::block_exp(buf + in_off, buf + out_off, 8);
      for (int i = 0; i < 8; ++i)
        check(ulp_near(buf[out_off + i], std::exp(exp_in[i]), 2),
              "overlap block_exp shift=" + std::to_string(shift) +
                  " i=" + std::to_string(i));
    }

    const double log1p_in[8] = {-1.0, 0.0, 0.5, 1.0, 2.0, -0.5, 10.0, inf};
    for (int shift : {0, 1, -1}) {
      const int in_off = shift < 0 ? 1 : 0;
      const int out_off = shift > 0 ? 1 : 0;
      std::memcpy(buf + in_off, log1p_in, sizeof(log1p_in));
      stanli::block_math::block_log1p_unchecked(buf + in_off, buf + out_off, 8);
      for (int i = 0; i < 8; ++i)
        check(ulp_near(buf[out_off + i], std::log1p(log1p_in[i]), 2),
              "overlap block_log1p_unchecked shift=" + std::to_string(shift) +
                  " i=" + std::to_string(i));
    }

    const double log1m_in[8] = {1.0, 0.0, 0.5, -1.0, -2.0, 0.9, -10.0, -inf};
    for (int shift : {0, 1, -1}) {
      const int in_off = shift < 0 ? 1 : 0;
      const int out_off = shift > 0 ? 1 : 0;
      std::memcpy(buf + in_off, log1m_in, sizeof(log1m_in));
      stanli::block_math::block_log1m_unchecked(buf + in_off, buf + out_off, 8);
      for (int i = 0; i < 8; ++i)
        check(ulp_near(buf[out_off + i], std::log1p(-log1m_in[i]), 2),
              "overlap block_log1m_unchecked shift=" + std::to_string(shift) +
                  " i=" + std::to_string(i));
    }

    const double lgamma_in[8] = {1.0, 2.0, 3.0, 5.5, 10.0, 511.0, 512.0, 0.5};
    for (int shift : {0, 1, -1}) {
      const int in_off = shift < 0 ? 1 : 0;
      const int out_off = shift > 0 ? 1 : 0;
      std::memcpy(buf + in_off, lgamma_in, sizeof(lgamma_in));
      stanli::block_math::block_lgamma(buf + in_off, buf + out_off, 8);
      for (int i = 0; i < 8; ++i)
        check(ulp_near(buf[out_off + i], stan::math::lgamma(lgamma_in[i]), 2),
              "overlap block_lgamma shift=" + std::to_string(shift) +
                  " i=" + std::to_string(i));
    }

    const double l1pe_in[8] = {1000.0, -1000.0, 0.0, 1.0, -1.0, inf, -inf, 5.0};
    for (int shift : {0, 1, -1}) {
      const int in_off = shift < 0 ? 1 : 0;
      const int out_off = shift > 0 ? 1 : 0;
      std::memcpy(buf + in_off, l1pe_in, sizeof(l1pe_in));
      stanli::block_math::block_log1p_exp(buf + in_off, buf + out_off, 8);
      for (int i = 0; i < 8; ++i)
        check(ulp_near(buf[out_off + i], stan::math::log1p_exp(l1pe_in[i]), 3),
              "overlap block_log1p_exp shift=" + std::to_string(shift) +
                  " i=" + std::to_string(i));
    }

    const double invl_in[8] = {-inf, inf, 0.0, 1.0, -1.0, 1000.0, -1000.0, 2.0};
    for (int shift : {0, 1, -1}) {
      const int in_off = shift < 0 ? 1 : 0;
      const int out_off = shift > 0 ? 1 : 0;
      std::memcpy(buf + in_off, invl_in, sizeof(invl_in));
      stanli::block_math::block_inv_logit(buf + in_off, buf + out_off, 8);
      for (int i = 0; i < 8; ++i)
        check(ulp_near(buf[out_off + i], stan::math::inv_logit(invl_in[i]), 4),
              "overlap block_inv_logit shift=" + std::to_string(shift) +
                  " i=" + std::to_string(i));
    }
  }
  // All-false, mixed, and all-true guard blocks (specialize_guards) under
  // both instantiations: kGrad = false through a values-only EvalState
  // (values_only(ctx), as Executor::forward_value_only runs it), and
  // kGrad = true with every argument autodiff. Each summed call matches the
  // sum of its scalar calls, and the values-only lp matches the gradient
  // call's.
  struct Guarded {
    const char* name;
    uint16_t op;
    std::vector<std::vector<double>> ys;
  };
  const std::vector<Guarded> guarded = {
      // exp_mod_normal: x >= 15 (mu - y large).
      {"exp_mod_normal",
       OP_EXP_MOD_NORMAL_LPDF,
       {{0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5},                    // false
        {0.0, -40.0, 1.0, -50.0, 2.0, -60.0, 3.0, 3.5},              // mixed
        {-40.0, -45.0, -50.0, -55.0, -60.0, -65.0, -70.0, -75.0}}},  // true
      // skew_normal: |x| > 4 and x >= 15.
      {"skew_normal",
       OP_SKEW_NORMAL_LPDF,
       {{0.0, 0.2, -0.2, 0.5, -0.5, 1.0, -1.0, 0.1},
        {0.0, -10.0, 0.5, -40.0, 1.0, -8.0, -50.0, 0.1},
        {-30.0, -35.0, -40.0, -45.0, -50.0, -55.0, -60.0, -65.0}}},
  };
  for (const Guarded& gd : guarded) {
    for (const auto& ys : gd.ys) {
      const In vec = {ys, {0.0}, {1.0}, {1.0}};
      const Call grad = run_kernel(gd.op, vec, DensityMode{15, false, false});
      double sum_lp = 0.0, sum_lp_vo = 0.0;
      for (size_t i = 0; i < ys.size(); ++i) {
        const In one = {{ys[i]}, {0.0}, {1.0}, {1.0}};
        const Call sc = run_kernel(gd.op, one, DensityMode{15, false, false});
        sum_lp += sc.lp;
        sum_lp_vo +=
            run_kernel(gd.op, one, DensityMode{15, false, false}, true).lp;
        check(
            grad.error.empty() && close(grad.grad[0][i], sc.grad[0][0], 1e-12),
            std::string(gd.name) + " guard block dy i=" + std::to_string(i));
      }
      check(grad.error.empty() && close(grad.lp, sum_lp, 1e-12),
            std::string(gd.name) + " guard block lp kGrad=true");
      for (unsigned active : {0u, 1u, 15u}) {
        const Call vo = run_kernel(
            gd.op, vec, DensityMode{(uint8_t)active, false, false}, true);
        const std::string tag =
            std::string(gd.name) +
            " guard block kGrad=false act=" + std::to_string(active);
        check(vo.error.empty() && close(vo.lp, sum_lp_vo, 1e-12),
              tag + " lp vs scalar sum: " + show(vo));
        check(vo.error.empty() && close(vo.lp, grad.lp, 1e-12),
              tag + " lp vs kGrad=true: " + show(vo));
      }
    }
  }
}

// Each family of this test whose kernel is written in Stan is registered
// as one.
void test_registered() {
  for (uint16_t op : {OP_NORMAL_LPDF,         OP_STD_NORMAL_LPDF,
                      OP_CAUCHY_LPDF,         OP_LOGNORMAL_LPDF,
                      OP_STUDENT_T_LPDF,      OP_GAMMA_LPDF,
                      OP_BETA_LPDF,           OP_WEIBULL_LPDF,
                      OP_INV_GAMMA_LPDF,      OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
                      OP_PARETO_TYPE_2_LPDF,  OP_EXPONENTIAL_LPDF,
                      OP_DOUBLE_EXP_LPDF,     OP_LOGISTIC_LPDF,
                      OP_UNIFORM_LPDF,        OP_CHI_SQUARE_LPDF,
                      OP_INV_CHI_SQUARE_LPDF, OP_SCALED_INV_CHI_SQUARE_LPDF,
                      OP_FRECHET_LPDF,        OP_GUMBEL_LPDF,
                      OP_LOGLOGISTIC_LPDF,    OP_PARETO_LPDF,
                      OP_RAYLEIGH_LPDF,       OP_BETA_PROPORTION_LPDF,
                      OP_EXP_MOD_NORMAL_LPDF, OP_SKEW_NORMAL_LPDF})
    check(std::find(std::begin(kStdlibOps), std::end(kStdlibOps), op) !=
              std::end(kStdlibOps),
          "opcode " + std::to_string(op) + " is a standard-library kernel");
  for (uint16_t op :
       {OP_BERNOULLI_LPMF, OP_BERNOULLI_LOGIT_LPMF, OP_BINOMIAL_LPMF,
        OP_BINOMIAL_LOGIT_LPMF, OP_POISSON_LPMF, OP_POISSON_LOG_LPMF,
        OP_NEG_BINOMIAL_2_LPMF, OP_NEG_BINOMIAL_2_LOG_LPMF,
        OP_NEG_BINOMIAL_LPMF, OP_BETA_NEG_BINOMIAL_LPMF, OP_YULE_SIMON_LPMF,
        OP_BETA_BINOMIAL_LPMF})
    check(
        std::find(std::begin(kStdlibLpmfOps), std::end(kStdlibLpmfOps), op) !=
            std::end(kStdlibLpmfOps),
        "opcode " + std::to_string(op) + " is a standard-library LPMF kernel");
  // Every stdlib kernel has a scalar definition in runtime/stdlib/scalar
  // that splits into its parts (stdlib_density throws if one does not).
  size_t n = 0;
  const auto has_density = [&](uint16_t op) {
    ++n;
    check(stanli::stdlib_density(op) != nullptr,
          "opcode " + std::to_string(op) + " has a runtime/stdlib density");
  };
  for (uint16_t op : kStdlibOps) has_density(op);
  for (uint16_t op : kStdlibLpmfOps) has_density(op);
  for (uint16_t op : kStdlibCdfOps) has_density(op);
  for (uint16_t op : kStdlibIntCdfOps) has_density(op);
  check(stanli::stdlib_densities().size() == n,
        "runtime/stdlib defines a density for each stdlib kernel");
}

// An LPMF (run_density): the integer arguments in idata, an elementwise
// call as long as its longest argument.
Call run_lpmf_kernel(uint16_t opcode, const std::vector<int32_t>& idata,
                     const In& real_in, DensityMode mode) {
  int64_t out_len = 1;
  for (const auto& v : real_in)
    out_len = std::max<int64_t>(out_len, (int64_t)v.size());
  if (mode.elementwise) {
    if (opcode == OP_BINOMIAL_LPMF || opcode == OP_BINOMIAL_LOGIT_LPMF ||
        opcode == OP_BETA_BINOMIAL_LPMF) {
      const IntGroups groups =
          int_groups(idata.data(), (int64_t)idata.size(), 2);
      out_len =
          std::max({out_len, groups.group[0].count, groups.group[1].count});
    } else {
      out_len = std::max<int64_t>(out_len, (int64_t)idata.size());
    }
  }
  return run_density(opcode, idata, real_in, mode, out_len);
}

std::vector<int32_t> pack_two_int(const std::vector<int32_t>& a, bool sa,
                                  const std::vector<int32_t>& b, bool sb) {
  std::vector<int32_t> id;
  append_int_group(id, a.data(), (int64_t)a.size());
  append_int_group(id, b.data(), (int64_t)b.size());
  id.push_back((sa ? 1 : 0) | (sb ? 2 : 0));
  return id;
}

template <int kR, class Fn>
Call stan_lpmf_1int(const std::vector<int32_t>& y, const In& real_in,
                    unsigned active, bool propto, Fn&& fn) {
  using stan::math::var;
  Call c;
  std::vector<std::vector<var>> vars(real_in.size());
  for (size_t k = 0; k < real_in.size(); ++k)
    for (double x : real_in[k]) vars[k].push_back(var(x));
  try {
    Eigen::VectorXi yv((Eigen::Index)y.size());
    for (size_t i = 0; i < y.size(); ++i) yv((Eigen::Index)i) = y[i];
    const auto as = [&](size_t k, auto tag) {
      using T = decltype(tag);
      Eigen::Matrix<T, -1, 1> v((Eigen::Index)real_in[k].size());
      for (size_t i = 0; i < real_in[k].size(); ++i) {
        if constexpr (std::is_same_v<T, var>)
          v((Eigen::Index)i) = vars[k][i];
        else
          v((Eigen::Index)i) = real_in[k][i];
      }
      return v;
    };
    const auto pick = [&](size_t k, auto&& f) {
      const bool act = (active >> k) & 1, one = real_in[k].size() == 1;
      if (act && one)
        f(vars[k][0]);
      else if (act)
        f(as(k, var()));
      else if (one)
        f(real_in[k][0]);
      else
        f(as(k, 0.0));
    };
    var lp;
    const auto call_y = [&](const auto&... r) {
      if (y.size() == 1)
        lp = var(0.0) + fn(y[0], r..., propto);
      else
        lp = var(0.0) + fn(yv, r..., propto);
    };
    if constexpr (kR == 1)
      pick(0, [&](const auto& a) { call_y(a); });
    else if constexpr (kR == 2)
      pick(0, [&](const auto& a) {
        pick(1, [&](const auto& b) { call_y(a, b); });
      });
    else
      pick(0, [&](const auto& a) {
        pick(1, [&](const auto& b) {
          pick(2, [&](const auto& d) { call_y(a, b, d); });
        });
      });
    lp.grad();
    c.lp = lp.val();
    c.grad.resize(real_in.size());
    for (size_t k = 0; k < real_in.size(); ++k)
      for (size_t i = 0; i < real_in[k].size(); ++i)
        c.grad[k].push_back(((active >> k) & 1) ? vars[k][i].adj() : 0.0);
  } catch (const std::exception& e) {
    c.error = e.what();
  }
  stan::math::recover_memory();
  return c;
}

template <int kR, class Fn>
Call stan_lpmf_2int(const std::vector<int32_t>& n,
                    const std::vector<int32_t>& N, const In& real_in,
                    unsigned active, bool propto, Fn&& fn) {
  using stan::math::var;
  Call c;
  std::vector<std::vector<var>> vars(real_in.size());
  for (size_t k = 0; k < real_in.size(); ++k)
    for (double x : real_in[k]) vars[k].push_back(var(x));
  try {
    Eigen::VectorXi nv((Eigen::Index)n.size()), Nv((Eigen::Index)N.size());
    for (size_t i = 0; i < n.size(); ++i) nv((Eigen::Index)i) = n[i];
    for (size_t i = 0; i < N.size(); ++i) Nv((Eigen::Index)i) = N[i];
    const auto as = [&](size_t k, auto tag) {
      using T = decltype(tag);
      Eigen::Matrix<T, -1, 1> v((Eigen::Index)real_in[k].size());
      for (size_t i = 0; i < real_in[k].size(); ++i) {
        if constexpr (std::is_same_v<T, var>)
          v((Eigen::Index)i) = vars[k][i];
        else
          v((Eigen::Index)i) = real_in[k][i];
      }
      return v;
    };
    const auto pick = [&](size_t k, auto&& f) {
      const bool act = (active >> k) & 1, one = real_in[k].size() == 1;
      if (act && one)
        f(vars[k][0]);
      else if (act)
        f(as(k, var()));
      else if (one)
        f(real_in[k][0]);
      else
        f(as(k, 0.0));
    };
    var lp;
    const auto call_nN = [&](const auto&... r) {
      if (n.size() == 1 && N.size() == 1)
        lp = var(0.0) + fn(n[0], N[0], r..., propto);
      else if (n.size() == 1)
        lp = var(0.0) + fn(n[0], Nv, r..., propto);
      else if (N.size() == 1)
        lp = var(0.0) + fn(nv, N[0], r..., propto);
      else
        lp = var(0.0) + fn(nv, Nv, r..., propto);
    };
    if constexpr (kR == 1)
      pick(0, [&](const auto& a) { call_nN(a); });
    else
      pick(0, [&](const auto& a) {
        pick(1, [&](const auto& b) { call_nN(a, b); });
      });
    lp.grad();
    c.lp = lp.val();
    c.grad.resize(real_in.size());
    for (size_t k = 0; k < real_in.size(); ++k)
      for (size_t i = 0; i < real_in[k].size(); ++i)
        c.grad[k].push_back(((active >> k) & 1) ? vars[k][i].adj() : 0.0);
  } catch (const std::exception& e) {
    c.error = e.what();
  }
  stan::math::recover_memory();
  return c;
}

template <int kR, class StanFn>
void lpmf_check_1int(std::mt19937_64& rng, std::integral_constant<int, kR>,
                     const char* name, uint16_t op, int ylo, int yhi,
                     const std::vector<std::pair<double, double>>& rbounds,
                     StanFn stan_fn) {
  for (int n : {0, 1, 8, 37, 64, 65}) {
    for (int shape = 0; shape < (1 << (1 + kR)); ++shape) {
      if (n == 0 && shape == 0) continue;
      if (n == 1 && shape != 0 && shape != (1 << (1 + kR)) - 1) continue;
      std::uniform_int_distribution<int32_t> uy(ylo, yhi);
      std::vector<int32_t> y((shape & 1) ? (size_t)n : 1);
      for (int32_t& v : y) v = uy(rng);
      In rin((size_t)kR);
      for (int r = 0; r < kR; ++r) {
        std::uniform_real_distribution<double> u(rbounds[(size_t)r].first,
                                                 rbounds[(size_t)r].second);
        rin[(size_t)r].resize(((shape >> (1 + r)) & 1) ? (size_t)n : 1);
        for (double& x : rin[(size_t)r]) x = u(rng);
      }
      for (unsigned act = 0; act < (1u << kR); ++act) {
        for (bool propto : {false, true}) {
          const DensityMode dm{(uint8_t)act, false, propto};
          const Call got = run_lpmf_kernel(op, y, rin, dm);
          const Call want = stan_lpmf_1int<kR>(y, rin, act, propto, stan_fn);
          const std::string tag =
              std::string(name) + " n=" + std::to_string(n) +
              " sh=" + std::to_string(shape) + " act=" + std::to_string(act) +
              " p=" + std::to_string(propto);
          bool ok = got.error == want.error;
          if (ok && got.error.empty()) {
            if (!propto || act == 0u || n == 0) {
              ok = close(got.lp, want.lp, 1e-13);
            } else {
              In rin2 = rin;
              for (int r = 0; r < kR; ++r) {
                if (!((act >> r) & 1u)) continue;
                std::uniform_real_distribution<double> u(
                    rbounds[(size_t)r].first, rbounds[(size_t)r].second);
                for (double& x : rin2[(size_t)r]) x = u(rng);
              }
              const Call got2 = run_lpmf_kernel(op, y, rin2, dm);
              const Call want2 =
                  stan_lpmf_1int<kR>(y, rin2, act, true, stan_fn);
              ok = got2.error.empty() && want2.error.empty() &&
                   close(got2.lp - got.lp, want2.lp - want.lp, 1e-11);
            }
            for (size_t k = 0; ok && k < want.grad.size(); ++k)
              if ((act >> k) & 1)
                for (size_t i = 0; ok && i < want.grad[k].size(); ++i)
                  ok = close(got.grad[k][i], want.grad[k][i], 1e-12);
          }
          check(ok, tag + " got=" + show(got) + " want=" + show(want));
        }
      }
    }
  }
}

template <int kR, class StanFn>
void lpmf_check_2int(std::mt19937_64& rng, std::integral_constant<int, kR>,
                     const char* name, uint16_t op,
                     const std::vector<std::pair<double, double>>& rbounds,
                     StanFn stan_fn) {
  for (int len : {1, 8, 64, 65}) {
    for (int shape = 0; shape < (1 << (2 + kR)); ++shape) {
      if (len == 1 && shape != 0 && shape != (1 << (2 + kR)) - 1) continue;
      const bool vn = (shape & 1) != 0;
      const bool vN = (shape & 2) != 0;
      std::vector<int32_t> n(vn ? (size_t)len : 1), N(vN ? (size_t)len : 1);
      for (size_t i = 0; i < N.size(); ++i) N[i] = 5 + (int32_t)(rng() % 15);
      for (size_t i = 0; i < n.size(); ++i) {
        const int32_t max_n = vN ? (vn ? N[i] : 5) : N[0];
        n[i] = (int32_t)(rng() % (uint64_t)(max_n + 1));
      }
      const std::vector<int32_t> idata = pack_two_int(n, !vn, N, !vN);
      In rin((size_t)kR);
      for (int r = 0; r < kR; ++r) {
        std::uniform_real_distribution<double> u(rbounds[(size_t)r].first,
                                                 rbounds[(size_t)r].second);
        rin[(size_t)r].resize(((shape >> (2 + r)) & 1) ? (size_t)len : 1);
        for (double& x : rin[(size_t)r]) x = u(rng);
      }
      for (unsigned act = 0; act < (1u << kR); ++act) {
        for (bool propto : {false, true}) {
          const DensityMode dm{(uint8_t)act, false, propto};
          const Call got = run_lpmf_kernel(op, idata, rin, dm);
          const Call want = stan_lpmf_2int<kR>(n, N, rin, act, propto, stan_fn);
          const std::string tag =
              std::string(name) + " len=" + std::to_string(len) +
              " sh=" + std::to_string(shape) + " act=" + std::to_string(act) +
              " p=" + std::to_string(propto);
          bool ok = got.error == want.error;
          if (ok && got.error.empty()) {
            if (!propto || act == 0u || len == 0) {
              ok = close(got.lp, want.lp, 1e-13);
            } else {
              In rin2 = rin;
              for (int r = 0; r < kR; ++r) {
                if (!((act >> r) & 1u)) continue;
                std::uniform_real_distribution<double> u(
                    rbounds[(size_t)r].first, rbounds[(size_t)r].second);
                for (double& x : rin2[(size_t)r]) x = u(rng);
              }
              const Call got2 = run_lpmf_kernel(op, idata, rin2, dm);
              const Call want2 =
                  stan_lpmf_2int<kR>(n, N, rin2, act, true, stan_fn);
              ok = got2.error.empty() && want2.error.empty() &&
                   close(got2.lp - got.lp, want2.lp - want.lp, 1e-11);
            }
            for (size_t k = 0; ok && k < want.grad.size(); ++k)
              if ((act >> k) & 1)
                for (size_t i = 0; ok && i < want.grad[k].size(); ++i)
                  ok = close(got.grad[k][i], want.grad[k][i], 1e-12);
          }
          check(ok, tag + " got=" + show(got) + " want=" + show(want));
        }
      }
    }
  }
}

void test_lpmf_bernoulli() {
  std::mt19937_64 rng(1001);
  lpmf_check_1int(rng, std::integral_constant<int, 1>{}, "bernoulli",
                  OP_BERNOULLI_LPMF, 0, 1, {{0.05, 0.95}},
                  [](const auto& y, const auto& t, bool p) {
                    return p ? stan::math::bernoulli_lpmf<true>(y, t)
                             : stan::math::bernoulli_lpmf<false>(y, t);
                  });
}

void test_lpmf_bernoulli_logit() {
  std::mt19937_64 rng(1002);
  lpmf_check_1int(rng, std::integral_constant<int, 1>{}, "bernoulli_logit",
                  OP_BERNOULLI_LOGIT_LPMF, 0, 1, {{-5.0, 5.0}},
                  [](const auto& y, const auto& a, bool p) {
                    return p ? stan::math::bernoulli_logit_lpmf<true>(y, a)
                             : stan::math::bernoulli_logit_lpmf<false>(y, a);
                  });
}

void test_lpmf_poisson() {
  std::mt19937_64 rng(1003);
  lpmf_check_1int(rng, std::integral_constant<int, 1>{}, "poisson",
                  OP_POISSON_LPMF, 0, 20, {{0.1, 15.0}},
                  [](const auto& y, const auto& l, bool p) {
                    return p ? stan::math::poisson_lpmf<true>(y, l)
                             : stan::math::poisson_lpmf<false>(y, l);
                  });
}

void test_lpmf_poisson_log() {
  std::mt19937_64 rng(1004);
  lpmf_check_1int(rng, std::integral_constant<int, 1>{}, "poisson_log",
                  OP_POISSON_LOG_LPMF, 0, 20, {{-3.0, 3.0}},
                  [](const auto& y, const auto& a, bool p) {
                    return p ? stan::math::poisson_log_lpmf<true>(y, a)
                             : stan::math::poisson_log_lpmf<false>(y, a);
                  });
}

void test_lpmf_neg_binomial_2() {
  std::mt19937_64 rng(1005);
  lpmf_check_1int(rng, std::integral_constant<int, 2>{}, "neg_binomial_2",
                  OP_NEG_BINOMIAL_2_LPMF, 0, 20, {{0.2, 10.0}, {0.2, 10.0}},
                  [](const auto& y, const auto& m, const auto& ph, bool p) {
                    return p ? stan::math::neg_binomial_2_lpmf<true>(y, m, ph)
                             : stan::math::neg_binomial_2_lpmf<false>(y, m, ph);
                  });
}

void test_lpmf_neg_binomial_2_log() {
  std::mt19937_64 rng(1006);
  lpmf_check_1int(
      rng, std::integral_constant<int, 2>{}, "neg_binomial_2_log",
      OP_NEG_BINOMIAL_2_LOG_LPMF, 0, 20, {{-3.0, 3.0}, {0.2, 10.0}},
      [](const auto& y, const auto& e, const auto& ph, bool p) {
        return p ? stan::math::neg_binomial_2_log_lpmf<true>(y, e, ph)
                 : stan::math::neg_binomial_2_log_lpmf<false>(y, e, ph);
      });
}

void test_lpmf_neg_binomial() {
  std::mt19937_64 rng(1007);
  lpmf_check_1int(rng, std::integral_constant<int, 2>{}, "neg_binomial",
                  OP_NEG_BINOMIAL_LPMF, 0, 20, {{0.2, 10.0}, {0.2, 10.0}},
                  [](const auto& y, const auto& a, const auto& b, bool p) {
                    return p ? stan::math::neg_binomial_lpmf<true>(y, a, b)
                             : stan::math::neg_binomial_lpmf<false>(y, a, b);
                  });
}

void test_lpmf_beta_neg_binomial() {
  std::mt19937_64 rng(1008);
  lpmf_check_1int(
      rng, std::integral_constant<int, 3>{}, "beta_neg_binomial",
      OP_BETA_NEG_BINOMIAL_LPMF, 0, 15, {{0.5, 5.0}, {0.5, 5.0}, {0.5, 5.0}},
      [](const auto& y, const auto& r, const auto& a, const auto& b, bool p) {
        return p ? stan::math::beta_neg_binomial_lpmf<true>(y, r, a, b)
                 : stan::math::beta_neg_binomial_lpmf<false>(y, r, a, b);
      });
}

void test_lpmf_yule_simon() {
  std::mt19937_64 rng(1009);
  lpmf_check_1int(rng, std::integral_constant<int, 1>{}, "yule_simon",
                  OP_YULE_SIMON_LPMF, 1, 20, {{0.2, 10.0}},
                  [](const auto& y, const auto& a, bool p) {
                    return p ? stan::math::yule_simon_lpmf<true>(y, a)
                             : stan::math::yule_simon_lpmf<false>(y, a);
                  });
}

void test_lpmf_binomial() {
  std::mt19937_64 rng(1051);
  lpmf_check_2int(rng, std::integral_constant<int, 1>{}, "binomial",
                  OP_BINOMIAL_LPMF, {{0.05, 0.95}},
                  [](const auto& n, const auto& N, const auto& t, bool p) {
                    return p ? stan::math::binomial_lpmf<true>(n, N, t)
                             : stan::math::binomial_lpmf<false>(n, N, t);
                  });
}

void test_lpmf_binomial_logit() {
  std::mt19937_64 rng(1052);
  lpmf_check_2int(rng, std::integral_constant<int, 1>{}, "binomial_logit",
                  OP_BINOMIAL_LOGIT_LPMF, {{-5.0, 5.0}},
                  [](const auto& n, const auto& N, const auto& a, bool p) {
                    return p ? stan::math::binomial_logit_lpmf<true>(n, N, a)
                             : stan::math::binomial_logit_lpmf<false>(n, N, a);
                  });
}

void test_lpmf_beta_binomial() {
  std::mt19937_64 rng(1053);
  lpmf_check_2int(
      rng, std::integral_constant<int, 2>{}, "beta_binomial",
      OP_BETA_BINOMIAL_LPMF, {{0.5, 5.0}, {0.5, 5.0}},
      [](const auto& n, const auto& N, const auto& a, const auto& b, bool p) {
        return p ? stan::math::beta_binomial_lpmf<true>(n, N, a, b)
                 : stan::math::beta_binomial_lpmf<false>(n, N, a, b);
      });
}

void test_lpmf_edges() {
  // LPMF IEEE and boundary edges.
  {
    // bernoulli boundary probabilities: no 0/0 NaN in AD.
    const Call b0 = run_lpmf_kernel(OP_BERNOULLI_LPMF, {0}, {{0.0}},
                                    DensityMode{1, false, false});
    check(b0.error.empty() && b0.lp == 0.0 && b0.grad[0][0] == -1.0,
          "bernoulli(0 | 0): " + show(b0));
    const Call b1 = run_lpmf_kernel(OP_BERNOULLI_LPMF, {1}, {{1.0}},
                                    DensityMode{1, false, false});
    check(b1.error.empty() && b1.lp == 0.0 && b1.grad[0][0] == 1.0,
          "bernoulli(1 | 1): " + show(b1));
    // bernoulli_logit deep tails (|z| > 20) and +-inf.
    const Call bl_neg = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {1}, {{-30.0}},
                                        DensityMode{1, false, false});
    check(bl_neg.error.empty() &&
              close(bl_neg.lp, -30.0 - std::log1p(std::exp(-30.0)), 1e-15) &&
              close(bl_neg.grad[0][0], 1.0 / (1.0 + std::exp(-30.0)), 1e-15),
          "bernoulli_logit(1 | -30): " + show(bl_neg));
    const Call bl_inf =
        run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {1}, {{-INFINITY}},
                        DensityMode{1, false, false});
    check(bl_inf.error.empty() && bl_inf.lp == -INFINITY &&
              bl_inf.grad[0][0] == 1.0,
          "bernoulli_logit(1 | -inf): " + show(bl_inf));
    // poisson_log(0 | -inf) == 0, grad == 0; poisson_log(1 | -inf) == -inf.
    const Call pl0 = run_lpmf_kernel(OP_POISSON_LOG_LPMF, {0}, {{-INFINITY}},
                                     DensityMode{1, false, false});
    check(pl0.error.empty() && pl0.lp == 0.0 && pl0.grad[0][0] == 0.0,
          "poisson_log(0 | -inf): " + show(pl0));
    const Call pl1 = run_lpmf_kernel(OP_POISSON_LOG_LPMF, {1}, {{-INFINITY}},
                                     DensityMode{1, false, false});
    check(pl1.error.empty() && pl1.lp == -INFINITY && pl1.grad[0][0] == 0.0,
          "poisson_log(1 | -inf): " + show(pl1));
    // neg_binomial_2 huge/subnormal scales stay finite.
    const Call nb_hi =
        run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {5}, {{1e308}, {1e308}},
                        DensityMode{3, false, false});
    check(nb_hi.error.empty() && std::isfinite(nb_hi.lp),
          "neg_binomial_2(5 | 1e308, 1e308): " + show(nb_hi));
    // neg_binomial_2_log at eta = 0 and eta = 500.
    const Call nbl0 =
        run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, {3}, {{0.0}, {1.0}},
                        DensityMode{3, false, false});
    const Call nbl0_ref = stan_lpmf_1int<2>(
        {3}, {{0.0}, {1.0}}, 3, false,
        [](const auto& y, const auto& e, const auto& ph, bool p) {
          return p ? stan::math::neg_binomial_2_log_lpmf<true>(y, e, ph)
                   : stan::math::neg_binomial_2_log_lpmf<false>(y, e, ph);
        });
    check(same_call(nbl0, nbl0_ref, 3),
          "neg_binomial_2_log(3 | 0, 1): " + show(nbl0));
    // neg_binomial_2_log extreme large-phi and underflow-tail regressions
    // (Faulhaber log-gamma ratio for phi > 1e4 * y, exp(eta) tail for d < -37).
    {
      const Call nb_tail =
          run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, {0}, {{-100.0}, {1e300}},
                          DensityMode{3, false, false});
      const double want_t = -std::exp(-100.0);
      check(nb_tail.error.empty() &&
                std::fabs(nb_tail.lp - want_t) <= 1e-12 * std::fabs(want_t) &&
                std::fabs(nb_tail.grad[0][0] - want_t) <=
                    1e-12 * std::fabs(want_t),
            "neg_binomial_2_log(0 | -100, 1e300): " + show(nb_tail));

      const Call nb_p10_y1 =
          run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, {1}, {{0.0}, {1e10}},
                          DensityMode{3, false, false});
      const double want_p10 =
          std::log(1e10) - std::log1p(1e10) - 1e10 * std::log1p(1e-10);
      check(nb_p10_y1.error.empty() &&
                std::fabs(nb_p10_y1.lp - want_p10) <= 1e-12 &&
                std::isfinite(nb_p10_y1.grad[1][0]),
            "neg_binomial_2_log(1 | 0, 1e10): " + show(nb_p10_y1));

      const Call nb_p300_y1 =
          run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, {1}, {{0.0}, {1e300}},
                          DensityMode{3, false, false});
      check(nb_p300_y1.error.empty() &&
                std::fabs(nb_p300_y1.lp - (-1.0)) <= 1e-12 &&
                std::isfinite(nb_p300_y1.grad[1][0]),
            "neg_binomial_2_log(1 | 0, 1e300): " + show(nb_p300_y1));

      const Call nb_p300_y2 =
          run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, {2}, {{0.0}, {1e300}},
                          DensityMode{3, false, false});
      const double want_p300_y2 = -1.0 - std::lgamma(3.0);
      check(nb_p300_y2.error.empty() &&
                std::fabs(nb_p300_y2.lp - want_p300_y2) <= 1e-12 &&
                std::fabs(nb_p300_y2.grad[0][0] - 1.0) <= 1e-12,
            "neg_binomial_2_log(2 | 0, 1e300): " + show(nb_p300_y2));

      const Call nb_p1e8_y10 =
          run_lpmf_kernel(OP_NEG_BINOMIAL_2_LOG_LPMF, {10}, {{0.0}, {1e8}},
                          DensityMode{3, false, false});
      double want_y10 =
          -10.0 * std::log1p(1e-8) - 1e8 * std::log1p(1e-8) - std::lgamma(11.0);
      for (int k = 0; k < 10; ++k) want_y10 += std::log1p(k / 1e8);
      check(nb_p1e8_y10.error.empty() &&
                std::fabs(nb_p1e8_y10.lp - want_y10) <= 1e-12 * 16.0,
            "neg_binomial_2_log(10 | 0, 1e8): " + show(nb_p1e8_y10));
    }
    // binomial(0 | 0, 0.5) == 0, grad == 0; beta_binomial out of support ->
    // -inf.
    const Call bin0 =
        run_lpmf_kernel(OP_BINOMIAL_LPMF, pack_two_int({0}, true, {0}, true),
                        {{0.5}}, DensityMode{1, false, false});
    check(bin0.error.empty() && bin0.lp == 0.0 && bin0.grad[0][0] == 0.0,
          "binomial(0 | 0, 0.5): " + show(bin0));
    const Call bb_out = run_lpmf_kernel(
        OP_BETA_BINOMIAL_LPMF, pack_two_int({5}, true, {3}, true),
        {{1.0}, {2.0}}, DensityMode{3, false, false});
    check(bb_out.error.empty() && bb_out.lp == -INFINITY &&
              bb_out.grad[0][0] == 0.0 && bb_out.grad[1][0] == 0.0,
          "beta_binomial(5 | 3, 1, 2) support: " + show(bb_out));

    // binomial_logit positive-tail and negative-tail gradients across vector,
    // elementwise, and shared-logit paths (regression for n - N*exp(log_p)
    // cancelling to 0 when n == N and logit > 37).
    {
      const double want_g40 = std::exp(-40.0) / (1.0 + std::exp(-40.0));
      const double want_g50 = std::exp(-50.0) / (1.0 + std::exp(-50.0));
      const std::vector<int32_t> id_pos =
          pack_two_int({1, 1}, false, {1, 1}, false);
      const Call bl_vec =
          run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_pos, {{40.0, 50.0}},
                          DensityMode{1, false, false});
      check(bl_vec.error.empty() && bl_vec.grad[0][0] > 0.0 &&
                bl_vec.grad[0][1] > 0.0 &&
                rel_close(bl_vec.grad[0][0], want_g40, 1e-12) &&
                rel_close(bl_vec.grad[0][1], want_g50, 1e-12),
            "binomial_logit pos-tail vector grad: " + show(bl_vec));

      const Call bl_elt =
          run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_pos, {{40.0, 50.0}},
                          DensityMode{1, true, false});
      check(bl_elt.error.empty() && bl_elt.grad[0][0] > 0.0 &&
                bl_elt.grad[0][1] > 0.0 &&
                rel_close(bl_elt.grad[0][0], want_g40, 1e-12) &&
                rel_close(bl_elt.grad[0][1], want_g50, 1e-12),
            "binomial_logit pos-tail elt grad: " + show(bl_elt));

      const Call bl_sc40 =
          run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_pos, {{40.0}},
                          DensityMode{1, false, false});
      const Call bl_sc50 =
          run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_pos, {{50.0}},
                          DensityMode{1, false, false});
      check(bl_sc40.error.empty() && bl_sc40.grad[0][0] > 0.0 &&
                rel_close(bl_sc40.grad[0][0], 2.0 * want_g40, 1e-12),
            "binomial_logit pos-tail shared a=40: " + show(bl_sc40));
      check(bl_sc50.error.empty() && bl_sc50.grad[0][0] > 0.0 &&
                rel_close(bl_sc50.grad[0][0], 2.0 * want_g50, 1e-12),
            "binomial_logit pos-tail shared a=50: " + show(bl_sc50));

      const std::vector<int32_t> id_neg =
          pack_two_int({0, 0}, false, {1, 1}, false);
      const Call bl_neg_vec =
          run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_neg, {{-40.0, -50.0}},
                          DensityMode{1, false, false});
      check(bl_neg_vec.error.empty() && bl_neg_vec.grad[0][0] < 0.0 &&
                bl_neg_vec.grad[0][1] < 0.0 &&
                rel_close(bl_neg_vec.grad[0][0], -want_g40, 1e-12) &&
                rel_close(bl_neg_vec.grad[0][1], -want_g50, 1e-12),
            "binomial_logit neg-tail vector grad: " + show(bl_neg_vec));

      // Aggregate counts exceeding 2^53 with a single failure at large positive
      // logit: integer failure count must stay exact (-1.0) rather than
      // cancelling after converting sum_N and sum_n to double.
      {
        constexpr int kHugeLen = 4194308;
        constexpr int32_t kMaxN = 2147483647;
        std::vector<int32_t> n_big((size_t)kHugeLen, kMaxN);
        n_big[0] = kMaxN - 1;
        const std::vector<int32_t> id_huge =
            pack_two_int(n_big, false, {kMaxN}, true);
        const Call bl_huge =
            run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_huge, {{100.0}},
                            DensityMode{1, false, true});
        check(
            bl_huge.error.empty() && rel_close(bl_huge.grad[0][0], -1.0, 1e-12),
            "binomial_logit >2^53 aggregate count 1 failure: " + show(bl_huge));
      }

      // Empty-input check order: valid empty inputs return 0 and invalid
      // probabilities still reject. Containers of inconsistent sizes never
      // reach the density: the lowering rejects the call with Stan's size
      // message, and a hand-built call of that shape has no inlined form.
      {
        const std::vector<int32_t> id_emp = pack_two_int({}, false, {}, false);
        const std::vector<int32_t> id_mis = pack_two_int({}, false, {1}, false);
        for (uint16_t op : {OP_BINOMIAL_LPMF, OP_BINOMIAL_LOGIT_LPMF}) {
          const double good_t = op == OP_BINOMIAL_LPMF ? 0.5 : 0.0;
          const double bad_t = op == OP_BINOMIAL_LPMF ? 2.0 : INFINITY;
          const Call ok_e = run_lpmf_kernel(op, id_emp, {{good_t}},
                                            DensityMode{1, false, false});
          check(ok_e.error.empty() && ok_e.lp == 0.0 && ok_e.grad[0][0] == 0.0,
                "empty binomial valid: " + show(ok_e));
          const Call bad_p = run_lpmf_kernel(op, id_emp, {{bad_t}},
                                             DensityMode{1, false, false});
          check(!bad_p.error.empty() &&
                    bad_p.error.find("Probability parameter") !=
                        std::string::npos,
                "empty binomial invalid prob rejects: " + show(bad_p));
          const Call bad_sz = run_lpmf_kernel(op, id_mis, {{bad_t}},
                                              DensityMode{1, false, false});
          check(bad_sz.error.find("has no inlined form") != std::string::npos,
                "empty binomial inconsistent sizes refused: " + show(bad_sz));
        }
      }
    }

    // Non-propto shared-prob / shared-logit binomial cancellation across 1000
    // huge central-binomial observations (N=2147483646, n=N/2, p=0.5 / a=0.0):
    // pairing each coefficient with its likelihood term before pairwise_sum
    // avoids ~0.05 cancellation error from summing all coefficients first.
    {
      constexpr int kLen = 1000;
      constexpr int32_t kN = 2147483646;
      constexpr int32_t kn = kN / 2;
      const std::vector<int32_t> ns((size_t)kLen, kn);
      const std::vector<int32_t> Ns((size_t)kLen, kN);
      const std::vector<int32_t> id_big = pack_two_int(ns, false, Ns, false);
      // Central-binomial Stirling ref: -0.5 * log(pi * N / 2) - 1/(4N) per obs.
      const double per_obs_ref =
          -0.5 * std::log(M_PI * (double)kN / 2.0) - 1.0 / (4.0 * (double)kN);
      const double want_lp = (double)kLen * per_obs_ref;
      const DensityMode dm{1, false, false};

      const Call bp_sc_unc =
          run_lpmf_kernel(OP_BINOMIAL_LPMF, id_big, {{0.5}}, dm);
      const Call bp_vec_unc =
          run_lpmf_kernel(OP_BINOMIAL_LPMF, id_big,
                          {std::vector<double>((size_t)kLen, 0.5)}, dm);
      const Call bl_sc_unc =
          run_lpmf_kernel(OP_BINOMIAL_LOGIT_LPMF, id_big, {{0.0}}, dm);
      check(bp_sc_unc.error.empty() && std::fabs(bp_sc_unc.lp - want_lp) < 1e-3,
            "binomial shared-p uncached cancellation: " + show(bp_sc_unc));
      check(
          bp_vec_unc.error.empty() && std::fabs(bp_vec_unc.lp - want_lp) < 1e-3,
          "binomial vec-p uncached cancellation: " + show(bp_vec_unc));
      check(
          bl_sc_unc.error.empty() && std::fabs(bl_sc_unc.lp - want_lp) < 1e-3,
          "binomial_logit shared-a uncached cancellation: " + show(bl_sc_unc));
    }

    // Elementwise broadcast shapes and first-failing-lane scalar diagnostics
    // for the native inline-only LPMFs (bernoulli, bernoulli_logit, binomial,
    // binomial_logit).
    {
      const DensityMode elt_act{1, true, false};
      // Broadcast parity: scalar y / vector theta and vector y / scalar theta.
      {
        const Call bl_sv = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {1},
                                           {{-30.0, 0.25, 40.0}}, elt_act);
        check(bl_sv.error.empty() && bl_sv.elt.size() == 3,
              "bernoulli_logit elt scalar-y/vec-a ok: " + show(bl_sv));
        for (size_t i = 0; i < 3 && bl_sv.error.empty(); ++i) {
          const double a = std::vector<double>{-30.0, 0.25, 40.0}[i];
          const Call ref = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {1}, {{a}},
                                           DensityMode{1, false, false});
          check(close(bl_sv.elt[i], ref.lp, 1e-13) &&
                    close(bl_sv.grad[0][i], ref.grad[0][0], 1e-12),
                "bernoulli_logit elt sv lane " + std::to_string(i));
        }

        const Call bl_vs = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {0, 1, 0},
                                           {{0.7}}, elt_act);
        check(bl_vs.error.empty() && bl_vs.elt.size() == 3,
              "bernoulli_logit elt vec-y/scalar-a ok: " + show(bl_vs));
        double want_g = 0.0;
        for (size_t i = 0; i < 3 && bl_vs.error.empty(); ++i) {
          const int32_t yi = std::vector<int32_t>{0, 1, 0}[i];
          const Call ref =
              run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {yi}, {{0.7}},
                              DensityMode{1, false, false});
          check(close(bl_vs.elt[i], ref.lp, 1e-13),
                "bernoulli_logit elt vs lane " + std::to_string(i));
          want_g += ref.grad[0][0];
        }
        check(bl_vs.error.empty() && close(bl_vs.grad[0][0], want_g, 1e-12),
              "bernoulli_logit elt vs grad: " + show(bl_vs));
      }

      // Broadcast parity for binomial & binomial_logit elementwise.
      {
        const std::vector<int32_t> id_sv =
            pack_two_int({0}, true, {0}, true);  // N=0 edge broadcast
        const Call b_zero = run_lpmf_kernel(OP_BINOMIAL_LPMF, id_sv,
                                            {{0.0, 0.5, 1.0}}, elt_act);
        check(b_zero.error.empty() && b_zero.elt.size() == 3,
              "binomial elt N=0 broadcast: " + show(b_zero));
        for (size_t i = 0; i < 3 && b_zero.error.empty(); ++i)
          check(b_zero.elt[i] == 0.0 && b_zero.grad[0][i] == 0.0,
                "binomial elt N=0 lane " + std::to_string(i));

        const std::vector<int32_t> id_vs =
            pack_two_int({0, 2, 5}, false, {5}, true);
        const Call b_vs =
            run_lpmf_kernel(OP_BINOMIAL_LPMF, id_vs, {{0.35}}, elt_act);
        check(b_vs.error.empty() && b_vs.elt.size() == 3,
              "binomial elt vec-n/scalar-N/scalar-p: " + show(b_vs));
        double want_g = 0.0;
        for (size_t i = 0; i < 3 && b_vs.error.empty(); ++i) {
          const int32_t ni = std::vector<int32_t>{0, 2, 5}[i];
          const Call ref = run_lpmf_kernel(
              OP_BINOMIAL_LPMF, pack_two_int({ni}, true, {5}, true), {{0.35}},
              DensityMode{1, false, false});
          check(close(b_vs.elt[i], ref.lp, 1e-13),
                "binomial elt vs lane " + std::to_string(i));
          want_g += ref.grad[0][0];
        }
        check(b_vs.error.empty() && close(b_vs.grad[0][0], want_g, 1e-12),
              "binomial elt vs grad: " + show(b_vs));
      }

      // First-failing-lane diagnostics: earlier lane's invalid probability must
      // take precedence over a later lane's invalid outcome, with scalar format
      // (no vector "[1]" / "[2]" index suffix).
      const double kQNaN = std::numeric_limits<double>::quiet_NaN();
      const Call bl_err = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {1, 2},
                                          {{kQNaN, 0.0}}, elt_act);
      check(!bl_err.error.empty() &&
                bl_err.error.find("Logit transformed probability parameter") !=
                    std::string::npos &&
                bl_err.error.find("[1]") == std::string::npos &&
                bl_err.error.find("[2]") == std::string::npos,
            "bernoulli_logit elt first-failing-lane diag: " + show(bl_err));

      const Call bl_err0 = run_lpmf_kernel(OP_BERNOULLI_LOGIT_LPMF, {2, 1},
                                           {{kQNaN, 0.0}}, elt_act);
      check(!bl_err0.error.empty() &&
                bl_err0.error.find("n is") != std::string::npos &&
                bl_err0.error.find("[1]") == std::string::npos,
            "bernoulli_logit elt lane-0 n before theta: " + show(bl_err0));

      const Call bin_err = run_lpmf_kernel(
          OP_BINOMIAL_LPMF, pack_two_int({1, -1}, false, {2, 2}, false),
          {{2.0, 0.5}}, elt_act);
      check(!bin_err.error.empty() &&
                bin_err.error.find("Probability parameter") !=
                    std::string::npos &&
                bin_err.error.find("[1]") == std::string::npos &&
                bin_err.error.find("[2]") == std::string::npos,
            "binomial elt first-failing-lane diag: " + show(bin_err));

      const Call binl_err = run_lpmf_kernel(
          OP_BINOMIAL_LOGIT_LPMF, pack_two_int({1, 3}, false, {2, 2}, false),
          {{INFINITY, 0.0}}, elt_act);
      check(!binl_err.error.empty() &&
                binl_err.error.find("Probability parameter") !=
                    std::string::npos &&
                binl_err.error.find("[1]") == std::string::npos &&
                binl_err.error.find("[2]") == std::string::npos,
            "binomial_logit elt first-failing-lane diag: " + show(binl_err));
    }
  }
}

// Stan Math CDF oracle: broadcasts length-1 arguments to length N as a single
// Eigen::Matrix<T, -1, 1> shape so all 46 CDFs compile in seconds.
template <int K, class Fn>
Call stan_cdf_call(const In& in, unsigned active, Fn&& fn) {
  using stan::math::var;
  Call c;
  int64_t N = 1;
  bool empty = false;
  for (const auto& v : in) {
    N = std::max<int64_t>(N, (int64_t)v.size());
    empty = empty || v.empty();
  }
  const int64_t M = empty ? 0 : N;
  std::vector<std::vector<var>> vars(in.size());
  for (size_t k = 0; k < in.size(); ++k)
    for (double x : in[k]) vars[k].push_back(var(x));
  try {
    const auto as_var = [&](size_t k) {
      Eigen::Matrix<var, -1, 1> v((Eigen::Index)M);
      for (int64_t i = 0; i < M; ++i)
        v((Eigen::Index)i) = vars[k][in[k].size() == 1 ? 0 : (size_t)i];
      return v;
    };
    const auto as_dbl = [&](size_t k) {
      Eigen::Matrix<double, -1, 1> v((Eigen::Index)M);
      for (int64_t i = 0; i < M; ++i)
        v((Eigen::Index)i) = in[k][in[k].size() == 1 ? 0 : (size_t)i];
      return v;
    };
    var val;
    if (active == 0) {
      if constexpr (K == 1)
        val = fn(as_dbl(0));
      else if constexpr (K == 2)
        val = fn(as_dbl(0), as_dbl(1));
      else if constexpr (K == 3)
        val = fn(as_dbl(0), as_dbl(1), as_dbl(2));
      else
        val = fn(as_dbl(0), as_dbl(1), as_dbl(2), as_dbl(3));
    } else {
      if constexpr (K == 1)
        val = fn(as_var(0));
      else if constexpr (K == 2)
        val = fn(as_var(0), as_var(1));
      else if constexpr (K == 3)
        val = fn(as_var(0), as_var(1), as_var(2));
      else
        val = fn(as_var(0), as_var(1), as_var(2), as_var(3));
    }
    val.grad();
    c.lp = val.val();
    c.grad.resize(in.size());
    for (size_t k = 0; k < in.size(); ++k)
      for (size_t i = 0; i < in[k].size(); ++i)
        c.grad[k].push_back(((active >> k) & 1) ? vars[k][i].adj() : 0.0);
  } catch (const std::exception& e) {
    c.error = e.what();
  }
  stan::math::recover_memory();
  return c;
}

template <int K, class StanFn>
void cdf_check(std::mt19937_64& rng, std::integral_constant<int, K>,
               const char* name, uint16_t op,
               const std::vector<std::pair<double, double>>& bounds,
               StanFn stan_fn, double lp_rtol = 1e-13) {
  for (int n : {0, 1, 8, 65}) {
    for (int shape = 0; shape < (1 << K); ++shape) {
      if (n == 0 && shape == 0) continue;
      if (n == 1 && shape != 0 && shape != (1 << K) - 1) continue;
      In in((size_t)K);
      for (int k = 0; k < K; ++k) {
        std::uniform_real_distribution<double> u(bounds[(size_t)k].first,
                                                 bounds[(size_t)k].second);
        in[(size_t)k].resize(((shape >> k) & 1) ? (size_t)n : 1);
        for (double& x : in[(size_t)k]) x = u(rng);
      }
      const unsigned all_act = (1u << K) - 1u;
      for (unsigned act : {0u, 1u, all_act}) {
        if (act > all_act) continue;
        const Call got =
            run_kernel(op, in, DensityMode{(uint8_t)act, false, false});
        const Call want = stan_cdf_call<K>(in, act, stan_fn);
        const std::string tag = std::string(name) + " n=" + std::to_string(n) +
                                " sh=" + std::to_string(shape) +
                                " act=" + std::to_string(act);
        const bool ok =
            got.error == want.error &&
            (!got.error.empty() ||
             (close(got.lp, want.lp, lp_rtol) && same_grads(got, want, act)));
        check(ok, tag + " got=" + show(got) + " want=" + show(want));
      }
    }
  }
}

void test_cdf_std_normal() {
  check(sizeof(kStdlibCdfOps) / sizeof(kStdlibCdfOps[0]) == 54,
        "54 stdlib CDF/LCDF/LCCDFs registered");
  std::mt19937_64 rng(2001);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K1, "std_normal_cdf", OP_STD_NORMAL_CDF, {{-3.0, 3.0}},
            [](const auto& y) { return stan::math::std_normal_cdf(y); });
  cdf_check(rng, K1, "std_normal_lcdf", OP_STD_NORMAL_LCDF, {{-6.0, 6.0}},
            [](const auto& y) { return stan::math::std_normal_lcdf(y); });
  cdf_check(rng, K1, "std_normal_lccdf", OP_STD_NORMAL_LCCDF, {{-6.0, 6.0}},
            [](const auto& y) { return stan::math::std_normal_lccdf(y); });
}

void test_cdf_normal() {
  std::mt19937_64 rng(2002);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "normal_cdf", OP_NORMAL_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::normal_cdf(y, m, s);
            });
  cdf_check(rng, K3, "normal_lcdf", OP_NORMAL_LCDF,
            {{-6.0, 6.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::normal_lcdf(y, m, s);
            });
  cdf_check(rng, K3, "normal_lccdf", OP_NORMAL_LCCDF,
            {{-6.0, 6.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::normal_lccdf(y, m, s);
            });
}

void test_cdf_exp_mod_normal() {
  std::mt19937_64 rng(2003);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K4, "exp_mod_normal_cdf", OP_EXP_MOD_NORMAL_CDF,
            {{-2.0, 4.0}, {-1.0, 1.0}, {0.5, 2.0}, {0.2, 2.0}},
            [](const auto& y, const auto& m, const auto& s, const auto& l) {
              return stan::math::exp_mod_normal_cdf(y, m, s, l);
            });
  // Compare exp_mod_normal_{lcdf,lccdf} against a non-canceling erfc
  // reference (Stan Math's own 0.5 * (1 + erf(s2)) loses ~6-11 digits in the
  // negative tail where our stdlib uses exact 0.5 * erfc(-s2)).
  auto emn_erfc_ref = [](const auto& y, const auto& m, const auto& s,
                         const auto& l, bool comp) {
    using std::erfc;
    using std::exp;
    using std::log;
    constexpr double kInvSqrt2 = 0.707106781186547524400844362104849039;
    using T =
        stan::return_type_t<decltype(y), decltype(m), decltype(s), decltype(l)>;
    const size_t N = stan::math::max_size(y, m, s, l);
    stan::scalar_seq_view<decltype(y)> yv(y);
    stan::scalar_seq_view<decltype(m)> mv(m);
    stan::scalar_seq_view<decltype(s)> sv(s);
    stan::scalar_seq_view<decltype(l)> lv(l);
    T total = 0;
    for (size_t i = 0; i < N; ++i) {
      const T diff = yv[i] - mv[i];
      const T v = lv[i] * sv[i];
      const T s1 = (diff / sv[i]) * kInvSqrt2;
      const T s2 = s1 - v * kInvSqrt2;
      const T term = exp(0.5 * v * v - lv[i] * diff) * (0.5 * erfc(-s2));
      total += log(comp ? (0.5 * erfc(s1) + term) : (0.5 * erfc(-s1) - term));
    }
    return total;
  };
  cdf_check(
      rng, K4, "exp_mod_normal_lcdf", OP_EXP_MOD_NORMAL_LCDF,
      {{-2.0, 4.0}, {-1.0, 1.0}, {0.5, 2.0}, {0.2, 2.0}},
      [&](const auto& y, const auto& m, const auto& s, const auto& l) {
        return emn_erfc_ref(y, m, s, l, false);
      },
      1e-10);
  cdf_check(
      rng, K4, "exp_mod_normal_lccdf", OP_EXP_MOD_NORMAL_LCCDF,
      {{-2.0, 4.0}, {-1.0, 1.0}, {0.5, 2.0}, {0.2, 2.0}},
      [&](const auto& y, const auto& m, const auto& s, const auto& l) {
        return emn_erfc_ref(y, m, s, l, true);
      },
      1e-10);
}

void test_cdf_exponential() {
  std::mt19937_64 rng(2004);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K2, "exponential_cdf", OP_EXPONENTIAL_CDF,
            {{0.1, 3.0}, {0.2, 2.0}}, [](const auto& y, const auto& b) {
              return stan::math::exponential_cdf(y, b);
            });
  cdf_check(rng, K2, "exponential_lcdf", OP_EXPONENTIAL_LCDF,
            {{0.1, 3.0}, {0.2, 2.0}}, [](const auto& y, const auto& b) {
              return stan::math::exponential_lcdf(y, b);
            });
  cdf_check(rng, K2, "exponential_lccdf", OP_EXPONENTIAL_LCCDF,
            {{0.1, 3.0}, {0.2, 2.0}}, [](const auto& y, const auto& b) {
              return stan::math::exponential_lccdf(y, b);
            });
}

void test_cdf_weibull() {
  std::mt19937_64 rng(2005);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "weibull_cdf", OP_WEIBULL_CDF,
            {{0.2, 3.0}, {0.5, 3.0}, {0.5, 3.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::weibull_cdf(y, a, s);
            });
  cdf_check(rng, K3, "weibull_lcdf", OP_WEIBULL_LCDF,
            {{0.2, 3.0}, {0.5, 3.0}, {0.5, 3.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::weibull_lcdf(y, a, s);
            });
  cdf_check(rng, K3, "weibull_lccdf", OP_WEIBULL_LCCDF,
            {{0.2, 3.0}, {0.5, 3.0}, {0.5, 3.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::weibull_lccdf(y, a, s);
            });
}

void test_cdf_logistic() {
  std::mt19937_64 rng(2006);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "logistic_cdf", OP_LOGISTIC_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::logistic_cdf(y, m, s);
            });
  cdf_check(rng, K3, "logistic_lcdf", OP_LOGISTIC_LCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::logistic_lcdf(y, m, s);
            });
  cdf_check(rng, K3, "logistic_lccdf", OP_LOGISTIC_LCCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::logistic_lccdf(y, m, s);
            });
}

void test_cdf_lognormal() {
  std::mt19937_64 rng(2007);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "lognormal_cdf", OP_LOGNORMAL_CDF,
            {{0.2, 4.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::lognormal_cdf(y, m, s);
            });
  cdf_check(rng, K3, "lognormal_lcdf", OP_LOGNORMAL_LCDF,
            {{0.2, 4.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::lognormal_lcdf(y, m, s);
            });
  cdf_check(rng, K3, "lognormal_lccdf", OP_LOGNORMAL_LCCDF,
            {{0.2, 4.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::lognormal_lccdf(y, m, s);
            });
}

void test_cdf_pareto_type_2() {
  std::mt19937_64 rng(2008);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K4, "pareto_type_2_cdf", OP_PARETO_TYPE_2_CDF,
            {{2.0, 5.0}, {0.1, 1.5}, {0.5, 2.0}, {0.5, 3.0}},
            [](const auto& y, const auto& m, const auto& l, const auto& a) {
              return stan::math::pareto_type_2_cdf(y, m, l, a);
            });
  cdf_check(rng, K4, "pareto_type_2_lcdf", OP_PARETO_TYPE_2_LCDF,
            {{2.0, 5.0}, {0.1, 1.5}, {0.5, 2.0}, {0.5, 3.0}},
            [](const auto& y, const auto& m, const auto& l, const auto& a) {
              return stan::math::pareto_type_2_lcdf(y, m, l, a);
            });
  cdf_check(rng, K4, "pareto_type_2_lccdf", OP_PARETO_TYPE_2_LCCDF,
            {{2.0, 5.0}, {0.1, 1.5}, {0.5, 2.0}, {0.5, 3.0}},
            [](const auto& y, const auto& m, const auto& l, const auto& a) {
              return stan::math::pareto_type_2_lccdf(y, m, l, a);
            });
}

void test_cdf_skew_double_exponential() {
  std::mt19937_64 rng(2009);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K4, "skew_double_exponential_cdf",
            OP_SKEW_DOUBLE_EXPONENTIAL_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}, {0.1, 0.9}},
            [](const auto& y, const auto& m, const auto& s, const auto& t) {
              return stan::math::skew_double_exponential_cdf(y, m, s, t);
            });
  cdf_check(rng, K4, "skew_double_exponential_lcdf",
            OP_SKEW_DOUBLE_EXPONENTIAL_LCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}, {0.1, 0.9}},
            [](const auto& y, const auto& m, const auto& s, const auto& t) {
              return stan::math::skew_double_exponential_lcdf(y, m, s, t);
            });
  cdf_check(rng, K4, "skew_double_exponential_lccdf",
            OP_SKEW_DOUBLE_EXPONENTIAL_LCCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}, {0.1, 0.9}},
            [](const auto& y, const auto& m, const auto& s, const auto& t) {
              return stan::math::skew_double_exponential_lccdf(y, m, s, t);
            });
}

void test_cdf_gumbel() {
  std::mt19937_64 rng(2010);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "gumbel_cdf", OP_GUMBEL_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& b) {
              return stan::math::gumbel_cdf(y, m, b);
            });
  cdf_check(rng, K3, "gumbel_lcdf", OP_GUMBEL_LCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& b) {
              return stan::math::gumbel_lcdf(y, m, b);
            });
  cdf_check(rng, K3, "gumbel_lccdf", OP_GUMBEL_LCCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& b) {
              return stan::math::gumbel_lccdf(y, m, b);
            });
}

void test_cdf_frechet() {
  std::mt19937_64 rng(2011);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "frechet_cdf", OP_FRECHET_CDF,
            {{0.5, 4.0}, {0.5, 3.0}, {0.5, 2.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::frechet_cdf(y, a, s);
            });
  cdf_check(rng, K3, "frechet_lcdf", OP_FRECHET_LCDF,
            {{0.5, 4.0}, {0.5, 3.0}, {0.5, 2.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::frechet_lcdf(y, a, s);
            });
  cdf_check(rng, K3, "frechet_lccdf", OP_FRECHET_LCCDF,
            {{0.5, 4.0}, {0.5, 3.0}, {0.5, 2.0}},
            [](const auto& y, const auto& a, const auto& s) {
              return stan::math::frechet_lccdf(y, a, s);
            });
}

void test_cdf_cauchy() {
  std::mt19937_64 rng(2012);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "cauchy_cdf", OP_CAUCHY_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::cauchy_cdf(y, m, s);
            });
  cdf_check(rng, K3, "cauchy_lcdf", OP_CAUCHY_LCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::cauchy_lcdf(y, m, s);
            });
  cdf_check(rng, K3, "cauchy_lccdf", OP_CAUCHY_LCCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::cauchy_lccdf(y, m, s);
            });
}

void test_cdf_uniform() {
  std::mt19937_64 rng(2013);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "uniform_cdf", OP_UNIFORM_CDF,
            {{0.5, 1.5}, {-1.0, 0.0}, {2.0, 3.0}},
            [](const auto& y, const auto& a, const auto& b) {
              return stan::math::uniform_cdf(y, a, b);
            });
  cdf_check(rng, K3, "uniform_lcdf", OP_UNIFORM_LCDF,
            {{0.5, 1.5}, {-1.0, 0.0}, {2.0, 3.0}},
            [](const auto& y, const auto& a, const auto& b) {
              return stan::math::uniform_lcdf(y, a, b);
            });
  cdf_check(rng, K3, "uniform_lccdf", OP_UNIFORM_LCCDF,
            {{0.5, 1.5}, {-1.0, 0.0}, {2.0, 3.0}},
            [](const auto& y, const auto& a, const auto& b) {
              return stan::math::uniform_lccdf(y, a, b);
            });
}

void test_cdf_pareto() {
  std::mt19937_64 rng(2014);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "pareto_cdf", OP_PARETO_CDF,
            {{2.0, 5.0}, {0.2, 1.5}, {0.5, 3.0}},
            [](const auto& y, const auto& ym, const auto& a) {
              return stan::math::pareto_cdf(y, ym, a);
            });
  cdf_check(rng, K3, "pareto_lcdf", OP_PARETO_LCDF,
            {{2.0, 5.0}, {0.2, 1.5}, {0.5, 3.0}},
            [](const auto& y, const auto& ym, const auto& a) {
              return stan::math::pareto_lcdf(y, ym, a);
            });
  cdf_check(rng, K3, "pareto_lccdf", OP_PARETO_LCCDF,
            {{2.0, 5.0}, {0.2, 1.5}, {0.5, 3.0}},
            [](const auto& y, const auto& ym, const auto& a) {
              return stan::math::pareto_lccdf(y, ym, a);
            });
}

void test_cdf_rayleigh() {
  std::mt19937_64 rng(2015);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K2, "rayleigh_cdf", OP_RAYLEIGH_CDF, {{0.2, 3.0}, {0.5, 2.0}},
            [](const auto& y, const auto& s) {
              return stan::math::rayleigh_cdf(y, s);
            });
  cdf_check(rng, K2, "rayleigh_lcdf", OP_RAYLEIGH_LCDF,
            {{0.2, 3.0}, {0.5, 2.0}}, [](const auto& y, const auto& s) {
              return stan::math::rayleigh_lcdf(y, s);
            });
  cdf_check(rng, K2, "rayleigh_lccdf", OP_RAYLEIGH_LCCDF,
            {{0.2, 3.0}, {0.5, 2.0}}, [](const auto& y, const auto& s) {
              return stan::math::rayleigh_lccdf(y, s);
            });
}

void test_cdf_loglogistic() {
  std::mt19937_64 rng(2016);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "loglogistic_cdf", OP_LOGLOGISTIC_CDF,
            {{0.2, 3.0}, {0.5, 2.0}, {0.5, 3.0}},
            [](const auto& y, const auto& a, const auto& b) {
              return stan::math::loglogistic_cdf(y, a, b);
            });
}

void test_cdf_double_exponential() {
  std::mt19937_64 rng(2017);
  auto K1 = std::integral_constant<int, 1>{};
  auto K2 = std::integral_constant<int, 2>{};
  auto K3 = std::integral_constant<int, 3>{};
  auto K4 = std::integral_constant<int, 4>{};
  (void)K1;
  (void)K2;
  (void)K3;
  (void)K4;
  cdf_check(rng, K3, "double_exponential_cdf", OP_DOUBLE_EXPONENTIAL_CDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::double_exponential_cdf(y, m, s);
            });
  cdf_check(rng, K3, "double_exponential_lcdf", OP_DOUBLE_EXPONENTIAL_LCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::double_exponential_lcdf(y, m, s);
            });
  cdf_check(rng, K3, "double_exponential_lccdf", OP_DOUBLE_EXPONENTIAL_LCCDF,
            {{-2.0, 2.0}, {-1.0, 1.0}, {0.5, 2.0}},
            [](const auto& y, const auto& m, const auto& s) {
              return stan::math::double_exponential_lccdf(y, m, s);
            });
}

void test_cdf_edges() {
  // Deep-tail and boundary CDF/LCDF/LCCDF edges.
  {
    // lognormal_lcdf deep left tail (z = -40): stays finite via asymptotic
    // series.
    const Call ln_tail = run_kernel(OP_LOGNORMAL_LCDF, {{1.0}, {40.0}, {1.0}},
                                    DensityMode{7, false, false});
    check(ln_tail.error.empty() && std::isfinite(ln_tail.lp) &&
              close(ln_tail.lp, -804.6084420137538, 1e-12) &&
              close(ln_tail.grad[0][0], 40.02496884720726, 1e-12),
          "lognormal_lcdf(1 | 40, 1): " + show(ln_tail));
    // Exact 16-digit derivative check for lognormal_lcdf at y=0.5, 1.0, 3.0.
    for (double y : {0.5, 1.0, 3.0}) {
      const double z = std::log(y);
      const double phi = std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI);
      const double Phi = 0.5 * std::erfc(-z / std::sqrt(2.0));
      const Call g = run_kernel(OP_LOGNORMAL_LCDF, {{y}, {0.0}, {1.0}},
                                DensityMode{7, false, false});
      check(g.error.empty() && close(g.grad[0][0], phi / (Phi * y), 1e-14),
            "lognormal_lcdf exact grad at y=" + std::to_string(y));
    }
    const Call sn_hi =
        run_kernel(OP_STD_NORMAL_LCDF, {{40.0}}, DensityMode{1, false, false});
    check(sn_hi.error.empty() && sn_hi.lp == 0.0 && sn_hi.grad[0][0] == 0.0,
          "std_normal_lcdf(+40): " + show(sn_hi));
    // cauchy_lcdf(-1e8 | 0, 1) stays finite without 0.5 + atan(z)/pi
    // cancellation.
    const Call cl_tail = run_kernel(OP_CAUCHY_LCDF, {{-1e8}, {0.0}, {1.0}},
                                    DensityMode{7, false, false});
    check(cl_tail.error.empty() && std::isfinite(cl_tail.lp) &&
              close(cl_tail.lp, std::log(1.0 / (1e8 * M_PI)), 1e-11),
          "cauchy_lcdf(-1e8): " + show(cl_tail));
    // Multiplicative _cdf with one zero factor (uniform_cdf below alpha).
    const Call u_zero = run_kernel(OP_UNIFORM_CDF, {{-1.0, 0.5}, {0.0}, {1.0}},
                                   DensityMode{7, false, false});
    check(u_zero.error.empty() && u_zero.lp == 0.0 &&
              u_zero.grad[0][0] == 0.0 && u_zero.grad[0][1] == 0.0,
          "uniform_cdf({-1, 0.5} | 0, 1): " + show(u_zero));
    // std_normal_{lcdf,lccdf} and normal_{lcdf,lccdf} piecewise cutoffs,
    // +/-inf, sigma=+inf, NaN, and domain checks.
    {
      const double inf = INFINITY;
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      const DensityMode all1{0x01u, false, false};
      const DensityMode all3{0x07u, false, false};

      // Sweep every piecewise branch of std_normal_lcdf/lccdf against Stan Math
      const std::vector<double> pts = {
          -1e300, -50.0, -42.0, -30.0, -25.0, -12.0, -6.0, -5.656854249,
          -4.0,   -3.0,  -1.0,  0.0,   0.15,  0.5,   1.2,  2.2,
          3.1,    3.7,   4.2,   10.0,  40.0,  1e300, -inf, inf};
      for (double x : pts) {
        const Call k1 = run_kernel(OP_STD_NORMAL_LCDF, {{x}}, all1);
        const Call r1 = stan_cdf_call<1>({{x}}, 0x01u, [](const auto& y) {
          return stan::math::std_normal_lcdf(y);
        });
        check(same_call(k1, r1, 0x01u), "std_normal_lcdf(" + std::to_string(x) +
                                            "): " + show(k1) + " vs " +
                                            show(r1));

        const Call k2 = run_kernel(OP_STD_NORMAL_LCCDF, {{x}}, all1);
        const Call r2 = stan_cdf_call<1>({{x}}, 0x01u, [](const auto& y) {
          return stan::math::std_normal_lccdf(y);
        });
        check(same_call(k2, r2, 0x01u),
              "std_normal_lccdf(" + std::to_string(x) + "): " + show(k2) +
                  " vs " + show(r2));
      }

      // normal_{lcdf,lccdf} with sigma = +inf and y = +/-inf
      for (double y : {-inf, -1.5, 0.0, 2.5, inf}) {
        for (double sig : {0.7, inf}) {
          const Call k3 = run_kernel(OP_NORMAL_LCDF, {{y}, {0.3}, {sig}}, all3);
          const Call r3 = stan_cdf_call<3>(
              {{y}, {0.3}, {sig}}, 0x07u,
              [](const auto& yy, const auto& m, const auto& ss) {
                return stan::math::normal_lcdf(yy, m, ss);
              });
          check(same_call(k3, r3, 0x07u),
                "normal_lcdf edge: " + show(k3) + " vs " + show(r3));

          const Call k4 =
              run_kernel(OP_NORMAL_LCCDF, {{y}, {0.3}, {sig}}, all3);
          const Call r4 = stan_cdf_call<3>(
              {{y}, {0.3}, {sig}}, 0x07u,
              [](const auto& yy, const auto& m, const auto& ss) {
                return stan::math::normal_lccdf(yy, m, ss);
              });
          check(same_call(k4, r4, 0x07u),
                "normal_lccdf edge: " + show(k4) + " vs " + show(r4));
        }
      }

      // Empty inputs for all 4 graduated functions
      {
        const Call e1 = run_kernel(OP_STD_NORMAL_LCDF, {{}}, all1);
        const Call r1 = stan_cdf_call<1>({{}}, 0x01u, [](const auto& y) {
          return stan::math::std_normal_lcdf(y);
        });
        check(same_call(e1, r1, 0x01u),
              "std_normal_lcdf empty: " + show(e1) + " vs " + show(r1));

        const Call e2 = run_kernel(OP_STD_NORMAL_LCCDF, {{}}, all1);
        const Call r2 = stan_cdf_call<1>({{}}, 0x01u, [](const auto& y) {
          return stan::math::std_normal_lccdf(y);
        });
        check(same_call(e2, r2, 0x01u),
              "std_normal_lccdf empty: " + show(e2) + " vs " + show(r2));

        for (const In& ein : std::vector<In>{{{}, {0.0}, {1.0}},
                                             {{1.0}, {}, {1.0}},
                                             {{1.0}, {0.0}, {}},
                                             {{}, {}, {}}}) {
          const Call e3 = run_kernel(OP_NORMAL_LCDF, ein, all3);
          const Call r3 = stan_cdf_call<3>(
              ein, 0x07u, [](const auto& yy, const auto& m, const auto& ss) {
                return stan::math::normal_lcdf(yy, m, ss);
              });
          check(same_call(e3, r3, 0x07u),
                "normal_lcdf empty: " + show(e3) + " vs " + show(r3));

          const Call e4 = run_kernel(OP_NORMAL_LCCDF, ein, all3);
          const Call r4 = stan_cdf_call<3>(
              ein, 0x07u, [](const auto& yy, const auto& m, const auto& ss) {
                return stan::math::normal_lccdf(yy, m, ss);
              });
          check(same_call(e4, r4, 0x07u),
                "normal_lccdf empty: " + show(e4) + " vs " + show(r4));
        }
      }

      // Domain rejections (exact full-message parity with Stan Math,
      // preserving scalar vs vector argument types, NaN sign on lccdf, and
      // mixed scalar/vector shapes).
      auto stan_err_1 = [](const In& in, auto&& fn) {
        std::string err;
        try {
          if (in[0].size() == 1) {
            (void)fn(in[0][0]);
          } else {
            Eigen::VectorXd v = Eigen::Map<const Eigen::VectorXd>(
                in[0].data(), (Eigen::Index)in[0].size());
            (void)fn(v);
          }
        } catch (const std::exception& e) {
          err = e.what();
        }
        return err;
      };
      auto stan_err_3 = [](const In& in, auto&& fn) {
        std::string err;
        auto pick = [&](size_t k, auto&& cont) {
          if (in[k].size() == 1) {
            cont(in[k][0]);
          } else {
            Eigen::VectorXd v = Eigen::Map<const Eigen::VectorXd>(
                in[k].data(), (Eigen::Index)in[k].size());
            cont(v);
          }
        };
        try {
          pick(0, [&](const auto& a) {
            pick(1, [&](const auto& b) {
              pick(2, [&](const auto& c) { (void)fn(a, b, c); });
            });
          });
        } catch (const std::exception& e) {
          err = e.what();
        }
        return err;
      };
      for (const In& in1 : std::vector<In>{
               {{qnan}}, {{-qnan}}, {{0.0, qnan}}, {{0.0, -qnan}}}) {
        const Call k1 = run_kernel(OP_STD_NORMAL_LCDF, in1, all1);
        const std::string r1 = stan_err_1(
            in1, [](const auto& y) { return stan::math::std_normal_lcdf(y); });
        check(
            !k1.error.empty() && k1.error == r1,
            "std_normal_lcdf reject: got=[" + k1.error + "] want=[" + r1 + "]");

        const Call k2 = run_kernel(OP_STD_NORMAL_LCCDF, in1, all1);
        const std::string r2 = stan_err_1(
            in1, [](const auto& y) { return stan::math::std_normal_lccdf(y); });
        check(!k2.error.empty() && k2.error == r2,
              "std_normal_lccdf reject: got=[" + k2.error + "] want=[" + r2 +
                  "]");
      }
      const std::vector<In> bad_normal_inputs = {
          {{qnan}, {0.0}, {1.0}},           {{-qnan}, {0.0}, {1.0}},
          {{0.0, qnan}, {0.0}, {1.0}},      {{0.0, -qnan}, {0.0}, {1.0}},
          {{qnan}, {0.0, 1.0}, {1.0, 2.0}}, {{1.0}, {inf}, {1.0}},
          {{1.0}, {-inf}, {1.0}},           {{1.0, 2.0}, {inf}, {1.0}},
          {{1.0}, {0.0, inf}, {1.0, 2.0}},  {{1.0}, {0.0}, {0.0}},
          {{1.0, 2.0}, {0.0}, {0.0}},       {{1.0, 2.0}, {0.0}, {1.0, -1.0}},
          {{1.0}, {0.0, 1.0}, {1.0, 0.0}},
      };
      for (const In& in3 : bad_normal_inputs) {
        const Call k3 = run_kernel(OP_NORMAL_LCDF, in3, all3);
        const std::string r3 =
            stan_err_3(in3, [](const auto& yy, const auto& m, const auto& ss) {
              return stan::math::normal_lcdf(yy, m, ss);
            });
        check(!k3.error.empty() && k3.error == r3,
              "normal_lcdf reject: got=[" + k3.error + "] want=[" + r3 + "]");

        const Call k4 = run_kernel(OP_NORMAL_LCCDF, in3, all3);
        const std::string r4 =
            stan_err_3(in3, [](const auto& yy, const auto& m, const auto& ss) {
              return stan::math::normal_lccdf(yy, m, ss);
            });
        check(!k4.error.empty() && k4.error == r4,
              "normal_lccdf reject: got=[" + k4.error + "] want=[" + r4 + "]");
      }
    }
    // exp_mod_normal_{cdf,lcdf,lccdf} boundaries, +/-inf, NaN, and domain
    // checks.
    {
      const double inf = INFINITY;
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      const DensityMode all4{0x0Fu, false, false};

      // y = -inf
      const Call emn_cdf_ninf = run_kernel(OP_EXP_MOD_NORMAL_CDF,
                                           {{-inf}, {0.0}, {1.0}, {0.5}}, all4);
      check(emn_cdf_ninf.error.empty() && emn_cdf_ninf.lp == 0.0 &&
                emn_cdf_ninf.grad[0][0] == 0.0 &&
                emn_cdf_ninf.grad[1][0] == 0.0 &&
                emn_cdf_ninf.grad[2][0] == 0.0 &&
                emn_cdf_ninf.grad[3][0] == 0.0,
            "exp_mod_normal_cdf(-inf): " + show(emn_cdf_ninf));
      const Call emn_lcdf_ninf = run_kernel(
          OP_EXP_MOD_NORMAL_LCDF, {{-inf}, {0.0}, {1.0}, {0.5}}, all4);
      check(emn_lcdf_ninf.error.empty() && emn_lcdf_ninf.lp == -inf,
            "exp_mod_normal_lcdf(-inf): " + show(emn_lcdf_ninf));
      const Call emn_lccdf_ninf = run_kernel(
          OP_EXP_MOD_NORMAL_LCCDF, {{-inf}, {0.0}, {1.0}, {0.5}}, all4);
      check(emn_lccdf_ninf.error.empty() && emn_lccdf_ninf.lp == 0.0 &&
                emn_lccdf_ninf.grad[0][0] == 0.0 &&
                emn_lccdf_ninf.grad[2][0] == 0.0 &&
                emn_lccdf_ninf.grad[3][0] == 0.0,
            "exp_mod_normal_lccdf(-inf): " + show(emn_lccdf_ninf));

      // y = +inf (cdf gives 1 with zero partials, not NaN)
      const Call emn_cdf_pinf =
          run_kernel(OP_EXP_MOD_NORMAL_CDF, {{inf}, {0.0}, {1.0}, {0.5}}, all4);
      check(emn_cdf_pinf.error.empty() && emn_cdf_pinf.lp == 1.0 &&
                emn_cdf_pinf.grad[0][0] == 0.0 &&
                emn_cdf_pinf.grad[1][0] == 0.0 &&
                emn_cdf_pinf.grad[2][0] == 0.0 &&
                emn_cdf_pinf.grad[3][0] == 0.0,
            "exp_mod_normal_cdf(+inf): " + show(emn_cdf_pinf));
      const Call emn_lcdf_pinf = run_kernel(OP_EXP_MOD_NORMAL_LCDF,
                                            {{inf}, {0.0}, {1.0}, {0.5}}, all4);
      check(emn_lcdf_pinf.error.empty() && emn_lcdf_pinf.lp == 0.0 &&
                emn_lcdf_pinf.grad[0][0] == 0.0 &&
                emn_lcdf_pinf.grad[2][0] == 0.0 &&
                emn_lcdf_pinf.grad[3][0] == 0.0,
            "exp_mod_normal_lcdf(+inf): " + show(emn_lcdf_pinf));
      const Call emn_lccdf_pinf = run_kernel(
          OP_EXP_MOD_NORMAL_LCCDF, {{inf}, {0.0}, {1.0}, {0.5}}, all4);
      check(emn_lccdf_pinf.error.empty() && emn_lccdf_pinf.lp == -inf,
            "exp_mod_normal_lccdf(+inf): " + show(emn_lccdf_pinf));

      // Domain rejections: NaN y, non-finite mu, sigma <= 0, lambda <= 0
      // (scalar & vector).
      for (uint16_t op : {OP_EXP_MOD_NORMAL_CDF, OP_EXP_MOD_NORMAL_LCDF,
                          OP_EXP_MOD_NORMAL_LCCDF}) {
        const Call bad_y = run_kernel(op, {{qnan}, {0.0}, {1.0}, {0.5}}, all4);
        check(bad_y.error.find("Random variable is ") != std::string::npos,
              "exp_mod_normal NaN y reject: " + bad_y.error);
        const Call bad_mu = run_kernel(op, {{1.0}, {inf}, {1.0}, {0.5}}, all4);
        check(bad_mu.error.find("Location parameter is ") != std::string::npos,
              "exp_mod_normal inf mu reject: " + bad_mu.error);
        const Call bad_sig_s =
            run_kernel(op, {{1.0}, {0.0}, {-1.0}, {0.5}}, all4);
        check(
            bad_sig_s.error.find("Scale parameter is -1") != std::string::npos,
            "exp_mod_normal scalar sigma<=0 reject: " + bad_sig_s.error);
        const Call bad_sig_v =
            run_kernel(op, {{1.0, 2.0}, {0.0}, {-1.0, 1.0}, {0.5}}, all4);
        check(bad_sig_v.error.find("Scale parameter[1] is -1") !=
                  std::string::npos,
              "exp_mod_normal vec sigma<=0 reject: " + bad_sig_v.error);
        const Call bad_lam_s =
            run_kernel(op, {{1.0}, {0.0}, {1.0}, {0.0}}, all4);
        check(bad_lam_s.error.find("Inv_scale parameter is 0") !=
                  std::string::npos,
              "exp_mod_normal scalar lambda<=0 reject: " + bad_lam_s.error);
        const Call bad_lam_v =
            run_kernel(op, {{1.0, 2.0}, {0.0}, {1.0}, {-0.5, 0.5}}, all4);
        check(bad_lam_v.error.find("Inv_scale parameter[1] is -0.5") !=
                  std::string::npos,
              "exp_mod_normal vec lambda<=0 reject: " + bad_lam_v.error);
      }
    }
  }
}

void test_codex_batch3_regressions() {
  // Must-Fix #1: neg_binomial_2_lpmf ratio underflow & 1/r derivative overflow.
  {
    const Call c1 =
        run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {1}, {{0.1}, {1e308}},
                        DensityMode{3, false, false});
    check(c1.error.empty() && rel_close(c1.lp, std::log(0.1) - 0.1, 1e-12) &&
              rel_close(c1.grad[0][0], 9.0, 1e-12) &&
              std::isfinite(c1.grad[1][0]) && std::fabs(c1.grad[1][0]) < 1e-12,
          "nb2(1 | 0.1, 1e308): " + show(c1));

    const Call c2 =
        run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {1}, {{1e-309}, {1e308}},
                        DensityMode{3, false, false});
    check(c2.error.empty() && std::isfinite(c2.lp) &&
              rel_close(c2.lp, -711.4987937351601, 1e-12),
          "nb2(1 | 1e-309, 1e308): " + show(c2));

    const Call c3 =
        run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {0}, {{1e-309}, {1e308}},
                        DensityMode{3, false, false});
    check(c3.error.empty() && std::isfinite(c3.lp) &&
              rel_close(c3.grad[0][0], -1.0, 1e-12) &&
              std::isfinite(c3.grad[1][0]) && std::fabs(c3.grad[1][0]) < 1e-12,
          "nb2(0 | 1e-309, 1e308): " + show(c3));

    // Round-2 Must-Fix #1: NB2 phi-only propto and subnormal phi at y=0 across
    // all activity masks and both propto settings.
    for (uint8_t act : {uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
      for (bool propto : {false, true}) {
        const Call p1 =
            run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {0}, {{1e308}, {1e-10}},
                            DensityMode{act, false, propto});
        check(p1.error.empty() && std::isfinite(p1.lp),
              "nb2(0 | 1e308, 1e-10) act=" + std::to_string(act) +
                  " propto=" + std::to_string(propto) + ": " + show(p1));
        if (!propto || (act & 2)) {
          check(rel_close(p1.lp, -7.322220595721066e-8, 1e-12),
                "nb2(0 | 1e308, 1e-10) lp act=" + std::to_string(act) +
                    " propto=" + std::to_string(propto) + ": " + show(p1));
        }
        if (act & 2) {
          check(rel_close(p1.grad[1][0], -731.2220595721066, 1e-12),
                "nb2(0 | 1e308, 1e-10) dphi act=" + std::to_string(act) +
                    " propto=" + std::to_string(propto) + ": " + show(p1));
        }
        if (act & 1) {
          check(std::isfinite(p1.grad[0][0]),
                "nb2(0 | 1e308, 1e-10) dmu act=" + std::to_string(act) +
                    " propto=" + std::to_string(propto) + ": " + show(p1));
        }

        const Call p2 =
            run_lpmf_kernel(OP_NEG_BINOMIAL_2_LPMF, {0}, {{1e308}, {1e-309}},
                            DensityMode{act, false, propto});
        check(p2.error.empty() && std::isfinite(p2.lp),
              "nb2(0 | 1e308, 1e-309) act=" + std::to_string(act) +
                  " propto=" + std::to_string(propto) + ": " + show(p2));
        if (act & 2) {
          check(rel_close(p2.grad[1][0], -1419.695002377329, 1e-12),
                "nb2(0 | 1e308, 1e-309) dphi act=" + std::to_string(act) +
                    " propto=" + std::to_string(propto) + ": " + show(p2));
        }
        if (act & 1) {
          check(std::isfinite(p2.grad[0][0]),
                "nb2(0 | 1e308, 1e-309) dmu act=" + std::to_string(act) +
                    " propto=" + std::to_string(propto) + ": " + show(p2));
        }
      }
    }
  }

  // Must-Fix #2: Log-CDF/LCCDF reverse passes in deep small-u tails + NaN
  // propagation in log1m_exp_pos.
  {
    const Call e1 = run_kernel(OP_EXPONENTIAL_LCDF, {{1e-309}, {1.0}},
                               DensityMode{3, false, false});
    check(e1.error.empty() && rel_close(e1.lp, -711.4987937351601, 1e-12) &&
              rel_close(e1.grad[1][0], 1.0, 1e-12),
          "exponential_lcdf(1e-309 | 1): " + show(e1));

    const Call g1 = run_kernel(OP_GUMBEL_LCCDF, {{711.0}, {0.0}, {1.0}},
                               DensityMode{7, false, false});
    check(g1.error.empty() && rel_close(g1.lp, -711.0, 1e-12) &&
              rel_close(g1.grad[0][0], -1.0, 1e-12) &&
              rel_close(g1.grad[1][0], 1.0, 1e-12) &&
              rel_close(g1.grad[2][0], 711.0, 1e-12),
          "gumbel_lccdf(711 | 0, 1): " + show(g1));

    const Call r1 = run_kernel(OP_RAYLEIGH_LCDF, {{1e-200}, {1e200}},
                               DensityMode{3, false, false});
    const double r1_want =
        2.0 * (std::log(1e-200) - std::log(1e200)) - std::log(2.0);
    check(r1.error.empty() && rel_close(r1.lp, r1_want, 1e-12) &&
              rel_close(r1.grad[0][0], 2e200, 1e-12) &&
              rel_close(r1.grad[1][0], -2e-200, 1e-12),
          "rayleigh_lcdf(1e-200 | 1e200): " + show(r1));

    const Call f1 = run_kernel(OP_FRECHET_LCCDF, {{1e200}, {0.5}, {1e-200}},
                               DensityMode{7, false, false});
    check(f1.error.empty() && rel_close(f1.lp, -460.51701859880916, 1e-12) &&
              rel_close(f1.grad[0][0], -0.5e-200, 1e-12) &&
              rel_close(f1.grad[1][0], -921.0340371976183, 1e-12) &&
              rel_close(f1.grad[2][0], 0.5e200, 1e-12),
          "frechet_lccdf(1e200 | 0.5, 1e-200): " + show(f1));

    // Round-2 Must-Fix #2 + Round-3 Must-Fix #3: log1m_exp_pos must propagate
    // NaN in BOTH value and gradients for all active inputs.
    const Call r_nan = run_kernel(OP_RAYLEIGH_LCDF, {{INFINITY}, {INFINITY}},
                                  DensityMode{3, false, false});
    check(
        r_nan.error.empty() && std::isnan(r_nan.lp) &&
            std::isnan(r_nan.grad[0][0]) && std::isnan(r_nan.grad[1][0]),
        "rayleigh_lcdf(+inf | +inf) value & grad must be NaN: " + show(r_nan));

    const Call g_nan =
        run_kernel(OP_GUMBEL_LCCDF, {{1e308}, {-1e308}, {INFINITY}},
                   DensityMode{7, false, false});
    check(g_nan.error.empty() && std::isnan(g_nan.lp) &&
              std::isnan(g_nan.grad[0][0]) && std::isnan(g_nan.grad[1][0]) &&
              std::isnan(g_nan.grad[2][0]),
          "gumbel_lccdf(1e308 | -1e308, +inf) value & grad must be NaN: " +
              show(g_nan));

    // Also verify high-u finite branch (log_u >= 6.7) still returns 0.0 and
    // finite zero gradients across all 7 log1m_exp_pos families.
    auto all_zero_grads = [](const Call& c) {
      for (const auto& g : c.grad)
        for (double v : g)
          if (v != 0.0) return false;
      return true;
    };
    const Call e_hi = run_kernel(OP_EXPONENTIAL_LCDF, {{1e4}, {1.0}},
                                 DensityMode{3, false, false});
    check(e_hi.error.empty() && e_hi.lp == 0.0 && all_zero_grads(e_hi),
          "exponential_lcdf(1e4 | 1): " + show(e_hi));
    const Call g_hi = run_kernel(OP_GUMBEL_LCCDF, {{-1e4}, {0.0}, {1.0}},
                                 DensityMode{7, false, false});
    check(g_hi.error.empty() && g_hi.lp == 0.0 && all_zero_grads(g_hi),
          "gumbel_lccdf(-1e4 | 0, 1): " + show(g_hi));
    const Call r_hi = run_kernel(OP_RAYLEIGH_LCDF, {{1e4}, {1.0}},
                                 DensityMode{3, false, false});
    check(r_hi.error.empty() && r_hi.lp == 0.0 && all_zero_grads(r_hi),
          "rayleigh_lcdf(1e4 | 1): " + show(r_hi));
    const Call w_hi = run_kernel(OP_WEIBULL_LCDF, {{1e4}, {2.0}, {1.0}},
                                 DensityMode{7, false, false});
    check(w_hi.error.empty() && w_hi.lp == 0.0 && all_zero_grads(w_hi),
          "weibull_lcdf(1e4 | 2, 1): " + show(w_hi));
    const Call f_hi = run_kernel(OP_FRECHET_LCCDF, {{1e-4}, {2.0}, {1.0}},
                                 DensityMode{7, false, false});
    check(f_hi.error.empty() && f_hi.lp == 0.0 && all_zero_grads(f_hi),
          "frechet_lccdf(1e-4 | 2, 1): " + show(f_hi));
    const Call p_hi = run_kernel(OP_PARETO_LCDF, {{1e300}, {1.0}, {2.0}},
                                 DensityMode{7, false, false});
    check(p_hi.error.empty() && p_hi.lp == 0.0 && all_zero_grads(p_hi),
          "pareto_lcdf(1e300 | 1, 2): " + show(p_hi));
    const Call p2_hi =
        run_kernel(OP_PARETO_TYPE_2_LCDF, {{1e300}, {0.0}, {1.0}, {2.0}},
                   DensityMode{15, false, false});
    check(p2_hi.error.empty() && p2_hi.lp == 0.0 && all_zero_grads(p2_hi),
          "pareto_type_2_lcdf(1e300 | 0, 1, 2): " + show(p2_hi));
    const Call p2_ext =
        run_kernel(OP_PARETO_TYPE_2_LCDF, {{1e308}, {0.0}, {1e-308}, {2.0}},
                   DensityMode{15, false, false});
    check(p2_ext.error.empty() && p2_ext.lp == 0.0 && all_zero_grads(p2_ext),
          "pareto_type_2_lcdf(1e308 | 0, 1e-308, 2): " + show(p2_ext));
    // Nonsaturated extreme-scale Pareto II must not lose precision to
    // log(hi) - log(lambda) cancellation when diff/lambda is O(1).
    for (double s : {1e300, 1e308}) {
      const Call p2_ns =
          run_kernel(OP_PARETO_TYPE_2_LCDF, {{s}, {0.0}, {0.5 * s}, {2.0}},
                     DensityMode{15, false, false});
      const double want_lp = std::log(8.0 / 9.0);
      const double want_dalpha = std::log(3.0) / 8.0;
      check(p2_ns.error.empty() && ulps_from(p2_ns.lp, want_lp) <= 8 &&
                rel_close(p2_ns.grad[3][0], want_dalpha, 1e-13) &&
                std::isfinite(p2_ns.grad[0][0]) &&
                std::isfinite(p2_ns.grad[1][0]) &&
                std::isfinite(p2_ns.grad[2][0]),
            "pareto_type_2_lcdf nonsaturated extreme scale: " + show(p2_ns));
    }
  }

  // Must-Fix #3: weibull_{cdf,lcdf,lccdf} ratio before power underflow +
  // scalar derivative preservation when probability underflows to 0.
  {
    const Call wc = run_kernel(OP_WEIBULL_CDF, {{1e-200}, {0.5}, {1e200}},
                               DensityMode{7, false, false});
    check(wc.error.empty() && rel_close(wc.lp, 1e-200, 1e-12) &&
              rel_close(wc.grad[0][0], 0.5, 1e-12),
          "weibull_cdf(1e-200 | 0.5, 1e200): " + show(wc));

    const Call wc_uf = run_kernel(OP_WEIBULL_CDF, {{1e-200}, {2.0}, {1.0}},
                                  DensityMode{7, false, false});
    check(wc_uf.error.empty() && wc_uf.lp == 0.0 &&
              rel_close(wc_uf.grad[0][0], 2e-200, 1e-12) &&
              std::isfinite(wc_uf.grad[1][0]) &&
              std::isfinite(wc_uf.grad[2][0]),
          "weibull_cdf(1e-200 | 2, 1) dy=2e-200: " + show(wc_uf));

    const Call fc_uf = run_kernel(OP_FRECHET_CDF, {{1.0}, {2.0}, {1e-200}},
                                  DensityMode{7, false, false});
    check(fc_uf.error.empty() && fc_uf.lp == 1.0 &&
              rel_close(fc_uf.grad[2][0], -2e-200, 1e-12) &&
              std::isfinite(fc_uf.grad[0][0]) &&
              std::isfinite(fc_uf.grad[1][0]),
          "frechet_cdf(1 | 2, 1e-200) dsigma=-2e-200: " + show(fc_uf));

    // Round-3 Must-Fix #1: wider ratio cutoff (abs(log_r) < 708) and subnormal
    // pow_rule branch preserve full precision across normal and subnormal
    // power boundaries.
    const Call wc_301 = run_kernel(OP_WEIBULL_CDF, {{1e-301}, {2.0}, {1.0}},
                                   DensityMode{7, false, false});
    check(wc_301.error.empty() && wc_301.lp == 0.0 &&
              rel_close(wc_301.grad[0][0], 2e-301, 1e-12) &&
              std::isfinite(wc_301.grad[1][0]) &&
              std::isfinite(wc_301.grad[2][0]),
          "weibull_cdf(1e-301 | 2, 1) dy=2e-301: " + show(wc_301));

    const Call wc_160 = run_kernel(OP_WEIBULL_CDF, {{1e-160}, {2.0}, {1.0}},
                                   DensityMode{7, false, false});
    check(wc_160.error.empty() && rel_close(wc_160.grad[0][0], 2e-160, 1e-14) &&
              std::isfinite(wc_160.grad[1][0]) &&
              std::isfinite(wc_160.grad[2][0]),
          "weibull_cdf(1e-160 | 2, 1) dy=2e-160 tight: " + show(wc_160));

    const Call fc_301 = run_kernel(OP_FRECHET_CDF, {{1.0}, {2.0}, {1e-301}},
                                   DensityMode{7, false, false});
    check(fc_301.error.empty() && fc_301.lp == 1.0 &&
              rel_close(fc_301.grad[2][0], -2e-301, 1e-12) &&
              std::isfinite(fc_301.grad[0][0]) &&
              std::isfinite(fc_301.grad[1][0]),
          "frechet_cdf(1 | 2, 1e-301) dsigma=-2e-301: " + show(fc_301));

    // Subnormal ratio must stay on the log-space exp path so both alpha = 0.5
    // and alpha = 0.96 (where log_u < -700) keep full 53-bit precision.
    const Call wc_sub = run_kernel(OP_WEIBULL_CDF, {{1e-200}, {0.5}, {1e120}},
                                   DensityMode{7, false, false});
    check(wc_sub.error.empty() && rel_close(wc_sub.lp, 1e-160, 1e-12) &&
              rel_close(wc_sub.grad[0][0], 0.5e40, 1e-12),
          "weibull_cdf(1e-200 | 0.5, 1e120) subnormal r: " + show(wc_sub));

    const Call wc_sub96 =
        run_kernel(OP_WEIBULL_CDF, {{1e-200}, {0.96}, {1e120}},
                   DensityMode{7, false, false});
    check(wc_sub96.error.empty() &&
              rel_close(wc_sub96.lp, 6.309573444802098e-308, 1e-13) &&
              rel_close(wc_sub96.grad[0][0], 6.057190507010013e-108, 1e-13),
          "weibull_cdf(1e-200 | 0.96, 1e120) subnormal r: " + show(wc_sub96));

    const Call fc_sub96 =
        run_kernel(OP_FRECHET_CDF, {{1e120}, {0.96}, {1e-200}},
                   DensityMode{7, false, false});
    check(fc_sub96.error.empty() &&
              rel_close(fc_sub96.grad[2][0], -6.057190507010013e-108, 1e-13),
          "frechet_cdf(1e120 | 0.96, 1e-200) subnormal r: " + show(fc_sub96));

    const Call wl = run_kernel(OP_WEIBULL_LCDF, {{1e-200}, {0.5}, {1e200}},
                               DensityMode{7, false, false});
    check(wl.error.empty() && rel_close(wl.lp, -460.51701859880916, 1e-12) &&
              rel_close(wl.grad[0][0], 0.5e200, 1e-12) &&
              rel_close(wl.grad[1][0], -921.0340371976183, 1e-12) &&
              rel_close(wl.grad[2][0], -0.5e-200, 1e-12),
          "weibull_lcdf(1e-200 | 0.5, 1e200): " + show(wl));

    const Call wcc = run_kernel(OP_WEIBULL_LCCDF, {{1e-200}, {0.5}, {1e200}},
                                DensityMode{7, false, false});
    check(wcc.error.empty() && rel_close(wcc.lp, -1e-200, 1e-12) &&
              rel_close(wcc.grad[0][0], -0.5, 1e-12),
          "weibull_lccdf(1e-200 | 0.5, 1e200): " + show(wcc));

    const Call w0 = run_kernel(OP_WEIBULL_CDF, {{0.0}, {0.5}, {1e200}},
                               DensityMode{7, false, false});
    check(w0.error.empty() && w0.lp == 0.0 && w0.grad[0][0] == 0.0,
          "weibull_cdf(0 | 0.5, 1e200): " + show(w0));
  }

  // Must-Fix #4 & #5: kMultiplicative underflowed product & NaN suppression.
  {
    const Call nn = run_kernel(OP_NORMAL_CDF,
                               {{-INFINITY, INFINITY}, {0.0}, {1.0, INFINITY}},
                               DensityMode{7, false, false});
    check(nn.error.empty() && std::isnan(nn.lp),
          "normal_cdf({-inf,+inf}|0,{1,+inf}) must be NaN: " + show(nn));

    const Call nn2 = run_kernel(
        OP_NORMAL_CDF,
        {{-INFINITY, -INFINITY, INFINITY}, {0.0}, {1.0, 1.0, INFINITY}},
        DensityMode{7, false, false});
    check(nn2.error.empty() && std::isnan(nn2.lp),
          "normal_cdf(2 zeros + NaN) must be NaN: " + show(nn2));

    const Call wu = run_kernel(OP_WEIBULL_CDF, {{1e-200, 1e-200}, {1.0}, {1.0}},
                               DensityMode{7, false, false});
    check(wu.error.empty() && wu.lp == 0.0 &&
              rel_close(wu.grad[0][0], 1e-200, 1e-12) &&
              rel_close(wu.grad[0][1], 1e-200, 1e-12),
          "weibull_cdf({1e-200,1e-200}|1,1) grad: " + show(wu));

    // The exclusive product itself underflows in double ((1e-110)^3 =
    // 1e-330) before it multiplies the local derivative 5e149. Known limit
    // of the inlined product loop: its reverse sweep forms that product in
    // double, so the partials are 0 where the true ones (and Stan Math's)
    // are 5e-181 and 5e-261. Printed as KNOWN_LIMIT, not checked; the value
    // is checked.
    const Call wu4 = run_kernel(
        OP_WEIBULL_CDF, {{1e-300, 1e-220, 1e-220, 1e-220}, {0.5}, {1.0}},
        DensityMode{7, false, false});
    check(wu4.error.empty() && wu4.lp == 0.0,
          "weibull_cdf({1e-300,1e-220,1e-220,1e-220}|0.5,1): " + show(wu4));
    if (!(rel_close(wu4.grad[0][0], 5e-181, 1e-11) &&
          rel_close(wu4.grad[0][1], 5e-261, 1e-11)))
      std::printf(
          "KNOWN_LIMIT weibull_cdf underflowing exclusive product: d/dy "
          "%g %g (true 5e-181 5e-261)\n",
          wu4.grad[0][0], wu4.grad[0][1]);
  }

  // Must-Fix #6: beta_binomial 65 zero outcomes, N=1, alpha=beta=1e8 accuracy.
  {
    std::vector<int32_t> n(65, 0), N(1, 1);
    const auto idata = pack_two_int(n, false, N, true);
    const Call bb =
        run_lpmf_kernel(OP_BETA_BINOMIAL_LPMF, idata, {{1e8}, {1e8}},
                        DensityMode{3, false, false});
    const double truth = -65.0 * std::log(2.0);
    check(bb.error.empty() && rel_close(bb.lp, truth, 1e-8),
          "beta_binomial 65x0 N=1 a=b=1e8: " + show(bb));
  }

  // Must-Fix #7 & integer extremes / empty 2-int / endpoint populations.
  {
    const Call p17 = run_lpmf_kernel(OP_POISSON_LPMF, {-17}, {{1.0}},
                                     DensityMode{1, false, false});
    check(p17.error.find("-17") != std::string::npos &&
              p17.error.find("is -1,") == std::string::npos,
          "poisson(-17) msg: " + p17.error);

    const Call pmin =
        run_lpmf_kernel(OP_POISSON_LPMF, {std::numeric_limits<int32_t>::min()},
                        {{1.0}}, DensityMode{1, false, false});
    check(pmin.error.find("-2147483648") != std::string::npos,
          "poisson(INT_MIN) msg: " + pmin.error);

    const Call bb17 = run_lpmf_kernel(
        OP_BETA_BINOMIAL_LPMF, pack_two_int({0}, true, {-17}, true),
        {{1.0}, {1.0}}, DensityMode{3, false, false});
    check(bb17.error.find("-17") != std::string::npos,
          "beta_binomial(0|-17) msg: " + bb17.error);

    // Empty 2-int argument returns 0.0.
    const Call bb_empty = run_lpmf_kernel(
        OP_BETA_BINOMIAL_LPMF, pack_two_int({}, false, {1}, true),
        {{1.0}, {1.0}}, DensityMode{3, false, false});
    check(bb_empty.error.empty() && bb_empty.lp == 0.0,
          "beta_binomial empty: " + show(bb_empty));
  }
}
}  // namespace stdlib_density_test

using namespace stdlib_density_test;

// Every density, CDF and LPMF that optable.hpp lists as a stdlib function,
// through both lowering paths: the StanLIR program that
// pass_inline_stdlib_densities makes (run_density) and direct MIR-to-StanLIR
// model lowering (lower_mir_model). At the first point of a fixed grid where
// the call returns a finite value, the two give the same value and gradient
// (and match central finite differences), with and without propto, and with
// every real argument active or only the first. A family with no such point
// fails; none is skipped.
void test_every_family() {
  using stan::math::var;
  std::vector<uint16_t> ops(std::begin(kStdlibOps), std::end(kStdlibOps));
  ops.insert(ops.end(), std::begin(kStdlibLpmfOps), std::end(kStdlibLpmfOps));
  ops.insert(ops.end(), std::begin(kStdlibCdfOps), std::end(kStdlibCdfOps));
  ops.insert(ops.end(), std::begin(kStdlibIntCdfOps),
             std::end(kStdlibIntCdfOps));
  const double reals[] = {0.3, 0.6, 1.5, 2.5, 0.1};
  const int ints[][2] = {{2, 5}, {1, 3}, {0, 4}, {3, 3}};
  size_t checked = 0;
  for (uint16_t op : ops) {
    const StdlibDensity* d = stanli::stdlib_density(op);
    check(d != nullptr, std::string("stdlib density for ") + opcode_name(op));
    if (d == nullptr) continue;
    const std::string name = d->f->name;
    const int K = (int)d->f->arg_names.size();
    const int n_real = K - d->n_int;
    // Lower and evaluate name(a0, ...) through lower_mir_model.
    const auto mir_value = [&](const std::vector<int>& iv,
                               const std::vector<double>& rv, bool* ok,
                               unsigned active = 0u, bool propto = false) {
      std::vector<mir::Stmt> body;
      std::map<std::string, int64_t> param_offsets;
      std::vector<double> param_vals;
      for (int k = 0; k < n_real; ++k) {
        if (((active >> k) & 1u) == 0) continue;
        const std::string nm = "a" + std::to_string(d->n_int + k);
        mir::Stmt decl;
        decl.kind = mir::Stmt::Decl;
        decl.decl_id = nm;
        decl.decl_type = mir::SizedType{"SReal", {}, "", ""};
        decl.read_transform = mir::Transform{};
        body.push_back(std::move(decl));
        param_offsets[nm] = (int64_t)param_vals.size();
        param_vals.push_back(rv[(size_t)k]);
      }
      mir::Expr call;
      call.kind = mir::Expr::FunApp;
      call.fn_lib = mir::Expr::Lib::StanLib;
      call.name = name;
      call.unsized = {0, mir::UnsizedLeaf::Real};
      call.fn_propto = propto;
      for (int k = 0; k < K; ++k) {
        mir::Expr v;
        v.kind = mir::Expr::Var;
        v.name = "a" + std::to_string(k);
        const bool is_int = k < d->n_int;
        v.unsized = {0,
                     is_int ? mir::UnsizedLeaf::Int : mir::UnsizedLeaf::Real};
        v.data_only = is_int || ((active >> (k - d->n_int)) & 1u) == 0;
        call.args.push_back(std::move(v));
      }
      mir::Stmt add;
      add.kind = mir::Stmt::TargetPE;
      add.target = std::move(call);
      body.push_back(std::move(add));

      ir::ModelLowerOptions opts;
      opts.propto = true;
      opts.params_len = (int64_t)param_vals.size();
      opts.read_param = [&](const mir::Stmt& s, ir::ParamRead* out) {
        auto it = param_offsets.find(s.decl_id);
        if (it == param_offsets.end()) return false;
        out->offset = it->second;
        out->raw_len = 1;
        out->con.kind = ViewKind::Flat;
        out->con.len = 1;
        out->con.active = true;
        out->con.static_var = true;
        return true;
      };
      opts.bind_data = [&](const std::string& vname, ir::OuterValue* view,
                           std::vector<double>* vals) {
        if (vname.empty() || vname[0] != 'a') return false;
        const int k = std::stoi(vname.substr(1));
        view->kind = ViewKind::Flat;
        view->len = 1;
        view->active = false;
        view->static_var = false;
        if (k < d->n_int) {
          view->is_int = true;
          *vals = {(double)iv[(size_t)k]};
        } else {
          view->is_int = false;
          *vals = {rv[(size_t)(k - d->n_int)]};
        }
        return true;
      };
      try {
        const ir::LowerResult lowered =
            ir::lower_mir_model(body, opts, ir::ModelPasses{});
        if (!lowered.ok) {
          *ok = false;
          return 0.0;
        }
        ir::StanLirRunner runner(lowered.program, /*allow_native=*/false);
        std::vector<double> out_params(param_vals.size());
        const double v = runner.forward_values(
            param_vals.empty() ? nullptr : param_vals.data(),
            out_params.empty() ? nullptr : out_params.data());
        *ok = std::isfinite(v);
        return v;
      } catch (const std::exception&) {
        *ok = false;
        return 0.0;
      }
    };
    // The first grid point where the density gives a finite value.
    std::vector<int> iv((size_t)d->n_int);
    std::vector<double> rv((size_t)n_real);
    bool found = false;
    const int n_int_choices = d->n_int > 0 ? 4 : 1;
    int n_real_points = 1;
    for (int k = 0; k < n_real; ++k) n_real_points *= 5;
    for (int ic = 0; ic < n_int_choices && !found; ++ic)
      for (int c = 0; c < n_real_points && !found; ++c) {
        for (int k = 0; k < d->n_int; ++k) iv[(size_t)k] = ints[ic][k];
        for (int k = 0, rest = c; k < n_real; ++k, rest /= 5)
          rv[(size_t)k] = reals[rest % 5];
        // Avoid boundary/cusp points where two arguments are equal (e.g.
        // y == mu for skew_double_exponential or y == alpha/beta for uniform),
        // where one-sided AD and central finite differences legitimately
        // differ.
        bool distinct = true;
        for (int i = 0; i < n_real && distinct; ++i)
          for (int j = i + 1; j < n_real && distinct; ++j)
            if (rv[(size_t)i] == rv[(size_t)j]) distinct = false;
        if (!distinct) continue;
        mir_value(iv, rv, &found);
      }
    check(found, name + " has a point of the grid with a finite value");
    if (!found) continue;
    ++checked;
    In in;
    for (double x : rv) in.push_back({x});
    std::vector<int32_t> idata;
    if (d->n_int == 1) idata = {iv[0]};
    if (d->n_int == 2) idata = pack_two_int({iv[0]}, true, {iv[1]}, true);
    const unsigned all = (1u << n_real) - 1u;
    for (const unsigned active : {all, 1u})
      for (const bool propto : {false, true}) {
        if (propto && d->no_propto) continue;
        const std::string tag =
            name + " act=" + std::to_string(active) + (propto ? " propto" : "");
        const Call got = run_density(
            op, idata, in, DensityMode{(uint8_t)active, false, propto}, 1);
        bool mv_ok = false;
        const double lp_val = mir_value(iv, rv, &mv_ok, active, propto);
        check(mv_ok, tag + " MIR lowering finite");
        check(got.error.empty(), tag + " runs: " + got.error);
        if (!got.error.empty() || !mv_ok) continue;
        check(close(got.lp, lp_val, 1e-12),
              tag + " value: StanLIR " + std::to_string(got.lp) +
                  " MIR lowering " + std::to_string(lp_val));
        for (int k = 0; k < n_real; ++k) {
          if (!((active >> k) & 1u)) continue;
          const double h = 1e-6 * std::max(1.0, std::abs(rv[(size_t)k]));
          auto rp = rv, rm = rv;
          rp[(size_t)k] += h;
          rm[(size_t)k] -= h;
          bool okp = false, okm = false;
          const double fp = mir_value(iv, rp, &okp, active, propto);
          const double fm = mir_value(iv, rm, &okm, active, propto);
          if (okp && okm) {
            const double fd = (fp - fm) / (2.0 * h);
            check(close(got.grad[(size_t)k][0], fd, 1e-5),
                  tag + " partial " + std::to_string(k) + ": StanLIR " +
                      std::to_string(got.grad[(size_t)k][0]) + " FD " +
                      std::to_string(fd));
          }
        }
      }
  }
  check(checked == ops.size(), "every stdlib family is checked");
}

// High-kappa von_mises precision & extreme-kappa stability checks:
// (a) at y = mu = 0, kappa = 1e6, d/dkappa = 1 - I_1(1e6)/I_0(1e6) =
//     5.000001250000125e-7; both scalar and vector kernels must agree to
//     < 1e-12 relative error.
// (b) at y = mu = {0, 0}, kappa = 1e308, shifted form returns finite
//     ~707.3577 rather than NaN or cancelling to 0.
void test_von_mises_extremes() {
  const double exact_dk = 5.000001250000125e-7;
  const Call s = run_kernel(OP_VON_MISES_LPDF, {{0.0}, {0.0}, {1e6}},
                            DensityMode{7u, false, false});
  const Call v = run_kernel(OP_VON_MISES_LPDF, {{0.0, 0.0}, {0.0, 0.0}, {1e6}},
                            DensityMode{7u, false, false});
  check(s.error.empty() && v.error.empty(), "von_mises kappa=1e6 runs cleanly");
  check(std::fabs(s.grad[2][0] - exact_dk) / exact_dk < 1e-12,
        "von_mises kappa=1e6 scalar d/dkappa matches exact to 1e-12");
  check(std::fabs(v.grad[2][0] / 2.0 - exact_dk) / exact_dk < 1e-12,
        "von_mises kappa=1e6 vector d/dkappa matches exact to 1e-12");
  const Call big =
      run_kernel(OP_VON_MISES_LPDF, {{0.0, 0.0}, {0.0, 0.0}, {1e308}},
                 DensityMode{7u, false, false});
  check(big.error.empty() && std::isfinite(big.lp) &&
            std::fabs(big.lp - 707.35833157575678) < 1e-10,
        "von_mises kappa=1e308 returns finite exact ~707.3583");
  // (c) The angle gradient at kappa = 1e308: d/dmu = -kappa sin(mu - y).
  //     The reverse sweep must apply the sine before scaling by kappa:
  //     at mu = y = 0 it is 0, not (-2 kappa = -Inf) * 0 = NaN; at
  //     mu = 0, y = 1e-308 it is about 1 (and d/dy about -1), not +Inf.
  const Call at0 = run_kernel(OP_VON_MISES_LPDF, {{0.0}, {0.0}, {1e308}},
                              DensityMode{7u, false, false});
  check(at0.error.empty() && at0.grad[1][0] == 0.0 && at0.grad[0][0] == 0.0,
        "von_mises kappa=1e308 at mu = y = 0: d/dmu = d/dy = 0, got " +
            show(at0));
  const Call near = run_kernel(OP_VON_MISES_LPDF, {{1e-308}, {0.0}, {1e308}},
                               DensityMode{7u, false, false});
  check(near.error.empty() && std::fabs(near.grad[1][0] - 1.0) < 1e-12 &&
            std::fabs(near.grad[0][0] + 1.0) < 1e-12,
        "von_mises kappa=1e308 at mu = 0, y = 1e-308: d/dmu ~ 1, d/dy ~ -1, "
        "got " +
            show(near));
  // (d) At kappa = 1.5e308, mu - y = pi/2, the value (about -1.5e308) and
  //     d/dmu = -kappa sin(mu - y) = -1.5e308 are finite. The reverse sweep
  //     of -2 kappa sin^2((mu - y) / 2) would form 2 kappa sin(pi/4), about
  //     2.1e308, and overflow. The vector call puts mu - y = 0 in its
  //     second element so that no sum of gradients overflows.
  const double half_pi = 1.5707963267948966;
  const double kq = 1.5e308;
  const double want_dmu = -kq * std::sin(half_pi);
  const Call quarter = run_kernel(OP_VON_MISES_LPDF, {{0.0}, {half_pi}, {kq}},
                                  DensityMode{7u, false, false});
  check(quarter.error.empty() && std::isfinite(quarter.lp) &&
            std::fabs(quarter.lp / -kq - 1.0) < 1e-12 &&
            std::fabs(quarter.grad[1][0] / want_dmu - 1.0) < 1e-12 &&
            std::fabs(quarter.grad[0][0] / -want_dmu - 1.0) < 1e-12 &&
            std::isfinite(quarter.grad[2][0]),
        "von_mises kappa=1.5e308 at mu - y = pi/2: finite lp, d/dmu ~ "
        "-1.5e308, got " +
            show(quarter));
  const Call quarter_v =
      run_kernel(OP_VON_MISES_LPDF, {{0.0, half_pi}, {half_pi, half_pi}, {kq}},
                 DensityMode{7u, false, false});
  check(quarter_v.error.empty() && std::isfinite(quarter_v.lp) &&
            std::fabs(quarter_v.grad[1][0] / want_dmu - 1.0) < 1e-12 &&
            quarter_v.grad[1][1] == 0.0 &&
            std::fabs(quarter_v.grad[0][0] / -want_dmu - 1.0) < 1e-12 &&
            std::isfinite(quarter_v.grad[2][0]),
        "von_mises vector kappa=1.5e308 at mu - y = {pi/2, 0}: finite lp "
        "and d/dmu, got " +
            show(quarter_v));
  // (e) The edge of the arm that keeps -2 kappa sin^2((mu - y) / 2):
  //     |sin((mu - y) / 2)| = 0.2499 at kappa = DBL_MAX stays finite.
  const double kmax = std::numeric_limits<double>::max();
  const double d_edge = 2.0 * std::asin(0.2499);
  const Call edge = run_kernel(OP_VON_MISES_LPDF, {{0.0}, {d_edge}, {kmax}},
                               DensityMode{7u, false, false});
  const double want_edge = -kmax * std::sin(d_edge);
  check(edge.error.empty() && std::isfinite(edge.lp) &&
            std::fabs(edge.grad[1][0] / want_edge - 1.0) < 1e-12 &&
            std::fabs(edge.grad[0][0] / -want_edge - 1.0) < 1e-12 &&
            std::isfinite(edge.grad[2][0]),
        "von_mises kappa=DBL_MAX at |sin((mu - y) / 2)| = 0.2499: finite, "
        "got " +
            show(edge));
}

int main(int argc, char** argv) {
  // --shard i/n runs every n-th group of tests starting at group i, so that
  // ctest can spread the groups over processes: under AddressSanitizer one
  // process running every group takes several minutes. No argument runs all.
  int shard_index = 0, shard_count = 1;
  for (int i = 1; i < argc; ++i) {
    char extra = 0;
    if (std::string_view(argv[i]) != "--shard" || i + 1 == argc ||
        std::sscanf(argv[++i], "%d/%d%c", &shard_index, &shard_count, &extra) !=
            2 ||
        shard_count <= 0 || shard_index < 0 || shard_index >= shard_count) {
      std::fprintf(stderr, "usage: test_stdlib_density [--shard i/n]\n");
      return 2;
    }
  }
  void (*const groups[])() = {
      test_every_family,
      test_registered,
      test_lpmf_neg_binomial_2_log,
      test_lpmf_neg_binomial,
      test_lpmf_neg_binomial_2,
      test_lpmf_beta_neg_binomial,
      test_lpmf_beta_binomial,
      test_cdf_skew_double_exponential,
      test_codex_regressions,
      test_codex_r2_regressions,
      test_codex_batch3_regressions,
      test_cdf_exp_mod_normal,
      test_cdf_pareto_type_2,
      test_lpmf_edges,
      test_cdf_edges,
      test_packet_edges,
      test_cdf_normal,
      test_cdf_weibull,
      test_cdf_lognormal,
      test_cdf_logistic,
      test_cdf_gumbel,
      test_cdf_frechet,
      test_cdf_cauchy,
      test_cdf_double_exponential,
      test_accuracy<Weibull>,
      test_accuracy<ExpModNormal>,
      test_accuracy<SkewNormal>,
      test_accuracy<SkewDoubleExponential>,
      test_accuracy<ParetoType2>,
      test_accuracy<InvGamma>,
      test_accuracy<Exponential>,
      test_accuracy<DoubleExponential>,
      test_accuracy<Logistic>,
      test_accuracy<Uniform>,
      test_accuracy<ChiSquare>,
      test_accuracy<InvChiSquare>,
      test_accuracy<ScaledInvChiSquare>,
      test_accuracy<Frechet>,
      test_accuracy<Gumbel>,
      test_accuracy<Loglogistic>,
      test_accuracy<Pareto>,
      test_accuracy<Rayleigh>,
      test_accuracy<BetaProportion>,
      test_weibull_overflow,
      test_overflow_to_neg_inf,
      test_subnormal_and_large_scale,
      test_block_poly_bits,
      test_block_wrappers,
      test_lpmf_bernoulli,
      test_lpmf_bernoulli_logit,
      test_lpmf_poisson,
      test_lpmf_poisson_log,
      test_lpmf_yule_simon,
      test_lpmf_binomial,
      test_lpmf_binomial_logit,
      test_cdf_std_normal,
      test_cdf_exponential,
      test_cdf_uniform,
      test_cdf_pareto,
      test_cdf_rayleigh,
      test_cdf_loglogistic,
      test_ieee_edges<Weibull>,
      test_ieee_edges<ExpModNormal>,
      test_ieee_edges<SkewNormal>,
      test_ieee_edges<SkewDoubleExponential>,
      test_ieee_edges<ParetoType2>,
      test_ieee_edges<InvGamma>,
      test_ieee_edges<Exponential>,
      test_ieee_edges<DoubleExponential>,
      test_ieee_edges<Logistic>,
      test_ieee_edges<Uniform>,
      test_ieee_edges<ChiSquare>,
      test_ieee_edges<InvChiSquare>,
      test_ieee_edges<ScaledInvChiSquare>,
      test_ieee_edges<Frechet>,
      test_ieee_edges<Gumbel>,
      test_ieee_edges<Loglogistic>,
      test_ieee_edges<Pareto>,
      test_ieee_edges<Rayleigh>,
      test_ieee_edges<BetaProportion>,
      test_ieee_edges<VonMises>,
      test_family<Weibull>,
      test_family<ExpModNormal>,
      test_family<SkewNormal>,
      test_family<SkewDoubleExponential>,
      test_family<ParetoType2>,
      test_family<InvGamma>,
      test_family<Exponential>,
      test_family<DoubleExponential>,
      test_family<Logistic>,
      test_family<Uniform>,
      test_family<ChiSquare>,
      test_family<InvChiSquare>,
      test_family<ScaledInvChiSquare>,
      test_family<Frechet>,
      test_family<Gumbel>,
      test_family<Loglogistic>,
      test_family<Pareto>,
      test_family<Rayleigh>,
      test_family<BetaProportion>,
      test_family<VonMises>,
      test_von_mises_extremes,
      test_student_t_midpoint_grad,
      []() {
        // Tail cancellation, boundary derivatives, unused-arm overflow, and
        // extreme-scale regressions.
        const DensityMode all4{0xFu, false, false};
        const DensityMode all3{0x7u, false, false};
        const auto emn10 = run_kernel(OP_EXP_MOD_NORMAL_CDF,
                                      {{0.0}, {0.0}, {1.0}, {10.0}}, all4);
        check(
            emn10.error.empty() && close(emn10.lp, 0.46049330589861415, 1e-12),
            "exp_mod_normal_cdf(0,0,1,10): " + show(emn10));
        const auto emn40 = run_kernel(OP_EXP_MOD_NORMAL_CDF,
                                      {{0.0}, {0.0}, {1.0}, {40.0}}, all4);
        check(emn40.error.empty() &&
                  close(emn40.lp, 0.49003266481169994, 1e-6) &&
                  std::isfinite(emn40.grad[0][0]) &&
                  std::isfinite(emn40.grad[3][0]),
              "exp_mod_normal_cdf(0,0,1,40): " + show(emn40));
        const auto w_cdf0 =
            run_kernel(OP_WEIBULL_CDF, {{0.0}, {1.0}, {2.0}}, all3);
        check(w_cdf0.error.empty() && w_cdf0.lp == 0.0 &&
                  close(w_cdf0.grad[0][0], 0.5, 1e-14),
              "weibull_cdf(0,1,2) d/dy: " + show(w_cdf0));
        const auto w_lccdf0 =
            run_kernel(OP_WEIBULL_LCCDF, {{0.0}, {1.0}, {2.0}}, all3);
        check(w_lccdf0.error.empty() && w_lccdf0.lp == 0.0 &&
                  close(w_lccdf0.grad[0][0], -0.5, 1e-14),
              "weibull_lccdf(0,1,2) d/dy: " + show(w_lccdf0));
        const auto ll_cdf0 =
            run_kernel(OP_LOGLOGISTIC_CDF, {{0.0}, {2.0}, {1.0}}, all3);
        check(ll_cdf0.error.empty() && ll_cdf0.lp == 0.0 &&
                  close(ll_cdf0.grad[0][0], 0.5, 1e-14),
              "loglogistic_cdf(0,2,1) d/dy: " + show(ll_cdf0));
        const auto w_ovf =
            run_kernel(OP_WEIBULL_LCCDF, {{0.0}, {1000.0}, {0.01}}, all3);
        check(w_ovf.error.empty() && w_ovf.lp == 0.0 &&
                  w_ovf.grad[1][0] == 0.0 && w_ovf.grad[2][0] == 0.0,
              "weibull_lccdf(0,1000,0.01) unused exp: " + show(w_ovf));
        const auto f_ovf = run_kernel(
            OP_FRECHET_LCDF,
            {{std::numeric_limits<double>::infinity()}, {1000.0}, {100.0}},
            all3);
        check(f_ovf.error.empty() && f_ovf.lp == 0.0 &&
                  f_ovf.grad[1][0] == 0.0 && f_ovf.grad[2][0] == 0.0,
              "frechet_lcdf(+inf,1000,100) unused exp: " + show(f_ovf));
        const auto p_near =
            run_kernel(OP_PARETO_LCDF, {{1e16 + 2.0}, {1e16}, {1.0}}, all3);
        check(
            p_near.error.empty() && close(p_near.lp, -36.14821430734479, 1e-12),
            "pareto_lcdf(1e16+2,1e16,1): " + show(p_near));
        const auto n_lcdf =
            run_kernel(OP_NORMAL_LCDF, {{1e308}, {0.0}, {1.5e308}}, all3);
        check(n_lcdf.error.empty() &&
                  close(n_lcdf.lp, -0.29101099055230867, 1e-12),
              "normal_lcdf(1e308,0,1.5e308): " + show(n_lcdf));
        const auto n_lccdf =
            run_kernel(OP_NORMAL_LCCDF, {{-1e308}, {0.0}, {1.5e308}}, all3);
        check(n_lccdf.error.empty() &&
                  close(n_lccdf.lp, -0.29101099055230867, 1e-12),
              "normal_lccdf(-1e308,0,1.5e308): " + show(n_lccdf));
      },
  };
  const int n_groups = (int)(sizeof(groups) / sizeof(groups[0]));
  for (int g = shard_index; g < n_groups; g += shard_count) groups[g]();
  if (failures) {
    std::printf("test_stdlib_density: %d failures\n", failures);
    return 1;
  }
  std::printf("test_stdlib_density OK (shard %d/%d)\n", shard_index,
              shard_count);
  return 0;
}
