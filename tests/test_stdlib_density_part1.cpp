#include "test_stdlib_density_families.hpp"

namespace stdlib_density_test {

void test_overflow_to_neg_inf() {
  // Extreme finite valid inputs where intermediate terms overflow must produce
  // -inf, not NaN, across all families.
  struct Case {
    const char* name;
    uint16_t op;
    In in;
  };
  const std::vector<Case> cases = {
      {"inv_gamma subnormal y", OP_INV_GAMMA_LPDF, {{1e-308}, {2.0}, {2.0}}},
      {"inv_gamma huge beta/y", OP_INV_GAMMA_LPDF, {{1e-200}, {2.0}, {1e200}}},
      {"skew_normal z overflow +a",
       OP_SKEW_NORMAL_LPDF,
       {{1e200}, {0.0}, {1e-200}, {0.5}}},
      {"skew_normal z overflow -a",
       OP_SKEW_NORMAL_LPDF,
       {{1e200}, {0.0}, {1e-200}, {-0.5}}},
      {"skew_double_exponential +d/s overflow",
       OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
       {{1e300}, {0.0}, {1e-20}, {0.3}}},
      {"skew_double_exponential -d/s overflow",
       OP_SKEW_DOUBLE_EXPONENTIAL_LPDF,
       {{-1e300}, {0.0}, {1e-20}, {0.3}}},
      {"exp_mod_normal right tail overflow",
       OP_EXP_MOD_NORMAL_LPDF,
       {{1e300}, {0.0}, {1.0}, {1e20}}},
      {"pareto_type_2 y-mu overflow",
       OP_PARETO_TYPE_2_LPDF,
       {{1e308}, {-1e308}, {1.0}, {2.0}}},
      {"double_exponential |y-mu|/sigma overflow",
       OP_DOUBLE_EXP_LPDF,
       {{1e300}, {0.0}, {1e-20}}},
      {"logistic +z overflow", OP_LOGISTIC_LPDF, {{1e300}, {0.0}, {1e-20}}},
      // Stan Math gives inf - inf = NaN here.
      {"logistic -z overflow", OP_LOGISTIC_LPDF, {{-1e300}, {0.0}, {1e-20}}},
      {"logistic y-mu overflow", OP_LOGISTIC_LPDF, {{-1e308}, {1e308}, {1.0}}},
      {"exponential y = inf", OP_EXPONENTIAL_LPDF, {{INFINITY}, {2.0}}},
      {"inv_chi_square subnormal y", OP_INV_CHI_SQUARE_LPDF, {{1e-310}, {2.0}}},
      {"scaled_inv_chi_square huge s^2/y",
       OP_SCALED_INV_CHI_SQUARE_LPDF,
       {{1e-200}, {2.0}, {1e200}}},
      {"frechet (sigma/y)^alpha overflow",
       OP_FRECHET_LPDF,
       {{1e-20}, {1.5}, {1e300}}},
      {"frechet power overflow", OP_FRECHET_LPDF, {{0.5}, {2000.0}, {1.0}}},
      {"loglogistic (y/alpha)^beta overflow",
       OP_LOGLOGISTIC_LPDF,
       {{1e300}, {1e-20}, {1.5}}},
      {"rayleigh (y/sigma)^2 overflow", OP_RAYLEIGH_LPDF, {{1e200}, {1e-200}}},
  };
  for (const auto& c : cases) {
    const Call got = run_kernel(c.op, c.in, DensityMode{0, false, false});
    check(got.error.empty() && got.lp == -INFINITY,
          std::string(c.name) + ": " + show(got) + " want -inf");
  }
  // Explicit contract check for logistic(-1e300 | 0, 1e-20): the exact limit
  // of -log(sigma) - |z| - 2*log1p(exp(-|z|)) as z -> -1e320 is -inf (verified
  // in mpmath); pinned Stan Math computes -z - 2*log1p_exp(-z) = inf - inf =
  // NaN. Assert both outcomes so this intentional improvement is documented.
  {
    const In in = {{-1e300}, {0.0}, {1e-20}};
    const Call got =
        run_kernel(OP_LOGISTIC_LPDF, in, DensityMode{0, false, false});
    const Call stan = stan_call<Logistic>(in, 0u, false);
    check(got.error.empty() && got.lp == -INFINITY,
          "logistic -z overflow stdlib is -inf: " + show(got));
    check(stan.error.empty() && std::isnan(stan.lp),
          "logistic -z overflow Stan Math is NaN: " + show(stan));
  }
}

template void test_accuracy<ParetoType2>();
template void test_ieee_edges<ParetoType2>();
template void test_family<ParetoType2>();
template void test_accuracy<Logistic>();
template void test_ieee_edges<Logistic>();
template void test_family<Logistic>();
template void test_accuracy<Rayleigh>();
template void test_ieee_edges<Rayleigh>();
template void test_family<Rayleigh>();
template void test_accuracy<Exponential>();
template void test_ieee_edges<Exponential>();
template void test_family<Exponential>();

}  // namespace stdlib_density_test
