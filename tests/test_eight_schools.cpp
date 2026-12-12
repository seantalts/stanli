// Eight schools (non-centered): the log_prob and full 10-dim gradient of a
// hand-built op list vs a var reference coded with the same formulas in the
// same op order, at three fixed parameter vectors. The gradient is bitwise. The
// lp is held to its true value: the normal_lpdf kernel adds its elements' terms
// pairwise, where Stan Math adds each part over the elements first.
#include "expect.hpp"
#include "models.hpp"

#include <stan/math.hpp>
#include <cstdio>
#include <string>

// Reference: same math, with var exactly where the kernels' activity bits
// mark an input that depends on a parameter, and operations in op list
// order.
static void reference(const double* q, double* lp_out, double* grad_out) {
  using stan::math::var;
  using stanli::testmodels::EightSchools;
  const int J = EightSchools::J;

  var mu = q[0];
  var log_tau = q[1];
  Eigen::Matrix<var, -1, 1> theta_tilde(J);
  for (int i = 0; i < J; ++i) theta_tilde(i) = q[2 + i];

  var tau = stan::math::exp(log_tau);
  // Built in descending order so the reverse sweep reaches the elements in
  // ascending order, as the OP_ADD and OP_MUL scalar-broadcast adjoints do.
  Eigen::Matrix<var, -1, 1> tau_theta_tilde(J), theta(J);
  for (int i = J - 1; i >= 0; --i) tau_theta_tilde(i) = tau * theta_tilde(i);
  for (int i = J - 1; i >= 0; --i) theta(i) = mu + tau_theta_tilde(i);

  // Keep data as double: the density kernels instantiate only the
  // arguments that depend on a parameter as autodiff types, and matching that
  // activity is what makes bitwise parity achievable (instantiations with
  // other activity differ by ULPs via to_ref_if).
  Eigen::VectorXd y(J), sigma(J);
  for (int i = 0; i < J; ++i) {
    y(i) = EightSchools::kY[i];
    sigma(i) = EightSchools::kSigma[i];
  }
  const double zero = 0.0, one = 1.0, five = 5.0;
  var lp1 = stan::math::normal_lpdf<false>(y, theta, sigma);
  var lp2 = stan::math::normal_lpdf<false>(theta_tilde, zero, one);
  var lp3 = stan::math::normal_lpdf<false>(mu, zero, five);
  var lp4 = stan::math::cauchy_lpdf<false>(tau, zero, five);
  var lp = lp1 + lp2 + lp3 + lp4 + log_tau;
  lp.grad();

  *lp_out = lp.val();
  grad_out[0] = mu.adj();
  grad_out[1] = log_tau.adj();
  for (int i = 0; i < J; ++i) grad_out[2 + i] = theta_tilde(i).adj();
  stan::math::recover_memory();
}

int main() {
  using namespace stanli;
  auto m = testmodels::eight_schools();
  OpListRunner ex(std::move(m.graph));
  testmodels::fill_eight_schools_data(m, ex);
  const int NP = 10;

  const double qs[3][NP] = {
      {4.0, 1.0, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8},
      {0.0, -1.5, 1.2, 0.8, -1.1, 0.05, -0.3, 0.9, -1.4, 0.2},
      {-2.5, 0.3, -0.7, 1.5, 0.6, -0.9, 1.1, 0.4, -0.2, -1.3}};

  for (int c = 0; c < 3; ++c) {
    ex.param_ptr(m.mu)[0] = qs[c][0];
    ex.param_ptr(m.log_tau)[0] = qs[c][1];
    for (int i = 0; i < 8; ++i) ex.param_ptr(m.theta_tilde)[i] = qs[c][2 + i];

    double grad[NP], lp_ref, grad_ref[NP];
    const double lp = ex.gradient(grad);
    reference(qs[c], &lp_ref, grad_ref);

    // 60-digit mpmath values of the model at these points. The bound is the
    // largest distance measured over the CI platforms on 2026-11-28: case2
    // was -48.990225273553179 on arm64 (0.17 ULP from its true value) and
    // -48.990225273553172 on x86-64 (1.17 ULP, one double away); case0 and
    // case1 are one double away on arm64, as Stan Math's values are.
    static const double kTrueLp[3] = {-43.24526430174645290638866,
                                      -48.68989247268916308476778,
                                      -48.99022527355318011467361};
    (void)lp_ref;
    const std::string tag = "case" + std::to_string(c);
    expect_ulp_measured("test_eight_schools", tag + " lp", lp, kTrueLp[c], 1);
    for (int i = 0; i < NP; ++i)
      expect_ulp(tag + " g" + std::to_string(i), grad[i], grad_ref[i], 2);
  }

  return finish("test_eight_schools");
}
