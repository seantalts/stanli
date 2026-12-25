// Edge-case and parity tests for the GP covariance kernels migrated to
// runtime/stdlib/matrix/: all gp_periodic_cov overloads (square and cross)
// and all cross overloads of gp_exp_quad_cov, gp_exponential_cov,
// gp_matern32_cov, and gp_matern52_cov (isotropic and ARD).

#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

std::string stanc(const std::string& name, const std::string& src) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name.c_str(), r.error.c_str());
    throw std::runtime_error(name + " did not compile");
  }
  return *r.mir;
}

std::string normalize_nan(std::string s) {
  for (const char* from : {"-nan(ind)", "nan(ind)", "-nan"}) {
    const size_t n = std::strlen(from);
    for (size_t at = s.find(from); at != std::string::npos;
         at = s.find(from, at)) {
      s.replace(at, n, "nan");
      at += 3;
    }
  }
  return s;
}

struct Run {
  double lp = 0.0;
  std::vector<double> grad;
};

Run eval_model(const std::string& name, const std::string& src,
               const std::string& data_json, const std::vector<double>& theta) {
  const std::string mir_text = stanc(name, src);
  CompiledModel cm = compile_model(mir_text, DataMap::from_json(data_json), 1);
  Executor ex(std::move(cm.program));
  if (ex.n_params() != (int64_t)theta.size())
    throw std::runtime_error(name + ": expected " +
                             std::to_string(theta.size()) + " params, got " +
                             std::to_string(ex.n_params()));
  for (size_t k = 0; k < theta.size(); ++k) ex.params_data()[k] = theta[k];
  Run out;
  out.grad.assign(theta.size(), 0.0);
  out.lp = ex.gradient(out.grad.data());
  return out;
}

std::string eval_error(const std::string& name, const std::string& src,
                       const std::string& data_json,
                       const std::vector<double>& theta) {
  try {
    (void)eval_model(name, src, data_json, theta);
    return "";
  } catch (const std::exception& e) {
    return normalize_nan(e.what());
  }
}

void expect_close(const std::string& what, double got, double want,
                  double tol = 1e-12) {
  if (both_nan(got, want)) return;
  const double scale = std::max({1.0, std::abs(got), std::abs(want)});
  if (std::isfinite(got) && std::isfinite(want) &&
      std::abs(got - want) <= tol * scale)
    return;
  if (got == want) return;
  if (++failures < 40)
    std::printf("FAIL %s: got=%.17g want=%.17g\n", what.c_str(), got, want);
}

void expect_err(const std::string& name, const std::string& src,
                const std::string& data_json, const std::vector<double>& theta,
                const std::string& want) {
  const std::string got = eval_error(name, src, data_json, theta);
  const std::string want_n = normalize_nan(want);
  if (got != want_n) {
    if (++failures < 40)
      std::printf("FAIL %s error:\n  got : '%s'\n  want: '%s'\n", name.c_str(),
                  got.c_str(), want_n.c_str());
  }
}

void test_periodic_edges() {
  // Single point with tiny length scale (l = 1e-160 -> -2/l^2 = -inf):
  // diagonal must be sigma^2 directly with finite zero grads for l and p
  // (plus the +1 log-Jacobian for each <lower=0> parameter).
  {
    const std::string src = R"(
      parameters { real<lower=0> sigma; real<lower=0> l; real<lower=0> p; }
      model {
        matrix[1, 1] K = gp_periodic_cov({0.0}, sigma, l, p);
        target += K[1, 1];
      }
    )";
    const std::vector<double> theta = {std::log(1.0), std::log(1e-160),
                                       std::log(1.0)};
    const Run r = eval_model("per_single_tiny_l", src, "{}", theta);
    expect_close("per_single_tiny_l lp", r.lp,
                 1.0 + theta[0] + theta[1] + theta[2]);
    expect_close("per_single_tiny_l dsigma", r.grad[0], 3.0);
    expect_close("per_single_tiny_l dl", r.grad[1], 1.0);
    expect_close("per_single_tiny_l dp", r.grad[2], 1.0);
  }
  // Two coincident points with l = 1e-160: diagonal = 1, off-diagonal = NaN
  // matching Stan Math.
  {
    const std::string src = R"(
      parameters { real a; }
      model {
        matrix[2, 2] K = gp_periodic_cov({0.0, 0.0}, 1.0, 1e-160, 1.0);
        target += K[1, 1] + 0.0 * a;
      }
    )";
    const Run r = eval_model("per_two_tiny_l_diag", src, "{}", {0.0});
    expect_close("per_two_tiny_l_diag", r.lp, 1.0);
    const std::string src_off = R"(
      parameters { real a; }
      model {
        matrix[2, 2] K = gp_periodic_cov({0.0, 0.0}, 1.0, 1e-160, 1.0);
        target += K[1, 2] + 0.0 * a;
      }
    )";
    const Run r_off = eval_model("per_two_tiny_l_off", src_off, "{}", {0.0});
    expect_true("per_two_tiny_l_off is NaN", std::isnan(r_off.lp));
  }
  // Single vector point with +inf coordinate: diagonal = sigma^2 directly.
  {
    const std::string src = R"(
      transformed data { array[1] vector[1] x = {[positive_infinity()]'}; }
      parameters { real<lower=0> sigma; real<lower=0> l; real<lower=0> p; }
      model {
        matrix[1, 1] K = gp_periodic_cov(x, sigma, l, p);
        target += K[1, 1];
      }
    )";
    const Run r = eval_model("per_vec_single_inf", src, "{}", {0.0, 0.0, 0.0});
    expect_close("per_vec_single_inf lp", r.lp, 1.0);
    expect_close("per_vec_single_inf dsigma", r.grad[0], 3.0);
    expect_close("per_vec_single_inf dl", r.grad[1], 1.0);
    expect_close("per_vec_single_inf dp", r.grad[2], 1.0);
  }
  // Single real +inf coordinate: n == 1 never calls distance(), returns 1.
  {
    const std::string src = R"(
      parameters { real a; }
      model {
        matrix[1, 1] K = gp_periodic_cov({positive_infinity()}, 1.0, 1.0, 1.0);
        target += K[1, 1] + 0.0 * a;
      }
    )";
    const Run r = eval_model("per_real_single_inf", src, "{}", {0.0});
    expect_close("per_real_single_inf", r.lp, 1.0);
  }
  // Empty arrays return 0x0 or 0xM matrices cleanly.
  {
    const std::string src = R"(
      transformed data {
        array[0] real e0;
        array[2] real e2 = {0.0, 1.0};
      }
      parameters { real<lower=0> s; real<lower=0> l; real<lower=0> p; }
      model {
        target += sum(gp_periodic_cov(e0, s, l, p));
        target += sum(gp_periodic_cov(e0, e2, s, l, p));
        target += sum(gp_periodic_cov(e2, e0, s, l, p));
        target += sum(gp_exp_quad_cov(e0, e2, s, l));
        target += sum(gp_exponential_cov(e2, e0, s, l));
        target += sum(gp_matern32_cov(e0, e2, s, l));
        target += sum(gp_matern52_cov(e2, e0, s, l));
      }
    )";
    const Run r = eval_model("gp_empty", src, "{}", {0.0, 0.0, 0.0});
    expect_close("gp_empty lp", r.lp, 0.0);
    expect_close("gp_empty g0", r.grad[0], 1.0);
    expect_close("gp_empty g1", r.grad[1], 1.0);
    expect_close("gp_empty g2", r.grad[2], 1.0);
  }
}

void test_matern52_large_scale() {
  // Ensure inv_l_sq_5_3 * d2 matches Stan Math at x = 1e154 (0.0 instead of
  // Inf * 0 = NaN from square(r) / 3.0).
  const std::vector<double> x1 = {0.0}, x2 = {1e154};
  const Eigen::MatrixXd want_l1 = stan::math::gp_matern52_cov(x1, x2, 1.0, 1.0);
  const Eigen::MatrixXd want_llarge =
      stan::math::gp_matern52_cov(x1, x2, 1.0, 1e154);
  const std::vector<Eigen::VectorXd> v1 = {
      (Eigen::VectorXd(1) << 0.0).finished()};
  const std::vector<Eigen::VectorXd> v2 = {
      (Eigen::VectorXd(1) << 1e154).finished()};
  const Eigen::MatrixXd want_ard =
      stan::math::gp_matern52_cov(v1, v2, 1.0, std::vector<double>{1e154});
  {
    const std::string src = R"(
      parameters { real a; }
      model {
        matrix[1, 1] K1 = gp_matern52_cov({0.0}, {1e154}, 1.0, 1.0);
        matrix[1, 1] K2 = gp_matern52_cov({0.0}, {1e154}, 1.0, 1e154);
        target += K1[1, 1] + 10.0 * K2[1, 1] + 0.0 * a;
      }
    )";
    const Run r = eval_model("m52_large_real", src, "{}", {0.0});
    expect_close("m52_large_real", r.lp,
                 want_l1(0, 0) + 10.0 * want_llarge(0, 0));
  }
  {
    const std::string src = R"(
      transformed data {
        array[1] vector[1] x1 = {[0.0]'};
        array[1] vector[1] x2 = {[1e154]'};
      }
      parameters { real a; }
      model {
        matrix[1, 1] K1 = gp_matern52_cov(x1, x2, 1.0, 1.0);
        matrix[1, 1] K2 = gp_matern52_cov(x1, x2, 1.0, {1.0});
        matrix[1, 1] K3 = gp_matern52_cov(x1, x2, 1.0, {1e154});
        target += K1[1, 1] + K2[1, 1] + 10.0 * K3[1, 1] + 0.0 * a;
      }
    )";
    const Run r = eval_model("m52_large_vec", src, "{}", {0.0});
    expect_close("m52_large_vec", r.lp, 10.0 * want_ard(0, 0));
  }
}

void test_active_coincident_and_activity_masks() {
  // Active x1 == x2 coincident points: gradients must stay finite and match
  // Stan Math.
  const std::string src = R"(
    parameters {
      array[2] vector[2] x1;
      array[2] vector[2] x2;
      real<lower=0> sigma;
      real<lower=0> l;
      real<lower=0> p;
    }
    model {
      matrix[2, 2] w = [[1.1, 0.7], [-0.4, 1.3]];
      target += sum(w .* gp_exp_quad_cov(x1, x2, sigma, l));
      target += sum(w .* gp_exponential_cov(x1, x2, sigma, l));
      target += sum(w .* gp_matern32_cov(x1, x2, sigma, l));
      target += sum(w .* gp_matern52_cov(x1, x2, sigma, l));
      target += sum(w .* gp_periodic_cov(x1, x2, sigma, l, p));
      target += sum(w .* gp_periodic_cov(x1, sigma, l, p));
    }
  )";
  // Set x1 == x2 identically!
  const std::vector<double> theta = {0.2, -0.3, 1.1, 0.5,  0.2, -0.3,
                                     1.1, 0.5,  0.1, -0.2, 0.4};
  const Run r = eval_model("gp_active_coincident", src, "{}", theta);
  expect_true("gp_active_coincident lp finite", std::isfinite(r.lp));
  for (size_t i = 0; i < r.grad.size(); ++i)
    expect_true("gp_active_coincident grad finite", std::isfinite(r.grad[i]));

  // Check against Stan Math rev tape.
  stan::math::nested_rev_autodiff nested;
  using Var = stan::math::var;
  using VarV = Eigen::Matrix<Var, -1, 1>;
  using VarM = Eigen::Matrix<Var, -1, -1>;
  std::vector<VarV> vx1(2, VarV(2)), vx2(2, VarV(2));
  for (int i = 0; i < 2; ++i)
    for (int d = 0; d < 2; ++d) {
      vx1[i](d) = theta[i * 2 + d];
      vx2[i](d) = theta[4 + i * 2 + d];
    }
  Var vs = std::exp(theta[8]), vl = std::exp(theta[9]),
      vp = std::exp(theta[10]);
  Eigen::MatrixXd w(2, 2);
  w << 1.1, 0.7, -0.4, 1.3;
  VarM s = stan::math::gp_exp_quad_cov(vx1, vx2, vs, vl) +
           stan::math::gp_exponential_cov(vx1, vx2, vs, vl) +
           stan::math::gp_matern32_cov(vx1, vx2, vs, vl) +
           stan::math::gp_matern52_cov(vx1, vx2, vs, vl) +
           stan::math::gp_periodic_cov(vx1, vx2, vs, vl, vp) +
           stan::math::gp_periodic_cov(vx1, vs, vl, vp);
  Var obj = stan::math::sum(stan::math::elt_multiply(w, s));
  stan::math::grad(obj.vi_);
  expect_close("gp_active_coincident lp", r.lp,
               obj.val() + theta[8] + theta[9] + theta[10]);
  for (int i = 0; i < 2; ++i)
    for (int d = 0; d < 2; ++d) {
      expect_close("gp_active_coincident dx1", r.grad[i * 2 + d],
                   vx1[i](d).adj());
      expect_close("gp_active_coincident dx2", r.grad[4 + i * 2 + d],
                   vx2[i](d).adj());
    }
  expect_close("gp_active_coincident dsigma", r.grad[8],
               vs.adj() * vs.val() + 1.0);
  expect_close("gp_active_coincident dl", r.grad[9], vl.adj() * vl.val() + 1.0);
  expect_close("gp_active_coincident dp", r.grad[10],
               vp.adj() * vp.val() + 1.0);

  // Activity combinations for periodic and cross kernels (inactive vs active
  // sigma, l, p on data locations).
  for (int mask = 1; mask < 8; ++mask) {
    const bool as = (mask & 1) != 0, al = (mask & 2) != 0, ap = (mask & 4) != 0;
    std::string params = "parameters {";
    if (as) params += " real<lower=0> sigma;";
    if (al) params += " real<lower=0> l;";
    if (ap) params += " real<lower=0> p;";
    params += " }";
    const std::string s_arg = as ? "sigma" : "1.3";
    const std::string l_arg = al ? "l" : "0.8";
    const std::string p_arg = ap ? "p" : "2.5";
    const std::string msrc =
        "transformed data { array[3] real x1 = {0.0, 0.7, 1.9}; "
        "array[2] real x2 = {0.0, 1.2}; matrix[3, 2] w = [[1.1, -0.3], "
        "[0.5, 0.9], [-0.2, 1.4]]; matrix[3, 3] ws = [[1.0, 0.2, -0.1], "
        "[0.3, 0.8, 0.4], [-0.2, 0.5, 1.1]]; }\n" +
        params +
        "\nmodel {\n"
        "  target += sum(ws .* gp_periodic_cov(x1, " +
        s_arg + ", " + l_arg + ", " + p_arg +
        "));\n"
        "  target += sum(w .* gp_periodic_cov(x1, x2, " +
        s_arg + ", " + l_arg + ", " + p_arg +
        "));\n"
        "  target += sum(w .* gp_exp_quad_cov(x1, x2, " +
        s_arg + ", " + l_arg +
        "));\n"
        "  target += sum(w .* gp_exponential_cov(x1, x2, " +
        s_arg + ", " + l_arg +
        "));\n"
        "  target += sum(w .* gp_matern32_cov(x1, x2, " +
        s_arg + ", " + l_arg +
        "));\n"
        "  target += sum(w .* gp_matern52_cov(x1, x2, " +
        s_arg + ", " + l_arg +
        "));\n"
        "}\n";
    std::vector<double> q;
    if (as) q.push_back(std::log(1.3));
    if (al) q.push_back(std::log(0.8));
    if (ap) q.push_back(std::log(2.5));
    const Run mr = eval_model("gp_mask_" + std::to_string(mask), msrc, "{}", q);
    stan::math::nested_rev_autodiff mnested;
    Var ms = 1.3, ml = 0.8, mp = 2.5;
    const std::vector<double> rx1 = {0.0, 0.7, 1.9}, rx2 = {0.0, 1.2};
    Eigen::MatrixXd mw(3, 2), mws(3, 3);
    mw << 1.1, -0.3, 0.5, 0.9, -0.2, 1.4;
    mws << 1.0, 0.2, -0.1, 0.3, 0.8, 0.4, -0.2, 0.5, 1.1;
    Var mo = stan::math::sum(stan::math::elt_multiply(
                 mws, stan::math::gp_periodic_cov(rx1, ms, ml, mp))) +
             stan::math::sum(stan::math::elt_multiply(
                 mw, stan::math::gp_periodic_cov(rx1, rx2, ms, ml, mp) +
                         stan::math::gp_exp_quad_cov(rx1, rx2, ms, ml) +
                         stan::math::gp_exponential_cov(rx1, rx2, ms, ml) +
                         stan::math::gp_matern32_cov(rx1, rx2, ms, ml) +
                         stan::math::gp_matern52_cov(rx1, rx2, ms, ml)));
    stan::math::grad(mo.vi_);
    const std::string tag = "gp_mask_" + std::to_string(mask);
    double jac = 0.0;
    for (double qi : q) jac += qi;
    expect_close(tag + " lp", mr.lp, mo.val() + jac);
    size_t idx = 0;
    if (as)
      expect_close(tag + " dsigma", mr.grad[idx++], ms.adj() * ms.val() + 1.0);
    if (al)
      expect_close(tag + " dl", mr.grad[idx++], ml.adj() * ml.val() + 1.0);
    if (ap)
      expect_close(tag + " dp", mr.grad[idx++], mp.adj() * mp.val() + 1.0);
  }
}

void test_error_messages() {
  expect_err(
      "err_per_sigma",
      "parameters { real a; } model { target += "
      "sum(gp_periodic_cov({0.0, 1.0}, -1.0, 1.0, 1.0)); a ~ std_normal(); }",
      "{}", {0.0},
      "gp_periodic_cov: signal standard deviation is -1, but must be "
      "positive!");
  expect_err(
      "err_per_l",
      "parameters { real a; } model { target += "
      "sum(gp_periodic_cov({0.0, 1.0}, 1.0, 0.0, 1.0)); a ~ std_normal(); }",
      "{}", {0.0}, "gp_periodic_cov: length-scale is 0, but must be positive!");
  expect_err(
      "err_per_p",
      "parameters { real a; } model { target += "
      "sum(gp_periodic_cov({0.0, 1.0}, 1.0, 1.0, -2.0)); a ~ std_normal(); }",
      "{}", {0.0}, "gp_periodic_cov: period is -2, but must be positive!");
  expect_err("err_per_inf_sq",
             "parameters { real a; } model { target += "
             "sum(gp_periodic_cov({positive_infinity(), 0.0}, 1.0, 1.0, 1.0)); "
             "a ~ std_normal(); }",
             "{}", {0.0}, "distance: x2 is inf, but must be finite!");
  expect_err("err_per_inf_cross",
             "parameters { real a; } model { target += "
             "sum(gp_periodic_cov({positive_infinity()}, {0.0}, 1.0, 1.0, "
             "1.0)); a ~ std_normal(); }",
             "{}", {0.0}, "distance: x1 is inf, but must be finite!");
  expect_err("err_eq_inf_x1",
             "parameters { real a; } model { target += "
             "sum(gp_exp_quad_cov({positive_infinity()}, {0.0}, 1.0, 1.0)); a "
             "~ std_normal(); }",
             "{}", {0.0}, "squared_distance: x1 is inf, but must be finite!");
  expect_err("err_eq_inf_x2",
             "parameters { real a; } model { target += "
             "sum(gp_exp_quad_cov({0.0}, {positive_infinity()}, 1.0, 1.0)); a "
             "~ std_normal(); }",
             "{}", {0.0}, "squared_distance: x2 is inf, but must be finite!");
  expect_err("err_exp_inf_x1",
             "parameters { real a; } model { target += "
             "sum(gp_exponential_cov({positive_infinity()}, {0.0}, 1.0, 1.0)); "
             "a ~ std_normal(); }",
             "{}", {0.0}, "distance: x1 is inf, but must be finite!");
  expect_err("err_m32_inf_x2",
             "parameters { real a; } model { target += "
             "sum(gp_matern32_cov({0.0}, {positive_infinity()}, 1.0, 1.0)); a "
             "~ std_normal(); }",
             "{}", {0.0}, "distance: x2 is inf, but must be finite!");
  expect_err("err_m52_inf_x1",
             "parameters { real a; } model { target += "
             "sum(gp_matern52_cov({positive_infinity()}, {0.0}, 1.0, 1.0)); a "
             "~ std_normal(); }",
             "{}", {0.0}, "squared_distance: x1 is inf, but must be finite!");
  expect_err(
      "err_m32_ard_bad_l",
      "transformed data { array[2] vector[2] x = {[0,0]',[1,1]'}; } "
      "parameters { real a; } model { target += sum(gp_matern32_cov(x, x, 1.0, "
      "{1.0, -1.0})); a ~ std_normal(); }",
      "{}", {0.0},
      "gp_matern_32_cov: length scale[2] is -1, but must be positive finite!");
  expect_err("err_m52_nan_x2",
             "transformed data { array[2] real x1 = {0.0, 1.0}; array[1] real "
             "x2 = {not_a_number()}; } "
             "parameters { real a; } model { target += sum(gp_matern52_cov(x1, "
             "x2, 1.0, 1.0)); a ~ std_normal(); }",
             "{}", {0.0}, "gp_matern52_cov: x1 is nan, but must be not nan!");
  expect_err("err_eq_ard_size",
             "transformed data { array[2] vector[2] x = {[0,0]',[1,1]'}; } "
             "parameters { real a; } model { target += sum(gp_exp_quad_cov(x, "
             "x, 1.0, {1.0})); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_exp_quad_cov: x dimension (2) and number of length scales (1) "
             "must match in size");
  // Exercise OP_GP_COV directly with N=0 (empty ARD matrix) because StanLIR
  // may fold sum() over a 0x0 matrix before invoking the kernel.
  {
    const Kernel* k = find_kernel(OP_GP_COV);
    if (!k || !k->forward) {
      std::printf("FAIL err_eq_ard_empty: OP_GP_COV missing\n");
      ++failures;
    } else {
      const auto check_empty_ard = [&](const char* name, double sigma,
                                       std::vector<double> ls,
                                       const std::string& want) {
        const int32_t idata[2] = {0, 2};
        KernelCtx ctx{};
        ctx.variant = GpCovMode{kGpExpQuad, /*per_dimension=*/true,
                                /*cross=*/false}
                          .byte();
        ctx.n_in = 3;
        ctx.idata = idata;
        ctx.n_idata = 2;
        ctx.in[0] = {nullptr, 0};
        ctx.in[1] = {&sigma, 1};
        ctx.in[2] = {ls.data(), static_cast<int64_t>(ls.size())};
        std::string got;
        try {
          k->forward(ctx);
        } catch (const std::exception& e) {
          got = e.what();
        }
        if (got != want) {
          std::printf("FAIL %s:\n  got : '%s'\n  want: '%s'\n", name,
                      got.c_str(), want.c_str());
          ++failures;
        }
      };
      check_empty_ard(
          "err_eq_ard_empty_sigma", 0.0, {1.0, 1.0},
          "gp_exp_quad_cov: magnitude is 0, but must be positive finite!");
      check_empty_ard(
          "err_eq_ard_empty_ls", 1.0, {1.0, -1.0},
          "gp_exp_quad_cov: length scale[2] is -1, but must be positive "
          "finite!");
    }
  }
}

void test_gp_dot_prod_cov() {
  using Var = stan::math::var;
  using VarV = Eigen::Matrix<Var, -1, 1>;
  using VarM = Eigen::Matrix<Var, -1, -1>;

  const std::vector<double> rx1 = {-0.7, 0.4, 1.3};
  const std::vector<double> rx2 = {0.2, -1.1};
  const std::vector<Eigen::VectorXd> vx1d = {
      (Eigen::VectorXd(2) << 0.1, -0.4).finished(),
      (Eigen::VectorXd(2) << 1.3, 0.7).finished(),
      (Eigen::VectorXd(2) << -0.6, 1.1).finished()};
  const std::vector<Eigen::VectorXd> vx2d = {
      (Eigen::VectorXd(2) << 0.4, 0.2).finished(),
      (Eigen::VectorXd(2) << -0.9, -0.3).finished()};
  Eigen::MatrixXd ws(3, 3), wc(3, 2);
  ws << 1.0, 0.2, -0.1, 0.3, 0.8, 0.4, -0.2, 0.5, 1.1;
  wc << 1.1, -0.4, 0.6, 1.3, -0.8, 0.5;
  const double s0 = 1.25;

  // All 4 overloads, all active/data combinations of (x1, [x2,] sigma).
  for (int mask = 1; mask < 8; ++mask) {
    const bool ax1 = (mask & 1) != 0;
    const bool ax2 = (mask & 2) != 0;
    const bool as = (mask & 4) != 0;

    std::string td = "transformed data {";
    if (!ax1) {
      td += " array[3] real r1 = {-0.7, 0.4, 1.3};";
      td +=
          " array[3] vector[2] v1 = {[0.1, -0.4]', [1.3, 0.7]', [-0.6, 1.1]'};";
    }
    if (!ax2) {
      td += " array[2] real r2 = {0.2, -1.1};";
      td += " array[2] vector[2] v2 = {[0.4, 0.2]', [-0.9, -0.3]'};";
    }
    td +=
        " matrix[3, 3] ws = [[1.0, 0.2, -0.1], [0.3, 0.8, 0.4], [-0.2, 0.5, "
        "1.1]];"
        " matrix[3, 2] wc = [[1.1, -0.4], [0.6, 1.3], [-0.8, 0.5]]; }\n";
    std::string params = "parameters {";
    if (ax1) params += " array[3] real r1; array[3] vector[2] v1;";
    if (ax2) params += " array[2] real r2; array[2] vector[2] v2;";
    if (as) params += " real<lower=0> sigma;";
    params += " }\n";
    const std::string s_arg = as ? "sigma" : "1.25";
    const std::string src =
        td + params +
        "model {\n"
        "  matrix[3, 3] Ks_r = gp_dot_prod_cov(r1, " +
        s_arg +
        ");\n"
        "  matrix[3, 3] Ks_v = gp_dot_prod_cov(v1, " +
        s_arg +
        ");\n"
        "  matrix[3, 2] Kc_r = gp_dot_prod_cov(r1, r2, " +
        s_arg +
        ");\n"
        "  matrix[3, 2] Kc_v = gp_dot_prod_cov(v1, v2, " +
        s_arg +
        ");\n"
        "  for (j in 1:3) for (i in (j + 1):3) {\n"
        "    if (Ks_r[i, j] != Ks_r[j, i]) reject(\"Ks_r asymmetric\");\n"
        "    if (Ks_v[i, j] != Ks_v[j, i]) reject(\"Ks_v asymmetric\");\n"
        "  }\n"
        "  target += sum(ws .* Ks_r) + sum(ws .* Ks_v)"
        " + sum(wc .* Kc_r) + sum(wc .* Kc_v);\n"
        "}\n";
    std::vector<double> q;
    if (ax1) {
      for (double x : rx1) q.push_back(x);
      for (const auto& v : vx1d) {
        q.push_back(v(0));
        q.push_back(v(1));
      }
    }
    if (ax2) {
      for (double x : rx2) q.push_back(x);
      for (const auto& v : vx2d) {
        q.push_back(v(0));
        q.push_back(v(1));
      }
    }
    if (as) q.push_back(std::log(s0));
    const std::string tag = "gp_dp_mask_" + std::to_string(mask);
    const Run r = eval_model(tag, src, "{}", q);

    stan::math::nested_rev_autodiff nested;
    std::vector<Var> vr1, vr2;
    std::vector<VarV> vv1, vv2;
    if (ax1) {
      for (double x : rx1) vr1.emplace_back(x);
      for (const auto& v : vx1d) vv1.emplace_back(v.cast<Var>());
    }
    if (ax2) {
      for (double x : rx2) vr2.emplace_back(x);
      for (const auto& v : vx2d) vv2.emplace_back(v.cast<Var>());
    }
    Var vs = s0;
    const auto eval_obj = [&](const auto& p_r1, const auto& p_r2,
                              const auto& p_v1, const auto& p_v2) {
      VarM ksr = stan::math::gp_dot_prod_cov(p_r1, vs);
      VarM ksv = stan::math::gp_dot_prod_cov(p_v1, vs);
      VarM kcr = stan::math::gp_dot_prod_cov(p_r1, p_r2, vs);
      VarM kcv = stan::math::gp_dot_prod_cov(p_v1, p_v2, vs);
      return stan::math::sum(stan::math::elt_multiply(ws, ksr + ksv)) +
             stan::math::sum(stan::math::elt_multiply(wc, kcr + kcv));
    };
    Var obj;
    if (ax1 && ax2)
      obj = eval_obj(vr1, vr2, vv1, vv2);
    else if (ax1 && !ax2)
      obj = eval_obj(vr1, rx2, vv1, vx2d);
    else if (!ax1 && ax2)
      obj = eval_obj(rx1, vr2, vx1d, vv2);
    else
      obj = eval_obj(rx1, rx2, vx1d, vx2d);
    stan::math::grad(obj.vi_);
    const double jac = as ? std::log(s0) : 0.0;
    expect_close(tag + " lp", r.lp, obj.val() + jac);
    size_t idx = 0;
    if (ax1) {
      for (int i = 0; i < 3; ++i)
        expect_close(tag + " dr1", r.grad[idx++], vr1[i].adj());
      for (int i = 0; i < 3; ++i)
        for (int d = 0; d < 2; ++d)
          expect_close(tag + " dv1", r.grad[idx++], vv1[i](d).adj());
    }
    if (ax2) {
      for (int i = 0; i < 2; ++i)
        expect_close(tag + " dr2", r.grad[idx++], vr2[i].adj());
      for (int i = 0; i < 2; ++i)
        for (int d = 0; d < 2; ++d)
          expect_close(tag + " dv2", r.grad[idx++], vv2[i](d).adj());
    }
    if (as) expect_close(tag + " dsigma", r.grad[idx++], vs.adj() * s0 + 1.0);
  }

  // sigma == 0 is valid (check_nonnegative, not check_positive).
  {
    const std::string src = R"(
      parameters { array[2] real x; array[2] vector[2] v; real sigma; }
      model {
        target += sum(gp_dot_prod_cov(x, sigma));
        target += sum(gp_dot_prod_cov(x, x, sigma));
        target += sum(gp_dot_prod_cov(v, sigma));
        target += sum(gp_dot_prod_cov(v, v, sigma));
      }
    )";
    const std::vector<double> q = {0.5, -1.2, 0.3, 0.7, -0.4, 0.8, 0.0};
    const Run r = eval_model("gp_dp_sigma_zero", src, "{}", q);
    stan::math::nested_rev_autodiff nested;
    std::vector<Var> vx = {q[0], q[1]};
    std::vector<VarV> vv = {(VarV(2) << q[2], q[3]).finished(),
                            (VarV(2) << q[4], q[5]).finished()};
    Var vs = 0.0;
    Var obj = stan::math::sum(stan::math::gp_dot_prod_cov(vx, vs)) +
              stan::math::sum(stan::math::gp_dot_prod_cov(vx, vx, vs)) +
              stan::math::sum(stan::math::gp_dot_prod_cov(vv, vs)) +
              stan::math::sum(stan::math::gp_dot_prod_cov(vv, vv, vs));
    stan::math::grad(obj.vi_);
    expect_close("gp_dp_sigma_zero lp", r.lp, obj.val());
    expect_close("gp_dp_sigma_zero dx0", r.grad[0], vx[0].adj());
    expect_close("gp_dp_sigma_zero dx1", r.grad[1], vx[1].adj());
    for (int i = 0; i < 2; ++i)
      for (int d = 0; d < 2; ++d)
        expect_close("gp_dp_sigma_zero dv", r.grad[2 + i * 2 + d],
                     vv[i](d).adj());
    expect_close("gp_dp_sigma_zero dsigma", r.grad[6], 0.0);
  }

  // Empty arrays and zero-length vector elements.
  {
    const std::string src = R"(
      transformed data {
        array[0] real er0;
        array[2] real er2 = {0.5, 1.5};
        array[0] vector[2] ev0;
        array[2] vector[2] ev2 = {[0.5, -1.0]', [1.5, 2.0]'};
        array[2] vector[0] evd0;
      }
      parameters { real<lower=0> s; }
      model {
        target += sum(gp_dot_prod_cov(er0, s));
        target += sum(gp_dot_prod_cov(er0, er2, s));
        target += sum(gp_dot_prod_cov(er2, er0, s));
        target += sum(gp_dot_prod_cov(ev0, s));
        target += sum(gp_dot_prod_cov(ev0, ev2, s));
        target += sum(gp_dot_prod_cov(ev2, ev0, s));
        target += sum(gp_dot_prod_cov(evd0, s));
        target += sum(gp_dot_prod_cov(evd0, evd0, s));
      }
    )";
    const double s = 1.5;
    const Run r = eval_model("gp_dp_empty", src, "{}", {std::log(s)});
    // Two 2x2 matrices of sigma^2 from evd0 (8 entries total) + log Jacobian.
    expect_close("gp_dp_empty lp", r.lp, 8.0 * s * s + std::log(s));
    expect_close("gp_dp_empty ds", r.grad[0], 16.0 * s * s + 1.0);
  }

  // Domain errors matching Stan Math messages and check order.
  expect_err("err_dp_neg_sigma_r",
             "parameters { real a; } model { target += "
             "sum(gp_dot_prod_cov({0.0, 1.0}, -1.0)); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_dot_prod_cov: sigma is -1, but must be nonnegative!");
  expect_err("err_dp_neg_sigma_rc",
             "parameters { real a; } model { target += "
             "sum(gp_dot_prod_cov({0.0}, {1.0}, -1.0)); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_dot_prod_cov: sigma is -1, but must be nonnegative!");
  expect_err(
      "err_dp_neg_sigma_v",
      "transformed data { array[1] vector[1] x = {[0.0]'}; } "
      "parameters { real a; } model { target += sum(gp_dot_prod_cov(x, -1.0)); "
      "a ~ std_normal(); }",
      "{}", {0.0}, "gp_dot_prod_cov: sigma is -1, but must be nonnegative!");
  expect_err("err_dp_neg_sigma_vc",
             "transformed data { array[1] vector[1] x = {[0.0]'}; } "
             "parameters { real a; } model { target += sum(gp_dot_prod_cov(x, "
             "x, -1.0)); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_dot_prod_cov: sigma is -1, but must be nonnegative!");
  expect_err("err_dp_nan_sigma_r",
             "parameters { real a; } model { target += "
             "sum(gp_dot_prod_cov({0.0, 1.0}, not_a_number())); a ~ "
             "std_normal(); }",
             "{}", {0.0},
             "gp_dot_prod_cov: sigma is nan, but must be nonnegative!");
  expect_err("err_dp_nan_sigma_v",
             "transformed data { array[1] vector[1] x = {[0.0]'}; } "
             "parameters { real a; } model { target += sum(gp_dot_prod_cov(x, "
             "not_a_number())); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_dot_prod_cov: sigma is nan, but must be not nan!");
  expect_err("err_dp_inf_sigma",
             "parameters { real a; } model { target += "
             "sum(gp_dot_prod_cov({0.0}, positive_infinity())); a ~ "
             "std_normal(); }",
             "{}", {0.0}, "gp_dot_prod_cov: sigma is inf, but must be finite!");
  expect_err("err_dp_inf_x_r",
             "parameters { real a; } model { target += "
             "sum(gp_dot_prod_cov({0.0, positive_infinity()}, 1.0)); a ~ "
             "std_normal(); }",
             "{}", {0.0}, "gp_dot_prod_cov: x[2] is inf, but must be finite!");
  expect_err("err_dp_nan_x2_r",
             "parameters { real a; } model { target += "
             "sum(gp_dot_prod_cov({0.0}, {not_a_number()}, 1.0)); a ~ "
             "std_normal(); }",
             "{}", {0.0}, "gp_dot_prod_cov: x2[1] is nan, but must be finite!");
  expect_err("err_dp_nan_x_v",
             "transformed data { array[1] vector[2] x = {[0.0, "
             "not_a_number()]'}; } parameters { real a; } model { target += "
             "sum(gp_dot_prod_cov(x, 1.0)); a ~ std_normal(); }",
             "{}", {0.0}, "gp_dot_prod_cov: x[2] is nan, but must be not nan!");
  expect_err("err_dp_inf_x_v",
             "transformed data { array[1] vector[2] x = {[0.0, "
             "positive_infinity()]'}; } parameters { real a; } model { target "
             "+= sum(gp_dot_prod_cov(x, 1.0)); a ~ std_normal(); }",
             "{}", {0.0}, "gp_dot_prod_cov: x[2] is inf, but must be finite!");
  expect_err("err_dp_inf_x1_v",
             "transformed data { array[1] vector[2] x1 = {[0.0, "
             "positive_infinity()]'}; array[1] vector[2] x2 = {[0.0, 1.0]'}; } "
             "parameters { real a; } model { target += sum(gp_dot_prod_cov(x1, "
             "x2, 1.0)); a ~ std_normal(); }",
             "{}", {0.0}, "gp_dot_prod_cov: x1[2] is inf, but must be finite!");
  expect_err("err_dp_nan_x2_v",
             "transformed data { array[1] vector[2] x1 = {[0.0, 1.0]'}; "
             "array[1] vector[2] x2 = {[not_a_number(), 1.0]'}; } "
             "parameters { real a; } model { target += sum(gp_dot_prod_cov(x1, "
             "x2, 1.0)); a ~ std_normal(); }",
             "{}", {0.0}, "gp_dot_prod_cov: x2[1] is nan, but must be finite!");
  expect_err("err_dp_inf_empty_x2",
             "transformed data { array[0] real x1; array[1] real x2 = "
             "{positive_infinity()}; } parameters { real a; } model { target "
             "+= sum(gp_dot_prod_cov(x1, x2, 1.0)); a ~ std_normal(); }",
             "{}", {0.0}, "gp_dot_prod_cov: x2[1] is inf, but must be finite!");
  expect_err("err_dp_cross_vec_dim",
             "transformed data { array[1] vector[2] x1 = {[0.0, 1.0]'}; "
             "array[1] vector[3] x2 = {[0.0, 1.0, 2.0]'}; } "
             "parameters { real a; } model { target += sum(gp_dot_prod_cov(x1, "
             "x2, 1.0)); a ~ std_normal(); }",
             "{}", {0.0},
             "dot_product: size of v1 (2) and size of v2 (3) must match in "
             "size");
  expect_err("err_eq_cross_vec_dim_2v3",
             "transformed data { array[1] vector[2] x1 = {[0.0, 1.0]'}; "
             "array[1] vector[3] x2 = {[0.0, 1.0, 2.0]'}; } "
             "parameters { real a; } model { target += sum(gp_exp_quad_cov(x1, "
             "x2, 1.0, 1.0)); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_exp_quad_cov: x1's row (2) and x2's other row (3) must match "
             "in size");
  expect_err("err_eq_cross_vec_dim_3v2",
             "transformed data { array[1] vector[3] x1 = {[0.0, 1.0, 2.0]'}; "
             "array[1] vector[2] x2 = {[0.0, 1.0]'}; } "
             "parameters { real a; } model { target += sum(gp_exp_quad_cov(x1, "
             "x2, 1.0, 1.0)); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_exp_quad_cov: x1's row (3) and x2's other row (2) must match "
             "in size");
  expect_err("err_m52_cross_vec_dim_2v3",
             "transformed data { array[1] vector[2] x1 = {[0.0, 1.0]'}; "
             "array[1] vector[3] x2 = {[0.0, 1.0, 2.0]'}; } "
             "parameters { real a; } model { target += "
             "sum(gp_matern52_cov(x1, x2, 1.0, 1.0)); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_matern52_cov: x1's row (2) and x2's other row (3) must match "
             "in size");
  expect_err("err_m52_cross_vec_dim_3v2",
             "transformed data { array[1] vector[3] x1 = {[0.0, 1.0, 2.0]'}; "
             "array[1] vector[2] x2 = {[0.0, 1.0]'}; } "
             "parameters { real a; } model { target += "
             "sum(gp_matern52_cov(x1, x2, 1.0, 1.0)); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_matern52_cov: x1's row (3) and x2's other row (2) must match "
             "in size");
  expect_err("err_per_cross_vec_dim_2v3",
             "transformed data { array[1] vector[2] x1 = {[0.0, 1.0]'}; "
             "array[1] vector[3] x2 = {[0.0, 1.0, 2.0]'}; } "
             "parameters { real a; } model { target += "
             "sum(gp_periodic_cov(x1, x2, 1.0, 1.0, 1.0)); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_periodic_cov: x1's row (2) and x2's other row (3) must match "
             "in size");
  expect_err("err_per_cross_vec_dim_3v2",
             "transformed data { array[1] vector[3] x1 = {[0.0, 1.0, 2.0]'}; "
             "array[1] vector[2] x2 = {[0.0, 1.0]'}; } "
             "parameters { real a; } model { target += "
             "sum(gp_periodic_cov(x1, x2, 1.0, 1.0, 1.0)); a ~ std_normal(); }",
             "{}", {0.0},
             "gp_periodic_cov: x1's row (3) and x2's other row (2) must match "
             "in size");
}

void test_ard_and_location_activity() {
  using Var = stan::math::var;
  using VarV = Eigen::Matrix<Var, -1, 1>;
  const std::vector<Eigen::VectorXd> x1d = {
      (Eigen::VectorXd(2) << 0.1, -0.4).finished(),
      (Eigen::VectorXd(2) << 1.3, 0.7).finished(),
      (Eigen::VectorXd(2) << -0.6, 1.1).finished()};
  const std::vector<Eigen::VectorXd> x2d = {
      (Eigen::VectorXd(2) << 0.4, 0.2).finished(),
      (Eigen::VectorXd(2) << -0.9, -0.3).finished()};
  const double s0 = 1.25, l0 = 0.7, l1 = 1.4, p0 = 2.3;
  Eigen::MatrixXd w(3, 2);
  w << 1.1, -0.4, 0.6, 1.3, -0.8, 0.5;
  for (int xmask = 0; xmask < 4; ++xmask) {
    const bool ax1 = (xmask & 1) != 0, ax2 = (xmask & 2) != 0;
    std::string td = "transformed data {";
    if (!ax1)
      td +=
          " array[3] vector[2] x1 = {[0.1, -0.4]', [1.3, 0.7]', [-0.6, 1.1]'};";
    if (!ax2) td += " array[2] vector[2] x2 = {[0.4, 0.2]', [-0.9, -0.3]'};";
    td += " matrix[3, 2] w = [[1.1, -0.4], [0.6, 1.3], [-0.8, 0.5]]; }\n";
    std::string params = "parameters {";
    if (ax1) params += " array[3] vector[2] x1;";
    if (ax2) params += " array[2] vector[2] x2;";
    params +=
        " real<lower=0> sigma; array[2] real<lower=0> l; real<lower=0> p; }\n";
    const std::string src =
        td + params +
        "model {\n"
        "  target += sum(w .* gp_exp_quad_cov(x1, x2, sigma, l));\n"
        "  target += sum(w .* gp_exponential_cov(x1, x2, sigma, l));\n"
        "  target += sum(w .* gp_matern32_cov(x1, x2, sigma, l));\n"
        "  target += sum(w .* gp_matern52_cov(x1, x2, sigma, l));\n"
        "  target += sum(w .* gp_periodic_cov(x1, x2, sigma, l[1], p));\n"
        "}\n";
    std::vector<double> q;
    if (ax1)
      for (const auto& v : x1d) {
        q.push_back(v(0));
        q.push_back(v(1));
      }
    if (ax2)
      for (const auto& v : x2d) {
        q.push_back(v(0));
        q.push_back(v(1));
      }
    const size_t hp_off = q.size();
    q.push_back(std::log(s0));
    q.push_back(std::log(l0));
    q.push_back(std::log(l1));
    q.push_back(std::log(p0));
    const std::string tag = "gp_ard_xmask_" + std::to_string(xmask);
    const Run r = eval_model(tag, src, "{}", q);

    stan::math::nested_rev_autodiff nested;
    std::vector<VarV> vx1, vx2;
    if (ax1)
      for (const auto& v : x1d) vx1.emplace_back(v.cast<Var>());
    if (ax2)
      for (const auto& v : x2d) vx2.emplace_back(v.cast<Var>());
    Var vs = s0, vp = p0;
    std::vector<Var> vl = {l0, l1};
    const auto eval_obj = [&](const auto& p1, const auto& p2) {
      return stan::math::sum(stan::math::elt_multiply(
          w, stan::math::gp_exp_quad_cov(p1, p2, vs, vl) +
                 stan::math::gp_exponential_cov(p1, p2, vs, vl) +
                 stan::math::gp_matern32_cov(p1, p2, vs, vl) +
                 stan::math::gp_matern52_cov(p1, p2, vs, vl) +
                 stan::math::gp_periodic_cov(p1, p2, vs, vl[0], vp)));
    };
    Var obj = ax1 ? (ax2 ? eval_obj(vx1, vx2) : eval_obj(vx1, x2d))
                  : (ax2 ? eval_obj(x1d, vx2) : eval_obj(x1d, x2d));
    stan::math::grad(obj.vi_);
    const double jac =
        q[hp_off] + q[hp_off + 1] + q[hp_off + 2] + q[hp_off + 3];
    expect_close(tag + " lp", r.lp, obj.val() + jac);
    size_t idx = 0;
    if (ax1)
      for (int i = 0; i < 3; ++i)
        for (int d = 0; d < 2; ++d)
          expect_close(tag + " dx1", r.grad[idx++], vx1[i](d).adj());
    if (ax2)
      for (int i = 0; i < 2; ++i)
        for (int d = 0; d < 2; ++d)
          expect_close(tag + " dx2", r.grad[idx++], vx2[i](d).adj());
    expect_close(tag + " dsigma", r.grad[hp_off], vs.adj() * s0 + 1.0);
    expect_close(tag + " dl0", r.grad[hp_off + 1], vl[0].adj() * l0 + 1.0);
    expect_close(tag + " dl1", r.grad[hp_off + 2], vl[1].adj() * l1 + 1.0);
    expect_close(tag + " dp", r.grad[hp_off + 3], vp.adj() * p0 + 1.0);
  }
}

}  // namespace

int main() {
  test_periodic_edges();
  test_matern52_large_scale();
  test_active_coincident_and_activity_masks();
  test_ard_and_location_activity();
  test_error_messages();
  test_gp_dot_prod_cov();
  return finish("test_stdlib_gp");
}
