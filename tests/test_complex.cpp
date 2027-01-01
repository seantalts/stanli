// End-to-end tests for front-door complex-to-real MIR desugaring:
// scalar & container complex data/parameters/TP/GQ, arithmetic, all 17
// complex elementary functions, linear algebra, indexing/slicing, control
// flow, UDFs, CmdStan write_array column names & transform_inits, interpreter
// vs JIT parity, and fail-closed refusals for unsupported complex ops.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/stanc_result.hpp>

#include <atomic>
#include <cmath>
#include <complex>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace stanli {
void ensure_kernels_registered();  // kernel_registry.cpp
}  // namespace stanli

using namespace stanli;
using C = std::complex<double>;

namespace {

void expect_near(const std::string& what, double got, double want, double tol) {
  if (std::isfinite(got) && std::isfinite(want) && std::abs(got - want) <= tol)
    return;
  ++failures;
  std::printf("FAIL %s got %.17g want %.17g (diff %.3e > tol %.3e)\n",
              what.c_str(), got, want, std::abs(got - want), tol);
}

CompiledModel compile_stan_model(const std::string& name,
                                 const std::string& code,
                                 const std::string& data_json = "{}") {
  const StancResult sr = embedded_stanc_compile(
      code.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!sr.mir) throw std::runtime_error(name + ": stanc3: " + sr.error);
  return compile_model(*sr.mir, DataMap::from_json(data_json), 1);
}

struct EvalResult {
  double lp = 0.0;
  std::vector<double> grad;
  std::vector<double> write_array;
  std::vector<std::string> wa_names;
  std::vector<std::string> unc_names;
};

EvalResult eval_both_engines(const std::string& tag, const CompiledModel& cm,
                             const std::vector<double>& q,
                             bool allow_nan = false) {
  expect_true(tag + ": n_unconstrained",
              cm.n_unconstrained == static_cast<int64_t>(q.size()));
  const auto& prog = cm.program.program;
  expect_true(tag + ": program non-null", prog != nullptr);
  if (prog->module) {
    ir::VerifyError ve;
    expect_true(
        tag + ": IR valid: " + ve.message,
        ir::verify_module(*prog->module, ir::IrStage::Core, &ve, tag.c_str()));
  }
  const int64_t n_out = prog->n_outputs();

  ir::StanLirRunner interp(prog, /*allow_native=*/false);
  std::vector<double> out_i(static_cast<size_t>(n_out), 0.0);
  std::vector<double> grad_i(q.size(), 0.0);
  const double lp_i = interp.gradient(nullptr, q.empty() ? nullptr : q.data(),
                                      out_i.empty() ? nullptr : out_i.data(),
                                      grad_i.empty() ? nullptr : grad_i.data());

  std::vector<double> grad_j(q.size(), 0.0);
  double lp_j = lp_i;
  if (ir::jit_available()) {
    ir::InterpRunner jit_runner(*prog->module, prog->ad, prog->plain_fn,
                                prog->wa_fn);
    ir::JitPolicy policy;
    policy.mode = ir::JitMode::Force;
    policy.count_runs = true;
    ir::JitEntries e;
    e.fwd =
        prog->ad.fwdbwd_fn != ir::kNone ? prog->ad.fwdbwd_fn : prog->ad.fwd_fn;
    e.bwd = prog->ad.fwdbwd_fn != ir::kNone ? ir::kNone : prog->ad.bwd_fn;
    e.write_array = prog->wa_fn;
    auto jit_code = ir::JitRunner::compile(*prog->module, e, policy, tag);
    expect_true(tag + ": grad JIT compiled", jit_code && jit_code->compiled());
    if (jit_code && jit_code->compiled()) {
      jit_runner.set_jit(jit_code);
      lp_j = jit_runner.gradient(q.empty() ? nullptr : q.data(), 1.0,
                                 grad_j.empty() ? nullptr : grad_j.data());
      expect_true(tag + ": grad JIT ran native", jit_code->jit_runs() > 0);
    }
  } else {
    ir::StanLirRunner jit(prog, /*allow_native=*/true);
    std::vector<double> out_j(static_cast<size_t>(n_out), 0.0);
    lp_j = jit.gradient(nullptr, q.empty() ? nullptr : q.data(),
                        out_j.empty() ? nullptr : out_j.data(),
                        grad_j.empty() ? nullptr : grad_j.data());
  }

  expect_near(tag + ": lp interp vs jit", lp_i, lp_j, 1e-13);
  for (size_t k = 0; k < q.size(); ++k) {
    if (allow_nan && std::isnan(grad_i[k]) && std::isnan(grad_j[k])) continue;
    if (grad_i[k] == grad_j[k]) continue;
    const double tol = 1e-13 * std::max(1e-300, std::abs(grad_i[k]));
    expect_near(tag + ": grad[" + std::to_string(k) + "] interp vs jit",
                grad_i[k], grad_j[k], tol);
  }

  EvalResult out;
  out.lp = lp_i;
  out.grad = grad_i;
  for (const auto& u : cm.unc_params) u.append_names(out.unc_names);

  if (cm.write_array && !cm.write_array->truncated) {
    const auto& wa_prog = cm.write_array->program.program;
    if (wa_prog->module) {
      ir::VerifyError ve;
      expect_true(tag + ": wa IR valid: " + ve.message,
                  ir::verify_module(*wa_prog->module, ir::IrStage::Core, &ve,
                                    (tag + ":wa").c_str()));
    }
    out.wa_names = CompiledModel::csv_names(cm.write_array->columns);
    int64_t n_cols = 0;
    for (const auto& c : cm.write_array->columns) n_cols += c.len;
    out.write_array.assign(static_cast<size_t>(n_cols), 0.0);
    std::vector<double> wa_jit(static_cast<size_t>(n_cols), 0.0);
    ir::StanLirRunner wa_i(wa_prog, false);
    wa_i.write_array(
        q.empty() ? nullptr : q.data(),
        out.write_array.empty() ? nullptr : out.write_array.data());
    if (ir::jit_available() && wa_prog->wa_fn != ir::kNone) {
      ir::InterpRunner wa_runner(*wa_prog->module, wa_prog->ad,
                                 wa_prog->plain_fn, wa_prog->wa_fn);
      ir::JitPolicy policy;
      policy.mode = ir::JitMode::Force;
      policy.count_runs = true;
      ir::JitEntries e;
      e.write_array = wa_prog->wa_fn;
      auto wa_code =
          ir::JitRunner::compile(*wa_prog->module, e, policy, tag + ":wa");
      expect_true(tag + ": wa JIT compiled", wa_code && wa_code->compiled());
      if (wa_code && wa_code->compiled()) {
        wa_runner.set_jit(wa_code);
        wa_runner.write_array(q.empty() ? nullptr : q.data(),
                              wa_jit.empty() ? nullptr : wa_jit.data());
        expect_true(tag + ": wa JIT ran native", wa_code->jit_runs() > 0);
      }
    } else {
      ir::StanLirRunner wa_j(wa_prog, true);
      wa_j.write_array(q.empty() ? nullptr : q.data(),
                       wa_jit.empty() ? nullptr : wa_jit.data());
    }
    for (size_t k = 0; k < out.write_array.size(); ++k) {
      if (allow_nan && std::isnan(out.write_array[k]) && std::isnan(wa_jit[k]))
        continue;
      if (out.write_array[k] == wa_jit[k]) continue;
      const double tol = 1e-13 * std::max(1e-300, std::abs(out.write_array[k]));
      expect_near(tag + ": wa[" + std::to_string(k) + "] interp vs jit",
                  out.write_array[k], wa_jit[k], tol);
    }
  }
  return out;
}

void check_finite_diff_grad(const std::string& tag, const CompiledModel& cm,
                            const std::vector<double>& q,
                            const std::vector<double>& grad, double eps = 1e-6,
                            double tol = 1e-5) {
  ir::StanLirRunner runner(cm.program.program, /*allow_native=*/false);
  std::vector<double> out(static_cast<size_t>(cm.program.program->n_outputs()),
                          0.0);
  std::vector<double> qp = q;
  for (size_t k = 0; k < q.size(); ++k) {
    qp[k] = q[k] + eps;
    const double lp_plus =
        runner.forward(qp.data(), out.empty() ? nullptr : out.data());
    qp[k] = q[k] - eps;
    const double lp_minus =
        runner.forward(qp.data(), out.empty() ? nullptr : out.data());
    qp[k] = q[k];
    const double fd = (lp_plus - lp_minus) / (2.0 * eps);
    const double scale = std::max(1.0, std::abs(fd));
    expect_near(tag + ": fd grad[" + std::to_string(k) + "]", grad[k], fd,
                tol * scale);
  }
}

void test_scalar_arithmetic_and_io() {
  const std::string code = R"(
    data {
      complex zd;
    }
    transformed data {
      complex td = zd + 2i - 0.5;
      complex z0 = to_complex();
      complex z1 = to_complex(3.0);
      complex z2 = to_complex(1.5, -2.5);
      complex zp_pol = polar(2.0, 0.5);
    }
    parameters {
      complex z;
      complex w;
    }
    transformed parameters {
      complex sum_zw = z + w + td;
      complex prod_zw = z * w;
      complex quot_zw = z / w;
      complex quot_zw2 = w / z;
      complex cj = conj(z);
      complex pr = proj(z);
    }
    model {
      real r_eq = (z0 == to_complex(0.0, 0.0)) ? 1.0 : -100.0;
      real r_ne = (z1 != z2) ? 1.0 : -100.0;
      target += -0.5 * norm(sum_zw) - 0.25 * abs(prod_zw)
                - 0.1 * (get_real(quot_zw) + get_imag(quot_zw2))
                - 0.2 * arg(cj) - 0.05 * norm(pr - zp_pol)
                + r_eq + r_ne;
    }
    generated quantities {
      complex zgq = quot_zw + z1 - z2;
    }
  )";
  const std::string data = R"({"zd": [1.25, -0.75]})";
  CompiledModel cm = compile_stan_model("scalar_arith", code, data);

  const std::vector<double> q = {0.6, 1.7, -2.3, 0.4};
  EvalResult res = eval_both_engines("scalar_arith", cm, q);

  const C zd(1.25, -0.75), td = zd + C(0.0, 2.0) - C(0.5, 0.0);
  const C z1(3.0, 0.0), z2(1.5, -2.5), zp_pol = std::polar(2.0, 0.5);
  const C z(0.6, 1.7), w(-2.3, 0.4);
  const C sum_zw = z + w + td;
  const C prod_zw = z * w;
  const C quot_zw = z / w;
  const C quot_zw2 = w / z;
  const C cj = std::conj(z);
  const C pr = std::proj(z);
  const double ref_lp = -0.5 * std::norm(sum_zw) - 0.25 * std::abs(prod_zw) -
                        0.1 * (quot_zw.real() + quot_zw2.imag()) -
                        0.2 * std::arg(cj) - 0.05 * std::norm(pr - zp_pol) +
                        2.0;
  expect_near("scalar_arith: lp", res.lp, ref_lp, 1e-12);
  check_finite_diff_grad("scalar_arith", cm, q, res.grad);

  const std::vector<std::string> expected_unc = {"z.real", "z.imag", "w.real",
                                                 "w.imag"};
  expect_true("scalar_arith: unc_names", res.unc_names == expected_unc);
  const std::vector<std::string> expected_wa = {
      "z.real",       "z.imag",       "w.real",        "w.imag",
      "sum_zw.real",  "sum_zw.imag",  "prod_zw.real",  "prod_zw.imag",
      "quot_zw.real", "quot_zw.imag", "quot_zw2.real", "quot_zw2.imag",
      "cj.real",      "cj.imag",      "pr.real",       "pr.imag",
      "zgq.real",     "zgq.imag"};
  expect_true("scalar_arith: wa_names", res.wa_names == expected_wa);
  const C zgq = quot_zw + z1 - z2;
  expect_near("scalar_arith: zgq.re", res.write_array[16], zgq.real(), 1e-12);
  expect_near("scalar_arith: zgq.im", res.write_array[17], zgq.imag(), 1e-12);

  std::vector<double> unc(4, 0.0);
  unconstrain_inits_json(cm, R"({"z": [0.6, 1.7], "w": [-2.3, 0.4]})",
                         unc.data());
  for (size_t k = 0; k < 4; ++k)
    expect_near("scalar_arith: init[" + std::to_string(k) + "]", unc[k], q[k],
                1e-15);
}

void test_elementary_math_all_quadrants() {
  const std::string code = R"(
    parameters {
      complex z;
      complex w;
    }
    model {
      complex r = exp(z) + log(z) + log10(z) + sqrt(z) + pow(z, w)
                  + sin(z) + cos(z) + tan(z)
                  + sinh(z) + cosh(z) + tanh(z)
                  + asin(z) + acos(z) + atan(z)
                  + asinh(z) + acosh(z) + atanh(z);
      target += get_real(r) + 0.5 * get_imag(r);
    }
    generated quantities {
      complex f_exp = exp(z);
      complex f_log = log(z);
      complex f_log10 = log10(z);
      complex f_sqrt = sqrt(z);
      complex f_pow = pow(z, w);
      complex f_sin = sin(z);
      complex f_cos = cos(z);
      complex f_tan = tan(z);
      complex f_sinh = sinh(z);
      complex f_cosh = cosh(z);
      complex f_tanh = tanh(z);
      complex f_asin = asin(z);
      complex f_acos = acos(z);
      complex f_atan = atan(z);
      complex f_asinh = asinh(z);
      complex f_acosh = acosh(z);
      complex f_atanh = atanh(z);
    }
  )";
  CompiledModel cm = compile_stan_model("elem_math", code);

  const std::vector<C> points = {{0.4, 0.6},   {-0.4, 0.6}, {0.4, -0.6},
                                 {-0.4, -0.6}, {1.8, -0.9}, {-1.7, 0.8}};
  const C w(1.2, -0.35);
  for (size_t pi = 0; pi < points.size(); ++pi) {
    const C z = points[pi];
    const std::string tag = "elem_math[" + std::to_string(pi) + "]";
    const std::vector<double> q = {z.real(), z.imag(), w.real(), w.imag()};
    EvalResult res = eval_both_engines(tag, cm, q);

    const std::vector<C> refs = {std::exp(z),   std::log(z),    std::log10(z),
                                 std::sqrt(z),  std::pow(z, w), std::sin(z),
                                 std::cos(z),   std::tan(z),    std::sinh(z),
                                 std::cosh(z),  std::tanh(z),   std::asin(z),
                                 std::acos(z),  std::atan(z),   std::asinh(z),
                                 std::acosh(z), std::atanh(z)};
    C ref_sum(0.0, 0.0);
    for (size_t k = 0; k < refs.size(); ++k) {
      ref_sum += refs[k];
      expect_near(tag + ": fn[" + std::to_string(k) + "].re",
                  res.write_array[4 + 2 * k], refs[k].real(), 1e-11);
      expect_near(tag + ": fn[" + std::to_string(k) + "].im",
                  res.write_array[4 + 2 * k + 1], refs[k].imag(), 1e-11);
    }
    const double ref_lp = ref_sum.real() + 0.5 * ref_sum.imag();
    expect_near(tag + ": lp", res.lp, ref_lp, 1e-11);
    check_finite_diff_grad(tag, cm, q, res.grad);
  }
}

void test_containers_linalg_and_io() {
  const std::string code = R"(
    data {
      int<lower=1> N;
      complex_vector[N] vd;
      complex_matrix[2, 2] md;
      array[2] complex ad;
    }
    parameters {
      complex_vector[N] vp;
      complex_matrix[2, 2] mp;
      array[2] complex ap;
    }
    transformed parameters {
      complex_vector[N] v_sum = vp + vd;
      complex_vector[N] v_elt = (vp .* vd) ./ (vd + 1.0);
      complex_vector[N] v_conj = conj(vp);
      complex_vector[N] v_elem;
      for (i in 1:N) {
        v_elem[i] = exp(vp[i]) + log(vp[i] + 2.5 + 1i);
      }
      complex_matrix[2, 2] m_prod = mp * md;
      complex_vector[2] mv = m_prod * vp[1:2];
      complex dp = dot_product(vp, vd);
      complex p_ap = prod(ap);
      complex_matrix[2, 2] m_mut = mp;
      m_mut[1, 2] = ap[1] + ad[2];
    }
    model {
      complex_row_vector[N] rv = vp';
      complex bilinear = rv * vd;
      complex_matrix[2, 2] dm = diag_matrix(vp[1:2]);
      complex_vector[2] dg = diagonal(m_prod);
      complex_vector[4] app = append_row(vp[1:2], dg);
      target += -0.5 * sum(abs(v_sum)) - 0.1 * sum(abs(v_elt))
                - 0.05 * sum(abs(v_conj)) - 0.05 * sum(abs(v_elem))
                - 0.1 * (get_real(dp) + get_imag(bilinear) + get_real(p_ap))
                - 0.1 * sum(abs(mv)) - 0.1 * sum(abs(app))
                - 0.1 * get_real(trace(dm + m_mut));
    }
    generated quantities {
      complex g_tr = trace(m_prod);
      int n_check = rows(vp) + cols(mp) + size(ap);
    }
  )";
  const std::string data = R"({
    "N": 3,
    "vd": [[1.0, 0.5], [-0.5, 1.5], [2.0, -1.0]],
    "md": [[[1.0, 0.2], [0.3, -0.4]], [[-0.2, 0.7], [1.1, 0.5]]],
    "ad": [[0.4, -0.3], [1.2, 0.8]]
  })";
  CompiledModel cm = compile_stan_model("containers_linalg", code, data);

  const std::vector<double> q = {0.3, -0.2, 0.7,  0.4,  -0.5, 0.8,
                                 1.1, 0.2,  -0.3, 0.5,  0.4,  -0.6,
                                 0.9, 0.1,  0.5,  -0.4, -0.2, 0.7};
  EvalResult res = eval_both_engines("containers_linalg", cm, q);
  check_finite_diff_grad("containers_linalg", cm, q, res.grad);

  const std::vector<std::string> expected_unc = {
      "vp.1.real",   "vp.1.imag",   "vp.2.real",   "vp.2.imag",   "vp.3.real",
      "vp.3.imag",   "mp.1.1.real", "mp.1.1.imag", "mp.2.1.real", "mp.2.1.imag",
      "mp.1.2.real", "mp.1.2.imag", "mp.2.2.real", "mp.2.2.imag", "ap.1.real",
      "ap.1.imag",   "ap.2.real",   "ap.2.imag"};
  expect_true("containers_linalg: unc_names", res.unc_names == expected_unc);
  for (size_t k = 0; k < expected_unc.size(); ++k)
    expect_true("containers_linalg: wa_names[" + std::to_string(k) + "]",
                res.wa_names[k] == expected_unc[k]);

  // Verify Hermitian dot_product(vp, vd) == sum conj(vp_i) * vd_i (CmdStan)
  const C dp_ref = std::conj(C(0.3, -0.2)) * C(1.0, 0.5) +
                   std::conj(C(0.7, 0.4)) * C(-0.5, 1.5) +
                   std::conj(C(-0.5, 0.8)) * C(2.0, -1.0);
  size_t dp_col = 0;
  for (size_t k = 0; k < res.wa_names.size(); ++k)
    if (res.wa_names[k] == "dp.real") dp_col = k;
  expect_true("containers_linalg: found dp.real", dp_col > 0);
  expect_near("containers_linalg: dp.real", res.write_array[dp_col],
              dp_ref.real(), 1e-12);
  expect_near("containers_linalg: dp.imag", res.write_array[dp_col + 1],
              dp_ref.imag(), 1e-12);

  const C mp00(1.1, 0.2), mp10(-0.3, 0.5), mp01(0.4, -0.6), mp11(0.9, 0.1);
  const C md00(1.0, 0.2), md01(0.3, -0.4), md10(-0.2, 0.7), md11(1.1, 0.5);
  const C tr = (mp00 * md00 + mp01 * md10) + (mp10 * md01 + mp11 * md11);
  const size_t n_wa = res.write_array.size();
  expect_near("containers_linalg: trace.re", res.write_array[n_wa - 3],
              tr.real(), 1e-12);
  expect_near("containers_linalg: trace.im", res.write_array[n_wa - 2],
              tr.imag(), 1e-12);
  expect_near("containers_linalg: n_check", res.write_array[n_wa - 1], 7.0,
              1e-15);

  std::vector<double> unc(18, 0.0);
  unconstrain_inits_json(cm,
                         R"({
        "vp": [[0.3, -0.2], [0.7, 0.4], [-0.5, 0.8]],
        "mp": [[[1.1, 0.2], [0.4, -0.6]], [[-0.3, 0.5], [0.9, 0.1]]],
        "ap": [[0.5, -0.4], [-0.2, 0.7]]
      })",
                         unc.data());
  for (size_t k = 0; k < 18; ++k)
    expect_near("containers_linalg: init[" + std::to_string(k) + "]", unc[k],
                q[k], 1e-15);
}

void test_udfs_and_control_flow() {
  const std::string code = R"(
    functions {
      complex quad_poly(complex z, complex c) {
        return z * z + c;
      }
      complex_vector shift_vec(complex_vector v, complex s) {
        return v + rep_vector(s, rows(v));
      }
      real complex_energy(complex z) {
        return norm(z);
      }
    }
    parameters {
      complex z;
      complex_vector[2] v;
    }
    model {
      complex acc = z;
      int k = 0;
      while (k < 3 && abs(acc) < 10.0) {
        acc = quad_poly(acc, to_complex(0.1, -0.2));
        k += 1;
      }
      complex chosen = (get_real(z) > 0.0) ? exp(acc) : conj(acc);
      complex_vector[2] vs = shift_vec(v, chosen);
      target += -0.5 * complex_energy(chosen) - 0.25 * sum(abs(vs));
    }
  )";
  CompiledModel cm = compile_stan_model("udf_ctrl", code);
  const std::vector<double> q = {0.25, -0.15, 0.4, 0.3, -0.2, 0.5};
  EvalResult res = eval_both_engines("udf_ctrl", cm, q);

  C acc(0.25, -0.15);
  for (int k = 0; k < 3 && std::abs(acc) < 10.0; ++k)
    acc = acc * acc + C(0.1, -0.2);
  const C chosen = std::exp(acc);
  const C v0 = C(0.4, 0.3) + chosen;
  const C v1 = C(-0.2, 0.5) + chosen;
  const double ref_lp =
      -0.5 * std::norm(chosen) - 0.25 * (std::abs(v0) + std::abs(v1));
  expect_near("udf_ctrl: lp", res.lp, ref_lp, 1e-12);
  check_finite_diff_grad("udf_ctrl", cm, q, res.grad);
}

void test_fail_closed_refusals() {
  auto expect_compile_refused = [](const std::string& name,
                                   const std::string& code,
                                   const std::string& data_json = "{}") {
    bool threw = false;
    try {
      (void)compile_stan_model(name, code, data_json);
    } catch (const CompileError& e) {
      threw = true;
      expect_true(name + ": non-empty message", std::strlen(e.what()) > 0);
    }
    expect_true(name + ": refused with CompileError", threw);
  };

  expect_compile_refused("refuse_udf_overload_collision",
                         R"(
        functions {
          real collide(complex z) { return get_real(z) + get_imag(z); }
          real collide(real a, real b) { return a - b; }
        }
        parameters { complex z; }
        model { target += -0.5 * collide(z) - 0.5 * collide(1.0, 2.0); }
      )");

  {
    const std::string code = R"(
        data { complex_vector[2] v; }
        parameters { real a; }
        model { print(v); target += -0.5 * a * a; }
      )";
    CompiledModel cm = compile_stan_model("print_complex_container", code,
                                          R"({"v": [[1, 2], [3, 4]]})");
    EvalResult res = eval_both_engines("print_complex_container", cm, {0.5});
    expect_near("print_complex_container: lp", res.lp, -0.125, 1e-12);
    expect_near("print_complex_container: grad", res.grad[0], -0.5, 1e-12);
  }

  expect_compile_refused("refuse_split_complex_dim_overflow",
                         R"(
        data {
          int<lower=0> N;
          array[N, N, N] complex z;
        }
        parameters { real a; }
        model { target += -0.5 * a * a + get_real(z[1, 1, 1]); }
      )",
                         R"({"N": 10000000, "z": [1.0, 2.0]})");

  {
    bool threw = false;
    try {
      (void)compile_stan_model("refuse_bad_complex_json_dim",
                               R"(
            data { complex z; }
            parameters { real a; }
            model { target += -0.5 * a * a - norm(z); }
          )",
                               R"({"z": [1.0, 2.0, 3.0]})");
    } catch (const std::invalid_argument& e) {
      threw = true;
      expect_true("refuse_bad_complex_json_dim: non-empty message",
                  std::strlen(e.what()) > 0);
    }
    expect_true("refuse_bad_complex_json_dim: refused with invalid_argument",
                threw);
  }
}

void test_self_aliasing_and_shadowing() {
  // P0-1 (self-aliasing assignments & shadowed complex decls) + P0-4 (real/int
  // shadowing outer complex variable).
  const std::string code = R"(
    data {
      complex_matrix[2, 2] A;
    }
    parameters {
      complex z0;
      complex w;
      complex_vector[2] v0;
    }
    transformed parameters {
      complex z_tp = z0;
      z_tp = z_tp * w;
      z_tp = log(z_tp);
      z_tp = sin(z_tp);
      z_tp = to_complex(get_imag(z_tp), get_real(z_tp));
      complex_vector[2] v = v0;
      v = A * v;
    }
    model {
      real shadowed_sum = 0.0;
      {
        complex z = z0;
        z = z * w;
        shadowed_sum += get_real(z) + 2.0 * get_imag(z);
      }
      {
        real z = 3.0;
        z = 4.0;
        shadowed_sum += z;
      }
      for (z in 1:3) {
        shadowed_sum += z;
      }
      target += get_real(z_tp) - 0.5 * get_imag(z_tp) + 0.25 * shadowed_sum
                - 0.1 * sum(abs(v));
    }
  )";
  const std::string data =
      R"({"A": [[[1.2, -0.4], [0.5, 0.3]], [[-0.6, 0.8], [0.9, -0.2]]]})";
  CompiledModel cm = compile_stan_model("alias_shadow", code, data);
  const std::vector<double> q = {1.3, -0.7, 0.8, 0.5, 0.4, -0.3, -0.5, 0.9};
  EvalResult res = eval_both_engines("alias_shadow", cm, q);

  const C z0(1.3, -0.7), w(0.8, 0.5);
  C z = z0;
  z = z * w;
  z = std::log(z);
  z = std::sin(z);
  z = C(z.imag(), z.real());
  const C z_inner = z0 * w;
  const double shadowed_sum =
      (z_inner.real() + 2.0 * z_inner.imag()) + 4.0 + 6.0;
  const C a00(1.2, -0.4), a01(0.5, 0.3), a10(-0.6, 0.8), a11(0.9, -0.2);
  const C v0(0.4, -0.3), v1(-0.5, 0.9);
  const C mv0 = a00 * v0 + a01 * v1;
  const C mv1 = a10 * v0 + a11 * v1;
  const double ref_lp = z.real() - 0.5 * z.imag() + 0.25 * shadowed_sum -
                        0.1 * (std::abs(mv0) + std::abs(mv1));
  expect_near("alias_shadow: lp", res.lp, ref_lp, 1e-12);
  check_finite_diff_grad("alias_shadow", cm, q, res.grad);
}

void test_tuple_complex_io_and_matrix_layout() {
  // P0-2 (array[2] tuple(complex, real) & array[2] tuple(complex_vector[2],
  // real))
  // + P0-3 (non-square parameters { tuple(complex_matrix[2, 3], real) }).
  const std::string code = R"(
    data {
      array[2] tuple(complex, real) td;
      array[2] tuple(complex_vector[2], real) tdv;
    }
    parameters {
      array[2] tuple(complex, real) tp;
      tuple(complex_matrix[2, 3], real) tm;
    }
    model {
      real acc = 0.0;
      acc += 1.0 * get_real(td[1].1) + 2.0 * get_imag(td[1].1)
             + 3.0 * get_real(td[2].1) + 4.0 * get_imag(td[2].1)
             + 5.0 * td[1].2 + 6.0 * td[2].2;
      acc += 0.5 * get_real(tdv[1].1[1]) + 0.7 * get_imag(tdv[1].1[2])
             + 0.9 * get_real(tdv[2].1[1]) + 1.1 * get_imag(tdv[2].1[2]);
      acc += -0.5 * norm(tp[1].1 - td[1].1) - 0.3 * norm(tp[2].1 - td[2].1)
             - 0.2 * square(tp[1].2 - 1.0) - 0.4 * square(tp[2].2 + 2.0);
      // Asymmetric weights across all 2x3 entries catch any transposition.
      acc += -0.1 * (1.0 * get_real(tm.1[1, 1]) + 2.0 * get_imag(tm.1[1, 1])
                     + 3.0 * get_real(tm.1[1, 2]) + 4.0 * get_imag(tm.1[1, 2])
                     + 5.0 * get_real(tm.1[1, 3]) + 6.0 * get_imag(tm.1[1, 3])
                     + 7.0 * get_real(tm.1[2, 1]) + 8.0 * get_imag(tm.1[2, 1])
                     + 9.0 * get_real(tm.1[2, 2]) + 10.0 * get_imag(tm.1[2, 2])
                     + 11.0 * get_real(tm.1[2, 3]) + 12.0 * get_imag(tm.1[2, 3]))
             - 0.5 * square(tm.2);
      target += acc;
    }
  )";
  const std::string data = R"({
    "td": [
      {"1": [10.0, 20.0], "2": 1.5},
      {"1": [30.0, 40.0], "2": -2.5}
    ],
    "tdv": [
      {"1": [[1.0, 2.0], [3.0, 4.0]], "2": 0.1},
      {"1": [[5.0, 6.0], [7.0, 8.0]], "2": 0.2}
    ]
  })";
  CompiledModel cm = compile_stan_model("tuple_cx_io", code, data);

  // tp (2*(2+1)=6) + tm (2*3*2 + 1 = 13) = 19 unconstrained params.
  // In CmdStan tuple parameter order:
  //   tp: [tp[1].1.re, tp[1].1.im, tp[2].1.re, tp[2].1.im, tp[1].2, tp[2].2]
  //   tm: column-major complex_matrix[2,3] interleaved [re,im], then tm.2.
  const std::string init_json = R"({
    "tp": [
      {"1": [1.1, -0.2], "2": 0.5},
      {"1": [-0.3, 0.8], "2": -1.4}
    ],
    "tm": {
      "1": [
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        [[0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]
      ],
      "2": 0.75
    }
  })";
  std::vector<double> q(19, 0.0);
  unconstrain_inits_json(cm, init_json.c_str(), q.data());
  EvalResult res = eval_both_engines("tuple_cx_io", cm, q);

  const double ref_td = 1.0 * 10.0 + 2.0 * 20.0 + 3.0 * 30.0 + 4.0 * 40.0 +
                        5.0 * 1.5 + 6.0 * (-2.5);
  const double ref_tdv = 0.5 * 1.0 + 0.7 * 4.0 + 0.9 * 5.0 + 1.1 * 8.0;
  const double ref_tp = -0.5 * std::norm(C(1.1, -0.2) - C(10.0, 20.0)) -
                        0.3 * std::norm(C(-0.3, 0.8) - C(30.0, 40.0)) -
                        0.2 * std::pow(0.5 - 1.0, 2) -
                        0.4 * std::pow(-1.4 + 2.0, 2);
  const double ref_tm =
      -0.1 * (1.0 * 0.1 + 2.0 * 0.2 + 3.0 * 0.3 + 4.0 * 0.4 + 5.0 * 0.5 +
              6.0 * 0.6 + 7.0 * 0.7 + 8.0 * 0.8 + 9.0 * 0.9 + 10.0 * 1.0 +
              11.0 * 1.1 + 12.0 * 1.2) -
      0.5 * 0.75 * 0.75;
  expect_near("tuple_cx_io: lp", res.lp, ref_td + ref_tdv + ref_tp + ref_tm,
              1e-11);
  check_finite_diff_grad("tuple_cx_io", cm, q, res.grad);

  // Verify write_array preserves exact (r, c) matrix entries without
  // transposition.
  auto find_col = [&](const std::string& name) -> double {
    for (size_t k = 0; k < res.wa_names.size(); ++k)
      if (res.wa_names[k] == name) return res.write_array[k];
    ++failures;
    std::printf("FAIL tuple_cx_io: missing wa column %s\n", name.c_str());
    return 0.0;
  };
  expect_near("tuple_cx_io: tm:1.1.2.real", find_col("tm:1.1.2.real"), 0.3,
              1e-14);
  expect_near("tuple_cx_io: tm:1.2.1.real", find_col("tm:1.2.1.real"), 0.7,
              1e-14);
  expect_near("tuple_cx_io: tm:1.2.3.imag", find_col("tm:1.2.3.imag"), 1.2,
              1e-14);
  expect_near("tuple_cx_io: tp.2:1.imag", find_col("tp.2:1.imag"), 0.8, 1e-14);
  expect_near("tuple_cx_io: tp.1:2", find_col("tp.1:2"), 0.5, 1e-14);
}

void test_p1_edge_cases() {
  // P1-2 (print_layout preserved for real tuple), P1-4 (int array -> complex),
  // P1-5 (rows(complex_param) data_only, dropped half _lp effect, ==/!=),
  // P1-6 (pow(0, b) for b > 0, b == 0, b < 0).
  const std::string code = R"(
    functions {
      complex bump_lp(complex z) {
        target += -0.25 * norm(z);
        return z + 1.0;
      }
    }
    data {
      array[3] int ai;
      array[2] tuple(real, int) rt;
    }
    parameters {
      complex z;
      complex_vector[2] vp;
    }
    model {
      array[3] complex ac = ai;
      complex_vector[3] ac2 = to_complex(to_vector(ai), 2.0);
      vector[rows(vp)] tmp;
      for (i in 1:rows(vp)) tmp[i] = abs(vp[i]);
      real gr = get_real(bump_lp(z));
      if (0) print(rt);
      complex p_pos = pow(to_complex(0.0, 0.0), to_complex(2.0, 0.0));
      complex p_zero = pow(to_complex(2.0, 1.0), to_complex(0.0, 0.0));
      target += -0.5 * sum(tmp) + 0.1 * gr + get_real(ac[2]) + get_imag(ac2[3])
                + get_real(p_pos) + get_real(p_zero);
    }
    generated quantities {
      complex p_00 = pow(to_complex(0.0, 0.0), to_complex(0.0, 0.0));
      complex p_neg = pow(to_complex(0.0, 0.0), to_complex(-1.0, 0.0));
      complex p_imag_exp = pow(to_complex(0.0, 0.0), to_complex(0.0, 1.0));
    }
  )";
  const std::string data =
      R"({"ai": [2, 5, 7], "rt": [{"1": 1.0, "2": 2}, {"1": 3.0, "2": 4}]})";
  CompiledModel cm = compile_stan_model("p1_edges", code, data);
  const std::vector<double> q = {0.6, -0.8, 0.3, 0.4, -0.5, 1.2};
  EvalResult res = eval_both_engines("p1_edges", cm, q, /*allow_nan=*/true);

  const C z(0.6, -0.8), v0(0.3, 0.4), v1(-0.5, 1.2);
  const double ref_lp = -0.25 * std::norm(z) -
                        0.5 * (std::abs(v0) + std::abs(v1)) +
                        0.1 * (z.real() + 1.0) + 5.0 + 2.0 + 0.0 + 1.0;
  expect_near("p1_edges: lp", res.lp, ref_lp, 1e-12);
  check_finite_diff_grad("p1_edges", cm, q, res.grad);

  // P1-6: pow(0, 0), pow(0, -1), and pow(0, i) match CmdStan (non-finite).
  const size_t n_wa = res.write_array.size();
  expect_true("p1_edges: pow(0,0) non-finite (matches CmdStan)",
              std::isnan(res.write_array[n_wa - 6]) &&
                  std::isnan(res.write_array[n_wa - 5]));
  expect_true("p1_edges: pow(0,-1) non-finite",
              !std::isfinite(res.write_array[n_wa - 4]) ||
                  !std::isfinite(res.write_array[n_wa - 3]));
  expect_true("p1_edges: pow(0,i) non-finite",
              !std::isfinite(res.write_array[n_wa - 2]) ||
                  !std::isfinite(res.write_array[n_wa - 1]));
}

void test_extreme_values_no_overflow() {
  const std::string code = R"(
    data {
      complex big1;
      complex big_real;
      complex big_diag;
      complex huge_p;
      complex huge_n;
      complex med_big;
      complex tiny1;
    }
    parameters { real a; }
    model { target += -0.5 * a * a; }
    generated quantities {
      complex d_big = big1 / big1;
      complex s_big = sqrt(big_real);
      complex s_diag = sqrt(big_diag);
      complex l_diag = log(big_diag);
      complex as_big = asinh(huge_p);
      complex ac_big = acosh(huge_p);
      complex ac_neg = acosh(huge_n);
      complex asn_big = asin(huge_p);
      complex acs_big = acos(huge_p);
      complex at_big = atan(huge_p);
      complex ath_big = atanh(huge_p);
      complex as_med = asinh(med_big);
      complex ac_med = acosh(med_big);
      complex d_tiny = tiny1 / tiny1;
      complex s_tiny = sqrt(tiny1);
      complex as_tiny = asinh(tiny1);
      complex ath_tiny = atanh(tiny1);
    }
  )";
  const std::string data = R"({
    "big1": [1e308, 1e308],
    "big_real": [1e308, 0.0],
    "big_diag": [1.7e308, 1.7e308],
    "huge_p": [1.7e308, 0.0],
    "huge_n": [-1.7e308, 0.0],
    "med_big": [1e200, 1e200],
    "tiny1": [1e-200, 1e-200]
  })";
  CompiledModel cm = compile_stan_model("extreme_vals", code, data);
  EvalResult res = eval_both_engines("extreme_vals", cm, {0.25});

  auto check_cx = [&](size_t slot, const std::string& label, C want,
                      double rel_tol = 1e-12) {
    const double gr = res.write_array[1 + 2 * slot];
    const double gi = res.write_array[1 + 2 * slot + 1];
    const double tol_r =
        want.real() == 0.0 ? 1e-15 : rel_tol * std::abs(want.real());
    const double tol_i =
        want.imag() == 0.0 ? 1e-15 : rel_tol * std::abs(want.imag());
    expect_near("extreme:" + label + ".re", gr, want.real(), tol_r);
    expect_near("extreme:" + label + ".im", gi, want.imag(), tol_i);
  };
  constexpr double kPi = 3.14159265358979323846;
  const double log17 = std::log(1.7e308);
  const double log2 = std::log(2.0);
  const double log1e200 = std::log(1e200);
  const C sq_11 = std::sqrt(C(1.0, 1.0));
  check_cx(0, "d_big", C(1.0, 0.0));
  check_cx(1, "s_big", C(1e154, 0.0));
  check_cx(2, "s_diag", std::sqrt(1.7e308) * sq_11);
  check_cx(3, "l_diag", C(log17 + 0.5 * log2, 0.25 * kPi));
  check_cx(4, "as_big", C(log17 + log2, 0.0));
  check_cx(5, "ac_big", C(log17 + log2, 0.0));
  check_cx(6, "ac_neg", C(log17 + log2, kPi));
  check_cx(7, "asn_big", C(0.5 * kPi, log17 + log2));
  check_cx(8, "acs_big", C(0.0, -(log17 + log2)));
  check_cx(9, "at_big", C(0.5 * kPi, 0.0));
  check_cx(10, "ath_big", C(1.0 / 1.7e308, 0.5 * kPi));
  check_cx(11, "as_med", C(log1e200 + 1.5 * log2, 0.25 * kPi));
  check_cx(12, "ac_med", C(log1e200 + 1.5 * log2, 0.25 * kPi));
  check_cx(13, "d_tiny", C(1.0, 0.0));
  check_cx(14, "s_tiny", 1e-100 * sq_11);
  check_cx(15, "as_tiny", C(1e-200, 1e-200), 1e-12);
  check_cx(16, "ath_tiny", C(1e-200, 1e-200), 1e-12);
}

void test_signed_zero_branch_cuts() {
  const std::string code = R"(
    data {
      complex m1_p;
      complex m1_n;
      complex m2_p;
      complex m2_n;
      complex i2_p;
      complex i2_n;
    }
    parameters { real a; }
    model { target += -0.5 * a * a; }
    generated quantities {
      complex sq_p = sqrt(m1_p);
      complex sq_n = sqrt(m1_n);
      complex ac_p = acosh(m2_p);
      complex ac_n = acosh(m2_n);
      complex as_p = asin(m2_p);
      complex as_n = asin(m2_n);
      complex ash_p = asinh(i2_p);
      complex ash_n = asinh(i2_n);
      complex ath_p = atanh(m2_p);
      complex ath_n = atanh(m2_n);
    }
  )";
  const std::string data = R"({
    "m1_p": [-1.0, 0.0],
    "m1_n": [-1.0, -0.0],
    "m2_p": [-2.0, 0.0],
    "m2_n": [-2.0, -0.0],
    "i2_p": [0.0, 2.0],
    "i2_n": [-0.0, 2.0]
  })";
  CompiledModel cm = compile_stan_model("signed_zero_cuts", code, data);
  EvalResult res = eval_both_engines("signed_zero_cuts", cm, {0.1});

  auto check_cx = [&](size_t slot, const std::string& label, C want) {
    expect_near("sz:" + label + ".re", res.write_array[1 + 2 * slot],
                want.real(), 1e-12);
    expect_near("sz:" + label + ".im", res.write_array[1 + 2 * slot + 1],
                want.imag(), 1e-12);
  };
  constexpr double kPi = 3.14159265358979323846;
  const double ac2 = std::acosh(2.0);
  check_cx(0, "sqrt(-1+0i)", C(0.0, 1.0));
  check_cx(1, "sqrt(-1-0i)", C(0.0, -1.0));
  check_cx(2, "acosh(-2+0i)", C(ac2, kPi));
  check_cx(3, "acosh(-2-0i)", C(ac2, -kPi));
  check_cx(4, "asin(-2+0i)", C(-0.5 * kPi, ac2));
  check_cx(5, "asin(-2-0i)", C(-0.5 * kPi, -ac2));
  check_cx(6, "asinh(+0+2i)", C(ac2, 0.5 * kPi));
  check_cx(7, "asinh(-0+2i)", C(-ac2, 0.5 * kPi));
  check_cx(8, "atanh(-2+0i)", C(-0.5 * std::log(3.0), 0.5 * kPi));
  check_cx(9, "atanh(-2-0i)", C(-0.5 * std::log(3.0), -0.5 * kPi));
}

void test_zero_base_pow_gradient() {
  const std::string code = R"(
    parameters {
      real a;
      complex b;
    }
    model {
      complex z = to_complex(a - 0.1, 0.0);
      complex p1 = pow(z, to_complex(1.0, 0.0));
      complex p2 = pow(z, to_complex(2.0, 0.0));
      complex p0 = pow(to_complex(a + 1.0, 0.0), to_complex(0.0, 0.0));
      complex pb = pow(to_complex(2.0, 0.5), b);
      target += get_real(p1) + get_real(p2) + get_real(p0) + get_real(pb);
    }
  )";
  CompiledModel cm = compile_stan_model("pow_zero_grad", code);
  const std::vector<double> q = {0.1, 1.0, 0.0};
  EvalResult res = eval_both_engines("pow_zero_grad", cm, q);

  const C w(2.0, 0.5), b(1.0, 0.0);
  const C pb = std::pow(w, b);
  const C dpb_db = pb * std::log(w);
  expect_near("pow_zero_grad: lp", res.lp, 1.0 + pb.real(), 1e-12);
  // At a = 0.1: d/da Re(z^1) = 1, d/da Re(z^2) = 0, d/da Re(z^0) = 0.
  expect_near("pow_zero_grad: d/da", res.grad[0], 1.0, 1e-12);
  // Active b = (1, 0) with non-zero base w must keep exact d/db = w * log(w).
  expect_near("pow_zero_grad: d/db.re", res.grad[1], dpb_db.real(), 1e-12);
  expect_near("pow_zero_grad: d/db.im", res.grad[2], -dpb_db.imag(), 1e-12);
}

void test_deep_nesting_and_complex_print() {
  // Deeply nested complex expression (> kInlineNesting = 256) exercises
  // large-stack dispatch before desugar_complex().
  std::string expr = "z";
  for (int i = 0; i < 320; ++i) expr = "(" + expr + " + 0.01)";
  const std::string deep_code =
      "parameters { complex z; }\n"
      "model { target += -0.5 * norm(" +
      expr + "); }\n";
  CompiledModel cm_deep = compile_stan_model("deep_complex", deep_code);
  EvalResult res = eval_both_engines("deep_complex", cm_deep, {0.5, -0.25});
  const C want = C(0.5, -0.25) + C(3.2, 0.0);
  expect_near("deep_complex: lp", res.lp, -0.5 * std::norm(want), 1e-10);
  check_finite_diff_grad("deep_complex", cm_deep, {0.5, -0.25}, res.grad);

  // Scalar complex print formats as "(re,im)" matching CmdStan.
  const std::string print_code = R"(
    parameters { real a; }
    model {
      print(to_complex(1.5, -2.5));
      target += -0.5 * a * a;
    }
  )";
  CompiledModel cm_print = compile_stan_model("print_complex", print_code);
  std::string captured;
  set_message_sink(
      [&](const char* text, std::size_t len) { captured.append(text, len); });
  ir::StanLirRunner runner(cm_print.program.program, /*allow_native=*/false);
  double q = 0.0, grad = 0.0;
  (void)runner.gradient(nullptr, &q, nullptr, &grad);
  set_message_sink(nullptr);
  expect_true("print_complex: formatted (1.5,-2.5)", captured == "(1.5,-2.5)");
}

void test_c99_kahan_probes() {
  // All 7 C99/Kahan probes with strict relative tolerances (no absolute floor):
  // 1. Container division by subnormal scalar: [1e-300+0i] / (1e-320+0i) ~ 1e20
  // 2. Extreme mixed-scale division: (1e308+0i) / (1e-300+1e100i) ~ 1e-192 -
  // 1e208i
  // 3. Im(log(z)), arg(z), abs(z) gradients at 1e-200 and 1e+200
  // 4. Small/large asinh, atanh(1e20) value & grad, acos(1+1e-20i) value & grad
  // 5. Active pow(a, 0.5) at a=0 has singular/non-finite grad (not fabricated
  // 0)
  // 6. Subnormal sqrt(0.01 + denorm_min*i) ~ (0.1, 5*denorm_min)
  // 7. log(inf+inf*i), sqrt(1+inf*i), proj(inf - nan*i) preserving -0.0 signbit
  constexpr double kPi = 3.14159265358979323846;
  auto expect_rel = [](const std::string& what, double got, double want,
                       double rel_tol = 1e-12) {
    const double tol = want == 0.0 ? 1e-15 : rel_tol * std::abs(want);
    expect_near(what, got, want, tol);
  };

  // Probes 1, 2, 6, 7 (values & signbits via write_array, interp + JIT).
  {
    const std::string code = R"(
      data {
        complex_vector[2] v_small;
        complex sub_den;
        complex big_num;
        complex mix_den;
        complex sub_sq;
      }
      parameters { real a; }
      model { target += -0.5 * a * a; }
      generated quantities {
        complex_vector[2] v_div = v_small / sub_den;
        complex mix_q = big_num / mix_den;
        complex sq_sub = sqrt(sub_sq);
        complex log_ii = log(to_complex(positive_infinity(), positive_infinity()));
        complex sq_1i = sqrt(to_complex(1.0, positive_infinity()));
        complex pr_inan = proj(to_complex(positive_infinity(), -not_a_number()));
      }
    )";
    const std::string data = R"({
      "v_small": [[1e-300, 0.0], [2e-300, -1e-300]],
      "sub_den": [1e-320, 0.0],
      "big_num": [1e308, 0.0],
      "mix_den": [1e-300, 1e100],
      "sub_sq": [0.01, 4.9406564584124654e-324]
    })";
    CompiledModel cm = compile_stan_model("kahan_vals", code, data);
    EvalResult res = eval_both_engines("kahan_vals", cm, {0.0});
    // wa layout: a(0), v_div[1](1,2), v_div[2](3,4), mix_q(5,6), sq_sub(7,8),
    //            log_ii(9,10), sq_1i(11,12), pr_inan(13,14).
    const double sub_d = 1e-320;  // exact IEEE-754 subnormal value
    expect_rel("P1 v_div[1].re", res.write_array[1], 1e-300 / sub_d);
    expect_rel("P1 v_div[1].im", res.write_array[2], 0.0);
    expect_rel("P1 v_div[2].re", res.write_array[3], 2e-300 / sub_d);
    expect_rel("P1 v_div[2].im", res.write_array[4], -1e-300 / sub_d);
    expect_rel("P2 mix_q.re", res.write_array[5], 1e-192);
    expect_rel("P2 mix_q.im", res.write_array[6], -1e208);
    expect_rel("P6 sq_sub.re", res.write_array[7], 0.1);
    expect_rel("P6 sq_sub.im", res.write_array[8],
               5.0 * std::numeric_limits<double>::denorm_min());
    expect_true("P7 Re(log(inf+inf*i)) == +inf",
                std::isinf(res.write_array[9]) && res.write_array[9] > 0.0);
    expect_rel("P7 Im(log(inf+inf*i)) == pi/4", res.write_array[10],
               0.25 * kPi);
    expect_true("P7 Re(sqrt(1+inf*i)) == +inf",
                std::isinf(res.write_array[11]) && res.write_array[11] > 0.0);
    expect_true("P7 Im(sqrt(1+inf*i)) == +inf",
                std::isinf(res.write_array[12]) && res.write_array[12] > 0.0);
    expect_true("P7 Re(proj(inf-nan*i)) == +inf",
                std::isinf(res.write_array[13]) && res.write_array[13] > 0.0);
    expect_true(
        "P7 Im(proj(inf-nan*i)) == -0.0",
        res.write_array[14] == 0.0 && std::signbit(res.write_array[14]));
  }

  // Probe 3: Im(log(z)), arg(z), abs(z) gradients at 1e-200 and 1e+200.
  {
    const std::string code = R"(
      parameters {
        complex z_lo;
        complex z_hi;
        complex z_arg_lo;
        complex z_arg_hi;
        complex z_abs_lo;
        complex z_abs_hi;
      }
      model {
        target += get_imag(log(z_lo)) + get_imag(log(z_hi))
                  + arg(z_arg_lo) + arg(z_arg_hi)
                  + abs(z_abs_lo) + abs(z_abs_hi);
      }
    )";
    CompiledModel cm = compile_stan_model("kahan_log_arg_grad", code);
    const std::vector<double> q = {1e-200, 1e-200, 1e200, 1e200,
                                   1e-200, 1e-200, 1e200, 1e200,
                                   1e-200, 1e-200, 1e200, 1e200};
    EvalResult res = eval_both_engines("kahan_log_arg_grad", cm, q);
    expect_rel("P3 dImLog_lo/dx", res.grad[0], -5e199);
    expect_rel("P3 dImLog_lo/dy", res.grad[1], 5e199);
    expect_rel("P3 dImLog_hi/dx", res.grad[2], -5e-201);
    expect_rel("P3 dImLog_hi/dy", res.grad[3], 5e-201);
    expect_rel("P3 dArg_lo/dx", res.grad[4], -5e199);
    expect_rel("P3 dArg_lo/dy", res.grad[5], 5e199);
    expect_rel("P3 dArg_hi/dx", res.grad[6], -5e-201);
    expect_rel("P3 dArg_hi/dy", res.grad[7], 5e-201);
    const double inv_s2 = 1.0 / std::sqrt(2.0);
    expect_rel("P3 dAbs_lo/dx", res.grad[8], inv_s2);
    expect_rel("P3 dAbs_lo/dy", res.grad[9], inv_s2);
    expect_rel("P3 dAbs_hi/dx", res.grad[10], inv_s2);
    expect_rel("P3 dAbs_hi/dy", res.grad[11], inv_s2);
  }

  // Probe 4: asinh(1e-10), atanh(1e-10), atanh(1e20), acos(1+1e-20i) values +
  // grads.
  {
    const std::string code = R"(
      parameters {
        complex z1;
        complex z2;
        complex z3;
        complex z4;
      }
      transformed parameters {
        complex w1 = asinh(z1);
        complex w2 = atanh(z2);
        complex w3 = atanh(z3);
        complex w4 = acos(z4);
      }
      model {
        target += get_real(w1) + get_real(w2) + get_real(w3) + get_real(w4);
      }
    )";
    CompiledModel cm = compile_stan_model("kahan_inv_trig", code);
    const std::vector<double> q = {1e-10, 0.0, 1e-10, 0.0,
                                   1e20,  0.0, 1.0,   1e-20};
    EvalResult res = eval_both_engines("kahan_inv_trig", cm, q);
    // wa: z1..z4 (0..7), w1(8,9), w2(10,11), w3(12,13), w4(14,15).
    expect_rel("P4 asinh(1e-10).re", res.write_array[8], 1e-10);
    expect_rel("P4 atanh(1e-10).re", res.write_array[10], 1e-10);
    expect_rel("P4 atanh(1e20).re", res.write_array[12], 1e-20);
    expect_rel("P4 atanh(1e20).im", res.write_array[13], 0.5 * kPi);
    expect_rel("P4 acos(1+1e-20i).re", res.write_array[14], 1e-10);
    expect_rel("P4 acos(1+1e-20i).im", res.write_array[15], -1e-10);
    expect_rel("P4 d/dz1 asinh(1e-10)", res.grad[0], 1.0);
    expect_rel("P4 d/dz2 atanh(1e-10)", res.grad[2], 1.0);
    expect_rel("P4 d/dz3 atanh(1e20)", res.grad[4], -1e-40);
    expect_rel("P4 d/dx acos(1+1e-20i)", res.grad[6], -5e9);
    expect_rel("P4 d/dy acos(1+1e-20i)", res.grad[7], 5e9);
  }

  // Probe 5: active pow(to_complex(a, 0), to_complex(0.5, 0)) at a = 0 must
  // NOT fabricate a zero gradient.
  {
    const std::string code = R"(
      parameters { real a; }
      model { target += get_real(pow(to_complex(a, 0.0), to_complex(0.5, 0.0))); }
    )";
    CompiledModel cm = compile_stan_model("kahan_pow_half_zero", code);
    EvalResult res = eval_both_engines("kahan_pow_half_zero", cm, {0.0});
    expect_near("P5 pow(0, 0.5) lp", res.lp, 0.0, 1e-15);
    expect_true("P5 pow(0, 0.5) grad singular (non-finite)",
                !std::isfinite(res.grad[0]));
  }

  // R3-1: mismatched elementwise binary container division [2] ./ [1, 1]
  // throws.
  {
    const std::string code = R"(
      data {
        int<lower=1> N;
        int<lower=1> M;
        complex_vector[N] x;
        complex_vector[M] y;
      }
      parameters { real a; }
      model {
        complex_vector[N] q = x ./ y;
        target += -0.5 * a * a + get_real(sum(q));
      }
    )";
    const std::string data =
        R"({"N": 1, "M": 2, "x": [[2.0, 0.0]], "y": [[1.0, 0.0], [1.0, 0.0]]})";
    bool threw = false;
    try {
      CompiledModel cm = compile_stan_model("r3_shape_mismatch", code, data);
      ir::StanLirRunner runner(cm.program.program, /*allow_native=*/false);
      double q = 0.0, g = 0.0;
      (void)runner.gradient(nullptr, &q, nullptr, &g);
    } catch (const std::exception&) {
      threw = true;
    }
    expect_true("R3-1 mismatched [1] ./ [2] throws", threw);
  }

  // R3-2: active-exponent zero-base pow(0, b) at b = 2 has grad_b == 0 (not
  // NaN).
  {
    const std::string code = R"(
      parameters { real b; }
      model { target += get_real(pow(to_complex(0.0, 0.0), to_complex(b, 0.0))); }
    )";
    CompiledModel cm = compile_stan_model("r3_pow_zero_active_b", code);
    EvalResult res = eval_both_engines("r3_pow_zero_active_b", cm, {2.0});
    expect_near("R3-2 pow(0, b=2) lp", res.lp, 0.0, 1e-15);
    expect_near("R3-2 pow(0, b=2) grad_b", res.grad[0], 0.0, 1e-15);
  }

  // R3-3, R3-5, R3-6, R3-8, R3-9: cdiv overflow & finite/inf, mixed-scale sqrt,
  // near-pole atanh/atan, componentwise-finite exp/sin, C99 non-finite
  // sqrt/asin.
  {
    const std::string code = R"(
      data {
        complex big_c;
        complex quarter_c;
        complex mix_sq;
        complex pole_ath;
        complex pole_at;
        complex exp710;
        complex sin711;
      }
      parameters { real a; }
      model { target += -0.5 * a * a; }
      generated quantities {
        complex d_ov = big_c / quarter_c;
        complex d_inf = big_c / to_complex(positive_infinity(), positive_infinity());
        complex sq_mix = sqrt(mix_sq);
        complex ath_p = atanh(pole_ath);
        complex at_p = atan(pole_at);
        complex ex_hi = exp(exp710);
        complex sn_hi = sin(sin711);
        complex sq_minf_nan = sqrt(to_complex(negative_infinity(), not_a_number()));
        complex asn_pinf = asin(to_complex(positive_infinity(), 0.0));
        complex asn_minf = asin(to_complex(negative_infinity(), 0.0));
      }
    )";
    const std::string data = R"({
      "big_c": [1e308, 1e308],
      "quarter_c": [0.25, 0.25],
      "mix_sq": [1e308, 1e-100],
      "pole_ath": [1.0, 1e-200],
      "pole_at": [1e-200, 1.0],
      "exp710": [710.0, 1.0],
      "sin711": [1e-300, 711.0]
    })";
    CompiledModel cm = compile_stan_model("r3_numerics", code, data);
    EvalResult res =
        eval_both_engines("r3_numerics", cm, {0.0}, /*allow_nan=*/true);
    // wa: a(0), d_ov(1,2), d_inf(3,4), sq_mix(5,6), ath_p(7,8), at_p(9,10),
    //     ex_hi(11,12), sn_hi(13,14), sq_minf_nan(15,16), asn_pinf(17,18),
    //     asn_minf(19,20).
    expect_true("R3-3 Re((1e308+1e308i)/(0.25+0.25i)) == +inf",
                std::isinf(res.write_array[1]) && res.write_array[1] > 0.0);
    expect_rel("R3-3 Im((1e308+1e308i)/(0.25+0.25i)) == 0", res.write_array[2],
               0.0);
    expect_rel("R3-3 Re((1e308+1e308i)/(inf+inf*i)) == 0", res.write_array[3],
               0.0);
    expect_rel("R3-3 Im((1e308+1e308i)/(inf+inf*i)) == 0", res.write_array[4],
               0.0);
    expect_rel("R3-5 Re(sqrt(1e308+1e-100i))", res.write_array[5], 1e154);
    expect_rel("R3-5 Im(sqrt(1e308+1e-100i))", res.write_array[6], 5e-255);
    const double want_pole = 0.5 * (std::log(2.0) - std::log(1e-200));
    expect_rel("R3-6 Re(atanh(1+1e-200i))", res.write_array[7], want_pole);
    expect_rel("R3-6 Im(atanh(1+1e-200i))", res.write_array[8], 0.25 * kPi);
    expect_rel("R3-6 Re(atan(1e-200+i))", res.write_array[9], 0.25 * kPi);
    expect_rel("R3-6 Im(atan(1e-200+i))", res.write_array[10], want_pole);
    const double eh710 = std::exp(355.0);
    expect_rel("R3-8 Re(exp(710+i))", res.write_array[11],
               (eh710 * std::cos(1.0)) * eh710);
    const double eh711 = std::exp(355.5);
    expect_rel("R3-8 Re(sin(1e-300+711i))", res.write_array[13],
               (eh711 * (0.5 * 1e-300)) * eh711);
    expect_true("R3-9 Re(sqrt(-inf+nan*i)) is NaN",
                std::isnan(res.write_array[15]));
    expect_true("R3-9 Im(sqrt(-inf+nan*i)) is inf",
                std::isinf(res.write_array[16]));
    expect_rel("R3-9 Re(asin(+inf+0i)) == +pi/2", res.write_array[17],
               0.5 * kPi);
    expect_true("R3-9 Im(asin(+inf+0i)) == +inf",
                std::isinf(res.write_array[18]) && res.write_array[18] > 0.0);
    expect_rel("R3-9 Re(asin(-inf+0i)) == -pi/2", res.write_array[19],
               -0.5 * kPi);
    expect_true("R3-9 Im(asin(-inf+0i)) == +inf",
                std::isinf(res.write_array[20]) && res.write_array[20] > 0.0);
  }

  // R3-4: seed-scaled pullback in Div (a = b = 1e-320, seed = 1e-320 -> da=+1,
  // db=-1).
  {
    const std::string code = R"(
      parameters {
        complex a;
        complex b;
      }
      model {
        target += 1e-320 * get_real(a / b);
      }
    )";
    CompiledModel cm = compile_stan_model("r3_div_seed_scale", code);
    const std::vector<double> q = {1e-320, 0.0, 1e-320, 0.0};
    EvalResult res = eval_both_engines("r3_div_seed_scale", cm, q);
    expect_rel("R3-4 d/da.re", res.grad[0], 1.0);
    expect_rel("R3-4 d/da.im", res.grad[1], 0.0);
    expect_rel("R3-4 d/db.re", res.grad[2], -1.0);
    expect_rel("R3-4 d/db.im", res.grad[3], 0.0);
  }

  // R3-7: tanh/tan derivatives beyond 300 (1e260 * Re(tanh(300+0i)) -> grad
  // ~ 1.06015862).
  {
    const std::string code = R"(
      parameters {
        complex z;
        complex w;
      }
      model {
        target += 1e260 * get_real(tanh(z)) + 1e260 * get_imag(tan(w));
      }
    )";
    CompiledModel cm = compile_stan_model("r3_tanh_tan_300", code);
    const std::vector<double> q = {300.0, 0.0, 0.0, 300.0};
    EvalResult res = eval_both_engines("r3_tanh_tan_300", cm, q);
    const double e300 = std::exp(-300.0);
    const double want = (2.0 * e300) * ((2.0 * e300) * 1e260);
    expect_rel("R3-7 d/dz.re 1e260*Re(tanh(300))", res.grad[0], want);
    expect_rel("R3-7 d/dw.im 1e260*Im(tan(300i))", res.grad[3], want);
  }

  // R4-1: Div denominator pullback when ga = adj/conj(b) underflows but
  // -(adj * conj(w)) / conj(b) is finite (a=1e308, b=1e154, seed=1e-200 ->
  // db=-1e-200).
  {
    const std::string code = R"(
      parameters {
        complex a;
        complex b;
      }
      model {
        target += 1e-200 * get_real(a / b);
      }
    )";
    CompiledModel cm = compile_stan_model("r4_div_den_underflow", code);
    const std::vector<double> q = {1e308, 0.0, 1e154, 0.0};
    EvalResult res = eval_both_engines("r4_div_den_underflow", cm, q);
    expect_rel("R4-1 d/db.re", res.grad[2], -1e-200);
    expect_rel("R4-1 d/db.im", res.grad[3], 0.0);
  }

  // R4-2: Log10 divide-order with denorm_min (a = seed = denorm_min ->
  // 1/ln(10)).
  {
    const std::string code = R"(
      data { real s; }
      parameters { complex a; }
      model { target += s * get_real(log10(a)); }
    )";
    const std::string data = R"({"s": 4.9406564584124654e-324})";
    CompiledModel cm = compile_stan_model("r4_log10_denorm", code, data);
    const double dmin = std::numeric_limits<double>::denorm_min();
    EvalResult res = eval_both_engines("r4_log10_denorm", cm, {dmin, 0.0});
    expect_rel("R4-2 log10 denorm grad", res.grad[0], 1.0 / std::log(10.0));
  }

  // R4-3: sech2_pullback damping BEFORE phase multiply (adj = 1.7e308
  // + 1.7e308i).
  {
    const std::string code = R"(
      parameters { complex z; }
      model {
        target += 1.7e308 * get_real(tanh(z)) + 1.7e308 * get_imag(tanh(z));
      }
    )";
    CompiledModel cm = compile_stan_model("r4_sech2_phase_overflow", code);
    EvalResult res =
        eval_both_engines("r4_sech2_phase_overflow", cm, {300.0, 0.25 * kPi});
    const double e300 = std::exp(-300.0);
    const double mag = (2.0 * e300) * ((2.0 * e300) * 1.7e308);
    expect_rel("R4-3 d/dz.re", res.grad[0], -mag);
    expect_rel("R4-3 d/dz.im", res.grad[1], mag);
  }

  // R4-4: exp(1450 + i*denorm_min) and sinh/cosh(1000 + i*denorm_min).
  {
    const std::string code = R"(
      data {
        complex z_exp;
        complex z_hyp;
      }
      parameters { real a; }
      model { target += -0.5 * a * a; }
      generated quantities {
        complex w_exp = exp(z_exp);
        complex w_sh = sinh(z_hyp);
        complex w_ch = cosh(z_hyp);
      }
    )";
    const std::string data = R"({
      "z_exp": [1450.0, 4.9406564584124654e-324],
      "z_hyp": [1000.0, 4.9406564584124654e-324]
    })";
    CompiledModel cm = compile_stan_model("r4_exp_mul_subnorm", code, data);
    EvalResult res = eval_both_engines("r4_exp_mul_subnorm", cm, {0.0});
    const double dmin = std::numeric_limits<double>::denorm_min();
    const double want_exp_im =
        std::exp(1450.0 - 2091.0 * std::log(2.0)) * std::ldexp(dmin, 2091);
    const double want_hyp_im =
        std::exp(1000.0 - 1442.0 * std::log(2.0)) * std::ldexp(dmin, 1441);
    expect_true("R4-4 Re(exp(1450+dmin*i)) == +inf",
                std::isinf(res.write_array[1]) && res.write_array[1] > 0.0);
    expect_rel("R4-4 Im(exp(1450+dmin*i))", res.write_array[2], want_exp_im);
    expect_rel("R4-4 Im(sinh(1000+dmin*i))", res.write_array[4], want_hyp_im);
    expect_rel("R4-4 Im(cosh(1000+dmin*i))", res.write_array[6], want_hyp_im);
  }

  // R5-1: Div pullback mixed-scale seed (a=b=1, seed=(1e308, 1e-100) ->
  // db=(-1e308, -1e-100) without flushing tiny component).
  {
    const std::string code = R"(
      parameters {
        complex a;
        complex b;
      }
      model {
        complex q = a / b;
        target += 1e308 * get_real(q) + 1e-100 * get_imag(q);
      }
    )";
    CompiledModel cm = compile_stan_model("r5_div_mixed_seed", code);
    EvalResult res =
        eval_both_engines("r5_div_mixed_seed", cm, {1.0, 0.0, 1.0, 0.0});
    expect_rel("R5-1 d/db.re", res.grad[2], -1e308);
    expect_rel("R5-1 d/db.im", res.grad[3], -1e-100);
  }

  // R5-2: Log10 pullback with large seed (a=0.5, seed=1e308 -> 2e308/ln(10)).
  {
    const std::string code = R"(
      parameters { complex a; }
      model { target += 1e308 * get_real(log10(a)); }
    )";
    CompiledModel cm = compile_stan_model("r5_log10_big_seed", code);
    EvalResult res = eval_both_engines("r5_log10_big_seed", cm, {0.5, 0.0});
    expect_rel("R5-2 log10 big seed grad", res.grad[0],
               (1e308 / std::log(10.0)) / 0.5);
  }

  // Array of complex_row_vector: dims() returns {K, 1, N}, so elementwise
  // abs/conj/to_complex/pow must index the N-th extent (dims[depth + 2]).
  {
    const std::string code = R"(
      data {
        array[3] row_vector[2] rr;
        array[3] complex_row_vector[2] cr;
      }
      parameters {
        array[3] complex_row_vector[2] cp;
      }
      transformed parameters {
        array[3] row_vector[2] a_cp = abs(cp);
        array[3] complex_row_vector[2] c_cp = conj(cp);
        array[3] complex_row_vector[2] tc = to_complex(rr, 0.5);
        array[3] complex_row_vector[2] pw = pow(cp, cr);
      }
      model {
        real acc = 0.0;
        for (i in 1:3)
          acc += -0.5 * sum(a_cp[i]) + 0.1 * get_real(sum(c_cp[i] + tc[i] + pw[i]));
        target += acc;
      }
    )";
    const std::string data = R"({
      "rr": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
      "cr": [[[1.0, 0.0], [2.0, 0.0]], [[1.5, 0.0], [0.5, 0.0]], [[2.0, 0.0], [1.0, 0.0]]]
    })";
    CompiledModel cm = compile_stan_model("arr_row_vec_cx", code, data);
    const std::vector<double> q = {1.1, 0.2, 1.3, -0.4, 0.9, 0.5,
                                   1.2, 0.1, 0.8, -0.3, 1.4, 0.6};
    EvalResult res = eval_both_engines("arr_row_vec_cx", cm, q);
    check_finite_diff_grad("arr_row_vec_cx", cm, q, res.grad);
  }

  // Complex matrix right-division: A / B == A * B^{-1} (matrix/matrix and
  // row_vector/matrix) verified via (A / B) * B == A and finite-diff AD.
  {
    const std::string code = R"(
      data {
        complex_matrix[2, 2] A;
        complex_row_vector[2] r;
      }
      parameters {
        complex_matrix[2, 2] B;
      }
      transformed parameters {
        complex_matrix[2, 2] X = A / B;
        complex_row_vector[2] y = r / B;
        complex_matrix[2, 2] resid_M = X * B - A;
        complex_row_vector[2] resid_r = y * B - r;
      }
      model {
        target += -0.5 * get_real(trace(X)) + 0.3 * get_imag(sum(y));
      }
    )";
    const std::string data = R"({
      "A": [[[1.0, 0.5], [-0.3, 1.2]], [[0.7, -0.4], [2.0, 0.1]]],
      "r": [[0.8, -0.6], [1.5, 0.2]]
    })";
    CompiledModel cm = compile_stan_model("cx_mdivide_right", code, data);
    const std::vector<double> q = {2.1, 0.3, -0.4, 0.7, 0.5, -0.6, 1.8, 0.2};
    EvalResult res = eval_both_engines("cx_mdivide_right", cm, q);
    check_finite_diff_grad("cx_mdivide_right", cm, q, res.grad);
    // resid_M (8 doubles) and resid_r (4 doubles) at end of write_array must be
    // 0.
    const size_t n_wa = res.write_array.size();
    for (size_t k = n_wa - 12; k < n_wa; ++k)
      expect_near("cx_mdivide_right: resid[" + std::to_string(k) + "]",
                  res.write_array[k], 0.0, 1e-12);
  }
}

void test_nested_arrays_and_broadcast() {
  const std::string code = R"(
    data {
      int<lower=1> N;
      vector[N] vr;
      array[2] complex_vector[N] avd;
    }
    parameters {
      array[2] complex_vector[N] avp;
      complex_matrix[2, 2] A;
      complex_matrix[2, 2] B;
    }
    transformed parameters {
      complex_vector[N] bc1 = to_complex(vr, 0.5);
      complex_vector[N] bc2 = to_complex(1.5, vr);
      complex_vector[2] rdp = rows_dot_product(A, B);
      complex_row_vector[2] cdp = columns_dot_product(A, B);
      complex_matrix[2, 2] dpre = diag_pre_multiply(avp[1][1:2], B);
      complex_matrix[2, 2] dpost = diag_post_multiply(A, avp[2][1:2]);
    }
    model {
      target += -0.2 * sum(abs(avp[1] - avd[1] + bc1))
                - 0.2 * sum(abs(avp[2] - avd[2] + bc2))
                - 0.1 * sum(abs(rdp)) - 0.1 * sum(abs(cdp))
                - 0.1 * get_real(trace(dpre + dpost));
    }
  )";
  const std::string data = R"({
    "N": 3,
    "vr": [0.5, -1.0, 2.0],
    "avd": [
      [[1.0, 0.1], [0.2, -0.3], [0.4, 0.5]],
      [[-0.5, 0.6], [0.7, -0.8], [0.9, 0.2]]
    ]
  })";
  CompiledModel cm = compile_stan_model("nested_arr_bc", code, data);
  // avp: 2*3*2 = 12, A: 2*2*2 = 8, B: 2*2*2 = 8 => 28
  std::vector<double> q(28);
  for (size_t k = 0; k < q.size(); ++k)
    q[k] = 0.15 * static_cast<double>((static_cast<int>(k) % 7) - 3) + 0.25;
  EvalResult res = eval_both_engines("nested_arr_bc", cm, q);
  check_finite_diff_grad("nested_arr_bc", cm, q, res.grad);

  // Verify exact CmdStan write_array names for array[2] complex_vector[3]
  const std::vector<std::string> expected_avp_wa = {
      "avp.1.1.real", "avp.1.1.imag", "avp.2.1.real", "avp.2.1.imag",
      "avp.1.2.real", "avp.1.2.imag", "avp.2.2.real", "avp.2.2.imag",
      "avp.1.3.real", "avp.1.3.imag", "avp.2.3.real", "avp.2.3.imag"};
  for (size_t k = 0; k < expected_avp_wa.size(); ++k)
    expect_true("nested_arr_bc: wa_names[" + std::to_string(k) + "]",
                res.wa_names[k] == expected_avp_wa[k]);

  // transform_inits roundtrip for array[2] complex_vector[3] + 2 matrices
  // avp in deserializer order: avp[0][0..2], avp[1][0..2]
  std::vector<double> unc(28, 0.0);
  unconstrain_inits_json(cm,
                         R"({
        "avp": [
          [[-0.2, -0.05], [0.1, 0.25], [0.4, 0.55]],
          [[0.7, -0.2], [-0.05, 0.1], [0.25, 0.4]]
        ],
        "A": [
          [[0.55, 0.7], [0.1, 0.25]],
          [[-0.2, -0.05], [0.4, 0.55]]
        ],
        "B": [
          [[0.7, -0.2], [0.25, 0.4]],
          [[-0.05, 0.1], [0.55, 0.7]]
        ]
      })",
                         unc.data());
  for (size_t k = 0; k < 28; ++k)
    expect_near("nested_arr_bc: init[" + std::to_string(k) + "]", unc[k], q[k],
                1e-14);
}

void test_empty_containers_and_div_validation() {
  // Invalid empty complex matrix right-divisions must be rejected BEFORE any
  // empty-matrix early return (both matrix/matrix and row_vector/matrix).
  auto expect_empty_div_throws = [](const std::string& name,
                                    const std::string& decls,
                                    const std::string& res_decl) {
    const std::string code =
        "parameters { real a; }\n"
        "model {\n" +
        decls + "\n  " + res_decl +
        "\n  target += -0.5 * a * a + 0.0 * num_elements(X);\n}\n";
    bool threw = false;
    std::string msg;
    try {
      CompiledModel cm = compile_stan_model(name, code);
      ir::StanLirRunner runner(cm.program.program, /*allow_native=*/false);
      double q = 0.0, g = 0.0;
      (void)runner.gradient(nullptr, &q, nullptr, &g);
    } catch (const std::exception& ex) {
      threw = true;
      msg = ex.what();
    }
    expect_true(name + " throws mdivide_right error (got: " + msg + ")",
                threw && msg.find("mdivide_right") != std::string::npos);
  };
  expect_empty_div_throws(
      "empty_div_0x2_3x3",
      "  complex_matrix[0, 2] A;\n  complex_matrix[3, 3] B = "
      "rep_matrix(to_complex(1.0, 0.0), 3, 3);",
      "complex_matrix[0, 2] X = A / B;");
  expect_empty_div_throws(
      "empty_div_0x2_2x3",
      "  complex_matrix[0, 2] A;\n  complex_matrix[2, 3] B = "
      "rep_matrix(to_complex(1.0, 0.0), 2, 3);",
      "complex_matrix[0, 2] X = A / B;");
  expect_empty_div_throws(
      "empty_div_2x0_1x1",
      "  complex_matrix[2, 0] A;\n  complex_matrix[1, 1] B = "
      "rep_matrix(to_complex(1.0, 0.0), 1, 1);",
      "complex_matrix[2, 0] X = A / B;");
  expect_empty_div_throws(
      "empty_div_r0_1x1",
      "  complex_row_vector[0] r;\n  complex_matrix[1, 1] B = "
      "rep_matrix(to_complex(1.0, 0.0), 1, 1);",
      "complex_row_vector[0] X = r / B;");
  expect_empty_div_throws(
      "empty_div_r0_0x2",
      "  complex_row_vector[0] r;\n  complex_matrix[0, 2] B;",
      "complex_row_vector[0] X = r / B;");

  // Valid empty complex matrix divisions and empty array dims() handling
  // (array[0] row_vector[2], nested array[2, 0] row_vector[2],
  // array[0] matrix[2, 3], array[0] vector[3], array[2] row_vector[0],
  // plus elementwise binary, prod, and UDF forwarding).
  const std::string code = R"(
    functions {
      array[] row_vector abs_rv1(array[] complex_row_vector x) {
        return abs(x);
      }
      array[,] row_vector abs_rv2(array[,] complex_row_vector x) {
        return abs(x);
      }
    }
    data {
      array[0] complex_row_vector[2] crv0;
      array[2, 0] complex_row_vector[2] crv20;
      array[0] complex_matrix[2, 3] cm0;
      array[0] complex_vector[3] cv0;
      array[2] complex_row_vector[0] crv_inner0;
      array[0] row_vector[2] rv0;
      array[0] complex ca0;
    }
    parameters {
      real a;
      array[0] complex_row_vector[2] p_crv0;
    }
    transformed parameters {
      complex_matrix[0, 2] A02;
      complex_matrix[2, 2] B22 = rep_matrix(to_complex(1.0, 0.0), 2, 2);
      complex_matrix[0, 2] Q02 = A02 / B22;
      complex_matrix[2, 0] A20;
      complex_matrix[0, 0] B00;
      complex_matrix[2, 0] Q20 = A20 / B00;
      complex_row_vector[0] r0;
      complex_row_vector[0] qr0 = r0 / B00;

      array[0] row_vector[2] abs0 = abs(crv0);
      array[0] complex_row_vector[2] conj0 = conj(crv0);
      array[0] complex_row_vector[2] tc0 = to_complex(rv0, 0.5);
      array[0] complex_row_vector[2] tc00 = to_complex(rv0, rv0);
      array[2, 0] row_vector[2] abs20 = abs(crv20);
      array[2, 0] complex_row_vector[2] conj20 = conj(crv20);
      array[0] matrix[2, 3] absm0 = abs(cm0);
      array[0] vector[3] absv0 = abs(cv0);
      array[2] row_vector[0] abs_inner0 = abs(crv_inner0);
      array[0] row_vector[2] udf0 = abs_rv1(crv0);
      array[2, 0] row_vector[2] udf20 = abs_rv2(crv20);
      complex p_empty = prod(ca0);
    }
    model {
      target += -0.5 * a * a + get_real(p_empty);
    }
    generated quantities {
      int n_q02 = rows(Q02) + cols(Q02);
      int n_q20 = rows(Q20) + cols(Q20);
      int n_qr0 = cols(qr0);
      int n_abs0 = size(abs0) + size(udf0) + size(tc00);
      int n_abs20 = size(abs20) + size(udf20);
      int n_absm0 = size(absm0);
      int n_absv0 = size(absv0);
      int n_inner0 = size(abs_inner0);
      int n_conj0 = size(conj0) + size(tc0) + size(conj20);
    }
  )";
  const std::string data = R"({
    "crv0": [],
    "crv20": [[], []],
    "cm0": [],
    "cv0": [],
    "crv_inner0": [[], []],
    "rv0": [],
    "ca0": []
  })";
  CompiledModel cm = compile_stan_model("empty_cx", code, data);
  EvalResult res = eval_both_engines("empty_cx", cm, {0.5});
  // lp = -0.5 * 0.25 + Re(prod(empty) = 1.0) = 0.875
  expect_near("empty_cx: lp", res.lp, 0.875, 1e-12);
  expect_near("empty_cx: grad", res.grad[0], -0.5, 1e-12);
  // GQ trailing 9 ints: n_q02=2, n_q20=2, n_qr0=0, n_abs0=0, n_abs20=4,
  // n_absm0=0, n_absv0=0, n_inner0=2, n_conj0=2.
  const size_t n = res.write_array.size();
  expect_true("empty_cx: wa len >= 10", n >= 10);
  const double want[9] = {2, 2, 0, 0, 4, 0, 0, 2, 2};
  for (size_t k = 0; k < 9; ++k)
    expect_near("empty_cx: gq[" + std::to_string(k) + "]",
                res.write_array[n - 9 + k], want[k], 1e-12);
}

void test_user_udf_solve_lyapunov() {
  const std::string code = R"(
    functions {
      complex solve_lyapunov(real a, real b) {
        return to_complex(a + 2.0 * b, a - b);
      }
    }
    parameters {
      real a;
      real b;
    }
    model {
      complex z = solve_lyapunov(a, b);
      target += get_real(solve_lyapunov(a, b)) + get_imag(z);
    }
  )";
  CompiledModel cm = compile_stan_model("udf_solve_lyapunov", code, "{}");
  EvalResult res = eval_both_engines("udf_solve_lyapunov", cm, {1.5, -0.5});
  // Re(z) = a + 2b = 0.5, Im(z) = a - b = 2.0 -> lp = 2.5, grad = (2.0, 1.0)
  expect_near("udf_solve_lyapunov: lp", res.lp, 2.5, 1e-12);
  expect_near("udf_solve_lyapunov: grad[0]", res.grad[0], 2.0, 1e-12);
  expect_near("udf_solve_lyapunov: grad[1]", res.grad[1], 1.0, 1e-12);
}

void test_p1a_hermitian_add_diag_symmetrize_and_print() {
  // 1. Hermitian dot_self on complex_vector / complex_row_vector
  //    (z = [i] -> +1, not -1; real-coord pullback = (2*Re, 2*Im)).
  {
    const std::string code = R"(
      parameters {
        complex_vector[2] v;
        complex_row_vector[1] r;
      }
      model {
        complex dv = dot_self(v);
        complex dr = dot_self(r);
        target += get_real(dv) + 3.0 * get_imag(dv) +
                  2.0 * get_real(dr) - get_imag(dr);
      }
    )";
    CompiledModel cm = compile_stan_model("cx_dot_self", code, "{}");
    EvalResult res =
        eval_both_engines("cx_dot_self", cm, {0.0, 1.0, 2.0, -3.0, 0.0, 1.0});
    expect_near("cx_dot_self: lp", res.lp, 16.0, 1e-12);
    expect_near("cx_dot_self: v[1].re", res.grad[0], 0.0, 1e-12);
    expect_near("cx_dot_self: v[1].im", res.grad[1], 2.0, 1e-12);
    expect_near("cx_dot_self: v[2].re", res.grad[2], 4.0, 1e-12);
    expect_near("cx_dot_self: v[2].im", res.grad[3], -6.0, 1e-12);
    expect_near("cx_dot_self: r[1].re", res.grad[4], 0.0, 1e-12);
    expect_near("cx_dot_self: r[1].im", res.grad[5], 4.0, 1e-12);
  }

  // 2. columns_dot_self and rows_dot_self on complex_matrix (Hermitian norms).
  {
    const std::string code = R"(
      parameters { complex_matrix[2, 2] M; }
      model {
        complex_row_vector[2] cs = columns_dot_self(M);
        complex_vector[2] rs = rows_dot_self(M);
        target += get_real(cs[1]) + 2.0 * get_real(cs[2]) +
                  3.0 * get_real(rs[1]) + 4.0 * get_real(rs[2]) +
                  get_imag(cs[1]) + get_imag(rs[2]);
      }
    )";
    CompiledModel cm = compile_stan_model("cx_col_row_dot_self", code, "{}");
    const std::vector<double> q = {1, 2, 3, 4, 5, 6, 7, 8};
    EvalResult res = eval_both_engines("cx_col_row_dot_self", cm, q);
    const double lp_want =
        4 * (1 + 4) + 5 * (9 + 16) + 5 * (25 + 36) + 6 * (49 + 64);
    expect_near("cx_col_row_dot_self: lp", res.lp, lp_want, 1e-11);
    const double w[4] = {4, 5, 5, 6};
    for (int k = 0; k < 4; ++k) {
      expect_near("cx_col_row_dot_self: gRe", res.grad[2 * k],
                  2.0 * w[k] * q[2 * k], 1e-11);
      expect_near("cx_col_row_dot_self: gIm", res.grad[2 * k + 1],
                  2.0 * w[k] * q[2 * k + 1], 1e-11);
    }
  }

  // 3. add_diag with complex/real promotions and self-aliasing snapshot.
  {
    const std::string code = R"(
      parameters {
        complex_matrix[2, 2] C;
        matrix[2, 2] R;
        complex_vector[2] cv;
        real s;
      }
      model {
        complex_matrix[2, 2] A = add_diag(C, cv);
        A = add_diag(A, A[1:2, 1]);
        complex_matrix[2, 2] B = add_diag(R, cv);
        complex_matrix[2, 2] D = add_diag(C, s);
        target += get_real(A[1,1]) + get_imag(A[2,2]) +
                  get_real(B[1,1]) + get_imag(B[2,2]) +
                  get_real(D[1,1]) + get_imag(D[2,2]);
      }
    )";
    CompiledModel cm = compile_stan_model("cx_add_diag", code, "{}");
    const std::vector<double> q = {
        1,   2,    3,   4,   5, 6, 7, 8,  // C
        0.5, -0.5, 1.5, 2.5,              // R
        10,  20,   30,  40,               // cv
        3.0                               // s
    };
    EvalResult res = eval_both_engines("cx_add_diag", cm, q);
    expect_near("cx_add_diag: lp", res.lp, 22 + 52 + 10.5 + 40 + 4 + 8, 1e-12);
    expect_near("cx_add_diag: dC11.re", res.grad[0], 3.0, 1e-12);
    expect_near("cx_add_diag: dC21.im", res.grad[3], 1.0, 1e-12);
    expect_near("cx_add_diag: dC22.im", res.grad[7], 2.0, 1e-12);
    expect_near("cx_add_diag: ds", res.grad[16], 1.0, 1e-12);
  }

  // 4. symmetrize_from_lower_tri (Hermitian off-diag, diagonal preserved).
  {
    const std::string code = R"(
      parameters { complex_matrix[2, 2] C; }
      model {
        complex_matrix[2, 2] S = symmetrize_from_lower_tri(C);
        target += get_real(S[1, 1]) + 2.0 * get_imag(S[1, 1]) +
                  3.0 * get_real(S[1, 2]) + 5.0 * get_imag(S[1, 2]) +
                  7.0 * get_real(S[2, 1]) + 11.0 * get_imag(S[2, 1]);
      }
    )";
    CompiledModel cm = compile_stan_model("cx_sym_lower", code, "{}");
    EvalResult res =
        eval_both_engines("cx_sym_lower", cm, {1, 2, 3, 4, 5, 6, 7, 8});
    expect_near("cx_sym_lower: lp", res.lp,
                1 + 2 * 2 + 3 * 3 + 5 * (-4) + 7 * 3 + 11 * 4, 1e-12);
    expect_near("cx_sym_lower: dC11.re", res.grad[0], 1.0, 1e-12);
    expect_near("cx_sym_lower: dC11.im", res.grad[1], 2.0, 1e-12);
    expect_near("cx_sym_lower: dC21.re", res.grad[2], 10.0, 1e-12);
    expect_near("cx_sym_lower: dC21.im", res.grad[3], 6.0, 1e-12);
    expect_near("cx_sym_lower: dC12.re", res.grad[4], 0.0, 1e-12);
    expect_near("cx_sym_lower: dC12.im", res.grad[5], 0.0, 1e-12);
  }

  // 5. print() of complex containers and complex values inside tuple arrays.
  {
    const std::string code = R"(
      data {
        complex_vector[2] cv;
        complex_matrix[2, 2] cm;
        array[2] tuple(complex_vector[2], int) ta;
      }
      parameters { real a; }
      model {
        print("cv=", cv, " cm=", cm, " ta=", ta);
        target += -0.5 * a * a;
      }
    )";
    const std::string data =
        R"({"cv": [[1,2],[3,4]], "cm": [[[1,0],[2,1]],[[3,2],[4,3]]], )"
        R"("ta": [{"1": [[5,6],[7,8]], "2": 9}, {"1": [[1,1],[2,2]], "2": 3}]})";
    CompiledModel cm = compile_stan_model("cx_print_all", code, data);
    std::string printed;
    set_message_sink(
        [&](const char* text, std::size_t len) { printed.append(text, len); });
    EvalResult res = eval_both_engines("cx_print_all", cm, {0.2});
    set_message_sink(nullptr);
    expect_near("cx_print_all: lp", res.lp, -0.02, 1e-12);
    expect_true("cx_print_all: contains cv",
                printed.find("cv=[(1,2),(3,4)]") != std::string::npos);
    expect_true(
        "cx_print_all: contains cm",
        printed.find("cm=[[(1,0),(2,1)],[(3,2),(4,3)]]") != std::string::npos);
    expect_true("cx_print_all: contains ta",
                printed.find("ta=[([(5,6),(7,8)],9),([(1,1),(2,2)],3)]") !=
                    std::string::npos);
  }

  // 6. Nested tuple real->complex promotion, indexed assignment, and
  // overlapping destinations.
  {
    const std::string code = R"(
      parameters {
        real a;
        vector[2] x;
      }
      model {
        tuple(complex_vector[2], tuple(complex, real)) t;
        (t.1, (t.2.1, t.2.2)) = (x, (a, 2.0 * a));
        tuple(complex, complex) p = (to_complex(a, x[1]), to_complex(x[2], -a));
        (p.1, p.2) = (p.2, p.1);
        array[2] tuple(complex, real) arr;
        arr[1] = (to_complex(x[1], 1.0), a);
        arr[2] = (to_complex(x[2], 2.0), 3.0 * a);
        (arr[1].1, arr[1].2) = (x[2], 3.0 * arr[1].2);
        (arr[2].1, arr[2].2) = (arr[1].1, arr[1].2);
        target += get_real(t.1[1]) + get_imag(t.1[2]) +
                  get_real(t.2.1) + get_imag(t.2.1) + t.2.2 +
                  get_real(p.1) + 2.0 * get_imag(p.2) +
                  get_real(arr[1].1) + get_imag(arr[2].1) +
                  arr[1].2 + 4.0 * arr[2].2;
      }
    )";
    CompiledModel cm =
        compile_stan_model("cx_tuple_nested_promote", code, "{}");
    EvalResult res =
        eval_both_engines("cx_tuple_nested_promote", cm, {1.5, 2.0, 3.0});
    // t: 2.0 + 0 + 1.5 + 0 + 3.0 = 6.5
    // p after swap: p.1=(3,-1.5), p.2=(1.5,2) -> 3 + 2*2 = 7.0
    // arr: arr[1]=((3,0),4.5), arr[2]=((3,0),4.5)
    //   -> 3 + 0 + 4.5 + 4*4.5 = 25.5
    expect_near("cx_tuple_nested_promote: lp", res.lp, 6.5 + 7.0 + 25.5, 1e-12);
    expect_near("cx_tuple_nested_promote: da", res.grad[0], 3.0 + 0.0 + 15.0,
                1e-12);
    expect_near("cx_tuple_nested_promote: dx[1]", res.grad[1], 1.0 + 2.0,
                1e-12);
    expect_near("cx_tuple_nested_promote: dx[2]", res.grad[2], 1.0 + 1.0,
                1e-12);
  }

  // 7. Argument evaluation order in print() with real + complex side effects.
  {
    const std::string code = R"(
      functions {
        real first_eff(real x) {
          print("FIRST");
          return x + 1.0;
        }
        complex_vector second_eff(real x) {
          print("SECOND");
          complex_vector[2] v;
          v[1] = to_complex(x, 2.0);
          v[2] = to_complex(3.0, -x);
          return v;
        }
      }
      parameters { real a; }
      model {
        print("res=", first_eff(a), " ", second_eff(a));
        print("real_only=", first_eff(a), " ", get_real(second_eff(a)[1]));
        target += -0.5 * a * a;
      }
    )";
    CompiledModel cm = compile_stan_model("cx_print_eval_order", code, "{}");
    std::string printed;
    set_message_sink(
        [&](const char* text, std::size_t len) { printed.append(text, len); });
    EvalResult res = eval_both_engines("cx_print_eval_order", cm, {0.5});
    set_message_sink(nullptr);
    expect_near("cx_print_eval_order: lp", res.lp, -0.125, 1e-12);
    const std::size_t p1 = printed.find("FIRST");
    const std::size_t p2 = printed.find("SECOND");
    const std::size_t p3 = printed.find("res=1.5 [(0.5,2),(3,-0.5)]");
    expect_true("cx_print_eval_order: FIRST before SECOND",
                p1 != std::string::npos && p2 != std::string::npos && p1 < p2);
    expect_true("cx_print_eval_order: formatted result after effects",
                p3 != std::string::npos && p2 < p3);
    const std::size_t q1 = printed.find("FIRST", p3 + 1);
    const std::size_t q2 = printed.find("SECOND", p3 + 1);
    const std::size_t q3 = printed.find("real_only=1.5 0.5", p3 + 1);
    expect_true("cx_print_eval_order: real_only FIRST before SECOND",
                q1 != std::string::npos && q2 != std::string::npos && q1 < q2);
    expect_true("cx_print_eval_order: real_only result after effects",
                q3 != std::string::npos && q2 < q3);
  }
}

void test_to_vector_and_row_vector_array() {
  const std::string code = R"(
    parameters {
      complex_matrix[2, 2] A;
    }
    model {
      array[2] complex_vector[2] cols = to_vector_array(A);
      array[2] complex_row_vector[2] rows = to_row_vector_array(A);
      target += get_real(cols[1, 2]) + 2.0 * get_imag(cols[2, 1]) +
                3.0 * get_real(rows[1, 2]) + 4.0 * get_imag(rows[2, 1]);
    }
  )";
  CompiledModel cm = compile_stan_model("cx_to_vec_rowvec_array", code, "{}");
  // Column-major pairs (re, im) for A(1,1), A(2,1), A(1,2), A(2,2):
  EvalResult res = eval_both_engines("cx_to_vec_rowvec_array", cm,
                                     {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
  // cols[1,2]=A(2,1) re=3; cols[2,1]=A(1,2) im=6; rows[1,2]=A(1,2) re=5;
  // rows[2,1]=A(2,1) im=4.
  expect_near("cx_to_vec_rowvec_array: lp", res.lp,
              3.0 + 2.0 * 6.0 + 3.0 * 5.0 + 4.0 * 4.0, 1e-12);
  expect_near("cx_to_vec_rowvec_array: dRe(2,1)", res.grad[2], 1.0, 1e-12);
  expect_near("cx_to_vec_rowvec_array: dIm(2,1)", res.grad[3], 4.0, 1e-12);
  expect_near("cx_to_vec_rowvec_array: dRe(1,2)", res.grad[4], 3.0, 1e-12);
  expect_near("cx_to_vec_rowvec_array: dIm(1,2)", res.grad[5], 2.0, 1e-12);
}

void test_p1b_complex_linalg_dispatch() {
  auto check_fd = [](const std::string& label, const CompiledModel& cm,
                     const std::vector<double>& q, double eps = 1e-6,
                     double tol = 1e-6) {
    EvalResult res = eval_both_engines(label, cm, q);
    ir::StanLirRunner runner(cm.program.program, /*allow_native=*/false);
    for (std::size_t i = 0; i < q.size(); ++i) {
      std::vector<double> qp = q, qm = q;
      qp[i] += eps;
      qm[i] -= eps;
      std::vector<double> gp(q.size(), 0.0), gm(q.size(), 0.0);
      double lp = runner.gradient(nullptr, qp.data(), nullptr, gp.data());
      double lm = runner.gradient(nullptr, qm.data(), nullptr, gm.data());
      double fd = (lp - lm) / (2.0 * eps);
      expect_near(label + " fd[" + std::to_string(i) + "]", res.grad[i], fd,
                  tol);
    }
    return res;
  };

  auto expect_eval_throws = [](const std::string& label,
                               const std::string& code,
                               const std::string& data_json,
                               const std::vector<double>& q,
                               const std::string& want_substr) {
    CompiledModel cm = compile_stan_model(label, code, data_json);
    for (bool allow_native : {false, true}) {
      bool threw = false;
      std::string msg;
      try {
        ir::StanLirRunner runner(cm.program.program, allow_native);
        std::vector<double> g(q.size(), 0.0);
        (void)runner.gradient(nullptr, q.data(), nullptr, g.data());
      } catch (const std::exception& e) {
        threw = true;
        msg = e.what();
      }
      const std::string tag = label + (allow_native ? " (jit)" : " (interp)");
      expect_true(tag + ": throws", threw);
      if (threw)
        expect_true(
            tag + ": message contains '" + want_substr + "', got '" + msg + "'",
            msg.find(want_substr) != std::string::npos);
    }
  };

  // 1. fft / inv_fft / fft2 / inv_fft2: round-trip, empty shapes, active FD.
  {
    const std::string code = R"(
      parameters {
        complex_vector[3] x;
        complex_matrix[2, 2] M;
      }
      transformed parameters {
        complex_vector[3] fx = fft(x);
        complex_vector[3] rx = inv_fft(fx);
        complex_matrix[2, 2] fm = fft2(M);
        complex_matrix[2, 2] rm = inv_fft2(fm);
        complex_vector[0] e0 = fft(rep_vector(to_complex(0, 0), 0));
        complex_matrix[0, 2] e2 = fft2(rep_matrix(to_complex(0, 0), 0, 2));
      }
      model {
        target += get_real(fx[1]) + 0.5 * get_imag(fx[2]) - 0.3 * get_real(fx[3])
                + get_real(fm[1, 2]) - 0.7 * get_imag(fm[2, 1])
                + 0.2 * get_real(rx[2]) + 0.4 * get_imag(rm[1, 1]);
      }
    )";
    CompiledModel cm = compile_stan_model("p1b_fft_e2e", code);
    const std::vector<double> q = {0.4,  -0.2, 1.1, 0.3, -0.5, 0.8, 0.2,
                                   -0.3, 0.7,  0.5, 1.2, -0.4, 0.6, 0.9};
    EvalResult res = check_fd("p1b_fft_e2e", cm, q, 1e-6, 1e-6);
    // wa starts with x(6), M(8), fx(6), rx(6), fm(8), rm(8)
    for (int i = 0; i < 6; ++i)
      expect_near("p1b_fft_e2e rx roundtrip", res.write_array[20 + i], q[i],
                  1e-12);
    for (int i = 0; i < 8; ++i)
      expect_near("p1b_fft_e2e rm roundtrip", res.write_array[34 + i], q[6 + i],
                  1e-12);
  }

  // 2. mdivide_right & Divide__: mixed real/complex, matrix & row_vector,
  //    empty 0x2 / 2x2, and FD gradients.
  {
    const std::string code = R"(
      parameters {
        complex_matrix[2, 2] B;
        complex_matrix[2, 2] A;
        matrix[2, 2] Br;
        row_vector[2] rr;
        complex_row_vector[2] rc;
      }
      transformed parameters {
        complex_matrix[2, 2] X1 = mdivide_right(B, A);
        complex_matrix[2, 2] X2 = Br / A;
        complex_matrix[2, 2] X3 = B / to_matrix(get_real(A));
        complex_row_vector[2] xr1 = rr / A;
        complex_row_vector[2] xr2 = mdivide_right(rc, A);
        complex_matrix[2, 2] res1 = X1 * A - B;
        complex_matrix[2, 2] res2 = X2 * A - Br;
        complex_matrix[0, 2] e0 = mdivide_right(rep_matrix(to_complex(0, 0), 0, 2), A);
      }
      model {
        target += get_real(X1[1, 1]) - 0.4 * get_imag(X1[2, 1])
                + 0.3 * get_real(X2[1, 2]) + 0.5 * get_imag(X3[2, 2])
                + 0.2 * get_real(xr1[1]) - 0.6 * get_imag(xr2[2]);
      }
    )";
    CompiledModel cm = compile_stan_model("p1b_mdivide_right_e2e", code);
    const std::vector<double> q = {
        0.5, -0.2, 0.3,  0.7, -0.4, 0.6,  0.8, 0.1,   // B (8)
        2.1, 0.3,  -0.2, 0.4, 0.5,  -0.1, 1.8, -0.2,  // A (8)
        0.4, -0.3, 0.9,  0.2,                         // Br (4)
        0.6, -0.5,                                    // rr (2)
        0.2, 0.8,  -0.3, 0.4,                         // rc (4)
    };
    EvalResult res = check_fd("p1b_mdivide_right_e2e", cm, q, 1e-6, 1e-6);
    // Residual checks: X1(8), X2(8), X3(8), xr1(4), xr2(4), res1(8), res2(8)
    const std::size_t off_res1 = q.size() + 8 + 8 + 8 + 4 + 4;
    for (std::size_t i = 0; i < 16; ++i)
      expect_near("p1b_mdivide_right_e2e residual",
                  res.write_array[off_res1 + i], 0.0, 1e-12);
  }

  // 3. solve_sylvester: mixed real/complex, residual, empty, singular throw.
  {
    const std::string code = R"(
      parameters {
        complex_matrix[2, 2] A;
        matrix[2, 2] B;
        complex_matrix[2, 2] C;
      }
      transformed parameters {
        complex_matrix[2, 2] X = solve_sylvester(A, B, C);
        complex_matrix[2, 2] resid = A * X + X * B - C;
        complex_matrix[2, 0] e20 = solve_sylvester(A, rep_matrix(0, 0, 0),
                                                   rep_matrix(to_complex(0, 0), 2, 0));
      }
      model {
        target += get_real(X[1, 1]) + 0.5 * get_imag(X[1, 2])
                - 0.3 * get_real(X[2, 1]) + 0.8 * get_imag(X[2, 2]);
      }
    )";
    CompiledModel cm = compile_stan_model("p1b_sylvester_e2e", code);
    const std::vector<double> q = {
        2.0, 0.2,  0.3, -0.1, -0.2, 0.4, 2.5, 0.3,   // A (8)
        1.5, -0.3, 0.2, 2.2,                         // B (4)
        0.5, -0.4, 0.7, 0.2,  -0.3, 0.6, 1.0, -0.5,  // C (8)
    };
    EvalResult res = check_fd("p1b_sylvester_e2e", cm, q, 1e-6, 1e-6);
    const std::size_t off_resid = q.size() + 8;
    for (std::size_t i = 0; i < 8; ++i)
      expect_near("p1b_sylvester_e2e residual", res.write_array[off_resid + i],
                  0.0, 1e-12);
    expect_eval_throws("p1b_sylvester_singular",
                       R"(
          parameters { real a; }
          model {
            matrix[2, 2] A = [[1.0, 0.0], [0.0, 2.0]];
            matrix[2, 2] B = [[-1.0, 0.0], [0.0, 3.0]];
            complex_matrix[2, 2] X = solve_sylvester(A, B, to_complex(A, 0));
            target += a + get_real(X[1, 1]);
          }
        )",
                       "{}", {0.0}, "singular");
  }

  // 4. complex_schur_decompose / _t / _u: real & complex, identity, FD, empty.
  {
    const std::string code = R"(
      parameters {
        complex_matrix[2, 2] A;
        matrix[2, 2] Ar;
      }
      transformed parameters {
        tuple(complex_matrix[2, 2], complex_matrix[2, 2]) sc = complex_schur_decompose(A);
        complex_matrix[2, 2] Tc = complex_schur_decompose_t(A);
        complex_matrix[2, 2] Uc = complex_schur_decompose_u(A);
        complex_matrix[2, 2] Tr = complex_schur_decompose_t(Ar);
        complex_matrix[2, 2] resid = sc.1 * sc.2 * conj(sc.1') - A;
        complex_matrix[0, 2] e02 = complex_schur_decompose_t(rep_matrix(0, 0, 2));
      }
      model {
        // Gauge-invariant loss in diagonal(T) and |T_12|^2 + |U_11|^2
        target += get_real(Tc[1, 1]) - 0.5 * get_imag(Tc[2, 2])
                + 0.4 * norm(sc.2[1, 2]) + 0.3 * norm(Uc[1, 1])
                + get_real(Tr[1, 1]) + 0.6 * get_real(Tr[2, 2]);
      }
    )";
    CompiledModel cm = compile_stan_model("p1b_schur_e2e", code);
    const std::vector<double> q = {
        1.2, 0.3,  -0.4, 0.5, 0.6, -0.2, 2.7, -0.4,  // A (8)
        1.0, -0.5, 0.4,  2.3,                        // Ar (4)
    };
    EvalResult res = check_fd("p1b_schur_e2e", cm, q, 1e-6, 1e-5);
    // sc.1(8), sc.2(8), Tc(8), Uc(8), Tr(8), resid(8)
    const std::size_t off_resid = q.size() + 40;
    for (std::size_t i = 0; i < 8; ++i)
      expect_near("p1b_schur_e2e residual", res.write_array[off_resid + i], 0.0,
                  1e-11);
  }

  // 5. eigendecompose / eigenvalues / eigenvectors: real & complex, FD, empty.
  {
    const std::string code = R"(
      parameters {
        complex_matrix[2, 2] A;
        matrix[2, 2] Ar;
      }
      transformed parameters {
        tuple(complex_matrix[2, 2], complex_vector[2]) ec = eigendecompose(A);
        complex_vector[2] lc = eigenvalues(A);
        complex_matrix[2, 2] vc = eigenvectors(A);
        complex_vector[2] lr = eigenvalues(Ar);
        complex_matrix[2, 2] resid = A * ec.1 - ec.1 * diag_matrix(ec.2);
        complex_vector[0] e0 = eigenvalues(rep_matrix(0, 0, 0));
      }
      model {
        // Gauge-invariant loss (|V_ij|^2 and eigenvalues).
        target += get_real(lc[1]) + 0.4 * get_imag(lc[2])
                + 0.3 * norm(ec.1[1, 1]) - 0.2 * norm(vc[2, 1])
                + get_real(lr[1]) + 0.5 * get_real(lr[2]);
      }
    )";
    CompiledModel cm = compile_stan_model("p1b_eigen_e2e", code);
    const std::vector<double> q = {
        1.1, 0.2, 0.3,  -0.2, -0.4, 0.5, 2.8, -0.3,  // A (8)
        1.2, 0.4, -0.3, 2.6,                         // Ar (4)
    };
    EvalResult res = check_fd("p1b_eigen_e2e", cm, q, 1e-6, 1e-5);
    // ec.1(8), ec.2(4), lc(4), vc(8), lr(4), resid(8)
    const std::size_t off_resid = q.size() + 28;
    for (std::size_t i = 0; i < 8; ++i)
      expect_near("p1b_eigen_e2e residual", res.write_array[off_resid + i], 0.0,
                  1e-11);
  }

  // 6. eigendecompose_sym / eigenvalues_sym / eigenvectors_sym:
  //    complex-symmetric input, zero-imag eigenvalues, non-symmetric throws.
  {
    const std::string code = R"(
      parameters {
        real d1;
        real d2;
        complex off;
      }
      transformed parameters {
        complex_matrix[2, 2] A;
        A[1, 1] = to_complex(d1, 0.0);
        A[2, 2] = to_complex(d2, 0.0);
        A[1, 2] = off;
        A[2, 1] = off;
        tuple(complex_matrix[2, 2], complex_vector[2]) es = eigendecompose_sym(A);
        complex_vector[2] ls = eigenvalues_sym(A);
        complex_matrix[2, 2] vs = eigenvectors_sym(A);
      }
      model {
        target += get_real(ls[1]) + 0.7 * get_real(ls[2])
                + 0.4 * norm(es.1[1, 1]) + 0.2 * norm(vs[1, 2]);
      }
    )";
    CompiledModel cm = compile_stan_model("p1b_eigen_sym_e2e", code);
    const std::vector<double> q = {1.0, 3.1, 0.5, 0.3};
    EvalResult res = check_fd("p1b_eigen_sym_e2e", cm, q, 1e-6, 1e-5);
    // wa: params(4), A(8), es.1(8), es.2(4), ls(4), vs(8)
    expect_near("p1b_eigen_sym_e2e imag(ls[1]) == 0",
                res.write_array[4 + 8 + 8 + 4 + 1], 0.0, 1e-15);
    expect_near("p1b_eigen_sym_e2e imag(ls[2]) == 0",
                res.write_array[4 + 8 + 8 + 4 + 3], 0.0, 1e-15);
    expect_eval_throws("p1b_eigen_sym_nonsym",
                       R"(
          parameters { real a; }
          model {
            complex_matrix[2, 2] A;
            A[1, 1] = to_complex(1.0, 0.0);
            A[2, 2] = to_complex(2.0, 0.0);
            A[1, 2] = to_complex(0.0, 1.0);
            A[2, 1] = to_complex(0.0, -1.0); // Hermitian, NOT symmetric!
            complex_vector[2] l = eigenvalues_sym(A);
            target += a + get_real(l[1]);
          }
        )",
                       "{}", {0.0}, "not symmetric");
  }

  // 7. svd / svd_U / svd_V / singular_values: rectangular 3x2, REAL d, FD.
  {
    const std::string code = R"(
      parameters {
        complex_matrix[3, 2] A;
      }
      transformed parameters {
        tuple(complex_matrix[3, 2], vector[2], complex_matrix[2, 2]) s = svd(A);
        complex_matrix[3, 2] U = svd_U(A);
        complex_matrix[2, 2] V = svd_V(A);
        vector[2] sv = singular_values(A);
        complex_matrix[3, 2] resid = s.1 * diag_matrix(to_complex(s.2, 0)) * conj(s.3') - A;
        vector[0] e0 = singular_values(rep_matrix(to_complex(0, 0), 0, 2));
      }
      model {
        target += sv[1] + 0.6 * sv[2] + 0.3 * norm(s.1[1, 1])
                + 0.2 * norm(U[2, 2]) + 0.5 * norm(V[1, 2]);
      }
    )";
    CompiledModel cm = compile_stan_model("p1b_svd_e2e", code);
    const std::vector<double> q = {1.2,  0.3, -0.4, 0.7, 0.5, -0.2,
                                   -0.3, 0.8, 1.5,  0.2, 0.4, -0.6};
    EvalResult res = check_fd("p1b_svd_e2e", cm, q, 1e-6, 1e-5);
    // s.1(12), s.2(2), s.3(8), U(12), V(8), sv(2), resid(12)
    const std::size_t off_resid = q.size() + 12 + 2 + 8 + 12 + 8 + 2;
    for (std::size_t i = 0; i < 12; ++i)
      expect_near("p1b_svd_e2e residual", res.write_array[off_resid + i], 0.0,
                  1e-11);
  }

  // 8. P1-B R1 regressions: zero-cotangent repeated-eigenvalue / zero-matrix
  //    backward guards (no 0/0 NaN contamination) and both 0xm / mx0 empty
  //    eigenvalues / eigenvalues_sym shapes.
  {
    const std::string code = R"(
      parameters {
        complex_matrix[2, 2] A;
        matrix[2, 2] Ar;
      }
      transformed parameters {
        tuple(complex_matrix[2, 2], complex_matrix[2, 2]) sc = complex_schur_decompose(A);
        tuple(complex_matrix[2, 2], complex_vector[2]) ec = eigendecompose(A);
        complex_matrix[2, 2] vc = eigenvectors(Ar);
        tuple(complex_matrix[2, 2], complex_vector[2]) es = eigendecompose_sym(A);
        tuple(complex_matrix[3, 2], vector[2], complex_matrix[2, 2]) sv =
            svd(rep_matrix(to_complex(0.0, 0.0), 3, 2));
        complex_vector[0] e02 = eigenvalues(rep_matrix(0.0, 0, 2));
        complex_vector[0] e20 = eigenvalues(rep_matrix(0.0, 2, 0));
        complex_vector[0] es02 = eigenvalues_sym(rep_matrix(to_complex(0.0, 0.0), 0, 2));
        complex_vector[0] es20 = eigenvalues_sym(rep_matrix(to_complex(0.0, 0.0), 2, 0));
      }
      model {
        // Unused transformed parameters at all-zero repeated eigenvalues.
      }
    )";
    CompiledModel cm = compile_stan_model("p1b_zero_adj_and_rect_empty", code);
    const std::vector<double> q(12, 0.0);
    EvalResult res = eval_both_engines("p1b_zero_adj_and_rect_empty", cm, q);
    expect_near("p1b_zero_adj lp", res.lp, 0.0, 1e-15);
    for (std::size_t i = 0; i < q.size(); ++i)
      expect_near("p1b_zero_adj grad[" + std::to_string(i) + "]", res.grad[i],
                  0.0, 1e-15);
  }

  // 7. Complex solve_lyapunov: all 3 complex overloads, residual
  //    A * X + X * conj(A') - C == 0, empty 0x0, dim mismatch throw, and FD.
  {
    const std::string code = R"(
      parameters {
        complex_matrix[2, 2] Ac;
        complex_matrix[2, 2] Cc;
        matrix[2, 2] Ar;
        matrix[2, 2] Cr;
      }
      transformed parameters {
        complex_matrix[2, 2] Xcc = solve_lyapunov(Ac, Cc);
        complex_matrix[2, 2] Xcr = solve_lyapunov(Ac, Cr);
        complex_matrix[2, 2] Xrc = solve_lyapunov(Ar, Cc);
        complex_matrix[2, 2] res_cc = Ac * Xcc + Xcc * conj(Ac') - Cc;
        complex_matrix[2, 2] res_cr = Ac * Xcr + Xcr * conj(Ac') - Cr;
        complex_matrix[2, 2] res_rc = Ar * Xrc + Xrc * Ar' - Cc;
        complex_matrix[0, 0] e00 = solve_lyapunov(
            rep_matrix(to_complex(0, 0), 0, 0),
            rep_matrix(to_complex(0, 0), 0, 0));
      }
      model {
        target += get_real(Xcc[1, 1]) + 0.5 * get_imag(Xcc[1, 2])
                - 0.3 * get_real(Xcc[2, 1]) + 0.8 * get_imag(Xcc[2, 2])
                + 0.4 * get_real(Xcr[1, 2]) - 0.6 * get_imag(Xcr[2, 1])
                - 0.2 * get_real(Xrc[1, 1]) + 0.7 * get_imag(Xrc[2, 2]);
      }
    )";
    CompiledModel cm = compile_stan_model("cx_solve_lyapunov_e2e", code);
    const std::vector<double> q = {
        2.0, 0.3,  0.4,  -0.2, -0.3, 0.5, 2.6, -0.4,  // Ac (8)
        0.5, -0.4, 0.7,  0.2,  -0.3, 0.6, 1.0, -0.5,  // Cc (8)
        1.8, -0.3, 0.2,  2.3,                         // Ar (4)
        0.6, -0.2, -0.1, 0.9,                         // Cr (4)
    };
    EvalResult res = check_fd("cx_solve_lyapunov_e2e", cm, q, 1e-6, 1e-6);
    const std::size_t off_res = q.size() + 8 + 8 + 8;
    for (std::size_t i = 0; i < 24; ++i)
      expect_near("cx_solve_lyapunov_e2e residual[" + std::to_string(i) + "]",
                  res.write_array[off_res + i], 0.0, 1e-12);
    auto expect_compile_throws = [](const std::string& label,
                                    const std::string& code,
                                    const std::string& want_substr) {
      bool threw = false;
      std::string msg;
      try {
        (void)compile_stan_model(label, code);
      } catch (const std::exception& e) {
        threw = true;
        msg = e.what();
      }
      expect_true(label + ": compile throws", threw);
      if (threw)
        expect_true(label + ": message contains '" + want_substr + "', got '" +
                        msg + "'",
                    msg.find(want_substr) != std::string::npos);
    };
    expect_compile_throws("cx_solve_lyapunov_dim_mismatch",
                          R"(
          parameters { real a; }
          model {
            complex_matrix[2, 2] A = [[to_complex(2.0, 0.1), to_complex(0.0, 0.0)],
                                      [to_complex(0.0, 0.0), to_complex(3.0, -0.2)]];
            complex_matrix[2, 1] C = [[to_complex(1.0, 0.0)],
                                      [to_complex(0.0, 1.0)]];
            complex_matrix[2, 2] X = solve_lyapunov(A, C);
            target += a + get_real(X[1, 1]);
          }
        )",
                          "incompatible matrix dimensions");
    expect_compile_throws("cx_solve_lyapunov_non_square",
                          R"(
          parameters { real a; }
          model {
            complex_matrix[2, 3] A = rep_matrix(to_complex(1.0, 0.2), 2, 3);
            complex_matrix[2, 2] C = rep_matrix(to_complex(1.0, 0.0), 2, 2);
            complex_matrix[2, 2] X = solve_lyapunov(A, C);
            target += a + get_real(X[1, 1]);
          }
        )",
                          "incompatible matrix dimensions");
    expect_eval_throws("cx_solve_lyapunov_singular",
                       R"(
          parameters { real a; }
          model {
            complex_matrix[2, 2] A = [[to_complex(0.0, 1.0), to_complex(0.0, 0.0)],
                                      [to_complex(0.0, 0.0), to_complex(2.0, 0.0)]];
            complex_matrix[2, 2] C = [[to_complex(1.0, 0.0), to_complex(0.0, 0.0)],
                                      [to_complex(0.0, 0.0), to_complex(1.0, 0.0)]];
            complex_matrix[2, 2] X = solve_lyapunov(A, C);
            target += a + get_real(X[1, 1]);
          }
        )",
                       "{}", {0.0}, "singular");
  }
  // Regression: polar(r < 0, theta) throws domain_error, and short-circuit
  // &&/|| normalize truthy non-1 RHS values when desugaring emits statements.
  {
    expect_eval_throws("cx_polar_negative_r",
                       R"(
          parameters { real r; }
          model {
            complex z = polar(r, 0.5);
            target += get_real(z);
          }
        )",
                       "{}", {-1.0}, "non-negative");
    const std::string sc_code = R"(
      parameters { real a; }
      model { target += -0.5 * a * a; }
      generated quantities {
        complex z = to_complex(2.0, 0.0);
        int a_and = 1 && (get_real(z) > 0 ? 5 : 0);
        int a_or = 0 || (get_real(z) > 0 ? 7 : 0);
      }
    )";
    CompiledModel cm =
        compile_stan_model("cx_short_circuit_norm", sc_code, "{}");
    EvalResult res = eval_both_engines("cx_short_circuit_norm", cm, {0.5});
    auto get_wa = [&](const std::string& name) -> double {
      for (size_t i = 0; i < res.wa_names.size(); ++i)
        if (res.wa_names[i] == name) return res.write_array[i];
      return -999.0;
    };
    expect_true("cx_short_circuit_norm and==1", get_wa("a_and") == 1.0);
    expect_true("cx_short_circuit_norm or==1", get_wa("a_or") == 1.0);
  }
}

void test_named_complex_operators_and_high_rank_to_complex() {
  // Verify the 9 StanLib named complex operator aliases (plus, minus, add,
  // subtract, multiply, divide, elt_multiply, elt_divide, transpose) match
  // operator semantics and rank-4 to_complex scalar broadcast lowers cleanly.
  const std::string src = R"(
    parameters {
      real a;
      real b;
      real c;
      real d;
    }
    model {
      complex z1 = to_complex(a, b);
      complex z2 = to_complex(c, d);
      complex s = add(plus(z1), subtract(minus(z2), divide(z1, z2)));
      complex_row_vector[2] rv = [z1, z2];
      complex_vector[2] cv = transpose(rv);
      complex ip = multiply(rv, cv);
      complex_matrix[2, 2] M = [[z1, z2], [z2, z1]];
      complex_matrix[2, 2] Mt = transpose(M);
      complex_matrix[2, 2] P = elt_divide(elt_multiply(M, Mt), M);
      array[2, 1, 1, 1] real arr4 = {{{{c}}}, {{{d}}}};
      array[2, 1, 1, 1] complex bc = to_complex(a, arr4);
      target += get_real(s) + 0.5 * get_imag(s)
              + get_real(ip) + 0.25 * get_imag(ip)
              + get_real(P[1, 2]) + get_imag(P[2, 1])
              + get_real(bc[1, 1, 1, 1]) + get_imag(bc[2, 1, 1, 1]);
    }
  )";
  const CompiledModel cm = compile_stan_model("named_cx_ops_rank4", src);
  const std::vector<double> q = {1.2, -0.7, 0.9, 0.4};
  const EvalResult r = eval_both_engines("named_cx_ops_rank4", cm, q);
  expect_true("named_cx_ops_rank4 finite lp", std::isfinite(r.lp));
  check_finite_diff_grad("named_cx_ops_rank4", cm, q, r.grad);
}

void test_nested_indexed_decomp_target_and_int_prod() {
  // Complex decomposition MultiAssign into arbitrarily nested indexed targets
  // (e.g. a[i][j]), plus prod(array[] int) -> real parity and clean complex
  // variable names in assignment size diagnostics.
  const std::string src = R"(
    data {
      array[3] int di;
      int n;
    }
    transformed data {
      real p_static = prod(di);
      real p_ranged = prod(di[1:n]);
    }
    parameters {
      real x;
    }
    model {
      array[2, 2] complex_matrix[2, 2] U;
      array[2, 2] complex_matrix[2, 2] T;
      complex_matrix[2, 2] A = [[to_complex(x, 0.5), to_complex(0.2, -0.1)],
                                [to_complex(-0.3, 0.4), to_complex(1.5, -0.2)]];
      (U[1][2], T[2][1]) = complex_schur_decompose(A);
      complex_matrix[2, 2] R = U[1][2] * T[2][1] * conj(U[1][2]');
      target += -0.5 * x * x + p_static + p_ranged
              + get_real(R[1, 1]) + get_imag(R[1, 2])
              + get_real(R[2, 1]) + get_imag(R[2, 2]);
    }
  )";
  const CompiledModel cm = compile_stan_model("nested_idx_decomp_int_prod", src,
                                              R"({"di": [2, -3, 5], "n": 2})");
  const EvalResult r =
      eval_both_engines("nested_idx_decomp_int_prod", cm, {0.7});
  // Expected: -0.5 * 0.49 + (-30) + (-6) + (0.7 + (-0.1) + (-0.3) + (-0.2))
  const double want_lp =
      -0.5 * 0.7 * 0.7 + (-30.0) + (-6.0) + (0.7 + (-0.1) + (-0.3) + (-0.2));
  expect_true("nested_idx_decomp_int_prod lp",
              std::abs(r.lp - want_lp) < 1e-10);
  check_finite_diff_grad("nested_idx_decomp_int_prod", cm, {0.7}, r.grad);

  // Assignment size mismatch on complex array strips internal ".real" suffix.
  const std::string bad_assign = R"(
    transformed data {
      array[2] complex td_complex_array;
      td_complex_array = {to_complex(1, 0), to_complex(2, 0), to_complex(3, 0)};
    }
    parameters { real y; }
    model { y ~ std_normal(); }
  )";
  bool caught = false;
  std::string msg;
  try {
    (void)compile_stan_model("cx_assign_name", bad_assign, "{}");
  } catch (const std::exception& err) {
    caught = true;
    msg = err.what();
  }
  expect_true("cx_assign_name throws", caught);
  expect_true("cx_assign_name strips .real suffix (" + msg + ")",
              msg.find("td_complex_array (2)") != std::string::npos &&
                  msg.find(".real") == std::string::npos);
}

void test_tls_fft_concurrent_prime_composite() {
  // Concurrent multi-thread exercise of the thread_local Eigen::FFT cache
  // alternating prime (7, 5x7) and composite (8, 4x6) 1D/2D transforms
  // (exercises OP_COMPLEX_FFT fwd + bwd under TSan).
  const std::string prime_src = R"(
    parameters {
      complex_vector[7] x;
      complex_matrix[5, 7] M;
    }
    model {
      complex_vector[7] rx = inv_fft(fft(x));
      complex_matrix[5, 7] rM = inv_fft2(fft2(M));
      target += -0.5 * (dot_self(get_real(rx)) + dot_self(get_imag(rx)))
              - 0.25 * (sum(square(get_real(rM))) + sum(square(get_imag(rM))));
    }
  )";
  const std::string comp_src = R"(
    parameters {
      complex_vector[8] x;
      complex_matrix[4, 6] M;
    }
    model {
      complex_vector[8] rx = inv_fft(fft(x));
      complex_matrix[4, 6] rM = inv_fft2(fft2(M));
      target += -0.5 * (dot_self(get_real(rx)) + dot_self(get_imag(rx)))
              - 0.25 * (sum(square(get_real(rM))) + sum(square(get_imag(rM))));
    }
  )";
  const CompiledModel cm_p = compile_stan_model("tls_fft_prime", prime_src);
  const CompiledModel cm_c = compile_stan_model("tls_fft_comp", comp_src);
  const size_t np = 2 * (7 + 5 * 7);
  const size_t nc = 2 * (8 + 4 * 6);

  std::atomic<int> bad{0};
  std::vector<std::thread> threads;
  threads.reserve(8);
  for (int tid = 0; tid < 8; ++tid) {
    threads.emplace_back([&, tid]() {
      ir::StanLirRunner rp(cm_p.program.program, /*allow_native=*/false);
      ir::StanLirRunner rc(cm_c.program.program, /*allow_native=*/false);
      std::vector<double> qp(np), gp(np), qc(nc), gc(nc);
      for (int iter = 0; iter < 12; ++iter) {
        const double off = 0.05 * (tid + 1) + 0.02 * iter;
        double want_lp_p = 0.0;
        for (size_t i = 0; i < np; ++i) {
          qp[i] = std::sin(0.31 * (double)(i + 1) + off);
          const double w = (i < 14) ? 0.5 : 0.25;
          want_lp_p -= w * qp[i] * qp[i];
        }
        const double lp_p = rp.gradient(nullptr, qp.data(), nullptr, gp.data());
        if (!(std::fabs(lp_p - want_lp_p) <=
              1e-10 * (1.0 + std::fabs(want_lp_p))))
          bad.fetch_add(1);
        for (size_t i = 0; i < np; ++i) {
          const double w = (i < 14) ? 1.0 : 0.5;
          if (!(std::fabs(gp[i] - (-w * qp[i])) <= 1e-9)) bad.fetch_add(1);
        }

        double want_lp_c = 0.0;
        for (size_t i = 0; i < nc; ++i) {
          qc[i] = std::cos(0.27 * (double)(i + 1) - off);
          const double w = (i < 16) ? 0.5 : 0.25;
          want_lp_c -= w * qc[i] * qc[i];
        }
        const double lp_c = rc.gradient(nullptr, qc.data(), nullptr, gc.data());
        if (!(std::fabs(lp_c - want_lp_c) <=
              1e-10 * (1.0 + std::fabs(want_lp_c))))
          bad.fetch_add(1);
        for (size_t i = 0; i < nc; ++i) {
          const double w = (i < 16) ? 1.0 : 0.5;
          if (!(std::fabs(gc[i] - (-w * qc[i])) <= 1e-9)) bad.fetch_add(1);
        }
      }
    });
  }
  for (auto& th : threads) th.join();
  expect_true("tls_fft_concurrent_prime_composite zero failures",
              bad.load() == 0);
}

}  // namespace

int main() {
  stanli::ensure_kernels_registered();
  test_scalar_arithmetic_and_io();
  test_elementary_math_all_quadrants();
  test_containers_linalg_and_io();
  test_udfs_and_control_flow();
  test_nested_arrays_and_broadcast();
  test_self_aliasing_and_shadowing();
  test_tuple_complex_io_and_matrix_layout();
  test_p1_edge_cases();
  test_extreme_values_no_overflow();
  test_signed_zero_branch_cuts();
  test_zero_base_pow_gradient();
  test_deep_nesting_and_complex_print();
  test_c99_kahan_probes();
  test_empty_containers_and_div_validation();
  test_fail_closed_refusals();
  test_user_udf_solve_lyapunov();
  test_p1a_hermitian_add_diag_symmetrize_and_print();
  test_to_vector_and_row_vector_array();
  test_p1b_complex_linalg_dispatch();
  test_named_complex_operators_and_high_rank_to_complex();
  test_nested_indexed_decomp_target_and_int_prod();
  test_tls_fft_concurrent_prime_composite();
  return finish("test_complex");
}
