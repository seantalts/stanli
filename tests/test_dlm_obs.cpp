// Differential and edge-case tests for runtime/stdlib/matrix/gaussian_dlm_obs
// compiled end-to-end through embedded stanc3 and StanLIR against Stan Math's
// var-path gaussian_dlm_obs_lpdf oracle.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_runner.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace stanli;

namespace {

using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using Var = stan::math::var;
using MatV = Eigen::Matrix<Var, Eigen::Dynamic, Eigen::Dynamic>;
using VecV = Eigen::Matrix<Var, Eigen::Dynamic, 1>;

std::string stanc(const std::string& name, const std::string& src) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name.c_str(), r.error.c_str());
    throw std::runtime_error(name + " did not compile");
  }
  return *r.mir;
}

void check_close(const std::string& tag, double got, double want,
                 double tol = 1e-10) {
  if (got == want || (std::isnan(got) && std::isnan(want))) return;
  if (std::isfinite(got) && std::isfinite(want)) {
    const double diff = std::abs(got - want);
    const double scale = std::max(1.0, std::abs(want));
    if (diff <= tol * scale) return;
  }
  report_mismatch(tag, got, want, "exceeds tolerance");
}

Mat make_spd(std::mt19937_64& rng, int k, double jitter = 0.35) {
  std::normal_distribution<double> nd(0.0, 0.6);
  Mat A(k, k);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < k; ++i) A(i, j) = nd(rng);
  Mat M = A * A.transpose();
  M.diagonal().array() += jitter;
  return 0.5 * (M + M.transpose());
}

struct DlmInputs {
  int r = 0;
  int T = 0;
  int n = 0;
  bool v_matrix = true;
  Mat y;
  Mat F;
  Mat G;
  Mat V_mat;
  Vec V_vec;
  Mat W;
  Vec m0;
  Mat C0;

  std::vector<double> flatten_params() const {
    std::vector<double> out;
    auto push = [&](const double* p, Eigen::Index count) {
      out.insert(out.end(), p, p + count);
    };
    push(y.data(), y.size());
    push(F.data(), F.size());
    push(G.data(), G.size());
    if (v_matrix)
      push(V_mat.data(), V_mat.size());
    else
      push(V_vec.data(), V_vec.size());
    push(W.data(), W.size());
    push(m0.data(), m0.size());
    push(C0.data(), C0.size());
    return out;
  }
};

DlmInputs make_random(int r, int T, int n, bool v_matrix, uint64_t seed,
                      bool zero_w = false, bool zero_c0 = false) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 0.8);
  std::uniform_real_distribution<double> ud(0.2, 1.5);
  DlmInputs d;
  d.r = r;
  d.T = T;
  d.n = n;
  d.v_matrix = v_matrix;
  d.y = Mat(r, T);
  for (int j = 0; j < T; ++j)
    for (int i = 0; i < r; ++i) d.y(i, j) = nd(rng);
  d.F = Mat(n, r);
  for (int j = 0; j < r; ++j)
    for (int i = 0; i < n; ++i) d.F(i, j) = nd(rng);
  d.G = Mat(n, n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) d.G(i, j) = 0.4 * nd(rng);
  if (v_matrix)
    d.V_mat = make_spd(rng, r, 0.4);
  else {
    d.V_vec = Vec(r);
    for (int i = 0; i < r; ++i) d.V_vec(i) = ud(rng);
  }
  d.W = zero_w ? Mat::Zero(n, n) : make_spd(rng, n, 0.3);
  d.m0 = Vec(n);
  for (int i = 0; i < n; ++i) d.m0(i) = nd(rng);
  d.C0 = zero_c0 ? Mat::Zero(n, n) : make_spd(rng, n, 0.5);
  return d;
}

std::string dlm_model_src(int r, int T, int n, bool v_matrix, bool propto) {
  std::ostringstream os;
  os << "parameters {\n"
     << "  matrix[" << r << ", " << T << "] y;\n"
     << "  matrix[" << n << ", " << r << "] F;\n"
     << "  matrix[" << n << ", " << n << "] G;\n";
  if (v_matrix)
    os << "  matrix[" << r << ", " << r << "] V;\n";
  else
    os << "  vector[" << r << "] V;\n";
  os << "  matrix[" << n << ", " << n << "] W;\n"
     << "  vector[" << n << "] m0;\n"
     << "  matrix[" << n << ", " << n << "] C0;\n"
     << "}\nmodel {\n";
  if (propto)
    os << "  target += gaussian_dlm_obs_lupdf(y | F, G, V, W, m0, C0);\n";
  else
    os << "  target += gaussian_dlm_obs_lpdf(y | F, G, V, W, m0, C0);\n";
  os << "}\n";
  return os.str();
}

struct OracleResult {
  double lp = 0.0;
  std::vector<double> grad;
};

OracleResult run_oracle(const DlmInputs& d, bool propto) {
  stan::math::nested_rev_autodiff nested;
  MatV y(d.r, d.T), F(d.n, d.r), G(d.n, d.n), W(d.n, d.n), C0(d.n, d.n);
  VecV m0(d.n);
  for (Eigen::Index i = 0; i < y.size(); ++i) y.data()[i] = d.y.data()[i];
  for (Eigen::Index i = 0; i < F.size(); ++i) F.data()[i] = d.F.data()[i];
  for (Eigen::Index i = 0; i < G.size(); ++i) G.data()[i] = d.G.data()[i];
  for (Eigen::Index i = 0; i < W.size(); ++i) W.data()[i] = d.W.data()[i];
  for (Eigen::Index i = 0; i < m0.size(); ++i) m0.data()[i] = d.m0.data()[i];
  for (Eigen::Index i = 0; i < C0.size(); ++i) C0.data()[i] = d.C0.data()[i];
  Var lp;
  MatV Vm;
  VecV Vv;
  if (d.v_matrix) {
    Vm.resize(d.r, d.r);
    for (Eigen::Index i = 0; i < Vm.size(); ++i)
      Vm.data()[i] = d.V_mat.data()[i];
    lp = propto
             ? stan::math::gaussian_dlm_obs_lpdf<true>(y, F, G, Vm, W, m0, C0)
             : stan::math::gaussian_dlm_obs_lpdf<false>(y, F, G, Vm, W, m0, C0);
  } else {
    Vv.resize(d.r);
    for (Eigen::Index i = 0; i < Vv.size(); ++i)
      Vv.data()[i] = d.V_vec.data()[i];
    lp = propto
             ? stan::math::gaussian_dlm_obs_lpdf<true>(y, F, G, Vv, W, m0, C0)
             : stan::math::gaussian_dlm_obs_lpdf<false>(y, F, G, Vv, W, m0, C0);
  }
  stan::math::grad(lp.vi_);
  OracleResult out;
  out.lp = lp.val();
  auto push = [&](const auto& m) {
    for (Eigen::Index i = 0; i < m.size(); ++i)
      out.grad.push_back(m.data()[i].adj());
  };
  push(y);
  push(F);
  push(G);
  if (d.v_matrix)
    push(Vm);
  else
    push(Vv);
  push(W);
  push(m0);
  push(C0);
  return out;
}

void check_case(const std::string& tag, const DlmInputs& d, bool propto,
                double tol = 1e-10) {
  const std::string src = dlm_model_src(d.r, d.T, d.n, d.v_matrix, propto);
  CompiledModel cm = compile_model(stanc(tag, src), DataMap{}, 1);
  Executor ex(std::move(cm.program));
  const std::vector<double> theta = d.flatten_params();
  expect_eq(tag + ": n_params", ex.n_params(), (int64_t)theta.size());
  std::copy(theta.begin(), theta.end(), ex.params_data());
  std::vector<double> grad(theta.size(), 0.0);
  const double lp = ex.gradient(grad.data());
  const double vo = ex.forward_value_only();
  check_close(tag + ": vo==lp", vo, lp, 0.0);

  const OracleResult ref = run_oracle(d, propto);
  check_close(tag + ": lp", lp, ref.lp, tol);
  const int y_sz = d.r * d.T;
  const int f_sz = d.n * d.r;
  const int g_sz = d.n * d.n;
  const int v_off = y_sz + f_sz + g_sz;
  const int v_sz = d.v_matrix ? d.r * d.r : d.r;
  const int w_off = v_off + v_sz;
  const int m0_off = w_off + g_sz;
  const int c0_off = m0_off + d.n;
  auto check_range = [&](int lo, int hi) {
    for (int i = lo; i < hi; ++i)
      check_close(tag + ": grad[" + std::to_string(i) + "]", grad[i],
                  ref.grad[i], tol);
  };
  auto check_sym_block = [&](int base, int k, const char* name) {
    for (int col = 0; col < k; ++col) {
      for (int row = col; row < k; ++row) {
        const size_t rc = static_cast<size_t>(base + col * k + row);
        if (row == col) {
          check_close(tag + " " + name + "_diag[" + std::to_string(row) + "]",
                      grad[rc], ref.grad[rc], tol);
        } else {
          const size_t cr = static_cast<size_t>(base + row * k + col);
          check_close(tag + " " + name + "_sym(" + std::to_string(row) + "," +
                          std::to_string(col) + ")",
                      grad[rc] + grad[cr], ref.grad[rc] + ref.grad[cr], tol);
        }
      }
    }
  };
  // V, W, and C0 are symmetric covariance matrices; Stan Math's
  // inverse_spd/quad_form_sym/LDLT splits off-diagonal adjoints asymmetrically
  // on unconstrained Matrix<var> while preserving adj(i, j) + adj(j, i).
  check_range(0, v_off);
  if (d.v_matrix)
    check_sym_block(v_off, d.r, "V");
  else
    check_range(v_off, w_off);
  check_sym_block(w_off, d.n, "W");
  check_range(m0_off, c0_off);
  check_sym_block(c0_off, d.n, "C0");
}

void test_differential_grid() {
  struct Shape {
    int r, T, n;
    bool v_mat;
    bool zero_w;
    bool zero_c0;
  };
  const Shape shapes[] = {
      {1, 1, 1, true, false, false},   {1, 12, 1, true, false, false},
      {1, 10, 1, true, true, false},   {1, 8, 2, true, false, false},
      {2, 10, 2, true, false, false},  {3, 12, 3, true, false, false},
      {3, 10, 2, true, false, true},   {4, 6, 3, true, false, false},
      {1, 1, 1, false, false, false},  {1, 10, 1, false, false, false},
      {3, 12, 1, false, false, false}, {3, 10, 1, false, true, false},
      {2, 8, 2, false, false, false},  {3, 10, 3, false, false, false},
      {4, 6, 3, false, false, true},
  };
  uint64_t seed = 1001;
  for (const Shape& s : shapes) {
    for (bool propto : {false, true}) {
      const DlmInputs d =
          make_random(s.r, s.T, s.n, s.v_mat, seed++, s.zero_w, s.zero_c0);
      const std::string tag = "r" + std::to_string(s.r) + "_T" +
                              std::to_string(s.T) + "_n" + std::to_string(s.n) +
                              (s.v_mat ? "_mat" : "_vec") +
                              (propto ? "_p" : "_f") + (s.zero_w ? "_zw" : "") +
                              (s.zero_c0 ? "_zc" : "");
      check_case(tag, d, propto);
    }
  }
}

void test_empty_and_errors() {
  // Empty y (T == 0) returns 0 after validating system matrices.
  {
    const std::string src = R"(
      data { matrix[2, 0] y; matrix[2, 2] F; matrix[2, 2] G;
             matrix[2, 2] V; matrix[2, 2] W; vector[2] m0; matrix[2, 2] C0; }
      parameters { real a; }
      model { target += a + gaussian_dlm_obs_lpdf(y | F, G, V, W, m0, C0); }
    )";
    const std::string data =
        R"({"y":[[],[]],"F":[[1,0],[0,1]],"G":[[1,0],[0,1]],"V":[[1,0],[0,1]],"W":[[1,0],[0,1]],"m0":[0,0],"C0":[[1,0],[0,1]]})";
    CompiledModel cm =
        compile_model(stanc("empty_T", src), DataMap::from_json(data), 1);
    Executor ex(std::move(cm.program));
    ex.params_data()[0] = 0.25;
    double g = 0.0;
    check_close("empty_T lp", ex.gradient(&g), 0.25, 0.0);
    check_close("empty_T grad", g, 1.0, 0.0);
  }

  // Domain errors: negative / non-PSD V, W, C0, asymmetric V, NaN y.
  auto expect_domain = [&](const std::string& tag, const DlmInputs& d) {
    const std::string src = dlm_model_src(d.r, d.T, d.n, d.v_matrix, false);
    CompiledModel cm = compile_model(stanc(tag, src), DataMap{}, 1);
    Executor ex(std::move(cm.program));
    const std::vector<double> theta = d.flatten_params();
    std::copy(theta.begin(), theta.end(), ex.params_data());
    bool threw = false;
    try {
      (void)ex.forward();
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true(tag + ": throws domain_error", threw);
  };

  {
    DlmInputs d = make_random(2, 4, 2, true, 2001);
    d.V_mat(0, 0) = -1.0;
    expect_domain("neg_mat_V", d);
  }
  {
    DlmInputs d = make_random(2, 4, 2, true, 2002);
    d.V_mat(0, 1) += 0.5;
    expect_domain("asym_mat_V", d);
  }
  {
    DlmInputs d = make_random(2, 4, 2, true, 2003);
    d.W(0, 0) = -1.0;
    expect_domain("neg_W", d);
  }
  {
    DlmInputs d = make_random(2, 4, 2, true, 2004);
    d.C0(0, 0) = -1.0;
    expect_domain("neg_C0", d);
  }
  {
    DlmInputs d = make_random(2, 4, 2, false, 2005);
    d.V_vec(1) = -0.1;
    expect_domain("neg_vec_V", d);
  }
  {
    DlmInputs d = make_random(2, 4, 2, true, 2006);
    d.y(0, 1) = std::numeric_limits<double>::quiet_NaN();
    expect_domain("nan_y", d);
  }
  {
    DlmInputs d = make_random(1, 3, 1, false, 2007, true, true);
    d.V_vec(0) = 0.0;
    expect_domain("zero_Q0_vec", d);
  }
  {
    DlmInputs d = make_random(1, 3, 1, true, 2008, true, true);
    d.V_mat(0, 0) = 0.0;
    expect_domain("zero_Q0_mat", d);
    // Exact Stan Math inverse_spd message for 1x1 Q == 0 (both n==1 and n>1).
    for (int n_dim : {1, 2}) {
      DlmInputs d0 = make_random(1, 3, n_dim, true, 2008 + n_dim, true, true);
      d0.V_mat(0, 0) = 0.0;
      const std::string tag = "zero_Q0_mat_msg_n" + std::to_string(n_dim);
      const std::string src =
          dlm_model_src(d0.r, d0.T, d0.n, d0.v_matrix, false);
      CompiledModel cm = compile_model(stanc(tag, src), DataMap{}, 1);
      Executor ex(std::move(cm.program));
      const std::vector<double> theta = d0.flatten_params();
      std::copy(theta.begin(), theta.end(), ex.params_data());
      std::string msg;
      try {
        (void)ex.forward();
      } catch (const std::domain_error& e) {
        msg = e.what();
      }
      const std::string want =
          "inverse_spd: matrix not positive definite[1] is 0, "
          "but must be positive!";
      expect_true(tag + ": exact inverse_spd message (" + msg + ")",
                  msg == want);
    }
  }
  // Permutation-invariant pivoted LDLT rejection on borderline matrices
  // (2x2, 3x3, and 4x4 general Cholesky paths).
  auto make_borderline = [&](int k, bool permute) {
    DlmInputs d;
    d.r = k;
    d.T = 1;
    d.n = k;
    d.v_matrix = true;
    d.y = Eigen::MatrixXd::Zero(k, 1);
    d.F = Eigen::MatrixXd::Zero(k, k);
    d.G = Eigen::MatrixXd::Zero(k, k);
    d.W = Eigen::MatrixXd::Zero(k, k);
    d.m0 = Eigen::VectorXd::Zero(k);
    d.C0 = Eigen::MatrixXd::Identity(k, k);
    d.V_mat = Eigen::MatrixXd::Identity(k, k);
    const int a = permute ? 1 : 0;
    const int b = permute ? 0 : 1;
    d.V_mat(a, a) = 1.5e-16;
    d.V_mat(b, b) = 1.0;
    d.V_mat(a, b) = 1e-8;
    d.V_mat(b, a) = 1e-8;
    return d;
  };
  for (int k : {2, 3, 4}) {
    expect_domain(
        "borderline_ldlt_" + std::to_string(k) + "x" + std::to_string(k),
        make_borderline(k, false));
    expect_domain(
        "borderline_ldlt_perm_" + std::to_string(k) + "x" + std::to_string(k),
        make_borderline(k, true));
  }
  // Scaled borderline absolute 1e-16 matrices where unpivoted pivots exceed
  // relative 1e-4 * max_diag but pivoted residual (9e-17) is <= 1e-16.
  for (int k : {3, 4}) {
    DlmInputs d;
    d.r = k;
    d.T = 1;
    d.n = k;
    d.v_matrix = true;
    d.y = Eigen::MatrixXd::Zero(k, 1);
    d.F = Eigen::MatrixXd::Zero(k, k);
    d.G = Eigen::MatrixXd::Zero(k, k);
    d.W = Eigen::MatrixXd::Zero(k, k);
    d.m0 = Eigen::VectorXd::Zero(k);
    d.C0 = Eigen::MatrixXd::Identity(k, k);
    d.V_mat = Eigen::MatrixXd::Identity(k, k) * 2e-16;
    d.V_mat(0, 0) = 1.5e-16;
    d.V_mat(1, 1) = 2.0e-16;
    d.V_mat(0, 1) = 1e-16 * std::sqrt(1.2);
    d.V_mat(1, 0) = d.V_mat(0, 1);
    expect_domain(
        "borderline_scaled_" + std::to_string(k) + "x" + std::to_string(k), d);
  }
}

void test_executor_reuse_and_threads() {
  const std::string src = dlm_model_src(3, 15, 3, true, true);
  CompiledModel cm = compile_model(stanc("reuse_3x3", src), DataMap{}, 1);
  Executor ex(std::move(cm.program));

  constexpr int kThreads = 4;
  std::vector<DlmInputs> cases;
  for (int t = 0; t < kThreads; ++t)
    cases.push_back(make_random(3, 15, 3, true, 3000 + t));

  std::vector<Executor> clones;
  for (int t = 0; t < kThreads; ++t) clones.emplace_back(ex);
  std::vector<double> vals(kThreads, 0.0);
  std::vector<std::vector<double>> grads(kThreads);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      const std::vector<double> theta = cases[t].flatten_params();
      grads[t].assign(theta.size(), 0.0);
      for (int rep = 0; rep < 10; ++rep) {
        std::copy(theta.begin(), theta.end(), clones[t].params_data());
        vals[t] = clones[t].gradient(grads[t].data());
      }
    });
  }
  for (auto& th : threads) th.join();

  for (int t = 0; t < kThreads; ++t) {
    const OracleResult ref = run_oracle(cases[t], true);
    const std::string tag = "thread_" + std::to_string(t);
    check_close(tag + ": lp", vals[t], ref.lp, 1e-10);
    const int v_off = 3 * 15 + 9 + 9;
    const int w_off = v_off + 9;
    const int m0_off = w_off + 9;
    const int c0_off = m0_off + 3;
    auto check_range = [&](int lo, int hi) {
      for (int i = lo; i < hi; ++i)
        check_close(tag + ": g[" + std::to_string(i) + "]", grads[t][i],
                    ref.grad[i], 1e-10);
    };
    auto check_sym_block = [&](int base, int k, const char* name) {
      for (int col = 0; col < k; ++col) {
        for (int row = col; row < k; ++row) {
          const size_t rc = static_cast<size_t>(base + col * k + row);
          if (row == col)
            check_close(tag + " " + name + "_diag[" + std::to_string(row) + "]",
                        grads[t][rc], ref.grad[rc], 1e-10);
          else {
            const size_t cr = static_cast<size_t>(base + row * k + col);
            check_close(tag + " " + name + "_sym(" + std::to_string(row) + "," +
                            std::to_string(col) + ")",
                        grads[t][rc] + grads[t][cr],
                        ref.grad[rc] + ref.grad[cr], 1e-10);
          }
        }
      }
    };
    check_range(0, v_off);
    check_sym_block(v_off, 3, "V");
    check_sym_block(w_off, 3, "W");
    check_range(m0_off, c0_off);
    check_sym_block(c0_off, 3, "C0");
  }
}

void test_joseph_vector_v_scalar_and_small_n() {
  // With W = 1e16 * I, V = [1, 1], F = [1, 1], G = I, C0 = 0, m0 = 0, y = 0:
  // After the first observation at each t, the true posterior variance is
  // C = W*V0 / (W+V0) = 1 - 1/(W+1) ~= 1. A subtractive update C -= p * A
  // rounds to 0, shifting Q2 from 2 to 1 (+0.5*log(2) in lp per step, i.e.
  // +0.34657359 at t=2 for n=1 and at t=1 for n=2,3).
  for (int n : {1, 2, 3}) {
    const int r = 2;
    const int T = 2;
    const double Wval = 1e16;
    const std::string tag = "joseph_vec_v_n" + std::to_string(n);
    const std::string src =
        dlm_model_src(r, T, n, /*v_matrix=*/false, /*propto=*/true);
    CompiledModel cm = compile_model(stanc(tag, src), DataMap{}, 1);
    Executor ex(std::move(cm.program));

    std::vector<double> theta;
    // y (r x T)
    theta.insert(theta.end(), r * T, 0.0);
    // F (n x r): F[0, j] = 1 for j = 0..r-1, other state rows 0.
    for (int col = 0; col < r; ++col) {
      for (int row = 0; row < n; ++row) theta.push_back(row == 0 ? 1.0 : 0.0);
    }
    // G (n x n) = I
    for (int col = 0; col < n; ++col)
      for (int row = 0; row < n; ++row) theta.push_back(row == col ? 1.0 : 0.0);
    // V (r) = 1
    theta.insert(theta.end(), r, 1.0);
    // W (n x n) = Wval * I
    for (int col = 0; col < n; ++col)
      for (int row = 0; row < n; ++row)
        theta.push_back(row == col ? Wval : 0.0);
    // m0 (n) = 0
    theta.insert(theta.end(), n, 0.0);
    // C0 (n x n) = 0
    theta.insert(theta.end(), n * n, 0.0);

    expect_eq(tag + ": n_params", ex.n_params(), (int64_t)theta.size());
    std::copy(theta.begin(), theta.end(), ex.params_data());
    std::vector<double> grad(theta.size(), 0.0);
    const double lp = ex.gradient(grad.data());
    const double vo = ex.forward_value_only();
    check_close(tag + ": vo==lp", vo, lp, 0.0);
    // Both t=1 and t=2 observe Q1 = Wval + 1, Q2 = 2 (since C = 1 after j=1).
    const double expected_lp = -(std::log(Wval + 1.0) + std::log(2.0));
    check_close(tag + ": lp", lp, expected_lp, 1e-12);
    // d(lp)/dV0 ~= -0.5, d(lp)/dV1 = -0.5 (sum over T=2 steps).
    const size_t v_off = static_cast<size_t>(r * T + n * r + n * n);
    check_close(tag + ": dV0", grad[v_off], -0.5, 1e-12);
    check_close(tag + ": dV1", grad[v_off + 1], -0.5, 1e-12);
    for (size_t i = 0; i < grad.size(); ++i)
      expect_true(tag + ": finite grad[" + std::to_string(i) + "]",
                  std::isfinite(grad[i]));
  }
}

void test_joseph_matrix_v_small_n() {
  // With C0 = 1e16 * I, W = 0, V = I, F = I, G = I, m0 = 0, y = 0, T = 2:
  // After t=1, true posterior covariance is C = (1e16 / (1e16 + 1)) * I ~= I,
  // so at t=2 Q2 = 2 * I. A subtractive update cancels C to 0 (shifting Q2 to
  // I and lp by +0.5 * n * log(2)). Exercises the exact scalar identity (n=1)
  // and explicit Joseph paths (n=2, 3) with active F, G, V, W.
  for (int n : {1, 2, 3}) {
    const int T = 2;
    const double C0val = 1e16;
    const std::string tag = "joseph_mat_v_n" + std::to_string(n);
    const std::string src =
        dlm_model_src(n, T, n, /*v_matrix=*/true, /*propto=*/true);
    CompiledModel cm = compile_model(stanc(tag, src), DataMap{}, 1);
    Executor ex(std::move(cm.program));

    std::vector<double> theta;
    theta.insert(theta.end(), n * T, 0.0);  // y
    auto push_diag = [&](double d) {
      for (int col = 0; col < n; ++col)
        for (int row = 0; row < n; ++row) theta.push_back(row == col ? d : 0.0);
    };
    push_diag(1.0);                     // F = I
    push_diag(1.0);                     // G = I
    push_diag(1.0);                     // V = I
    push_diag(0.0);                     // W = 0
    theta.insert(theta.end(), n, 0.0);  // m0 = 0
    push_diag(C0val);                   // C0 = 1e16 * I

    expect_eq(tag + ": n_params", ex.n_params(), (int64_t)theta.size());
    std::copy(theta.begin(), theta.end(), ex.params_data());
    std::vector<double> grad(theta.size(), 0.0);
    const double lp = ex.gradient(grad.data());
    const double vo = ex.forward_value_only();
    check_close(tag + ": vo==lp", vo, lp, 0.0);
    const double expected_lp =
        -0.5 * static_cast<double>(n) * (std::log(C0val + 1.0) + std::log(2.0));
    check_close(tag + ": lp", lp, expected_lp, 1e-12);
    // At t=1: d(-0.5*log|Q1|)/dV_ii = -0.5/(C0+1) ~= 0; at t=2: C1 ~= V, so
    // Q2 = C1 + V ~= 2*V => d(-0.5*log|Q2|)/dV_ii = -0.5 * (1 + 1)/2 = -0.5.
    const size_t v_off = static_cast<size_t>(n * T + 2 * n * n);
    for (int i = 0; i < n; ++i)
      check_close(
          tag + ": dV(" + std::to_string(i) + "," + std::to_string(i) + ")",
          grad[v_off + static_cast<size_t>(i * n + i)], -0.5, 1e-12);
    for (size_t i = 0; i < grad.size(); ++i)
      expect_true(tag + ": finite grad[" + std::to_string(i) + "]",
                  std::isfinite(grad[i]));
  }
}

void test_joseph_scalar_extreme_range() {
  // Scalar n == 1, r == 1, T == 2 extreme variance ratios where unguarded
  // R * (V * Q_inv) underflows V * Q_inv to 0 (e.g. C0 = 1e300, V = 1e-100)
  // and shifts Q2 from 2*V to V (+0.5*log(2) in lp). Verifies both vector-V
  // and matrix-V fallback to exact explicit Joseph form without underflow.
  struct Case {
    const char* name;
    double c0;
    double v;
    bool test_matrix_v;
  };
  // Matrix-V mirrors Stan Math's log_determinant_spd threshold (Q <= 1e-16),
  // whereas vector-V accepts any Q > 0. Keeping c0 <= 1e307 ensures 1 / Q1
  // stays normal (> DBL_MIN) while V * Q_inv underflows into deep subnormals
  // (2e-323 at c0 = 1e307, v = 2e-16, losing ~50 bits on unguarded R*(V/Q)).
  const Case cases[] = {
      {"c0_1e300_v_1e-100", 1e300, 1e-100, false},
      {"c0_1e200_v_1e-200", 1e200, 1e-200, false},
      {"c0_1e307_v_2e-16", 1e307, 2e-16, true},
      {"c0_1e-300_v_1e300", 1e-300, 1e300, true},
  };
  for (bool v_matrix : {false, true}) {
    for (const Case& c : cases) {
      if (v_matrix && !c.test_matrix_v) continue;
      const std::string tag =
          std::string("extreme_") + (v_matrix ? "mat_" : "vec_") + c.name;
      const std::string src =
          dlm_model_src(/*r=*/1, /*T=*/2, /*n=*/1, v_matrix, /*propto=*/true);
      CompiledModel cm = compile_model(stanc(tag, src), DataMap{}, 1);
      Executor ex(std::move(cm.program));
      // Parameters: y(2), F(1), G(1), V(1), W(1), m0(1), C0(1).
      const std::vector<double> theta = {0.0, 0.0, 1.0, 1.0,
                                         c.v, 0.0, 0.0, c.c0};
      expect_eq(tag + ": n_params", ex.n_params(), (int64_t)theta.size());
      std::copy(theta.begin(), theta.end(), ex.params_data());
      std::vector<double> grad(theta.size(), 0.0);
      const double lp = ex.gradient(grad.data());
      const double vo = ex.forward_value_only();
      check_close(tag + ": vo==lp", vo, lp, 0.0);

      // Exact analytic filter for F=G=1, W=0, m0=0, y=[0,0]:
      // Q1 = C0 + V, C1 = C0 * V / (C0 + V) (evaluated without underflow),
      // Q2 = C1 + V, lp = -0.5 * (log(Q1) + log(Q2)).
      const double q1 = c.c0 + c.v;
      const double c1 =
          c.c0 >= c.v ? c.v / (1.0 + c.v / c.c0) : c.c0 / (1.0 + c.c0 / c.v);
      const double q2 = c1 + c.v;
      const double expected_lp = -0.5 * (std::log(q1) + std::log(q2));
      check_close(tag + ": lp", lp, expected_lp, 1e-12);

      // d(lp)/dV = -0.5/Q1 - 0.5 * ((C0/Q1)^2 + 1) / Q2.
      const double r_ratio = c.c0 / q1;
      const double expected_dv =
          -0.5 / q1 - 0.5 * (r_ratio * r_ratio + 1.0) / q2;
      const double dv = grad[4];
      const double dv_tol =
          1e-10 *
          std::max(std::abs(expected_dv), std::numeric_limits<double>::min());
      expect_true(tag + ": dV got=" + std::to_string(dv) +
                      " want=" + std::to_string(expected_dv),
                  std::isfinite(dv) && std::abs(dv - expected_dv) <= dv_tol);
      for (size_t i = 0; i < grad.size(); ++i)
        expect_true(tag + ": finite grad[" + std::to_string(i) + "]",
                    std::isfinite(grad[i]));
    }
  }
}

void test_dlm_tangent_and_hvp() {
  // Verify forward-mode tangent IR (JVP) and 2nd-order RoF HVP / RoFoF
  // through compile_laplace_ll_programs on all 6 small-dimension DLM paths
  // (matrix-V and vector-V for n = r = 1, 2, 3), ensuring no CustomVjp /
  // stop_grad detaches the Kalman gain A at 2nd order.
  // Note: for n >= 2, check_psd calls ldlt_d on W/C0/V (and r=3 mat-V calls
  // ldlt_d on Q inside its near-singular guard), which tangent IR does not
  // differentiate through; keeping those ldlt_d inputs inactive exercises
  // active F, G (and V on vector-V / n=1) through the Kalman gain & Joseph
  // update on n=1,2 (mat-V) and n=1,2,3 (vec-V), plus active m0/y on mat n=3
  // alongside a direct IR check that zero CustomVjp ops remain in mat n=3.
  // Check all 6 small-dimension DLM paths with all parameters active contain
  // zero CustomVjp ops (no stop_grad detachment of the Kalman gain A), and
  // verify 2nd-order directional derivatives wrt active F, G, V, W, C0 on
  // matrix-V n = 3 against Stan Math's oracle gradient FD.
  for (bool v_matrix : {true, false}) {
    for (int n : {1, 2, 3}) {
      const std::string tag = std::string("dlm_no_custom_vjp_") +
                              (v_matrix ? "mat_n" : "vec_n") +
                              std::to_string(n);
      const std::string src =
          dlm_model_src(/*r=*/n, /*T=*/3, /*n=*/n, v_matrix, false);
      CompiledModel cm = compile_model(stanc(tag, src), DataMap{}, 1);
      const ir::Module& m = *cm.program.program->module;
      int custom_vjp_ops = 0;
      for (size_t k = 0; k < m.num_ops(); ++k)
        if (m.op(ir::OpId{(uint32_t)k}).kind == ir::OpKind::CustomVjp)
          ++custom_vjp_ops;
      expect_eq(tag + ": zero CustomVjp ops", custom_vjp_ops, 0);
      if (v_matrix && n == 3) {
        Executor ex(std::move(cm.program));
        const DlmInputs d = make_random(3, 3, 3, /*v_matrix=*/true, 777);
        const std::vector<double> base_th = d.flatten_params();
        const double eps = 1e-6;
        // Perturb F, G, V (sym), W (sym), C0 (sym) simultaneously.
        DlmInputs dp = d, dm = d;
        auto bump = [&](DlmInputs& x, double s) {
          x.F(0, 1) += s * 0.4;
          x.G(1, 0) -= s * 0.3;
          x.V_mat(0, 0) += s * 0.5;
          x.V_mat(1, 2) += s * 0.2;
          x.V_mat(2, 1) += s * 0.2;
          x.W(2, 2) += s * 0.6;
          x.C0(0, 1) += s * 0.25;
          x.C0(1, 0) += s * 0.25;
        };
        bump(dp, eps);
        bump(dm, -eps);
        const std::vector<double> th_p = dp.flatten_params();
        const std::vector<double> th_m = dm.flatten_params();
        std::vector<double> gp(base_th.size(), 0.0), gm(base_th.size(), 0.0);
        std::copy(th_p.begin(), th_p.end(), ex.params_data());
        (void)ex.gradient(gp.data());
        std::copy(th_m.begin(), th_m.end(), ex.params_data());
        (void)ex.gradient(gm.data());
        const OracleResult ref_p = run_oracle(dp, false);
        const OracleResult ref_m = run_oracle(dm, false);
        const int v_off = 3 * 3 + 9 + 9;
        const int w_off = v_off + 9;
        const int m0_off = w_off + 9;
        const int c0_off = m0_off + 3;
        auto check_hv_range = [&](int lo, int hi) {
          for (int i = lo; i < hi; ++i) {
            const double hv = (gp[i] - gm[i]) / (2.0 * eps);
            const double ref_hv = (ref_p.grad[i] - ref_m.grad[i]) / (2.0 * eps);
            check_close("dlm_mat_n3_active_2nd[" + std::to_string(i) + "]", hv,
                        ref_hv, 1e-5);
          }
        };
        auto check_hv_sym = [&](int base, const char* name) {
          for (int col = 0; col < 3; ++col) {
            for (int row = col; row < 3; ++row) {
              const size_t rc = static_cast<size_t>(base + col * 3 + row);
              if (row == col) {
                const double hv = (gp[rc] - gm[rc]) / (2.0 * eps);
                const double ref_hv =
                    (ref_p.grad[rc] - ref_m.grad[rc]) / (2.0 * eps);
                check_close(std::string("dlm_mat_n3_active_2nd ") + name +
                                "_diag[" + std::to_string(row) + "]",
                            hv, ref_hv, 1e-5);
              } else {
                const size_t cr = static_cast<size_t>(base + row * 3 + col);
                const double hv =
                    ((gp[rc] + gp[cr]) - (gm[rc] + gm[cr])) / (2.0 * eps);
                const double ref_hv = ((ref_p.grad[rc] + ref_p.grad[cr]) -
                                       (ref_m.grad[rc] + ref_m.grad[cr])) /
                                      (2.0 * eps);
                check_close(std::string("dlm_mat_n3_active_2nd ") + name +
                                "_sym(" + std::to_string(row) + "," +
                                std::to_string(col) + ")",
                            hv, ref_hv, 1e-5);
              }
            }
          }
        };
        check_hv_range(0, v_off);
        check_hv_sym(v_off, "V");
        check_hv_sym(w_off, "W");
        check_hv_range(m0_off, c0_off);
        check_hv_sym(c0_off, "C0");
      }
    }
  }

  for (bool v_matrix : {true, false}) {
    for (int n : {1, 2, 3}) {
      const bool active_wc0 = (n == 1);
      const bool active_v = (!v_matrix || n == 1);
      const bool active_fg = !(v_matrix && n == 3);
      const std::string tag = std::string("dlm_hvp_") +
                              (v_matrix ? "mat_n" : "vec_n") +
                              std::to_string(n);
      std::ostringstream os;
      os << "functions {\n"
         << "  real dlm_ll(vector th) {\n"
         << "    int n = " << n << ";\n"
         << "    matrix[n, 3] y;\n"
         << "    matrix[n, n] F;\n"
         << "    matrix[n, n] G;\n"
         << "    matrix[n, n] W;\n"
         << "    matrix[n, n] C0;\n"
         << "    vector[n] m0 = rep_vector(0.15 + 0.2 * th[3], n);\n";
      if (v_matrix)
        os << "    matrix[n, n] V;\n";
      else
        os << "    vector[n] V;\n";
      os << "    for (t in 1:3)\n"
         << "      for (i in 1:n) y[i, t] = 0.2 * i - 0.15 * t + "
         << (active_fg ? "0.0" : "0.3 * th[4]") << ";\n"
         << "    for (j in 1:n) {\n"
         << "      for (i in 1:n) {\n"
         << "        real off = (i == j) ? 1.0 : 0.12;\n"
         << "        F[i, j] = " << (active_fg ? "th[4]" : "0.85")
         << " * ((i == j) ? 0.9 : 0.15 * (i - j));\n"
         << "        G[i, j] = " << (active_fg ? "th[5]" : "0.95")
         << " * ((i == j) ? 0.7 : 0.08 * (j - i));\n"
         << "        W[i, j] = " << (active_wc0 ? "exp(th[2])" : "0.75")
         << " * off;\n"
         << "        C0[i, j] = " << (active_wc0 ? "exp(th[3])" : "1.1")
         << " * ((i == j) ? 1.2 : 0.1);\n";
      if (v_matrix)
        os << "        V[i, j] = " << (active_v ? "exp(th[1])" : "1.2")
           << " * ((i == j) ? 0.8 : 0.07);\n";
      os << "      }\n";
      if (!v_matrix)
        os << "      V[j] = " << (active_v ? "exp(th[1])" : "1.2")
           << " * (0.7 + 0.1 * j);\n";
      os << "    }\n"
         << "    return gaussian_dlm_obs_lpdf(y | F, G, V, W, m0, C0);\n"
         << "  }\n"
         << "}\n"
         << "parameters { vector[5] th; }\n"
         << "model { target += dlm_ll(th); }\n";

      const mir::Program prog = decode_program(stanc(tag, os.str()));
      ir::FunMap funs;
      const mir::FunDef* ll = nullptr;
      for (const mir::FunDef& f : prog.fun_defs) {
        funs[f.name] = &f;
        if (f.name == "dlm_ll") ll = &f;
      }
      expect_true(tag + ": found dlm_ll", ll != nullptr);
      if (!ll) continue;

      const ir::LaplaceLlResult res = ir::compile_laplace_ll_programs(
          *ll, funs, /*n_theta=*/5, {}, {}, /*need_h2=*/true);
      expect_true(tag + ": compile_laplace_ll_programs ok: " + res.why, res.ok);
      if (!res.ok) continue;

      ir::StanLirRunner r_primal(res.primal, false);
      ir::StanLirRunner r_jvp(res.jvp, false);
      ir::StanLirRunner r_h2(res.h2, false);

      const double th[5] = {0.2, -0.3, 0.4, 0.85, 0.95};
      const double v1[5] = {0.7, -0.5, 0.9, -0.4, 0.6};
      const double v2[5] = {-0.3, 0.8, -0.6, 0.5, -0.7};

      auto eval_grad = [&](const double* q, double* g_out) {
        double val = 0.0;
        r_primal.callback_forward(q, &val);
        const double seed = 1.0;
        r_primal.callback_backward(&seed, g_out);
        return val;
      };

      double g0[5] = {};
      (void)eval_grad(th, g0);
      double dot_g_v1 = 0.0;
      for (int i = 0; i < 5; ++i) dot_g_v1 += g0[i] * v1[i];

      double in_jvp[10];
      for (int i = 0; i < 5; ++i) {
        in_jvp[i] = th[i];
        in_jvp[5 + i] = v1[i];
      }
      double jvp_val = 0.0;
      r_jvp.callback_forward(in_jvp, &jvp_val);
      check_close(tag + ": JVP == g.v1", jvp_val, dot_g_v1, 1e-11);

      // 2nd-order RoF HVP: backward of JVP gives H * v1 in grad[0..4].
      double g_jvp[10] = {};
      const double seed = 1.0;
      r_jvp.callback_backward(&seed, g_jvp);

      // Central FD of primal gradient along v1.
      const double eps = 1e-6;
      double qp[5], qm[5], gp[5] = {}, gm[5] = {};
      for (int i = 0; i < 5; ++i) {
        qp[i] = th[i] + eps * v1[i];
        qm[i] = th[i] - eps * v1[i];
      }
      (void)eval_grad(qp, gp);
      (void)eval_grad(qm, gm);
      for (int i = 0; i < 5; ++i) {
        const double fd_hv = (gp[i] - gm[i]) / (2.0 * eps);
        check_close(tag + ": RoF HVP[" + std::to_string(i) + "] vs FD",
                    g_jvp[i], fd_hv, 1e-6);
      }

      // 2nd-order RoFoF v1^T H v2 matches (H * v1) . v2.
      double in_h2[15];
      for (int i = 0; i < 5; ++i) {
        in_h2[i] = th[i];
        in_h2[5 + i] = v1[i];
        in_h2[10 + i] = v2[i];
      }
      double h2_val = 0.0;
      r_h2.callback_forward(in_h2, &h2_val);
      double ref_h2 = 0.0;
      for (int i = 0; i < 5; ++i) ref_h2 += g_jvp[i] * v2[i];
      check_close(tag + ": RoFoF v1^T H v2 == (H*v1).v2", h2_val, ref_h2,
                  1e-11);

      // 3rd-order RoFoF backward: gradient of v1^T H(th) v2 wrt th matches
      // central FD of RoF H(th)(v1, v2).
      double g_h2[15] = {};
      r_h2.callback_backward(&seed, g_h2);
      auto eval_h2_via_rof = [&](const double* q) {
        double in_r[10];
        for (int k = 0; k < 5; ++k) {
          in_r[k] = q[k];
          in_r[5 + k] = v1[k];
        }
        double out_r = 0.0;
        r_jvp.callback_forward(in_r, &out_r);
        double g_r[10] = {};
        r_jvp.callback_backward(&seed, g_r);
        double acc = 0.0;
        for (int k = 0; k < 5; ++k) acc += g_r[k] * v2[k];
        return acc;
      };
      for (int i = 0; i < 5; ++i) {
        double qpp[5], qmm[5];
        for (int k = 0; k < 5; ++k) {
          qpp[k] = th[k];
          qmm[k] = th[k];
        }
        qpp[i] += eps;
        qmm[i] -= eps;
        const double fd_g3 =
            (eval_h2_via_rof(qpp) - eval_h2_via_rof(qmm)) / (2.0 * eps);
        check_close(tag + ": RoFoF grad[" + std::to_string(i) + "] vs FD",
                    g_h2[i], fd_g3, 1e-5);
      }
    }
  }
}

}  // namespace

int main() {
  test_differential_grid();
  test_empty_and_errors();
  test_executor_reuse_and_threads();
  test_joseph_vector_v_scalar_and_small_n();
  test_joseph_matrix_v_small_n();
  test_joseph_scalar_extreme_range();
  test_dlm_tangent_and_hvp();
  return finish("test_dlm_obs");
}
