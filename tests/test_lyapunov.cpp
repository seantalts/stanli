// Tests for OP_SOLVE_LYAPUNOV: real Bartels-Stewart forward and
// implicit-function dual Bartels-Stewart reverse pass across InterpRunner and
// JitRunner (under STANLI_VERIFY_IR=1 and STANLI_POISON_SCRATCH=1).
#include "expect.hpp"

#include <stanli/builtin_registry.hpp>
#include <stanli/function_registry.hpp>
#include <stanli/function_shape.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>

#include <Eigen/Core>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

namespace {

using MatD = Eigen::MatrixXd;

bool same_bits(double a, double b) {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

double max_abs_diff(const std::vector<double>& a,
                    const std::vector<double>& b) {
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i)
    worst = std::max(worst, std::abs(a[i] - b[i]));
  return worst;
}

// Reference ctsem ksolve(A, Q) for symmetric Q: solves A X + X A^T + Q = 0
// via the d*(d+1)/2 Kronecker linear system (matching tests/ctsem/*.stan).
MatD ref_ksolve(const MatD& A, const MatD& Q) {
  const Eigen::Index d = A.rows();
  const Eigen::Index m = d * (d + 1) / 2;
  std::vector<std::pair<Eigen::Index, Eigen::Index>> idx;
  idx.reserve(static_cast<size_t>(m));
  for (Eigen::Index j = 0; j < d; ++j)
    for (Eigen::Index i = 0; i <= j; ++i) idx.emplace_back(i, j);
  MatD O = MatD::Zero(m, m);
  Eigen::VectorXd triQ(m);
  for (Eigen::Index z = 0; z < m; ++z) {
    const auto [i, j] = idx[static_cast<size_t>(z)];
    triQ(z) = Q(i, j);
    for (Eigen::Index y = 0; y < m; ++y) {
      const auto [ri, ci] = idx[static_cast<size_t>(y)];
      if (i == j) {
        if (ri == i) O(z, y) = 2.0 * A(ri, ci);
        if (ci == i) O(z, y) = 2.0 * A(ci, ri);
      } else if (y == z) {
        O(z, y) = A(ri, ri) + A(ci, ci);
      } else if (ci == ri) {
        if (ci == i) O(z, y) = A(j, ci);
        if (ci == j) O(z, y) = A(i, ci);
      } else if (ri == i || ri == j || ci == i || ci == j) {
        if (ri == i) O(z, y) = A(j, ci);
        if (ri == j) O(z, y) = A(i, ci);
        if (ci == i) O(z, y) = A(j, ri);
        if (ci == j) O(z, y) = A(i, ri);
      }
    }
  }
  const Eigen::VectorXd sol = (-O).partialPivLu().solve(triQ);
  MatD X = MatD::Zero(d, d);
  for (Eigen::Index z = 0; z < m; ++z) {
    const auto [i, j] = idx[static_cast<size_t>(z)];
    X(i, j) = sol(z);
    X(j, i) = sol(z);
  }
  return X;
}

struct LyapProg {
  std::shared_ptr<Module> m;
  AdResult ad;
  uint32_t plain_fn = kNone;
  int64_t n = 0;
  int64_t nn = 0;
  int64_t total_params = 0;
};

LyapProg build_lyap_prog(int64_t n, bool a_active, bool c_active) {
  LyapProg kp;
  kp.m = std::make_shared<Module>();
  kp.n = n;
  kp.nn = n * n;
  Builder b(*kp.m);
  kp.plain_fn = b.begin_function(FunctionRole::Callback);
  const Type t = kp.nn == 1 ? Type::scalar() : Type::vec((int32_t)kp.nn);
  const ValueId a_v = b.param(t, a_active, a_active);
  const ValueId c_v = b.param(t, c_active, c_active);
  kp.total_params = 2 * kp.nn;
  const ValueId y = b.new_value(t);

  KernelSite s;
  s.opcode = OP_SOLVE_LYAPUNOV;
  s.variant = kMatrixActiveForward;
  s.n_in = 2;
  s.out_len = kp.nn;
  s.in_len[0] = kp.nn;
  s.in_len[1] = kp.nn;
  s.idata = {static_cast<int>(n)};
  s.adjoint_mask =
      static_cast<uint8_t>((a_active ? 1u : 0u) | (c_active ? 2u : 0u));
  const Kernel* kern = find_kernel(OP_SOLVE_LYAPUNOV);
  if (!kern || !kern->forward || !kern->backward)
    throw std::runtime_error("missing OP_SOLVE_LYAPUNOV kernel");
  s.forward = kern->forward;
  s.backward = kern->backward;
  s.make_state = kern->make_state;
  s.scratch_len =
      kern->scratch_size ? kern->scratch_size(kernel_shape(s, false)) : 0;
  s.primal_reads = kern->primal_reads;
  const uint32_t sid = static_cast<uint32_t>(kp.m->sites.size());
  kp.m->sites.push_back(std::move(s));

  b.emit(OpKind::CallKernel, 0, {a_v, c_v}, {y}, sid);
  b.set_results({y});
  AdOptions opt;
  opt.multi_sweep = true;
  kp.ad = build_reverse_ad(*kp.m, kp.plain_fn, opt);
  return kp;
}

struct RunOut {
  std::vector<double> out;
  std::vector<double> grad;
};

RunOut run_prog(const LyapProg& kp, const std::vector<double>& params,
                const std::vector<double>& seed, bool use_jit,
                const std::string& label) {
  InterpRunner runner(*kp.m, kp.ad, kp.plain_fn);
  std::shared_ptr<const JitRunner> jit;
  if (use_jit) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    pol.count_runs = true;
    JitEntries e;
    e.fwd = kp.ad.fwdbwd_fn != kNone ? kp.ad.fwdbwd_fn : kp.ad.fwd_fn;
    e.bwd = kp.ad.fwdbwd_fn != kNone ? kNone : kp.ad.bwd_fn;
    e.write_array = kp.plain_fn;
    jit = JitRunner::compile(*kp.m, e, pol, label);
    expect_true(label + " JIT compiled", jit && jit->compiled());
    runner.set_jit(jit);
  }
  RunOut ro;
  ro.out.assign(static_cast<size_t>(kp.nn), 0.0);
  ro.grad.assign(static_cast<size_t>(kp.total_params), 0.0);
  runner.callback_forward(params.data(), ro.out.data());
  runner.callback_backward(seed.data(), ro.grad.data());
  if (use_jit) expect_true(label + " JIT ran", jit && jit->jit_runs() > 0);
  return ro;
}

void run_case(const char* name, const MatD& A, const MatD& C, const MatD& W) {
  const int64_t n = A.rows();
  const int64_t nn = n * n;
  std::vector<double> params(static_cast<size_t>(2 * nn));
  std::copy_n(A.data(), nn, params.data());
  std::copy_n(C.data(), nn, params.data() + nn);
  std::vector<double> seed(W.data(), W.data() + static_cast<size_t>(nn));

  LyapProg kp = build_lyap_prog(n, true, true);
  const RunOut interp = run_prog(kp, params, seed, false, name);

  if (n > 0) {
    const Eigen::Map<const MatD> X(interp.out.data(), n, n);
    const MatD res = A * X + X * A.transpose() - C;
    const double scale =
        std::max({1.0, C.cwiseAbs().maxCoeff(),
                  A.cwiseAbs().maxCoeff() * X.cwiseAbs().maxCoeff()});
    const double rel_res = res.cwiseAbs().maxCoeff() / scale;
    expect_true(std::string(name) + " residual", rel_res < 1e-12);
    if (rel_res >= 1e-12)
      std::fprintf(stderr, "  %s rel_res=%e\n", name, rel_res);
  }

  if (jit_available()) {
    const RunOut jit = run_prog(kp, params, seed, true, name);
    for (size_t i = 0; i < interp.out.size(); ++i)
      expect_true(std::string(name) + " fwd bit parity",
                  same_bits(interp.out[i], jit.out[i]));
    for (size_t i = 0; i < interp.grad.size(); ++i)
      expect_true(std::string(name) + " grad bit parity",
                  same_bits(interp.grad[i], jit.grad[i]));
  }

  if (n > 0 && n <= 10) {
    InterpRunner r(*kp.m, kp.ad, kp.plain_fn);
    std::vector<double> xp(static_cast<size_t>(nn)),
        xm(static_cast<size_t>(nn));
    constexpr double h = 1e-6;
    double worst = 0.0;
    for (size_t i = 0; i < params.size(); ++i) {
      std::vector<double> pp = params, pm = params;
      pp[i] += h;
      pm[i] -= h;
      r.callback_forward(pp.data(), xp.data());
      r.callback_forward(pm.data(), xm.data());
      double dot = 0.0;
      for (size_t k = 0; k < seed.size(); ++k) dot += (xp[k] - xm[k]) * seed[k];
      const double fd = dot / (2.0 * h);
      const double g = interp.grad[i];
      const double denom = std::max({1.0, std::abs(g), std::abs(fd)});
      worst = std::max(worst, std::abs(g - fd) / denom);
    }
    expect_true(std::string(name) + " grad vs FD", worst < 1e-7);
    if (worst >= 1e-7) std::fprintf(stderr, "  %s fd_worst=%e\n", name, worst);
  }

  // Partial activity: A-only and C-only (zero-padded inactive input gradients).
  if (n > 0 && n <= 5) {
    LyapProg ka = build_lyap_prog(n, true, false);
    const RunOut roa =
        run_prog(ka, params, seed, false, std::string(name) + "_A");
    std::vector<double> ga_full(interp.grad.begin(), interp.grad.begin() + nn);
    std::vector<double> ga_part(roa.grad.begin(), roa.grad.begin() + nn);
    expect_true(std::string(name) + " A-only grad",
                max_abs_diff(ga_part, ga_full) < 1e-12);

    LyapProg kc = build_lyap_prog(n, false, true);
    const RunOut roc =
        run_prog(kc, params, seed, false, std::string(name) + "_C");
    std::vector<double> gc_full(interp.grad.begin() + nn, interp.grad.end());
    std::vector<double> gc_part(roc.grad.begin() + nn, roc.grad.end());
    expect_true(std::string(name) + " C-only grad",
                max_abs_diff(gc_part, gc_full) < 1e-12);
  }
}

void test_dimensions_and_edge_cases() {
  std::mt19937_64 rng(20261229);
  std::normal_distribution<double> nd(0.0, 1.0);
  auto rand_mat = [&](Eigen::Index n) {
    MatD m(n, n);
    for (Eigen::Index j = 0; j < n; ++j)
      for (Eigen::Index i = 0; i < n; ++i) m(i, j) = nd(rng);
    return m;
  };
  auto stable_mat = [&](Eigen::Index n) -> MatD {
    MatD r = rand_mat(n);
    return -(r * r.transpose()) - 0.5 * MatD::Identity(n, n) +
           0.4 * (r - r.transpose());
  };

  // d = 0, 1
  run_case("d0", MatD(0, 0), MatD(0, 0), MatD(0, 0));
  run_case("d1", (MatD(1, 1) << -2.3).finished(),
           (MatD(1, 1) << 1.7).finished(), (MatD(1, 1) << -0.9).finished());

  // d = 2: real eigenvalues, complex-conjugate pair, repeated eigenvalue
  run_case("d2_real", (MatD(2, 2) << -1.5, 0.4, 0.1, -2.7).finished(),
           rand_mat(2), rand_mat(2));
  run_case("d2_complex", (MatD(2, 2) << -0.5, 2.3, -1.7, -0.5).finished(),
           rand_mat(2), rand_mat(2));
  run_case("d2_repeated", (MatD(2, 2) << -1.2, 1.0, 0.0, -1.2).finished(),
           rand_mat(2), rand_mat(2));

  // d = 3: mixed 1x1 + 2x2 Schur blocks, plus defective repeated eigenvalues
  run_case("d3_mixed",
           (MatD(3, 3) << -0.7, 1.9, 0.3, -1.4, -0.6, -0.2, 0.5, 0.1, -2.1)
               .finished(),
           rand_mat(3), rand_mat(3));
  run_case(
      "d3_jordan",
      (MatD(3, 3) << -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, -1.0).finished(),
      rand_mat(3), rand_mat(3));

  // d = 5, 10, 20: general non-symmetric A, C, and upstream adjoint W
  for (int64_t d : {5, 10, 20}) {
    const std::string tag = "d" + std::to_string(d);
    run_case(tag.c_str(), stable_mat(d), rand_mat(d), rand_mat(d));
  }

  // Exact agreement with ctsem ksolve(A, Q) == solve_lyapunov(A, -Q)
  for (int64_t d : {2, 5}) {
    const MatD A = stable_mat(d);
    const MatD B = rand_mat(d);
    const MatD Q = B * B.transpose() + 0.2 * MatD::Identity(d, d);
    const MatD C = -Q;
    const MatD W0 = rand_mat(d);
    const MatD W = 0.5 * (W0 + W0.transpose());
    const MatD X_ksolve = ref_ksolve(A, Q);

    LyapProg kp = build_lyap_prog(d, true, true);
    std::vector<double> params(static_cast<size_t>(2 * d * d));
    std::copy_n(A.data(), d * d, params.data());
    std::copy_n(C.data(), d * d, params.data() + d * d);
    std::vector<double> seed(W.data(), W.data() + static_cast<size_t>(d * d));
    const RunOut ro = run_prog(kp, params, seed, false, "ksolve");
    const Eigen::Map<const MatD> X(ro.out.data(), d, d);
    const double err = (X - X_ksolve).cwiseAbs().maxCoeff() /
                       std::max(1.0, X_ksolve.cwiseAbs().maxCoeff());
    expect_true("ksolve match d=" + std::to_string(d), err < 1e-12);

    constexpr double h = 1e-6;
    double worst = 0.0;
    for (Eigen::Index j = 0; j < d; ++j) {
      for (Eigen::Index i = 0; i < d; ++i) {
        MatD Ap = A, Am = A;
        Ap(i, j) += h;
        Am(i, j) -= h;
        const double fd =
            ((ref_ksolve(Ap, Q) - ref_ksolve(Am, Q)).cwiseProduct(W).sum()) /
            (2.0 * h);
        const double ga = ro.grad[static_cast<size_t>(i + j * d)];
        const double denom = std::max({1.0, std::abs(ga), std::abs(fd)});
        worst = std::max(worst, std::abs(ga - fd) / denom);
      }
    }
    expect_true("ksolve grad A d=" + std::to_string(d), worst < 1e-7);
  }
}

void test_zero_seed_and_errors() {
  // Zero upstream seed must produce exact zero gradients.
  {
    const MatD A =
        (MatD(3, 3) << -1, 0.2, 0, -0.1, -2, 0.3, 0, 0, -3).finished();
    const MatD C = MatD::Identity(3, 3);
    LyapProg kp = build_lyap_prog(3, true, true);
    std::vector<double> params(18);
    std::copy_n(A.data(), 9, params.data());
    std::copy_n(C.data(), 9, params.data() + 9);
    std::vector<double> zero_seed(9, 0.0);
    const RunOut ro = run_prog(kp, params, zero_seed, false, "zero_seed");
    for (double v : ro.grad) expect_true("zero seed grad == 0", v == 0.0);
  }

  // Singular / non-finite runtime errors
  auto expect_throws = [](const char* label, const MatD& A, const MatD& C) {
    const int64_t n = A.rows();
    LyapProg kp = build_lyap_prog(n, true, true);
    std::vector<double> params(static_cast<size_t>(2 * n * n));
    std::copy_n(A.data(), n * n, params.data());
    std::copy_n(C.data(), n * n, params.data() + n * n);
    InterpRunner r(*kp.m, kp.ad, kp.plain_fn);
    std::vector<double> out(static_cast<size_t>(n * n), 0.0);
    bool threw = false;
    try {
      r.callback_forward(params.data(), out.data());
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true(label, threw);
  };
  expect_throws("singular d=1", (MatD(1, 1) << 0.0).finished(),
                (MatD(1, 1) << 1.0).finished());
  expect_throws("singular d=2", (MatD(2, 2) << 1.0, 0.0, 0.0, -1.0).finished(),
                MatD::Identity(2, 2));
  expect_throws(
      "singular d=3",
      (MatD(3, 3) << 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -2.0).finished(),
      MatD::Identity(3, 3));
  expect_throws(
      "non-finite A",
      (MatD(2, 2) << std::numeric_limits<double>::quiet_NaN(), 0, 0, -1)
          .finished(),
      MatD::Identity(2, 2));
  expect_throws("non-finite C", (MatD(2, 2) << -1, 0, 0, -1).finished(),
                (MatD(2, 2) << std::numeric_limits<double>::infinity(), 0, 0, 1)
                    .finished());

  // Registry & shape validation
  const FunctionSpec* spec =
      function_spec("solve_lyapunov", 2, FunctionFamily::Builtin);
  expect_true("registry lookup solve_lyapunov/2", spec != nullptr);
  if (spec && spec->builtin()) {
    expect_true("registry opcode",
                spec->builtin()->opcode == OP_SOLVE_LYAPUNOV);
    const auto mat = [](int64_t r, int64_t c) {
      return make_function_shape(FunctionArgumentKind::Real,
                                 FunctionContainerKind::Matrix,
                                 FunctionContainerKind::Matrix, {r, c}, r * c);
    };
    const BuiltinMatrixMap ok =
        builtin_matrix_map(*spec->builtin(), {mat(4, 4), mat(4, 4)});
    expect_true("shape ok idata", ok.idata.size() == 1 && ok.idata[0] == 4);
    expect_true("shape ok result",
                ok.result.dimensions[0] == 4 && ok.result.dimensions[1] == 4);
    bool bad_sq = false, bad_match = false;
    try {
      (void)builtin_matrix_map(*spec->builtin(), {mat(2, 3), mat(2, 3)});
    } catch (const std::invalid_argument&) {
      bad_sq = true;
    }
    try {
      (void)builtin_matrix_map(*spec->builtin(), {mat(3, 3), mat(2, 2)});
    } catch (const std::invalid_argument&) {
      bad_match = true;
    }
    expect_true("reject non-square A", bad_sq);
    expect_true("reject mismatched C", bad_match);
  }
}

void test_d1_large_magnitude_no_overflow() {
  const Kernel* kern = find_kernel(OP_SOLVE_LYAPUNOV);
  expect_true("d=1 big kernel registered",
              kern && kern->forward && kern->backward);
  if (!kern || !kern->forward || !kern->backward) return;
  const double big = 1.0e308;
  double a_data[1] = {big}, c_data[1] = {big}, x_data[1] = {0.0};
  double g_data[1] = {big}, a_adj[1] = {0.0}, c_adj[1] = {0.0};
  double scratch[1] = {0.0};
  int idata[1] = {1};
  KernelCtx ctx{};
  ctx.in[0] = {a_data, 1};
  ctx.in[1] = {c_data, 1};
  ctx.in_adj[0] = {a_adj, 1};
  ctx.in_adj[1] = {c_adj, 1};
  ctx.out = {x_data, 1};
  ctx.out_adj_vec = {g_data, 1};
  ctx.scratch = scratch;
  ctx.idata = idata;
  ctx.n_in = 2;
  ctx.n_idata = 1;
  kern->forward(ctx);
  expect_true("d=1 big fwd finite", std::isfinite(x_data[0]));
  expect_true("d=1 big fwd == 0.5", std::fabs(x_data[0] - 0.5) <= 1e-15);
  kern->backward(ctx);
  expect_true("d=1 big bwd c_adj finite", std::isfinite(c_adj[0]));
  expect_true("d=1 big bwd a_adj finite", std::isfinite(a_adj[0]));
  expect_true("d=1 big bwd c_adj == 0.5", std::fabs(c_adj[0] - 0.5) <= 1e-15);
  expect_true("d=1 big bwd a_adj == -0.5", std::fabs(a_adj[0] + 0.5) <= 1e-15);
  // Also test unit seed (subnormal-adjacent finite result 0.5e-308).
  g_data[0] = 1.0;
  a_adj[0] = 0.0;
  c_adj[0] = 0.0;
  kern->backward(ctx);
  expect_true("d=1 big unit-seed c_adj",
              std::fabs(c_adj[0] - 0.5e-308) <= 1e-320);
  expect_true("d=1 big unit-seed a_adj",
              std::fabs(a_adj[0] + 0.5e-308) <= 1e-320);
  // Also verify negative large A = -1e308, C = 1e308 -> X = -0.5.
  a_data[0] = -big;
  g_data[0] = big;
  a_adj[0] = 0.0;
  c_adj[0] = 0.0;
  kern->forward(ctx);
  expect_true("d=1 neg big fwd == -0.5", std::fabs(x_data[0] + 0.5) <= 1e-15);
  kern->backward(ctx);
  expect_true("d=1 neg big bwd c_adj == -0.5",
              std::fabs(c_adj[0] + 0.5) <= 1e-15);
  expect_true("d=1 neg big bwd a_adj == -0.5",
              std::fabs(a_adj[0] + 0.5) <= 1e-15);
  // Small A = 1e-308, seed = 2 (z = 1e308): avoid intermediate -2 * z overflow.
  const double tiny = 1.0e-308;
  a_data[0] = tiny;
  c_data[0] = tiny;
  g_data[0] = 2.0;
  a_adj[0] = 0.0;
  c_adj[0] = 0.0;
  kern->forward(ctx);
  expect_true("d=1 tiny fwd == 0.5", std::fabs(x_data[0] - 0.5) <= 1e-15);
  kern->backward(ctx);
  expect_true(
      "d=1 tiny bwd c_adj == 1e308",
      std::isfinite(c_adj[0]) && std::fabs(c_adj[0] - big) <= 1e-14 * big);
  expect_true(
      "d=1 tiny bwd a_adj == -1e308",
      std::isfinite(a_adj[0]) && std::fabs(a_adj[0] + big) <= 1e-14 * big);
  c_data[0] = 0.0;
  a_adj[0] = 0.0;
  c_adj[0] = 0.0;
  kern->forward(ctx);
  expect_true("d=1 tiny zero-C fwd == 0", x_data[0] == 0.0);
  kern->backward(ctx);
  expect_true(
      "d=1 tiny zero-C bwd c_adj == 1e308",
      std::isfinite(c_adj[0]) && std::fabs(c_adj[0] - big) <= 1e-14 * big);
  expect_true("d=1 tiny zero-C bwd a_adj == 0",
              std::isfinite(a_adj[0]) && a_adj[0] == 0.0);
}

}  // namespace

int main() {
  test_dimensions_and_edge_cases();
  test_zero_seed_and_errors();
  test_d1_large_magnitude_no_overflow();
  return finish("test_lyapunov");
}
