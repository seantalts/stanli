// The library kernels whose backward runs in double (library_ginv.cpp,
// library_matrix_exp.cpp, library_spectral.cpp, library_qr.cpp,
// library_special.cpp), trigamma (scalar_unary_ad.cpp) and the classic
// wiener density's fallback (matrix_wiener.cpp), against Stan Math's reverse
// mode on var, which is what these kernels ran before, and against central
// finite differences of their own forwards.
//
// Each case runs the registered kernel on a hand-built KernelCtx. The input
// adjoints start at 0.25, so a backward that overwrites instead of adding
// shows. The seed field that the op must not read holds NaN.
#include "expect.hpp"

#include <stanli/density_registry.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

using stan::math::var;
using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using VarMat = Eigen::Matrix<var, -1, -1>;
using VarVec = Eigen::Matrix<var, -1, 1>;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kBase = 0.25;

struct Call {
  uint16_t op;
  std::vector<std::vector<double>> in;
  std::vector<int> idata;
  int64_t out_len;
  // A scalar output takes ctx.out_adj; otherwise ctx.out_adj_vec.
  bool scalar_out = false;
  uint8_t variant = 0;
};

struct Run {
  std::vector<double> out;
  std::vector<std::vector<double>> adj;
};

Run run_kernel(const Call& c, const std::vector<double>& seed,
               const std::vector<bool>& active, bool backward = true,
               double base = kBase) {
  using namespace stanli;
  const Kernel* k = find_kernel(c.op);
  Run r;
  r.out.assign(c.out_len, kNaN);
  r.adj.resize(c.in.size());
  std::vector<std::vector<double>> in = c.in;
  KernelCtx ctx;
  ctx.n_in = (int)in.size();
  for (size_t i = 0; i < in.size(); ++i) {
    ctx.in[i] = {in[i].data(), (int64_t)in[i].size()};
    r.adj[i].assign(in[i].size(), base);
    ctx.in_adj[i] = {active[i] ? r.adj[i].data() : nullptr,
                     (int64_t)in[i].size()};
  }
  ctx.out = {r.out.data(), c.out_len};
  ctx.idata = c.idata.data();
  ctx.n_idata = (int64_t)c.idata.size();
  ctx.variant = c.variant;
  std::vector<double> scratch;
  if (k->scratch_size) {
    KernelShape shape;
    shape.opcode = c.op;
    shape.variant = c.variant;
    shape.idata = c.idata.data();
    shape.n_idata = (int64_t)c.idata.size();
    for (size_t i = 0; i < in.size(); ++i) shape.in_len[i] = in[i].size();
    shape.n_in = (int)in.size();
    shape.out_len = c.out_len;
    scratch.assign(std::max<int64_t>(1, k->scratch_size(shape)), kNaN);
    ctx.scratch = scratch.data();
  }
  std::vector<double> seed_vec = seed;
  std::vector<double> nan_vec(std::max<int64_t>(1, c.out_len), kNaN);
  if (c.scalar_out) {
    ctx.out_adj = seed[0];
    ctx.out_adj_vec = {nan_vec.data(), c.out_len};
  } else {
    ctx.out_adj = kNaN;
    ctx.out_adj_vec = {seed_vec.data(), c.out_len};
  }
  k->forward(ctx);
  if (backward) k->backward(ctx);
  return r;
}

// The var oracle: f maps the inputs, as var vectors, to the outputs
// flattened column-major. Each input adjoint starts at kBase.
using Oracle = std::function<std::vector<var>(std::vector<VarVec>&)>;

Run run_oracle(const Call& c, const Oracle& f,
               const std::vector<double>& seed) {
  stan::math::nested_rev_autodiff nested;
  std::vector<VarVec> xs(c.in.size());
  for (size_t k = 0; k < c.in.size(); ++k) {
    xs[k].resize(c.in[k].size());
    for (size_t i = 0; i < c.in[k].size(); ++i) xs[k](i) = c.in[k][i];
  }
  const std::vector<var> out = f(xs);
  Run r;
  var j = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    r.out.push_back(out[i].val());
    j += out[i] * seed[i];
  }
  stan::math::grad(j.vi_);
  r.adj.resize(c.in.size());
  for (size_t k = 0; k < c.in.size(); ++k)
    for (size_t i = 0; i < c.in[k].size(); ++i)
      r.adj[k].push_back(kBase + xs[k](i).adj());
  return r;
}

VarMat as_mat(const VarVec& v, int64_t rows, int64_t cols) {
  VarMat m(rows, cols);
  for (int64_t i = 0; i < rows * cols; ++i) m.data()[i] = v(i);
  return m;
}
template <typename M>
void append(std::vector<var>& out, const M& m) {
  for (Eigen::Index c = 0; c < m.cols(); ++c)
    for (Eigen::Index r = 0; r < m.rows(); ++r) out.push_back(m(r, c));
}

double max_abs(const std::vector<double>& v) {
  double m = 0;
  for (double x : v)
    if (std::isfinite(x)) m = std::max(m, std::fabs(x));
  return m;
}

// got and want agree where both are NaN, or both are the same infinity, or
// within rel_tol of the largest finite entry of want (plus abs_tol).
void expect_close_vec(const std::string& what, const std::vector<double>& got,
                      const std::vector<double>& want, double rel_tol,
                      double abs_tol = 0.0) {
  if (got.size() != want.size()) {
    expect_true(what + " size", false);
    return;
  }
  const double scale = max_abs(want);
  for (size_t i = 0; i < got.size(); ++i) {
    const double g = got[i], w = want[i];
    if (std::isnan(g) && std::isnan(w)) continue;
    if (std::isinf(w) && g == w) continue;
    if (std::isfinite(g) && std::isfinite(w) &&
        std::fabs(g - w) <= rel_tol * scale + abs_tol)
      continue;
    report_mismatch(what + "[" + std::to_string(i) + "]", g, w, "not close");
  }
}

// The kernel's adjoints against the oracle's, and its forward against the
// oracle's value (skipped when value_tol is negative).
void check_oracle(const std::string& tag, const Call& c, const Oracle& f,
                  double rel_tol = 1e-12, uint64_t seed_salt = 1,
                  double value_tol = 1e-12) {
  std::mt19937_64 rng(seed_salt * 7919 + c.out_len);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> seed(c.out_len);
  for (double& s : seed) s = u(rng);
  const std::vector<bool> active(c.in.size(), true);
  const Run got = run_kernel(c, seed, active);
  const Run want = run_oracle(c, f, seed);
  if (value_tol >= 0)
    expect_close_vec(tag + " value", got.out, want.out, value_tol);
  for (size_t k = 0; k < c.in.size(); ++k)
    expect_close_vec(tag + " adj" + std::to_string(k), got.adj[k], want.adj[k],
                     rel_tol);
}

// The kernel's adjoints against central differences of its forward, for the
// inputs listed in `which`.
void check_fd(const std::string& tag, const Call& c,
              const std::vector<int>& which, double rel_tol = 1e-6,
              double h = 1e-6) {
  std::mt19937_64 rng(4242 + c.out_len);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> seed(c.out_len);
  for (double& s : seed) s = u(rng);
  const std::vector<bool> active(c.in.size(), true);
  const Run got = run_kernel(c, seed, active);
  const auto objective = [&](const Call& cc) {
    const Run r = run_kernel(cc, seed, active, false);
    double j = 0;
    for (int64_t i = 0; i < cc.out_len; ++i) j += seed[i] * r.out[i];
    return j;
  };
  for (int k : which) {
    std::vector<double> fd(c.in[k].size()), adj(c.in[k].size());
    for (size_t i = 0; i < c.in[k].size(); ++i) {
      Call plus = c, minus = c;
      const double step = h * std::max(1.0, std::fabs(c.in[k][i]));
      plus.in[k][i] += step;
      minus.in[k][i] -= step;
      fd[i] = (objective(plus) - objective(minus)) / (2 * step);
      adj[i] = got.adj[k][i] - kBase;
    }
    expect_close_vec(tag + " fd" + std::to_string(k), adj, fd, rel_tol,
                     rel_tol);
  }
}

std::vector<double> random_vec(int64_t n, uint64_t seed, double scale = 1.0) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  std::vector<double> v(n);
  for (double& x : v) x = scale * u(rng);
  return v;
}
std::vector<double> flat(const MatD& m) {
  return std::vector<double>(m.data(), m.data() + m.size());
}

// ---- generalized_inverse --------------------------------------------------
void test_ginv() {
  using stanli::OP_GENERALIZED_INVERSE;
  struct Case {
    const char* name;
    MatD a;
  };
  std::vector<Case> cases;
  const auto rnd = [](int m, int n, uint64_t s) {
    return MatD(Eigen::Map<const MatD>(random_vec(m * n, s).data(), m, n));
  };
  cases.push_back({"square", rnd(3, 3, 1)});
  cases.push_back({"tall", rnd(4, 2, 2)});
  cases.push_back({"wide", rnd(2, 4, 3)});
  {
    MatD a = rnd(3, 3, 4);
    a.col(2) = a.col(0) + 2.0 * a.col(1);
    cases.push_back({"square rank 2", a});
  }
  {
    MatD a = rnd(2, 2, 5);
    a.col(1) = -0.5 * a.col(0);
    cases.push_back({"square rank 1", a});
  }
  cases.push_back({"zero square", MatD::Zero(3, 3)});
  cases.push_back({"zero tall", MatD::Zero(3, 2)});
  cases.push_back({"1x1", MatD::Constant(1, 1, -1.7)});
  cases.push_back({"tall 6x3", rnd(6, 3, 6)});
  for (const Case& cs : cases) {
    const int m = (int)cs.a.rows(), n = (int)cs.a.cols();
    Call c{OP_GENERALIZED_INVERSE, {flat(cs.a)}, {m, n}, (int64_t)m * n};
    check_oracle(
        std::string("ginv ") + cs.name, c, [&](std::vector<VarVec>& xs) {
          std::vector<var> out;
          append(out, stan::math::generalized_inverse(as_mat(xs[0], m, n)));
          return out;
        });
  }
  for (int i : {0, 1, 2, 8}) {
    const int m = (int)cases[i].a.rows(), n = (int)cases[i].a.cols();
    check_fd(
        std::string("ginv ") + cases[i].name,
        Call{
            OP_GENERALIZED_INVERSE, {flat(cases[i].a)}, {m, n}, (int64_t)m * n},
        {0});
  }
  // Pre-existing adjoint must survive cancelling pullback terms.
  {
    const stanli::Kernel* k = stanli::find_kernel(OP_GENERALIZED_INVERSE);
    double g[2] = {1.0, 1.0};
    double g_adj[2] = {1.0, 0.0};
    double out[2] = {0.0, 0.0};
    double seed[2] = {4e16, 0.0};
    int idata[2] = {1, 2};
    stanli::KernelCtx ctx;
    ctx.n_in = 1;
    ctx.in[0] = {g, 2};
    ctx.in_adj[0] = {g_adj, 2};
    ctx.out = {out, 2};
    ctx.out_adj_vec = {seed, 2};
    ctx.idata = idata;
    ctx.n_idata = 2;
    k->forward(ctx);
    k->backward(ctx);
    expect_eq("ginv cancellation adj[0]", g_adj[0], 1.0);
    expect_eq("ginv cancellation adj[1]", g_adj[1], -2e16);
  }
  // Left-to-right grouping must scale by seed before multiplying two inv_G
  // factors (avoiding premature underflow to 0).
  {
    std::vector<double> g = {1e165, 0.0, 0.0, 0.0};
    std::vector<double> seed = {0.0, 0.0, 1e300, 0.0};
    const Run r = run_kernel(Call{OP_GENERALIZED_INVERSE, {g}, {2, 2}, 4}, seed,
                             {true}, true, 0.0);
    // Entry (1, 0) in col-major 2x2 is index 1: (1e-165 * 1e-165) * 1e300 =
    // 1e-30.
    const double want = 1e-30;
    const double err = std::fabs(r.adj[0][1] - want) / want;
    expect_true("ginv grouping avoids premature underflow",
                std::isfinite(r.adj[0][1]) && r.adj[0][1] > 0.0 && err < 1e-12);
  }
}

// ---- matrix_exp_multiply, scale_matrix_exp_multiply -----------------------
void test_matrix_exp() {
  using stanli::OP_MATRIX_EXP_MULTIPLY;
  using stanli::OP_SCALE_MATRIX_EXP_MULTIPLY;
  struct Case {
    int n, cols;
    double scale;
  };
  const std::vector<Case> cases{{3, 2, 1.0}, {3, 1, 0.5}, {4, 5, 1.5},
                                {2, 3, 1.0}, {1, 2, 2.0}, {5, 2, 1e-3},
                                {4, 3, 6.0}, {6, 1, 0.2}, {2, 2, 8.0}};
  for (size_t i = 0; i < cases.size(); ++i) {
    const Case& cs = cases[i];
    const int n = cs.n, cols = cs.cols;
    const auto a = random_vec(n * n, 100 + i, cs.scale);
    const auto b = random_vec(n * cols, 200 + i);
    const std::string tag = "matrix_exp_multiply " + std::to_string(n) + "x" +
                            std::to_string(cols) + " scale " +
                            std::to_string(cs.scale);
    Call c{OP_MATRIX_EXP_MULTIPLY, {a, b}, {n, n, n, cols}, (int64_t)n * cols};
    // Stan Math's var value is exp(A) B; the forward is the action, so the
    // values agree to rounding of the larger norms.
    check_oracle(
        tag, c,
        [&](std::vector<VarVec>& xs) {
          std::vector<var> out;
          append(out, stan::math::matrix_exp_multiply(as_mat(xs[0], n, n),
                                                      as_mat(xs[1], n, cols)));
          return out;
        },
        1e-11, i, 1e-11);
    if (cs.scale <= 2.0) check_fd(tag, c, {0, 1}, 1e-6);
    // The forward is Stan Math's prim scale_matrix_exp_multiply, whose
    // action (matrix_exp_action_handler) picks its order from A, not tA, so
    // its value is accurate to about 1e-9 for larger t, and which takes no
    // Taylor terms at all for t < 0: there it returns exp(t tr(A) / n) B.
    // Stan Math's var path, and so the backward, is exp(tA) B for every t.
    // So for t < 0 only the adjoints are compared, and the finite
    // differences, which perturb t, stay at t > 0.
    for (double t : {0.0, -1.3, 0.7, 3.0}) {
      if (std::fabs(t) * cs.scale > 10) continue;
      const std::string stag = "scale_" + tag + " t " + std::to_string(t);
      Call sc{OP_SCALE_MATRIX_EXP_MULTIPLY,
              {{t}, a, b},
              {n, n, n, cols},
              (int64_t)n * cols};
      check_oracle(
          stag, sc,
          [&](std::vector<VarVec>& xs) {
            std::vector<var> out;
            append(out,
                   stan::math::scale_matrix_exp_multiply(
                       xs[0](0), as_mat(xs[1], n, n), as_mat(xs[2], n, cols)));
            return out;
          },
          1e-11, 31 * i + 7, t < 0 ? -1.0 : 1e-8);
      if (cs.scale <= 2.0 && t > 0) check_fd(stag, sc, {0, 1, 2}, 1e-6);
    }
  }
  // Empty A or empty B: no output, and the adjoints are untouched.
  for (int cols : {0, 3}) {
    Call c{OP_MATRIX_EXP_MULTIPLY, {{}, {}}, {0, 0, 0, cols}, 0};
    const Run r = run_kernel(c, {}, {true, true});
    expect_true("matrix_exp_multiply empty", r.out.empty());
    Call sc{OP_SCALE_MATRIX_EXP_MULTIPLY, {{1.5}, {}, {}}, {0, 0, 0, cols}, 0};
    const Run rs = run_kernel(sc, {}, {true, true, true});
    expect_eq("scale_matrix_exp_multiply empty t adj", rs.adj[0][0], kBase);
  }
  {
    const auto a = random_vec(4, 299);
    Call c{OP_MATRIX_EXP_MULTIPLY, {a, {}}, {2, 2, 2, 0}, 0};
    const Run r = run_kernel(c, {}, {true, true});
    expect_eq("matrix_exp_multiply empty B a_adj", r.adj[0][0], kBase);
    Call sc{OP_SCALE_MATRIX_EXP_MULTIPLY, {{1.5}, a, {}}, {2, 2, 2, 0}, 0};
    const Run rs = run_kernel(sc, {}, {true, true, true});
    expect_eq("scale_matrix_exp_multiply empty B t_adj", rs.adj[0][0], kBase);
  }
  // Extreme B and seed magnitudes: B * G^T must not contaminate B's gradient,
  // and compensating power-of-two scaling preserves finite A's gradient.
  const double inf = std::numeric_limits<double>::infinity();
  {
    Call c{OP_MATRIX_EXP_MULTIPLY, {{0.0}, {1e200}}, {1, 1, 1, 1}, 1};
    const Run r = run_kernel(c, {1e200}, {true, true});
    expect_eq("matrix_exp_multiply large out", r.out[0], 1e200);
    expect_eq("matrix_exp_multiply large B adj", r.adj[1][0], kBase + 1e200);
    expect_eq("matrix_exp_multiply large A adj", r.adj[0][0], inf);

    Call sc{
        OP_SCALE_MATRIX_EXP_MULTIPLY, {{1.0}, {0.0}, {1e200}}, {1, 1, 1, 1}, 1};
    const Run rs = run_kernel(sc, {1e200}, {true, true, true});
    expect_eq("scale_matrix_exp_multiply large out", rs.out[0], 1e200);
    expect_eq("scale_matrix_exp_multiply large t adj", rs.adj[0][0], kBase);
    expect_eq("scale_matrix_exp_multiply large A adj", rs.adj[1][0], inf);
    expect_eq("scale_matrix_exp_multiply large B adj", rs.adj[2][0],
              kBase + 1e200);

    Call sc_zero_t{
        OP_SCALE_MATRIX_EXP_MULTIPLY, {{0.0}, {0.0}, {1e200}}, {1, 1, 1, 1}, 1};
    const Run rz = run_kernel(sc_zero_t, {1e200}, {true, true, true});
    expect_eq("scale_matrix_exp_multiply large t=0 A adj", rz.adj[1][0], kBase);
    expect_eq("scale_matrix_exp_multiply large t=0 B adj", rz.adj[2][0],
              kBase + 1e200);

    Call sc_comp{OP_SCALE_MATRIX_EXP_MULTIPLY,
                 {{1e-200}, {0.0}, {1e200}},
                 {1, 1, 1, 1},
                 1};
    const Run rc = run_kernel(sc_comp, {1e200}, {true, true, true});
    expect_close_vec("scale_matrix_exp_multiply comp large A adj",
                     {rc.adj[1][0] - kBase}, {1e200}, 1e-12);
    expect_eq("scale_matrix_exp_multiply comp large B adj", rc.adj[2][0],
              kBase + 1e200);
  }
  {
    Call c{OP_MATRIX_EXP_MULTIPLY, {{0.0}, {1e-200}}, {1, 1, 1, 1}, 1};
    const Run r = run_kernel(c, {1e-200}, {true, true}, true, 0.0);
    expect_eq("matrix_exp_multiply small out", r.out[0], 1e-200);
    expect_eq("matrix_exp_multiply small B adj", r.adj[1][0], 1e-200);
    expect_eq("matrix_exp_multiply small A adj", r.adj[0][0], 0.0);

    Call sc{OP_SCALE_MATRIX_EXP_MULTIPLY,
            {{1.0}, {0.0}, {1e-200}},
            {1, 1, 1, 1},
            1};
    const Run rs = run_kernel(sc, {1e-200}, {true, true, true}, true, 0.0);
    expect_eq("scale_matrix_exp_multiply small out", rs.out[0], 1e-200);
    expect_eq("scale_matrix_exp_multiply small t adj", rs.adj[0][0], 0.0);
    expect_eq("scale_matrix_exp_multiply small A adj", rs.adj[1][0], 0.0);
    expect_eq("scale_matrix_exp_multiply small B adj", rs.adj[2][0], 1e-200);

    Call sc_comp{OP_SCALE_MATRIX_EXP_MULTIPLY,
                 {{1e200}, {0.0}, {1e-200}},
                 {1, 1, 1, 1},
                 1};
    const Run rc = run_kernel(sc_comp, {1e-200}, {true, true, true}, true, 0.0);
    expect_close_vec("scale_matrix_exp_multiply comp small A adj",
                     {rc.adj[1][0]}, {1e-200}, 1e-12);
    expect_eq("scale_matrix_exp_multiply comp small B adj", rc.adj[2][0],
              1e-200);
  }
  // Mixed-magnitude columns whose unscaled Ybar * B^T is already finite (= 1):
  // pre-scaling Ybar by 2^-600 would underflow 2^-600 to 0 and erase A_adj.
  {
    const double big = std::ldexp(1.0, 600);
    const double tiny = std::ldexp(1.0, -600);
    Call c{OP_MATRIX_EXP_MULTIPLY, {{0.0}, {0.0, big}}, {1, 1, 1, 2}, 2};
    const Run r = run_kernel(c, {big, tiny}, {true, true}, true, 0.0);
    expect_close_vec("matrix_exp_multiply mixed-mag A adj", r.adj[0], {1.0},
                     1e-12);
    expect_eq("matrix_exp_multiply mixed-mag B adj[0]", r.adj[1][0], big);
    expect_eq("matrix_exp_multiply mixed-mag B adj[1]", r.adj[1][1], tiny);

    Call sc{OP_SCALE_MATRIX_EXP_MULTIPLY,
            {{1.0}, {0.0}, {0.0, big}},
            {1, 1, 1, 2},
            2};
    const Run rs = run_kernel(sc, {big, tiny}, {true, true, true}, true, 0.0);
    expect_close_vec("scale_matrix_exp_multiply mixed-mag A adj", rs.adj[1],
                     {1.0}, 1e-12);
    expect_eq("scale_matrix_exp_multiply mixed-mag B adj[0]", rs.adj[2][0],
              big);
    expect_eq("scale_matrix_exp_multiply mixed-mag B adj[1]", rs.adj[2][1],
              tiny);
  }
  // n > 16 (previously above the 2n <= 32 scratch cap): exercise the shared
  // direct Pade pullback path for both ops against Stan Math and FD.
  {
    const int n = 20, cols = 3;
    const auto a = random_vec(n * n, 311, 0.35);
    const auto b = random_vec(n * cols, 317);
    Call c{OP_MATRIX_EXP_MULTIPLY, {a, b}, {n, n, n, cols}, (int64_t)n * cols};
    check_oracle(
        "matrix_exp_multiply 20x3", c,
        [&](std::vector<VarVec>& xs) {
          std::vector<var> out;
          append(out, stan::math::matrix_exp_multiply(as_mat(xs[0], n, n),
                                                      as_mat(xs[1], n, cols)));
          return out;
        },
        1e-11, 19, 1e-11);
    check_fd("matrix_exp_multiply 20x3", c, {0, 1}, 1e-6);

    Call sc{OP_SCALE_MATRIX_EXP_MULTIPLY,
            {{0.7}, a, b},
            {n, n, n, cols},
            (int64_t)n * cols};
    check_oracle(
        "scale_matrix_exp_multiply 20x3", sc,
        [&](std::vector<VarVec>& xs) {
          std::vector<var> out;
          append(out,
                 stan::math::scale_matrix_exp_multiply(
                     xs[0](0), as_mat(xs[1], n, n), as_mat(xs[2], n, cols)));
          return out;
        },
        1e-11, 23, 1e-8);
    check_fd("scale_matrix_exp_multiply 20x3", sc, {0, 1, 2}, 1e-6);
  }
  // 2x2 near-repeated and complex-eigenvalue branches through the shared
  // closed-form matrix_exp_eval / matrix_exp_pullback. For near-repeated
  // eigenvalues (delta = 2e-12), Stan Math's matrix_exp_2x2 tape cancels and
  // loses ~4 digits, so verify against finite differences and the analytic
  // e^2 * Y_adj * B^T limit (matching test_native_matrix_pullbacks).
  {
    const auto b = random_vec(6, 331);
    {
      const std::vector<double> a_nr = {2.0, 1e-12, 1e-12, 2.0};
      Call c{OP_MATRIX_EXP_MULTIPLY, {a_nr, b}, {2, 2, 2, 3}, 6};
      check_fd("matrix_exp_multiply 2x2 near-repeated", c, {0, 1}, 1e-6);
      const std::vector<double> seed = random_vec(6, 41);
      const Run r = run_kernel(c, seed, {true, true}, true, 0.0);
      const Eigen::Map<const MatD> bm(b.data(), 2, 3);
      const Eigen::Map<const MatD> ym(seed.data(), 2, 3);
      const MatD want_a = std::exp(2.0) * (ym * bm.transpose());
      const MatD want_b = std::exp(2.0) * ym;
      expect_close_vec("matrix_exp_multiply 2x2 near-repeated A adj", r.adj[0],
                       flat(want_a), 1e-10);
      expect_close_vec("matrix_exp_multiply 2x2 near-repeated B adj", r.adj[1],
                       flat(want_b), 1e-10);
    }
    {
      const std::vector<double> a_cx = {0.1, 1.5, -1.5, 0.1};
      Call c{OP_MATRIX_EXP_MULTIPLY, {a_cx, b}, {2, 2, 2, 3}, 6};
      check_oracle(
          "matrix_exp_multiply 2x2 complex", c,
          [&](std::vector<VarVec>& xs) {
            std::vector<var> out;
            append(out, stan::math::matrix_exp_multiply(as_mat(xs[0], 2, 2),
                                                        as_mat(xs[1], 2, 3)));
            return out;
          },
          1e-11, 42, 1e-11);
      check_fd("matrix_exp_multiply 2x2 complex", c, {0, 1}, 1e-6);
    }
  }
  // 2x2 well-separated real eigenvalues: diagonal diag(100, 0) / diag(0, 100)
  // / diag(-100, 0) and skewed non-diagonal matrices must not cancel in the
  // stabilized 2x2 closed form (forward, Bbar, and Abar).
  {
    const std::vector<double> b01 = {0.0, 1.0};
    const std::vector<double> y01 = {0.0, 1.0};
    for (const auto& [name, a, want_out0] :
         std::vector<std::tuple<const char*, std::vector<double>, double>>{
             {"diag(100,0)", {100.0, 0.0, 0.0, 0.0}, 0.0},
             {"diag(-100,0)", {-100.0, 0.0, 0.0, 0.0}, 0.0},
             {"upper(-100,1,0)",
              {-100.0, 0.0, 1.0, 0.0},
              -std::expm1(-100.0) / 100.0},
         }) {
      Call c{OP_MATRIX_EXP_MULTIPLY, {a, b01}, {2, 2, 2, 1}, 2};
      const Run r = run_kernel(c, y01, {true, true}, true, 0.0);
      expect_close_vec(std::string(name) + " out", r.out, {want_out0, 1.0},
                       1e-12);
      expect_close_vec(std::string(name) + " B adj", r.adj[1], {0.0, 1.0},
                       1e-12);
      expect_eq(std::string(name) + " A adj[3]", r.adj[0][3], 1.0);
    }
    {
      const std::vector<double> a_d01 = {0.0, 0.0, 0.0, 100.0};
      Call c{OP_MATRIX_EXP_MULTIPLY, {a_d01, {1.0, 0.0}}, {2, 2, 2, 1}, 2};
      const Run r = run_kernel(c, {1.0, 0.0}, {true, true}, true, 0.0);
      expect_close_vec("diag(0,100) out", r.out, {1.0, 0.0}, 1e-12);
      expect_close_vec("diag(0,100) B adj", r.adj[1], {1.0, 0.0}, 1e-12);
      expect_eq("diag(0,100) A adj[0]", r.adj[0][0], 1.0);
    }
    {
      const std::vector<double> a_sk = {100.0, 1.0, 1.0, 0.0};
      const std::vector<double> b_sk = {0.25, 1.0};
      Call c{OP_MATRIX_EXP_MULTIPLY, {a_sk, b_sk}, {2, 2, 2, 1}, 2};
      const double d = std::sqrt(2501.0);
      const double l1 = 50.0 + d;
      const double l2 = -1.0 / l1;
      const double e1 = std::exp(l1), e2 = std::exp(l2);
      const double dd = e1 * (-std::expm1(-2.0 * d)) / (2.0 * d);
      const double p1_11 = 1.0 / (2.0 * d * (d + 50.0));
      const double p1_00 = 0.5 + 50.0 / (2.0 * d);
      const double want_11 = e1 * p1_11 + e2 * p1_00;
      const double want_01 = dd;
      const Run r = run_kernel(c, {0.0, 1.0}, {true, true}, true, 0.0);
      expect_close_vec("skewed 2x2 out", r.out,
                       {0.25 * (e1 * p1_00 + e2 * p1_11) + want_01,
                        0.25 * want_01 + want_11},
                       1e-12);
      expect_close_vec("skewed 2x2 B adj", r.adj[1], {want_01, want_11}, 1e-12);
      expect_true("skewed 2x2 A adj finite",
                  std::isfinite(r.adj[0][0]) && std::isfinite(r.adj[0][1]) &&
                      std::isfinite(r.adj[0][2]) && std::isfinite(r.adj[0][3]));
    }
    // Extreme diagonal scale diag(700, 0) with seed [0, 1]: exact 1.0 in the
    // backward without subnormal loss from scaling e2 down by exp(700). The
    // forward delegates to Stan Math (l1norm = 700 > exp_norm_safe's 350).
    {
      const std::vector<double> a_700 = {700.0, 0.0, 0.0, 0.0};
      Call c{OP_MATRIX_EXP_MULTIPLY, {a_700, {0.0, 1.0}}, {2, 2, 2, 1}, 2};
      const Run r = run_kernel(c, {0.0, 1.0}, {true, true}, true, 0.0);
      expect_close_vec("diag(700,0) out", r.out, {0.0, 1.0}, 1e-6);
      expect_eq("diag(700,0) B adj[1]", r.adj[1][1], 1.0);
      expect_eq("diag(700,0) A adj[3]", r.adj[0][3], 1.0);
    }
    // Overflowing/underflowing diagonal exponentials fall back to scaled Pade
    // so representable gradients stay finite (not inf/nan or erased to 0).
    {
      Call c_710{stanli::OP_MATRIX_EXP, {{710.0, 0.0, 0.0, 0.0}}, {2, 2}, 4};
      const Run r_710 =
          run_kernel(c_710, {1e-200, 0.0, 0.0, 0.0}, {true}, true, 0.0);
      const double want_710 = std::exp(710.0 + std::log(1e-200));
      expect_close_vec("diag(710,0) scaled pullback", r_710.adj[0],
                       {want_710, 0.0, 0.0, 0.0}, 1e-10);

      Call c_m750{stanli::OP_MATRIX_EXP, {{-750.0, 0.0, 0.0, 0.0}}, {2, 2}, 4};
      const Run r_m750 =
          run_kernel(c_m750, {1e300, 0.0, 0.0, 0.0}, {true}, true, 0.0);
      const double want_m750 = std::exp(-750.0 + std::log(1e300));
      expect_close_vec("diag(-750,0) scaled pullback", r_m750.adj[0],
                       {want_m750, 0.0, 0.0, 0.0}, 1e-10);
    }
  }
  // Extreme diagonal scale A = diag(700, -700, 0) with unit seeds (every entry
  // of both A_adj and B_adj is mathematically finite), plus non-finite A with
  // zero seed (must not silently drop NaN).
  {
    const std::vector<double> a_diag = {700.0, 0.0, 0.0, 0.0, -700.0,
                                        0.0,   0.0, 0.0, 0.0};
    const std::vector<double> b_diag = {1.0, 1.0, 1.0};
    Call c{OP_MATRIX_EXP_MULTIPLY, {a_diag, b_diag}, {3, 3, 3, 1}, 3};
    const Run r = run_kernel(c, {1.0, 1.0, 1.0}, {true, true}, true, 0.0);
    for (double v : r.adj[0])
      expect_true("matrix_exp_multiply diag(700,-700,0) A adj finite",
                  std::isfinite(v));
    expect_close_vec("matrix_exp_multiply diag(700,-700,0) A adj diag",
                     {r.adj[0][0], r.adj[0][4], r.adj[0][8]},
                     {std::exp(700.0), std::exp(-700.0), 1.0}, 1e-10);
    expect_close_vec("matrix_exp_multiply diag(700,-700,0) B adj", r.adj[1],
                     {std::exp(700.0), std::exp(-700.0), 1.0}, 1e-10);

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    Call c_nan{OP_MATRIX_EXP_MULTIPLY, {{qnan}, {1.0}}, {1, 1, 1, 1}, 1};
    const Run rn = run_kernel(c_nan, {0.0}, {true, true}, true, 0.0);
    expect_true("matrix_exp_multiply NaN A zero seed propagates NaN",
                std::isnan(rn.adj[0][0]));

    // Infinite scaling factors t = +/-inf remain valid in Stan Math, while
    // non-finite A = +/-inf must return NaN without triggering SIGFPE.
    Call sc_pinf{
        OP_SCALE_MATRIX_EXP_MULTIPLY, {{inf}, {1.0}, {2.0}}, {1, 1, 1, 1}, 1};
    const Run r_pinf = run_kernel(sc_pinf, {1.0}, {false, false, false}, false);
    expect_eq("scale_matrix_exp_multiply t=+inf out", r_pinf.out[0], inf);
    Call sc_ninf{
        OP_SCALE_MATRIX_EXP_MULTIPLY, {{-inf}, {1.0}, {2.0}}, {1, 1, 1, 1}, 1};
    const Run r_ninf = run_kernel(sc_ninf, {1.0}, {false, false, false}, false);
    expect_eq("scale_matrix_exp_multiply t=-inf out", r_ninf.out[0], 0.0);
    for (double bad_a : {inf, -inf}) {
      Call c_bad{OP_MATRIX_EXP_MULTIPLY, {{bad_a}, {2.0}}, {1, 1, 1, 1}, 1};
      const Run r_bad = run_kernel(c_bad, {1.0}, {false, false}, false);
      expect_true("matrix_exp_multiply +/-inf A out is NaN",
                  std::isnan(r_bad.out[0]));
      Call sc_bad{OP_SCALE_MATRIX_EXP_MULTIPLY,
                  {{1.0}, {bad_a}, {2.0}},
                  {1, 1, 1, 1},
                  1};
      const Run rs_bad =
          run_kernel(sc_bad, {1.0}, {false, false, false}, false);
      expect_true("scale_matrix_exp_multiply +/-inf A out is NaN",
                  std::isnan(rs_bad.out[0]));
    }
    // t == 0 bypasses set_approx_order() in Stan Math, returning B even with
    // non-finite off-diagonal entries in A.
    for (double off : {inf, -inf, qnan}) {
      Call sc_zero_off{OP_SCALE_MATRIX_EXP_MULTIPLY,
                       {{0.0}, {0.0, 0.0, off, 0.0}, {2.0, 3.0}},
                       {2, 2, 2, 1},
                       2};
      const Run r0 =
          run_kernel(sc_zero_off, {1.0, 1.0}, {false, false, false}, false);
      expect_close_vec("scale_matrix_exp_multiply t=0 non-finite off-diag",
                       r0.out, {2.0, 3.0}, 0.0);
    }
  }
}

// ---- eigendecompose_sym, svd ----------------------------------------------
void test_spectral() {
  using stanli::OP_EIGENDECOMPOSE_SYM;
  using stanli::OP_SVD;
  std::vector<std::pair<const char*, MatD>> sym;
  for (int n : {1, 2, 4, 6}) {
    MatD a = Eigen::Map<const MatD>(random_vec(n * n, 300 + n).data(), n, n);
    sym.push_back({"random", (a + a.transpose()).eval()});
  }
  sym.push_back({"repeated", MatD::Identity(3, 3) * 2.0});
  {
    MatD a(3, 3);
    a << 2, 1, 0, 1, 2, 0, 0, 0, 3;  // eigenvalues 1, 3, 3
    sym.push_back({"repeated pair", a});
  }
  for (const auto& [name, a] : sym) {
    const int n = (int)a.rows();
    const std::string tag =
        std::string("eigendecompose_sym ") + name + " " + std::to_string(n);
    Call c{OP_EIGENDECOMPOSE_SYM, {flat(a)}, {n, n}, (int64_t)n * n + n};
    check_oracle(tag, c, [&](std::vector<VarVec>& xs) {
      std::vector<var> out;
      const auto parts = stan::math::eigendecompose_sym(as_mat(xs[0], n, n));
      append(out, std::get<0>(parts));
      append(out, std::get<1>(parts));
      return out;
    });
  }
  // Finite differences through a symmetric perturbation: the kernel's
  // adjoint of a symmetric matrix pairs with the sum of (i, j) and (j, i).
  {
    const MatD& a = sym[2].second;
    const int n = (int)a.rows();
    std::vector<double> seed = random_vec(n * n + n, 77);
    // Seed only the values and the sign-invariant products: compare the
    // eigenvalue part, whose derivative needs no sign convention.
    for (int i = 0; i < n * n; ++i) seed[i] = 0;
    Call c{OP_EIGENDECOMPOSE_SYM, {flat(a)}, {n, n}, (int64_t)n * n + n};
    const Run got = run_kernel(c, seed, {true});
    double worst = 0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= i; ++j) {
        const auto obj = [&](double h) {
          Call cc = c;
          cc.in[0][i + j * n] += h;
          if (i != j) cc.in[0][j + i * n] += h;
          const Run r = run_kernel(cc, seed, {true}, false);
          double s = 0;
          for (int k = 0; k < n; ++k) s += seed[n * n + k] * r.out[n * n + k];
          return s;
        };
        const double h = 1e-6;
        const double fd = (obj(h) - obj(-h)) / (2 * h);
        double ad = got.adj[0][i + j * n] - kBase;
        if (i != j) ad += got.adj[0][j + i * n] - kBase;
        worst = std::max(worst, std::fabs(fd - ad));
      }
    expect_true("eigendecompose_sym values fd, worst " + std::to_string(worst),
                worst < 1e-6);
  }
  std::vector<std::pair<int, int>> shapes{{4, 3}, {3, 5}, {3, 3}, {1, 1},
                                          {2, 1}, {1, 3}, {6, 2}};
  for (size_t s = 0; s < shapes.size(); ++s) {
    const int m = shapes[s].first, n = shapes[s].second;
    const int k = std::min(m, n);
    const auto a = random_vec(m * n, 400 + s);
    const std::string tag =
        "svd " + std::to_string(m) + "x" + std::to_string(n);
    Call c{OP_SVD, {a}, {m, n}, (int64_t)m * k + k + (int64_t)n * k};
    check_oracle(tag, c, [&](std::vector<VarVec>& xs) {
      std::vector<var> out;
      const auto parts = stan::math::svd(as_mat(xs[0], m, n));
      append(out, std::get<0>(parts));
      append(out, std::get<1>(parts));
      append(out, std::get<2>(parts));
      return out;
    });
  }
  {
    MatD a = MatD::Identity(3, 3);  // repeated singular values
    Call c{OP_SVD, {flat(a)}, {3, 3}, 9 + 3 + 9};
    check_oracle("svd repeated", c, [&](std::vector<VarVec>& xs) {
      std::vector<var> out;
      const auto parts = stan::math::svd(as_mat(xs[0], 3, 3));
      append(out, std::get<0>(parts));
      append(out, std::get<1>(parts));
      append(out, std::get<2>(parts));
      return out;
    });
  }
  // Single-factor OP_SVD modes (singular_values, svd_U, svd_V) against Stan
  // Math's dedicated prim + rev implementations, including values_only fast
  // paths, repeated and zero singular values, and non-finite inputs.
  {
    using stanli::EvalState;
    using stanli::Kernel;
    using stanli::KernelCtx;
    using stanli::kSvdModeU;
    using stanli::kSvdModeV;
    using stanli::kSvdModeValues;
    const auto check_svd_mode = [&](const std::string& tag, uint8_t mode, int m,
                                    int n, const std::vector<double>& a) {
      const int k = std::min(m, n);
      const int64_t total = (int64_t)m * k + k + (int64_t)n * k;
      const int64_t slice_off =
          mode == kSvdModeU
              ? 0
              : (mode == kSvdModeValues ? (int64_t)m * k : (int64_t)m * k + k);
      const int64_t slice_len =
          mode == kSvdModeU ? (int64_t)m * k
                            : (mode == kSvdModeValues ? k : (int64_t)n * k);
      const std::vector<double> seed_part =
          random_vec((size_t)slice_len, 900 + mode * 31 + m * 7 + n);
      std::vector<double> full_seed((size_t)total, 0.0);
      std::copy(seed_part.begin(), seed_part.end(),
                full_seed.begin() + slice_off);
      Call c{OP_SVD, {a}, {m, n}, total, false, mode};
      const Run got = run_kernel(c, full_seed, {true});
      const std::vector<double> got_slice(
          got.out.begin() + slice_off, got.out.begin() + slice_off + slice_len);
      Call oc{OP_SVD, {a}, {m, n}, slice_len, false, mode};
      const Run want = run_oracle(
          oc,
          [&](std::vector<VarVec>& xs) {
            std::vector<var> out;
            const VarMat A = as_mat(xs[0], m, n);
            if (mode == kSvdModeValues)
              append(out, stan::math::singular_values(A));
            else if (mode == kSvdModeU)
              append(out, stan::math::svd_U(A));
            else
              append(out, stan::math::svd_V(A));
            return out;
          },
          seed_part);
      expect_close_vec(tag + " value", got_slice, want.out, 1e-12);
      expect_close_vec(tag + " adj", got.adj[0], want.adj[0], 1e-12);

      // Also verify the values_only forward path matches Stan Math prim.
      const Kernel* kern = stanli::find_kernel(OP_SVD);
      std::vector<double> vo_out((size_t)total, kNaN);
      std::vector<double> in_copy = a;
      int idata[2] = {m, n};
      EvalState ev;
      ev.values_only = true;
      KernelCtx ctx;
      ctx.n_in = 1;
      ctx.in[0] = {in_copy.data(), (int64_t)in_copy.size()};
      ctx.out = {vo_out.data(), total};
      ctx.idata = idata;
      ctx.n_idata = 2;
      ctx.variant = mode;
      ctx.eval_state = &ev;
      kern->forward(ctx);
      const std::vector<double> vo_slice(
          vo_out.begin() + slice_off, vo_out.begin() + slice_off + slice_len);
      expect_close_vec(tag + " values_only", vo_slice, want.out, 1e-12);
    };
    for (size_t s = 0; s < shapes.size(); ++s) {
      const int m = shapes[s].first, n = shapes[s].second;
      const auto a = random_vec((size_t)(m * n), 500 + s);
      const std::string dim = std::to_string(m) + "x" + std::to_string(n);
      check_svd_mode("singular_values " + dim, kSvdModeValues, m, n, a);
      check_svd_mode("svd_U " + dim, kSvdModeU, m, n, a);
      check_svd_mode("svd_V " + dim, kSvdModeV, m, n, a);
    }
    // Repeated and zero singular values: singular_values pullback stays finite
    // and matches Stan Math's singular_values (unlike full svd).
    check_svd_mode("singular_values repeated I3", kSvdModeValues, 3, 3,
                   flat(MatD::Identity(3, 3)));
    {
      MatD r = MatD::Zero(3, 3);
      r(0, 0) = 2.5;
      r(2, 2) = 0.75;
      check_svd_mode("singular_values rank-deficient", kSvdModeValues, 3, 3,
                     flat(r));
    }
    // Non-finite input produces deterministic NaNs without UB.
    {
      std::vector<double> bad = {1.0, kNaN, 0.5, 2.0};
      Call c{OP_SVD, {bad}, {2, 2}, 4 + 2 + 4, false, kSvdModeValues};
      const Run r = run_kernel(c, std::vector<double>(10, 1.0), {true}, false);
      bool all_nan = true;
      for (double v : r.out) all_nan = all_nan && std::isnan(v);
      expect_true("singular_values non-finite -> NaN", all_nan);
    }
  }
}

// ---- qr family and matrix_power -------------------------------------------
void test_qr() {
  using namespace stanli;
  std::vector<std::pair<std::string, MatD>> mats;
  const auto rnd = [](int m, int n, uint64_t s) {
    return MatD(Eigen::Map<const MatD>(random_vec(m * n, s).data(), m, n));
  };
  mats.push_back({"tall 4x2", rnd(4, 2, 1)});
  mats.push_back({"wide 2x4", rnd(2, 4, 2)});
  mats.push_back({"square 3x3", rnd(3, 3, 3)});
  mats.push_back({"tall 5x1", rnd(5, 1, 4)});
  mats.push_back({"wide 1x5", rnd(1, 5, 5)});
  mats.push_back({"1x1", MatD::Constant(1, 1, -0.8)});
  // Rank deficiency with an exactly zero column: every reflector leaves it
  // zero, so its own reflector is skipped (tau = 0) in both computations. A
  // column that is only numerically dependent (say a.col(0) - a.col(1))
  // leaves a residue of rounding error, from which the Householder step
  // builds a reflector with derivatives near 1e15. Those depend on the
  // rounding of each implementation, so they are not compared.
  {
    MatD a = rnd(4, 3, 6);
    a.col(1).setZero();
    mats.push_back({"rank-deficient 4x3", a});
  }
  {
    MatD a = rnd(3, 3, 7);
    a.col(0) << 1.5, 0, 0;  // the first reflector is skipped (tau = 0)
    mats.push_back({"zero tail 3x3", a});
  }
  {
    MatD a = rnd(4, 3, 8);
    a.col(0) << -2.0, 0, 0, 0;  // tau = 0 with a negative diagonal
    mats.push_back({"zero tail negative 4x3", a});
  }
  mats.push_back({"tall 7x4", rnd(7, 4, 9)});
  mats.push_back({"blocked 52x50", rnd(52, 50, 10)});
  mats.push_back({"zero 3x3", MatD::Zero(3, 3)});
  mats.push_back({"zero 1x1", MatD::Zero(1, 1)});
  for (const auto& [name, a] : mats) {
    const int m = (int)a.rows(), n = (int)a.cols(), k = std::min(m, n);
    const auto in = flat(a);
    struct Op {
      uint16_t op;
      const char* fn;
      int64_t out_len;
    };
    const std::vector<Op> ops{
        {OP_QR_Q, "qr_Q", (int64_t)m * m},
        {OP_QR_R, "qr_R", (int64_t)m * n},
        {OP_QR_THIN_Q, "qr_thin_Q", (int64_t)m * k},
        {OP_QR_THIN_R, "qr_thin_R", (int64_t)k * n},
        {OP_QR, "qr", (int64_t)m * m + (int64_t)m * n},
        {OP_QR_THIN, "qr_thin", (int64_t)m * k + (int64_t)k * n}};
    const bool big = m > 20;
    for (const Op& op : ops) {
      Call c{op.op, {in}, {m, n}, op.out_len};
      const std::string tag = std::string(op.fn) + " " + name;
      check_oracle(
          tag, c,
          [&](std::vector<VarVec>& xs) {
            std::vector<var> out;
            const VarMat A = as_mat(xs[0], m, n);
            switch (op.op) {
              case OP_QR_Q:
                append(out, stan::math::qr_Q(A));
                break;
              case OP_QR_R:
                append(out, stan::math::qr_R(A));
                break;
              case OP_QR_THIN_Q:
                append(out, stan::math::qr_thin_Q(A));
                break;
              case OP_QR_THIN_R:
                append(out, stan::math::qr_thin_R(A));
                break;
              case OP_QR: {
                const auto p = stan::math::qr(A);
                append(out, std::get<0>(p));
                append(out, std::get<1>(p));
                break;
              }
              default: {
                const auto p = stan::math::qr_thin(A);
                append(out, std::get<0>(p));
                append(out, std::get<1>(p));
              }
            }
            return out;
          },
          big ? 1e-10 : 1e-12, op.op, big ? 1e-12 : 1e-12);
    }
    // Finite differences where the decomposition is unique and smooth.
    if (name.rfind("rank", 0) != 0 && name.rfind("zero", 0) != 0 && !big) {
      check_fd(std::string("qr_thin ") + name,
               Call{OP_QR_THIN, {in}, {m, n}, (int64_t)m * k + (int64_t)k * n},
               {0});
      check_fd(std::string("qr_Q ") + name,
               Call{OP_QR_Q, {in}, {m, n}, (int64_t)m * m}, {0});
    }
  }
  // An empty matrix: no output, adjoint untouched.
  {
    Call c{OP_QR_Q, {{}}, {0, 3}, 0};
    run_kernel(c, {}, {true});
  }
  // matrix_power, n = 0 .. 100.
  for (int dim : {1, 3, 5}) {
    MatD M = Eigen::Map<const MatD>(random_vec(dim * dim, 500 + dim).data(),
                                    dim, dim);
    // Spectral radius below 1, so that M^100 stays in range.
    M *= 0.9 / std::max(1.0, M.cwiseAbs().rowwise().sum().maxCoeff());
    for (int power : {0, 1, 2, 3, 4, 7, 16, 33, 100}) {
      const std::string tag =
          "matrix_power " + std::to_string(dim) + " ^" + std::to_string(power);
      Call c{OP_MATRIX_POWER,
             {flat(M), {(double)power}},
             {dim},
             (int64_t)dim * dim};
      check_oracle(
          tag, c,
          [&](std::vector<VarVec>& xs) {
            std::vector<var> out;
            append(out,
                   stan::math::matrix_power(as_mat(xs[0], dim, dim), power));
            return out;
          },
          1e-12, power, 1e-12);
      if (power <= 16) check_fd(tag, c, {0});
    }
  }
}

// ---- inc_beta, inv_inc_beta, hypergeometric -------------------------------
void test_special() {
  using namespace stanli;
  const auto scalar = [](uint16_t op, std::vector<double> args) {
    Call c{op, {}, {}, 1, true};
    for (double a : args) c.in.push_back({a});
    return c;
  };
  for (const auto& abz : std::vector<std::vector<double>>{
           {2, 3, 0.4}, {0.5, 0.5, 0.9}, {10, 2, 0.99}, {1.5, 7, 0.05}}) {
    const Call c = scalar(OP_INC_BETA, abz);
    const std::string tag = "inc_beta " + std::to_string(abz[0]);
    // inc_beta_bwd uses dens::log_inc_beta_grad (more accurate than Stan Math's
    // grad_reg_inc_beta), so primal values match bitwise (0.0) and adjoints
    // agree within 1e-12.
    check_oracle(
        tag, c,
        [](std::vector<VarVec>& xs) {
          return std::vector<var>{
              stan::math::inc_beta(xs[0](0), xs[1](0), xs[2](0))};
        },
        1e-12, 1, 0.0);
    check_fd(tag, c, {0, 1, 2}, 1e-6);
  }
  for (const auto& abp : std::vector<std::vector<double>>{
           {2, 3, 0.4}, {0.7, 1.5, 0.1}, {5, 5, 0.5}, {3, 0.8, 0.95}}) {
    const Call c = scalar(OP_INV_INC_BETA, abp);
    const std::string tag = "inv_inc_beta " + std::to_string(abp[0]);
    check_oracle(
        tag, c,
        [](std::vector<VarVec>& xs) {
          return std::vector<var>{
              stan::math::inv_inc_beta(xs[0](0), xs[1](0), xs[2](0))};
        },
        0.0);
    check_fd(tag, c, {0, 1, 2}, 1e-5);
  }
  for (const auto& args :
       std::vector<std::vector<double>>{{1, 1, 2, 0.5},
                                        {0.5, 1.5, 2.5, -0.3},
                                        {2, 3, 4, 0.9},
                                        {1, 1, 2, -2.0},
                                        {1.2, 0.7, 3.1, 0.2}}) {
    const Call c = scalar(OP_HYPERGEOMETRIC_2F1, args);
    const std::string tag = "hypergeometric_2F1 z " + std::to_string(args[3]);
    check_oracle(
        tag, c,
        [](std::vector<VarVec>& xs) {
          return std::vector<var>{stan::math::hypergeometric_2F1(
              xs[0](0), xs[1](0), xs[2](0), xs[3](0))};
        },
        0.0);
    check_fd(tag, c, {0, 1, 2, 3}, 1e-5);
  }
  struct F32 {
    std::vector<double> a, b;
    double z;
  };
  for (const F32& f : std::vector<F32>{{{1, 1, 1}, {2, 2}, 0.5},
                                       {{1.5, 2, 3}, {4, 5}, 1.0},
                                       {{-2, 3, 4}, {1, 2}, 1.0},
                                       {{-3, 4.5, 2.5}, {0.5, 1.5}, 1.0},
                                       {{0.3, 0.6, 1.2}, {2.1, 1.7}, -0.6}}) {
    Call c{OP_HYPERGEOMETRIC_3F2, {f.a, f.b, {f.z}}, {}, 1, true};
    const std::string tag = "hypergeometric_3F2 a0 " + std::to_string(f.a[0]) +
                            " z " + std::to_string(f.z);
    check_oracle(
        tag, c,
        [](std::vector<VarVec>& xs) {
          return std::vector<var>{
              stan::math::hypergeometric_3F2(xs[0], xs[1], xs[2](0))};
        },
        1e-13);
  }
  for (const F32& f : std::vector<F32>{{{1, 2}, {3}, 0.4},
                                       {{1, 2, 3}, {4, 5}, 0.3},
                                       {{0.5}, {1.5, 2.5}, -1.2}}) {
    Call c{OP_HYPERGEOMETRIC_PFQ, {f.a, f.b, {f.z}}, {}, 1, true};
    const std::string tag =
        "hypergeometric_pFq p " + std::to_string(f.a.size());
    check_oracle(
        tag, c,
        [](std::vector<VarVec>& xs) {
          return std::vector<var>{
              stan::math::hypergeometric_pFq(xs[0], xs[1], xs[2](0))};
        },
        0.0);
    check_fd(tag, c, {0, 1, 2}, 1e-5);
  }
}

// On Clang, the pure-double reverse sweeps match Stan Math's var tape
// bitwise. On other compilers (GCC/MinGW), unsequenced binary var operators
// in Stan Math headers (trigamma.hpp, wiener_lpdf.hpp) can push operands in
// the opposite order, summing the same partials in reverse and shifting the
// rounded result by ~1 ULP of the accumulated magnitude (which can look larger
// in raw ULPs when kBase cancels against the adjoint near zero).
void expect_adj_match(const std::string& label, double got, double want) {
#if defined(__clang__)
  expect_eq_or_both_nan(label, got, want);
#else
  if (!std::isfinite(got) || !std::isfinite(want)) {
    expect_eq_or_both_nan(label, got, want);
    return;
  }
  const double scale =
      std::abs(kBase) + std::max(std::abs(got - kBase), std::abs(want - kBase));
  const double tol = 4.0 * std::numeric_limits<double>::epsilon() * scale;
  if (!(std::abs(got - want) <= tol)) {
    report_mismatch(label, got, want, "operand-order tolerance");
  }
#endif
}

// ---- trigamma ---------------------------------------------------------------
void test_trigamma() {
  using stanli::OP_TRIGAMMA;
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> xs{1e-5, 1e-4,  2e-4,   0.3,   1.0,  2.5,  4.999,
                         5.0,  7.0,   30.0,   1e3,   1e8,  -0.5, -1.7,
                         -2.3, -1e-3, -7.25,  -0.99, 0.0,  -2.0, kNaN,
                         inf,  -inf,  0.0001, 3.75,  12.5, 0.05, 1e-9};
  std::mt19937_64 rng(11);
  std::uniform_real_distribution<double> u(-12.0, 12.0);
  for (int i = 0; i < 400; ++i) xs.push_back(u(rng));
  uint64_t worst = 0;
  const auto oracle = [](double x, double g) {
    stan::math::nested_rev_autodiff nested;
    var a = x;
    var y = stan::math::trigamma(a);
    var s = y * g;
    stan::math::grad(s.vi_);
    return a.adj();
  };
  // One lane at a time (out_adj), then all lanes together (out_adj_vec).
  for (double x : xs) {
    const double g = 0.375;
    Call c{OP_TRIGAMMA, {{x}}, {}, 1, true};
    const Run r = run_kernel(c, {g}, {true});
    const double want = kBase + oracle(x, g);
    if (!(std::isnan(r.adj[0][0]) && std::isnan(want)))
      worst = std::max(worst, ulp_distance(r.adj[0][0], want));
    expect_adj_match("trigamma adj x=" + std::to_string(x), r.adj[0][0], want);
    expect_eq_or_both_nan("trigamma value x=" + std::to_string(x), r.out[0],
                          stan::math::trigamma(x));
  }
  {
    const std::vector<double> seed = random_vec((int64_t)xs.size(), 12, 3.0);
    Call c{OP_TRIGAMMA, {xs}, {}, (int64_t)xs.size()};
    const Run r = run_kernel(c, seed, {true});
    for (size_t i = 0; i < xs.size(); ++i)
      expect_adj_match("trigamma lanes x=" + std::to_string(xs[i]), r.adj[0][i],
                       kBase + oracle(xs[i], seed[i]));
  }
  std::printf("trigamma: worst %llu ulp against the tape\n",
              (unsigned long long)worst);
  // Against central differences of trigamma itself, away from the integers,
  // where the recurrence takes one step more or fewer and Stan Math's value
  // jumps by its truncation error.
  for (double x : {0.3, 1.3, 2.5, 6.0, -0.5, -2.3}) {
    Call c{OP_TRIGAMMA, {{x}}, {}, 1, true};
    check_fd("trigamma x=" + std::to_string(x), c, {0}, 1e-6, 1e-6);
  }
}

// ---- wiener_lpdf fallback ---------------------------------------------------
// The cases where the classic density leaves its double path: an edge of the
// domain, a subnormal series, a non-finite seed. Vectors with a spread
// length-1 argument share one var on the tape.
void test_wiener_fallback() {
  using stanli::DensityMode;
  using stanli::OP_WIENER_LPDF;
  struct Case {
    const char* name;
    std::vector<std::vector<double>> args;
    double seed;
  };
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<Case> cases{
      {"beta 0 spread", {{1.45, 1.2, 0.9}, {1.15}, {0.15}, {0.0}, {0.05}}, 1.0},
      {"beta 1 vector",
       {{1.45, 1.2}, {1.15, 0.8}, {0.15}, {1.0, 0.4}, {0.3}},
       0.7},
      {"y inf", {{inf}, {1.15}, {0.15}, {0.4}, {0.05}}, 1.0},
      {"subnormal sum spread",
       {{1 + 1.0 / 5760, 1 + 1.0 / 5000}, {1}, {1}, {0.5}, {0.0}},
       1.0},
      {"seed inf", {{1.45, 1.3}, {1.15}, {0.15}, {0.4}, {0.05, -0.2}}, inf},
      {"seed nan", {{1.45}, {1.15}, {0.15}, {0.4}, {0.05}}, kNaN},
      {"small x", {{0.2 + 1e-5 * 1.69}, {1.3}, {0.2}, {1e-7}, {4.0}}, 1.0},
      {"large x", {{0.2 + 100 * 1.69}, {1.3}, {0.2}, {1 - 1e-7}, {-4.0}}, 2.0},
  };
  for (const Case& cs : cases) {
    int64_t n = 1;
    for (const auto& a : cs.args)
      if (a.size() != 1) n = (int64_t)a.size();
    Call c{OP_WIENER_LPDF,
           cs.args,
           {},
           1,
           true,
           DensityMode::all_active(5).byte()};
    const Run got = run_kernel(c, {cs.seed}, std::vector<bool>(5, true));
    stan::math::nested_rev_autodiff nested;
    var lp;
    std::vector<var> scal;
    std::vector<VarVec> vecs(5);
    if (n == 1) {
      for (int k = 0; k < 5; ++k) scal.emplace_back(cs.args[k][0]);
      lp = stan::math::wiener_lpdf<false>(scal[0], scal[1], scal[2], scal[3],
                                          scal[4]);
    } else {
      for (int k = 0; k < 5; ++k) {
        vecs[k].resize(n);
        if (cs.args[k].size() == 1)
          vecs[k].setConstant(var(cs.args[k][0]));
        else
          for (int64_t i = 0; i < n; ++i) vecs[k](i) = cs.args[k][i];
      }
      lp = stan::math::wiener_lpdf<false>(vecs[0], vecs[1], vecs[2], vecs[3],
                                          vecs[4]);
    }
    var seeded = lp * cs.seed;
    stan::math::grad(seeded.vi_);
    const std::string tag = std::string("wiener fallback ") + cs.name;
    expect_eq_or_both_nan(tag + " value", got.out[0], lp.val());
    const bool boundary_beta =
        std::any_of(cs.args[3].begin(), cs.args[3].end(),
                    [](double b) { return b == 0.0 || b == 1.0; });
    for (int k = 0; k < 5; ++k)
      for (size_t i = 0; i < cs.args[k].size(); ++i) {
        const double g = got.adj[k][i];
        const double a = n == 1                   ? scal[k].adj()
                         : cs.args[k].size() == 1 ? vecs[k](0).adj()
                                                  : vecs[k](i).adj();
        const double want = kBase + a;
        const std::string what =
            tag + " adj " + std::to_string(k) + "." + std::to_string(i);
        // Non-finite seed: analytic partials return +-inf instead of the
        // dead term-count node's 0 * inf = NaN tape artifact.
        if (std::isinf(cs.seed)) {
          if (!std::isfinite(g)) continue;
        }
        // Boundary beta == 0 or 1 has zero true density (lp = -inf); the
        // series sum is pure floating-point noise or 0 (d/d(delta) stays
        // exact within rounding).
        if (boundary_beta) {
          const double tol = k < 4 ? 1e-5 : 1e-12;
          if ((k < 4 && (std::isnan(g) || std::isinf(want))) ||
              (std::isfinite(g) && std::isfinite(want) &&
               std::abs(g - want) <= tol * (1.0 + std::abs(want))))
            continue;
        }
        expect_adj_match(what, g, want);
      }
  }
}

}  // namespace

int main() {
  test_ginv();
  test_matrix_exp();
  test_spectral();
  test_qr();
  test_special();
  test_trigamma();
  test_wiener_fallback();
  return finish("test_novar_p1");
}
