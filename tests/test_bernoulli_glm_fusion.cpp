// fuse_bernoulli_glm and OP_BERNOULLI_LOGIT_GLM_FUSED against the unfused
// graph: the ADD, GATHER and MUL ops that build alpha followed by Stan Math's
// bernoulli_logit_glm_lpmf. The fused kernel computes exp and log1p with
// its own functions and sums lp with compensation, so values are compared
// to a relative 1e-13, not bitwise. Rejections must carry the same message.
#include "expect.hpp"
#include <stanli/bernoulli_glm_fusion.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/program.hpp>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

struct Case {
  std::string name;
  bool gather = true;
  bool unit_scale = false;  // alpha = base + r[J], no MUL
  bool z_vector = false;
  bool z_active = false;
  bool intercept = true;  // base = zeros + Intercept
  double scale = 1.0;     // multiplies X and beta: large for |eta| > 20
  int bad_y = -1;         // row whose outcome is set to 2
  double beta0 = 0.0;     // overrides beta[0] when non-zero
};

struct Built {
  Graph g;
  int n_params = 0;
};

constexpr int N = 97, K = 3, G = 7;

Built build(const Case& c, bool extra_use = false) {
  Built b;
  Graph& g = b.g;
  std::vector<int> idata;
  for (int n = 0; n < N; ++n)
    idata.push_back(c.bad_y == n ? 2 : (n * 7 + 3) % 5 < 2);
  append_glm_layout(idata, N, K, 0);
  const int X = g.add_slot(N * K, false);
  const int beta = g.add_slot(K, true);
  const int icpt = g.add_slot(1, true);
  const int r = c.gather ? g.add_slot(G, true) : -1;
  const int Z = c.gather && !c.unit_scale
                    ? g.add_slot(c.z_vector ? N : 1, c.z_active)
                    : -1;
  const int zeros = g.add_slot(N, false);
  b.n_params = K + 1 + (c.gather ? G : 0) +
               (Z >= 0 && c.z_active ? (c.z_vector ? N : 1) : 0);
  int alpha = icpt;
  if (c.gather) {
    const int base = g.add_slot(N, false);
    g.add_op(OP_ADD, {zeros, icpt}, base);
    std::vector<int> J;
    for (int n = 0; n < N; ++n) J.push_back((n * 5 + n / 3) % G);
    const int gathered = g.add_slot(N, false);
    g.add_op(OP_GATHER, {r}, gathered, J);
    int term = gathered;
    if (!c.unit_scale) {
      term = g.add_slot(N, false);
      g.add_op(OP_MUL, {gathered, Z}, term);
    }
    alpha = g.add_slot(N, false);
    g.add_op(OP_ADD, {base, term}, alpha);
  }
  const int lp = g.add_slot(1, false);
  const int op =
      g.add_op(OP_BERNOULLI_LOGIT_GLM_LPMF, {X, alpha, beta}, lp, idata);
  g.ops[(size_t)op].variant = DensityMode{0x06u, false, false}.byte();
  int result = lp;
  if (extra_use) {
    // Another reader of alpha: the chain is no longer private.
    const int s = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {alpha}, s);
    result = g.add_slot(1, false);
    g.add_op(OP_ADD, {lp, s}, result);
  }
  g.result_slot = result;
  return b;
}

struct Run {
  double lp = 0;
  std::vector<double> grad;
  std::string error;
};

Run run(const Case& c, Graph g, int n_params) {
  Run out;
  Executor ex(std::move(g));
  // Slots in creation order: X, beta, icpt, [r], [Z], zeros.
  double* X = ex.value_ptr(0);
  for (int k = 0; k < K; ++k)
    for (int n = 0; n < N; ++n)
      X[k * N + n] = c.scale * std::sin(0.37 * n + 1.3 * k + 0.2);
  int zeros = 3;
  if (c.gather) {
    zeros = 4;
    if (!c.unit_scale) {
      const int z = 4;
      double* Zp = c.z_active ? ex.param_ptr(z) : ex.value_ptr(z);
      const int len = c.z_vector ? N : 1;
      for (int n = 0; n < len; ++n) Zp[n] = len == 1 ? 1.0 : 0.5 + 0.01 * n;
      zeros = 5;
    }
  }
  std::fill_n(ex.value_ptr(zeros), N, 0.0);
  double* p = ex.params_data();
  for (int i = 0; i < n_params; ++i)
    p[i] = c.scale * (0.3 * std::cos(1.7 * i + 0.4));
  if (c.beta0 != 0.0) p[0] = c.beta0;
  out.grad.assign((size_t)n_params, 0.0);
  try {
    out.lp = ex.gradient(out.grad.data());
  } catch (const std::exception& e) {
    out.error = e.what();
  }
  return out;
}

int count(const Graph& g, uint16_t opcode) {
  int k = 0;
  for (const Op& op : g.ops) k += op.opcode == opcode;
  return k;
}

void check(const Case& c) {
  Built plain = build(c);
  Built fused = build(c);
  const int replaced = fuse_bernoulli_glm(fused.g, {});
  expect_true(c.name + ": one op fused", replaced == 1);
  expect_true(c.name + ": chain removed",
              count(fused.g, OP_BERNOULLI_LOGIT_GLM_LPMF) == 0 &&
                  count(fused.g, OP_GATHER) == 0 &&
                  count(fused.g, OP_ADD) == 0 && count(fused.g, OP_MUL) == 0);
  const Run a = run(c, std::move(plain.g), plain.n_params);
  const Run b = run(c, std::move(fused.g), fused.n_params);
  if (!a.error.empty() || !b.error.empty()) {
    expect_true(c.name + ": same rejection (" + a.error + " | " + b.error + ")",
                a.error == b.error && !a.error.empty());
    return;
  }
  const auto close = [](double x, double y) {
    return std::abs(x - y) <= 1e-13 * std::max(1.0, std::abs(y));
  };
  expect_true(
      c.name + ": lp " + std::to_string(a.lp) + " vs " + std::to_string(b.lp),
      close(b.lp, a.lp));
  double worst = 0;
  for (size_t i = 0; i < a.grad.size(); ++i)
    if (!close(b.grad[i], a.grad[i]))
      worst = std::max(worst, std::abs(b.grad[i] - a.grad[i]));
  expect_true(c.name + ": gradient (worst " + std::to_string(worst) + ")",
              worst == 0);
}

}  // namespace

int main() {
  check({"intercept + r[J] * Z, scalar Z"});
  check({"vector Z, data", true, false, true, false});
  check({"vector Z, parameter", true, false, true, true});
  check({"scalar Z, parameter", true, false, false, true});
  check({"r[J] alone", true, true});
  check({"no gather, scalar alpha", false});
  check({"|eta| beyond 20", true, false, false, false, true, 9.0});
  {
    Case c{"outcome out of range"};
    c.bad_y = 11;
    check(c);
  }
  {
    Case c{"infinite beta"};
    c.beta0 = INFINITY;
    check(c);
  }
  {
    // alpha read by another op: refuse to fuse the chain, keep the GLM.
    Built g = build({"shared"}, true);
    fuse_bernoulli_glm(g.g, {});
    expect_true("shared alpha: chain kept",
                count(g.g, OP_GATHER) == 1 && count(g.g, OP_MUL) == 1);
  }
  return finish("test_bernoulli_glm_fusion");
}
