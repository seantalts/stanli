// The densities that reduce through var arithmetic run one nested tape in the
// forward and another in the backward. When preparation proves that an op's
// output reaches the target through plain additions (Op::unit_seed), the
// forward grads its own tape with a seed of 1 and the backward adds the kept
// adjoints if out_adj is exactly 1; any other seed replays. These tests pin
//  - the fast path against the replay, bit for bit, for every converted
//    opcode, over seeds, activity masks, disconnected and aliased adjoints,
//    and adjoints that already hold values (including -0.0);
//  - that the fast path really uses the forward's adjoints, and that every
//    other seed, a forward outside Executor::gradient() (values-only,
//    no-reverse, or plain) and a rejected forward replay;
//  - the same rejections and messages with and without the mark;
//  - Stan Math's own gradient for the densities that the target models use;
//  - the preparation proof (mark_unit_seed_ops) on hand-built graphs, and an
//    executor gradient with and without the mark.
#include "density_ops.hpp"
#include "expect.hpp"
#include "graph_helpers.hpp"

#include <stanli/graph.hpp>
#include <stanli/optable.hpp>
#include <stanli/target_sums.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace stanli;
using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using Vals = std::vector<std::vector<double>>;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

void expect_bits(const std::string& what, double got, double want) {
  if (!same_bits(got, want)) {
    ++failures;
    uint64_t g, w;
    std::memcpy(&g, &got, sizeof g);
    std::memcpy(&w, &want, sizeof w);
    std::printf("FAIL %-48s got %.17g [%016llx] want %.17g [%016llx]\n",
                what.c_str(), got, (unsigned long long)g, want,
                (unsigned long long)w);
  }
}

std::vector<double> flat(const MatD& m) {
  return std::vector<double>(m.data(), m.data() + m.size());
}
MatD spd(int n, double shift) {
  MatD a(n, n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      a(i, j) = std::sin(0.37 * (i + 1) * (j + 2) + shift);
  MatD s = a * a.transpose();
  s.diagonal().array() += n;
  // Exactly symmetric, as check_symmetric and the LDLT expect.
  return (0.5 * (s + s.transpose())).eval();
}
MatD chol(const MatD& s) { return s.llt().matrixL(); }
MatD corr_chol(int n, double shift) {
  MatD l = MatD::Zero(n, n);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j)
      l(i, j) = j == i ? 1.5 + 0.1 * i : 0.4 * std::cos(0.7 * i + j + shift);
    l.row(i) /= l.row(i).norm();
  }
  return l;
}
std::vector<double> wave(int n, double shift, double scale = 1.0) {
  std::vector<double> v((size_t)n);
  for (int i = 0; i < n; ++i)
    v[(size_t)i] = scale * std::sin(0.53 * (i + 1) + shift) + 0.05 * i;
  return v;
}

struct Case {
  std::string name;
  uint16_t opcode;
  Vals in;
  std::vector<int> idata;
  uint8_t variant;
  int nargs;
};

struct Run {
  double value = kNaN;
  Vals adj;
  std::string error;
  double ready = kNaN;
};

struct Options {
  bool unit = false;
  double seed = 1.0;
  std::vector<bool> connect;  // empty: every argument
  Vals adj0;                  // empty: zeros
  int alias_a = -1, alias_b = -1;
  bool values_only = false;
  bool no_reverse = false;
  bool gradient = true;  // EvalState::unit_reverse_follows, as gradient()
  // Changes the inputs between the sweeps: a backward that replays sees the
  // new values, one that adds the forward's adjoints does not.
  bool mutate = false;
  double stale_ready = 1.0;  // scratch[0] before the forward
};

Run run(const Case& c, const Options& o) {
  const Kernel* kernel = find_kernel(c.opcode);
  if (!kernel) throw std::runtime_error("kernel missing: " + c.name);
  // Size scratch through the registered callback, from a marked or unmarked
  // op, as the executor does.
  Op op;
  op.opcode = c.opcode;
  op.variant = c.variant;
  op.n_in = (int)c.in.size();
  op.unit_seed = o.unit ? 1 : 0;
  std::vector<Slot> slots(c.in.size() + 1);
  for (size_t k = 0; k < c.in.size(); ++k) {
    op.in[k] = (int)k;
    slots[k].len = (int64_t)c.in[k].size();
  }
  op.out = (int)c.in.size();
  slots.back().len = 1;
  const int64_t need =
      kernel->scratch_size ? kernel->scratch_size(op, slots.data()) : 0;
  check(o.unit ? need > 0 : need == 0, c.name + " scratch size follows mark");
  std::vector<double> scratch((size_t)std::max<int64_t>(need, 1), kNaN);
  scratch[0] = o.stale_ready;

  Vals in = c.in;
  Run r;
  r.adj = o.adj0.empty() ? Vals() : o.adj0;
  if (r.adj.empty())
    for (const auto& v : c.in) r.adj.emplace_back(v.size(), 0.0);
  EvalState state;
  state.values_only = o.values_only;
  state.no_reverse = o.no_reverse;
  state.unit_reverse_follows = o.gradient;
  KernelCtx ctx;
  ctx.n_in = (int)in.size();
  for (size_t k = 0; k < in.size(); ++k)
    ctx.in[k] = Desc{in[k].data(), (int64_t)in[k].size()};
  if (o.alias_a >= 0) ctx.in[o.alias_b].data = in[(size_t)o.alias_a].data();
  ctx.out = Desc{&r.value, 1};
  ctx.variant = c.variant;
  ctx.unit_seed = op.unit_seed;
  ctx.scratch = scratch.data();
  ctx.idata = c.idata.empty() ? nullptr : c.idata.data();
  ctx.n_idata = (int64_t)c.idata.size();
  ctx.eval_state = &state;
  for (size_t k = 0; k < in.size(); ++k) {
    const bool on = o.connect.empty() || o.connect[k];
    ctx.in_adj[k] = Desc{on ? r.adj[k].data() : nullptr, (int64_t)in[k].size()};
  }
  if (o.alias_a >= 0) ctx.in_adj[o.alias_b].data = ctx.in_adj[o.alias_a].data;
  try {
    kernel->forward(ctx);
  } catch (const std::exception& e) {
    r.error = e.what();
    r.ready = scratch[0];
    return r;
  }
  r.ready = scratch[0];
  if (o.mutate)
    for (auto& v : in)
      for (double& x : v) x *= 1.0 + 0x1p-20;
  ctx.out_adj = o.seed;
  // The replay reads eval_state too; a backward always follows a full
  // forward in the executor.
  state.values_only = false;
  state.no_reverse = false;
  state.unit_reverse_follows = false;
  try {
    kernel->backward(ctx);
  } catch (const std::exception& e) {
    r.error = std::string("backward: ") + e.what();
  }
  return r;
}

void same(const std::string& tag, const Run& got, const Run& want) {
  check(got.error == want.error,
        tag + " error [" + got.error + "] vs [" + want.error + "]");
  expect_bits(tag + " value", got.value, want.value);
  for (size_t k = 0; k < want.adj.size(); ++k)
    for (size_t i = 0; i < want.adj[k].size(); ++i)
      expect_bits(
          tag + " adj[" + std::to_string(k) + "][" + std::to_string(i) + "]",
          got.adj[k][i], want.adj[k][i]);
}

const double kSeeds[] = {
    1.0, 0.0, -0.0, 2.0, -1.0, 0.5, kNaN, kInf, std::nextafter(1.0, 2.0)};

std::string seed_name(double s) {
  char buf[48];
  std::snprintf(buf, sizeof buf, "seed=%a", s);
  return buf;
}

// Every comparison for one case and its activity variant.
void compare(const Case& c) {
  for (double seed : kSeeds) {
    const std::string tag = c.name + " " + seed_name(seed);
    Options replay, fast;
    replay.seed = fast.seed = seed;
    fast.unit = true;
    const Run a = run(c, replay), b = run(c, fast);
    same(tag, b, a);
    check(b.ready == 1.0, tag + " forward kept the adjoints");
    // Mutating the inputs between the sweeps shows which path ran: the
    // fast path ignores the change only for a seed of exactly 1.
    replay.mutate = fast.mutate = true;
    const Run am = run(c, replay), bm = run(c, fast);
    if (seed == 1.0)
      same(tag + " fast path used", bm, a);
    else
      same(tag + " replayed", bm, am);
  }
  // Adjoints that already hold values, -0.0 among them, and each pattern of
  // disconnected arguments.
  Vals pre;
  for (size_t k = 0; k < c.in.size(); ++k) {
    std::vector<double> v(c.in[k].size());
    for (size_t i = 0; i < v.size(); ++i)
      v[i] = i % 3 == 0 ? -0.0 : (i % 3 == 1 ? 0.0 : 0.25 * (double)(i + k));
    pre.push_back(v);
  }
  const size_t n = c.in.size();
  for (unsigned mask = 0; mask < (1u << n); ++mask) {
    Options replay, fast;
    fast.unit = true;
    replay.adj0 = fast.adj0 = pre;
    for (size_t k = 0; k < n; ++k)
      replay.connect.push_back(((mask >> k) & 1u) != 0);
    fast.connect = replay.connect;
    same(c.name + " connect=" + std::to_string(mask), run(c, fast),
         run(c, replay));
  }
  // A values-only forward, or one that no reverse follows, keeps nothing,
  // so the backward replays.
  const char* const forwards[] = {" values_only", " no_reverse",
                                  " plain forward"};
  for (int which = 0; which < 3; ++which) {
    Options replay, fast;
    fast.unit = true;
    if (which == 0) fast.values_only = true;
    if (which == 1) fast.no_reverse = true;
    if (which == 2) fast.gradient = false;
    replay.mutate = fast.mutate = true;
    const Run b = run(c, fast);
    check(b.ready == 0.0, c.name + forwards[which] + " forward kept nothing");
    same(c.name + forwards[which] + " replays", b, run(c, replay));
  }
}

// Same argument twice: the adjoints add in tail_scatter's order.
void compare_alias(const Case& c, int a, int b) {
  for (double seed : {1.0, 2.0}) {
    Options replay, fast;
    replay.seed = fast.seed = seed;
    fast.unit = true;
    replay.alias_a = fast.alias_a = a;
    replay.alias_b = fast.alias_b = b;
    same(c.name + " alias " + std::to_string(a) + "=" + std::to_string(b) +
             " " + seed_name(seed),
         run(c, fast), run(c, replay));
  }
}

// A rejected forward throws the same message, and leaves no adjoints.
void compare_reject(const Case& c) {
  Options replay, fast;
  fast.unit = true;
  const Run a = run(c, replay), b = run(c, fast);
  check(!a.error.empty(), c.name + " rejects");
  check(a.error == b.error,
        c.name + " same rejection [" + b.error + "] vs [" + a.error + "]");
  check(b.ready == 0.0, c.name + " rejected forward kept nothing");
}

uint8_t mode(unsigned active, bool propto) {
  DensityMode m;
  m.active = (uint8_t)active;
  m.propto = propto;
  return m.byte();
}

std::vector<Case> cases() {
  std::vector<Case> out;
  const int K = 3;
  const MatD S = spd(K, 0.2), W = spd(K, 1.1);
  const std::vector<int> mvt = testutil::vectorized_idata({}, K, {1, 1}, 0);
  const std::vector<int> mvt_array =
      testutil::vectorized_idata({}, K, {2, 1}, 1);
  const std::vector<double> y = wave(K, 0.3), mu = wave(K, 1.7, 0.5);
  std::vector<double> y2 = y;
  for (double v : wave(K, 2.9)) y2.push_back(v);
  for (unsigned active : {0xfu, 0xeu, 0x5u, 0x8u})
    for (bool propto : {false, true}) {
      const std::string tag =
          "[" + std::to_string(active) + (propto ? " propto]" : "]");
      out.push_back({"multi_student_t" + tag,
                     OP_MULTI_STUDENT_T_LPDF,
                     {y, {4.5}, mu, flat(S)},
                     mvt,
                     mode(active, propto),
                     4});
      out.push_back({"multi_student_t_cholesky" + tag,
                     OP_MULTI_STUDENT_T_CHOL_LPDF,
                     {y, {4.5}, mu, flat(chol(S))},
                     mvt,
                     mode(active, propto),
                     4});
    }
  out.push_back({"multi_student_t array",
                 OP_MULTI_STUDENT_T_LPDF,
                 {y2, {6.0}, mu, flat(S)},
                 mvt_array,
                 mode(0xf, false),
                 4});
  for (unsigned active : {0x7u, 0x1u, 0x4u, 0x6u})
    for (bool propto : {false, true})
      out.push_back({"multi_normal_prec[" + std::to_string(active) +
                         (propto ? " propto]" : "]"),
                     OP_MULTI_NORMAL_PREC_LPDF,
                     {y, mu, flat(S)},
                     mvt,
                     mode(active, propto),
                     3});
  out.push_back({"multi_normal_prec array",
                 OP_MULTI_NORMAL_PREC_LPDF,
                 {y2, mu, flat(S)},
                 mvt_array,
                 mode(0x7, false),
                 3});
  const std::vector<int> k_idata{K};
  const struct {
    const char* name;
    uint16_t opcode;
    bool chol;
  } wisharts[] = {{"wishart", OP_WISHART_LPDF, false},
                  {"inv_wishart", OP_INV_WISHART_LPDF, false},
                  {"wishart_cholesky", OP_WISHART_CHOL_LPDF, true},
                  {"inv_wishart_cholesky", OP_INV_WISHART_CHOL_LPDF, true}};
  for (const auto& w : wisharts)
    for (unsigned active : {0x7u, 0x1u, 0x5u, 0x2u})
      for (bool propto : {false, true})
        out.push_back({std::string(w.name) + "[" + std::to_string(active) +
                           (propto ? " propto]" : "]"),
                       w.opcode,
                       {flat(w.chol ? chol(W) : W),
                        {K + 1.5},
                        flat(w.chol ? chol(S) : S)},
                       k_idata,
                       mode(active, propto),
                       3});
  const int N = 4;
  const MatD Sn = spd(N, 0.6);
  MatD ygp(K, N);
  for (int j = 0; j < N; ++j)
    for (int i = 0; i < K; ++i) ygp(i, j) = std::cos(0.3 * i + 0.7 * j);
  const std::vector<double> wgp{0.7, 1.3, 2.1};
  for (unsigned active : {0x7u, 0x1u, 0x6u})
    for (bool propto : {false, true}) {
      const std::string tag =
          "[" + std::to_string(active) + (propto ? " propto]" : "]");
      out.push_back({"multi_gp" + tag,
                     OP_MULTI_GP_LPDF,
                     {flat(ygp), flat(Sn), wgp},
                     {K, N},
                     mode(active, propto),
                     3});
      out.push_back({"multi_gp_cholesky" + tag,
                     OP_MULTI_GP_CHOL_LPDF,
                     {flat(ygp), flat(chol(Sn)), wgp},
                     {K, N},
                     mode(active, propto),
                     3});
    }
  for (bool propto : {false, true})
    out.push_back(
        {std::string("dirichlet_multinomial") + (propto ? "[propto]" : ""),
         OP_DIRICHLET_MULTINOMIAL_LPMF,
         {{0.8, 1.9, 2.6, 0.4}},
         {3, 0, 5, 1},
         mode(0x1, propto),
         1});
  for (unsigned active : {0xfu, 0x1u, 0x8u})
    for (bool propto : {false, true})
      out.push_back(
          {"lkj_cov[" + std::to_string(active) + (propto ? " propto]" : "]"),
           OP_LKJ_COV_LPDF,
           {flat(S), wave(K, 0.1, 0.2), wave(K, 0.9, 0.3), {1.7}},
           k_idata,
           mode(active, propto),
           4});
  const MatD Lc = corr_chol(K, 0.4);
  const MatD Rc = Lc * Lc.transpose();
  for (unsigned active : {0x3u, 0x1u, 0x2u})
    for (bool propto : {false, true}) {
      const std::string tag =
          "[" + std::to_string(active) + (propto ? " propto]" : "]");
      out.push_back({"lkj_corr_cholesky" + tag,
                     OP_LKJ_CORR_CHOL_LPDF,
                     {flat(Lc), {2.5}},
                     k_idata,
                     mode(active, propto),
                     2});
      out.push_back({"lkj_corr" + tag,
                     OP_LKJ_CORR_LPDF,
                     {flat(Rc), {2.5}},
                     k_idata,
                     mode(active, propto),
                     2});
    }
  out.push_back({"von_mises_cdf",
                 OP_VON_MISES_CDF,
                 {{0.4, -1.1, 2.0}, {0.3}, {1.6}},
                 {},
                 0,
                 3});
  out.push_back({"von_mises_lcdf",
                 OP_VON_MISES_LCDF,
                 {{0.4, -1.1, 2.0}, {0.3, 0.1, -0.2}, {1.6}},
                 {},
                 0,
                 3});
  out.push_back(
      {"von_mises_lccdf", OP_VON_MISES_LCCDF, {{0.4}, {0.3}, {1.6}}, {}, 0, 3});
  out.push_back({"neg_binomial_2_lcdf",
                 OP_NEG_BINOMIAL_2_LCDF,
                 {{2.5, 4.0, 1.5}, {3.2}},
                 {1, 4, 2},
                 0,
                 2});
  out.push_back({"neg_binomial_2_lccdf",
                 OP_NEG_BINOMIAL_2_LCCDF,
                 {{2.5}, {3.2}},
                 {3},
                 0,
                 2});
  return out;
}

// Stan Math's own gradient, every argument a var: the bits that the
// fast path must give for a seed of 1.
void stan_math_oracle() {
  using stan::math::var;
  const int K = 3;
  const MatD S = spd(K, 0.2);
  const std::vector<double> y = wave(K, 0.3), mu = wave(K, 1.7, 0.5);
  const std::vector<int> mvt = testutil::vectorized_idata({}, K, {1, 1}, 0);
  {
    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<var, -1, 1> yv(K), muv(K);
    Eigen::Matrix<var, -1, -1> Sv(K, K);
    for (int i = 0; i < K; ++i) yv(i) = y[(size_t)i], muv(i) = mu[(size_t)i];
    for (int i = 0; i < K * K; ++i) Sv.data()[i] = S.data()[i];
    var nu = 4.5;
    var lp = stan::math::multi_student_t_lpdf<false>(yv, nu, muv, Sv);
    lp.grad();
    Options fast;
    fast.unit = true;
    const Run r = run({"mst oracle",
                       OP_MULTI_STUDENT_T_LPDF,
                       {y, {4.5}, mu, flat(S)},
                       mvt,
                       mode(0xf, false),
                       4},
                      fast);
    check(r.ready == 1.0, "mst oracle took the fast path");
    expect_bits("mst oracle value", r.value, lp.val());
    for (int i = 0; i < K; ++i) {
      expect_bits("mst oracle dy", r.adj[0][(size_t)i], yv(i).adj());
      expect_bits("mst oracle dmu", r.adj[2][(size_t)i], muv(i).adj());
    }
    expect_bits("mst oracle dnu", r.adj[1][0], nu.adj());
    for (int i = 0; i < K * K; ++i)
      expect_bits("mst oracle dSigma", r.adj[3][(size_t)i], Sv.data()[i].adj());
  }
  {
    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<var, -1, 1> yv(K), muv(K);
    Eigen::Matrix<var, -1, -1> Ov(K, K);
    for (int i = 0; i < K; ++i) yv(i) = y[(size_t)i], muv(i) = mu[(size_t)i];
    for (int i = 0; i < K * K; ++i) Ov.data()[i] = S.data()[i];
    var lp = stan::math::multi_normal_prec_lpdf<false>(yv, muv, Ov);
    lp.grad();
    Options fast;
    fast.unit = true;
    const Run r = run({"mnprec oracle",
                       OP_MULTI_NORMAL_PREC_LPDF,
                       {y, mu, flat(S)},
                       mvt,
                       mode(0x7, false),
                       3},
                      fast);
    check(r.ready == 1.0, "mnprec oracle took the fast path");
    expect_bits("mnprec oracle value", r.value, lp.val());
    for (int i = 0; i < K; ++i) {
      expect_bits("mnprec oracle dy", r.adj[0][(size_t)i], yv(i).adj());
      expect_bits("mnprec oracle dmu", r.adj[1][(size_t)i], muv(i).adj());
    }
    for (int i = 0; i < K * K; ++i)
      expect_bits("mnprec oracle dOmega", r.adj[2][(size_t)i],
                  Ov.data()[i].adj());
  }
  {
    stan::math::nested_rev_autodiff nested;
    const MatD L = corr_chol(K, 0.4);
    Eigen::Matrix<var, -1, -1> Lv(K, K);
    for (int i = 0; i < K * K; ++i) Lv.data()[i] = L.data()[i];
    var eta = 2.5;
    var lp = stan::math::lkj_corr_cholesky_lpdf<false>(Lv, eta);
    lp.grad();
    Options fast;
    fast.unit = true;
    const Run r = run({"lkj oracle",
                       OP_LKJ_CORR_CHOL_LPDF,
                       {flat(L), {2.5}},
                       {K},
                       mode(0x3, false),
                       2},
                      fast);
    expect_bits("lkj oracle value", r.value, lp.val());
    expect_bits("lkj oracle deta", r.adj[1][0], eta.adj());
    for (int i = 0; i < K * K; ++i)
      expect_bits("lkj oracle dL", r.adj[0][(size_t)i], Lv.data()[i].adj());
  }
}

void rejections() {
  const int K = 3;
  const MatD S = spd(K, 0.2);
  const std::vector<int> mvt = testutil::vectorized_idata({}, K, {1, 1}, 0);
  const std::vector<double> y = wave(K, 0.3), mu = wave(K, 1.7, 0.5);
  MatD asym = S;
  asym(0, 1) += 0.5;
  std::vector<double> nan_y = y;
  nan_y[1] = kNaN;
  compare_reject({"mst nu<0",
                  OP_MULTI_STUDENT_T_LPDF,
                  {y, {-1.0}, mu, flat(S)},
                  mvt,
                  mode(0xf, false),
                  4});
  compare_reject({"mst nu=inf",
                  OP_MULTI_STUDENT_T_LPDF,
                  {y, {kInf}, mu, flat(S)},
                  mvt,
                  mode(0xf, false),
                  4});
  compare_reject({"mst asymmetric",
                  OP_MULTI_STUDENT_T_LPDF,
                  {y, {4.0}, mu, flat(asym)},
                  mvt,
                  mode(0xf, false),
                  4});
  compare_reject({"mst nan y",
                  OP_MULTI_STUDENT_T_LPDF,
                  {nan_y, {4.0}, mu, flat(S)},
                  mvt,
                  mode(0xf, false),
                  4});
  compare_reject({"mnprec asymmetric",
                  OP_MULTI_NORMAL_PREC_LPDF,
                  {y, mu, flat(asym)},
                  mvt,
                  mode(0x7, false),
                  3});
  compare_reject({"wishart nu small",
                  OP_WISHART_LPDF,
                  {flat(S), {1.0}, flat(S)},
                  {K},
                  mode(0x7, false),
                  3});
  compare_reject({"lkj eta<0",
                  OP_LKJ_CORR_CHOL_LPDF,
                  {flat(corr_chol(K, 0.4)), {-1.0}},
                  {K},
                  mode(0x3, false),
                  2});
  compare_reject({"lkj_corr not corr",
                  OP_LKJ_CORR_LPDF,
                  {flat(S), {2.0}},
                  {K},
                  mode(0x3, false),
                  2});
  compare_reject({"dirichlet_multinomial alpha<0",
                  OP_DIRICHLET_MULTINOMIAL_LPMF,
                  {{0.8, -1.0, 2.6}},
                  {3, 0, 5},
                  mode(0x1, false),
                  1});
  compare_reject({"von_mises_cdf kappa<0",
                  OP_VON_MISES_CDF,
                  {{0.4}, {0.3}, {-1.6}},
                  {},
                  0,
                  3});
  // A backward after a rejected forward must not find the earlier
  // evaluation's adjoints: the stale flag is set before this forward.
  Options fast;
  fast.unit = true;
  fast.stale_ready = 1.0;
  const Run r = run({"stale",
                     OP_MULTI_STUDENT_T_LPDF,
                     {y, {-1.0}, mu, flat(S)},
                     mvt,
                     mode(0xf, false),
                     4},
                    fast);
  check(r.ready == 0.0, "rejected forward clears a stale flag");
}

// ---- the preparation proof ----------------------------------------------
struct Proof {
  Graph g;
  int density_op = -1;
  int density = -1;
};

// A scalar density of a parameter, plus a second term, as reduce_terms
// writes it; `shape` rewires the density's use.
Proof proof_graph(const std::function<void(Proof&, int other)>& shape) {
  Proof p;
  const int L = p.g.add_slot(9, false);
  const int eta = p.g.add_slot(1, true);
  p.density = p.g.add_slot(1, false);
  p.density_op = testutil::add_density(p.g, OP_LKJ_CORR_CHOL_LPDF, {L, eta},
                                       p.density, {3});
  const int other = p.g.add_slot(1, false);
  p.g.add_op(OP_NEG, {eta}, other);
  shape(p, other);
  return p;
}

void proof_tests() {
  const auto marked = [](const Proof& p) {
    return p.g.ops[(size_t)p.density_op].unit_seed != 0;
  };
  {
    Proof p = proof_graph([](Proof& p, int other) {
      testutil::reduce_into_result(p.g, {other, p.density});
    });
    check(mark_unit_seed_ops(p.g, {}) > 0 && marked(p),
          "target += d through ADD_N is marked");
  }
  {
    Proof p = proof_graph([](Proof& p, int) { p.g.result_slot = p.density; });
    mark_unit_seed_ops(p.g, {});
    check(marked(p), "the result itself is marked");
  }
  {
    Proof p = proof_graph([](Proof& p, int other) {
      const int s = p.g.add_slot(1, false);
      p.g.add_op(OP_ADD, {other, p.density}, s);
      p.g.result_slot = s;
    });
    mark_unit_seed_ops(p.g, {});
    check(marked(p), "a plain scalar ADD passes the seed");
  }
  {
    Proof p = proof_graph([](Proof& p, int other) {
      const int two = p.g.add_slot(1, false);
      const int w = p.g.add_slot(1, false);
      p.g.add_op(OP_MUL, {two, p.density}, w);
      testutil::reduce_into_result(p.g, {other, w});
    });
    mark_unit_seed_ops(p.g, {});
    check(!marked(p), "target += 2 * d is not marked");
  }
  {
    Proof p = proof_graph([](Proof& p, int other) {
      const int n = p.g.add_slot(1, false);
      p.g.add_op(OP_NEG, {p.density}, n);
      testutil::reduce_into_result(p.g, {other, n});
    });
    mark_unit_seed_ops(p.g, {});
    check(!marked(p), "target += -d is not marked");
  }
  {
    Proof p = proof_graph([](Proof& p, int other) {
      const int s = p.g.add_slot(1, false);
      p.g.add_op(OP_ADD_N, {other, p.density, p.density}, s);
      p.g.result_slot = s;
    });
    mark_unit_seed_ops(p.g, {});
    check(!marked(p), "d added twice is not marked");
  }
  {
    Proof p = proof_graph([](Proof& p, int other) {
      const int e = p.g.add_slot(1, false);
      p.g.add_op(OP_NEG, {p.density}, e);
      testutil::reduce_into_result(p.g, {other, p.density, e});
    });
    mark_unit_seed_ops(p.g, {});
    check(!marked(p), "d also read elsewhere is not marked");
  }
  {
    Proof p = proof_graph([](Proof& p, int other) {
      testutil::reduce_into_result(p.g, {other, p.density});
    });
    mark_unit_seed_ops(p.g, {p.density});
    check(!marked(p), "a root is not marked");
  }
  {
    Proof p = proof_graph([](Proof& p, int other) {
      testutil::reduce_into_result(p.g, {other, p.density});
    });
    p.g.ops[(size_t)p.density_op].primal_source = p.density;
    mark_unit_seed_ops(p.g, {});
    check(!marked(p), "a shared primal is not marked");
  }
  {
    // A weighted sum below a unit sum: the inner terms are not unit.
    Proof p = proof_graph([](Proof& p, int other) {
      const int inner = p.g.add_slot(1, false);
      p.g.add_op(OP_ADD_N, {other, p.density}, inner);
      const int two = p.g.add_slot(1, false);
      const int w = p.g.add_slot(1, false);
      p.g.add_op(OP_MUL, {two, inner}, w);
      p.g.result_slot = w;
    });
    mark_unit_seed_ops(p.g, {});
    check(!marked(p), "a term under a weighted sum is not marked");
  }
  {
    // Marks are recomputed, not accumulated.
    Proof p = proof_graph([](Proof& p, int other) {
      const int n = p.g.add_slot(1, false);
      p.g.add_op(OP_NEG, {p.density}, n);
      testutil::reduce_into_result(p.g, {other, n});
    });
    p.g.ops[(size_t)p.density_op].unit_seed = 1;
    mark_unit_seed_ops(p.g, {});
    check(!marked(p), "a stale mark is cleared");
  }
}

// ---- the executor, marked against unmarked --------------------------------
// target += multi_student_t(y | nu, mu, Sigma), with y, nu and mu parameters
// and Sigma data, plus a second term; optionally weighted by 2.
struct Model {
  Graph g;
  testutil::Fills fills;
};
Model mst_model(bool weighted, bool mark) {
  const int K = 3;
  Model m;
  Graph& g = m.g;
  const int y = g.add_slot(K, true);
  const int nu = g.add_slot(1, true);
  const int mu = g.add_slot(K, true);
  const int sigma = g.add_slot(K * K, false);
  const int lp = g.add_slot(1, false);
  testutil::add_density(g, OP_MULTI_STUDENT_T_LPDF, {y, nu, mu, sigma}, lp,
                        testutil::vectorized_idata({}, K, {1, 1}, 0));
  g.ops.back().variant = mode(0x7, false);
  m.fills.push_back({sigma, flat(spd(K, 0.2))});
  const int other = g.add_slot(1, false);
  g.add_op(OP_NEG, {nu}, other);
  int term = lp;
  if (weighted) {
    const int two = g.add_slot(1, false);
    m.fills.push_back({two, {2.0}});
    term = g.add_slot(1, false);
    g.add_op(OP_MUL, {two, lp}, term);
  }
  testutil::reduce_into_result(g, {other, term});
  if (mark) mark_unit_seed_ops(g, {});
  return m;
}

double param_at(int64_t i) {
  return i == 3 ? 5.5 : 0.3 + 0.7 * std::sin(1.3 * (double)i);
}

void bind_inputs(Executor& e, const testutil::Fills& fills) {
  for (const auto& f : fills) {
    double* p = e.value_ptr(f.first);
    for (size_t j = 0; j < f.second.size(); ++j) p[j] = f.second[j];
  }
  for (int64_t i = 0; i < e.n_params(); ++i) e.params_data()[i] = param_at(i);
}

void executor_tests() {
  for (bool weighted : {false, true}) {
    const std::string tag =
        std::string("executor weighted=") + (weighted ? "1" : "0");
    Model plain = mst_model(weighted, false),
          marked = mst_model(weighted, true);
    check(marked.g.ops[0].unit_seed == (weighted ? 0 : 1), tag + " marking");
    // run_grad also checks that a second gradient repeats the first.
    const std::vector<double> a =
        testutil::run_grad(plain.g, plain.fills, param_at);
    const std::vector<double> b =
        testutil::run_grad(marked.g, marked.fills, param_at);
    check(a.size() == b.size(), tag + " gradient sizes");
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
      expect_bits(tag + " [" + std::to_string(i) + "]", b[i], a[i]);
    // A sweep with another seed replays; a values-only forward before the
    // full one keeps nothing.
    for (double seed : {2.0, -1.0, 0.0, 1.0}) {
      Executor ea(plain.g), eb(marked.g);
      bind_inputs(ea, plain.fills);
      bind_inputs(eb, marked.fills);
      std::vector<double> ga((size_t)ea.n_params()), gb(ga.size());
      expect_bits(tag + " value-only forward", eb.forward_value_only(),
                  ea.forward_value_only());
      expect_bits(tag + " forward", eb.forward(), ea.forward());
      ea.reverse(ga.data(), seed);
      eb.reverse(gb.data(), seed);
      for (size_t i = 0; i < ga.size(); ++i)
        expect_bits(tag + " reverse " + seed_name(seed) + " [" +
                        std::to_string(i) + "]",
                    gb[i], ga[i]);
    }
  }
}

}  // namespace

int main() {
  for (const Case& c : cases()) compare(c);
  {
    const int K = 3;
    const MatD S = spd(K, 0.2);
    const std::vector<double> y = wave(K, 0.3);
    // y and mu are the same slot.
    compare_alias({"mst y=mu",
                   OP_MULTI_STUDENT_T_LPDF,
                   {y, {4.5}, y, flat(S)},
                   testutil::vectorized_idata({}, K, {1, 1}, 0),
                   mode(0xf, false),
                   4},
                  0, 2);
    compare_alias({"mnprec y=mu",
                   OP_MULTI_NORMAL_PREC_LPDF,
                   {y, y, flat(S)},
                   testutil::vectorized_idata({}, K, {1, 1}, 0),
                   mode(0x7, false),
                   3},
                  0, 1);
    compare_alias({"wishart W=S",
                   OP_WISHART_LPDF,
                   {flat(S), {K + 1.5}, flat(S)},
                   {K},
                   mode(0x7, false),
                   3},
                  0, 2);
  }
  stan_math_oracle();
  rejections();
  proof_tests();
  executor_tests();
  return finish("test_unit_seed");
}
