// Observation collapse: likelihood terms that repeat over the data are
// evaluated once per distinct row and weighted. Every rewritten graph is run
// against the graph it came from.
#include "density_ops.hpp"
#include "expect.hpp"
#include "env_helpers.hpp"
#include "graph_helpers.hpp"
#include <stanli/collapse.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/graph.hpp>
#include <stanli/optable.hpp>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace stanli;
using stanli::testutil::Fills;

constexpr int kN = 20;  // enough for a density with a native elementwise form
constexpr int kWide = 64;  // enough for one that pays a recorder call per row

struct Model {
  Graph g;
  Fills fills;
  std::vector<int> terms;
  std::vector<int> roots;
};

// Positive, so the same point serves a scale parameter.
static double fill_at(int64_t i) { return 0.3 + 0.2 * (double)(i % 3); }

template <class FillAt>
static std::vector<double> evaluate_at(Model m, FillAt at) {
  testutil::reduce_into_result(m.g, m.terms);
  return testutil::run_grad(std::move(m.g), m.fills, at);
}

static std::vector<double> evaluate(Model m) { return evaluate_at(m, fill_at); }

// The fast-mode gate's metric: lp on its own, the gradient against its
// largest entry.
static bool close(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size() || a.empty()) return false;
  double diff = 0, scale = 1;
  for (size_t i = 1; i < a.size(); ++i) {
    diff = std::max(diff, std::abs(a[i] - b[i]));
    scale = std::max({scale, std::abs(a[i]), std::abs(b[i])});
  }
  return std::abs(a[0] - b[0]) <= 1e-12 * std::max(1.0, std::abs(a[0])) &&
         diff <= 1e-12 * scale;
}

struct Collapsed {
  Model model;
  CollapseStats stats;
  CollapseReport report;
  bool same_values = false;
};

static Collapsed collapse(const Model& m) {
  Collapsed c;
  c.model = m;
  c.stats = collapse_observations(c.model.g, c.model.fills, c.model.terms,
                                  c.model.roots, &c.report);
  c.same_values = close(evaluate(m), evaluate(c.model));
  return c;
}

static int count_opcode(const Graph& g, uint16_t oc) {
  int n = 0;
  for (const Op& op : g.ops) n += op.opcode == oc;
  return n;
}

static const Op* find_op(const Graph& g, uint16_t oc) {
  for (const Op& op : g.ops)
    if (op.opcode == oc) return &op;
  return nullptr;
}

static int64_t out_len(const Graph& g, uint16_t oc) {
  const Op* op = find_op(g, oc);
  return op ? g.slots[(size_t)op->out].len : -1;
}

static bool refused(const CollapseTerm& t, const char* why) {
  return t.refusal != nullptr && std::strcmp(t.refusal, why) == 0;
}

static int data_slot(Model& m, std::vector<double> v) {
  const int s = m.g.add_slot((int64_t)v.size(), false);
  m.fills.emplace_back(s, std::move(v));
  return s;
}

static std::vector<double> distinct_y(int n) {
  std::vector<double> y;
  for (int i = 0; i < n; ++i) y.push_back(0.25 * i - 1.5);
  return y;
}

// y[n] ~ neg_binomial_2(inv_logit(b[group[n]]), phi): two groups, two
// outcomes. This density has no statistic form, so it is evaluated by rows,
// and it pays a recorder call per row.
static Model counts_by_group(int n, int groups = 2) {
  Model m;
  const int b = m.g.add_slot(groups, true), phi = m.g.add_slot(1, true);
  const int eta = m.g.add_slot(n, false), theta = m.g.add_slot(n, false);
  const int lp = m.g.add_slot(1, false);
  std::vector<int> group, outcome;
  for (int i = 0; i < n; ++i) {
    group.push_back(i % groups);
    outcome.push_back(i % 4 < 2);
  }
  m.g.add_op(OP_GATHER, {b}, eta, group);
  m.g.add_op(OP_INV_LOGIT, {eta}, theta);
  stanli::testutil::add_density(m.g, OP_NEG_BINOMIAL_2_LPMF, {theta, phi}, lp,
                                outcome);
  m.terms = {lp};
  return m;
}

static void test_gathered_predictor() {
  const Collapsed c = collapse(counts_by_group(kWide));
  const Graph& g = c.model.g;
  expect_true("gather: one term over four rows",
              c.stats.vector_terms == 1 && c.stats.observations == kWide &&
                  c.stats.rows == 4);
  const Op* dens = find_op(g, OP_NEG_BINOMIAL_2_LPMF);
  expect_true("gather: density is elementwise over the rows",
              dens && (dens->variant & 0x40u) && dens->n_idata == 4 &&
                  g.slots[(size_t)dens->out].len == 4);
  expect_true(
      "gather: predictor built at four elements",
      count_opcode(g, OP_INV_LOGIT) == 1 && out_len(g, OP_INV_LOGIT) == 4 &&
          count_opcode(g, OP_GATHER) == 1 && out_len(g, OP_GATHER) == 4);
  expect_true("gather: weighted by a dot product",
              count_opcode(g, OP_DOT) == 1);
  expect_true("gather: same log density and gradient", c.same_values);
}

// The rows outnumber the elements their predictor is gathered from: 32
// groups of observations each read one of four transformed parameters. The
// transform stays at four elements and is gathered, rather than evaluated
// again once per group.
static void test_expanding_gather_reads_the_short_vector() {
  const int n = 64, params = 4;
  Model m;
  const int raw = m.g.add_slot(params, true);
  const int k = m.g.add_slot(params, false);
  m.g.add_op(OP_EXPV, {raw}, k);
  std::vector<int> which, outcome;
  std::vector<double> x;
  for (int i = 0; i < n; ++i) {
    which.push_back((i / 2) % params);
    x.push_back(0.1 * (double)(i / 2) - 1.0);
    outcome.push_back(i % 2);
  }
  const int gathered = m.g.add_slot(n, false);
  m.g.add_op(OP_GATHER, {k}, gathered, which);
  const int eta = m.g.add_slot(n, false);
  m.g.add_op(OP_MUL, {gathered, data_slot(m, x)}, eta);
  const int lp = m.g.add_slot(1, false);
  m.g.add_op(OP_BERNOULLI_LOGIT_LPMF, {eta}, lp, outcome);
  m.g.ops.back().variant = 1;
  m.terms = {lp};
  const Collapsed c = collapse(m);
  const Graph& g = c.model.g;
  expect_true("expanding gather: one term by groups",
              c.stats.statistic_terms == 1 && c.stats.rows == n / 2 &&
                  count_opcode(g, OP_FAMILY_GROUPED_LPDF) == 1);
  expect_true("expanding gather: the transform runs once, at four elements",
              count_opcode(g, OP_EXPV) == 1 && out_len(g, OP_EXPV) == params);
  expect_true("expanding gather: same values", c.same_values);
}

// As many rows as transformed parameters: the transform is re-emitted at
// the rows, beside the density, and the full-length original dies, rather
// than staying alive to be gathered.
static void test_equal_length_transform_moves_to_the_rows() {
  const int n = 64, params = 4;
  Model m;
  const int raw = m.g.add_slot(params, true);
  const int k = m.g.add_slot(params, false);
  m.g.add_op(OP_EXPV, {raw}, k);
  std::vector<int> which, outcome;
  for (int i = 0; i < n; ++i) {
    which.push_back(i % params);
    outcome.push_back(i % params < 2);
  }
  const int eta = m.g.add_slot(n, false);
  m.g.add_op(OP_GATHER, {k}, eta, which);
  const int lp = m.g.add_slot(1, false);
  stanli::testutil::add_density(m.g, OP_NEG_BINOMIAL_2_LPMF, {eta, eta}, lp,
                                outcome);
  m.terms = {lp};
  const Collapsed c = collapse(m);
  const Graph& g = c.model.g;
  const Op* e = find_op(g, OP_EXPV);
  expect_true("equal length: collapses to four rows",
              c.stats.vector_terms == 1 && c.stats.rows == params);
  expect_true("equal length: one transform, not the original",
              count_opcode(g, OP_EXPV) == 1 && e != nullptr && e->out != k);
  expect_true("equal length: same values", c.same_values);
}

// A slot something outside the graph reads keeps its full-length producer.
static void test_roots_stay() {
  Model m = counts_by_group(kWide);
  m.roots = {find_op(m.g, OP_INV_LOGIT)->out};
  const Collapsed c = collapse(m);
  expect_true("root: collapses", c.stats.vector_terms == 1);
  expect_true("root: full-length predictor kept beside the short one",
              count_opcode(c.model.g, OP_INV_LOGIT) == 2);
  expect_true("root: same values", c.same_values);
}

// The predictor is also summed into the target: both readers are served.
static void test_shared_predictor() {
  Model m = counts_by_group(kWide);
  const int total = m.g.add_slot(1, false);
  m.g.add_op(OP_SUM_VEC, {find_op(m.g, OP_INV_LOGIT)->out}, total);
  m.terms.push_back(total);
  const Collapsed c = collapse(m);
  expect_true("shared: collapses", c.stats.vector_terms == 1);
  expect_true("shared: both predictors present",
              count_opcode(c.model.g, OP_INV_LOGIT) == 2);
  expect_true("shared: same values", c.same_values);
}

static void test_one_row() {
  Model m = counts_by_group(kWide, 1);
  Op& dens = m.g.ops.back();
  std::vector<int> ones((size_t)kWide, 1);
  m.g.idata_pool.push_back(ones);
  dens.idata = m.g.idata_pool.back().data();
  const Collapsed c = collapse(m);
  expect_true("one row: collapses to one element",
              c.stats.vector_terms == 1 && c.stats.rows == 1);
  expect_true("one row: same values", c.same_values);
}

// The predictor built one scalar at a time and stored into a vector, as an
// unrolled loop lowers; beta-binomial outcomes arrive as two [len, vals]
// groups.
static void test_scalar_chains() {
  Model m;
  const int a = m.g.add_slot(4, true), beta = m.g.add_slot(1, true);
  const int decl = data_slot(
      m, std::vector<double>(kWide, std::numeric_limits<double>::quiet_NaN()));
  const int p = m.g.add_slot(kWide, false);
  for (int i = 0; i < kWide; ++i) {
    const int ai = m.g.add_slot(1, false), pi = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {a}, ai, {i % 4});
    m.g.add_op(OP_INV_LOGIT, {ai}, pi);
    if (i == 0)
      m.g.add_op(OP_SET_INDEX, {decl, pi}, p, {i});
    else
      m.g.add_op(OP_SET_INDEX_INPLACE, {p, pi}, p, {i});
  }
  std::vector<int> successes;
  for (int i = 0; i < kWide; ++i) successes.push_back(i % 2);
  // trials: one language-level scalar
  const std::vector<int> idata =
      testutil::int_groups_idata({{successes}, {{5}, true}});
  const int lp = m.g.add_slot(1, false);
  stanli::testutil::add_density(m.g, OP_BETA_BINOMIAL_LPMF, {p, beta}, lp,
                                idata);
  m.terms = {lp};
  const Collapsed c = collapse(m);
  const Graph& g = c.model.g;
  // i % 4 fixes i % 2, so the four predictors give four rows.
  expect_true("chains: four rows",
              c.stats.vector_terms == 1 && c.stats.rows == 4);
  expect_true(
      "chains: four scalar chains left",
      count_opcode(g, OP_INV_LOGIT) == 4 && count_opcode(g, OP_INDEX) == 4);
  const Op* dens = find_op(g, OP_BETA_BINOMIAL_LPMF);
  const std::vector<int> want =
      testutil::int_groups_idata({{{0, 1, 0, 1}}, {{5}, true}});
  expect_true("chains: outcome groups restricted",
              dens && dens->n_idata == (int64_t)want.size() &&
                  std::equal(want.begin(), want.end(), dens->idata));
  expect_true("chains: same values", c.same_values);
}

// The predictor filled one scalar at a time, each a[group] + b * x: the
// kept rows are rebuilt from the parameters with vector ops, not kept as
// one chain per row and packed.
static void test_scalar_chains_become_vector_ops() {
  Model m;
  const int a = m.g.add_slot(5, true), b = m.g.add_slot(1, true);
  const int sigma = m.g.add_slot(1, true);
  const int n = 60;
  const int y = data_slot(m, distinct_y(n));
  const int decl = data_slot(
      m, std::vector<double>(n, std::numeric_limits<double>::quiet_NaN()));
  const int mu = m.g.add_slot(n, false);
  for (int i = 0; i < n; ++i) {
    const int xs = data_slot(m, {i % 2 ? 1.0 : 0.25});
    const int ai = m.g.add_slot(1, false), mi = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {a}, ai, {i % 5});
    m.g.add_op(OP_FMA, {xs, b, ai}, mi);
    if (i == 0)
      m.g.add_op(OP_SET_INDEX, {decl, mi}, mu, {i});
    else
      m.g.add_op(OP_SET_INDEX_INPLACE, {mu, mi}, mu, {i});
  }
  const int lp = m.g.add_slot(1, false);
  stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
  m.g.ops.back().variant = 0x86;
  m.terms = {lp};
  const Collapsed c = collapse(m);
  const Graph& g = c.model.g;
  expect_true("chains to vectors: ten groups",
              c.stats.statistic_terms == 1 && c.stats.rows == 10);
  expect_true("chains to vectors: no scalar chains or packing left",
              count_opcode(g, OP_FMA) == 0 && count_opcode(g, OP_INDEX) == 0 &&
                  count_opcode(g, OP_SET_INDEX) == 0 &&
                  count_opcode(g, OP_SET_INDEX_INPLACE) == 0);
  expect_true("chains to vectors: one gather, one multiply, one add",
              count_opcode(g, OP_GATHER) == 1 && out_len(g, OP_GATHER) == 10 &&
                  count_opcode(g, OP_MUL) == 1 && count_opcode(g, OP_ADD) == 1);
  expect_true("chains to vectors: same values", c.same_values);
}

// mu = a + b * x copied into a declared vector, as `vector[N] mu = ...`
// lowers, under a density that pays a recorder call per row.
static void test_copied_predictor() {
  Model m;
  const int a = m.g.add_slot(1, true), b = m.g.add_slot(1, true);
  const int phi = m.g.add_slot(1, true);
  std::vector<double> x;
  std::vector<int> y;
  for (int i = 0; i < kWide; ++i) {
    x.push_back(0.5 * (i % 2));
    y.push_back((i / 2) % 2 ? 3 : 1);
  }
  const int xs = data_slot(m, x);
  const int decl = data_slot(
      m, std::vector<double>(kWide, std::numeric_limits<double>::quiet_NaN()));
  const int bx = m.g.add_slot(kWide, false), mu = m.g.add_slot(kWide, false);
  const int stored = m.g.add_slot(kWide, false), lp = m.g.add_slot(1, false);
  m.g.add_op(OP_MUL, {b, xs}, bx);
  m.g.add_op(OP_ADD, {a, bx}, mu);
  m.g.add_op(OP_SET_SLICE, {decl, mu}, stored, {0});
  stanli::testutil::add_density(m.g, OP_NEG_BINOMIAL_2_LOG_LPMF, {stored, phi},
                                lp, y);
  m.terms = {lp};
  const Collapsed c = collapse(m);
  const Graph& g = c.model.g;
  expect_true("copy: four rows",
              c.stats.vector_terms == 1 && c.stats.rows == 4);
  expect_true("copy: the copy is gone", count_opcode(g, OP_SET_SLICE) == 0);
  expect_true("copy: predictor built at four elements",
              out_len(g, OP_MUL) == 4 && out_len(g, OP_ADD) == 4 &&
                  count_opcode(g, OP_GATHER) == 0);
  expect_true("copy: same values", c.same_values);
}

// A real variate repeats too: rows are (y, mu), every argument active.
static void test_real_variate_rows() {
  Model m;
  const int b = m.g.add_slot(1, true), sigma = m.g.add_slot(1, true);
  std::vector<double> x, y;
  for (int i = 0; i < kWide; ++i) {
    x.push_back(1.0 + (i % 2));
    y.push_back((i / 2) % 2 ? 1.5 : -0.5);
  }
  const int xs = data_slot(m, x), ys = data_slot(m, y);
  const int mu = m.g.add_slot(kWide, false), lp = m.g.add_slot(1, false);
  m.g.add_op(OP_MUL, {b, xs}, mu);
  stanli::testutil::add_density(m.g, OP_CAUCHY_LPDF, {ys, mu, sigma}, lp);
  m.terms = {lp};
  const Collapsed c = collapse(m);
  expect_true("real variate: four rows",
              c.stats.vector_terms == 1 && c.stats.rows == 4);
  expect_true("real variate: no statistic for this density",
              c.report.terms.size() == 1 && c.report.terms[0].groups == -1);
  expect_true("real variate: same values", c.same_values);
}

// X * beta with four distinct rows of X.
static void test_matvec_rows() {
  Model m;
  const int beta = m.g.add_slot(2, true), phi = m.g.add_slot(1, true);
  std::vector<double> x((size_t)(2 * kWide));
  std::vector<int> y;
  for (int i = 0; i < kWide; ++i) {
    x[(size_t)i] = 1.0;                      // column 0
    x[(size_t)(kWide + i)] = 0.5 * (i % 2);  // column 1
    y.push_back((i / 2) % 2);
  }
  const int xs = data_slot(m, x);
  const int eta = m.g.add_slot(kWide, false), lp = m.g.add_slot(1, false);
  m.g.add_op(OP_MATVEC, {xs, beta}, eta, {kWide, 2});
  stanli::testutil::add_density(m.g, OP_NEG_BINOMIAL_2_LOG_LPMF, {eta, phi}, lp,
                                y);
  m.terms = {lp};
  const Collapsed c = collapse(m);
  expect_true("matvec: four rows",
              c.stats.vector_terms == 1 && c.stats.rows == 4);
  const Op* mv = find_op(c.model.g, OP_MATVEC);
  expect_true("matvec: four rows of the design kept",
              mv && mv->n_idata == 2 && mv->idata[0] == 4 &&
                  mv->idata[1] == 2 &&
                  c.model.g.slots[(size_t)mv->in[0]].len == 8);
  expect_true("matvec: same values", c.same_values);
}

// A store after the first density changes what the second one reads; the
// first must still see the values of its own moment.
static void test_a_later_store() {
  Model m;
  const int b = m.g.add_slot(1, true), c0 = m.g.add_slot(1, true);
  const int phi = m.g.add_slot(1, true);
  std::vector<double> x;
  std::vector<int> y;
  for (int i = 0; i < kWide; ++i) {
    x.push_back(0.5 * (i % 2));
    y.push_back((i / 2) % 2 ? 3 : 1);
  }
  const int xs = data_slot(m, x);
  const int mu = m.g.add_slot(kWide, false), mu2 = m.g.add_slot(kWide, false);
  const int lp1 = m.g.add_slot(1, false), lp2 = m.g.add_slot(1, false);
  m.g.add_op(OP_MUL, {b, xs}, mu);
  stanli::testutil::add_density(m.g, OP_NEG_BINOMIAL_2_LOG_LPMF, {mu, phi}, lp1,
                                y);
  m.g.add_op(OP_SET_INDEX, {mu, c0}, mu2, {7});
  stanli::testutil::add_density(m.g, OP_NEG_BINOMIAL_2_LOG_LPMF, {mu2, phi},
                                lp2, y);
  m.terms = {lp1, lp2};
  const Collapsed c = collapse(m);
  // The second term shares four of its five rows with the first, so the
  // two are one term over five rows.
  expect_true("store: one term over five rows",
              c.stats.vector_terms == 1 && c.stats.rows == 5);
  expect_true("store: same values", c.same_values);
}

// Where an argument can only be gathered from its full-length vector, the
// rewrite is taken back whole unless the groups are few.
static void test_unrestricted_argument() {
  for (const int n : {16, kWide}) {
    Model m;
    const int b = m.g.add_slot(6, true), c0 = m.g.add_slot(1, true);
    const int eta = m.g.add_slot(n, false), eta2 = m.g.add_slot(n, false);
    const int theta = m.g.add_slot(n, false), lp = m.g.add_slot(1, false);
    std::vector<int> group, outcome;
    for (int i = 0; i < n; ++i) {
      group.push_back(i % 6);
      outcome.push_back(i % 4 < 2);
    }
    m.g.add_op(OP_GATHER, {b}, eta, group);
    // One element replaced: the vector is a mix of sources, so only a
    // gather can restrict it.
    m.g.add_op(OP_SET_INDEX, {eta, c0}, eta2, {7});
    m.g.add_op(OP_INV_LOGIT, {eta2}, theta);
    stanli::testutil::add_density(m.g, OP_BERNOULLI_LPMF, {theta}, lp, outcome);
    m.terms = {lp};
    const Collapsed c = collapse(m);
    if (n == 16) {
      // Seven groups of sixteen: enough to group, not enough to pay for a
      // predictor still built in full.
      expect_true("unrestricted, few observations: taken back whole",
                  c.stats.statistic_terms == 0 &&
                      c.model.g.ops.size() == m.g.ops.size() &&
                      c.model.g.slots.size() == m.g.slots.size() &&
                      c.model.fills.size() == m.fills.size());
      expect_true("unrestricted, few observations: says why",
                  c.report.terms.size() == 1 &&
                      refused(c.report.terms[0],
                              "its arguments could not be restricted") &&
                      c.report.terms[0].evaluator == nullptr);
    } else {
      // Seven of sixty-four pay even so.
      expect_true("unrestricted, many observations: collapses",
                  c.stats.statistic_terms == 1 && c.stats.rows == 7 &&
                      count_opcode(c.model.g, OP_INV_LOGIT) == 1 &&
                      out_len(c.model.g, OP_INV_LOGIT) == 7);
    }
    expect_true("unrestricted: same values", c.same_values);
  }
}

// A vector updated element by element, each update reading the element
// back, as `mu[n] += ...` lowers: only the updates behind the kept rows
// remain.
static void test_element_updates_die_with_their_rows() {
  Model m;
  const int a = m.g.add_slot(2, true);
  const int sigma = m.g.add_slot(1, true);
  const int y = data_slot(m, distinct_y(kN));
  const int start = m.g.add_slot(kN, false), mu = m.g.add_slot(kN, false);
  std::vector<int> group;
  for (int i = 0; i < kN; ++i) group.push_back(i % 2);
  m.g.add_op(OP_GATHER, {a}, start, group);
  for (int i = 0; i < kN; ++i) {
    const int was = m.g.add_slot(1, false), now = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {i == 0 ? start : mu}, was, {i});
    m.g.add_op(OP_MUL, {was, was}, now);
    if (i == 0)
      m.g.add_op(OP_SET_INDEX, {start, now}, mu, {i});
    else
      m.g.add_op(OP_SET_INDEX_INPLACE, {mu, now}, mu, {i});
  }
  const int lp = m.g.add_slot(1, false);
  stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
  m.terms = {lp};
  const Collapsed c = collapse(m);
  expect_true("updates: two groups", c.stats.rows == 2);
  expect_true("updates: two updates left of twenty",
              count_opcode(c.model.g, OP_MUL) == 2 &&
                  count_opcode(c.model.g, OP_INDEX) == 2);
  expect_true("updates: same values", c.same_values);
}

// Scalar target terms with equal values become one term and a count,
// whatever slots their equal data sit in.
static void test_scalar_terms() {
  Model m;
  const int a = m.g.add_slot(2, true), sigma = m.g.add_slot(1, true);
  for (int i = 0; i < 40; ++i) {
    const int y = data_slot(m, {i % 4 < 2 ? 1.5 : -0.5});
    const int mu = m.g.add_slot(1, false), lp = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {a}, mu, {i % 2});
    stanli::testutil::add_density(m.g, OP_CAUCHY_LPDF, {y, mu, sigma}, lp);
    m.terms.push_back(lp);
  }
  const int extra = m.g.add_slot(1, false);
  m.g.add_op(OP_SQUARE, {sigma}, extra);
  m.terms.push_back(extra);
  const Collapsed c = collapse(m);
  expect_true("scalars: thirty-six terms merged",
              c.stats.scalar_terms_merged == 36 && c.model.terms.size() == 5);
  expect_true("scalars: four densities and four weights left",
              count_opcode(c.model.g, OP_CAUCHY_LPDF) == 4 &&
                  count_opcode(c.model.g, OP_MUL) == 4 &&
                  count_opcode(c.model.g, OP_INDEX) == 4);
  expect_true("scalars: same values", c.same_values);
}

// Terms that read the very same slots are CSE's to merge, and are left.
static void test_scalar_terms_equal_by_slot() {
  Model m;
  const int a = m.g.add_slot(20, true), sigma = m.g.add_slot(1, true);
  const int y = data_slot(m, {0.75});
  for (int i = 0; i < 40; ++i) {
    const int mu = m.g.add_slot(1, false), lp = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {a}, mu, {i % 20});
    stanli::testutil::add_density(m.g, OP_CAUCHY_LPDF, {y, mu, sigma}, lp);
    m.terms.push_back(lp);
  }
  const Collapsed c = collapse(m);
  expect_true("equal by slot: untouched",
              c.stats.scalar_terms_merged == 0 &&
                  c.model.g.ops.size() == m.g.ops.size() &&
                  c.model.terms == m.terms);
}

// Values of every count merge, each into one term, and no slot is listed
// twice.
static void test_scalar_terms_mixed_counts() {
  Model m;
  const int a = m.g.add_slot(8, true), sigma = m.g.add_slot(1, true);
  for (int i = 0; i < 46; ++i) {
    // a[0] forty times, a[1..3] twice each; the observation is equal data
    // in a slot of its own.
    const int which = i < 40 ? 0 : 1 + (i - 40) / 2;
    const int y = data_slot(m, {0.75});
    const int mu = m.g.add_slot(1, false), lp = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {a}, mu, {which});
    stanli::testutil::add_density(m.g, OP_CAUCHY_LPDF, {y, mu, sigma}, lp);
    m.terms.push_back(lp);
  }
  const Collapsed c = collapse(m);
  std::vector<int> sorted = c.model.terms;
  std::sort(sorted.begin(), sorted.end());
  expect_true("mixed counts: forty-two merged, four terms left",
              c.stats.scalar_terms_merged == 42 && c.model.terms.size() == 4);
  expect_true("mixed counts: no slot listed twice",
              std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
  expect_true("mixed counts: four weights, four densities",
              count_opcode(c.model.g, OP_MUL) == 4 &&
                  count_opcode(c.model.g, OP_CAUCHY_LPDF) == 4);
  expect_true("mixed counts: same values", c.same_values);
}

// The repeat is in the whole term: a two-component mixture per observation.
static void test_mixture_terms() {
  Model m;
  const int b = m.g.add_slot(2, true), sigma = m.g.add_slot(1, true);
  int mu[2];
  for (int k = 0; k < 2; ++k) {
    mu[k] = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {b}, mu[k], {k});
  }
  for (int i = 0; i < 32; ++i) {
    const int y = data_slot(m, {i % 2 ? 1.5 : -0.5});
    const int l0 = m.g.add_slot(1, false), l1 = m.g.add_slot(1, false);
    const int t = m.g.add_slot(1, false);
    stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu[0], sigma}, l0);
    stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu[1], sigma}, l1);
    m.g.add_op(OP_LSE2, {l0, l1}, t);
    m.terms.push_back(t);
  }
  const Collapsed c = collapse(m);
  expect_true("mixture: thirty terms merged",
              c.stats.scalar_terms_merged == 30 && c.model.terms.size() == 2);
  expect_true("mixture: two mixtures of two densities left",
              count_opcode(c.model.g, OP_LSE2) == 2 &&
                  count_opcode(c.model.g, OP_NORMAL_LPDF) == 4);
  expect_true("mixture: same values", c.same_values);
}

// ---- per-group statistics --------------------------------------------------

struct NormalByGroup {
  int n = kN;
  int groups = 3;
  uint16_t opcode = OP_NORMAL_LPDF;
  uint8_t variant = DensityMode::all_active(3).byte();
  bool sigma_is_data = false;
  bool sigma_per_group = false;
  double shift = 0;  // added to the data and, as data, to the location
};

// y[n] ~ normal(a[group[n]] + shift, sigma) with every y different.
static Model normal_by_group(const NormalByGroup& c) {
  Model m;
  const int a = m.g.add_slot(c.groups, true);
  std::vector<double> yv;
  std::vector<int> group;
  for (int i = 0; i < c.n; ++i) {
    const double small = 0.25 * i - 1.5 + 0.01 * (i % 7);
    yv.push_back(c.opcode == OP_LOGNORMAL_LPDF ? std::exp(0.2 * small)
                                               : c.shift + small);
    group.push_back(i % c.groups);
  }
  const int y = data_slot(m, yv);
  int mu = m.g.add_slot(c.n, false);
  m.g.add_op(OP_GATHER, {a}, mu, group);
  if (c.shift != 0) {
    const int by = data_slot(m, {c.shift});
    const int shifted = m.g.add_slot(c.n, false);
    m.g.add_op(OP_ADD, {mu, by}, shifted);
    mu = shifted;
  }
  int sigma;
  if (c.sigma_is_data) {
    sigma = data_slot(m, {0.8});
  } else if (c.sigma_per_group) {
    const int s = m.g.add_slot(c.groups, true);
    sigma = m.g.add_slot(c.n, false);
    m.g.add_op(OP_GATHER, {s}, sigma, group);
  } else {
    sigma = m.g.add_slot(1, true);
  }
  const int lp = m.g.add_slot(1, false);
  m.g.add_op(c.opcode, {y, mu, sigma}, lp);
  m.g.ops.back().variant = c.variant;
  m.terms = {lp};
  return m;
}

static void expect_grouped(const char* what, const NormalByGroup& c) {
  const Collapsed r = collapse(normal_by_group(c));
  const Graph& g = r.model.g;
  const bool grouped = r.stats.statistic_terms == 1 &&
                       r.stats.vector_terms == 0 && r.stats.rows == c.groups &&
                       count_opcode(g, OP_NORMAL_GROUPED_LPDF) == 1 &&
                       count_opcode(g, c.opcode) == 0 &&
                       out_len(g, OP_GATHER) == c.groups;
  if (!grouped || !r.same_values) {
    ++failures;
    std::printf("FAIL %s: %s\n", what,
                grouped ? "values differ" : "not rewritten as expected");
  }
}

static void test_grouped_normal() {
  expect_grouped("grouped normal, full density", {});
  {
    // As the lowering marks `y ~ normal(mu, sigma)`: propto, data variate.
    NormalByGroup c;
    c.variant = 0x86;
    expect_grouped("grouped normal, propto", c);
  }
  {
    // A data scale under propto: Stan drops the log-scale term.
    NormalByGroup c;
    c.variant = 0x82;
    c.sigma_is_data = true;
    expect_grouped("grouped normal, propto with a data scale", c);
  }
  {
    NormalByGroup c;
    c.sigma_is_data = true;
    expect_grouped("grouped normal, full density with a data scale", c);
  }
  {
    NormalByGroup c;
    c.sigma_per_group = true;
    c.variant = 0x86;
    expect_grouped("grouped normal, a scale per group", c);
  }
  {
    // One group is one location: either closed form serves.
    NormalByGroup c;
    c.groups = 1;
    const Collapsed r = collapse(normal_by_group(c));
    expect_true("one group: collapsed to one element",
                r.stats.statistic_terms + r.stats.linear_terms == 1 &&
                    r.stats.rows == 1 &&
                    count_opcode(r.model.g, c.opcode) == 0);
    expect_true("one group: same values", r.same_values);
  }
  {
    NormalByGroup c;
    c.opcode = OP_LOGNORMAL_LPDF;
    expect_grouped("grouped lognormal, full density", c);
    c.variant = 0x86;
    expect_grouped("grouped lognormal, propto", c);
  }
  {
    const Collapsed r = collapse(normal_by_group({}));
    expect_true("grouped normal: reported as groups",
                r.report.terms.size() == 1 && r.report.terms[0].groups == 3 &&
                    r.report.terms[0].refusal == nullptr &&
                    std::strcmp(r.report.terms[0].evaluator, "groups") == 0);
  }
}

// Data far from zero: the statistics keep the accuracy the observations
// had. The reference sums the observations in extended precision at the
// location the graph itself computes.
static void test_grouped_normal_shifted_data() {
#if LDBL_MANT_DIG >= 64
  for (const double shift : {0.0, 1e3, 1e6, 1e9}) {
    NormalByGroup c;
    c.n = 60;
    c.shift = shift;
    Model m = normal_by_group(c);
    const std::vector<double> yv = m.fills[0].second;
    collapse_observations(m.g, m.fills, m.terms, m.roots);
    expect_true("shifted: rewritten",
                count_opcode(m.g, OP_NORMAL_GROUPED_LPDF) == 1);
    const std::vector<double> got = evaluate(m);
    // Parameters in slot order: a[0..2], then sigma.
    const double sigma = fill_at(3);
    long double lp = 0, d_sigma = 0, d_a[3] = {0, 0, 0};
    for (int i = 0; i < c.n; ++i) {
      const double mu = fill_at(i % 3) + shift;  // as OP_ADD rounds it
      const long double z = ((long double)yv[(size_t)i] - mu) / sigma;
      lp += -std::log((long double)sigma) - 0.5L * z * z -
            0.918938533204672741780329736406L;
      d_a[i % 3] += z / sigma;
      d_sigma += (z * z - 1) / sigma;
    }
    const std::vector<double> want{(double)lp, (double)d_a[0], (double)d_a[1],
                                   (double)d_a[2], (double)d_sigma};
    double scale = 1, diff = 0;
    for (size_t k = 1; k < want.size(); ++k) {
      scale = std::max(scale, std::abs(want[k]));
      diff = std::max(diff, std::abs(got[k] - want[k]));
    }
    const bool ok = got.size() == want.size() && diff <= 2e-14 * scale &&
                    std::abs(got[0] - want[0]) <= 2e-14 * std::abs(want[0]);
    if (!ok) {
      ++failures;
      std::printf(
          "FAIL shifted by %g: gradient off by %.3g of its largest "
          "entry, lp by %.3g\n",
          shift, diff / scale, std::abs(got[0] - want[0]) / std::abs(want[0]));
    }
  }
#endif
}

// A point Stan rejects is rejected, with Stan's message.
static std::string rejection(Model m, double sigma) {
  testutil::reduce_into_result(m.g, m.terms);
  try {
    testutil::run_grad(std::move(m.g), m.fills,
                       [&](int64_t i) { return i == 3 ? sigma : 0.5; });
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

static void test_grouped_normal_rejects() {
  const Model m = normal_by_group({});
  Model collapsed = m;
  collapse_observations(collapsed.g, collapsed.fills, collapsed.terms,
                        collapsed.roots);
  expect_true("reject: rewritten",
              count_opcode(collapsed.g, OP_NORMAL_GROUPED_LPDF) == 1);
  const std::string before = rejection(m, -0.5);
  expect_true("reject: the original rejects a negative scale", !before.empty());
  expect_true("reject: same message", rejection(collapsed, -0.5) == before);
  expect_true("reject: a valid point is accepted",
              rejection(collapsed, 0.5).empty());
}

// Values the statistics cannot stand in for leave the term to the row form,
// or alone.
static void test_grouped_normal_refusals() {
  {
    Model m = normal_by_group({});
    m.fills[0].second[4] = std::numeric_limits<double>::infinity();
    const Collapsed r = collapse(m);
    expect_true("infinite observation: not grouped",
                r.stats.statistic_terms == 0);
  }
  {
    NormalByGroup c;
    c.opcode = OP_LOGNORMAL_LPDF;
    Model m = normal_by_group(c);
    m.fills[0].second[4] = 0.0;
    const Collapsed r = collapse(m);
    expect_true("zero lognormal observation: left alone",
                r.stats.statistic_terms == 0 && r.stats.linear_terms == 0 &&
                    r.model.g.ops.size() == m.g.ops.size());
  }
  {
    // Ten groups of twenty observations is not worth it.
    NormalByGroup c;
    c.groups = 11;
    const Collapsed r = collapse(normal_by_group(c));
    expect_true("too many groups: not grouped",
                r.stats.statistic_terms == 0 &&
                    refused(r.report.terms[0], "too few repeated rows"));
  }
}

// One scalar normal term per observation, as a loop no earlier pass fused
// leaves them: the same statistics as the vector term.
static void test_grouped_normal_from_scalar_terms() {
  for (const bool per_group_scale : {false, true}) {
    Model m;
    const int a = m.g.add_slot(3, true);
    const int s = m.g.add_slot(per_group_scale ? 3 : 1, true);
    for (int i = 0; i < 40; ++i) {
      const int y = data_slot(m, {0.25 * i - 4.0 + 0.01 * (i % 7)});
      const int mu = m.g.add_slot(1, false), lp = m.g.add_slot(1, false);
      m.g.add_op(OP_INDEX, {a}, mu, {i % 3});
      int sigma = s;
      if (per_group_scale) {
        sigma = m.g.add_slot(1, false);
        m.g.add_op(OP_INDEX, {s}, sigma, {i % 3});
      }
      stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
      m.g.ops.back().variant = 0x86;
      m.terms.push_back(lp);
    }
    // One more term, so the scale has a use of its own.
    const int squared = m.g.add_slot(per_group_scale ? 3 : 1, false);
    const int extra = m.g.add_slot(1, false);
    m.g.add_op(OP_SQUARE, {s}, squared);
    m.g.add_op(OP_SUM_VEC, {squared}, extra);
    m.terms.push_back(extra);
    const Collapsed c = collapse(m);
    expect_true("scalar family: one grouped term over three groups",
                c.stats.statistic_terms == 1 && c.stats.rows == 3 &&
                    c.stats.observations == 40 &&
                    count_opcode(c.model.g, OP_NORMAL_GROUPED_LPDF) == 1 &&
                    count_opcode(c.model.g, OP_NORMAL_LPDF) == 0 &&
                    c.model.terms.size() == 2);
    // The locations are a[0..2] in order: the parameter vector itself.
    expect_true("scalar family: no location or scale chains left",
                count_opcode(c.model.g, OP_INDEX) == 0);
    expect_true("scalar family: same values", c.same_values);
  }
}

// A family whose locations are a[group] + b * x, as a hierarchical
// regression unrolls: the groups' locations are rebuilt as a few vector ops
// over the parameters, not one scalar chain per group.
static void test_scalar_family_locations_are_vectorized() {
  Model m;
  const int a = m.g.add_slot(5, true), b = m.g.add_slot(1, true);
  const int sigma = m.g.add_slot(1, true);
  for (int i = 0; i < 60; ++i) {
    const int xs = data_slot(m, {i % 2 ? 1.0 : 0.25});
    const int y = data_slot(m, {0.1 * i - 3.0 + 0.01 * (i % 7)});
    const int ai = m.g.add_slot(1, false), mu = m.g.add_slot(1, false);
    const int lp = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {a}, ai, {i % 5});
    m.g.add_op(OP_FMA, {xs, b, ai}, mu);
    stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
    m.g.ops.back().variant = 0x86;
    m.terms.push_back(lp);
  }
  const Collapsed c = collapse(m);
  const Graph& g = c.model.g;
  // Ten groups (five of a, two of x) in six values: the group form.
  expect_true("vectorized family: one grouped term over ten groups",
              c.stats.statistic_terms == 1 && c.stats.rows == 10 &&
                  count_opcode(g, OP_NORMAL_GROUPED_LPDF) == 1 &&
                  count_opcode(g, OP_NORMAL_LPDF) == 0);
  expect_true("vectorized family: no scalar chains or packing left",
              count_opcode(g, OP_FMA) == 0 && count_opcode(g, OP_INDEX) == 0 &&
                  count_opcode(g, OP_SET_INDEX) == 0 &&
                  count_opcode(g, OP_SET_INDEX_INPLACE) == 0);
  expect_true("vectorized family: one gather, one multiply, one add",
              count_opcode(g, OP_GATHER) == 1 && out_len(g, OP_GATHER) == 10 &&
                  count_opcode(g, OP_MUL) == 1 && count_opcode(g, OP_ADD) == 1);
  expect_true("vectorized family: same values", c.same_values);
}

// One loop left in pieces, as re-roll leaves it: two vector terms over
// chunks and a few scalar terms for the remainder, all over the same groups.
// They collapse as one term, not piece by piece.
static void test_chunks_of_one_loop_are_pooled() {
  Model m;
  const int a = m.g.add_slot(3, true), sigma = m.g.add_slot(1, true);
  int obs = 0;
  for (int chunk = 0; chunk < 2; ++chunk) {
    std::vector<double> yv;
    std::vector<int> group;
    for (int i = 0; i < kN; ++i, ++obs) {
      yv.push_back(0.1 * obs - 2.0 + 0.01 * (obs % 7));
      group.push_back(obs % 3);
    }
    const int y = data_slot(m, yv);
    const int mu = m.g.add_slot(kN, false), lp = m.g.add_slot(1, false);
    m.g.add_op(OP_GATHER, {a}, mu, group);
    stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
    m.g.ops.back().variant = 0x86;
    m.terms.push_back(lp);
  }
  for (int i = 0; i < 4; ++i, ++obs) {
    const int y = data_slot(m, {0.1 * obs - 2.0});
    const int mu = m.g.add_slot(1, false), lp = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {a}, mu, {obs % 3});
    stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
    m.g.ops.back().variant = 0x86;
    m.terms.push_back(lp);
  }
  const Collapsed c = collapse(m);
  const Graph& g = c.model.g;
  expect_true("pooled: one grouped term over three groups for 44 observations",
              c.stats.statistic_terms == 1 && c.stats.rows == 3 &&
                  c.stats.observations == 2 * kN + 4 &&
                  count_opcode(g, OP_NORMAL_GROUPED_LPDF) == 1 &&
                  count_opcode(g, OP_NORMAL_LPDF) == 0 &&
                  c.model.terms.size() == 1);
  expect_true(
      "pooled: the locations are the parameter vector itself",
      count_opcode(g, OP_GATHER) == 0 && count_opcode(g, OP_INDEX) == 0);
  expect_true("pooled: same values", c.same_values);
}

// The same for a density with no statistic: a negative-binomial loop left
// as two vector chunks and a scalar remainder is evaluated once per distinct
// row of the whole loop.
static Model counts_in_pieces(bool same_rows, uint16_t opcode) {
  Model m;
  const int b = m.g.add_slot(4, true), phi = m.g.add_slot(1, true);
  const bool log_form = opcode == OP_NEG_BINOMIAL_2_LOG_LPMF;
  const int n = 32;
  int obs = 0;
  const auto mean = [&](int eta, int len) {
    if (log_form) return eta;
    const int mu = m.g.add_slot(len, false);
    m.g.add_op(OP_EXPV, {eta}, mu);
    return mu;
  };
  for (int chunk = 0; chunk < 2; ++chunk) {
    const int eta = m.g.add_slot(n, false), lp = m.g.add_slot(1, false);
    std::vector<int> group, outcome;
    for (int i = 0; i < n; ++i, ++obs) {
      // The second chunk repeats the first one's rows, or has its own.
      group.push_back(same_rows ? obs % 2 : obs % 2 + 2 * chunk);
      outcome.push_back(obs % 4 < 2);
    }
    m.g.add_op(OP_GATHER, {b}, eta, group);
    m.g.add_op(opcode, {mean(eta, n), phi}, lp, outcome);
    m.terms.push_back(lp);
  }
  for (int i = 0; same_rows && i < 3; ++i, ++obs) {
    const int eta = m.g.add_slot(1, false), lp = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {b}, eta, {obs % 2});
    m.g.add_op(opcode, {mean(eta, 1), phi}, lp, {obs % 4 < 2});
    m.terms.push_back(lp);
  }
  return m;
}

static void test_any_density_in_pieces_is_pooled() {
  for (const uint16_t opcode : {(uint16_t)OP_NEG_BINOMIAL_2_LPMF,
                                (uint16_t)OP_NEG_BINOMIAL_2_LOG_LPMF}) {
    const Collapsed c = collapse(counts_in_pieces(true, opcode));
    const Graph& g = c.model.g;
    const Op* dens = find_op(g, opcode);
    expect_true("pieces: one density over the loop's four rows",
                c.stats.vector_terms == 1 && c.stats.rows == 4 &&
                    count_opcode(g, opcode) == 1 && dens != nullptr &&
                    (dens->variant & 0x40u) != 0 &&
                    g.slots[(size_t)dens->out].len == 4 &&
                    c.model.terms.size() == 1);
    expect_true("pieces: every observation accounted for",
                c.stats.observations == 67);
    expect_true("pieces: same values", c.same_values);
  }
  {
    // Chunks with no rows in common gain nothing from being one term, and
    // keep their own collapses.
    const Collapsed c =
        collapse(counts_in_pieces(false, OP_NEG_BINOMIAL_2_LOG_LPMF));
    expect_true("disjoint pieces: collapsed piece by piece",
                c.stats.vector_terms == 2 &&
                    count_opcode(c.model.g, OP_NEG_BINOMIAL_2_LOG_LPMF) == 2);
    expect_true("disjoint pieces: same values", c.same_values);
  }
}

// The same family with locations b * x[n] + a: one quadratic form.
static void test_linear_gaussian_from_scalar_terms() {
  Model m;
  const int a = m.g.add_slot(1, true), b = m.g.add_slot(1, true);
  const int sigma = m.g.add_slot(1, true);
  for (int i = 0; i < 40; ++i) {
    const double x = std::sin(0.7 * (i + 1));
    const int xs = data_slot(m, {x});
    const int y = data_slot(m, {0.4 + 1.3 * x + 0.05 * std::cos(2.1 * i)});
    const int mu = m.g.add_slot(1, false), lp = m.g.add_slot(1, false);
    m.g.add_op(OP_FMA, {b, xs, a}, mu);
    stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
    m.g.ops.back().variant = 0x86;
    m.terms.push_back(lp);
  }
  const Collapsed c = collapse(m);
  const Op* op = find_op(c.model.g, OP_LINEAR_GAUSSIAN_LPDF);
  expect_true("scalar family: one quadratic form in two values",
              c.stats.linear_terms == 1 && op != nullptr &&
                  c.model.g.slots[(size_t)op->in[1]].len == 2 &&
                  count_opcode(c.model.g, OP_NORMAL_LPDF) == 0 &&
                  count_opcode(c.model.g, OP_FMA) == 0 &&
                  c.model.terms.size() == 1);
  expect_true("scalar family, linear: same values", c.same_values);
}

// ---- the other families with sufficient statistics --------------------------

struct FamilyCase {
  const char* name;
  uint16_t opcode;
  int parameters;  // one or two
  bool integer;    // outcomes are immediates
  char first;      // how the first parameter is made valid: 'e' exp,
                   // 'p' inv_logit, 'r' raw
};

static const FamilyCase kFamilies[] = {
    {"exponential", OP_EXPONENTIAL_LPDF, 1, false, 'e'},
    {"gamma", OP_GAMMA_LPDF, 2, false, 'e'},
    {"inv_gamma", OP_INV_GAMMA_LPDF, 2, false, 'e'},
    {"beta", OP_BETA_LPDF, 2, false, 'e'},
    {"poisson", OP_POISSON_LPMF, 1, true, 'e'},
    {"poisson_log", OP_POISSON_LOG_LPMF, 1, true, 'r'},
    {"bernoulli", OP_BERNOULLI_LPMF, 1, true, 'p'},
    {"bernoulli_logit", OP_BERNOULLI_LOGIT_LPMF, 1, true, 'r'},
    {"binomial", OP_BINOMIAL_LPMF, 1, true, 'p'},
    {"binomial_logit", OP_BINOMIAL_LOGIT_LPMF, 1, true, 'r'},
};

// The outcome or variate of observation i, every one different where the
// family allows, so that only the parameters repeat.
static double family_y(const FamilyCase& c, int i, int n) {
  if (c.opcode == OP_BETA_LPDF) return (i + 1.0) / (n + 2.0);
  if (!c.integer) return 0.4 + 0.11 * i;
  if (c.opcode == OP_POISSON_LPMF || c.opcode == OP_POISSON_LOG_LPMF)
    return i % 7;
  if (c.opcode == OP_BERNOULLI_LPMF || c.opcode == OP_BERNOULLI_LOGIT_LPMF)
    return i % 3 == 0;
  return i % 5;  // binomial successes
}

// One vector term: the first parameter is a transform of a[group[n]], the
// second a parameter or data scalar. `piece` and `pieces` cut the loop the
// way re-roll can leave it: `pieces` vector chunks, and with `scalars` a
// remainder of one scalar term per observation.
struct FamilyModel {
  bool second_is_data = false;
  bool propto = false;
  bool vector_trials = false;
  int n = 40;
  int groups = 4;
  int pieces = 1;
  int scalars = 0;
};

static Model family_model(const FamilyCase& c, const FamilyModel& o) {
  Model m;
  const int a = m.g.add_slot(o.groups, true);
  int second = -1;
  if (c.parameters == 2)
    second = o.second_is_data ? data_slot(m, {1.3}) : m.g.add_slot(1, true);
  const auto variant = [&](void) {
    const int base = c.integer ? 0 : 1;
    uint8_t v = (uint8_t)((o.propto ? 0x80u : 0u) | (1u << base));
    if (c.parameters == 2 && !o.second_is_data)
      v |= (uint8_t)(1u << (base + 1));
    return v;
  };
  const auto first_op = [&](int raw, int len) {
    if (c.first == 'r') return raw;
    const int out = m.g.add_slot(len, false);
    m.g.add_op(c.first == 'e' ? OP_EXPV : OP_INV_LOGIT, {raw}, out);
    return out;
  };
  const auto outcomes = [&](int from, int count) {
    std::vector<int> y;
    for (int i = from; i < from + count; ++i)
      y.push_back((int)family_y(c, i, o.n));
    const bool binomial =
        c.opcode == OP_BINOMIAL_LPMF || c.opcode == OP_BINOMIAL_LOGIT_LPMF;
    if (!binomial) return y;
    testutil::IntArg trials;
    if (o.vector_trials && count > 1) {
      for (int i = from; i < from + count; ++i)
        trials.values.push_back(5 + i % 3);
    } else {
      trials = {{o.vector_trials ? 5 + from % 3 : 6}, true};
    }
    return testutil::int_groups_idata({{y, count == 1}, trials});
  };
  const auto density = [&](int y, int first, int lp, std::vector<int> idata) {
    if (c.integer)
      m.g.add_op(c.opcode, {first}, lp, std::move(idata));
    else if (c.parameters == 2)
      m.g.add_op(c.opcode, {y, first, second}, lp);
    else
      m.g.add_op(c.opcode, {y, first}, lp);
    m.g.ops.back().variant = variant();
    m.terms.push_back(lp);
  };
  const int in_vectors = o.n - o.scalars;
  const int chunk = o.pieces > 0 ? in_vectors / o.pieces : 0;
  int at = 0;
  for (int k = 0; k < o.pieces; ++k) {
    std::vector<int> group;
    std::vector<double> yv;
    for (int i = at; i < at + chunk; ++i) {
      group.push_back(i % o.groups);
      yv.push_back(family_y(c, i, o.n));
    }
    const int raw = m.g.add_slot(chunk, false), lp = m.g.add_slot(1, false);
    m.g.add_op(OP_GATHER, {a}, raw, group);
    const int y = c.integer ? -1 : data_slot(m, yv);
    density(y, first_op(raw, chunk), lp, outcomes(at, chunk));
    at += chunk;
  }
  for (; at < o.n; ++at) {
    const int raw = m.g.add_slot(1, false), lp = m.g.add_slot(1, false);
    m.g.add_op(OP_INDEX, {a}, raw, {at % o.groups});
    const int y = c.integer ? -1 : data_slot(m, {family_y(c, at, o.n)});
    density(y, first_op(raw, 1), lp, outcomes(at, 1));
  }
  return m;
}

static void expect_family(const char* what, const FamilyCase& c,
                          const FamilyModel& o) {
  const Collapsed r = collapse(family_model(c, o));
  const Graph& g = r.model.g;
  const Op* op = find_op(g, OP_FAMILY_GROUPED_LPDF);
  const bool grouped = r.stats.statistic_terms == 1 &&
                       r.stats.rows == o.groups &&
                       r.stats.observations == o.n && op != nullptr &&
                       count_opcode(g, OP_FAMILY_GROUPED_LPDF) == 1 &&
                       count_opcode(g, c.opcode) == 0 &&
                       g.slots[(size_t)op->in[2]].len == o.groups;
  if (!grouped || !r.same_values) {
    ++failures;
    std::printf("FAIL %s, %s: %s\n", c.name, what,
                grouped ? "values differ" : "not rewritten as expected");
  }
}

#if LDBL_MANT_DIG >= 64
static long double digamma_l(long double x) {
  long double shift = 0;
  for (; x < 30; x += 1) shift -= 1 / x;
  const long double f = 1 / (x * x);
  return shift + std::log(x) - 0.5L / x -
         f * (1.0L / 12 -
              f * (1.0L / 120 -
                   f * (1.0L / 252 - f * (1.0L / 240 - f * (1.0L / 132)))));
}

// One observation's log density and its partials in the two parameters.
static void family_reference(const FamilyCase& c, long double y,
                             long double trials, long double a, long double b,
                             long double out[3]) {
  out[2] = 0;
  switch (c.opcode) {
    case OP_EXPONENTIAL_LPDF:
      out[0] = std::log(a) - a * y;
      out[1] = 1 / a - y;
      break;
    case OP_GAMMA_LPDF:
    case OP_INV_GAMMA_LPDF: {
      const bool inverse = c.opcode == OP_INV_GAMMA_LPDF;
      const long double ly = std::log(y);
      out[0] = a * std::log(b) - std::lgamma(a) +
               (inverse ? -(a + 1) * ly - b / y : (a - 1) * ly - b * y);
      out[1] = std::log(b) - digamma_l(a) + (inverse ? -ly : ly);
      out[2] = a / b - (inverse ? 1 / y : y);
      break;
    }
    case OP_BETA_LPDF:
      out[0] = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
               (a - 1) * std::log(y) + (b - 1) * std::log1p(-y);
      out[1] = digamma_l(a + b) - digamma_l(a) + std::log(y);
      out[2] = digamma_l(a + b) - digamma_l(b) + std::log1p(-y);
      break;
    case OP_POISSON_LPMF:
      out[0] = y * std::log(a) - a - std::lgamma(y + 1);
      out[1] = y / a - 1;
      break;
    case OP_POISSON_LOG_LPMF:
      out[0] = y * a - std::exp(a) - std::lgamma(y + 1);
      out[1] = y - std::exp(a);
      break;
    case OP_BERNOULLI_LPMF:
    case OP_BINOMIAL_LPMF:
    case OP_BERNOULLI_LOGIT_LPMF:
    case OP_BINOMIAL_LOGIT_LPMF: {
      const bool logit = c.opcode == OP_BERNOULLI_LOGIT_LPMF ||
                         c.opcode == OP_BINOMIAL_LOGIT_LPMF;
      const bool binomial =
          c.opcode == OP_BINOMIAL_LPMF || c.opcode == OP_BINOMIAL_LOGIT_LPMF;
      const long double total = binomial ? trials : 1;
      const long double choose = std::lgamma(total + 1) - std::lgamma(y + 1) -
                                 std::lgamma(total - y + 1);
      if (logit) {
        out[0] = choose - y * std::log1p(std::exp(-a)) -
                 (total - y) * std::log1p(std::exp(a));
        out[1] = y - total / (1 + std::exp(-a));
      } else {
        out[0] = choose + y * std::log(a) + (total - y) * std::log1p(-a);
        out[1] = y / a - (total - y) / (1 - a);
      }
      break;
    }
    default:
      out[0] = out[1] = 0;
  }
}
#endif

// The error of a family term before and after collapse, against the
// per-observation density `reference` gives, summed with compensation, at
// the point `at` gives (the first parameter's raw value per group, then the
// second parameter). `collapsed` is false when the term was not rewritten.
struct ReferenceErrors {
  double before = 1, after = 1;
  bool collapsed = false;
};

// Neumaier's compensated sum.
struct Compensated {
  double sum = 0, carry = 0;
  void add(double x) {
    const double t = sum + x;
    carry += std::abs(sum) >= std::abs(x) ? (sum - t) + x : (x - t) + sum;
    sum = t;
  }
  double value() const { return sum + carry; }
};

template <class At, class Reference>
static ReferenceErrors family_errors(const FamilyCase& c, const FamilyModel& o,
                                     At at, Reference reference) {
  const Model m = family_model(c, o);
  Model collapsed = m;
  collapse_observations(collapsed.g, collapsed.fills, collapsed.terms,
                        collapsed.roots);
  const double b = at(o.groups);
  Compensated want[6];
  for (int i = 0; i < o.n; ++i) {
    const int group = i % o.groups;
    // The first parameter as the graph's own op rounds it.
    const double raw = at(group);
    const double first = c.first == 'e'   ? std::exp(raw)
                         : c.first == 'p' ? 1 / (1 + std::exp(-raw))
                                          : raw;
    double r[3];
    reference(c, family_y(c, i, o.n), 6, first, b, r);
    const double chain = c.first == 'e'   ? first
                         : c.first == 'p' ? first * (1 - first)
                                          : 1.0;
    want[0].add(r[0]);
    want[1 + group].add(r[1] * chain);
    want[1 + o.groups].add(r[2]);
  }
  const size_t values = 1 + (size_t)o.groups + (c.parameters == 2 ? 1 : 0);
  const auto error = [&](const std::vector<double>& got) {
    if (got.size() != values) return 1.0;
    double scale = 1, diff = 0;
    for (size_t k = 1; k < values; ++k) {
      scale = std::max(scale, std::abs(want[k].value()));
      diff = std::max(diff, std::abs(got[k] - want[k].value()));
    }
    return std::max(diff / scale, std::abs(got[0] - want[0].value()) /
                                      std::max(1.0, std::abs(want[0].value())));
  };
  ReferenceErrors e;
  e.before = error(evaluate_at(m, at));
  e.after = error(evaluate_at(collapsed, at));
  e.collapsed = count_opcode(collapsed.g, OP_FAMILY_GROUPED_LPDF) == 1;
  return e;
}

// The sums stand in for the observations without losing accuracy: many
// observations, parameters where the terms are large and cancel, against
// the per-observation density summed in extended precision.
static void test_families_against_a_reference() {
#if LDBL_MANT_DIG >= 64
  for (const FamilyCase& c : kFamilies) {
    FamilyModel o;
    o.n = 4000;
    // Parameters in slot order: a[0..3], then the second parameter.
    const auto at = [&](int64_t i) {
      if (i >= o.groups) return 37.5;
      return c.first == 'e' ? 3.0 + 0.5 * (double)i : -4.0 + 2.5 * (double)i;
    };
    const ReferenceErrors e =
        family_errors(c, o, at,
                      [](const FamilyCase& fc, double y, double trials,
                         double a, double b, double out[3]) {
                        long double r[3];
                        family_reference(fc, y, trials, a, b, r);
                        for (int k = 0; k < 3; ++k) out[k] = (double)r[k];
                      });
    // Not worse than the gate allows, and not much worse than the
    // per-observation sum it replaces.
    if (!e.collapsed || !(e.after <= 1e-13) ||
        !(e.after <= std::max(4 * e.before, 2e-15))) {
      ++failures;
      std::printf(
          "FAIL %s against a reference: off by %.3g, the original "
          "by %.3g\n",
          c.name, e.after, e.before);
    }
  }
#endif
}

// Logits beyond +/-20, where Stan Math drops exp(-|theta|) from the log
// probability of the less likely outcome and from both partials. The
// uncollapsed kernels keep it, and so must the per-group sums: dropping it
// is an error of up to exp(-20) per observation, which a few thousand
// observations make visible in the gradient. The reference forms each
// observation's terms from exp(-|theta|), which neither overflows nor
// cancels, so double precision is enough on every platform.
static void logit_reference(const FamilyCase& c, double y, double trials,
                            double a, double, double out[3]) {
  const double total = c.opcode == OP_BINOMIAL_LOGIT_LPMF ? trials : 1;
  const double e = std::exp(-std::abs(a)), l = std::log1p(e);
  const double log_p = a >= 0 ? -l : a - l;   // log inv_logit(a)
  const double log_q = a >= 0 ? -a - l : -l;  // log(1 - inv_logit(a))
  const double p = a >= 0 ? 1 / (1 + e) : e / (1 + e);
  out[0] = std::lgamma(total + 1) - std::lgamma(y + 1) -
           std::lgamma(total - y + 1) + y * log_p + (total - y) * log_q;
  out[1] = y - total * p;
  out[2] = 0;
}

static void test_logit_families_in_the_tails() {
  for (const FamilyCase& c : kFamilies) {
    if (c.opcode != OP_BERNOULLI_LOGIT_LPMF &&
        c.opcode != OP_BINOMIAL_LOGIT_LPMF)
      continue;
    FamilyModel o;
    o.n = 4000;
    const auto at = [](int64_t i) {
      static const double theta[4] = {-21.0, -25.5, 20.5, 23.75};
      return i < 4 ? theta[i] : 0.0;
    };
    const ReferenceErrors e = family_errors(c, o, at, logit_reference);
    if (!e.collapsed || !(e.after <= 1e-14)) {
      ++failures;
      std::printf("FAIL %s in the tails: off by %.3g, the original by %.3g\n",
                  c.name, e.after, e.before);
    }
  }
}

static void test_families() {
  for (const FamilyCase& c : kFamilies) {
    expect_family("full density", c, {});
    {
      FamilyModel o;
      o.propto = true;
      expect_family("propto", c, o);
    }
    if (c.parameters == 2) {
      FamilyModel o;
      o.second_is_data = true;
      expect_family("full density, second parameter data", c, o);
      o.propto = true;
      expect_family("propto, second parameter data", c, o);
    }
    if (c.opcode == OP_BINOMIAL_LPMF || c.opcode == OP_BINOMIAL_LOGIT_LPMF) {
      FamilyModel o;
      o.vector_trials = true;
      expect_family("a trial count per observation", c, o);
    }
    {
      // The loop as re-roll may leave it: the groups are found once over
      // all of it.
      FamilyModel o;
      o.propto = true;
      o.pieces = 2;
      o.scalars = 4;
      expect_family("two chunks and a scalar remainder", c, o);
      o.pieces = 0;
      o.scalars = o.n;
      expect_family("one scalar term per observation", c, o);
    }
  }
}

// ---- locations affine in a few values --------------------------------------

struct Regression {
  int n = 60;
  uint16_t opcode = OP_NORMAL_LPDF;
  uint8_t variant = DensityMode::all_active(3).byte();
  bool repeat_a_column = false;  // a rank-deficient design
  bool by_fma = false;           // alpha + beta0 * x0 + ..., one op per term
  double shift = 0;              // added to the data as an intercept offset
};

constexpr int kColumns = 3;
static const double kTruth[kColumns + 1] = {0.7, -1.1, 0.4, 0.25};  // +alpha

static double design(const Regression& c, int i, int col) {
  if (c.repeat_a_column && col == 2) col = 0;
  return std::sin(0.37 * (i + 1) * (col + 1)) + 0.1 * col;
}

// y ~ normal(alpha + X * beta, sigma) with no two rows of X alike.
// Parameters in slot order: beta[0..2], alpha, sigma.
static Model regression(const Regression& c) {
  Model m;
  const int beta = m.g.add_slot(kColumns, true);
  const int alpha = m.g.add_slot(1, true), sigma = m.g.add_slot(1, true);
  std::vector<double> x((size_t)(kColumns * c.n)), yv;
  for (int i = 0; i < c.n; ++i) {
    double mean = kTruth[kColumns] + c.shift;
    for (int col = 0; col < kColumns; ++col) {
      x[(size_t)(col * c.n + i)] = design(c, i, col);
      mean += kTruth[col] * design(c, i, col);
    }
    const double noise = 0.05 * std::cos(1.3 * i);
    yv.push_back(c.opcode == OP_LOGNORMAL_LPDF ? std::exp(mean + noise)
                                               : mean + noise);
  }
  const int y = data_slot(m, yv);
  int mu;
  if (c.by_fma) {
    mu = alpha;
    for (int col = 0; col < kColumns; ++col) {
      const int xc =
          data_slot(m, std::vector<double>(x.begin() + col * c.n,
                                           x.begin() + (col + 1) * c.n));
      const int b = m.g.add_slot(1, false), next = m.g.add_slot(c.n, false);
      m.g.add_op(OP_INDEX, {beta}, b, {col});
      m.g.add_op(OP_FMA, {b, xc, mu}, next);
      mu = next;
    }
  } else {
    const int xs = data_slot(m, x);
    const int xb = m.g.add_slot(c.n, false);
    mu = m.g.add_slot(c.n, false);
    m.g.add_op(OP_MATVEC, {xs, beta}, xb, {c.n, kColumns});
    m.g.add_op(OP_ADD, {xb, alpha}, mu);
  }
  if (c.shift != 0) {
    const int by = data_slot(m, {c.shift});
    const int shifted = m.g.add_slot(c.n, false);
    m.g.add_op(OP_ADD, {mu, by}, shifted);
    mu = shifted;
  }
  const int lp = m.g.add_slot(1, false);
  m.g.add_op(c.opcode, {y, mu, sigma}, lp);
  m.g.ops.back().variant = c.variant;
  m.terms = {lp};
  return m;
}

static void expect_linear(const char* what, const Regression& c) {
  const Collapsed r = collapse(regression(c));
  const Graph& g = r.model.g;
  const Op* op = find_op(g, OP_LINEAR_GAUSSIAN_LPDF);
  const bool linear =
      r.stats.linear_terms == 1 && op != nullptr &&
      count_opcode(g, c.opcode) == 0 && count_opcode(g, OP_MATVEC) == 0 &&
      count_opcode(g, OP_FMA) == 0 &&
      g.slots[(size_t)op->in[1]].len == kColumns + 1 &&
      r.report.terms.size() == 1 && r.report.terms[0].evaluator != nullptr &&
      std::strcmp(r.report.terms[0].evaluator, "linear") == 0;
  if (!linear || !r.same_values) {
    ++failures;
    std::printf("FAIL %s: %s\n", what,
                linear ? "values differ" : "not rewritten as expected");
  }
}

static void test_linear_gaussian() {
  expect_linear("regression, full density", {});
  {
    Regression c;
    c.variant = 0x86;
    expect_linear("regression, propto", c);
  }
  {
    Regression c;
    c.by_fma = true;
    c.variant = 0x86;
    expect_linear("regression built term by term", c);
  }
  {
    // Two equal columns: the form is exact for any centre, so rank does
    // not matter.
    Regression c;
    c.repeat_a_column = true;
    expect_linear("rank-deficient regression", c);
  }
  {
    Regression c;
    c.opcode = OP_LOGNORMAL_LPDF;
    expect_linear("lognormal regression, full density", c);
    c.variant = 0x86;
    expect_linear("lognormal regression, propto", c);
  }
}

// Near the mode, where the residuals are small beside the data, against the
// observations summed in extended precision.
static void test_linear_gaussian_near_the_mode() {
#if LDBL_MANT_DIG >= 64
  for (const double shift : {0.0, 1e3, 1e6}) {
    for (const bool rank_deficient : {false, true}) {
      Regression c;
      c.shift = shift;
      c.repeat_a_column = rank_deficient;
      Model m = regression(c);
      const std::vector<double> yv = m.fills[0].second;
      collapse_observations(m.g, m.fills, m.terms, m.roots);
      expect_true("near mode: rewritten",
                  count_opcode(m.g, OP_LINEAR_GAUSSIAN_LPDF) == 1);
      const double sigma = 0.05;
      const auto at = [&](int64_t i) {
        return i == kColumns + 1 ? sigma : kTruth[i] * 1.001;
      };
      const std::vector<double> got = evaluate_at(m, at);
      long double lp = 0, d_sigma = 0, d[kColumns + 1] = {0, 0, 0, 0};
      for (int i = 0; i < c.n; ++i) {
        // The shift comes off the observation first, exactly, so the
        // reference keeps its precision for the residual.
        long double mu = at(kColumns);
        for (int col = 0; col < kColumns; ++col)
          mu += (long double)at(col) * design(c, i, col);
        const long double z =
            ((long double)yv[(size_t)i] - (long double)shift - mu) / sigma;
        lp += -std::log((long double)sigma) - 0.5L * z * z -
              0.918938533204672741780329736406L;
        for (int col = 0; col < kColumns; ++col)
          d[col] += z / sigma * design(c, i, col);
        d[kColumns] += z / sigma;
        d_sigma += (z * z - 1) / sigma;
      }
      const std::vector<double> want{(double)lp,   (double)d[0],
                                     (double)d[1], (double)d[2],
                                     (double)d[3], (double)d_sigma};
      double scale = 1, diff = 0;
      for (size_t k = 1; k < want.size(); ++k) {
        scale = std::max(scale, std::abs(want[k]));
        diff = std::max(diff, std::abs(got[k] - want[k]));
      }
      // The reference forms the shifted location exactly; the form's own
      // error is a few units in the last place of the largest entry.
      const bool ok = got.size() == want.size() && diff <= 1e-13 * scale &&
                      std::abs(got[0] - want[0]) <=
                          1e-13 * std::max(1.0, std::abs(want[0]));
      if (!ok) {
        ++failures;
        std::printf(
            "FAIL near mode, shift %g, rank deficient %d: gradient "
            "off by %.3g of its largest entry, lp by %.3g\n",
            shift, (int)rank_deficient, diff / scale,
            std::abs(got[0] - want[0]) / std::max(1.0, std::abs(want[0])));
      }
    }
  }
#endif
}

// normal_id_glm(y | X, alpha, beta, sigma) is the same term with its
// locations already written as a design times a vector.
static Model glm_regression(uint8_t variant, int n = 60) {
  Regression c;
  c.n = n;
  Model m;
  const int beta = m.g.add_slot(kColumns, true);
  const int alpha = m.g.add_slot(1, true), sigma = m.g.add_slot(1, true);
  std::vector<double> x((size_t)(kColumns * n)), yv;
  for (int i = 0; i < n; ++i) {
    double mean = kTruth[kColumns];
    for (int col = 0; col < kColumns; ++col) {
      x[(size_t)(col * n + i)] = design(c, i, col);
      mean += kTruth[col] * design(c, i, col);
    }
    yv.push_back(mean + 0.05 * std::cos(1.3 * i));
  }
  const int y = data_slot(m, yv), xs = data_slot(m, x);
  const int lp = m.g.add_slot(1, false);
  stanli::testutil::add_density(m.g, OP_NORMAL_ID_GLM_LPDF,
                                {y, xs, alpha, beta, sigma}, lp,
                                testutil::glm_idata({}, n, kColumns));
  m.g.ops.back().variant = variant;
  m.terms = {lp};
  return m;
}

static void test_linear_gaussian_from_a_glm() {
  // Activity bits: alpha, beta, sigma; then the same under propto.
  for (const uint8_t variant : {uint8_t{0x1c}, uint8_t{0x9c}}) {
    const Collapsed r = collapse(glm_regression(variant));
    const Graph& g = r.model.g;
    const Op* op = find_op(g, OP_LINEAR_GAUSSIAN_LPDF);
    expect_true("glm: one quadratic form over four values",
                r.stats.linear_terms == 1 && op != nullptr &&
                    count_opcode(g, OP_NORMAL_ID_GLM_LPDF) == 0 &&
                    g.slots[(size_t)op->in[1]].len == kColumns + 1);
    expect_true("glm: same values", r.same_values);
  }
  {
    const Model m = glm_regression(0x1c);
    Model collapsed = m;
    collapse_observations(collapsed.g, collapsed.fills, collapsed.terms,
                          collapsed.roots);
    // Parameter 4 is the scale here.
    const auto message = [](Model model) {
      testutil::reduce_into_result(model.g, model.terms);
      try {
        testutil::run_grad(std::move(model.g), model.fills,
                           [](int64_t i) { return i == 4 ? -0.5 : 0.5; });
      } catch (const std::exception& e) {
        return std::string(e.what());
      }
      return std::string();
    };
    const std::string before = message(m);
    expect_true("glm: the original rejects a negative scale", !before.empty());
    expect_true("glm: same message", message(collapsed) == before);
  }
  {
    // Too few observations for the design to be worth factoring.
    const Collapsed r = collapse(glm_regression(0x1c, 12));
    expect_true("short glm: untouched", r.stats.linear_terms == 0);
  }
}

// The GLMs over integer outcomes, with a design of `distinct` different
// rows: y ~ glm(X, alpha, beta), the intercept one value or one per row.
static Model count_glm(uint16_t opcode, bool propto, bool intercept_per_row,
                       int n = 64, int distinct = 4) {
  Model m;
  const int beta = m.g.add_slot(2, true);
  const int a = m.g.add_slot(intercept_per_row ? 2 : 1, true);
  const int phi = m.g.add_slot(1, true);
  std::vector<double> x((size_t)(2 * n));
  std::vector<int> idata, trials, group;
  for (int i = 0; i < n; ++i) {
    const int r = i % distinct;
    x[(size_t)i] = 0.25 * (r % 2) - 0.1;
    x[(size_t)(n + i)] = 0.5 * (r / 2);
    group.push_back(r % 2);
    // Outcomes that differ within a row, except for the density that has
    // no statistic and needs whole rows to repeat.
    const bool by_rows = opcode == OP_NEG_BINOMIAL_2_LOG_GLM_LPMF;
    const int y = by_rows ? r % 3 : (i / distinct) % 3;
    idata.push_back(opcode == OP_BERNOULLI_LOGIT_GLM_LPMF ? y % 2 : y);
    trials.push_back(2 + i % 3);
  }
  if (opcode == OP_BINOMIAL_LOGIT_GLM_LPMF)
    idata.insert(idata.end(), trials.begin(), trials.end());
  append_glm_layout(idata, n, 2, 0);
  const int xs = data_slot(m, x);
  int alpha = a;
  if (intercept_per_row) {
    alpha = m.g.add_slot(n, false);
    m.g.add_op(OP_GATHER, {a}, alpha, group);
  }
  const int lp = m.g.add_slot(1, false);
  if (opcode == OP_NEG_BINOMIAL_2_LOG_GLM_LPMF)
    m.g.add_op(opcode, {xs, alpha, beta, phi}, lp, idata);
  else
    m.g.add_op(opcode, {xs, alpha, beta}, lp, idata);
  // Activity bits: alpha, beta and the precision.
  m.g.ops.back().variant = propto ? 0x8e : 0x0e;
  m.terms = {lp};
  return m;
}

static void test_count_glms() {
  for (const uint16_t opcode :
       {(uint16_t)OP_BERNOULLI_LOGIT_GLM_LPMF,
        (uint16_t)OP_POISSON_LOG_GLM_LPMF, (uint16_t)OP_BINOMIAL_LOGIT_GLM_LPMF,
        (uint16_t)OP_NEG_BINOMIAL_2_LOG_GLM_LPMF}) {
    const bool by_rows = opcode == OP_NEG_BINOMIAL_2_LOG_GLM_LPMF;
    for (const bool propto : {false, true})
      for (const bool per_row : {false, true}) {
        const Model m = count_glm(opcode, propto, per_row);
        const Collapsed c = collapse(m);
        const Graph& g = c.model.g;
        const Op* product = find_op(g, OP_MATVEC);
        expect_true("count glm: the predictor of four rows",
                    count_opcode(g, opcode) == 0 && product != nullptr &&
                        g.slots[(size_t)product->out].len == 4 &&
                        c.stats.rows == 4 && c.stats.observations == 64);
        expect_true("count glm: by groups, or by rows without a statistic",
                    by_rows ? c.stats.vector_terms == 1 &&
                                  out_len(g, OP_NEG_BINOMIAL_2_LOG_LPMF) == 4
                            : c.stats.statistic_terms == 1 &&
                                  count_opcode(g, OP_FAMILY_GROUPED_LPDF) == 1);
        expect_true("count glm: no full-length intercept left",
                    !per_row || out_len(g, OP_GATHER) == 4);
        expect_true("count glm: same values", c.same_values);
        // A weight that is not finite is an error either way.
        const auto fails = [](Model model) {
          testutil::reduce_into_result(model.g, model.terms);
          try {
            testutil::run_grad(std::move(model.g), model.fills, [](int64_t i) {
              return i == 0 ? std::numeric_limits<double>::infinity() : 0.5;
            });
          } catch (const std::domain_error&) {
            return true;
          }
          return false;
        };
        expect_true("count glm: an infinite weight is rejected before",
                    fails(m));
        expect_true("count glm: and after", fails(c.model));
      }
    {
      // Every row its own: nothing to gain.
      const Collapsed c = collapse(count_glm(opcode, false, false, 64, 64));
      expect_true("count glm, no repeated rows: untouched",
                  count_opcode(c.model.g, opcode) == 1 &&
                      c.report.terms.size() == 1 &&
                      refused(c.report.terms[0], "too few repeated rows"));
    }
    {
      const Collapsed c = collapse(count_glm(opcode, false, false, 12));
      expect_true("short count glm: untouched",
                  count_opcode(c.model.g, opcode) == 1 &&
                      refused(c.report.terms[0], "too few observations"));
    }
  }
}

// A location that is not affine in few values stays with the group form.
static void test_linear_gaussian_left_to_groups() {
  const Collapsed r = collapse(normal_by_group({}));
  expect_true("indicator design: grouped, not linear",
              r.stats.linear_terms == 0 && r.stats.statistic_terms == 1);
}

static void test_left_alone() {
  {
    const Model m = counts_by_group(kCollapseMinObservations - 1);
    const Collapsed c = collapse(m);
    expect_true(
        "short term: untouched",
        c.stats.vector_terms == 0 && c.model.g.ops.size() == m.g.ops.size());
    expect_true("short term: says why",
                c.report.terms.size() == 1 &&
                    refused(c.report.terms[0], "too few observations"));
  }
  {
    // Four rows of sixty-four would do; four of twenty does not pay for a
    // recorder call per row.
    Model m;
    const int b = m.g.add_slot(1, true), phi = m.g.add_slot(1, true);
    std::vector<double> x;
    std::vector<int> y;
    for (int i = 0; i < kN; ++i) {
      x.push_back(0.5 * (i % 2));
      y.push_back((i / 2) % 2 ? 3 : 1);
    }
    const int xs = data_slot(m, x);
    const int mu = m.g.add_slot(kN, false), lp = m.g.add_slot(1, false);
    m.g.add_op(OP_MUL, {b, xs}, mu);
    stanli::testutil::add_density(m.g, OP_NEG_BINOMIAL_2_LOG_LPMF, {mu, phi},
                                  lp, y);
    m.terms = {lp};
    const Collapsed c = collapse(m);
    expect_true("recorder density: untouched", c.stats.vector_terms == 0);
    expect_true("recorder density: says why",
                c.report.terms.size() == 1 && c.report.terms[0].rows == 4 &&
                    refused(c.report.terms[0], "too few repeated rows"));
  }
  SKIP_WITHOUT_DEBUG_SWITCHES();
  {
    test_setenv("STANLI_NO_COLLAPSE", "1");
    const Model m = counts_by_group(kWide);
    const Collapsed c = collapse(m);
    test_unsetenv("STANLI_NO_COLLAPSE");
    expect_true(
        "disabled: untouched",
        c.stats.vector_terms == 0 && c.model.g.ops.size() == m.g.ops.size());
  }
}

// ---- what the analysis reports ---------------------------------------------

static CollapseReport analyze(const Model& m) {
  return analyze_collapse(m.g, m.fills, m.terms);
}

// y[n] ~ normal(a[group[n]], sigma): every row differs by its variate, so
// weighting has nothing to merge; the groups are for the statistic form.
static void test_reports_rows_and_groups() {
  Model m;
  const int a = m.g.add_slot(3, true), sigma = m.g.add_slot(1, true);
  const int y = data_slot(m, distinct_y(kN));
  const int mu = m.g.add_slot(kN, false), lp = m.g.add_slot(1, false);
  std::vector<int> group;
  for (int i = 0; i < kN; ++i) group.push_back(i % 3);
  m.g.add_op(OP_GATHER, {a}, mu, group);
  const int dens =
      stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
  m.terms = {lp};
  const CollapseReport r = analyze(m);
  expect_true("report: one term", r.terms.size() == 1);
  if (r.terms.size() != 1) return;
  const CollapseTerm& t = r.terms[0];
  expect_true("report: names the density op", t.op == dens && t.ops == 1);
  expect_true("report: twenty observations, twenty rows",
              t.n == kN && t.rows == kN);
  expect_true("report: three groups", t.groups == 3 && t.variate_is_data);
  expect_true("report: collapses by groups",
              t.refusal == nullptr && t.evaluator != nullptr &&
                  std::strcmp(t.evaluator, "groups") == 0);
}

// Data are compared bitwise: -0.0 and 0.0 are different rows.
static void test_data_equality_is_bitwise() {
  Model m;
  const int b = m.g.add_slot(1, true), sigma = m.g.add_slot(1, true);
  std::vector<double> x(kN, 0.0);
  for (int i = 0; i < kN; i += 2) x[(size_t)i] = -0.0;
  const int xs = data_slot(m, x);
  const int y = data_slot(m, distinct_y(kN));
  const int mu = m.g.add_slot(kN, false), lp = m.g.add_slot(1, false);
  m.g.add_op(OP_MUL, {b, xs}, mu);
  stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
  m.terms = {lp};
  const CollapseReport r = analyze(m);
  expect_true("signed zero: two groups",
              r.terms.size() == 1 && r.terms[0].groups == 2);
}

// A predictor copied into a declared vector and read back in pieces.
static void test_slices_carry_values() {
  Model m;
  const int a = m.g.add_slot(2, true), sigma = m.g.add_slot(1, true);
  const int y = data_slot(m, distinct_y(kN));
  const int picked = m.g.add_slot(kN, false);
  const int decl = data_slot(
      m, std::vector<double>(2 * kN, std::numeric_limits<double>::quiet_NaN()));
  const int stored = m.g.add_slot(2 * kN, false);
  const int evens = m.g.add_slot(kN, false), tail = m.g.add_slot(kN, false);
  const int lp1 = m.g.add_slot(1, false), lp2 = m.g.add_slot(1, false);
  std::vector<int> group;
  for (int i = 0; i < kN; ++i) group.push_back(i % 2);
  m.g.add_op(OP_GATHER, {a}, picked, group);
  // Even positions, then the second half: both hold gathered values.
  m.g.add_op(OP_SET_SLICE_STRIDED, {decl, picked}, stored, {0, 2});
  m.g.add_op(OP_SET_SLICE_INPLACE, {stored, picked}, stored, {kN});
  m.g.add_op(OP_SLICE_STRIDED, {stored}, evens, {0, 2});
  m.g.add_op(OP_SLICE, {stored}, tail, {kN});
  stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, evens, sigma}, lp1);
  stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, tail, sigma}, lp2);
  m.terms = {lp1, lp2};
  const CollapseReport r = analyze(m);
  // Each term, and then the two pooled as one family.
  expect_true("slices: two terms and their family", r.terms.size() == 3);
  if (r.terms.size() != 3) return;
  expect_true("slices: the family has both terms' observations in two groups",
              r.terms[2].n == 2 * kN && r.terms[2].groups == 2);
  expect_true("slices: strided read sees two groups", r.terms[0].groups == 2);
  expect_true("slices: contiguous read sees two groups",
              r.terms[1].groups == 2);
}

// An op the analysis does not model keeps every row apart.
static void test_unknown_producer_keeps_rows_apart() {
  Model m;
  const int a = m.g.add_slot(kN, true), sigma = m.g.add_slot(1, true);
  const int y = data_slot(m, distinct_y(kN));
  const int mu = m.g.add_slot(kN, false), lp = m.g.add_slot(1, false);
  m.g.add_op(OP_SOFTMAX, {a}, mu);
  stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, lp);
  m.terms = {lp};
  const CollapseReport r = analyze(m);
  expect_true("unknown: twenty groups",
              r.terms.size() == 1 && r.terms[0].groups == kN);
}

// A density of data alone is a constant, not a likelihood term.
static void test_data_only_density_is_not_a_term() {
  Model m;
  const int p = m.g.add_slot(1, true);
  const int y = data_slot(m, distinct_y(kN));
  const int mu = data_slot(m, {0.0}), sigma = data_slot(m, {1.0});
  const int c = m.g.add_slot(1, false), lp = m.g.add_slot(1, false);
  stanli::testutil::add_density(m.g, OP_NORMAL_LPDF, {y, mu, sigma}, c);
  m.g.add_op(OP_SQUARE, {p}, lp);
  m.terms = {c, lp};
  expect_true("data-only density: no terms", analyze(m).terms.empty());
}

static void test_audit_regressions() {
  // 1. Nearly-collinear design must refuse linear_gaussian collapse rather than
  //    losing gradient precision to cancellation.
  {
    const int n = 60;
    Model m;
    const int y = data_slot(m, std::vector<double>(n));
    const int x = data_slot(m, std::vector<double>(n * 2));
    for (int i = 0; i < n; ++i) {
      const double x0 = std::sin(0.3 * (i + 1));
      const double x1 = x0 + 1e-8 * std::cos(0.7 * (i + 1));
      m.fills[1].second[(size_t)i] = x0;
      m.fills[1].second[(size_t)(n + i)] = x1;
      m.fills[0].second[(size_t)i] = 1.0 + 2.0 * x0 - 0.5 * x1 + 0.01 * (i % 5);
    }
    const int alpha = m.g.add_slot(1, true);
    const int beta = m.g.add_slot(2, true);
    const int sigma = m.g.add_slot(1, true);
    const int lp = m.g.add_slot(1, false);
    m.g.add_op(OP_NORMAL_ID_GLM_LPDF, {y, x, alpha, beta, sigma}, lp,
               {n, 2, 0});
    m.g.ops.back().variant = 0x1c;
    m.terms = {lp};
    const Collapsed r = collapse(m);
    expect_true("nearly collinear design refuses linear collapse",
                r.stats.linear_terms == 0);
    expect_true("nearly collinear design preserves values", r.same_values);
  }
  // 2. Extreme data (+/-1e160) whose squared deviations overflow must refuse
  //    collapse cleanly instead of emitting NaN sufficient statistics.
  {
    NormalByGroup c;
    Model m = normal_by_group(c);
    for (size_t i = 0; i < m.fills[0].second.size(); ++i)
      m.fills[0].second[i] = (i % 2 == 0) ? 1e160 : -1e160;
    const Collapsed r = collapse(m);
    expect_true("1e160 data refuses statistic collapse",
                r.stats.statistic_terms == 0 && r.stats.linear_terms == 0);
  }
  // 3. kFamilyBinomial at x = 1.0 with s2 != 0 must produce -inf gradient.
  {
    const double stats[3] = {1.0, 0.0, 2.0};
    const double constant = 0.0;
    const double x = 1.0;
    double out = 0.0, dx = 0.0, scratch[1] = {};
    int idata[1] = {kFamilyBinomial};
    KernelCtx ctx{};
    ctx.n_in = 3;
    ctx.in[0] = {const_cast<double*>(stats), 3};
    ctx.in[1] = {const_cast<double*>(&constant), 1};
    ctx.in[2] = {const_cast<double*>(&x), 1};
    ctx.out = {&out, 1};
    ctx.out_adj = 1.0;
    ctx.in_adj[2] = {&dx, 1};
    ctx.scratch = scratch;
    ctx.idata = idata;
    ctx.n_idata = 1;
    ctx.variant = kFamilyFirstActive;
    const Kernel* k = find_kernel(OP_FAMILY_GROUPED_LPDF);
    expect_true("family grouped kernel exists", k != nullptr);
    if (k) {
      k->forward(ctx);
      k->backward(ctx);
      expect_true("binomial x=1 s2!=0 gives -inf grad",
                  std::isinf(dx) && dx < 0.0);
    }
  }
  // 4. OP_NEG_BINOMIAL_2_LOG_GLM_LPMF under propto with inactive phi must match
  //    uncollapsed log probability (not add spurious lgamma(y+1)).
  {
    const int n = 60, cols = 2, distinct = 3;
    Model m;
    std::vector<double> x_data((size_t)(n * cols));
    std::vector<int> y_data((size_t)n);
    for (int i = 0; i < n; ++i) {
      const int g = i % distinct;
      x_data[(size_t)i] = 0.5 * g - 0.5;
      x_data[(size_t)(n + i)] = (g == 1) ? 1.0 : -0.25;
      y_data[(size_t)i] = 2 + g;
    }
    const int x = data_slot(m, x_data);
    const int alpha = m.g.add_slot(1, true);
    const int beta = m.g.add_slot(cols, true);
    const int phi = data_slot(m, {2.5});
    const int lp = m.g.add_slot(1, false);
    std::vector<int> idata = y_data;
    idata.push_back(n);
    idata.push_back(cols);
    idata.push_back(0);
    m.g.add_op(OP_NEG_BINOMIAL_2_LOG_GLM_LPMF, {x, alpha, beta, phi}, lp,
               idata);
    // Active alpha+beta (0x6), data phi (bit 3 clear), propto=true.
    m.g.ops.back().variant = DensityMode{0x6u, false, true}.byte();
    m.terms = {lp};
    const Collapsed r = collapse(m);
    expect_true("nb2_log_glm propto inactive phi collapses",
                r.stats.vector_terms == 1);
    expect_true("nb2_log_glm propto inactive phi matches values",
                r.same_values);
  }
  // 5. OP_NEG_BINOMIAL_2_LOG_GLM_LPMF under propto with inactive alpha/beta
  //    and active phi must also match uncollapsed log probability.
  {
    const int n = 60, cols = 2, distinct = 3;
    Model m;
    std::vector<double> x_data((size_t)(n * cols));
    std::vector<int> y_data((size_t)n);
    for (int i = 0; i < n; ++i) {
      const int g = i % distinct;
      x_data[(size_t)i] = 0.5 * g - 0.5;
      x_data[(size_t)(n + i)] = (g == 1) ? 1.0 : -0.25;
      y_data[(size_t)i] = 2 + g;
    }
    const int x = data_slot(m, x_data);
    const int alpha = data_slot(m, {0.2});
    const int beta = data_slot(m, {0.4, -0.3});
    const int phi = m.g.add_slot(1, true);
    const int lp = m.g.add_slot(1, false);
    std::vector<int> idata = y_data;
    idata.push_back(n);
    idata.push_back(cols);
    idata.push_back(0);
    m.g.add_op(OP_NEG_BINOMIAL_2_LOG_GLM_LPMF, {x, alpha, beta, phi}, lp,
               idata);
    // Data x/alpha/beta, active phi (bit 3 set), propto=true.
    m.g.ops.back().variant = DensityMode{0x8u, false, true}.byte();
    m.terms = {lp};
    const Collapsed r = collapse(m);
    expect_true("nb2_log_glm propto inactive eta collapses",
                r.stats.vector_terms == 1);
    expect_true("nb2_log_glm propto inactive eta matches values",
                r.same_values);
  }
}

int main() {
  test_audit_regressions();
  test_gathered_predictor();
  test_expanding_gather_reads_the_short_vector();
  test_equal_length_transform_moves_to_the_rows();
  test_roots_stay();
  test_shared_predictor();
  test_one_row();
  test_scalar_chains();
  test_scalar_chains_become_vector_ops();
  test_copied_predictor();
  test_real_variate_rows();
  test_matvec_rows();
  test_a_later_store();
  test_unrestricted_argument();
  test_element_updates_die_with_their_rows();
  test_scalar_terms();
  test_scalar_terms_equal_by_slot();
  test_scalar_terms_mixed_counts();
  test_mixture_terms();
  test_grouped_normal();
  test_grouped_normal_shifted_data();
  test_grouped_normal_rejects();
  test_grouped_normal_refusals();
  test_grouped_normal_from_scalar_terms();
  test_scalar_family_locations_are_vectorized();
  test_chunks_of_one_loop_are_pooled();
  test_any_density_in_pieces_is_pooled();
  test_linear_gaussian_from_scalar_terms();
  test_families();
  test_families_against_a_reference();
  test_logit_families_in_the_tails();
  test_linear_gaussian();
  test_linear_gaussian_near_the_mode();
  test_linear_gaussian_from_a_glm();
  test_count_glms();
  test_linear_gaussian_left_to_groups();
  test_left_alone();
  test_reports_rows_and_groups();
  test_data_equality_is_bitwise();
  test_slices_carry_values();
  test_unknown_producer_keeps_rows_apart();
  test_data_only_density_is_not_a_term();
  return finish("test_collapse");
}
