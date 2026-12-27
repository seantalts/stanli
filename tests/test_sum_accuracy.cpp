// Kernels that reduce thousands of contributions into one value, held to the
// exact sum of those contributions. A pass that merges a loop of scalar calls
// into one vector call hands these kernels sums of 2,000 to 33,000 terms; a
// plain running sum then loses up to a few hundred ULP. The reference here
// adds the same doubles in double-double arithmetic, which is exact to far
// below one ULP of the result.
#include "density_ops.hpp"
#include "oplist.hpp"
#include "expect.hpp"

#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stan/math.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace stanli;

namespace {

constexpr int64_t kN = 5000;
// Two ULP leaves room for the rounding of the result and of each product.
constexpr uint64_t kUlp = 2;

std::vector<double> terms(int64_t n, double base, int64_t period) {
  std::vector<double> x((size_t)n);
  for (int64_t i = 0; i < n; ++i) x[(size_t)i] = base + 1.0 / (3 + i % period);
  return x;
}

// lp = sum(w .* t), so each element of t receives adjoint w[i].
int weighted_sum(OpList& g, int t, int w) {
  const int64_t n = g.slots[(size_t)t].len;
  const int prod = g.add_slot(n, false), lp = g.add_slot(1, false);
  g.add_op(OP_MUL, {t, w}, prod);
  g.add_op(OP_SUM_VEC, {prod}, lp);
  g.result_slot = lp;
  return lp;
}

// A broadcast scalar parameter s in an elementwise op over kN elements: its
// adjoint is the sum of kN contributions.
void test_broadcast_scalar_adjoints() {
  const std::vector<double> x = terms(kN, 0.1, 97);
  const std::vector<double> w = terms(kN, 0.7, 89);
  ExactSum sum_w, sum_wx;
  for (int64_t i = 0; i < kN; ++i) {
    sum_w.add(w[(size_t)i]);
    sum_wx.add_product(w[(size_t)i], x[(size_t)i]);
  }
  struct Case {
    const char* name;
    uint16_t opcode;
    int scalar_at;  // input position of s; the others are x (then x again)
    int n_in;
    double want;
  };
  const Case cases[] = {
      {"mul s*x", OP_MUL, 0, 2, sum_wx.value()},
      {"mul x*s", OP_MUL, 1, 2, sum_wx.value()},
      {"add s+x", OP_ADD, 0, 2, sum_w.value()},
      {"add x+s", OP_ADD, 1, 2, sum_w.value()},
      {"sub s-x", OP_SUB, 0, 2, sum_w.value()},
      {"sub x-s", OP_SUB, 1, 2, -sum_w.value()},
  };
  for (const Case& c : cases) {
    OpList g;
    const int s = g.add_slot(1, true);
    const int xs = g.add_slot(kN, false), ws = g.add_slot(kN, false);
    const int t = g.add_slot(kN, false);
    OpListOp op;
    op.opcode = c.opcode;
    op.out = t;
    op.n_in = c.n_in;
    for (int k = 0; k < c.n_in; ++k) op.in[k] = k == c.scalar_at ? s : xs;
    g.ops.push_back(op);
    weighted_sum(g, t, ws);
    OpListRunner ex(std::move(g));
    ex.param_ptr(s)[0] = 0.3;
    for (int64_t i = 0; i < kN; ++i) {
      ex.value_ptr(xs)[i] = x[(size_t)i];
      ex.value_ptr(ws)[i] = w[(size_t)i];
    }
    double grad = 0.0;
    ex.gradient(&grad);
    expect_ulp(std::string(c.name) + " scalar adjoint", grad, c.want, kUlp);
  }
}

// x[idx] with each element of a short x receiving hundreds of adjoints: idx
// cycling over x, as reroll emits for log(theta[doc[n], k]) over n; idx
// sorted, as for a group index; and x longer than scatter_add's lanes cover.
void test_gather_adjoints() {
  struct Case {
    const char* name;
    int64_t slots, n;
    bool sorted;
  };
  const Case cases[] = {{"cycling", 3, kN, false},
                        {"sorted", 4, kN, true},
                        {"many slots", 600, 600 * 40, false}};
  for (const Case& c : cases) {
    const std::vector<double> w = terms(c.n, 0.7, 89);
    std::vector<int> idx((size_t)c.n);
    std::vector<ExactSum> want((size_t)c.slots);
    for (int64_t i = 0; i < c.n; ++i) {
      idx[(size_t)i] = (int)(c.sorted ? i * c.slots / c.n : i % c.slots);
      want[(size_t)idx[(size_t)i]].add(w[(size_t)i]);
    }
    OpList g;
    const int x = g.add_slot(c.slots, true), xs = g.add_slot(c.n, false);
    const int ws = g.add_slot(c.n, false);
    g.add_op(OP_GATHER, {x}, xs, idx);
    weighted_sum(g, xs, ws);
    OpListRunner ex(std::move(g));
    for (int64_t j = 0; j < c.slots; ++j) ex.param_ptr(x)[j] = 0.5 + j;
    for (int64_t i = 0; i < c.n; ++i) ex.value_ptr(ws)[i] = w[(size_t)i];
    std::vector<double> grad((size_t)c.slots);
    ex.gradient(grad.data());
    for (int64_t j = 0; j < c.slots; ++j)
      expect_ulp(
          std::string("gather adjoint, ") + c.name + " " + std::to_string(j),
          grad[(size_t)j], want[(size_t)j].value(), kUlp);
  }
}

// An elementwise density (out[n] is observation n's lp) with a broadcast
// location: d/dmu of normal(y | mu = 0, sigma = 1) is y[n], so the adjoint
// of mu is the sum of y.
void test_elementwise_density_scalar_adjoint() {
  const std::vector<double> y = terms(kN, 0.2, 101);
  ExactSum want;
  for (double v : y) want.add(v);
  OpList g;
  const int ys = g.add_slot(kN, false), mu = g.add_slot(1, true);
  const int sigma = g.add_slot(1, false), out = g.add_slot(kN, false);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_NORMAL_LPDF, {ys, mu, sigma}, out);
  g.ops.back().variant =
      DensityMode{0x2u, /*elementwise=*/true, /*propto=*/false}.byte();
  g.add_op(OP_SUM_VEC, {out}, lp);
  g.result_slot = lp;
  OpListRunner ex(std::move(g));
  for (int64_t i = 0; i < kN; ++i) ex.value_ptr(ys)[i] = y[(size_t)i];
  ex.param_ptr(mu)[0] = 0.0;
  ex.value_ptr(sigma)[0] = 1.0;
  double grad = 0.0;
  ex.gradient(&grad);
  expect_ulp("elementwise normal broadcast mu adjoint", grad, want.value(),
             kUlp);
}

// ordered_logistic over kN observations that share one set of cut points.
// The reference takes each observation's cut-point gradient from Stan Math's
// scalar call and adds them exactly. A cut point receives positive terms from
// the category above it and negative ones from the category below, so the
// budget is in ULPs of the sum of their magnitudes: that is the scale at which
// any inexact sum, pairwise or compensated by Neumaier's rule, rounds them.
void test_ordered_logistic_cutpoints() {
  constexpr int kCuts = 3;
  std::vector<int> y((size_t)kN);
  std::vector<double> eta((size_t)kN);
  for (int64_t i = 0; i < kN; ++i) {
    y[(size_t)i] = 1 + (int)(i % (kCuts + 1));
    eta[(size_t)i] = -0.4 + 0.3 / (1 + i % 13);
  }
  const double cut_values[kCuts] = {-1.1, 0.35, 1.6};
  ExactSum want[kCuts], magnitude[kCuts];
  for (int64_t i = 0; i < kN; ++i) {
    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<stan::math::var, -1, 1> c(kCuts);
    for (int k = 0; k < kCuts; ++k) c(k) = cut_values[k];
    stan::math::var lp =
        stan::math::ordered_logistic_lpmf(y[(size_t)i], eta[(size_t)i], c);
    stan::math::grad(lp.vi_);
    for (int k = 0; k < kCuts; ++k) {
      want[k].add(c(k).adj());
      magnitude[k].add(std::abs(c(k).adj()));
    }
  }
  OpList g;
  const int ls = g.add_slot(kN, false), cs = g.add_slot(kCuts, true);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_ORDERED_LOGISTIC_LPMF, {ls, cs}, lp,
           testutil::vectorized_idata(y, kCuts, {1}, 0));
  g.ops.back().variant = 0x02u;
  g.result_slot = lp;
  OpListRunner ex(std::move(g));
  for (int64_t i = 0; i < kN; ++i) ex.value_ptr(ls)[i] = eta[(size_t)i];
  for (int k = 0; k < kCuts; ++k) ex.param_ptr(cs)[k] = cut_values[k];
  std::vector<double> grad(kCuts);
  ex.gradient(grad.data());
  for (int k = 0; k < kCuts; ++k)
    expect_ulp_of("ordered_logistic cut point " + std::to_string(k), grad[k],
                  want[k].value(), magnitude[k].value(), kUlp);
}

// The SUM_VEC that re-roll and partition build over the merged target terms.
void test_merged_term_sum() {
  const std::vector<double> x = terms(kN, -0.9, 91);
  ExactSum want;
  for (double v : x) want.add(v);
  OpList g;
  const int xs = g.add_slot(kN, true), lp = g.add_slot(1, false);
  g.add_op(OP_SUM_VEC, {xs}, lp);
  g.ops.back().variant = (uint8_t)SumGrouping::Pairwise;
  g.result_slot = lp;
  OpListRunner ex(std::move(g));
  for (int64_t i = 0; i < kN; ++i) ex.param_ptr(xs)[i] = x[(size_t)i];
  std::vector<double> grad((size_t)kN);
  const double value = ex.gradient(grad.data());
  expect_ulp("pairwise SUM_VEC value", value, want.value(), kUlp);
}

// Terms that cancel: pairs of x and nearly -x with magnitudes up to 1e8, in a
// fixed shuffled order, so that their sum is about 1e-8 of the largest term.
std::vector<double> cancelling_terms(int64_t n) {
  std::vector<double> x((size_t)n);
  uint64_t state = 0x9e3779b97f4a7c15ull;
  const auto next = [&state] {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(state >> 11) / 9007199254740992.0;  // [0, 1)
  };
  for (int64_t i = 0; i < n; ++i)
    x[(size_t)i] =
        i % 2 ? -x[(size_t)i - 1] + (next() - 0.5) : 1e8 * (next() - 0.5);
  for (int64_t i = n - 1; i > 0; --i)
    std::swap(x[(size_t)i], x[(size_t)(next() * (double)(i + 1))]);
  return x;
}

// sum() and mean() of more than kPlainSumMax values are compensated: within
// one ULP of the exact sum even when the terms cancel. Up to kPlainSumMax
// values add in order.
void test_sum_and_mean_values() {
  for (const int64_t n :
       {kPlainSumMax + 1, int64_t{46}, int64_t{750}, int64_t{3000}}) {
    const std::vector<double> x = cancelling_terms(n);
    ExactSum want;
    for (double v : x) want.add(v);
    const std::string at = " n=" + std::to_string(n);
    expect_ulp("sum_grouped" + at,
               sum_grouped(x.data(), n, SumGrouping::InOrder), want.value(), 1);
    for (const uint16_t opcode : {OP_SUM_VEC, OP_MEAN}) {
      OpList g;
      const int xs = g.add_slot(n, true), out = g.add_slot(1, false);
      g.add_op(opcode, {xs}, out);
      g.result_slot = out;
      OpListRunner ex(std::move(g));
      for (int64_t i = 0; i < n; ++i) ex.param_ptr(xs)[i] = x[(size_t)i];
      std::vector<double> grad((size_t)n);
      const double value = ex.gradient(grad.data());
      const bool mean = opcode == OP_MEAN;
      expect_ulp((mean ? "mean" : "sum") + at, value,
                 mean ? want.value() / (double)n : want.value(), 1);
      expect_eq((mean ? "mean adjoint" : "sum adjoint") + at, grad[0],
                mean ? 1.0 / (double)n : 1.0);
    }
  }
  // The cutoff: 32 cancelling terms are added in order, bit for bit, and 33
  // are compensated, where the plain sum is more than one ULP off.
  for (const int64_t n : {kPlainSumMax, kPlainSumMax + 1}) {
    const std::vector<double> x = cancelling_terms(n);
    double in_order = 0.0;
    for (double v : x) in_order += v;
    ExactSum want;
    for (double v : x) want.add(v);
    const double got = sum_grouped(x.data(), n, SumGrouping::InOrder);
    const std::string at = " n=" + std::to_string(n);
    expect_true("plain sum is off by more than one ULP" + at,
                ulp_distance(in_order, want.value()) > 1);
    if (n <= kPlainSumMax)
      expect_eq("in order" + at, got, in_order);
    else
      expect_ulp("compensated" + at, got, want.value(), 1);
  }
}

// Non-finite terms and zeros give what a plain sum gives.
void test_compensated_sum_edges() {
  const double inf = std::numeric_limits<double>::infinity();
  const auto plain = [](const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) s += v;
    return s;
  };
  std::vector<std::pair<std::string, std::vector<double>>> cases = {
      {"empty", {}},
      {"forty -0.0", std::vector<double>(40, -0.0)},
      {"forty +0.0", std::vector<double>(40, 0.0)},
      {"overflow", std::vector<double>(40, 1e308)},
  };
  std::vector<double> x(40, 1.0);
  x[7] = inf;
  cases.push_back({"one inf", x});
  x[12] = -inf;
  cases.push_back({"inf and -inf", x});
  x.assign(40, 1.0);
  x[13] = std::numeric_limits<double>::quiet_NaN();
  cases.push_back({"nan", x});
  for (const auto& [name, terms] : cases) {
    const double got = compensated_sum(terms.data(), (int64_t)terms.size());
    const double want = plain(terms);
    if (std::isnan(want))
      expect_eq_or_both_nan("compensated_sum " + name, got, want);
    else
      expect_true("compensated_sum " + name,
                  got == want && std::signbit(got) == std::signbit(want));
  }
}

// A summed integer-outcome density over kN observations, as re-roll and
// partition emit for a loop of scalar calls. The value is held to the exact
// sum of the scalar calls' values, which CmdStan adds one at a time. The
// gradient is held to Stan Math's vector call by the default tier's bound,
// and a rejection to its message.
template <typename Scalar, typename Vector>
void check_summed_density(const std::string& name, uint16_t opcode, bool propto,
                          const std::vector<int>& y, std::vector<double> arg,
                          double invalid, const Scalar& scalar,
                          const Vector& vector) {
  ExactSum want, magnitude;
  for (size_t i = 0; i < y.size(); ++i) {
    const double t = scalar(y[i], arg[i], propto);
    want.add(t);
    magnitude.add(std::abs(t));
  }
  const auto run = [&](const std::vector<double>& values,
                       std::vector<double>& grad) {
    OpList g;
    const int a = g.add_slot((int64_t)values.size(), true),
              lp = g.add_slot(1, false);
    g.add_op(opcode, {a}, lp, y);
    g.ops.back().variant = DensityMode{0x1u, false, propto}.byte();
    g.result_slot = lp;
    OpListRunner ex(std::move(g));
    for (size_t i = 0; i < values.size(); ++i) ex.param_ptr(a)[i] = values[i];
    grad.assign(values.size(), 0.0);
    return ex.gradient(grad.data());
  };
  const auto reference = [&](const std::vector<double>& values,
                             std::vector<double>& grad) {
    stan::math::nested_rev_autodiff nested;
    Eigen::Matrix<stan::math::var, -1, 1> a(values.size());
    for (size_t i = 0; i < values.size(); ++i) a(i) = values[i];
    stan::math::var lp = vector(y, a, propto);
    stan::math::grad(lp.vi_);
    grad.resize(values.size());
    for (size_t i = 0; i < values.size(); ++i) grad[i] = a(i).adj();
  };
  std::vector<double> grad, want_grad;
  const double value = run(arg, grad);
  reference(arg, want_grad);
  expect_ulp_of(name + " summed value", value, want.value(), magnitude.value(),
                kUlp);
  // The gradient by the default tier's bound (tools/hp/contract.py) with
  // Stan Math's vector call standing in for the true value: 20 ULP of the
  // largest entry. An entry such as poisson_log's n - exp(alpha) cancels,
  // and stanli's exp (block_math.hpp) need not round as libm's does.
  double floor = 0;
  for (double g : want_grad) floor = std::max(floor, std::abs(g));
  for (size_t i = 0; i < arg.size(); ++i)
    expect_ulp_of(name + " gradient " + std::to_string(i), grad[i],
                  want_grad[i], std::max(std::abs(want_grad[i]), floor), 20);

  arg[arg.size() / 2] = invalid;
  std::string got_error, want_error;
  try {
    run(arg, grad);
  } catch (const std::exception& e) {
    got_error = e.what();
  }
  try {
    reference(arg, want_grad);
  } catch (const std::exception& e) {
    want_error = e.what();
  }
  expect_true(name + " rejects as Stan Math does: " + got_error,
              !want_error.empty() && got_error == want_error);
}

void test_summed_densities() {
  std::vector<int> y((size_t)kN), count((size_t)kN);
  std::vector<double> theta((size_t)kN), alpha((size_t)kN);
  for (int64_t i = 0; i < kN; ++i) {
    y[(size_t)i] = (int)(i % 3 != 0);
    theta[(size_t)i] = 0.55 + 0.3 / (2 + i % 17);
    count[(size_t)i] = 3 + (int)(i % 7);
    alpha[(size_t)i] = 1.2 + 0.4 / (1 + i % 11);
  }
  for (bool propto : {false, true}) {
    const std::string form = propto ? " propto" : "";
    check_summed_density(
        "bernoulli" + form, OP_BERNOULLI_LPMF, propto, y, theta, 1.5,
        [](int n, double t, bool p) {
          return p ? stan::math::bernoulli_lpmf<true>(n, stan::math::var(t))
                         .val()
                   : stan::math::bernoulli_lpmf<false>(n, t);
        },
        [](const std::vector<int>& n, const auto& t, bool p) {
          return p ? stan::math::bernoulli_lpmf<true>(n, t)
                   : stan::math::bernoulli_lpmf<false>(n, t);
        });
    check_summed_density(
        "poisson_log" + form, OP_POISSON_LOG_LPMF, propto, count, alpha,
        std::nan(""),
        [](int n, double a, bool p) {
          return p ? stan::math::poisson_log_lpmf<true>(n, stan::math::var(a))
                         .val()
                   : stan::math::poisson_log_lpmf<false>(n, a);
        },
        [](const std::vector<int>& n, const auto& a, bool p) {
          return p ? stan::math::poisson_log_lpmf<true>(n, a)
                   : stan::math::poisson_log_lpmf<false>(n, a);
        });
  }
}

// A summed density over N elements whose arguments vary, against the true
// value of the whole sum. The arguments are exact doubles formed from the
// index, so the reference below sees the same values: for each case it is
// the sum of the per-element densities, computed with mpmath at 60 digits.
// A kernel that adds the parts of the density as separate sums, which then
// cancel, or that adds the terms in one running sum, is up to 22,000 ULP off
// on these cases. Each bound is the largest distance measured over the CI
// platforms on 2026-11-28, with the terms added pairwise. Where it is over
// 2, the parts of each element's own term cancel (n * log(lambda) - lambda -
// lgamma(n + 1) is about -6 from parts near 6900), and Stan Math's scalar
// call rounds those parts in the same way. Gamma's arguments take only 13
// values of alpha and 7 of beta near 1e10, so the rounding of each log(beta)
// and lgamma(alpha) is repeated over about 200 elements and multiplied by
// alpha: correctly rounded, they leave 47 ULP; Eigen's packet log without
// FMA (x86-64) adds about 230, and other libms' lgamma the rest of the 543
// measured on Windows x86-64 (75 on arm64).
double arg_a(int64_t i) { return (double)((i * 37) % 201 - 100); }
double arg_b(int64_t i) { return (double)((i * 29) % 101 - 50); }
double arg_c(int64_t i) { return (double)(i % 13); }
double arg_d(int64_t i) { return (double)(i % 7); }

struct TrueSumCase {
  const char* name;
  uint16_t opcode;
  int64_t n;
  double want;
  uint64_t max_ulp;
};

void test_summed_density_true_values() {
  const TrueSumCase cases[] = {
      {"bernoulli_logit", OP_BERNOULLI_LOGIT_LPMF, 2000,
       -6504.622307677573202386525, 2},
      {"poisson", OP_POISSON_LPMF, 2000, -12138.5576428057824963355, 52},
      {"poisson_log", OP_POISSON_LOG_LPMF, 8, -918.9020299469392449477898, 7},
      {"poisson_log", OP_POISSON_LOG_LPMF, 2000, -255798.662049096999934148, 6},
      {"binomial", OP_BINOMIAL_LPMF, 2000, -24039.95423138169612303532, 32},
      {"binomial_logit", OP_BINOMIAL_LOGIT_LPMF, 2000,
       -24027.18022987672436365123, 38},
      {"normal", OP_NORMAL_LPDF, 2000, -25434.95698719421373080841, 2},
      {"normal scalar sigma", OP_NORMAL_LPDF, 2000, -11254.79760653776499509325,
       2},
      {"cauchy", OP_CAUCHY_LPDF, 2000, -6880.483840063965535740378, 2},
      {"lognormal", OP_LOGNORMAL_LPDF, 2000, -5099.158547518417448360643, 2},
      {"beta", OP_BETA_LPDF, 2000, -73061611.0649074969871897, 17},
      {"gamma", OP_GAMMA_LPDF, 2000, -843974276743.0969954383133, 543},
      {"student_t", OP_STUDENT_T_LPDF, 2000, -6741.132884509917714056672, 4},
      {"ordered_logistic", OP_ORDERED_LOGISTIC_LPMF, 2000,
       -3034.779849964640484988596, 2},
  };
  for (const TrueSumCase& c : cases) {
    const int64_t n = c.n;
    const std::string name = c.name;
    std::vector<std::vector<double>> args;
    std::vector<int> idata;
    const auto column = [&](auto f) {
      std::vector<double> x((size_t)n);
      for (int64_t i = 0; i < n; ++i) x[(size_t)i] = f(i);
      args.push_back(std::move(x));
    };
    const auto counts = [&](int base, int spread) {
      std::vector<int> y((size_t)n);
      for (int64_t i = 0; i < n; ++i)
        y[(size_t)i] = base + (int)((i * 13) % spread);
      return y;
    };
    const auto sigma = [](int64_t i) { return 0.5 + arg_d(i) / 8; };
    if (name == "bernoulli_logit") {
      for (int64_t i = 0; i < n; ++i) idata.push_back((i * 7) % 3 == 0);
      column([](int64_t i) { return arg_a(i) / 8; });
    } else if (name == "poisson") {
      idata = counts(900, 200);
      column([](int64_t i) { return 1000 + arg_b(i) / 4; });
    } else if (name == "poisson_log") {
      idata = counts(900, 200);
      column([](int64_t i) { return 7 + arg_b(i) / 64; });
    } else if (name == "binomial" || name == "binomial_logit") {
      idata = testutil::int_groups_idata({{counts(400, 200)}, {{1000}, true}});
      if (name == "binomial")
        column([](int64_t i) { return 0.5 + arg_b(i) / 1024; });
      else
        column([](int64_t i) { return arg_b(i) / 256; });
    } else if (name == "normal" || name == "cauchy") {
      column([](int64_t i) { return arg_a(i) / 16; });
      column([](int64_t i) { return arg_b(i) / 32; });
      column(sigma);
    } else if (name == "normal scalar sigma") {
      column([](int64_t i) { return arg_a(i) / 16; });
      column([](int64_t i) { return arg_b(i) / 32; });
      args.push_back({1.25});
    } else if (name == "lognormal") {
      column([](int64_t i) { return 1 + (double)(i % 50) / 16; });
      column([](int64_t i) { return arg_b(i) / 64; });
      column(sigma);
    } else if (name == "beta") {
      column([](int64_t i) { return (double)(i % 41 + 20) / 128; });
      column([](int64_t i) { return 1e5 * (1 + arg_c(i) / 16); });
      column([](int64_t i) { return 1e5 * (1 + arg_d(i) / 16); });
    } else if (name == "gamma") {
      column([](int64_t i) { return 1 + (double)(i % 17) / 32; });
      column([](int64_t i) { return 1e10 * (1 + arg_c(i) / 16); });
      column([](int64_t i) { return 1e10 * (1 + arg_d(i) / 16); });
    } else if (name == "student_t") {
      column([](int64_t i) { return arg_a(i) / 32; });
      column([](int64_t i) { return 30 * (1 + arg_c(i) / 16); });
      column([](int64_t i) { return arg_b(i) / 64; });
      column(sigma);
    } else if (name == "ordered_logistic") {
      std::vector<int> y((size_t)n);
      for (int64_t i = 0; i < n; ++i) y[(size_t)i] = 1 + (int)(i % 3);
      idata = testutil::vectorized_idata(y, 2, {1}, 0);
      column([](int64_t i) { return arg_a(i) / 32; });
      args.push_back({-0.5, 0.75});
    }
    const std::vector<bool> params(args.size(), true);
    const auto mask = (uint8_t)((1u << args.size()) - 1);
    const testutil::RunResult r = testutil::run_one_op(
        c.opcode, args, params, idata, DensityMode{mask, false, false}.byte());
    expect_ulp_measured("test_sum_accuracy",
                        name + " N=" + std::to_string(n) + " summed value",
                        r.value, c.want, c.max_ulp);
  }
}

// Summed densities near the top of the double range. Stan Math adds each
// part over the elements before it combines the parts, and such a part can
// overflow while the log density is finite: gamma_lpdf multiplies the sum of
// beta * y by the element count before it divides by it, and normal_lpdf
// sums the squares of the scaled residuals before it halves them. Its value
// is then -inf. stanli adds each element's term, so its value is the finite
// true value. The terms are at most a few hundred above zero, so a partial
// sum of them cannot pass the double range unless the whole sum does: then
// the true value is beyond the range and the result is -inf, as it is with
// 17 normal terms below. The true values are 60-digit mpmath values.
void test_summed_density_overflow() {
  struct Case {
    const char* name;
    uint16_t opcode;
    std::vector<std::vector<double>> args;
    double want;
  };
  const Case cases[] = {
      {"gamma, 16 x 2e306",
       OP_GAMMA_LPDF,
       {std::vector<double>(16, 2e306), {1.0}, {1.0}},
       -3.200000000000000055091407e+307},
      {"normal, 10 x 4.69e153",
       OP_NORMAL_LPDF,
       {std::vector<double>(10, 4.69e153), {0.0}, {1.0}},
       -1.099804999999999913019098e+308},
      {"normal, 11 x 4.69e153",
       OP_NORMAL_LPDF,
       {std::vector<double>(11, 4.69e153), {0.0}, {1.0}},
       -1.209785499999999904321007e+308},
      {"normal, 17 x 4.69e153",
       OP_NORMAL_LPDF,
       {std::vector<double>(17, 4.69e153), {0.0}, {1.0}},
       -std::numeric_limits<double>::infinity()},
  };
  for (const Case& c : cases) {
    const std::vector<bool> params(c.args.size(), true);
    const testutil::RunResult r = testutil::run_one_op(
        c.opcode, c.args, params, {}, DensityMode{0x7, false, false}.byte());
    if (std::isinf(c.want))
      expect_eq(std::string(c.name) + " value", r.value, c.want);
    else
      expect_ulp_measured("test_sum_accuracy", std::string(c.name) + " value",
                          r.value, c.want, 1);
  }
}

// The integer-outcome densities whose summed value stanli forms itself keep
// Stan Math's partials bit for bit, at a length that takes the pairwise sum
// and at one that does not.
void test_summed_density_partials() {
  using stan::math::var;
  for (const int64_t n : {int64_t{5}, int64_t{2000}}) {
    std::vector<int> count((size_t)n), success((size_t)n), outcome((size_t)n);
    std::vector<double> rate((size_t)n), log_rate((size_t)n), prob((size_t)n),
        logit((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
      count[(size_t)i] = 900 + (int)((i * 13) % 200);
      success[(size_t)i] = 400 + (int)((i * 13) % 200);
      outcome[(size_t)i] = (i * 7) % 3 == 0;
      rate[(size_t)i] = 1000 + arg_b(i) / 4;
      log_rate[(size_t)i] = 7 + arg_b(i) / 64;
      prob[(size_t)i] = 0.5 + arg_b(i) / 1024;
      logit[(size_t)i] = arg_b(i) / 256;
    }
    const std::vector<int> trials{1000};
    const auto check = [&](const std::string& name, uint16_t opcode,
                           const std::vector<double>& arg,
                           const std::vector<int>& idata,
                           const auto& reference) {
      for (const bool propto : {false, true}) {
        const testutil::RunResult r = testutil::run_one_op(
            opcode, {arg}, {true}, idata, DensityMode{1, false, propto}.byte());
        stan::math::nested_rev_autodiff nested;
        Eigen::Matrix<var, -1, 1> a((Eigen::Index)n);
        for (int64_t i = 0; i < n; ++i) a(i) = arg[(size_t)i];
        var lp = reference(a, propto);
        stan::math::grad(lp.vi_);
        const std::string at =
            name + (propto ? " propto" : "") + " N=" + std::to_string(n);
        for (int64_t i = 0; i < n; ++i)
          expect_ulp_of(at + " partial " + std::to_string(i), r.grad[(size_t)i],
                        a(i).adj(), std::max(1.0, (double)count[(size_t)i]), 8);
      }
    };
    check("bernoulli_logit", OP_BERNOULLI_LOGIT_LPMF, logit, outcome,
          [&](const auto& a, bool p) {
            return p ? stan::math::bernoulli_logit_lpmf<true>(outcome, a)
                     : stan::math::bernoulli_logit_lpmf<false>(outcome, a);
          });
    check("poisson", OP_POISSON_LPMF, rate, count, [&](const auto& a, bool p) {
      return p ? stan::math::poisson_lpmf<true>(count, a)
               : stan::math::poisson_lpmf<false>(count, a);
    });
    check("poisson_log", OP_POISSON_LOG_LPMF, log_rate, count,
          [&](const auto& a, bool p) {
            return p ? stan::math::poisson_log_lpmf<true>(count, a)
                     : stan::math::poisson_log_lpmf<false>(count, a);
          });
    const std::vector<int> groups =
        testutil::int_groups_idata({{success}, {trials, true}});
    check("binomial", OP_BINOMIAL_LPMF, prob, groups,
          [&](const auto& a, bool p) {
            return p ? stan::math::binomial_lpmf<true>(success, 1000, a)
                     : stan::math::binomial_lpmf<false>(success, 1000, a);
          });
    check("binomial_logit", OP_BINOMIAL_LOGIT_LPMF, logit, groups,
          [&](const auto& a, bool p) {
            return p ? stan::math::binomial_logit_lpmf<true>(success, 1000, a)
                     : stan::math::binomial_logit_lpmf<false>(success, 1000, a);
          });
  }
}

}  // namespace

// Streaming compensated sum coverage migrated to block_math::CompensatedSum
// (see tests/test_stdlib_density.cpp); exercise compensated_sum directly here.
void test_compensated_accumulator() {
  std::vector<std::pair<std::string, std::vector<double>>> cases = {
      {"empty", {}}, {"three", {1.0, 1e-17, -1.0}}};
  for (int64_t n : {1, 4, 5, 33, 1000, 4003}) {
    std::vector<double> x((size_t)n);
    for (int64_t i = 0; i < n; ++i)
      x[(size_t)i] = 1e6 * std::sin(0.37 * i) + 1.0 / (3 + i % 7);
    cases.push_back({"n=" + std::to_string(n), x});
  }
  std::vector<double> special(40, 1.0);
  special[7] = std::numeric_limits<double>::infinity();
  cases.push_back({"inf", special});
  special[9] = std::numeric_limits<double>::quiet_NaN();
  cases.push_back({"nan", special});
  for (const auto& [name, terms] : cases) {
    block_math::CompensatedSum acc;
    for (double v : terms) acc.add(v);
    const double want = compensated_sum(terms.data(), (int64_t)terms.size());
    const double got = acc.value();
    if (terms.empty()) {
      expect_true("CompensatedSum empty == 0.0", got == 0.0);
    } else if (std::isnan(want)) {
      expect_eq_or_both_nan("CompensatedSum " + name, got, want);
    } else if (std::isinf(want)) {
      expect_true("CompensatedSum " + name + " equals compensated_sum",
                  got == want && std::signbit(got) == std::signbit(want));
    } else {
      const double tol = 4.0 * std::numeric_limits<double>::epsilon() *
                         std::max(1.0, std::fabs(want));
      expect_true("CompensatedSum " + name + " matches compensated_sum",
                  std::fabs(got - want) <= tol);
    }
  }
}

// Regression: scatter_add sparse path (kPairwiseBlock < n < kScatterLanes *
// n_slots) must not corrupt +-Inf to NaN when a slot receives > kPairwiseBlock
// updates and reaches infinity.
// Finite terms whose sum is finite give a finite compensated sum. Two ways
// that the four-lane sums lost that: near the top of the range, Knuth's
// two-sum of a = -0x1.8p971 and b = DBL_MAX finds s = fl(a + b) finite but
// s - a overflows, so the error came out NaN; and terms that cancel only
// across lanes ({1e308, -1e308, ...}, where lanes 0 and 2 get every 1e308)
// overflowed lane by lane to inf - inf. Terms whose sum overflows, and NaN
// terms, still give what a plain sum gives.
void test_compensated_sum_overflow_recovery() {
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double big = std::numeric_limits<double>::max();
  const double a = -0x1.8p971;
  // a + b = 2^1024 - 2.5 ulp: rounded to even, 2^1024 - 2 ulp, and the
  // error is -0.5 ulp (ulp = 2^971 there).
  const double s_want = 0x1.ffffffffffffep+1023, e_want = -0x1p970;
  {
    double sum = a, err = 0.0;
    two_sum_finite_into(sum, big, err);
    expect_true("two_sum_finite_into near overflow: sum",
                sum == s_want && err == e_want);
    expect_true("two_sum_error_safe near overflow",
                two_sum_error_safe(a, big, s_want) == e_want);
    expect_true("two_sum_error is NaN there (the case recovered)",
                std::isnan(two_sum_error(a, big, s_want)));
  }
  struct Case {
    std::string name;
    std::vector<double> x;
    double want;  // NaN: the result must be NaN
  };
  std::vector<Case> cases;
  // In neighbouring lanes (combined at the end) and in one lane (two-summed
  // inside the loop), in a sum over and under the four-lane cutoff.
  for (const int64_t n : {int64_t{8}, int64_t{33}, int64_t{40}}) {
    std::vector<double> x((size_t)n, 0.0);
    x[0] = a;
    x[1] = big;
    cases.push_back(
        {"near overflow, two lanes, n=" + std::to_string(n), x, s_want});
    x.assign((size_t)n, 0.0);
    x[0] = a;
    x[4] = big;
    cases.push_back(
        {"near overflow, one lane, n=" + std::to_string(n), x, s_want});
  }
  for (const int64_t n : {int64_t{36}, int64_t{40}, int64_t{64}, int64_t{37}}) {
    std::vector<double> x((size_t)n);
    for (int64_t i = 0; i < n; ++i) x[(size_t)i] = i % 2 ? -1e308 : 1e308;
    cases.push_back(
        {"alternating 1e308, n=" + std::to_string(n), x, n % 2 ? 1e308 : 0.0});
  }
  cases.push_back({"overflow", std::vector<double>(40, big), inf});
  cases.push_back({"negative overflow", std::vector<double>(40, -big), -inf});
  {
    std::vector<double> x(40, 1e308);
    x[17] = nan;
    cases.push_back({"overflow and nan", x, nan});
  }
  for (const Case& c : cases) {
    const double got = compensated_sum(c.x.data(), (int64_t)c.x.size());
    block_math::CompensatedSum acc;
    for (double v : c.x) acc.add(v);
    const double streamed = acc.value();
    if (std::isnan(c.want)) {
      expect_true("compensated_sum " + c.name + " is NaN", std::isnan(got));
      expect_true("CompensatedSum " + c.name + " is NaN", std::isnan(streamed));
      continue;
    }
    expect_true(
        "compensated_sum " + c.name + " (got " + std::to_string(got) + ")",
        got == c.want);
    expect_true("CompensatedSum " + c.name + " equals compensated_sum",
                streamed == got);
  }
}

// The same two failures in the scatters behind OP_GATHER's backward pass,
// in each of their paths. A slot ends at slots[s] + comp[s] (scatter_add_comp
// leaves comp for the caller to add), which must be the exact sum.
void test_scatter_overflow_recovery() {
  const double big = std::numeric_limits<double>::max();
  const double a = -0x1.8p971;
  const double s_want = 0x1.ffffffffffffep+1023, e_want = -0x1p970;
  const auto alternating = [](int64_t k) {
    return (k / 2) % 2 ? -1e308 : 1e308;
  };
  // scatter_add_dense, four lanes per slot (n >= 4 * n_slots): slot k % 2
  // gets k = 0, 4, 8, ... (all 1e308) in lane 0.
  {
    std::vector<double> slots(2, 0.0);
    scatter_add_dense(
        slots.data(), 2, 72, [](int64_t k) { return k % 2; }, alternating);
    expect_true("scatter_add_dense lanes cancel across lanes",
                slots[0] == 0.0 && slots[1] == 0.0);
    std::vector<double> run(1, 0.0);
    scatter_add_dense(
        run.data(), 1, 64, [](int64_t) { return 0; },
        [](int64_t k) { return k % 2 ? -1e308 : 1e308; });
    expect_true("scatter_add_dense run cancels across lanes", run[0] == 0.0);
    std::vector<double> near(2, 0.0);
    scatter_add_dense(
        near.data(), 2, 16, [](int64_t k) { return k % 2; },
        [&](int64_t k) { return k == 0   ? a
                                : k == 4 ? big
                                         : 0.0; });
    expect_true("scatter_add_dense near overflow in one lane",
                near[0] == s_want && near[1] == 0.0);
  }
  // scatter_add_dense, one lane in place (more than kScatterLaneSlotsMax
  // slots).
  {
    const int64_t n_slots = kScatterLaneSlotsMax + 88;
    std::vector<double> slots((size_t)n_slots, 0.0);
    scatter_add_dense(
        slots.data(), n_slots, 4 * n_slots,
        [&](int64_t k) { return k % n_slots; },
        [&](int64_t k) { return k == 0         ? a
                                : k == n_slots ? big
                                               : 0.0; });
    expect_true("scatter_add_dense many slots near overflow",
                slots[0] == s_want);
  }
  // scatter_add_comp, runs of one slot.
  {
    std::vector<double> slots(1, 0.0), comp(1, 0.0);
    scatter_add_comp(
        slots.data(), comp.data(), 1, 8, [](int64_t) { return 0; },
        [&](int64_t k) { return k == 0   ? a
                                : k == 4 ? big
                                         : 0.0; });
    expect_true("scatter_add_comp run near overflow in one lane",
                slots[0] == s_want && comp[0] == e_want);
    slots[0] = comp[0] = 0.0;
    scatter_add_comp(
        slots.data(), comp.data(), 1, 64, [](int64_t) { return 0; },
        [](int64_t k) { return k % 2 ? -1e308 : 1e308; });
    expect_true("scatter_add_comp run cancels across lanes",
                slots[0] + comp[0] == 0.0 && std::isfinite(comp[0]));
  }
  // scatter_add_comp, four lanes per slot (no run at the start).
  {
    std::vector<double> slots(2, 0.0), comp(2, 0.0);
    scatter_add_comp(
        slots.data(), comp.data(), 2, 72, [](int64_t k) { return k % 2; },
        alternating);
    expect_true("scatter_add_comp lanes cancel across lanes",
                slots[0] + comp[0] == 0.0 && slots[1] + comp[1] == 0.0);
    slots.assign(2, 0.0);
    comp.assign(2, 0.0);
    scatter_add_comp(
        slots.data(), comp.data(), 2, 16, [](int64_t k) { return k % 2; },
        [&](int64_t k) { return k == 0   ? a
                                : k == 4 ? big
                                         : 0.0; });
    expect_true("scatter_add_comp lanes near overflow in one lane",
                slots[0] == s_want && comp[0] == e_want && slots[1] == 0.0 &&
                    comp[1] == 0.0);
  }
  // scatter_add_comp, few values for many slots, with no run among the
  // first four (which would take the run path).
  {
    std::vector<double> slots(64, 0.0), comp(64, 0.0);
    scatter_add_comp(
        slots.data(), comp.data(), 64, 10,
        [](int64_t k) { return k == 0 || k == 3 ? 5 : 10 + k; },
        [&](int64_t k) { return k == 0   ? a
                                : k == 3 ? big
                                         : 1.0; });
    expect_true("scatter_add_comp sparse near overflow",
                slots[5] == s_want && comp[5] == e_want);
  }
  // is_scatter_run_structured rejects leading-repeat random arrays and accepts
  // genuinely run-structured arrays.
  {
    const int64_t n = 128;
    std::vector<int> leading_repeat(static_cast<size_t>(n));
    for (int64_t k = 0; k < n; ++k)
      leading_repeat[static_cast<size_t>(k)] =
          (k < 4) ? 1 : static_cast<int>(k % 5);
    expect_true("run detector rejects leading-repeat random indices",
                !stanli::is_scatter_run_structured(
                    n, [&](int64_t k) { return leading_repeat[k]; }));
    std::vector<int> runs(static_cast<size_t>(n));
    for (int64_t k = 0; k < n; ++k)
      runs[static_cast<size_t>(k)] = static_cast<int>(k / 19);
    expect_true("run detector accepts run-structured indices",
                stanli::is_scatter_run_structured(
                    n, [&](int64_t k) { return runs[k]; }));
  }
  // scatter_add_comp 8-lane path (n_slots <= 64, n >= 8 * n_slots) with
  // leading-repeat indices, cross-lane cancellation, and same-lane overflow.
  {
    const int64_t n_slots = 4, n = 64;
    std::vector<int> idx(static_cast<size_t>(n));
    for (int64_t k = 0; k < n; ++k)
      idx[static_cast<size_t>(k)] = (k < 4) ? 1 : static_cast<int>(k % n_slots);
    std::vector<double> slots(static_cast<size_t>(n_slots), 0.0),
        comp(static_cast<size_t>(n_slots), 0.0);
    scatter_add_comp(
        slots.data(), comp.data(), n_slots, n,
        [&](int64_t k) { return idx[k]; },
        [&](int64_t k) { return k == 4    ? a
                                : k == 12 ? big
                                          : 0.0; });
    expect_true("scatter_add_comp 8-lane near overflow",
                slots[0] == s_want && comp[0] == e_want);
    slots.assign(static_cast<size_t>(n_slots), 0.0);
    comp.assign(static_cast<size_t>(n_slots), 0.0);
    // In lane 0 (k % 8 == 0), slot 0 receives 7 * +1e308 (+inf); in lane 4
    // (k % 8 == 4), slot 0 receives 7 * -1e308 (-inf). Replay recovers 0.0.
    const int64_t n_cancel = 68;
    idx.resize(static_cast<size_t>(n_cancel));
    for (int64_t k = 0; k < n_cancel; ++k)
      idx[static_cast<size_t>(k)] = (k < 4) ? 1 : static_cast<int>(k % n_slots);
    scatter_add_comp(
        slots.data(), comp.data(), n_slots, n_cancel,
        [&](int64_t k) { return idx[k]; },
        [&](int64_t k) {
          if (k < 4) return 0.0;
          const int64_t m = k % 8;
          return m == 0 ? 1e308 : m == 4 ? -1e308 : 0.0;
        });
    expect_true("scatter_add_comp 8-lane cancels across lanes",
                slots[0] + comp[0] == 0.0 && slots[1] + comp[1] == 0.0 &&
                    slots[2] + comp[2] == 0.0 && slots[3] + comp[3] == 0.0);
  }
  // scatter_add_comp run path with multiple runs of length 19 (4x4 SIMD + 3
  // scalar tail) preserves exact cancellation against sequential TwoSum.
  {
    const int64_t n_slots = 4, n = 76;
    std::vector<int> idx(static_cast<size_t>(n));
    std::vector<double> vals(static_cast<size_t>(n));
    for (int64_t k = 0; k < n; ++k) {
      idx[static_cast<size_t>(k)] = static_cast<int>(k / 19);
      const int64_t pos = k % 19;
      vals[static_cast<size_t>(k)] = (pos == 0)    ? 1e16
                                     : (pos == 18) ? -1e16
                                                   : 1.0;
    }
    std::vector<double> slots(static_cast<size_t>(n_slots), 0.0),
        comp(static_cast<size_t>(n_slots), 0.0);
    scatter_add_comp(
        slots.data(), comp.data(), n_slots, n,
        [&](int64_t k) { return idx[k]; }, [&](int64_t k) { return vals[k]; });
    expect_true("scatter_add_comp run-19 exact cancellation",
                slots[0] + comp[0] == 17.0 && slots[1] + comp[1] == 17.0 &&
                    slots[2] + comp[2] == 17.0 && slots[3] + comp[3] == 17.0);
  }
}

void test_scatter_add_sparse_inf() {
  const double inf = std::numeric_limits<double>::infinity();
  // Case 1: n_slots <= n, still sparse (kPairwiseBlock=8, kScatterLanes=4).
  // n_slots = 16 -> kScatterLanes * n_slots = 64 > n = 44 > 8.
  {
    std::vector<double> slots(16, 0.0);
    std::vector<int64_t> idx;
    std::vector<double> val;
    // Slot 0: 11 updates reaching +Inf.
    for (int i = 0; i < 11; ++i) {
      idx.push_back(0);
      val.push_back(1e308);
    }
    // Slot 1: 11 updates reaching -Inf.
    for (int i = 0; i < 11; ++i) {
      idx.push_back(1);
      val.push_back(-1e308);
    }
    // Slot 2: 11 updates mixing +Inf and -Inf -> NaN.
    for (int i = 0; i < 6; ++i) {
      idx.push_back(2);
      val.push_back(inf);
    }
    for (int i = 0; i < 5; ++i) {
      idx.push_back(2);
      val.push_back(-inf);
    }
    // Slot 3: 11 finite updates with severe cancellation -> sum 9.0.
    idx.push_back(3);
    val.push_back(1e16);
    for (int i = 0; i < 9; ++i) {
      idx.push_back(3);
      val.push_back(1.0);
    }
    idx.push_back(3);
    val.push_back(-1e16);
    const int64_t n = static_cast<int64_t>(idx.size());
    expect_true("sparse scatter_add n_slots <= n hits sparse path",
                n > kPairwiseBlock && n < kScatterLanes * 16);
    scatter_add(
        slots.data(), 16, n, [&](int64_t k) { return idx[(size_t)k]; },
        [&](int64_t k) { return val[(size_t)k]; });
    expect_true("sparse scatter_add +Inf preserved",
                std::isinf(slots[0]) && slots[0] > 0.0);
    expect_true("sparse scatter_add -Inf preserved",
                std::isinf(slots[1]) && slots[1] < 0.0);
    expect_true("sparse scatter_add +Inf + -Inf is NaN", std::isnan(slots[2]));
    expect_true("sparse scatter_add finite compensated sum preserved",
                slots[3] == 9.0);
    expect_true("sparse scatter_add untouched slot stays 0", slots[4] == 0.0);
  }
  // Case 2: n_slots > n (exercises the finish-by-value branch).
  {
    std::vector<double> slots(40, 0.0);
    std::vector<int64_t> idx;
    std::vector<double> val;
    for (int i = 0; i < 10; ++i) {
      idx.push_back(5);
      val.push_back(inf);
    }
    for (int i = 0; i < 10; ++i) {
      idx.push_back(12);
      val.push_back(-inf);
    }
    const int64_t n = static_cast<int64_t>(idx.size());
    scatter_add(
        slots.data(), 40, n, [&](int64_t k) { return idx[(size_t)k]; },
        [&](int64_t k) { return val[(size_t)k]; });
    expect_true("sparse scatter_add (n_slots > n) +Inf preserved",
                std::isinf(slots[5]) && slots[5] > 0.0);
    expect_true("sparse scatter_add (n_slots > n) -Inf preserved",
                std::isinf(slots[12]) && slots[12] < 0.0);
  }
}

void test_scratch_arena_and_scatter_exception_safety() {
  using stanli::ctx_scratch;
  using stanli::EvalState;
  using stanli::KernelCtx;
  using stanli::kPairwiseBlock;
  using stanli::kScatterLanes;
  using stanli::scatter_add;
  using stanli::scatter_add_dense;
  using stanli::ScratchArena;
  using stanli::ScratchMark;

  // 1. 64-byte alignment + multi-allocation pointer stability across slab
  // growth.
  {
    ScratchArena arena;
    ScratchMark outer(&arena);
    double* first = outer.alloc<double>(1);
    first[0] = 42.5;
    int32_t* second = outer.alloc<int32_t>(3);
    second[0] = 7;
    second[1] = 11;
    second[2] = 13;
    // Force growth across multiple new slabs (each > kMinBlockBytes = 64 KiB).
    double* big1 = outer.alloc<double>(20000);  // 160 KiB
    double* big2 = outer.alloc<double>(40000);  // 320 KiB
    for (size_t i = 0; i < 20000; ++i) big1[i] = static_cast<double>(i);
    for (size_t i = 0; i < 40000; ++i) big2[i] = -static_cast<double>(i);

    expect_true("ScratchArena first 64-byte aligned",
                reinterpret_cast<uintptr_t>(first) % 64 == 0);
    expect_true("ScratchArena second 64-byte aligned",
                reinterpret_cast<uintptr_t>(second) % 64 == 0);
    expect_true("ScratchArena big1 64-byte aligned",
                reinterpret_cast<uintptr_t>(big1) % 64 == 0);
    expect_true("ScratchArena big2 64-byte aligned",
                reinterpret_cast<uintptr_t>(big2) % 64 == 0);
    expect_true("ScratchArena grew across multiple blocks",
                arena.block_count() >= 3);
    // Earlier pointers must remain valid and intact after growth.
    expect_true("ScratchArena pointer stability first", first[0] == 42.5);
    expect_true("ScratchArena pointer stability second",
                second[0] == 7 && second[1] == 11 && second[2] == 13);
    expect_true("ScratchArena pointer stability big1",
                big1[0] == 0.0 && big1[19999] == 19999.0);
    expect_true("ScratchArena pointer stability big2",
                big2[0] == 0.0 && big2[39999] == -39999.0);

    // Nested mark rewinds without invalidating outer allocations, and a
    // subsequent nested mark reuses the same blocks without growing.
    {
      ScratchMark inner(&arena);
      double* tmp = inner.alloc_zero<double>(100);
      expect_true("ScratchArena alloc_zero zeroed",
                  tmp[0] == 0.0 && tmp[99] == 0.0);
      expect_true("ScratchArena inner 64-byte aligned",
                  reinterpret_cast<uintptr_t>(tmp) % 64 == 0);
      tmp[0] = 999.0;
    }
    expect_true("ScratchArena outer intact after inner rewind",
                first[0] == 42.5 && big2[39999] == -39999.0);
    const size_t blocks_after_inner1 = arena.block_count();
    {
      ScratchMark inner2(&arena);
      double* tmp2 = inner2.alloc_zero<double>(100);
      expect_true("ScratchArena inner2 zeroed on reuse",
                  tmp2[0] == 0.0 && tmp2[99] == 0.0);
    }
    expect_true("ScratchArena reused existing blocks in inner2",
                arena.block_count() == blocks_after_inner1);
  }

  // 2. Exception safety: ScratchMark rewinds watermark on throw & reuses
  // blocks.
  {
    ScratchArena arena;
    {
      ScratchMark warm(&arena);
      double* p = warm.alloc<double>(10000);
      p[0] = 1.0;
    }
    const auto saved = arena.save();
    const size_t blocks_after_warm = arena.block_count();
    bool caught = false;
    try {
      ScratchMark guard(&arena);
      double* p = guard.alloc<double>(5000);
      p[0] = 123.0;
      throw std::domain_error("simulated kernel throw");
    } catch (const std::domain_error&) {
      caught = true;
    }
    expect_true("ScratchMark exception caught", caught);
    const auto after_throw = arena.save();
    expect_true(
        "ScratchMark rewound block on throw",
        after_throw.block == saved.block && after_throw.off == saved.off);
    expect_true("ScratchMark reused blocks after throw",
                arena.block_count() == blocks_after_warm);
  }

  // 3. Standalone ctx.eval_state == nullptr fallback.
  {
    KernelCtx ctx{};
    expect_true("ctx_scratch nullptr when eval_state null",
                ctx_scratch(ctx) == nullptr);
    EvalState es{};
    ctx.eval_state = &es;
    expect_true("ctx_scratch nullptr when eval_state->work null",
                ctx_scratch(ctx) == nullptr);
    ScratchMark fallback_mark(ctx_scratch(ctx));
    double* a = fallback_mark.alloc<double>(128);
    double* b = fallback_mark.alloc_zero<double>(20000);
    a[0] = 3.25;
    expect_true("ScratchMark nullptr fallback aligned",
                reinterpret_cast<uintptr_t>(a) % 64 == 0 &&
                    reinterpret_cast<uintptr_t>(b) % 64 == 0);
    expect_true("ScratchMark nullptr fallback stable across growth",
                a[0] == 3.25 && b[0] == 0.0 && b[19999] == 0.0);
  }

  // 4. scatter_add exception safety: throwing mid-scatter leaves zero dirty
  //    state for the subsequent call (both with arena and nullptr fallback).
  for (int use_arena = 0; use_arena < 2; ++use_arena) {
    ScratchArena arena;
    ScratchArena* ptr = use_arena ? &arena : nullptr;
    constexpr int64_t n_slots = 16;
    constexpr int64_t n = 32;  // kPairwiseBlock < n < kScatterLanes * n_slots
    expect_true("scatter_add throw test hits sparse path",
                n > kPairwiseBlock && n < kScatterLanes * n_slots);

    std::vector<double> slots_throw(static_cast<size_t>(n_slots), 0.0);
    bool threw = false;
    try {
      scatter_add(
          slots_throw.data(), n_slots, n,
          [](int64_t k) { return k < 12 ? int64_t{3} : int64_t{4}; },
          [](int64_t k) -> double {
            if (k == 15) throw std::domain_error("boom mid-scatter");
            return k == 0 ? 1e16 : 1.0;
          },
          ptr);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("scatter_add mid-call exception propagated", threw);

    // Next call must see completely clean state (no leaked error/count from
    // the aborted call).
    std::vector<double> slots_clean(static_cast<size_t>(n_slots), 0.0);
    std::vector<int64_t> idx;
    std::vector<double> val;
    idx.push_back(3);
    val.push_back(1e16);
    for (int i = 0; i < 20; ++i) {
      idx.push_back(3);
      val.push_back(1.0);
    }
    idx.push_back(3);
    val.push_back(-1e16);
    scatter_add(
        slots_clean.data(), n_slots, static_cast<int64_t>(idx.size()),
        [&](int64_t k) { return idx[static_cast<size_t>(k)]; },
        [&](int64_t k) { return val[static_cast<size_t>(k)]; }, ptr);
    expect_true("scatter_add clean compensated sum after prior throw",
                slots_clean[3] == 20.0);
    expect_true("scatter_add untouched slot 4 remains 0 after prior throw",
                slots_clean[4] == 0.0);

    // Also exercise scatter_add_dense with explicit arena vs nullptr.
    std::vector<double> dense_slots(4, 0.0);
    scatter_add_dense(
        dense_slots.data(), 4, 40, [](int64_t k) { return k % 4; },
        [](int64_t k) {
          if (k < 4) return 1e16;
          if (k >= 36) return -1e16;
          return 1.0;
        },
        ptr);
    expect_true("scatter_add_dense exact with ScratchArena",
                dense_slots[0] == 8.0 && dense_slots[1] == 8.0 &&
                    dense_slots[2] == 8.0 && dense_slots[3] == 8.0);
  }

  // Oversized slab followed by small allocation must not double the oversized
  // slab capacity.
  {
    ScratchArena large_arena;
    ScratchMark m(&large_arena);
    double* big = m.alloc<double>(256 * 1024);  // 2 MiB
    double* tiny = m.alloc<double>(4);          // 32 B
    expect_true("oversized + tiny both non-null",
                big != nullptr && tiny != nullptr);
    expect_true("oversized + tiny does not double 2 MiB slab",
                large_arena.total_capacity_bytes() < size_t{3} * 1024 * 1024);
  }

  // Zero-count requests on ScratchMark(nullptr) return nullptr without error.
  {
    ScratchMark null_mark(nullptr);
    expect_true("null mark alloc(0) is nullptr",
                null_mark.alloc<double>(0) == nullptr);
    expect_true("null mark alloc_zero(0) is nullptr",
                null_mark.alloc_zero<int>(0) == nullptr);
  }

  // Rewound storage reused across different types (double -> int).
  {
    ScratchArena reuse;
    {
      ScratchMark m1(&reuse);
      double* d = m1.alloc_zero<double>(8);
      d[0] = 3.5;
      expect_true("reuse double write", d[0] == 3.5);
    }
    {
      ScratchMark m2(&reuse);
      int* iv = m2.alloc_zero<int>(16);
      expect_true("reuse int zero-initialized", iv[0] == 0 && iv[15] == 0);
      iv[0] = 42;
      expect_true("reuse int write", iv[0] == 42);
    }
  }

  // Reentrant sparse scatter_add on the same ScratchArena must not alias or
  // invalidate the outer call's correction buffer (even if inner grows slots).
  {
    ScratchArena reentrant_arena;
    std::vector<double> outer_slots(64, 0.0);
    std::vector<double> inner_slots(512, 0.0);
    bool ran_inner = false;
    scatter_add(
        outer_slots.data(), 64, 24, [](int64_t) { return int64_t{5}; },
        [&](int64_t k) {
          if (k == 10 && !ran_inner) {
            ran_inner = true;
            scatter_add(
                inner_slots.data(), 512, 24,
                [](int64_t) { return int64_t{400}; },
                [](int64_t j) {
                  if (j == 0) return 1e16;
                  if (j == 23) return -1e16;
                  return 1.0;
                },
                &reentrant_arena);
          }
          if (k == 0) return 1e16;
          if (k == 23) return -1e16;
          return 1.0;
        },
        &reentrant_arena);
    expect_true("reentrant scatter_add outer exact", outer_slots[5] == 22.0);
    expect_true("reentrant scatter_add inner exact", inner_slots[400] == 22.0);
    expect_true("reentrant scatter_add released in-use flag",
                !reentrant_arena.scatter_in_use());
  }
}

void test_two_prod_dekker_overflow_recovery() {
  const double big = std::numeric_limits<double>::max();
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double sub = std::numeric_limits<double>::denorm_min();
  const struct {
    const char* name;
    double a;
    double b;
  } cases[] = {
      {"1p1000 * 1p-1000", 0x1p1000, 0x1p-1000},
      {"1p-1000 * 1p1000", 0x1p-1000, 0x1p1000},
      {"neg 1p1000 * 1p-1000", -0x1p1000, 0x1p-1000},
      {"inexact 1p1000 * 1p-1000", 0x1.0000000000001p1000,
       0x1.0000000000001p-1000},
      {"inexact 1p-1000 * 1p1000", 0x1.0000000000001p-1000,
       0x1.0000000000001p1000},
      {"ah*bh overflow 1p511", 0x1.fffffffffffffp511, 0x1.fffffffffffffp511},
      {"DBL_MAX * 1.0", big, 1.0},
      {"1.0 * DBL_MAX", 1.0, big},
      {"DBL_MAX * 0.0", big, 0.0},
      {"1p996 * 1p-28", 0x1.0000000000001p996, 0x1.0000000000001p-28},
      {"DBL_MAX * denorm_min", big, sub},
      {"1p1023 * 1.0000000000001p-1", 0x1p1023, 0x1.0000000000001p-1},
  };
  for (const auto& c : cases) {
    const auto got = block_math::two_prod_dekker(c.a, c.b);
    const double want_hi = c.a * c.b;
    const double want_lo = std::fma(c.a, c.b, -want_hi);
    expect_true(std::string("two_prod_dekker ") + c.name + " hi",
                got.hi == want_hi);
    expect_true(std::string("two_prod_dekker ") + c.name + " lo",
                got.lo == want_lo && std::isfinite(got.lo));
  }
  expect_true("two_prod_dekker overflow hi",
              block_math::two_prod_dekker(big, 2.0).hi == inf);
  expect_true("two_prod_dekker inf hi",
              block_math::two_prod_dekker(inf, 1.0).hi == inf);
  expect_true("two_prod_dekker nan hi",
              std::isnan(block_math::two_prod_dekker(nan, 1.0).hi));
}

int main() {
  test_broadcast_scalar_adjoints();
  test_gather_adjoints();
  test_elementwise_density_scalar_adjoint();
  test_ordered_logistic_cutpoints();
  test_merged_term_sum();
  test_summed_densities();
  test_summed_density_true_values();
  test_summed_density_partials();
  test_summed_density_overflow();
  test_sum_and_mean_values();
  test_compensated_sum_edges();
  test_compensated_accumulator();
  test_compensated_sum_overflow_recovery();
  test_scatter_overflow_recovery();
  test_scatter_add_sparse_inf();
  test_scratch_arena_and_scatter_exception_safety();
  test_two_prod_dekker_overflow_recovery();
  return finish("test_sum_accuracy");
}
