// Observation collapse on StanLIR (stanli/stanlir_collapse.hpp). Each case
// builds one log density, collapses a copy, and runs both through reverse
// AD and the interpreter at several points: the log density and every
// gradient component must agree to rounding, and the collapsed program must
// do less work (fewer ops, no loop, or shorter vectors).
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/collapse.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_collapse.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

namespace {

using Body = std::function<void(Builder&)>;

struct Case {
  Module before, after;
  uint32_t fn = kNone;
  CollapseStats st;
  CollapseReport report;
};

Case collapse(const Body& body, bool run_cleanup = true) {
  Case c;
  Builder b(c.before);
  c.fn = b.begin_function(FunctionRole::LogProb);
  body(b);
  c.after = c.before;
  CollapseOptions opt;
  opt.ignore_env = true;
  opt.run_cleanup = run_cleanup;
  c.st = pass_collapse(c.after, c.fn, opt, &c.report);
  return c;
}

struct Result {
  double lp = 0;
  std::vector<double> grad;
  bool threw = false;
  std::string what;
};

Result evaluate(const Module& src, uint32_t fn, const std::vector<double>& x) {
  Module m = src;
  Result out;
  AdResult ad;
  try {
    ad = build_reverse_ad(m, fn);
  } catch (const std::exception& e) {
    out.threw = true;
    out.what = std::string("reverse AD: ") + e.what();
    return out;
  }
  InterpRunner r(m, ad, fn);
  if (r.n_params() != (int64_t)x.size())
    throw std::logic_error("wrong number of parameters");
  try {
    out.lp = r.forward(x.data());
    out.grad.assign(x.size(), 0.0);
    r.backward(out.grad.data());
  } catch (const std::exception& e) {
    out.threw = true;
    out.what = e.what();
  }
  return out;
}

// The same log density and gradient before and after, at every point, to
// rounding: the lp within 1e-12 of max(1, |lp|), and each gradient
// component within 1e-12 of max(1, the largest component), since a
// component is a sum over observations and may cancel. Measured on this
// suite: at most 4.3e-14 for lp and 1.5e-14 for the gradient. One line per
// case reports the largest errors.
constexpr double kBound = 1e-12;

void expect_same(const std::string& what, const Case& c,
                 const std::vector<std::vector<double>>& points) {
  double lp_err = 0, grad_err = 0;
  for (size_t p = 0; p < points.size(); ++p) {
    const Result want = evaluate(c.before, c.fn, points[p]);
    const Result got = evaluate(c.after, c.fn, points[p]);
    const std::string at = what + " point " + std::to_string(p);
    if (want.threw || got.threw) {
      ++failures;
      std::printf("FAIL %s threw: before '%s' after '%s'\n", at.c_str(),
                  want.what.c_str(), got.what.c_str());
      continue;
    }
    const double lp_scale = std::max(1.0, std::fabs(want.lp));
    const double e = std::fabs(got.lp - want.lp) / lp_scale;
    lp_err = std::max(lp_err, std::isnan(e) ? INFINITY : e);
    if (!(e <= kBound))
      report_mismatch(at + " lp", got.lp, want.lp, "not within rounding");
    double scale = 1;
    for (double v : want.grad) scale = std::max(scale, std::fabs(v));
    for (size_t k = 0; k < want.grad.size(); ++k) {
      const double d = std::fabs(got.grad[k] - want.grad[k]) / scale;
      grad_err = std::max(grad_err, std::isnan(d) ? INFINITY : d);
      if (!(d <= kBound))
        report_mismatch(at + " grad[" + std::to_string(k) + "]", got.grad[k],
                        want.grad[k], "not within rounding");
    }
  }
  std::string name = what;
  std::replace(name.begin(), name.end(), ' ', '_');
  std::printf("COLLAPSE_MEASURE %s lp=%.3g grad=%.3g bound=%.3g\n",
              name.c_str(), lp_err, grad_err, kBound);
}

void expect_true(const std::string& what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

int count_in(const Module& m, uint32_t region,
             const std::function<bool(const ir::Op&)>& pred) {
  int n = 0;
  for (uint32_t oi : m.regions[region].ops) {
    const ir::Op& op = m.ops[oi];
    if (pred(op)) ++n;
    for (int r = 0; r < op.n_regions; ++r)
      n += count_in(m, op.first_region + (uint32_t)r, pred);
  }
  return n;
}
int count_ops(const Module& m, uint32_t fn) {
  return count_in(m, m.functions[fn].body, [](const ir::Op&) { return true; });
}
int count_kind(const Module& m, uint32_t fn, OpKind kind) {
  return count_in(m, m.functions[fn].body,
                  [&](const ir::Op& op) { return op.kind == kind; });
}
int count_kernel(const Module& m, uint32_t fn, uint16_t opcode) {
  return count_in(m, m.functions[fn].body, [&](const ir::Op& op) {
    return op.kind == OpKind::CallKernel && m.sites[op.aux].opcode == opcode;
  });
}
// The output lengths of every unary op of this kind.
std::vector<int64_t> unary_lengths(const Module& m, uint32_t fn, UnaryOp u) {
  std::vector<int64_t> out;
  count_in(m, m.functions[fn].body, [&](const ir::Op& op) {
    if (op.kind == OpKind::Unary && (UnaryOp)op.sub == u)
      out.push_back(m.type(m.out(op)).size());
    return false;
  });
  return out;
}

const char* evaluator_of(const Case& c, uint16_t opcode) {
  for (const CollapseTerm& t : c.report.terms)
    if (t.opcode == opcode) return t.evaluator ? t.evaluator : "";
  return "(none)";
}
const char* refusal_of(const Case& c, uint16_t opcode) {
  for (const CollapseTerm& t : c.report.terms)
    if (t.opcode == opcode) return t.refusal ? t.refusal : "";
  return "(none)";
}

// ---------------------------------------------------------------------------
// Building blocks, bound as the MIR lowering binds them.

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 2654435761u + 1) {}
  double uniform() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(s >> 11) * 0x1.0p-53;
  }
  double normal() {
    const double u = uniform() + 1e-12, v = uniform();
    return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
  int below(int n) { return (int)(uniform() * n) % n; }
};

ValueId density(Builder& b, uint16_t opcode, const std::vector<ValueId>& ins,
                uint8_t active, bool propto = false,
                std::vector<int32_t> idata = {}) {
  Module& m = b.module();
  std::vector<int64_t> lens;
  for (ValueId v : ins) lens.push_back(m.type(v).size());
  KernelSite s;
  if (!bind_kernel_site(opcode, DensityMode{active, false, propto}.byte(), lens,
                        1, std::move(idata), nullptr, &s))
    throw std::logic_error(std::string("no kernel for ") + opcode_name(opcode));
  s.adjoint_mask = active;
  return b.call_kernel(b.add_site(std::move(s)), ins, {Type::scalar()})[0];
}

ValueId matrix(Builder& b, const std::vector<double>& x, int rows, int cols) {
  Module& m = b.module();
  const uint32_t at = (uint32_t)m.pool.size();
  m.pool.insert(m.pool.end(), x.begin(), x.end());
  Type t = Type::mat(rows, cols);
  t.flags = kData;
  return b.emit1(OpKind::Const, 0, {}, t, at);
}

ValueId matvec(Builder& b, ValueId x, ValueId beta, int rows, int cols) {
  KernelSite s;
  if (!bind_kernel_site(OP_MATVEC, 0, {(int64_t)rows * cols, cols}, rows,
                        {rows, cols}, nullptr, &s))
    throw std::logic_error("no matvec");
  s.adjoint_mask = 0x2;
  return b.call_kernel(b.add_site(std::move(s)), {x, beta},
                       {Type::vec(rows)})[0];
}

ValueId gather(Builder& b, ValueId x, const std::vector<int32_t>& idx) {
  return b.gather(x, b.constant_ivec(idx));
}

ValueId vexp(Builder& b, ValueId x) { return b.unary(UnaryOp::Exp, x); }

std::vector<int32_t> groups_of(int n, int g) {
  std::vector<int32_t> idx((size_t)n);
  for (int i = 0; i < n; ++i) idx[(size_t)i] = i % g;
  return idx;
}

std::vector<double> random_point(size_t n, uint64_t seed, double scale = 1.0) {
  Rng r(seed);
  std::vector<double> x(n);
  for (double& v : x) v = scale * (2 * r.uniform() - 1);
  return x;
}

std::vector<std::vector<double>> points(size_t n, double scale = 1.0) {
  return {random_point(n, 1, scale), random_point(n, 2, scale),
          random_point(n, 3, scale)};
}

// Binomial outcomes: integer groups of successes then trials.
std::vector<int32_t> binomial_idata(const std::vector<int>& n,
                                    const std::vector<int>& trials) {
  std::vector<int32_t> idata;
  idata.push_back((int32_t)n.size());
  idata.insert(idata.end(), n.begin(), n.end());
  idata.push_back((int32_t)trials.size());
  idata.insert(idata.end(), trials.begin(), trials.end());
  idata.push_back(0);
  return idata;
}

std::vector<int32_t> glm_idata(const std::vector<int>& y, int rows, int cols) {
  std::vector<int32_t> idata(y.begin(), y.end());
  append_glm_layout(idata, rows, cols, 0);
  return idata;
}

// ---------------------------------------------------------------------------
// 1. Linear regression: normal_lpdf(y | X beta + alpha, sigma), y read from
// the frame data, collapses to one quadratic form in (alpha, beta).

void test_linear_regression() {
  const int n = 10000, p = 5;
  Rng r(11);
  std::vector<double> x((size_t)n * p), y((size_t)n);
  for (double& v : x) v = r.normal();
  for (int i = 0; i < n; ++i) {
    double mu = 0.5;
    for (int k = 0; k < p; ++k) mu += (k + 1) * 0.3 * x[(size_t)(k * n + i)];
    y[(size_t)i] = mu + 0.3 * r.normal() + 1e3;  // offset: centring matters
  }
  for (bool propto : {false, true}) {
    const Case c = collapse([&](Builder& b) {
      const ValueId alpha = b.param(Type::scalar());
      const ValueId beta = b.param(Type::vec(p));
      const ValueId log_sigma = b.param(Type::scalar());
      b.module().data_pool = y;
      const ValueId yv = b.data(Type::vec(n), 0);
      const ValueId mu = b.binary(
          BinaryOp::Add, matvec(b, matrix(b, x, n, p), beta, n, p), alpha);
      b.target_add(density(b, OP_NORMAL_LPDF, {yv, mu, vexp(b, log_sigma)}, 0x6,
                           propto));
    });
    const std::string name = propto ? "linear propto" : "linear";
    expect_true(name + ": one quadratic form", c.st.linear_terms == 1 &&
                                                   c.st.observations == n &&
                                                   c.st.rows == p + 1);
    expect_true(name + ": density and design gone",
                count_kernel(c.after, c.fn, OP_LINEAR_GAUSSIAN_LPDF) == 1 &&
                    count_kernel(c.after, c.fn, OP_NORMAL_LPDF) == 0 &&
                    count_kernel(c.after, c.fn, OP_MATVEC) == 0);
    std::vector<std::vector<double>> at = points(p + 2);
    for (auto& pt : at) pt[0] += 1e3;  // near the data, and far from it
    at.push_back(std::vector<double>(p + 2, 0.1));
    expect_same(name, c, at);
  }
}

// 2. normal_id_glm_lpdf(y | X, alpha, beta, sigma), normalized and propto.
void test_normal_id_glm() {
  const int n = 10000, p = 5;
  Rng r(12);
  std::vector<double> x((size_t)n * p), y((size_t)n);
  for (double& v : x) v = r.normal();
  for (double& v : y) v = 2.0 + r.normal();
  for (bool propto : {false, true}) {
    const Case c = collapse([&](Builder& b) {
      const ValueId alpha = b.param(Type::scalar());
      const ValueId beta = b.param(Type::vec(p));
      const ValueId log_sigma = b.param(Type::scalar());
      std::vector<int32_t> idata;
      append_glm_layout(idata, n, p, 0);
      b.target_add(density(b, OP_NORMAL_ID_GLM_LPDF,
                           {b.constant_vec(y), matrix(b, x, n, p), alpha, beta,
                            vexp(b, log_sigma)},
                           0x1C, propto, idata));
    });
    const std::string name = propto ? "normal_id_glm propto" : "normal_id_glm";
    expect_true(name + ": one quadratic form",
                c.st.linear_terms == 1 && c.st.observations == n &&
                    c.st.rows == p + 1 &&
                    count_kernel(c.after, c.fn, OP_NORMAL_ID_GLM_LPDF) == 0);
    expect_same(name, c, points(p + 2));
  }
}

// 3. Normal and lognormal with a location and a scale per group.
void test_normal_grouped() {
  const int n = 4000, g = 40;
  Rng r(13);
  const std::vector<int32_t> idx = groups_of(n, g);
  std::vector<double> y((size_t)n);
  for (double& v : y) v = std::exp(0.3 * r.normal());
  for (uint16_t opcode : {OP_NORMAL_LPDF, OP_LOGNORMAL_LPDF})
    for (bool propto : {false, true}) {
      const Case c = collapse([&](Builder& b) {
        const ValueId mu = b.param(Type::vec(g));
        const ValueId log_sigma = b.param(Type::vec(g));
        b.target_add(density(b, opcode,
                             {b.constant_vec(y), gather(b, mu, idx),
                              gather(b, vexp(b, log_sigma), idx)},
                             0x6, propto));
      });
      const std::string name = std::string(opcode_name(opcode)) +
                               (propto ? " propto" : "") + " grouped";
      expect_true(
          name + ": by groups",
          c.st.statistic_terms == 1 && c.st.rows == g &&
              c.st.observations == n &&
              count_kernel(c.after, c.fn, OP_NORMAL_GROUPED_LPDF) == 1 &&
              count_kernel(c.after, c.fn, opcode) == 0 &&
              count_kind(c.after, c.fn, OpKind::Gather) == 0);
      expect_same(name, c, points(2 * g));
    }
}

// 4. Bernoulli and Bernoulli-logit over 48 distinct rows of 10000, including
// logits beyond +/-20, where Stan Math drops exp(-|theta|) and the kernels
// here keep it (PR #755's logit_at).
void test_bernoulli() {
  const int n = 10000, g = 48;
  Rng r(14);
  const std::vector<int32_t> idx = groups_of(n, g);
  std::vector<int32_t> yv((size_t)n);
  for (int i = 0; i < n; ++i)
    yv[(size_t)i] = r.uniform() < 0.3 + 0.01 * (i % g);
  for (bool logit : {true, false})
    for (bool propto : {false, true}) {
      const Case c = collapse([&](Builder& b) {
        const ValueId theta = b.param(Type::vec(g));
        const ValueId arg = logit ? theta : b.unary(UnaryOp::InvLogit, theta);
        b.target_add(
            density(b, logit ? OP_BERNOULLI_LOGIT_LPMF : OP_BERNOULLI_LPMF,
                    {gather(b, arg, idx)}, 0x1, propto, yv));
      });
      const std::string name =
          std::string(logit ? "bernoulli_logit" : "bernoulli") +
          (propto ? " propto" : "");
      expect_true(name + ": 48 groups",
                  c.st.statistic_terms == 1 && c.st.rows == g &&
                      c.st.observations == n &&
                      count_kernel(c.after, c.fn, OP_FAMILY_GROUPED_LPDF) == 1);
      std::vector<std::vector<double>> at = points(g, 3.0);
      if (logit) {
        std::vector<double> tails(g);
        const double t[] = {25.0, -25.0, 35.0, -21.0, 20.5, -35.0, 23.75, 0.1};
        for (int k = 0; k < g; ++k) tails[(size_t)k] = t[k % 8];
        at.push_back(tails);
      }
      expect_same(name, c, at);
    }
}

// 5. bernoulli_logit_glm over a design with 8 distinct rows.
void test_bernoulli_logit_glm() {
  const int n = 4000, cols = 3;
  Rng r(15);
  std::vector<double> x((size_t)n * cols);
  std::vector<int> y((size_t)n);
  for (int i = 0; i < n; ++i) {
    const int pattern = r.below(8);
    for (int k = 0; k < cols; ++k)
      x[(size_t)(k * n + i)] = (pattern >> k) & 1 ? 1.5 : -0.5;
    y[(size_t)i] = r.uniform() < 0.4;
  }
  for (bool propto : {false, true}) {
    const Case c = collapse([&](Builder& b) {
      const ValueId alpha = b.param(Type::scalar());
      const ValueId beta = b.param(Type::vec(cols));
      b.target_add(density(b, OP_BERNOULLI_LOGIT_GLM_LPMF,
                           {matrix(b, x, n, cols), alpha, beta}, 0x6, propto,
                           glm_idata(y, n, cols)));
    });
    const std::string name =
        std::string("bernoulli_logit_glm") + (propto ? " propto" : "");
    expect_true(
        name + ": 8 design rows",
        c.st.statistic_terms == 1 && c.st.rows == 8 && c.st.observations == n &&
            count_kernel(c.after, c.fn, OP_BERNOULLI_LOGIT_GLM_LPMF) == 0);
    expect_same(name, c, points(cols + 1));
  }
}

// 6. Poisson, Poisson-log and Poisson-log GLM.
void test_poisson() {
  const int n = 5000, g = 25, cols = 2;
  Rng r(16);
  const std::vector<int32_t> idx = groups_of(n, g);
  std::vector<int32_t> y((size_t)n);
  for (int i = 0; i < n; ++i) y[(size_t)i] = r.below(6) + (i % g) / 5;
  for (bool propto : {false, true}) {
    for (uint16_t opcode : {OP_POISSON_LPMF, OP_POISSON_LOG_LPMF}) {
      const Case c = collapse([&](Builder& b) {
        const ValueId raw = b.param(Type::vec(g));
        const ValueId arg = opcode == OP_POISSON_LPMF ? vexp(b, raw) : raw;
        b.target_add(density(b, opcode, {gather(b, arg, idx)}, 0x1, propto, y));
      });
      const std::string name =
          std::string(opcode_name(opcode)) + (propto ? " propto" : "");
      expect_true(name + ": by groups",
                  c.st.statistic_terms == 1 && c.st.rows == g &&
                      count_kernel(c.after, c.fn, opcode) == 0);
      expect_same(name, c, points(g));
    }
    std::vector<double> x((size_t)n * cols);
    for (int i = 0; i < n; ++i)
      for (int k = 0; k < cols; ++k)
        x[(size_t)(k * n + i)] = 0.25 * ((i % g) % (3 + k));
    std::vector<int> yi(y.begin(), y.end());
    const Case c = collapse([&](Builder& b) {
      const ValueId alpha = b.param(Type::scalar());
      const ValueId beta = b.param(Type::vec(cols));
      b.target_add(density(b, OP_POISSON_LOG_GLM_LPMF,
                           {matrix(b, x, n, cols), alpha, beta}, 0x6, propto,
                           glm_idata(yi, n, cols)));
    });
    const std::string name =
        std::string("poisson_log_glm") + (propto ? " propto" : "");
    expect_true(name + ": by design rows",
                c.st.statistic_terms == 1 && c.st.rows < 25 &&
                    count_kernel(c.after, c.fn, OP_POISSON_LOG_GLM_LPMF) == 0);
    expect_same(name, c, points(cols + 1));
  }
}

// 7. Binomial and binomial-logit: 2000 observations in 20 groups.
void test_binomial() {
  const int n = 2000, g = 20;
  Rng r(17);
  const std::vector<int32_t> idx = groups_of(n, g);
  std::vector<int> succ((size_t)n), trials((size_t)n);
  for (int i = 0; i < n; ++i) {
    trials[(size_t)i] = 1 + r.below(12);
    succ[(size_t)i] = r.below(trials[(size_t)i] + 1);
  }
  for (bool propto : {false, true})
    for (uint16_t opcode : {OP_BINOMIAL_LPMF, OP_BINOMIAL_LOGIT_LPMF}) {
      const Case c = collapse([&](Builder& b) {
        const ValueId raw = b.param(Type::vec(g));
        const ValueId arg =
            opcode == OP_BINOMIAL_LPMF ? b.unary(UnaryOp::InvLogit, raw) : raw;
        b.target_add(density(b, opcode, {gather(b, arg, idx)}, 0x1, propto,
                             binomial_idata(succ, trials)));
      });
      const std::string name =
          std::string(opcode_name(opcode)) + (propto ? " propto" : "");
      expect_true(name + ": by groups",
                  c.st.statistic_terms == 1 && c.st.rows == g &&
                      count_kernel(c.after, c.fn, opcode) == 0);
      expect_same(name, c, points(g, 2.0));
    }
}

// 8. Exponential, gamma, inverse gamma and beta, normalized and propto, and
// gamma with a data rate under propto (a term Stan drops).
void test_continuous_families() {
  const int n = 2000, g = 16;
  Rng r(18);
  const std::vector<int32_t> idx = groups_of(n, g);
  std::vector<double> y((size_t)n), u((size_t)n);
  for (int i = 0; i < n; ++i) {
    y[(size_t)i] = std::exp(0.5 * r.normal());
    u[(size_t)i] = 0.02 + 0.96 * r.uniform();
  }
  struct Family {
    uint16_t opcode;
    int params;
    bool unit;
  };
  const Family families[] = {{OP_EXPONENTIAL_LPDF, 1, false},
                             {OP_GAMMA_LPDF, 2, false},
                             {OP_INV_GAMMA_LPDF, 2, false},
                             {OP_BETA_LPDF, 2, true}};
  for (bool propto : {false, true})
    for (const Family& f : families) {
      const Case c = collapse([&](Builder& b) {
        const ValueId a = b.param(Type::vec(g));
        std::vector<ValueId> ins{b.constant_vec(f.unit ? u : y),
                                 gather(b, vexp(b, a), idx)};
        if (f.params == 2) ins.push_back(vexp(b, b.param(Type::scalar())));
        b.target_add(
            density(b, f.opcode, ins, f.params == 2 ? 0x6 : 0x2, propto));
      });
      const std::string name =
          std::string(opcode_name(f.opcode)) + (propto ? " propto" : "");
      expect_true(name + ": by groups",
                  c.st.statistic_terms == 1 && c.st.rows == g &&
                      count_kernel(c.after, c.fn, f.opcode) == 0);
      expect_same(name, c, points((size_t)g + (f.params == 2 ? 1 : 0), 0.8));
    }
  const Case c = collapse([&](Builder& b) {
    const ValueId a = b.param(Type::vec(g));
    b.target_add(density(
        b, OP_GAMMA_LPDF,
        {b.constant_vec(y), gather(b, vexp(b, a), idx), b.constant(2.5)}, 0x2,
        true));
  });
  expect_true("gamma data rate propto: by groups",
              c.st.statistic_terms == 1 &&
                  count_kernel(c.after, c.fn, OP_GAMMA_LPDF) == 0);
  expect_same("gamma data rate propto", c, points(g, 0.8));
}

// 9. Weighted rows: neg_binomial_2 and student_t, whose observations enter
// through no statistic, evaluated once per distinct row.
void test_weighted_rows() {
  const int n = 2000, g = 20;
  const std::vector<int32_t> idx = groups_of(n, g);
  std::vector<int32_t> y((size_t)n);
  std::vector<double> yr((size_t)n);
  for (int i = 0; i < n; ++i) {
    y[(size_t)i] = (3 * (i % g)) % 7;
    yr[(size_t)i] = 0.5 * ((i % g) % 4);
  }
  for (bool propto : {false, true}) {
    const Case c = collapse([&](Builder& b) {
      const ValueId raw = b.param(Type::vec(g));
      const ValueId log_phi = b.param(Type::scalar());
      b.target_add(density(b, OP_NEG_BINOMIAL_2_LPMF,
                           {gather(b, vexp(b, raw), idx), vexp(b, log_phi)},
                           0x3, propto, y));
    });
    const std::string name =
        std::string("neg_binomial_2 rows") + (propto ? " propto" : "");
    expect_true(name + ": 20 rows",
                c.st.vector_terms == 1 && c.st.rows == g &&
                    c.st.observations == n &&
                    count_kernel(c.after, c.fn, OP_DOT) == 1 &&
                    count_kind(c.after, c.fn, OpKind::Gather) == 0);
    expect_true(name + ": evaluator",
                std::string(evaluator_of(c, OP_NEG_BINOMIAL_2_LPMF)) == "rows");
    expect_same(name, c, points(g + 1));
  }
  const Case c = collapse([&](Builder& b) {
    const ValueId mu = b.param(Type::vec(g));
    const ValueId log_nu = b.param(Type::scalar());
    const ValueId log_sigma = b.param(Type::scalar());
    b.target_add(density(b, OP_STUDENT_T_LPDF,
                         {b.constant_vec(yr), vexp(b, log_nu),
                          gather(b, mu, idx), vexp(b, log_sigma)},
                         0xE));
  });
  expect_true("student_t rows: 20 rows",
              c.st.vector_terms == 1 && c.st.rows == g &&
                  count_kernel(c.after, c.fn, OP_STUDENT_T_LPDF) == 1);
  expect_same("student_t rows", c, points(g + 2));
}

// 10. Loops: a For with constant bounds whose body adds densities.

// for (i in 0:n-1) target += normal_lpdf(y[i] | alpha + x1[i] b0 + ..., sigma)
void test_loop_linear() {
  const int n = 2000, p = 4;
  Rng r(19);
  std::vector<std::vector<double>> x((size_t)p, std::vector<double>((size_t)n));
  std::vector<double> y((size_t)n);
  for (int i = 0; i < n; ++i) {
    double mu = 1.0;
    for (int k = 0; k < p; ++k) {
      x[(size_t)k][(size_t)i] = r.normal();
      mu += 0.5 * k * x[(size_t)k][(size_t)i];
    }
    y[(size_t)i] = mu + 0.2 * r.normal();
  }
  const Case c = collapse([&](Builder& b) {
    const ValueId alpha = b.param(Type::scalar());
    const ValueId beta = b.param(Type::vec(p));
    const ValueId sigma = vexp(b, b.param(Type::scalar()));
    const ValueId yv = b.constant_vec(y);
    std::vector<ValueId> xs;
    for (int k = 0; k < p; ++k) xs.push_back(b.constant_vec(x[(size_t)k]));
    b.for_loop(b.constant_i32(1), b.constant_i32(n), {},
               [&](ValueId i1, const std::vector<ValueId>&) {
                 b.check_index(i1, n);
                 const ValueId i =
                     b.binary(BinaryOp::ISub, i1, b.constant_i32(1));
                 ValueId mu = alpha;
                 for (int k = 0; k < p; ++k)
                   mu = b.binary(BinaryOp::Add, mu,
                                 b.binary(BinaryOp::Mul,
                                          b.extract(beta, {b.constant_i32(k)}),
                                          b.extract(xs[(size_t)k], {i})));
                 b.target_add(density(b, OP_NORMAL_LPDF,
                                      {b.extract(yv, {i}), mu, sigma}, 0x6));
                 return std::vector<ValueId>{};
               });
  });
  expect_true("loop linear: one quadratic form, no loop",
              c.st.linear_terms == 1 && c.st.observations == n &&
                  c.st.rows == p + 1 &&
                  count_kind(c.after, c.fn, OpKind::For) == 0 &&
                  count_kernel(c.after, c.fn, OP_LINEAR_GAUSSIAN_LPDF) == 1);
  expect_same("loop linear", c, points(p + 2));
}

// Two Bernoulli-logit terms in one loop, each reading theta[group[i]]: the
// loop's outcome is fixed per call (an integer outcome that varies by trip
// is known only when the lowering unrolls the loop; see test_unrolled_family).
void test_loop_bernoulli_logit() {
  const int n = 2000, g = 20;
  Rng r(20);
  std::vector<int32_t> grp((size_t)n), grp2((size_t)n);
  for (int i = 0; i < n; ++i) {
    grp[(size_t)i] = r.below(g);
    grp2[(size_t)i] = (i * 7) % g;
  }
  const Case c = collapse([&](Builder& b) {
    const ValueId theta = b.param(Type::vec(g));
    const ValueId gv = b.constant_ivec(grp), gv2 = b.constant_ivec(grp2);
    b.for_loop(b.constant_i32(0), b.constant_i32(n - 1), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId t1 = b.extract(theta, {b.extract(gv, {i})});
                 const ValueId t2 = b.extract(theta, {b.extract(gv2, {i})});
                 b.target_add(density(b, OP_BERNOULLI_LOGIT_LPMF, {t1}, 0x1,
                                      false, {1}));
                 b.target_add(density(b, OP_BERNOULLI_LOGIT_LPMF, {t2}, 0x1,
                                      false, {0}));
                 return std::vector<ValueId>{};
               });
  });
  expect_true("loop bernoulli_logit: two group terms, no loop",
              c.st.statistic_terms == 2 && c.st.rows == 2 * g &&
                  c.st.observations == 2 * n &&
                  count_kind(c.after, c.fn, OpKind::For) == 0);
  std::vector<std::vector<double>> at = points(g, 3.0);
  at.push_back(std::vector<double>(g, 25.0));
  at.push_back(std::vector<double>(g, -35.0));
  expect_same("loop bernoulli_logit", c, at);
}

void test_loop_poisson_log() {
  const int n = 2000, g = 16;
  const Case c = collapse([&](Builder& b) {
    const ValueId lambda = b.param(Type::vec(g));
    b.for_loop(
        b.constant_i32(0), b.constant_i32(n - 1), {},
        [&](ValueId i, const std::vector<ValueId>&) {
          // lambda[i % g], from integer arithmetic on the trip.
          const ValueId k = b.binary(BinaryOp::IMod, i, b.constant_i32(g));
          b.target_add(density(b, OP_POISSON_LOG_LPMF, {b.extract(lambda, {k})},
                               0x1, false, {3}));
          return std::vector<ValueId>{};
        });
  });
  // IMod may throw (a zero divisor), so it is folded only with a nonzero
  // constant divisor; here it is, and the loop collapses.
  expect_true("loop poisson_log: 16 groups, no loop",
              c.st.statistic_terms == 1 && c.st.rows == g &&
                  count_kind(c.after, c.fn, OpKind::For) == 0);
  expect_same("loop poisson_log", c, points(g));
}

// neg_binomial_2 in a loop: 2000 trips become one elementwise call over the
// 10 distinct rows and a weighted sum.
void test_loop_neg_binomial_rows() {
  const int n = 2000, g = 10;
  std::vector<int32_t> grp((size_t)n);
  for (int i = 0; i < n; ++i) grp[(size_t)i] = (i * 3) % g;
  const Case c = collapse([&](Builder& b) {
    const ValueId raw = b.param(Type::vec(g));
    const ValueId phi = vexp(b, b.param(Type::scalar()));
    const ValueId mu = vexp(b, raw);
    const ValueId gv = b.constant_ivec(grp);
    b.for_loop(
        b.constant_i32(0), b.constant_i32(n - 1), {},
        [&](ValueId i, const std::vector<ValueId>&) {
          b.target_add(density(b, OP_NEG_BINOMIAL_2_LPMF,
                               {b.extract(mu, {b.extract(gv, {i})}), phi}, 0x3,
                               false, {2}));
          return std::vector<ValueId>{};
        });
  });
  expect_true("loop neg_binomial_2: 10 rows, no loop",
              c.st.vector_terms == 1 && c.st.rows == g &&
                  c.st.observations == n &&
                  count_kind(c.after, c.fn, OpKind::For) == 0 &&
                  count_kernel(c.after, c.fn, OP_NEG_BINOMIAL_2_LPMF) == 1);
  expect_same("loop neg_binomial_2", c, points(g + 1));
}

// A loop with carried values that nothing reads after it: the running sum
// is evaluated trip by trip too, and the loop goes.
void test_loop_carried() {
  const int n = 400, g = 8;
  std::vector<double> y((size_t)n);
  for (int i = 0; i < n; ++i) y[(size_t)i] = 0.1 * (i % 13);
  const Case c = collapse([&](Builder& b) {
    const ValueId mu = b.param(Type::vec(g));
    const ValueId sigma = vexp(b, b.param(Type::scalar()));
    const ValueId yv = b.constant_vec(y);
    b.for_loop(
        b.constant_i32(0), b.constant_i32(n - 1), {b.constant_i32(0)},
        [&](ValueId i, const std::vector<ValueId>& k) {
          b.target_add(
              density(b, OP_NORMAL_LPDF,
                      {b.extract(yv, {i}), b.extract(mu, {k[0]}), sigma}, 0x6));
          const ValueId next =
              b.binary(BinaryOp::IAdd, k[0], b.constant_i32(1));
          const ValueId wrap = b.cmp(CmpOp::Eq, next, b.constant_i32(g));
          return std::vector<ValueId>{b.select(wrap, b.constant_i32(0), next)};
        });
  });
  expect_true("loop carried: groups, no loop",
              c.st.statistic_terms + c.st.linear_terms == 1 &&
                  count_kind(c.after, c.fn, OpKind::For) == 0);
  expect_same("loop carried", c, points(g + 1));
}

// An unrolled loop: one scalar Bernoulli-logit term per observation, each
// with its own outcome, read as one family.
void test_unrolled_family() {
  const int n = 600, g = 12;
  Rng r(21);
  const Case c = collapse([&](Builder& b) {
    const ValueId theta = b.param(Type::vec(g));
    for (int i = 0; i < n; ++i) {
      const ValueId t = b.extract(theta, {b.constant_i32(i % g)});
      b.target_add(density(b, OP_BERNOULLI_LOGIT_LPMF, {t}, 0x1, false,
                           {r.uniform() < 0.5 ? 1 : 0}));
    }
  });
  expect_true("unrolled family: one group term",
              c.st.statistic_terms == 1 && c.st.rows == g &&
                  c.st.observations == n &&
                  count_kernel(c.after, c.fn, OP_BERNOULLI_LOGIT_LPMF) == 0 &&
                  count_kind(c.after, c.fn, OpKind::TargetAdd) == 1);
  expect_true("unrolled family: fewer ops",
              count_ops(c.after, c.fn) * 10 < count_ops(c.before, c.fn));
  std::vector<std::vector<double>> at = points(g, 3.0);
  at.push_back(std::vector<double>(g, 30.0));
  expect_same("unrolled family", c, at);
}

// 11. Equal scalar target terms through different values merge.
void test_scalar_merge() {
  const int copies = 40;
  const Case c = collapse([&](Builder& b) {
    const ValueId theta = b.param(Type::scalar());
    for (int k = 0; k < copies; ++k)
      b.target_add(
          b.unary(UnaryOp::Log1p, b.binary(BinaryOp::Mul, theta, theta)));
    b.target_add(theta);
  });
  expect_true("scalar merge: one term times its count",
              c.st.scalar_terms_merged == copies - 1 &&
                  count_kind(c.after, c.fn, OpKind::TargetAdd) == 2);
  expect_same("scalar merge", c, points(1, 2.0));
  // Few repeats do not pay.
  const Case few = collapse([&](Builder& b) {
    const ValueId theta = b.param(Type::scalar());
    for (int k = 0; k < 3; ++k) b.target_add(b.unary(UnaryOp::Exp, theta));
  });
  expect_true("scalar merge: three copies stay",
              few.st.scalar_terms_merged == 0 &&
                  count_kind(few.after, few.fn, OpKind::TargetAdd) == 3);
}

// 12. PR #755: the rows outnumber the elements their predictor is gathered
// from. 32 rows each read one of four transformed parameters; the transform
// stays at four elements and is gathered, rather than evaluated once per
// row. At equal length it is reused as it is.
void test_expanding_gather() {
  const int n = 64, params = 4;
  std::vector<int32_t> which, outcome;
  std::vector<double> x;
  for (int i = 0; i < n; ++i) {
    which.push_back((i / 2) % params);
    x.push_back(0.1 * (double)(i / 2) - 1.0);
    outcome.push_back(i % 2);
  }
  const Case c = collapse([&](Builder& b) {
    const ValueId raw = b.param(Type::vec(params));
    const ValueId k = vexp(b, raw);
    const ValueId eta =
        b.binary(BinaryOp::Mul, gather(b, k, which), b.constant_vec(x));
    b.target_add(
        density(b, OP_BERNOULLI_LOGIT_LPMF, {eta}, 0x1, false, outcome));
  });
  const std::vector<int64_t> exps = unary_lengths(c.after, c.fn, UnaryOp::Exp);
  expect_true("expanding gather: one term by groups",
              c.st.statistic_terms == 1 && c.st.rows == n / 2 &&
                  count_kernel(c.after, c.fn, OP_FAMILY_GROUPED_LPDF) == 1);
  expect_true("expanding gather: the transform runs once, at four elements",
              exps.size() == 1 && exps[0] == params);
  expect_true("expanding gather: the rows gather the short vector",
              count_kind(c.after, c.fn, OpKind::Gather) == 1);
  expect_same("expanding gather", c, points(params));

  std::vector<int32_t> mod, outcome2;
  for (int i = 0; i < n; ++i) {
    mod.push_back(i % params);
    outcome2.push_back(i % params < 2);
  }
  const Case e = collapse([&](Builder& b) {
    const ValueId raw = b.param(Type::vec(params));
    const ValueId eta = gather(b, vexp(b, raw), mod);
    b.target_add(
        density(b, OP_NEG_BINOMIAL_2_LPMF, {eta, eta}, 0x3, false, outcome2));
  });
  const std::vector<int64_t> exps2 = unary_lengths(e.after, e.fn, UnaryOp::Exp);
  expect_true("equal length: four rows",
              e.st.vector_terms == 1 && e.st.rows == params);
  expect_true("equal length: one transform at four elements, no gather",
              exps2.size() == 1 && exps2[0] == params &&
                  count_kind(e.after, e.fn, OpKind::Gather) == 0);
  expect_same("equal length", e, points(params));
}

// 13. What stays.
void test_refusals() {
  const int n = 400, g = 10;
  const std::vector<int32_t> idx = groups_of(n, g);
  // An outcome outside the support: the original term runs and throws.
  for (uint16_t opcode : {OP_POISSON_LPMF, OP_BERNOULLI_LPMF}) {
    std::vector<int32_t> y((size_t)n, 1);
    y[7] = opcode == OP_POISSON_LPMF ? -1 : 2;
    const Case c = collapse([&](Builder& b) {
      const ValueId raw = b.param(Type::vec(g));
      const ValueId arg = opcode == OP_POISSON_LPMF
                              ? vexp(b, raw)
                              : b.unary(UnaryOp::InvLogit, raw);
      b.target_add(density(b, opcode, {gather(b, arg, idx)}, 0x1, false, y));
    });
    const std::string name = std::string(opcode_name(opcode)) + " bad outcome";
    expect_true(name + ": refused",
                c.st.statistic_terms + c.st.vector_terms == 0 &&
                    count_kernel(c.after, c.fn, opcode) == 1 &&
                    std::string(refusal_of(c, opcode)) ==
                        "an outcome outside the density's support");
    const Result r = evaluate(c.after, c.fn, random_point(g, 4));
    expect_true(name + ": still throws", r.threw);
  }
  // A Reject in a loop body.
  {
    const Case c = collapse([&](Builder& b) {
      const ValueId theta = b.param(Type::vec(g));
      b.for_loop(
          b.constant_i32(0), b.constant_i32(n - 1), {},
          [&](ValueId i, const std::vector<ValueId>&) {
            const ValueId k = b.binary(BinaryOp::IMod, i, b.constant_i32(g));
            b.reject("stop");
            b.target_add(density(b, OP_POISSON_LOG_LPMF,
                                 {b.extract(theta, {k})}, 0x1, false, {1}));
            return std::vector<ValueId>{};
          });
    });
    expect_true("reject in loop: refused",
                c.st.statistic_terms == 0 &&
                    count_kind(c.after, c.fn, OpKind::For) == 1 &&
                    count_kind(c.after, c.fn, OpKind::Reject) == 1);
  }
  // An index check that the last trip fails.
  {
    const Case c = collapse([&](Builder& b) {
      const ValueId theta = b.param(Type::vec(g));
      b.for_loop(
          b.constant_i32(1), b.constant_i32(n), {},
          [&](ValueId i1, const std::vector<ValueId>&) {
            b.check_index(i1, n - 1);
            const ValueId k = b.binary(BinaryOp::IMod, i1, b.constant_i32(g));
            b.target_add(density(b, OP_POISSON_LOG_LPMF,
                                 {b.extract(theta, {k})}, 0x1, false, {1}));
            return std::vector<ValueId>{};
          });
    });
    expect_true("failing index check: refused",
                c.st.statistic_terms == 0 &&
                    count_kind(c.after, c.fn, OpKind::For) == 1 &&
                    count_kind(c.after, c.fn, OpKind::CheckIndex) == 1);
    const Result r = evaluate(c.after, c.fn, random_point(g, 5));
    expect_true("failing index check: still throws", r.threw);
  }
  // A location that is not affine, with every row distinct.
  {
    std::vector<double> y((size_t)n);
    for (int i = 0; i < n; ++i) y[(size_t)i] = 0.01 * i;
    const Case c = collapse([&](Builder& b) {
      const ValueId theta = b.param(Type::vec(n));
      b.target_add(density(b, OP_NORMAL_LPDF,
                           {b.constant_vec(y), vexp(b, theta), b.constant(1.0)},
                           0x2));
    });
    expect_true(
        "nonlinear distinct rows: refused",
        c.st.statistic_terms + c.st.linear_terms + c.st.vector_terms == 0 &&
            count_kernel(c.after, c.fn, OP_NORMAL_LPDF) == 1 &&
            std::string(refusal_of(c, OP_NORMAL_LPDF)) ==
                "too few repeated rows");
  }
  // Too few observations.
  {
    const int small = (int)kCollapseMinObservations - 1;
    const Case c = collapse([&](Builder& b) {
      const ValueId theta = b.param(Type::vec(2));
      b.target_add(density(b, OP_POISSON_LOG_LPMF,
                           {gather(b, theta, groups_of(small, 2))}, 0x1, false,
                           std::vector<int32_t>((size_t)small, 1)));
    });
    expect_true("too few observations: refused",
                c.st.statistic_terms == 0 &&
                    std::string(refusal_of(c, OP_POISSON_LOG_LPMF)) ==
                        "too few observations");
  }
  // A data-only density is a constant; nothing to do.
  {
    const Case c = collapse([&](Builder& b) {
      const ValueId theta = b.param(Type::scalar());
      b.target_add(density(b, OP_POISSON_LOG_LPMF,
                           {b.constant_vec(std::vector<double>(64, 0.5))}, 0x0,
                           false, std::vector<int32_t>(64, 1)));
      b.target_add(theta);
    });
    expect_true("data-only density: untouched",
                c.st.statistic_terms == 0 && c.report.terms.empty());
  }
}

// propto and the normalized density differ by the terms Stan drops, and
// each collapses to its own: the difference of the two collapsed log
// densities is that of the originals.
void test_propto_difference() {
  const int n = 1000, g = 10;
  const std::vector<int32_t> idx = groups_of(n, g);
  std::vector<int32_t> y((size_t)n);
  for (int i = 0; i < n; ++i) y[(size_t)i] = (i * 7) % 9;
  Case c[2];
  for (int k = 0; k < 2; ++k)
    c[k] = collapse([&](Builder& b) {
      const ValueId raw = b.param(Type::vec(g));
      b.target_add(density(b, OP_POISSON_LPMF, {gather(b, vexp(b, raw), idx)},
                           0x1, k == 1, y));
    });
  const std::vector<double> at = random_point(g, 9);
  const double before = evaluate(c[0].before, c[0].fn, at).lp -
                        evaluate(c[1].before, c[1].fn, at).lp;
  const double after = evaluate(c[0].after, c[0].fn, at).lp -
                       evaluate(c[1].after, c[1].fn, at).lp;
  // sum(-lgamma(y + 1)): what propto drops.
  double dropped = 0;
  for (int v : y) dropped -= std::lgamma(v + 1.0);
  expect_true("propto: both collapse",
              c[0].st.statistic_terms == 1 && c[1].st.statistic_terms == 1);
  const auto near = [&](double x) {
    return std::fabs(x - dropped) <= kBound * std::max(1.0, std::fabs(dropped));
  };
  expect_true("propto: the dropped constant", near(before) && near(after));
}

// The report alone, without a rewrite, says what the pass would do.
// A small grouped Poisson model that the pass collapses.
uint32_t switch_model(Module& m) {
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(8));
  b.target_add(density(b, OP_POISSON_LOG_LPMF,
                       {gather(b, theta, groups_of(800, 8))}, 0x1, false,
                       std::vector<int32_t>(800, 2)));
  return fn;
}

bool collapsed(const Module& m, uint32_t fn) {
  return count_kernel(m, fn, OP_FAMILY_GROUPED_LPDF) == 1 &&
         count_kernel(m, fn, OP_POISSON_LOG_LPMF) == 0;
}

// Runs first, while the collapse kernels are still unregistered.
// STANLI_NO_COLLAPSE stops the pass, and with ignore_env it still collapses
// nothing, because the graph pass that registers the kernels is off too.
// A later graph pass must then register them without a duplicate error.
void test_env_switch() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  test_setenv("STANLI_NO_COLLAPSE", "1", 1);
  for (const bool ignore : {false, true}) {
    Module m;
    const uint32_t fn = switch_model(m);
    CollapseOptions opt;
    opt.ignore_env = ignore;
    const CollapseStats st = pass_collapse(m, fn, opt);
    expect_true(ignore ? "switch, ignore_env: nothing" : "switch: nothing",
                st.statistic_terms == 0 && !collapsed(m, fn));
  }
  test_unsetenv("STANLI_NO_COLLAPSE");
  Module m;
  const uint32_t fn = switch_model(m);
  CollapseOptions opt;
  pass_collapse(m, fn, opt);
  expect_true("switch off again: collapsed", collapsed(m, fn));
}

// The graph pass, run after this pass, registers nothing twice.
void test_graph_pass_after() {
  Module m;
  const uint32_t fn = switch_model(m);
  CollapseOptions opt;
  opt.ignore_env = true;
  pass_collapse(m, fn, opt);
  expect_true("graph pass after: collapsed", collapsed(m, fn));
  Graph g;
  std::vector<std::pair<int, std::vector<double>>> fills;
  std::vector<int> terms, roots;
  bool threw = false;
  try {
    collapse_observations(g, fills, terms, roots);
  } catch (const std::exception&) {
    threw = true;
  }
  expect_true("graph pass after: no duplicate registration", !threw);
}

void test_analyze_only() {
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(8));
  b.target_add(density(b, OP_POISSON_LOG_LPMF,
                       {gather(b, theta, groups_of(800, 8))}, 0x1, false,
                       std::vector<int32_t>(800, 2)));
  const size_t ops = m.regions[m.functions[fn].body].ops.size();
  const CollapseReport rep = analyze_collapse(m, fn);
  expect_true("analyze: one term by groups",
              rep.terms.size() == 1 && rep.terms[0].evaluator != nullptr &&
                  std::string(rep.terms[0].evaluator) == "groups" &&
                  rep.terms[0].n == 800 && rep.terms[0].groups == 8);
  expect_true("analyze: nothing changed",
              m.regions[m.functions[fn].body].ops.size() == ops);
}

}  // namespace

int main() {
  const std::pair<const char*, void (*)()> cases[] = {
      {"env_switch", test_env_switch},
      {"linear_regression", test_linear_regression},
      {"normal_id_glm", test_normal_id_glm},
      {"normal_grouped", test_normal_grouped},
      {"bernoulli", test_bernoulli},
      {"bernoulli_logit_glm", test_bernoulli_logit_glm},
      {"poisson", test_poisson},
      {"binomial", test_binomial},
      {"continuous_families", test_continuous_families},
      {"weighted_rows", test_weighted_rows},
      {"loop_linear", test_loop_linear},
      {"loop_bernoulli_logit", test_loop_bernoulli_logit},
      {"loop_poisson_log", test_loop_poisson_log},
      {"loop_neg_binomial_rows", test_loop_neg_binomial_rows},
      {"loop_carried", test_loop_carried},
      {"unrolled_family", test_unrolled_family},
      {"scalar_merge", test_scalar_merge},
      {"expanding_gather", test_expanding_gather},
      {"refusals", test_refusals},
      {"propto_difference", test_propto_difference},
      {"analyze_only", test_analyze_only},
      {"graph_pass_after", test_graph_pass_after},
  };
  for (const auto& c : cases) {
    const int before = failures;
    try {
      c.second();
    } catch (const std::exception& e) {
      ++failures;
      std::printf("FAIL %s threw: %s\n", c.first, e.what());
    }
    std::printf("%s %s\n", failures == before ? "ok" : "FAILED", c.first);
  }
  return finish("test_stanlir_collapse");
}
