// Control-flow x feature interaction matrix across both InterpRunner and
// JitRunner (with STANLI_VERIFY_IR=1 and STANLI_POISON_SCRATCH=1).
//
// Covers 6 control-flow contexts (adaptive while+break, adaptive
// while+continue, rolled while > kUnrollFlagsMax, parameter-conditioned while,
// for with runtime break / runtime upper bound, and runtime if / ternary)
// crossed with:
//   - discrete integer densities (neg_binomial_2_log, poisson, binomial,
//     bernoulli, hypergeometric) and dynamic indexing v[n],
//   - loop-carried real scalar/vector accumulators and indexed writes v[i],
//   - effectful user-defined _lp functions (real, int, vector) in density
//     arguments, ternary branches, and short-circuit && / ||,
//   - reject(), log(x), and invalid negative-integer domain guards on taken
//     vs untaken branches,
//   - continuous densities (normal_lpdf, log_mix, pow).
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

int g_cells_run = 0;

struct Eval {
  double lp = 0.0;
  std::vector<double> grad;
};

CompiledModel compile_source(const std::string& name, const std::string& src,
                             const std::string& data_json = "{}") {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name.c_str(), r.error.c_str());
    throw std::runtime_error(name + " failed stanc3 compilation");
  }
  return compile_model(*r.mir, DataMap::from_json(data_json));
}

Eval eval_interp(const ir::StanLirProgram& prog,
                 const std::vector<double>& params) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  Eval out;
  out.grad.assign(params.size(), 0.0);
  out.lp = runner.gradient(params.data(), 1.0, out.grad.data());
  return out;
}

Eval eval_jit(const ir::StanLirProgram& prog, const std::vector<double>& params,
              const std::string& label, bool expect_throw = false) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  ir::JitPolicy policy;
  policy.mode = ir::JitMode::Force;
  policy.count_runs = true;
  ir::JitEntries e;
  e.fwd = prog.ad.fwdbwd_fn != ir::kNone ? prog.ad.fwdbwd_fn : prog.ad.fwd_fn;
  e.bwd = prog.ad.fwdbwd_fn != ir::kNone ? ir::kNone : prog.ad.bwd_fn;
  e.write_array = prog.plain_fn;
  auto jit = ir::JitRunner::compile(*prog.module, e, policy, label);
  expect_true(label + " JIT compiled", jit && jit->compiled());
  runner.set_jit(jit);
  Eval out;
  out.grad.assign(params.size(), 0.0);
  try {
    out.lp = runner.gradient(params.data(), 1.0, out.grad.data());
  } catch (const std::exception&) {
    if (!expect_throw) throw;
    expect_true(label + " JIT ran native entry before throwing",
                jit->jit_runs() > 0);
    throw;
  }
  expect_true(label + " JIT ran native entry", jit->jit_runs() > 0);
  return out;
}

std::vector<double> central_fd(const ir::StanLirProgram& prog,
                               const std::vector<double>& params,
                               double eps = 1e-6) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  std::vector<double> g(params.size(), 0.0);
  std::vector<double> p = params;
  for (size_t i = 0; i < params.size(); ++i) {
    p[i] = params[i] + eps;
    const double hi = runner.forward_double(p.data());
    p[i] = params[i] - eps;
    const double lo = runner.forward_double(p.data());
    p[i] = params[i];
    g[i] = (hi - lo) / (2.0 * eps);
  }
  return g;
}

void check_close(const std::string& label, double got, double want,
                 double rel_tol) {
  const double scale = std::max(1.0, std::fabs(want));
  const double diff = std::fabs(got - want);
  if (!(diff <= rel_tol * scale)) {
    std::fprintf(stderr, "FAIL %s: got=%.17g want=%.17g diff=%.3e tol=%.3e\n",
                 label.c_str(), got, want, diff, rel_tol * scale);
    ++failures;
  }
}

void check_vec_close(const std::string& label, const std::vector<double>& got,
                     const std::vector<double>& want, double rel_tol) {
  expect_true(label + " size", got.size() == want.size());
  const size_t n = std::min(got.size(), want.size());
  for (size_t i = 0; i < n; ++i)
    check_close(label + "[" + std::to_string(i) + "]", got[i], want[i],
                rel_tol);
}

using RefFn = std::function<Eval(const std::vector<double>&)>;

void check_cell(const std::string& label, const std::string& src,
                const std::string& data_json,
                const std::vector<std::vector<double>>& points,
                const RefFn& ref_fn, bool check_fd = true, double tol = 1e-10) {
  ++g_cells_run;
  CompiledModel cm = compile_source(label, src, data_json);
  const bool with_jit = ir::jit_available();
  for (size_t pi = 0; pi < points.size(); ++pi) {
    const std::string tag = label + " pt" + std::to_string(pi);
    const std::vector<double>& p = points[pi];
    const Eval interp = eval_interp(*cm.program.program, p);
    if (with_jit) {
      const Eval jit = eval_jit(*cm.program.program, p, tag);
      check_close(tag + " jit==interp lp", jit.lp, interp.lp, 1e-12);
      check_vec_close(tag + " jit==interp grad", jit.grad, interp.grad, 1e-12);
    }
    if (ref_fn) {
      const Eval want = ref_fn(p);
      check_close(tag + " interp lp vs ref", interp.lp, want.lp, tol);
      check_vec_close(tag + " interp grad vs ref", interp.grad, want.grad, tol);
    }
    if (check_fd) {
      const std::vector<double> fd = central_fd(*cm.program.program, p);
      check_vec_close(tag + " grad vs fd", interp.grad, fd, 1e-5);
    }
  }
}

void check_throw_pair(const std::string& label, const std::string& src,
                      const std::string& data_json,
                      const std::vector<double>& good_p,
                      const std::vector<double>& bad_p,
                      const std::string& msg_substr = "") {
  ++g_cells_run;
  CompiledModel cm = compile_source(label, src, data_json);
  const bool with_jit = ir::jit_available();
  // Untaken branch must succeed on both engines and match.
  const Eval gi = eval_interp(*cm.program.program, good_p);
  expect_true(label + " good finite", std::isfinite(gi.lp));
  if (with_jit) {
    const Eval gj = eval_jit(*cm.program.program, good_p, label + " good");
    check_close(label + " good jit==interp lp", gj.lp, gi.lp, 1e-12);
    check_vec_close(label + " good jit==interp grad", gj.grad, gi.grad, 1e-12);
  }
  // Taken branch must throw on both engines.
  bool ithrew = false;
  std::string imsg;
  try {
    (void)eval_interp(*cm.program.program, bad_p);
  } catch (const std::exception& e) {
    ithrew = true;
    imsg = e.what();
  }
  expect_true(label + " interp threw", ithrew);
  if (!msg_substr.empty()) {
    expect_true(label + " interp msg",
                imsg.find(msg_substr) != std::string::npos);
  }
  if (with_jit) {
    bool jthrew = false;
    std::string jmsg;
    try {
      (void)eval_jit(*cm.program.program, bad_p, label + " bad", true);
    } catch (const std::exception& e) {
      jthrew = true;
      jmsg = e.what();
    }
    expect_true(label + " jit threw", jthrew);
    if (!msg_substr.empty()) {
      expect_true(label + " jit msg",
                  jmsg.find(msg_substr) != std::string::npos);
    }
  }
}

// Analytical helpers matching Stan Math's propto=true lpmf/lpdf formulas.
double nb2_log_lp(int y, double eta, double phi, double* d_eta) {
  const double mu = std::exp(eta);
  const double log_p = eta - std::log(mu + phi);
  const double log_1mp = std::log(phi) - std::log(mu + phi);
  *d_eta += y - (y + phi) * (mu / (mu + phi));
  return std::lgamma(y + phi) - std::lgamma(phi) - std::lgamma(y + 1.0) +
         y * log_p + phi * log_1mp;
}

double poisson_lp(int y, double lam, double* d_lam) {
  *d_lam += y / lam - 1.0;
  return y * std::log(lam) - lam - std::lgamma(y + 1.0);
}

double binomial_lp(int y, int n, double p, double* d_p) {
  *d_p += y / p - (n - y) / (1.0 - p);
  return std::lgamma(n + 1.0) - std::lgamma(y + 1.0) -
         std::lgamma(n - y + 1.0) + y * std::log(p) + (n - y) * std::log1p(-p);
}

double bernoulli_lp(int y, double p, double* d_p) {
  *d_p += y / p - (1.0 - y) / (1.0 - p);
  return y * std::log(p) + (1.0 - y) * std::log1p(-p);
}

double normal_lp(double y, double mu, double sigma, double* d_y, double* d_mu) {
  const double z = (y - mu) / sigma;
  const double dz = -z / sigma;
  if (d_y) *d_y += dz;
  if (d_mu) *d_mu -= dz;
  return -0.5 * z * z - std::log(sigma) - 0.5 * std::log(2.0 * M_PI);
}

double hypergeo_lp(int k, int N, int a, int b) {
  auto lchoose = [](int n, int r) {
    return std::lgamma(n + 1.0) - std::lgamma(r + 1.0) -
           std::lgamma(n - r + 1.0);
  };
  return lchoose(a, k) + lchoose(b, N - k) - lchoose(a + b, N);
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

double log_mix_eval(double lambda, double l1, double l2, double* dl1,
                    double* dl2) {
  const double a = std::log(lambda) + l1;
  const double b = std::log1p(-lambda) + l2;
  const double m = std::max(a, b);
  const double lp = m + std::log(std::exp(a - m) + std::exp(b - m));
  *dl1 = std::exp(a - lp);
  *dl2 = std::exp(b - lp);
  return lp;
}

// ============================================================================
// Group A: Integer / discrete densities and dynamic indexing across CF contexts
// ============================================================================
void test_integer_cf_matrix() {
  // 1. Adaptive while + break + post-break mutation with NB2 / poisson /
  //    binomial / bernoulli / hypergeometric.
  check_cell("int_while_break_nb2_all",
             R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int n = start;
  int t = 0;
  while (t < 5) {
    target += neg_binomial_2_log_lpmf(n | eta, 2.0);
    if (eta > 0) break;
    n += 1;
    t += 1;
  }
})",
             R"({"start": 2})", {{-0.3}, {0.4}},
             [](const std::vector<double>& p) {
               const double eta = p[0];
               double lp = 0.0, g = 0.0;
               int n = 2, t = 0;
               while (t < 5) {
                 lp += nb2_log_lp(n, eta, 2.0, &g);
                 if (eta > 0) break;
                 n += 1;
                 t += 1;
               }
               return Eval{lp, {g}};
             });

  // 2. Adaptive while + continue + mutation across discrete densities.
  check_cell("int_while_continue_discrete",
             R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int n = start;
  int t = 0;
  real prob = inv_logit(eta);
  while (t < 6) {
    t += 1;
    if (eta > 0 && t == 2) {
      n += 2;
      continue;
    }
    target += poisson_lpmf(n | exp(eta));
    target += binomial_lpmf(1 | n + 2, prob);
    target += bernoulli_lpmf(t % 2 | prob);
    target += hypergeometric_lpmf(1 | 3, n + 2, 4);
    n += 1;
  }
})",
             R"({"start": 1})", {{-0.25}, {0.35}},
             [](const std::vector<double>& p) {
               const double eta = p[0];
               const double lam = std::exp(eta);
               const double pr = sigmoid(eta);
               double lp = 0.0, dlam = 0.0, dpr = 0.0;
               int n = 1, t = 0;
               while (t < 6) {
                 t += 1;
                 if (eta > 0 && t == 2) {
                   n += 2;
                   continue;
                 }
                 lp += poisson_lp(n, lam, &dlam);
                 lp += binomial_lp(1, n + 2, pr, &dpr);
                 lp += bernoulli_lp(t % 2, pr, &dpr);
                 lp += hypergeo_lp(1, 3, n + 2, 4);
                 n += 1;
               }
               return Eval{lp, {dlam * lam + dpr * pr * (1.0 - pr)}};
             });

  // 3. Rolled while (> kUnrollFlagsMax = 32 trips) with discrete densities.
  check_cell("int_while_rolled_36",
             R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int n = start;
  int t = 0;
  real lam = exp(eta);
  real pr = inv_logit(eta);
  while (t < 36) {
    target += poisson_lpmf(n % 4 | lam);
    target += binomial_lpmf(n % 2 | 3, pr);
    target += bernoulli_lpmf(t % 2 | pr);
    target += hypergeometric_lpmf(n % 2 | 2, 3, 3);
    if (eta > 0 && t == 17) break;
    n += 1;
    t += 1;
  }
})",
             R"({"start": 2})", {{-0.2}, {0.3}},
             [](const std::vector<double>& p) {
               const double eta = p[0];
               const double lam = std::exp(eta);
               const double pr = sigmoid(eta);
               double lp = 0.0, dlam = 0.0, dpr = 0.0;
               int n = 2, t = 0;
               while (t < 36) {
                 lp += poisson_lp(n % 4, lam, &dlam);
                 lp += binomial_lp(n % 2, 3, pr, &dpr);
                 lp += bernoulli_lp(t % 2, pr, &dpr);
                 lp += hypergeo_lp(n % 2, 2, 3, 3);
                 if (eta > 0 && t == 17) break;
                 n += 1;
                 t += 1;
               }
               return Eval{lp, {dlam * lam + dpr * pr * (1.0 - pr)}};
             });

  // 4. Parameter-conditioned while (no static trip bound).
  check_cell("int_while_param_cond",
             R"(
data { int<lower=0> start; }
parameters { real eta; }
model {
  int n = start;
  int t = 0;
  real cur = 0.0;
  while (cur < eta + 3.0 && t < 10) {
    target += neg_binomial_2_log_lpmf(n | eta, 2.0);
    cur += 0.9;
    n += 1;
    t += 1;
  }
})",
             R"({"start": 1})", {{-0.5}, {0.4}},
             [](const std::vector<double>& p) {
               const double eta = p[0];
               double lp = 0.0, g = 0.0;
               int n = 1, t = 0;
               double cur = 0.0;
               while (cur < eta + 3.0 && t < 10) {
                 lp += nb2_log_lp(n, eta, 2.0, &g);
                 cur += 0.9;
                 n += 1;
                 t += 1;
               }
               return Eval{lp, {g}};
             });

  // 5. for with runtime early break and for with runtime upper bound.
  check_cell("int_for_break_and_runtime_bound",
             R"(
data { int<lower=1> K; }
parameters { real eta; }
model {
  int n = 0;
  for (i in 1:6) {
    target += poisson_lpmf(n | exp(eta));
    if (eta > 0 && i == 2) break;
    n += 1;
  }
  for (j in 1:K) {
    target += neg_binomial_2_log_lpmf(j | eta, 3.0);
    if (eta < 0 && j == 2) break;
  }
})",
             R"({"K": 5})", {{-0.3}, {0.4}}, [](const std::vector<double>& p) {
               const double eta = p[0];
               const double lam = std::exp(eta);
               double lp = 0.0, dlam = 0.0, deta = 0.0;
               int n = 0;
               for (int i = 1; i <= 6; ++i) {
                 lp += poisson_lp(n, lam, &dlam);
                 if (eta > 0 && i == 2) break;
                 n += 1;
               }
               for (int j = 1; j <= 5; ++j) {
                 lp += nb2_log_lp(j, eta, 3.0, &deta);
                 if (eta < 0 && j == 2) break;
               }
               return Eval{lp, {dlam * lam + deta}};
             });

  // 6. Plain runtime if and ternary with discrete densities & dynamic index.
  check_cell("int_runtime_if_ternary_index",
             R"(
data { int<lower=1> start; }
parameters { real eta; vector[6] v; }
model {
  int n = start;
  if (eta > 0) n += 2;
  int m = eta > 0 ? start + 3 : start + 1;
  target += neg_binomial_2_log_lpmf(n | eta, 2.5);
  target += poisson_lpmf(m | exp(eta));
  target += hypergeometric_lpmf(eta > 0 ? 2 : 1 | 3, m + 2, 4);
  target += normal_lpdf(v[n] | eta, 1.0);
  target += normal_lpdf(v[m] | 0.5 * eta, 1.5);
})",
             R"({"start": 1})",
             {{-0.4, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6},
              {0.5, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6}},
             [](const std::vector<double>& p) {
               const double eta = p[0];
               const int n = eta > 0 ? 3 : 1;
               const int m = eta > 0 ? 4 : 2;
               const double lam = std::exp(eta);
               double lp = 0.0, deta = 0.0, dlam = 0.0;
               std::vector<double> g(p.size(), 0.0);
               lp += nb2_log_lp(n, eta, 2.5, &deta);
               lp += poisson_lp(m, lam, &dlam);
               lp += hypergeo_lp(eta > 0 ? 2 : 1, 3, m + 2, 4);
               lp += normal_lp(p[(size_t)n], eta, 1.0, &g[(size_t)n], &deta);
               double dhalf = 0.0;
               lp += normal_lp(p[(size_t)m], 0.5 * eta, 1.5, &g[(size_t)m],
                               &dhalf);
               g[0] = deta + dlam * lam + 0.5 * dhalf;
               return Eval{lp, g};
             });

  // 7. Dynamic indexing v[n] across break, continue, rolled while, param while.
  check_cell("int_dyn_index_loops",
             R"(
parameters { real eta; vector[6] v; }
model {
  int n = 1;
  int t = 0;
  while (t < 5) {
    target += normal_lpdf(v[n] | eta, 1.0);
    if (eta > 0 && t == 1) break;
    n = (n % 5) + 1;
    t += 1;
  }
  int k = 1;
  int s = 0;
  while (s < 35) {
    s += 1;
    if (eta < 0 && s % 3 == 0) {
      k = (k % 6) + 1;
      continue;
    }
    target += normal_lpdf(v[k] | 0.25 * eta, 2.0);
    k = (k % 6) + 1;
  }
})",
             "{}",
             {{-0.3, 0.2, -0.5, 0.7, -0.1, 0.4, -0.3},
              {0.4, 0.2, -0.5, 0.7, -0.1, 0.4, -0.3}},
             [](const std::vector<double>& p) {
               const double eta = p[0];
               double lp = 0.0, deta = 0.0, dquarter = 0.0;
               std::vector<double> g(p.size(), 0.0);
               int n = 1, t = 0;
               while (t < 5) {
                 lp += normal_lp(p[(size_t)n], eta, 1.0, &g[(size_t)n], &deta);
                 if (eta > 0 && t == 1) break;
                 n = (n % 5) + 1;
                 t += 1;
               }
               int k = 1, s = 0;
               while (s < 35) {
                 s += 1;
                 if (eta < 0 && s % 3 == 0) {
                   k = (k % 6) + 1;
                   continue;
                 }
                 lp += normal_lp(p[(size_t)k], 0.25 * eta, 2.0, &g[(size_t)k],
                                 &dquarter);
                 k = (k % 6) + 1;
               }
               g[0] = deta + 0.25 * dquarter;
               return Eval{lp, g};
             });

  // 8. Invalid negative integer domain error on taken vs untaken branches.
  check_throw_pair("int_neg_outcome_while_break",
                   R"(
parameters { real eta; }
model {
  int n = 1;
  int t = 0;
  while (t < 4) {
    target += neg_binomial_2_log_lpmf(n | eta, 2.0);
    if (eta > 0) break;
    n -= 2;
    t += 1;
  }
})",
                   "{}", {0.3}, {-0.3});

  check_throw_pair("int_neg_outcome_runtime_if",
                   R"(
parameters { real eta; }
model {
  int n = 2;
  if (eta > 0) n = -1;
  target += poisson_lpmf(n | exp(eta));
})",
                   "{}", {-0.3}, {0.3});

  check_throw_pair("int_neg_outcome_rolled_while",
                   R"(
parameters { real eta; }
model {
  int n = 1;
  int t = 0;
  while (t < 35) {
    if (eta > 0 && t == 34) n = -1;
    target += bernoulli_lpmf(n | inv_logit(eta));
    t += 1;
  }
})",
                   "{}", {-0.3}, {0.3});

  check_throw_pair("int_neg_outcome_hypergeo",
                   R"(
parameters { real eta; }
model {
  int k = eta > 0 ? -1 : 1;
  target += hypergeometric_lpmf(k | 2, 3, 3);
  target += normal_lpdf(eta | 0, 1);
})",
                   "{}", {-0.3}, {0.3});
}

// ============================================================================
// Group B: Non-int (real/vector/AD/_lp/effects/reject/continuous densities)
// ============================================================================
void test_non_int_cf_matrix() {
  // 1. Loop-carried real scalar & vector accumulators + indexed writes across
  //    break, continue, rolled while, param-conditioned while, for, and if.
  check_cell("real_vec_carried_while_break_continue",
             R"(
parameters { real eta; }
model {
  real acc = 0.0;
  vector[5] v = rep_vector(0.0, 5);
  int t = 0;
  while (t < 5) {
    t += 1;
    if (eta > 0 && t == 2) {
      v[t] = 2.0 * eta;
      acc += eta;
      continue;
    }
    v[t] = eta * t;
    acc += v[t];
    if (eta < 0 && t == 3) break;
    acc += 0.5 * eta;
  }
  target += normal_lpdf(v | acc * 0.1, 1.5);
})",
             "{}", {{-0.4}, {0.5}}, [](const std::vector<double>& p) {
               const double eta = p[0];
               double acc = 0.0, dacc = 0.0;
               double v[5] = {}, dv[5] = {};
               int t = 0;
               while (t < 5) {
                 t += 1;
                 if (eta > 0 && t == 2) {
                   v[t - 1] = 2.0 * eta;
                   dv[t - 1] = 2.0;
                   acc += eta;
                   dacc += 1.0;
                   continue;
                 }
                 v[t - 1] = eta * t;
                 dv[t - 1] = t;
                 acc += v[t - 1];
                 dacc += dv[t - 1];
                 if (eta < 0 && t == 3) break;
                 acc += 0.5 * eta;
                 dacc += 0.5;
               }
               double lp = 0.0, g = 0.0;
               for (int i = 0; i < 5; ++i) {
                 double dy = 0.0, dm = 0.0;
                 lp += normal_lp(v[i], acc * 0.1, 1.5, &dy, &dm);
                 g += dy * dv[i] + dm * 0.1 * dacc;
               }
               return Eval{lp, {g}};
             });

  check_cell("real_vec_carried_rolled_and_param_while",
             R"(
parameters { real eta; }
model {
  vector[5] v = rep_vector(0.2, 5);
  real acc = 0.0;
  int t = 0;
  while (t < 36) {
    int idx = (t % 5) + 1;
    v[idx] = v[idx] + 0.1 * eta;
    acc += v[idx];
    t += 1;
  }
  real cur = 0.0;
  int s = 0;
  while (cur < eta + 2.0 && s < 8) {
    int idx = (s % 5) + 1;
    v[idx] = v[idx] + 0.25 * eta;
    acc += 0.5 * eta;
    cur += 0.8;
    s += 1;
  }
  target += normal_lpdf(v | 0.0, 1.0) + acc;
})",
             "{}", {{-0.25}, {0.5}}, [](const std::vector<double>& p) {
               const double eta = p[0];
               double v[5] = {0.2, 0.2, 0.2, 0.2, 0.2}, dv[5] = {};
               double acc = 0.0, dacc = 0.0;
               for (int t = 0; t < 36; ++t) {
                 int i = t % 5;
                 v[i] += 0.1 * eta;
                 dv[i] += 0.1;
                 acc += v[i];
                 dacc += dv[i];
               }
               double cur = 0.0;
               int s = 0;
               while (cur < eta + 2.0 && s < 8) {
                 int i = s % 5;
                 v[i] += 0.25 * eta;
                 dv[i] += 0.25;
                 acc += 0.5 * eta;
                 dacc += 0.5;
                 cur += 0.8;
                 s += 1;
               }
               double lp = acc, g = dacc;
               for (int i = 0; i < 5; ++i) {
                 double dy = 0.0;
                 lp += normal_lp(v[i], 0.0, 1.0, &dy, nullptr);
                 g += dy * dv[i];
               }
               return Eval{lp, {g}};
             });

  check_cell("real_vec_for_break_runtime_if_ternary",
             R"(
data { int<lower=1> K; }
parameters { real eta; }
model {
  vector[4] v = rep_vector(0.0, 4);
  for (i in 1:K) {
    v[i] = eta * i;
    if (eta > 0 && i == 2) break;
  }
  if (eta > 0) {
    v[4] = 3.0 * eta;
  } else {
    v[4] = -2.0 * eta;
  }
  real bonus = eta > 0 ? 1.5 * eta : -0.5 * eta;
  target += normal_lpdf(v | bonus, 1.0);
})",
             R"({"K": 4})", {{-0.3}, {0.4}}, [](const std::vector<double>& p) {
               const double eta = p[0];
               double v[4] = {}, dv[4] = {};
               for (int i = 1; i <= 4; ++i) {
                 v[i - 1] = eta * i;
                 dv[i - 1] = i;
                 if (eta > 0 && i == 2) break;
               }
               if (eta > 0) {
                 v[3] = 3.0 * eta;
                 dv[3] = 3.0;
               } else {
                 v[3] = -2.0 * eta;
                 dv[3] = -2.0;
               }
               const double bonus = eta > 0 ? 1.5 * eta : -0.5 * eta;
               const double dbonus = eta > 0 ? 1.5 : -0.5;
               double lp = 0.0, g = 0.0;
               for (int i = 0; i < 4; ++i) {
                 double dy = 0.0, dm = 0.0;
                 lp += normal_lp(v[i], bonus, 1.0, &dy, &dm);
                 g += dy * dv[i] + dm * dbonus;
               }
               return Eval{lp, {g}};
             });

  // 2. Effectful user-defined _lp functions (int, real, vector) in density
  //    args, ternary, and short-circuit && / || — evaluated at most once.
  check_cell("lp_funcs_int_real_vector_ternary_short_circuit",
             R"(
functions {
  int int_arg_lp(real x) {
    target += 0.5 * x;
    return x > 0 ? 1 : 2;
  }
  real real_arg_lp(real x) {
    target += 0.25 * x * x;
    return 1.5 * x;
  }
  real alt_real_arg_lp(real x) {
    target += 0.9 * x;
    return -0.75 * x;
  }
  vector vec_arg_lp(real x) {
    target += -0.3 * x;
    return [x, 2.0 * x]';
  }
  int cond_lp(real x) {
    target += 0.7 * x;
    return x > -0.5 ? 1 : 0;
  }
}
parameters { real eta; }
model {
  int t = 0;
  while (t < 3) {
    target += neg_binomial_2_log_lpmf(int_arg_lp(eta) | eta, 2.0);
    target += poisson_lpmf(int_arg_lp(eta) | exp(eta));
    target += normal_lpdf(real_arg_lp(eta) | 0.0, 1.0);
    if (eta > 0) break;
    t += 1;
  }
  if (eta > 0) {
    vector[2] w = vec_arg_lp(eta);
    target += normal_lpdf(w | 0.0, 1.0);
  }
  real tv = eta > 0 ? real_arg_lp(eta) : alt_real_arg_lp(eta);
  target += tv;
  if ((eta > 0) && (cond_lp(eta) == 1)) target += 0.1 * eta;
  if ((eta > 0) || (cond_lp(eta) == 1)) target += 0.2 * eta;
})",
             "{}", {{-0.2}, {0.3}}, [](const std::vector<double>& p) {
               const double eta = p[0];
               double lp = 0.0, g = 0.0;
               const auto int_arg = [&]() {
                 lp += 0.5 * eta;
                 g += 0.5;
                 return eta > 0 ? 1 : 2;
               };
               const auto real_arg = [&]() {
                 lp += 0.25 * eta * eta;
                 g += 0.5 * eta;
                 return 1.5 * eta;
               };
               const auto cond = [&]() {
                 lp += 0.7 * eta;
                 g += 0.7;
                 return eta > -0.5 ? 1 : 0;
               };
               int t = 0;
               while (t < 3) {
                 lp += nb2_log_lp(int_arg(), eta, 2.0, &g);
                 double dlam = 0.0;
                 const double lam = std::exp(eta);
                 lp += poisson_lp(int_arg(), lam, &dlam);
                 g += dlam * lam;
                 double dy = 0.0;
                 lp += normal_lp(real_arg(), 0.0, 1.0, &dy, nullptr);
                 g += 1.5 * dy;
                 if (eta > 0) break;
                 t += 1;
               }
               if (eta > 0) {
                 lp += -0.3 * eta;
                 g += -0.3;
                 double dy0 = 0.0, dy1 = 0.0;
                 lp += normal_lp(eta, 0.0, 1.0, &dy0, nullptr);
                 lp += normal_lp(2.0 * eta, 0.0, 1.0, &dy1, nullptr);
                 g += dy0 + 2.0 * dy1;
               }
               const double tv =
                   eta > 0 ? (lp += 0.25 * eta * eta, g += 0.5 * eta, 1.5 * eta)
                           : (lp += 0.9 * eta, g += 0.9, -0.75 * eta);
               lp += tv;
               g += eta > 0 ? 1.5 : -0.75;
               if (eta > 0 && cond() == 1) {
                 lp += 0.1 * eta;
                 g += 0.1;
               }
               if (eta > 0 || cond() == 1) {
                 lp += 0.2 * eta;
                 g += 0.2;
               }
               return Eval{lp, {g}};
             });

  // 3. reject() and log(x) domain guards on taken vs untaken branches.
  check_throw_pair("reject_while_break",
                   R"(
parameters { real eta; }
model {
  int t = 0;
  while (t < 4) {
    target += normal_lpdf(eta | t, 1.0);
    if (eta > 0) break;
    if (t == 2) reject("bad path");
    t += 1;
  }
})",
                   "{}", {0.4}, {-0.4}, "bad path");

  check_throw_pair("reject_rolled_while",
                   R"(
parameters { real eta; }
model {
  int t = 0;
  while (t < 35) {
    target += normal_lpdf(eta | 0.0, 1.0);
    if (eta < 0 && t == 33) reject("rolled reject");
    t += 1;
  }
})",
                   "{}", {0.3}, {-0.3}, "rolled reject");

  check_throw_pair("log_guard_runtime_if_ternary",
                   R"(
parameters { real eta; }
model {
  real s = eta > 0 ? log(eta) : -eta;
  if (eta < -0.5) s += log(eta);
  target += normal_lpdf(s | 0.0, 1.0);
})",
                   "{}", {-0.2}, {-0.8});

  check_throw_pair("log_guard_while_continue",
                   R"(
parameters { real eta; }
model {
  int t = 0;
  while (t < 4) {
    t += 1;
    if (eta < 0) {
      target += normal_lpdf(eta | 0.0, 1.0);
      continue;
    }
    if (t == 2) target += normal_lpdf(log(eta - 0.5) | 0.0, 1.0);
  }
})",
                   "{}", {-0.3}, {0.3});

  // 4. Continuous densities (normal_lpdf, log_mix, pow) across all CF contexts.
  check_cell("cont_densities_all_cf",
             R"(
data { int<lower=1> K; }
parameters { real eta; }
model {
  real acc = 0.0;
  int t = 0;
  while (t < 4) {
    target += log_mix(0.35, normal_lpdf(eta | 0.0, 1.0),
                      normal_lpdf(eta | 1.5, 0.8));
    target += pow(1.2 + 0.1 * t, eta);
    if (eta > 0 && t == 1) break;
    t += 1;
  }
  int s = 0;
  while (s < 35) {
    s += 1;
    if (eta < 0 && s == 5) {
      acc += 0.2 * eta;
      continue;
    }
    acc += pow(1.05, eta) * 0.01;
  }
  for (i in 1:K) {
    target += normal_lpdf(eta | i * 0.2, 1.0);
    if (eta < 0 && i == 2) break;
  }
  real z = eta > 0 ? pow(eta + 1.0, 2.0) : pow(1.0 - eta, 1.5);
  target += acc + z;
})",
             R"({"K": 4})", {{-0.3}, {0.4}}, [](const std::vector<double>& p) {
               const double eta = p[0];
               double lp = 0.0, g = 0.0;
               int t = 0;
               while (t < 4) {
                 double d1 = 0.0, d2 = 0.0, w1 = 0.0, w2 = 0.0;
                 const double l1 = normal_lp(eta, 0.0, 1.0, &d1, nullptr);
                 const double l2 = normal_lp(eta, 1.5, 0.8, &d2, nullptr);
                 lp += log_mix_eval(0.35, l1, l2, &w1, &w2);
                 g += w1 * d1 + w2 * d2;
                 const double base = 1.2 + 0.1 * t;
                 const double pv = std::pow(base, eta);
                 lp += pv;
                 g += pv * std::log(base);
                 if (eta > 0 && t == 1) break;
                 t += 1;
               }
               int s = 0;
               while (s < 35) {
                 s += 1;
                 if (eta < 0 && s == 5) {
                   lp += 0.2 * eta;
                   g += 0.2;
                   continue;
                 }
                 const double pv = std::pow(1.05, eta);
                 lp += pv * 0.01;
                 g += pv * std::log(1.05) * 0.01;
               }
               for (int i = 1; i <= 4; ++i) {
                 double d = 0.0;
                 lp += normal_lp(eta, i * 0.2, 1.0, &d, nullptr);
                 g += d;
                 if (eta < 0 && i == 2) break;
               }
               if (eta > 0) {
                 lp += std::pow(eta + 1.0, 2.0);
                 g += 2.0 * (eta + 1.0);
               } else {
                 lp += std::pow(1.0 - eta, 1.5);
                 g += -1.5 * std::sqrt(1.0 - eta);
               }
               return Eval{lp, {g}};
             });
}

}  // namespace

int main() {
  test_integer_cf_matrix();
  test_non_int_cf_matrix();
  std::printf("test_cf_matrix: %d cells\n", g_cells_run);
  return finish("test_cf_matrix");
}
