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
#include <stanli/rng_draw.hpp>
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

void check_u3_eval(const std::string& label, const std::string& src,
                   const std::string& data_json,
                   const std::vector<double>& params,
                   const std::function<void(const Eval&)>& verify_eval,
                   bool check_fd = true) {
  const CompiledModel cm = compile_source(label, src, data_json);
  const Eval interp = eval_interp(*cm.program.program, params);
  verify_eval(interp);
  ++g_cells_run;
  if (check_fd && !params.empty()) {
    const std::vector<double> fd = central_fd(*cm.program.program, params);
    for (size_t i = 0; i < params.size(); ++i) {
      const double scale = 1.0 + std::fabs(fd[i]);
      if (!(std::fabs(interp.grad[i] - fd[i]) <= 1e-5 * scale)) {
        std::fprintf(stderr, "  %s interp grad[%zu]=%.17g vs fd=%.17g\n",
                     label.c_str(), i, interp.grad[i], fd[i]);
        expect_true(label + " interp grad matches FD", false);
        break;
      }
    }
  }
  if (ir::jit_available()) {
    const Eval jit = eval_jit(*cm.program.program, params, label);
    verify_eval(jit);
    const double lp_scale = 1.0 + std::fabs(interp.lp);
    expect_true(label + " jit lp matches interp",
                std::fabs(jit.lp - interp.lp) <= 1e-12 * lp_scale);
    for (size_t i = 0; i < params.size(); ++i) {
      const double g_scale = 1.0 + std::fabs(interp.grad[i]);
      if (!(std::fabs(jit.grad[i] - interp.grad[i]) <= 1e-12 * g_scale)) {
        std::fprintf(stderr, "  %s jit grad[%zu]=%.17g vs interp=%.17g\n",
                     label.c_str(), i, jit.grad[i], interp.grad[i]);
        expect_true(label + " jit grad matches interp", false);
        break;
      }
    }
    ++g_cells_run;
  }
}

void check_u3_throws(const std::string& label, const std::string& src,
                     const std::string& data_json,
                     const std::vector<double>& params) {
  const CompiledModel cm = compile_source(label, src, data_json);
  bool interp_threw = false;
  try {
    (void)eval_interp(*cm.program.program, params);
  } catch (const std::exception&) {
    interp_threw = true;
  }
  expect_true(label + " interp throws", interp_threw);
  ++g_cells_run;
  if (ir::jit_available()) {
    bool jit_threw = false;
    try {
      (void)eval_jit(*cm.program.program, params, label, /*expect_throw=*/true);
    } catch (const std::exception&) {
      jit_threw = true;
    }
    expect_true(label + " jit throws", jit_threw);
    ++g_cells_run;
  }
}

void test_u3_segment_and_sub_row() {
  // segment() with runtime i on vector, row_vector, and array (incl. empty).
  const std::string seg_src = R"(
    data { int i; int j; }
    parameters { vector[5] v; row_vector[5] rv; }
    model {
      array[5] real a = {1.0, 2.0, 3.0, 4.0, 5.0};
      vector[2] sv = segment(v, i, 2);
      row_vector[2] srv = segment(rv, j, 2);
      array[2] real sa = segment(a, i, 2);
      vector[0] empty_v = segment(v, i, 0);
      target += 1.5 * sv[1] + 2.5 * sv[2] + 0.5 * srv[1] - srv[2]
              + sum(sa) + sum(empty_v);
    }
  )";
  const std::vector<double> seg_p{0.2, -0.4, 0.7,  1.1, -0.3,
                                  0.5, 0.9,  -0.2, 0.4, 1.3};
  check_u3_eval(
      "u3_segment_runtime", seg_src, R"({"i": 2, "j": 4})", seg_p,
      [](const Eval& e) {
        const double want =
            1.5 * (-0.4) + 2.5 * 0.7 + 0.5 * 0.4 - 1.3 + (2.0 + 3.0);
        expect_true("u3_segment_runtime lp", std::fabs(e.lp - want) <= 1e-12);
        const std::vector<double> wg{0, 1.5, 2.5, 0, 0, 0, 0, 0, 0.5, -1.0};
        for (size_t k = 0; k < wg.size(); ++k)
          expect_true("u3_segment_runtime grad",
                      std::fabs(e.grad[k] - wg[k]) <= 1e-12);
      });
  check_u3_throws("u3_segment_oob_low", seg_src, R"({"i": 0, "j": 2})", seg_p);
  check_u3_throws("u3_segment_oob_high", seg_src, R"({"i": 5, "j": 2})", seg_p);
  // segment with empty count still checks i in 1..len.
  const std::string seg_empty_src = R"(
    data { int i; }
    parameters { vector[4] v; }
    model {
      vector[0] e = segment(v, i, 0);
      target += sum(v) + sum(e);
    }
  )";
  check_u3_throws("u3_segment_empty_oob", seg_empty_src, R"({"i": 5})",
                  {1, 2, 3, 4});

  // sub_row() with static and runtime (i, j) + AD + OOB checks.
  const std::string subrow_src = R"(
    data { int r; int c; }
    parameters { matrix[3, 4] M; }
    model {
      row_vector[2] s_rt = sub_row(M, r, c, 2);
      row_vector[2] s_st = sub_row(M, 1, 2, 2);
      row_vector[0] s_empty = sub_row(M, r, c, 0);
      target += 2.0 * s_rt[1] + 3.0 * s_rt[2] - s_st[1] + 0.5 * s_st[2]
              + sum(s_empty);
    }
  )";
  // Column-major 3x4: M(i, j) = params[(j - 1) * 3 + (i - 1)]
  std::vector<double> mat_p;
  for (int k = 1; k <= 12; ++k) mat_p.push_back(0.25 * k);
  check_u3_eval(
      "u3_sub_row_runtime", subrow_src, R"({"r": 2, "c": 3})", mat_p,
      [&](const Eval& e) {
        auto M = [&](int r, int c) { return mat_p[(c - 1) * 3 + (r - 1)]; };
        const double want =
            2.0 * M(2, 3) + 3.0 * M(2, 4) - M(1, 2) + 0.5 * M(1, 3);
        expect_true("u3_sub_row_runtime lp", std::fabs(e.lp - want) <= 1e-12);
        std::vector<double> wg(12, 0.0);
        wg[(3 - 1) * 3 + (2 - 1)] += 2.0;
        wg[(4 - 1) * 3 + (2 - 1)] += 3.0;
        wg[(2 - 1) * 3 + (1 - 1)] += -1.0;
        wg[(3 - 1) * 3 + (1 - 1)] += 0.5;
        for (size_t k = 0; k < 12; ++k)
          expect_true("u3_sub_row_runtime grad",
                      std::fabs(e.grad[k] - wg[k]) <= 1e-12);
      });
  check_u3_throws("u3_sub_row_oob_r", subrow_src, R"({"r": 4, "c": 1})", mat_p);
  check_u3_throws("u3_sub_row_oob_c", subrow_src, R"({"r": 1, "c": 4})", mat_p);
  check_u3_throws("u3_sub_row_oob_low", subrow_src, R"({"r": 0, "c": 1})",
                  mat_p);
  const std::string subrow_neg_src = R"(
    parameters { matrix[3, 4] M; }
    model {
      row_vector[0] s = sub_row(M, 1, 1, -1);
      target += sum(M) + sum(s);
    }
  )";
  check_u3_throws("u3_sub_row_neg_ncols", subrow_neg_src, "{}", mat_p);
}

void test_u3_ranged_reductions() {
  // All 8 reductions over runtime v[lo:hi] on AD vector + non-AD data vector.
  const std::string red_src = R"(
    data { int lo; int hi; vector[5] d; }
    parameters { vector[5] v; }
    model {
      target += sum(v[lo:hi]) + mean(v[lo:hi]) + sd(v[lo:hi])
              + variance(v[lo:hi]) + min(v[lo:hi]) + max(v[lo:hi])
              + prod(v[lo:hi]) + log_sum_exp(v[lo:hi]);
      target += prod(d[lo:hi]) + sum(d[lo:hi]) + mean(d[lo:hi])
              + sd(d[lo:hi]) + variance(d[lo:hi]) + min(d[lo:hi])
              + max(d[lo:hi]) + log_sum_exp(d[lo:hi]);
    }
  )";
  const std::string data_mid =
      R"({"lo": 2, "hi": 4, "d": [1.1, 1.5, 2.0, 2.5, 0.7]})";
  const std::vector<double> p{0.6, 1.2, 1.8, 2.7, -0.5};
  auto expected_all = [](const std::vector<double>& x, int lo, int hi) {
    double s = 0, pr = 1, mn = std::numeric_limits<double>::infinity(),
           mx = -std::numeric_limits<double>::infinity();
    const int n = hi - lo + 1;
    for (int i = lo - 1; i < hi; ++i) {
      s += x[i];
      pr *= x[i];
      if (x[i] < mn) mn = x[i];
      if (x[i] > mx) mx = x[i];
    }
    const double mu = s / n;
    double ss = 0;
    for (int i = lo - 1; i < hi; ++i) ss += (x[i] - mu) * (x[i] - mu);
    const double vr = n == 1 ? 0.0 : ss / (n - 1);
    const double sd = std::sqrt(vr);
    double se = 0;
    for (int i = lo - 1; i < hi; ++i) se += std::exp(x[i] - mx);
    const double lse = mx + std::log(se);
    return s + mu + sd + vr + mn + mx + pr + lse;
  };
  const std::vector<double> d{1.1, 1.5, 2.0, 2.5, 0.7};
  check_u3_eval("u3_ranged_all_mid", red_src, data_mid, p, [&](const Eval& e) {
    const double want = expected_all(p, 2, 4) + expected_all(d, 2, 4);
    expect_true("u3_ranged_all_mid lp", std::fabs(e.lp - want) <= 1e-11);
  });
  // Single-element range: sd == 0, variance == 0, zero NaN gradients.
  const std::string data_one =
      R"({"lo": 3, "hi": 3, "d": [1.1, 1.5, 2.0, 2.5, 0.7]})";
  check_u3_eval("u3_ranged_all_one", red_src, data_one, p, [&](const Eval& e) {
    const double want = expected_all(p, 3, 3) + expected_all(d, 3, 3);
    expect_true("u3_ranged_all_one lp", std::fabs(e.lp - want) <= 1e-11);
    // For single element: sum(1) + mean(1) + sd(0) + var(0) + min(1) + max(1) +
    // prod(1) + lse(1) = 6.
    expect_true("u3_ranged_all_one grad[2]",
                std::fabs(e.grad[2] - 6.0) <= 1e-11);
    expect_true("u3_ranged_all_one grad[0]", std::fabs(e.grad[0]) <= 1e-12);
  });
  // OOB non-empty range still rejects.
  check_u3_throws("u3_ranged_oob_low", red_src,
                  R"({"lo": 0, "hi": 2, "d": [1.1, 1.5, 2.0, 2.5, 0.7]})", p);
  check_u3_throws("u3_ranged_oob_high", red_src,
                  R"({"lo": 2, "hi": 6, "d": [1.1, 1.5, 2.0, 2.5, 0.7]})", p);

  // Empty range semantics: sum=0, prod=1, lse=-inf, min=+inf, max=-inf.
  const std::string empty_ok_src = R"(
    data { int lo; int hi; }
    parameters { vector[4] v; }
    model {
      real s = sum(v[lo:hi]);
      real pr = prod(v[lo:hi]);
      real lse = log_sum_exp(v[lo:hi]);
      real mn = min(v[lo:hi]);
      real mx = max(v[lo:hi]);
      target += s + pr + (is_inf(lse) && lse < 0 ? 1.0 : 0.0)
              + (is_inf(mn) && mn > 0 ? 2.0 : 0.0)
              + (is_inf(mx) && mx < 0 ? 4.0 : 0.0)
              + 0.5 * sum(v);
    }
  )";
  check_u3_eval("u3_ranged_empty_identities", empty_ok_src,
                R"({"lo": 3, "hi": 1})", {1, 2, 3, 4}, [](const Eval& e) {
                  // 0 + 1 + 1 + 2 + 4 + 0.5 * 10 = 13.0
                  expect_true("u3_ranged_empty_identities lp",
                              std::fabs(e.lp - 13.0) <= 1e-12);
                });
  // Empty mean / sd / variance must throw.
  for (const char* fn : {"mean", "sd", "variance"}) {
    const std::string s = std::string(R"(
      data { int lo; int hi; }
      parameters { vector[4] v; }
      model { target += )") +
                          fn + "(v[lo:hi]); }";
    check_u3_throws(std::string("u3_ranged_empty_") + fn, s,
                    R"({"lo": 3, "hi": 1})", {1, 2, 3, 4});
  }

  // head()/tail() runtime length reductions + OOB checks.
  const std::string ht_src = R"(
    data { int n; }
    parameters { vector[5] v; }
    model {
      target += sum(head(v, n)) + 2.0 * prod(tail(v, n));
    }
  )";
  check_u3_eval(
      "u3_head_tail_runtime", ht_src, R"({"n": 2})", p, [&](const Eval& e) {
        const double want = (p[0] + p[1]) + 2.0 * (p[3] * p[4]);
        expect_true("u3_head_tail_runtime lp", std::fabs(e.lp - want) <= 1e-12);
      });
  check_u3_eval(
      "u3_head_tail_zero", ht_src, R"({"n": 0})", p, [](const Eval& e) {
        expect_true("u3_head_tail_zero lp", std::fabs(e.lp - 2.0) <= 1e-12);
      });
  check_u3_throws("u3_head_tail_oob_neg", ht_src, R"({"n": -1})", p);
  check_u3_throws("u3_head_tail_oob_hi", ht_src, R"({"n": 6})", p);

  // Non-AD ranged prod in generated quantities.
  const std::string gq_src = R"(
    data { int lo; int hi; vector[4] d; }
    parameters { real mu; }
    model { mu ~ normal(0, 1); }
    generated quantities {
      real p_gq = prod(d[lo:hi]);
      real s_gq = sum(d[lo:hi]);
    }
  )";
  const CompiledModel gq_cm =
      compile_source("u3_gq_ranged_prod", gq_src,
                     R"({"lo": 2, "hi": 3, "d": [2.0, 3.0, 5.0, 7.0]})");
  expect_true("u3_gq_ranged_prod has write_array",
              gq_cm.write_array.has_value());
  if (gq_cm.write_array) {
    Executor wex(gq_cm.write_array->program);
    const std::vector<double> q{0.0};
    wex.set_values(0, q.data(), q.size());
    wex.forward_value_only();
    bool saw_p = false, saw_s = false;
    for (const auto& col : gq_cm.write_array->columns) {
      if (col.name == "p_gq") {
        saw_p = true;
        check_close("u3_gq_ranged_prod p_gq", wex.value_ptr(col.slot)[0], 15.0,
                    1e-12);
      } else if (col.name == "s_gq") {
        saw_s = true;
        check_close("u3_gq_ranged_prod s_gq", wex.value_ptr(col.slot)[0], 8.0,
                    1e-12);
      }
    }
    expect_true("u3_gq_ranged_prod saw p_gq and s_gq", saw_p && saw_s);
    ++g_cells_run;
  }
}

void test_u3_linspaced_and_one_hot_runtime() {
  // Real linspaced_{vector,row_vector,array} and linspaced_int_array with
  // runtime data lo/hi (indexed from data arrays inside a while loop so
  // stanc3 sees data-typed arguments while lowering sees runtime values).
  const std::string ls_src = R"(
    data {
      array[2] real los;
      array[2] real his;
      array[2] int ilos;
      array[2] int ihis;
      int n_steps;
    }
    parameters { real scale; }
    model {
      real acc = 0.0;
      vector[5] w = [1.0, 2.0, 3.0, 4.0, 5.0]';
      int t = 1;
      while (t <= n_steps) {
        vector[5] lv = linspaced_vector(5, los[t], his[t]);
        row_vector[5] lrv = linspaced_row_vector(5, los[t], his[t]);
        array[5] real la = linspaced_array(5, los[t], his[t]);
        array[5] int li = linspaced_int_array(5, ilos[t], ihis[t]);
        vector[1] l1 = linspaced_vector(1, los[t], his[t]);
        vector[0] l0 = linspaced_vector(0, los[t], his[t]);
        acc += dot_product(lv, w) + 0.5 * sum(lrv) + sum(la)
             + sum(li) + 3.0 * l1[1] + sum(l0);
        t += 1;
      }
      target += acc * scale;
    }
  )";
  // Test flip case (|hi| < |lo|) and divisor branch (ihi - ilo + 1 < 5).
  check_u3_eval(
      "u3_linspaced_flip_and_int", ls_src,
      R"({"los": [-3.0, -3.0], "his": [1.0, 1.0], "ilos": [10, 10], "ihis": [12, 12], "n_steps": 1})",
      {1.5}, [](const Eval& e) {
        // lv = [-3, -2, -1, 0, 1], dot = -5, 0.5*sum = -2.5, sum = -5
        // li = [10, 10, 11, 11, 12] -> sum = 54, 3*l1[1] = 3
        const double want = (-5.0 - 2.5 - 5.0 + 54.0 + 3.0) * 1.5;
        expect_true("u3_linspaced_flip_and_int lp",
                    std::fabs(e.lp - want) <= 1e-12);
      });
  // Multiplier branch (ihi - ilo + 1 >= 5) and normal |hi| >= |lo|.
  check_u3_eval(
      "u3_linspaced_normal_and_int", ls_src,
      R"({"los": [1.0, 1.0], "his": [5.0, 5.0], "ilos": [0, 0], "ihis": [8, 8], "n_steps": 1})",
      {2.0}, [](const Eval& e) {
        // lv = [1, 2, 3, 4, 5], dot = 55, 0.5*15 = 7.5, sum=15,
        // li=[0,2,4,6,8]=20, 3*5=15
        const double want = (55.0 + 7.5 + 15.0 + 20.0 + 15.0) * 2.0;
        expect_true("u3_linspaced_normal_and_int lp",
                    std::fabs(e.lp - want) <= 1e-12);
      });
  // Runtime loop over varying bounds (hit !all_known branch directly).
  const std::string ls_rt_src = R"(
    data {
      array[2] real los;
      array[2] real his;
      array[2] int ilos;
      array[2] int ihis;
      int n_steps;
    }
    parameters { real scale; }
    model {
      real acc = 0.0;
      for (t in 1:n_steps) {
        if (scale > 0) {
          vector[5] lv = linspaced_vector(5, los[t], his[t]);
          array[5] int li = linspaced_int_array(5, ilos[t], ihis[t]);
          acc += sum(lv) + sum(li);
        }
      }
      target += acc * scale;
    }
  )";
  check_u3_eval(
      "u3_linspaced_runtime_branch", ls_rt_src,
      R"({"los": [-3.0, 1.0], "his": [1.0, 5.0], "ilos": [10, 0], "ihis": [12, 8], "n_steps": 2})",
      {1.0}, [](const Eval& e) {
        // t=1: sum(lv)=-5, sum(li)=54; t=2: sum(lv)=15, sum(li)=20; total = 84
        expect_true("u3_linspaced_runtime_branch lp",
                    std::fabs(e.lp - 84.0) <= 1e-12);
      });
  check_u3_throws(
      "u3_linspaced_hi_lt_lo", ls_src,
      R"({"los": [3.0, 3.0], "his": [1.0, 1.0], "ilos": [0, 0], "ihis": [4, 4], "n_steps": 1})",
      {1.0});
  check_u3_throws(
      "u3_linspaced_int_hi_lt_lo", ls_src,
      R"({"los": [1.0, 1.0], "his": [3.0, 3.0], "ilos": [5, 5], "ihis": [2, 2], "n_steps": 1})",
      {1.0});
  // Runtime non-finite lo/hi rejected (via 1.0 / 0.0 inside data expression).
  const std::string ls_inf_src = R"(
    data { real lo; real hi; int make_inf; }
    parameters { real scale; }
    model {
      vector[3] lv = linspaced_vector(3, lo, make_inf ? 1.0 / 0.0 : hi);
      target += sum(lv) * scale;
    }
  )";
  check_u3_throws("u3_linspaced_inf", ls_inf_src,
                  R"({"lo": 1.0, "hi": 2.0, "make_inf": 1})", {1.0});
  const std::string ls_neg_src = R"(
    data { real lo; real hi; }
    parameters { real x; }
    model {
      vector[0] z = linspaced_vector(-1, lo, hi);
      target += x + sum(z);
    }
  )";
  check_u3_throws("u3_linspaced_neg_n", ls_neg_src, R"({"lo": 0.0, "hi": 1.0})",
                  {0.0});

  // one_hot_{vector,row_vector,array,int_array} with runtime k.
  const std::string oh_src = R"(
    data { int k; }
    parameters { vector[4] v; }
    model {
      vector[4] ohv = one_hot_vector(4, k);
      row_vector[4] ohrv = one_hot_row_vector(4, k);
      array[4] real oha = one_hot_array(4, k);
      array[4] int ohi = one_hot_int_array(4, k);
      target += dot_product(ohv, v) + 2.0 * (ohrv * v)
              + 3.0 * oha[k] + 4.0 * ohi[k];
    }
  )";
  check_u3_eval("u3_one_hot_runtime", oh_src, R"({"k": 3})",
                {0.1, 0.2, 0.9, 0.4}, [](const Eval& e) {
                  const double want = 0.9 + 2.0 * 0.9 + 3.0 + 4.0;
                  expect_true("u3_one_hot_runtime lp",
                              std::fabs(e.lp - want) <= 1e-12);
                  expect_true("u3_one_hot_runtime grad[2]",
                              std::fabs(e.grad[2] - 3.0) <= 1e-12);
                  expect_true("u3_one_hot_runtime grad[0]",
                              std::fabs(e.grad[0]) <= 1e-12);
                });
  check_u3_throws("u3_one_hot_k_zero", oh_src, R"({"k": 0})", {1, 2, 3, 4});
  check_u3_throws("u3_one_hot_k_high", oh_src, R"({"k": 5})", {1, 2, 3, 4});
  const std::string oh_zero_n_src = R"(
    data { int k; }
    parameters { real x; }
    model {
      vector[0] z = one_hot_vector(0, k);
      target += x + sum(z);
    }
  )";
  check_u3_throws("u3_one_hot_n_zero", oh_zero_n_src, R"({"k": 1})", {0.0});
}

void test_u3_int_prod_and_empty_slices() {
  // prod(array[] int): empty, singleton, data, and parameter-controlled loop.
  const std::string int_prod_src = R"(
    data { array[4] int d; int k; }
    parameters { real x; }
    model {
      array[0] int empty_a;
      array[1] int one_a = {7};
      array[4] int rt;
      for (i in 1:4) {
        if (x > 0)
          rt[i] = i + k;
        else
          rt[i] = i;
      }
      target += (prod(empty_a) + prod(one_a) + prod(d) + prod(rt)) * x;
    }
  )";
  // empty=1, one=7, d=[2,3,4,5]->120, rt(x>0,k=1)=[2,3,4,5]->120
  check_u3_eval("u3_int_prod_pos", int_prod_src,
                R"({"d": [2, 3, 4, 5], "k": 1})", {0.5}, [](const Eval& e) {
                  const double want = (1 + 7 + 120 + 120) * 0.5;
                  expect_true("u3_int_prod_pos lp",
                              std::fabs(e.lp - want) <= 1e-12);
                });
  // rt(x<0)=[1,2,3,4]->24
  check_u3_eval("u3_int_prod_neg", int_prod_src,
                R"({"d": [2, 3, 4, 5], "k": 1})", {-0.5}, [](const Eval& e) {
                  const double want = (1 + 7 + 120 + 24) * (-0.5);
                  expect_true("u3_int_prod_neg lp",
                              std::fabs(e.lp - want) <= 1e-12);
                });

  // Empty affine runtime slice v[i : i - 1] (read & assign) + inverted v[3:1] =
  // rep_vector(0, 0).
  const std::string empty_slice_src = R"(
    data { int i; }
    parameters { vector[4] theta; }
    model {
      vector[4] v = theta;
      v[3:1] = rep_vector(0, 0);
      v[i : i - 1] = rep_vector(0, 0);
      row_vector[4] rv = theta';
      rv[3:1] = rep_row_vector(0, 0);
      target += sum(v) + sum(v[i : i - 1]) + sum(v[i : i - 2]) + sum(rv);
    }
  )";
  // Must succeed even when i is 0 or 10 because hi < lo is empty!
  check_u3_eval("u3_empty_slices_i2", empty_slice_src, R"({"i": 2})",
                {1, 2, 3, 4}, [](const Eval& e) {
                  expect_true("u3_empty_slices_i2 lp",
                              std::fabs(e.lp - 20.0) <= 1e-12);
                });
  check_u3_eval("u3_empty_slices_i0", empty_slice_src, R"({"i": 0})",
                {1, 2, 3, 4}, [](const Eval& e) {
                  expect_true("u3_empty_slices_i0 lp",
                              std::fabs(e.lp - 20.0) <= 1e-12);
                });
  check_u3_eval("u3_empty_slices_i10", empty_slice_src, R"({"i": 10})",
                {1, 2, 3, 4}, [](const Eval& e) {
                  expect_true("u3_empty_slices_i10 lp",
                              std::fabs(e.lp - 20.0) <= 1e-12);
                });
  // Non-empty affine runtime slice out of bounds MUST still throw.
  const std::string bad_affine_src = R"(
    data { int i; }
    parameters { vector[4] v; }
    model {
      target += sum(v[i : i + 1]);
    }
  )";
  check_u3_throws("u3_affine_oob_low", bad_affine_src, R"({"i": 0})",
                  {1, 2, 3, 4});
  check_u3_throws("u3_affine_oob_high", bad_affine_src, R"({"i": 4})",
                  {1, 2, 3, 4});
  // int32 wraparound in symbolically empty affine slice must still throw
  // (i = INT_MIN + 1 => i - 3 wraps to INT_MAX - 1 >= i).
  const std::string wrap_affine_assign_src = R"(
    data { int i; }
    parameters { vector[2] theta; }
    model {
      vector[2] v = theta;
      v[i : i - 3] = rep_vector(0, 0);
      target += sum(v);
    }
  )";
  check_u3_throws("u3_affine_wrap_assign", wrap_affine_assign_src,
                  R"({"i": -2147483647})", {1.0, 2.0});
  const std::string wrap_affine_m1_src = R"(
    data { int i; }
    parameters { vector[2] theta; }
    model {
      vector[2] v = theta;
      v[i : i - 1] = rep_vector(0, 0);
      target += sum(v);
    }
  )";
  check_u3_throws("u3_affine_wrap_m1_assign", wrap_affine_m1_src,
                  R"({"i": -2147483648})", {1.0, 2.0});
  // Non-wrapped i = 0 on the same v[i : i - 3] stays empty and succeeds.
  check_u3_eval("u3_affine_nowrap_empty", wrap_affine_assign_src, R"({"i": 0})",
                {1.0, 2.0}, [](const Eval& e) {
                  expect_true("u3_affine_nowrap_empty lp",
                              std::fabs(e.lp - 3.0) <= 1e-12);
                });
  // Also test wraparound with a truly runtime (parameter-selected) i so
  // constant-folding cannot bypass the runtime hi >= lo guard.
  const std::string wrap_rt_src = R"(
    parameters { vector[2] theta; real flag; }
    model {
      int i = (flag > 0) ? -2147483647 : 0;
      vector[2] v = theta;
      v[i : i - 3] = rep_vector(0, 0);
      target += sum(v);
    }
  )";
  check_u3_throws("u3_affine_wrap_rt_throw", wrap_rt_src, "{}",
                  {1.0, 2.0, 1.0});
  check_u3_eval("u3_affine_wrap_rt_ok", wrap_rt_src, "{}", {1.0, 2.0, -1.0},
                [](const Eval& e) {
                  expect_true("u3_affine_wrap_rt_ok lp",
                              std::fabs(e.lp - 3.0) <= 1e-12);
                });
}

void test_u3_true_runtime_paths() {
  // Parameter-controlled runtime indices so lowering cannot constant-fold.
  const std::string rt_slice_red_src = R"(
    parameters { vector[5] v; matrix[3, 4] M; real flag; }
    model {
      int lo = (flag > 0) ? 2 : 3;
      int hi = (flag > 0) ? 4 : 3;
      int seg_i = (flag > 0) ? 2 : 4;
      int r = (flag > 0) ? 2 : 1;
      int c = (flag > 0) ? 3 : 2;
      int n_ht = (flag > 0) ? 2 : 0;
      int aff_i = (flag > 0) ? 2 : 10;
      vector[2] sv = segment(v, seg_i, 2);
      row_vector[2] sr = sub_row(M, r, c, 2);
      vector[5] vc = v;
      vc[aff_i : aff_i - 1] = rep_vector(0, 0);
      target += sum(sv) + sum(sr)
              + sum(vc[lo:hi]) + mean(vc[lo:hi]) + sd(vc[lo:hi])
              + variance(vc[lo:hi]) + min(vc[lo:hi]) + max(vc[lo:hi])
              + prod(vc[lo:hi]) + log_sum_exp(vc[lo:hi])
              + sum(head(vc, n_ht)) + prod(tail(vc, n_ht))
              + sum(vc[aff_i : aff_i - 1]);
    }
  )";
  // 5 (v) + 12 (M) + 1 (flag) = 18 params
  std::vector<double> p18;
  for (int k = 1; k <= 5; ++k) p18.push_back(0.5 * k);
  for (int k = 1; k <= 12; ++k) p18.push_back(0.2 * k);
  p18.push_back(1.0);  // flag > 0
  check_u3_eval("u3_true_rt_pos", rt_slice_red_src, "{}", p18,
                [](const Eval& e) {
                  expect_true("u3_true_rt_pos finite", std::isfinite(e.lp));
                });
  p18.back() = -1.0;  // flag < 0 (lo==hi==3, n_ht==0, aff_i==10)
  check_u3_eval("u3_true_rt_neg", rt_slice_red_src, "{}", p18,
                [](const Eval& e) {
                  expect_true("u3_true_rt_neg finite", std::isfinite(e.lp));
                });

  // Truly runtime parameter-controlled empty vs non-empty range on mean/sd/var
  // + min/max.
  const std::string rt_empty_src = R"(
    parameters { vector[4] v; real flag; }
    model {
      int lo = (flag > 0) ? 2 : 3;
      int hi = (flag > 0) ? 4 : 1;
      target += sum(v[lo:hi]) + prod(v[lo:hi])
              + (is_inf(min(v[lo:hi])) ? 1.0 : min(v[lo:hi]))
              + (is_inf(max(v[lo:hi])) ? 2.0 : max(v[lo:hi]))
              + (is_inf(log_sum_exp(v[lo:hi])) ? 4.0 : log_sum_exp(v[lo:hi]));
    }
  )";
  check_u3_eval("u3_true_rt_empty", rt_empty_src, "{}", {1, 2, 3, 4, -1.0},
                [](const Eval& e) {
                  // 0 + 1 + 1 + 2 + 4 = 8
                  expect_true("u3_true_rt_empty lp",
                              std::fabs(e.lp - 8.0) <= 1e-12);
                });
  check_u3_eval("u3_true_rt_nonempty", rt_empty_src, "{}", {1, 2, 3, 4, 1.0},
                [](const Eval& e) {
                  const double lse =
                      4.0 + std::log(std::exp(-2.0) + std::exp(-1.0) + 1.0);
                  const double want = 9.0 + 24.0 + 2.0 + 4.0 + lse;
                  expect_true("u3_true_rt_nonempty lp",
                              std::fabs(e.lp - want) <= 1e-11);
                });

  // Truly runtime !all_known linspaced_* and one_hot_* via RNG values in GQ
  // (guaranteed non-constant at compile time, data-typed in stanc3).
  const std::string rt_ctor_gq_src = R"(
    data { int mode; }
    parameters { real mu; }
    model { mu ~ normal(0, 1); }
    generated quantities {
      real r0 = uniform_rng(0.0, 1.0);
      real lo = (mode == 0) ? (-3.0 + 0.0 * r0) : (1.0 + 0.0 * r0);
      real hi = (mode == 0) ? (1.0 + 0.0 * r0) : (5.0 + 0.0 * r0);
      int b = bernoulli_rng(1.0);
      int ilo = (mode == 0) ? (10 * b) : (0 * b);
      int ihi = (mode == 0) ? (12 * b) : (8 * b);
      int k = (mode == 0) ? (3 * b) : (1 * b);
      vector[5] lv = linspaced_vector(5, lo, hi);
      row_vector[5] lrv = linspaced_row_vector(5, lo, hi);
      array[5] real la = linspaced_array(5, lo, hi);
      array[5] int li = linspaced_int_array(5, ilo, ihi);
      array[5] real li_prom = linspaced_int_array(5, ilo, ihi);
      vector[1] l1 = linspaced_vector(1, lo, hi);
      vector[0] l0 = linspaced_vector(0, lo, hi);
      vector[4] ohv = one_hot_vector(4, k);
      row_vector[4] ohrv = one_hot_row_vector(4, k);
      array[4] real oha = one_hot_array(4, k);
      array[4] int ohi = one_hot_int_array(4, k);
      real s_lv = sum(lv);
      real s_lrv = sum(lrv);
      real s_la = sum(la);
      int s_li = sum(li);
      real s_li_prom = sum(li_prom);
      real li_prom_2 = li_prom[2];
      real s_l1 = l1[1];
      real s_l0 = sum(l0);
      real s_oh = sum(ohv) + sum(ohrv) + sum(oha) + sum(ohi);
      real oh_at_k = ohv[k] + ohrv[k] + oha[k] + ohi[k];
    }
  )";
  for (int mode = 0; mode < 2; ++mode) {
    const CompiledModel cm =
        compile_source("u3_rt_ctor_gq_" + std::to_string(mode), rt_ctor_gq_src,
                       "{\"mode\": " + std::to_string(mode) + "}");
    expect_true("u3_rt_ctor_gq has write_array", cm.write_array.has_value());
    if (!cm.write_array) continue;
    Executor wex(cm.write_array->program);
    const std::vector<double> q{0.0};
    wex.set_values(0, q.data(), q.size());
    WaRng rng(12345);
    wex.run_forward_only(EvalState{&rng});
    auto get = [&](const std::string& nm) -> double {
      for (const auto& col : cm.write_array->columns)
        if (col.name == nm) return wex.value_ptr(col.slot)[0];
      expect_true("u3_rt_ctor_gq found " + nm, false);
      return 0.0;
    };
    const double want_s = mode == 0 ? -5.0 : 15.0;
    const double want_li = mode == 0 ? 54.0 : 20.0;
    const double want_l1 = mode == 0 ? 1.0 : 5.0;
    check_close("u3_rt_ctor s_lv", get("s_lv"), want_s, 1e-12);
    check_close("u3_rt_ctor s_lrv", get("s_lrv"), want_s, 1e-12);
    check_close("u3_rt_ctor s_la", get("s_la"), want_s, 1e-12);
    check_close("u3_rt_ctor s_li", get("s_li"), want_li, 1e-12);
    check_close("u3_rt_ctor s_li_prom", get("s_li_prom"), want_li, 1e-12);
    check_close("u3_rt_ctor li_prom_2", get("li_prom_2"),
                mode == 0 ? 10.0 : 2.0, 1e-12);
    check_close("u3_rt_ctor s_l1", get("s_l1"), want_l1, 1e-12);
    check_close("u3_rt_ctor s_l0", get("s_l0"), 0.0, 1e-12);
    check_close("u3_rt_ctor s_oh", get("s_oh"), 4.0, 1e-12);
    check_close("u3_rt_ctor oh_at_k", get("oh_at_k"), 4.0, 1e-12);
    ++g_cells_run;
  }

  // Runtime error paths for !all_known linspaced_* and one_hot_*.
  const std::string rt_ctor_err_src = R"(
    data { int err_kind; }
    parameters { real mu; }
    model { mu ~ normal(0, 1); }
    generated quantities {
      int b = bernoulli_rng(1.0);
      real r0 = uniform_rng(0.0, 1.0);
      real out = 0.0;
      if (err_kind == 0) {
        vector[4] x = one_hot_vector(4, 0 * b);
        out = sum(x);
      } else if (err_kind == 1) {
        vector[4] x = one_hot_vector(4, 5 * b);
        out = sum(x);
      } else if (err_kind == 2) {
        vector[4] x = linspaced_vector(4, 3.0 + 0.0 * r0, 1.0 + 0.0 * r0);
        out = sum(x);
      } else if (err_kind == 3) {
        array[4] int x = linspaced_int_array(4, 5 * b, 2 * b);
        out = sum(x);
      } else {
        vector[4] x = linspaced_vector(4, 1.0 + 0.0 * r0, (1.0 / 0.0) * (1.0 + 0.0 * r0));
        out = sum(x);
      }
    }
  )";
  for (int err_kind = 0; err_kind < 5; ++err_kind) {
    const CompiledModel cm = compile_source(
        "u3_rt_ctor_err_" + std::to_string(err_kind), rt_ctor_err_src,
        "{\"err_kind\": " + std::to_string(err_kind) + "}");
    expect_true("u3_rt_ctor_err has write_array", cm.write_array.has_value());
    if (!cm.write_array) continue;
    Executor wex(cm.write_array->program);
    const std::vector<double> q{0.0};
    wex.set_values(0, q.data(), q.size());
    WaRng rng(12345);
    bool threw = false;
    try {
      wex.run_forward_only(EvalState{&rng});
    } catch (const std::exception&) {
      threw = true;
    }
    expect_true("u3_rt_ctor_err_" + std::to_string(err_kind) + " threw", threw);
    ++g_cells_run;
  }
}

void test_u3b_composed_slice_reductions() {
  // All composed reductions over parameter-selected runtime 1D slices.
  const std::string src = R"(
    parameters { vector[5] a; vector[5] b; real c; real flag; }
    model {
      int lo = (flag > 0) ? 2 : 3;
      int hi = (flag > 0) ? 4 : 3;
      target += sum(exp(a[lo:hi]))
              + sum(a[lo:hi] .* b[lo:hi] + c)
              + prod(a[lo:hi] + 1.0)
              + log_sum_exp(a[lo:hi] - b[lo:hi])
              + mean(exp(a[lo:hi]))
              + sd(a[lo:hi] + b[lo:hi])
              + variance(a[lo:hi] .* 2.0)
              + min(exp(a[lo:hi]) - c)
              + max(a[lo:hi] .* b[lo:hi])
              + dot_product(a[lo:hi] + 1.0, b[lo:hi] - 0.5)
              + squared_distance(a[lo:hi] .* 2.0, b[lo:hi])
              + dot_self(a[lo:hi] + b[lo:hi]);
    }
  )";
  auto ref = [](const std::vector<double>& p, int lo, int hi) {
    const int n = hi - lo + 1;
    double c = p[10];
    double s_exp = 0, s_ab = 0, pr = 1,
           mn = std::numeric_limits<double>::infinity(),
           mx = -std::numeric_limits<double>::infinity();
    double dp = 0, sqd = 0, ds = 0;
    std::vector<double> diff, sumab, twoa;
    for (int i = lo - 1; i < hi; ++i) {
      double ai = p[i], bi = p[5 + i];
      double ea = std::exp(ai);
      s_exp += ea;
      s_ab += ai * bi + c;
      pr *= (ai + 1.0);
      diff.push_back(ai - bi);
      sumab.push_back(ai + bi);
      twoa.push_back(ai * 2.0);
      mn = std::min(mn, ea - c);
      mx = std::max(mx, ai * bi);
      dp += (ai + 1.0) * (bi - 0.5);
      double d2 = 2.0 * ai - bi;
      sqd += d2 * d2;
      double sab = ai + bi;
      ds += sab * sab;
    }
    double maxd = -std::numeric_limits<double>::infinity();
    for (double x : diff) maxd = std::max(maxd, x);
    double se = 0;
    for (double x : diff) se += std::exp(x - maxd);
    double lse = maxd + std::log(se);
    auto sample_var = [&](const std::vector<double>& xs) {
      if (xs.size() <= 1) return 0.0;
      double m = 0;
      for (double x : xs) m += x;
      m /= xs.size();
      double ss = 0;
      for (double x : xs) ss += (x - m) * (x - m);
      return ss / (xs.size() - 1);
    };
    double sd_v = std::sqrt(sample_var(sumab));
    double var_v = sample_var(twoa);
    return s_exp + s_ab + pr + lse + (s_exp / n) + sd_v + var_v + mn + mx + dp +
           sqd + ds;
  };
  // 5 (a) + 5 (b) + 1 (c) + 1 (flag) = 12 params
  std::vector<double> p_mid{0.2, 0.5,  0.9, 1.3, -0.4, 1.1,
                            0.4, -0.3, 0.8, 0.2, 0.35, 1.0};
  check_u3_eval("u3b_composed_mid", src, "{}", p_mid, [&](const Eval& e) {
    check_close("u3b_composed_mid lp", e.lp, ref(p_mid, 2, 4), 1e-11);
  });
  std::vector<double> p_one = p_mid;
  p_one.back() = -1.0;  // lo == hi == 3 (singleton: sd == 0, var == 0)
  check_u3_eval("u3b_composed_singleton", src, "{}", p_one, [&](const Eval& e) {
    check_close("u3b_composed_singleton lp", e.lp, ref(p_one, 3, 3), 1e-11);
  });

  // Empty-range identities for composed slices.
  const std::string empty_src = R"(
    parameters { vector[4] a; vector[4] b; real c; real flag; }
    model {
      int lo = (flag > 0) ? 2 : 3;
      int hi = (flag > 0) ? 3 : 1;
      real lse = log_sum_exp(a[lo:hi] - b[lo:hi]);
      real mn = min(exp(a[lo:hi]) - c);
      real mx = max(a[lo:hi] .* b[lo:hi]);
      target += sum(exp(a[lo:hi]))
              + prod(a[lo:hi] + 1.0)
              + dot_product(a[lo:hi] + 1.0, b[lo:hi])
              + squared_distance(a[lo:hi] .* 2.0, b[lo:hi])
              + dot_self(a[lo:hi] + b[lo:hi])
              + (is_inf(lse) && lse < 0 ? 1.0 : 0.0)
              + (is_inf(mn) && mn > 0 ? 2.0 : 0.0)
              + (is_inf(mx) && mx < 0 ? 4.0 : 0.0);
    }
  )";
  check_u3_eval("u3b_composed_empty", empty_src, "{}",
                {0.2, 0.4, 0.6, 0.8, 0.1, 0.3, 0.5, 0.7, 0.2, -1.0},
                [](const Eval& e) {
                  // 0 + 1 + 0 + 0 + 0 + 1 + 2 + 4 = 8.0
                  check_close("u3b_composed_empty lp", e.lp, 8.0, 1e-12);
                });

  // Empty mean / sd / variance on composed slices must throw.
  for (const char* fn : {"mean", "sd", "variance"}) {
    const std::string es = std::string(R"(
      parameters { vector[4] a; real flag; }
      model {
        int lo = (flag > 0) ? 2 : 3;
        int hi = (flag > 0) ? 3 : 1;
        target += )") + fn +
                           "(a[lo:hi] + 1.0); }";
    check_u3_throws(std::string("u3b_composed_empty_") + fn, es, "{}",
                    {1, 2, 3, 4, -1.0});
  }

  // Mismatched lengths and OOB bounds must throw.
  const std::string mismatch_src = R"(
    parameters { vector[4] a; vector[4] b; real flag; }
    model {
      int lo = (flag > 0) ? 1 : 2;
      int hi = (flag > 0) ? 2 : 4;
      target += sum(a[lo:hi] .* b[1:2]);
    }
  )";
  check_u3_throws("u3b_composed_mismatch", mismatch_src, "{}",
                  {1, 2, 3, 4, 1, 2, 3, 4, -1.0});
  check_u3_eval("u3b_composed_matched_whole", mismatch_src, "{}",
                {1, 2, 3, 4, 5, 6, 7, 8, 1.0}, [](const Eval& e) {
                  // 1*5 + 2*6 = 17
                  check_close("u3b_composed_matched_whole lp", e.lp, 17.0,
                              1e-12);
                });

  const std::string oob_src = R"(
    parameters { vector[4] a; real flag; }
    model {
      int lo = (flag > 0) ? 1 : 0;
      int hi = (flag > 0) ? 2 : 2;
      target += sum(exp(a[lo:hi]));
    }
  )";
  check_u3_throws("u3b_composed_oob", oob_src, "{}", {1, 2, 3, 4, -1.0});

  // Effectful arguments evaluated ONCE (never N times).
  const std::string eff_src = R"(
    functions {
      int lo_lp(real x) { target += x; return 2; }
      int hi_lp(real x) { target += 2.0 * x; return 4; }
      real c_lp(real x) { target += 3.0 * x; return 0.5; }
    }
    parameters { vector[5] a; real x; }
    model {
      target += sum(exp(a[lo_lp(x) : hi_lp(x)]) + c_lp(x));
    }
  )";
  std::vector<double> pe{0.1, 0.2, 0.3, 0.4, 0.5, 1.25};
  check_u3_eval(
      "u3b_composed_effect_once", eff_src, "{}", pe, [&](const Eval& e) {
        // Effects: x + 2x + 3x = 6x (once each, NOT 3 * 3x!)
        const double want = 6.0 * pe[5] + std::exp(pe[1]) + std::exp(pe[2]) +
                            std::exp(pe[3]) + 1.5;
        check_close("u3b_composed_effect_once lp", e.lp, want, 1e-11);
        check_close("u3b_composed_effect_once grad[5]", e.grad[5], 6.0, 1e-11);
      });
}

void test_u3b_runtime_slice_densities() {
  // normal_lpdf, poisson_log_lpmf, neg_binomial_2_log_lpmf on runtime slices.
  const std::string dens_src = R"(
    data { array[5] int yi; }
    parameters {
      vector[5] y;
      vector[5] mu;
      vector[5] eta;
      real<lower=0> log_sigma;
      real<lower=0> log_phi;
      real flag;
    }
    model {
      int lo = (flag > 0) ? 2 : 3;
      int hi = (flag > 0) ? 4 : 3;
      int lo2 = (flag > 0) ? 1 : 2;
      int hi2 = (flag > 0) ? 3 : 2;
      real sigma = exp(log_sigma);
      real phi = exp(log_phi);
      target += normal_lpdf(y[lo:hi] | mu[lo2:hi2] + 0.25, sigma);
      target += poisson_log_lpmf(yi[lo:hi] | eta[lo:hi]);
      target += neg_binomial_2_log_lpmf(yi[lo:hi] | eta[lo:hi], phi);
    }
  )";
  // Unrolled exact equivalent reference for [lo..hi] / [lo2..hi2]
  const std::string ref_src = R"(
    data { array[5] int yi; int lo; int hi; int lo2; }
    parameters {
      vector[5] y;
      vector[5] mu;
      vector[5] eta;
      real<lower=0> log_sigma;
      real<lower=0> log_phi;
      real flag;
    }
    model {
      real sigma = exp(log_sigma);
      real phi = exp(log_phi);
      for (k in 0:(hi - lo)) {
        target += normal_lpdf(y[lo + k] | mu[lo2 + k] + 0.25, sigma);
        target += poisson_log_lpmf(yi[lo + k] | eta[lo + k]);
        target += neg_binomial_2_log_lpmf(yi[lo + k] | eta[lo + k], phi);
      }
    }
  )";
  // 5(y)+5(mu)+5(eta)+1(log_sigma)+1(log_phi)+1(flag) = 18
  std::vector<double> p{0.1, 0.4,  -0.2, 0.8, 0.5, 0.0,  0.2, 0.5, -0.3,
                        0.1, -0.2, 0.3,  0.7, 0.1, -0.4, 0.2, 0.5, 1.0};
  const std::string djson = R"({"yi": [1, 2, 0, 3, 1]})";
  const CompiledModel ref_mid =
      compile_source("u3b_dens_ref_mid", ref_src,
                     R"({"yi": [1, 2, 0, 3, 1], "lo": 2, "hi": 4, "lo2": 1})");
  const Eval want_mid = eval_interp(*ref_mid.program.program, p);
  check_u3_eval("u3b_dens_mid", dens_src, djson, p, [&](const Eval& e) {
    check_close("u3b_dens_mid lp", e.lp, want_mid.lp, 1e-11);
    check_vec_close("u3b_dens_mid grad", e.grad, want_mid.grad, 1e-11);
  });

  // Singleton slice (flag < 0 => lo=hi=3, lo2=hi2=2).
  std::vector<double> p_one = p;
  p_one.back() = -1.0;
  const CompiledModel ref_one =
      compile_source("u3b_dens_ref_one", ref_src,
                     R"({"yi": [1, 2, 0, 3, 1], "lo": 3, "hi": 3, "lo2": 2})");
  const Eval want_one = eval_interp(*ref_one.program.program, p_one);
  check_u3_eval(
      "u3b_dens_singleton", dens_src, djson, p_one, [&](const Eval& e) {
        check_close("u3b_dens_singleton lp", e.lp, want_one.lp, 1e-11);
        check_vec_close("u3b_dens_singleton grad", e.grad, want_one.grad,
                        1e-11);
      });

  // Empty slice density => 0.0 lp and 0.0 gradient.
  const std::string empty_dens_src = R"(
    data { array[4] int yi; }
    parameters { vector[4] y; vector[4] mu; real sigma; real flag; }
    model {
      int lo = (flag > 0) ? 2 : 3;
      int hi = (flag > 0) ? 3 : 1;
      target += normal_lpdf(y[lo:hi] | mu[lo:hi], sigma)
              + poisson_log_lpmf(yi[lo:hi] | mu[lo:hi])
              + neg_binomial_2_log_lpmf(yi[lo:hi] | mu[lo:hi], sigma);
    }
  )";
  check_u3_eval("u3b_dens_empty", empty_dens_src, R"({"yi": [1, 2, 3, 4]})",
                {0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.4, 0.5, 1.0, -1.0},
                [](const Eval& e) {
                  check_close("u3b_dens_empty lp", e.lp, 0.0, 1e-12);
                });

  // Mismatched lengths in density call must throw.
  const std::string bad_dens_src = R"(
    parameters { vector[4] y; vector[4] mu; real flag; }
    model {
      int lo = (flag > 0) ? 1 : 2;
      int hi = (flag > 0) ? 2 : 4;
      target += normal_lpdf(y[lo:hi] | mu[1:2], 1.0);
    }
  )";
  check_u3_throws("u3b_dens_mismatch", bad_dens_src, "{}",
                  {0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4, -1.0});

  // Effectful density args evaluated ONCE (not N times).
  const std::string eff_dens_src = R"(
    functions {
      int lo_lp(real x) { target += x; return 2; }
      int hi_lp(real x) { target += 2.0 * x; return 4; }
      real sig_lp(real x) { target += 3.0 * x; return 1.5; }
    }
    parameters { vector[5] y; vector[5] mu; real x; }
    model {
      target += normal_lpdf(y[lo_lp(x) : hi_lp(x)] | mu[2:4], sig_lp(x));
    }
  )";
  std::vector<double> ped{0.1, 0.3, -0.2, 0.6, 0.2, 0.0,
                          0.1, 0.2, 0.3,  0.4, 1.5};
  check_u3_eval(
      "u3b_dens_effect_once", eff_dens_src, "{}", ped, [&](const Eval& e) {
        check_close("u3b_dens_effect_once grad[10]", e.grad[10], 6.0, 1e-11);
      });

  // R1 regression tests:
  // (1) Scalar compound sub-expressions must NOT be double-applied or misalign
  //     the leaf list (e.g. exp(c) applied once, b_s * c_s applied once).
  const std::string scalar_leaf_src = R"(
    parameters { vector[5] a; real c; real b_s; real flag; }
    model {
      int lo = (flag > 0) ? 2 : 3;
      int hi = (flag > 0) ? 4 : 3;
      target += sum(a[lo:hi] + exp(c)) + sum(a[lo:hi] + (b_s * c));
    }
  )";
  std::vector<double> psl{0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.5, 1.0};
  check_u3_eval("u3b_scalar_compound_leaf", scalar_leaf_src, "{}", psl,
                [&](const Eval& e) {
                  // n = 3 (indices 1,2,3 => a sum = 0.9)
                  const double want =
                      2.0 * 0.9 + 3.0 * std::exp(0.7) + 3.0 * (1.5 * 0.7);
                  check_close("u3b_scalar_compound_leaf lp", e.lp, want, 1e-12);
                });

  // (2) Non-additive *_cdf MUST NOT be summed as a log-density by
  //     runtime_slice_loop (must refuse/reject rather than return 1.5).
  const std::string cdf_src = R"(
    data { array[3] int y; }
    parameters { real dummy; }
    model {
      int lo = (dummy > 0) ? 1 : 2;
      target += discrete_range_cdf(y[lo:3] | 0, 3) + dummy;
    }
  )";
  bool cdf_rejected = false;
  try {
    const CompiledModel cm =
        compile_source("u3b_cdf_no_sum", cdf_src, R"({"y": [1, 1, 1]})");
    const Eval ev = eval_interp(*cm.program.program, {1.0});
    // If compiled via another path, it must return the true product 0.125.
    check_close("u3b_cdf_no_sum true product", ev.lp, 0.125 + 1.0, 1e-12);
    cdf_rejected = true;
  } catch (const std::exception&) {
    cdf_rejected = true;
  }
  expect_true("u3b_cdf_no_sum does not sum cdf", cdf_rejected);
  ++g_cells_run;

  // (3) log_sum_exp with infinite elements returns +/-inf (and NaN for NaN),
  //     never NaN from inf - inf.
  const std::string lse_inf_src = R"(
    data { int mode; }
    parameters { vector[4] a; real flag; }
    model {
      int lo = (flag > 0) ? 2 : 3;
      int hi = (flag > 0) ? 4 : 3;
      real off = (mode == 0) ? negative_infinity()
               : (mode == 1) ? positive_infinity()
                             : not_a_number();
      real v = log_sum_exp(a[lo:hi] + off);
      real ok = (mode == 0) ? ((is_inf(v) && v < 0) ? 1.0 : 0.0)
              : (mode == 1) ? ((is_inf(v) && v > 0) ? 2.0 : 0.0)
                            : (is_nan(v) ? 4.0 : 0.0);
      target += ok + 0.1 * sum(a);
    }
  )";
  for (int mode = 0; mode < 3; ++mode) {
    const double want_ok = mode == 0 ? 1.0 : (mode == 1 ? 2.0 : 4.0);
    check_u3_eval(
        "u3b_lse_nonfinite_" + std::to_string(mode), lse_inf_src,
        "{\"mode\": " + std::to_string(mode) + "}", {0.1, 0.2, 0.3, 0.4, 1.0},
        [&](const Eval& e) {
          check_close("u3b_lse_nonfinite lp", e.lp, want_ok + 0.1, 1e-12);
        },
        /*check_fd=*/false);
  }

  // (4) Empty-slice density MUST still validate scalar parameters (e.g. sigma
  //     = -1 in normal_lpdf, phi = -1 in neg_binomial_2_log_lpmf).
  const std::string empty_bad_normal_src = R"(
    parameters { vector[4] a; real flag; }
    model {
      int lo = (flag > 0) ? 1 : 2;
      target += normal_lpdf(a[lo:1] | 0.0, -1.0);
    }
  )";
  check_u3_throws("u3b_empty_normal_bad_sigma", empty_bad_normal_src, "{}",
                  {0.1, 0.2, 0.3, 0.4, -1.0});
  const std::string empty_bad_nb_src = R"(
    data { array[4] int yi; }
    parameters { vector[4] eta; real flag; }
    model {
      int lo = (flag > 0) ? 1 : 2;
      target += neg_binomial_2_log_lpmf(yi[lo:1] | eta[lo:1], -1.0);
    }
  )";
  check_u3_throws("u3b_empty_nb_bad_phi", empty_bad_nb_src,
                  R"({"yi": [1, 2, 3, 4]})", {0.1, 0.2, 0.3, 0.4, -1.0});

  // R2 regression tests:
  // (1) Singleton sd/variance MUST still evaluate its lane for domain checks
  //     (e.g. inv_Phi(2.0) throws even though singleton sd returns 0.0).
  const std::string singleton_domain_src = R"(
    parameters { vector[2] x; real flag; }
    model {
      int lo = (flag > 0) ? 1 : 2;
      target += sd(inv_Phi(x[lo:lo]));
    }
  )";
  check_u3_throws("u3b_singleton_sd_domain", singleton_domain_src, "{}",
                  {2.0, 2.0, 1.0});

  // (2) Shifted/centered two-pass variance/sd handles large common offsets
  //     without catastrophic cancellation ([1e16, 1e16+2, 1e16+4] -> var = 4).
  const std::string offset_var_src = R"(
    parameters { vector[3] x; real flag; }
    model {
      int lo = (flag > 0) ? 1 : 2;
      target += variance(x[lo:3] + 0.0) + sd(x[lo:3] + 0.0);
    }
  )";
  check_u3_eval(
      "u3b_variance_large_offset", offset_var_src, "{}",
      {1e16, 1e16 + 2.0, 1e16 + 4.0, 1.0},
      [](const Eval& e) {
        check_close("u3b_variance_large_offset lp", e.lp, 6.0, 1e-12);
      },
      /*check_fd=*/false);
}

void test_u3b_known_data_slice_stays_vectorized() {
  // Explicit y[1:N] with a compile-time known data variable N MUST stay on the
  // vectorized OP_NORMAL_LPDF kernel path (never rolled into a scalar For loop
  // by runtime_slice_loop).
  const std::string src = R"(
    data { int<lower=1> N; vector[N] y; }
    parameters { vector[N] mu; real<lower=0> sigma; }
    model { target += normal_lpdf(y[1:N] | mu[1:N], sigma); }
  )";
  const CompiledModel cm =
      compile_source("u3b_known_data_slice", src,
                     R"({"N": 5, "y": [0.1, 0.2, 0.3, 0.4, 0.5]})");
  bool has_vec_normal = false;
  for (const ir::KernelSite& s : cm.program.program->module->sites) {
    if (s.opcode == OP_NORMAL_LPDF) has_vec_normal = true;
  }
  expect_true("u3b_known_data_slice uses OP_NORMAL_LPDF", has_vec_normal);
  ++g_cells_run;
}

void test_rolled_loop_slice_fast_paths() {
  // (1) Fixed-width affine slice sum(s[t - 3 : t - 1]) inside a rolled loop
  //     must stay on the static select() + ReduceOp path (no runtime OP_SUM_VEC
  //     ranged kernel and no bounded copy loop).
  const std::string affine_src = R"(
    data { int<lower=4> n; }
    parameters { vector[n] s; real<lower=0> sigma; }
    model {
      for (t in 4:n) {
        s[t] ~ normal(-sum(s[t - 3 : t - 1]), sigma);
      }
    }
  )";
  const CompiledModel affine_cm =
      compile_source("affine_slice_rolled", affine_src, R"({"n": 10})");
  bool has_sum_kernel = false;
  for (const ir::KernelSite& s : affine_cm.program.program->module->sites) {
    if (s.opcode == OP_SUM_VEC) has_sum_kernel = true;
  }
  expect_true("affine_slice_rolled avoids OP_SUM_VEC", !has_sum_kernel);
  check_u3_eval("affine_slice_rolled eval", affine_src, R"({"n": 6})",
                {0.1, -0.2, 0.3, -0.1, 0.25, -0.35, 0.0}, [](const Eval& e) {
                  const std::vector<double> s = {0.1,  -0.2, 0.3,
                                                 -0.1, 0.25, -0.35};
                  double lp = 0.0;
                  for (int t = 3; t < 6; ++t) {
                    const double mu = -(s[t - 3] + s[t - 2] + s[t - 1]);
                    const double r = s[t] - mu;
                    lp += -0.5 * r * r;
                  }
                  check_close("affine_slice_rolled lp", e.lp, lp, 1e-12);
                });

  // (2) Variable-width sum(delta[1:E[i]]) inside an unrollable loop must not
  //     emit a bounded 1D slice copy loop before lowering retries unrolled.
  const std::string var_src = R"(
    data { int<lower=1> N; array[N] int<lower=1, upper=4> E; }
    parameters { vector[4] delta; }
    model {
      vector[N] phi;
      for (i in 1:N) phi[i] = sum(delta[1:E[i]]);
      target += normal_lpdf(phi | 0, 1);
    }
  )";
  const std::string var_data = R"({"N": 5, "E": [1, 2, 3, 4, 2]})";
  check_u3_eval("var_slice_unroll eval", var_src, var_data,
                {0.2, -0.3, 0.5, 0.1}, [](const Eval& e) {
                  const std::vector<double> d = {0.2, -0.3, 0.5, 0.1};
                  const int E[5] = {1, 2, 3, 4, 2};
                  double lp = 0.0;
                  for (int i = 0; i < 5; ++i) {
                    double acc = 0.0;
                    for (int k = 0; k < E[i]; ++k) acc += d[k];
                    lp += normal_lp(acc, 0.0, 1.0, nullptr, nullptr);
                  }
                  check_close("var_slice_unroll lp", e.lp, lp, 1e-12);
                });

  // (3) Potential int32 wraparound in a fixed-width affine slice (i + 1 wraps
  //     below i at INT32_MAX, yielding an empty slice -> 0.0) must NOT take
  //     the static select() shortcut that assumes 2 elements.
  const std::string wrap_src = R"(
    parameters { vector[2] v; real x; }
    model {
      int i = x > -100 ? 2147483647 : 1;
      target += sum(v[i : i + 1]);
    }
  )";
  check_u3_eval("affine_slice_wraparound_empty", wrap_src, "{}",
                {1.5, -2.5, 0.0}, [](const Eval& e) {
                  check_close("affine_slice_wraparound_empty lp", e.lp, 0.0,
                              1e-12);
                });
  check_u3_eval("affine_slice_wraparound_nonempty", wrap_src, "{}",
                {1.5, -2.5, -200.0}, [](const Eval& e) {
                  check_close("affine_slice_wraparound_nonempty lp", e.lp, -1.0,
                              1e-12);
                });

  // (4) log_sum_exp and prod over runtime slices inside rolled loops must stay
  //     on their ranged kernels (OP_LOG_SUM_EXP / OP_PROD_VEC) without forcing
  //     enclosing loops to unroll.
  const std::string lse_prod_src = R"(
    data { int<lower=2> N; array[N] int<lower=1, upper=4> K; }
    parameters { vector[4] v; }
    model {
      for (i in 1:N) {
        int k = K[i];
        target += log_sum_exp(v[1:k]) + prod(v[1:k]);
      }
    }
  )";
  const CompiledModel lp_cm = compile_source(
      "lse_prod_rolled", lse_prod_src, R"({"N": 6, "K": [1, 2, 3, 4, 2, 3]})");
  bool has_lse = false, has_prod = false;
  for (const ir::KernelSite& s : lp_cm.program.program->module->sites) {
    if (s.opcode == OP_LOG_SUM_EXP) has_lse = true;
    if (s.opcode == OP_PROD_VEC) has_prod = true;
  }
  expect_true("lse_prod_rolled uses OP_LOG_SUM_EXP", has_lse);
  expect_true("lse_prod_rolled uses OP_PROD_VEC", has_prod);
  check_u3_eval("lse_prod_rolled eval", lse_prod_src,
                R"({"N": 3, "K": [1, 2, 3]})", {0.2, -0.3, 0.5, 0.1},
                [](const Eval& e) {
                  const std::vector<double> v = {0.2, -0.3, 0.5, 0.1};
                  const int K[3] = {1, 2, 3};
                  double lp = 0.0;
                  for (int i = 0; i < 3; ++i) {
                    double m = v[0], p = 1.0;
                    for (int j = 0; j < K[i]; ++j) {
                      if (v[j] > m) m = v[j];
                      p *= v[j];
                    }
                    double se = 0.0;
                    for (int j = 0; j < K[i]; ++j) se += std::exp(v[j] - m);
                    lp += m + std::log(se) + p;
                  }
                  check_close("lse_prod_rolled lp", e.lp, lp, 1e-12);
                });

  // (5) Fixed-width affine slice log_sum_exp(x[i-1:i]) inside a rolled loop
  //     must stay on the static 2-element slice (O(1) scratch, never ranged
  //     OP_LOG_SUM_EXP with O(N) scratch per iteration).
  const std::string lse_affine_src = R"(
    data { int<lower=2> N; }
    parameters { vector[N] x; }
    model {
      for (i in 2:N) {
        target += log_sum_exp(x[i - 1 : i]);
      }
    }
  )";
  const CompiledModel lse_aff_cm =
      compile_source("lse_affine_rolled", lse_affine_src, R"({"N": 100})");
  for (const ir::KernelSite& s : lse_aff_cm.program.program->module->sites) {
    if (s.opcode == OP_LOG_SUM_EXP) {
      expect_true("lse_affine_rolled n_in == 1 (static slice)", s.n_in == 1);
      expect_true("lse_affine_rolled scratch_len <= 2", s.scratch_len <= 2);
    }
  }
  check_u3_eval("lse_affine_rolled eval", lse_affine_src, R"({"N": 4})",
                {0.2, -0.3, 0.5, 0.1}, [](const Eval& e) {
                  const std::vector<double> x = {0.2, -0.3, 0.5, 0.1};
                  double lp = 0.0;
                  for (int i = 1; i < 4; ++i) {
                    const double m = std::max(x[i - 1], x[i]);
                    lp += m +
                          std::log(std::exp(x[i - 1] - m) + std::exp(x[i] - m));
                  }
                  check_close("lse_affine_rolled lp", e.lp, lp, 1e-12);
                });
  ++g_cells_run;
}

}  // namespace

int main() {
  test_integer_cf_matrix();
  test_non_int_cf_matrix();
  test_u3_segment_and_sub_row();
  test_u3_ranged_reductions();
  test_u3_linspaced_and_one_hot_runtime();
  test_u3_int_prod_and_empty_slices();
  test_u3_true_runtime_paths();
  test_u3b_composed_slice_reductions();
  test_u3b_runtime_slice_densities();
  test_u3b_known_data_slice_stays_vectorized();
  test_rolled_loop_slice_fast_paths();
  std::printf("test_cf_matrix: %d cells\n", g_cells_run);
  return finish("test_cf_matrix");
}
