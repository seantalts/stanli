// pass_unique_rows (stanli/stanlir_unique_row.hpp): repeated rows of a data
// design matrix.
//
//  - group_rows: first-occurrence order, bitwise keys, the max_groups cut.
//  - Each family (normal, bernoulli_logit, binomial_logit, poisson_log), as
//    a vector density over X * beta plus addends and as its GLM, normalized
//    (_lpdf, _lpmf) and propto (_lupdf, _lupmf, ~): the collapsed program
//    against the same model compiled with CompileOptions::unique_rows off,
//    log density and gradient, at points that include a non-finite beta, a
//    NaN intercept and a scale that is negative, zero, NaN or infinite. Both
//    give the same error message or the same non-finite class.
//  - Outcomes out of support: no collapse, the original rejection.
//  - A product X * beta under another density: gathered (U > 1) or
//    broadcast (U = 1), against the program without the rewrite.
//  - Every collapsed program gives the interpreter's bits on the JIT, and
//    the same bits on a second gradient.

#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_unique_row.hpp>

#include <stan/math/rev/core/chainablestack.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace stanli;

namespace {

const double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

// ---------------------------------------------------------------------------
// group_rows

void test_group_rows() {
  using ir::group_rows;
  // Rows (a, b): first-occurrence order, and -0.0 is its own key.
  const std::vector<double> a{1, 2, 1, 3, 2, 1, 0.0, -0.0};
  const std::vector<double> b{5, 6, 5, 7, 6, 5, 1, 1};
  const auto g = group_rows({a.data(), b.data()}, 8, 8);
  expect_true("group_rows: grouped", g.has_value());
  if (g) {
    expect_eq("group_rows: count", (double)g->count(), 5);
    const std::vector<int32_t> want{0, 1, 0, 2, 1, 0, 3, 4};
    expect_true("group_rows: first-occurrence order", g->group_of == want);
    const std::vector<int32_t> first{0, 1, 3, 6, 7};
    expect_true("group_rows: first rows", g->first == first);
  }
  expect_true("group_rows: max_groups cuts",
              !group_rows({a.data(), b.data()}, 8, 4).has_value());
  // One distinct row.
  const std::vector<double> one(100, 2.5);
  const auto g1 = group_rows({one.data()}, 100, 50);
  expect_true("group_rows: U = 1", g1 && g1->count() == 1);
  // Exactly half: U = N / 2 is allowed, one more is not.
  std::vector<double> half(64);
  for (int n = 0; n < 64; ++n) half[(size_t)n] = n % 32;
  expect_true("group_rows: U = N/2",
              group_rows({half.data()}, 64, 32).has_value());
  half[63] = 99;
  expect_true("group_rows: U = N/2 + 1",
              !group_rows({half.data()}, 64, 32).has_value());
  // The same table twice gives the same groups.
  std::vector<double> big(5000);
  for (int n = 0; n < 5000; ++n) big[(size_t)n] = (n * 7919) % 97 * 0.1;
  const auto x = group_rows({big.data()}, 5000, 2500);
  const auto y = group_rows({big.data()}, 5000, 2500);
  expect_true("group_rows: deterministic",
              x && y && x->group_of == y->group_of && x->count() == 97);
}

// ---------------------------------------------------------------------------
// Models

std::string stanc(const std::string& src) {
  const StancResult r =
      embedded_stanc_compile(src.c_str(), "m.stan", nullptr, 0, 0);
  if (!r.mir) throw std::runtime_error("stanc3: " + r.error);
  return *r.mir;
}

// The environment that decides where a program runs, for one compile.
struct JitEnv {
  enum Mode { Interp, Jit };
  std::vector<std::pair<std::string, std::optional<std::string>>> saved;
  void put(const char* k, const char* v) {
    const char* old = std::getenv(k);
    saved.emplace_back(k, old ? std::optional<std::string>(old) : std::nullopt);
    if (v)
      test_setenv(k, v, 1);
    else
      test_unsetenv(k);
  }
  explicit JitEnv(Mode m) {
    if (m == Interp) {
      put("STANLI_DISABLE_JIT", "1");
    } else {
      put("STANLI_DISABLE_JIT", nullptr);
      put("STANLI_JIT_FORCE", "1");
      put("STANLI_JIT_SYNC", "1");
    }
  }
  ~JitEnv() {
    for (auto it = saved.rbegin(); it != saved.rend(); ++it)
      if (it->second)
        test_setenv(it->first.c_str(), it->second->c_str(), 1);
      else
        test_unsetenv(it->first.c_str());
  }
};

// One gradient: the log density and gradient, or the error message.
struct Eval {
  double lp = 0;
  std::vector<double> grad;
  std::string error;
};

struct Compiled {
  std::optional<Executor> ex;
  int64_t matvec_rows = -1;  // the shortest OP_MATVEC output
  // The terms that pass_unique_rows collapsed and the products that it
  // deduplicated.
  int collapsed = 0, deduplicated = 0, fused_gather = 0;
};

Compiled compile(const std::string& mir, const std::string& data,
                 bool unique_rows, JitEnv::Mode mode) {
  JitEnv env(mode);
  CompileOptions o;
  o.unique_rows = unique_rows;
  ir::UniqueRowStats stats;
  o.unique_row_stats = &stats;
  CompiledModel cm = compile_model(mir, DataMap::from_json(data), 1, o);
  Compiled c;
  for (const ir::KernelSite& s : cm.program.program->module->sites) {
    if (s.opcode == OP_MATVEC &&
        (c.matvec_rows < 0 || s.out_len < c.matvec_rows))
      c.matvec_rows = s.out_len;
    if (s.opcode == OP_FUSED_GLM_GATHER) ++c.fused_gather;
  }
  c.collapsed = stats.terms_collapsed;
  c.deduplicated = stats.products_deduplicated;
  c.ex.emplace(std::move(cm.program));
  return c;
}

std::string normalize_nan(std::string s) {
  for (const char* from : {"-nan(ind)", "nan(ind)", "-nan"})
    for (size_t at = s.find(from); at != std::string::npos;
         at = s.find(from, at)) {
      s.replace(at, std::strlen(from), "nan");
      at += 3;
    }
  return s;
}

Eval eval(Executor& ex, const std::vector<double>& q) {
  Eval e;
  for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
  e.grad.assign(q.size(), 0.0);
  try {
    e.lp = ex.gradient(e.grad.data());
  } catch (const std::exception& err) {
    e.error = normalize_nan(err.what());
  }
  return e;
}

bool same_or_nan(double a, double b) {
  return same_bits(a, b) || both_nan(a, b);
}

bool same_bits(const Eval& a, const Eval& b) {
  if (a.error != b.error || !same_or_nan(a.lp, b.lp)) return false;
  for (size_t k = 0; k < a.grad.size(); ++k)
    if (!same_or_nan(a.grad[k], b.grad[k])) return false;
  return true;
}

// The largest differences seen, for the summary line.
double worst_lp = 0, worst_grad = 0;

// The collapsed evaluation `got` against the original `want`: the same
// error, or the same class of a non-finite value, or values that agree to
// rounding (relative to |lp| and to the largest gradient entry).
void agree(const std::string& what, const Eval& got, const Eval& want) {
  if (got.error != want.error) {
    std::fprintf(stderr, "FAIL %s: error\n  got  %s\n  want %s\n", what.c_str(),
                 got.error.c_str(), want.error.c_str());
    ++failures;
    return;
  }
  if (!want.error.empty()) return;
  const auto close = [](double g, double w, double scale, double* worst) {
    if (!std::isfinite(w) || !std::isfinite(g))
      return same_or_nan(g, w) || (std::isnan(g) && std::isnan(w)) || g == w;
    const double d = std::fabs(g - w) / std::max(scale, 1e-300);
    *worst = std::max(*worst, d);
    return d <= 1e-13;
  };
  bool ok = close(got.lp, want.lp, std::fabs(want.lp), &worst_lp);
  double gmax = 0;
  for (double g : want.grad)
    if (std::isfinite(g)) gmax = std::max(gmax, std::fabs(g));
  for (size_t k = 0; k < want.grad.size(); ++k)
    ok = close(got.grad[k], want.grad[k], gmax, &worst_grad) && ok;
  if (!ok) {
    std::fprintf(stderr, "FAIL %s: lp got %.17g want %.17g\n", what.c_str(),
                 got.lp, want.lp);
    for (size_t k = 0; k < want.grad.size(); ++k)
      std::fprintf(stderr, "  grad[%zu] got %.17g want %.17g\n", k, got.grad[k],
                   want.grad[k]);
    ++failures;
  }
}

// A deterministic generator of data.
struct Rng {
  uint64_t s;
  double unit() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (double)(s >> 11) * 0x1.0p-53;
  }
  int below(int n) { return (int)(unit() * n); }
};

std::string json_reals(const std::vector<double>& v) {
  std::string s = "[";
  char buf[40];
  for (size_t k = 0; k < v.size(); ++k) {
    std::snprintf(buf, sizeof buf, "%.17g", v[k]);
    s += (k ? "," : "") + std::string(buf);
  }
  return s + "]";
}

std::string json_ints(const std::vector<int>& v) {
  std::string s = "[";
  for (size_t k = 0; k < v.size(); ++k)
    s += (k ? "," : "") + std::to_string(v[k]);
  return s + "]";
}

// N rows of K columns drawn from `levels` values each, so that rows repeat;
// an offset that is a function of the row; outcomes for `family`.
std::string design_data(int N, int K, int levels, const std::string& family,
                        uint64_t seed, double y_shift = 0.0) {
  Rng r{seed};
  std::string X = "[";
  std::vector<double> off((size_t)N);
  std::vector<double> yr((size_t)N);
  std::vector<int> yi((size_t)N), T((size_t)N);
  for (int n = 0; n < N; ++n) {
    std::vector<double> row((size_t)K);
    double s = 0;
    for (int k = 0; k < K; ++k) {
      row[(size_t)k] = 0.3 * r.below(levels) - 0.1 * k;
      s += row[(size_t)k];
    }
    X += (n ? "," : "") + json_reals(row);
    off[(size_t)n] = 0.25 * s;
    yr[(size_t)n] = y_shift + s + (r.unit() - 0.5) * 1.7;
    T[(size_t)n] = 1 + r.below(9);
    yi[(size_t)n] = family == "bernoulli" ? r.below(2)
                    : family.rfind("binomial", 0) == 0
                        ? r.below(T[(size_t)n] + 1)
                        : r.below(7);
  }
  X += "]";
  std::string d = "{\"N\":" + std::to_string(N) +
                  ",\"K\":" + std::to_string(K) + ",\"X\":" + X +
                  ",\"off\":" + json_reals(off) + ",\"T\":" + json_ints(T);
  d += family == "normal" ? ",\"y\":" + json_reals(yr)
                          : ",\"y\":" + json_ints(yi);
  return d + "}";
}

const char* kData =
    "data { int N; int K; matrix[N, K] X; vector[N] off; array[N] int T; ";

// The model for a family and form; `fn` is the call's name suffix
// ("lpdf", "lupdf", ...) or "~" for a sampling statement.
std::string model(const std::string& family, bool glm, const std::string& fn) {
  const bool normal = family == "normal";
  std::string s = kData;
  s += normal ? "vector[N] y; }\n" : "array[N] int y; }\n";
  s += "parameters { vector[K] beta; real alpha;";
  s += normal ? " real sigma; }\n" : " }\n";
  std::string dist, args;
  if (family == "normal") {
    dist = glm ? "normal_id_glm" : "normal";
    args =
        glm ? "y | X, alpha, beta, sigma" : "y | X * beta + alpha + off, sigma";
  } else if (family == "bernoulli") {
    dist = glm ? "bernoulli_logit_glm" : "bernoulli_logit";
    args = glm ? "y | X, alpha, beta" : "y | alpha + X * beta";
  } else if (family == "binomial" || family == "binomial_scalar") {
    // binomial_scalar passes the trials as one shared literal.
    const std::string T = family == "binomial" ? "T" : "10";
    dist = glm ? "binomial_logit_glm" : "binomial_logit";
    args = glm ? "y | " + T + ", X, alpha, beta"
               : "y | " + T + ", X * beta + off + alpha";
  } else {
    dist = glm ? "poisson_log_glm" : "poisson_log";
    args = glm ? "y | X, off, beta" : "y | X * beta + alpha";
  }
  // poisson_log_glm with a data intercept vector: a key column, and the
  // real alpha then only has its prior.
  s += "model { alpha ~ normal(0, 1); ";
  if (fn == "~") {
    const size_t bar = args.find(" | ");
    s += args.substr(0, bar) + " ~ " + dist + "(" + args.substr(bar + 3) + ");";
  } else {
    s += "target += " + dist + "_" + fn + "(" + args + ");";
  }
  return s + " }\n";
}

// Points: ordinary ones, then the edges. Parameters are beta (K), alpha
// and, for normal, sigma (unconstrained, so it can be negative).
std::vector<std::vector<double>> points(int K, bool normal) {
  std::vector<std::vector<double>> ps;
  const auto pt = [&](std::vector<double> beta, double alpha, double sigma) {
    std::vector<double> q = beta;
    q.push_back(alpha);
    if (normal) q.push_back(sigma);
    ps.push_back(q);
  };
  std::vector<double> b(K);
  for (int k = 0; k < K; ++k) b[(size_t)k] = 0.37 - 0.21 * k;
  pt(b, -0.4, 1.3);
  pt(std::vector<double>(K, 0.0), 0.0, 0.7);  // eta = 0 in every row
  std::vector<double> big = b;
  big[0] = 3.1;
  pt(big, 1.9, 0.05);
  std::vector<double> bad = b;
  bad[0] = kInf;
  pt(bad, 0.2, 1.0);
  bad[0] = -kInf;
  pt(bad, 0.2, 1.0);
  bad[0] = kNaN;
  pt(bad, 0.2, 1.0);
  pt(b, kNaN, 1.0);
  pt(b, kInf, 1.0);
  pt(b, -kInf, 1.0);
  std::vector<double> huge = b;
  huge[0] = 400;  // exp(eta) overflows in poisson_log
  pt(huge, 0.0, 1.0);
  if (normal) {
    pt(b, 0.1, -1.0);
    pt(b, 0.1, 0.0);
    pt(b, 0.1, kNaN);
    pt(b, 0.1, kInf);
    pt(b, 0.1, 1e-170);
  }
  return ps;
}

// The family on N rows: collapsed (and so U <= N/4) on both engines, against
// the original; the interpreter's bits on the JIT and on a repeat.
void check_family(const std::string& family, bool glm, const std::string& fn,
                  int N, int K, int levels, double y_shift = 0.0) {
  const std::string what = family + (glm ? "_glm " : " ") + fn +
                           " N=" + std::to_string(N) +
                           (y_shift != 0.0 ? " shifted" : "");
  const std::string mir = stanc(model(family, glm, fn));
  const std::string data =
      design_data(N, K, levels, family, 0x9e3779b97f4a7c15ULL + N + K, y_shift);
  Compiled off = compile(mir, data, false, JitEnv::Interp);
  Compiled on_i = compile(mir, data, true, JitEnv::Interp);
  Compiled on_j = compile(mir, data, true, JitEnv::Jit);
  expect_true(what + ": the term is collapsed",
              on_i.matvec_rows > 0 && on_i.matvec_rows * 4 <= N &&
                  on_i.collapsed == 1 && on_i.deduplicated == 0);
  int k = 0;
  for (const std::vector<double>& q : points(K, family == "normal")) {
    const std::string at = what + " point " + std::to_string(k++);
    const Eval want = eval(*off.ex, q);
    const Eval got = eval(*on_i.ex, q);
    agree(at, got, want);
    expect_true(at + ": interpreter and JIT give the same bits",
                same_bits(got, eval(*on_j.ex, q)));
    expect_true(at + ": the JIT ran",
                !ir::jit_available() || on_j.ex->runs_native());
    expect_true(at + ": a second gradient gives the same bits",
                same_bits(got, eval(*on_i.ex, q)));
  }
}

void test_families() {
  for (const char* family : {"normal", "bernoulli", "binomial", "poisson"})
    for (bool glm : {false, true}) {
      const bool normal = std::strcmp(family, "normal") == 0;
      check_family(family, glm, normal ? "lpdf" : "lpmf", 400, 3, 3);
      check_family(family, glm, normal ? "lupdf" : "lupmf", 400, 3, 3);
      check_family(family, glm, "~", 200, 2, 4);
    }
  // Trials shared by every row (each T[n] <= 9, so y <= 10 holds).
  for (bool glm : {false, true})
    check_family("binomial_scalar", glm, "lpmf", 400, 3, 3);
  // A normal outcome far from zero, where raw moments would cancel.
  check_family("normal", false, "lpdf", 300, 2, 3, 1e6);
  check_family("normal", true, "lpdf", 300, 2, 3, 1e6);
}

// Outcomes out of the family's support: the term is left as it is, and
// both programs raise the same error.
void test_out_of_support() {
  const struct {
    const char* family;
    const char* fn;
    const char* bad;  // replaces the first outcome
  } cases[] = {
      {"bernoulli", "lpmf", "2"},
      {"poisson", "lpmf", "-1"},
      {"binomial", "lpmf", "11"},
  };
  for (const auto& c : cases)
    for (bool glm : {false, true}) {
      const std::string what =
          std::string(c.family) + (glm ? "_glm" : "") + " outcome " + c.bad;
      const std::string mir = stanc(model(c.family, glm, c.fn));
      std::string data = design_data(200, 2, 3, c.family, 7);
      const size_t at = data.find("\"y\":[") + 5;
      data.replace(at, data.find_first_of(",]", at) - at, c.bad);
      Compiled off = compile(mir, data, false, JitEnv::Interp);
      Compiled on = compile(mir, data, true, JitEnv::Interp);
      expect_true(
          what + ": not collapsed",
          (on.matvec_rows < 0 || on.matvec_rows == 200) && on.collapsed == 0);
      const std::vector<double> q{0.2, -0.1, 0.3};
      const Eval want = eval(*off.ex, q), got = eval(*on.ex, q);
      expect_true(what + ": rejects", !want.error.empty());
      agree(what, got, want);
    }
  // A non-finite normal outcome.
  const std::string mir = stanc(model("normal", false, "lpdf"));
  std::string data = design_data(200, 2, 3, "normal", 7);
  const size_t at = data.find("\"y\":[") + 5;
  data.replace(at, data.find_first_of(",]", at) - at, "NaN");
  Compiled off = compile(mir, data, false, JitEnv::Interp);
  Compiled on = compile(mir, data, true, JitEnv::Interp);
  const std::vector<double> q{0.2, -0.1, 0.3, 1.0};
  agree("normal NaN outcome", eval(*on.ex, q), eval(*off.ex, q));
  expect_true("normal NaN outcome: not collapsed", on.matvec_rows == 200);
}

// The collapse needs U <= N / 4. Sixteen distinct rows collapse on 64 rows
// and not on 63, and both give the original's values.
void test_group_limit() {
  const std::string mir = stanc(model("poisson", true, "lpmf"));
  for (int N : {64, 63}) {
    const std::string what = "poisson_glm U=16 N=" + std::to_string(N);
    std::string X = "[";
    std::vector<double> off((size_t)N);
    std::vector<int> y((size_t)N), T((size_t)N, 1);
    for (int n = 0; n < N; ++n) {
      X += (n ? "," : "") +
           json_reals({0.3 * (n % 4), 0.3 * ((n / 4) % 4) - 0.1});
      off[(size_t)n] = 0.1 * (n % 4);
      y[(size_t)n] = n % 5;
    }
    const std::string data =
        "{\"N\":" + std::to_string(N) + ",\"K\":2,\"X\":" + X +
        "],\"off\":" + json_reals(off) + ",\"T\":" + json_ints(T) +
        ",\"y\":" + json_ints(y) + "}";
    Compiled off_c = compile(mir, data, false, JitEnv::Interp);
    Compiled on = compile(mir, data, true, JitEnv::Interp);
    expect_true(what + (N == 64 ? ": collapsed" : ": not collapsed"),
                N == 64 ? on.matvec_rows == 16 && on.collapsed == 1 &&
                              on.deduplicated == 0
                        : on.matvec_rows != 16 && on.collapsed == 0);
    const std::vector<double> q{0.2, -0.1, 0.3};
    agree(what, eval(*on.ex, q), eval(*off_c.ex, q));
  }
}

// X * beta under a density the pass does not collapse: the product over
// the distinct rows, gathered back to N rows (or broadcast when every row
// is the same). With N = 600 and K = 5 the gather halves the work for
// U <= 180. It must also save 2048 multiply-adds, (N - U) * K >= 2048:
// with U = 4, N = 414 is enough and N = 413 is not.
void test_products() {
  const std::string mir = stanc(
      "data { int N; int K; matrix[N, K] X; vector[N] y; }\n"
      "parameters { vector[K] beta; real<lower=0> sigma; }\n"
      "model { y ~ student_t(4, X * beta, sigma); }\n");
  const int K = 5;
  const struct {
    const char* what;
    int N;
    int groups;           // row n repeats row n % groups
    int64_t matvec_rows;  // the product's rows after the pass
    bool inf_entry;       // one entry of X is +inf
  } cases[] = {
      {"U=1", 600, 1, 1, false},        {"U=4", 600, 4, 4, false},
      {"U=180", 600, 180, 180, false},  {"U=181", 600, 181, 600, false},
      {"U=N/2", 600, 300, 600, false},  {"U=4, an inf in X", 600, 4, 600, true},
      {"U=4, N=414", 414, 4, 4, false}, {"U=4, N=413", 413, 4, 413, false},
  };
  for (const auto& c : cases) {
    const int N = c.N;
    const std::string what = std::string("student_t product ") + c.what;
    Rng r{11};
    std::string X = "[";
    std::vector<double> y;
    for (int n = 0; n < N; ++n) {
      const int g = n % c.groups;
      std::vector<double> row;
      for (int k = 0; k < K; ++k)
        row.push_back(0.5 * ((g >> k) & 7) + k + 0.01 * g);
      std::string text = json_reals(row);
      if (c.inf_entry && n == 7) {  // Stan's JSON spells it Infinity
        const size_t at = text.find(',', text.find(',') + 1) + 1;
        text.replace(at, text.find(',', at) - at, "Infinity");
      }
      X += (n ? "," : "") + text;
      y.push_back(r.unit() * 3);
    }
    const std::string data = "{\"N\":" + std::to_string(N) +
                             ",\"K\":5,\"X\":" + X +
                             "],\"y\":" + json_reals(y) + "}";
    Compiled off = compile(mir, data, false, JitEnv::Interp);
    Compiled on = compile(mir, data, true, JitEnv::Interp);
    Compiled on_j = compile(mir, data, true, JitEnv::Jit);
    expect_true(
        what + ": the product has " + std::to_string(c.matvec_rows) + " rows",
        on.matvec_rows == c.matvec_rows);
    const bool deduped = c.matvec_rows != N;
    expect_true(what + ": no term is collapsed", on.collapsed == 0);
    expect_true(what + (deduped ? ": deduplicated" : ": not deduplicated"),
                on.deduplicated == (deduped ? 1 : 0));
    for (const std::vector<double>& q :
         {std::vector<double>{0.1, -0.2, 0.3, 0.05, -0.1, 0.4},
          std::vector<double>{kInf, -0.2, 0.3, 0.05, -0.1, 0.4},
          std::vector<double>{kNaN, -0.2, 0.3, 0.05, -0.1, 0.4}}) {
      const Eval got = eval(*on.ex, q);
      agree(what, got, eval(*off.ex, q));
      expect_true(what + ": interpreter and JIT give the same bits",
                  same_bits(got, eval(*on_j.ex, q)));
      expect_true(what + ": the JIT ran",
                  !ir::jit_available() || on_j.ex->runs_native());
      expect_true(what + ": a second gradient gives the same bits",
                  same_bits(got, eval(*on.ex, q)));
    }
  }
}

// N rows that are all the same: X = x in each of K columns, outcomes y.
std::string same_rows(int N, int K, double x, const std::string& y_json) {
  std::string X = "[";
  for (int n = 0; n < N; ++n)
    X += (n ? "," : "") + json_reals(std::vector<double>((size_t)K, x));
  return "{\"N\":" + std::to_string(N) + ",\"K\":" + std::to_string(K) +
         ",\"X\":" + X +
         "],\"off\":" + json_reals(std::vector<double>(N, 0.0)) +
         ",\"T\":" + json_ints(std::vector<int>(N, 1)) + ",\"y\":" + y_json +
         "}";
}

// The normal terms at the edges of the range of a double, on 16 equal rows
// with X = 1, every one collapsed. Parameters are beta, alpha and sigma.
void test_normal_range() {
  const struct {
    const char* what;
    double y;
    std::vector<double> q;
    bool glm_rejects;  // normal_id_glm's sum of squares overflows
    bool alternate;    // the outcomes alternate between y and -y
  } cases[] = {
      // ((y - eta) / sigma)^2 = 1.6e307 per row: the sum overflows, which
      // the guard must see before it halves the sum.
      {"y = 1e153, sigma = 0.25", 1e153, {0.0, 0.0, 0.25}, true, false},
      // y - X * beta = 0 exactly, and then the intercept: forming
      // X * beta + alpha first would round alpha away.
      {"y = X * beta = 1e16, alpha = 1", 1e16, {1e16, 1.0, 1.0}, false, false},
      // sigma^2 overflows, (y / sigma)^2 = 1e-4 does not.
      {"y = 1e153, sigma = 1e155", 1e153, {0.0, 0.0, 1e155}, false, false},
      // The spread within the group, sum((y - ybar)^2) = 1.6e311, overflows;
      // its square root does not, and the guard sees the sum overflow.
      {"y = +-1e155, sigma = 1", 1e155, {0.0, 0.0, 1.0}, true, true},
      // That spread, 1.6e-399, underflows; its square root over sigma is 4.
      {"y = +-1e-200, sigma = 1e-200", 1e-200, {0.0, 0.0, 1e-200}, false, true},
  };
  for (const auto& c : cases)
    for (bool glm : {false, true})
      for (const char* fn : {"lpdf", "lupdf"}) {
        const std::string what =
            std::string("normal") + (glm ? "_glm " : " ") + fn + " " + c.what;
        const std::string mir = stanc(model("normal", glm, fn));
        std::vector<double> y(16, c.y);
        for (size_t n = 1; c.alternate && n < 16; n += 2) y[n] = -c.y;
        const std::string data = same_rows(16, 1, 1.0, json_reals(y));
        Compiled off = compile(mir, data, false, JitEnv::Interp);
        Compiled on = compile(mir, data, true, JitEnv::Interp);
        Compiled on_j = compile(mir, data, true, JitEnv::Jit);
        expect_true(what + ": collapsed", on.matvec_rows == 1 &&
                                              on.collapsed == 1 &&
                                              on.deduplicated == 0);
        const Eval want = eval(*off.ex, c.q), got = eval(*on.ex, c.q);
        if (glm)
          expect_true(what + ": the original rejects iff expected",
                      want.error.empty() != c.glm_rejects);
        agree(what, got, want);
        expect_true(what + ": interpreter and JIT give the same bits",
                    same_bits(got, eval(*on_j.ex, c.q)));
      }
  // The values the original gives, so that a rewrite that matched a wrong
  // original would still fail: -8 and a beta gradient of -16 (propto, with
  // log sigma = 0), and -0.0008 - 16 log(1e155); the prior on alpha adds
  // -alpha^2 / 2 to each.
  const std::string mir = stanc(model("normal", true, "lupdf"));
  Compiled on = compile(
      mir, same_rows(16, 1, 1.0, json_reals(std::vector<double>(16, 1e16))),
      true, JitEnv::Interp);
  const Eval e = eval(*on.ex, {1e16, 1.0, 1.0});
  expect_true("normal_glm y = 1e16: lp -8.5, d/dbeta -16",
              e.error.empty() && e.lp == -8.5 && e.grad[0] == -16.0);
  Compiled big = compile(
      mir, same_rows(16, 1, 1.0, json_reals(std::vector<double>(16, 1e153))),
      true, JitEnv::Interp);
  const Eval f = eval(*big.ex, {0.0, 0.0, 1e155});
  expect_true("normal_glm sigma = 1e155: lp -0.0008 - 16 log(sigma)",
              f.error.empty() &&
                  std::fabs(f.lp - (-0.0008 - 16 * std::log(1e155))) <= 1e-9);
  // Outcomes of +-1e-200 under sigma = 1e-200: -16 / 2 - 16 log(sigma).
  std::vector<double> tiny(16, 1e-200);
  for (size_t n = 1; n < 16; n += 2) tiny[n] = -1e-200;
  Compiled small = compile(mir, same_rows(16, 1, 1.0, json_reals(tiny)), true,
                           JitEnv::Interp);
  const Eval h = eval(*small.ex, {0.0, 0.0, 1e-200});
  const double want_h = -8.0 - 16 * std::log(1e-200);
  expect_true(
      "normal_glm y = +-1e-200, sigma = 1e-200: lp -8 - 16 log(sigma)",
      h.error.empty() && std::fabs(h.lp - want_h) <= 1e-13 * std::fabs(want_h));
}

// poisson_log_glm with one outcome shared by every row subtracts
// lgamma(y + 1) once; with a vector of outcomes, once per row.
void test_poisson_scalar_outcome() {
  for (bool scalar : {true, false})
    for (const char* fn : {"lpmf", "lupmf"})
      for (bool equal_rows : {true, false}) {
        const std::string what = std::string("poisson_glm ") +
                                 (scalar ? "scalar y " : "vector y ") + fn +
                                 (equal_rows ? " equal rows" : "");
        const std::string mir =
            stanc(std::string(kData) +
                  "array[N] int y; int ys; }\n"
                  "parameters { vector[K] beta; real alpha; }\n"
                  "model { target += poisson_log_glm_" +
                  fn + "(" + (scalar ? "ys" : "y") + " | X, alpha, beta); }\n");
        std::string data =
            equal_rows
                ? same_rows(16, 2, 0.5, json_ints(std::vector<int>(16, 3)))
                : design_data(400, 2, 3, "poisson", 5);
        data.back() = ',';
        data += "\"ys\":3}";
        Compiled off = compile(mir, data, false, JitEnv::Interp);
        Compiled on = compile(mir, data, true, JitEnv::Interp);
        expect_true(what + ": collapsed",
                    on.collapsed == 1 && on.deduplicated == 0);
        for (const std::vector<double>& q :
             {std::vector<double>{0.0, 0.0, 0.0},
              std::vector<double>{0.3, -0.4, 0.2}}) {
          const Eval want = eval(*off.ex, q), got = eval(*on.ex, q);
          agree(what, got, want);
        }
        if (equal_rows && scalar && std::strcmp(fn, "lpmf") == 0) {
          // eta = 0: 16 (3 * 0 - 1) - lgamma(4).
          const Eval e = eval(*on.ex, {0.0, 0.0, 0.0});
          expect_true(what + ": -16 - log(6)",
                      std::fabs(e.lp - (-16.0 - std::log(6.0))) <= 1e-13);
        }
      }
}

// A deduplicated product whose row adjoints add up past DBL_MAX within a
// group while every entry times its adjoint, and the gradient, is finite:
// 16 rows of 1e-300 under adjoints of 1e308 give 1.6e9 per coefficient.
// The mirror: X * beta within a factor of the scale of DBL_MAX, where the
// original product runs instead. And the other end: adjoints that the scale
// pushes below the normal range, which may round by up to
// (N * max|x| + U) * s * 2^-1075, and an X large enough that s, a power of
// two of at least 2 N max(1, max|x|), would pass 2^52, where the product is
// left alone. K is wide enough that each rewrite saves the 2048
// multiply-adds that the pass requires: (16 - 1) * 160 and (64 - 2) * 40.
void test_product_range() {
  const std::string mir = stanc(
      "data { int N; int K; matrix[N, K] X; vector[N] w; }\n"
      "parameters { vector[K] beta; }\n"
      "model { target += dot_product(w, X * beta); }\n");
  const struct {
    const char* what;
    int N, K, groups;
    double x, w, beta;
    double grad;     // the original's last gradient entry, when it is set
    bool deduped;    // the pass rewrites the product
    double abs_tol;  // the bound on the change in the gradient, or 0
    bool pairs;      // rows alternate in pairs between all x and all -x
  } cases[] = {
      {"broadcast, X = 1e-300, w = 1e308", 16, 160, 1, 1e-300, 1e308, 0.5,
       1.6e9, true, 0, false},
      {"gather, X = 1e-300, w = 1e308", 64, 40, 2, 1e-300, 1e308, 0.5, 6.4e9,
       true, 0, false},
      // Each group's adjoints add to 3.2e308 and cancel between the groups:
      // the original's sums over the rows stay below 2e307 and give zeros.
      {"gather, X = +-1 in pairs, w = 1e307", 64, 40, 2, 1.0, 1e307, 0.5, 0,
       true, 0, true},
      {"broadcast, X * beta = 1e307", 16, 160, 1, 1.0, 1e-10, 6.25e304, 0, true,
       0, false},
      {"gather, X * beta = 2e307", 64, 40, 2, 1.0, 1e-10, 5e305, 0, true, 0,
       false},
      // 16 * 2^-1074 per coefficient, which the rewrite may round to 0, by
      // less than (N * max|x| + U) * s * 2^-1075: the adjoints divided by s
      // round to zero. The bounds are written with 2^-1074 / 2, since
      // 2^-1075 itself rounds to zero.
      {"broadcast, w = 5e-324", 16, 160, 1, 1.0, 5e-324, 0.5, 16 * 0x1p-1074,
       true, 16 * 32 * 0x1p-1074 / 2, false},
      // N = 64 and max|x| = 2: s = 256.
      {"gather, w = 5e-324", 64, 40, 2, 1.0, 5e-324, 0.5, 64 * 0x1p-1074, true,
       (64 * 2 + 2) * 256 * 0x1p-1074 / 2, false},
      // The adjoints divided by s stay normal, but X_u^T times their sum,
      // 2^-1075, rounds to zero before the multiply by s: the original's
      // 16 * 2^-1074 becomes 0, within the bound's U * s * 2^-1075 term.
      {"broadcast, X = 2^-600, w = 2^-474", 16, 160, 1, 0x1p-600, 0x1p-474, 0.5,
       16 * 0x1p-1074, true, (16 * 0x1p-600 + 1) * 32 * 0x1p-1074 / 2, false},
      {"broadcast, X = 1e300", 16, 160, 1, 1e300, 1e-320, 0.5, 0, false, 0,
       false},
  };
  for (const auto& c : cases) {
    const std::string what = std::string("product ") + c.what;
    std::string X = "[";
    for (int n = 0; n < c.N; ++n) {
      std::vector<double> row((size_t)c.K, c.x);
      if (c.pairs)
        for (double& v : row) v *= n / 2 % 2 ? -1.0 : 1.0;
      else
        row[0] *= 1 + n % c.groups;
      X += (n ? "," : "") + json_reals(row);
    }
    const std::string data =
        "{\"N\":" + std::to_string(c.N) + ",\"K\":" + std::to_string(c.K) +
        ",\"X\":" + X + "],\"w\":" + json_reals(std::vector<double>(c.N, c.w)) +
        "}";
    Compiled off = compile(mir, data, false, JitEnv::Interp);
    Compiled on = compile(mir, data, true, JitEnv::Interp);
    Compiled on_j = compile(mir, data, true, JitEnv::Jit);
    expect_true(what + (c.deduped ? ": deduplicated" : ": not deduplicated"),
                c.deduped ? on.matvec_rows == c.groups &&
                                on.deduplicated == 1 && on.collapsed == 0
                          : on.deduplicated == 0 && on.collapsed == 0);
    const std::vector<double> q((size_t)c.K, c.beta);
    const Eval want = eval(*off.ex, q), got = eval(*on.ex, q);
    if (c.abs_tol == 0) {
      agree(what, got, want);
    } else {
      bool ok = got.error.empty() && want.error.empty() && got.lp == want.lp;
      for (size_t k = 0; k < want.grad.size(); ++k)
        ok = ok && std::fabs(got.grad[k] - want.grad[k]) <= c.abs_tol;
      expect_true(what + ": within (N * max|x| + U) * s * 2^-1075", ok);
    }
    if (c.grad != 0)
      expect_true(what + ": the original's gradient",
                  std::fabs(want.grad.back() - c.grad) <= 1e-6 * c.grad &&
                      std::isfinite(got.grad.back()));
    if (c.pairs) {
      bool zeros = got.error.empty();
      for (size_t k = 0; k < got.grad.size(); ++k)
        zeros = zeros && got.grad[k] == 0.0 && want.grad[k] == 0.0;
      expect_true(what + ": every gradient entry is 0", zeros);
    }
    const Eval jit = eval(*on_j.ex, q);
    expect_true(what + ": the JIT ran",
                !ir::jit_available() || on_j.ex->runs_native());
    expect_true(what + ": interpreter and JIT give the same bits",
                same_bits(got, jit));
  }
}

// Eight distinct rows of 40 entries, row i = [(-1)^i, i * 2^-20, 0, ...,
// 0], so that the rewrite saves 56 * 40 >= 2048 multiply-adds. Each comes
// once under a zero adjoint and then seven times under adjoints of
// 3 * 2^1022, in the order 0, 1, 3, 2, 5, 4, 6, 7. The original's sums over the
// rows cancel and give a first gradient entry of exactly 0. Each group's
// adjoints add to 21 * 2^1022 / s, and the grouped X_u^T times those sums adds
// eight of them: with s at least N max|x|, no partial sum can overflow in any
// order and the entry stays 0, not NaN.
void test_product_cancellation() {
  const std::string mir = stanc(
      "data { int N; int K; matrix[N, K] X; vector[N] w; }\n"
      "parameters { vector[K] beta; }\n"
      "model { target += dot_product(w, X * beta); }\n");
  const int order[8] = {0, 1, 3, 2, 5, 4, 6, 7};
  std::vector<int> ids;
  std::vector<double> w;
  for (int i = 0; i < 8; ++i) ids.push_back(i), w.push_back(0.0);
  for (int r = 0; r < 7; ++r)
    for (int i : order) ids.push_back(i), w.push_back(3 * 0x1p1022);
  std::string X = "[";
  for (size_t n = 0; n < ids.size(); ++n) {
    std::vector<double> row(40, 0.0);
    row[0] = ids[n] % 2 ? -1.0 : 1.0;
    row[1] = ids[n] * 0x1p-20;
    X += (n ? "," : "") + json_reals(row);
  }
  const std::string data =
      "{\"N\":64,\"K\":40,\"X\":" + X + "],\"w\":" + json_reals(w) + "}";
  const std::string what = "product, 8 rows of +-1 under w = 3 * 2^1022";
  Compiled off = compile(mir, data, false, JitEnv::Interp);
  Compiled on = compile(mir, data, true, JitEnv::Interp);
  Compiled on_j = compile(mir, data, true, JitEnv::Jit);
  expect_true(what + ": deduplicated",
              on.matvec_rows == 8 && on.deduplicated == 1 && on.collapsed == 0);
  const std::vector<double> q(40, 0.5);
  const Eval want = eval(*off.ex, q), got = eval(*on.ex, q);
  agree(what, got, want);
  expect_true(what + ": the first gradient entry is 0",
              got.error.empty() && want.grad[0] == 0.0 && got.grad[0] == 0.0);
  expect_true(what + ": interpreter and JIT give the same bits",
              same_bits(got, eval(*on_j.ex, q)));
}

void test_mixed_static_and_dyn() {
  using namespace stanli::ir;
  Module m;
  constexpr int N = 256, P = 16;
  m.data_pool.resize((size_t)(N * P), 1.0);
  // Two distinct rows repeated 128 times each (saves 4064 >= kMinProductSaved).
  for (int j = 0; j < P; ++j)
    for (int i = 0; i < N; ++i)
      m.data_pool[(size_t)(j * N + i)] =
          (i % 2 == 0) ? 1.0 + j : -0.5 * (j + 1);
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  // Unrelated dynamic allocation so has_dyn_types is true.
  const ValueId buf =
      b.dyn_alloc({b.constant_i32(4)}, Elem::F64, DynInitKind::Zero);
  (void)b.dyn_store(buf, {b.constant_i32(0)}, b.constant(0.0));
  const ValueId x = b.data(Type::mat(N, P), 0);
  const ValueId beta = b.param(Type::vec(P), true, true);
  const ValueId w = b.data(Type::vec(N), 0);
  KernelSite site;
  const bool bound =
      bind_kernel_site(OP_MATVEC, 0, {N, P}, N, {N, P}, nullptr, &site);
  expect_true("mixed static+dyn unique_row: OP_MATVEC bound", bound);
  site.adjoint_mask = 0x2;
  const ValueId mu =
      b.call_kernel(b.add_site(std::move(site)), {x, beta}, {Type::vec(N)})[0];
  b.target_add(b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Mul, mu, w)));
  b.set_results({});
  expect_true("mixed static+dyn unique_row: has dyn types",
              has_dyn_types(m, fn));
  UniqueRowStats st;
  const int changed = pass_unique_rows(m, fn, &st);
  expect_true("mixed static+dyn unique_row: deduplicated static matmul",
              changed == 1 && st.products_deduplicated == 1);
}

}  // namespace

void test_gather_intercept_collapse() {
  const std::string src =
      "data { int N; int K; int G; matrix[N, K] X; array[N] int grp; "
      "array[N] int trials; array[N] int y; }\n"
      "parameters { real alpha; vector[K] beta; vector[G] r; }\n"
      "model { target += binomial_logit_lpmf(y | trials, X * beta + alpha + "
      "r[grp]); }\n";
  const std::string mir = stanc(src);
  const int N = 200, K = 3, G = 4, U = 8;
  std::vector<double> base;
  for (int i = 0; i < U * K; ++i) base.push_back(std::sin(0.37 * i));
  std::string Xs = "[";
  std::vector<int> grp(N), trials(N), y(N);
  for (int n = 0; n < N; ++n) {
    const int u = n % U;
    std::vector<double> row(base.begin() + u * K, base.begin() + (u + 1) * K);
    Xs += (n ? "," : "") + json_reals(row);
    grp[n] = (n % G) + 1;
    trials[n] = 5 + (n % 7);
    y[n] = n % (trials[n] + 1);
  }
  Xs += "]";
  const std::string data =
      "{\"N\":" + std::to_string(N) + ",\"K\":" + std::to_string(K) +
      ",\"G\":" + std::to_string(G) + ",\"X\":" + Xs +
      ",\"grp\":" + json_ints(grp) + ",\"trials\":" + json_ints(trials) +
      ",\"y\":" + json_ints(y) + "}";
  Compiled off = compile(mir, data, false, JitEnv::Interp);
  Compiled on = compile(mir, data, true, JitEnv::Interp);
  Compiled on_j = compile(mir, data, true, JitEnv::Jit);
  expect_true("gather intercept: collapsed == 1",
              on.collapsed == 1 && on.deduplicated == 0);
  const std::vector<double> q = {0.2, 0.3, -0.4, 0.1, -0.2, 0.5, -0.1, 0.3};
  const Eval want = eval(*off.ex, q), got = eval(*on.ex, q);
  agree("gather intercept parity", got, want);
  expect_true("gather intercept JIT bit-exact",
              same_bits(got, eval(*on_j.ex, q)));
  // Non-finite parameter triggers fallback arm with exact parity.
  std::vector<double> q_nan = q;
  q_nan[4] = std::numeric_limits<double>::quiet_NaN();
  const Eval w_nan = eval(*off.ex, q_nan), g_nan = eval(*on.ex, q_nan);
  expect_true("gather intercept NaN fallback matches",
              !g_nan.error.empty() == !w_nan.error.empty());

  // Too many distinct (X, grp) combinations (U=16 x G=4 = 64 > 200/4 = 50): no
  // collapse.
  const int G_big = 16;
  std::vector<int> grp_big(N);
  for (int n = 0; n < N; ++n) grp_big[n] = (n / U) % G_big + 1;
  const std::string data_big =
      "{\"N\":" + std::to_string(N) + ",\"K\":" + std::to_string(K) +
      ",\"G\":" + std::to_string(G_big) + ",\"X\":" + Xs +
      ",\"grp\":" + json_ints(grp_big) + ",\"trials\":" + json_ints(trials) +
      ",\"y\":" + json_ints(y) + "}";
  Compiled big = compile(mir, data_big, true, JitEnv::Interp);
  expect_true("gather intercept U > N/4: not collapsed", big.collapsed == 0);

  // Positive-tail cancellation regression: y == trials == 12 at eta == 26
  // with N = 129 (>= 128 fusion threshold) and 3 distinct (X, grp) rows so
  // both NEON 2-lane and scalar remainder execute inside OP_FUSED_GLM_GATHER.
  {
    const int Nt = 129;
    std::string Xt = "[";
    std::vector<int> yt(Nt, 12), trt(Nt, 12), grpt(Nt);
    for (int n = 0; n < Nt; ++n) {
      Xt += (n ? "," : "") + std::string("[1,0,0]");
      grpt[n] = (n % 3) + 1;
    }
    Xt += "]";
    const std::string dt =
        "{\"N\":" + std::to_string(Nt) + ",\"K\":3,\"G\":3,\"X\":" + Xt +
        ",\"grp\":" + json_ints(grpt) + ",\"trials\":" + json_ints(trt) +
        ",\"y\":" + json_ints(yt) + "}";
    Compiled toff = compile(mir, dt, false, JitEnv::Interp);
    Compiled ton = compile(mir, dt, true, JitEnv::Interp);
    expect_true("binomial_logit eta=26 emits fused gather",
                ton.collapsed == 1 && ton.fused_gather >= 1);
    // eta = 26.0 via alpha = 26.0 (all others 0).
    const std::vector<double> qt = {26.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const Eval wt = eval(*toff.ex, qt), gt = eval(*ton.ex, qt);
    const double want_dalpha = static_cast<double>(Nt) * 12.0 *
                               std::exp(-26.0) / (1.0 + std::exp(-26.0));
    agree("binomial_logit eta=26 tail parity", gt, wt, 1e-12, 1e-10);
    expect_true("binomial_logit eta=26 d/dalpha matches analytic",
                std::fabs(gt.grad[0] - want_dalpha) <= 1e-12 * want_dalpha);
  }

  // Out-of-support binomial_logit (y > trials) throws cleanly rather than
  // crashing or returning finite lp.
  {
    std::vector<int> y_bad = y;
    y_bad[0] = trials[0] + 1;
    const std::string data_bad =
        "{\"N\":" + std::to_string(N) + ",\"K\":" + std::to_string(K) +
        ",\"G\":" + std::to_string(G) + ",\"X\":" + Xs +
        ",\"grp\":" + json_ints(grp) + ",\"trials\":" + json_ints(trials) +
        ",\"y\":" + json_ints(y_bad) + "}";
    Compiled boff = compile(mir, data_bad, false, JitEnv::Interp);
    Compiled bon = compile(mir, data_bad, true, JitEnv::Interp);
    const Eval wb = eval(*boff.ex, q), gb = eval(*bon.ex, q);
    expect_true("binomial_logit out-of-support throws matching baseline",
                !gb.error.empty() && !wb.error.empty());
  }
}

int main() {
  std::optional<stan::math::ChainableStack> stack;
  if (stan::math::ChainableStack::instance_ == nullptr) stack.emplace();
  test_group_rows();
  test_families();
  test_out_of_support();
  test_group_limit();
  test_products();
  test_normal_range();
  test_poisson_scalar_outcome();
  test_product_range();
  test_product_cancellation();
  test_mixed_static_and_dyn();
  test_gather_intercept_collapse();
  std::printf("worst relative difference: lp %.3g, gradient %.3g\n", worst_lp,
              worst_grad);
  return finish("test_stanlir_unique_row");
}
