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
#include <stanli/stanlir_wasm_emit.hpp>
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
  std::string wasm_error;    // why the WebAssembly emitter declined
};

Compiled compile(const std::string& mir, const std::string& data,
                 bool unique_rows, JitEnv::Mode mode) {
  JitEnv env(mode);
  CompileOptions o;
  o.unique_rows = unique_rows;
  CompiledModel cm = compile_model(mir, DataMap::from_json(data), 1, o);
  Compiled c;
  for (const ir::KernelSite& s : cm.program.program->module->sites)
    if (s.opcode == OP_MATVEC &&
        (c.matvec_rows < 0 || s.out_len < c.matvec_rows))
      c.matvec_rows = s.out_len;
  const ir::WasmEmitResult w = ir::emit_stanlir_wasm(*cm.program.program);
  if (!w.ok || w.wasm_bytes.empty())
    c.wasm_error = w.reason.empty() ? "no bytes" : w.reason;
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
  expect_true(
      what + ": the collapsed program emits as WebAssembly: " + on_i.wasm_error,
      on_i.wasm_error.empty());
  expect_true(what + ": the term is collapsed",
              on_i.matvec_rows > 0 && on_i.matvec_rows * 4 <= N);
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
      expect_true(what + ": not collapsed",
                  on.matvec_rows < 0 || on.matvec_rows == 200);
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
                N == 64 ? on.matvec_rows == 16 : on.matvec_rows != 16);
    const std::vector<double> q{0.2, -0.1, 0.3};
    agree(what, eval(*on.ex, q), eval(*off_c.ex, q));
  }
}

// X * beta under a density the pass does not collapse: the product over
// the distinct rows, gathered back to N rows (or broadcast when every row
// is the same). With N = 300 and K = 5 the gather pays off for U <= 90.
void test_products() {
  const std::string mir = stanc(
      "data { int N; int K; matrix[N, K] X; vector[N] y; }\n"
      "parameters { vector[K] beta; real<lower=0> sigma; }\n"
      "model { y ~ student_t(4, X * beta, sigma); }\n");
  const int N = 300, K = 5;
  const struct {
    const char* what;
    int groups;           // row n repeats row n % groups
    int64_t matvec_rows;  // the product's rows after the pass
    bool inf_entry;       // one entry of X is +inf
  } cases[] = {
      {"U=1", 1, 1, false},       {"U=4", 4, 4, false},
      {"U=90", 90, 90, false},    {"U=91", 91, N, false},
      {"U=N/2", N / 2, N, false}, {"U=4, an inf in X", 4, N, true},
  };
  for (const auto& c : cases) {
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
    const std::string data =
        "{\"N\":300,\"K\":5,\"X\":" + X + "],\"y\":" + json_reals(y) + "}";
    Compiled off = compile(mir, data, false, JitEnv::Interp);
    Compiled on = compile(mir, data, true, JitEnv::Interp);
    Compiled on_j = compile(mir, data, true, JitEnv::Jit);
    expect_true(what + ": the program emits as WebAssembly: " + on.wasm_error,
                on.wasm_error.empty());
    expect_true(
        what + ": the product has " + std::to_string(c.matvec_rows) + " rows",
        on.matvec_rows == c.matvec_rows);
    for (const std::vector<double>& q :
         {std::vector<double>{0.1, -0.2, 0.3, 0.05, -0.1, 0.4},
          std::vector<double>{kInf, -0.2, 0.3, 0.05, -0.1, 0.4},
          std::vector<double>{kNaN, -0.2, 0.3, 0.05, -0.1, 0.4}}) {
      const Eval got = eval(*on.ex, q);
      agree(what, got, eval(*off.ex, q));
      expect_true(what + ": interpreter and JIT give the same bits",
                  same_bits(got, eval(*on_j.ex, q)));
      expect_true(what + ": a second gradient gives the same bits",
                  same_bits(got, eval(*on.ex, q)));
    }
  }
}

}  // namespace

int main() {
  std::optional<stan::math::ChainableStack> stack;
  if (stan::math::ChainableStack::instance_ == nullptr) stack.emplace();
  test_group_rows();
  test_families();
  test_out_of_support();
  test_group_limit();
  test_products();
  std::printf("worst relative difference: lp %.3g, gradient %.3g\n", worst_lp,
              worst_grad);
  return finish("test_stanlir_unique_row");
}
