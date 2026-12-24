// @vectorize on a user scalar function or custom density. The reader
// expands each call with container arguments into a generated overload: a
// density sums its element calls, and any other function broadcasts. Each
// model compiles through the embedded stanc3.
//
// ctest runs this file with the interpreter (test_vectorize_annotation)
// and with every program on the JIT (test_vectorize_annotation_jit), both
// with STANLI_VERIFY_IR=1. engines_match compiles each model once per
// engine in one process and compares the bits.

#include "expect.hpp"
#include "env_helpers.hpp"

#include <stanli/compile.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace stanli;

namespace {

std::string stanc(const std::string& name, const std::string& src) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name.c_str(), r.error.c_str());
    throw std::runtime_error(name + " did not compile");
  }
  return *r.mir;
}

std::string stanc_error(const std::string& src) {
  const StancResult r =
      embedded_stanc_compile(src.c_str(), "bad.stan", nullptr, 0, 0);
  return r.mir ? std::string() : r.error;
}

CompiledModel compile_source(const std::string& name, const std::string& src,
                             const std::string& data_json) {
  return compile_model(stanc(name, src), DataMap::from_json(data_json));
}

template <class F>
std::string error_of(F f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

void expect_contains(const std::string& what, const std::string& got,
                     const std::string& want) {
  expect_true(what + ": expected '" + want + "', got '" + got + "'",
              got.find(want) != std::string::npos);
}

int count_ops(const ir::Module& m, ir::RegionId r,
              const std::function<bool(const ir::Op&)>& pred) {
  int n = 0;
  for (ir::OpId oi : m.region(r).ops) {
    const ir::Op op = m.op(oi);
    n += pred(op);
    for (int k = 0; k < op.n_regions; ++k)
      n += count_ops(m, op.region_id(k), pred);
  }
  return n;
}

std::function<bool(const ir::Op&)> kind(ir::OpKind k) {
  return [k](const ir::Op& op) { return op.kind == k; };
}

struct Run {
  double lp = 0;
  std::vector<double> grad;
};

Run gradient(ModelProgram program, const std::vector<double>& q) {
  Executor ex(std::move(program));
  if (ex.n_params() != (int64_t)q.size())
    throw std::runtime_error(std::to_string(ex.n_params()) + " parameters");
  for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
  Run r;
  r.grad.assign(q.size(), 0.0);
  r.lp = ex.gradient(r.grad.data());
  return r;
}

Run run(const std::string& name, const std::string& src,
        const std::string& data_json, const std::vector<double>& q) {
  return gradient(compile_source(name, src, data_json).program, q);
}

void near(const std::string& what, double got, double want,
          double rel = 1e-13) {
  const double tol = rel * std::max(1.0, std::fabs(want));
  if (!(std::fabs(got - want) <= tol)) {
    std::fprintf(stderr, "FAIL %s: got %.17g want %.17g\n", what.c_str(), got,
                 want);
    ++failures;
  }
}

void same(const std::string& what, double got, double want) {
  if (std::memcmp(&got, &want, sizeof(double)) != 0) {
    std::fprintf(stderr, "FAIL %s: got %.17g want %.17g\n", what.c_str(), got,
                 want);
    ++failures;
  }
}

// The write_array value of the column `column` at the unconstrained q.
double write_array_value(CompiledModel& cm, const std::vector<double>& q,
                         const std::string& column) {
  cm.write_array->require();
  Executor wa(cm.write_array->program);
  for (size_t k = 0; k < q.size(); ++k) wa.params_data()[k] = q[k];
  wa.run_forward_only();
  for (const auto& view : cm.write_array->columns) {
    std::vector<std::string> names;
    view.append_names(names);
    for (size_t c = 0; c < names.size(); ++c)
      if (names[c] == column)
        return wa.value_ptr(view.slot)[view.storage_index((int64_t)c)];
  }
  throw std::runtime_error("no column " + column);
}

// A normal density written by hand. The support check rejects a
// non-positive sigma, and the last three terms read no parameter when
// sigma is data, so `~` drops them.
const char* kNormal = R"(
functions {
  @vectorize
  real my_normal_lpdf(real y, real mu, real sigma) {
    if (sigma <= 0) reject("sigma must be positive, found ", sigma);
    return -0.5 * square((y - mu) / sigma) - log(sigma) - 0.5 * log(2 * pi());
  }
}
)";

double normal_lpdf(double y, double mu, double sigma) {
  const double z = (y - mu) / sigma;
  return -0.5 * z * z - std::log(sigma) - 0.5 * std::log(2 * M_PI);
}

const char* kNormalData = R"({"N": 4, "y": [0.5, -1.25, 2, 0.75], "s": 1.5})";
const std::vector<double> kY = {0.5, -1.25, 2, 0.75};

// The vectorized density gives the sum of its element calls, with
// vector, array and scalar arguments, through `target +=` (no propto).
void density_sum() {
  const std::string model = std::string(kNormal) + R"(
data { int N; vector[N] y; real s; }
parameters { real mu; }
model {
  target += my_normal_lpdf(y | mu, s);
  target += my_normal_lpdf(to_array_1d(y) | mu, rep_vector(s, N));
}
)";
  const double mu = 0.3, s = 1.5;
  double lp = 0, g = 0;
  for (double y : kY) {
    lp += 2 * normal_lpdf(y, mu, s);
    g += 2 * (y - mu) / (s * s);
  }
  const Run r = run("density_sum", model, kNormalData, {mu});
  near("density sum: log density", r.lp, lp);
  near("density sum: gradient", r.grad[0], g);
}

// `~` and _lupdf drop the terms that read no parameter and cannot throw.
// The values are dyadic, so the sums are exact and the difference between
// the two forms is exactly the dropped constant: N * 0.75 per call.
void propto_drops_constants() {
  const std::string fns = R"(
functions {
  @vectorize
  real q_lpdf(real y, real mu, real c) {
    return -0.5 * square(y - mu) - c;
  }
}
data { int N; vector[N] y; real c; }
parameters { real mu; }
)";
  const std::string full = fns + "model { target += q_lpdf(y | mu, c); }\n";
  const std::string tilde = fns + "model { y ~ q(mu, c); }\n";
  const std::string lupdf = fns + "model { target += q_lupdf(y | mu, c); }\n";
  const char* data = R"({"N": 4, "y": [0.5, -1.25, 2, 0.75], "c": 0.75})";
  const double mu = 0.25;
  const double lp_full = run("full", full, data, {mu}).lp;
  for (const auto& [name, src] :
       {std::pair<std::string, std::string>{"tilde", tilde},
        {"lupdf", lupdf}}) {
    const Run r = run(name, src, data, {mu});
    same(name + ": drops exactly N * c", r.lp - lp_full, 4 * 0.75);
  }
  // With c a parameter nothing is dropped.
  const std::string active = R"(
functions {
  @vectorize
  real q_lpdf(real y, real mu, real c) {
    return -0.5 * square(y - mu) - c;
  }
}
data { int N; vector[N] y; }
parameters { real mu; real c; }
model { y ~ q(mu, c); }
)";
  const char* adata = R"({"N": 4, "y": [0.5, -1.25, 2, 0.75]})";
  const Run r = run("active", active, adata, {mu, 0.75});
  same("active c: nothing dropped", r.lp, lp_full);
}

// The normal density with data sigma: `~` drops log(sigma) and the
// normalizing constant, and keeps the support check.
void propto_normal() {
  const std::string fns = std::string(kNormal) + R"(
data { int N; vector[N] y; real s; }
parameters { real mu; }
)";
  const std::string full =
      fns + "model { target += my_normal_lpdf(y | mu, s); }\n";
  const std::string tilde = fns + "model { y ~ my_normal(mu, s); }\n";
  const double mu = -0.4, s = 1.5;
  double kept = 0;
  for (double y : kY) kept += -0.5 * ((y - mu) / s) * ((y - mu) / s);
  const Run f = run("full", full, kNormalData, {mu});
  const Run t = run("tilde", tilde, kNormalData, {mu});
  near("normal ~: the kernel", t.lp, kept);
  near("normal ~: the dropped constants", t.lp - f.lp,
       4 * (std::log(s) + 0.5 * std::log(2 * M_PI)), 1e-14);
  same("normal ~: same gradient", t.grad[0], f.grad[0]);
  const char* bad = R"({"N": 4, "y": [0.5, -1.25, 2, 0.75], "s": -1})";
  expect_contains("normal ~: the support check rejects",
                  error_of([&] { (void)run("tilde", tilde, bad, {mu}); }),
                  "sigma must be positive");
}

// A data term whose function can throw still runs under `~`, so its
// error still rejects (log1m(2) is outside the domain), but its value is
// dropped.
void propto_keeps_checked_terms() {
  const std::string src = R"(
functions {
  @vectorize
  real r_lpdf(real y, real mu, real c) {
    return -square(y - mu) + log1m(c);
  }
}
data { int N; vector[N] y; real c; }
parameters { real mu; }
model { y ~ r(mu, c); }
)";
  const char* good = R"({"N": 2, "y": [1, 2], "c": 0.5})";
  const char* bad = R"({"N": 2, "y": [1, 2], "c": 2})";
  const double mu = 0.5;
  same("log1m's value dropped", run("keep", src, good, {mu}).lp, -2.5);
  expect_contains("log1m rejects",
                  error_of([&] { (void)run("keep", src, bad, {mu}); }),
                  "log1m");
}

// A density whose element calls return -inf for out-of-support data under
// `~` keeps returning -inf: the guard's return is not dropped.
void propto_support_return() {
  const std::string src = R"(
functions {
  @vectorize
  real e_lpdf(real y, real lambda) {
    if (y < 0) return negative_infinity();
    return log(lambda) - lambda * y;
  }
}
data { int N; vector[N] y; }
parameters { real<lower=0> lambda; }
model { y ~ e(lambda); }
)";
  const double l = std::exp(0.5);
  near("support: inside",
       run("support", src, R"({"N": 2, "y": [1, 2]})", {0.5}).lp,
       2 * std::log(l) - 3 * l + 0.5);
  const Run out = run("support", src, R"({"N": 2, "y": [1, -2]})", {0.5});
  expect_true("support: outside gives -inf",
              out.lp == -std::numeric_limits<double>::infinity());
}

// Cases from review. For each density body: under propto, the log density
// differs from the unnormalized one by the same constant at two parameter
// values.
void propto_review_cases() {
  struct Case {
    std::string name, body;
  };
  const std::vector<Case> cases = {
      // A value assigned under a condition on a parameter.
      {"control", "real z = 0; if (mu > 0) z = 5; return -square(y - mu) + z;"},
      // A loop whose trip count reads a parameter.
      {"trips",
       "real z = 0; for (i in 1:(mu > 0 ? 1 : 2)) z += y; "
       "return -square(mu) + z;"},
      // A loop that a condition on a parameter leaves early.
      {"break",
       "real z = 0; for (i in 1:3) { if (mu > i - 2) break; z += y; } "
       "return -square(mu) + z;"},
      // A local whose size reads a parameter.
      {"size", "vector[mu > 0 ? 1 : 2] v; return -square(mu) + rows(v);"},
      // Integer arithmetic on data, which cannot throw, is dropped.
      {"int", "return -square(y - mu) + lgamma(y + 1);"},
      // An early finite return on data.
      {"early", "if (y == 7) return -mu; return -square(mu) - 5;"}};
  for (const Case& c : cases) {
    const std::string fns =
        "functions {\n  @vectorize\n  real d_lpdf(real y, real mu) { " +
        c.body + " }\n}\ndata { real y; }\nparameters { real mu; }\n";
    const std::string tilde = fns + "model { y ~ d(mu); }\n";
    const std::string full = fns + "model { target += d_lpdf(y | mu); }\n";
    const std::string nested =
        fns + "model { target += mu * d_lupdf(y | mu); }\n";
    const char* data = R"({"y": 5})";
    double offset[2];
    int i = 0;
    for (double mu : {0.25, -0.75}) {
      const std::string at = c.name + " at mu = " + std::to_string(mu);
      const double t = run("tilde", tilde, data, {mu}).lp;
      offset[i++] = t - run("full", full, data, {mu}).lp;
      near(at + ": nested", run("nested", nested, data, {mu}).lp, mu * t);
    }
    same(c.name + ": a constant difference", offset[0], offset[1]);
  }
  // lgamma(k + 1) on an int k reads no parameter and cannot throw: `~`
  // drops it.
  const std::string pois = R"(
functions {
  @vectorize
  real p_lpmf(int k, real mu) { return k * log(mu) - mu - lgamma(k + 1); }
}
data { array[2] int k; }
parameters { real<lower=0> mu; }
)";
  const char* kdata = R"({"k": [3, 4]})";
  near("lgamma(k + 1) is dropped",
       run("pt", pois + "model { k ~ p(mu); }\n", kdata, {0.5}).lp -
           run("pf", pois + "model { target += p_lpmf(k | mu); }\n", kdata,
               {0.5})
               .lp,
       std::lgamma(4.0) + std::lgamma(5.0), 1e-13);
  // A guard that reads an accumulator keeps it; integer division by zero
  // still rejects.
  const std::string guard = R"(
functions {
  @vectorize
  real d_lpdf(real y, real mu, real c) {
    real z = c;
    z += y;
    if (z > 0) reject("z must not be positive");
    return -square(y - mu) + z;
  }
}
data { real c; vector[2] y; }
parameters { real mu; }
model { y ~ d(mu, c); }
)";
  const char* gdata = R"({"c": 5, "y": [1, 2]})";
  expect_contains("guard on an accumulator",
                  error_of([&] { (void)run("guard", guard, gdata, {0.1}); }),
                  "z must not be positive");
  const std::string div = R"(
functions {
  @vectorize
  real d_lpdf(real y, real mu, int n) { return -square(y - mu) + 1 / n; }
}
data { int n; }
parameters { real mu; }
model { 0 ~ d(mu, n); }
)";
  expect_true(
      "integer division by zero rejects",
      !error_of([&] { (void)run("div", div, R"({"n": 0})", {0.1}); }).empty());
  // A data variable named like a generated local.
  const std::string clash = R"(
functions {
  @vectorize
  real d_lpmf(int y, int k, real mu) { return -square(y - k - mu); }
}
data { array[2] int y; int n_0; int n__0; }
parameters { real mu; }
model { target += d_lpmf(y | n__0, mu) + 0 * n_0; }
)";
  const Run r =
      run("clash", clash, R"({"y": [1, 2], "n_0": 3, "n__0": 10})", {0.1});
  near("a data variable named n__0", r.lp,
       -(1 - 10 - 0.1) * (1 - 10 - 0.1) - (2 - 10 - 0.1) * (2 - 10 - 0.1));
  // More than 32 arguments: the 33rd reads the parameter.
  std::string formals, actuals;
  for (int k = 1; k <= 32; ++k) {
    formals += ", real a" + std::to_string(k);
    actuals += k < 32 ? "0, " : "mu";
  }
  const std::string many =
      "functions { @vectorize real d_lpdf(real y" + formals +
      ") { return -square(a32); } }\nparameters { real mu; }\n"
      "model { target += d_lupdf(0 | " +
      actuals + "); }\n";
  const Run m = run("many", many, "{}", {0.1});
  near("33 arguments", m.lp, -0.01);
  near("33 arguments: gradient", m.grad[0], -0.2);
}

// Matching sizes are checked on each engine with Stan's message.
void size_mismatch() {
  const std::string src = std::string(kNormal) + R"(
data { int N; vector[N] y; vector[N - 1] s; }
parameters { real mu; }
model { target += my_normal_lpdf(y | mu, s); }
)";
  const char* data = R"({"N": 3, "y": [1, 2, 3], "s": [1, 1]})";
  const std::string want =
      "my_normal_lpdf: y has size = 3, but sigma has size 2; and they must be "
      "the same size.";
  expect_contains("density sizes",
                  error_of([&] { (void)run("sizes", src, data, {0.5}); }),
                  want);
  const std::string bsrc = R"(
functions {
  @vectorize
  real f(real x, real a) { return a * x; }
}
data { int N; vector[N] x; vector[N + 1] a; }
parameters { real mu; }
model { target += sum(f(x, a)) * mu; }
)";
  const char* bdata = R"({"N": 2, "x": [1, 2], "a": [1, 1, 1]})";
  expect_contains("broadcast sizes",
                  error_of([&] { (void)run("bsizes", bsrc, bdata, {0.5}); }),
                  "f: size of x (2) and size of a (3) must match in size");
}

// `y ~ f(mu[g], ...)` reads mu[g[n]] in its loop, as a hand loop does:
// the same bits as the hand loop, the size of g in the size check, and
// the index error for an index out of range.
void gathered_argument() {
  const std::string head = std::string(kNormal) + R"(
data { int N; int J; array[N] int g; vector[N] y; }
parameters { vector[J] mu; }
)";
  const std::string vec =
      head + "model { target += my_normal_lpdf(y | mu[g], 2); }\n";
  const std::string loop = head +
                           "model { for (n in 1:N) target += "
                           "my_normal_lpdf(y[n] | mu[g[n]], 2); }\n";
  const char* data = R"({"N": 4, "J": 2, "g": [1, 2, 2, 1],
    "y": [0.5, -1, 2, 0.25]})";
  const Run v = run("gathered", vec, data, {0.25, -0.5});
  const Run l = run("loop", loop, data, {0.25, -0.5});
  same("gathered: log density", v.lp, l.lp);
  same("gathered: d/dmu1", v.grad[0], l.grad[0]);
  same("gathered: d/dmu2", v.grad[1], l.grad[1]);
  const char* short_g = R"({"N": 4, "J": 2, "g": [1, 2, 2],
    "y": [0.5, -1, 2, 0.25]})";
  const std::string sized = std::string(kNormal) + R"(
data { int N; int J; array[N - 1] int g; vector[N] y; }
parameters { vector[J] mu; }
model { target += my_normal_lpdf(y | mu[g], 2); }
)";
  expect_contains("gathered: sizes", error_of([&] {
                    (void)run("sized", sized, short_g, {0.25, -0.5});
                  }),
                  "my_normal_lpdf: y has size = 4, but mu has size 3");
  const char* far = R"({"N": 4, "J": 2, "g": [1, 2, 3, 1],
    "y": [0.5, -1, 2, 0.25]})";
  expect_true(
      "gathered: an index out of range",
      !error_of([&] { (void)run("far", vec, far, {0.25, -0.5}); }).empty());
}

// Empty containers give a zero density and an empty broadcast.
void empty() {
  const std::string src = std::string(kNormal) + R"(
functions {
  @vectorize
  real f(real x, real a) { return a * x; }
}
data { int N; vector[N] y; }
parameters { real mu; }
model {
  target += my_normal_lpdf(y | mu, 1);
  target += sum(f(y, mu));
  y ~ my_normal(mu, 1);
}
)";
  std::string s = src;
  const size_t close = s.find("}\n\nfunctions {");
  if (close != std::string::npos) s.erase(close, 15);
  const Run r = run("empty", s, R"({"N": 0, "y": []})", {0.5});
  same("empty: log density", r.lp, 0.0);
  same("empty: gradient", r.grad[0], 0.0);
}

// Broadcasting follows exp/log: the result has the container's shape,
// with ints promoted. Each shape checked in generated quantities, and one
// in transformed data.
void broadcast_shapes() {
  const std::string src = R"(
functions {
  @vectorize
  real sq(real x, real a) { return a * x * x; }
}
data {
  int N;
  vector[N] y;
  array[N] int k;
  matrix[2, 3] M;
  array[2] vector[3] av;
  row_vector[2] rv;
}
transformed data {
  vector[N] t = sq(y, 2);
}
parameters { real mu; }
model { target += -square(mu); }
generated quantities {
  vector[N] s = sq(y, mu);
  matrix[2, 3] sm = sq(M, 2);
  array[2] vector[3] sa = sq(av, av);
  array[N] real sk = sq(k, 1.5);
  row_vector[2] sr = sq(rv, mu);
  vector[N] tt = t;
}
)";
  const char* data = R"({"N": 3, "y": [1, 2, 3], "k": [1, 2, 3],
    "M": [[1, 2, 3], [4, 5, 6]], "av": [[1, 2, 3], [4, 5, 6]],
    "rv": [0.5, 2]})";
  CompiledModel cm = compile_source("broadcast", src, data);
  const double mu = 0.5;
  near("vector", write_array_value(cm, {mu}, "s.2"), mu * 4);
  near("matrix", write_array_value(cm, {mu}, "sm.2.3"), 2 * 36);
  near("array of vectors", write_array_value(cm, {mu}, "sa.2.1"), 64);
  near("int array", write_array_value(cm, {mu}, "sk.3"), 1.5 * 9);
  near("row vector", write_array_value(cm, {mu}, "sr.2"), mu * 4);
  near("transformed data", write_array_value(cm, {mu}, "tt.3"), 18);
  // An int over an int keeps its value as a real: 1 / 2 is 0.5.
  const std::string div = R"(
functions {
  @vectorize
  real half(real x) { return x / 2; }
}
data { array[2] int k; }
parameters { real mu; }
model { target += -square(mu); }
generated quantities { array[2] real h = half(k); }
)";
  CompiledModel cd = compile_source("div", div, R"({"k": [1, 3]})");
  near("int division", write_array_value(cd, {0.0}, "h.1"), 0.5);
}

// A vectorized call over N elements lowers to one loop, which
// vectorize_loops may turn into block kernels: the program does not grow
// with N (a few ops differ between N = 16 and 4096, never N of them). A
// density's call as a whole `target +=` becomes the loop that a model
// would write, which runs in blocks: either as block kernels, or as a loop
// that the block engines run (kForBlock), which vectorize_loops keeps when
// every op has a block form. No loop runs one trip at a time. A call inside
// an expression runs the summing overload. Also a broadcast, and a body
// that branches on a data element.
void rolled_loop() {
  struct Case {
    std::string name, fns, model;
    bool block;  // the statement form: runs in blocks, no scalar For left
  };
  const std::string sq = R"(
functions {
  @vectorize
  real sq(real x, real a) { return a * x * x; }
}
)";
  const std::string piece = R"(
functions {
  @vectorize
  real piece_lpdf(real y, real mu) {
    if (y < 2) return -square(mu);
    return -square(y - mu);
  }
}
)";
  const std::vector<Case> cases = {
      {"statement", kNormal, "target += my_normal_lpdf(y | mu, s);", true},
      {"nested", kNormal, "target += 0.5 * my_normal_lpdf(y | mu, s);", false},
      {"broadcast", sq, "target += sum(sq(y, mu));", false},
      {"data branch", piece, "y ~ piece(mu);", false}};
  for (const Case& c : cases) {
    const std::string src = c.fns +
                            "data { int N; vector[N] y; real s; }\n"
                            "parameters { real mu; }\nmodel { " +
                            c.model + " }\n";
    const std::string what = c.name + ": ";
    const auto ops = [&](int n) {
      std::string data =
          "{\"N\": " + std::to_string(n) + ", \"s\": 1.5, \"y\": [";
      for (int k = 0; k < n; ++k) data += (k ? ", " : "") + std::to_string(k);
      data += "]}";
      CompiledModel cm = compile_source("rolled", src, data);
      const ir::StanLirProgram& p = *cm.program.program;
      const ir::RegionId body = p.module->functions[p.ad.fwdbwd_fn].body;
      const int fors = count_ops(*p.module, body, kind(ir::OpKind::For));
      const int block_fors = count_ops(*p.module, body, [](const ir::Op& op) {
        return op.kind == ir::OpKind::For && (op.law & ir::kForBlock) != 0;
      });
      const int kernels =
          count_ops(*p.module, body, kind(ir::OpKind::CallKernel));
      if (c.block)
        expect_true(what + "N=" + std::to_string(n) +
                        ": runs in blocks, no scalar For loop",
                    fors == block_fors && kernels + block_fors >= 1);
      else
        expect_true(what + "N=" + std::to_string(n) + ": a loop or kernels",
                    fors + kernels >= 1);
      return count_ops(*p.module, body, [](const ir::Op&) { return true; });
    };
    const int small = ops(16), big = ops(4096);
    expect_true(what + "the program size does not grow with N: " +
                    std::to_string(small) + " vs " + std::to_string(big),
                big <= small + 8);
  }
}

// A loop written by hand and the @vectorize call give the same log
// density.
void hand_loop() {
  const std::string fns = R"(
functions {
  @vectorize
  real nb_lpmf(int k, real mu, real phi) {
    return lgamma(k + phi) - lgamma(k + 1) - lgamma(phi)
           + phi * (log(phi) - log(mu + phi)) + k * (log(mu) - log(mu + phi));
  }
}
data { int N; array[N] int k; vector[N] x; }
parameters { real a; real b; real<lower=0> phi; }
)";
  const std::string loop = fns + R"(
model {
  for (n in 1:N) target += nb_lpmf(k[n] | exp(a + b * x[n]), phi);
}
)";
  const std::string vec = fns + R"(
model { target += nb_lpmf(k | exp(a + b * x), phi); }
)";
  const char* data =
      R"({"N": 5, "k": [0, 3, 1, 7, 2], "x": [-1, 0.5, 0, 1.5, 0.25]})";
  const std::vector<double> q = {0.2, 0.7, 0.3};
  const Run l = run("loop", loop, data, q), v = run("vec", vec, data, q);
  // The argument exp(a + b * x) is evaluated once, before the loop, as in
  // a hand loop that declares it first: the size check reads the local.
  const std::string declared = fns + R"(
model {
  vector[N] mu = exp(a + b * x);
  for (n in 1:N) target += nb_lpmf(k[n] | mu[n], phi);
}
)";
  const auto exps = [&](const std::string& name, const std::string& src) {
    CompiledModel cm = compile_source(name, src, data);
    const ir::StanLirProgram& p = *cm.program.program;
    return count_ops(*p.module, p.module->functions[p.ad.fwdbwd_fn].body,
                     [](const ir::Op& op) {
                       return op.kind == ir::OpKind::Unary &&
                              (ir::UnaryOp)op.sub == ir::UnaryOp::Exp;
                     });
  };
  const int ev = exps("vec", vec), ed = exps("declared", declared);
  expect_true("the argument is evaluated once: " + std::to_string(ev) +
                  " exp ops, against " + std::to_string(ed),
              ev == ed);
  near("hand loop: log density", v.lp, l.lp);
  for (size_t j = 0; j < q.size(); ++j)
    near("hand loop: gradient " + std::to_string(j), v.grad[j], l.grad[j]);
}

// Bodies with an int branch or a while loop roll or unroll as their own
// shape needs.
void control_flow() {
  const std::string src = R"(
functions {
  @vectorize
  real piece_lpmf(int k, real mu) {
    if (k == 0) return -mu;
    return k * log(mu) - mu - lgamma(k + 1);
  }
  @vectorize
  real series(real x) {
    real v = 0;
    real term = 1;
    int n = 0;
    while (n < 30 && abs(term) > 1e-15) {
      n += 1;
      term = term * x / n;
      v += term;
    }
    return v;
  }
}
data { int N; array[N] int k; vector[N] x; }
parameters { real<lower=0> mu; }
model {
  k ~ piece(mu);
  target += sum(series(x * mu));
}
)";
  const char* data = R"({"N": 3, "k": [0, 2, 1], "x": [0.5, -0.25, 1]})";
  const double mu = std::exp(0.25);
  double lp = 0.25;  // the Jacobian
  lp += -mu + (2 * std::log(mu) - mu) + (std::log(mu) - mu);
  for (double x : {0.5, -0.25, 1.0}) lp += std::expm1(x * mu);
  // Under propto, SSA prune_additive_terms drops the data-only normalizing
  // constant -lgamma(k + 1) even after an early return on data `k`.
  near("control flow", run("cf", src, data, {0.25}).lp, lp, 1e-12);
}

// A branch on a parameter keeps the data terms on both of its arms:
// dropping 5 from one arm would change the density's shape.
void propto_parameter_branch() {
  const std::string fns = R"(
functions {
  @vectorize
  real b_lpdf(real y, real mu, real c) {
    if (mu > 1) return -square(y - mu) - c;
    return -square(y - mu);
  }
}
data { int N; vector[N] y; real c; }
parameters { real mu; }
)";
  const std::string full = fns + "model { target += b_lpdf(y | mu, c); }\n";
  const std::string tilde = fns + "model { y ~ b(mu, c); }\n";
  const char* data = R"({"N": 2, "y": [1, 2], "c": 5})";
  for (double mu : {0.5, 2.0}) {
    const std::string at = " at mu = " + std::to_string(mu);
    same("parameter branch" + at, run("tilde", tilde, data, {mu}).lp,
         run("full", full, data, {mu}).lp);
  }
}

// A shared conditional result (used both additively and nonlinearly) must not
// mutate an inner loop's accumulator in place when pruning under propto.
void propto_shared_conditional() {
  const std::string fns = R"(
functions {
  @vectorize
  real d_lpdf(real y, real mu) {
    real z = 0;
    if (y > 0) {
      for (i in 1:5) z += mu + y;
    } else {
      z = mu;
    }
    return z + square(z);
  }
}
data { int N; vector[N] y; }
parameters { real mu; }
)";
  const std::string full = fns + "model { target += d_lpdf(y | mu); }\n";
  const std::string tilde = fns + "model { y ~ d(mu); }\n";
  const char* data = R"({"N": 2, "y": [2, -2]})";
  const Run rf = run("shared_full", full, data, {0.5});
  const Run rt = run("shared_tilde", tilde, data, {0.5});
  same("shared cond: lp", rt.lp, rf.lp);
  same("shared cond: lp value", rt.lp, 169.5);
  same("shared cond: grad", rt.grad[0], 132.0);
  // Also cover a conditional value that is returned and read by a pinned op.
  const std::string pinned = R"(
functions {
  @vectorize
  real p_lpdf(real y, real mu) {
    real z = 0;
    if (y > 0) {
      for (i in 1:5) z += mu + y;
    } else {
      z = mu;
    }
    if (z < 0) reject("negative z");
    return z;
  }
}
data { int N; vector[N] y; }
parameters { real mu; }
model { y ~ p(mu); }
)";
  const Run rp = run("shared_pinned", pinned, data, {0.5});
  same("shared cond pinned: lp", rp.lp, 13.0);
  same("shared cond pinned: grad", rp.grad[0], 6.0);
  // A loop output consumed by a shared Add (or Sub) that feeds a nonlinear use
  // must not be mutated in place either.
  const std::string shared_add = R"(
functions {
  @vectorize
  real a_lpdf(real y, real mu) {
    real z = 0;
    for (i in 1:5) z += mu + y;
    z += mu;
    return z + square(z);
  }
}
data { int N; vector[N] y; }
parameters { real mu; }
model { y ~ a(mu); }
)";
  const Run ra = run("shared_add", shared_add, R"({"N": 1, "y": [2]})", {0.1});
  near("shared add: lp", ra.lp, 122.96, 1e-12);
  near("shared add: grad", ra.grad[0], 133.2, 1e-12);
  const std::string shared_sub = R"(
functions {
  @vectorize
  real s_lpdf(real y, real mu) {
    real z = 0;
    for (i in 1:5) z += mu + y;
    z -= 0.1;
    return z + square(z);
  }
}
data { int N; vector[N] y; }
parameters { real mu; }
model { y ~ s(mu); }
)";
  // Pure constant -0.1 is dropped from the additive copy only, leaving the
  // loop and square(z) untouched (so lp shifts by +0.1 and grad is exact).
  const Run rs = run("shared_sub", shared_sub, R"({"N": 1, "y": [2]})", {0.5});
  near("shared sub: lp", rs.lp, 166.26, 1e-12);
  near("shared sub: grad", rs.grad[0], 129.0, 1e-12);
  const std::string shared_if = R"(
functions {
  @vectorize
  real si_lpdf(real y, real mu) {
    real z = 0;
    for (i in 1:5) z += mu + y;
    if (y > 0) z += mu;
    return z + square(z);
  }
}
data { int N; vector[N] y; }
parameters { real mu; }
model { y ~ si(mu); }
)";
  const Run rsi = run("shared_if", shared_if, R"({"N": 1, "y": [2]})", {0.1});
  near("shared if: lp", rsi.lp, 122.96, 1e-12);
  near("shared if: grad", rsi.grad[0], 133.2, 1e-12);
  // A loop accumulator update `next = a + delta` whose result `next` is also
  // consumed by square(next) (or a pinned op) must not mutate an inner loop.
  const std::string shared_for = R"(
functions {
  @vectorize
  real nf_lpdf(real y, real mu) {
    real a = 0;
    real b = 0;
    for (i in 1:2) {
      real d = 0;
      for (k in 1:2) d += mu + y;
      a += d;
      b += square(a);
    }
    return a + b;
  }
}
data { int N; vector[N] y; }
parameters { real mu; }
model { y ~ nf(mu); }
)";
  const Run rnf = run("shared_for", shared_for, R"({"N": 1, "y": [2]})", {1.0});
  same("shared for: lp", rnf.lp, 192.0);
  same("shared for: grad", rnf.grad[0], 124.0);
  // Same nested loop where `next` is shared with a pinned check instead.
  const std::string shared_for_pinned = R"(
functions {
  @vectorize
  real nfp_lpdf(real y, real mu) {
    real a = 0;
    for (i in 1:2) {
      real d = 0;
      for (k in 1:2) d += mu + y;
      a += d;
      if (a < 0) reject("negative a");
    }
    return a;
  }
}
data { int N; vector[N] y; }
parameters { real mu; }
)";
  const std::string nfp_full =
      shared_for_pinned + "model { target += nfp_lpdf(y | mu); }\n";
  const std::string nfp_tilde = shared_for_pinned + "model { y ~ nfp(mu); }\n";
  const Run rnfp_f =
      run("shared_for_pinned_full", nfp_full, R"({"N": 1, "y": [2]})", {1.0});
  const Run rnfp_t =
      run("shared_for_pinned_tilde", nfp_tilde, R"({"N": 1, "y": [2]})", {1.0});
  same("shared for pinned: lp", rnfp_t.lp, rnfp_f.lp);
  same("shared for pinned: grad", rnfp_t.grad[0], rnfp_f.grad[0]);
  bool rejected = false;
  try {
    (void)run("shared_for_pinned_reject", nfp_tilde, R"({"N": 1, "y": [-5]})",
              {1.0});
  } catch (const std::exception&) {
    rejected = true;
  }
  expect_true("shared for pinned: rejects negative a", rejected);
}

// @vectorize composes with @grad and @vjp: the gradient comes from their
// partials, once per element.
void composition() {
  const std::string src = R"(
functions {
  @vectorize @grad
  real g(real x) { return with_grad(log1p_exp(x), 3); }
  real h_vjp(real x, real y, real dy) { return dy * 5; }
  @vectorize @vjp(h_vjp)
  real h(real x) { return x ^ 2; }
  @vectorize @grad
  real k_lpdf(real y, real mu) {
    return with_grad(-0.5 * square(y - mu), 7, 11);
  }
}
data { vector[2] y; }
parameters { vector[2] x; real mu; }
model {
  target += sum(g(x)) + sum(h(x));
  y ~ k(mu);
}
)";
  const char* data = R"({"y": [0.5, 1.5]})";
  const std::vector<double> q = {0.25, -0.5, 0.75};
  const Run r = run("compose", src, data, q);
  double lp = 0;
  for (double x : {0.25, -0.5}) lp += std::log1p(std::exp(x)) + x * x;
  for (double y : {0.5, 1.5}) lp += -0.5 * (y - 0.75) * (y - 0.75);
  near("compose: log density", r.lp, lp);
  near("compose: d/dx1", r.grad[0], 3 + 5);
  near("compose: d/dx2", r.grad[1], 3 + 5);
  near("compose: d/dmu", r.grad[2], 2 * 11);
}

// The interpreter and the JIT give the same bits on each program.
void engines_match() {
  struct Case {
    std::string name, src, data;
    std::vector<double> q;
  };
  const std::vector<Case> cases = {
      {"normal ~",
       std::string(kNormal) + R"(
data { int N; vector[N] y; real s; }
parameters { real mu; real<lower=0> t; }
model { y ~ my_normal(mu, s); y ~ my_normal(mu, t); }
)",
       kNormalData,
       {0.3, -0.2}},
      {"broadcast",
       R"(
functions {
  @vectorize
  real sq(real x, real a) { return a * x * x; }
}
data { int N; vector[N] y; }
parameters { real mu; }
model { target += sum(sq(y, mu)) + sum(sq(y * mu, 2)); }
)",
       R"({"N": 5, "y": [0.5, -1, 1.5, 2, -0.25]})",
       {0.7}}};
  for (const Case& c : cases) {
    Run r[2];
    for (int jit = 0; jit < 2; ++jit) {
      if (jit) {
        test_unsetenv("STANLI_DISABLE_JIT");
        test_setenv("STANLI_JIT_FORCE", "1");
        test_setenv("STANLI_JIT_SYNC", "1");
      } else {
        test_unsetenv("STANLI_JIT_FORCE");
        test_setenv("STANLI_DISABLE_JIT", "1");
      }
      r[jit] = run(c.name, c.src, c.data, c.q);
    }
    test_unsetenv("STANLI_DISABLE_JIT");
    test_unsetenv("STANLI_JIT_FORCE");
    test_unsetenv("STANLI_JIT_SYNC");
    expect_true(c.name + ": engines give the same log density",
                std::memcmp(&r[0].lp, &r[1].lp, sizeof(double)) == 0);
    expect_true(c.name + ": engines give the same gradient",
                r[0].grad.size() == r[1].grad.size() &&
                    std::memcmp(r[0].grad.data(), r[1].grad.data(),
                                r[0].grad.size() * sizeof(double)) == 0);
  }
}

// stanc3 accepts only the shapes that Stan's built-ins accept.
void typechecking() {
  const std::string fns = R"(
functions {
  @vectorize
  real d_lpdf(real y, real mu) { return -square(y - mu); }
  @vectorize
  real f(real x, real a) { return a * x; }
}
)";
  const auto accepts = [&](const std::string& body) {
    const std::string err = stanc_error(fns + body);
    expect_true("accepts " + body + ": " + err, err.empty());
  };
  const auto rejects = [&](const std::string& body) {
    expect_true("rejects " + body, !stanc_error(fns + body).empty());
  };
  accepts("parameters { vector[3] y; } model { target += d_lpdf(y | 1); }");
  accepts("parameters { vector[3] y; } model { y ~ d(y'); }");
  accepts("parameters { real y; } model { target += d_lpdf(y | {1, 2}); }");
  accepts("parameters { matrix[2, 2] m; } model { target += sum(f(m, 2)); }");
  accepts(
      "parameters { array[2] vector[2] a; } model { target += sum(f(a, a)[1]); "
      "}");
  // A density takes 1D containers only.
  rejects("parameters { matrix[2, 2] m; } model { target += d_lpdf(m | 1); }");
  // A broadcast needs the same container type for every container.
  rejects(
      "parameters { vector[2] v; row_vector[2] r; } "
      "model { target += sum(f(v, r)); }");
  // The annotation's own rules.
  const auto bad_fn = [&](const std::string& f) {
    expect_true("rejects " + f,
                !stanc_error("functions {\n" + f + "\n}\n").empty());
  };
  bad_fn("@vectorize real f(vector x) { return sum(x); }");
  bad_fn("@vectorize vector f(real x) { return [x]'; }");
  bad_fn("@vectorize real f_rng(real x) { return x; }");
  bad_fn("@vectorize real f() { return 1; }");
  bad_fn("@vectorize(g) real f(real x) { return x; }");
}

}  // namespace

int main() {
  const std::vector<void (*)()> cases = {density_sum,
                                         propto_drops_constants,
                                         propto_normal,
                                         propto_keeps_checked_terms,
                                         propto_support_return,
                                         propto_parameter_branch,
                                         propto_shared_conditional,
                                         propto_review_cases,
                                         size_mismatch,
                                         gathered_argument,
                                         empty,
                                         broadcast_shapes,
                                         rolled_loop,
                                         hand_loop,
                                         control_flow,
                                         composition,
                                         engines_match,
                                         typechecking};
  for (auto c : cases) {
    try {
      c();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: %s\n", e.what());
      ++failures;
    }
  }
  return finish("test_vectorize_annotation");
}
