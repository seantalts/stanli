// @grad on a user function f: `return with_grad(v, d1, ..., dk);` returns
// f's value and its partial derivatives in one pass, and the gradient comes
// from those partials. Each model compiles through the embedded stanc3. Most
// functions below return partials that differ from the true derivative on
// purpose, so a gradient that matches them shows that the partials were used
// and the value was not differentiated.
//
// ctest runs this file with the interpreter (test_grad_annotation) and with
// every program on the JIT (test_grad_annotation_jit), both with
// STANLI_VERIFY_IR=1. engines_match compiles each model twice in one
// process, once per engine, and compares the bits.

#include "expect.hpp"
#include "portable_mir_writer.hpp"
#include "env_helpers.hpp"

#include <stanli/compile.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/threading.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <string>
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
  expect_true(name + ": stanc3 gave no warning", r.warnings.empty());
  return *r.mir;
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

// The ops of `kinds` in region r and the regions nested in it.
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

std::function<bool(const ir::Op&)> unary(ir::UnaryOp u) {
  return [u](const ir::Op& op) {
    return op.kind == ir::OpKind::Unary && (ir::UnaryOp)op.sub == u;
  };
}

std::function<bool(const ir::Op&)> kind(ir::OpKind k) {
  return [k](const ir::Op& op) { return op.kind == k; };
}

struct Run {
  double lp = 0;
  std::vector<double> grad;
  // Whether the gradient ran generated code.
  bool native = false;
};

Run gradient(ModelProgram program, const std::vector<double>& q) {
  Executor ex(std::move(program));
  if (ex.n_params() != (int64_t)q.size())
    throw std::runtime_error(std::to_string(ex.n_params()) + " parameters");
  for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
  Run r;
  r.grad.assign(q.size(), 0.0);
  r.lp = ex.gradient(r.grad.data());
  r.native = ex.runs_native();
  return r;
}

Run run(const std::string& name, const std::string& src,
        const std::string& data_json, const std::vector<double>& q) {
  return gradient(compile_source(name, src, data_json).program, q);
}

void near(const std::string& what, double got, double want) {
  const double tol = 1e-13 * std::max(1.0, std::fabs(want));
  if (!(std::fabs(got - want) <= tol)) {
    std::fprintf(stderr, "FAIL %s: got %.17g want %.17g\n", what.c_str(), got,
                 want);
    ++failures;
  }
}

void check(const std::string& name, const Run& r, double lp,
           const std::vector<double>& grad) {
  near(name + ": log density", r.lp, lp);
  expect_true(name + ": gradient size", r.grad.size() == grad.size());
  for (size_t k = 0; k < grad.size() && k < r.grad.size(); ++k)
    near(name + ": gradient " + std::to_string(k), r.grad[k], grad[k]);
}

// The write_array value of the column `column` at the unconstrained q.
double write_array_value(CompiledModel& cm, const std::vector<double>& q,
                         const std::string& column) {
  cm.write_array->require();
  const std::vector<std::string> names =
      CompiledModel::csv_names(cm.write_array->columns);
  Executor wa(cm.write_array->program);
  for (size_t k = 0; k < q.size(); ++k) wa.params_data()[k] = q[k];
  wa.run_forward_only();
  for (size_t c = 0; c < names.size(); ++c)
    if (names[c] == column)
      return *wa.value_ptr(cm.write_array->columns[c].slot);
  throw std::runtime_error("no column " + column);
}

// f(x) = x^2 with the partial 3x.
const char* kSquare = R"(
functions {
  @grad
  real sq(real x) { return with_grad(x * x, 3 * x); }
}
)";

// The gradient is the partial, and write_array gives vg's value.
void scalar() {
  const std::string model = std::string(kSquare) + R"(
parameters { real theta; }
model { target += sq(theta); }
generated quantities { real ft = sq(theta); }
)";
  for (double t : {-1.25, 0.5, 2.0}) {
    check("scalar", run("scalar", model, "{}", {t}), t * t, {3 * t});
    CompiledModel cm = compile_source("scalar", model, "{}");
    near("scalar: write_array ft", write_array_value(cm, {t}, "ft"), t * t);
  }
  // An int actual of the real formal, and a call with no active argument.
  const std::string ints = std::string(kSquare) + R"(
parameters { real theta; }
model { target += sq(2) + sq(theta) * sq(3); }
)";
  check("int actuals", run("ints", ints, "{}", {0.5}), 4 + 0.25 * 9, {1.5 * 9});
}

// Several arguments: a data argument and an int take no partial, a vector
// takes a vector of them, and an argument that is data at the call site
// gets a zero adjoint.
void arguments() {
  const std::string model = R"(
functions {
  @grad
  real lin(data real c, int n, real a, vector v) {
    return with_grad(c * a + n * sum(v), 2 * c, rep_vector(5, rows(v)));
  }
}
data { real c; real w; }
parameters { real a; vector[3] v; }
model {
  target += lin(c, 2, a, v);
  target += lin(c, 1, w, v);   // a is data here
  target += lin(c, 1, a, [w, w, w]');   // v is data here
}
)";
  const double c = 1.5, w = 0.25, a = 0.75;
  const std::vector<double> v = {0.1, -0.2, 0.3};
  const double sv = v[0] + v[1] + v[2];
  const double lp = (c * a + 2 * sv) + (c * w + sv) + (c * a + 3 * w);
  check("arguments",
        run("arguments", model, "{\"c\": 1.5, \"w\": 0.25}",
            {a, v[0], v[1], v[2]}),
        lp, {2 * c + 2 * c, 10, 10, 10});
}

// A density: `~` and target += both take vg's value and its partials.
void density() {
  const std::string model = R"(
functions {
  @grad
  real my_normal_lpdf(real y, real mu) {
    return with_grad(-0.5 * square(y - mu), 2 * (mu - y), 2 * (y - mu));
  }
}
data { real y; }
parameters { real mu; }
model { y ~ my_normal(mu); target += my_normal_lpdf(mu | 1); }
)";
  const double y = 0.3, mu = -0.4;
  check("density", run("density", model, "{\"y\": 0.3}", {mu}),
        -0.5 * (y - mu) * (y - mu) - 0.5 * (mu - 1) * (mu - 1),
        {2 * (y - mu) + 2 * (1 - mu)});
}

// The README's example: a series that runs until its terms are small, with
// the true partials. sum_k (x/y)^k / k = -log(1 - x/y).
void readme_series() {
  const std::string model = R"(
functions {
  @grad
  real log_series(real x, real y) {
    real v = 0;
    real dx = 0;
    real dy = 0;
    int k = 0;
    real term = 1;
    while (k < 100 && abs(term) > 1e-16) {
      k += 1;
      term = (x / y)^k / k;
      v += term;
      dx += term * k / x;
      dy -= term * k / y;
    }
    return with_grad(v, dx, dy);
  }
}
parameters { real<lower=0, upper=1> x; real<lower=2, upper=3> y; }
model { target += log_series(x, y); }
generated quantities { real ls = log_series(x, y); }
)";
  CompiledModel cm = compile_source("readme_series", model, "{}");
  // The unconstrained point (0, 0) is x = 0.5, y = 2.5, where the series
  // converges to 1e-16 in 23 terms.
  const double x = 0.5, y = 2.5;
  const double v = -std::log1p(-x / y);
  const Run r = gradient(cm.program, {0.0, 0.0});
  // The Jacobians of the bounds: log(0.25) twice, at the midpoints.
  const double tol = 1e-14;
  const double lp = v + 2 * std::log(0.25);
  expect_true("readme series: log density",
              std::fabs(r.lp - lp) <= tol * std::fabs(lp));
  // d/du of f at the midpoint: f_x * 0.25 for x in (0, 1), f_y * 0.25 for
  // y in (2, 3); the Jacobian terms have zero derivative there.
  const double fx = 1 / (y - x), fy = -x / (y * (y - x));
  expect_true("readme series: d/dx",
              std::fabs(r.grad[0] - 0.25 * fx) <= tol * std::fabs(fx));
  expect_true("readme series: d/dy",
              std::fabs(r.grad[1] - 0.25 * fy) <= tol * std::fabs(fy));
  near("readme series: write_array", write_array_value(cm, {0.0, 0.0}, "ls"),
       v);
}

// vg computes the value, so its checks run: a reject is the call's error.
void rejects() {
  const std::string model = R"(
functions {
  @grad
  real root(real x) {
    if (x < 0) reject("x must be non-negative, found ", x);
    return with_grad(sqrt(x), 0.5 / sqrt(x));
  }
}
parameters { real theta; }
model { target += root(theta); }
)";
  check("rejects: in domain", run("rejects", model, "{}", {4.0}), 2.0, {0.25});
  const std::string error =
      error_of([&] { (void)run("rejects", model, "{}", {-1.0}); });
  expect_contains("rejects: out of domain", error, "x must be non-negative");
}

// A series in a while loop that carries the value and four partials. Each
// partial runs its own checked function (digamma, lgamma, log1m of
// inv_logit, log1p_exp). The loop condition reads the value only, so the
// trip count is known only when the loop runs.
const char* kSeries = R"(
functions {
  @grad
  real s(real a, real b, real c, real d) {
    real v = 0;
    real da = 0;
    real db = 0;
    real dc = 0;
    real dd = 0;
    real term = 1;
    int k = 0;
    while (k < 40 && term > 1e-14 * (1 + abs(v))) {
      k += 1;
      term *= 0.5;
      v += term * (a + b + c + d);
      da += term * digamma(a + k);
      db += term * lgamma(b + k);
      dc += term * log1m(inv_logit(c) / (k + 1));
      dd += term * log1p_exp(d + k);
    }
    return with_grad(v, da, db, dc, dd);
  }
}
)";

struct SeriesOps {
  int digamma, lgamma, log1m, inv_logit, log1p_exp;
};

SeriesOps series_ops(const ir::Module& m, ir::RegionId body) {
  using ir::UnaryOp;
  return {count_ops(m, body, unary(UnaryOp::Digamma)),
          count_ops(m, body, unary(UnaryOp::Lgamma)),
          count_ops(m, body, unary(UnaryOp::Log1m)),
          count_ops(m, body, unary(UnaryOp::InvLogit)),
          count_ops(m, body, unary(UnaryOp::Log1pExp))};
}

// The value and db of s at (a, b, c, d), as the loop computes them.
std::pair<double, double> series(double a, double b, double c, double d) {
  double v = 0, db = 0, term = 1;
  for (int k = 0; k < 40 && term > 1e-14 * (1 + std::fabs(v));) {
    ++k;
    term *= 0.5;
    v += term * (a + b + c + d);
    db += term * std::lgamma(b + k);
  }
  return {v, db};
}

// With b the only active argument, the gradient program keeps b's lgamma
// and none of the other partials: prune_carried drops their accumulators
// and dead_code their checked ops. write_array evaluates no partial at all.
// With every argument active (the control), all four stay.
void dead_accumulators() {
  const std::string one = std::string(kSeries) + R"(
data { real a; real c; real d; }
parameters { real b; }
model { target += s(a, b, c, d); }
generated quantities { real sv = s(a, b, c, d); }
)";
  const std::string data = R"({"a": 0.5, "c": 0.25, "d": -0.75})";
  CompiledModel cm = compile_source("series_one", one, data);
  {
    const ir::StanLirProgram& p = *cm.program.program;
    const ir::RegionId body = p.module->functions[p.ad.fwdbwd_fn].body;
    const SeriesOps ops = series_ops(*p.module, body);
    expect_true("one active: b's lgamma stays", ops.lgamma >= 1);
    expect_true("one active: no digamma", ops.digamma == 0);
    expect_true("one active: no log1m", ops.log1m == 0);
    expect_true("one active: no inv_logit", ops.inv_logit == 0);
    expect_true("one active: no log1p_exp", ops.log1p_exp == 0);
    expect_true("one active: a While loop",
                count_ops(*p.module, body, kind(ir::OpKind::While)) >= 1);
  }
  {
    cm.write_array->require();
    const ir::StanLirProgram& p = *cm.write_array->program.program;
    const ir::RegionId body = p.module->functions[p.wa_fn].body;
    const SeriesOps ops = series_ops(*p.module, body);
    expect_true(
        "write_array: no partial is evaluated",
        ops.digamma + ops.lgamma + ops.log1m + ops.inv_logit + ops.log1p_exp ==
            0);
  }
  const double b = 1.25;
  const auto [v, db] = series(0.5, b, 0.25, -0.75);
  check("one active", gradient(cm.program, {b}), v, {db});
  near("one active: write_array", write_array_value(cm, {b}, "sv"), v);

  const std::string all = std::string(kSeries) + R"(
parameters { real a; real b; real c; real d; }
model { target += s(a, b, c, d); }
)";
  CompiledModel ca = compile_source("series_all", all, "{}");
  const ir::StanLirProgram& p = *ca.program.program;
  const SeriesOps ops =
      series_ops(*p.module, p.module->functions[p.ad.fwdbwd_fn].body);
  expect_true("all active: every partial stays",
              ops.digamma >= 1 && ops.lgamma >= 1 && ops.log1m >= 1 &&
                  ops.inv_logit >= 1 && ops.log1p_exp >= 1);
  const Run r = gradient(ca.program, {0.5, b, 0.25, -0.75});
  near("all active: value", r.lp, v);
  near("all active: db", r.grad[1], db);
}

// dy = 0 gives a zero adjoint whatever the partial is: 0 * inf and 0 * NaN
// are 0, not NaN. fmax(phi, 0) is 0 at phi = -1, which no pass can know, so
// the CustomVjp's pullback runs with dy = 0. With dy != 0 the non-finite
// partial reaches the gradient. Once as a scalar call and once in a loop of
// 64 trips.
void zero_adjoint() {
  for (const char* partial : {"positive_infinity()", "not_a_number()"}) {
    const std::string fns = std::string(R"(
functions {
  @grad
  real g(real x) { return with_grad(x, )") +
                            partial + R"(); }
}
)";
    const std::string scalar = fns + R"(
parameters { real theta; real phi; }
model { target += g(theta) * fmax(phi, 0); }
)";
    const std::string loop = fns + R"(
data { int N; }
parameters { real theta; real phi; }
model {
  for (i in 1:N) target += g(theta * i) * fmax(phi, 0);
}
)";
    for (const auto& [name, src] :
         {std::pair<std::string, std::string>{"scalar", scalar},
          {"loop", loop}}) {
      const std::string what = std::string(partial) + " " + name;
      CompiledModel cm = compile_source("zero", src, R"({"N": 64})");
      const ir::StanLirProgram& p = *cm.program.program;
      expect_true(what + ": the pullback is in the gradient program",
                  count_ops(*p.module, p.module->functions[p.ad.fwdbwd_fn].body,
                            kind(ir::OpKind::Select)) >= 1);
      const Run zero = gradient(cm.program, {0.5, -1.0});
      expect_true(
          what + ": dy = 0 gives 0, got " + std::to_string(zero.grad[0]),
          zero.grad[0] == 0.0 && !std::signbit(zero.grad[0]));
      const Run active = gradient(cm.program, {0.5, 1.0});
      expect_true(
          what + ": dy = 1 gives the partial",
          std::string(partial) == "positive_infinity()"
              ? active.grad[0] == std::numeric_limits<double>::infinity()
              : std::isnan(active.grad[0]));
    }
  }
}

// The interpreter and the JIT give the same bits on each program.
void engines_match() {
  struct Case {
    std::string name, src, data;
    std::vector<double> q;
  };
  const std::vector<Case> cases = {
      {"square",
       std::string(kSquare) + R"(
data { int N; vector[N] x; }
parameters { real theta; }
model { for (i in 1:N) target += sq(theta * x[i]); }
)",
       R"({"N": 5, "x": [0.5, -1, 1.5, 2, -0.25]})",
       {0.7}},
      {"series",
       std::string(kSeries) + R"(
data { real a; }
parameters { real b; real c; real d; }
model { target += s(a, b, c, d); }
)",
       R"({"a": 0.5})",
       {1.25, 0.25, -0.75}}};
  // The cases after this one run on the engine that ctest chose.
  const SavedEnv saved(
      {"STANLI_DISABLE_JIT", "STANLI_JIT_FORCE", "STANLI_JIT_SYNC"});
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
    expect_true(c.name + ": the first arm ran the interpreter", !r[0].native);
    expect_true(c.name + ": the second arm ran generated code",
                r[1].native || !ir::jit_compiled_in());
    expect_true(c.name + ": engines give the same log density",
                std::memcmp(&r[0].lp, &r[1].lp, sizeof(double)) == 0);
    expect_true(c.name + ": engines give the same gradient",
                r[0].grad.size() == r[1].grad.size() &&
                    std::memcmp(r[0].grad.data(), r[1].grad.data(),
                                r[0].grad.size() * sizeof(double)) == 0);
  }
}

// A @grad function inside a @vjp primal takes no pullback of its own: the
// @vjp pullback gives the derivative.
void inside_vjp() {
  const std::string model = std::string(kSquare) + R"(
functions {
  real h_vjp(real x, real y, real dy) { return dy * 7; }
  @vjp(h_vjp)
  real h(real x) { return sq(x) + 1; }
}
parameters { real theta; }
model { target += h(theta); }
)";
  // Two functions blocks are not Stan: splice h into the first.
  std::string src = model;
  const size_t close = src.find("}\n\nfunctions {");
  if (close != std::string::npos) src.erase(close, 15);
  check("inside @vjp", run("inside_vjp", src, "{}", {0.5}), 1.25, {7});
}

// A @grad partial sum function in reduce_sum takes its partials from vg,
// on the serial path and on the chunked one (a slice of 100000 splits into
// chunks). Each slice of n elements gives n * x^2 with the partial 3 n x,
// so the sum is N x^2 with the gradient 3 N x.
void reduce_sum_reducer() {
  const std::string src = R"(
functions {
  @grad
  real part_lpdf(data array[] real a, int s, int e, real x) {
    return with_grad(size(a) * square(x), size(a) * 3 * x);
  }
}
data { int N; array[N] real a; }
parameters { real x; }
model { target += reduce_sum(part_lpdf, a, 1, x); }
)";
  for (int n : {4, 100000}) {
    std::string data = "{\"N\": " + std::to_string(n) + ", \"a\": [";
    for (int k = 0; k < n; ++k) data += k ? ",0" : "0";
    data += "]}";
    check("reduce_sum N=" + std::to_string(n), run("rs", src, data, {2.0}),
          4.0 * n, {6.0 * n});
  }
  // Chunks of grainsize 1, on a team of four threads, for reduce_sum and
  // reduce_sum_static.
  if (!thread_safe_build()) return;
  CompileOptions chunks;
  chunks.reduce_sum_threads = 4;
  chunks.reduce_sum_min_chunk_ns = 0;
  ReduceExecutionContext team(4);
  const std::string data = R"({"N": 7, "a": [0, 0, 0, 0, 0, 0, 0]})";
  for (const std::string call : {"reduce_sum", "reduce_sum_static"}) {
    std::string model = src;
    model.replace(model.find("reduce_sum("), 10, call);
    CompiledModel cm =
        compile_model(stanc("rs1", model), DataMap::from_json(data), 1, chunks);
    expect_true(call + " grainsize 1: chunked",
                cm.reduce_sum_chunks.size() == 1);
    Executor ex(std::move(cm.program));
    ex.set_reduce_context(&team);
    ex.params_data()[0] = 2.0;
    Run r;
    r.grad.assign(1, 0.0);
    r.lp = ex.gradient(r.grad.data());
    check(call + " grainsize 1, 4 threads", r, 4.0 * 7, {6.0 * 7});
  }
}

// A @grad function that a solver calls directly: as for a @grad call inside
// a solver callback, the solver differentiates vg's value. The partials
// here are 0, so the gradient shows that they were not used. (stanc3 gives
// f the body `return vg(...).1`; the callback now lowers f through
// grad_call, as a direct call does, and must keep this result.)
void solver_callback() {
  const std::string src = R"(
functions {
  @grad
  real ig(real x, real xc, array[] real theta, data array[] real xr,
          data array[] int xi) {
    return with_grad(theta[1] * square(x), 0, 0, {0.0});
  }
}
parameters { real k; }
model { target += integrate_1d(ig, 0, 1, {k}, {0.0}, {0}); }
)";
  const Run r = run("integrand", src, "{}", {1.5});
  expect_true("@grad integrand: log density", std::fabs(r.lp - 0.5) < 1e-12);
  expect_true("@grad integrand: gradient",
              r.grad.size() == 1 && std::fabs(r.grad[0] - 1.0 / 3) < 1e-12);
}

// A rolled loop whose body refuses goes back to its state before the loop
// and unrolls; the @grad values that the refused lowering recorded go with
// it. vector[i] needs the loop unrolled, and N = 0 then lowers nothing, so
// a value id that the rollback kept would name no value.
void loop_rollback() {
  std::string body;
  for (int k = 0; k < 32; ++k) body += "    y = sin(y);\n";
  const std::string src = R"(
functions {
  @grad
  real s(real x) {
    real y = x;
)" + body + R"(    return with_grad(y, 2 * x);
  }
}
data { int N; }
parameters { real x; }
model {
  for (i in 1:N) {
    target += s(x);
    vector[i] v = rep_vector(x, i);
    target += sum(v);
  }
  target += x;
}
)";
  check("loop rollback N=0", run("rollback", src, R"({"N": 0})", {0.5}), 0.5,
        {1});
  // N = 2: 2 s(x) + x + 2x + x, and the gradient 2 * 2x + 4.
  double y = 0.5;
  for (int k = 0; k < 32; ++k) y = std::sin(y);
  check("loop rollback N=2", run("rollback", src, R"({"N": 2})", {0.5}),
        2 * y + 2.0, {6});
}

// Only vg's own ops that compute nothing but unread partials go unpinned.
// An argument that only a partial reads is still evaluated before the
// call, so its domain check runs (inv_Phi(2) rejects). A @grad call inside
// another vg's unread partial is part of that partial, so its check does
// not run.
void unread_partial_scope() {
  const std::string arg = R"(
functions {
  @grad
  real two(real a, real b) { return with_grad(a, 1, b); }
}
data { real d; }
parameters { real x; }
model { target += two(x, inv_Phi(d)); }
)";
  check("argument read by a partial, d = 0.5",
        run("arg", arg, R"({"d": 0.5})", {0.25}), 0.25, {1});
  expect_contains("argument read by a partial, d = 2",
                  error_of([&] { run("arg", arg, R"({"d": 2})", {0.25}); }),
                  "inv_Phi");
  const std::string nested = R"(
functions {
  @grad
  real g(real z) { return with_grad(inv_Phi(z), 1); }
  @grad
  real f(real z) { return with_grad(3, g(z)); }
}
data { real d; }
parameters { real x; }
model { target += x + f(d); }
)";
  check("@grad call in an unread partial",
        run("nested", nested, R"({"d": 2})", {0.25}), 3.25, {1});
}

// @vjp and @grad take one function name: any other form is refused when
// the MIR is read, not ignored.
void malformed_mir() {
  const std::string mir = stanc("malformed", std::string(kSquare) + R"(
parameters { real theta; }
model { target += sq(theta); }
)");
  const auto edit = [&](const std::vector<std::string>& args,
                        const std::string& name) {
    mir::Program program = decode_program(mir);
    for (mir::FunDef& g : program.fun_defs)
      if (g.name == "sq") g.annotations = {{name, args}};
    return portable_writer::write_portable(program);
  };
  for (const std::string name : {"vjp", "grad"}) {
    for (const std::vector<std::string>& args :
         {std::vector<std::string>{}, {"sq_vg", "sq_vg"}}) {
      const std::string error =
          error_of([&] { (void)compile_model(edit(args, name), DataMap{}); });
      expect_contains(
          "@" + name + " with " + std::to_string(args.size()) + " arguments",
          error,
          "@" + name + " takes exactly one function name, found " +
              std::to_string(args.size()) + " arguments");
    }
  }
  const std::string error = error_of(
      [&] { (void)compile_model(edit({"absent"}, "grad"), DataMap{}); });
  expect_contains("missing @grad function", error,
                  "sq: no definition of its @grad function absent");
}

// Early return without with_grad (e.g. `return negative_infinity();`) gives
// valid zero partials for scalar and dynamically sized container parameters,
// including empty arrays.
void early_return_guard() {
  const std::string src = R"(
functions {
  @grad
  real guarded(real x, vector v, row_vector rv, matrix m,
               array[] real a, array[] vector av) {
    if (x <= 0) return negative_infinity();
    return with_grad(log(x) + 2 * sum(v) + 3 * sum(rv) + 4 * sum(m) + 5 * sum(a),
                     10.0 / x,
                     rep_vector(2.0, rows(v)),
                     rep_row_vector(3.0, cols(rv)),
                     rep_matrix(4.0, rows(m), cols(m)),
                     rep_array(5.0, size(a)),
                     rep_array(rep_vector(0.0, size(av) > 0 ? rows(av[1]) : 0),
                               size(av)));
  }
}
data { int K; int M; }
parameters {
  real x;
  vector[2] v;
  row_vector[2] rv;
  matrix[2, 2] m;
  array[K] real a;
  array[M] vector[2] av;
}
model {
  target += guarded(x, v, rv, m, a, av);
}
)";
  // In-support with non-empty arrays
  {
    const std::vector<double> q = {2.0, 0.1,  0.2, 0.3,  0.4, 1.0, -1.0,
                                   0.5, -0.5, 0.2, -0.2, 0.0, 0.0};
    const double lp = std::log(2.0) + 2 * 0.3 + 3 * 0.7 + 4 * 0.0 + 5 * 0.0;
    const std::vector<double> want = {5.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0,
                                      4.0, 4.0, 5.0, 5.0, 0.0, 0.0};
    check("early_return_guard: in support",
          run("guarded_in", src, R"({"K": 2, "M": 1})", q), lp, want);
  }
  // Out-of-support with empty array[] vector
  {
    const std::vector<double> q = {-1.0, 0.1, 0.2, 0.3, 0.4,
                                   1.0,  2.0, 3.0, 4.0};
    const Run r = run("guarded_empty", src, R"({"K": 0, "M": 0})", q);
    expect_true("early_return_guard: out of support returns -inf",
                r.lp == -std::numeric_limits<double>::infinity());
    for (double g : r.grad)
      expect_true("early_return_guard: zero grad on early return", g == 0.0);
  }
  // Out-of-support with non-empty array[] vector (exercises element-wise zero
  // loop)
  {
    const std::vector<double> q = {-1.0, 0.1, 0.2,  0.3, 0.4, 1.0, 2.0, 3.0,
                                   4.0,  0.5, -0.5, 1.0, 2.0, 3.0, 4.0};
    const Run r = run("guarded_nonempty_early", src, R"({"K": 2, "M": 2})", q);
    expect_true("early_return_guard: non-empty out of support returns -inf",
                r.lp == -std::numeric_limits<double>::infinity());
    for (double g : r.grad)
      expect_true("early_return_guard: non-empty zero grad on early return",
                  g == 0.0);
  }
}

// A `@grad` density calling `normal_lupdf` inside its body preserves
// normalized (`_lpdf`) vs unnormalized (`_lupdf` / `~`) propto behavior for
// both parameter and data arguments, in both interpreter and Native JIT.
void density_propto() {
  const std::string fns = R"(
functions {
  @grad
  real my_norm_lpdf(real x) {
    return with_grad(normal_lupdf(x | 0, 1), -x);
  }
}
)";
  const double kLog2PiHalf = 0.5 * std::log(2.0 * std::acos(-1.0));
  const double x = 1.5;
  const double xd = 0.5;
  const std::string data = R"({"xd": 0.5})";
  const SavedEnv saved(
      {"STANLI_DISABLE_JIT", "STANLI_JIT_FORCE", "STANLI_JIT_SYNC"});
  for (int jit = 0; jit < 2; ++jit) {
    if (jit) {
      test_unsetenv("STANLI_DISABLE_JIT");
      test_setenv("STANLI_JIT_FORCE", "1");
      test_setenv("STANLI_JIT_SYNC", "1");
    } else {
      test_unsetenv("STANLI_JIT_FORCE");
      test_setenv("STANLI_DISABLE_JIT", "1");
    }
    const std::string tag = jit ? "jit" : "interp";
    const std::string lpdf_param = fns + R"(
data { real xd; }
parameters { real x; }
model { target += my_norm_lpdf(x); }
)";
    const std::string lpdf_data = fns + R"(
data { real xd; }
parameters { real x; }
model { target += my_norm_lpdf(xd); }
)";
    const std::string lupdf_param = fns + R"(
data { real xd; }
parameters { real x; }
model { target += my_norm_lupdf(x); }
)";
    const std::string lupdf_data = fns + R"(
data { real xd; }
parameters { real x; }
model { target += my_norm_lupdf(xd); }
)";
    const std::string tilde_param = fns + R"(
data { real xd; }
parameters { real x; }
model { x ~ my_norm(); }
)";
    check("density_propto " + tag + " lpdf(param)",
          run("dp_lp", lpdf_param, data, {x}), -kLog2PiHalf - 0.5 * x * x,
          {-x});
    check("density_propto " + tag + " lpdf(data)",
          run("dp_ld", lpdf_data, data, {x}), -kLog2PiHalf - 0.5 * xd * xd,
          {0.0});
    check("density_propto " + tag + " lupdf(param)",
          run("dp_up", lupdf_param, data, {x}), -0.5 * x * x, {-x});
    check("density_propto " + tag + " lupdf(data)",
          run("dp_ud", lupdf_data, data, {x}), 0.0, {0.0});
    check("density_propto " + tag + " tilde(param)",
          run("dp_tp", tilde_param, data, {x}), -0.5 * x * x, {-x});
  }
}

// Overloaded @grad functions get distinct helper names, and `with_grad` is a
// normal identifier/function name outside `@grad`.
void overloaded_and_outside_with_grad() {
  const std::string src = R"(
functions {
  real with_grad(real a, real b) { return a - b; }
  @grad
  real ov(real x) { return with_grad(x * x, 3 * x); }
  @grad
  real ov(real x, real y) { return with_grad(x * y, 5 * y, 7 * x); }
}
parameters { real x; real y; }
model {
  target += with_grad(x, y) + ov(x) + ov(x, y);
  {
    real with_grad = 1.5;
    target += with_grad;
  }
}
)";
  const double x = 2.0, y = 3.0;
  const double lp = (x - y) + 1.5 + x * x + x * y;
  check("overloaded and outside with_grad", run("ov_wg", src, "{}", {x, y}), lp,
        {1.0 + 3 * x + 5 * y, -1.0 + 7 * x});
}

// Retired `@grad(vg)` syntax and invalid `with_grad` uses are rejected cleanly.
void reject_invalid_syntax() {
  const auto expect_fail = [](const std::string& name, const std::string& src,
                              const std::string& want) {
    const StancResult r = embedded_stanc_compile(
        src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
    expect_true(name + ": should fail to compile", !r.mir.has_value());
    expect_contains(name, r.error, want);
  };
  expect_fail("old @grad(vg)", R"(
functions {
  tuple(real, real) f_vg(real x) { return (x, 1); }
  @grad(f_vg)
  real f(real x);
}
)",
              "takes no arguments");
  expect_fail("bodyless @grad", R"(
functions {
  @grad
  real f(real x);
}
)",
              "must have a body");
  expect_fail("with_grad outside return", R"(
functions {
  @grad
  real f(real x) {
    real z = with_grad(x, 1);
    return with_grad(z, 1);
  }
}
)",
              "can only appear directly as the expression of a \"return\"");
  expect_fail("wrong with_grad arity", R"(
functions {
  @grad
  real f(real x, real y) { return with_grad(x + y, 1); }
}
)",
              "expects 3 arguments");
  expect_fail("missing with_grad", R"(
functions {
  @grad
  real f(real x) { return x * x; }
}
)",
              "must contain at least one");

  // Differing outer extents before a zero dimension (array[2, 0] vs
  // array[3, 0]) are observable via size() and must still be refused rather
  // than reconciled as equal empty arrays.
  {
    const char* kMismatchedOuterEmpty = R"(
functions {
  tuple(real, array[,] real) f(real x) {
    array[2, 0] real a;
    array[3, 0] real b;
    if (x < 0) return (x, a);
    return (x, b);
  }
}
parameters { real x; }
model { target += size(f(x).2); }
)";
    const std::string err = error_of([&]() {
      (void)compile_source("mismatched_outer_empty", kMismatchedOuterEmpty,
                           "{}");
    });
    expect_contains("mismatched outer empty dims refused", err,
                    "different types");
  }
}

}  // namespace

int main() {
  const std::vector<void (*)()> cases = {scalar,
                                         arguments,
                                         density,
                                         readme_series,
                                         rejects,
                                         dead_accumulators,
                                         zero_adjoint,
                                         engines_match,
                                         inside_vjp,
                                         malformed_mir,
                                         reduce_sum_reducer,
                                         solver_callback,
                                         loop_rollback,
                                         unread_partial_scope,
                                         early_return_guard,
                                         density_propto,
                                         overloaded_and_outside_with_grad,
                                         reject_invalid_syntax};
  for (auto c : cases) {
    try {
      c();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: %s\n", e.what());
      ++failures;
    }
  }
  return finish("test_grad_annotation");
}
