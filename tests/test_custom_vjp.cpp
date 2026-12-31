// @vjp(g) on a user function f: the gradient comes from g, not from f's
// body. Each model below compiles through the embedded stanc3, and each
// pullback differs from the true derivative on purpose (most return twice
// it), so a gradient that matches the pullback shows that g ran and f's
// body was not differentiated. The log density is always f's.
//
// ctest runs this file with the interpreter (test_custom_vjp) and with
// every program on the JIT (test_custom_vjp_jit), both with
// STANLI_VERIFY_IR=1. The log density gradient is a joint Fwd/Bwd
// function; reduce_sum's partial sums take the split Fwd and Bwd.

#include "expect.hpp"
#include "env_helpers.hpp"
#include "portable_mir_writer.hpp"

#include <stanli/compile.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/rhs_arg.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_ad.hpp>
#include <stanli/stanlir_builder.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/threading.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace stanli;

namespace {

struct Run {
  double lp = 0;
  std::vector<double> grad;
  // In the joint gradient function: For loops, and tape pops and reads
  // (the reverse sweep of a loop reading the values that it saved).
  int loops = 0, pops = 0;
  // Whether the first gradient ran generated code.
  bool native = false;
};

int count_ops(const ir::Module& m, ir::RegionId r,
              std::initializer_list<ir::OpKind> kinds) {
  int n = 0;
  for (ir::OpId oi : m.region(r).ops) {
    const ir::Op op = m.op(oi);
    for (ir::OpKind k : kinds) n += op.kind == k;
    for (int k = 0; k < op.n_regions; ++k)
      n += count_ops(m, op.region_id(k), kinds);
  }
  return n;
}

// The MIR for src. stanc3 gives no warning, or only ones that contain
// `warning`.
std::string stanc(const std::string& name, const std::string& src,
                  int flags = 0, const std::string& warning = {}) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, flags);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name.c_str(), r.error.c_str());
    throw std::runtime_error(name + " did not compile");
  }
  bool expected = true;
  for (const auto& w : r.warnings)
    expected =
        expected && !warning.empty() && w.find(warning) != std::string::npos;
  expect_true(name + ": stanc3 gave no unexpected warning", expected);
  return *r.mir;
}

CompiledModel compile_source(const std::string& name, const std::string& src,
                             const std::string& data_json, int flags = 0,
                             const CompileOptions& options = {}) {
  return compile_model(stanc(name, src, flags), DataMap::from_json(data_json),
                       1, options);
}

// The message of the error that `compile` throws, or empty.
template <class F>
std::string error_of(F compile) {
  try {
    compile();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

void expect_refused(const std::string& what, const std::string& error,
                    const std::string& want) {
  expect_true(what + ": refused with '" + want + "', got '" + error + "'",
              error.find(want) != std::string::npos);
}

Run run(const std::string& name, const std::string& src,
        const std::string& data_json, const std::vector<double>& q,
        int flags = 0, const CompileOptions& options = {},
        size_t reduce_sums = 0, ReduceExecutionContext* team = nullptr) {
  CompiledModel cm = compile_source(name, src, data_json, flags, options);
  Run r;
  const ir::StanLirProgram& p = *cm.program.program;
  if (p.ad.fwdbwd_fn != ir::kNone) {
    const ir::RegionId body = p.module->functions[p.ad.fwdbwd_fn].body;
    r.loops = count_ops(*p.module, body, {ir::OpKind::For});
    r.pops = count_ops(*p.module, body,
                       {ir::OpKind::TapePopF64, ir::OpKind::TapeReadF64});
  }
  expect_true(name + ": " + std::to_string(reduce_sums) +
                  " reduce_sum over chunk programs",
              cm.reduce_sum_chunks.size() == reduce_sums);
  Executor ex(std::move(cm.program));
  if (ex.n_params() != (int64_t)q.size())
    throw std::runtime_error(name + ": " + std::to_string(ex.n_params()) +
                             " parameters");
  ex.set_reduce_context(team);
  // A copy that takes only the gradient at another point.
  Executor fresh(ex);
  fresh.set_reduce_context(team);
  for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
  r.grad.assign(q.size(), 0.0);
  r.lp = ex.gradient(r.grad.data());
  r.native = ex.runs_native();
  // Gradients at another point and then at q again, on the same executor,
  // give the same bits as a first gradient at each: nothing that one
  // gradient's pullback computed is reused by the next.
  const auto same = [&](double lp_a, const std::vector<double>& a, double lp_b,
                        const std::vector<double>& b) {
    return std::memcmp(&lp_a, &lp_b, sizeof(double)) == 0 &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
  };
  std::vector<double> other(q.size()), first_other(q.size()), again(q.size());
  for (size_t k = 0; k < q.size(); ++k) {
    ex.params_data()[k] = q[k] + 0.375;
    fresh.params_data()[k] = q[k] + 0.375;
  }
  const double lp_other = ex.gradient(other.data());
  const double lp_first_other = fresh.gradient(first_other.data());
  expect_true(name + ": a second gradient, at another point, as a first",
              same(lp_other, other, lp_first_other, first_other));
  for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
  const double lp_again = ex.gradient(again.data());
  expect_true(name + ": the same gradient after one at another point",
              same(lp_again, again, r.lp, r.grad));
  return r;
}

// Sums in the models may associate differently from these references.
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

// A model whose functions block holds f, f_vjp and `more`.
std::string with_f(const std::string& more, const std::string& rest) {
  return R"(
functions {
  real f_vjp(real x, real y, real dy) { return dy * 3 * x; }
  @vjp(f_vjp)
  real f(real x) { return x * x; }
)" + more +
         "}\n" + rest;
}

// f(x) = x^2 with the pullback 3x: the gradient is 3x, where the control
// model, the same f without @vjp, has 2x. --model-only keeps f_vjp, which
// no body calls.
void scalar() {
  // write_array runs the primal alone.
  const std::string model = with_f("", R"(
parameters { real theta; }
model { target += f(theta); }
generated quantities { real ft = f(theta); }
)");
  const std::string control = R"(
functions { real f(real x) { return x * x; } }
parameters { real theta; }
model { target += f(theta); }
)";
  for (double t : {-1.25, 0.5, 2.0}) {
    check("scalar", run("scalar", model, "{}", {t}), t * t, {3 * t});
    check("scalar --model-only",
          run("scalar_model_only", model, "{}", {t}, kStancModelOnly), t * t,
          {3 * t});
    check("control", run("control", control, "{}", {t}), t * t, {2 * t});
  }

  // One executor, gradients at several points: each takes the pullback at
  // its own point. write_array gives ft = f(theta), the primal's value.
  CompiledModel cm = compile_source("scalar", model, "{}");
  expect_true("scalar: write_array compiled",
              cm.write_array && !cm.write_array->truncated);
  const std::vector<std::string> names =
      cm.write_array ? CompiledModel::csv_names(cm.write_array->columns)
                     : std::vector<std::string>{};
  std::optional<Executor> wa;
  if (cm.write_array) wa.emplace(cm.write_array->program);
  Executor ex(std::move(cm.program));
  for (double t : {0.5, -1.25, 2.0, 0.5}) {
    ex.params_data()[0] = t;
    double g = 0;
    const double lp = ex.gradient(&g);
    const std::string at = "scalar at " + std::to_string(t);
    near(at + ": log density", lp, t * t);
    near(at + ": gradient", g, 3 * t);
    if (!wa) continue;
    wa->params_data()[0] = t;
    wa->run_forward_only();
    std::vector<double> row;
    for (const auto& c : cm.write_array->columns) {
      const double* p = wa->value_ptr(c.slot);
      row.insert(row.end(), p, p + c.len);
    }
    const auto it = std::find(names.begin(), names.end(), "ft");
    expect_true(at + ": write_array has ft",
                it != names.end() && row.size() == names.size());
    if (it != names.end() && row.size() == names.size())
      near(at + ": write_array ft", row[(size_t)(it - names.begin())], t * t);
  }
}

// f in a loop over data, in branches on the parameter, inside another
// function, and with a data argument (no derivative, so no pullback).
void nested() {
  const std::string loop = with_f("", R"(
data { int N; vector[N] x; }
parameters { real theta; }
model { for (i in 1:N) target += f(theta * x[i]); }
)");
  // Enough trips that the loop stays rolled: the reverse sweep pops the
  // values that the pullback captures.
  std::vector<double> xs;
  for (int i = 0; i < 64; ++i) xs.push_back(0.125 * (i % 17) - 1.0);
  std::string data = "{\"N\": 64, \"x\": [";
  for (size_t i = 0; i < xs.size(); ++i)
    data += (i ? ", " : "") + std::to_string(xs[i]);
  data += "]}";
  const double t = 0.7;
  double lp = 0, g = 0;
  for (double x : xs) {
    lp += (t * x) * (t * x);
    g += 3 * (t * x) * x;
  }
  const Run looped = run("loop", loop, data, {t});
  check("loop", looped, lp, {g});
  expect_true("loop: rolled", looped.loops > 0);

  const std::string branch = with_f("", R"(
parameters { real theta; }
model {
  if (theta > 0) target += f(theta);
  else target += 2 * f(theta - 1);
}
)");
  check("branch then", run("branch", branch, "{}", {1.5}), 2.25, {4.5});
  check("branch else", run("branch", branch, "{}", {-0.5}), 2 * 2.25,
        {2 * 3 * -1.5});

  const std::string inner =
      with_f("  real outer(real x) { return f(x) + x; }\n", R"(
parameters { real theta; }
model { target += outer(theta); }
)");
  check("inside a function", run("inner", inner, "{}", {1.5}), 2.25 + 1.5,
        {4.5 + 1});

  const std::string inactive = with_f("", R"(
data { real c; }
parameters { real theta; }
model { target += f(c) + f(theta); }
)");
  check("inactive call", run("inactive", inactive, "{\"c\": 3}", {0.5}),
        9 + 0.25, {1.5});
}

// An int actual of a real formal, and an int array for a real array: the
// adjoint input is the actual cast to real.
void int_actuals() {
  const std::string model = R"(
functions {
  tuple(real, real) k_vjp(real a, real b, real y, real dy) {
    return (2 * dy * b, 2 * dy * a);
  }
  @vjp(k_vjp)
  real k(real a, real b) { return a * b; }
  tuple(array[] real, real) r_vjp(array[] real xs, real t, real y, real dy) {
    return (rep_array(2 * dy * t, size(xs)), 2 * dy * sum(xs));
  }
  @vjp(r_vjp)
  real r(array[] real xs, real t) { return t * sum(xs); }
}
data { int n; array[2] int nd; }
parameters { real theta; }
model { target += k(2, theta) + k(n, theta) + r(nd, theta); }
)";
  const double t = 0.3;
  check("int actuals", run("ints", model, R"({"n": 3, "nd": [1, 2]})", {t}),
        8 * t, {2 * 2 + 2 * 3 + 2 * 3});
}

// A value that each trip carries to the next, in a for loop and in a while
// loop: the reverse sweep pops the values that the pullback captures. The
// same recurrence in reduce_sum_static's chunks takes the split sweeps.
void recurrence() {
  const std::string fns = R"(
functions {
  real w_vjp(real x, real y, real dy) { return 2 * dy * cos(x); }
  @vjp(w_vjp)
  real w(real x) { return sin(x); }
  real chain(array[] real xs, int start, int end, real theta) {
    real s = theta;
    for (i in 1:size(xs)) s = w(0.9 * s + xs[i]);
    return s;
  }
}
data { int N; array[N] real x; }
parameters { real theta; }
)";
  std::vector<double> xs;
  for (int i = 0; i < 64; ++i) xs.push_back(0.0625 * (i % 23) - 0.5);
  std::string data = "{\"N\": 64, \"x\": [";
  for (size_t i = 0; i < xs.size(); ++i)
    data += (i ? ", " : "") + std::to_string(xs[i]);
  data += "]}";
  // The value and the derivative under the pullback, from theta over
  // xs[lo, hi).
  const auto chain = [&](double t, size_t lo, size_t hi, double* d) {
    double s = t;
    *d = 1;
    for (size_t i = lo; i < hi; ++i) {
      const double u = 0.9 * s + std::stod(std::to_string(xs[i]));
      *d *= 2 * std::cos(u) * 0.9;
      s = std::sin(u);
    }
    return s;
  };
  const double t = 0.4;
  double d = 0;
  const double s = chain(t, 0, xs.size(), &d);
  const Run looped = run("recurrence for", fns + R"(
model {
  real s = theta;
  for (i in 1:N) s = w(0.9 * s + x[i]);
  target += s;
}
)",
                         data, {t});
  check("recurrence for", looped, s, {d});
  expect_true("recurrence for: rolled, with tape pops",
              looped.loops > 0 && looped.pops > 0);
  const Run whiled = run("recurrence while", fns + R"(
model {
  real s = theta;
  int i = 1;
  // s is a sine, so the second test always holds; it keeps the loop a
  // run-time while, which a known trip count would unroll.
  while (i <= N && s > -2) {
    s = w(0.9 * s + x[i]);
    i += 1;
  }
  target += s;
}
)",
                         data, {t});
  check("recurrence while", whiled, s, {d});
  expect_true("recurrence while: tape pops", whiled.pops > 0);

  CompileOptions chunks;
  chunks.reduce_sum_threads = 2;
  chunks.reduce_sum_min_chunk_ns = 0;
  double d1 = 0, d2 = 0;
  const double s1 = chain(t, 0, 32, &d1), s2 = chain(t, 32, 64, &d2);
  check("recurrence reduce_sum_static",
        run("recurrence chunks", fns + R"(
model { target += reduce_sum_static(chain, x, 32, theta); }
)",
            data, {t}, 0, chunks, 1),
        s1 + s2, {d1 + d2});
}

// Two arguments and a tuple of two reals: the pullback returns a tuple.
// Using only one component gives the other a zero adjoint.
void tuple_real_real() {
  const std::string fns = R"(
functions {
  tuple(real, real) g_vjp(real a, real b, tuple(real, real) y,
                          tuple(real, real) dy) {
    return (2 * (dy.1 * b + dy.2), 2 * (dy.1 * a + dy.2));
  }
  @vjp(g_vjp)
  tuple(real, real) g(real a, real b) { return (a * b, a + b); }
}
parameters { real a; real b; }
)";
  const double a = 0.75, b = -1.5;
  check("tuple(real, real)",
        run("tuple2", fns + R"(
model {
  tuple(real, real) t = g(a, b);
  target += t.1 + 5 * t.2;
}
)",
            "{}", {a, b}),
        a * b + 5 * (a + b), {2 * (b + 5), 2 * (a + 5)});
  check("tuple(real, real), one component used",
        run("tuple2_one", fns + R"(
model {
  tuple(real, real) t = g(a, b);
  target += t.1;
}
)",
            "{}", {a, b}),
        a * b, {2 * b, 2 * a});
}

// A real and a vector in, a real and a vector out.
void tuple_real_vector() {
  const std::string model = R"(
functions {
  tuple(real, vector) h_vjp(real s, vector v, tuple(real, vector) y,
                            tuple(real, vector) dy) {
    return (2 * (dy.1 * sum(v) + dot_product(dy.2, v)),
            2 * (dy.1 * s + s * dy.2));
  }
  @vjp(h_vjp)
  tuple(real, vector) h(real s, vector v) { return (s * sum(v), s * v); }
}
data { vector[3] w; }
parameters { real s; vector[3] v; }
model {
  tuple(real, vector[3]) t = h(s, v);
  target += t.1 + dot_product(w, t.2);
}
)";
  const double s = 1.25;
  const std::vector<double> v = {0.5, -2.0, 1.5}, w = {1.0, 3.0, -0.5};
  double sum_v = 0, wv = 0;
  for (int i = 0; i < 3; ++i) {
    sum_v += v[i];
    wv += w[i] * v[i];
  }
  std::vector<double> g = {2 * (sum_v + wv)};
  for (int i = 0; i < 3; ++i) g.push_back(2 * (s + s * w[i]));
  check("tuple(real, vector)",
        run("tuple_vec", model, "{\"w\": [1.0, 3.0, -0.5]}",
            {s, v[0], v[1], v[2]}),
        s * sum_v + s * wv, g);
}

// data arguments take no adjoint: the pullback returns one per other
// argument. A call with only data actuals has no pullback.
void mixed_data() {
  const std::string model = R"(
functions {
  tuple(real, vector) m_vjp(real c, real x, vector d, vector y, real r,
                            real dr) {
    return (2 * dr * c, 2 * dr * d);
  }
  @vjp(m_vjp)
  real m(data real c, real x, data vector d, vector y) {
    return c * x + dot_product(d, y);
  }
}
data { real c; vector[2] d; real xd; vector[2] yd; }
parameters { real x; vector[2] y; }
model { target += m(c, x, d, y) + m(c, xd, d, yd); }
)";
  const double c = 1.5, x = -0.5;
  const std::vector<double> d = {2.0, -1.0}, y = {0.25, 0.75}, yd = {1.0, 2.0};
  const double xd = 4.0;
  const double lp =
      c * x + d[0] * y[0] + d[1] * y[1] + c * xd + d[0] * yd[0] + d[1] * yd[1];
  check("data arguments",
        run("mixed", model,
            R"({"c": 1.5, "d": [2.0, -1.0], "xd": 4.0, "yd": [1.0, 2.0]})",
            {x, y[0], y[1]}),
        lp, {2 * c, 2 * d[0], 2 * d[1]});
}

// A matrix argument, and a vector result whose pullback reads the primal
// result y.
void containers() {
  const std::string model = R"(
functions {
  matrix q_vjp(matrix A, real y, real dy) { return 4 * dy * A; }
  @vjp(q_vjp)
  real q(matrix A) { return sum(A .* A); }
  vector e_vjp(vector v, vector y, vector dy) { return 2 * (dy .* y); }
  @vjp(e_vjp)
  vector e(vector v) { return exp(v); }
}
parameters { matrix[2, 2] A; vector[3] v; }
model { target += q(A) + sum(e(v)); }
)";
  const std::vector<double> A = {0.5, -1.0, 1.5, 2.0}, v = {0.1, -0.4, 0.9};
  double lp = 0;
  std::vector<double> g;
  for (double a : A) {
    lp += a * a;
    g.push_back(4 * a);
  }
  for (double x : v) {
    lp += std::exp(x);
    g.push_back(2 * std::exp(x));
  }
  check("matrix and vector",
        run("containers", model, "{}",
            {A[0], A[1], A[2], A[3], v[0], v[1], v[2]}),
        lp, g);
}

// One name for the pullbacks of two overloads of p; and two functions
// with the same body and different pullbacks, which must stay apart.
void overloads_and_same_body() {
  const std::string model = R"(
functions {
  real ov(real x, real y, real dy) { return 2 * dy * x; }
  vector ov(vector v, real y, real dy) { return 3 * dy * v; }
  @vjp(ov)
  real p(real x) { return x * x; }
  @vjp(ov)
  real p(vector v) { return dot_self(v); }
  real a_vjp(real x, real y, real dy) { return 3 * dy * x; }
  real b_vjp(real x, real y, real dy) { return 5 * dy * x; }
  @vjp(a_vjp)
  real a(real x) { return x * x; }
  @vjp(b_vjp)
  real b(real x) { return x * x; }
}
parameters { real t; vector[2] v; }
model { target += p(t) + p(v) + a(t) + b(t); }
)";
  const double t = 0.8;
  const std::vector<double> v = {1.5, -0.5};
  const double vv = v[0] * v[0] + v[1] * v[1];
  check("overloads, same bodies",
        run("overloads", model, "{}", {t, v[0], v[1]}), 3 * t * t + vv,
        {2 * t + 3 * t + 5 * t, 3 * v[0], 3 * v[1]});
}

// An _lpdf: target += and ~ both use the pullback; with ~ the constant
// term drops out of the density, not out of the derivative.
void density() {
  const std::string model = R"(
functions {
  real foo_vjp(real y, real mu, real r, real dr) { return 2 * dr * (y - mu); }
  @vjp(foo_vjp)
  real foo_lpdf(data real y, real mu) { return -0.5 * square(y - mu) - 1; }
}
data { real y; }
parameters { real mu; }
model { target += foo_lpdf(y | mu); y ~ foo(mu); }
)";
  const double y = 1.0, mu = 0.25;
  const double lp1 = -0.5 * (y - mu) * (y - mu) - 1;
  const Run r = run("density", model, "{\"y\": 1.0}", {mu});
  near("density: gradient", r.grad.at(0), 2 * 2 * (y - mu));
  // `~` may drop the -1, which does not depend on mu.
  expect_true("density: log density",
              std::fabs(r.lp - 2 * lp1) < 1e-13 ||
                  std::fabs(r.lp - (2 * lp1 + 1)) < 1e-13);
}

// reduce_sum's chunks are programs of their own, with split Fwd and Bwd
// sweeps.
void partial_sums() {
  const std::string model = with_f(R"(
  real partial(array[] real xs, int start, int end, real theta) {
    real s = 0;
    for (i in 1:size(xs)) s += f(theta * xs[i]);
    return s;
  }
)",
                                   R"(
data { int N; array[N] real x; }
parameters { real theta; }
model { target += reduce_sum(partial, x, 2, theta); }
)");
  const std::vector<double> xs = {0.5, -1.0, 2.0, 0.25, 1.5, -0.75};
  const double t = -0.6;
  double lp = 0, g = 0;
  for (double x : xs) {
    lp += (t * x) * (t * x);
    g += 3 * (t * x) * x;
  }
  CompileOptions chunks;
  chunks.reduce_sum_threads = 2;
  chunks.reduce_sum_min_chunk_ns = 0;
  check("reduce_sum",
        run("partial", model,
            R"({"N": 6, "x": [0.5, -1.0, 2.0, 0.25, 1.5, -0.75]})", {t}, 0,
            chunks, 1),
        lp, {g});

  // The call at the top level of the partial sum, outside any loop: each of
  // the three chunks adds size(xs) * f(theta).
  const std::string top = with_f(R"(
  real partial(array[] real xs, int start, int end, real theta) {
    return size(xs) * f(theta);
  }
)",
                                 R"(
data { int N; array[N] real x; }
parameters { real theta; }
model { target += reduce_sum(partial, x, 2, theta); }
)");
  check("reduce_sum, top level",
        run("partial_top", top,
            R"({"N": 6, "x": [0.5, -1.0, 2.0, 0.25, 1.5, -0.75]})", {t}, 0,
            chunks, 1),
        6 * t * t, {6 * 3 * t});
}

// A @vjp function that a higher-order call names takes its pullback there,
// as at a direct call: reduce_sum's and reduce_sum_static's partial sum and
// map_rect's job. Each pullback differs from the true derivative, and from
// the pullbacks nested in it, so the gradient shows which one ran.
//
// part's pullback is 3 theta sum(k x_k) over the slice's global indices k;
// the true derivative is 2 theta sum(k x_k).
const char* kPart = R"(
  real part_vjp(data array[] real xs, int s, int e, real theta, real y,
                real dy) {
    real g = 0;
    for (i in 1:size(xs)) g += (s + i - 1) * xs[i];
    return dy * 3 * theta * g;
  }
  @vjp(part_vjp)
  real part(data array[] real xs, int s, int e, real theta) {
    real v = 0;
    for (i in 1:size(xs)) v += (s + i - 1) * xs[i];
    return square(theta) * v;
  }
)";

// N = 7 values of x, and sum(k x_k) over them.
const char* kSevenData = R"({"N": 7, "x": [0.5, -1, 2, 0.25, 1.5, -0.75, 1]})";
double seven_weighted() {
  const double xs[] = {0.5, -1, 2, 0.25, 1.5, -0.75, 1};
  double v = 0;
  for (int k = 0; k < 7; ++k) v += (k + 1) * xs[k];
  return v;
}

// The serial path (one call over the whole slice), and chunks of grainsize
// 1 run on a team of four threads and on the calling thread alone, which
// give the same bits.
void higher_order_reduce_sum() {
  const double v = seven_weighted(), t = 0.6;
  CompileOptions chunks;
  chunks.reduce_sum_threads = 4;
  chunks.reduce_sum_min_chunk_ns = 0;
  std::optional<ReduceExecutionContext> team;
  if (thread_safe_build()) team.emplace(4);
  for (const std::string call : {"reduce_sum", "reduce_sum_static"}) {
    const std::string model = "functions {" + std::string(kPart) + "}\n" +
                              R"(
data { int N; array[N] real x; }
parameters { real theta; }
model { target += )" + call + R"((part, x, 1, theta); }
)";
    check(call + " serial", run(call, model, kSevenData, {t}), t * t * v,
          {3 * t * v});
    if (!thread_safe_build()) continue;
    const Run threaded = run(call, model, kSevenData, {t}, 0, chunks, 1,
                             team ? &*team : nullptr);
    check(call + " grainsize 1, 4 threads", threaded, t * t * v, {3 * t * v});
    const Run alone = run(call, model, kSevenData, {t}, 0, chunks, 1);
    expect_true(call + ": a team and the calling thread give the same bits",
                std::memcmp(&threaded.lp, &alone.lp, sizeof(double)) == 0 &&
                    std::memcmp(threaded.grad.data(), alone.grad.data(),
                                sizeof(double)) == 0);
  }

  // A sliced parameter: the pullback returns the adjoint of each element
  // of the chunk's slice, 3 k z_k (the true one is 2 k z_k).
  const std::string sliced = R"(
functions {
  array[] real sq_vjp(array[] real zs, int s, int e, real y, real dy) {
    array[size(zs)] real g;
    for (i in 1:size(zs)) g[i] = dy * 3 * (s + i - 1) * zs[i];
    return g;
  }
  @vjp(sq_vjp)
  real sq(array[] real zs, int s, int e) {
    real v = 0;
    for (i in 1:size(zs)) v += (s + i - 1) * square(zs[i]);
    return v;
  }
}
parameters { array[5] real z; }
model { target += reduce_sum(sq, z, 1); }
)";
  const std::vector<double> z = {0.5, -1, 0.25, 2, -0.125};
  double lp = 0;
  std::vector<double> g;
  for (size_t k = 0; k < z.size(); ++k) {
    lp += double(k + 1) * z[k] * z[k];
    g.push_back(3 * double(k + 1) * z[k]);
  }
  check("sliced parameter serial", run("sliced", sliced, "{}", z), lp, g);
  if (thread_safe_build())
    check("sliced parameter grainsize 1, 4 threads",
          run("sliced", sliced, "{}", z, 0, chunks, 1, &*team), lp, g);
}

// Nested calls. The partial sum's pullback stands for its whole primal, so
// a @vjp call inside the primal (f, pullback 3x) takes none of its own; a
// reduce_sum inside another @vjp primal takes that primal's pullback; and a
// plain function between the model and the reduce_sum changes nothing.
void higher_order_nested() {
  const double v = seven_weighted(), t = 0.6;
  // f(theta) = theta^2, so outer_part's value is part's; its pullback is
  // 5 theta sum(k x_k), where f's pullback would give 3 and f's body 2.
  const std::string outer_part = with_f(R"(
  real op_vjp(data array[] real xs, int s, int e, real theta, real y,
              real dy) {
    real g = 0;
    for (i in 1:size(xs)) g += (s + i - 1) * xs[i];
    return dy * 5 * theta * g;
  }
  @vjp(op_vjp)
  real outer_part(data array[] real xs, int s, int e, real theta) {
    real v = 0;
    for (i in 1:size(xs)) v += (s + i - 1) * xs[i];
    return f(theta) * v;
  }
)",
                                        R"(
data { int N; array[N] real x; }
parameters { real theta; }
model { target += reduce_sum(outer_part, x, 1, theta); }
)");
  CompileOptions chunks;
  chunks.reduce_sum_threads = 4;
  chunks.reduce_sum_min_chunk_ns = 0;
  std::optional<ReduceExecutionContext> team;
  if (thread_safe_build()) team.emplace(4);
  ReduceExecutionContext* team_ptr = team ? &*team : nullptr;
  const size_t sites = thread_safe_build() ? 1 : 0;
  check("@vjp call inside a @vjp partial sum",
        run("outer_part", outer_part, kSevenData, {t}, 0, chunks, sites,
            team_ptr),
        t * t * v, {5 * t * v});

  // whole's pullback is 11 whatever its body computes.
  const std::string inside = "functions {" + std::string(kPart) + R"(
  real whole_vjp(data array[] real xs, real theta, real y, real dy) {
    return dy * 11;
  }
  @vjp(whole_vjp)
  real whole(data array[] real xs, real theta) {
    return reduce_sum(part, xs, 1, theta);
  }
}
data { int N; array[N] real x; }
parameters { real theta; }
model { target += whole(x, theta); }
)";
  const Run in_primal =
      run("in_primal", inside, kSevenData, {t}, 0, chunks, sites, team_ptr);
  check("reduce_sum inside a @vjp primal", in_primal, t * t * v, {11});
  // No derivative leaves the inner reduce_sum, so its chunks run bad's
  // primal alone, as the serial path does. bad's pullback would read
  // xs[0] and fail if it ran.
  const std::string unused = R"(
functions {
  real bad_vjp(data array[] real xs, int s, int e, real theta, real y,
               real dy) {
    return dy * xs[theta > 0 ? 0 : 1];
  }
  @vjp(bad_vjp)
  real bad(data array[] real xs, int s, int e, real theta) {
    return square(theta) * sum(xs);
  }
  real whole_vjp(data array[] real xs, real theta, real y, real dy) {
    return dy * 11;
  }
  @vjp(whole_vjp)
  real whole(data array[] real xs, real theta) {
    return reduce_sum(bad, xs, 1, theta);
  }
}
data { int N; array[N] real x; }
parameters { real theta; }
model { target += whole(x, theta); }
)";
  const double sum_x = 0.5 - 1 + 2 + 0.25 + 1.5 - 0.75 + 1;
  check("an inner pullback that no derivative needs",
        run("unused_pullback", unused, kSevenData, {t}, 0, chunks, sites,
            team_ptr),
        t * t * sum_x, {11});

  // A plain wrapper, and the call in a loop, where the serial path runs.
  const std::string wrapped = "functions {" + std::string(kPart) + R"(
  real wrap(data array[] real xs, real theta) {
    return reduce_sum(part, xs, 1, theta);
  }
}
data { int N; array[N] real x; }
parameters { real theta; }
model {
  target += wrap(x, theta);
  for (j in 1:2) target += reduce_sum_static(part, x, 1, j * theta);
}
)";
  // j theta contributes (j theta)^2 v with the derivative 3 j^2 theta v.
  check("reduce_sum in a plain function and in a loop",
        run("wrapped", wrapped, kSevenData, {t}, 0, chunks, sites, team_ptr),
        t * t * v * (1 + 1 + 4), {3 * t * v * (1 + 1 + 4)});

  // A reduce_sum inside another reduce_sum's plain partial sum: the inner
  // one is lowered in each chunk program of the outer one. Each of the 7
  // outer elements adds part's value over all of y = x.
  const std::string inner = "functions {" + std::string(kPart) + R"(
  real per_x(data array[] real xs, int s, int e, real theta,
             data array[] real y) {
    return size(xs) * reduce_sum(part, y, 1, theta);
  }
}
data { int N; array[N] real x; }
parameters { real theta; }
model { target += reduce_sum(per_x, x, 1, theta, x); }
)";
  check("reduce_sum inside a partial sum",
        run("inner_rs", inner, kSevenData, {t}, 0, chunks, sites, team_ptr),
        7 * t * t * v, {7 * 3 * t * v});
}

// map_rect inlines its job once per job: each takes the pullback, 5 xr for
// phi and 7 theta xi for theta (the true ones are xr and 2 theta xi).
const char* kMapRect = R"(
functions {
  tuple(vector, vector) job_vjp(vector phi, vector theta,
                                data array[] real xr, data array[] int xi,
                                vector y, vector dy) {
    return ([5 * dy[1] * xr[1]]', [7 * dy[1] * theta[1] * xi[1]]');
  }
  @vjp(job_vjp)
  vector job(vector phi, vector theta, data array[] real xr,
             data array[] int xi) {
    return [phi[1] * xr[1] + square(theta[1]) * xi[1]]';
  }
}
data { array[3, 1] real xr; array[3, 1] int xi; }
parameters { vector[1] phi; array[3] vector[1] theta; }
model { target += sum(map_rect(job, phi, theta, xr, xi)); }
)";
const char* kMapRectData =
    R"({"xr": [[0.5], [-1.5], [2]], "xi": [[1], [2], [3]]})";

void higher_order_map_rect() {
  const double xr[] = {0.5, -1.5, 2}, phi = 0.75;
  const int xi[] = {1, 2, 3};
  const std::vector<double> th = {0.25, -0.5, 1.25};
  double lp = 0, dphi = 0;
  std::vector<double> grad{0};
  for (int j = 0; j < 3; ++j) {
    lp += phi * xr[j] + th[j] * th[j] * xi[j];
    dphi += 5 * xr[j];
    grad.push_back(7 * th[j] * xi[j]);
  }
  grad[0] = dphi;
  check("map_rect",
        run("map_rect", kMapRect, kMapRectData, {phi, th[0], th[1], th[2]}), lp,
        grad);
}

// The interpreter and the JIT give the same bits for a @vjp partial sum
// and a @vjp job, run in one process. The reduce_sum chunk programs take
// the engine from the same environment as the model's program.
void higher_order_engines_match() {
  struct Case {
    std::string name, src, data;
    std::vector<double> q;
  };
  const std::vector<Case> cases = {
      {"reduce_sum",
       "functions {" + std::string(kPart) + R"(}
data { int N; array[N] real x; }
parameters { real theta; }
model { target += reduce_sum(part, x, 1, theta); }
)",
       kSevenData,
       {0.6}},
      {"map_rect", kMapRect, kMapRectData, {0.75, 0.25, -0.5, 1.25}}};
  CompileOptions chunks;
  chunks.reduce_sum_threads = 4;
  chunks.reduce_sum_min_chunk_ns = 0;
  std::optional<ReduceExecutionContext> team;
  if (thread_safe_build()) team.emplace(4);
  const SavedEnv saved(
      {"STANLI_DISABLE_JIT", "STANLI_JIT_FORCE", "STANLI_JIT_SYNC"});
  for (const Case& c : cases) {
    for (bool threaded : {false, true}) {
      if (threaded && (!thread_safe_build() || c.name != "reduce_sum"))
        continue;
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
        r[jit] = threaded
                     ? run(c.name, c.src, c.data, c.q, 0, chunks, 1, &*team)
                     : run(c.name, c.src, c.data, c.q);
      }
      const std::string what =
          c.name + (threaded ? " on 4 threads" : " serial");
      expect_true(what + ": the first arm ran the interpreter", !r[0].native);
      expect_true(what + ": the second arm ran generated code",
                  r[1].native || !ir::jit_compiled_in());
      expect_true(what + ": engines give the same log density",
                  std::memcmp(&r[0].lp, &r[1].lp, sizeof(double)) == 0);
      expect_true(what + ": engines give the same gradient",
                  r[0].grad.size() == r[1].grad.size() &&
                      std::memcmp(r[0].grad.data(), r[1].grad.data(),
                                  r[0].grad.size() * sizeof(double)) == 0);
    }
  }
}

// A forward declaration without the annotation and a definition with it:
// the call takes the pullback.
void forward_declaration() {
  const std::string model = R"(
functions {
  real f(real x);
  real f_vjp(real x, real y, real dy) { return dy * 3 * x; }
  @vjp(f_vjp)
  real f(real x) { return x * x; }
}
parameters { real theta; }
model { target += f(theta); }
)";
  // stanc3 warns that the declaration is not needed.
  CompiledModel cm = compile_model(
      stanc("fwd_decl", model, 0, "Forward declaration"), DataMap{});
  Executor ex(std::move(cm.program));
  for (double t : {1.5, -0.5}) {
    ex.params_data()[0] = t;
    double g = 0;
    const double lp = ex.gradient(&g);
    near("forward declaration: log density", lp, t * t);
    near("forward declaration: gradient", g, 3 * t);
  }
}

// A @vjp function called inside an ODE right-hand side or algebraic system (or
// attached to the callback itself) runs its pullback during the solver's
// reverse sweeps; values-only solves (generated quantities / data-only) still
// run the primal alone.
void solver_callbacks() {
  const std::string fns = R"(
functions {
  real f_vjp(real x, real y, real dy) { return dy * 3 * x; }
  @vjp(f_vjp)
  real f(real x) { return x * x; }
  vector rhs(real t, vector y, real k) { return -k * f(y[1]) * y; }
  vector sys(vector x, real k) { return [f(x[1]) - k]'; }
}
parameters { real<lower=0> k; }
)";
  const auto check_solver = [&](const std::string& name, const Run& r,
                                double lp, double grad, double tol = 1e-6) {
    const auto near_tol = [&](const std::string& what, double got,
                              double want) {
      if (!(std::fabs(got - want) <= tol * std::max(1.0, std::fabs(want)))) {
        std::fprintf(stderr, "FAIL %s: got %.17g want %.17g\n", what.c_str(),
                     got, want);
        ++failures;
      }
    };
    near_tol(name + ": log density", r.lp, lp);
    expect_true(name + ": gradient size", r.grad.size() == 1);
    if (!r.grad.empty()) near_tol(name + ": gradient 0", r.grad[0], grad);
  };
  const double k = 1.0;
  // y' = -k y^3, y(0) = 1 -> y(1) = 1 / sqrt(1 + 2k).
  // With f'(y) = 3y, sensitivity obeys s' = -4k y^2 s - y^3, s(0) = 0 ->
  // s(1) = (1 - (1 + 2k)^(3/2)) / (3k (1 + 2k)^2).
  const double y_ode = 1.0 / std::sqrt(1.0 + 2.0 * k);
  const double dy_ode = (1.0 - std::pow(1.0 + 2.0 * k, 1.5)) /
                        (3.0 * k * std::pow(1.0 + 2.0 * k, 2.0));
  // Executor::gradient defaults to include_jacobian = true, so real<lower=0> k
  // at log(k) = 0 contributes +1.0 to the unconstrained gradient.
  check_solver("ODE right-hand side calling @vjp",
               run("ode_vjp", fns + R"(
model {
  array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0, {1.0}, k);
  target += ys[1][1];
}
)",
                   "{}", {std::log(k)}),
               y_ode, dy_ode * k + 1.0);

  // f(x) = x^2 = k -> x = sqrt(k); with f'(x) = 3x, dx/dk = 1 / (3 sqrt(k)).
  check_solver("algebraic system calling @vjp",
               run("algebra_vjp", fns + R"(
model {
  vector[1] x = solve_newton(sys, [1.0]', k);
  target += x[1];
}
)",
                   "{}", {std::log(k)}),
               std::sqrt(k), k / (3.0 * std::sqrt(k)) + 1.0);

  // The right-hand side itself has @vjp: value is exp(-k), pullback gives 0.
  const std::string direct = R"(
functions {
  tuple(real, vector, real) rhs_vjp(real t, vector y, real k, vector z,
                                    vector dz) {
    return (0, 3 * dz, 0);
  }
  @vjp(rhs_vjp)
  vector rhs(real t, vector y, real k) { return -k * y; }
}
parameters { real<lower=0> k; }
model {
  array[1] vector[1] ys = ode_rk45(rhs, [1.0]', 0, {1.0}, k);
  target += ys[1][1];
}
)";
  check_solver("@vjp right-hand side",
               run("ode_direct_vjp", direct, "{}", {std::log(k)}), std::exp(-k),
               1.0);

  const std::string system = R"(
functions {
  tuple(vector, real) sys_vjp(vector x, real k, vector y, vector dy) {
    return (3 * dy, 0);
  }
  @vjp(sys_vjp)
  vector sys(vector x, real k) { return [x[1] - k]'; }
}
parameters { real<lower=0> k; }
model {
  vector[1] x = solve_newton(sys, [1.0]', k);
  target += x[1];
}
)";
  check_solver("@vjp algebraic system",
               run("algebra_direct_vjp", system, "{}", {std::log(k)}), k, 1.0);

  // Where no derivative leaves the solve, the callback's primal serves and
  // the model compiles: a solve in generated quantities, and one in the
  // model block whose arguments are all data. The solver then
  // differentiates rhs's body, as the C++ backend does everywhere.
  const std::string rhs = R"(
functions {
  tuple(real, vector, real) rhs_vjp(real t, vector y, real k, vector z,
                                    vector dz) {
    return (0, 3 * dz, 0);
  }
  @vjp(rhs_vjp)
  vector rhs(real t, vector y, real k) { return -k * y; }
}
data { real c; }
parameters { real theta; }
)";
  CompiledModel gq = compile_source("ode_vjp_gq", rhs + R"(
model { target += -0.5 * square(theta); }
generated quantities {
  real y1 = ode_rk45(rhs, [1.0]', 0, {1.0}, exp(theta))[1][1];
}
)",
                                    R"({"c": 0.5})");
  expect_true("@vjp right-hand side in generated quantities: write_array",
              gq.write_array && !gq.write_array->truncated);
  if (gq.write_array) {
    gq.write_array->require();
    const std::vector<std::string> names =
        CompiledModel::csv_names(gq.write_array->columns);
    Executor wa(gq.write_array->program);
    wa.params_data()[0] = 0.25;
    wa.run_forward_only();
    for (size_t k = 0; k < names.size(); ++k)
      if (names[k] == "y1")
        expect_true("@vjp right-hand side in generated quantities: y1",
                    std::fabs(*wa.value_ptr(gq.write_array->columns[k].slot) -
                              std::exp(-std::exp(0.25))) < 1e-6);
  }
  const Run data_solve = run("ode_vjp_data", rhs + R"(
model {
  target += theta * ode_rk45(rhs, [1.0]', 0, {1.0}, c)[1][1];
}
)",
                             R"({"c": 0.5})", {0.75});
  expect_true("@vjp right-hand side, data-only solve",
              std::fabs(data_solve.lp - 0.75 * std::exp(-0.5)) < 1e-6 &&
                  std::fabs(data_solve.grad.at(0) - std::exp(-0.5)) < 1e-6);

  // A solve inside another @vjp function's primal needs no derivative
  // either: whole's pullback, 11, replaces it.
  const std::string enclosed = R"(
functions {
  tuple(real, vector, real) rhs_vjp(real t, vector y, real k, vector z,
                                    vector dz) {
    return (0, 3 * dz, 0);
  }
  @vjp(rhs_vjp)
  vector rhs(real t, vector y, real k) { return -k * y; }
  real whole_vjp(real k, real y, real dy) { return dy * 11; }
  @vjp(whole_vjp)
  real whole(real k) { return ode_rk45(rhs, [1.0]', 0, {1.0}, k)[1][1]; }
}
parameters { real k; }
model { target += whole(k); }
)";
  const Run in_primal = run("ode_vjp_in_primal", enclosed, "{}", {0.5});
  expect_true("@vjp right-hand side inside a @vjp primal",
              std::fabs(in_primal.lp - std::exp(-0.5)) < 1e-6 &&
                  in_primal.grad.size() == 1 && in_primal.grad[0] == 11);
}

// A callback whose solve needs no derivative (values_only) is still
// differentiated inside the solver (a stiff solver's Jacobian, Newton's
// steps), so values_only must change nothing in a callback without a user
// @vjp, here one that calls stdlib functions that have pullbacks.
void values_only_keeps_stdlib_pullbacks() {
  const std::string mir = stanc("values_only_stdlib", R"(
functions {
  vector rhs(real t, vector y, real k) {
    return [std_normal_lcdf(k * y[1]) + normal_lcdf(y[1] | k, 2)]';
  }
}
parameters { real k; }
model { target += ode_bdf(rhs, [1.0]', 0, {1.0}, k)[1][1]; }
)");
  const mir::Program program = decode_program(mir);
  std::map<std::string, const mir::FunDef*> funs;
  for (const mir::FunDef& f : program.fun_defs) funs[mir::function_key(f)] = &f;
  const mir::FunDef* rhs = nullptr;
  for (const mir::FunDef& f : program.fun_defs)
    if (f.name == "rhs") rhs = &f;
  if (!rhs) throw std::runtime_error("no rhs");
  std::vector<RhsArg> args(1);
  args[0].is_param = true;
  args[0].len = 1;
  // Each program's ops, kind and sub-kind, in order.
  std::vector<uint32_t> ops[2];
  for (int values_only = 0; values_only < 2; ++values_only) {
    const ir::LowerResult r =
        ir::compile_ode_callback(*rhs, funs, 1, args, values_only == 1);
    expect_true("callback compiles, values_only " +
                    std::to_string(values_only) + ": " + r.why,
                r.ok);
    if (!r.ok) continue;
    const ir::Module& m = *r.program->module;
    for (size_t k = 0; k < m.num_ops(); ++k) {
      const ir::Op op = m.op(ir::OpId{(uint32_t)k});
      ops[values_only].push_back(((uint32_t)op.kind << 16) | op.sub);
    }
  }
  expect_true("values_only gives the same callback program (" +
                  std::to_string(ops[0].size()) + " and " +
                  std::to_string(ops[1].size()) + " ops)",
              !ops[0].empty() && ops[0] == ops[1]);
}

// stanc3 checks @vjp's pullback and suffix itself, so these reach the
// runtime only in MIR that another producer wrote: the model's MIR with
// the annotation changed.
void malformed_mir() {
  const std::string mir =
      stanc("malformed", with_f("  real other(real x) { return x; }\n", R"(
parameters { real theta; }
model { target += f(theta); }
)"));
  const auto edit = [&](const std::string& name,
                        const std::function<void(mir::FunDef&)>& change) {
    mir::Program program = decode_program(mir);
    for (mir::FunDef& g : program.fun_defs)
      if (g.name == name) change(g);
    return portable_writer::write_portable(program);
  };
  const auto compile = [](const std::string& text) {
    return error_of([&] { (void)compile_model(text, DataMap{}); });
  };
  expect_refused(
      "missing @vjp function",
      compile(edit(
          "f", [](mir::FunDef& g) { g.annotations = {{"vjp", {"absent"}}}; })),
      "f: no definition of its @vjp function absent takes these "
      "argument types");
  // other(real) is not f's pullback, which takes (real, real, real).
  expect_refused(
      "mismatched @vjp function",
      compile(edit(
          "f", [](mir::FunDef& g) { g.annotations = {{"vjp", {"other"}}}; })),
      "f: no definition of its @vjp function other takes these "
      "argument types");
  // An _lp primal adds to target, which no pullback can differentiate.
  const std::string lp_mir = stanc("malformed_lp", R"(
functions { real f_lp(real x) { target += x; return x * x; } }
parameters { real theta; }
model { target += f_lp(theta); }
)");
  mir::Program lp_program = decode_program(lp_mir);
  for (mir::FunDef& g : lp_program.fun_defs)
    if (g.name == "f_lp") g.annotations = {{"vjp", {"f_vjp"}}};
  expect_refused("_lp primal",
                 compile(portable_writer::write_portable(lp_program)),
                 "@vjp function 'f_lp' adds to target or to the Jacobian");
}

// A pullback runs once per gradient and may only compute: one that prints
// does not compile, and the error names it.
void printing_pullback() {
  const std::string model = R"(
functions {
  real f_vjp(real x, real y, real dy) { print("dy = ", dy); return 3 * dy * x; }
  @vjp(f_vjp)
  real f(real x) { return x * x; }
}
parameters { real theta; }
model { target += f(theta); }
)";
  std::string error;
  try {
    (void)compile_source("printing", model, "{}");
  } catch (const std::exception& e) {
    error = e.what();
  }
  expect_true("printing pullback: refused, got '" + error + "'",
              error.find("f_vjp, the @vjp function of f, may print") !=
                  std::string::npos);
}

// A CustomVjp whose pullback yields constant +0.0 may only detach the
// derivative edge when the pullback is effect-free. An intrinsically throwing
// op like CheckIndex (zero instance flags, kTraitMayThrow) must keep the
// output active so AD does not drop the throwing pullback.
void zero_pullback_activity_effects() {
  using namespace stanli::ir;
  auto run_case = [](bool with_check_index, double yield_zero) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar(), /*is_param=*/true,
                              /*active=*/true);
    const RegionId here = b.current_region();
    const RegionId pr{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    const ValueId dy = b.new_value(Type::scalar());
    m.region(pr).args.push_back(dy);
    b.set_region(pr);
    if (with_check_index) {
      const ValueId idx = b.constant_i32(2);
      const ValueId checked = b.new_value(Type::scalar(Elem::I32));
      // Zero instance flags: only intrinsic kTraitMayThrow via op_effects().
      b.emit(OpKind::CheckIndex, 0, {idx}, {checked}, /*aux=*/1, /*law=*/0,
             /*flags=*/0);
    }
    const ValueId z = b.constant(yield_zero);
    b.emit(OpKind::Yield, 0, {z}, {});
    b.set_region(here);

    Type out_t = Type::scalar();
    out_t.flags = kStaticVar;
    const ValueId out = b.new_value(out_t);
    b.emit(OpKind::CustomVjp, 0, {x, x}, {out}, /*aux=*/1, /*law=*/0,
           /*flags=*/0, /*n_regions=*/1, pr);
    b.emit(OpKind::TargetAdd, 0, {out}, {}, 0, 0, kEffect);
    compute_activity(m, fn);
    return (m.type(out).flags & kNeedsAdjoint) != 0;
  };

  expect_true("pure +0.0 CustomVjp pullback detaches output activity",
              !run_case(/*with_check_index=*/false, 0.0));
  expect_true("pure -0.0 CustomVjp pullback preserves signed-zero activity",
              run_case(/*with_check_index=*/false, -0.0));
  expect_true("CheckIndex-throwing +0.0 CustomVjp pullback preserves activity",
              run_case(/*with_check_index=*/true, 0.0));
}

}  // namespace

int main() {
  const std::vector<void (*)()> cases = {scalar,
                                         nested,
                                         int_actuals,
                                         recurrence,
                                         tuple_real_real,
                                         tuple_real_vector,
                                         mixed_data,
                                         containers,
                                         overloads_and_same_body,
                                         density,
                                         partial_sums,
                                         higher_order_reduce_sum,
                                         higher_order_nested,
                                         higher_order_map_rect,
                                         printing_pullback,
                                         forward_declaration,
                                         solver_callbacks,
                                         values_only_keeps_stdlib_pullbacks,
                                         malformed_mir,
                                         higher_order_engines_match,
                                         zero_pullback_activity_effects};
  for (auto c : cases) {
    try {
      c();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: %s\n", e.what());
      ++failures;
    }
  }
  return finish("test_custom_vjp");
}
