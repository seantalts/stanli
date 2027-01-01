// End-to-end StanLIR pass tests that compile Stan source via embedded stanc3.
#include "stanlir_pass_test_helpers.hpp"
#include <stanli/reduce_sum.hpp>
#include <stanli/threading.hpp>
#include <stan/math.hpp>
#include <set>

namespace {

using namespace stanli;
using namespace stanli::ir;
using namespace stanli_pass_tests;

#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)

// The log density of a Stan model, compiled by the embedded stanc3 and the
// full pipeline, at the unconstrained point q.
double model_lp(const std::string& name, const std::string& code,
                const std::string& data, const std::vector<double>& q) {
  const StancResult sr = embedded_stanc_compile(
      code.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!sr.mir) throw std::runtime_error(name + ": stanc3: " + sr.error);
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  Executor ex(std::move(cm.program));
  if (ex.n_params() != (int64_t)q.size())
    throw std::runtime_error(name + ": parameter count");
  for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
  std::vector<double> g(q.size(), 0.0);
  return ex.gradient(g.data());
}

// A reduction of an array or row vector literal that reads the loop variable
// keeps a loop with known trips rolled: the literal is a new owning
// container, whose grouping in Stan Math is that of a named one. The values
// are Stan Math's, ties of +0 and -0 and a packet-grouped row sum included.
void test_literal_reduction_keeps_loop_rolled() {
  const std::vector<double> x = {1.0, -0.0, 0.0, 2.5,  0.3,  -1.2,
                                 1.0, 3.75, 0.5, -0.0, 1e-3, 7.0};
  std::string xs = "[";
  for (size_t k = 0; k < x.size(); ++k) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%s%.17g", k ? "," : "", x[k]);
    xs += buf;
  }
  xs += "]";
  const std::string data =
      "{\"N\": " + std::to_string(x.size()) + ", \"x\": " + xs + "}";
  const StancResult sr =
      embedded_stanc_compile(R"(
data { int N; array[N] real x; }
parameters { real mu; }
model {
  for (i in 1:N) {
    real q = max({x[i] - 1.0, 0});
    real r = min([x[i], 0.5]);
    real s = sum([x[i], 0.1, 0.2, 0.3, 0.4]);
    if (q > 0) target += normal_lpdf(q | mu, 1);
    else target += -square(mu - r) * s;
  }
}
)",
                             "literal_reduction.stan", nullptr, 0, 0);
  if (!sr.mir) throw std::runtime_error("literal_reduction: " + sr.error);
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  int loops = 0;
  for (const ir::Op& op : testutil::direct_ops(cm.program))
    loops += op.kind == ir::OpKind::For;
  expect_true("literal reduction: the loop stays rolled", loops >= 1);
  const double mu = 0.375;
  double want = 0.0;
  for (double xi : x) {
    const double q = stan::math::max(std::vector<double>{xi - 1.0, 0.0});
    Eigen::RowVectorXd rv(2);
    rv << xi, 0.5;
    const double r = stan::math::min(rv);
    Eigen::RowVectorXd sv(5);
    sv << xi, 0.1, 0.2, 0.3, 0.4;
    const double sum = stan::math::sum(sv);
    want += q > 0 ? stan::math::normal_lpdf(q, mu, 1.0)
                  : -stan::math::square(mu - r) * sum;
  }
  Executor ex(std::move(cm.program));
  ex.params_data()[0] = mu;
  double g = 0.0;
  expect_ulp("literal reduction: log density", ex.gradient(&g), want, 4);

  // An active literal: a parameter repeated within one literal, and a local
  // that each trip reads and then overwrites. The loop stays rolled and
  // the gradient is Stan Math's reverse mode.
  const std::string carried_code = R"(
data { int N; array[N] real x; }
parameters { real mu; real nu; }
model {
  real acc = 0;
  for (i in 1:N) {
    real t = mu * x[i];
    real m = max({t, t, acc - nu});
    real s = sum([t, t, nu, x[i]]);
    real r = min([acc, t, acc]);
    acc = 0.5 * acc + m - 0.25 * r;
    target += -0.5 * square(s - m) + 0.1 * r;
  }
  target += -square(acc);
}
)";
  const auto carried_ref = [](const std::vector<double>& xs, double mu_v,
                              double nu_v, std::vector<double>* grad) {
    using stan::math::var;
    stan::math::nested_rev_autodiff nested;
    var mu_a = mu_v, nu_a = nu_v, acc = 0.0, lp = 0.0;
    for (double xi : xs) {
      const var t = mu_a * xi;
      const var m = stan::math::max(std::vector<var>{t, t, acc - nu_a});
      Eigen::Matrix<var, 1, Eigen::Dynamic> sv(4);
      sv << t, t, nu_a, xi;
      const var sum = stan::math::sum(sv);
      Eigen::Matrix<var, 1, Eigen::Dynamic> rv(3);
      rv << acc, t, acc;
      const var r = stan::math::min(rv);
      acc = 0.5 * acc + m - 0.25 * r;
      lp += -0.5 * stan::math::square(sum - m) + 0.1 * r;
    }
    lp += -stan::math::square(acc);
    lp.grad();
    *grad = {mu_a.adj(), nu_a.adj()};
    return lp.val();
  };
  const auto run_carried = [&](const std::string& label,
                               const std::vector<double>& xs, bool rolled) {
    std::string xj = "[";
    for (size_t k = 0; k < xs.size(); ++k) {
      char buf[64];
      std::snprintf(buf, sizeof buf, "%s%.17g", k ? "," : "", xs[k]);
      xj += buf;
    }
    xj += "]";
    const StancResult csr = embedded_stanc_compile(
        carried_code.c_str(), "literal_carried.stan", nullptr, 0, 0);
    if (!csr.mir) throw std::runtime_error(label + ": " + csr.error);
    CompiledModel ccm = compile_model(
        *csr.mir,
        DataMap::from_json("{\"N\": " + std::to_string(xs.size()) +
                           ", \"x\": " + xj + "}"),
        1);
    if (rolled) {
      int for_ops = 0;
      for (const ir::Op& op : testutil::direct_ops(ccm.program))
        for_ops += op.kind == ir::OpKind::For;
      expect_true(label + ": the loop stays rolled", for_ops >= 1);
    }
    const double mu_v = 0.375, nu_v = -0.625;
    std::vector<double> want_g;
    const double want_lp = carried_ref(xs, mu_v, nu_v, &want_g);
    Executor cex(std::move(ccm.program));
    cex.params_data()[0] = mu_v;
    cex.params_data()[1] = nu_v;
    std::vector<double> got_g(2, 0.0);
    expect_ulp(label + ": log density", cex.gradient(got_g.data()), want_lp, 4);
    expect_ulp(label + ": d/dmu", got_g[0], want_g[0], 4);
    expect_ulp(label + ": d/dnu", got_g[1], want_g[1], 4);
  };
  run_carried("active literal, loop-carried", x, true);
  // A loop with no trips: the literal is never evaluated.
  run_carried("active literal, empty loop", {}, false);
  {
    const StancResult esr = embedded_stanc_compile(
        R"(
data { int N; array[N] real x; }
parameters { real mu; }
model {
  for (i in 1:N) {
    real q = max({x[i] - 1.0, 0});
    target += normal_lpdf(q | mu, 1);
  }
}
)",
        "literal_empty.stan", nullptr, 0, 0);
    if (!esr.mir) throw std::runtime_error("literal_empty: " + esr.error);
    CompiledModel ecm =
        compile_model(*esr.mir, DataMap::from_json("{\"N\": 0, \"x\": []}"), 1);
    Executor eex(std::move(ecm.program));
    eex.params_data()[0] = mu;
    double eg = 1.0;
    expect_eq("literal reduction, empty loop: log density", eex.gradient(&eg),
              0.0);
    expect_eq("literal reduction, empty loop: gradient", eg, 0.0);
  }

  // Rejection order: a trip's reject and a later trip's argument check
  // (or the reverse) raise the first error in trip order, as Stan Math
  // runs the loop.
  const std::string reject_code = R"(
data { int N; array[N] real x; array[N] real s; }
parameters { real mu; }
model {
  for (i in 1:N) {
    real q = max({x[i] - 1.0, 0});
    if (q > 4) reject("q too large at ", i);
    target += normal_lpdf(q | mu, s[i]);
  }
}
)";
  const auto first_error = [&](const std::string& label,
                               const std::vector<double>& xs,
                               const std::vector<double>& ss) {
    const auto json = [](const std::vector<double>& v) {
      std::string out = "[";
      for (size_t k = 0; k < v.size(); ++k) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%s%.17g", k ? "," : "", v[k]);
        out += buf;
      }
      return out + "]";
    };
    const StancResult rsr = embedded_stanc_compile(
        reject_code.c_str(), "literal_reject.stan", nullptr, 0, 0);
    if (!rsr.mir) throw std::runtime_error(label + ": " + rsr.error);
    CompiledModel rcm = compile_model(
        *rsr.mir,
        DataMap::from_json("{\"N\": " + std::to_string(xs.size()) +
                           ", \"x\": " + json(xs) + ", \"s\": " + json(ss) +
                           "}"),
        1);
    int for_ops = 0;
    for (const ir::Op& op : testutil::direct_ops(rcm.program))
      for_ops += op.kind == ir::OpKind::For;
    expect_true(label + ": the loop stays rolled", for_ops >= 1);
    Executor rex(std::move(rcm.program));
    rex.params_data()[0] = mu;
    double rg = 0.0;
    try {
      (void)rex.gradient(&rg);
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  std::vector<double> rx(x), rs(x.size(), 1.0);
  rs[3] = -1.0;
  rx[6] = 10.0;
  const std::string scale_first = first_error("reject after a check", rx, rs);
  expect_true(
      "literal reduction: the scale check at trip 4 comes first, "
      "got '" +
          scale_first + "'",
      scale_first.find("normal_lpdf") != std::string::npos &&
          scale_first.find("Scale parameter is -1") != std::string::npos);
  rx = x;
  rs.assign(x.size(), 1.0);
  rx[3] = 10.0;
  rs[6] = -1.0;
  const std::string reject_first = first_error("check after a reject", rx, rs);
  expect_true("literal reduction: the reject at trip 4 comes first, got '" +
                  reject_first + "'",
              reject_first.find("q too large at 4") != std::string::npos);
}

// stanli's max and min of values without autodiff: any NaN gives NaN, and
// otherwise they fold in ascending order with strict comparisons, keeping
// the first extremum.
static double fold_extremum(const std::vector<double>& x, bool maximum) {
  double r = x[0];
  for (double v : x) {
    if (std::isnan(v)) return v;
    if (maximum ? r < v : v < r) r = v;
  }
  return r;
}

// Known literal values fold with the law that a rolled loop applies to the
// same values read from data, NaN and signed zero included: max({0, NaN, 2,
// 3}) is NaN and min([0, -0]) is +0. The loop reads only data, so the compiled
// program can be evaluated before it runs; whatever evaluates the loop's
// Reduce ops (the passes or the executor) applies each op's own law through
// reduce_row_value, not the lowering's fold.
void test_literal_extrema_fold_matches_loop() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // A Stan Math call that returns a real array (head, tail, segment,
  // append_array, sort_asc) folds like an array literal of the same values.
  // Each case runs in the model block (the lowerer) and in transformed data
  // (the MIR interpreter).
  {
    const std::vector<double> four{1.0, 0.0, -0.0, 1.0};
    const std::vector<double> five{1.0, 1.0, 0.0, -0.0, 1.0};
    struct Case {
      std::string expr;
      std::vector<double> value;  // the values that min reduces
    };
    const std::vector<Case> cases = {
        {"{1.0, 0.0, -0.0, 1.0}", four},
        {"head({1.0, 0.0, -0.0, 1.0}, 4)", stan::math::head(four, 4)},
        {"tail({1.0, 1.0, 0.0, -0.0, 1.0}, 4)", stan::math::tail(five, 4)},
        {"segment({1.0, -0.0, 0.0, 1.0, 1.0}, 2, 4)",
         stan::math::segment(std::vector<double>{1.0, -0.0, 0.0, 1.0, 1.0}, 2,
                             4)},
        {"append_array({1.0, 0.0}, {-0.0, 1.0})",
         stan::math::append_array(std::vector<double>{1.0, 0.0},
                                  std::vector<double>{-0.0, 1.0})},
        {"sort_asc(x)", stan::math::sort_asc(four)}};
    for (const Case& c : cases) {
      const double want = 1.0 / fold_extremum(c.value, false);
      for (const bool td : {false, true}) {
        const std::string label = "1.0 / min(" + c.expr + ") in " +
                                  (td ? "transformed data" : "the model");
        const std::string v = "real v = 1.0 / min(" + c.expr + ");\n";
        const std::string source =
            "data { array[4] real x; }\n" +
            (td ? "transformed data { " + v + "}\n" : std::string()) +
            "parameters { real mu; }\nmodel {\n" + (td ? "" : v) +
            "target += mu * (is_inf(v) ? (v > 0 ? 1 : -1) : 0);\n}\n";
        const StancResult sr = embedded_stanc_compile(
            source.c_str(), "owning_extrema.stan", nullptr, 0, 0);
        if (!sr.mir) throw std::runtime_error(label + ": " + sr.error);
        CompiledModel cm = compile_model(
            *sr.mir, DataMap::from_json("{\"x\": [1, 0, -0.0, 1]}"), 1);
        Executor ex(std::move(cm.program));
        ex.params_data()[0] = 1.0;
        double g = 0.0;
        (void)ex.gradient(&g);
        expect_eq(label + ": the sign of the infinity", g,
                  want > 0 ? 1.0 : -1.0);
      }
    }
  }
  const std::vector<double> literal{0.0, nan, 2.0, 3.0};
  const auto max_ref = [&](double scale) {
    return fold_extremum(
        {literal[0], literal[1], literal[2] * scale, literal[3] * scale}, true);
  };
  const double v_ref = 1.0 / fold_extremum({0.0, -0.0}, false);
  const auto code_of = [](double m, double v) {
    return (std::isnan(m) ? 10.0 : m) +
           (std::isinf(v) ? (v > 0 ? 100.0 : -100.0) : 0.0);
  };
  const int n = 12;
  const double mu = 0.375;
  double loop_code = 0.0;
  for (int i = 1; i <= n; ++i) loop_code += code_of(max_ref(i), v_ref);
  const double literal_code = n * code_of(max_ref(1), v_ref);
  const auto run = [&](const std::string& label, const char* source,
                       const std::string& data, double code) {
    const StancResult sr =
        embedded_stanc_compile(source, "literal_extrema.stan", nullptr, 0, 0);
    if (!sr.mir) throw std::runtime_error(label + ": " + sr.error);
    CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
    Executor ex(std::move(cm.program));
    ex.params_data()[0] = mu;
    double g = 0.0;
    const double lp = ex.gradient(&g);
    expect_eq(label + ": d/dmu is the fold's code", g, code);
    expect_ulp(label + ": log density", lp, mu * code, 4);
  };
  std::string a = "[", b = "[", c = "[", d = "[", nz = "[";
  for (int i = 1; i <= n; ++i) {
    const std::string sep = i > 1 ? "," : "";
    a += sep + "0";
    b += sep + "NaN";
    c += sep + std::to_string(2 * i);
    d += sep + std::to_string(3 * i);
    nz += sep + "-0.0";
  }
  const std::string loop_data =
      "{\"N\": " + std::to_string(n) + ", \"a\": " + a + "], \"b\": " + b +
      "], \"c\": " + c + "], \"d\": " + d + "], \"nz\": " + nz + "]}";
  run("loop-indexed extrema", R"(
data {
  int N;
  array[N] real a; array[N] real b; array[N] real c; array[N] real d;
  array[N] real nz;
}
parameters { real mu; }
model {
  for (i in 1:N) {
    real m = max({a[i], b[i], c[i], d[i]});
    real v = 1.0 / min([a[i], nz[i]]);
    target += mu * ((is_nan(m) ? 10 : m)
                    + (is_inf(v) ? (v > 0 ? 100 : -100) : 0));
  }
}
)",
      loop_data, loop_code);
  run("literal extrema", R"(
data { int N; }
parameters { real mu; }
model {
  real m = max({0.0, not_a_number(), 2.0, 3.0});
  real v = 1.0 / min([0.0, -0.0]);
  target += N * mu * ((is_nan(m) ? 10 : m)
                      + (is_inf(v) ? (v > 0 ? 100 : -100) : 0));
}
)",
      "{\"N\": " + std::to_string(n) + "}", literal_code);
}

// pass_sink_target_add_twosum moves the terms of a user-defined *_lpdf
// wrapper into the live target. A finite target must not become infinite
// (or an infinite one finite) because of that move: the wrapper sums its
// own terms first, and only then adds the sum to the target.
void test_sink_target_add_twosum_keeps_nonfinite_class() {
  std::string y = "[";
  for (int k = 0; k < 40; ++k)
    y += (k ? "," : "") + std::to_string(0.05 * k - 1.0);
  y += "]";
  const std::string data = "{\"N\": 40, \"y\": " + y + "}";
  // 1. The review case: the wrapper adds a and b after the density, and the
  //    model adds a before it. Splitting the wrapper's sum would give
  //    1e308 + 1e308 = +Inf before -1e308 arrives.
  {
    const double lp = model_lp("sink_twosum_ab", R"(
functions {
  real wrap_lpdf(vector y, real mu, real a, real b) {
    return normal_lpdf(y | mu, 1) + a + b;
  }
}
data { int N; vector[N] y; }
parameters { real mu; real a; real b; }
model {
  target += a;
  target += wrap_lpdf(y | mu, a, b);
}
)",
                               data, {0.0, 1e308, -1e308});
    expect_true("sink twosum: a + wrapper(+a, -a) stays finite, got " +
                    std::to_string(lp),
                std::isfinite(lp) && lp == 1e308);
  }
  // 2. Rule 3: the wrapper adds a bounded constant, which Rule 1 may split
  //    off, to the density. The density's own sum of three terms near
  //    -0.6e308 overflows to -Inf, so the target is -Inf whatever came
  //    before. Adding the loop's terms to a target of 1e308 one by one
  //    would instead stay finite. (A wrapper that returns only the density
  //    becomes a direct `target += normal_lpdf(...)`, which the stdlib
  //    inliner handles before this pass runs.)
  std::string yb = "[";
  for (int k = 0; k < 40; ++k)
    yb +=
        (k ? "," : "") + std::string(k < 3 ? "1.0954451150103322e154" : "0.25");
  yb += "]";
  const std::string data_big = "{\"N\": 40, \"y\": " + yb + "}";
  {
    const double lp = model_lp("sink_twosum_rule3", R"(
functions {
  real wrap_lpdf(vector y, real mu) { return normal_lpdf(y | mu, 1) + 0.5; }
}
data { int N; vector[N] y; }
parameters { real mu; real c; }
model {
  target += c;
  target += wrap_lpdf(y | mu);
}
)",
                               data_big, {0.0, 1e308});
    expect_true(
        "sink twosum: wrapper sum overflows to -Inf, got " + std::to_string(lp),
        lp == -kInf);
  }
  // 3. Two reductions in one wrapper: each sums to about -1.2e308 (two
  //    terms near -0.6e308), so their sum and the wrapper are -Inf; adding
  //    both loops' terms to the target from 1e308 would stay finite.
  std::string y2 = "[";
  for (int k = 0; k < 40; ++k)
    y2 +=
        (k ? "," : "") + std::string(k < 2 ? "1.0954451150103322e154" : "0.25");
  y2 += "]";
  const std::string data_two = "{\"N\": 40, \"y\": " + y2 + "}";
  {
    const double lp = model_lp("sink_twosum_two", R"(
functions {
  real wrap_lpdf(vector y, real mu) {
    return normal_lpdf(y | mu, 1) + normal_lpdf(y | -mu, 1);
  }
}
data { int N; vector[N] y; }
parameters { real mu; real c; }
model {
  target += c;
  target += wrap_lpdf(y | mu);
}
)",
                               data_two, {0.0, 1e308});
    expect_true("sink twosum: two reductions overflow to -Inf, got " +
                    std::to_string(lp),
                lp == -kInf);
  }
  // 4. Rule 1 splits a sum of two conditionals into one TargetAdd each.
  //    Each conditional has a reduction in one arm and a parameter in the
  //    other. At mu = 0 both take the parameter arm, so the wrapper returns
  //    a + b = 1e308 - 1e308 = 0 and the target stays 1e308. If both arms
  //    of each conditional were not bounded, the split would add +1e308 to
  //    the target first and give +Inf.
  {
    const double lp = model_lp("sink_twosum_if_if", R"(
functions {
  real wrap_lpdf(vector y, real mu, real a, real b) {
    return (mu > 5 ? normal_lpdf(y | mu, 1) : a)
           + (mu > 6 ? normal_lpdf(y | -mu, 1) : b);
  }
}
data { int N; vector[N] y; }
parameters { real mu; real a; real b; real c; }
model {
  target += c;
  target += wrap_lpdf(y | mu, a, b);
}
)",
                               data, {0.0, 1e308, -1e308, 1e308});
    expect_true(
        "sink twosum: c + (if1 + if2) at +1e308 / -1e308 stays "
        "finite, got " +
            std::to_string(lp),
        lp == 1e308);
  }
  // 5. Case 3 with the logistic CDFs, whose terms have no bound and whose
  //    TwoSum loops sit in the branches of their support tests: their
  //    gradient moves into the forward loops (plan_reduce_loops), but each
  //    sum still reaches the target whole. Two terms near -0.6e308 in each
  //    give a wrapper of -Inf, so the target is -Inf, not 1e308 - 2.4e308.
  {
    std::string yl = "[";
    for (int k = 0; k < 64; ++k)
      yl += (k ? "," : "") + std::string(k < 2 ? "6e307" : "0.25");
    yl += "]";
    const double lp = model_lp("sink_twosum_logistic", R"(
functions {
  real wrap_lpdf(vector y, real mu) {
    return logistic_lccdf(y | mu, 1) + logistic_lcdf(-y | mu, 1);
  }
}
data { int N; vector[N] y; }
parameters { real mu; real c; }
model {
  target += c;
  target += wrap_lpdf(y | mu);
}
)",
                               "{\"N\": 64, \"y\": " + yl + "}", {0.0, 1e308});
    expect_true("sink twosum: logistic wrapper overflows to -Inf, got " +
                    std::to_string(lp),
                lp == -kInf);
  }
}

void check_model_vm_jit_bitwise(const std::string& tag,
                                const std::shared_ptr<const StanLirProgram>& p,
                                const std::vector<double>& q,
                                bool require_native = false) {
  auto bit_eq = [](double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (a == 0.0 && b == 0.0) return true;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof ua);
    std::memcpy(&ub, &b, sizeof ub);
    return ua == ub;
  };
  const int64_t np = (int64_t)q.size();
  expect_true(tag + ": q size matches n_inputs", np == p->n_inputs());
  const size_t n_out = static_cast<size_t>(p->n_outputs());
  std::vector<double> g_vm(np, 0.0), g_jit(np, 0.0);
  double lp_vm = 0.0, lp_jit = 0.0;
  bool vm_threw = false, jit_threw = false;
  {
    StanLirRunner rvm(p, /*allow_native=*/false);
    std::vector<double> out(n_out, 0.0);
    try {
      lp_vm = rvm.gradient(nullptr, q.data(), out.data(), g_vm.data());
    } catch (const std::exception&) {
      vm_threw = true;
    }
  }
  {
    const JitCompile prev_compile = jit_compile_default();
    if (require_native) set_jit_compile_default(JitCompile::Inline);
    StanLirRunner rjit(p, /*allow_native=*/true);
    std::vector<double> out(n_out, 0.0);
    const int runs = (require_native && jit_available()) ? 16 : 1;
    try {
      for (int r = 0; r < runs; ++r) {
        lp_jit = rjit.gradient(nullptr, q.data(), out.data(), g_jit.data());
        if (rjit.gradient_engine() == Engine::Native) break;
      }
    } catch (const std::exception&) {
      jit_threw = true;
    }
    if (require_native) {
      set_jit_compile_default(prev_compile);
      if (jit_available() && !jit_threw)
        expect_true(tag + ": ran on native JIT",
                    rjit.gradient_engine() == Engine::Native);
    }
  }
  expect_true(tag + ": throw parity", vm_threw == jit_threw);
  if (vm_threw) return;
  expect_true(tag + ": lp bitwise match", bit_eq(lp_vm, lp_jit));
  for (int64_t i = 0; i < np; ++i) {
    expect_true(tag + ": grad[" + std::to_string(i) + "] bitwise match",
                bit_eq(g_vm[(size_t)i], g_jit[(size_t)i]));
    if (!bit_eq(g_vm[(size_t)i], g_jit[(size_t)i])) break;
  }
}

void test_wave2b_row_panel_codex_r1() {
  // 1. Scalar additive offset (Add/Sub) must stay outside the panel loop so
  //    constants and active offsets are applied once overall, not per panel.
  for (const BinaryOp bop : {BinaryOp::Add, BinaryOp::Sub}) {
    for (const bool active_c : {false, true}) {
      constexpr int64_t N = 8192, ca = 4;
      Prog p = build([&](Builder& b) {
        const ValueId x = b.param(Type::vec(N * ca), false, false);
        const ValueId beta = b.param(Type::vec(ca), true, true);
        KernelSite ms;
        expect_true("r1_offset: bind OP_MATVEC",
                    bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                     nullptr, &ms));
        const ValueId mv = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                         {Type::vec(N)})[0];
        KernelSite ds;
        expect_true("r1_offset: bind OP_DOT",
                    bind_kernel_site(OP_DOT, 0, {N, N}, 1, {}, nullptr, &ds));
        const ValueId d = b.call_kernel(b.add_site(std::move(ds)), {mv, mv},
                                        {Type::scalar()})[0];
        const ValueId c =
            active_c ? b.param(Type::scalar(), true, true) : b.constant(3.0);
        b.target_add(b.binary(bop, d, c));
      });
      p.m.functions[p.fn].role = FunctionRole::LogProb;
      const std::string tag = std::string("r1_offset_") +
                              (bop == BinaryOp::Add ? "add" : "sub") +
                              (active_c ? "_param" : "_const");
      expect_true(tag + ": not tiled",
                  pass_detail_row_panel_tile(p.m, p.fn) == 0);
      std::vector<double> q((size_t)(N * ca + ca + (active_c ? 1 : 0)), 0.0);
      for (int64_t i = 0; i < N * ca; ++i)
        q[(size_t)i] = 0.05 * std::sin(0.13 * (double)(i + 1));
      for (int64_t i = 0; i < ca; ++i)
        q[(size_t)(N * ca + i)] = 0.2 * std::cos(0.37 * (double)(i + 1));
      if (active_c) q.back() = 3.0;
      auto cm = compile(p, true);
      const Outcome o = evaluate(*cm, q);
      expect_true(tag + ": no throw", !o.threw);
      double expected = 0.0;
      for (int64_t r = 0; r < N; ++r) {
        double s = 0.0;
        for (int64_t k = 0; k < ca; ++k)
          s += q[(size_t)(k * N + r)] * q[(size_t)(N * ca + k)];
        expected += s * s;
      }
      expected += (bop == BinaryOp::Add ? 3.0 : -3.0);
      expect_true(tag + ": exact lp", std::abs(o.lp - expected) < 1e-10);
      if (active_c) {
        expect_true(tag + ": exact d/dc",
                    std::abs(o.grad.back() -
                             (bop == BinaryOp::Add ? 1.0 : -1.0)) < 1e-12);
      }
    }
  }

  // 2. Multiplicative CDFs (_cdf) must NOT be sunk as additive panel terms.
  {
    constexpr int64_t N = 8192, ca = 3;
    Prog p = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      KernelSite ms;
      expect_true("r1_cdf: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId mv = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                       {Type::vec(N)})[0];
      KernelSite cs;
      expect_true(
          "r1_cdf: bind OP_NORMAL_CDF",
          bind_kernel_site(OP_NORMAL_CDF, DensityMode{7, false, false}.byte(),
                           {N, 1, 1}, 1, {}, nullptr, &cs));
      cs.adjoint_mask = 1u;
      const ValueId lp = b.call_kernel(b.add_site(std::move(cs)),
                                       {mv, b.constant(0.0), b.constant(1.0)},
                                       {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    Prog before = p;
    expect_true("r1_cdf: normal_cdf not tiled",
                pass_detail_row_panel_tile(p.m, p.fn) == 0);
    std::vector<double> q((size_t)(N * ca + ca), 0.0);
    for (int64_t i = 0; i < N * ca; ++i)
      q[(size_t)i] = 0.02 * std::sin(0.19 * (double)(i + 1));
    for (int64_t i = 0; i < ca; ++i) q[(size_t)(N * ca + i)] = 0.05;
    check_parity("r1_cdf_vm", before, p, {q}, 0.0, false);
    check_parity("r1_cdf_jit", before, p, {q}, 0.0, true);
  }

  // 3. Chained OP_GEMM -> OP_MATVEC -> OP_NORMAL_LPDF with m.sites at exact
  //    capacity (forcing reallocation during resolve_in / slice_ext).
  {
    constexpr int64_t N = 600, ca = 4, cb = 3;
    Prog p = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), false, false);
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId w1 = b.param(Type::vec(ca * cb), true, true);
      const ValueId w2 = b.param(Type::vec(cb), true, true);
      KernelSite gs;
      expect_true("r1_sites: bind OP_GEMM",
                  bind_kernel_site(OP_GEMM, 0, {N * ca, ca * cb}, N * cb,
                                   {N, ca, cb}, nullptr, &gs));
      const ValueId h = b.call_kernel(b.add_site(std::move(gs)), {x, w1},
                                      {Type::vec(N * cb)})[0];
      KernelSite ms;
      expect_true("r1_sites: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * cb, cb}, N, {N, cb},
                                   nullptr, &ms));
      const ValueId mu =
          b.call_kernel(b.add_site(std::move(ms)), {h, w2}, {Type::vec(N)})[0];
      KernelSite ds;
      expect_true(
          "r1_sites: bind OP_NORMAL_LPDF",
          bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                           {N, N, 1}, 1, {}, nullptr, &ds));
      ds.adjoint_mask = 2u;
      const ValueId lp =
          b.call_kernel(b.add_site(std::move(ds)), {y, mu, b.constant(1.0)},
                        {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    Prog before = p;
    // Force m.sites capacity == size so any push_back triggers reallocation.
    {
      std::vector<KernelSite> exact(p.m.sites);
      p.m.sites.swap(exact);
    }
    expect_true("r1_sites: exact capacity",
                p.m.sites.capacity() == p.m.sites.size());
    expect_true("r1_sites: tiled cleanly",
                pass_detail_row_panel_tile(p.m, p.fn) >= 1);
    std::vector<double> q((size_t)(N + N * ca + ca * cb + cb), 0.0);
    for (size_t i = 0; i < q.size(); ++i)
      q[i] = 0.08 * std::sin(0.23 * (double)(i + 1));
    check_parity("r1_sites_vm", before, p, {q}, 1e-11, false);
    check_parity("r1_sites_jit", before, p, {q}, 1e-11, true);
  }

  // 4. Downstream OP_MATVEC whose contracted RHS has length == N must NOT
  //    slice operand 1 across row panels.
  {
    constexpr int64_t N = 512, ca = 2;
    Prog p = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId w1 = b.param(Type::vec(ca * N), true, true);
      const ValueId rhs = b.param(Type::vec(N), true, true);
      KernelSite gs;
      expect_true("r1_rhs: bind OP_GEMM",
                  bind_kernel_site(OP_GEMM, 0, {N * ca, ca * N}, N * N,
                                   {N, ca, N}, nullptr, &gs));
      const ValueId h = b.call_kernel(b.add_site(std::move(gs)), {x, w1},
                                      {Type::vec(N * N)})[0];
      KernelSite ms;
      expect_true(
          "r1_rhs: bind OP_MATVEC",
          bind_kernel_site(OP_MATVEC, 0, {N * N, N}, N, {N, N}, nullptr, &ms));
      const ValueId mu =
          b.call_kernel(b.add_site(std::move(ms)), {h, rhs}, {Type::vec(N)})[0];
      KernelSite ds;
      expect_true("r1_rhs: bind OP_DOT",
                  bind_kernel_site(OP_DOT, 0, {N, N}, 1, {}, nullptr, &ds));
      const ValueId lp = b.call_kernel(b.add_site(std::move(ds)), {mu, mu},
                                       {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    Prog before = p;
    expect_true("r1_rhs: tiled cleanly",
                pass_detail_row_panel_tile(p.m, p.fn) >= 1);
    std::vector<double> q((size_t)(N * ca + ca * N + N), 0.0);
    for (size_t i = 0; i < q.size(); ++i)
      q[i] = 0.04 * std::cos(0.11 * (double)(i + 1));
    check_parity("r1_rhs_vm", before, p, {q}, 1e-11, false);
    check_parity("r1_rhs_jit", before, p, {q}, 1e-11, true);
  }

  // 5. Effect ordering: never sink a throwing density past an intervening Print
  //    (or Reject) before TargetAdd.
  {
    constexpr int64_t N = 8192, ca = 3;
    Prog p = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), false, false);
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      KernelSite ms;
      expect_true("r1_eff: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId mu = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                       {Type::vec(N)})[0];
      KernelSite ds;
      expect_true(
          "r1_eff: bind OP_NORMAL_LPDF",
          bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                           {N, N, 1}, 1, {}, nullptr, &ds));
      ds.may_throw = true;
      ds.adjoint_mask = 6u;
      const ValueId lp = b.call_kernel(b.add_site(std::move(ds)),
                                       {y, mu, sigma}, {Type::scalar()})[0];
      b.print("mid ", {sigma});
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    expect_true("r1_eff: throwing density not sunk past Print",
                pass_detail_row_panel_tile(p.m, p.fn) == 0);
  }
}

void test_wave2b_row_panel_codex_r2() {
  // 1. Scalar multiplier invariance must be validated AFTER DAG traversal:
  //    dot_self(-v) * dot_self(exp(v)) multiplies two whole-vector sums and
  //    must NOT be rewritten into a sum of panel-local products.
  {
    constexpr int64_t N = 4096, ca = 4;
    Prog p = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      KernelSite ms;
      expect_true("r2_cross_mul: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId v = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                      {Type::vec(N)})[0];
      const ValueId nv = b.unary(UnaryOp::Neg, v);
      const ValueId ev = b.unary(UnaryOp::Exp, v);
      KernelSite d1s, d2s;
      expect_true("r2_cross_mul: bind OP_DOT 1",
                  bind_kernel_site(OP_DOT, 0, {N, N}, 1, {}, nullptr, &d1s));
      expect_true("r2_cross_mul: bind OP_DOT 2",
                  bind_kernel_site(OP_DOT, 0, {N, N}, 1, {}, nullptr, &d2s));
      const ValueId d1 = b.call_kernel(b.add_site(std::move(d1s)), {nv, nv},
                                       {Type::scalar()})[0];
      const ValueId d2 = b.call_kernel(b.add_site(std::move(d2s)), {ev, ev},
                                       {Type::scalar()})[0];
      b.target_add(b.binary(BinaryOp::Mul, d1, d2));
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    expect_true("r2_cross_mul: not tiled",
                pass_detail_row_panel_tile(p.m, p.fn) == 0);
    std::vector<double> q((size_t)(N * ca + ca), 0.0);
    for (int64_t i = 0; i < N * ca; ++i)
      q[(size_t)i] = 0.05 * std::sin(0.17 * (double)(i + 1));
    for (int64_t i = 0; i < ca; ++i)
      q[(size_t)(N * ca + i)] = 0.25 * std::cos(0.31 * (double)(i + 1));
    double s1 = 0.0, s2 = 0.0;
    for (int64_t r = 0; r < N; ++r) {
      double vr = 0.0;
      for (int64_t k = 0; k < ca; ++k)
        vr += q[(size_t)(k * N + r)] * q[(size_t)(N * ca + k)];
      s1 += (-vr) * (-vr);
      const double evr = std::exp(vr);
      s2 += evr * evr;
    }
    const double expected = s1 * s2;
    auto cm = compile(p, true);
    const Outcome o = evaluate(*cm, q);
    expect_true("r2_cross_mul: no throw", !o.threw);
    expect_true("r2_cross_mul: exact product of sums",
                std::abs(o.lp - expected) <= 1e-10 * std::abs(expected));
  }

  // 2. Finite-support density with a whole-call support guard
  //    (uniform_lpdf(X * beta | 0, upper)): out-of-support last element must
  //    still short-circuit every element's pullback to zero.
  {
    constexpr int64_t N = 8192, ca = 3;
    Prog p = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      const ValueId upper = b.param(Type::scalar(), true, true);
      KernelSite ms;
      expect_true("r2_unif: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId v = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                      {Type::vec(N)})[0];
      KernelSite us;
      expect_true(
          "r2_unif: bind OP_UNIFORM_LPDF",
          bind_kernel_site(OP_UNIFORM_LPDF, DensityMode{7, false, false}.byte(),
                           {N, 1, 1}, 1, {}, nullptr, &us));
      us.adjoint_mask = 5u;  // y (bit 0) and upper (bit 2) active
      const ValueId lp =
          b.call_kernel(b.add_site(std::move(us)), {v, b.constant(0.0), upper},
                        {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    expect_true("r2_unif: uniform_lpdf not tiled",
                pass_detail_row_panel_tile(p.m, p.fn) == 0);
    std::vector<double> q((size_t)(N * ca + ca + 1), 0.0);
    // Rows 0..N-2 give v[r] = 0.5 in [0, 1.0]; row N-1 gives v[N-1] = 2.0 > 1.0
    for (int64_t r = 0; r < N; ++r) q[(size_t)r] = (r == N - 1) ? 2.0 : 0.5;
    q[(size_t)(N * ca)] = 1.0;  // beta[0]
    q.back() = 1.0;             // upper
    auto cm = compile(p, true);
    const Outcome o = evaluate(*cm, q);
    expect_true("r2_unif: no throw", !o.threw);
    expect_true("r2_unif: lp == -inf",
                o.lp == -std::numeric_limits<double>::infinity());
    expect_true("r2_unif: zero gradient on upper due to support short-circuit",
                o.grad.back() == 0.0);
  }

  // 3. Preserve exception ordering between two throwing sunk ops:
  //    mu = log1m(X * beta) followed by normal_lpdf(y | mu, sigma) with
  //    element N-1 violating log1m (v[N-1] > 1) and sigma = -1.0 must NOT tile,
  //    so log1m throws before normal_lpdf.
  {
    constexpr int64_t N = 8192, ca = 3;
    Prog p = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), false, false);
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      KernelSite ms;
      expect_true("r2_throw: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId v = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                      {Type::vec(N)})[0];
      const ValueId mu = b.unary(UnaryOp::Log1m, v);
      p.m.set_op_flags(OpId{static_cast<uint32_t>(p.m.num_ops() - 1)},
                       kMayThrow);
      KernelSite ds;
      expect_true(
          "r2_throw: bind OP_NORMAL_LPDF",
          bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                           {N, N, 1}, 1, {}, nullptr, &ds));
      ds.may_throw = true;
      ds.adjoint_mask = 6u;
      const ValueId lp = b.call_kernel(b.add_site(std::move(ds)),
                                       {y, mu, sigma}, {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    expect_true("r2_throw: 2 throwing sunk ops not tiled",
                pass_detail_row_panel_tile(p.m, p.fn) == 0);
    std::vector<double> q((size_t)(N + N * ca + ca + 1), 0.0);
    for (int64_t r = 0; r < N; ++r)
      q[(size_t)(N + r)] = (r == N - 1) ? 1.5 : 0.2;
    q[(size_t)(N + N * ca)] = 1.0;  // beta[0]
    q.back() = -1.0;                // invalid negative sigma
    auto cm = compile(p, true);
    const Outcome o = evaluate(*cm, q);
    expect_true("r2_throw: throws", o.threw);
    expect_true("r2_throw: log1m throws before normal_lpdf, got " + o.error,
                o.error.find("log1m") != std::string::npos);
  }

  // 4. Single-column OP_MATVEC + add + normal_lpdf (prophet-like shape):
  //    do NOT tile below 64 KB (e.g. N=1169, total_cols=2 -> 18.7 KB); DO tile
  //    at >= 64 KB (N=4096, total_cols=2 -> 64 KB).
  for (const int N : {1169, 4096}) {
    constexpr int ca = 4;
    Prog p = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), false, false);
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId off = b.param(Type::vec(N), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      KernelSite ms;
      expect_true("r2_matvec_gate: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId xb = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                       {Type::vec(N)})[0];
      const ValueId mu = b.binary(BinaryOp::Add, off, xb);
      KernelSite ds;
      expect_true(
          "r2_matvec_gate: bind OP_NORMAL_LPDF",
          bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                           {N, N, 1}, 1, {}, nullptr, &ds));
      ds.adjoint_mask = 6u;
      const ValueId lp = b.call_kernel(b.add_site(std::move(ds)),
                                       {y, mu, sigma}, {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    const int tiled = pass_detail_row_panel_tile(p.m, p.fn);
    if (N < 4096)
      expect_true("r2_matvec_gate: N=1169 not tiled", tiled == 0);
    else
      expect_true("r2_matvec_gate: N=4096 tiled", tiled >= 1);
  }
}

void test_wave2b_row_panel_cat_logit() {
  // 1. tanh(X*A)*B -> categorical_logit with non-divisible N=600 (full panels
  //    + tail panel).
  const int N = 600, M = 8, J = 6, K = 4;
  std::string x_json = "[";
  for (int r = 0; r < N; ++r) {
    x_json += (r ? ",[" : "[");
    for (int c = 0; c < M; ++c) {
      const double v = 0.25 * std::sin(0.31 * (r + 1) + 1.17 * (c + 1));
      x_json += (c ? "," : "") + std::to_string(v);
    }
    x_json += "]";
  }
  x_json += "]";
  std::string y_json = "[";
  for (int r = 0; r < N; ++r)
    y_json += (r ? "," : "") + std::to_string((r % K) + 1);
  y_json += "]";
  const std::string data = "{\"N\":" + std::to_string(N) +
                           ",\"M\":" + std::to_string(M) +
                           ",\"K\":" + std::to_string(K) + ",\"x\":" + x_json +
                           ",\"y\":" + y_json + "}";
  const std::string code = R"(
data {
  int<lower=1> N;
  int<lower=1> M;
  int<lower=2> K;
  matrix[N, M] x;
  array[N] int<lower=1, upper=K> y;
}
transformed data {
  int J = 6;
  vector[N] ones = rep_vector(1.0, N);
  matrix[N, M + 1] x1 = append_col(ones, x);
}
parameters {
  matrix[M, J] alpha;
  matrix[J, K - 1] beta;
  row_vector[J] alpha1;
  row_vector[K - 1] beta1;
}
model {
  matrix[N, K] v = append_col(
      ones,
      append_col(ones, tanh(x1 * append_row(alpha1, alpha)))
          * append_row(beta1, beta));
  alpha1 ~ normal(0, 1);
  beta1 ~ normal(0, 1);
  to_vector(alpha) ~ normal(0, 1);
  to_vector(beta) ~ normal(0, 1);
  for (n in 1:N) y[n] ~ categorical_logit(v[n]');
}
)";
  const StancResult sr =
      embedded_stanc_compile(code.c_str(), "wave2b_rp_cat.stan", nullptr, 0, 0);
  expect_true("wave2b_rp_cat: stanc3 ok", sr.mir.has_value());
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  const auto& prog = cm.program.program;
  const Module& m = *prog->module;
  int n_rp_plain = 0, n_rp_ad = 0;
  for (OpId oi : m.region(m.functions[prog->plain_fn].body).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && (op.law & kForRowPanel)) ++n_rp_plain;
  }
  const uint32_t ad_fn =
      prog->ad.fwdbwd_fn != kNone ? prog->ad.fwdbwd_fn : prog->ad.bwd_fn;
  for (OpId oi : m.region(m.functions[ad_fn].body).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && (op.law & kForRowPanel)) ++n_rp_ad;
  }
  expect_true("wave2b_rp_cat: kForRowPanel emitted in plain_fn",
              n_rp_plain >= 1);
  expect_true("wave2b_rp_cat: kForRowPanel fused in FwdBwd", n_rp_ad >= 1);
  const size_t n_params = M * J + J * (K - 1) + J + (K - 1);
  std::vector<double> q(n_params, 0.0);
  for (size_t i = 0; i < n_params; ++i)
    q[i] = 0.1 * std::cos(0.43 * (double)(i + 1));
  check_model_vm_jit_bitwise("wave2b_rp_cat_finite", prog, q);
  // Non-finite rejection parity: NaN/Inf logit parameter must throw in both.
  std::vector<double> q_bad = q;
  q_bad[0] = std::numeric_limits<double>::infinity();
  check_model_vm_jit_bitwise("wave2b_rp_cat_inf", prog, q_bad);
  q_bad[0] = std::numeric_limits<double>::quiet_NaN();
  check_model_vm_jit_bitwise("wave2b_rp_cat_nan", prog, q_bad);

  // 2. Escape safety: (a) a LogProb function whose matrix[N, K] v escapes
  //    into fn.results MUST NOT be tiled; (b) write_array for a model with
  //    `transformed parameters { matrix[N, K] v = ...; }` MUST NOT be tiled
  //    and still evaluates bit-identically across VM and JIT.
  {
    ValueId esc_v{};
    Prog esc_p = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(256 * 4));
      const ValueId w = b.param(Type::vec(4 * 3));
      KernelSite gs;
      expect_true("bind OP_GEMM for escape test",
                  bind_kernel_site(OP_GEMM, 0, {256 * 4, 4 * 3}, 256 * 3,
                                   {256, 4, 3}, nullptr, &gs));
      esc_v = b.call_kernel(b.add_site(std::move(gs)), {x, w},
                            {Type::vec(256 * 3)})[0];
      b.target_add(b.reduce(ReduceOp::Sum, esc_v));
    });
    esc_p.m.functions[esc_p.fn].results.push_back(esc_v);
    esc_p.m.functions[esc_p.fn].role = FunctionRole::LogProb;
    expect_true("wave2b_rp_esc: fn.results escape not tiled",
                pass_detail_row_panel_tile(esc_p.m, esc_p.fn) == 0);
  }
  const std::string esc_code = R"(
data {
  int<lower=1> N;
  int<lower=1> M;
  int<lower=2> K;
  matrix[N, M] x;
  array[N] int<lower=1, upper=K> y;
}
transformed data {
  int J = 6;
  vector[N] ones = rep_vector(1.0, N);
  matrix[N, M + 1] x1 = append_col(ones, x);
}
parameters {
  matrix[M, J] alpha;
  matrix[J, K - 1] beta;
  row_vector[J] alpha1;
  row_vector[K - 1] beta1;
}
transformed parameters {
  matrix[N, K] v = append_col(
      ones,
      append_col(ones, tanh(x1 * append_row(alpha1, alpha)))
          * append_row(beta1, beta));
}
model {
  for (n in 1:N) y[n] ~ categorical_logit(v[n]');
}
)";
  const StancResult sr_esc = embedded_stanc_compile(
      esc_code.c_str(), "wave2b_rp_esc.stan", nullptr, 0, 0);
  expect_true("wave2b_rp_esc: stanc3 ok", sr_esc.mir.has_value());
  CompiledModel cm_esc =
      compile_model(*sr_esc.mir, DataMap::from_json(data), 1);
  if (cm_esc.program.program->wa_fn != kNone) {
    const Module& me = *cm_esc.program.program->module;
    int n_rp_wa = 0;
    for (OpId oi :
         me.region(me.functions[cm_esc.program.program->wa_fn].body).ops) {
      const Op op = me.op(oi);
      if (op.kind == OpKind::For && (op.law & kForRowPanel)) ++n_rp_wa;
    }
    expect_true("wave2b_rp_esc: write_array not tiled", n_rp_wa == 0);
  }
  check_model_vm_jit_bitwise("wave2b_rp_esc_tp_parity", cm_esc.program.program,
                             q);
}

void test_wave2b_producer_consumer_fusion() {
  // 1. Direct pure producer->consumer fusion: mu[n] = a + b * x[n];
  //    for (n in 1:N) y[n] ~ normal(mu[n], sigma) -> 1 fused kForBlock loop,
  //    zero O(N) mu buffer.
  const int N = 256, G = 8;
  std::string g_json = "[", x_json = "[", y_json = "[";
  for (int i = 0; i < N; ++i) {
    g_json += (i ? "," : "") + std::to_string((i % G) + 1);
    x_json += (i ? "," : "") + std::to_string(0.01 * (i - 128));
    y_json += (i ? "," : "") + std::to_string(std::sin(0.17 * i));
  }
  g_json += "]";
  x_json += "]";
  y_json += "]";
  const std::string data = "{\"N\":" + std::to_string(N) +
                           ",\"G\":" + std::to_string(G) + ",\"g\":" + g_json +
                           ",\"x\":" + x_json + ",\"y\":" + y_json + "}";
  const std::string st_code = R"(
data {
  int<lower=1> N;
  int<lower=1> G;
  array[N] int<lower=1, upper=G> g;
  vector[N] x;
  vector[N] y;
}
parameters {
  vector[G] a;
  vector[G] b;
  real<lower=0> sigma;
}
model {
  vector[N] mu;
  for (n in 1:N) mu[n] = a[g[n]] + b[g[n]] * x[n];
  y ~ student_t(3, mu, sigma);
}
)";
  const StancResult sr = embedded_stanc_compile(
      st_code.c_str(), "wave2b_mu_st.stan", nullptr, 0, 0);
  expect_true("wave2b_mu_st: stanc3 ok", sr.mir.has_value());
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  const auto& prog = cm.program.program;
  const Module& m = *prog->module;
  int n_prod_loops = 0, n_block_loops = 0;
  for (OpId oi : m.region(m.functions[prog->plain_fn].body).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && op.n_out > 0) ++n_prod_loops;
    if (op.kind == OpKind::For && (op.law & kForBlock)) ++n_block_loops;
  }
  expect_true("wave2b_mu_st: zero n_out>0 producer loops left",
              n_prod_loops == 0);
  expect_true("wave2b_mu_st: fused into kForBlock loop", n_block_loops >= 1);
  std::vector<double> q(2 * G + 1, 0.25);
  q.back() = 0.0;
  check_model_vm_jit_bitwise("wave2b_mu_st", prog, q);
}

void test_wave2b_streaming_lse_k12() {
  const int N = 200, K = 12;
  std::string y_json = "[";
  for (int i = 0; i < N; ++i)
    y_json += (i ? "," : "") + std::to_string(0.05 * (i - 100));
  y_json += "]";
  const std::string data = "{\"K\":" + std::to_string(K) +
                           ",\"N\":" + std::to_string(N) + ",\"y\":" + y_json +
                           "}";
  const std::string code = R"(
data {
  int<lower=1> K;
  int<lower=1> N;
  array[N] real y;
}
parameters {
  simplex[K] theta;
  array[K] real mu;
  array[K] real<lower=0, upper=10> sigma;
}
model {
  array[K] real ps;
  mu ~ normal(0, 10);
  for (n in 1:N) {
    for (k in 1:K) {
      ps[k] = log(theta[k]) + normal_lpdf(y[n] | mu[k], sigma[k]);
    }
    target += log_sum_exp(ps);
  }
}
)";
  const StancResult sr =
      embedded_stanc_compile(code.c_str(), "wave2b_mix12.stan", nullptr, 0, 0);
  expect_true("wave2b_mix12: stanc3 ok", sr.mir.has_value());
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  const auto& prog = cm.program.program;
  const Module& m = *prog->module;
  int n_lse_calls = 0, n_block_loops = 0;
  std::function<void(RegionId)> scan = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::CallKernel &&
          m.sites[op.aux].opcode == OP_LOG_SUM_EXP)
        ++n_lse_calls;
      if (op.kind == OpKind::For && (op.law & kForBlock)) ++n_block_loops;
      for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
    }
  };
  scan(m.functions[prog->plain_fn].body);
  expect_true("wave2b_mix12: zero OP_LOG_SUM_EXP kernel calls",
              n_lse_calls == 0);
  expect_true("wave2b_mix12: lowered to kForBlock", n_block_loops >= 1);
  const size_t n_params = (K - 1) + K + K;
  std::vector<double> q(n_params, 0.0);
  for (size_t i = 0; i < n_params; ++i)
    q[i] = 0.2 * std::sin(0.51 * (double)(i + 1));
  check_model_vm_jit_bitwise("wave2b_mix12", prog, q);
}

void test_binomial_propto_drops_lchoose() {
  const std::string data = R"({"N":[10,5,10,5],"y":[9,4,8,5]})";
  const char* const cases[] = {
      R"(
data { array[4] int N; array[4] int y; }
parameters { vector[4] a; }
model {
  vector[4] p = inv_logit(a);
  y ~ binomial(N, p);
}
)",
      R"(
data { array[4] int N; array[4] int y; }
parameters { vector[4] a; }
model { y ~ binomial_logit(N, a); }
)",
      R"(
data { array[4] int N; array[4] int y; }
parameters { real<lower=0> alpha; real<lower=0> beta; }
model { y ~ beta_binomial(N, alpha, beta); }
)",
  };
  for (int i = 0; i < 3; ++i) {
    const StancResult sr =
        embedded_stanc_compile(cases[i], "binom_propto.stan", nullptr, 0, 0);
    expect_true("binom_propto: stanc3 ok", sr.mir.has_value());
    CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
    const auto& prog = cm.program.program;
    const Module& m = *prog->module;
    int n_lchoose = 0;
    std::function<void(RegionId)> scan = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::CallKernel &&
            m.sites[op.aux].opcode == OP_LCHOOSE)
          ++n_lchoose;
        for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
      }
    };
    scan(m.functions[prog->plain_fn].body);
    expect_true("binom_propto case " + std::to_string(i) +
                    ": zero OP_LCHOOSE calls in log_prob (got " +
                    std::to_string(n_lchoose) + ")",
                n_lchoose == 0);
  }
  // Guarded user-defined @vectorize densities also drop OP_LCHOOSE via
  // structural prove_no_throw (no special-case allow_checked_const_math).
  {
    const char* const guarded_udf = R"(
functions {
  @vectorize real gd_lpdf(real y, real N, real mu) {
    if (N < 0 || y < 0 || y > N) reject("out of domain");
    return -square(mu) + lchoose(N, y);
  }
}
data { vector[4] N; vector[4] y; }
parameters { real mu; }
model { y ~ gd(N, mu); }
)";
    const StancResult sr = embedded_stanc_compile(
        guarded_udf, "udf_lchoose_guarded.stan", nullptr, 0, 0);
    expect_true("udf_lchoose_guarded: stanc3 ok", sr.mir.has_value());
    CompiledModel cm = compile_model(
        *sr.mir, DataMap::from_json(R"({"N":[10,5,10,5],"y":[9,4,8,5]})"), 1);
    const auto& prog = cm.program.program;
    const Module& m = *prog->module;
    int n_lchoose = 0, n_reject = 0;
    std::function<void(RegionId)> scan = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::CallKernel &&
            m.sites[op.aux].opcode == OP_LCHOOSE)
          ++n_lchoose;
        if (op.kind == OpKind::Reject) ++n_reject;
        for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
      }
    };
    scan(m.functions[prog->plain_fn].body);
    expect_true("udf_lchoose_guarded: zero OP_LCHOOSE calls (got " +
                    std::to_string(n_lchoose) + ")",
                n_lchoose == 0);
    expect_true("udf_lchoose_guarded: valid data-only check hoisted (got " +
                    std::to_string(n_reject) + ")",
                n_reject == 0);
  }
  // Guarded user-defined @vectorize lchoose with N = y = +inf must NOT drop
  // OP_LCHOOSE: n - k + 1 is NaN and binomial_coefficient_log throws.
  {
    const char* const inf_udf = R"(
functions {
  @vectorize real gd_lpdf(real y, real N, real mu) {
    if (N < 0 || y < 0 || y > N) reject("out of domain");
    return -square(mu) + lchoose(N, y);
  }
}
transformed data {
  vector[4] N = rep_vector(positive_infinity(), 4);
  vector[4] y = N;
}
parameters { real mu; }
model { y ~ gd(N, mu); }
)";
    const StancResult sr =
        embedded_stanc_compile(inf_udf, "udf_lchoose_inf.stan", nullptr, 0, 0);
    expect_true("udf_lchoose_inf: stanc3 ok", sr.mir.has_value());
    CompiledModel cm = compile_model(*sr.mir, DataMap::from_json("{}"), 1);
    Executor ex(std::move(cm.program));
    ex.params_data()[0] = 0.2;
    double g = 0.0;
    bool threw_domain = false;
    try {
      (void)ex.gradient(&g);
    } catch (const std::domain_error& e) {
      threw_domain = std::string(e.what()).find("binomial_coefficient_log") !=
                     std::string::npos;
    }
    expect_true(
        "udf_lchoose_inf: preserves binomial_coefficient_log domain check on "
        "+inf",
        threw_domain);
  }
  // Unchecked user-defined @vectorize densities must preserve domain checks
  // on lchoose even under propto=true (y ~ d(mu)).
  {
    const char* const udf = R"(
functions {
  @vectorize real d_lpdf(real y, real mu) {
    return -square(mu) + lchoose(y, 2.0);
  }
}
data { vector[2] y; }
parameters { real mu; }
model { y ~ d(mu); }
)";
    const StancResult sr =
        embedded_stanc_compile(udf, "udf_lchoose_domain.stan", nullptr, 0, 0);
    expect_true("udf_lchoose_domain: stanc3 ok", sr.mir.has_value());
    CompiledModel cm =
        compile_model(*sr.mir, DataMap::from_json(R"({"y":[-5,-5]})"), 1);
    Executor ex(std::move(cm.program));
    ex.params_data()[0] = 0.04;
    double g = 0.0;
    bool threw_domain = false;
    try {
      (void)ex.gradient(&g);
    } catch (const std::domain_error& e) {
      threw_domain = std::string(e.what()).find("binomial_coefficient_log") !=
                     std::string::npos;
    }
    expect_true(
        "udf_lchoose_domain: preserves binomial_coefficient_log domain check",
        threw_domain);
  }
  // Unconditional top-level data-only If check: dropped when valid, kept with
  // exact error order when invalid (parameter error before data error).
  {
    const char* const top_chk = R"(
data { int d; }
parameters { real sigma; }
model {
  if (sigma <= 0) reject("param_err");
  if (d < 0) reject("data_err");
  target += -square(sigma);
}
)";
    const StancResult sr =
        embedded_stanc_compile(top_chk, "top_data_check.stan", nullptr, 0, 0);
    expect_true("top_data_check: stanc3 ok", sr.mir.has_value());
    // Valid data: data_err check is dropped from log_prob.
    {
      CompiledModel cm =
          compile_model(*sr.mir, DataMap::from_json(R"({"d":3})"), 1);
      const Module& m = *cm.program.program->module;
      int n_reject = 0;
      std::function<void(RegionId)> scan = [&](RegionId r) {
        for (OpId oi : m.region(r).ops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::Reject) ++n_reject;
          for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
        }
      };
      scan(m.functions[cm.program.program->plain_fn].body);
      expect_true("top_data_check valid: only param reject remains (got " +
                      std::to_string(n_reject) + ")",
                  n_reject == 1);
    }
    // Invalid data: param_err fires first when sigma <= 0, data_err when > 0.
    {
      CompiledModel cm =
          compile_model(*sr.mir, DataMap::from_json(R"({"d":-1})"), 1);
      Executor ex(std::move(cm.program));
      double g = 0.0;
      ex.params_data()[0] = -2.0;
      std::string msg1;
      try {
        (void)ex.gradient(&g);
      } catch (const std::domain_error& e) {
        msg1 = e.what();
      }
      expect_true(
          "top_data_check invalid: param_err fires first (" + msg1 + ")",
          msg1.find("param_err") != std::string::npos);
      ex.params_data()[0] = 2.0;
      std::string msg2;
      try {
        (void)ex.gradient(&g);
      } catch (const std::domain_error& e) {
        msg2 = e.what();
      }
      expect_true(
          "top_data_check invalid: data_err fires second (" + msg2 + ")",
          msg2.find("data_err") != std::string::npos);
    }
  }
  // Nested invariant reject guard hoists out of a runs_once loop, and stays
  // inside a possible zero-trip loop.
  for (bool known_nonempty : {true, false}) {
    Prog p = build([&](Builder& b) {
      const ValueId a = b.param(Type::scalar(), true, true);
      const ValueId c = b.param(Type::scalar(), true, true);
      const ValueId hi = known_nonempty ? b.constant_i32(4)
                                        : b.data(Type::scalar(Elem::I32), 0);
      b.for_loop(
          b.constant_i32(1), hi, {}, [&](ValueId, const std::vector<ValueId>&) {
            const ValueId ca =
                b.emit1(OpKind::Cmp, (uint16_t)CmpOp::Lt, {a, b.constant(0.0)},
                        Type::scalar(Elem::I1));
            b.if_else(
                ca,
                [&]() {
                  const ValueId cc =
                      b.emit1(OpKind::Cmp, (uint16_t)CmpOp::Lt,
                              {c, b.constant(0.0)}, Type::scalar(Elem::I1));
                  b.if_else(
                      cc,
                      [&]() {
                        b.emit(OpKind::Reject, 0, {a}, {}, 0, 0,
                               kEffect | kMayThrow);
                        return std::vector<ValueId>{};
                      },
                      [&]() { return std::vector<ValueId>{}; });
                  return std::vector<ValueId>{};
                },
                [&]() { return std::vector<ValueId>{}; });
            b.target_add(a);
            return std::vector<ValueId>{};
          });
    });
    PassStats st;
    PassOptions opt;
    opt.licm = true;
    opt.const_fold = false;
    pass_const_fold_and_licm(p.m, p.fn, opt, &st);
    int top_ifs = 0;
    for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops)
      if (p.m.op(oi).kind == OpKind::If) ++top_ifs;
    expect_count(known_nonempty ? "nested reject hoisted from runs_once loop"
                                : "nested reject stays in zero-trip loop",
                 top_ifs, known_nonempty ? 1 : 0);
  }
  // Top-level unconditional valid data-only If check is dropped by
  // pass_loop_data_hoist_and_spec directly (even without const_fold).
  {
    Prog p = build([&](Builder& b) {
      const ValueId d = b.data(Type::scalar(Elem::I32), 0);
      const ValueId bad =
          b.emit1(OpKind::Cmp, (uint16_t)CmpOp::Lt, {d, b.constant_i32(0)},
                  Type::scalar(Elem::I1));
      b.if_else(
          bad,
          [&]() {
            b.emit(OpKind::Reject, 0, {d}, {}, 0, 0, kEffect | kMayThrow);
            return std::vector<ValueId>{};
          },
          [&]() { return std::vector<ValueId>{}; });
      b.target_add(b.param(Type::scalar(), true, true));
    });
    p.m.data_pool = {5.0};
    const int rw = pass_loop_data_hoist_and_spec(p.m, p.fn, PassOptions{});
    int top_ifs = 0;
    for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops)
      if (p.m.op(oi).kind == OpKind::If) ++top_ifs;
    expect_true("top_data_if valid: dropped by hoist_and_spec (rw=" +
                    std::to_string(rw) + ", ifs=" + std::to_string(top_ifs) +
                    ")",
                top_ifs == 0);
  }
}

void test_hof_reducesum_and_maprect() {
  // 1) ODE reduce_sum parallelizes out of the box under default min_chunk_ns
  //    (30,000 ns) and produces bit-identical lp & gradients across 1T and 4T.
  if (thread_safe_build()) {
    const std::string ode_rs = R"(
functions {
  vector decay_rhs(real t, vector y, real k) {
    return [-k * y[1]]';
  }
  real partial_ode(array[] int ids, int start, int end,
                   array[] real y_obs, vector k_vec) {
    real lp = 0.0;
    array[2] real ts = {0.5, 1.0};
    for (m in 1:size(ids)) {
      int s = ids[m];
      array[2] vector[1] sol = ode_rk45(decay_rhs, [1.0]', 0.0, ts, k_vec[s]);
      lp += normal_lpdf(y_obs[s] | sol[2, 1], 0.2);
    }
    return lp;
  }
}
data {
  array[4] int ids;
  array[4] real y_obs;
}
parameters {
  vector<lower=0.05>[4] k;
}
model {
  target += reduce_sum(partial_ode, ids, 1, y_obs, k);
}
)";
    const StancResult sr = embedded_stanc_compile(
        ode_rs.c_str(), "ode_reduce_sum_work.stan", nullptr, 0, 0);
    expect_true("ode_rs: stanc3 ok", sr.mir.has_value());
    const std::string djson = R"({"ids":[1,2,3,4],"y_obs":[0.6,0.5,0.4,0.35]})";
    CompileOptions opts;
    opts.reduce_sum_threads = 4;  // default reduce_sum_min_chunk_ns = 30000
    CompiledModel cm =
        compile_model(*sr.mir, DataMap::from_json(djson), 1, opts);
    expect_true("ode_rs: default min_chunk_ns selects 4 chunks",
                cm.reduce_sum_chunks == std::vector<int64_t>{4});
    expect_true("ode_rs: zero fallbacks under default min_chunk_ns",
                cm.reduce_sum_fallbacks.empty());
    Executor ex1(cm.program), ex4(std::move(cm.program));
    ReduceExecutionContext t1(1), t4(4);
    ex1.set_reduce_context(&t1);
    ex4.set_reduce_context(&t4);
    std::vector<double> g1(4, 0.0), g4(4, 0.0);
    for (int i = 0; i < 4; ++i) {
      ex1.params_data()[i] = -0.3 + 0.15 * i;
      ex4.params_data()[i] = -0.3 + 0.15 * i;
    }
    const double lp1 = ex1.gradient(g1.data());
    const double lp4 = ex4.gradient(g4.data());
    expect_true("ode_rs: 4T lp bitwise == 1T", lp4 == lp1);
    expect_true("ode_rs: 4T grad bitwise == 1T", g4 == g1);
    // Analytic oracle for dy/dt = -k*y, y(0)=1 => y(1)=exp(-k).
    double want_lp = 0.0;
    const double yobs[4] = {0.6, 0.5, 0.4, 0.35};
    for (int i = 0; i < 4; ++i) {
      const double u = -0.3 + 0.15 * i;
      const double k = 0.05 + std::exp(u);
      const double pred = std::exp(-k);
      want_lp += stan::math::normal_lpdf(yobs[i], pred, 0.2) + u;
      const double dlp_dk = ((yobs[i] - pred) / (0.2 * 0.2)) * (-pred);
      const double want_g = dlp_dk * std::exp(u) + 1.0;
      expect_match("ode_rs: grad[" + std::to_string(i) + "]", g4[i], want_g,
                   1e-5);
    }
    expect_match("ode_rs: lp matches analytic", lp4, want_lp, 1e-6);
  }

  // 2) >6-operand reduce_sum_static smart smallest-first packing:
  //    1 large active vector (128) + 6 active scalars packs only 2 scalars
  //    (concat len == 2, NOT 129!), preserving bit-exact 1T == 4T and oracle.
  if (thread_safe_build()) {
    const std::string pack_rs = R"(
functions {
  real ps_pack(array[] int ids, int start, int end,
               vector big_v, real s1, real s2, real s3,
               real s4, real s5, real s6) {
    real acc = 0.0;
    for (k in 1:size(ids)) {
      int i = ids[k];
      acc += big_v[i] * (s1 + 2.0 * s2 + 3.0 * s3 + 4.0 * s4 + 5.0 * s5 + 6.0 * s6);
    }
    return acc;
  }
}
data {
  array[128] int ids;
}
parameters {
  vector[128] big_v;
  real s1; real s2; real s3; real s4; real s5; real s6;
}
model {
  target += reduce_sum_static(ps_pack, ids, 32, big_v, s1, s2, s3, s4, s5, s6);
}
)";
    std::string djson = "{\"ids\":[";
    for (int i = 1; i <= 128; ++i)
      djson += (i > 1 ? "," : "") + std::to_string(i);
    djson += "]}";
    const StancResult sr = embedded_stanc_compile(
        pack_rs.c_str(), "rs_pack_gt6.stan", nullptr, 0, 0);
    expect_true("rs_pack_gt6: stanc3 ok", sr.mir.has_value());
    CompileOptions opts;
    opts.reduce_sum_threads = 4;
    opts.reduce_sum_min_chunk_ns = 0;
    CompiledModel cm =
        compile_model(*sr.mir, DataMap::from_json(djson), 1, opts);
    expect_true("rs_pack_gt6: 4 chunks",
                cm.reduce_sum_chunks == std::vector<int64_t>{4});
    const Module& pm = *cm.program.program->module;
    int64_t rs_n_in = 0, max_rs_concat = 0;
    for (const KernelSite& ks : pm.sites) {
      if (ks.opcode == OP_REDUCE_SUM) {
        rs_n_in = ks.n_in;
        // One packed slot of length 2 + 4 scalars + 1 big_v(128).
        for (int j = 0; j < ks.n_in; ++j)
          if (ks.in_len[j] > 1 && ks.in_len[j] < 128)
            max_rs_concat = std::max(max_rs_concat, ks.in_len[j]);
      }
    }
    expect_true("rs_pack_gt6: n_in == 6", rs_n_in == 6);
    expect_true("rs_pack_gt6: packed concat len == 2 (not 129)",
                max_rs_concat == 2);
    Executor ex1(cm.program), ex4(std::move(cm.program));
    ReduceExecutionContext t1(1), t4(4);
    ex1.set_reduce_context(&t1);
    ex4.set_reduce_context(&t4);
    const size_t np = static_cast<size_t>(ex1.n_params());
    expect_true("rs_pack_gt6: 134 params", np == 134);
    double sum_v = 0.0;
    for (size_t i = 0; i < 128; ++i) {
      const double v = 0.01 * static_cast<double>(i + 1);
      ex1.params_data()[i] = ex4.params_data()[i] = v;
      sum_v += v;
    }
    const double sv[6] = {0.5, -0.3, 0.7, -0.2, 0.4, 0.1};
    double wsum = 0.0;
    for (int k = 0; k < 6; ++k) {
      ex1.params_data()[128 + k] = ex4.params_data()[128 + k] = sv[k];
      wsum += (k + 1) * sv[k];
    }
    std::vector<double> g1(np, 0.0), g4(np, 0.0);
    const double lp1 = ex1.gradient(g1.data());
    const double lp4 = ex4.gradient(g4.data());
    expect_true("rs_pack_gt6: 4T lp == 1T bitwise", lp4 == lp1);
    expect_true("rs_pack_gt6: 4T grad == 1T bitwise", g4 == g1);
    expect_match("rs_pack_gt6: lp analytic", lp4, sum_v * wsum, 1e-11);
    for (size_t i = 0; i < 128; ++i)
      expect_match("rs_pack_gt6: big_v grad", g4[i], wsum, 1e-11);
    for (int k = 0; k < 6; ++k)
      expect_match("rs_pack_gt6: scalar grad", g4[128 + k], (k + 1) * sum_v,
                   1e-11);
  }

  // 3) Equal-length chunk program deduplication (share_by_len) + negative
  //    control when callback reads `start`.
  if (thread_safe_build()) {
    const std::string share_ok = R"(
functions {
  real ps_nobound(array[] real y_slice, int start, int end, real scale) {
    real acc = 0.0;
    for (k in 1:size(y_slice)) acc += scale * square(y_slice[k]);
    return acc;
  }
}
parameters {
  array[32] real y;
  real scale;
}
model {
  target += reduce_sum_static(ps_nobound, y, 4, scale);
}
)";
    const std::string share_neg = R"(
functions {
  real ps_withstart(array[] real y_slice, int start, int end, real scale) {
    real acc = 0.0;
    for (k in 1:size(y_slice)) acc += (scale + 0.1 * start) * y_slice[k];
    return acc;
  }
}
parameters {
  array[32] real y;
  real scale;
}
model {
  target += reduce_sum_static(ps_withstart, y, 4, scale);
}
)";
    CompileOptions opts;
    opts.reduce_sum_threads = 4;
    opts.reduce_sum_min_chunk_ns = 0;

    auto distinct_programs = [](const CompiledModel& cm) {
      std::set<const StanLirProgram*> ptrs;
      for (const KernelSite& ks : cm.program.program->module->sites) {
        if (ks.opcode != OP_REDUCE_SUM || !ks.udata) continue;
        const auto& sp = *static_cast<const ReduceSumSpec*>(ks.udata.get());
        for (const auto& ch : sp.children) ptrs.insert(ch.program.get());
      }
      return ptrs.size();
    };

    const StancResult sr_ok = embedded_stanc_compile(
        share_ok.c_str(), "rs_share_ok.stan", nullptr, 0, 0);
    expect_true("rs_share_ok: stanc3 ok", sr_ok.mir.has_value());
    CompiledModel cm_ok = compile_model(*sr_ok.mir, DataMap{}, 1, opts);
    expect_true("rs_share_ok: 8 chunks",
                cm_ok.reduce_sum_chunks == std::vector<int64_t>{8});
    expect_true("rs_share_ok: all 8 equal-length chunks share 1 program",
                distinct_programs(cm_ok) == 1);
    Executor ex1(cm_ok.program), ex4(std::move(cm_ok.program));
    ReduceExecutionContext t1(1), t4(4);
    ex1.set_reduce_context(&t1);
    ex4.set_reduce_context(&t4);
    double sum_sq = 0.0;
    for (int i = 0; i < 32; ++i) {
      const double v = 0.1 * (i - 15);
      ex1.params_data()[i] = ex4.params_data()[i] = v;
      sum_sq += v * v;
    }
    ex1.params_data()[32] = ex4.params_data()[32] = 2.5;
    std::vector<double> g1(33, 0.0), g4(33, 0.0);
    const double lp1 = ex1.gradient(g1.data());
    const double lp4 = ex4.gradient(g4.data());
    expect_true("rs_share_ok: 4T lp == 1T bitwise", lp4 == lp1);
    expect_true("rs_share_ok: 4T grad == 1T bitwise", g4 == g1);
    expect_match("rs_share_ok: lp analytic", lp4, 2.5 * sum_sq, 1e-11);
    expect_match("rs_share_ok: scale grad analytic", g4[32], sum_sq, 1e-11);

    const StancResult sr_neg = embedded_stanc_compile(
        share_neg.c_str(), "rs_share_neg.stan", nullptr, 0, 0);
    expect_true("rs_share_neg: stanc3 ok", sr_neg.mir.has_value());
    CompiledModel cm_neg = compile_model(*sr_neg.mir, DataMap{}, 1, opts);
    expect_true("rs_share_neg: 8 chunks",
                cm_neg.reduce_sum_chunks == std::vector<int64_t>{8});
    expect_true("rs_share_neg: start-dependent chunks keep 8 distinct programs",
                distinct_programs(cm_neg) == 8);
    Executor nx1(cm_neg.program), nx4(std::move(cm_neg.program));
    nx1.set_reduce_context(&t1);
    nx4.set_reduce_context(&t4);
    double want_lp = 0.0, sum_y = 0.0;
    for (int i = 0; i < 32; ++i) {
      const double v = 0.2 * (i + 1);
      nx1.params_data()[i] = nx4.params_data()[i] = v;
      const int ch_start = (i / 4) * 4 + 1;
      want_lp += (1.25 + 0.1 * ch_start) * v;
      sum_y += v;
    }
    nx1.params_data()[32] = nx4.params_data()[32] = 1.25;
    std::vector<double> ng1(33, 0.0), ng4(33, 0.0);
    const double nlp1 = nx1.gradient(ng1.data());
    const double nlp4 = nx4.gradient(ng4.data());
    expect_true("rs_share_neg: 4T lp == 1T bitwise", nlp4 == nlp1);
    expect_true("rs_share_neg: 4T grad == 1T bitwise", ng4 == ng1);
    expect_match("rs_share_neg: lp analytic", nlp4, want_lp, 1e-11);
    expect_match("rs_share_neg: scale grad analytic", ng4[32], sum_y, 1e-11);
  }

  // 4) map_rect O(S) dynamic concat:
  //    (a) Dynamic-S geometric capacity doubling (G = 40 crossing 0->16->32->64
  //        and G = 0 empty) with active phi & theta + VM/JIT bitwise parity.
  //    (b) Static-S two-pass pre-sized ragged output (S = 20 including k = 0
  //        empty shards) + VM/JIT bitwise parity.
  {
    const std::string mr_dyn_s = R"(
functions {
  vector shard_fn(vector phi, vector theta, data array[] real xr,
                  data array[] int xi) {
    int k = xi[1] + (phi[1] > -1e9 ? 0 : 0);
    vector[k] out;
    for (i in 1:k) out[i] = (theta[1] + i) * phi[1] + xr[1];
    return out;
  }
}
data { int<lower=0> G; }
transformed data {
  array[G, 1] real xr;
  array[G, 1] int xi;
  for (g in 1:G) {
    xr[g, 1] = 0.1 * g;
    xi[g, 1] = g % 4;  // 0, 1, 2, 3 (includes empty shards)
  }
}
parameters { vector[1] phi; real a; }
model {
  int m = G;
  if (a < -100.0) m = G + 1;
  array[m] vector[1] theta;
  for (g in 1:m) theta[g] = [a + 0.25 * g]';
  if (m == G) {
    target += sum(square(map_rect(shard_fn, phi, theta, xr, xi)));
  }
}
)";
    const StancResult sr_d = embedded_stanc_compile(
        mr_dyn_s.c_str(), "mr_dyn_s_grow.stan", nullptr, 0, 0);
    expect_true("mr_dyn_s: stanc3 ok", sr_d.mir.has_value());
    for (int G : {0, 40}) {
      CompiledModel cm = compile_model(
          *sr_d.mir, DataMap::from_json("{\"G\":" + std::to_string(G) + "}"),
          1);
      const std::vector<double> q = {0.7, -0.4};
      check_model_vm_jit_bitwise("mr_dyn_s_G" + std::to_string(G),
                                 cm.program.program, q,
                                 /*require_native=*/true);
      Executor ex(std::move(cm.program));
      ex.params_data()[0] = q[0];
      ex.params_data()[1] = q[1];
      std::vector<double> g(2, 0.0);
      const double lp = ex.gradient(g.data());
      double want_lp = 0.0, want_g0 = 0.0, want_g1 = 0.0;
      for (int s = 1; s <= G; ++s) {
        const int k = s % 4;
        const double th = q[1] + 0.25 * s;
        for (int i = 1; i <= k; ++i) {
          const double v = (th + i) * q[0] + 0.1 * s;
          want_lp += v * v;
          want_g0 += 2.0 * v * (th + i);
          want_g1 += 2.0 * v * q[0];
        }
      }
      expect_match("mr_dyn_s lp G=" + std::to_string(G), lp, want_lp, 1e-10);
      expect_match("mr_dyn_s g0 G=" + std::to_string(G), g[0], want_g0, 1e-10);
      expect_match("mr_dyn_s g1 G=" + std::to_string(G), g[1], want_g1, 1e-10);
    }

    const std::string mr_static_rag = R"(
functions {
  vector shard_rag(vector phi, vector theta, data array[] real xr,
                   data array[] int xi) {
    int k = xi[1] + (phi[1] > -1e9 ? 0 : 0);
    vector[k] out;
    for (i in 1:k) out[i] = (theta[1] + i) * phi[1] + xr[1];
    return out;
  }
}
transformed data {
  int S = 20;
  array[S, 1] real xr;
  array[S, 1] int xi;
  for (s in 1:S) {
    xr[s, 1] = 0.1 * s;
    xi[s, 1] = s % 4;  // includes empty k=0 shards
  }
}
parameters { vector[1] phi; real a; }
model {
  array[20] vector[1] theta;
  for (s in 1:20) theta[s] = [a + 0.25 * s]';
  target += sum(square(map_rect(shard_rag, phi, theta, xr, xi)));
}
)";
    const StancResult sr_r = embedded_stanc_compile(
        mr_static_rag.c_str(), "mr_static_rag.stan", nullptr, 0, 0);
    expect_true("mr_static_rag: stanc3 ok", sr_r.mir.has_value());
    CompiledModel cm_r = compile_model(*sr_r.mir, DataMap{}, 1);
    const std::vector<double> q = {0.7, -0.4};
    check_model_vm_jit_bitwise("mr_static_rag", cm_r.program.program, q,
                               /*require_native=*/true);
    // Verify ragged static-S lowering emits the f_total > kMaxVecElems Reject
    // BEFORE i32_add on a runtime-varying shard length (preventing
    // signed-integer-overflow before the guard).
    {
      const std::string mr_rag_guard = R"(
functions {
  vector shard_rg(vector phi, vector theta, data array[] real xr,
                  data array[] int xi) {
    int k = xi[1] + (phi[1] > 1e9 ? 1500000000 : 0);
    vector[k] out;
    for (i in 1:k) out[i] = theta[1] * phi[1] + xr[1];
    return out;
  }
}
transformed data {
  array[3, 1] real xr = {{0.1}, {0.2}, {0.3}};
  array[3, 1] int xi = {{1}, {2}, {3}};
}
parameters { vector[1] phi; real a; }
model {
  array[3] vector[1] theta;
  for (s in 1:3) theta[s] = [a + 0.5 * s]';
  target += sum(square(map_rect(shard_rg, phi, theta, xr, xi)));
}
)";
      const StancResult sr_rg = embedded_stanc_compile(
          mr_rag_guard.c_str(), "mr_rag_guard.stan", nullptr, 0, 0);
      expect_true("mr_rag_guard: stanc3 ok", sr_rg.mir.has_value());
      CompiledModel cm_rg = compile_model(*sr_rg.mir, DataMap{}, 1);
      const Module& rm = *cm_rg.program.program->module;
      // Walk the IAdd chain feeding the map_rect output DynAlloc (robust even
      // when DynDim(DynAlloc({k}), 0) folds directly to k) and require each
      // IAdd to have its own fresh "output size exceeds dynamic" Reject guard
      // emitted after both operand definitions and any prior IAdd.
      const auto& ops =
          rm.region(rm.functions[cm_rg.program.program->plain_fn].body).ops;
      std::unordered_map<uint32_t, size_t> def_idx;
      std::unordered_map<uint32_t, Op> def_op;
      std::vector<size_t> guard_idxs;
      std::vector<size_t> alloc_size_iadds;
      for (size_t idx = 0; idx < ops.size(); ++idx) {
        const Op op = rm.op(ops[idx]);
        for (int k = 0; k < op.n_out; ++k) {
          def_idx[rm.out(op, k).v] = idx;
          def_op[rm.out(op, k).v] = op;
        }
        if (op.kind == OpKind::If) {
          for (int r = 0; r < op.n_regions; ++r) {
            bool found = false;
            for (OpId sub_oi : rm.region(op.region_id(r)).ops) {
              const Op sub = rm.op(sub_oi);
              if (sub.kind == OpKind::Reject && sub.aux < rm.messages.size() &&
                  rm.messages[sub.aux].find("output size exceeds dynamic") !=
                      std::string::npos) {
                guard_idxs.push_back(idx);
                found = true;
                break;
              }
            }
            if (found) break;
          }
        }
      }
      std::set<uint32_t> prior_alloc_sizes;
      for (size_t idx = 0; idx < ops.size(); ++idx) {
        const Op op = rm.op(ops[idx]);
        if (op.kind != OpKind::DynAlloc || op.n_in < 1) continue;
        std::vector<uint32_t> work = {rm.in(op, 0).v};
        std::vector<size_t> chain;
        std::set<uint32_t> seen;
        while (!work.empty()) {
          const uint32_t v = work.back();
          work.pop_back();
          if (!seen.insert(v).second || prior_alloc_sizes.count(v)) continue;
          auto it = def_op.find(v);
          if (it == def_op.end()) continue;
          const Op& dop = it->second;
          if (dop.kind == OpKind::Binary &&
              (BinaryOp)dop.sub == BinaryOp::IAdd && dop.n_in == 2) {
            chain.push_back(def_idx[v]);
            work.push_back(rm.in(dop, 0).v);
            work.push_back(rm.in(dop, 1).v);
          }
        }
        prior_alloc_sizes.insert(rm.in(op, 0).v);
        if (chain.size() >= 2) {
          alloc_size_iadds = std::move(chain);
          break;
        }
      }
      std::sort(alloc_size_iadds.begin(), alloc_size_iadds.end());
      size_t prev_iadd = 0;
      bool has_prev_iadd = false;
      int guarded_len_iadds = 0;
      int unguarded_len_iadds = 0;
      std::set<size_t> used_guards;
      for (size_t iadd_idx : alloc_size_iadds) {
        const Op iadd_op = rm.op(ops[iadd_idx]);
        size_t after = has_prev_iadd ? prev_iadd + 1 : 0;
        for (int k = 0; k < iadd_op.n_in; ++k) {
          auto it = def_idx.find(rm.in(iadd_op, k).v);
          if (it != def_idx.end() && it->second + 1 > after)
            after = it->second + 1;
        }
        bool matched = false;
        for (size_t gidx : guard_idxs) {
          if (gidx >= after && gidx < iadd_idx && !used_guards.count(gidx)) {
            used_guards.insert(gidx);
            matched = true;
            break;
          }
        }
        if (matched)
          ++guarded_len_iadds;
        else
          ++unguarded_len_iadds;
        prev_iadd = iadd_idx;
        has_prev_iadd = true;
      }
      expect_true(
          "mr_static_rag emits limit Reject before every len i32_add",
          alloc_size_iadds.size() >= 2 &&
              guarded_len_iadds == static_cast<int>(alloc_size_iadds.size()) &&
              unguarded_len_iadds == 0);
    }
    Executor ex(std::move(cm_r.program));
    ex.params_data()[0] = q[0];
    ex.params_data()[1] = q[1];
    std::vector<double> g(2, 0.0);
    const double lp = ex.gradient(g.data());
    double want_lp = 0.0, want_g0 = 0.0, want_g1 = 0.0;
    for (int s = 1; s <= 20; ++s) {
      const int k = s % 4;
      const double th = q[1] + 0.25 * s;
      for (int i = 1; i <= k; ++i) {
        const double v = (th + i) * q[0] + 0.1 * s;
        want_lp += v * v;
        want_g0 += 2.0 * v * (th + i);
        want_g1 += 2.0 * v * q[0];
      }
    }
    expect_match("mr_static_rag lp", lp, want_lp, 1e-10);
    expect_match("mr_static_rag g0", g[0], want_g0, 1e-10);
    expect_match("mr_static_rag g1", g[1], want_g1, 1e-10);
  }

  // 5) map_rect edge cases:
  //    (a) Large shard output (k=64, k=50) after 5 empty shards (k=0), jumping
  //        past initial capacity 16 in one resize;
  //    (b) Throw mid-growth (shard 10 rejects after growing 0->16->32) followed
  //        by clean retry on the SAME reused runner (exact parity with fresh);
  //    (c) row(M, i) on 0-col matrix and col(M, j) on 0-row matrix with unused
  //        results still reject invalid indices.
  {
    const std::string mr_big_after_empty = R"(
functions {
  vector shard_big(vector phi, vector theta, data array[] real xr,
                   data array[] int xi) {
    int k = xi[1] + (phi[1] > -1e9 ? 0 : 0);
    if (theta[1] > 50.0 && xi[2] == 10) reject("mr_mid_growth_boom");
    vector[k] out;
    for (i in 1:k) out[i] = (theta[1] + 0.01 * i) * phi[1] + xr[1];
    return out;
  }
}
data { int<lower=0> G; }
transformed data {
  array[G, 1] real xr;
  array[G, 2] int xi;
  for (g in 1:G) {
    xr[g, 1] = 0.05 * g;
    xi[g, 2] = g;
    if (g <= 5) xi[g, 1] = 0;
    else if (g == 6) xi[g, 1] = 64;
    else if (g == 7) xi[g, 1] = 50;
    else xi[g, 1] = 4;
  }
}
parameters { vector[1] phi; real a; }
model {
  int m = G;
  if (a < -100.0) m = G + 1;
  array[m] vector[1] theta;
  for (g in 1:m) theta[g] = [a + 0.1 * g]';
  if (m == G) {
    target += sum(square(map_rect(shard_big, phi, theta, xr, xi)));
  }
}
)";
    const StancResult sr_b = embedded_stanc_compile(
        mr_big_after_empty.c_str(), "mr_big_after_empty.stan", nullptr, 0, 0);
    expect_true("mr_big_after_empty: stanc3 ok", sr_b.mir.has_value());
    CompiledModel cm_b =
        compile_model(*sr_b.mir, DataMap::from_json(R"({"G": 12})"), 1);
    const std::vector<double> q_ok = {0.6, -0.3};
    check_model_vm_jit_bitwise("mr_big_after_empty", cm_b.program.program, q_ok,
                               /*require_native=*/true);

    // Mid-growth throw on reused runner -> clean retry matches fresh runner.
    const auto& prog = *cm_b.program.program;
    InterpRunner fresh(*prog.module, prog.ad, prog.plain_fn);
    std::vector<double> gf(2, 0.0);
    const double lpf = fresh.gradient(q_ok.data(), 1.0, gf.data());

    InterpRunner reused(*prog.module, prog.ad, prog.plain_fn);
    const std::vector<double> q_bad = {0.6, 100.0};
    std::vector<double> gb(2, 0.0);
    bool threw_boom = false;
    std::string boom_msg;
    try {
      (void)reused.gradient(q_bad.data(), 1.0, gb.data());
    } catch (const std::domain_error& e) {
      threw_boom = true;
      boom_msg = e.what();
    }
    expect_true(
        "mr_big_after_empty mid-growth throw (" + boom_msg + ")",
        threw_boom && boom_msg.find("mr_mid_growth_boom") != std::string::npos);
    std::vector<double> gr(2, 0.0);
    const double lpr = reused.gradient(q_ok.data(), 1.0, gr.data());
    expect_true("mr_big_after_empty reused retry lp == fresh", lpr == lpf);
    expect_true("mr_big_after_empty reused retry grad == fresh", gr == gf);
  }

  // 6) Dynamic row(M, i) with 0 cols / invalid i and col(M, j) with 0 rows /
  //    invalid j (including unused results!) must still throw out_of_range.
  {
    const std::string empty_rc = R"(
data { int<lower=0> r; int<lower=0> c; int idx; }
parameters { real x; }
model {
  int rr = r + (x > 1e9 ? 1 : 0);
  int cc = c + (x > 1e9 ? 1 : 0);
  matrix[rr, cc] M = rep_matrix(x, rr, cc);
  if (c == 0) {
    row_vector[cc] unused_r = row(M, idx);
  } else {
    vector[rr] unused_c = col(M, idx);
  }
  target += -0.5 * x * x;
}
)";
    const StancResult sr_rc = embedded_stanc_compile(
        empty_rc.c_str(), "empty_row_col.stan", nullptr, 0, 0);
    expect_true("empty_row_col: stanc3 ok", sr_rc.mir.has_value());
    for (const std::string& dj :
         {std::string(R"({"r": 3, "c": 0, "idx": 4})"),
          std::string(R"({"r": 3, "c": 0, "idx": 0})"),
          std::string(R"({"r": 0, "c": 3, "idx": 4})"),
          std::string(R"({"r": 0, "c": 3, "idx": 0})"),
          std::string(R"({"r": 0, "c": 0, "idx": 1})")}) {
      CompiledModel cm_rc =
          compile_model(*sr_rc.mir, DataMap::from_json(dj), 1);
      bool threw = false;
      try {
        Executor ex(std::move(cm_rc.program));
        ex.params_data()[0] = 0.5;
        double g = 0.0;
        (void)ex.gradient(&g);
      } catch (const std::out_of_range&) {
        threw = true;
      } catch (const std::domain_error&) {
        threw = true;
      }
      expect_true("empty_row_col unused invalid index throws " + dj, threw);
    }
  }
}

#endif  // STANLI_EMBED_STANC || STANLI_HAS_TEST_STANC

}  // namespace

int main() {
#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
  return run_pass_cases(
      "test_stanlir_passes_stanc",
      {
          {"sink_target_add_twosum_keeps_nonfinite_class",
           test_sink_target_add_twosum_keeps_nonfinite_class},
          {"literal_reduction_keeps_loop_rolled",
           test_literal_reduction_keeps_loop_rolled},
          {"literal_extrema_fold_matches_loop",
           test_literal_extrema_fold_matches_loop},
          {"wave2b_row_panel_codex_r1", test_wave2b_row_panel_codex_r1},
          {"wave2b_row_panel_codex_r2", test_wave2b_row_panel_codex_r2},
          {"wave2b_row_panel_cat_logit", test_wave2b_row_panel_cat_logit},
          {"wave2b_producer_consumer_fusion",
           test_wave2b_producer_consumer_fusion},
          {"wave2b_streaming_lse_k12", test_wave2b_streaming_lse_k12},
          {"binomial_propto_drops_lchoose", test_binomial_propto_drops_lchoose},
          {"hof_reducesum_and_maprect", test_hof_reducesum_and_maprect},
      });
#else
  expect_true("test_stanlir_passes_stanc requires embedded or portable stanc",
              false);
  return finish("test_stanlir_passes_stanc");
#endif
}
