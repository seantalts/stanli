// Parameter bounds that are known when the model is prepared (data and
// literals) against the same bounds as parameters. A lower-upper read with
// constant bounds checks them once at preparation and passes log(ub - lb)
// to OP_CONSTRAIN_LU as a fourth input (constant_lub_log_diff). Bounds that
// depend on a parameter, and constant bounds that fail the check, keep the
// three-input call, which checks them on every gradient. test_transforms
// compares the two calls bit for bit at kernel level.
//
// Here a model with data bounds (D) and the same model with the bounds as
// parameters (P) must give the same bits for the log density and for the
// gradient of v, for lower, upper and lower-upper bounds, scalar and
// vector, with one element and with more than kPairwiseBlock. P's bound
// gradients match the analytic ones, and invalid bounds fail with the same
// message in D and in P.
//
// ctest runs this file on the interpreter (test_constrain_constant_bounds)
// and with every program on the JIT (test_constrain_constant_bounds_jit),
// both with STANLI_VERIFY_IR=1.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace stanli;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

std::string stanc(const std::string& name, const std::string& src) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) throw std::runtime_error(name + ": stanc3: " + r.error);
  return *r.mir;
}

// The sites of one opcode in the log density program, by input count.
struct SiteCount {
  int n_in[7] = {};
};
SiteCount count_sites(const CompiledModel& cm, uint16_t opcode) {
  SiteCount c;
  for (const ir::KernelSite& s : cm.program.program->module->sites)
    if (s.opcode == opcode && s.n_in < 7) ++c.n_in[s.n_in];
  return c;
}

struct Eval {
  double lp = 0.0;
  std::vector<double> grad;
  std::string error;
};

Eval gradient(Executor& ex, const std::vector<double>& q) {
  Eval e;
  for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
  e.grad.assign(q.size(), 0.0);
  try {
    e.lp = ex.gradient(e.grad.data());
  } catch (const std::exception& err) {
    e.error = err.what();
  }
  return e;
}

std::string json_number(double x) {
  if (std::isnan(x)) return "\"NaN\"";
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}

std::string json_vector(const std::vector<double>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i)
    s += (i ? ", " : "") + json_number(v[i]);
  return s + "]";
}

std::vector<double> ramp(int64_t n, double start, double step) {
  std::vector<double> v(n);
  for (int64_t i = 0; i < n; ++i) v[i] = start + step * double(i);
  return v;
}

enum class Kind { Lower, Upper, LowerUpper };

// v's bounds: lo, hi or both, each a real (one value) or a vector[N]. D
// declares them as data, P as parameters read before v.
struct Pair {
  Kind kind;
  int n;  // v is a real when n is 0, else a vector[n]
  std::vector<double> lb, ub;

  bool has_lb() const { return kind != Kind::Upper; }
  bool has_ub() const { return kind != Kind::Lower; }
  int elements() const { return n == 0 ? 1 : n; }
  std::string type(const std::vector<double>& b) const {
    return b.size() == 1 ? "real" : "vector[N]";
  }
  std::string name() const {
    std::string s = kind == Kind::Lower   ? "lower"
                    : kind == Kind::Upper ? "upper"
                                          : "lower-upper";
    s += n == 0 ? " real" : " vector[" + std::to_string(n) + "]";
    if (has_lb()) s += " lo " + json_vector(lb);
    if (has_ub()) s += " hi " + json_vector(ub);
    return s;
  }
  std::string decls() const {
    std::string s;
    if (has_lb()) s += type(lb) + " lo; ";
    if (has_ub()) s += type(ub) + " hi; ";
    return s;
  }
  std::string v_decl() const {
    std::string b = has_lb() && has_ub() ? "<lower=lo, upper=hi>"
                    : has_lb()           ? "<lower=lo>"
                                         : "<upper=hi>";
    return (n == 0 ? "real" + b : "vector" + b + "[N]") + " v;";
  }
  std::string d_src() const {
    return "data { int N; " + decls() + "}\nparameters { " + v_decl() +
           " }\nmodel { v ~ normal(0.3, 1); }\n";
  }
  std::string p_src() const {
    return "data { int N; }\nparameters { " + decls() + v_decl() +
           " }\nmodel { v ~ normal(0.3, 1); }\n";
  }
  std::string d_data() const {
    std::string s = "{\"N\": " + std::to_string(elements());
    const auto field = [](const std::vector<double>& b) {
      return b.size() == 1 ? json_number(b[0]) : json_vector(b);
    };
    if (has_lb()) s += ", \"lo\": " + field(lb);
    if (has_ub()) s += ", \"hi\": " + field(ub);
    return s + "}";
  }
  std::string p_data() const {
    return "{\"N\": " + std::to_string(elements()) + "}";
  }
  // P's unconstrained bound values, in declaration order.
  std::vector<double> bound_params() const {
    std::vector<double> q;
    if (has_lb()) q.insert(q.end(), lb.begin(), lb.end());
    if (has_ub()) q.insert(q.end(), ub.begin(), ub.end());
    return q;
  }
};

// The analytic gradient of P's lp with respect to the bounds, where
// lp = -(v - 0.3)^2 / 2 + log Jacobian:
//   lower:  v = lo + exp(x),               jacobian x
//   upper:  v = hi - exp(x),               jacobian x
//   lower-upper: v = lo + (hi - lo) il(x), jacobian log(hi - lo) + ...
void check_bound_gradient(const std::string& at, const Pair& p,
                          const std::vector<double>& x, const Eval& e) {
  const size_t nl = p.has_lb() ? p.lb.size() : 0;
  const size_t nu = p.has_ub() ? p.ub.size() : 0;
  std::vector<double> want(nl + nu, 0.0);
  for (int i = 0; i < p.elements(); ++i) {
    const size_t li = nl == 1 ? 0 : i, ui = nl + (nu == 1 ? 0 : i);
    if (p.kind == Kind::Lower) {
      want[li] += -(p.lb[li] + std::exp(x[i]) - 0.3);
    } else if (p.kind == Kind::Upper) {
      want[ui] += -(p.ub[ui - nl] - std::exp(x[i]) - 0.3);
    } else {
      const double lo = p.lb[li], hi = p.ub[ui - nl];
      const double il = 1.0 / (1.0 + std::exp(-x[i]));
      const double dv = -(lo + (hi - lo) * il - 0.3);
      want[li] += dv * (1.0 - il) - 1.0 / (hi - lo);
      want[ui] += dv * il + 1.0 / (hi - lo);
    }
  }
  for (size_t k = 0; k < want.size(); ++k) {
    const double got = e.grad[k];
    const double tol = 1e-12 * std::max(1.0, std::fabs(want[k]) * p.elements());
    expect_true(at + ": bound gradient " + std::to_string(k) + " got " +
                    json_number(got) + " want " + json_number(want[k]),
                std::fabs(got - want[k]) <= tol);
  }
}

uint16_t opcode_of(Kind k) {
  return k == Kind::Lower   ? OP_CONSTRAIN_LOWER
         : k == Kind::Upper ? OP_CONSTRAIN_UPPER
                            : OP_CONSTRAIN_LU;
}

void run_pair(const Pair& p, bool valid) {
  const std::string name = p.name();
  CompiledModel d = compile_model(stanc("d", p.d_src()),
                                  DataMap::from_json(p.d_data()), 1, {});
  CompiledModel pm = compile_model(stanc("p", p.p_src()),
                                   DataMap::from_json(p.p_data()), 1, {});
  const uint16_t op = opcode_of(p.kind);
  const SiteCount dc = count_sites(d, op), pc = count_sites(pm, op);
  if (p.kind == Kind::LowerUpper) {
    // Valid data bounds take the prepared call; everything else keeps the
    // checked one.
    expect_true(name + ": D's site " + (valid ? "is prepared" : "is checked"),
                valid ? dc.n_in[4] == 1 && dc.n_in[3] == 0
                      : dc.n_in[3] == 1 && dc.n_in[4] == 0);
    expect_true(name + ": P's site is checked",
                pc.n_in[3] == 1 && pc.n_in[4] == 0);
  } else {
    expect_true(name + ": one-sided sites keep two inputs",
                dc.n_in[2] == 1 && pc.n_in[2] == 1);
  }
  Executor dx(std::move(d.program)), px(std::move(pm.program));
  const std::vector<double> bounds = p.bound_params();
  const size_t nb = bounds.size();
  expect_true(name + ": parameter counts",
              dx.n_params() == p.elements() &&
                  px.n_params() == (int64_t)nb + p.elements());
  for (double shift : {0.0, 0.625, -3.0, 38.0}) {
    std::vector<double> x(p.elements());
    for (int i = 0; i < p.elements(); ++i)
      x[i] = shift + 0.375 * double(i % 7) - 1.0 + (i == 0 ? 1.0 : 0.0);
    // -0.0 for the first element at the first point.
    if (shift == 0.0) x[0] = -0.0;
    std::vector<double> q = bounds;
    q.insert(q.end(), x.begin(), x.end());
    const std::string at = name + " at shift " + json_number(shift);
    const Eval de = gradient(dx, x);
    const Eval pe = gradient(px, q);
    if (!valid) {
      expect_true(at + ": D fails", !de.error.empty());
      expect_true(at + ": D and P fail alike ('" + de.error + "' vs '" +
                      pe.error + "')",
                  de.error == pe.error);
      continue;
    }
    expect_true(at + ": no error (" + de.error + pe.error + ")",
                de.error.empty() && pe.error.empty());
    expect_eq(at + ": lp", de.lp, pe.lp);
    for (int i = 0; i < p.elements(); ++i)
      expect_eq(at + ": gradient of v " + std::to_string(i), de.grad[i],
                pe.grad[nb + i]);
    const bool finite_diff =
        p.kind != Kind::LowerUpper || std::isfinite(p.ub[0] - p.lb[0]);
    if (finite_diff && std::fabs(shift) < 10)
      check_bound_gradient(at, p, x, pe);
  }
}

void lower_upper_pairs() {
  const auto lu = [](int n, std::vector<double> lb, std::vector<double> ub) {
    return Pair{Kind::LowerUpper, n, std::move(lb), std::move(ub)};
  };
  run_pair(lu(0, {0.0}, {1.0}), true);
  run_pair(lu(0, {-2.5}, {2.5}), true);
  run_pair(lu(0, {1.5}, {4.0}), true);
  run_pair(lu(0, {1.0}, {0.0}), false);
  run_pair(lu(0, {1.0}, {1.0}), false);
  run_pair(lu(0, {1.0}, {kNaN}), false);
  for (int n : {1, 3, 12}) {
    run_pair(lu(n, {-1.5}, {2.0}), true);
    if (n > 1) {
      run_pair(lu(n, ramp(n, -2.0, 0.25), ramp(n, 1.0, 0.5)), true);
      run_pair(lu(n, {-1.0}, ramp(n, 0.5, 0.125)), true);
      run_pair(lu(n, ramp(n, -4.0, 0.0625), {5.0}), true);
    }
  }
  // The second element's bounds are invalid: both name it.
  run_pair(lu(3, {0.0, 1.0, 2.0}, {1.0, 0.5, 3.0}), false);
  run_pair(lu(3, {2.0}, {-2.0}), false);
}

void one_sided_pairs() {
  for (Kind k : {Kind::Lower, Kind::Upper}) {
    const auto pair = [k](int n, std::vector<double> b) {
      Pair p{k, n, {}, {}};
      (k == Kind::Lower ? p.lb : p.ub) = std::move(b);
      return p;
    };
    run_pair(pair(0, {0.0}), true);
    run_pair(pair(0, {-1.25}), true);
    for (int n : {1, 3, 12}) {
      run_pair(pair(n, {0.5}), true);
      if (n > 1) run_pair(pair(n, ramp(n, -1.0, 0.25)), true);
    }
  }
}

// One bound is data and the other a parameter: the bounds are not all
// constant, so the site keeps the checked call and fails, as an all-data
// model with the same invalid values does, when the parameter makes them
// invalid.
void mixed_bounds() {
  const std::string src = R"(
data { real lo; }
parameters { real hi; real<lower=lo, upper=hi> v; }
model { v ~ normal(0.3, 1); }
)";
  CompiledModel cm = compile_model(stanc("mixed", src),
                                   DataMap::from_json("{\"lo\": 1}"), 1, {});
  const SiteCount c = count_sites(cm, OP_CONSTRAIN_LU);
  expect_true("mixed: the site is checked", c.n_in[3] == 1 && c.n_in[4] == 0);
  Executor ex(std::move(cm.program));
  const Eval ok = gradient(ex, {2.5, 0.25});
  expect_true("mixed: valid bounds (" + ok.error + ")", ok.error.empty());
  Pair all_data{Kind::LowerUpper, 0, {1.0}, {0.0}};
  CompiledModel d = compile_model(stanc("d", all_data.d_src()),
                                  DataMap::from_json(all_data.d_data()), 1, {});
  Executor dx(std::move(d.program));
  const Eval bad = gradient(ex, {0.0, 0.25});
  const Eval want = gradient(dx, {0.25});
  expect_true("mixed: invalid bounds fail as with data ('" + bad.error +
                  "' vs '" + want.error + "')",
              !bad.error.empty() && bad.error == want.error);
}

}  // namespace

int main() {
  for (auto c : {lower_upper_pairs, one_sided_pairs, mixed_bounds}) {
    try {
      c();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAIL: %s\n", e.what());
      ++failures;
    }
  }
  return finish("test_constrain_constant_bounds");
}
