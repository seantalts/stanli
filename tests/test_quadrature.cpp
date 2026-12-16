// The one-dimensional quadrature kernel (runtime/kernels/quadrature*.cpp),
// compiled from Stan source by the embedded stanc3 and run on the
// interpreter (and, as test_quadrature_jit, on the JIT).
#include "expect.hpp"
#include "stanlir_census.hpp"

#include <stanli/compile.hpp>
#include <stanli/optable.hpp>
#include <stanli/quadrature.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include "../runtime/kernels/quadrature_vector.hpp"

#include <stan/math.hpp>

#include <boost/math/quadrature/exp_sinh.hpp>
#include <boost/math/quadrature/gauss_kronrod.hpp>
#include <boost/math/quadrature/sinh_sinh.hpp>
#include <boost/math/quadrature/tanh_sinh.hpp>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;
using quad::vec::kEps;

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

CompiledModel compile_source(const std::string& name, const std::string& src,
                             const std::string& data_json = "{}") {
  return compile_model(stanc(name, src), DataMap::from_json(data_json));
}

std::vector<const QuadratureSpec*> quadrature_specs(const CompiledModel& m) {
  std::vector<const QuadratureSpec*> out;
  for (const ir::KernelSite* s : testutil::direct_sites(m.program))
    if (s->opcode == OP_QUADRATURE)
      out.push_back(static_cast<const QuadratureSpec*>(s->udata.get()));
  return out;
}

// Data that the callback compiler binds as constants does not travel in
// x_r: the program reads exactly the reals that x_r keeps. A legacy
// integrate_1d with a finite x_r used to keep it, which took the call off
// the direct Jacobian path; a finite argument next to a non-finite one
// shifted the reals that the program read.
void constant_data_leaves_x_r() {
  const std::string src = R"(
functions {
  real f(real x, real xc, array[] real theta, array[] real x_r,
         array[] int x_i) {
    return theta[1] * exp(-x * x_r[1]);
  }
  real g(real x, real xc, real s, real c, real d) {
    return s * c * x + (is_inf(d) ? 1 : 0);
  }
}
parameters { real s; }
model {
  target += integrate_1d(f, 0.0, 1.0, {s}, {1.0}, {0});
  target += integrate_1d_double_exponential(g, 0.0, 1.0, s, 2.0,
                                            positive_infinity());
}
)";
  CompiledModel m = compile_source("constant_data", src);
  const auto specs = quadrature_specs(m);
  expect_true("two quadrature sites", specs.size() == 2);
  for (const QuadratureSpec* spec : specs) {
    expect_true("quadrature callback compiled", spec->prog != nullptr);
    if (!spec->prog) continue;
    expect_true(
        "x_r holds exactly the reals the callback reads",
        static_cast<size_t>(spec->prog->callback.n_xr) == spec->x_r.size());
  }
  Executor ex(std::move(m.program));
  const double s = 0.7;
  ex.params_data()[0] = s;
  double grad = 0.0;
  const double lp = ex.gradient(&grad);
  const double e1 = std::exp(-1.0);
  expect_ulp("constant data value", lp, s * (1.0 - e1) + s + 1.0, 4);
  expect_ulp("constant data gradient", grad, (1.0 - e1) + 1.0, 4);
}

// --- The vector rules against Boost's scalar rules, component by component.

using Phi = std::function<double(double, double)>;
const double kNaN = std::numeric_limits<double>::quiet_NaN();

struct Scalar {
  bool raised = false;
  double q = 0, err = 0, l1 = 0;
};

// One component of a vector rule against the scalar rule on that component:
// the same outcome (a value, or a raise of the same kind), and a value within
// 1e-12 of the scalar rule's L1 norm.
double worst_rule_gap = 0;
void compare(const std::string& what, const Scalar& want,
             const quad::vec::Result& got, size_t c) {
  const bool raised = static_cast<bool>(got.raise[c]);
  expect_true(what + ": raises as the scalar rule does", raised == want.raised);
  if (raised || want.raised) return;
  const double scale = std::max(want.l1, 1e-300);
  auto check = [&](const char* field, double g, double w, bool record) {
    if (same_bits(g, w) || both_nan(g, w)) return;
    const double gap = std::abs(g - w) / scale;
    if (record && std::isfinite(gap))
      worst_rule_gap = std::max(worst_rule_gap, gap);
    if (gap <= 1e-12) return;
    ++failures;
    std::printf("FAIL %s: %s %.17g want %.17g (gap %.3g of L1 %.3g)\n",
                what.c_str(), field, g, w, gap, want.l1);
  };
  check("q", got.q[c], want.q, true);
  check("err", got.err[c], want.err, false);
  check("l1", got.l1[c], want.l1, false);
}

template <class Run>
Scalar scalar(const Run& run) {
  Scalar s;
  try {
    s.q = run(&s.err, &s.l1);
  } catch (const std::exception&) {
    s.raised = true;
  }
  return s;
}

std::vector<Phi> finite_family() {
  return {
      [](double x, double) { return std::exp(-x); },
      [](double x, double) { return std::sqrt(x); },
      [](double x, double) { return 1 / std::sqrt(x); },
      [](double x, double) { return std::log(x) / std::sqrt(x); },
      [](double x, double) { return 1e-300 * std::exp(x); },
      [](double, double) { return 0.0; },
      [](double x, double xc) { return xc > 0 ? 1 / xc : 1 / (1 - x); },
      [](double x, double) { return std::sin(50 * x); },
      [](double, double) { return kNaN; },
      [](double x, double) { return x < 0.3 ? 1.0 : 0.0; },
      [](double x, double xc) {
        return xc > 0 ? 1 / std::sqrt(xc) : 1 / std::sqrt(1 - x);
      },
      [](double x, double) { return std::pow(x, -0.999); },
      [](double x, double) { return x == 0 ? kNaN : std::exp(-x * x); },
  };
}

std::vector<Phi> half_line_family() {
  return {
      [](double x, double) { return std::exp(-x); },
      [](double x, double) { return std::exp(-x) / std::sqrt(std::fabs(x)); },
      [](double x, double) { return 1 / (1 + x * x); },
      [](double x, double) {
        return std::exp(-std::fabs(x)) * std::log(std::fabs(x));
      },
      [](double x, double) { return 1 / (1 + std::fabs(x)); },
      [](double x, double) { return 1e-300 / (1 + x * x); },
      [](double, double) { return 0.0; },
      [](double x, double) { return std::exp(-x * x) * std::cos(5 * x); },
      [](double, double) { return kNaN; },
      [](double x, double) { return std::exp(-0.001 * std::fabs(x)); },
  };
}

std::vector<Phi> line_family() {
  return {
      [](double x, double) { return std::exp(-x * x); },
      [](double x, double) { return 1 / (1 + x * x); },
      [](double x, double) { return x * std::exp(-x * x); },
      [](double x, double) { return 1 / (1 + std::fabs(x)); },
      [](double x, double) { return std::exp(-(x - 3) * (x - 3)) * x; },
      [](double, double) { return 0.0; },
      [](double x, double) {
        return std::exp(-std::fabs(x)) / std::sqrt(std::fabs(x));
      },
      [](double, double) { return 1.0; },
  };
}

void vector_rules_match_boost() {
  using namespace quad::vec;
  Tables tab;
  Scratch scratch;
  Result res;
  GaussKronrod gk;
  for (double tol : {std::sqrt(kEps), 1e-6, 1e-12}) {
    for (size_t mr : {size_t{3}, size_t{9}, size_t{15}}) {
      const std::string tag =
          " tol " + std::to_string(tol) + " mr " + std::to_string(mr);
      {
        const auto fam = finite_family();
        const size_t n = fam.size();
        for (auto ab : {std::pair{0.0, 1.0}, std::pair{-2.0, 0.0},
                        std::pair{0.25, 7.5}}) {
          const double a = ab.first, b = ab.second;
          tanh_sinh_xc(
              tab, scratch,
              [&](double x, double xc, double* out) {
                for (size_t c = 0; c < n; ++c) out[c] = fam[c](x, xc);
              },
              a, b, n, tol, mr, res);
          boost::math::quadrature::tanh_sinh<double> ts(mr);
          for (size_t c = 0; c < n; ++c) {
            const Scalar want = scalar([&](double* e, double* l) {
              return ts.integrate(fam[c], a, b, tol, e, l);
            });
            compare("tanh_sinh xc " + std::to_string(c) + tag, want, res, c);
          }
          tanh_sinh_x(
              tab, scratch,
              [&](double x, double* out) {
                for (size_t c = 0; c < n; ++c) out[c] = fam[c](x, kNaN);
              },
              a, b, n, tol, mr, res);
          for (size_t c = 0; c < n; ++c) {
            const Scalar want = scalar([&](double* e, double* l) {
              return ts.integrate([&](double x) { return fam[c](x, kNaN); }, a,
                                  b, tol, e, l);
            });
            compare("tanh_sinh x " + std::to_string(c) + tag, want, res, c);
          }
          gk.integrate(
              [&](double x, double* out) {
                for (size_t c = 0; c < n; ++c) out[c] = fam[c](x, kNaN);
              },
              a, b, static_cast<unsigned>(mr), tol, n, res);
          for (size_t c = 0; c < n; ++c) {
            const Scalar want = scalar([&](double* e, double* l) {
              return boost::math::quadrature::gauss_kronrod<double, 21>::
                  integrate([&](double x) { return fam[c](x, kNaN); }, a, b,
                            static_cast<unsigned>(mr), tol, e, l);
            });
            compare("gauss_kronrod " + std::to_string(c) + tag, want, res, c);
          }
        }
      }
      {
        const auto fam = half_line_family();
        const size_t n = fam.size();
        const double inf = std::numeric_limits<double>::infinity();
        boost::math::quadrature::exp_sinh<double> es(mr);
        for (auto ab :
             {std::pair{0.0, inf}, std::pair{-2.0, inf}, std::pair{1.5, inf},
              std::pair{-inf, 3.0}, std::pair{-inf, 0.0}}) {
          const double a = ab.first, b = ab.second;
          auto vf = [&](double x, double* out) {
            for (size_t c = 0; c < n; ++c) out[c] = fam[c](x, kNaN);
          };
          exp_sinh_range(tab, scratch, vf, a, b, n, tol, mr, res);
          for (size_t c = 0; c < n; ++c) {
            const Scalar want = scalar([&](double* e, double* l) {
              return es.integrate([&](double x) { return fam[c](x, kNaN); }, a,
                                  b, tol, e, l);
            });
            compare("exp_sinh " + std::to_string(c) + tag, want, res, c);
          }
          gk.integrate(vf, a, b, static_cast<unsigned>(mr), tol, n, res);
          for (size_t c = 0; c < n; ++c) {
            const Scalar want = scalar([&](double* e, double* l) {
              return boost::math::quadrature::gauss_kronrod<double, 21>::
                  integrate([&](double x) { return fam[c](x, kNaN); }, a, b,
                            static_cast<unsigned>(mr), tol, e, l);
            });
            compare("gauss_kronrod half line " + std::to_string(c) + tag, want,
                    res, c);
          }
        }
      }
      {
        const auto fam = line_family();
        const size_t n = fam.size();
        const double inf = std::numeric_limits<double>::infinity();
        auto vf = [&](double x, double* out) {
          for (size_t c = 0; c < n; ++c) out[c] = fam[c](x, kNaN);
        };
        sinh_sinh(tab, scratch, vf, n, tol, mr, res);
        boost::math::quadrature::sinh_sinh<double> ss(mr);
        for (size_t c = 0; c < n; ++c) {
          const Scalar want = scalar([&](double* e, double* l) {
            return ss.integrate([&](double x) { return fam[c](x, kNaN); }, tol,
                                e, l);
          });
          compare("sinh_sinh " + std::to_string(c) + tag, want, res, c);
        }
        gk.integrate(vf, -inf, inf, static_cast<unsigned>(mr), tol, n, res);
        for (size_t c = 0; c < n; ++c) {
          const Scalar want = scalar([&](double* e, double* l) {
            return boost::math::quadrature::gauss_kronrod<double, 21>::
                integrate([&](double x) { return fam[c](x, kNaN); }, -inf, inf,
                          static_cast<unsigned>(mr), tol, e, l);
          });
          compare("gauss_kronrod line " + std::to_string(c) + tag, want, res,
                  c);
        }
      }
    }
  }
  print_ulp_measure("test_quadrature", "vector rule gap (of L1)",
                    worst_rule_gap, 1e-12);
}

// --- The kernel against Stan Math's integrate_1d with var arguments.
//
// One integrand family, written once in Stan and once in C++. The Stan
// integrand comes in two forms: one that the direct Jacobian path takes
// (exp, square, inv_logit) and one with sin(x), which takes the forward and
// backward path. Each case checks the value, the gradient with respect to
// every parameter and both limits, and that both sides raise or both don't.

template <class T>
T family(double x, const std::vector<T>& th, bool sine) {
  using stan::math::exp;
  using stan::math::inv_logit;
  using stan::math::square;
  using std::exp;
  using std::sin;
  T s = 1.0;
  for (size_t k = 3; k <= th.size(); ++k) {
    const double g = sine ? sin(static_cast<double>(k) * x)
                          : inv_logit(x - 0.1 * static_cast<double>(k));
    s += 0.1 * th[k - 1] * g;
  }
  return exp(-0.5 * square(x - th[0]) * exp(th[1])) * s;
}

struct Range {
  const char* name;
  const char* lo;  // Stan expression of the lower limit
  const char* hi;
  double a, b;  // the values of the parameters a and b
  bool a_inf, b_inf;
};

const Range kRanges[] = {
    {"a<0<b", "a", "b", -0.8, 1.3, false, false},
    {"0<a<b", "a", "b", 0.2, 1.7, false, false},
    {"[a,inf)", "a", "positive_infinity()", -0.4, 0.0, false, true},
    {"(-inf,b]", "negative_infinity()", "b", 0.0, 0.6, true, false},
    {"(-inf,inf)", "negative_infinity()", "positive_infinity()", 0.0, 0.0, true,
     true},
};

const char* const kMethods[] = {"integrate_1d", "double_exponential",
                                "double_exponential_tol", "gauss_kronrod",
                                "gauss_kronrod_tol"};

std::string family_body(bool sine) {
  const std::string g = sine ? "sin(k * x)" : "inv_logit(x - 0.1 * k)";
  return "    real s = 1;\n    for (k in 3:size(th)) s += 0.1 * th[k] * " + g +
         ";\n    return exp(-0.5 * square(x - th[1]) * exp(th[2])) * s;\n";
}

std::string integrand_source(const Range& r, const std::string& body) {
  const std::string lo = r.lo, hi = r.hi;
  return "functions {\n"
         "  real f(real x, real xc, vector th) {\n" +
         body +
         "  }\n"
         "  real legacy(real x, real xc, array[] real th, array[] real x_r,\n"
         "              array[] int x_i) {\n" +
         body +
         "  }\n"
         "}\n"
         "data { int P; int method; }\n"
         "transformed data { array[0] real x_r; array[0] int x_i; }\n"
         "parameters { vector[P] th; real a; real b; }\n"
         "model {\n"
         "  if (method == 0)\n"
         "    target += integrate_1d(legacy, " +
         lo + ", " + hi +
         ", to_array_1d(th), x_r, x_i);\n"
         "  else if (method == 1)\n"
         "    target += integrate_1d_double_exponential(f, " +
         lo + ", " + hi +
         ", th);\n"
         "  else if (method == 2)\n"
         "    target += integrate_1d_double_exponential_tol(f, " +
         lo + ", " + hi +
         ", 1e-6, 0, 5, th);\n"
         "  else if (method == 3)\n"
         "    target += integrate_1d_gauss_kronrod(f, " +
         lo + ", " + hi +
         ", th);\n"
         "  else\n"
         "    target += integrate_1d_gauss_kronrod_tol(f, " +
         lo + ", " + hi +
         ", 1e-8, 0, 8, th);\n"
         "}\n";
}

struct Outcome {
  bool threw = false;
  std::string what;
  double value = 0;
  std::vector<double> grad;  // th, then a, then b
};

double theta_value(size_t k) {
  if (k == 0) return 0.3;
  if (k == 1) return -0.2;
  return 0.5 * std::sin(static_cast<double>(k) + 0.25);
}

template <class F>
Outcome stan_math_reference(const Range& r, int method, size_t P,
                            const F& integrand) {
  using stan::math::var;
  Outcome out;
  std::vector<var> th(P);
  for (size_t k = 0; k < P; ++k) th[k] = theta_value(k);
  var a = r.a, b = r.b;
  const double inf = std::numeric_limits<double>::infinity();
  auto f = [&](double x, double, std::ostream*, const auto& t) {
    return integrand(x, t);
  };
  auto run = [&](const auto& lo, const auto& hi) {
    std::ostream* msgs = nullptr;
    switch (method) {
      case 0:
        return stan::math::integrate_1d_impl(f, lo, hi, std::sqrt(kEps), msgs,
                                             th);
      case 1:
        return stan::math::integrate_1d_double_exponential(f, lo, hi, msgs, th);
      case 2:
        return stan::math::integrate_1d_double_exponential_tol(
            f, lo, hi, 1e-6, 0.0, 5, msgs, th);
      case 3:
        return stan::math::integrate_1d_gauss_kronrod(f, lo, hi, msgs, th);
      default:
        return stan::math::integrate_1d_gauss_kronrod_tol(f, lo, hi, 1e-8, 0.0,
                                                          8, msgs, th);
    }
  };
  try {
    var v = r.a_inf ? (r.b_inf ? run(-inf, inf) : run(-inf, b))
                    : (r.b_inf ? run(a, inf) : run(a, b));
    v.grad();
    out.value = v.val();
    for (size_t k = 0; k < P; ++k) out.grad.push_back(th[k].adj());
    out.grad.push_back(a.adj());
    out.grad.push_back(b.adj());
  } catch (const std::exception& e) {
    out.threw = true;
    out.what = e.what();
  }
  stan::math::recover_memory();
  return out;
}

Outcome stanli_run(const std::string& mir, const Range& r, int method,
                   size_t P) {
  Outcome out;
  CompiledModel m = compile_model(
      mir, DataMap::from_json("{\"P\": " + std::to_string(P) +
                              ", \"method\": " + std::to_string(method) + "}"));
  Executor ex(std::move(m.program));
  double* in = ex.params_data();
  for (size_t k = 0; k < P; ++k) in[k] = theta_value(k);
  in[P] = r.a;
  in[P + 1] = r.b;
  out.grad.assign(P + 2, 0.0);
  try {
    out.value = ex.gradient(out.grad.data());
  } catch (const std::exception& e) {
    out.threw = true;
    out.what = e.what();
  }
  return out;
}

double worst_value_gap = 0, worst_grad_gap = 0;

// Two cases that the smooth family above does not reach.
//
// A NaN partial where f is zero counts as zero: on [-1, 1] the Gauss-Kronrod
// rule evaluates x = 0, where sqrt(square(x) * th) is zero and its partial
// in th is 0/0. Both the Jacobian path (square) and the forward and backward
// path (sin) apply the rule.
//
// A partial that does not converge raises, though the value converges: the
// second parameter scales a term 1e-20 times smaller than the first, so only
// its own component sees the oscillation.
void kernel_special_cases() {
  const Range unit{"[-1,1]", "a", "b", -1.0, 1.0, false, false};
  for (bool sine : {false, true}) {
    const std::string tag =
        std::string("NaN partial where f is 0") + (sine ? " sine" : " exact");
    const std::string g = sine ? "square(sin(x))" : "square(x)";
    const std::string mir = stanc(
        "nan_partial", integrand_source(unit, "    return sqrt(" + g +
                                                  " * th[1]) + 0 * th[2];\n"));
    for (int method : {3, 4}) {
      const Outcome want =
          stan_math_reference(unit, method, 2, [&](double x, const auto& t) {
            using std::sqrt;
            using stan::math::sqrt;
            const double u = sine ? std::sin(x) : x;
            return sqrt(u * u * t[0]) + 0 * t[1];
          });
      const Outcome got = stanli_run(mir, unit, method, 2);
      expect_true(tag + ": Stan Math does not raise", !want.threw);
      expect_true(tag + ": does not raise", !got.threw);
      if (got.threw || want.threw) continue;
      expect_ulp_of(tag + " value", got.value, want.value, want.value, 4);
      for (size_t k = 0; k < want.grad.size(); ++k)
        expect_ulp_of(tag + " grad " + std::to_string(k), got.grad[k],
                      want.grad[k], want.grad[0], 64);
    }
  }
  for (bool sine : {false, true}) {
    const std::string tag = std::string("partial that does not converge") +
                            (sine ? " sine" : " exact");
    const std::string g = sine ? "sin(x)" : "inv_logit(x)";
    const std::string mir = stanc(
        "partial_fails",
        integrand_source(
            unit, "    return th[1] * exp(-square(x)) * (1 + " + g +
                      ") + 1e-20 * th[2] * inv(sqrt(abs(x - 0.0123)));\n"));
    for (int method = 0; method < 5; ++method) {
      const Outcome want =
          stan_math_reference(unit, method, 2, [&](double x, const auto& t) {
            using stan::math::inv_logit;
            const double gx = sine ? std::sin(x) : inv_logit(x);
            return t[0] * std::exp(-x * x) * (1 + gx) +
                   1e-20 * t[1] / std::sqrt(std::fabs(x - 0.0123));
          });
      const Outcome got = stanli_run(mir, unit, method, 2);
      const std::string mt = tag + " " + kMethods[method];
      if (std::getenv("QUAD_TRACE"))
        std::printf("%s\n  stanli: %d %s\n  stan:   %d %s\n", mt.c_str(),
                    got.threw, got.what.c_str(), want.threw, want.what.c_str());
      expect_true(mt + ": throws as Stan Math does", got.threw == want.threw);
      if (got.threw && want.threw)
        expect_true(mt + ": the message names Stan Math's error",
                    got.what.find(want.what) != std::string::npos);
    }
  }
}

void kernel_matches_stan_math() {
  for (bool sine : {false, true}) {
    for (const Range& r : kRanges) {
      const std::string mir =
          stanc(std::string("oracle_") + (sine ? "sine" : "exact"),
                integrand_source(r, family_body(sine)));
      for (int method = 0; method < 5; ++method) {
        for (size_t P : {size_t{2}, size_t{17}, size_t{300}}) {
          // Stan Math takes up to a minute on a P=300 case, so only a few
          // run here: one per path and the oscillating cases that raise.
          const bool slow_ok = (!sine && method == 3 && &r == &kRanges[0]) ||
                               (sine && method == 1 && &r == &kRanges[1]) ||
                               (sine && method == 2);
          if (P == 300 && !slow_ok) continue;
          const std::string tag = std::string(kMethods[method]) + " " + r.name +
                                  (sine ? " sine" : " exact") +
                                  " P=" + std::to_string(P);
          const auto t0 = std::chrono::steady_clock::now();
          const Outcome want = stan_math_reference(
              r, method, P,
              [&](double x, const auto& t) { return family(x, t, sine); });
          const auto t1 = std::chrono::steady_clock::now();
          const Outcome got = stanli_run(mir, r, method, P);
          const auto t2 = std::chrono::steady_clock::now();
          if (std::getenv("QUAD_TRACE"))
            std::printf("%s: stan %.3fs stanli %.3fs\n", tag.c_str(),
                        std::chrono::duration<double>(t1 - t0).count(),
                        std::chrono::duration<double>(t2 - t1).count());
          expect_true(tag + ": throws as Stan Math does",
                      got.threw == want.threw);
          if (got.threw || want.threw) {
            if (std::getenv("QUAD_TRACE"))
              std::printf("  stanli: %s\n  stan:   %s\n", got.what.c_str(),
                          want.what.c_str());
            expect_true(tag + ": the message names Stan Math's error",
                        got.what.find(want.what) != std::string::npos);
            continue;
          }
          // Every component of the vector rule makes the scalar rule's own
          // decisions, so the gap is rounding in the integrand and in the
          // order of the gradient sums.
          const double vgap =
              std::abs(got.value - want.value) / std::abs(want.value);
          worst_value_gap = std::max(worst_value_gap, vgap);
          if (!(vgap <= 1e-13)) {
            ++failures;
            std::printf("FAIL %s value %.17g want %.17g\n", tag.c_str(),
                        got.value, want.value);
          }
          double gmax = 0;
          for (double g : want.grad) gmax = std::max(gmax, std::abs(g));
          for (size_t k = 0; k < want.grad.size(); ++k) {
            const double gap = std::abs(got.grad[k] - want.grad[k]) /
                               std::max(std::abs(want.grad[k]), 1e-3 * gmax);
            worst_grad_gap = std::max(worst_grad_gap, gap);
            if (!(gap <= 1e-12)) {
              ++failures;
              std::printf("FAIL %s grad[%zu] %.17g want %.17g\n", tag.c_str(),
                          k, got.grad[k], want.grad[k]);
            }
          }
        }
      }
    }
  }
  print_ulp_measure("test_quadrature", "kernel value gap vs Stan Math",
                    worst_value_gap, 1e-13);
  print_ulp_measure("test_quadrature", "kernel gradient gap vs Stan Math",
                    worst_grad_gap, 1e-12);
}

}  // namespace

int main() {
  vector_rules_match_boost();
  constant_data_leaves_x_r();
  kernel_matches_stan_math();
  kernel_special_cases();
  return finish("test_quadrature");
}
