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
// the same outcome (a value, or a raise of the same kind), and a value,
// error estimate and L1 norm within 1e-14 of the scalar rule's L1 norm. The
// rules read Boost's own tables and sum in Boost's order, so on the Mac the
// gap is 0; the bound leaves room for a compiler that contracts a multiply
// and an add differently in the two copies.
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
    if (gap <= 1e-14) return;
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

// Runs a vector rule on the family members from `offset` on, and checks
// each component against the scalar rule. When a component raises, the
// components after it stop (Stan Math would report the first raise), so
// the check covers the components up to the first raise and the next run
// starts after it.
template <class Vector, class ScalarRule>
void compare_family(const std::string& what, size_t n, const Vector& run,
                    const ScalarRule& scalar_rule) {
  quad::vec::Result res;
  for (size_t offset = 0; offset < n;) {
    const size_t count = n - offset;
    run(offset, count, res);
    size_t c = 0;
    for (; c < count; ++c) {
      compare(what + " " + std::to_string(offset + c), scalar_rule(offset + c),
              res, c);
      if (res.raise[c]) break;
    }
    offset += std::min(c + 1, count);
  }
}

void vector_rules_match_boost() {
  using namespace quad::vec;
  Tables tab;
  Scratch scratch;
  GaussKronrod gk;
  const double inf = std::numeric_limits<double>::infinity();
  for (double tol : {std::sqrt(kEps), 1e-6, 1e-12}) {
    for (size_t mr : {size_t{3}, size_t{9}, size_t{15}}) {
      const std::string tag =
          " tol " + std::to_string(tol) + " mr " + std::to_string(mr);
      const auto mr_u = static_cast<unsigned>(mr);
      auto gk_scalar = [&](const std::vector<Phi>& fam, double a, double b) {
        return [&fam, a, b, tol, mr_u](size_t c) {
          return scalar([&](double* e, double* l) {
            return boost::math::quadrature::gauss_kronrod<double, 21>::
                integrate([&](double x) { return fam[c](x, kNaN); }, a, b, mr_u,
                          tol, e, l);
          });
        };
      };
      auto gk_vector = [&](const std::vector<Phi>& fam, double a, double b) {
        return [&gk, &fam, a, b, tol, mr_u](size_t offset, size_t count,
                                            Result& res) {
          gk.integrate(
              [&](double x, double* out) {
                for (size_t c = 0; c < count; ++c)
                  out[c] = fam[offset + c](x, kNaN);
              },
              a, b, mr_u, tol, count, res);
        };
      };
      {
        const auto fam = finite_family();
        boost::math::quadrature::tanh_sinh<double> ts(mr);
        for (auto ab : {std::pair{0.0, 1.0}, std::pair{-2.0, 0.0},
                        std::pair{0.25, 7.5}}) {
          const double a = ab.first, b = ab.second;
          compare_family(
              "tanh_sinh xc" + tag, fam.size(),
              [&](size_t offset, size_t count, Result& res) {
                tanh_sinh_xc(
                    tab, scratch,
                    [&](double x, double xc, double* out) {
                      for (size_t c = 0; c < count; ++c)
                        out[c] = fam[offset + c](x, xc);
                    },
                    a, b, count, tol, mr, res);
              },
              [&](size_t c) {
                return scalar([&](double* e, double* l) {
                  return ts.integrate(fam[c], a, b, tol, e, l);
                });
              });
          compare_family(
              "tanh_sinh x" + tag, fam.size(),
              [&](size_t offset, size_t count, Result& res) {
                tanh_sinh_x(
                    tab, scratch,
                    [&](double x, double* out) {
                      for (size_t c = 0; c < count; ++c)
                        out[c] = fam[offset + c](x, kNaN);
                    },
                    a, b, count, tol, mr, res);
              },
              [&](size_t c) {
                return scalar([&](double* e, double* l) {
                  return ts.integrate([&](double x) { return fam[c](x, kNaN); },
                                      a, b, tol, e, l);
                });
              });
          compare_family("gauss_kronrod" + tag, fam.size(),
                         gk_vector(fam, a, b), gk_scalar(fam, a, b));
        }
      }
      {
        // The one-argument tanh-sinh maps a limit at DBL_MAX to a half line
        // or the whole line.
        const auto fam = half_line_family();
        boost::math::quadrature::tanh_sinh<double> ts(mr);
        const double big = std::numeric_limits<double>::max();
        for (auto ab :
             {std::pair{-big, 0.0}, std::pair{0.0, big}, std::pair{-big, 2.5},
              std::pair{-1.5, big}, std::pair{-big, big}}) {
          const double a = ab.first, b = ab.second;
          compare_family(
              "tanh_sinh x at DBL_MAX" + tag, fam.size(),
              [&](size_t offset, size_t count, Result& res) {
                tanh_sinh_x(
                    tab, scratch,
                    [&](double x, double* out) {
                      for (size_t c = 0; c < count; ++c)
                        out[c] = fam[offset + c](x, kNaN);
                    },
                    a, b, count, tol, mr, res);
              },
              [&](size_t c) {
                return scalar([&](double* e, double* l) {
                  return ts.integrate([&](double x) { return fam[c](x, kNaN); },
                                      a, b, tol, e, l);
                });
              });
        }
      }
      {
        const auto fam = half_line_family();
        boost::math::quadrature::exp_sinh<double> es(mr);
        for (auto ab :
             {std::pair{0.0, inf}, std::pair{-2.0, inf}, std::pair{1.5, inf},
              std::pair{-inf, 3.0}, std::pair{-inf, 0.0}}) {
          const double a = ab.first, b = ab.second;
          compare_family(
              "exp_sinh" + tag, fam.size(),
              [&](size_t offset, size_t count, Result& res) {
                exp_sinh_range(
                    tab, scratch,
                    [&](double x, double* out) {
                      for (size_t c = 0; c < count; ++c)
                        out[c] = fam[offset + c](x, kNaN);
                    },
                    a, b, count, tol, mr, res);
              },
              [&](size_t c) {
                return scalar([&](double* e, double* l) {
                  return es.integrate([&](double x) { return fam[c](x, kNaN); },
                                      a, b, tol, e, l);
                });
              });
          compare_family("gauss_kronrod half line" + tag, fam.size(),
                         gk_vector(fam, a, b), gk_scalar(fam, a, b));
        }
      }
      {
        const auto fam = line_family();
        boost::math::quadrature::sinh_sinh<double> ss(mr);
        compare_family(
            "sinh_sinh" + tag, fam.size(),
            [&](size_t offset, size_t count, Result& res) {
              sinh_sinh(
                  tab, scratch,
                  [&](double x, double* out) {
                    for (size_t c = 0; c < count; ++c)
                      out[c] = fam[offset + c](x, kNaN);
                  },
                  count, tol, mr, res);
            },
            [&](size_t c) {
              return scalar([&](double* e, double* l) {
                return ss.integrate([&](double x) { return fam[c](x, kNaN); },
                                    tol, e, l);
              });
            });
        compare_family("gauss_kronrod line" + tag, fam.size(),
                       gk_vector(fam, -inf, inf), gk_scalar(fam, -inf, inf));
      }
    }
  }
  print_ulp_measure("test_quadrature", "vector rule gap (of L1)",
                    worst_rule_gap, 1e-14);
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

// The limits of one case. A limit is the parameter a (or b), or data: the
// Stan expression lo (or hi), whose value is in a (or b).
struct Range {
  const char* name;
  const char* lo;  // Stan expression of the lower limit
  const char* hi;
  double a, b;
  bool a_param, b_param;
};

const double kInf = std::numeric_limits<double>::infinity();
const double kBig = std::numeric_limits<double>::max();

const Range kRanges[] = {
    {"a<0<b", "a", "b", -0.8, 1.3, true, true},
    {"0<a<b", "a", "b", 0.2, 1.7, true, true},
    {"[a,inf)", "a", "positive_infinity()", -0.4, kInf, true, false},
    {"(-inf,b]", "negative_infinity()", "b", -kInf, 0.6, false, true},
    {"(-inf,inf)", "negative_infinity()", "positive_infinity()", -kInf, kInf,
     false, false},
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
    var v = r.a_param ? (r.b_param ? run(a, b) : run(a, r.b))
                      : (r.b_param ? run(r.a, b) : run(r.a, r.b));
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
  in[P] = r.a_param ? r.a : 0.0;
  in[P + 1] = r.b_param ? r.b : 0.0;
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
  const Range unit{"[-1,1]", "a", "b", -1.0, 1.0, true, true};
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

// Cases from review, each against Stan Math:
// - A limit at -DBL_MAX or DBL_MAX: Boost's one-argument tanh-sinh, the
//   exp-sinh and the Gauss-Kronrod rule treat it as infinite.
// - An integrand that does not vanish at +infinity and rejects at x < 0:
//   Boost checks +infinity first, so the error is Boost's, not the reject.
// - An integrand that rejects at two nodes: the error names the node that
//   the scalar rule reaches first (Gauss-Kronrod visits its Gauss nodes
//   first).
void kernel_review_cases() {
  const Range big_ranges[] = {
      {"[-DBL_MAX,inf)", "-1.7976931348623157e308", "positive_infinity()",
       -kBig, kInf, false, false},
      {"(-inf,DBL_MAX]", "negative_infinity()", "1.7976931348623157e308", -kInf,
       kBig, false, false},
      {"[-DBL_MAX,b]", "-1.7976931348623157e308", "b", -kBig, 0.6, false, true},
      {"[a,DBL_MAX]", "a", "1.7976931348623157e308", -0.4, kBig, true, false},
      {"[-DBL_MAX,DBL_MAX]", "-1.7976931348623157e308",
       "1.7976931348623157e308", -kBig, kBig, false, false},
  };
  auto check = [&](const std::string& tag, const Outcome& got,
                   const Outcome& want) {
    expect_true(tag + ": throws as Stan Math does", got.threw == want.threw);
    if (got.threw && want.threw) {
      expect_true(tag + ": the message names Stan Math's error",
                  got.what.find(want.what) != std::string::npos);
      if (std::getenv("QUAD_TRACE"))
        std::printf("%s\n  stanli: %s\n  stan:   %s\n", tag.c_str(),
                    got.what.c_str(), want.what.c_str());
    }
    if (got.threw || want.threw) return;
    expect_ulp_of(tag + " value", got.value, want.value, want.value, 4);
    double gmax = 0;
    for (double g : want.grad) gmax = std::max(gmax, std::abs(g));
    for (size_t k = 0; k < want.grad.size(); ++k)
      expect_ulp_of(tag + " grad " + std::to_string(k), got.grad[k],
                    want.grad[k], gmax, 16);
  };
  for (const Range& r : big_ranges) {
    const std::string mir =
        stanc("dbl_max", integrand_source(r, family_body(false)));
    for (int method = 0; method < 5; ++method) {
      const Outcome want = stan_math_reference(
          r, method, 3,
          [&](double x, const auto& t) { return family(x, t, false); });
      check(std::string(kMethods[method]) + " " + r.name,
            stanli_run(mir, r, method, 3), want);
    }
  }
  {
    const Range line{"(-inf,inf)",
                     "negative_infinity()",
                     "positive_infinity()",
                     -kInf,
                     kInf,
                     false,
                     false};
    const std::string mir =
        stanc("reject_left",
              integrand_source(line,
                               "    if (x < 0) reject(\"negative called\");\n"
                               "    return th[1] + th[2];\n"));
    for (int method = 0; method < 5; ++method) {
      const Outcome want =
          stan_math_reference(line, method, 2, [](double x, const auto& t) {
            if (x < 0) throw std::domain_error("negative called");
            return t[0] + t[1];
          });
      check(std::string("reject at x < 0 ") + kMethods[method],
            stanli_run(mir, line, method, 2), want);
    }
  }
  {
    // The value raises in row 0 (NaN everywhere); the partial, which would
    // reach a node that rejects, must stay stopped.
    const Range unit{"[0,1]", "0", "1", 0.0, 1.0, false, false};
    const std::string mir = stanc(
        "late_node",
        integrand_source(
            unit,
            "    if (0.548 < x && x < 0.550) reject(\"late node\");\n"
            "    return not_a_number() + th[1] * exp(40 * x) + th[2];\n"));
    for (int method = 0; method < 3; ++method) {
      const Outcome want =
          stan_math_reference(unit, method, 2, [](double x, const auto& t) {
            using std::exp;
            if (0.548 < x && x < 0.550) throw std::domain_error("late node");
            return stan::math::NOT_A_NUMBER + t[0] * exp(40 * x) + t[1];
          });
      check(std::string("value raises in row 0 ") + kMethods[method],
            stanli_run(mir, unit, method, 2), want);
    }
  }
  {
    // The value converges and the first partial raises below 0 (its
    // integrand is infinite there), so the second piece runs for the value
    // alone while the callback still writes every component.
    const Range unit{"[-1,1]", "-1", "1", -1.0, 1.0, false, false};
    const std::string mir = stanc(
        "narrow_second",
        integrand_source(
            unit,
            "    return exp(-square(x)) + (x < 0 ? cbrt(th[1] - 0.3) : th[1])\n"
            "           + th[2];\n"));
    for (int method = 0; method < 3; ++method) {
      const Outcome want =
          stan_math_reference(unit, method, 2, [](double x, const auto& t) {
            using std::exp;
            using std::cbrt;
            using stan::math::cbrt;
            if (x < 0) return exp(-x * x) + cbrt(t[0] - 0.3) + t[1];
            return exp(-x * x) + t[0] + t[1];
          });
      check(
          std::string("partial raises in the first piece ") + kMethods[method],
          stanli_run(mir, unit, method, 2), want);
    }
  }
  {
    // f is 0 (th[1] = 0.3), so the value converges before it reaches the
    // node that rejects; Stan Math then evaluates f(a) and rejects there,
    // before any partial's integral reaches that node.
    const Range lower{"[a,1]", "a", "1", 0.0, 1.0, true, false};
    const std::string mir = stanc(
        "endpoint_first",
        integrand_source(
            lower,
            "    if (x == 0) reject(\"endpoint\");\n"
            "    if (0.548 < x && x < 0.550) reject(\"late derivative\");\n"
            "    return (th[1] - 0.3) * exp(40 * x) + 0 * th[2];\n"));
    for (int method = 0; method < 5; ++method) {
      const Outcome want =
          stan_math_reference(lower, method, 2, [](double x, const auto& t) {
            using std::exp;
            if (x == 0) throw std::domain_error("endpoint");
            if (0.548 < x && x < 0.550)
              throw std::domain_error("late derivative");
            return (t[0] - 0.3) * exp(40 * x) + 0 * t[1];
          });
      check(std::string("endpoint before a partial ") + kMethods[method],
            stanli_run(mir, lower, method, 2), want);
    }
  }
  {
    // The first piece of the split at 0 raises (NaN everywhere); Stan Math
    // never reaches the second, where the integrand rejects.
    const Range unit{"[-1,1]", "-1", "1", -1.0, 1.0, false, false};
    const std::string mir =
        stanc("split_raise",
              integrand_source(
                  unit,
                  "    if (x > 0.5) reject(\"second piece\");\n"
                  "    return x < 0 ? not_a_number() : th[1] + th[2];\n"));
    for (int method = 0; method < 3; ++method) {
      const Outcome want =
          stan_math_reference(unit, method, 2, [](double x, const auto& t) {
            if (x > 0.5) throw std::domain_error("second piece");
            return x < 0 ? (t[0] + t[1]) * stan::math::NOT_A_NUMBER
                         : t[0] + t[1];
          });
      check(std::string("raise in the first piece ") + kMethods[method],
            stanli_run(mir, unit, method, 2), want);
    }
  }
  {
    const Range unit{"[-1,1]", "-1", "1", -1.0, 1.0, false, false};
    const std::string mir =
        stanc("reject_two",
              integrand_source(
                  unit,
                  "    if (0.29 < x && x < 0.30) reject(\"even-node\");\n"
                  "    if (0.43 < x && x < 0.44) reject(\"odd-node\");\n"
                  "    return th[1] * exp(-x) + th[2];\n"));
    for (int method = 0; method < 5; ++method) {
      const Outcome want =
          stan_math_reference(unit, method, 2, [](double x, const auto& t) {
            using std::exp;
            if (0.29 < x && x < 0.30) throw std::domain_error("even-node");
            if (0.43 < x && x < 0.44) throw std::domain_error("odd-node");
            return t[0] * exp(-x) + t[1];
          });
      check(std::string("reject at two nodes ") + kMethods[method],
            stanli_run(mir, unit, method, 2), want);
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
          // decisions on the same nodes, so the gaps are 0 on the Mac; the
          // bounds leave room for differences in floating-point contraction
          // between the callback and Stan Math's autodiff.
          const double vgap =
              std::abs(got.value - want.value) / std::abs(want.value);
          worst_value_gap = std::max(worst_value_gap, vgap);
          if (!(vgap <= 1e-15)) {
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
            if (!(gap <= 1e-14)) {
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
                    worst_value_gap, 1e-15);
  print_ulp_measure("test_quadrature", "kernel gradient gap vs Stan Math",
                    worst_grad_gap, 1e-14);
}

}  // namespace

int main() {
  vector_rules_match_boost();
  constant_data_leaves_x_r();
  kernel_matches_stan_math();
  kernel_special_cases();
  kernel_review_cases();
  return finish("test_quadrature");
}
