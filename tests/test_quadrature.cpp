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

#include <boost/math/quadrature/exp_sinh.hpp>
#include <boost/math/quadrature/gauss_kronrod.hpp>
#include <boost/math/quadrature/sinh_sinh.hpp>
#include <boost/math/quadrature/tanh_sinh.hpp>

#include <cmath>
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

}  // namespace

int main() {
  vector_rules_match_boost();
  constant_data_leaves_x_r();
  return finish("test_quadrature");
}
