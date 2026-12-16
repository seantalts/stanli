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

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

std::string stanc(const std::string& name, const std::string& src) {
  const StancResult r =
      embedded_stanc_compile(src.c_str(), (name + ".stan").c_str(), nullptr,
                             0, 0);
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
    expect_true("x_r holds exactly the reals the callback reads",
                static_cast<size_t>(spec->prog->callback.n_xr) ==
                    spec->x_r.size());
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

}  // namespace

int main() {
  constant_data_leaves_x_r();
  return finish("test_quadrature");
}
