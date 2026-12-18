// Executor forward/backward on a tiny op list: lp = exp(a) + b.
// Gradient must be {exp(a), 1.0}, value exp(a) + b, both bitwise.
#include "density_ops.hpp"
#include "expect.hpp"

#include "oplist.hpp"
#include <stanli/optable.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

static void expect_i64(const char* what, int64_t got, int64_t want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %-12s got %lld want %lld\n", what, (long long)got,
                (long long)want);
  }
}

// Registering a second kernel for an opcode throws and keeps the first.
static void test_duplicate_registration_refused() {
  using namespace stanli;
  ensure_kernels_registered();
  const Kernel registered = *find_kernel(OP_ADD);
  bool refused = false;
  try {
    register_kernel(OP_ADD, registered);
  } catch (const std::logic_error&) {
    refused = true;
  }
  expect_i64("a second registration for an opcode is refused", refused, 1);
  expect_i64("the refused registration leaves the kernel in place",
             find_kernel(OP_ADD)->forward == registered.forward, 1);
}

int main() {
  using namespace stanli;

  OpList g;
  const int a = g.add_slot(1, /*is_param=*/true);
  const int b = g.add_slot(1, /*is_param=*/true);
  const int ea = g.add_slot(1, false);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_EXPV, {a}, ea);
  g.add_op(OPLIST_ADD, {ea, b}, lp);
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  if (ex.n_params() != 2) {
    std::printf("FAIL n_params got %lld want 2\n", (long long)ex.n_params());
    return 1;
  }
  *ex.param_ptr(a) = 0.3;
  *ex.param_ptr(b) = -1.1;

  expect_eq("forward", ex.forward(), std::exp(0.3) + -1.1);

  // This list has no kernel whose double instantiation changes its value,
  // and a value-only pass must not disturb a gradient taken afterwards.
  // That second half is the safety argument for the mode: gradient() runs
  // its own full forward, so nothing that a value-only sweep skipped can
  // survive into a reverse sweep.
  expect_eq("forward_value_only", ex.forward_value_only(),
            std::exp(0.3) + -1.1);

  double grad[2] = {0, 0};
  const double v = ex.gradient(grad);
  expect_eq("grad value", v, std::exp(0.3) + -1.1);
  expect_eq("d/da", grad[0], std::exp(0.3));
  expect_eq("d/db", grad[1], 1.0);

  // ... and again with a value-only sweep in between.
  ex.forward_value_only();
  double grad2[2] = {0, 0};
  expect_eq("grad after value-only", ex.gradient(grad2), std::exp(0.3) + -1.1);
  expect_eq("d/da after value-only", grad2[0], grad[0]);
  expect_eq("d/db after value-only", grad2[1], grad[1]);

  // A forward followed by a reverse sweep with a unit seed gives the same
  // bits as gradient().
  double grad3[2] = {0, 0};
  expect_eq("forward before reverse", ex.forward(), v);
  ex.reverse(grad3, 1.0);
  expect_eq("reverse d/da", grad3[0], grad[0]);
  expect_eq("reverse d/db", grad3[1], grad[1]);

  // A copy of the shipped Executor gives the same bits as its source, and
  // keeps its own parameters.
  {
    Executor copy(ex.executor());
    double grad4[2] = {0, 0};
    expect_eq("copy value", copy.gradient(grad4), v);
    expect_eq("copy d/da", grad4[0], grad[0]);
    expect_eq("copy d/db", grad4[1], grad[1]);
    copy.params_data()[1] = 2.0;
    expect_eq("copy changed value", copy.gradient(grad4), std::exp(0.3) + 2.0);
    expect_eq("source unchanged", ex.gradient(grad4), v);
  }

  // A large data input between active values. The kernel gets no adjoint
  // for it, and the value and gradient must still be right. Repeating after
  // changing both inputs catches stale values.
  {
    OpList sparse;
    const int sx = sparse.add_slot(1, true);
    const int sd = sparse.add_slot(INT64_C(1) << 20, false);
    const int sp = sparse.add_slot(1, false);
    const int slp = sparse.add_slot(1, false);
    sparse.add_op(OPLIST_INDEX, {sd}, sp, {17});
    sparse.add_op(OP_MUL, {sx, sp}, slp);
    sparse.result_slot = slp;
    OpListRunner sparse_ex(std::move(sparse));
    *sparse_ex.param_ptr(sx) = 2.0;
    sparse_ex.value_ptr(sd)[17] = 3.5;
    double sparse_grad[1] = {0};
    expect_eq("sparse value", sparse_ex.gradient(sparse_grad), 7.0);
    expect_eq("sparse grad", sparse_grad[0], 3.5);
    *sparse_ex.param_ptr(sx) = -4.0;
    sparse_ex.value_ptr(sd)[17] = -1.25;
    expect_eq("sparse value 2", sparse_ex.gradient(sparse_grad), 5.0);
    expect_eq("sparse grad 2", sparse_grad[0], -1.25);
  }

  // The source dies before the copy executes. This is deliberately a
  // black-box lifetime check: under ASan, any copied execution state that
  // still refers to the source is reported when the gradient runs.
  std::unique_ptr<Executor> idata_copy;
  {
    OpList source;
    const int source_param = source.add_slot(3, true);
    const int source_result = source.add_slot(1, false);
    source.add_op(OPLIST_INDEX, {source_param}, source_result, {1});
    source.result_slot = source_result;
    Executor source_ex(lower_oplist(source, {}));
    source_ex.params_data()[0] = 2.0;
    source_ex.params_data()[1] = 7.0;
    source_ex.params_data()[2] = -3.0;
    idata_copy = std::make_unique<Executor>(source_ex);
  }
  double idata_grad[3] = {0, 0, 0};
  expect_eq("copied idata value", idata_copy->gradient(idata_grad), 7.0);
  expect_eq("copied idata d0", idata_grad[0], 0.0);
  expect_eq("copied idata d1", idata_grad[1], 1.0);
  expect_eq("copied idata d2", idata_grad[2], 0.0);

  // Scalar and vector densities need differently sized scratch, with an op
  // that needs none between them. Check the whole lifecycle of a copy whose
  // source has died.
  std::unique_ptr<Executor> density_copy;
  double density_value = 0.0;
  {
    OpList density;
    const int mu = density.add_slot(1, true);
    const int sigma = density.add_slot(1, true);
    const int scalar_y = density.add_slot(1, false);
    const int vector_y = density.add_slot(3, false);
    const int zero = density.add_slot(1, false);
    const int scalar_lp = density.add_slot(1, false);
    const int shifted_lp = density.add_slot(1, false);
    const int vector_lp = density.add_slot(1, false);
    const int total_lp = density.add_slot(1, false);
    stanli::testutil::add_density(density, OP_NORMAL_LPDF,
                                  {scalar_y, mu, sigma}, scalar_lp);
    density.ops.back().variant = 0x06;  // mu and sigma active
    density.add_op(OP_ADD, {scalar_lp, zero}, shifted_lp);
    stanli::testutil::add_density(density, OP_NORMAL_LPDF,
                                  {vector_y, mu, sigma}, vector_lp);
    density.ops.back().variant = 0x06;
    density.add_op(OPLIST_ADD, {shifted_lp, vector_lp}, total_lp);
    density.result_slot = total_lp;
    std::vector<std::vector<double>> data(density.slots.size());
    data[(size_t)scalar_y] = {2.0};
    data[(size_t)vector_y] = {1.0, 3.0, -1.0};
    data[(size_t)zero] = {0.0};
    Executor source(lower_oplist(density, data));
    source.params_data()[0] = 0.0;
    source.params_data()[1] = 1.0;
    double density_grad[2];
    density_value = source.gradient(density_grad);
    expect_eq("density dmu", density_grad[0], 5.0);
    expect_eq("density dsigma", density_grad[1], 11.0);
    density_copy = std::make_unique<Executor>(source);
  }
  for (int repeat = 0; repeat < 8; ++repeat) {
    density_copy->forward_value_only();
    double density_grad[2];
    expect_eq("copied density", density_copy->gradient(density_grad),
              density_value);
    expect_eq("copied density dmu", density_grad[0], 5.0);
    expect_eq("copied density dsigma", density_grad[1], 11.0);
  }
  density_copy->params_data()[0] = 1.0;
  density_copy->params_data()[1] = 2.0;
  double changed_density_grad[2];
  density_copy->gradient(changed_density_grad);
  expect_eq("changed density dmu", changed_density_grad[0], 0.25);
  expect_eq("changed density dsigma", changed_density_grad[1], -0.875);

  // A forward-only program need not add to the target.
  {
    OpList no_result;
    const int nr_in = no_result.add_slot(1, false);
    const int nr_out = no_result.add_slot(1, false);
    no_result.add_op(OP_EXPV, {nr_in}, nr_out);
    std::vector<std::vector<double>> data(no_result.slots.size());
    data[(size_t)nr_in] = {-0.4};
    const OpListLayout layout = oplist_layout(no_result);
    Executor nr_ex(lower_oplist(no_result, data, /*gradient=*/false));
    nr_ex.run_forward_only();
    expect_eq("no-result forward",
              *nr_ex.value_ptr((int)layout.at[(size_t)nr_out]), std::exp(-0.4));
  }

  // A program with no ops and no parameters still returns its target.
  {
    OpList constant;
    const int constant_result = constant.add_slot(1, false);
    constant.result_slot = constant_result;
    OpListRunner constant_ex(std::move(constant));
    *constant_ex.value_ptr(constant_result) = 2.75;
    double no_grad = 0.0;
    expect_eq("constant result", constant_ex.gradient(&no_grad), 2.75);
  }

  test_duplicate_registration_refused();

  return finish("test_executor");
}
