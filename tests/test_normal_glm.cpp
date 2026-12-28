// Differential oracle is the preceding kernel's unit-seeded Stan Math tape.
// Independent CmdStan corpus checks complement these exact internal checks.
#include "density_ops.hpp"
#include "expect.hpp"

#include "oplist.hpp"
#include <stanli/optable.hpp>
#include <stan/math.hpp>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace stanli;
using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using CMapM = Eigen::Map<const MatD>;
using CMapV = Eigen::Map<const VecD>;
using VarV = Eigen::Matrix<stan::math::var, -1, 1>;
double reference_normal_glm(KernelCtx& ctx) {
  const GlmLayout layout = glm_layout(ctx.idata, ctx.n_idata);
  const int64_t rows = layout.rows, cols = layout.cols;
  const bool propto = (ctx.variant & 0x80u) != 0;
  // y is a parameter when stanc3's --O1 partial evaluator built the GLM
  // out of `theta ~ normal(X * b, s)`: the outcome needs its gradient
  // back. y-as-data (every hand-written GLM) keeps the double fast path.
  const bool y_var = (ctx.variant & 0x1u) != 0;
  // X is a parameter when the model reads `y ~ normal_id_glm(X, ...)` with a
  // parameter design matrix; a data X (the common case) keeps the map.
  const bool x_var = (ctx.variant & 0x2u) != 0;
  stan::math::nested_rev_autodiff nested;
  using stan::math::var;
  using VarM = Eigen::Matrix<var, -1, -1>;
  const bool one_y = ctx.in[0].len == 1;
  CMapV yd(ctx.in[0].data, ctx.in[0].len);
  CMapM Xd(ctx.in[1].data, rows, cols);
  VarM Xv(x_var ? rows : 0, x_var ? cols : 0);
  for (int64_t j = 0; j < Xv.cols(); ++j)
    for (int64_t i = 0; i < Xv.rows(); ++i)
      Xv(i, j) = ctx.in[1].data[j * rows + i];
  var y_scalar = ctx.in[0].len ? ctx.in[0].data[0] : 0.0;
  VarV yv(y_var && !one_y ? ctx.in[0].len : 0);
  for (int64_t i = 0; i < yv.size(); ++i) yv(i) = ctx.in[0].data[i];
  VarV alpha(ctx.in[2].len), beta(ctx.in[3].len), sigma(ctx.in[4].len);
  for (int64_t i = 0; i < ctx.in[2].len; ++i) alpha(i) = ctx.in[2].data[i];
  for (int64_t i = 0; i < ctx.in[3].len; ++i) beta(i) = ctx.in[3].data[i];
  for (int64_t i = 0; i < ctx.in[4].len; ++i) sigma(i) = ctx.in[4].data[i];
  var out;
  const bool one_a = ctx.in[2].len == 1, one_s = ctx.in[4].len == 1;
  const bool sigma_data = propto && (ctx.variant & 0x10u) == 0;
  const bool others_data = propto && (ctx.variant & 0xfu) == 0;
  CMapV alpha_d(ctx.in[2].data, ctx.in[2].len);
  CMapV beta_d(ctx.in[3].data, ctx.in[3].len);
  CMapV sigma_d(ctx.in[4].data, ctx.in[4].len);
  auto call = [&](auto&& y, auto&& x, auto&& a, auto&& b, auto&& s) {
    if (propto) return var(stan::math::normal_id_glm_lpdf<true>(y, x, a, b, s));
    return var(stan::math::normal_id_glm_lpdf<false>(y, x, a, b, s));
  };
  auto dispatch = [&](auto&& y, auto&& x) {
    if (others_data && sigma_data) {
      if (one_a && one_s)
        out = call(y, x, alpha_d(0), beta_d, sigma_d(0));
      else if (one_a)
        out = call(y, x, alpha_d(0), beta_d, sigma_d);
      else if (one_s)
        out = call(y, x, alpha_d, beta_d, sigma_d(0));
      else
        out = call(y, x, alpha_d, beta_d, sigma_d);
    } else if (sigma_data) {
      if (one_a && one_s)
        out = call(y, x, alpha(0), beta, sigma_d(0));
      else if (one_a)
        out = call(y, x, alpha(0), beta, sigma_d);
      else if (one_s)
        out = call(y, x, alpha, beta, sigma_d(0));
      else
        out = call(y, x, alpha, beta, sigma_d);
    } else if (one_a && one_s) {
      out = call(y, x, alpha(0), beta, sigma(0));
    } else if (one_a) {
      out = call(y, x, alpha(0), beta, sigma);
    } else if (one_s) {
      out = call(y, x, alpha, beta, sigma(0));
    } else {
      out = call(y, x, alpha, beta, sigma);
    }
  };
  const bool row_x = layout.row_vector_design();
  auto pick_x = [&](auto&& y) {
    if (row_x) {
      if (x_var)
        dispatch(y, Xv.row(0));
      else
        dispatch(y, Xd.row(0));
    } else if (x_var) {
      dispatch(y, Xv);
    } else {
      dispatch(y, Xd);
    }
  };
  if (y_var) {
    if (one_y)
      pick_x(y_scalar);
    else
      pick_x(yv);
  } else if (one_y) {
    pick_x(ctx.in[0].data[0]);
  } else {
    pick_x(yd);
  }
  const double v = out.val();
  // One tape per gradient, not two. The forward differentiates it once
  // with a seed of 1 and keeps the partials; the backward is then the
  // contraction every other native kernel does. This used to build the
  // whole var tape in the forward, throw it away, and build it again in
  // the backward to call grad() -- 90.9% of diamonds' gradient, and more
  // work than CmdStan does for the same statement.
  if (!values_only(ctx)) {
    stan::math::grad(out.vi_);
    double* s = ctx.scratch;
    if (y_var) {
      if (one_y)
        *s++ = y_scalar.adj();
      else
        for (int64_t i = 0; i < yv.size(); ++i) *s++ = yv(i).adj();
    }
    // Column-major, matching the slot layout the backward scatters into.
    for (int64_t j = 0; j < Xv.cols(); ++j)
      for (int64_t i = 0; i < Xv.rows(); ++i) *s++ = Xv(i, j).adj();
    for (int64_t i = 0; i < ctx.in[2].len; ++i) *s++ = alpha(i).adj();
    for (int64_t i = 0; i < ctx.in[3].len; ++i) *s++ = beta(i).adj();
    for (int64_t i = 0; i < ctx.in[4].len; ++i) *s++ = sigma(i).adj();
  }
  return v;
}

static void check(int n, int cols, unsigned mask, unsigned scalar, bool row_x,
                  bool propto, double weight, int invalid = -1) {
  const int rows = row_x ? 1 : n;
  const int lens[] = {(scalar & 1u) ? 1 : n, rows * cols, (scalar & 2u) ? 1 : n,
                      cols, (scalar & 4u) ? 1 : n};
  std::array<std::vector<double>, 5> inputs, adjoints;
  int total = 0;
  for (int k = 0; k < 5; ++k) {
    total += lens[k];
    inputs[k].resize(lens[k]);
    adjoints[k].resize(lens[k], -0.25);
    for (int i = 0; i < lens[k]; ++i)
      inputs[k][i] =
          k == 4 ? 0.7 + 0.05 * (i % 5) : std::sin(0.23 * i + 0.31 * k);
  }
  if (invalid >= 0 && !inputs[invalid].empty())
    inputs[invalid][0] =
        invalid == 4 ? -1.0 : std::numeric_limits<double>::infinity();
  std::vector<double> scratch(total, 123.0), expected(total, 456.0);
  int idata[] = {rows, cols, row_x ? kGlmRowVectorDesign : 0};
  double value = 0;
  KernelCtx ctx;
  ctx.n_in = 5;
  ctx.idata = idata;
  ctx.n_idata = 3;
  ctx.variant = mask | (propto ? 0x80u : 0u);
  ctx.out = {&value, 1};
  ctx.out_adj = weight;
  ctx.scratch = scratch.data();
  for (int k = 0; k < 5; ++k) {
    ctx.in[k] = {inputs[k].data(), lens[k]};
    ctx.in_adj[k] = {(mask & (1u << k)) ? adjoints[k].data() : nullptr,
                     lens[k]};
  }
  const auto* kernel = find_kernel(OP_NORMAL_ID_GLM_LPDF);
  const auto bytes =
      stan::math::ChainableStack::instance_->memalloc_.bytes_allocated();
  std::string error, reference_error;
  try {
    kernel->forward(ctx);
  } catch (const std::exception& e) {
    error = e.what();
  }
  const auto after =
      stan::math::ChainableStack::instance_->memalloc_.bytes_allocated();
  if (after != bytes) {
    ++failures;
    std::printf("FAIL recorder grew Stan arena %zu -> %zu\n", bytes, after);
  }
  KernelCtx reference = ctx;
  reference.scratch = expected.data();
  double expected_value = 0;
  try {
    expected_value = reference_normal_glm(reference);
  } catch (const std::exception& e) {
    reference_error = e.what();
  }
  if (error != reference_error) {
    ++failures;
    std::printf("FAIL rejection mismatch: %s / %s\n", error.c_str(),
                reference_error.c_str());
  }
  if (!error.empty() || !reference_error.empty()) return;
  const std::string tag =
      "normal glm n=" + std::to_string(n) + " cols=" + std::to_string(cols) +
      " mask=" + std::to_string(mask) + " scalar=" + std::to_string(scalar) +
      " row=" + std::to_string(row_x);
  expect_eq_or_both_nan(tag + " value", value, expected_value);
  kernel->backward(ctx);
  size_t at = 0;
  for (int k = 0; k < 5; ++k) {
    if (k < 2 && !(mask & (1u << k))) continue;
    for (int i = 0; i < lens[k]; ++i, ++at) {
      // The backward reads only an active argument's partials.
      if (mask & (1u << k))
        expect_eq_or_both_nan(tag + " partial " + std::to_string(at),
                              scratch[at], expected[at]);
      const double want =
          (mask & (1u << k)) ? -0.25 + weight * expected[at] : -0.25;
      expect_eq_or_both_nan(tag + " scatter", adjoints[k][i], want);
    }
  }
  if (n == 5 && cols == 3 && mask == 31 && scalar == 6 && !row_x) {
    OpList graph;
    std::vector<int> slots;
    for (int k = 0; k < 5; ++k) slots.push_back(graph.add_slot(lens[k], true));
    const int out = graph.add_slot(1, false);
    stanli::testutil::add_density(
        graph, OP_NORMAL_ID_GLM_LPDF,
        {slots[0], slots[1], slots[2], slots[3], slots[4]}, out,
        testutil::glm_idata({}, rows, cols));
    graph.ops.back().variant = ctx.variant;
    graph.result_slot = out;
    OpListRunner ex(std::move(graph));
    for (int k = 0; k < 5; ++k)
      std::copy(inputs[k].begin(), inputs[k].end(), ex.param_ptr(slots[k]));
    expect_eq_or_both_nan(tag + " value only", ex.forward_value_only(),
                          expected_value);
    std::vector<double> gradients(total);
    expect_eq_or_both_nan(tag + " after value only",
                          ex.gradient(gradients.data()), expected_value);
    for (int i = 0; i < total; ++i)
      expect_eq_or_both_nan(tag + " gradient after value only", gradients[i],
                            0.0 + expected[i]);
  }
  kernel->forward(ctx);
  expect_eq_or_both_nan(tag + " reused", value, expected_value);
}

int main() {
  if (std::string(find_kernel(OP_NORMAL_ID_GLM_LPDF)->derivative_mechanism) !=
      "closed form") {
    ++failures;
    std::printf("FAIL normal GLM derivative classification\n");
  }
  // Before the oracle can grow the arena, a large active design proves this
  // candidate does not allocate the scalar-var matrix of the former path.
  check(2048, 8, 31, 6, false, false, -0.73);
  for (int n : {0, 1, 5, 32})
    for (int cols : {0, 1, 3})
      for (unsigned mask : {0u, 4u, 8u, 16u, 28u, 29u, 30u, 31u})
        for (unsigned scalar = 0; scalar < 8; ++scalar)
          for (bool row : {false, true}) {
            if (row && (scalar & 1u) && n != 1) continue;
            for (bool propto : {false, true})
              check(n, cols, mask, scalar, row, propto, -0.73);
          }
  for (double seed : {0.0, -0.0, 1.0, 1e-308, 1e308,
                      std::numeric_limits<double>::infinity()}) {
    check(5, 3, 31, 0, false, false, seed);
    check(0, 3, 28, 6, false, false, seed);
  }
  for (int invalid = 0; invalid < 5; ++invalid)
    for (bool propto : {false, true})
      check(5, 3, 31, 6, false, propto, 1.0, invalid);
  // Exercise the fused BLAS scalar-sigma path (rows >= 4096, cols >= 16) for
  // scalar and vector intercepts, active/inactive alpha/sigma, and domain
  // errors.
  auto check_blas = [](int n, int cols, unsigned mask, unsigned scalar,
                       bool propto, int invalid = -1) {
    const int lens[] = {n, n * cols, (scalar & 2u) ? 1 : n, cols, 1};
    std::array<std::vector<double>, 5> inputs, adjoints;
    int total = 0;
    for (int k = 0; k < 5; ++k) {
      total += lens[k];
      inputs[k].resize(lens[k]);
      adjoints[k].resize(lens[k], -0.25);
      for (int i = 0; i < lens[k]; ++i)
        inputs[k][i] = k == 4 ? 1.3 : std::sin(0.17 * i + 0.31 * k);
    }
    if (invalid >= 0)
      inputs[invalid][lens[invalid] / 2] =
          invalid == 4 ? -1.0 : std::numeric_limits<double>::infinity();
    std::vector<double> scratch(total, 123.0), expected(total, 456.0);
    int idata[] = {n, cols, 0};
    double value = 0.0;
    KernelCtx ctx;
    ctx.n_in = 5;
    ctx.idata = idata;
    ctx.n_idata = 3;
    ctx.variant = mask | (propto ? 0x80u : 0u);
    ctx.out = {&value, 1};
    ctx.out_adj = -0.73;
    ctx.scratch = scratch.data();
    for (int k = 0; k < 5; ++k) {
      ctx.in[k] = {inputs[k].data(), lens[k]};
      ctx.in_adj[k] = {(mask & (1u << k)) ? adjoints[k].data() : nullptr,
                       lens[k]};
    }
    const auto* kernel = find_kernel(OP_NORMAL_ID_GLM_LPDF);
    std::string err, ref_err;
    try {
      kernel->forward(ctx);
    } catch (const std::exception& e) {
      err = e.what();
    }
    KernelCtx ref = ctx;
    ref.scratch = expected.data();
    double want = 0.0;
    try {
      want = reference_normal_glm(ref);
    } catch (const std::exception& e) {
      ref_err = e.what();
    }
    if (err != ref_err) {
      ++failures;
      std::printf("FAIL blas rejection mismatch: %s / %s\n", err.c_str(),
                  ref_err.c_str());
    }
    if (!err.empty() || !ref_err.empty()) return;
    const std::string tag = "normal glm blas n=" + std::to_string(n) +
                            " mask=" + std::to_string(mask) +
                            " scalar=" + std::to_string(scalar);
    expect_ulp(tag + " value", value, want, 64);
    for (int k = 2, at = 0; k < 5; at += lens[k++]) {
      if (!(mask & (1u << k))) continue;
      for (int i = 0; i < lens[k]; ++i)
        expect_ulp(tag + " p" + std::to_string(k), scratch[at + i],
                   expected[at + i], 128);
    }
  };
  for (unsigned mask : {8u, 12u, 24u, 28u})
    for (unsigned scalar : {4u, 6u})
      for (bool propto : {false, true})
        check_blas(4097, 16, mask, scalar, propto);
  for (int invalid : {0, 2, 3, 4})
    check_blas(4097, 16, 28u, 6u, false, invalid);
  check_blas(4097, 16, 28u, 4u, false, 2);
  auto check_blas_scale = [](const char* label, double y_val, double x0_val,
                             double sigma_val, uint64_t max_ulp) {
    const int n = 4097, cols = 16;
    std::vector<double> y(n, y_val), x(n * cols, 0.0), beta(cols, 0.0),
        adj(cols, 0.0), scratch(1 + cols + 1, 0.0), expected(1 + cols + 1, 0.0);
    std::fill_n(x.data(), n, x0_val);
    double alpha = 0.0, sigma = sigma_val, value = 0.0;
    int idata[] = {n, cols, 0};
    KernelCtx ctx;
    ctx.n_in = 5;
    ctx.idata = idata;
    ctx.n_idata = 3;
    ctx.variant = 8u;
    ctx.out = {&value, 1};
    ctx.out_adj = 1.0;
    ctx.scratch = scratch.data();
    ctx.in[0] = {y.data(), n};
    ctx.in[1] = {x.data(), n * cols};
    ctx.in[2] = {&alpha, 1};
    ctx.in[3] = {beta.data(), cols};
    ctx.in[4] = {&sigma, 1};
    ctx.in_adj[3] = {adj.data(), cols};
    find_kernel(OP_NORMAL_ID_GLM_LPDF)->forward(ctx);
    KernelCtx ref = ctx;
    ref.scratch = expected.data();
    const double want = reference_normal_glm(ref);
    expect_ulp(std::string(label) + " value", value, want, 64);
    expect_ulp(std::string(label) + " d_beta0", scratch[1], expected[1],
               max_ulp);
  };
  check_blas_scale("normal glm blas overflow", 1e110, 1e300, 1e100, 512);
  check_blas_scale("normal glm blas underflow0", 1e-140, 1e-200, 1e-10, 512);
  check_blas_scale("normal glm blas underflow_sub", 1e-130, 1e-200, 1e-10, 512);
  return finish("test_normal_glm");
}
