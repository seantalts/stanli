// OP_MATVEC: out = X * beta with X data (column-major).
// lp = normal_lpdf(y | X*beta, 1.0); gradient vs the var path, <= 10 ULP.
#include "density_ops.hpp"
#include "expect.hpp"

#include "oplist.hpp"
#include <stanli/optable.hpp>

#include <stan/math.hpp>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static void run_case(const std::string& name, int R, int C,
                     const std::vector<double>& X, const std::vector<double>& y,
                     const std::vector<double>& beta, int64_t budget) {
  using namespace stanli;
  using stan::math::var;

  OpList g;
  const int b = g.add_slot(C, true);
  const int Xs = g.add_slot(R * C, false);
  const int ys = g.add_slot(R, false);
  const int one = g.add_slot(1, false);
  const int eta = g.add_slot(R, false);
  const int lp = g.add_slot(1, false);
  g.add_op(OP_MATVEC, {Xs, b}, eta, {R, C});
  stanli::testutil::add_density(g, OP_NORMAL_LPDF, {ys, eta, one}, lp);
  g.result_slot = lp;

  OpListRunner ex(std::move(g));
  for (int i = 0; i < R * C; ++i) ex.value_ptr(Xs)[i] = X[i];
  for (int i = 0; i < R; ++i) ex.value_ptr(ys)[i] = y[i];
  ex.value_ptr(one)[0] = 1.0;
  for (int i = 0; i < C; ++i) ex.param_ptr(b)[i] = beta[i];

  std::vector<double> grad(C, 0.0);
  const double v = ex.gradient(grad.data());

  Eigen::Map<const Eigen::MatrixXd> Xm(X.data(), R, C);
  Eigen::Matrix<var, -1, 1> vb(C);
  for (int i = 0; i < C; ++i) vb(i) = beta[i];
  Eigen::Matrix<var, -1, 1> veta = stan::math::multiply(Xm, vb);
  Eigen::Map<const Eigen::VectorXd> ym(y.data(), R);
  var vlp = stan::math::normal_lpdf<false>(ym, veta, 1.0);
  vlp.grad();

  expect_ulp(name + " value", v, vlp.val(), budget);
  for (int i = 0; i < C; ++i)
    expect_ulp(name + " dbeta" + std::to_string(i), grad[i], vb(i).adj(),
               budget);
  stan::math::recover_memory();
}

// Nonuniform seeds whose products cancel, through both native product
// opcodes. A gradient entry sums rows * outputs products; its grouping may
// differ from Stan Math's, so it is held to the accuracy contract: within
// k * U * S of Stan Math's, with k = 20, U the unit roundoff and S the sum of
// the absolute products (tools/hp/contract.py).
static void cancellation_case(int rows, int cols, int outputs) {
  using namespace stanli;
  using stan::math::var;
  Eigen::MatrixXd x(rows, cols), seeds(rows, outputs);
  Eigen::Matrix<var, -1, -1> b(cols, outputs);
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i)
      x(i, j) = (i < rows / 2 ? 0.5 : -0.5) * (1.0 + 0.01 * j);
  for (int j = 0; j < outputs; ++j) {
    for (int i = 0; i < rows; ++i)
      seeds(i, j) = 0.7 + 0.013 * ((i * 7 + j * 3) % 11);
    for (int i = 0; i < cols; ++i) b(i, j) = 0.1 + 0.03 * i;
  }
  Eigen::Matrix<var, -1, -1> y;
  if (outputs == 1) {
    const Eigen::Matrix<var, -1, 1> vector_b = b.col(0);
    y = stan::math::multiply(x, vector_b);
  } else {
    y = stan::math::multiply(x, b);
  }
  for (int j = 0; j < outputs; ++j)
    for (int i = 0; i < rows; ++i) y(i, j).adj() = seeds(i, j);
  stan::math::grad();
  const Eigen::MatrixXd values = b.val();
  Eigen::MatrixXd out(rows, outputs),
      grad = Eigen::MatrixXd::Zero(cols, outputs);
  int shape[] = {rows, cols, outputs};
  KernelCtx c{};
  c.n_in = 2;
  c.in[0] = {const_cast<double*>(x.data()), x.size()};
  c.in[1] = {const_cast<double*>(values.data()), values.size()};
  c.out = {out.data(), out.size()};
  c.in_adj[1] = {grad.data(), grad.size()};
  c.out_adj_vec = {seeds.data(), seeds.size()};
  c.idata = shape;
  c.n_idata = outputs == 1 ? 2 : 3;
  const Kernel* k = find_kernel(outputs == 1 ? OP_MATVEC : OP_GEMM);
  k->forward(c);
  k->backward(c);
  for (int j = 0; j < outputs; ++j)
    for (int i = 0; i < cols; ++i) {
      const double scale =
          (x.col(i).cwiseAbs().transpose() * seeds.col(j).cwiseAbs()).value();
      const double bound = 20.0 * 0x1p-53 * scale;
      const double error = std::abs(grad(i, j) - b(i, j).adj());
      if (!(error <= bound)) {
        ++failures;
        std::printf(
            "FAIL cancelling matrix gradient %dx%dx%d [%d,%d]: error "
            "%.3g over bound %.3g\n",
            rows, cols, outputs, i, j, error, bound);
      }
    }
  stan::math::recover_memory();
}

int main() {
  for (int rows : {1, 7, 40, 129, 572})
    for (int cols : {1, 3})
      for (int outputs : {1, 3}) cancellation_case(rows, cols, outputs);
  {
    const int R = 5, C = 3;
    // Column-major X (Stan/Eigen convention).
    const std::vector<double> X = {0.5, 2.0,  -0.4, 0.2, 1.3,  -1.2, -0.7, 0.9,
                                   0.8, -0.1, 0.3,  1.1, -1.5, -0.6, 0.7};
    const std::vector<double> y = {0.4, -1.0, 2.1, 0.3, -0.8};
    const std::vector<double> beta = {0.25, -0.5, 1.0};
    run_case("small", R, C, X, y, beta, 10);
  }
  {
    const int R = 67, C = 64;
    std::vector<double> X(R * C), y(R), beta(C);
    for (int c = 0; c < C; ++c) {
      const double scale = (c % 2 == 0) ? 1e6 : 1e-6;
      for (int r = 0; r < R; ++r) {
        const double sign = ((r + c) % 2 == 0) ? 1.0 : -1.0;
        X[c * R + r] = sign * scale * (0.3 + 0.01 * ((r * 31 + c * 17) % 13));
      }
    }
    for (int c = 0; c < C; ++c) beta[c] = 0.05 + 0.001 * c;
    for (int r = 0; r < R; ++r) y[r] = 0.2 - 0.001 * r;
    run_case("reassoc", R, C, X, y, beta, 10);
  }

  return finish("test_matvec");
}
