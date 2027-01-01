// The sparse paths of OP_MATVEC (X * beta) and OP_GEMM (X * B) for a data
// X with few nonzeros (sparse_data_product.hpp, stanlir_sparse_mv.cpp).
//
// 1. Kernels: each sparse forward and pullback against the dense kernel and
//    an exact reference, for general and 0/1 matrices (one-hot, multi-hot,
//    all-zero rows and columns, -0.0 in beta).
// 2. IEEE-754: a NaN or an infinity in beta, B or the output adjoint makes
//    0 * x a NaN in the dense product; the sparse kernels must give the dense
//    kernel's bits there. A non-finite X is never compressed. Finite terms
//    near DBL_MAX that overflow in one order and not the other, in either
//    direction, and a zero sum that meets a -0.0 adjoint, also give the
//    dense kernel's bits; operands above the bounds that rule out overflow
//    go to the dense kernel. Empty shapes.
// 3. The compression limits.
// 4. The pass on a StanLIR program, on the interpreter and on native code,
//    with the High and Core verifiers; data bound with set_data instead of
//    the module's; and a Stan model compiled end to end, with the IR
//    verifier on at every stage of its pipeline.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/sparse_data_product.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_verify.hpp>
#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_runner.hpp>
#endif

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace stanli;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Measured largest distance of a sparse result from the exact value, in
// spacings of the double at the sum of the terms' magnitudes. The dense
// kernel's own distance is reported beside it.
constexpr int64_t kUlpBudget = 2;
// Measured largest distance of a sparse result from the dense kernel's, in
// the same spacings. The two paths add in different orders.
constexpr int64_t kDenseUlpBudget = 2;

SparseProductLimits any_size() {
  SparseProductLimits l;
  l.min_elems = 0;
  l.max_density = l.max_indicator_density = 1.0;
  return l;
}

// A fixed, non-dyadic value for position i.
double val(int64_t i, double phase) {
  return std::sin(phase + 0.731 * (double)i) * 1.7 + 0.013 * (double)(i % 7);
}

struct Matrix {
  std::string name;
  int64_t rows, cols;
  std::vector<double> x;  // column-major
  bool indicator;
};

// Sparse general values, about one entry in `every`; row 3 and column 2 are
// all zeros.
Matrix general(int64_t rows, int64_t cols, int every = 5) {
  Matrix m{"general", rows, cols, std::vector<double>((size_t)(rows * cols)),
           false};
  for (int64_t j = 0; j < cols; ++j)
    for (int64_t r = 0; r < rows; ++r)
      if ((r * 7 + j * 3) % every == 0 && r != 3 && j != 2)
        m.x[(size_t)(j * rows + r)] = val(j * rows + r, 0.4) * 3.0;
  return m;
}

// Each row one-hot in columns [0, cols - 1); the last column is all zeros.
Matrix one_hot(int64_t rows, int64_t cols) {
  Matrix m{"one-hot", rows, cols, std::vector<double>((size_t)(rows * cols)),
           true};
  for (int64_t r = 0; r < rows; ++r)
    m.x[(size_t)(((r * 5) % (cols - 1)) * rows + r)] = 1.0;
  return m;
}

// Rows with zero to three ones (two dummy-coded factors and an interaction);
// every fourth row is all zeros.
Matrix multi_hot(int64_t rows, int64_t cols) {
  Matrix m{"multi-hot", rows, cols, std::vector<double>((size_t)(rows * cols)),
           true};
  for (int64_t r = 0; r < rows; ++r) {
    if (r % 4 == 3) continue;
    m.x[(size_t)((r % 3) * rows + r)] = 1.0;
    m.x[(size_t)((3 + r % 5) * rows + r)] = 1.0;
    if (r % 2 == 0) m.x[(size_t)((8 + r % (cols - 9)) * rows + r)] = 1.0;
  }
  return m;
}

// One product call: X (rows x cols) times cb columns; cb == 0 is OP_MATVEC.
struct Call {
  std::vector<double> x, b, out, adj, dout;
  std::vector<int> idata;
  KernelCtx ctx;
  const Kernel* k = nullptr;
  Call(const Matrix& m, int64_t cb, const std::vector<double>& b_in,
       const std::vector<double>& dout_in)
      : x(m.x), b(b_in), dout(dout_in) {
    const int64_t nb = cb > 0 ? cb : 1;
    out.assign((size_t)(m.rows * nb), 7.0);
    adj.resize((size_t)(m.cols * nb));
    for (size_t i = 0; i < adj.size(); ++i) adj[i] = val((int64_t)i, 2.0);
    idata = {(int)m.rows, (int)m.cols, (int)nb};
    ctx.n_in = 2;
    ctx.idata = idata.data();
    ctx.n_idata = cb > 0 ? 3 : 2;
    ctx.in[0] = {x.data(), (int64_t)x.size()};
    ctx.in[1] = {b.data(), (int64_t)b.size()};
    ctx.out = {out.data(), (int64_t)out.size()};
    ctx.in_adj[0] = {nullptr, (int64_t)x.size()};
    ctx.in_adj[1] = {adj.data(), (int64_t)adj.size()};
    ctx.out_adj_vec = {dout.data(), (int64_t)dout.size()};
    k = find_kernel(cb > 0 ? OP_GEMM : OP_MATVEC);
  }
  void run(const SparseDataMatrix* s) {
    ctx.udata = s;
    k->forward(ctx);
    k->backward(ctx);
  }
};

std::vector<double> filled(int64_t n, double phase) {
  std::vector<double> v((size_t)n);
  for (int64_t i = 0; i < n; ++i) v[(size_t)i] = val(i, phase);
  return v;
}

// out = X * B and adj0 + X' * dout, exactly rounded, and the magnitude
// scales that the ULP budget is taken at.
struct Exact {
  std::vector<double> out, out_scale, adj, adj_scale;
};
Exact exact(const Matrix& m, int64_t nb, const std::vector<double>& b,
            const std::vector<double>& dout, const std::vector<double>& adj0) {
  Exact e;
  for (int64_t c = 0; c < nb; ++c)
    for (int64_t r = 0; r < m.rows; ++r) {
      ExactSum s;
      double scale = 0.0;
      for (int64_t j = 0; j < m.cols; ++j) {
        const double xv = m.x[(size_t)(j * m.rows + r)];
        s.add_product(xv, b[(size_t)(c * m.cols + j)]);
        scale += std::fabs(xv * b[(size_t)(c * m.cols + j)]);
      }
      e.out.push_back(s.value());
      e.out_scale.push_back(scale);
    }
  for (int64_t c = 0; c < nb; ++c)
    for (int64_t j = 0; j < m.cols; ++j) {
      ExactSum s;
      const double a0 = adj0[(size_t)(c * m.cols + j)];
      s.add(a0);
      double scale = std::fabs(a0);
      for (int64_t r = 0; r < m.rows; ++r) {
        const double xv = m.x[(size_t)(j * m.rows + r)];
        s.add_product(xv, dout[(size_t)(c * m.rows + r)]);
        scale += std::fabs(xv * dout[(size_t)(c * m.rows + r)]);
      }
      e.adj.push_back(s.value());
      e.adj_scale.push_back(scale);
    }
  return e;
}

// 1. Forward and pullback of the sparse path against the dense kernel and
// the exact values.
void check_finite(const Matrix& m, int64_t cb) {
  const int64_t nb = cb > 0 ? cb : 1;
  const std::string what =
      m.name + (cb > 0 ? " gemm x" + std::to_string(cb) : " matvec");
  const auto s =
      compress_sparse_data_matrix(m.x.data(), m.rows, m.cols, any_size());
  expect_true(what + " compresses", s != nullptr);
  if (!s) return;
  expect_true(what + " indicator flag", s->indicator == m.indicator);
  std::vector<double> b = filled(m.cols * nb, 0.3);
  // -0.0 in beta: a one-hot row whose only entry meets it is +0.0 in the
  // dense product, as in the sparse one.
  b[0] = -0.0;
  const std::vector<double> dout = filled(m.rows * nb, 1.1);
  Call dense(m, cb, b, dout), sparse(m, cb, b, dout);
  const std::vector<double> adj0 = dense.adj;
  dense.run(nullptr);
  sparse.run(s.get());
  const Exact e = exact(m, nb, b, dout, adj0);
  double worst_sparse = 0, worst_dense = 0, worst_vs_dense = 0;
  const auto dist = [](double got, double want, double scale) {
    if (got == want) return 0.0;
    const double sp = std::nextafter(scale, kInf) - scale;
    return std::fabs(got - want) / sp;
  };
  for (size_t i = 0; i < e.out.size(); ++i) {
    expect_ulp_of(what + " out[" + std::to_string(i) + "]", sparse.out[i],
                  e.out[i], e.out_scale[i], kUlpBudget);
    worst_sparse =
        std::max(worst_sparse, dist(sparse.out[i], e.out[i], e.out_scale[i]));
    worst_dense =
        std::max(worst_dense, dist(dense.out[i], e.out[i], e.out_scale[i]));
    expect_ulp_of(what + " out vs dense[" + std::to_string(i) + "]",
                  sparse.out[i], dense.out[i], e.out_scale[i], kDenseUlpBudget);
    worst_vs_dense = std::max(
        worst_vs_dense, dist(sparse.out[i], dense.out[i], e.out_scale[i]));
    // A one-hot row has one term, which both paths add to +0.0.
    if (m.name == "one-hot")
      expect_eq(what + " one-hot out[" + std::to_string(i) + "]", sparse.out[i],
                dense.out[i]);
    // An output whose terms are all zero is +0.0, as the dense one is.
    if (e.out_scale[i] == 0.0)
      expect_eq(what + " empty out[" + std::to_string(i) + "]", sparse.out[i],
                dense.out[i]);
  }
  for (size_t i = 0; i < e.adj.size(); ++i) {
    expect_ulp_of(what + " adj[" + std::to_string(i) + "]", sparse.adj[i],
                  e.adj[i], e.adj_scale[i], kUlpBudget);
    worst_sparse =
        std::max(worst_sparse, dist(sparse.adj[i], e.adj[i], e.adj_scale[i]));
    worst_dense =
        std::max(worst_dense, dist(dense.adj[i], e.adj[i], e.adj_scale[i]));
    expect_ulp_of(what + " adj vs dense[" + std::to_string(i) + "]",
                  sparse.adj[i], dense.adj[i], e.adj_scale[i], kDenseUlpBudget);
    worst_vs_dense = std::max(
        worst_vs_dense, dist(sparse.adj[i], dense.adj[i], e.adj_scale[i]));
  }
  // A column of X with no nonzeros leaves its adjoint as it was.
  for (int64_t j = 0; j < m.cols; ++j)
    if (s->col_start[(size_t)j] == s->col_start[(size_t)j + 1])
      for (int64_t c = 0; c < nb; ++c)
        expect_eq(what + " empty column adj",
                  sparse.adj[(size_t)(c * m.cols + j)],
                  adj0[(size_t)(c * m.cols + j)]);
  print_ulp_measure("test_sparse_indicator_mv", what + " sparse", worst_sparse,
                    (double)kUlpBudget);
  print_ulp_measure("test_sparse_indicator_mv", what + " dense", worst_dense,
                    (double)kUlpBudget);
  print_ulp_measure("test_sparse_indicator_mv", what + " sparse vs dense",
                    worst_vs_dense, (double)kDenseUlpBudget);
}

// 2. A non-finite value at `at` of beta / B (forward) or of the output
// adjoint (pullback): the sparse kernels give the dense kernel's bits.
void check_nonfinite(const Matrix& m, int64_t cb, bool in_beta, int64_t at,
                     double bad) {
  const int64_t nb = cb > 0 ? cb : 1;
  const std::string what = m.name + (cb > 0 ? " gemm" : " matvec") +
                           (in_beta ? " beta[" : " dout[") +
                           std::to_string(at) + "]=" + std::to_string(bad);
  const auto s =
      compress_sparse_data_matrix(m.x.data(), m.rows, m.cols, any_size());
  std::vector<double> b = filled(m.cols * nb, 0.3);
  std::vector<double> dout = filled(m.rows * nb, 1.1);
  (in_beta ? b : dout)[(size_t)at] = bad;
  Call dense(m, cb, b, dout), sparse(m, cb, b, dout);
  dense.run(nullptr);
  sparse.run(s.get());
  // The direction with the non-finite input falls back to the dense kernel
  // and has its bits. The other one stays sparse: it has only finite inputs.
  const std::vector<double>& got = in_beta ? sparse.out : sparse.adj;
  const std::vector<double>& want = in_beta ? dense.out : dense.adj;
  bool any_nan = false;
  for (size_t i = 0; i < want.size(); ++i) {
    expect_eq_or_both_nan(what + " [" + std::to_string(i) + "]", got[i],
                          want[i]);
    any_nan = any_nan || std::isnan(want[i]);
  }
  expect_true(what + " gives a NaN that skipping zeros would drop", any_nan);
  const std::vector<double>& other = in_beta ? sparse.adj : sparse.out;
  const std::vector<double>& other_dense = in_beta ? dense.adj : dense.out;
  for (size_t i = 0; i < other.size(); ++i)
    expect_true(what + " other direction finite [" + std::to_string(i) + "]",
                std::isfinite(other[i]) == std::isfinite(other_dense[i]));
}

// A result that shares storage with the input it is computed from: the
// sparse kernels leave the call to the dense kernel, which reads its input
// before it writes. X is square, so v = X * v fits in v.
void check_aliased(const Matrix& m, int64_t cb) {
  const std::string what = m.name + (cb > 0 ? " gemm" : " matvec") + " aliased";
  const int64_t nb = cb > 0 ? cb : 1;
  const auto s =
      compress_sparse_data_matrix(m.x.data(), m.rows, m.cols, any_size());
  Call dense(m, cb, filled(m.cols * nb, 0.3), filled(m.rows * nb, 1.1));
  Call sparse(m, cb, filled(m.cols * nb, 0.3), filled(m.rows * nb, 1.1));
  for (Call* c : {&dense, &sparse}) {
    c->ctx.out.data = c->b.data();
    c->adj = c->dout;
    c->ctx.in_adj[1].data = c->adj.data();
    c->ctx.out_adj_vec.data = c->adj.data();
  }
  dense.run(nullptr);
  sparse.run(s.get());
  for (size_t i = 0; i < dense.b.size(); ++i)
    expect_eq_or_both_nan(what + " out[" + std::to_string(i) + "]", sparse.b[i],
                          dense.b[i]);
  for (size_t i = 0; i < dense.adj.size(); ++i)
    expect_eq_or_both_nan(what + " adj[" + std::to_string(i) + "]",
                          sparse.adj[i], dense.adj[i]);
}

// Runs `m` (cb == 0: OP_MATVEC) with the given beta / B, output adjoint and
// starting adjoint on the dense and the sparse kernel, and requires the
// same bits from both.
void check_same_as_dense(const std::string& what, const Matrix& m, int64_t cb,
                         const std::vector<double>& b,
                         const std::vector<double>& dout,
                         const std::vector<double>& adj0) {
  const auto s =
      compress_sparse_data_matrix(m.x.data(), m.rows, m.cols, any_size());
  expect_true(what + " compresses", s != nullptr);
  if (!s) return;
  Call dense(m, cb, b, dout), sparse(m, cb, b, dout);
  dense.adj = adj0;
  sparse.adj = adj0;
  dense.run(nullptr);
  sparse.run(s.get());
  for (size_t i = 0; i < dense.out.size(); ++i)
    expect_eq_or_both_nan(what + " out[" + std::to_string(i) + "]",
                          sparse.out[i], dense.out[i]);
  for (size_t i = 0; i < dense.adj.size(); ++i)
    expect_eq_or_both_nan(what + " adj[" + std::to_string(i) + "]",
                          sparse.adj[i], dense.adj[i]);
}

// Finite terms near DBL_MAX. Adding them in one order overflows where the
// other order gives a finite value, in either direction between the sparse
// and the dense kernel. The sparse kernels leave such operands to the dense
// kernel and so give its bits.
void test_overflow() {
  const double M = DBL_MAX;
  {
    // Row 0 of an 8 x 128 0/1 X has ones in columns 0, 16, 17 and 32, with
    // coefficients M, M, -M, -M: M + M is +inf in ascending order.
    Matrix x{"overflow fwd", 8, 128, std::vector<double>(8 * 128), true};
    for (int64_t j : {0, 16, 17, 32}) x.x[(size_t)(j * 8)] = 1.0;
    std::vector<double> b(128, 0.0);
    b[0] = M;
    b[16] = M;
    b[17] = -M;
    b[32] = -M;
    check_same_as_dense("DBL_MAX forward", x, 0, b, filled(8, 1.1),
                        filled(128, 2.0));
    // Coefficients -M, M, M, -M at the same columns: the dense order
    // overflows to +inf, where the ascending order gives 0.
    b[0] = -M;
    b[16] = M;
    b[17] = M;
    b[32] = -M;
    check_same_as_dense("DBL_MAX forward, dense overflows", x, 0, b,
                        filled(8, 1.1), filled(128, 2.0));
  }
  {
    // A 128 x 1 0/1 X with ones every 16 rows, under output adjoints
    // M, -M, 0, 0, M, -M, 0, 1: the four partial sums of the pullback are
    // +inf, -inf, 0 and 1, which add to NaN.
    Matrix x{"overflow bwd", 128, 1, std::vector<double>(128), true};
    std::vector<double> dout(128, 0.0);
    const double d[8] = {M, -M, 0, 0, M, -M, 0, 1};
    for (int k = 0; k < 8; ++k) {
      x.x[(size_t)(16 * k)] = 1.0;
      dout[(size_t)(16 * k)] = d[k];
    }
    check_same_as_dense("DBL_MAX pullback", x, 0, {0.5}, dout, {0.0});
    check_same_as_dense("DBL_MAX pullback, adjoint 3", x, 0, {0.5}, dout,
                        {3.0});
  }
  {
    // A 1024 x 1 0/1 X with ones every 16 rows, under output adjoints
    // M/4, 0, 0, 2^970, 0, 0, -M/4, 0 and a starting adjoint of M: the dense
    // kernel gives M, and adding the four partial sums to M gives +inf.
    Matrix x{"overflow bwd adjoint", 1024, 1, std::vector<double>(1024), true};
    std::vector<double> dout(1024, 0.0);
    const double d[8] = {M / 4, 0, 0, std::ldexp(1.0, 970), 0, 0, -M / 4, 0};
    for (int k = 0; k < 8; ++k) {
      x.x[(size_t)(16 * k)] = 1.0;
      dout[(size_t)(16 * k)] = d[k];
    }
    check_same_as_dense("DBL_MAX pullback into adjoint M", x, 0, {0.5}, dout,
                        {M});
    // Small output adjoints added to a starting adjoint of M, and of -M.
    check_same_as_dense("small pullback into adjoint M", x, 0, {0.5},
                        filled(1024, 1.1), {M});
    check_same_as_dense("small pullback into adjoint -M", x, 0, {0.5},
                        filled(1024, 1.1), {-M});
  }
}

// The bounds that keep every order of adding finite: the sparse kernels run
// up to kSparseMaxOperand and leave larger operands to the dense kernel,
// and X compresses up to kSparseMaxEntry.
void test_operand_bounds() {
  const double above_operand = std::nextafter(kSparseMaxOperand, kInf);
  const Matrix m = one_hot(40, 12);
  const auto s =
      compress_sparse_data_matrix(m.x.data(), m.rows, m.cols, any_size());
  expect_true("bounds: compresses", s != nullptr);
  if (!s) return;
  for (const double big :
       {kSparseMaxOperand, -kSparseMaxOperand, above_operand, -above_operand}) {
    const bool ok = std::fabs(big) <= kSparseMaxOperand;
    char at_buf[32];
    std::snprintf(at_buf, sizeof at_buf, "%.17g", big);
    const std::string at = at_buf;
    {
      Call c(m, 0, filled(m.cols, 0.3), filled(m.rows, 1.1));
      c.b[5] = big;
      c.ctx.udata = s.get();
      expect_true("beta " + at + (ok ? " stays sparse" : " goes dense"),
                  sparse_matvec_forward(c.ctx) == ok);
    }
    {
      Call c(m, 0, filled(m.cols, 0.3), filled(m.rows, 1.1));
      c.dout[7] = big;
      c.ctx.udata = s.get();
      expect_true(
          "output adjoint " + at + (ok ? " stays sparse" : " goes dense"),
          sparse_matvec_backward(c.ctx) == ok);
    }
    {
      Call c(m, 0, filled(m.cols, 0.3), filled(m.rows, 1.1));
      c.adj[3] = big;
      const std::vector<double> before = c.adj;
      c.ctx.udata = s.get();
      expect_true("adjoint " + at + (ok ? " stays sparse" : " goes dense"),
                  sparse_matvec_backward(c.ctx) == ok);
      // A pullback that goes dense has written nothing.
      if (!ok)
        for (size_t i = 0; i < before.size(); ++i)
          expect_true("adjoint " + at + " unchanged",
                      same_bits(c.adj[i], before[i]));
    }
  }
  for (const double e : {kSparseMaxEntry, -kSparseMaxEntry}) {
    Matrix x = m;
    x.x[17] = e;
    expect_true(std::string("an X entry of ") + (e > 0 ? "+" : "-") +
                    "kSparseMaxEntry compresses",
                compress_sparse_data_matrix(x.x.data(), x.rows, x.cols,
                                            any_size()) != nullptr);
    x.x[17] = std::nextafter(e, e > 0 ? kInf : -kInf);
    expect_true(
        "an X entry above the bound stays dense",
        !compress_sparse_data_matrix(x.x.data(), x.rows, x.cols, any_size()));
  }
}

// A column of X whose entries are all zeros of one sign, against output
// adjoints of one sign and a starting adjoint of +0.0 or -0.0. Only a -0.0
// adjoint can tell the sign of the zero sum, which depends on how the dense
// kernel starts its sum; the sparse kernels leave that case to it. The case
// of X all -0.0, output adjoints +1 and adjoint -0.0 is among these.
void test_signed_zero() {
  for (const double zero : {0.0, -0.0})
    for (const double d : {1.0, -1.0})
      for (const double a0 : {0.0, -0.0})
        for (const int64_t cb : {0, 2}) {
          const int64_t nb = cb > 0 ? cb : 1;
          Matrix x{"zeros", 1024, 1, std::vector<double>(1024, zero), true};
          const std::string what = std::string("signed zero: X ") +
                                   (std::signbit(zero) ? "-0" : "+0") +
                                   ", dout " + (d > 0 ? "+1" : "-1") +
                                   ", adj " + (std::signbit(a0) ? "-0" : "+0") +
                                   (cb > 0 ? " gemm" : " matvec");
          check_same_as_dense(what, x, cb, filled(nb, 0.3),
                              std::vector<double>((size_t)(1024 * nb), d),
                              std::vector<double>((size_t)nb, a0));
        }
}

// Shapes with nothing to add: X with no rows or no columns is never
// compressed; an X of zeros compresses with no entries and gives the dense
// kernel's results; B with no columns writes nothing. Every pointer is
// non-null, so the checks of shape are what decide, not the checks for a
// missing buffer.
void test_empty_shapes() {
  double dummy[1] = {0.0};
  expect_true("X with no rows stays dense",
              !compress_sparse_data_matrix(dummy, 0, 40, any_size()));
  expect_true("X with no columns stays dense",
              !compress_sparse_data_matrix(dummy, 40, 0, any_size()));
  Matrix zeros{"all-zero", 64, 32, std::vector<double>(64 * 32, 0.0), true};
  const auto s = compress_sparse_data_matrix(zeros.x.data(), 64, 32, {});
  expect_true("an X of zeros compresses with no entries",
              s && s->nnz() == 0 && s->indicator);
  check_finite(zeros, 0);
  check_finite(zeros, 3);
  check_same_as_dense("all-zero matvec", zeros, 0, filled(32, 0.3),
                      filled(64, 1.1), filled(32, 2.0));
  // B with no columns: OP_GEMM with idata {64, 32, 0}. Each empty buffer
  // is a distinct non-null address, so the pullback reaches its loops.
  std::vector<int> idata = {64, 32, 0};
  double b[1] = {0.0}, out[1] = {0.0}, adj[1] = {0.0}, dout[1] = {0.0};
  KernelCtx ctx;
  ctx.n_in = 2;
  ctx.idata = idata.data();
  ctx.n_idata = 3;
  ctx.in[0] = {zeros.x.data(), (int64_t)zeros.x.size()};
  ctx.in[1] = {b, 0};
  ctx.out = {out, 0};
  ctx.in_adj[0] = {nullptr, (int64_t)zeros.x.size()};
  ctx.in_adj[1] = {adj, 0};
  ctx.out_adj_vec = {dout, 0};
  ctx.udata = s.get();
  expect_true("B with no columns: sparse forward", sparse_gemm_forward(ctx));
  expect_true("B with no columns: sparse pullback", sparse_gemm_backward(ctx));
  const Matrix g = general(40, 12);
  const auto sg = compress_sparse_data_matrix(g.x.data(), 40, 12, any_size());
  idata = {40, 12, 0};
  ctx.in[0] = {const_cast<double*>(g.x.data()), (int64_t)g.x.size()};
  ctx.udata = sg.get();
  expect_true("B with no columns, general X: sparse forward",
              sparse_gemm_forward(ctx));
  expect_true("B with no columns, general X: sparse pullback",
              sparse_gemm_backward(ctx));
}

void test_kernels() {
  test_overflow();
  test_operand_bounds();
  test_signed_zero();
  test_empty_shapes();
  check_aliased(one_hot(40, 40), 3);
  check_aliased(general(40, 40), 5);
  check_aliased(one_hot(40, 40), 0);
  for (const Matrix& m :
       {general(40, 12), one_hot(40, 12), multi_hot(40, 14)}) {
    check_finite(m, 0);
    check_finite(m, 1);
    check_finite(m, 3);
    check_finite(m, 13);
    // Column 2 of `general` and the last column of `one_hot` are all zeros:
    // a NaN or an infinity there reaches the dense output only as 0 * x.
    const int64_t zero_col = m.name == "general" ? 2 : m.cols - 1;
    for (double bad : {kNaN, kInf, -kInf}) {
      if (m.name != "multi-hot") {
        check_nonfinite(m, 0, true, zero_col, bad);
        check_nonfinite(m, 3, true, m.cols + zero_col, bad);
      }
      check_nonfinite(m, 0, true, 0, bad);
      // Row 3 of `general` and every fourth row of `multi_hot` are zeros.
      check_nonfinite(m, 0, false, 3, bad);
      check_nonfinite(m, 3, false, m.rows + 3, bad);
    }
  }
}

// 3. Which matrices compress.
void test_limits() {
  const Matrix g = general(40, 30);  // density about 0.17
  const SparseProductLimits vector_limits = sparse_product_limits(40, 30, 1);
  expect_true("a tiny X stays dense",
              !compress_sparse_data_matrix(g.x.data(), 8, 8, vector_limits));
  expect_true("X too dense for a vector product stays dense",
              !compress_sparse_data_matrix(g.x.data(), 40, 30, vector_limits));
  expect_true(
      "the same X times 8 columns compresses",
      compress_sparse_data_matrix(g.x.data(), 40, 30,
                                  sparse_product_limits(40, 30, 8)) != nullptr);
  const Matrix h = one_hot(200, 12);  // density 1/12
  expect_true("a one-hot X compresses as 0/1", [&] {
    auto s = compress_sparse_data_matrix(h.x.data(), 200, 12,
                                         sparse_product_limits(200, 12, 1));
    return s && s->indicator && s->value.empty() && s->nnz() == 200;
  }());
  Matrix two = h;
  two.x[5] = 2.0;
  expect_true("a 2.0 makes X general", [&] {
    auto s = compress_sparse_data_matrix(two.x.data(), 200, 12, any_size());
    return s && !s->indicator && (int64_t)s->value.size() == s->nnz();
  }());
  for (double bad : {kNaN, kInf, -kInf}) {
    Matrix x = h;
    x.x[17] = bad;
    expect_true("a non-finite X stays dense",
                !compress_sparse_data_matrix(x.x.data(), 200, 12, any_size()));
  }
  // A BLAS-sized vector product needs a very sparse X.
  const SparseProductLimits big = sparse_product_limits(1000, 100, 1);
  expect_true(
      "BLAS-sized limits are tighter",
      big.max_density < vector_limits.max_density &&
          big.max_indicator_density < vector_limits.max_indicator_density);
}

// 4. The pass on a program: lp = sum(w .* eta) - 0.5 * sum(eta .* eta) with
// eta = X * beta (or X * B), X and w data.
struct Program {
  ir::Module m;
  uint32_t lp = ir::kNone;
  ir::AdResult ad;
  int rewritten = 0;
};

// With `trips`, eta is instead v = X * v repeated `trips` times from
// v = beta (X square), so the product's result and its input are carried
// through a loop.
std::unique_ptr<Program> program(const Matrix& x, int64_t cb, bool sparse,
                                 int trips = 0) {
  using namespace ir;
  auto P = std::make_unique<Program>();
  const int64_t nb = cb > 0 ? cb : 1;
  Builder b(P->m);
  P->lp = b.begin_function(FunctionRole::LogProb);
  const Type eta_t = cb > 0 ? Type::mat((int32_t)x.rows, (int32_t)cb)
                            : Type::vec((int32_t)x.rows);
  const ValueId beta = b.param(cb > 0 ? Type::mat((int32_t)x.cols, (int32_t)cb)
                                      : Type::vec((int32_t)x.cols));
  const ValueId X = b.data(Type::mat((int32_t)x.rows, (int32_t)x.cols), 0);
  const ValueId w = b.data(eta_t, x.rows * x.cols);
  KernelSite site;
  const bool bound =
      cb > 0
          ? bind_kernel_site(
                OP_GEMM, 0, {x.rows * x.cols, x.cols * cb}, x.rows * cb,
                {(int32_t)x.rows, (int32_t)x.cols, (int32_t)cb}, nullptr, &site)
          : bind_kernel_site(OP_MATVEC, 0, {x.rows * x.cols, x.cols}, x.rows,
                             {(int32_t)x.rows, (int32_t)x.cols}, nullptr,
                             &site);
  expect_true("bind product site", bound);
  const uint32_t product = b.add_site(site);
  const ValueId eta =
      trips == 0 ? b.call_kernel(product, {X, beta}, {eta_t})[0]
                 : b.for_loop(b.constant_i32(0), b.constant_i32(trips), {beta},
                              [&](ValueId, const std::vector<ValueId>& v) {
                                return std::vector<ValueId>{b.call_kernel(
                                    product, {X, v[0]}, {eta_t})[0]};
                              })[0];
  const ValueId lin = b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Mul, w, eta));
  const ValueId sq = b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Mul, eta, eta));
  b.target_add(b.binary(BinaryOp::Sub, lin,
                        b.binary(BinaryOp::Mul, b.constant(0.5), sq)));
  P->m.data_pool = x.x;
  for (int64_t i = 0; i < x.rows * nb; ++i)
    P->m.data_pool.push_back(val(i, 0.9));
  if (sparse) P->rewritten = pass_sparse_data_products(P->m, P->lp);
  VerifyError err;
  expect_true("High verifier after the pass: " + err.message,
              verify_function(P->m, FuncId{P->lp}, IrStage::High, &err));
  P->ad = build_reverse_ad(P->m, P->lp);
  lower_to_core(P->m);
  expect_true("Core verifier after lowering: " + err.message,
              verify_module(P->m, IrStage::Core, &err));
  return P;
}

struct Grad {
  double lp = 0;
  std::vector<double> g;
};

Grad grad(const Program& P, const std::vector<double>& th, bool native,
          const std::string& what) {
  using namespace ir;
  InterpRunner r(P.m, P.ad, P.lp);
  if (native) {
    JitPolicy policy;
    policy.mode = JitMode::Force;
    JitEntries e;
    e.fwd = P.ad.fwd_fn;
    e.bwd = P.ad.bwd_fn;
    auto code = JitRunner::compile(P.m, e, policy, what);
    expect_true(what + " compiles", code && code->compiled());
    r.set_jit(code);
  }
  Grad out;
  out.lp = r.forward(th.data());
  out.g.assign(th.size(), 0.0);
  r.backward(out.g.data());
  return out;
}

void test_program(const Matrix& x, int64_t cb) {
  const std::string what = "program " + x.name + (cb > 0 ? " gemm" : " matvec");
  const int64_t nb = cb > 0 ? cb : 1;
  const auto dense = program(x, cb, false);
  const auto sparse = program(x, cb, true);
  expect_true(what + ": the pass rewrites the call", sparse->rewritten == 1);
  bool attached = false;
  for (const ir::KernelSite& s : sparse->m.sites)
    attached =
        attached ||
        ((s.opcode == OP_MATVEC || s.opcode == OP_GEMM) && s.udata != nullptr &&
         static_cast<const SparseDataMatrix*>(s.udata.get())->from_data);
  expect_true(what + ": the site carries X, read from the data", attached);
  const std::vector<double> th = filled(x.cols * nb, 0.6);
  std::vector<double> bad = th;
  bad[2] = kNaN;
  for (const bool nan : {false, true}) {
    const std::vector<double>* point = nan ? &bad : &th;
    const std::string at = what + (nan ? " NaN beta" : "");
    const Grad d = grad(*dense, *point, false, at + " dense");
    const Grad si = grad(*sparse, *point, false, at + " sparse interp");
    if (nan) {
      expect_eq_or_both_nan(at + " lp", si.lp, d.lp);
      for (size_t k = 0; k < th.size(); ++k)
        expect_eq_or_both_nan(at + " grad", si.g[k], d.g[k]);
    } else {
      // Scales: the magnitudes of the terms of lp and of each gradient
      // element, d lp / d beta[j, c] = sum_r X[r, j] (w[r, c] - eta[r, c]).
      const std::vector<double>& w = sparse->m.data_pool;
      const int64_t woff = x.rows * x.cols;
      std::vector<double> eta_abs((size_t)(x.rows * nb), 0.0);
      for (int64_t c = 0; c < nb; ++c)
        for (int64_t r = 0; r < x.rows; ++r)
          for (int64_t j = 0; j < x.cols; ++j)
            eta_abs[(size_t)(c * x.rows + r)] += std::fabs(
                x.x[(size_t)(j * x.rows + r)] * th[(size_t)(c * x.cols + j)]);
      double lp_scale = 0.0;
      for (int64_t i = 0; i < x.rows * nb; ++i)
        lp_scale += std::fabs(w[(size_t)(woff + i)]) * eta_abs[(size_t)i] +
                    0.5 * eta_abs[(size_t)i] * eta_abs[(size_t)i];
      expect_ulp_of(at + " lp", si.lp, d.lp, lp_scale, 4);
      for (int64_t c = 0; c < nb; ++c)
        for (int64_t j = 0; j < x.cols; ++j) {
          double scale = 0.0;
          for (int64_t r = 0; r < x.rows; ++r)
            scale += std::fabs(x.x[(size_t)(j * x.rows + r)]) *
                     (std::fabs(w[(size_t)(woff + c * x.rows + r)]) +
                      eta_abs[(size_t)(c * x.rows + r)]);
          const size_t k = (size_t)(c * x.cols + j);
          expect_ulp_of(at + " grad[" + std::to_string(k) + "]", si.g[k],
                        d.g[k], scale, 4);
        }
    }
    if (!ir::jit_available()) continue;
    const Grad sn = grad(*sparse, *point, true, at + " sparse native");
    expect_true(at + ": native lp has the interpreter's bits",
                same_bits(sn.lp, si.lp) || both_nan(sn.lp, si.lp));
    bool same = true;
    for (size_t k = 0; k < th.size(); ++k)
      same =
          same && (same_bits(sn.g[k], si.g[k]) || both_nan(sn.g[k], si.g[k]));
    expect_true(at + ": native gradient has the interpreter's bits", same);
  }
}

// v = X * v through a loop: the sparse program against the dense one, and
// native code against the interpreter.
void test_program_loop(const Matrix& x, int64_t cb) {
  const std::string what =
      "loop program " + x.name + (cb > 0 ? " gemm" : " matvec");
  const int64_t nb = cb > 0 ? cb : 1;
  const auto dense = program(x, cb, false, 3);
  const auto sparse = program(x, cb, true, 3);
  expect_true(what + ": the pass rewrites the call", sparse->rewritten == 1);
  const std::vector<double> th = filled(x.cols * nb, 0.6);
  const Grad d = grad(*dense, th, false, what + " dense");
  const Grad si = grad(*sparse, th, false, what + " sparse interp");
  expect_true(what + " lp", std::fabs(si.lp - d.lp) <=
                                1e-12 * std::max(1.0, std::fabs(d.lp)));
  for (size_t k = 0; k < th.size(); ++k)
    expect_true(what + " grad[" + std::to_string(k) + "]",
                std::fabs(si.g[k] - d.g[k]) <=
                    1e-12 * std::max(1.0, std::fabs(d.g[k])));
  if (!ir::jit_available()) return;
  const Grad sn = grad(*sparse, th, true, what + " sparse native");
  expect_true(what + ": native lp has the interpreter's bits",
              same_bits(sn.lp, si.lp));
  bool same = true;
  for (size_t k = 0; k < th.size(); ++k)
    same = same && same_bits(sn.g[k], si.g[k]);
  expect_true(what + ": native gradient has the interpreter's bits", same);
}

// The pass reads X from the module's data. A runner that set_data binds
// to other data, and that data changed in place, must give the dense
// program's bits on that data; binding the module's data again goes back to
// the sparse path.
void test_rebound_data(const Matrix& x, int64_t cb, bool native) {
  const std::string what = std::string("rebound data ") + x.name +
                           (cb > 0 ? " gemm" : " matvec") +
                           (native ? " native" : " interp");
  const int64_t nb = cb > 0 ? cb : 1;
  const auto dense = program(x, cb, false);
  const auto sparse = program(x, cb, true);
  expect_true(what + ": the pass rewrites the call", sparse->rewritten == 1);
  const std::vector<double> th = filled(x.cols * nb, 0.6);
  auto make = [&](const Program& P) {
    auto r = std::make_unique<ir::InterpRunner>(P.m, P.ad, P.lp);
    if (native) {
      ir::JitPolicy policy;
      policy.mode = ir::JitMode::Force;
      ir::JitEntries e;
      e.fwd = P.ad.fwd_fn;
      e.bwd = P.ad.bwd_fn;
      auto code = ir::JitRunner::compile(P.m, e, policy, what);
      expect_true(what + " compiles", code && code->compiled());
      r->set_jit(code);
    }
    return r;
  };
  auto rs = make(*sparse);
  auto rd = make(*dense);
  auto eval = [&](ir::InterpRunner& r) {
    Grad out;
    out.lp = r.forward(th.data());
    out.g.assign(th.size(), 0.0);
    r.backward(out.g.data());
    return out;
  };
  auto same = [&](const std::string& at, const Grad& got, const Grad& want) {
    expect_eq(what + " " + at + " lp", got.lp, want.lp);
    for (size_t k = 0; k < th.size(); ++k)
      expect_eq(what + " " + at + " grad[" + std::to_string(k) + "]", got.g[k],
                want.g[k]);
  };
  const Grad own = eval(*rs);
  // Other data of the same layout: X all zeros, the same w.
  std::vector<double> other = sparse->m.data_pool;
  std::fill(other.begin(), other.begin() + x.rows * x.cols, 0.0);
  rs->set_data(other.data());
  rd->set_data(other.data());
  const Grad zero_x = eval(*rd);
  same("all-zero X", eval(*rs), zero_x);
  expect_true(what + ": all-zero X changes lp", zero_x.lp != own.lp);
  // The same buffer changed in place: X dense and nonzero.
  for (int64_t i = 0; i < x.rows * x.cols; ++i) other[(size_t)i] = val(i, 1.7);
  same("X changed in place", eval(*rs), eval(*rd));
  rs->set_data(sparse->m.data_pool.data());
  same("module data bound again", eval(*rs), own);
}

// A product whose data X holds a NaN keeps its dense site.
void test_pass_declines() {
  Matrix x = one_hot(64, 20);
  x.x[100] = kNaN;
  const auto P = program(x, 0, true);
  expect_true("non-finite data X is not rewritten", P->rewritten == 0);
}

#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
// 5. A Stan model with a one-hot design matrix, through the embedded stanc3
// and compile_model's whole pipeline. main() turns the IR verifier on, so
// the pipeline checks the High IR right after the pass compresses X
// (stage "sparse_data_products" in stanlir_pipeline.cpp) and again on entry
// to reverse AD, and aborts on a violation. The product's site must carry
// X, read from the data; the prepared program must pass the Core verifier
// here; and its lp and gradient must match a direct computation.
void test_compiled_model() {
  const char* code = R"(
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
}
parameters {
  vector[K] beta;
}
model {
  target += -0.5 * dot_self(y - X * beta);
}
)";
  const Matrix x = one_hot(240, 12);
  std::string json = "{\"N\": 240, \"K\": 12, \"X\": [";
  char buf[64];
  for (int64_t r = 0; r < x.rows; ++r) {
    json += r ? ",[" : "[";
    for (int64_t j = 0; j < x.cols; ++j) {
      json += j ? "," : "";
      json += x.x[(size_t)(j * x.rows + r)] != 0.0 ? "1" : "0";
    }
    json += "]";
  }
  json += "], \"y\": [";
  std::vector<double> y;
  for (int64_t r = 0; r < x.rows; ++r) {
    y.push_back(val(r, 0.9));
    std::snprintf(buf, sizeof buf, "%s%.17g", r ? "," : "", y.back());
    json += buf;
  }
  json += "]}";
  expect_true("sparse_design: the IR verifier is on", ir::verify_ir_enabled());
  const StancResult sr =
      embedded_stanc_compile(code, "sparse_design.stan", nullptr, 0, 0);
  expect_true("sparse_design: stanc: " + sr.error, sr.mir.has_value());
  if (!sr.mir) return;
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(json));
  expect_true("sparse_design: compiled", cm.program.program != nullptr);
  if (!cm.program.program) return;
  const ir::Module& m = *cm.program.program->module;
  int sparse_sites = 0;
  for (const ir::KernelSite& site : m.sites)
    if (site.opcode == OP_MATVEC && site.udata != nullptr) {
      const auto* sx = static_cast<const SparseDataMatrix*>(site.udata.get());
      expect_true("sparse_design: X read from the data", sx->from_data);
      expect_true("sparse_design: X compressed as 0/1",
                  sx->indicator && sx->nnz() == x.rows);
      ++sparse_sites;
    }
  expect_true("sparse_design: the pass compressed X", sparse_sites >= 1);
  ir::VerifyError err;
  expect_true("sparse_design: Core verifier: " + err.message,
              ir::verify_module(m, ir::IrStage::Core, &err));
  Executor ex(std::move(cm.program));
  const std::vector<double> beta = filled(x.cols, 0.6);
  for (size_t k = 0; k < beta.size(); ++k) ex.params_data()[k] = beta[k];
  std::vector<double> g(beta.size(), 0.0);
  const double lp = ex.gradient(g.data());
  // lp = -0.5 * sum_r (y_r - beta[col_r])^2; d lp / d beta_j sums the
  // residuals of the rows whose one is in column j.
  double want_lp = 0.0, scale = 0.0;
  std::vector<double> want_g(beta.size(), 0.0), g_scale(beta.size(), 0.0);
  for (int64_t r = 0; r < x.rows; ++r)
    for (int64_t j = 0; j < x.cols; ++j)
      if (x.x[(size_t)(j * x.rows + r)] != 0.0) {
        const double e = y[(size_t)r] - beta[(size_t)j];
        want_lp -= 0.5 * e * e;
        scale += 0.5 * e * e;
        want_g[(size_t)j] += e;
        g_scale[(size_t)j] += std::fabs(e);
      }
  expect_ulp_of("sparse_design lp", lp, want_lp, scale, 8);
  for (size_t j = 0; j < beta.size(); ++j)
    expect_ulp_of("sparse_design grad[" + std::to_string(j) + "]", g[j],
                  want_g[j], g_scale[j], 8);
}
#endif

// Preserves the 2-lane pullback reduction order for 2-column sparse GEMM:
// selecting 4 rows with adjoints [1e16, 1, -1e16, 1] pairs 1e16 with -1e16
// in lane 0 and 1 with 1 in lane 1, yielding exact 2 (whereas W=1's 4-lane
// order loses both 1s when summed against 1e16 and -1e16 in separate lanes).
void test_gemm_w2_cancellation() {
  constexpr int64_t R = 1024, C = 1, W = 2;
  Matrix x{"w2_cancel", R, C, std::vector<double>(R * C, 0.0), true};
  const int64_t rows[4] = {0, 1, 2, 3};
  const double d[4] = {1e16, 1.0, -1e16, 1.0};
  std::vector<double> dout(R * W, 0.0);
  for (int i = 0; i < 4; ++i) {
    x.x[(size_t)rows[i]] = 1.0;
    dout[(size_t)rows[i]] = d[i];
    dout[(size_t)(R + rows[i])] = d[i];
  }
  const auto s =
      compress_sparse_data_matrix(x.x.data(), x.rows, x.cols, any_size());
  expect_true("w2_cancel compresses", s != nullptr);
  if (!s) return;
  Call sparse(x, W, filled(C * W, 0.5), dout);
  sparse.adj.assign(C * W, 0.0);
  sparse.run(s.get());
  expect_eq("w2_cancel col0", sparse.adj[0], 2.0);
  expect_eq("w2_cancel col1", sparse.adj[1], 2.0);
}

}  // namespace

int main() {
  // Before anything reads it: verify_ir_enabled() caches its answer. This
  // turns on the checks of each stage in compile_model's pipeline, which
  // test_compiled_model relies on, whatever the environment of the run.
  test_setenv("STANLI_VERIFY_IR", "1");
  test_kernels();
  test_gemm_w2_cancellation();
  test_limits();
  test_program(one_hot(64, 20), 0);
  test_program(general(64, 20, 9), 0);
  test_program(multi_hot(64, 20), 4);
  test_program(general(64, 20), 6);
  test_program_loop(one_hot(48, 48), 0);
  test_program_loop(general(48, 48, 9), 0);
  test_program_loop(multi_hot(48, 48), 4);
  test_pass_declines();
  for (const bool native : {false, true}) {
    if (native && !ir::jit_available()) continue;
    test_rebound_data(one_hot(64, 20), 0, native);
    test_rebound_data(general(64, 20), 6, native);
  }
#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
  test_compiled_model();
#endif
  return finish("test_sparse_indicator_mv");
}
