// The sparse paths of OP_MATVEC (X * beta) and OP_GEMM (X * B) for a data
// X with few nonzeros (sparse_data_product.hpp, stanlir_sparse_mv.cpp).
//
// 1. Kernels: each sparse forward and pullback against the dense kernel and
//    an exact reference, for general and 0/1 matrices (one-hot, multi-hot,
//    all-zero rows and columns, -0.0 in beta).
// 2. IEEE-754: a NaN or an infinity in beta, B or the output adjoint makes
//    0 * x a NaN in the dense product; the sparse kernels must give the dense
//    kernel's bits there. A non-finite X is never compressed.
// 3. The compression limits.
// 4. The pass on a StanLIR program, on the interpreter and on native code.
#include "expect.hpp"

#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/sparse_data_product.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_passes.hpp>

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

void test_kernels() {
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
  P->ad = build_reverse_ad(P->m, P->lp);
  lower_to_core(P->m);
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
    attached = attached || ((s.opcode == OP_MATVEC || s.opcode == OP_GEMM) &&
                            s.udata != nullptr);
  expect_true(what + ": the site carries X", attached);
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

// A product whose data X holds a NaN keeps its dense site.
void test_pass_declines() {
  Matrix x = one_hot(64, 20);
  x.x[100] = kNaN;
  const auto P = program(x, 0, true);
  expect_true("non-finite data X is not rewritten", P->rewritten == 0);
}

}  // namespace

int main() {
  test_kernels();
  test_limits();
  test_program(one_hot(64, 20), 0);
  test_program(general(64, 20, 9), 0);
  test_program(multi_hot(64, 20), 4);
  test_program(general(64, 20), 6);
  test_program_loop(one_hot(48, 48), 0);
  test_program_loop(general(48, 48, 9), 0);
  test_program_loop(multi_hot(48, 48), 4);
  test_pass_declines();
  return finish("test_sparse_indicator_mv");
}
