#include <stanli/sparse_factor.hpp>

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include "checked_size.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace stanli {

namespace {

using Sparse = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

Sparse lower_to_eigen(int64_t n, const int64_t* col_ptr, const int64_t* row_idx,
                      const double* values) {
  if (n < 1) throw std::invalid_argument("matrix needs at least one row");
  if (!col_ptr || !row_idx || !values)
    throw std::invalid_argument("null matrix array");
  if (col_ptr[0] != 0)
    throw std::invalid_argument("inconsistent column pointer array");
  const int64_t nnz = col_ptr[n];
  if (nnz < 0) throw std::invalid_argument("inconsistent column pointer array");
  if (nnz > std::numeric_limits<int>::max() ||
      n > std::numeric_limits<int>::max())
    throw std::invalid_argument("matrix is too large");
  std::vector<Eigen::Triplet<double>> t;
  t.reserve((size_t)nnz);
  for (int64_t j = 0; j < n; ++j) {
    if (col_ptr[j + 1] < col_ptr[j] || col_ptr[j + 1] > nnz)
      throw std::invalid_argument("inconsistent column pointer array");
    for (int64_t p = col_ptr[j]; p < col_ptr[j + 1]; ++p) {
      const int64_t i = row_idx[p];
      if (i < 0 || i >= n)
        throw std::invalid_argument("row index out of range");
      if (i < j) continue;
      if (!std::isfinite(values[p]))
        throw std::invalid_argument("matrix has a non-finite entry");
      t.emplace_back((int)i, (int)j, values[p]);
    }
  }
  Sparse a((int)n, (int)n);
  a.setFromTriplets(t.begin(), t.end());
  return a;
}

}  // namespace

SparseFactor sparse_ldlt(int64_t n, const int64_t* col_ptr,
                         const int64_t* row_idx, const double* values,
                         const int64_t* perm) {
  Sparse a = lower_to_eigen(n, col_ptr, row_idx, values);
  SparseFactor f;
  f.n = n;
  Sparse l;
  Eigen::VectorXd d;
  auto finish = [&](auto& ldlt) {
    if (ldlt.info() != Eigen::Success)
      throw std::runtime_error("the matrix has a zero pivot");
    l = ldlt.matrixL();
    d = ldlt.vectorD();
  };
  if (perm == nullptr) {
    Eigen::SimplicialLDLT<Sparse, Eigen::Lower, Eigen::AMDOrdering<int>> ldlt;
    ldlt.compute(a);
    finish(ldlt);
    const auto& inv = ldlt.permutationPinv().indices();
    f.perm.assign(inv.data(), inv.data() + n);
  } else {
    std::vector<char> seen((size_t)n, 0);
    Eigen::VectorXi indices(n);
    for (int64_t i = 0; i < n; ++i) {
      if (perm[i] < 0 || perm[i] >= n || seen[(size_t)perm[i]])
        throw std::invalid_argument("perm is not a permutation of 0..n-1");
      seen[(size_t)perm[i]] = 1;
      indices[(int)perm[i]] = (int)i;
    }
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> p(indices);
    Sparse b;
    b = a.selfadjointView<Eigen::Lower>().twistedBy(p);
    Eigen::SimplicialLDLT<Sparse, Eigen::Lower, Eigen::NaturalOrdering<int>>
        ldlt;
    ldlt.compute(b);
    finish(ldlt);
    f.perm.assign(perm, perm + n);
  }
  l.makeCompressed();
  f.col_ptr.assign((size_t)n + 1, 0);
  f.row_idx.reserve((size_t)l.nonZeros() + (size_t)n);
  f.values.reserve((size_t)l.nonZeros() + (size_t)n);
  for (int64_t j = 0; j < n; ++j) {
    f.row_idx.push_back(j);
    f.values.push_back(1.0);
    for (Sparse::InnerIterator it(l, (int)j); it; ++it) {
      if (it.row() <= j) continue;
      f.row_idx.push_back(it.row());
      f.values.push_back(it.value());
    }
    f.col_ptr[(size_t)j + 1] = (int64_t)f.row_idx.size();
  }
  f.d.assign(d.data(), d.data() + n);
  for (int64_t j = 0; j < n; ++j) {
    const double v = f.d[(size_t)j];
    if (!(v != 0.0) || !std::isfinite(v))
      throw std::runtime_error("the matrix has a zero or non-finite pivot");
    if (v < 0) ++f.n_negative;
    f.log_abs_det += std::log(std::fabs(v));
  }
  return f;
}

namespace {

// Exact IEEE-754 double-double helpers (Knuth TwoSum + FMA TwoProd) so the
// low-rank update S_{j+1} = S_j + b_j b_j^T retains precision even when
// unpivoted LDL^T on an indefinite matrix produces large cancelling pivots.
struct DD {
  double hi = 0.0;
  double lo = 0.0;
};

inline DD two_sum(double a, double b) {
  const double s = a + b;
  const double v = s - a;
  const double e = (a - (s - v)) + (b - v);
  return {s, e};
}

inline DD quick_two_sum(double a, double b) {
  const double s = a + b;
  const double e = b - (s - a);
  return {s, e};
}

inline DD two_prod(double a, double b) {
  const double p = a * b;
  const double e = std::fma(a, b, -p);
  return {p, e};
}

inline DD dd_add(DD a, DD b) {
  DD t = two_sum(a.hi, b.hi);
  t.lo += a.lo + b.lo;
  return quick_two_sum(t.hi, t.lo);
}

inline DD dd_sub(DD a, DD b) { return dd_add(a, {-b.hi, -b.lo}); }

inline DD dd_mul(DD a, DD b) {
  DD p = two_prod(a.hi, b.hi);
  p.lo += a.hi * b.lo + a.lo * b.hi;
  return quick_two_sum(p.hi, p.lo);
}

inline DD dd_div(DD a, DD b) {
  const double q1 = a.hi / b.hi;
  const DD r = dd_sub(a, dd_mul({q1, 0.0}, b));
  const double q2 = r.hi / b.hi;
  return quick_two_sum(q1, q2);
}

inline DD dd_sqrt(DD a) {
  const double x = std::sqrt(a.hi);
  const DD r = dd_sub(a, two_prod(x, x));
  return quick_two_sum(x, r.hi / (2.0 * x));
}

}  // namespace

LowRank sparse_lowrank(const SparseFactor& f, int64_t k, const double* u) {
  const int64_t n = f.n;
  if (k < 1) throw std::invalid_argument("the low-rank width must be positive");
  const int64_t nk =
      checked_size(n, k, "the low-rank width k is too large for n parameters");
  const int64_t kk = checked_size(k, k, "the low-rank width k is too large");
  LowRank r;
  r.k = k;
  r.c.assign((size_t)n, 0.0);
  r.b.assign((size_t)nk, 0.0);
  r.w.assign((size_t)nk, 0.0);
  std::vector<double> x((size_t)n);
  for (int64_t col = 0; col < k; ++col) {
    for (int64_t i = 0; i < n; ++i)
      x[(size_t)i] = u[col * n + f.perm[(size_t)i]];
    for (int64_t j = 0; j < n; ++j) {
      const double xj = x[(size_t)j];
      for (int64_t p = f.col_ptr[(size_t)j] + 1; p < f.col_ptr[(size_t)j + 1];
           ++p)
        x[(size_t)f.row_idx[(size_t)p]] -= f.values[(size_t)p] * xj;
    }
    for (int64_t i = 0; i < n; ++i) r.w[(size_t)(i * k + col)] = x[(size_t)i];
  }
  std::vector<DD> s((size_t)kk);
  std::vector<DD> v((size_t)k);
  std::vector<DD> bj_dd((size_t)k);
  for (int64_t j = 0; j < n; ++j) {
    const double* wj = r.w.data() + j * k;
    DD quad{};
    for (int64_t a = 0; a < k; ++a) {
      DD sw{};
      for (int64_t b = 0; b < k; ++b)
        sw = dd_add(sw, dd_mul(s[(size_t)(a * k + b)], {wj[b], 0.0}));
      v[(size_t)a] = dd_sub({wj[a], 0.0}, sw);
      quad = dd_add(quad, dd_mul({wj[a], 0.0}, v[(size_t)a]));
    }
    const DD c2 = dd_add({f.d[(size_t)j], 0.0}, quad);
    if (!(c2.hi > 0.0) || !std::isfinite(c2.hi))
      throw std::runtime_error(
          "the corrected matrix is not positive definite at pivot " +
          std::to_string(j));
    const DD c = dd_sqrt(c2);
    r.c[(size_t)j] = c.hi;
    double* bj = r.b.data() + j * k;
    for (int64_t a = 0; a < k; ++a) {
      bj_dd[(size_t)a] = dd_div(v[(size_t)a], c);
      bj[a] = bj_dd[(size_t)a].hi;
    }
    for (int64_t a = 0; a < k; ++a)
      for (int64_t b = 0; b < k; ++b)
        s[(size_t)(a * k + b)] = dd_add(
            s[(size_t)(a * k + b)], dd_mul(bj_dd[(size_t)a], bj_dd[(size_t)b]));
  }
  return r;
}

}  // namespace stanli
