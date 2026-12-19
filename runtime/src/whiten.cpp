#include <stanli/whiten.hpp>

#include <stanli/optable.hpp>

#include "checked_size.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace stanli {

void WhitenSpec::solve_lower(double* x) const {
  for (int64_t j = 0; j < n; ++j) {
    const int64_t start = col_ptr[(size_t)j];
    const int64_t end = col_ptr[(size_t)j + 1];
    x[j] /= values[(size_t)start];
    const double xj = x[j];
    for (int64_t p = start + 1; p < end; ++p)
      x[row_idx[(size_t)p]] -= values[(size_t)p] * xj;
  }
}

void WhitenSpec::solve_lower_transpose(double* x) const {
  for (int64_t j = n - 1; j >= 0; --j) {
    const int64_t start = col_ptr[(size_t)j];
    const int64_t end = col_ptr[(size_t)j + 1];
    double s = x[j];
    for (int64_t p = start + 1; p < end; ++p)
      s -= values[(size_t)p] * x[row_idx[(size_t)p]];
    x[j] = s / values[(size_t)start];
  }
}

void WhitenSpec::multiply_lower_transpose(const double* w, double* out) const {
  for (int64_t j = 0; j < n; ++j) {
    double s = 0;
    for (int64_t p = col_ptr[(size_t)j]; p < col_ptr[(size_t)j + 1]; ++p)
      s += values[(size_t)p] * w[row_idx[(size_t)p]];
    out[j] = s;
  }
}

void WhitenSpec::solve_c_transpose(double* x, double* acc) const {
  std::fill(acc, acc + k, 0.0);
  for (int64_t j = n - 1; j >= 0; --j) {
    const double* bj = cb.data() + j * k;
    const double* wj = cw.data() + j * k;
    double s = 0;
    for (int64_t r = 0; r < k; ++r) s += bj[r] * acc[r];
    const double y = (x[j] - s) / c[(size_t)j];
    x[j] = y;
    for (int64_t r = 0; r < k; ++r) acc[r] += y * wj[r];
  }
}

void WhitenSpec::solve_c(double* x, double* acc) const {
  std::fill(acc, acc + k, 0.0);
  for (int64_t j = 0; j < n; ++j) {
    const double* bj = cb.data() + j * k;
    const double* wj = cw.data() + j * k;
    double s = 0;
    for (int64_t r = 0; r < k; ++r) s += wj[r] * acc[r];
    const double y = (x[j] - s) / c[(size_t)j];
    x[j] = y;
    for (int64_t r = 0; r < k; ++r) acc[r] += y * bj[r];
  }
}

void WhitenSpec::multiply_c_transpose(double* x, double* acc) const {
  std::fill(acc, acc + k, 0.0);
  for (int64_t j = n - 1; j >= 0; --j) {
    const double* bj = cb.data() + j * k;
    const double* wj = cw.data() + j * k;
    double s = 0;
    for (int64_t r = 0; r < k; ++r) s += bj[r] * acc[r];
    const double xj = x[j];
    x[j] = c[(size_t)j] * xj + s;
    for (int64_t r = 0; r < k; ++r) acc[r] += xj * wj[r];
  }
}

void WhitenSpec::to_q(const double* z, double* out) const {
  double stack_w[256];
  std::vector<double> heap_w;
  double* w = stack_w;
  if (n > 256) {
    heap_w.resize((size_t)n);
    w = heap_w.data();
  }
  std::copy_n(z, n, w);
  if (has_c()) {
    double stack_acc[32];
    std::vector<double> heap_acc;
    double* acc = stack_acc;
    if (k > 32) {
      heap_acc.resize((size_t)k);
      acc = heap_acc.data();
    }
    solve_c_transpose(w, acc);
  }
  solve_lower_transpose(w);
  for (int64_t i = 0; i < n; ++i) {
    const auto at = (size_t)perm[(size_t)i];
    out[at] = q_hat[at] + w[(size_t)i];
  }
}

void WhitenSpec::to_z(const double* q, double* out) const {
  double stack_w[256];
  std::vector<double> heap_w;
  double* w = stack_w;
  if (n > 256) {
    heap_w.resize((size_t)n);
    w = heap_w.data();
  }
  for (int64_t i = 0; i < n; ++i) {
    const auto at = (size_t)perm[(size_t)i];
    w[(size_t)i] = q[at] - q_hat[at];
  }
  multiply_lower_transpose(w, out);
  if (has_c()) {
    double stack_acc[32];
    std::vector<double> heap_acc;
    double* acc = stack_acc;
    if (k > 32) {
      heap_acc.resize((size_t)k);
      acc = heap_acc.data();
    }
    multiply_c_transpose(out, acc);
  }
}

std::shared_ptr<const WhitenSpec> make_whiten_spec(
    const double* q_hat, int64_t n, const int64_t* perm, const int64_t* col_ptr,
    const int64_t* row_idx, const double* values, int64_t nnz) {
  return make_whiten_spec(q_hat, n, perm, col_ptr, row_idx, values, nnz, 0,
                          nullptr, nullptr, nullptr);
}

std::shared_ptr<const WhitenSpec> make_whiten_spec(
    const double* q_hat, int64_t n, const int64_t* perm, const int64_t* col_ptr,
    const int64_t* row_idx, const double* values, int64_t nnz, int64_t k,
    const double* c, const double* b, const double* w) {
  if (n < 1) throw std::invalid_argument("whiten needs at least one parameter");
  if (nnz < n)
    throw std::invalid_argument(
        "L has fewer entries than its dimension; every column needs a diagonal "
        "entry");
  if (!q_hat || !perm || !col_ptr || !row_idx || !values)
    throw std::invalid_argument("whiten got a null array");
  auto spec = std::make_shared<WhitenSpec>();
  spec->n = n;
  spec->q_hat.assign(q_hat, q_hat + n);
  for (double v : spec->q_hat)
    if (!std::isfinite(v)) throw std::invalid_argument("q_hat must be finite");
  spec->perm.assign(perm, perm + n);
  std::vector<char> seen((size_t)n, 0);
  for (int64_t p : spec->perm) {
    if (p < 0 || p >= n || seen[(size_t)p])
      throw std::invalid_argument("perm is not a permutation of 0..n-1");
    seen[(size_t)p] = 1;
  }
  spec->col_ptr.assign(col_ptr, col_ptr + n + 1);
  spec->row_idx.assign(row_idx, row_idx + nnz);
  spec->values.assign(values, values + nnz);
  if (spec->col_ptr[0] != 0 || spec->col_ptr[(size_t)n] != nnz)
    throw std::invalid_argument("L has an inconsistent column pointer array");
  for (int64_t j = 0; j < n; ++j) {
    const int64_t start = spec->col_ptr[(size_t)j];
    const int64_t end = spec->col_ptr[(size_t)j + 1];
    const std::string col = "column " + std::to_string(j) + " of L";
    if (end < start || end > nnz)
      throw std::invalid_argument("L has an inconsistent column pointer array");
    if (end == start)
      throw std::invalid_argument(col + " has no diagonal entry");
    if (spec->row_idx[(size_t)start] != j)
      throw std::invalid_argument(
          col +
          " must start with its diagonal entry: L must be lower "
          "triangular with sorted row indices");
    for (int64_t p = start + 1; p < end; ++p) {
      const int64_t r = spec->row_idx[(size_t)p];
      if (r <= spec->row_idx[(size_t)p - 1] || r >= n)
        throw std::invalid_argument(
            col +
            " has an out-of-range or unsorted row index: L must be "
            "lower triangular with sorted row indices");
    }
    const double d = spec->values[(size_t)start];
    if (!(d != 0.0) || !std::isfinite(d))
      throw std::invalid_argument(col + " has a zero or non-finite diagonal");
    for (int64_t p = start + 1; p < end; ++p)
      if (!std::isfinite(spec->values[(size_t)p]))
        throw std::invalid_argument("L has a non-finite entry");
  }
  if (c) {
    if (k < 0) throw std::invalid_argument("the low-rank width is negative");
    if (k > 0 && (!b || !w))
      throw std::invalid_argument("whiten got a null low-rank array");
    const int64_t nk = checked_size(
        n, k, "the low-rank width k is too large for n parameters");
    spec->k = k;
    spec->c.assign(c, c + n);
    spec->cb.assign(b, b + nk);
    spec->cw.assign(w, w + nk);
    for (double v : spec->c)
      if (!(v != 0.0) || !std::isfinite(v))
        throw std::invalid_argument("c has a zero or non-finite entry");
    for (double v : spec->cb)
      if (!std::isfinite(v))
        throw std::invalid_argument("the low-rank factor B is not finite");
    for (double v : spec->cw)
      if (!std::isfinite(v))
        throw std::invalid_argument("the low-rank factor W is not finite");
  }
  // q = q_hat + P^T L^{-T} C^{-T} z, and L and C are triangular with
  // det C = prod(c), so log|det dq/dz| = -(sum log|L_jj| + sum log|c_j|).
  double log_det = 0;
  for (int64_t j = 0; j < n; ++j)
    log_det +=
        std::log(std::abs(spec->values[(size_t)spec->col_ptr[(size_t)j]]));
  for (double v : spec->c) log_det += std::log(std::abs(v));
  spec->log_det_jac = -log_det;
  return spec;
}

ModelProgram whiten_program(const ModelProgram& inner,
                            std::shared_ptr<const WhitenSpec> spec) {
  // Slot 0 holds the parameters, now z, and the executor maps them to q
  // (ModelProgram::whiten).
  if (inner.whiten)
    throw std::invalid_argument("the model is already whitened");
  const int64_t total = inner.slot_lens.empty() ? 0 : inner.slot_lens[0];
  if (total != spec->n)
    throw std::invalid_argument(
        "the model has " + std::to_string(total) +
        " unconstrained parameters but the whitening is for " +
        std::to_string(spec->n));
  ModelProgram p(inner);
  p.whiten = std::move(spec);
  return p;
}

}  // namespace stanli
