// The Laplace whitening builder (runtime/src/laplace.cpp) on log densities
// written here with Stan Math, whose reference Hessians (autodiff) and known
// sparsity patterns are the expected values. The C API wrapper and real Stan
// models are in test_laplace_capi.cpp.
#include "expect.hpp"

#include <stanli/estimate.hpp>
#include <stanli/laplace.hpp>
#include <stanli/laplace_marginal.hpp>
#include <stanli/sparse_factor.hpp>
#include <stanli/stanlir_ad.hpp>
#include <stanli/stanlir_builder.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stanlir_tangent.hpp>

#include <stan/math.hpp>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using stanli::laplace::Gradient;
using stanli::laplace::Sparse;

// A log density written once for doubles and autodiff types.
template <typename F>
struct Model {
  F f;
  int n;
  stanli::laplace::GradientFn gradient() const {
    return [f = f](const VectorXd& q, VectorXd& g) {
      double lp;
      stan::math::gradient(f, q, lp, g);
      if (!std::isfinite(lp)) throw stanli::laplace::EvalError("not finite");
      return lp;
    };
  }
  // Central differences of the gradient, one column at a time: the dense
  // reference that the coloured and probed pieces are checked against.
  stanli::laplace::HessianFn hessian() const {
    return [f = f](const VectorXd& q) {
      const int n = (int)q.size();
      MatrixXd h(n, n);
      for (int j = 0; j < n; ++j) {
        const double step = 1e-5 * std::max(1.0, std::fabs(q[j]));
        VectorXd up = q, down = q, gu, gd;
        up[j] += step;
        down[j] -= step;
        double lp;
        stan::math::gradient(f, up, lp, gu);
        stan::math::gradient(f, down, lp, gd);
        h.col(j) = (gu - gd) / (2 * step);
      }
      return MatrixXd((h + h.transpose()) / 2);
    };
  }
  MatrixXd reference_hessian(const VectorXd& q) const { return hessian()(q); }
};
template <typename F>
Model<F> model(F f, int n) {
  return {f, n};
}

// A centred hierarchical model: q = (mu, log sigma_a, a[1..J], log sigma_y).
struct Hierarchical {
  int J;
  std::vector<int> g;
  std::vector<double> y;
  template <typename T>
  T operator()(const Eigen::Matrix<T, -1, 1>& q) const {
    using stan::math::exp;
    using stan::math::normal_lpdf;
    const T mu = q[0];
    const T sa = exp(q[1]);
    const T sy = exp(q[J + 2]);
    T lp = normal_lpdf<false>(sa, 0, 1) + q[1] + normal_lpdf<false>(sy, 0, 1) +
           q[J + 2] + normal_lpdf<false>(mu, 0, 5);
    for (int j = 0; j < J; ++j) lp += normal_lpdf<false>(q[2 + j], mu, sa);
    for (size_t i = 0; i < y.size(); ++i)
      lp += normal_lpdf<false>(y[i], q[2 + g[i]], sy);
    return lp;
  }
};
Hierarchical hierarchical(int J, int per_group, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<double> z(0, 1);
  Hierarchical h{J, {}, {}};
  std::vector<double> a(J);
  for (auto& v : a) v = 1.3 + 0.4 * z(gen);
  for (int j = 0; j < J; ++j)
    for (int k = 0; k < per_group; ++k) {
      h.g.push_back(j);
      h.y.push_back(a[j] + 0.7 * z(gen));
    }
  return h;
}
std::vector<int> range(int from, int to) {
  std::vector<int> out;
  for (int i = from; i < to; ++i) out.push_back(i);
  return out;
}

// A random walk observed with noise: q = (log s, log s_y, x[1..K]); the
// Hessian over x is tridiagonal.
struct RandomWalk {
  std::vector<double> y;
  template <typename T>
  T operator()(const Eigen::Matrix<T, -1, 1>& q) const {
    using stan::math::exp;
    using stan::math::normal_lpdf;
    const int K = (int)y.size();
    const T s = exp(q[0]);
    const T sy = exp(q[1]);
    T lp = normal_lpdf<false>(s, 0, 1) + q[0] + normal_lpdf<false>(sy, 0, 1) +
           q[1] + normal_lpdf<false>(q[2], 0, 3);
    for (int k = 1; k < K; ++k) lp += normal_lpdf<false>(q[2 + k], q[1 + k], s);
    for (int k = 0; k < K; ++k) lp += normal_lpdf<false>(y[k], q[2 + k], sy);
    return lp;
  }
};
RandomWalk random_walk(int K, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<double> z(0, 0.3);
  RandomWalk r;
  double acc = 0;
  for (int k = 0; k < K; ++k) r.y.push_back(acc += z(gen));
  return r;
}

// Every latent entry coupled to every other: q = (mu, a[1..J]).
struct Hub {
  int J;
  template <typename T>
  T operator()(const Eigen::Matrix<T, -1, 1>& q) const {
    using stan::math::normal_lpdf;
    T lp = normal_lpdf<false>(q[0], 0, 3);
    T sum = 0;
    for (int j = 0; j < J; ++j) {
      lp += normal_lpdf<false>(q[1 + j], q[0], 1);
      sum += q[1 + j];
    }
    return lp - 0.5 * sum * sum / J;
  }
};

// sum(c_j x_j^2 / 2 - x_j^4 / 4) + sum_k normal(y_k | slope x_(k mod J), 1)
// with c_j = 1 + spread j: q = (x[1..J], y[1..K]). At q = 0 the negative
// Hessian has one negative eigenvalue per x.
struct Saddles {
  int J;
  int K = J;
  double slope = 0.5;
  double spread = 0;
  template <typename T>
  T operator()(const Eigen::Matrix<T, -1, 1>& q) const {
    T lp = 0;
    for (int j = 0; j < J; ++j) {
      const T x = q[j];
      const double c = 1 + spread * j;
      lp += c * x * x / 2 - x * x * x * x / 4;
    }
    for (int k = 0; k < K; ++k) {
      const T r = q[J + k] - slope * q[k % J];
      lp -= r * r / 2;
    }
    return lp;
  }
};

// -q' A q / 2 + b' q: the Laplace approximation is exact, so the marginal
// mode is the joint mode A^-1 b and the precision is A.
struct Gaussian {
  MatrixXd a;
  VectorXd b;
  template <typename T>
  T operator()(const Eigen::Matrix<T, -1, 1>& q) const {
    T lp = 0;
    for (int i = 0; i < a.rows(); ++i) {
      lp += b[i] * q[i];
      for (int j = 0; j < a.cols(); ++j)
        if (a(i, j) != 0) lp -= 0.5 * a(i, j) * q[i] * q[j];
    }
    return lp;
  }
};

Sparse to_sparse(const MatrixXd& a) { return a.sparseView(); }

bool same_pattern(const Sparse& a, const Sparse& b) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
  const MatrixXd x = MatrixXd(a), y = MatrixXd(b);
  return ((x.array() != 0) == (y.array() != 0)).all();
}

// The dense pattern stanli_laplace's thresholding should give, computed
// here directly from the reference Hessian.
MatrixXd expected_pattern(const MatrixXd& h, const std::vector<int>& iu,
                          double tol) {
  const int m = (int)iu.size();
  double fallback = h.cwiseAbs().maxCoeff();
  MatrixXd p = MatrixXd::Zero(m, m);
  for (int a = 0; a < m; ++a)
    for (int b = 0; b < m; ++b) {
      const int i = iu[a], j = iu[b];
      double scale = std::sqrt(std::fabs(h(i, i)) * std::fabs(h(j, j)));
      if (scale == 0) scale = fallback;
      if (std::fabs(h(i, j)) > tol * scale || a == b) {
        p(a, b) = 1;
        p(b, a) = 1;
      }
    }
  return p;
}

double max_abs(const MatrixXd& a) { return a.cwiseAbs().maxCoeff(); }

VectorXd random_point(int n, unsigned seed, double scale) {
  std::mt19937 gen(seed);
  std::normal_distribution<double> z(0, 1);
  VectorXd q(n);
  for (int i = 0; i < n; ++i) q[i] = scale * z(gen);
  return q;
}

// ---- colouring and the coloured Hessian --------------------------------

void test_colouring_is_valid_and_small_for_a_band() {
  std::mt19937 gen(8);
  std::uniform_real_distribution<double> u(0, 1);
  const int n = 60;
  MatrixXd s = MatrixXd::Identity(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < i; ++j)
      if (u(gen) < 0.04) s(i, j) = s(j, i) = 1;
  const auto colour = stanli::laplace::distance2_colouring(to_sparse(s));
  const int n_colours = *std::max_element(colour.begin(), colour.end()) + 1;
  for (int c = 0; c < n_colours; ++c)
    for (int i = 0; i < n; ++i) {
      int hits = 0;
      for (int j = 0; j < n; ++j) hits += colour[j] == c && s(i, j) != 0;
      expect_true(
          "colour " + std::to_string(c) + " shares row " + std::to_string(i),
          hits <= 1);
    }
  MatrixXd band = MatrixXd::Zero(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = std::max(0, i - 1); j <= std::min(n - 1, i + 1); ++j)
      band(i, j) = 1;
  const auto bc = stanli::laplace::distance2_colouring(to_sparse(band));
  expect_true("a band takes three colours",
              *std::max_element(bc.begin(), bc.end()) == 2);
}

void test_sparse_hessian_matches_the_exact_one() {
  const auto h = hierarchical(14, 10, 5);
  const auto m = model(h, 14 + 3);
  const int n = m.n;
  const VectorXd q = random_point(n, 0, 0.3);
  const MatrixXd exact = m.reference_hessian(q);
  const Sparse pattern =
      stanli::laplace::threshold_pattern(to_sparse(exact), 1e-6);
  std::vector<int> theta = {0, 1, n - 1};
  Gradient grad(m.gradient());
  const auto plan = stanli::laplace::hessian_plan(pattern, theta);
  const Sparse got =
      stanli::laplace::sparse_hessian(grad, q, plan, range(0, n));
  const double err = max_abs(MatrixXd(got) - exact) / max_abs(exact);
  expect_true("coloured Hessian within 1e-6 of the reference one, got " +
                  std::to_string(err),
              err <= 1e-6);
  expect_true("coloured Hessian is cheaper than 2n gradients",
              grad.count < 2 * n);
  expect_true("coloured Hessian costs two per colour and dense column",
              grad.count == 2 * (plan.n_colours + (int)plan.dense.size()));

  const auto iu = range(2, 16);
  const Sparse block = stanli::laplace::submatrix(pattern, iu);
  Gradient grad_block(m.gradient());
  const auto block_plan = stanli::laplace::hessian_plan(block, {});
  const Sparse got_block =
      stanli::laplace::sparse_hessian(grad_block, q, block_plan, iu);
  MatrixXd want_block(iu.size(), iu.size());
  for (size_t a = 0; a < iu.size(); ++a)
    for (size_t b = 0; b < iu.size(); ++b)
      want_block(a, b) = exact(iu[a], iu[b]);
  expect_true(
      "block Hessian matches the reference block",
      max_abs(MatrixXd(got_block) - want_block) <= 1e-6 * max_abs(exact));
  expect_true("block Hessian costs two gradients per colour",
              grad_block.count == 2 * block_plan.n_colours);
}

// ---- the probed pattern ------------------------------------------------

template <typename F>
int64_t check_probe_equals_exact(const std::string& what, const Model<F>& m,
                                 const std::vector<int>& iu, unsigned seed) {
  const VectorXd q = random_point(m.n, seed, 0.3);
  const MatrixXd want = expected_pattern(m.reference_hessian(q), iu, 1e-6);
  Gradient grad(m.gradient());
  const auto got = stanli::laplace::probe_pattern(grad, q, iu, 1e-6, 1);
  expect_true(what + ": the probe verified its pattern", got.has_value());
  if (got)
    expect_true(what + ": probe pattern equals the reference Hessian's",
                same_pattern(*got, to_sparse(want)));
  const MatrixXd dense = m.hessian()(q);
  expect_true(what + ": dense_pattern equals the reference Hessian's",
              same_pattern(stanli::laplace::dense_pattern(dense, iu, 1e-6),
                           to_sparse(want)));
  return grad.count;
}

void test_probe_finds_the_exact_pattern() {
  const auto h = hierarchical(14, 10, 5);
  check_probe_equals_exact("hierarchical", model(h, 17), range(2, 16), 3);
  for (int K : {40, 600}) {
    const auto rw = random_walk(K, 2);
    const int64_t grads =
        check_probe_equals_exact("random walk K=" + std::to_string(K),
                                 model(rw, K + 2), range(2, K + 2), 4);
    expect_true("random walk probe is cheaper than the dense Hessian",
                grads < 1 + 2 * (K + 2));
  }
  check_probe_equals_exact("dense hub", model(Hub{40}, 41), range(1, 41), 3);
  check_probe_equals_exact("one latent coordinate", model(Saddles{1}, 2), {1},
                           3);
}

void test_probe_gradients_do_not_grow_with_groups() {
  std::vector<int64_t> counts;
  for (int groups : {300, 1200}) {
    const auto h = hierarchical(groups, 10, 5);
    const auto m = model(h, groups + 3);
    const VectorXd q = random_point(m.n, 2, 0.3);
    Gradient grad(m.gradient());
    const auto got =
        stanli::laplace::probe_pattern(grad, q, range(2, groups + 2), 1e-6, 1);
    expect_true("probe verified with " + std::to_string(groups) + " groups",
                got.has_value());
    counts.push_back(grad.count);
  }
  expect_true("probe gradients grow by at most 20 from 300 to 1200 groups",
              counts[1] <= counts[0] + 20);
  expect_true("probe uses an eighth of the dense Hessian's gradients",
              counts[1] < (1 + 2 * 1203) / 8);
}

void test_verification_fails_on_lossy_candidates() {
  const auto m = model(Hub{40}, 41);
  const VectorXd q = random_point(m.n, 3, 0.3);
  const auto iu = range(1, 41);
  const VectorXd step = VectorXd::Constant(40, 1e-4).cwiseMax(
      1e-4 * VectorXd(q.segment(1, 40).cwiseAbs()));
  Sparse identity(40, 40);
  identity.setIdentity();
  Gradient grad(m.gradient());
  stanli::laplace::Rng rng = stan::services::util::create_rng(1, 1);
  expect_true("identity candidates fail the verification",
              !stanli::laplace::verified_pattern(grad, q, iu, step, identity,
                                                 1e-6, rng));
}

void test_verification_catches_one_missed_entry() {
  const auto rw = random_walk(60, 7);
  const auto m = model(rw, 62);
  const VectorXd q = random_point(m.n, 3, 0.3);
  const auto iu = range(2, 62);
  VectorXd step(60);
  for (int k = 0; k < 60; ++k)
    step[k] = 1e-4 * std::max(1.0, std::fabs(q[iu[k]]));
  Gradient grad0(m.gradient());
  const VectorXd g0 = grad0.at(q)(Eigen::seqN(2, 60));
  stanli::laplace::Rng rng0 = stan::services::util::create_rng(1, 1);
  const Sparse full =
      stanli::laplace::probe_candidates(grad0, q, iu, g0, step, rng0);
  int caught = 0, tried = 0;
  for (int i = 3; i < 59; i += 9) {
    MatrixXd c = MatrixXd(full);
    expect_true("the candidates hold the random walk's entry",
                c(i, i + 1) != 0);
    c(i, i + 1) = c(i + 1, i) = 0;
    Gradient grad(m.gradient());
    stanli::laplace::Rng rng = stan::services::util::create_rng(1, 1);
    caught += !stanli::laplace::verified_pattern(grad, q, iu, step,
                                                 to_sparse(c), 1e-6, rng);
    ++tried;
  }
  expect_true("every missed entry is caught: " + std::to_string(caught) +
                  " of " + std::to_string(tried),
              caught == tried);
}

void test_probe_agrees_with_exact_and_not_with_diagonal() {
  const auto rw = random_walk(40, 2);
  const auto m = model(rw, 42);
  const VectorXd q = random_point(m.n, 5, 0.3);
  const auto iu = range(2, 42);
  VectorXd step(40);
  for (int k = 0; k < 40; ++k)
    step[k] = 1e-4 * std::max(1.0, std::fabs(q[iu[k]]));
  const MatrixXd exact = m.reference_hessian(q).block(2, 2, 40, 40);
  Gradient grad(m.gradient());
  stanli::laplace::Rng rng = stan::services::util::create_rng(1, 1);
  expect_true("the reference block agrees",
              stanli::laplace::probe_agrees(grad, q, iu, to_sparse(exact), step,
                                            rng, 1e-6));
  const MatrixXd diagonal = exact.diagonal().asDiagonal();
  expect_true("the diagonal alone disagrees",
              !stanli::laplace::probe_agrees(grad, q, iu, to_sparse(diagonal),
                                             step, rng, 1e-6));
}

// ---- eigenpairs and the sparse factor ----------------------------------

MatrixXd random_orthogonal(int n, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<double> z(0, 1);
  MatrixXd a(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) a(i, j) = z(gen);
  return Eigen::HouseholderQR<MatrixXd>(a).householderQ();
}

void test_bad_eigenpairs_with_a_wide_spectrum() {
  const int n = 144;
  VectorXd w(n);
  const double low[] = {-1.1, -0.5, 0.2, 0.3, 0.35, 0.43, 0.57, 0.64, 0.67};
  for (int i = 0; i < 9; ++i) w[i] = low[i];
  for (int i = 9; i < n; ++i)
    w[i] = 1.9 * std::pow(5e5 / 1.9, double(i - 9) / (n - 10));
  const MatrixXd v = random_orthogonal(n, 3);
  const MatrixXd q = v * w.asDiagonal() * v.transpose();
  const auto r = stanli::laplace::bad_eigenpairs(to_sparse(q), 1e-8, 2);
  expect_true("two bad eigenvalues", r.values.size() == 2);
  if (r.values.size() == 2) {
    expect_true("they are -1.1 and -0.5",
                std::fabs(r.values[0] + 1.1) < 1e-8 &&
                    std::fabs(r.values[1] + 0.5) < 1e-8);
    expect_true(
        "their vectors are eigenvectors",
        max_abs(q * r.vectors - r.vectors * r.values.asDiagonal()) < 1e-6);
  }
  expect_true("smallest eigenvalue", std::fabs(r.min + 1.1) < 1e-8);
  expect_true("largest eigenvalue", std::fabs(r.max - 5e5) < 1e-3);
}

void test_bad_eigenpairs_finds_one_negative_among_many() {
  const int n = 300;
  VectorXd d(n);
  for (int i = 0; i < n; ++i) d[i] = 1 + 399.0 * i / (n - 1);
  d[149] = -80;
  Sparse q(n, n);
  for (int i = 0; i < n; ++i) q.insert(i, i) = d[i];
  const auto r = stanli::laplace::bad_eigenpairs(q, 1e-8, 1);
  expect_true("one bad eigenvalue", r.values.size() == 1);
  if (r.values.size() == 1) {
    expect_true("it is -80", std::fabs(r.values[0] + 80) < 1e-8);
    VectorXd e = VectorXd::Zero(n);
    e[149] = 1;
    expect_true("its vector is e_150",
                (r.vectors.col(0).cwiseAbs() - e).cwiseAbs().maxCoeff() < 1e-8);
  }
}

struct Csc {
  std::vector<int64_t> col_ptr, row_idx;
  std::vector<double> values;
};
Csc lower_csc(const MatrixXd& a) {
  Csc c;
  c.col_ptr.push_back(0);
  for (int j = 0; j < a.cols(); ++j) {
    for (int i = j; i < a.rows(); ++i)
      if (a(i, j) != 0) {
        c.row_idx.push_back(i);
        c.values.push_back(a(i, j));
      }
    c.col_ptr.push_back((int64_t)c.row_idx.size());
  }
  return c;
}
MatrixXd factor_l(const stanli::SparseFactor& f) {
  MatrixXd l = MatrixXd::Zero(f.n, f.n);
  for (int64_t j = 0; j < f.n; ++j)
    for (int64_t p = f.col_ptr[j]; p < f.col_ptr[j + 1]; ++p)
      l(f.row_idx[p], j) = f.values[p];
  return l;
}
MatrixXd permuted(const MatrixXd& a, const std::vector<int64_t>& perm) {
  MatrixXd out(a.rows(), a.cols());
  for (int i = 0; i < a.rows(); ++i)
    for (int j = 0; j < a.cols(); ++j) out(i, j) = a(perm[i], perm[j]);
  return out;
}
MatrixXd banded(int n, unsigned seed, const std::vector<int>& negative) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> d(2, 3), off(0.2, 0.6), neg(0.5, 1);
  MatrixXd a = MatrixXd::Zero(n, n);
  for (int i = 0; i < n; ++i) a(i, i) = d(gen);
  for (int i : negative) a(i, i) = -neg(gen);
  for (int i = 0; i + 1 < n; ++i) a(i, i + 1) = a(i + 1, i) = -off(gen);
  return a;
}

void test_ldlt_reproduces_the_matrix() {
  std::mt19937 gen(1);
  std::uniform_real_distribution<double> u(0, 1), diag(2.5, 3.5);
  const int n = 40;
  MatrixXd a = MatrixXd::Zero(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < i; ++j)
      if (u(gen) < 0.08) a(i, j) = a(j, i) = 0.8 * u(gen);
  for (int i = 0; i < n; ++i) a(i, i) = diag(gen);
  std::vector<int64_t> shuffled(n), identity(n);
  for (int i = 0; i < n; ++i) shuffled[i] = identity[i] = i;
  std::shuffle(shuffled.begin(), shuffled.end(), gen);
  const Csc c = lower_csc(a);
  for (const std::vector<int64_t>* perm :
       {(std::vector<int64_t>*)nullptr, &shuffled, &identity}) {
    const auto f =
        stanli::sparse_ldlt(n, c.col_ptr.data(), c.row_idx.data(),
                            c.values.data(), perm ? perm->data() : nullptr);
    const MatrixXd l = factor_l(f);
    const VectorXd d = Eigen::Map<const VectorXd>(f.d.data(), n);
    expect_true("L D L' reproduces P A P'",
                max_abs(l * d.asDiagonal() * l.transpose() -
                        permuted(a, f.perm)) <= 4e-12);
    expect_true("unit diagonal", (l.diagonal().array() == 1).all());
    expect_true("no negative pivots", f.n_negative == 0);
    expect_true("log |det|",
                std::fabs(f.log_abs_det - std::log(a.determinant())) <= 1e-10);
    if (perm) expect_true("given order kept", f.perm == *perm);
  }
  const MatrixXd b = banded(30, 3, {4, 17});
  const Csc cb = lower_csc(b);
  const auto fb = stanli::sparse_ldlt(30, cb.col_ptr.data(), cb.row_idx.data(),
                                      cb.values.data(), nullptr);
  Eigen::SelfAdjointEigenSolver<MatrixXd> eig(b);
  expect_true("negative pivots count negative eigenvalues",
              fb.n_negative == (eig.eigenvalues().array() < 0).count());
  expect_true(
      "indefinite log |det|",
      std::fabs(fb.log_abs_det -
                eig.eigenvalues().cwiseAbs().array().log().sum()) <= 1e-9);
}

void test_ldlt_refusals() {
  MatrixXd z(2, 2);
  z << 0, 1, 1, 0;
  const Csc c = lower_csc(z);
  const int64_t order[] = {0, 1};
  bool pivot = false;
  try {
    stanli::sparse_ldlt(2, c.col_ptr.data(), c.row_idx.data(), c.values.data(),
                        order);
  } catch (const std::runtime_error& e) {
    pivot = std::string(e.what()).find("pivot") != std::string::npos;
  }
  expect_true("a zero pivot is reported", pivot);
  const Csc cb = lower_csc(banded(5, 0, {}));
  const int64_t bad[] = {0, 1, 2, 2, 4};
  bool refused = false;
  try {
    stanli::sparse_ldlt(5, cb.col_ptr.data(), cb.row_idx.data(),
                        cb.values.data(), bad);
  } catch (const std::invalid_argument& e) {
    refused = std::string(e.what()).find("permutation") != std::string::npos;
  }
  expect_true("a bad permutation is refused", refused);
}

void check_lowrank(const MatrixXd& q, const MatrixXd& u, const int64_t* perm) {
  const int n = (int)q.rows();
  const int k = (int)u.cols();
  const Csc c = lower_csc(q);
  const auto f = stanli::sparse_ldlt(n, c.col_ptr.data(), c.row_idx.data(),
                                     c.values.data(), perm);
  const auto r = stanli::sparse_lowrank(f, k, u.data());
  MatrixXd cc = MatrixXd::Zero(n, n);
  for (int i = 0; i < n; ++i) {
    cc(i, i) = r.c[i];
    for (int j = 0; j < i; ++j)
      for (int a = 0; a < k; ++a) cc(i, j) += r.w[i * k + a] * r.b[j * k + a];
  }
  MatrixXd w(n, k);
  for (int i = 0; i < n; ++i)
    for (int a = 0; a < k; ++a) w(i, a) = r.w[i * k + a];
  const VectorXd d = Eigen::Map<const VectorXd>(f.d.data(), n);
  const MatrixXd t = MatrixXd(d.asDiagonal()) + w * w.transpose();
  expect_true("C C' = D + W W'",
              max_abs(cc * cc.transpose() - t) <= 1e-10 * max_abs(t));
  const MatrixXd l = factor_l(f);
  const MatrixXd implied = l * t * l.transpose();
  expect_true("L (D + W W') L' = P (Q + U U') P'",
              max_abs(implied - permuted(q + u * u.transpose(), f.perm)) <=
                  1e-10 * max_abs(q));
}

void test_lowrank_implies_the_corrected_precision() {
  const MatrixXd q = banded(24, 4, {5, 13});
  Eigen::SelfAdjointEigenSolver<MatrixXd> eig(q);
  const VectorXd w = eig.eigenvalues();
  std::vector<int> bad;
  for (int i = 0; i < 24; ++i)
    if (w[i] < 1e-8 * w.maxCoeff()) bad.push_back(i);
  MatrixXd u(24, (int)bad.size());
  for (size_t a = 0; a < bad.size(); ++a) {
    const double delta =
        std::max(std::fabs(w[bad[a]]), 1e-8 * w.cwiseAbs().maxCoeff()) -
        w[bad[a]];
    u.col(a) = eig.eigenvectors().col(bad[a]) * std::sqrt(delta);
  }
  expect_true("two corrections", bad.size() == 2);
  std::vector<int64_t> reversed(24);
  for (int i = 0; i < 24; ++i) reversed[i] = 23 - i;
  check_lowrank(q, u, nullptr);
  check_lowrank(q, u, reversed.data());
  check_lowrank(banded(16, 5, {}), 0.7 * random_point(16, 5, 1), nullptr);

  const MatrixXd q3 = banded(12, 6, {3});
  const Csc c = lower_csc(q3);
  const auto f = stanli::sparse_ldlt(12, c.col_ptr.data(), c.row_idx.data(),
                                     c.values.data(), nullptr);
  const VectorXd small = VectorXd::Constant(12, 0.01);
  bool refused = false;
  try {
    stanli::sparse_lowrank(f, 1, small.data());
  } catch (const std::runtime_error& e) {
    refused =
        std::string(e.what()).find("positive definite") != std::string::npos;
  }
  expect_true("a correction that leaves it indefinite is refused", refused);
}

// Each width makes a size product overflow int64_t: n * k for the first,
// only k * k for the second. Both must be refused before anything is
// allocated or read from u.
void test_lowrank_width_overflow_is_refused() {
  const auto refused = [](int n, int64_t k, const char* label) {
    const Csc c = lower_csc(banded(n, 2, {}));
    const auto f = stanli::sparse_ldlt(n, c.col_ptr.data(), c.row_idx.data(),
                                       c.values.data(), nullptr);
    const std::vector<double> u((size_t)n, 0.5);
    try {
      stanli::sparse_lowrank(f, k, u.data());
    } catch (const std::invalid_argument& e) {
      expect_true(std::string(label) + " names the width: " + e.what(),
                  std::string(e.what()).find("too large") != std::string::npos);
      return;
    }
    expect_true(std::string(label) + " is refused", false);
  };
  refused(4, int64_t{1} << 62, "a width whose n * k overflows");
  refused(1, int64_t{1} << 32, "a width whose k * k overflows");
}

// ---- the whole builder -------------------------------------------------

template <typename F>
stanli::laplace::Result build(const Model<F>& m, const VectorXd& start,
                              const std::vector<int>& latent,
                              stanli::laplace::Options o, int64_t* grads) {
  Gradient grad(m.gradient());
  o.keep_precision = true;
  auto r = stanli::laplace::whiten(grad, m.hessian(), start, latent, o);
  if (grads) *grads = grad.count;
  return r;
}

MatrixXd result_l(const stanli::laplace::Result& r) {
  MatrixXd l = MatrixXd::Zero(r.n, r.n);
  for (int64_t j = 0; j < r.n; ++j) {
    expect_true("each column starts at its diagonal",
                r.row_idx[r.col_ptr[j]] == j);
    for (int64_t p = r.col_ptr[j]; p < r.col_ptr[j + 1]; ++p)
      l(r.row_idx[p], j) = r.values[p];
  }
  return l;
}

// The precision the whitening implies: P' L (C C') L' P.
MatrixXd implied_precision(const stanli::laplace::Result& r) {
  MatrixXd l = result_l(r);
  MatrixXd inner = MatrixXd::Identity(r.n, r.n);
  if (r.rank > 0) {
    MatrixXd c = MatrixXd::Zero(r.n, r.n);
    for (int i = 0; i < r.n; ++i) {
      c(i, i) = r.c[i];
      for (int j = 0; j < i; ++j)
        for (int a = 0; a < r.rank; ++a)
          c(i, j) += r.w[i * r.rank + a] * r.b[j * r.rank + a];
    }
    inner = c * c.transpose();
  }
  const MatrixXd p_space = l * inner * l.transpose();
  MatrixXd out(r.n, r.n);
  for (int i = 0; i < r.n; ++i)
    for (int j = 0; j < r.n; ++j) out(r.perm[i], r.perm[j]) = p_space(i, j);
  return out;
}

void test_gaussian_marginal_mode_and_precision() {
  const int J = 20, n = J + 2;
  MatrixXd a = MatrixXd::Zero(n, n);
  a(0, 0) = 3;
  a(1, 1) = 4;
  for (int j = 0; j < J; ++j) {
    a(2 + j, 2 + j) = 2.5;
    a(0, 2 + j) = a(2 + j, 0) = -0.3;
    a(1, 2 + j) = a(2 + j, 1) = 0.2;
    if (j + 1 < J) a(2 + j, 3 + j) = a(3 + j, 2 + j) = -0.6;
  }
  VectorXd b(n);
  for (int i = 0; i < n; ++i) b[i] = std::sin(1.0 + i);
  const auto m = model(Gaussian{a, b}, n);
  const VectorXd mode = a.ldlt().solve(b);
  for (bool dense_hessian : {false, true}) {
    stanli::laplace::Options o;
    o.dense_hessian = dense_hessian;
    const auto r = build(m, VectorXd::Zero(n), range(2, n), o, nullptr);
    const std::string what = dense_hessian ? "dense: " : "coloured: ";
    std::printf("  %sq_hat gap %.2e, theta gap %.2e\n", what.c_str(),
                (r.q_hat - mode).cwiseAbs().maxCoeff(),
                (r.theta_hat - mode.head(2)).cwiseAbs().maxCoeff());
    // The outer gradient is a forward difference with step 1e-5, which
    // moves the optimum of a quadratic by about half the step.
    expect_true(what + "q_hat is the joint mode",
                (r.q_hat - mode).cwiseAbs().maxCoeff() <= 2e-5);
    expect_true(what + "theta_hat is the joint mode's theta",
                (r.theta_hat - mode.head(2)).cwiseAbs().maxCoeff() <= 2e-5);
    expect_true(what + "precision is A",
                max_abs(r.precision - a) <= 1e-6 * max_abs(a));
    expect_true(what + "the factor reproduces it",
                max_abs(implied_precision(r) - a) <= 1e-6 * max_abs(a));
    expect_true(what + "no repair", r.n_clipped == 0 && r.rank == 0 &&
                                        !r.has_spectrum && r.warnings.empty());
  }
}

void test_hierarchical_marginal_mode_is_a_maximum() {
  const auto h = hierarchical(12, 10, 5);
  const auto m = model(h, 15);
  const auto iu = range(2, 14);
  const std::vector<int> it = {0, 1, 14};
  stanli::laplace::Options o;
  const auto r = build(m, VectorXd::Zero(15), iu, o, nullptr);
  // The marginal at theta, by Newton steps on u with the reference Hessian.
  const auto marginal = [&](const VectorXd& theta) {
    VectorXd q = r.q_hat;
    for (int k = 0; k < 3; ++k) q[it[k]] = theta[k];
    MatrixXd hb;
    for (int step = 0; step < 50; ++step) {
      const MatrixXd hess = m.reference_hessian(q);
      VectorXd g;
      double lp;
      stan::math::gradient(h, q, lp, g);
      hb = MatrixXd(12, 12);
      VectorXd gb(12);
      for (int a = 0; a < 12; ++a) {
        gb[a] = g[iu[a]];
        for (int b2 = 0; b2 < 12; ++b2) hb(a, b2) = hess(iu[a], iu[b2]);
      }
      const VectorXd du = hb.ldlt().solve(-gb);
      for (int a = 0; a < 12; ++a) q[iu[a]] += du[a];
      if (du.cwiseAbs().maxCoeff() < 1e-13) break;
    }
    const MatrixXd hess = m.reference_hessian(q);
    for (int a = 0; a < 12; ++a)
      for (int b2 = 0; b2 < 12; ++b2) hb(a, b2) = -hess(iu[a], iu[b2]);
    return h(q) - 0.5 * std::log(hb.determinant());
  };
  // Newton's method on the reference marginal, with central differences.
  VectorXd ref = r.theta_hat;
  const double h_step = 1e-3;
  for (int iter = 0; iter < 30; ++iter) {
    VectorXd g(3);
    MatrixXd hm(3, 3);
    const double f0 = marginal(ref);
    for (int k = 0; k < 3; ++k) {
      VectorXd ek = VectorXd::Zero(3);
      ek[k] = h_step;
      const double up = marginal(ref + ek), down = marginal(ref - ek);
      g[k] = (up - down) / (2 * h_step);
      hm(k, k) = (up - 2 * f0 + down) / (h_step * h_step);
      for (int l = 0; l < k; ++l) {
        VectorXd el = VectorXd::Zero(3);
        el[l] = h_step;
        hm(k, l) = hm(l, k) =
            (marginal(ref + ek + el) - marginal(ref + ek - el) -
             marginal(ref - ek + el) + marginal(ref - ek - el)) /
            (4 * h_step * h_step);
      }
    }
    const VectorXd step = hm.ldlt().solve(-g);
    ref += step;
    if (step.cwiseAbs().maxCoeff() < 1e-9) break;
  }
  const double gap = (r.theta_hat - ref).cwiseAbs().maxCoeff();
  const double excess = marginal(ref) - marginal(r.theta_hat);
  std::printf("  theta_hat max gap %.2e, objective excess %.2e\n", gap, excess);
  expect_true("theta_hat within 2e-3 of the reference marginal mode",
              gap <= 2e-3);
  expect_true("objective within 1e-5 of the reference maximum", excess <= 1e-5);
  expect_true("precision is positive definite and reproduced",
              max_abs(implied_precision(r) - r.precision) <=
                  1e-9 * max_abs(r.precision));
}

void test_probe_and_dense_patterns_give_the_same_whitening() {
  const auto h = hierarchical(30, 10, 6);
  const auto m = model(h, 33);
  stanli::laplace::Options probe, dense;
  dense.dense_pattern = true;
  const auto a = build(m, VectorXd::Zero(33), range(2, 32), probe, nullptr);
  const auto b = build(m, VectorXd::Zero(33), range(2, 32), dense, nullptr);
  expect_true("same q_hat", (a.q_hat - b.q_hat).cwiseAbs().maxCoeff() <= 1e-8);
  expect_true("same factor size", a.values.size() == b.values.size());
  expect_true("the probe is cheaper",
              a.pattern_gradients < b.pattern_gradients);
  expect_true("the dense pattern costs 1 + 2n",
              b.pattern_gradients == 1 + 2 * 33);
  expect_true("probe pattern did not fall back", !a.pattern_fallback);

  stanli::laplace::Options both = dense;
  both.dense_hessian = true;
  int64_t used = 0;
  const auto c = build(m, VectorXd::Zero(33), range(2, 32), both, &used);
  expect_true("dense final Hessian costs 1 + 2n",
              c.final_gradients == 1 + 2 * 33 && c.n_colours == 33);
  expect_true("the coloured final Hessian is cheaper",
              a.final_gradients < 1 + 2 * 33);
  expect_true(
      "dense and coloured precisions agree",
      max_abs(a.precision - c.precision) <= 1e-6 * max_abs(c.precision));
  expect_true("marginal gradients counted", c.marginal_gradients > 0);
  expect_true("theta has the hyperparameters",
              c.theta_hat.size() == 3 && c.theta_start.size() == 3);
  expect_true("outer evaluations counted", c.outer_evaluations > 0);
}

// A gradient whose first call (the probe's gradient at the start) is not
// finite makes the probe give up; the builder then warns and takes the dense
// pattern, at 1 + 2n more gradients.
void test_failed_probe_falls_back_to_the_dense_pattern() {
  const auto h = hierarchical(14, 10, 5);
  const auto m = model(h, 17);
  const auto base = m.gradient();
  bool first = true;
  Gradient grad([&](const VectorXd& q, VectorXd& g) {
    const double lp = base(q, g);
    if (first) g[3] = std::numeric_limits<double>::quiet_NaN();
    first = false;
    return lp;
  });
  stanli::laplace::Options o;
  const auto r = stanli::laplace::whiten(grad, m.hessian(), VectorXd::Zero(17),
                                         range(2, 16), o);
  stanli::laplace::Options dense = o;
  dense.dense_pattern = true;
  const auto d = build(m, VectorXd::Zero(17), range(2, 16), dense, nullptr);
  expect_true("the failed probe is reported", r.pattern_fallback);
  bool warned = false;
  for (const auto& w : r.warnings)
    warned = warned || w.find("dense Hessian pattern") != std::string::npos;
  expect_true("and warned about", warned);
  expect_true("the probe's one gradient plus the dense Hessian's",
              r.pattern_gradients == 1 + (1 + 2 * 17));
  expect_true("the fallback gives the dense pattern's result",
              r.q_hat == d.q_hat && r.values == d.values);
}

void test_saddle_repairs() {
  const auto m = model(Saddles{1}, 2);
  stanli::laplace::Options abs_o, dense_o, clip_o;
  dense_o.repair = stanli::laplace::Repair::abs_dense;
  clip_o.repair = stanli::laplace::Repair::clip;
  clip_o.clip = 1e-3;
  const auto a = build(m, VectorXd::Zero(2), {1}, abs_o, nullptr);
  const auto d = build(m, VectorXd::Zero(2), {1}, dense_o, nullptr);
  const auto c = build(m, VectorXd::Zero(2), {1}, clip_o, nullptr);
  expect_true("abs repairs one", a.n_clipped == 1 && d.n_clipped == 1);
  expect_true("abs and abs_dense agree",
              max_abs(a.precision - d.precision) <= 1e-8);
  Eigen::SelfAdjointEigenSolver<MatrixXd> ea(a.precision), ec(c.precision);
  expect_true("abs keeps the scale of the negative direction",
              std::fabs(ea.eigenvalues()[0] - std::fabs(a.min_eigenvalue)) <=
                  1e-9 * ea.eigenvalues().maxCoeff());
  expect_true(
      "clip raises to the floor",
      ec.eigenvalues()[0] >= 1e-3 * ec.eigenvalues().maxCoeff() * (1 - 1e-9));
  expect_true("the abs factor implies the repaired precision",
              max_abs(implied_precision(a) - a.precision) <= 1e-9);
  expect_true("the clip factor implies the repaired precision",
              max_abs(implied_precision(c) - c.precision) <= 1e-9);
  const auto mentions = [](const stanli::laplace::Result& r, const char* s) {
    for (const auto& w : r.warnings)
      if (w.find(s) != std::string::npos) return true;
    return false;
  };
  expect_true("abs warns", mentions(a, "replaced by absolute values"));
  expect_true("clip warns", mentions(c, "clipped"));
}

// Fourteen saddles take the dense eigensolver (n <= 64); three saddles among
// 83 coordinates take the Lanczos search.
void test_many_saddles_lanczos_repair_matches_dense() {
  for (const Saddles& sad : {Saddles{14}, Saddles{3, 80, 0.1, 0.2}}) {
    const int n = sad.J + sad.K;
    const auto m = model(sad, n);
    stanli::laplace::Options abs_o, dense_o;
    dense_o.repair = stanli::laplace::Repair::abs_dense;
    const auto a = build(m, VectorXd::Zero(n), range(sad.J, n), abs_o, nullptr);
    const auto d =
        build(m, VectorXd::Zero(n), range(sad.J, n), dense_o, nullptr);
    const std::string what = "n=" + std::to_string(n) + ": ";
    expect_true(what + "every saddle is repaired",
                a.n_clipped == sad.J && d.n_clipped == sad.J);
    expect_true(
        what + "the low-rank repair matches the dense one",
        max_abs(a.precision - d.precision) <= 1e-6 * max_abs(d.precision));
    expect_true(what + "same smallest eigenvalue",
                std::fabs(a.min_eigenvalue - d.min_eigenvalue) <= 1e-6);
    expect_true(what + "the factor implies the repaired precision",
                max_abs(implied_precision(a) - a.precision) <=
                    1e-8 * max_abs(a.precision));
    expect_true(what + "low rank carries the repair", a.rank == sad.J);
  }
}

void test_all_latent_has_no_hyperparameters() {
  const auto m = model(Saddles{1}, 2);
  stanli::laplace::Options o;
  const auto r = build(m, VectorXd::Zero(2), {0, 1}, o, nullptr);
  expect_true("no theta", r.theta_hat.size() == 0 && r.outer_iterations == 0);
  expect_true("n", r.n == 2);
}

void test_bad_arguments_are_refused() {
  const auto m = model(Saddles{1}, 2);
  stanli::laplace::Options o;
  const auto refused = [&](const std::vector<int>& latent, const char* match) {
    try {
      build(m, VectorXd::Zero(2), latent, o, nullptr);
    } catch (const std::invalid_argument& e) {
      expect_true(std::string("message mentions ") + match + ": " + e.what(),
                  std::string(e.what()).find(match) != std::string::npos);
      return;
    }
    expect_true(std::string("refused: ") + match, false);
  };
  refused({}, "latent");
  refused({2}, "latent");
  refused({1, 0}, "latent");
}

void test_lowrank_indefinite_small_pivot_stays_accurate() {
  MatrixXd q(3, 3);
  q << 1e-8, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0;
  VectorXd u(3);
  u << 1.2, -1.5, 0.5;
  const Csc c = lower_csc(q);
  const auto f = stanli::sparse_ldlt(3, c.col_ptr.data(), c.row_idx.data(),
                                     c.values.data(), nullptr);
  const auto r = stanli::sparse_lowrank(f, 1, u.data());
  const Eigen::LLT<MatrixXd> llt(q + u * u.transpose());
  const MatrixXd lt = llt.matrixL();
  for (int j = 0; j < 3; ++j)
    expect_true("indefinite lowrank pivot " + std::to_string(j) + " accurate",
                std::fabs(r.c[(size_t)j] - lt(j, j)) <= 1e-7 * lt(j, j));
}

void test_probe_pattern_catches_eval_error_and_qhat_reprobe() {
  stanli::laplace::Gradient bad([](const VectorXd&, VectorXd&) -> double {
    throw stanli::laplace::EvalError("domain rejection");
  });
  const auto p =
      stanli::laplace::probe_pattern(bad, VectorXd::Zero(2), {0, 1}, 1e-6, 1);
  expect_true("probe_pattern catches EvalError", !p.has_value());

  // Off-diagonal coupling H_{01} = u0 * u1 vanishes at q_start = (0, 0) but
  // is nonzero at the mode (1, 1): whiten must catch it via r.q_hat check.
  stanli::laplace::Gradient coupled(
      [](const VectorXd& q, VectorXd& g) -> double {
        const double x = q[0], y = q[1];
        // log p(x, y) = -0.5*((x-1)^2 + (y-1)^2) - 0.25*(x*y)^2
        g.resize(2);
        g[0] = -(x - 1.0) - 0.5 * x * y * y;
        g[1] = -(y - 1.0) - 0.5 * y * x * x;
        return -0.5 * ((x - 1.0) * (x - 1.0) + (y - 1.0) * (y - 1.0)) -
               0.25 * (x * y) * (x * y);
      });
  const auto dense_h = [](const VectorXd& q) {
    const double x = q[0], y = q[1];
    MatrixXd h(2, 2);
    h(0, 0) = -1.0 - 0.5 * y * y;
    h(1, 1) = -1.0 - 0.5 * x * x;
    h(0, 1) = h(1, 0) = -x * y;
    return h;
  };
  stanli::laplace::Options o;
  o.keep_precision = true;
  const auto r =
      stanli::laplace::whiten(coupled, dense_h, VectorXd::Zero(2), {0, 1}, o);
  const double want_q01 = r.q_hat[0] * r.q_hat[1];
  expect_true("whiten catches off-diagonal emerging at mode",
              want_q01 > 0.1 &&
                  std::fabs(r.precision(0, 1) - want_q01) <= 1e-4 * want_q01);
}

void test_iteration_limit_warnings() {
  const auto h = hierarchical(12, 10, 5);
  const auto m = model(h, 15);
  const auto iu = range(2, 14);
  const auto mentions = [](const stanli::laplace::Result& r, const char* s) {
    for (const auto& w : r.warnings)
      if (w.find(s) != std::string::npos) return true;
    return false;
  };

  stanli::laplace::Options o;
  const auto converged = build(m, VectorXd::Zero(15), iu, o, nullptr);
  expect_true(
      "converged mode search emits no iteration-limit warning",
      !mentions(converged, "max_outer") && !mentions(converged, "inner_iter"));

  o.max_outer = 1;
  const auto hit_outer = build(m, VectorXd::Zero(15), iu, o, nullptr);
  expect_true("max_outer=1 warns naming max_outer and diag_e",
              mentions(hit_outer, "max_outer") &&
                  mentions(hit_outer, "diag_e") &&
                  !mentions(hit_outer, "inner_iter"));

  stanli::laplace::Options o_inner;
  o_inner.max_outer = 0;
  o_inner.inner_iter = 1;
  const auto hit_inner = build(m, VectorXd::Zero(15), iu, o_inner, nullptr);
  expect_true("inner_iter=1 warns naming inner_iter and diag_e",
              mentions(hit_inner, "inner_iter") &&
                  mentions(hit_inner, "diag_e") &&
                  !mentions(hit_inner, "max_outer"));

  // Regression: an earlier inner solve during the outer search hits inner_iter,
  // while the final warm-started inner solve converges. The warning must still
  // be emitted (and at most once).
  VectorXd far_start = VectorXd::Zero(15);
  for (int idx : iu) far_start[idx] = 25.0;
  stanli::laplace::Options o_early;
  o_early.max_outer = 20;
  o_early.inner_iter = 2;
  const auto early_hit = build(m, far_start, iu, o_early, nullptr);
  int inner_warn_count = 0;
  for (const auto& w : early_hit.warnings)
    if (w.find("inner_iter") != std::string::npos) ++inner_warn_count;
  expect_true(
      "earlier inner-limit hit warns once even if final solve converges",
      inner_warn_count == 1);
  // Confirm the final warm-started point itself converges within inner_iter=2.
  stanli::laplace::Options o_final_check;
  o_final_check.max_outer = 0;
  o_final_check.inner_iter = 2;
  const auto final_check =
      build(m, early_hit.q_hat, iu, o_final_check, nullptr);
  expect_true("final warm-started inner solve converges without warning",
              !mentions(final_check, "inner_iter"));

  // Boundary convergence on the final allowed outer iteration:
  // 1) Relative-objective convergence (hierarchical model converges via
  //    TERM_RELF or TERM_ABSGRAD; test exact boundary k vs k - 1).
  if (converged.outer_iterations >= 2) {
    stanli::laplace::Options o_exact;
    o_exact.max_outer = (int)converged.outer_iterations;
    const auto exact = build(m, VectorXd::Zero(15), iu, o_exact, nullptr);
    expect_true("exact-boundary outer convergence emits no max_outer warning",
                !mentions(exact, "max_outer"));

    stanli::laplace::Options o_short;
    o_short.max_outer = (int)converged.outer_iterations - 1;
    const auto one_short = build(m, VectorXd::Zero(15), iu, o_short, nullptr);
    expect_true("one-short outer limit emits max_outer warning",
                mentions(one_short, "max_outer"));
  }

  // 2) Explicit absolute-gradient convergence on the final allowed step:
  //    quadratic in theta (index 0) and latent u (index 1) converges by
  //    TERM_ABSGRAD. Test exact boundary k vs k - 1.
  stanli::laplace::Gradient quad([](const VectorXd& q, VectorXd& g) -> double {
    const double t = q[0], u = q[1];
    g.resize(2);
    g[0] = -(t - 2.0);
    g[1] = -(u - 1.0);
    return -0.5 * ((t - 2.0) * (t - 2.0) + (u - 1.0) * (u - 1.0));
  });
  const auto quad_h = [](const VectorXd&) {
    return MatrixXd(-MatrixXd::Identity(2, 2));
  };
  stanli::laplace::Options o_abs_full;
  const auto abs_full =
      stanli::laplace::whiten(quad, quad_h, VectorXd::Zero(2), {1}, o_abs_full);
  expect_true(
      "quad converges by abs-grad",
      abs_full.outer_iterations >= 1 &&
          abs_full.outer_message.find("gradient norm") != std::string::npos);
  stanli::laplace::Options o_abs_exact;
  o_abs_exact.max_outer = (int)abs_full.outer_iterations;
  const auto abs_exact = stanli::laplace::whiten(
      quad, quad_h, VectorXd::Zero(2), {1}, o_abs_exact);
  expect_true("final-step abs-grad convergence emits no max_outer warning",
              abs_exact.outer_iterations == abs_full.outer_iterations &&
                  !mentions(abs_exact, "max_outer"));
  if (abs_full.outer_iterations >= 2) {
    stanli::laplace::Options o_abs_short;
    o_abs_short.max_outer = (int)abs_full.outer_iterations - 1;
    const auto abs_short = stanli::laplace::whiten(
        quad, quad_h, VectorXd::Zero(2), {1}, o_abs_short);
    expect_true("one-short before abs-grad convergence warns",
                mentions(abs_short, "max_outer"));
  }

  // 3) Explicit relative-objective convergence on the final allowed step:
  //    a -1e6 offset makes rel_obj_decrease < 1e-10 while |grad| > 1e-5 so
  //    L-BFGS stops via TERM_RELF. Test exact boundary k vs k - 1.
  stanli::laplace::Gradient rel_model(
      [](const VectorXd& q, VectorXd& g) -> double {
        const double t = q[0], u = q[1];
        const double d = t - 2.0;
        g.resize(2);
        g[0] = -d - 0.4 * d * d * d;
        g[1] = -u;
        return -1e6 - 0.5 * d * d - 0.1 * d * d * d * d - 0.5 * u * u;
      });
  const auto rel_h = [](const VectorXd& q) {
    const double d = q[0] - 2.0;
    MatrixXd hh = MatrixXd::Zero(2, 2);
    hh(0, 0) = -1.0 - 1.2 * d * d;
    hh(1, 1) = -1.0;
    return hh;
  };
  stanli::laplace::Options o_rel_full;
  const auto rel_full = stanli::laplace::whiten(
      rel_model, rel_h, VectorXd::Zero(2), {1}, o_rel_full);
  expect_true(
      "rel_model converges by relative objective change",
      rel_full.outer_iterations >= 1 &&
          rel_full.outer_message.find("relative change") != std::string::npos);
  stanli::laplace::Options o_rel_exact;
  o_rel_exact.max_outer = (int)rel_full.outer_iterations;
  const auto rel_exact = stanli::laplace::whiten(
      rel_model, rel_h, VectorXd::Zero(2), {1}, o_rel_exact);
  expect_true(
      "final-step rel-obj convergence emits no max_outer warning",
      rel_exact.outer_iterations == rel_full.outer_iterations &&
          !mentions(rel_exact, "max_outer") &&
          rel_exact.outer_message.find("relative change") != std::string::npos);
  if (rel_full.outer_iterations >= 2) {
    stanli::laplace::Options o_rel_short;
    o_rel_short.max_outer = (int)rel_full.outer_iterations - 1;
    const auto rel_short = stanli::laplace::whiten(
        rel_model, rel_h, VectorXd::Zero(2), {1}, o_rel_short);
    expect_true("one-short before rel-obj convergence warns",
                mentions(rel_short, "max_outer"));
  }
}

void test_pathfinder_start_draws() {
  // max(1000, min(20 n, 20000, 25000000 / n)), checked at each boundary.
  const std::vector<std::pair<int64_t, int>> cases = {
      {-3, 1000},     {0, 1000},     {1, 1000},     {49, 1000},
      {50, 1000},     {51, 1020},    {999, 19980},  {1000, 20000},
      {1250, 20000},  {1251, 19984}, {25000, 1000}, {25001, 1000},
      {1000000, 1000}};
  for (const auto& [n, want] : cases) {
    const int got = stanli::laplace::pathfinder_start_draws(n);
    expect_true("pathfinder_start_draws(" + std::to_string(n) + ") = " +
                    std::to_string(got) + ", want " + std::to_string(want),
                got == want);
  }
}

void test_finite_draw_mean() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // Whole-row filtering: rows with NaN, +Inf, or -Inf in any column are
  // excluded completely (including their finite coordinates).
  const std::vector<std::vector<double>> draws = {
      {1.0, 10.0}, {nan, 999.0}, {3.0, 20.0}, {500.0, inf}, {-inf, 0.0},
  };
  double mean[2] = {0.0, 0.0};
  const int64_t n_finite = stanli::finite_draw_mean(draws, 2, mean);
  expect_true("finite_draw_mean counts only fully finite rows", n_finite == 2);
  expect_true("finite_draw_mean excludes partial non-finite rows",
              mean[0] == 2.0 && mean[1] == 15.0);

  // All non-finite rows -> returns 0 and leaves mean untouched.
  const std::vector<std::vector<double>> bad_draws = {
      {nan, 1.0}, {1.0, inf}, {-inf, nan}};
  mean[0] = -42.0;
  mean[1] = -42.0;
  expect_true("finite_draw_mean returns 0 when no finite rows exist",
              stanli::finite_draw_mean(bad_draws, 2, mean) == 0);
  expect_true("finite_draw_mean leaves mean_out untouched on 0 finite rows",
              mean[0] == -42.0 && mean[1] == -42.0);

  // Zero-dimensional rows with null buffer.
  const std::vector<std::vector<double>> zero_dim = {{}, {}};
  expect_true("finite_draw_mean handles n=0 with null mean_out",
              stanli::finite_draw_mean(zero_dim, 0, nullptr) == 2);

  // Wrong row size throws.
  bool threw = false;
  try {
    stanli::finite_draw_mean({{1.0}}, 2, mean);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  expect_true("finite_draw_mean throws on mismatched draw size", threw);
}

void test_p2a_laplace_marginal_core() {
  using namespace stanli::laplace_marginal;

  // 1. Intentional Solver-2 posterior covariance fix vs Stan Math
  // laplace_base_rng.hpp:59 (scalar K=2, W=3 => A = 2/7, NOT -22/7).
  {
    Eigen::MatrixXd K(1, 1);
    K(0, 0) = 2.0;
    ModeEstimate est;
    est.solver_used = 2;
    est.K_root = Eigen::MatrixXd::Constant(1, 1, std::sqrt(2.0));
    est.L = Eigen::MatrixXd::Constant(1, 1, std::sqrt(7.0));
    est.W_r = Eigen::SparseMatrix<double>(1, 1);
    est.W_r.insert(0, 0) = 3.0;
    est.W_r.makeCompressed();
    const Eigen::MatrixXd A = posterior_covariance(K, est);
    expect_true("solver 2 posterior_covariance exact (2/7, not -22/7)",
                std::fabs(A(0, 0) - 2.0 / 7.0) < 1e-13);
  }

  // 2. Option validation: explicit empty theta_0 rejected;
  //    max_steps_line_search == 0 accepted; theta_size < block_size rejected.
  struct SimpleLik final : LikelihoodPrimal, LikelihoodContractions {
    Eigen::VectorXd y;
    Eigen::VectorXd mean;
    explicit SimpleLik(Eigen::VectorXd yy, Eigen::VectorXd mm)
        : y(std::move(yy)), mean(std::move(mm)) {}
    double value_and_grad(const Eigen::VectorXd& th,
                          Eigen::VectorXd& g) override {
      g.resize(th.size());
      double ll = 0.0;
      for (Eigen::Index i = 0; i < th.size(); ++i) {
        const double u = th[i] + mean[i];
        const double mu = std::exp(u);
        ll += y[i] * u - mu - std::lgamma(y[i] + 1.0);
        g[i] = y[i] - mu;
      }
      return ll;
    }
    void neg_hessian_diag(const Eigen::VectorXd& th,
                          Eigen::VectorXd& W) override {
      W.resize(th.size());
      for (Eigen::Index i = 0; i < th.size(); ++i)
        W[i] = std::exp(th[i] + mean[i]);
    }
    void neg_hessian_blocks(const Eigen::VectorXd& th, int,
                            Eigen::SparseMatrix<double>& W) override {
      Eigen::VectorXd wd;
      neg_hessian_diag(th, wd);
      W.resize(th.size(), th.size());
      for (Eigen::Index i = 0; i < th.size(); ++i) W.insert(i, i) = wd[i];
      W.makeCompressed();
    }
    void contract_s2_and_arg_hess(const Eigen::VectorXd& th,
                                  const Eigen::MatrixXd& A, int, double out_adj,
                                  Eigen::VectorXd& s2,
                                  double* arg_adj_out) override {
      s2.resize(th.size());
      for (Eigen::Index i = 0; i < th.size(); ++i) {
        const double mu = std::exp(th[i] + mean[i]);
        s2[i] = -0.5 * A(i, i) * mu;
        if (arg_adj_out) arg_adj_out[i] += out_adj * s2[i];
      }
    }
    void contract_arg_direct_and_implicit(const Eigen::VectorXd& th,
                                          const Eigen::VectorXd& v,
                                          double out_adj,
                                          double* arg_adj_out) override {
      if (!arg_adj_out) return;
      for (Eigen::Index i = 0; i < th.size(); ++i) {
        const double mu = std::exp(th[i] + mean[i]);
        arg_adj_out[i] += out_adj * ((y[i] - mu) - mu * v[i]);
      }
    }
  };
  struct ConstCov final : CovarianceProvider {
    Eigen::MatrixXd K;
    Eigen::MatrixXd K_adj;
    explicit ConstCov(Eigen::MatrixXd k) : K(std::move(k)) {}
    void eval(Eigen::MatrixXd& out) override { out = K; }
    void vjp(const Eigen::MatrixXd& ka) override { K_adj = ka; }
  };

  Eigen::MatrixXd K(2, 2);
  K << 1.5, 0.4, 0.4, 1.2;
  SimpleLik lik((Eigen::VectorXd(2) << 2.0, 5.0).finished(),
                (Eigen::VectorXd(2) << -0.3, 0.2).finished());

  // Empty explicit theta_0 must throw.
  {
    Options bad;
    bad.has_init_theta = true;
    bad.theta_0.resize(0);
    bool threw = false;
    try {
      (void)find_mode(K, lik, bad);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("laplace_marginal rejects explicit empty theta_0", threw);
  }
  // Factor cache must not recompute the Hessian at an unchanged theta.
  {
    struct CountingLik final : LikelihoodPrimal {
      SimpleLik inner;
      int hess_calls = 0;
      std::vector<Eigen::VectorXd> hess_thetas;
      CountingLik(Eigen::VectorXd yy, Eigen::VectorXd mm)
          : inner(std::move(yy), std::move(mm)) {}
      double value_and_grad(const Eigen::VectorXd& th,
                            Eigen::VectorXd& g) override {
        return inner.value_and_grad(th, g);
      }
      void neg_hessian_diag(const Eigen::VectorXd& th,
                            Eigen::VectorXd& W) override {
        ++hess_calls;
        hess_thetas.push_back(th);
        inner.neg_hessian_diag(th, W);
      }
      void neg_hessian_blocks(const Eigen::VectorXd& th, int bs,
                              Eigen::SparseMatrix<double>& W) override {
        ++hess_calls;
        hess_thetas.push_back(th);
        inner.neg_hessian_blocks(th, bs, W);
      }
    };
    auto check_no_dup_hess = [&](const std::string& label, int solver,
                                 int max_ls, double tol) {
      CountingLik clik((Eigen::VectorXd(2) << 2.0, 5.0).finished(),
                       (Eigen::VectorXd(2) << -0.3, 0.2).finished());
      Options opts;
      opts.solver = solver;
      opts.tolerance = tol;
      opts.max_steps_line_search = max_ls;
      const ModeEstimate est = find_mode(K, clik, opts);
      int dup_count = 0;
      for (size_t i = 1; i < clik.hess_thetas.size(); ++i) {
        if (clik.hess_thetas[i] == clik.hess_thetas[i - 1]) ++dup_count;
      }
      Eigen::VectorXd W_end;
      clik.inner.neg_hessian_diag(est.theta, W_end);
      const Eigen::MatrixXd A_ref =
          (K.inverse() + Eigen::MatrixXd(W_end.asDiagonal())).inverse();
      const Eigen::MatrixXd A_got = posterior_covariance(K, est);
      expect_true(label +
                      " converged with no duplicate consecutive Hessian and "
                      "valid final factor",
                  est.converged && clik.hess_calls > 0 && dup_count == 0 &&
                      !clik.hess_thetas.empty() &&
                      clik.hess_thetas.back() == est.theta &&
                      (A_got - A_ref).cwiseAbs().maxCoeff() < 1e-12);
    };
    check_no_dup_hess("laplace_marginal solver1 ls=0", 1, 0, 1e-12);
    check_no_dup_hess("laplace_marginal solver2 ls=1000", 2, 1000, 1e-12);
    check_no_dup_hess("laplace_marginal solver2 tight fixed point", 2, 1000,
                      1e-14);
    // Reject the final Newton polish step by throwing on the polish trial call;
    // the returned factor must reuse the already-built polish Hessian.
    {
      struct FailPolishLik final : LikelihoodPrimal {
        SimpleLik inner;
        int hess_calls = 0;
        int val_calls = 0;
        int rejected_calls = 0;
        bool fail_next_val = false;
        std::vector<Eigen::VectorXd> hess_thetas;
        FailPolishLik(Eigen::VectorXd yy, Eigen::VectorXd mm)
            : inner(std::move(yy), std::move(mm)) {}
        double value_and_grad(const Eigen::VectorXd& th,
                              Eigen::VectorXd& g) override {
          ++val_calls;
          if (fail_next_val) {
            fail_next_val = false;
            ++rejected_calls;
            throw std::domain_error("reject polish");
          }
          return inner.value_and_grad(th, g);
        }
        void neg_hessian_diag(const Eigen::VectorXd& th,
                              Eigen::VectorXd& W) override {
          ++hess_calls;
          hess_thetas.push_back(th);
          // At the nearly converged mode, trigger rejection on the polish eval.
          if (hess_calls == 6) fail_next_val = true;
          inner.neg_hessian_diag(th, W);
        }
        void neg_hessian_blocks(const Eigen::VectorXd& th, int bs,
                                Eigen::SparseMatrix<double>& W) override {
          ++hess_calls;
          hess_thetas.push_back(th);
          inner.neg_hessian_blocks(th, bs, W);
        }
      };
      FailPolishLik flik((Eigen::VectorXd(2) << 2.0, 5.0).finished(),
                         (Eigen::VectorXd(2) << -0.3, 0.2).finished());
      Options opts;
      opts.solver = 2;
      opts.tolerance = 1e-8;
      opts.max_steps_line_search = 0;
      const ModeEstimate est = find_mode(K, flik, opts);
      int dup_count = 0;
      for (size_t i = 1; i < flik.hess_thetas.size(); ++i) {
        if (flik.hess_thetas[i] == flik.hess_thetas[i - 1]) ++dup_count;
      }
      expect_true("laplace_marginal rejected polish reuses cached factor",
                  est.converged && flik.rejected_calls == 1 && dup_count == 0 &&
                      !flik.hess_thetas.empty() &&
                      flik.hess_thetas.back() == est.theta);
    }
  }
  // K.rows() < hessian_block_size must throw.
  {
    Options bad;
    bad.hessian_block_size = 3;
    bool threw = false;
    try {
      (void)find_mode(K, lik, bad);
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("laplace_marginal rejects dim < hessian_block_size", threw);
  }

  // 3. All 3 solvers agree on lmd, posterior covariance, mean grad, and K grad
  //    (plus central FD check on mean and K, and max_steps_line_search = 0).
  std::vector<double> lmds;
  std::vector<Eigen::MatrixXd> As;
  for (int solver : {1, 2, 3}) {
    Options opts;
    opts.solver = solver;
    opts.tolerance = 1e-12;
    opts.max_steps_line_search = (solver == 1) ? 0 : 1000;
    ConstCov cov(K);
    Eigen::VectorXd g_mean = Eigen::VectorXd::Zero(2);
    ModeEstimate est;
    const double lmd = laplace_marginal_value_and_grad(
        cov, lik, &lik, opts, 1.0, g_mean.data(), &est);
    lmds.push_back(lmd);
    As.push_back(posterior_covariance(K, est));
    expect_true("laplace_marginal solver_used matches requested",
                est.solver_used == solver);

    const double eps = 1e-6;
    for (int i = 0; i < 2; ++i) {
      Eigen::VectorXd mp = lik.mean, mm = lik.mean;
      mp[i] += eps;
      mm[i] -= eps;
      SimpleLik lp(lik.y, mp), lm(lik.y, mm);
      const double fd =
          (find_mode(K, lp, opts).lmd - find_mode(K, lm, opts).lmd) /
          (2.0 * eps);
      expect_true("laplace_marginal mean grad matches FD",
                  std::fabs(g_mean[i] - fd) < 1e-6);
    }
    // Check symmetric K perturbation for K_adj.
    for (int r = 0; r < 2; ++r) {
      for (int c = r; c < 2; ++c) {
        Eigen::MatrixXd Kp = K, Km = K;
        Kp(r, c) += eps;
        Km(r, c) -= eps;
        if (r != c) {
          Kp(c, r) += eps;
          Km(c, r) -= eps;
        }
        const double fd =
            (find_mode(Kp, lik, opts).lmd - find_mode(Km, lik, opts).lmd) /
            (2.0 * eps);
        const double got =
            (r == c) ? cov.K_adj(r, c) : (cov.K_adj(r, c) + cov.K_adj(c, r));
        expect_true("laplace_marginal K grad matches FD",
                    std::fabs(got - fd) < 1e-6);
      }
    }
  }
  for (int i = 1; i < 3; ++i) {
    expect_true("solvers 1/2/3 agree on lmd",
                std::fabs(lmds[i] - lmds[0]) < 1e-10);
    expect_true("solvers 1/2/3 agree on posterior_covariance",
                (As[i] - As[0]).norm() < 1e-9);
  }

  // 4. max_steps_line_search == 0 preserves finite-eval backoff on overflow
  //    (Poisson K=[1], y=[2000], mean=[0], theta_0=[0]).
  {
    struct PoisLik final : LikelihoodPrimal {
      double y = 2000.0;
      double value_and_grad(const Eigen::VectorXd& theta,
                            Eigen::VectorXd& g_theta) override {
        const double u = theta[0];
        const double mu = std::exp(u);
        g_theta.resize(1);
        g_theta[0] = y - mu;
        return y * u - mu - std::lgamma(y + 1.0);
      }
      void neg_hessian_diag(const Eigen::VectorXd& theta,
                            Eigen::VectorXd& W_diag) override {
        W_diag.resize(1);
        W_diag[0] = std::exp(theta[0]);
      }
      void neg_hessian_blocks(const Eigen::VectorXd& theta, int,
                              Eigen::SparseMatrix<double>& W_block) override {
        W_block.resize(1, 1);
        W_block.insert(0, 0) = std::exp(theta[0]);
        W_block.makeCompressed();
      }
    } plik;
    Eigen::MatrixXd K1(1, 1);
    K1(0, 0) = 1.0;
    Options o0, o_ls;
    o0.has_init_theta = true;
    o0.theta_0 = Eigen::VectorXd::Zero(1);
    o0.tolerance = 1e-10;
    o0.max_steps_line_search = 0;
    o_ls = o0;
    o_ls.max_steps_line_search = 1000;
    const ModeEstimate e0 = find_mode(K1, plik, o0);
    const ModeEstimate els = find_mode(K1, plik, o_ls);
    expect_true("max_steps_line_search=0 backs off on overflowing proposal",
                std::isfinite(e0.lmd) && std::fabs(e0.lmd - els.lmd) < 1e-8);
  }

  // 5. Solver 3 LU handles SPD inputs whose partial pivoting produces negative
  //    U diagonal entries (K=[[1,2],[2,5]], W=diag(10,1), det(B)=26).
  {
    struct QuadLik final : LikelihoodPrimal {
      Eigen::Vector2d w{10.0, 1.0};
      double value_and_grad(const Eigen::VectorXd& theta,
                            Eigen::VectorXd& g_theta) override {
        g_theta = -w.cwiseProduct(theta);
        return -0.5 * theta.dot(w.cwiseProduct(theta));
      }
      void neg_hessian_diag(const Eigen::VectorXd&,
                            Eigen::VectorXd& W_diag) override {
        W_diag = w;
      }
      void neg_hessian_blocks(const Eigen::VectorXd&, int,
                              Eigen::SparseMatrix<double>& W_block) override {
        W_block.resize(2, 2);
        W_block.insert(0, 0) = w[0];
        W_block.insert(1, 1) = w[1];
        W_block.makeCompressed();
      }
    } qlik;
    Eigen::Matrix2d Kp;
    Kp << 1.0, 2.0, 2.0, 5.0;
    Options o1, o3;
    o1.solver = 1;
    o1.tolerance = 1e-12;
    o3 = o1;
    o3.solver = 3;
    const ModeEstimate e1 = find_mode(Kp, qlik, o1);
    const ModeEstimate e3 = find_mode(Kp, qlik, o3);
    const double want = -0.5 * std::log(26.0);
    expect_true("solver 3 LU pivoting gives log|det(B)| for SPD matrix",
                std::isfinite(e3.lmd) && std::fabs(e3.lmd - want) < 1e-12 &&
                    std::fabs(e3.lmd - e1.lmd) < 1e-12);
  }
}

void test_p2b_tangent_ir() {
  using namespace stanli::ir;

  // 1. Scalar + container + control-flow op matrix: verify JVP and 2nd-order
  //    tangent IR (RoFoF) against central finite differences.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::vec(3), true, true);
    const ValueId x0 = b.extract(x, {b.constant_i32(0)});
    const ValueId x1 = b.extract(x, {b.constant_i32(1)});
    const ValueId x2 = b.extract(x, {b.constant_i32(2)});
    // Unary + Binary + Ternary(Fma) + Select + If + For + Reduce(Sum)
    const ValueId u =
        b.unary(UnaryOp::Log1pExp,
                b.fma(x0, x1,
                      b.unary(UnaryOp::Sin,
                              b.binary(BinaryOp::Mul, x2, b.constant(0.7)))));
    const ValueId sel =
        b.select(b.cmp(CmpOp::Gt, x0, b.constant(0.0)),
                 b.unary(UnaryOp::Exp, x0), b.unary(UnaryOp::Square, x0));
    const ValueId br = b.if_else(
        b.cmp(CmpOp::Gt, x1, b.constant(0.0)),
        [&]() -> std::vector<ValueId> {
          return {b.binary(BinaryOp::Mul, x1, x1)};
        },
        [&]() -> std::vector<ValueId> {
          return {b.unary(UnaryOp::Cosh, x1)};
        })[0];
    const ValueId loop_sum = b.for_loop(
        b.constant_i32(1), b.constant_i32(3), {b.constant(0.0)},
        [&](ValueId idx,
            const std::vector<ValueId>& car) -> std::vector<ValueId> {
          const ValueId e =
              b.extract(x, {b.binary(BinaryOp::ISub, idx, b.constant_i32(1))});
          return {b.binary(BinaryOp::Add, car[0], b.unary(UnaryOp::Tanh, e))};
        })[0];
    const ValueId red = b.reduce(ReduceOp::Sum, x);
    const ValueId dot =
        b.emit1(OpKind::DotRun, 0, {x, b.constant_i32(0), x, b.constant_i32(0)},
                Type::scalar(), 3);
    ValueId acc = b.binary(BinaryOp::Add, u, sel);
    acc = b.binary(BinaryOp::Add, acc, br);
    acc = b.binary(BinaryOp::Add, acc, loop_sum);
    acc = b.binary(BinaryOp::Add, acc,
                   b.binary(BinaryOp::Mul, b.constant(0.2), red));
    acc = b.binary(BinaryOp::Add, acc,
                   b.binary(BinaryOp::Mul, b.constant(0.3), dot));
    b.set_results({acc});

    TangentOptions to1;
    to1.active_params = {0};
    const TangentResult r1 = build_tangent_ir(*m, fn, to1);
    expect_true("build_tangent_ir JVP succeeds: " + r1.why, r1.ok);
    if (!r1.ok) return;

    TangentOptions to2;
    to2.active_params = {0};
    const TangentResult r2 = build_tangent_ir(*m, r1.fn_idx, to2);
    expect_true("build_tangent_ir 2nd-order RoFoF succeeds: " + r2.why, r2.ok);
    if (!r2.ok) return;

    auto eval_f = [](const double* xv) {
      const double a = xv[0], c = xv[1], d = xv[2];
      const double u_ = std::log1p(std::exp(a * c + std::sin(d * 0.7)));
      const double s_ = a > 0.0 ? std::exp(a) : a * a;
      const double b_ = c > 0.0 ? c * c : std::cosh(c);
      const double l_ = std::tanh(a) + std::tanh(c) + std::tanh(d);
      const double r_ = a + c + d;
      const double dt_ = a * a + c * c + d * d;
      return u_ + s_ + b_ + l_ + 0.2 * r_ + 0.3 * dt_;
    };

    auto prog1 =
        make_program(std::make_shared<Module>(*m), r1.fn_idx, true, false);
    prog1->kind = ProgramKind::Callback;
    prog1->ins = {LiveIn{"x", 3, true, true}, LiveIn{"v1", 3, false, false}};
    prog1->outs = {LiveOut{"d", 1}};
    StanLirRunner run1(prog1, false);
    const double xv[3] = {0.4, -0.3, 0.5};
    const double v1[3] = {1.1, -0.7, 0.9};
    const double v2[3] = {-0.6, 0.8, 1.2};
    double in1[6] = {xv[0], xv[1], xv[2], v1[0], v1[1], v1[2]};
    double jvp_val = 0.0;
    run1.callback_forward(in1, &jvp_val);
    const double eps = 1e-6;
    double xp[3], xm[3];
    for (int i = 0; i < 3; ++i) {
      xp[i] = xv[i] + eps * v1[i];
      xm[i] = xv[i] - eps * v1[i];
    }
    const double fd_jvp = (eval_f(xp) - eval_f(xm)) / (2.0 * eps);
    expect_true("build_tangent_ir JVP matches FD",
                std::fabs(jvp_val - fd_jvp) < 1e-7);

    auto prog2 =
        make_program(std::make_shared<Module>(*m), r2.fn_idx, true, false);
    prog2->kind = ProgramKind::Callback;
    prog2->ins = {LiveIn{"x", 3, true, true}, LiveIn{"v1", 3, false, false},
                  LiveIn{"v2", 3, false, false}};
    prog2->outs = {LiveOut{"h2", 1}};
    StanLirRunner run2(prog2, false);
    double in2[9] = {xv[0], xv[1], xv[2], v1[0], v1[1],
                     v1[2], v2[0], v2[1], v2[2]};
    double h2_val = 0.0;
    run2.callback_forward(in2, &h2_val);
    double g2[9] = {};
    const double seed = 1.0;
    run2.callback_backward(&seed, g2);

    auto eval_h2_via_rof = [&](const double* x0_) {
      double in_r[6] = {x0_[0], x0_[1], x0_[2], v1[0], v1[1], v1[2]};
      double out_r = 0.0;
      run1.callback_forward(in_r, &out_r);
      double g_r[6] = {};
      const double s1 = 1.0;
      run1.callback_backward(&s1, g_r);
      return g_r[0] * v2[0] + g_r[1] * v2[1] + g_r[2] * v2[2];
    };
    const double h2_ref = eval_h2_via_rof(xv);
    expect_true("build_tangent_ir 2nd-order H(v1,v2) matches RoF",
                std::fabs(h2_val - h2_ref) < 1e-11);
    const double eps_h = 1e-4;
    double xpp[3], xpm[3], xmp[3], xmm[3];
    for (int i = 0; i < 3; ++i) {
      xpp[i] = xv[i] + eps_h * v1[i] + eps_h * v2[i];
      xpm[i] = xv[i] + eps_h * v1[i] - eps_h * v2[i];
      xmp[i] = xv[i] - eps_h * v1[i] + eps_h * v2[i];
      xmm[i] = xv[i] - eps_h * v1[i] - eps_h * v2[i];
    }
    const double fd_h2 =
        (eval_f(xpp) - eval_f(xpm) - eval_f(xmp) + eval_f(xmm)) /
        (4.0 * eps_h * eps_h);
    expect_true("build_tangent_ir 2nd-order H(v1,v2) matches FD got=" +
                    std::to_string(h2_val) + " ref=" + std::to_string(h2_ref) +
                    " fd=" + std::to_string(fd_h2),
                std::fabs(h2_val - fd_h2) < 1e-5);
    // Check RoFoF 3rd-order gradient wrt x against central FD of RoF H(v1,v2).
    const double eps3 = 1e-6;
    for (int i = 0; i < 3; ++i) {
      double qpp[3] = {xv[0], xv[1], xv[2]};
      double qmm[3] = {xv[0], xv[1], xv[2]};
      qpp[i] += eps3;
      qmm[i] -= eps3;
      const double fd_g3 =
          (eval_h2_via_rof(qpp) - eval_h2_via_rof(qmm)) / (2.0 * eps3);
      expect_true("build_tangent_ir RoFoF grad[" + std::to_string(i) +
                      "] got=" + std::to_string(g2[i]) +
                      " fd=" + std::to_string(fd_g3),
                  std::fabs(g2[i] - fd_g3) < 1e-6);
    }
  }

  // 2. Fail-closed checks for unsupported ops: TargetAdd, active Digamma.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    b.target_add(x);
    b.set_results({x});
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(m, fn, to);
    expect_true("build_tangent_ir fails closed on TargetAdd", !r.ok);
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    b.set_results({b.unary(UnaryOp::Digamma, x)});
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(m, fn, to);
    expect_true("build_tangent_ir fails closed on active Digamma", !r.ok);
  }

  // 3. P1 #1: Broadcast Add/Sub tangent keeps primal result shape
  //    sum(data_vec[4] + active_scalar) -> derivative 4, not 1.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId dvec = b.param(Type::vec(4), false, false);
    const ValueId s = b.param(Type::scalar(), true, true);
    const ValueId sum_add =
        b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Add, dvec, s));
    const ValueId sum_sub =
        b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Sub, dvec, s));
    b.set_results({b.binary(BinaryOp::Sub, sum_add, sum_sub)});
    TangentOptions to;
    to.active_params = {1};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("P1-1 broadcast Add/Sub JVP succeeds: " + r.why, r.ok);
    if (r.ok) {
      auto p = make_program(m, r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins = {LiveIn{"dvec", 4, false, false}, LiveIn{"s", 1, true, true},
                LiveIn{"ds", 1, false, false}};
      p->outs = {LiveOut{"dout", 1}};
      StanLirRunner runner(p, /*allow_native=*/false);
      const double ins[6] = {1.0, 2.0, 3.0, 4.0, 0.5, 1.0};
      double out = 0.0;
      runner.callback_forward(ins, &out);
      expect_true(
          "P1-1 sum(dvec+s)-sum(dvec-s) d/ds == 8 got=" + std::to_string(out),
          std::fabs(out - 8.0) < 1e-12);
    }
  }

  // 4. P1 #2: Nested loop 2-step carry swap (a, b) -> (b, x) inside enclosing
  //    If must propagate tangent through fixed-point activity probing.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId flag = b.cmp(CmpOp::Gt, x, b.constant(0.0));
    const ValueId out = b.if_else(
        flag,
        [&]() -> std::vector<ValueId> {
          auto res =
              b.for_loop(b.constant_i32(1), b.constant_i32(2),
                         {b.constant(0.0), b.constant(0.0)},
                         [&](ValueId /*idx*/, const std::vector<ValueId>& car)
                             -> std::vector<ValueId> { return {car[1], x}; });
          return {res[0]};
        },
        [&]() -> std::vector<ValueId> { return {b.constant(0.0)}; })[0];
    b.set_results({out});
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("P1-2 nested loop carry-swap JVP succeeds: " + r.why, r.ok);
    if (r.ok) {
      auto p = make_program(m, r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins = {LiveIn{"x", 1, true, true}, LiveIn{"dx", 1, false, false}};
      p->outs = {LiveOut{"dout", 1}};
      StanLirRunner runner(p, /*allow_native=*/false);
      const double ins[2] = {1.5, 1.0};
      double dout = 0.0;
      runner.callback_forward(ins, &dout);
      expect_true(
          "P1-2 nested loop carry-swap d/dx == 1 got=" + std::to_string(dout),
          std::fabs(dout - 1.0) < 1e-12);
    }
  }

  // 5. P1 #4: Pow zero-exponent guard at (a = 0, b = 0) yields 0, not NaN.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId a = b.param(Type::scalar(), true, true);
    const ValueId bb = b.param(Type::scalar(), true, true);
    b.set_results({b.binary(BinaryOp::Pow, a, bb)});
    TangentOptions to;
    to.active_params = {0, 1};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("P1-4 Pow(0,0) JVP succeeds: " + r.why, r.ok);
    if (r.ok) {
      auto p = make_program(m, r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins = {LiveIn{"a", 1, true, true}, LiveIn{"b", 1, true, true},
                LiveIn{"da", 1, false, false}, LiveIn{"db", 1, false, false}};
      p->outs = {LiveOut{"dout", 1}};
      StanLirRunner runner(p, /*allow_native=*/false);
      const double ins[4] = {0.0, 0.0, 1.0, 1.0};
      double dout = -1.0;
      runner.callback_forward(ins, &dout);
      expect_true("P1-4 Pow(0,0) d(a^b) == 0 (no 0*Inf NaN) got=" +
                      std::to_string(dout),
                  std::fabs(dout) < 1e-15);
    }
  }

  // 6. P1 #5: Active CallKernel with adjoint_mask == 0 MUST fail closed.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    KernelSite site;
    site.opcode = 1;
    site.adjoint_mask = 0;
    const uint32_t sid = static_cast<uint32_t>(m.sites.size());
    m.sites.push_back(site);
    const ValueId out =
        b.emit1(OpKind::CallKernel, 0, {x}, Type::scalar(), sid);
    b.set_results({out});
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(m, fn, to);
    expect_true("P1-5 active CallKernel with adjoint_mask=0 refused", !r.ok);
  }

  // 7. P2 #6: Fmax/Fmin tie-breaking (law), NaN routing, and both-NaN.
  {
    auto eval_fmax_t = [&](bool a_act, bool b_act, double a, double bb,
                           double da, double db) {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::Callback);
      const ValueId pa = b.param(Type::scalar(), a_act, a_act);
      const ValueId pb = b.param(Type::scalar(), b_act, b_act);
      b.set_results({b.binary(BinaryOp::Fmax, pa, pb)});
      TangentOptions to;
      if (a_act) to.active_params.push_back(0);
      if (b_act) to.active_params.push_back(1);
      const TangentResult r = build_tangent_ir(*m, fn, to);
      expect_true("P2-6 Fmax JVP ok: " + r.why, r.ok);
      auto p = make_program(m, r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins.push_back(LiveIn{"a", 1, a_act, a_act});
      p->ins.push_back(LiveIn{"b", 1, b_act, b_act});
      std::vector<double> ins{a, bb};
      if (a_act) {
        p->ins.push_back(LiveIn{"da", 1, false, false});
        ins.push_back(da);
      }
      if (b_act) {
        p->ins.push_back(LiveIn{"db", 1, false, false});
        ins.push_back(db);
      }
      p->outs = {LiveOut{"dout", 1}};
      StanLirRunner runner(p, /*allow_native=*/false);
      double dout = 0.0;
      runner.callback_forward(ins.data(), &dout);
      return dout;
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    expect_true(
        "P2-6 fmax(var,var) tie routes right",
        std::fabs(eval_fmax_t(true, true, 2.0, 2.0, 3.0, 7.0) - 7.0) < 1e-15);
    expect_true(
        "P2-6 fmax(var,double) tie routes left",
        std::fabs(eval_fmax_t(true, false, 2.0, 2.0, 3.0, 0.0) - 3.0) < 1e-15);
    expect_true(
        "P2-6 fmax(x,NaN) routes to x",
        std::fabs(eval_fmax_t(true, true, 2.0, nan, 3.0, 7.0) - 3.0) < 1e-15);
    expect_true("P2-6 fmax(NaN,NaN) returns NaN",
                std::isnan(eval_fmax_t(true, true, nan, nan, 3.0, 7.0)));
  }

  // 8. P2 #8: Print op is intentionally dropped during tangent sweeps.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    b.emit(OpKind::Print, 0, {x}, {});
    b.set_results({b.binary(BinaryOp::Mul, x, x)});
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("P2-8 Print dropped silently in tangent IR: " + r.why, r.ok);
  }

  // 9. R2 P1 #1: Broadcast Fmax/Fmin selects per-element rather than
  //    broadcasting element 0's decision. sum(fmax([0, 2], s)) at s=1 -> 1.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId v = b.param(Type::vec(2), false, false);
    const ValueId s = b.param(Type::scalar(), true, true);
    b.set_results({b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Fmax, v, s))});
    TangentOptions to;
    to.active_params = {1};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("R2 P1-1 broadcast Fmax JVP ok: " + r.why, r.ok);
    if (r.ok) {
      auto p = make_program(m, r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins = {LiveIn{"v", 2, false, false}, LiveIn{"s", 1, true, true},
                LiveIn{"ds", 1, false, false}};
      p->outs = {LiveOut{"dout", 1}};
      StanLirRunner runner(p, /*allow_native=*/false);
      const double ins[4] = {0.0, 2.0, 1.0, 1.0};
      double dout = -1.0;
      runner.callback_forward(ins, &dout);
      expect_true(
          "R2 P1-1 sum(fmax([0,2], s=1)) d/ds == 1 got=" + std::to_string(dout),
          std::fabs(dout - 1.0) < 1e-12);
    }
  }

  // 10. R2 P1 #2: Nested 0-iteration For loop inside enclosing If initialized
  //     with active x whose body yields constant must pass through d/dx == 1.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId flag = b.cmp(CmpOp::Gt, x, b.constant(0.0));
    const ValueId out = b.if_else(
        flag,
        [&]() -> std::vector<ValueId> {
          auto res = b.for_loop(
              b.constant_i32(1), b.constant_i32(0), {x},
              [&](ValueId /*idx*/, const std::vector<ValueId>& /*car*/)
                  -> std::vector<ValueId> { return {b.constant(0.0)}; });
          return {res[0]};
        },
        [&]() -> std::vector<ValueId> { return {b.constant(0.0)}; })[0];
    b.set_results({out});
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("R2 P1-2 0-iter nested For JVP ok: " + r.why, r.ok);
    if (r.ok) {
      auto p = make_program(m, r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins = {LiveIn{"x", 1, true, true}, LiveIn{"dx", 1, false, false}};
      p->outs = {LiveOut{"dout", 1}};
      StanLirRunner runner(p, /*allow_native=*/false);
      const double ins[2] = {1.5, 1.0};
      double dout = -1.0;
      runner.callback_forward(ins, &dout);
      expect_true(
          "R2 P1-2 0-iter nested For d/dx == 1 got=" + std::to_string(dout),
          std::fabs(dout - 1.0) < 1e-12);
    }
  }

  // 11. R2 P1 #3: Fma broadcasts sole active scalar 3rd operand to result
  //     shape: sum(fma(data_vec[4], 2.0, s)) -> d/ds == 4, not 1.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId v = b.param(Type::vec(4), false, false);
    const ValueId s = b.param(Type::scalar(), true, true);
    b.set_results({b.reduce(ReduceOp::Sum, b.fma(v, b.constant(2.0), s))});
    TangentOptions to;
    to.active_params = {1};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("R2 P1-3 broadcast Fma JVP ok: " + r.why, r.ok);
    if (r.ok) {
      auto p = make_program(m, r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins = {LiveIn{"v", 4, false, false}, LiveIn{"s", 1, true, true},
                LiveIn{"ds", 1, false, false}};
      p->outs = {LiveOut{"dout", 1}};
      StanLirRunner runner(p, /*allow_native=*/false);
      const double ins[6] = {1.0, 2.0, 3.0, 4.0, 0.5, 1.0};
      double dout = -1.0;
      runner.callback_forward(ins, &dout);
      expect_true(
          "R2 P1-3 sum(fma(v,2,s)) d/ds == 4 got=" + std::to_string(dout),
          std::fabs(dout - 4.0) < 1e-12);
    }
  }

  // 11. Inactive recursive CallUdf (e.g. void helper() { if (0) helper(); })
  //     clones through tangent IR on both interp and JIT; active CallUdf and
  //     effectful callees fail closed.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t helper_fn = b.begin_function(FunctionRole::Callback);
    m->functions[helper_fn].callable_udf = true;
    const ValueId cond = b.cmp(CmpOp::Ne, b.constant_i32(0), b.constant_i32(0));
    b.if_else(
        cond,
        [&]() -> std::vector<ValueId> {
          b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward),
                 {}, {}, helper_fn);
          return {};
        },
        [&]() -> std::vector<ValueId> { return {}; });
    b.set_results({});

    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward), {}, {},
           helper_fn);
    b.set_results({b.binary(BinaryOp::Mul, x, x)});
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("inactive recursive CallUdf JVP ok: " + r.why, r.ok);
    if (r.ok) {
      // Mirror stanlir_lower_mir.cpp: callable_udf callees need a companion
      // reverse-mode function before make_program(..., gradient=true) lowers
      // the caller to Core IR.
      AdOptions uopt;
      uopt.joint = false;
      uopt.run_cleanup = false;
      const AdResult uad = build_reverse_ad(*m, helper_fn, uopt);
      m->functions[uad.fwd_fn].callable_udf = true;
      m->functions[uad.fwd_fn].udf_bwd_fn = uad.bwd_fn;
      for (uint32_t oi = 0; oi < static_cast<uint32_t>(m->num_ops()); ++oi) {
        const Op& op = m->op(OpId{oi});
        if (op.kind == OpKind::CallUdf && op.aux == helper_fn)
          m->set_op_aux(OpId{oi}, uad.fwd_fn);
      }
      m->functions[helper_fn].callable_udf = false;
      auto p = make_program(m, r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins = {LiveIn{"x", 1, true, true}, LiveIn{"dx", 1, false, false}};
      p->outs = {LiveOut{"dout", 1}};
      for (bool allow_native : {false, true}) {
        StanLirRunner runner(p, allow_native);
        const double ins[2] = {3.0, 1.0};
        double dout = -1.0;
        runner.callback_forward(ins, &dout);
        expect_true(std::string("inactive CallUdf JVP (native=") +
                        (allow_native ? "1" : "0") +
                        ") d/dx==6 got=" + std::to_string(dout),
                    std::fabs(dout - 6.0) < 1e-12);
      }
    }
  }
  {
    // Active non-recursive CallUdf: f(x) = x * x => f'(x) = 2x, f''(x) = 2.
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t helper_fn = b.begin_function(FunctionRole::Callback);
    m->functions[helper_fn].callable_udf = true;
    const ValueId hp = b.param(Type::scalar(), true, true);
    b.set_results({b.binary(BinaryOp::Mul, hp, hp)});

    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId y =
        b.emit1(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward),
                {x}, Type::scalar(), helper_fn);
    b.set_results({y});
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("active CallUdf JVP ok: " + r.why, r.ok);
    if (r.ok) {
      auto p = make_program(m, r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins = {LiveIn{"x", 1, true, true}, LiveIn{"dx", 1, false, false}};
      p->outs = {LiveOut{"dout", 1}};
      for (bool allow_native : {false, true}) {
        StanLirRunner runner(p, allow_native);
        const double ins[2] = {3.5, 1.0};
        double dout = -1.0;
        runner.callback_forward(ins, &dout);
        expect_true(std::string("active CallUdf JVP (native=") +
                        (allow_native ? "1" : "0") +
                        ") d/dx==7 got=" + std::to_string(dout),
                    std::fabs(dout - 7.0) < 1e-12);
      }
    }
  }
  {
    // Second-order tangent (RoFoF): d^2/dx^2 (x^2) == 2.
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t helper_fn = b.begin_function(FunctionRole::Callback);
    m->functions[helper_fn].callable_udf = true;
    const ValueId hp = b.param(Type::scalar(), true, true);
    b.set_results({b.binary(BinaryOp::Mul, hp, hp)});

    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId y =
        b.emit1(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward),
                {x}, Type::scalar(), helper_fn);
    b.set_results({y});
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("active CallUdf 1st-order for RoFoF ok: " + r.why, r.ok);
    if (r.ok) {
      TangentOptions to2;
      to2.active_params = {0};
      const TangentResult r2 = build_tangent_ir(*m, r.fn_idx, to2);
      expect_true("active CallUdf 2nd-order JVP ok: " + r2.why, r2.ok);
      if (r2.ok) {
        auto p2 = make_program(m, r2.fn_idx, true, false);
        p2->kind = ProgramKind::Callback;
        p2->ins = {LiveIn{"x", 1, true, true}, LiveIn{"dx1", 1, false, false},
                   LiveIn{"dx2", 1, false, false}};
        p2->outs = {LiveOut{"ddout", 1}};
        for (bool allow_native : {false, true}) {
          StanLirRunner runner(p2, allow_native);
          const double ins[3] = {3.5, 1.0, 1.0};
          double ddout = -1.0;
          runner.callback_forward(ins, &ddout);
          expect_true(std::string("active CallUdf 2nd-order (native=") +
                          (allow_native ? "1" : "0") +
                          ") d2/dx2==2 got=" + std::to_string(ddout),
                      std::fabs(ddout - 2.0) < 1e-12);
        }
      }
    }
  }
  {
    // Active recursive CallUdf: pow_rec(x, n) = x^n (n=4) => 4 * x^3.
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t rec_fn = b.begin_function(FunctionRole::LogProb);
    m->functions[rec_fn].callable_udf = true;
    const ValueId px = b.param(Type::scalar(), true, true);
    const ValueId pn = b.param(Type::scalar(Elem::I32), false, false);
    const auto out = b.if_else(
        b.cmp(CmpOp::Le, pn, b.constant_i32(0)),
        [&] { return std::vector<ValueId>{b.constant(1.0)}; },
        [&] {
          const ValueId nm1 = b.binary(BinaryOp::ISub, pn, b.constant_i32(1));
          const ValueId sub = b.emit1(
              OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward),
              {px, nm1}, Type::scalar(), rec_fn);
          return std::vector<ValueId>{b.binary(BinaryOp::Mul, px, sub)};
        });
    b.set_results(out);

    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId y =
        b.emit1(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward),
                {x, b.constant_i32(4)}, Type::scalar(), rec_fn);
    b.set_results({y});

    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(*m, fn, to);
    expect_true("active recursive CallUdf JVP ok: " + r.why, r.ok);
    if (r.ok) {
      auto p = make_program(m, r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins = {LiveIn{"x", 1, true, true}, LiveIn{"dx", 1, false, false}};
      p->outs = {LiveOut{"dout", 1}};
      for (bool allow_native : {false, true}) {
        StanLirRunner runner(p, allow_native);
        const double xv = 1.5;
        const double ins[2] = {xv, 1.0};
        double dout = -1.0;
        runner.callback_forward(ins, &dout);
        const double want = 4.0 * xv * xv * xv;
        expect_true(std::string("active recursive CallUdf (native=") +
                        (allow_native ? "1" : "0") +
                        ") d/dx==4x^3 got=" + std::to_string(dout),
                    std::fabs(dout - want) < 1e-11);
      }
    }
  }
  {
    // Active CallKernel tangent rules: dot, dot_self, softmax, log_sum_exp,
    // matvec, gemm, quad_form (vec + mat), cholesky, mdivide_left (_spd, _tri).
    auto add_k = [&](Builder& b, uint16_t opcode, uint8_t variant,
                     const std::vector<ValueId>& ins, Type out_t,
                     std::vector<int32_t> idata = {}) {
      std::vector<int64_t> il;
      for (ValueId v : ins) il.push_back(b.module().type(v).size());
      KernelSite s;
      if (!bind_kernel_site(opcode, variant, il, out_t.size(), std::move(idata),
                            nullptr, &s))
        throw std::runtime_error("bind failed in test_laplace");
      s.adjoint_mask = (uint8_t)((1u << ins.size()) - 1);
      return b.call_kernel(b.add_site(std::move(s)), ins, {out_t})[0];
    };
    auto check_fd = [&](const std::string& label, auto build_fn,
                        const std::vector<double>& x0,
                        const std::vector<double>& v0) {
      auto mp = std::make_shared<Module>();
      Builder bp(*mp);
      const uint32_t fnp = bp.begin_function(FunctionRole::Callback);
      const ValueId xp = bp.param(Type::vec((int32_t)x0.size()), true, true);
      bp.set_results({build_fn(bp, xp)});

      auto mt = std::make_shared<Module>();
      Builder bt(*mt);
      const uint32_t fnt = bt.begin_function(FunctionRole::Callback);
      const ValueId xt = bt.param(Type::vec((int32_t)x0.size()), true, true);
      bt.set_results({build_fn(bt, xt)});
      TangentOptions to;
      to.active_params = {0};
      const TangentResult tr = build_tangent_ir(*mt, fnt, to);
      expect_true(label + " tangent ok: " + tr.why, tr.ok);
      if (!tr.ok) return;

      auto pp = make_program(mp, fnp, true, false);
      pp->kind = ProgramKind::Callback;
      pp->ins = {LiveIn{"x", (int64_t)x0.size(), true, true}};
      pp->outs = {LiveOut{"out", 1}};
      StanLirRunner rp(pp, false);
      const double eps = 1e-6;
      std::vector<double> xp_hi(x0.size()), xp_lo(x0.size());
      for (size_t i = 0; i < x0.size(); ++i) {
        xp_hi[i] = x0[i] + eps * v0[i];
        xp_lo[i] = x0[i] - eps * v0[i];
      }
      double y_hi = 0.0, y_lo = 0.0;
      rp.callback_forward(xp_hi.data(), &y_hi);
      rp.callback_forward(xp_lo.data(), &y_lo);
      const double fd = (y_hi - y_lo) / (2.0 * eps);

      auto pt = make_program(mt, tr.fn_idx, true, false);
      pt->kind = ProgramKind::Callback;
      pt->ins = {LiveIn{"x", (int64_t)x0.size(), true, true},
                 LiveIn{"dx", (int64_t)v0.size(), false, false}};
      pt->outs = {LiveOut{"dout", 1}};
      for (bool allow_native : {false, true}) {
        StanLirRunner rt(pt, allow_native);
        std::vector<double> ins = x0;
        ins.insert(ins.end(), v0.begin(), v0.end());
        double got = 0.0;
        rt.callback_forward(ins.data(), &got);
        expect_true(label + " (native=" + (allow_native ? "1" : "0") +
                        ") got=" + std::to_string(got) +
                        " fd=" + std::to_string(fd),
                    std::fabs(got - fd) < 1e-7 * (1.0 + std::fabs(fd)));
      }
    };

    const std::vector<double> x0 = {0.3, -0.4, 0.5, 0.2};
    const std::vector<double> v0 = {0.7, -0.2, 0.4, -0.5};
    check_fd(
        "tangent dot_self/softmax/log_sum_exp",
        [&](Builder& b, ValueId x) {
          const ValueId ds = add_k(b, stanli::OP_DOT, 1, {x}, Type::scalar());
          const ValueId sm = add_k(b, stanli::OP_SOFTMAX, 0, {x}, Type::vec(4));
          const ValueId lse =
              add_k(b, stanli::OP_LOG_SUM_EXP, 0, {x}, Type::scalar());
          const ValueId dot =
              add_k(b, stanli::OP_DOT, 0, {sm, x}, Type::scalar());
          return b.binary(BinaryOp::Add, b.binary(BinaryOp::Add, ds, lse), dot);
        },
        x0, v0);

    check_fd(
        "tangent gemm/matvec/quad_form/chol/mdivide",
        [&](Builder& b, ValueId x) {
          // Build SPD 2x2 matrix A = [[2 + x0, 0.3*x1], [0.3*x1, 2 + x2]]
          const ValueId a00 = b.binary(BinaryOp::Add, b.constant(2.0),
                                       b.extract(x, {b.constant_i32(0)}));
          const ValueId a01 = b.binary(BinaryOp::Mul, b.constant(0.3),
                                       b.extract(x, {b.constant_i32(1)}));
          const ValueId a11 = b.binary(BinaryOp::Add, b.constant(2.0),
                                       b.extract(x, {b.constant_i32(2)}));
          const ValueId A =
              b.reshape(b.concat({a00, a01, a01, a11}), Type::mat(2, 2));
          const ValueId bvec = b.concat({b.extract(x, {b.constant_i32(1)}),
                                         b.extract(x, {b.constant_i32(3)})});
          const ValueId L =
              add_k(b, stanli::OP_CHOLESKY, 0, {A}, Type::mat(2, 2), {2});
          const ValueId y = add_k(b, stanli::OP_MDIVIDE_LEFT_TRI_LOW, 0,
                                  {L, bvec}, Type::vec(2), {2, 1});
          const ValueId z = add_k(b, stanli::OP_MDIVIDE_LEFT, 0, {A, bvec},
                                  Type::vec(2), {2, 1});
          const ValueId mv =
              add_k(b, stanli::OP_MATVEC, 0, {A, bvec}, Type::vec(2), {2, 2});
          const ValueId qf = add_k(b, stanli::OP_QUAD_FORM, 1, {A, bvec},
                                   Type::scalar(), {2, 1});
          const ValueId A2 =
              add_k(b, stanli::OP_GEMM, 0, {L, L}, Type::mat(2, 2), {2, 2, 2});
          const ValueId s1 =
              add_k(b, stanli::OP_DOT, 0, {y, z}, Type::scalar());
          const ValueId s2 =
              add_k(b, stanli::OP_DOT, 0, {mv, bvec}, Type::scalar());
          const ValueId s3 = b.reduce(ReduceOp::Sum, A2);
          return b.binary(BinaryOp::Add, b.binary(BinaryOp::Add, qf, s1),
                          b.binary(BinaryOp::Add, s2, s3));
        },
        x0, v0);

    // Reverse-over-forward (RoF) mixed partials check for OP_MATVEC,
    // OP_QUAD_FORM (vec + mat), OP_QUAD_FORM_SYM (symmetrization), and vector
    // OP_MDIVIDE_LEFT: ensures matrix adjoints propagate through tangent ops.
    {
      auto check_rof = [&](const std::string& label, auto build_fn,
                           const std::vector<double>& x,
                           const std::vector<double>& dx) {
        auto m = std::make_shared<Module>();
        Builder b(*m);
        const uint32_t fn = b.begin_function(FunctionRole::Callback);
        const ValueId xv = b.param(Type::vec((int32_t)x.size()), true, true);
        b.set_results({build_fn(b, xv)});
        TangentOptions to;
        to.active_params = {0};
        const TangentResult tr = build_tangent_ir(*m, fn, to);
        expect_true(label + " tangent ok: " + tr.why, tr.ok);
        if (!tr.ok) return;

        // Build reverse-mode AD over the tangent function (RoF).
        auto p_rof = make_program(std::make_shared<Module>(*m), tr.fn_idx,
                                  /*do_ad=*/true, false);
        p_rof->kind = ProgramKind::Callback;
        p_rof->ins = {LiveIn{"x", (int64_t)x.size(), true, true},
                      LiveIn{"dx", (int64_t)dx.size(), false, false}};
        p_rof->outs = {LiveOut{"dout", 1}};

        auto p_fwd = make_program(std::make_shared<Module>(*m), tr.fn_idx,
                                  /*do_ad=*/false, false);
        p_fwd->kind = ProgramKind::Callback;
        p_fwd->ins = {LiveIn{"x", (int64_t)x.size(), true, true},
                      LiveIn{"dx", (int64_t)dx.size(), false, false}};
        p_fwd->outs = {LiveOut{"dout", 1}};
        StanLirRunner rfwd(p_fwd, false);
        const double eps = 1e-6;
        std::vector<double> fd_grad(x.size(), 0.0);
        for (size_t i = 0; i < x.size(); ++i) {
          std::vector<double> hi = x, lo = x;
          hi[i] += eps;
          lo[i] -= eps;
          hi.insert(hi.end(), dx.begin(), dx.end());
          lo.insert(lo.end(), dx.begin(), dx.end());
          double yhi = 0.0, ylo = 0.0;
          rfwd.forward_values(hi.data(), &yhi);
          rfwd.forward_values(lo.data(), &ylo);
          fd_grad[i] = (yhi - ylo) / (2.0 * eps);
        }

        for (bool allow_native : {false, true}) {
          StanLirRunner rrof(p_rof, allow_native);
          std::vector<double> ins = x;
          ins.insert(ins.end(), dx.begin(), dx.end());
          const double seed = 1.0;
          std::vector<double> grad(ins.size(), 0.0);
          double dout = 0.0;
          rrof.callback_forward(ins.data(), &dout);
          rrof.callback_backward(&seed, grad.data());
          for (size_t i = 0; i < x.size(); ++i) {
            expect_true(label + " RoF[" + std::to_string(i) +
                            "] (native=" + (allow_native ? "1" : "0") +
                            ") got=" + std::to_string(grad[i]) +
                            " fd=" + std::to_string(fd_grad[i]),
                        std::fabs(grad[i] - fd_grad[i]) <
                            1e-6 * (1.0 + std::fabs(fd_grad[i])));
          }
        }
      };

      // x = [a00, a10, a01, a11, b0, b1]
      const std::vector<double> rx = {2.3, 0.25, -0.15, 1.9, 0.7, -0.4};
      const std::vector<double> rdx = {0.1, -0.2, 0.3, -0.15, 0.5, -0.6};
      check_rof(
          "RoF matvec+quad_form(vec)+mdivide_left(vec)",
          [&](Builder& b, ValueId x) {
            const ValueId A =
                b.reshape(b.concat({b.extract(x, {b.constant_i32(0)}),
                                    b.extract(x, {b.constant_i32(1)}),
                                    b.extract(x, {b.constant_i32(2)}),
                                    b.extract(x, {b.constant_i32(3)})}),
                          Type::mat(2, 2));
            const ValueId bv = b.concat({b.extract(x, {b.constant_i32(4)}),
                                         b.extract(x, {b.constant_i32(5)})});
            const ValueId qf = add_k(b, stanli::OP_QUAD_FORM, 1, {A, bv},
                                     Type::scalar(), {2, 1});
            const ValueId mv =
                add_k(b, stanli::OP_MATVEC, 0, {A, bv}, Type::vec(2), {2, 2});
            const ValueId sol = add_k(b, stanli::OP_MDIVIDE_LEFT, 0, {A, bv},
                                      Type::vec(2), {2, 1});
            return b.binary(BinaryOp::Add, qf,
                            b.binary(BinaryOp::Add, b.reduce(ReduceOp::Sum, mv),
                                     add_k(b, stanli::OP_DOT, 0, {bv, sol},
                                           Type::scalar())));
          },
          rx, rdx);

      // Matrix quad_form_sym tangent must be symmetric (dC[0,1] == dC[1,0]).
      {
        auto m = std::make_shared<Module>();
        Builder b(*m);
        const uint32_t fn = b.begin_function(FunctionRole::Callback);
        const ValueId xv = b.param(Type::vec(4), true, true);
        const ValueId A = b.reshape(xv, Type::mat(2, 2));
        const ValueId B =
            b.reshape(b.constant_vec({1.0, 0.5, -0.3, 1.2}), Type::mat(2, 2));
        const ValueId qfs = add_k(b, stanli::OP_QUAD_FORM_SYM, 0, {A, B},
                                  Type::mat(2, 2), {2, 2});
        b.set_results({qfs});
        TangentOptions to;
        to.active_params = {0};
        const TangentResult tr = build_tangent_ir(*m, fn, to);
        expect_true("quad_form_sym matrix tangent ok: " + tr.why, tr.ok);
        if (tr.ok) {
          auto pt = make_program(m, tr.fn_idx, false, false);
          pt->kind = ProgramKind::Callback;
          pt->ins = {LiveIn{"x", 4, true, true}, LiveIn{"dx", 4, false, false}};
          pt->outs = {LiveOut{"dout", 4}};
          StanLirRunner rt(pt, false);
          const double ins[8] = {2.0, 0.3, 0.3, 2.5, 0.1, 0.7, -0.4, 0.2};
          double dout[4] = {};
          rt.forward_values(ins, dout);
          expect_true("quad_form_sym tangent is symmetric",
                      std::fabs(dout[1] - dout[2]) < 1e-13);
        }
      }

      // 2nd-order RoFoF (nested build_tangent_ir) through OP_CHOLESKY and
      // matrix OP_QUAD_FORM exercises the OP_TRANSPOSE tangent rule.
      {
        auto build_chol_qf = [&](Builder& b, ValueId x) {
          const ValueId a00 = b.binary(BinaryOp::Add, b.constant(2.5), x);
          const ValueId a01 = b.binary(BinaryOp::Mul, b.constant(0.2), x);
          const ValueId a11 = b.binary(BinaryOp::Add, b.constant(2.0),
                                       b.binary(BinaryOp::Mul, x, x));
          const ValueId A =
              b.reshape(b.concat({a00, a01, a01, a11}), Type::mat(2, 2));
          const ValueId L =
              add_k(b, stanli::OP_CHOLESKY, 0, {A}, Type::mat(2, 2), {2});
          const ValueId B =
              b.reshape(b.constant_vec({1.0, -0.5, 0.4, 0.8}), Type::mat(2, 2));
          const ValueId Q = add_k(b, stanli::OP_QUAD_FORM, 0, {L, B},
                                  Type::mat(2, 2), {2, 2});
          return b.reduce(ReduceOp::Sum, Q);
        };
        auto m = std::make_shared<Module>();
        Builder b(*m);
        const uint32_t fn = b.begin_function(FunctionRole::Callback);
        const ValueId xv = b.param(Type::scalar(), true, true);
        b.set_results({build_chol_qf(b, xv)});
        TangentOptions to;
        to.active_params = {0};
        const TangentResult r1 = build_tangent_ir(*m, fn, to);
        expect_true("chol+quad_form 1st tangent ok: " + r1.why, r1.ok);
        if (r1.ok) {
          TangentOptions to2;
          to2.active_params = {0};
          const TangentResult r2 = build_tangent_ir(*m, r1.fn_idx, to2);
          expect_true("chol+quad_form 2nd tangent (OP_TRANSPOSE) ok: " + r2.why,
                      r2.ok);
          if (r2.ok) {
            auto p1 = make_program(std::make_shared<Module>(*m), r1.fn_idx,
                                   false, false);
            p1->kind = ProgramKind::Callback;
            p1->ins = {LiveIn{"x", 1, true, true},
                       LiveIn{"dx", 1, false, false}};
            p1->outs = {LiveOut{"dy", 1}};
            StanLirRunner run1(p1, false);
            const double x0s = 0.4, eps = 1e-6;
            double dhi = 0.0, dlo = 0.0;
            const double in_hi[2] = {x0s + eps, 1.0};
            const double in_lo[2] = {x0s - eps, 1.0};
            run1.forward_values(in_hi, &dhi);
            run1.forward_values(in_lo, &dlo);
            const double fd2 = (dhi - dlo) / (2.0 * eps);

            auto p2 = make_program(std::make_shared<Module>(*m), r2.fn_idx,
                                   false, false);
            p2->kind = ProgramKind::Callback;
            p2->ins = {LiveIn{"x", 1, true, true},
                       LiveIn{"dx1", 1, false, false},
                       LiveIn{"dx2", 1, false, false}};
            p2->outs = {LiveOut{"ddy", 1}};
            for (bool allow_native : {false, true}) {
              StanLirRunner run2(p2, allow_native);
              const double ins[3] = {x0s, 1.0, 1.0};
              double ddy = 0.0;
              run2.forward_values(ins, &ddy);
              expect_true(std::string("chol+quad_form 2nd tangent (native=") +
                              (allow_native ? "1" : "0") +
                              ") got=" + std::to_string(ddy) +
                              " fd=" + std::to_string(fd2),
                          std::fabs(ddy - fd2) < 1e-6 * (1.0 + std::fabs(fd2)));
            }
          }
        }
      }
    }

    // Numerical stability of tangent rules: shifted LogSumExp / LogMix at
    // 1e16, scaled atan2 at 1e±200, scaled hypot at 1e308, and dynamic
    // kMatrixLeaf tangent allocation layout.
    {
      auto run_tan1 = [&](const std::string& label, auto build_fn,
                          const std::vector<double>& x,
                          const std::vector<double>& dx, double want,
                          double tol = 1e-12) {
        auto m = std::make_shared<Module>();
        Builder b(*m);
        const uint32_t fn = b.begin_function(FunctionRole::Callback);
        const ValueId xv = b.param(Type::vec((int32_t)x.size()), true, true);
        b.set_results({build_fn(b, xv)});
        TangentOptions to;
        to.active_params = {0};
        const TangentResult tr = build_tangent_ir(*m, fn, to);
        expect_true(label + " tangent ok: " + tr.why, tr.ok);
        if (!tr.ok) return;
        auto pt = make_program(m, tr.fn_idx, false, false);
        pt->kind = ProgramKind::Callback;
        pt->ins = {LiveIn{"x", (int64_t)x.size(), true, true},
                   LiveIn{"dx", (int64_t)dx.size(), false, false}};
        pt->outs = {LiveOut{"dout", 1}};
        StanLirRunner rt(pt, false);
        std::vector<double> ins = x;
        ins.insert(ins.end(), dx.begin(), dx.end());
        double got = std::numeric_limits<double>::quiet_NaN();
        rt.forward_values(ins.data(), &got);
        expect_true(label + " got=" + std::to_string(got) +
                        " want=" + std::to_string(want),
                    std::isfinite(got) &&
                        std::fabs(got - want) <= tol * (1.0 + std::fabs(want)));
      };

      run_tan1(
          "BinaryOp::LogSumExp(1e16, 1e16)",
          [](Builder& b, ValueId x) {
            return b.binary(BinaryOp::LogSumExp,
                            b.extract(x, {b.constant_i32(0)}),
                            b.extract(x, {b.constant_i32(1)}));
          },
          {1e16, 1e16}, {1.0, 1.0}, 1.0);
      run_tan1(
          "ReduceOp::LogSumExp([1e16, 1e16])",
          [](Builder& b, ValueId x) {
            return b.reduce(ReduceOp::LogSumExp, x);
          },
          {1e16, 1e16}, {1.0, 1.0}, 1.0);
      run_tan1(
          "TernaryOp::LogMix(0.3, 1e16, 1e16)",
          [](Builder& b, ValueId x) {
            return b.emit1(OpKind::Ternary,
                           static_cast<uint16_t>(TernaryOp::LogMix),
                           {b.constant(0.3), b.extract(x, {b.constant_i32(0)}),
                            b.extract(x, {b.constant_i32(1)})},
                           Type::scalar());
          },
          {1e16, 1e16}, {1.0, 2.0}, 1.7);
      run_tan1(
          "TernaryOp::LogMix(0.0, 1000, 1) no NaN",
          [](Builder& b, ValueId x) {
            return b.emit1(OpKind::Ternary,
                           static_cast<uint16_t>(TernaryOp::LogMix),
                           {b.constant(0.0), b.extract(x, {b.constant_i32(0)}),
                            b.extract(x, {b.constant_i32(1)})},
                           Type::scalar());
          },
          {1000.0, 1.0}, {1.0, 2.0}, 2.0);
      run_tan1(
          "BinaryOp::Atan2(1e200, 1e200)",
          [](Builder& b, ValueId x) {
            return b.binary(BinaryOp::Atan2, b.extract(x, {b.constant_i32(0)}),
                            b.extract(x, {b.constant_i32(1)}));
          },
          {1e200, 1e200}, {1.0, 0.0}, 5e-201, 1e-12);
      run_tan1(
          "BinaryOp::Atan2(1e-200, 1e-200)",
          [](Builder& b, ValueId x) {
            return b.binary(BinaryOp::Atan2, b.extract(x, {b.constant_i32(0)}),
                            b.extract(x, {b.constant_i32(1)}));
          },
          {1e-200, 1e-200}, {1.0, 0.0}, 5e199, 1e-12);
      run_tan1(
          "BinaryOp::Hypot(1e308, 1e308)",
          [](Builder& b, ValueId x) {
            return b.binary(BinaryOp::Hypot, b.extract(x, {b.constant_i32(0)}),
                            b.extract(x, {b.constant_i32(1)}));
          },
          {1e308, 1e308}, {1.0, 1.0}, std::sqrt(2.0), 1e-12);
      run_tan1(
          "BinaryOp::Atan2(4e-309, 4e-309) subnormal no overflow",
          [](Builder& b, ValueId x) {
            return b.binary(BinaryOp::Atan2, b.extract(x, {b.constant_i32(0)}),
                            b.extract(x, {b.constant_i32(1)}));
          },
          {4e-309, 4e-309}, {1.0, 0.0}, 1.25e308, 1e-12);
      run_tan1(
          "BinaryOp::LogSumExp(x, +Inf) inactive Inf yields 0",
          [](Builder& b, ValueId x) {
            return b.binary(
                BinaryOp::LogSumExp, b.extract(x, {b.constant_i32(0)}),
                b.constant(std::numeric_limits<double>::infinity()));
          },
          {1.5}, {1.0}, 0.0, 1e-12);
      run_tan1(
          "BinaryOp::Hypot(x, +Inf) inactive Inf yields 0",
          [](Builder& b, ValueId x) {
            return b.binary(
                BinaryOp::Hypot, b.extract(x, {b.constant_i32(0)}),
                b.constant(std::numeric_limits<double>::infinity()));
          },
          {1.5}, {1.0}, 0.0, 1e-12);

      // 2nd-order RoFoF on ReduceOp::LogSumExp and LogMix at p == 0 (no
      // ReduceOp::Max refusal, exact -(e-1)^2 second derivative at p=0), plus
      // RoF on LogMix(0.3, 1000, 1) (no eager exp(a-b) Inf poisoning).
      {
        // ReduceOp::LogSumExp 2nd-order directional derivative.
        auto m = std::make_shared<Module>();
        Builder b(*m);
        const uint32_t fn = b.begin_function(FunctionRole::Callback);
        const ValueId xv = b.param(Type::vec(3), true, true);
        b.set_results({b.reduce(ReduceOp::LogSumExp, xv)});
        TangentOptions to;
        to.active_params = {0};
        const TangentResult r1 = build_tangent_ir(*m, fn, to);
        expect_true("ReduceOp::LogSumExp 1st tangent ok: " + r1.why, r1.ok);
        if (r1.ok) {
          TangentOptions to2;
          to2.active_params = {0};
          const TangentResult r2 = build_tangent_ir(*m, r1.fn_idx, to2);
          expect_true("ReduceOp::LogSumExp 2nd tangent ok: " + r2.why, r2.ok);
          if (r2.ok) {
            auto p2 = make_program(m, r2.fn_idx, false, false);
            p2->kind = ProgramKind::Callback;
            p2->ins = {LiveIn{"x", 3, true, true},
                       LiveIn{"dx1", 3, false, false},
                       LiveIn{"dx2", 3, false, false}};
            p2->outs = {LiveOut{"ddy", 1}};
            StanLirRunner run2(p2, false);
            // At x = [0, 0, 0], softmax p = [1/3, 1/3, 1/3];
            // d2/dt2 lse(x + t*v) = Var_p(v) = E[v^2] - E[v]^2.
            const double ins[9] = {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0};
            double ddy = 0.0;
            run2.forward_values(ins, &ddy);
            const double want = 2.0 / 3.0;
            expect_true(
                "ReduceOp::LogSumExp 2nd tangent got=" + std::to_string(ddy),
                std::fabs(ddy - want) < 1e-12);
          }
        }
      }
      {
        // LogMix(p, 1, 0) 2nd derivative wrt p at p = 0 equals -(e - 1)^2, and
        // RoF at (0.3, 1000, 1) stays finite (no unselected Inf * 0 NaN).
        auto m = std::make_shared<Module>();
        Builder b(*m);
        const uint32_t fn = b.begin_function(FunctionRole::Callback);
        const ValueId pv = b.param(Type::vec(3), true, true);
        const ValueId y =
            b.emit1(OpKind::Ternary, static_cast<uint16_t>(TernaryOp::LogMix),
                    {b.extract(pv, {b.constant_i32(0)}),
                     b.extract(pv, {b.constant_i32(1)}),
                     b.extract(pv, {b.constant_i32(2)})},
                    Type::scalar());
        b.set_results({y});
        TangentOptions to;
        to.active_params = {0};
        const TangentResult r1 = build_tangent_ir(*m, fn, to);
        expect_true("LogMix 1st tangent ok: " + r1.why, r1.ok);
        if (r1.ok) {
          auto p_rof = make_program(m, r1.fn_idx, /*do_ad=*/true, false);
          p_rof->kind = ProgramKind::Callback;
          p_rof->ins = {LiveIn{"x", 3, true, true},
                        LiveIn{"dx", 3, false, false}};
          p_rof->outs = {LiveOut{"dout", 1}};
          StanLirRunner rrof(p_rof, false);
          const double seed = 1.0;
          // At p = 0, a = 1, b = 0, dx = [1, 0, 0]: d2/dp2 = -(e - 1)^2.
          {
            const double ins[6] = {0.0, 1.0, 0.0, 1.0, 0.0, 0.0};
            double dout = 0.0, grad[6] = {};
            rrof.callback_forward(ins, &dout);
            rrof.callback_backward(&seed, grad);
            const double e_m1 = std::exp(1.0) - 1.0;
            const double want_d2 = -e_m1 * e_m1;
            expect_true(
                "LogMix(0,1,0) RoF d2/dp2 got=" + std::to_string(grad[0]) +
                    " want=" + std::to_string(want_d2),
                std::fabs(grad[0] - want_d2) < 1e-11);
          }
          // At p = 0.3, a = 1000, b = 1, dx = [1, 0, 0]: finite RoF grad.
          {
            const double ins[6] = {0.3, 1000.0, 1.0, 1.0, 0.0, 0.0};
            double dout = 0.0, grad[6] = {};
            rrof.callback_forward(ins, &dout);
            rrof.callback_backward(&seed, grad);
            expect_true("LogMix(0.3,1000,1) RoF finite d2/dp2 got=" +
                            std::to_string(grad[0]),
                        std::isfinite(grad[0]) &&
                            std::fabs(grad[0] - (-1.0 / (0.3 * 0.3))) < 1e-9);
          }
        }
      }

      // Dynamic kMatrixLeaf flag must be preserved on tangent DynAlloc.
      {
        auto m = std::make_shared<Module>();
        Builder b(*m);
        const uint32_t fn = b.begin_function(FunctionRole::Callback);
        const ValueId xv = b.param(Type::scalar(), true, true);
        const ValueId mat =
            b.dyn_alloc({b.constant_i32(2), b.constant_i32(3)}, Elem::F64,
                        DynInitKind::ScalarFill, xv, /*matrix_leaf=*/true);
        const ValueId elem =
            b.dyn_load(mat, {b.constant_i32(1), b.constant_i32(2)});
        b.set_results({elem});
        TangentOptions to;
        to.active_params = {0};
        const TangentResult tr = build_tangent_ir(*m, fn, to);
        expect_true("dyn kMatrixLeaf tangent ok: " + tr.why, tr.ok);
        if (tr.ok) {
          bool saw_mat_leaf_alloc = false;
          for (OpId oi : m->region(m->functions[tr.fn_idx].body).ops) {
            const Op op = m->op(oi);
            if (op.kind == OpKind::DynAlloc &&
                m->type(m->out(op, 0)).has(kMatrixLeaf))
              saw_mat_leaf_alloc = true;
          }
          expect_true("tangent DynAlloc preserves kMatrixLeaf",
                      saw_mat_leaf_alloc);
        }
      }
    }
  }
  {
    Module m;
    Builder b(m);
    const uint32_t helper_fn = b.begin_function(FunctionRole::Callback);
    m.functions[helper_fn].callable_udf = true;
    b.emit(OpKind::TargetAdd, 0, {b.constant(1.0)}, {});
    b.set_results({});

    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward), {}, {},
           helper_fn);
    b.set_results({x});
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(m, fn, to);
    expect_true("inactive CallUdf with target += refused in tangent IR", !r.ok);
  }
  // B2: negated FMA (-(a * b) - c) tangent matches exact derivative, and
  // TangentAbort rolls back partially emitted module state.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId a = b.param(Type::scalar(), true, true);
    const ValueId bb = b.param(Type::scalar(), true, true);
    const ValueId c = b.param(Type::scalar(), true, true);
    const ValueId y =
        b.emit1(OpKind::Ternary, static_cast<uint16_t>(TernaryOp::Fma),
                {a, bb, c}, Type::scalar(), kFmaNegProduct | kFmaNegAddend);
    b.set_results({y});
    TangentOptions to;
    to.active_params = {0, 1, 2};
    const TangentResult r = build_tangent_ir(m, fn, to);
    expect_true("negated Fma JVP ok: " + r.why, r.ok);
    if (r.ok) {
      auto p = make_program(std::make_shared<Module>(m), r.fn_idx, true, false);
      p->kind = ProgramKind::Callback;
      p->ins = {LiveIn{"a", 1, true, true},    LiveIn{"b", 1, true, true},
                LiveIn{"c", 1, true, true},    LiveIn{"da", 1, false, false},
                LiveIn{"db", 1, false, false}, LiveIn{"dc", 1, false, false}};
      p->outs = {LiveOut{"dy", 1}};
      StanLirRunner runner(p, false);
      const double ins[6] = {2.0, 3.0, 5.0, 7.0, 11.0, 13.0};
      double dy = 0.0;
      runner.callback_forward(ins, &dy);
      // d(-(a*b) - c) = -(b*da + a*db) - dc = -(21 + 22) - 13 = -56.
      expect_true("negated Fma JVP exact == -56 got=" + std::to_string(dy),
                  std::fabs(dy - (-56.0)) < 1e-12);
    }
  }
  {
    Module m;
    Builder b(m);
    const uint32_t helper_fn = b.begin_function(FunctionRole::Callback);
    m.functions[helper_fn].callable_udf = true;
    const ValueId hp = b.param(Type::scalar(), true, true);
    b.set_results({b.binary(BinaryOp::Mul, hp, hp)});
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId pre = b.binary(BinaryOp::Add, x, b.constant(1.0));
    const ValueId y =
        b.emit1(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward),
                {pre}, Type::scalar(), helper_fn, kCallUdfLp);
    b.set_results({y});
    const size_t n_fns = m.functions.size();
    const size_t n_ops = m.num_ops();
    TangentOptions to;
    to.active_params = {0};
    const TangentResult r = build_tangent_ir(m, fn, to);
    expect_true("TangentAbort rollback leaves module clean",
                !r.ok && m.functions.size() == n_fns && m.num_ops() == n_ops);
  }
}

void test_block_and_diag_factorization_and_reuse() {
  using namespace stanli::laplace_marginal;

  // Dense coupled Gaussian likelihood: ll(theta) = -0.5*(theta-mu)^T H
  // (theta-mu) so negative Hessian is constant symmetric matrix H.
  struct DenseQuadLik final : LikelihoodPrimal, LikelihoodContractions {
    Eigen::MatrixXd H;
    Eigen::VectorXd mu;
    bool emit_off_block = false;
    DenseQuadLik(Eigen::MatrixXd h, Eigen::VectorXd m, bool off = false)
        : H(std::move(h)), mu(std::move(m)), emit_off_block(off) {}
    double value_and_grad(const Eigen::VectorXd& th,
                          Eigen::VectorXd& g) override {
      const Eigen::VectorXd d = th - mu;
      g = -(H * d);
      return -0.5 * d.dot(H * d);
    }
    void neg_hessian_diag(const Eigen::VectorXd&, Eigen::VectorXd& W) override {
      W = H.diagonal();
    }
    void neg_hessian_blocks(const Eigen::VectorXd&, int block_size,
                            Eigen::SparseMatrix<double>& W) override {
      const Eigen::Index n = H.rows();
      W.resize(n, n);
      std::vector<Eigen::Triplet<double>> trips;
      for (Eigen::Index j = 0; j < n; ++j) {
        for (Eigen::Index i = 0; i < n; ++i) {
          if (!emit_off_block && (i / block_size) != (j / block_size)) continue;
          if (H(i, j) != 0.0) trips.emplace_back(i, j, H(i, j));
        }
      }
      W.setFromTriplets(trips.begin(), trips.end());
      W.makeCompressed();
    }
    void contract_s2_and_arg_hess(const Eigen::VectorXd& th,
                                  const Eigen::MatrixXd& A, int, double out_adj,
                                  Eigen::VectorXd& s2,
                                  double* arg_adj_out) override {
      s2.resize(th.size());
      for (Eigen::Index i = 0; i < th.size(); ++i) {
        s2[i] = 0.05 * A(i, i) * (th[i] - mu[i]);
        if (arg_adj_out) arg_adj_out[i] += out_adj * (-0.1 * s2[i]);
      }
    }
    void contract_arg_direct_and_implicit(const Eigen::VectorXd& th,
                                          const Eigen::VectorXd& v,
                                          double out_adj,
                                          double* arg_adj_out) override {
      if (!arg_adj_out) return;
      const Eigen::VectorXd g = H * (th - mu);
      for (Eigen::Index i = 0; i < v.size(); ++i)
        arg_adj_out[i] += out_adj * (g[i] + 0.25 * v[i]);
    }
  };

  struct ConstCov final : CovarianceProvider {
    Eigen::MatrixXd K;
    Eigen::MatrixXd K_adj;
    explicit ConstCov(Eigen::MatrixXd k) : K(std::move(k)) {}
    void eval(Eigen::MatrixXd& out) override { out = K; }
    void vjp(const Eigen::MatrixXd& adj) override { K_adj = adj; }
  };

  const Eigen::Index n = 8;
  Eigen::MatrixXd K(n, n);
  for (Eigen::Index i = 0; i < n; ++i)
    for (Eigen::Index j = 0; j < n; ++j)
      K(i, j) = 0.9 * std::exp(-0.25 * std::fabs(static_cast<double>(i - j))) +
                (i == j ? 0.2 : 0.0);
  Eigen::VectorXd mu(n);
  for (Eigen::Index i = 0; i < n; ++i) mu[i] = 0.2 * (i - 3.5);

  // 1. Diagonal (block_size=1), small blocks (2, 4) across solvers 1, 2, 3,
  //    including has_init_theta=true to exercise cached K_root reuse.
  for (int bs : {1, 2, 4}) {
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n, n);
    for (Eigen::Index blk = 0; blk < n / bs; ++blk) {
      const Eigen::Index base = blk * bs;
      for (Eigen::Index r = 0; r < bs; ++r) {
        H(base + r, base + r) = 0.6 + 0.1 * static_cast<double>(base + r);
        for (Eigen::Index c = r + 1; c < bs; ++c) {
          const double v = 0.15 / static_cast<double>(c - r);
          H(base + r, base + c) = v;
          H(base + c, base + r) = v;
        }
      }
    }
    DenseQuadLik lik(H, mu);
    // Analytical marginal: log N(mu | 0, K + H^{-1}).
    const Eigen::MatrixXd S = K + H.inverse();
    const Eigen::LLT<Eigen::MatrixXd> S_llt(S);
    const double exact_lmd =
        -0.5 * mu.dot(S_llt.solve(mu)) -
        S_llt.matrixL().toDenseMatrix().diagonal().array().log().sum() -
        0.5 * static_cast<double>(n) * std::log(2.0 * M_PI);
    (void)exact_lmd;
    // Exact Laplace objective omits -n/2 log(2pi):
    const Eigen::MatrixXd I_KW = Eigen::MatrixXd::Identity(n, n) + K * H;
    const Eigen::VectorXd th_star = I_KW.partialPivLu().solve(K * (H * mu));
    const Eigen::VectorXd a_star = H * (mu - th_star);
    const double exact_laplace = -0.5 * a_star.dot(th_star) -
                                 0.5 * (th_star - mu).dot(H * (th_star - mu)) -
                                 0.5 * std::log(I_KW.determinant());

    double ref_lmd = 0.0;
    Eigen::MatrixXd ref_K_adj;
    Eigen::VectorXd ref_arg_adj = Eigen::VectorXd::Zero(n);
    for (int solver : {1, 2, 3}) {
      Options opts;
      opts.solver = solver;
      opts.hessian_block_size = bs;
      opts.allow_fallthrough = false;
      opts.tolerance = 1e-12;
      opts.max_num_steps = 100;
      opts.has_init_theta = (solver == 2);
      opts.theta_0 = Eigen::VectorXd::Constant(n, 0.3);
      ConstCov cov(K);
      Eigen::VectorXd arg_adj = Eigen::VectorXd::Zero(n);
      const double lmd = laplace_marginal_value_and_grad(
          cov, lik, &lik, opts, 1.0, arg_adj.data(), nullptr);
      const std::string tag =
          "bs=" + std::to_string(bs) + " solver=" + std::to_string(solver);
      expect_true(tag + " matches analytical lmd",
                  std::fabs(lmd - exact_laplace) < 1e-9);
      expect_true(tag + " arg_adj non-zero",
                  arg_adj.cwiseAbs().maxCoeff() > 1e-3);
      if (solver == 1) {
        ref_lmd = lmd;
        ref_K_adj = cov.K_adj;
        ref_arg_adj = arg_adj;
      } else {
        expect_true(tag + " lmd matches solver 1",
                    std::fabs(lmd - ref_lmd) < 1e-9);
        expect_true(tag + " K_adj matches solver 1",
                    (cov.K_adj - ref_K_adj).cwiseAbs().maxCoeff() < 1e-9);
        expect_true(tag + " arg_adj matches solver 1",
                    (arg_adj - ref_arg_adj).cwiseAbs().maxCoeff() < 1e-9);
      }
    }
  }

  // 2. Non-PSD diagonal Hessian under solvers 2 and 3 (I + K W stays SPD).
  {
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n, n);
    for (Eigen::Index i = 0; i < n; ++i) H(i, i) = (i == 0) ? -0.15 : 0.7;
    DenseQuadLik lik(H, mu);
    const Eigen::MatrixXd I_KW = Eigen::MatrixXd::Identity(n, n) + K * H;
    const Eigen::VectorXd th_star = I_KW.partialPivLu().solve(K * (H * mu));
    const Eigen::VectorXd a_star = H * (mu - th_star);
    const double exact_lmd = -0.5 * a_star.dot(th_star) -
                             0.5 * (th_star - mu).dot(H * (th_star - mu)) -
                             0.5 * std::log(I_KW.determinant());
    for (int solver : {2, 3}) {
      Options opts;
      opts.solver = solver;
      opts.hessian_block_size = 1;
      opts.allow_fallthrough = false;
      opts.tolerance = 1e-12;
      const ModeEstimate est = find_mode(K, lik, opts);
      expect_true(
          "non-PSD diag solver=" + std::to_string(solver) + " matches exact",
          std::fabs(est.lmd - exact_lmd) < 1e-9);
    }
  }

  // 3. Off-block nonzero entry forces dense fallback for solvers 2 and 3
  //    without dropping entries (solver 1's compute_w_sqrt is block-diagonal
  //    by contract and only reads diagonal blocks).
  {
    Eigen::MatrixXd H = Eigen::MatrixXd::Identity(n, n) * 0.8;
    H(0, 5) = 0.25;
    H(5, 0) = 0.25;
    DenseQuadLik lik(H, mu, /*off=*/true);
    const Eigen::MatrixXd I_KW = Eigen::MatrixXd::Identity(n, n) + K * H;
    const Eigen::VectorXd th_star = I_KW.partialPivLu().solve(K * (H * mu));
    const Eigen::VectorXd a_star = H * (mu - th_star);
    const double exact_lmd = -0.5 * a_star.dot(th_star) -
                             0.5 * (th_star - mu).dot(H * (th_star - mu)) -
                             0.5 * std::log(I_KW.determinant());
    for (int solver : {2, 3}) {
      Options opts;
      opts.solver = solver;
      opts.hessian_block_size = 2;
      opts.allow_fallthrough = false;
      opts.tolerance = 1e-12;
      const ModeEstimate est = find_mode(K, lik, opts);
      expect_true("off-block fallback bs=2 solver=" + std::to_string(solver) +
                      " matches exact",
                  std::fabs(est.lmd - exact_lmd) < 1e-9);
    }
  }
}

}  // namespace

int main() {
  test_colouring_is_valid_and_small_for_a_band();
  test_lowrank_indefinite_small_pivot_stays_accurate();
  test_probe_pattern_catches_eval_error_and_qhat_reprobe();
  test_iteration_limit_warnings();
  test_finite_draw_mean();
  test_pathfinder_start_draws();
  test_sparse_hessian_matches_the_exact_one();
  test_probe_finds_the_exact_pattern();
  test_probe_gradients_do_not_grow_with_groups();
  test_verification_fails_on_lossy_candidates();
  test_verification_catches_one_missed_entry();
  test_probe_agrees_with_exact_and_not_with_diagonal();
  test_bad_eigenpairs_with_a_wide_spectrum();
  test_bad_eigenpairs_finds_one_negative_among_many();
  test_ldlt_reproduces_the_matrix();
  test_ldlt_refusals();
  test_lowrank_implies_the_corrected_precision();
  test_lowrank_width_overflow_is_refused();
  test_gaussian_marginal_mode_and_precision();
  test_hierarchical_marginal_mode_is_a_maximum();
  test_probe_and_dense_patterns_give_the_same_whitening();
  test_failed_probe_falls_back_to_the_dense_pattern();
  test_saddle_repairs();
  test_many_saddles_lanczos_repair_matches_dense();
  test_all_latent_has_no_hyperparameters();
  test_bad_arguments_are_refused();
  test_p2a_laplace_marginal_core();
  test_p2b_tangent_ir();
  test_block_and_diag_factorization_and_reuse();
  return finish("test_laplace");
}
