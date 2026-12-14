// multi_normal_cholesky's single-vector direct path transcribes the pinned
// Stan Math overload for every activity mask and keeps its double partials
// in scratch. Pin its exact value and gradient against Stan Math's tape,
// reuse one Executor across value-only and gradient calls, and keep array
// arguments on the generic nested-var implementation.
#include "density_ops.hpp"
#include "expect.hpp"

#include "oplist.hpp"
#ifdef STANLI_ACCELERATE
#include <stanli/dense_blas.hpp>
#endif
#include <stanli/optable.hpp>
#include <stanli/packet.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using VarM = Eigen::Matrix<stan::math::var, -1, -1>;
using VarV = Eigen::Matrix<stan::math::var, -1, 1>;

uint64_t bits(double x) {
  uint64_t out;
  std::memcpy(&out, &x, sizeof(out));
  return out;
}

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

void expect_bits(const std::string& what, double got, double want) {
  if (bits(got) != bits(want)) {
    ++failures;
    std::printf("FAIL %-42s got %.17g [%016llx] want %.17g [%016llx]\n",
                what.c_str(), got, (unsigned long long)bits(got), want,
                (unsigned long long)bits(want));
  }
}

struct Inputs {
  int n = 0;
  int m = 1;
  std::vector<double> y;
  std::vector<double> mu;
  std::vector<double> L;
};

Inputs inputs(int n, int m, double shift) {
  Inputs x;
  x.n = n;
  x.m = m;
  x.y.resize((size_t)n * m);
  x.mu.resize((size_t)n);
  x.L.assign((size_t)n * n, 0.0);
  for (int k = 0; k < m; ++k)
    for (int i = 0; i < n; ++i)
      x.y[(size_t)k * n + i] =
          std::sin(0.17 * (i + 1) * (k + 2) + shift) + 0.03 * i;
  for (int i = 0; i < n; ++i)
    x.mu[(size_t)i] = std::cos(0.11 * (i + 2) + shift) - 0.02 * i;
  for (int j = 0; j < n; ++j)
    for (int i = j; i < n; ++i)
      x.L[(size_t)j * n + i] =
          i == j ? 1.15 + 0.04 * i + 0.01 * shift
                 : 0.025 * std::sin(0.19 * (i + 1) * (j + 2) + shift);
  return x;
}

struct Result {
  double density = 0.0;
  double total = 0.0;
  std::vector<double> dy;
  std::vector<double> dmu;
  std::vector<double> dL;
};

template <bool Propto>
Result reference_l_only(const Inputs& x, double seed) {
  stan::math::nested_rev_autodiff nested;
  Eigen::Map<const VecD> y(x.y.data(), x.n);
  Eigen::Map<const VecD> mu(x.mu.data(), x.n);
  VarM L(x.n, x.n);
  for (int i = 0; i < x.n * x.n; ++i) L.data()[i] = x.L[(size_t)i];
  stan::math::var density =
      stan::math::multi_normal_cholesky_lpdf<Propto>(y, mu, L);
  stan::math::var total = density * seed;
  stan::math::grad(total.vi_);
  Result r;
  r.density = density.val();
  r.total = total.val();
  r.dy.assign(x.y.size(), 0.0);
  r.dmu.assign(x.mu.size(), 0.0);
  r.dL.resize(x.L.size());
  for (int i = 0; i < x.n * x.n; ++i) r.dL[(size_t)i] = L.data()[i].adj();
  return r;
}

template <bool Propto>
Result reference_all_active(const Inputs& x, double seed) {
  stan::math::nested_rev_autodiff nested;
  VarV y(x.n), mu(x.n);
  VarM L(x.n, x.n);
  for (int i = 0; i < x.n; ++i) {
    y(i) = x.y[(size_t)i];
    mu(i) = x.mu[(size_t)i];
  }
  for (int i = 0; i < x.n * x.n; ++i) L.data()[i] = x.L[(size_t)i];
  stan::math::var density =
      stan::math::multi_normal_cholesky_lpdf<Propto>(y, mu, L);
  stan::math::var total = density * seed;
  stan::math::grad(total.vi_);
  Result r;
  r.density = density.val();
  r.total = total.val();
  r.dy.resize(x.y.size());
  r.dmu.resize(x.mu.size());
  r.dL.resize(x.L.size());
  for (int i = 0; i < x.n; ++i) {
    r.dy[(size_t)i] = y(i).adj();
    r.dmu[(size_t)i] = mu(i).adj();
  }
  for (int i = 0; i < x.n * x.n; ++i) r.dL[(size_t)i] = L.data()[i].adj();
  return r;
}

template <bool Propto>
Result reference_vectorized_l(const Inputs& x, double seed) {
  stan::math::nested_rev_autodiff nested;
  std::vector<VecD> y((size_t)x.m, VecD(x.n));
  for (int k = 0; k < x.m; ++k)
    for (int i = 0; i < x.n; ++i) y[(size_t)k](i) = x.y[(size_t)k * x.n + i];
  Eigen::Map<const VecD> mu(x.mu.data(), x.n);
  VarM L(x.n, x.n);
  for (int i = 0; i < x.n * x.n; ++i) L.data()[i] = x.L[(size_t)i];
  stan::math::var density =
      stan::math::multi_normal_cholesky_lpdf<Propto>(y, mu, L);
  stan::math::var total = density * seed;
  stan::math::grad(total.vi_);
  Result r;
  r.density = density.val();
  r.total = total.val();
  r.dy.assign(x.y.size(), 0.0);
  r.dmu.assign(x.mu.size(), 0.0);
  r.dL.resize(x.L.size());
  for (int i = 0; i < x.n * x.n; ++i) r.dL[(size_t)i] = L.data()[i].adj();
  return r;
}

std::vector<double> sentinel(size_t n, double base) {
  std::vector<double> out(n);
  for (size_t i = 0; i < n; ++i)
    out[i] = base + 0.03125 * static_cast<double>(i % 7);
  return out;
}

Result run_direct(const Inputs& x, uint8_t variant, double seed,
                  const std::vector<double>& dy0,
                  const std::vector<double>& dmu0,
                  const std::vector<double>& dL0, bool connect_L = true,
                  stanli::Opcode opcode = stanli::OP_MULTI_NORMAL_CHOL_LPDF) {
  using namespace stanli;
  const Kernel* kernel = find_kernel(opcode);
  if (!kernel) throw std::runtime_error("MNC kernel missing");
  const std::vector<int> dims =
      testutil::vectorized_idata({}, x.n, {x.m, 1}, x.m > 1 ? 1 : 0);
  double density = std::numeric_limits<double>::quiet_NaN();
  // Every path stashes one partial per input element.
  std::vector<double> scratch(
      std::max<size_t>(1, x.y.size() + x.mu.size() + x.L.size()),
      std::numeric_limits<double>::quiet_NaN());
  Result r;
  r.dy = dy0;
  r.dmu = dmu0;
  r.dL = dL0;
  KernelCtx ctx;
  ctx.n_in = 3;
  ctx.in[0] = Desc{const_cast<double*>(x.y.data()), (int64_t)x.y.size()};
  ctx.in[1] = Desc{const_cast<double*>(x.mu.data()), (int64_t)x.mu.size()};
  ctx.in[2] = Desc{const_cast<double*>(x.L.data()), (int64_t)x.L.size()};
  ctx.out = Desc{&density, 1};
  ctx.variant = variant;
  ctx.scratch = scratch.data();
  ctx.idata = dims.data();
  ctx.n_idata = (int64_t)dims.size();
  ctx.in_adj[0] = Desc{r.dy.data(), (int64_t)r.dy.size()};
  ctx.in_adj[1] = Desc{r.dmu.data(), (int64_t)r.dmu.size()};
  ctx.in_adj[2] = Desc{connect_L ? r.dL.data() : nullptr, (int64_t)r.dL.size()};
  ctx.out_adj = seed;
  kernel->forward(ctx);
  kernel->backward(ctx);
  r.density = density;
  r.total = density * seed;
  return r;
}

void compare_direct(const std::string& tag, const Inputs& x, uint8_t variant,
                    double seed, const Result& want, bool y_active,
                    bool mu_active, bool L_active = true) {
  const std::vector<double> dy0 = sentinel(x.y.size(), 7.25);
  const std::vector<double> dmu0 = sentinel(x.mu.size(), -5.5);
  const std::vector<double> dL0 = sentinel(x.L.size(), 0.375);
  const Result got = run_direct(x, variant, seed, dy0, dmu0, dL0, L_active);
  expect_bits(tag + " density", got.density, want.density);
  expect_bits(tag + " total", got.total, want.total);
  for (size_t i = 0; i < got.dy.size(); ++i) {
    const double expected = y_active ? dy0[i] + want.dy[i] : dy0[i];
    expect_bits(tag + " dy[" + std::to_string(i) + "]", got.dy[i], expected);
  }
  for (size_t i = 0; i < got.dmu.size(); ++i) {
    const double expected = mu_active ? dmu0[i] + want.dmu[i] : dmu0[i];
    expect_bits(tag + " dmu[" + std::to_string(i) + "]", got.dmu[i], expected);
  }
  for (size_t i = 0; i < got.dL.size(); ++i)
    expect_bits(tag + " dL[" + std::to_string(i) + "]", got.dL[i],
                L_active ? dL0[i] + want.dL[i] : dL0[i]);
}

stanli::OpList fast_list(int n) {
  using namespace stanli;
  OpList g;
  const int y = g.add_slot(n, false);
  const int mu = g.add_slot(n, false);
  const int L = g.add_slot(n * n, true);
  const int density = g.add_slot(1, false);
  const int seed = g.add_slot(1, false);
  const int total = g.add_slot(1, false);
  const int op = stanli::testutil::add_density(
      g, OP_MULTI_NORMAL_CHOL_LPDF, {y, mu, L}, density,
      testutil::vectorized_idata({}, n, {1, 1}, 0));
  g.ops[(size_t)op].variant = 0x84u;
  g.add_op(OP_MUL, {density, seed}, total);
  g.result_slot = total;
  return g;
}

class Runner {
 public:
  explicit Runner(int n) : n_(n), ex_(fast_list(n)) {}

  Result gradient(const Inputs& x, double seed) {
    fill(x, seed);
    Result r;
    r.dL.resize((size_t)n_ * n_);
    r.total = ex_.gradient(r.dL.data());
    r.density = ex_.value_ptr(3)[0];
    return r;
  }

  Result value_only(const Inputs& x, double seed) {
    fill(x, seed);
    Result r;
    r.total = ex_.forward_value_only();
    r.density = ex_.value_ptr(3)[0];
    return r;
  }

 private:
  void fill(const Inputs& x, double seed) {
    std::copy(x.y.begin(), x.y.end(), ex_.value_ptr(0));
    std::copy(x.mu.begin(), x.mu.end(), ex_.value_ptr(1));
    std::copy(x.L.begin(), x.L.end(), ex_.value_ptr(2));
    ex_.value_ptr(4)[0] = seed;
  }

  int n_;
  stanli::OpListRunner ex_;
};

void compare_runner(const std::string& tag, const Result& got,
                    const Result& want, bool gradient) {
  expect_bits(tag + " density", got.density, want.density);
  expect_bits(tag + " total", got.total, want.total);
  if (gradient)
    for (size_t i = 0; i < got.dL.size(); ++i)
      expect_bits(tag + " dL[" + std::to_string(i) + "]", got.dL[i],
                  want.dL[i]);
}

int64_t scratch_for(uint8_t variant, int n, int m, int64_t y_len,
                    int64_t mu_len, int64_t L_len) {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_MULTI_NORMAL_CHOL_LPDF);
  if (!kernel || !kernel->scratch_size) return -1;
  const std::vector<int> dims =
      testutil::vectorized_idata({}, n, {m, 1}, m > 1 ? 1 : 0);
  Slot slots[4];
  slots[0].len = y_len;
  slots[1].len = mu_len;
  slots[2].len = L_len;
  slots[3].len = 1;
  Op op;
  op.opcode = OP_MULTI_NORMAL_CHOL_LPDF;
  op.variant = variant;
  op.in[0] = 0;
  op.in[1] = 1;
  op.in[2] = 2;
  op.n_in = 3;
  op.out = 3;
  op.idata = dims.data();
  op.n_idata = (int64_t)dims.size();
  return kernel->scratch_size(op, slots);
}

template <typename F>
std::string thrown(F&& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

std::string native_error(const Inputs& x) {
  return thrown([&] {
    const auto dy = sentinel(x.y.size(), 1.0);
    const auto dm = sentinel(x.mu.size(), 2.0);
    const auto dL = sentinel(x.L.size(), 3.0);
    (void)run_direct(x, 0x84u, 0.7, dy, dm, dL);
  });
}

std::string reference_error(const Inputs& x) {
  return thrown([&] { (void)reference_l_only<true>(x, 0.7); });
}

// OP_MULTI_NORMAL_LPDF is the only shape that reaches mn_eval's covariance
// overload. Non-unit output adjoint: the kernel seeds its nested tape with
// 1.0 and scales in the backward.
void check_multi_normal(const std::string& tag, int n, int m, uint8_t variant,
                        double seed, int scenario = 0, bool modern = false,
                        stanli::Opcode opcode = stanli::OP_MULTI_NORMAL_LPDF,
                        bool vectorized_mu = false) {
  using namespace stanli;
  Inputs x = inputs(n, m, 0.21);
  if (scenario == 1) x.y = x.mu;
  if (scenario == 2)
    for (double& v : x.L) v *= 1e-6;
  if (scenario == 3) x.y[0] = std::numeric_limits<double>::infinity();
  if (scenario == 4) x.y[0] = 1e200;
  if (vectorized_mu) {
    x.mu.resize(n * m);
    for (int k = 1; k < m; ++k)
      for (int i = 0; i < n; ++i) x.mu[k * n + i] = x.mu[i] + 0.03 * k;
  }
  Eigen::Map<const MatD> Lm(x.L.data(), n, n);
  const MatD Sm = opcode == OP_MULTI_NORMAL_CHOL_LPDF
                      ? MatD(Lm)
                      : MatD(Lm * Lm.transpose());
  const unsigned mask = variant & 0x3fu;
  const bool ay = mask & 1u, am = mask & 2u, aS = mask & 4u;
  const bool propto = (variant & 0x80u) != 0;

  OpList g;
  const int y = g.add_slot(n * m, ay);
  const int mu_size = vectorized_mu ? n * m : n;
  const int mu = g.add_slot(mu_size, am);
  const int S = g.add_slot(n * n, aS);
  const int density = g.add_slot(1, false);
  const int seed_slot = g.add_slot(1, false);
  const int total = g.add_slot(1, false);
  const int op =
      g.add_op(opcode, {y, mu, S}, density,
               testutil::vectorized_idata(
                   {}, n, {m, vectorized_mu ? m : 1},
                   (m != 1 ? 1 : 0) | (modern && vectorized_mu ? 2 : 0)));
  g.ops[(size_t)op].variant = variant;
  g.add_op(OP_MUL, {density, seed_slot}, total);
  g.result_slot = total;

  OpListRunner ex(std::move(g));
  auto fill = [&](int slot, bool param, const double* src, int len) {
    double* p = param ? ex.param_ptr(slot) : ex.value_ptr(slot);
    std::copy(src, src + len, p);
  };
  fill(y, ay, x.y.data(), n * m);
  fill(mu, am, x.mu.data(), mu_size);
  fill(S, aS, Sm.data(), n * n);
  ex.value_ptr(seed_slot)[0] = seed;
  std::vector<double> grad(
      (size_t)(ay ? n * m : 0) + (am ? mu_size : 0) + (aS ? n * n : 0), 0.0);
  const double got = ex.gradient(grad.data());
  ex.forward_value_only();
  const double value_only = ex.value_ptr(total)[0];
  std::vector<double> repeated(grad.size());
  const double again = ex.gradient(repeated.data());

  stan::math::nested_rev_autodiff nested;
  std::vector<VarV> yv((size_t)m, VarV(n));
  std::vector<VecD> yd((size_t)m, VecD(n));
  for (int k = 0; k < m; ++k)
    for (int i = 0; i < n; ++i) {
      yv[(size_t)k](i) = x.y[(size_t)k * n + i];
      yd[(size_t)k](i) = x.y[(size_t)k * n + i];
    }
  VarV muv(n);
  std::vector<VarV> muvs((size_t)m, VarV(n));
  std::vector<VecD> muds((size_t)m, VecD(n));
  if (vectorized_mu)
    for (int k = 0; k < m; ++k)
      for (int i = 0; i < n; ++i) {
        muvs[k](i) = x.mu[k * n + i];
        muds[k](i) = x.mu[k * n + i];
      }
  VarM Sv(n, n);
  for (int i = 0; i < n; ++i) muv(i) = x.mu[(size_t)i];
  for (int i = 0; i < n * n; ++i) Sv.data()[i] = Sm.data()[i];
  Eigen::Map<const VecD> mud(x.mu.data(), n);
  Eigen::Map<const MatD> Sd(Sm.data(), n, n);
  auto call = [&](auto&& a, auto&& b, auto&& c) {
    if (opcode == OP_MULTI_NORMAL_CHOL_LPDF)
      return propto ? stan::math::multi_normal_cholesky_lpdf<true>(a, b, c)
                    : stan::math::multi_normal_cholesky_lpdf<false>(a, b, c);
    return propto ? stan::math::multi_normal_lpdf<true>(a, b, c)
                  : stan::math::multi_normal_lpdf<false>(a, b, c);
  };
  auto dispatch = [&](auto&& yy) {
    if (vectorized_mu)
      return aS ? (am ? call(yy, muvs, Sv) : call(yy, muds, Sv))
                : (am ? call(yy, muvs, Sd) : call(yy, muds, Sd));
    return aS ? (am ? call(yy, muv, Sv) : call(yy, mud, Sv))
              : (am ? call(yy, muv, Sd) : call(yy, mud, Sd));
  };
  stan::math::var ref;
  if (m > 1)
    ref = ay ? dispatch(yv) : dispatch(yd);
  else
    ref = ay ? dispatch(yv[0]) : dispatch(yd[0]);
  stan::math::var scaled = ref * seed;
  stan::math::grad(scaled.vi_);

  // NaN payloads are not part of the density contract; all other values,
  // including signed zero and infinity, must agree bit for bit unless the
  // canonical propto L-only MNC kernel dispatched directly to Apple Accelerate.
#ifdef STANLI_ACCELERATE
  const bool accelerated = stanli::blas::active() && m == 1 &&
                           opcode == OP_MULTI_NORMAL_CHOL_LPDF && propto &&
                           !ay && !am && aS &&
                           n >= stanli::blas::thresholds().tri_inverse_min_n;
#else
  const bool accelerated = false;
#endif
  auto compare_exact = [&](const std::string& what, double a, double b) {
    if (!(std::isnan(a) && std::isnan(b))) expect_bits(what, a, b);
  };
  auto compare = [&](const std::string& what, double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return;
    if (accelerated) {
      if (bits(a) == bits(b)) return;
      if (std::isfinite(a) && std::isfinite(b) &&
          std::fabs(a - b) <= 1e-12 * std::max(1.0, std::fabs(b)))
        return;
    }
    expect_bits(what, a, b);
  };
  compare(tag + " total", got, scaled.val());
  compare(tag + " value only", value_only, scaled.val());
  compare_exact(tag + " reused total", again, got);
  for (size_t i = 0; i < grad.size(); ++i)
    compare_exact(tag + " reused gradient", repeated[i], grad[i]);
  size_t at = 0;
  if (ay)
    for (int k = 0; k < m; ++k)
      for (int i = 0; i < n; ++i)
        compare(tag + " dy" + std::to_string(k * n + i), grad[at++],
                yv[(size_t)k](i).adj());
  if (am)
    for (int i = 0; i < mu_size; ++i)
      compare(tag + " dmu" + std::to_string(i), grad[at++],
              vectorized_mu ? muvs[i / n](i % n).adj() : muv(i).adj());
  if (aS)
    for (int i = 0; i < n * n; ++i)
      compare(tag + " dS" + std::to_string(i), grad[at++], Sv.data()[i].adj());
}

void check_multi_normal_errors() {
  for (int scenario = 0; scenario < 7; ++scenario) {
    Inputs x = inputs(scenario == 6 ? 0 : 3, 1, 0.21);
    Eigen::Map<const MatD> L(x.L.data(), x.n, x.n);
    const MatD S = L * L.transpose();
    x.L.assign(S.data(), S.data() + S.size());
    if (scenario == 0) x.mu[1] = std::numeric_limits<double>::infinity();
    if (scenario == 1) x.y[1] = std::numeric_limits<double>::quiet_NaN();
    if (scenario == 2) x.L[1] += 1;
    if (scenario == 3) x.L[0] = -1;
    if (scenario == 4) x.L[0] = std::numeric_limits<double>::quiet_NaN();
    if (scenario == 5) std::fill(x.L.begin(), x.L.end(), 0.0);
    const auto native = thrown([&] {
      (void)run_direct(x, 7u, 1.0, std::vector<double>(x.y.size()),
                       std::vector<double>(x.mu.size()),
                       std::vector<double>(x.L.size()), true,
                       stanli::OP_MULTI_NORMAL_LPDF);
    });
    const auto ref = thrown([&] {
      Eigen::Map<const VecD> y(x.y.data(), x.n), mu(x.mu.data(), x.n);
      Eigen::Map<const MatD> sigma(x.L.data(), x.n, x.n);
      (void)stan::math::multi_normal_lpdf(y, mu, sigma);
    });
    check(!native.empty(), "mn invalid input rejected");
    check(native == ref, "mn invalid input message matches Stan");
  }
}

// Stan Math's single-vector overload on a tape, binding each argument as a
// var or a double by the activity mask, as a compiled model would.
struct MaskResult {
  double density = 0.0;
  std::vector<double> dy, dmu, dL;
  std::string error;
};

MaskResult reference_mask(const Inputs& x, unsigned mask, bool propto,
                          double seed) {
  MaskResult r;
  r.error = thrown([&] {
    stan::math::nested_rev_autodiff nested;
    const int n = x.n;
    VarV yv(n), muv(n);
    VarM Lv(n, n);
    for (int i = 0; i < n; ++i) {
      yv(i) = x.y[(size_t)i];
      muv(i) = x.mu[(size_t)i];
    }
    for (int i = 0; i < n * n; ++i) Lv.data()[i] = x.L[(size_t)i];
    Eigen::Map<const VecD> yd(x.y.data(), n), mud(x.mu.data(), n);
    Eigen::Map<const MatD> Ld(x.L.data(), n, n);
    auto call = [&](auto&& a, auto&& b, auto&& c) -> stan::math::var {
      return propto ? stan::math::multi_normal_cholesky_lpdf<true>(a, b, c)
                    : stan::math::multi_normal_cholesky_lpdf<false>(a, b, c);
    };
    auto with_l = [&](auto&& a, auto&& b) {
      return (mask & 4u) ? call(a, b, Lv) : call(a, b, Ld);
    };
    auto with_mu = [&](auto&& a) {
      return (mask & 2u) ? with_l(a, muv) : with_l(a, mud);
    };
    stan::math::var density = (mask & 1u) ? with_mu(yv) : with_mu(yd);
    stan::math::var total = density * seed;
    stan::math::grad(total.vi_);
    r.density = density.val();
    r.dy.resize((size_t)n);
    r.dmu.resize((size_t)n);
    r.dL.resize((size_t)n * n);
    for (int i = 0; i < n; ++i) {
      r.dy[(size_t)i] = yv(i).adj();
      r.dmu[(size_t)i] = muv(i).adj();
    }
    for (int i = 0; i < n * n; ++i) r.dL[(size_t)i] = Lv.data()[i].adj();
  });
  return r;
}

// One forward and backward of the kernel, as the executor binds it: inactive
// inputs have no adjoint buffer, active ones start from a nonzero sentinel,
// and scratch has the size that the kernel asks for.
MaskResult run_mask(const Inputs& x, uint8_t variant, double seed,
                    std::vector<double>* dy, std::vector<double>* dmu,
                    std::vector<double>* dL) {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_MULTI_NORMAL_CHOL_LPDF);
  const int64_t size = scratch_for(variant, x.n, 1, (int64_t)x.y.size(),
                                   (int64_t)x.mu.size(), (int64_t)x.L.size());
  std::vector<double> scratch((size_t)std::max<int64_t>(1, size),
                              std::numeric_limits<double>::quiet_NaN());
  const std::vector<int> dims = testutil::vectorized_idata({}, x.n, {1, 1}, 0);
  double density = std::numeric_limits<double>::quiet_NaN();
  KernelCtx ctx;
  ctx.n_in = 3;
  ctx.in[0] = Desc{const_cast<double*>(x.y.data()), (int64_t)x.y.size()};
  ctx.in[1] = Desc{const_cast<double*>(x.mu.data()), (int64_t)x.mu.size()};
  ctx.in[2] = Desc{const_cast<double*>(x.L.data()), (int64_t)x.L.size()};
  ctx.out = Desc{&density, 1};
  ctx.variant = variant;
  ctx.scratch = scratch.data();
  ctx.idata = dims.data();
  ctx.n_idata = (int64_t)dims.size();
  ctx.in_adj[0] = Desc{dy ? dy->data() : nullptr, (int64_t)x.y.size()};
  ctx.in_adj[1] = Desc{dmu ? dmu->data() : nullptr, (int64_t)x.mu.size()};
  ctx.in_adj[2] = Desc{dL ? dL->data() : nullptr, (int64_t)x.L.size()};
  ctx.out_adj = seed;
  MaskResult r;
  r.error = thrown([&] {
    kernel->forward(ctx);
    kernel->backward(ctx);
  });
  r.density = density;
  return r;
}

// Inputs that stress the arithmetic without leaving the overload's domain:
// Stan Math checks only mu and y, so a zero, negative or non-finite entry of
// L must give Stan Math's infinities and NaNs rather than an error.
Inputs direct_case(int n, int scenario) {
  Inputs x = inputs(n, 1, 0.37 + 0.1 * n);
  if (n == 0) return x;
  if (scenario == 1) x.y = x.mu;
  if (scenario == 2)
    for (double& v : x.L) v *= 1e-6;
  if (scenario == 3) x.L[(size_t)(n * n - 1)] = 0.0;
  if (scenario == 4) x.L[0] = -x.L[0];
  if (scenario == 5 && n > 1) x.L[1] = std::numeric_limits<double>::infinity();
  if (scenario == 6) x.L[0] = std::numeric_limits<double>::quiet_NaN();
  // The upper triangle is never read.
  if (scenario == 7 && n > 1) x.L[(size_t)n] = 1e300;
  if (scenario == 8) x.y[0] = 1e200;
  if (scenario == 9) x.y[0] = -std::numeric_limits<double>::infinity();
  return x;
}

void compare_mask(const std::string& tag, const Inputs& x, uint8_t variant,
                  double seed) {
  const unsigned mask = variant & 7u;
  const bool propto = (variant & 0x80u) != 0;
  const MaskResult want = reference_mask(x, mask, propto, seed);
  std::vector<double> dy = sentinel(x.y.size(), 7.25);
  std::vector<double> dmu = sentinel(x.mu.size(), -5.5);
  std::vector<double> dL = sentinel(x.L.size(), 0.375);
  const std::vector<double> dy0 = dy, dmu0 = dmu, dL0 = dL;
  const MaskResult got =
      run_mask(x, variant, seed, (mask & 1u) ? &dy : nullptr,
               (mask & 2u) ? &dmu : nullptr, (mask & 4u) ? &dL : nullptr);
  check(got.error == want.error, tag + " error matches Stan Math");
  if (!want.error.empty()) return;
  // NaN payloads are not part of the density contract.
  auto same = [&](const std::string& what, double a, double b) {
    if (!(std::isnan(a) && std::isnan(b))) expect_bits(tag + what, a, b);
  };
  same(" density", got.density, want.density);
  for (size_t i = 0; i < dy.size(); ++i)
    same(" dy" + std::to_string(i), dy[i],
         (mask & 1u) ? dy0[i] + want.dy[i] : dy0[i]);
  for (size_t i = 0; i < dmu.size(); ++i)
    same(" dmu" + std::to_string(i), dmu[i],
         (mask & 2u) ? dmu0[i] + want.dmu[i] : dmu0[i]);
  for (size_t i = 0; i < dL.size(); ++i)
    same(" dL" + std::to_string(i), dL[i],
         (mask & 4u) ? dL0[i] + want.dL[i] : dL0[i]);
}

// D = 0..5, 8 and 11 for every mask, propto setting, output adjoint and
// stress case. n = 1 and 2 also run with the fixed-size copy turned off, so
// both the small path and the dynamic path meet the same Stan Math oracle.
void check_direct_paths() {
  for (bool fixed : {true, false})
    for (int n : {0, 1, 2, 3, 4, 5, 8, 11}) {
      if (!fixed && n > 2) continue;
      stanli::set_fixed_small_matrices(fixed);
      for (unsigned mask = 0; mask < 8; ++mask)
        for (bool propto : {false, true})
          for (int scenario = 0; scenario < 10; ++scenario)
            for (double seed : {1.0, -0.73, 0.0, -0.0, 3e300}) {
              const uint8_t variant = mask | (propto ? 0x80u : 0u);
              const std::string tag = "direct n=" + std::to_string(n) +
                                      " variant=" + std::to_string(variant) +
                                      " case=" + std::to_string(scenario) +
                                      (fixed ? "" : " dynamic") +
                                      " seed=" + std::to_string(seed);
              compare_mask(tag, direct_case(n, scenario), variant, seed);
            }
    }
  stanli::set_fixed_small_matrices(true);
}

// The overload's checks in its order, for every mask: a non-finite mu is
// reported before a NaN y, and both before any arithmetic.
void check_direct_errors() {
  for (int n : {1, 3, 5})
    for (unsigned mask = 0; mask < 8; ++mask)
      for (bool propto : {false, true})
        for (int scenario = 0; scenario < 5; ++scenario) {
          Inputs x = inputs(n, 1, 0.1);
          const double nan = std::numeric_limits<double>::quiet_NaN();
          const double inf = std::numeric_limits<double>::infinity();
          if (scenario == 0) x.mu[0] = inf;
          if (scenario == 1) x.mu[(size_t)n - 1] = nan;
          if (scenario == 2) x.y[(size_t)n - 1] = nan;
          if (scenario == 3) {
            x.mu[0] = -inf;
            x.y[0] = nan;
          }
          if (scenario == 4) x.mu[0] = nan;
          const uint8_t variant = mask | (propto ? 0x80u : 0u);
          const MaskResult want = reference_mask(x, mask, propto, 1.0);
          std::vector<double> dy(x.y.size()), dmu(x.mu.size()), dL(x.L.size());
          const MaskResult got = run_mask(x, variant, 1.0, &dy, &dmu, &dL);
          const std::string tag = "direct error n=" + std::to_string(n) +
                                  " variant=" + std::to_string(variant) +
                                  " case=" + std::to_string(scenario);
          check(!want.error.empty(), tag + " Stan Math rejects");
          check(got.error == want.error, tag + " message matches Stan Math");
        }
}

}  // namespace

int main() {
  using namespace stanli;
  const double seed = -0.73;

  // Direct non-unit-seed calls pin every n*n partial (including the upper
  // triangle), += into prefilled adjoints, and non-null inactive y/mu adjoint
  // buffers. n=1 catches scalar-size Eigen branches; n=11 is gp_regr's
  // corpus dimension and exercises blocked matrix products.
  const Inputs one = inputs(1, 1, 0.2);
  compare_direct("native n=1", one, 0x84u, seed,
                 reference_l_only<true>(one, seed), false, false);
  compare_direct("native null L adj", one, 0x84u, seed,
                 reference_l_only<true>(one, seed), false, false, false);
  const Inputs eleven_a = inputs(11, 1, -0.4);
  const Inputs eleven_b = inputs(11, 1, 0.9);
  compare_direct("native n=11", eleven_a, 0x84u, seed,
                 reference_l_only<true>(eleven_a, seed), false, false);

  // Empty inputs return a connected-type literal zero without touching any
  // adjoint. Keep the native empty branch aligned with the same Stan Math
  // instantiation.
  const Inputs empty = inputs(0, 1, 0.0);
  compare_direct("native empty", empty, 0x84u, seed,
                 reference_l_only<true>(empty, seed), false, false);

  // A value-only call may leave old partials in scratch, but the next
  // gradient must run a complete forward and replace all of them.
  Runner runner(11);
  const Result ref_a = reference_l_only<true>(eleven_a, seed);
  const Result ref_b = reference_l_only<true>(eleven_b, seed);
  compare_runner("reuse gradient a", runner.gradient(eleven_a, seed), ref_a,
                 true);
  compare_runner("reuse value-only b", runner.value_only(eleven_b, seed), ref_b,
                 false);
  compare_runner("reuse gradient b", runner.gradient(eleven_b, seed), ref_b,
                 true);
  compare_runner("reuse gradient a again", runner.gradient(eleven_a, seed),
                 ref_a, true);

  // Every path keeps one partial per input element, so the scratch size,
  // and with it a structured loop's class for the call, does not depend on
  // the activity mask, propto, the array layout or fixed_small_matrices().
  for (uint8_t variant : {0x84u, 0x04u, 0x85u, 0x00u, 0x07u, 0x86u, 0xC4u})
    check(scratch_for(variant, 11, 1, 11, 11, 121) == 143,
          "single vector variant " + std::to_string(variant) +
              " gets 2n+n*n scratch");
  check(scratch_for(0x84u, 11, 2, 22, 11, 121) == 154,
        "vectorized y gets one partial per element");
  check(scratch_for(0x84u, 11, 1, 11, 10, 121) == 142,
        "malformed mu gets one partial per element");
  for (bool fixed : {true, false}) {
    set_fixed_small_matrices(fixed);
    check(scratch_for(0x85u, 2, 1, 2, 2, 4) == 8,
          "n=2 scratch does not depend on fixed_small_matrices");
  }
  stanli::set_fixed_small_matrices(true);

  // Functional oracles accompany the sizing sentinels: non-propto and the
  // hier_2pl all-active contract on the direct path, and the vectorized-y
  // overload on the generic path.
  const Inputs three = inputs(3, 1, 0.35);
  compare_direct("direct non-propto", three, 0x04u, seed,
                 reference_l_only<false>(three, seed), false, false);
  compare_direct("direct hier activity", three, 0x07u, seed,
                 reference_all_active<false>(three, seed), true, true);
  const Inputs vectorized = inputs(3, 2, -0.15);
  compare_direct("generic vectorized", vectorized, 0x84u, seed,
                 reference_vectorized_l<true>(vectorized, seed), false, false);

  // Preserve the exact observable checks of the pinned single-vector
  // overload on invalid data as well as its finite path.
  Inputs bad_mu = inputs(3, 1, 0.1);
  bad_mu.mu[1] = std::numeric_limits<double>::infinity();
  const std::string native_mu = native_error(bad_mu);
  const std::string reference_mu = reference_error(bad_mu);
  check(!native_mu.empty(), "native rejects infinite mu");
  check(native_mu == reference_mu, "infinite mu error matches Stan Math");
  Inputs bad_y = inputs(3, 1, 0.1);
  bad_y.y[2] = std::numeric_limits<double>::quiet_NaN();
  const std::string native_y = native_error(bad_y);
  const std::string reference_y = reference_error(bad_y);
  check(!native_y.empty(), "native rejects NaN y");
  check(native_y == reference_y, "NaN y error matches Stan Math");

  check_multi_normal("mn all active", 3, 1, 0x07u, seed);
  check_multi_normal("mn sigma only propto", 3, 1, 0x84u, seed);
  check_multi_normal("mn vectorized", 3, 2, 0x87u, seed);
  check_multi_normal_errors();
  for (int n : {1, 3, 8})
    for (int m : {2, 5})
      for (unsigned mask = 0; mask < 8; ++mask)
        for (bool propto : {false, true})
          for (bool vectorized_mu : {false, true})
            for (auto opcode :
                 {OP_MULTI_NORMAL_LPDF, OP_MULTI_NORMAL_CHOL_LPDF})
              for (double weight : {0.0, -0.0, -1.3, 1e308, 1e-308,
                                    std::numeric_limits<double>::infinity()}) {
                const uint8_t variant =
                    mask | (propto ? 0x80u : (mask == 0 ? 0x40u : 0u));
                check_multi_normal("vectorized bindings", n, m, variant, weight,
                                   0, true, opcode, vectorized_mu);
              }
  for (int n : {1, 2, 3, 8})
    for (unsigned mask = 0; mask < 8; ++mask)
      for (bool propto : {false, true})
        for (int scenario = 0; scenario < 5; ++scenario)
          for (double weight : {0.0, -0.0, 1.0, -1.3, 1e308, 1e-308,
                                std::numeric_limits<double>::infinity()}) {
            // Bit 6 distinguishes the all-inactive full-density contract
            // from legacy variant zero (which means all active).
            const uint8_t variant =
                mask | (propto ? 0x80u : (mask == 0 ? 0x40u : 0u));
            const std::string tag = "mn n=" + std::to_string(n) +
                                    " mask=" + std::to_string(variant) +
                                    " case=" + std::to_string(scenario);
            check_multi_normal(tag, n, 1, variant, weight, scenario, true);
          }

  check_direct_paths();
  check_direct_errors();

  // The executor's route through the single-vector direct path: value-only
  // and gradient calls, reuse, and every mask and propto setting. n=64 is
  // the BLAS threshold's size; an op list built here skips the passes that
  // lowering runs, so it runs the plain kernel. test_dense_blas checks that
  // lowering keeps every mask except the propto L-only form off the BLAS
  // kernel.
  for (int n : {1, 2, 3, 4, 5, 8, 64})
    for (unsigned mask = 0; mask < 8; ++mask)
      for (bool propto : {false, true})
        for (int scenario = 0; scenario < (n == 64 ? 1 : 5); ++scenario)
          for (double weight : {1.0, -1.3, 0.0, -0.0}) {
            const uint8_t variant =
                mask | (propto ? 0x80u : (mask == 0 ? 0x40u : 0u));
            const std::string tag = "mnc n=" + std::to_string(n) +
                                    " variant=" + std::to_string(variant) +
                                    " case=" + std::to_string(scenario);
            check_multi_normal(tag, n, 1, variant, weight, scenario, true,
                               OP_MULTI_NORMAL_CHOL_LPDF);
          }

  return finish("test_mnc");
}
