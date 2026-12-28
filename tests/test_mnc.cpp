// multi_normal_cholesky's single-vector direct path transcribes the pinned
// Stan Math overload for every activity mask and keeps its double partials
// in scratch. Pin its exact value and gradient against Stan Math's tape,
// reuse one Executor across value-only and gradient calls. A call with an
// array of vectors runs runtime/stdlib/matrix instead (test_stdlib_matrix).
#include "density_ops.hpp"
#include "expect.hpp"

#include "oplist.hpp"
#ifdef STANLI_ACCELERATE
#include <stanli/dense_blas.hpp>
#endif
#include <stanli/optable.hpp>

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

// The kernels keep Stan Math's checks, branches and non-finite results but
// not its rounding: they solve where Stan Math multiplies by an explicit
// inverse. A finite value must lie within 1e-12 of Stan Math's, relative to
// the larger of 1 and its magnitude (the worst measured is 3.9e-13 relative,
// on a gradient entry with cancellation); a non-finite one must match it,
// apart from a NaN's payload.
void expect_close(const std::string& what, double got, double want) {
  if (std::isnan(got) && std::isnan(want)) return;
  if (std::isfinite(got) && std::isfinite(want) &&
      std::fabs(got - want) <= 1e-12 * std::max(1.0, std::fabs(want)))
    return;
  expect_bits(what, got, want);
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
  expect_close(tag + " density", got.density, want.density);
  expect_close(tag + " total", got.total, want.total);
  for (size_t i = 0; i < got.dy.size(); ++i) {
    const double expected = y_active ? dy0[i] + want.dy[i] : dy0[i];
    expect_close(tag + " dy[" + std::to_string(i) + "]", got.dy[i], expected);
  }
  for (size_t i = 0; i < got.dmu.size(); ++i) {
    const double expected = mu_active ? dmu0[i] + want.dmu[i] : dmu0[i];
    expect_close(tag + " dmu[" + std::to_string(i) + "]", got.dmu[i], expected);
  }
  for (size_t i = 0; i < got.dL.size(); ++i)
    expect_close(tag + " dL[" + std::to_string(i) + "]", got.dL[i],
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
  expect_close(tag + " density", got.density, want.density);
  expect_close(tag + " total", got.total, want.total);
  if (gradient)
    for (size_t i = 0; i < got.dL.size(); ++i)
      expect_close(tag + " dL[" + std::to_string(i) + "]", got.dL[i],
                   want.dL[i]);
}

int64_t scratch_for(uint8_t variant, int n, int m, int64_t y_len,
                    int64_t mu_len, int64_t L_len) {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_MULTI_NORMAL_CHOL_LPDF);
  if (!kernel || !kernel->scratch_size) return -1;
  const std::vector<int> dims =
      testutil::vectorized_idata({}, n, {m, 1}, m > 1 ? 1 : 0);
  KernelShape op;
  op.in_len[0] = y_len;
  op.in_len[1] = mu_len;
  op.in_len[2] = L_len;
  op.out_len = 1;
  op.opcode = OP_MULTI_NORMAL_CHOL_LPDF;
  op.variant = variant;
  op.n_in = 3;
  op.idata = dims.data();
  op.n_idata = (int64_t)dims.size();
  return kernel->scratch_size(op);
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

// One y and one mu through an executor, against Stan Math's tape, with a
// non-unit output adjoint.
void check_multi_normal(const std::string& tag, int n, uint8_t variant,
                        double seed, int scenario = 0,
                        stanli::Opcode opcode = stanli::OP_MULTI_NORMAL_LPDF) {
  using namespace stanli;
  const int m = 1;
  Inputs x = inputs(n, m, 0.21);
  if (scenario == 1) x.y = x.mu;
  if (scenario == 2)
    for (double& v : x.L) v *= 1e-6;
  if (scenario == 3) x.y[0] = std::numeric_limits<double>::infinity();
  if (scenario == 4) x.y[0] = 1e200;
  Eigen::Map<const MatD> Lm(x.L.data(), n, n);
  const MatD Sm = opcode == OP_MULTI_NORMAL_CHOL_LPDF
                      ? MatD(Lm)
                      : MatD(Lm * Lm.transpose());
  const unsigned mask = variant & 0x3fu;
  const bool ay = mask & 1u, am = mask & 2u, aS = mask & 4u;
  const bool propto = (variant & 0x80u) != 0;

  OpList g;
  const int y = g.add_slot(n, ay);
  const int mu = g.add_slot(n, am);
  const int S = g.add_slot(n * n, aS);
  const int density = g.add_slot(1, false);
  const int seed_slot = g.add_slot(1, false);
  const int total = g.add_slot(1, false);
  const int op = g.add_op(opcode, {y, mu, S}, density,
                          testutil::vectorized_idata({}, n, {m, 1}, 0));
  g.ops[(size_t)op].variant = variant;
  g.add_op(OP_MUL, {density, seed_slot}, total);
  g.result_slot = total;

  OpListRunner ex(std::move(g));
  auto fill = [&](int slot, bool param, const double* src, int len) {
    double* p = param ? ex.param_ptr(slot) : ex.value_ptr(slot);
    std::copy(src, src + len, p);
  };
  fill(y, ay, x.y.data(), n);
  fill(mu, am, x.mu.data(), n);
  fill(S, aS, Sm.data(), n * n);
  ex.value_ptr(seed_slot)[0] = seed;
  std::vector<double> grad(
      (size_t)(ay ? n : 0) + (am ? n : 0) + (aS ? n * n : 0), 0.0);
  const double got = ex.gradient(grad.data());
  ex.forward_value_only();
  const double value_only = ex.value_ptr(total)[0];
  std::vector<double> repeated(grad.size());
  const double again = ex.gradient(repeated.data());

  stan::math::nested_rev_autodiff nested;
  VarV yv(n), muv(n);
  for (int i = 0; i < n; ++i) {
    yv(i) = x.y[(size_t)i];
    muv(i) = x.mu[(size_t)i];
  }
  VarM Sv(n, n);
  for (int i = 0; i < n * n; ++i) Sv.data()[i] = Sm.data()[i];
  Eigen::Map<const VecD> yd(x.y.data(), n), mud(x.mu.data(), n);
  Eigen::Map<const MatD> Sd(Sm.data(), n, n);
  auto call = [&](auto&& a, auto&& b, auto&& c) {
    if (opcode == OP_MULTI_NORMAL_CHOL_LPDF)
      return propto ? stan::math::multi_normal_cholesky_lpdf<true>(a, b, c)
                    : stan::math::multi_normal_cholesky_lpdf<false>(a, b, c);
    return propto ? stan::math::multi_normal_lpdf<true>(a, b, c)
                  : stan::math::multi_normal_lpdf<false>(a, b, c);
  };
  auto dispatch = [&](auto&& yy) {
    return aS ? (am ? call(yy, muv, Sv) : call(yy, mud, Sv))
              : (am ? call(yy, muv, Sd) : call(yy, mud, Sd));
  };
  stan::math::var ref = ay ? dispatch(yv) : dispatch(yd);
  stan::math::var scaled = ref * seed;
  stan::math::grad(scaled.vi_);

  // A run repeats its own bits; against Stan Math it meets expect_close.
  auto compare_exact = [&](const std::string& what, double a, double b) {
    if (!(std::isnan(a) && std::isnan(b))) expect_bits(what, a, b);
  };
  const auto compare = expect_close;
  compare(tag + " total", got, scaled.val());
  compare(tag + " value only", value_only, scaled.val());
  compare_exact(tag + " reused total", again, got);
  for (size_t i = 0; i < grad.size(); ++i)
    compare_exact(tag + " reused gradient", repeated[i], grad[i]);
  size_t at = 0;
  if (ay)
    for (int i = 0; i < n; ++i)
      compare(tag + " dy" + std::to_string(i), grad[at++], yv(i).adj());
  if (am)
    for (int i = 0; i < n; ++i)
      compare(tag + " dmu" + std::to_string(i), grad[at++], muv(i).adj());
  if (aS)
    for (int i = 0; i < n * n; ++i)
      compare(tag + " dS" + std::to_string(i), grad[at++], Sv.data()[i].adj());
}

void check_multi_normal_errors() {
  for (int n : {3, 9, 12, 16})
    for (int scenario = 0; scenario < 7; ++scenario) {
      Inputs x = inputs(scenario == 6 ? 0 : n, 1, 0.21);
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

// A call whose lengths do not match leaves the fast paths and raises Stan
// Math's error for the same arguments.
void check_shape_errors() {
  using namespace stanli;
  for (auto opcode : {OP_MULTI_NORMAL_LPDF, OP_MULTI_NORMAL_CHOL_LPDF})
    for (int scenario = 0; scenario < 2; ++scenario) {
      Inputs x = inputs(3, 1, 0.1);
      Eigen::Map<const MatD> L(x.L.data(), x.n, x.n);
      if (opcode == OP_MULTI_NORMAL_LPDF) {
        const MatD S = L * L.transpose();
        x.L.assign(S.data(), S.data() + S.size());
      }
      if (scenario == 0) x.mu.pop_back();
      if (scenario == 1) x.L.resize(6);
      const auto native = thrown([&] {
        (void)run_direct(x, 7u, 1.0, std::vector<double>(x.y.size()),
                         std::vector<double>(x.mu.size()),
                         std::vector<double>(x.L.size()), true, opcode);
      });
      const auto ref = thrown([&] {
        Eigen::Map<const VecD> y(x.y.data(), x.n);
        Eigen::Map<const VecD> mu(x.mu.data(), (int64_t)x.mu.size());
        Eigen::Map<const MatD> sigma(x.L.data(), x.n,
                                     (int64_t)x.L.size() / x.n);
        if (opcode == OP_MULTI_NORMAL_LPDF)
          (void)stan::math::multi_normal_lpdf(y, mu, sigma);
        else
          (void)stan::math::multi_normal_cholesky_lpdf(y, mu, sigma);
      });
      const std::string tag =
          std::string(opcode == OP_MULTI_NORMAL_LPDF ? "mn" : "mnc") +
          " shape case=" + std::to_string(scenario);
      check(!native.empty(), tag + " rejected");
      check(native == ref, tag + " message matches Stan Math: " + native);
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
  // 0 / 0: Stan Math solves a one-column matrix, which gives NaN, where the
  // triangular solve of a vector would skip the zero and give 0. With data
  // L and propto, that NaN is the whole density.
  if (scenario == 10) {
    x.y = x.mu;
    std::fill(x.L.begin(), x.L.end(), 0.0);
  }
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
  auto same = [&](const std::string& what, double a, double b) {
    expect_close(tag + what, a, b);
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
// stress case, against the Stan Math oracle. With n = 1, scenario 10 is
// L = [0] and y = mu.
void check_direct_paths() {
  for (int n : {0, 1, 2, 3, 4, 5, 8, 9, 11})
    for (unsigned mask = 0; mask < 8; ++mask)
      for (bool propto : {false, true})
        for (int scenario = 0; scenario < 11; ++scenario)
          for (double seed : {1.0, -0.73, 0.0, -0.0, 3e300}) {
            const uint8_t variant = mask | (propto ? 0x80u : 0u);
            const std::string tag = "direct n=" + std::to_string(n) +
                                    " variant=" + std::to_string(variant) +
                                    " case=" + std::to_string(scenario) +
                                    " seed=" + std::to_string(seed);
            compare_mask(tag, direct_case(n, scenario), variant, seed);
          }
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
  // the activity mask, propto or the array layout.
  for (uint8_t variant : {0x84u, 0x04u, 0x85u, 0x00u, 0x07u, 0x86u, 0xC4u})
    check(scratch_for(variant, 11, 1, 11, 11, 121) == 143,
          "single vector variant " + std::to_string(variant) +
              " gets 2n+n*n scratch");
  check(scratch_for(0x84u, 11, 2, 22, 11, 121) == 154,
        "vectorized y gets one partial per element");
  check(scratch_for(0x84u, 11, 1, 11, 10, 121) == 142,
        "malformed mu gets one partial per element");
  check(scratch_for(0x85u, 2, 1, 2, 2, 4) == 8, "n=2 gets 2n+n*n scratch");

  // Functional oracles accompany the sizing sentinels: non-propto and the
  // hier_2pl all-active contract on the direct path.
  const Inputs three = inputs(3, 1, 0.35);
  compare_direct("direct non-propto", three, 0x04u, seed,
                 reference_l_only<false>(three, seed), false, false);
  compare_direct("direct hier activity", three, 0x07u, seed,
                 reference_all_active<false>(three, seed), true, true);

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

  check_multi_normal("mn all active", 3, 0x07u, seed);
  check_multi_normal("mn sigma only propto", 3, 0x84u, seed);
  check_multi_normal_errors();
  check_shape_errors();
  for (int n : {1, 2, 3, 8, 9, 12, 16})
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
            check_multi_normal(tag, n, variant, weight, scenario);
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
            check_multi_normal(tag, n, variant, weight, scenario,
                               OP_MULTI_NORMAL_CHOL_LPDF);
          }

  // Regression: summing log(L_ii) preserves small nonzero log_det when
  // multiplying L_00 * L_11 would round to 1.0 (e.g. 1 + 2^-27 and 1 - 2^-27).
  {
    const double eps = std::ldexp(1.0, -27);
    Inputs cancel;
    cancel.n = 2;
    cancel.m = 1;
    cancel.y = {0.0, 0.0};
    cancel.mu = {0.0, 0.0};
    cancel.L = {1.0 + eps, 0.0, 0.0, 1.0 - eps};
    const auto got = run_direct(cancel, 0x84u, 1.0, sentinel(2, 1.0),
                                sentinel(2, 2.0), sentinel(4, 3.0));
    const double want = -(std::log(1.0 + eps) + std::log(1.0 - eps));
    check(std::fabs(got.density - want) <= 1e-18,
          "mnc cancellation log_det preserved");
  }

  // Exercise the dense BLAS multi_normal path (n = 96) across normal scale,
  // extreme scales that force the two-pass condition fallback, near-singular
  // conditioning, and an asymmetric covariance matrix.
  {
    constexpr int n = 96;
    for (int mode : {0, 1, 2, 3}) {
      Inputs x;
      x.n = n;
      x.m = 1;
      x.y.resize(n);
      x.mu.resize(n);
      x.L.assign((size_t)n * n, 0.0);
      const double diag = mode == 1 ? 1e160 : (mode == 2 ? 1e-160 : 2.0);
      for (int i = 0; i < n; ++i) {
        x.y[(size_t)i] = (mode == 1 ? 1e80 : (mode == 2 ? 1e-80 : 1.0)) *
                         std::sin(0.13 * (i + 1));
        x.mu[(size_t)i] = (mode == 1 ? 1e80 : (mode == 2 ? 1e-80 : 1.0)) *
                          std::cos(0.07 * (i + 2));
        x.L[(size_t)i * n + i] = diag;
      }
      if (mode == 0) {
        for (int j = 0; j < n; ++j)
          for (int i = j + 1; i < n; ++i) {
            const double v = 0.05 * std::exp(-0.2 * (i - j));
            x.L[(size_t)j * n + i] = v;
            x.L[(size_t)i * n + j] = v;
          }
      }
      if (mode == 3) {
        x.L[0] = 1.0;
        x.L[(size_t)n * n - 1] = 1e-14;
      }
      const auto got = run_direct(x, 0x86u, 1.0, std::vector<double>(n, 0.0),
                                  std::vector<double>(n, 0.0),
                                  std::vector<double>((size_t)n * n, 0.0), true,
                                  OP_MULTI_NORMAL_LPDF);
      Eigen::Map<const VecD> y(x.y.data(), n), mu(x.mu.data(), n);
      Eigen::Map<const MatD> S(x.L.data(), n, n);
      stan::math::nested_rev_autodiff nested;
      VarV muv(n);
      for (int i = 0; i < n; ++i) muv(i) = x.mu[(size_t)i];
      VarM Sv(n, n);
      for (int i = 0; i < n * n; ++i) Sv.data()[i] = x.L[(size_t)i];
      stan::math::var ref = stan::math::multi_normal_lpdf<true>(y, muv, Sv);
      stan::math::grad(ref.vi_);
      const std::string tag = "mn n=96 mode=" + std::to_string(mode);
      expect_close(tag + " density", got.density, ref.val());
      for (int i = 0; i < n; ++i)
        expect_close(tag + " dmu" + std::to_string(i), got.dmu[(size_t)i],
                     muv(i).adj());
      for (int i = 0; i < n * n; ++i)
        expect_close(tag + " dS" + std::to_string(i), got.dL[(size_t)i],
                     Sv.data()[i].adj());
    }
    Inputs asym;
    asym.n = n;
    asym.m = 1;
    asym.y.assign(n, 0.0);
    asym.mu.assign(n, 0.0);
    asym.L.assign((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) asym.L[(size_t)i * n + i] = 1.0;
    asym.L[(size_t)17 * n + 53] = 1.0;
    const auto err_got = thrown([&] {
      (void)run_direct(asym, 0x86u, 1.0, std::vector<double>(n, 0.0),
                       std::vector<double>(n, 0.0),
                       std::vector<double>((size_t)n * n, 0.0), true,
                       OP_MULTI_NORMAL_LPDF);
    });
    const auto err_ref = thrown([&] {
      Eigen::Map<const VecD> y(asym.y.data(), n), mu(asym.mu.data(), n);
      Eigen::Map<const MatD> S(asym.L.data(), n, n);
      (void)stan::math::multi_normal_lpdf<true>(y, mu, S);
    });
    check(!err_got.empty() && err_got == err_ref,
          "mn n=96 asymmetric error matches Stan Math");
  }

  // Direct tail_density_bwd<3> edge parity across overwrite/unit flags,
  // signed zero, 0*Inf->NaN, skipped slots, aliasing, and lengths 0..65.
  {
    using namespace stanli;
    const Kernel* kernel = find_kernel(OP_MULTI_NORMAL_CHOL_LPDF);
    const double inf = std::numeric_limits<double>::infinity();
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    auto bits = [](double v) {
      uint64_t u = 0;
      std::memcpy(&u, &v, sizeof(u));
      return u;
    };
    auto same_bits = [&](double a, double b) {
      return (std::isnan(a) && std::isnan(b)) || bits(a) == bits(b);
    };
    for (int n : {0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 65}) {
      const int64_t len[3] = {n, n, (n + 1) / 2};
      const int64_t total = len[0] + len[1] + len[2];
      std::vector<double> scratch((size_t)std::max<int64_t>(1, total));
      for (int64_t i = 0; i < total; ++i) {
        const int r = (int)(i % 7);
        scratch[(size_t)i] = r == 0   ? -0.0
                             : r == 1 ? 0.0
                             : r == 2 ? inf
                             : r == 3 ? -inf
                             : r == 4 ? qnan
                                      : 0.25 * (double)(i - 3);
      }
      for (double w : {1.0, -1.0, 0.0, -0.0, 2.5}) {
        for (int ow = 0; ow < 2; ++ow) {
          for (int alias = 0; alias < 2; ++alias) {
            std::vector<double> a0((size_t)n, -0.0), a1((size_t)n, 1.5),
                a2((size_t)len[2], -2.25);
            for (int i = 0; i < n; ++i) a0[(size_t)i] = (i & 1) ? -0.0 : 0.75;
            auto r0 = a0, r1 = a1, r2 = a2;
            KernelCtx ctx;
            ctx.n_in = 3;
            ctx.scratch = scratch.data();
            ctx.out_adj = w;
            ctx.unit_seed = ow ? kCtxAdjOverwrite : 0;
            for (int k = 0; k < 3; ++k) ctx.in[k] = Desc{nullptr, len[k]};
            ctx.in_adj[0] = Desc{n ? a0.data() : nullptr, len[0]};
            ctx.in_adj[1] =
                Desc{n ? (alias ? a0.data() : a1.data()) : nullptr, len[1]};
            ctx.in_adj[2] =
                Desc{(len[2] && !alias) ? a2.data() : nullptr, len[2]};
            kernel->backward(ctx);

            const double* s = scratch.data();
            auto ref_slot = [&](std::vector<double>& d, int64_t m) {
              for (int64_t i = 0; i < m; ++i) {
                const double t = w * s[i];
                d[(size_t)i] = ow ? t : (d[(size_t)i] + t);
              }
            };
            ref_slot(r0, len[0]);
            s += len[0];
            ref_slot(alias ? r0 : r1, len[1]);
            s += len[1];
            if (!alias) ref_slot(r2, len[2]);
            for (int i = 0; i < n; ++i) {
              check(same_bits(a0[(size_t)i], r0[(size_t)i]),
                    "tail_density_bwd slot0");
              if (!alias)
                check(same_bits(a1[(size_t)i], r1[(size_t)i]),
                      "tail_density_bwd slot1");
            }
            for (int64_t i = 0; i < len[2]; ++i)
              check(same_bits(a2[(size_t)i], r2[(size_t)i]),
                    "tail_density_bwd slot2");
          }
        }
      }
    }
  }

  return finish("test_mnc");
}
