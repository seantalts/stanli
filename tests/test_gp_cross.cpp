// Cross gp_exp_quad_cov(x1, x2, sigma, l): the direct OP_GP_COV path must
// equal Stan Math's prim template, differentiated on a nested tape, in every
// bit. Two oracles: every hyperparameter var (as the retained stanli path
// binds them) and the inactive ones double (as CmdStan passes data).
#include "expect.hpp"

#include <stanli/optable.hpp>
#include <stan/math.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using stanli::Desc;
using stanli::GpCovMode;
using stanli::KernelCtx;
using Var = stan::math::var;
using VecD = Eigen::VectorXd;
using VarV = Eigen::Matrix<Var, -1, 1>;
using VarM = Eigen::Matrix<Var, -1, -1>;

constexpr double kInit = 0.125;  // nonzero starting adjoint for every input
int oracle_splits = 0;

bool bits_equal(double got, double want) {
  return same_bits(got, want) || both_nan(got, want);
}

void expect_bits(const std::string& what, double got, double want) {
  if (bits_equal(got, want)) return;
  if (++failures < 40)
    std::printf("FAIL %s: %.17g != %.17g\n", what.c_str(), got, want);
}

struct Case {
  int n1 = 0, n2 = 0, d = 1;
  std::vector<double> x1, x2, seed;
  double sigma = 1.3, l = 0.7;
  std::string tag;
};

std::vector<VecD> points(const std::vector<double>& x, int n, int d) {
  std::vector<VecD> p((size_t)n, VecD(d));
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < d; ++k) p[(size_t)i](k) = x[(size_t)(i * d + k)];
  return p;
}
std::vector<VarV> var_points(const std::vector<double>& x, int n, int d) {
  std::vector<VarV> p((size_t)n, VarV(d));
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < d; ++k) p[(size_t)i](k) = x[(size_t)(i * d + k)];
  return p;
}

struct Adjoints {
  std::vector<double> x1, x2;
  double sigma = kInit, l = kInit;
};

// active bits: 1 x1, 2 x2, 4 sigma, 8 l. `all_var` binds every
// hyperparameter as var; otherwise an inactive one is double.
Adjoints oracle(const Case& c, int active, bool all_var) {
  Adjoints r;
  r.x1.assign(c.x1.size(), kInit);
  r.x2.assign(c.x2.size(), kInit);
  if (c.n1 == 0 || c.n2 == 0) return r;
  stan::math::nested_rev_autodiff nested;
  Var sigma = c.sigma, l = c.l;
  std::vector<VarV> vx1, vx2;
  const bool sv = all_var || (active & 4), lv = all_var || (active & 8);
  const auto run = [&](const auto& p1, const auto& p2) {
    VarM cov;
    if (sv && lv)
      cov = stan::math::gp_exp_quad_cov(p1, p2, sigma, l);
    else if (sv)
      cov = stan::math::gp_exp_quad_cov(p1, p2, sigma, c.l);
    else if (lv)
      cov = stan::math::gp_exp_quad_cov(p1, p2, c.sigma, l);
    else
      cov = stan::math::gp_exp_quad_cov(p1, p2, c.sigma, c.l);
    const Var obj = stan::math::sum(stan::math::elt_multiply(
        cov, Eigen::Map<const Eigen::MatrixXd>(c.seed.data(), c.n1, c.n2)));
    stan::math::grad(obj.vi_);
  };
  const auto with_x2 = [&](const auto& p1) {
    if (active & 2) {
      vx2 = var_points(c.x2, c.n2, c.d);
      run(p1, vx2);
    } else {
      run(p1, points(c.x2, c.n2, c.d));
    }
  };
  if (active & 1) {
    vx1 = var_points(c.x1, c.n1, c.d);
    with_x2(vx1);
  } else {
    with_x2(points(c.x1, c.n1, c.d));
  }
  for (size_t i = 0; i < vx1.size(); ++i)
    for (int k = 0; k < c.d; ++k) r.x1[i * c.d + k] += vx1[i](k).adj();
  for (size_t i = 0; i < vx2.size(); ++i)
    for (int k = 0; k < c.d; ++k) r.x2[i * c.d + k] += vx2[i](k).adj();
  if (active & 4) r.sigma += sigma.adj();
  if (active & 8) r.l += l.adj();
  return r;
}

// Runs the kernel. `offset` shifts the location arrays by one double so the
// Maps over them are not 16-byte aligned.
void run_kernel(const Case& c, int active, stanli::KernelState* state,
                bool offset, std::vector<double>& out, Adjoints& r) {
  std::vector<double> x1buf(c.x1.size() + 1), x2buf(c.x2.size() + 1);
  const size_t o = offset ? 1 : 0;
  std::copy(c.x1.begin(), c.x1.end(), x1buf.begin() + o);
  std::copy(c.x2.begin(), c.x2.end(), x2buf.begin() + o);
  double sigma = c.sigma, l = c.l;
  r.x1.assign(c.x1.size(), kInit);
  r.x2.assign(c.x2.size(), kInit);
  r.sigma = r.l = kInit;
  out.assign((size_t)c.n1 * c.n2, -7.0);
  std::vector<double> seed = c.seed;
  int idata[] = {c.n1, c.d, c.n2};
  KernelCtx ctx;
  ctx.n_in = 4;
  ctx.idata = idata;
  ctx.n_idata = 3;
  ctx.variant = GpCovMode{stanli::kGpExpQuad, false, true}.byte();
  ctx.state = state;
  ctx.in[0] = {x1buf.data() + o, (int64_t)c.x1.size()};
  ctx.in[1] = {x2buf.data() + o, (int64_t)c.x2.size()};
  ctx.in[2] = {&sigma, 1};
  ctx.in[3] = {&l, 1};
  ctx.in_adj[0] = {active & 1 ? r.x1.data() : nullptr, (int64_t)c.x1.size()};
  ctx.in_adj[1] = {active & 2 ? r.x2.data() : nullptr, (int64_t)c.x2.size()};
  ctx.in_adj[2] = {active & 4 ? &r.sigma : nullptr, 1};
  ctx.in_adj[3] = {active & 8 ? &r.l : nullptr, 1};
  ctx.out = {out.data(), (int64_t)out.size()};
  ctx.out_adj_vec = {seed.data(), (int64_t)seed.size()};
  const stanli::Kernel& k = *stanli::find_kernel(stanli::OP_GP_COV);
  k.forward(ctx);
  k.backward(ctx);
}

void compare(const Case& c, int active, stanli::KernelState* state,
             bool offset) {
  std::vector<double> out;
  Adjoints got;
  run_kernel(c, active, state, offset, out, got);
  const std::string tag =
      c.tag + " n1=" + std::to_string(c.n1) + " n2=" + std::to_string(c.n2) +
      " d=" + std::to_string(c.d) + " active=" + std::to_string(active) +
      (state ? " state" : "") + (offset ? " offset" : "");
  if (c.n1 > 0 && c.n2 > 0) {
    const Eigen::MatrixXd want = stan::math::gp_exp_quad_cov(
        points(c.x1, c.n1, c.d), points(c.x2, c.n2, c.d), c.sigma, c.l);
    for (size_t k = 0; k < out.size(); ++k)
      expect_bits(tag + " value[" + std::to_string(k) + "]", out[k],
                  want.data()[k]);
  }
  // CmdStan binds an inactive hyperparameter as double; the kernel follows
  // it in every bit. The all-var oracle (the retained stanli tape) differs
  // only where Stan Math's var * double aliases S (l data, exp(.) == 1.0).
  const Adjoints cmd = oracle(c, active, false);
  const Adjoints all = oracle(c, active, true);
  const bool oracles_agree =
      bits_equal(cmd.sigma, all.sigma) && bits_equal(cmd.l, all.l);
  if (!oracles_agree) {
    ++oracle_splits;
    expect_true(tag + " oracles split only with data l, active sigma",
                (active & 4) && !(active & 8));
  }
  for (bool all_var : {false, true}) {
    if (all_var && !oracles_agree) continue;
    const Adjoints& want = all_var ? all : cmd;
    const std::string t = tag + (all_var ? " var-oracle" : " cmdstan-oracle");
    expect_bits(t + " sigma", got.sigma, want.sigma);
    expect_bits(t + " l", got.l, want.l);
    for (size_t k = 0; k < got.x1.size(); ++k)
      expect_bits(t + " x1[" + std::to_string(k) + "]", got.x1[k], want.x1[k]);
    for (size_t k = 0; k < got.x2.size(); ++k)
      expect_bits(t + " x2[" + std::to_string(k) + "]", got.x2[k], want.x2[k]);
  }
}

Case make_case(int n1, int n2, int d, const std::string& tag,
               double seed_scale = 0.7) {
  Case c;
  c.n1 = n1;
  c.n2 = n2;
  c.d = d;
  c.tag = tag;
  c.x1.resize((size_t)n1 * d);
  c.x2.resize((size_t)n2 * d);
  for (size_t k = 0; k < c.x1.size(); ++k) c.x1[k] = std::sin(0.31 * k + 0.2);
  for (size_t k = 0; k < c.x2.size(); ++k) c.x2[k] = std::cos(0.53 * k) * 1.4;
  // Non-unit seeds with zeros, negatives and a -0.
  c.seed.resize((size_t)n1 * n2);
  for (size_t k = 0; k < c.seed.size(); ++k)
    c.seed[k] = k % 7 == 3    ? 0.0
                : k % 11 == 5 ? -0.0
                              : std::cos(0.43 * k) * seed_scale;
  return c;
}

std::unique_ptr<stanli::KernelState> new_state(const Case& c) {
  const stanli::Kernel& k = *stanli::find_kernel(stanli::OP_GP_COV);
  stanli::Op op{};
  (void)c;
  return std::unique_ptr<stanli::KernelState>(k.make_state(op, nullptr));
}

void sweep(const Case& c) {
  for (int active = 0; active < 16; ++active) {
    compare(c, active, nullptr, false);
    auto st = new_state(c);
    compare(c, active, st.get(), true);
    compare(c, active, st.get(), false);  // cache hit
  }
}

// The cache must notice changed locations and sizes at one site.
void cache_invalidation() {
  auto st = new_state(Case{});
  Case a = make_case(11, 7, 2, "cache-a");
  Case b = a;
  b.tag = "cache-b";
  b.x2[3] += 0.25;
  Case c = make_case(7, 11, 2, "cache-c");
  Case d = a;
  d.tag = "cache-d";
  d.x1[20] = -0.75;
  for (const Case* k : {&a, &b, &a, &c, &d, &a})
    for (int active : {4, 8, 12}) compare(*k, active, st.get(), false);
}

// Edge values that hit Stan Math's double * var shortcuts (a == 1.0) and
// coincident points, and large or tiny hyperparameters.
void edges() {
  {
    Case c = make_case(3, 4, 1, "d2-one-and-zero");
    c.x1 = {0.0, 1.0, 2.5};
    c.x2 = {1.0, 0.0, 2.5, 3.5};  // d2 in {0, 1, ...}
    sweep(c);
    c.sigma = 1.0;
    c.l = std::sqrt(0.5);  // q == -1.0
    c.tag = "sigma-one";
    sweep(c);
  }
  {
    Case c = make_case(12, 13, 2, "repeated");
    for (auto& v : c.x1) v = 0.2;
    for (auto& v : c.x2) v = 0.2;
    sweep(c);
  }
  for (double sigma : {1e-155, 1e-100, 1e100, 1e150, 1e200}) {
    Case c = make_case(5, 6, 2, "sigma=" + std::to_string(sigma));
    c.sigma = sigma;
    sweep(c);
  }
  for (double l : {1e-160, 1e-110, 1e110, 1e160}) {
    Case c = make_case(5, 6, 2, "l=" + std::to_string(l));
    c.l = l;
    sweep(c);
  }
  // Long length scales and near-coincident points: exp(.) rounds to 1.0 for
  // some elements only, mixing aliased and ordinary terms.
  for (double l : {1e6, 3e7, 1e8, 1e9})
    for (int d : {1, 3}) {
      Case c = make_case(23, 17, d, "mixed-alias l=" + std::to_string(l));
      c.l = l;
      for (size_t k = 0; k < c.x2.size(); k += 3)
        c.x2[k] = c.x1[k % c.x1.size()];
      sweep(c);
    }
  {
    Case c = make_case(4, 5, 2, "big-seed", 1e300);
    sweep(c);
  }
  {
    // +inf passes check_positive; inf locations pass check_not_nan in the
    // vector overload (the kernel always sees vectors).
    Case c = make_case(4, 5, 2, "inf-sigma");
    c.sigma = INFINITY;
    sweep(c);
    c = make_case(4, 5, 2, "inf-l");
    c.l = INFINITY;
    sweep(c);
    c = make_case(4, 5, 2, "inf-x");
    c.x1[3] = INFINITY;
    c.x2[0] = -INFINITY;
    sweep(c);
    c = make_case(4, 5, 2, "inf-x-both-signs");
    c.x1[2] = INFINITY;
    c.x2[2] = INFINITY;  // inf - inf -> NaN
    sweep(c);
  }
}

std::string stan_error(const Case& c, const char** type) {
  try {
    (void)stan::math::gp_exp_quad_cov(points(c.x1, c.n1, c.d),
                                      points(c.x2, c.n2, c.d), c.sigma, c.l);
  } catch (const std::domain_error& e) {
    *type = "domain_error";
    return e.what();
  } catch (const std::invalid_argument& e) {
    *type = "invalid_argument";
    return e.what();
  } catch (const std::exception& e) {
    *type = "exception";
    return e.what();
  }
  *type = "none";
  return "";
}

void errors() {
  struct E {
    std::string tag;
    int n1, n2;
    double sigma, l;
    int nan_x1, nan_x2;  // flat index or -1
  };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<E> cases = {
      {"sigma zero", 3, 4, 0.0, 0.7, -1, -1},
      {"sigma negative", 3, 4, -1.0, 0.7, -1, -1},
      {"sigma nan", 3, 4, nan, 0.7, -1, -1},
      {"l zero", 3, 4, 1.3, 0.0, -1, -1},
      {"l negative", 3, 4, 1.3, -2.0, -1, -1},
      {"l nan", 3, 4, 1.3, nan, -1, -1},
      {"both bad", 3, 4, -1.0, -2.0, -1, -1},
      {"bad sigma empty n1", 0, 4, -1.0, 0.7, -1, -1},
      {"bad l empty n2", 3, 0, 1.3, -1.0, -1, -1},
      {"x1 nan", 3, 4, 1.3, 0.7, 3, -1},
      {"x2 nan", 3, 4, 1.3, 0.7, -1, 5},
      {"x1 and x2 nan", 3, 4, 1.3, 0.7, 1, 0},
      {"x nan and bad sigma", 3, 4, -1.0, 0.7, 1, 0},
      {"x nan empty n2", 3, 0, 1.3, 0.7, 1, -1},
  };
  for (int d : {1, 3}) {
    for (const E& e : cases) {
      Case c = make_case(e.n1, e.n2, d, e.tag);
      c.sigma = e.sigma;
      c.l = e.l;
      if (e.nan_x1 >= 0 && !c.x1.empty())
        c.x1[(size_t)e.nan_x1 % c.x1.size()] = nan;
      if (e.nan_x2 >= 0 && !c.x2.empty())
        c.x2[(size_t)e.nan_x2 % c.x2.size()] = nan;
      const char* want_type = "none";
      const std::string want = stan_error(c, &want_type);
      for (bool with_state : {false, true}) {
        auto st = with_state ? new_state(c) : nullptr;
        const char* got_type = "none";
        std::string got;
        std::vector<double> out;
        Adjoints r;
        try {
          run_kernel(c, 12, st.get(), false, out, r);
        } catch (const std::domain_error& ex) {
          got_type = "domain_error";
          got = ex.what();
        } catch (const std::invalid_argument& ex) {
          got_type = "invalid_argument";
          got = ex.what();
        } catch (const std::exception& ex) {
          got_type = "exception";
          got = ex.what();
        }
        const std::string t = e.tag + " d=" + std::to_string(d);
        expect_true(t + " error type " + got_type + " vs " + want_type,
                    std::string(got_type) == want_type);
        expect_true(t + " message '" + got + "' vs '" + want + "'",
                    got == want);
      }
    }
  }
}

}  // namespace

int main() {
  for (int d : {1, 2, 3, 5, 7})
    for (auto [n1, n2] : std::vector<std::pair<int, int>>{{0, 0},
                                                          {0, 3},
                                                          {3, 0},
                                                          {1, 1},
                                                          {3, 5},
                                                          {5, 3},
                                                          {9, 10},
                                                          {10, 10},
                                                          {11, 10},
                                                          {10, 11},
                                                          {11, 11},
                                                          {23, 17},
                                                          {17, 23},
                                                          {1, 30},
                                                          {30, 1},
                                                          {21, 21}})
      sweep(make_case(n1, n2, d, "grid"));
  cache_invalidation();
  edges();
  errors();
  // The edge cases must reach the aliased branch at least once.
  expect_true("aliased S cases exercised", oracle_splits > 0);
  std::printf("oracle splits (data l, exp == 1): %d\n", oracle_splits);
  return finish("test_gp_cross");
}
