// The Stan standard-library densities (runtime/stdlib): the emitted kernel
// against Stan Math, per argument shape, activity mask, propto, the
// elementwise mode, the support and the argument checks.
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace stanli;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}
bool close(double a, double b, double rtol) {
  if (a == b) return true;
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  return std::fabs(a - b) <= rtol * std::max({1.0, std::fabs(a), std::fabs(b)});
}

struct Call {
  double lp = 0;
  std::vector<std::vector<double>> grad;  // per argument
  std::vector<double> elt;                // elementwise values
  std::string error;
};

// The registered kernel of `opcode` over arguments `in`, with the variant's
// activity mask, propto and elementwise bits, then its pullback with seed 1.
Call run_kernel(uint16_t opcode, const std::vector<std::vector<double>>& in,
                DensityMode mode) {
  Call c;
  std::vector<int64_t> lens;
  int64_t N = 1;
  for (const auto& v : in) {
    lens.push_back((int64_t)v.size());
    N = std::max<int64_t>(N, (int64_t)v.size());
  }
  ir::KernelSite site;
  const int64_t out_len = mode.elementwise ? N : 1;
  if (!ir::bind_kernel_site(opcode, mode.byte(), lens, out_len, {}, nullptr,
                            &site)) {
    c.error = "no kernel";
    return c;
  }
  KernelCtx ctx;
  ctx.n_in = (int)in.size();
  for (size_t k = 0; k < in.size(); ++k)
    ctx.in[k] = {const_cast<double*>(in[k].data()), lens[k]};
  std::vector<double> out((size_t)out_len),
      scratch((size_t)std::max<int64_t>(1, mode.elementwise
                                               ? ((int64_t)in.size() + 1) * N
                                               : site.scratch_len));
  ctx.out = {out.data(), out_len};
  ctx.variant = mode.byte();
  ctx.scratch = scratch.data();
  try {
    site.forward(ctx);
  } catch (const std::exception& e) {
    c.error = e.what();
    return c;
  }
  c.grad.resize(in.size());
  for (size_t k = 0; k < in.size(); ++k) {
    c.grad[k].assign(in[k].size(), 0.0);
    ctx.in_adj[k] = {mode.is_active((int)k) ? c.grad[k].data() : nullptr,
                     lens[k]};
  }
  std::vector<double> seeds((size_t)out_len, 1.0);
  ctx.out_adj = 1.0;
  ctx.out_adj_vec = {seeds.data(), out_len};
  site.backward(ctx);
  c.lp = mode.elementwise ? 0.0 : out[0];
  c.elt = out;
  return c;
}

// Stan Math's weibull_lpdf with the active arguments as vars.
Call stan_weibull(const std::vector<std::vector<double>>& in, unsigned active,
                  bool propto) {
  using stan::math::var;
  Call c;
  std::vector<std::vector<var>> vars(in.size());
  for (size_t k = 0; k < in.size(); ++k)
    for (double x : in[k]) vars[k].push_back(var(x));
  try {
    // Every combination of scalar/vector and data/var, as Eigen vectors.
    auto as = [&](int k, auto tag) {
      using T = decltype(tag);
      Eigen::Matrix<T, -1, 1> v((Eigen::Index)in[k].size());
      for (size_t i = 0; i < in[k].size(); ++i) {
        if constexpr (std::is_same_v<T, var>)
          v((Eigen::Index)i) = vars[k][i];
        else
          v((Eigen::Index)i) = in[k][i];
      }
      return v;
    };
    var lp;
    const bool a0 = active & 1, a1 = active & 2, a2 = active & 4;
    const auto go = [&](const auto& y, const auto& al, const auto& sg) {
      return propto ? stan::math::weibull_lpdf<true>(y, al, sg)
                    : stan::math::weibull_lpdf<false>(y, al, sg);
    };
    // A length-1 argument is a scalar, as the lowering passes it.
    const auto pick = [&](int k, bool act, auto&& f) {
      const bool one = in[(size_t)k].size() == 1;
      if (act && one)
        f(vars[(size_t)k][0]);
      else if (act)
        f(as(k, var()));
      else if (one)
        f(in[(size_t)k][0]);
      else
        f(as(k, 0.0));
    };
    pick(0, a0, [&](const auto& y) {
      pick(1, a1, [&](const auto& al) {
        pick(2, a2, [&](const auto& sg) { lp = var(0.0) + go(y, al, sg); });
      });
    });
    lp.grad();
    c.lp = lp.val();
    c.grad.resize(in.size());
    for (size_t k = 0; k < in.size(); ++k)
      for (size_t i = 0; i < in[k].size(); ++i)
        c.grad[k].push_back(((active >> k) & 1) ? vars[k][i].adj() : 0.0);
  } catch (const std::exception& e) {
    c.error = e.what();
  }
  stan::math::recover_memory();
  return c;
}

void test_weibull() {
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> pos(0.3, 3.0);
  const int n = 37;
  for (int shape = 0; shape < 8; ++shape) {
    std::vector<std::vector<double>> in(3);
    for (int k = 0; k < 3; ++k) {
      in[(size_t)k].resize((shape >> k) & 1 ? (size_t)n : 1);
      for (double& x : in[(size_t)k]) x = pos(rng);
    }
    for (unsigned active = 0; active < 8; ++active)
      for (bool propto : {false, true}) {
        const std::string tag = "weibull shape " + std::to_string(shape) +
                                " active " + std::to_string(active) +
                                (propto ? " propto" : "");
        DensityMode mode{(uint8_t)active, false, propto};
        const Call got = run_kernel(OP_WEIBULL_LPDF, in, mode);
        const Call want = stan_weibull(in, active, propto);
        check(got.error.empty() && want.error.empty(), tag + " runs");
        check(close(got.lp, want.lp, 1e-13), tag + " lp");
        for (int k = 0; k < 3; ++k)
          if ((active >> k) & 1)
            for (size_t i = 0; i < in[(size_t)k].size(); ++i)
              check(
                  close(got.grad[(size_t)k][i], want.grad[(size_t)k][i], 1e-12),
                  tag + " grad " + std::to_string(k));
        // Elementwise: element i is the scalar density at element i.
        if (propto || shape == 0) continue;
        mode.elementwise = true;
        const Call elt = run_kernel(OP_WEIBULL_LPDF, in, mode);
        for (int i = 0; i < n; ++i) {
          std::vector<std::vector<double>> one(3);
          for (int k = 0; k < 3; ++k)
            one[(size_t)k] = {in[(size_t)k][in[(size_t)k].size() == 1 ? 0 : i]};
          const Call w = stan_weibull(one, active, false);
          check(close(elt.elt[(size_t)i], w.lp, 1e-13),
                tag + " elementwise " + std::to_string(i));
        }
      }
  }
  // Outside the support: -inf and no gradient. Errors: Stan Math's.
  {
    const Call got = run_kernel(OP_WEIBULL_LPDF, {{1.0, -0.5}, {1.5}, {2.0}},
                                DensityMode{7, false, false});
    check(got.lp == -INFINITY, "weibull y < 0 is -inf");
    check(got.grad[1][0] == 0.0 && got.grad[2][0] == 0.0,
          "weibull y < 0 has no gradient");
  }
  const std::vector<std::vector<std::vector<double>>> bad = {
      {{1.0, INFINITY}, {1.5}, {2.0}},
      {{1.0}, {-1.5}, {2.0}},
      {{1.0}, {1.5}, {0.0, 1.0}},
      {{NAN}, {1.5}, {2.0}}};
  for (size_t b = 0; b < bad.size(); ++b) {
    const Call got =
        run_kernel(OP_WEIBULL_LPDF, bad[b], DensityMode{7, false, false});
    const Call want = stan_weibull(bad[b], 7, false);
    check(!got.error.empty() && got.error == want.error,
          "weibull error " + std::to_string(b) + ": '" + got.error +
              "' want '" + want.error + "'");
  }
}
}  // namespace

int main() {
  test_weibull();
  if (failures) {
    std::printf("test_stdlib_density: %d failures\n", failures);
    return 1;
  }
  std::printf("test_stdlib_density OK\n");
  return 0;
}
