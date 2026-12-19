// The closed-form backward of every STANLI_SCALAR_BINARY*_LIST kernel
// (scalar_binary.cpp) against the nested var tape that it replaced.
//
// The oracle below is the old kernel backward, kept verbatim as test code:
// promote each lane to var on a nested tape (a data side stays double, so
// stan-math picks the same mixed overload as CmdStan), seed the outputs in
// descending order, run Stan's reverse sweep, and add each operand's
// adjoint to its slot. The kernels must give the same bits for every op,
// activity mask, broadcast shape, seed and edge input below, and must
// throw exactly when the oracle throws. log_modified_bessel_first_kind is
// the one exception: Stan Math has no var overload for it, so the kernel
// differentiates the same approximation in forward mode and rounds
// differently. For that op the test measures both gradients against a
// 25-digit mpmath reference and bounds the distance between them. The
// largest gaps to the var result (about 30 ULP) come from long series at
// large z, where the kernel is the closer of the two to the truth, and
// from the aliased slot, where d/dv and d/dz cancel (64 ULP of a smaller
// sum).
//
// A central finite difference checks every smooth case as well, so a rule
// that matched a wrong oracle would still fail.
#include "expect.hpp"

#include <stanli/optable.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using stan::math::var;
using namespace stanli;

namespace stanli {
void ensure_kernels_registered();  // kernel_registry.cpp
}

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

const char* kTest = "test_novar_p2";

// --- the old nested-tape backward, as the oracle --------------------------

template <bool A0, bool A1, typename F>
void oracle_binary(const std::vector<double>& x, const std::vector<double>& y,
                   int64_t n, const std::vector<double>& dout,
                   std::vector<double>& ga, std::vector<double>& gb, F&& f) {
  using T0 = std::conditional_t<A0, var, double>;
  using T1 = std::conditional_t<A1, var, double>;
  const bool s0 = x.size() == 1, s1 = y.size() == 1;
  stan::math::nested_rev_autodiff nested;
  std::vector<T0> a;
  std::vector<T1> b;
  std::vector<var> out;
  if (s0) a.emplace_back(x[0]);
  if (s1) b.emplace_back(y[0]);
  for (int64_t i = 0; i < n; ++i) {
    if (!s0) a.emplace_back(x[i]);
    if (!s1) b.emplace_back(y[i]);
    out.push_back(f(a[s0 ? 0 : i], b[s1 ? 0 : i]));
  }
  for (int64_t i = n; i-- > 0;) out[i].adj() += dout[i];
  stan::math::grad();
  if constexpr (A0) {
    for (size_t i = 0; i < a.size(); ++i) ga[i] += a[i].adj();
  }
  if constexpr (A1) {
    for (size_t i = 0; i < b.size(); ++i) gb[i] += b[i].adj();
  }
}

template <typename F>
void oracle_int(const std::vector<double>& re, const std::vector<int>& iv,
                int64_t n, const std::vector<double>& dout,
                std::vector<double>& g, F&& f) {
  const bool rs = re.size() == 1, is = iv.size() == 1;
  stan::math::nested_rev_autodiff nested;
  std::vector<var> a, y;
  if (rs) a.emplace_back(re[0]);
  for (int64_t i = 0; i < n; ++i) {
    if (!rs) a.emplace_back(re[i]);
    y.push_back(f(a[rs ? 0 : i], iv[is ? 0 : i]));
  }
  var seeded = 0.0;
  for (int64_t i = 0; i < n; ++i) seeded += y[i] * dout[i];
  stan::math::grad(seeded.vi_);
  for (size_t i = 0; i < a.size(); ++i) g[i] += a[i].adj();
}

// --- driving a kernel -------------------------------------------------------

struct Run {
  bool threw = false;
  std::vector<double> ga, gb;
};

// in_adj starts from `start` so that the kernel must accumulate.
Run run_kernel(uint16_t op, const std::vector<double>& x,
               const std::vector<double>& y, int64_t n,
               const std::vector<double>& dout, bool a0, bool a1, bool alias,
               const std::vector<double>& start_a,
               const std::vector<double>& start_b) {
  Run r;
  r.ga = start_a;
  r.gb = start_b;
  std::vector<double> out(n, 0.0);
  stanli::KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] = {const_cast<double*>(x.data()), (int64_t)x.size()};
  ctx.in[1] = {const_cast<double*>(y.data()), (int64_t)y.size()};
  ctx.in_adj[0] = {a0 ? r.ga.data() : nullptr, (int64_t)x.size()};
  ctx.in_adj[1] = {a1 ? (alias ? r.ga.data() : r.gb.data()) : nullptr,
                   (int64_t)y.size()};
  ctx.out = {out.data(), n};
  if (n == 1)
    ctx.out_adj = dout[0];
  else
    ctx.out_adj_vec = {const_cast<double*>(dout.data()), n};
  try {
    stanli::kernel(op).backward(ctx);
  } catch (const std::domain_error&) {
    r.threw = true;
  }
  return r;
}

void compare(const std::string& tag, const std::vector<double>& got,
             const std::vector<double>& want, uint64_t ulps, uint64_t& worst) {
  for (size_t i = 0; i < want.size(); ++i) {
    const std::string what = tag + "[" + std::to_string(i) + "]";
    // With a non-finite seed, a forward-mode derivative and Stan's reverse
    // sweep of a composite expression can disagree on inf versus NaN
    // (inf - inf on the tape); for a budgeted op, both must be non-finite.
    if (ulps && (!std::isfinite(got[i]) || !std::isfinite(want[i]))) {
      expect_true(what + " non-finite agrees",
                  std::isfinite(got[i]) == std::isfinite(want[i]));
      continue;
    }
    if (std::isnan(got[i]) || std::isnan(want[i])) {
      expect_true(what + " NaN agrees",
                  std::isnan(got[i]) == std::isnan(want[i]));
      continue;
    }
    if (ulps == 0) {
      expect_eq(what, got[i], want[i]);
    } else {
      const uint64_t d = ulp_distance(got[i], want[i]);
      if (d > worst && d != std::numeric_limits<uint64_t>::max()) worst = d;
      expect_ulp(what, got[i], want[i], ulps);
    }
  }
}

// Seeds that exercise sign, zero, -0.0, huge and non-finite values.
const std::vector<double> kSeeds{1.0, -0.7, -0.0, 2.5, 1e16, 0.0, -3.0, 0.125};

std::vector<double> seeds_for(int64_t n, int shift) {
  std::vector<double> s(n);
  for (int64_t i = 0; i < n; ++i) s[i] = kSeeds[(i + shift) % kSeeds.size()];
  return s;
}

using Pair = std::pair<double, double>;

// One op: every pair as a scalar call with each mask and the aliased slot,
// with several seeds (non-finite ones too); then the non-throwing pairs as
// vector, vector-scalar and scalar-vector calls.
template <typename F>
void check_binary(const char* name, uint16_t op, const std::vector<Pair>& pairs,
                  F&& f, uint64_t ulps = 0) {
  uint64_t worst = 0;
  auto one = [&](const std::string& tag, const std::vector<double>& x,
                 const std::vector<double>& y, int64_t n,
                 const std::vector<double>& dout, bool alias) {
    auto masked = [&](auto a0c, auto a1c) {
      constexpr bool A0 = decltype(a0c)::value, A1 = decltype(a1c)::value;
      if (alias && !(A0 && A1)) return;
      std::vector<double> sa(x.size()), sb(y.size());
      // A bitwise op starts from nonzero adjoints to check that it adds.
      // A budgeted op starts from zero, so that cancellation against the
      // start value cannot inflate its ULP distance.
      if (ulps == 0) {
        for (size_t i = 0; i < sa.size(); ++i) sa[i] = 0.25 - 0.5 * i;
        for (size_t i = 0; i < sb.size(); ++i) sb[i] = -0.75 + 0.25 * i;
      }
      std::vector<double> wa = sa, wb = sb;
      bool want_threw = false;
      try {
        if (alias) {
          std::vector<double> ga(x.size(), 0.0), gb(y.size(), 0.0);
          oracle_binary<A0, A1>(x, y, n, dout, ga, gb, f);
          // The old kernel added all of a's adjoints, then all of b's, to
          // the one shared slot.
          for (size_t i = 0; i < wa.size(); ++i) wa[i] += ga[i];
          for (size_t i = 0; i < wa.size(); ++i) wa[i] += gb[i];
        } else {
          oracle_binary<A0, A1>(x, y, n, dout, wa, wb, f);
        }
      } catch (const std::domain_error&) {
        want_threw = true;
      }
      const char* m = alias ? "alias" : A0 && A1 ? "vv" : A0 ? "vd" : "dv";
      const std::string t = std::string(name) + " " + tag + " " + m;
      Run r = run_kernel(op, x, y, n, dout, A0, A1, alias, sa, sb);
      expect_eq(t + " throws", r.threw, want_threw);
      if (want_threw || r.threw) return;
      if (A0 || alias) compare(t + " da", r.ga, wa, ulps, worst);
      if (A1 && !alias) compare(t + " db", r.gb, wb, ulps, worst);
    };
    masked(std::true_type{}, std::true_type{});
    masked(std::true_type{}, std::false_type{});
    masked(std::false_type{}, std::true_type{});
  };

  std::vector<double> xs, ys;
  for (size_t p = 0; p < pairs.size(); ++p) {
    const auto [a, b] = pairs[p];
    const std::string tag = "pair" + std::to_string(p);
    for (double seed : {1.0, -0.0, -1.5, kInf, kNaN})
      for (bool alias : {false, true}) one(tag, {a}, {b}, 1, {seed}, alias);
    bool ok = true;
    try {
      f(var(a), var(b));
    } catch (const std::domain_error&) {
      ok = false;
    }
    if (ok) {
      xs.push_back(a);
      ys.push_back(b);
    }
  }
  const int64_t n = static_cast<int64_t>(xs.size());
  if (n > 1) {
    one("vec", xs, ys, n, seeds_for(n, 0), false);
    one("vec", xs, ys, n, seeds_for(n, 3), true);
    one("vs", xs, {ys[0]}, n, seeds_for(n, 1), false);
    one("sv", {xs[0]}, ys, n, seeds_for(n, 2), false);
  }
  if (ulps) {
    print_ulp_measure(kTest, std::string(name) + " vs var", (double)worst,
                      (double)ulps);
  }
}

template <typename F>
void check_int(const char* name, uint16_t op, bool int_first,
               const std::vector<std::pair<double, int>>& pairs, F&& f) {
  uint64_t worst = 0;
  auto one = [&](const std::string& tag, const std::vector<double>& re,
                 const std::vector<int>& iv, int64_t n,
                 const std::vector<double>& dout) {
    std::vector<double> start(re.size());
    for (size_t i = 0; i < start.size(); ++i) start[i] = 0.5 - 0.25 * i;
    std::vector<double> want = start;
    bool want_threw = false;
    try {
      oracle_int(re, iv, n, dout, want, f);
    } catch (const std::domain_error&) {
      want_threw = true;
    }
    std::vector<double> idata(iv.begin(), iv.end());
    std::vector<double> got = start, unused;
    Run r;
    {
      std::vector<double> out(n, 0.0);
      stanli::KernelCtx ctx;
      ctx.n_in = 2;
      const int ri = int_first ? 1 : 0, ii = int_first ? 0 : 1;
      ctx.in[ri] = {const_cast<double*>(re.data()), (int64_t)re.size()};
      ctx.in[ii] = {idata.data(), (int64_t)idata.size()};
      ctx.in_adj[ri] = {got.data(), (int64_t)re.size()};
      ctx.in_adj[ii] = {nullptr, (int64_t)idata.size()};
      ctx.out = {out.data(), n};
      if (n == 1)
        ctx.out_adj = dout[0];
      else
        ctx.out_adj_vec = {const_cast<double*>(dout.data()), n};
      try {
        stanli::kernel(op).backward(ctx);
      } catch (const std::domain_error&) {
        r.threw = true;
      }
    }
    const std::string t = std::string(name) + " " + tag;
    expect_eq(t + " throws", r.threw, want_threw);
    if (!want_threw && !r.threw) compare(t, got, want, 0, worst);
  };
  std::vector<double> rs;
  std::vector<int> is;
  for (size_t p = 0; p < pairs.size(); ++p) {
    const auto [x, k] = pairs[p];
    for (double seed : {1.0, -0.0, -1.5, kInf, kNaN})
      one("pair" + std::to_string(p), {x}, {k}, 1, {seed});
    bool ok = true;
    try {
      f(var(x), k);
    } catch (const std::domain_error&) {
      ok = false;
    }
    if (ok) {
      rs.push_back(x);
      is.push_back(k);
    }
  }
  const int64_t n = static_cast<int64_t>(rs.size());
  if (n > 1) {
    one("vec", rs, is, n, seeds_for(n, 0));
    one("vs", rs, {is[0]}, n, seeds_for(n, 1));
    one("sv", {rs[0]}, is, n, seeds_for(n, 2));
  }
}

// --- finite differences -----------------------------------------------------

double value_of_op(uint16_t op, double a, double b) {
  double out = 0.0;
  stanli::KernelCtx ctx;
  ctx.n_in = 2;
  ctx.in[0] = {&a, 1};
  ctx.in[1] = {&b, 1};
  ctx.out = {&out, 1};
  stanli::kernel(op).forward(ctx);
  return out;
}

// d/da and d/db of the forward against the backward with a unit seed. The
// pairs here sit away from kinks, branch switches and domain edges.
void check_fd(const char* name, uint16_t op, const std::vector<Pair>& pairs,
              bool a_real = true, bool b_real = true, double rel = 1e-6) {
  for (size_t p = 0; p < pairs.size(); ++p) {
    const auto [a, b] = pairs[p];
    Run r =
        run_kernel(op, {a}, {b}, 1, {1.0}, a_real, b_real, false, {0.0}, {0.0});
    const std::string t = std::string(name) + " fd pair" + std::to_string(p);
    expect_true(t + " no throw", !r.threw);
    for (int side = 0; side < 2; ++side) {
      if ((side == 0 && !a_real) || (side == 1 && !b_real)) continue;
      const double x = side == 0 ? a : b;
      const double h = 1e-6 * std::max(1.0, std::abs(x));
      const double up =
          side == 0 ? value_of_op(op, a + h, b) : value_of_op(op, a, b + h);
      const double dn =
          side == 0 ? value_of_op(op, a - h, b) : value_of_op(op, a, b - h);
      const double fd = (up - dn) / (2 * h);
      const double got = side == 0 ? r.ga[0] : r.gb[0];
      const double tol = rel * std::max(1.0, std::abs(fd));
      if (!(std::abs(got - fd) <= tol)) {
        ++failures;
        std::printf("FAIL %s d%c got %.17g fd %.17g\n", t.c_str(),
                    side == 0 ? 'a' : 'b', got, fd);
      }
    }
  }
}

// Same with an int on one side: only the real side has a derivative.
void check_fd_int(const char* name, uint16_t op, bool int_first,
                  const std::vector<std::pair<double, int>>& pairs) {
  for (size_t p = 0; p < pairs.size(); ++p) {
    const auto [x, k] = pairs[p];
    const double kd = k;
    const auto value = [&](double xv) {
      return int_first ? value_of_op(op, kd, xv) : value_of_op(op, xv, kd);
    };
    std::vector<double> re{x}, iv{kd};
    Run r = int_first ? run_kernel(op, iv, re, 1, {1.0}, false, true, false,
                                   {0.0}, {0.0})
                      : run_kernel(op, re, iv, 1, {1.0}, true, false, false,
                                   {0.0}, {0.0});
    const double got = int_first ? r.gb[0] : r.ga[0];
    const double h = 1e-6 * std::max(1.0, std::abs(x));
    const double fd = (value(x + h) - value(x - h)) / (2 * h);
    if (!(std::abs(got - fd) <= 1e-6 * std::max(1.0, std::abs(fd)))) {
      ++failures;
      std::printf("FAIL %s fd pair%zu got %.17g fd %.17g\n", name, p, got, fd);
    }
  }
}

// --- log_modified_bessel_first_kind against the truth -----------------------

// d/dv and d/dz of log(I_v(z)) from mpmath at 50 digits. At an integer
// order of 0 or 1 Stan Math's approximation does not depend on v, so its
// d/dv is zero there; only d/dz is compared at those points.
struct BesselTruth {
  double v, z, dv, dz;
};
const BesselTruth kBesselTruth[] = {
    {0.9, 1.1, -1.032185676824648216721902, 1.092957333612288029175888},
    {1.5, 0.5, -2.099355179008032158298575, 3.099293556607689764452785},
    {0.9, 1.7, -0.6898466366992696256456178, 0.9275979555757863243081863},
    {0.35, 2.2, -0.2438196577747255803167223, 0.7699654505894729445989931},
    {2.4, 0.8, -1.999497888478092899691962, 3.116410318643726979113904},
    {-0.5, 2.0, 0.3493736537740093920618759, 0.7140275800758168839464137},
    {0.0, 2.0, -0.04996254039399954914619256, 0.6977746579640079820067906},
    {0.0, 50.0, -1.162866225530306304597929e-43, 0.9899489673784977525926559},
    {0.0, 600.0, 0.0, 0.9991663188642284528624783},
    {1.0, 2.0, -0.6286329695155328928154355, 0.9331274267223117583171835},
    {1.0, 50.0, -0.02020306163151255308798315, 0.9901530815756276543991576},
    {1.0, 600.0, -0.001668057294566532907985256, 0.9991677100732530781244868},
    {0.5, 50000.0, -0.00001000010000200006000240012, 0.99999},
    {3.25, 7.0, -0.4798193273237650316245479, 1.043777223855944278446136},
    {12.0, 30.0, -0.395950546598534504394746, 1.062632073677071309138078},
    {0.9, 50.0, -0.01818299790264640250389859, 0.9901143032202438169914617},
    {0.9, 600.0, -0.001501251697716922210107219, 0.9991674457436878319944685},
    {0.9, 7.0, -0.139056187193819998402673, 0.9353270777118990016837147},
    {2.5, 120.0, -0.0209193879574620299503816, 0.9960434024068931140069786},
};

void check_bessel_truth() {
  uint64_t worst_kernel = 0, worst_var = 0;
  for (const auto& t : kBesselTruth) {
    Run r = run_kernel(OP_LOG_MODIFIED_BESSEL_1, {t.v}, {t.z}, 1, {1.0}, true,
                       true, false, {0.0}, {0.0});
    stan::math::nested_rev_autodiff nested;
    var v = t.v, z = t.z;
    var y = stan::math::log_modified_bessel_first_kind(v, z);
    y.grad();
    const bool integer_order = t.v == 0.0 || t.v == 1.0;
    const char sides[2] = {'v', 'z'};
    for (int side = integer_order ? 1 : 0; side < 2; ++side) {
      const double want = side == 0 ? t.dv : t.dz;
      const double got = side == 0 ? r.ga[0] : r.gb[0];
      const double oracle = side == 0 ? v.adj() : z.adj();
      const uint64_t dk = ulp_distance(got, want);
      const uint64_t dv = ulp_distance(oracle, want);
      worst_kernel = std::max(worst_kernel, dk);
      worst_var = std::max(worst_var, dv);
      // The closed form must be about as accurate as Stan Math's own
      // reverse sweep of the same approximation. Where the series for d/dv
      // cancels badly (large z, non-integer order) both lose several
      // digits: at v = 0.9, z = 600 the var sweep is 37883 ULP from the
      // truth and the closed form 68283. Hence a relative bound.
      if (dk > 2 * dv + 4) {
        ++failures;
        std::printf(
            "FAIL bessel truth v=%g z=%g d%c kernel %llu ulp, var %llu ulp\n",
            t.v, t.z, sides[side], (unsigned long long)dk,
            (unsigned long long)dv);
      }
    }
  }
  print_ulp_measure(kTest, "log_modified_bessel_first_kind kernel vs truth",
                    (double)worst_kernel, 2.0 * (double)worst_var + 4);
  print_ulp_measure(kTest, "log_modified_bessel_first_kind var vs truth",
                    (double)worst_var, (double)worst_var);
}

void check_bessel_subnormal_seed() {
  // With v = 1 (data order) and z = 1e-310, precomputing 1/z overflows to Inf
  // before multiplying by seed = 1e-310. Preserving seed scaling yields ~1.0.
  Run r = run_kernel(OP_LOG_MODIFIED_BESSEL_1, {1.0}, {1e-310}, 1, {1e-310},
                     false, true, false, {0.0}, {0.0});
  expect_true("bessel v=1 z=1e-310 seed=1e-310 no throw", !r.threw);
  expect_true("bessel v=1 z=1e-310 seed=1e-310 finite", std::isfinite(r.gb[0]));
  expect_true("bessel v=1 z=1e-310 seed=1e-310 ~1.0",
              std::abs(r.gb[0] - 1.0) <= 1e-12);
  // Active v with v = 1 ignores v and still yields ~1.0 for z.
  Run ra = run_kernel(OP_LOG_MODIFIED_BESSEL_1, {1.0}, {1e-310}, 1, {1e-310},
                      true, true, false, {0.25}, {0.0});
  expect_true("bessel active v=1 z=1e-310 seed=1e-310 no throw", !ra.threw);
  expect_eq("bessel active v=1 z=1e-310 leaves v adj", ra.ga[0], 0.25);
  expect_true("bessel active v=1 z=1e-310 seed=1e-310 ~1.0",
              std::abs(ra.gb[0] - 1.0) <= 1e-12);
  // Zero seed with tiny z must yield 0.0 instead of 0.0 * Inf = NaN.
  Run rz = run_kernel(OP_LOG_MODIFIED_BESSEL_1, {1.0}, {1e-310}, 1, {0.0},
                      false, true, false, {0.0}, {0.0});
  expect_true("bessel v=1 z=1e-310 seed=0 no throw", !rz.threw);
  expect_eq("bessel v=1 z=1e-310 seed=0 is 0", rz.gb[0], 0.0);
  // Non-integer order series branch: d/dz log I_v(z) ~ v / z, so seed * v / z.
  Run rv = run_kernel(OP_LOG_MODIFIED_BESSEL_1, {0.5}, {1e-310}, 1, {1e-310},
                      false, true, false, {0.0}, {0.0});
  expect_true("bessel v=0.5 z=1e-310 seed=1e-310 no throw", !rv.threw);
  expect_true("bessel v=0.5 z=1e-310 seed=1e-310 finite",
              std::isfinite(rv.gb[0]));
  expect_true("bessel v=0.5 z=1e-310 seed=1e-310 ~0.5",
              std::abs(rv.gb[0] - 0.5) <= 1e-12);
  // Large seed with moderate z must not overflow intermediate polynomial terms.
  Run rl = run_kernel(OP_LOG_MODIFIED_BESSEL_1, {1.0}, {2.0}, 1, {1e308}, false,
                      true, false, {0.0}, {0.0});
  expect_true("bessel v=1 z=2 seed=1e308 no throw", !rl.threw);
  expect_true("bessel v=1 z=2 seed=1e308 finite", std::isfinite(rl.gb[0]));
  Run r1 = run_kernel(OP_LOG_MODIFIED_BESSEL_1, {1.0}, {2.0}, 1, {1.0}, false,
                      true, false, {0.0}, {0.0});
  expect_true("bessel v=1 z=2 seed=1e308 matches 1e308 * unit",
              std::abs(rl.gb[0] - 1e308 * r1.gb[0]) <= 1e-12 * rl.gb[0]);
}

}  // namespace

int main() {
  stanli::ensure_kernels_registered();
#define F(fn) \
  [](const auto& x, const auto& y) -> var { return stan::math::fn(x, y); }
  check_binary("atan2", OP_ATAN2,
               {{0.5, 1.5},
                {-1.2, 0.7},
                {0.0, 0.0},
                {kInf, 1.0},
                {1.0, -kInf},
                {kNaN, 1.0},
                {3.0, -0.0}},
               F(atan2));
  check_binary("beta", OP_BETA_FN,
               {{0.9, 1.1}, {1e-3, 50.0}, {30.0, 40.0}, {2.5, 0.5}}, F(beta));
  check_binary("fdim", OP_FDIM,
               {{2.0, 1.0},
                {1.0, 2.0},
                {1.0, 1.0},
                {kNaN, 1.0},
                {1.0, kNaN},
                {kInf, 1.0},
                {-0.0, 0.0}},
               F(fdim));
  check_binary("fmod", OP_FMOD,
               {{5.5, 2.0},
                {-5.5, 2.0},
                {1e10, 3.0},
                {kNaN, 1.0},
                {1.0, kNaN},
                {0.75, -0.5}},
               F(fmod));
  check_binary("gamma_p", OP_GAMMA_P,
               {{0.9, 1.1},
                {1.0, 20.0},
                {2.0, 0.5},
                {kInf, 1.0},
                {1.0, kInf},
                {0.5, 0.0},
                {30.0, 25.0}},
               F(gamma_p));
  check_binary("gamma_q", OP_GAMMA_Q,
               {{0.9, 1.1}, {5.0, 3.0}, {0.5, 10.0}, {2.0, 0.25}}, F(gamma_q));
  check_binary(
      "hypot", OP_HYPOT,
      {{3.0, 4.0}, {0.0, 0.0}, {1e-300, 1e-300}, {kInf, 1.0}, {-2.0, 0.5}},
      F(hypot));
  check_binary("hypergeometric_1F0", OP_HYPERGEOMETRIC_1F0,
               {{0.5, 0.1}, {-1.2, -0.5}, {2.0, 0.75}, {1.0, 1.5}},
               F(hypergeometric_1F0));
  check_binary("lbeta", OP_LBETA,
               {{0.9, 1.1}, {1e-5, 1e5}, {100.0, 200.0}, {0.5, 0.5}}, F(lbeta));
  // lchoose: the symmetric branch (k past n / 2), the n = -1 and k = -1
  // edges, and n in (-1, 0) with k = 0, where n - k is n itself.
  check_binary("lchoose", OP_LCHOOSE,
               {{7.5, 2.5},
                {7.5, 5.0},
                {4.0, 0.0},
                {-0.5, 0.0},
                {-1.0, 0.0},
                {5.0, -1.0},
                {kNaN, 1.0},
                {-1.0, 0.5},
                {20.0, 19.5}},
               F(binomial_coefficient_log));
  check_binary("lmultiply", OP_LMULTIPLY,
               {{1.5, 0.5}, {1.0, 2.0}, {0.0, 0.0}, {-2.0, 3.0}}, F(lmultiply));
  check_binary("log_falling_factorial", OP_LOG_FALLING_FACTORIAL,
               {{7.5, 2.5}, {3.0, 0.5}, {kNaN, 1.0}, {1.0, kNaN}, {-1.0, 1.0}},
               F(log_falling_factorial));
  check_binary("log_inv_logit_diff", OP_LOG_INV_LOGIT_DIFF,
               {{1.5, 0.5}, {0.7, -1.2}, {20.0, -20.0}, {0.5, 1.5}},
               F(log_inv_logit_diff));
  check_binary("log_rising_factorial", OP_LOG_RISING_FACTORIAL,
               {{0.9, 1.1}, {3.0, 0.5}, {50.0, 0.0}, {-1.0, 1.0}},
               F(log_rising_factorial));
  check_binary(
      "owens_t", OP_OWENS_T,
      {{0.5, 1.5}, {-1.2, 0.7}, {0.0, 0.0}, {5.0, 100.0}, {-0.0, -2.0}},
      F(owens_t));
  // Branches: the series (non-integer order), v in (-1, 0), v = -1, orders
  // 0 and 1 below 7.75, below 500 and beyond, the large-z expansion, z = 0
  // and z = inf.
  check_binary("log_modified_bessel_first_kind", OP_LOG_MODIFIED_BESSEL_1,
               {{0.9, 1.1},
                {1.5, 0.5},
                {-0.5, 2.0},
                {-1.0, 2.0},
                {0.0, 2.0},
                {0.0, 50.0},
                {0.0, 600.0},
                {1.0, 2.0},
                {1.0, 50.0},
                {1.0, 600.0},
                {0.5, 5e4},
                {0.0, 0.0},
                {2.0, 0.0},
                {0.0, kInf},
                {3.25, 7.0},
                {-2.0, 1.0}},
               F(log_modified_bessel_first_kind), 64);
#undef F

#define FI(fn) [](const var& x, int k) -> var { return stan::math::fn(k, x); }
#define FS(fn) [](const var& x, int k) -> var { return stan::math::fn(x, k); }
  check_int("bessel_first_kind", OP_BESSEL_1, true,
            {{1.5, 0}, {3.7, 2}, {-2.0, 1}, {0.25, 5}}, FI(bessel_first_kind));
  check_int("bessel_second_kind", OP_BESSEL_2, true,
            {{1.5, 0}, {0.7, 3}, {12.0, 1}, {-1.0, 0}}, FI(bessel_second_kind));
  check_int("modified_bessel_first_kind", OP_MODIFIED_BESSEL_1, true,
            {{1.5, 0}, {3.0, 2}, {-1.0, 1}, {20.0, 3}},
            FI(modified_bessel_first_kind));
  check_int("modified_bessel_second_kind", OP_MODIFIED_BESSEL_2, true,
            {{1.5, 0}, {3.0, 2}, {0.1, 1}, {-1.0, 0}},
            FI(modified_bessel_second_kind));
  check_int("binary_log_loss", OP_BINARY_LOG_LOSS, true,
            {{0.3, 0}, {0.3, 1}, {1.0, 0}, {0.0, 1}, {0.9, 0}},
            FI(binary_log_loss));
  check_int("lmgamma", OP_LMGAMMA, true,
            {{2.5, 3}, {0.7, 1}, {10.0, 4}, {0.2, 3}}, FI(lmgamma));
  check_int("falling_factorial", OP_FALLING_FACTORIAL, false,
            {{5.5, 2}, {3.0, 0}, {10.25, 4}, {2.0, -1}}, FS(falling_factorial));
  check_int("rising_factorial", OP_RISING_FACTORIAL, false,
            {{2.5, 3}, {0.5, 0}, {7.0, 2}, {2.0, -1}}, FS(rising_factorial));
  check_int("ldexp", OP_LDEXP, false,
            {{1.5, 3}, {-0.7, -1074}, {1e300, 100}, {kNaN, 2}}, FS(ldexp));
#undef FI
#undef FS

  check_fd("atan2", OP_ATAN2, {{0.5, 1.5}, {-1.2, 0.7}});
  check_fd("beta", OP_BETA_FN, {{0.9, 1.1}, {2.5, 3.5}});
  check_fd("fdim", OP_FDIM, {{2.0, 1.0}});
  check_fd("fmod", OP_FMOD, {{5.5, 2.0}, {-5.5, 2.0}});
  check_fd("gamma_p", OP_GAMMA_P, {{0.9, 1.1}, {2.0, 0.5}});
  check_fd("gamma_q", OP_GAMMA_Q, {{0.9, 1.1}, {2.0, 0.25}});
  // At (5, 3) Stan Math's grad_reg_inc_gamma returns 0.1330634600505035
  // for d/da; mpmath gives 0.1330567607019228, a relative error of 5e-5.
  // The kernel matches the var overload bit for bit (above), so it inherits
  // that error; the wider bound here records it rather than hiding it.
  check_fd("gamma_q at (5, 3)", OP_GAMMA_Q, {{5.0, 3.0}}, true, true, 1e-4);
  check_fd("hypot", OP_HYPOT, {{3.0, 4.0}, {0.2, 1.5}});
  check_fd("hypergeometric_1F0", OP_HYPERGEOMETRIC_1F0,
           {{0.5, 0.1}, {-1.2, -0.5}});
  check_fd("lbeta", OP_LBETA, {{0.9, 1.1}, {100.0, 200.0}});
  check_fd("lchoose", OP_LCHOOSE, {{7.5, 2.5}, {7.5, 5.0}});
  check_fd("lmultiply", OP_LMULTIPLY, {{1.5, 0.5}, {-2.0, 3.0}});
  check_fd("log_falling_factorial", OP_LOG_FALLING_FACTORIAL,
           {{7.5, 2.5}, {3.0, 0.5}});
  check_fd("log_inv_logit_diff", OP_LOG_INV_LOGIT_DIFF,
           {{1.5, 0.5}, {0.7, -1.2}});
  check_fd("log_modified_bessel_first_kind", OP_LOG_MODIFIED_BESSEL_1,
           {{0.9, 1.1}, {-0.5, 2.0}, {3.25, 7.0}});
  check_fd("log_modified_bessel_first_kind order 0", OP_LOG_MODIFIED_BESSEL_1,
           {{0.0, 2.0}, {0.0, 50.0}, {0.0, 600.0}}, false, true);
  check_fd("log_rising_factorial", OP_LOG_RISING_FACTORIAL,
           {{0.9, 1.1}, {3.0, 0.5}});
  check_fd("owens_t", OP_OWENS_T, {{0.5, 1.5}, {-1.2, 0.7}});
  check_fd_int("bessel_first_kind", OP_BESSEL_1, true, {{1.5, 0}, {3.7, 2}});
  check_fd_int("bessel_second_kind", OP_BESSEL_2, true, {{1.5, 0}, {0.7, 3}});
  check_fd_int("modified_bessel_first_kind", OP_MODIFIED_BESSEL_1, true,
               {{1.5, 0}, {3.0, 2}});
  check_fd_int("modified_bessel_second_kind", OP_MODIFIED_BESSEL_2, true,
               {{1.5, 0}, {3.0, 2}});
  check_fd_int("binary_log_loss", OP_BINARY_LOG_LOSS, true,
               {{0.3, 0}, {0.3, 1}});
  check_fd_int("lmgamma", OP_LMGAMMA, true, {{2.5, 3}, {10.0, 4}});
  check_fd_int("falling_factorial", OP_FALLING_FACTORIAL, false,
               {{5.5, 2}, {10.25, 4}});
  check_fd_int("rising_factorial", OP_RISING_FACTORIAL, false,
               {{2.5, 3}, {7.0, 2}});
  check_fd_int("ldexp", OP_LDEXP, false, {{1.5, 3}, {-0.7, -10}});

  check_bessel_truth();
  check_bessel_subnormal_seed();

  for (uint16_t op : {OP_ATAN2, OP_LCHOOSE, OP_OWENS_T, OP_BESSEL_1, OP_LDEXP})
    expect_true(
        "closed form mechanism",
        std::string(stanli::kernel(op).derivative_mechanism) == "closed form");
  return finish("test_novar_p2");
}
