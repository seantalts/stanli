#ifndef STANLI_TESTS_TEST_STDLIB_DENSITY_FAMILIES_HPP
#define STANLI_TESTS_TEST_STDLIB_DENSITY_FAMILIES_HPP

#include "test_stdlib_density_common.hpp"

namespace stdlib_density_test {
#include "stdlib_density_points.inc"

// Every point of the family in the table, all arguments active: a scalar
// call, then one summed call of all the points (the block path) with each
// element's partials and, elementwise, its value.
//
// Every kernel is held to the bound against the independent true value at
// every point, or to at least Stan Math's own finite distance from truth when
// Stan Math is finite and over the bound. When Stan Math is non-finite, the
// kernel is still held strictly to the bound against the true value. Prints,
// per region, the worst distance from the true value in ULP of it, and the
// counts of values that are ill-conditioned, over the bound and not finite,
// for the kernel and for Stan Math.
template <class R>
void test_accuracy() {
  constexpr int K = R::K;
  const std::string name = R::kName;
  const unsigned all = (1u << K) - 1;
  std::vector<const DensityPoint*> pts;
  for (const auto& p : kDensityPoints)
    if (name == p.family) pts.push_back(&p);
  check(!pts.empty(), name + " has points");
  In vin(K);
  for (const DensityPoint* p : pts)
    for (int k = 0; k < K; ++k) vin[(size_t)k].push_back(p->x[k]);
  const Call vec =
      run_kernel(R::kOp, vin, DensityMode{(uint8_t)all, false, false});
  const Call elt =
      run_kernel(R::kOp, vin, DensityMode{(uint8_t)all, true, false});
  const Call want_vec = stan_call<R>(vin, all, false);
  check(vec.error.empty() && elt.error.empty() && want_vec.error.empty(),
        name + " summed call runs");
  std::vector<std::string> regions;
  std::vector<int> counts;
  std::vector<Worst> kernel, stan;
  for (size_t i = 0; i < pts.size(); ++i) {
    const DensityPoint& p = *pts[i];
    size_t r =
        std::find(regions.begin(), regions.end(), p.region) - regions.begin();
    if (r == regions.size()) {
      regions.push_back(p.region);
      counts.push_back(0);
      kernel.emplace_back();
      stan.emplace_back();
    }
    ++counts[r];
    In in(K);
    for (int k = 0; k < K; ++k) in[(size_t)k] = {p.x[k]};
    const Call got =
        run_kernel(R::kOp, in, DensityMode{(uint8_t)all, false, false});
    const Call want = stan_call<R>(in, all, false);
    std::string at = name + " " + p.region + " at (";
    for (int k = 0; k < K; ++k) {
      char buf[32];
      std::snprintf(buf, sizeof buf, "%s%.17g", k ? ", " : "", p.x[k]);
      at += buf;
    }
    at += ")";
    if (!got.error.empty() || !want.error.empty()) {
      check(false, at + " runs: " + got.error + want.error);
      continue;
    }
    for (int o = 0; o <= K; ++o) {
      const double t = o == 0 ? p.lp : p.grad[o - 1];
      const double A = o == 0 ? p.lp_scale : p.grad_scale[o - 1];
      // The scalar call, then the summed one (Stan Math has no elementwise
      // value, so its scalar value stands for both).
      const double ys[2] = {o == 0 ? got.lp : got.grad[(size_t)o - 1][0],
                            o == 0 ? elt.elt[i] : vec.grad[(size_t)o - 1][i]};
      const double cs[2] = {o == 0 ? want.lp : want.grad[(size_t)o - 1][0],
                            o == 0 ? want.lp : want_vec.grad[(size_t)o - 1][i]};
      // Each engine's farther call.
      const auto farther = [t](const double* v) {
        return !std::isfinite(v[1]) || std::fabs(v[1] - t) > std::fabs(v[0] - t)
                   ? v[1]
                   : v[0];
      };
      kernel[r].add(farther(ys), t, A);
      stan[r].add(farther(cs), t, A);
      for (int v = 0; v < 2; ++v) {
        const double c = cs[v];
        const double ratio = tier_ratio(ys[v], t, A);
        const bool ok = verdict(ys[v], t, A) != Verdict::kOver ||
                        (std::isfinite(ys[v]) && std::isfinite(c) &&
                         std::fabs(ys[v] - t) <= std::fabs(c - t));
        char msg[160];
        std::snprintf(
            msg, sizeof msg,
            ": %.17g, true %.17g (%.3g of the bound), Stan Math %.17g", ys[v],
            t, ratio / kBound, c);
        check(ok, at + (v ? " summed " : " scalar ") +
                      (o ? "partial " + std::to_string(o - 1) : "value") + msg);
      }
    }
  }
  for (size_t r = 0; r < regions.size(); ++r)
    std::printf(
        "ACCURACY %-24s %-10s %4d points | kernel %9.3g ULP, %3d ill, %3d "
        "over, %3d not finite | Stan Math %9.3g ULP, %3d ill, %3d over, %3d "
        "not finite\n",
        name.c_str(), regions[r].c_str(), counts[r], kernel[r].ulps,
        kernel[r].ill, kernel[r].over, kernel[r].nonfinite, stan[r].ulps,
        stan[r].ill, stan[r].over, stan[r].nonfinite);
}

template <class R>
void test_family() {
  constexpr int K = R::K;
  const std::string name = R::kName;
  std::mt19937_64 rng(7);
  // Boundary vector lengths straddling kShortLogSumExp (8), density block
  // size kB (64), and kFoldMinTerms (256), plus partial/multi-block sizes
  // (37, 150) and empty/scalar edges (0, 1).
  for (const int n : {0, 1, 8, 9, 37, 64, 65, 150, 255, 256})
    for (int shape = 0; shape < (1 << K); ++shape) {
      if (n == 0 && shape == 0) continue;
      if (n == 1 && shape != 0 && shape != (1 << K) - 1) continue;
      In in(K);
      for (int k = 0; k < K; ++k) {
        std::uniform_real_distribution<double> u(R::lo[k], R::hi[k]);
        in[(size_t)k].resize((shape >> k) & 1 ? (size_t)n : 1);
        for (double& x : in[(size_t)k]) x = u(rng);
      }
      // Precompute elementwise Stan Math values once per (n, shape); non-propto
      // lp is independent of the activity mask.
      std::vector<double> want_elt;
      if (n > 0 && shape != 0) {
        want_elt.resize((size_t)n);
        for (int i = 0; i < n; ++i) {
          In one(K);
          for (int k = 0; k < K; ++k)
            one[(size_t)k] = {
                in[(size_t)k][in[(size_t)k].size() == 1 ? 0 : (size_t)i]};
          want_elt[(size_t)i] = stan_call<R>(one, 0u, false).lp;
        }
      }
      for (unsigned active = 0; active < (1u << K); ++active)
        for (bool propto : {false, true}) {
          const std::string tag = name + " n " + std::to_string(n) + " shape " +
                                  std::to_string(shape) + " active " +
                                  std::to_string(active) +
                                  (propto ? " propto" : "");
          DensityMode mode{(uint8_t)active, false, propto};
          const Call got = run_kernel(R::kOp, in, mode);
          const Call want = stan_call<R>(in, active, propto);
          check(got.error.empty() && want.error.empty(), tag + " runs");
          if (!propto) {
            check(same_call(got, want, active),
                  tag + ": " + show(got) + " want " + show(want));
          } else {
            check(same_grads(got, want, active),
                  tag + " grads: " + show(got) + " want " + show(want));
            if (active == 0u || n == 0) {
              check(close(got.lp, want.lp, 1e-13),
                    tag + " lp0: " + show(got) + " want " + show(want));
            } else {
              In in2 = in;
              for (int k = 0; k < K; ++k) {
                if (!((active >> k) & 1u)) continue;
                std::uniform_real_distribution<double> u(R::lo[k], R::hi[k]);
                for (double& x : in2[(size_t)k]) x = u(rng);
              }
              const Call got2 = run_kernel(R::kOp, in2, mode);
              const Call want2 = stan_call<R>(in2, active, true);
              check(got2.error.empty() && want2.error.empty() &&
                        close(got2.lp - got.lp, want2.lp - want.lp, 1e-11),
                    tag + " lp_diff: got " +
                        std::to_string(got2.lp - got.lp) + " want " +
                        std::to_string(want2.lp - want.lp));
            }
          }
          // Elementwise: element i is the scalar density at element i.
          if (n == 0 || propto || shape == 0) continue;
          mode.elementwise = true;
          const Call elt = run_kernel(R::kOp, in, mode);
          for (int i = 0; i < n; ++i) {
            check(close(elt.elt[(size_t)i], want_elt[(size_t)i], 1e-13),
                  tag + " elementwise " + std::to_string(i));
          }
        }
    }
  // Outside the support: -inf and no gradient.
  const In out = R::outside();
  if (!out.empty()) {
    const unsigned all = (1u << K) - 1;
    const Call got =
        run_kernel(R::kOp, out, DensityMode{(uint8_t)all, false, false});
    check(got.lp == -INFINITY, name + " outside the support is -inf");
    for (int k = 1; k < K; ++k)
      check(got.grad[(size_t)k][0] == 0.0,
            name + " outside the support has no gradient");
  }
  // Far in a tail, where an intermediate such as erfc(z) is subnormal:
  // every partial that Stan Math gives finite is finite.
  const In tail = R::tail();
  if (!tail.empty()) {
    const unsigned all = (1u << K) - 1;
    const Call got =
        run_kernel(R::kOp, tail, DensityMode{(uint8_t)all, false, false});
    const Call want = stan_call<R>(tail, all, false);
    check(got.error.empty() && want.error.empty(), name + " tail runs");
    for (int k = 0; k < K && got.error.empty(); ++k)
      check(!std::isfinite(want.grad[(size_t)k][0]) ||
                std::isfinite(got.grad[(size_t)k][0]),
            name + " tail partial " + std::to_string(k) + ": " +
                std::to_string(got.grad[(size_t)k][0]) + " want " +
                std::to_string(want.grad[(size_t)k][0]));
  }
  // Invalid arguments: Stan Math's error, with every activity and propto,
  // which decide whether Stan Math checks before returning 0; and with an
  // empty argument, which some families return 0 for before checking.
  std::vector<In> cases = R::bad();
  if (!out.empty()) cases.push_back(out);
  for (size_t b = 0; b < cases.size(); ++b)
    for (unsigned active : {0u, 1u, (1u << K) - 1})
      for (bool propto : {false, true})
        for (bool empty : {false, true}) {
          In in = cases[b];
          if (empty) {
            // An empty first argument, the others as scalars (their last
            // element, where the invalid values mostly are).
            in[0].clear();
            for (size_t k = 1; k < in.size(); ++k) in[k] = {in[k].back()};
          }
          const std::string tag = name + " case " + std::to_string(b) +
                                  " active " + std::to_string(active) +
                                  (propto ? " propto" : "") +
                                  (empty ? " empty" : "");
          const Call got = run_kernel(
              R::kOp, in, DensityMode{(uint8_t)active, false, propto});
          const Call want = stan_call<R>(in, active, propto);
          check(same_call(got, want, active),
                tag + ": " + show(got) + " want " + show(want));
        }
}
template <class R>
void test_ieee_edges() {
  constexpr int K = R::K;
  const std::string name = R::kName;
  In base(K);
  for (int k = 0; k < K; ++k) base[(size_t)k] = {0.5 * (R::lo[k] + R::hi[k])};

  const double pos_inf = INFINITY;
  const double neg_inf = -INFINITY;
  const double qnan = NAN;
  const double sub = 1e-308;
  const double sub_recip = 1e-309;  // below 1 / DBL_MAX (~5.56e-309)

  // Deterministic IEEE-754 edge inputs per argument slot: signed zeros,
  // subnormals (both above and below 1/DBL_MAX), signed infinities, NaN, and
  // mixed {±Inf, NaN} vectors.
  for (int k = 0; k < K; ++k) {
    const double mid = base[(size_t)k][0];
    const std::vector<std::pair<const char*, std::vector<double>>> edges = {
        {"+0.0", {0.0}},
        {"-0.0", {-0.0}},
        {"+sub", {sub}},
        {"-sub", {-sub}},
        {"+sub_recip", {sub_recip}},
        {"-sub_recip", {-sub_recip}},
        {"+inf", {pos_inf}},
        {"-inf", {neg_inf}},
        {"nan", {qnan}},
        {"{+inf,nan}", {pos_inf, qnan}},
        {"{-inf,nan}", {neg_inf, qnan}},
        {"{nan,+inf}", {qnan, pos_inf}},
        {"{nan,-inf}", {qnan, neg_inf}},
        {"{mid,+inf,nan}", {mid, pos_inf, qnan}},
        {"{mid,-inf,nan}", {mid, neg_inf, qnan}},
        {"{+0,-0,+sub,mid}", {0.0, -0.0, sub, mid}},
    };
    for (const auto& [label, vals] : edges) {
      In in = base;
      in[(size_t)k] = vals;
      std::vector<unsigned> masks = {0u, (1u << K) - 1};
      for (int m = 0; m < K; ++m) masks.push_back(1u << m);
      for (unsigned active : masks)
        for (bool propto : {false, true}) {
          const std::string tag =
              name + " ieee arg " + std::to_string(k) + " " + label +
              " active " + std::to_string(active) + (propto ? " propto" : "");
          const Call got = run_kernel(
              R::kOp, in, DensityMode{(uint8_t)active, false, propto});
          const Call want = stan_call<R>(in, active, propto);
          auto same_nonfinite_lp = [](double a, double b) {
            if (std::isfinite(a) && std::isfinite(b)) return true;
            return a == b || (std::isnan(a) && std::isnan(b));
          };
          bool ok = propto
                        ? (same_grads(got, want, active) &&
                           (!got.error.empty() ||
                            (same_nonfinite_lp(got.lp, want.lp) &&
                             (active != 0u || close(got.lp, want.lp, 1e-13)))))
                        : same_call(got, want, active);
          if (!ok && got.error.empty() && want.error.empty()) {
            const std::string lbl(label);
            auto check_grads = [&](auto component_ok) {
              for (size_t j = 0; j < want.grad.size(); ++j) {
                if (!((active >> j) & 1)) continue;
                for (size_t i = 0; i < want.grad[j].size(); ++i)
                  if (!component_ok(j, got.grad[j][i], want.grad[j][i]))
                    return false;
              }
              return true;
            };
            // Narrow, component-specific exceptions where Stan Math produces
            // NaN or overflows while stdlib computes exact finite/analytic
            // values (or where extreme subnormal power/log-inv overflow yields
            // inf - inf = NaN on a single named component).
            if (name == "exp_mod_normal" && k == 2 && lbl == "+sub") {
              // Stan Math's d/dsigma is NaN at sigma=1e-308; exact analytic
              // limit at y==mu is -lambda * sqrt(2/pi).
              const double want_ds = -base[3][0] * std::sqrt(2.0 / M_PI);
              ok = close(got.lp, want.lp, 1e-13) &&
                   check_grads([&](size_t j, double gg, double wg) {
                     return j == 2 ? close(gg, want_ds, 1e-11)
                                   : close(gg, wg, 1e-12);
                   });
            } else if (name == "exp_mod_normal" && k == 2 &&
                       lbl == "+sub_recip") {
              // Stan Math computes inv(1e-309)=+inf -> 0*inf=NaN.
              // Analytic lp at y==mu is log(lambda) - log(2) (or 0 if propto
              // drops lambda/const); d/dy and d/dmu overflow (+-lambda *
              // sqrt(2/pi) / sigma), and d/dsigma is the limit
              // -lambda * sqrt(2/pi), as at +sub: z = 0 / sigma adds nothing.
              const double lam = base[3][0];
              const double want_ds = -lam * std::sqrt(2.0 / M_PI);
              const double want_lp = propto
                                         ? ((active & 8u) ? std::log(lam) : 0.0)
                                         : (std::log(lam) - std::log(2.0));
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     if (j == 0) return gg == INFINITY;
                     if (j == 1) return gg == -INFINITY;
                     if (j == 2) return close(gg, want_ds, 1e-11);
                     return close(gg, 1.0 / lam, 1e-12);
                   });
            } else if (name == "exp_mod_normal" && k == 0 && lbl == "-inf") {
              // The density is 0 at y = -inf: lp = -inf, where Stan Math
              // computes inf - inf = NaN. The partials of a log density of
              // -inf have no value; they agree with Stan Math's.
              ok = got.lp == -INFINITY && std::isnan(want.lp) &&
                   check_grads([&](size_t, double gg, double wg) {
                     return close(gg, wg, 1e-12);
                   });
            } else if (name == "skew_normal" && k == 2 && lbl == "+sub_recip") {
              // Stan Math computes inv(1e-309)=+inf -> NaN; exact lp at y==mu
              // is -0.5*log(2*pi) - log(sigma) with grad [0, 0, -inf, 0].
              const double want_lp =
                  propto ? ((active & 4u) ? -std::log(sub_recip) : 0.0)
                         : (-0.5 * std::log(2.0 * M_PI) - std::log(sub_recip));
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     return j == 2 ? gg == -INFINITY : gg == 0.0;
                   });
            } else if (name == "skew_double_exponential" && k == 2 &&
                       lbl == "+sub_recip") {
              // At y == mu, d/dsigma = -1/sigma, which overflows to -inf
              // (Stan Math: inv(1e-309) = +inf, then NaN).
              const double tau = base[3][0];
              const double want_lp =
                  propto ? (((active & 4u) ? -std::log(sub_recip) : 0.0) +
                            ((active & 8u) ? std::log(tau * (1.0 - tau)) : 0.0))
                         : (std::log(2.0) + std::log(tau * (1.0 - tau)) -
                            std::log(sub_recip));
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     return j == 2 ? gg == -INFINITY : gg == 0.0;
                   });
            } else if (name == "double_exponential" && k == 2 &&
                       lbl == "+sub_recip") {
              // At y == mu, d/dsigma = -1/sigma overflows to -inf.
              const double want_lp =
                  propto ? ((active & 4u) ? -std::log(sub_recip) : 0.0)
                         : (-std::log(2.0) - std::log(sub_recip));
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     return j == 2 ? gg == -INFINITY : gg == 0.0;
                   });
            } else if (name == "logistic" && k == 2 && lbl == "+sub_recip") {
              const double want_lp =
                  propto ? (((active & 4u) ? -std::log(sub_recip) : 0.0) +
                            ((active & 7u) ? -2.0 * std::log(2.0) : 0.0))
                         : (-std::log(sub_recip) - 2.0 * std::log(2.0));
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     return j == 2 ? gg == -INFINITY : gg == 0.0;
                   });
            } else if (name == "gumbel" && k == 2 && lbl == "+sub_recip") {
              const double want_lp =
                  propto ? (((active & 4u) ? -std::log(sub_recip) : 0.0) +
                            ((active & 7u) ? -1.0 : 0.0))
                         : (-std::log(sub_recip) - 1.0);
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     return j == 2 ? gg == -INFINITY : gg == 0.0;
                   });
            } else if (name == "loglogistic" && k == 0 && lbl == "+sub_recip") {
              // Stan Math gives dy=NaN; exact analytic derivative (beta-1)/y =
              // +inf.
              ok = close(got.lp, want.lp, 1e-13) &&
                   check_grads([&](size_t j, double gg, double wg) {
                     return j == 0 ? gg == INFINITY : close(gg, wg, 1e-12);
                   });
            } else if (name == "pareto_type_2" && ((k == 0 && lbl == "+inf") ||
                                                   (k == 1 && lbl == "-inf"))) {
              // Stan Math gives d/dlambda = NaN; exact limit is alpha / lambda.
              const double want_dl = base[3][0] / base[2][0];
              ok = got.lp == -INFINITY && want.lp == -INFINITY &&
                   check_grads([&](size_t j, double gg, double wg) {
                     return j == 2 ? close(gg, want_dl, 1e-11)
                                   : close(gg, wg, 1e-12);
                   });
            } else if (name == "pareto_type_2" && k == 2 &&
                       (lbl == "+sub" || lbl == "+sub_recip")) {
              // Stan Math overflows (y-mu)/lambda to +inf -> lp = -inf; stdlib
              // uses log(lambda+d) - log(lambda) for exact finite lp and
              // exact analytic dy, dmu, dalpha. d/dlambda is
              // alpha/lambda - (alpha+1)/(lambda+d) (log(lambda), which two
              // terms share, has one pullback with seed alpha): 1.65e308 at
              // +sub, and +inf at +sub_recip, where alpha/lambda overflows.
              const double d = base[0][0] - base[1][0];
              const double lam = lbl == "+sub" ? sub : sub_recip;
              const double a = base[3][0];
              const double log_ratio = std::log(lam + d) - std::log(lam);
              const double want_lp =
                  propto
                      ? (((active & 8u) ? std::log(a) : 0.0) +
                         ((active & 4u) ? -std::log(lam) : 0.0) +
                         ((active & 15u) ? -(a + 1.0) * log_ratio : 0.0))
                      : (std::log(a) - std::log(lam) - (a + 1.0) * log_ratio);
              const double want_dy = -(a + 1.0) / (lam + d);
              const double want_da = 1.0 / a - log_ratio;
              const double want_dl = a / lam - (a + 1.0) / (lam + d);
              ok = close(got.lp, want_lp, 1e-11) &&
                   check_grads([&](size_t j, double gg, double) {
                     if (j == 0) return close(gg, want_dy, 1e-12);
                     if (j == 1) return close(gg, -want_dy, 1e-12);
                     if (j == 2) return close(gg, want_dl, 1e-12);
                     return close(gg, want_da, 1e-11);
                   });
            } else if ((name == "inv_gamma" || name == "inv_chi_square") &&
                       k == 0 && (lbl == "+sub" || lbl == "+sub_recip")) {
              // Sum of -(alpha+1)/y (-inf) and +beta/y^2 (+inf) gives dy = NaN.
              ok = close(got.lp, want.lp, 1e-12) &&
                   check_grads([&](size_t j, double gg, double wg) {
                     return j == 0 ? std::isnan(gg) : close(gg, wg, 1e-12);
                   });
            } else if (((name == "weibull" && k == 2) ||
                        (name == "frechet" && k == 0)) &&
                       (lbl == "+sub" || lbl == "+sub_recip")) {
              // Power overflow (p = +inf, lp = -inf): FMA correction pullback
              // yields NaN on y/scale (and alpha at +sub_recip where z = +inf).
              ok = got.lp == -INFINITY && want.lp == -INFINITY &&
                   check_grads([&](size_t j, double gg, double wg) {
                     if (j == 0 || j == 2) return std::isnan(gg);
                     return lbl == "+sub_recip" ? std::isnan(gg) : gg == wg;
                   });
            }
          }
          check(ok, tag + ": " + show(got) + " want " + show(want));
        }
    }
  }
}

}  // namespace stdlib_density_test

#endif  // STANLI_TESTS_TEST_STDLIB_DENSITY_FAMILIES_HPP
