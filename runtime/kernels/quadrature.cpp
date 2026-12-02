// One runtime kernel for the complete one-dimensional quadrature family.
// Algorithm selection and tolerances live in QuadratureSpec; callback
// execution is shared with ODE/algebra through RetainedCallback/RhsProgram.
#include <stanli/graph.hpp>
#include <stanli/island.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/ode_prog.hpp>
#include <stanli/optable.hpp>
#include <stanli/quadrature.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <boost/math/quadrature/exp_sinh.hpp>
#include <boost/math/quadrature/sinh_sinh.hpp>
#include <boost/math/quadrature/tanh_sinh.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace stanli {
namespace {

struct QuadratureNodeEntry {
  uint64_t x_bits = 0;
  uint64_t xc_bits = 0;
  double f_val = 0.0;
  uint32_t gen = 0;
};

struct QuadratureWorkspace {
  std::vector<double> values;
  std::vector<double> adjoints;
  RhsWorkspace fallback;
  // Per-solve open-addressed cache of (x, xc) -> (f, df/dtheta[0..P-1]).
  // Boost's quadrature rules visit the same deterministic node sequence for f
  // and for each component integral df/dtheta[j], and one reverse pass produces
  // all P partials simultaneously. Reusing them across passes is bitwise exact.
  static constexpr size_t kNodeCacheSize = 2048;
  static constexpr size_t kNodeCacheMask = kNodeCacheSize - 1;
  static constexpr size_t kNodeCacheMaxProbe = 8;
  static constexpr size_t kNodeCacheMaxParams = 256;
  std::vector<QuadratureNodeEntry> node_cache;
  std::vector<double> node_grads;
  uint32_t node_cache_gen = 0;
  // Boost's double-exponential integrators build their abscissa/weight tables
  // in their constructors, whereas integrate(...) is const and stateless.
  // Caching per Executor/Op avoids rebuilding those tables on every node pass
  // and every gradient evaluation while producing bitwise-identical quadrature.
  std::optional<boost::math::quadrature::tanh_sinh<double>> tanh_sinh_cache;
  size_t tanh_sinh_mr = 0;
  std::optional<boost::math::quadrature::exp_sinh<double>> exp_sinh_cache;
  size_t exp_sinh_mr = 0;
  std::optional<boost::math::quadrature::sinh_sinh<double>> sinh_sinh_cache;
  size_t sinh_sinh_mr = 0;

  void reset_node_cache(size_t n_params) {
    if (node_cache.size() != kNodeCacheSize) {
      node_cache.assign(kNodeCacheSize, QuadratureNodeEntry{});
      node_cache_gen = 0;
    }
    if (node_grads.size() < kNodeCacheSize * n_params) {
      node_grads.resize(kNodeCacheSize * n_params);
    }
    if (++node_cache_gen == 0) {
      for (auto& e : node_cache) e.gen = 0;
      node_cache_gen = 1;
    }
  }

  static uint64_t double_bits(double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
  }

  static size_t hash_node(uint64_t xb, uint64_t xcb) {
    uint64_t h = xb ^ (xcb * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return static_cast<size_t>(h) & kNodeCacheMask;
  }

  const boost::math::quadrature::tanh_sinh<double>& tanh_sinh(size_t mr) {
    if (!tanh_sinh_cache || tanh_sinh_mr != mr) {
      tanh_sinh_cache.emplace(mr);
      tanh_sinh_mr = mr;
    }
    return *tanh_sinh_cache;
  }

  const boost::math::quadrature::exp_sinh<double>& exp_sinh(size_t mr) {
    if (!exp_sinh_cache || exp_sinh_mr != mr) {
      exp_sinh_cache.emplace(mr);
      exp_sinh_mr = mr;
    }
    return *exp_sinh_cache;
  }

  const boost::math::quadrature::sinh_sinh<double>& sinh_sinh(size_t mr) {
    if (!sinh_sinh_cache || sinh_sinh_mr != mr) {
      sinh_sinh_cache.emplace(mr);
      sinh_sinh_mr = mr;
    }
    return *sinh_sinh_cache;
  }
};

// Mirrors stan::math::integrate (Integrate1D) and stan::math::integrate_de
// (DoubleExponential) using cached Boost double-exponential tables.
template <bool MixedTol, typename F>
double integrate_de_cached(QuadratureWorkspace& ws, const F& f, double a,
                           double b, double relative_tolerance,
                           double absolute_tolerance, size_t mr_tanh,
                           size_t mr_exp_sinh) {
  const char* function =
      MixedTol ? "integrate_1d_double_exponential" : "integrate";
  double error1 = 0.0;
  double error2 = 0.0;
  double L1 = 0.0;
  double L2 = 0.0;
  size_t levels = 0;

  auto check_one = [&](double e, double L) {
    const double threshold =
        MixedTol ? std::max(relative_tolerance * L, absolute_tolerance)
                 : relative_tolerance * L;
    if (e > threshold) {
      if constexpr (MixedTol) {
        stan::math::throw_domain_error(
            function, "error estimate of integral", e, "",
            " exceeds max(relative_tolerance * L1, absolute_tolerance)");
      } else {
        stan::math::throw_domain_error(
            function, "error estimate of integral", e, "",
            " exceeds the given relative tolerance times norm of integral");
      }
    }
  };
  auto check_two = [&](double e1, double e2, double La, double Lb) {
    const double ta =
        MixedTol ? std::max(relative_tolerance * La, absolute_tolerance)
                 : relative_tolerance * La;
    const double tb =
        MixedTol ? std::max(relative_tolerance * Lb, absolute_tolerance)
                 : relative_tolerance * Lb;
    if (e1 > ta) {
      if constexpr (MixedTol) {
        stan::math::throw_domain_error(
            function, "error estimate of integral below zero", e1, "",
            " exceeds max(relative_tolerance * L1, absolute_tolerance) for "
            "the lower piece of the split");
      } else {
        stan::math::throw_domain_error(
            function, "error estimate of integral below zero", e1, "",
            " exceeds the given relative tolerance times norm of "
            "integral below zero");
      }
    }
    if (e2 > tb) {
      if constexpr (MixedTol) {
        stan::math::throw_domain_error(
            function, "error estimate of integral above zero", e2, "",
            " exceeds max(relative_tolerance * L1, absolute_tolerance) for "
            "the upper piece of the split");
      } else {
        stan::math::throw_domain_error(
            function, "error estimate of integral above zero", e2, "",
            " exceeds the given relative tolerance times norm of "
            "integral above zero");
      }
    }
  };

  auto f_inf = [&f](double x) { return f(x, stan::math::NOT_A_NUMBER); };
  if (std::isinf(a) && std::isinf(b)) {
    const double Q =
        ws.sinh_sinh(mr_exp_sinh)
            .integrate(f_inf, relative_tolerance, &error1, &L1, &levels);
    check_one(error1, L1);
    return Q;
  }
  if (std::isinf(a)) {
    const auto& integrator = ws.exp_sinh(mr_exp_sinh);
    if (b <= 0.0) {
      const double Q = integrator.integrate(f_inf, a, b, relative_tolerance,
                                            &error1, &L1, &levels);
      check_one(error1, L1);
      return Q;
    }
    const auto& integrator_right = ws.tanh_sinh(mr_tanh);
    const double Q =
        integrator.integrate(f_inf, a, 0.0, relative_tolerance, &error1, &L1,
                             &levels) +
        integrator_right.integrate(f_inf, 0.0, b, relative_tolerance, &error2,
                                   &L2, &levels);
    check_two(error1, error2, L1, L2);
    return Q;
  }
  if (std::isinf(b)) {
    const auto& integrator = ws.exp_sinh(mr_exp_sinh);
    if (a >= 0.0) {
      const double Q = integrator.integrate(f_inf, a, b, relative_tolerance,
                                            &error1, &L1, &levels);
      check_one(error1, L1);
      return Q;
    }
    const auto& integrator_left = ws.tanh_sinh(mr_tanh);
    const double Q =
        integrator_left.integrate(f_inf, a, 0.0, relative_tolerance, &error1,
                                  &L1, &levels) +
        integrator.integrate(f_inf, relative_tolerance, &error2, &L2, &levels);
    check_two(error1, error2, L1, L2);
    return Q;
  }
  auto f_fin = [&f](double x, double xc) { return f(x, xc); };
  const auto& integrator = ws.tanh_sinh(mr_tanh);
  if (a < 0.0 && b > 0.0) {
    const double Q = integrator.integrate(f_fin, a, 0.0, relative_tolerance,
                                          &error1, &L1, &levels) +
                     integrator.integrate(f_fin, 0.0, b, relative_tolerance,
                                          &error2, &L2, &levels);
    check_two(error1, error2, L1, L2);
    return Q;
  }
  const double Q = integrator.integrate(f_fin, a, b, relative_tolerance,
                                        &error1, &L1, &levels);
  check_one(error1, L1);
  return Q;
}

struct QuadratureState : KernelState {
  QuadratureWorkspace workspace;
};

KernelState* make_quadrature_state(const Op&, const Slot*) {
  return new QuadratureState();
}

struct MirIntegrand {
  const QuadratureSpec* spec;
  EvalState* eval_state = nullptr;
  mutable RhsWorkspace* workspace = nullptr;
  mutable RhsWorkspace local_workspace;

  template <typename Theta>
  auto operator()(double x, double xc, std::ostream*,
                  const Theta& theta_expr) const {
    using DecayedTheta = std::decay_t<Theta>;
    using T = typename DecayedTheta::Scalar;
    RhsWorkspace& ws = workspace ? *workspace : local_workspace;
    const T* theta_ptr = nullptr;
    Eigen::Matrix<T, Eigen::Dynamic, 1> theta_copy;
    if constexpr (std::is_base_of_v<Eigen::PlainObjectBase<DecayedTheta>,
                                    DecayedTheta>) {
      theta_ptr = theta_expr.data();
    } else {
      theta_copy.resize(theta_expr.size());
      for (Eigen::Index i = 0; i < theta_expr.size(); ++i)
        theta_copy(i) = theta_expr.coeff(i);
      theta_ptr = theta_copy.data();
    }
    if (spec->prog.ok) {
      if (spec->prog.out_regs.size() != 1)
        throw std::runtime_error("quadrature: integrand must return one real");
      T out;
      run_rhs_into<T>(spec->prog, x, &xc, theta_ptr,
                      static_cast<size_t>(spec->parameter_count),
                      spec->x_r.data(), &out, ws.get<T>(), eval_state);
      return out;
    }
    const mir::FunDef* callback = spec->callback();
    if (!callback)
      throw std::runtime_error("quadrature: missing integrand callback");
    std::vector<T> result = interpret_packed_callback<T>(
        *spec->funs(), "quadrature integrand", *callback, {{T(x)}, {T(xc)}},
        spec->args, theta_ptr, spec->x_r.data());
    if (result.size() != 1)
      throw std::runtime_error("quadrature: integrand must return one real");
    return result[0];
  }
};

template <typename T_a, typename T_b, typename T_theta>
auto integrate(const QuadratureSpec& spec, const T_a& a, const T_b& b,
               const Eigen::Matrix<T_theta, Eigen::Dynamic, 1>& theta,
               const double* controls, EvalState* state,
               RhsWorkspace* workspace) {
  const double relative = controls ? controls[0] : spec.relative_tolerance;
  const bool modern = spec.method != mir::QuadratureMethod::Integrate1D;
  const double absolute =
      controls && modern ? controls[1] : spec.absolute_tolerance;
  const int steps =
      controls && modern ? static_cast<int>(controls[2]) : spec.max_steps;
  const MirIntegrand f{&spec, state, workspace};
  switch (spec.method) {
    case mir::QuadratureMethod::Integrate1D:
      return stan::math::integrate_1d_impl(f, a, b, relative, nullptr, theta);
    case mir::QuadratureMethod::DoubleExponential:
      return stan::math::integrate_1d_double_exponential_tol(
          f, a, b, relative, absolute, steps, nullptr, theta);
    case mir::QuadratureMethod::GaussKronrod:
      return stan::math::integrate_1d_gauss_kronrod_tol(
          f, a, b, relative, absolute, steps, nullptr, theta);
  }
  throw std::logic_error("quadrature: unknown method");
}

bool direct_quadrature_shape_ok(const KernelCtx& ctx,
                                const QuadratureSpec& spec, bool need_adjoint) {
  if (!spec.prog.ok || spec.parameter_count < 0 ||
      ctx.in[2].len < spec.parameter_count || spec.prog.n_y != 1 ||
      spec.prog.n_th != spec.parameter_count ||
      static_cast<size_t>(spec.prog.n_xr) != spec.x_r.size() ||
      spec.prog.out_regs.size() != 1 || spec.prog.n_regs < 0)
    return false;
  if (need_adjoint) {
    if (!spec.direct_adj_enabled || !spec.direct_adj) return false;
    if (spec.direct_adj->out_regs.size() != 1 || spec.direct_adj->n_regs < 0 ||
        spec.direct_adj->adj.n_regs < 0)
      return false;
  }
  return true;
}

template <bool ActiveA, bool ActiveB, bool ActiveTheta>
void quadrature_eval_direct(KernelCtx& ctx, const QuadratureSpec& spec) {
  const double a = ctx.in[0].data[0];
  const double b = ctx.in[1].data[0];
  const double* theta = ctx.in[2].data;
  const double* controls = ctx.n_in == 4 ? ctx.in[3].data : nullptr;
  const double relative = controls ? controls[0] : spec.relative_tolerance;
  const bool modern = spec.method != mir::QuadratureMethod::Integrate1D;
  const double absolute =
      controls && modern ? controls[1] : spec.absolute_tolerance;
  const int steps =
      controls && modern ? static_cast<int>(controls[2]) : spec.max_steps;

  const char* function = "integrate_1d";
  switch (spec.method) {
    case mir::QuadratureMethod::Integrate1D:
      function = "integrate_1d";
      stan::math::check_less_or_equal(function, "lower limit", a, b);
      break;
    case mir::QuadratureMethod::DoubleExponential:
      function = "integrate_1d_double_exponential";
      stan::math::check_less_or_equal(function, "lower limit", a, b);
      stan::math::check_nonnegative(function, "max_refinements", steps);
      stan::math::check_nonnegative(function, "absolute_tolerance", absolute);
      break;
    case mir::QuadratureMethod::GaussKronrod:
      function = "integrate_1d_gauss_kronrod";
      stan::math::check_less_or_equal(function, "lower limit", a, b);
      stan::math::check_nonnegative(function, "max_depth", steps);
      stan::math::check_nonnegative(function, "absolute_tolerance", absolute);
      break;
  }

  if (a == b) {
    if (stan::math::is_inf(a)) {
      stan::math::throw_domain_error(function, "Integration endpoints are both",
                                     a, "", "");
    }
    ctx.out.data[0] = 0.0;
    if constexpr (ActiveA || ActiveB || ActiveTheta) {
      std::fill(ctx.scratch, ctx.scratch + 2 + ctx.in[2].len, 0.0);
    }
    return;
  }

  QuadratureWorkspace local_workspace;
  QuadratureWorkspace& ws =
      ctx.state ? static_cast<QuadratureState*>(ctx.state)->workspace
                : local_workspace;

  auto run_integrator = [&](const auto& integrand) -> double {
    switch (spec.method) {
      case mir::QuadratureMethod::Integrate1D:
        return integrate_de_cached<false>(ws, integrand, a, b, relative, 0.0,
                                          /*mr_tanh=*/15u,
                                          /*mr_exp_sinh=*/9u);
      case mir::QuadratureMethod::DoubleExponential: {
        const size_t mr = steps < 0 ? 0u : static_cast<size_t>(steps);
        return integrate_de_cached<true>(ws, integrand, a, b, relative,
                                         absolute, mr, mr);
      }
      case mir::QuadratureMethod::GaussKronrod:
        return stan::math::integrate_gk(integrand, a, b, relative, absolute,
                                        steps);
    }
    throw std::logic_error("quadrature: unknown method");
  };

  const RhsProgram& rhs = spec.prog;
  const size_t n_th = static_cast<size_t>(spec.parameter_count);
  const double* x_r = spec.x_r.data();
  const int out_reg = rhs.out_regs[0];
  ws.values.resize(static_cast<size_t>(rhs.n_regs));

  auto eval_f_plain = [&](double x, double xc) -> double {
    detail::seed_rhs_regs<double>(rhs, x, &xc, theta, n_th, x_r, ws.values);
    run_program(static_cast<const Program&>(rhs), ws.values, ctx.eval_state);
    return ws.values[static_cast<size_t>(out_reg)];
  };

  if constexpr (ActiveTheta) {
    const IslandProg& generated = *spec.direct_adj;
    const AdjProgram& reverse = generated.adj;
    const int gen_out_reg = generated.out_regs[0];
    const int gen_out_adj = reverse.adj_reg[static_cast<size_t>(gen_out_reg)];
    const bool use_cache = spec.parameter_count > 0 &&
                           n_th <= QuadratureWorkspace::kNodeCacheMaxParams &&
                           generated.messages.empty();
    ws.values.resize(static_cast<size_t>(generated.n_regs));
    ws.adjoints.resize(static_cast<size_t>(reverse.n_regs));

    if (use_cache) {
      ws.reset_node_cache(n_th);
      const uint32_t gen = ws.node_cache_gen;
      auto eval_node = [&](double x, double xc, double* out_f,
                           const double** out_g) -> bool {
        const uint64_t xb = QuadratureWorkspace::double_bits(x);
        const uint64_t xcb = QuadratureWorkspace::double_bits(xc);
        const size_t start = QuadratureWorkspace::hash_node(xb, xcb);
        size_t empty_slot = QuadratureWorkspace::kNodeCacheSize;
        for (size_t probe = 0; probe < QuadratureWorkspace::kNodeCacheMaxProbe;
             ++probe) {
          const size_t slot =
              (start + probe) & QuadratureWorkspace::kNodeCacheMask;
          const auto& entry = ws.node_cache[slot];
          if (entry.gen != gen) {
            empty_slot = slot;
            break;
          }
          if (entry.x_bits == xb && entry.xc_bits == xcb) {
            *out_f = entry.f_val;
            *out_g = ws.node_grads.data() + slot * n_th;
            return true;
          }
        }
        detail::seed_rhs_regs<double>(rhs, x, &xc, theta, n_th, x_r, ws.values);
        run_program(static_cast<const Program&>(generated), ws.values,
                    ctx.eval_state);
        const double fx = ws.values[static_cast<size_t>(gen_out_reg)];
        std::fill(ws.adjoints.begin(), ws.adjoints.end(), 0.0);
        ws.adjoints[static_cast<size_t>(gen_out_adj)] = 1.0;
        run_adjoint(generated, reverse, ws.values.data(), ws.adjoints.data());
        *out_f = fx;
        if (empty_slot < QuadratureWorkspace::kNodeCacheSize) {
          auto& entry = ws.node_cache[empty_slot];
          entry.x_bits = xb;
          entry.xc_bits = xcb;
          entry.f_val = fx;
          entry.gen = gen;
          double* gdst = ws.node_grads.data() + empty_slot * n_th;
          for (size_t p = 0; p < n_th; ++p) {
            double g = ws.adjoints[static_cast<size_t>(
                reverse.adj_reg[static_cast<size_t>(rhs.th0 + p)])];
            if (stan::math::is_nan(g) && fx == 0.0) g = 0.0;
            gdst[p] = g;
          }
          *out_g = gdst;
          return true;
        }
        return false;
      };

      auto eval_f_cached = [&](double x, double xc) -> double {
        double fx = 0.0;
        const double* g = nullptr;
        eval_node(x, xc, &fx, &g);
        return fx;
      };
      ctx.out.data[0] = run_integrator(eval_f_cached);

      const int64_t scratch_len = 2 + ctx.in[2].len;
      std::fill(ctx.scratch, ctx.scratch + scratch_len, 0.0);
      if constexpr (ActiveA) {
        if (!stan::math::is_inf(a)) ctx.scratch[0] = -eval_f_plain(a, 0.0);
      }
      if constexpr (ActiveB) {
        if (!stan::math::is_inf(b)) ctx.scratch[1] = eval_f_plain(b, 0.0);
      }
      for (size_t j = 0; j < n_th; ++j) {
        const int param_adj = reverse.adj_reg[static_cast<size_t>(rhs.th0 + j)];
        auto eval_grad = [&](double x, double xc) -> double {
          double fx = 0.0;
          const double* g = nullptr;
          if (eval_node(x, xc, &fx, &g)) return g[j];
          double gj = ws.adjoints[static_cast<size_t>(param_adj)];
          if (stan::math::is_nan(gj) && fx == 0.0) gj = 0.0;
          return gj;
        };
        const double adj_j = run_integrator(eval_grad);
        if (stan::math::is_nan(adj_j)) {
          stan::math::throw_domain_error("gradient_of_f", "The gradient of f",
                                         j, "is nan for parameter ", "");
        }
        ctx.scratch[2 + static_cast<int64_t>(j)] = adj_j;
      }
      return;
    }

    ctx.out.data[0] = run_integrator(eval_f_plain);
    const int64_t scratch_len = 2 + ctx.in[2].len;
    std::fill(ctx.scratch, ctx.scratch + scratch_len, 0.0);
    if constexpr (ActiveA) {
      if (!stan::math::is_inf(a)) ctx.scratch[0] = -eval_f_plain(a, 0.0);
    }
    if constexpr (ActiveB) {
      if (!stan::math::is_inf(b)) ctx.scratch[1] = eval_f_plain(b, 0.0);
    }
    for (int j = 0; j < spec.parameter_count; ++j) {
      const int param_adj = reverse.adj_reg[static_cast<size_t>(rhs.th0 + j)];
      auto eval_grad = [&](double x, double xc) -> double {
        detail::seed_rhs_regs<double>(rhs, x, &xc, theta, n_th, x_r, ws.values);
        run_program(static_cast<const Program&>(generated), ws.values,
                    ctx.eval_state);
        const double fx = ws.values[static_cast<size_t>(gen_out_reg)];
        std::fill(ws.adjoints.begin(), ws.adjoints.end(), 0.0);
        ws.adjoints[static_cast<size_t>(gen_out_adj)] = 1.0;
        run_adjoint(generated, reverse, ws.values.data(), ws.adjoints.data());
        double g = ws.adjoints[static_cast<size_t>(param_adj)];
        if (stan::math::is_nan(g) && fx == 0.0) g = 0.0;
        return g;
      };
      const double adj_j = run_integrator(eval_grad);
      if (stan::math::is_nan(adj_j)) {
        stan::math::throw_domain_error("gradient_of_f", "The gradient of f",
                                       static_cast<size_t>(j),
                                       "is nan for parameter ", "");
      }
      ctx.scratch[2 + j] = adj_j;
    }
  } else {
    ctx.out.data[0] = run_integrator(eval_f_plain);
    if constexpr (ActiveA || ActiveB) {
      const int64_t scratch_len = 2 + ctx.in[2].len;
      std::fill(ctx.scratch, ctx.scratch + scratch_len, 0.0);
      if constexpr (ActiveA) {
        if (!stan::math::is_inf(a)) ctx.scratch[0] = -eval_f_plain(a, 0.0);
      }
      if constexpr (ActiveB) {
        if (!stan::math::is_inf(b)) ctx.scratch[1] = eval_f_plain(b, 0.0);
      }
    }
  }
}

template <bool ActiveA, bool ActiveB, bool ActiveTheta>
void quadrature_eval(KernelCtx& ctx, const QuadratureSpec& spec) {
  if constexpr (!ActiveA && !ActiveB && !ActiveTheta) {
    if (direct_quadrature_shape_ok(ctx, spec, /*need_adjoint=*/false)) {
      quadrature_eval_direct<false, false, false>(ctx, spec);
      return;
    }
    RhsWorkspace* ws =
        ctx.state
            ? &static_cast<QuadratureState*>(ctx.state)->workspace.fallback
            : nullptr;
    const double a = ctx.in[0].data[0];
    const double b = ctx.in[1].data[0];
    Eigen::Matrix<double, Eigen::Dynamic, 1> theta(spec.parameter_count);
    for (int i = 0; i < spec.parameter_count; ++i) theta(i) = ctx.in[2].data[i];
    ctx.out.data[0] =
        integrate(spec, a, b, theta, ctx.n_in == 4 ? ctx.in[3].data : nullptr,
                  ctx.eval_state, ws);
    return;
  } else {
    if (spec.direct_adj_enabled &&
        direct_quadrature_shape_ok(ctx, spec, ActiveTheta)) {
      quadrature_eval_direct<ActiveA, ActiveB, ActiveTheta>(ctx, spec);
      return;
    }
    using A = std::conditional_t<ActiveA, stan::math::var, double>;
    using B = std::conditional_t<ActiveB, stan::math::var, double>;
    using T = std::conditional_t<ActiveTheta, stan::math::var, double>;
    RhsWorkspace* ws =
        ctx.state
            ? &static_cast<QuadratureState*>(ctx.state)->workspace.fallback
            : nullptr;
    stan::math::nested_rev_autodiff nested;
    const A a = A(ctx.in[0].data[0]);
    const B b = B(ctx.in[1].data[0]);
    Eigen::Matrix<T, Eigen::Dynamic, 1> theta(spec.parameter_count);
    for (int i = 0; i < spec.parameter_count; ++i)
      theta(i) = T(ctx.in[2].data[i]);

    auto integral =
        integrate(spec, a, b, theta, ctx.n_in == 4 ? ctx.in[3].data : nullptr,
                  ctx.eval_state, ws);
    ctx.out.data[0] = stan::math::value_of(integral);
    const int64_t scratch_len = 2 + ctx.in[2].len;
    std::fill(ctx.scratch, ctx.scratch + scratch_len, 0.0);
    integral.grad();
    if constexpr (ActiveA) ctx.scratch[0] = a.adj();
    if constexpr (ActiveB) ctx.scratch[1] = b.adj();
    if constexpr (ActiveTheta)
      for (int i = 0; i < spec.parameter_count; ++i)
        ctx.scratch[2 + i] = theta(i).adj();
  }
}

void quadrature_fwd(KernelCtx& ctx) {
  if ((ctx.n_in != 3 && ctx.n_in != 4) || ctx.out.len != 1 ||
      ctx.in[0].len != 1 || ctx.in[1].len != 1)
    throw std::runtime_error("quadrature: malformed kernel arguments");
  const auto& spec = *static_cast<const QuadratureSpec*>(ctx.udata);
  if (ctx.n_in == 4 &&
      (ctx.in[3].len !=
           (spec.method == mir::QuadratureMethod::Integrate1D ? 1 : 3) ||
       solver_activity(ctx).any()))
    throw std::invalid_argument(
        "runtime quadrature controls require a value-only solve");
  if (values_only(ctx)) {
    quadrature_eval<false, false, false>(ctx, spec);
    return;
  }
  switch (solver_activity(ctx).byte() & 0x7u) {
    case 0:
      quadrature_eval<false, false, false>(ctx, spec);
      break;
    case 1:
      quadrature_eval<true, false, false>(ctx, spec);
      break;
    case 2:
      quadrature_eval<false, true, false>(ctx, spec);
      break;
    case 3:
      quadrature_eval<true, true, false>(ctx, spec);
      break;
    case 4:
      quadrature_eval<false, false, true>(ctx, spec);
      break;
    case 5:
      quadrature_eval<true, false, true>(ctx, spec);
      break;
    case 6:
      quadrature_eval<false, true, true>(ctx, spec);
      break;
    case 7:
      quadrature_eval<true, true, true>(ctx, spec);
      break;
  }
}

void quadrature_bwd(KernelCtx& ctx) {
  if (!solver_activity(ctx).any()) return;
  int64_t at = 0;
  for (int k = 0; k < ctx.n_in; ++k) {
    for (int64_t i = 0; i < ctx.in[k].len; ++i, ++at)
      if (ctx.in_adj[k].data != nullptr)
        ctx.in_adj[k].data[i] += ctx.out_adj * ctx.scratch[at];
  }
}

int64_t quadrature_scratch(const Op& op, const Slot* slots) {
  if (!solver_activity(op).any()) return 0;
  return sum_in_lens(op, slots);
}

}  // namespace

void register_quadrature_kernels() {
  register_kernel(OP_QUADRATURE,
                  Kernel{quadrature_fwd, quadrature_bwd, quadrature_scratch,
                         make_quadrature_state});
}

}  // namespace stanli
