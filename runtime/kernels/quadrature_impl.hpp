// Shared by the quadrature kernel pieces: quadrature.cpp (the entry points and
// the instantiations without an active theta) and quadrature_theta.cpp (those
// with an active theta). The kernel was one translation unit; it is split so
// that no piece needs more than about 3 GB to compile under GCC -g -O2 (the
// CRAN flags). The pieces share these types by name, in stanli::quad: a
// QuadratureState made in one piece is used in the other.
#ifndef STANLI_KERNELS_QUADRATURE_IMPL_HPP
#define STANLI_KERNELS_QUADRATURE_IMPL_HPP

#include "quadrature_vector.hpp"
#include "solver_common.hpp"

#include <stanli/stanlir_model_runner.hpp>
#include <stanli/optable.hpp>
#include <stanli/quadrature.hpp>

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/err/throw_domain_error.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <stan/math/prim/fun/is_nan.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/prim/functor/integrate_1d.hpp>
#include <stan/math/prim/functor/integrate_1d_double_exponential.hpp>
#include <stan/math/prim/functor/integrate_1d_gauss_kronrod.hpp>
#include <stan/math/prim/functor/iter_tuple_nested.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/is_inf.hpp>
#include <stan/math/rev/fun/is_nan.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/functor/integrate_1d.hpp>
#include <stan/math/rev/functor/integrate_1d_double_exponential.hpp>
#include <stan/math/rev/functor/integrate_1d_gauss_kronrod.hpp>
#include <stan/math/rev/meta.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace stanli {
namespace quad {

struct QuadratureWorkspace {
  // The direct path's runner and its sweep buffers; the var path's runner.
  CallbackRunner callback;
  std::vector<double> seed, sweep;
  CallbackRunner fallback;
  // The vector rules of the gradient (quadrature_vector.hpp): their node
  // tables, scratch, and the results of up to two pieces.
  vec::Tables tables;
  vec::Scratch scratch;
  vec::GaussKronrod gauss_kronrod;
  vec::Result piece[2];
  std::vector<double> wide;  // one node of a split's narrowed second piece
};

// The convergence tests of stan::math::integrate (MixedTol false) and
// stan::math::integrate_de (true): one interval, and an interval split at 0.
template <bool MixedTol>
void de_check_one(double e, double L, double relative_tolerance,
                  double absolute_tolerance) {
  const char* function =
      MixedTol ? "integrate_1d_double_exponential" : "integrate";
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
}

template <bool MixedTol>
void de_check_two(double e1, double e2, double La, double Lb,
                  double relative_tolerance, double absolute_tolerance) {
  const char* function =
      MixedTol ? "integrate_1d_double_exponential" : "integrate";
  const double ta = MixedTol
                        ? std::max(relative_tolerance * La, absolute_tolerance)
                        : relative_tolerance * La;
  const double tb = MixedTol
                        ? std::max(relative_tolerance * Lb, absolute_tolerance)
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
}

// The integrals of n functions, as Stan Math's integrate_1d family computes
// each (the method's rule, tolerances and pieces: stan::math::integrate,
// integrate_de and integrate_gk), from one pass of the method's vector rule
// (quadrature_vector.hpp). g(x, xc, out) writes the n integrands at a node.
// Component 0 is the integrand itself and components 1..P its partials
// d f / d theta_j, which Stan Math integrates one by one
// (integrate_1d_adjoint). A component's result is that of the scalar rule
// run on it alone, so the value is the same with or without gradients.
// checked_component() then applies Stan Math's tests to each.
template <class G>
bool integrate_vector(QuadratureWorkspace& ws, const G& g,
                      mir::QuadratureMethod method, double a, double b,
                      double relative, int steps, size_t n) {
  vec::Tables& T = ws.tables;
  vec::Scratch& S = ws.scratch;
  vec::Result& r0 = ws.piece[0];
  vec::Result& r1 = ws.piece[1];
  bool two = false;
  auto g_inf = [&](double x, double* o) { g(x, stan::math::NOT_A_NUMBER, o); };
  // The second piece of a split. Stan Math stops an integral at a raise in
  // its first piece, so the second piece runs only for the m components
  // before the first one that raised; the rest keep an empty result, which
  // checked_component never reads. The callback still writes all n
  // components, so with m < n a node goes through a buffer of width n.
  auto second = [&](const auto& run) {
    size_t m = 0;
    while (m < n && !r0.raise[m]) ++m;
    if (m == n) {
      run(n, g, g_inf);
    } else if (m > 0) {
      std::vector<double>& wide = ws.wide;
      wide.resize(n);
      auto g_m = [&](double x, double xc, double* o) {
        g(x, xc, wide.data());
        std::copy_n(wide.data(), m, o);
      };
      auto g_m_inf = [&](double x, double* o) {
        g_m(x, stan::math::NOT_A_NUMBER, o);
      };
      run(m, g_m, g_m_inf);
    } else {
      r1.reset(n);
    }
    r1.q.resize(n, 0.0);
    r1.err.resize(n, 0.0);
    r1.l1.resize(n, 0.0);
    r1.raise.resize(n);
    two = true;
  };
  // The cases of integrate_de_cached, piece by piece.
  auto run_de = [&](size_t mr_tanh, size_t mr_exp) {
    if (std::isinf(a) && std::isinf(b)) {
      vec::sinh_sinh(T, S, g_inf, n, relative, mr_exp, r0);
    } else if (std::isinf(a)) {
      if (b <= 0.0) {
        vec::exp_sinh_range(T, S, g_inf, a, b, n, relative, mr_exp, r0);
      } else {
        vec::exp_sinh_range(T, S, g_inf, a, 0.0, n, relative, mr_exp, r0);
        second([&](size_t m, const auto&, const auto& gm_inf) {
          vec::tanh_sinh_x(T, S, gm_inf, 0.0, b, m, relative, mr_tanh, r1);
        });
      }
    } else if (std::isinf(b)) {
      if (a >= 0.0) {
        vec::exp_sinh_range(T, S, g_inf, a, b, n, relative, mr_exp, r0);
      } else {
        vec::tanh_sinh_x(T, S, g_inf, a, 0.0, n, relative, mr_tanh, r0);
        second([&](size_t m, const auto&, const auto& gm_inf) {
          vec::exp_sinh(T, S, gm_inf, m, relative, mr_exp, r1);
        });
      }
    } else if (a < 0.0 && b > 0.0) {
      vec::tanh_sinh_xc(T, S, g, a, 0.0, n, relative, mr_tanh, r0);
      second([&](size_t m, const auto& gm, const auto&) {
        vec::tanh_sinh_xc(T, S, gm, 0.0, b, m, relative, mr_tanh, r1);
      });
    } else {
      vec::tanh_sinh_xc(T, S, g, a, b, n, relative, mr_tanh, r0);
    }
  };
  switch (method) {
    case mir::QuadratureMethod::Integrate1D:
      run_de(15u, 9u);
      break;
    case mir::QuadratureMethod::DoubleExponential: {
      const size_t mr = steps < 0 ? 0u : static_cast<size_t>(steps);
      run_de(mr, mr);
      break;
    }
    case mir::QuadratureMethod::GaussKronrod:
      ws.gauss_kronrod.integrate(g_inf, a, b,
                                 steps < 0 ? 0u : static_cast<unsigned>(steps),
                                 relative, n, r0);
      break;
  }
  return two;
}

// Component j of integrate_vector (`two` pieces), after Stan Math's tests in
// its order: Boost's failures of each piece, then the convergence test.
inline double checked_component(const QuadratureWorkspace& ws,
                                mir::QuadratureMethod method, bool two,
                                size_t j, double relative, double absolute) {
  const vec::Result& r0 = ws.piece[0];
  const vec::Result& r1 = ws.piece[1];
  if (method == mir::QuadratureMethod::GaussKronrod) {
    // stan::math::integrate_gk's test.
    const double e = r0.err[j];
    if (e > std::max(relative * r0.l1[j], absolute))
      stan::math::throw_domain_error(
          "integrate_1d_gauss_kronrod", "error estimate of integral", e, "",
          " exceeds max(relative_tolerance * L1, absolute_tolerance)");
    return r0.q[j];
  }
  if (r0.raise[j]) r0.raise[j].replay();
  if (two && r1.raise[j]) r1.raise[j].replay();
  const bool mixed = method == mir::QuadratureMethod::DoubleExponential;
  if (!two) {
    if (mixed)
      de_check_one<true>(r0.err[j], r0.l1[j], relative, absolute);
    else
      de_check_one<false>(r0.err[j], r0.l1[j], relative, absolute);
    return r0.q[j];
  }
  if (mixed)
    de_check_two<true>(r0.err[j], r1.err[j], r0.l1[j], r1.l1[j], relative,
                       absolute);
  else
    de_check_two<false>(r0.err[j], r1.err[j], r0.l1[j], r1.l1[j], relative,
                        absolute);
  return r0.q[j] + r1.q[j];
}

struct QuadratureState : KernelState {
  QuadratureWorkspace workspace;
};

struct MirIntegrand {
  const QuadratureSpec* spec;
  CallbackRunner* runner = nullptr;

  template <typename Theta>
  auto operator()(double x, double xc, std::ostream*,
                  const Theta& theta_expr) const {
    using DecayedTheta = std::decay_t<Theta>;
    using T = typename DecayedTheta::Scalar;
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
    if (spec->prog) {
      if (spec->prog->n_outputs() != 1)
        throw std::runtime_error("quadrature: integrand must return one real");
      T out;
      run_callback<T>(*runner, x, &xc, static_cast<const double*>(nullptr),
                      theta_ptr, spec->x_r.data(), &out);
      return out;
    }
    missing_callback_program("quadrature integrand");
  }
};
static_assert(std::is_trivially_destructible_v<MirIntegrand>);

template <typename T_a, typename T_b, typename T_theta>
auto integrate(const QuadratureSpec& spec, const T_a& a, const T_b& b,
               const Eigen::Matrix<T_theta, Eigen::Dynamic, 1>& theta,
               const double* controls, CallbackRunner* workspace) {
  const double relative = controls ? controls[0] : spec.relative_tolerance;
  const bool modern = spec.method != mir::QuadratureMethod::Integrate1D;
  const double absolute =
      controls && modern ? controls[1] : spec.absolute_tolerance;
  const int steps =
      controls && modern ? static_cast<int>(controls[2]) : spec.max_steps;
  const MirIntegrand f{&spec, workspace};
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
// Defined in quadrature.cpp.
bool direct_quadrature_shape_ok(const KernelCtx& ctx,
                                const QuadratureSpec& spec);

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

  const size_t n_th = static_cast<size_t>(spec.parameter_count);
  const double* x_r = spec.x_r.data();
  CallbackRunner& cb = ws.callback;
  if (!cb) cb.reset(spec.prog);

  auto eval_f_plain = [&](double x, double xc) -> double {
    double out = 0.0;
    run_callback<double>(cb, x, &xc, static_cast<const double*>(nullptr), theta,
                         x_r, &out);
    return out;
  };

  auto write_endpoint_partials = [&]() {
    const int64_t scratch_len = 2 + ctx.in[2].len;
    std::fill(ctx.scratch, ctx.scratch + scratch_len, 0.0);
    if constexpr (ActiveA) {
      if (!stan::math::is_inf(a)) ctx.scratch[0] = -eval_f_plain(a, 0.0);
    }
    if constexpr (ActiveB) {
      if (!stan::math::is_inf(b)) ctx.scratch[1] = eval_f_plain(b, 0.0);
    }
  };

  // Stan Math's order: the value, the endpoints' terms, then each theta
  // partial; with an active theta all come from one vector pass.
  auto finish = [&](bool two, size_t n) {
    ctx.out.data[0] =
        checked_component(ws, spec.method, two, 0, relative, absolute);
    if constexpr (ActiveA || ActiveB || ActiveTheta) write_endpoint_partials();
    for (size_t j = 1; j < n; ++j) {
      const double v =
          checked_component(ws, spec.method, two, j, relative, absolute);
      if (stan::math::is_nan(v))
        stan::math::throw_domain_error("gradient_of_f", "The gradient of f",
                                       j - 1, "is nan for parameter ", "");
      ctx.scratch[1 + j] = v;
    }
  };
  if constexpr (!ActiveTheta) {
    auto value = [&](double x, double xc, double* out) {
      *out = eval_f_plain(x, xc);
    };
    finish(integrate_vector(ws, value, spec.method, a, b, relative, steps, 1),
           1);
  } else {
    // f and d f / d theta at a node, by the callback's Jacobian when it is
    // exact (direct_adj), else by one forward and one reverse sweep. A NaN
    // partial where f is 0 counts as 0, as in Stan Math.
    const bool jacobian = spec.direct_adj_enabled && spec.direct_adj;
    const ir::CallbackLayout& L = spec.prog->callback;
    auto node = [&](double x, double xc, double* out) {
      double* d = out + 1;
      if (jacobian) {
        const double* inputs[4] = {&x, &xc, theta, nullptr};
        size_t n_inputs = 3;
        if (!spec.x_r.empty()) inputs[n_inputs++] = x_r;
        double* cols[4] = {nullptr, nullptr, d, nullptr};
        const int64_t stride[4] = {0, 0, static_cast<int64_t>(n_th), 0};
        cb.jacobian(ir::JacobianIo{inputs, out, cols, stride});
      } else {
        const size_t n_in = static_cast<size_t>(1 + L.n_y + L.n_theta + L.n_xr);
        cb.in.resize(n_in);
        cb.in[0] = x;
        cb.in[1] = xc;
        std::copy(theta, theta + n_th, cb.in.begin() + 2);
        std::copy(x_r, x_r + L.n_xr, cb.in.begin() + 2 + n_th);
        cb.forward(cb.in.data(), out);
        ws.seed.assign(1, 1.0);
        ws.sweep.resize(n_in);
        cb.backward(ws.seed.data(), ws.sweep.data());
        std::copy(ws.sweep.begin() + 2, ws.sweep.begin() + 2 + n_th, d);
      }
      if (*out == 0.0)
        for (size_t j = 0; j < n_th; ++j)
          if (stan::math::is_nan(d[j])) d[j] = 0.0;
    };
    const size_t n = 1 + n_th;
    bool two = false;
    try {
      two = integrate_vector(ws, node, spec.method, a, b, relative, steps, n);
    } catch (...) {
      // The integrand threw at a node. Stan Math calls it in a fixed order:
      // the value's whole integral, the endpoints, then each partial's
      // integral, and it reports the first error on that path. The vector
      // pass interleaves those calls, so it can meet a later error first.
      // Redo the integrals one component at a time in Stan Math's order;
      // the error that this raises is Stan Math's. Only an integrand that
      // throws pays for this.
      std::vector<double> wide(n);
      for (size_t j = 0; j < n; ++j) {
        auto one = [&](double x, double xc, double* out) {
          node(x, xc, wide.data());
          *out = wide[j];
        };
        const bool split =
            integrate_vector(ws, one, spec.method, a, b, relative, steps, 1);
        const double v =
            checked_component(ws, spec.method, split, 0, relative, absolute);
        if (j == 0) {
          ctx.out.data[0] = v;
          write_endpoint_partials();
          continue;
        }
        if (stan::math::is_nan(v))
          stan::math::throw_domain_error("gradient_of_f", "The gradient of f",
                                         j - 1, "is nan for parameter ", "");
        ctx.scratch[1 + j] = v;
      }
      return;
    }
    finish(two, n);
  }
}

template <bool ActiveA, bool ActiveB, bool ActiveTheta>
void quadrature_eval(KernelCtx& ctx, const QuadratureSpec& spec) {
  if constexpr (!ActiveA && !ActiveB && !ActiveTheta) {
    if (direct_quadrature_shape_ok(ctx, spec)) {
      quadrature_eval_direct<false, false, false>(ctx, spec);
      return;
    }
    CallbackRunner local_runner;
    CallbackRunner& runner =
        ctx.state ? static_cast<QuadratureState*>(ctx.state)->workspace.fallback
                  : local_runner;
    if (spec.prog) runner.bind(spec.prog);
    const double a = ctx.in[0].data[0];
    const double b = ctx.in[1].data[0];
    Eigen::Matrix<double, Eigen::Dynamic, 1> theta(spec.parameter_count);
    for (int i = 0; i < spec.parameter_count; ++i) theta(i) = ctx.in[2].data[i];
    ctx.out.data[0] = integrate(
        spec, a, b, theta, ctx.n_in == 4 ? ctx.in[3].data : nullptr, &runner);
    return;
  } else {
    if (direct_quadrature_shape_ok(ctx, spec)) {
      quadrature_eval_direct<ActiveA, ActiveB, ActiveTheta>(ctx, spec);
      return;
    }
    using A = std::conditional_t<ActiveA, stan::math::var, double>;
    using B = std::conditional_t<ActiveB, stan::math::var, double>;
    using T = std::conditional_t<ActiveTheta, stan::math::var, double>;
    CallbackRunner local_runner;
    CallbackRunner& runner =
        ctx.state ? static_cast<QuadratureState*>(ctx.state)->workspace.fallback
                  : local_runner;
    if (spec.prog) runner.bind(spec.prog);
    stan::math::nested_rev_autodiff nested;
    const A a = A(ctx.in[0].data[0]);
    const B b = B(ctx.in[1].data[0]);
    Eigen::Matrix<T, Eigen::Dynamic, 1> theta(spec.parameter_count);
    for (int i = 0; i < spec.parameter_count; ++i)
      theta(i) = T(ctx.in[2].data[i]);

    auto integral = integrate(
        spec, a, b, theta, ctx.n_in == 4 ? ctx.in[3].data : nullptr, &runner);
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

// quadrature_eval<a, b, true> for the a and b bits of mask (bits 0 and 1);
// quadrature_theta.cpp.
void quadrature_eval_theta(KernelCtx& ctx, const QuadratureSpec& spec,
                           uint8_t mask);

}  // namespace quad
}  // namespace stanli

#endif  // STANLI_KERNELS_QUADRATURE_IMPL_HPP
