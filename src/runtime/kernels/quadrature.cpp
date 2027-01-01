// One runtime kernel for the complete one-dimensional quadrature family.
// Algorithm selection and tolerances live in QuadratureSpec; callback
// execution is shared with ODE/algebra through RetainedCallback and its
// compiled StanLIR program (callback_runner.hpp). The value and every
// partial come from one pass of the vector rules (quadrature_vector.hpp),
// in double: no var tape.
#include "quadrature_vector.hpp"
#include "solver_common.hpp"

#include <stanli/optable.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/quadrature.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace quad {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct QuadratureWorkspace {
  // The integrand's runner and its sweep buffers.
  CallbackRunner callback;
  std::vector<double> seed, sweep;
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
      stanli::checks::throw_domain_error(
          function, "error estimate of integral", e, "",
          " exceeds max(relative_tolerance * L1, absolute_tolerance)");
    } else {
      stanli::checks::throw_domain_error(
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
      stanli::checks::throw_domain_error(
          function, "error estimate of integral below zero", e1, "",
          " exceeds max(relative_tolerance * L1, absolute_tolerance) for "
          "the lower piece of the split");
    } else {
      stanli::checks::throw_domain_error(
          function, "error estimate of integral below zero", e1, "",
          " exceeds the given relative tolerance times norm of "
          "integral below zero");
    }
  }
  if (e2 > tb) {
    if constexpr (MixedTol) {
      stanli::checks::throw_domain_error(
          function, "error estimate of integral above zero", e2, "",
          " exceeds max(relative_tolerance * L1, absolute_tolerance) for "
          "the upper piece of the split");
    } else {
      stanli::checks::throw_domain_error(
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
bool integrate_vector(QuadratureWorkspace& ws, vec::NodeXc g,
                      mir::QuadratureMethod method, double a, double b,
                      double relative, int steps, size_t n) {
  vec::Tables& T = ws.tables;
  vec::Scratch& S = ws.scratch;
  vec::Result& r0 = ws.piece[0];
  vec::Result& r1 = ws.piece[1];
  bool two = false;
  auto g_inf = [&](double x, double* o) { g(x, kNaN, o); };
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
      auto g_m_inf = [&](double x, double* o) { g_m(x, kNaN, o); };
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
double checked_component(const QuadratureWorkspace& ws,
                         mir::QuadratureMethod method, bool two, size_t j,
                         double relative, double absolute) {
  const vec::Result& r0 = ws.piece[0];
  const vec::Result& r1 = ws.piece[1];
  if (method == mir::QuadratureMethod::GaussKronrod) {
    // stan::math::integrate_gk's test.
    const double e = r0.err[j];
    if (e > std::max(relative * r0.l1[j], absolute))
      stanli::checks::throw_domain_error(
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
  std::vector<double> dyn_scratch;
  int64_t dyn_hdr_len = 0;
  int64_t dyn_theta_len = 0;
};

// The callback program has the layout that the call passes it.
bool direct_quadrature_shape_ok(const KernelCtx& ctx,
                                const QuadratureSpec& spec, int64_t theta_len) {
  const bool has_dyn = spec.prog && !spec.prog->callback.dyn_args.empty();
  const int64_t min_theta = has_dyn ? 0 : spec.parameter_count;
  if (!spec.prog || spec.parameter_count < 0 || theta_len < min_theta ||
      spec.prog->callback.n_y != 1 ||
      spec.prog->callback.n_theta !=
          (has_dyn ? spec.prog->callback.n_theta : spec.parameter_count) ||
      static_cast<size_t>(spec.prog->callback.n_xr) != spec.x_r.size() ||
      spec.prog->n_outputs() != 1)
    return false;
  return true;
}

template <bool ActiveA, bool ActiveB, bool ActiveTheta>
void quadrature_eval(KernelCtx& ctx, const QuadratureSpec& spec) {
  const double a = ctx.in[0].data[0];
  const double b = ctx.in[1].data[0];
  const double* raw_theta = ctx.in[2].data;
  const int64_t raw_theta_len = ctx.in[2].len;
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
      stanli::checks::check_less_or_equal(function, "lower limit", a, b);
      break;
    case mir::QuadratureMethod::DoubleExponential:
      function = "integrate_1d_double_exponential";
      stanli::checks::check_less_or_equal(function, "lower limit", a, b);
      stanli::checks::check_nonnegative(function, "max_refinements", steps);
      stanli::checks::check_nonnegative(function, "absolute_tolerance",
                                        absolute);
      break;
    case mir::QuadratureMethod::GaussKronrod:
      function = "integrate_1d_gauss_kronrod";
      stanli::checks::check_less_or_equal(function, "lower limit", a, b);
      stanli::checks::check_nonnegative(function, "max_depth", steps);
      stanli::checks::check_nonnegative(function, "absolute_tolerance",
                                        absolute);
      break;
  }

  if (a == b) {
    if (std::isinf(a)) {
      stanli::checks::throw_domain_error(
          function, "Integration endpoints are both", a, "", "");
    }
    ctx.out.data[0] = 0.0;
    if constexpr (ActiveA || ActiveB || ActiveTheta) {
      if (spec.prog && !spec.prog->callback.dyn_args.empty()) {
        auto* qstate = static_cast<QuadratureState*>(ctx.state);
        if (!qstate)
          throw std::logic_error(
              "quadrature: dynamic args require KernelState");
        CallbackRunner& cb = qstate->workspace.callback;
        if (!cb) cb.reset(spec.prog);
        int64_t theta_len = raw_theta_len;
        cb.bind_dyn_theta(raw_theta, raw_theta_len, &theta_len);
        qstate->dyn_hdr_len = raw_theta_len - theta_len;
        qstate->dyn_theta_len = theta_len;
        qstate->dyn_scratch.assign(static_cast<size_t>(2 + theta_len), 0.0);
      } else {
        std::fill(ctx.scratch, ctx.scratch + 2 + ctx.in[2].len, 0.0);
      }
    }
    return;
  }

  // Lowering refuses an integrand that it cannot compile, but a
  // generated-quantities call keeps going without its program, as Stan Math
  // would until the first call of the integrand.
  if (!spec.prog) missing_callback_program("quadrature integrand");
  QuadratureWorkspace local_workspace;
  auto* qstate = static_cast<QuadratureState*>(ctx.state);
  QuadratureWorkspace& ws = qstate ? qstate->workspace : local_workspace;
  CallbackRunner& cb = ws.callback;
  if (!cb) cb.reset(spec.prog);
  int64_t theta_len = raw_theta_len;
  const double* theta = cb.bind_dyn_theta(raw_theta, raw_theta_len, &theta_len);
  const bool has_dyn = !spec.prog->callback.dyn_args.empty();
  const int64_t hdr_len = raw_theta_len - theta_len;
  if (!direct_quadrature_shape_ok(ctx, spec, theta_len))
    throw std::logic_error("quadrature: integrand program and call disagree");
  double* scratch = ctx.scratch;
  if (has_dyn) {
    if (!qstate)
      throw std::logic_error("quadrature: dynamic args require KernelState");
    qstate->dyn_hdr_len = hdr_len;
    qstate->dyn_theta_len = theta_len;
    if constexpr (ActiveA || ActiveB || ActiveTheta) {
      qstate->dyn_scratch.assign(static_cast<size_t>(2 + theta_len), 0.0);
      scratch = qstate->dyn_scratch.data();
    } else {
      scratch = nullptr;
    }
  }

  const ir::CallbackLayout& layout = spec.prog->callback;
  const size_t n_th = has_dyn ? static_cast<size_t>(theta_len)
                              : static_cast<size_t>(spec.parameter_count);
  const double* x_r = spec.x_r.data();
  const ir::FastCallbackFn fast_cb = cb.fast();

  auto eval_f_plain = [&](double x, double xc) -> double {
    double out = 0.0;
    if (!CallbackRunner::call_values_flat(fast_cb, layout, x, &xc, nullptr,
                                          theta, x_r, &out)) {
      run_callback<double>(cb, x, &xc, static_cast<const double*>(nullptr),
                           theta, x_r, &out);
    }
    return out;
  };

  auto write_endpoint_partials = [&]() {
    const int64_t scratch_len = 2 + theta_len;
    std::fill(scratch, scratch + scratch_len, 0.0);
    if constexpr (ActiveA) {
      if (!std::isinf(a)) scratch[0] = -eval_f_plain(a, 0.0);
    }
    if constexpr (ActiveB) {
      if (!std::isinf(b)) scratch[1] = eval_f_plain(b, 0.0);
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
      if (std::isnan(v))
        stanli::checks::throw_domain_error("gradient_of_f", "The gradient of f",
                                           j - 1, "is nan for parameter ", "");
      scratch[1 + j] = v;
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
    const size_t n_in = static_cast<size_t>(1 + L.n_y + L.n_theta + L.n_xr);
    if (!jacobian) {
      cb.in.resize(n_in);
      ws.seed.assign(1, 1.0);
      ws.sweep.resize(n_in);
    }
    auto node = [&](double x, double xc, double* out) {
      double* d = out + 1;
      if (jacobian) {
        const double* inputs[4] = {&x, &xc, theta, nullptr};
        size_t n_inputs = 3;
        if (!spec.x_r.empty()) inputs[n_inputs++] = x_r;
        double* cols[4] = {nullptr, nullptr, d, nullptr};
        const int64_t stride[4] = {0, 0, static_cast<int64_t>(n_th), 0};
        const ir::JacobianIo io{inputs, out, cols, stride};
        if (fast_cb.has_jac())
          CallbackRunner::call_jac_flat(fast_cb, io, cb);
        else
          cb.jacobian(io);
      } else {
        cb.in[0] = x;
        cb.in[1] = xc;
        std::copy(theta, theta + L.n_theta, cb.in.begin() + 2);
        std::copy(x_r, x_r + L.n_xr, cb.in.begin() + 2 + L.n_theta);
        if (has_dyn) {
          cb.dyn_grad_buf.assign(static_cast<size_t>(cb.dyn_theta_len), 0.0);
          cb.dyn_theta_grad =
              cb.dyn_grad_buf.empty() ? nullptr : cb.dyn_grad_buf.data();
        } else {
          cb.dyn_theta_grad = nullptr;
        }
        cb.forward(cb.in.data(), out);
        cb.backward(ws.seed.data(), ws.sweep.data());
        std::copy(ws.sweep.begin() + 2, ws.sweep.begin() + 2 + L.n_theta, d);
        if (has_dyn) {
          std::copy(cb.dyn_grad_buf.begin(), cb.dyn_grad_buf.end(),
                    d + L.n_theta);
        }
      }
      if (*out == 0.0)
        for (size_t j = 0; j < n_th; ++j)
          if (std::isnan(d[j])) d[j] = 0.0;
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
        if (std::isnan(v))
          stanli::checks::throw_domain_error("gradient_of_f",
                                             "The gradient of f", j - 1,
                                             "is nan for parameter ", "");
        scratch[1 + j] = v;
      }
      return;
    }
    finish(two, n);
  }
}

}  // namespace
}  // namespace quad

using namespace quad;

namespace {

KernelState* make_quadrature_state(const KernelShape&) {
  return new QuadratureState();
}

void quadrature_fwd(KernelCtx& ctx) {
  if ((ctx.n_in != 3 && ctx.n_in != 4) || ctx.out.len != 1 ||
      ctx.in[0].len != 1 || ctx.in[1].len != 1)
    throw std::runtime_error("quadrature: malformed kernel arguments");
  const auto& spec = *static_cast<const QuadratureSpec*>(ctx.udata);
  if (ctx.n_in == 4 &&
      ctx.in[3].len !=
          (spec.method == mir::QuadratureMethod::Integrate1D ? 1 : 3))
    throw std::invalid_argument("quadrature control count mismatch");
  const uint8_t mask =
      values_only(ctx) ? 0
                       : static_cast<uint8_t>(solver_activity(ctx).byte() & 7u);
  dispatch_bool_mask<3>(mask, [&](auto a, auto b, auto theta) {
    quadrature_eval<a.value, b.value, theta.value>(ctx, spec);
  });
}

void quadrature_bwd(KernelCtx& ctx) {
  const auto& spec = *static_cast<const QuadratureSpec*>(ctx.udata);
  const uint8_t mask = static_cast<uint8_t>(solver_activity(ctx).byte() & 0x7u);
  if (spec.prog && !spec.prog->callback.dyn_args.empty()) {
    if (mask == 0) return;
    const auto* qstate = static_cast<const QuadratureState*>(ctx.state);
    if (!qstate) return;
    const double adj =
        ctx.out_adj_vec.data ? ctx.out_adj_vec.data[0] : ctx.out_adj;
    const double* row = qstate->dyn_scratch.data();
    if ((mask & 0x1u) && ctx.in_adj[0].data)
      ctx.in_adj[0].data[0] += adj * row[0];
    if ((mask & 0x2u) && ctx.in_adj[1].data)
      ctx.in_adj[1].data[0] += adj * row[1];
    if ((mask & 0x4u) && ctx.in_adj[2].data) {
      double* dst = ctx.in_adj[2].data + qstate->dyn_hdr_len;
      for (int64_t i = 0; i < qstate->dyn_theta_len; ++i)
        dst[i] += adj * row[2 + i];
    }
    return;
  }
  scatter_jacobian_bwd(ctx, 0, std::min(ctx.n_in, 3), mask);
}

int64_t quadrature_scratch(const KernelShape& shape) {
  return jacobian_scratch(shape, 0, std::min<int>(shape.n_in, 3),
                          solver_activity(shape).any());
}

}  // namespace

void register_quadrature_kernels() {
  register_kernel(OP_QUADRATURE,
                  Kernel{quadrature_fwd, quadrature_bwd, quadrature_scratch,
                         make_quadrature_state});
}

}  // namespace stanli
