// The lower, upper, lower-upper and offset-multiplier transforms, element by
// element and with their reverse pass, in one place. The constraint kernels
// (runtime/kernels/constrain.cpp) and unconstrain/constrain helpers
// (runtime/src/unconstrain.cpp) share these functions, so a transform gives
// the same bits on every path.
//
// Most of the arithmetic is that of the REV *_constrain overloads. Two
// things differ from Stan Math, because they are closer to the true value:
// a log Jacobian over more than kPairwiseBlock elements, and the adjoint of
// a bound that that many elements share, are added pairwise instead of in
// one running sum; and the lower-upper bound transform has its own
// arithmetic (see lu_side), the same for a scalar and for a container.
#ifndef STANLI_BOUND_TRANSFORM_HPP
#define STANLI_BOUND_TRANSFORM_HPP

#include <stanli/callable_transform.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/constraint_double.hpp>
#include <stanli/pairwise_sum.hpp>

#include <Eigen/Dense>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace stanli {
namespace bound {

// A bound argument is either one value shared by the whole container or one
// value per element -- the only two shapes stan-math's own overloads take,
// and the only two the callable `*_constrain(x, bounds)` functions can be
// given. Reading it through a 0/1 stride keeps one code path for both. A
// bound of zero elements belongs to a container of zero elements, so it
// varies too: there is no element 0 to share.
struct Bound {
  const double* p;
  int64_t stride;
  Bound(const double* data, int64_t len) : p(data), stride(len != 1 ? 1 : 0) {}
  double operator[](int64_t i) const { return p[i * stride]; }
  bool varies() const { return stride != 0; }
};

// One call of a transform: x and up to two arguments (lb; ub; lb and ub; or
// offset and multiplier), the constrained values, the summed log Jacobian
// and n doubles of scratch that backward reads again.
struct Args {
  int64_t n = 0;
  const double* x = nullptr;
  const double* a = nullptr;
  int64_t a_len = 0;
  const double* b = nullptr;
  int64_t b_len = 0;
  double* out = nullptr;
  double* jac = nullptr;
  double* scratch = nullptr;
  // Lower-upper only. When set, the bounds are constant, finite and already
  // checked (constant_lub_log_diff), and log_diff holds lu_log_diff of them:
  // one value, or one per element. The transform then neither checks the
  // bounds nor takes the log again.
  const double* log_diff = nullptr;
  int64_t log_diff_len = 0;
};

// The reverse pass of one call: the adjoints of the values and of the
// Jacobian, and where the adjoints of x and of each argument go. A null
// target receives nothing.
struct Adjoints {
  const double* dout = nullptr;
  double jac_adj = 0.0;
  double* x = nullptr;
  double* a = nullptr;
  double* b = nullptr;
};

inline std::string element_name(const char* name, bool varies, int64_t i,
                                int64_t rows) {
  if (!varies) return std::string(name);
  if (rows > 0)
    return std::string(name) + "[" + std::to_string(i % rows + 1) + ", " +
           std::to_string(i / rows + 1) + "]";
  return std::string(name) + "[" + std::to_string(i + 1) + "]";
}

// An infinite bound is not a bound: every *_constrain overload short-circuits
// it to the identity, so the element passes through untouched and contributes
// no jacobian term. stan-math spells that as a `select` over an `is_inf` mask;
// here it takes a branch of its own instead, because an infinite bound is
// rare and the finite path should not pay for the mask.
inline constexpr double kNegInf = -std::numeric_limits<double>::infinity();
inline constexpr double kPosInf = std::numeric_limits<double>::infinity();

inline bool has_inf(const Bound& b, int64_t n, double inf) {
  if (!b.varies()) return b[0] == inf;
  for (int64_t i = 0; i < n; ++i)
    if (b.p[i] == inf) return true;
  return false;
}

// pairwise_sum(0, n, term), with one element added inline: a scalar
// parameter should not pay for the call. 0.0 + term(0) is what the sum
// forms, so a -0.0 term still gives +0.0.
template <typename Term>
[[gnu::always_inline]] inline double sum_terms(int64_t n, const Term& term) {
  if (n == 1) return 0.0 + term(0);
  return pairwise_sum_cb(0, n, term);
}
inline double sum_terms(const double* x, int64_t n) {
  if (n == 1) return 0.0 + x[0];
  return pairwise_sum(x, n);
}

// A bound's reverse lane. A per-element bound takes its own term; a shared
// one collects the sum of all N.
inline void add_bound_adj(double* adj, const Bound& b, const double* terms,
                          int64_t n) {
  if (adj == nullptr) return;
  if (b.varies())
    for (int64_t i = 0; i < n; ++i) adj[i] += terms[i];
  else
    adj[0] += sum_terms(terms, n);
}

// A bound adjoint lands per element when the bound varies. A shared bound
// first reduces all terms from zero and then adds that reduction once.
struct BoundAdj {
  double* p;
  bool varies;
  double lane = 0.0;
  bool touched = false;
  BoundAdj(double* adj, const Bound& b) : p(adj), varies(b.varies()) {}
  void add(int64_t i, double v) {
    if (!p) return;
    touched = true;
    if (varies)
      p[i] += v;
    else
      lane += v;
  }
  void commit() {
    if (p && !varies && touched) p[0] += lane;
  }
};

// Jacobian for a per-element bound with identity elements masked to a literal
// zero, rev's `select(x, 0).sum()`.
inline double masked_sum(const double* x, const double* bound, int64_t n,
                         double inf) {
  return pairwise_sum_cb(
      0, n, [&](int64_t i) { return bound[i] == inf ? 0.0 : x[i]; });
}

// rev lb_constrain / ub_constrain(matrix, scalar, lp):
//   exp_x = x.val().array().exp() (strided -> scalar std::exp);
//   lower: ret = exp_x + lb;  bwd: x.adj +=  ret.adj * exp_x + lp.adj
//   upper: ret = ub - exp_x;  bwd: x.adj += -ret.adj * exp_x + lp.adj
//   lp += x.val().sum() (here pairwise).
// The matrix-bound overload differs only in reading the bound per element, and
// in giving the bound its own adjoint lane instead of the sum of all of them.
//
// These and the lower_ and upper_ wrappers below are forced inline so the
// hot scalar-parameter constraint kernels do not pay for an out-of-line call
// (which previously cost up to 9% on x86-64).
template <bool IsLower>
[[gnu::always_inline]] inline void one_sided_forward(const Args& c) {
  constexpr double kInf = IsLower ? kNegInf : kPosInf;
  const int64_t n = c.n;
  if (n == 0) {  // what the loops and the sums below give for no elements
    *c.jac = 0.0;
    return;
  }
  const double* x = c.x;
  double* exp_x = c.scratch;
  const Bound b(c.a, c.a_len);
  const auto constrained = [](double ex, double bound) {
    if constexpr (IsLower)
      return ex + bound;
    else
      return bound - ex;
  };
  if (has_inf(b, n, kInf)) {
    if (!b.varies()) {
      // One shared +/-inf: the container is the identity end to end.
      for (int64_t i = 0; i < n; ++i) c.out[i] = x[i];
      *c.jac = 0.0;
      return;
    }
    for (int64_t i = 0; i < n; ++i) {
      exp_x[i] = std::exp(x[i]);
      c.out[i] = b[i] == kInf ? x[i] : constrained(exp_x[i], b[i]);
    }
    *c.jac = masked_sum(x, b.p, n, kInf);
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    exp_x[i] = std::exp(x[i]);
    c.out[i] = constrained(exp_x[i], b[i]);
  }
  *c.jac = sum_terms(x, n);
}

template <bool IsLower>
[[gnu::always_inline]] inline void one_sided_backward(const Args& c,
                                                      const Adjoints& d) {
  constexpr double kInf = IsLower ? kNegInf : kPosInf;
  const int64_t n = c.n;
  const double* exp_x = c.scratch;
  const double* dout = d.dout;
  const Bound b(c.a, c.a_len);
  const auto dx_term = [](double dy, double ex, double jac_adj) {
    if constexpr (IsLower)
      return dy * ex + jac_adj;
    else
      return -dy * ex + jac_adj;
  };
  if (has_inf(b, n, kInf)) {
    // Identity elements pass ret.adj straight through and take no jacobian
    // share; their bound, having stayed out of the value, collects nothing.
    if (d.x) {
      if (!b.varies())
        for (int64_t i = 0; i < n; ++i) d.x[i] += dout[i];
      else
        for (int64_t i = 0; i < n; ++i)
          d.x[i] +=
              b[i] == kInf ? dout[i] : dx_term(dout[i], exp_x[i], d.jac_adj);
    }
    if (b.varies()) {
      BoundAdj ba(d.a, b);
      for (int64_t i = 0; i < n; ++i)
        if (b[i] != kInf) ba.add(i, dout[i]);
    }
    return;
  }
  if (d.x)
    for (int64_t i = 0; i < n; ++i)
      d.x[i] += dx_term(dout[i], exp_x[i], d.jac_adj);
  // Parameter-dependent bound: rev lb_/ub_constrain adds ret.adj() straight
  // through, summed only where one bound serves the whole container.
  add_bound_adj(d.a, b, dout, n);
}

[[gnu::always_inline]] inline void lower_forward(const Args& c) {
  one_sided_forward<true>(c);
}
[[gnu::always_inline]] inline void lower_backward(const Args& c,
                                                  const Adjoints& d) {
  one_sided_backward<true>(c, d);
}
[[gnu::always_inline]] inline void upper_forward(const Args& c) {
  one_sided_forward<false>(c);
}
[[gnu::always_inline]] inline void upper_backward(const Args& c,
                                                  const Adjoints& d) {
  one_sided_backward<false>(c, d);
}

// The lower-upper bound transform keeps q = t / (1 + t) with t = exp(-|x|)
// for each element. q is the smaller of inv_logit(x) and 1 - inv_logit(x),
// and it stays accurate to the last bits in both tails, where 1 - il formed
// from a rounded il loses everything (at x = 40, il rounds to 1 and its
// derivative il * (1 - il) to 0). Stan Math's rev overloads form il as
// e/(1+e) or with the sign-branching scalar inv_logit, and 1 - il from it.
struct LuSide {
  double il, one_minus_il, one_minus_2il;
};
inline LuSide lu_side(double x, double q) {
  return x < 0 ? LuSide{q, 1.0 - q, 1.0 - 2.0 * q}
               : LuSide{1.0 - q, q, 2.0 * q - 1.0};
}

// lb + (ub - lb) * inv_logit(x), formed from the bound that it is closer to,
// so that the smaller term carries the rounding. At x = 0 the two forms are
// equally far from the true value, and the lower one is Stan Math's
// arithmetic. With bounds -c and c the value is c * tanh(x / 2), which does
// not cancel near x = 0, where the general form loses up to 1e12 ULP of the
// result.
inline double lu_log_diff(double lb, double ub) {
  const double diff = ub - lb;
  if (std::isfinite(diff)) return std::log(diff);
  const double half = 0.5 * ub - 0.5 * lb;
  return std::log(half) + 0.693147180559945309417232121458176568;
}

inline double lu_value(double x, double q, double lb, double ub) {
  if (lb == -ub) return ub * std::tanh(0.5 * x);
  const double diff = ub - lb;
  if (std::isfinite(diff)) return x <= 0 ? lb + diff * q : ub - diff * q;
  const double half = 0.5 * ub - 0.5 * lb;
  return x <= 0 ? lb + 2.0 * (half * q) : ub - 2.0 * (half * q);
}

// One element's log Jacobian, log(ub - lb) + log(il) + log(1 - il), as Stan
// Math writes it: -|x| - 2 * log1p_exp(-|x|), with t = exp(-|x|).
inline double lu_jacobian(double log_diff, double x, double t) {
  return log_diff + (-std::abs(x) - 2.0 * std::log1p(t));
}

// lub_constrain requires lb < ub. With shared bounds an infinite one makes the
// transform one-sided, and stan-math checks nothing; per-element bounds are
// checked elementwise unless the shared one is infinite.
inline void check_lower_upper(const Bound& lb, const Bound& ub, int64_t n) {
  if (!lb.varies() && lb[0] == kNegInf) return;
  if (!ub.varies() && ub[0] == kPosInf) return;
  const bool varies = lb.varies() || ub.varies();
  for (int64_t i = 0; i < (varies ? n : 1); ++i)
    if (!(lb[i] < ub[i]))
      stanli::checks::check_less("lub_constrain",
                                 element_name("lb", varies, i, 0).c_str(),
                                 lb[i], ub[i]);
}

// lub_constrain resolves each element by which of its bounds are infinite:
// both -> identity, lower only -> the upper-bound transform, upper only ->
// the lower-bound transform, neither -> the logit map. The jacobian follows,
// contributing nothing, x, x, and log(diff) + logistic respectively.
inline void lower_upper_forward_inf(const Args& c, const Bound& lb,
                                    const Bound& ub) {
  const int64_t n = c.n;
  const double* x = c.x;
  double* q = c.scratch;
  for (int64_t i = 0; i < n; ++i) q[i] = std::exp(-std::abs(x[i]));
  *c.jac = pairwise_sum_cb(0, n, [&](int64_t i) {
    const bool li = lb[i] == kNegInf, ui = ub[i] == kPosInf;
    if (li && ui) return 0.0;
    if (li || ui) return x[i];
    return lu_jacobian(lu_log_diff(lb[i], ub[i]), x[i], q[i]);
  });
  for (int64_t i = 0; i < n; ++i) {
    q[i] = q[i] / (1.0 + q[i]);
    const bool li = lb[i] == kNegInf, ui = ub[i] == kPosInf;
    c.out[i] = li && ui ? x[i]
               : li     ? ub[i] - std::exp(x[i])
               : ui     ? std::exp(x[i]) + lb[i]
                        : lu_value(x[i], q[i], lb[i], ub[i]);
  }
}

inline void lower_upper_backward_inf(const Args& c, const Adjoints& d,
                                     const Bound& lb, const Bound& ub) {
  const int64_t n = c.n;
  const double* x = c.x;
  const double* q = c.scratch;
  const double* dout = d.dout;
  const double lp_adj = d.jac_adj;
  BoundAdj lba(d.a, lb), uba(d.b, ub);
  for (int64_t i = 0; i < n; ++i) {
    const bool li = lb[i] == kNegInf, ui = ub[i] == kPosInf;
    const double diff = ub[i] - lb[i];
    const bool finite_diff = std::isfinite(diff);
    const double half = finite_diff ? 0.0 : 0.5 * ub[i] - 0.5 * lb[i];
    const LuSide s = lu_side(x[i], q[i]);
    if (d.x)
      d.x[i] += li && ui      ? dout[i]
                : li          ? -dout[i] * std::exp(x[i]) + lp_adj
                : ui          ? dout[i] * std::exp(x[i]) + lp_adj
                : finite_diff ? dout[i] * diff * s.il * s.one_minus_il +
                                    lp_adj * s.one_minus_2il
                              : half * (2.0 * dout[i] * s.il * s.one_minus_il) +
                                    lp_adj * s.one_minus_2il;
    const double inv_diff = finite_diff ? 1.0 / diff : 0.5 / half;
    if (!li)
      lba.add(i, ui ? dout[i] : dout[i] * s.one_minus_il - inv_diff * lp_adj);
    if (!ui) uba.add(i, li ? dout[i] : dout[i] * s.il + inv_diff * lp_adj);
  }
  lba.commit();
  uba.commit();
}

// rev lub_constrain(matrix, scalar, scalar, lp):
//   lp += (log(diff) + (neg_abs_x - 2*log1p_exp(neg_abs_x))).sum();
//   ret = diff*inv_logit(x) + lb;
//   bwd: x.adj += ret.adj*diff*il*(1-il) + lp.adj*(1-2*il)
// Here the value is lu_value, il and 1 - il come from q, and the jacobian
// terms are added pairwise.
inline void lower_upper_forward(const Args& c) {
  const int64_t n = c.n;
  const double* x = c.x;
  double* q = c.scratch;
  const Bound lb(c.a, c.a_len), ub(c.b, c.b_len);
  const bool checked = c.log_diff != nullptr;
  if (!checked) check_lower_upper(lb, ub, n);
  if (n == 0) {
    *c.jac = 0.0;
    return;
  }
  if (!checked && (has_inf(lb, n, kNegInf) || has_inf(ub, n, kPosInf))) {
    lower_upper_forward_inf(c, lb, ub);
    return;
  }
  // Shared bounds make log(diff) loop-invariant, and std::log is opaque
  // enough that only hoisting it by hand keeps a parameter block at one
  // call rather than one per element. Constant bounds bring it precomputed.
  const bool varies = lb.varies() || ub.varies();
  double log_diff0 = 0.0;
  const Bound pre(checked ? c.log_diff : &log_diff0,
                  checked ? c.log_diff_len : 1);
  if (!checked && !varies) log_diff0 = lu_log_diff(lb[0], ub[0]);
  const bool per_element = !checked && varies;
  for (int64_t i = 0; i < n; ++i) q[i] = std::exp(-std::abs(x[i]));
  *c.jac =
      n == 1
          ? 0.0 + lu_jacobian(per_element ? lu_log_diff(lb[0], ub[0]) : pre[0],
                              x[0], q[0])
          : pairwise_sum(0, n, [&](int64_t i) {
              return lu_jacobian(
                  per_element ? lu_log_diff(lb[i], ub[i]) : pre[i], x[i], q[i]);
            });
  for (int64_t i = 0; i < n; ++i) {
    q[i] = q[i] / (1.0 + q[i]);
    c.out[i] = lu_value(x[i], q[i], lb[i], ub[i]);
  }
}
inline void lower_upper_backward(const Args& c, const Adjoints& d) {
  const int64_t n = c.n;
  const double* x = c.x;
  const double* q = c.scratch;
  const double* dout = d.dout;
  const Bound lb(c.a, c.a_len), ub(c.b, c.b_len);
  if (c.log_diff == nullptr &&
      (has_inf(lb, n, kNegInf) || has_inf(ub, n, kPosInf))) {
    lower_upper_backward_inf(c, d, lb, ub);
    return;
  }
  const bool varies = lb.varies() || ub.varies();
  const double diff0 = varies ? 0.0 : ub[0] - lb[0];
  const bool finite_diff0 = !varies && std::isfinite(diff0);
  const double half0 = varies || finite_diff0 ? 0.0 : 0.5 * ub[0] - 0.5 * lb[0];
  if (d.x) {
    for (int64_t i = 0; i < n; ++i) {
      const LuSide s = lu_side(x[i], q[i]);
      const double diff = varies ? ub[i] - lb[i] : diff0;
      if (std::isfinite(diff)) {
        d.x[i] += dout[i] * diff * s.il * s.one_minus_il +
                  d.jac_adj * s.one_minus_2il;
      } else {
        const double half = varies ? 0.5 * ub[i] - 0.5 * lb[i] : half0;
        d.x[i] += half * (2.0 * dout[i] * s.il * s.one_minus_il) +
                  d.jac_adj * s.one_minus_2il;
      }
    }
  }
  if (!varies) {
    // rev lub_constrain bound adjoints, both bounds scalar:
    //   lb.adj += (ret.adj*(1-il)).sum() - (1/diff)*lp.adj*N
    //   ub.adj += (ret.adj*il).sum() + (1/diff)*lp.adj*N
    // One diff for the whole container lets the N identical jacobian halves
    // fold into a single multiply.
    const double nd = static_cast<double>(n);
    const double one_over_diff = finite_diff0 ? 1.0 / diff0 : 0.5 / half0;
    if (d.a)
      d.a[0] += sum_terms(n,
                          [&](int64_t i) {
                            return dout[i] * lu_side(x[i], q[i]).one_minus_il;
                          }) +
                -one_over_diff * d.jac_adj * nd;
    if (d.b)
      d.b[0] +=
          sum_terms(
              n, [&](int64_t i) { return dout[i] * lu_side(x[i], q[i]).il; }) +
          one_over_diff * d.jac_adj * nd;
    return;
  }
  // A diff that varies denies that fold: the overloads that take at least
  // one matrix bound build the term per element,
  //   lb term = ret.adj*(1-il) + -(1/diff)*lp.adj
  //   ub term = ret.adj*il     +  (1/diff)*lp.adj
  // and a bound that is still shared adds all N of them.
  for (int k = 1; k <= 2; ++k) {
    double* adj = k == 1 ? d.a : d.b;
    if (adj == nullptr) continue;
    const bool is_lb = k == 1;
    const auto term = [&](int64_t i) {
      const double diff = ub[i] - lb[i];
      const double inv_diff =
          std::isfinite(diff) ? 1.0 / diff : 0.5 / (0.5 * ub[i] - 0.5 * lb[i]);
      const double half = inv_diff * d.jac_adj;
      const LuSide s = lu_side(x[i], q[i]);
      return dout[i] * (is_lb ? s.one_minus_il : s.il) + (is_lb ? -half : half);
    };
    if ((is_lb ? lb : ub).varies())
      for (int64_t i = 0; i < n; ++i) adj[i] += term(i);
    else
      adj[0] += sum_terms(n, term);
  }
}

// offset_multiplier_constrain(x, mu, sigma, lp):
//   ret = fma(sigma, x, mu)  -- std::fma, a real fused multiply-add, not
//   contraction, so -ffp-contract=off does not change it;
//   lp += multiply_log(size(x), sigma) when sigma is a SCALAR, else
//   sum(log(sigma)).
// Each of mu and sigma is length 1 (broadcast) or length n, which may be 0.
// The arguments are checked by the caller.
inline void offset_multiplier_forward(const Args& c) {
  const int64_t n = c.n;
  const double* x = c.x;
  const double* mu = c.a;
  const double* sg = c.b;
  const bool mu_v = c.a_len != 1, sg_v = c.b_len != 1;
  // Hoist multiplier-only (mu == +-0) and offset-only (sigma == 1) loops so
  // baseline x86-64 avoids libm fma@plt while matching std::fma bit-for-bit.
  if (!mu_v && mu[0] == 0.0) {
    const bool pos_zero = !std::signbit(mu[0]);
    if (!sg_v) {
      const double s = sg[0];
      for (int64_t i = 0; i < n; ++i) {
        const double xi = x[i];
        c.out[i] = pos_zero && xi == 0.0 ? 0.0 : s * xi;
      }
    } else {
      for (int64_t i = 0; i < n; ++i) {
        const double xi = x[i];
        c.out[i] = pos_zero && xi == 0.0 ? 0.0 : sg[i] * xi;
      }
    }
  } else if (!sg_v && sg[0] == 1.0) {
    if (!mu_v) {
      const double m = mu[0];
      for (int64_t i = 0; i < n; ++i) c.out[i] = x[i] + m;
    } else {
      for (int64_t i = 0; i < n; ++i) c.out[i] = x[i] + mu[i];
    }
  } else {
    for (int64_t i = 0; i < n; ++i)
      c.out[i] = std::fma(sg[sg_v ? i : 0], x[i], mu[mu_v ? i : 0]);
  }
  if (sg_v) {
    *c.jac = pairwise_sum_cb(0, n, [&](int64_t i) { return std::log(sg[i]); });
  } else {
    // multiply_log(N, sigma) = N * log(sigma), one call rather than N
    // additions -- which is what stan-math does, and the difference is
    // visible in the last bits.
    *c.jac = (double)n * std::log(sg[0]);
  }
}
inline void offset_multiplier_backward(const Args& c, const Adjoints& d) {
  const int64_t n = c.n;
  const double* x = c.x;
  const double* sg = c.b;
  const double* dout = d.dout;
  const bool mu_v = c.a_len != 1, sg_v = c.b_len != 1;
  if (d.x)
    for (int64_t i = 0; i < n; ++i) d.x[i] += dout[i] * sg[sg_v ? i : 0];
  if (d.a) {
    if (mu_v)
      for (int64_t i = 0; i < n; ++i) d.a[i] += dout[i];
    else
      d.a[0] += sum_terms(dout, n);
  }
  if (d.b) {
    if (sg_v) {
      // TWO accumulations, not one sum of two terms. stan-math builds the
      // lp term (sum(log(sigma))) before the value (fma), so the reverse
      // sweep contracts fma's contribution into sigma.adj first and the
      // jacobian's second -- and a += b += c does not round like a += (b + c).
      for (int64_t i = 0; i < n; ++i) {
        d.b[i] += dout[i] * x[i];
        d.b[i] += d.jac_adj / sg[i];
      }
    } else {
      d.b[0] += (n == 1 ? 0.0 + dout[0] * x[0] : pairwise_dot(dout, x, n)) +
                d.jac_adj * (double)n / sg[0];
    }
  }
}

template <typename T>
inline void check_offset_multiplier(const T* mu, int64_t mu_len, const T* sigma,
                                    int64_t sigma_len, int64_t rows,
                                    bool name_elements = true) {
  static constexpr const char* function = "offset_multiplier_constrain";
  for (int64_t i = 0; i < mu_len; ++i) {
    const double v = checks::detail::scalar_val(mu[i]);
    if (!std::isfinite(v))
      stanli::checks::check_finite(
          function,
          name_elements ? element_name("offset", mu_len > 1, i, rows).c_str()
                        : "offset",
          v);
  }
  for (int64_t i = 0; i < sigma_len; ++i) {
    const double v = checks::detail::scalar_val(sigma[i]);
    if (!(std::isfinite(v) && v > 0.0))
      stanli::checks::check_positive_finite(
          function,
          name_elements
              ? element_name("multiplier", sigma_len > 1, i, rows).c_str()
              : "multiplier",
          v);
  }
}

}  // namespace bound

// Unified span-based structured transform dispatch (all 12 transforms, both
// constrain and unconstrain, including sum_to_zero_matrix) keyed by
// CallableTransformKind. Shared by the constraint kernels
// (runtime/kernels/constrain.cpp) and unconstrain/constrain helpers
// (runtime/src/unconstrain.cpp).
namespace structured {

struct Shape {
  int64_t batch = 1;
  int64_t in_rows = 0;
  int64_t in_cols = 0;
  int64_t out_rows = 0;
  int64_t out_cols = 0;
  int64_t inner_in = 0;
  // Whether the constrained leaf is a matrix (the output of a constrain, the
  // input of an unconstrain). Only sum_to_zero takes both a vector and a
  // matrix; a dimension of 0 cannot tell them apart.
  bool is_matrix = false;
};

template <CallableTransformKind K, bool IsMatrix = false>
constexpr bool kMatrixRaw = free_leaf_matrix(K, IsMatrix);

template <CallableTransformKind K, bool IsMatrix = false>
constexpr bool kMatrixCon =
    kMatrixRaw<K, IsMatrix> || constrained_matrix_only(K);

// Leaf element widths (constrained input, unconstrained output) for one
// unconstrain leaf, derived from kind and Shape dimensions.
inline void free_leaf_widths(CallableTransformKind kind, const Shape& s,
                             int64_t* in_leaf, int64_t* out_leaf) {
  const bool mat_out = free_leaf_matrix(kind, s.is_matrix);
  const bool mat_in = mat_out || constrained_matrix_only(kind);
  *in_leaf = mat_in ? s.in_rows * s.in_cols : s.in_rows;
  *out_leaf = mat_out ? s.out_rows * s.out_cols : s.out_rows;
}

template <CallableTransformKind K, bool IsMatrix = false, typename Y,
          typename Lp>
inline auto apply_constrain_leaf(const Y& y, Lp& lp, int64_t out_rows,
                                 int64_t out_cols,
                                 bool check_unit_vector_norm = true) {
  // For double inputs, use pure-double constraint_double helpers so runtime
  // translation units do not pull <stan/math/prim/constraint/*.hpp>. For
  // autodiff Y, unqualified calls rely on argument-dependent lookup at the
  // point of instantiation (callers include <stan/math.hpp>).
  constexpr bool kIsDouble = std::is_same_v<typename Y::Scalar, double>;
  if constexpr (K == CallableTransformKind::Simplex) {
    if constexpr (kIsDouble)
      return constraint_double::simplex_constrain(y, lp);
    else
      return simplex_constrain(y, lp);
  } else if constexpr (K == CallableTransformKind::Ordered) {
    if constexpr (kIsDouble)
      return constraint_double::ordered_constrain(y, lp);
    else
      return ordered_constrain(y, lp);
  } else if constexpr (K == CallableTransformKind::PositiveOrdered) {
    if constexpr (kIsDouble)
      return constraint_double::positive_ordered_constrain(y, lp);
    else
      return positive_ordered_constrain(y, lp);
  } else if constexpr (K == CallableTransformKind::CholeskyFactorCorr) {
    if constexpr (kIsDouble)
      return constraint_double::cholesky_corr_constrain(
          y, static_cast<int>(out_rows), lp);
    else
      return cholesky_corr_constrain(y, static_cast<int>(out_rows), lp);
  } else if constexpr (K == CallableTransformKind::UnitVector) {
    if constexpr (!kIsDouble) {
      return unit_vector_constrain(y, lp);
    } else {
      if (check_unit_vector_norm)
        return constraint_double::unit_vector_constrain(y, lp);
      stanli::checks::check_nonzero_size("unit_vector", "y", y);
      const double SN = y.squaredNorm();
      lp -= 0.5 * SN;
      return Eigen::VectorXd(y.array() / std::sqrt(SN));
    }
  } else if constexpr (K == CallableTransformKind::SumToZero && IsMatrix) {
    // Volume preserving: intentionally leave lp untouched.
    // The pinned autodiff sum_to_zero_constrain of a matrix returns a 1x1
    // zero matrix for empty (0xC or Rx0) input; return the full zero matrix
    // directly so callers copying out_rows * out_cols never read OOB.
    using Mat =
        Eigen::Matrix<typename Y::Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    if (y.rows() == 0 || y.cols() == 0)
      return Mat(Mat::Zero(out_rows, out_cols));
    if constexpr (kIsDouble)
      return constraint_double::sum_to_zero_constrain_mat(Mat(y));
    else
      return Mat(sum_to_zero_constrain(y));
  } else if constexpr (K == CallableTransformKind::SumToZero) {
    // Volume preserving: intentionally leave lp untouched.
    if constexpr (kIsDouble)
      return constraint_double::sum_to_zero_constrain_vec(y);
    else
      return sum_to_zero_constrain(y);
  } else if constexpr (K == CallableTransformKind::StochasticColumn) {
    if constexpr (kIsDouble)
      return constraint_double::stochastic_column_constrain(y, lp);
    else
      return stochastic_column_constrain(y, lp);
  } else if constexpr (K == CallableTransformKind::StochasticRow) {
    if constexpr (kIsDouble)
      return constraint_double::stochastic_row_constrain(y, lp);
    else
      return stochastic_row_constrain(y, lp);
  } else if constexpr (K == CallableTransformKind::CorrMatrix) {
    if constexpr (kIsDouble)
      return constraint_double::corr_matrix_constrain(
          y, static_cast<Eigen::Index>(out_rows), lp);
    else
      return corr_matrix_constrain(y, static_cast<Eigen::Index>(out_rows), lp);
  } else if constexpr (K == CallableTransformKind::CovMatrix) {
    if constexpr (kIsDouble)
      return constraint_double::cov_matrix_constrain(
          y, static_cast<Eigen::Index>(out_rows), lp);
    else
      return cov_matrix_constrain(y, static_cast<Eigen::Index>(out_rows), lp);
  } else {
    if constexpr (kIsDouble)
      return constraint_double::cholesky_factor_constrain(
          y, static_cast<int>(out_rows), static_cast<int>(out_cols), lp);
    else
      return cholesky_factor_constrain(y, static_cast<int>(out_rows),
                                       static_cast<int>(out_cols), lp);
  }
}

// The same transforms through stan-math's overloads that take no log-density
// accumulator. Those overloads skip the Jacobian terms, and a few of them
// return NaN where the Jacobian overload would throw, so a caller that only
// wants values (a starting point, a generated quantity) must use these.
template <CallableTransformKind K, bool IsMatrix = false, typename Y>
inline auto apply_constrain_value_leaf(const Y& y, int64_t out_rows,
                                       int64_t out_cols) {
  // Same dispatch as apply_constrain_leaf.
  constexpr bool kIsDouble = std::is_same_v<typename Y::Scalar, double>;
  if constexpr (K == CallableTransformKind::Simplex) {
    if constexpr (kIsDouble)
      return constraint_double::simplex_constrain(y);
    else
      return simplex_constrain(y);
  } else if constexpr (K == CallableTransformKind::Ordered) {
    if constexpr (kIsDouble)
      return constraint_double::ordered_constrain(y);
    else
      return ordered_constrain(y);
  } else if constexpr (K == CallableTransformKind::PositiveOrdered) {
    if constexpr (kIsDouble)
      return constraint_double::positive_ordered_constrain(y);
    else
      return positive_ordered_constrain(y);
  } else if constexpr (K == CallableTransformKind::CholeskyFactorCorr) {
    if constexpr (kIsDouble)
      return constraint_double::cholesky_corr_constrain(
          y, static_cast<int>(out_rows));
    else
      return cholesky_corr_constrain(y, static_cast<int>(out_rows));
  } else if constexpr (K == CallableTransformKind::UnitVector) {
    if constexpr (kIsDouble)
      return constraint_double::unit_vector_constrain(y);
    else
      return unit_vector_constrain(y);
  } else if constexpr (K == CallableTransformKind::SumToZero && IsMatrix) {
    // See apply_constrain_leaf: an empty input gives the full zero matrix.
    using Mat =
        Eigen::Matrix<typename Y::Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    if (y.rows() == 0 || y.cols() == 0)
      return Mat(Mat::Zero(out_rows, out_cols));
    if constexpr (kIsDouble)
      return constraint_double::sum_to_zero_constrain_mat(Mat(y));
    else
      return Mat(sum_to_zero_constrain(y));
  } else if constexpr (K == CallableTransformKind::SumToZero) {
    if constexpr (kIsDouble)
      return constraint_double::sum_to_zero_constrain_vec(y);
    else
      return sum_to_zero_constrain(y);
  } else if constexpr (K == CallableTransformKind::StochasticColumn) {
    if constexpr (kIsDouble)
      return constraint_double::stochastic_column_constrain(y);
    else
      return stochastic_column_constrain(y);
  } else if constexpr (K == CallableTransformKind::StochasticRow) {
    if constexpr (kIsDouble)
      return constraint_double::stochastic_row_constrain(y);
    else
      return stochastic_row_constrain(y);
  } else if constexpr (K == CallableTransformKind::CorrMatrix) {
    if constexpr (kIsDouble)
      return constraint_double::corr_matrix_constrain(
          y, static_cast<Eigen::Index>(out_rows));
    else
      return corr_matrix_constrain(y, static_cast<Eigen::Index>(out_rows));
  } else if constexpr (K == CallableTransformKind::CovMatrix) {
    if constexpr (kIsDouble)
      return constraint_double::cov_matrix_constrain(
          y, static_cast<Eigen::Index>(out_rows));
    else
      return cov_matrix_constrain(y, static_cast<Eigen::Index>(out_rows));
  } else {
    if constexpr (kIsDouble)
      return constraint_double::cholesky_factor_constrain(
          y, static_cast<int>(out_rows), static_cast<int>(out_cols));
    else
      return cholesky_factor_constrain(y, static_cast<int>(out_rows),
                                       static_cast<int>(out_cols));
  }
}

// WithJacobian selects the overloads that add the Jacobian to *lp. Without
// it, lp is unused and the value-only overloads run.
template <bool WithJacobian, typename T>
inline void constrain_span_impl(CallableTransformKind kind, const Shape& s,
                                const T* in, T* out, T* lp) {
  const auto leaf = [&](auto tag, auto mat_tag, const auto& y) {
    constexpr CallableTransformKind K = decltype(tag)::value;
    constexpr bool IsMatrix = decltype(mat_tag)::value;
    if constexpr (WithJacobian)
      return apply_constrain_leaf<K, IsMatrix>(y, *lp, s.out_rows, s.out_cols);
    else
      return apply_constrain_value_leaf<K, IsMatrix>(y, s.out_rows, s.out_cols);
  };
  using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
  using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  const auto run = [&](auto tag, auto mat_tag) {
    constexpr CallableTransformKind K = decltype(tag)::value;
    constexpr bool IsMatrix = decltype(mat_tag)::value;
    const int64_t con =
        kMatrixCon<K, IsMatrix> ? s.out_rows * s.out_cols : s.out_rows;
    for (int64_t b = 0; b < s.batch; ++b) {
      const T* input = in + b * s.inner_in;
      T* output = out + b * con;
      if constexpr (kMatrixRaw<K, IsMatrix>) {
        const int64_t rr =
            s.out_rows -
            (K == CallableTransformKind::StochasticColumn || IsMatrix);
        const int64_t rc =
            s.out_cols -
            (K == CallableTransformKind::StochasticRow || IsMatrix);
        const auto x = leaf(tag, mat_tag, Eigen::Map<const Mat>(input, rr, rc));
        for (int64_t i = 0; i < con; ++i) output[i] = x.data()[i];
      } else {
        const auto x =
            leaf(tag, mat_tag, Eigen::Map<const Vec>(input, s.inner_in));
        for (int64_t i = 0; i < con; ++i) output[i] = x.data()[i];
      }
    }
  };
  switch (kind) {
#define STANLI_CONSTRAIN_CASE(K)                            \
  case CallableTransformKind::K:                            \
    run(std::integral_constant<CallableTransformKind,       \
                               CallableTransformKind::K>{}, \
        std::false_type{});                                 \
    break
    STANLI_CONSTRAIN_CASE(Ordered);
    STANLI_CONSTRAIN_CASE(PositiveOrdered);
    STANLI_CONSTRAIN_CASE(Simplex);
    STANLI_CONSTRAIN_CASE(UnitVector);
    case CallableTransformKind::SumToZero:
      if (s.is_matrix)
        run(std::integral_constant<CallableTransformKind,
                                   CallableTransformKind::SumToZero>{},
            std::true_type{});
      else
        run(std::integral_constant<CallableTransformKind,
                                   CallableTransformKind::SumToZero>{},
            std::false_type{});
      break;
      STANLI_CONSTRAIN_CASE(StochasticColumn);
      STANLI_CONSTRAIN_CASE(StochasticRow);
      STANLI_CONSTRAIN_CASE(CholeskyFactorCorr);
      STANLI_CONSTRAIN_CASE(CorrMatrix);
      STANLI_CONSTRAIN_CASE(CovMatrix);
    default:
      run(std::integral_constant<CallableTransformKind,
                                 CallableTransformKind::CholeskyFactorCov>{},
          std::false_type{});
      break;
#undef STANLI_CONSTRAIN_CASE
  }
}

// Constrain s.batch leaves from `in` into `out` and add each Jacobian to lp.
template <typename T>
inline void constrain_span(CallableTransformKind kind, const Shape& s,
                           const T* in, T* out, T& lp) {
  constrain_span_impl<true>(kind, s, in, out, &lp);
}

// Constrain s.batch leaves from `in` into `out` with no Jacobian, through
// stan-math's value-only overloads.
template <typename T>
inline void constrain_span(CallableTransformKind kind, const Shape& s,
                           const T* in, T* out, std::nullptr_t) {
  constrain_span_impl<false, T>(kind, s, in, out, nullptr);
}

template <typename T>
inline void unconstrain_span(CallableTransformKind kind, const Shape& s,
                             const T* in, T* out) {
  using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
  using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  int64_t inner_in = 0, free_len = 0;
  free_leaf_widths(kind, s, &inner_in, &free_len);
  const int64_t total_in = s.batch * inner_in;
  const int64_t total_out = s.batch * free_len;
  const bool overlaps = s.batch > 0 && total_in > 0 && total_out > 0 &&
                        std::less<const T*>{}(in, out + total_out) &&
                        std::less<const T*>{}(out, in + total_in);
  std::vector<T> staged;
  T* dst = out;
  if (overlaps) {
    staged.resize(static_cast<size_t>(total_out));
    dst = staged.data();
  }
  for (int64_t b = 0; b < s.batch; ++b) {
    const T* input = in + b * inner_in;
    T* output = dst + b * free_len;
    const auto store = [&](const auto& x) {
      if (static_cast<int64_t>(x.size()) != free_len)
        throw std::invalid_argument("unconstrain_span: output width mismatch");
      for (int64_t i = 0; i < free_len; ++i) output[i] = x.data()[i];
    };
    const auto vec = [&]() { return Eigen::Map<const Vec>(input, inner_in); };
    const auto mat = [&]() {
      return Mat(Eigen::Map<const Mat>(input, s.in_rows, s.in_cols));
    };
    constexpr bool kIsDouble = std::is_same_v<T, double>;
    switch (kind) {
      case CallableTransformKind::Ordered:
        if constexpr (kIsDouble)
          store(Vec(constraint_double::ordered_free(vec())));
        else
          store(Vec(ordered_free(vec())));
        break;
      case CallableTransformKind::PositiveOrdered:
        if constexpr (kIsDouble)
          store(Vec(constraint_double::positive_ordered_free(vec())));
        else
          store(Vec(positive_ordered_free(vec())));
        break;
      case CallableTransformKind::Simplex:
        if constexpr (kIsDouble)
          store(Vec(constraint_double::simplex_free(vec())));
        else
          store(Vec(simplex_free(vec())));
        break;
      case CallableTransformKind::UnitVector:
        if constexpr (kIsDouble)
          store(Vec(constraint_double::unit_vector_free(vec())));
        else
          store(Vec(unit_vector_free(vec())));
        break;
      case CallableTransformKind::SumToZero:
        if (s.is_matrix) {
          if constexpr (kIsDouble)
            store(Mat(constraint_double::sum_to_zero_free_mat(mat())));
          else
            store(Mat(sum_to_zero_free(mat())));
        } else {
          if constexpr (kIsDouble)
            store(Vec(constraint_double::sum_to_zero_free_vec(Vec(vec()))));
          else
            store(Vec(sum_to_zero_free(Vec(vec()))));
        }
        break;
      case CallableTransformKind::StochasticColumn:
        if constexpr (kIsDouble)
          store(Mat(constraint_double::stochastic_column_free(mat())));
        else
          store(Mat(stochastic_column_free(mat())));
        break;
      case CallableTransformKind::StochasticRow:
        if constexpr (kIsDouble)
          store(Mat(constraint_double::stochastic_row_free(mat())));
        else
          store(Mat(stochastic_row_free(mat())));
        break;
      case CallableTransformKind::CholeskyFactorCorr:
        if constexpr (kIsDouble)
          store(Vec(constraint_double::cholesky_corr_free(mat())));
        else
          store(Vec(cholesky_corr_free(mat())));
        break;
      case CallableTransformKind::CorrMatrix:
        if constexpr (kIsDouble)
          store(Vec(constraint_double::corr_matrix_free(mat())));
        else
          store(Vec(corr_matrix_free(mat())));
        break;
      case CallableTransformKind::CovMatrix:
        if constexpr (kIsDouble)
          store(Vec(constraint_double::cov_matrix_free(mat())));
        else
          store(Vec(cov_matrix_free(mat())));
        break;
      default:
        if constexpr (kIsDouble)
          store(Vec(constraint_double::cholesky_factor_free(mat())));
        else
          store(Vec(cholesky_factor_free(mat())));
        break;
    }
  }
  if (overlaps) std::copy(staged.begin(), staged.end(), out);
}

}  // namespace structured
}  // namespace stanli

#endif
