// The lower, upper, lower-upper and offset-multiplier transforms, element by
// element and with their reverse pass, in one place. The graph kernels
// (runtime/kernels/constrain.cpp) and the register program's callable
// transforms (runtime/src/program_transform.cpp, which islands and the
// interpreter run) both call these functions, so a transform gives the same
// bits on every path.
//
// Most of the arithmetic is that of the REV *_constrain overloads. Two
// things differ from Stan Math, because they are closer to the true value:
// a log Jacobian over more than kPairwiseBlock elements, and the adjoint of
// a bound that that many elements share, are added pairwise instead of in
// one running sum; and the lower-upper bound transform has its own
// arithmetic (see lu_side), the same for a scalar and for a container.
#ifndef STANLI_BOUND_TRANSFORM_HPP
#define STANLI_BOUND_TRANSFORM_HPP

#include <stanli/pairwise_sum.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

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

// A bound's reverse lane. A per-element bound takes its own term; a shared
// one collects the sum of all N.
inline void add_bound_adj(double* adj, const Bound& b, const double* terms,
                          int64_t n) {
  if (adj == nullptr) return;
  if (b.varies())
    for (int64_t i = 0; i < n; ++i) adj[i] += terms[i];
  else
    adj[0] += pairwise_sum(terms, n);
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
  return pairwise_sum(0, n,
                      [&](int64_t i) { return bound[i] == inf ? 0.0 : x[i]; });
}

// rev lb_constrain(matrix, scalar, lp):
//   exp_x = x.val().array().exp() (strided -> scalar std::exp);
//   ret = exp_x + lb;  lp += x.val().sum() (here pairwise);
//   bwd: x.adj += ret.adj * exp_x + lp.adj
// The matrix-bound overload differs only in reading lb per element, and in
// giving lb its own adjoint lane instead of the sum of all of them.
inline void lower_forward(const Args& c) {
  const int64_t n = c.n;
  if (n == 0) {  // what the loops and the sums below give for no elements
    *c.jac = 0.0;
    return;
  }
  const double* x = c.x;
  double* exp_x = c.scratch;
  const Bound lb(c.a, c.a_len);
  if (has_inf(lb, n, kNegInf)) {
    if (!lb.varies()) {
      // One shared -inf: the container is the identity end to end.
      for (int64_t i = 0; i < n; ++i) c.out[i] = x[i];
      *c.jac = 0.0;
      return;
    }
    for (int64_t i = 0; i < n; ++i) {
      exp_x[i] = std::exp(x[i]);
      c.out[i] = lb[i] == kNegInf ? x[i] : exp_x[i] + lb[i];
    }
    *c.jac = masked_sum(x, lb.p, n, kNegInf);
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    exp_x[i] = std::exp(x[i]);
    c.out[i] = exp_x[i] + lb[i];
  }
  *c.jac = pairwise_sum(x, n);
}
inline void lower_backward(const Args& c, const Adjoints& d) {
  const int64_t n = c.n;
  const double* exp_x = c.scratch;
  const double* dout = d.dout;
  const Bound lb(c.a, c.a_len);
  if (has_inf(lb, n, kNegInf)) {
    // Identity elements pass ret.adj straight through and take no jacobian
    // share; their bound, having stayed out of the value, collects nothing.
    if (d.x) {
      if (!lb.varies())
        for (int64_t i = 0; i < n; ++i) d.x[i] += dout[i];
      else
        for (int64_t i = 0; i < n; ++i)
          d.x[i] += lb[i] == kNegInf ? dout[i] : dout[i] * exp_x[i] + d.jac_adj;
    }
    if (lb.varies()) {
      BoundAdj lba(d.a, lb);
      for (int64_t i = 0; i < n; ++i)
        if (lb[i] != kNegInf) lba.add(i, dout[i]);
    }
    return;
  }
  if (d.x)
    for (int64_t i = 0; i < n; ++i) d.x[i] += dout[i] * exp_x[i] + d.jac_adj;
  // Parameter-dependent bound: rev lb_constrain adds ret.adj() straight
  // through, summed only where one bound serves the whole container.
  add_bound_adj(d.a, lb, dout, n);
}

// rev ub_constrain(matrix, scalar, lp):
//   exp_x stored; ret = ub - exp_x; lp += x.sum();
//   bwd: x.adj += -ret.adj * exp_x + lp.adj
inline void upper_forward(const Args& c) {
  const int64_t n = c.n;
  if (n == 0) {
    *c.jac = 0.0;
    return;
  }
  const double* x = c.x;
  double* exp_x = c.scratch;
  const Bound ub(c.a, c.a_len);
  if (has_inf(ub, n, kPosInf)) {
    if (!ub.varies()) {
      for (int64_t i = 0; i < n; ++i) c.out[i] = x[i];
      *c.jac = 0.0;
      return;
    }
    for (int64_t i = 0; i < n; ++i) {
      exp_x[i] = std::exp(x[i]);
      c.out[i] = ub[i] == kPosInf ? x[i] : ub[i] - exp_x[i];
    }
    *c.jac = masked_sum(x, ub.p, n, kPosInf);
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    exp_x[i] = std::exp(x[i]);
    c.out[i] = ub[i] - exp_x[i];
  }
  *c.jac = pairwise_sum(x, n);
}
inline void upper_backward(const Args& c, const Adjoints& d) {
  const int64_t n = c.n;
  const double* exp_x = c.scratch;
  const double* dout = d.dout;
  const Bound ub(c.a, c.a_len);
  if (has_inf(ub, n, kPosInf)) {
    if (d.x) {
      if (!ub.varies())
        for (int64_t i = 0; i < n; ++i) d.x[i] += dout[i];
      else
        for (int64_t i = 0; i < n; ++i)
          d.x[i] +=
              ub[i] == kPosInf ? dout[i] : -dout[i] * exp_x[i] + d.jac_adj;
    }
    if (ub.varies()) {
      BoundAdj uba(d.a, ub);
      for (int64_t i = 0; i < n; ++i)
        if (ub[i] != kPosInf) uba.add(i, dout[i]);
    }
    return;
  }
  if (d.x)
    for (int64_t i = 0; i < n; ++i) d.x[i] += -dout[i] * exp_x[i] + d.jac_adj;
  add_bound_adj(d.a, ub, dout, n);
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
  return std::log(half) + stan::math::LOG_TWO;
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
      stan::math::check_less("lub_constrain",
                             element_name("lb", varies, i, 0).c_str(), lb[i],
                             ub[i]);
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
  *c.jac = pairwise_sum(0, n, [&](int64_t i) {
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
  check_lower_upper(lb, ub, n);
  if (n == 0) {
    *c.jac = 0.0;
    return;
  }
  if (has_inf(lb, n, kNegInf) || has_inf(ub, n, kPosInf)) {
    lower_upper_forward_inf(c, lb, ub);
    return;
  }
  // Shared bounds make log(diff) loop-invariant, and std::log is opaque
  // enough that only hoisting it by hand keeps a parameter block at one
  // call rather than one per element.
  const bool varies = lb.varies() || ub.varies();
  const double log_diff0 = varies ? 0.0 : lu_log_diff(lb[0], ub[0]);
  for (int64_t i = 0; i < n; ++i) q[i] = std::exp(-std::abs(x[i]));
  *c.jac = pairwise_sum(0, n, [&](int64_t i) {
    return lu_jacobian(varies ? lu_log_diff(lb[i], ub[i]) : log_diff0, x[i],
                       q[i]);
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
  if (has_inf(lb, n, kNegInf) || has_inf(ub, n, kPosInf)) {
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
      d.a[0] +=
          pairwise_sum(0, n,
                       [&](int64_t i) {
                         return dout[i] * lu_side(x[i], q[i]).one_minus_il;
                       }) +
          -one_over_diff * d.jac_adj * nd;
    if (d.b)
      d.b[0] += pairwise_sum(0, n,
                             [&](int64_t i) {
                               return dout[i] * lu_side(x[i], q[i]).il;
                             }) +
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
      adj[0] += pairwise_sum(0, n, term);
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
  for (int64_t i = 0; i < n; ++i)
    c.out[i] = std::fma(sg[sg_v ? i : 0], x[i], mu[mu_v ? i : 0]);
  if (sg_v) {
    *c.jac = pairwise_sum(0, n, [&](int64_t i) { return std::log(sg[i]); });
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
      d.a[0] += pairwise_sum(dout, n);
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
      d.b[0] += pairwise_sum(0, n, [&](int64_t i) { return dout[i] * x[i]; }) +
                d.jac_adj * (double)n / sg[0];
    }
  }
}

}  // namespace bound
}  // namespace stanli

#endif
