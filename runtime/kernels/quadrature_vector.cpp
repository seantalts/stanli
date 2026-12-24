// The vector quadrature rules of quadrature_vector.hpp, compiled once for
// every integrand, and the double-exponential node tables that they read.
#include "quadrature_vector.hpp"

#include <boost/math/quadrature/gauss.hpp>
#include <boost/math/quadrature/gauss_kronrod.hpp>
#include <boost/math/special_functions/next.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace stanli {
namespace quad {
namespace vec {
namespace {

using Rule = boost::math::quadrature::gauss_kronrod<double, 21>;
using Gauss = boost::math::quadrature::gauss<double, 10>;

// Parameters matching Boost.Math's double double-exponential quadrature grids.
// exp_sinh's initial rows 0..7 span up to kEsLiteralTMax while rows >= 8 stop
// at kEsTMin + kEsRow0Len - 1.
constexpr size_t kTsInitialLen = 6;
constexpr double kTsTMax = 6.0;
constexpr double kEsTMin = -6.1640625;
constexpr size_t kEsRow0Len = 13;
constexpr double kEsExtendTMax = kEsTMin + static_cast<double>(kEsRow0Len - 1);
constexpr double kSsTMax = 6.114056619798597593;

// Minimal double-double arithmetic (~106 bits) so exp(pi/2 * sinh(t)) stays
// accurate to <1 ULP in double even near t = 6 (where u2 ~ 350 amplifies a
// 1-ULP error in sinh(t) by ~350x).
struct DD {
  double hi;
  double lo;
};

constexpr DD kHalfPiDD{1.57079632679489656e+00, 6.12323399573676604e-17};
constexpr DD kLn2DD{6.93147180559945286e-01, 2.31904681384629956e-17};

inline DD quick_two_sum(double a, double b) {
  const double s = a + b;
  return {s, b - (s - a)};
}

inline DD two_sum(double a, double b) {
  const double s = a + b;
  const double v = s - a;
  return {s, (a - (s - v)) + (b - v)};
}

inline DD dd_add(DD a, DD b) {
  const DD s = two_sum(a.hi, b.hi);
  const DD t = two_sum(a.lo, b.lo);
  const DD c = quick_two_sum(s.hi, s.lo + t.hi);
  return quick_two_sum(c.hi, c.lo + t.lo);
}

inline DD dd_sub(DD a, DD b) { return dd_add(a, {-b.hi, -b.lo}); }

inline DD dd_mul(DD a, DD b) {
  const double p = a.hi * b.hi;
  const double err = std::fma(a.hi, b.hi, -p);
  return quick_two_sum(p, err + (a.hi * b.lo + a.lo * b.hi));
}

inline DD dd_div(DD a, DD b) {
  const double q1 = a.hi / b.hi;
  const DD r = dd_sub(a, dd_mul(b, {q1, 0.0}));
  const double q2 = r.hi / b.hi;
  const DD r2 = dd_sub(r, dd_mul(b, {q2, 0.0}));
  const double q3 = r2.hi / b.hi;
  const DD s = quick_two_sum(q1, q2);
  return dd_add(s, {q3, 0.0});
}

inline DD dd_ldexp(DD a, int k) {
  return {std::ldexp(a.hi, k), std::ldexp(a.lo, k)};
}

inline DD dd_exp(DD x) {
  if (x.hi <= -746.0) return {0.0, 0.0};
  const double kd = std::rint(x.hi / kLn2DD.hi);
  const int k = static_cast<int>(kd);
  DD r = dd_sub(x, dd_mul(kLn2DD, {kd, 0.0}));
  // Halve 4x so |r| <= ln(2)/32; degree-14 Taylor gives < 2^-113 error.
  r = dd_ldexp(r, -4);
  DD term{1.0, 0.0};
  DD sum{1.0, 0.0};
  for (int i = 1; i <= 14; ++i) {
    term = dd_div(dd_mul(term, r), {static_cast<double>(i), 0.0});
    sum = dd_add(sum, term);
  }
  for (int i = 0; i < 4; ++i) sum = dd_mul(sum, sum);
  return dd_ldexp(sum, k);
}

inline DD dd_sinh(double t) {
  const DD ep = dd_exp({t, 0.0});
  const DD em = dd_exp({-t, 0.0});
  return dd_ldexp(dd_sub(ep, em), -1);
}

inline DD dd_cosh(double t) {
  const DD ep = dd_exp({t, 0.0});
  const DD em = dd_exp({-t, 0.0});
  return dd_ldexp(dd_add(ep, em), -1);
}

double ts_crossover() {
  const double pi = boost::math::constants::pi<double>();
  const double l = std::log(1.5) - std::log(0.5);
  return std::log((std::sqrt(l * l + pi * pi) + l) / pi);
}

// Compute both tanh_sinh abscissa (negated complement for t >= crossover) and
// weight using exp(-2*u2) to avoid overflow while matching Boost's double grid.
void ts_node(double t, double crossover, double& x_out, double& w_out) {
  const DD ct = dd_cosh(t);
  const DD u2 = dd_mul(kHalfPiDD, dd_sinh(t));
  const DD e2 = dd_exp(dd_ldexp({-u2.hi, -u2.lo}, 1));
  const DD one_plus = dd_add({1.0, 0.0}, e2);
  if (t < crossover) {
    const DD one_minus = dd_sub({1.0, 0.0}, e2);
    x_out = dd_div(one_minus, one_plus).hi;
  } else {
    x_out = -dd_div(dd_ldexp(e2, 1), one_plus).hi;
  }
  const DD num = dd_mul(dd_ldexp(dd_mul(kHalfPiDD, ct), 2), e2);
  w_out = dd_div(num, dd_mul(one_plus, one_plus)).hi;
}

void fill_tanh_sinh(size_t row, std::vector<double>& xs,
                    std::vector<double>& ws) {
  const double crossover = ts_crossover();
  if (row == 0) {
    xs.reserve(kTsInitialLen + 1);
    ws.reserve(kTsInitialLen + 1);
    for (size_t i = 0; i <= kTsInitialLen; ++i) {
      double x = 0.0;
      double w = 0.0;
      ts_node(static_cast<double>(i), crossover, x, w);
      xs.push_back(x);
      ws.push_back(w);
    }
    return;
  }
  const double h = std::ldexp(1.0, -static_cast<int>(row));
  const size_t n = static_cast<size_t>(std::ceil((kTsTMax - h) / (2.0 * h)));
  xs.reserve(n);
  ws.reserve(n);
  for (double pos = h; pos < kTsTMax; pos += 2.0 * h) {
    double x = 0.0;
    double w = 0.0;
    ts_node(pos, crossover, x, w);
    xs.push_back(x);
    ws.push_back(w);
  }
}

void fill_exp_sinh(size_t row, std::vector<double>& xs,
                   std::vector<double>& ws) {
  auto push = [&](double arg) {
    const DD x = dd_exp(dd_mul(kHalfPiDD, dd_sinh(arg)));
    const DD w = dd_mul(dd_mul(dd_cosh(arg), kHalfPiDD), x);
    xs.push_back(x.hi);
    ws.push_back(w.hi);
  };
  if (row == 0) {
    xs.reserve(kEsRow0Len);
    ws.reserve(kEsRow0Len);
    for (size_t j = 0; j < kEsRow0Len; ++j)
      push(kEsTMin + static_cast<double>(j));
    return;
  }
  const double t_max = row < kLiteralRows ? kSsTMax : kEsExtendTMax;
  const double h = std::ldexp(1.0, -static_cast<int>(row));
  const size_t n =
      static_cast<size_t>(std::ceil((t_max - kEsTMin) / (2.0 * h)));
  xs.reserve(n);
  ws.reserve(n);
  double arg = kEsTMin;
  size_t j = 0;
  while (arg + 2.0 * h < t_max) {
    arg = kEsTMin + static_cast<double>(2 * j + 1) * h;
    push(arg);
    ++j;
  }
}

void fill_sinh_sinh(size_t row, std::vector<double>& xs,
                    std::vector<double>& ws) {
  const double h = std::ldexp(1.0, -static_cast<int>(row));
  const double step = row == 0 ? h : 2.0 * h;
  const size_t n = static_cast<size_t>(std::ceil(kSsTMax / step));
  xs.reserve(n);
  ws.reserve(n);
  for (double arg = h; arg < kSsTMax; arg += step) {
    const DD tmp = dd_mul(kHalfPiDD, dd_sinh(arg));
    const DD ep = dd_exp(tmp);
    const DD em = dd_exp({-tmp.hi, -tmp.lo});
    const DD x = dd_ldexp(dd_sub(ep, em), -1);
    const DD ct_inner = dd_ldexp(dd_add(ep, em), -1);
    const DD w = dd_mul(dd_mul(dd_cosh(arg), kHalfPiDD), ct_inner);
    xs.push_back(x.hi);
    ws.push_back(w.hi);
  }
}

}  // namespace

// Pre-sized outer row vectors ensure a returned row reference stays valid even
// as other rows are populated lazily on demand.
class DeRows {
 public:
  explicit DeRows(size_t rows)
      : tanh_sinh(rows, fill_tanh_sinh),
        exp_sinh(rows, fill_exp_sinh),
        sinh_sinh(rows, fill_sinh_sinh) {}

  struct Table {
    mutable std::vector<std::vector<double>> abscissas;
    mutable std::vector<std::vector<double>> weights;
    mutable std::vector<std::atomic<uint8_t>> ready;
    mutable std::mutex mutex;
    void (*fill)(size_t, std::vector<double>&, std::vector<double>&);

    Table(size_t rows,
          void (*fn)(size_t, std::vector<double>&, std::vector<double>&))
        : abscissas(rows), weights(rows), ready(rows), fill(fn) {
      for (auto& flag : ready) flag.store(0, std::memory_order_relaxed);
    }

    void copy_ready_from(const Table& prev) {
      const size_t limit = std::min(prev.abscissas.size(), abscissas.size());
      for (size_t k = 0; k < limit; ++k) {
        if (prev.ready[k].load(std::memory_order_acquire)) {
          abscissas[k] = prev.abscissas[k];
          weights[k] = prev.weights[k];
          ready[k].store(1, std::memory_order_relaxed);
        }
      }
    }

    const std::vector<double>& get(size_t k, bool is_weight) const {
      if (k >= abscissas.size())
        throw std::out_of_range("quadrature: DE row index out of range");
      if (!ready[k].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> guard(mutex);
        if (!ready[k].load(std::memory_order_relaxed)) {
          std::vector<double> xs;
          std::vector<double> ws;
          fill(k, xs, ws);
          abscissas[k] = std::move(xs);
          weights[k] = std::move(ws);
          ready[k].store(1, std::memory_order_release);
        }
      }
      return is_weight ? weights[k] : abscissas[k];
    }
  };

  Table tanh_sinh;
  Table exp_sinh;
  Table sinh_sinh;
};

// Share one lazily populated DeRows table across all workspaces so fresh
// workspaces and stack-local calls never recompute invariant DE grids.
// Growing keeps the prior shared_ptr immutable for any in-flight caller and
// copies already-populated rows into the larger table.
std::shared_ptr<DeRows> make_de_rows(size_t rows) {
  static std::mutex cache_mutex;
  static std::shared_ptr<DeRows> cached;
  static size_t cached_rows = 0;
  std::lock_guard<std::mutex> guard(cache_mutex);
  if (cached && rows <= cached_rows) return cached;
  auto next = std::make_shared<DeRows>(std::max(rows, cached_rows));
  if (cached) {
    next->tanh_sinh.copy_ready_from(cached->tanh_sinh);
    next->exp_sinh.copy_ready_from(cached->exp_sinh);
    next->sinh_sinh.copy_ready_from(cached->sinh_sinh);
  }
  cached_rows = std::max(rows, cached_rows);
  cached = next;
  return cached;
}

const std::vector<double>& de_row(const DeRows& rows, DeRule rule, size_t k,
                                  bool weights) {
  switch (rule) {
    case DeRule::TanhSinh:
      return rows.tanh_sinh.get(k, weights);
    case DeRule::ExpSinh:
      return rows.exp_sinh.get(k, weights);
    case DeRule::SinhSinh:
      break;
  }
  return rows.sinh_sinh.get(k, weights);
}

// boost::math::quadrature::detail::tanh_sinh_detail::integrate, for n
// components. g(z, zc, out) evaluates the mapped integrand on [-1, 1].
void tanh_sinh(Tables& tab, Scratch& s, NodeXc g, size_t n,
               double left_min_complement, double right_min_complement,
               double tolerance, size_t max_refinements, Result& res) {
  static const char* function = "tanh_sinh<%1%>::integrate";
  static const char* kNonFinite =
      "The tanh_sinh quadrature found your function to be non-finite "
      "everywhere! Please check your function for singularities.";
  static const char* kSingular =
      "The tanh_sinh quadrature evaluated your function at a singular point "
      "and got %1%. Please narrow the bounds of integration or check your "
      "function for singularities.";
  static const char* kIncreasing =
      "The tanh_sinh quadrature evaluated your function at a singular point "
      "and got %1%. Integration bounds were automatically narrowed, but the "
      "integral was found to be increasing at the new endpoint.  Please "
      "check your function, and consider providing a 2-argument functor.";
  const size_t mr = effective_refinements(max_refinements);
  tab.reserve(effective_refinements(max_refinements));
  res.reset(n);
  s.size(n);
  s.a.resize(n);
  s.b.resize(n);
  NodeCache& cache = s.cache;
  cache.reset(n);

  // Node values in Boost's two forms: an endpoint probe g(-1 - v, v) or
  // g(1 + v, -v) of the stored value v, and an interior node, rebuilt from
  // v as x and xc. The two agree where v is a complement (negative).
  enum : unsigned { kLeftEnd = 0, kRightEnd = 1, kLeft = 2, kRight = 3 };
  // `buf` null: keep the value in the cache (endpoints, row 0); otherwise
  // evaluate into buf unless the cache has it.
  const std::vector<double>* xrow = nullptr;
  size_t xrow_k = ~size_t{0};
  // Row 0's slots in the cache, by form and index (row 0 has 7 nodes).
  size_t row0[4][7];
  for (auto& f : row0)
    for (size_t& v : f) v = NodeCache::npos;
  auto node = [&](size_t row, size_t index, unsigned form,
                  double* buf = nullptr) -> const double* {
    if (row != xrow_k) {
      xrow = &tab.ts_row(row, false);
      xrow_k = row;
    }
    const double v = (*xrow)[index];
    if (form == kLeft && std::signbit(v)) form = kLeftEnd;
    if (form == kRight && std::signbit(v)) form = kRightEnd;
    const uint64_t key = node_key(row, index, form);
    size_t slot = row == 0 ? row0[form][index] : cache.find(key);
    if (slot != NodeCache::npos) return cache.at(slot);
    double* out = buf;
    if (!out) {
      slot = cache.insert(key);
      if (row == 0) row0[form][index] = slot;
      out = cache.at(slot);
    }
    switch (form) {
      case kLeftEnd:
        g(-1 - v, v, out);
        break;
      case kRightEnd:
        g(1 + v, -v, out);
        break;
      case kLeft:
        g(-v, v - 1, out);
        break;
      default:
        g(v, -(v - 1), out);
        break;
    }
    return out;
  };

  const std::vector<double>& x0 = tab.ts_row(0, false);
  const std::vector<double>& w0 = tab.ts_row(0, true);
  double h = 1.0;  // t_max / initial row length
  {
    double* mid = cache.at(cache.insert(node_key(0, 0, 7)));
    g(0, 1, mid);
    for (size_t c = 0; c < n; ++c) {
      s.I0[c] = boost::math::constants::half_pi<double>() * mid[c];
      s.L0[c] = std::abs(s.I0[c]);
    }
  }
  size_t lpos0 = x0.size() - 1, rpos0 = x0.size() - 1;
  while (lpos0 > 1 && std::fabs(x0[lpos0]) < left_min_complement) --lpos0;
  while (rpos0 > 1 && std::fabs(x0[rpos0]) < right_min_complement) --rpos0;
  const double tail_tolerance = std::max(kEps, tolerance * tolerance);
  // All components start live; a raise below stops its component and the
  // ones after it, which this loop then skips.
  for (size_t c = 0; c < n; ++c) s.live[c] = 1;
  for (size_t c = 0; c < n; ++c) {
    if (!s.live[c]) continue;
    size_t lp = lpos0, rp = rpos0;
    double yp = node(0, lp, kLeftEnd)[c];
    double ym = node(0, rp, kRightEnd)[c];
    while (lp) {
      if (std::isfinite(yp)) break;
      --lp;
      yp = node(0, lp, kLeftEnd)[c];
    }
    while (lp > 1) {
      if (std::abs(yp * w0[lp]) > std::abs(s.L0[c] * tail_tolerance)) break;
      --lp;
      yp = node(0, lp, kLeftEnd)[c];
    }
    while (rp) {
      if (std::isfinite(ym)) break;
      --rp;
      ym = node(0, rp, kRightEnd)[c];
    }
    while (rp > 1) {
      if (std::abs(ym * w0[rp]) > std::abs(s.L0[c] * tail_tolerance)) break;
      --rp;
      ym = node(0, rp, kRightEnd)[c];
    }
    if (lp == 0 || rp == 0) {
      raise_component(res, s, c, n,
                      Raise{Raise::Evaluation, function, kNonFinite, ym});
      continue;
    }
    s.I0[c] += yp * w0[lp] + ym * w0[rp];
    s.L0[c] += std::abs(yp * w0[lp]) + std::abs(ym * w0[rp]);
    for (size_t i = 1; i < x0.size(); ++i) {
      if (i >= rp && i >= lp) break;
      const double ypi = i < rp ? node(0, i, kRight)[c] : 0;
      const double ymi = i < lp ? node(0, i, kLeft)[c] : 0;
      s.I0[c] += (ypi + ymi) * w0[i];
      s.L0[c] += (std::abs(ypi) + std::abs(ymi)) * w0[i];
    }
    s.lpos[c] = lp;
    s.rpos[c] = rp;
    s.ym[c] = ym;
    s.I1[c] = s.I0[c];
    s.L1[c] = s.L0[c];
    s.err[c] = 0;
  }

  size_t k = 1;
  auto finish = [&](size_t c) {
    res.q[c] = s.I1[c];
    res.err[c] = s.err[c];
    res.l1[c] = s.L1[c];
    s.live[c] = 0;
  };
  while (k < 4 || (k < mr + 1 && k < mr)) {
    bool any = false;
    for (size_t c = 0; c < n; ++c) any = any || s.live[c];
    if (!any) break;
    cache.reset(n);
    h *= 0.5;
    const std::vector<double>& xr = tab.ts_row(k, false);
    const std::vector<double>& wr = tab.ts_row(k, true);
    size_t jmax = 0;
    for (size_t c = 0; c < n; ++c) {
      if (!s.live[c]) continue;
      s.I0[c] = s.I1[c];
      s.L0[c] = s.L1[c];
      s.I1[c] = 0.5 * s.I0[c];
      s.L1[c] = 0.5 * s.L0[c];
      size_t& lp = s.lpos[c];
      size_t& rp = s.rpos[c];
      size_t li = lp - 1;
      lp *= 2;
      size_t ri = rp - 1;
      rp *= 2;
      if (xr.size() > li + 1 && std::fabs(xr[li + 1]) > left_min_complement) {
        ++lp;
        ++li;
      }
      if (xr.size() > ri + 1 && std::fabs(xr[ri + 1]) > right_min_complement) {
        ++rp;
        ++ri;
      }
      double yp = 0, ym = s.ym[c];
      bool raised = false;
      do {
        yp = node(k, li, kLeftEnd)[c];
        if (std::isfinite(yp)) break;
        if (lp <= 2) {
          raised = true;
          break;
        }
        lp -= 2;
        --li;
      } while (xr[li] < 0);
      if (raised) {
        raise_component(res, s, c, n,
                        Raise{Raise::Evaluation, function, kNonFinite, ym});
        continue;
      }
      s.flag_l[c] = std::abs(s.L1[c] * tail_tolerance) > std::abs(yp * wr[li]);
      do {
        ym = node(k, ri, kRightEnd)[c];
        if (std::isfinite(ym)) break;
        if (rp <= 2) {
          raised = true;
          break;
        }
        --ri;
        rp -= 2;
      } while (xr[ri] < 0);
      if (raised) {
        raise_component(res, s, c, n,
                        Raise{Raise::Evaluation, function, kNonFinite, ym});
        continue;
      }
      s.flag_r[c] = std::abs(s.L1[c] * tail_tolerance) > std::abs(ym * wr[ri]);
      s.ym[c] = ym;
      s.sum[c] = yp * wr[li] + ym * wr[ri];
      s.absum[c] = std::abs(yp * wr[li]) + std::abs(ym * wr[ri]);
      s.endpoint[c] = s.absum[c];
      s.lidx[c] = li;
      s.ridx[c] = ri;
      jmax = std::max(jmax, std::max(li, ri));
    }
    // Interior nodes, in index order: each once, for every component whose
    // range holds it. Below every live component's limits all of them take
    // both sides; a component that has stopped never reads its sums again,
    // so there every component accumulates, without a test.
    size_t max_l = 0, max_r = 0, both = ~size_t{0};
    for (size_t c = 0; c < n; ++c) {
      if (!s.live[c]) continue;
      max_l = std::max(max_l, s.lidx[c]);
      max_r = std::max(max_r, s.ridx[c]);
      both = std::min(both, std::min(s.lidx[c], s.ridx[c]));
    }
    double* sum = s.sum.data();
    double* absum = s.absum.data();
    for (size_t j = 0; j < jmax && j < xr.size(); ++j) {
      const double* r = j < max_r ? node(k, j, kRight, s.a.data()) : nullptr;
      const double* l = j < max_l ? node(k, j, kLeft, s.b.data()) : nullptr;
      const double w = wr[j];
      if (j < both) {
        accumulate2(sum, absum, r, l, w, n);
        continue;
      }
      for (size_t c = 0; c < n; ++c) {
        if (!s.live[c] || (j >= s.lidx[c] && j >= s.ridx[c])) continue;
        const double yp = j >= s.ridx[c] ? 0 : r[c];
        const double ym = j >= s.lidx[c] ? 0 : l[c];
        sum[c] += (yp + ym) * w;
        absum[c] += (std::abs(yp) + std::abs(ym)) * w;
      }
    }
    ++k;
    for (size_t c = 0; c < n; ++c) {
      if (!s.live[c]) continue;
      s.I1[c] += s.sum[c] * h;
      s.L1[c] += s.absum[c] * h;
      const double last_err = s.err[c];
      s.err[c] = std::abs(s.I0[c] - s.I1[c]);
      if (!std::isfinite(s.I1[c])) {
        raise_component(res, s, c, n,
                        Raise{Raise::Evaluation, function, kSingular, s.I1[c]});
        continue;
      }
      if (s.err[c] * 1.5 > last_err && k > 4) {
        bool terminate = false;
        if (++s.thrash[c] > 1 && last_err < 1e-3)
          terminate = true;
        else if (s.thrash[c] > 2)
          terminate = true;
        else if (last_err < std::sqrt(kEps))
          terminate = true;
        else if (std::abs(s.endpoint[c] / s.sum[c]) > s.err[c])
          terminate = true;
        if (terminate) {
          s.I1[c] = s.I0[c];
          s.L1[c] = s.L0[c];
          s.err[c] = last_err + s.endpoint[c];
          finish(c);
          continue;
        }
      }
      if (s.err[c] <= std::abs(tolerance * s.L1[c]) && k >= 4) {
        const size_t li = s.lidx[c], ri = s.ridx[c];
        if (li && li < xr.size() - 1 &&
            std::abs(xr[li + 1]) > left_min_complement) {
          const double a = node(k - 1, li, kLeftEnd)[c] * wr[li];
          const double b = node(k - 1, li - 1, kLeftEnd)[c] * wr[li - 1];
          if (std::abs(a) > std::abs(b)) {
            raise_component(
                res, s, c, n,
                Raise{Raise::Evaluation, function, kIncreasing, s.I1[c]});
            continue;
          }
        }
        if (ri && ri < xr.size() - 1 &&
            std::abs(xr[ri + 1]) > right_min_complement) {
          const double a = node(k - 1, ri, kRightEnd)[c] * wr[ri];
          const double b = node(k - 1, ri - 1, kRightEnd)[c] * wr[ri - 1];
          if (std::abs(a) > std::abs(b)) {
            raise_component(
                res, s, c, n,
                Raise{Raise::Evaluation, function, kIncreasing, s.I1[c]});
            continue;
          }
        }
        s.err[c] += s.endpoint[c];
        finish(c);
        continue;
      }
      if (s.flag_l[c] && s.lpos[c] > 1) --s.lpos[c];
      if (s.flag_r[c] && s.rpos[c] > 1) --s.rpos[c];
    }
  }
  for (size_t c = 0; c < n; ++c)
    if (s.live[c]) finish(c);
}

// boost::math::quadrature::detail::exp_sinh_detail::integrate on (0, inf),
// for n components; g(x, out).
void exp_sinh(Tables& tab, Scratch& s, Node g, size_t n, double tolerance,
              size_t max_refinements, Result& res) {
  static const char* function =
      "boost::math::quadrature::exp_sinh<%1%>::integrate";
  static const char* kSingular =
      "The exp_sinh quadrature evaluated your function at a singular point "
      "and returned %1%. Please ensure your function evaluates to a finite "
      "number over its entire domain.";
  const size_t rows = effective_refinements(max_refinements) + 1;
  tab.reserve(effective_refinements(max_refinements));
  res.reset(n);
  s.size(n);
  std::vector<double>& minx = s.yp;
  std::vector<double>& maxx = s.ym;
  for (size_t c = 0; c < n; ++c) {
    minx[c] = 0;
    maxx[c] = kMax;
    s.live[c] = 1;
  }
  s.a.resize(n);
  {
    const std::vector<double>& x = tab.es_row(0, false);
    const std::vector<double>& w = tab.es_row(0, true);
    for (size_t i = 0; i < x.size(); ++i) {
      bool any = false;
      for (size_t c = 0; c < n; ++c) any = any || s.live[c];
      if (!any) break;
      g(x[i], s.a.data());
      for (size_t c = 0; c < n; ++c) {
        if (!s.live[c]) continue;
        const double y = s.a[c];
        const double last = s.I0[c];
        s.I0[c] += y * w[i];
        s.L0[c] += std::abs(y) * w[i];
        if (last == s.I0[c] && std::abs(s.I0[c]) != 0) {
          maxx[c] = x[i];
          s.live[c] = 0;
        }
      }
    }
  }
  {
    const std::vector<double>& x = tab.es_row(1, false);
    const std::vector<double>& w = tab.es_row(1, true);
    for (size_t c = 0; c < n; ++c) {
      s.I1[c] = s.I0[c];
      s.L1[c] = s.L0[c];
      s.flag_l[c] = 0;  // have_first_j
      s.first[c] = 0;
    }
    for (size_t i = 0; i < x.size(); ++i) {
      bool any = false;
      for (size_t c = 0; c < n; ++c) any = any || x[i] < maxx[c];
      if (!any) break;
      g(x[i], s.a.data());
      for (size_t c = 0; c < n; ++c) {
        if (!(x[i] < maxx[c])) continue;
        const double y = s.a[c];
        const double last = s.I1[c];
        s.I1[c] += y * w[i];
        s.L1[c] += std::abs(y) * w[i];
        if (!s.flag_l[c] && last == s.I1[c]) {
          if (i < x.size() - 1 && x[i + 1] > maxx[c]) {
            s.flag_l[c] = 1;
          } else {
            minx[c] = x[i];
            s.first[c] = i;
          }
        } else {
          s.flag_l[c] = 1;
        }
      }
    }
  }
  for (size_t c = 0; c < n; ++c) {
    if (s.I0[c] == 0) {
      minx[c] = 0;
      maxx[c] = kMax;
    }
    s.I1[c] *= 0.5;
    s.L1[c] *= 0.5;
    s.err[c] = std::abs(s.I0[c] - s.I1[c]);
    s.live[c] = 1;
  }
  for (size_t i = 2; i < rows; ++i) {
    bool any = false;
    for (size_t c = 0; c < n; ++c) any = any || s.live[c];
    if (!any) break;
    const double h = std::ldexp(1.0, -static_cast<int>(i));
    const std::vector<double>& x = tab.es_row(i, false);
    const std::vector<double>& w = tab.es_row(i, true);
    size_t jlo = x.size(), jhi = 0;
    for (size_t c = 0; c < n; ++c) {
      if (!s.live[c]) continue;
      s.I0[c] = s.I1[c];
      s.L0[c] = s.L1[c];
      s.I1[c] = 0.5 * s.I0[c];
      s.L1[c] = 0.5 * s.L0[c];
      s.sum[c] = 0;
      s.absum[c] = 0;
      s.first[c] = s.first[c] == 0 ? 0 : 2 * s.first[c] - 1;
      size_t j = s.first[c];
      while (j < x.size() && x[j] < minx[c]) ++j;
      size_t e = j;
      while (e < x.size() && x[e] < maxx[c]) ++e;
      s.lo[c] = j;
      s.hi[c] = e;
      jlo = std::min(jlo, j);
      jhi = std::max(jhi, e);
    }
    // Inside every live component's range all of them take the node (see
    // tanh_sinh).
    size_t all_lo = 0, all_hi = ~size_t{0};
    for (size_t c = 0; c < n; ++c) {
      if (!s.live[c]) continue;
      all_lo = std::max(all_lo, s.lo[c]);
      all_hi = std::min(all_hi, s.hi[c]);
    }
    double* sum = s.sum.data();
    double* absum = s.absum.data();
    const double* y = s.a.data();
    for (size_t j = jlo; j < jhi; ++j) {
      if (all_lo <= j && j < all_hi) {
        g(x[j], s.a.data());
        accumulate1(sum, absum, y, w[j], n);
        continue;
      }
      bool need = false;
      for (size_t c = 0; c < n; ++c)
        need = need || (s.live[c] && s.lo[c] <= j && j < s.hi[c]);
      if (!need) continue;
      g(x[j], s.a.data());
      for (size_t c = 0; c < n; ++c) {
        if (!s.live[c] || j < s.lo[c] || j >= s.hi[c]) continue;
        sum[c] += y[c] * w[j];
        absum[c] += std::abs(y[c]) * w[j];
      }
    }
    for (size_t c = 0; c < n; ++c) {
      if (!s.live[c]) continue;
      s.I1[c] += s.sum[c] * h;
      s.L1[c] += s.absum[c] * h;
      s.err[c] = std::abs(s.I0[c] - s.I1[c]);
      if (!std::isfinite(s.L1[c])) {
        raise_component(res, s, c, n,
                        Raise{Raise::Evaluation, function, kSingular, s.I1[c]});
        continue;
      }
      if (s.err[c] <= tolerance * s.L1[c]) s.live[c] = 0;
    }
  }
  for (size_t c = 0; c < n; ++c) {
    if (res.raise[c]) continue;
    res.q[c] = s.I1[c];
    res.err[c] = s.err[c];
    res.l1[c] = s.L1[c];
  }
}

// boost::math::quadrature::detail::sinh_sinh_detail::integrate on the real
// line, for n components; g(x, out).
void sinh_sinh(Tables& tab, Scratch& s, Node g, size_t n, double tolerance,
               size_t max_refinements, Result& res) {
  static const char* function =
      "boost::math::quadrature::sinh_sinh<%1%>::integrate";
  static const char* kPlusInf =
      "The function you are trying to integrate does not go to zero at "
      "infinity, and instead evaluates to %1%";
  static const char* kMinusInf =
      "The function you are trying to integrate does not go to zero at "
      "-infinity, and instead evaluates to %1%";
  static const char* kSingular =
      "The sinh_sinh quadrature evaluated your function at a singular point, "
      "leading to the value %1%.\nsinh_sinh quadrature cannot handle "
      "singularities in the domain.\nIf you are sure your function has no "
      "singularities, please submit a bug against boost.math\n";
  const size_t mr = effective_refinements(max_refinements);
  tab.reserve(effective_refinements(max_refinements));
  res.reset(n);
  s.size(n);
  s.a.resize(n);
  s.b.resize(n);
  s.c.resize(n);
  // Boost checks +infinity before it calls the integrand at -infinity.
  for (size_t c = 0; c < n; ++c) s.live[c] = 1;
  g(kMax, s.a.data());
  for (size_t c = 0; c < n; ++c)
    if (s.live[c] && std::abs(s.a[c]) > kEps)
      raise_component(res, s, c, n,
                      Raise{Raise::Domain, function, kPlusInf, s.a[c]});
  if (!any_live(s, n)) return;
  g(-kMax, s.b.data());
  for (size_t c = 0; c < n; ++c)
    if (s.live[c] && std::abs(s.b[c]) > kEps)
      // Boost reports the value at +infinity here too.
      raise_component(res, s, c, n,
                      Raise{Raise::Domain, function, kMinusInf, s.a[c]});
  if (!any_live(s, n)) return;
  g(0, s.c.data());
  for (size_t c = 0; c < n; ++c) {
    s.I0[c] = s.c[c] * boost::math::constants::half_pi<double>();
    s.L0[c] = std::abs(s.I0[c]);
  }
  auto row_sum = [&](size_t row, std::vector<double>& I,
                     std::vector<double>& L) {
    const std::vector<double>& x = tab.ss_row(row, false);
    const std::vector<double>& w = tab.ss_row(row, true);
    for (size_t i = 0; i < x.size(); ++i) {
      g(x[i], s.a.data());
      g(-x[i], s.b.data());
      for (size_t c = 0; c < n; ++c) {
        if (!s.live[c]) continue;
        I[c] += (s.a[c] + s.b[c]) * w[i];
        L[c] += (std::abs(s.a[c]) + std::abs(s.b[c])) * w[i];
      }
    }
  };
  row_sum(0, s.I0, s.L0);
  for (size_t c = 0; c < n; ++c) {
    s.I1[c] = s.I0[c];
    s.L1[c] = s.L0[c];
  }
  row_sum(1, s.I1, s.L1);
  for (size_t c = 0; c < n; ++c) {
    s.I1[c] *= 0.5;
    s.L1[c] *= 0.5;
    s.err[c] = std::abs(s.I0[c] - s.I1[c]);
  }
  for (size_t i = 2; i <= mr; ++i) {
    bool any = false;
    for (size_t c = 0; c < n; ++c) any = any || s.live[c];
    if (!any) break;
    const double h = std::ldexp(1.0, -static_cast<int>(i));
    const std::vector<double>& x = tab.ss_row(i, false);
    const std::vector<double>& w = tab.ss_row(i, true);
    for (size_t c = 0; c < n; ++c) {
      if (!s.live[c]) continue;
      s.I0[c] = s.I1[c];
      s.L0[c] = s.L1[c];
      s.I1[c] = 0.5 * s.I0[c];
      s.L1[c] = 0.5 * s.L0[c];
      s.sum[c] = 0;
      s.absum[c] = 0;
      s.endpoint[c] = 1;         // abterm1
      s.yp[c] = kEps * s.L1[c];  // eps
      s.flag_l[c] = 1;           // still summing this row
    }
    size_t summing = 0;
    for (size_t c = 0; c < n; ++c) summing += s.live[c] && s.flag_l[c];
    for (size_t j = 0; j < x.size() && summing; ++j) {
      g(x[j], s.a.data());
      g(-x[j], s.b.data());
      for (size_t c = 0; c < n; ++c) {
        if (!s.live[c] || !s.flag_l[c]) continue;
        s.sum[c] += (s.a[c] + s.b[c]) * w[j];
        const double abterm0 = (std::abs(s.a[c]) + std::abs(s.b[c])) * w[j];
        s.absum[c] += abterm0;
        if (x[j] > 100.0 && abterm0 < s.yp[c] && s.endpoint[c] < s.yp[c]) {
          s.flag_l[c] = 0;
          --summing;
        }
        s.endpoint[c] = abterm0;
      }
    }
    for (size_t c = 0; c < n; ++c) {
      if (!s.live[c]) continue;
      s.I1[c] += s.sum[c] * h;
      s.L1[c] += s.absum[c] * h;
      s.err[c] = std::abs(s.I0[c] - s.I1[c]);
      if (!std::isfinite(s.L1[c])) {
        raise_component(res, s, c, n,
                        Raise{Raise::Evaluation, function, kSingular, s.I1[c]});
        continue;
      }
      if (s.err[c] <= tolerance * s.L1[c]) s.live[c] = 0;
    }
  }
  for (size_t c = 0; c < n; ++c) {
    if (res.raise[c]) continue;
    res.q[c] = s.I1[c];
    res.err[c] = s.err[c];
    res.l1[c] = s.L1[c];
  }
}

namespace {

void scale_result(Result& res, size_t n, double factor) {
  for (size_t c = 0; c < n; ++c) {
    if (res.raise[c]) continue;
    res.q[c] *= factor;
    res.err[c] *= factor;
    res.l1[c] *= factor;
  }
}

}  // namespace

// tanh_sinh<double>::integrate(f, a, b, ...) with a two-argument f(x, xc,
// out), a < b finite: xc is a - x on the left half and b - x on the right.
void tanh_sinh_xc(Tables& tab, Scratch& s, NodeXc f, double a, double b,
                  size_t n, double tolerance, size_t max_refinements,
                  Result& res) {
  auto u = [&](double z, double zc, double* out) {
    if (z < 0)
      f((a - b) * zc / 2 + a, (b - a) * zc / 2, out);
    else
      f((a - b) * zc / 2 + b, (b - a) * zc / 2, out);
  };
  const double diff = (b - a) * 0.5;
  tanh_sinh(tab, s, u, n, kMin * 4, kMin * 4, tolerance, max_refinements, res);
  scale_result(res, n, diff);
}

// tanh_sinh<double>::integrate(f, a, b, ...) with a one-argument f(x, out)
// and a < b. Boost maps a limit at or beyond the largest double to a half
// line or the whole line, so -DBL_MAX and DBL_MAX count as infinite here.
void tanh_sinh_x(Tables& tab, Scratch& s, Node f, double a, double b, size_t n,
                 double tolerance, size_t max_refinements, Result& res) {
  // z = 1 / (t + 1) on [-1, 1], from tc where t is near -1.
  auto inverse = [](double t, double tc) {
    return t > -0.5 ? 1 / (t + 1) : -1 / tc;
  };
  const double sqrt_min4 = std::sqrt(kMin) * 4;
  if (a <= -kMax && b >= kMax) {
    auto u = [&](double t, double tc, double* out) {
      const double t_sq = t * t;
      double inv;
      if (t > 0.5)
        inv = 1 / ((2 - tc) * tc);
      else if (t < -0.5)
        inv = 1 / ((2 + tc) * -tc);
      else
        inv = 1 / (1 - t_sq);
      f(t * inv, out);
      for (size_t c = 0; c < n; ++c) out[c] = out[c] * (1 + t_sq) * inv * inv;
    };
    return tanh_sinh(tab, s, u, n, sqrt_min4, sqrt_min4, tolerance,
                     max_refinements, res);
  }
  if (std::isfinite(a) && b >= kMax) {
    auto u = [&](double t, double tc, double* out) {
      const double z = inverse(t, tc);
      f(t < 0.5 ? 2 * z + a - 1 : a + tc / (2 - tc), out);
      for (size_t c = 0; c < n; ++c) out[c] = out[c] * z * z;
    };
    tanh_sinh(tab, s, u, n, sqrt_min4, kMin, tolerance, max_refinements, res);
    return scale_result(res, n, 2.0);
  }
  if (std::isfinite(b) && a <= -kMax) {
    auto v = [&](double t, double tc, double* out) {
      const double z = inverse(t, tc);
      f(b - (t < 0.5 ? 2 * z - 1 : tc / (2 - tc)), out);
      for (size_t c = 0; c < n; ++c) out[c] = out[c] * z * z;
    };
    tanh_sinh(tab, s, v, n, sqrt_min4, kMin, tolerance, max_refinements, res);
    return scale_result(res, n, 2.0);
  }
  const double avg = (a + b) * 0.5;
  const double diff = (b - a) * 0.5;
  const double m1 = a / diff;
  const double p1 = b / diff;
  const bool small_left = std::fabs(a) < 0.5;
  const bool small_right = std::fabs(b) < 0.5;
  double left_min = boost::math::float_next(m1) - m1;
  const double limit =
      std::max(kMin, boost::math::float_next(static_cast<double>(kMin / diff)));
  if (left_min < limit) left_min = limit;
  double right_min = p1 - boost::math::float_prior(p1);
  if (right_min < limit) right_min = limit;
  auto u = [&](double z, double zc, double* out) {
    double position;
    if (z < -0.5) {
      if (small_left) return f(diff * (m1 - zc), out);
      position = a - diff * zc;
    } else if (z > 0.5) {
      if (small_right) return f(diff * (p1 - zc), out);
      position = b - diff * zc;
    } else {
      position = avg + diff * z;
    }
    f(position, out);
  };
  tanh_sinh(tab, s, u, n, left_min, right_min, tolerance, max_refinements, res);
  scale_result(res, n, diff);
}

// exp_sinh<double>::integrate(f, a, b, ...): one limit finite, the other
// infinite; f(x, out).
void exp_sinh_range(Tables& tab, Scratch& s, Node f, double a, double b,
                    size_t n, double tolerance, size_t max_refinements,
                    Result& res) {
  if (std::isfinite(a) && b >= kMax) {
    if (a == 0) return exp_sinh(tab, s, f, n, tolerance, max_refinements, res);
    return exp_sinh(
        tab, s, [&](double t, double* out) { f(t + a, out); }, n, tolerance,
        max_refinements, res);
  }
  if (std::isfinite(b) && a <= -kMax)
    return exp_sinh(
        tab, s, [&](double t, double* out) { f(b - t, out); }, n, tolerance,
        max_refinements, res);
  throw std::logic_error("exp_sinh_range: one limit must be infinite");
}

void GaussKronrod::interval(Node f, double a, double b, size_t n,
                            const std::vector<size_t>& comps,
                            std::vector<double>& r1, std::vector<double>& e,
                            std::vector<double>& l1) {
  const double mean = (b + a) / 2;
  const double scale = (b - a) / 2;
  const auto& x = Rule::abscissa();
  const auto& wk = Rule::weights();
  const auto& wg = Gauss::weights();
  nodes.resize(21 * n);
  // Boost's order: the center, the Gauss nodes (odd i), then the other
  // Kronrod nodes (even i). It decides which error an integrand that
  // rejects at two nodes reports.
  f(scale * 0.0 + mean, nodes.data());
  for (size_t start : {size_t{1}, size_t{2}})
    for (size_t i = start; i < x.size(); i += 2) {
      f(scale * static_cast<double>(x[i]) + mean,
        nodes.data() + (2 * i - 1) * n);
      f(scale * static_cast<double>(-x[i]) + mean, nodes.data() + 2 * i * n);
    }
  r1.resize(comps.size());
  e.resize(comps.size());
  l1.resize(comps.size());
  for (size_t m = 0; m < comps.size(); ++m) {
    const size_t c = comps[m];
    // gauss_order 10 is even: no Gauss node at 0.
    double kronrod = nodes[c] * static_cast<double>(wk[0]);
    double gauss = 0;
    double L1 = std::abs(kronrod);
    for (size_t i = 1; i < x.size(); i += 2) {
      const double fp = nodes[(2 * i - 1) * n + c];
      const double fm = nodes[2 * i * n + c];
      kronrod += (fp + fm) * static_cast<double>(wk[i]);
      L1 += (std::abs(fp) + std::abs(fm)) * static_cast<double>(wk[i]);
      gauss += (fp + fm) * static_cast<double>(wg[i / 2]);
    }
    for (size_t i = 2; i < x.size(); i += 2) {
      const double fp = nodes[(2 * i - 1) * n + c];
      const double fm = nodes[2 * i * n + c];
      kronrod += (fp + fm) * static_cast<double>(wk[i]);
      L1 += (std::abs(fp) + std::abs(fm)) * static_cast<double>(wk[i]);
    }
    r1[m] = kronrod;
    l1[m] = L1;
    e[m] = std::max(std::abs(kronrod - gauss), std::abs(kronrod * kEps * 2));
  }
}

void GaussKronrod::recurse(Node f, double a, double b, unsigned max_levels,
                           double tol, size_t n, size_t depth, Result& res) {
  if (members.size() < depth + 2) {
    members.resize(depth + 2);
    abs_tol.resize(depth + 2);
  }
  const std::vector<size_t>& comps = members[depth];
  std::vector<double> r1, el, l1;
  interval(f, a, b, n, comps, r1, el, l1);
  const double scale = (b - a) / 2;
  std::vector<size_t> split;
  std::vector<double> split_tol;
  for (size_t m = 0; m < comps.size(); ++m) {
    const size_t c = comps[m];
    const double estimate = scale * r1[m];
    const double abs_tol1 = std::abs(estimate * tol);
    double at = abs_tol[depth][m];
    if (at == 0) at = abs_tol1;
    if (max_levels && abs_tol1 < el[m] && at < el[m]) {
      split.push_back(c);
      split_tol.push_back(at / 2);
    } else {
      res.q[c] = estimate;
      res.err[c] = el[m];
      res.l1[c] = l1[m] * scale;
    }
  }
  if (split.empty()) return;
  // Left half, then right half; each half's results are summed, as the
  // scalar rule's estimate, error and L1 are.
  const std::vector<size_t> comps_split = std::move(split);
  const std::vector<double> tol_split = std::move(split_tol);
  const double mid = (a + b) / 2;
  std::vector<double> q(comps_split.size()), er(comps_split.size()),
      ll(comps_split.size());
  for (int half = 0; half < 2; ++half) {
    members[depth + 1] = comps_split;
    abs_tol[depth + 1] = tol_split;
    if (half == 0)
      recurse(f, a, mid, max_levels - 1, tol, n, depth + 1, res);
    else
      recurse(f, mid, b, max_levels - 1, tol, n, depth + 1, res);
    for (size_t m = 0; m < comps_split.size(); ++m) {
      const size_t c = comps_split[m];
      if (half == 0) {
        q[m] = res.q[c];
        er[m] = res.err[c];
        ll[m] = res.l1[c];
      } else {
        res.q[c] = q[m] + res.q[c];
        res.err[c] = er[m] + res.err[c];
        res.l1[c] = ll[m] + res.l1[c];
      }
    }
  }
}

void GaussKronrod::integrate(Node f, double a, double b, unsigned max_depth,
                             double tol, size_t n, Result& res) {
  res.reset(n);
  members.assign(1, std::vector<size_t>(n));
  abs_tol.assign(1, std::vector<double>(n, 0.0));
  for (size_t c = 0; c < n; ++c) members[0][c] = c;
  auto mapped = [&](auto&& u) {
    recurse(u, -1.0, 1.0, max_depth, tol, n, 0, res);
  };
  if (a <= -kMax && b >= kMax) {
    mapped([&](double t, double* out) {
      const double t_sq = t * t;
      const double inv = 1 / (1 - t_sq);
      const double w = (1 + t_sq) * inv * inv;
      const double arg = t * inv;
      f(arg, out);
      for (size_t c = 0; c < n; ++c) out[c] = out[c] * w;
    });
    return;
  }
  if (std::isfinite(a) && b >= kMax) {
    mapped([&](double t, double* out) {
      const double z = 1 / (t + 1);
      const double arg = 2 * z + a - 1;
      f(arg, out);
      for (size_t c = 0; c < n; ++c) out[c] = out[c] * z * z;
    });
    for (size_t c = 0; c < n; ++c) {
      res.q[c] *= 2;
      res.l1[c] *= 2;
    }
    return;
  }
  if (std::isfinite(b) && a <= -kMax) {
    mapped([&](double t, double* out) {
      const double z = 1 / (t + 1);
      const double arg = 2 * z - 1;
      f(b - arg, out);
      for (size_t c = 0; c < n; ++c) out[c] = out[c] * z * z;
    });
    for (size_t c = 0; c < n; ++c) {
      res.q[c] *= 2;
      res.l1[c] *= 2;
    }
    return;
  }
  recurse(f, a, b, max_depth, tol, n, 0, res);
}

}  // namespace vec
}  // namespace quad
}  // namespace stanli
