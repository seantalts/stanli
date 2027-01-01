// Vector-valued forms of the four quadrature rules behind Stan Math's
// integrate_1d family: Boost's tanh_sinh, exp_sinh, sinh_sinh and
// gauss_kronrod<double, 21>. Stan Math differentiates an integral by
// running the scalar rule once per parameter, on d f / d theta_j. These
// forms run all n components in one pass: each node is evaluated once, for
// every component, and each component makes the decisions of the scalar
// rule on its own values (when it stops, how far it trusts the tails, when
// it gives up, where Gauss-Kronrod bisects). A component that has stopped
// takes no further part; a node is evaluated when some component that is
// still running needs it. So each component's estimate, error and L1 norm
// are those of the scalar rule run on that component, and a component fails
// where the scalar rule raises. The double-exponential node tables are built
// from public sinh/cosh/tanh/exp formulas (make_de_rows, in
// quadrature_vector.cpp) matching Boost's tanh_sinh, exp_sinh, and sinh_sinh
// grids without accessing Boost private members.
//
// One more rule keeps the errors that Stan Math reports: Stan Math
// integrates the value and then each partial in turn and stops at the first
// raise, so when component c raises, the components after c stop too.
#ifndef STANLI_KERNELS_QUADRATURE_VECTOR_HPP
#define STANLI_KERNELS_QUADRATURE_VECTOR_HPP

#include <boost/math/constants/constants.hpp>
#include <boost/math/policies/error_handling.hpp>
#include <boost/math/policies/policy.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace stanli {
namespace quad {
namespace vec {

// A failure that Boost's scalar rule raises on one component. replay()
// raises it through the same policy, so with the same exception type and
// message.
struct Raise {
  enum Kind : uint8_t { None, Evaluation, Domain };
  Kind kind = None;
  const char* function = nullptr;
  const char* message = nullptr;
  double value = 0.0;
  explicit operator bool() const { return kind != None; }
  [[noreturn]] void replay() const {
    const boost::math::policies::policy<> pol;
    if (kind == Domain)
      boost::math::policies::raise_domain_error(function, message, value, pol);
    else
      boost::math::policies::raise_evaluation_error(function, message, value,
                                                    pol);
    throw std::logic_error("quadrature: raise did not throw");
  }
};

// Per-component results of one rule on one interval.
struct Result {
  std::vector<double> q, err, l1;
  std::vector<Raise> raise;
  void reset(size_t n) {
    q.assign(n, 0.0);
    err.assign(n, 0.0);
    l1.assign(n, 0.0);
    raise.assign(n, Raise{});
  }
};

// Node values: one row of n doubles per stored node, found by key. A slot
// index stays valid when the cache grows; a pointer does not.
struct NodeCache {
  static constexpr size_t npos = ~size_t{0};
  size_t n = 0;
  std::vector<double> values;
  std::vector<uint64_t> keys;
  uint64_t last_key = ~uint64_t{0};
  size_t last_slot = npos;
  void reset(size_t width) {
    n = width;
    values.clear();
    keys.clear();
    last_key = ~uint64_t{0};
    last_slot = npos;
  }
  size_t find(uint64_t key) {
    if (key == last_key) return last_slot;
    for (size_t i = 0; i < keys.size(); ++i)
      if (keys[i] == key) {
        last_key = key;
        last_slot = i;
        return i;
      }
    return npos;
  }
  size_t insert(uint64_t key) {
    keys.push_back(key);
    values.resize(keys.size() * n);
    last_key = key;
    last_slot = keys.size() - 1;
    return last_slot;
  }
  double* at(size_t slot) { return values.data() + slot * n; }
};

inline constexpr double kHalfPi = boost::math::constants::half_pi<double>();
inline constexpr double kEps = std::numeric_limits<double>::epsilon();
inline constexpr double kMin = std::numeric_limits<double>::min();
inline constexpr double kMax = std::numeric_limits<double>::max();
// Boost's double tables hold eight rows; a smaller max_refinements is
// raised to the seven that they reach.
inline constexpr size_t kLiteralRows = 8;

inline size_t effective_refinements(size_t mr) {
  return std::max(mr, kLiteralRows - 1);
}

// Node tables for the three double-exponential rules, built lazily once per
// process from public hyperbolic formulas matching Boost's double grids
// (tanh_sinh, exp_sinh, sinh_sinh) without depending on Boost's private detail
// members. DeRows holds one lazily populated table per rule for rows 0 to
// `rows - 1` and is shared across workspaces.
enum class DeRule { TanhSinh, ExpSinh, SinhSinh };
class DeRows;
std::shared_ptr<DeRows> make_de_rows(size_t rows);
const std::vector<double>& de_row(const DeRows& rows, DeRule rule, size_t k,
                                  bool weights);

struct Tables {
  std::shared_ptr<DeRows> rows;
  size_t capacity = 0;
  // A rule calls this before it reads a row, with its effective refinement
  // limit. The tables are rebuilt only here, so a row that a rule holds stays
  // valid until the rule returns.
  void reserve(size_t max_refinements) {
    const size_t need = std::max<size_t>(max_refinements, 4) + 2;
    if (rows && need <= capacity) return;
    capacity = std::max(need, size_t{17});
    rows = make_de_rows(capacity);
  }
  const std::vector<double>& ts_row(size_t k, bool weights) const {
    return de_row(*rows, DeRule::TanhSinh, k, weights);
  }
  const std::vector<double>& es_row(size_t k, bool weights) const {
    return de_row(*rows, DeRule::ExpSinh, k, weights);
  }
  const std::vector<double>& ss_row(size_t k, bool weights) const {
    return de_row(*rows, DeRule::SinhSinh, k, weights);
  }
};

// Scratch that a rule reuses across calls.
struct Scratch {
  NodeCache cache;
  std::vector<double> a, b, c;  // node rows
  // Per-component state.
  std::vector<double> I0, I1, L0, L1, err, sum, absum, endpoint, yp, ym;
  std::vector<size_t> lpos, rpos, lidx, ridx, first, lo, hi;
  std::vector<unsigned> thrash;
  std::vector<uint8_t> live, flag_l, flag_r, seen;
  void size(size_t n) {
    // A component count comes from a parameter count. The bound also tells
    // GCC that assign() below cannot overflow (-Wstringop-overflow). It is
    // written without a shift: size_t is 32 bits on wasm32, where
    // size_t{1} << 32 is undefined and clang compiles this function, and
    // every rule that calls it, to a trap.
    if (n > std::numeric_limits<uint32_t>::max())
      throw std::length_error("quadrature: too many components");
    for (auto* v :
         {&I0, &I1, &L0, &L1, &err, &sum, &absum, &endpoint, &yp, &ym})
      v->assign(n, 0.0);
    for (auto* v : {&lpos, &rpos, &lidx, &ridx, &first, &lo, &hi})
      v->assign(n, 0);
    thrash.assign(n, 0);
    for (auto* v : {&live, &flag_l, &flag_r, &seen}) v->assign(n, 0);
  }
};

// Component c raises. Stan Math integrates the value and then each partial
// in turn, and stops at the first raise, so the components after c can no
// longer change what the caller reports. They stop too, and the rule calls
// the integrand only for the nodes that Stan Math would still reach.
inline void raise_component(Result& res, Scratch& s, size_t c, size_t n,
                            const Raise& r) {
  res.raise[c] = r;
  for (size_t k = c; k < n; ++k) s.live[k] = 0;
}

inline bool any_live(const Scratch& s, size_t n) {
  for (size_t c = 0; c < n; ++c)
    if (s.live[c]) return true;
  return false;
}

// sum += (a + b) w and absum += (|a| + |b|) w, for n components; the
// arrays do not overlap.
inline void accumulate2(double* __restrict sum, double* __restrict absum,
                        const double* __restrict a, const double* __restrict b,
                        double w, size_t n) {
  for (size_t c = 0; c < n; ++c) {
    sum[c] += (a[c] + b[c]) * w;
    absum[c] += (std::abs(a[c]) + std::abs(b[c])) * w;
  }
}
inline void accumulate1(double* __restrict sum, double* __restrict absum,
                        const double* __restrict a, double w, size_t n) {
  for (size_t c = 0; c < n; ++c) {
    sum[c] += a[c] * w;
    absum[c] += std::abs(a[c]) * w;
  }
}

inline uint64_t node_key(size_t row, size_t index, unsigned form) {
  return (static_cast<uint64_t>(row) << 40) |
         (static_cast<uint64_t>(index) << 2) | form;
}

// A reference to the integrand, which the caller keeps alive for the call.
// The rules take the integrand through it rather than as a template
// parameter, so quadrature_vector.cpp compiles each rule once. As template
// parameters, every integrand lambda of the kernel (each method, piece and
// activity mask) made its own copy of each rule: about 160 copies of
// tanh_sinh alone, and most of the kernel's compile time. A node costs one
// run of the integrand program, so the indirect call is noise beside it.
template <class Signature>
class FnRef;
template <class R, class... Args>
class FnRef<R(Args...)> {
 public:
  template <class F, class = std::enable_if_t<
                         !std::is_same_v<std::decay_t<F>, FnRef> &&
                         std::is_invocable_r_v<R, const F&, Args...>>>
  FnRef(const F& f)  // NOLINT(google-explicit-constructor)
      : object_(static_cast<const void*>(&f)), call_(&call<F>) {}
  R operator()(Args... args) const { return call_(object_, args...); }

 private:
  template <class F>
  static R call(const void* object, Args... args) {
    return (*static_cast<const F*>(object))(args...);
  }
  const void* object_;
  R (*call_)(const void*, Args...);
};
// f(x, out) writes the n components at x; f(x, xc, out) also takes xc, the
// distance from x to the nearer limit (tanh_sinh's two-argument form).
using Node = FnRef<void(double, double*)>;
using NodeXc = FnRef<void(double, double, double*)>;

// boost::math::quadrature::detail::tanh_sinh_detail::integrate, for n
// components. g(z, zc, out) evaluates the mapped integrand on [-1, 1].
void tanh_sinh(Tables& tab, Scratch& s, NodeXc g, size_t n,
               double left_min_complement, double right_min_complement,
               double tolerance, size_t max_refinements, Result& res);
// boost::math::quadrature::detail::exp_sinh_detail::integrate on (0, inf),
// for n components; g(x, out).
void exp_sinh(Tables& tab, Scratch& s, Node g, size_t n, double tolerance,
              size_t max_refinements, Result& res);
// boost::math::quadrature::detail::sinh_sinh_detail::integrate on the real
// line, for n components; g(x, out).
void sinh_sinh(Tables& tab, Scratch& s, Node g, size_t n, double tolerance,
               size_t max_refinements, Result& res);

// Boost's public entry points over the rules above, as Stan Math calls them.

// tanh_sinh<double>::integrate(f, a, b, ...) with a two-argument f(x, xc,
// out), a < b finite: xc is a - x on the left half and b - x on the right.
void tanh_sinh_xc(Tables& tab, Scratch& s, NodeXc f, double a, double b,
                  size_t n, double tolerance, size_t max_refinements,
                  Result& res);
// tanh_sinh<double>::integrate(f, a, b, ...) with a one-argument f(x, out)
// and a < b. Boost maps a limit at or beyond the largest double to a half
// line or the whole line, so -DBL_MAX and DBL_MAX count as infinite here.
void tanh_sinh_x(Tables& tab, Scratch& s, Node f, double a, double b, size_t n,
                 double tolerance, size_t max_refinements, Result& res);
// exp_sinh<double>::integrate(f, a, b, ...): one limit finite, the other
// infinite; f(x, out).
void exp_sinh_range(Tables& tab, Scratch& s, Node f, double a, double b,
                    size_t n, double tolerance, size_t max_refinements,
                    Result& res);

// boost::math::quadrature::gauss_kronrod<double, 21>: the recursive
// bisection of recursive_adaptive_integrate, for n components. A component
// bisects where the scalar rule would; an interval is evaluated when some
// component bisects into it.
struct GaussKronrod {
  struct DepthScratch {
    std::vector<double> r1, el, l1, split_tol, q, er, ll;
    std::vector<size_t> split;
  };
  std::vector<double> nodes;  // 21 rows of n
  std::vector<std::vector<size_t>> members;
  std::vector<std::vector<double>> abs_tol;
  std::vector<DepthScratch> frames;

  // gauss_kronrod<double, 21>::integrate(f, a, b, max_depth, tol, ...) for
  // a <= b; f(x, out).
  void integrate(Node f, double a, double b, unsigned max_depth, double tol,
                 size_t n, Result& res);

 private:
  // The rule on [-1, 1] mapped to [a, b]: r1, error_local and the unscaled
  // L1 for each component of `comps`.
  void interval(Node f, double a, double b, size_t n,
                const std::vector<size_t>& comps, std::vector<double>& r1,
                std::vector<double>& e, std::vector<double>& l1);
  // recursive_adaptive_integrate for the components `comps` (each with its
  // own abs_tol); writes estimate, error and L1 into q, err and l1.
  void recurse(Node f, double a, double b, unsigned max_levels, double tol,
               size_t n, size_t depth, Result& res);
};

}  // namespace vec
}  // namespace quad
}  // namespace stanli

#endif  // STANLI_KERNELS_QUADRATURE_VECTOR_HPP
