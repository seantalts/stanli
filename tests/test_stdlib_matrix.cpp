// The matrix-argument densities (runtime/stdlib/matrix and the kernels that
// remain) against Stan Math, through the whole pipeline: the fixture
// stdlib_matrix_densities.stan (tests/gen_stdlib_matrix_fixture.py) lowered
// with data that picks the family, which arguments are parameters, and
// propto. For every activity mask and both normalizations, at several
// shapes, the log density and its gradient must agree with Stan Math called
// with the same var and double arguments; and for arguments that Stan Math
// rejects, the error class (std::domain_error or std::invalid_argument) and
// the message must be the same.
// stdlib_matrix_overloads_<density>.stan do the same for the other overloads
// of the multivariate densities, stdlib_matrix_ported.stan for categorical,
// the ordered densities and dirichlet, and stdlib_runtime_counts.stan checks
// the discrete densities on counts that are known only as the program runs.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/rejection.hpp>
#include <stanli/rng_draw.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <memory>
#include <unordered_map>
#include <vector>

namespace {

using stan::math::var;
using MatD = Eigen::MatrixXd;
using VecD = Eigen::VectorXd;
using MatV = Eigen::Matrix<var, Eigen::Dynamic, Eigen::Dynamic>;
using VecV = Eigen::Matrix<var, Eigen::Dynamic, 1>;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// The fixture's families, in tests/gen_stdlib_matrix_fixture.py's order.
enum Family {
  kWishart = 1,
  kInvWishart,
  kWishartChol,
  kInvWishartChol,
  kLkjCorr,
  kLkjCorrChol,
  kMultiGp,
  kMultiGpChol,
  kMultiStudentT,
  kMultiStudentTChol,
  kLkjCov,
  kMultiNormalPrec,
  kMultinomial,
  kMultinomialLogit,
  kDirichletMultinomial,
  kMultiNormal,
  kMultiNormalChol,
  kCategorical,
  kCategoricalLogit,
  kOrderedLogistic,
  kOrderedProbit,
  kOrderedProbitScalar,  // ordered_probit(array[] int | real, array[] vector)
  kDirichlet,            // (vector | vector)
  kDirichletArrays,      // (array[] vector | array[] vector)
  kDirichletArrayTheta,  // (array[] vector | vector)
  kDirichletArrayAlpha,  // (vector | array[] vector)
  kDirichletRows,        // (array[] row_vector | row_vector)
};
bool is_dirichlet(int family) {
  return family >= kDirichlet && family <= kDirichletRows;
}
constexpr int kSlots = 4;

// The other overloads of kMultiStudentT, kMultiStudentTChol,
// kMultiNormalPrec, kMultiNormal and kMultiNormalChol, numbered after the
// families above in gen_stdlib_matrix_fixture.py's order: for each family, y's
// type, then mu's, over kMvTypes, skipping (V, V). V vector, W row vector, Y
// array of vectors, Z array of row vectors.
constexpr int kFirstOverload = kDirichletRows + 1;
constexpr char kMvTypes[] = "VWYZ";
constexpr int kOverloadsPerFamily = 15;

int mv_type_index(char t) { return (int)(std::string_view(kMvTypes).find(t)); }
constexpr int kBases[] = {kMultiStudentT, kMultiStudentTChol, kMultiNormalPrec,
                          kMultiNormal, kMultiNormalChol};
int overload_family(int base, char ty, char tmu) {
  const int b = (int)(std::find(std::begin(kBases), std::end(kBases), base) -
                      std::begin(kBases));
  return kFirstOverload + kOverloadsPerFamily * b + mv_type_index(ty) * 4 +
         mv_type_index(tmu) - 1;
}
int base_family(int family) {
  if (family < kFirstOverload) return family;
  return kBases[(family - kFirstOverload) / kOverloadsPerFamily];
}

struct Arg {
  // M matrix, V vector, R real, A int array; and for the overloads, W a row
  // vector (held in v), Y an array of vectors and Z an array of row vectors
  // (one per column of m).
  char type = 'R';
  MatD m;
  VecD v;
  double r = 0;
  std::vector<int> a;
};
Arg A(std::vector<int> v) {
  Arg a;
  a.type = 'A';
  a.a = std::move(v);
  return a;
}
Arg M(MatD m) {
  Arg a;
  a.type = 'M';
  a.m = std::move(m);
  return a;
}
Arg V(VecD v) {
  Arg a;
  a.type = 'V';
  a.v = std::move(v);
  return a;
}
Arg R(double r) {
  Arg a;
  a.type = 'R';
  a.r = r;
  return a;
}
Arg W(VecD v) {
  Arg a = V(std::move(v));
  a.type = 'W';
  return a;
}
Arg Y(MatD m) {
  Arg a = M(std::move(m));
  a.type = 'Y';
  return a;
}
Arg Z(MatD m) {
  Arg a = M(std::move(m));
  a.type = 'Z';
  return a;
}
// The fixture slot that holds an argument: M for a matrix or an array, V
// for a vector or a row vector, R for a real.
char slot_type(char type) {
  if (type == 'Y' || type == 'Z') return 'M';
  if (type == 'W') return 'V';
  return type;
}

struct Outcome {
  int status = 0;  // 0 value, 1 domain_error, 2 invalid_argument, 3 other
  std::string message;
  double lp = 0;
  std::vector<double> grad;  // over the fixture's parameters
};

// --------------------------------------------------------------- the data

std::string number(double x) {
  if (std::isnan(x)) return "\"NaN\"";
  if (std::isinf(x)) return x > 0 ? "\"Inf\"" : "\"-Inf\"";
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}

std::string matrix_json(const MatD& m) {
  std::string s = "[";
  for (Eigen::Index i = 0; i < m.rows(); ++i) {
    s += i ? ",[" : "[";
    for (Eigen::Index j = 0; j < m.cols(); ++j)
      s += (j ? "," : "") + number(m(i, j));
    s += "]";
  }
  return s + "]";
}

std::string vector_json(const VecD& v) {
  std::string s = "[";
  for (Eigen::Index i = 0; i < v.size(); ++i)
    s += (i ? "," : "") + number(v(i));
  return s + "]";
}

std::string int_array_json(const std::vector<int>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i)
    s += (i ? "," : "") + std::to_string(v[i]);
  return s + "]";
}

std::string data_json(int family, const std::vector<Arg>& args, int mask,
                      bool propto) {
  std::string s = "{\"family\":" + std::to_string(family) +
                  ",\"mask\":" + std::to_string(mask) +
                  ",\"propto\":" + (propto ? "1" : "0");
  const std::vector<int> a1 =
      (!args.empty() && args[0].type == 'A') ? args[0].a : std::vector<int>{};
  s += ",\"A1\":" + std::to_string(a1.size()) +
       ",\"a1_d\":" + int_array_json(a1);
  for (int k = 0; k < kSlots; ++k) {
    const std::string n = std::to_string(k + 1);
    const bool has = k < (int)args.size();
    const Arg a = has ? args[(size_t)k] : Arg{};
    const MatD m = slot_type(a.type) == 'M' ? a.m : MatD(0, 0);
    const VecD v = slot_type(a.type) == 'V' ? a.v : VecD(0);
    s += ",\"R" + n + "\":" + std::to_string(m.rows());
    s += ",\"C" + n + "\":" + std::to_string(m.cols());
    s += ",\"N" + n + "\":" + std::to_string(v.size());
    s += ",\"m" + n + "_d\":" + matrix_json(m);
    s += ",\"v" + n + "_d\":" + vector_json(v);
    s += ",\"r" + n + "_d\":" + number(a.type == 'R' ? a.r : 0.0);
  }
  return s + "}";
}

// The fixture's unconstrained point: slot by slot, its matrix (column
// major), vector and real parameters.
std::vector<double> point(const std::vector<Arg>& args) {
  std::vector<double> q;
  for (int k = 0; k < kSlots; ++k) {
    const bool has = k < (int)args.size();
    const Arg a = has ? args[(size_t)k] : Arg{};
    if (slot_type(a.type) == 'M')
      for (Eigen::Index i = 0; i < a.m.size(); ++i) q.push_back(a.m.data()[i]);
    if (slot_type(a.type) == 'V')
      for (Eigen::Index i = 0; i < a.v.size(); ++i) q.push_back(a.v(i));
    q.push_back(a.type == 'R' ? a.r : 0.0);
  }
  return q;
}

// How many values argument a has in point().
int64_t values(const Arg& a) {
  const char t = slot_type(a.type);
  return t == 'M' ? a.m.size() : t == 'V' ? a.v.size() : 1;
}

// Where argument k's values sit in point().
int64_t offset(const std::vector<Arg>& args, int k) {
  int64_t at = 0;
  for (int j = 0; j < k; ++j) {
    const Arg& a = args[(size_t)j];
    const char t = slot_type(a.type);
    at += (t == 'M' || t == 'V' ? values(a) : 0) + 1;
  }
  return at;
}

// One fixture per density for the overloads: each case lowers the whole
// file, so a smaller file makes every case faster.
const std::string& fixture_mir(int family) {
  static const std::string densities =
      slurp("tests/fixtures/stdlib_matrix_densities.mir");
  static const std::string ported =
      slurp("tests/fixtures/stdlib_matrix_ported.mir");
  static const std::string overloads[] = {
      slurp("tests/fixtures/stdlib_matrix_overloads_multi_student_t.mir"),
      slurp("tests/fixtures/"
            "stdlib_matrix_overloads_multi_student_t_cholesky.mir"),
      slurp("tests/fixtures/stdlib_matrix_overloads_multi_normal_prec.mir"),
      slurp("tests/fixtures/stdlib_matrix_overloads_multi_normal.mir"),
      slurp("tests/fixtures/stdlib_matrix_overloads_multi_normal_cholesky.mir"),
  };
  if (family < kCategorical) return densities;
  if (family < kFirstOverload) return ported;
  return overloads[(family - kFirstOverload) / kOverloadsPerFamily];
}

int fixture_id(int family) {
  if (family < kCategorical) return 0;
  if (family < kFirstOverload) return 1;
  return 2 + (family - kFirstOverload) / kOverloadsPerFamily;
}

std::string executor_cache_key(int family, const std::vector<Arg>& args,
                               int mask, bool propto) {
  const bool has_int_first = !args.empty() && args[0].type == 'A';
  auto is_active = [&](size_t k) {
    if (has_int_first) return k > 0 && (((mask >> (k - 1)) & 1) != 0);
    return ((mask >> k) & 1) != 0;
  };
  std::string s = std::to_string(fixture_id(family)) + "|" +
                  std::to_string(family) + "|" + std::to_string(mask) + "|" +
                  (propto ? "1" : "0");
  const std::vector<int> a1 = has_int_first ? args[0].a : std::vector<int>{};
  s += "|A=" + int_array_json(a1);
  for (int k = 0; k < kSlots; ++k) {
    const bool has = k < (int)args.size();
    const Arg a = has ? args[(size_t)k] : Arg{};
    const char st = slot_type(a.type);
    const MatD m = st == 'M' ? a.m : MatD(0, 0);
    const VecD v = st == 'V' ? a.v : VecD(0);
    s += "|" + std::to_string(m.rows()) + "x" + std::to_string(m.cols()) + ":" +
         std::to_string(v.size());
    if (has && !is_active((size_t)k)) {
      if (st == 'M') s += ":M=" + matrix_json(m);
      if (st == 'V') s += ":V=" + vector_json(v);
      if (a.type == 'R') s += ":R=" + number(a.r);
    }
  }
  return s;
}

Outcome run_stanli(int family, const std::vector<Arg>& args, int mask,
                   bool propto) {
  static std::unordered_map<std::string, std::unique_ptr<stanli::Executor>>
      exec_cache;
  Outcome out;
  try {
    const std::string key = executor_cache_key(family, args, mask, propto);
    auto it = exec_cache.find(key);
    if (it == exec_cache.end()) {
      stanli::CompiledModel cm = stanli::compile_model(
          fixture_mir(family),
          stanli::DataMap::from_json(data_json(family, args, mask, propto)));
      auto ex_ptr = std::make_unique<stanli::Executor>(std::move(cm.program));
      it = exec_cache.emplace(key, std::move(ex_ptr)).first;
    }
    stanli::Executor& ex = *it->second;
    const std::vector<double> q = point(args);
    if (ex.n_params() != (int64_t)q.size())
      throw std::logic_error(
          "the fixture has " + std::to_string(ex.n_params()) +
          " parameters, the test " + std::to_string(q.size()));
    std::copy(q.begin(), q.end(), ex.params_data());
    out.grad.assign(q.size(), 0.0);
    out.lp = ex.gradient(out.grad.data());
  } catch (const std::domain_error& e) {
    out.status = 1;
    out.message = e.what();
  } catch (const std::invalid_argument& e) {
    out.status = 2;
    out.message = e.what();
  } catch (const std::exception& e) {
    out.status = 3;
    out.message = e.what();
  }
  return out;
}

// ------------------------------------------------------------ the oracle

// The binders below call f with argument a bound as var (active) or
// double, collecting the vars in `vars` in storage order. Each instantiates
// f only for the types that it can pass.
template <typename F>
void bind_real(const Arg& a, bool active, std::vector<var>* vars, F&& f) {
  if (!active) return f(a.r);
  var x = a.r;
  vars->push_back(x);
  f(x);
}
template <typename F>
void bind_vector(const VecD& v, bool active, std::vector<var>* vars, F&& f) {
  if (!active) return f(v);
  VecV x(v.size());
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    x(i) = v(i);
    vars->push_back(x(i));
  }
  f(x);
}
template <typename F>
void bind_matrix(const Arg& a, bool active, std::vector<var>* vars, F&& f) {
  if (!active) return f(a.m);
  MatV x(a.m.rows(), a.m.cols());
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    x.data()[i] = a.m.data()[i];
    vars->push_back(x.data()[i]);
  }
  f(x);
}
// y or mu of a multivariate density: V and W as a column vector, Y and Z
// as a std::vector of column vectors, one per column of a.m. Stan Math
// reads a row vector through the same vector_seq_view as a column vector,
// so a row-vector overload is compared with the column-vector call.
template <typename F>
void bind_mv(const Arg& a, bool active, std::vector<var>* vars, F&& f) {
  if (a.type == 'V' || a.type == 'W') return bind_vector(a.v, active, vars, f);
  if (!active) {
    std::vector<VecD> xs;
    for (Eigen::Index j = 0; j < a.m.cols(); ++j) xs.push_back(a.m.col(j));
    return f(xs);
  }
  std::vector<VecV> xs;
  for (Eigen::Index j = 0; j < a.m.cols(); ++j) {
    VecV x(a.m.rows());
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      x(i) = a.m(i, j);
      vars->push_back(x(i));
    }
    xs.push_back(x);
  }
  f(xs);
}
template <typename F>
void bind(const Arg& a, bool active, std::vector<var>* vars, F&& f) {
  if (a.type == 'A') return f(a.a);
  if (a.type == 'R') return bind_real(a, active, vars, f);
  if (a.type == 'V') return bind_vector(a.v, active, vars, f);
  bind_matrix(a, active, vars, f);
}

template <typename T>
struct is_std_vector : std::false_type {};
template <typename T>
struct is_std_vector<std::vector<T>> : std::true_type {};

// The argument types of a signature: M matrix, V vector, R real, A int
// array, Y array of vectors.
template <typename T>
constexpr char kind() {
  using U = std::decay_t<T>;
  if constexpr (std::is_same_v<U, std::vector<int>>)
    return 'A';
  else if constexpr (is_std_vector<U>::value)
    return 'Y';
  else if constexpr (std::is_arithmetic_v<U> || std::is_same_v<U, var>)
    return 'R';
  else if constexpr (U::ColsAtCompileTime == 1)
    return 'V';
  else
    return 'M';
}

template <bool P, typename... T>
var call(int family, const T&... x) {
  namespace sm = stan::math;
  constexpr char sig[] = {kind<T>()..., 0};
  const std::string types = sig;
  [[maybe_unused]] const auto t = std::forward_as_tuple(x...);
  if constexpr (sizeof...(T) == 2) {
    const auto& [a, b] = t;
    using A = decltype(a);
    using B = decltype(b);
    if constexpr (kind<A>() == 'A' && kind<B>() == 'V') {
      if (family == kMultinomial) return sm::multinomial_lpmf<P>(a, b);
      if (family == kMultinomialLogit)
        return sm::multinomial_logit_lpmf<P>(a, b);
      if (family == kDirichletMultinomial)
        return sm::dirichlet_multinomial_lpmf<P>(a, b);
      if (family == kCategorical) return sm::categorical_lpmf<P>(a, b);
      if (family == kCategoricalLogit)
        return sm::categorical_logit_lpmf<P>(a, b);
    }
    // A row vector or an array of them binds as a column vector or an
    // array of column vectors (bind_mv).
    if constexpr ((kind<A>() == 'V' || kind<A>() == 'Y') &&
                  (kind<B>() == 'V' || kind<B>() == 'Y')) {
      if (is_dirichlet(family)) return sm::dirichlet_lpdf<P>(a, b);
    }
    if constexpr (kind<A>() == 'M' && kind<B>() == 'R') {
      if (family == kLkjCorr) return sm::lkj_corr_lpdf<P>(a, b);
      if (family == kLkjCorrChol) return sm::lkj_corr_cholesky_lpdf<P>(a, b);
    }
  }
  if constexpr (sizeof...(T) == 3) {
    const auto& [a, b, c] = t;
    using A = decltype(a);
    using B = decltype(b);
    using C = decltype(c);
    if constexpr (kind<A>() == 'M' && kind<B>() == 'R' && kind<C>() == 'M') {
      if (family == kWishart) return sm::wishart_lpdf<P>(a, b, c);
      if (family == kInvWishart) return sm::inv_wishart_lpdf<P>(a, b, c);
      if (family == kWishartChol) return sm::wishart_cholesky_lpdf<P>(a, b, c);
      if (family == kInvWishartChol)
        return sm::inv_wishart_cholesky_lpdf<P>(a, b, c);
    }
    if constexpr (kind<A>() == 'V' && kind<B>() == 'V' && kind<C>() == 'M') {
      if (family == kMultiNormalPrec)
        return sm::multi_normal_prec_lpdf<P>(a, b, c);
      if (family == kMultiNormal) return sm::multi_normal_lpdf<P>(a, b, c);
      if (family == kMultiNormalChol)
        return sm::multi_normal_cholesky_lpdf<P>(a, b, c);
    }
    if constexpr (kind<A>() == 'M' && kind<B>() == 'M' && kind<C>() == 'V') {
      if (family == kMultiGp) return sm::multi_gp_lpdf<P>(a, b, c);
      if (family == kMultiGpChol) return sm::multi_gp_cholesky_lpdf<P>(a, b, c);
    }
    if constexpr (kind<A>() == 'A' && kind<B>() == 'V' && kind<C>() == 'Y') {
      if (family == kOrderedLogistic)
        return sm::ordered_logistic_lpmf<P>(a, b, c);
      if (family == kOrderedProbit) return sm::ordered_probit_lpmf<P>(a, b, c);
    }
    if constexpr (kind<A>() == 'A' && kind<B>() == 'R' && kind<C>() == 'Y') {
      if (family == kOrderedProbitScalar)
        return sm::ordered_probit_lpmf<P>(a, b, c);
    }
  }
  if constexpr (sizeof...(T) == 4) {
    const auto& [a, b, c, d] = t;
    using A = decltype(a);
    using B = decltype(b);
    using C = decltype(c);
    using D = decltype(d);
    if constexpr (kind<A>() == 'V' && kind<B>() == 'R' && kind<C>() == 'V' &&
                  kind<D>() == 'M') {
      if (family == kMultiStudentT)
        return sm::multi_student_t_lpdf<P>(a, b, c, d);
      if (family == kMultiStudentTChol)
        return sm::multi_student_t_cholesky_lpdf<P>(a, b, c, d);
    }
    if constexpr (kind<A>() == 'M' && kind<B>() == 'V' && kind<C>() == 'V' &&
                  kind<D>() == 'R') {
      if (family == kLkjCov) return sm::lkj_cov_lpdf<P>(a, b, c, d);
    }
  }
  throw std::logic_error("no family " + std::to_string(family) + " of (" +
                         types + ")");
}

// The overloads' Stan Math calls.
template <bool P, typename T1, typename T2, typename T3>
var mv_call(int base, const T1& y, const T2& mu, const T3& sigma) {
  if (base == kMultiNormal)
    return stan::math::multi_normal_lpdf<P>(y, mu, sigma);
  if (base == kMultiNormalChol)
    return stan::math::multi_normal_cholesky_lpdf<P>(y, mu, sigma);
  return stan::math::multi_normal_prec_lpdf<P>(y, mu, sigma);
}
// Families whose overloads take (y, mu, matrix), without nu.
bool three_argument(int base) {
  return base == kMultiNormalPrec || base == kMultiNormal ||
         base == kMultiNormalChol;
}
template <bool P, typename T1, typename T2, typename T3, typename T4>
var mv_call(int base, const T1& y, const T2& nu, const T3& mu,
            const T4& sigma) {
  if (base == kMultiStudentT)
    return stan::math::multi_student_t_lpdf<P>(y, nu, mu, sigma);
  return stan::math::multi_student_t_cholesky_lpdf<P>(y, nu, mu, sigma);
}

Outcome run_stan_math(int family, const std::vector<Arg>& args, int mask,
                      bool propto) {
  Outcome out;
  out.grad.assign(point(args).size(), 0.0);
  std::vector<var> vars;
  try {
    var lp;
    const auto finish = [&](const auto&... x) {
      lp = propto ? call<true>(family, x...) : call<false>(family, x...);
    };
    const auto a = [&](int k) -> const Arg& { return args[(size_t)k]; };
    const bool has_int_first = !args.empty() && args[0].type == 'A';
    const auto on = [&](int k) {
      if (has_int_first) return k > 0 && (((mask >> (k - 1)) & 1) != 0);
      return ((mask >> k) & 1) != 0;
    };
    if (family >= kFirstOverload) {
      const int base = base_family(family);
      const auto mv = [&](const auto&... x) {
        lp = propto ? mv_call<true>(base, x...) : mv_call<false>(base, x...);
      };
      if (three_argument(base)) {
        bind_mv(a(0), on(0), &vars, [&](const auto& y) {
          bind_mv(a(1), on(1), &vars, [&](const auto& mu) {
            bind_matrix(a(2), on(2), &vars,
                        [&](const auto& sigma) { mv(y, mu, sigma); });
          });
        });
      } else {
        bind_mv(a(0), on(0), &vars, [&](const auto& y) {
          bind_real(a(1), on(1), &vars, [&](const auto& nu) {
            bind_mv(a(2), on(2), &vars, [&](const auto& mu) {
              bind_matrix(a(3), on(3), &vars,
                          [&](const auto& sigma) { mv(y, nu, mu, sigma); });
            });
          });
        });
      }
    } else if (is_dirichlet(family)) {
      // The families below bind each argument by its own type. bind() would
      // instantiate every lambda for every type that it can produce, and
      // adding arrays of vectors to it doubled this file's object size.
      bind_mv(a(0), on(0), &vars, [&](const auto& theta) {
        bind_mv(a(1), on(1), &vars,
                [&](const auto& alpha) { finish(theta, alpha); });
      });
    } else if (family == kCategorical || family == kCategoricalLogit) {
      bind_vector(a(1).v, on(1), &vars,
                  [&](const auto& beta) { finish(a(0).a, beta); });
    } else if (family == kOrderedLogistic || family == kOrderedProbit ||
               family == kOrderedProbitScalar) {
      const auto with_cuts = [&](const auto& location) {
        bind_mv(a(2), on(2), &vars,
                [&](const auto& c) { finish(a(0).a, location, c); });
      };
      if (a(1).type == 'R')
        bind_real(a(1), on(1), &vars, with_cuts);
      else
        bind_vector(a(1).v, on(1), &vars, with_cuts);
    } else if (args.size() == 2) {
      bind(a(0), on(0), &vars, [&](const auto& x0) {
        bind(a(1), on(1), &vars, [&](const auto& x1) { finish(x0, x1); });
      });
    } else if (args.size() == 3) {
      bind(a(0), on(0), &vars, [&](const auto& x0) {
        bind(a(1), on(1), &vars, [&](const auto& x1) {
          bind(a(2), on(2), &vars, [&](const auto& x2) { finish(x0, x1, x2); });
        });
      });
    } else {
      bind(a(0), on(0), &vars, [&](const auto& x0) {
        bind(a(1), on(1), &vars, [&](const auto& x1) {
          bind(a(2), on(2), &vars, [&](const auto& x2) {
            bind(a(3), on(3), &vars,
                 [&](const auto& x3) { finish(x0, x1, x2, x3); });
          });
        });
      });
    }
    out.lp = lp.val();
    lp.grad();
    size_t next = 0;
    for (int k = 0; k < (int)args.size(); ++k) {
      if (!on(k)) continue;
      const int64_t n = values(args[(size_t)k]);
      // Each slot holds its argument's values first (point()).
      const int64_t at = offset(args, k);
      for (int64_t i = 0; i < n; ++i)
        out.grad[(size_t)(at + i)] = vars[next++].adj();
    }
  } catch (const std::domain_error& e) {
    out.status = 1;
    out.message = e.what();
  } catch (const std::invalid_argument& e) {
    out.status = 2;
    out.message = e.what();
  } catch (const std::exception& e) {
    out.status = 3;
    out.message = e.what();
  }
  stan::math::recover_memory();
  return out;
}

// -------------------------------------------------------------- comparing

const char* kNames[] = {"",
                        "wishart",
                        "inv_wishart",
                        "wishart_cholesky",
                        "inv_wishart_cholesky",
                        "lkj_corr",
                        "lkj_corr_cholesky",
                        "multi_gp",
                        "multi_gp_cholesky",
                        "multi_student_t",
                        "multi_student_t_cholesky",
                        "lkj_cov",
                        "multi_normal_prec",
                        "multinomial",
                        "multinomial_logit",
                        "dirichlet_multinomial",
                        "multi_normal",
                        "multi_normal_cholesky",
                        "categorical",
                        "categorical_logit",
                        "ordered_logistic",
                        "ordered_probit",
                        "ordered_probit (real location)",
                        "dirichlet",
                        "dirichlet (arrays)",
                        "dirichlet (array theta)",
                        "dirichlet (array alpha)",
                        "dirichlet (row vectors)"};

int compared = 0;
int propto_lp_diff_checked = 0;
int propto_nonfinite_data_skipped = 0;
int g_shard_index = 0;
int g_shard_count = 1;
int g_case_seq = 0;

// Relative to the largest magnitude among the values compared: the terms
// may add in another order than Stan Math's.
constexpr double kTol = 1e-12;

void compare(const std::string& what, int family, const std::vector<Arg>& args,
             int mask, bool propto) {
  // Keep each {propto=false, propto=true} pair together in the same shard so
  // every shard balances full and propto lp_diff checks evenly.
  if (((g_case_seq++ / 2) % g_shard_count) != g_shard_index) return;
  const std::string at = std::string(kNames[base_family(family)]) + " " + what +
                         " mask " + std::to_string(mask) +
                         (propto ? " propto" : "");
  const Outcome got = run_stanli(family, args, mask, propto);
  const Outcome want = run_stan_math(family, args, mask, propto);
  ++compared;
  if (got.status != want.status || got.message != want.message) {
    ++failures;
    std::printf("FAIL %s: got status %d \"%s\", want status %d \"%s\"\n",
                at.c_str(), got.status, got.message.c_str(), want.status,
                want.message.c_str());
    return;
  }
  if (want.status != 0) return;
  // The scale comes from the finite values: a non-finite value must match
  // exactly, NaN with NaN and an infinity with the same infinity.
  double scale = 1.0;
  for (double x : want.grad)
    if (std::isfinite(x)) scale = std::max(scale, std::fabs(x));
  if (std::isfinite(want.lp)) scale = std::max(scale, std::fabs(want.lp));
  const auto near = [&](double a, double b) {
    if (!std::isfinite(a) || !std::isfinite(b))
      return a == b || (std::isnan(a) && std::isnan(b));
    return std::fabs(a - b) <= kTol * scale;
  };
  const auto nonfinite_match = [](double a, double b) {
    if (std::isfinite(a) && std::isfinite(b)) return true;
    return a == b || (std::isnan(a) && std::isnan(b));
  };
  // For propto=false, require exact lp parity on both engines. For propto=true,
  // always check non-finite lp parity (isfinite/sign/NaN), exact lp when
  // mask==0, and lp(pt1) - lp(pt0) parity across two distinct points when
  // mask!=0; exact gradients are always checked below.
  if (!propto) {
    if (!near(got.lp, want.lp)) {
      ++failures;
      std::printf("FAIL %s: lp got %.17g want %.17g\n", at.c_str(), got.lp,
                  want.lp);
    }
  } else {
    // When a data-only argument contains NaN/Inf (e.g. wishart_cholesky
    // below-diagonal NaN/Inf with only nu active), Stage::Data pruning may
    // drop a pure-data summand that Stan Math evaluates unconditionally.
    bool has_nonfinite_data = false;
    for (size_t k = 0; k < args.size(); ++k) {
      if (((mask >> k) & 1) != 0) continue;
      const Arg& a = args[k];
      if (a.type == 'R') {
        has_nonfinite_data = has_nonfinite_data || !std::isfinite(a.r);
      } else if (a.type == 'V' || a.type == 'W') {
        for (Eigen::Index i = 0; i < a.v.size(); ++i)
          has_nonfinite_data = has_nonfinite_data || !std::isfinite(a.v(i));
      } else if (a.type == 'M' || a.type == 'Y' || a.type == 'Z') {
        for (Eigen::Index i = 0; i < a.m.size(); ++i)
          has_nonfinite_data = has_nonfinite_data || !std::isfinite(a.m(i));
      }
    }
    if (!has_nonfinite_data) {
      if (!nonfinite_match(got.lp, want.lp)) {
        ++failures;
        std::printf("FAIL %s: propto nonfinite lp got %.17g want %.17g\n",
                    at.c_str(), got.lp, want.lp);
      }
    } else {
      ++propto_nonfinite_data_skipped;
    }
    // Stan Math's ordered_probit has no propto branch, so with every
    // argument data its `~` keeps the whole density. stanli drops it, as
    // for every stdlib density (ordered_probit.stanfunctions).
    const bool probit_constant =
        family == kOrderedProbit || family == kOrderedProbitScalar;
    if (mask == 0 && probit_constant) {
      if (got.lp != 0.0) {
        ++failures;
        std::printf("FAIL %s: propto mask=0 lp got %.17g want 0\n", at.c_str(),
                    got.lp);
      }
    } else if (mask == 0) {
      if (!near(got.lp, want.lp)) {
        ++failures;
        std::printf("FAIL %s: propto mask=0 lp got %.17g want %.17g\n",
                    at.c_str(), got.lp, want.lp);
      }
    } else if (std::isfinite(got.lp) && std::isfinite(want.lp)) {
      std::vector<Arg> args2 = args;
      for (size_t k = 0; k < args2.size(); ++k) {
        if (((mask >> k) & 1) == 0) continue;
        Arg& a = args2[k];
        if (a.type == 'R') {
          a.r += 0.37;
        } else if (a.type == 'V' || a.type == 'W') {
          if ((family == kMultinomial || family == kCategorical ||
               (is_dirichlet(family) && k == 0)) &&
              a.v.size() > 0) {
            a.v = 0.9 * a.v +
                  VecD::Constant(a.v.size(), 0.1 / double(a.v.size()));
          } else {
            a.v = 1.07 * a.v + VecD::Constant(a.v.size(), 0.05);
          }
        } else if (a.type == 'M') {
          if (family == kLkjCorr && k == 0 && a.m.rows() > 0) {
            a.m = 0.9 * a.m + 0.1 * MatD::Identity(a.m.rows(), a.m.cols());
          } else if (family == kLkjCorrChol && k == 0 &&
                     a.m.rows() == a.m.cols() && a.m.rows() > 0) {
            MatD c = 0.9 * (a.m * a.m.transpose()) +
                     0.1 * MatD::Identity(a.m.rows(), a.m.cols());
            a.m = c.llt().matrixL();
          } else if ((family == kWishart || family == kInvWishart ||
                      family == kLkjCov || family == kMultiGp ||
                      family == kMultiStudentT || family == kMultiNormalPrec ||
                      family == kMultiNormal) &&
                     a.m.rows() == a.m.cols() && a.m.rows() > 0) {
            a.m = 1.07 * a.m + 0.05 * MatD::Identity(a.m.rows(), a.m.cols());
          } else {
            a.m = 1.07 * a.m;
          }
        } else if ((a.type == 'Y' || a.type == 'Z') && is_dirichlet(family) &&
                   k == 0 && a.m.rows() > 0) {
          // Simplex columns stay simplexes.
          a.m = 0.9 * a.m + MatD::Constant(a.m.rows(), a.m.cols(),
                                           0.1 / double(a.m.rows()));
        } else if (a.type == 'Y' || a.type == 'Z') {
          a.m = 1.07 * a.m + MatD::Constant(a.m.rows(), a.m.cols(), 0.05);
        }
      }
      const Outcome want2 = run_stan_math(family, args2, mask, true);
      if (want2.status == 0 && std::isfinite(want2.lp)) {
        const Outcome got2 = run_stanli(family, args2, mask, true);
        ++propto_lp_diff_checked;
        const double dscale = std::max(
            {scale, std::fabs(want2.lp), std::fabs(want2.lp - want.lp)});
        const double gdiff = got2.lp - got.lp;
        const double wdiff = want2.lp - want.lp;
        if (got2.status != 0 || !std::isfinite(gdiff) ||
            std::fabs(gdiff - wdiff) > kTol * dscale) {
          ++failures;
          std::printf("FAIL %s: propto lp_diff got %.17g want %.17g\n",
                      at.c_str(), gdiff, wdiff);
        }
      }
    }
  }
  // multi_normal_cholesky with an array of vectors runs the stdlib, which
  // reads only L's lower triangle, so L's entries above the diagonal get a
  // zero gradient. Stan Math's partials are the derivative with respect to
  // all of L's entries and are nonzero there. check_cholesky_factor
  // requires those entries to be exactly 0, so no accepted step moves one
  // (runtime/stdlib/matrix/multi_normal_cholesky.stanfunctions explains
  // this). Those entries must be exactly 0 here; every other entry must
  // match Stan Math. upper_triangle_gradient checks the case at L = I.
  std::vector<bool> upper_of_l(want.grad.size(), false);
  if (base_family(family) == kMultiNormalChol && family >= kFirstOverload &&
      (args[0].type == 'Y' || args[0].type == 'Z' || args[1].type == 'Y' ||
       args[1].type == 'Z') &&
      ((mask >> 2) & 1) != 0) {
    const int64_t at = offset(args, 2);
    const MatD& l = args[2].m;
    for (Eigen::Index j = 0; j < l.cols(); ++j)
      for (Eigen::Index i = 0; i < std::min(j, l.rows()); ++i)
        upper_of_l[(size_t)(at + j * l.rows() + i)] = true;
  }
  // Stan Math skips wishart's 0.5 * (nu - k - 1) * log|W| branch at
  // nu == k + 1 and uses a double-only do_lkj_constant branch at eta == 1.0,
  // dropping d/d(nu) and d/d(eta) even when nu/eta are parameters. Verify that
  // single derivative against a central finite difference of Stan Math's lp
  // at +-h (off the equality branch); every other entry still matches Stan
  // Math to kTol.
  int fd_param_arg = -1;
  if (std::isfinite(got.lp)) {
    const int bf = base_family(family);
    if (bf == kWishart && ((mask >> 1) & 1) != 0 &&
        args[1].r == double(args[0].m.rows() + 1)) {
      fd_param_arg = 1;
    } else if ((bf == kLkjCorr || bf == kLkjCorrChol) &&
               ((mask >> 1) & 1) != 0 && args[1].r == 1.0) {
      fd_param_arg = 1;
    } else if (bf == kLkjCov && ((mask >> 3) & 1) != 0 && args[3].r == 1.0) {
      fd_param_arg = 3;
    }
  }
  const int64_t fd_grad_idx =
      fd_param_arg >= 0 ? offset(args, fd_param_arg) : -1;
  for (size_t i = 0; i < want.grad.size() && i < got.grad.size(); ++i) {
    if (static_cast<int64_t>(i) == fd_grad_idx) {
      constexpr double h = 1e-6;
      std::vector<Arg> args_p = args, args_m = args;
      args_p[(size_t)fd_param_arg].r += h;
      args_m[(size_t)fd_param_arg].r -= h;
      const Outcome wp = run_stan_math(family, args_p, mask, propto);
      const Outcome wm = run_stan_math(family, args_m, mask, propto);
      const double fd = (wp.lp - wm.lp) / (2.0 * h);
      const bool ok = wp.status == 0 && wm.status == 0 && std::isfinite(fd)
                          ? std::isfinite(got.grad[i]) &&
                                std::fabs(got.grad[i] - fd) <=
                                    1e-6 * std::max(1.0, std::fabs(fd))
                          : near(got.grad[i], want.grad[i]);
      if (!ok) {
        ++failures;
        std::printf("FAIL %s: gradient %zu got %.17g want fd %.17g\n",
                    at.c_str(), i, got.grad[i], fd);
      }
      continue;
    }
    if (upper_of_l[i] ? got.grad[i] != 0.0 : !near(got.grad[i], want.grad[i])) {
      ++failures;
      std::printf("FAIL %s: gradient %zu got %.17g want %.17g\n", at.c_str(), i,
                  got.grad[i], want.grad[i]);
    }
  }
}

// Whether the fixture has a branch for this mask. An overload with a row
// vector only transposes it and calls another overload, so the generator
// (gen_stdlib_matrix_fixture.py's masks()) gives it the masks with at most
// one parameter and the one with all of them.
bool has_mask(const std::vector<Arg>& args, size_t n_bits, int mask) {
  bool row = false;
  for (const Arg& a : args) row = row || a.type == 'W' || a.type == 'Z';
  const int all = (1 << n_bits) - 1;
  return !row || mask == all || (mask & (mask - 1)) == 0;
}

void every_mask(const std::string& what, int family,
                const std::vector<Arg>& args) {
  const size_t n_bits =
      args.size() - ((!args.empty() && args[0].type == 'A') ? 1 : 0);
  for (int mask = 0; mask < (1 << n_bits); ++mask)
    if (has_mask(args, n_bits, mask))
      for (bool propto : {false, true})
        compare(what, family, args, mask, propto);
}

// Errors: with every argument data and with every argument a parameter.
void errors(const std::string& what, int family, const std::vector<Arg>& args) {
  const size_t n_bits =
      args.size() - ((!args.empty() && args[0].type == 'A') ? 1 : 0);
  for (int mask : {0, (1 << n_bits) - 1})
    for (bool propto : {false, true}) compare(what, family, args, mask, propto);
}

void shape_errors(const std::string& what, int family,
                  const std::vector<Arg>& args) {
  errors(what, family, args);
}

// ------------------------------------------------------------- the inputs

uint64_t g_state = 0x9e3779b97f4a7c15ull;
double uniform() {
  g_state = g_state * 6364136223846793005ull + 1442695040888963407ull;
  return (double)(g_state >> 11) / 9007199254740992.0;
}

MatD spd(int k) {
  MatD b(k, k);
  for (Eigen::Index i = 0; i < b.size(); ++i) b.data()[i] = uniform() - 0.5;
  MatD a = b * b.transpose() + 0.5 * k * MatD::Identity(k, k);
  return 0.5 * (a + a.transpose());
}
MatD chol(const MatD& a) { return a.llt().matrixL(); }
MatD corr_chol(int k) {
  const MatD l = chol(spd(k));
  VecD d = (l * l.transpose()).diagonal().cwiseSqrt().cwiseInverse();
  return d.asDiagonal() * l;
}
MatD corr(int k) {
  MatD l = corr_chol(k);
  MatD c = l * l.transpose();
  c = 0.5 * (c + c.transpose());
  c.diagonal().setOnes();
  return c;
}
VecD positive(int k) {
  VecD v(k);
  for (int i = 0; i < k; ++i) v(i) = 0.5 + uniform();
  return v;
}
VecD centered(int k) {
  VecD v(k);
  for (int i = 0; i < k; ++i) v(i) = 2 * uniform() - 1;
  return v;
}
MatD rect(int r, int c) {
  MatD m(r, c);
  for (Eigen::Index i = 0; i < m.size(); ++i) m.data()[i] = 2 * uniform() - 1;
  return m;
}

void wisharts() {
  for (int family : {kWishart, kInvWishart}) {
    for (int k : {1, 2, 3, 4}) {
      every_mask("K=" + std::to_string(k), family,
                 {M(spd(k)), R(k + 1.5), M(spd(k))});
    }
    // nu == k + 1 skips wishart's log determinant of W.
    every_mask("nu=k+1", family, {M(spd(3)), R(4.0), M(spd(3))});
    errors("nu small", family, {M(spd(3)), R(1.5), M(spd(3))});
    errors("nu nan", family, {M(spd(2)), R(kNaN), M(spd(2))});
    shape_errors("size mismatch", family, {M(spd(2)), R(5), M(spd(3))});
    shape_errors("not square", family, {M(rect(2, 3)), R(5), M(spd(2))});
    MatD asym = spd(3);
    asym(0, 2) += 0.25;
    errors("W asymmetric", family, {M(asym), R(5), M(spd(3))});
    errors("S asymmetric", family, {M(spd(3)), R(5), M(asym)});
    MatD indef = spd(3);
    indef(1, 1) = -2;
    errors("W indefinite", family, {M(indef), R(5), M(spd(3))});
    errors("S indefinite", family, {M(spd(3)), R(5), M(indef)});
    MatD nan_w = spd(2);
    nan_w(1, 1) = kNaN;
    errors("W nan", family, {M(nan_w), R(5), M(spd(2))});
    // check_symmetric reads only the entries off the diagonal and these
    // densities have no check_finite: a non-finite diagonal entry reaches
    // check_ldlt_factor (ldlt_d), in the matrix's first or last row.
    for (double bad : {kInf, -kInf, kNaN})
      for (int at : {0, 2}) {
        MatD m = spd(3);
        m(at, at) = bad;
        const std::string what = std::string(bad > 0   ? "inf"
                                             : bad < 0 ? "-inf"
                                                       : "nan") +
                                 " diagonal " + std::to_string(at);
        errors("W " + what, family, {M(m), R(5), M(spd(3))});
        errors("S " + what, family, {M(spd(3)), R(5), M(m)});
      }
    errors("empty", family, {M(MatD(0, 0)), R(5), M(MatD(0, 0))});
    // Every way that the two matrices' shapes can disagree. Stan Math
    // checks that the row counts match first. wishart_lpdf then checks nu,
    // W square and S square; inv_wishart_lpdf checks W square, S square and
    // then nu. The messages differ, so a case that fails two checks pins
    // the order: W 2x3 with S 3x3 fails the size check and W's square check.
    struct Shapes {
      int wr, wc, sr, sc;
    };
    for (const Shapes c :
         {Shapes{3, 3, 2, 2}, Shapes{2, 2, 3, 3}, Shapes{2, 3, 2, 2},
          Shapes{3, 2, 3, 3}, Shapes{2, 2, 2, 3}, Shapes{3, 3, 3, 2},
          Shapes{2, 3, 3, 3}, Shapes{3, 3, 2, 3}, Shapes{2, 3, 2, 3}}) {
      const auto mat = [](int r, int c) {
        return r == c ? spd(r) : rect(r, c);
      };
      shape_errors("W " + std::to_string(c.wr) + "x" + std::to_string(c.wc) +
                       " S " + std::to_string(c.sr) + "x" +
                       std::to_string(c.sc),
                   family, {M(mat(c.wr, c.wc)), R(5), M(mat(c.sr, c.sc))});
    }
    // A nu at or below k - 1 together with a shape error. With a size
    // mismatch both families report the sizes. With matching row counts
    // but a W that is not square, wishart_lpdf reports nu and
    // inv_wishart_lpdf reports W's shape.
    shape_errors("nu small size mismatch", family,
                 {M(spd(2)), R(0.5), M(spd(3))});
    shape_errors("nu small W not square", family,
                 {M(rect(2, 3)), R(0.5), M(spd(2))});
    shape_errors("nu small S not square", family,
                 {M(spd(2)), R(0.5), M(rect(2, 3))});
  }
  for (int family : {kWishartChol, kInvWishartChol}) {
    for (int k : {1, 2, 3, 4})
      every_mask("K=" + std::to_string(k), family,
                 {M(chol(spd(k))), R(k + 1.5), M(chol(spd(k)))});
    errors("nu small", family, {M(chol(spd(3))), R(1.5), M(chol(spd(3)))});
    shape_errors("size mismatch", family,
                 {M(chol(spd(2))), R(5), M(chol(spd(3)))});
    shape_errors("not square", family, {M(rect(2, 3)), R(5), M(chol(spd(2)))});
    MatD upper = chol(spd(3));
    upper(0, 2) = 0.5;
    errors("upper", family, {M(upper), R(5), M(chol(spd(3)))});
    errors("scale upper", family, {M(chol(spd(3))), R(5), M(upper)});
    MatD neg = chol(spd(3));
    neg(1, 1) = -1;
    errors("negative diagonal", family, {M(neg), R(5), M(chol(spd(3)))});
    errors("scale negative diagonal", family, {M(chol(spd(3))), R(5), M(neg)});
    errors("empty", family, {M(MatD(0, 0)), R(5), M(MatD(0, 0))});
    errors("nu nan", family, {M(chol(spd(2))), R(kNaN), M(chol(spd(2)))});
    MatD zero = chol(spd(3));
    zero(1, 1) = 0;
    errors("zero diagonal", family, {M(zero), R(5), M(chol(spd(3)))});
    errors("scale zero diagonal", family, {M(chol(spd(3))), R(5), M(zero)});
    // Non-finite entries: a NaN or +inf diagonal passes check_positive, and
    // an infinite entry below the diagonal makes the triangular solve put
    // 0 * inf = NaN above it, which Stan Math's lower-triangle sum skips.
    for (double bad : {kNaN, kInf, -kInf}) {
      const std::string b = std::isnan(bad) ? "nan" : bad > 0 ? "inf" : "-inf";
      // (1, 0) puts the NaN above the diagonal of the solve; (k - 1, 0) is
      // in the last row, which has no entries above it.
      for (auto [k, i] : {std::pair{3, 1}, std::pair{3, 2}, std::pair{4, 1}}) {
        const std::string at =
            " K=" + std::to_string(k) + " [" + std::to_string(i) + ",0]";
        MatD below = chol(spd(k));
        below(i, 0) = bad;
        every_mask("below " + b + at, family,
                   {M(below), R(5), M(chol(spd(k)))});
        every_mask("scale below " + b + at, family,
                   {M(chol(spd(k))), R(5), M(below)});
      }
      MatD diag = chol(spd(3));
      diag(1, 1) = bad;
      every_mask("diagonal " + b, family, {M(diag), R(5), M(chol(spd(3)))});
      every_mask("scale diagonal " + b, family,
                 {M(chol(spd(3))), R(5), M(diag)});
    }
  }
}

void lkjs() {
  for (int k : {1, 2, 3, 4}) {
    every_mask("K=" + std::to_string(k), kLkjCorr, {M(corr(k)), R(2.5)});
    every_mask("K=" + std::to_string(k), kLkjCorrChol,
               {M(corr_chol(k)), R(2.5)});
    every_mask("eta=1 K=" + std::to_string(k), kLkjCorr, {M(corr(k)), R(1)});
    every_mask("eta=1 K=" + std::to_string(k), kLkjCorrChol,
               {M(corr_chol(k)), R(1)});
  }
  for (int family : {kLkjCorr, kLkjCorrChol}) {
    const MatD good = family == kLkjCorr ? corr(3) : corr_chol(3);
    errors("eta<0", family, {M(good), R(-1)});
    errors("eta nan", family, {M(good), R(kNaN)});
    errors("empty", family, {M(MatD(0, 0)), R(2)});
    shape_errors("not square", family, {M(rect(2, 3)), R(2)});
    shape_errors("3x2", family, {M(rect(3, 2)), R(2)});
    shape_errors("0x2", family, {M(rect(0, 2)), R(2)});
    shape_errors("2x0", family, {M(rect(2, 0)), R(2)});
  }
  MatD c = corr(3);
  c(1, 1) = 1.5;
  errors("diagonal", kLkjCorr, {M(c), R(2)});
  c = corr(3);
  c(0, 1) = 0.2;
  c(1, 0) = 0.3;
  errors("asymmetric", kLkjCorr, {M(c), R(2)});
  c = corr(3);
  c(0, 1) = c(1, 0) = 0.99;
  c(0, 2) = c(2, 0) = -0.99;
  c(1, 2) = c(2, 1) = 0.99;
  errors("indefinite", kLkjCorr, {M(c), R(2)});
  c = corr(2);
  c(0, 1) = c(1, 0) = kNaN;
  errors("nan", kLkjCorr, {M(c), R(2)});
  MatD l = corr_chol(3);
  l(0, 1) = 0.1;
  errors("upper", kLkjCorrChol, {M(l), R(2)});
  l = corr_chol(3);
  l(2, 2) = -0.1;
  errors("negative diagonal", kLkjCorrChol, {M(l), R(2)});
  // A factor with fewer columns than rows passes check_cholesky_factor.
  // Stan Math then reads the last K - 1 entries of its diagonal.
  every_mask("3x2", kLkjCorrChol, {M(corr_chol(3).leftCols(2)), R(2.5)});
  every_mask("3x2 eta=1", kLkjCorrChol, {M(corr_chol(3).leftCols(2)), R(1)});
  // An infinite or NaN diagonal entry with eta == 1, where Stan Math leaves
  // out (2 eta - 2) log L[k, k] when eta is data.
  for (double bad : {kInf, kNaN}) {
    l = corr_chol(3);
    l(1, 1) = bad;
    every_mask(std::string("eta=1 diagonal ") + (bad > 0 ? "inf" : "nan"),
               kLkjCorrChol, {M(l), R(1)});
  }
}

void multi_gps() {
  for (int family : {kMultiGp, kMultiGpChol}) {
    for (auto [kk, n] : {std::pair{1, 1}, std::pair{2, 3}, std::pair{3, 2}}) {
      const MatD sigma = spd(n);
      every_mask("K=" + std::to_string(kk) + " N=" + std::to_string(n), family,
                 {M(rect(kk, n)), M(family == kMultiGp ? sigma : chol(sigma)),
                  V(positive(kk))});
    }
    const MatD s3 = family == kMultiGp ? spd(3) : chol(spd(3));
    shape_errors("w size", family, {M(rect(2, 3)), M(s3), V(positive(3))});
    shape_errors("y size", family, {M(rect(2, 2)), M(s3), V(positive(2))});
    MatD y = rect(2, 3);
    y(1, 2) = kInf;
    errors("y inf", family, {M(y), M(s3), V(positive(2))});
    VecD w = positive(2);
    w(1) = -1;
    errors("w negative", family, {M(rect(2, 3)), M(s3), V(w)});
    w(1) = kInf;
    errors("w inf", family, {M(rect(2, 3)), M(s3), V(w)});
    errors("no rows", family, {M(MatD(0, 3)), M(s3), V(VecD(0))});
    errors("empty", family, {M(MatD(2, 0)), M(MatD(0, 0)), V(positive(2))});
    // y's columns against Sigma, Sigma not square, and y's rows against w.
    const auto sig = [&](int r, int c) {
      if (r != c) return rect(r, c);
      return family == kMultiGp ? spd(r) : chol(spd(r));
    };
    struct Shapes {
      int yr, yc, sr, sc, wn;
    };
    for (const Shapes c :
         {Shapes{2, 3, 2, 2, 2}, Shapes{2, 2, 3, 3, 2}, Shapes{2, 3, 3, 2, 2},
          Shapes{2, 3, 3, 4, 2}, Shapes{3, 2, 2, 2, 2}, Shapes{2, 2, 2, 2, 3},
          Shapes{2, 0, 0, 0, 2}})
      shape_errors(
          "y " + std::to_string(c.yr) + "x" + std::to_string(c.yc) + " Sigma " +
              std::to_string(c.sr) + "x" + std::to_string(c.sc) + " w " +
              std::to_string(c.wn),
          family, {M(rect(c.yr, c.yc)), M(sig(c.sr, c.sc)), V(positive(c.wn))});
    // No rows: a value, 0.
    every_mask("y 0x2", family, {M(rect(0, 2)), M(sig(2, 2)), V(VecD(0))});
  }
  MatD asym = spd(3);
  asym(0, 1) += 0.5;
  errors("asymmetric", kMultiGp, {M(rect(2, 3)), M(asym), V(positive(2))});
  MatD indef = spd(3);
  indef(2, 2) = -1;
  errors("indefinite", kMultiGp, {M(rect(2, 3)), M(indef), V(positive(2))});
  MatD nan_s = spd(3);
  nan_s(1, 2) = nan_s(2, 1) = kNaN;
  errors("sigma nan", kMultiGp, {M(rect(2, 3)), M(nan_s), V(positive(2))});
  // Two non-finite entries pin the order of Stan Math's row-by-row scan.
  MatD nan_y = rect(2, 3);
  nan_y(0, 2) = nan_y(1, 0) = kNaN;
  errors("y nan", kMultiGp, {M(nan_y), M(spd(3)), V(positive(2))});
  errors("y nan", kMultiGpChol, {M(nan_y), M(chol(spd(3))), V(positive(2))});
  MatD upper = chol(spd(3));
  upper(0, 1) = 1;
  errors("upper", kMultiGpChol, {M(rect(2, 3)), M(upper), V(positive(2))});
  // A 3 x 2 factor passes check_cholesky_factor; mdivide_left_tri_low's
  // check_square then rejects it, but only where that term runs.
  every_mask("3x2", kMultiGpChol,
             {M(rect(2, 3)), M(chol(spd(3)).leftCols(2)), V(positive(2))});
}

// A user function's fatal_error() in an argument of a stdlib density stays
// a FatalError: only the density's own fatal_error() is
// std::invalid_argument (stdlib_mir.hpp).
void user_fatal_error() {
  const std::string mir = slurp("tests/fixtures/stdlib_matrix_fatal_error.mir");
  const auto run = [&](const char* what, double l11, double eta,
                       const std::string& want) {
    const std::string data = "{\"L\":[[" + number(l11) + ",0],[0.6,0.8]]}";
    const std::string at = std::string("user fatal_error ") + what;
    std::string got = "value";
    try {
      stanli::CompiledModel cm =
          stanli::compile_model(mir, stanli::DataMap::from_json(data));
      stanli::Executor ex(std::move(cm.program));
      ex.params_data()[0] = eta;
      std::vector<double> grad(1);
      ex.gradient(grad.data());
    } catch (const stanli::FatalError& e) {
      got = std::string("FatalError: ") + e.what();
    } catch (const std::exception& e) {
      got = std::string("other: ") + e.what();
    }
    ++compared;
    if (got != want) {
      ++failures;
      std::printf("FAIL %s: got \"%s\", want \"%s\"\n", at.c_str(), got.c_str(),
                  want.c_str());
    }
  };
  run("none", 1, 2, "value");
  // Known when the model is lowered with the data.
  run("data", 2, 2, "FatalError: checked: L[1, 1] is 2 and eta is 2");
  // Known only when the gradient runs.
  run("parameter", 1, 6, "FatalError: checked: L[1, 1] is 1 and eta is 6");
}

void multi_normal_precs() {
  for (int k : {1, 2, 3, 4}) {
    every_mask("K=" + std::to_string(k), kMultiNormalPrec,
               {V(VecD::LinSpaced(k, -0.5, 0.8)),
                V(VecD::LinSpaced(k, 0.1, -0.4)), M(spd(k))});
  }
  errors("empty", kMultiNormalPrec, {V(VecD(0)), V(VecD(0)), M(MatD(0, 0))});
  shape_errors("y empty, mu K=3", kMultiNormalPrec,
               {V(VecD(0)), V(VecD::Zero(3)), M(spd(3))});
  shape_errors("y/mu mismatch", kMultiNormalPrec,
               {V(VecD::Zero(2)), V(VecD::Zero(3)), M(spd(3))});
  shape_errors("y/P rows", kMultiNormalPrec,
               {V(VecD::Zero(3)), V(VecD::Zero(3)), M(spd(2))});
  shape_errors("y/P cols", kMultiNormalPrec,
               {V(VecD::Zero(3)), V(VecD::Zero(3)), M(rect(3, 2))});
  VecD bad_mu = VecD::Zero(3);
  bad_mu(1) = kInf;
  errors("mu inf", kMultiNormalPrec, {V(VecD::Zero(3)), V(bad_mu), M(spd(3))});
  VecD bad_y = VecD::Zero(3);
  bad_y(2) = kNaN;
  errors("y nan", kMultiNormalPrec, {V(bad_y), V(VecD::Zero(3)), M(spd(3))});
  MatD asym = spd(3);
  asym(0, 1) += 0.5;
  errors("asymmetric", kMultiNormalPrec,
         {V(VecD::Zero(3)), V(VecD::Zero(3)), M(asym)});
  MatD indef = spd(3);
  indef(2, 2) = -1.0;
  errors("indefinite", kMultiNormalPrec,
         {V(VecD::Zero(3)), V(VecD::Zero(3)), M(indef)});
}

// multi_normal and multi_normal_cholesky with one y and one mu run their
// C++ kernels (only the overloads with an array are in runtime/stdlib), so
// their size checks are the density registry's, which differ from Stan
// Math's in a way that this test does not cover: a non-square matrix is
// refused when the model is lowered. mv_overloads
// checks the sizes of the overloads with an array.
void multi_normals() {
  for (int family : {kMultiNormal, kMultiNormalChol}) {
    const auto scale = [&](int k) {
      return family == kMultiNormalChol ? chol(spd(k)) : spd(k);
    };
    for (int k : {1, 2, 3, 4})
      every_mask("K=" + std::to_string(k), family,
                 {V(VecD::LinSpaced(k, -0.5, 0.8)),
                  V(VecD::LinSpaced(k, 0.1, -0.4)), M(scale(k))});
    errors("empty", family, {V(VecD(0)), V(VecD(0)), M(MatD(0, 0))});
    VecD bad_mu = VecD::Zero(3);
    bad_mu(1) = kInf;
    errors("mu inf", family, {V(VecD::Zero(3)), V(bad_mu), M(scale(3))});
    VecD bad_y = VecD::Zero(3);
    bad_y(2) = kNaN;
    errors("y nan", family, {V(bad_y), V(VecD::Zero(3)), M(scale(3))});
  }
  MatD asym = spd(3);
  asym(0, 1) += 0.5;
  errors("asymmetric", kMultiNormal,
         {V(VecD::Zero(3)), V(VecD::Zero(3)), M(asym)});
  MatD indef = spd(3);
  indef(2, 2) = -1.0;
  errors("indefinite", kMultiNormal,
         {V(VecD::Zero(3)), V(VecD::Zero(3)), M(indef)});
}

void multinomials() {
  VecD simplex3(3);
  simplex3 << 0.2, 0.3, 0.5;
  VecD simplex_zero(3);
  simplex_zero << 0.0, 0.4, 0.6;
  VecD simplex1(1);
  simplex1 << 1.0;
  every_mask("K=3", kMultinomial, {A({2, 0, 5}), V(simplex3)});
  every_mask("K=3 zero prob/count", kMultinomial,
             {A({0, 3, 2}), V(simplex_zero)});
  every_mask("K=3 all zero counts", kMultinomial, {A({0, 0, 0}), V(simplex3)});
  every_mask("K=1", kMultinomial, {A({4}), V(simplex1)});
  shape_errors("size mismatch", kMultinomial, {A({1, 2}), V(simplex3)});
  errors("neg count", kMultinomial, {A({1, -1, 2}), V(simplex3)});
  shape_errors("empty", kMultinomial, {A({}), V(VecD(0))});
  VecD bad_sum(3);
  bad_sum << 0.2, 0.3, 0.4;
  errors("bad sum", kMultinomial, {A({1, 2, 3}), V(bad_sum)});
  VecD neg_prob(3);
  neg_prob << -0.2, 0.6, 0.6;
  errors("neg prob", kMultinomial, {A({1, 2, 3}), V(neg_prob)});

  VecD logits3(3);
  logits3 << -1.2, 0.4, 2.1;
  every_mask("K=3", kMultinomialLogit, {A({2, 0, 5}), V(logits3)});
  every_mask("K=3 all zero counts", kMultinomialLogit,
             {A({0, 0, 0}), V(logits3)});
  every_mask("K=1", kMultinomialLogit, {A({4}), V(VecD::Constant(1, 0.5))});
  shape_errors("size mismatch", kMultinomialLogit, {A({1, 2}), V(logits3)});
  errors("neg count", kMultinomialLogit, {A({1, -1, 2}), V(logits3)});
  VecD bad_logit = logits3;
  bad_logit(1) = kInf;
  // Stan Math v2.41 allows +/-inf in the double (data) overload while still
  // rejecting NaN, all -inf, and any non-finite logits in autodiff (var).
  for (bool propto : {false, true}) {
    compare("logit inf", kMultinomialLogit, {A({1, 2, 3}), V(bad_logit)}, 1,
            propto);
    compare("data logit +inf miss", kMultinomialLogit,
            {A({1, 2, 3}), V(bad_logit)}, 0, propto);
    compare("data logit +inf hit", kMultinomialLogit,
            {A({0, 3, 0}), V(bad_logit)}, 0, propto);
    VecD two_pos_inf(3);
    two_pos_inf << kInf, -1.0, kInf;
    compare("data logit two +inf split", kMultinomialLogit,
            {A({2, 0, 1}), V(two_pos_inf)}, 0, propto);
    compare("data logit +inf zero counts", kMultinomialLogit,
            {A({0, 0, 0}), V(two_pos_inf)}, 0, propto);
    VecD one_neg_inf(3);
    one_neg_inf << -kInf, 0.4, 2.1;
    compare("data logit -inf zero count", kMultinomialLogit,
            {A({0, 2, 3}), V(one_neg_inf)}, 0, propto);
    compare("data logit -inf nonzero count", kMultinomialLogit,
            {A({1, 2, 3}), V(one_neg_inf)}, 0, propto);
    VecD all_neg_inf = VecD::Constant(3, -kInf);
    compare("data logit all -inf", kMultinomialLogit,
            {A({1, 0, 0}), V(all_neg_inf)}, 0, propto);
    VecD nan_logit = logits3;
    nan_logit(2) = kNaN;
    compare("data logit nan", kMultinomialLogit, {A({1, 0, 1}), V(nan_logit)},
            0, propto);
    compare("data logit empty K=0", kMultinomialLogit, {A({}), V(VecD(0))}, 0,
            propto);
  }
  // Logits near 1e8: Stan Math adds n_i * (beta_i - log_sum_exp(beta)).
  // dot(n, beta) - sum(n) * log_sum_exp(beta) differs from that by 3e-9 to
  // 2e-8 relative here, which the comparison's 1e-12 would catch.
  VecD big(3);
  big << 1e8 + 0.3, 1e8 + 1.7, 1e8 - 2.2;
  every_mask("logits near 1e8", kMultinomialLogit, {A({2, 0, 5}), V(big)});
  every_mask("logits near 1e8, ones", kMultinomialLogit,
             {A({1, 1, 1}), V(big)});
  VecD big_neg(3);
  big_neg << -3e8 + 0.25, -3e8 + 1.1, -3e8 - 0.6;
  every_mask("logits near -3e8", kMultinomialLogit, {A({4, 1, 3}), V(big_neg)});

  every_mask("K=3", kDirichletMultinomial, {A({2, 0, 5}), V(positive(3))});
  every_mask("K=3 all zero counts", kDirichletMultinomial,
             {A({0, 0, 0}), V(positive(3))});
  every_mask("K=1", kDirichletMultinomial, {A({4}), V(positive(1))});
  shape_errors("size mismatch", kDirichletMultinomial,
               {A({1, 2}), V(positive(3))});
  errors("neg count", kDirichletMultinomial, {A({1, -1, 2}), V(positive(3))});
  VecD bad_alpha = positive(3);
  bad_alpha(1) = -0.5;
  errors("alpha<=0", kDirichletMultinomial, {A({1, 2, 3}), V(bad_alpha)});
  bad_alpha(1) = kInf;
  errors("alpha inf", kDirichletMultinomial, {A({1, 2, 3}), V(bad_alpha)});
}

// categorical and categorical_logit with an array of outcomes. One outcome
// runs a C++ kernel, which test_glm and test_lower check.
void categoricals() {
  VecD simplex3(3);
  simplex3 << 0.2, 0.3, 0.5;
  every_mask("K=3", kCategorical, {A({1, 3, 3, 2}), V(simplex3)});
  every_mask("no outcomes", kCategorical, {A({}), V(simplex3)});
  errors("outcome 0", kCategorical, {A({1, 0}), V(simplex3)});
  errors("outcome 4", kCategorical, {A({4}), V(simplex3)});
  VecD bad_sum(3);
  bad_sum << 0.2, 0.3, 0.4;
  errors("bad sum", kCategorical, {A({1}), V(bad_sum)});
  VecD neg_prob(3);
  neg_prob << -0.2, 0.6, 0.6;
  errors("neg prob", kCategorical, {A({1}), V(neg_prob)});

  VecD logits3(3);
  logits3 << -1.2, 0.4, 2.1;
  every_mask("K=3", kCategoricalLogit, {A({1, 3, 3, 2}), V(logits3)});
  // Each term is its log-softmax entry, as in Stan Math; sum(beta[ns]) -
  // N * log_sum_exp(beta) would cancel at this scale.
  VecD big(3);
  big << 1e8 + 0.3, 1e8 + 1.7, 1e8 - 2.2;
  every_mask("logits near 1e8", kCategoricalLogit, {A({2, 1, 2}), V(big)});
  errors("outcome 4", kCategoricalLogit, {A({1, 4}), V(logits3)});
  VecD bad_logit = logits3;
  bad_logit(1) = kInf;
  for (bool propto : {false, true}) {
    compare("logit inf", kCategoricalLogit, {A({1, 2}), V(bad_logit)}, 1,
            propto);
    compare("data logit +inf miss", kCategoricalLogit,
            {A({1, 2}), V(bad_logit)}, 0, propto);
    compare("data logit +inf hit", kCategoricalLogit, {A({2, 2}), V(bad_logit)},
            0, propto);
    VecD two_pos_inf(3);
    two_pos_inf << kInf, -1.0, kInf;
    compare("data logit two +inf split", kCategoricalLogit,
            {A({1, 3, 1}), V(two_pos_inf)}, 0, propto);
    VecD one_neg_inf(3);
    one_neg_inf << -kInf, 0.4, 2.1;
    compare("data logit -inf miss", kCategoricalLogit,
            {A({2, 3}), V(one_neg_inf)}, 0, propto);
    compare("data logit -inf hit", kCategoricalLogit,
            {A({1, 3}), V(one_neg_inf)}, 0, propto);
    compare("data logit empty ns -inf", kCategoricalLogit,
            {A({}), V(one_neg_inf)}, 0, propto);
    VecD all_neg_inf = VecD::Constant(3, -kInf);
    compare("data logit all -inf", kCategoricalLogit, {A({1}), V(all_neg_inf)},
            0, propto);
    compare("data logit empty ns all -inf", kCategoricalLogit,
            {A({}), V(all_neg_inf)}, 0, propto);
    VecD nan_logit = logits3;
    nan_logit(2) = kNaN;
    compare("data logit nan", kCategoricalLogit, {A({1}), V(nan_logit)}, 0,
            propto);
    compare("data logit empty K=0", kCategoricalLogit, {A({}), V(VecD(0))}, 0,
            propto);
  }
}

// ordered_logistic and ordered_probit with an array of cutpoint vectors,
// one per location (the columns of Y). One cutpoint vector runs a C++
// kernel, which test_densities checks.
void ordereds() {
  MatD cuts(3, 3);  // column j: the cutpoints of outcome j
  cuts << -1.2, -0.9, -2.0, 0.3, 0.1, -0.5, 1.4, 2.2, 0.8;
  VecD lambda(3);
  lambda << 0.4, -0.7, 1.1;
  for (int family : {kOrderedLogistic, kOrderedProbit})
    every_mask("K=4", family, {A({1, 2, 4}), V(lambda), Y(cuts)});
  // Far tails, where both probabilities of a middle outcome are near 1 or 0.
  every_mask("far tail", kOrderedLogistic,
             {A({2, 3, 3}), V(VecD::Constant(3, 30.0)), Y(cuts)});
  every_mask("far tail", kOrderedProbit,
             {A({2, 3, 3}), V(VecD::Constant(3, -9.0)), Y(cuts)});
  every_mask("one outcome", kOrderedProbitScalar,
             {A({3}), R(0.25), Y(cuts.leftCols(1))});
  every_mask("only y[1] counts", kOrderedProbitScalar,
             {A({2, 4}), R(-0.6), Y(cuts.leftCols(1))});
  for (int family : {kOrderedLogistic, kOrderedProbit}) {
    shape_errors("two vectors for three locations", family,
                 {A({1, 2, 4}), V(lambda), Y(cuts.leftCols(2))});
    shape_errors("y and lambda sizes", family, {A({1, 2}), V(lambda), Y(cuts)});
    errors("y = 5", family, {A({1, 5, 4}), V(lambda), Y(cuts)});
    MatD unordered = cuts;
    unordered(2, 1) = unordered(1, 1);
    errors("unordered cuts", family, {A({1, 2, 4}), V(lambda), Y(unordered)});
    VecD bad_lambda = lambda;
    bad_lambda(1) = kInf;
    errors("lambda inf", family, {A({1, 2, 4}), V(bad_lambda), Y(cuts)});
  }
  shape_errors("two vectors", kOrderedProbitScalar,
               {A({1}), R(0.25), Y(cuts.leftCols(2))});
}

// categorical over an array with a zero probability that no outcome
// selects. Stan Math takes the log of the whole simplex, so that entry's
// gradient is 0 / 0 = NaN; the stdlib takes the log of the selected entries
// only and gives it 0. Every other value matches.
void categorical_zero_probability() {
  VecD theta(3);
  theta << 0.4, 0.0, 0.6;
  const std::vector<Arg> args = {A({1, 3, 1}), V(theta)};
  const Outcome want = run_stan_math(kCategorical, args, 1, false);
  const Outcome got = run_stanli(kCategorical, args, 1, false);
  ++compared;
  const size_t unselected = (size_t)offset(args, 1) + 1;
  if (want.status != 0 || got.status != 0 ||
      got.grad.size() != want.grad.size() || got.grad.size() <= unselected) {
    ++failures;
    std::printf("FAIL categorical zero probability: status %d and %d\n",
                got.status, want.status);
    return;
  }
  if (!std::isnan(want.grad[unselected]) || got.grad[unselected] != 0.0) {
    ++failures;
    std::printf(
        "FAIL categorical zero probability: theta[2] gradient got %.17g "
        "want 0 (Stan Math %.17g, want NaN)\n",
        got.grad[unselected], want.grad[unselected]);
  }
  for (size_t i = 0; i < want.grad.size(); ++i)
    if (i != unselected && std::fabs(got.grad[i] - want.grad[i]) > kTol) {
      ++failures;
      std::printf(
          "FAIL categorical zero probability: gradient %zu got %.17g "
          "want %.17g\n",
          i, got.grad[i], want.grad[i]);
    }
  if (std::fabs(got.lp - want.lp) > kTol * std::fabs(want.lp)) {
    ++failures;
    std::printf("FAIL categorical zero probability: lp got %.17g want %.17g\n",
                got.lp, want.lp);
  }
}

// An array of one cutpoint vector with several locations. Stan Math checks
// the number of vectors only when there are several, then reads past the
// end of the array, so it cannot be the oracle here. The stdlib uses the one
// vector for every location, which is Stan Math's call with that vector
// repeated: the same log density, and the repeated vectors' gradients
// summed.
void ordered_one_cutpoint_vector() {
  MatD cut(3, 1);
  cut << -1.2, 0.3, 1.4;
  VecD lambda(3);
  lambda << 0.4, -0.7, 1.1;
  const std::vector<int> y = {1, 2, 4};
  for (int family : {kOrderedLogistic, kOrderedProbit}) {
    const std::string at = std::string(kNames[family]) + " one cutpoint vector";
    const Outcome got = run_stanli(family, {A(y), V(lambda), Y(cut)}, 3, false);
    const Outcome want = run_stan_math(
        family, {A(y), V(lambda), Y(cut.replicate(1, 3))}, 3, false);
    ++compared;
    if (got.status != 0 || want.status != 0) {
      ++failures;
      std::printf("FAIL %s: status %d and %d\n", at.c_str(), got.status,
                  want.status);
      continue;
    }
    // point(): slot 1's real, lambda (3) and slot 2's real, the cutpoints
    // (3 here, 9 in want), then the reals of slots 3 and 4.
    std::vector<double> summed(want.grad.begin(), want.grad.begin() + 5);
    for (int k = 0; k < 3; ++k)
      summed.push_back(want.grad[5 + k] + want.grad[8 + k] + want.grad[11 + k]);
    summed.insert(summed.end(), want.grad.begin() + 14, want.grad.end());
    if (summed.size() != got.grad.size()) {
      ++failures;
      std::printf("FAIL %s: %zu gradients, want %zu\n", at.c_str(),
                  got.grad.size(), summed.size());
      continue;
    }
    double scale = std::fabs(want.lp);
    for (double x : summed) scale = std::max(scale, std::fabs(x));
    bool ok = std::fabs(got.lp - want.lp) <= kTol * scale;
    for (size_t i = 0; i < summed.size() && i < got.grad.size(); ++i)
      ok = ok && std::fabs(got.grad[i] - summed[i]) <= kTol * scale;
    if (!ok) {
      ++failures;
      std::printf("FAIL %s: lp got %.17g want %.17g\n", at.c_str(), got.lp,
                  want.lp);
    }
  }
}

// dirichlet over vectors, arrays of vectors and (one overload) row vectors.
void dirichlets() {
  VecD simplex3(3);
  simplex3 << 0.2, 0.3, 0.5;
  VecD alpha3(3);
  alpha3 << 1.5, 0.7, 3.2;
  MatD simplexes(3, 2);
  simplexes << 0.2, 0.6, 0.3, 0.1, 0.5, 0.3;
  MatD alphas(3, 2);
  alphas << 1.5, 0.4, 0.7, 2.5, 3.2, 1.1;
  every_mask("K=3", kDirichlet, {V(simplex3), V(alpha3)});
  every_mask("K=1", kDirichlet, {V(VecD::Ones(1)), V(VecD::Constant(1, 2.5))});
  every_mask("two pairs", kDirichletArrays, {Y(simplexes), Y(alphas)});
  every_mask("one alpha", kDirichletArrayTheta, {Y(simplexes), V(alpha3)});
  every_mask("one theta", kDirichletArrayAlpha, {V(simplex3), Y(alphas)});
  every_mask("row vectors", kDirichletRows, {Z(simplexes), W(alpha3)});
  // Every alpha below 0.1 takes the stdlib's other form of the alpha terms
  // (dirichlet_log_normalizer): the largest element last, then tied.
  VecD small3(3);
  small3 << 0.04, 0.005, 0.09;
  VecD tied3(3);
  tied3 << 0.03, 0.03, 0.02;
  MatD smalls(3, 2);
  smalls << 0.04, 0.02, 0.005, 0.07, 0.09, 0.01;
  every_mask("alpha below 0.1", kDirichlet, {V(simplex3), V(small3)});
  every_mask("alpha below 0.1, tied", kDirichlet, {V(simplex3), V(tied3)});
  every_mask("two pairs, alpha below 0.1", kDirichletArrays,
             {Y(simplexes), Y(smalls)});
  every_mask("one alpha below 0.1", kDirichletArrayTheta,
             {Y(simplexes), V(small3)});
  VecD zero_alpha = alpha3;
  zero_alpha(1) = 0;
  errors("alpha 0", kDirichlet, {V(simplex3), V(zero_alpha)});
  VecD bad_sum(3);
  bad_sum << 0.2, 0.3, 0.4;
  errors("bad sum", kDirichlet, {V(bad_sum), V(alpha3)});
  shape_errors("sizes", kDirichlet, {V(simplex3), V(alpha3.head(2))});
  shape_errors("empty", kDirichlet, {V(VecD(0)), V(VecD(0))});
  MatD bad_alphas = alphas;
  bad_alphas(2, 1) = -1;
  errors("second alpha negative", kDirichletArrays,
         {Y(simplexes), Y(bad_alphas)});
}

// dirichlet with arrays of two and three vectors. Stan Math reads past the
// end of the shorter array, so it cannot be the oracle; stanli rejects the
// call with the message of the C++ kernel that the stdlib replaced.
void dirichlet_array_sizes() {
  MatD simplexes(3, 2);
  simplexes << 0.2, 0.6, 0.3, 0.1, 0.5, 0.3;
  const Outcome got = run_stanli(kDirichletArrays,
                                 {Y(simplexes), Y(MatD::Ones(3, 3))}, 0, false);
  ++compared;
  const std::string want =
      "dirichlet_lpdf: inconsistent sizes of probabilities and prior sample "
      "sizes";
  if (got.status != 2 || got.message != want) {
    ++failures;
    std::printf("FAIL dirichlet array sizes: got status %d \"%s\"\n",
                got.status, got.message.c_str());
  }
}

// One alpha tiny and the other much smaller still. Stan Math's gradient in
// alpha[1], digamma(sum(alpha)) - digamma(alpha[1]) + log(theta[1]),
// subtracts two numbers near -2.9e9 and is 1.4e-8 off in relative terms, so
// it cannot be the oracle; the 50-digit (mpmath) values can.
void dirichlet_extreme_alpha() {
  VecD theta(2), alpha(2);
  theta << 0.25, 0.75;
  alpha << 3.5e-10, 3.2e-19;
  const Outcome got = run_stanli(kDirichlet, {V(theta), V(alpha)}, 3, false);
  ++compared;
  // point() puts each vector's values first, then one real: alpha's
  // gradient is at 3 and 4.
  const double truth[2] = {1.225950534450955013633428,
                           3124999997142857316.577732};
  for (int k = 0; k < 2; ++k) {
    const double g = got.status == 0 ? got.grad[3 + k] : kNaN;
    const double err = std::fabs(g - truth[k]) / std::fabs(truth[k]);
    if (!(err <= 4 * 2.220446049250313e-16)) {
      ++failures;
      std::printf(
          "FAIL dirichlet extreme alpha: d/d alpha[%d] got %.17g "
          "want %.17g\n",
          k + 1, g, truth[k]);
    }
  }
}

void multi_student_ts() {
  for (int family : {kMultiStudentT, kMultiStudentTChol}) {
    const auto sig = [&](int k) {
      return family == kMultiStudentT ? spd(k) : chol(spd(k));
    };
    for (int k : {1, 2, 3, 4}) {
      every_mask("K=" + std::to_string(k), family,
                 {V(VecD::LinSpaced(k, -0.4, 0.7)), R(4.5),
                  V(VecD::LinSpaced(k, 0.2, -0.3)), M(sig(k))});
    }
    every_mask("empty", family,
               {V(VecD(0)), R(4.5), V(VecD(0)), M(MatD(0, 0))});
    // multi_student_t takes K from y and returns 0 when it is 0; the
    // Cholesky form takes it from L and checks the sizes.
    every_mask("y empty, mu K=3", family,
               {V(VecD(0)), R(4.5), V(VecD::Zero(3)), M(sig(3))});
    errors("nu<=0", family,
           {V(VecD::Zero(3)), R(0.0), V(VecD::Zero(3)), M(sig(3))});
    errors("nu nan", family,
           {V(VecD::Zero(3)), R(kNaN), V(VecD::Zero(3)), M(sig(3))});
    errors("nu inf", family,
           {V(VecD::Zero(3)), R(kInf), V(VecD::Zero(3)), M(sig(3))});
    shape_errors("y/mu mismatch", family,
                 {V(VecD::Zero(2)), R(3.0), V(VecD::Zero(3)), M(sig(3))});
    shape_errors("y/S rows", family,
                 {V(VecD::Zero(3)), R(3.0), V(VecD::Zero(3)), M(sig(2))});
    shape_errors("y/S cols", family,
                 {V(VecD::Zero(3)), R(3.0), V(VecD::Zero(3)), M(rect(3, 2))});
    VecD bad_mu = VecD::Zero(3);
    bad_mu(1) = kInf;
    errors("mu inf", family, {V(VecD::Zero(3)), R(3.0), V(bad_mu), M(sig(3))});
    VecD bad_y = VecD::Zero(3);
    bad_y(2) = kNaN;
    errors("y nan", family, {V(bad_y), R(3.0), V(VecD::Zero(3)), M(sig(3))});
  }
  MatD asym = spd(3);
  asym(0, 1) += 0.5;
  errors("asymmetric", kMultiStudentT,
         {V(VecD::Zero(3)), R(3.0), V(VecD::Zero(3)), M(asym)});
  MatD indef = spd(3);
  indef(2, 2) = -1.0;
  errors("indefinite", kMultiStudentT,
         {V(VecD::Zero(3)), R(3.0), V(VecD::Zero(3)), M(indef)});
  MatD upper = chol(spd(3));
  upper(0, 1) = 0.5;
  errors("upper", kMultiStudentTChol,
         {V(VecD::Zero(3)), R(3.0), V(VecD::Zero(3)), M(upper)});
  MatD neg_d = chol(spd(3));
  neg_d(1, 1) = -0.5;
  errors("neg diag", kMultiStudentTChol,
         {V(VecD::Zero(3)), R(3.0), V(VecD::Zero(3)), M(neg_d)});
}

void lkj_covs() {
  for (int k : {1, 2, 3, 4}) {
    every_mask(
        "K=" + std::to_string(k), kLkjCov,
        {M(spd(k)), V(VecD::LinSpaced(k, -0.3, 0.5)), V(positive(k)), R(2.5)});
  }
  every_mask("corr eta=1", kLkjCov,
             {M(corr(3)), V(VecD::Zero(3)), V(positive(3)), R(1.0)});
  // With a parameter eta of 1 (mask bit 8), Stan Math rescales y into a
  // correlation matrix and accepts any valid covariance matrix. With a data
  // eta of 1 (masks 0..7), Stan Math's deprecated lkj_cov_lpdf skips
  // rescaling and passes y directly to lkj_corr_lpdf, which rejects non-unit
  // diagonals; stanli always rescales y consistently for both data and
  // parameter eta.
  const std::vector<Arg> cov_eta1 = {
      M(spd(3)), V(VecD::LinSpaced(3, -0.3, 0.5)), V(positive(3)), R(1.0)};
  for (int mask = 8; mask < 16; ++mask)
    for (bool propto : {false, true})
      compare("cov eta=1", kLkjCov, cov_eta1, mask, propto);
  for (int mask = 0; mask < 8; ++mask) {
    for (bool propto : {false, true}) {
      const Outcome got = run_stanli(kLkjCov, cov_eta1, mask, propto);
      const Outcome want = run_stan_math(kLkjCov, cov_eta1, mask | 8, propto);
      ++compared;
      if (got.status != 0) {
        ++failures;
        std::printf(
            "FAIL lkj_cov cov eta=1 data mask %d propto=%d: got status %d "
            "\"%s\"\n",
            mask, int(propto), got.status, got.message.c_str());
        continue;
      }
      const auto close = [](double a, double b) {
        return std::fabs(a - b) <=
               kTol * std::max({1.0, std::fabs(a), std::fabs(b)});
      };
      if (!propto && !close(got.lp, want.lp)) {
        ++failures;
        std::printf(
            "FAIL lkj_cov cov eta=1 data mask %d: lp %.17g want %.17g\n", mask,
            got.lp, want.lp);
      }
      // Index 18 (the last element) is eta, which is data for masks 0..7.
      for (size_t i = 0; i + 1 < got.grad.size(); ++i) {
        if (!close(got.grad[i], want.grad[i])) {
          ++failures;
          std::printf(
              "FAIL lkj_cov cov eta=1 data mask %d propto=%d grad[%zu]: %.17g "
              "want %.17g\n",
              mask, int(propto), i, got.grad[i], want.grad[i]);
        }
      }
      if (got.grad.back() != 0.0) {
        ++failures;
        std::printf(
            "FAIL lkj_cov cov eta=1 data mask %d propto=%d grad[eta]: %.17g "
            "want 0\n",
            mask, int(propto), got.grad.back());
      }
    }
  }
  every_mask("empty", kLkjCov, {M(MatD(0, 0)), V(VecD(0)), V(VecD(0)), R(2.5)});
  shape_errors("mu/sigma mismatch", kLkjCov,
               {M(spd(3)), V(VecD::Zero(2)), V(positive(3)), R(2.0)});
  shape_errors("not square", kLkjCov,
               {M(rect(2, 3)), V(VecD::Zero(2)), V(positive(2)), R(2.0)});
  shape_errors("y/mu mismatch", kLkjCov,
               {M(spd(3)), V(VecD::Zero(2)), V(positive(2)), R(2.0)});
  errors("eta<=0", kLkjCov,
         {M(spd(3)), V(VecD::Zero(3)), V(positive(3)), R(0.0)});
  errors("eta nan", kLkjCov,
         {M(spd(3)), V(VecD::Zero(3)), V(positive(3)), R(kNaN)});
  VecD bad_mu = VecD::Zero(3);
  bad_mu(1) = kInf;
  errors("mu inf", kLkjCov, {M(spd(3)), V(bad_mu), V(positive(3)), R(2.0)});
  VecD bad_sig = positive(3);
  bad_sig(2) = -1.0;
  errors("sigma<=0", kLkjCov,
         {M(spd(3)), V(VecD::Zero(3)), V(bad_sig), R(2.0)});
  bad_sig(2) = kInf;
  errors("sigma inf", kLkjCov,
         {M(spd(3)), V(VecD::Zero(3)), V(bad_sig), R(2.0)});
  MatD bad_y = spd(3);
  bad_y(0, 2) = kNaN;
  errors("y nan", kLkjCov,
         {M(bad_y), V(VecD::Zero(3)), V(positive(3)), R(2.0)});
  MatD asym = spd(3);
  asym(0, 1) += 0.5;
  errors("asymmetric", kLkjCov,
         {M(asym), V(VecD::Zero(3)), V(positive(3)), R(2.0)});
  MatD indef = spd(3);
  indef(0, 1) = indef(1, 0) = 10.0;
  errors("indefinite", kLkjCov,
         {M(indef), V(VecD::Zero(3)), V(positive(3)), R(2.0)});
  MatD neg_diag = spd(3);
  neg_diag(1, 1) = -1.0;
  errors("neg diag", kLkjCov,
         {M(neg_diag), V(VecD::Zero(3)), V(positive(3)), R(2.0)});
}

// The other overloads of multi_student_t, multi_student_t_cholesky and
// multi_normal_prec (stdlib_matrix_overloads_<density>.stan): y and mu as row
// vectors and as arrays of vectors or of row vectors, against Stan Math. The
// empty cases check Stan Math's order: multi_student_t checks nu and the sizes
// of two arrays before it returns 0 for an empty one; the Cholesky form returns
// 0 for an empty array first, after the sizes; multi_normal_prec checks
// the precision matrix's rows, then returns 0.
void mv_overloads() {
  // m holds one vector per column; a vector type takes the first column.
  const auto arg = [](char t, const MatD& m) {
    if (t == 'V') return V(m.col(0));
    if (t == 'W') return W(m.col(0));
    return t == 'Y' ? Y(m) : Z(m);
  };
  const auto is_array = [](char t) { return t == 'Y' || t == 'Z'; };
  for (int base : kBases) {
    const bool cholesky =
        base == kMultiStudentTChol || base == kMultiNormalChol;
    const auto scale = [&](int k) { return cholesky ? chol(spd(k)) : spd(k); };
    for (char ty : {'V', 'W', 'Y', 'Z'}) {
      for (char tmu : {'V', 'W', 'Y', 'Z'}) {
        if (ty == 'V' && tmu == 'V') continue;
        const int family = overload_family(base, ty, tmu);
        const auto args = [&](const MatD& y, double nu, const MatD& mu,
                              const MatD& sigma) {
          if (three_argument(base))
            return std::vector<Arg>{arg(ty, y), arg(tmu, mu), M(sigma)};
          return std::vector<Arg>{arg(ty, y), R(nu), arg(tmu, mu), M(sigma)};
        };
        const std::string tag = std::string("y ") + ty + " mu " + tmu;
        for (int k : {1, 3})
          every_mask(tag + " K=" + std::to_string(k), family,
                     args(rect(k, 3), 4.5, 0.5 * rect(k, 3), scale(k)));
        every_mask(tag + " K=0", family,
                   args(MatD(0, 3), 4.5, MatD(0, 3), MatD(0, 0)));
        const bool kernel =
            (base == kMultiNormal || base == kMultiNormalChol) &&
            !is_array(ty) && !is_array(tmu);
        if (!kernel)
          shape_errors(tag + " y/mu sizes", family,
                       args(rect(2, 3), 4.5, rect(3, 3), scale(3)));
        if ((base == kMultiNormal || base == kMultiNormalChol) && !kernel) {
          shape_errors(tag + " y/Sigma rows", family,
                       args(rect(3, 2), 4.5, rect(3, 2), scale(2)));
          shape_errors(tag + " y/Sigma cols", family,
                       args(rect(3, 2), 4.5, rect(3, 2), rect(3, 2)));
          if (base == kMultiNormal) {
            errors(tag + " Sigma 0x0", family,
                   args(MatD(0, 2), 4.5, MatD(0, 2), MatD(0, 0)));
            MatD asym = spd(3);
            asym(0, 1) += 0.5;
            errors(tag + " asymmetric", family,
                   args(rect(3, 2), 4.5, rect(3, 2), asym));
            MatD indef = spd(3);
            indef(2, 2) = -1.0;
            errors(tag + " indefinite", family,
                   args(rect(3, 2), 4.5, rect(3, 2), indef));
            // Stan Math factors the lower triangle. Here the two triangles
            // pass check_symmetric's 1e-8 tolerance, but their average is
            // indefinite where the lower triangle is not; and at 1e308,
            // Sigma + Sigma' would overflow.
            MatD near_sym(2, 2);
            near_sym << 1e-9, 9e-9, 0.0, 1e-9;
            MatD small_y(2, 2), small_mu(2, 2);
            small_y << 3e-5, -1e-5, 2e-5, 4e-5;
            small_mu << -1e-5, 2e-5, 1e-5, -3e-5;
            every_mask(tag + " triangles differ within tolerance", family,
                       args(small_y, 4.5, small_mu, near_sym));
            every_mask(tag + " Sigma 1e308", family,
                       args(MatD::Zero(1, 2), 4.5, MatD::Zero(1, 2),
                            MatD::Constant(1, 1, 1e308)));
            // Six zero observations at Sigma = 3e-308 give Sigma an adjoint
            // near -1e308, which dy + dy' in symmetric_lower's pullback
            // would double to -inf.
            every_mask(tag + " Sigma 3e-308", family,
                       args(MatD::Zero(1, 6), 4.5, MatD::Zero(1, 6),
                            MatD::Constant(1, 1, 3e-308)));
          } else {
            MatD upper = chol(spd(3));
            upper(0, 1) = 0.5;
            errors(tag + " upper", family,
                   args(rect(3, 2), 4.5, rect(3, 2), upper));
            MatD neg = chol(spd(3));
            neg(1, 1) = -0.5;
            errors(tag + " negative diagonal", family,
                   args(rect(3, 2), 4.5, rect(3, 2), neg));
          }
        }
        if (is_array(ty) && is_array(tmu))
          shape_errors(tag + " 2 vs 3 vectors", family,
                       args(rect(3, 2), 4.5, rect(3, 3), scale(3)));
        // An empty array beside a vector: multi_student_t reads y[0] (or
        // mu[0]) of the empty array, which is undefined, so Stan Math is
        // not called there. The stdlib returns 0.
        const bool reads_empty =
            base == kMultiStudentT && !(is_array(ty) && is_array(tmu));
        if (is_array(ty) && !reads_empty) {
          errors(tag + " y empty", family,
                 args(MatD(3, 0), 4.5, rect(3, 2), scale(3)));
          if (!three_argument(base))
            errors(tag + " y empty, nu<=0", family,
                   args(MatD(3, 0), -1.0, rect(3, 2), scale(3)));
        }
        if (is_array(tmu) && !reads_empty)
          errors(tag + " mu empty", family,
                 args(rect(3, 2), 4.5, MatD(3, 0), scale(3)));
        if (is_array(ty) && is_array(tmu))
          errors(tag + " both empty", family,
                 args(MatD(3, 0), 4.5, MatD(3, 0), scale(3)));
        MatD bad_mu = rect(3, 2);
        bad_mu(2, bad_mu.cols() - 1) = kInf;
        errors(tag + " mu inf", family,
               args(rect(3, 2), 4.5, bad_mu, scale(3)));
        MatD bad_y = rect(3, 2);
        bad_y(1, bad_y.cols() - 1) = kNaN;
        errors(tag + " y nan", family, args(bad_y, 4.5, rect(3, 2), scale(3)));
      }
    }
  }
}

// Infinite observations, which the argument checks allow. Stan Math
// computes dot(y - mu, Sigma^-1 (y - mu)), whose terms can be infinities of
// both signs, so the log density is -inf or NaN depending on the signs of
// y, Sigma's off-diagonal entries and the 0 * inf of a zero entry. The
// stdlib's sum of squares would always be +inf; when it is, the stdlib
// computes Stan Math's form instead, and the log density must agree in
// class. The gradients at these points are not compared: Stan Math's
// hand-written partials give infinities where the stdlib's AD gives NaN,
// and the draw is rejected either way.
void infinite_observations() {
  const int family = overload_family(kMultiNormal, 'Y', 'V');
  MatD dense(2, 2), diag(2, 2), neg(2, 2), piv(2, 2);
  dense << 2, 1, 1, 2;
  diag << 2, 0, 0, 3;
  neg << 2, -1, -1, 2;
  piv << 1, 1, 1, 5;
  const auto col = [](double a, double b) {
    MatD m(2, 1);
    m << a, b;
    return m;
  };
  MatD two(2, 2);
  two << kInf, 0.5, 1.0, -0.3;
  const std::vector<std::pair<std::string, MatD>> ys = {
      {"[inf, 1]", col(kInf, 1)},        {"[1, inf]", col(1, kInf)},
      {"[-inf, 1]", col(-kInf, 1)},      {"[inf, inf]", col(kInf, kInf)},
      {"[inf, -inf]", col(kInf, -kInf)}, {"two vectors", two}};
  struct Case {
    std::string yn, sn;
    MatD y, sigma;
  };
  std::vector<Case> cases;
  for (const auto& [sn, sigma] : {std::pair<std::string, MatD>{"dense", dense},
                                  {"diagonal", diag},
                                  {"negative", neg},
                                  {"pivoting", piv}})
    for (const auto& [yn, y] : ys) cases.push_back({yn, sn, y, sigma});
  // Here the solve for z gives NaN, not +inf, and Stan Math gives -inf.
  MatD sigma3(3, 3), y3(3, 1);
  sigma3 << 11, -12, -9, -12, 19, 15, -9, 15, 18;
  y3 << -kInf, -1, 1;
  cases.push_back({"[-inf, -1, 1]", "3x3", y3, sigma3});
  for (const auto& [yn, sn, y, sigma] : cases)
    for (int mask : {0, 1, 4, 7})
      for (bool propto : {false, true}) {
        const std::vector<Arg> args = {Y(y), V(VecD::Zero(y.rows())), M(sigma)};
        const std::string at = "multi_normal y " + yn + " Sigma " + sn +
                               " mask " + std::to_string(mask) +
                               (propto ? " propto" : "");
        const Outcome want = run_stan_math(family, args, mask, propto);
        ++compared;
        const Outcome o = run_stanli(family, args, mask, propto);
        const bool same =
            o.status == want.status &&
            (o.lp == want.lp || (std::isnan(o.lp) && std::isnan(want.lp)));
        if (!same) {
          ++failures;
          std::printf(
              "FAIL %s: got status %d lp %.17g, want status %d lp %.17g\n",
              at.c_str(), o.status, o.lp, want.status, want.lp);
        }
      }
}

// multi_normal_cholesky over an array, with L a plain matrix parameter at
// L = I, y = {[1, 1]} and mu = 0. Stan Math gives L[1, 2] the gradient 1;
// the stdlib reads only the lower triangle and gives it 0 (see the comment
// in compare()). Every other entry matches Stan Math.
void upper_triangle_gradient() {
  const std::vector<Arg> args = {Y(MatD::Ones(2, 1)), V(VecD::Zero(2)),
                                 M(MatD::Identity(2, 2))};
  const int family = overload_family(kMultiNormalChol, 'Y', 'V');
  const size_t upper = (size_t)offset(args, 2) + 2;  // L[1, 2], column-major
  for (int mask : {4, 7}) {
    const std::string at =
        "multi_normal_cholesky L = I mask " + std::to_string(mask);
    const Outcome want = run_stan_math(family, args, mask, false);
    const Outcome got = run_stanli(family, args, mask, false);
    ++compared;
    if (want.status != 0 || got.status != 0 ||
        want.grad.size() != got.grad.size() || want.grad.size() <= upper) {
      ++failures;
      std::printf("FAIL %s: status %d and %d\n", at.c_str(), want.status,
                  got.status);
      continue;
    }
    if (want.grad[upper] != 1.0 || got.grad[upper] != 0.0) {
      ++failures;
      std::printf(
          "FAIL %s: L[1, 2] gradient got %.17g want 0 (Stan Math "
          "%.17g, want 1)\n",
          at.c_str(), got.grad[upper], want.grad[upper]);
    }
    for (size_t i = 0; i < want.grad.size(); ++i)
      if (i != upper && std::fabs(got.grad[i] - want.grad[i]) > kTol) {
        ++failures;
        std::printf("FAIL %s: gradient %zu got %.17g want %.17g\n", at.c_str(),
                    i, got.grad[i], want.grad[i]);
      }
    if (std::fabs(got.lp - want.lp) > kTol * std::fabs(want.lp)) {
      ++failures;
      std::printf("FAIL %s: lp got %.17g want %.17g\n", at.c_str(), got.lp,
                  want.lp);
    }
  }
}

// multinomial, multinomial_logit and dirichlet_multinomial on counts known
// only as the program runs (stdlib_runtime_counts.stan): the rows of Y in
// log_prob, whose loop stays rolled, and multinomial_rng draws in
// write_array, one with no trials. Both against Stan Math.
void runtime_counts() {
  namespace sm = stan::math;
  const std::string mir = slurp("tests/fixtures/stdlib_runtime_counts.mir");
  const std::string json = slurp("tests/fixtures/stdlib_runtime_counts.json");
  const stanli::DataMap data = stanli::DataMap::from_json(json);
  // Y with its first index fastest, as DataMap holds every array.
  const std::vector<int> ys = data.at("Y").i;
  const int K = 3;
  const int N = (int)ys.size() / K;
  const VecD beta = VecD::LinSpaced(K, -0.7, 0.9);
  const VecD log_alpha = VecD::LinSpaced(K, 0.4, -0.3);
  std::vector<double> q(beta.data(), beta.data() + K);
  q.insert(q.end(), log_alpha.data(), log_alpha.data() + K);
  const auto row = [&](int n) {
    std::vector<int> y;
    for (int i = 0; i < K; ++i) y.push_back(ys[(size_t)(n + N * i)]);
    return y;
  };
  const auto check = [&](const std::string& what, double got, double want,
                         double scale) {
    ++compared;
    if (!(std::fabs(got - want) <= kTol * std::max(1.0, scale))) {
      ++failures;
      std::printf("FAIL runtime counts %s: got %.17g want %.17g\n",
                  what.c_str(), got, want);
    }
  };

  // log_prob: each row with and without propto, as the model adds them.
  VecV b(K), la(K);
  for (int i = 0; i < K; ++i) {
    b(i) = beta(i);
    la(i) = log_alpha(i);
  }
  const VecV theta = sm::softmax(b);
  const VecV alpha = sm::exp(la);
  var want = 0;
  for (int n = 0; n < N; ++n) {
    const std::vector<int> y = row(n);
    want += sm::multinomial_lpmf<false>(y, theta) +
            sm::multinomial_logit_lpmf<false>(y, b) +
            sm::dirichlet_multinomial_lpmf<false>(y, alpha) +
            sm::multinomial_lpmf<true>(y, theta) +
            sm::multinomial_logit_lpmf<true>(y, b) +
            sm::dirichlet_multinomial_lpmf<true>(y, alpha);
  }
  want.grad();
  std::vector<double> want_grad;
  for (int i = 0; i < K; ++i) want_grad.push_back(b(i).adj());
  for (int i = 0; i < K; ++i) want_grad.push_back(la(i).adj());
  const double want_val = want.val();
  double scale = std::fabs(want_val);
  for (double g : want_grad) scale = std::max(scale, std::fabs(g));
  stan::math::recover_memory();

  stanli::CompiledModel cm = stanli::compile_model(mir, data);
  if (!cm.write_array || cm.write_array->truncated) {
    ++failures;
    std::printf("FAIL runtime counts: no write_array program\n");
    return;
  }
  stanli::Executor wa(std::move(cm.write_array->program));
  stanli::Executor ex(std::move(cm.program));
  std::copy(q.begin(), q.end(), ex.params_data());
  std::vector<double> grad(q.size());
  check("lp", ex.gradient(grad.data()), want_val, scale);
  for (size_t i = 0; i < grad.size(); ++i)
    check("gradient " + std::to_string(i), grad[i], want_grad[i], scale);

  // write_array: the lpmfs of the draws, against Stan Math on the counts
  // that were drawn.
  std::copy(q.begin(), q.end(), wa.params_data());
  stanli::WaRng rng(1234);
  wa.run_forward_only(stanli::EvalState{&rng});
  std::vector<double> out;
  for (const auto& col : cm.write_array->columns) {
    const double* p = std::as_const(wa).value_ptr(col.slot);
    out.insert(out.end(), p, p + col.len);
  }
  // beta, log_alpha, y_rep, z_rep, then the six lpmfs.
  if (out.size() != 18) {
    ++failures;
    std::printf("FAIL runtime counts: %zu write_array values\n", out.size());
    return;
  }
  const VecD theta_d = sm::softmax(beta);
  const VecD alpha_d = sm::exp(log_alpha);
  for (int draw = 0; draw < 2; ++draw) {
    std::vector<int> y;
    for (int i = 0; i < K; ++i) y.push_back((int)out[6 + 3 * draw + i]);
    const int trials = draw == 0 ? 4 : 0;
    ++compared;
    if (y[0] + y[1] + y[2] != trials) {
      ++failures;
      std::printf("FAIL runtime counts: draw %d has %d trials\n", draw,
                  y[0] + y[1] + y[2]);
    }
    const std::string at = draw == 0 ? "y_rep " : "z_rep ";
    const double* lp = out.data() + 12 + 3 * draw;
    const double mn = sm::multinomial_lpmf(y, theta_d);
    const double ml = sm::multinomial_logit_lpmf(y, beta);
    const double dm = sm::dirichlet_multinomial_lpmf(y, alpha_d);
    check(at + "multinomial", lp[0], mn, std::fabs(mn));
    check(at + "multinomial_logit", lp[1], ml, std::fabs(ml));
    check(at + "dirichlet_multinomial", lp[2], dm, std::fabs(dm));
  }
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--shard" && i + 1 < argc) {
      int idx = -1, count = 0;
      char extra = 0;
      if (std::sscanf(argv[++i], "%d/%d%c", &idx, &count, &extra) != 2 ||
          count <= 0 || idx < 0 || idx >= count) {
        std::fprintf(stderr, "invalid --shard argument: %s\n", argv[i]);
        return 2;
      }
      g_shard_index = idx;
      g_shard_count = count;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 2;
    }
  }
  wisharts();
  lkj_covs();
  multi_student_ts();
  multi_normal_precs();
  multi_normals();
  multinomials();
  categoricals();
  ordereds();
  dirichlets();
  lkjs();
  multi_gps();
  if (g_shard_index == 0) user_fatal_error();
  mv_overloads();
  if (g_shard_index == 0) infinite_observations();
  if (g_shard_index == 0) upper_triangle_gradient();
  if (g_shard_index == 0) categorical_zero_probability();
  if (g_shard_index == 0) ordered_one_cutpoint_vector();
  if (g_shard_index == 0) dirichlet_array_sizes();
  if (g_shard_index == 0) dirichlet_extreme_alpha();
  if (g_shard_index == 0) runtime_counts();
  if (propto_lp_diff_checked == 0) {
    ++failures;
    std::printf("FAIL: no propto lp_diff cases were checked\n");
  }
  std::printf(
      "compared %d cases (%d propto lp_diff, %d nonfinite-data propto lp "
      "omitted, shard %d/%d)\n",
      compared, propto_lp_diff_checked, propto_nonfinite_data_skipped,
      g_shard_index, g_shard_count);
  return finish("test_stdlib_matrix");
}
