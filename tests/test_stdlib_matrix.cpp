// The matrix-argument densities (runtime/stdlib/matrix and the kernels that
// remain) against Stan Math, through the whole pipeline: the fixture
// stdlib_matrix_densities.stan (tests/gen_stdlib_matrix_fixture.py) lowered
// with data that picks the family, which arguments are parameters, and
// propto. For every activity mask and both normalizations, at several
// shapes, the log density and its gradient must agree with Stan Math called
// with the same var and double arguments; and for arguments that Stan Math
// rejects, the error class (std::domain_error or std::invalid_argument) and
// the message must be the same. The MIR interpreter (mir_interp.hpp), which
// runs the same Stan functions, must give the same log density and errors.
#include "expect.hpp"
#include "../tools/interp_oracle.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/rejection.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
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
};
constexpr int kSlots = 4;

struct Arg {
  char type = 'R';  // M matrix, V vector, R real
  MatD m;
  VecD v;
  double r = 0;
};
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

std::string data_json(int family, const std::vector<Arg>& args, int mask,
                      bool propto) {
  std::string s = "{\"family\":" + std::to_string(family) +
                  ",\"mask\":" + std::to_string(mask) +
                  ",\"propto\":" + (propto ? "1" : "0");
  for (int k = 0; k < kSlots; ++k) {
    const std::string n = std::to_string(k + 1);
    const bool has = k < (int)args.size();
    const Arg a = has ? args[(size_t)k] : Arg{};
    const MatD m = a.type == 'M' ? a.m : MatD(0, 0);
    const VecD v = a.type == 'V' ? a.v : VecD(0);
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
    if (a.type == 'M')
      for (Eigen::Index i = 0; i < a.m.size(); ++i) q.push_back(a.m.data()[i]);
    if (a.type == 'V')
      for (Eigen::Index i = 0; i < a.v.size(); ++i) q.push_back(a.v(i));
    q.push_back(a.type == 'R' ? a.r : 0.0);
  }
  return q;
}

// Where argument k's values sit in point().
int64_t offset(const std::vector<Arg>& args, int k) {
  int64_t at = 0;
  for (int j = 0; j < k; ++j) {
    const Arg& a = args[(size_t)j];
    at += (a.type == 'M' ? a.m.size() : a.type == 'V' ? a.v.size() : 0) + 1;
  }
  return at;
}

const std::string& fixture_mir() {
  static const std::string mir =
      slurp("tests/fixtures/stdlib_matrix_densities.mir");
  return mir;
}

Outcome run_stanli(int family, const std::vector<Arg>& args, int mask,
                   bool propto) {
  Outcome out;
  try {
    stanli::CompiledModel cm = stanli::compile_model(
        fixture_mir(),
        stanli::DataMap::from_json(data_json(family, args, mask, propto)));
    stanli::Executor ex(std::move(cm.program));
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

// The same through the MIR interpreter, on doubles: no gradient.
Outcome run_interp(int family, const std::vector<Arg>& args, int mask,
                   bool propto) {
  Outcome out;
  try {
    const auto m = stanli::oracle::prepare(
        fixture_mir(),
        stanli::DataMap::from_json(data_json(family, args, mask, propto)), 1);
    out.lp = stanli::oracle::evaluate(*m, point(args), false).lp;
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

// Calls f with argument a bound as var (active) or double, collecting the
// vars in `vars` in storage order.
template <typename F>
void bind(const Arg& a, bool active, std::vector<var>* vars, F&& f) {
  if (a.type == 'R') {
    if (active) {
      var x = a.r;
      vars->push_back(x);
      f(x);
    } else {
      f(a.r);
    }
  } else if (a.type == 'V') {
    if (active) {
      VecV x(a.v.size());
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        x(i) = a.v(i);
        vars->push_back(x(i));
      }
      f(x);
    } else {
      f(a.v);
    }
  } else {
    if (active) {
      MatV x(a.m.rows(), a.m.cols());
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        x.data()[i] = a.m.data()[i];
        vars->push_back(x.data()[i]);
      }
      f(x);
    } else {
      f(a.m);
    }
  }
}

// The argument types of a signature: M matrix, V vector, R real.
template <typename T>
constexpr char kind() {
  using U = std::decay_t<T>;
  if constexpr (std::is_arithmetic_v<U> || std::is_same_v<U, var>)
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
    if constexpr (kind<A>() == 'M' && kind<B>() == 'M' && kind<C>() == 'V') {
      if (family == kMultiGp) return sm::multi_gp_lpdf<P>(a, b, c);
      if (family == kMultiGpChol) return sm::multi_gp_cholesky_lpdf<P>(a, b, c);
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
    const auto on = [&](int k) { return ((mask >> k) & 1) != 0; };
    if (args.size() == 2) {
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
      const Arg& x = args[(size_t)k];
      const int64_t n = x.type == 'M'   ? x.m.size()
                        : x.type == 'V' ? x.v.size()
                                        : 1;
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
                        "lkj_cov"};

int compared = 0;

// Relative to the largest magnitude among the values compared: the terms
// may add in another order than Stan Math's.
constexpr double kTol = 1e-12;

void compare(const std::string& what, int family, const std::vector<Arg>& args,
             int mask, bool propto) {
  const std::string at = std::string(kNames[family]) + " " + what + " mask " +
                         std::to_string(mask) + (propto ? " propto" : "");
  const Outcome got = run_stanli(family, args, mask, propto);
  const Outcome want = run_stan_math(family, args, mask, propto);
  const Outcome interp = run_interp(family, args, mask, propto);
  ++compared;
  if (interp.status != want.status || interp.message != want.message) {
    ++failures;
    std::printf(
        "FAIL %s interpreted: got status %d \"%s\", want status %d "
        "\"%s\"\n",
        at.c_str(), interp.status, interp.message.c_str(), want.status,
        want.message.c_str());
  }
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
  if (!near(got.lp, want.lp)) {
    ++failures;
    std::printf("FAIL %s: lp got %.17g want %.17g\n", at.c_str(), got.lp,
                want.lp);
  }
  if (interp.status == 0 && !near(interp.lp, want.lp)) {
    ++failures;
    std::printf("FAIL %s interpreted: lp got %.17g want %.17g\n", at.c_str(),
                interp.lp, want.lp);
  }
  for (size_t i = 0; i < want.grad.size() && i < got.grad.size(); ++i)
    if (!near(got.grad[i], want.grad[i])) {
      ++failures;
      std::printf("FAIL %s: gradient %zu got %.17g want %.17g\n", at.c_str(), i,
                  got.grad[i], want.grad[i]);
    }
}

void every_mask(const std::string& what, int family,
                const std::vector<Arg>& args) {
  for (int mask = 0; mask < (1 << args.size()); ++mask)
    for (bool propto : {false, true}) compare(what, family, args, mask, propto);
}

// Errors: with every argument data and with every argument a parameter.
void errors(const std::string& what, int family, const std::vector<Arg>& args) {
  for (int mask : {0, (1 << args.size()) - 1})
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
// a FatalError in both engines: only the density's own fatal_error() is
// std::invalid_argument (stdlib_mir.hpp).
void user_fatal_error() {
  const std::string mir = slurp("tests/fixtures/stdlib_matrix_fatal_error.mir");
  const auto run = [&](const char* what, double l11, double eta,
                       const std::string& want) {
    const std::string data = "{\"L\":[[" + number(l11) + ",0],[0.6,0.8]]}";
    for (bool interpreted : {false, true}) {
      const std::string at = std::string("user fatal_error ") + what +
                             (interpreted ? " interpreted" : "");
      std::string got = "value";
      try {
        if (interpreted) {
          const auto m =
              stanli::oracle::prepare(mir, stanli::DataMap::from_json(data), 1);
          stanli::oracle::evaluate(*m, {eta}, false);
        } else {
          stanli::CompiledModel cm =
              stanli::compile_model(mir, stanli::DataMap::from_json(data));
          stanli::Executor ex(std::move(cm.program));
          ex.params_data()[0] = eta;
          std::vector<double> grad(1);
          ex.gradient(grad.data());
        }
      } catch (const stanli::FatalError& e) {
        got = std::string("FatalError: ") + e.what();
      } catch (const std::exception& e) {
        got = std::string("other: ") + e.what();
      }
      ++compared;
      if (got != want) {
        ++failures;
        std::printf("FAIL %s: got \"%s\", want \"%s\"\n", at.c_str(),
                    got.c_str(), want.c_str());
      }
    }
  };
  run("none", 1, 2, "value");
  // Known when the model is lowered with the data.
  run("data", 2, 2, "FatalError: checked: L[1, 1] is 2 and eta is 2");
  // Known only when the gradient runs.
  run("parameter", 1, 6, "FatalError: checked: L[1, 1] is 1 and eta is 6");
}

}  // namespace

int main() {
  wisharts();
  lkjs();
  multi_gps();
  user_fatal_error();
  std::printf("compared %d cases\n", compared);
  return finish("test_stdlib_matrix");
}
