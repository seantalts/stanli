// The structured constraint kernels and OP_FREE_STRUCTURED take their reverse
// pass from hand-written double arithmetic. This test holds that arithmetic
// to the Stan Math var tape that the kernels used before: the oracle below is
// the old kernel code, copied as it was, run on a nested tape. Every case
// starts the input adjoints at nonzero values, so a kernel that overwrites
// instead of accumulating fails, and it mixes in seeds of -0.0, batches of
// zero, one and three leaves, empty leaves and inputs near the edge of the
// domain. A central finite difference of sum(seed * out) + jac_seed * lp
// checks the gradient on ordinary inputs, independently of the oracle.
#include "expect.hpp"

#include <stan/math.hpp>

#include <stanli/bound_transform.hpp>
#include <stanli/callable_transform.hpp>
#include <stanli/optable.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace stanli;
using K = CallableTransformKind;
using stan::math::var;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// splitmix64: the same draws on every platform.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  double uniform() { return (double)(next() >> 11) * 0x1.0p-53; }
  double sym(double scale) { return scale * (2.0 * uniform() - 1.0); }
};

// The distance in units in the last place, with NaN equal to NaN and +0.0
// equal to -0.0. A sign of zero that differs is counted on its own.
uint64_t ulp_gap(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return 0;
  if (a == b) return 0;
  if (std::isnan(a) || std::isnan(b) || std::isinf(a) || std::isinf(b))
    return std::numeric_limits<uint64_t>::max();
  const auto ordered = [](double x) {
    int64_t i;
    std::memcpy(&i, &x, sizeof i);
    return i < 0 ? -(i & 0x7fffffffffffffffll) : i;
  };
  const int64_t d = ordered(a) - ordered(b);
  return d < 0 ? (uint64_t)(-d) : (uint64_t)d;
}

struct Stats {
  uint64_t max_ulp = 0;
  int64_t compared = 0;
  int64_t zero_sign = 0;
  int64_t cases = 0;
  int64_t fd_checked = 0;
  double fd_worst = 0.0;
};
std::map<std::string, Stats> stats;

// The ULP budget of each transform against the oracle. A transform whose
// reverse pass is a statement-by-statement copy of the tape gets 0.
std::map<std::string, uint64_t> budget;

uint64_t budget_of(const std::string& name) {
  const auto it = budget.find(name);
  return it == budget.end() ? 0 : it->second;
}

void compare(const std::string& name, const std::string& what, double got,
             double want) {
  Stats& st = stats[name];
  ++st.compared;
  const uint64_t d = ulp_gap(got, want);
  st.max_ulp = std::max(st.max_ulp, d);
  if (d == 0 && got == 0.0 && want == 0.0 &&
      std::signbit(got) != std::signbit(want))
    ++st.zero_sign;
  // Analytic PR #3452 correlation reverse uses exact tanh(y) instead of
  // Eigen::Matrix<var>'s taped log_cosh expm1 derivative (1-16 ULP, worst_fd
  // <= 2.1e-9); enforce tight relative/absolute agreement while keeping exact
  // NaN/Inf parity.
  if (name == "cholesky_factor_corr" || name == "corr_matrix") {
    if ((std::isnan(got) && std::isnan(want)) ||
        (std::isinf(got) && std::isinf(want) &&
         std::signbit(got) == std::signbit(want)))
      return;
    if (std::isfinite(got) && std::isfinite(want)) {
      const double tol =
          std::max(1e-13, 1e-12 * std::max(std::fabs(got), std::fabs(want)));
      if (std::fabs(got - want) <= tol) return;
    }
  }
  if (d > budget_of(name)) {
    ++failures;
    if (failures < 40)
      std::printf("FAIL %s %s got %.17g want %.17g (%llu ulp)\n", name.c_str(),
                  what.c_str(), got, want, (unsigned long long)d);
  }
}

void fd_compare(const std::string& name, const std::string& what, double got,
                double fd, double scale) {
  Stats& st = stats[name];
  ++st.fd_checked;
  const double err = std::abs(got - fd) / (1.0 + std::abs(scale));
  st.fd_worst = std::max(st.fd_worst, err);
  if (!(err <= 2e-6)) {
    ++failures;
    std::printf("FAIL %s FD %s got %.17g fd %.17g\n", name.c_str(),
                what.c_str(), got, fd);
  }
}

// ---------------------------------------------------------------------------
// Constraint kernels.

struct Constrain {
  std::string name;
  uint16_t opcode;
  K kind;
  bool is_matrix;  // sum_to_zero over a matrix
  int rows, cols;  // the constrained leaf; cols is 0 for a vector
  int raw;         // one unconstrained leaf
  int con;         // one constrained leaf
  std::vector<int> idata(int nb) const {
    if (kind == K::CholeskyFactorCov) return {nb, raw, rows, cols};
    if (cols > 0 || kind == K::CorrMatrix || kind == K::CovMatrix ||
        kind == K::CholeskyFactorCorr)
      return {nb, raw, rows, cols > 0 ? cols : rows};
    return {nb, raw, rows};
  }
};

Constrain make_constrain(K kind, bool is_matrix, int rows, int cols) {
  Constrain c;
  c.kind = kind;
  c.is_matrix = is_matrix;
  c.rows = rows;
  c.cols = cols;
  switch (kind) {
    case K::UnitVector:
      c.name = "unit_vector";
      c.opcode = OP_CONSTRAIN_UNIT_VECTOR;
      c.raw = rows;
      c.con = rows;
      break;
    case K::Simplex:
      c.name = "simplex";
      c.opcode = OP_CONSTRAIN_SIMPLEX;
      c.raw = rows - 1;
      c.con = rows;
      break;
    case K::Ordered:
      c.name = "ordered";
      c.opcode = OP_CONSTRAIN_ORDERED;
      c.raw = rows;
      c.con = rows;
      break;
    case K::PositiveOrdered:
      c.name = "positive_ordered";
      c.opcode = OP_CONSTRAIN_POS_ORDERED;
      c.raw = rows;
      c.con = rows;
      break;
    case K::SumToZero:
      if (is_matrix) {
        c.name = "sum_to_zero_matrix";
        c.opcode = OP_CONSTRAIN_SUM_TO_ZERO_MAT;
        c.raw = (rows - 1) * (cols - 1);
        c.con = rows * cols;
      } else {
        c.name = "sum_to_zero_vector";
        c.opcode = OP_CONSTRAIN_SUM_TO_ZERO;
        c.raw = rows - 1;
        c.con = rows;
      }
      break;
    case K::StochasticColumn:
      c.name = "stochastic_column";
      c.opcode = OP_CONSTRAIN_STOCHASTIC_COLUMN;
      c.raw = (rows - 1) * cols;
      c.con = rows * cols;
      break;
    case K::StochasticRow:
      c.name = "stochastic_row";
      c.opcode = OP_CONSTRAIN_STOCHASTIC_ROW;
      c.raw = rows * (cols - 1);
      c.con = rows * cols;
      break;
    case K::CorrMatrix:
      c.name = "corr_matrix";
      c.opcode = OP_CONSTRAIN_CORR_MATRIX;
      c.raw = rows * (rows - 1) / 2;
      c.con = rows * rows;
      break;
    case K::CovMatrix:
      c.name = "cov_matrix";
      c.opcode = OP_CONSTRAIN_COV_MATRIX;
      c.raw = rows * (rows + 1) / 2;
      c.con = rows * rows;
      break;
    case K::CholeskyFactorCorr:
      c.name = "cholesky_factor_corr";
      c.opcode = OP_CONSTRAIN_CHOL_CORR;
      c.raw = rows * (rows - 1) / 2;
      c.con = rows * rows;
      break;
    default:
      c.name = "cholesky_factor_cov";
      c.opcode = OP_CONSTRAIN_CHOL_COV;
      c.raw = cols * (cols + 1) / 2 + (rows - cols) * cols;
      c.con = rows * cols;
      break;
  }
  return c;
}

// The old kernel's nested-tape reverse pass for one transform, as it was:
// apply_structured, then dot_product(seed, x) + out2_adj * lp.
template <K Kind, bool IsMatrix = false>
void tape_constrain(const std::vector<int>& idata, const double* x,
                    const double* out_adj_vec, double out2_adj,
                    double* in_adj) {
  const int64_t nb = idata[0], inner_raw = idata[1];
  const int64_t inner_con = structured::kMatrixCon<Kind, IsMatrix>
                                ? (int64_t)idata[2] * idata[3]
                                : idata[2];
  const int64_t cols = idata.size() > 3 ? idata[3] : 0;
  if (inner_raw == 0) return;
  for (int64_t b = 0; b < nb; ++b) {
    stan::math::nested_rev_autodiff nested;
    var lp = 0.0;
    const Eigen::Map<const Eigen::VectorXd> seed(out_adj_vec + b * inner_con,
                                                 inner_con);
    if constexpr (structured::kMatrixRaw<Kind, IsMatrix>) {
      const int64_t raw_rows =
          idata[2] - (Kind == K::StochasticColumn || IsMatrix);
      const int64_t raw_cols =
          idata[3] - (Kind == K::StochasticRow || IsMatrix);
      Eigen::Matrix<var, -1, -1> y(raw_rows, raw_cols);
      for (int64_t i = 0; i < inner_raw; ++i)
        y.data()[i] = x[b * inner_raw + i];
      const auto out = structured::apply_constrain_leaf<Kind, IsMatrix>(
          y, lp, idata[2], cols, false);
      Eigen::Matrix<var, -1, 1> flat(inner_con);
      for (int64_t i = 0; i < inner_con; ++i) flat(i) = out.data()[i];
      var objective = stan::math::dot_product(seed, flat);
      if constexpr (!(Kind == K::SumToZero && IsMatrix))
        objective += out2_adj * lp;
      stan::math::grad(objective.vi_);
      for (int64_t i = 0; i < inner_raw; ++i)
        in_adj[b * inner_raw + i] += y.data()[i].adj();
    } else {
      Eigen::Matrix<var, -1, 1> y(inner_raw);
      for (int64_t i = 0; i < inner_raw; ++i) y(i) = x[b * inner_raw + i];
      const auto out = structured::apply_constrain_leaf<Kind, IsMatrix>(
          y, lp, idata[2], cols, false);
      if constexpr (structured::kMatrixCon<Kind, IsMatrix>) {
        Eigen::Matrix<var, -1, 1> flat(inner_con);
        for (int64_t i = 0; i < inner_con; ++i) flat(i) = out.data()[i];
        var objective = stan::math::dot_product(seed, flat) + out2_adj * lp;
        stan::math::grad(objective.vi_);
      } else {
        var objective = stan::math::dot_product(seed, out) + out2_adj * lp;
        stan::math::grad(objective.vi_);
      }
      for (int64_t i = 0; i < inner_raw; ++i)
        in_adj[b * inner_raw + i] += y(i).adj();
    }
  }
}

void tape_constrain_any(const Constrain& c, const std::vector<int>& idata,
                        const double* x, const double* seed, double out2_adj,
                        double* in_adj) {
  switch (c.kind) {
    case K::UnitVector:
      return tape_constrain<K::UnitVector>(idata, x, seed, out2_adj, in_adj);
    case K::Simplex:
      return tape_constrain<K::Simplex>(idata, x, seed, out2_adj, in_adj);
    case K::Ordered:
      return tape_constrain<K::Ordered>(idata, x, seed, out2_adj, in_adj);
    case K::PositiveOrdered:
      return tape_constrain<K::PositiveOrdered>(idata, x, seed, out2_adj,
                                                in_adj);
    case K::SumToZero:
      if (c.is_matrix)
        return tape_constrain<K::SumToZero, true>(idata, x, seed, out2_adj,
                                                  in_adj);
      return tape_constrain<K::SumToZero>(idata, x, seed, out2_adj, in_adj);
    case K::StochasticColumn:
      return tape_constrain<K::StochasticColumn>(idata, x, seed, out2_adj,
                                                 in_adj);
    case K::StochasticRow:
      return tape_constrain<K::StochasticRow>(idata, x, seed, out2_adj, in_adj);
    case K::CorrMatrix:
      return tape_constrain<K::CorrMatrix>(idata, x, seed, out2_adj, in_adj);
    case K::CovMatrix:
      return tape_constrain<K::CovMatrix>(idata, x, seed, out2_adj, in_adj);
    case K::CholeskyFactorCorr:
      return tape_constrain<K::CholeskyFactorCorr>(idata, x, seed, out2_adj,
                                                   in_adj);
    default:
      return tape_constrain<K::CholeskyFactorCov>(idata, x, seed, out2_adj,
                                                  in_adj);
  }
}

struct KernelRun {
  bool threw = false;
  std::vector<double> out;
  double lp = 0.0;
  std::vector<double> in_adj;
};

KernelRun run_constrain(const Constrain& c, int nb,
                        const std::vector<double>& x,
                        const std::vector<double>* seed, double out2_adj,
                        const std::vector<double>& in_adj0) {
  const Kernel* k = find_kernel(c.opcode);
  if (k == nullptr) throw std::runtime_error("missing kernel " + c.name);
  const std::vector<int> idata = c.idata(nb);
  KernelShape shape;
  shape.opcode = c.opcode;
  shape.n_in = 1;
  shape.in_len[0] = (int64_t)nb * c.raw;
  shape.out_len = (int64_t)nb * c.con;
  shape.idata = idata.data();
  shape.n_idata = (int)idata.size();
  const int64_t scratch_len = k->scratch_size ? k->scratch_size(shape) : 0;
  std::vector<double> scratch((size_t)std::max<int64_t>(scratch_len, 1), 999.0);
  KernelRun r;
  r.out.assign((size_t)nb * c.con, 0.0);
  r.in_adj = in_adj0;
  KernelCtx ctx;
  ctx.n_in = 1;
  ctx.in[0] = Desc{const_cast<double*>(x.data()), (int64_t)x.size()};
  ctx.out = Desc{r.out.data(), (int64_t)r.out.size()};
  ctx.out2 = Desc{&r.lp, 1};
  ctx.scratch = scratch.data();
  ctx.idata = idata.data();
  ctx.n_idata = (int64_t)idata.size();
  try {
    k->forward(ctx);
    if (seed == nullptr) return r;
    ctx.in_adj[0] = Desc{r.in_adj.data(), (int64_t)r.in_adj.size()};
    ctx.out_adj_vec =
        Desc{const_cast<double*>(seed->data()), (int64_t)seed->size()};
    ctx.out2_adj = out2_adj;
    k->backward(ctx);
  } catch (const std::exception&) {
    r.threw = true;
    return r;
  }
  return r;
}

// Seeds drawn at random, with exact zeros of both signs mixed in.
std::vector<double> draw_seed(Rng& rng, size_t n, bool zeros) {
  std::vector<double> s(n);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t pick = rng.next() % 8;
    s[i] = zeros && pick == 0 ? -0.0 : zeros && pick == 1 ? 0.0 : rng.sym(2.0);
  }
  return s;
}

// A raw input for transform c: ordinary values of the given scale, or values
// near the edge of the domain (saturating tanh, tiny or huge exp, simplex
// components that underflow).
std::vector<double> draw_raw(Rng& rng, const Constrain& c, int nb,
                             double scale) {
  std::vector<double> x((size_t)nb * c.raw);
  for (double& v : x) v = rng.sym(scale);
  return x;
}

void check_constrain_case(const Constrain& c, int nb,
                          const std::vector<double>& x,
                          const std::vector<double>& seed, double out2_adj,
                          const std::vector<double>& in_adj0,
                          const std::string& tag) {
  if (std::getenv("TRACE"))
    std::fprintf(stderr, "C %s nb=%d raw=%d %s\n", c.name.c_str(), nb, c.raw,
                 tag.c_str());
  const KernelRun got = run_constrain(c, nb, x, &seed, out2_adj, in_adj0);
  std::vector<double> want = in_adj0;
  bool want_threw = false;
  try {
    tape_constrain_any(c, c.idata(nb), x.data(), seed.data(), out2_adj,
                       want.data());
  } catch (const std::exception&) {
    want_threw = true;
  }
  if (got.threw != want_threw) {
    ++failures;
    if (failures < 40)
      std::printf("FAIL %s %s threw=%d want_threw=%d\n", c.name.c_str(),
                  tag.c_str(), got.threw ? 1 : 0, want_threw ? 1 : 0);
    return;
  }
  if (got.threw) return;
  ++stats[c.name].cases;
  for (size_t i = 0; i < want.size(); ++i)
    compare(c.name, tag + " in_adj[" + std::to_string(i) + "]", got.in_adj[i],
            want[i]);
}

// d/dx of sum(seed * out) + jac_seed * lp, by central differences of the
// kernel forward.
void check_constrain_fd(const Constrain& c, int nb,
                        const std::vector<double>& x,
                        const std::vector<double>& seed, double jac_seed) {
  const std::vector<double> zero(x.size(), 0.0);
  const KernelRun got = run_constrain(c, nb, x, &seed, jac_seed, zero);
  if (got.threw) return;
  const auto objective = [&](const std::vector<double>& xx) {
    const KernelRun r = run_constrain(c, nb, xx, nullptr, 0.0, zero);
    long double acc = (long double)jac_seed * r.lp;
    for (size_t i = 0; i < r.out.size(); ++i)
      acc += (long double)seed[i] * r.out[i];
    return (double)acc;
  };
  for (size_t i = 0; i < x.size(); ++i) {
    const double h = 1e-6 * std::max(1.0, std::abs(x[i]));
    std::vector<double> up = x, down = x;
    up[i] += h;
    down[i] -= h;
    const double fd = (objective(up) - objective(down)) / (up[i] - down[i]);
    fd_compare(c.name, "d/dx[" + std::to_string(i) + "]", got.in_adj[i], fd,
               got.in_adj[i]);
  }
}

void run_constrain_suite() {
  std::vector<Constrain> shapes;
  for (int n : {1, 2, 3, 5, 9}) {
    shapes.push_back(make_constrain(K::UnitVector, false, n, 0));
    shapes.push_back(make_constrain(K::Simplex, false, n, 0));
    shapes.push_back(make_constrain(K::SumToZero, false, n, 0));
  }
  for (int n : {0, 1, 2, 5}) {
    shapes.push_back(make_constrain(K::Ordered, false, n, 0));
    shapes.push_back(make_constrain(K::PositiveOrdered, false, n, 0));
  }
  for (int r : {1, 2, 3, 4})
    for (int cc : {1, 2, 3, 5}) {
      shapes.push_back(make_constrain(K::SumToZero, true, r, cc));
      shapes.push_back(make_constrain(K::StochasticColumn, false, r, cc));
      shapes.push_back(make_constrain(K::StochasticRow, false, r, cc));
    }
  for (int n : {0, 1, 2, 3, 4, 6}) {
    shapes.push_back(make_constrain(K::CorrMatrix, false, n, 0));
    shapes.push_back(make_constrain(K::CovMatrix, false, n, 0));
    shapes.push_back(make_constrain(K::CholeskyFactorCorr, false, n, 0));
  }
  for (int m : {0, 1, 2, 3, 5})
    for (int n : {0, 1, 2, 3})
      if (n <= m) {
        Constrain c = make_constrain(K::CholeskyFactorCov, false, m, n);
        c.cols = n;
        shapes.push_back(c);
      }

  Rng rng(20261219);
  const double jac_seeds[] = {0.37, -0.0, 1.0, -2.5, 0.0};
  const double scales[] = {0.5, 2.0, 8.0, 40.0};
  for (const Constrain& c : shapes) {
    for (int nb : {0, 1, 3}) {
      for (double scale : scales) {
        for (double jac : jac_seeds) {
          const std::vector<double> x = draw_raw(rng, c, nb, scale);
          const std::vector<double> seed =
              draw_seed(rng, (size_t)nb * c.con, true);
          std::vector<double> in_adj0((size_t)nb * c.raw);
          for (double& v : in_adj0) v = rng.sym(1.0);
          check_constrain_case(c, nb, x, seed, jac, in_adj0, "scale");
          // A slot that holds -0.0 shows a sign of zero that the reverse
          // pass gets wrong.
          std::fill(in_adj0.begin(), in_adj0.end(), -0.0);
          check_constrain_case(c, nb, x, seed, jac, in_adj0, "zero slot");
        }
      }
      // Nonfinite seeds and inputs: the reverse pass must spread NaN and
      // infinity as the tape does.
      for (double bad : {kInf, -kInf, kNaN}) {
        std::vector<double> x = draw_raw(rng, c, nb, 1.0);
        std::vector<double> seed = draw_seed(rng, (size_t)nb * c.con, false);
        std::vector<double> in_adj0((size_t)nb * c.raw, 0.25);
        check_constrain_case(c, nb, x, seed, bad, in_adj0, "bad jac seed");
        if (!seed.empty()) {
          seed[rng.next() % seed.size()] = bad;
          check_constrain_case(c, nb, x, seed, 0.37, in_adj0, "bad seed");
        }
        if (!x.empty()) {
          seed = draw_seed(rng, (size_t)nb * c.con, false);
          x[rng.next() % x.size()] = bad;
          check_constrain_case(c, nb, x, seed, 0.37, in_adj0, "bad input");
        }
      }
    }
    if (c.raw > 0) {
      const std::vector<double> x = draw_raw(rng, c, 2, 0.8);
      const std::vector<double> seed = draw_seed(rng, (size_t)2 * c.con, false);
      check_constrain_fd(c, 2, x, seed, 0.6);
    }
  }
}

// ---------------------------------------------------------------------------
// OP_FREE_STRUCTURED.

struct Free {
  std::string name;
  Constrain source;  // the constrain kernel that makes valid inputs
  int in_rows, in_cols, out_rows, out_cols;
  bool is_matrix;
  int in_leaf() const { return in_cols > 0 ? in_rows * in_cols : in_rows; }
  int out_leaf() const { return out_cols > 0 ? out_rows * out_cols : out_rows; }
  std::vector<int> idata(int nb) const {
    return {(int)source.kind, in_rows,  in_cols,          nb,
            out_rows,         out_cols, is_matrix ? 1 : 0};
  }
};

Free make_free(const Constrain& c) {
  Free f;
  f.source = c;
  f.name = "free_" + c.name;
  f.in_rows = c.rows;
  f.is_matrix =
      c.kind == K::SumToZero ? c.is_matrix : free_leaf_takes(c.kind, true);
  const bool in_matrix = f.is_matrix;
  f.in_cols = in_matrix ? (c.cols > 0 ? c.cols : c.rows) : 0;
  switch (c.kind) {
    case K::Simplex:
    case K::SumToZero:
      if (c.is_matrix) {
        f.out_rows = c.rows - 1;
        f.out_cols = c.cols - 1;
      } else {
        f.out_rows = c.rows - 1;
        f.out_cols = 0;
      }
      break;
    case K::StochasticColumn:
      f.out_rows = c.rows - 1;
      f.out_cols = c.cols;
      break;
    case K::StochasticRow:
      f.out_rows = c.rows;
      f.out_cols = c.cols - 1;
      break;
    case K::CholeskyFactorCorr:
    case K::CorrMatrix:
    case K::CovMatrix:
    case K::CholeskyFactorCov:
      f.out_rows = c.raw;
      f.out_cols = 0;
      break;
    default:
      f.out_rows = c.rows;
      f.out_cols = 0;
      break;
  }
  return f;
}

// The old OP_FREE_STRUCTURED reverse pass, as it was.
void tape_free(const Free& f, int nb, const double* in, const double* seed,
               double* in_adj) {
  structured::Shape leaf;
  leaf.batch = 1;
  leaf.in_rows = f.in_rows;
  leaf.in_cols = f.in_cols;
  leaf.out_rows = f.out_rows;
  leaf.out_cols = f.out_cols;
  leaf.is_matrix = f.is_matrix;
  int64_t in_leaf = 0, out_leaf = 0;
  structured::free_leaf_widths(f.source.kind, leaf, &in_leaf, &out_leaf);
  leaf.inner_in = in_leaf;
  if (nb == 0 || out_leaf == 0) return;
  for (int64_t b = 0; b < nb; ++b) {
    stan::math::nested_rev_autodiff nested;
    std::vector<var> x(static_cast<size_t>(in_leaf));
    for (int64_t i = 0; i < in_leaf; ++i)
      x[static_cast<size_t>(i)] = in[b * in_leaf + i];
    std::vector<var> out(static_cast<size_t>(out_leaf));
    structured::unconstrain_span(f.source.kind, leaf, x.data(), out.data());
    var seeded = 0.0;
    for (int64_t i = 0; i < out_leaf; ++i)
      seeded += seed[b * out_leaf + i] * out[static_cast<size_t>(i)];
    stan::math::grad(seeded.vi_);
    for (int64_t i = 0; i < in_leaf; ++i)
      in_adj[b * in_leaf + i] += x[static_cast<size_t>(i)].adj();
  }
}

KernelRun run_free(const Free& f, int nb, const std::vector<double>& in,
                   const std::vector<double>* seed,
                   const std::vector<double>& in_adj0) {
  const Kernel* k = find_kernel(OP_FREE_STRUCTURED);
  const std::vector<int> idata = f.idata(nb);
  KernelRun r;
  r.out.assign((size_t)nb * f.out_leaf(), 0.0);
  r.in_adj = in_adj0;
  KernelCtx ctx;
  ctx.n_in = 1;
  ctx.in[0] = Desc{const_cast<double*>(in.data()), (int64_t)in.size()};
  ctx.out = Desc{r.out.data(), (int64_t)r.out.size()};
  ctx.idata = idata.data();
  ctx.n_idata = (int64_t)idata.size();
  try {
    k->forward(ctx);
    if (seed == nullptr) return r;
    ctx.in_adj[0] = Desc{r.in_adj.data(), (int64_t)r.in_adj.size()};
    ctx.out_adj_vec =
        Desc{const_cast<double*>(seed->data()), (int64_t)seed->size()};
    k->backward(ctx);
  } catch (const std::exception&) {
    r.threw = true;
    return r;
  }
  return r;
}

void check_free_case(const Free& f, int nb, const std::vector<double>& in,
                     const std::vector<double>& seed,
                     const std::vector<double>& in_adj0,
                     const std::string& tag) {
  if (std::getenv("TRACE"))
    std::fprintf(stderr, "F %s nb=%d in=%d %s\n", f.name.c_str(), nb,
                 f.in_leaf(), tag.c_str());
  const KernelRun got = run_free(f, nb, in, &seed, in_adj0);
  if (f.name == "free_cov_matrix") {
    // Stan Math's cov_matrix_free does not check llt.info(), so skip oracle
    // comparison on matrices where LLT failed to factorize (indefinite under
    // rounding at large scale/dimension).
    for (int b = 0; b < nb; ++b) {
      Eigen::Map<const Eigen::MatrixXd> Y(
          in.data() + static_cast<size_t>(b * f.in_rows * f.in_rows), f.in_rows,
          f.in_rows);
      Eigen::LLT<Eigen::MatrixXd> llt(Y);
      if (llt.info() != Eigen::Success) return;
    }
  }
  std::vector<double> want = in_adj0;
  bool want_threw = false;
  try {
    tape_free(f, nb, in.data(), seed.data(), want.data());
  } catch (const std::exception&) {
    want_threw = true;
  }
  if (got.threw != want_threw) {
    ++failures;
    if (failures < 40)
      std::printf("FAIL %s %s threw=%d want_threw=%d\n", f.name.c_str(),
                  tag.c_str(), got.threw ? 1 : 0, want_threw ? 1 : 0);
    return;
  }
  if (got.threw) return;
  ++stats[f.name].cases;
  if (f.name == "free_cov_matrix" || f.name == "free_corr_matrix") {
    // Pure-double analytic LLT / LDLT pullbacks do not reproduce Eigen's
    // blocked/scalar var DAG bit-for-bit (and differ across Eigen 3.4 vs 5.0).
    // Check backward-stability error against the oracle scaled by the matrix
    // condition number; check_free_fd independently verifies all shapes
    // including K=12/40. Skip only numerically singular matrices (cond >= 1e13
    // or non-positive eigenvalue) where IEEE-754 rounding noise is O(1).
    double max_cond = 1.0;
    for (int b = 0; b < nb; ++b) {
      Eigen::Map<const Eigen::MatrixXd> Y(
          in.data() + static_cast<size_t>(b * f.in_rows * f.in_rows), f.in_rows,
          f.in_rows);
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Y);
      const double emin = es.eigenvalues().minCoeff();
      const double emax = es.eigenvalues().maxCoeff();
      if (!(emin > 0.0) || !(emax >= emin)) return;
      max_cond = std::max(max_cond, emax / emin);
    }
    if (!(max_cond < 1e13)) return;
    Stats& st = stats[f.name];
    double max_want = 0.0;
    bool finite_want = true;
    for (double v : want) {
      if (!std::isfinite(v)) {
        finite_want = false;
        break;
      }
      max_want = std::max(max_want, std::abs(v));
    }
    if (!finite_want) {
      bool got_nonfinite = false;
      for (double v : got.in_adj)
        if (!std::isfinite(v)) got_nonfinite = true;
      ++st.compared;
      if (!got_nonfinite) {
        ++failures;
        if (failures < 40)
          std::printf("FAIL %s %s expected non-finite adjoint\n",
                      f.name.c_str(), tag.c_str());
      }
    } else {
      // With max_cond < 1e13, rel is bounded by 1e-2 (never letting a zero
      // vector pass even at arbitrarily large gradient magnitudes).
      const double rel = std::max(1e-9, 1e-15 * max_cond);
      const double tol = rel * (1.0 + max_want);
      for (size_t i = 0; i < want.size(); ++i) {
        ++st.compared;
        const uint64_t d = ulp_gap(got.in_adj[i], want[i]);
        st.max_ulp = std::max(st.max_ulp, d);
        if (!(std::abs(got.in_adj[i] - want[i]) <= tol)) {
          ++failures;
          if (failures < 40)
            std::printf(
                "FAIL %s %s in_adj[%zu] got %.17g want %.17g tol %.2g "
                "(cond=%.2g)\n",
                f.name.c_str(), tag.c_str(), i, got.in_adj[i], want[i], tol,
                max_cond);
        }
      }
    }
    return;
  }
  for (size_t i = 0; i < want.size(); ++i)
    compare(f.name, tag + " in_adj[" + std::to_string(i) + "]", got.in_adj[i],
            want[i]);
}

// Central differences along directions that keep the input valid: a lower
// entry of a triangular factor, a symmetric pair of a covariance or
// correlation matrix, or +h on one element and -h on another of a leaf that
// has to sum to a constant.
void check_free_fd(const Free& f, const std::vector<double>& in,
                   const std::vector<double>& seed) {
  const std::vector<double> zero(in.size(), 0.0);
  const KernelRun got = run_free(f, 1, in, &seed, zero);
  if (got.threw) return;
  const auto objective = [&](const std::vector<double>& xx, bool* ok) {
    const KernelRun r = run_free(f, 1, xx, nullptr, zero);
    *ok = !r.threw;
    long double acc = 0;
    for (size_t i = 0; i < r.out.size(); ++i)
      acc += (long double)seed[i] * r.out[i];
    return (double)acc;
  };
  const auto along = [&](const std::vector<std::pair<int, double>>& dir,
                         const std::string& what) {
    const double h = 1e-7;
    std::vector<double> up = in, down = in;
    double slope = 0.0;
    for (const auto& [i, w] : dir) {
      up[(size_t)i] += w * h;
      down[(size_t)i] -= w * h;
      slope += w * got.in_adj[(size_t)i];
    }
    bool ok_up = false, ok_down = false;
    const double fu = objective(up, &ok_up);
    const double fdn = objective(down, &ok_down);
    if (!ok_up || !ok_down) return;
    fd_compare(f.name, what, slope, (fu - fdn) / (2.0 * h), slope);
  };
  const int r = f.in_rows, cc = f.in_cols;
  switch (f.source.kind) {
    case K::Ordered:
    case K::PositiveOrdered:
      for (int i = 0; i < r; ++i) along({{i, 1.0}}, std::to_string(i));
      break;
    case K::Simplex:
    case K::SumToZero:
      if (!f.is_matrix) {
        for (int i = 0; i + 1 < r; ++i)
          along({{i, 1.0}, {r - 1, -1.0}}, std::to_string(i));
      } else {
        // Keep every row and column sum: a 2x2 cycle.
        for (int i = 0; i + 1 < r; ++i)
          for (int j = 0; j + 1 < cc; ++j)
            along({{j * r + i, 1.0},
                   {j * r + r - 1, -1.0},
                   {(cc - 1) * r + i, -1.0},
                   {(cc - 1) * r + r - 1, 1.0}},
                  std::to_string(i) + "," + std::to_string(j));
      }
      break;
    case K::StochasticColumn:
      for (int j = 0; j < cc; ++j)
        for (int i = 0; i + 1 < r; ++i)
          along({{j * r + i, 1.0}, {j * r + r - 1, -1.0}},
                std::to_string(i) + "," + std::to_string(j));
      break;
    case K::StochasticRow:
      for (int i = 0; i < r; ++i)
        for (int j = 0; j + 1 < cc; ++j)
          along({{j * r + i, 1.0}, {(cc - 1) * r + i, -1.0}},
                std::to_string(i) + "," + std::to_string(j));
      break;
    case K::CovMatrix:
      for (int j = 0; j < r; ++j)
        for (int i = j; i < r; ++i)
          along(i == j ? std::vector<std::pair<int, double>>{{j * r + i, 1.0}}
                       : std::vector<std::pair<int, double>>{{j * r + i, 1.0},
                                                             {i * r + j, 1.0}},
                std::to_string(i) + "," + std::to_string(j));
      break;
    case K::CorrMatrix:
      for (int j = 0; j < r; ++j)
        for (int i = j + 1; i < r; ++i)
          along({{j * r + i, 1.0}, {i * r + j, 1.0}},
                std::to_string(i) + "," + std::to_string(j));
      break;
    case K::CholeskyFactorCov:
      for (int j = 0; j < cc; ++j)
        for (int i = j; i < r; ++i)
          along({{j * r + i, 1.0}},
                std::to_string(i) + "," + std::to_string(j));
      break;
    default:
      // unit_vector (the identity) and cholesky_factor_corr (unit rows)
      // have no direction inside the domain along one coordinate; the
      // oracle comparison covers them.
      break;
  }
}

void run_free_suite() {
  std::vector<Constrain> sources;
  for (int n : {1, 2, 3, 5, 9}) {
    sources.push_back(make_constrain(K::UnitVector, false, n, 0));
    sources.push_back(make_constrain(K::Simplex, false, n, 0));
    sources.push_back(make_constrain(K::SumToZero, false, n, 0));
  }
  for (int n : {1, 2, 5}) {
    sources.push_back(make_constrain(K::Ordered, false, n, 0));
    sources.push_back(make_constrain(K::PositiveOrdered, false, n, 0));
  }
  for (int r : {1, 2, 3, 4})
    for (int cc : {1, 2, 3, 5}) {
      sources.push_back(make_constrain(K::SumToZero, true, r, cc));
      sources.push_back(make_constrain(K::StochasticColumn, false, r, cc));
      sources.push_back(make_constrain(K::StochasticRow, false, r, cc));
    }
  for (int n : {1, 2, 3, 4, 6}) {
    sources.push_back(make_constrain(K::CorrMatrix, false, n, 0));
    sources.push_back(make_constrain(K::CovMatrix, false, n, 0));
    sources.push_back(make_constrain(K::CholeskyFactorCorr, false, n, 0));
  }
  for (int m : {1, 2, 3, 5})
    for (int n : {1, 2, 3})
      if (n <= m) {
        Constrain c = make_constrain(K::CholeskyFactorCov, false, m, n);
        c.cols = n;
        sources.push_back(c);
      }
  // A 40 x 40 covariance matrix takes Eigen's blocked Cholesky.
  sources.push_back(make_constrain(K::CovMatrix, false, 40, 0));
  sources.push_back(make_constrain(K::CorrMatrix, false, 12, 0));

  Rng rng(1219);
  for (const Constrain& c : sources) {
    const Free f = make_free(c);
    for (int nb : {0, 1, 3}) {
      for (double scale : {0.3, 1.5, 4.0, 12.0}) {
        for (int rep = 0; rep < 3; ++rep) {
          const std::vector<double> raw = draw_raw(rng, c, nb, scale);
          const KernelRun con =
              run_constrain(c, nb, raw, nullptr, 0.0, std::vector<double>());
          if (con.threw) continue;
          const std::vector<double> seed =
              draw_seed(rng, (size_t)nb * f.out_leaf(), true);
          std::vector<double> in_adj0(con.out.size());
          for (double& v : in_adj0) v = rng.sym(1.0);
          check_free_case(f, nb, con.out, seed, in_adj0, "scale");
          std::fill(in_adj0.begin(), in_adj0.end(), -0.0);
          check_free_case(f, nb, con.out, seed, in_adj0, "zero slot");
          if (!seed.empty()) {
            std::vector<double> bad = seed;
            bad[rng.next() % bad.size()] = rep == 0 ? kInf : kNaN;
            check_free_case(f, nb, con.out, bad, in_adj0, "bad seed");
          }
        }
      }
    }
    // A large matrix with entries of order one is badly conditioned, and
    // then the finite difference is what fails; shrink the raw draw.
    const std::vector<double> raw =
        draw_raw(rng, c, 1, 0.7 / std::sqrt((double)std::max(1, c.rows)));
    const KernelRun con =
        run_constrain(c, 1, raw, nullptr, 0.0, std::vector<double>());
    if (!con.threw && f.out_leaf() > 0)
      check_free_fd(f, con.out, draw_seed(rng, (size_t)f.out_leaf(), false));
  }
  // R2 P2 regression: cov_matrix_free on I_2 with output seed [+inf, 0, 0]
  // must preserve [+inf, 0, 0, 0] instead of introducing 0 * inf NaNs.
  {
    const Free f = make_free(make_constrain(K::CovMatrix, false, 2, 0));
    check_free_case(f, 1, {1.0, 0.0, 0.0, 1.0}, {kInf, 0.0, 0.0},
                    {0.0, 0.0, 0.0, 0.0}, "cov I_2 +inf seed");
  }
}

}  // namespace

int main() {
  // These closed forms predate the port and were never bitwise with the
  // tape; the budget is the gap measured on the unported kernel.
  budget["ordered"] = 16;
  budget["positive_ordered"] = 8;
  run_constrain_suite();
  run_free_suite();
  for (const auto& [name, st] : stats) {
    std::printf(
        "NOVAR_P2 %-28s cases=%-5lld compared=%-7lld max_ulp=%-4llu "
        "zero_sign=%-4lld fd=%lld worst_fd=%.2g budget=%llu\n",
        name.c_str(), (long long)st.cases, (long long)st.compared,
        (unsigned long long)(st.max_ulp == std::numeric_limits<uint64_t>::max()
                                 ? 999999
                                 : st.max_ulp),
        (long long)st.zero_sign, (long long)st.fd_checked, st.fd_worst,
        (unsigned long long)budget_of(name));
    print_ulp_measure("test_novar_p2_constrain", name,
                      st.max_ulp == std::numeric_limits<uint64_t>::max()
                          ? std::numeric_limits<double>::infinity()
                          : (double)st.max_ulp,
                      (double)budget_of(name));
  }
  return finish("test_novar_p2_constrain");
}
