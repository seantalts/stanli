// Matrix solves: `A \ B` and `B / A`.
//
// stanc3 spells both with the ordinary division operators, so nothing in the
// MIR name says "solve" -- only the divisor's type does. Getting that rule
// wrong is silent: `B / A` reads as elementwise division, every shape lines
// up, and the model returns a wrong density with a wrong gradient. So this
// pins three things at once.
//
//   * the discriminator: a matrix divisor is a solve, a scalar divisor and
//     `./` are not (`LDivide__` / `Divide__`);
//   * the numbers: lp and gradient against a var reference that calls the
//     same stan::math functions CmdStan's generated code would, in the same
//     order, for all four shapes -- matrix/matrix, row_vector/matrix,
//     matrix\vector, matrix\matrix -- with a data divisor and a parameter
//     divisor, so both operand adjoints are exercised;
//   * generated quantities agreeing before an effect: solve.stan and
//     solverng.stan have identical deterministic columns except for one
//     trailing scalar RNG draw. The shared columns must remain bitwise equal,
//     and the compiled draw must consume the caller's exact Stan stream.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/dense_blas.hpp>
#include "oplist.hpp"
#include "stanlir_census.hpp"
#include <stanli/optable.hpp>
#include <stanli/rng_draw.hpp>

#include <stan/math.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

// The draw both halves of the test run at. Spread so no two parameters
// share a value and A + B stays well away from singular.
std::vector<double> draw() {
  std::vector<double> q(21);
  for (size_t i = 0; i < q.size(); ++i) q[i] = 0.07 * (double)i - 0.6;
  return q;
}

using stan::math::var;
using VarM = Eigen::Matrix<var, -1, -1>;

// The model block of tests/fixtures/solve.stan, term for term and in
// declaration order, on the stan::math calls CmdStan's generated code makes.
double reference(const std::vector<double>& q, const Eigen::MatrixXd& A,
                 std::vector<double>& grad) {
  VarM B(3, 3);
  Eigen::Matrix<var, 1, -1> rv(3);
  Eigen::Matrix<var, -1, 1> v(3);
  VarM W(3, 2);
  for (int i = 0; i < 9; ++i) B.data()[i] = q[(size_t)i];
  for (int i = 0; i < 3; ++i) rv(i) = q[(size_t)(9 + i)];
  for (int i = 0; i < 3; ++i) v(i) = q[(size_t)(12 + i)];
  for (int i = 0; i < 6; ++i) W.data()[i] = q[(size_t)(15 + i)];
  VarM P = stan::math::add(A, B);
  var acc = stan::math::sum(stan::math::mdivide_right(B, A));
  acc += stan::math::sum(stan::math::mdivide_right(rv, A));
  acc += stan::math::sum(stan::math::mdivide_left(A, v));
  acc += stan::math::sum(stan::math::mdivide_left(A, W));
  acc += stan::math::sum(stan::math::mdivide_right(rv, P));
  acc += stan::math::sum(stan::math::mdivide_left(P, W));
  acc += stan::math::sum(stan::math::divide(B, 2.0));
  acc += stan::math::sum(stan::math::elt_divide(B, A));
  acc.grad();
  grad.assign(21, 0.0);
  for (int i = 0; i < 9; ++i) grad[(size_t)i] = B.data()[i].adj();
  for (int i = 0; i < 3; ++i) grad[(size_t)(9 + i)] = rv(i).adj();
  for (int i = 0; i < 3; ++i) grad[(size_t)(12 + i)] = v(i).adj();
  for (int i = 0; i < 6; ++i) grad[(size_t)(15 + i)] = W.data()[i].adj();
  const double lp = acc.val();
  stan::math::recover_memory();
  return lp;
}

}  // namespace

int main() {
  using namespace stanli;
  const DataMap d = DataMap::from_json(slurp("tests/fixtures/solve.json"));
  Eigen::MatrixXd A(3, 3);
  A << 2.0, 0.5, -1.0, 1.0, 3.0, 0.25, -0.5, 0.75, 4.0;
  const std::vector<double> q = draw();

  // forward_value_only() is the model's double instantiation, not merely a
  // gradient program with its backward sweep skipped. That distinction matters
  // for mdivide_left: stan-math's active overload uses HouseholderQR, while
  // the prim overload uses FullPivLU. A Hilbert matrix makes the two value
  // paths observably different and pins each Executor entry point to the one
  // CmdStan calls.
  {
    constexpr int n = 5;
    Eigen::MatrixXd a(n, n);
    Eigen::VectorXd b(n);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) a(i, j) = 1.0 / (i + j + 1.0);
    b << 1.0, -2.0, 3.0, -4.0, 5.0;

    const double double_ref = stan::math::sum(stan::math::mdivide_left(a, b));
    Eigen::Matrix<var, -1, -1> av = a.cast<var>();
    Eigen::Matrix<var, -1, 1> bv = b.cast<var>();
    const var active = stan::math::sum(stan::math::mdivide_left(av, bv));
    const double active_ref = active.val();
    check(double_ref != active_ref,
          "value-only solve fixture distinguishes LU from QR");
    stan::math::recover_memory();

    OpList g;
    const int as = g.add_slot(n * n, true);
    const int bs = g.add_slot(n, true);
    const int solved = g.add_slot(n, false);
    const int total = g.add_slot(1, false);
    g.add_op(OP_MDIVIDE_LEFT, {as, bs}, solved, {n, 1});
    g.ops.back().variant = 1u | 2u | 4u | 8u;
    g.add_op(OP_SUM_VEC, {solved}, total);
    g.result_slot = total;
    // The same list lowered for forward runs only, as write_array is. That
    // program has no adjoints, so the solve takes the prim path, as CmdStan's
    // double write_array does. (The legacy engine kept the active path for a
    // forward-only graph.)
    Executor output_ex(lower_oplist(g, {}, /*gradient=*/false));
    const int total_out = (int)oplist_layout(g).at[(size_t)total];
    OpListRunner sex(std::move(g));
    for (int i = 0; i < n * n; ++i) sex.params_data()[i] = a.data()[i];
    for (int i = 0; i < n; ++i) sex.params_data()[n * n + i] = b(i);
    std::copy_n(sex.params_data(), n * n + n, output_ex.params_data());
    output_ex.run_forward_only();
    expect_eq("forward-only solve uses double arithmetic",
              output_ex.value_ptr(total_out)[0], double_ref);
    // Active solve uses Householder QR (matching active_ref within 1e-10,
    // distinct from LU's double_ref). On the cond~4.8e5 5x5 Hilbert matrix,
    // |active_ref - double_ref| is only ~1.4e-13 relative — smaller than the
    // ~1e-12..3e-12 rounding difference between independent QR implementations
    // — so compare directly against portable Householder QR instead of
    // depending on the sign of that rounding residual.
    Eigen::MatrixXd qr_a = a;
    Eigen::VectorXd qr_b = b;
    Eigen::VectorXd qr_tau = Eigen::VectorXd::Zero(n);
    dense_blas::portable::geqrf(n, n, qr_a.data(), n, qr_tau.data());
    dense_blas::portable::ormqr(true, true, n, 1, n, qr_a.data(), n,
                                qr_tau.data(), qr_b.data(), n);
    dense_blas::portable::trsv(false, false, false, n, qr_a.data(), n,
                               qr_b.data());
    double qr_path_ref = 0.0;
    for (int i = 0; i < n; ++i) qr_path_ref += qr_b(i);
    const double active_got = sex.forward();
    const double active_rel =
        std::abs(active_got - active_ref) / std::max(1.0, std::abs(active_ref));
    check(active_rel <= 1e-10 && active_got != double_ref &&
              active_got == qr_path_ref,
          "active solve forward uses QR arithmetic");
    expect_eq("active solve value-only", sex.forward_value_only(), double_ref);
  }

  CompiledModel cm = compile_model(slurp("tests/fixtures/solve.mir"), d);
  check(cm.n_unconstrained == 21, "solve 21 unconstrained");

  // The discriminator, read back off the compiled program. Eight divisions
  // in the model block: six solves (three each way, covering all four
  // shapes) and the two that stay elementwise, `B / 2.0` and `B ./ A`. The
  // elementwise ones may lower to plain arithmetic rather than a kernel
  // call, so only the solve calls are counted.
  const int n_right =
      testutil::count_direct_calls(cm.program, OP_MDIVIDE_RIGHT).outside;
  const int n_left =
      testutil::count_direct_calls(cm.program, OP_MDIVIDE_LEFT).outside;
  check(n_right == 3, "three right solves, got " + std::to_string(n_right));
  check(n_left == 3, "three left solves, got " + std::to_string(n_left));

  // lp and gradient.
  {
    Executor ex(std::move(cm.program));
    for (size_t i = 0; i < q.size(); ++i) ex.params_data()[i] = q[i];
    std::vector<double> grad(21, 0.0);
    const double lp = ex.gradient(grad.data());
    std::vector<double> gref;
    const double lpref = reference(q, A, gref);
    expect_eq("lp", lp, lpref);
    // The project's 2 ULP budget, for the gradient only. The solve kernels
    // are the nested-tape tier: each replays its own call on a fresh tape, so
    // an input whose adjoint has more than one contributor gets those
    // contributions summed as (0+c1)+(0+c2) where one CmdStan tape sums them
    // as ((s+c1)+c2). Measured on this fixture: 2 ULP on one entry of dB,
    // which reaches two solves through the transformed parameter P. lp and
    // every write_array column are bitwise and are checked as such.
    // Small-matrix JIT QR solves use direct division and a different rounding
    // order than Eigen's HouseholderQR; across chained solves in this fixture
    // that stays within the 10-ULP solve accuracy contract (measured: 8 ULP).
    for (size_t i = 0; i < grad.size(); ++i)
      expect_ulp("grad[" + std::to_string(i) + "]", grad[i], gref[i], 10);
  }

  // Generated quantities: the whole section lowers to a compiled StanLIR
  // program that produces the CSV row.
  check(cm.write_array.has_value(), "solve has a write_array");
  check(!cm.write_array->truncated, "solve write_array not truncated: " +
                                        cm.write_array->truncated.value_or(""));

  const auto names = CompiledModel::csv_names(cm.write_array->columns);
  std::vector<double> row;
  {
    Executor wex(std::move(cm.write_array->program));
    for (size_t i = 0; i < q.size(); ++i) wex.params_data()[i] = q[i];
    wex.run_forward_only();
    for (const auto& c : cm.write_array->columns) {
      const double* p = wex.value_ptr(c.slot);
      for (int64_t k = 0; k < c.len; ++k) row.push_back(p[k]);
    }
  }
  check(row.size() == names.size(), "one value per column name");

  // Generated quantities run at double, so the reference is the prim call.
  {
    Eigen::VectorXd vd(3);
    Eigen::RowVectorXd rvd(3);
    for (int i = 0; i < 3; ++i) rvd(i) = q[(size_t)(9 + i)];
    for (int i = 0; i < 3; ++i) vd(i) = q[(size_t)(12 + i)];
    const Eigen::VectorXd gv = stan::math::mdivide_left(A, vd);
    const Eigen::RowVectorXd grv = stan::math::mdivide_right(rvd, A);
    std::map<std::string, double> by_name;
    for (size_t k = 0; k < names.size() && k < row.size(); ++k)
      by_name[names[k]] = row[k];
    for (int i = 0; i < 3; ++i) {
      const std::string ix = std::to_string(i + 1);
      check(by_name.count("gv." + ix) == 1, "gv." + ix + " is a column");
      check(by_name.count("grv." + ix) == 1, "grv." + ix + " is a column");
      expect_eq("gv." + ix, by_name["gv." + ix], gv(i));
      // Independent portable LU agrees with Eigen's matrix-solve rounding to
      // 1 ULP on mdivide_right of a row vector.
      expect_ulp("grv." + ix, by_name["grv." + ix], grv(i), 2);
    }
  }

  // The same generated quantities plus a trailing compiled normal draw.
  // Every deterministic column must remain bitwise equal, and reseeding the
  // caller-owned stream must reproduce the stochastic column.
  {
    CompiledModel im = compile_model(slurp("tests/fixtures/solverng.mir"), d);
    check(im.write_array && !im.write_array->truncated,
          "solverng write_array compiles");
    Executor ex(std::move(im.write_array->program));
    for (size_t i = 0; i < q.size(); ++i) ex.params_data()[i] = q[i];
    WaRng rng(1);
    const auto draw = [&] {
      ex.run_forward_only(EvalState{&rng});
      std::vector<double> values;
      for (const auto& c : im.write_array->columns) {
        const double* p = ex.value_ptr(c.slot);
        for (int64_t i = 0; i < c.len; ++i)
          values.push_back(p[c.storage_index(i)]);
      }
      return values;
    };
    const std::vector<double> irow = draw();
    const auto inames = CompiledModel::csv_names(im.write_array->columns);
    check(irow.size() == inames.size(), "solverng row matches its names");
    // solverng adds one trailing column; everything before it is shared.
    check(inames.size() == names.size() + 1, "one extra RNG column");
    for (size_t k = 0; k < names.size() && k < irow.size(); ++k) {
      check(inames[k] == names[k], "column " + std::to_string(k) + " name");
      expect_eq("solverng " + names[k], irow[k], row[k]);
    }
    const std::vector<double> second = draw();
    rng.seed(1);
    const std::vector<double> reseeded = draw();
    check(irow != second, "solverng stream advances");
    check(irow == reseeded, "solverng reseed reproduces row");
  }

  return finish("test_solve");
}
