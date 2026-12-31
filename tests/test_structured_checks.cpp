// Structured declaration checks against the exact Stan Math validators.
//
// These are not parameter transforms: stanc emits FnCheck after a data,
// transformed-parameter, or generated-quantity declaration. The value may be
// an array, whose JSON/interpreter storage interleaves leaves even though the
// lowered program keeps each leaf contiguous.
#include "env_helpers.hpp"
#include "test_helpers.hpp"
#include "portable_mir_writer.hpp"

#include <stan/math.hpp>

#include <stanli/compile.hpp>
#include <stanli/container_shape.hpp>
#include <stanli/math_checks.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using stanli::CompiledModel;
using stanli::DataMap;
using stanli::Executor;
using stanli::mir::Expr;
using stanli::mir::Stmt;
using stanli::mir::Transform;
using stanli::mir::UnsizedLeaf;

int failures = 0;

void check(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::printf("FAIL %s\n", what.c_str());
}

using stanli_test::slurp;

enum class Outcome { Accepted, Domain, Invalid, Other };

Outcome outcome(const std::function<void()>& f) {
  try {
    f();
    return Outcome::Accepted;
  } catch (const std::domain_error&) {
    return Outcome::Domain;
  } catch (const std::invalid_argument&) {
    return Outcome::Invalid;
  } catch (const std::exception&) {
    return Outcome::Other;
  }
}

Expr var(std::string name, UnsizedLeaf leaf, uint8_t depth = 0) {
  Expr e;
  e.kind = Expr::Var;
  e.name = std::move(name);
  e.unsized = {depth, leaf};
  return e;
}

Stmt structured_check(Transform::Kind kind, UnsizedLeaf leaf,
                      uint8_t depth = 0) {
  Stmt s;
  s.kind = Stmt::NRFunApp;
  s.fn_name = "FnCheck";
  s.fn_lib = stanli::mir::Expr::Lib::Internal;
  s.check_var_name = "x";
  Transform t;
  t.kind = kind;
  s.check_transform = std::move(t);
  s.fn_args = {var("x", leaf, depth)};
  return s;
}

void run_prepare_stmt(const std::vector<Stmt>& body,
                      const stanli::ir::OuterValue& x_view,
                      const std::vector<double>& x_vals) {
  stanli::ir::PrepareDataOptions opts;
  opts.bind_data = [&](const std::string& name, stanli::ir::OuterValue* view,
                       std::vector<double>* vals) {
    if (name != "x") return false;
    *view = x_view;
    *vals = x_vals;
    return true;
  };
  const auto res =
      stanli::ir::lower_mir_prepare_data(body, 0, body.size(), opts);
  if (!res.ok) throw std::runtime_error(res.why);
  if (res.needs_run && res.program) {
    stanli::ir::StanLirRunner run(res.program);
    std::vector<double> out((size_t)res.program->n_outputs());
    run.forward_values(nullptr, out.empty() ? nullptr : out.data());
  }
}

struct LeafCase {
  const char* name;
  Transform::Kind kind;
  UnsizedLeaf leaf;
  int64_t rows;
  int64_t cols;
  std::vector<double> good;
  std::vector<double> bad;
};

Outcome stan_outcome(const LeafCase& c, const std::vector<double>& x) {
  return outcome([&] {
    const double zero = 0.0;
    const double* p = x.empty() ? &zero : x.data();
    Eigen::Map<const Eigen::VectorXd> v(p, (Eigen::Index)c.rows);
    Eigen::Map<const Eigen::MatrixXd> m(p, (Eigen::Index)c.rows,
                                        (Eigen::Index)c.cols);
    switch (c.kind) {
      case Transform::Simplex:
        stan::math::check_simplex("oracle", c.name, v);
        return;
      case Transform::Ordered:
        stan::math::check_ordered("oracle", c.name, v);
        return;
      case Transform::PositiveOrdered:
        stan::math::check_positive_ordered("oracle", c.name, v);
        return;
      case Transform::UnitVector:
        stan::math::check_unit_vector("oracle", c.name, v);
        return;
      case Transform::SumToZero:
        if (c.leaf == UnsizedLeaf::Matrix)
          stan::math::check_sum_to_zero("oracle", c.name, m);
        else
          stan::math::check_sum_to_zero("oracle", c.name, v);
        return;
      case Transform::CholeskyCorr:
        stan::math::check_cholesky_factor_corr("oracle", c.name, m);
        return;
      case Transform::Correlation:
        stan::math::check_corr_matrix("oracle", c.name, m);
        return;
      case Transform::Covariance:
        stan::math::check_cov_matrix("oracle", c.name, m);
        return;
      case Transform::CholeskyCov:
        stan::math::check_cholesky_factor("oracle", c.name, m);
        return;
      case Transform::StochasticColumn:
        stan::math::check_stochastic_column("oracle", c.name, m);
        return;
      case Transform::StochasticRow:
        stan::math::check_stochastic_row("oracle", c.name, m);
        return;
      default:
        throw std::logic_error("non-structured oracle kind");
    }
  });
}

Outcome stanlir_outcome(const LeafCase& c, const std::vector<double>& x) {
  stanli::ir::OuterValue view;
  view.active = false;
  view.static_var = false;
  if (c.leaf == UnsizedLeaf::Matrix) {
    view.kind = stanli::ViewKind::Matrix;
    view.rows = c.rows;
    view.cols = c.cols;
    view.len = c.rows * c.cols;
    view.dims = {c.rows, c.cols};
  } else {
    view.kind = stanli::ViewKind::Vector;
    view.len = c.rows;
    view.dims = {c.rows};
  }
  const Stmt s = structured_check(c.kind, c.leaf);
  return outcome([&] { run_prepare_stmt({s}, view, x); });
}

void test_leaf_oracles() {
  const std::vector<LeafCase> cases{
      {"simplex",
       Transform::Simplex,
       UnsizedLeaf::Vector,
       3,
       1,
       {0.2, 0.3, 0.5},
       {0.2, 0.3, 0.6}},
      {"ordered",
       Transform::Ordered,
       UnsizedLeaf::Vector,
       3,
       1,
       {0, 1, 2},
       {0, 0, 2}},
      {"positive_ordered",
       Transform::PositiveOrdered,
       UnsizedLeaf::Vector,
       3,
       1,
       {0.5, 1, 2},
       {-1, 1, 2}},
      {"unit_vector",
       Transform::UnitVector,
       UnsizedLeaf::Vector,
       3,
       1,
       {1, 0, 0},
       {1, 1, 0}},
      {"sum_to_zero_vector",
       Transform::SumToZero,
       UnsizedLeaf::Vector,
       3,
       1,
       {1, -1, 0},
       {1, 0, 0}},
      {"cholesky_corr",
       Transform::CholeskyCorr,
       UnsizedLeaf::Matrix,
       2,
       2,
       {1, 0, 0, 1},
       {1, 0, 0.1, std::sqrt(0.99)}},
      {"corr",
       Transform::Correlation,
       UnsizedLeaf::Matrix,
       2,
       2,
       {1, 0, 0, 1},
       {0.9, 0, 0, 1}},
      {"cov",
       Transform::Covariance,
       UnsizedLeaf::Matrix,
       2,
       2,
       {1, 0, 0, 1},
       {1, 0, 1, 1}},
      {"cholesky_cov",
       Transform::CholeskyCov,
       UnsizedLeaf::Matrix,
       3,
       2,
       {1, 0, 0, 0, 1, 0},
       {1, 0, 0, 0.2, 1, 0}},
      {"column_stochastic_matrix",
       Transform::StochasticColumn,
       UnsizedLeaf::Matrix,
       2,
       2,
       {0.3, 0.7, 0.5, 0.5},
       {0.3, 0.8, 0.5, 0.5}},
      {"row_stochastic_matrix",
       Transform::StochasticRow,
       UnsizedLeaf::Matrix,
       2,
       2,
       {0.3, 0.5, 0.7, 0.5},
       {0.3, 0.5, 0.8, 0.5}},
      // Stan Math checks the grand matrix total, not each row/column.
      {"sum_to_zero_matrix",
       Transform::SumToZero,
       UnsizedLeaf::Matrix,
       2,
       2,
       {1, -3, 2, 0},
       {1, -3, 2, 1}},
  };

  for (const auto& c : cases) {
    const Outcome good = stan_outcome(c, c.good);
    const Outcome bad = stan_outcome(c, c.bad);
    check(good == Outcome::Accepted, std::string(c.name) + " oracle good");
    check(bad != Outcome::Accepted, std::string(c.name) + " oracle bad");
    check(stanlir_outcome(c, c.good) == good,
          std::string(c.name) + " StanLIR good parity");
    check(stanlir_outcome(c, c.bad) == bad,
          std::string(c.name) + " StanLIR bad parity");

    std::vector<double> nan = c.good;
    if (!nan.empty()) nan[0] = std::numeric_limits<double>::quiet_NaN();
    check(stanlir_outcome(c, nan) == stan_outcome(c, nan),
          std::string(c.name) + " StanLIR NaN parity");
  }

  // Tolerance is owned by Stan Math; StanLIR must match its exact boundary.
  LeafCase simplex = cases[0];
  simplex.good = {0.2, 0.3, 0.5 + 0.5e-8};
  simplex.bad = {0.2, 0.3, 0.5 + 2e-8};
  check(stanlir_outcome(simplex, simplex.good) ==
            stan_outcome(simplex, simplex.good),
        "simplex tolerance accepted parity");
  check(stanlir_outcome(simplex, simplex.bad) ==
            stan_outcome(simplex, simplex.bad),
        "simplex tolerance rejected parity");

  // Zero-leaf behavior intentionally differs by transform; pin the exact
  // direct Stan Math result rather than imposing a blanket rule.
  for (LeafCase c : cases) {
    c.rows = 0;
    c.cols = c.leaf == UnsizedLeaf::Matrix ? 0 : 1;
    c.good.clear();
    check(stanlir_outcome(c, c.good) == stan_outcome(c, c.good),
          std::string(c.name) + " zero-leaf parity");
  }

  for (const auto& shape : {std::pair<int64_t, int64_t>{1, 3}, {3, 1}}) {
    LeafCase thin{"thin_sum_to_zero", Transform::SumToZero, UnsizedLeaf::Matrix,
                  shape.first,        shape.second,         {1, -1, 0},
                  {1, 0, 0}};
    check(stanlir_outcome(thin, thin.good) == stan_outcome(thin, thin.good),
          "thin sum-to-zero matrix accepted parity");
    check(stanlir_outcome(thin, thin.bad) == stan_outcome(thin, thin.bad),
          "thin sum-to-zero matrix rejected parity");
  }
}

void test_nested_layout_and_malformed() {
  const std::vector<int64_t> dims{2, 3, 3};
  constexpr int64_t batch = 6;
  auto encoded = [&](int invalid_leaf) {
    std::vector<double> physical(18);
    for (int64_t leaf = 0; leaf < batch; ++leaf) {
      const int64_t i = leaf / 3;
      const int64_t j = leaf % 3;
      const int64_t outer_serial = i + 2 * j;
      const double a = 0.1 + 0.01 * (double)leaf;
      const double bump = leaf == invalid_leaf ? 0.1 : 0.0;
      const double values[3] = {a, 0.2, 0.8 - a + bump};
      for (int64_t k = 0; k < 3; ++k)
        physical[(size_t)(outer_serial + batch * k)] = values[k];
    }
    return physical;
  };

  const Stmt nested =
      structured_check(Transform::Simplex, UnsizedLeaf::Vector, 2);
  auto run = [&](std::vector<double> x, std::vector<int64_t> shape) {
    stanli::ir::OuterValue view;
    view.kind = stanli::ViewKind::Array;
    view.leaf = stanli::ViewKind::Vector;
    view.dims = shape;
    view.len = stanli::checked_container_size(shape, "nested");
    view.active = false;
    view.static_var = false;
    const auto graph_x = x.empty() ? std::vector<double>{}
                                   : stanli::graph_container_order(x, shape, 2);
    return outcome([&] { run_prepare_stmt({nested}, view, graph_x); });
  };
  check(run(encoded(-1), dims) == Outcome::Accepted,
        "nested simplex leaves are gathered in Stan order");

  {
    stanli::ir::OuterValue view;
    view.kind = stanli::ViewKind::Array;
    view.leaf = stanli::ViewKind::Vector;
    view.dims = dims;
    view.len = 18;
    view.active = false;
    view.static_var = false;
    const auto graph_bad = stanli::graph_container_order(encoded(1), dims, 2);
    bool named_second = false;
    try {
      run_prepare_stmt({nested}, view, graph_bad);
    } catch (const std::domain_error& e) {
      named_second = std::string(e.what()).find("x[1][2]") != std::string::npos;
    }
    check(named_second, "nested structured checks retain leaf order and name");
  }
  check(run({}, {2, 0, 3}) == Outcome::Accepted,
        "zero middle array extent executes no leaf checks");

  stanli::StructuredCheckSpec empty_outer;
  empty_outer.kind = Transform::Simplex;
  empty_outer.leaf = stanli::StructuredLeaf::Vector;
  empty_outer.storage = stanli::StructuredStorage::FirstIndexFast;
  empty_outer.name = "empty";
  empty_outer.dims = {0, std::numeric_limits<int64_t>::max()};
  check(outcome([&] {
          stanli::check_structured_value(nullptr, 0, empty_outer);
        }) == Outcome::Accepted,
        "zero outer batch does not allocate one leaf's scratch storage");

  stanli::StructuredCheckSpec lowered_spec;
  lowered_spec.kind = Transform::Simplex;
  lowered_spec.leaf = stanli::StructuredLeaf::Vector;
  lowered_spec.storage = stanli::StructuredStorage::ContiguousLeaves;
  lowered_spec.name = "x";
  lowered_spec.dims = dims;
  std::vector<double> contiguous;
  for (int64_t leaf = 0; leaf < batch; ++leaf) {
    const double a = 0.1 + 0.01 * (double)leaf;
    contiguous.insert(contiguous.end(), {a, 0.2, 0.8 - a});
  }
  check(outcome([&] {
          stanli::check_structured_value(
              contiguous.data(), (int64_t)contiguous.size(), lowered_spec);
        }) == Outcome::Accepted,
        "contiguous lowered nested structured leaves are accepted");
  contiguous[3 + 2] += 0.1;
  bool lowered_named_second = false;
  try {
    stanli::check_structured_value(contiguous.data(),
                                   (int64_t)contiguous.size(), lowered_spec);
  } catch (const std::domain_error& e) {
    lowered_named_second =
        std::string(e.what()).find("x[1][2]") != std::string::npos;
  }
  check(lowered_named_second,
        "contiguous lowered nested leaves retain failure order and name");

  {
    Stmt wrong_arity = nested;
    wrong_arity.fn_args.push_back(var("x", UnsizedLeaf::Vector, 2));
    stanli::ir::OuterValue view;
    view.kind = stanli::ViewKind::Array;
    view.leaf = stanli::ViewKind::Vector;
    view.dims = dims;
    view.len = 18;
    view.active = false;
    view.static_var = false;
    const auto graph_ok = stanli::graph_container_order(encoded(-1), dims, 2);
    check(outcome([&] { run_prepare_stmt({wrong_arity}, view, graph_ok); }) ==
              Outcome::Other,
          "structured check rejects malformed arity");
  }

  {
    Stmt wrong_leaf =
        structured_check(Transform::Simplex, UnsizedLeaf::RowVector);
    stanli::ir::OuterValue view;
    view.kind = stanli::ViewKind::RowVector;
    view.len = 3;
    view.dims = {3};
    view.active = false;
    view.static_var = false;
    check(outcome([&] {
            run_prepare_stmt({wrong_leaf}, view, {0.2, 0.3, 0.5});
          }) == Outcome::Other,
          "simplex check rejects row-vector MIR");
  }

  {
    stanli::StructuredCheckSpec mismatch_spec;
    mismatch_spec.kind = Transform::Simplex;
    mismatch_spec.leaf = stanli::StructuredLeaf::Vector;
    mismatch_spec.storage = stanli::StructuredStorage::ContiguousLeaves;
    mismatch_spec.name = "x";
    mismatch_spec.dims = {3};
    const std::vector<double> short_buf{0.5, 0.5};
    check(outcome([&] {
            stanli::check_structured_value(
                short_buf.data(), (int64_t)short_buf.size(), mismatch_spec);
          }) == Outcome::Other,
          "structured check rejects inconsistent stored width");
  }

  LeafCase rectangular_corr{"rectangular_corr",
                            Transform::Correlation,
                            UnsizedLeaf::Matrix,
                            2,
                            3,
                            {1, 0, 0, 1, 0, 0},
                            {}};
  check(stanlir_outcome(rectangular_corr, rectangular_corr.good) ==
            stan_outcome(rectangular_corr, rectangular_corr.good),
        "rectangular correlation error parity");
  LeafCase short_cholesky{"short_cholesky",
                          Transform::CholeskyCov,
                          UnsizedLeaf::Matrix,
                          2,
                          3,
                          {1, 0, 0, 1, 0, 0},
                          {}};
  check(stanlir_outcome(short_cholesky, short_cholesky.good) ==
            stan_outcome(short_cholesky, short_cholesky.good),
        "M below N cholesky-factor error parity");
}

void test_declaration_geometry_is_evaluated_once() {
  auto lit_int = [](long v) {
    Expr e;
    e.kind = Expr::LitInt;
    e.lit_i = v;
    e.unsized = {0, UnsizedLeaf::Int};
    e.data_only = true;
    return e;
  };
  auto lit_real = [](double v) {
    Expr e;
    e.kind = Expr::LitReal;
    e.lit = v;
    e.unsized = {0, UnsizedLeaf::Real};
    e.data_only = true;
    return e;
  };
  Stmt decl_k;
  decl_k.kind = Stmt::Decl;
  decl_k.decl_id = "K";
  decl_k.decl_type.base = "SInt";
  Stmt init_k;
  init_k.kind = Stmt::Assignment;
  init_k.lhs = "K";
  init_k.rhs = lit_int(3);

  Stmt decl_x;
  decl_x.kind = Stmt::Decl;
  decl_x.decl_id = "x";
  decl_x.decl_type.base = "SVector";
  decl_x.decl_type.dims = {var("K", UnsizedLeaf::Int)};

  Expr vec_lit;
  vec_lit.kind = Expr::FunApp;
  vec_lit.fn_lib = Expr::Lib::Internal;
  vec_lit.name = "FnMakeRowVec";
  vec_lit.unsized = {0, UnsizedLeaf::RowVector};
  vec_lit.data_only = true;
  vec_lit.args = {lit_real(0.2), lit_real(0.3), lit_real(0.5)};
  Expr col_lit;
  col_lit.kind = Expr::FunApp;
  col_lit.fn_lib = Expr::Lib::StanLib;
  col_lit.name = "Transpose__";
  col_lit.unsized = {0, UnsizedLeaf::Vector};
  col_lit.data_only = true;
  col_lit.args = {std::move(vec_lit)};

  Stmt assign_x;
  assign_x.kind = Stmt::Assignment;
  assign_x.lhs = "x";
  assign_x.rhs = std::move(col_lit);

  Stmt mutate_k;
  mutate_k.kind = Stmt::Assignment;
  mutate_k.lhs = "K";
  mutate_k.rhs = lit_int(4);

  const Stmt simplex =
      structured_check(Transform::Simplex, UnsizedLeaf::Vector);

  const std::vector<Stmt> body{decl_k,   init_k,   decl_x,
                               assign_x, mutate_k, simplex};
  stanli::ir::PrepareDataOptions opts;
  check(outcome([&] {
          const auto res =
              stanli::ir::lower_mir_prepare_data(body, 0, body.size(), opts);
          if (!res.ok) throw std::runtime_error(res.why);
          if (res.needs_run && res.program) {
            stanli::ir::StanLirRunner run(res.program);
            std::vector<double> out((size_t)res.program->n_outputs());
            run.forward_values(nullptr, out.empty() ? nullptr : out.data());
          }
        }) == Outcome::Accepted,
        "structured check reuses declaration-time dimensions");
}

std::string replace_once(std::string text, const std::string& from,
                         const std::string& to) {
  const size_t at = text.find(from);
  if (at == std::string::npos)
    throw std::logic_error("test replacement missing");
  text.replace(at, from.size(), to);
  return text;
}

void test_data_arrays() {
  const std::string mir = slurp("tests/fixtures/structured_checks.mir");
  const std::string good = slurp("tests/fixtures/structured_checks.json");

  // These two leaves are interleaved in DataMap storage. A contiguous slice
  // would see [.2,.1,.3] and [0,10,1], rejecting valid Stan arrays.
  check(outcome([&] {
          (void)stanli::compile_model(mir, DataMap::from_json(good));
        }) == Outcome::Accepted,
        "interleaved structured data arrays are accepted");

  const std::vector<std::pair<std::string, std::string>> invalid{
      {"\"d_simplex\": [[0.2, 0.3, 0.5]", "\"d_simplex\": [[0.2, 0.3, 0.6]"},
      {"\"d_ordered\": [[0, 1, 2]", "\"d_ordered\": [[0, 0, 2]"},
      {"\"d_positive_ordered\": [[0.5, 1, 2]",
       "\"d_positive_ordered\": [[-1, 1, 2]"},
      {"\"d_unit_vector\": [[1, 0, 0]", "\"d_unit_vector\": [[1, 1, 0]"},
      {"\"d_sum_to_zero_vector\": [[1, -1, 0]",
       "\"d_sum_to_zero_vector\": [[1, 0, 0]"},
      {"\"d_corr\": [[[1, 0], [0, 1]]", "\"d_corr\": [[[0.9, 0], [0, 1]]"},
      {"\"d_cov\": [[[1, 0], [0, 1]]", "\"d_cov\": [[[1, 1], [0, 1]]"},
      {"\"d_cholesky_corr\": [[[1, 0], [0, 1]]",
       "\"d_cholesky_corr\": [[[1, 0.1], [0, 1]]"},
      {"\"d_cholesky_cov\": [\n    [[1, 0], [0, 1], [0, 0]]",
       "\"d_cholesky_cov\": [\n    [[1, 0.2], [0, 1], [0, 0]]"},
      {"\"d_sum_to_zero_matrix\": [\n    [[1, 2], [-3, 0]]",
       "\"d_sum_to_zero_matrix\": [\n    [[1, 2], [-3, 1]]"},
  };
  for (const auto& [from, to] : invalid) {
    const std::string bad = replace_once(good, from, to);
    check(outcome([&] {
            (void)stanli::compile_model(mir, DataMap::from_json(bad));
          }) != Outcome::Accepted,
          "invalid structured data rejects during construction: " + from);
  }

  const std::string empty = R"({
    "B":0,
    "d_simplex":[], "d_ordered":[], "d_positive_ordered":[],
    "d_unit_vector":[], "d_sum_to_zero_vector":[], "d_corr":[],
    "d_cov":[], "d_cholesky_corr":[], "d_cholesky_cov":[],
    "d_sum_to_zero_matrix":[]
  })";
  const auto compile_empty = [&](bool disable_preload) {
    if (disable_preload)
      test_setenv("STANLI_NO_DATA_PRELOAD", "1", 1);
    else
      test_unsetenv("STANLI_NO_DATA_PRELOAD");
    const Outcome result = outcome(
        [&] { (void)stanli::compile_model(mir, DataMap::from_json(empty)); });
    test_unsetenv("STANLI_NO_DATA_PRELOAD");
    return result;
  };
  const Outcome empty_fast = compile_empty(false);
  const Outcome empty_oracle = compile_empty(true);
  check(empty_fast == Outcome::Accepted,
        "zero outer batch executes zero structured leaf checks");
  check(empty_fast == empty_oracle,
        "preloaded empty structured arrays match declaration-order oracle");

  // Decode the fixture, change the generated-quantity check of
  // gq_sum_to_zero, and encode it again.
  const auto with_gq_check = [&](const auto& change) {
    stanli::mir::Program program = stanli::decode_program(mir);
    bool found = false;
    const std::function<void(std::vector<Stmt>&)> visit =
        [&](std::vector<Stmt>& body) {
          for (Stmt& s : body) {
            if (s.kind == Stmt::NRFunApp &&
                stanli::mir::internal_name(s) == "FnCheck" &&
                s.check_var_name == "gq_sum_to_zero" && s.check_transform &&
                s.check_transform->kind == Transform::SumToZero) {
              change(s);
              found = true;
            }
            visit(s.body);
          }
        };
    visit(program.generate_quantities);
    if (!found) throw std::logic_error("no gq_sum_to_zero check to change");
    return stanli::portable_writer::write_portable(program);
  };
  const auto rejected = [&](const std::string& changed) {
    return outcome([&] {
             (void)stanli::compile_model(changed, DataMap::from_json(good));
           }) == Outcome::Other;
  };
  check(!rejected(with_gq_check([](Stmt&) {})),
        "the re-encoded generated-quantity check is accepted");
  check(rejected(with_gq_check(
            [](Stmt& s) { s.check_transform->kind = Transform::Correlation; })),
        "malformed generated-quantity check fails model construction");
  check(rejected(with_gq_check(
            [](Stmt& s) { s.check_transform->kind = Transform::Unsupported; })),
        "unknown generated-quantity check fails model construction");
  check(rejected(with_gq_check([](Stmt& s) { s.check_transform.reset(); })),
        "missing generated-quantity check tag fails model construction");
  check(rejected(
            with_gq_check([](Stmt& s) { ++s.fn_args.front().unsized.depth; })),
        "wrong-depth generated-quantity check fails construction");
}

void test_runtime_phases() {
  const std::string mir = slurp("tests/fixtures/structured_checks.mir");
  const DataMap data =
      DataMap::from_json_file("tests/fixtures/structured_checks.json");

  CompiledModel density = stanli::compile_model(mir, data);
  Executor dex(std::move(density.program));
  dex.params_data()[0] = -0.25;
  dex.params_data()[1] = 0.0;
  double grad[2]{};
  bool first_check = false;
  try {
    (void)dex.gradient(grad);
  } catch (const std::domain_error& e) {
    first_check = std::string(e.what()).find("tp_simplex") != std::string::npos;
  }
  check(first_check,
        "structured check precedes a later failing scalar declaration");

  CompiledModel wa = stanli::compile_model(mir, data);
  check(wa.write_array.has_value(),
        "structured-check fixture has compiled write_array");
  if (wa.write_array) {
    Executor wex(std::move(wa.write_array->program));
    wex.params_data()[0] = 0.0;
    wex.params_data()[1] = 1.0;
    check(outcome([&] { wex.run_forward_only(); }) == Outcome::Domain,
          "generated-quantity structured check rejects compiled write_array");
  }
}

struct Captured {
  Outcome kind;
  std::string message;
};

Captured capture(const std::function<void()>& f) {
  try {
    f();
    return {Outcome::Accepted, ""};
  } catch (const std::domain_error& e) {
    return {Outcome::Domain, e.what()};
  } catch (const std::invalid_argument& e) {
    return {Outcome::Invalid, e.what()};
  } catch (const std::exception& e) {
    return {Outcome::Other, e.what()};
  }
}

Captured stan_capture(Transform::Kind kind, stanli::StructuredLeaf leaf,
                      int64_t rows, int64_t cols, const std::string& name,
                      const std::vector<double>& x) {
  return capture([&] {
    const double zero = 0.0;
    const double* p = x.empty() ? &zero : x.data();
    Eigen::Map<const Eigen::VectorXd> v(p, (Eigen::Index)rows);
    Eigen::Map<const Eigen::MatrixXd> m(p, (Eigen::Index)rows,
                                        (Eigen::Index)cols);
    stanli::without_check_prefix([&] {
      switch (kind) {
        case Transform::Simplex:
          stan::math::check_simplex("", name.c_str(), v);
          return;
        case Transform::Ordered:
          stan::math::check_ordered("", name.c_str(), v);
          return;
        case Transform::PositiveOrdered:
          stan::math::check_positive_ordered("", name.c_str(), v);
          return;
        case Transform::UnitVector:
          stan::math::check_unit_vector("", name.c_str(), v);
          return;
        case Transform::SumToZero:
          if (leaf == stanli::StructuredLeaf::Matrix)
            stan::math::check_sum_to_zero("", name.c_str(), m);
          else
            stan::math::check_sum_to_zero("", name.c_str(), v);
          return;
        case Transform::CholeskyCorr:
          stan::math::check_cholesky_factor_corr("", name.c_str(), m);
          return;
        case Transform::Correlation:
          stan::math::check_corr_matrix("", name.c_str(), m);
          return;
        case Transform::Covariance:
          stan::math::check_cov_matrix("", name.c_str(), m);
          return;
        case Transform::CholeskyCov:
          stan::math::check_cholesky_factor("", name.c_str(), m);
          return;
        case Transform::StochasticColumn:
          stan::math::check_stochastic_column("", name.c_str(), m);
          return;
        case Transform::StochasticRow:
          stan::math::check_stochastic_row("", name.c_str(), m);
          return;
        default:
          throw std::logic_error("unsupported");
      }
    });
  });
}

void test_fast_path_exact_parity() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  auto check_single = [&](const std::string& label, Transform::Kind kind,
                          stanli::StructuredLeaf leaf, int64_t rows,
                          int64_t cols, const std::vector<double>& x) {
    stanli::StructuredCheckSpec spec;
    spec.kind = kind;
    spec.leaf = leaf;
    spec.storage = stanli::StructuredStorage::ContiguousLeaves;
    spec.name = "v";
    spec.dims = leaf == stanli::StructuredLeaf::Matrix
                    ? std::vector<int64_t>{rows, cols}
                    : std::vector<int64_t>{rows};
    const Captured want = stan_capture(kind, leaf, rows, cols, "v", x);
    const Captured got = capture([&] {
      stanli::check_structured_value(x.empty() ? nullptr : x.data(),
                                     (int64_t)x.size(), spec);
    });
    check(got.kind == want.kind && got.message == want.message,
          label + " parity (got '" + got.message + "' vs want '" +
              want.message + "')");
  };

  // Every kind: valid, boundary tolerance inside/outside, invalid, NaN, +/-Inf.
  const auto V = stanli::StructuredLeaf::Vector;
  const auto M = stanli::StructuredLeaf::Matrix;

  // Simplex
  for (const auto& [tag, x] :
       std::vector<std::pair<const char*, std::vector<double>>>{
           {"valid", {0.2, 0.3, 0.5}},
           {"tol_in_half", {0.2, 0.3, 0.5 + 0.5e-8}},
           {"tol_in_tight", {0.2, 0.3, 0.5 + 0.995e-8}},
           {"tol_out", {0.2, 0.3, 0.5 + 2e-8}},
           {"neg", {-0.1, 0.6, 0.5}},
           {"nan", {0.2, nan, 0.5}},
           {"inf", {inf, 0.0, 0.0}},
           {"ninf", {-inf, 0.5, 0.5}},
           {"empty", {}},
       })
    check_single(std::string("simplex_") + tag, Transform::Simplex, V,
                 (int64_t)x.size(), 1, x);

  // Ordered & PositiveOrdered (including size 0 and size 1 with NaN/-1)
  for (const auto& [tag, x] :
       std::vector<std::pair<const char*, std::vector<double>>>{
           {"valid", {-2.0, 0.0, 3.5}},
           {"pos_valid", {0.0, 1.0, 2.0}},
           {"dup", {0.0, 1.0, 1.0}},
           {"desc", {0.0, 2.0, 1.0}},
           {"nan0", {nan, 1.0, 2.0}},
           {"nan_mid", {0.0, nan, 2.0}},
           {"inf_ok", {-inf, 0.0, inf}},
           {"inf_dup", {0.0, inf, inf}},
           {"len1_nan", {nan}},
           {"len1_neg", {-1.0}},
           {"empty", {}},
       }) {
    check_single(std::string("ordered_") + tag, Transform::Ordered, V,
                 (int64_t)x.size(), 1, x);
    check_single(std::string("pos_ordered_") + tag, Transform::PositiveOrdered,
                 V, (int64_t)x.size(), 1, x);
  }

  // UnitVector
  for (const auto& [tag, x] :
       std::vector<std::pair<const char*, std::vector<double>>>{
           {"valid", {0.6, 0.8, 0.0}},
           {"tol_in", {1.0 + 0.4e-8, 0.0}},
           {"tol_tight", {std::sqrt(1.0 + 0.995e-8), 0.0}},
           {"tol_out", {1.0 + 2e-8, 0.0}},
           {"nan", {1.0, nan}},
           {"inf", {inf, 0.0}},
           {"empty", {}},
       })
    check_single(std::string("unit_vec_") + tag, Transform::UnitVector, V,
                 (int64_t)x.size(), 1, x);

  // SumToZero (vector & matrix, including catastrophic cancellation!)
  for (const auto& [tag, x] :
       std::vector<std::pair<const char*, std::vector<double>>>{
           {"valid", {1.0, -0.4, -0.6}},
           {"tol_in", {1.0, -1.0 + 0.5e-8, 0.0}},
           {"tol_out", {1.0, -1.0 + 2e-8, 0.0}},
           {"cancel_bad", {1e12, 1e-5, -1e12, 0.0}},
           {"cancel_ok", {1e12, 1.0, -1e12, -1.0}},
           {"nan", {1.0, -1.0, nan}},
           {"inf", {inf, -inf, 0.0}},
           {"empty", {}},
       })
    check_single(std::string("sum_to_zero_vec_") + tag, Transform::SumToZero, V,
                 (int64_t)x.size(), 1, x);
  check_single("sum_to_zero_mat_cancel_bad", Transform::SumToZero, M, 2, 2,
               {1e12, 1e-5, -1e12, 0.0});
  check_single("sum_to_zero_mat_ok", Transform::SumToZero, M, 2, 2,
               {1.0, -2.0, 3.0, -2.0});

  // CholeskyCorr
  check_single("chol_corr_valid", Transform::CholeskyCorr, M, 2, 2,
               {1.0, 0.5, 0.0, std::sqrt(0.75)});
  check_single("chol_corr_tol_in", Transform::CholeskyCorr, M, 2, 2,
               {1.0, 0.5, 0.0, std::sqrt(0.75 + 0.995e-8)});
  check_single("chol_corr_tol_out", Transform::CholeskyCorr, M, 2, 2,
               {1.0, 0.5, 0.0, std::sqrt(0.75 + 2e-8)});
  check_single("chol_corr_upper_nz", Transform::CholeskyCorr, M, 2, 2,
               {1.0, 0.0, 1e-12, 1.0});
  check_single("chol_corr_upper_nan", Transform::CholeskyCorr, M, 2, 2,
               {1.0, 0.0, nan, 1.0});
  check_single("chol_corr_diag_zero", Transform::CholeskyCorr, M, 2, 2,
               {1.0, 1.0, 0.0, 0.0});
  check_single("chol_corr_empty", Transform::CholeskyCorr, M, 0, 0, {});

  // CholeskyCov
  check_single("chol_cov_valid", Transform::CholeskyCov, M, 3, 2,
               {1.0, 2.0, -3.0, 0.0, 0.5, 4.0});
  check_single("chol_cov_upper_nz", Transform::CholeskyCov, M, 3, 2,
               {1.0, 2.0, -3.0, 1e-9, 0.5, 4.0});
  check_single("chol_cov_diag_neg", Transform::CholeskyCov, M, 2, 2,
               {1.0, 0.0, 0.0, -0.1});
  check_single("chol_cov_diag_nan", Transform::CholeskyCov, M, 2, 2,
               {1.0, 0.0, 0.0, nan});
  check_single("chol_cov_lower_nan", Transform::CholeskyCov, M, 2, 2,
               {1.0, nan, 0.0, 1.0});

  // Covariance & Correlation across 1x1, 2x2 (incl. near-singular), 3x3, 9x9.
  check_single("cov_1x1_ok", Transform::Covariance, M, 1, 1, {1.0});
  check_single("cov_1x1_tol_low", Transform::Covariance, M, 1, 1, {0.5e-8});
  check_single("cov_1x1_tol_hi", Transform::Covariance, M, 1, 1, {2e-8});
  check_single("cov_1x1_inf", Transform::Covariance, M, 1, 1, {inf});
  check_single("cov_1x1_nan", Transform::Covariance, M, 1, 1, {nan});
  check_single("cov_2x2_ok", Transform::Covariance, M, 2, 2,
               {2.0, 0.5, 0.5, 3.0});
  check_single("cov_2x2_near_sing_ok", Transform::Covariance, M, 2, 2,
               {1.0, 1.0 - 1e-13, 1.0 - 1e-13, 1.0});
  check_single("cov_2x2_not_pd", Transform::Covariance, M, 2, 2,
               {1.0, 1.0, 1.0, 1.0});
  check_single("cov_2x2_asym_in", Transform::Covariance, M, 2, 2,
               {2.0, 0.5, 0.5 + 0.5e-8, 2.0});
  check_single("cov_2x2_asym_out", Transform::Covariance, M, 2, 2,
               {2.0, 0.5, 0.5 + 2e-8, 2.0});
  check_single("cov_2x2_nan_off", Transform::Covariance, M, 2, 2,
               {2.0, nan, 0.5, 2.0});
  check_single("cov_2x2_inf_diag", Transform::Covariance, M, 2, 2,
               {inf, 0.0, 0.0, 1.0});
  for (int k : {3, 9}) {
    std::vector<double> spd((size_t)(k * k), 0.0);
    for (int i = 0; i < k; ++i) {
      spd[(size_t)(i + i * k)] = 2.0;
      if (i + 1 < k) {
        spd[(size_t)(i + (i + 1) * k)] = 0.2;
        spd[(size_t)((i + 1) + i * k)] = 0.2;
      }
    }
    check_single("cov_" + std::to_string(k) + "x" + std::to_string(k) + "_ok",
                 Transform::Covariance, M, k, k, spd);
    spd[0] = -1.0;
    check_single("cov_" + std::to_string(k) + "x" + std::to_string(k) + "_bad",
                 Transform::Covariance, M, k, k, spd);
  }
  check_single("corr_0x0", Transform::Correlation, M, 0, 0, {});
  check_single("corr_2x2_ok", Transform::Correlation, M, 2, 2,
               {1.0, 0.4, 0.4, 1.0});
  check_single("corr_2x2_diag_in", Transform::Correlation, M, 2, 2,
               {1.0 + 0.5e-8, 0.4, 0.4, 1.0});
  check_single("corr_2x2_diag_out", Transform::Correlation, M, 2, 2,
               {1.0 + 2e-8, 0.4, 0.4, 1.0});
  check_single("corr_2x2_not_pd", Transform::Correlation, M, 2, 2,
               {1.0, 1.5, 1.5, 1.0});

  // StochasticColumn & StochasticRow
  check_single("stoch_col_ok", Transform::StochasticColumn, M, 2, 2,
               {0.3, 0.7, 0.4, 0.6});
  check_single("stoch_col_tol_in", Transform::StochasticColumn, M, 2, 2,
               {0.3, 0.7 + 0.5e-8, 0.4, 0.6});
  check_single("stoch_col_tol_out", Transform::StochasticColumn, M, 2, 2,
               {0.3, 0.7 + 2e-8, 0.4, 0.6});
  check_single("stoch_col_neg", Transform::StochasticColumn, M, 2, 2,
               {-0.1, 1.1, 0.4, 0.6});
  check_single("stoch_col_nan", Transform::StochasticColumn, M, 2, 2,
               {0.3, nan, 0.4, 0.6});
  check_single("stoch_row_ok", Transform::StochasticRow, M, 2, 2,
               {0.3, 0.4, 0.7, 0.6});
  check_single("stoch_row_tol_in", Transform::StochasticRow, M, 2, 2,
               {0.3, 0.4, 0.7 + 0.5e-8, 0.6});
  check_single("stoch_row_tol_out", Transform::StochasticRow, M, 2, 2,
               {0.3, 0.4, 0.7 + 2e-8, 0.6});
  check_single("stoch_row_neg", Transform::StochasticRow, M, 2, 2,
               {0.3, -0.1, 0.7, 1.1});
  check_single("stoch_row_nan", Transform::StochasticRow, M, 2, 2,
               {0.3, 0.4, nan, 0.6});

  // Multi-dim array indexing & error-message parity for ContiguousLeaves and
  // FirstIndexFast: 2x3 outer array, corrupt leaf (1, 2) => index 5.
  for (auto storage : {stanli::StructuredStorage::ContiguousLeaves,
                       stanli::StructuredStorage::FirstIndexFast}) {
    const auto pack = [&](const std::vector<double>& good_leaf,
                          const std::vector<double>& bad_leaf, int bad_idx) {
      const int64_t batch = 6;
      const int64_t leaf_len = (int64_t)good_leaf.size();
      std::vector<double> buf((size_t)(batch * leaf_len));
      for (int64_t leaf = 0; leaf < batch; ++leaf) {
        const auto& src = leaf == bad_idx ? bad_leaf : good_leaf;
        if (storage == stanli::StructuredStorage::ContiguousLeaves) {
          std::copy(src.begin(), src.end(), buf.begin() + leaf * leaf_len);
        } else {
          const int64_t i = leaf / 3;
          const int64_t j = leaf % 3;
          const int64_t outer_serial = i + 2 * j;
          for (int64_t e = 0; e < leaf_len; ++e)
            buf[(size_t)(outer_serial + batch * e)] = src[(size_t)e];
        }
      }
      return buf;
    };

    // Simplex appends [2][3]
    {
      const std::vector<double> good{0.2, 0.3, 0.5};
      const std::vector<double> bad{0.2, 0.3, 0.7};
      stanli::StructuredCheckSpec spec;
      spec.kind = Transform::Simplex;
      spec.leaf = V;
      spec.storage = storage;
      spec.name = "x";
      spec.dims = {2, 3, 3};
      const auto ok_buf = pack(good, bad, -1);
      check(capture([&] {
              stanli::check_structured_value(ok_buf.data(),
                                             (int64_t)ok_buf.size(), spec);
            }).kind == Outcome::Accepted,
            "multi-dim simplex valid");
      const auto bad_buf = pack(good, bad, 5);
      const Captured got = capture([&] {
        stanli::check_structured_value(bad_buf.data(), (int64_t)bad_buf.size(),
                                       spec);
      });
      const Captured want =
          stan_capture(Transform::Simplex, V, 3, 1, "x[2][3]", bad);
      check(got.kind == want.kind && got.message == want.message,
            "multi-dim simplex exact error parity");
    }

    // Covariance retains base name "x" (no [2][3])
    {
      const std::vector<double> good{2.0, 0.2, 0.2, 2.0};
      const std::vector<double> bad{1.0, 2.0, 2.0, 1.0};
      stanli::StructuredCheckSpec spec;
      spec.kind = Transform::Covariance;
      spec.leaf = M;
      spec.storage = storage;
      spec.name = "x";
      spec.dims = {2, 3, 2, 2};
      const auto ok_buf = pack(good, bad, -1);
      check(capture([&] {
              stanli::check_structured_value(ok_buf.data(),
                                             (int64_t)ok_buf.size(), spec);
            }).kind == Outcome::Accepted,
            "multi-dim cov valid");
      const auto bad_buf = pack(good, bad, 5);
      const Captured got = capture([&] {
        stanli::check_structured_value(bad_buf.data(), (int64_t)bad_buf.size(),
                                       spec);
      });
      const Captured want =
          stan_capture(Transform::Covariance, M, 2, 2, "x", bad);
      check(got.kind == want.kind && got.message == want.message,
            "multi-dim cov exact error parity");
    }
  }
}

}  // namespace

int main() {
  test_leaf_oracles();
  test_fast_path_exact_parity();
  test_nested_layout_and_malformed();
  test_declaration_geometry_is_evaluated_once();
  test_data_arrays();
  test_runtime_phases();
  // Matrix bound checks must report 2D coordinates (y[1, 2]), not flat y[3].
  {
    Eigen::MatrixXd y(2, 2);
    y << 0.0, 2.0, 0.0, 0.0;
    const Captured got = capture(
        [&] { stanli::checks::check_less("check_less_test", "y", y, 1.0); });
    const Captured want = capture(
        [&] { stan::math::check_less("check_less_test", "y", y, 1.0); });
    check(got.kind == want.kind && got.message == want.message &&
              got.message.find("y[1, 2]") != std::string::npos,
          "check_less matrix preserves row/col coordinates");
  }
  if (failures == 0) std::printf("test_structured_checks OK\n");
  return failures == 0 ? 0 : 1;
}
