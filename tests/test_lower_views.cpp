// Binding-owned logical views: zero extents, vector orientation, array and
// matrix slices, and lexical UDF shadowing must not depend on a slot's length
// or on global name tables.
#include <stanli/compile.hpp>
#include "env_helpers.hpp"
#include "oplist.hpp"
#include <stanli/mir.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include "stdout_capture.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  std::ostringstream out;
  out << f.rdbuf();
  return out.str();
}

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

void eq(const std::string& what, double got, double want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %-42s got %.17g want %.17g\n", what.c_str(), got, want);
  }
}

int64_t ulp_key(double d) {
  int64_t i;
  std::memcpy(&i, &d, sizeof(i));
  return i < 0 ? std::numeric_limits<int64_t>::min() - i : i;
}
// Project parity budget: up to 2 ULP vs references is acceptable.
void eq_ulp(const std::string& what, double got, double want) {
  const int64_t d = std::llabs(ulp_key(got) - ulp_key(want));
  if (d > 2) {
    ++failures;
    std::printf("FAIL %-42s got %.17g want %.17g (%lld ulp)\n", what.c_str(),
                got, want, (long long)d);
  }
}

template <class F>
void run_case(const std::string& what, F&& f) {
  try {
    f();
  } catch (const std::exception& e) {
    ++failures;
    std::printf("FAIL %s threw: %s\n", what.c_str(), e.what());
  }
}

std::string fixture(const std::string& stem) {
  return slurp("tests/fixtures/" + stem + ".mir");
}

struct Point {
  std::vector<double> q;
  double lp;
  std::vector<double> grad;
};

// Every point is evaluated in order on one executor.
struct ValueCase {
  const char* what;
  const char* stem;
  std::vector<Point> points;
  std::function<void(stanli::DataMap&)> data = nullptr;
  int n_unconstrained = -1;
};

std::vector<double> iota(int n) {
  std::vector<double> v;
  for (int i = 1; i <= n; ++i) v.push_back(i);
  return v;
}

void set_A(stanli::DataMap& d) {
  d = stanli::DataMap::from_json(R"({"A":[[1,2,3],[4,5,6]]})");
}

const std::vector<ValueCase>& value_cases() {
  static const std::vector<ValueCase> cases = {
      {"zero matrix", "view_zero_matrix", {{{0.125}, 3.125, {1}}}},
      // vector[3] is 3x1, row_vector[3] is 1x3, vector[0] is 0x1, and
      // row_vector[0] is 1x0. These are language-level views, not
      // conclusions that can be recovered from their flat storage length.
      {"vector orientation",
       "view_vector_orientation",
       {{{0.125}, 1103113.125, {1}}},
       nullptr,
       1},
      // The three empty matrices occupy no unconstrained slots. In
      // declaration order the physical parameter vector is q, b[1], b[2],
      // tail. rows/cols contributions are 30 (0x3), 300 (3x0), and 0 (0x0).
      {"zero parameter views",
       "view_zero_params",
       {{{0.25, -0.5, 0.75, -1.0}, 324.25, {1, 2, 4, 8}}},
       nullptr,
       4},
      {"row ternary",
       "view_row_ternary",
       {{{0.25}, 133.25, {1}}, {{-0.25}, 138.75, {1}}}},
      {"matrix ternary",
       "view_matrix_ternary",
       {{{0.25, -0.5, 0.75, -1.0, 1.25, -1.5}, -8.0, {6, 5, 7, 7, 9, 11}},
        {{-0.25, -0.5, 0.75, -1.0, 1.25, -1.5},
         11.0,
         {-6, -5, -7, -7, -9, -11}}},
       nullptr,
       6},
      // Generated Stan reads nested scalar arrays outer-first, so z[2,1] is
      // q[2]. A leaked matrix view from the callee would instead select q[1].
      {"UDF shadow",
       "view_udf_shadow",
       {{{0.25, -0.5, 0.75, -1.0}, 1.0, {1, 0, 1, 0}}}},
      {"nested UDF frame",
       "view_udf_int_frame",
       {{{0.25}, 8.0, {4}}, {{-0.5}, 5.0, {4}}},
       nullptr,
       1},
      {"scalar array data layout",
       "view_data_array_layout",
       {{{0.125}, 654321.125, {1}}},
       set_A},
      {"matrix Times__",
       "view_island_matrix_times",
       {{{2.0}, 23.0, {0}}, {{-2.0}, -9.0, {7}}}},
      {"row-matrix product",
       "view_row_matrix_times",
       {{{2, 3, 5, 7, 11, 13}, 641.0, {115, 137, 2, 3, 20, 30}}}},
      {"UDF local data branch",
       "view_udf_local_data_branch",
       {{{-0.375}, -0.375, {1}}},
       set_A},
      {"append row-vectors",
       "view_append_rows",
       {{{1, 2, 3, 4}, 32.0, {0, 1, 10, 0}}}},
      {"UDF return",
       "view_island_udf_return",
       {{{0.25}, 0.5, {2}}, {{-0.25}, 0.5, {-2}}}},
      {"array container views",
       "view_array_container_extract",
       {{{0.25}, 1630.25, {1}}}},
      {"array size vs num_elements",
       "viewc_array_size",
       {{{0.25}, 206.25, {1}}}},
      {"matrix row range+gather",
       "viewc_matrix_row_slices",
       {{iota(6), 1037.0, {33, 2, 16, 132, 8, 64}}},
       [](stanli::DataMap& d) { d.set_int_array("idx", {3, 1}); }},
      {"whole matrix row assignment",
       "viewc_row_assignment",
       {{{2, 3}, 32.0, {1, 10}}}},
      {"append orientation",
       "viewc_append_orientation",
       {{std::vector<double>(10, 1.0),
         6174.0,
         {1, 2, 4, 8, 16, 32, 64, 128, 256, 512}}}},
      {"mixed append",
       "viewc_append_mixed_accept",
       {{iota(9), 1579.0, {26, 29, 32, 33, 38, 32, 34, 37, 39}}}},
      // A break inside the loop gives it control flow that depends on run
      // time values, and the array-of-matrix local inside it must still be
      // compiled rather than refused. Reading x[2][2, 1] = 10 would pick a
      // different cell under a row-major leaf.
      {"region array-of-matrix",
       "viewc_region_array_matrix",
       {{{0.25}, 2.5, {10}}}},
      {"local array-matrix data branch",
       "viewc_local_array_matrix_observation",
       {{{0.25}, 0.25, {1}}}},
      {"zero row-vector ternary",
       "viewc_zero_row_ternary",
       {{{0.25}, 100.25, {1}}, {{-0.25}, 99.75, {1}}}},
      {"outer range a[2:4]",
       "viewa_outer_range",
       {{iota(5), 432, {0, 1, 10, 100, 0}}}},
      {"outer gather a[{5,2,4}]",
       "viewa_outer_gather",
       {{iota(5), 425, {0, 10, 0, 100, 1}}},
       [](stanli::DataMap& d) { d.set_int_array("idx", {5, 2, 4}); }},
      {"array[2,3] column a[:,2]",
       "viewa_scalar_column",
       {{iota(6), 225, {0, 10, 0, 0, 1, 0}}}},
      // dims() of an empty array is {0}: Stan Math does not look inside it.
      {"zero outer container dimensions",
       "viewa_contextual_empty",
       {{{0.25}, 5.0, {4}}},
       [](stanli::DataMap& d) {
         d.set_real_array("vectors", {}, {0, 4});
         d.set_real_array("rows", {}, {0, 5});
         d.set_real_array("matrices", {}, {0, 2, 3});
         d.set_real_array("scalars", {}, {0, 3});
       }},
      {"explicit array[2] vector[0] construction",
       "viewa_explicit_zero_vectors",
       {{{0.25}, 200.25, {1}}}},
      // stan::model::assign lets a destination with no elements take the
      // value's shape, as --O1's array[0] matrix[0, 0] return temporaries do.
      {"empty destination takes the value's shape",
       "viewa_empty_assign_shape",
       {{{0.25}, 3343.5, {2}}}},
  };
  return cases;
}

void run_value_case(const ValueCase& c) {
  const std::string what = c.what;
  stanli::DataMap data;
  if (c.data) c.data(data);
  stanli::CompiledModel model = stanli::compile_model(fixture(c.stem), data);
  if (c.n_unconstrained >= 0)
    check(model.n_unconstrained == c.n_unconstrained,
          what + " unconstrained parameter count");
  stanli::Executor ex(std::move(model.program));
  for (size_t p = 0; p < c.points.size(); ++p) {
    const Point& point = c.points[p];
    const std::string at = what + " point " + std::to_string(p);
    check(ex.n_params() == static_cast<int64_t>(point.q.size()),
          at + " parameter count");
    for (size_t i = 0; i < point.q.size(); ++i)
      ex.params_data()[i] = point.q[i];
    std::vector<double> grad(point.q.size(), 0.0);
    eq(at + " lp", ex.gradient(grad.data()), point.lp);
    for (size_t i = 0; i < point.grad.size(); ++i)
      eq(at + " grad " + std::to_string(i), grad[i], point.grad[i]);
  }
}

void expect_view_refusal(const std::string& stem, const std::string& what) {
  bool refused = false;
  try {
    stanli::DataMap data;
    (void)stanli::compile_model(fixture(stem), data);
  } catch (const std::exception& e) {
    refused = true;
    check(
        std::string(e.what()).find(
            "conditional arms of different logical views") != std::string::npos,
        what + " reports logical-view refusal");
  }
  check(refused, what + " refuses instead of guessing");
}

void test_refusals() {
  expect_view_refusal("view_matrix_ternary_mismatch",
                      "equal-width 2x3/3x2 matrix ternary");
  expect_view_refusal("view_island_flat_array", "flat container ternary");
}

void test_write_array_receives_data_views() {
  using namespace stanli;
  DataMap data;
  data.set_real_array("M", {1, 2, 3, 4, 5, 6}, {2, 3});
  CompiledModel model = compile_model(fixture("view_gq_data_matrix"), data);
  check(model.write_array.has_value(), "GQ data-view write_array exists");
  if (!model.write_array) return;
  check(!model.write_array->truncated,
        "GQ data-view lowering stays on compiled path");
  Executor ex(std::move(model.write_array->program));
  ex.run_forward_only();
  const auto names = CompiledModel::csv_names(model.write_array->columns);
  bool found_picked = false, found_shaped = false;
  for (size_t i = 0; i < names.size(); ++i) {
    const auto& c = model.write_array->columns[i];
    const double got = ex.value_ptr(c.slot)[0];
    if (names[i] == "picked") {
      found_picked = true;
      eq("GQ data matrix value", got, 6.0);
    }
    if (names[i] == "shaped") {
      found_shaped = true;
      eq("GQ data row view", got, 1237.0);
    }
  }
  check(found_picked, "GQ data matrix column found");
  check(found_shaped, "GQ data row column found");
}

void test_empty_data_array_matrix() {
  stanli::DataMap data;
  data.set_real_array("A", {}, {0, 2, 3});
  stanli::CompiledModel model =
      stanli::compile_model(fixture("viewa_data_empty_matrix"), data);
  stanli::Executor ex(std::move(model.program));
  ex.params_data()[0] = 0.25;
  double grad[1] = {};
  eq("empty data array-matrix lp", ex.gradient(grad), 10.25);
  eq("empty data array-matrix grad", grad[0], 1.0);

  check(model.write_array.has_value(), "empty array-matrix write_array exists");
  if (!model.write_array) return;
  check(!model.write_array->truncated,
        "empty array-matrix stays on compiled write_array path");
  stanli::Executor wx(std::move(model.write_array->program));
  wx.params_data()[0] = 0.25;
  wx.run_forward_only();
  const std::vector<std::string> names =
      stanli::CompiledModel::csv_names(model.write_array->columns);
  check(names == std::vector<std::string>({"q", "proof"}),
        "empty array-matrix exact CSV columns");
  if (model.write_array->columns.size() == 2) {
    eq("empty array-matrix write q",
       wx.value_ptr(model.write_array->columns[0].slot)[0], 0.25);
    eq("empty array-matrix write proof",
       wx.value_ptr(model.write_array->columns[1].slot)[0], 10.0);
  } else {
    check(false, "empty array-matrix has two scalar write views");
  }
}

void test_udf_array_matrix_order() {
  stanli::DataMap data;
  data.set_real_array("A", {1, 7, 4, 10, 2, 8, 5, 11, 3, 9, 6, 12}, {2, 2, 3});
  auto model = stanli::compile_model(fixture("viewc_udf_array_matrix"), data);
  stanli::Executor ex(std::move(model.program));
  ex.params_data()[0] = 0.25;
  double grad[1] = {};
  eq("UDF array-matrix log_prob order", ex.gradient(grad), 1301907635241.25);
  eq("UDF array-matrix log_prob grad", grad[0], 1.0);

  check(model.write_array.has_value(), "UDF array-matrix write_array exists");
  if (!model.write_array) return;
  check(!model.write_array->truncated, "UDF array-matrix write_array compiled");
  stanli::Executor wx(std::move(model.write_array->program));
  wx.params_data()[0] = 0.25;
  wx.run_forward_only();
  const auto names =
      stanli::CompiledModel::csv_names(model.write_array->columns);
  const std::vector<std::string> want_names = {
      "q",       "C.1.1.1", "C.2.1.1", "C.1.2.1", "C.2.2.1",
      "C.1.1.2", "C.2.1.2", "C.1.2.2", "C.2.2.2", "C.1.1.3",
      "C.2.1.3", "C.1.2.3", "C.2.2.3"};
  const std::vector<double> want_values = {0.25, 1,  7, 4, 10, 2, 8,
                                           5,    11, 3, 9, 6,  12};
  check(names == want_names, "write_array names have exact order");
  std::vector<double> values;
  for (const auto& c : model.write_array->columns) {
    const double* value = wx.value_ptr(c.slot);
    values.insert(values.end(), value, value + c.len);
  }
  check(values.size() == want_values.size(),
        "write_array values have exact length");
  for (size_t i = 0; i < values.size() && i < want_values.size(); ++i)
    eq("write_array ordered value " + std::to_string(i), values[i],
       want_values[i]);
}

void test_effectful_data_udf() {
  stanli::DataMap data;
  data.set_real("x", 2.5);
  std::optional<stanli::CompiledModel> model;
  {
    stanli_test::StdoutCapture captured;
    model = stanli::compile_model(fixture("viewc_effectful_udf"), data);
    check(captured.finish().empty(), "data-only UDF print absent at compile");
  }
  stanli::Executor ex(std::move(model->program));
  ex.params_data()[0] = 0.25;
  double grad[1] = {};
  for (int i = 0; i < 2; ++i) {
    stanli_test::StdoutCapture captured;
    eq("effectful data UDF lp " + std::to_string(i), ex.gradient(grad), 2.75);
    check(captured.finish() == "effect 2.5\n",
          "data-only UDF prints once per evaluation " + std::to_string(i));
  }
  eq("effectful data UDF grad", grad[0], 1.0);
}

void effectful_int_udf(const std::string& stem, const std::string& what) {
  stanli::DataMap data;
  data.set_int_array("x_i", {1});
  std::optional<stanli::CompiledModel> model;
  {
    stanli_test::StdoutCapture captured;
    model = stanli::compile_model(fixture(stem), data);
    check(captured.finish().empty(),
          what + " is not evaluated while compiling");
  }
  stanli::Executor ex(std::move(model->program));
  ex.params_data()[0] = 0.25;
  double grad[1] = {};
  for (int i = 0; i < 2; ++i) {
    stanli_test::StdoutCapture captured;
    eq_ulp(what + " lp " + std::to_string(i), ex.gradient(grad),
           -std::log1p(std::exp(-0.25)));
    check(captured.finish() == "int effect\n",
          what + " prints once per evaluation " + std::to_string(i));
  }
  eq_ulp(what + " grad", grad[0], 1.0 / (1.0 + std::exp(0.25)));
}

// O1 inlines the direct call, so the effect arrives as a print statement;
// routing it through a second UDF keeps it a UserDefined call that lowering
// meets as a compile-time int demand. The unoptimized fixtures keep both
// calls. None may run the effect while compiling.
void test_effectful_int_udf_is_not_observed() {
  effectful_int_udf("viewc_effectful_int_udf", "inlined effectful int UDF");
  effectful_int_udf("viewc_effectful_int_udf_nested",
                    "uninlined effectful int UDF");
  effectful_int_udf("viewc_effectful_int_udf_o0", "effectful int UDF call");
  effectful_int_udf("viewc_effectful_int_udf_nested_o0",
                    "nested effectful int UDF call");
  effectful_int_udf("viewc_effectful_int_local_o0",
                    "int local from an effectful call");
}

void test_data_size_effect_runs_once() {
  auto data = stanli::DataMap::from_json_file(
      "tests/fixtures/data_size_print_once.json");
  std::optional<stanli::CompiledModel> model;
  std::string printed;
  {
    stanli_test::StdoutCapture captured;
    model = stanli::compile_model(fixture("data_size_print_once"), data);
    printed = captured.finish();
  }
  check(printed == "sizing 3\n",
        "data size print fires once, got '" + printed + "'");
  stanli::Executor ex(std::move(model->program));
  ex.params_data()[0] = 0.5;
  double grad[1] = {};
  stanli_test::StdoutCapture captured;
  ex.gradient(grad);
  check(captured.finish().empty(), "data size print absent at evaluation");
}

// Two data sizes and a transformed-data statement spell the same printing
// call. CmdStan prints once per site: three lines.
void test_data_size_effect_runs_once_per_site() {
  auto data = stanli::DataMap::from_json_file(
      "tests/fixtures/data_size_print_sites.json");
  std::string printed;
  {
    stanli_test::StdoutCapture captured;
    (void)stanli::compile_model(fixture("data_size_print_sites"), data);
    printed = captured.finish();
  }
  check(printed == "sizing 3\nsizing 3\nsizing 3\n",
        "data size print fires once per site, got '" + printed + "'");
}

// A size that fails the data check still printed first in CmdStan: the size
// of w prints, then w's dimension check fails, and v is never reached.
void test_data_size_effect_prints_before_dimension_error() {
  auto data = stanli::DataMap::from_json_file(
      "tests/fixtures/data_size_print_sites_bad.json");
  std::string printed;
  bool failed = false;
  {
    stanli_test::StdoutCapture captured;
    try {
      (void)stanli::compile_model(fixture("data_size_print_sites"), data);
    } catch (const std::exception&) {
      failed = true;
    }
    printed = captured.finish();
  }
  check(failed, "short w fails its dimension check");
  check(printed == "sizing 3\n",
        "data size prints before the dimension error, got '" + printed + "'");
}

void test_empty_destination_checks_outer_size() {
  stanli::CompiledModel model = stanli::compile_model(
      fixture("viewa_empty_assign_mismatch"), stanli::DataMap{});
  stanli::Executor ex(std::move(model.program));
  ex.params_data()[0] = 0.25;
  double grad[1] = {};
  std::string thrown;
  try {
    (void)ex.gradient(grad);
  } catch (const std::invalid_argument& e) {
    thrown = e.what();
  }
  check(thrown ==
            "assign array size: assigning variable two (2) and right hand "
            "side (3) must match in size",
        "array[2] destination rejects three elements, got '" + thrown + "'");
}

// dims(), size(), num_elements(), rows() and cols() of parameters answer the
// declared shape (the fixtures explain the expected numbers). Each engine is
// pinned in turn: STANLI_DISABLE_JIT and STANLI_JIT_FORCE are read in every
// build, not only with developer switches. The log density at the origin is
// exactly the integer sum of the model block's queries, and transformed
// parameters and generated quantities write out each answer.
void check_shape_fixture(const std::string& stem, int64_t n_params,
                         double origin_lp,
                         const std::map<std::string, double>& want) {
  using namespace stanli;
  const DataMap base =
      DataMap::from_json(slurp("tests/fixtures/" + stem + ".json"));
  std::vector<double> lp(2), q(n_params);
  std::vector<std::vector<double>> grad(2);
  for (int64_t i = 0; i < n_params; ++i) q[i] = 0.1 * (double)(i % 5) - 0.2;
  for (int jit = 0; jit < 2; ++jit) {
    const std::string engine = stem + (jit ? " jit" : " interpreter");
    if (jit) {
      test_unsetenv("STANLI_DISABLE_JIT");
      test_setenv("STANLI_JIT_FORCE", "1");
      test_setenv("STANLI_JIT_SYNC", "1");
    } else {
      test_setenv("STANLI_DISABLE_JIT", "1");
    }
    DataMap data = base;
    CompiledModel model = compile_model(fixture(stem), data);
    check(model.n_unconstrained == n_params, engine + " parameter count");
    check(model.write_array && !model.write_array->truncated,
          engine + " write_array compiled");
    Executor ex(model.program);
    std::vector<double> g(n_params);
    // At the origin every square and every Jacobian term is zero.
    for (int64_t i = 0; i < n_params; ++i) ex.params_data()[i] = 0;
    eq(engine + " lp at the origin is the sum of the shapes",
       ex.gradient(g.data()), origin_lp);
    for (int64_t i = 0; i < n_params; ++i) ex.params_data()[i] = q[i];
    lp[jit] = ex.gradient(g.data());
    grad[jit] = g;
    check(std::isfinite(lp[jit]), engine + " lp is finite");
    const bool native = jit && stanli::ir::jit_available();
    check(ex.runs_native() == native,
          engine + " gradient runs the pinned engine");
    if (model.write_array && !model.write_array->truncated) {
      Executor wex(std::move(model.write_array->program));
      for (int64_t i = 0; i < n_params; ++i) wex.params_data()[i] = q[i];
      wex.run_forward_only();
      check(wex.runs_native() == native,
            engine + " write_array runs the pinned engine");
      std::map<std::string, double> got;
      for (const auto& column : model.write_array->columns) {
        std::vector<std::string> names;
        column.append_names(names);
        const double* stored = wex.value_ptr(column.slot);
        for (int64_t i = 0; i < (int64_t)names.size(); ++i)
          got[names[(size_t)i]] = stored[column.storage_index(i)];
      }
      for (const auto& [name, value] : want) {
        check(got.count(name) == 1, engine + " write_array has " + name);
        if (got.count(name))
          eq(engine + " write_array " + name, got[name], value);
      }
    }
    test_unsetenv("STANLI_DISABLE_JIT");
    test_unsetenv("STANLI_JIT_FORCE");
    test_unsetenv("STANLI_JIT_SYNC");
  }
  eq(stem + " engines agree on lp", lp[1], lp[0]);
  for (int64_t i = 0; i < n_params; ++i)
    eq(stem + " engines agree on grad " + std::to_string(i), grad[1][i],
       grad[0][i]);
}

void test_dims_of_parameters() {
  // a, v, r, m, av, ar and the 3 unconstrained values of L.
  check_shape_fixture(
      "dims_param", 1 + 3 + 2 + 6 + 6 + 6 + 3, 91,
      {{"d_t.1", 3},   {"d_t.2", 1},  {"d_v.1", 3},  {"d_v.2", 1},
       {"d_r.1", 1},   {"d_r.2", 2},  {"d_m.1", 2},  {"d_m.2", 3},
       {"d_av.1", 3},  {"d_av.2", 2}, {"d_av.3", 1}, {"d_ar.1", 2},
       {"d_ar.2", 3},  {"d_L.1", 3},  {"d_L.2", 3},  {"n_a", 0},
       {"counts", 47}, {"g_g.1", 2},  {"g_g.2", 3},  {"g_v.1", 3},
       {"g_v.2", 1},   {"g_r.1", 1},  {"g_r.2", 2},  {"g_av.1", 3},
       {"g_av.2", 2},  {"g_av.3", 1}, {"g_ar.1", 2}, {"g_ar.2", 3},
       {"g_L.1", 3},   {"g_L.2", 3},  {"g_a", 0},    {"g_sum", 29},
       {"g_s1.1", 2},  {"g_s1.2", 1}, {"g_s2.1", 2}, {"g_s2.2", 1},
       {"g_s3.1", 3}});
  // v, r, m, av and ar, passed to a user function that stays a call.
  check_shape_fixture("dims_param_udf_o0", 4 + 2 + 6 + 6 + 6, 94, {{"s", 94}});
}

}  // namespace

int main() {
  for (const ValueCase& c : value_cases())
    run_case(c.what, [&] { run_value_case(c); });
  run_case("refusals", test_refusals);
  run_case("GQ data views", test_write_array_receives_data_views);
  run_case("empty data array matrix", test_empty_data_array_matrix);
  run_case("UDF array-matrix order", test_udf_array_matrix_order);
  run_case("effectful data UDF", test_effectful_data_udf);
  run_case("effectful int UDF", test_effectful_int_udf_is_not_observed);
  run_case("data size effect runs once", test_data_size_effect_runs_once);
  run_case("data size effect runs once per site",
           test_data_size_effect_runs_once_per_site);
  run_case("data size effect prints before a dimension error",
           test_data_size_effect_prints_before_dimension_error);
  run_case("empty destination checks its outer size",
           test_empty_destination_checks_outer_size);
  run_case("dims of parameters", test_dims_of_parameters);
  if (failures == 0) std::printf("test_lower_views OK\n");
  return failures == 0 ? 0 : 1;
}
