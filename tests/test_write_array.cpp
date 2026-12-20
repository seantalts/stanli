// CSV column naming and write_array structure.
//
// The column names are a contract with every downstream reader, and two of
// the rules were real bugs found only by diffing headers against CmdStan
// (tools/verify_refs.py --wa-headers, which needs CmdStan and cannot run in
// CI): a container is indexed even at length one (`vector[1] v` is v.1, not
// v), and a matrix carries two indices in column-major order (M.1.1, M.2.1,
// M.1.2). This test pins those rules in-repo, at two levels:
//
//   * csv_names on hand-built ParamViews, one per naming rule, and
//   * the whole pipeline on tests/fixtures/wanames.stan, whose expected
//     header was taken verbatim from a CmdStan run of the same model.
#include "env_helpers.hpp"
#include "portable_mir_writer.hpp"
#include "stanlir_census.hpp"
#include "stdout_capture.hpp"

#include <stanli/mir_decode.hpp>
#include <stanli/compile.hpp>
#include <stanli/execution_report.hpp>
#include "oplist.hpp"
#include <stanli/mir.hpp>
#include <stanli/mir_interp.hpp>
#include <stanli/optable.hpp>
#include <stanli/rng_draw.hpp>

#include <stan/math.hpp>
#include <stan/model/indexing.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect_eq(const std::string& what, const std::string& got,
               const std::string& want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %s\n  got  %s\n  want %s\n", what.c_str(), got.c_str(),
                want.c_str());
  }
}

void expect_idx(const std::string& what, size_t got, size_t want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %s: got %zu want %zu\n", what.c_str(), got, want);
  }
}

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

stanli::DataMap bound_check_data(int N = 1, int M = 1, int R = 1, int C = 1,
                                 int BR = 1, int BC = 1) {
  stanli::DataMap d;
  d.set_real("d", 0.0);
  d.set_real("raw", 0.0);
  d.set_int("N", N);
  d.set_int("M", M);
  d.set_real_array("lo", std::vector<double>((size_t)M, -10.0));
  d.set_int("R", R);
  d.set_int("C", C);
  d.set_int("BR", BR);
  d.set_int("BC", BC);
  d.set_real_array("matrix_lo",
                   std::vector<double>((size_t)BR * (size_t)BC, -10.0),
                   {BR, BC});
  return d;
}

std::vector<double> read_row(
    const std::vector<stanli::CompiledModel::ParamView>& columns,
    const stanli::Executor& ex) {
  std::vector<double> row;
  for (const auto& c : columns) {
    const double* p = ex.value_ptr(c.slot);
    for (int64_t i = 0; i < c.len; ++i) row.push_back(p[c.storage_index(i)]);
  }
  return row;
}

bool compiled_completely(const stanli::CompiledModel& cm,
                         const std::string& what) {
  if (cm.write_array && !cm.write_array->truncated) return true;
  ++failures;
  std::printf("FAIL %s did not compile completely: %s\n", what.c_str(),
              cm.write_array ? cm.write_array->truncated.value_or("").c_str()
                             : "no write_array");
  return false;
}

// The decoder must refuse the mutated MIR with `reason` in its message. Many
// malformed shapes that lowering guards against never get past the portable
// decoder's checks.
bool expect_rejected(const std::string& text, const stanli::DataMap& data,
                     const std::string& reason, const std::string& what) {
  try {
    (void)stanli::compile_model(text, data);
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(reason) != std::string::npos) return true;
    ++failures;
    std::printf("FAIL %s: rejected for another reason: %s\n", what.c_str(),
                e.what());
    return false;
  }
  ++failures;
  std::printf("FAIL %s: the mutation compiled\n", what.c_str());
  return false;
}

// write_array has no interpreted fallback. compile_model keeps log_prob and
// records why the section could not be lowered, naming `reason` (when
// non-empty); WriteArray::require(), which every driver that writes draws
// calls, refuses the model with that reason.
bool expect_wa_refused(const std::string& text, const stanli::DataMap& data,
                       const std::string& reason, const std::string& what) {
  try {
    const stanli::CompiledModel cm = stanli::compile_model(text, data);
    if (!cm.write_array || !cm.write_array->truncated) {
      ++failures;
      std::printf("FAIL %s: write_array compiled\n", what.c_str());
      return false;
    }
    if (!cm.write_array->columns.empty()) {
      ++failures;
      std::printf("FAIL %s: a refused write_array kept columns\n",
                  what.c_str());
      return false;
    }
    try {
      cm.write_array->require();
    } catch (const stanli::CompileError& e) {
      const std::string message = e.what();
      if (message.find("write_array cannot be compiled") != std::string::npos &&
          (reason.empty() || message.find(reason) != std::string::npos))
        return true;
      ++failures;
      std::printf("FAIL %s: refused for another reason: %s\n", what.c_str(),
                  e.what());
      return false;
    }
    ++failures;
    std::printf("FAIL %s: require() did not refuse\n", what.c_str());
    return false;
  } catch (const std::exception& e) {
    ++failures;
    std::printf("FAIL %s: compile_model threw: %s\n", what.c_str(), e.what());
    return false;
  }
}

void expect_compiled(const std::string& text, const stanli::DataMap& data,
                     const std::string& what) {
  try {
    const stanli::CompiledModel cm = stanli::compile_model(text, data);
    if (cm.write_array && !cm.write_array->truncated) return;
    ++failures;
    std::printf("FAIL %s: got %s\n", what.c_str(),
                cm.write_array ? cm.write_array->truncated.value_or("").c_str()
                               : "no write_array");
  } catch (const std::exception& e) {
    ++failures;
    std::printf("FAIL %s: did not compile: %s\n", what.c_str(), e.what());
  }
}

bool same_double_bytes(const std::vector<double>& a,
                       const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

// Evaluates the write_array program at q with a generator seeded by `seed`
// and returns the row.
std::vector<double> wa_row(const stanli::CompiledModel& cm,
                           const std::vector<double>& q, unsigned seed) {
  stanli::Executor wex(cm.write_array->program);
  std::copy(q.begin(), q.end(), wex.params_data());
  stanli::WaRng rng(seed);
  wex.run_forward_only(stanli::EvalState{&rng});
  return read_row(cm.write_array->columns, wex);
}

std::string joined(const std::vector<stanli::CompiledModel::ParamView>& cols) {
  std::string h;
  for (const auto& n : stanli::CompiledModel::csv_names(cols)) {
    if (!h.empty()) h += ',';
    h += n;
  }
  return h;
}

void test_naming_rules() {
  using PV = stanli::CompiledModel::ParamView;
  using N = PV::Naming;

  expect_eq("scalar is bare", joined({PV{"s", 0, 1, N::Scalar, 0}}), "s");
  // The length-one container: the bug was emitting "v".
  expect_eq("vector[1] is v.1", joined({PV{"v", 0, 1, N::Container, 0}}),
            "v.1");
  expect_eq("vector[3]", joined({PV{"v", 0, 3, N::Container, 0}}),
            "v.1,v.2,v.3");
  // The matrix: the bug was emitting M.1 .. M.6.
  expect_eq("matrix[2,3] col-major", joined({PV{"M", 0, 6, N::Matrix, 2}}),
            "M.1.1,M.2.1,M.1.2,M.2.2,M.1.3,M.2.3");
  PV array_vector{"V", 0, 4, N::Container, 0};
  array_vector.set_serial_layout({2, 2}, false);
  expect_eq("array[2] vector[2] first index fastest", joined({array_vector}),
            "V.1.1,V.2.1,V.1.2,V.2.2");
  const std::vector<int64_t> vector_storage{0, 2, 1, 3};
  for (int64_t i = 0; i < array_vector.len; ++i)
    if (array_vector.storage_index(i) != vector_storage[(size_t)i]) {
      ++failures;
      std::printf("FAIL array-vector storage index %lld: got %lld want %lld\n",
                  static_cast<long long>(i),
                  static_cast<long long>(array_vector.storage_index(i)),
                  static_cast<long long>(vector_storage[(size_t)i]));
    }
  PV array_matrix{"A", 0, 12, N::Matrix, 2};
  array_matrix.set_serial_layout({2, 2, 3}, true);
  expect_eq("array[2] matrix[2,3] first index fastest", joined({array_matrix}),
            "A.1.1.1,A.2.1.1,A.1.2.1,A.2.2.1,A.1.1.2,A.2.1.2,"
            "A.1.2.2,A.2.2.2,A.1.1.3,A.2.1.3,A.1.2.3,A.2.2.3");
  const std::vector<int64_t> matrix_storage{0, 6, 1, 7,  2, 8,
                                            3, 9, 4, 10, 5, 11};
  for (int64_t i = 0; i < array_matrix.len; ++i)
    if (array_matrix.storage_index(i) != matrix_storage[(size_t)i]) {
      ++failures;
      std::printf("FAIL array-matrix storage index %lld: got %lld want %lld\n",
                  static_cast<long long>(i),
                  static_cast<long long>(array_matrix.storage_index(i)),
                  static_cast<long long>(matrix_storage[(size_t)i]));
    }
  // Auto (the log_prob views): bare at length one, indexed above.
  expect_eq("auto scalar", joined({PV{"a", 0, 1, N::Auto, 0}}), "a");
  expect_eq("auto vector", joined({PV{"a", 0, 2, N::Auto, 0}}), "a.1,a.2");
}

void test_wanames_pipeline() {
  using namespace stanli;
  DataMap data;  // the model takes no data
  CompiledModel cm = compile_model(slurp("tests/fixtures/wanames.mir"), data);
  if (!cm.write_array || cm.write_array->columns.empty()) {
    ++failures;
    std::printf("FAIL wanames: no write_array\n");
    return;
  }
  expect_eq("wanames truncated", cm.write_array->truncated.value_or(""), "");
  // Taken verbatim from CmdStan's CSV for this model (diagnostic columns
  // dropped). Note gq's order: Stan flattens an array of vectors with the
  // FIRST index varying fastest, like everything else it serializes.
  expect_eq("wanames header (CmdStan-verbatim)",
            joined(cm.write_array->columns),
            "s,v.1,M.1.1,M.2.1,M.1.2,M.2.2,M.1.3,M.2.3,"
            "gq.1.1,gq.2.1,gq.1.2,gq.2.2");

  // Generated quantities but no transformed parameters: the two section
  // boundaries coincide, right after the three constrained parameters.
  expect_idx("wanames n_tp_start", cm.write_array->n_tp_start, 3);
  expect_idx("wanames n_gq_start", cm.write_array->n_gq_start, 3);

  // And the write_array program computes the right VALUES, not just names:
  // gq[i][j] = s + 10*i + j is exact arithmetic on the draw.
  Executor wex(std::move(cm.write_array->program));
  const double s = 0.375;
  wex.params_data()[0] = s;  // s is the first unconstrained parameter
  wex.run_forward_only();
  int64_t at = 0;
  double gq[4] = {0, 0, 0, 0};
  const auto names = CompiledModel::csv_names(cm.write_array->columns);
  for (const auto& c : cm.write_array->columns) {
    const double* p = wex.value_ptr(c.slot);
    for (int64_t k = 0; k < c.len; ++k, ++at)
      if (names[(size_t)at].rfind("gq.", 0) == 0) {
        const int i = names[(size_t)at][3] - '0';
        const int j = names[(size_t)at][5] - '0';
        gq[(i - 1) * 2 + (j - 1)] = p[k];
      }
  }
  for (int i = 1; i <= 2; ++i)
    for (int j = 1; j <= 2; ++j) {
      const double want = s + 10.0 * i + j;
      const double got = gq[(i - 1) * 2 + (j - 1)];
      if (got != want) {
        ++failures;
        std::printf("FAIL wanames gq.%d.%d: got %.17g want %.17g\n", i, j, got,
                    want);
      }
    }
}

// The whole write_array row of wanames, including the constrained
// parameters in CmdStan's column order.
void test_wanames_row() {
  using namespace stanli;
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/wanames.mir"), DataMap());
  if (!compiled_completely(cm, "wanames")) return;
  const std::vector<double> row =
      wa_row(cm, {0.375, 5.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0}, 1234);
  const std::vector<double> want{0.375, 5.0,  11.0,   12.0,   13.0,   14.0,
                                 15.0,  16.0, 11.375, 21.375, 12.375, 22.375};
  if (row != want) {
    ++failures;
    std::printf("FAIL wanames row\n");
    const size_t n = std::max(row.size(), want.size());
    for (size_t i = 0; i < n; ++i) {
      const double got = i < row.size() ? row[i] : NAN;
      const double expected = i < want.size() ? want[i] : NAN;
      if (got != expected)
        std::printf("  [%zu] got %.17g want %.17g\n", i, got, expected);
    }
  }
}

// CmdStan's write_array adds `target +=` to an accumulator that starts at 0,
// and target() reads it back: the generated C++ calls
// f_lp<propto__>(lp__, lp_accum__, pstream__) and then
// t = get_lp(lp__, lp_accum__). Here t = 0.5.
void test_write_array_target_increment() {
  using namespace stanli;
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/wa_interp_target.mir"), DataMap());
  if (!compiled_completely(cm, "wa_interp_target")) return;
  expect_eq("target increment header", joined(cm.write_array->columns), "p,t");
  if (wa_row(cm, {0.25}, 1234) != std::vector<double>{0.25, 0.5}) {
    ++failures;
    std::printf("FAIL target increment row\n");
  }
}

// A bare real container is NaN in every element the block never assigns,
// which is what CmdStan writes.
void test_gq_bare_fill_is_nan() {
  using namespace stanli;
  DataMap data;
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/gqbarefill.mir"), data);
  if (!cm.write_array || cm.write_array->columns.empty()) {
    ++failures;
    std::printf("FAIL gqbarefill: no write_array\n");
    return;
  }
  expect_eq("gqbarefill truncated", cm.write_array->truncated.value_or(""), "");
  expect_eq("gqbarefill header", joined(cm.write_array->columns),
            "mu,q.1,q.2,q.3");

  Executor wex(std::move(cm.write_array->program));
  wex.params_data()[0] = 0.375;
  wex.run_forward_only();
  std::vector<double> row;
  for (const auto& c : cm.write_array->columns) {
    const double* p = wex.value_ptr(c.slot);
    row.insert(row.end(), p, p + c.len);
  }
  expect_idx("gqbarefill row width", row.size(), 4);
  if (row.size() != 4) return;
  if (row[0] != 0.375 || row[1] != 5.0) {
    ++failures;
    std::printf("FAIL gqbarefill assigned elements: got %.17g %.17g\n", row[0],
                row[1]);
  }
  for (size_t i = 2; i < 4; ++i)
    if (!std::isnan(row[i])) {
      ++failures;
      std::printf("FAIL gqbarefill q.%zu: got %.17g want nan\n", i, row[i]);
    }
}

// Generated quantities may reuse a model-block name at a different width.
// The CSV carries the generated-quantities declaration only.
void test_gq_name_shadowing() {
  using namespace stanli;
  DataMap data;
  CompiledModel cm = compile_model(slurp("tests/fixtures/gqshadow.mir"), data);
  if (!cm.write_array || cm.write_array->columns.empty()) {
    ++failures;
    std::printf("FAIL gqshadow: no write_array\n");
    return;
  }
  expect_eq("gqshadow truncated", cm.write_array->truncated.value_or(""), "");
  expect_eq("gqshadow header", joined(cm.write_array->columns), "mu,x.1,x.2");

  const std::vector<double> want{0.375, 3.75, 7.5};
  auto expect_row = [&](const char* what, const std::vector<double>& got) {
    if (got != want) {
      ++failures;
      std::printf("FAIL gqshadow %s row\n", what);
      const size_t n = std::max(got.size(), want.size());
      for (size_t i = 0; i < n; ++i)
        std::printf("  [%zu] got %.17g want %.17g\n", i,
                    i < got.size() ? got[i] : NAN,
                    i < want.size() ? want[i] : NAN);
    }
  };

  Executor wex(std::move(cm.write_array->program));
  wex.params_data()[0] = 0.375;
  wex.run_forward_only();
  std::vector<double> row;
  for (const auto& c : cm.write_array->columns) {
    const double* p = wex.value_ptr(c.slot);
    row.insert(row.end(), p, p + c.len);
  }
  expect_row("compiled", row);
}

// CmdStan's write_array runs `target +=` into its own accumulator, which
// starts at zero, and skips `jacobian +=`. target() inside an _lp function
// reads that accumulator. Here t = 0.5 + 0.375 + 1 and u = 0.875 + 0.5 + 1.
void test_write_array_target_lp() {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/wa_target_lp.mir");
  const std::vector<double> want{0.25, 1.875, 2.375};
  auto expect_row = [&](const char* what, const std::vector<double>& got) {
    if (got == want) return;
    ++failures;
    std::printf("FAIL wa_target_lp %s row\n", what);
    for (size_t i = 0; i < std::max(got.size(), want.size()); ++i)
      std::printf("  [%zu] got %.17g want %.17g\n", i,
                  i < got.size() ? got[i] : NAN,
                  i < want.size() ? want[i] : NAN);
  };

  CompiledModel cm = compile_model(text, DataMap());
  if (compiled_completely(cm, "wa_target_lp")) {
    Executor wex(std::move(cm.write_array->program));
    wex.params_data()[0] = 0.25;
    wex.run_forward_only();
    expect_row("compiled", read_row(cm.write_array->columns, wex));
  }
}

// The `~` statement adds a target term to write_array before the `||` on a
// parameter. With the legacy graph engine, that `||` refused, and a stale
// target term left by the rollback crashed fuzz seeds 530 and 4962. The `||`
// now lowers, so the program gives the row.
void test_write_array_tp_lp_refused() {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/wa_tp_lp_refused.mir");
  CompiledModel cm = compile_model(text, DataMap());
  if (!compiled_completely(cm, "wa_tp_lp_refused")) return;
  Executor wex(std::move(cm.write_array->program));
  for (const double p : {0.25, 1.0, 3.0}) {
    wex.params_data()[0] = p;
    wex.run_forward_only();
    const double outside = p < 0.5 || p > 2;
    if (read_row(cm.write_array->columns, wex) !=
        std::vector<double>{p, outside, outside}) {
      ++failures;
      std::printf("FAIL wa_tp_lp_refused: row at p = %g\n", p);
    }
  }
}

// Caller-owned RNG and runtime control in one compiled section.
void test_gqrng_compiled() {
  using namespace stanli;
  DataMap data;
  data.set_int("N", 5);
  const std::string text = slurp("tests/fixtures/gqrng.mir");
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "gqrng")) return;
  expect_eq("gqrng header", joined(cm.write_array->columns),
            "sigma,yrep,crep,branchy,p");
  // One constrained parameter, no transformed parameters, the rest
  // generated quantities.
  expect_idx("gqrng n_tp_start", cm.write_array->n_tp_start, 1);
  expect_idx("gqrng n_gq_start", cm.write_array->n_gq_start, 1);
  Executor wex(cm.write_array->program);
  wex.params_data()[0] = std::log(1.7);  // sigma's unconstrained form
  WaRng rng(42);
  const auto draw = [&] {
    wex.run_forward_only(EvalState{&rng});
    return read_row(cm.write_array->columns, wex);
  };
  const std::vector<double> r1 = draw();
  if (r1.size() != 5) {
    ++failures;
    std::printf("FAIL gqrng: row size %zu\n", r1.size());
    return;
  }
  auto expect_val = [&](const char* what, double got, double want) {
    if (got != want) {
      ++failures;
      std::printf("FAIL gqrng %s: got %.17g want %.17g\n", what, got, want);
    }
  };
  const double sigma = std::exp(std::log(1.7));
  WaRng ref(42);
  const double want_yrep = stan::math::normal_rng(0, sigma, ref.gen());
  const int want_crep = stan::math::binomial_rng(5, 0.5, ref.gen());
  expect_val("sigma passthrough", r1[0], sigma);
  expect_val("yrep", r1[1], want_yrep);
  expect_val("crep", r1[2], (double)want_crep);
  expect_val("branchy (sigma > 1)", r1[3], 1.0);
  expect_val("prod", r1[4], 6.0);
  rng.seed(42);
  const std::vector<double> r2 = draw();
  if (r1 != r2) {
    ++failures;
    std::printf("FAIL gqrng: same seed, different row\n");
  }
  const std::vector<double> r3 = draw();
  if (r3[1] == r1[1]) {
    ++failures;
    std::printf("FAIL gqrng: RNG stream did not advance across draws\n");
  }
}

// gumbel_rng, dirichlet_rng and beta_binomial_rng all have kernels, so the
// whole generated-quantities section compiles completely. Drive the compiled
// program and check every draw matches stan-math on a parallel WaRng
// consumed in the same source order: gumbel first, then the whole-vector
// dirichlet, then the integer beta_binomial.
void test_compiled_extra_rng() {
  using namespace stanli;
  DataMap data;
  data.set_int("N", 10);
  const std::string text = slurp("tests/fixtures/gqrng_extra.mir");
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "gqrng_extra")) return;
  expect_eq("gqrng_extra columns", joined(cm.write_array->columns),
            "sigma,g,d.1,d.2,d.3,bb");

  Executor wex(std::move(cm.write_array->program));
  wex.params_data()[0] = std::log(1.3);  // sigma's unconstrained log_sd form
  const auto wa_row = [&](WaRng& rng) {
    wex.run_forward_only(EvalState{&rng});
    return read_row(cm.write_array->columns, wex);
  };

  WaRng wa_rng(7), ref(7);
  const std::vector<double> row = wa_row(wa_rng);
  if (row.size() != 6) {
    ++failures;
    std::printf("FAIL gqrng_extra: row size %zu\n", row.size());
    return;
  }
  auto& g = ref.gen();
  const double want_g = stan::math::gumbel_rng(0.5, 1.3, g);
  Eigen::VectorXd alpha(3);
  alpha << 1.0, 2.0, 3.0;
  const Eigen::VectorXd want_d = stan::math::dirichlet_rng(alpha, g);
  const int want_bb = stan::math::beta_binomial_rng(10, 2.0, 3.0, g);

  auto expect_val = [&](const char* what, double got, double want) {
    if (got != want) {
      ++failures;
      std::printf("FAIL gqrng_extra %s: got %.17g want %.17g\n", what, got,
                  want);
    }
  };
  expect_val("sigma passthrough", row[0], 1.3);
  expect_val("gumbel draw", row[1], want_g);
  expect_val("dirichlet[0]", row[2], want_d[0]);
  expect_val("dirichlet[1]", row[3], want_d[1]);
  expect_val("dirichlet[2]", row[4], want_d[2]);
  expect_val("beta_binomial draw", row[5], (double)want_bb);
  if (std::abs((row[2] + row[3] + row[4]) - 1.0) > 1e-12) {
    ++failures;
    std::printf("FAIL gqrng_extra: dirichlet draw is not a simplex\n");
  }
}

// RNG draws inside a runtime-control region: the section compiles, and the
// program runs its OP_RNG kernel inside the region. stan-math on a parallel
// stream is the reference: the same draws, in the same order, at the same
// positions in one stream.
void test_compiled_region_rng() {
  using namespace stanli;
  DataMap data;
  data.set_int("K", 3);
  const std::string text = slurp("tests/fixtures/gqrngregion.mir");
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "gqrngregion")) return;
  expect_eq("gqrngregion columns", joined(cm.write_array->columns),
            "sigma,e,n,d.1,d.2,d.3,mn.1,mn.2,mn.3,i");

  const double sigma = 1.4;
  Executor wex(std::move(cm.write_array->program));
  wex.params_data()[0] = std::log(sigma);  // sigma's unconstrained form
  WaRng wa_rng(11);
  wex.run_forward_only(EvalState{&wa_rng});
  std::vector<double> row = read_row(cm.write_array->columns, wex);

  if (row.size() != 10) {
    ++failures;
    std::printf("FAIL gqrngregion: row size %zu\n", row.size());
    return;
  }

  WaRng ref(11);
  auto& g = ref.gen();
  const double want_e = stan::math::exponential_rng(sigma, g);
  const double want_n = stan::math::normal_rng(0.5, sigma, g);
  const Eigen::VectorXd want_d =
      stan::math::dirichlet_rng(Eigen::VectorXd::Constant(3, 1.5), g);
  const Eigen::VectorXd want_mn = stan::math::multi_normal_rng(
      Eigen::VectorXd::Constant(3, 0.25),
      Eigen::MatrixXd(Eigen::VectorXd::Constant(3, sigma).asDiagonal()), g);

  auto expect_val = [&](const char* what, double got, double want) {
    if (got != want) {
      ++failures;
      std::printf("FAIL gqrngregion %s: got %.17g want %.17g\n", what, got,
                  want);
    }
  };
  expect_val("sigma passthrough", row[0], sigma);
  expect_val("exponential draw", row[1], want_e);
  expect_val("normal draw", row[2], want_n);
  for (int i = 0; i < 3; ++i) {
    expect_val("dirichlet draw", row[(size_t)(3 + i)], want_d[i]);
    expect_val("multi_normal draw", row[(size_t)(6 + i)], want_mn[i]);
  }
  // The loop counter is a generated quantity like any other, and the region
  // has to carry its final value out rather than the initializer.
  expect_val("loop counter", row[9], 2.0);
}

// The same, with a region whose inputs are all data -- exactly what constant
// folding looks for. Folding an effect would run it once while compiling and
// hand every later evaluation the same stored number, so check end to end
// that two draws stay two draws and two rows stay two rows.
void test_region_rng_is_not_folded() {
  using namespace stanli;
  DataMap data = DataMap::from_json_file("tests/fixtures/gqrngfold.json");
  const std::string text = slurp("tests/fixtures/gqrngfold.mir");
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "gqrngfold")) return;
  Executor wex(std::move(cm.write_array->program));
  WaRng rng(5);
  const auto draw_row = [&]() {
    wex.run_forward_only(EvalState{&rng});
    return read_row(cm.write_array->columns, wex);
  };
  const std::vector<double> first = draw_row();
  const std::vector<double> second = draw_row();

  WaRng ref(5);
  auto& g = ref.gen();
  auto expect_val = [&](const char* what, double got, double want) {
    if (got != want) {
      ++failures;
      std::printf("FAIL gqrngfold %s: got %.17g want %.17g\n", what, got, want);
    }
  };
  for (const std::vector<double>* row : {&first, &second}) {
    expect_val("d1", (*row)[0], stan::math::exponential_rng(2.0, g));
    expect_val("d2", (*row)[1], stan::math::exponential_rng(2.0, g));
  }
  // Stated directly as well as through stan-math: a folded region would
  // repeat one stored value in both columns of both rows.
  if (first[0] == first[1] || first == second) {
    ++failures;
    std::printf("FAIL gqrngfold: the region's draws were folded away\n");
  }
}

// neg_binomial_2_lpmf and multi_normal_lpdf as value-returning densities in
// a runtime-control region, where the integer outcome is known only at run
// time. Check the accumulated values against stan-math directly.
void test_compiled_gq_densities() {
  using namespace stanli;
  DataMap data = DataMap::from_json_file("tests/fixtures/gqdensity.json");
  const std::string text = slurp("tests/fixtures/gqdensity.mir");
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "gqdensity")) return;
  const std::vector<double> row = wa_row(cm, {0.4, -0.7}, 11);
  expect_eq("gqdensity header", joined(cm.write_array->columns),
            "mu.1,mu.2,nb,mvn,i");
  expect_idx("gqdensity row width", row.size(), 5);
  if (row.size() != 5) return;

  const std::vector<int> counts = {3, 0};
  double want_nb = 0.0;
  for (int k = 0; k < 2; ++k)
    want_nb += stan::math::neg_binomial_2_lpmf(counts[k], 2.0, 1.5);
  Eigen::VectorXd y(2), m(2);
  y << 0.5, -1.0;
  m << 0.4, -0.7;
  Eigen::MatrixXd S(2, 2);
  S << 2.0, 0.3, 0.3, 1.0;
  const double want_mvn = 2.0 * stan::math::multi_normal_lpdf(y, m, S);

  auto expect_close = [&](const char* what, double got, double want) {
    if (std::abs(got - want) > 1e-12) {
      ++failures;
      std::printf("FAIL gqdensity %s: got %.17g want %.17g\n", what, got, want);
    }
  };
  expect_close("neg_binomial_2 accumulation", row[2], want_nb);
  expect_close("multi_normal accumulation", row[3], want_mvn);
}

// The GP covariances over array[N] vector[D] coordinates.
void test_compiled_gq_gp_covariances() {
  using namespace stanli;
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/gpmatern.mir"), DataMap());
  if (!compiled_completely(cm, "gpmatern")) return;

  std::vector<Eigen::VectorXd> pts(3, Eigen::VectorXd(2));
  pts[0] << 0.3, -0.7;
  pts[1] << 1.1, -0.2;
  pts[2] << 0.4, 0.9;
  // alpha and rho have lower bounds of zero, so their unconstrained values
  // are logs.
  const double alpha = std::exp(std::log(0.85)), rho = std::exp(std::log(1.3));
  std::vector<double> q;
  for (int n = 0; n < 3; ++n)
    for (int d = 0; d < 2; ++d) q.push_back(pts[(size_t)n](d));
  q.push_back(std::log(0.85));
  q.push_back(std::log(1.3));

  const std::vector<double> row = wa_row(cm, q, 7);
  expect_idx("gpmatern row width", row.size(), 44);
  if (row.size() != 44) return;

  const Eigen::MatrixXd want[4] = {
      stan::math::gp_exp_quad_cov(pts, alpha, rho),
      stan::math::gp_matern32_cov(pts, alpha, rho),
      stan::math::gp_matern52_cov(pts, alpha, rho),
      stan::math::gp_exponential_cov(pts, alpha, rho)};
  const char* labels[4] = {"Kq", "K32", "K52", "Kexp"};
  for (int k = 0; k < 4; ++k)
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 3; ++i) {
        const double got = row[(size_t)(8 + 9 * k + 3 * j + i)];
        const double expected = want[k](i, j);
        if (std::abs(got - expected) >
            1e-13 * std::max(1.0, std::abs(expected))) {
          ++failures;
          std::printf("FAIL gpmatern %s(%d,%d): got %.17g want %.17g\n",
                      labels[k], i + 1, j + 1, got, expected);
        }
      }
}

// multiply_lower_tri_self_transpose in a runtime-control region. The whole
// section compiles. The function zeros A's upper triangle before forming L L',
// so a full A * A' would disagree on every entry that touches a dropped
// element.
void test_compiled_multiply_lower_tri() {
  using namespace stanli;
  DataMap data;
  data.set_int("M", 3);
  const std::string text = slurp("tests/fixtures/mlt.mir");
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "mlt")) return;
  // Column-major A with a non-zero upper triangle that must be ignored.
  const double a[9] = {1.0, 0.4, -0.2, 5.0, 2.0, 0.7, 9.0, 8.0, 3.0};

  Executor wex(std::move(cm.write_array->program));
  std::copy(a, a + 9, wex.params_data());
  WaRng wa_rng(3);
  wex.run_forward_only(EvalState{&wa_rng});
  std::vector<double> row = read_row(cm.write_array->columns, wex);

  Eigen::MatrixXd Am(3, 3);
  for (int c = 0; c < 3; ++c)
    for (int r = 0; r < 3; ++r) Am(r, c) = a[c * 3 + r];
  const Eigen::MatrixXd want =
      stan::math::multiply_lower_tri_self_transpose(Am);
  for (int c = 0; c < 3; ++c)
    for (int r = 0; r < 3; ++r) {
      const double got = row.at((size_t)(9 + c * 3 + r));
      if (got != want(r, c)) {
        ++failures;
        std::printf("FAIL mlt P(%d,%d): got %.17g want %.17g\n", r, c, got,
                    want(r, c));
      }
    }
}

// An array of matrices carries two layouts at once: the array index is
// outermost with each element contiguous, and within an element the storage
// is column-major. Reading m[k, i, j] with one row-major stride computation
// over all three dimensions transposes every element while leaving the
// column names right, which is invisible in the log density (nothing
// indexes a whole matrix by scalar) and wrong in every draw.
void test_array_of_matrix_columns() {
  using namespace stanli;
  DataMap data = DataMap::from_json_file("tests/fixtures/amatwa.json");
  CompiledModel cm = compile_model(slurp("tests/fixtures/amatwa.mir"), data);
  if (!cm.write_array || cm.write_array->columns.empty()) {
    ++failures;
    std::printf("FAIL amatwa: no write_array\n");
    return;
  }
  Executor wex(std::move(cm.write_array->program));
  // Distinct values, so any misplaced element names itself.
  for (int64_t k = 0; k < wex.n_params(); ++k) wex.params_data()[k] = (double)k;
  wex.run_forward_only();

  std::map<std::string, double> row;
  const auto names = CompiledModel::csv_names(cm.write_array->columns);
  int64_t at = 0;
  for (const auto& c : cm.write_array->columns) {
    const double* p = wex.value_ptr(c.slot);
    for (int64_t k = 0; k < c.len; ++k, ++at) row[names[(size_t)at]] = p[k];
  }
  auto expect_val = [&](const std::string& col, double want) {
    auto it = row.find(col);
    if (it == row.end()) {
      ++failures;
      std::printf("FAIL amatwa: no column %s\n", col.c_str());
    } else if (it->second != want) {
      ++failures;
      std::printf("FAIL amatwa %s: got %.17g want %.17g\n", col.c_str(),
                  it->second, want);
    }
  };
  for (int k = 1; k <= 2; ++k)
    for (int i = 1; i <= 2; ++i)
      for (int j = 1; j <= 3; ++j) {
        const std::string ix = "." + std::to_string(k) + "." +
                               std::to_string(i) + "." + std::to_string(j);
        // element (i, j) of matrix k sits at 6*(k-1) + 2*(j-1) + (i-1)
        expect_val("m" + ix, (double)(6 * (k - 1) + 2 * (j - 1) + (i - 1)));
        // the generated quantity says which cell it thinks it is
        expect_val("g" + ix, (double)(100 * k + 10 * i + j));
        // and so does the data it copied
        expect_val("gd" + ix, (double)(100 * k + 10 * i + j));
      }
}

// The RNG state belongs to the CALLER, not to the model. One write_array
// executor serves any number of independent streams, which is what lets
// concurrent chains draw generated quantities through one shared model
// without sharing a stream -- the thing a model-owned member cannot express.
void test_caller_owned_rng() {
  using namespace stanli;
  DataMap data;
  data.set_int("N", 5);
  CompiledModel cm = compile_model(slurp("tests/fixtures/gqrng.mir"), data);
  if (!compiled_completely(cm, "gqrng")) return;
  Executor wex(cm.write_array->program);
  wex.params_data()[0] = std::log(1.7);
  const auto eval = [&](WaRng& rng) {
    wex.run_forward_only(EvalState{&rng});
    return read_row(cm.write_array->columns, wex);
  };

  // Two states, same seed, interleaved through ONE executor: each
  // advances on its own, so the two sequences agree draw for draw.
  WaRng a(42), b(42);
  const std::vector<double> a1 = eval(a);
  const std::vector<double> b1 = eval(b);
  if (a1 != b1) {
    ++failures;
    std::printf("FAIL caller-owned rng: same seed, different first draw\n");
  }
  const std::vector<double> a2 = eval(a);
  const std::vector<double> b2 = eval(b);
  if (a2 != b2) {
    ++failures;
    std::printf("FAIL caller-owned rng: streams diverged on the second draw\n");
  }
  if (a2[1] == a1[1]) {
    ++failures;
    std::printf("FAIL caller-owned rng: stream did not advance\n");
  }
  // A distinct seed is a distinct stream.
  WaRng c(43);
  const std::vector<double> c1 = eval(c);
  if (c1[1] == a1[1]) {
    ++failures;
    std::printf("FAIL caller-owned rng: seed 43 matched seed 42\n");
  }
}

void test_transformed_parameter_checks() {
  using namespace stanli;
  const std::string mir = slurp("tests/fixtures/data_and_tp_checks.mir");
  DataMap data = bound_check_data();
  CompiledModel cm = compile_model(mir, data);
  if (!cm.write_array) {
    ++failures;
    std::printf("FAIL bound-check fixture has no compiled write_array\n");
    return;
  }

  Executor wex(std::move(cm.write_array->program));
  wex.params_data()[0] = -1.0;
  bool wa_rejected = false;
  try {
    wex.run_forward_only();
  } catch (const std::domain_error& e) {
    wa_rejected = std::string(e.what()).find("z") != std::string::npos;
  }
  if (!wa_rejected) {
    ++failures;
    std::printf("FAIL compiled write_array did not enforce z lower bound\n");
  }

  auto compiled_shape_rejects = [&](DataMap mismatch, double x,
                                    const std::string& name) {
    try {
      CompiledModel bad = compile_model(mir, mismatch);
      if (!bad.write_array) return false;
      Executor ex(std::move(bad.write_array->program));
      ex.params_data()[0] = x;
      try {
        ex.run_forward_only();
      } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find(name) != std::string::npos;
      }
    } catch (const std::exception&) {
    }
    return false;
  };
  const DataMap vector_mismatch = bound_check_data(1, 2);
  const DataMap matrix_mismatch = bound_check_data(1, 1, 1, 2, 2, 1);
  if (!compiled_shape_rejects(vector_mismatch, 0.0, "bounded")) {
    ++failures;
    std::printf("FAIL write_array vector-bound mismatch phase\n");
  }
  if (!compiled_shape_rejects(vector_mismatch, -1.0, "bounded")) {
    ++failures;
    std::printf("FAIL write_array dimension-check ordering\n");
  }
  if (!compiled_shape_rejects(matrix_mismatch, 0.0, "bounded_matrix")) {
    ++failures;
    std::printf("FAIL write_array matrix-bound mismatch phase\n");
  }
}

}  // namespace

namespace {
// The program keeps a loop rather than unrolling it.
bool retains_loop(const stanli::ModelProgram& g) {
  return stanli::testutil::count_direct_ops(g, stanli::ir::OpKind::For) > 0;
}
}  // namespace

// write_array retains the same data-bounded loop that log_prob retains as a
// StanLIR For, and its rows match `want` (the row at mu from a generator
// seeded by 7) at three points.
void expect_retained_write_array_loop(
    const std::string& stem, const stanli::DataMap& data,
    const std::function<std::vector<double>(double, stanli::WaRng&)>& want) {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/" + stem + ".mir");

  CompiledModel cm = compile_model(text, data);
  if (!retains_loop(cm.program)) {
    ++failures;
    std::printf(
        "FAIL %s: log_prob did not retain the transformed-parameter loop\n",
        stem.c_str());
  }
  if (!cm.write_array) {
    ++failures;
    std::printf("FAIL %s: no write_array\n", stem.c_str());
    return;
  }
  if (cm.write_array->truncated.has_value()) {
    ++failures;
    std::printf("FAIL %s write_array truncated: %s\n", stem.c_str(),
                cm.write_array->truncated.value_or("").c_str());
  }
  if (!retains_loop(cm.write_array->program)) {
    ++failures;
    std::printf("FAIL %s: write_array did not keep the loop as a StanLIR For\n",
                stem.c_str());
  }

  std::vector<std::vector<double>> wa_rows;
  for (double mu : {1.3, -0.7, 0.05}) {
    wa_rows.push_back(wa_row(cm, {mu}, 7));
    WaRng rng(7);
    if (!same_double_bytes(wa_rows.back(), want(mu, rng))) {
      ++failures;
      std::printf("FAIL %s at mu=%g: row differs from Stan Math\n",
                  stem.c_str(), mu);
    }
  }
  if (wa_rows[0] == wa_rows[1] || wa_rows[1] == wa_rows[2]) {
    ++failures;
    std::printf("FAIL %s: draws did not vary\n", stem.c_str());
  }
}

double alternating(int i) { return (i % 2 == 0) ? 1.5 : -1.5; }

stanli::DataMap alternating_y(int n) {
  stanli::DataMap data;
  data.set_int("N", n);
  std::vector<double> y(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) y[static_cast<size_t>(i)] = alternating(i);
  data.set_real_array("y", y);
  return data;
}

// A large data-bounded for loop with an if/else in each iteration computes
// a transformed parameter vector in the model. log_prob keeps it as a loop,
// and write_array has to keep the same loop rather than unroll it.
void test_write_array_retained_loop() {
  const int n = 32;
  expect_retained_write_array_loop(
      "structured_wa_region", alternating_y(n),
      [](double mu, stanli::WaRng& rng) {
        std::vector<double> row{mu}, noisy;
        for (int i = 0; i < n; ++i) {
          const double y = alternating(i);
          const double z = mu * y > 0 ? mu + y : -mu + y;
          row.push_back(z);
          noisy.push_back(stan::math::normal_rng(z, 1.0, rng.gen()));
        }
        row.insert(row.end(), noisy.begin(), noisy.end());
        return row;
      });
}

// write_array only runs forward, so its executor keeps no adjoint for any
// slot, and a copy of it keeps none either. Asking it for a gradient is an
// error rather than a read of storage it never allocated.
void test_write_array_forward_only() {
  using namespace stanli;
  DataMap data;
  data.set_int("N", 6);
  data.set_int_array("y", {0, 3, 1, 7, 2, 4});
  data.set_real_array("x", {0.1, -0.4, 0.8, 0.3, -1.2, 0.5});
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/wa_scratch.mir"), data);
  if (!compiled_completely(cm, "forward-only write_array")) return;
  Executor wex(cm.write_array->program);
  const Executor copy(wex);
  if (wex.adjoint_storage_size() != 0 || copy.adjoint_storage_size() != 0) {
    ++failures;
    std::printf("FAIL forward-only write_array keeps %lld adjoints\n",
                (long long)wex.adjoint_storage_size());
  }
  // A small executor is cheap to copy, so each chain gets its own.
  if (wex.storage_bytes() <= 0 || share_across_chains(wex, 4) ||
      share_across_chains(wex, 1)) {
    ++failures;
    std::printf("FAIL small write_array executor (%lld bytes) is shared\n",
                (long long)wex.storage_bytes());
  }
  bool threw = false;
  try {
    std::vector<double> g(static_cast<size_t>(wex.n_params()));
    wex.gradient(g.data());
  } catch (const std::logic_error&) {
    threw = true;
  }
  if (!threw) {
    ++failures;
    std::printf("FAIL forward-only write_array ran a gradient\n");
  }
}

// The rows of a forward-only write_array executor match an executor of the
// same program that is not marked forward-only.
void test_write_array_reused_values() {
  using namespace stanli;
  DataMap data;
  data.set_int("N", 64);
  data.set_int("T", 8);
  std::vector<double> x(64);
  for (int i = 0; i < 64; ++i) x[(size_t)i] = 0.25 * (i % 5) - 0.5;
  data.set_real_array("x", x);
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/structured_wa_carried.mir"), data);
  if (!compiled_completely(cm, "reused write_array values")) return;
  ModelProgram separate = cm.write_array->program;
  separate.forward_only = false;
  Executor reused(cm.write_array->program), own(std::move(separate));
  for (const double mu : {0.4, -1.1, 2.0}) {
    reused.params_data()[0] = own.params_data()[0] = mu;
    WaRng a(3), b(3);
    reused.run_forward_only(EvalState{&a});
    own.run_forward_only(EvalState{&b});
    if (!same_double_bytes(read_row(cm.write_array->columns, reused),
                           read_row(cm.write_array->columns, own))) {
      ++failures;
      std::printf("FAIL reused write_array values: rows differ at mu=%g\n", mu);
    }
  }
}

// The transformed-parameter block carries a data-only sibling statement
// (an is_nan check on a value a preceding while loop produced, so it is
// not foldable) beside the 32-plus-trip parameter-branching loop. The
// sibling must not stop write_array from keeping the loop as a loop.
void test_write_array_block_order() {
  const int n = 32;
  stanli::DataMap data = alternating_y(n);
  data.set_int("lim", 3);
  data.set_int_array("whenmat", std::vector<int>(40, 1), {8, 5});
  // The while loop leaves acc at lim, and every whenmat entry is 1.
  expect_retained_write_array_loop(
      "structured_wa_block_order", data, [](double mu, stanli::WaRng&) {
        std::vector<double> row{mu};
        for (int i = 0; i < n; ++i) {
          const double y = alternating(i);
          row.push_back(mu * y > 0 ? mu + 3.0 : -mu * y + 3.0);
        }
        return row;
      });
}

// normal_rng(vector, vector) and normal_rng(vector, real) both return
// array[] real. The scalar RNG lowering has to broadcast each argument
// (scalar or vector-length) and draw one element at a time in Stan's stream
// order. The reference makes the same two calls with Stan Math on a
// generator with the same seed, at the mu and sigma of the compiled row.
void test_write_array_vector_rng() {
  using namespace stanli;
  const int k = 4;
  DataMap data;
  data.set_int("K", k);
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/gqrng_vector.mir"), data);
  if (!compiled_completely(cm, "gqrng_vector")) return;
  std::vector<std::vector<double>> wa_rows;
  for (int draw = 0; draw < 3; ++draw) {
    std::vector<double> q(static_cast<size_t>(cm.n_unconstrained));
    for (size_t j = 0; j < q.size(); ++j)
      q[j] = 0.2 * static_cast<double>(draw + 1) + 0.1 * static_cast<double>(j);
    wa_rows.push_back(wa_row(cm, q, 11 + draw));
    const std::vector<double>& row = wa_rows.back();
    if (row.size() != static_cast<size_t>(3 * k + 1)) {
      ++failures;
      std::printf("FAIL gqrng_vector draw %d: row has %zu columns\n", draw,
                  row.size());
      return;
    }
    Eigen::VectorXd mu(k);
    for (int i = 0; i < k; ++i) mu(i) = row[static_cast<size_t>(i)];
    const double sigma = row[static_cast<size_t>(k)];
    WaRng rng(11 + draw);
    const std::vector<double> vv = stan::math::normal_rng(
        mu, Eigen::VectorXd::Constant(k, sigma), rng.gen());
    const std::vector<double> vr = stan::math::normal_rng(mu, sigma, rng.gen());
    std::vector<double> want(row.begin(), row.begin() + k + 1);
    want.insert(want.end(), vv.begin(), vv.end());
    want.insert(want.end(), vr.begin(), vr.end());
    if (!same_double_bytes(row, want)) {
      ++failures;
      std::printf("FAIL gqrng_vector draw %d: row differs from Stan Math\n",
                  draw);
    }
  }
  if (wa_rows[0] == wa_rows[1] || wa_rows[1] == wa_rows[2]) {
    ++failures;
    std::printf("FAIL gqrng_vector: draws did not vary\n");
  }
}

// A loop over the data whose body calls csr_extract_w on a parameter
// matrix, which StanLIR does not lower, so compile_model refuses the model
// and names the call. N=1 once crashed the rollback of
// the legacy graph engine.
void test_write_array_selected_loop_overflow() {
  using namespace stanli;
  const std::string text =
      slurp("tests/fixtures/gq_selected_loop_overflow.mir");
  for (const int n : {32, 1}) {
    const std::string what = "gq_selected_loop_overflow N=" + std::to_string(n);
    DataMap data;
    data.set_int("N", n);
    std::vector<double> y(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i)
      y[static_cast<size_t>(i)] = (i % 2 == 0) ? 1.5 : -1.5;
    data.set_real_array("y", y);
    expect_wa_refused(text, data, "csr_extract_w", what);
  }
}

// A generated quantity the optimizer folds to a constant: --O1 replaces
// the FnWriteParam's variable reference with the literal value, so the
// column's name has to come from the program's output_vars instead. The
// program lowers the value like any other expression.
void test_constant_folded_gq_column() {
  using namespace stanli;
  DataMap data;
  data.set_real_array("rectangular", {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {3, 2});
  const std::string text = slurp("tests/fixtures/gqconst.mir");
  CompiledModel cm = compile_model(text, data);
  if (!cm.write_array || cm.write_array->truncated.has_value()) {
    ++failures;
    std::printf("FAIL gqconst did not compile completely: %s\n",
                cm.write_array ? cm.write_array->truncated.value_or("").c_str()
                               : "no write_array");
    return;
  }
  expect_eq("gqconst header", joined(cm.write_array->columns),
            "x,z,extracted.1,extracted.2");

  const std::vector<double> row = wa_row(cm, {0.25}, 1);
  if (row.size() != 4 || row[0] != 0.25 || row[1] != 3.0 || row[2] != 1.0 ||
      row[3] != 5.0) {
    ++failures;
    std::printf("FAIL gqconst row: got %zu values\n", row.size());
  }
}

// mean() of autodiff values adds in order, as Stan Math's does, and mean()
// of values without autodiff is compensated: with these cancelling values
// the first give 0.25 (0 for Y) and the second the exact 0.5. That gives lp
// 52.25 and 0.5 for every generated quantity, which are all doubles.
// CmdStan gives lp 51.75 and 0.25 for m_row: it adds contiguous data in
// Eigen's packets, which are exact here, and a strided row in order.
void test_mean_grouping() {
  using namespace stanli;
  DataMap data = DataMap::from_json_file("tests/fixtures/mean_grouping.json");
  const std::string text = slurp("tests/fixtures/mean_grouping.mir");
  CompiledModel cm = compile_model(text, data);
  if (!cm.write_array || cm.write_array->truncated.has_value()) {
    ++failures;
    std::printf("FAIL mean_grouping did not compile completely\n");
    return;
  }
  Executor pex(cm.program);
  pex.params_data()[0] = 0.1;
  double grad = 1.0;
  const double lp = pex.gradient(&grad);
  if (lp != 52.25 || grad != 0.0) {
    ++failures;
    std::printf("FAIL mean_grouping lp %.17g grad %.17g\n", lp, grad);
  }
  const std::vector<double> row = wa_row(cm, {0.1}, 1);
  const std::vector<double> want{0.5, 0.5, 0.5, 0.5, 0.5};
  if (row.size() != 18) {
    ++failures;
    std::printf("FAIL mean_grouping row: got %zu values\n", row.size());
    return;
  }
  for (size_t k = 0; k < want.size(); ++k)
    if (row[13 + k] != want[k]) {
      ++failures;
      std::printf("FAIL mean_grouping gq %zu: %.17g, want %.17g\n", k,
                  row[13 + k], want[k]);
    }
}

// A zero-size output before a folded one: its loop writes nothing, so
// naming the folded write "the variable after the last one written" calls
// it z. The writes' widths against output_vars name it w.
void test_constant_folded_gq_after_empty_output() {
  using namespace stanli;
  DataMap data;
  data.set_int("N", 0);
  const std::string text = slurp("tests/fixtures/gqconst_after_empty.mir");
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "gqconst_after_empty")) return;
  expect_eq("gqconst_after_empty compiled header",
            joined(cm.write_array->columns), "mu,w");
  expect_idx("gqconst_after_empty row width", wa_row(cm, {0.25}, 1).size(), 2);
}

struct RngException {
  int kind = 0;
  std::string message;
};

template <typename F>
RngException capture_rng_exception(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return {1, e.what()};
  } catch (const std::domain_error& e) {
    return {2, e.what()};
  } catch (const std::logic_error& e) {
    return {3, e.what()};
  } catch (const std::exception& e) {
    return {4, e.what()};
  }
  return {};
}

static Eigen::VectorXd categorical_theta(const std::vector<double>& p) {
  Eigen::VectorXd theta(static_cast<Eigen::Index>(p.size()));
  for (size_t i = 0; i < p.size(); ++i)
    theta[static_cast<Eigen::Index>(i)] = p[i];
  return theta;
}

static Eigen::VectorXd multi_normal_location(const std::vector<double>& x) {
  Eigen::VectorXd out(static_cast<Eigen::Index>(x.size()));
  for (size_t i = 0; i < x.size(); ++i)
    out[static_cast<Eigen::Index>(i)] = x[i];
  return out;
}

static Eigen::MatrixXd multi_normal_covariance(const std::vector<double>& x,
                                               size_t rows, size_t cols) {
  Eigen::MatrixXd out(static_cast<Eigen::Index>(rows),
                      static_cast<Eigen::Index>(cols));
  for (size_t j = 0; j < cols; ++j)
    for (size_t i = 0; i < rows; ++i)
      out(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
          x.at(j * rows + i);
  return out;
}

static std::vector<double> direct_multi_normal_rng(
    const std::vector<double>& mu, const std::vector<double>& covariance,
    size_t rows, size_t cols, stanli::WaRng& rng) {
  const Eigen::VectorXd draw = stan::math::multi_normal_rng(
      multi_normal_location(mu),
      multi_normal_covariance(covariance, rows, cols), rng.gen());
  return std::vector<double>(draw.data(), draw.data() + draw.size());
}

void test_categorical_rng_lowering_guards() {
  using namespace stanli;
  using portable_writer::calls;
  const mir::Program base =
      decode_program(slurp("tests/fixtures/gq_categorical_rng.mir"));
  // The fixture with its categorical_rng call changed by `change`.
  const auto mutated = [&](const std::function<void(mir::Expr&)>& change) {
    mir::Program program = base;
    mir::Expr* call = portable_writer::find_expr(
        program,
        [](const mir::Expr& e) { return calls(e, "categorical_rng"); });
    if (call == nullptr || call->args.size() != 1)
      throw std::logic_error("categorical lowering guard fixture has no call");
    change(*call);
    return portable_writer::write_portable(program);
  };

  DataMap guard_data;
  guard_data.set_int("K", 4);
  const std::pair<mir::UnsizedView, const char*> bad_arguments[] = {
      {{0, mir::UnsizedLeaf::Real}, "scalar"},
      {{0, mir::UnsizedLeaf::RowVector}, "row-vector"},
      {{1, mir::UnsizedLeaf::Real}, "array"},
      {{1, mir::UnsizedLeaf::Vector}, "array-vector"},
  };
  for (const auto& entry : bad_arguments) {
    const std::string label =
        std::string("categorical ") + entry.second + " input is rejected";
    expect_rejected(
        mutated([&](mir::Expr& call) { call.args[0].unsized = entry.first; }),
        guard_data, "variable type disagrees with its binding for p", label);
  }

  expect_rejected(mutated([](mir::Expr& call) { call.args.clear(); }),
                  guard_data, "expected 1 argument(s), got 0",
                  "zero-argument categorical is rejected");
  expect_rejected(
      mutated([](mir::Expr& call) { call.args.push_back(call.args[0]); }),
      guard_data, "expected 1 argument(s), got 2",
      "two-argument categorical is rejected");
  expect_rejected(mutated([](mir::Expr& call) {
                    call.unsized = {0, mir::UnsizedLeaf::Real};
                  }),
                  guard_data, "assignment type disagrees with its binding",
                  "categorical real result is rejected");
  expect_rejected(mutated([](mir::Expr& call) {
                    call.unsized = {1, mir::UnsizedLeaf::Int};
                  }),
                  guard_data, "assignment type disagrees with its binding",
                  "categorical container result is rejected");

  const std::string logit =
      mutated([](mir::Expr& call) { call.name = "categorical_logit_rng"; });
  DataMap logit_data;
  logit_data.set_int("K", 4);
  CompiledModel logit_cm = compile_model(logit, logit_data);
  if (!compiled_completely(logit_cm, "categorical_logit_rng")) return;

  Executor logit_wa(std::move(logit_cm.write_array->program));
  const std::vector<double> theta{-1.0, 0.5, 2.0, 0.0};
  for (size_t i = 0; i < theta.size(); ++i)
    logit_wa.params_data()[i] = theta[i];

  WaRng wa_rng(17), ref_rng(17);
  logit_wa.run_forward_only(EvalState{&wa_rng});
  const CompiledModel::ParamView* draw_column = nullptr;
  for (const auto& column : logit_cm.write_array->columns)
    if (column.name == "draw") draw_column = &column;
  const int want = stan::math::categorical_rng(
      stan::math::softmax(categorical_theta(theta)), ref_rng.gen());
  if (draw_column == nullptr ||
      logit_wa.value_ptr(draw_column->slot)[draw_column->storage_index(0)] !=
          want) {
    ++failures;
    std::printf("FAIL categorical_logit_rng draw mismatch vs softmax\n");
  }
}

static stanli::DataMap categorical_data(int k) {
  stanli::DataMap data;
  data.set_int("K", k);
  return data;
}

static std::vector<double> categorical_direct_row(
    const std::vector<double>& probabilities, stanli::WaRng& rng,
    bool with_tail) {
  std::vector<double> row = probabilities;
  row.push_back(static_cast<double>(stan::math::categorical_rng(
      categorical_theta(probabilities), rng.gen())));
  if (with_tail) row.push_back(stan::math::uniform_rng(0.0, 1.0, rng.gen()));
  return row;
}

void test_compiled_categorical_rng() {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/gq_categorical_rng.mir");
  const DataMap data = categorical_data(4);
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "categorical rng")) return;

  // The write_array program's RNG calls.
  int categorical_ops = 0, uniform_ops = 0, other_rng_ops = 0;
  for (const ir::KernelSite* site :
       testutil::direct_sites(cm.write_array->program)) {
    if (site->opcode != OP_RNG) continue;
    if (site->variant == kCategoricalRngVariant) {
      ++categorical_ops;
      if (site->n_in != 1 || site->in_len[0] != 4 || site->out_len != 1) {
        ++failures;
        std::printf("FAIL categorical rng: malformed kernel site\n");
      }
    } else if (site->variant == static_cast<uint8_t>(ScalarRng::Uniform)) {
      ++uniform_ops;
    } else {
      ++other_rng_ops;
    }
  }
  if (categorical_ops != 1 || uniform_ops != 1 || other_rng_ops != 0) {
    ++failures;
    std::printf(
        "FAIL categorical rng op census: categorical=%d uniform=%d "
        "other=%d\n",
        categorical_ops, uniform_ops, other_rng_ops);
  }
  expect_eq("categorical rng columns", joined(cm.write_array->columns),
            "p.1,p.2,p.3,p.4,draw,tail");

  Executor wa_ex(std::move(cm.write_array->program));
  const auto set_wa_probabilities = [&](const std::vector<double>& p) {
    for (size_t i = 0; i < p.size(); ++i) wa_ex.params_data()[i] = p[i];
  };
  const auto wa_row = [&](WaRng& rng) {
    wa_ex.run_forward_only(EvalState{&rng});
    return read_row(cm.write_array->columns, wa_ex);
  };

  const std::vector<double> valid{0.125, 0.25, 0.375, 0.25};
  set_wa_probabilities(valid);

  // Feed the program and Stan Math the same already-materialized probability
  // vector.
  WaRng wa_rng(42), direct_rng(42);
  const std::vector<double> wa_first = wa_row(wa_rng);
  const std::vector<double> direct_first =
      categorical_direct_row(valid, direct_rng, true);
  const std::vector<double> wa_second = wa_row(wa_rng);
  const std::vector<double> direct_second =
      categorical_direct_row(valid, direct_rng, true);
  const auto wa_next = wa_rng.gen()();
  const auto direct_next = direct_rng.gen()();
  if (wa_first != direct_first || wa_second != direct_second ||
      wa_next != direct_next) {
    ++failures;
    std::printf("FAIL categorical rng sequential row/stream parity\n");
  }
  wa_rng.seed(42);
  if (wa_row(wa_rng) != wa_first) {
    ++failures;
    std::printf("FAIL categorical rng reseed did not reproduce first row\n");
  }

  // The invalid call must throw before consuming a uniform. Reusing the same
  // executor and both streams must therefore recover at the exact draw
  // that direct Stan Math would have produced from the original seed.
  const std::vector<double> invalid{1.0, -0.25, 0.25, 0.0};
  set_wa_probabilities(invalid);
  WaRng wa_failing(211), direct_failing(211);
  const RngException wa_error =
      capture_rng_exception([&] { (void)wa_row(wa_failing); });
  const RngException direct_error = capture_rng_exception([&] {
    (void)stan::math::categorical_rng(categorical_theta(invalid),
                                      direct_failing.gen());
  });
  if (wa_error.kind == 0 || wa_error.kind != direct_error.kind ||
      wa_error.message != direct_error.message) {
    ++failures;
    std::printf("FAIL categorical rng invalid exception parity\n");
  }

  set_wa_probabilities(valid);
  const RngException missing_state =
      capture_rng_exception([&] { wa_ex.run_forward_only(); });
  const std::vector<double> wa_recovered = wa_row(wa_failing);
  const std::vector<double> direct_recovered =
      categorical_direct_row(valid, direct_failing, true);
  const auto wa_recovered_next = wa_failing.gen()();
  const auto direct_recovered_next = direct_failing.gen()();
  if (missing_state.kind != 3 ||
      missing_state.message.find("caller-owned") == std::string::npos ||
      wa_recovered != direct_recovered ||
      wa_recovered_next != direct_recovered_next) {
    ++failures;
    std::printf("FAIL categorical rng exception/reuse contract\n");
  }
}

void test_categorical_rng_empty_vector() {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/gq_categorical_rng.mir");
  const DataMap data = categorical_data(0);
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "empty categorical vector")) return;

  Executor wa_ex(std::move(cm.write_array->program));
  WaRng wa_rng(71), direct_rng(71);
  const RngException wa_error = capture_rng_exception(
      [&] { wa_ex.run_forward_only(EvalState{&wa_rng}); });
  const RngException direct_error = capture_rng_exception([&] {
    (void)stan::math::categorical_rng(categorical_theta({}), direct_rng.gen());
  });
  const auto wa_next = wa_rng.gen()();
  const auto direct_next = direct_rng.gen()();
  if (wa_error.kind != 1 || wa_error.kind != direct_error.kind ||
      wa_error.message != direct_error.message || wa_next != direct_next) {
    ++failures;
    std::printf("FAIL empty categorical validation/stream parity\n");
  }
}

void test_categorical_rng_dynamic_index() {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/gq_categorical_dynamic.mir");
  const DataMap data = categorical_data(3);
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "categorical dynamic index lowering")) return;

  int categorical_ops = 0;
  for (const ir::KernelSite* site :
       testutil::direct_sites(cm.write_array->program)) {
    if (site->opcode != OP_RNG || site->variant != kCategoricalRngVariant)
      continue;
    ++categorical_ops;
    if (site->n_in != 1 || site->in_len[0] != 3 || site->out_len != 1) {
      ++failures;
      std::printf("FAIL categorical dynamic kernel site\n");
    }
  }
  if (categorical_ops != 1) {
    ++failures;
    std::printf("FAIL categorical dynamic program has %d categorical calls\n",
                categorical_ops);
  }

  const std::vector<double> probabilities{0.25, 0.5, 0.25};
  Executor wa_ex(std::move(cm.write_array->program));
  std::copy(probabilities.begin(), probabilities.end(), wa_ex.params_data());
  WaRng wa_rng(303), direct_rng(303);
  wa_ex.run_forward_only(EvalState{&wa_rng});
  std::vector<double> got = read_row(cm.write_array->columns, wa_ex);
  std::vector<double> want = probabilities;
  const int draw = stan::math::categorical_rng(categorical_theta(probabilities),
                                               direct_rng.gen());
  want.push_back(static_cast<double>(draw));
  want.push_back(probabilities[static_cast<size_t>(draw - 1)]);
  const auto wa_next = wa_rng.gen()();
  const auto direct_next = direct_rng.gen()();
  expect_eq("categorical dynamic columns", joined(cm.write_array->columns),
            "p.1,p.2,p.3,draw,picked");
  if (got != want || wa_next != direct_next) {
    ++failures;
    std::printf("FAIL categorical dynamic compiled row/stream\n");
  }
}

static std::vector<double> multi_normal_direct_row(
    const std::vector<double>& mu, const std::vector<double>& sigma, double rho,
    stanli::WaRng& rng) {
  const double cross = sigma[0] * sigma[1] * rho;
  const std::vector<double> covariance = {sigma[0] * sigma[0], cross, cross,
                                          sigma[1] * sigma[1]};
  const std::vector<double> draw =
      direct_multi_normal_rng(mu, covariance, 2, 2, rng);
  return {mu[0],
          mu[1],
          sigma[0],
          sigma[1],
          rho,
          draw[0],
          draw[1],
          draw[0] - draw[1],
          stan::math::uniform_rng(0.0, 1.0, rng.gen())};
}

void test_multi_normal_rng_lowering_guards() {
  using namespace stanli;
  using portable_writer::calls;
  const mir::Program base =
      decode_program(slurp("tests/fixtures/gq_multi_normal_rng.mir"));
  // The fixture with its multi_normal_rng call, and the declarations of the
  // covariance and of the draw, changed by `change`.
  const auto mutated =
      [&](const std::function<void(mir::Program&, mir::Expr&)>& change) {
        mir::Program program = base;
        mir::Expr* call = portable_writer::find_expr(
            program,
            [](const mir::Expr& e) { return calls(e, "multi_normal_rng"); });
        if (call == nullptr || call->args.size() != 2)
          throw std::logic_error(
              "multi-normal lowering guard fixture has no call");
        change(program, *call);
        return portable_writer::write_portable(program);
      };
  const auto declaration = [](mir::Program& program, const std::string& name) {
    mir::Stmt* decl =
        portable_writer::find_stmt(program, [&](const mir::Stmt& s) {
          return s.kind == mir::Stmt::Decl && s.decl_id == name;
        });
    if (decl == nullptr) throw std::logic_error("no declaration of " + name);
    return decl;
  };
  const auto set_extents = [](mir::Stmt* decl, int64_t extent) {
    for (mir::Expr& dim : decl->decl_type.dims) dim.lit_i = extent;
  };

  const auto expect_refused = [](const std::string& mir,
                                 const std::string& reason, const char* label) {
    expect_wa_refused(mir, DataMap{}, reason, label);
  };
  const auto expect_reject = [](const std::string& mir,
                                const std::string& reason,
                                const std::string& label) {
    expect_rejected(mir, DataMap{}, reason, label);
  };

  for (const auto& entry :
       std::vector<std::pair<mir::UnsizedView, const char*>>{
           {{0, mir::UnsizedLeaf::Real}, "scalar"},
           {{0, mir::UnsizedLeaf::RowVector}, "row-vector"},
           {{1, mir::UnsizedLeaf::Vector}, "array-vector"}})
    expect_reject(
        mutated([&](mir::Program&, mir::Expr& call) {
          call.args[0].unsized = entry.first;
        }),
        "variable type disagrees with its binding for mu",
        std::string("multi-normal ") + entry.second + " mean is rejected");
  for (const auto& entry :
       std::vector<std::pair<mir::UnsizedView, const char*>>{
           {{0, mir::UnsizedLeaf::Vector}, "vector"},
           {{1, mir::UnsizedLeaf::Matrix}, "array-matrix"}})
    expect_reject(mutated([&](mir::Program&, mir::Expr& call) {
                    call.args[1].unsized = entry.first;
                  }),
                  "variable type disagrees with its binding",
                  std::string("multi-normal ") + entry.second +
                      " covariance is rejected");

  expect_reject(
      mutated([](mir::Program&, mir::Expr& call) { call.args.pop_back(); }),
      "expected 2 argument(s), got 1", "one-argument multi-normal is rejected");
  expect_reject(
      mutated([](mir::Program&, mir::Expr& call) { call.args.clear(); }),
      "expected 2 argument(s), got 0",
      "zero-argument multi-normal is rejected");
  expect_reject(mutated([](mir::Program&, mir::Expr& call) {
                  call.args.push_back(call.args[0]);
                }),
                "expected 2 argument(s), got 3",
                "three-argument multi-normal is rejected");
  for (const auto& entry :
       std::vector<std::pair<mir::UnsizedView, const char*>>{
           {{0, mir::UnsizedLeaf::RowVector}, "row-vector"},
           {{1, mir::UnsizedLeaf::Vector}, "array"}})
    expect_reject(
        mutated([&](mir::Program&, mir::Expr& call) {
          call.unsized = entry.first;
        }),
        "assignment type disagrees with its binding",
        std::string("multi-normal ") + entry.second + " result is rejected");

  expect_reject(
      mutated([](mir::Program&, mir::Expr& call) { call.args[1].name = "mu"; }),
      "variable type disagrees with its binding for mu",
      "multi-normal vector covariance variable is rejected");

  const auto mismatched_covariance = [&](mir::Program& program, mir::Expr&) {
    set_extents(declaration(program, "inline_cov_matrix_2d_covariance2__"), 3);
  };
  expect_refused(mutated(mismatched_covariance),
                 "covariance shape must match the location",
                 "multi-normal known dimension mismatch is refused");

  {
    CompiledModel cm =
        compile_model(mutated([&](mir::Program& program, mir::Expr&) {
                        set_extents(declaration(program, "draw"), 3);
                      }),
                      DataMap{});
    std::string thrown;
    if (cm.write_array) {
      Executor wex(std::move(cm.write_array->program));
      WaRng rng(1234);
      try {
        wex.run_forward_only(EvalState{&rng});
      } catch (const std::invalid_argument& e) {
        thrown = e.what();
      }
    }
    if (thrown !=
        "vector assign rows: assigning variable draw (3) and right hand side "
        "rows (2) must match in size") {
      ++failures;
      std::printf("FAIL multi-normal result dimension mismatch: got '%s'\n",
                  thrown.c_str());
    }
  }

  auto cholesky_cm = compile_model(mutated([](mir::Program&, mir::Expr& call) {
                                     call.name = "multi_normal_cholesky_rng";
                                   }),
                                   DataMap{});
  compiled_completely(cholesky_cm, "multi-normal Cholesky");
  // A new family must not weaken the shared geometry proof.
  expect_refused(mutated([&](mir::Program& program, mir::Expr& call) {
                   mismatched_covariance(program, call);
                   call.name = "multi_normal_cholesky_rng";
                 }),
                 "covariance shape must match the location",
                 "Cholesky mismatched geometry is refused");
}

void test_compiled_multi_normal_rng() {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/gq_multi_normal_rng.mir");
  CompiledModel cm = compile_model(text, DataMap{});
  if (!compiled_completely(cm, "multi-normal RNG")) return;
  int multi_ops = 0, uniform_ops = 0, other_rng_ops = 0;
  for (const ir::KernelSite* site :
       testutil::direct_sites(cm.write_array->program)) {
    if (site->opcode != OP_RNG) continue;
    if (site->variant == kMultiNormalRngVariant) {
      ++multi_ops;
      if (site->n_in != 2 || site->idata != std::vector<int32_t>{2} ||
          site->in_len[0] != 2 || site->in_len[1] != 4 || site->out_len != 2) {
        ++failures;
        std::printf("FAIL multi-normal RNG malformed kernel site\n");
      }
    } else if (site->variant == static_cast<uint8_t>(ScalarRng::Uniform)) {
      ++uniform_ops;
    } else {
      ++other_rng_ops;
    }
  }
  if (multi_ops != 1 || uniform_ops != 1 || other_rng_ops != 0) {
    ++failures;
    std::printf(
        "FAIL multi-normal RNG op census: multi=%d uniform=%d other=%d\n",
        multi_ops, uniform_ops, other_rng_ops);
  }
  expect_eq("multi-normal RNG columns", joined(cm.write_array->columns),
            "mu.1,mu.2,sigma.1,sigma.2,rho,draw.1,draw.2,shifted,tail");

  Executor wa_ex(std::move(cm.write_array->program));
  const std::vector<double> unconstrained = {0.5, -1.25, std::log(1.3),
                                             std::log(0.8), 0.73};
  std::copy(unconstrained.begin(), unconstrained.end(), wa_ex.params_data());
  const auto wa_row = [&](WaRng& rng) {
    wa_ex.run_forward_only(EvalState{&rng});
    return read_row(cm.write_array->columns, wa_ex);
  };

  // Obtain the exact constrained parameter bits produced by the program; those
  // are the input to direct Stan Math.
  WaRng probe_rng(999);
  const std::vector<double> probe = wa_row(probe_rng);
  const std::vector<double> mu{probe[0], probe[1]};
  const std::vector<double> sigma{probe[2], probe[3]};
  const double rho = probe[4];

  WaRng wa_rng(42), direct_rng(42);
  const std::vector<double> wa_first = wa_row(wa_rng);
  const std::vector<double> direct_first =
      multi_normal_direct_row(mu, sigma, rho, direct_rng);
  const std::vector<double> wa_second = wa_row(wa_rng);
  const std::vector<double> direct_second =
      multi_normal_direct_row(mu, sigma, rho, direct_rng);
  const auto wa_next = wa_rng.gen()();
  const auto direct_next = direct_rng.gen()();
  if (!same_double_bytes(wa_first, direct_first) ||
      !same_double_bytes(wa_second, direct_second) || wa_next != direct_next) {
    ++failures;
    std::printf("FAIL multi-normal sequential row/stream parity\n");
  }
  wa_rng.seed(42);
  if (wa_row(wa_rng) != wa_first) {
    ++failures;
    std::printf("FAIL multi-normal reseed did not reproduce first row\n");
  }

  std::vector<double> invalid_q = unconstrained;
  invalid_q[0] = std::numeric_limits<double>::infinity();
  std::copy(invalid_q.begin(), invalid_q.end(), wa_ex.params_data());
  WaRng wa_failing(211), direct_failing(211);
  const RngException wa_error =
      capture_rng_exception([&] { (void)wa_row(wa_failing); });
  const RngException direct_error = capture_rng_exception([&] {
    const std::vector<double> covariance = {
        sigma[0] * sigma[0], sigma[0] * sigma[1] * rho,
        sigma[0] * sigma[1] * rho, sigma[1] * sigma[1]};
    (void)direct_multi_normal_rng(
        {std::numeric_limits<double>::infinity(), mu[1]}, covariance, 2, 2,
        direct_failing);
  });
  if (wa_error.kind == 0 || wa_error.kind != direct_error.kind ||
      wa_error.message != direct_error.message) {
    ++failures;
    std::printf("FAIL multi-normal invalid exception parity\n");
  }

  std::copy(unconstrained.begin(), unconstrained.end(), wa_ex.params_data());
  const RngException missing_state =
      capture_rng_exception([&] { wa_ex.run_forward_only(); });
  const std::vector<double> wa_recovered = wa_row(wa_failing);
  const std::vector<double> direct_recovered =
      multi_normal_direct_row(mu, sigma, rho, direct_failing);
  const auto wa_recovered_next = wa_failing.gen()();
  const auto direct_recovered_next = direct_failing.gen()();
  if (missing_state.kind != 3 ||
      missing_state.message.find("caller-owned") == std::string::npos ||
      !same_double_bytes(wa_recovered, direct_recovered) ||
      wa_recovered_next != direct_recovered_next) {
    ++failures;
    std::printf("FAIL multi-normal exception/reuse contract\n");
  }
}

void test_binomial_rng_lowering_guards() {
  using namespace stanli;
  using portable_writer::calls;
  const mir::Program base =
      decode_program(slurp("tests/fixtures/gq_scalar_rng.mir"));
  // The fixture with its binomial_rng call changed by `change`.
  const auto mutated = [&](const std::function<void(mir::Expr&)>& change) {
    mir::Program program = base;
    mir::Expr* call = portable_writer::find_expr(
        program, [](const mir::Expr& e) { return calls(e, "binomial_rng"); });
    if (call == nullptr || call->args.empty() ||
        call->args[0].kind != mir::Expr::LitInt || call->args[0].lit_i != 5)
      throw std::logic_error("binomial lowering guard fixture has no call");
    change(*call);
    return portable_writer::write_portable(program);
  };
  const auto expect_refused = [](const std::string& mir,
                                 const std::string& reason, const char* what) {
    expect_wa_refused(mir, DataMap{}, reason, what);
  };

  expect_refused(mutated([](mir::Expr& call) {
                   mir::Expr& trials = call.args[0];
                   trials.kind = mir::Expr::LitReal;
                   trials.lit = 5.0;
                   trials.unsized = {0, mir::UnsizedLeaf::Real};
                 }),
                 "first argument must be int",
                 "binomial real trials are refused");
  expect_refused(mutated([](mir::Expr& call) {
                   mir::Expr array;
                   array.kind = mir::Expr::FunApp;
                   array.fn_lib = mir::Expr::Lib::Internal;
                   array.name = "FnMakeArray";
                   array.data_only = true;
                   array.unsized = {1, mir::UnsizedLeaf::Int};
                   array.args = {call.args[0]};
                   call.args[0] = array;
                 }),
                 "result shape does not match RNG arguments",
                 "binomial container argument with scalar result refuses");
  expect_refused(mutated([](mir::Expr& call) {
                   call.unsized = {1, mir::UnsizedLeaf::Int};
                 }),
                 "result shape does not match RNG arguments",
                 "binomial scalar arguments with container result refuses");
}

void test_compiled_scalar_rng() {
  using namespace stanli;
  const std::string path = "tests/fixtures/gq_scalar_rng.mir";
  const std::string text = slurp(path);
  DataMap data;
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "scalar rng")) return;
  const int rng_ops =
      testutil::count_direct_sites(cm.write_array->program, OP_RNG);
  if (rng_ops != 8) {
    ++failures;
    std::printf("FAIL scalar rng: got %d OP_RNG, want 8\n", rng_ops);
  }
  expect_eq("scalar rng columns", joined(cm.write_array->columns),
            "x,p,u,b,n,l,k,gm,ex");

  Executor wex(std::move(cm.write_array->program));
  const double x = 0.25;
  wex.params_data()[0] = x;
  const auto wa_row = [&](WaRng& rng) {
    wex.run_forward_only(EvalState{&rng});
    return read_row(cm.write_array->columns, wex);
  };

  // Stan Math's draws in the order of the source statements.
  const auto direct_row = [](double at, WaRng& rng) {
    auto& g = rng.gen();
    std::vector<double> row{at};
    row.push_back(stan::math::poisson_log_rng(0.3, g));
    row.push_back(stan::math::uniform_rng(-2, 3, g));
    row.push_back(stan::math::bernoulli_rng(0.4, g));
    row.push_back(stan::math::normal_rng(at, 1.2, g));
    row.push_back(stan::math::lognormal_rng(0.2, 0.7, g));
    row.push_back(2 +
                  stan::math::binomial_rng(5, stan::math::inv_logit(at), g));
    row.push_back(stan::math::gumbel_rng(0.5, 1.3, g));
    row.push_back(stan::math::exponential_rng(1.6, g));
    return row;
  };

  WaRng wa_rng(42), direct_rng(42);
  const std::vector<double> wa_first = wa_row(wa_rng);
  const std::vector<double> direct_first = direct_row(x, direct_rng);
  if (wa_first != direct_first) {
    ++failures;
    std::printf("FAIL scalar rng: compiled/Stan Math first rows differ\n");
  }
  const std::vector<double> wa_second = wa_row(wa_rng);
  const std::vector<double> direct_second = direct_row(x, direct_rng);
  if (wa_second != direct_second || wa_second == wa_first) {
    ++failures;
    std::printf("FAIL scalar rng: consecutive stream rows disagree\n");
  }
  wa_rng.seed(42);
  if (wa_row(wa_rng) != wa_first) {
    ++failures;
    std::printf("FAIL scalar rng: reseed did not reproduce first row\n");
  }

  // Two caller-owned streams stay independent even when interleaved through
  // the same mutable executor.
  WaRng a(91), b(91);
  const auto a1 = wa_row(a);
  const auto b1 = wa_row(b);
  const auto a2 = wa_row(a);
  const auto b2 = wa_row(b);
  if (a1 != b1 || a2 != b2 || a1 == a2) {
    ++failures;
    std::printf("FAIL scalar rng: independent streams diverged or stalled\n");
  }
  Executor clone(wex);
  clone.params_data()[0] = x;
  const auto clone_row = [&](WaRng& rng) {
    clone.run_forward_only(EvalState{&rng});
    return read_row(cm.write_array->columns, clone);
  };
  WaRng original_stream(123), clone_stream(123);
  if (wa_row(original_stream) != clone_row(clone_stream) ||
      wa_row(original_stream) != clone_row(clone_stream)) {
    ++failures;
    std::printf("FAIL scalar rng: executor copy did not rebind state\n");
  }

  // No implicit/default stream. A throwing evaluation must restore that
  // empty state too, so a pooled executor cannot retain the caller's pointer.
  bool missing = false;
  try {
    wex.run_forward_only();
  } catch (const std::logic_error& e) {
    missing = std::string(e.what()).find("caller-owned") != std::string::npos;
  }
  if (!missing) {
    ++failures;
    std::printf("FAIL scalar rng: missing evaluation state was accepted\n");
  }
  wex.params_data()[0] = std::numeric_limits<double>::infinity();
  WaRng failing(17), direct_failing(17);
  bool domain = false, direct_domain = false;
  try {
    (void)wa_row(failing);
  } catch (const std::domain_error&) {
    domain = true;
  }
  try {
    (void)direct_row(std::numeric_limits<double>::infinity(), direct_failing);
  } catch (const std::domain_error&) {
    direct_domain = true;
  }
  wex.params_data()[0] = x;
  bool restored = false;
  try {
    wex.run_forward_only();
  } catch (const std::logic_error& e) {
    restored = std::string(e.what()).find("caller-owned") != std::string::npos;
  }
  const std::vector<double> recovered = wa_row(failing);
  const std::vector<double> direct_recovered = direct_row(x, direct_failing);
  if (!domain || !direct_domain || !restored || recovered != direct_recovered) {
    ++failures;
    std::printf("FAIL scalar rng: exception/reuse contract\n");
  }
}

static uint64_t reduction_bits(double x) {
  uint64_t out = 0;
  std::memcpy(&out, &x, sizeof(out));
  return out;
}

static bool same_reduction_value(double got, double want) {
  // Eigen deliberately leaves the sign and payload of a propagated NaN
  // unspecified.  Sanitizer instrumentation can therefore change those bits
  // without changing the reduction's value contract.  Everything else --
  // including signed zero and infinity -- remains a bitwise comparison.
  if (std::isnan(got) || std::isnan(want))
    return std::isnan(got) && std::isnan(want);
  return reduction_bits(got) == reduction_bits(want);
}

// A product against Stan Math's: within the default 2 ULP when both are
// finite and nonzero, and otherwise the same value. Stan Math groups the
// factors in Eigen's packets and stanli multiplies them in order.
static bool same_product(double got, double want) {
  if (std::isfinite(got) && std::isfinite(want) && got != 0.0 && want != 0.0) {
    if (std::signbit(got) != std::signbit(want)) return false;
    const auto g = static_cast<int64_t>(reduction_bits(got));
    const auto w = static_cast<int64_t>(reduction_bits(want));
    return (g > w ? g - w : w - g) <= 2;
  }
  return same_reduction_value(got, want);
}

// stanli's prod multiplies in ascending order, which is its value wherever
// no partial product leaves the normal range (scaled_product).
static double prod_in_order(const double* x, size_t n) {
  double product = 1.0;
  for (size_t i = 0; i < n; ++i) product *= x[i];
  return product;
}
static double prod_in_order(const Eigen::VectorXd& x) {
  return prod_in_order(x.data(), static_cast<size_t>(x.size()));
}

// stanli's max and min of values without autodiff, which write_array's
// all are: any NaN gives NaN, as Stan Math's Eigen reduction propagates it,
// and otherwise the scan keeps the first extremum with strict comparisons.
static double fold_extremum(const double* x, size_t n, bool maximum) {
  double r =
      n == 0 ? (maximum ? -1.0 : 1.0) * std::numeric_limits<double>::infinity()
             : x[0];
  for (size_t i = 0; i < n; ++i) {
    if (std::isnan(x[i])) return x[i];
    if (maximum ? r < x[i] : x[i] < r) r = x[i];
  }
  return r;
}

static stanli::DataMap reduction_data() {
  stanli::DataMap data;
  data.set_real_array("d", {0.5, -2.0, 4.0});
  data.set_int_array("counts", {1, 2, 3});
  return data;
}

// The write_array row of gq_reductions from Stan Math at pad and x, with the
// draws taken from `rng` in source order. Default local ints hold INT_MIN.
// With `poisson`, z[2] is poisson_log_rng(pr) instead of bernoulli_rng(pr).
static std::vector<double> reduction_direct_row(double pad,
                                                const std::vector<double>& x,
                                                stanli::WaRng& rng,
                                                bool poisson = false) {
  Eigen::VectorXd xv(static_cast<Eigen::Index>(x.size()));
  std::copy(x.begin(), x.end(), xv.data());
  const double pr = prod_in_order(xv);
  auto& g = rng.gen();
  const int z2 = poisson ? stan::math::poisson_log_rng(pr, g)
                         : stan::math::bernoulli_rng(pr, g);
  const int t2 = stan::math::bernoulli_rng(0.7, g);
  const double lowest = static_cast<double>(std::numeric_limits<int>::min());
  std::vector<double> row{pad};
  row.insert(row.end(), x.begin(), x.end());
  row.push_back(pr);
  for (double v : {1.0, double(z2), 0.0, 0.0, double(t2)}) row.push_back(v);
  row.push_back(0.0);
  row.push_back(double(t2));
  for (double v : {7.0, lowest, lowest, lowest}) row.push_back(v);
  row.push_back(1.0 + z2 + t2);
  return row;
}

void test_layout_materialization_boundaries() {
  using namespace stanli;
  const std::string text =
      slurp("tests/fixtures/gq_layout_materialization.mir");
  DataMap data;
  data.set_int_array("idx", {1, 2, 3, 4, 5});
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "layout materialization fixture")) return;

  // Every product multiplies in ascending order (OP_PROD_VEC variant 0),
  // and the minimum, of doubles, is a Reduce that propagates NaN.
  int products = 0;
  for (const ir::KernelSite* site :
       testutil::direct_sites(cm.write_array->program))
    products += site->opcode == OP_PROD_VEC && site->variant == 0 &&
                site->idata.empty();
  const int scalar_extrema = testutil::count_direct_reductions(
      cm.write_array->program, ir::ReduceOp::Min,
      (int)ir::kExtremaPropagateNan);
  // CSE merges the three identical prod(x[idx]) calls (initialized, assigned,
  // returned) into one product, beside prod(av[2]) and prod(av[2, 2:5]).
  if (products != 3 || scalar_extrema != 1) {
    ++failures;
    std::printf("FAIL materialization variants: prod=%d scalar_min=%d\n",
                products, scalar_extrema);
  }

  const std::vector<double> x = {1e200, 1e200, 1e-200, 1e-200, 3.0};
  const std::vector<double> av0 = {0.5, -0.25, 2.0, -1.0, 4.0};
  const std::vector<double> av1 = x;
  Executor wa_ex(std::move(cm.write_array->program));
  if (wa_ex.n_params() != 15) {
    ++failures;
    std::printf("FAIL materialization parameter width: got %lld want 15\n",
                static_cast<long long>(wa_ex.n_params()));
    return;
  }
  std::copy(x.begin(), x.end(), wa_ex.params_data());
  std::copy(av0.begin(), av0.end(), wa_ex.params_data() + x.size());
  std::copy(av1.begin(), av1.end(),
            wa_ex.params_data() + x.size() + av0.size());
  wa_ex.run_forward_only();
  std::map<std::string, double> got;
  const std::vector<std::string> names =
      CompiledModel::csv_names(cm.write_array->columns);
  size_t position = 0;
  for (const auto& column : cm.write_array->columns) {
    const double* values = wa_ex.value_ptr(column.slot);
    for (int64_t i = 0; i < column.len; ++i)
      got[names[position++]] = values[column.storage_index(i)];
  }

  // A plain in-order product of x overflows to +inf on the way to a finite
  // value; stanli's, like Stan Math's, does not.
  Eigen::VectorXd owned(5);
  std::copy(x.begin(), x.end(), owned.data());
  const double owned_product = stan::math::prod(owned);
  const double tail_product = stan::math::prod(Eigen::VectorXd(owned.tail(4)));
  const std::map<std::string, double> want = {
      {"initialized_prod", owned_product},
      {"assigned_prod", owned_product},
      {"returned_prod", owned_product},
      {"inner_prod", owned_product},
      {"inner_tail_prod", tail_product},
      {"exp_gather_min",
       fold_extremum(Eigen::VectorXd(stan::math::exp(owned)).data(), 5, false)},
  };
  for (const auto& expected : want) {
    const auto actual = got.find(expected.first);
    const bool product = expected.first.find("_prod") != std::string::npos;
    if (actual != got.end() &&
        (product ? same_product(actual->second, expected.second)
                 : same_reduction_value(actual->second, expected.second)))
      continue;
    ++failures;
    std::printf("FAIL materialization value %s\n", expected.first.c_str());
  }

  const std::string udf_text = slurp("tests/fixtures/gq_udf_return_layout.mir");
  CompiledModel udf = compile_model(udf_text, data);
  int udf_packet_products = 0;
  if (udf.write_array)
    udf_packet_products =
        testutil::count_direct_sites(udf.write_array->program, OP_PROD_VEC, 0);
  if (!udf.write_array || udf.write_array->truncated.has_value() ||
      udf_packet_products != 1) {
    ++failures;
    std::printf("FAIL container UDF return did not compile as owning: %s\n",
                udf.write_array
                    ? udf.write_array->truncated.value_or("").c_str()
                    : "no write_array");
  } else {
    Executor udf_wa(std::move(udf.write_array->program));
    std::copy(x.begin(), x.end(), udf_wa.params_data());
    udf_wa.run_forward_only();
    const std::vector<std::string> udf_names =
        CompiledModel::csv_names(udf.write_array->columns);
    const auto returned =
        std::find(udf_names.begin(), udf_names.end(), "returned_prod");
    bool matched = false;
    if (returned != udf_names.end()) {
      const size_t target = static_cast<size_t>(returned - udf_names.begin());
      size_t cursor = 0;
      for (const auto& column : udf.write_array->columns) {
        for (int64_t i = 0; i < column.len; ++i, ++cursor) {
          if (cursor != target) continue;
          matched = same_product(
              udf_wa.value_ptr(column.slot)[column.storage_index(i)],
              owned_product);
        }
      }
    }
    if (!matched) {
      ++failures;
      std::printf("FAIL container UDF return product value\n");
    }
  }
}

void test_main_index_layout_metadata() {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/gq_main_index_layout.mir");
  DataMap data;
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "main index layout fixture")) return;

  int products = 0;
  for (const ir::KernelSite* site :
       testutil::direct_sites(cm.write_array->program))
    products += site->opcode == OP_PROD_VEC && site->variant == 0 &&
                site->idata.empty();
  const int extrema = testutil::count_direct_reductions(
      cm.write_array->program, ir::ReduceOp::Min,
      (int)ir::kExtremaPropagateNan);
  if (products != 1 || extrema != 1) {
    ++failures;
    std::printf("FAIL main index layout variants: prod=%d min=%d\n", products,
                extrema);
  }

  Executor wa_ex(std::move(cm.write_array->program));
  if (wa_ex.n_params() != 32) {
    ++failures;
    std::printf("FAIL main index layout parameter width: got %lld want 32\n",
                static_cast<long long>(wa_ex.n_params()));
    return;
  }
  std::vector<double> params(32);
  for (size_t i = 0; i < params.size(); ++i)
    params[i] = static_cast<double>(i + 1);
  std::copy(params.begin(), params.end(), wa_ex.params_data());
  wa_ex.run_forward_only();

  std::map<std::string, double> got;
  const std::vector<std::string> names =
      CompiledModel::csv_names(cm.write_array->columns);
  size_t position = 0;
  for (const auto& column : cm.write_array->columns) {
    const double* values = wa_ex.value_ptr(column.slot);
    for (int64_t i = 0; i < column.len; ++i)
      got[names[position++]] = values[column.storage_index(i)];
  }

  Eigen::VectorXd nested_range(4);
  std::copy(params.begin() + 11, params.begin() + 15, nested_range.data());
  const std::map<std::string, double> want = {
      {"nested_range_prod", prod_in_order(nested_range)},
      {"matrix_cell_min", std::min({params[20], params[24], params[28]})},
  };
  for (const auto& expected : want) {
    const auto actual = got.find(expected.first);
    if (actual != got.end() &&
        same_reduction_value(actual->second, expected.second))
      continue;
    ++failures;
    std::printf("FAIL main index layout value %s\n", expected.first.c_str());
  }
}

// min over a matrix transpose scans the transpose's elements in column-major
// order, as min over any other matrix does; its NaN gives NaN.
void test_matrix_transpose_extrema() {
  using namespace stanli;
  const std::string text =
      slurp("tests/fixtures/gq_matrix_transpose_extrema.mir");
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> values = {0.0, -0.0, 2.0, -3.0, 2.0,
                                      nan, -0.0, 0.0, -4.0, 9.0};
  Eigen::Matrix<double, 5, 2> matrix;
  std::copy(values.begin(), values.end(), matrix.data());
  const Eigen::Matrix<double, 2, 5> transposed = matrix.transpose();
  const double want = fold_extremum(transposed.data(), 10, false);

  CompiledModel cm = compile_model(text, DataMap());
  if (!compiled_completely(cm, "matrix transpose extrema")) return;
  const std::vector<double> row = wa_row(cm, values, 1234);
  const std::vector<std::string> names =
      CompiledModel::csv_names(cm.write_array->columns);
  const auto found = std::find(names.begin(), names.end(), "transpose_min");
  const double got = found == names.end() || row.size() != names.size()
                         ? std::numeric_limits<double>::quiet_NaN()
                         : row[static_cast<size_t>(found - names.begin())];
  if (found == names.end() || !same_reduction_value(got, want)) {
    ++failures;
    std::printf("FAIL matrix transpose extrema value: got=%llx want=%llx\n",
                static_cast<unsigned long long>(reduction_bits(got)),
                static_cast<unsigned long long>(reduction_bits(want)));
  }
}

void test_compiled_gq_extrema() {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/gq_extrema.mir");
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::vector<double>> cases = {
      {},
      {0.0},
      {0.0, -0.0, 2.0, -3.0, 2.0},
      {-0.0, 0.0, -4.0, 9.0, -4.0},
      {nan, 1.0, -2.0, 8.0, -2.0},
      {1.0, nan, -2.0, 8.0, -2.0},
  };

  for (size_t c = 0; c < cases.size(); ++c) {
    const std::vector<double>& x = cases[c];
    std::vector<double> xr(x.rbegin(), x.rend());
    DataMap data;
    data.set_int("N", static_cast<long>(x.size()));
    data.set_real_array("d", x, {static_cast<int64_t>(x.size())});
    CompiledModel cm = compile_model(text, data);
    if (!cm.write_array || cm.write_array->truncated.has_value()) {
      ++failures;
      std::printf("FAIL extrema fixture case %zu did not compile: %s\n", c,
                  cm.write_array
                      ? cm.write_array->truncated.value_or("").c_str()
                      : "no write_array");
      continue;
    }
    const int minima = testutil::count_direct_reductions(
        cm.write_array->program, ir::ReduceOp::Min);
    const int maxima = testutil::count_direct_reductions(
        cm.write_array->program, ir::ReduceOp::Max);
    // The extrema of an empty vector are the constants +-infinity.
    const int want_each = x.empty() ? 0 : 2;
    if (minima != want_each || maxima != want_each) {
      ++failures;
      std::printf("FAIL extrema fixture census case %zu: min=%d max=%d\n", c,
                  minima, maxima);
      continue;
    }

    Executor wa_ex(std::move(cm.write_array->program));
    std::copy(x.begin(), x.end(), wa_ex.params_data());
    std::copy(xr.begin(), xr.end(), wa_ex.params_data() + x.size());
    wa_ex.run_forward_only();
    std::vector<double> wa_row = read_row(cm.write_array->columns, wa_ex);

    std::vector<double> want_row = x;
    want_row.insert(want_row.end(), xr.begin(), xr.end());
    for (const std::vector<double>* v :
         std::initializer_list<const std::vector<double>*>{&x, &xr, &x})
      for (const bool maximum : {false, true})
        want_row.push_back(fold_extremum(v->data(), v->size(), maximum));
    if (wa_row.size() != want_row.size()) {
      ++failures;
      std::printf("FAIL extrema fixture row width case %zu\n", c);
      continue;
    }
    for (size_t i = 0; i < wa_row.size(); ++i) {
      if (same_reduction_value(wa_row[i], want_row[i])) continue;
      ++failures;
      std::printf("FAIL extrema compiled/Stan Math case %zu column %zu\n", c,
                  i);
      break;
    }

    if (x.empty()) {
      const std::vector<std::string> names =
          CompiledModel::csv_names(cm.write_array->columns);
      for (size_t i = 0; i < names.size(); ++i) {
        if ((names[i] == "x_min" || names[i] == "xr_min" ||
             names[i] == "d_min") &&
            reduction_bits(wa_row[i]) !=
                reduction_bits(std::numeric_limits<double>::infinity())) {
          ++failures;
          std::printf("FAIL empty %s is not +infinity\n", names[i].c_str());
        }
        if ((names[i] == "x_max" || names[i] == "xr_max" ||
             names[i] == "d_max") &&
            reduction_bits(wa_row[i]) !=
                reduction_bits(-std::numeric_limits<double>::infinity())) {
          ++failures;
          std::printf("FAIL empty %s is not -infinity\n", names[i].c_str());
        }
      }
    }
  }
}

static stanli::DataMap extrema_guard_data() {
  stanli::DataMap data;
  data.set_int("N", 5);
  data.set_real_array("d", {1.0, -2.0, 3.0, -4.0, 5.0}, {5});
  return data;
}

static void expect_extrema_refused(const std::string& text, const char* what) {
  expect_wa_refused(text, extrema_guard_data(), "", what);
}

void test_gq_extrema_lowering_guards() {
  using namespace stanli;
  using portable_writer::calls;
  const auto min_call = [](const mir::Expr& e) { return calls(e, "min"); };
  const mir::Program base =
      decode_program(slurp("tests/fixtures/gq_extrema.mir"));
  // The fixture with the first min call of generated quantities changed by
  // `change`.
  const auto mutated = [&](const std::function<void(mir::Expr&)>& change) {
    mir::Program program = base;
    mir::Expr* call =
        portable_writer::find_expr(program.generate_quantities, min_call);
    if (call == nullptr || call->args.size() != 1 ||
        call->args[0].kind != mir::Expr::Var || call->args[0].name != "x")
      throw std::logic_error("extrema guard fixture has no direct min call");
    change(*call);
    return portable_writer::write_portable(program);
  };
  const auto literal = [](long value) {
    mir::Expr e;
    e.kind = mir::Expr::LitInt;
    e.lit_i = value;
    e.data_only = true;
    e.unsized = {0, mir::UnsizedLeaf::Int};
    return e;
  };

  for (const auto& entry :
       std::vector<std::pair<mir::UnsizedView, const char*>>{
           {{0, mir::UnsizedLeaf::Real}, "scalar"},
           {{0, mir::UnsizedLeaf::Matrix}, "matrix"},
           {{1, mir::UnsizedLeaf::Real}, "array"}})
    expect_rejected(
        mutated([&](mir::Expr& call) { call.args[0].unsized = entry.first; }),
        extrema_guard_data(), "variable type disagrees with its binding for x",
        std::string("extrema ") + entry.second + " argument is rejected");

  expect_compiled(mutated([](mir::Expr& call) {
                    mir::Expr exp;
                    exp.kind = mir::Expr::FunApp;
                    exp.name = "exp";
                    exp.data_only = true;
                    exp.unsized = call.args[0].unsized;
                    exp.args = {call.args[0]};
                    call.args[0] = exp;
                  }),
                  extrema_guard_data(), "min(exp(x))");
  expect_compiled(mutated([&](mir::Expr& call) {
                    mir::Expr between;
                    between.kind = mir::Expr::IndexBetween;
                    between.args = {literal(2), literal(5)};
                    mir::Expr indexed;
                    indexed.kind = mir::Expr::Indexed;
                    indexed.data_only = true;
                    indexed.unsized = call.args[0].unsized;
                    indexed.args = {call.args[0], between};
                    call.args[0] = indexed;
                  }),
                  extrema_guard_data(), "min(x[2:5])");

  expect_rejected(mutated([](mir::Expr& call) { call.args.clear(); }),
                  extrema_guard_data(), "expected 1 or 2 argument(s), got 0",
                  "zero-argument min is rejected");
  expect_extrema_refused(
      mutated([](mir::Expr& call) { call.args.push_back(call.args[0]); }),
      "two-argument dynamic min is refused");
  expect_rejected(mutated([](mir::Expr& call) {
                    call.unsized = {0, mir::UnsizedLeaf::Vector};
                  }),
                  extrema_guard_data(),
                  "assignment type disagrees with its binding for x_min",
                  "container-result min is rejected");

  // The fixture's compile inlines this UDF call. Restore the retained call
  // so the direct formal reaches lowering at udf_depth > 0 and cannot acquire
  // an owning-vector provenance merely from its Var syntax.
  mir::Program udf = decode_program(slurp("tests/fixtures/gq_extrema_udf.mir"));
  mir::Expr* inlined =
      portable_writer::find_expr(udf.generate_quantities, min_call);
  if (inlined == nullptr) {
    ++failures;
    std::printf("FAIL extrema UDF fixture has no inlined call\n");
  } else {
    inlined->fn_lib = mir::Expr::Lib::UserDefined;
    inlined->name = "vector_min";
    expect_compiled(portable_writer::write_portable(udf), extrema_guard_data(),
                    "dynamic UDF extrema");
  }

  // Active log_prob extrema compiles directly: either via ReduceOp::Min/Max
  // or, for 2-element real vectors, via ordered Cmp + Select.
  bool reverse_compiled = false;
  try {
    DataMap no_data;
    CompiledModel reverse =
        compile_model(slurp("tests/fixtures/gq_extrema_reverse.mir"), no_data);
    bool has_select = false;
    for (const ir::Op& op : testutil::direct_ops(reverse.program)) {
      if (op.kind == ir::OpKind::Select) {
        has_select = true;
        break;
      }
    }
    reverse_compiled =
        testutil::count_direct_reductions(reverse.program, ir::ReduceOp::Min) +
                testutil::count_direct_reductions(reverse.program,
                                                  ir::ReduceOp::Max) >
            0 ||
        has_select;
  } catch (const CompileError&) {
  }
  if (!reverse_compiled) {
    ++failures;
    std::printf("FAIL dynamic log_prob extrema was not compiled\n");
  }
}

void test_gq_extrema_view_lowering_guards() {
  using namespace stanli;
  DataMap row_data;
  row_data.set_int("N", 5);
  expect_compiled(slurp("tests/fixtures/gq_extrema_row.mir"), row_data,
                  "strided matrix-row extrema");

  DataMap gather_data;
  gather_data.set_int("N", 5);
  gather_data.set_int_array("idx", {5, 2, 2, 1, 4});
  expect_compiled(slurp("tests/fixtures/gq_extrema_gather.mir"), gather_data,
                  "gathered extrema");
}

void test_compiled_gq_reductions() {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/gq_reductions.mir");
  const DataMap data = reduction_data();
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "reductions fixture")) return;

  // The same fixture pins both legacy seams in log_prob: data-only prod is
  // folded rather than becoming a runtime opcode, and pure-data int
  // sum still compiles/evaluates outside the runtime GQ specialization.
  const int log_products =
      testutil::count_direct_sites(cm.program, OP_PROD_VEC);
  if (log_products != 0) {
    ++failures;
    std::printf("FAIL data-only log_prob prod used OP_PROD_VEC\n");
  }
  Executor log_ex(std::move(cm.program));
  log_ex.params_data()[0] = 0.25;
  for (int i = 0; i < 5; ++i) log_ex.params_data()[1 + i] = 0.5;
  if (!std::isfinite(log_ex.forward())) {
    ++failures;
    std::printf("FAIL legacy data prod/int sum log_prob evaluation\n");
  }

  const ModelProgram& wa = cm.write_array->program;
  const int product_ops = testutil::count_direct_sites(wa, OP_PROD_VEC);
  const int rng_ops = testutil::count_direct_sites(wa, OP_RNG);
  // The int sum of z is a runtime reduction, a kernel above a size.
  const int sum_ops = testutil::count_direct_sites(wa, OP_SUM_VEC) +
                      testutil::count_direct_reductions(wa, ir::ReduceOp::Sum);
  if (product_ops != 1 || rng_ops != 2 || sum_ops != 1) {
    ++failures;
    std::printf("FAIL reductions op census: prod=%d rng=%d sum=%d\n",
                product_ops, rng_ops, sum_ops);
  }

  Executor wa_ex(std::move(cm.write_array->program));
  wa_ex.params_data()[0] = 0.25;
  for (int i = 0; i < 5; ++i) wa_ex.params_data()[1 + i] = 0.5;
  const auto wa_row = [&](WaRng& rng) {
    wa_ex.run_forward_only(EvalState{&rng});
    return read_row(cm.write_array->columns, wa_ex);
  };

  const std::vector<double> x(5, 0.5);
  WaRng wa_rng(2026), direct_rng(2026);
  const std::vector<double> got = wa_row(wa_rng);
  const std::vector<double> want = reduction_direct_row(0.25, x, direct_rng);
  const auto wa_next = wa_rng.gen()();
  const auto direct_next = direct_rng.gen()();
  if (!same_double_bytes(got, want) || wa_next != direct_next) {
    ++failures;
    std::printf("FAIL reductions compiled/Stan Math row or next RNG state\n");
  }
  const std::vector<std::string> names =
      CompiledModel::csv_names(cm.write_array->columns);
  for (size_t i = 0; i < names.size(); ++i) {
    if (names[i] == "pr" && reduction_bits(got[i]) != reduction_bits(0.03125)) {
      ++failures;
      std::printf("FAIL reductions product output\n");
    }
    if (names[i] == "total" && (got[i] < 1.0 || got[i] > 3.0)) {
      ++failures;
      std::printf("FAIL reductions integer sum output %.17g\n", got[i]);
    }
    if (names[i].rfind("partial_matrix.", 0) == 0) {
      const double want =
          names[i] == "partial_matrix.1.1"
              ? 7.0
              : static_cast<double>(std::numeric_limits<int>::min());
      if (got[i] != want) {
        ++failures;
        std::printf("FAIL nested int-array sentinel for %s\n",
                    names[i].c_str());
      }
    }
  }

  // Consecutive rows consume exactly the same stream on both paths too.
  WaRng wa_stream(91), direct_stream(91);
  const std::vector<double> g1 = wa_row(wa_stream);
  const std::vector<double> i1 = reduction_direct_row(0.25, x, direct_stream);
  const std::vector<double> g2 = wa_row(wa_stream);
  const std::vector<double> i2 = reduction_direct_row(0.25, x, direct_stream);
  if (!same_double_bytes(g1, i1) || !same_double_bytes(g2, i2)) {
    ++failures;
    std::printf("FAIL reductions consecutive RNG stream rows\n");
  }
}

static bool replace_reduction_after(std::string& text, size_t after,
                                    const std::string& from,
                                    const std::string& to, const char* what) {
  const size_t at = text.find(from, after);
  if (at == std::string::npos) {
    ++failures;
    std::printf("FAIL reduction mutation cannot find %s\n", what);
    return false;
  }
  text.replace(at, from.size(), to);
  return true;
}

// write_array has no fallback for a shape that only a runtime int sum
// could give, so compile_model refuses the model and names `reason`.
static void expect_reduction_refused(const std::string& text,
                                     const std::string& reason,
                                     const char* what) {
  expect_wa_refused(text, reduction_data(), reason, what);
}

// The rows of a gq_reductions variant at pad = 0.25 and x = 0.5 for seeds
// 1 to 4. A row is empty and `errors` holds the message when the draw
// throws.
static std::vector<std::vector<double>> reduction_rows(
    const std::string& text, const char* what,
    std::vector<std::string>* errors) {
  using namespace stanli;
  std::vector<std::vector<double>> rows;
  CompiledModel cm;
  try {
    cm = compile_model(text, reduction_data());
  } catch (const std::exception& e) {
    ++failures;
    std::printf("FAIL %s did not compile: %s\n", what, e.what());
    return rows;
  }
  if (!compiled_completely(cm, what)) return rows;
  std::vector<double> q(6, 0.5);
  q[0] = 0.25;
  for (unsigned seed = 1; seed <= 4; ++seed) {
    try {
      rows.push_back(wa_row(cm, q, seed));
      errors->emplace_back();
    } catch (const std::exception& e) {
      rows.emplace_back();
      errors->push_back(e.what());
    }
  }
  return rows;
}

// A write that is out of range compiles, and every draw throws Stan's
// message, as CmdStan's write_array does.
static void expect_reduction_throws(const std::string& text,
                                    const std::string& reason,
                                    const char* what) {
  std::vector<std::string> errors;
  reduction_rows(text, what, &errors);
  for (const std::string& error : errors)
    if (error.find(reason) == std::string::npos) {
      ++failures;
      std::printf("FAIL %s: got '%s'\n", what, error.c_str());
      return;
    }
}

// A runtime statement that writes nothing outside itself compiles to
// runtime control (a For, While or If) after the program's runtime sum,
// rather than folding the sum. `may_vanish`: the statement has no effect and
// no live-out, so lowering may drop it.
static void expect_reduction_control(const std::string& text, const char* what,
                                     bool may_vanish = false) {
  using namespace stanli;
  const CompiledModel cm = compile_model(text, reduction_data());
  int sums = 0, controls = 0;
  if (cm.write_array) {
    const ModelProgram& g = cm.write_array->program;
    sums = testutil::count_direct_sites(g, OP_SUM_VEC) +
           testutil::count_direct_reductions(g, ir::ReduceOp::Sum);
    controls = testutil::count_direct_ops(g, ir::OpKind::For) +
               testutil::count_direct_ops(g, ir::OpKind::While) +
               testutil::count_direct_ops(g, ir::OpKind::If);
  }
  if (!cm.write_array || sums != 1 ||
      !(controls == 1 || (may_vanish && controls == 0))) {
    ++failures;
    std::printf("FAIL %s: sums %d, control ops %d, fallback [%s]\n", what, sums,
                controls,
                cm.write_array ? cm.write_array->truncated.value_or("").c_str()
                               : "no write_array");
  }
}

// The compiled write_array row of a gq_reductions variant at pad = 0.25 and
// x = 0.5, with the generator seeded by 44.
static std::vector<double> eval_reduction_row(const std::string& text,
                                              std::vector<std::string>* names) {
  using namespace stanli;
  const CompiledModel cm = compile_model(text, reduction_data());
  *names = CompiledModel::csv_names(cm.write_array->columns);
  std::vector<double> q(6, 0.5);
  q[0] = 0.25;
  return wa_row(cm, q, 44);
}

void test_gq_reduction_lowering_guards() {
  using namespace stanli;
  const std::string base = slurp("tests/fixtures/gq_reductions.mir");

  // Generated optimized MIR for the exact corpus surface:
  // prod(rep_vector(1,T) - Transpose__(Indexed(Var p,i))). Every product
  // multiplies in ascending order.
  const std::string udf_fixture = slurp("tests/fixtures/gq_prod_udf.mir");
  {
    DataMap no_data;
    CompiledModel surface = compile_model(udf_fixture, no_data);
    int products = 0, in_order = 0;
    if (surface.write_array)
      for (const ir::KernelSite* site :
           testutil::direct_sites(surface.write_array->program)) {
        if (site->opcode != OP_PROD_VEC) continue;
        ++products;
        in_order += site->variant == 0;
      }
    if (!surface.write_array || products != 3 || in_order != 3) {
      ++failures;
      std::printf("FAIL exact product surfaces: %d products, %d in order\n",
                  products, in_order);
    } else {
      // Execute all three admitted syntactic surfaces.
      const std::vector<double> x = {0.5, -0.25, 2.0, -1.0,
                                     std::nextafter(1.0, 0.0)};
      const std::vector<double> p = {0.25, 0.11, 0.25, 0.37, 0.25,
                                     0.43, 0.25, 0.59, 0.25, 0.73};
      std::vector<double> q = x;
      q.insert(q.end(), p.begin(), p.end());
      const std::vector<double> wa_row_values = wa_row(surface, q, 1234);
      Eigen::VectorXd xv(5);
      std::copy(x.begin(), x.end(), xv.data());
      Eigen::MatrixXd pm(2, 5);
      std::copy(p.begin(), p.end(), pm.data());
      std::vector<double> want = q;
      want.push_back(prod_in_order(xv));
      want.push_back(prod_in_order(Eigen::VectorXd(
          stan::math::subtract(1.0, stan::math::transpose(xv)).transpose())));
      want.push_back(prod_in_order(Eigen::VectorXd(stan::math::subtract(
          stan::math::rep_vector(1.0, 5), stan::math::transpose(pm.row(1))))));
      if (wa_row_values.size() != want.size()) {
        ++failures;
        std::printf("FAIL exact product surface row widths differ\n");
      } else {
        for (size_t i = 0; i < want.size(); ++i)
          if (reduction_bits(wa_row_values[i]) != reduction_bits(want[i])) {
            ++failures;
            std::printf(
                "FAIL exact product surface compiled/in-order bits at %zu\n",
                i);
            break;
          }
      }
    }
  }

  // A row of a matrix-valued expression need not have the matrix variable's
  // col-major stride (transpose(M) is the simplest counterexample).  Only an
  // Indexed bare matrix variable belongs to the audited scalar surface.
  // Here the transposed row has 2 elements against rep_vector(1.0, 5), so
  // the program throws Stan's subtract size error instead of computing.
  namespace pw = portable_writer;
  using pw::calls;
  const auto vector = pw::view(mir::UnsizedLeaf::Vector);
  const auto row_vector = pw::view(mir::UnsizedLeaf::RowVector);
  const auto is_var = [](const std::string& name) {
    return [name](const mir::Expr& e) {
      return e.kind == mir::Expr::Var && e.name == name;
    };
  };
  const auto assignment_to = [](const std::string& lhs) {
    return [lhs](const mir::Stmt& s) {
      return s.kind == mir::Stmt::Assignment && s.lhs == lhs;
    };
  };
  {
    mir::Program program = decode_program(udf_fixture);
    mir::Stmt* target = pw::find_stmt(program, assignment_to("target_surface"));
    mir::Expr* p = target ? pw::find_expr(*target, is_var("p")) : nullptr;
    if (p == nullptr) {
      ++failures;
      std::printf("FAIL product fixture has no indexed matrix variable\n");
    } else {
      *p = pw::call("Transpose__", p->unsized, {*p});
      DataMap no_data;
      std::string thrown;
      try {
        CompiledModel cm = compile_model(pw::write_portable(program), no_data);
        if (cm.write_array) {
          Executor wex(std::move(cm.write_array->program));
          WaRng rng(1234);
          try {
            wex.run_forward_only(EvalState{&rng});
          } catch (const std::invalid_argument& e) {
            thrown = e.what();
          }
        }
      } catch (const CompileError& e) {
        thrown = std::string("compile error: ") + e.what();
      }
      if (thrown != "subtract: m1 (5, 1) and m2 (2, 1) must match in size") {
        ++failures;
        std::printf("FAIL matrix-expression product base: got '%s'\n",
                    thrown.c_str());
      }
    }
  }

  // The fixture's compile inlines generated-quantities UDF calls.  Restore
  // the call at its retained function definition to pin the lower_call_udf
  // guard: a formal vector may be bound to a shifted Eigen Block, so the
  // dynamic prod in a UDF must not take a grouping from the caller's Var
  // syntax.
  {
    mir::Program program = decode_program(udf_fixture);
    mir::Expr* inlined =
        pw::find_expr(program.generate_quantities,
                      [](const mir::Expr& e) { return calls(e, "prod"); });
    if (inlined == nullptr) {
      ++failures;
      std::printf("FAIL generated UDF product fixture has no inlined call\n");
    } else {
      inlined->fn_lib = mir::Expr::Lib::UserDefined;
      inlined->name = "vector_product";
      expect_compiled(pw::write_portable(program), reduction_data(),
                      "dynamic UDF product");
    }
  }

  const mir::Program base_program = decode_program(base);
  {
    mir::Program program = base_program;
    mir::Stmt* pr = pw::find_stmt(program, assignment_to("pr"));
    mir::Expr* prod =
        pr ? pw::find_expr(*pr,
                           [](const mir::Expr& e) { return calls(e, "prod"); })
           : nullptr;
    if (prod == nullptr || prod->args.size() != 1 ||
        prod->args[0].kind != mir::Expr::Var || prod->args[0].name != "x") {
      ++failures;
      std::printf("FAIL reductions guard fixture has no dynamic product\n");
      return;
    }
  }
  // The fixture with the product of pr = prod(x) changed by `change`.
  const auto with_product = [&](const std::function<void(mir::Expr&)>& change) {
    mir::Program program = base_program;
    mir::Expr* prod =
        pw::find_expr(*pw::find_stmt(program, assignment_to("pr")),
                      [](const mir::Expr& e) { return calls(e, "prod"); });
    change(*prod);
    return pw::write_portable(program);
  };
  // The same with its argument x replaced by `make(x)`.
  const auto product_of =
      [&](const std::function<mir::Expr(const mir::Expr&)>& make) {
        return with_product(
            [&](mir::Expr& prod) { prod.args[0] = make(prod.args[0]); });
      };
  const auto count_products = [](const CompiledModel& cm, int* packets) {
    int products = 0;
    if (cm.write_array)
      for (const ir::KernelSite* site :
           testutil::direct_sites(cm.write_array->program)) {
        if (site->opcode != OP_PROD_VEC) continue;
        ++products;
        if (packets) *packets += site->variant == 0;
      }
    return products;
  };

  const std::pair<mir::UnsizedView, const char*> bad_inputs[] = {
      {pw::view(mir::UnsizedLeaf::Real), "scalar"},
      {pw::view(mir::UnsizedLeaf::Matrix), "matrix"},
      {pw::view(mir::UnsizedLeaf::Real, 1), "array"},
      {pw::view(mir::UnsizedLeaf::Real, 2), "nested array"},
  };
  for (const auto& entry : bad_inputs)
    expect_rejected(
        with_product(
            [&](mir::Expr& prod) { prod.args[0].unsized = entry.first; }),
        reduction_data(), "variable type disagrees with its binding for x",
        std::string("product ") + entry.second + " input is rejected");

  expect_rejected(with_product([&](mir::Expr& prod) { prod.unsized = vector; }),
                  reduction_data(),
                  "assignment type disagrees with its binding",
                  "product container result is rejected");
  expect_rejected(
      with_product([](mir::Expr& prod) { prod.args.push_back(prod.args[0]); }),
      reduction_data(), "expected 1 argument(s), got 2",
      "two-argument product is rejected");

  expect_compiled(
      product_of([&](const mir::Expr&) {
        return pw::call(
            "rep_vector", vector,
            {pw::var("pad", pw::view(mir::UnsizedLeaf::Real)), pw::lit_int(0)});
      }),
      reduction_data(), "empty dynamic product lowers to Stan's 1");

  const auto segment = [&](const mir::Expr& x) {
    return pw::call("segment", vector, {x, pw::lit_int(2), pw::lit_int(3)});
  };
  expect_compiled(product_of(segment), reduction_data(), "segment product");
  expect_compiled(product_of([&](const mir::Expr& x) {
                    return pw::call("Transpose__", row_vector, {segment(x)});
                  }),
                  reduction_data(), "transposed segment product");

  // A transpose of a bare vector is an address-zero row-vector view in
  // CmdStan and remains in scope for the native path.
  const auto transposed = [&](const mir::Expr& x) {
    return pw::call("Transpose__", row_vector, {x});
  };
  {
    CompiledModel cm = compile_model(product_of(transposed), reduction_data());
    if (!cm.write_array || count_products(cm, nullptr) != 1) {
      ++failures;
      std::printf("FAIL bare row-vector product did not compile\n");
    }
  }

  const auto exp_of = [&](const mir::Expr& x) {
    return pw::call("exp", vector, {x});
  };
  expect_compiled(product_of(exp_of), reduction_data(), "prod(exp(x))");

  const auto one_minus = [&](const mir::Expr& e) {
    return pw::call("Minus__", e.unsized, {pw::lit_real(1.0), e});
  };
  {
    CompiledModel cm = compile_model(product_of(one_minus), reduction_data());
    if (!cm.write_array || count_products(cm, nullptr) != 1) {
      ++failures;
      std::printf("FAIL audited outer-subtraction product did not compile\n");
    }
  }

  // The same outer subtraction with a transpose-of-bare-vector operand is
  // also packet-grouped.  This exact form previously passed the lowering
  // whitelist while the shared classifier returned Legacy.
  {
    CompiledModel cm = compile_model(product_of([&](const mir::Expr& x) {
                                       return one_minus(transposed(x));
                                     }),
                                     reduction_data());
    int packets = 0;
    if (!cm.write_array || count_products(cm, &packets) != 1 || packets != 1) {
      ++failures;
      std::printf(
          "FAIL transposed outer-subtraction product did not compile as "
          "packet\n");
    }
  }

  // Eigen's IndexedView for a gather clears PacketAccess. The layout carried
  // by the materialized program value therefore selects scalar grouping.
  const auto gathered = [&](const mir::Expr& x) {
    return pw::indexed(
        x,
        {pw::index(mir::Expr::IndexMulti,
                   {pw::var("counts", pw::view(mir::UnsizedLeaf::Int, 1))})},
        vector);
  };
  expect_compiled(
      product_of([&](const mir::Expr& x) { return one_minus(gathered(x)); }),
      reduction_data(), "prod(1-x[idx])");
  // The bare gathered vector uses the same scalar grouping.
  expect_compiled(product_of(gathered), reduction_data(), "prod(x[idx])");
  expect_compiled(
      product_of([&](const mir::Expr& x) { return one_minus(exp_of(x)); }),
      reduction_data(), "prod(1-exp(x))");

  // A dynamic product in log_prob uses the same opcode with stored partials.
  {
    mir::Program program = base_program;
    mir::Expr* log_prod = pw::find_expr(
        program.log_prob, [](const mir::Expr& e) { return calls(e, "prod"); });
    bool compiled = false;
    if (log_prod == nullptr || log_prod->args.size() != 1 ||
        log_prod->args[0].name != "d") {
      ++failures;
      std::printf("FAIL reduction mutation cannot find reverse-mode product\n");
    } else {
      log_prod->args[0].name = "x";
      log_prod->args[0].data_only = false;
      try {
        CompiledModel model =
            compile_model(pw::write_portable(program), reduction_data());
        compiled = testutil::count_direct_sites(model.program, OP_PROD_VEC) > 0;
      } catch (const CompileError&) {
      }
      if (!compiled) {
        ++failures;
        std::printf("FAIL dynamic log_prob product was not compiled\n");
      }
    }
  }

  // The generated quantities after pr = prod(x), changed by `change`.
  const auto after_product =
      [&](const std::function<void(std::vector<mir::Stmt>&, size_t)>& change) {
        mir::Program program = base_program;
        const auto [body, at] =
            pw::find_position(program.generate_quantities, assignment_to("pr"));
        change(*body, at);
        return pw::write_portable(program);
      };
  // The assignments to z after the product, in order.
  const auto z_writes = [&](std::vector<mir::Stmt>& body, size_t from) {
    std::vector<mir::Stmt*> writes;
    for (size_t i = from; i < body.size(); ++i)
      pw::for_each_stmt(body[i], [&](mir::Stmt& s) {
        if (s.kind == mir::Stmt::Assignment && s.lhs == "z")
          writes.push_back(&s);
      });
    return writes;
  };
  const auto with_sum = [&](const std::function<void(mir::Expr&)>& change) {
    return after_product([&](std::vector<mir::Stmt>& body, size_t at) {
      mir::Stmt* total = nullptr;
      for (size_t i = at; i < body.size() && total == nullptr; ++i)
        total = pw::find_stmt(body[i], assignment_to("total"));
      change(*pw::find_expr(
          *total, [](const mir::Expr& e) { return calls(e, "sum"); }));
    });
  };
  {
    mir::Program program = base_program;
    mir::Stmt* total = pw::find_stmt(program, assignment_to("total"));
    mir::Expr* sum =
        total ? pw::find_expr(
                    *total, [](const mir::Expr& e) { return calls(e, "sum"); })
              : nullptr;
    if (sum == nullptr || sum->args.size() != 1 || sum->args[0].name != "z") {
      ++failures;
      std::printf("FAIL reductions guard fixture has no runtime int sum\n");
      return;
    }
  }

  expect_rejected(with_sum([](mir::Expr& sum) {
                    sum.args[0].unsized = pw::view(mir::UnsizedLeaf::Int, 2);
                  }),
                  reduction_data(),
                  "variable type disagrees with its binding for z",
                  "nested int sum is rejected");

  // A draw that the program cannot prove integral, a sum that may overflow and
  // a sum over a sentinel all lower as a StanLIR region. Stan Math is the
  // oracle for each row.
  const std::vector<double> half(5, 0.5);
  {
    std::vector<std::string> errors;
    const auto rows = reduction_rows(
        after_product([&](std::vector<mir::Stmt>& body, size_t at) {
          mir::Expr* rng = nullptr;
          for (size_t i = at; i < body.size() && rng == nullptr; ++i)
            rng = pw::find_expr(body[i], [](const mir::Expr& e) {
              return calls(e, "bernoulli_rng");
            });
          rng->name = "poisson_log_rng";
        }),
        "unproved runtime int sum", &errors);
    for (size_t k = 0; k < rows.size(); ++k) {
      WaRng direct(static_cast<unsigned>(k + 1));
      if (!same_double_bytes(rows[k],
                             reduction_direct_row(0.25, half, direct, true))) {
        ++failures;
        std::printf("FAIL unproved runtime int sum seed %zu: %s\n", k + 1,
                    errors[k].c_str());
      }
    }
  }
  {
    // z[1] = 2147483647, so the sum overflows int whenever a draw is 1.
    // CmdStan's int sum overflows silently; the region throws instead.
    std::vector<std::string> errors;
    const auto rows = reduction_rows(
        after_product([&](std::vector<mir::Stmt>& body, size_t at) {
          z_writes(body, at).at(0)->rhs.lit_i = 2147483647;
        }),
        "overflowing runtime int sum", &errors);
    for (size_t k = 0; k < rows.size(); ++k) {
      WaRng direct(static_cast<unsigned>(k + 1));
      std::vector<double> want = reduction_direct_row(0.25, half, direct);
      const double draws = want.back() - 1.0;
      want[7] = 2147483647.0;
      want.back() = 2147483647.0 + draws;
      const bool overflow = draws > 0;
      if (overflow
              ? errors[k].find("out of the range of int") == std::string::npos
              : !same_double_bytes(rows[k], want)) {
        ++failures;
        std::printf("FAIL overflowing runtime int sum seed %zu: '%s'\n", k + 1,
                    errors[k].c_str());
      }
    }
  }

  // Default local ints are INT_MIN sentinels, not zero.  Re-target the z[3]
  // write to z[2], leaving one element definitely uninitialized: the sum
  // must include the sentinel.
  {
    const std::string partial =
        after_product([&](std::vector<mir::Stmt>& body, size_t at) {
          z_writes(body, at).at(2)->lhs_idx.at(0).args.at(0).lit_i = 2;
        });
    std::vector<std::string> names;
    const std::vector<double> row = eval_reduction_row(partial, &names);
    double z_sum = 0.0, total = 0.0;
    bool found_uninitialized = false, found_total = false;
    for (size_t i = 0; i < row.size() && i < names.size(); ++i) {
      if (names[i].rfind("z.", 0) == 0) z_sum += row[i];
      if (names[i] == "z.3")
        found_uninitialized =
            row[i] == static_cast<double>(std::numeric_limits<int>::min());
      if (names[i] == "total") {
        found_total = true;
        total = row[i];
      }
    }
    if (!found_uninitialized || !found_total || total != z_sum) {
      ++failures;
      std::printf(
          "FAIL partially initialized write_array did not preserve the "
          "INT_MIN sentinel\n");
    }
  }

  {
    const std::string empty_sum = with_sum([&](mir::Expr& sum) {
      sum.args[0] = pw::indexed(sum.args[0],
                                {pw::index(mir::Expr::IndexBetween,
                                           {pw::lit_int(1), pw::lit_int(0)})},
                                sum.args[0].unsized);
    });
    // The empty slice folds to a compile-time zero and the model stays on
    // the program path; row parity with Stan Math is the guard.
    CompiledModel em;
    bool compiled = true;
    try {
      em = compile_model(empty_sum, reduction_data());
    } catch (const std::exception& e) {
      ++failures;
      compiled = false;
      std::printf("FAIL empty direct int sum: %s\n", e.what());
    }
    if (compiled && compiled_completely(em, "empty direct int sum")) {
      const std::vector<double> x(5, 0.5);
      std::vector<double> q = x;
      q.insert(q.begin(), 0.25);
      WaRng direct(2026);
      std::vector<double> want = reduction_direct_row(0.25, x, direct);
      want.back() = 0.0;
      if (!same_double_bytes(wa_row(em, q, 2026), want)) {
        ++failures;
        std::printf("FAIL empty direct int sum compiled/Stan Math row\n");
      }
    }
  }

  // The generated fixture's reversed 10:0 write proves that arbitrary
  // reversed ranges are harmless empty updates.  Mutate its later 4:5 write
  // to pin both sides of the bounds check and a width mismatch; every draw
  // must throw Stan's message for the invalid write.
  // z[4:5] is spelled Upfrom(4); write it as Between(lo, hi).
  const auto tail_write = [&](long lo, long hi, const std::string& lhs) {
    return after_product([&](std::vector<mir::Stmt>& body, size_t at) {
      mir::Stmt* write = nullptr;
      for (mir::Stmt* s : z_writes(body, at))
        if (!s->lhs_idx.empty() && s->lhs_idx[0].kind == mir::Expr::IndexUpfrom)
          write = s;
      write->lhs_idx[0] = pw::index(mir::Expr::IndexBetween,
                                    {pw::lit_int(lo), pw::lit_int(hi)});
      write->lhs = lhs;
    });
  };
  {
    mir::Program program = base_program;
    const bool found = pw::find_stmt(program, [](const mir::Stmt& s) {
      return s.kind == mir::Stmt::Assignment && s.lhs == "z" &&
             !s.lhs_idx.empty() &&
             s.lhs_idx[0].kind == mir::Expr::IndexUpfrom &&
             s.lhs_idx[0].args.size() == 1 && s.lhs_idx[0].args[0].lit_i == 4;
    });
    if (!found) {
      ++failures;
      std::printf("FAIL reductions guard cannot find the z Upfrom write\n");
      return;
    }
  }
  const auto expect_invalid_range = [&](long lo, long hi, const char* reason,
                                        const char* what) {
    const std::string mutated = tail_write(lo, hi, "z");
    expect_reduction_throws(mutated, reason, what);
  };
  expect_invalid_range(0, 1,
                       "array[multi, ...] assign: accessing element out of "
                       "range. index 0 out of range",
                       "low OOB range assignment");
  expect_invalid_range(5, 6,
                       "array[multi, ...] assign: accessing element out of "
                       "range. index 6 out of range",
                       "high OOB range assignment");
  expect_invalid_range(4, 4,
                       "array[multi, ...] assign: assigning variable z (1) "
                       "and right hand side size (2) must match in size",
                       "range assignment RHS width mismatch");

  // A single range index on a 2-D value selects rows; 4:5 is outside the
  // base's two rows, so every draw throws.
  expect_reduction_throws(
      tail_write(4, 5, "partial_matrix"),
      "array[multi, ...] assign: accessing element out of range. index 4 "
      "out of range",
      "out-of-bounds row-range assignment throws");
}

// gq_reductions with `statement` inserted after int total = sum(z).
static std::string after_total(const stanli::mir::Stmt& statement) {
  using namespace stanli;
  mir::Program program =
      decode_program(slurp("tests/fixtures/gq_reductions.mir"));
  const auto [body, at] = portable_writer::find_position(
      program.generate_quantities, [](const mir::Stmt& s) {
        return s.kind == mir::Stmt::Assignment && s.lhs == "total";
      });
  if (body == nullptr)
    throw std::logic_error("reductions fixture has no total assignment");
  body->insert(body->begin() + static_cast<std::ptrdiff_t>(at) + 1, statement);
  return portable_writer::write_portable(program);
}

void test_runtime_int_sum_is_not_compile_time() {
  using namespace stanli;
  namespace pw = portable_writer;
  const mir::Expr total = pw::var("total", pw::view(mir::UnsizedLeaf::Int));
  {
    const CompiledModel cm = compile_model(
        after_total(pw::assign(
            "pr", {},
            pw::indexed(pw::var("x", pw::view(mir::UnsizedLeaf::Vector)),
                        {pw::index(mir::Expr::IndexSingle, {total})},
                        pw::view(mir::UnsizedLeaf::Real)))),
        reduction_data());
    const int dynamic_slices =
        cm.write_array
            ? testutil::count_dynamic_indexing(cm.write_array->program)
            : 0;
    if (!cm.write_array || dynamic_slices != 1) {
      ++failures;
      std::printf("FAIL runtime sum did not provide a dynamic index\n");
    }
  }

  expect_reduction_refused(
      after_total(pw::declare("shaped", "SVector", {total})),
      "an extent or index is not an integer known at compile time: total",
      "runtime sum cannot provide a shape");

  mir::Stmt loop;
  loop.kind = mir::Stmt::For;
  loop.loopvar = "i";
  loop.lower = pw::lit_int(1);
  loop.upper = total;
  loop.body = {pw::block({pw::skip()})};
  expect_reduction_control(
      after_total(loop), "unused runtime loop stays a loop or vanishes", true);

  mir::Stmt condition;
  condition.kind = mir::Stmt::IfElse;
  condition.cond = total;
  condition.body = {pw::block({pw::skip()})};
  // The branch's body is empty, so like the loop it may vanish.
  expect_reduction_control(after_total(condition),
                           "runtime sum decides a runtime branch", true);
}

void test_runtime_int_sum_redeclaration_shadowing() {
  using namespace stanli;
  namespace pw = portable_writer;
  mir::Stmt literal_decl = pw::declare("total", "SInt");
  literal_decl.has_init = true;
  literal_decl.init = pw::lit_int(2);
  const std::string literal = after_total(literal_decl);
  CompiledModel cm = compile_model(literal, reduction_data());
  if (!cm.write_array) {
    ++failures;
    std::printf("FAIL same-id literal int redeclaration did not compile: %s\n",
                cm.write_array ? cm.write_array->truncated.value_or("").c_str()
                               : "no write_array");
  } else {
    Executor wa_ex(std::move(cm.write_array->program));
    wa_ex.params_data()[0] = 0.25;
    for (int i = 0; i < 5; ++i) wa_ex.params_data()[1 + i] = 0.5;
    WaRng rng(44);
    wa_ex.run_forward_only(EvalState{&rng});
    const std::vector<std::string> names =
        CompiledModel::csv_names(cm.write_array->columns);
    bool found = false;
    size_t at = 0;
    for (const auto& column : cm.write_array->columns) {
      const double* values = wa_ex.value_ptr(column.slot);
      for (int64_t i = 0; i < column.len; ++i, ++at) {
        if (names[at] != "total") continue;
        found = true;
        if (reduction_bits(values[column.storage_index(i)]) !=
            reduction_bits(2.0)) {
          ++failures;
          std::printf("FAIL stale runtime sum shadowed later literal int\n");
        }
      }
    }
    if (!found) {
      ++failures;
      std::printf("FAIL same-id literal test has no total column\n");
    }
  }

  const std::string uninitialized = after_total(pw::declare("total", "SInt"));
  expect_compiled(uninitialized, reduction_data(),
                  "same-id uninitialized int sentinel");
  std::vector<std::string> names;
  const std::vector<double> row = eval_reduction_row(uninitialized, &names);
  bool found_sentinel = false;
  for (size_t i = 0; i < row.size() && i < names.size(); ++i)
    if (names[i] == "total" &&
        row[i] == static_cast<double>(std::numeric_limits<int>::min()))
      found_sentinel = true;
  if (!found_sentinel) {
    ++failures;
    std::printf(
        "FAIL uninitialized scalar redeclaration did not preserve the "
        "INT_MIN sentinel\n");
  }
}

// choose() as a generated quantities extent and inside an index whose
// argument is the enclosing loop variable, which is how brms lays out the
// upper triangle of a group-level correlation matrix.
void test_choose_index_gq() {
  using namespace stanli;
  DataMap data;
  data.set_int("M", 4);
  const std::string text = slurp("tests/fixtures/choosesize.mir");
  CompiledModel cm = compile_model(text, data);
  if (!cm.write_array || cm.write_array->truncated.has_value()) {
    ++failures;
    std::printf("FAIL choosesize did not compile completely: %s\n",
                cm.write_array ? cm.write_array->truncated.value_or("").c_str()
                               : "no write_array");
    return;
  }
  std::vector<double> q(22);
  for (size_t i = 0; i < q.size(); ++i) q[i] = 0.25 * (double)i - 1.0;

  const std::vector<double> row = wa_row(cm, q, 5);
  expect_eq("choosesize header", joined(cm.write_array->columns),
            "z.1,z.2,z.3,z.4,z.5,z.6,A.1.1,A.2.1,A.3.1,A.4.1,A.1.2,A.2.2,"
            "A.3.2,A.4.2,A.1.3,A.2.3,A.3.3,A.4.3,A.1.4,A.2.4,A.3.4,A.4.4,"
            "cor.1,cor.2,cor.3,cor.4,cor.5,cor.6");
  // cor holds A's strict upper triangle, column by column.
  const double want[6] = {q[10], q[14], q[15], q[18], q[19], q[20]};
  for (int i = 0; i < 6; ++i)
    if (row.at((size_t)(22 + i)) != want[i]) {
      ++failures;
      std::printf("FAIL choosesize cor.%d: got %.17g want %.17g\n", i + 1,
                  row.at((size_t)(22 + i)), want[i]);
    }
}

// The LKJ densities in generated quantities. lkj_corr_cholesky is what brms
// puts on every correlated group-level effect.
void test_compiled_lkj() {
  using namespace stanli;
  DataMap data = DataMap::from_json_file("tests/fixtures/gqlkj.json");
  const std::string text = slurp("tests/fixtures/gqlkj.mir");
  CompiledModel cm = compile_model(text, data);
  if (!compiled_completely(cm, "gqlkj")) return;
  const std::vector<double> row =
      wa_row(cm, {0.3, -0.6, 0.45, std::log(1.4)}, 19);
  const std::vector<std::string> names =
      CompiledModel::csv_names(cm.write_array->columns);
  const auto column = [&](const std::string& name) {
    for (size_t i = 0; i < names.size(); ++i)
      if (names[i] == name) return row.at(i);
    ++failures;
    std::printf("FAIL gqlkj: no column %s\n", name.c_str());
    return 0.0;
  };
  Eigen::MatrixXd L(3, 3);
  for (int c = 0; c < 3; ++c)
    for (int r = 0; r < 3; ++r)
      L(r, c) =
          column("L." + std::to_string(r + 1) + "." + std::to_string(c + 1));
  Eigen::MatrixXd R(3, 3);
  for (int c = 0; c < 3; ++c)
    for (int r = 0; r < 3; ++r)
      R(r, c) =
          column("R." + std::to_string(r + 1) + "." + std::to_string(c + 1));
  const double eta = column("eta");
  const double want_chol = stan::math::lkj_corr_cholesky_lpdf<false>(L, eta);
  const double want_corr = stan::math::lkj_corr_lpdf<false>(R, eta);
  const auto expect_close = [&](const char* what, double got, double want) {
    if (std::abs(got - want) > 1e-13 * std::max(1.0, std::abs(want))) {
      ++failures;
      std::printf("FAIL gqlkj %s: got %.17g want %.17g\n", what, got, want);
    }
  };
  expect_close("lkj_corr_cholesky_lpdf", column("lchol"), want_chol);
  expect_close("lkj_corr_lpdf", column("lcorr"), want_corr);
}

void test_runtime_control_write_array() {
  using namespace stanli;

  const std::string text = slurp("tests/fixtures/gq_runtime_control.mir");
  CompiledModel cm = compile_model(text, DataMap{});
  if (!compiled_completely(cm, "runtime-control write_array")) return;
  Executor wa_ex(cm.write_array->program);
  const std::vector<double> q = {
      0.2,           -0.3,          0.1,  -0.2, 1.0,  2.0,  3.0,  4.0,
      std::log(1.1), std::log(1.7), 0.25, -0.5, 0.75, -1.0, 1.25, -1.5};
  if (wa_ex.n_params() != (int64_t)q.size()) {
    ++failures;
    std::printf("FAIL runtime-control unconstrained width\n");
    return;
  }
  std::copy(q.begin(), q.end(), wa_ex.params_data());
  const std::vector<std::string> names =
      CompiledModel::csv_names(cm.write_array->columns);
  const auto wa_row = [&](WaRng& rng) {
    wa_ex.run_forward_only(EvalState{&rng});
    return read_row(cm.write_array->columns, wa_ex);
  };

  // Stan Math on the constrained parameters that the row reports. Arrays of
  // vectors are named with the array index varying fastest.
  const auto direct_row = [&](const std::vector<double>& got, WaRng& rng) {
    std::map<std::string, double> value;
    for (size_t i = 0; i < names.size() && i < got.size(); ++i)
      value[names[i]] = got[i];
    const auto at = [&](const std::string& name) { return value.at(name); };
    const auto nested = [&](const std::string& name, int a, int b) {
      return at(name + "." + std::to_string(a) + "." + std::to_string(b));
    };
    auto& g = rng.gen();
    Eigen::VectorXd initial(2);
    initial << at("initial.1"), at("initial.2");
    const int state =
        stan::math::categorical_rng(stan::math::softmax(initial), g);
    std::map<std::string, double> want = value;
    want["state"] = state;
    want["chosen.1"] = nested("choice", state, 1);
    want["chosen.2"] = nested("choice", state, 2);
    want["chosen_scale"] = at("scale." + std::to_string(state));
    want["static_branch_draw.1"] = stan::math::normal_rng(0, 1, g);
    want["static_branch_draw.2"] = stan::math::normal_rng(1, 1, g);
    double best[4][2];
    int back[4][2] = {};
    for (int k = 0; k < 2; ++k) best[0][k] = initial[k];
    for (int t = 1; t < 4; ++t)
      for (int k = 0; k < 2; ++k) {
        best[t][k] = stan::math::negative_infinity();
        for (int j = 0; j < 2; ++j) {
          const double candidate =
              best[t - 1][j] + std::log(nested("transition", j + 1, k + 1));
          if (candidate > best[t][k]) {
            back[t][k] = j + 1;
            best[t][k] = candidate;
          }
        }
      }
    double score = std::max(best[3][0], best[3][1]);
    int path[4] = {};
    for (int k = 0; k < 2; ++k)
      if (best[3][k] == score) path[3] = k + 1;
    for (int t = 1; t <= 3; ++t) path[3 - t] = back[4 - t][path[4 - t] - 1];
    score += at("aux1") + at("aux2") + at("aux3") + at("aux4") + at("aux5") +
             at("aux6");
    for (int t = 0; t < 4; ++t) want["path." + std::to_string(t + 1)] = path[t];
    want["score"] = score;
    std::vector<double> row;
    for (const auto& name : names)
      row.push_back(want.count(name) ? want[name] : NAN);
    return row;
  };

  WaRng wa_rng(81), direct_rng(81);
  const std::vector<double> wa_first = wa_row(wa_rng);
  const std::vector<double> direct_first = direct_row(wa_first, direct_rng);
  const std::vector<double> wa_second = wa_row(wa_rng);
  const std::vector<double> direct_second = direct_row(wa_second, direct_rng);
  const auto wa_next = wa_rng.gen()();
  const auto direct_next = direct_rng.gen()();
  if (!same_double_bytes(wa_first, direct_first) ||
      !same_double_bytes(wa_second, direct_second) || wa_next != direct_next) {
    ++failures;
    std::printf("FAIL runtime-control row/stream parity\n");
  }
}

void test_integer_rng_control() {
  using namespace stanli;
  const double lookup[3] = {1.25, 2.5, 4.0};
  for (int n : {0, 1, 9}) {
    DataMap data;
    data.set_int("N", n);
    auto cm =
        compile_model(slurp("tests/fixtures/gq_rng_integer_control.mir"), data);
    if (!cm.write_array || cm.write_array->truncated.has_value()) {
      ++failures;
      std::printf("FAIL integer RNG control did not compile: %s\n",
                  cm.write_array
                      ? cm.write_array->truncated.value_or("").c_str()
                      : "no write_array");
      continue;
    }
    Executor ex(cm.write_array->program);
    Executor copy(ex);
    WaRng wa_rng(91), direct_rng(91), copy_rng(91);
    // Stan Math in source order: x, draws, predictive, score, lookup.
    const auto direct = [&](double x) {
      auto& g = direct_rng.gen();
      std::vector<double> draws, predictive;
      double score = 0;
      for (int i = 0; i < n; ++i) {
        int w = stan::math::poisson_rng(std::exp(x), g);
        int attempts = 0;
        while (w == 0 && attempts < 20) {
          w = stan::math::poisson_rng(std::exp(x), g);
          attempts += 1;
        }
        draws.push_back(w);
        if (stan::math::bernoulli_rng(stan::math::inv_logit(x), g)) {
          const int k = 1 + stan::math::binomial_rng(2, 0.5, g);
          score += lookup[k - 1];
        }
        predictive.push_back(stan::math::student_t_rng(5, x, 1.25, g));
      }
      std::vector<double> row{x};
      row.insert(row.end(), draws.begin(), draws.end());
      row.insert(row.end(), predictive.begin(), predictive.end());
      row.push_back(score);
      row.insert(row.end(), lookup, lookup + 3);
      return row;
    };
    for (int draw = 0; draw < 30; ++draw) {
      const double x = 0.5 * ((draw % 5) - 2);
      ex.params_data()[0] = copy.params_data()[0] = x;
      const auto expected = direct(x);
      const auto evaluate = [&](Executor& engine, WaRng& rng) {
        engine.run_forward_only(EvalState{&rng});
        return read_row(cm.write_array->columns, engine);
      };
      if (!same_double_bytes(evaluate(ex, wa_rng), expected) ||
          !same_double_bytes(evaluate(copy, copy_rng), expected)) {
        ++failures;
        std::printf("FAIL integer RNG control row/copy parity N=%d draw=%d\n",
                    n, draw);
      }
    }
    const auto next = direct_rng.gen()();
    if (wa_rng.gen()() != next || copy_rng.gen()() != next) {
      ++failures;
      std::printf("FAIL integer RNG control consumed the wrong stream\n");
    }
  }

  // A local whose extent comes from a draw has no bound that lowering can
  // prove, so compile_model refuses the model.
  DataMap data;
  expect_wa_refused(slurp("tests/fixtures/gq_rng_dynamic_shape.mir"), data, "",
                    "RNG-dependent local extent");

  auto bad =
      compile_model(slurp("tests/fixtures/gq_rng_invalid_index.mir"), data);
  if (!bad.write_array || bad.write_array->truncated.has_value()) {
    ++failures;
    std::printf("FAIL RNG checked-index fixture did not compile\n");
  } else {
    Executor ex(bad.write_array->program);
    ex.params_data()[0] = 0;
    WaRng wa_rng(9), direct_rng(9);
    bool wa_threw = false;
    try {
      ex.run_forward_only(EvalState{&wa_rng});
    } catch (const std::exception&) {
      wa_threw = true;
    }
    // The index 3 + bernoulli_rng(0.5) is out of range after one draw.
    (void)stan::math::bernoulli_rng(0.5, direct_rng.gen());
    if (!wa_threw || wa_rng.gen()() != direct_rng.gen()()) {
      ++failures;
      std::printf("FAIL RNG invalid index must throw after the same draw\n");
    }
  }
}

// Check compiled selection as well as values against Stan Math.
void test_integer_expressions() {
  using namespace stanli;
  const std::string source = slurp("tests/fixtures/gq_integer_expressions.mir");
  for (int divisor : {2, -2, 1, -1, std::numeric_limits<int>::max(),
                      std::numeric_limits<int>::min(), 0}) {
    DataMap data;
    data.set_int("divisor", divisor);
    auto model = compile_model(source, data);
    if (!model.write_array || model.write_array->truncated.has_value()) {
      ++failures;
      std::printf("FAIL integer expressions did not compile\n");
      continue;
    }
    Executor ex(model.write_array->program);
    for (double x : {-3.0, 0.4, 3.0}) {
      ex.params_data()[0] = x;
      for (unsigned seed : {1u, 1234u, 2026u}) {
        WaRng wa_rng(seed), oracle(seed);
        const int draw =
            stan::math::binomial_rng(9, stan::math::inv_logit(x), oracle.gen());
        std::vector<double> wa_row;
        bool wa_error = false;
        try {
          ex.run_forward_only(EvalState{&wa_rng});
          for (const auto& column : model.write_array->columns)
            for (int64_t i = 0; i < column.len; ++i)
              wa_row.push_back(
                  ex.value_ptr(column.slot)[column.storage_index(i)]);
        } catch (const std::domain_error&) {
          wa_error = true;
        }
        if (wa_error != (divisor == 0)) {
          ++failures;
          std::printf("FAIL integer expression error for divisor %d\n",
                      divisor);
        }
        if (divisor == 0) {
          if (!(wa_rng.gen() == oracle.gen())) {
            ++failures;
            std::printf("FAIL zero divisor consumed a later RNG draw\n");
          }
          continue;
        }
        // Independent integer semantics, including truncation toward zero and
        // integer quotients/remainders subsequently assigned to real outputs.
        const int choice =
            stan::math::bernoulli_rng(stan::math::inv_logit(x), oracle.gen());
        const double after = stan::math::normal_rng(0, 1, oracle.gen());
        const std::vector<double> expected{x,
                                           double(draw),
                                           double(draw / divisor),
                                           double(-draw / divisor),
                                           double(draw / divisor),
                                           double(draw % divisor),
                                           double(-draw % divisor),
                                           double((draw + 1) / divisor),
                                           double((draw + 1) / divisor),
                                           double(-draw % divisor),
                                           double(choice),
                                           double(2 * choice + 1),
                                           double(choice),
                                           2,
                                           after};
        if (wa_row != expected || !(wa_rng.gen() == oracle.gen())) {
          ++failures;
          std::printf("FAIL integer expression Stan oracle\n");
        }
      }
    }
  }

  // A mutated fixture lowers as a StanLIR region. `check` compares each
  // row, or the message of a draw that throws, with Stan Math.
  const auto variant =
      [&](const std::string& text, const char* what,
          const std::function<bool(double, unsigned, const std::vector<double>&,
                                   const std::string&)>& check) {
        DataMap data;
        data.set_int("divisor", 2);
        CompiledModel model;
        try {
          model = compile_model(text, data);
        } catch (const std::exception& e) {
          ++failures;
          std::printf("FAIL %s did not compile: %s\n", what, e.what());
          return;
        }
        if (!compiled_completely(model, what)) return;
        for (double x : {-3.0, 0.4, 3.0})
          for (unsigned seed : {1u, 1234u, 2026u}) {
            std::vector<double> row;
            std::string error;
            try {
              row = wa_row(model, {x}, seed);
            } catch (const std::exception& e) {
              error = e.what();
            }
            if (!check(x, seed, row, error)) {
              ++failures;
              std::printf("FAIL %s at x=%g seed=%u: '%s'\n", what, x, seed,
                          error.c_str());
            }
          }
      };
  // The fixture with the first expression that `match` accepts changed by
  // `change`.
  const auto mutated = [&](const std::function<bool(const mir::Expr&)>& match,
                           const std::function<void(mir::Expr&)>& change) {
    mir::Program program = decode_program(source);
    mir::Expr* found = portable_writer::find_expr(program, match);
    if (found == nullptr) {
      ++failures;
      std::printf("FAIL integer expressions fixture lacks a mutation site\n");
      return std::string();
    }
    change(*found);
    return portable_writer::write_portable(program);
  };
  // choice = poisson_log_rng(inv_logit(x)) is not proved to be 0 or 1.
  variant(mutated(
              [](const mir::Expr& e) {
                return portable_writer::calls(e, "bernoulli_rng");
              },
              [](mir::Expr& e) { e.name = "poisson_log_rng"; }),
          "integer expressions with a Poisson choice",
          [](double x, unsigned seed, const std::vector<double>& row,
             const std::string&) {
            WaRng oracle(seed);
            auto& g = oracle.gen();
            const int draw =
                stan::math::binomial_rng(9, stan::math::inv_logit(x), g);
            const int choice =
                stan::math::poisson_log_rng(stan::math::inv_logit(x), g);
            const double after = stan::math::normal_rng(0, 1, g);
            return row.size() == 15 && row[1] == draw && row[10] == choice &&
                   row[11] == 2 * choice + 1 &&
                   row[12] == std::min(choice, 2) &&
                   row[13] == std::max(choice, 2) && row[14] == after;
          });
  // sum({choice, choice, 2147483647}) overflows int whenever choice is 1.
  // CmdStan's int sum overflows silently; the region throws instead.
  variant(
      mutated(
          [](const mir::Expr& e) { return portable_writer::calls(e, "sum"); },
          [](mir::Expr& sum) {
            std::function<bool(mir::Expr&)> raise = [&](mir::Expr& e) {
              if (e.kind == mir::Expr::LitInt && e.lit_i == 1) {
                e.lit_i = 2147483647;
                return true;
              }
              for (mir::Expr& arg : e.args)
                if (raise(arg)) return true;
              return false;
            };
            raise(sum);
          }),
      "integer expressions with an overflowing sum",
      [](double x, unsigned seed, const std::vector<double>& row,
         const std::string& error) {
        WaRng oracle(seed);
        auto& g = oracle.gen();
        (void)stan::math::binomial_rng(9, stan::math::inv_logit(x), g);
        const int choice =
            stan::math::bernoulli_rng(stan::math::inv_logit(x), g);
        if (choice == 1)
          return error.find("out of the range of int") != std::string::npos;
        return row.size() == 15 && row[10] == 0 && row[11] == 2147483647.0;
      });
}

// Memoization of needs_runtime_control must invalidate whenever a local int's
// compile-time knownness changes across loop iterations. Here the same IfElse
// AST runs twice inside a loop: on iteration 1 `flag` is compile-time 1; on
// iteration 2 `flag` is assigned the runtime integer `total`, so the branch
// must become runtime control instead of reusing iteration 1's cached static
// result.
void test_write_array_scan_memoization() {
  using namespace stanli;
  namespace pw = portable_writer;
  const mir::Expr flag = pw::var("flag", pw::view(mir::UnsizedLeaf::Int));
  const mir::Expr total = pw::var("total", pw::view(mir::UnsizedLeaf::Int));
  const mir::Expr iter = pw::var("iter", pw::view(mir::UnsizedLeaf::Int));
  const mir::Expr pr = pw::var("pr", pw::view(mir::UnsizedLeaf::Real));

  mir::Stmt decl_flag = pw::declare("flag", "SInt");
  decl_flag.has_init = true;
  decl_flag.init = pw::lit_int(1);

  mir::Stmt set_runtime_on_second;
  set_runtime_on_second.kind = mir::Stmt::IfElse;
  set_runtime_on_second.cond = pw::call(
      "Equals__", pw::view(mir::UnsizedLeaf::Int), {iter, pw::lit_int(2)});
  set_runtime_on_second.body = {pw::block({pw::assign("flag", {}, total)})};

  mir::Stmt branch;
  branch.kind = mir::Stmt::IfElse;
  branch.cond = pw::call("Greater__", pw::view(mir::UnsizedLeaf::Int),
                         {flag, pw::lit_int(2)});
  branch.body = {
      pw::block({pw::assign("pr", {},
                            pw::call("Plus__", pw::view(mir::UnsizedLeaf::Real),
                                     {pr, pw::lit_real(10.0)}))})};

  mir::Stmt loop;
  loop.kind = mir::Stmt::For;
  loop.loopvar = "iter";
  loop.lower = pw::lit_int(1);
  loop.upper = pw::lit_int(2);
  loop.body = {pw::block({set_runtime_on_second, branch})};

  const std::string mir = after_total(pw::block({decl_flag, loop}));
  CompiledModel cm = compile_model(mir, reduction_data());
  if (!cm.write_array || cm.write_array->truncated.has_value()) {
    ++failures;
    std::printf("FAIL scan memoization invalidation did not compile: %s\n",
                cm.write_array ? cm.write_array->truncated.value_or("").c_str()
                               : "no write_array");
    return;
  }
  Executor wa_ex(std::move(cm.write_array->program));
  WaRng wa_rng(17), direct_rng(17);
  for (int draw = 0; draw < 12; ++draw) {
    const double x0 = -0.5 + 0.1 * draw;
    wa_ex.params_data()[0] = x0;
    std::vector<double> xvec(5, 0.4 + 0.04 * draw);
    for (int i = 0; i < 5; ++i) wa_ex.params_data()[1 + i] = xvec[(size_t)i];
    wa_ex.run_forward_only(EvalState{&wa_rng});
    const std::vector<double> got = read_row(cm.write_array->columns, wa_ex);
    // On the second iteration flag holds total, so pr gains 10 when the
    // runtime sum exceeds 2.
    std::vector<double> want = reduction_direct_row(x0, xvec, direct_rng);
    if (want.back() > 2) want[6] += 10.0;
    if (!same_double_bytes(got, want)) {
      ++failures;
      std::printf(
          "FAIL scan memoization parity draw=%d (stale static cache?)\n", draw);
      break;
    }
  }
}

// Builtin dispatch caching must distinguish argument array depths and leaf
// types: calling to_int(array[] int), to_int(array[] real), and to_int(real)
// in the same lowering must not collide in the cache.
void test_write_array_overload_cache() {
  using namespace stanli;
  namespace pw = portable_writer;
  const mir::UnsizedView int_arr{1, mir::UnsizedLeaf::Int};
  const mir::UnsizedView real_arr{1, mir::UnsizedLeaf::Real};
  const mir::UnsizedView int_scalar = pw::view(mir::UnsizedLeaf::Int);
  auto make_array = [](mir::UnsizedView view, std::vector<mir::Expr> elems) {
    mir::Expr arr;
    arr.kind = mir::Expr::FunApp;
    arr.fn_lib = mir::Expr::Lib::Internal;
    arr.name = "FnMakeArray";
    arr.data_only = true;
    arr.unsized = view;
    arr.args = std::move(elems);
    return arr;
  };
  const mir::Expr make_int_arr =
      make_array(int_arr, {pw::lit_int(2), pw::lit_int(3)});
  const mir::Expr make_real_arr =
      make_array(real_arr, {pw::lit_real(1.75), pw::lit_real(2.25)});

  mir::Stmt d_ia = pw::declare("ia", "SArray", {pw::lit_int(2)});
  d_ia.decl_type.elem_base = "SInt";
  d_ia.has_init = true;
  d_ia.init = pw::call("to_int", int_arr, {make_int_arr});

  mir::Stmt d_ra = pw::declare("ra", "SArray", {pw::lit_int(2)});
  d_ra.decl_type.elem_base = "SInt";
  d_ra.has_init = true;
  d_ra.init = pw::call("to_int", int_arr, {make_real_arr});

  mir::Stmt d_rs = pw::declare("rs", "SInt");
  d_rs.has_init = true;
  d_rs.init = pw::call("to_int", int_scalar, {pw::lit_real(3.5)});

  const std::string mir = after_total(pw::block({d_ia, d_ra, d_rs}));
  CompiledModel cm = compile_model(mir, reduction_data());
  if (!cm.write_array || cm.write_array->truncated.has_value()) {
    ++failures;
    std::printf("FAIL overload cache test did not compile: %s\n",
                cm.write_array ? cm.write_array->truncated.value_or("").c_str()
                               : "no write_array");
  }
}

int main() {
  test_integer_expressions();
  test_integer_rng_control();
  test_naming_rules();
  test_wanames_pipeline();
  test_wanames_row();
  test_write_array_target_increment();
  test_array_of_matrix_columns();
  test_gq_bare_fill_is_nan();
  test_gq_name_shadowing();
  test_write_array_target_lp();
  test_write_array_tp_lp_refused();
  test_gqrng_compiled();
  test_compiled_extra_rng();
  test_compiled_region_rng();
  test_region_rng_is_not_folded();
  test_compiled_gq_densities();
  test_compiled_gq_gp_covariances();
  test_compiled_multiply_lower_tri();
  test_choose_index_gq();
  test_compiled_lkj();
  test_constant_folded_gq_column();
  test_constant_folded_gq_after_empty_output();
  test_mean_grouping();
  test_categorical_rng_lowering_guards();
  test_compiled_categorical_rng();
  test_categorical_rng_empty_vector();
  test_categorical_rng_dynamic_index();
  test_multi_normal_rng_lowering_guards();
  test_compiled_multi_normal_rng();
  test_binomial_rng_lowering_guards();
  test_compiled_scalar_rng();
  test_layout_materialization_boundaries();
  test_main_index_layout_metadata();
  test_matrix_transpose_extrema();
  test_compiled_gq_extrema();
  test_gq_extrema_lowering_guards();
  test_gq_extrema_view_lowering_guards();
  test_compiled_gq_reductions();
  test_gq_reduction_lowering_guards();
  test_runtime_int_sum_is_not_compile_time();
  test_runtime_int_sum_redeclaration_shadowing();
  test_runtime_control_write_array();
  test_caller_owned_rng();
  test_transformed_parameter_checks();
  test_write_array_retained_loop();
  test_write_array_forward_only();
  test_write_array_reused_values();
  test_write_array_block_order();
  test_write_array_vector_rng();
  test_write_array_selected_loop_overflow();
  test_write_array_scan_memoization();
  test_write_array_overload_cache();
  if (failures == 0) std::printf("test_write_array OK\n");
  return failures == 0 ? 0 : 1;
}
