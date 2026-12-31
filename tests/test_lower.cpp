// The compiler on eight schools: MIR text + data -> a StanLIR program whose
// log_prob gradient matches a var reference that mirrors the lowering's
// evaluation order. Plus the unsupported-construct error path and many
// smaller models that pin values, gradients and errors.
#include "env_helpers.hpp"
#include "test_helpers.hpp"
#include "categorical_check_mir.hpp"
#include "portable_mir_writer.hpp"
#include "stdout_capture.hpp"
#include <stanli/compile.hpp>
#include <stanli/container_shape.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/dae.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/function_registry.hpp>
#include "lowering_digest.hpp"
#include "stanlir_census.hpp"
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/ode_adjoint.hpp>
#include <stanli/optable.hpp>
#include <stanli/rng_draw.hpp>

#include <stan/io/dump.hpp>
#include <stan/math.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <fstream>
#include <functional>
#include <map>
#include <new>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// Bytes that operator new hands out on a thread while that thread has set
// g_count_allocations. The replacement routes every form through malloc and
// free, so allocations made inside the runtime library are counted too. The
// flag is per thread so that other threads, such as a background JIT compile
// that an earlier test started, add nothing to a count.
static thread_local bool g_count_allocations = false;
static std::atomic<int64_t> g_allocated_bytes{0};
static std::atomic<int64_t> g_malloc_events{0};
#if defined(__APPLE__)
#if defined(__has_feature)
#define STANLI_TEST_HAS_SAN \
  (__has_feature(address_sanitizer) || __has_feature(thread_sanitizer))
#else
#define STANLI_TEST_HAS_SAN 0
#endif
#if !STANLI_TEST_HAS_SAN
#define STANLI_TEST_USE_MALLOC_LOGGER 1
extern "C" {
using MallocLoggerFn = void (*)(uint32_t type, uintptr_t arg1, uintptr_t arg2,
                                uintptr_t arg3, uintptr_t result,
                                uint32_t num_hot_frames_to_skip);
extern MallocLoggerFn malloc_logger;
}
static MallocLoggerFn g_prev_malloc_logger = nullptr;
static void counted_malloc_logger(uint32_t type, uintptr_t arg1, uintptr_t arg2,
                                  uintptr_t arg3, uintptr_t result,
                                  uint32_t num_hot_frames_to_skip) {
  // MALLOC_LOG_TYPE_ALLOCATE = 2, MALLOC_LOG_TYPE_DEALLOCATE = 4.
  constexpr uint32_t kAlloc = 2u;
  constexpr uint32_t kDealloc = 4u;
  if (g_count_allocations && (type & (kAlloc | kDealloc)) == kAlloc)
    g_malloc_events.fetch_add(1, std::memory_order_relaxed);
  if (g_prev_malloc_logger)
    g_prev_malloc_logger(type, arg1, arg2, arg3, result,
                         num_hot_frames_to_skip);
}
#endif
#endif
struct AllocCountScope {
  AllocCountScope() {
    g_allocated_bytes.store(0, std::memory_order_relaxed);
    g_malloc_events.store(0, std::memory_order_relaxed);
#ifdef STANLI_TEST_USE_MALLOC_LOGGER
    g_prev_malloc_logger = malloc_logger;
    malloc_logger = counted_malloc_logger;
#endif
    g_count_allocations = true;
  }
  ~AllocCountScope() {
    g_count_allocations = false;
#ifdef STANLI_TEST_USE_MALLOC_LOGGER
    malloc_logger = g_prev_malloc_logger;
    g_prev_malloc_logger = nullptr;
#endif
  }
  int64_t new_bytes() const {
    return g_allocated_bytes.load(std::memory_order_relaxed);
  }
  int64_t malloc_count() const {
    return g_malloc_events.load(std::memory_order_relaxed);
  }
};
static void* counted_alloc(std::size_t n) {
  if (g_count_allocations)
    g_allocated_bytes.fetch_add(static_cast<int64_t>(n),
                                std::memory_order_relaxed);
  if (void* p = std::malloc(n == 0 ? 1 : n)) return p;
  throw std::bad_alloc();
}
void* operator new(std::size_t n) { return counted_alloc(n); }
void* operator new[](std::size_t n) { return counted_alloc(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  try {
    return counted_alloc(n);
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}
void* operator new[](std::size_t n, const std::nothrow_t& tag) noexcept {
  return operator new(n, tag);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept {
  std::free(p);
}

static int failures = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}
static void expect_eq(const std::string& what, double got, double want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %-16s got %.17g want %.17g\n", what.c_str(), got, want);
  }
}
static int64_t ulp_key(double d) {
  int64_t i;
  std::memcpy(&i, &d, sizeof(i));
  return i < 0 ? std::numeric_limits<int64_t>::min() - i : i;
}
// Project parity budget: up to 2 ULP vs references is acceptable. A caller
// whose reference reassociates -- or, for matrix_exp's block-exponential
// identity, runs a different algorithm than the nested-tape replay it
// compares against -- may pass a wider stated budget.
static void expect_ulp(const std::string& what, double got, double want,
                       int64_t max_ulp = 2) {
  const int64_t d = std::llabs(ulp_key(got) - ulp_key(want));
  if (d > max_ulp) {
    ++failures;
    std::printf("FAIL %-16s got %.17g want %.17g (%lld ulp)\n", what.c_str(),
                got, want, (long long)d);
  }
}
// |got - want| within `max_ulp` spacings of the double at |scale|, for a
// partial measured against the largest partial of its gradient.
static void expect_ulp_of(const std::string& what, double got, double want,
                          double scale, int64_t max_ulp) {
  const double s = std::abs(scale);
  const double spacing = std::nextafter(s, 1e308) - s;
  if (got == want || std::abs(got - want) <= (double)max_ulp * spacing) return;
  ++failures;
  std::printf("FAIL %-16s got %.17g want %.17g (%.1f ulp of %g)\n",
              what.c_str(), got, want, std::abs(got - want) / spacing, scale);
}
// expect_ulp against a true value, with one line on every run, pass or
// fail, so that the CTest log of each platform shows the distance there:
// ULP_MEASURE test_lower <case> measured=<x> bound=<y>.
static void expect_true_lp(std::string what, double got, double want,
                           int64_t max_ulp) {
  const int64_t d = std::llabs(ulp_key(got) - ulp_key(want));
  std::string name = what;
  std::replace(name.begin(), name.end(), ' ', '_');
  std::printf("ULP_MEASURE test_lower %s measured=%lld bound=%lld\n",
              name.c_str(), (long long)d, (long long)max_ulp);
  expect_ulp(what, got, want, max_ulp);
}
using stanli_test::slurp;

// One write_array row in column order from the compiled program. Empty when
// the model has no complete write_array.
static std::vector<double> write_array_row(const std::string& mir,
                                           const stanli::DataMap& data,
                                           const std::vector<double>& params) {
  using namespace stanli;
  CompiledModel lm = compile_model(mir, data);
  std::vector<double> out;
  if (!lm.write_array) return out;
  if (lm.write_array->truncated.has_value()) return out;
  Executor wex(std::move(lm.write_array->program));
  std::copy(params.begin(), params.end(), wex.params_data());
  wex.run_forward_only();
  for (const auto& col : lm.write_array->columns) {
    const double* value = wex.value_ptr(col.slot);
    out.insert(out.end(), value, value + col.len);
  }
  return out;
}

// Run the compiled write_array once with every parameter at zero and the
// caller's generator. Returns the value of column `name`, or sets `error`
// to the message of the exception that the run raised.
static double write_array_column_at_zero(stanli::CompiledModel& lm,
                                         stanli::WaRng& rng,
                                         const std::string& name,
                                         std::string* error = nullptr) {
  using namespace stanli;
  check(lm.write_array && !lm.write_array->truncated,
        name + " write_array compiles");
  if (!lm.write_array || lm.write_array->truncated) return NAN;
  Executor wex(lm.write_array->program);
  std::fill(wex.params_data(), wex.params_data() + wex.n_params(), 0.0);
  try {
    wex.run_forward_only(EvalState{&rng});
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return NAN;
  }
  for (const auto& col : lm.write_array->columns)
    if (col.name == name) return wex.value_ptr(col.slot)[0];
  check(false, name + " write_array column");
  return NAN;
}

// Kernel calls of `opcode` that the compiled log density makes, counting a
// call inside a loop once.
static int count_opcode(const stanli::CompiledModel& cm, uint16_t opcode) {
  const stanli::testutil::CallCount c =
      stanli::testutil::count_direct_calls(cm.program, opcode);
  return c.outside + c.inside;
}

// min and max reductions of a container in the compiled log density.
static int count_extrema(const stanli::CompiledModel& cm) {
  using stanli::ir::ReduceOp;
  return stanli::testutil::count_direct_reductions(cm.program, ReduceOp::Max) +
         stanli::testutil::count_direct_reductions(cm.program, ReduceOp::Min);
}

// The two models lowered to the same log density program: the same values,
// ops, constants and kernel sites.
static bool same_program(const stanli::CompiledModel& a,
                         const stanli::CompiledModel& b) {
  return stanli::lowering_digest::program_hash(a.program) ==
         stanli::lowering_digest::program_hash(b.program);
}

// Rewrites a UDF-formal matrix's full-extent row range W[1:rows(W), k] into
// the Upfrom shape W[1:, k] it is equivalent to.
static size_t rewrite_udf_rows_slice_to_upfrom(stanli::mir::Program& program) {
  using namespace stanli;
  size_t count = 0;
  portable_writer::visit_exprs(program, [&](mir::Expr& e) {
    if (e.kind == mir::Expr::IndexBetween && e.args.size() == 2 &&
        portable_writer::calls(e.args[1], "rows") &&
        e.args[1].args.size() == 1 &&
        e.args[1].args[0].kind == mir::Expr::Var &&
        e.args[1].args[0].name == "W") {
      e.kind = mir::Expr::IndexUpfrom;
      e.args.pop_back();
      ++count;
    }
  });
  return count;
}

// tests/fixtures/cat.mir. With `logit` its densities are
// categorical_logit_lpmf and its simplex parameter is an unconstrained
// vector.
static stanli::mir::Program cat_program(bool logit) {
  using namespace stanli;
  mir::Program program = decode_program(slurp("tests/fixtures/cat.mir"));
  if (!logit) return program;
  portable_writer::visit_exprs(program, [](mir::Expr& e) {
    if (portable_writer::calls(e, "categorical_lpmf"))
      e.name = "categorical_logit_lpmf";
  });
  portable_writer::for_each_stmt(program, [](mir::Stmt& s) {
    if (s.read_transform && s.read_transform->kind == mir::Transform::Simplex)
      s.read_transform->kind = mir::Transform::Identity;
  });
  return program;
}

static stanli::DataMap bound_check_data(double raw = 0.0, int N = 1, int M = 1,
                                        int R = 1, int C = 1, int BR = 1,
                                        int BC = 1) {
  stanli::DataMap d;
  d.set_real("d", 0.0);
  d.set_real("raw", raw);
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

// Compile and evaluate once with either the direct data preload or its
// declaration-order FnReadData oracle.  The escape hatch is compile-time only;
// always clear it before execution (and on exceptions) so one comparison cannot
// contaminate the next test in this process.
struct LowerSnapshot {
  double lp = 0.0;
  std::vector<double> grad;
  uint64_t program = 0;
};

static LowerSnapshot lower_snapshot(const std::string& mir,
                                    const stanli::DataMap& data,
                                    const std::vector<double>& q,
                                    bool disable_preload) {
  if (disable_preload)
    test_setenv("STANLI_NO_DATA_PRELOAD", "1", 1);
  else
    test_unsetenv("STANLI_NO_DATA_PRELOAD");
  stanli::CompiledModel cm;
  try {
    cm = stanli::compile_model(mir, data);
  } catch (...) {
    test_unsetenv("STANLI_NO_DATA_PRELOAD");
    throw;
  }
  test_unsetenv("STANLI_NO_DATA_PRELOAD");

  LowerSnapshot out;
  out.program = stanli::lowering_digest::program_hash(cm.program);
  stanli::Executor ex(std::move(cm.program));
  check(ex.n_params() == static_cast<int64_t>(q.size()),
        "data preload snapshot parameter count");
  for (size_t i = 0; i < q.size(); ++i) ex.params_data()[i] = q[i];
  out.grad.resize(q.size());
  out.lp = ex.gradient(out.grad.data());
  return out;
}

static std::string lower_error(const std::string& mir,
                               const stanli::DataMap& data,
                               bool disable_preload) {
  if (disable_preload)
    test_setenv("STANLI_NO_DATA_PRELOAD", "1", 1);
  else
    test_unsetenv("STANLI_NO_DATA_PRELOAD");
  try {
    (void)stanli::compile_model(mir, data);
  } catch (const std::exception& e) {
    test_unsetenv("STANLI_NO_DATA_PRELOAD");
    return e.what();
  }
  test_unsetenv("STANLI_NO_DATA_PRELOAD");
  return {};
}

static void expect_same_lowering(const std::string& tag,
                                 const LowerSnapshot& fast,
                                 const LowerSnapshot& oracle) {
  check(fast.program == oracle.program, tag + " program bitwise");
  expect_eq(tag + " lp", fast.lp, oracle.lp);
  check(fast.grad.size() == oracle.grad.size(), tag + " gradient size");
  const size_t n = std::min(fast.grad.size(), oracle.grad.size());
  for (size_t i = 0; i < n; ++i)
    expect_eq(tag + " g" + std::to_string(i), fast.grad[i], oracle.grad[i]);
}

static const double kY[8] = {28, 8, -3, 7, -1, 1, 18, 12};
static const double kSigma[8] = {15, 10, 16, 11, 9, 11, 10, 18};

// Mirrors the lowering: reads (with jacobian) in declaration order, then
// statements in program order, target = add_n(terms..., jacs...).
static void reference(const double* q, double* lp_out, double* grad_out) {
  using stan::math::var;
  const int J = 8;
  var mu = q[0];
  var log_tau = q[1];
  Eigen::Matrix<var, -1, 1> tilde(J);
  for (int i = 0; i < J; ++i) tilde(i) = q[2 + i];

  var jac = 0.0;
  var tau = stan::math::lb_constrain<true>(log_tau, 0.0, jac);

  // theta = mu + tau * tilde, which O1 contracts to fma(tau, tilde, mu).
  Eigen::Matrix<var, -1, 1> theta = stan::math::fma(tau, tilde, mu);

  // ~ statements lower propto=true with activity from MIR adlevels: exactly
  // the instantiations CmdStan's generated C++ uses (data args stay double).
  Eigen::Map<const Eigen::VectorXd> y(kY, J);
  Eigen::Map<const Eigen::VectorXd> sigma(kSigma, J);
  var t1 = stan::math::normal_lpdf<true>(mu, 0.0, 5.0);
  var t2 = stan::math::cauchy_lpdf<true>(tau, 0.0, 5.0);
  var t3 = stan::math::normal_lpdf<true>(tilde, 0.0, 1.0);
  var t4 = stan::math::normal_lpdf<true>(y, theta, sigma);
  var lp = ((((t1 + t2) + t3) + t4) + jac);
  lp.grad();

  *lp_out = lp.val();
  grad_out[0] = mu.adj();
  grad_out[1] = log_tau.adj();
  for (int i = 0; i < J; ++i) grad_out[2 + i] = tilde(i).adj();
  stan::math::recover_memory();
}

// Keep the planner's small-loop refusal and large-loop vector accumulation
// decision exact. The cancellation inputs distinguish the two reverse orders.
struct ConstantPoint {
  std::vector<double> q;
  double lp;
  std::vector<double> grad;
};

struct ConstantCase {
  const char* what;
  const char* stem;
  stanli::DataMap data;
  std::vector<ConstantPoint> points;
  int n_unconstrained = -1;
};

static stanli::DataMap fixture_json(const std::string& stem) {
  return stanli::DataMap::from_json(slurp("tests/fixtures/" + stem + ".json"));
}

template <class F>
static stanli::DataMap make_data(F&& fill) {
  stanli::DataMap d;
  fill(d);
  return d;
}

// Each case compiles one fixture and evaluates its points in order on one
// executor; lp and the listed gradient entries are compared bitwise.
static void test_fixture_constants() {
  using stanli::DataMap;
  const auto shape_point = [](double theta) {
    std::vector<double> q(1, theta);
    q.insert(q.end(), 6, 0.0);
    q.insert(q.end(), 4, 0.25);
    return q;
  };
  const auto container_point = [](double scale) {
    const double weights[6] = {1, 4, 3.5, 5, 3, 8};
    ConstantPoint point{{}, 0.0, {}};
    for (int k = 0; k < 6; ++k) {
      point.q.push_back(scale * (k + 1));
      point.lp += weights[k] * point.q.back();
      point.grad.push_back(weights[k]);
    }
    return point;
  };
  const std::vector<double> mq = {0.2, -0.4, 0.7, 0.1, -0.3,
                                  0.8, 0.5,  0.9, -0.6};
  // Dyadic values, so no summation order can round differently.
  const std::vector<double> span_q = {0.5,   -0.25, 0.75, 0.125,  -0.375,
                                      0.875, 0.5,   1.0,  -0.625, 0.25};
  double span_lp = 0;
  for (int i = 0; i < 6; ++i) span_lp += span_q[(size_t)i];
  for (int i = 6; i < 10; ++i) span_lp += 2.0 * span_q[(size_t)i];
  const std::vector<double> append_q = {0.5, -0.7, 0.2, 1.1, -0.4, 0.8};
  const std::vector<double> one_to_nine = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<double> pr236_negative = one_to_nine;
  pr236_negative[0] = -1.0;
  const std::vector<ConstantCase> cases = {
      // A data container passed beside an active actual cannot be folded as
      // one call. It remains observable while the UDF is inlined and must bind
      // with the same value and activity as an ordinary data argument.
      {"call argument cache",
       "call_argument_cache",
       make_data([](DataMap& d) {
         d.set_int("N", 3);
         d.set_real_array("x", {1.25, -0.5, 2.0}, {3});
       }),
       {{{-0.75}, 0.5, {1.0}}}},
      // An integer local can be assigned a comparison of data-only real
      // locals. This takes lowering's integer evaluator because the
      // surrounding ternary also controls compile-time state.
      {"int real compare",
       "int_real_compare",
       fixture_json("int_real_compare"),
       {{{0.1}, -0.5 * 0.1 * 0.1 + 0.1, {-0.1 + 1.0}}}},
      // x[idx] = rhs with a repeated index: the last write to a position
      // wins, so a scatter must be ordered element writes, not one fused
      // store. idx = {4, 1, 4}: x[1] = q[1], x[4] = q[2], and q[0] reaches
      // nothing.
      {"scatter",
       "scatter_assign",
       fixture_json("scatter_assign"),
       {{{0.1, 0.0, -0.1},
         -0.5 * (0.01 + 0.01) + 0.01,
         {-0.1, -0.0 + 2 * 0.0, 0.1 + 2 * -0.1}}}},
      // A[i, lo:hi] on a 2-D int array: program order is outer-major, so a
      // wrong offset here reads a neighbouring row and stays silent.
      {"arr2d rowrange",
       "arr2d_rowrange",
       fixture_json("arr2d_rowrange"),
       {{{0.1},
         -0.5 * 0.1 * 0.1 + (1 + 2 + 5 + 6 + 7 + 9) * 0.1,
         {-0.1 + (1 + 2 + 5 + 6 + 7 + 9)}}}},
      // An uninitialized UDF local still denotes a value before its first
      // write. A data-dependent count that comes out zero leaves the local
      // zero-width, so the guarded loop that fills it performs no indexed
      // assignment and the declaration is the only mention the lowering ever
      // sees. The name still has to return an (empty) array rather than fail
      // as unknown. No match means no `selected` term: std_normal on theta and
      // nothing else.
      {"empty UDF local",
       "udf_empty_local",
       make_data([](DataMap& d) {
         d.set_int("N", 3);
         d.set_int_array("input", {4, 5, 6});  // nothing equals 9
       }),
       {{{0.1}, -0.5 * 0.1 * 0.1, {-0.1}}}},
      // A data-only `if` on a UDF local that lives in the program. DataOnly is
      // an adlevel, not a promise that the interpreter can see the values, so
      // the condition has to compile to a region program like any other
      // unfoldable guard. Positive entries doubled, the holes taken from the
      // input unchanged: 2 + (-2) + (-3) + 8.
      {"local matrix condition",
       "localmat_cond",
       DataMap::from_json(R"({"m": [[1.0,-2.0],[-3.0,4.0]]})"),
       {{{0.1}, -0.5 * 0.1 * 0.1 + 5.0 * 0.1, {-0.1 + 5.0}}}},
      // A read-only live-in can still be a declared local with no preceding
      // assignment. Ordinary lowering gives it Stan's uninitialized NaN value;
      // the lowering must materialize the same slot rather
      // than rejecting the name. The negative arm avoids reading it and
      // remains a finite identity function, while the positive arm proves the
      // NaN fill is visible when selected.
      {"uninitialized island",
       "paramcond_uninitialized",
       DataMap(),
       {{{-0.25}, -0.25, {1.0}},
        {{0.25}, std::numeric_limits<double>::quiet_NaN(), {}}}},
      // stanc's O1 inliner lowers a UDF return through an early-return flag
      // and Break statements inside a single-iteration loop. Both return paths
      // must leave that synthetic loop without escaping the caller's
      // surrounding control flow.
      {"inlined early return 0",
       "early_return",
       make_data([](DataMap& d) { d.set_int("first", 0); }),
       {{{0.4}, 3.0 * 0.4, {3.0}}}},
      {"inlined early return 1",
       "early_return",
       make_data([](DataMap& d) { d.set_int("first", 1); }),
       {{{0.4}, 2.0 * 0.4, {2.0}}}},
      // A parameter-dependent conditional expression with array arms. Below
      // 0.25: 3 + p + 6. Above: (p + 3) + 1 + 2p.
      {"parameter-condition array ternary",
       "paramcond_array_ternary",
       DataMap(),
       {{{-0.5}, 8.5, {1.0}}, {{0.5}, 5.5, {3.0}}},
       1},
      // An integer min or max in an index, with a shape query of a parameter
      // as one argument. p[2] + 2 * p[3].
      {"integer extrema index",
       "int_extrema_index",
       make_data([](DataMap& d) { d.set_int("N", 3); }),
       {{{0.5, 0.25, 1.5}, 3.25, {0.0, 1.0, 2.0}}}},
      // rows() in a runtime branch reads the logical matrix geometry rather
      // than being rejected as an unknown register-machine function.
      {"parameter-condition rows",
       "paramcond_rows",
       DataMap(),
       {{{0.4, 0, 0, 0, 0, 0, 0}, 0.8, {2.0, 0, 0, 0, 0, 0, 0}},
        {{-0.4, 0, 0, 0, 0, 0, 0}, -0.4, {1.0}}}},
      // The rest of the shape queries, in the integer positions: a declared
      // extent, an integer local, a loop bound. Each is a constant the region
      // reads off the logical view; before, only a shape query in a
      // real-valued context was answered, and `matrix[rows(m), cols(m)] out;`
      // inside a parameter-dependent region was refused as an unknown integer
      // function. num_elements(y) + cols(y) over a 2x3 matrix is 9, and the
      // loop runs size(a) = 4 times over the array.
      {"parameter-condition shape",
       "paramcond_shape",
       DataMap(),
       {{shape_point(0.5), 5.5, {9.0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1}},
        {shape_point(-0.5), -0.5, {1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}}},
      // An integer assigned inside a parameter-dependent region. `n = 2` runs
      // before the break in a loop that runs once, so the fold is sound and
      // the lowering takes the value back for `target += n * theta + z`:
      // without that, the statements after the region kept reading the
      // pre-region 1, silently, in both lp and the gradient. `k` is folded
      // within the region, where the reads are the ones the fold belongs to.
      // The break skips k and z: 2 * theta. Without the break, z is
      // k * theta with k folded to 4: 6 * theta.
      {"parameter-condition int",
       "paramcond_int",
       DataMap(),
       {{{0.5}, 1.0, {2.0}}, {{-0.5}, -3.0, {6.0}}}},
      // The same integer where the assignment may not run. It becomes a
      // runtime scalar live-out: the taken arm writes 2, while the untaken arm
      // preserves the pre-region 1 for the target statement that follows.
      {"conditional integer live-out",
       "paramcond_intbranch",
       DataMap(),
       {{{0.5}, 3.5, {7.0}}, {{-0.5}, -0.5, {1.0}}}},
      // The comparisons and the logical operators as compile-time integers:
      // the `while` condition decides the trip count, and each integer local
      // is a comparison. Before this the region compiler knew five integer
      // functions -- the four arithmetic ones and unary minus -- so any of
      // these refused the whole region by name. The loop stops on `hits < 3`
      // with hits = 3, so the coefficient is 3 + 1 + 1 + 1 + 0.
      {"parameter-condition int ops",
       "paramcond_intops",
       make_data([](DataMap& d) { d.set_int("k", 2); }),
       {{{0.5}, 3.0, {6.0}}, {{-0.5}, -0.5, {1.0}}}},
      // Integer reads the region cannot answer from its own tables: an
      // element of a data array at rank two, and a literal array's size and
      // elements -- the form stanc's inliner leaves where it substituted an
      // `array[] int` argument. Before this the region compiler could index
      // only a one-dimensional integer it had folded itself, so each of these
      // refused the whole region. Rows 1 and 3 match on the second column,
      // contributing 1 + 3; the literal array contributes 8, row two
      // contributes 2 + 7, and the strided row replacement contributes 9 + 8.
      {"parameter-condition int array",
       "paramcond_intarray",
       make_data([](DataMap& d) {
         // Column-major, as the JSON reader stores a two-dimensional array.
         d.set_int_array("idx", {1, 2, 3, 5, 7, 5}, {3, 2});
       }),
       {{{0.5}, 323992.0, {647984.0}}, {{-0.5}, -0.5, {1.0}}}},
      // A parameter-dependent region whose live-outs are all zero-width. The
      // dimension table gives the matrices no extent, so the region has
      // nothing to carry out and no branch runs; with an extent the same
      // model compiles the ordinary way. Refusing the empty one as a region
      // that "produces nothing" turned a model's own data into a compile
      // error -- that message is for a region that found no live-out at all.
      {"parameter-condition empty 0",
       "paramcond_empty",
       make_data([](DataMap& d) { d.set_int("n", 0); }),
       {{{0.5}, 0.5, {1.0}}, {{-0.5}, -0.5, {1.0}}}},
      {"parameter-condition empty 2",
       "paramcond_empty",
       make_data([](DataMap& d) { d.set_int("n", 2); }),
       {{{0.5}, 0.5, {1.0}}, {{-0.5}, -0.5, {1.0}}}},
      // A region that assigns nothing outside itself except an integer it
      // folds has nothing to carry out.
      {"region folded flag",
       "region_folded_flag",
       DataMap(),
       {{{0.5}, 0.5, {1.0}}}},
      // Nor does one whose only outer write sits in a loop that runs no
      // times. v keeps its value 1.5 on both arms.
      {"region zero-trip write",
       "region_zero_trip_write",
       DataMap(),
       {{{0.5}, 0.75, {1.5}}, {{-0.5}, -0.75, {1.5}}}},
      // rep_vector inside a region: a run the compiler fills, at an extent it
      // knows. The repeated parameter is the part worth checking -- the
      // gradient is the broadcast's, every element adding into the one cell
      // the value came from -- and the empty extent has to stay empty.
      // 3 * theta from the repeated parameter, 3 * 0.5 from the constant.
      {"parameter-condition rep_vector",
       "paramcond_repvector",
       make_data([](DataMap& d) { d.set_int("n", 3); }),
       {{{0.5}, 3.0, {3.0}}, {{-0.5}, -0.5, {1.0}}}},
      {"parameter-condition rep_vector empty",
       "paramcond_repvector",
       make_data([](DataMap& d) { d.set_int("n", 0); }),
       {{{0.5}, 0.0, {0.0}}}},
      // log1p_exp in a region, on its own opcode. Both the value and the
      // derivative are the expressions stan-math uses, which is what keeps
      // the region's backward, the var replay and the program's OP_LOG1P_EXP
      // agreeing to the bit -- so the expectations here are those same calls
      // rather than decimals.
      {"parameter-condition log1p_exp",
       "paramcond_log1pexp",
       DataMap(),
       {{{0.5}, stan::math::log1p_exp(1.0), {2.0 * stan::math::inv_logit(1.0)}},
        {{-0.5}, stan::math::log1p_exp(-0.5), {stan::math::inv_logit(-0.5)}}}},
      // A runtime-selected break targets the surrounding loop, so the loop and
      // conditional must share one runtime branch. The positive arm exits
      // before the increment; the negative arm executes all three iterations.
      {"parameter-condition break",
       "paramcond_break",
       DataMap(),
       {{{0.4}, 0.0, {0.0}}, {{-0.4}, 3.0 * -0.4, {3.0}}}},
      // The scan that decides whether a data-bounded for loop must share a
      // structured region with a runtime-selected break evaluates data-only
      // conditions under each loop-variable binding. In particular, a
      // zero-trip loop must never inspect idx[ri], and a later iteration can
      // be the first one that contains the runtime break.
      {"zero-trip runtime-break scan",
       "runtime_break_data_loop",
       make_data([](DataMap& d) {
         d.set_int("N", 0);
         d.set_int_array("idx", {});
       }),
       {{{0.4}, 0.0, {0.0}}}},
      {"later runtime break",
       "runtime_break_data_loop",
       make_data([](DataMap& d) {
         d.set_int("N", 2);
         d.set_int_array("idx", {0, 1});
       }),
       {{{0.4}, 0.4, {1.0}}, {{-0.4}, -0.8, {2.0}}}},
      // The same scan forgets m, which a parameter-selected arm assigns, so
      // that a later condition does not read it as constant. Lowering starts
      // over from the integers held before the scan: the first pass folds
      // m = 2, the second reads the value the arm left. 2 + 3 for a positive
      // theta, 2 + 2 otherwise.
      {"integers restored after the control scan",
       "runtime_int_scan_restore",
       make_data([](DataMap& d) { d.set_int("N", 2); }),
       {{{0.5}, 2.5, {5.0}}, {{-0.5}, -2.0, {4.0}}}},
      // The same region written with `~`. Runtime density calls now use the
      // kernel ABI, including its argument-activity mask, so the propto
      // instantiation drops exactly the constants that generated Stan does.
      {"runtime propto",
       "paramcond_tilde",
       make_data([](DataMap& d) { d.set_real("y", 1.75); }),
       {{{0.4}, -0.5 * (1.75 - 0.4) * (1.75 - 0.4), {1.75 - 0.4}},
        {{-0.4}, -0.5 * (1.75 - 0.4) * (1.75 - 0.4), {-(1.75 - 0.4)}}}},
      // A transformed-data real passed to a recursive UDF inside parameter-
      // dependent control flow remains known. A complete pure call is
      // evaluated once by the data interpreter instead of requiring a finite
      // expansion of its recursive call tree, while the surrounding branch
      // remains a runtime branch.
      {"known-real UDF",
       "known_real_udf",
       DataMap(),
       {{{0.25}, -0.5 * 0.25 * 0.25, {-0.25}}},
       1},
      // Forty recursive steps exceed ProgramCompiler's inlining budget but
      // stay within the MIR interpreter's supported call depth. This is the
      // regression boundary: concrete pure recursion must use the latter
      // rather than fail while trying to manufacture a finite register call
      // stack.
      {"deep known-real UDF",
       "known_real_udf_deep",
       DataMap(),
       {{{0.25}, -0.5 * 0.25 * 0.25, {-0.25}}},
       1},
      // target() is a stateful read of the density accumulated at that source
      // point. The first read lowers directly into the program; the reads in
      // the
      // parameter-dependent branch (including one in an inlined _lp UDF)
      // receive the program prefix as a branch input while publishing only
      // their local delta back to the model target.
      {"target-read",
       "target_read",
       DataMap(),
       {{{-2.0}, -2.5, {2.5}}, {{2.0}, 2.0, {-5.0}}},
       1},
      // A higher-order callback inside parameter-dependent control flow uses
      // the same argument binder and UDF inliner as an ordinary call. Serial
      // reduce_sum supplies the complete slice and synthesized bounds while
      // its shared real argument remains differentiable.
      {"reduce_sum",
       "reduce_sum_region",
       DataMap(),
       {{{-2.0}, -2.0, {2.0}}, {{2.0}, 10.0, {10.0}}},
       1},
      // Serial map_rect has statically-shaped jobs, so a runtime-control
      // program expands them into ordinary callback invocations and
      // concatenates their vector results. Shared and per-job parameters
      // retain their adjoints; each real/integer data row is bound to the
      // matching callback call.
      {"map_rect",
       "map_rect_region",
       DataMap(),
       {{{-1.0, 2.0}, 265.5, {1.0, 102.0}}, {{1.0, 2.0}, 533.5, {-1.0, 206.0}}},
       2},
      // Retained higher-order algorithms use the same kernel call
      // adapter as regular functions. Its owned callback specification remains
      // attached to the runtime region and its input activity mask preserves
      // the solver's contract that only theta, not the initial guess, is
      // differentiated.
      {"algebra",
       "algebra_region",
       DataMap(),
       {{{-1.0, 2.0}, -2.5, {1.0, -2.0}}, {{1.0, 2.0}, 5.5, {-1.0, 2.0}}},
       2},
      // Modern algebra solvers, including explicit-control variants, use their
      // runtime-control implementation both as a direct producer and
      // under a parameter-dependent branch.
      {"shared algebra",
       "algebra_shared",
       DataMap(),
       {{{-1.0, 2.0}, 5.5, {1.0, 2.0}}, {{1.0, 2.0}, 13.5, {-1.0, 6.0}}},
       2},
      // Every ODE frontend uses the existing OP_ODE kernel from runtime
      // control. A zero RHS makes all solver answers exact and exposes whether
      // initial state and callback-parameter activity are wired correctly.
      {"ODE",
       "ode_region",
       DataMap(),
       {{{-1.0, 2.0, 3.0}, -7.0, {1.0, -2.0, -3.0}},
        {{1.0, 2.0, 3.0}, 15.0, {-1.0, 9.0, -3.0}}},
       3},
      // Nonuniform coefficients distinguish each matrix lane. Container-valued
      // replication/reversal must preserve the inner axes in both engines;
      // the fixture's generated quantities also join the cross-path suite.
      {"container shapes",
       "container_shapes",
       DataMap{},
       {container_point(-0.25), container_point(0.0), container_point(0.5)}},
      // zeros_*/ones_* constructors: data-sized, so transformed data folds the
      // integer array and identity matrix in the interpreter while the log
      // density broadcasts a ones/zeros vector in the program. The constant
      // terms (s = 0 + N + 0 + N) and the zeros row-vector contribute nothing,
      // so a wrong fill would show up as a nonzero lp or gradient.
      // s = sum(zeros) + sum(ones_row) + zeros_int[0] + trace(I) = 0+3+0+3.
      {"zeros_ones",
       "zeros_ones",
       fixture_json("zeros_ones"),
       {{{0.4, -1.1, 0.7}, (0.4 + -1.1 + 0.7) + 6.0, {1.0, 1.0, 1.0}}},
       3},
      // csr_extract_v / csr_extract_u: the integer companions to
      // csr_extract_w, folded in the interpreter over a row-major sparse view.
      // A = [[10,0,20,0],[0,30,0,0],[0,0,40,50]] has w=[10,20,30,40,50],
      // v=[1,3,2,3,4] (1-indexed column ids), u=[1,3,4,6] (1-indexed row
      // starts, length rows+1). The log density only reads w, so the gradient
      // pins w's order and the constant lp pins the two index arrays.
      // usum = 1+3+4+6 = 14, vsum = 1+3+2+3+4 = 13.
      {"csrextract",
       "csrextract",
       fixture_json("csrextract"),
       {{{0.4, -1.1, 0.7, 0.2, -0.5},
         0.0 + 0.4 * 10 + -1.1 * 20 + 0.7 * 30 + 0.2 * 40 + -0.5 * 50 + 27.0,
         {10, 20, 30, 40, 50}}},
       5},
      // Two dimension-preserving selectors on a matrix form their Cartesian
      // submatrix. Different reordered Multi lists pin column-major gather
      // order, Between/Between covers matrix ranges, and the mixed
      // Multi/Single and Single/Multi forms keep the surviving axis. All route
      // each selected cell's adjoint back to the source matrix.
      {"matrix selectors",
       "matrix_multi_multi",
       make_data(
           [](DataMap& d) {
             d.set_int_array("row_indices", {3, 1});
             d.set_int_array("column_indices", {2, 3});
           }),
       {{mq,
         2.0 * (mq[5] + mq[3] + mq[8] + mq[6]) +
             2.0 * (mq[3] + mq[4] + mq[6] + mq[7]) + 2.0 * (mq[2] + mq[0]) +
             2.0 * (mq[3] + mq[6]),
         {2.0 * 1, 2.0 * 0, 2.0 * 1, 2.0 * 3, 2.0 * 1, 2.0 * 1, 2.0 * 3,
          2.0 * 1, 2.0 * 1}}}},
      // O1 folds a full-span read's All indices away and leaves an Indexed
      // node with no indices, on matrices and vectors alike.
      {"full span read",
       "full_span_read",
       DataMap(),
       {{span_q, span_lp, {1, 1, 1, 1, 1, 1, 2, 2, 2, 2}}}},
      // O1 composes a scalar UDF index through a two-axis gather as a nested
      // Indexed node whose empty outer layer carries UReal. The selected cell
      // is row_indices[1], column_indices[2] = source (3,3).
      {"matrix nested index",
       "matrix_multi_multi_nested",
       make_data([](DataMap& d) {
         d.set_int_array("row_indices", {3, 1});
         d.set_int_array("column_indices", {2, 3});
       }),
       {{mq, 2.0 * mq[8], {0, 0, 0, 0, 0, 0, 0, 0, 2.0}}}},
      // append_array concatenates scalar-element and container-element arrays
      // in outer-array order. O1 also materializes the loop sequence through an
      // unsized integer-array temporary whose first assignment supplies its
      // shape.
      {"append array",
       "unsized_append_loop",
       make_data([](DataMap& d) { d.set_int_array("selected", {2, 4}); }),
       {{append_q,
         10.0 * append_q[0] + 2.0 * append_q[3] + 3.0 * append_q[4],
         {10.0, 0.0, 0.0, 2.0, 3.0, 0.0}}}},
      // DataMap observations are first-index-fast, unlike the program's
      // outer-major array slots. A rank-two append used by constant indexing
      // must preserve the former order. An empty operand also takes its suffix
      // shape from the nonempty side, as stan-math does.
      {"rank-two append",
       "append_regression",
       DataMap::from_json(R"({"a":[[1,2]],"b":[[10,20]]})"),
       {{{0.1, 0.5, -0.7, 1.2}, 6.0, {30.0, 3.0, 3.0, 3.0}}}},
      // The same new MIR forms can occur inside parameter-dependent control.
      // That route is compiled by ProgramCompiler rather than the main
      // lowerer: it needs Cartesian matrix gathers, O1's empty Indexed wrapper,
      // and deferred shape adoption for an unsized loop-sequence temporary.
      {"PR236 island",
       "pr236_island",
       DataMap(),
       {{one_to_nine, 75.0, {5, 0, 0, 2, 0, 2, 2, 0, 4}},
        {pr236_negative, -1.0, {1, 0, 0, 0, 0, 0, 0, 0, 0}}}},
      // The non-O1 producer keeps this UDF call intact. Its data-only integer
      // array formals must retain their compile-time values when
      // ProgramCompiler enters the callee, or the matrix gather cannot resolve
      // rows and columns.
      {"PR236 island UDF",
       "pr236_island_udf",
       DataMap(),
       {{one_to_nine, 26.0, {0, 0, 0, 1, 0, 1, 1, 0, 1}}}},
      // O1 also uses deferred unsized temporaries for an appended integer loop
      // sequence and for arrays of row-vector literals. Both values are built
      // inside the runtime branch, then indexed by the unrolled source loop.
      {"PR236 unsized island",
       "pr236_unsized_island",
       make_data([](DataMap& d) { d.set_int_array("d", {2}); }),
       {{{0.5}, 6.5, {13.0}}, {{-0.5}, 0.0, {0.0}}}},
  };
  for (const ConstantCase& c : cases) {
    const std::string what = c.what;
    stanli::CompiledModel cm = stanli::compile_model(
        slurp(std::string("tests/fixtures/") + c.stem + ".mir"), c.data);
    if (c.n_unconstrained >= 0)
      check(cm.n_unconstrained == c.n_unconstrained, what + " parameter width");
    stanli::Executor ex(std::move(cm.program));
    const size_t n = c.points.front().q.size();
    check(ex.n_params() == static_cast<int64_t>(n), what + " parameter count");
    std::vector<double> grad(n, 0.0);
    for (size_t p = 0; p < c.points.size(); ++p) {
      const ConstantPoint& point = c.points[p];
      const std::string at = what + " point " + std::to_string(p);
      std::copy(point.q.begin(), point.q.end(), ex.params_data());
      std::fill(grad.begin(), grad.end(),
                std::numeric_limits<double>::quiet_NaN());
      const double lp = ex.gradient(grad.data());
      if (std::isnan(point.lp))
        check(std::isnan(lp), at + " lp is NaN");
      else
        expect_eq(at + " lp", lp, point.lp);
      for (size_t i = 0; i < point.grad.size(); ++i)
        expect_eq(at + " grad " + std::to_string(i), grad[i], point.grad[i]);
    }
  }
}

template <bool Propto, class Outcome, class Arg>
static double categorical_density(const std::string& fn, const Outcome& y,
                                  const Arg& arg) {
  return fn == "categorical_lpmf"
             ? stan::math::categorical_lpmf<Propto>(y, arg)
             : stan::math::categorical_logit_lpmf<Propto>(y, arg);
}

static std::vector<double> categorical_arg(const std::string& fn) {
  return fn == "categorical_lpmf" ? std::vector<double>{0.2, 0.3, 0.5}
                                  : std::vector<double>{-1.0, 0.0, 1.0};
}

static stanli::DataMap categorical_arg_data(const std::string& fn,
                                            int outcome) {
  stanli::DataMap d;
  d.set_int("outcome", outcome);
  d.set_real_array("arg", categorical_arg(fn));
  return d;
}

static Eigen::Map<const Eigen::VectorXd> eigen_view(
    const std::vector<double>& v) {
  return Eigen::Map<const Eigen::VectorXd>(v.data(), (Eigen::Index)v.size());
}

// lp and the one gradient of a single-parameter model at theta = 0.75.
static std::pair<double, double> anchor_gradient(const std::string& mir,
                                                 const stanli::DataMap& d) {
  stanli::CompiledModel cm = stanli::compile_model(mir, d);
  stanli::Executor ex(std::move(cm.program));
  ex.params_data()[0] = 0.75;
  double grad = 0.0;
  const double lp = ex.gradient(&grad);
  return {lp, grad};
}

// A transformed-data while loop bounded by data, with a transformed-data RNG
// draw shared with generated quantities. Lowering prepares the data once and
// keeps the RNG metadata for every loop length, including one far beyond
// any unrolling budget.
static void test_bounded_specialization() {
  using namespace stanli;
  const auto mir = slurp("tests/fixtures/bounded_control.mir");
  for (int mode : {0, 1})
    for (int n : {0, 1, 40, 20000}) {
      std::ostringstream json;
      json << "{\"N\":" << n << ",\"mode\":" << mode << ",\"counts\":[";
      for (int i = 0; i < n; ++i) {
        if (i) json << ',';
        json << i % 5;
      }
      json << "]}";
      const auto data = DataMap::from_json(json.str());
      const std::string at =
          " mode=" + std::to_string(mode) + " N=" + std::to_string(n);
      stanli_test::StdoutCapture output;
      CompiledModel cm = compile_model(mir, data, 713);
      const auto text = output.finish();
      check(text == "prepared once\n",
            "bounded control prepares data once" + at);
      check(cm.transformed_data_draws,
            "bounded control retains TD RNG metadata" + at);
      check(static_cast<bool>(cm.write_array),
            "bounded control keeps write_array" + at);
    }
}

// A parameter-dependent branch in a UDF called per observation.
static void test_udf_tail_branch() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_tail_branch.json"));
  const std::string mir = slurp("tests/fixtures/udf_tail_branch.mir");
  CompiledModel cm = compile_model(mir, data);
  const std::vector<double>& y = data.at("y").r;
  for (const double mu0 : {0.3, -1.5}) {
    stan::math::var mu = mu0;
    stan::math::var lp = 0;
    for (const double yn : y) {
      const stan::math::var x = yn - mu;
      if (x < -25)
        lp += -0.5 * stan::math::square(x) - stan::math::log(-x) -
              0.9189385332046727;
      else
        lp += stan::math::log(0.5 * stan::math::erfc(-x * 0.7071067811865476));
    }
    lp.grad();
    const std::string at = " at mu=" + std::to_string(mu0);
    Executor ex(cm.program);
    ex.params_data()[0] = mu0;
    double grad = 0;
    expect_ulp("udf tail branch lp" + at, ex.gradient(&grad), lp.val());
    expect_ulp("udf tail branch grad" + at, grad, mu.adj(), 10);
    stan::math::recover_memory();
  }
}

// A parameter-dependent branch per observation that reads one element of
// each of several transformed vectors.
static void test_udf_packed_branch() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_packed_branch.json"));
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/udf_packed_branch.mir"), data);
  const std::vector<double>& y = data.at("y").r;
  const double a0 = 0.3, b0 = -0.4;
  stan::math::var a = a0, b = b0, lp = 0;
  for (const double yn : y) {
    const stan::math::var m1 = a + yn * 0.5, m2 = b * yn, m3 = a * b + yn,
                          m4 = a - yn, m5 = stan::math::exp(b) + yn * yn,
                          m6 = a + b * yn;
    if (yn - m1 < 0)
      lp += -stan::math::square(yn - m2) - m3;
    else
      lp += -stan::math::square(yn - m4) * m5 + m6;
  }
  Executor ex(cm.program);
  ex.params_data()[0] = a0;
  ex.params_data()[1] = b0;
  double grad[2] = {};
  expect_ulp("udf packed branch lp", ex.gradient(grad), lp.val());
  lp.grad();
  // The gradient sums 64 terms per parameter. A 60-digit mpmath evaluation at
  // (a0, b0) gives 351.17603325812319 and 50.908421919336608; Stan Math's
  // uncompensated var loop is 14.8 and 9.4 ULP from those values, whereas M5
  // elementwise fusion into the compensated block loop hits 0.17 and 2.5 ULP
  // from exact truth.
  expect_ulp("udf packed branch grad a", grad[0], 351.17603325812319, 3);
  expect_ulp("udf packed branch grad b", grad[1], 50.908421919336608, 3);
  stan::math::recover_memory();
}

// A runtime integer chosen by a parameter comparison indexes a parameter
// vector inside a parameter-dependent branch. The program reads it with a
// run-time Extract and still has a reverse sweep.
static void test_region_dynamic_index() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/dynindex_region.json"));
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/dynindex_region.mir"), data);
  check(testutil::count_dynamic_indexing(cm.program) > 0,
        "dynamic index lowers through a run-time Extract");
  check(cm.program.program->ad.bwd_fn != ir::kNone ||
            cm.program.program->ad.fwdbwd_fn != ir::kNone,
        "dynamic index program gets a reverse sweep");
  const std::vector<double>& y = data.at("y").r;
  const double points[][4] = {{0.4, -0.2, 0.7, 0.6},
                              {-0.3, 0.8, 0.1, -0.5},
                              {0.2, 0.9, -0.6, 0.3},
                              {-0.7, -0.4, 0.5, -0.2}};
  for (const auto& point : points) {
    stan::math::var th[3] = {point[0], point[1], point[2]};
    stan::math::var g = point[3], lp = 0;
    for (const double yn : y) {
      if (g * yn > 0) {
        const int k = (th[0] > th[1]) + 1;
        lp += stan::math::normal_lpdf(yn, th[k - 1], 1.0);
      } else {
        const int k = (th[1] > th[2]) + 2;
        lp += stan::math::normal_lpdf(yn, th[k - 1], 2.0);
      }
    }
    lp += -0.5 * (stan::math::square(th[0]) + stan::math::square(th[1]) +
                  stan::math::square(th[2])) -
          0.5 * stan::math::square(g);
    lp.grad();
    Executor ex(cm.program);
    for (int k = 0; k < 4; ++k) ex.params_data()[k] = point[k];
    double grad[4] = {};
    const std::string at = " at th1=" + std::to_string(point[0]);
    expect_ulp("dynamic index region lp" + at, ex.gradient(grad), lp.val());
    for (int k = 0; k < 3; ++k)
      expect_ulp("dynamic index region grad" + at, grad[k], th[k].adj(), 10);
    expect_ulp("dynamic index region grad g" + at, grad[3], g.adj(), 10);
    stan::math::recover_memory();
  }
}

// A transformed parameter fixed at a constant selects a branch inside a
// parameter-dependent branch. Lowering folds the condition.
static void test_udf_constant_branch() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_constant_branch.json"));
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/udf_constant_branch.mir"), data);
  const std::vector<double>& y = data.at("y").r;
  const double mu0 = 0.2;
  stan::math::var mu = mu0, lp = 0;
  for (const double yn : y)
    lp +=
        yn - mu < 0 ? -stan::math::square(yn - mu) : -stan::math::fabs(yn - mu);
  lp.grad();
  Executor ex(cm.program);
  ex.params_data()[0] = mu0;
  double grad = 0;
  expect_ulp("udf constant branch lp", ex.gradient(&grad), lp.val());
  expect_ulp("udf constant branch grad", grad, mu.adj(), 10);
  stan::math::recover_memory();
}

// Guard clauses that return under a parameter-dependent condition, in a
// function stanc did not inline.
static void test_udf_guard_returns() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_guard_returns.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_guard_returns.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("udf guard returns compile: ") + error.what());
    return;
  }
  const std::vector<double>& y = data.at("y").r;
  const double u[2] = {0.1, -0.3};
  stan::math::var mu_free = u[0], sigma_free = u[1];
  stan::math::var mu = stan::math::exp(mu_free),
                  sigma = stan::math::exp(sigma_free);
  stan::math::var lp = mu_free + sigma_free;
  for (const double yn : y) {
    const stan::math::var t = yn - mu;
    lp += t <= 0 ? stan::math::var(std::log(0.1))
                 : stan::math::normal_lpdf(t, 0, sigma);
  }
  lp.grad();
  Executor ex(cm.program);
  ex.params_data()[0] = u[0];
  ex.params_data()[1] = u[1];
  double grad[2] = {};
  expect_ulp("udf guard returns lp", ex.gradient(grad), lp.val(), 10);
  expect_ulp("udf guard returns grad mu", grad[0], mu_free.adj(), 10);
  expect_ulp("udf guard returns grad sigma", grad[1], sigma_free.adj(), 10);
  stan::math::recover_memory();
}

// A user function that stanc did not inline sizes a local and bounds a range
// index from the shape of a parameter argument.
static void test_udf_call_int_size() {
  using namespace stanli;
  CompiledModel cm;
  try {
    cm = compile_model(
        slurp("tests/fixtures/udf_call_int_size.mir"),
        DataMap::from_json(slurp("tests/fixtures/udf_call_int_size.json")));
  } catch (const std::exception& error) {
    check(false, std::string("udf call int size compile: ") + error.what());
    return;
  }
  const double u[5] = {0.3, -1.2, 0.7, 2.0, -0.4};
  Eigen::Matrix<stan::math::var, -1, 1> mu(5);
  for (int i = 0; i < 5; ++i) mu(i) = u[i];
  stan::math::var lp = stan::math::normal_lpdf(mu.head(2), 0, 1);
  lp.grad();
  Executor ex(cm.program);
  for (int i = 0; i < 5; ++i) ex.params_data()[i] = u[i];
  double grad[5] = {};
  expect_ulp("udf call int size lp", ex.gradient(grad), lp.val(), 10);
  for (int i = 0; i < 5; ++i)
    expect_ulp("udf call int size grad " + std::to_string(i), grad[i],
               mu(i).adj(), 10);
  stan::math::recover_memory();
}

// An element of an integer array that a user function returns, selected by
// two indexes.
static void test_udf_call_int_index() {
  using namespace stanli;
  CompiledModel cm;
  try {
    cm = compile_model(
        slurp("tests/fixtures/udf_call_int_index.mir"),
        DataMap::from_json(slurp("tests/fixtures/udf_call_int_index.json")));
  } catch (const std::exception& error) {
    check(false, std::string("udf call int index compile: ") + error.what());
    return;
  }
  stan::math::var q = 0.4;
  stan::math::var lp = stan::math::normal_lpdf(q, 8, 1);
  lp.grad();
  Executor ex(cm.program);
  ex.params_data()[0] = 0.4;
  double grad = 0;
  expect_ulp("udf call int index lp", ex.gradient(&grad), lp.val(), 10);
  expect_ulp("udf call int index grad", grad, q.adj(), 10);
  stan::math::recover_memory();
}

// The ops that a program's entry function reaches, in order, as their kind
// and, for a kernel call, its opcode. Constants are left out.
static std::vector<int> op_sequence(const stanli::ModelProgram& mp) {
  using namespace stanli;
  std::vector<int> out;
  const ir::Module* m = mp.program ? mp.program->module.get() : nullptr;
  for (const ir::Op& op : testutil::direct_ops(mp)) {
    if (op.kind == ir::OpKind::Const) continue;
    out.push_back((int)op.kind);
    if (m && (op.kind == ir::OpKind::CallKernel || op.kind == ir::OpKind::Rng))
      out.push_back(1000 + (int)m->sites[op.aux].opcode);
  }
  return out;
}

// A call that stanc kept, with data bound to a formal that has no `data`
// qualifier, lowers to the same ops as the same body written in the model.
// The index case reads the data matrix inside the function, and its program
// is identical to the inlined one; the branch case tests a real formal bound
// to data.
static void test_call_matches_inlined(const std::string& name,
                                      bool same_program_expected) {
  using namespace stanli;
  const std::string base = "tests/fixtures/" + name;
  const DataMap data = DataMap::from_json(slurp(base + "_o0.json"));
  CompiledModel call, inlined;
  try {
    call = compile_model(slurp(base + "_o0.mir"), data);
    inlined = compile_model(slurp(base + "_inline_o0.mir"), data);
  } catch (const std::exception& error) {
    check(false, name + " compile: " + error.what());
    return;
  }
  const std::vector<int> call_ops = op_sequence(call.program);
  const std::vector<int> inlined_ops = op_sequence(inlined.program);
  check(call_ops == inlined_ops, name + ": call and inlined ops match (" +
                                     std::to_string(call_ops.size()) + " vs " +
                                     std::to_string(inlined_ops.size()) + ")");
  if (same_program_expected)
    check(same_program(call, inlined),
          name + ": call and inlined programs match");
  for (double q : {0.4, -1.3}) {
    double lp[2];
    std::vector<double> grad[2];
    CompiledModel* models[2] = {&call, &inlined};
    for (int k = 0; k < 2; ++k) {
      Executor ex(models[k]->program);
      grad[k].resize(ex.n_params());
      for (int64_t i = 0; i < ex.n_params(); ++i)
        ex.params_data()[i] = q * (1 + 0.5 * i);
      lp[k] = ex.gradient(grad[k].data());
    }
    expect_ulp(name + " lp", lp[0], lp[1], 0);
    check(grad[0].size() == grad[1].size(), name + " parameter count");
    for (size_t i = 0; i < grad[0].size() && i < grad[1].size(); ++i)
      expect_ulp(name + " grad", grad[0][i], grad[1][i], 0);
  }
}

// The interpreter and generated code give the same bits on one prepared
// program (P3), each engine pinned: a loop whose body branches on data and
// adds to the target, kept as a call or inlined.
static void test_engines_match_on_fixture(const std::string& name) {
  using namespace stanli;
  const std::string base = "tests/fixtures/" + name;
  const DataMap data = DataMap::from_json(slurp(base + "_o0.json"));
  for (const std::string mir : {base + "_o0.mir", base + "_inline_o0.mir"}) {
    for (double q : {0.4, -1.3}) {
      double lp[2];
      std::vector<double> grad[2];
      for (int jit = 0; jit < 2; ++jit) {
        if (jit) {
          test_unsetenv("STANLI_DISABLE_JIT");
          test_setenv("STANLI_JIT_FORCE", "1");
          test_setenv("STANLI_JIT_SYNC", "1");
        } else {
          test_setenv("STANLI_DISABLE_JIT", "1");
        }
        CompiledModel cm = compile_model(slurp(mir), data);
        Executor ex(cm.program);
        grad[jit].resize(ex.n_params());
        for (int64_t i = 0; i < ex.n_params(); ++i)
          ex.params_data()[i] = q * (1 + 0.5 * i);
        lp[jit] = ex.gradient(grad[jit].data());
        test_unsetenv("STANLI_DISABLE_JIT");
        test_unsetenv("STANLI_JIT_FORCE");
        test_unsetenv("STANLI_JIT_SYNC");
      }
      expect_ulp(mir + " engines lp", lp[1], lp[0], 0);
      for (size_t i = 0; i < grad[0].size() && i < grad[1].size(); ++i)
        expect_ulp(mir + " engines grad", grad[1][i], grad[0][i], 0);
    }
  }
}

// The same for generated quantities: write_array lowers a kept call's body
// as it lowers the body inlined, for a branch on a parameter inside the
// function and for a loop sized from the argument.
static void test_write_array_call_matches_inlined(const std::string& name) {
  using namespace stanli;
  const std::string base = "tests/fixtures/" + name;
  const DataMap data = DataMap::from_json(slurp(base + "_o0.json"));
  const std::string call_mir = slurp(base + "_o0.mir");
  const std::string inlined_mir = slurp(base + "_inline_o0.mir");
  CompiledModel call, inlined;
  try {
    call = compile_model(call_mir, data);
    inlined = compile_model(inlined_mir, data);
  } catch (const std::exception& error) {
    check(false, name + " compile: " + error.what());
    return;
  }
  if (!call.write_array || !inlined.write_array) {
    check(false, name + ": both forms have a write_array program");
    return;
  }
  const std::vector<int> call_ops = op_sequence(call.write_array->program);
  const std::vector<int> inlined_ops =
      op_sequence(inlined.write_array->program);
  check(call_ops == inlined_ops,
        name + ": call and inlined write_array ops match (" +
            std::to_string(call_ops.size()) + " vs " +
            std::to_string(inlined_ops.size()) + ")");
  for (double q : {0.4, -1.3}) {
    const std::vector<double> params{q, 0.5 * q, 1.5 * q};
    const auto a = write_array_row(call_mir, data, params);
    const auto b = write_array_row(inlined_mir, data, params);
    check(!a.empty() && a.size() == b.size(), name + " write_array row size");
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
      expect_ulp(name + " write_array", a[i], b[i], 0);
  }
}

// User functions stanc did not inline, under `~`. CmdStan instantiates an
// `_lp` function and an `_lupdf` call with the caller's propto__, and the
// body with the actual argument types, so the data-bound sigma is a double
// there and propto drops its log. The explicit `_lpdf` call is normalized.
static void test_udf_lp_propto() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_lp_propto.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_lp_propto.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("udf lp propto compile: ") + error.what());
    return;
  }
  const double s = data.at("s").r[0];
  const double q = 0.7;
  stan::math::var tau = q;
  stan::math::var lp = stan::math::normal_lpdf<true>(tau, 0, s) +
                       stan::math::normal_lpdf<true>(tau, 1, s) +
                       stan::math::normal_lpdf(tau, 1, s);
  lp.grad();
  Executor ex(cm.program);
  ex.params_data()[0] = q;
  double grad = 0;
  expect_ulp("udf lp propto lp", ex.gradient(&grad), lp.val(), 10);
  expect_ulp("udf lp propto grad", grad, tau.adj(), 10);
  stan::math::recover_memory();
}

// Each `target += lp` adds lp, so a local added twice counts twice, also in
// a loop.
static void test_repeated_target_terms() {
  using namespace stanli;
  using stan::math::var;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/repeated_target_terms.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/repeated_target_terms.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("repeated target terms compile: ") + error.what());
    return;
  }
  const std::vector<double>& y = data.at("y").r;
  const double q[2] = {0.3, -0.2};
  var mu = q[0], tau = q[1];
  var lp = 0;
  for (double yn : y) {
    lp += 2 * stan::math::normal_lpdf(yn, mu, 1) +
          3 * stan::math::normal_lpdf(yn, tau, 1);
  }
  Eigen::Map<const Eigen::VectorXd> yv(y.data(), (Eigen::Index)y.size());
  lp += 2 * stan::math::normal_lpdf(yv, tau, 2);
  lp.grad();
  Executor ex(cm.program);
  ex.params_data()[0] = q[0];
  ex.params_data()[1] = q[1];
  double grad[2] = {0, 0};
  expect_ulp("repeated target terms lp", ex.gradient(grad), lp.val(), 16);
  expect_ulp("repeated target terms d/mu", grad[0], mu.adj(), 16);
  expect_ulp("repeated target terms d/tau", grad[1], tau.adj(), 16);
  stan::math::recover_memory();
}

// Each block copies a container, writes the copy and then writes the
// original in place. The copy keeps the element that the original held when
// it was copied: w = [y1, x, 1], b = [y2, 1, 2], u = [0, y3, x, 0],
// m2 = [y4, x; 0, 1] and r2 = [y5, x, 1], while each original ends as
// [z, x, 0...]. That puts x in 9 of the 33 elements and z in 5, and the
// constants 1, 1, 2, 1, 1 in the others.
static void test_inplace_copy_then_store() {
  using namespace stanli;
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/inplace_copy_then_store.mir"),
                       DataMap{});
  } catch (const std::exception& error) {
    check(false, std::string("inplace copy compile: ") + error.what());
    return;
  }
  const double q[7] = {0.3, 0.5, -0.7, 1.1, -1.3, 0.9, -0.4};
  const double x = q[0], z = q[6];
  double squares = 9 * x * x + 5 * z * z + 1 + 1 + 4 + 1 + 1;
  for (int i = 1; i <= 5; ++i) squares += q[i] * q[i];
  const double want_lp =
      -33 * 0.5 * std::log(2 * stan::math::pi()) - 0.5 * squares;
  double want_grad[7] = {-9 * x, 0, 0, 0, 0, 0, -5 * z};
  for (int i = 1; i <= 5; ++i) want_grad[i] = -q[i];
  Executor ex(cm.program);
  for (int i = 0; i < 7; ++i) ex.params_data()[i] = q[i];
  double grad[7] = {};
  expect_ulp("inplace copy lp", ex.gradient(grad), want_lp, 4);
  const char* names[7] = {"x", "y1", "y2", "y3", "y4", "y5", "z"};
  for (int i = 0; i < 7; ++i)
    expect_ulp(std::string("inplace copy d/") + names[i], grad[i], want_grad[i],
               2);
}

// An `_lpdf` call keeps the constants of the `_lupdf` calls in its body.
// Lowering folds a call with data arguments in the MIR interpreter, which
// has to use the call's normalization as the program does. The branch in
// shifted_lpdf makes lowering record the folded value for constant folding
// to reuse. outer_lpdf runs in a region on a parameter, whose compiler asks
// the lowering for the value of the data-only call inside it.
static void test_udf_lpdf_folded_normalized() {
  using namespace stanli;
  const std::string mir =
      slurp("tests/fixtures/udf_lpdf_folded_normalized.mir");
  const DataMap data = DataMap::from_json("{}");
  CompiledModel cm;
  try {
    cm = compile_model(mir, data);
  } catch (const std::exception& error) {
    check(false, std::string("udf lpdf folded compile: ") + error.what());
    return;
  }
  const double q = 0.1;
  const double t = stan::math::normal_lpdf(0.25, 0.5, 0.5);
  stan::math::var p = q;
  stan::math::var lp = 2 * t + stan::math::normal_lpdf(p, 0.5, 0.5);
  lp.grad();
  Executor ex(cm.program);
  ex.params_data()[0] = q;
  double grad = 0;
  expect_ulp("udf lpdf folded lp", ex.gradient(&grad), lp.val(), 10);
  expect_ulp("udf lpdf folded grad", grad, p.adj(), 10);
  stan::math::recover_memory();

  const std::vector<double> want = {q, t, t,
                                    stan::math::normal_lpdf(0.75, 0.5, 0.5)};
  const std::vector<double> row = write_array_row(mir, data, {q});
  check(row.size() == want.size(), "udf lpdf folded write_array");
  for (size_t i = 0; i < row.size() && i < want.size(); ++i)
    expect_ulp("udf lpdf folded write_array " + std::to_string(i), row[i],
               want[i], 10);
}

// The pinned stanc before 4b8c5f4c0 typed the cdf calls that it writes for
// `T[1, ]` with the type of the int bound, so a user cdf that stanc did not
// inline looked like an int and its real result was truncated.
// udf_truncate_forms expects stanli's O1
// answers and, for form 0, CmdStan's recorded answers for stanc3's
// user-distro-truncate.stan. udf_truncate_shapes expects the same density
// written with Stan Math.
static void test_udf_truncate() {
  using namespace stanli;
  const double u[] = {-0.04, -0.02, 0.0, 0.02, 0.04, -0.04, -0.02};
  const double inf = std::numeric_limits<double>::infinity();
  const double expected_forms[][3] = {
      {inf, -23.810511851378845, 23.840042659841107},
      {-8.8608317549462381, -5.9376299625247633, 5.9600106649602766},
      {-7.1808317549462375, -5.9376299625247633, 5.9600106649602766},
      {inf, -5.9376299625247633, 5.9600106649602766}};
  for (int form = 0; form < 4; ++form) {
    const std::string name = "udf truncate form " + std::to_string(form);
    CompiledModel cm;
    try {
      cm = compile_model(
          slurp("tests/fixtures/udf_truncate_forms.mir"),
          DataMap::from_json("{\"form\": " + std::to_string(form) + "}"));
    } catch (const std::exception& error) {
      check(false, name + " compile: " + error.what());
      continue;
    }
    Executor ex(cm.program);
    std::copy_n(u, 2, ex.params_data());
    double grad[2] = {};
    expect_ulp(name + " lp", ex.gradient(grad), expected_forms[form][0], 10);
    expect_ulp(name + " grad y", grad[0], expected_forms[form][1], 10);
    expect_ulp(name + " grad mu", grad[1], expected_forms[form][2], 10);
  }

  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_truncate_shapes.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_truncate_shapes.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("udf truncate shapes compile: ") + error.what());
    return;
  }
  using stan::math::log_diff_exp;
  using stan::math::square;
  using stan::math::var;
  std::vector<var> x(u, u + 7);
  var lp = 0;
  const var y = stan::math::lub_constrain(x[0], 1, 5, lp);
  const var mu = x[1];
  const var z[] = {stan::math::lub_constrain(x[2], 1, 5, lp),
                   stan::math::lub_constrain(x[3], 1, 5, lp)};
  const var nu[] = {x[4], x[5]};
  const var lam = stan::math::lb_constrain(x[6], 0, lp);
  const auto lcdf = [](double y, const var& mu) { return -1.7 / y - 0.1 * mu; };
  const auto between = [&](const var& mu) {
    return log_diff_exp(lcdf(5, mu), lcdf(1, mu));
  };
  lp += -square(y - mu) + 0.02 + 0.1 * mu;     // T[1, ]
  lp += -square(y - mu) + 1.7 / 5 + 0.1 * mu;  // T[, 5]
  lp += -square(y - mu) - between(mu);         // T[1, 5]
  lp += -square(y - mu) + 0.02 + 0.1 * mu;     // T[L, ]
  lp += -square(z[0] - mu) - square(z[1] - mu) - 2 * between(mu);
  lp +=
      -square(y - nu[0]) - square(y - nu[1]) - between(nu[0]) - between(nu[1]);
  lp += 3 * stan::math::log(lam) - lam -
        log_diff_exp(-1.5 / 9 - 0.1 * lam, -1.5 - 0.1 * lam);
  lp.grad();
  Executor ex(cm.program);
  std::copy_n(u, 7, ex.params_data());
  double grad[7] = {};
  expect_ulp("udf truncate shapes lp", ex.gradient(grad), lp.val(), 10);
  for (int i = 0; i < 7; ++i)
    expect_ulp("udf truncate shapes grad " + std::to_string(i), grad[i],
               x[i].adj(), 10);
  stan::math::recover_memory();
}

// stanc's O1 inliner substitutes the data actual for each formal, but an
// indexed formal such as `s[i]` keeps the AutoDiffable adlevel it had in the
// function body. CmdStan's types come from the actuals, so the data scales
// drop their log under `~`; the local `wide` is a var because x is, and
// keeps its log. tail_lp runs inside a parameter-dependent branch.
static void test_udf_lp_inlined_propto() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_lp_inlined_propto.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_lp_inlined_propto.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("udf lp inlined compile: ") + error.what());
    return;
  }
  const std::vector<double>& m = data.at("m").r;
  const std::vector<double>& s = data.at("s").r;
  for (const std::vector<double>& q :
       {std::vector<double>{0.1, 0.0, -0.1}, {-0.4, 0.3, 0.2}}) {
    std::vector<stan::math::var> p(q.begin(), q.end());
    stan::math::var lp = 0;
    for (int i = 0; i < 2; ++i) {
      lp += stan::math::normal_lpdf<true>(p[i + 1], m[i], s[i]);
      lp += stan::math::normal_lpdf<true>(p[i + 1], m[i] + 1,
                                          stan::math::var(2 * s[i]));
    }
    if (q[0] > 0) lp += stan::math::normal_lpdf<true>(p[0], 0, s[1]);
    lp.grad();
    Executor ex(cm.program);
    std::copy(q.begin(), q.end(), ex.params_data());
    double grad[3] = {};
    const std::string at = q[0] > 0 ? " (branch taken)" : "";
    expect_ulp("udf lp inlined lp" + at, ex.gradient(grad), lp.val(), 10);
    for (int i = 0; i < 3; ++i)
      expect_ulp("udf lp inlined grad " + std::to_string(i) + at, grad[i],
                 p[i].adj(), 10);
    stan::math::recover_memory();
  }
}

// User functions inside parameter-dependent branches, which the region
// compiler inlines from O0 MIR. CmdStan instantiates each body with the
// actual argument types: data scales drop their log, `wide` is a var only
// when x is, so scaled_lp(0.25, s) adds nothing, and the normalized
// shifted_lpdf call keeps every term of its normal_lupdf. guarded_lp holds
// its branch inside the function, and centered_lp returns early above 1.
static void test_udf_lp_branch_propto() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_lp_branch_propto.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_lp_branch_propto.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("udf lp branch compile: ") + error.what());
    return;
  }
  const double s = data.at("s").r[0];
  for (double q : {0.1, 1.5, -0.3}) {
    stan::math::var tau = q;
    stan::math::var lp = 0;
    if (q > 0) {
      lp += stan::math::normal_lpdf<true>(tau, -0.5, s);
      lp += stan::math::normal_lpdf<true>(tau, 0, s);
      lp += stan::math::normal_lpdf<true>(tau, 1, stan::math::var(2 * s));
      if (q <= 1) lp += stan::math::normal_lpdf<true>(tau, 0.5, s);
      lp += stan::math::normal_lpdf(tau, 1, s);
      lp += stan::math::normal_lpdf<true>(tau, 2, s);
    }
    lp.grad();
    Executor ex(cm.program);
    ex.params_data()[0] = q;
    double grad = 0;
    const std::string at = " at " + std::to_string(q);
    expect_ulp("udf lp branch lp" + at, ex.gradient(&grad), lp.val(), 10);
    expect_ulp("udf lp branch grad" + at, grad, tau.adj(), 10);
    stan::math::recover_memory();
  }
}

// An `_lp` call adds to the target wherever it sits: in a branch condition,
// or as a statement in a branch whose only other effect is an assignment.
// Inside a parameter-dependent region neither is a `target +=` statement of
// the region itself.
static void test_udf_lp_condition() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_lp_condition.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_lp_condition.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("udf lp condition compile: ") + error.what());
    return;
  }
  for (double q : {0.1, 0.5, 1.5}) {
    stan::math::var p = q;
    stan::math::var lp = -0.5 * stan::math::square(p);
    const double x1 = q < 0.2 ? 1 : 0;
    const double x2 = q < 1 ? 2 : x1;
    lp += x1;
    if (q < 1) lp += p;
    lp += x2;
    lp.grad();
    Executor ex(cm.program);
    ex.params_data()[0] = q;
    double grad = 0;
    const std::string at = " at " + std::to_string(q);
    expect_ulp("udf lp condition lp" + at, ex.gradient(&grad), lp.val(), 2);
    expect_ulp("udf lp condition grad" + at, grad, p.adj(), 2);
    stan::math::recover_memory();
  }
}

// An `_lp` call as the whole condition of an empty branch, and as a loop
// bound: the region has nothing to produce except the target increments.
static void test_udf_lp_bound() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_lp_bound.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_lp_bound.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("udf lp bound compile: ") + error.what());
    return;
  }
  for (double q : {0.1, -1.5}) {
    Executor ex(cm.program);
    ex.params_data()[0] = q;
    double grad = 0;
    const std::string at = " at " + std::to_string(q);
    expect_ulp("udf lp bound lp" + at, ex.gradient(&grad), 2 * q, 0);
    expect_ulp("udf lp bound grad" + at, grad, 2.0, 0);
  }
}

// A structured candidate refused inside a branch of an inlined function.
// Lowering catches the refusal, so the branch node the candidate was
// filling must not stay the current one after it is gone.
static void test_structured_refused_branch() {
  using namespace stanli;
  const DataMap data = DataMap::from_json(
      slurp("tests/fixtures/structured_refused_branch.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/structured_refused_branch.mir"),
                       data);
  } catch (const std::exception& error) {
    check(false,
          std::string("structured refused branch compile: ") + error.what());
    return;
  }
  Executor ex(cm.program);
  ex.params_data()[0] = 0.1;
  double grad = 1;
  expect_ulp("structured refused branch lp", ex.gradient(&grad), 0.0, 0);
  expect_ulp("structured refused branch grad", grad, 0.0, 0);
}

// `if (a > 1) return;` at the end of a void function inlined into a
// parameter-dependent branch. The branch's skip lands where the next
// statement, `target += p`, begins.
static void test_udf_void_return_in_branch() {
  using namespace stanli;
  const DataMap data = DataMap::from_json(
      slurp("tests/fixtures/udf_void_return_in_branch.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_void_return_in_branch.mir"),
                       data);
  } catch (const std::exception& error) {
    check(false,
          std::string("udf void return in branch compile: ") + error.what());
    return;
  }
  for (double q : {0.1, 1.5, -0.5}) {
    Executor ex(cm.program);
    ex.params_data()[0] = q;
    double grad = 0;
    const std::string at = " at " + std::to_string(q);
    const bool taken = q >= -0.3;
    expect_ulp("udf void return in branch lp" + at, ex.gradient(&grad),
               taken ? q : 0.0, 0);
    expect_ulp("udf void return in branch grad" + at, grad, taken ? 1.0 : 0.0,
               0);
  }
}

// Kernels whose constant terms depend on the caller's propto and the
// actual argument types, inside a parameter-dependent branch. reduce_sum with
// an `_lpdf` partial is normalized and with `_lupdf` drops the data scale's
// log; a wiener density with only data arguments adds nothing under propto,
// and with the parameter-dependent outcome it keeps every term.
static void test_udf_branch_kernels() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_branch_kernels.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_branch_kernels.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("udf branch kernels compile: ") + error.what());
    return;
  }
  const double s = data.at("s").r[0];
  for (const std::vector<double>& q :
       {std::vector<double>{0.1, 0.0, -0.1}, {-0.4, 0.3, 0.2}}) {
    std::vector<stan::math::var> p(q.begin(), q.end());
    const std::vector<stan::math::var> y{p[1], p[2]};
    stan::math::var lp = stan::math::normal_lpdf<true>(p[0], 0, 1);
    if (q[0] > 0) {
      lp += stan::math::normal_lpdf(y, p[0], s);
      lp += stan::math::normal_lpdf<true>(y, p[0], s);
      lp += stan::math::wiener_lpdf<true>(1.0, 2.0, 0.3, 0.5, 0.2);
      lp += stan::math::wiener_lpdf<true>(1 + stan::math::exp(p[0]), 2.0, 0.3,
                                          0.5, 0.2);
    }
    lp.grad();
    Executor ex(cm.program);
    std::copy(q.begin(), q.end(), ex.params_data());
    double grad[3] = {};
    const std::string at = q[0] > 0 ? " (branch taken)" : "";
    expect_ulp("udf branch kernels lp" + at, ex.gradient(grad), lp.val(), 10);
    for (int i = 0; i < 3; ++i)
      expect_ulp("udf branch kernels grad " + std::to_string(i) + at, grad[i],
                 p[i].adj(), 10);
    stan::math::recover_memory();
  }
}

// stanc's O1 inliner, given a call whose non-integer actuals are all data,
// declares the return value and locals as CmdStan's doubles. `~` then drops
// their logs as CmdStan does at O0: widen(s), shifted_lp(0.25, s) and
// scaled_lp(0.25, s) add only what normal_lpdf<true> of doubles does, while
// scaled_lp(tau, s) keeps `wide` a var.
static void test_udf_data_call_o1() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_data_call_o1.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_data_call_o1.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("udf data call o1 compile: ") + error.what());
    return;
  }
  const double s = data.at("s").r[0];
  for (double q : {0.1, -0.3}) {
    stan::math::var tau = q;
    stan::math::var lp = stan::math::normal_lpdf<true>(tau, 0, 2 * s);
    lp += stan::math::normal_lpdf<true>(0.25, 1, 2 * s);
    if (q > 0) {
      lp += stan::math::normal_lpdf<true>(tau, 0, s);
      lp += stan::math::normal_lpdf<true>(tau, 1, stan::math::var(2 * s));
      lp += stan::math::normal_lpdf<true>(0.25, 1, 2 * s);
    }
    lp.grad();
    Executor ex(cm.program);
    ex.params_data()[0] = q;
    double grad = 0;
    const std::string at = q > 0 ? " (branch taken)" : "";
    expect_ulp("udf data call o1 lp" + at, ex.gradient(&grad), lp.val(), 10);
    expect_ulp("udf data call o1 grad" + at, grad, tau.adj(), 10);
    stan::math::recover_memory();
  }
}

// Void functions called as statements, as stanc leaves them when it does not
// inline. An `_lp` function adds to the caller's target and inherits the
// caller's propto, so the `~` inside prior_lp drops its constant terms while
// the explicit normal_lpdf in scaled_lp keeps them. A `return;` ends only the
// call: weighted_lp skips k == 2 and the loop continues.
// stanc3 renames a function whose name is a C++ keyword (`public` becomes
// `_stan_public`), and a void call names its function in the statement. Both
// names, and one longer than sixty characters, must resolve.
static void test_udf_void_names() {
  using namespace stanli;
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_void_names.mir"), DataMap());
  } catch (const std::exception& error) {
    check(false, std::string("udf void names compile: ") + error.what());
    return;
  }
  Executor ex(cm.program);
  for (const auto& [y, want] : std::vector<std::pair<double, std::string>>{
           {0.5, "public saw 0.5"}, {-0.5, "long name saw -0.5"}}) {
    ex.params_data()[0] = y;
    double grad = 0.0;
    std::string got;
    try {
      (void)ex.gradient(&grad);
    } catch (const std::domain_error& e) {
      got = e.what();
    }
    check(got.find(want) != std::string::npos,
          "udf void names reject: want '" + want + "', got '" + got + "'");
  }
}

// A parameter-dependent branch that writes only its own locals compiles, and
// its checks still run when the branch is taken: the scale is s - theta.
static void test_region_local_only() {
  using namespace stanli;
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/paramcond_local_only.mir"),
                       DataMap::from_json(R"({"s": 1.0})"));
  } catch (const std::exception& error) {
    check(false, std::string("local-only region compile: ") + error.what());
    return;
  }
  Executor ex(cm.program);
  for (const double theta : {0.5, -0.5}) {
    ex.params_data()[0] = theta;
    double grad = 0.0;
    expect_eq("local-only region lp", ex.gradient(&grad), -0.5 * theta * theta);
    expect_eq("local-only region grad", grad, -theta);
  }
  ex.params_data()[0] = 2.0;
  std::string got;
  try {
    double grad = 0.0;
    (void)ex.gradient(&grad);
  } catch (const std::domain_error& e) {
    got = e.what();
  }
  check(got.find("Scale parameter is -1") != std::string::npos,
        "local-only region rejects a negative scale, got '" + got + "'");
}

static void test_udf_void_early_return() {
  using namespace stanli;
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_void_early_return.mir"),
                       DataMap());
  } catch (const std::exception& error) {
    check(false, std::string("void early return compile: ") + error.what());
    return;
  }
  Executor ex(cm.program);
  for (const auto& [p, want] : std::vector<std::pair<double, std::string>>{
           {2.0, ""}, {-0.5, ""}, {0.5, "x is -1.5"}, {-2.0, "x is -2"}}) {
    ex.params_data()[0] = p;
    double grad = 0.0;
    std::string got;
    try {
      const double lp = ex.gradient(&grad);
      expect_eq("void early return lp", lp, p);
      expect_eq("void early return grad", grad, 1.0);
    } catch (const std::domain_error& e) {
      got = e.what();
    }
    check(want.empty() ? got.empty() : got.find(want) != std::string::npos,
          "void early return at " + std::to_string(p) + ": want '" + want +
              "', got '" + got + "'");
  }
}

// A conditional expression whose condition prints and can reject. The
// value is |p| and the print happens once per gradient.
static void test_effect_ternary() {
  using namespace stanli;
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/paramcond_effect_ternary.mir"),
                       DataMap());
  } catch (const std::exception& error) {
    check(false, std::string("effect ternary compile: ") + error.what());
    return;
  }
  Executor ex(cm.program);
  for (const double p : {0.5, -0.5}) {
    ex.params_data()[0] = p;
    double grad = 0.0;
    stanli_test::StdoutCapture output;
    const double lp = ex.gradient(&grad);
    const std::string text = output.finish();
    expect_eq("effect ternary lp", lp, 0.5);
    expect_eq("effect ternary grad", grad, p > 0 ? 1.0 : -1.0);
    check(text == (p > 0 ? "f 0.5\n" : "f -0.5\n"),
          "effect ternary prints once, got '" + text + "'");
  }
  ex.params_data()[0] = -2.0;
  std::string got;
  try {
    double grad = 0.0;
    stanli_test::StdoutCapture output;
    (void)ex.gradient(&grad);
  } catch (const std::domain_error& e) {
    got = e.what();
  }
  check(got.find("x is -2") != std::string::npos,
        "effect ternary rejects, got '" + got + "'");
}

static void test_udf_void_statements() {
  using namespace stanli;
  const std::string mir = slurp("tests/fixtures/udf_void_statements.mir");
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_void_statements.json"));
  CompiledModel cm;
  try {
    cm = compile_model(mir, data);
  } catch (const std::exception& error) {
    check(false, std::string("udf void statements compile: ") + error.what());
    return;
  }
  const std::vector<double> q = {0.3, -0.2, 1.1, 0.7};
  const std::vector<double>& mu = data.at("mu").r;
  const double sigma = data.at("sigma").r[0];
  std::vector<stan::math::var> x(q.begin(), q.end());
  stan::math::var lp = 0;
  for (int n = 0; n < 3; ++n) {
    lp += stan::math::normal_lpdf<true>(x[n], mu[n], sigma);
    if (n != 1) lp += (n + 1) * x[n];
  }
  lp += 1.5 * stan::math::normal_lpdf(x[3], 0, 2);
  lp += stan::math::normal_lpdf<true>(x[3], 0, 3);
  lp.grad();
  Executor ex(cm.program);
  std::copy(q.begin(), q.end(), ex.params_data());
  double grad[4] = {};
  expect_ulp("udf void statements lp", ex.gradient(grad), lp.val(), 10);
  for (int i = 0; i < 4; ++i)
    expect_ulp("udf void statements grad " + std::to_string(i), grad[i],
               x[i].adj(), 10);
  stan::math::recover_memory();

  const std::vector<double> want = {q[0], q[1],        q[2],
                                    q[3], q[3] * q[3], q[3] * q[3] + 1};
  const std::vector<double> row = write_array_row(mir, data, q);
  check(row.size() == want.size(), "udf void statements write_array");
  for (size_t i = 0; i < row.size() && i < want.size(); ++i)
    expect_eq("udf void statements write_array " + std::to_string(i), row[i],
              want[i]);
}

// The model block's v_1dim__ is a local; the generated quantities' v_1dim__
// is transformed data. Lowering log_prob must leave the latter for
// write_array.
static void test_write_array_shadowed_size() {
  using namespace stanli;
  const std::string mir = slurp("tests/fixtures/wa_shadowed_size.mir");
  const DataMap data = DataMap::from_json(R"({"N":3,"r":1})");
  const std::vector<double> q{0.25};
  const std::vector<double> want{0.25, 0.5, 0.5, 0.5};
  const std::string what = "shadowed size write_array";
  try {
    check(write_array_row(mir, data, q) == want, what);
  } catch (const std::exception& e) {
    check(false, what + " threw: " + e.what());
  }
}

// `for (a in av)` over an array of vectors loops size(av) times.
static void test_write_array_foreach_array() {
  using namespace stanli;
  const std::string mir = slurp("tests/fixtures/foreach_array_length.mir");
  const DataMap data = DataMap::from_json(R"({"av":[[1,2,3],[4,5,6]]})");
  const std::vector<double> q{0.25};
  const std::vector<double> want{0.25, 21.0};
  const std::string what = "foreach array write_array";
  try {
    check(write_array_row(mir, data, q) == want, what);
  } catch (const std::exception& e) {
    check(false, what + " threw: " + e.what());
  }
}

// stanc's inliner declares a vector-returning function's result zero-length
// and assigns it in each arm. Lowering sizes it from those assignments.
static void test_structured_vector_return() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/structured_vector_return.json"));
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/structured_vector_return.mir"), data);
  const std::vector<double>& y = data.at("y").r;
  const double mu0 = 0.4;
  stan::math::var mu = mu0, lp = 0;
  for (const double yn : y) {
    const stan::math::var a = yn - mu;
    const stan::math::var t1 = a < 0 ? a : stan::math::var(1);
    const stan::math::var t2 = a < 0 ? stan::math::var(1) : a;
    lp += -stan::math::square(t1) - 0.5 * stan::math::square(t2);
  }
  lp.grad();
  Executor ex(cm.program);
  ex.params_data()[0] = mu0;
  double grad = 0;
  expect_ulp("structured vector return lp", ex.gradient(&grad), lp.val(), 10);
  expect_ulp("structured vector return grad", grad, mu.adj(), 10);
  stan::math::recover_memory();
}

// Statements after an unconditional break are unreachable, so lowering
// leaves out their lgamma call.
static void test_structured_dead_after_break() {
  using namespace stanli;
  const DataMap data = DataMap::from_json(
      slurp("tests/fixtures/structured_dead_after_break.json"));
  CompiledModel cm = compile_model(
      slurp("tests/fixtures/structured_dead_after_break.mir"), data);
  int lgammas = count_opcode(cm, OP_LGAMMA);
  for (const ir::Op& op : testutil::direct_ops(cm.program))
    lgammas +=
        op.kind == ir::OpKind::Unary && op.sub == (uint16_t)ir::UnaryOp::Lgamma;
  check(lgammas == 0,
        "structured dead after break skips unreachable statements");
  const std::vector<double>& y = data.at("y").r;
  const double mu0 = 0.4;
  stan::math::var mu = mu0, lp = 0;
  for (const double yn : y)
    lp +=
        yn - mu < 0 ? -stan::math::square(yn - mu) : -stan::math::abs(yn - mu);
  lp.grad();
  Executor ex(cm.program);
  ex.params_data()[0] = mu0;
  double grad = 0;
  expect_ulp("structured dead after break lp", ex.gradient(&grad), lp.val(),
             10);
  expect_ulp("structured dead after break grad", grad, mu.adj(), 10);
  stan::math::recover_memory();
}

// The same inlined container return inside a while loop, with one arm a
// constant vector, so the shared cell must still carry adjoints.
static void test_structured_while_vector_return() {
  using namespace stanli;
  const DataMap data = DataMap::from_json(
      slurp("tests/fixtures/structured_while_vector_return.json"));
  CompiledModel cm = compile_model(
      slurp("tests/fixtures/structured_while_vector_return.mir"), data);
  const std::vector<double>& y = data.at("y").r;
  const double mu0 = 0.4;
  stan::math::var mu = mu0, lp = 0;
  for (const double yn : y) {
    stan::math::var v1 = 0, v2 = 0;
    for (int k = 0; k < 2; ++k) {
      const stan::math::var a = yn - mu - k;
      v1 += a < 0 ? stan::math::var(1) : a;
      v2 += a < 0 ? stan::math::var(2) : a * a;
    }
    lp += -stan::math::square(v1) - 0.1 * v2;
  }
  lp.grad();
  Executor ex(cm.program);
  ex.params_data()[0] = mu0;
  double grad = 0;
  expect_ulp("structured while vector return lp", ex.gradient(&grad), lp.val(),
             10);
  expect_ulp("structured while vector return grad", grad, mu.adj(), 10);
  stan::math::recover_memory();
}

// A constant from an earlier sibling block must not fold a later loop
// variable or declaration that reuses its name inside a region.
static void test_region_constant_shadow() {
  using namespace stanli;
  CompiledModel cm = compile_model(
      slurp("tests/fixtures/region_constant_shadow.mir"), DataMap());
  const double thetas[2] = {0.1, 0.02};
  const double want_lp[2] = {0.3, 0.04};
  const double want_grad[2] = {3.0, 2.0};
  for (int i = 0; i < 2; ++i) {
    Executor ex(cm.program);
    ex.params_data()[0] = thetas[i];
    double grad = 0;
    const std::string at = " at theta=" + std::to_string(thetas[i]);
    expect_ulp("region constant shadow lp" + at, ex.gradient(&grad),
               want_lp[i]);
    expect_eq("region constant shadow grad" + at, grad, want_grad[i]);
  }
}

// wiener_lpdf's five- and seven-parameter forms, with and without precision,
// scalar and vectorized, and inside a parameter-dependent branch.
static void test_wiener_forms() {
  using namespace stanli;
  using stan::math::var;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/wiener_forms.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/wiener_forms.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("wiener forms compile: ") + error.what());
    return;
  }
  const std::vector<double>& y = data.at("y").r;
  const double q[7] = {1.2, 0.05, 0.5, 0.3, 0.4, 0.1, 0.02};
  std::vector<var> p(q, q + 7);
  const var &a = p[0], &t0 = p[1], &w = p[2], &v = p[3], &sv = p[4], &sw = p[5],
            &st0 = p[6];
  var lp = 0;
  for (const double yn : y) {
    lp += stan::math::wiener_lpdf<false>(yn, a, t0, w, v, sv);
    lp += stan::math::wiener_lpdf<false>(yn, a, t0, w, v, sv, 1e-5);
    lp += stan::math::wiener_lpdf<false>(yn, a, t0, w, v, sv, sw, st0);
    lp += stan::math::wiener_lpdf<false>(yn, a, t0, w, v, sv, sw, st0, 1e-3);
  }
  const int n = (int)y.size();
  const Eigen::VectorXd yv = Eigen::Map<const Eigen::VectorXd>(y.data(), n);
  const auto rep = [&](const var& x) {
    Eigen::Matrix<var, -1, 1> out(n);
    out.setConstant(x);
    return out;
  };
  lp += stan::math::wiener_lpdf<false>(yv, rep(a), rep(t0), rep(w), rep(v),
                                       rep(sv));
  lp += stan::math::wiener_lpdf<true>(y[0], a, t0, w, v, sv);
  lp += stan::math::wiener_lpdf<false>(y[1], a, t0, w, v, sv, sw, st0, 1e-3);
  lp.grad();
  Executor ex(cm.program);
  for (int k = 0; k < 7; ++k) ex.params_data()[k] = q[k];
  double grad[7] = {};
  expect_ulp("wiener forms lp", ex.gradient(grad), lp.val(), 10);
  for (int k = 0; k < 7; ++k)
    expect_ulp("wiener forms grad " + std::to_string(k), grad[k], p[k].adj(),
               10);
  stan::math::recover_memory();
}

// wiener_lcdf_unnorm and wiener_lccdf_unnorm, four- and seven-parameter, with
// and without precision, scalar and vectorized, plus data-only calls that run
// in transformed data.
static void test_wiener_cdf_forms() {
  using namespace stanli;
  using stan::math::var;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/wiener_cdf_forms.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/wiener_cdf_forms.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("wiener cdf forms compile: ") + error.what());
    return;
  }
  const std::vector<double>& y = data.at("y").r;
  const double q[7] = {1.2, 0.05, 0.5, 0.3, 0.4, 0.1, 0.02};
  std::vector<var> p(q, q + 7);
  const var &a = p[0], &t0 = p[1], &w = p[2], &v = p[3], &sv = p[4], &sw = p[5],
            &st0 = p[6];
  namespace sm = stan::math;
  double lp_data = sm::wiener_lcdf_unnorm(y[0], 1.2, 0.05, 0.5, 0.3);
  lp_data += sm::wiener_lccdf_unnorm(y[1], 1.2, 0.05, 0.5, 0.3, 1e-5);
  lp_data += sm::wiener_lcdf_unnorm(y[0], 1.2, 0.05, 0.5, 0.3, 0.4, 0.1, 0.02);
  lp_data +=
      sm::wiener_lccdf_unnorm(y[1], 1.2, 0.05, 0.5, 0.3, 0.4, 0.1, 0.02, 1e-6);
  lp_data += sm::wiener_lpdf<false>(y[2], 1.2, 0.05, 0.5, 0.3, 0.4);
  lp_data += sm::wiener_lpdf<false>(y[2], 1.2, 0.05, 0.5, 0.3, 0.4, 0.1, 0.02);
  var lp = lp_data;
  for (const double yn : y) {
    lp += sm::wiener_lcdf_unnorm(yn, a, t0, w, v);
    lp += sm::wiener_lcdf_unnorm(yn, a, t0, w, v, 1e-5);
    lp += sm::wiener_lccdf_unnorm(yn, a, t0, w, v);
    lp += sm::wiener_lccdf_unnorm(yn, a, t0, w, v, 1e-5);
    lp += sm::wiener_lcdf_unnorm(yn, a, t0, w, v, sv, sw, st0);
    lp += sm::wiener_lccdf_unnorm(yn, a, t0, w, v, sv, sw, st0, 1e-6);
  }
  const int n = (int)y.size();
  const Eigen::VectorXd yv = Eigen::Map<const Eigen::VectorXd>(y.data(), n);
  const auto rep = [&](const var& x) {
    Eigen::Matrix<var, -1, 1> out(n);
    out.setConstant(x);
    return out;
  };
  lp += sm::wiener_lcdf_unnorm(yv, rep(a), rep(t0), rep(w), rep(v));
  lp += sm::wiener_lccdf_unnorm(yv, rep(a), rep(t0), rep(w), rep(v));
  lp += sm::wiener_lcdf_unnorm(yv, rep(a), rep(t0), rep(w), rep(v), rep(sv),
                               rep(sw), rep(st0));
  lp += sm::wiener_lccdf_unnorm(y[1], a, t0, w, v, sv, sw, st0, 1e-6);
  lp += sm::wiener_lcdf_unnorm(y[1], a, t0, w, v, 1e-5);
  lp.grad();
  Executor ex(cm.program);
  for (int k = 0; k < 7; ++k) ex.params_data()[k] = q[k];
  double grad[7] = {};
  check(std::isfinite(lp.val()), "wiener cdf forms reference is finite");
  expect_ulp("wiener cdf forms lp", ex.gradient(grad), lp.val(), 10);
  for (int k = 0; k < 7; ++k)
    expect_ulp("wiener cdf forms grad " + std::to_string(k), grad[k],
               p[k].adj(), 10);
  stan::math::recover_memory();
}

// The op carries the activity of its arguments: the observations and the
// nondecision time are data, and the gradient matches stan-math evaluated
// with those arguments as doubles.
static void test_wiener_activity() {
  using namespace stanli;
  using stan::math::var;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/wiener_activity.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/wiener_activity.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("wiener activity compile: ") + error.what());
    return;
  }
  for (const ir::KernelSite* site : testutil::direct_sites(cm.program))
    if (site->opcode == OP_WIENER_LPDF)
      check((site->variant & 0x3fu) == 0x1au,
            "wiener op activity is alpha, beta and delta only");
  check(count_opcode(cm, OP_WIENER_LPDF) == 1, "wiener lowers to one call");
  const std::vector<double>& y = data.at("y").r;
  const Eigen::VectorXd yv =
      Eigen::Map<const Eigen::VectorXd>(y.data(), (Eigen::Index)y.size());
  const double q[3] = {1.2, 0.5, 0.3};
  var alpha = q[0], beta = q[1], delta = q[2];
  var lp = stan::math::wiener_lpdf<true>(yv, alpha, 0.1, beta, delta);
  lp.grad();
  Executor ex(cm.program);
  for (int k = 0; k < 3; ++k) ex.params_data()[k] = q[k];
  double grad[3] = {};
  expect_ulp("wiener activity lp", ex.gradient(grad), lp.val(), 2);
  const var* ref[3] = {&alpha, &beta, &delta};
  // The classic wiener kernel differentiates the truncated series in double
  // rather than taping it, so a partial may differ from the tape's by
  // rounding: measured at up to 5 ULP of the beta partial here.
  double largest = 0;
  for (const var* r : ref) largest = std::max(largest, std::abs(r->adj()));
  for (int k = 0; k < 3; ++k)
    expect_ulp_of("wiener activity grad " + std::to_string(k), grad[k],
                  ref[k]->adj(), largest, 8);
  stan::math::recover_memory();
}

static void test_wiener_scalar_calls() {
  using namespace stanli;
  using stan::math::var;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/wiener_scalar_calls.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/wiener_scalar_calls.mir"), data);
  } catch (const std::exception& error) {
    check(false, std::string("wiener scalar calls compile: ") + error.what());
    return;
  }
  int wiener_sites = 0;
  for (const ir::KernelSite* site : testutil::direct_sites(cm.program))
    if (site->opcode == OP_WIENER_LPDF) {
      ++wiener_sites;
      check((site->variant & 0x1fu) == 0x1au,
            "wiener scalar call leaves y and tau as data");
      for (int k = 0; k < 5; ++k)
        check(site->in_len[(size_t)k] == 1,
              "wiener scalar call arguments have length 1");
    }
  check(wiener_sites > 0, "wiener scalar calls reach the wiener kernel");
  const std::vector<double>& y = data.at("y").r;
  const std::vector<double>& x = data.at("x").r;
  const double q[3] = {1.2, 0.5, 0.3};
  var alpha = q[0], beta = q[1], delta = q[2];
  var lp = 0;
  for (size_t n = 0; n < y.size(); ++n) {
    if (n % 2 == 0)
      lp +=
          stan::math::wiener_lpdf<false>(y[n], alpha, 0.1, beta, delta * x[n]);
    else
      lp += stan::math::wiener_lpdf<false>(y[n], alpha, 0.1, 1 - beta,
                                           -delta * x[n]);
  }
  lp.grad();
  Executor ex(cm.program);
  for (int k = 0; k < 3; ++k) ex.params_data()[k] = q[k];
  double grad[3] = {};
  expect_ulp("wiener scalar calls lp", ex.gradient(grad), lp.val(), 2);
  const var* ref[3] = {&alpha, &beta, &delta};
  // The classic wiener kernel differentiates the truncated series in double
  // rather than taping it, so a partial may differ from the tape's by
  // rounding: measured at up to 5 ULP of the beta partial here.
  double largest = 0;
  for (const var* r : ref) largest = std::max(largest, std::abs(r->adj()));
  for (int k = 0; k < 3; ++k)
    expect_ulp_of("wiener scalar calls grad " + std::to_string(k), grad[k],
                  ref[k]->adj(), largest, 8);
  stan::math::recover_memory();
}

// log_mix and a comparison used as a value, inside a per-observation branch
// on a parameter.
static void test_udf_param_branch() {
  using namespace stanli;
  const DataMap data =
      DataMap::from_json(slurp("tests/fixtures/udf_param_branch.json"));
  CompiledModel cm;
  try {
    cm = compile_model(slurp("tests/fixtures/udf_param_branch.mir"), data);
  } catch (const std::exception& e) {
    check(false, std::string("udf param branch compiles: ") + e.what());
    return;
  }
  const std::vector<double>& y = data.at("y").r;
  for (const double mu0 : {0.3, -1.5}) {
    stan::math::var mu = mu0;
    stan::math::var lp = 0;
    for (const double yn : y) {
      stan::math::var f;
      if (yn - mu < -25)
        f = -0.5 * stan::math::square(yn - mu) - stan::math::log(mu - yn) -
            0.9189385332046727;
      else if (yn - mu <= 0)
        f = stan::math::log_mix(0.1, -1.0, stan::math::normal_lpdf(yn, mu, 1));
      else
        f = stan::math::log(0.5 *
                            stan::math::erfc(-(yn - mu) * 0.7071067811865476));
      lp += f + 0.5 * (yn > mu.val());
    }
    lp.grad();
    Executor ex(cm.program);
    ex.params_data()[0] = mu0;
    double grad = 0;
    const std::string at = " at mu=" + std::to_string(mu0);
    expect_ulp("udf param branch lp" + at, ex.gradient(&grad), lp.val());
    expect_ulp("udf param branch grad" + at, grad, mu.adj());
    stan::math::recover_memory();
  }
}

// A loop bound such as num_elements(seq) is evaluated on every trip. The
// interpreter must read the size of a named array without copying it, or
// brms's sequence(1, N) costs O(N^2) during preparation. The test counts the
// bytes allocated while preparing N and 2N elements: reading the shape makes
// that about double, a copy on every trip makes it about four times. Counting
// bytes instead of timing keeps the check independent of machine speed and of
// sanitizers.
static int64_t size_query_prep_bytes(const std::string& mir, int n) {
  using namespace stanli;
  DataMap data = DataMap::from_json("{\"N\":" + std::to_string(n) + "}");
  // Allocations are counted on this thread only, so write_array is lowered
  // here too.
  CompileOptions options;
  options.parallel_write_array = ParallelWriteArray::Off;
  g_allocated_bytes.store(0);
  g_count_allocations = true;
  CompiledModel cm = compile_model(mir, data, 1, options);
  g_count_allocations = false;
  return g_allocated_bytes.load();
}

static void test_size_query_loop_is_linear() {
  using namespace stanli;
  const std::string mir = slurp("tests/fixtures/td_size_query_loop.mir");
  const int n = 10000;
  const int64_t small = size_query_prep_bytes(mir, n);
  const int64_t large = size_query_prep_bytes(mir, 2 * n);
  const double ratio = small > 0 ? double(large) / double(small) : 0.0;
  std::printf(
      "size-query loop: N=%d allocates %lld bytes, N=%d %lld, ratio %.2f\n", n,
      (long long)small, 2 * n, (long long)large, ratio);
  check(small > 0 && ratio < 3.0,
        "size-query loop allocates linearly in N while preparing");
  CompiledModel cm = compile_model(
      mir, DataMap::from_json("{\"N\":" + std::to_string(2 * n) + "}"));
  Executor ex(std::move(cm.program));
  ex.params_data()[0] = double(2 * n);
  double grad = 1.0;
  const double lp = ex.gradient(&grad);
  check(lp == 0.0 && grad == 0.0, "sequence() fills the last element");
}

// A block loop that reads an outer vector longer than a held chunk (4096
// doubles) holds a buffer of that length per lane for the vector's adjoint.
// The interpreter's thread-local Block keeps those buffers and reuses them,
// so repeated gradients allocate nothing once the first has run.
static void test_block_hold_reuses_long_buffers() {
  using namespace stanli::ir;
  constexpr int K = 5000, n = 64;
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId v = b.param(Type::vec(K));
  // A kernel call that reads all of v and gives it an adjoint.
  KernelSite dot;
  if (!bind_kernel_site(stanli::OP_DOT, 0, {K, K}, 1, {}, nullptr, &dot))
    throw std::logic_error("no OP_DOT kernel");
  dot.adjoint_mask = 3u;
  const uint32_t site = b.add_site(dot);
  b.for_loop(b.constant_i32(0), b.constant_i32(n - 1), {},
             [&](ValueId i, const std::vector<ValueId>&) {
               const ValueId x = b.extract(v, {i});
               const auto term = b.if_else(
                   b.cmp(CmpOp::Le, x, b.constant(0.0)),
                   [&] { return std::vector<ValueId>{b.constant(-1.0)}; },
                   [&] {
                     return std::vector<ValueId>{b.binary(
                         BinaryOp::Mul, x,
                         b.call_kernel(site, {v, v}, {Type::scalar()})[0])};
                   });
               b.target_add(term[0]);
               return std::vector<ValueId>{};
             });
  PassOptions o;
  o.vectorize_for_interp = true;
  run_stanlir_passes(m, fn, o);
  int blocks = 0;
  for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
    const Op op = m.op(OpId{oi});
    if (op.kind == OpKind::For && (op.law & kForBlock)) ++blocks;
  }
  check(blocks == 1, "long held buffers: the loop runs in blocks");
  const AdResult ad = build_reverse_ad(m, fn);
  lower_to_core(m);
  InterpRunner r(m, ad, fn);
  std::vector<double> x(K, 0.5), g(K), g0;
  std::vector<int64_t> bytes;
  bool same = true;
  for (int k = 0; k < 8; ++k) {
    g_allocated_bytes.store(0);
    g_count_allocations = true;
    r.forward(x.data());
    r.backward(g.data());
    g_count_allocations = false;
    bytes.push_back(g_allocated_bytes.load());
    if (k == 0) g0 = g;
    same = same && g == g0;
  }
  check(same, "long held buffers: the same gradient every time");
  int64_t later = 0;
  for (size_t k = 1; k < bytes.size(); ++k) later += bytes[k];
  check(later == 0,
        "long held buffers: no allocation after the first "
        "gradient (" +
            std::to_string(later) + " bytes)");
}

static void test_zero_heap_kernels() {
  using namespace stanli;
  ScratchArena arena;
  EvalState es;
  es.work = &arena;

  // Self-check: on macOS without sanitizers, verify malloc_logger actually
  // intercepts Eigen's direct malloc/posix_memalign allocations (not just
  // operator new).
#ifdef STANLI_TEST_USE_MALLOC_LOGGER
  {
    int64_t probe_events = 0;
    {
      AllocCountScope scope;
      Eigen::MatrixXd m(16, 16);
      m.setZero();
      volatile double sink = m(0, 0);
      (void)sink;
      probe_events = scope.malloc_count();
    }
    check(probe_events > 0,
          "zero-heap malloc_logger probe detects Eigen::MatrixXd malloc");
  }
#endif

  auto run_zero_heap = [&](const char* label, uint16_t op, auto setup,
                           bool bwd_only = false) {
    const Kernel* k = find_kernel(op);
    if (!k) {
      check(false, std::string("zero-heap kernel missing: ") + label);
      return;
    }
    KernelCtx ctx{};
    ctx.eval_state = &es;
    setup(ctx, k);
    // Warm up scratch arena slab (and any persistent kernel state).
    k->forward(ctx);
    if (k->backward) k->backward(ctx);
    const std::vector<double> out0(ctx.out.data, ctx.out.data + ctx.out.len);

    // Steady state: must perform zero heap allocations and reproduce bits.
    for (int i = 0; i < 6; ++i)
      if (ctx.in_adj[i].data && ctx.in_adj[i].len > 0)
        std::fill_n(ctx.in_adj[i].data, ctx.in_adj[i].len, 0.0);
    int64_t bytes = 0;
    int64_t mallocs = 0;
    {
      AllocCountScope scope;
      if (!bwd_only) k->forward(ctx);
      if (k->backward) k->backward(ctx);
      bytes = scope.new_bytes();
      mallocs = scope.malloc_count();
    }
    check(bytes == 0 && mallocs == 0,
          std::string("zero-heap ") + label + " allocated " +
              std::to_string(bytes) + " new-bytes / " +
              std::to_string(mallocs) + " mallocs");
    bool finite = true;
    for (int64_t i = 0; i < ctx.out.len; ++i)
      finite = finite && std::isfinite(ctx.out.data[i]);
    check(finite, std::string("zero-heap ") + label + " finite output");
    check(ctx.out.len == static_cast<int64_t>(out0.size()) &&
              (ctx.out.len == 0 ||
               std::memcmp(ctx.out.data, out0.data(),
                           static_cast<size_t>(ctx.out.len) * sizeof(double)) ==
                   0),
          std::string("zero-heap ") + label + " repeatable output bits");
  };

  // 1. GP covariance (ARD + active x replay across all 4 families).
  for (GpCov fam : {kGpExpQuad, kGpExponential, kGpMatern32, kGpMatern52}) {
    constexpr int64_t N = 6, D = 3;
    std::vector<double> x(N * D), rho = {0.7, 1.3, 2.1}, out(N * N),
                                  out_adj(N * N, 0.25);
    std::vector<double> x_adj(N * D, 0.0), rho_adj(D, 0.0);
    double sigma = 1.4, sigma_adj = 0.0;
    for (int64_t i = 0; i < N * D; ++i) x[i] = 0.3 * static_cast<double>(i + 1);
    const int idata[2] = {static_cast<int>(N), static_cast<int>(D)};
    GpCovMode mode;
    mode.family = fam;
    mode.per_dimension = true;
    const char* name = fam == kGpExpQuad       ? "gp_exp_quad_ard"
                       : fam == kGpExponential ? "gp_exponential_ard"
                       : fam == kGpMatern32    ? "gp_matern32_ard"
                                               : "gp_matern52_ard";
    run_zero_heap(name, OP_GP_COV, [&](KernelCtx& ctx, const Kernel*) {
      ctx.variant = mode.byte();
      ctx.idata = idata;
      ctx.n_idata = 2;
      ctx.n_in = 3;
      ctx.in[0] = {x.data(), N * D};
      ctx.in[1] = {&sigma, 1};
      ctx.in[2] = {rho.data(), D};
      ctx.out = {out.data(), N * N};
      ctx.out_adj_vec = {out_adj.data(), N * N};
      ctx.in_adj[0] = {x_adj.data(), N * D};
      ctx.in_adj[1] = {&sigma_adj, 1};
      ctx.in_adj[2] = {rho_adj.data(), D};
    });
  }

  // 2. Softmax / log_softmax (interleaved grouped).
  {
    constexpr int64_t G = 4, W = 5;
    std::vector<double> x(G * W), out(G * W), out_adj(G * W, 0.1),
        x_adj(G * W, 0.0);
    for (int64_t i = 0; i < G * W; ++i) x[i] = 0.2 * static_cast<double>(i) - 1;
    const int idata[3] = {static_cast<int>(G), static_cast<int>(W), 1};
    for (auto op : {OP_SOFTMAX, OP_LOG_SOFTMAX}) {
      run_zero_heap(
          op == OP_SOFTMAX ? "softmax_grouped" : "log_softmax_grouped", op,
          [&](KernelCtx& ctx, const Kernel*) {
            ctx.idata = idata;
            ctx.n_idata = 3;
            ctx.n_in = 1;
            ctx.in[0] = {x.data(), G * W};
            ctx.out = {out.data(), G * W};
            ctx.out_adj_vec = {out_adj.data(), G * W};
            ctx.in_adj[0] = {x_adj.data(), G * W};
          });
    }
  }

  // 3. Matvec backward (noalias check).
  {
    constexpr int64_t R = 16, C = 8;
    std::vector<double> X(R * C, 0.25), b(C, 0.5), out(R), out_adj(R, 0.1),
        b_adj(C, 0.0);
    const int idata[2] = {static_cast<int>(R), static_cast<int>(C)};
    run_zero_heap("matvec", OP_MATVEC, [&](KernelCtx& ctx, const Kernel*) {
      ctx.idata = idata;
      ctx.n_idata = 2;
      ctx.n_in = 2;
      ctx.in[0] = {X.data(), R * C};
      ctx.in[1] = {b.data(), C};
      ctx.out = {out.data(), R};
      ctx.out_adj_vec = {out_adj.data(), R};
      ctx.in_adj[1] = {b_adj.data(), C};
    });
  }

  // 4. Student-t quantile function backward with active nu.
  {
    std::vector<double> p = {0.2, 0.7, 0.85}, nu = {4.0, 5.0, 6.0},
                        mu = {0.0, 0.1, -0.2}, sig = {1.0, 1.2, 0.8};
    std::vector<double> out(3), out_adj(3, 0.5);
    std::vector<double> pa(3), nua(3), mua(3), siga(3);
    run_zero_heap("student_t_qf", OP_STUDENT_T_QF,
                  [&](KernelCtx& ctx, const Kernel*) {
                    ctx.n_in = 4;
                    ctx.in[0] = {p.data(), 3};
                    ctx.in[1] = {nu.data(), 3};
                    ctx.in[2] = {mu.data(), 3};
                    ctx.in[3] = {sig.data(), 3};
                    ctx.out = {out.data(), 3};
                    ctx.out_adj_vec = {out_adj.data(), 3};
                    ctx.in_adj[0] = {pa.data(), 3};
                    ctx.in_adj[1] = {nua.data(), 3};
                    ctx.in_adj[2] = {mua.data(), 3};
                    ctx.in_adj[3] = {siga.data(), 3};
                  });
  }

  // 5. Wiener 4-param lpdf (including seeded pass via non-matching active).
  {
    std::vector<double> y = {0.8, 1.1}, a = {1.5, 1.5}, t = {0.2, 0.2},
                        b = {0.5, 0.5}, d = {0.4, 0.4};
    std::vector<double> ya(2), aa(2), ta(2), ba(2), da(2), scratch(10);
    double out = 0.0;
    run_zero_heap("wiener_lpdf", OP_WIENER_LPDF,
                  [&](KernelCtx& ctx, const Kernel*) {
                    ctx.n_in = 5;
                    ctx.variant = DensityMode{0x1fu, false, false}.byte();
                    ctx.in[0] = {y.data(), 2};
                    ctx.in[1] = {a.data(), 2};
                    ctx.in[2] = {t.data(), 2};
                    ctx.in[3] = {b.data(), 2};
                    ctx.in[4] = {d.data(), 2};
                    ctx.out = {&out, 1};
                    ctx.out_adj = 1.0;
                    ctx.scratch = scratch.data();
                    ctx.in_adj[0] = {ya.data(), 2};
                    ctx.in_adj[1] = {aa.data(), 2};
                    ctx.in_adj[2] = {ta.data(), 2};
                    ctx.in_adj[3] = {ba.data(), 2};
                    ctx.in_adj[4] = {da.data(), 2};
                  });
  }

  // 6. Tail CDFs: von_mises_lcdf, neg_binomial_2_lcdf, neg_binomial_2_lccdf.
  {
    std::vector<double> x = {0.2, -0.5, 0.7}, mu = {0.1, 0.2, -0.1},
                        kap = {2.0, 5.0, 12.0};
    std::vector<double> xa(3), mua(3), kapa(3), scratch(9);
    double out = 0.0;
    run_zero_heap("von_mises_lcdf", OP_VON_MISES_LCDF,
                  [&](KernelCtx& ctx, const Kernel*) {
                    ctx.n_in = 3;
                    ctx.in[0] = {x.data(), 3};
                    ctx.in[1] = {mu.data(), 3};
                    ctx.in[2] = {kap.data(), 3};
                    ctx.out = {&out, 1};
                    ctx.out_adj = 1.0;
                    ctx.scratch = scratch.data();
                    ctx.in_adj[0] = {xa.data(), 3};
                    ctx.in_adj[1] = {mua.data(), 3};
                    ctx.in_adj[2] = {kapa.data(), 3};
                  });
  }
  {
    const int n_int[3] = {2, 5, 8};
    std::vector<double> mu = {3.0, 4.0, 6.0}, phi = {2.0, 2.5, 3.0};
    std::vector<double> mua(3), phia(3), scratch(6);
    double out = 0.0;
    for (auto op : {OP_NEG_BINOMIAL_2_LCDF, OP_NEG_BINOMIAL_2_LCCDF}) {
      run_zero_heap(op == OP_NEG_BINOMIAL_2_LCDF ? "nb2_lcdf" : "nb2_lccdf", op,
                    [&](KernelCtx& ctx, const Kernel*) {
                      ctx.n_in = 2;
                      ctx.idata = n_int;
                      ctx.n_idata = 3;
                      ctx.in[0] = {mu.data(), 3};
                      ctx.in[1] = {phi.data(), 3};
                      ctx.out = {&out, 1};
                      ctx.out_adj = 1.0;
                      ctx.scratch = scratch.data();
                      ctx.in_adj[0] = {mua.data(), 3};
                      ctx.in_adj[1] = {phia.data(), 3};
                    });
    }
  }

  // 7. Structured constrains (unit_vector, corr_matrix, cov_matrix, chol_corr,
  //    stochastic_column, sum_to_zero_mat).
  {
    constexpr int K = 4, raw_tri = K * (K - 1) / 2, raw_cov = K * (K + 1) / 2,
                  raw_max = (K - 1) * K;
    std::vector<double> y(raw_max, 0.2), out(K * K), out_adj(K * K, 0.1),
        y_adj(raw_max, 0.0), scratch(1 + 3 * raw_tri + K, 0.0);
    double lp = 0.0;
    const int id_corr[4] = {1, raw_tri, K, K};
    const int id_cov[4] = {1, raw_cov, K, K};
    const int id_uv[3] = {1, K, K};
    const int id_st[4] = {1, (K - 1) * K, K, K};
    const int id_szm[4] = {1, (K - 1) * (K - 1), K, K};
    auto bind_c = [&](KernelCtx& ctx, const int* id, int nid, int64_t r,
                      int64_t c) {
      ctx.idata = id;
      ctx.n_idata = nid;
      ctx.n_in = 1;
      ctx.in[0] = {y.data(), r};
      ctx.in_adj[0] = {y_adj.data(), r};
      ctx.out = {out.data(), c};
      ctx.out_adj_vec = {out_adj.data(), c};
      ctx.out2 = {&lp, 1};
      ctx.out2_adj = 1.0;
      ctx.scratch = scratch.data();
    };
    // Forward passes for cov_matrix and chol_corr are zero-heap as well; the
    // other four still delegate forward to Stan Math's owning *_constrain
    // helpers, so verify their scratch-backed backward passes at 0 allocs.
    run_zero_heap(
        "constrain_unit_vector_bwd", OP_CONSTRAIN_UNIT_VECTOR,
        [&](KernelCtx& ctx, const Kernel*) { bind_c(ctx, id_uv, 3, K, K); },
        /*bwd_only=*/true);
    run_zero_heap(
        "constrain_corr_matrix_bwd", OP_CONSTRAIN_CORR_MATRIX,
        [&](KernelCtx& ctx, const Kernel*) {
          bind_c(ctx, id_corr, 4, raw_tri, K * K);
        },
        /*bwd_only=*/true);
    run_zero_heap("constrain_cov_matrix", OP_CONSTRAIN_COV_MATRIX,
                  [&](KernelCtx& ctx, const Kernel*) {
                    bind_c(ctx, id_cov, 4, raw_cov, K * K);
                  });
    run_zero_heap("constrain_chol_corr", OP_CONSTRAIN_CHOL_CORR,
                  [&](KernelCtx& ctx, const Kernel*) {
                    bind_c(ctx, id_corr, 4, raw_tri, K * K);
                  });
    run_zero_heap(
        "constrain_stochastic_col_bwd", OP_CONSTRAIN_STOCHASTIC_COLUMN,
        [&](KernelCtx& ctx, const Kernel*) {
          bind_c(ctx, id_st, 4, (K - 1) * K, K * K);
        },
        /*bwd_only=*/true);
    run_zero_heap(
        "constrain_sum_to_zero_mat_bwd", OP_CONSTRAIN_SUM_TO_ZERO_MAT,
        [&](KernelCtx& ctx, const Kernel*) {
          bind_c(ctx, id_szm, 4, (K - 1) * (K - 1), K * K);
        },
        /*bwd_only=*/true);
  }

  // 8. log_mix_vec backward.
  {
    std::vector<double> theta = {0.2, 0.3, 0.5},
                        lam = {-1.0, -0.5, -0.2, -0.8, -0.1, -0.9};
    std::vector<double> ta(3), la(6);
    double out = 0.0;
    const int idata[2] = {2, 3};
    run_zero_heap(
        "log_mix_vec_bwd", OP_LOG_MIX_VEC,
        [&](KernelCtx& ctx, const Kernel*) {
          ctx.idata = idata;
          ctx.n_idata = 2;
          ctx.n_in = 2;
          ctx.in[0] = {theta.data(), 3};
          ctx.in[1] = {lam.data(), 6};
          ctx.out = {&out, 1};
          ctx.out_adj = 1.0;
          ctx.in_adj[0] = {ta.data(), 3};
          ctx.in_adj[1] = {la.data(), 6};
        },
        /*bwd_only=*/true);
  }

  // 9. Edge-case parity: svd_bwd preserves left-to-right d_inv scaling before
  // multiplying by In_VVt so large finite V_adj does not overflow.
  {
    const Kernel* k = find_kernel(OP_SVD);
    check(k != nullptr && k->backward != nullptr, "svd kernel registered");
    const int idata[2] = {1, 3};
    double a[3] = {0.919402, 1.255926, 1.255926};
    // Packed output: U (1x1), d (1), V (3x1).
    double out[5] = {1.0, 2.0, 0.459701, 0.627963, 0.627963};
    double out_adj[5] = {0.0, 0.0, 1.5e308, -1.5e308, -1.5e308};
    double a_adj[3] = {0.0, 0.0, 0.0};
    KernelCtx ctx{};
    ctx.eval_state = &es;
    ctx.idata = idata;
    ctx.n_idata = 2;
    ctx.n_in = 1;
    ctx.in[0] = {a, 3};
    ctx.in_adj[0] = {a_adj, 3};
    ctx.out = {out, 5};
    ctx.out_adj_vec = {out_adj, 5};
    k->backward(ctx);
    check(std::isfinite(a_adj[0]) && std::isfinite(a_adj[1]) &&
              std::isfinite(a_adj[2]),
          "svd_bwd large finite V_adj stays finite with left-associated d_inv");
  }

  // 10. Edge-case parity: ARD Matern-3/2 falls back to Stan Math when x/rho
  // overflows to Inf so diagonal matches Stan Math's NaN.
  {
    const Kernel* k = find_kernel(OP_GP_COV);
    check(k != nullptr && k->forward != nullptr, "gp_cov kernel registered");
    const int idata[2] = {1, 1};
    double x[1] = {1e300}, sigma = 1.0, rho[1] = {1e-100}, out[1] = {0.0};
    GpCovMode mode;
    mode.family = kGpMatern32;
    mode.per_dimension = true;
    KernelCtx ctx{};
    ctx.eval_state = &es;
    ctx.variant = mode.byte();
    ctx.idata = idata;
    ctx.n_idata = 2;
    ctx.n_in = 3;
    ctx.in[0] = {x, 1};
    ctx.in[1] = {&sigma, 1};
    ctx.in[2] = {rho, 1};
    ctx.out = {out, 1};
    k->forward(ctx);
    check(std::isnan(out[0]),
          "gp_matern32_cov ARD overflowed x/rho preserves NaN diagonal");
  }
}

int main() {
  using namespace stanli;

  test_write_array_shadowed_size();
  test_write_array_foreach_array();
  test_size_query_loop_is_linear();
  test_block_hold_reuses_long_buffers();
  test_zero_heap_kernels();

  // Section A1's five reductions must lower in the autodiff log density, not
  // merely in the generated-quantities program. A zero product and tied maximum
  // pin the non-generic reverse cases; singleton dispersion must remain a
  // disconnected constant just as it is in Stan Math.
  {
    DataMap d;
    CompiledModel reductions =
        compile_model(slurp("tests/fixtures/a1_reductions.mir"), d);
    check(count_opcode(reductions, OP_PROD_VEC) == 1,
          "A1 product opcode census");
    for (const ir::KernelSite* site :
         testutil::direct_sites(reductions.program))
      if (site->opcode == OP_PROD_VEC)
        check(site->variant == 0, "A1 product in ascending order");
    check(count_extrema(reductions) == 2, "A1 extrema reduction census");
    check(count_opcode(reductions, OP_SD) == 2, "A1 sd opcode census");
    check(count_opcode(reductions, OP_VARIANCE) == 2,
          "A1 variance opcode census");

    Executor reduction_ex(std::move(reductions.program));
    const double q[] = {0.25, 0.25, 0.0, 0.4};
    std::copy(q, q + 4, reduction_ex.params_data());
    double gradient[4];
    const double lp = reduction_ex.gradient(gradient);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> y(3), singleton(1);
    for (int i = 0; i < 3; ++i) y(i) = q[i];
    singleton(0) = q[3];
    var reference = stan::math::std_normal_lpdf<true>(y);
    reference += stan::math::std_normal_lpdf<true>(singleton);
    reference += stan::math::prod(y) + stan::math::min(y) + stan::math::max(y) +
                 stan::math::sd(y) + stan::math::variance(y);
    reference += stan::math::sd(singleton) + stan::math::variance(singleton);
    reference.grad();

    expect_ulp("A1 reductions lp", lp, reference.val());
    for (int i = 0; i < 3; ++i)
      expect_ulp("A1 reductions y" + std::to_string(i), gradient[i],
                 y(i).adj());
    expect_eq("A1 singleton gradient", gradient[3], singleton(0).adj());
    stan::math::recover_memory();
  }

  // Section A2's matrix functions share shapes but not implementations:
  // inverse_spd uses an LDLT, log_determinant a pivoted QR, and quad_form is
  // deliberately not the symmetrising quad_form_sym operation. Pin four as
  // native opcodes; quad_form of this 2 x 2 parameter matrix becomes scalar
  // ops (stanlir_small_matrix.hpp). Compare the composed reverse pass to
  // Stan Math.
  {
    DataMap d;
    CompiledModel matrix_functions =
        compile_model(slurp("tests/fixtures/a2_matrix_functions.mir"), d);
    check(count_opcode(matrix_functions, OP_INVERSE) == 1,
          "A2 inverse opcode census");
    check(count_opcode(matrix_functions, OP_INVERSE_SPD) == 1,
          "A2 inverse_spd opcode census");
    check(count_opcode(matrix_functions, OP_LOG_DETERMINANT) == 1,
          "A2 log determinant opcode census");
    check(count_opcode(matrix_functions, OP_QUAD_FORM) == 0,
          "A2 quad form opcode census");
    check(count_opcode(matrix_functions, OP_ADD_DIAG) == 1,
          "A2 add diag opcode census");

    Executor matrix_ex(std::move(matrix_functions.program));
    const double q[] = {0.2, -0.3, 0.1, -0.2, 0.4, -0.1};
    std::copy(q, q + 6, matrix_ex.params_data());
    double gradient[6];
    const double lp = matrix_ex.gradient(gradient);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> y(4), diagonal(2);
    for (int i = 0; i < 4; ++i) y(i) = q[i];
    for (int i = 0; i < 2; ++i) diagonal(i) = q[4 + i];
    Eigen::Matrix<var, -1, -1> A(2, 2), S(2, 2);
    A << stan::math::exp(y(0)), y(2), y(3), stan::math::exp(y(1));
    S.setZero();
    S(0, 0) = stan::math::exp(y(0));
    S(1, 1) = stan::math::exp(y(1));
    Eigen::VectorXd b(2);
    b << 1.0, 2.0;

    var reference = stan::math::std_normal_lpdf<true>(y);
    reference += stan::math::std_normal_lpdf<true>(diagonal);
    reference += stan::math::sum(stan::math::inverse(A));
    reference += stan::math::sum(stan::math::inverse_spd(S));
    reference += stan::math::log_determinant(A);
    reference += stan::math::quad_form(A, b);
    reference += stan::math::sum(stan::math::add_diag(A, diagonal));
    reference.grad();

    expect_ulp("A2 matrix functions lp", lp, reference.val());
    for (int i = 0; i < 4; ++i)
      expect_ulp("A2 matrix functions y" + std::to_string(i), gradient[i],
                 y(i).adj());
    for (int i = 0; i < 2; ++i)
      expect_ulp("A2 matrix functions d" + std::to_string(i), gradient[4 + i],
                 diagonal(i).adj());
    stan::math::recover_memory();
  }

  // Direct input preload must be an exact replacement for stanc's generated
  // FnReadData reconstruction.  This one fixture covers a vector, a matrix,
  // and two array-of-vector inputs; y is deliberately written with integer
  // JSON tokens even though its Stan declaration is real, exercising the
  // schema-based removal of the JSON reader's int mirror.
  {
    const DataMap d = DataMap::from_json(
        R"({"N": 3, "K": 2,
             "t": [0.5, 1.75, 2.25],
             "y": [[1, 2], [3, 4], [5, 6]],
             "p": [[0.3, 0.7], [0.4, 0.6], [0.2, 0.8]],
             "Sigma": [[2.0, 0.5], [0.5, 1.0]]})");
    const std::vector<double> q = {0.35, -0.2,  0.4,  0.15, -0.3,
                                   0.5,  -0.45, 0.25, -0.1};
    const std::string mir = slurp("tests/fixtures/shapes.mir");
    const LowerSnapshot fast = lower_snapshot(mir, d, q, false);
    const LowerSnapshot oracle = lower_snapshot(mir, d, q, true);
    expect_same_lowering("data preload shapes", fast, oracle);
  }

  // A missing input and a real-valued JSON token for an integer input must
  // take the checked interpreter path, not become a partial preload or a
  // truncating cast.  The fast-path-on and escape-hatch diagnostics agree.
  {
    DataMap missing;
    missing.set_int("N", 2);
    const std::string mir = slurp("tests/fixtures/loopy.mir");
    const std::string fast = lower_error(mir, missing, false);
    const std::string oracle = lower_error(mir, missing, true);
    check(!fast.empty() && fast.find("y") != std::string::npos,
          "data preload missing input rejected");
    check(fast == oracle, "data preload missing input diagnostic");

    const DataMap malformed = DataMap::from_json(R"({"K": 1.5})");
    const std::string simp = slurp("tests/fixtures/simp.mir");
    const std::string fast_int = lower_error(simp, malformed, false);
    const std::string oracle_int = lower_error(simp, malformed, true);
    check(!fast_int.empty(), "data preload real token for int rejected");
    check(fast_int == oracle_int, "data preload int diagnostic");
  }

  DataMap data;
  data.set_int("J", 8);
  data.set_real_array("y", std::vector<double>(kY, kY + 8));
  data.set_real_array("sigma", std::vector<double>(kSigma, kSigma + 8));

  CompiledModel cm = compile_model(slurp("tests/fixtures/es.mir"), data);
  check(cm.n_unconstrained == 10, "10 unconstrained params");
  check(cm.param_names.size() == 3 && cm.param_names[0] == "mu" &&
            cm.param_names[1] == "tau" && cm.param_names[2] == "theta_tilde",
        "param names");

  Executor ex(std::move(cm.program));

  const double qs[3][10] = {
      {4.0, 1.0, 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8},
      {0.0, -1.5, 1.2, 0.8, -1.1, 0.05, -0.3, 0.9, -1.4, 0.2},
      {-2.5, 0.3, -0.7, 1.5, 0.6, -0.9, 1.1, 0.4, -0.2, -1.3}};
  for (int c = 0; c < 3; ++c) {
    for (int i = 0; i < 10; ++i) ex.params_data()[i] = qs[c][i];
    double grad[10], lp_ref, grad_ref[10];
    const double lp = ex.gradient(grad);
    reference(qs[c], &lp_ref, grad_ref);
    const std::string tag = "case" + std::to_string(c);
    // The 60-digit mpmath values of the model at these points, within 1 ULP:
    // stanli adds each density's terms pairwise, where Stan Math adds each
    // density's parts over the elements first. The lp checks below hold the
    // other models to their true values in the same way.
    static const double kTrueLp[3] = {-3.290507536390207537955097,
                                      -8.735135707332917716334213,
                                      -9.035468508196934746240045};
    (void)lp_ref;
    expect_true_lp(tag + " lp", lp, kTrueLp[c], 1);
    // mu's adjoint sums eight contributions; the program and the reference
    // reverse pass reach it in different orders.
    for (int i = 0; i < 10; ++i)
      expect_ulp(tag + " g" + std::to_string(i), grad[i], grad_ref[i], 8);
  }

  // For loops unroll: scalar-loop normal model vs per-term var reference.
  // The program vectorizes the loop, which sums the adjoint of mu, a scalar
  // that every trip reads, in another grouping (pass_vectorize_for_interp),
  // so the gradient is held to the project's ULP budget.
  {
    DataMap d;
    d.set_int("N", 3);
    d.set_real_array("y", {1.0, 2.0, 3.0});
    CompiledModel lm = compile_model(slurp("tests/fixtures/loopy.mir"), d);
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.4;
    double g = 0, lp = lex.gradient(&g);

    using stan::math::var;
    var mu = 0.4;
    const double yv[3] = {1.0, 2.0, 3.0};
    var acc = 0.0;
    for (int n = 0; n < 3; ++n)
      acc = acc + stan::math::normal_lpdf<true>(yv[n], mu, 1.0);
    acc.grad();
    expect_eq("loopy lp", lp, acc.val());
    expect_ulp("loopy dmu", g, mu.adj());
    stan::math::recover_memory();
  }

  // A target-only loop whose body does not read its iterator adds the same
  // density on every trip. pass_fold_loop_target_terms scales the invariant
  // target terms by the trip count N (N * inv), which lies within 2 ULP of
  // Stan Math's per-trip sum and is at least as accurate on the gradient.
  // The true values, d/dx = 10 * -x and 10 * (-4 x + 0.25) at x = 0.4, round
  // to -4 and -13.5 and lie within half an ULP of them.
  {
    const std::string mir = slurp("tests/fixtures/invariant_target_loop.mir");
    const auto compile_loop = [&](int mode, int N, int M = 1) {
      DataMap d;
      d.set_int("N", N);
      d.set_int("M", M);
      d.set_int("mode", mode);
      return compile_model(mir, d);
    };
    CompiledModel ten = compile_loop(0, 10);
    CompiledModel local_terms = compile_loop(7, 10);

    Executor lex(std::move(ten.program));
    lex.params_data()[0] = 0.4;
    double grad = 0.0;
    const double lp = lex.gradient(&grad);
    using stan::math::var;
    var x = 0.4;
    var reference = 0.0;
    for (int n = 0; n < 10; ++n)
      reference += stan::math::normal_lpdf<true>(x, 0.0, 1.0);
    reference.grad();
    expect_ulp("invariant loop lp", lp, reference.val());
    check(std::fabs(grad - (-4.0)) <= std::fabs(x.adj() - (-4.0)),
          "invariant loop grad as close to the true value");
    stan::math::recover_memory();

    Executor local_ex(std::move(local_terms.program));
    local_ex.params_data()[0] = 0.4;
    grad = 0.0;
    const double local_lp = local_ex.gradient(&grad);
    x = 0.4;
    reference = 0.0;
    for (int n = 0; n < 10; ++n) {
      const var twice_x = 2.0 * x;
      reference += stan::math::normal_lpdf<true>(twice_x, 0.0, 1.0);
      reference += 0.25 * x;
    }
    reference.grad();
    expect_ulp("invariant local terms lp", local_lp, reference.val());
    check(std::fabs(grad - (-13.5)) <= std::fabs(x.adj() - (-13.5)),
          "invariant local terms grad as close to the true value");
    stan::math::recover_memory();
  }

  // Static if inside an unrolled loop, condition indexing data by the loop
  // variable (M0 capture-recapture pattern): the branch is resolved at
  // compile time per iteration.
  {
    DataMap d;
    d.set_int("M", 3);
    d.set_int_array("s", {2, 0, 1});
    CompiledModel lm = compile_model(slurp("tests/fixtures/staticif.mir"), d);
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.3;
    double g = 0, lp = lex.gradient(&g);

    // The true lp and its derivative, with p = inv_logit(0.3): binomial
    // (2 | 5, p) + bernoulli(0 | p) + binomial(1 | 5, p) + log(p (1 - p)),
    // computed with mpmath at 80 digits. The bounds are the largest
    // distances that CI measured over macOS, Linux and Windows on x86-64 and
    // arm64; Stan Math's arithmetic is 2 ULP away from both. The inlined
    // calls share log(p) and log1m(p), whose pullbacks CSE merges: the summed
    // seed puts dp 3 ULP away on macOS arm64.
    expect_true_lp("staticif lp", lp, -5.99459517266270644747111, 2);
    expect_true_lp("staticif dp", g, -3.467752718551566797694504, 3);
  }

  // Row of a 2-D int data array as a density outcome: y[i] reaches the
  // kernel as a T-length int array (Mb/Mt/irt_2pl pattern).
  {
    DataMap d =
        DataMap::from_json(R"({"M": 2, "T": 3, "y": [[1, 0, 1], [0, 0, 1]]})");
    CompiledModel lm = compile_model(slurp("tests/fixtures/introw.mir"), d);
    check(lm.n_unconstrained == 3, "introw 3 unconstrained");
    Executor lex(std::move(lm.program));
    for (int i = 0; i < 3; ++i) lex.params_data()[i] = 0.2 * (i + 1) - 0.3;
    double grad[3] = {0, 0, 0};
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> pu(3);
    for (int i = 0; i < 3; ++i) pu(i) = 0.2 * (i + 1) - 0.3;
    var lj = 0.0;
    Eigen::Matrix<var, -1, 1> pc = stan::math::lub_constrain(pu, 0.0, 1.0, lj);
    const std::vector<std::vector<int>> yv = {{1, 0, 1}, {0, 0, 1}};
    var acc = 0.0;
    for (int i = 0; i < 2; ++i)
      acc = acc + stan::math::bernoulli_lpmf<false>(yv[i], pc);
    acc = acc + lj;
    acc.grad();
    expect_eq("introw lp", lp, acc.val());
    for (int i = 0; i < 3; ++i)
      expect_eq("introw g" + std::to_string(i), grad[i], pu(i).adj());
    stan::math::recover_memory();
  }

  // Data-only expressions with no native lowering const-fold at compile
  // time: mean/sd bounds, negative_infinity in log_sum_exp, constant lccdf.
  {
    DataMap d;
    d.set_int("N", 2);
    d.set_real_array("y", {1.3, -0.7});
    CompiledModel lm = compile_model(slurp("tests/fixtures/dfold.mir"), d);
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.25;
    lex.params_data()[1] = -0.6;
    double grad[2] = {0, 0};
    const double lp = lex.gradient(grad);

    using stan::math::var;
    const double yv[2] = {1.3, -0.7};
    const double m = (yv[0] + yv[1]) / 2.0;
    const double s = std::sqrt(
        ((yv[0] - m) * (yv[0] - m) + (yv[1] - m) * (yv[1] - m)) / 1.0);
    Eigen::Matrix<var, -1, 1> muu(2);
    muu << 0.25, -0.6;
    var lj = 0.0;
    Eigen::Matrix<var, -1, 1> muc =
        stan::math::lub_constrain(muu, m - 3 * s, m + 3 * s, lj);
    var acc = stan::math::normal_lpdf<false>(yv[0], muc(0), 1.0);
    acc = acc + stan::math::log_sum_exp(
                    stan::math::normal_lpdf<false>(yv[1], muc(1), 1.0),
                    var(-std::numeric_limits<double>::infinity()));
    acc = acc + stan::math::student_t_lccdf(0.0, 3.0, 0.0, 10.0);
    acc = acc + lj;
    acc.grad();
    expect_ulp("dfold lp", lp, acc.val());
    for (int i = 0; i < 2; ++i)
      expect_ulp("dfold g" + std::to_string(i), grad[i], muu(i).adj());
    stan::math::recover_memory();
  }

  // Transformed-data UDF (loops, range slices, 2-D writes, return) plus
  // ternary selection on data conditions, for both branch polarities.
  for (int flag = 0; flag <= 1; ++flag) {
    DataMap d = DataMap::from_json(
        std::string(R"({"N": 3, "K": 3, "flag": )") + std::to_string(flag) +
        R"(, "W": [[1.0, 2.0, 4.0], [1.0, 0.5, 2.0], [1.0, -1.0, 6.0]]})");
    CompiledModel lm = compile_model(slurp("tests/fixtures/udf.mir"), d);
    check(lm.n_unconstrained == 3, "udf 3 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[3] = {0.4, -0.9, 1.7};
    for (int i = 0; i < 3; ++i) lex.params_data()[i] = q[i];
    double grad[3] = {0, 0, 0};
    const double lp = lex.gradient(grad);

    // adj column 2 exactly as the td interpreter computes it.
    const double c2[3] = {2.0, 0.5, -1.0};
    double m = 0;
    for (double v : c2) m += v;
    m /= 3.0;
    double s2 = 0;
    for (double v : c2) s2 += (v - m) * (v - m);
    const double sdv = std::sqrt(s2 / 2.0);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> b(3);
    b << q[0], q[1], q[2];
    var t1 = stan::math::normal_lpdf<false>(b, m, sdv * 2.0);
    var t2 = stan::math::normal_lpdf<false>(b(0), flag ? 0.5 : -0.5, 1.0);
    var t3 = flag ? stan::math::normal_lpdf<false>(b(1), b(0), 1.0)
                  : stan::math::normal_lpdf<false>(b(1), 0.0, 1.0);
    var acc = ((t1 + t2) + t3);
    acc.grad();
    const std::string tag = "udf f" + std::to_string(flag);
    expect_ulp(tag + " lp", lp, acc.val(), 1);
    for (int i = 0; i < 3; ++i)
      expect_eq(tag + " g" + std::to_string(i), grad[i], b(i).adj());
    stan::math::recover_memory();
  }

  test_fixture_constants();

  // Transformed-data While loop with a short-circuit guard, append_row.
  {
    DataMap d;
    d.set_int("N", 4);
    d.set_real_array("y", {2.0, 1.5, -1.0, 3.0});
    CompiledModel lm = compile_model(slurp("tests/fixtures/tdext.mir"), d);
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.3;
    double g = 0, lp = lex.gradient(&g);

    // c = 2 (first two positive), s = sum of y twice + c + sum of A col 1
    // where A[j] = [j, j] (row writes into a matrix).
    double s = 0;
    const double yv[4] = {2.0, 1.5, -1.0, 3.0};
    for (int rep = 0; rep < 2; ++rep)
      for (double v : yv) s += v;
    s += 2.0;
    double colsum = 0;
    for (int j = 1; j <= 4; ++j) colsum += j;
    s += colsum;
    using stan::math::var;
    var mu = 0.3;
    var acc = stan::math::normal_lpdf<false>(mu, s, 1.0);
    acc.grad();
    expect_eq("tdext lp", lp, acc.val());
    expect_eq("tdext dmu", g, mu.adj());
    stan::math::recover_memory();
  }

  // Transformed-data use of fmax/fmin/inv/inv_logit: the function
  // vocabulary must be the same one the ODE-side interpreter accepts.
  {
    DataMap d;
    d.set_real("a", 1.25);
    d.set_real("b", -0.5);
    CompiledModel lm = compile_model(slurp("tests/fixtures/tdvocab.mir"), d);
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.3;
    double g = 0;
    const double lp = lex.gradient(&g);

    const double m = std::fmax(1.25, -0.5) + std::fmin(1.25, -0.5) +
                     stan::math::inv(-0.5) + stan::math::inv_logit(1.25);
    // The four the register-machine compiler knew and the interpreter did
    // not. The compiled path falls back to the interpreter, so the
    // interpreter's vocabulary has to cover the compiler's.
    const double dens = stan::math::inv_gamma_lpdf(1.5, 2, 3) +
                        stan::math::weibull_lpdf(1.5, 2, 3) +
                        stan::math::logistic_lpdf(0.25, 0, 1) +
                        stan::math::double_exponential_lpdf(0.25, 0, 1);
    using stan::math::var;
    var mu = 0.3;
    var acc = stan::math::normal_lpdf<false>(mu, m + dens, 1.0);
    acc.grad();
    expect_eq("tdvocab lp", lp, acc.val());
    expect_eq("tdvocab dmu", g, mu.adj());
    stan::math::recover_memory();
  }

  // Deep array literals in transformed data have to land in a slot with the
  // same layout the JSON reader gives a data-block array of the same shape.
  // Rank 2 cannot tell the two apart -- an array-of-arrays and a matrix share
  // a flattening -- so the disagreement only shows from rank 3 down, where a
  // literal reached its slot with the trailing two extents swapped: a wrong
  // log density and wrong gradients, no error and no NaN.
  {
    DataMap d = DataMap::from_json(R"({
      "d2": [[11.0,12.0],[21.0,22.0]],
      "d3": [[[111.0,112.0],[121.0,122.0]],[[211.0,212.0],[221.0,222.0]]],
      "d4": [[[[1111.0,1112.0],[1121.0,1122.0]],
              [[1211.0,1212.0],[1221.0,1222.0]]],
             [[[2111.0,2112.0],[2121.0,2122.0]],
              [[2211.0,2212.0],[2221.0,2222.0]]]],
      "dvv": [[[111.0,112.0,113.0],[121.0,122.0,123.0]],
              [[211.0,212.0,213.0],[221.0,222.0,223.0]]],
      "dm": [[[111.0,112.0,113.0],[121.0,122.0,123.0]],
             [[211.0,212.0,213.0],[221.0,222.0,223.0]]]
    })");
    CompiledModel lm = compile_model(slurp("tests/fixtures/ndlit.mir"), d);
    Executor lex(std::move(lm.program));
    const double q[3] = {0.3, 0.5, -0.25};
    for (int i = 0; i < 3; ++i) lex.params_data()[i] = q[i];
    double grad[3] = {0, 0, 0};
    const double lp = lex.gradient(grad);

    // Every element of both the literal and the data holds its own decimal
    // index code, and each is weighted by that same code, so the reference is
    // a sum of squares and any permutation of a layout moves it. Codes are
    // small integers: the sums are exact, and expect_eq can be exact too.
    double wt = 0, s3 = 0;
    for (int i = 1; i <= 2; ++i)
      for (int j = 1; j <= 2; ++j) {
        const double c2 = 10 * i + j;
        wt += c2 * c2;
        for (int k = 1; k <= 2; ++k) {
          const double c3 = 100 * i + 10 * j + k;
          wt += c3 * c3;
          s3 += c3 * c3;
          for (int l = 1; l <= 2; ++l) {
            const double c4 = 1000 * i + 100 * j + 10 * k + l;
            wt += c4 * c4;
          }
        }
        for (int k = 1; k <= 3; ++k) {
          const double c = 100 * i + 10 * j + k;
          wt += 2 * c * c;  // the array of vectors and the array of matrices
        }
      }
    // literal minus data, element by element: zero only if both paths agree.
    expect_eq("ndlit ddiff", grad[0], 0.0);
    expect_eq("ndlit dwt", grad[1], wt);
    // The interpreter's own N-D read of the literal, inside transformed data.
    expect_eq("ndlit ds3", grad[2], s3);
    expect_eq("ndlit lp", lp, wt * q[1] + s3 * q[2]);
  }

  // Three while loops in the log density, one of them followed by gathers.
  {
    const DataMap d =
        DataMap::from_json(slurp("tests/fixtures/whileloop.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/whileloop.mir"), d);
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.1;
    double grad = 0;
    const double lp = lex.gradient(&grad);
    // N = 4 iterations in the integer loop, then ceil(N / 2) iterations in
    // the real loop whose data-only update controls its next condition. The
    // Integer division truncates 5 to 2 and then 1 in the third loop. The
    // final four terms come from gathering two rows with an integer array
    // populated by indexed assignments.
    const double sum = 1 + 2 + 3 + 4 + 2 + 2 + 1 + 4;
    expect_ulp("while lp", lp, -0.5 * 0.1 * 0.1 + sum * 0.1);
    expect_eq("while grad", grad, -0.1 + sum);

    // A long trip count still compiles: lowering has no compile-time
    // iteration cap. The model is intentionally not run, because this
    // assertion is about compilation rather than a million-step evaluation.
    DataMap long_d;
    long_d.set_int("N", 1000001);
    bool long_compiles = true;
    try {
      (void)compile_model(slurp("tests/fixtures/whileloop.mir"), long_d);
    } catch (const std::exception&) {
      long_compiles = false;
    }
    check(long_compiles,
          "long while lowers without a compile-time iteration cap");
  }

  // The matrix vocabulary used by ctsem remains inside a genuinely runtime
  // while: no compile-time unroll participates in either the value or the
  // reverse pass.  Pin the shared register-program implementation against
  // the same Stan Math calls, and exercise it again through write_array.
  {
    CompiledModel cm = compile_model(
        slurp("tests/fixtures/structured_matrix_ops.mir"), DataMap());
    const double point[5] = {0.5, 0.2, -0.1, 0.3, 0.4};
    Executor ex(cm.program);
    for (int i = 0; i < 5; ++i) ex.params_data()[i] = point[i];
    double gradient[5] = {};
    const double lp = ex.gradient(gradient);

    using stan::math::var;
    var theta = point[0];
    Eigen::Matrix<var, -1, -1> x(2, 2);
    for (int i = 0; i < 4; ++i) x.data()[i] = point[i + 1];
    const Eigen::Matrix<var, -1, -1> a =
        stan::math::add_diag(stan::math::crossprod(x), 2.0);
    Eigen::RowVector2d diagonal;
    diagonal << 2.0, 3.0;
    const Eigen::Matrix<var, -1, -1> row_diag =
        stan::math::add_diag(stan::math::crossprod(x), diagonal);
    const Eigen::Matrix<var, -1, -1> e = stan::math::matrix_exp(-a);
    const Eigen::Matrix<var, -1, -1> solved = stan::math::mdivide_left(a, x);
    const Eigen::Matrix<var, -1, -1> right_spd =
        stan::math::mdivide_right_spd(x, a);
    const Eigen::Matrix<var, -1, -1> q = stan::math::quad_form_sym(a, x);
    const Eigen::Matrix<var, -1, -1> tc = stan::math::tcrossprod(x);
    var score = e(0, 0) - 0.7 * e(1, 0) + 1.3 * solved(0, 1) +
                0.6 * right_spd(1, 0) + 0.4 * q(1, 1) - 0.2 * tc(0, 1) +
                0.05 * row_diag(1, 1);
    var reference = theta + score;
    reference.grad();
    expect_ulp("structured matrix ops lp", lp, reference.val());
    expect_eq("structured matrix ops theta gradient", gradient[0], 1.0);
    // Chains matrix_exp with the solve and quad_form_sym native pullbacks;
    // each reassociates or runs a different algorithm than the reference
    // tape, so the combined gradient needs a wider stated budget.
    for (int i = 0; i < 4; ++i)
      expect_ulp("structured matrix ops gradient " + std::to_string(i),
                 gradient[i + 1], x.data()[i].adj(), 40);
    stan::math::recover_memory();

    double repeated[5] = {};
    expect_eq("structured matrix ops repeated lp", ex.gradient(repeated), lp);
    for (int i = 0; i < 5; ++i)
      expect_eq("structured matrix ops repeated gradient " + std::to_string(i),
                repeated[i], gradient[i]);

    check(cm.write_array && !cm.write_array->truncated,
          "structured matrix ops write_array compiled");
    if (cm.write_array && !cm.write_array->truncated) {
      Executor wex(std::move(cm.write_array->program));
      for (int i = 0; i < 5; ++i) wex.params_data()[i] = point[i];
      wex.run_forward_only();
      bool found = false;
      for (const auto& column : cm.write_array->columns) {
        if (column.name != "score") continue;
        found = true;
        expect_ulp("structured matrix ops write_array score",
                   wex.value_ptr(column.slot)[0], lp - point[0]);
      }
      check(found, "structured matrix ops has score column");
    }
  }

  // Matrix block assignment through index lists. ridx repeats index 2, so
  // the cell it names twice must hold the value written last.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/matblockassign.json"));
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/matblockassign.mir"), d);
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.1;
    double grad = 0;
    const double lp = lex.gradient(&grad);
    // Surviving cells: b[3,1], b[2,1], b[3,2], b[2,2], 7 and 8, times theta.
    const double total = 5.0 + 3.0 + 6.0 + 4.0 + 7.0 + 8.0;
    expect_ulp("matrix block assignment lp", lp,
               -0.5 * 0.1 * 0.1 + total * 0.1);
    expect_eq("matrix block assignment grad", grad, -0.1 + total);
  }

  // Model-block UDFs on parameters, inlined: scalar chain, vector return,
  // statement body with local accumulator + loop.
  {
    DataMap d;
    d.set_int("N", 3);
    d.set_real_array("y", {1.1, -0.4, 2.2});
    CompiledModel lm = compile_model(slurp("tests/fixtures/udflp.mir"), d);
    check(lm.n_unconstrained == 4, "udflp 4 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[4] = {0.7, 0.2, -1.1, 0.9};
    for (int i = 0; i < 4; ++i) lex.params_data()[i] = q[i];
    double grad[4] = {0, 0, 0, 0};
    const double lp = lex.gradient(grad);

    using stan::math::var;
    var mu = q[0];
    Eigen::Matrix<var, -1, 1> dv(3);
    dv << q[1], q[2], q[3];
    const double yarr[3] = {1.1, -0.4, 2.2};
    Eigen::Map<const Eigen::VectorXd> ym(yarr, 3);
    var af = mu * 2.0 + 0.5;
    var t1 = stan::math::normal_lpdf<false>(ym, af, 1.0);
    Eigen::Matrix<var, -1, 1> hv = stan::math::divide(dv, 2.0);
    var t2 = stan::math::normal_lpdf<false>(hv, 0.0, 1.0);
    var s = 0.0;
    for (int i = 0; i < 3; ++i) s = s + dv(i);
    var t3 = stan::math::normal_lpdf<false>(s / 2.0, 0.0, 1.0);
    var acc = ((t1 + t2) + t3);
    acc.grad();
    expect_true_lp("udflp lp", lp, -9.700069732432709007055063, 1);
    expect_eq("udflp gmu", grad[0], mu.adj());
    for (int i = 0; i < 3; ++i)
      expect_eq("udflp gd" + std::to_string(i), grad[1 + i], dv(i).adj());
    stan::math::recover_memory();
  }

  // A write-array UDF may derive a local integer extent from the logical
  // shape of a parameter argument before using it in loop bounds and local
  // declarations.  The speculative runtime-control scan must follow those
  // scalar-int bindings in statement order instead of looking through the
  // whole block with an empty local environment.
  {
    DataMap d;
    d.set_int("D", 2);
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/udf_local_shape.mir"), d);
    check(lm.write_array && !lm.write_array->truncated,
          "UDF local shape write_array compiled");
    if (lm.write_array && !lm.write_array->truncated) {
      Executor wex(std::move(lm.write_array->program));
      const double q[4] = {0.25, -0.5, 0.75, -0.2};
      for (int i = 0; i < 4; ++i) wex.params_data()[i] = q[i];
      wex.run_forward_only();
      const double expected[4] = {1.25, -0.5, 0.75, -0.2};
      bool found = false;
      for (const auto& column : lm.write_array->columns) {
        if (column.name != "copied") continue;
        found = true;
        check(column.len == 4, "UDF local shape copied matrix width");
        const double* value = wex.value_ptr(column.slot);
        for (int i = 0; i < 4; ++i)
          expect_eq("UDF local shape write_array " + std::to_string(i),
                    value[i], expected[i]);
      }
      check(found, "UDF local shape has copied matrix");
    }
  }

  // Both arms of a runtime UDF condition return, and one arm mutates a local
  // before returning it.  Lower the arm effects and the returned value as
  // separate structured joins so value, gradients, and write_array all take
  // the same path as the generated C++.
  {
    CompiledModel cm = compile_model(
        slurp("tests/fixtures/udf_conditional_return.mir"), DataMap());
    const double points[2][2] = {{0.5, -0.2}, {-0.5, -0.2}};
    const double want_lp[2] = {1.3, -0.7};
    const double want_grad[2][2] = {{3.0, 1.0}, {1.0, 1.0}};
    for (int point = 0; point < 2; ++point) {
      Executor ex(cm.program);
      for (int i = 0; i < 2; ++i) ex.params_data()[i] = points[point][i];
      double gradient[2] = {};
      expect_eq("conditional UDF return lp " + std::to_string(point),
                ex.gradient(gradient), want_lp[point]);
      for (int i = 0; i < 2; ++i)
        expect_eq("conditional UDF return gradient " + std::to_string(point) +
                      "." + std::to_string(i),
                  gradient[i], want_grad[point][i]);
    }
    check(cm.write_array && !cm.write_array->truncated,
          "conditional UDF return write_array compiled");
    if (cm.write_array && !cm.write_array->truncated) {
      Executor wex(std::move(cm.write_array->program));
      wex.params_data()[0] = points[0][0];
      wex.params_data()[1] = points[0][1];
      wex.run_forward_only();
      bool found = false;
      for (const auto& column : cm.write_array->columns) {
        if (column.name != "chosen") continue;
        found = true;
        const double* value = wex.value_ptr(column.slot);
        expect_eq("conditional UDF return write_array 0", value[0], 1.0);
        expect_eq("conditional UDF return write_array 1", value[1], 0.3);
      }
      check(found, "conditional UDF return has chosen vector");
    }
  }

  // Overloaded user functions (issue #125): stanc3 keeps every overload of
  // cox_lccdf under the same fdname, and --O1 inlines the lcdf wrapper so
  // log_prob calls both the vector and the scalar overload directly.
  // Resolution must go by argument type, not last-definition-wins.
  {
    DataMap d = DataMap::from_json(
        R"({"N": 3, "Y": [1.0, 2.0, 3.0], "bhaz": [0.4, 0.5, 0.6],
            "cbhaz": [0.2, 0.3, 0.4]})");
    CompiledModel lm = compile_model(slurp("tests/fixtures/overload.mir"), d);
    check(lm.n_unconstrained == 1, "overload 1 unconstrained");
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.7;
    double grad[1] = {0};
    const double lp = lex.gradient(grad);

    using stan::math::var;
    var alpha = 0.7;
    Eigen::VectorXd bh(3), cb(3);
    bh << 0.4, 0.5, 0.6;
    cb << 0.2, 0.3, 0.4;
    Eigen::Matrix<var, -1, 1> mu = alpha * bh;
    var acc = -stan::math::dot_product(cb, mu) +
              stan::math::log1m_exp(-cb(0) * alpha) +
              stan::math::normal_lpdf<false>(alpha, 0.0, 1.0);
    acc.grad();
    expect_ulp("overload lp", lp, acc.val());
    // alpha collects adjoints from three terms; the program and the var tape
    // associate that sum differently, so this is a few-ulp comparison.
    check(std::fabs(grad[0] - alpha.adj()) < 1e-12,
          "overload galpha " + std::to_string(grad[0]) + " vs " +
              std::to_string(alpha.adj()));
    stan::math::recover_memory();
  }

  // The same resolution inside a parameter bound, which transform_inits
  // carries a second time as the transform to invert.
  {
    DataMap d = DataMap::from_json(R"({"N": 2, "y": [0.25, 3.0]})");
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/overload_bound.mir"), d);
    check(lm.n_unconstrained == 2, "overload bound 2 unconstrained");
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.3;
    lex.params_data()[1] = -0.4;
    double grad[2] = {0, 0};
    const double lp = lex.gradient(grad);

    using stan::math::var;
    var u0 = 0.3, u1 = -0.4;
    var acc = 0;
    var mu = stan::math::lb_constrain(u0, 0.25 - 1, acc);
    var nu = stan::math::lb_constrain(u1, 0.5 - 1, acc);
    acc += stan::math::normal_lpdf<false>(mu, 0.0, 1.0) +
           stan::math::normal_lpdf<false>(nu, 0.0, 1.0);
    acc.grad();
    expect_ulp("overload bound lp", lp, acc.val());
    expect_ulp("overload bound gmu", grad[0], u0.adj());
    expect_ulp("overload bound gnu", grad[1], u1.adj());
    stan::math::recover_memory();

    check(lm.transform_inits && lm.transform_inits->interp,
          "overload bound has transform_inits");
    if (lm.transform_inits && lm.transform_inits->interp) {
      DataMap::Entry mu_init, nu_init;
      mu_init.r = {1.5};
      nu_init.r = {2.0};
      const std::vector<double> free =
          lm.transform_inits->interp->eval({{"mu", mu_init}, {"nu", nu_init}});
      check(free.size() == 2, "overload bound unconstrains two values");
      if (free.size() == 2) {
        expect_ulp("overload bound free mu", free[0], std::log(1.5 - -0.75));
        expect_ulp("overload bound free nu", free[1], std::log(2.0 - -0.5));
      }
    }
  }

  // Data-dependent gather width (issue #133): the same program gathers a
  // slice whose length transformed data computes from the data. Nev > 0 is
  // an ordinary gather; Nev == 0 must compile and contribute exactly zero
  // to lp and the gradient.
  {
    const double yv[4] = {1.5, -0.5, 2.0, 0.25};
    const double q[4] = {0.3, -0.8, 0.1, 0.6};
    for (int empty = 0; empty < 2; ++empty) {
      DataMap d;
      d.set_int("N", 4);
      d.set_real_array("Y", {yv[0], yv[1], yv[2], yv[3]});
      d.set_int_array("cens", empty ? std::vector<int>{1, 1, 1, 1}
                                    : std::vector<int>{0, 1, 0, 1});
      CompiledModel lm =
          compile_model(slurp("tests/fixtures/emptygather.mir"), d);
      check(lm.n_unconstrained == 4, "emptygather 4 unconstrained");
      Executor lex(std::move(lm.program));
      for (int i = 0; i < 4; ++i) lex.params_data()[i] = q[i];
      double grad[4] = {0, 0, 0, 0};
      const double lp = lex.gradient(grad);

      using stan::math::var;
      Eigen::Matrix<var, -1, 1> mu(4);
      mu << q[0], q[1], q[2], q[3];
      var acc = 0.0;
      if (!empty) {
        Eigen::Matrix<var, -1, 1> mg(2);
        mg << mu(0) * 2.0, mu(2) * 2.0;
        Eigen::VectorXd yg(2);
        yg << yv[0], yv[2];
        acc += stan::math::dot_product(yg, stan::math::exp(mg)) +
               stan::math::sum(mg);
      }
      acc += stan::math::normal_lpdf<false>(mu, 0.0, 1.0);
      acc.grad();
      const std::string tag = empty ? "emptygather empty" : "emptygather full";
      expect_ulp(tag + " lp", lp, acc.val());
      for (int i = 0; i < 4; ++i)
        check(std::fabs(grad[i] - mu(i).adj()) < 1e-12,
              tag + " g" + std::to_string(i));
      stan::math::recover_memory();
    }
  }

  // An empty int data array as a gather index: JSON [] must stay
  // integer-typed, the empty density term must contribute nothing, and the
  // generated quantity over the empty gather must write 0.
  {
    const double yv[4] = {1.5, -0.5, 2.0, 0.25};
    for (int empty = 0; empty < 2; ++empty) {
      DataMap d = DataMap::from_json(
          empty ? R"({"M": 0, "idx": [], "Y": [1.5, -0.5, 2.0, 0.25]})"
                : R"({"M": 2, "idx": [3, 1], "Y": [1.5, -0.5, 2.0, 0.25]})");
      CompiledModel lm = compile_model(slurp("tests/fixtures/emptyidx.mir"), d);
      Executor lex(std::move(lm.program));
      lex.params_data()[0] = 0.4;
      double grad[1] = {0};
      const double lp = lex.gradient(grad);

      using stan::math::var;
      var mu = 0.4;
      var acc = stan::math::normal_lpdf<false>(mu, 0.0, 2.0);
      if (!empty) {
        Eigen::Matrix<var, -1, 1> yg(2);
        yg << yv[2], yv[0];
        acc += stan::math::normal_lpdf<false>(yg, mu, 1.0);
      }
      acc.grad();
      const std::string tag = empty ? "emptyidx empty" : "emptyidx full";
      expect_ulp(tag + " lp", lp, acc.val());
      check(std::fabs(grad[0] - mu.adj()) < 1e-12, tag + " grad");
      stan::math::recover_memory();
      check(lm.write_array && !lm.write_array->truncated,
            tag + " write_array compiled");
      if (lm.write_array && !lm.write_array->truncated) {
        Executor wex(std::move(lm.write_array->program));
        wex.params_data()[0] = 0.4;
        wex.run_forward_only();
        bool found = false;
        for (const auto& col : lm.write_array->columns) {
          if (col.name != "gsum") continue;
          found = true;
          check(*wex.value_ptr(col.slot) == (empty ? 0.0 : yv[2] + yv[0]),
                tag + " gsum value");
        }
        check(found, tag + " has gsum");
      }
    }
  }

  // Data-dependent range bounds: hi < lo is an empty slice under CmdStan's
  // rvalue semantics, whatever the endpoints, on the array, vector, and
  // matrix row-range paths alike.
  {
    for (int empty = 0; empty < 2; ++empty) {
      DataMap d = DataMap::from_json(
          empty ? R"({"K": 0, "lo": 5, "hi": 2, "Y": [1.5, -0.5, 2.0, 0.25],
                      "Zm": [[1, 5], [2, 6], [3, 7], [4, 8]]})"
                : R"({"K": 2, "lo": 2, "hi": 3, "Y": [1.5, -0.5, 2.0, 0.25],
                      "Zm": [[1, 5], [2, 6], [3, 7], [4, 8]]})");
      CompiledModel lm =
          compile_model(slurp("tests/fixtures/rangeclamp.mir"), d);
      Executor lex(std::move(lm.program));
      lex.params_data()[0] = -0.3;
      double grad[1] = {0};
      const double lp = lex.gradient(grad);

      using stan::math::var;
      var mu = -0.3;
      var acc = stan::math::normal_lpdf<false>(mu, 0.0, 2.0);
      if (empty) {
        // sum over an empty slice is 0 on the array and matrix paths; the
        // empty vector slice contributes nothing at all.
        acc += stan::math::normal_lpdf<false>(0.0, mu, 1.0) * 2.0;
      } else {
        acc += stan::math::normal_lpdf<false>(1.0 + 2.0, mu, 1.0);
        Eigen::Matrix<var, -1, 1> yg(2);
        yg << -0.5, 2.0;
        acc += stan::math::normal_lpdf<false>(yg, mu, 1.0);
        acc += stan::math::normal_lpdf<false>(1.0 + 2.0, mu, 1.0);
      }
      acc.grad();
      const std::string tag = empty ? "rangeclamp empty" : "rangeclamp full";
      expect_ulp(tag + " lp", lp, acc.val());
      check(std::fabs(grad[0] - mu.adj()) < 1e-12, tag + " grad");
      stan::math::recover_memory();
    }
  }

  // Index bounds are data, so the lowering must reject an out-of-bounds
  // index at bind time, or emit the std::out_of_range CmdStan throws at
  // runtime; the silent alternative is reading a neighboring arena slot.
  // hi < lo ranges stay empty. One fixture; the base dataset is in bounds
  // and each violation overrides one index.
  {
    const auto base_data = [] {
      DataMap d = DataMap::from_json(
          R"({"k": 2, "idx": [1, 4], "lo": 2, "hi": 3, "i1": 1, "j1": 2,
              "rl": 2, "rh": 3, "m": 3, "Y": [1.5, -0.5, 2.0, 0.25],
              "Zm": [[1, 5], [2, 6], [3, 7], [4, 8]]})");
      return d;
    };
    const std::string mir = slurp("tests/fixtures/oob.mir");

    const auto reference = [&](bool rows_empty, double q) {
      using stan::math::var;
      var mu = q;
      const double yv[4] = {1.5, -0.5, 2.0, 0.25};
      const double zm[4][2] = {{1, 5}, {2, 6}, {3, 7}, {4, 8}};
      Eigen::Matrix<var, -1, 1> v(4);
      for (int i = 0; i < 4; ++i) v(i) = yv[i] + mu;
      Eigen::Matrix<var, -1, -1> M(4, 2);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) M(i, j) = zm[i][j] + mu;
      var acc = stan::math::normal_lpdf<false>(v(1), 0.0, 1.0);
      Eigen::Matrix<var, -1, 1> vg(2);
      vg << v(0), v(3);
      acc += stan::math::normal_lpdf<false>(vg, 0.0, 1.0);
      Eigen::Matrix<var, -1, 1> vs(2);
      vs << v(1), v(2);
      acc += stan::math::normal_lpdf<false>(vs, 0.0, 1.0);
      acc += stan::math::normal_lpdf<false>(M(0, 0) + M(0, 1), 0.0, 1.0);
      acc += stan::math::normal_lpdf<false>(
          M(0, 1) + M(1, 1) + M(2, 1) + M(3, 1), 0.0, 1.0);
      if (rows_empty) {
        // sum over the empty row range is 0 on both terms.
        acc += stan::math::normal_lpdf<false>(0.0, 0.0, 1.0) * 2.0;
      } else {
        acc += stan::math::normal_lpdf<false>(
            M(1, 0) + M(2, 0) + M(1, 1) + M(2, 1), 0.0, 1.0);
        acc += stan::math::normal_lpdf<false>(M(1, 1) + M(2, 1), 0.0, 1.0);
      }
      acc += stan::math::normal_lpdf<false>(3.0, 0.0, 1.0);  // tds = xs[3]
      acc += stan::math::normal_lpdf<false>(mu, 0.0, 2.0);
      return acc;
    };

    const auto run_case = [&](DataMap d, bool rows_empty,
                              const std::string& tag) {
      CompiledModel lm = compile_model(mir, d);
      Executor lex(std::move(lm.program));
      lex.params_data()[0] = 0.35;
      double grad[1] = {0};
      const double lp = lex.gradient(grad);
      using stan::math::var;
      var acc = reference(rows_empty, 0.35);
      acc.grad();
      expect_ulp(tag + " lp", lp, acc.val());
      stan::math::recover_memory();
    };
    run_case(base_data(), false, "oob ctrl");
    {
      DataMap d = base_data();
      d.set_int("rl", 5);
      d.set_int("rh", 2);
      run_case(std::move(d), true, "oob rows-empty");
    }

    const auto rejects = [&](const DataMap& d, const std::string& tag,
                             const char* message = "out of bounds") {
      try {
        CompiledModel lm = compile_model(mir, d);
        Executor lex(std::move(lm.program));
        lex.params_data()[0] = 0.35;
        double grad[1] = {0};
        try {
          lex.gradient(grad);
        } catch (const std::out_of_range& ex) {
          stan::math::recover_memory();
          return std::string(ex.what()).find(message) != std::string::npos;
        }
        stan::math::recover_memory();
      } catch (const std::exception& ex) {
        if (std::string(ex.what()).find(message) != std::string::npos)
          return true;
        std::printf("  %s threw without '%s': %s\n", tag.c_str(), message,
                    ex.what());
      }
      return false;
    };
    const auto expect_oob = [&](const char* name, long v,
                                const std::string& tag,
                                const char* message = "out of bounds") {
      DataMap d = base_data();
      d.set_int(name, v);
      check(rejects(d, tag, message), tag + " rejected");
    };
    expect_oob("k", 7, "oob v[7]", "accessing element out of range");
    expect_oob("hi", 9, "oob v[2:9]",
               "vector[min_max] max indexing: accessing element out of range. "
               "index 9 out of range");
    expect_oob("i1", 5, "oob M[5]", "accessing element out of range");
    expect_oob("j1", 5, "oob M[:,5]", "accessing element out of range");
    expect_oob("rh", 9, "oob M[2:9]",
               "matrix[min_max] max row indexing: accessing element out of "
               "range. index 9 out of range");
    expect_oob("m", 9, "oob interp xs[9]",
               "array[uni, ...] index: accessing element out of range. index "
               "9 out of range");
    {
      DataMap d = base_data();
      d.set_int_array("idx", {1, 9});
      check(rejects(d, "oob v[[1,9]]", "accessing element out of range"),
            "oob v[[1,9]] rejected");
    }
  }

  // Index forms on parameters: gather, Between read/write, matrix row and
  // column slices, column writes.
  {
    DataMap d = DataMap::from_json(R"({"N": 4, "idx": [2, 1, 3, 2]})");
    CompiledModel lm = compile_model(slurp("tests/fixtures/idx.mir"), d);
    check(lm.n_unconstrained == 9, "idx 9 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[9] = {0.5, -0.7, 1.2,                   // v
                         0.1, -0.3, 0.6, 0.9, -1.1, 0.2};  // M col-major
    for (int i = 0; i < 9; ++i) lex.params_data()[i] = q[i];
    double grad[9];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> v(3);
    v << q[0], q[1], q[2];
    Eigen::Matrix<var, -1, 1> M(6);  // col-major flat
    for (int i = 0; i < 6; ++i) M(i) = q[3 + i];
    const int idx[4] = {2, 1, 3, 2};
    Eigen::Matrix<var, -1, 1> g(4);
    for (int k = 0; k < 4; ++k) g(k) = v(idx[k] - 1);
    Eigen::Matrix<var, -1, 1> w(2);
    w << v(1), v(2);
    Eigen::Matrix<var, -1, 1> row1(3), col3(2), lcol2(2), v12(2);
    row1 << M(0), M(2), M(4);  // row 1 of 2x3 col-major: stride 2
    col3 << M(4), M(5);        // column 3: offset 4
    lcol2 = w;                 // L[:,2] = w
    v12 << v(0), v(1);
    var t1 = stan::math::normal_lpdf<false>(g, 0.0, 1.0);
    var t2 = stan::math::normal_lpdf<false>(v12, 0.0, 2.0);
    var t3 = stan::math::normal_lpdf<false>(row1, 0.0, 1.0);
    var t4 = stan::math::normal_lpdf<false>(col3, 0.0, 3.0);
    var t5 = stan::math::normal_lpdf<false>(lcol2, 0.0, 2.0);
    var t6 = stan::math::normal_lpdf<false>(w, 1.0, 1.0);
    var acc = (((((t1 + t2) + t3) + t4) + t5) + t6);
    acc.grad();
    expect_eq("idx lp", lp, acc.val());
    for (int i = 0; i < 3; ++i)
      expect_eq("idx gv" + std::to_string(i), grad[i], v(i).adj());
    // t4 = normal_lpdf(col3, 0, 3) is fused into stdlib normal.stan (exact
    // division -0.2 / 9 = -1/45, 0 ULP from truth, 1 ULP from Stan Math's
    // (0.2 * inv(3)) * inv(3)).
    for (int i = 0; i < 6; ++i)
      expect_ulp("idx gM" + std::to_string(i), grad[3 + i], M(i).adj(), 1);
    stan::math::recover_memory();
  }

  // stanc3's partial evaluator rewrites x[a:N] to an Upfrom index when N is
  // x's declared extent. Upfrom must lower exactly like Between(a, extent),
  // both on a declared local and on a UDF's unsized formal.
  {
    CompiledModel upfrom_model =
        compile_model(slurp("tests/fixtures/slice_upfrom_o0.mir"), DataMap{});
    CompiledModel between_model =
        compile_model(slurp("tests/fixtures/slice_between_o0.mir"), DataMap{});
    check(same_program(upfrom_model, between_model),
          "v[k:] and v[k:N] on a declared vector lower identically");
  }
  {
    DataMap d = DataMap::from_json(
        R"({"N": 3, "K": 3, "flag": 0, )"
        R"("W": [[1.0, 2.0, 4.0], [1.0, 0.5, 2.0], [1.0, -1.0, 6.0]]})");
    std::string between_mir = slurp("tests/fixtures/udf.mir");
    mir::Program upfrom_program = decode_program(between_mir);
    check(rewrite_udf_rows_slice_to_upfrom(upfrom_program) == 2,
          "udf fixture has two W[1:rows(W), k] slices to rewrite");
    CompiledModel upfrom_model =
        compile_model(portable_writer::write_portable(upfrom_program), d);
    CompiledModel between_model = compile_model(between_mir, d);
    check(same_program(upfrom_model, between_model),
          "W[k:] and W[k:rows(W)] on a UDF formal lower identically");
  }

  // A gathered container remains an ordinary program value for downstream
  // arithmetic. Duplicate selectors must accumulate through the gather's
  // scatter-add backward rather than overwrite the repeated source entry.
  {
    DataMap d;
    d.set_int_array("idx", {5, 2, 2});
    CompiledModel gm =
        compile_model(slurp("tests/fixtures/viewa_outer_gather.mir"), d);
    Executor gex(std::move(gm.program));
    const double q[5] = {0.25, -0.5, 0.75, -1.0, 1.5};
    for (int i = 0; i < 5; ++i) gex.params_data()[i] = q[i];
    double gradient[5] = {};
    expect_eq("duplicate outer gather lp", gex.gradient(gradient),
              q[4] + 110.0 * q[1]);
    const double want_gradient[5] = {0.0, 110.0, 0.0, 0.0, 1.0};
    for (int i = 0; i < 5; ++i)
      expect_eq("duplicate outer gather g" + std::to_string(i), gradient[i],
                want_gradient[i]);
  }

  // A logical view belongs to the name binding, not to the flat parameter
  // slot it aliases. M, r, v, and q are simultaneously live here and all
  // share storage with different matrix/vector labels.
  {
    try {
      DataMap d;
      d.set_real_array("A", {1.0, 3.0, 2.0, 4.0}, {2, 2});
      d.set_real_array("y", {0.5, -0.25}, {2});
      CompiledModel lm =
          compile_model(slurp("tests/fixtures/viewalias.mir"), d);
      check(lm.n_unconstrained == 6, "viewalias 6 unconstrained");
      Executor lex(std::move(lm.program));
      const double points[2][6] = {{0.25, -0.5, 0.75, -1.0, 1.25, -1.5},
                                   {-0.25, 0.5, -0.75, 1.0, -1.25, 1.5}};
      for (int c = 0; c < 2; ++c) {
        const double* q = points[c];
        for (int i = 0; i < 6; ++i) lex.params_data()[i] = q[i];
        double grad[6] = {0, 0, 0, 0, 0, 0};
        const double lp = lex.gradient(grad);

        // M is 2x3 column-major. Its first row is q[0], q[2] + q[5],
        // q[4] after the indexed update, while the still-live flat v alias
        // remains q. D pins provenance after a parameter element write.
        // E pins both parameter-dependent whole-assignment arms while
        // retaining its matrix shape. B is updated from a data-only
        // reduction and must remain eligible as normal_id_glm's data matrix.
        // All inputs are binary fractions, so this independent closed form
        // and its full gradient are exact.
        const double aq0 = std::abs(q[0]);
        const double r0 = 0.5 - (q[0] + 3.0 * q[1]);
        const double r1 = -0.25 - (3.0 * q[0] + 4.0 * q[1]);
        const double want_lp =
            q[0] * q[0] + (q[2] + q[5]) * q[1] + q[4] * q[2] +
            2.0 * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] +
                   q[4] * q[4] + q[5] * q[5]) +
            4.0 * q[0] + 4.0 * q[1] + q[0] * q[1] +
            aq0 * (4.0 * q[0] + 6.0 * q[1]) - 0.5 * r0 * r0 - 0.5 * r1 * r1;
        const double e_g0 =
            q[0] > 0 ? 8.0 * q[0] + 6.0 * q[1] : -8.0 * q[0] - 6.0 * q[1];
        const double want_grad[6] = {
            6.0 * q[0] + 4.0 + q[1] + e_g0 + r0 + 3.0 * r1,
            4.0 * q[1] + q[2] + q[5] + 4.0 + q[0] + 6.0 * aq0 + 3.0 * r0 +
                4.0 * r1,
            4.0 * q[2] + q[1] + q[4],
            4.0 * q[3],
            4.0 * q[4] + q[2],
            4.0 * q[5] + q[1]};
        const std::string tag = "viewalias" + std::to_string(c);
        expect_eq(tag + " lp", lp, want_lp);
        for (int i = 0; i < 6; ++i)
          expect_eq(tag + " g" + std::to_string(i), grad[i], want_grad[i]);
      }

      // The same logical matrix alias must survive the separately lowered
      // write_array program used for transformed-parameter CSV columns.
      check(lm.write_array && !lm.write_array->truncated,
            "viewalias write_array compiled");
      if (lm.write_array && !lm.write_array->truncated) {
        Executor wex(std::move(lm.write_array->program));
        for (int i = 0; i < 6; ++i) wex.params_data()[i] = points[0][i];
        wex.run_forward_only();
        bool found_w = false;
        for (const auto& col : lm.write_array->columns) {
          if (col.name != "W") continue;
          found_w = true;
          check(col.naming == CompiledModel::ParamView::Naming::Matrix &&
                    col.rows == 2,
                "viewalias write_array matrix metadata");
          const double* w = wex.value_ptr(col.slot);
          for (int i = 0; i < 6; ++i)
            expect_eq("viewalias write W" + std::to_string(i), w[i],
                      points[0][i]);
        }
        check(found_w, "viewalias write_array has W");
      }
    } catch (const std::exception& e) {
      ++failures;
      std::printf("FAIL viewalias compile: %s\n", e.what());
    }
  }

  // categorical_lpmf, scalar and array outcomes, on a simplex parameter.
  {
    DataMap d = DataMap::from_json(R"({"K": 3, "y": 2, "ys": [3, 1, 3]})");
    CompiledModel lm = compile_model(slurp("tests/fixtures/cat.mir"), d);
    check(lm.n_unconstrained == 2, "cat 2 unconstrained");
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.3;
    lex.params_data()[1] = -0.8;
    double grad[2];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> q(2);
    q << 0.3, -0.8;
    var lj = 0.0;
    Eigen::Matrix<var, -1, 1> theta = stan::math::simplex_constrain(q, lj);
    var t1 = stan::math::categorical_lpmf<false>(2, theta);
    const std::vector<int> ys = {3, 1, 3};
    var t2 = stan::math::categorical_lpmf<false>(ys, theta);
    var acc = (t1 + t2) + lj;
    acc.grad();
    expect_eq("cat lp", lp, acc.val());
    for (int i = 0; i < 2; ++i)
      expect_eq("cat g" + std::to_string(i), grad[i], q(i).adj());
    stan::math::recover_memory();
  }

  // An empty array outcome validates a parameter vector but contributes a
  // disconnected zero. In particular, an unselected zero probability must
  // not be reached by a zero-adjoint log backward and turn into 0 / 0.
  {
    // The outcome array is empty and the simplex an unconstrained vector.
    mir::Program program = cat_program(false);
    portable_writer::visit_exprs(program, [](mir::Expr& e) {
      if (e.kind == mir::Expr::LitInt && e.lit_i == 3) e.lit_i = 0;
    });
    portable_writer::for_each_stmt(program, [](mir::Stmt& s) {
      if (s.read_transform && s.read_transform->kind == mir::Transform::Simplex)
        s.read_transform->kind = mir::Transform::Identity;
    });
    const std::string mir = portable_writer::write_portable(program);

    DataMap d;
    d.set_int("K", 2);
    d.set_int("y", 1);
    d.set_int_array("ys", {});
    CompiledModel lm = compile_model(mir, d);
    check(lm.n_unconstrained == 2, "empty categorical identity width");
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 1.0;
    lex.params_data()[1] = 0.0;
    double grad[2];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> theta(2);
    theta << 1.0, 0.0;
    const std::vector<int> empty;
    var acc = stan::math::categorical_lpmf<false>(1, theta) +
              stan::math::categorical_lpmf<false>(empty, theta);
    acc.grad();
    expect_eq("empty categorical lp", lp, acc.val());
    for (int i = 0; i < 2; ++i)
      expect_eq("empty categorical g" + std::to_string(i), grad[i],
                theta(i).adj());
    stan::math::recover_memory();
  }

  // Parameter-dependent categorical-logit calls keep their exact value and
  // pullback. Exercise both scalar
  // and array outcomes under normalized and propto MIR flags.
  for (bool propto : {false, true}) {
    mir::Program program = cat_program(true);
    if (propto)
      portable_writer::visit_exprs(program, [](mir::Expr& e) {
        if (portable_writer::calls(e, "categorical_logit_lpmf"))
          e.fn_propto = true;
      });
    const std::string mir = portable_writer::write_portable(program);

    DataMap d = DataMap::from_json(R"({"K":3,"y":2,"ys":[3,1,3]})");
    CompiledModel lm = compile_model(mir, d);
    check(lm.n_unconstrained == 3,
          "categorical logit identity parameter width");
    Executor lex(std::move(lm.program));
    const double point[3] = {-0.4, 0.2, 0.9};
    std::copy(std::begin(point), std::end(point), lex.params_data());
    double grad[3];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> beta(3);
    for (int i = 0; i < 3; ++i) beta(i) = point[i];
    const std::vector<int> ys = {3, 1, 3};
    var acc = propto ? stan::math::categorical_logit_lpmf<true>(2, beta) +
                           stan::math::categorical_logit_lpmf<true>(ys, beta)
                     : stan::math::categorical_logit_lpmf<false>(2, beta) +
                           stan::math::categorical_logit_lpmf<false>(ys, beta);
    acc.grad();
    const std::string mode = propto ? "propto" : "normalized";
    expect_eq("categorical logit parameter " + mode + " lp", lp, acc.val());
    for (int i = 0; i < 3; ++i)
      expect_eq(
          "categorical logit parameter " + mode + " g" + std::to_string(i),
          grad[i], beta(i).adj());
    stan::math::recover_memory();
  }

  // A user density is templated on each actual scalar type. The same
  // unqualified vector formal is double when called with data and var when
  // called with an autodiff local, even when both program values are constant.
  for (const std::string& fn : {"categorical_lpmf", "categorical_logit_lpmf"}) {
    for (bool propto : {false, true}) {
      for (bool local : {false, true}) {
        for (bool body_local : {false, true}) {
          const auto [got, grad] = anchor_gradient(
              categorical_udf_mir(fn, propto, local, body_local),
              categorical_arg_data(fn, 2));
          const double full = categorical_density<false>(
              fn, 2, eigen_view(categorical_arg(fn)));
          const double want = 0.75 + (propto && !local ? 0.0 : full);
          const std::string tag =
              fn + std::string(propto ? " propto " : " normalized ") +
              (local ? "autodiff actual" : "data actual") +
              (body_local ? " through UDF local" : " direct formal");
          expect_ulp(tag + " value", got, want);
          expect_eq(tag + " anchor gradient", grad, 1.0);
        }
      }
    }
  }

  // Speculative constant folding must not move a data-only UDF's Stan Math
  // validation to model construction. On an invalid call it declines the
  // fold, leaving the exact runtime op and its original exception intact.
  for (const std::string& fn : {"categorical_lpmf", "categorical_logit_lpmf"}) {
    const DataMap d = categorical_arg_data(fn, 4);
    try {
      CompiledModel lm =
          compile_model(categorical_udf_mir(fn, false, false), d);
      check(count_opcode(lm, OP_CATEGORICAL) > 0,
            fn + " invalid data UDF retains runtime check");
      Executor ex(std::move(lm.program));
      ex.params_data()[0] = 0.75;
      double grad = 0.0;
      std::string got_message;
      try {
        (void)ex.gradient(&grad);
      } catch (const std::domain_error& e) {
        got_message = e.what();
      }
      std::string want_message;
      try {
        (void)categorical_density<false>(fn, 4,
                                         eigen_view(categorical_arg(fn)));
      } catch (const std::domain_error& e) {
        want_message = e.what();
      }
      check(!got_message.empty(), fn + " invalid data UDF rejects at runtime");
      check(got_message == want_message,
            fn + " invalid data UDF exception message");
    } catch (const std::exception& e) {
      ++failures;
      std::printf("FAIL %s invalid data UDF constructed late check: %s\n",
                  fn.c_str(), e.what());
    }

    try {
      CompiledModel lm = compile_model(categorical_udf_actual_mir(fn), d);
      check(count_opcode(lm, OP_CATEGORICAL) > 0,
            fn + " invalid nested UDF actual retains runtime check");
      Executor ex(std::move(lm.program));
      ex.params_data()[0] = 0.75;
      double grad = 0.0;
      std::string got_message;
      try {
        (void)ex.gradient(&grad);
      } catch (const std::domain_error& e) {
        got_message = e.what();
      }
      check(!got_message.empty(),
            fn + " invalid nested UDF actual rejects at runtime");
    } catch (const std::exception& e) {
      ++failures;
      std::printf(
          "FAIL %s invalid nested UDF actual constructed late check: "
          "%s\n",
          fn.c_str(), e.what());
    }
  }

  // A generic UDF's return scalar type is selected from every actual, not
  // just from the expression on its return statement. Here the returned data
  // vector becomes a vector<var> because an otherwise-unused actual is var,
  // so an outer propto categorical call retains its summand.
  for (const std::string& fn : {"categorical_lpmf", "categorical_logit_lpmf"}) {
    const auto [got, grad] = anchor_gradient(categorical_udf_return_mir(fn),
                                             categorical_arg_data(fn, 2));
    const double density =
        categorical_density<false>(fn, 2, eigen_view(categorical_arg(fn)));
    expect_ulp(fn + " UDF instantiated return value", got, 0.75 + density);
    expect_eq(fn + " UDF instantiated return gradient", grad, 1.0);
  }

  // Each generic UDF formal keeps its own scalar type. An unrelated var
  // actual promotes locals and the return, but it must not turn a ternary
  // whose two arms derive from a data-instantiated vector formal into var.
  for (const std::string& fn : {"categorical_lpmf", "categorical_logit_lpmf"}) {
    const DataMap d = categorical_arg_data(fn, 2);
    const auto ternary =
        anchor_gradient(categorical_udf_ternary_type_mir(fn), d);
    expect_eq(fn + " per-formal ternary value", ternary.first, 0.75);
    expect_eq(fn + " per-formal ternary gradient", ternary.second, 1.0);
    const auto promoted =
        anchor_gradient(categorical_udf_promoted_actual_mir(fn), d);
    expect_eq(fn + " promoted int UDF actual value", promoted.first, 0.75);
    expect_eq(fn + " promoted int UDF actual gradient", promoted.second, 1.0);
  }

  // A data condition selects one arm at model construction, but the C++ type
  // of a mixed data/autodiff ternary is promoted before that selection. Its
  // propto term is therefore retained even when the data arm wins, directly
  // and when the ternary supplies an unqualified UDF formal.
  for (const std::string& fn : {"categorical_lpmf", "categorical_logit_lpmf"}) {
    for (bool through_udf : {false, true}) {
      for (int flag : {0, 1}) {
        DataMap d = categorical_arg_data(fn, 2);
        d.set_int("flag", flag);
        const auto [got, grad] = anchor_gradient(
            categorical_promoted_ternary_mir(fn, through_udf), d);
        const double density =
            categorical_density<false>(fn, 2, eigen_view(categorical_arg(fn)));
        const std::string tag =
            fn + std::string(through_udf ? " nested" : " direct") +
            (flag ? " data arm" : " autodiff arm");
        expect_ulp(tag + " promoted ternary value", got, 0.75 + density);
        expect_eq(tag + " promoted ternary gradient", grad, 1.0);
      }
    }
  }

  // An effectful data-only outcome is a runtime value, not a compile-time
  // immediate. It executes once, then the exact categorical op consumes that
  // value and supplies the same pullback as Stan Math.
  for (const std::string& fn : {"categorical_lpmf", "categorical_logit_lpmf"}) {
    const std::string mir = categorical_parameter_effect_mir(
        portable_writer::write_portable(
            cat_program(fn == "categorical_logit_lpmf")),
        fn);
    DataMap d = DataMap::from_json(R"({"K":3,"y":2,"ys":[3,1,3]})");
    std::optional<CompiledModel> lm;
    {
      stanli_test::StdoutCapture captured;
      lm = compile_model(mir, d);
      check(captured.finish().empty(), fn + " effect absent while compiling");
    }
    Executor ex(std::move(lm->program));

    std::vector<double> point;
    std::vector<double> want_grad;
    double want = 0.0;
    using stan::math::var;
    if (fn == "categorical_lpmf") {
      point = {0.3, -0.8};
      Eigen::Matrix<var, -1, 1> q(2);
      q << point[0], point[1];
      var jac = 0.0;
      const auto theta = stan::math::simplex_constrain(q, jac);
      const std::vector<int> ys = {3, 1, 3};
      var lp = jac + stan::math::categorical_lpmf<false>(2, theta) +
               stan::math::categorical_lpmf<false>(ys, theta);
      lp.grad();
      want = lp.val();
      want_grad = {q(0).adj(), q(1).adj()};
    } else {
      point = {-0.4, 0.2, 0.9};
      Eigen::Matrix<var, -1, 1> beta(3);
      for (int i = 0; i < 3; ++i) beta(i) = point[(size_t)i];
      const std::vector<int> ys = {3, 1, 3};
      var lp = stan::math::categorical_logit_lpmf<false>(2, beta) +
               stan::math::categorical_logit_lpmf<false>(ys, beta);
      lp.grad();
      want = lp.val();
      want_grad = {beta(0).adj(), beta(1).adj(), beta(2).adj()};
    }
    stan::math::recover_memory();
    std::copy(point.begin(), point.end(), ex.params_data());
    for (int run = 0; run < 2; ++run) {
      std::vector<double> grad(point.size());
      stanli_test::StdoutCapture captured;
      expect_eq(fn + " effect value " + std::to_string(run),
                ex.gradient(grad.data()), want);
      check(captured.finish() == "categorical effect\n",
            fn + " outcome effect executes once " + std::to_string(run));
      for (size_t i = 0; i < grad.size(); ++i)
        expect_eq(fn + " effect gradient " + std::to_string(i), grad[i],
                  want_grad[i]);
    }
  }

  // write_array is instantiated on doubles even though its parameter slots
  // vary with q. Normalized calls retain their value; propto calls validate
  // and return zero. The same rule holds when parameter control flow produces
  // the vector, because program dependency and instantiated scalar type differ.
  for (const std::string& fn : {"categorical_lpmf", "categorical_logit_lpmf"}) {
    for (bool propto : {false, true}) {
      for (bool branch : {false, true}) {
        DataMap d = DataMap::from_json(R"({"K":3,"y":2,"ys":[3,1,3]})");
        CompiledModel lm = compile_model(
            categorical_write_array_mir(slurp("tests/fixtures/cat.mir"), fn,
                                        propto, branch),
            d);
        const std::string tag =
            fn + std::string(propto ? " propto" : " normalized") +
            (branch ? " branch" : " direct");
        check(lm.write_array && !lm.write_array->truncated,
              tag + " write_array compiles");
        if (!lm.write_array || lm.write_array->truncated.has_value()) continue;
        Executor ex(std::move(lm.write_array->program));
        ex.params_data()[0] = 0.0;
        ex.params_data()[1] = 0.0;
        ex.run_forward_only();
        bool found = false;
        for (const auto& col : lm.write_array->columns) {
          if (col.name != "categorical_value") continue;
          found = true;
          expect_ulp(tag + " write_array value", ex.value_ptr(col.slot)[0],
                     propto ? 0.0 : -std::log(3.0));
        }
        check(found, tag + " write_array column");
      }
    }
  }

  // A runtime RNG outcome is evaluated once, at run time, and keeps
  // Stan's scalar/array and normalized/propto semantics.
  for (const std::string& fn : {"categorical_lpmf", "categorical_logit_lpmf"}) {
    for (bool propto : {false, true}) {
      for (int outcome_count : {1, 3}) {
        DataMap d = DataMap::from_json(R"({"K":3,"y":2,"ys":[3,1,3]})");
        const std::string runtime_mir = categorical_write_array_mir(
            slurp("tests/fixtures/cat.mir"), fn, propto, false, false, true,
            outcome_count);
        CompiledModel lm = compile_model(runtime_mir, d);
        const std::string tag =
            fn + std::string(propto ? " propto" : " normalized") +
            (outcome_count == 1 ? " scalar" : " array");
        WaRng rng(1234);
        const double got =
            write_array_column_at_zero(lm, rng, "categorical_value");
        Eigen::VectorXd arg(3);
        if (fn == "categorical_lpmf")
          arg.setConstant(1.0 / 3.0);
        else
          arg.setZero();
        const std::vector<int> outcomes((size_t)outcome_count, 1);
        const double want =
            outcome_count == 1
                ? (propto ? categorical_density<true>(fn, 1, arg)
                          : categorical_density<false>(fn, 1, arg))
                : (propto ? categorical_density<true>(fn, outcomes, arg)
                          : categorical_density<false>(fn, outcomes, arg));
        // Three outcomes of probability 1/3 (or logits 0) run the stdlib,
        // which adds the terms in another order than Stan Math: compare
        // both with the 60-digit value.
        if (outcome_count == 3 && !propto) {
          const double truth = fn == "categorical_lpmf"
                                   ? -3.29583686600432924071918940454
                                   : -3.29583686600432907418573571077;
          expect_ulp(tag + " runtime outcome value", got, truth, 2);
          expect_ulp(tag + " runtime outcome Stan Math value", want, truth, 2);
        } else
          expect_eq(tag + " runtime outcome value", got, want);

        // The outcome expression is evaluated exactly once. Compare the next
        // draw with a stream on which the same callbacks were invoked once.
        WaRng reference_rng(1234);
        for (int i = 0; i < outcome_count; ++i)
          (void)stan::math::binomial_rng(1, 1.0, reference_rng.gen());
        expect_eq(tag + " runtime outcome RNG position",
                  stan::math::uniform_rng(0.0, 1.0, rng.gen()),
                  stan::math::uniform_rng(0.0, 1.0, reference_rng.gen()));
      }
    }
  }

  // Propto still validates when a runtime RNG outcome produces an
  // out-of-range category.
  for (const std::string& fn : {"categorical_lpmf", "categorical_logit_lpmf"}) {
    // The generated categorical's random outcome draws from 4 trials.
    mir::Program program = categorical_mir::write_array_program(
        slurp("tests/fixtures/cat.mir"), fn, true, false, false, true);
    mir::Expr& density = categorical_mir::expect_expr(
        program.generate_quantities, categorical_mir::calls(fn),
        "no generated categorical density");
    density.args.at(0).args.at(0).lit_i = 4;
    const std::string mir = portable_writer::write_portable(program);
    DataMap d = DataMap::from_json(R"({"K":3,"y":2,"ys":[3,1,3]})");
    CompiledModel lm = compile_model(mir, d);
    WaRng rng_state(1234);
    std::string got_message;
    (void)write_array_column_at_zero(lm, rng_state, "categorical_value",
                                     &got_message);
    Eigen::VectorXd arg = Eigen::VectorXd::Constant(3, 1.0 / 3.0);
    std::string want_message;
    try {
      (void)categorical_density<true>(fn, 4, arg);
    } catch (const std::domain_error& e) {
      want_message = e.what();
    }
    check(!got_message.empty(), fn + " runtime outcome propto validates");
    check(got_message == want_message,
          fn + " runtime outcome propto exception message");
  }

  // Equal flattened widths do not make a scalar the shape owner. With K=1,
  // scalar-left multiplication must retain the vector's logical geometry
  // before the categorical runtime check.
  for (const std::string& fn : {"categorical_lpmf", "categorical_logit_lpmf"}) {
    // The generated categorical's vector argument is 1.0 * theta.
    mir::Program program = categorical_mir::write_array_program(
        slurp("tests/fixtures/cat.mir"), fn, false, false, false, true);
    mir::Expr& arg =
        categorical_mir::expect_expr(program.generate_quantities,
                                     categorical_mir::calls(fn),
                                     "no generated categorical density")
            .args.at(1);
    arg = portable_writer::call("Times__", arg.unsized,
                                {portable_writer::lit_real(1.0), arg});
    const std::string mir = portable_writer::write_portable(program);
    DataMap d = DataMap::from_json(R"({"K":1,"y":1,"ys":[1,1,1]})");
    CompiledModel lm = compile_model(mir, d);
    WaRng rng(1234);
    expect_eq(fn + " scalar-left vector value",
              write_array_column_at_zero(lm, rng, "categorical_value"), 0.0);
  }

  // A shaped zero-width operand also owns the broadcast geometry. Stan's
  // empty-outcome logit overload returns zero without indexing either the
  // outcomes or the empty vector.
  {
    const std::string fn = "categorical_logit_lpmf";
    // The generated categorical's vector argument is
    // gamma_rng(1.0, 1.0) * head(theta, 0).
    namespace pw = portable_writer;
    mir::Program program = categorical_mir::write_array_program(
        slurp("tests/fixtures/cat.mir"), fn, false, false, false, true, 0);
    mir::Expr& arg =
        categorical_mir::expect_expr(program.generate_quantities,
                                     categorical_mir::calls(fn),
                                     "no generated categorical density")
            .args.at(1);
    mir::Expr draw = pw::call("gamma_rng", pw::view(mir::UnsizedLeaf::Real),
                              {pw::lit_real(1.0), pw::lit_real(1.0)});
    draw.fn_suffix = mir::FnSuffix::Rng;
    arg =
        pw::call("Times__", arg.unsized,
                 {draw, pw::call("head", arg.unsized, {arg, pw::lit_int(0)})});
    const std::string mir = pw::write_portable(program);
    DataMap d = DataMap::from_json(R"({"K":3,"y":2,"ys":[3,1,3]})");
    CompiledModel lm = compile_model(mir, d);
    WaRng rng(1234);
    expect_eq("empty scalar-left vector value",
              write_array_column_at_zero(lm, rng, "categorical_value"), 0.0);
  }

  // rep_matrix on parameters (row-vector across rows, scalar fill) with
  // to_vector flattening.
  {
    DataMap d;
    d.set_int("R", 2);
    CompiledModel lm = compile_model(slurp("tests/fixtures/repm.mir"), d);
    check(lm.n_unconstrained == 4, "repm 4 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[4] = {0.4, -0.2, 0.9, 0.1};
    for (int i = 0; i < 4; ++i) lex.params_data()[i] = q[i];
    double grad[4];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> a(3);
    a << q[0], q[1], q[2];
    var s = q[3];
    // L[i, j] = a[j]; col-major flat: column j is R copies of a[j].
    Eigen::Matrix<var, -1, 1> Lf(6), Sf(6);
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 2; ++i) {
        Lf(j * 2 + i) = a(j);
        Sf(j * 2 + i) = s;
      }
    var t1 = stan::math::normal_lpdf<false>(Lf, 0.0, 1.0);
    var t2 = stan::math::normal_lpdf<false>(Sf, 0.0, 2.0);
    var acc = (t1 + t2);
    acc.grad();
    expect_true_lp("repm lp", lp, -16.20364548181574482087251, 1);
    for (int i = 0; i < 3; ++i)
      expect_eq("repm ga" + std::to_string(i), grad[i], a(i).adj());
    expect_ulp("repm gs", grad[3], s.adj(), 2);
    stan::math::recover_memory();
  }

  // append_row stacking parameter matrices: col-major storage interleaves
  // columns, so the lowering concatenates then gathers into place.
  {
    DataMap d;
    d.set_int("C", 2);
    CompiledModel lm = compile_model(slurp("tests/fixtures/aprow.mir"), d);
    check(lm.n_unconstrained == 8, "aprow 8 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[8] = {0.5, -0.4, 1.1, 0.2, -0.9, 0.7, 0.3, -0.6};
    for (int i = 0; i < 8; ++i) lex.params_data()[i] = q[i];
    double grad[8];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    // A is 2xC col-major (q0..q3), B is 1xC (q4,q5), r is C (q6,q7).
    Eigen::Matrix<var, -1, 1> p(8);
    for (int i = 0; i < 8; ++i) p(i) = q[i];
    auto A = [&](int i, int j) { return p(j * 2 + i); };  // 2 rows
    auto B = [&](int j) { return p(4 + j); };
    auto r = [&](int j) { return p(6 + j); };
    Eigen::Matrix<var, -1, 1> S(6), T(6);
    for (int j = 0; j < 2; ++j) {
      S(j * 3 + 0) = A(0, j);
      S(j * 3 + 1) = A(1, j);
      S(j * 3 + 2) = B(j);
      T(j * 3 + 0) = r(j);
      T(j * 3 + 1) = A(0, j);
      T(j * 3 + 2) = A(1, j);
    }
    var acc = stan::math::normal_lpdf<false>(S, 0.0, 1.0) +
              stan::math::normal_lpdf<false>(T, 0.0, 2.0);
    acc.grad();
    expect_true_lp("aprow lp", lp, -16.9298954818157448786041, 1);
    for (int i = 0; i < 8; ++i)
      expect_eq("aprow g" + std::to_string(i), grad[i], p(i).adj());
    stan::math::recover_memory();
  }

  // reverse on both sides of the data boundary: transformed data reverses a
  // literal, an integer array and an array of vectors in the interpreter,
  // while the log density reverses a parameter vector, row-vector and array
  // of vectors as gathers in the program. Reversing twice is the identity, so
  // every term pairs a reversed parameter against data reversed once, and
  // the array cases pin the axis: `reverse` flips only the outer dimension,
  // and each element vector must survive with its own order intact. The two
  // sides disagree on storage -- DataMap is first-index-fast, program arrays
  // are outer-major -- so the same source function needs two lowerings.
  {
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/reverse.mir"), DataMap());
    check(lm.n_unconstrained == 10, "reverse 10 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[10] = {0.5, -1.2, 0.8, 0.3, 1.4, -0.7, 0.9, -0.2, 0.6, 1.1};
    for (int i = 0; i < 10; ++i) lex.params_data()[i] = q[i];
    double grad[10];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> p(10);
    for (int i = 0; i < 10; ++i) p(i) = q[i];
    Eigen::Matrix<var, -1, 1> x = p.head(3);
    Eigen::Matrix<var, 1, -1> rx = p.segment(3, 3).transpose();
    // ax is array[2] vector[2]; the writer lists whole elements in order.
    std::vector<Eigen::Matrix<var, -1, 1>> ax(2, Eigen::Matrix<var, -1, 1>(2));
    for (int n = 0; n < 2; ++n)
      for (int i = 0; i < 2; ++i) ax[n](i) = p(6 + n * 2 + i);

    Eigen::VectorXd literal(3);
    literal << 1.0, 2.0, 3.0;
    // Eigen's reverse is lazy, so the transformed-data value needs its own
    // destination; reversing into `literal` would alias and self-overwrite.
    const Eigen::VectorXd td = stan::math::reverse(literal);
    const std::vector<int> ti = stan::math::reverse(std::vector<int>{1, 2, 3});
    Eigen::VectorXd ta0(2), ta1(2);
    ta0 << 1.0, 2.0;
    ta1 << 3.0, 4.0;
    const std::vector<Eigen::VectorXd> ta =
        stan::math::reverse(std::vector<Eigen::VectorXd>{ta0, ta1});
    const std::vector<Eigen::Matrix<var, -1, 1>> rax = stan::math::reverse(ax);

    var acc = stan::math::dot_product(stan::math::reverse(x), td) +
              stan::math::reverse(rx) * td;
    for (int n = 0; n < 2; ++n)
      acc += ti[n] * stan::math::dot_product(rax[n], ta[n]);
    acc.grad();
    expect_eq("reverse lp", lp, acc.val());
    for (int i = 0; i < 10; ++i)
      expect_eq("reverse g" + std::to_string(i), grad[i], p(i).adj());
    stan::math::recover_memory();
  }

  // The linspaced_* family is data-only, so transformed data folds it to
  // constants that the log density then multiplies parameters by. Pin all
  // four overloads against stan-math rather than against transcribed
  // literals: the integer spacing inherits Eigen's rule that `high` drops
  // until the range divides evenly (K=5 over [2,3] repeats, and K=1 yields
  // `high`, not `low`), which is exactly what open-coding gets wrong.
  {
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/linspaced.mir"), DataMap());
    check(lm.n_unconstrained == 7, "linspaced 7 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[7] = {0.4, -1.1, 0.7, 0.2, -0.5, 1.3, 0.9};
    for (int i = 0; i < 7; ++i) lex.params_data()[i] = q[i];
    double grad[7];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> p(7);
    for (int i = 0; i < 7; ++i) p(i) = q[i];
    const Eigen::Matrix<var, -1, 1> x = p.head(4);
    const Eigen::Matrix<var, -1, 1> y = p.tail(3);

    const std::vector<int> ia = stan::math::linspaced_int_array(4, 1, 7);
    const std::vector<int> ir = stan::math::linspaced_int_array(5, 2, 3);
    const std::vector<int> io = stan::math::linspaced_int_array(1, 3, 9);
    const std::vector<double> ra = stan::math::linspaced_array(3, -1.5, 2.5);
    const Eigen::VectorXd v = stan::math::linspaced_vector(4, 0.0, 1.0);
    const Eigen::RowVectorXd rv = stan::math::linspaced_row_vector(3, 2.0, 8.0);

    var acc = stan::math::dot_product(x, v) + (rv * y);
    for (int n = 0; n < 4; ++n) acc += ia[n] * x(n);
    for (int n = 0; n < 3; ++n) acc += ra[n] * y(n);
    for (int n = 0; n < 5; ++n) acc += ir[n];
    acc += io[0];
    acc.grad();
    expect_eq("linspaced lp", lp, acc.val());
    for (int i = 0; i < 7; ++i)
      expect_eq("linspaced g" + std::to_string(i), grad[i], p(i).adj());
    stan::math::recover_memory();
  }

  // block() on both sides of the data boundary. A 2-D window is the case
  // sub_col's single slice cannot express: each result column is
  // contiguous, but consecutive columns sit M.rows apart, so the lowering
  // gathers. The two windows overlap in the source and differ in shape, so
  // a transposed or row-major offset would still fill the right number of
  // slots while reading the wrong ones.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/blockfn.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/blockfn.mir"), d);
    check(lm.n_unconstrained == 20, "blockfn 20 unconstrained");
    Executor lex(std::move(lm.program));
    double q[20];
    for (int k = 0; k < 20; ++k) q[k] = 0.1 * (k + 1) - 0.7;
    for (int k = 0; k < 20; ++k) lex.params_data()[k] = q[k];
    double grad[20];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> flat(20);
    for (int k = 0; k < 20; ++k) flat(k) = q[k];
    // Parameters arrive col-major, matching the matrix's storage order.
    Eigen::Matrix<var, -1, -1> p(4, 5);
    for (int c = 0; c < 5; ++c)
      for (int rr = 0; rr < 4; ++rr) p(rr, c) = flat(c * 4 + rr);
    Eigen::MatrixXd m(4, 5);
    for (int rr = 0; rr < 4; ++rr)
      for (int c = 0; c < 5; ++c) m(rr, c) = rr * 5 + c + 1;

    const Eigen::MatrixXd td = stan::math::block(m, 2, 3, 2, 3);
    var acc = stan::math::sum(stan::math::elt_multiply(
                  stan::math::block(p, 2, 3, 2, 3), td)) +
              stan::math::sum(stan::math::block(p, 1, 4, 3, 2));
    acc.grad();
    expect_eq("blockfn lp", lp, acc.val());
    for (int k = 0; k < 20; ++k)
      expect_eq("blockfn g" + std::to_string(k), grad[k], flat(k).adj());
    stan::math::recover_memory();
  }

  // to_matrix: transformed data reshapes a data vector and converts a
  // 2-D array in the interpreter,
  // while the log density reshapes a parameter vector in the program. The
  // 3 x 2 vs 2 x 3 shapes and the a * c product would all still typecheck
  // under a wrong (row-major) fill, so the reference pins the ordering.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/tomatrix.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/tomatrix.mir"), d);
    check(lm.n_unconstrained == 6, "tomatrix 6 unconstrained");
    Executor lex(std::move(lm.program));
    double q[6];
    for (int k = 0; k < 6; ++k) q[k] = 0.2 * (k + 1) - 0.5;
    for (int k = 0; k < 6; ++k) lex.params_data()[k] = q[k];
    double grad[6];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> x(6);
    for (int k = 0; k < 6; ++k) x(k) = q[k];
    Eigen::VectorXd v(6);
    v << 1, 2, 3, 4, 5, 6;
    Eigen::MatrixXd ar(2, 3);
    ar << 10, 20, 30, 40, 50, 60;
    const Eigen::MatrixXd a = stan::math::to_matrix(v, 2, 3);
    const Eigen::MatrixXd b = ar;
    const Eigen::RowVectorXd w = stan::math::to_row_vector(a);
    Eigen::Matrix<var, -1, -1> c = stan::math::to_matrix(x, 3, 2);
    var acc = stan::math::sum(stan::math::multiply(a, c)) + stan::math::sum(b) +
              stan::math::dot_product(x, stan::math::to_vector(b)) +
              stan::math::sum(w) +
              stan::math::dot_product(x, stan::math::to_vector(a));
    acc.grad();
    expect_eq("tomatrix lp", lp, acc.val());
    for (int k = 0; k < 6; ++k)
      expect_eq("tomatrix g" + std::to_string(k), grad[k], x(k).adj());
    stan::math::recover_memory();
  }

  // to_array_2d: Stan's a[i, j] is m(i, j). The weights differ on every
  // cell, so a transposed or flattened fill moves the gradient. M's
  // unconstrained order is column-major: M11 M21 M12 M22 M13 M23.
  {
    const std::string mir = slurp("tests/fixtures/to_array_2d.mir");
    DataMap d = DataMap::from_json(slurp("tests/fixtures/to_array_2d.json"));
    CompiledModel lm = compile_model(mir, d);
    check(lm.n_unconstrained == 6, "to_array_2d 6 unconstrained");
    Executor lex(std::move(lm.program));
    const std::vector<double> q{0.25, -0.5, 0.75, 1.25, -1.5, 2.0};
    std::copy(q.begin(), q.end(), lex.params_data());
    double grad[6];
    const double lp = lex.gradient(grad);
    // td_pick = d[2, 1] + 10 * d[1, 3] = 34; corner(M) is M[2, 3].
    const double weight[6] = {0, 10, 100, 34, 1000, 10000};
    double want = 0;
    for (int k = 0; k < 6; ++k) want += weight[k] * q[k];
    expect_eq("to_array_2d lp", lp, want);
    for (int k = 0; k < 6; ++k)
      expect_eq("to_array_2d g" + std::to_string(k), grad[k], weight[k]);
    // Columns M, tp, g (each column-major), then b = g[2, 1] = M[2, 1].
    std::vector<double> want_row;
    for (int copy = 0; copy < 3; ++copy)
      want_row.insert(want_row.end(), q.begin(), q.end());
    want_row.push_back(q[1]);
    check(write_array_row(mir, d, q) == want_row,
          "to_array_2d write_array program");
  }

  // A density of an empty integer outcome is 0, as in Stan Math.
  {
    const std::string mir = slurp("tests/fixtures/empty_int_outcome.mir");
    DataMap d =
        DataMap::from_json(slurp("tests/fixtures/empty_int_outcome.json"));
    const std::vector<double> q{0.75};
    const std::vector<double> want_row{0.75, 0, 0};
    const std::string what = "empty int outcome write_array";
    try {
      check(write_array_row(mir, d, q) == want_row, what);
    } catch (const std::exception& error) {
      check(false, what + ": " + error.what());
    }
  }

  // to_int truncates toward zero (-2.7 -> -2, -0.5 -> 0, 2.9 -> 2), where
  // rounding would give -3, -1 (or 0), and 3. r = [[1.9, -2.9], [3.5, -0.5]]
  // truncates to [[1, -2], [3, 0]]; the model's coefficient on q is
  //   -2 + 10*3 + 100*(-2) + 1000*7 + 10000*(2 - 1 + 5) + 100000*1
  //   + 1000000*(-3) = -2833172.
  {
    const std::string mir = slurp("tests/fixtures/to_int.mir");
    DataMap d = DataMap::from_json(slurp("tests/fixtures/to_int.json"));
    CompiledModel lm = compile_model(mir, d);
    Executor lex(std::move(lm.program));
    const std::vector<double> q{0.75};
    lex.params_data()[0] = q[0];
    double grad[1];
    const double lp = lex.gradient(grad);
    expect_eq("to_int lp", lp, -0.5 * 0.75 * 0.75 - 2833172 * 0.75);
    expect_eq("to_int grad", grad[0], -0.75 - 2833172);
    // Columns q, tq = 3q, gi and gl (column-major), b = gl[2, 1].
    const std::vector<double> want_row{0.75, 2.25, 1, 3, -2, 0, 1, 3, 2, 4, 3};
    check(write_array_row(mir, d, q) == want_row, "to_int write_array program");
  }

  // Compare acceptance against Stan Math independently of the flat gather
  // offsets. In particular, a row overrun may still fit in the source slot.
  {
    const std::string text = slurp("tests/fixtures/block_bounds.mir");
    const Eigen::MatrixXd reference = Eigen::MatrixXd::Ones(2, 3);
    for (int row : {0, 1, 2, 3})
      for (int col : {0, 1, 3, 4})
        for (int nr : {0, 1, 2, 3})
          for (int nc : {0, 1, 2}) {
            bool expected = true, accepted = true;
            try {
              const Eigen::MatrixXd block =
                  stan::math::block(reference, row, col, nr, nc);
              (void)block;
            } catch (const std::exception&) {
              expected = false;
            }
            DataMap data;
            data.set_int("row", row);
            data.set_int("col", col);
            data.set_int("nr", nr);
            data.set_int("nc", nc);
            try {
              CompiledModel cm = compile_model(text, data);
              Executor ex(std::move(cm.program));
              std::fill_n(ex.params_data(), 6, 1.0);
              double grad[6];
              const double lp = ex.gradient(grad);
              if (expected) {
                expect_eq("block boundary lp", lp, nr * nc);
                for (int c = 0; c < 3; ++c)
                  for (int r = 0; r < 2; ++r)
                    expect_eq("block boundary gradient", grad[c * 2 + r],
                              r >= row - 1 && r < row - 1 + nr &&
                                      c >= col - 1 && c < col - 1 + nc
                                  ? 1.0
                                  : 0.0);
              }
            } catch (const std::exception&) {
              accepted = false;
            }
            check(accepted == expected,
                  "block program acceptance " + std::to_string(row) + "," +
                      std::to_string(col) + "," + std::to_string(nr) + "," +
                      std::to_string(nc));
          }
  }

  // rep_array tiling a parameter vector and a scalar. The element keeps its
  // shape; rep_array prepends the outer axes. Program arrays are outer-major
  // so the lowering tiles the element buffer, while the interpreter (first-
  // index-fast) strides it -- the cross_path fixture pins that the two
  // agree. Here: lp = 3 * sum(a) + 2 * s, so grad a = {3,3,3}, grad s = 2.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/reparray.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/reparray.mir"), d);
    check(lm.n_unconstrained == 4, "reparray 4 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[4] = {0.4, -1.1, 0.7, 0.9};
    for (int k = 0; k < 4; ++k) lex.params_data()[k] = q[k];
    double grad[4];
    const double lp = lex.gradient(grad);

    expect_eq("reparray lp", lp, 3.0 * (q[0] + q[1] + q[2]) + 2.0 * q[3]);
    expect_eq("reparray ga0", grad[0], 3.0);
    expect_eq("reparray ga1", grad[1], 3.0);
    expect_eq("reparray ga2", grad[2], 3.0);
    expect_eq("reparray gs", grad[3], 2.0);
    stan::math::recover_memory();
  }

  // .^ (EltPow__): the elementwise-power operator was missing from the
  // binary-op table even though scalar Pow__ and the interpreter already
  // had it. Both operand orders exercise the base and exponent gradients.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/eltpow.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/eltpow.mir"), d);
    check(lm.n_unconstrained == 3, "eltpow 3 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[3] = {0.6, 1.4, 0.9};
    for (int k = 0; k < 3; ++k) lex.params_data()[k] = q[k];
    double grad[3];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> x(3);
    for (int k = 0; k < 3; ++k) x(k) = q[k];
    Eigen::VectorXd base(3);
    base << 2.0, 3.0, 1.5;
    var acc = stan::math::sum(stan::math::pow(x, base)) +
              stan::math::sum(stan::math::pow(base, x));
    acc.grad();
    expect_eq("eltpow lp", lp, acc.val());
    for (int k = 0; k < 3; ++k)
      expect_eq("eltpow g" + std::to_string(k), grad[k], x(k).adj());
    stan::math::recover_memory();
  }

  // pow(vector, data) takes Stan Math's container overload, which hands the
  // exponents 2, 0.5, -1, -2, -0.5 and 1 to square, sqrt, inv, inv_square,
  // inv_sqrt and the identity; pow(real, data) does the same per value.
  {
    DataMap d =
        DataMap::from_json(slurp("tests/fixtures/pow_data_exponent.json"));
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/pow_data_exponent.mir"), d);
    Executor lex(std::move(lm.program));
    const double q[6] = {0.3, 1.7, 0.011, 2.9, 0.77, 1.3};
    for (int k = 0; k < 6; ++k) lex.params_data()[k] = q[k];
    double grad[6];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> x(5);
    for (int k = 0; k < 5; ++k) x(k) = q[k];
    var t = q[5];
    // One statement per term: in a single expression C++ leaves the order of
    // the operands open, and GCC on x86-64 puts them on the tape right to
    // left, which sums each gradient in another order.
    var acc = stan::math::sum(stan::math::pow(x, 2));
    acc += stan::math::sum(stan::math::pow(x, 0.5));
    acc += stan::math::sum(stan::math::pow(x, -1));
    acc += stan::math::sum(stan::math::pow(x, -2.0));
    acc += stan::math::sum(stan::math::pow(x, -0.5));
    acc += stan::math::sum(stan::math::pow(x, 1));
    for (double e : {1.0, 3.0, 2.0, 0.5}) acc += stan::math::pow(t, e);
    acc.grad();
    expect_eq("pow data exponent lp", lp, acc.val());
    // pow(x, -1) lowers to UnaryOp::Inv, whose non-Callback safe pullback
    // -(seed * y) * y avoids division and x * x overflow/underflow. Check each
    // gradient against its 50-digit true value (within 2 ULP; at x=0.77 Stan
    // Math is also 2 ULP from truth on the opposite side). g2 (x = 0.011)
    // allows 3: pow(x, 2) and pow(x, -2) = inv(square(x)) share square(x),
    // which Cse merges, so its pullback runs once with the seed 1 - 1/x^4,
    // whose rounding adds an ULP. Stan Math's g2 is the true value.
    const double truth_g[5] = {
        -85.71521735326083118196, 3.804800546757401831271,
        -1511321.667386147373354, 6.791454997901214626318,
        -3.69767024432047024168};
    for (int k = 0; k < 5; ++k)
      expect_ulp("pow data exponent g" + std::to_string(k), grad[k], truth_g[k],
                 k == 2 ? 3 : 2);
    expect_eq("pow data exponent gt", grad[5], t.adj());
    stan::math::recover_memory();
  }

  // gp_exp_quad_cov with a parameter x: the lowering used to refuse a
  // non-data first argument. gp_cov_bwd now rebuilds the points from the
  // promoted input, so x's adjoints propagate. Check every gradient
  // (x, alpha, rho) against the var path with the same constrains.
  {
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/gpcov.mir"), DataMap());
    check(lm.n_unconstrained == 5, "gpcov 5 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[5] = {0.3, -0.7, 1.1, -0.2, 0.4};
    for (int k = 0; k < 5; ++k) lex.params_data()[k] = q[k];
    double grad[5];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> qv(5);
    for (int k = 0; k < 5; ++k) qv(k) = q[k];
    var jac = 0.0;
    std::vector<var> x{qv(0), qv(1), qv(2)};
    var alpha = stan::math::lb_constrain<true>(qv(3), 0.0, jac);
    var rho = stan::math::lb_constrain<true>(qv(4), 0.0, jac);
    Eigen::Matrix<var, -1, -1> K = stan::math::gp_exp_quad_cov(x, alpha, rho);
    var acc = stan::math::sum(K) + K(0, 1) * K(1, 2) + jac;
    acc.grad();
    expect_eq("gpcov lp", lp, acc.val());
    for (int k = 0; k < 5; ++k)
      expect_eq("gpcov g" + std::to_string(k), grad[k], qv(k).adj());
    stan::math::recover_memory();
  }

  // The Matern and exponential covariances over array[N] vector[D]
  // coordinates, with active coordinates, scale and length scale.
  {
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/gpmatern.mir"), DataMap());
    check(lm.n_unconstrained == 8, "gpmatern 8 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[8] = {0.3, -0.7, 1.1, -0.2, 0.4, 0.9, -0.15, 0.25};
    for (int k = 0; k < 8; ++k) lex.params_data()[k] = q[k];
    double grad[8];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> qv(8);
    for (int k = 0; k < 8; ++k) qv(k) = q[k];
    var jac = 0.0;
    std::vector<Eigen::Matrix<var, -1, 1>> pts(3, Eigen::Matrix<var, -1, 1>(2));
    for (int n = 0; n < 3; ++n)
      for (int d = 0; d < 2; ++d) pts[n](d) = qv(n * 2 + d);
    var alpha = stan::math::lb_constrain<true>(qv(6), 0.0, jac);
    var rho = stan::math::lb_constrain<true>(qv(7), 0.0, jac);
    Eigen::Matrix<var, -1, -1> a = stan::math::gp_matern32_cov(pts, alpha, rho);
    Eigen::Matrix<var, -1, -1> b = stan::math::gp_matern52_cov(pts, alpha, rho);
    Eigen::Matrix<var, -1, -1> c =
        stan::math::gp_exponential_cov(pts, alpha, rho);
    var acc = stan::math::sum(a) + 2 * stan::math::sum(b) +
              3 * stan::math::sum(c) + a(0, 1) * b(1, 2) * c(0, 2) + jac;
    acc.grad();
    expect_ulp("gpmatern lp", lp, acc.val());
    for (int k = 0; k < 8; ++k)
      expect_ulp("gpmatern g" + std::to_string(k), grad[k], qv(k).adj());
    stan::math::recover_memory();
  }

  // An array of length scales divides each input dimension by its own
  // scale (Stan Math's std::vector overloads). The lowering used to read
  // only the first entry. array[1] real with one dimension is still this
  // form. The jitter loop on the Matern 3/2 matrix is the shape that
  // fuse_gp_diagonal_updates folds into the covariance op.
  {
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/gpard.mir"), DataMap());
    check(lm.n_unconstrained == 14, "gpard 14 unconstrained");
    Executor lex(std::move(lm.program));
    double q[14];
    for (int k = 0; k < 14; ++k) q[k] = 0.4 * std::sin(1.7 * k + 0.3);
    for (int k = 0; k < 14; ++k) lex.params_data()[k] = q[k];
    double grad[14];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> qv(14);
    for (int k = 0; k < 14; ++k) qv(k) = q[k];
    var jac = 0.0;
    std::vector<Eigen::Matrix<var, -1, 1>> x(3, Eigen::Matrix<var, -1, 1>(2));
    std::vector<Eigen::Matrix<var, -1, 1>> z(3, Eigen::Matrix<var, -1, 1>(1));
    for (int n = 0; n < 3; ++n) {
      for (int d = 0; d < 2; ++d) x[n](d) = qv(n * 2 + d);
      z[n](0) = qv(6 + n);
    }
    var alpha = stan::math::lb_constrain<true>(qv(9), 0.0, jac);
    std::vector<var> l{stan::math::lb_constrain<true>(qv(10), 0.0, jac),
                       stan::math::lb_constrain<true>(qv(11), 0.0, jac)};
    std::vector<var> l1{stan::math::lb_constrain<true>(qv(12), 0.0, jac)};
    var jitter = stan::math::lb_constrain<true>(qv(13), 0.0, jac);
    Eigen::Matrix<var, -1, -1> kq = stan::math::gp_exp_quad_cov(x, alpha, l);
    Eigen::Matrix<var, -1, -1> a = stan::math::gp_matern32_cov(x, alpha, l);
    for (int i = 0; i < 3; ++i) a(i, i) += jitter;
    Eigen::Matrix<var, -1, -1> b = stan::math::gp_matern52_cov(x, alpha, l);
    Eigen::Matrix<var, -1, -1> c = stan::math::gp_exponential_cov(x, alpha, l);
    Eigen::Matrix<var, -1, -1> d = stan::math::gp_exp_quad_cov(z, alpha, l1);
    var acc = stan::math::sum(kq) + stan::math::sum(a) +
              2 * stan::math::sum(b) + 3 * stan::math::sum(c) +
              4 * stan::math::sum(d);
    acc += kq(0, 1) * a(0, 1) * b(1, 2) * c(0, 2) * d(1, 2) + jac;
    acc.grad();
    expect_ulp("gpard lp", lp, acc.val());
    for (int k = 0; k < 14; ++k)
      expect_ulp("gpard g" + std::to_string(k), grad[k], qv(k).adj());
    stan::math::recover_memory();
  }

  // is_inf / is_nan on data-time scalars and the nullary math constants
  // (negative_infinity / positive_infinity / not_a_number, which stanc
  // will not fold) all reduce to integer constants: the finite reads give
  // 0, and 1.0/0.0, 0.0/0.0, the infinities, the NaN and eps > 0 give 1,
  // so the normal mean is a + b + c + d + e + f + g + h = 6.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/isinf.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/isinf.mir"), d);
    check(lm.n_unconstrained == 1, "isinf 1 unconstrained");
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.6;
    double grad[1];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    var theta = 0.6;
    var acc = stan::math::normal_lpdf<true>(theta, 6.0, 1.0);
    acc.grad();
    expect_eq("isinf lp", lp, acc.val());
    expect_eq("isinf g0", grad[0], theta.adj());
    stan::math::recover_memory();
  }

  // normal_id_glm_lpdf with a parameter design matrix X: the lowering used
  // to require a data X. The kernel now promotes X to var and scatters its
  // adjoints from the scratch section between y and alpha. Check every
  // gradient (X, beta, alpha, sigma) against the var path.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/glmparamx.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/glmparamx.mir"), d);
    check(lm.n_unconstrained == 12, "glmparamx 12 unconstrained");
    Executor lex(std::move(lm.program));
    double q[12];
    for (int k = 0; k < 12; ++k) q[k] = 0.15 * (k + 1) - 0.8;
    for (int k = 0; k < 12; ++k) lex.params_data()[k] = q[k];
    double grad[12];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> p(12);
    for (int k = 0; k < 12; ++k) p(k) = q[k];
    // Layout: X (4x2 col-major), beta (2), alpha, sigma>0.
    Eigen::Matrix<var, -1, -1> X(4, 2);
    for (int c = 0; c < 2; ++c)
      for (int r = 0; r < 4; ++r) X(r, c) = p(c * 4 + r);
    Eigen::Matrix<var, -1, 1> beta(2);
    beta << p(8), p(9);
    var alpha = p(10);
    var jac = 0.0;
    var sigma = stan::math::lb_constrain<true>(p(11), 0.0, jac);
    Eigen::VectorXd y(4);
    y << 0.5, -1.0, 2.0, 0.3;
    var acc =
        stan::math::normal_id_glm_lpdf<false>(y, X, alpha, beta, sigma) + jac;
    acc.grad();
    expect_eq("glmparamx lp", lp, acc.val());
    for (int k = 0; k < 12; ++k)
      expect_eq("glmparamx g" + std::to_string(k), grad[k], p(k).adj());
    stan::math::recover_memory();
  }

  // beta[:, 1, 1]: an outer array range kept in full, with fixed row/column
  // indices into every element's matrix (array[2] matrix[2,2]). The fixture
  // binds the slice to an array local before summing it, so its logical array
  // view is checked along with the value and every gradient against the var
  // path.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/idxarray3d.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/idxarray3d.mir"), d);
    check(lm.n_unconstrained == 8, "idxarray3d 8 unconstrained");
    Executor lex(std::move(lm.program));
    double q[8];
    for (int k = 0; k < 8; ++k) q[k] = 0.1 * (k + 1) - 0.4;
    for (int k = 0; k < 8; ++k) lex.params_data()[k] = q[k];
    double grad[8];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    // Column-major within each matrix, array-major overall. Filled by
    // element rather than Eigen's comma initializer, which always reads
    // row-major regardless of the matrix's own storage order.
    Eigen::Matrix<var, -1, -1> b1(2, 2), b2(2, 2);
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 2; ++i) {
        b1(i, j) = q[j * 2 + i];
        b2(i, j) = q[4 + j * 2 + i];
      }
    var acc =
        stan::math::normal_lpdf<true>(stan::math::to_vector(b1), 0.0, 1.0) +
        stan::math::normal_lpdf<true>(stan::math::to_vector(b2), 0.0, 1.0) +
        b1(0, 0) + b2(0, 0);
    acc.grad();
    expect_true_lp("idxarray3d lp", lp, -0.4200000000000001132427485, 1);
    Eigen::Matrix<var, -1, -1> both[2] = {b1, b2};
    for (int e = 0, k = 0; e < 2; ++e)
      for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 2; ++i, ++k)
          expect_eq("idxarray3d g" + std::to_string(k), grad[k],
                    both[e](i, j).adj());
    stan::math::recover_memory();
  }

  // state_probs[1, 1, 1:2]: a full array-index prefix pins one row_vector
  // leaf element (array[2, 2] row_vector[3]), then a trailing range reads
  // inside it. Check the gathered sum and every gradient against the var
  // path.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/idxrowvec.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/idxrowvec.mir"), d);
    check(lm.n_unconstrained == 12, "idxrowvec 12 unconstrained");
    Executor lex(std::move(lm.program));
    double q[12];
    for (int k = 0; k < 12; ++k) q[k] = 0.1 * (k + 1) - 0.6;
    for (int k = 0; k < 12; ++k) lex.params_data()[k] = q[k];
    double grad[12];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    // Array-major (row, then column), each row_vector[3] contiguous.
    Eigen::Matrix<var, 1, -1> sp[2][2];
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) {
        Eigen::Matrix<var, 1, -1> v(3);
        const int base = (i * 2 + j) * 3;
        v << q[base], q[base + 1], q[base + 2];
        sp[i][j] = v;
      }
    var acc = sp[0][0](0) + sp[0][0](1);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        acc += stan::math::normal_lpdf<true>(sp[i][j], 0.0, 1.0);
    acc.grad();
    expect_eq("idxrowvec lp", lp, acc.val());
    for (int i = 0, k = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        for (int c = 0; c < 3; ++c, ++k)
          expect_eq("idxrowvec g" + std::to_string(k), grad[k],
                    sp[i][j](c).adj());
    stan::math::recover_memory();
  }

  // H[1, :, :] = seed * theta: an explicit `:` for every leaf dimension
  // after a full array-index prefix, on array[2] matrix[2, 2] H. Checks lp
  // and the gradient against the var path built from the same statements
  // (H[1] = theta*I, H[2] = I, both normal(0,1) on to_vector, plus
  // theta ~ normal(0,1)).
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/idxassign.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/idxassign.mir"), d);
    check(lm.n_unconstrained == 1, "idxassign 1 unconstrained");
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = -0.6;
    double grad[1];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    var theta = -0.6;
    Eigen::Matrix<var, -1, -1> seed =
        Eigen::Matrix<double, -1, -1>::Identity(2, 2);
    Eigen::Matrix<var, -1, -1> h1 = seed * theta, h2 = seed;
    var acc =
        stan::math::normal_lpdf<true>(stan::math::to_vector(h1), 0.0, 1.0) +
        stan::math::normal_lpdf<true>(stan::math::to_vector(h2), 0.0, 1.0) +
        stan::math::normal_lpdf<true>(theta, 0.0, 1.0);
    acc.grad();
    expect_ulp("idxassign lp", lp, acc.val(), 2);
    expect_eq("idxassign g0", grad[0], theta.adj());
    stan::math::recover_memory();
  }

  // m[1, :] = r: an explicit `:` for the one remaining dimension after a
  // single-index prefix, on a plain flat array[2, 3] real -- no container
  // leaf at all, unlike idxassign above. Covers
  // unsupported_inline_ode_index_assignment's UDF-body write shape.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/rowassign2d.json"));
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/rowassign2d.mir"), d);
    check(lm.n_unconstrained == 3, "rowassign2d 3 unconstrained");
    Executor lex(std::move(lm.program));
    double q[3] = {0.3, -0.7, 1.1};
    for (int k = 0; k < 3; ++k) lex.params_data()[k] = q[k];
    double grad[3];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> r(3);
    for (int k = 0; k < 3; ++k) r(k) = q[k];
    var acc = r(0) + r(1) + r(2) + stan::math::normal_lpdf<true>(r, 0.0, 1.0);
    acc.grad();
    expect_ulp("rowassign2d lp", lp, acc.val(), 2);
    for (int k = 0; k < 3; ++k)
      expect_eq("rowassign2d g" + std::to_string(k), grad[k], r(k).adj());
    stan::math::recover_memory();
  }

  // unsupported_undeclared_inline_solve, verbatim (see the fixture comment):
  // a triply-nested inlined UDF chain whose innermost while loop has a
  // compile-time-dead early-return branch (`if (N == 0) return 0;`, N is
  // always >= 1 here). The lowering folds that branch away, so the
  // while loop's carved runtime-control region has to write its own
  // inlined return-temp with no live-in binding to import. `y` never
  // reaches target, so lp is exactly normal(0,1) on theta regardless of
  // whether the ODE math inside is right; this checks that it still
  // compiles and grades correctly.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/inlinesolve.json"));
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/inlinesolve.mir"), d);
    check(lm.n_unconstrained == 1, "inlinesolve 1 unconstrained");
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = -1.664154007900521;
    double grad[1];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    var theta = -1.664154007900521;
    var acc = stan::math::normal_lpdf<true>(theta, 0.0, 1.0);
    acc.grad();
    expect_eq("inlinesolve lp", lp, acc.val());
    expect_eq("inlinesolve g0", grad[0], theta.adj());
    stan::math::recover_memory();
  }

  // reject() with a literal-only message, inside a UDF's data-dependent
  // branch (unsupported_FnReject, verbatim). z >= 0 never takes the reject
  // arm, so lp is exactly normal(0, 1) on z; the model's effective support
  // is z >= 0 (checked() rejects the rest), which is what makes it proper.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/rejectguard.json"));
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/rejectguard.mir"), d);
    check(lm.n_unconstrained == 1, "rejectguard 1 unconstrained");
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.7;
    double grad[1];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    var z = 0.7;
    var acc = stan::math::normal_lpdf<false>(z, 0.0, 1.0);
    acc.grad();
    expect_eq("rejectguard lp", lp, acc.val());
    expect_eq("rejectguard g0", grad[0], z.adj());
    stan::math::recover_memory();
  }
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/rejectguard.json"));
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/rejectguard.mir"), d);
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = -0.115;
    double grad[1];
    bool threw = false;
    try {
      lex.gradient(grad);
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw, "rejectguard throws for negative z");
  }

  // min/max of a contiguous `v[lo:hi]` range slice of a parameter vector or
  // row-vector (unsupported_minmax_expression, generalized): the classifier
  // used to accept only a bare vector variable for the native extrema
  // reduction, so a sliced argument fell all the way back to an interpreter,
  // which has no log_prob path at all.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/sliceminmax.json"));
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/sliceminmax.mir"), d);
    check(count_extrema(lm) == 4, "sliceminmax extrema reduction census");
    check(lm.n_unconstrained == 8, "sliceminmax 8 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[] = {0.4, -0.2, 0.9, 0.1, -0.5, 0.3, 0.8, -0.7};
    std::copy(q, q + 8, lex.params_data());
    double grad[8];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> x(4);
    Eigen::Matrix<var, 1, -1> r(4);
    for (int i = 0; i < 4; ++i) x(i) = q[i];
    for (int i = 0; i < 4; ++i) r(i) = q[4 + i];
    var vspan =
        stan::math::max(x.segment(0, 3)) - stan::math::min(x.segment(0, 3));
    var rspan =
        stan::math::max(r.segment(1, 3)) - stan::math::min(r.segment(1, 3));
    var acc = stan::math::std_normal_lpdf<true>(x) +
              stan::math::std_normal_lpdf<true>(r) +
              stan::math::normal_lpdf<false>(vspan, 0.0, 1.0) +
              stan::math::normal_lpdf<false>(rspan, 0.0, 1.0);
    acc.grad();
    expect_eq("sliceminmax lp", lp, acc.val());
    for (int i = 0; i < 4; ++i)
      expect_eq("sliceminmax gx" + std::to_string(i), grad[i], x(i).adj());
    for (int i = 0; i < 4; ++i)
      expect_eq("sliceminmax gr" + std::to_string(i), grad[4 + i], r(i).adj());
    stan::math::recover_memory();
  }

  // prod of a contiguous `v[lo:hi]` range slice of a parameter vector or
  // row-vector (unsupported_prod, generalized): same gap as the extrema
  // classifier above, in the surface/grouping classifiers `prod` lowering
  // uses instead.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/sliceprod.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/sliceprod.mir"), d);
    check(count_opcode(lm, OP_PROD_VEC) == 2, "sliceprod opcode census");
    for (const ir::KernelSite* site : testutil::direct_sites(lm.program))
      if (site->opcode == OP_PROD_VEC)
        check(site->variant == 0, "sliceprod product in ascending order");
    check(lm.n_unconstrained == 8, "sliceprod 8 unconstrained");
    Executor lex(std::move(lm.program));
    const double q[] = {0.4, -0.2, 0.9, 0.1, -0.5, 0.3, 0.8, -0.7};
    std::copy(q, q + 8, lex.params_data());
    double grad[8];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> x(4);
    Eigen::Matrix<var, 1, -1> r(4);
    for (int i = 0; i < 4; ++i) x(i) = q[i];
    for (int i = 0; i < 4; ++i) r(i) = q[4 + i];
    var vprod = stan::math::prod(x.segment(0, 3));
    var rprod = stan::math::prod(r.segment(1, 3));
    var acc = stan::math::std_normal_lpdf<true>(x) +
              stan::math::std_normal_lpdf<true>(r) +
              stan::math::normal_lpdf<false>(vprod, 0.0, 1.0) +
              stan::math::normal_lpdf<false>(rprod, 0.0, 1.0);
    acc.grad();
    // Compensated std_normal_lpdf accumulation in StanLIR is 0.54 ULP from
    // exact vs Stan Math's 1.46 ULP uncompensated sum (2 ULP difference).
    expect_ulp("sliceprod lp", lp, acc.val(), 2);
    for (int i = 0; i < 4; ++i)
      expect_eq("sliceprod gx" + std::to_string(i), grad[i], x(i).adj());
    for (int i = 0; i < 4; ++i)
      expect_eq("sliceprod gr" + std::to_string(i), grad[4 + i], r(i).adj());
    stan::math::recover_memory();
  }

  // A container-valued normal_lpdf inside a data-dependent while loop
  // (unsupported_normal_lpdf_container, verbatim): the loop forces the call
  // through the register machine's runtime-control region compiler, which
  // emits one kernel CALL on the registered density, so stan-math's own
  // vectorized normal_lpdf runs -- the same call CmdStan's generated code
  // makes -- rather than N scalar calls summed by hand, which would round
  // differently. No parameters, so the model has one lp:
  // N identical calls (the loop body does not touch y/mu/sigma), matched
  // against N stan::math::normal_lpdf<false> calls over the same data.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/densityvec.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/densityvec.mir"), d);
    check(lm.n_unconstrained == 0, "densityvec 0 unconstrained");
    Executor lex(std::move(lm.program));
    double grad[1];
    const double lp = lex.gradient(grad);

    const double ky[] = {0.5, -1.2, 2.0};
    const double kmu[] = {0.1, -0.3, 1.5};
    const double ksigma[] = {1.0, 0.7, 2.2};
    Eigen::Map<const Eigen::VectorXd> y(ky, 3);
    Eigen::Map<const Eigen::RowVectorXd> mu(kmu, 3);
    Eigen::Map<const Eigen::RowVectorXd> sigma(ksigma, 3);
    const double reference = 3 * stan::math::normal_lpdf<false>(y, mu, sigma);
    expect_eq("densityvec lp", lp, reference);
  }

  // The same, with a parameter feeding one container argument (`mu`, via
  // `rep_row_vector`): the density call has to give the right gradient too,
  // not just reproduce a data-only lp.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/densityvecgrad.json"));
    CompiledModel lm =
        compile_model(slurp("tests/fixtures/densityvecgrad.mir"), d);
    check(lm.n_unconstrained == 1, "densityvecgrad 1 unconstrained");
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.6;
    double grad[1];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    const double ky[] = {0.5, -1.2, 2.0};
    const double ksigma[] = {1.0, 0.7, 2.2};
    Eigen::Map<const Eigen::VectorXd> y(ky, 3);
    Eigen::Map<const Eigen::RowVectorXd> sigma(ksigma, 3);
    var a = 0.6;
    Eigen::Matrix<var, 1, -1> mu = Eigen::Matrix<var, 1, -1>::Constant(3, a);
    var acc = 3 * stan::math::normal_lpdf<false>(y, mu, sigma) +
              stan::math::std_normal_lpdf<true>(a);
    acc.grad();
    expect_eq("densityvecgrad lp", lp, acc.val());
    expect_ulp("densityvecgrad g0", grad[0], a.adj(), 2);
    stan::math::recover_memory();
  }

  // A threshold count taken with num_elements of an expression, the shape
  // brms's category-specific ordinal families write, against the same model
  // with the expression bound to a local first.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/csthres.json"));
    CompiledModel expression =
        compile_model(slurp("tests/fixtures/csthres.mir"), d);
    CompiledModel bound =
        compile_model(slurp("tests/fixtures/csthresbound.mir"), d);
    check(expression.n_unconstrained == 12, "csthres 12 unconstrained");
    check(bound.n_unconstrained == 12, "csthresbound 12 unconstrained");
    Executor ex(std::move(expression.program)), bx(std::move(bound.program));
    double point[12];
    for (int i = 0; i < 12; ++i) point[i] = 0.3 * i - 1.1;
    std::copy(point, point + 12, ex.params_data());
    std::copy(point, point + 12, bx.params_data());
    double ga[12], gb[12];
    expect_eq("csthres lp", ex.gradient(ga), bx.gradient(gb));
    for (int i = 0; i < 12; ++i)
      expect_eq("csthres g" + std::to_string(i), ga[i], gb[i]);
  }

  // A data-determined while whose body declares array[nobs[i]] int, the shape
  // brms's unstr() autocorrelation lpdf writes, against the same arithmetic
  // spelled as a for over the same groups.
  {
    DataMap d =
        DataMap::from_json(slurp("tests/fixtures/whilegrouplocal.json"));
    CompiledModel loop =
        compile_model(slurp("tests/fixtures/whilegrouplocal.mir"), d);
    CompiledModel unrolled =
        compile_model(slurp("tests/fixtures/whilegroupfor.mir"), d);
    check(loop.n_unconstrained == 5, "whilegrouplocal 5 unconstrained");
    check(unrolled.n_unconstrained == 5, "whilegroupfor 5 unconstrained");
    Executor ex(std::move(loop.program)), bx(std::move(unrolled.program));
    for (int i = 0; i < 5; ++i) {
      ex.params_data()[i] = 0.4 * i - 0.9;
      bx.params_data()[i] = 0.4 * i - 0.9;
    }
    double ga[5], gb[5];
    expect_eq("whilegroup lp", ex.gradient(ga), bx.gradient(gb));
    for (int i = 0; i < 5; ++i)
      expect_eq("whilegroup g" + std::to_string(i), ga[i], gb[i]);
  }

  // multiply_lower_tri_self_transpose on a matrix parameter whose upper
  // triangle is not zero (unsupported_multiply_lower_tri_self_transpose).
  // The program used to spell it TRANSPOSE + GEMM, which is A * A' and reads
  // the entries stan-math drops; a dedicated opcode calls the same overload
  // CmdStan does, so both the value and the triangular pullback match.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/mltmask.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/mltmask.mir"), d);
    check(count_opcode(lm, OP_MULT_LOWER_TRI_SELF_TRANSPOSE) == 1,
          "mltmask opcode census");
    check(count_opcode(lm, OP_GEMM) == 0, "mltmask does not reach GEMM");
    check(lm.n_unconstrained == 9, "mltmask 9 unconstrained");
    Executor lex(std::move(lm.program));
    // Column-major, with a deliberately large upper triangle: A * A' would
    // differ from the answer in the first entry alone by 5^2 + 9^2.
    const double a[9] = {1.0, 0.4, -0.2, 5.0, 2.0, 0.7, 9.0, 8.0, 3.0};
    std::copy(a, a + 9, lex.params_data());
    double grad[9];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, -1> A(3, 3);
    for (int c = 0, k = 0; c < 3; ++c)
      for (int r = 0; r < 3; ++r, ++k) A(r, c) = a[k];
    auto P = stan::math::multiply_lower_tri_self_transpose(A);
    var acc = P(0, 0) - P(1, 2) + P(2, 1) +
              stan::math::std_normal_lpdf<true>(
                  Eigen::Matrix<var, -1, 1>(stan::math::to_vector(A)));
    acc.grad();
    expect_eq("mltmask lp", lp, acc.val());
    for (int c = 0, k = 0; c < 3; ++c)
      for (int r = 0; r < 3; ++r, ++k)
        expect_eq("mltmask g" + std::to_string(k), grad[k], A(r, c).adj());
    stan::math::recover_memory();
  }

  // The same call inside a while loop.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/mltgrad.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/mltgrad.mir"), d);
    check(lm.n_unconstrained == 9, "mltgrad 9 unconstrained");
    Executor lex(std::move(lm.program));
    const double a[9] = {1.0, 0.4, -0.2, 5.0, 2.0, 0.7, 9.0, 8.0, 3.0};
    std::copy(a, a + 9, lex.params_data());
    double grad[9];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, -1> A(3, 3);
    for (int c = 0, k = 0; c < 3; ++c)
      for (int r = 0; r < 3; ++r, ++k) A(r, c) = a[k];
    var acc = 0.0;
    // The instruction sits in the loop body, so the product is formed once
    // per iteration; one call scaled by two would be a different tape.
    for (int it = 0; it < 2; ++it) {
      auto P = stan::math::multiply_lower_tri_self_transpose(A);
      acc += P(0, 0) - P(1, 2) + P(2, 1);
    }
    acc += stan::math::std_normal_lpdf<true>(
        Eigen::Matrix<var, -1, 1>(stan::math::to_vector(A)));
    acc.grad();
    expect_eq("mltgrad lp", lp, acc.val());
    for (int c = 0, k = 0; c < 3; ++c)
      for (int r = 0; r < 3; ++r, ++k)
        expect_eq("mltgrad g" + std::to_string(k), grad[k], A(r, c).adj());
    stan::math::recover_memory();
  }

  // A parameter sized by a transformed-data for-loop accumulator
  // (sumnt2 += nts[i] * nts[i]) rather than a bare data value: the
  // transformed-data interpreter used to lose the accumulator's int-ness on
  // the first whole-variable reassignment, so its later use as a size
  // expression looked like an unresolvable runtime value. nots=3,
  // nts=[1,2,3] makes sumnt2 = 1+4+9 = 14.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/tdintsize.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/tdintsize.mir"), d);
    check(lm.n_unconstrained == 14, "tdintsize 14 unconstrained");
    Executor lex(std::move(lm.program));
    for (int k = 0; k < 14; ++k) lex.params_data()[k] = 0.1 * (k + 1) - 0.7;
    double grad[14];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> x(14);
    for (int k = 0; k < 14; ++k) x(k) = 0.1 * (k + 1) - 0.7;
    var acc = stan::math::normal_lpdf<true>(x, 0.0, 1.0);
    acc.grad();
    expect_eq("tdintsize lp", lp, acc.val());
    for (int k = 0; k < 14; ++k)
      expect_eq("tdintsize g" + std::to_string(k), grad[k], x(k).adj());
    stan::math::recover_memory();

    check(lm.write_array && !lm.write_array->truncated,
          "tdintsize prepared write_array compiled");
    if (lm.write_array && !lm.write_array->truncated) {
      Executor wx(std::move(lm.write_array->program));
      for (int k = 0; k < 14; ++k) wx.params_data()[k] = 0.1 * (k + 1) - 0.7;
      wx.run_forward_only();
      int found = 0;
      for (const auto& col : lm.write_array->columns) {
        if (col.name == "prepared_size") {
          ++found;
          expect_eq("tdintsize prepared integer", *wx.value_ptr(col.slot), 14);
        } else if (col.name == "prepared_leaf") {
          ++found;
          check(col.len == 12 && col.rows == 3,
                "tdintsize prepared leaf keeps matrix geometry");
          for (int k = 0; k < 12; ++k)
            expect_eq("tdintsize prepared leaf " + std::to_string(k),
                      wx.value_ptr(col.slot)[col.storage_index(k)], 16);
        }
      }
      check(found == 2, "tdintsize writes prepared integer and shaped leaf");
    }
  }

  // profile("name") { ... } wraps ordinary statements purely for stanc's own
  // timing output; the reader unwraps it to a plain block, so this should
  // compile and grade exactly as if the wrapper were absent.
  {
    DataMap d = DataMap::from_json(slurp("tests/fixtures/profile.json"));
    CompiledModel lm = compile_model(slurp("tests/fixtures/profile.mir"), d);
    check(lm.n_unconstrained == 1, "profile 1 unconstrained");
    Executor lex(std::move(lm.program));
    lex.params_data()[0] = 0.4;
    double grad[1];
    const double lp = lex.gradient(grad);

    using stan::math::var;
    var x = 0.4;
    var acc = stan::math::normal_lpdf<false>(x, 0.0, 1.0) +
              stan::math::normal_lpdf<false>(0.7, x, 1.0);
    acc.grad();
    expect_eq("profile lp", lp, acc.val());
    expect_eq("profile g0", grad[0], x.adj());
    stan::math::recover_memory();
  }

  // Simplex + dirichlet: gradient vs the var path (simplex_constrain and
  // dirichlet_lpdf composed exactly as the lowering emits them).
  {
    DataMap d;
    d.set_int("K", 3);
    CompiledModel sm = compile_model(slurp("tests/fixtures/simp.mir"), d);
    check(sm.n_unconstrained == 2, "simplex K-1 unconstrained");
    Executor sex(std::move(sm.program));
    sex.params_data()[0] = 0.3;
    sex.params_data()[1] = -0.8;
    double sg[2], slp = sex.gradient(sg);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> y(2);
    y(0) = 0.3;
    y(1) = -0.8;
    var jac = 0.0;
    auto theta = stan::math::simplex_constrain(y, jac);
    Eigen::VectorXd alpha(3);
    for (int i = 0; i < 3; ++i) alpha(i) = 2.0;
    var lp = stan::math::dirichlet_lpdf<true>(theta, alpha) + jac;
    lp.grad();
    expect_eq("simplex lp", slp, lp.val());
    expect_ulp("simplex g0", sg[0], y(0).adj());
    expect_ulp("simplex g1", sg[1], y(1).adj());
    stan::math::recover_memory();
  }

  // cholesky_factor_corr[K] lowers to K*(K-1)/2 unconstrained parameters.
  // The unsupported-transform error path is covered by the
  // unsupported-function check below.
  {
    CompiledModel cm = compile_model(slurp("tests/fixtures/chol.mir"), [] {
      DataMap d;
      d.set_int("K", 3);
      return d;
    }());
    check(cm.n_unconstrained == 3, "cholesky_corr unconstrained size is 3");
  }
  // Control flow on a parameter: an `if` and a ternary whose conditions
  // depend on mu and sigma cannot pick an arm at load time, so lowering
  // keeps each as a runtime branch. The gradient must be the one
  // the taken arm implies -- the reference below branches on the same
  // values, which is exactly what CmdStan's generated C++ does.
  //
  // Both arms of both constructs are covered: case 0 takes the if's THEN
  // and the ternary's THEN, case 1 takes both ELSEs.
  {
    DataMap d;
    d.set_real("y", 1.75);
    CompiledModel lm = compile_model(slurp("tests/fixtures/paramcond.mir"), d);

    Executor lex(std::move(lm.program));
    const double pts[2][2] = {{0.3, -0.2}, {-0.4, 0.5}};
    for (int c = 0; c < 2; ++c) {
      lex.params_data()[0] = pts[c][0];
      lex.params_data()[1] = pts[c][1];
      double grad[2] = {0, 0};
      const double lp = lex.gradient(grad);

      using stan::math::var;
      var u_mu = pts[c][0], u_sig = pts[c][1];
      var sigma = stan::math::exp(u_sig);
      var acc = u_sig;  // lower=0 jacobian
      var m = stan::math::value_of(u_mu) > 0 ? u_mu * 2.0 : -u_mu;
      var w = stan::math::value_of(u_mu) > 0 ? 1.0 + sigma : 3.0 * sigma;
      var s = stan::math::value_of(sigma) < 1 ? 1.0 / sigma : sigma;
      // `~` lowers propto, so the reference drops the same constant.
      acc += stan::math::normal_lpdf<true>(1.75, m, s * w);
      // The target-increment branch: propto OFF, as written.
      acc += stan::math::value_of(u_mu) > stan::math::value_of(sigma)
                 ? stan::math::normal_lpdf<false>(1.75, u_mu, 1.0)
                 : stan::math::normal_lpdf<false>(1.75, sigma, 1.0);
      acc.grad();
      const std::string tag = "paramcond" + std::to_string(c);
      // lp sums three target terms; the reference accumulates them in one
      // var chain, so the last bit is an ordering artifact. Both lp and
      // gradients are checked to ULP tolerance.
      expect_ulp(tag + " lp", lp, acc.val());
      expect_ulp(tag + " dmu", grad[0], u_mu.adj());
      expect_ulp(tag + " dsigma", grad[1], u_sig.adj());
      stan::math::recover_memory();
    }
  }

  // A shape-only guard on a parameter matrix is fixed when the data is
  // bound, despite the matrix values remaining autodiffable.  It must fold
  // before the UDF's synthetic early-return loop is lowered: the resulting
  // design matrix is parameter-free (as normal_id_glm requires) and no
  // runtime branch remains.
  {
    const std::string mir = slurp("tests/fixtures/shape_named_guard.mir");
    for (int n : {0, 3}) {
      DataMap d;
      d.set_int("n", n);
      d.set_real_array("y", {5.0});
      CompiledModel cm = compile_model(mir, d);
      const std::string tag = "named shape guard " + std::to_string(n);
      check(cm.n_unconstrained == 2 * n + 2, tag + " parameter count");

      Executor ex(std::move(cm.program));
      for (int i = 0; i < 2 * n; ++i) ex.params_data()[i] = 0.1 * (i + 1);
      ex.params_data()[2 * n] = 0.5;
      ex.params_data()[2 * n + 1] = 0.25;
      std::vector<double> grad(static_cast<size_t>(2 * n + 2));
      const double lp = ex.gradient(grad.data());
      const double x = n == 0 ? 1.0 : 2.0;
      const double residual = 5.0 - (0.5 + x * 0.25);
      expect_eq(tag + " lp", lp, -0.5 * residual * residual);
      for (int i = 0; i < 2 * n; ++i)
        expect_eq(tag + " matrix grad " + std::to_string(i), grad[i], 0.0);
      expect_eq(tag + " alpha grad", grad[2 * n], residual);
      expect_eq(tag + " beta grad", grad[2 * n + 1], x * residual);
    }
  }

  // The same proof through a matrix view.  Empty and duplicate gather lists
  // determine geometry without materializing the two-dimensional gather,
  // while a reached out-of-bounds selector retains Stan's bind-time error.
  {
    const std::string mir = slurp("tests/fixtures/shape_indexed_guard.mir");
    const auto run = [&](const std::vector<int>& idx, double scale,
                         const std::string& tag) {
      DataMap d;
      d.set_int("K", static_cast<int>(idx.size()));
      d.set_int_array("idx", idx);
      CompiledModel cm = compile_model(mir, d);
      check(cm.n_unconstrained == 10, tag + " parameter count");
      Executor ex(std::move(cm.program));
      for (int i = 0; i < 9; ++i) ex.params_data()[i] = 0.1 * (i + 1);
      ex.params_data()[9] = 0.5;
      double grad[10] = {};
      expect_eq(tag + " lp", ex.gradient(grad), 0.5 * scale);
      for (int i = 0; i < 9; ++i)
        expect_eq(tag + " matrix grad " + std::to_string(i), grad[i], 0.0);
      expect_eq(tag + " theta grad", grad[9], scale);
    };
    run({}, 1.0, "indexed shape guard empty");
    run({1}, 1.0, "indexed shape guard row and column");
    run({2, 2}, 2.0, "indexed shape guard duplicate");

    // Stan raises the index error when the log density runs, and so does
    // the compiled program: the selector is checked where it is reached.
    DataMap bad;
    bad.set_int("K", 2);
    bad.set_int_array("idx", {1, 4});
    bool threw = false;
    try {
      CompiledModel cm = compile_model(mir, bad);
      Executor ex(std::move(cm.program));
      for (int i = 0; i < 10; ++i) ex.params_data()[i] = 0.1 * (i + 1);
      double grad[10] = {};
      (void)ex.gradient(grad);
    } catch (const std::exception& e) {
      threw = std::string(e.what()).find(
                  "index 4 out of range; expecting index to be between 1 "
                  "and 3") != std::string::npos;
    }
    check(threw, "indexed shape guard rejects reached out-of-bounds index");
  }

  // Static-shape specialization is lazy across && and ||.  Both bad gathers
  // below are unreachable through boolean, statement, and expression-ternary
  // control, so they neither become eager bounds errors nor force runtime
  // control.
  {
    DataMap d;
    d.set_int_array("empty", {});
    d.set_int_array("valid", {1});
    d.set_int_array("bad", {3});
    CompiledModel cm =
        compile_model(slurp("tests/fixtures/shape_guard_lazy.mir"), d);
    check(cm.n_unconstrained == 5, "lazy shape guard parameter count");
    Executor ex(std::move(cm.program));
    for (int i = 0; i < 4; ++i) ex.params_data()[i] = 0.1 * (i + 1);
    ex.params_data()[4] = 0.5;
    double grad[5] = {};
    expect_eq("lazy shape guard lp", ex.gradient(grad), 0.5);
    for (int i = 0; i < 4; ++i)
      expect_eq("lazy shape guard matrix grad " + std::to_string(i), grad[i],
                0.0);
    expect_eq("lazy shape guard theta grad", grad[4], 1.0);
  }

  // A partially specialized || has two distinct outcomes.  With an empty
  // matrix the shape lhs is true and a genuine parameter rhs is dead.  With
  // a nonempty matrix the same rhs remains a runtime condition.  The preceding
  // flag guard also pins the opposite walk: a false shape lhs followed by a
  // true data-only rhs still folds completely.
  {
    const std::string mir = slurp("tests/fixtures/shape_partial_guard.mir");
    for (int n : {0, 2}) {
      DataMap d;
      d.set_int("n", n);
      d.set_int("flag", 1);
      CompiledModel cm = compile_model(mir, d);
      const std::string tag = "partial shape guard " + std::to_string(n);
      check(cm.n_unconstrained == 2 * n + 1, tag + " parameter count");
      Executor ex(std::move(cm.program));
      for (int i = 0; i < 2 * n; ++i) ex.params_data()[i] = 0.1 * (i + 1);
      for (double theta : {0.5, -0.5}) {
        ex.params_data()[2 * n] = theta;
        std::vector<double> grad(static_cast<size_t>(2 * n + 1));
        const double scale = n == 0 || theta > 0.0 ? 11.0 : 21.0;
        expect_eq(tag + " lp " + std::to_string(theta),
                  ex.gradient(grad.data()), scale * theta);
        for (int i = 0; i < 2 * n; ++i)
          expect_eq(tag + " matrix grad " + std::to_string(i), grad[i], 0.0);
        expect_eq(tag + " theta grad " + std::to_string(theta), grad[2 * n],
                  scale);
      }
    }
  }

  // A data-only UDF returns an integer array whose size depends on the
  // values, not only on the argument's declared extent.  The structured
  // while keeps its runtime trip count, while the MIR interpreter supplies
  // the constant array value and shape at the region boundary. Exercise the
  // same result through generated quantities for multiple and empty matches.
  {
    const auto check_case = [&](const std::string& tag, const DataMap& d,
                                const std::vector<int>& selected,
                                double positive_lp, double positive_grad) {
      CompiledModel cm =
          compile_model(slurp("tests/fixtures/runtime_int_array_udf.mir"), d);
      Executor ex(cm.program);
      double grad = 0.0;
      ex.params_data()[0] = 0.5;
      expect_eq(tag + " lp", ex.gradient(&grad), positive_lp);
      expect_eq(tag + " grad", grad, positive_grad);
      ex.params_data()[0] = -0.5;
      expect_eq(tag + " no-loop lp", ex.gradient(&grad), -0.5);
      expect_eq(tag + " no-loop grad", grad, 1.0);

      check(cm.write_array && !cm.write_array->truncated,
            tag + " write_array compiled");
      if (!cm.write_array || cm.write_array->truncated.has_value()) return;
      Executor wex(std::move(cm.write_array->program));
      wex.params_data()[0] = 0.5;
      wex.run_forward_only();
      std::map<std::string, double> got;
      bool found_selected = false;
      for (const auto& column : cm.write_array->columns) {
        if (column.name == "selected") {
          found_selected = true;
          check(column.len == (int64_t)selected.size(),
                tag + " write_array selected extent");
          const double* value = wex.value_ptr(column.slot);
          for (size_t k = 0; k < selected.size(); ++k)
            expect_eq(tag + " write_array selected " + std::to_string(k),
                      value[k], selected[k]);
        } else {
          got[column.name] = wex.value_ptr(column.slot)[0];
        }
      }
      check(found_selected, tag + " write_array has selected");
      const auto expect_column = [&](const std::string& name, double want) {
        const auto it = got.find(name);
        check(it != got.end(), tag + " write_array has " + name);
        if (it != got.end())
          expect_eq(tag + " write_array " + name, it->second, want);
      };
      expect_column("selected_count", selected.size());
      double sum = 0;
      for (int value : selected) sum += value;
      expect_column("selected_sum", sum);
    };

    check_case(
        "runtime int-array UDF",
        DataMap::from_json(slurp("tests/fixtures/runtime_int_array_udf.json")),
        {1, 3}, 3.5, 7.0);
    DataMap multiple;
    multiple.set_int("N", 5);
    multiple.set_int_array("x", {1, 0, 1, 1, 0});
    check_case("runtime int-array UDF multiple", multiple, {1, 3, 4}, 6.0,
               12.0);
    DataMap empty;
    empty.set_int("N", 0);
    empty.set_int_array("x", {});
    check_case("runtime int-array UDF empty", empty, {}, 0.5, 1.0);
  }

  // A gather of a parameter matrix inside a branch on a parameter: the
  // inlined UDF takes rows() of x[idx, idx] as its own local extent.
  {
    CompiledModel cm = compile_model(
        slurp("tests/fixtures/gather_rows_udf.mir"),
        DataMap::from_json(slurp("tests/fixtures/gather_rows_udf.json")));
    const std::string tag = "gather rows udf ";
    check(cm.n_unconstrained == 10, tag + "unconstrained count");
    Executor ex(std::move(cm.program));
    const double xv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double grad[10];

    ex.params_data()[0] = 0.5;
    std::copy(xv, xv + 9, ex.params_data() + 1);
    const double positive_lp = ex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, -1> x(3, 3);
    for (int c = 0, k = 0; c < 3; ++c)
      for (int r = 0; r < 3; ++r, ++k) x(r, c) = xv[k];
    var theta = 0.5;
    var sum_m = x(0, 0) + x(2, 0) + x(0, 2) + x(2, 2);
    var acc = (2.0 + sum_m) * theta + theta;
    acc.grad();
    expect_eq(tag + "positive lp", positive_lp, acc.val());
    expect_eq(tag + "positive theta grad", grad[0], theta.adj());
    for (int c = 0, k = 0; c < 3; ++c)
      for (int r = 0; r < 3; ++r, ++k)
        expect_eq(tag + "positive x grad " + std::to_string(k), grad[1 + k],
                  x(r, c).adj());
    stan::math::recover_memory();

    ex.params_data()[0] = -0.5;
    std::copy(xv, xv + 9, ex.params_data() + 1);
    const double negative_lp = ex.gradient(grad);
    expect_eq(tag + "negative lp", negative_lp, -0.5);
    expect_eq(tag + "negative theta grad", grad[0], 1.0);
    for (int k = 0; k < 9; ++k)
      expect_eq(tag + "negative x grad " + std::to_string(k), grad[1 + k], 0.0);
  }

  // A matrix row in a region. Two facts to pin: which elements the row is
  // -- three apart, in column-major storage -- and the order the sum
  // accumulates them, which has to be the ascending one stan-math uses on
  // a strided block. The expectation is built in that order rather than
  // written as a decimal.
  {
    CompiledModel cm = compile_model(
        slurp("tests/fixtures/paramcond_matrixrow.mir"), DataMap());
    Executor ex(std::move(cm.program));
    const int64_t n = ex.n_params();
    check(n == 13, "parameter-condition matrix row parameter count");
    for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = 0.1 * (double)(i + 1);
    ex.params_data()[12] = 0.5;
    std::vector<double> grad((size_t)n);
    double want = stan::math::square(ex.params_data()[1]);
    for (int j = 1; j < 4; ++j)
      want += stan::math::square(ex.params_data()[1 + 3 * j]);
    expect_eq("parameter-condition matrix row lp", ex.gradient(grad.data()),
              want);
    for (int64_t i = 0; i < 12; ++i)
      expect_eq("parameter-condition matrix row grad " + std::to_string(i),
                grad[(size_t)i], i % 3 == 1 ? 2.0 * ex.params_data()[i] : 0.0);
    expect_eq("parameter-condition matrix row theta grad", grad[12], 0.0);
    // The other arm never reads the row.
    ex.params_data()[12] = -0.5;
    expect_eq("parameter-condition matrix row else lp",
              ex.gradient(grad.data()), -0.5);
    for (int64_t i = 0; i < 12; ++i)
      expect_eq("parameter-condition matrix row else grad " + std::to_string(i),
                grad[(size_t)i], 0.0);
  }

  // Diagonal pre/post multiplication in a runtime region must replay the
  // stan-math operations themselves. Their callbacks reduce all coefficients
  // for one vector element at once; scalarizing the products changes both the
  // accumulation order and when a prior adjoint is added.
  {
    CompiledModel cm = compile_model(
        slurp("tests/fixtures/paramcond_diag_multiply.mir"), DataMap());
    Executor ex(std::move(cm.program));
    constexpr int kDim = 4;
    constexpr int kMatrix = kDim * kDim;
    constexpr int kLeft = kMatrix;
    constexpr int kRight = kLeft + kDim;
    constexpr int kTheta = kRight + kDim;
    constexpr int kParams = kTheta + 1;
    check(ex.n_params() == kParams,
          "parameter-condition diagonal multiply parameter count");
    std::vector<double> grad(kParams);
    auto check_math = [&](const std::string& tag,
                          const std::vector<double>& values) {
      check(values.size() == kParams, tag + " input size");
      for (int i = 0; i < kParams; ++i) ex.params_data()[i] = values[(size_t)i];
      const double lp = ex.gradient(grad.data());

      using stan::math::var;
      Eigen::Matrix<var, Eigen::Dynamic, Eigen::Dynamic> m(kDim, kDim);
      Eigen::Matrix<var, Eigen::Dynamic, 1> left(kDim), right(kDim);
      for (int j = 0; j < kDim; ++j)
        for (int i = 0; i < kDim; ++i) m(i, j) = values[(size_t)(kDim * j + i)];
      for (int i = 0; i < kDim; ++i) {
        left(i) = values[(size_t)(kLeft + i)];
        right(i) = values[(size_t)(kRight + i)];
      }
      var ref_lp = stan::math::sum(stan::math::diag_pre_multiply(left, m)) +
                   stan::math::sum(stan::math::diag_post_multiply(m, right));
      if (values[kTheta] > 1.0) ref_lp += left(0) + right(0);
      ref_lp.grad();
      expect_ulp(tag + " lp", lp, ref_lp.val());
      for (int j = 0; j < kDim; ++j)
        for (int i = 0; i < kDim; ++i)
          expect_eq(tag + " matrix grad " + std::to_string(kDim * j + i),
                    grad[(size_t)(kDim * j + i)], m(i, j).adj());
      for (int i = 0; i < kDim; ++i) {
        expect_eq(tag + " pre vector grad " + std::to_string(i),
                  grad[(size_t)(kLeft + i)], left(i).adj());
        expect_eq(tag + " post vector grad " + std::to_string(i),
                  grad[(size_t)(kRight + i)], right(i).adj());
      }
      expect_eq(tag + " theta grad", grad[kTheta], 0.0);
      stan::math::recover_memory();
    };

    check_math(
        "parameter-condition diagonal multiply regular",
        {0.2, 0.5, -0.3, 0.7, 1.1,  -0.4, 1.3, -0.8, 0.6, 1.5, -0.2, 0.4, -0.6,
         0.9, 1.2, -0.5, 0.4, -1.1, 0.8,  1.3, -0.7, 0.3, 1.1, -0.2, 0.4});

    // With no prior adjoint, the rowwise callback keeps the trailing unit;
    // reversing four independent product callbacks loses it.
    std::vector<double> pre_cancel(kParams, 0.0);
    pre_cancel[0] = 1e16;
    pre_cancel[4] = -1e16;
    pre_cancel[8] = 1.0;
    pre_cancel[kTheta] = 0.4;
    check_math("parameter-condition diagonal pre cancellation", pre_cancel);

    // The row and column both reduce to zero. With theta > 1, stan-math adds
    // each grouped reduction once to the direct vector term's prior adjoint;
    // independent scalar callbacks instead lose that prior unit.
    std::vector<double> prior_cancel(kParams, 0.0);
    prior_cancel[0] = 1e16;
    prior_cancel[1] = -1e16;
    prior_cancel[4] = -1e16;
    prior_cancel[kTheta] = 2.0;
    check_math("parameter-condition diagonal prior cancellation", prior_cancel);

    // A contiguous four-row column takes Eigen's packet reduction path.
    // This input also distinguishes that grouping from either scalar fold.
    std::vector<double> post_cancel(kParams, 0.0);
    post_cancel[0] = 0x1.0000000000001p+0;
    post_cancel[1] = 0x1p+53;
    post_cancel[2] = -0x1p+53;
    post_cancel[3] = 0x1p-53;
    post_cancel[kTheta] = 0.4;
    check_math("parameter-condition diagonal post packet cancellation",
               post_cancel);

    ex.params_data()[kTheta] = -0.4;
    expect_eq("parameter-condition diagonal multiply else lp",
              ex.gradient(grad.data()), -0.4);
    for (int i = 0; i < kTheta; ++i)
      expect_eq("parameter-condition diagonal multiply else grad " +
                    std::to_string(i),
                grad[(size_t)i], 0.0);
    expect_eq("parameter-condition diagonal multiply else theta grad",
              grad[kTheta], 1.0);
  }

  // diagonal, which no path supported before: the region copies the
  // elements rows + 1 apart, the program spells the same extraction as a
  // strided slice, and this model uses both -- the region for the sum of
  // squares, the program for the single element added afterwards. The
  // expectation accumulates in the order the region emits.
  {
    CompiledModel cm = compile_model(
        slurp("tests/fixtures/paramcond_diagonal.mir"), DataMap());
    Executor ex(std::move(cm.program));
    const int64_t n = ex.n_params();
    check(n == 13, "parameter-condition diagonal parameter count");
    for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = 0.1 * (double)(i + 1);
    ex.params_data()[12] = 0.5;
    std::vector<double> grad((size_t)n);
    // A 3x4 matrix's diagonal is three long and steps four registers.
    double want = stan::math::square(ex.params_data()[0]);
    want += stan::math::square(ex.params_data()[4]);
    want += stan::math::square(ex.params_data()[8]);
    want += ex.params_data()[8];
    expect_eq("parameter-condition diagonal lp", ex.gradient(grad.data()),
              want);
    for (int64_t i = 0; i < 12; ++i) {
      const bool on_diagonal = i % 4 == 0;
      const double from_square = on_diagonal ? 2.0 * ex.params_data()[i] : 0.0;
      expect_eq("parameter-condition diagonal grad " + std::to_string(i),
                grad[(size_t)i], i == 8 ? from_square + 1.0 : from_square);
    }
    expect_eq("parameter-condition diagonal theta grad", grad[12], 0.0);
    // The other arm keeps the program's element and drops the region's sum.
    ex.params_data()[12] = -0.5;
    expect_eq("parameter-condition diagonal else lp", ex.gradient(grad.data()),
              -0.5 + ex.params_data()[8]);
    for (int64_t i = 0; i < 12; ++i)
      expect_eq("parameter-condition diagonal else grad " + std::to_string(i),
                grad[(size_t)i], i == 8 ? 1.0 : 0.0);
    expect_eq("parameter-condition diagonal else theta grad", grad[12], 1.0);
  }

  // The same CALL bridge also carries integer groups and structured GLM
  // layout. Check two different descriptors in one parameter-selected region
  // against Stan Math, including the pullback through both calls.
  {
    DataMap d = DataMap::from_json(
        R"({"y": 2, "N": 5, "z": [1, 0], "c": 2, "cats": [1, 3], "X": [[0.4], [-0.7]]})");
    CompiledModel dm =
        compile_model(slurp("tests/fixtures/density_runtime_shared.mir"), d);
    Executor dex(std::move(dm.program));
    double grad = 0.0;
    dex.params_data()[0] = -0.3;
    expect_eq("shared runtime density untaken lp", dex.gradient(&grad), 0.0);
    expect_eq("shared runtime density untaken grad", grad, 0.0);

    dex.params_data()[0] = 0.3;
    const double got = dex.gradient(&grad);
    using stan::math::var;
    var theta = 0.3;
    Eigen::MatrixXd X(2, 1);
    X << 0.4, -0.7;
    Eigen::VectorXd beta(1);
    beta << 0.3;
    std::vector<int> z{1, 0};
    Eigen::Matrix<var, Eigen::Dynamic, 1> logits(3);
    logits << theta, 0.0, -theta;
    std::vector<int> cats{1, 3};
    var want =
        stan::math::beta_binomial_lpmf<false>(2, 5, exp(theta), 2.2) +
        stan::math::bernoulli_logit_glm_lpmf<false>(z, X, theta, beta) +
        stan::math::categorical_lpmf<false>(2, stan::math::softmax(logits)) +
        stan::math::categorical_logit_lpmf<false>(cats, logits) +
        stan::math::hypergeometric_lpmf<false>(2, 5, 4, 4) +
        stan::math::discrete_range_lpmf<false>(2, 1, 5);
    want.grad();
    // The kernels and this replay are separately compiled evaluations of the
    // same math; clang and gcc round their sums a ULP apart.
    expect_ulp("shared runtime density lp", got, want.val());
    expect_ulp("shared runtime density grad", grad, theta.adj(), 8);
    stan::math::recover_memory();

    // The integer arguments are known while the region is compiled, but its
    // support checks still belong to the selected runtime branch.
    DataMap invalid = DataMap::from_json(
        R"({"y": 5, "N": 5, "z": [1, 0], "c": 2, "cats": [1, 3], "X": [[0.4], [-0.7]]})");
    CompiledModel invalid_model = compile_model(
        slurp("tests/fixtures/density_runtime_shared.mir"), invalid);
    Executor invalid_executor(std::move(invalid_model.program));
    invalid_executor.params_data()[0] = -0.3;
    expect_eq("untaken all-integer validation",
              invalid_executor.gradient(&grad), 0.0);
    invalid_executor.params_data()[0] = 0.3;
    bool runtime_rejected = false;
    try {
      (void)invalid_executor.gradient(&grad);
    } catch (const std::domain_error& error) {
      runtime_rejected =
          std::string(error.what()).find("hypergeometric_lpmf") !=
          std::string::npos;
    }
    check(runtime_rejected, "taken all-integer validation executes");
  }

  // propto through a user-defined density. CmdStan compiles one as a
  // template on propto__ and hands the CALLER's value to the body, so a
  // body written with `_lupdf` normalizes when it was reached through
  // `_lpdf`. Reading the body's own flag made every user density
  // unnormalized: the gradient is unchanged, lp__ is wrong by the
  // constant, and so is any transformed parameter computed that way.
  //
  // Four terms, four rules, and the whole lp in closed form.
  {
    DataMap d;
    CompiledModel cm = compile_model(slurp("tests/fixtures/proptoudf.mir"), d);
    Executor ex(std::move(cm.program));
    const double mu = 0.375;
    ex.params_data()[0] = mu;
    std::vector<double> grad(1);
    const double lp = ex.gradient(grad.data());
    const double kLog2Pi = std::log(2.0 * std::acos(-1.0));
    const double want =
        // target += f_lpdf(mu | 1.0)   normalized
        (-0.5 * kLog2Pi - 0.5 * (mu - 1.0) * (mu - 1.0))
        // target += g_lpdf(mu | )      normalized through a second UDF
        + (-0.5 * kLog2Pi - 0.5 * (mu - 0.5) * (mu - 0.5))
        // target += f_lupdf(mu | 2.0)  unnormalized, as asked
        + (-0.5 * (mu - 2.0) * (mu - 2.0))
        // mu ~ f(3.0)                  unnormalized by definition
        + (-0.5 * (mu - 3.0) * (mu - 3.0));
    check(std::fabs(lp - want) < 1e-12, "user density propto: lp " +
                                            std::to_string(lp) + " want " +
                                            std::to_string(want));
    // The gradient is the same either way, which is why lp had to be the
    // test: d/dmu of the four quadratics.
    const double want_g = -(mu - 1.0) - (mu - 0.5) - (mu - 2.0) - (mu - 3.0);
    check(std::fabs(grad[0] - want_g) < 1e-12,
          "user density propto: gradient " + std::to_string(grad[0]));
  }

  // Densities the register machine did not used to speak, inside
  // parameter-dependent branches. The region has to compile to the
  // register machine or not at all, so a density missing from its
  // vocabulary was a compile error for a model the runtime otherwise
  // handles everywhere -- `student_t_lpdf` most sharply, because four
  // arguments did not fit an instruction with three operand fields.
  {
    DataMap d;
    d.set_real("y", 1.75);
    CompiledModel dm =
        compile_model(slurp("tests/fixtures/paramcond_density.mir"), d);
    Executor dex(std::move(dm.program));
    // Both arms, so every density is evaluated and differentiated.
    const double pts[2][2] = {{0.35, 0.6}, {-0.2, -0.45}};
    for (int c = 0; c < 2; ++c) {
      dex.params_data()[0] = pts[c][0];
      dex.params_data()[1] = pts[c][1];
      double grad[2] = {0, 0};
      const double lp = dex.gradient(grad);

      using stan::math::var;
      var u_nu = pts[c][0], u_mu = pts[c][1];
      var nu = stan::math::exp(u_nu), mu = u_mu;
      var acc = u_nu;  // lower=0 jacobian
      if (stan::math::value_of(mu) > 0) {
        acc += stan::math::chi_square_lpdf<false>(1.75, nu);
        acc += stan::math::student_t_lpdf<false>(1.75, nu, mu, 1.0);
      } else {
        acc += stan::math::gumbel_lpdf<false>(1.75, mu, 1.0);
        acc += stan::math::rayleigh_lpdf<false>(1.75, nu);
      }
      acc.grad();
      const std::string tag = "paramcond_density" + std::to_string(c);
      if (c == 0) {
        // chi_square_lpdf and student_t_lpdf inline into StanLIR here, and
        // their reverse passes round differently from Stan Math's stated
        // partials: for dnu, the true value (mpmath, 50 digits) is 0.05 ULP
        // from this one (0 ULP rounded) and 0.85 ULP from Stan Math's; for
        // dmu, it lies 0.49 ULP from Stan Math's and 0.51 ULP from this one.
        expect_true_lp(tag + " dnu", grad[0], 2.018276558253920221699071, 1);
        expect_true_lp(tag + " dmu", grad[1], 1.014721553116463612285078, 1);
      } else {
        expect_ulp(tag + " dnu", grad[0], u_nu.adj(), 4);
        expect_ulp(tag + " dmu", grad[1], u_mu.adj());
      }
      expect_ulp(tag + " lp", lp, acc.val());
      stan::math::recover_memory();
    }
  }

  // Truncation, against an independent var-path reference. CI has no
  // CmdStan, so harnesses/fn_sweep.py -- which checks all 72 distribution
  // functions bitwise -- cannot run there; this is what guards the
  // rewrite and the cdf kernels on every push.
  {
    DataMap d;
    d.set_real("y", 1.75);
    CompiledModel tm = compile_model(slurp("tests/fixtures/trunc.mir"), d);
    Executor tex(std::move(tm.program));
    const double pts[2][2] = {{0.6, -0.3}, {-0.25, 0.4}};
    for (int c = 0; c < 2; ++c) {
      tex.params_data()[0] = pts[c][0];
      tex.params_data()[1] = pts[c][1];
      double grad[2] = {0, 0};
      const double lp = tex.gradient(grad);

      using stan::math::var;
      var u_mu = pts[c][0], u_sig = pts[c][1];
      var mu = u_mu, sigma = stan::math::exp(u_sig);
      var acc = u_sig;  // lower=0 jacobian
      // The propto instantiation CmdStan would pick: y is data, the
      // parameters are var. Getting this wrong shows up as a constant.
      acc += stan::math::normal_lpdf<true>(1.75, mu, sigma);
      acc -= stan::math::log_diff_exp(stan::math::normal_lcdf(10.0, mu, sigma),
                                      stan::math::normal_lcdf(0.0, mu, sigma));
      acc += stan::math::normal_lcdf(1.5, mu, sigma);
      acc += stan::math::normal_lccdf(0.5, mu, sigma);
      acc += stan::math::gamma_lcdf(1.2, 2.0, sigma);
      acc.grad();

      // Gradients are checked to ULP tolerance against the var path; lp is
      // checked within 8 ULP because the truncation rewrite adds its terms in
      // a different order than this reference and CmdStan's lp_accum__.
      expect_ulp("trunc: dmu against the var path", grad[0], u_mu.adj());
      expect_ulp("trunc: dsig against the var path", grad[1], u_sig.adj(), 4);
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol, "trunc: lp matches the var path");
    }
  }

  // Parameter-dependent truncation must retain its real normalizer. These
  // CmdStan values/gradients are from the independent conformance oracle:
  // https://github.com/seantalts/stanli/actions/runs/36575332712
  // Includes support rejection.
  {
    auto tm = compile_model(slurp("tests/fixtures/trunc_param.mir"),
                            DataMap::from_json("{}"));
    Executor tex(std::move(tm.program));
    const double points[][2] = {{0.0, 0.0}, {0.25, -0.2}};
    const double expected[][3] = {
        {0.20016629432446262, 0.125, 0.4275050482817715},
        {0.1104812435987938, -0.2479561744103176, 0.41128010285505334}};
    for (int p = 0; p < 2; ++p) {
      std::copy_n(points[p], 2, tex.params_data());
      double grad[2];
      const double lp = tex.gradient(grad);
      expect_ulp("trunc_param lp", lp, expected[p][0], 10);
      expect_ulp("trunc_param dtheta", grad[0], expected[p][1], 10);
      expect_ulp("trunc_param dsigma", grad[1], expected[p][2], 10);
      expect_ulp("trunc_param forward", tex.forward(), expected[p][0], 10);
    }
    for (double theta : {-1.1, 2.1}) {
      tex.params_data()[0] = theta;
      tex.params_data()[1] = 0.0;
      check(tex.forward() == -std::numeric_limits<double>::infinity(),
            "trunc_param rejects outside its support");
    }
  }

  // Vectorized truncation. The fixture above truncates a scalar, which is
  // the shape that kept working while both vectorized forms failed to
  // compile at all: one needs the FnLength compiler-internal, the other a
  // decl stanc3 leaves unsized. Checked against CmdStan at 0 ULP on lp and
  // every gradient when this went in; the var path is what CI can run.
  {
    const std::vector<double> yv = {0.5, 1.75, 2.25};
    DataMap d;
    d.set_int("N", 3);
    d.set_real_array("y", yv);
    CompiledModel tm = compile_model(slurp("tests/fixtures/truncvec.mir"), d);
    Executor tex(std::move(tm.program));
    // Declaration order: mu, theta[3], sigma.
    const double pts[2][5] = {{0.6, -0.2, 0.35, 0.1, -0.3},
                              {-0.25, 0.4, -0.15, 0.5, 0.2}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 5; ++i) tex.params_data()[i] = pts[c][i];
      double grad[5] = {0, 0, 0, 0, 0};
      const double lp = tex.gradient(grad);

      using stan::math::var;
      var u_mu = pts[c][0], u_sig = pts[c][4];
      Eigen::Matrix<var, Eigen::Dynamic, 1> theta(3);
      for (int i = 0; i < 3; ++i) theta(i) = pts[c][1 + i];
      var mu = u_mu, sigma = stan::math::exp(u_sig);
      Eigen::VectorXd y = Eigen::Map<const Eigen::VectorXd>(yv.data(), 3);

      var acc = u_sig;  // lower=0 jacobian
      // Scalar location: one log_diff_exp scaled by the element count.
      acc += stan::math::normal_lpdf<true>(y, mu, sigma);
      acc -= 3.0 *
             stan::math::log_diff_exp(stan::math::normal_lcdf(10.0, mu, sigma),
                                      stan::math::normal_lcdf(0.0, mu, sigma));
      // Container location: one log_diff_exp per element, accumulated.
      acc += stan::math::normal_lpdf<true>(y, theta, 1.0);
      for (int i = 0; i < 3; ++i)
        acc -= stan::math::log_diff_exp(
            stan::math::normal_lcdf(10.0, theta(i), 1.0),
            stan::math::normal_lcdf(0.0, theta(i), 1.0));
      acc.grad();

      // On ARM64 without the JIT, AppleClang FMA contraction in the
      // interpreter shifts grad[0] at c=0 by 3 ULP (1.3e-15) relative to Stan
      // Math (3.448425825969935 vs 3.4484258259699363); against 80-digit mpmath
      // truth (3.4484262322865178), both carry Stan Math's -4.063e-7 A&S 7.1.26
      // approximation error.
      expect_ulp("truncvec: grad[0]", grad[0], u_mu.adj(), 3);
      expect_ulp("truncvec: grad[4]", grad[4], u_sig.adj(), 2);
      // Inlined stdlib normal_lcdf applies (seed * dncdf) / (sigma * sqrt(2))
      // rather than seed * (dncdf / (sigma * sqrt(2))); 1 ULP on
      // normal_lcdf(0, -0.2, 1) amplifies to 4 ULP after the 0.7 - 0.9294
      // cancellation in grad[1]. Against 80-digit mpmath truth
      // (-0.22941584808564290), Stanli (-0.22941670440979267, err
      // -8.5632414977e-7) is 4 ULP closer than Stan Math
      // (-0.22941670440979278, err -8.5632414988e-7).
      for (int i = 0; i < 3; ++i)
        expect_ulp("truncvec: grad[" + std::to_string(1 + i) + "]", grad[1 + i],
                   theta(i).adj(), i == 0 ? 4 : 2);
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol,
            "truncvec: lp matches the var path");
    }
  }

  // A truncated parameter vector with int bounds. The pinned stanc before
  // 4b8c5f4c0 typed the normalizer times the length as an int, and stanli
  // multiplied it as one.
  {
    CompiledModel tm =
        compile_model(slurp("tests/fixtures/trunc_param_vector.mir"),
                      DataMap::from_json("{}"));
    Executor tex(std::move(tm.program));
    const double u[] = {-0.04, -0.02, 0.0, 0.02, 0.04, -0.04};
    using stan::math::var;
    std::vector<var> x(u, u + 6);
    var acc = 0;
    Eigen::Matrix<var, Eigen::Dynamic, 1> z(2), w(2);
    z << stan::math::lub_constrain(x[0], 1, 5, acc),
        stan::math::lub_constrain(x[1], 1, 5, acc);
    w << stan::math::lb_constrain(x[3], 0, acc),
        stan::math::lb_constrain(x[4], 0, acc);
    const var mu = x[2], nu = x[5];
    acc += stan::math::normal_lpdf<true>(z, mu, 1) -
           2 * stan::math::log_diff_exp(stan::math::normal_lcdf(5, mu, 1),
                                        stan::math::normal_lcdf(1, mu, 1));
    acc += stan::math::normal_lpdf<true>(w, nu, 1) -
           2 * stan::math::normal_lccdf(0, nu, 1);
    acc.grad();
    std::copy_n(u, 6, tex.params_data());
    double grad[6] = {};
    expect_ulp("trunc_param_vector lp", tex.gradient(grad), acc.val(), 10);
    for (int i = 0; i < 6; ++i)
      expect_ulp("trunc_param_vector grad " + std::to_string(i), grad[i],
                 x[i].adj(), 10);
    stan::math::recover_memory();
  }

  // A scalar int outcome against vectorized real arguments. See
  // tests/fixtures/intbcast.stan: the outcome rides in idata, which had no
  // way to say "this was one int, not an array of one", so the kernel handed
  // stan-math a size-1 container and every such call threw a size-consistency
  // error against the longer real arguments. The reference here is the call
  // CmdStan would instantiate -- a bare int -- so it checks the broadcast
  // itself, not just that the throw stopped.
  {
    const int n = 3;
    DataMap d;
    d.set_int("n", n);
    CompiledModel bm = compile_model(slurp("tests/fixtures/intbcast.mir"), d);
    Executor bex(std::move(bm.program));
    // Declaration order: theta[2], lambda.
    const double pts[2][3] = {{0.3, -0.45, 0.7}, {-0.6, 0.15, -1.1}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 3; ++i) bex.params_data()[i] = pts[c][i];
      double grad[3] = {0, 0, 0};
      const double lp = bex.gradient(grad);

      using stan::math::var;
      Eigen::Matrix<var, Eigen::Dynamic, 1> th(2);
      th(0) = pts[c][0];
      th(1) = pts[c][1];
      var lam = pts[c][2];
      Eigen::Matrix<var, Eigen::Dynamic, 1> r = stan::math::exp(th);
      Eigen::VectorXd a(2), b(2), cut(3);
      a << 2.0, 3.0;
      b << 1.3, 1.4;
      cut << -1.0, 0.5, 2.0;
      var acc = stan::math::beta_neg_binomial_lpmf<false>(n, r, a, b);
      acc += stan::math::beta_neg_binomial_lcdf(n, r, a, b);
      acc += stan::math::poisson_log_lpmf<false>(n, th);
      // The cutpoints are one whole argument, not lanes: broadcasting the
      // outcome to their length would multiply this term by three.
      acc += stan::math::ordered_logistic_lpmf<false>(2, lam, cut);
      acc.grad();

      // Measured bitwise on arm64/clang at both points, which is what the
      // replication predicts: N copies of the outcome reduce in the same
      // order as one broadcast scalar. The few-ULP window is the headroom
      // the other var-path comparisons in this file carry, for a toolchain
      // that reassociates the shared subexpressions differently.
      const double tol = 8 * 2.220446049250313e-16;
      const double want[3] = {th(0).adj(), th(1).adj(), lam.adj()};
      bool gok = true;
      for (int i = 0; i < 3; ++i)
        gok = gok && std::abs(grad[i] - want[i]) <=
                         tol * std::max(1.0, std::abs(want[i]));
      check(gok, "intbcast: gradients match the scalar-outcome var path");
      check(
          std::abs(lp - acc.val()) <= tol * std::max(1.0, std::abs(acc.val())),
          "intbcast: lp matches the scalar-outcome var path");
    }
  }

  // The cumulative-distribution side of the discrete densities. See
  // tests/fixtures/dcdf.stan: the lpmfs had been listed for a long time
  // and their cdfs had not, so every one of these was an unsupported
  // function. neg_binomial_2_cdf is the one-integer-group shape the
  // generated int cdfs already had; binomial and beta_binomial carry two
  // groups (outcome and trials) and needed the [len, vals...] layout
  // their lpmfs use. The reference is the call CmdStan would instantiate,
  // so the scalar lines check the broadcast rather than just the absence
  // of a throw.
  {
    DataMap d;
    d.set_int("n", 3);
    d.set_int_array("ns", {1, 2, 3});
    d.set_int_array("N", {5, 7, 9});
    CompiledModel bm = compile_model(slurp("tests/fixtures/dcdf.mir"), d);
    Executor bex(std::move(bm.program));
    // Both points keep every parameter inside (0, 1), which is a
    // probability for binomial and a positive mean or shape for the other
    // two, so one unconstrained vector serves all three families.
    const double pts[2][3] = {{0.3, 0.45, 0.7}, {0.6, 0.15, 0.9}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 3; ++i) bex.params_data()[i] = pts[c][i];
      double grad[3] = {0, 0, 0};
      const double lp = bex.gradient(grad);

      using stan::math::var;
      Eigen::Matrix<var, Eigen::Dynamic, 1> th(3);
      for (int i = 0; i < 3; ++i) th(i) = pts[c][i];
      Eigen::Matrix<var, Eigen::Dynamic, 1> b = stan::math::exp(th);
      // The integer groups reach the kernels as Eigen vectors of int.
      // The real arguments all reach them as the recording scalar, data
      // or not: the cdfs are tier 0, so there is one all-active
      // instantiation rather than one per activity mask, and the
      // reference has to bind the same way to be the same computation.
      Eigen::VectorXi ns(3), NN(3);
      ns << 1, 2, 3;
      NN << 5, 7, 9;
      Eigen::Matrix<var, Eigen::Dynamic, 1> phi(3), bb(3);
      phi << 2.0, 3.0, 4.0;
      bb << 1.3, 1.4, 1.5;
      const int n = 3;
      var acc = stan::math::neg_binomial_2_cdf(ns, b, phi);
      acc += stan::math::binomial_lcdf(ns, NN, th);
      acc += stan::math::binomial_lccdf(n, 9, th);
      acc += stan::math::binomial_cdf(ns, NN, th);
      acc += stan::math::beta_binomial_lcdf(ns, NN, b, bb);
      acc += stan::math::beta_binomial_lccdf(n, 9, b, bb);
      acc += stan::math::beta_binomial_cdf(ns, NN, b, bb);
      acc.grad();

      // Direct double CDF kernels (dens::log_inc_beta_grad and Stan Math prim
      // values) can differ by a few ULP from Stan Math's var tape.
      for (int i = 0; i < 3; ++i)
        expect_ulp("dcdf g" + std::to_string(i), grad[i], th(i).adj(), 16);
      expect_ulp("dcdf lp", lp, acc.val(), 8);
    }
  }

  // The five distribution functions the recorder cannot evaluate at all.
  // See tests/fixtures/tcdf.stan: these go to the nested var tape in
  // matrix_tail_cdf.cpp, which is the tier ordered_probit and wiener already
  // use, so what this checks past the value is the plumbing -- argument
  // counts, the one integer group, and a length-1 slot entering stan-math
  // as a scalar rather than a one-element vector.
  {
    DataMap d;
    d.set_int("n", 3);
    d.set_int_array("ns", {1, 2, 3});
    CompiledModel tm = compile_model(slurp("tests/fixtures/tcdf.mir"), d);
    Executor tex(std::move(tm.program));
    // Declaration order: y1[3], k1[3], y2[3], k2[3], y3, k3, m4[3], p4[3],
    // m5, m6[3].
    const int kNP = 24;
    const double pts[2][kNP] = {
        {0.30, 0.45, 0.70,  -0.20, 0.15, 0.35, -0.40, 0.25,
         0.60, 0.10, -0.30, 0.50,  0.20, 0.55, -0.10, 0.40,
         0.05, 0.28, -0.12, 0.34,  0.18, 0.22, -0.18, 0.46},
        {-0.25, 0.60,  -0.15, 0.30, -0.45, 0.20, 0.35, -0.05,
         0.50,  -0.35, 0.15,  0.65, -0.20, 0.45, 0.25, -0.30,
         0.55,  -0.08, 0.42,  0.12, -0.22, 0.38, 0.08, -0.28}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < kNP; ++i) tex.params_data()[i] = pts[c][i];
      double grad[kNP] = {0};
      const double lp = tex.gradient(grad);

      using stan::math::var;
      using VecV = Eigen::Matrix<var, Eigen::Dynamic, 1>;
      std::vector<var> th((size_t)kNP);
      for (int i = 0; i < kNP; ++i) th[(size_t)i] = pts[c][i];
      const auto seg = [&](int at) {
        VecV v(3);
        for (int i = 0; i < 3; ++i) v(i) = th[(size_t)(at + i)];
        return v;
      };
      // The tail kernels bind every argument as var, data or not, so the
      // reference binds the literals as var too and this stays bitwise.
      VecV mu3(3);
      mu3 << 0.1, 0.2, 0.3;
      Eigen::VectorXi ns(3);
      ns << 1, 2, 3;
      Eigen::VectorXi n1(1);
      n1 << 3;
      var acc = stan::math::von_mises_cdf(seg(0), var(0.1),
                                          VecV(stan::math::exp(seg(3))));
      acc += stan::math::von_mises_lcdf(seg(6), mu3,
                                        VecV(stan::math::exp(seg(9))));
      acc += stan::math::von_mises_lccdf(th[12], var(0.1),
                                         stan::math::exp(th[13]));
      acc += stan::math::neg_binomial_2_lcdf(ns, VecV(stan::math::exp(seg(14))),
                                             VecV(stan::math::exp(seg(17))));
      acc += stan::math::neg_binomial_2_lccdf(n1, stan::math::exp(th[20]),
                                              var(2.0));
      // The scalar outcome replicated to the lane count, which is what the
      // lowering does before the kernel ever sees the integer group.
      Eigen::VectorXi n3(3);
      n3 << 3, 3, 3;
      acc += stan::math::neg_binomial_2_lccdf(
          n3, VecV(stan::math::exp(seg(21))), var(2.0));
      acc.grad();

      // von_mises (0..13) use single-pass forward-mode VmDual (within a few
      // dozen ULP of Stan Math's var tape, and closer to the exact Bessel
      // series derivative); neg_binomial_2_{lcdf,lccdf} (14..23) evaluate
      // gradients through dens::log_inc_beta_grad and scaled chain rule.
      // lp can differ by 1 ULP on Windows UCRT libm.
      for (int i = 0; i < 14; ++i)
        expect_ulp("tcdf g" + std::to_string(i), grad[i], th[(size_t)i].adj(),
                   64);
      for (int i = 14; i < kNP; ++i)
        expect_ulp("tcdf g" + std::to_string(i), grad[i], th[(size_t)i].adj(),
                   512);
      expect_ulp("tcdf lp", lp, acc.val(), 2);
    }
  }

  // Two-argument log_sum_exp / log_diff_exp on containers. See
  // tests/fixtures/lsepair.stan: Stan vectorizes both elementwise with
  // scalar broadcast, and the lowering used to emit them at width 1, so
  // every container form died at the assignment that consumed the result.
  {
    // mat is column-major: the JSON reader stores the first index fastest.
    const std::vector<double> matv = {0.5, 1.5, 1.25, 0.25, 2.0, 2.5};
    DataMap d;
    d.set_int_array("counts", {1, 2, 3});
    d.set_real_array("mat", matv, {2, 3});
    CompiledModel lm = compile_model(slurp("tests/fixtures/lsepair.mir"), d);
    // StanLIR computes both as elementwise Binary ops: count the ones whose
    // result is a container, which the width-1 lowering never produced.
    const auto container_binaries = [&](stanli::ir::BinaryOp op) {
      const stanli::ir::Module& m = *lm.program.program->module;
      int n = 0;
      for (const stanli::ir::Op& o : stanli::testutil::direct_ops(lm.program))
        n += o.kind == stanli::ir::OpKind::Binary && o.sub == (uint16_t)op &&
             o.n_out == 1 && m.type(m.out(o, 0)).rank > 0;
      return n;
    };
    check(container_binaries(stanli::ir::BinaryOp::LogSumExp) >= 3,
          "lsepair: two-argument log_sum_exp is elementwise on containers");
    check(container_binaries(stanli::ir::BinaryOp::LogDiffExp) >= 3,
          "lsepair: log_diff_exp is elementwise on containers");
    Executor lex(std::move(lm.program));
    // Declaration order: a[3], b.
    const double pts[2][4] = {{0.4, -0.7, 0.25, 0.6},
                              {-0.3, 0.9, -0.15, -0.45}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 4; ++i) lex.params_data()[i] = pts[c][i];
      double grad[4] = {0, 0, 0, 0};
      const double lp = lex.gradient(grad);

      using stan::math::log_diff_exp;
      using stan::math::log_sum_exp;
      using stan::math::var;
      std::vector<var> a = {pts[c][0], pts[c][1], pts[c][2]};
      var b = pts[c][3];
      std::vector<var> hi = {a[0] + 8, a[1] + 8, a[2] + 8};
      // Each `sum` is one reduction over its own result, so the reference
      // reassociates the same way the program does and can be held bitwise.
      var acc = 0;
      var s = 0;
      for (int i = 0; i < 3; ++i) s += log_diff_exp(hi[i], a[i]);
      acc += s;
      s = 0;
      for (int i = 0; i < 3; ++i) s += log_diff_exp(hi[i], b);
      acc += s;
      s = 0;
      for (int i = 0; i < 3; ++i) s += log_sum_exp(b, hi[i]);
      acc += s;
      s = 0;
      for (int i = 0; i < 3; ++i) s += log_sum_exp(var(i + 1), b);
      acc += s;
      s = 0;
      for (size_t i = 0; i < matv.size(); ++i)
        s += log_diff_exp(matv[i] + 8, b);
      acc += s;
      // `sum(na[1]) + sum(na[2])` is one target term, so the two element
      // sums join each other before they reach the accumulator.
      var n1 = 0, n2 = 0;
      for (int i = 0; i < 3; ++i) n1 += log_sum_exp(b, hi[i]);
      for (int i = 0; i < 3; ++i) n2 += log_sum_exp(b, a[i]);
      acc += n1 + n2;
      acc.grad();

      bool gok = true;
      for (int i = 0; i < 3; ++i) gok = gok && grad[i] == a[i].adj();
      check(gok, "lsepair: element gradients bitwise against the var path");
      // b is the broadcast operand of six of these ops. mixture.cpp sums
      // an op's N broadcast contributions into a local before touching the
      // adjoint, where the scalar var path folds them in one at a time, so
      // this one lands inside the project's 2 ULP budget rather than on it.
      expect_ulp("lsepair b grad", grad[3], b.adj());
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol,
            "lsepair: lp matches the var path");
    }
  }

  // The named spellings of the binary operators, plus squared_distance.
  // See tests/fixtures/opalias.stan: every call is made twice, once on
  // data in transformed data and once on parameters in the model block,
  // and the transformed-data results are summed into the target. That is
  // what makes this test cover both halves -- the lowering and the
  // MIR interpreter -- rather than only the one the log density walks.
  // Teaching a function to one of them and not the other is silent: a
  // vectorized log_sum_exp taught only to the lowering reported lp
  // 2.6252 where the answer was 2.9302, with no exception raised.
  {
    const std::vector<double> dvv = {0.4, -0.7};
    const std::vector<double> drvv = {0.25, 0.6};
    // Column-major: dm = [[1.5, 0.5], [-0.25, 2.0]].
    const std::vector<double> dmv = {1.5, -0.25, 0.5, 2.0};
    DataMap d;
    d.set_real_array("dv", dvv, {2});
    d.set_real_array("drv", drvv, {2});
    d.set_real_array("dm", dmv, {2, 2});
    CompiledModel lm = compile_model(slurp("tests/fixtures/opalias.mir"), d);
    Executor lex(std::move(lm.program));

    using stan::math::var;
    using MatV = Eigen::Matrix<var, Eigen::Dynamic, Eigen::Dynamic>;
    using VecV = Eigen::Matrix<var, Eigen::Dynamic, 1>;
    Eigen::VectorXd DV(2), DRVc(2);
    Eigen::RowVectorXd DRV(2);
    Eigen::MatrixXd DM(2, 2);
    DV << dvv[0], dvv[1];
    DRV << drvv[0], drvv[1];
    DRVc << drvv[0], drvv[1];
    DM << dmv[0], dmv[2], dmv[1], dmv[3];

    // Declaration order: p[2], q.
    const double pts[2][3] = {{0.4, -0.7, 0.6}, {-0.3, 0.9, -0.45}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 3; ++i) lex.params_data()[i] = pts[c][i];
      double grad[3] = {0, 0, 0};
      const double lp = lex.gradient(grad);

      using stan::math::add;
      using stan::math::divide;
      using stan::math::elt_divide;
      using stan::math::elt_multiply;
      using stan::math::multiply;
      using stan::math::squared_distance;
      using stan::math::subtract;
      using stan::math::sum;
      // stan-math's own answer for both halves. Transformed data is
      // doubles on either side, so it is the same call with the same
      // types the interpreter makes.
      double td = sum(add(DV, 0.5)) + sum(add(DV, DV)) +
                  sum(subtract(DV, 0.25)) + sum(subtract(0.75, DV)) +
                  sum(multiply(DM, DV)) + multiply(DRV, DV) +
                  sum(multiply(DV, DRV)) + sum(multiply(DM, DM)) +
                  sum(elt_multiply(DV, DV)) + sum(elt_multiply(2.0, DV)) +
                  sum(divide(DV, 2.0)) + sum(divide(1.5, DM)) +
                  sum(elt_divide(DV, DV)) + sum(elt_divide(1.0, DV)) +
                  squared_distance(DV, DRV) + squared_distance(dvv[0], dvv[1]);

      VecV P(2);
      P << pts[c][0], pts[c][1];
      var q = pts[c][2];
      var acc = td;
      acc += sum(add(P, q));
      acc += sum(add(P, DV));
      acc += sum(subtract(q, P));
      acc += sum(elt_multiply(P, P));
      acc += sum(elt_multiply(q, P));
      acc += sum(divide(P, q));
      acc += sum(elt_divide(q, P));
      acc += sum(divide(q, DM));
      acc += sum(multiply(DM, P));
      acc += multiply(P.transpose().eval(), P);
      acc += sum(MatV(multiply(P, P.transpose().eval())));
      acc += squared_distance(P, DRVc);
      acc += squared_distance(P, DV);
      acc += squared_distance(q, P(0));
      acc += add(P(0), q) - divide(P(1), q);
      acc.grad();

      const std::string tag = "opalias c" + std::to_string(c);
      expect_ulp(tag + " gp0", grad[0], P(0).adj());
      expect_ulp(tag + " gp1", grad[1], P(1).adj());
      expect_ulp(tag + " gq", grad[2], q.adj());
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol, tag + " lp");
    }
  }

  // Two-argument scalar math with an int argument. See
  // tests/fixtures/binint.stan. The int side has no derivative, so the
  // whole gradient belongs to the real side, and the interesting case is
  // the pairing: a matrix is column-major, an int array's trailing extents
  // are row-major, and stan-math pairs n[i][j] with m(i, j).
  {
    const int kk = 2;
    const std::vector<int> counts = {0, 1, 2};
    // {{0, 3}, {1, 2}}: distinct, so a swapped pairing is a factor of two.
    const int expo[2][2] = {{0, 3}, {1, 2}};
    const int expo3[2][2][2] = {{{0, 3}, {1, 2}}, {{2, 0}, {3, 1}}};
    // Through the JSON reader, because expo3 is rank three and the data
    // path is the only thing that stores an array of that rank. `nn` is
    // the same shape as `expo` below but read rather than built from a
    // literal: the interpreter reaches a data variable and a literal by
    // different paths, and only one of them is covered by `expo`.
    DataMap d = DataMap::from_json(R"({"k": )" + std::to_string(kk) + R"(,
            "counts": [0, 1, 2],
            "expo3": [[[0, 3], [1, 2]], [[2, 0], [3, 1]]],
            "nn": [[2, 0], [3, 1]]})");
    CompiledModel lm = compile_model(slurp("tests/fixtures/binint.mir"), d);
    Executor lex(std::move(lm.program));
    // Declaration order: a[3], b.
    const double pts[2][4] = {{0.4, -0.7, 0.25, 0.6},
                              {-0.3, 0.9, -0.15, -0.45}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 4; ++i) lex.params_data()[i] = pts[c][i];
      double grad[4] = {0, 0, 0, 0};
      const double lp = lex.gradient(grad);

      using stan::math::var;
      std::vector<var> a = {pts[c][0], pts[c][1], pts[c][2]};
      var b = pts[c][3];
      std::vector<var> p;
      for (int i = 0; i < 3; ++i) p.push_back(stan::math::exp(a[i]) + 1);
      // One reduction per target statement, in statement order, so the
      // reference reassociates the way the program does.
      var acc = 0, s = 0;
      for (int i = 0; i < 3; ++i) s += stan::math::bessel_first_kind(kk, a[i]);
      acc += s;
      s = 0;
      for (int i = 0; i < 3; ++i)
        s += stan::math::modified_bessel_first_kind(kk, a[i]);
      acc += s;
      s = 0;
      for (int i = 0; i < 3; ++i) s += stan::math::bessel_second_kind(kk, p[i]);
      acc += s;
      s = 0;
      for (int i = 0; i < 3; ++i)
        s += stan::math::modified_bessel_second_kind(kk, p[i]);
      acc += s;
      s = 0;
      for (int i = 0; i < 3; ++i) s += stan::math::lmgamma(kk, p[i]);
      acc += s;
      acc += stan::math::binary_log_loss(1, stan::math::inv_logit(b));
      s = 0;
      for (int i = 0; i < 3; ++i) s += stan::math::falling_factorial(p[i], kk);
      acc += s;
      s = 0;
      for (int i = 0; i < 3; ++i)
        s += stan::math::rising_factorial(p[i], counts[i]);
      acc += s;
      s = 0;
      for (int i = 0; i < 3; ++i) s += stan::math::ldexp(a[i], counts[i]);
      acc += s;
      // m = [[a1, a2], [a3, b]], summed column-major, each entry against
      // the int array entry at the SAME logical position.
      const std::vector<var> mcol = {a[0], a[2], a[1], b};
      const int ecol[4] = {expo[0][0], expo[1][0], expo[0][1], expo[1][1]};
      s = 0;
      for (int i = 0; i < 4; ++i) s += stan::math::ldexp(mcol[i], ecol[i]);
      acc += s;
      // An array of matrices against a deeper int array. The extents that
      // set the pairing are the leaf's, so each element repeats the case
      // above with its own slice of expo3; `sum(am[1]) + sum(am[2])` is one
      // target statement, so the two element sums join before the
      // accumulator sees them.
      var e1 = 0, e2 = 0;
      for (int i = 0; i < 4; ++i) {
        const int lo[4] = {expo3[0][0][0], expo3[0][1][0], expo3[0][0][1],
                           expo3[0][1][1]};
        const int hi[4] = {expo3[1][0][0], expo3[1][1][0], expo3[1][0][1],
                           expo3[1][1][1]};
        e1 += stan::math::ldexp(mcol[i], lo[i]);
        e2 += stan::math::ldexp(mcol[i] + 1, hi[i]);
      }
      acc += e1 + e2;
      s = 0;
      for (int i = 0; i < 3; ++i) s += stan::math::ldexp(b, counts[i]);
      acc += s;
      // Transformed data: the MIR interpreter's own copies of the same
      // shapes. 39 is [[1, 2], [3, 4]] against the literal {{0, 3}, {1, 2}}
      // and 38 the same matrix against the data array {{2, 0}, {3, 1}},
      // both paired n[i][j] with m(i, j). A flat pairing would answer 45
      // and 31.
      acc += stan::math::ldexp(1.5, 0) + stan::math::ldexp(2.5, 1) +
             stan::math::ldexp(3.5, 2) + stan::math::lmgamma(2, 1.75) + 39.0 +
             38.0;
      acc.grad();

      // Measured bitwise at both points: the program builds the same lanes
      // in the same order the reference tape does.
      bool gok = grad[3] == b.adj();
      for (int i = 0; i < 3; ++i) gok = gok && grad[i] == a[i].adj();
      check(gok, "binint: gradients bitwise against the var path");
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol, "binint: lp matches the var path");
      stan::math::recover_memory();
    }
  }

  // Regular scalar-function metadata is shared with the runtime-control
  // compiler. The branch forces ordinary unary/binary calls and all nine
  // int/real binary families through Program::CALL, including array results
  // and both int argument positions.
  {
    CompiledModel rm = compile_model(
        slurp("tests/fixtures/paramcond_regular_calls.mir"), DataMap());
    check(rm.n_unconstrained == 7, "regular-call parameter width");
    Executor rex(std::move(rm.program));

    const double xv[3] = {3.2, 3.6, 4.1};
    const double pv[3] = {0.2, 0.4, 0.7};
    rex.params_data()[0] = -0.5;
    for (int i = 0; i < 3; ++i) {
      rex.params_data()[1 + i] = xv[i];
      rex.params_data()[4 + i] = pv[i];
    }
    double gradient[7] = {};
    expect_eq("regular-call untaken lp", rex.gradient(gradient), 0.0);
    for (double g : gradient)
      expect_eq("regular-call untaken gradient", g, 0.0);

    rex.params_data()[0] = 0.5;
    const double lp = rex.gradient(gradient);
    using stan::math::var;
    std::vector<var> x = {xv[0], xv[1], xv[2]};
    std::vector<var> probability = {pv[0], pv[1], pv[2]};
    const int order[3] = {0, 1, 2};
    const int label[3] = {0, 1, 0};
    const int count[3] = {0, 1, 2};
    var acc = 0, term = 0;
    acc += stan::math::exp(x[0]) + stan::math::exp(x[1]);
    acc += stan::math::atan2(x[2], probability[2]) +
           stan::math::atan2(x[0], probability[0]);
#define REGULAR_TERM(expr)                  \
  term = 0;                                 \
  for (int i = 0; i < 3; ++i) term += expr; \
  acc += term;
    REGULAR_TERM(stan::math::atan2(x[i], probability[i]))
    REGULAR_TERM(stan::math::tgamma(x[i]))
    REGULAR_TERM(stan::math::bessel_first_kind(order[i], x[i]))
    REGULAR_TERM(stan::math::bessel_second_kind(order[i], x[i]))
    REGULAR_TERM(stan::math::binary_log_loss(label[i], probability[i]))
    REGULAR_TERM(stan::math::falling_factorial(x[i], count[i]))
    REGULAR_TERM(stan::math::ldexp(x[i], count[i]))
    REGULAR_TERM(stan::math::lmgamma(2, x[i]))
    REGULAR_TERM(stan::math::modified_bessel_first_kind(order[i], x[i]))
    REGULAR_TERM(stan::math::modified_bessel_second_kind(order[i], x[i]))
    REGULAR_TERM(stan::math::rising_factorial(x[i], count[i]))
#undef REGULAR_TERM
    acc += stan::math::choose(2, 0);
    acc.grad();

    check(std::abs(lp - acc.val()) <=
              16 * 2.220446049250313e-16 * std::abs(acc.val()),
          "regular-call lp matches stan-math");
    expect_eq("regular-call branch gradient", gradient[0], 0.0);
    for (int i = 0; i < 3; ++i) {
      expect_ulp("regular-call real gradient", gradient[1 + i], x[i].adj());
      expect_ulp("regular-call probability gradient", gradient[4 + i],
                 probability[i].adj());
    }
    stan::math::recover_memory();
  }

  // atan2 and hypot lower to their Binary ops, whose pullbacks are Stan
  // Math's var rules. Each parameter appears in one term, so its gradient
  // is the rule's value (a broadcast scalar sums it over the elements in
  // the order Stan Math's vectorized call does) and must match bitwise.
  {
    CompiledModel bm = compile_model(
        slurp("tests/fixtures/binary_atan2_hypot.mir"), DataMap());
    check(testutil::count_direct_sites(bm.program, OP_ATAN2) == 0 &&
              testutil::count_direct_sites(bm.program, OP_HYPOT) == 0,
          "atan2 and hypot call no kernel");
    const int n = 23;
    check(bm.n_unconstrained == n, "atan2/hypot parameter width");
    Executor bex(std::move(bm.program));
    std::vector<double> q(n);
    for (int i = 0; i < n; ++i) q[i] = (i % 2 ? -0.35 : 0.6) + 0.13 * i;
    for (int i = 0; i < n; ++i) bex.params_data()[i] = q[i];
    std::vector<double> gradient(n);
    const double lp = bex.gradient(gradient.data());
    using stan::math::var;
    std::vector<var> p(q.begin(), q.end());
    var acc = stan::math::atan2(p[0], p[1]);
    acc += stan::math::hypot(p[2], p[3]);
    Eigen::Matrix<var, -1, 1> u(3), w(3), x(3), z(3), h(3);
    for (int i = 0; i < 3; ++i) {
      u(i) = p[4 + i];
      w(i) = p[7 + i];
      x(i) = p[10 + i];
      z(i) = p[13 + i];
      h(i) = p[19 + i];
    }
    Eigen::VectorXd ks(3);
    ks << 1, 2, 3;
    acc += stan::math::sum(stan::math::atan2(u, w));
    acc += stan::math::sum(stan::math::hypot(x, z));
    acc += stan::math::atan2(p[16], 2.5);
    acc += stan::math::hypot(3.5, p[17]);
    acc += stan::math::sum(stan::math::atan2(p[18], h));
    acc += stan::math::sum(stan::math::hypot(p[22], ks));
    acc += stan::math::atan2(1.0, 2.0) + stan::math::hypot(2.0, 3.0);
    acc.grad();
    expect_ulp("atan2/hypot lp", lp, acc.val(), 4);
    for (int i = 0; i < n; ++i)
      expect_eq("atan2/hypot gradient " + std::to_string(i), gradient[i],
                p[i].adj());
    stan::math::recover_memory();
  }

  // The one-argument scalar math library over containers. See
  // tests/fixtures/unaryfns.stan: transformed data runs the MIR interpreter
  // on doubles and the model block runs the kernels, so a name wired
  // into one and not the other is caught here rather than as a wrong lp.
  {
    const std::vector<double> matv = {0.5, 1.5, 1.25, 0.25, 2.0, 2.5};
    DataMap d;
    d.set_real_array("mat", matv, {2, 3});
    CompiledModel um = compile_model(slurp("tests/fixtures/unaryfns.mir"), d);
    Executor uex(std::move(um.program));
    // Transformed data: evaluated once by the interpreter, on doubles. Its
    // reference is spelled the way the block is, left to right, each sum
    // ascending from zero, because that is the arithmetic the interpreter
    // performs.
    const double tdx[3] = {0.5, 1.5, 2.5};
    const double tdm[3] = {1.5, 2.5, 3.5};
    double s_gamma = 0, s_tri = 0, s_minus = 0, s_plus = 0;
    for (int i = 0; i < 3; ++i) {
      s_gamma += stan::math::tgamma(tdx[i]);
      s_tri += stan::math::trigamma(tdx[i]);
      s_minus += -tdm[i];
      s_plus += tdm[i];
    }
    const double td_sum =
        s_gamma + s_tri + stan::math::inv_Phi(0.6) +
        stan::math::std_normal_log_qf(-0.5) + stan::math::lambert_w0(0.5) +
        stan::math::lambert_wm1(-0.2) + stan::math::inv_erfc(0.75) +
        stan::math::Phi_approx(0.25) + s_minus + s_plus;

    const double pts[2][3] = {{0.4, -0.7, 0.25}, {-0.3, 0.9, -0.15}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 3; ++i) uex.params_data()[i] = pts[c][i];
      double grad[3] = {0, 0, 0};
      const double lp = uex.gradient(grad);

      using stan::math::var;
      std::vector<var> a = {pts[c][0], pts[c][1], pts[c][2]};
      std::vector<var> u, lu, wm, pos;
      // inv_logit's and Phi_approx's slopes are stanli's logistic_slope
      // (optable.hpp), not Stan Math's y * (1 - y); the reference spells
      // them the same way, and tests/test_stanlir_unary_ops.cpp holds both
      // to their true values.
      // inv_logit with logistic_slope's derivative.
      const auto inv_logit_slope = [](const var& x) {
        const double v = x.val();
        const double y = stan::math::inv_logit(v);
        return stan::math::make_callback_var(y, [x, v, y](auto& vi) mutable {
          x.adj() += vi.adj() * stanli::logistic_slope(v, y);
        });
      };
      const auto phi_approx = [](const var& x) {
        const double v = x.val();
        const double w = 0.07056 * v * (v * v) + 1.5976 * v;
        return stan::math::make_callback_var(
            stan::math::inv_logit(w), [x, v, w](auto& vi) mutable {
              x.adj() += vi.adj() * (stanli::logistic_slope(w, vi.val()) *
                                     (3.0 * 0.07056 * (v * v) + 1.5976));
            });
      };
      for (int i = 0; i < 3; ++i) {
        u.push_back(inv_logit_slope(a[i]));
        lu.push_back(stan::math::log(u[i]));
        wm.push_back(-0.2 * u[i]);
        pos.push_back(stan::math::exp(a[i]));
      }
      var acc = 0, s = 0;
#define TERM(expr)                         \
  s = 0;                                   \
  for (int i = 0; i < 3; ++i) s += (expr); \
  acc += s;
      TERM(stan::math::tgamma(pos[i]))
      TERM(stan::math::trigamma(pos[i]))
      TERM(stan::math::lambert_w0(pos[i]))
      TERM(stan::math::lambert_wm1(wm[i]))
      TERM(stan::math::inv_Phi(u[i]))
      TERM(stan::math::std_normal_log_qf(lu[i]))
      TERM(stan::math::inv_erfc(u[i]))
      TERM(phi_approx(a[i]))
      TERM(-a[i])
      TERM(a[i])
#undef TERM
      s = 0;
      for (double m : matv) s += phi_approx(m + a[0]);
      acc += s;
      // `sum(na[1]) + sum(na[2])` is one target term, so the two element
      // sums join each other before they reach the accumulator.
      var n1 = 0, n2 = 0;
      for (int i = 0; i < 3; ++i) n1 += stan::math::tgamma(pos[i]);
      for (int i = 0; i < 3; ++i) n2 += stan::math::tgamma(u[i]);
      acc += n1 + n2;
      acc += td_sum;
      acc.grad();

      // Each element of `a` feeds a dozen terms through `u`, `pos` and
      // `lu`, and the program folds a slot's contributions in op order where
      // the var chain folds them one vari at a time, so this lands inside
      // the project's 2 ULP budget rather than on it -- measured at 1 ULP
      // on one element of one point and 0 everywhere else. The per-function
      // pullbacks themselves are pinned bitwise in
      // tests/test_stanlir_unary_ops.cpp.
      for (int i = 0; i < 3; ++i)
        expect_ulp("unaryfns grad", grad[i], a[i].adj());
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol,
            "unaryfns: lp matches the var path");
    }
  }

  // Stan's bound transforms called as functions. See
  // tests/fixtures/bound_paths.stan: each callable bound transform on the
  // straight-line path and behind a branch on a parameter, with the
  // write_array compiled and interpreted. All must give the same bits.
  {
    const std::string mir = slurp("tests/fixtures/bound_paths.mir");
    const std::vector<double> v = {0.0,  1e-9, -1e-9, 0.1,  -0.35,  0.73,
                                   -2.5, 3.7,  -20.0, 40.0, -700.0, 700.0};
    for (double s : {1e-9, 0.1, 40.0, -745.0}) {
      std::vector<double> params = {1.0};
      params.insert(params.end(), v.begin(), v.end());
      params.push_back(s);
      const std::string at = " s=" + std::to_string(s);
      const std::vector<double> row = write_array_row(mir, DataMap(), params);
      // probe, v, s; then the program copies (5 vectors of 12, 2 scalars) and
      // the branch copies in the same order.
      constexpr size_t kFirst = 14, kCopy = 5 * 12 + 2;
      check(row.size() == kFirst + 2 * kCopy, "bound_paths row size" + at);
      for (size_t k = 0; k < kCopy && kFirst + kCopy + k < row.size(); ++k)
        expect_eq("bound_paths branch " + std::to_string(k) + at,
                  row[kFirst + kCopy + k], row[kFirst + k]);
    }
  }

  // tests/fixtures/boundfn.stan: all twelve names, over the container
  // shapes and both bound widths, inside the `_jacobian` user function the
  // conformance sweep generates. The lowering refused every one of them,
  // and the jacobian direction is the half that can be silently wrong --
  // it has to add the log absolute jacobian determinant in log_prob and
  // nothing at all in write_array.
  {
    // md in slot order (first index fastest), which is also what a 2x2
    // Eigen matrix stores.
    const std::vector<double> mdv = {0.5, 1.5, 1.25, 0.25};
    DataMap d;
    d.set_real_array("md", mdv, {2, 2});
    CompiledModel bm = compile_model(slurp("tests/fixtures/boundfn.mir"), d);
    Executor bex(std::move(bm.program));
    // Declaration order: a[2], s.
    const double pts[2][3] = {{0.4, -0.7, 1.25}, {-0.3, 0.9, -0.45}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 3; ++i) bex.params_data()[i] = pts[c][i];
      double grad[3] = {0, 0, 0};
      const double lp = bex.gradient(grad);

      using stan::math::var;
      using Vec = Eigen::Matrix<var, -1, 1>;
      Vec a(2);
      a << pts[c][0], pts[c][1];
      var s = pts[c][2];
      Vec lo(2), hi(2);
      for (int i = 0; i < 2; ++i) {
        lo(i) = a(i) - 4.0;
        hi(i) = stan::math::exp(a(i)) + 1.0;
      }
      Eigen::Matrix<var, -1, -1> m(2, 2);
      for (int i = 0; i < 4; ++i) m(i) = mdv[i];
      // Every `sum` in the fixture is one ascending reduction over its own
      // result, and OP_SUM_VEC accumulates the same way.
      const auto vsum = [](const auto& v) {
        var t = 0;
        for (int i = 0; i < v.size(); ++i) t += v(i);
        return t;
      };
      // The four jacobian increments land on lp__, which the model adds to
      // the returned contribution.
      var jac = 0;
      var cc = 0;
      cc += vsum(stan::math::lb_constrain(a, s));
      cc += vsum(stan::math::lb_constrain<true>(a, lo, jac));
      cc += vsum(stan::math::lb_free(stan::math::lb_constrain(a, s), s));
      cc += vsum(stan::math::ub_constrain(m, s));
      cc += vsum(stan::math::ub_constrain<true>(a, hi, jac));
      cc += vsum(stan::math::ub_free(stan::math::ub_constrain(a, s), s));
      cc += vsum(stan::math::lub_constrain(a, lo, hi));
      cc += vsum(stan::math::lub_constrain<true>(a, var(-3.0), var(3.0), jac));
      cc += vsum(
          stan::math::lub_free(stan::math::lub_constrain(a, lo, hi), lo, hi));
      cc += vsum(stan::math::offset_multiplier_constrain(a, s, var(2.5)));
      cc += vsum(stan::math::offset_multiplier_constrain(a, s, var(2.5)));
      cc += vsum(stan::math::offset_multiplier_constrain<true>(a, lo, hi, jac));
      cc += vsum(stan::math::offset_multiplier_free(a, lo, hi));
      var acc = cc + jac;
      acc.grad();

      for (int i = 0; i < 2; ++i)
        expect_ulp("boundfn a grad", grad[i], a(i).adj());
      expect_ulp("boundfn s grad", grad[2], s.adj());
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol,
            "boundfn: lp matches the var path");
      stan::math::recover_memory();
    }
    // write_array runs the same calls with `jacobian__ = false`, so the
    // `total` column is the returned contribution alone. log_prob adds the
    // four jacobian increments to it, and each of those is nonzero here.
    check(bm.write_array && !bm.write_array->truncated,
          "boundfn write_array compiled");
    if (bm.write_array && !bm.write_array->truncated) {
      Executor wex(std::move(bm.write_array->program));
      for (int i = 0; i < 3; ++i) wex.params_data()[i] = pts[0][i];
      wex.run_forward_only();
      for (int i = 0; i < 3; ++i) bex.params_data()[i] = pts[0][i];
      const double lp = bex.forward();
      bool found = false;
      for (const auto& col : bm.write_array->columns) {
        if (col.name != "total") continue;
        found = true;
        check(*wex.value_ptr(col.slot) != lp,
              "boundfn: write_array drops the jacobian increments");
      }
      check(found, "boundfn write_array has total");
    }
  }

  // Runtime-control Programs materialize matrix rows into contiguous
  // registers, but min/max must retain the source Matrix<var> scalar
  // traversal. Interior NaNs and signed-zero ties make that grouping
  // observable in both the value and the selected adjoint.
  {
    DataMap data;
    data.set_int("mode", 1);
    CompiledModel mm = compile_model(
        slurp("tests/fixtures/runtime_extrema_grouping.mir"), data);
    Executor mex(std::move(mm.program));
    const double q[] = {0.1, -4.0, -4.0,
                        std::numeric_limits<double>::quiet_NaN(), -4.0};
    for (int i = 0; i < 5; ++i) mex.params_data()[i] = q[i];
    double grad[5] = {0};
    expect_eq("runtime row min lp", mex.gradient(grad), -0.25);
    expect_eq("runtime row min selected grad", grad[1], -0.0625);
    expect_eq("runtime row min NaN grad", grad[3], 0.0);
  }
  {
    DataMap data;
    data.set_int("mode", 2);
    CompiledModel mm = compile_model(
        slurp("tests/fixtures/runtime_extrema_grouping.mir"), data);
    Executor mex(std::move(mm.program));
    const double q[] = {0.1, -0.0, -2.0, +0.0, -3.0};
    for (int i = 0; i < 5; ++i) mex.params_data()[i] = q[i];
    double grad[5] = {0};
    const double lp = mex.gradient(grad);
    check(std::isinf(lp) && std::signbit(lp),
          "runtime row max retains the first signed-zero tie");
    check(std::isinf(grad[1]) && std::signbit(grad[1]),
          "runtime row max routes the tied adjoint to the first coefficient");
    expect_eq("runtime row max second tie grad", grad[3], 0.0);
  }

  // Every callable Jacobian transform, including the two stochastic-matrix
  // families and representative array overloads. The unconditional call is
  // lowered directly; the parameter-dependent transformed-parameter branch
  // runs the same transforms behind a runtime condition.
  {
    CompiledModel jm = compile_model(
        slurp("tests/fixtures/callable_jacobians.mir"), DataMap());
    check(jm.n_unconstrained == 37, "callable jacobians parameter width");
    check(count_opcode(jm, OP_CONSTRAIN_STOCHASTIC_COLUMN) > 0,
          "callable stochastic-column kernel");
    check(count_opcode(jm, OP_CONSTRAIN_STOCHASTIC_ROW) > 0,
          "callable stochastic-row kernel");
    Executor jex(std::move(jm.program));
    std::vector<double> gradient((size_t)jm.n_unconstrained);
    double lp[2] = {0, 0};
    for (int side = 0; side < 2; ++side) {
      for (int64_t i = 0; i < jm.n_unconstrained; ++i)
        jex.params_data()[i] = 0.025 * (double)(i + 1);
      jex.params_data()[0] = side ? 0.5 : -0.5;
      lp[side] = jex.gradient(gradient.data());
      check(std::isfinite(lp[side]), "callable jacobians finite log density");
      check(std::all_of(gradient.begin(), gradient.end(),
                        [](double x) { return std::isfinite(x); }),
            "callable jacobians finite gradient");
    }
    check(lp[0] != lp[1], "callable jacobians runtime branch changes target");
  }

  // The preparation interpreter routes retained higher-order calls through
  // the same registered kernels as straight-line and branched code.
  // map_rect and reduce_sum remain shared structural interpreter operations.
  {
    CompiledModel hm = compile_model(
        slurp("tests/fixtures/higher_order_transformed_data.mir"), DataMap());
    check(hm.n_unconstrained == 1, "transformed-data HOF parameter width");
    Executor hex(std::move(hm.program));
    hex.params_data()[0] = 0.0;
    double gradient[1] = {};
    const double lp = hex.gradient(gradient);
    const double expected = 3.0 + 10.0 + 2.0 + 0.5 + 0.2 + 0.2 + 0.2;
    check(std::fabs(lp + 0.5 * expected * expected) < 1e-7,
          "transformed-data HOF lp");
    check(std::fabs(gradient[0] - expected) < 1e-7,
          "transformed-data HOF gradient");
    check(hm.write_array && !hm.write_array->truncated,
          "higher-order write_array compiled completely");
    if (hm.write_array && !hm.write_array->truncated) {
      Executor wex(std::move(hm.write_array->program));
      wex.params_data()[0] = 0.0;
      wex.run_forward_only();
      std::vector<double> row;
      for (const auto& column : hm.write_array->columns) {
        const double* values = wex.value_ptr(column.slot);
        for (int64_t i = 0; i < column.len; ++i)
          row.push_back(values[column.storage_index(i)]);
      }
      const std::vector<double> want{0.0, 10.0, 2.0, 0.5, 0.2, 0.2, 1e-10, 0.2};
      check(row.size() == want.size(), "higher-order write_array row width");
      if (row.size() == want.size())
        for (size_t i = 0; i < row.size(); ++i)
          check(std::fabs(row[i] - want[i]) < 1e-7,
                "higher-order write_array value " + std::to_string(i));
    }
  }

  // The complete stanc higher-order inventory, plus every compiler-special
  // solver variant, must cross all four runtime paths in one model.  Generic
  // integrate_ode is the deprecated RK45 spelling; keeping it in this census
  // prevents the flat --dump-stan-math-signatures inventory from drifting
  // away from the shared family classifier.  write_array deliberately uses
  // its interpreter when transformed parameters make data-level callback
  // arguments available only at draw time.
  {
    CompiledModel hm = compile_model(
        slurp("tests/fixtures/higher_order_all_contexts.mir"), DataMap());
    check(hm.n_unconstrained == 7, "all-context HOF parameter width");
    Executor hex(std::move(hm.program));
    double gradient[7] = {};
    const auto set_point = [&](double gate) {
      hex.params_data()[0] = gate;
      hex.params_data()[1] = 0.2;
      hex.params_data()[2] = 0.4;
      hex.params_data()[3] = 0.0;
      hex.params_data()[4] = std::log(0.1);
      hex.params_data()[5] = 0.4;
      hex.params_data()[6] = 0.4;
    };
    const double graph_total = 9.782;
    const double data_total = 9.882;
    const double prior = -0.5 * (1.0 + std::pow(std::log(0.1) + 2.0, 2)) -
                         3.5 * std::log(2.0 * std::acos(-1.0));

    set_point(-1.0);
    const double untaken = hex.gradient(gradient);
    check(std::fabs(untaken - (prior + data_total + graph_total)) < 1e-6,
          "all-context HOF untaken lp");
    for (double value : gradient)
      check(std::isfinite(value), "all-context HOF untaken gradient");

    set_point(1.0);
    const double taken = hex.gradient(gradient);
    check(std::fabs(taken - (untaken + graph_total)) < 1e-6,
          "all-context HOF taken lp");
    for (double value : gradient)
      check(std::isfinite(value), "all-context HOF taken gradient");

    check(hm.write_array && !hm.write_array->truncated,
          "all-context HOF write_array compiled completely");
    if (hm.write_array && !hm.write_array->truncated) {
      Executor wex(std::move(hm.write_array->program));
      for (int i = 0; i < 7; ++i) wex.params_data()[i] = hex.params_data()[i];
      wex.run_forward_only();
      std::vector<double> row;
      for (const auto& column : hm.write_array->columns) {
        const double* values = wex.value_ptr(column.slot);
        for (int64_t i = 0; i < column.len; ++i)
          row.push_back(values[column.storage_index(i)]);
      }
      check(row.size() == 10, "all-context HOF write_array row width");
      for (double value : row)
        check(std::isfinite(value), "all-context HOF write_array value");
      if (row.size() == 10) {
        check(std::fabs(row[7] - graph_total) < 1e-6,
              "all-context HOF transformed-parameter total");
        check(std::fabs(row[8] - graph_total) < 1e-6,
              "all-context HOF generated-quantity total");
        check(std::fabs(row[9] - data_total) < 1e-6,
              "all-context HOF transformed-data total");
      }
    }
  }

  // Every one-dimensional integration frontend shares one retained callback
  // ABI and one quadrature kernel. The legacy call is lowered on the
  // straight-line path; the four modern method/tolerance forms are lowered
  // inside runtime control. Bounds and packed callback reals remain
  // independently differentiable in both backends.
  {
    CompiledModel qm =
        compile_model(slurp("tests/fixtures/quadrature_region.mir"), DataMap());
    check(qm.n_unconstrained == 3, "quadrature region parameter width");
    check(count_opcode(qm, OP_QUADRATURE) > 0, "quadrature kernel");
    Executor qex(std::move(qm.program));
    double gradient[3] = {};

    qex.params_data()[0] = -1.0;
    qex.params_data()[1] = 2.0;
    qex.params_data()[2] = 3.0;
    double quadrature_lp = qex.gradient(gradient);
    check(std::fabs(quadrature_lp - 6.0) < 1e-10,
          "quadrature untaken lp " + std::to_string(quadrature_lp));
    check(std::fabs(gradient[0]) < 1e-12, "quadrature untaken gate gradient");
    check(std::fabs(gradient[1] - 6.0) < 1e-10,
          "quadrature untaken bound gradient");
    check(std::fabs(gradient[2] - 2.0) < 1e-10,
          "quadrature untaken callback gradient");

    qex.params_data()[0] = 1.0;
    qex.params_data()[1] = 2.0;
    qex.params_data()[2] = 3.0;
    quadrature_lp = qex.gradient(gradient);
    check(std::fabs(quadrature_lp - 30.0) < 1e-9,
          "quadrature taken lp " + std::to_string(quadrature_lp));
    check(std::fabs(gradient[0]) < 1e-12, "quadrature taken gate gradient");
    check(std::fabs(gradient[1] - 30.0) < 1e-8,
          "quadrature taken bound gradient");
    check(std::fabs(gradient[2] - 10.0) < 1e-8,
          "quadrature taken callback gradient");
  }

  // DAE and DAE_tol share the retained callback ABI and OP_DAE kernel. The
  // unconditional call enters through ordinary expression lowering; the
  // tolerance call is compiled inside a parameter-dependent Program region.
  {
    CompiledModel dm =
        compile_model(slurp("tests/fixtures/dae_region.mir"), DataMap());
    check(dm.n_unconstrained == 3, "DAE region parameter width");
    int dae_calls = 0;
    for (const ir::KernelSite* call : testutil::direct_sites(dm.program)) {
      if (call->opcode != OP_DAE) continue;
      ++dae_calls;
      const auto* spec = static_cast<const DaeSpec*>(call->udata.get());
      check(spec != nullptr && spec->prog != nullptr,
            "DAE retained callback StanLIR program");
    }
    check(dae_calls == 2, "DAE and DAE_tol use shared kernel calls");
    Executor dex(std::move(dm.program));
    double gradient[3] = {};

    dex.params_data()[0] = -1.0;
    dex.params_data()[1] = 2.0;
    dex.params_data()[2] = 3.0;
    const double dae_value_only = dex.forward_value_only();
    check(std::fabs(dae_value_only + 4.4) < 1e-8,
          "DAE value-only lp " + std::to_string(dae_value_only));
    double dae_lp = dex.gradient(gradient);
    check(std::fabs(dae_lp + 4.4) < 1e-8,
          "DAE untaken lp " + std::to_string(dae_lp));
    check(std::fabs(gradient[0] - 1.0) < 1e-8, "DAE untaken gate gradient");
    check(std::fabs(gradient[1] + 1.0) < 1e-7, "DAE untaken initial gradient");
    check(std::fabs(gradient[2] + 2.8) < 1e-7, "DAE untaken rate gradient");

    dex.params_data()[0] = 1.0;
    dae_lp = dex.gradient(gradient);
    check(std::fabs(dae_lp + 1.8) < 1e-8,
          "DAE taken lp " + std::to_string(dae_lp));
    check(std::fabs(gradient[0] + 1.0) < 1e-8, "DAE taken gate gradient");
    check(std::fabs(gradient[1]) < 1e-7, "DAE taken initial gradient");
    check(std::fabs(gradient[2] + 2.6) < 1e-7, "DAE taken rate gradient");
  }

  // Modern forward ODE times are AutoDiffable in Stan. Runtime-valued t0 and
  // ts therefore travel as kernel operands, sharing the same program
  // call in ordinary expressions and parameter-dependent control flow.
  {
    CompiledModel om =
        compile_model(slurp("tests/fixtures/ode_active_times.mir"), DataMap());
    check(om.n_unconstrained == 5, "active-time ODE parameter width");
    Executor oex(std::move(om.program));
    double gradient[5] = {};
    const double duration = std::log(0.3);

    oex.params_data()[0] = -1.0;
    oex.params_data()[1] = 2.0;
    oex.params_data()[2] = 0.1;
    oex.params_data()[3] = duration;
    oex.params_data()[4] = 3.0;
    double lp = oex.gradient(gradient);
    const double prior = -0.5 * (1.0 + 4.0 + 0.01 + duration * duration + 9.0);
    check(std::fabs(lp - (prior + 2.9)) < 1e-8, "active-time ODE untaken lp");
    check(std::fabs(gradient[0] - 1.0) < 1e-7,
          "active-time ODE untaken gate gradient");
    check(std::fabs(gradient[1] + 1.0) < 1e-7,
          "active-time ODE untaken initial gradient");
    check(std::fabs(gradient[2] + 0.1) < 1e-7,
          "active-time ODE untaken translated-time gradient");
    check(std::fabs(gradient[3] - (-duration + 0.9)) < 1e-6,
          "active-time ODE untaken duration gradient");
    check(std::fabs(gradient[4] + 2.7) < 1e-6,
          "active-time ODE untaken rate gradient");

    oex.params_data()[0] = 1.0;
    lp = oex.gradient(gradient);
    check(std::fabs(lp - (prior + 5.8)) < 1e-8, "active-time ODE taken lp");
    check(std::fabs(gradient[0] + 1.0) < 1e-7,
          "active-time ODE taken gate gradient");
    check(std::fabs(gradient[1]) < 1e-7,
          "active-time ODE taken initial gradient");
    check(std::fabs(gradient[2] + 0.1) < 1e-7,
          "active-time ODE taken translated-time gradient");
    check(std::fabs(gradient[3] - (-duration + 1.8)) < 1e-6,
          "active-time ODE taken duration gradient");
    check(std::fabs(gradient[4] + 2.4) < 1e-6,
          "active-time ODE taken rate gradient");
  }

  // Preserve Stan's mixed scalar instantiations too: making an inactive time
  // a var changes the coupled adaptive system, so t0-only and ts-only calls
  // have distinct activity bits rather than one combined "time" bit.
  {
    CompiledModel om =
        compile_model(slurp("tests/fixtures/ode_time_activity.mir"), DataMap());
    Executor oex(std::move(om.program));
    const double start_log = std::log(0.3);
    const double finish_log = std::log(0.4);
    oex.params_data()[0] = start_log;
    oex.params_data()[1] = finish_log;
    double gradient[2] = {};
    const double lp = oex.gradient(gradient);
    const double want_lp =
        -0.5 * (start_log * start_log + finish_log * finish_log) + 0.7;
    check(std::fabs(lp - want_lp) < 1e-8, "mixed-time ODE lp");
    check(std::fabs(gradient[0] - (-start_log + 0.3)) < 1e-6,
          "t0-only ODE gradient");
    check(std::fabs(gradient[1] - (-finish_log + 0.4)) < 1e-6,
          "ts-only ODE gradient");
  }

  // The CVODES adjoint frontend uses the same retained callback packing in an
  // ordinary expression and inside runtime control. Its reverse kernel runs
  // one weighted adjoint solve and propagates y0, t0, ts, and callback args.
  {
    CompiledModel am = compile_model(
        slurp("tests/fixtures/ode_adjoint_region.mir"), DataMap());
    check(am.n_unconstrained == 5, "adjoint ODE parameter width");
    int adjoint_calls = 0;
    for (const ir::KernelSite* call : testutil::direct_sites(am.program)) {
      if (call->opcode != OP_ODE_ADJOINT) continue;
      ++adjoint_calls;
      const auto* spec = static_cast<const OdeAdjointSpec*>(call->udata.get());
      check(spec != nullptr && spec->prog != nullptr,
            "adjoint ODE retained callback StanLIR program");
    }
    check(adjoint_calls == 2, "adjoint ODE shared kernel calls");
    Executor aex(std::move(am.program));
    double gradient[5] = {};
    aex.params_data()[0] = -1.0;
    aex.params_data()[1] = 2.0;
    aex.params_data()[2] = 0.1;
    aex.params_data()[3] = 0.4;
    aex.params_data()[4] = 3.0;

    const double value_only = aex.forward_value_only();
    check(std::fabs(value_only + 4.185) < 1e-8,
          "adjoint ODE value-only lp " + std::to_string(value_only));
    double lp = aex.gradient(gradient);
    check(std::fabs(lp + 4.185) < 1e-8,
          "adjoint ODE untaken lp " + std::to_string(lp));
    check(std::fabs(gradient[0] - 1.0) < 1e-7,
          "adjoint ODE untaken gate gradient");
    check(std::fabs(gradient[1] + 1.0) < 1e-7,
          "adjoint ODE untaken y0 gradient");
    check(std::fabs(gradient[2] + 3.1) < 1e-6,
          "adjoint ODE untaken t0 gradient");
    check(std::fabs(gradient[3] - 2.6) < 1e-6,
          "adjoint ODE untaken ts gradient");
    check(std::fabs(gradient[4] + 2.7) < 1e-6,
          "adjoint ODE untaken callback gradient");

    aex.params_data()[0] = 1.0;
    lp = aex.gradient(gradient);
    check(std::fabs(lp + 1.285) < 1e-8,
          "adjoint ODE taken lp " + std::to_string(lp));
    check(std::fabs(gradient[0] + 1.0) < 1e-7,
          "adjoint ODE taken gate gradient");
    check(std::fabs(gradient[1]) < 1e-7, "adjoint ODE taken y0 gradient");
    check(std::fabs(gradient[2] + 6.1) < 1e-6, "adjoint ODE taken t0 gradient");
    check(std::fabs(gradient[3] - 5.6) < 1e-6, "adjoint ODE taken ts gradient");
    check(std::fabs(gradient[4] + 2.4) < 1e-6,
          "adjoint ODE taken callback gradient");
  }

  // solve_*_tol controls reach Stan Math. One Powell evaluation cannot reach
  // the root of x^2 - 4 from x = 1, so max_num_steps = 1 raises the solver's
  // iteration-limit error in both the value and the gradient pass.
  {
    CompiledModel tm = compile_model(
        slurp("tests/fixtures/algebra_tol_controls.mir"), DataMap());
    Executor tex(std::move(tm.program));
    tex.params_data()[0] = 4.0;
    double gradient[1] = {};
    bool value_threw = false;
    try {
      (void)tex.forward_value_only();
    } catch (const std::domain_error&) {
      value_threw = true;
    }
    check(value_threw, "solve_powell_tol max_num_steps in the value pass");
    bool gradient_threw = false;
    try {
      (void)tex.gradient(gradient);
    } catch (const std::domain_error&) {
      gradient_threw = true;
    }
    check(gradient_threw,
          "solve_powell_tol max_num_steps in the gradient pass");
  }

  // A one-element vector produced by a kernel call inside runtime control
  // receives its adjoint the same way the program delivers every one-element
  // output.
  {
    CompiledModel vm = compile_model(
        slurp("tests/fixtures/region_vector1_binary.mir"), DataMap());
    Executor vex(std::move(vm.program));
    double gradient[1] = {};

    vex.params_data()[0] = -1.0;
    expect_eq("vector[1] region untaken lp", vex.gradient(gradient), -0.5);
    expect_eq("vector[1] region untaken gradient", gradient[0], 1.0);

    vex.params_data()[0] = 4.0;
    const double lp = vex.gradient(gradient);
    check(std::fabs(lp + 3.0) < 1e-12, "vector[1] region taken lp");
    check(std::fabs(gradient[0] + 3.2) < 1e-12,
          "vector[1] region taken gradient " + std::to_string(gradient[0]));
  }

  // tests/fixtures/infbounds.stan: infinite bounds on the declarations
  // themselves. An infinite bound is no bound -- the element is the
  // identity and adds no jacobian term -- and the kernels used to
  // exponentiate through it, so every one of these landed on inf and lp
  // came out -inf. The vector bounds mix infinite and finite entries, so
  // the elements that do transform are checked in the same pass.
  {
    CompiledModel im =
        compile_model(slurp("tests/fixtures/infbounds.mir"), DataMap());
    Executor iex(std::move(im.program));
    // Declaration order: a[4], b[4], c[4], d, e.
    check(iex.n_params() == 14, "infbounds unconstrained size is 14");
    const double pts[2][14] = {{0.4, -0.7, 1.25, -0.2, 0.9, -1.1, 0.35, 2.0,
                                -0.45, 0.6, 1.8, -1.6, 0.7, -0.9},
                               {-0.3, 0.9, -0.45, 1.4, 0.15, 0.5, -2.1, 0.8,
                                1.05, -0.75, 0.25, 1.9, -0.55, 0.3}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 14; ++i) iex.params_data()[i] = pts[c][i];
      double grad[14] = {0};
      const double lp = iex.gradient(grad);

      using stan::math::var;
      using Vec = Eigen::Matrix<var, -1, 1>;
      const double ninf = -std::numeric_limits<double>::infinity();
      const double pinf = std::numeric_limits<double>::infinity();
      Eigen::VectorXd lo(4), hi(4);
      lo << ninf, -0.5, ninf, 0.75;
      hi << 3.25, pinf, pinf, 4.5;
      Vec a(4), b(4), cc(4);
      for (int i = 0; i < 4; ++i) {
        a(i) = pts[c][i];
        b(i) = pts[c][4 + i];
        cc(i) = pts[c][8 + i];
      }
      var d = pts[c][12], e = pts[c][13];
      // Each `sum` is one ascending reduction over its own result, and
      // OP_SUM_VEC accumulates the same way.
      const auto vsum = [](const auto& v) {
        var t = 0;
        for (int i = 0; i < v.size(); ++i) t += v(i);
        return t;
      };
      var jac = 0;
      var acc = 0;
      acc += vsum(stan::math::lb_constrain<true>(a, lo, jac));
      acc += vsum(stan::math::ub_constrain<true>(b, hi, jac));
      acc += vsum(stan::math::lub_constrain<true>(cc, lo, hi, jac));
      acc += stan::math::lb_constrain<true>(d, ninf, jac);
      acc += stan::math::ub_constrain<true>(e, pinf, jac);
      acc += jac;
      acc.grad();

      check(std::isfinite(lp), "infbounds: lp is finite");
      for (int i = 0; i < 4; ++i)
        expect_ulp("infbounds a grad", grad[i], a(i).adj());
      for (int i = 0; i < 4; ++i)
        expect_ulp("infbounds b grad", grad[4 + i], b(i).adj());
      for (int i = 0; i < 4; ++i)
        expect_ulp("infbounds c grad", grad[8 + i], cc(i).adj());
      expect_ulp("infbounds d grad", grad[12], d.adj());
      expect_ulp("infbounds e grad", grad[13], e.adj());
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol,
            "infbounds: lp matches the var path");
      stan::math::recover_memory();
    }
    // The identity elements have to reach write_array untransformed too:
    // an unbounded declaration writes its unconstrained value straight out.
    check(im.write_array && !im.write_array->truncated,
          "infbounds write_array compiled");
    if (im.write_array && !im.write_array->truncated) {
      Executor wex(std::move(im.write_array->program));
      for (int i = 0; i < 14; ++i) wex.params_data()[i] = pts[0][i];
      wex.run_forward_only();
      int found = 0;
      for (const auto& col : im.write_array->columns) {
        // a[1] and a[3] carry the -inf lower bound, d the shared one.
        if (col.name == "a") {
          ++found;
          expect_ulp("infbounds wa a1", wex.value_ptr(col.slot)[0], pts[0][0]);
          expect_ulp("infbounds wa a3", wex.value_ptr(col.slot)[2], pts[0][2]);
        }
        if (col.name == "d") {
          ++found;
          expect_ulp("infbounds wa d", *wex.value_ptr(col.slot), pts[0][12]);
        }
      }
      check(found == 2, "infbounds write_array has a and d");
    }
  }

  // Every multivariate density with the (vector-or-array-of-vectors, ...,
  // square matrix) signature gets vectorized y/mu handling from one registry
  // policy. Exercise all five users through both lowering and the
  // runtime-control CALL bridge; the fixture contributes each term once in
  // each context.
  {
    DataMap d = DataMap::from_json(R"({
      "N": 2, "K": 2,
      "y": [[1.0, -0.5], [0.3, 1.2]],
      "Sigma": [[1.44, 0.24], [0.24, 0.68]],
      "precision": [[0.7378472222222222, -0.2604166666666667],
                    [-0.2604166666666667, 1.5625]],
      "L": [[1.2, 0.0], [0.2, 0.8]],
      "nu": 4.5
    })");
    CompiledModel model =
        compile_model(slurp("tests/fixtures/mvt_vectorized_inputs.mir"), d);
    Executor executor(std::move(model.program));
    const double point[4] = {0.2, -0.4, -0.1, 0.7};
    std::copy(point, point + 4, executor.params_data());
    double gradient[4] = {};
    const double got = executor.gradient(gradient);

    using stan::math::var;
    std::vector<Eigen::VectorXd> y(2, Eigen::VectorXd(2));
    y[0] << 1.0, -0.5;
    y[1] << 0.3, 1.2;
    std::vector<Eigen::Matrix<var, Eigen::Dynamic, 1>> mu(
        2, Eigen::Matrix<var, Eigen::Dynamic, 1>(2));
    for (int k = 0; k < 2; ++k)
      for (int i = 0; i < 2; ++i) mu[(size_t)k](i) = point[k * 2 + i];
    Eigen::MatrixXd L(2, 2);
    L << 1.2, 0.0, 0.2, 0.8;
    const Eigen::MatrixXd Sigma = L * L.transpose();
    const Eigen::MatrixXd precision = Sigma.inverse();
    var one = stan::math::multi_normal_lpdf<false>(y, mu, Sigma) +
              stan::math::multi_normal_prec_lpdf<false>(y, mu, precision) +
              stan::math::multi_normal_cholesky_lpdf<false>(y, mu, L) +
              stan::math::multi_student_t_lpdf<false>(y, 4.5, mu, Sigma) +
              stan::math::multi_student_t_cholesky_lpdf<false>(y, 4.5, mu, L);
    var want = 2.0 * one;
    want.grad();
    const auto near = [](double a, double b) {
      return std::abs(a - b) <= 64 * std::numeric_limits<double>::epsilon() *
                                    std::max(1.0, std::abs(b));
    };
    check(near(got, want.val()), "shared vectorized-density value");
    for (int k = 0; k < 2; ++k)
      for (int i = 0; i < 2; ++i)
        check(near(gradient[k * 2 + i], mu[(size_t)k](i).adj()),
              "shared vectorized-density gradient");
    stan::math::recover_memory();
  }

  // array[N] vector[K] data into a vectorized multivariate density. See
  // tests/fixtures/mnarr.stan: the data path stores this shape the way it
  // stores a matrix, and the kernel wants each element contiguous, so the
  // slot has to be repacked. Wrong is silent, and no corpus model has the
  // shape.
  {
    // Logical y = {{1,2},{3,4},{5,6}}, stored first index fastest, which
    // is what the JSON reader produces for [[1,2],[3,4],[5,6]].
    DataMap d;
    d.set_int("N", 3);
    d.set_int("K", 2);
    d.set_real_array("y", {1, 3, 5, 2, 4, 6}, {3, 2});
    d.set_real_array("Sigma", {2.0, 0.5, 0.5, 1.0}, {2, 2});
    CompiledModel am = compile_model(slurp("tests/fixtures/mnarr.mir"), d);
    Executor aex(std::move(am.program));
    const double pts[2][2] = {{0.4, -0.7}, {-0.3, 0.9}};
    // The gradient at each point to 60 digits (mpmath, from the closed
    // form Sigma^-1 r with r = sum_n (y_n - mu)), rounded to double. The
    // stdlib computes it with a Cholesky factor where Stan Math uses an
    // LDLT, so the two need not agree bit for bit; both are compared with
    // the truth. The first entry at the first point is 0.75 / 1.75, which
    // cancels terms near 4.5, so each entry is held to a few spacings of
    // its condition scale sum_j |Sigma^-1_ij| |r_j| rather than of itself.
    const double true_grad[2][2] = {{0.42857142857142855, 13.885714285714286},
                                    {3.0, 7.8}};
    Eigen::MatrixXd sigma_inv(2, 2);
    sigma_inv << 1.0, -0.5, -0.5, 2.0;
    sigma_inv /= 1.75;
    for (int c = 0; c < 2; ++c) {
      aex.params_data()[0] = pts[c][0];
      aex.params_data()[1] = pts[c][1];
      double grad[2] = {0, 0};
      const double lp = aex.gradient(grad);

      using stan::math::var;
      std::vector<Eigen::VectorXd> ys(3, Eigen::VectorXd(2));
      ys[0] << 1, 2;
      ys[1] << 3, 4;
      ys[2] << 5, 6;
      Eigen::MatrixXd Sd(2, 2);
      Sd << 2.0, 0.5, 0.5, 1.0;
      Eigen::Matrix<var, Eigen::Dynamic, 1> mu(2);
      mu(0) = pts[c][0];
      mu(1) = pts[c][1];
      var acc = stan::math::multi_normal_lpdf<true>(ys, mu, Sd);
      acc.grad();

      const Eigen::Vector2d r(9.0 - 3 * pts[c][0], 12.0 - 3 * pts[c][1]);
      const Eigen::Vector2d scale = sigma_inv.cwiseAbs() * r.cwiseAbs();
      for (int i = 0; i < 2; ++i) {
        const std::string at = std::to_string(c) + std::to_string(i);
        expect_ulp_of("mnarr g" + at, grad[i], true_grad[c][i], scale(i), 4);
        expect_ulp_of("mnarr stan_math_g" + at, mu(i).adj(), true_grad[c][i],
                      scale(i), 4);
      }
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol, "mnarr: lp matches the var path");
    }
    stan::math::recover_memory();
  }

  // An array-valued location, which set_rescor(TRUE) multivariate brms
  // models emit, and the same location broadcast against a single random
  // variable.
  {
    DataMap d;
    d.set_int("N", 3);
    d.set_int("K", 2);
    d.set_real_array("y", {1, 3, 5, 2, 4, 6}, {3, 2});
    d.set_real_array("y1", {0.5, -1.0}, {2});
    d.set_real_array("L", {1.2, 0.4, 0.0, 0.9}, {2, 2});
    CompiledModel am = compile_model(slurp("tests/fixtures/mnarrmu.mir"), d);
    check(am.n_unconstrained == 7, "mnarrmu 7 unconstrained");
    Executor aex(std::move(am.program));
    const double q[7] = {0.4, -0.7, -0.3, 0.9, 0.15, -0.55, 0.2};
    for (int k = 0; k < 7; ++k) aex.params_data()[k] = q[k];
    double grad[7];
    const double lp = aex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> qv(7);
    for (int k = 0; k < 7; ++k) qv(k) = q[k];
    var jac = 0.0;
    std::vector<Eigen::Matrix<var, -1, 1>> mus(3, Eigen::Matrix<var, -1, 1>(2));
    for (int n = 0; n < 3; ++n)
      for (int i = 0; i < 2; ++i) mus[(size_t)n](i) = qv(n * 2 + i);
    var s = stan::math::lb_constrain<true>(qv(6), 0.0, jac);
    Eigen::MatrixXd Ld(2, 2);
    Ld << 1.2, 0.0, 0.4, 0.9;
    Eigen::Matrix<var, -1, -1> Ls = s * Ld;
    std::vector<Eigen::VectorXd> ys(3, Eigen::VectorXd(2));
    ys[0] << 1, 2;
    ys[1] << 3, 4;
    ys[2] << 5, 6;
    Eigen::VectorXd y1(2);
    y1 << 0.5, -1.0;
    var acc = stan::math::multi_normal_cholesky_lpdf<false>(ys, mus, Ls) +
              stan::math::multi_normal_cholesky_lpdf<false>(y1, mus, Ls) + jac;
    acc.grad();
    expect_ulp("mnarrmu lp", lp, acc.val());
    // The gradient to 60 digits (mpmath, from the closed form), rounded to
    // double. The gradient of Mu[n] is Sigma^-1 (y[n] - Mu[n]) + Sigma^-1
    // (y1 - Mu[n]) with Sigma = Ls Ls'; each entry is held to a few spacings
    // of its condition scale, the same sum with every term's magnitude
    // (g3 cancels terms near 1 to -0.138). s's gradient does not cancel.
    const double true_grad[7] = {-0.27182903101410955, 1.7930371601776358,
                                 1.954525442873122,    -0.13792593539827983,
                                 1.2160469970948327,   3.6136595074349276,
                                 38.41211002928307};
    const Eigen::MatrixXd ls = std::exp(q[6]) * Ld;
    const Eigen::MatrixXd prec_abs = (ls * ls.transpose()).inverse().cwiseAbs();
    for (int k = 0; k < 7; ++k) {
      double scale = std::abs(true_grad[k]);
      if (k < 6) {
        const int n = k / 2;
        Eigen::Vector2d d;
        for (int i = 0; i < 2; ++i)
          d(i) = std::abs(ys[(size_t)n](i) - q[2 * n + i]) +
                 std::abs(y1(i) - q[2 * n + i]);
        scale = (prec_abs * d)(k % 2);
      }
      expect_ulp_of("mnarrmu g" + std::to_string(k), grad[k], true_grad[k],
                    scale, 4);
      expect_ulp_of("mnarrmu stan_math_g" + std::to_string(k), qv(k).adj(),
                    true_grad[k], scale, 4);
    }
    stan::math::recover_memory();
  }

  // multi_student_t shares the shape derivation and, through the encoded
  // per-argument layout, the array-location kernel path: stan-math's
  // vectorized overload takes the array of locations directly.
  {
    DataMap d;
    d.set_int("N", 3);
    d.set_int("K", 2);
    d.set_real_array("y", {1, 3, 5, 2, 4, 6}, {3, 2});
    d.set_real_array("S", {2.0, 0.5, 0.5, 1.0}, {2, 2});
    CompiledModel am = compile_model(slurp("tests/fixtures/mstarrmu.mir"), d);
    check(am.n_unconstrained == 6, "mstarrmu 6 unconstrained");
    Executor aex(std::move(am.program));
    const double q[6] = {0.4, -0.7, -0.3, 0.9, 0.15, -0.55};
    for (int k = 0; k < 6; ++k) aex.params_data()[k] = q[k];
    double grad[6];
    const double lp = aex.gradient(grad);

    using stan::math::var;
    std::vector<Eigen::Matrix<var, -1, 1>> mus(3, Eigen::Matrix<var, -1, 1>(2));
    for (int n = 0; n < 3; ++n)
      for (int i = 0; i < 2; ++i) mus[(size_t)n](i) = q[n * 2 + i];
    std::vector<Eigen::VectorXd> ys(3, Eigen::VectorXd(2));
    ys[0] << 1, 2;
    ys[1] << 3, 4;
    ys[2] << 5, 6;
    Eigen::MatrixXd Sd(2, 2);
    Sd << 2.0, 0.5, 0.5, 1.0;
    var acc = stan::math::multi_student_t_lpdf<false>(ys, 3.0, mus, Sd);
    acc.grad();
    expect_ulp("mstarrmu lp", lp, acc.val());
    for (int k = 0; k < 6; ++k)
      expect_ulp("mstarrmu g" + std::to_string(k), grad[k],
                 mus[(size_t)(k / 2)](k % 2).adj());
    stan::math::recover_memory();
  }

  // `p ~ dirichlet(a)` over an array of simplexes. See
  // tests/fixtures/dirvec.stan: the kernel read the whole slot as one
  // theta, so the vectorized form threw on a length mismatch and only the
  // explicit loop worked.
  {
    // Logical p = {{0.3,0.7},{0.4,0.6},{0.2,0.8}}, first index fastest.
    DataMap d;
    d.set_int("N", 3);
    d.set_int("K", 2);
    d.set_real_array("p", {0.3, 0.4, 0.2, 0.7, 0.6, 0.8}, {3, 2});
    CompiledModel dm = compile_model(slurp("tests/fixtures/dirvec.mir"), d);
    Executor dex(std::move(dm.program));
    const double pts[2][2] = {{0.3, -0.4}, {-0.6, 0.8}};
    for (int c = 0; c < 2; ++c) {
      dex.params_data()[0] = pts[c][0];
      dex.params_data()[1] = pts[c][1];
      double grad[2] = {0, 0};
      const double lp = dex.gradient(grad);

      using stan::math::var;
      var u0 = pts[c][0], u1 = pts[c][1];
      Eigen::Matrix<var, Eigen::Dynamic, 1> alpha(2);
      alpha(0) = stan::math::exp(u0);
      alpha(1) = stan::math::exp(u1);
      std::vector<Eigen::VectorXd> th(3, Eigen::VectorXd(2));
      th[0] << 0.3, 0.7;
      th[1] << 0.4, 0.6;
      th[2] << 0.2, 0.8;
      // lower=0 jacobian on both elements of a, then the vectorized lpdf.
      var acc = u0 + u1;
      acc += stan::math::dirichlet_lpdf<true>(th, alpha);
      acc.grad();

      // runtime/stdlib/matrix/dirichlet.stanfunctions adds the terms in
      // another order than Stan Math. Each gradient must be no farther than
      // Stan Math's from the 50-digit (mpmath) value, 1 + alpha_k (3
      // (digamma(sum(alpha)) - digamma(alpha_k)) + sum_t log(p[t, k])).
      // Both are 6.4 ULP from it in g0 at c = 0 and 9.5 ULP in g1 at c = 1,
      // where the 1 cancels most of the rest; the other two are within 1.
      const double truth[2][2] = {
          {-1.808125884091319161609205, 3.773634201102800227200962},
          {3.185194572997942127990145, 0.3799442769132138893547635}};
      for (int k = 0; k < 2; ++k) {
        const double want = k == 0 ? u0.adj() : u1.adj();
        expect_ulp("dirvec: g" + std::to_string(k), grad[k], truth[c][k], 10);
        check(std::abs(grad[k] - truth[c][k]) <= std::abs(want - truth[c][k]),
              "dirvec: g" + std::to_string(k) + " as close as Stan Math");
      }
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol, "dirvec: lp matches the var path");
    }
  }

  // Every shape 0.4.0 got wrong, in one model and one gradient. See
  // tests/fixtures/shapes.stan. The three fixtures above each pin one
  // construct and name the fix that broke; this one shares a program, a data
  // block and a parameter vector between them, so it is the check that one
  // construct does not disturb another. All nine gradients have to come out
  // for it to pass.
  {
    DataMap d;
    d.set_int("N", 3);
    d.set_int("K", 2);
    d.set_real_array("t", {0.5, 1.75, 2.25});
    // Both 2-D data blocks are stored first index fastest, which is what
    // the JSON reader produces: y = {{1,2},{3,4},{5,6}} and
    // p = {{0.3,0.7},{0.4,0.6},{0.2,0.8}}.
    d.set_real_array("y", {1, 3, 5, 2, 4, 6}, {3, 2});
    d.set_real_array("p", {0.3, 0.4, 0.2, 0.7, 0.6, 0.8}, {3, 2});
    d.set_real_array("Sigma", {2.0, 0.5, 0.5, 1.0}, {2, 2});
    CompiledModel sm = compile_model(slurp("tests/fixtures/shapes.mir"), d);
    Executor sex(std::move(sm.program));
    // Declaration order: mu, theta[3], sigma, m[2], a[2].
    const double pts[2][9] = {
        {0.35, -0.2, 0.4, 0.15, -0.3, 0.5, -0.45, 0.25, -0.1},
        {-0.4, 0.55, -0.15, 0.3, 0.2, -0.35, 0.6, -0.2, 0.45}};
    for (int c = 0; c < 2; ++c) {
      for (int i = 0; i < 9; ++i) sex.params_data()[i] = pts[c][i];
      double grad[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
      const double lp = sex.gradient(grad);

      using stan::math::var;
      var u_mu = pts[c][0], u_sig = pts[c][4];
      var au0 = pts[c][7], au1 = pts[c][8];
      Eigen::Matrix<var, Eigen::Dynamic, 1> theta(3), m(2), alpha(2);
      for (int i = 0; i < 3; ++i) theta(i) = pts[c][1 + i];
      m(0) = pts[c][5];
      m(1) = pts[c][6];
      var mu = u_mu, sigma = stan::math::exp(u_sig);
      alpha(0) = stan::math::exp(au0);
      alpha(1) = stan::math::exp(au1);

      Eigen::VectorXd t(3);
      t << 0.5, 1.75, 2.25;
      std::vector<Eigen::VectorXd> ys(3, Eigen::VectorXd(2));
      ys[0] << 1, 2;
      ys[1] << 3, 4;
      ys[2] << 5, 6;
      std::vector<Eigen::VectorXd> ps(3, Eigen::VectorXd(2));
      ps[0] << 0.3, 0.7;
      ps[1] << 0.4, 0.6;
      ps[2] << 0.2, 0.8;
      Eigen::MatrixXd Sd(2, 2);
      Sd << 2.0, 0.5, 0.5, 1.0;

      // Jacobians in declaration order, then the four statements in the
      // order the model writes them.
      var acc = u_sig + au0 + au1;
      acc += stan::math::normal_lpdf<true>(t, mu, sigma);
      acc -= 3.0 *
             stan::math::log_diff_exp(stan::math::normal_lcdf(10.0, mu, sigma),
                                      stan::math::normal_lcdf(0.0, mu, sigma));
      acc += stan::math::normal_lpdf<true>(t, theta, 1.0);
      for (int i = 0; i < 3; ++i)
        acc -= stan::math::log_diff_exp(
            stan::math::normal_lcdf(10.0, theta(i), 1.0),
            stan::math::normal_lcdf(0.0, theta(i), 1.0));
      acc += stan::math::multi_normal_lpdf<true>(ys, m, Sd);
      acc += stan::math::dirichlet_lpdf<true>(ps, alpha);
      acc.grad();

      const double want[9] = {u_mu.adj(),     theta(0).adj(), theta(1).adj(),
                              theta(2).adj(), u_sig.adj(),    m(0).adj(),
                              m(1).adj(),     au0.adj(),      au1.adj()};
      // Seven of the nine stay within the 2 ULP budget (d/d_mu carries the
      // truncation normalizer, which the program computes as one scaled
      // log_diff_exp where this reference and CmdStan both accumulate). g0
      // (c=1, mu=-0.4, sigma=exp(0.2): 80-digit mpmath truth
      // 1.3219087410259540; both Stanli and Stan Math carry Stan Math's
      // -2.378e-7 A&S 7.1.26 error and differ by 4 ULP on Windows x86_64
      // -ffp-contract=off in std_normal_lcdf_scaled_vjp) and g1 (theta[0] =
      // -0.2, same point as truncvec grad[1], 80-digit mpmath truth
      // -0.22941584808564290: Stanli err -8.5632414977e-7 vs Stan Math
      // -8.5632414988e-7) each land within 4 ULP of Stan Math.
      // The Dirichlet gradients g7 and g8 run the stdlib, which adds the
      // terms in another order than Stan Math. They are held to the
      // 50-digit (mpmath) value, the dirvec formula above: each must be no
      // farther from it than Stan Math's. Stanli is 3.9, 0.1, 0.2 and 0.5
      // ULP from it at (c, g) = (0, 7), (0, 8), (1, 7), (1, 8); Stan Math
      // is 5.9, 0.1, 4.2 and 2.5.
      const double dir_truth[2][2] = {
          {-0.9948998086436455712, 3.497374846041137407},
          {1.799905447113240475, 1.866507873037246307}};
      for (int i = 0; i < 7; ++i)
        expect_ulp("shapes g" + std::to_string(i), grad[i], want[i],
                   (i == 0 || i == 1) ? 4 : 2);
      for (int k = 0; k < 2; ++k) {
        const std::string g = "shapes g" + std::to_string(7 + k);
        const double t = dir_truth[c][k];
        expect_ulp(g, grad[7 + k], t, 6);
        check(std::abs(grad[7 + k] - t) <= std::abs(want[7 + k] - t),
              g + " as close as Stan Math");
      }
      const double tol = 8 * 2.220446049250313e-16 * std::abs(acc.val());
      check(std::abs(lp - acc.val()) <= tol, "shapes: lp matches the var path");
    }
  }

  // Ordinal regression, against an independent var-path reference. Same
  // reason as the truncation case: CI has no CmdStan, and this is the one
  // density whose cutpoint argument is a shared vector rather than a
  // per-lane value, so it is the only check that VecMask and the
  // vector-of-vectors partials edge stay wired.
  {
    DataMap d;
    d.set_int("N", 4);
    d.set_int("K", 4);
    d.set_int_array("y", {1, 3, 2, 4});
    CompiledModel om = compile_model(slurp("tests/fixtures/ordlog.mir"), d);
    Executor oex(std::move(om.program));
    // 4 lambdas + 3 unconstrained cutpoints.
    const double q[7] = {0.3, -0.2, 0.55, -0.4, -0.5, 0.2, 0.1};
    for (int i = 0; i < 7; ++i) oex.params_data()[i] = q[i];
    double grad[7] = {0, 0, 0, 0, 0, 0, 0};
    const double lp = oex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> lambda(4);
    for (int i = 0; i < 4; ++i) lambda(i) = q[i];
    // ordered[3] from the unconstrained triple, with its jacobian.
    Eigen::Matrix<var, -1, 1> c(3);
    var acc = 0;
    c(0) = q[4];
    for (int k = 1; k < 3; ++k) {
      c(k) = c(k - 1) + stan::math::exp(var(q[4 + k]));
      acc += q[4 + k];
    }
    const std::vector<int> y{1, 3, 2, 4};
    acc += stan::math::normal_lpdf<true>(lambda, 0, 2);
    acc += stan::math::ordered_logistic_lpmf<true>(y, lambda, c);
    acc.grad();

    // ordered_logistic_core computes d_loc = inv2 - inv1_pos directly rather
    // than through Stan Math's nested var tape (0-2 ULP vs Stan Math).
    for (int i = 0; i < 4; ++i)
      expect_ulp("ordered_logistic: lambda grad " + std::to_string(i), grad[i],
                 lambda(i).adj(), 4);
    check(std::abs(lp - acc.val()) <=
              8 * 2.220446049250313e-16 * std::abs(acc.val()),
          "ordered_logistic: lp matches the var path");
  }

  // The GLM fast paths. fn_sweep cannot reach these -- it generates
  // all-scalar models and a GLM needs a data matrix -- so this is the only
  // check that their propto bit and activity mask arrive.
  {
    // Through the JSON reader, so the data-matrix layout convention is
    // part of what this checks: x[i][j] is row i, column j, and the
    // reference below fills X the same way.
    DataMap d = DataMap::from_json(
        R"({"N": 4, "K": 2,
            "x": [[0.3, -0.2], [1.1, 0.4], [-0.5, 0.9], [0.2, 0.7]],
            "y": [2, 5, 1, 3]})");
    CompiledModel gm = compile_model(slurp("tests/fixtures/glmpois.mir"), d);
    Executor gex(std::move(gm.program));
    const double q[4] = {0.15, 0.3, -0.25, -0.4};  // alpha, beta[2], log phi
    for (int i = 0; i < 4; ++i) gex.params_data()[i] = q[i];
    double grad[4] = {0, 0, 0, 0};
    const double lp = gex.gradient(grad);

    using stan::math::var;
    var alpha = q[0];
    Eigen::Matrix<var, -1, 1> beta(2);
    beta(0) = q[1];
    beta(1) = q[2];
    var u_phi = q[3], phi = stan::math::exp(u_phi);
    Eigen::MatrixXd X(4, 2);
    X << 0.3, -0.2, 1.1, 0.4, -0.5, 0.9, 0.2, 0.7;
    const std::vector<int> y{2, 5, 1, 3};
    var acc = u_phi;  // lower=0 jacobian on phi
    acc += stan::math::normal_lpdf<true>(alpha, 0, 2);
    acc += stan::math::normal_lpdf<true>(beta, 0, 2);
    acc += stan::math::exponential_lpdf<true>(phi, 1);
    acc += stan::math::poisson_log_glm_lpmf<true>(y, X, alpha, beta);
    acc +=
        stan::math::neg_binomial_2_log_glm_lpmf<true>(y, X, alpha, beta, phi);
    acc.grad();

    // The fused neg_binomial_2_log_glm path evaluates exp(-|theta - log(phi)|),
    // tabulated log1p, and a digamma recurrence rather than Stan Math's nested
    // var tape (0-2 ULP vs Stan Math).
    expect_ulp("glm: alpha grad", grad[0], alpha.adj(), 4);
    expect_ulp("glm: beta[0] grad", grad[1], beta(0).adj(), 4);
    expect_ulp("glm: beta[1] grad", grad[2], beta(1).adj(), 4);
    expect_ulp("glm: u_phi grad", grad[3], u_phi.adj(), 4);
    check(std::abs(lp - acc.val()) <=
              8 * 2.220446049250313e-16 * std::abs(acc.val()),
          "glm: lp matches the var path (propto reached the kernel)");
  }

  // A GLM whose outcome is a language-level scalar rather than an array of
  // one value per row. Scalar-vs-array is retained in the shared GLM payload:
  // merely replicating the value changes poisson_log_glm's <false> constant.
  {
    DataMap d = DataMap::from_json(
        R"({"N": 4, "K": 2,
            "x": [[0.3, -0.2], [1.1, 0.4], [-0.5, 0.9], [0.2, 0.7]],
            "y": 3})");
    CompiledModel gm = compile_model(slurp("tests/fixtures/glmscalary.mir"), d);
    Executor gex(std::move(gm.program));
    const double q[3] = {0.15, 0.3, -0.25};
    std::copy(q, q + 3, gex.params_data());
    double grad[3] = {};
    const double lp = gex.gradient(grad);

    using stan::math::var;
    var alpha = q[0];
    Eigen::Matrix<var, -1, 1> beta(2);
    beta << q[1], q[2];
    Eigen::MatrixXd X(4, 2);
    X << 0.3, -0.2, 1.1, 0.4, -0.5, 0.9, 0.2, 0.7;
    var want = stan::math::poisson_log_glm_lpmf<false>(3, X, alpha, beta);
    want.grad();
    expect_ulp("glm scalar outcome value", lp, want.val(), 1);
    expect_ulp("glm scalar outcome grad[0]", grad[0], alpha.adj(), 1);
    expect_ulp("glm scalar outcome grad[1]", grad[1], beta(0).adj(), 1);
    expect_ulp("glm scalar outcome grad[2]", grad[2], beta(1).adj(), 1);
    stan::math::recover_memory();
  }

  // normal_id_glm with the OUTCOME as a parameter: y is the thing being
  // sampled, so its gradient must come back too, not only
  // alpha/beta/sigma's.
  {
    DataMap d = DataMap::from_json(
        R"({"N": 3, "K": 2,
            "x": [[1.0, 2.0], [0.5, -1.0], [2.0, 0.25]]})");
    CompiledModel gm = compile_model(slurp("tests/fixtures/glmy.mir"), d);
    Executor gex(std::move(gm.program));
    const double q[5] = {0.3, -0.2, 1.1, 0.7, -0.4};  // theta[3], b[2]
    for (int i = 0; i < 5; ++i) gex.params_data()[i] = q[i];
    double grad[5] = {0, 0, 0, 0, 0};
    const double lp = gex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> theta(3), b(2);
    for (int i = 0; i < 3; ++i) theta(i) = q[i];
    for (int i = 0; i < 2; ++i) b(i) = q[3 + i];
    Eigen::MatrixXd X(3, 2);
    X << 1.0, 2.0, 0.5, -1.0, 2.0, 0.25;
    var acc = stan::math::normal_id_glm_lpdf<true>(theta, X, 0, b, 1);
    acc.grad();

    bool g_ok = true;
    for (int i = 0; i < 3; ++i)
      if (grad[i] != theta(i).adj()) g_ok = false;
    for (int i = 0; i < 2; ++i)
      if (grad[3 + i] != b(i).adj()) g_ok = false;
    check(g_ok, "glm param y: gradients bitwise against the var path");
    check(lp == acc.val(), "glm param y: lp matches the var path");
  }

  // An inlined user function's return variable: --O1 declares it
  // zero-length (`vector[0] inline_..._return_sym__`) and sizes it by
  // assignment, so the lowering adopts the assigned shape instead of
  // rejecting the width mismatch.
  {
    DataMap d = DataMap::from_json(R"({"N": 4, "y": [1.0, 2.0, 4.0, -0.5]})");
    CompiledModel im = compile_model(slurp("tests/fixtures/inlret.mir"), d);
    Executor iex(std::move(im.program));
    iex.params_data()[0] = 0.4;  // mu
    double grad[1] = {0};
    const double lp = iex.gradient(grad);

    using stan::math::var;
    var mu = 0.4;
    Eigen::VectorXd y(4);
    y << 1.0, 2.0, 4.0, -0.5;
    Eigen::VectorXd c = y.array() - y.mean();
    var acc = stan::math::normal_lpdf<false>(c, mu, 1);
    acc.grad();
    const double tol = 64 * 2.220446049250313e-16;
    check(std::abs(lp - acc.val()) <= tol * std::abs(acc.val()),
          "inlined return: lp matches the var path");
    check(
        std::abs(grad[0] - mu.adj()) <= tol * std::max(1.0, std::abs(mu.adj())),
        "inlined return: gradient matches the var path");
  }

  // A declaration sized by a shape query on a COMPUTED value:
  // `vector[rows(segment(beta, 1, 2)) + 1]` after --O1 inlines a callee
  // and substitutes the call argument into its size expressions.
  {
    DataMap d = DataMap::from_json(R"({"N": 3})");
    CompiledModel sm = compile_model(slurp("tests/fixtures/inlseg.mir"), d);
    Executor sex(std::move(sm.program));
    const double q[3] = {0.6, -0.3, 0.2};
    for (int i = 0; i < 3; ++i) sex.params_data()[i] = q[i];
    double grad[3] = {0, 0, 0};
    const double lp = sex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> beta(3);
    for (int i = 0; i < 3; ++i) beta(i) = q[i];
    Eigen::Matrix<var, -1, 1> u(3);
    u << 0.0, beta(0), beta(1);
    var acc = stan::math::sum(stan::math::cumulative_sum(u));
    acc += stan::math::normal_lpdf<true>(beta, 0, 1);
    acc.grad();
    const double tol = 64 * 2.220446049250313e-16;
    check(std::abs(lp - acc.val()) <= tol * std::max(1.0, std::abs(acc.val())),
          "shape query on expression: lp matches the var path");
    bool g_ok = true;
    for (int i = 0; i < 3; ++i)
      if (std::abs(grad[i] - beta(i).adj()) >
          tol * std::max(1.0, std::abs(beta(i).adj())))
        g_ok = false;
    check(g_ok, "shape query on expression: gradients match the var path");
  }

  // A shape query on a scalar `int` input, alone on the right of a
  // real-valued assignment: `real p = size(n)`. eval_int answers rows/cols/
  // size from the program's slot metadata or from the declaration table, and
  // bind_data fills both from a declared shape, which a scalar int does not
  // have -- so this is the one name that falls past both. tests/fixtures/
  // intsize.stan says what else has to line up to reach it. The lowering
  // used to refuse the whole model here, which is stanc3's
  // function-signatures/math/matrix/size.stan and nothing smaller.
  {
    DataMap d = DataMap::from_json(R"({"n": 7})");
    CompiledModel im = compile_model(slurp("tests/fixtures/intsize.mir"), d);
    Executor iex(std::move(im.program));
    iex.params_data()[0] = 0.4;
    double grad[1] = {0};
    const double lp = iex.gradient(grad);
    // size(n) is 1 for any scalar, and td_n is the interpreter's copy of
    // the same 1, so the mean is 2 -- not 7, and not 8.
    using stan::math::var;
    var y = 0.4;
    var acc = stan::math::normal_lpdf<true>(y, 2.0, 1);
    acc.grad();
    expect_eq("int size: lp", lp, acc.val());
    expect_eq("int size: gradient", grad[0], y.adj());
  }

  // choose() sizing a parameter through a transformed data int, and sizing a
  // generated quantities declaration directly. brms writes both for the
  // correlation columns of a correlated group-level effect.
  {
    DataMap d = DataMap::from_json(R"({"M": 4})");
    CompiledModel cm = compile_model(slurp("tests/fixtures/choosesize.mir"), d);
    check(cm.n_unconstrained == 22,
          "choose size: choose(4, 2) sizes the parameter vector");
    check(cm.write_array && !cm.write_array->columns.empty() &&
              !cm.write_array->truncated,
          "choose size: the write_array program carries the whole section");
  }

  // Declaration extents may use data-only conditional expressions.  The
  // condition and only its selected arm are compile-time integer expressions;
  // compound conditions retain Stan's short-circuit semantics.
  {
    const std::string mir = slurp("tests/fixtures/conditional_size.mir");

    DataMap on =
        DataMap::from_json(R"({"enabled": 1, "n": 2, "x": [[1, 2], [3, 4]]})");
    CompiledModel on_model = compile_model(mir, on);
    check(on_model.n_unconstrained == 4,
          "conditional size: true arms size parameters");

    DataMap off;
    off.set_int("enabled", 0);
    off.set_int("n", 2);
    off.set_real_array("x", {}, {0, 0});
    CompiledModel off_model = compile_model(mir, off);
    check(off_model.n_unconstrained == 1,
          "conditional size: false arms allow zero extents");
  }

  // Matrix functions used in transformed data lower through StanLIR.
  // diag_matrix must preserve column-major layout and zero every off-diagonal
  // entry; diagonal must extract a rectangular matrix with the rows+1
  // column-major stride.
  {
    DataMap d;
    d.set_real_array("diagonal", {1.0, 2.0, 3.0}, {3});
    d.set_real_array("rectangular", {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, {3, 2});
    CompiledModel dm = compile_model(slurp("tests/fixtures/diagtd.mir"), d);
    Executor dex(std::move(dm.program));
    dex.params_data()[0] = 0.4;
    double gradient[1] = {0.0};
    const double lp = dex.gradient(gradient);

    using stan::math::var;
    var theta = 0.4;
    var reference_lp = stan::math::normal_lpdf<true>(theta, 7.0, 1.0);
    reference_lp.grad();
    expect_eq("transformed-data diagonal: lp", lp, reference_lp.val());
    expect_eq("transformed-data diagonal: gradient", gradient[0], theta.adj());
  }

  // tcrossprod(A) is A * A'. It reuses the transpose and GEMM ops, so
  // this pins both the shared input's accumulated adjoint and matrix layout.
  {
    DataMap d;
    CompiledModel tm = compile_model(slurp("tests/fixtures/tcross.mir"), d);
    Executor tex(std::move(tm.program));
    const double q[6] = {0.2, -0.4, 0.7, 0.1, -0.3, 0.8};
    for (int i = 0; i < 6; ++i) tex.params_data()[i] = q[i];
    double gradient[6] = {0, 0, 0, 0, 0, 0};
    const double lp = tex.gradient(gradient);

    using stan::math::var;
    Eigen::Matrix<var, -1, -1> a(2, 3);
    for (int i = 0; i < 6; ++i) a(i) = q[i];
    Eigen::Matrix<var, -1, -1> gram = stan::math::tcrossprod(a);
    var reference_lp =
        stan::math::normal_lpdf<true>(stan::math::to_vector(a), 0, 1) +
        stan::math::normal_lpdf<true>(stan::math::to_vector(gram), 0, 1);
    reference_lp.grad();
    expect_eq("tcrossprod: lp", lp, reference_lp.val());
    for (int i = 0; i < 6; ++i)
      expect_ulp("tcrossprod: g" + std::to_string(i), gradient[i], a(i).adj());
  }

  // crossprod(A) is A' * A. As with tcrossprod, the shared matrix reaches
  // both the original density and the Gram matrix, which pins accumulated
  // gradients as well as the 3 x 3 column-major result layout.
  {
    DataMap d;
    const double observed[6] = {0.6, -0.2, 0.4, 0.9, -0.5, 0.3};
    d.set_real_array("d", std::vector<double>(observed, observed + 6), {2, 3});
    CompiledModel cm = compile_model(slurp("tests/fixtures/crossprod.mir"), d);
    Executor ex(std::move(cm.program));
    const double q[6] = {0.2, -0.4, 0.7, 0.1, -0.3, 0.8};
    for (int i = 0; i < 6; ++i) ex.params_data()[i] = q[i];
    double gradient[6] = {};
    const double lp = ex.gradient(gradient);
    double repeated_gradient[6] = {};
    const double repeated_lp = ex.gradient(repeated_gradient);
    expect_eq("crossprod: repeated lp", repeated_lp, lp);
    for (int i = 0; i < 6; ++i)
      expect_eq("crossprod: repeated g" + std::to_string(i),
                repeated_gradient[i], gradient[i]);

    using stan::math::var;
    Eigen::Matrix<var, -1, -1> a(2, 3);
    for (int i = 0; i < 6; ++i) a(i) = q[i];
    Eigen::Matrix<var, -1, -1> gram = stan::math::crossprod(a);
    Eigen::Matrix<double, -1, -1> data_matrix(2, 3);
    for (int i = 0; i < 6; ++i) data_matrix(i) = observed[i];
    Eigen::Matrix<double, -1, -1> data_gram =
        stan::math::crossprod(data_matrix);
    var reference_lp =
        stan::math::normal_lpdf<true>(stan::math::to_vector(a), 0, 1) +
        stan::math::normal_lpdf<true>(stan::math::to_vector(gram),
                                      stan::math::to_vector(data_gram), 1);
    reference_lp.grad();
    expect_ulp("crossprod: lp", lp, reference_lp.val());
    for (int i = 0; i < 6; ++i)
      expect_ulp("crossprod: g" + std::to_string(i), gradient[i], a(i).adj());

    check(cm.write_array && !cm.write_array->truncated,
          "crossprod: write_array compiled");
    if (cm.write_array && !cm.write_array->truncated) {
      Executor wex(std::move(cm.write_array->program));
      for (int i = 0; i < 6; ++i) wex.params_data()[i] = q[i];
      wex.run_forward_only();
      bool found = false;
      for (const auto& column : cm.write_array->columns) {
        if (column.name != "gq_gram") continue;
        found = true;
        const double* value = wex.value_ptr(column.slot);
        for (int i = 0; i < 9; ++i)
          expect_ulp("crossprod: write_array " + std::to_string(i), value[i],
                     gram(i).val());
      }
      check(found, "crossprod: write_array has gq_gram");
    }
    stan::math::recover_memory();
  }

  // A scalar replicated as a row vector uses the vector replication opcode,
  // but must retain its row-vector type for downstream expression lowering.
  {
    DataMap d;
    CompiledModel tm =
        compile_model(slurp("tests/fixtures/rep_row_vector.mir"), d);
    Executor tex(std::move(tm.program));
    const double q = 0.3;
    tex.params_data()[0] = q;
    double gradient = 0;
    const double lp = tex.gradient(&gradient);

    using stan::math::var;
    var theta = q;
    Eigen::Matrix<var, 1, -1> x = stan::math::rep_row_vector(theta, 4);
    var reference_lp = stan::math::normal_lpdf<true>(x, 0, 1);
    reference_lp.grad();
    expect_eq("rep_row_vector: lp", lp, reference_lp.val());
    expect_ulp("rep_row_vector: gradient", gradient, theta.adj());
  }

  // Vector fma from --O1 partial evaluation (`k .* t + c` becomes
  // fma(k, t, c)): TernaryOp::Fma is FUSED, so the reference is
  // stan::math::fma, and the data avoids powers of two -- with t = 2.0/-1.0/0.5
  // the products are exact and fused equals unfused bitwise, which once let
  // both implementations pass this test.
  {
    DataMap d = DataMap::from_json(R"({"N": 3, "t": [1.7, -0.3, 0.9]})");
    CompiledModel fm = compile_model(slurp("tests/fixtures/vecfma.mir"), d);
    Executor fex(std::move(fm.program));
    const double q[6] = {0.3, -0.2, 1.1, 0.7, -0.4, 0.9};  // k[3], c[3]
    for (int i = 0; i < 6; ++i) fex.params_data()[i] = q[i];
    double grad[6] = {0, 0, 0, 0, 0, 0};
    const double lp = fex.gradient(grad);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> k(3), c(3);
    for (int i = 0; i < 3; ++i) k(i) = q[i];
    for (int i = 0; i < 3; ++i) c(i) = q[3 + i];
    Eigen::VectorXd t(3);
    t << 1.7, -0.3, 0.9;
    Eigen::Matrix<var, -1, 1> mu(3);
    for (int i = 0; i < 3; ++i) mu(i) = stan::math::fma(k(i), t(i), c(i));
    var acc = stan::math::normal_lpdf<false>(mu, 0, 1);
    acc.grad();
    expect_true_lp("vector fma: lp", lp, -5.332715599614018379029163, 1);
    bool g_ok = true;
    for (int i = 0; i < 3; ++i)
      if (grad[i] != k(i).adj() || grad[3 + i] != c(i).adj()) g_ok = false;
    check(g_ok, "vector fma: gradients bitwise against the var path");
  }

  // Where the CSV's three sections meet. stanc marks the boundaries with
  // early-return guards on emit_transformed_parameters__ /
  // emit_generated_quantities__; lowering pins both flags on, so the
  // recorded indices are the only thing left that says which column is a
  // constrained parameter and which a generated quantity.
  {
    // conj's header, verified against CmdStan in tests/test_sampling.cpp,
    // is mu_c,sigma,prec,mu,sd_from_prec,resid.<i>: two constrained
    // parameters, one transformed parameter, three generated quantities.
    DataMap d = DataMap::from_json_file("tests/fixtures/conj.json");
    CompiledModel wm = compile_model(slurp("tests/fixtures/conj.mir"), d);
    check(wm.write_array.has_value(), "conj: write_array compiled");
    if (wm.write_array) {
      expect_eq("conj columns", (double)wm.write_array->columns.size(), 6);
      expect_eq("conj n_tp_start", (double)wm.write_array->n_tp_start, 2);
      expect_eq("conj n_gq_start", (double)wm.write_array->n_gq_start, 3);
    }
  }
  {
    // Parameters only: every column is a constrained parameter, so both
    // boundaries sit at the end.
    DataMap d;
    d.set_int("K", 3);
    CompiledModel wm = compile_model(slurp("tests/fixtures/simp.mir"), d);
    check(wm.write_array.has_value(), "simp: write_array compiled");
    if (wm.write_array) {
      expect_eq("simp columns", (double)wm.write_array->columns.size(), 1);
      expect_eq("simp n_tp_start", (double)wm.write_array->n_tp_start, 1);
      expect_eq("simp n_gq_start", (double)wm.write_array->n_gq_start, 1);
    }

    // The unconstrained layout: simplex[3] is two free values behind three
    // constrained ones, and its metadata carries that exact naming shape.
    check(wm.unc_params.size() == 1, "simp: one unconstrained parameter");
    if (wm.unc_params.size() == 1) {
      const auto& u = wm.unc_params[0];
      check(u.name == "theta", "simp unc name");
      expect_eq("simp unc len", (double)u.len, 2);
      check(u.dims == std::vector<int64_t>{2}, "simp unc dims");
      check(u.transform == mir::Transform::Simplex, "simp unc transform");
    }
  }
  {
    // One of every transform: the unconstrained lengths are what the
    // reader has to slice the draw with, and only the declared dims tell
    // corr_matrix[3] from cov_matrix[3].
    DataMap d = DataMap::from_json_file("tests/fixtures/newtrans.json");
    CompiledModel nm = compile_model(slurp("tests/fixtures/newtrans.mir"), d);
    check(nm.unc_params.size() == nm.param_names.size(),
          "newtrans: one unc_param per declared parameter");
    int64_t total = 0;
    bool names_ok = nm.unc_params.size() == nm.param_names.size();
    for (size_t i = 0; i < nm.unc_params.size(); ++i) {
      total += nm.unc_params[i].len;
      if (i < nm.param_names.size() &&
          nm.unc_params[i].name != nm.param_names[i])
        names_ok = false;
    }
    check(names_ok, "newtrans: unc_params agree with param_names");
    expect_eq("newtrans unc total", (double)total, (double)nm.n_unconstrained);
    struct Want {
      const char* name;
      int64_t len;
      std::vector<int64_t> dims;
      mir::Transform::Kind kind;
    };
    const std::vector<Want> want{
        {"a", 1, {}, mir::Transform::OffsetMultiplier},
        {"b", 3, {3}, mir::Transform::OffsetMultiplier},
        {"c", 1, {}, mir::Transform::Offset},
        {"d", 1, {}, mir::Transform::Multiplier},
        {"mu_p", 3, {3}, mir::Transform::Identity},
        {"sg_p", 3, {3}, mir::Transform::Lower},
        {"e", 3, {3}, mir::Transform::OffsetMultiplier},
        {"u", 3, {3}, mir::Transform::UnitVector},
        {"z", 3, {3}, mir::Transform::SumToZero},
        {"R", 3, {3}, mir::Transform::Correlation},
        {"S", 6, {6}, mir::Transform::Covariance},
        {"Lc", 6, {6}, mir::Transform::CholeskyCov},
        {"Lr", 9, {9}, mir::Transform::CholeskyCov}};
    check(nm.unc_params.size() == want.size(), "newtrans: 13 parameters");
    for (size_t i = 0; i < want.size() && i < nm.unc_params.size(); ++i) {
      const auto& u = nm.unc_params[i];
      const std::string tag = std::string("newtrans ") + want[i].name;
      check(u.name == want[i].name, tag + " name");
      expect_eq(tag + " len", (double)u.len, (double)want[i].len);
      check(u.dims == want[i].dims, tag + " dims");
      check(u.transform == want[i].kind, tag + " transform");
    }
  }

  // stanc's generated constructor executes data constraints before it
  // constructs the model. These are construction errors, not bad draws that
  // may survive until a density or transform happens to notice them.
  {
    const std::string mir = slurp("tests/fixtures/newtrans.mir");
    auto rejected_s = [&](double s) {
      DataMap d;
      d.set_real("m", 0.3);
      d.set_real("s", s);
      try {
        (void)compile_model(mir, d);
      } catch (const std::domain_error& e) {
        return std::string(e.what()).find("s") != std::string::npos;
      }
      return false;
    };
    check(rejected_s(-1.0), "data lower bound rejects before construction");
    check(rejected_s(std::numeric_limits<double>::quiet_NaN()),
          "data lower bound rejects NaN");

    DataMap at_bound;
    at_bound.set_real("m", 0.3);
    at_bound.set_real("s", 0.5);
    bool accepted = true;
    try {
      (void)compile_model(mir, at_bound);
    } catch (const std::exception&) {
      accepted = false;
    }
    check(accepted, "data lower bound is inclusive");
  }
  {
    // An upper check over an array must inspect every element. The fourth
    // value is outside 1:K; flattening or checking only the first lane
    // accepts data generated Stan rejects in its constructor.
    DataMap d;
    d.set_int("K", 3);
    d.set_int("y", 2);
    d.set_int_array("ys", {1, 2, 4});
    bool rejected = false;
    try {
      (void)compile_model(slurp("tests/fixtures/cat.mir"), d);
    } catch (const std::domain_error& e) {
      rejected = std::string(e.what()).find("ys") != std::string::npos;
    }
    check(rejected, "container data upper bound rejects a later element");
  }

  {
    // Generated Stan checks constrained transformed parameters while it
    // evaluates a draw, not while it constructs the model. The data check
    // above and this runtime check share FnCheck in MIR but must retain their
    // distinct execution phases.
    DataMap d = bound_check_data();
    CompiledModel checked =
        compile_model(slurp("tests/fixtures/data_and_tp_checks.mir"), d);
    Executor cex(std::move(checked.program));
    cex.params_data()[0] = -1.0;
    double grad = 0.0;
    bool rejected = false;
    try {
      (void)cex.gradient(&grad);
    } catch (const std::domain_error& e) {
      rejected = std::string(e.what()).find("z") != std::string::npos;
    }
    check(rejected, "transformed-parameter bound rejects the draw");

    cex.params_data()[0] = 0.0;
    bool accepted = true;
    double lp = 0.0;
    try {
      lp = cex.gradient(&grad);
    } catch (const std::exception&) {
      accepted = false;
    }
    check(accepted && lp == 0.0 && grad == 3.0,
          "transformed-parameter bound is inclusive");
  }
  {
    // Parameter-free does not mean construction-time: a transformed
    // parameter derived only from unconstrained data is still checked at the
    // generated log_prob/write_array statement where it was declared.
    DataMap d = bound_check_data(-1.0);
    bool constructed = true;
    bool rejected = false;
    try {
      CompiledModel checked =
          compile_model(slurp("tests/fixtures/data_and_tp_checks.mir"), d);
      Executor cex(std::move(checked.program));
      cex.params_data()[0] = 0.0;
      double grad = 0.0;
      try {
        (void)cex.gradient(&grad);
      } catch (const std::domain_error& e) {
        rejected = std::string(e.what()).find("from_data") != std::string::npos;
      }
    } catch (const std::exception&) {
      constructed = false;
    }
    check(constructed && rejected,
          "data-derived transformed bound rejects only at evaluation");
  }
  {
    // Runtime-sized container bounds fail in the generated statement, not
    // while the program is being compiled. Equal flat widths are likewise not
    // enough to make matrix orientations compatible.
    auto rejects_at_evaluation = [&](DataMap d, double x,
                                     const std::string& name) {
      bool constructed = true;
      bool rejected = false;
      try {
        CompiledModel checked =
            compile_model(slurp("tests/fixtures/data_and_tp_checks.mir"), d);
        Executor cex(std::move(checked.program));
        cex.params_data()[0] = x;
        double grad = 0.0;
        try {
          (void)cex.gradient(&grad);
        } catch (const std::invalid_argument& e) {
          rejected = std::string(e.what()).find(name) != std::string::npos;
        }
      } catch (const std::exception&) {
        constructed = false;
      }
      return constructed && rejected;
    };
    check(rejects_at_evaluation(bound_check_data(0.0, 1, 2), 0.0, "bounded"),
          "vector-bound shape mismatch is a runtime error");
    check(rejects_at_evaluation(bound_check_data(0.0, 1, 2), -1.0, "bounded"),
          "dimension check precedes later scalar bound checks");
    check(rejects_at_evaluation(bound_check_data(0.0, 1, 1, 1, 2, 2, 1), 0.0,
                                "bounded_matrix"),
          "equal-width matrix-bound mismatch is a runtime error");
  }

  {
    // All-integer densities have no differentiable program edge, but their
    // shared registry policy still evaluates them during model preparation.
    // In particular, Stan Math performs support checks before dropping an
    // all-data propto term: valid data becomes zero and invalid data throws.
    const std::string hypergeometric_mir =
        slurp("tests/fixtures/hypergeometric_data_propto.mir");

    auto lower = [&](int n, int N, int a, int b) {
      DataMap d;
      d.set_int("n", n);
      d.set_int("N", N);
      d.set_int("a", a);
      d.set_int("b", b);
      CompiledModel model = compile_model(hypergeometric_mir, d);
      Executor executor(std::move(model.program));
      return executor.gradient(nullptr);
    };
    expect_eq("valid all-data propto density", lower(1, 2, 3, 4), 0.0);
    bool lowering_rejected = false;
    try {
      (void)lower(4, 4, 3, 3);
    } catch (const std::domain_error& e) {
      lowering_rejected = std::string(e.what()).find("hypergeometric_lpmf") !=
                          std::string::npos;
    }
    check(lowering_rejected,
          "all-data propto density preserves support validation");

    const FunctionSpec* range_spec =
        function_spec("discrete_range_lpmf", FunctionFamily::Density);
    const DensitySpec* range =
        range_spec == nullptr ? nullptr : range_spec->density();
    check(range != nullptr &&
              range->evaluation == DensityEvaluationPolicy::AllInteger,
          "discrete range uses the shared all-integer policy");
    std::vector<IntegerDensityArgument> range_args{
        {{2, 4}, false}, {{1}, true}, {{3, 5}, false}};
    const std::vector<int> range_packed =
        pack_all_integer_density_arguments(range_args);
    expect_eq("all-integer scalar/array dispatch",
              evaluate_packed_all_integer_density(
                  range->all_integer, range_packed.data(),
                  static_cast<int64_t>(range_packed.size()), false),
              stan::math::discrete_range_lpmf(std::vector<int>{2, 4}, 1,
                                              std::vector<int>{3, 5}));
  }

  {
    // An all-data propto categorical term returns zero, but only after Stan
    // Math validates the outcome and probability/logit vector. Compare the
    // whole observable contract, including which competing error wins and
    // the scalar-vs-array overload selected for a length-one outcome.
    struct Outcome {
      std::string kind;
      std::string message;
      double value = 0.0;
    };
    auto observe = [](auto&& call) {
      Outcome out;
      try {
        out.value = call();
        out.kind = "value";
      } catch (const std::domain_error& e) {
        out.kind = "domain_error";
        out.message = e.what();
      } catch (const std::invalid_argument& e) {
        out.kind = "invalid_argument";
        out.message = e.what();
      } catch (const std::exception& e) {
        out.kind = "other";
        out.message = e.what();
      }
      return out;
    };
    auto oracle = [&](const std::string& fn, bool scalar,
                      const std::vector<int>& outcome,
                      const std::vector<double>& arg, bool propto) {
      return observe([&] {
        Eigen::Map<const Eigen::VectorXd> v(arg.data(),
                                            (Eigen::Index)arg.size());
        if (fn == "categorical_lpmf") {
          if (propto)
            return scalar ? stan::math::categorical_lpmf<true>(outcome.at(0), v)
                          : stan::math::categorical_lpmf<true>(outcome, v);
          return scalar ? stan::math::categorical_lpmf<false>(outcome.at(0), v)
                        : stan::math::categorical_lpmf<false>(outcome, v);
        }
        if (propto)
          return scalar ? stan::math::categorical_logit_lpmf<true>(
                              outcome.at(0), v)
                        : stan::math::categorical_logit_lpmf<true>(outcome, v);
        return scalar
                   ? stan::math::categorical_logit_lpmf<false>(outcome.at(0), v)
                   : stan::math::categorical_logit_lpmf<false>(outcome, v);
      });
    };
    auto lowered = [&](const std::string& fn, bool scalar,
                       const std::vector<int>& outcome,
                       const std::vector<double>& arg, bool propto) {
      return observe([&] {
        DataMap d;
        if (scalar)
          d.set_int("outcome", outcome.at(0));
        else
          d.set_int_array("outcome", outcome);
        d.set_real_array("arg", arg);
        CompiledModel model =
            compile_model(categorical_check_mir(fn, scalar, (int)outcome.size(),
                                                (int)arg.size(), propto),
                          d);
        Executor ex(std::move(model.program));
        return ex.forward();
      });
    };
    // An array of outcomes runs the stdlib (categorical.stanfunctions),
    // which may add the terms in another order than Stan Math. For a valid
    // array whose terms do not all match, `truth` is the 60-digit (mpmath)
    // value, and both results must be within 2 ULP of it.
    const auto near_truth = [&](const std::string& label, double got,
                                double want, double truth) {
      expect_ulp(label + " value", got, truth, 2);
      expect_ulp(label + " Stan Math value", want, truth, 2);
    };
    auto same_as_stan = [&](const std::string& label, const std::string& fn,
                            bool scalar, std::vector<int> outcome,
                            std::vector<double> arg, bool propto = true,
                            double truth = std::nan("")) {
      const Outcome want = oracle(fn, scalar, outcome, arg, propto);
      const Outcome got = lowered(fn, scalar, outcome, arg, propto);
      check(got.kind == want.kind, label + " exception class");
      check(got.message == want.message, label + " exception message");
      if (want.kind == "value" && std::isnan(truth))
        expect_eq(label + " value", got.value, want.value);
      else if (want.kind == "value")
        near_truth(label, got.value, want.value, truth);
    };
    auto local_autodiff_oracle = [&](const std::string& fn, bool scalar,
                                     const std::vector<int>& outcome,
                                     const std::vector<double>& arg) {
      return observe([&] {
        Eigen::Matrix<stan::math::var, -1, 1> v((Eigen::Index)arg.size());
        for (size_t i = 0; i < arg.size(); ++i) v((Eigen::Index)i) = arg[i];
        try {
          stan::math::var lp =
              fn == "categorical_lpmf"
                  ? (scalar
                         ? stan::math::categorical_lpmf<true>(outcome.at(0), v)
                         : stan::math::categorical_lpmf<true>(outcome, v))
                  : (scalar ? stan::math::categorical_logit_lpmf<true>(
                                  outcome.at(0), v)
                            : stan::math::categorical_logit_lpmf<true>(outcome,
                                                                       v));
          const double value = lp.val();
          stan::math::recover_memory();
          return value;
        } catch (...) {
          stan::math::recover_memory();
          throw;
        }
      });
    };
    auto local_autodiff_lowered = [&](const std::string& fn, bool scalar,
                                      const std::vector<int>& outcome,
                                      const std::vector<double>& arg) {
      return observe([&] {
        DataMap d;
        if (scalar)
          d.set_int("outcome", outcome.at(0));
        else
          d.set_int_array("outcome", outcome);
        d.set_real_array("arg", arg);
        CompiledModel model =
            compile_model(categorical_check_mir(fn, scalar, (int)outcome.size(),
                                                (int)arg.size(), true, true),
                          d);
        Executor ex(std::move(model.program));
        ex.params_data()[0] = 0.0;
        return ex.forward();
      });
    };
    auto same_local_autodiff_as_stan =
        [&](const std::string& label, const std::string& fn, bool scalar,
            std::vector<int> outcome, std::vector<double> arg,
            double truth = std::nan("")) {
          const Outcome want = local_autodiff_oracle(fn, scalar, outcome, arg);
          const Outcome got = local_autodiff_lowered(fn, scalar, outcome, arg);
          check(got.kind == want.kind, label + " exception class");
          check(got.message == want.message, label + " exception message");
          if (want.kind == "value" && std::isnan(truth))
            expect_ulp(label + " value", got.value, want.value, 1);
          else if (want.kind == "value")
            near_truth(label, got.value, want.value, truth);
        };

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    same_as_stan("categorical scalar valid", "categorical_lpmf", true, {2},
                 {0.2, 0.3, 0.5});
    same_as_stan("categorical zero probability", "categorical_lpmf", true, {2},
                 {1.0, 0.0, 0.0});
    same_as_stan("categorical scalar outcome", "categorical_lpmf", true, {4},
                 {0.2, 0.3, 0.5});
    same_as_stan("categorical outcome before simplex", "categorical_lpmf", true,
                 {4}, {0.2, 0.2, 0.2});
    same_as_stan("categorical later array outcome", "categorical_lpmf", false,
                 {1, 4, 2}, {0.2, 0.3, 0.5});
    same_as_stan("categorical length-one array", "categorical_lpmf", false, {4},
                 {0.2, 0.3, 0.5});
    same_as_stan("categorical empty outcome", "categorical_lpmf", false, {},
                 {0.2, 0.3, 0.5});
    same_as_stan("categorical empty still checks simplex", "categorical_lpmf",
                 false, {}, {0.2, 0.2, 0.2});
    same_as_stan("categorical scalar empty probabilities", "categorical_lpmf",
                 true, {1}, {});
    same_as_stan("categorical empty probabilities", "categorical_lpmf", false,
                 {}, {});
    same_as_stan("categorical normalized valid", "categorical_lpmf", false,
                 {1, 3}, {0.2, 0.3, 0.5}, false);
    same_as_stan("categorical normalized bad simplex", "categorical_lpmf", true,
                 {1}, {0.2, 0.2, 0.2}, false);
    same_as_stan("categorical normalized invalid outcome", "categorical_lpmf",
                 false, {1, 4}, {0.2, 0.3, 0.5}, false);
    same_as_stan("categorical normalized empty outcome", "categorical_lpmf",
                 false, {}, {0.2, 0.3, 0.5}, false);

    same_as_stan("categorical logit scalar valid", "categorical_logit_lpmf",
                 true, {2}, {-1.0, 0.0, 1.0});
    same_as_stan("categorical logit scalar outcome", "categorical_logit_lpmf",
                 true, {4}, {-1.0, 0.0, 1.0});
    same_as_stan("categorical logit outcome before finite",
                 "categorical_logit_lpmf", true, {4}, {0.0, nan, 1.0});
    same_as_stan("categorical logit later array outcome",
                 "categorical_logit_lpmf", false, {1, 4, 2}, {-1.0, 0.0, 1.0});
    same_as_stan("categorical logit length-one array", "categorical_logit_lpmf",
                 false, {4}, {-1.0, 0.0, 1.0});
    // Stan Math v2.41 calls check_not_nan on the double overload of
    // array-outcome categorical_logit_lpmf while keeping check_finite on var.
    // The .stanfunctions body cannot distinguish data vs var, so it retains
    // check_finite_vector; verify parameter (var) behavior matches upstream.
    same_local_autodiff_as_stan("categorical logit empty checks NaN",
                                "categorical_logit_lpmf", false, {},
                                {0.0, nan, 1.0});
    same_as_stan("categorical logit checks infinity", "categorical_logit_lpmf",
                 true, {1}, {0.0, inf, 1.0});
    same_as_stan("categorical logit empty vectors", "categorical_logit_lpmf",
                 false, {}, {});
    same_as_stan("categorical logit scalar empty vector",
                 "categorical_logit_lpmf", true, {1}, {});
    // -2 log(e^-1 + 1 + e): stanli 1.22 ULP, Stan Math 0.78 ULP.
    constexpr double kLogitTruth = -2.81521192888876060896583980909;
    same_as_stan("categorical logit normalized valid", "categorical_logit_lpmf",
                 false, {1, 3}, {-1.0, 0.0, 1.0}, false, kLogitTruth);
    same_as_stan("categorical logit normalized infinite",
                 "categorical_logit_lpmf", true, {1}, {0.0, inf, 1.0}, false);
    same_as_stan("categorical logit normalized invalid outcome",
                 "categorical_logit_lpmf", false, {1, 4}, {-1.0, 0.0, 1.0},
                 false);
    same_as_stan("categorical logit normalized empty outcome",
                 "categorical_logit_lpmf", false, {}, {-1.0, 0.0, 1.0}, false);
    same_as_stan("categorical logit normalized empty vectors",
                 "categorical_logit_lpmf", false, {}, {}, false);

    // A local declared AutoDiffable remains a var in generated C++ even when
    // assigned entirely from data. Its program value is parameter-free, so the
    // exact op can own the value, but propto must still retain the summand.
    same_local_autodiff_as_stan("categorical local autodiff valid",
                                "categorical_lpmf", true, {2}, {0.2, 0.3, 0.5});
    same_local_autodiff_as_stan("categorical local autodiff length-one array",
                                "categorical_lpmf", false, {2},
                                {0.2, 0.3, 0.5});
    {
      DataMap local_data;
      local_data.set_int_array("outcome", {2});
      local_data.set_real_array("arg", {0.2, 0.3, 0.5});
      CompiledModel local_model = compile_model(
          categorical_check_mir("categorical_lpmf", false, 1, 3, true, true),
          local_data);
      Executor local_ex(std::move(local_model.program));
      local_ex.params_data()[0] = 0.0;
      const double vo = local_ex.forward_value_only();
      const double fw = local_ex.forward();
      check(std::isfinite(vo) && std::fabs(vo - fw) <= 1e-15,
            "categorical propto value-only active summand preserved");
    }
    same_local_autodiff_as_stan("categorical local autodiff invalid",
                                "categorical_lpmf", true, {4}, {0.2, 0.3, 0.5});
    same_local_autodiff_as_stan("categorical logit local autodiff valid",
                                "categorical_logit_lpmf", false, {1, 3},
                                {-1.0, 0.0, 1.0}, kLogitTruth);
    same_local_autodiff_as_stan("categorical logit local autodiff invalid",
                                "categorical_logit_lpmf", false, {1, 4},
                                {-1.0, 0.0, 1.0});
    auto check_local_exact_program = [&](const std::string& label,
                                         const std::string& fn, bool scalar,
                                         const std::vector<int>& outcome,
                                         const std::vector<double>& arg) {
      DataMap local_data;
      if (scalar)
        local_data.set_int("outcome", outcome.at(0));
      else
        local_data.set_int_array("outcome", outcome);
      local_data.set_real_array("arg", arg);
      CompiledModel local_model =
          compile_model(categorical_check_mir(fn, scalar, (int)outcome.size(),
                                              (int)arg.size(), true, true),
                        local_data);
      // The categorical kernel call, and an op of the log density that
      // reads its result.
      const ir::Module& m = *local_model.program.program->module;
      const std::vector<ir::Op> ops = testutil::direct_ops(local_model.program);
      bool found_exact = false;
      ir::ValueId exact_value{ir::kNone};
      bool found_decomposition = false;
      for (const ir::Op& op : ops) {
        if (op.kind != ir::OpKind::CallKernel) continue;
        const uint16_t opcode = m.sites[op.aux].opcode;
        if (opcode == OP_CATEGORICAL) {
          found_exact = true;
          exact_value = m.out(op);
        }
        found_decomposition = found_decomposition || opcode == OP_GATHER ||
                              opcode == OP_LOGV || opcode == OP_LOG_SOFTMAX ||
                              opcode == OP_SUM_VEC;
      }
      bool exact_value_used = false;
      for (const ir::Op& op : ops)
        for (int i = 0; i < (int)op.n_in; ++i)
          exact_value_used = exact_value_used ||
                             (found_exact && m.in(op, i).v == exact_value.v);
      check(found_exact, label + " exact op");
      check(exact_value_used, label + " exact op owns target value");
      check(!found_decomposition, label + " no unchecked decomposition");
    };
    check_local_exact_program("categorical local autodiff", "categorical_lpmf",
                              true, {4}, {0.2, 0.3, 0.5});
    check_local_exact_program("categorical logit local autodiff",
                              "categorical_logit_lpmf", true, {4},
                              {-1.0, 0.0, 1.0});

    // The model must fail to compile, with `reason` in the error. Lowering
    // names the categorical call; the decoder names the binding it found
    // inconsistent before lowering runs.
    auto refused = [](const std::string& mir, const DataMap& data,
                      const std::string& reason, const std::string& what) {
      try {
        (void)compile_model(mir, data);
      } catch (const std::exception& e) {
        if (std::string(e.what()).find(reason) != std::string::npos) return;
        ++failures;
        std::printf("FAIL %s: refused for another reason: %s\n", what.c_str(),
                    e.what());
        return;
      }
      ++failures;
      std::printf("FAIL %s: compiled\n", what.c_str());
    };
    namespace cm = categorical_mir;
    namespace pw = portable_writer;
    const DataMap cat_data =
        DataMap::from_json(R"({"K":3,"y":2,"ys":[3,1,3]})");
    {
      mir::Program program = cm::check_program("categorical_lpmf", true, 1, 3);
      cm::expect_expr(program.log_prob, cm::is_var("outcome"), "no outcome")
          .name = "anchor";
      DataMap malformed_data;
      malformed_data.set_int("outcome", 2);
      malformed_data.set_real_array("arg", {0.2, 0.3, 0.5});
      refused(pw::write_portable(program), malformed_data,
              "categorical argument type disagrees with its binding",
              "categorical rejects data-only parameter outcome metadata");
    }
    {
      mir::Program program = cm::check_program("categorical_lpmf", true, 1, 3);
      program.input_vars.at(0).second.base = "SReal";
      DataMap malformed_data;
      malformed_data.set_real("outcome", 2.0);
      malformed_data.set_real_array("arg", {0.2, 0.3, 0.5});
      refused(pw::write_portable(program), malformed_data,
              "categorical argument type disagrees with its binding",
              "categorical rejects real binding with integer metadata");
    }
    {
      mir::Program program = cat_program(false);
      mir::Expr& theta = cm::expect_expr(
          program.log_prob,
          [](const mir::Expr& e) {
            return e.kind == mir::Expr::Var && e.name == "theta" &&
                   !e.data_only;
          },
          "no autodiff theta");
      theta.data_only = true;
      refused(pw::write_portable(program), cat_data, "categorical",
              "categorical rejects data-only parameter vector metadata");
    }
    {
      const std::string mir = categorical_check_mir("categorical_lpmf", false,
                                                    2, 3, true, false, true);
      DataMap malformed_data =
          DataMap::from_json(R"({"outcome":[[1,2]],"arg":[0.2,0.3,0.5]})");
      refused(mir, malformed_data, "categorical",
              "categorical rejects flattened rank-two outcome metadata");
    }
    for (bool in_gq : {false, true}) {
      DataMap malformed_data;
      malformed_data.set_real("source", 2.0);
      malformed_data.set_int("outcome", 2);
      malformed_data.set_real_array("arg", {0.2, 0.3, 0.5});
      refused(categorical_transformed_data_mismatch_mir(in_gq), malformed_data,
              "categorical argument type disagrees with its binding",
              std::string("categorical rejects transformed-data binding in ") +
                  (in_gq ? "generated quantities" : "log probability"));
    }
    // The generated categorical of write_array_program(...), changed by
    // `change`.
    const auto generated =
        [&](bool data_udf,
            const std::function<void(mir::Program&, mir::Expr&)>& change) {
          mir::Program program = cm::write_array_program(
              slurp("tests/fixtures/cat.mir"), "categorical_lpmf", false, false,
              data_udf, data_udf);
          mir::Expr& call = cm::expect_expr(
              program.generate_quantities,
              cm::calls(data_udf ? "data_categorical" : "categorical_lpmf"),
              "no generated categorical");
          change(program, call);
          return pw::write_portable(program);
        };
    refused(generated(false,
                      [](mir::Program&, mir::Expr& call) {
                        call.args.at(0).name = "missing";
                      }),
            cat_data, "categorical argument has no binding",
            "categorical rejects missing GQ binding before fallback");
    refused(generated(false,
                      [](mir::Program&, mir::Expr& call) {
                        call.args.at(1) = pw::lit_real(1.0);
                      }),
            cat_data, "categorical",
            "categorical rejects malformed GQ signature before fallback");
    refused(generated(true,
                      [](mir::Program&, mir::Expr& call) {
                        call.args.at(1) = pw::lit_real(1.0);
                      }),
            cat_data, "data_categorical",
            "categorical rejects malformed UDF actual before fallback");
    refused(generated(true,
                      [](mir::Program& program, mir::Expr& call) {
                        call.args.at(1).unsized =
                            pw::view(mir::UnsizedLeaf::Real);
                        program.fun_defs.back().arg_views.at(1) =
                            pw::view(mir::UnsizedLeaf::Real);
                      }),
            cat_data,
            "user function argument type disagrees with its binding for "
            "data_categorical",
            "categorical rejects UDF metadata that contradicts its binding");
    for (const std::string& fn :
         {"categorical_lpmf", "categorical_logit_lpmf"}) {
      DataMap malformed_data;
      malformed_data.set_int("outcome", 2);
      malformed_data.set_real_array("arg",
                                    fn == "categorical_lpmf"
                                        ? std::vector<double>{0.2, 0.3, 0.5}
                                        : std::vector<double>{-1.0, 0.0, 1.0});
      bool direct_refused = false;
      try {
        (void)compile_model(categorical_udf_mir(fn, true, true, false, true),
                            malformed_data);
      } catch (const std::exception& e) {
        const std::string msg = e.what();
        direct_refused = msg.find("data-only") != std::string::npos &&
                         msg.find("parameter") != std::string::npos;
      }
      check(direct_refused, fn + " rejects parameter at data UDF formal");

      DataMap gq_data = DataMap::from_json(R"({"K":3,"y":2,"ys":[3,1,3]})");
      bool gq_accepted = true;
      try {
        CompiledModel gq_model = compile_model(
            categorical_write_array_mir(slurp("tests/fixtures/cat.mir"), fn,
                                        false, false, true),
            gq_data);
      } catch (const std::exception& e) {
        (void)e;
        gq_accepted = false;
      }
      check(gq_accepted, fn + " accepts GQ parameter at data UDF formal");
    }

    DataMap d;
    d.set_int("outcome", 2);
    d.set_real_array("arg", {0.2, 0.3, 0.5});
    CompiledModel model =
        compile_model(categorical_check_mir("categorical_lpmf", true, 1, 3), d);
    Executor ex(std::move(model.program));
    ex.params_data()[0] = 0.75;
    double grad = 0.0;
    expect_eq("categorical check zero target", ex.gradient(&grad), 0.75);
    expect_eq("categorical check disconnected gradient", grad, 1.0);

    DataMap effect_data;
    effect_data.set_int("outcome", 2);
    effect_data.set_real_array("arg", {0.2, 0.3, 0.5});
    std::optional<CompiledModel> effect_model;
    {
      stanli_test::StdoutCapture captured;
      effect_model = compile_model(categorical_effect_check_mir(), effect_data);
      check(captured.finish().empty(),
            "categorical outcome effect absent while compiling");
    }
    Executor effect_ex(std::move(effect_model->program));
    effect_ex.params_data()[0] = 0.25;
    for (int i = 0; i < 2; ++i) {
      stanli_test::StdoutCapture captured;
      expect_eq("categorical effect target " + std::to_string(i),
                effect_ex.gradient(&grad), 0.25);
      check(captured.finish() == "categorical effect\n",
            "categorical outcome effect executes once " + std::to_string(i));
    }
  }

  {
    // Error path: an unsupported function is reported by name, never
    // silently miscompiled. Mutate a known-good fixture's density name.
    mir::Program program = decode_program(slurp("tests/fixtures/es.mir"));
    portable_writer::visit_exprs(program, [](mir::Expr& e) {
      if (portable_writer::calls(e, "normal_lpdf")) e.name = "not_a_real_fn";
    });
    const std::string txt = portable_writer::write_portable(program);
    bool threw2 = false;
    try {
      compile_model(txt, data);
    } catch (const CompileError& e) {
      threw2 = std::string(e.what()).find("not_a_real_fn") != std::string::npos;
    }
    check(threw2, "unsupported function rejected with its name");
  }

  {
    // A declared-int variable supplied with non-integer values. CmdStan's
    // var_context rejects this at read time; stanli used to bind it as a
    // typeless real entry, and the failure surfaced later as whatever
    // consumer touched it first ("gather index must be int data").
    DataMap d = DataMap::from_json(
        R"({"k": 2, "idx": [1.0, 2.5], "lo": 2, "hi": 3, "i1": 1, "j1": 2,
            "rl": 2, "rh": 3, "m": 3, "Y": [1.5, -0.5, 2.0, 0.25],
            "Zm": [[1, 5], [2, 6], [3, 7], [4, 8]]})");
    bool rejected = false;
    std::string msg;
    try {
      compile_model(slurp("tests/fixtures/oob.mir"), d);
    } catch (const std::invalid_argument& e) {
      rejected = true;
      msg = e.what();
    } catch (const std::exception& e) {
      msg = e.what();
    }
    check(rejected, "non-int data for int variable rejected: " + msg);
    check(msg.find("int variable contained non-int values") !=
                  std::string::npos &&
              msg.find("name=idx") != std::string::npos,
          "the rejection names the int variable: " + msg);
  }

  {
    // Data whose JSON shape disagrees with its declaration. CmdStan's
    // var_context validates every declared dimension before it reads a
    // value and throws std::invalid_argument naming the variable and both
    // shapes; stanli used to walk off the end of the short array instead,
    // which surfaced as whatever std::vector::at happened to say. A host
    // distinguishing bad data from a broken model reads the exception
    // type, so the type is the contract.
    DataMap d;
    d.set_int("J", 8);
    d.set_real_array("y", std::vector<double>(kY, kY + 7));
    d.set_real_array("sigma", std::vector<double>(kSigma, kSigma + 8));
    bool rejected = false;
    std::string msg;
    try {
      compile_model(slurp("tests/fixtures/es.mir"), d);
    } catch (const std::invalid_argument& e) {
      rejected = true;
      msg = e.what();
    } catch (const std::exception& e) {
      msg = e.what();
    }
    check(rejected, "short data array rejected as invalid_argument: " + msg);
    check(msg.find("mismatch in dimension") != std::string::npos &&
              msg.find("name=y") != std::string::npos &&
              msg.find("(8)") != std::string::npos &&
              msg.find("(7)") != std::string::npos,
          "the rejection names the variable and both shapes: " + msg);

    // Too many values is the same disagreement; reading the declared
    // prefix and dropping the rest would be silent data loss.
    DataMap wide;
    wide.set_int("J", 8);
    wide.set_real_array("y", std::vector<double>(kY, kY + 8));
    wide.set_real_array("sigma", std::vector<double>(9, 1.0));
    bool wide_rejected = false;
    try {
      compile_model(slurp("tests/fixtures/es.mir"), wide);
    } catch (const std::invalid_argument&) {
      wide_rejected = true;
    } catch (const std::exception&) {
    }
    check(wide_rejected, "over-long data array is rejected too");
  }

  {
    // Every way into a DataMap carries the dims that its source found, and
    // they must equal the declared dims, as in CmdStan. A 3x3 matrix given
    // nine flat values, or nine values under a 1x9 shape, has the right
    // count but the wrong shape.
    const std::string mir = slurp("tests/fixtures/quad_form_sym.mir");
    const auto message = [&](const DataMap& d) {
      try {
        compile_model(mir, d);
      } catch (const std::invalid_argument& e) {
        return std::string(e.what());
      } catch (const std::exception& e) {
        return std::string("wrong exception type: ") + e.what();
      }
      return std::string("accepted");
    };
    DataMap flat;
    flat.set_real_array("d", std::vector<double>(9, 1.0));
    flat.set_real_array("dv", std::vector<double>(3, 1.0));
    const std::string flat_msg = message(flat);
    check(flat_msg.find("mismatch in number dimensions declared and found in "
                        "context; processing stage=data initialization; "
                        "variable name=d; dims declared=(3,3); dims "
                        "found=(9)") != std::string::npos,
          "a flat matrix is rejected by its shape: " + flat_msg);

    std::istringstream dumped(
        "d <- structure(c(1, 2, 3, 4, 5, 6, 7, 8, 9), .Dim = c(1, 9))\n"
        "dv <- c(1, 2, 3)\n");
    stan::io::dump context(dumped);
    const std::string context_msg = message(DataMap::from_var_context(context));
    check(context_msg.find("mismatch in dimension declared and found in "
                           "context; processing stage=data initialization; "
                           "variable name=d; position=0; dims "
                           "declared=(3,3); dims found=(1,9)") !=
              std::string::npos,
          "a var_context matrix is rejected by its shape: " + context_msg);
  }

  {
    // `target += <container>`. Stan defines the increment for a container
    // `e` as adding `sum(e)`; lowering used to push the container's slot
    // straight into the target terms, where a scalar consumer read element
    // zero and the rest of the container reached neither lp nor gradient.
    // Every container shape a `target +=` can name is here, plus a
    // container expression, because the truncation was in the consumer and
    // so was blind to which shape produced the value.
    DataMap d = DataMap::from_json(R"({"N": 3, "w": [1.25, 2.5, 0.75]})");
    CompiledModel lm = compile_model(slurp("tests/fixtures/tpecont.mir"), d);
    Executor lex(std::move(lm.program));
    // Unconstrained parameters throughout, so the target terms are the
    // five increments and nothing else: no jacobian term joins the fold.
    const double q[12] = {0.3, -1.2, 0.7,  2.1, -0.4, 1.6,
                          0.9, 1.3,  -2.2, 0.5, 1.1,  -0.6};
    for (int i = 0; i < 12; ++i) lex.params_data()[i] = q[i];
    double g[12], lp = lex.gradient(g);

    using stan::math::var;
    Eigen::Matrix<var, -1, 1> v(3);
    Eigen::Matrix<var, 1, -1> r(3);
    Eigen::Matrix<var, -1, -1> M(2, 2);
    std::vector<var> a(2);
    for (int i = 0; i < 3; ++i) v(i) = q[i];
    for (int i = 0; i < 3; ++i) r(i) = q[3 + i];
    // Matrices are column-major in the slot, as they are in Eigen, so the
    // reference's redux walks the same elements in the same order.
    for (int i = 0; i < 4; ++i) M(i % 2, i / 2) = q[6 + i];
    for (int i = 0; i < 2; ++i) a[i] = q[10 + i];
    var acc = stan::math::sum(v);
    acc = acc + stan::math::sum(r);
    acc = acc + stan::math::sum(M);
    acc = acc + stan::math::sum(a);
    acc = acc + stan::math::sum(stan::math::multiply(2.0, v));
    acc.grad();
    expect_eq("tpecont lp", lp, acc.val());
    for (int i = 0; i < 3; ++i)
      expect_eq("tpecont gv" + std::to_string(i), g[i], v(i).adj());
    for (int i = 0; i < 3; ++i)
      expect_eq("tpecont gr" + std::to_string(i), g[3 + i], r(i).adj());
    for (int i = 0; i < 4; ++i)
      expect_eq("tpecont gM" + std::to_string(i), g[6 + i],
                M(i % 2, i / 2).adj());
    for (int i = 0; i < 2; ++i)
      expect_eq("tpecont ga" + std::to_string(i), g[10 + i], a[i].adj());
    stan::math::recover_memory();
  }

  {
    // The same increment reached once per loop iteration: the loop unrolls
    // into one target term per pass, each of them a container.
    DataMap d = DataMap::from_json(R"({"N": 3})");
    CompiledModel lm = compile_model(slurp("tests/fixtures/tpeloop.mir"), d);
    Executor lex(std::move(lm.program));
    const double q[7] = {0.3, -1.2, 0.7, 2.1, -0.4, 1.6, 0.9};
    for (int i = 0; i < 7; ++i) lex.params_data()[i] = q[i];
    double g[7], lp = lex.gradient(g);

    using stan::math::var;
    // array[3] vector[2] is outer-major: f[n] is a contiguous pair.
    std::vector<Eigen::Matrix<var, -1, 1>> f(3, Eigen::Matrix<var, -1, 1>(2));
    for (int n = 0; n < 3; ++n)
      for (int i = 0; i < 2; ++i) f[n](i) = q[2 * n + i];
    var z = q[6];
    var acc = stan::math::sum(f[0]);
    for (int n = 1; n < 3; ++n) acc = acc + stan::math::sum(f[n]);
    acc = acc + z * 0.5;
    acc.grad();
    expect_eq("tpeloop lp", lp, acc.val());
    for (int n = 0; n < 3; ++n)
      for (int i = 0; i < 2; ++i)
        expect_eq("tpeloop gf" + std::to_string(2 * n + i), g[2 * n + i],
                  f[n](i).adj());
    expect_eq("tpeloop gz", g[6], z.adj());
    stan::math::recover_memory();
  }

  {
    // The increment inside a parameter-dependent branch, which lowering
    // compiles into a runtime branch: the branch has to sum the
    // container too, and both arms are checked because only one of them
    // runs per evaluation.
    DataMap d;
    CompiledModel lm = compile_model(slurp("tests/fixtures/tpeisland.mir"), d);
    Executor lex(std::move(lm.program));
    const double q[4] = {0.3, -1.2, 0.7, 1.5};
    for (int arm = 0; arm < 2; ++arm) {
      const double zv = arm ? -1.5 : q[3];
      for (int i = 0; i < 3; ++i) lex.params_data()[i] = q[i];
      lex.params_data()[3] = zv;
      double g[4], lp = lex.gradient(g);

      using stan::math::var;
      Eigen::Matrix<var, -1, 1> v(3);
      for (int i = 0; i < 3; ++i) v(i) = q[i];
      var acc = zv > 0.0 ? stan::math::sum(v) : stan::math::sum(-v);
      acc.grad();
      const std::string tag = "tpeisland" + std::to_string(arm);
      expect_eq(tag + " lp", lp, acc.val());
      for (int i = 0; i < 3; ++i)
        expect_eq(tag + " gv" + std::to_string(i), g[i], v(i).adj());
      expect_eq(tag + " gz", g[3], 0.0);
      stan::math::recover_memory();
    }
  }

  // matrix_exp retains the square matrix view and differentiates every output
  // element through the full, nonsymmetric matrix exponential.
  {
    DataMap d;
    CompiledModel mm = compile_model(slurp("tests/fixtures/matrix_exp.mir"), d);
    Executor mex(std::move(mm.program));
    const double q[4] = {0.2, -0.4, 0.7, -0.1};
    for (int i = 0; i < 4; ++i) mex.params_data()[i] = q[i];
    double gradient[4] = {};
    const double lp = mex.gradient(gradient);

    using stan::math::var;
    Eigen::Matrix<var, -1, -1> a(2, 2);
    for (int i = 0; i < 4; ++i) a.data()[i] = q[i];
    Eigen::Matrix<var, -1, -1> e = stan::math::matrix_exp(a);
    var reference = e(0, 0) - 0.7 * e(1, 0) + 1.3 * e(0, 1) + 0.4 * e(1, 1);
    reference.grad();
    // Closed-form 2x2 complex matrix_exp differs from the reference's Pade
    // approximant by 1 ULP on this matrix.
    expect_ulp("matrix exp lp", lp, reference.val(), 2);
    // matrix_exp's backward is the block-exponential identity, not a replay
    // of the reference's Pade tape; measured up to 28 ULP here.
    for (int i = 0; i < 4; ++i)
      expect_ulp("matrix exp gradient " + std::to_string(i), gradient[i],
                 a.data()[i].adj(), 40);
    stan::math::recover_memory();
  }

  // add_diag preserves the matrix layout while adding a scalar to every
  // diagonal entry.  This is the scalar overload used by ctsem; the matrix
  // input remains active so the program path also pins its reverse pullback.
  {
    DataMap d;
    CompiledModel am = compile_model(slurp("tests/fixtures/add_diag.mir"), d);
    check(count_opcode(am, OP_ADD_DIAG) == 1,
          "add_diag lowers to its native matrix kernel");
    Executor aex(std::move(am.program));
    const double q[4] = {0.2, -0.4, 0.7, -0.1};
    for (int i = 0; i < 4; ++i) aex.params_data()[i] = q[i];
    double gradient[4] = {};
    const double lp = aex.gradient(gradient);

    const double want[4] = {1.0, -0.7, 1.3, 0.4};
    const double want_lp =
        q[0] + 0.5 - 0.7 * q[1] + 1.3 * q[2] + 0.4 * (q[3] + 0.5);
    expect_eq("add_diag lp", lp, want_lp);
    for (int i = 0; i < 4; ++i)
      expect_eq("add_diag gradient " + std::to_string(i), gradient[i], want[i]);
  }

  // Both transformed data and write_array lower through StanLIR. Both new
  // functions must exist on both paths.
  {
    DataMap d = DataMap::from_json(R"({"a":[7],"m":[[0,0],[0,0]]})");
    CompiledModel fm =
        compile_model(slurp("tests/fixtures/interp_new_functions.mir"), d);
    Executor fex(std::move(fm.program));
    fex.params_data()[0] = 0.3;
    double gradient[1] = {};
    expect_eq("interpreter functions lp", fex.gradient(gradient), 3.3);
    expect_eq("interpreter functions gradient", gradient[0], 11.0);

    check(fm.write_array && !fm.write_array->truncated,
          "new functions write_array compiles");
    if (fm.write_array) {
      Executor wex(fm.write_array->program);
      wex.params_data()[0] = 0.3;
      WaRng rng(1234);
      wex.run_forward_only(EvalState{&rng});
      std::vector<double> row;
      for (const auto& c : fm.write_array->columns) {
        const double* p = wex.value_ptr(c.slot);
        row.insert(row.end(), p, p + c.len);
      }
      const std::vector<std::string> names =
          CompiledModel::csv_names(fm.write_array->columns);
      const auto expect_column = [&](const std::string& name, double want) {
        const auto it = std::find(names.begin(), names.end(), name);
        check(it != names.end() && row.size() == names.size(),
              "write_array column " + name);
        if (it != names.end() && row.size() == names.size())
          expect_eq("write_array value " + name,
                    row.at((size_t)std::distance(names.begin(), it)), want);
      };
      expect_column("g_joined.1", 0.3);
      expect_column("g_joined.2", 2.0);
      // Diagonal 2x2 matrix_exp uses exact exp(d) (0 ULP), whereas Stan Math's
      // Pade approximation is 1-2 ULP off on [[0.3, 0], [0, 0]].
      expect_column("g_exp.1.1", std::exp(0.3));
      expect_column("g_exp.2.1", 0.0);
      expect_column("g_exp.1.2", 0.0);
      expect_column("g_exp.2.2", 1.0);
      expect_column("product", std::exp(0.3) * std::exp(2.0));
    }
  }

  // quad_form_sym at both overloads and both scalar types: a matrix B gives
  // 0.5 * (C + C'), a vector B the scalar B' A B, and stan-math associates
  // that scalar one way at double and the other at var. `a + a'` is exactly
  // symmetric, so the symmetry check passes.
  {
    DataMap d;
    const std::vector<double> dm = {1.5, 0.3,  -0.2, 0.3, 2.0,
                                    0.7, -0.2, 0.7,  1.1};
    const std::vector<double> dvv = {0.6, -1.2, 0.4};
    d.set_real_array("d", dm, {3, 3});
    d.set_real_array("dv", dvv);
    CompiledModel mm =
        compile_model(slurp("tests/fixtures/quad_form_sym.mir"), d);
    Executor mex(std::move(mm.program));
    const double q[18] = {0.2, -0.4, 0.7, -0.1, 0.9,  0.3, -0.6, 0.5,  0.8,
                          1.1, -0.3, 0.2, 0.4,  -0.9, 0.6, 0.7,  -0.5, 0.15};
    for (int i = 0; i < 18; ++i) mex.params_data()[i] = q[i];
    double gradient[18] = {};
    const double lp = mex.gradient(gradient);

    using stan::math::var;
    Eigen::Matrix<var, -1, -1> a(3, 3), b(3, 2);
    Eigen::Matrix<var, -1, 1> v(3);
    for (int i = 0; i < 9; ++i) a.data()[i] = q[i];
    for (int i = 0; i < 6; ++i) b.data()[i] = q[9 + i];
    for (int i = 0; i < 3; ++i) v.data()[i] = q[15 + i];
    Eigen::MatrixXd dmat(3, 3);
    Eigen::VectorXd dvec(3);
    for (int i = 0; i < 9; ++i) dmat.data()[i] = dm[(size_t)i];
    for (int i = 0; i < 3; ++i) dvec.data()[i] = dvv[(size_t)i];

    // Mirror generated C++: Stan's matrix add callback, evaluated separately
    // at both source calls, rather than one shared Eigen expression.
    const Eigen::Matrix<var, -1, -1> sym =
        stan::math::add(a, stan::math::transpose(a));
    const Eigen::Matrix<var, -1, -1> qm = stan::math::quad_form_sym(sym, b);
    var reference = qm(0, 0) - 0.7 * qm(1, 0) + 1.3 * qm(0, 1) + 0.4 * qm(1, 1);
    const Eigen::Matrix<var, -1, -1> sym_vector =
        stan::math::add(a, stan::math::transpose(a));
    reference += 0.9 * stan::math::quad_form_sym(sym_vector, v);
    reference += 1.7 * stan::math::quad_form_sym(dmat, dvec);
    reference += 0.3 * stan::math::quad_form_sym(dmat, v);
    reference.grad();
    // Small-matrix inlining reassociates the 3x3 and 3x2 dot products relative
    // to Eigen's reduction order (observed up to 3 ULP).
    expect_ulp("quad form sym lp", lp, reference.val(), 4);
    for (int i = 0; i < 9; ++i)
      expect_ulp("quad form sym da " + std::to_string(i), gradient[i],
                 a.data()[i].adj(), 4);
    for (int i = 0; i < 6; ++i)
      expect_ulp("quad form sym db " + std::to_string(i), gradient[9 + i],
                 b.data()[i].adj(), 4);
    for (int i = 0; i < 3; ++i)
      expect_ulp("quad form sym dv " + std::to_string(i), gradient[15 + i],
                 v.data()[i].adj(), 4);
    stan::math::recover_memory();
  }

  // Stan Math's reverse-mode vector overload still evaluates 0.5 * (c + c)
  // for the scalar result. Preserve that operation at overflow rather than
  // returning the finite unsymmetrized c.
  {
    DataMap d;
    d.set_real_array("d", std::vector<double>(9, 0.0), {3, 3});
    d.set_real_array("dv", std::vector<double>(3, 0.0));
    CompiledModel qm =
        compile_model(slurp("tests/fixtures/quad_form_sym.mir"), d);
    Executor qex(std::move(qm.program));
    std::fill(qex.params_data(), qex.params_data() + 18, 0.0);
    qex.params_data()[0] = 0.5;
    qex.params_data()[15] = 1e154;
    const double lp = qex.forward();
    check(std::isinf(lp) && lp > 0.0,
          "quad_form_sym active-vector scalar symmetrization overflow");
  }

  // The named solves, all six, at both dividend shapes. Each reaches the
  // same stan-math call the operator spellings do, so the reference is that
  // call -- with the dividend at the Eigen shape its Stan type implies,
  // which is the distinction the vector variant bit preserves.
  {
    DataMap d = DataMap::from_json(R"({
      "dm": [[0.3, -0.2], [0.7, 0.4], [-0.5, 0.9]],
      "ds": [[4.5, 0.2, -0.3], [0.2, 3.7, 0.4], [-0.3, 0.4, 4.1]],
      "dr": [[0.6, -0.8, 0.5], [0.2, 0.9, -0.4]],
      "dt": [[2.8, 9.1, -7.3], [-0.4, 3.2, 8.2], [0.6, -0.5, 2.9]]
    })");
    CompiledModel mm =
        compile_model(slurp("tests/fixtures/mdivide_named.mir"), d);
    Executor mex(std::move(mm.program));
    // Three families of 54 reals: four divisors, then the matrix, vector,
    // transposed-matrix and row-vector dividends they each solve against.
    constexpr int kN = 162;
    double p[kN];
    for (int i = 0; i < kN; ++i) p[i] = 0.6 * std::sin(0.7 * (i + 1));
    for (int i = 0; i < kN; ++i) mex.params_data()[i] = p[i];
    double gradient[kN] = {};
    const double lp = mex.gradient(gradient);

    using stan::math::var;
    using VarMat = Eigen::Matrix<var, -1, -1>;
    VarMat div[3][4], mat[3][2];
    Eigen::Matrix<var, -1, 1> vec[3];
    Eigen::Matrix<var, 1, -1> row[3];
    int at = 0;
    const auto take = [&](auto& m, int rows, int cols) {
      m.resize(rows, cols);
      for (int i = 0; i < rows * cols; ++i) m.data()[i] = p[at++];
    };
    for (int f = 0; f < 3; ++f) {
      for (int k = 0; k < 4; ++k) take(div[f][k], 3, 3);
      take(mat[f][0], 3, 2);
      take(vec[f], 3, 1);
      take(mat[f][1], 3, 2);
      take(row[f], 1, 3);
    }
    // The divisors the fixture builds: a dominant diagonal for the general
    // and triangular solves, symmetric positive definite for _spd.
    const auto divisor = [](const VarMat& m, bool spd) {
      VarMat out = spd ? VarMat(m + m.transpose()) : m;
      for (int i = 0; i < 3; ++i) out(i, i) = out(i, i) + (spd ? 6.0 : 4.0);
      return out;
    };
    VarMat x[3][4];
    for (int f = 0; f < 3; ++f)
      for (int k = 0; k < 4; ++k) x[f][k] = divisor(div[f][k], f == 1);
    const VarMat t0 = mat[0][1].transpose(), t1 = mat[1][1].transpose(),
                 t2 = mat[2][1].transpose();
    Eigen::MatrixXd dm(3, 2), ds(3, 3), dr(2, 3), dt(3, 3);
    dm << 0.3, -0.2, 0.7, 0.4, -0.5, 0.9;
    ds << 4.5, 0.2, -0.3, 0.2, 3.7, 0.4, -0.3, 0.4, 4.1;
    dr << 0.6, -0.8, 0.5, 0.2, 0.9, -0.4;
    dt << 2.8, 9.1, -7.3, -0.4, 3.2, 8.2, 0.6, -0.5, 2.9;

    var reference = 1.0 * stan::math::mdivide_left(x[0][0], mat[0][0])(0, 0) +
                    -0.7 * stan::math::mdivide_left(x[0][1], vec[0])(1) +
                    1.3 * stan::math::mdivide_right(t0, x[0][2])(1, 2) +
                    -0.9 * stan::math::mdivide_right(row[0], x[0][3])(0);
    reference += 1.1 * stan::math::mdivide_left_spd(x[1][0], mat[1][0])(0, 0) +
                 0.6 * stan::math::mdivide_left_spd(x[1][1], vec[1])(1) +
                 -1.7 * stan::math::mdivide_right_spd(t1, x[1][2])(1, 2) +
                 0.8 * stan::math::mdivide_right_spd(row[1], x[1][3])(0);
    reference += 0.17 * stan::math::mdivide_left_spd(x[1][0], dm)(1, 0);
    reference += -0.23 * stan::math::mdivide_left_spd(ds, mat[1][0])(2, 1);
    reference += 0.31 * stan::math::mdivide_right_spd(dr, x[1][2])(0, 1);
    reference += -0.37 * stan::math::mdivide_right_spd(t1, ds)(1, 1);
    reference +=
        0.5 * stan::math::mdivide_left_tri_low(x[2][0], mat[2][0])(0, 0) +
        -1.2 * stan::math::mdivide_left_tri_low(x[2][1], vec[2])(1) +
        0.3 * stan::math::mdivide_right_tri_low(t2, x[2][2])(1, 2) +
        1.4 * stan::math::mdivide_right_tri_low(row[2], x[2][3])(0);
    reference += 0.41 * stan::math::mdivide_left_tri_low(x[2][0], dm)(1, 0);
    reference += -0.43 * stan::math::mdivide_left_tri_low(dt, mat[2][0])(2, 1);
    reference += 0.47 * stan::math::mdivide_right_tri_low(dr, x[2][2])(0, 1);
    reference += -0.53 * stan::math::mdivide_right_tri_low(t2, dt)(1, 1);

    reference.grad();
    // Separate solve kernels accumulate their target terms one ULP apart from
    // this single reference expression; gradients still pin every overload
    // bit-for-bit, and the value remains within the project's parity budget.
    expect_ulp("mdivide named lp", lp, reference.val());
    at = 0;
    // The solve kernels' native backward factors once per call rather than
    // replaying the reference's per-term nested tape; on x86-64 with AVX2+FMA
    // small-matrix QR solves vs unfused Eigen PartialPivLU measured up to 22
    // ULP across this fixture's twelve solve overloads.
    const auto compare = [&](const std::string& tag, const auto& m) {
      for (int i = 0; i < m.size(); ++i, ++at)
        expect_ulp(tag + std::to_string(i), gradient[at], m.data()[i].adj(),
                   32);
    };
    for (int f = 0; f < 3; ++f) {
      const std::string tag = "mdivide " + std::to_string(f) + " ";
      for (int k = 0; k < 4; ++k)
        compare(tag + "d" + std::to_string(k), div[f][k]);
      compare(tag + "m0", mat[f][0]);
      compare(tag + "v", vec[f]);
      compare(tag + "m2", mat[f][1]);
      compare(tag + "r", row[f]);
    }
    stan::math::recover_memory();
  }

  // A shape query on a local declared earlier in the same block, the form
  // --O1 inlining gives every callee local. The write_array scan that
  // decides on runtime control used to throw on it and hand the whole
  // section to the interpreter.
  {
    stanli::CompiledModel cm =
        compile_model(slurp("tests/fixtures/wa_local_shape_query.mir"),
                      DataMap::from_json("{}"));
    Executor ex(std::move(cm.program));
    ex.params_data()[0] = 0.5;
    double grad[1] = {};
    expect_eq("local shape query lp", ex.gradient(grad), 423.5);
    expect_eq("local shape query grad", grad[0], 1.0);
    check(cm.write_array.has_value(),
          "local shape query write_array lowers to the program");
    if (cm.write_array) {
      Executor wx(std::move(cm.write_array->program));
      wx.params_data()[0] = 0.5;
      wx.run_forward_only();
      check(cm.write_array->columns.size() == 2,
            "local shape query writes theta and q");
      if (cm.write_array->columns.size() == 2)
        expect_eq("local shape query q",
                  wx.value_ptr(cm.write_array->columns[1].slot)[0], 423.5);
    }
  }

  test_bounded_specialization();
  test_udf_tail_branch();
  test_udf_packed_branch();
  test_udf_constant_branch();
  test_region_dynamic_index();
  test_region_constant_shadow();
  test_udf_guard_returns();
  test_udf_call_int_size();
  test_udf_call_int_index();
  test_call_matches_inlined("udf_data_actual_index", true);
  test_call_matches_inlined("udf_data_actual_branch", false);
  test_engines_match_on_fixture("udf_data_actual_branch");
  test_call_matches_inlined("udf_call_while", false);
  test_write_array_call_matches_inlined("wa_call_branch");
  test_write_array_call_matches_inlined("wa_call_loop");
  test_udf_lp_propto();
  test_repeated_target_terms();
  test_inplace_copy_then_store();
  test_udf_lpdf_folded_normalized();
  test_udf_truncate();
  test_udf_lp_inlined_propto();
  test_udf_lp_branch_propto();
  test_udf_lp_condition();
  test_udf_lp_bound();
  test_udf_void_return_in_branch();
  test_structured_refused_branch();
  test_udf_branch_kernels();
  test_udf_data_call_o1();
  test_udf_void_names();
  test_region_local_only();
  test_udf_void_early_return();
  test_effect_ternary();
  test_udf_void_statements();
  test_structured_vector_return();
  test_structured_dead_after_break();
  test_structured_while_vector_return();
  test_wiener_forms();
  test_wiener_cdf_forms();
  test_wiener_activity();
  test_wiener_scalar_calls();
  test_udf_param_branch();
  // End-to-end explicit kForBlock + stdlib inline + joint FwdBwd lowering:
  // 0 tape pushes (including inside loop bodies), 0 post-warmup allocs, and
  // repeatable bits.
  {
    using namespace stanli::ir;
    constexpr int N = 80;
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId a = b.param(Type::scalar());
    const ValueId slope = b.param(Type::scalar());
    const ValueId sigma = b.param(Type::scalar());
    const ValueId x = b.data(Type::vec(N), 0);
    const ValueId y = b.data(Type::vec(N), N);
    KernelSite ks;
    const DensityMode dm{0b110, false, false};
    check(bind_kernel_site(OP_NORMAL_LPDF, dm.byte(), {1, 1, 1}, 1, {}, nullptr,
                           &ks),
          "block_inline_fwdbwd: bind scalar OP_NORMAL_LPDF");
    ks.adjoint_mask = dm.active;
    const uint32_t sid = b.add_site(std::move(ks));
    const size_t before_for = m.region(m.functions[fn].body).ops.size();
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 const ValueId yi = b.extract(y, {iv});
                 const ValueId mu = b.binary(
                     BinaryOp::Add, a, b.binary(BinaryOp::Mul, slope, xi));
                 b.target_add(
                     b.call_kernel(sid, {yi, mu, sigma}, {Type::scalar()})[0]);
                 return std::vector<ValueId>{};
               });
    for (size_t k = before_for; k < m.region(m.functions[fn].body).ops.size();
         ++k) {
      const OpId oi = m.region(m.functions[fn].body).ops[k];
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    }
    m.data_pool.resize(2 * N);
    for (int i = 0; i < N; ++i) {
      m.data_pool[i] = -1.0 + 0.025 * i;
      m.data_pool[N + i] = 0.3 + 0.04 * i;
    }
    PassOptions po;
    check(pass_inline_stdlib_densities(m, fn, po) >= 1,
          "block_inline_fwdbwd: inlined scalar site");
    AdOptions aopt;
    aopt.joint = true;
    const AdResult ad = build_reverse_ad(m, fn, aopt);
    lower_to_core(m);
    int block_fors = 0, tape_pushes = 0;
    std::function<void(RegionId)> scan = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const stanli::ir::Op op = m.op(oi);
        if (op.kind == OpKind::For && (op.law & kForBlock)) ++block_fors;
        if (op.kind == OpKind::TapePushF64) ++tape_pushes;
        for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
      }
    };
    scan(m.functions[ad.fwdbwd_fn].body);
    check(block_fors == 1, "block_inline_fwdbwd: 1 kForBlock loop");
    check(tape_pushes == 0, "block_inline_fwdbwd: 0 TapePushF64");
    const double pt[3] = {0.4, 1.2, 0.9};
    double gi[3] = {};
    InterpRunner ri(m, ad, fn);
    const double lpi = ri.gradient(pt, 1.0, gi);
    // Analytic oracle for sum_i normal_lpdf(y[i] | a + slope * x[i], sigma).
    double ref_lp = 0.0, ref_da = 0.0, ref_ds = 0.0, ref_dsig = 0.0;
    const double inv_sig = 1.0 / pt[2];
    const double log_norm =
        -std::log(pt[2]) - 0.5 * std::log(2.0 * 3.14159265358979323846);
    for (int i = 0; i < N; ++i) {
      const double xi = m.data_pool[i], yi = m.data_pool[N + i];
      const double z = (yi - (pt[0] + pt[1] * xi)) * inv_sig;
      ref_lp += log_norm - 0.5 * z * z;
      const double dmu = z * inv_sig;
      ref_da += dmu;
      ref_ds += dmu * xi;
      ref_dsig += (z * z - 1.0) * inv_sig;
    }
    const double ref_g[3] = {ref_da, ref_ds, ref_dsig};
    auto near = [](double a, double b) {
      return std::abs(a - b) <= 1e-11 * std::max(1.0, std::abs(b));
    };
    check(near(lpi, ref_lp) && near(gi[0], ref_g[0]) && near(gi[1], ref_g[1]) &&
              near(gi[2], ref_g[2]),
          "block_inline_fwdbwd: interp matches analytic oracle");
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = ad.fwdbwd_fn;
      auto code = JitRunner::compile(m, e, pol, "block_inline_fwdbwd");
      check(code && code->compiled(), "block_inline_fwdbwd: JIT compiles");
      if (code && code->compiled()) {
        InterpRunner rj(m, ad, fn);
        rj.set_jit(code);
        double gj[3] = {};
        const double lpj = rj.gradient(pt, 1.0, gj);
        check(std::memcmp(&lpi, &lpj, sizeof(double)) == 0 &&
                  std::memcmp(gi, gj, 3 * sizeof(double)) == 0,
              "block_inline_fwdbwd: forced JIT matches interp bits");
      }
    }
    // Verify 0 heap allocations on subsequent gradients.
    g_allocated_bytes.store(0);
    g_count_allocations = true;
    double gi2[3] = {};
    const double lpi2 = ri.gradient(pt, 1.0, gi2);
    g_count_allocations = false;
    check(g_allocated_bytes.load() == 0,
          "block_inline_fwdbwd: 0 allocs after first gradient");
    check(std::memcmp(&lpi, &lpi2, sizeof(double)) == 0 &&
              std::memcmp(gi, gi2, 3 * sizeof(double)) == 0,
          "block_inline_fwdbwd: repeatable lp and grad bits");
  }
  // Recursive UDF refusal (stanli-r9k): unbounded direct and mutual recursion
  // must emit an explicit refusal naming the recursive UDF instead of
  // "function inlining too deep", while bounded compile-time recursion
  // (rec(40, mu)) must continue to unfold and evaluate accurately.
  {
    namespace pw = stanli::portable_writer;
    const mir::UnsizedView kReal = pw::view(mir::UnsizedLeaf::Real);
    const mir::UnsizedView kInt = pw::view(mir::UnsizedLeaf::Int);

    auto param_var = [&](const std::string& name) {
      mir::Expr e = pw::var(name, kReal);
      e.data_only = false;
      return e;
    };
    auto user_fn_call = [&](const std::string& name,
                            std::vector<mir::Expr> args) {
      return pw::call(name, kReal, std::move(args),
                      mir::Expr::Lib::UserDefined);
    };
    auto return_stmt = [&](mir::Expr value) {
      mir::Stmt st;
      st.kind = mir::Stmt::Return;
      st.has_init = true;
      st.rhs = std::move(value);
      return st;
    };
    auto if_stmt = [&](mir::Expr cond, std::vector<mir::Stmt> then_body) {
      mir::Stmt st;
      st.kind = mir::Stmt::IfElse;
      st.cond = std::move(cond);
      st.body.push_back(pw::block(std::move(then_body)));
      return st;
    };
    auto target_pe = [&](mir::Expr rhs) {
      mir::Stmt st;
      st.kind = mir::Stmt::TargetPE;
      st.target = std::move(rhs);
      return st;
    };
    auto base_program = [&](const std::string& param_name) {
      mir::Program prog;
      mir::Stmt decl;
      decl.kind = mir::Stmt::Decl;
      decl.decl_id = param_name;
      decl.decl_type.base = "SReal";
      decl.decl_data_only = false;
      decl.has_init = true;
      decl.read_transform = mir::Transform{mir::Transform::Identity, {}};
      prog.log_prob.push_back(std::move(decl));
      return prog;
    };

    // 1. Direct recursion on a runtime parameter (mirrors recursion.stan).
    {
      mir::Program prog = base_program("theta");
      mir::FunDef fn;
      fn.name = "recursive_value";
      fn.arg_names = {"x"};
      fn.arg_views = {kReal};
      fn.arg_data_only = {false};
      fn.results = {kReal};
      fn.body.push_back(
          if_stmt(pw::call("Leq__", kInt, {param_var("x"), pw::lit_real(0.0)}),
                  {return_stmt(pw::lit_real(0.0))}));
      fn.body.push_back(return_stmt(user_fn_call(
          "recursive_value",
          {pw::call("Minus__", kReal, {param_var("x"), pw::lit_real(1.0)})})));
      prog.fun_defs.push_back(std::move(fn));
      prog.log_prob.push_back(
          target_pe(user_fn_call("recursive_value", {param_var("theta")})));

      bool compiled_ok = false;
      std::string got_msg;
      try {
        auto cm = compile_model(pw::write_portable(prog), DataMap());
        stanli::Executor ex(std::move(cm.program));
        ex.params_data()[0] = 3.0;
        double grad = 0.0;
        const double lp = ex.gradient(&grad);
        compiled_ok = (lp == 0.0 && grad == 0.0);
        if (!compiled_ok)
          got_msg =
              "lp=" + std::to_string(lp) + " grad=" + std::to_string(grad);
      } catch (const std::exception& e) {
        got_msg = e.what();
      }
      check(compiled_ok,
            "direct recursion compiles and evaluates via CallUdf (got: " +
                got_msg + ")");
    }

    // 2. Mutual recursion (mut_a -> mut_b -> mut_a) on a runtime parameter.
    {
      mir::Program prog = base_program("theta");
      mir::FunDef fa;
      fa.name = "mut_a";
      fa.arg_names = {"x"};
      fa.arg_views = {kReal};
      fa.arg_data_only = {false};
      fa.results = {kReal};
      fa.body.push_back(
          if_stmt(pw::call("Leq__", kInt, {param_var("x"), pw::lit_real(0.0)}),
                  {return_stmt(pw::lit_real(0.0))}));
      fa.body.push_back(return_stmt(user_fn_call(
          "mut_b",
          {pw::call("Minus__", kReal, {param_var("x"), pw::lit_real(1.0)})})));

      mir::FunDef fb;
      fb.name = "mut_b";
      fb.arg_names = {"x"};
      fb.arg_views = {kReal};
      fb.arg_data_only = {false};
      fb.results = {kReal};
      fb.body.push_back(
          if_stmt(pw::call("Leq__", kInt, {param_var("x"), pw::lit_real(0.0)}),
                  {return_stmt(pw::lit_real(0.0))}));
      fb.body.push_back(return_stmt(user_fn_call(
          "mut_a",
          {pw::call("Minus__", kReal, {param_var("x"), pw::lit_real(1.0)})})));

      prog.fun_defs.push_back(std::move(fa));
      prog.fun_defs.push_back(std::move(fb));
      prog.log_prob.push_back(
          target_pe(user_fn_call("mut_a", {param_var("theta")})));

      bool compiled_ok = false;
      std::string got_msg;
      try {
        auto cm = compile_model(pw::write_portable(prog), DataMap());
        stanli::Executor ex(std::move(cm.program));
        ex.params_data()[0] = 3.0;
        double grad = 0.0;
        const double lp = ex.gradient(&grad);
        compiled_ok = (lp == 0.0 && grad == 0.0);
        if (!compiled_ok)
          got_msg =
              "lp=" + std::to_string(lp) + " grad=" + std::to_string(grad);
      } catch (const std::exception& e) {
        got_msg = e.what();
      }
      check(compiled_ok,
            "mutual recursion compiles and evaluates via CallUdf (got: " +
                got_msg + ")");
    }

    // A one-argument real function whose body is `return <body>;`.
    auto real_fn = [&](const std::string& name, mir::Expr body,
                       std::vector<mir::Stmt> before = {}) {
      mir::FunDef fn;
      fn.name = name;
      fn.arg_names = {"x"};
      fn.arg_views = {kReal};
      fn.arg_data_only = {false};
      fn.results = {kReal};
      fn.body = std::move(before);
      fn.body.push_back(return_stmt(std::move(body)));
      return fn;
    };
    auto refusal = [&](mir::Program prog) {
      try {
        (void)compile_model(pw::write_portable(prog), DataMap());
      } catch (const std::exception& e) {
        return std::string(e.what());
      }
      return std::string("(compiled)");
    };
    auto x_minus_1 = [&] {
      return pw::call("Minus__", kReal, {param_var("x"), pw::lit_real(1.0)});
    };

    // 2b. f(x) = helper(x) + f(x - 1): compiles via CallUdf for f while helper
    // stays inlined.
    {
      mir::Program prog = base_program("theta");
      prog.fun_defs.push_back(real_fn("helper", param_var("x")));
      prog.fun_defs.push_back(
          real_fn("f", pw::call("Plus__", kReal,
                                {user_fn_call("helper", {param_var("x")}),
                                 user_fn_call("f", {x_minus_1()})})));
      prog.log_prob.push_back(
          target_pe(user_fn_call("f", {param_var("theta")})));
      const std::string msg = refusal(std::move(prog));
      check(
          msg == "(compiled)",
          "recursion through a helper compiles via CallUdf (got: " + msg + ")");
    }

    // 2c. ov(real) calls the other overload ov(int, real), which calls the
    // unbounded rec. The two overloads share a name but are different
    // functions, so only rec is lowered via CallUdf and the model compiles.
    {
      mir::Program prog = base_program("theta");
      prog.fun_defs.push_back(
          real_fn("rec", user_fn_call("rec", {x_minus_1()})));
      mir::FunDef ov_int;
      ov_int.name = "ov";
      ov_int.arg_names = {"n", "x"};
      ov_int.arg_views = {kInt, kReal};
      ov_int.arg_data_only = {true, false};
      ov_int.results = {kReal};
      ov_int.body.push_back(return_stmt(user_fn_call("rec", {param_var("x")})));
      prog.fun_defs.push_back(std::move(ov_int));
      prog.fun_defs.push_back(
          real_fn("ov", user_fn_call("ov", {pw::lit_int(1), param_var("x")})));
      prog.log_prob.push_back(
          target_pe(user_fn_call("ov", {param_var("theta")})));
      const std::string msg = refusal(std::move(prog));
      check(msg == "(compiled)",
            "a call between overloads is not recursion (got: " + msg + ")");
    }

    // 3. Bounded compile-time recursion rec(40, mu) must still unfold & run.
    {
      mir::Program prog = base_program("mu");
      mir::FunDef fn;
      fn.name = "rec";
      fn.arg_names = {"n", "x"};
      fn.arg_views = {kInt, kReal};
      fn.arg_data_only = {true, false};
      fn.results = {kReal};
      fn.body.push_back(
          if_stmt(pw::call("Leq__", kInt, {pw::var("n", kInt), pw::lit_int(0)}),
                  {return_stmt(param_var("x"))}));
      fn.body.push_back(return_stmt(pw::call(
          "tanh", kReal,
          {user_fn_call("rec", {pw::call("Minus__", kInt,
                                         {pw::var("n", kInt), pw::lit_int(1)}),
                                param_var("x")})})));
      prog.fun_defs.push_back(std::move(fn));
      prog.log_prob.push_back(
          target_pe(user_fn_call("rec", {pw::lit_int(40), param_var("mu")})));

      CompiledModel cm = compile_model(pw::write_portable(prog), DataMap());
      Executor ex(std::move(cm.program));
      ex.params_data()[0] = 0.5;
      double grad = 0.0;
      const double lp = ex.gradient(&grad);
      double want = 0.5;
      for (int i = 0; i < 40; ++i) want = std::tanh(want);
      check(std::abs(lp - want) < 1e-12,
            "bounded compile-time recursion rec(40, mu) matches 40x tanh");
    }

    // 4. Speculative bounded inlining for data-known recursive UDFs.
    auto count_call_udf = [](const CompiledModel& cm) -> int {
      const ir::Module& m = *cm.program.program->module;
      int n = 0;
      for (const ir::Function& fn : m.functions) {
        if (fn.body.v >= m.regions.size()) continue;
        std::vector<ir::RegionId> stack{fn.body};
        while (!stack.empty()) {
          const ir::RegionId r = stack.back();
          stack.pop_back();
          for (ir::OpId oi : m.region(r).ops) {
            const ir::Op op = m.op(oi);
            if (op.kind == ir::OpKind::CallUdf) ++n;
            for (int k = 0; k < op.n_regions; ++k)
              stack.push_back(op.region_id(k));
          }
        }
      }
      return n;
    };
    auto eval_lp_grad = [](CompiledModel& cm, double q, double* grad_out) {
      Executor ex(std::move(cm.program));
      ex.params_data()[0] = q;
      return ex.gradient(grad_out);
    };

    // 4a. Data-known rec_sum(10, x) and fact(6) * x inline to 0 CallUdf ops.
    {
      mir::Program prog = base_program("theta");
      mir::FunDef fn;
      fn.name = "rec_sum";
      fn.arg_names = {"n", "x"};
      fn.arg_views = {kInt, kReal};
      fn.arg_data_only = {true, false};
      fn.results = {kReal};
      fn.body.push_back(
          if_stmt(pw::call("Leq__", kInt, {pw::var("n", kInt), pw::lit_int(0)}),
                  {return_stmt(pw::lit_real(0.0))}));
      fn.body.push_back(return_stmt(pw::call(
          "Plus__", kReal,
          {param_var("x"),
           user_fn_call(
               "rec_sum",
               {pw::call("Minus__", kInt, {pw::var("n", kInt), pw::lit_int(1)}),
                param_var("x")})})));
      prog.fun_defs.push_back(std::move(fn));
      prog.log_prob.push_back(target_pe(
          user_fn_call("rec_sum", {pw::lit_int(10), param_var("theta")})));
      CompiledModel cm = compile_model(pw::write_portable(prog), DataMap());
      check(count_call_udf(cm) == 0,
            "speculative inline: rec_sum(10, theta) emits zero CallUdf ops");
      double grad = 0.0;
      const double lp = eval_lp_grad(cm, 2.5, &grad);
      check(std::abs(lp - 25.0) < 1e-12 && std::abs(grad - 10.0) < 1e-12,
            "speculative inline: rec_sum(10, 2.5) matches value and grad");
    }
    {
      mir::Program prog = base_program("theta");
      mir::FunDef fn;
      fn.name = "fact";
      fn.arg_names = {"n"};
      fn.arg_views = {kInt};
      fn.arg_data_only = {true};
      fn.results = {kReal};
      fn.body.push_back(
          if_stmt(pw::call("Leq__", kInt, {pw::var("n", kInt), pw::lit_int(1)}),
                  {return_stmt(pw::lit_real(1.0))}));
      fn.body.push_back(return_stmt(pw::call(
          "Times__", kReal,
          {pw::var("n", kInt),
           user_fn_call("fact",
                        {pw::call("Minus__", kInt,
                                  {pw::var("n", kInt), pw::lit_int(1)})})})));
      prog.fun_defs.push_back(std::move(fn));
      prog.log_prob.push_back(target_pe(pw::call(
          "Times__", kReal,
          {user_fn_call("fact", {pw::lit_int(6)}), param_var("theta")})));
      CompiledModel cm = compile_model(pw::write_portable(prog), DataMap());
      check(count_call_udf(cm) == 0,
            "speculative inline: fact(6) emits zero CallUdf ops");
      double grad = 0.0;
      const double lp = eval_lp_grad(cm, 1.5, &grad);
      check(std::abs(lp - 1080.0) < 1e-10 && std::abs(grad - 720.0) < 1e-10,
            "speculative inline: fact(6) * 1.5 matches value and grad");
    }

    // 4b. Exponential fib(15) * theta hits max_ops=512 -> rolls back cleanly
    //     and falls back to CallUdf with exact value and grad (610).
    {
      mir::Program prog = base_program("theta");
      mir::FunDef fn;
      fn.name = "fib";
      fn.arg_names = {"n", "x"};
      fn.arg_views = {kInt, kReal};
      fn.arg_data_only = {true, false};
      fn.results = {kReal};
      fn.body.push_back(if_stmt(
          pw::call("Leq__", kInt, {pw::var("n", kInt), pw::lit_int(1)}),
          {return_stmt(pw::call("Times__", kReal,
                                {pw::var("n", kInt), param_var("x")}))}));
      fn.body.push_back(return_stmt(pw::call(
          "Plus__", kReal,
          {user_fn_call("fib", {pw::call("Minus__", kInt,
                                         {pw::var("n", kInt), pw::lit_int(1)}),
                                param_var("x")}),
           user_fn_call("fib", {pw::call("Minus__", kInt,
                                         {pw::var("n", kInt), pw::lit_int(2)}),
                                param_var("x")})})));
      prog.fun_defs.push_back(std::move(fn));
      prog.log_prob.push_back(target_pe(
          user_fn_call("fib", {pw::lit_int(15), param_var("theta")})));
      CompiledModel cm = compile_model(pw::write_portable(prog), DataMap());
      check(
          count_call_udf(cm) > 0,
          "speculative inline: fib(15) hits op cap and falls back to CallUdf");
      double grad = 0.0;
      const double lp = eval_lp_grad(cm, 2.0, &grad);
      check(std::abs(lp - 1220.0) < 1e-10 && std::abs(grad - 610.0) < 1e-10,
            "speculative inline: fib(15) * 2.0 matches value and grad");
    }

    // 4c. Runtime-branch-guarded recursive call bails on runtime_ifs_ > 0.
    {
      mir::Program prog = base_program("theta");
      mir::FunDef fn;
      fn.name = "rec_mixed";
      fn.arg_names = {"n", "x"};
      fn.arg_views = {kInt, kReal};
      fn.arg_data_only = {true, false};
      fn.results = {kReal};
      fn.body.push_back(
          if_stmt(pw::call("Leq__", kInt, {pw::var("n", kInt), pw::lit_int(0)}),
                  {return_stmt(pw::lit_real(0.0))}));
      fn.body.push_back(if_stmt(
          pw::call("Greater__", kInt, {param_var("x"), pw::lit_real(0.0)}),
          {return_stmt(pw::call(
              "Plus__", kReal,
              {param_var("x"),
               user_fn_call("rec_mixed",
                            {pw::call("Minus__", kInt,
                                      {pw::var("n", kInt), pw::lit_int(1)}),
                             param_var("x")})}))}));
      fn.body.push_back(return_stmt(pw::lit_real(0.0)));
      prog.fun_defs.push_back(std::move(fn));
      prog.log_prob.push_back(target_pe(
          user_fn_call("rec_mixed", {pw::lit_int(5), param_var("theta")})));
      CompiledModel cm = compile_model(pw::write_portable(prog), DataMap());
      check(count_call_udf(cm) > 0,
            "speculative inline: runtime branch bails out to CallUdf");
      double grad = 0.0;
      const double lp = eval_lp_grad(cm, 3.0, &grad);
      check(std::abs(lp - 15.0) < 1e-12 && std::abs(grad - 5.0) < 1e-12,
            "speculative inline: rec_mixed(5, 3.0) matches value and grad");
    }

    // 4d. Mutual recursion shares depth budget: (8) inlines, (40) falls back.
    auto make_mutual = [&](int n_val) {
      mir::Program prog = base_program("theta");
      mir::FunDef fa;
      fa.name = "m_a";
      fa.arg_names = {"n", "x"};
      fa.arg_views = {kInt, kReal};
      fa.arg_data_only = {true, false};
      fa.results = {kReal};
      fa.body.push_back(
          if_stmt(pw::call("Leq__", kInt, {pw::var("n", kInt), pw::lit_int(0)}),
                  {return_stmt(pw::lit_real(0.0))}));
      fa.body.push_back(return_stmt(pw::call(
          "Plus__", kReal,
          {param_var("x"),
           user_fn_call("m_b", {pw::call("Minus__", kInt,
                                         {pw::var("n", kInt), pw::lit_int(1)}),
                                param_var("x")})})));
      mir::FunDef fb = fa;
      fb.name = "m_b";
      fb.body.clear();
      fb.body.push_back(
          if_stmt(pw::call("Leq__", kInt, {pw::var("n", kInt), pw::lit_int(0)}),
                  {return_stmt(pw::lit_real(0.0))}));
      fb.body.push_back(return_stmt(pw::call(
          "Plus__", kReal,
          {pw::call("Times__", kReal, {pw::lit_real(2.0), param_var("x")}),
           user_fn_call("m_a", {pw::call("Minus__", kInt,
                                         {pw::var("n", kInt), pw::lit_int(1)}),
                                param_var("x")})})));
      prog.fun_defs.push_back(std::move(fa));
      prog.fun_defs.push_back(std::move(fb));
      prog.log_prob.push_back(target_pe(
          user_fn_call("m_a", {pw::lit_int(n_val), param_var("theta")})));
      return prog;
    };
    {
      CompiledModel cm =
          compile_model(pw::write_portable(make_mutual(8)), DataMap());
      check(count_call_udf(cm) == 0,
            "speculative inline: mutual m_a(8, theta) emits zero CallUdf ops");
      double grad = 0.0;
      const double lp = eval_lp_grad(cm, 2.0, &grad);
      // 4*(1+2)*theta = 12*theta
      check(std::abs(lp - 24.0) < 1e-12 && std::abs(grad - 12.0) < 1e-12,
            "speculative inline: mutual m_a(8, 2.0) matches value and grad");
    }
    {
      CompiledModel cm =
          compile_model(pw::write_portable(make_mutual(40)), DataMap());
      check(count_call_udf(cm) > 0,
            "speculative inline: mutual m_a(40, theta) hits depth cap -> "
            "CallUdf");
      double grad = 0.0;
      const double lp = eval_lp_grad(cm, 2.0, &grad);
      // 20*(1+2)*theta = 60*theta
      check(std::abs(lp - 120.0) < 1e-12 && std::abs(grad - 60.0) < 1e-12,
            "speculative inline: mutual m_a(40, 2.0) matches value and grad");
    }

    auto if_else_stmt = [&](mir::Expr cond, std::vector<mir::Stmt> then_body,
                            std::vector<mir::Stmt> else_body) {
      mir::Stmt st;
      st.kind = mir::Stmt::IfElse;
      st.cond = std::move(cond);
      st.body.push_back(pw::block(std::move(then_body)));
      st.body.push_back(pw::block(std::move(else_body)));
      return st;
    };

    // 4e. Speculative bailout after setting integer value-set facts must roll
    // back value_sets_ cleanly so subsequent reused ValueIds carry no stale
    // singleton constants.
    {
      mir::Program prog = base_program("theta");
      mir::FunDef fn;
      fn.name = "rec_vset_bail";
      fn.arg_names = {"n", "x"};
      fn.arg_views = {kInt, kReal};
      fn.arg_data_only = {true, false};
      fn.results = {kReal};
      // Create a runtime int local k with value_set {1, 2} before bailing out
      // via a depth-exceeding recursive call (n = 35 > 32).
      mir::Stmt dk;
      dk.kind = mir::Stmt::Decl;
      dk.decl_id = "k";
      dk.decl_type.base = "SInt";
      fn.body.push_back(dk);
      mir::Stmt set1;
      set1.kind = mir::Stmt::Assignment;
      set1.lhs = "k";
      set1.rhs = pw::lit_int(1);
      mir::Stmt set2 = set1;
      set2.rhs = pw::lit_int(2);
      fn.body.push_back(if_else_stmt(
          pw::call("Greater__", kInt, {param_var("x"), pw::lit_real(0.0)}),
          {set1}, {set2}));
      fn.body.push_back(if_stmt(
          pw::call("Leq__", kInt, {pw::var("n", kInt), pw::lit_int(0)}),
          {return_stmt(pw::call("Plus__", kReal,
                                {param_var("x"), pw::var("k", kInt)}))}));
      fn.body.push_back(return_stmt(pw::call(
          "Plus__", kReal,
          {pw::var("k", kInt),
           user_fn_call(
               "rec_vset_bail",
               {pw::call("Minus__", kInt, {pw::var("n", kInt), pw::lit_int(1)}),
                param_var("x")})})));
      prog.fun_defs.push_back(std::move(fn));
      prog.log_prob.push_back(target_pe(user_fn_call(
          "rec_vset_bail", {pw::lit_int(35), param_var("theta")})));
      // Follow with a fresh runtime integer branch that reuses rolled-back IDs.
      mir::Stmt dj = dk;
      dj.decl_id = "j";
      prog.log_prob.push_back(dj);
      mir::Stmt jset1 = set1;
      jset1.lhs = "j";
      jset1.rhs = pw::lit_int(10);
      mir::Stmt jset2 = set1;
      jset2.lhs = "j";
      jset2.rhs = pw::lit_int(20);
      prog.log_prob.push_back(if_else_stmt(
          pw::call("Greater__", kInt, {param_var("theta"), pw::lit_real(0.0)}),
          {jset1}, {jset2}));
      prog.log_prob.push_back(target_pe(pw::var("j", kInt)));

      CompiledModel cm = compile_model(pw::write_portable(prog), DataMap());
      check(count_call_udf(cm) > 0,
            "speculative inline: rec_vset_bail(35) bails out to CallUdf");
      Executor ex(std::move(cm.program));
      double g_pos = 0.0, g_neg = 0.0;
      ex.params_data()[0] = 2.0;
      const double lp_pos = ex.gradient(&g_pos);
      ex.params_data()[0] = -2.0;
      const double lp_neg = ex.gradient(&g_neg);
      // theta=2 > 0: k=1 -> 35*1 + (2+1) = 38; j=10 -> total 48, grad=1.
      // theta=-2 <= 0: k=2 -> 35*2 + (-2+2) = 70; j=20 -> total 90, grad=1.
      check(std::abs(lp_pos - 48.0) < 1e-12 && std::abs(g_pos - 1.0) < 1e-12 &&
                std::abs(lp_neg - 90.0) < 1e-12 &&
                std::abs(g_neg - 1.0) < 1e-12,
            "speculative inline: value_sets rollback leaves no stale "
            "constants");
    }

    // 4f. Post-unwind op budget: a recursion that stays within depth <= 32
    // while descending but emits > 512 ops on unwind must still bail out to
    // CallUdf.
    {
      mir::Program prog = base_program("theta");
      mir::FunDef fn;
      fn.name = "rec_heavy_unwind";
      fn.arg_names = {"n", "x"};
      fn.arg_views = {kInt, kReal};
      fn.arg_data_only = {true, false};
      fn.results = {kReal};
      fn.body.push_back(
          if_stmt(pw::call("Leq__", kInt, {pw::var("n", kInt), pw::lit_int(0)}),
                  {return_stmt(param_var("x"))}));
      mir::Stmt dv;
      dv.kind = mir::Stmt::Decl;
      dv.decl_id = "v";
      dv.decl_type.base = "SReal";
      dv.has_init = true;
      dv.init = user_fn_call(
          "rec_heavy_unwind",
          {pw::call("Minus__", kInt, {pw::var("n", kInt), pw::lit_int(1)}),
           param_var("x")});
      fn.body.push_back(dv);
      // Emit ~30 ops per unwind frame * 25 frames = ~750 ops > 512 budget.
      for (int k = 0; k < 30; ++k) {
        mir::Stmt asg;
        asg.kind = mir::Stmt::Assignment;
        asg.lhs = "v";
        asg.rhs = pw::call("Plus__", kReal,
                           {pw::var("v", kReal),
                            pw::call("sin", kReal, {pw::var("v", kReal)})});
        fn.body.push_back(asg);
      }
      fn.body.push_back(return_stmt(pw::var("v", kReal)));
      prog.fun_defs.push_back(std::move(fn));
      prog.log_prob.push_back(target_pe(user_fn_call(
          "rec_heavy_unwind", {pw::lit_int(25), param_var("theta")})));
      CompiledModel cm = compile_model(pw::write_portable(prog), DataMap());
      check(count_call_udf(cm) > 0,
            "speculative inline: heavy post-unwind ops exceed 512 budget -> "
            "CallUdf");
      double grad = 0.0;
      const double lp = eval_lp_grad(cm, 0.5, &grad);
      check(std::isfinite(lp) && std::isfinite(grad),
            "speculative inline: heavy unwind CallUdf fallback evaluates "
            "finitely");
    }
  }

  // Direct unit tests for ir::prune_additive_terms (P1 #5).
  {
    auto eval_fn = [](ir::Module& m, uint32_t fn,
                      const std::vector<double>& args) -> double {
      ir::layout_values(m);
      std::vector<double> vals((size_t)m.n_vals, 0.0);
      const auto& params = m.functions[fn].params;
      for (size_t i = 0; i < args.size(); ++i)
        vals[(size_t)m.val_offset[params[i].v]] = args[i];
      ir::IrFrame frame;
      frame.vals = vals.data();
      frame.n_vals = m.n_vals;
      frame.pool = m.pool.data();
      const int32_t rc = ir::interpret(m, fn, frame);
      check(rc == 0, "prune_additive_terms test interpret rc == 0");
      return vals[(size_t)m.val_offset[m.functions[fn].results[0].v]];
    };

    // (a) For accumulator rewrite: drops data init and data loop delta,
    // keeps active init and active loop delta.
    {
      ir::Module m;
      ir::Builder b(m);
      const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
      const ir::ValueId p = b.param(ir::Type::scalar(), true, true);
      const ir::ValueId d = b.param(ir::Type::scalar(), false, false);
      const size_t start = m.region(b.current_region()).ops.size();
      const ir::ValueId init = b.binary(ir::BinaryOp::Add, d, p);
      const ir::ValueId lo = b.constant_i32(1);
      const ir::ValueId hi = b.constant_i32(3);
      const auto outs = b.for_loop(
          lo, hi, {init}, [&](ir::ValueId, const std::vector<ir::ValueId>& c) {
            const ir::ValueId d_term = b.binary(ir::BinaryOp::Mul, d, d);
            const ir::ValueId p_term = b.binary(ir::BinaryOp::Mul, p, p);
            const ir::ValueId delta =
                b.binary(ir::BinaryOp::Add, d_term, p_term);
            return std::vector<ir::ValueId>{
                b.binary(ir::BinaryOp::Add, c[0], delta)};
          });
      const ir::ValueId pruned =
          ir::prune_additive_terms(m, b, start, outs[0], {{p, 1u}, {d, 2u}}, 1u,
                                   ir::AdditivePruneMode::DropIfDisjoint);
      check(pruned.valid(), "prune For: result valid");
      b.set_results({pruned});
      ir::VerifyError err;
      check(ir::verify_module(m, ir::IrStage::High, &err),
            "prune For: verify OK (" + err.message + ")");
      const double got = eval_fn(m, fn, {2.0, 10.0});
      // Expected: p + 3 * p^2 = 2 + 12 = 14 (d=10 and 3*d^2=300 dropped).
      check(std::abs(got - 14.0) < 1e-12,
            "prune For: got " + std::to_string(got) + " want 14");
    }

    // (b) If arm yield rewrite: drops data terms in both arms.
    {
      ir::Module m;
      ir::Builder b(m);
      const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
      const ir::ValueId p = b.param(ir::Type::scalar(), true, true);
      const ir::ValueId d = b.param(ir::Type::scalar(), false, false);
      const size_t start = m.region(b.current_region()).ops.size();
      const ir::ValueId cond = b.cmp(ir::CmpOp::Gt, d, b.constant(0.0));
      const auto outs = b.if_else(
          cond,
          [&]() {
            return std::vector<ir::ValueId>{
                b.binary(ir::BinaryOp::Add, b.binary(ir::BinaryOp::Mul, d, d),
                         b.binary(ir::BinaryOp::Mul, p, b.constant(2.0)))};
          },
          [&]() {
            return std::vector<ir::ValueId>{
                b.binary(ir::BinaryOp::Add, d,
                         b.binary(ir::BinaryOp::Mul, p, b.constant(3.0)))};
          });
      const ir::ValueId pruned =
          ir::prune_additive_terms(m, b, start, outs[0], {{p, 1u}, {d, 2u}}, 1u,
                                   ir::AdditivePruneMode::DropIfDisjoint);
      check(pruned.valid(), "prune If: result valid");
      b.set_results({pruned});
      ir::VerifyError err;
      check(ir::verify_module(m, ir::IrStage::High, &err),
            "prune If: verify OK (" + err.message + ")");
      const double got_t = eval_fn(m, fn, {2.0, 5.0});
      const double got_f = eval_fn(m, fn, {2.0, -5.0});
      check(std::abs(got_t - 4.0) < 1e-12 && std::abs(got_f - 6.0) < 1e-12,
            "prune If: arms match active-only terms");
    }

    // (c) Hoist into root region: lp = (p + d1) - p2; if (cond) lp += active.
    // The pruned (p - p2) must be hoisted into root_r BEFORE the If op so SSA
    // dominance holds.
    {
      ir::Module m;
      ir::Builder b(m);
      const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
      const ir::ValueId p = b.param(ir::Type::scalar(), true, true);
      const ir::ValueId p2 = b.param(ir::Type::scalar(), true, true);
      const ir::ValueId d1 = b.param(ir::Type::scalar(), false, false);
      const size_t start = m.region(b.current_region()).ops.size();
      const ir::ValueId lp0 =
          b.binary(ir::BinaryOp::Sub, b.binary(ir::BinaryOp::Add, p, d1), p2);
      const ir::ValueId cond = b.cmp(ir::CmpOp::Gt, d1, b.constant(0.0));
      const auto outs = b.if_else(
          cond,
          [&]() {
            const ir::ValueId active = b.binary(ir::BinaryOp::Mul, p, p2);
            return std::vector<ir::ValueId>{
                b.binary(ir::BinaryOp::Add, lp0, active)};
          },
          [&]() { return std::vector<ir::ValueId>{lp0}; });
      const ir::ValueId pruned = ir::prune_additive_terms(
          m, b, start, outs[0], {{p, 1u}, {p2, 2u}, {d1, 4u}}, 3u,
          ir::AdditivePruneMode::DropIfDisjoint);
      check(pruned.valid(), "prune hoist: result valid");
      b.set_results({pruned});
      ir::VerifyError err;
      check(ir::verify_module(m, ir::IrStage::High, &err),
            "prune hoist: verify OK (" + err.message + ")");
      const double got_t = eval_fn(m, fn, {5.0, 2.0, 100.0});
      const double got_f = eval_fn(m, fn, {5.0, 2.0, -100.0});
      // True arm: (5 - 2) + 5*2 = 13. False arm: 5 - 2 = 3 (d1 dropped).
      check(std::abs(got_t - 13.0) < 1e-12 && std::abs(got_f - 3.0) < 1e-12,
            "prune hoist: got_t=" + std::to_string(got_t) +
                " got_f=" + std::to_string(got_f));
    }

    // (d) Keep terms with non-finite constants: -inf + active and -inf + data
    // must keep -inf under DropIfDisjoint.
    {
      ir::Module m;
      ir::Builder b(m);
      const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
      const ir::ValueId p = b.param(ir::Type::scalar(), true, true);
      const ir::ValueId d = b.param(ir::Type::scalar(), false, false);
      const size_t start = m.region(b.current_region()).ops.size();
      const ir::ValueId ninf =
          b.constant(-std::numeric_limits<double>::infinity());
      const ir::ValueId sum =
          b.binary(ir::BinaryOp::Add, b.binary(ir::BinaryOp::Add, ninf, d), p);
      const ir::ValueId pruned =
          ir::prune_additive_terms(m, b, start, sum, {{p, 1u}, {d, 2u}}, 1u,
                                   ir::AdditivePruneMode::DropIfDisjoint);
      check(pruned.valid(), "prune nonfinite: result valid");
      b.set_results({pruned});
      ir::VerifyError err;
      check(ir::verify_module(m, ir::IrStage::High, &err),
            "prune nonfinite: verify OK (" + err.message + ")");
      const double got = eval_fn(m, fn, {2.0, 10.0});
      check(std::isinf(got) && got < 0.0,
            "prune nonfinite: -inf kept (got " + std::to_string(got) + ")");
    }

    // (e) Exact complement partition for For: once (DropIfTouches) + loop
    // (DropIfDisjoint) == base for lp = a_once + b_loop; for (...) lp +=
    // c_loop.
    {
      auto run_for_case = [&](std::optional<ir::AdditivePruneMode> mode) {
        ir::Module m;
        ir::Builder b(m);
        const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
        const ir::ValueId a_once = b.param(ir::Type::scalar(), false, false);
        const ir::ValueId b_loop = b.param(ir::Type::scalar(), true, true);
        const ir::ValueId c_loop = b.param(ir::Type::scalar(), true, true);
        const size_t start = m.region(b.current_region()).ops.size();
        const ir::ValueId init = b.binary(ir::BinaryOp::Add, a_once, b_loop);
        const auto outs = b.for_loop(
            b.constant_i32(1), b.constant_i32(4), {init},
            [&](ir::ValueId, const std::vector<ir::ValueId>& carried) {
              return std::vector<ir::ValueId>{
                  b.binary(ir::BinaryOp::Add, carried[0], c_loop)};
            });
        ir::ValueId out = outs[0];
        if (mode) {
          out = ir::prune_additive_terms(
              m, b, start, out, {{a_once, 1u}, {b_loop, 2u}, {c_loop, 4u}}, 6u,
              *mode);
          check(out.valid(), "prune for partition: result valid");
        }
        b.set_results({out});
        ir::VerifyError err;
        check(ir::verify_module(m, ir::IrStage::High, &err),
              "prune for partition: verify OK (" + err.message + ")");
        return eval_fn(m, fn, {7.0, 3.0, 2.0});
      };
      const double base = run_for_case(std::nullopt);
      const double loop = run_for_case(ir::AdditivePruneMode::DropIfDisjoint);
      const double once = run_for_case(ir::AdditivePruneMode::DropIfTouches);
      // base = 7 + 3 + 4*2 = 18; loop = 3 + 4*2 = 11; once = 7.
      check(std::abs(loop - 11.0) < 1e-12 && std::abs(once - 7.0) < 1e-12 &&
                std::abs((once + loop) - base) < 1e-12,
            "prune for partition: once=" + std::to_string(once) + " loop=" +
                std::to_string(loop) + " base=" + std::to_string(base));
    }

    // (f) Dominance when a root value is pruned both at root (after an If) and
    // inside an If arm: rebuilt op is placed directly after its original def.
    {
      ir::Module m;
      ir::Builder b(m);
      const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
      const ir::ValueId p = b.param(ir::Type::scalar(), true, true);
      const ir::ValueId p2 = b.param(ir::Type::scalar(), true, true);
      const ir::ValueId d = b.param(ir::Type::scalar(), false, false);
      const size_t start = m.region(b.current_region()).ops.size();
      const ir::ValueId shared =
          b.binary(ir::BinaryOp::Sub, b.binary(ir::BinaryOp::Add, p, d), p2);
      const ir::ValueId cond = b.cmp(ir::CmpOp::Gt, d, b.constant(0.0));
      const auto outs = b.if_else(
          cond,
          [&]() {
            return std::vector<ir::ValueId>{
                b.binary(ir::BinaryOp::Add, shared, p)};
          },
          [&]() { return std::vector<ir::ValueId>{shared}; });
      const ir::ValueId total = b.binary(ir::BinaryOp::Add, shared, outs[0]);
      const ir::ValueId pruned = ir::prune_additive_terms(
          m, b, start, total, {{p, 1u}, {p2, 2u}, {d, 4u}}, 3u,
          ir::AdditivePruneMode::DropIfDisjoint);
      check(pruned.valid(), "prune shared dominance: result valid");
      b.set_results({pruned});
      ir::VerifyError err;
      check(ir::verify_module(m, ir::IrStage::High, &err),
            "prune shared dominance: verify OK (" + err.message + ")");
      const double got_t = eval_fn(m, fn, {5.0, 2.0, 10.0});
      const double got_f = eval_fn(m, fn, {5.0, 2.0, -10.0});
      // shared' = 5 - 2 = 3. True: 3 + (3 + 5) = 11. False: 3 + 3 = 6.
      check(std::abs(got_t - 11.0) < 1e-12 && std::abs(got_f - 6.0) < 1e-12,
            "prune shared dominance: got_t=" + std::to_string(got_t) +
                " got_f=" + std::to_string(got_f));
    }
  }

  // StanLIR FnMakeArray / FnMakeRowVec shape validation (no heap OOB read or
  // silent truncation on ragged elements) and valid nested/mixed literals.
  {
    namespace pw = stanli::portable_writer;
    const mir::UnsizedView kRowVec{0, mir::UnsizedLeaf::RowVector};
    const mir::UnsizedView kMat{0, mir::UnsizedLeaf::Matrix};
    const mir::UnsizedView kIntArr1{1, mir::UnsizedLeaf::Int};
    const mir::UnsizedView kIntArr2{2, mir::UnsizedLeaf::Int};
    const mir::UnsizedView kMatArr1{1, mir::UnsizedLeaf::Matrix};

    struct Entry {
      ir::OuterValue view;
      std::vector<double> vals;
    };
    std::map<std::string, Entry> env;
    auto make_internal = [](const std::string& name, mir::UnsizedView view,
                            std::vector<mir::Expr> args) {
      mir::Expr e = pw::call(name, view, std::move(args));
      e.fn_lib = mir::Expr::Lib::Internal;
      return e;
    };
    auto set_rowvec = [&](const std::string& name, std::vector<double> r) {
      ir::OuterValue v;
      v.kind = ViewKind::RowVector;
      v.len = (int64_t)r.size();
      v.active = false;
      v.static_var = false;
      env[name] = {v, std::move(r)};
    };
    auto set_mat = [&](const std::string& name, std::vector<double> r,
                       int64_t rows, int64_t cols) {
      ir::OuterValue v;
      v.kind = ViewKind::Matrix;
      v.rows = rows;
      v.cols = cols;
      v.len = rows * cols;
      v.active = false;
      v.static_var = false;
      env[name] = {v, std::move(r)};
    };
    auto eval_expr = [&](const mir::Expr& e) {
      ir::EvalExprOptions opts;
      opts.bind_data = [&](const std::string& name, ir::OuterValue* view,
                           std::vector<double>* vals) {
        auto it = env.find(name);
        if (it == env.end()) return false;
        *view = it->second.view;
        *vals = it->second.vals;
        return true;
      };
      return ir::eval_mir_expr(e, opts);
    };
    auto rejects_shape = [&](const mir::Expr& e) {
      try {
        const auto r = eval_expr(e);
        return !r.ok;
      } catch (const std::invalid_argument&) {
        return true;
      }
    };

    set_rowvec("rv2", {1.0, 2.0});
    set_rowvec("rv3", {3.0, 4.0, 5.0});
    set_mat("m2x3", {1, 2, 3, 4, 5, 6}, 2, 3);
    set_mat("m3x2", {1, 2, 3, 4, 5, 6}, 3, 2);

    // (1) [a, b] with size(a) < size(b) (previously heap OOB read)
    check(rejects_shape(make_internal(
              "FnMakeRowVec", kMat,
              {pw::var("rv2", kRowVec), pw::var("rv3", kRowVec)})),
          "FnMakeRowVec rejects ragged rows (shorter then longer)");

    // (2) [a, b] with size(a) > size(b) (previously silent truncation)
    check(rejects_shape(make_internal(
              "FnMakeRowVec", kMat,
              {pw::var("rv3", kRowVec), pw::var("rv2", kRowVec)})),
          "FnMakeRowVec rejects ragged rows (longer then shorter)");

    // (3) Ragged int array literals {{1, 2}, {3, 4, 5}} and {{1, 2, 3}, {4, 5}}
    mir::Expr iarr2 = make_internal("FnMakeArray", kIntArr1,
                                    {pw::lit_int(1), pw::lit_int(2)});
    mir::Expr iarr3 =
        make_internal("FnMakeArray", kIntArr1,
                      {pw::lit_int(3), pw::lit_int(4), pw::lit_int(5)});
    check(rejects_shape(make_internal("FnMakeArray", kIntArr2, {iarr2, iarr3})),
          "FnMakeArray rejects ragged int array {{1, 2}, {3, 4, 5}}");
    check(rejects_shape(make_internal("FnMakeArray", kIntArr2, {iarr3, iarr2})),
          "FnMakeArray rejects ragged int array {{3, 4, 5}, {1, 2}}");

    // (4) {M_2x3, M_3x2} equal element count but mismatched shapes
    check(rejects_shape(
              make_internal("FnMakeArray", kMatArr1,
                            {pw::var("m2x3", kMat), pw::var("m3x2", kMat)})),
          "FnMakeArray rejects {M_2x3, M_3x2} shape mismatch");

    // (4b) Mixed scalar and non-scalar elements
    check(rejects_shape(
              make_internal("FnMakeArray", kIntArr2, {pw::lit_int(1), iarr2})),
          "FnMakeArray rejects mixed scalar then container");
    check(rejects_shape(
              make_internal("FnMakeArray", kIntArr2, {iarr2, pw::lit_int(1)})),
          "FnMakeArray rejects mixed container then scalar");

    // (5) Positive tests: valid rectangular nested int array, matrix, and mixed
    // int/real matrix literals.
    {
      mir::Expr row0 =
          make_internal("FnMakeArray", kIntArr1,
                        {pw::lit_int(1), pw::lit_int(2), pw::lit_int(3)});
      mir::Expr row1 =
          make_internal("FnMakeArray", kIntArr1,
                        {pw::lit_int(4), pw::lit_int(5), pw::lit_int(6)});
      const auto v =
          eval_expr(make_internal("FnMakeArray", kIntArr2, {row0, row1}));
      check(v.ok && v.view.is_int &&
                v.view.dims == std::vector<int64_t>({2, 3}) &&
                stanli::serialized_container_order(v.values, {2, 3}, 2) ==
                    std::vector<double>({1, 4, 2, 5, 3, 6}),
            "FnMakeArray rectangular int array preserves dims and order");
    }
    {
      set_rowvec("rv2b", {3.5, 4.5});
      const auto v = eval_expr(
          make_internal("FnMakeRowVec", kMat,
                        {pw::var("rv2", kRowVec), pw::var("rv2b", kRowVec)}));
      check(v.ok && !v.view.is_int && v.view.rows == 2 && v.view.cols == 2 &&
                v.values == std::vector<double>({1.0, 3.5, 2.0, 4.5}),
            "FnMakeRowVec valid matrix literal");
    }
    {
      mir::Expr irow = make_internal("FnMakeRowVec", kRowVec,
                                     {pw::lit_int(1), pw::lit_int(2)});
      mir::Expr rrow = make_internal("FnMakeRowVec", kRowVec,
                                     {pw::lit_real(3.5), pw::lit_real(4.5)});
      const auto v1 =
          eval_expr(make_internal("FnMakeRowVec", kMat, {irow, rrow}));
      check(v1.ok && !v1.view.is_int && v1.view.rows == 2 &&
                v1.view.cols == 2 &&
                v1.values == std::vector<double>({1.0, 3.5, 2.0, 4.5}),
            "FnMakeRowVec mixed int-then-real matrix literal");
      const auto v2 =
          eval_expr(make_internal("FnMakeRowVec", kMat, {rrow, irow}));
      check(v2.ok && !v2.view.is_int && v2.view.rows == 2 &&
                v2.view.cols == 2 &&
                v2.values == std::vector<double>({3.5, 1.0, 4.5, 2.0}),
            "FnMakeRowVec mixed real-then-int matrix literal");
    }
    {
      set_mat("m2x3_b", {10, 20, 30, 40, 50, 60}, 2, 3);
      const auto v = eval_expr(
          make_internal("FnMakeArray", kMatArr1,
                        {pw::var("m2x3", kMat), pw::var("m2x3_b", kMat)}));
      check(v.ok && !v.view.is_int &&
                v.view.dims == std::vector<int64_t>({2, 2, 3}) &&
                stanli::serialized_container_order(v.values, {2, 2, 3}, 1) ==
                    std::vector<double>(
                        {1, 10, 2, 20, 3, 30, 4, 40, 5, 50, 6, 60}),
            "FnMakeArray valid array of 2x3 matrices preserves exact cells");
    }
    {
      // Empty [] and matching zero-sized containers {matrix[0, 3], matrix[0,
      // 3]}.
      const auto empty_rv =
          eval_expr(make_internal("FnMakeRowVec", kRowVec, {}));
      check(empty_rv.ok && !empty_rv.view.is_int && empty_rv.values.empty() &&
                empty_rv.view.len == 0,
            "FnMakeRowVec empty [] has len 0 and is real");
      set_mat("m0x3", {}, 0, 3);
      const auto zarr = eval_expr(
          make_internal("FnMakeArray", kMatArr1,
                        {pw::var("m0x3", kMat), pw::var("m0x3", kMat)}));
      check(zarr.ok && !zarr.view.is_int && zarr.values.empty() &&
                zarr.view.dims == std::vector<int64_t>({2, 0, 3}),
            "FnMakeArray matching zero-sized matrices preserves dims {2,0,3}");
    }
    {
      // Scaling a 1-element row_vector literal of LitInt must stay real
      // (2500000000.0), never wrapping via 32-bit integer multiply.
      mir::Expr rv1 =
          make_internal("FnMakeRowVec", kRowVec, {pw::lit_int(50000)});
      mir::Expr scaled =
          pw::call("Times__", kRowVec, {pw::lit_int(50000), rv1});
      const auto v = eval_expr(scaled);
      check(v.ok && !v.view.is_int && v.view.len == 1 && v.values.size() == 1 &&
                v.values[0] == 2500000000.0,
            "StanLIR 50000 * [50000] stays real 2500000000.0");
    }
  }

  // Signed-overflow-free integer arithmetic in StanLIR lowering
  // (constant-folded and runtime): abs(INT_MIN), INT_MAX + 1, INT_MIN - 1,
  // 50000 * 50000, -INT_MIN.
  {
    namespace pw = stanli::portable_writer;
    const mir::UnsizedView kInt{0, mir::UnsizedLeaf::Int};
    const mir::UnsizedView kReal{0, mir::UnsizedLeaf::Real};
    const int kMin = std::numeric_limits<int>::min();
    const int kMax = std::numeric_limits<int>::max();

    auto check_int_val = [&](const char* label, const mir::Expr& e, int want) {
      const auto v = ir::eval_mir_expr(e, ir::EvalExprOptions{});
      check(v.ok && v.view.is_int && v.values.size() == 1 &&
                v.values[0] == (double)want,
            std::string("StanLIR ") + label + " wraps cleanly");
    };

    check_int_val("abs(INT_MIN)", pw::call("abs", kInt, {pw::lit_int(kMin)}),
                  kMin);
    check_int_val("INT_MAX + 1",
                  pw::call("Plus__", kInt, {pw::lit_int(kMax), pw::lit_int(1)}),
                  kMin);
    check_int_val(
        "INT_MIN - 1",
        pw::call("Minus__", kInt, {pw::lit_int(kMin), pw::lit_int(1)}), kMax);
    check_int_val(
        "50000 * 50000",
        pw::call("Times__", kInt, {pw::lit_int(50000), pw::lit_int(50000)}),
        stanli::int_arith(stanli::IntOp::Mul, 50000, 50000));
    check_int_val("-INT_MIN", pw::call("PMinus__", kInt, {pw::lit_int(kMin)}),
                  kMin);

    // Uninitialized int local defaults to INT_MIN; abs(uninit) wraps cleanly.
    {
      mir::Stmt decl_u;
      decl_u.kind = mir::Stmt::Decl;
      decl_u.decl_id = "u";
      decl_u.decl_type.base = "SInt";
      mir::Stmt decl_res;
      decl_res.kind = mir::Stmt::Decl;
      decl_res.decl_id = "res";
      decl_res.decl_type.base = "SInt";
      mir::Stmt assign_res;
      assign_res.kind = mir::Stmt::Assignment;
      assign_res.lhs = "res";
      assign_res.rhs = pw::call("abs", kInt, {pw::var("u", kInt)});
      const std::vector<mir::Stmt> body{decl_u, decl_res, assign_res};
      const auto pr = ir::lower_mir_prepare_data(body, 0, body.size(),
                                                 ir::PrepareDataOptions{});
      bool ok = pr.ok;
      double got = 0.0;
      if (pr.ok) {
        std::vector<double> flat_out;
        if (pr.needs_run && pr.program) {
          flat_out.resize((size_t)pr.program->n_outputs());
          ir::StanLirRunner run(pr.program, false);
          run.forward_values(nullptr,
                             flat_out.empty() ? nullptr : flat_out.data());
        }
        int64_t pos = 0;
        std::vector<int64_t> offsets;
        if (pr.program) {
          for (const auto& o : pr.program->outs) {
            offsets.push_back(pos);
            pos += o.len;
          }
        }
        ok = false;
        for (const auto& o : pr.outputs) {
          if (o.name == "res") {
            got = o.known
                      ? o.known_values.at(0)
                      : flat_out.at((size_t)offsets[(size_t)o.output_index]);
            ok = o.view.is_int && got == (double)kMin;
          }
        }
      }
      check(ok, "StanLIR abs(uninit int local) wraps cleanly");
    }

    // Constant-folded and genuinely runtime (branch-selected) abs(INT_MIN)
    // through StanLIR lowering and execution.
    {
      mir::Program prog;
      mir::SizedType int_st;
      int_st.base = "SInt";
      prog.input_vars.push_back({"x_int", int_st});

      mir::Stmt pdecl;
      pdecl.kind = mir::Stmt::Decl;
      pdecl.decl_id = "theta";
      pdecl.decl_type.base = "SReal";
      pdecl.decl_data_only = false;
      pdecl.has_init = true;
      pdecl.read_transform = mir::Transform{mir::Transform::Identity, {}};
      prog.log_prob.push_back(std::move(pdecl));

      mir::Expr theta_e = pw::var("theta", kReal);
      theta_e.data_only = false;
      mir::Expr folded_abs = pw::call("abs", kInt, {pw::lit_int(kMin)});
      // Select between x_int and 0 on a parameter condition so the operand to
      // abs() is genuinely unknown at compile time (must emit UnaryOp::IAbs).
      mir::Expr cond =
          pw::call("Greater__", kInt, {theta_e, pw::lit_real(0.0)});
      cond.data_only = false;
      mir::Expr dyn_int;
      dyn_int.kind = mir::Expr::TernaryIf;
      dyn_int.unsized = kInt;
      dyn_int.data_only = false;
      dyn_int.args = {cond, pw::var("x_int", kInt), pw::lit_int(0)};
      mir::Expr runtime_abs = pw::call("abs", kInt, {std::move(dyn_int)});
      runtime_abs.data_only = false;
      mir::Expr first = pw::call("Plus__", kReal, {theta_e, folded_abs});
      first.data_only = false;
      mir::Expr sum_e = pw::call("Plus__", kReal, {first, runtime_abs});
      sum_e.data_only = false;
      mir::Stmt st;
      st.kind = mir::Stmt::TargetPE;
      st.target = std::move(sum_e);
      prog.log_prob.push_back(std::move(st));

      DataMap d;
      d.set_int("x_int", kMin);
      CompiledModel cm = compile_model(pw::write_portable(prog), d);
      bool saw_iabs = false;
      const auto& mod = *cm.program.program->module;
      for (uint32_t i = 0; i < mod.num_ops(); ++i) {
        const auto op = mod.op(stanli::ir::OpId{i});
        if (op.kind == stanli::ir::OpKind::Unary &&
            (stanli::ir::UnaryOp)op.sub == stanli::ir::UnaryOp::IAbs)
          saw_iabs = true;
      }
      check(saw_iabs, "runtime abs(INT_MIN) emits UnaryOp::IAbs (not folded)");
      Executor ex(std::move(cm.program));
      ex.params_data()[0] = 0.5;
      double grad = 0.0;
      const double lp = ex.gradient(&grad);
      expect_eq("StanLIR folded + runtime abs(INT_MIN)", lp,
                0.5 + (double)kMin + (double)kMin);
      expect_eq("StanLIR folded + runtime abs(INT_MIN) grad", grad, 1.0);
    }
  }

  // Container and tuple-with-container returned from inside a while or
  // runtime-bound for loop (value + AD vs FD on interp and JIT, plus
  // mismatched-shape rejection).
  {
    namespace pw = stanli::portable_writer;
    const mir::UnsizedView kReal{0, mir::UnsizedLeaf::Real};
    const mir::UnsizedView kInt{0, mir::UnsizedLeaf::Int};
    const mir::UnsizedView kVector{0, mir::UnsizedLeaf::Vector};
    auto mk_decl = [](const std::string& id, const std::string& base,
                      std::vector<int> dims = {}, bool data_only = false) {
      mir::Stmt s;
      s.kind = mir::Stmt::Decl;
      s.decl_id = id;
      s.decl_type.base = base;
      for (int d : dims) s.decl_type.dims.push_back(pw::lit_int(d));
      s.decl_data_only = data_only;
      return s;
    };
    auto mk_param = [](const std::string& id) {
      mir::Stmt s;
      s.kind = mir::Stmt::Decl;
      s.decl_id = id;
      s.decl_type.base = "SReal";
      s.decl_data_only = false;
      s.has_init = true;
      s.read_transform = mir::Transform{mir::Transform::Identity, {}};
      return s;
    };
    auto mk_assign = [](const std::string& lhs, mir::Expr rhs) {
      mir::Stmt s;
      s.kind = mir::Stmt::Assignment;
      s.lhs = lhs;
      s.rhs = std::move(rhs);
      return s;
    };
    auto mk_ret = [](mir::Expr val) {
      mir::Stmt s;
      s.kind = mir::Stmt::Return;
      s.has_init = true;
      s.rhs = std::move(val);
      return s;
    };
    auto mk_tret = [](std::vector<mir::Expr> vals) {
      mir::Stmt s;
      s.kind = mir::Stmt::Return;
      s.fn_args = std::move(vals);
      return s;
    };
    auto mk_target = [](mir::Expr e) {
      mir::Stmt s;
      s.kind = mir::Stmt::TargetPE;
      s.target = std::move(e);
      return s;
    };
    auto mk_block = [](std::vector<mir::Stmt> body) {
      mir::Stmt s;
      s.kind = mir::Stmt::Block;
      s.body = std::move(body);
      return s;
    };
    auto mk_if = [&](mir::Expr cond, std::vector<mir::Stmt> body) {
      mir::Stmt s;
      s.kind = mir::Stmt::IfElse;
      s.cond = std::move(cond);
      s.body = {mk_block(std::move(body))};
      return s;
    };
    auto mk_while = [&](mir::Expr cond, std::vector<mir::Stmt> body) {
      mir::Stmt s;
      s.kind = mir::Stmt::While;
      s.cond = std::move(cond);
      s.body = {mk_block(std::move(body))};
      return s;
    };
    auto mk_for = [&](const std::string& lv, mir::Expr lo, mir::Expr hi,
                      std::vector<mir::Stmt> body) {
      mir::Stmt s;
      s.kind = mir::Stmt::For;
      s.loopvar = lv;
      s.lower = std::move(lo);
      s.upper = std::move(hi);
      s.body = {mk_block(std::move(body))};
      return s;
    };
    auto mk_user_call = [](const std::string& name, std::vector<mir::Expr> args,
                           mir::UnsizedView view) {
      mir::Expr e;
      e.kind = mir::Expr::FunApp;
      e.fn_lib = mir::Expr::Lib::UserDefined;
      e.name = name;
      e.args = std::move(args);
      e.unsized = view;
      e.data_only = false;
      return e;
    };
    auto run_lp_grad = [&](const mir::Program& prog, const DataMap& data,
                           const std::vector<double>& x, double want_lp,
                           const std::vector<double>& want_g,
                           const std::string& label) {
      for (int jit = 0; jit < 2; ++jit) {
        if (jit && !ir::jit_available()) continue;
        if (jit) {
          test_unsetenv("STANLI_DISABLE_JIT");
          test_setenv("STANLI_JIT_FORCE", "1");
          test_setenv("STANLI_JIT_SYNC", "1");
        } else {
          test_setenv("STANLI_DISABLE_JIT", "1");
          test_unsetenv("STANLI_JIT_FORCE");
          test_unsetenv("STANLI_JIT_SYNC");
        }
        const CompiledModel cm = compile_model(pw::write_portable(prog), data);
        Executor ex(cm.program);
        for (size_t i = 0; i < x.size(); ++i) ex.params_data()[i] = x[i];
        std::vector<double> g(x.size(), 0.0);
        const double lp = ex.gradient(g.data());
        test_unsetenv("STANLI_DISABLE_JIT");
        test_unsetenv("STANLI_JIT_FORCE");
        test_unsetenv("STANLI_JIT_SYNC");
        const std::string tag = label + (jit ? " jit" : " interp");
        expect_eq(tag + " lp", lp, want_lp);
        for (size_t i = 0; i < x.size(); ++i)
          expect_eq(tag + " grad[" + std::to_string(i) + "]", g[i], want_g[i]);
      }
    };
    auto check_compile_error =
        [&](const mir::Program& prog, const DataMap& data,
            const std::string& needle, const std::string& label) {
          try {
            (void)compile_model(pw::write_portable(prog), data);
            check(false, label + " should have failed");
          } catch (const std::exception& e) {
            check(std::string(e.what()).find(needle) != std::string::npos,
                  label + " error: " + e.what());
          }
        };

    // 1. vector returned from inside a runtime while loop (both early exit
    //    and 0-trip fallback, plus AD gradient).
    {
      mir::FunDef f;
      f.name = "while_vec";
      f.arg_names = {"x", "n"};
      f.arg_views = {kReal, kInt};
      f.arg_data_only = {false, true};
      f.results = {kVector};
      mir::Expr k_var = pw::var("k", kInt);
      k_var.data_only = true;
      mir::Expr x_var = pw::var("x", kReal);
      x_var.data_only = false;
      mir::Expr n_var = pw::var("n", kInt);
      n_var.data_only = true;
      mir::Expr v_hit = pw::call(
          "rep_vector", kVector,
          {pw::call("Times__", kReal, {x_var, x_var}), pw::lit_int(2)});
      v_hit.data_only = false;
      mir::Expr v_miss =
          pw::call("rep_vector", kVector, {x_var, pw::lit_int(2)});
      v_miss.data_only = false;
      mir::Expr cond_hit =
          pw::call("Greater__", kInt, {x_var, pw::lit_real(0.0)});
      cond_hit.data_only = false;
      f.body = {mk_decl("k", "SInt", {}, true), mk_assign("k", pw::lit_int(0)),
                mk_while(pw::call("Less__", kInt, {k_var, n_var}),
                         {mk_assign("k", pw::call("Plus__", kInt,
                                                  {k_var, pw::lit_int(1)})),
                          mk_if(cond_hit, {mk_ret(v_hit)})}),
                mk_ret(v_miss)};

      mir::Program prog;
      prog.fun_defs = {f};
      mir::SizedType int_st;
      int_st.base = "SInt";
      prog.input_vars = {{"N", int_st}};
      mir::Expr theta_e = pw::var("theta", kReal);
      theta_e.data_only = false;
      mir::Expr n_in = pw::var("N", kInt);
      n_in.data_only = true;
      prog.log_prob = {
          mk_param("theta"),
          mk_target(
              pw::call("sum", kReal,
                       {mk_user_call("while_vec", {theta_e, n_in}, kVector)}))};
      DataMap d;
      d.set_int("N", 3);
      // theta = 2.0 > 0 -> returns [4, 4]', sum = 8, grad = 4*1 = 8
      run_lp_grad(prog, d, {2.0}, 8.0, {8.0}, "while_vec hit");
      // theta = -2.0 <= 0 -> falls through to [x, x]', sum = -4, grad = 2
      run_lp_grad(prog, d, {-2.0}, -4.0, {2.0}, "while_vec fallback");
      // 0-trip while loop (N = 0) -> falls through to [x, x]'
      DataMap d0;
      d0.set_int("N", 0);
      run_lp_grad(prog, d0, {2.0}, 4.0, {2.0}, "while_vec 0-trip");
    }

    // 2. vector returned from inside a runtime-bound for loop (upper bound
    //    depends on parameter cast/floor? Use runtime int local from if).
    {
      mir::FunDef f;
      f.name = "for_vec";
      f.arg_names = {"x"};
      f.arg_views = {kReal};
      f.arg_data_only = {false};
      f.results = {kVector};
      mir::Expr x_var = pw::var("x", kReal);
      x_var.data_only = false;
      mir::Expr n_var = pw::var("n", kInt);
      n_var.data_only = true;
      mir::Expr v_hit = pw::call(
          "rep_vector", kVector,
          {pw::call("Times__", kReal, {x_var, x_var}), pw::lit_int(2)});
      v_hit.data_only = false;
      mir::Expr v_miss =
          pw::call("rep_vector", kVector, {x_var, pw::lit_int(2)});
      v_miss.data_only = false;
      mir::Expr c_pos = pw::call("Greater__", kInt, {x_var, pw::lit_real(0.0)});
      c_pos.data_only = false;
      mir::Expr c_big = pw::call("Greater__", kInt, {x_var, pw::lit_real(1.0)});
      c_big.data_only = false;
      f.body = {
          mk_decl("n", "SInt", {}, true), mk_assign("n", pw::lit_int(1)),
          mk_if(c_big, {mk_assign("n", pw::lit_int(3))}),
          mk_for("i", pw::lit_int(1), n_var, {mk_if(c_pos, {mk_ret(v_hit)})}),
          mk_ret(v_miss)};

      mir::Program prog;
      prog.fun_defs = {f};
      mir::Expr theta_e = pw::var("theta", kReal);
      theta_e.data_only = false;
      prog.log_prob = {
          mk_param("theta"),
          mk_target(pw::call("sum", kReal,
                             {mk_user_call("for_vec", {theta_e}, kVector)}))};
      run_lp_grad(prog, DataMap{}, {2.5}, 12.5, {10.0},
                  "runtime-bound for_vec hit");
      run_lp_grad(prog, DataMap{}, {-1.5}, -3.0, {2.0},
                  "runtime-bound for_vec miss");
    }

    // 3. tuple(real, vector) returned from inside a while loop.
    {
      mir::FunDef f;
      f.name = "while_tup";
      f.arg_names = {"x"};
      f.arg_views = {kReal};
      f.arg_data_only = {false};
      f.results = {kReal, kVector};
      mir::Expr x_var = pw::var("x", kReal);
      x_var.data_only = false;
      mir::Expr k_var = pw::var("k", kInt);
      k_var.data_only = true;
      mir::Expr hit_vec =
          pw::call("rep_vector", kVector, {x_var, pw::lit_int(2)});
      hit_vec.data_only = false;
      mir::Expr miss_vec =
          pw::call("rep_vector", kVector, {pw::lit_real(1.0), pw::lit_int(2)});
      miss_vec.data_only = false;
      mir::Expr c_pos = pw::call("Greater__", kInt, {x_var, pw::lit_real(0.0)});
      c_pos.data_only = false;
      f.body = {
          mk_decl("k", "SInt", {}, true), mk_assign("k", pw::lit_int(0)),
          mk_while(pw::call("Less__", kInt, {k_var, pw::lit_int(2)}),
                   {mk_assign(
                        "k", pw::call("Plus__", kInt, {k_var, pw::lit_int(1)})),
                    mk_if(c_pos,
                          {mk_tret({pw::call("Times__", kReal, {x_var, x_var}),
                                    hit_vec})})}),
          mk_tret({x_var, miss_vec})};

      mir::Program prog;
      prog.fun_defs = {f};
      mir::Expr theta_e = pw::var("theta", kReal);
      theta_e.data_only = false;
      mir::Stmt ma;
      ma.kind = mir::Stmt::MultiAssign;
      ma.fn_args = {pw::var("s", kReal), pw::var("v", kVector)};
      ma.rhs = mk_user_call("while_tup", {theta_e}, {});
      prog.log_prob = {mk_param("theta"), mk_decl("s", "SReal"),
                       mk_decl("v", "SVector", {2}), ma,
                       mk_target(pw::call(
                           "Plus__", kReal,
                           {pw::var("s", kReal),
                            pw::call("sum", kReal, {pw::var("v", kVector)})}))};
      // x = 3 -> (9, [3, 3]'), sum = 15, grad = 6 + 2 = 8
      run_lp_grad(prog, DataMap{}, {3.0}, 15.0, {8.0}, "while_tup hit");
      // x = -3 -> (-3, [1, 1]'), sum = -1, grad = 1
      run_lp_grad(prog, DataMap{}, {-3.0}, -1.0, {1.0}, "while_tup miss");
    }

    // 4. Mismatched shapes (vector[2] in while loop, vector[3] after loop)
    //    must still be rejected.
    {
      mir::FunDef f;
      f.name = "while_mismatch";
      f.arg_names = {"x"};
      f.arg_views = {kReal};
      f.arg_data_only = {false};
      f.results = {kVector};
      mir::Expr x_var = pw::var("x", kReal);
      x_var.data_only = false;
      mir::Expr k_var = pw::var("k", kInt);
      k_var.data_only = true;
      mir::Expr c_pos = pw::call("Greater__", kInt, {x_var, pw::lit_real(0.0)});
      c_pos.data_only = false;
      f.body = {
          mk_decl("k", "SInt", {}, true), mk_assign("k", pw::lit_int(0)),
          mk_while(pw::call("Less__", kInt, {k_var, pw::lit_int(2)}),
                   {mk_assign(
                        "k", pw::call("Plus__", kInt, {k_var, pw::lit_int(1)})),
                    mk_if(c_pos, {mk_ret(pw::call("rep_vector", kVector,
                                                  {x_var, pw::lit_int(2)}))})}),
          mk_ret(pw::call("rep_vector", kVector, {x_var, pw::lit_int(3)}))};
      mir::Program prog;
      prog.fun_defs = {f};
      mir::Expr theta_e = pw::var("theta", kReal);
      theta_e.data_only = false;
      prog.log_prob = {mk_param("theta"),
                       mk_target(pw::call("sum", kReal,
                                          {mk_user_call("while_mismatch",
                                                        {theta_e}, kVector)}))};
      check_compile_error(prog, DataMap{},
                          "function returns values of different types",
                          "while_mismatch rejected");
    }

    // 5. Partially-infinite vector bounds in lb_free, ub_free, lub_free
    //    (both known and runtime-unknown bounds), plus domain rejection on
    //    finite lanes and identity on infinite lanes.
    constexpr double kInf = std::numeric_limits<double>::infinity();
    auto mk_vec_param = [](const std::string& id, int n) {
      mir::Stmt s;
      s.kind = mir::Stmt::Decl;
      s.decl_id = id;
      s.decl_type.base = "SVector";
      s.decl_type.dims = {pw::lit_int(n)};
      s.decl_data_only = false;
      s.has_init = true;
      s.read_dims = {pw::lit_int(n)};
      s.read_transform = mir::Transform{mir::Transform::Identity, {}};
      return s;
    };
    auto mk_vec_data = [](const std::string& id, int n) {
      mir::SizedType st;
      st.base = "SVector";
      st.dims = {pw::lit_int(n)};
      return std::make_pair(id, st);
    };
    {
      // Known lb = [-inf, 0.0]: lane 0 is identity, lane 1 is log(y - 0)
      mir::Program prog;
      prog.input_vars = {mk_vec_data("lb", 2)};
      mir::Expr y = pw::var("y", kVector);
      y.data_only = false;
      mir::Expr lb = pw::var("lb", kVector);
      lb.data_only = true;
      prog.log_prob = {mk_vec_param("y", 2),
                       mk_target(pw::call("sum", kReal,
                                          {pw::call("lower_bound_unconstrain",
                                                    kVector, {y, lb})}))};
      DataMap d;
      d.set_real_array("lb", {-kInf, 0.0});
      // y = [-1000.0, 2.0]: lp = -1000 + log(2), grad = [1.0, 0.5]
      run_lp_grad(prog, d, {-1000.0, 2.0}, -1000.0 + std::log(2.0), {1.0, 0.5},
                  "lb_free partial inf");
      // Finite lane below bound must reject.
      const CompiledModel cm = compile_model(pw::write_portable(prog), d);
      Executor ex(cm.program);
      std::vector<double> g(2, 0.0);
      ex.params_data()[0] = -1000.0;
      ex.params_data()[1] = -1.0;
      bool threw = false;
      try {
        (void)ex.gradient(g.data());
      } catch (const std::exception&) {
        threw = true;
      }
      check(threw, "lb_free partial inf rejects finite lane violation");
    }
    {
      // Known ub = [1.0, +inf]: lane 0 is log(1 - y), lane 1 is identity
      mir::Program prog;
      prog.input_vars = {mk_vec_data("ub", 2)};
      mir::Expr y = pw::var("y", kVector);
      y.data_only = false;
      mir::Expr ub = pw::var("ub", kVector);
      ub.data_only = true;
      prog.log_prob = {mk_vec_param("y", 2),
                       mk_target(pw::call("sum", kReal,
                                          {pw::call("upper_bound_unconstrain",
                                                    kVector, {y, ub})}))};
      DataMap d;
      d.set_real_array("ub", {1.0, kInf});
      // y = [-1.0, 1000.0]: lp = log(2) + 1000, grad = [-0.5, 1.0]
      run_lp_grad(prog, d, {-1.0, 1000.0}, std::log(2.0) + 1000.0, {-0.5, 1.0},
                  "ub_free partial inf");
    }
    {
      // Known lub with all 4 combinations:
      //   0: (-inf, 1.0]  -> log(1 - y),        dy = -1/(1-y)
      //   1: [0.0, +inf)  -> log(y - 0),        dy =  1/y
      //   2: [-1.0, 2.0]  -> logit((y+1)/3),    dy = 3/((y+1)*(2-y))
      //   3: (-inf, +inf) -> y,                 dy = 1
      mir::Program prog;
      prog.input_vars = {mk_vec_data("lb", 4), mk_vec_data("ub", 4)};
      mir::Expr y = pw::var("y", kVector);
      y.data_only = false;
      mir::Expr lb = pw::var("lb", kVector);
      lb.data_only = true;
      mir::Expr ub = pw::var("ub", kVector);
      ub.data_only = true;
      prog.log_prob = {
          mk_vec_param("y", 4),
          mk_target(pw::call("sum", kReal,
                             {pw::call("lower_upper_bound_unconstrain", kVector,
                                       {y, lb, ub})}))};
      DataMap d;
      d.set_real_array("lb", {-kInf, 0.0, -1.0, -kInf});
      d.set_real_array("ub", {1.0, kInf, 2.0, kInf});
      const std::vector<double> yv = {-1.0, 4.0, 0.5, -50.0};
      const double want_lp = std::log(2.0) + std::log(4.0) + 0.0 + (-50.0);
      const std::vector<double> want_g = {-0.5, 0.25, 3.0 / (1.5 * 1.5), 1.0};
      run_lp_grad(prog, d, yv, want_lp, want_g, "lub_free partial inf all 4");

      // Finite endpoints (y == lb and y == ub) must yield +inf gradient, not
      // NaN from unselected one-sided log(0) terms.
      for (const double endpoint : {-1.0, 2.0}) {
        for (int jit = 0; jit < 2; ++jit) {
          if (jit && !ir::jit_available()) continue;
          if (jit) {
            test_unsetenv("STANLI_DISABLE_JIT");
            test_setenv("STANLI_JIT_FORCE", "1");
            test_setenv("STANLI_JIT_SYNC", "1");
          } else {
            test_setenv("STANLI_DISABLE_JIT", "1");
            test_unsetenv("STANLI_JIT_FORCE");
            test_unsetenv("STANLI_JIT_SYNC");
          }
          const CompiledModel cm = compile_model(pw::write_portable(prog), d);
          Executor ex(cm.program);
          ex.params_data()[0] = -1.0;
          ex.params_data()[1] = 4.0;
          ex.params_data()[2] = endpoint;
          ex.params_data()[3] = -50.0;
          std::vector<double> g(4, 0.0);
          (void)ex.gradient(g.data());
          test_unsetenv("STANLI_DISABLE_JIT");
          test_unsetenv("STANLI_JIT_FORCE");
          test_unsetenv("STANLI_JIT_SYNC");
          const std::string tag =
              "lub_free finite endpoint=" + std::to_string(endpoint) +
              (jit ? " jit" : " interp");
          check(std::isinf(g[2]) && g[2] > 0.0, tag + " grad[2] == +inf");
          expect_eq(tag + " grad[0]", g[0], -0.5);
          expect_eq(tag + " grad[1]", g[1], 0.25);
          expect_eq(tag + " grad[3]", g[3], 1.0);
        }
      }
    }
    {
      // Runtime-unknown bound with -inf lane (passed as parameter, so lowerer
      // cannot know which lane is infinite). Gradient w.r.t. lb on inf lane
      // MUST be 0.0 (not NaN!).
      mir::Program prog;
      mir::Expr y = pw::var("y", kVector);
      y.data_only = false;
      mir::Expr lb = pw::var("lb", kVector);
      lb.data_only = false;
      prog.log_prob = {mk_vec_param("y", 2), mk_vec_param("lb", 2),
                       mk_target(pw::call("sum", kReal,
                                          {pw::call("lower_bound_unconstrain",
                                                    kVector, {y, lb})}))};
      // Params: y[0], y[1], lb[0], lb[1]
      const std::vector<double> xv = {5.0, 3.0, -kInf, 1.0};
      const double want_lp = 5.0 + std::log(2.0);
      const std::vector<double> want_g = {1.0, 0.5, 0.0, -0.5};
      run_lp_grad(prog, DataMap{}, xv, want_lp, want_g,
                  "lb_free runtime partial inf");
    }
    {
      // Broadcast scalar input against vector bound in *_constrain (with
      // Jacobian) and verify round-trip + AD gradient.
      mir::Program prog;
      prog.input_vars = {mk_vec_data("lb", 3)};
      mir::Expr x = pw::var("x", kReal);
      x.data_only = false;
      mir::Expr lb = pw::var("lb", kVector);
      lb.data_only = true;
      prog.log_prob = {mk_param("x"),
                       mk_target(pw::call("sum", kReal,
                                          {pw::call("lower_bound_constrain",
                                                    kVector, {x, lb})}))};
      DataMap d;
      d.set_real_array("lb", {-1.0, 0.0, 2.0});
      // For each i in 0..2: out[i] = exp(x) + lb[i]
      // sum(out) = 3*exp(x) + (-1 + 0 + 2) = 3*exp(x) + 1
      // d/dx = 3*exp(x)
      const double x0 = 0.5;
      const double want_lp = 3.0 * std::exp(x0) + 1.0;
      const double want_g = 3.0 * std::exp(x0);
      run_lp_grad(prog, d, {x0}, want_lp, {want_g},
                  "lb_constrain(scalar, vec)");

      // Round-trip: lb_free(lb_constrain(x, lb), lb) == [x, x, x]
      mir::Program rt;
      rt.input_vars = {mk_vec_data("lb", 3)};
      mir::Expr c = pw::call("lower_bound_constrain", kVector, {x, lb});
      c.data_only = false;
      rt.log_prob = {mk_param("x"),
                     mk_target(pw::call("sum", kReal,
                                        {pw::call("lower_bound_unconstrain",
                                                  kVector, {c, lb})}))};
      run_lp_grad(rt, d, {x0}, 3.0 * x0, {3.0},
                  "lb_free(lb_constrain(scalar, vec)) round-trip");

      // Zero-length vector bound with scalar input -> length 0, lp=0, grad=0
      mir::Program zprog;
      zprog.input_vars = {mk_vec_data("lb", 0)};
      zprog.log_prob = {mk_param("x"),
                        mk_target(pw::call("sum", kReal,
                                           {pw::call("lower_bound_constrain",
                                                     kVector, {x, lb})}))};
      DataMap dz;
      dz.set_real_array("lb", {}, {0});
      run_lp_grad(zprog, dz, {x0}, 0.0, {0.0},
                  "lb_constrain(scalar, empty vec)");
    }
    {
      // Mismatched bound lengths (lb len 2, ub len 3) with scalar input must
      // refuse cleanly.
      mir::Program bad;
      bad.input_vars = {mk_vec_data("lb", 2), mk_vec_data("ub", 3)};
      mir::Expr x = pw::var("x", kReal);
      x.data_only = false;
      mir::Expr lb = pw::var("lb", kVector);
      lb.data_only = true;
      mir::Expr ub = pw::var("ub", kVector);
      ub.data_only = true;
      bad.log_prob = {
          mk_param("x"),
          mk_target(pw::call("sum", kReal,
                             {pw::call("lower_upper_bound_constrain", kVector,
                                       {x, lb, ub})}))};
      DataMap d;
      d.set_real_array("lb", {0.0, 1.0});
      d.set_real_array("ub", {2.0, 3.0, 4.0});
      check_compile_error(bad, d,
                          "bound is neither one value nor one per element",
                          "mismatched bound vec lengths rejected");
    }
  }
  if (failures == 0) std::printf("test_lower OK\n");
  return failures == 0 ? 0 : 1;
}
