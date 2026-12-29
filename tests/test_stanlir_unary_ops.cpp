// Keep graph and StanLIR unary semantics aligned with Stan Math. Raw finite
// bits pin the shared pullback expression's ordering; NaNs are compared by
// category because payload bits are not Stan semantics.
#include "oplist.hpp"
#include <stanli/mir.hpp>
#include <stanli/ode.hpp>
#include <stanli/callback.hpp>
#include <stanli/callback_runner.hpp>
#include <stanli/rhs_arg.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/block_math.hpp>
#include <stanli/optable.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using stanli::mir::UnsizedLeaf;
using stanli::mir::UnsizedView;
const UnsizedView kInt{0, UnsizedLeaf::Int};
const UnsizedView kReal{0, UnsizedLeaf::Real};
const UnsizedView kVector{0, UnsizedLeaf::Vector};
const UnsizedView kRowVector{0, UnsizedLeaf::RowVector};
const UnsizedView kMatrix{0, UnsizedLeaf::Matrix};
const UnsizedView kRealArray{1, UnsizedLeaf::Real};
const UnsizedView kIntArray{1, UnsizedLeaf::Int};

using stanli::mir::Expr;
using stanli::mir::FunDef;
using stanli::mir::Stmt;

int failures = 0;

Expr lit(double x) {
  Expr e;
  e.kind = Expr::LitReal;
  e.lit = x;
  e.unsized = {0, UnsizedLeaf::Real};
  e.data_only = true;
  return e;
}

Expr integer(long x) {
  Expr e;
  e.kind = Expr::LitInt;
  e.lit_i = x;
  e.unsized = {0, UnsizedLeaf::Int};
  e.data_only = true;
  return e;
}

Expr variable(std::string name, UnsizedView type) {
  Expr e;
  e.kind = Expr::Var;
  e.name = std::move(name);
  e.unsized = type;
  return e;
}

Expr call(std::string name, std::vector<Expr> args, UnsizedView type,
          Expr::Lib lib = Expr::Lib::StanLib) {
  Expr e;
  e.kind = Expr::FunApp;
  e.name = std::move(name);
  e.args = std::move(args);
  e.unsized = type;
  e.fn_lib = lib;
  return e;
}

Expr element(Expr base, long index) {
  Expr ix;
  ix.kind = stanli::mir::Expr::IndexSingle;
  ix.args.push_back(integer(index));
  Expr e;
  e.kind = Expr::Indexed;
  e.args = {std::move(base), std::move(ix)};
  e.unsized = {0, UnsizedLeaf::Real};
  return e;
}

Stmt returning(Expr value) {
  Stmt s;
  s.kind = Stmt::Return;
  s.has_init = true;
  s.rhs = std::move(value);
  return s;
}

FunDef rhs(std::string name, Expr value) {
  FunDef f;
  f.name = std::move(name);
  f.arg_names = {"t", "y", "theta", "x_r", "x_i"};
  f.arg_views = {{0, UnsizedLeaf::Real},
                 {0, UnsizedLeaf::Vector},
                 {0, UnsizedLeaf::Vector},
                 {1, UnsizedLeaf::Real},
                 {1, UnsizedLeaf::Int}};
  f.body = {returning(
      call("FnMakeArray", {std::move(value)}, kVector, Expr::Lib::Internal))};
  return f;
}

FunDef unary_rhs(const std::string& name, std::optional<double> seed) {
  Expr value = call(name, {element(variable("theta", kVector), 1)}, kReal);
  if (seed) value = call("Times__", {std::move(value), lit(*seed)}, kReal);
  return rhs("unary_rhs", std::move(value));
}

enum class Category { Value, DomainError, OtherError };
struct Observation {
  Category category;
  double value;
  double gradient;
  std::string detail;
};

template <class F>
Observation capture(F&& fn) {
  try {
    const auto result = fn();
    return {Category::Value, result.first, result.second, {}};
  } catch (const std::domain_error& e) {
    return {Category::DomainError, 0, 0, e.what()};
  } catch (const std::exception& e) {
    return {Category::OtherError, 0, 0, e.what()};
  }
}

uint64_t bits(double x) {
  uint64_t out;
  std::memcpy(&out, &x, sizeof(out));
  return out;
}

bool same_number(double got, double want) {
  return std::isnan(want) ? std::isnan(got) : bits(got) == bits(want);
}

void expect_same(const std::string& name, const Observation& got,
                 const Observation& want, bool gradient = true) {
  const bool ok = got.category == want.category &&
                  (want.category != Category::Value ||
                   (same_number(got.value, want.value) &&
                    (!gradient || same_number(got.gradient, want.gradient))));
  if (ok) return;
  ++failures;
  std::printf("FAIL %-35s got {%d,%.17g,%.17g,%s}; want {%d,%.17g,%.17g}\n",
              name.c_str(), (int)got.category, got.value, got.gradient,
              got.detail.c_str(), (int)want.category, want.value,
              want.gradient);
}

Observation stanlir_double(const std::string& name, double x,
                           std::optional<double> seed = {}) {
  return capture([&] {
    FunDef f;
    f.name = "unary_fn";
    f.arg_names = {"x"};
    f.arg_views = {kReal};
    f.results = {kReal};
    Expr value = call(name, {variable("x", kReal)}, kReal);
    if (seed) value = call("Times__", {std::move(value), lit(*seed)}, kReal);
    f.body = {returning(std::move(value))};
    const std::map<std::string, const FunDef*> defs{{f.name, &f}};
    stanli::ir::CallbackArg arg;
    arg.len = 1;
    const stanli::ir::LowerResult r =
        stanli::ir::compile_standalone_function(f, defs, {arg}, false);
    if (!r.ok) throw std::runtime_error("StanLIR refused: " + r.why);
    stanli::ir::StanLirRunner run(r.program);
    double out = 0.0;
    run.forward_values(&x, &out);
    return std::pair{out, 0.0};
  });
}

Observation graph(uint16_t opcode, double x, std::optional<double> seed = {}) {
  return capture([&] {
    stanli::OpList g;
    const int input = g.add_slot(1, true);
    const int unary = g.add_slot(1, false);
    int multiplier = -1;
    g.add_op(opcode, {input}, unary);
    if (seed) {
      multiplier = g.add_slot(1, false);
      const int output = g.add_slot(1, false);
      g.add_op(stanli::OP_MUL, {unary, multiplier}, output);
      g.result_slot = output;
    } else {
      g.result_slot = unary;
    }
    stanli::OpListRunner executor(std::move(g));
    *executor.param_ptr(input) = x;
    if (seed) *executor.value_ptr(multiplier) = *seed;
    double gradient = 0;
    return std::pair{executor.gradient(&gradient), gradient};
  });
}

// integrate_ode_*'s (theta, x_r, x_i) with one theta, one x_r and x_i = {2}.
std::vector<stanli::RhsArg> ode_args() {
  std::vector<stanli::RhsArg> args(3);
  args[0].is_param = true;
  args[0].len = 1;
  args[1].len = 1;
  args[2].is_int = true;
  args[2].ints = {2};
  return args;
}

Observation program(const std::string& name, double x, double seed) {
  return capture([&] {
    FunDef f = unary_rhs(name, seed);
    const std::map<std::string, const FunDef*> defs{{f.name, &f}};
    const stanli::ir::LowerResult r =
        stanli::ir::compile_ode_callback(f, defs, 1, ode_args());
    if (!r.ok) throw std::runtime_error("Program refused: " + r.why);
    // Inputs t, y, theta, x_r; d f / d theta is the third column.
    stanli::CallbackRunner run(r.program);
    run.in = {0.0, 1.0, x, 1.25};
    if (r.program->n_inputs() != 4)
      throw std::runtime_error("callback inputs do not match");
    double f_value = 0;
    double d_theta = 0;
    const double* ins[4];
    run.packed_inputs(ins);
    double* cols[4] = {nullptr, nullptr, &d_theta, nullptr};
    const int64_t stride[4] = {0, 0, 1, 0};
    run.jacobian(stanli::ir::JacobianIo{ins, &f_value, cols, stride});
    return std::pair{f_value, d_theta};
  });
}

template <class Oracle>
Observation stan(double x, std::optional<double> seed, Oracle&& oracle) {
  return capture([&] {
    stan::math::nested_rev_autodiff nested;
    stan::math::var input = x;
    stan::math::var output = oracle(input);
    if (seed) output *= *seed;
    stan::math::grad(output.vi_);
    return std::pair{output.val(), input.adj()};
  });
}

double probe(const std::string& name) {
  if (name == "acosh") return 1.7;
  if (name == "log1m_exp") return -0.37;
  if (name == "inv") return 0.3;
  // lambert_wm1's branch exists only on [-1/e, 0), and std_normal_log_qf
  // takes the logarithm of a probability, so 0 is its upper bound.
  if (name == "lambert_wm1") return -0.2;
  if (name == "std_normal_log_qf") return -0.5;
  return 0.37;
}

// The functions whose derivative or value stanli forms differently from Stan
// Math, to keep digits that Stan Math's formula loses. Their routes are held
// to each other here, and to the true values in
// test_own_formula_true_values.
bool own_formula(const std::string& name) {
  for (const char* own : {"asin", "acos", "atanh", "acosh", "asinh", "expm1",
                          "inv_cloglog", "Phi_approx"})
    if (name == own) return true;
  return false;
}

Observation graph(uint16_t opcode, double x, std::optional<double> seed);

// StanLIR evaluates these scalar unary ops via block_math::*_scalar (OP_PHI
// lowers through erfc_scalar, OP_INV_PHI through Estrin Wichura AS241), which
// agrees with libm/Stan Math to within 1 ULP — except erfc against Windows
// ARM64 UCRT std::erfc(0.37), which is itself 1.5 ULP from the true IEEE-754
// value while erfc_scalar is <= 0.5 ULP.
bool is_block_math_unary(const std::string& name) {
  return name == "exp" || name == "log" || name == "log1p" || name == "expm1" ||
         name == "lgamma" || name == "erfc" || name == "Phi" ||
         name == "inv_Phi" || name == "std_normal_qf";
}

bool stanlir_double_ulp_ok(const std::string& name, double got, double want) {
  if (!std::isfinite(got) || !std::isfinite(want) ||
      std::signbit(got) != std::signbit(want))
    return false;
  const uint64_t g = bits(got), w = bits(want);
  const uint64_t diff = g > w ? g - w : w - g;
  const uint64_t max_ulp = name == "erfc" ? 2 : 1;
  return diff <= max_ulp;
}

void expect_stanlir_double(const std::string& label, const std::string& name,
                           const Observation& got, const Observation& want) {
  if (is_block_math_unary(name) && want.category == Category::Value &&
      got.category == Category::Value && std::isfinite(want.value) &&
      std::isfinite(got.value)) {
    if (!stanlir_double_ulp_ok(name, got.value, want.value)) {
      const uint64_t g = bits(got.value), w = bits(want.value);
      const uint64_t diff = g > w ? g - w : w - g;
      ++failures;
      std::printf("FAIL %-35s got %.17g want %.17g (%llu ULP)\n", label.c_str(),
                  got.value, want.value, (unsigned long long)diff);
    }
    return;
  }
  expect_same(label, got, want);
}

template <class Oracle>
void check_row(const std::string& name, uint16_t opcode, double x,
               std::optional<double> seed, Oracle&& oracle) {
  const Observation want = own_formula(name)
                               ? graph(opcode, x, seed)
                               : stan(x, seed, std::forward<Oracle>(oracle));
  Observation want_double = want;
  want_double.gradient = 0;
  expect_stanlir_double(name + " StanLIR<double>", name,
                        stanlir_double(name, x, seed), want_double);
  expect_same(name + " graph", graph(opcode, x, seed), want);
}

void test_manifest_and_rows() {
  std::string manifest;
#define APPEND_MANIFEST(code, fn, value, delta, topology) \
  manifest += std::string(#code) + ":" #fn ";";
  STANLI_SCALAR_UNARY_LIST(APPEND_MANIFEST)
#undef APPEND_MANIFEST
  const std::string expected =
      "OP_LGAMMA:lgamma;OP_DIGAMMA:digamma;OP_LOG1P:log1p;OP_EXPM1:expm1;"
      "OP_PHI:Phi;OP_INV_PHI:inv_Phi;OP_ERF:erf;OP_ERFC:erfc;OP_INV:inv;"
      "OP_INV_SQRT:inv_sqrt;OP_INV_SQUARE:inv_square;OP_LOG1M_EXP:log1m_exp;"
      "OP_LOG1P_EXP:log1p_exp;OP_LOG_INV_LOGIT:log_inv_logit;"
      "OP_LOG1M_INV_LOGIT:log1m_inv_logit;OP_INV_CLOGLOG:inv_cloglog;"
      "OP_SIN:sin;OP_COS:cos;OP_TAN:tan;OP_ASIN:asin;OP_ACOS:acos;"
      "OP_ATAN:atan;OP_SINH:sinh;OP_COSH:cosh;OP_ASINH:asinh;OP_ACOSH:acosh;"
      "OP_ATANH:atanh;OP_CBRT:cbrt;OP_EXP2:exp2;OP_LOG2:log2;OP_LOG10:log10;"
      "OP_PHI_APPROX:Phi_approx;OP_INV_ERFC:inv_erfc;"
      "OP_LAMBERT_W0:lambert_w0;OP_LAMBERT_WM1:lambert_wm1;"
      "OP_STD_NORMAL_LOG_QF:std_normal_log_qf;OP_TGAMMA:tgamma;"
      "OP_ABS:abs;OP_FLOOR:floor;OP_CEIL:ceil;OP_ROUND:round;OP_TRUNC:trunc;"
      "OP_STEP:step;";
  if (manifest != expected) {
    ++failures;
    std::printf("FAIL shared unary manifest\n");
  }

#define CHECK_ROW(code, fn, value, delta, topology)                      \
  check_row(#fn, stanli::code, probe(#fn), {},                           \
            [](const stan::math::var& x) { return stan::math::fn(x); }); \
  if (stanli::topology != stanli::UnaryTopology::Disconnected)           \
    check_row(#fn, stanli::code, probe(#fn), 0.7,                        \
              [](const stan::math::var& x) { return stan::math::fn(x); });
  STANLI_SCALAR_UNARY_LIST(CHECK_ROW)
#undef CHECK_ROW
}

template <class Oracle>
void check_program(const std::string& label, const std::string& name,
                   uint16_t opcode, double x, Oracle&& oracle,
                   bool all_routes = false) {
  const Observation want = stan(x, 0.7, std::forward<Oracle>(oracle));
  expect_same(label + " Program", program(name, x, 0.7), want);
  if (!all_routes) return;
  expect_same(label + " graph", graph(opcode, x, 0.7), want);
}

void expect_disconnected(const std::string& name, const Observation& got) {
  if (got.category == Category::Value && std::isfinite(got.gradient) &&
      got.gradient == 0.0)
    return;
  ++failures;
  std::printf("FAIL %-35s gradient %.17g category %d\n", name.c_str(),
              got.gradient, (int)got.category);
}

void test_program_and_topology() {
  check_program("sin", "sin", stanli::OP_SIN, 0.3,
                [](const stan::math::var& x) { return stan::math::sin(x); });
  check_program("inv", "inv", stanli::OP_INV, 0.3,
                [](const stan::math::var& x) { return stan::math::inv(x); });
  check_program("abs positive", "abs", stanli::OP_ABS, 0.3,
                [](const stan::math::var& x) { return stan::math::fabs(x); });
  check_program(
      "abs negative", "abs", stanli::OP_ABS, -0.3,
      [](const stan::math::var& x) { return stan::math::fabs(x); }, true);
  check_program(
      "abs NaN", "abs", stanli::OP_ABS,
      std::numeric_limits<double>::quiet_NaN(),
      [](const stan::math::var& x) { return stan::math::fabs(x); }, true);

  const double inf = std::numeric_limits<double>::infinity();
  for (double zero : {0.0, -0.0}) {
    expect_disconnected("abs Program", program("abs", zero, inf));
    expect_disconnected("abs graph", graph(stanli::OP_ABS, zero, inf));
  }
  const std::pair<const char*, uint16_t> discrete[] = {
      {"floor", stanli::OP_FLOOR},
      {"ceil", stanli::OP_CEIL},
      {"round", stanli::OP_ROUND},
      {"trunc", stanli::OP_TRUNC},
      {"step", stanli::OP_STEP}};
  for (const auto& item : discrete)
    for (double seed : {inf, std::numeric_limits<double>::quiet_NaN()}) {
      expect_disconnected(std::string(item.first) + " graph",
                          graph(item.second, 0.37, seed));
    }
}

// The four unary names no X-macro generates. trigamma's derivative is the
// derivative of an algorithm (AS121, differentiated through stan-math's own
// tape), so it has no closed form to put in the shared list; std_normal_qf
// is stanc3's alias for inv_Phi; minus and plus are the named spellings of
// the unary operators. Each is wired by hand in StanLIR lowering and checked
// on both the graph and StanLIR lowering routes.
void test_manual_unaries() {
  for (std::optional<double> seed :
       {std::optional<double>{}, std::optional<double>{0.7}}) {
    check_row("trigamma", stanli::OP_TRIGAMMA, 1.4, seed,
              [](const stan::math::var& x) { return stan::math::trigamma(x); });
    check_row("std_normal_qf", stanli::OP_INV_PHI, 0.37, seed,
              [](const stan::math::var& p) { return stan::math::inv_Phi(p); });
    check_row("minus", stanli::OP_NEG, 0.37, seed,
              [](const stan::math::var& x) { return -x; });
    // plus is the identity: the lowering hands back its operand and there
    // is no opcode to run.
    const Observation want =
        stan(0.37, seed, [](const stan::math::var& x) { return x; });
    Observation want_double = want;
    want_double.gradient = 0;
    expect_same("plus StanLIR<double>", stanlir_double("plus", 0.37, seed),
                want_double);
  }
}

void test_blocker_edges() {
#define EDGE(label, fn, opcode, x) \
  check_row(label, opcode, x, {},  \
            [](const stan::math::var& a) { return stan::math::fn(a); })
  EDGE("acosh", acosh, stanli::OP_ACOSH, 1.0);
  EDGE("acosh", acosh, stanli::OP_ACOSH, 0.5);
  EDGE("atanh", atanh, stanli::OP_ATANH, 1.0);
  EDGE("atanh", atanh, stanli::OP_ATANH, 1.1);
  EDGE("expm1", expm1, stanli::OP_EXPM1, 1e-16);
  EDGE("expm1", expm1, stanli::OP_EXPM1, -40.0);
  EDGE("log1m_exp", log1m_exp, stanli::OP_LOG1M_EXP, -1e-16);
  EDGE("log1m_exp", log1m_exp, stanli::OP_LOG1M_EXP, 0.0);
  EDGE("log1m_exp", log1m_exp, stanli::OP_LOG1M_EXP,
       std::numeric_limits<double>::infinity());
  EDGE("inv_Phi", inv_Phi, stanli::OP_INV_PHI, 1e-12);
  EDGE("tan", tan, stanli::OP_TAN, 0x1.921fb54442d17p+0);
  // Restricted domains. Each of these has to refuse -- or return the
  // non-finite value -- exactly the way stan-math does, on every route: a
  // quiet NaN out of one route and a throw out of another is the shape a
  // host cannot tell a bad model from a bad draw with.
  EDGE("lambert_w0", lambert_w0, stanli::OP_LAMBERT_W0, -0.5);
  EDGE("lambert_w0", lambert_w0, stanli::OP_LAMBERT_W0, -0.36787944117144233);
  EDGE("lambert_wm1", lambert_wm1, stanli::OP_LAMBERT_WM1, 0.1);
  EDGE("inv_erfc", inv_erfc, stanli::OP_INV_ERFC, 0.0);
  EDGE("inv_erfc", inv_erfc, stanli::OP_INV_ERFC, 2.5);
  EDGE("std_normal_log_qf", std_normal_log_qf, stanli::OP_STD_NORMAL_LOG_QF,
       0.1);
  EDGE("std_normal_log_qf", std_normal_log_qf, stanli::OP_STD_NORMAL_LOG_QF,
       0.0);
  EDGE("tgamma", tgamma, stanli::OP_TGAMMA, 0.0);
  EDGE("tgamma", tgamma, stanli::OP_TGAMMA, -1.5);
#undef EDGE
}

void expect_close(const std::string& name, double got, double want,
                  double tolerance = 1e-12) {
  if (std::fabs(got - want) <= tolerance * std::max(1.0, std::fabs(want)))
    return;
  ++failures;
  std::printf("FAIL %-35s got %.17g want %.17g\n", name.c_str(), got, want);
}

void test_vector_sin_values() {
  FunDef f;
  f.name = "vector_rhs";
  f.arg_names = {"theta"};
  f.arg_views = {kVector};
  f.results = {kVector};
  f.body = {returning(call("sin", {variable("theta", kVector)}, kVector))};
  const std::map<std::string, const FunDef*> defs{{f.name, &f}};
  const std::vector<double> theta{-0.4, 0.2, 0.7};
  stanli::ir::CallbackArg arg;
  arg.len = (int)theta.size();
  const stanli::ir::LowerResult r =
      stanli::ir::compile_standalone_function(f, defs, {arg}, false);
  if (!r.ok) {
    ++failures;
    std::printf("FAIL vector unary sin compile: %s\n", r.why.c_str());
    return;
  }
  stanli::ir::StanLirRunner run(r.program);
  std::vector<double> out((size_t)r.program->n_outputs());
  run.forward_values(theta.data(), out.data());
  if (out.size() != theta.size()) {
    ++failures;
    std::printf("FAIL vector unary sin size: got %zu want %zu\n", out.size(),
                theta.size());
    return;
  }
  for (size_t row = 0; row < theta.size(); ++row)
    expect_close("vector unary sin", out[row], std::sin(theta[row]));
}

void test_ode_program() {
  Expr rate = call("sin", {element(variable("theta", kVector), 1)}, kReal);
  Expr value = call(
      "Times__", {std::move(rate), element(variable("y", kVector), 1)}, kReal);
  FunDef f = rhs("ode_rhs", std::move(value));
  const std::map<std::string, const FunDef*> defs{{f.name, &f}};
  const std::vector<int> x_i{2};
  auto spec = std::make_shared<stanli::OdeSpec>();
  spec->rhs_name = f.name;
  spec->ts = {0.4};
  spec->x_r = {1.25};
  spec->x_i = x_i;
  spec->rtol = spec->atol = 1e-10;
  spec->max_steps = 100000;
  spec->args.resize(3);
  spec->args[0].is_param = true;
  spec->args[0].len = 1;
  spec->args[1].len = 1;
  spec->args[2].is_int = true;
  spec->args[2].ints = x_i;
  stanli::compile_callback_program(*spec, stanli::CallbackFamily::Ode, f, defs,
                                   1, spec->args, false);

  const double want = 1.1 * std::exp(std::sin(0.2) * 0.4);
  if (!spec->prog) {
    ++failures;
    std::printf("FAIL ODE did not inherit unary dispatch: %s\n",
                spec->prog_why.c_str());
  }

  const auto run = [&](uint8_t variant, const char* label) {
    stanli::OpList g;
    const int initial = g.add_slot(1, false);
    const int parameter = g.add_slot(1, true);
    const int solution = g.add_slot(1, false);
    const int op =
        g.add_op(stanli::OP_ODE, {initial, parameter}, solution, {1, 1});
    g.ops[(size_t)op].variant = variant;
    g.ops[(size_t)op].udata = spec.get();
    g.udata_pool.push_back(spec);
    g.result_slot = solution;
    stanli::OpListRunner executor(std::move(g));
    *executor.value_ptr(initial) = 1.1;
    *executor.param_ptr(parameter) = 0.2;
    double gradient = 0;
    const double got = executor.gradient(&gradient);
    expect_close(std::string("ODE program value ") + label, got, want, 2e-8);
    expect_close(std::string("ODE program gradient ") + label, gradient,
                 want * 0.4 * std::cos(0.2), 2e-8);
  };
  run(0x3u, "var/var");
  run(0x2u, "data y/active theta");
}

}  // namespace

// The unary functions whose derivative (or, for inv_cloglog, value) stanli
// forms in a way that keeps its digits where Stan Math's formula loses them:
// 1 - x*x near |x| = 1, x*x +- 1 past 1e154, y + 1 for expm1 near y = -1,
// y * (1 - y) for a logistic y near 1, and 1 - exp(-exp(x)) for small exp(x).
// Each row holds x, the true value and the true derivative, computed with
// mpmath at 80 digits. Every route (graph kernel, MIR on doubles and on
// vars) must give the same bits, and the graph's value and derivative are
// held to the true ones in ULP of their own size. Each bound is the largest
// distance that we measured on the CI platforms.
struct UnaryTruth {
  const char* name;
  uint16_t opcode;
  double x, value, derivative;
};

uint64_t ulps_apart(double a, double b) {
  if (a == b) return 0;
  if (std::isnan(a) || std::isnan(b) || std::signbit(a) != std::signbit(b))
    return std::numeric_limits<uint64_t>::max();
  const uint64_t x = bits(a), y = bits(b);
  return x > y ? x - y : y - x;
}

void test_own_formula_true_values() {
  const UnaryTruth rows[] = {
      {"asin", stanli::OP_ASIN, 0.37, 0.3790090206959508092947441,
       1.076389472867710966484465},
      {"asin", stanli::OP_ASIN, 0.9999999990686774, 1.570753168422018114212193,
       23170.47501131558589084542},
      {"asin", stanli::OP_ASIN, -0.9999999990686774,
       -1.570753168422018114212193, 23170.47501131558589084542},
      {"asin", stanli::OP_ASIN, 0.9999999999999998, 1.570796305721472363784305,
       47453132.81212577907873098},
      {"asin", stanli::OP_ASIN, -0.999, -1.526071239626163168116385,
       22.36627204212921178301076},
      {"acos", stanli::OP_ACOS, 0.37, 1.191787306098945809936578,
       -1.076389472867710966484465},
      {"acos", stanli::OP_ACOS, 0.9999999990686774,
       0.0000431583728785050191290835, -23170.47501131558589084542},
      {"acos", stanli::OP_ACOS, -0.9999999999999998, 3.141592632516368983015627,
       -47453132.81212577907873098},
      {"atanh", stanli::OP_ATANH, 0.37, 0.3884230997182961085643924,
       1.158614297300428682878568},
      {"atanh", stanli::OP_ATANH, 0.9999999990686774,
       10.74378129844632165225902, 536870912.2500000001164153},
      {"atanh", stanli::OP_ATANH, -0.9999999999999998,
       -18.3684002848385506440455, 2251799813685248.25},
      {"acosh", stanli::OP_ACOSH, 1.7, 1.123230982587295857228409,
       0.72739296745330796660903},
      {"acosh", stanli::OP_ACOSH, 1.0000000009313226,
       0.00004315837287180595797203272, 23170.47500052599267205654},
      {"acosh", stanli::OP_ACOSH, 1e+200, 461.2101657793690820827486,
       1.000000000000000030266878e-200},
      {"asinh", stanli::OP_ASINH, 0.37, 0.3620391212409711231923054,
       0.9378618426812278071219728},
      {"asinh", stanli::OP_ASINH, 1e+200, 461.2101657793690820827486,
       1.000000000000000030266878e-200},
      {"asinh", stanli::OP_ASINH, -1e+200, -461.2101657793690820827486,
       1.000000000000000030266878e-200},
      {"expm1", stanli::OP_EXPM1, 0.37, 0.4477346146633244551555191,
       1.447734614663324455155519},
      {"expm1", stanli::OP_EXPM1, -7, -0.9990881180344454837919969,
       0.0009118819655545162080031361},
      {"expm1", stanli::OP_EXPM1, -20.5, -0.9999999987498471336132574,
       1.250152866386742628937553e-9},
      {"expm1", stanli::OP_EXPM1, -37, -0.9999999999999999146695237,
       8.53304762574406579427805e-17},
      {"expm1", stanli::OP_EXPM1, -700, -1.0, 9.859676543759770856705373e-305},
      {"inv_cloglog", stanli::OP_INV_CLOGLOG, 0.37, 0.7648977174564370296043857,
       0.340365712424673168604416},
      {"inv_cloglog", stanli::OP_INV_CLOGLOG, 3, 0.9999999981078213051617074,
       3.800542504044357710712051e-8},
      {"inv_cloglog", stanli::OP_INV_CLOGLOG, -20.5,
       1.250152865605301534595699e-9, 1.250152864823860440579485e-9},
      {"inv_cloglog", stanli::OP_INV_CLOGLOG, -40,
       4.248354255291588986304978e-18, 4.248354255291588977280721e-18},
      {"inv_logit", stanli::OP_INV_LOGIT, 0.37, 0.591458978432780070388691,
       0.2416352552640322699396659},
      {"inv_logit", stanli::OP_INV_LOGIT, 7.0, 0.9990889488055993546421367,
       0.0009102211801218265153638594},
      {"inv_logit", stanli::OP_INV_LOGIT, 20.5, 0.9999999987498471351761396,
       1.250152863260978256129101e-9},
      {"inv_logit", stanli::OP_INV_LOGIT, 30.0, 0.9999999999999064237703116,
       9.357622968838423302763293e-14},
      {"inv_logit", stanli::OP_INV_LOGIT, 37.0, 0.9999999999999999146695237,
       8.533047625744064338020014e-17},
      {"inv_logit", stanli::OP_INV_LOGIT, -30.0, 9.357622968839298953839563e-14,
       9.357622968838423302763293e-14},
      {"inv_logit", stanli::OP_INV_LOGIT, 1.0, 0.7310585786300048792511592,
       0.1966119332414818525374247},
      {"inv_logit", stanli::OP_INV_LOGIT, 1.5, 0.8175744761936436596072172,
       0.1491464520703328565015334},
      {"Phi_approx", stanli::OP_PHI_APPROX, 0.37, 0.6444396252303247712573348,
       0.3727097471251762166400465},
      {"Phi_approx", stanli::OP_PHI_APPROX, 2, 0.9772389398659213749035795,
       0.05436899576786042740476131},
      {"Phi_approx", stanli::OP_PHI_APPROX, 4, 0.9999816569232456273852638,
       0.00009142902210030169695819516},
      {"Phi_approx", stanli::OP_PHI_APPROX, 6, 0.9999999999834818278728959,
       1.52265832118900554456402e-10},
  };
  // The derivative bound of each function; the values are held to 1 ULP.
  // Phi_approx forms the logistic slope from u = 0.07056 x^3 + 1.5976 x,
  // whose own rounding exp(-u) multiplies by |u| (about 25 at x = 6), and
  // inv_cloglog keeps Stan Math's exp(x - exp(x)), whose argument rounds at
  // the size of x.
  const auto derivative_bound = [](const std::string& name) -> uint64_t {
    if (name == "Phi_approx") return 11;
    if (name == "inv_cloglog") return 6;
    if (name == "inv_logit") return 1;
    if (name == "atanh") return 1;
    if (name == "expm1") return 1;  // 0 on macOS, 1 on Linux and Windows
    return 0;
  };
  constexpr uint64_t kValueUlp = 1;
  std::map<std::string, uint64_t> worst_derivative;
  uint64_t worst_value = 0;
  for (const UnaryTruth& r : rows) {
    const std::string tag = std::string(r.name) + " x=" + std::to_string(r.x);
    const Observation g = graph(r.opcode, r.x);
    Observation g_double = g;
    g_double.gradient = 0;
    expect_stanlir_double(tag + " StanLIR<double> matches graph", r.name,
                          stanlir_double(r.name, r.x), g_double);
    if (g.category != Category::Value) {
      ++failures;
      std::printf("FAIL %s threw %s\n", tag.c_str(), g.detail.c_str());
      continue;
    }
    const uint64_t dv = ulps_apart(g.value, r.value);
    const uint64_t dd = ulps_apart(g.gradient, r.derivative);
    worst_value = std::max(worst_value, dv);
    worst_derivative[r.name] = std::max(worst_derivative[r.name], dd);
    if (dv > kValueUlp || dd > derivative_bound(r.name)) {
      ++failures;
      std::printf(
          "FAIL %s value %.17g (%llu ULP) derivative %.17g (%llu ULP)\n",
          tag.c_str(), g.value, (unsigned long long)dv, g.gradient,
          (unsigned long long)dd);
    }
  }
  const auto measure = [](const char* what, uint64_t got, uint64_t bound) {
    std::printf(
        "ULP_MEASURE test_stanlir_unary_ops %s measured=%g bound=%g\n", what,
        got == std::numeric_limits<uint64_t>::max() ? INFINITY : (double)got,
        (double)bound);
  };
  measure("own_formula_value", worst_value, kValueUlp);
  for (const auto& [name, worst] : worst_derivative)
    measure(("own_formula_derivative_" + name).c_str(), worst,
            derivative_bound(name));
}

void test_block_lgamma_partition() {
  // All-small chunk covering both lo/hi and all three rational intervals
  // (i0, i1, u), plus a mixed chunk combining small/mid/big/whole/other/NaN.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> small_in{
      0.01, 0.15, 0.45, 0.65, 0.80, 0.88, 0.92, 1.05, 1.25, 1.45,
      1.65, 1.85, 1.99, 0.25, 0.55, 0.72, 0.85, 0.95, 1.15, 1.35,
      1.55, 1.75, 1.92, 0.08, 0.33, 0.61, 0.79, 0.89, 0.98, 1.18,
      1.41, 1.59, 1.82, 1.97, 0.12, 0.48, 0.69, 0.83, 0.91, 1.29,
  };
  std::vector<double> small_out(small_in.size());
  stanli::block_math::block_lgamma(small_in.data(), small_out.data(),
                                   static_cast<int>(small_in.size()));
  for (size_t i = 0; i < small_in.size(); ++i) {
    const double want = stanli::block_math::lgamma_lane_small(small_in[i]);
    if (bits(small_out[i]) != bits(want)) {
      ++failures;
      std::printf("FAIL block_lgamma small[%zu] x=%.17g got %.17g want %.17g\n",
                  i, small_in[i], small_out[i], want);
    }
  }
  std::vector<double> mix_in{
      0.15, 0.65, 0.85, 1.15, 1.55, 1.85, 2.0,  2.5,  4.0,  6.5,
      8.0,  12.5, 50.0, 1.0,  3.0,  0.0,  -0.5, -2.0, inf,  -inf,
      nan,  0.42, 0.95, 1.35, 1.75, 2.25, 5.25, 9.75, 17.0, 0.05,
      0.7,  1.9,  3.33, 7.9,  15.5, 1e20, 0.51, 0.88, 1.49, 1.99,
  };
  std::vector<double> mix_out(mix_in.size());
  stanli::block_math::block_lgamma(mix_in.data(), mix_out.data(),
                                   static_cast<int>(mix_in.size()));
  const double* tbl = stanli::block_math::stan_lgamma_int_table();
  for (size_t i = 0; i < mix_in.size(); ++i) {
    const double x = mix_in[i];
    double want = 0.0;
    if (x >= 1.0 && x < 512.0 && x == std::floor(x))
      want = tbl[static_cast<size_t>(x)];
    else if (x >= stanli::block_math::kLgammaLaneMin && x < 2.0)
      want = stanli::block_math::lgamma_lane_small(x);
    else if (x >= 2.0 && x < 8.0)
      want = stanli::block_math::lgamma_lane_mid(x);
    else if (x >= 8.0 && x < stanli::block_math::kLgammaLaneMax)
      want = stanli::block_math::lgamma_lane_big(x);
    else
      want = stanli::block_math::lgamma_fallback_scalar(x);
    const bool same = (std::isnan(mix_out[i]) && std::isnan(want)) ||
                      bits(mix_out[i]) == bits(want);
    if (!same) {
      ++failures;
      std::printf("FAIL block_lgamma mix[%zu] x=%.17g got %.17g want %.17g\n",
                  i, x, mix_out[i], want);
    }
  }
  // Short mixed chunk with small/mid/other lanes (verifies skipped lanes are
  // initialized before mid/big loops read them).
  double short_in[3] = {0.5, 2.5, -0.5};
  double short_out[3];
  stanli::block_math::block_lgamma(short_in, short_out, 3);
  const double short_want[3] = {
      stanli::block_math::lgamma_lane_small(0.5),
      stanli::block_math::lgamma_lane_mid(2.5),
      stanli::block_math::lgamma_fallback_scalar(-0.5),
  };
  for (int i = 0; i < 3; ++i) {
    if (bits(short_out[i]) != bits(short_want[i])) {
      ++failures;
      std::printf("FAIL block_lgamma short[%d] got %.17g want %.17g\n", i,
                  short_out[i], short_want[i]);
    }
  }
}

// Regression check against high-precision IEEE-754 reference values for
// Phi(0.37) and erfc(0.37) (guards accuracy independently of platform libm
// UCRT erfc error on Windows ARM64).
void test_erfc_phi_reference_values() {
  struct Ref {
    const char* name;
    double x;
    std::optional<double> seed;
    double want;
  };
  const Ref refs[] = {
      {"Phi", 0.37, std::nullopt, 0.64430875480054672},
      {"Phi", 0.37, 0.7, 0.45101612836038268},
      {"erfc", 0.37, 0.7, 0.42055581116990054},
  };
  for (const Ref& r : refs) {
    const Observation got = stanlir_double(r.name, r.x, r.seed);
    const uint64_t diff =
        got.category == Category::Value ? ulps_apart(got.value, r.want) : ~0ull;
    // When erfc_scalar delegates to Windows UCRT std::erfc (x64 without FMA),
    // UCRT std::erfc(0.37) is ~1.5 ULP from exact, so 0.7 * erfc(0.37) can be
    // up to 2 ULP from the 53-bit reference.
    uint64_t max_ulp = 1;
#if defined(_WIN32)
    if (!stanli::block_math::kBlockErfcLanes &&
        std::strcmp(r.name, "erfc") == 0)
      max_ulp = 2;
#endif
    if (got.category != Category::Value || std::signbit(got.value) ||
        diff > max_ulp) {
      ++failures;
      std::printf("FAIL %s(%.2g) ref got %.17g want %.17g (%llu ULP)\n", r.name,
                  r.x, got.value, r.want, (unsigned long long)diff);
    }
  }
}

void test_ulp_comparator_rejects_inf_vs_max() {
  const double dmax = std::numeric_limits<double>::max();
  const double inf = std::numeric_limits<double>::infinity();
  if (stanlir_double_ulp_ok("inv_Phi", dmax, inf) ||
      stanlir_double_ulp_ok("inv_Phi", inf, dmax) ||
      stanlir_double_ulp_ok("std_normal_qf", -dmax, -inf) ||
      stanlir_double_ulp_ok("std_normal_qf", -inf, -dmax)) {
    ++failures;
    std::printf("FAIL ulp comparator accepted +/-DBL_MAX against +/-Inf\n");
  }
}

int main() {
  test_manifest_and_rows();
  test_manual_unaries();
  test_program_and_topology();
  test_blocker_edges();
  test_vector_sin_values();
  test_ode_program();
  test_own_formula_true_values();
  test_erfc_phi_reference_values();
  test_block_lgamma_partition();
  test_ulp_comparator_rejects_inf_vs_max();
  if (failures == 0) std::printf("test_stanlir_unary_ops: all cases passed\n");
  return failures == 0 ? 0 : 1;
}
