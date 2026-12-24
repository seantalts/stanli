// runtime/stdlib's @vjp functions: std_normal_lcdf (special/
// std_normal_lcdf.stanfunctions) and log_inv_logit_diff (special/
// log_inv_logit_diff.stanfunctions). A model's call of either runs the
// stdlib function: its primal, and its pullback in the reverse sweep.
//
// Each check runs a model compiled by the embedded stanc3 and compares
//  - the log density and gradient with Stan Math and with closed forms,
//    on dense grids that cross every branch of the functions;
//  - the gradient with central finite differences of the value;
//  - the gradient for an adjoint c in {0, -2.5, 3.7} with c times the one
//    for c = 1 (a pullback is linear in dy);
//  - every activity mask of log_inv_logit_diff's two arguments, in every
//    argument shape (real, vector, row vector, matrix, array, and the
//    broadcasts of a real);
//  - the interpreter's bits with the JIT's, on the same prepared program.
//
// ctest runs this file with the interpreter (test_stdlib_custom_vjp) and
// with every program on the JIT (test_stdlib_custom_vjp_jit), both with
// STANLI_VERIFY_IR=1.

#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace stanli;

namespace {

std::string stanc(const std::string& name, const std::string& src) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) {
    std::fprintf(stderr, "%s: stanc3: %s\n", name.c_str(), r.error.c_str());
    throw std::runtime_error(name + " did not compile");
  }
  return *r.mir;
}

// Print every NaN in an error message as "nan". The sign of a NaN is not
// part of Stan's semantics, and IEEE 754 does not fix the sign that `+`,
// `-` or `*` give a NaN result, so a reassociated check may print a
// different sign from Stan Math. The C libraries also spell NaN
// differently: glibc prints "-nan" and MSVC prints "-nan(ind)".
std::string normalize_nan(std::string s) {
  for (const char* from : {"-nan(ind)", "nan(ind)", "-nan"}) {
    const size_t n = std::strlen(from);
    for (size_t at = s.find(from); at != std::string::npos;
         at = s.find(from, at)) {
      s.replace(at, n, "nan");
      at += 3;
    }
  }
  return s;
}

std::string json_vector(const std::vector<double>& v) {
  std::string s = "[";
  char buf[40];
  for (size_t k = 0; k < v.size(); ++k) {
    if (std::isinf(v[k]))
      std::snprintf(buf, sizeof(buf), "%s",
                    v[k] > 0 ? "Infinity" : "-Infinity");
    else
      std::snprintf(buf, sizeof(buf), "%.17g", v[k]);
    s += (k ? ", " : "") + std::string(buf);
  }
  return s + "]";
}

struct Run {
  double lp = 0;
  std::vector<double> grad;
};

// The environment that decides where a program runs, for one compile.
struct JitEnv {
  enum Mode { Outer, Interp, Jit } mode;
  std::string saved_disable, saved_force, saved_sync;
  bool had_disable, had_force, had_sync;
  static void put(const char* k, const char* v) {
    if (v)
      test_setenv(k, v, 1);
    else
      test_unsetenv(k);
  }
  explicit JitEnv(Mode m) : mode(m) {
    const char* d = std::getenv("STANLI_DISABLE_JIT");
    const char* f = std::getenv("STANLI_JIT_FORCE");
    const char* s = std::getenv("STANLI_JIT_SYNC");
    had_disable = d, had_force = f, had_sync = s;
    if (d) saved_disable = d;
    if (f) saved_force = f;
    if (s) saved_sync = s;
    if (m == Interp) {
      put("STANLI_DISABLE_JIT", "1");
    } else if (m == Jit) {
      put("STANLI_DISABLE_JIT", nullptr);
      put("STANLI_JIT_FORCE", "1");
      put("STANLI_JIT_SYNC", "1");
    }
  }
  ~JitEnv() {
    put("STANLI_DISABLE_JIT", had_disable ? saved_disable.c_str() : nullptr);
    put("STANLI_JIT_FORCE", had_force ? saved_force.c_str() : nullptr);
    put("STANLI_JIT_SYNC", had_sync ? saved_sync.c_str() : nullptr);
  }
};

Run run(const std::string& mir, const std::string& data,
        const std::vector<double>& q, JitEnv::Mode mode = JitEnv::Outer) {
  JitEnv env(mode);
  CompiledModel cm = compile_model(mir, DataMap::from_json(data), 1);
  Executor ex(std::move(cm.program));
  if (ex.n_params() != (int64_t)q.size())
    throw std::runtime_error(std::to_string(ex.n_params()) + " parameters");
  for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
  Run r;
  r.grad.assign(q.size(), 0.0);
  r.lp = ex.gradient(r.grad.data());
  return r;
}

uint64_t ordered(double x) {
  uint64_t b;
  std::memcpy(&b, &x, sizeof b);
  return (b >> 63) ? ~b : (b | (uint64_t(1) << 63));
}

// ULPs between two doubles; 0 when both are the same infinity or NaN.
uint64_t ulps(double a, double b) {
  if (std::isnan(a) || std::isnan(b))
    return std::isnan(a) && std::isnan(b) ? 0 : UINT64_MAX;
  if (a == b) return 0;
  const uint64_t x = ordered(a), y = ordered(b);
  return x > y ? x - y : y - x;
}

// Stan Math's std_normal_lcdf(x) and its derivative.
double stan_math_lcdf(double x, double* deriv) {
  stan::math::var xv = x;
  stan::math::var yv = stan::math::std_normal_lcdf(xv);
  stan::math::grad(yv.vi_);
  *deriv = xv.adj();
  const double v = yv.val();
  stan::math::recover_memory();
  return v;
}

bool same_or_nan(double a, double b) {
  return same_bits(a, b) || both_nan(a, b);
}

void near(const std::string& what, double got, double want, double rel) {
  const bool ok =
      (std::isnan(want) && std::isnan(got)) ||
      (std::isinf(want) && got == want) ||
      std::fabs(got - want) <= rel * std::max(1e-300, std::fabs(want)) ||
      got == want;
  if (!ok) {
    std::fprintf(stderr, "FAIL %s: got %.17g want %.17g\n", what.c_str(), got,
                 want);
    ++failures;
  }
}

// Interpreter, JIT and the outer configuration give the same bits.
void parity(const std::string& what, const std::string& mir,
            const std::string& data, const std::vector<double>& q) {
  const Run a = run(mir, data, q, JitEnv::Interp);
  const Run b = run(mir, data, q, JitEnv::Jit);
  bool same = same_or_nan(a.lp, b.lp) && a.grad.size() == b.grad.size();
  for (size_t k = 0; same && k < a.grad.size(); ++k)
    same = same_or_nan(a.grad[k], b.grad[k]);
  expect_true(what + ": interpreter and JIT give the same bits", same);
}

// ----------------------------------------------------------------
// std_normal_lcdf

// Points that cross every branch of the value (Cody's far tail below
// s = -37.5 / sqrt(2) and its cutoff, erfc) and of the derivative (the
// polynomial pieces and A&S 7.1.26), with their edges and ULP neighbours.
std::vector<double> lcdf_grid() {
  std::vector<double> x;
  for (double v = -40.0; v <= 10.0; v += 0.0625) x.push_back(v);
  // Edges in s, times sqrt(2) for y.
  for (double s : {-29.0, -20.0, -10.0, -4.0, -1.0, -0.5, 0.0, 0.1, 0.4, 0.8,
                   1.2, 1.6, 2.0, 2.5, 2.9, 3.0, 6.0, 7.0}) {
    const double y = s * std::sqrt(2.0);
    x.push_back(y);
    x.push_back(std::nextafter(y, -INFINITY));
    x.push_back(std::nextafter(y, INFINITY));
  }
  for (double y : {-37.5, -38.0, -1e3, -1e10, 1e-300, -1e-300, 37.0, 1e3})
    x.push_back(y);
  return x;
}

void std_normal_lcdf_checks() {
  const std::string src = R"(
data { int K; vector[K] c; }
parameters { vector[K] x; }
model { for (k in 1:K) target += c[k] * std_normal_lcdf(x[k]); }
)";
  const std::string mir = stanc("snlcdf", src);
  const std::vector<double> x = lcdf_grid();
  const size_t K = x.size();
  const auto data_for = [&](double c) {
    return "{\"K\": " + std::to_string(K) +
           ", \"c\": " + json_vector(std::vector<double>(K, c)) + "}";
  };
  const Run one = run(mir, data_for(1.0), x);

  // Against Stan Math, whose std_normal_lcdf and derivative the stdlib
  // function follows formula for formula.
  uint64_t max_val_ulp = 0, max_grad_ulp = 0;
  double lp = 0, worst = 0, max_fd = 0, worst_fd = 0;
  for (size_t k = 0; k < K; ++k) {
    stan::math::var xv = x[k];
    stan::math::var yv = stan::math::std_normal_lcdf(xv);
    stan::math::grad(yv.vi_);
    const double deriv = xv.adj();
    lp += yv.val();
    stan::math::recover_memory();
    if (ulps(one.grad[k], deriv) > max_grad_ulp) {
      max_grad_ulp = ulps(one.grad[k], deriv);
      worst = x[k];
    }
    const std::string at = "std_normal_lcdf'(" + std::to_string(x[k]) + ")";
    near(at + " vs Stan Math", one.grad[k], deriv, 1e-9);
    // Central differences where the value is smooth and not saturated.
    if (std::fabs(x[k]) < 30 && x[k] < 8) {
      const double h = 1e-5 * std::max(1.0, std::fabs(x[k]));
      const double fd = (stan::math::std_normal_lcdf(x[k] + h) -
                         stan::math::std_normal_lcdf(x[k] - h)) /
                        (2 * h);
      const double rel = std::fabs(one.grad[k] - fd) / std::fabs(fd);
      if (rel > max_fd) max_fd = rel, worst_fd = x[k];
    }
  }
  near("std_normal_lcdf: log density", one.lp, lp, 1e-13);
  std::printf(
      "std_normal_lcdf: %zu points, max %llu ULP from "
      "Stan Math's derivative (at %.17g); max relative "
      "difference %.3g from finite differences (at %.17g)\n",
      K, (unsigned long long)max_grad_ulp, worst, max_fd, worst_fd);
  // Measured: 7 ULP, at y = -1.5625, in A&S 7.1.26's alternating
  // polynomial, which the program contracts into FMAs and Stan Math does
  // not.
  expect_true("std_normal_lcdf: derivative within 8 ULP of Stan Math",
              max_grad_ulp <= 8);
  // Measured: 6.0e-5, at y = 4.10 (s = 2.9, where the derivative's pieces
  // meet). Stan Math's derivative is an approximation with this method
  // error; the program matches Stan Math to 1e-9 above.
  expect_true("std_normal_lcdf: derivative within 1e-4 of finite differences",
              max_fd <= 1e-4);

  // Values point by point, through StanLIR eval_mir_expr, against Stan Math.
  // On builds with kBlockErfcLanes (arm64, AVX2, WASM), eval_mir_expr routes
  // erfc through block_math::erfc_lane (<= 1 ULP from 80-digit mpmath on
  // s > -4 here; <= 2 ULP in test_block_math_ulp), while Apple libm's
  // std::erfc called by Stan Math is up to 4 ULP off at y = 2.5625 (up to
  // 6 ULP in test_block_math_ulp, where erfc_vs_libm uses bound 8).
  {
    mir::Expr call;
    call.kind = mir::Expr::FunApp;
    call.fn_lib = mir::Expr::Lib::StanLib;
    call.name = "std_normal_lcdf";
    call.unsized = {0, mir::UnsizedLeaf::Real};
    call.data_only = true;
    mir::Expr arg;
    arg.kind = mir::Expr::Var;
    arg.name = "y";
    arg.unsized = {0, mir::UnsizedLeaf::Real};
    arg.data_only = true;
    call.args = {arg};
    double worst_val = 0.0;
    for (double y : x) {
      ir::EvalExprOptions opts;
      opts.bind_data = [&](const std::string& name, ir::OuterValue* view,
                           std::vector<double>* vals) {
        if (name != "y") return false;
        view->kind = ViewKind::Flat;
        view->len = 1;
        view->active = false;
        view->static_var = false;
        *vals = {y};
        return true;
      };
      const auto res = ir::eval_mir_expr(call, opts);
      expect_true("std_normal_lcdf eval_mir_expr ok",
                  res.ok && res.values.size() == 1);
      if (res.ok && res.values.size() == 1) {
        const uint64_t u = ulps(res.values[0], stan::math::std_normal_lcdf(y));
        if (u > max_val_ulp) {
          max_val_ulp = u;
          worst_val = y;
        }
      }
    }
    std::printf(
        "std_normal_lcdf: values max %llu ULP from Stan Math (at %.17g)\n",
        (unsigned long long)max_val_ulp, worst_val);
    expect_true("std_normal_lcdf: values within 8 ULP of Stan Math",
                max_val_ulp <= 8);
  }

  // Linear in dy.
  for (double c : {0.0, -2.5, 3.7}) {
    const Run r = run(mir, data_for(c), x);
    for (size_t k = 0; k < K; ++k)
      near("std_normal_lcdf: c = " + std::to_string(c) + " at " +
               std::to_string(x[k]),
           r.grad[k], c * one.grad[k], 4.5e-16);
  }

  // Non-finite arguments: Stan Math's value, and the table op's gradient
  // (+inf at -inf, 0 at +inf). NaN is rejected, as Stan Math does.
  {
    const std::string one_src = R"(
data { real y; }
parameters { real z; }
model { target += std_normal_lcdf(y + z); }
)";
    const std::string m1 = stanc("snlcdf_inf", one_src);
    const Run lo = run(m1, "{\"y\": -Infinity}", {0.0});
    expect_true("std_normal_lcdf(-inf) = -inf", lo.lp == -INFINITY);
    const Run hi = run(m1, "{\"y\": Infinity}", {0.0});
    expect_true("std_normal_lcdf(+inf) = 0", hi.lp == 0.0);
    near("std_normal_lcdf'(+inf)", hi.grad[0], 0.0, 0.0);
    std::string want, got;
    try {
      stan::math::std_normal_lcdf(std::numeric_limits<double>::quiet_NaN());
    } catch (const std::domain_error& e) {
      want = e.what();
    }
    for (const char* y : {"NaN"}) {
      try {
        run(m1, std::string("{\"y\": ") + y + "}", {0.0});
      } catch (const std::domain_error& e) {
        got = e.what();
      } catch (const std::exception& e) {
        got = std::string("not a domain_error: ") + e.what();
      }
    }
    expect_true("std_normal_lcdf(NaN): Stan Math's error '" + want +
                    "', got '" + got + "'",
                !want.empty() && got.find(want) != std::string::npos);
  }

  parity("std_normal_lcdf", mir, data_for(-2.5), x);

  // std_normal_lccdf(y) is std_normal_lcdf(-y). Test its value and
  // gradient against Stan Math's std_normal_lcdf at -y, out past
  // y = 8.25, where the value is far below the smallest normal number, and
  // test its errors (measured: 7 ULP).
  {
    const std::string lsrc = R"(
data { int K; }
parameters { vector[K] x; }
model { for (k in 1:K) target += std_normal_lccdf(x[k]); }
)";
    const std::string lmir = stanc("snlccdf", lsrc);
    std::vector<double> y = x;
    for (double v : {8.25, 9.0, 12.0, 20.0, 38.0, 1e3}) y.push_back(v);
    const Run r = run(lmir, "{\"K\": " + std::to_string(y.size()) + "}", y);
    uint64_t worst = 0;
    double lp = 0;
    for (size_t k = 0; k < y.size(); ++k) {
      double deriv = 0;
      lp += stan_math_lcdf(-y[k], &deriv);
      worst = std::max(worst, ulps(r.grad[k], -deriv));
    }
    near("std_normal_lccdf: log density", r.lp, lp, 1e-13);
    std::printf(
        "std_normal_lccdf: %zu points, max %llu ULP from the "
        "derivative of Stan Math's std_normal_lcdf at -y\n",
        y.size(), (unsigned long long)worst);
    expect_true("std_normal_lccdf: derivative within 8 ULP of Stan Math",
                worst <= 8);
    const std::string one_src = R"(
data { real y; }
parameters { real z; }
model { target += std_normal_lccdf(y + z); }
)";
    const std::string m1 = stanc("snlccdf_inf", one_src);
    expect_true("std_normal_lccdf(+inf) = -inf",
                run(m1, "{\"y\": Infinity}", {0.0}).lp == -INFINITY);
    expect_true("std_normal_lccdf(-inf) = 0",
                run(m1, "{\"y\": -Infinity}", {0.0}).lp == 0.0);
    // macOS prints "nan" for either sign, so check the spellings of the
    // other C libraries directly.
    for (const char* s : {"is -nan, but", "is nan(ind), but",
                          "is -nan(ind), but", "is nan, but"})
      expect_true(std::string("normalize_nan('") + s + "')",
                  normalize_nan(s) == "is nan, but");
    std::string want, got;
    try {
      stan::math::std_normal_lccdf(std::numeric_limits<double>::quiet_NaN());
    } catch (const std::domain_error& e) {
      want = normalize_nan(e.what());
    }
    try {
      run(m1, "{\"y\": NaN}", {0.0});
    } catch (const std::domain_error& e) {
      got = normalize_nan(e.what());
    } catch (const std::exception& e) {
      got = std::string("not a domain_error: ") + e.what();
    }
    expect_true("std_normal_lccdf(NaN): Stan Math's error '" + want +
                    "', got '" + got + "'",
                !want.empty() && got.find(want) != std::string::npos);
  }
}

// ----------------------------------------------------------------
// log_inv_logit_diff

// The closed forms that the pullback uses, in double: d/da and d/db of
// log_inv_logit_diff(a, b).
double lild_da(double a, double b) {
  return stan::math::inv_logit(-a) + 1.0 / std::expm1(a - b);
}
double lild_db(double a, double b) {
  return -(1.0 / std::expm1(a - b) + stan::math::inv_logit(b));
}

struct Shape {
  const char* name;
  // The Stan type of a container argument, its extents in JSON and the
  // number of elements; "real" for a scalar.
  const char* a_type;
  const char* b_type;
  int n_a, n_b;
  // How the model reads the result, with weights c of the result's shape.
  const char* c_type;
  const char* reduce;
  const char* c_dims;  // JSON shape of c's values: "vector", "matrix", ...
};

// A JSON value of a Stan type with these elements, in storage order.
std::string json_value(const std::string& type, const std::vector<double>& v) {
  if (type == "real")
    return json_vector(v).substr(1, json_vector(v).size() - 2);
  if (type.rfind("matrix", 0) == 0) {
    // matrix[2, 3]: column-major storage, row-major JSON.
    std::string s = "[";
    for (int i = 0; i < 2; ++i) {
      std::vector<double> row;
      for (int j = 0; j < 3; ++j) row.push_back(v[(size_t)(j * 2 + i)]);
      s += (i ? ", " : "") + json_vector(row);
    }
    return s + "]";
  }
  return json_vector(v);
}

void lild_case(const Shape& s, int mask, const std::vector<double>& av,
               const std::vector<double>& bv, double cval) {
  const bool a_par = mask & 1, b_par = mask & 2;
  const std::string tag = std::string("log_inv_logit_diff ") + s.name +
                          " mask " + std::to_string(mask) + " c " +
                          std::to_string(cval);
  std::string data = "data {\n";
  std::string params = "parameters {\n  real z;\n";
  (a_par ? params : data) += std::string("  ") + s.a_type + " a;\n";
  (b_par ? params : data) += std::string("  ") + s.b_type + " b;\n";
  data += std::string("  ") + s.c_type + " c;\n}\n";
  params += "}\n";
  const std::string src =
      data + params +
      "model {\n  target += -0.5 * square(z);\n  target += " + s.reduce +
      ";\n}\n";
  const int n = std::max(s.n_a, s.n_b);
  std::string json = "{";
  json += "\"c\": " + json_value(s.c_type, std::vector<double>(n, cval));
  if (!a_par) json += ", \"a\": " + json_value(s.a_type, av);
  if (!b_par) json += ", \"b\": " + json_value(s.b_type, bv);
  json += "}";
  // Parameters in declaration order: z, a, b.
  std::vector<double> q{0.25};
  if (a_par) q.insert(q.end(), av.begin(), av.end());
  if (b_par) q.insert(q.end(), bv.begin(), bv.end());
  const std::string mir = stanc("lild", src);
  const Run r = run(mir, json, q);

  // References: Stan Math's value and gradient, element by element.
  double lp = -0.5 * 0.25 * 0.25;
  std::vector<double> ga(av.size(), 0.0), gb(bv.size(), 0.0);
  std::vector<double> sm_ga(av.size(), 0.0), sm_gb(bv.size(), 0.0);
  for (int i = 0; i < n; ++i) {
    const size_t ia = s.n_a == 1 ? 0 : (size_t)i;
    const size_t ib = s.n_b == 1 ? 0 : (size_t)i;
    const double a = av[ia], b = bv[ib];
    stan::math::var va = a, vb = b;
    stan::math::var y = stan::math::log_inv_logit_diff(va, vb);
    lp += cval * y.val();
    stan::math::grad(y.vi_);
    sm_ga[ia] += cval * va.adj();
    sm_gb[ib] += cval * vb.adj();
    stan::math::recover_memory();
    ga[ia] += cval * lild_da(a, b);
    gb[ib] += cval * lild_db(a, b);
  }
  near(tag + ": log density vs Stan Math", r.lp, lp, 1e-13);
  size_t at = 1;
  const auto check_side = [&](bool active, const std::vector<double>& closed,
                              const std::vector<double>& sm,
                              const std::vector<double>& v, const char* side) {
    if (!active) return;
    for (size_t k = 0; k < v.size(); ++k, ++at) {
      const std::string w =
          tag + ": d/d" + side + "[" + std::to_string(k) + "]";
      near(w + " vs closed form", r.grad[at], closed[k], 1e-13);
      // Stan Math's d/da cancels for large a (see the .stanfunctions);
      // compare it only where it keeps 9 digits.
      if (side[0] == 'b' || v[k] < 8)
        near(w + " vs Stan Math", r.grad[at], sm[k], 1e-9);
    }
  };
  check_side(a_par, ga, sm_ga, av, "a");
  check_side(b_par, gb, sm_gb, bv, "b");

  // Central differences of the model's own log density, at c = 1.
  if (cval == 1.0 && mask != 0) {
    for (size_t k = 1; k < q.size(); ++k) {
      const double h = 1e-6 * std::max(1.0, std::fabs(q[k]));
      std::vector<double> up = q, down = q;
      up[k] += h;
      down[k] -= h;
      const double fd =
          (run(mir, json, up).lp - run(mir, json, down).lp) / (2 * h);
      // The difference of two log densities resolves no gradient smaller
      // than their rounding error over 2h (d/da at a = 30 is 1e-13).
      const double floor = 4 * 0x1p-52 * std::max(1.0, std::fabs(r.lp)) / h;
      if (!(std::fabs(r.grad[k] - fd) <= 2e-5 * std::fabs(fd) + floor)) {
        std::fprintf(stderr,
                     "FAIL %s: gradient %zu vs finite differences: "
                     "got %.17g want %.17g\n",
                     tag.c_str(), k, r.grad[k], fd);
        ++failures;
      }
    }
    parity(tag, mir, json, q);
  }
}

void log_inv_logit_diff_checks() {
  // a > b, element by element and against each other's first element, so
  // that every broadcast stays in the domain. a reaches 30, where Stan
  // Math's d/da loses 13 digits, and a - b reaches 1e-3.
  const std::vector<double> a6{-3.0, -0.5, 0.4, 2.0, 8.0, 30.0};
  const std::vector<double> b6{-3.5, -12.0, 0.399, -4.0, 7.0, 29.25};
  const std::vector<double> a_hi{-3.0, -0.5, 0.4, 2.0, 8.0, 30.0};
  const double b_lo = -3.25, a_top = 31.0;
  const std::vector<Shape> shapes{
      {"real", "real", "real", 1, 1, "real", "c * log_inv_logit_diff(a, b)",
       ""},
      {"vector", "vector[6]", "vector[6]", 6, 6, "vector[6]",
       "dot_product(c, log_inv_logit_diff(a, b))", ""},
      {"vector,real", "vector[6]", "real", 6, 1, "vector[6]",
       "dot_product(c, log_inv_logit_diff(a, b))", ""},
      {"real,vector", "real", "vector[6]", 1, 6, "vector[6]",
       "dot_product(c, log_inv_logit_diff(a, b))", ""},
      {"row_vector", "row_vector[6]", "row_vector[6]", 6, 6, "row_vector[6]",
       "dot_product(c, log_inv_logit_diff(a, b))", ""},
      {"matrix", "matrix[2, 3]", "matrix[2, 3]", 6, 6, "matrix[2, 3]",
       "sum(c .* log_inv_logit_diff(a, b))", ""},
      {"array", "array[6] real", "array[6] real", 6, 6, "array[6] real",
       "dot_product(to_vector(c), to_vector(log_inv_logit_diff(a, b)))", ""},
  };
  for (const Shape& s : shapes) {
    // Two reals: each pair of the grid in turn.
    std::vector<std::pair<std::vector<double>, std::vector<double>>> args;
    if (s.n_a == 1 && s.n_b == 1) {
      for (size_t k = 0; k < a6.size(); ++k) args.push_back({{a6[k]}, {b6[k]}});
    } else if (s.n_b == 1) {
      args.push_back({a_hi, {b_lo}});
    } else if (s.n_a == 1) {
      args.push_back({{a_top}, b6});
    } else {
      args.push_back({a6, b6});
    }
    for (const auto& [av, bv] : args)
      for (int mask = 0; mask < 4; ++mask)
        for (double c : {1.0, 0.0, -2.5, 3.7}) lild_case(s, mask, av, bv, c);
  }

  // Linear in dy, on the vector form: c times the gradient for c = 1.
  {
    const std::string src = R"(
data { vector[6] b; real c; }
parameters { vector[6] a; }
model { target += c * sum(log_inv_logit_diff(a, b)); }
)";
    const std::string mir = stanc("lild_linear", src);
    const std::string b = json_vector(b6);
    const Run one = run(mir, "{\"b\": " + b + ", \"c\": 1}", a6);
    for (double c : {0.0, -2.5, 3.7}) {
      char cs[32];
      std::snprintf(cs, sizeof cs, "%.17g", c);
      const Run r = run(mir, "{\"b\": " + b + ", \"c\": " + cs + "}", a6);
      for (size_t k = 0; k < a6.size(); ++k)
        near("log_inv_logit_diff linear c = " + std::string(cs), r.grad[k],
             c * one.grad[k], 4.5e-16);
    }
  }

  // Edges, with the arguments in data and a parameter beside them: Stan
  // Math's values at a = +inf, b = -inf, a = b and a < b; and the gradient
  // at a = +inf.
  {
    const std::string src = R"(
data { real a; real b; }
parameters { real t; }
model { target += log_inv_logit_diff(a + 0 * t, b + t); }
)";
    const std::string mir = stanc("lild_edges", src);
    struct Edge {
      double a, b;
    };
    for (const Edge e :
         {Edge{INFINITY, 0.3}, Edge{INFINITY, -2.0}, Edge{1.5, -INFINITY},
          Edge{0.7, 0.7}, Edge{0.2, 0.9}, Edge{-INFINITY, -1.0}}) {
      const std::string json = "{\"a\": " + json_value("real", {e.a}) +
                               ", \"b\": " + json_value("real", {e.b}) + "}";
      const Run r = run(mir, json, {0.0});
      const double want = stan::math::log_inv_logit_diff(e.a, e.b);
      const std::string w = "log_inv_logit_diff(" + std::to_string(e.a) + ", " +
                            std::to_string(e.b) + ")";
      near(w, r.lp, want, 1e-15);
      if (std::isinf(e.a) && e.a > 0)
        near(w + " d/db", r.grad[0], -stan::math::inv_logit(e.b), 1e-15);
    }
  }

  // In a loop over data whose branches the data decide (brms's
  // cumulative_logit_lpmf): loop_data_tables records the loop with the
  // CustomVjp op and its pullback copied whole.
  {
    const std::string src = R"(
functions {
  real cl_lpmf(int y, real mu, vector thres) {
    int K = num_elements(thres);
    if (y == 1) return log_inv_logit(thres[1] - mu);
    if (y == K + 1) return log1m_inv_logit(thres[K] - mu);
    return log_inv_logit_diff(thres[y] - mu, thres[y - 1] - mu);
  }
}
data { int N; array[N] int Y; vector[N] x; }
parameters { ordered[3] c; real b; }
model { for (n in 1:N) target += cl_lpmf(Y[n] | b * x[n], c); }
)";
    const std::string mir = stanc("lild_loop", src);
    std::vector<int> ys;
    std::vector<double> xs;
    for (int n = 0; n < 40; ++n) {
      ys.push_back(1 + (n * 7) % 4);
      xs.push_back(0.1 * (n % 9) - 0.4);
    }
    std::string y_json = "[";
    for (size_t n = 0; n < ys.size(); ++n)
      y_json += (n ? ", " : "") + std::to_string(ys[n]);
    y_json += "]";
    const std::string json =
        "{\"N\": 40, \"Y\": " + y_json + ", \"x\": " + json_vector(xs) + "}";
    // c = (-0.5, -0.5 + exp(0.2), ... + exp(-0.1)), b = 0.8.
    const std::vector<double> q{-0.5, 0.2, -0.1, 0.8};
    const Run r = run(mir, json, q);
    const double c1 = q[0], c2 = c1 + std::exp(q[1]), c3 = c2 + std::exp(q[2]);
    const double c[3] = {c1, c2, c3};
    double lp = q[1] + q[2];            // the ordered transform's log Jacobian
    std::vector<double> g{0, 1, 1, 0};  // d/dc then chained below
    double dc[3] = {0, 0, 0}, db = 0;
    for (size_t n = 0; n < ys.size(); ++n) {
      const double mu = q[3] * xs[n];
      const int y = ys[n];
      if (y == 1) {
        lp += stan::math::log_inv_logit(c[0] - mu);
        const double d = stan::math::inv_logit(-(c[0] - mu));
        dc[0] += d;
        db -= d * xs[n];
      } else if (y == 4) {
        lp += stan::math::log1m_inv_logit(c[2] - mu);
        const double d = -stan::math::inv_logit(c[2] - mu);
        dc[2] += d;
        db -= d * xs[n];
      } else {
        const double a = c[y - 1] - mu, bb = c[y - 2] - mu;
        lp += stan::math::log_inv_logit_diff(a, bb);
        dc[y - 1] += lild_da(a, bb);
        dc[y - 2] += lild_db(a, bb);
        db -= (lild_da(a, bb) + lild_db(a, bb)) * xs[n];
      }
    }
    g[0] = dc[0] + dc[1] + dc[2];
    g[1] += (dc[1] + dc[2]) * std::exp(q[1]);
    g[2] += dc[2] * std::exp(q[2]);
    g[3] = db;
    near("log_inv_logit_diff in a data loop: log density", r.lp, lp, 1e-13);
    for (size_t k = 0; k < g.size(); ++k)
      near("log_inv_logit_diff in a data loop: gradient " + std::to_string(k),
           r.grad[k], g[k], 1e-12);
    parity("log_inv_logit_diff in a data loop", mir, json, q);
  }

  // StanLIR eval_mir_expr: the vector form's values against Stan Math.
  {
    mir::Expr call;
    call.kind = mir::Expr::FunApp;
    call.fn_lib = mir::Expr::Lib::StanLib;
    call.name = "log_inv_logit_diff";
    call.unsized = {0, mir::UnsizedLeaf::Vector};
    call.data_only = true;
    mir::Expr a, b;
    a.kind = b.kind = mir::Expr::Var;
    a.name = "a";
    b.name = "b";
    a.unsized = b.unsized = {0, mir::UnsizedLeaf::Vector};
    a.data_only = b.data_only = true;
    call.args = {a, b};
    ir::EvalExprOptions opts;
    opts.bind_data = [&](const std::string& name, ir::OuterValue* view,
                         std::vector<double>* vals) {
      if (name != "a" && name != "b") return false;
      view->kind = ViewKind::Vector;
      view->len = 6;
      view->active = false;
      view->static_var = false;
      *vals = name == "a" ? a6 : b6;
      return true;
    };
    const auto out = ir::eval_mir_expr(call, opts);
    expect_true("StanLIR log_inv_logit_diff ok",
                out.ok && out.values.size() == 6);
    if (out.ok && out.values.size() == 6) {
      for (size_t k = 0; k < 6; ++k) {
        near("StanLIR log_inv_logit_diff value", out.values[k],
             stan::math::log_inv_logit_diff(a6[k], b6[k]), 1e-14);
      }
    }
  }
}

// ---------------------------------------------------------------- user @vjp

// A user function with @vjp, called from another user function, evaluated for
// values as a standalone StanLIR function and for gradients in the compiled
// StanLIR program. Each pullback is 3 times the true derivative, so a gradient
// that matches shows that the pullback ran. k takes an int actual for a real
// formal; p returns a tuple.
void user_vjp_standalone() {
  const std::string src = R"(
functions {
  tuple(real, real) k_vjp(real a, real b, real y, real dy) {
    return (3 * dy * b, 3 * dy * a);
  }
  @vjp(k_vjp)
  real k(real a, real b) { return a * b; }
  real p_vjp(real x, tuple(real, real) y, tuple(real, real) dy) {
    return 3 * (dy.1 * 2 * x + dy.2 * cos(x));
  }
  @vjp(p_vjp)
  tuple(real, real) p(real x) { return (x * x, sin(x)); }
  real caller(real t) {
    tuple(real, real) q = p(t);
    return k(2, t) + k(t, t) + q.1 + q.2;
  }
}
parameters { real theta; }
model { target += caller(theta); }
)";
  const std::string mir = stanc("user_vjp", src);
  const mir::Program prog = decode_program(mir);
  std::map<std::string, const mir::FunDef*> funs;
  const mir::FunDef* caller = nullptr;
  for (const mir::FunDef& f : prog.fun_defs) {
    funs[mir::function_key(f)] = &f;
    if (f.name == "caller") caller = &f;
  }
  expect_true("user @vjp: caller decoded", caller != nullptr);
  if (caller == nullptr) return;
  ir::CallbackArg t_arg;
  t_arg.len = 1;
  const ir::LowerResult standalone =
      ir::compile_standalone_function(*caller, funs, {t_arg}, false);
  expect_true("user @vjp: standalone compiled", standalone.ok);
  for (double t : {-1.25, 0.5, 2.0}) {
    const double lp = 2 * t + t * t + t * t + std::sin(t);
    const double g = 3 * 2 + 3 * 2 * t + 3 * (2 * t + std::cos(t));
    const std::string at = "user @vjp at " + std::to_string(t);
    if (standalone.ok) {
      ir::StanLirRunner runner(standalone.program);
      double out = 0.0;
      runner.forward_values(&t, &out);
      near(at + ": standalone value", out, lp, 1e-15);
    }
    const Run r = run(mir, "{}", {t});
    near(at + ": program value", r.lp, lp, 1e-15);
    near(at + ": program gradient", r.grad[0], g, 1e-15);
  }
}

// ---------------------------------------------------------------- in a solver
// callback

struct OdeRhs {
  template <typename T0, typename Ty, typename Tth>
  Eigen::Matrix<stan::return_type_t<T0, Ty, Tth>, -1, 1> operator()(
      const T0&, const Eigen::Matrix<Ty, -1, 1>& y, std::ostream*,
      const Tth& th) const {
    Eigen::Matrix<stan::return_type_t<T0, Ty, Tth>, -1, 1> out(1);
    out(0) = stan::math::std_normal_lcdf(th * y(0) - 2) +
             stan::math::log_inv_logit_diff(th + 3, y(0));
    return out;
  }
};

// A solver differentiates its callback with reverse sweeps, so the gradient
// keeps Stan Math's derivatives, its approximate dncdf included (the
// derivative of std_normal_lcdf's primal differs from it by up to 6e-5):
// std_normal_lcdf, a stdlib density, is inlined with its pullback, and
// log_inv_logit_diff calls Stan Math's function (stdlib_reaches_vjp). Both
// rk45, which sweeps the right-hand side, and bdf, which also takes its
// Jacobian.
void in_solver_callback() {
  for (const std::string solver : {"rk45", "bdf"}) {
    const std::string src = R"(
functions {
  vector rhs(real t, vector y, real th) {
    return [std_normal_lcdf(th * y[1] - 2) + log_inv_logit_diff(th + 3, y[1])]';
  }
}
parameters { real th; }
model {
  array[1] vector[1] ys = ode_)" +
                            solver +
                            R"(_tol(rhs, [0.5]', 0, {0.5}, 1e-10, 1e-10,
                                       10000, th);
  target += ys[1][1];
}
)";
    const std::string mir = stanc("ode_callback_" + solver, src);
    for (double th : {0.8, 1.3}) {
      const Run r = run(mir, "{}", {th});
      stan::math::nested_rev_autodiff nested;
      stan::math::var thv = th;
      Eigen::VectorXd y0(1);
      y0 << 0.5;
      const auto ys = solver == "rk45"
                          ? stan::math::ode_rk45_tol(
                                OdeRhs{}, y0, 0.0, std::vector<double>{0.5},
                                1e-10, 1e-10, 10000, nullptr, thv)
                          : stan::math::ode_bdf_tol(
                                OdeRhs{}, y0, 0.0, std::vector<double>{0.5},
                                1e-10, 1e-10, 10000, nullptr, thv);
      stan::math::var lp = ys[0](0);
      lp.grad();
      const std::string at =
          "ODE " + solver + " callback at th = " + std::to_string(th);
      // bdf's Newton iterations at tolerance 1e-10 leave the two solves
      // 3.8e-9 apart (measured at th = 0.8); losing the pullback would put
      // the gradient about 6e-6 off.
      const double tol = solver == "rk45" ? 1e-9 : 1e-8;
      near(at + ": log density", r.lp, lp.val(), tol);
      near(at + ": gradient", r.grad[0], thv.adj(), tol);
    }
  }
}

}  // namespace

int main() {
  in_solver_callback();
  user_vjp_standalone();
  std_normal_lcdf_checks();
  log_inv_logit_diff_checks();
  return finish("test_stdlib_custom_vjp");
}
