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

#include <stanli/block_math_special.hpp>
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

  // Exact 80-digit mpmath reference for log(0.5 * erfc(-s)) evaluated at the
  // rounded double s = y * INV_SQRT_TWO (matching std_normal_lcdf.stanfunctions
  // and Stan Math's std_normal_lcdf.hpp, isolating kernel accuracy from the
  // input multiplication's rounding in deep tails such as y = 37). Stored as
  // IEEE-754 hex floats so values round-trip bitwise identically everywhere.
  static const double kStdNormalLcdfRef80[] = {
      -0x1.924de16d8b4aep+9,
      -0x1.910dee4076f9cp+9,
      -0x1.8fce7afeeb080p+9,
      -0x1.8e8f87a8d7156p+9,
      -0x1.8d51143e2aadap+9,
      -0x1.8c1320bed5492p+9,
      -0x1.8ad5ad2ac64c0p+9,
      -0x1.8998b981ed06ap+9,
      -0x1.885c45c438b50p+9,
      -0x1.872051f1987f0p+9,
      -0x1.85e4de09fb780p+9,
      -0x1.84a9ea0d509edp+9,
      -0x1.836f75fb86ddap+9,
      -0x1.823581d48d09ep+9,
      -0x1.80fc0d9851e3ep+9,
      -0x1.7fc31946c4171p+9,
      -0x1.7e8aa4dfd2399p+9,
      -0x1.7d52b0636acc4p+9,
      -0x1.7c1b3bd17c3a8p+9,
      -0x1.7ae44729f4d9fp+9,
      -0x1.79add26cc2eabp+9,
      -0x1.7877dd99d496dp+9,
      -0x1.774268b117f25p+9,
      -0x1.760d73b27afb6p+9,
      -0x1.74d8fe9deb993p+9,
      -0x1.73a50973579d2p+9,
      -0x1.72719432acc1ap+9,
      -0x1.713e9edbd8aa8p+9,
      -0x1.700c296ec8e4bp+9,
      -0x1.6eda33eb6ae5fp+9,
      -0x1.6da8be51ac0cfp+9,
      -0x1.6c77c8a179a10p+9,
      -0x1.6b4752dac0d1ep+9,
      -0x1.6a175cfd6eb7ep+9,
      -0x1.68e7e70970530p+9,
      -0x1.67b8f0feb28bep+9,
      -0x1.668a7add2232ap+9,
      -0x1.655c84a4abff4p+9,
      -0x1.642f0e553c915p+9,
      -0x1.630217eec06fbp+9,
      -0x1.61d5a17124089p+9,
      -0x1.60a9aadc53b13p+9,
      -0x1.5f7e34303ba5ap+9,
      -0x1.5e533d6cc808fp+9,
      -0x1.5d28c691e4e44p+9,
      -0x1.5bfecf9f7e27ap+9,
      -0x1.5ad558957fa92p+9,
      -0x1.59ac6173d524dp+9,
      -0x1.5883ea3a6a3ccp+9,
      -0x1.575bf2e92a78bp+9,
      -0x1.56347b800145dp+9,
      -0x1.550d83fed9f6dp+9,
      -0x1.53e70c659fc36p+9,
      -0x1.52c114b43dc88p+9,
      -0x1.519b9cea9f077p+9,
      -0x1.5076a508ae66ap+9,
      -0x1.4f522d0e56b0ap+9,
      -0x1.4e2e34fb82946p+9,
      -0x1.4d0abcd01ca4dp+9,
      -0x1.4be7c48c0f58cp+9,
      -0x1.4ac54c2f450adp+9,
      -0x1.49a353b9a7f8ep+9,
      -0x1.4881db2b22445p+9,
      -0x1.4760e2839df18p+9,
      -0x1.464069c304e7ap+9,
      -0x1.452070e940f0bp+9,
      -0x1.4400f7f63bb93p+9,
      -0x1.42e1fee9decfdp+9,
      -0x1.41c385c413a56p+9,
      -0x1.40a58c84c38cbp+9,
      -0x1.3f88132bd7b9fp+9,
      -0x1.3e6b19b939431p+9,
      -0x1.3d4ea02cd11f1p+9,
      -0x1.3c32a68688261p+9,
      -0x1.3b172cc64710cp+9,
      -0x1.39fc32ebf678bp+9,
      -0x1.38e1b8f77ed7cp+9,
      -0x1.37c7bee8c887ep+9,
      -0x1.36ae44bfbbc2ep+9,
      -0x1.35954a7c40a26p+9,
      -0x1.347cd01e3f1f7p+9,
      -0x1.3364d5a59f125p+9,
      -0x1.324d5b1248324p+9,
      -0x1.3136606422157p+9,
      -0x1.301fe59b14303p+9,
      -0x1.2f09eab705d57p+9,
      -0x1.2df46fb7de361p+9,
      -0x1.2cdf749d8460ep+9,
      -0x1.2bcaf967df420p+9,
      -0x1.2ab6fe16d5a31p+9,
      -0x1.29a382aa4e2abp+9,
      -0x1.289087222f5c5p+9,
      -0x1.277e0b7e5f97fp+9,
      -0x1.266c0fbec519fp+9,
      -0x1.255a93e345fa7p+9,
      -0x1.244997ebc82dap+9,
      -0x1.23391bd831832p+9,
      -0x1.22291fa867a5cp+9,
      -0x1.2119a35c501b7p+9,
      -0x1.200aa6f3d044bp+9,
      -0x1.1efc2a6ecd5c7p+9,
      -0x1.1dee2dcd2c77ep+9,
      -0x1.1ce0b10ed285fp+9,
      -0x1.1bd3b433a44f6p+9,
      -0x1.1ac7373b8675fp+9,
      -0x1.19bb3a265d74bp+9,
      -0x1.18afbcf40d9f4p+9,
      -0x1.17a4bfa47b21cp+9,
      -0x1.169a42378a008p+9,
      -0x1.159044ad1e17ap+9,
      -0x1.1486c7051b1adp+9,
      -0x1.137dc93f64950p+9,
      -0x1.12754b5bdde82p+9,
      -0x1.116d4d5a6a4ccp+9,
      -0x1.1065cf3aecd19p+9,
      -0x1.0f5ed0fd485b8p+9,
      -0x1.0e5852a15fa52p+9,
      -0x1.0d525427153e5p+9,
      -0x1.0c4cd58e4b8c2p+9,
      -0x1.0b47d6d6e4c84p+9,
      -0x1.0a435800c300cp+9,
      -0x1.093f590bc817dp+9,
      -0x1.083bd9f7d5c35p+9,
      -0x1.0738dac4cd8cap+9,
      -0x1.06365b7290cfdp+9,
      -0x1.05345c0100bc2p+9,
      -0x1.0432dc6ffe52cp+9,
      -0x1.0331dcbf6a674p+9,
      -0x1.02315cef259e8p+9,
      -0x1.01315cff106edp+9,
      -0x1.0031dcef0b1f7p+9,
      -0x1.fe65b97deb902p+8,
      -0x1.fc68b8dd60a18p+8,
      -0x1.fa6cb7fc34e27p+8,
      -0x1.f871b6da27617p+8,
      -0x1.f677b576f6cadp+8,
      -0x1.f47eb3d261688p+8,
      -0x1.f286b1ec2520fp+8,
      -0x1.f08fafc3ff765p+8,
      -0x1.ee99ad59ad85dp+8,
      -0x1.eca4aaacec06ep+8,
      -0x1.eab0a7bd774a4p+8,
      -0x1.e8bda48b0b394p+8,
      -0x1.e6cba1156354fp+8,
      -0x1.e4da9d5c3ab59p+8,
      -0x1.e2ea995f4c08cp+8,
      -0x1.e0fb951e51921p+8,
      -0x1.df0d909905293p+8,
      -0x1.dd208bcf20393p+8,
      -0x1.db3486c05bc00p+8,
      -0x1.d949816c704d1p+8,
      -0x1.d75f7bd31600ep+8,
      -0x1.d57675f4048bdp+8,
      -0x1.d38e6fcef32d4p+8,
      -0x1.d1a7696398b2ep+8,
      -0x1.cfc162b1ab773p+8,
      -0x1.cddc5bb8e1615p+8,
      -0x1.cbf85478efe3ap+8,
      -0x1.ca154cf18bfabp+8,
      -0x1.c83345226a2ccp+8,
      -0x1.c6523d0b3e882p+8,
      -0x1.c47234abbca2ep+8,
      -0x1.c2932c0397995p+8,
      -0x1.c0b52312820d3p+8,
      -0x1.bed819d82e24ep+8,
      -0x1.bcfc10544d899p+8,
      -0x1.bb21068691676p+8,
      -0x1.b946fc6eaa6b8p+8,
      -0x1.b76df20c48c35p+8,
      -0x1.b595e75f1c1b6p+8,
      -0x1.b3bedc66d39e7p+8,
      -0x1.b1e8d1231df42p+8,
      -0x1.b013c593a93fdp+8,
      -0x1.ae3fb9b8231ffp+8,
      -0x1.ac6cad9038ac7p+8,
      -0x1.aa9aa11b96757p+8,
      -0x1.a8c99459e882cp+8,
      -0x1.a6f9874ada525p+8,
      -0x1.a52a79ee16d6fp+8,
      -0x1.a35c6c4348776p+8,
      -0x1.a18f5e4a190cdp+8,
      -0x1.9fc3500231e1fp+8,
      -0x1.9df8416b3bb19p+8,
      -0x1.9c2e3284dea55p+8,
      -0x1.9a65234ec254cp+8,
      -0x1.989d13c88dc35p+8,
      -0x1.96d603f1e75fep+8,
      -0x1.950ff3ca75033p+8,
      -0x1.934ae351dbee5p+8,
      -0x1.9186d287c0c98p+8,
      -0x1.8fc3c16bc7a2fp+8,
      -0x1.8e01affd93ed2p+8,
      -0x1.8c409e3cc87dcp+8,
      -0x1.8a808c29078c2p+8,
      -0x1.88c179c1f2b04p+8,
      -0x1.870367072ae04p+8,
      -0x1.854653f850707p+8,
      -0x1.838a40950310dp+8,
      -0x1.81cf2cdce1cc0p+8,
      -0x1.801518cf8b05dp+8,
      -0x1.7e5c046c9c796p+8,
      -0x1.7ca3efb3b3382p+8,
      -0x1.7aecdaa46ba7fp+8,
      -0x1.7936c53e6181ap+8,
      -0x1.7781af812fcfbp+8,
      -0x1.75cd996c70ebfp+8,
      -0x1.741a82ffbe7eep+8,
      -0x1.72686c3ab17d9p+8,
      -0x1.70b7551ce227fp+8,
      -0x1.6f073da5e8075p+8,
      -0x1.6d5825d559ecap+8,
      -0x1.6baa0daacdeeep+8,
      -0x1.69fcf525d9693p+8,
      -0x1.6850dc4610f94p+8,
      -0x1.66a5c30b087dcp+8,
      -0x1.64fba9745313dp+8,
      -0x1.63528f8183162p+8,
      -0x1.61aa75322a1aep+8,
      -0x1.60035a85d8f19p+8,
      -0x1.5e5d3f7c1fa17p+8,
      -0x1.5cb824148d67bp+8,
      -0x1.5b14084eb0b53p+8,
      -0x1.5970ec2a172cfp+8,
      -0x1.57cecfa64da20p+8,
      -0x1.562db2c2e015ap+8,
      -0x1.548d957f59b4bp+8,
      -0x1.52ee77db44d69p+8,
      -0x1.515059d62afa8p+8,
      -0x1.4fb33b6f94c5ep+8,
      -0x1.4e171ca70a01bp+8,
      -0x1.4c7bfd7c1198dp+8,
      -0x1.4ae1ddee3195dp+8,
      -0x1.4948bdfcef20bp+8,
      -0x1.47b09da7ce7c9p+8,
      -0x1.46197cee5305fp+8,
      -0x1.44835bcfff2fap+8,
      -0x1.42ee3a4c54816p+8,
      -0x1.415a1862d3952p+8,
      -0x1.3fc6f612fc14ap+8,
      -0x1.3e34d35c4cb73p+8,
      -0x1.3ca3b03e433f6p+8,
      -0x1.3b138cb85c788p+8,
      -0x1.398468ca14342p+8,
      -0x1.37f64472e547bp+8,
      -0x1.36691fb2498a3p+8,
      -0x1.34dcfa87b9d0ep+8,
      -0x1.3351d4f2adeddp+8,
      -0x1.31c7aef29cac6p+8,
      -0x1.303e8886fbcf2p+8,
      -0x1.2eb661af400cep+8,
      -0x1.2d2f3a6add0e3p+8,
      -0x1.2ba912b9456a7p+8,
      -0x1.2a23ea99eaa53p+8,
      -0x1.289fc20c3d2b6p+8,
      -0x1.271c990fac50ap+8,
      -0x1.259a6fa3a64bcp+8,
      -0x1.241945c79834cp+8,
      -0x1.22991b7aee013p+8,
      -0x1.2119f0bd12819p+8,
      -0x1.1f9bc58d6f5e2p+8,
      -0x1.1e1e99eb6d13cp+8,
      -0x1.1ca26dd672f12p+8,
      -0x1.1b27414de7135p+8,
      -0x1.19ad14512e62ap+8,
      -0x1.1833e6dfac8fcp+8,
      -0x1.16bbb8f8c40fbp+8,
      -0x1.15448a9bd6196p+8,
      -0x1.13ce5bc842a1cp+8,
      -0x1.12592c7d6858ap+8,
      -0x1.10e4fcbaa4a50p+8,
      -0x1.0f71cc7f53a1ep+8,
      -0x1.0dff9bcad01a6p+8,
      -0x1.0c8e6a9c73869p+8,
      -0x1.0b1e38f396077p+8,
      -0x1.09af06cf8e63cp+8,
      -0x1.0840d42fb2037p+8,
      -0x1.06d3a11354ecdp+8,
      -0x1.05676d79c9c03p+8,
      -0x1.03fc396261b43p+8,
      -0x1.029204cc6c919p+8,
      -0x1.0128cfb738afap+8,
      -0x1.ff81344425dfdp+7,
      -0x1.fcb2c8188d746p+7,
      -0x1.f9e65aea3bf05p+7,
      -0x1.f71becb7c2231p+7,
      -0x1.f4537d7fadcf5p+7,
      -0x1.f18d0d4089a24p+7,
      -0x1.eec89bf8dd2afp+7,
      -0x1.ec0629a72cd11p+7,
      -0x1.e945b649f9ccbp+7,
      -0x1.e68741dfc21c8p+7,
      -0x1.e3cacc67007cep+7,
      -0x1.e11055de2c5e6p+7,
      -0x1.de57de43b9dbep+7,
      -0x1.dba1659619b1cp+7,
      -0x1.d8ecebd3b9336p+7,
      -0x1.d63a70fb02418p+7,
      -0x1.d389f50a5b403p+7,
      -0x1.d0db7800270c5p+7,
      -0x1.ce2ef9dac4f1cp+7,
      -0x1.cb847a9890a05p+7,
      -0x1.c8dbfa37e2219p+7,
      -0x1.c63578b70dcddp+7,
      -0x1.c390f6146440dp+7,
      -0x1.c0ee724e324f3p+7,
      -0x1.be4ded62c0fb2p+7,
      -0x1.bbaf675055688p+7,
      -0x1.b912e01530d1ap+7,
      -0x1.b67857af907b2p+7,
      -0x1.b3dfce1dada87p+7,
      -0x1.b149435dbd8f7p+7,
      -0x1.aeb4b76df14c2p+7,
      -0x1.ac222a4c75d41p+7,
      -0x1.a9919bf773e9cp+7,
      -0x1.a7030c6d100fep+7,
      -0x1.a4767bab6a7c4p+7,
      -0x1.a1ebe9b09f0a5p+7,
      -0x1.9f63567ac52e0p+7,
      -0x1.9cdcc207efe5bp+7,
      -0x1.9a582c562dacdp+7,
      -0x1.97d59563886d5p+7,
      -0x1.9554fd2e0571ep+7,
      -0x1.92d663b3a5571p+7,
      -0x1.9059c8f263fc5p+7,
      -0x1.8ddf2ce83875cp+7,
      -0x1.8b668f9314fc7p+7,
      -0x1.88eff0f0e6df1p+7,
      -0x1.867b50ff96729p+7,
      -0x1.8408afbd0701ap+7,
      -0x1.81980d2716bd1p+7,
      -0x1.7f29693b9eab8p+7,
      -0x1.7cbcc3f872982p+7,
      -0x1.7a521d5b61028p+7,
      -0x1.77e97562330c9p+7,
      -0x1.7582cc0aac6a0p+7,
      -0x1.731e21528b4dfp+7,
      -0x1.70bb753788594p+7,
      -0x1.6e5ac7b756883p+7,
      -0x1.6bfc18cfa31f6p+7,
      -0x1.699f687e15999p+7,
      -0x1.6744b6c04f944p+7,
      -0x1.64ec0393ecbbdp+7,
      -0x1.62954ef682b83p+7,
      -0x1.604098e5a1183p+7,
      -0x1.5dede15ed13d9p+7,
      -0x1.5b9d285f9647ep+7,
      -0x1.594e6de56cff6p+7,
      -0x1.5701b1edcbbfdp+7,
      -0x1.54b6f4762261fp+7,
      -0x1.526e357bda25ep+7,
      -0x1.502774fc559c6p+7,
      -0x1.4de2b2f4f08fdp+7,
      -0x1.4b9fef62ffecfp+7,
      -0x1.495f2a43d1aacp+7,
      -0x1.47206394acb2fp+7,
      -0x1.44e39b52d0c90p+7,
      -0x1.42a8d17b76715p+7,
      -0x1.4070060bced80p+7,
      -0x1.3e39390103b68p+7,
      -0x1.3c046a58373a0p+7,
      -0x1.39d19a0e83e87p+7,
      -0x1.37a0c820fc853p+7,
      -0x1.3571f48cabf5dp+7,
      -0x1.33451f4e95255p+7,
      -0x1.311a4863b2e84p+7,
      -0x1.2ef16fc8f7df3p+7,
      -0x1.2cca957b4e592p+7,
      -0x1.2aa5b9779835ap+7,
      -0x1.2882dbbaaec59p+7,
      -0x1.2661fc4162acap+7,
      -0x1.24431b087bc12p+7,
      -0x1.2226380cb8ebbp+7,
      -0x1.200b534ad0069p+7,
      -0x1.1df26cbf6dbbbp+7,
      -0x1.1bdb846735633p+7,
      -0x1.19c69a3ec0e02p+7,
      -0x1.17b3ae42a07d7p+7,
      -0x1.15a2c06f5aca0p+7,
      -0x1.1393d0c16c738p+7,
      -0x1.1186df354821dp+7,
      -0x1.0f7bebc756508p+7,
      -0x1.0d72f673f5284p+7,
      -0x1.0b6bff377857ap+7,
      -0x1.0967060e28ea5p+7,
      -0x1.07640af445212p+7,
      -0x1.05630de60047ap+7,
      -0x1.03640edf8289dp+7,
      -0x1.01670ddce8c95p+7,
      -0x1.fed815b488e0cp+6,
      -0x1.fae60ba7368c0p+6,
      -0x1.f6f7fd89ce7f3p+6,
      -0x1.f30deb542ca4dp+6,
      -0x1.ef27d4fe14885p+6,
      -0x1.eb45ba7f30f48p+6,
      -0x1.e7679bcf13919p+6,
      -0x1.e38d78e534800p+6,
      -0x1.dfb751b8f1f20p+6,
      -0x1.dbe526418fc2fp+6,
      -0x1.d816f676370c1p+6,
      -0x1.d44cc24df5b8ap+6,
      -0x1.d08689bfbe165p+6,
      -0x1.ccc44cc266642p+6,
      -0x1.c9060b4ca85f4p+6,
      -0x1.c54bc55520cccp+6,
      -0x1.c1957ad24f024p+6,
      -0x1.bde32bba946acp+6,
      -0x1.ba34d804340a3p+6,
      -0x1.b68a7fa551fd9p+6,
      -0x1.b2e42293f2f89p+6,
      -0x1.af41c0c5fbc19p+6,
      -0x1.aba35a3130a97p+6,
      -0x1.a808eecb35018p+6,
      -0x1.a4727e898a8eap+6,
      -0x1.a0e0096190f81p+6,
      -0x1.9d518f488535dp+6,
      -0x1.99c7103380f96p+6,
      -0x1.96408c177a14dp+6,
      -0x1.92be02e941de4p+6,
      -0x1.8f3f749d848f4p+6,
      -0x1.8bc4e128c8a2ap+6,
      -0x1.884e487f6e2cbp+6,
      -0x1.84dbaa95ae318p+6,
      -0x1.816d075f99f68p+6,
      -0x1.7e025ed11a505p+6,
      -0x1.7a9bb0ddeeee0p+6,
      -0x1.7738fd79ad9ebp+6,
      -0x1.73da4497c1942p+6,
      -0x1.707f862b6aa0fp+6,
      -0x1.6d28c227bc71dp+6,
      -0x1.69d5f87f9dc3ep+6,
      -0x1.66872925c794fp+6,
      -0x1.633c540cc4503p+6,
      -0x1.5ff57926eef5bp+6,
      -0x1.5cb29866723c7p+6,
      -0x1.5973b1bd47b14p+6,
      -0x1.5638c51d36ce2p+6,
      -0x1.5301d277d40e3p+6,
      -0x1.4fced9be7ffb4p+6,
      -0x1.4c9fdae26635bp+6,
      -0x1.4974d5d47c77ap+6,
      -0x1.464dca8581913p+6,
      -0x1.432ab8e5fc5eep+6,
      -0x1.400ba0e63aba7p+6,
      -0x1.3cf082765063ep+6,
      -0x1.39d95d8615e5fp+6,
      -0x1.36c632052771ep+6,
      -0x1.33b6ffe2e3b5bp+6,
      -0x1.30abc70e6aaa4p+6,
      -0x1.2da487769c5a5p+6,
      -0x1.2aa1410a17a2dp+6,
      -0x1.27a1f3b738ea1p+6,
      -0x1.24a69f6c18cfep+6,
      -0x1.21af44168ad52p+6,
      -0x1.1ebbe1a41bfa7p+6,
      -0x1.1bcc780211578p+6,
      -0x1.18e1071d66a78p+6,
      -0x1.15f98ee2ccce0p+6,
      -0x1.13160f3ea8514p+6,
      -0x1.1036881d0fcaep+6,
      -0x1.0d5af969ca4f2p+6,
      -0x1.0a8363104dc8ep+6,
      -0x1.07afc4fbbd4b6p+6,
      -0x1.04e01f16e758bp+6,
      -0x1.0214714c441d3p+6,
      -0x1.fe99770be73e0p+5,
      -0x1.f911fb5b77c22p+5,
      -0x1.f3926f5a0df56p+5,
      -0x1.ee1ad2d9c2424p+5,
      -0x1.e8ab25abed49cp+5,
      -0x1.e34367a123c16p+5,
      -0x1.dde3988932352p+5,
      -0x1.d88bb83318ad5p+5,
      -0x1.d33bc66d06353p+5,
      -0x1.cdf3c30454439p+5,
      -0x1.c8b3adc582031p+5,
      -0x1.c37b867c2f78fp+5,
      -0x1.be4b4cf3188b4p+5,
      -0x1.b92300f40fe1fp+5,
      -0x1.b402a247f9a5bp+5,
      -0x1.aeea30b6c617cp+5,
      -0x1.a9d9ac076c032p+5,
      -0x1.a4d113ffe3073p+5,
      -0x1.9fd068651db70p+5,
      -0x1.9ad7a8fb038f6p+5,
      -0x1.95e6d5846ac04p+5,
      -0x1.90fdedc311c7dp+5,
      -0x1.8c1cf17798dfbp+5,
      -0x1.8743e0617b380p+5,
      -0x1.8272ba3f08011p+5,
      -0x1.7da97ecd5b3fep+5,
      -0x1.78e82dc8566cfp+5,
      -0x1.742ec6ea98dbbp+5,
      -0x1.6f7d49ed77e69p+5,
      -0x1.6ad3b688f6e14p+5,
      -0x1.66320c73becadp+5,
      -0x1.61984b6315c09p+5,
      -0x1.5d06730ad62eep+5,
      -0x1.587c831d65bb6p+5,
      -0x1.53fa7b4babe9fp+5,
      -0x1.4f805b450875dp+5,
      -0x1.4b0e22b7495e9p+5,
      -0x1.46a3d14ea0a62p+5,
      -0x1.424166b599bb7p+5,
      -0x1.3de6e2950e906p+5,
      -0x1.399444941c565p+5,
      -0x1.35498c5817defp+5,
      -0x1.3106b984819e1p+5,
      -0x1.2ccbcbbaf9475p+5,
      -0x1.2898c29b31061p+5,
      -0x1.246d9dc2e049dp+5,
      -0x1.204a5ccdb623dp+5,
      -0x1.1c2eff554b325p+5,
      -0x1.181b84f11312bp+5,
      -0x1.140fed364d590p+5,
      -0x1.100c37b7f604fp+5,
      -0x1.0c106406b5715p+5,
      -0x1.081c71b0cfb7fp+5,
      -0x1.043060421383dp+5,
      -0x1.004c2f43c84d4p+5,
      -0x1.f8dfbc7937f0bp+4,
      -0x1.f136d9611f9fap+4,
      -0x1.e99db441c9ae0p+4,
      -0x1.e2144c180ed29p+4,
      -0x1.da9a9fdaf445bp+4,
      -0x1.d330ae7b8010bp+4,
      -0x1.cbd676e48bce5p+4,
      -0x1.c48bf7fa95cbdp+4,
      -0x1.bd51309b90761p+4,
      -0x1.b6261f9eb004ap+4,
      -0x1.af0ac3d4364c1p+4,
      -0x1.a7ff1c053ca48p+4,
      -0x1.a10326f37bd16p+4,
      -0x1.9a16e35911cfdp+4,
      -0x1.933a4fe845799p+4,
      -0x1.8c6d6b4b47e00p+4,
      -0x1.85b03423f347ap+4,
      -0x1.7f02a90b87aa2p+4,
      -0x1.7864c892649f9p+4,
      -0x1.71d6913fc095ep+4,
      -0x1.6b5801915d334p+4,
      -0x1.64e917fb38c51p+4,
      -0x1.5e89d2e73c9a2p+4,
      -0x1.583a30b4e8210p+4,
      -0x1.51fa2fb8f8a89p+4,
      -0x1.4bc9ce3d0d982p+4,
      -0x1.45a90a7f48f65p+4,
      -0x1.3f97e2b1ec141p+4,
      -0x1.399654faf02b1p+4,
      -0x1.33a45f739ac1dp+4,
      -0x1.2dc200280da04p+4,
      -0x1.27ef3516d21f1p+4,
      -0x1.222bfc305f9bcp+4,
      -0x1.1c7853569cd20p+4,
      -0x1.16d4385c5bdebp+4,
      -0x1.113fa904d0a8fp+4,
      -0x1.0bbaa303016bfp+4,
      -0x1.064523f931188p+4,
      -0x1.00df297843406p+4,
      -0x1.f71161fe3275ep+3,
      -0x1.ec836ff3d058dp+3,
      -0x1.e21477830f2bep+3,
      -0x1.d7c47335701cap+3,
      -0x1.cd935d6ac37f9p+3,
      -0x1.c381305794808p+3,
      -0x1.b98de60382a7dp+3,
      -0x1.afb97847884a9p+3,
      -0x1.a603e0cc2ce99p+3,
      -0x1.9c6d1907a27c4p+3,
      -0x1.92f51a3bcc909p+3,
      -0x1.899bdd74301b9p+3,
      -0x1.80615b83cac89p+3,
      -0x1.77458d02d07f4p+3,
      -0x1.6e486a4c4dcc1p+3,
      -0x1.6569eb7badbffp+3,
      -0x1.5caa086a21ca6p+3,
      -0x1.5408b8abe9fbap+3,
      -0x1.4b85f38d7c05cp+3,
      -0x1.4321b010873e6p+3,
      -0x1.3adbe4e8d3c8dp+3,
      -0x1.32b48878faf73p+3,
      -0x1.2aab90cef6d7dp+3,
      -0x1.22c0f3a086c4bp+3,
      -0x1.1af4a64766b28p+3,
      -0x1.13469dbd56da1p+3,
      -0x1.0bb6ce97f1379p+3,
      -0x1.04452d044a3d2p+3,
      -0x1.f9e35984b3da3p+2,
      -0x1.eb78824054e94p+2,
      -0x1.dd49b9e992645p+2,
      -0x1.cf56e535ede51p+2,
      -0x1.c19fe7d7280aap+2,
      -0x1.b424a46f893fcp+2,
      -0x1.a6e4fc8593c04p+2,
      -0x1.99e0d07717249p+2,
      -0x1.8d17ff6b9d690p+2,
      -0x1.808a674629108p+2,
      -0x1.7437e4963ba9ap+2,
      -0x1.682052881bae4p+2,
      -0x1.5c438ad4505e9p+2,
      -0x1.50a165ae49ea5p+2,
      -0x1.4539b9b22bf33p+2,
      -0x1.3a0c5bd1b0297p+2,
      -0x1.2f191f40168b1p+2,
      -0x1.245fd55d18990p+2,
      -0x1.19e04d9ed4ad5p+2,
      -0x1.0f9a557aa6896p+2,
      -0x1.058db84ce229dp+2,
      -0x1.f7747e7ecbff3p+1,
      -0x1.e43f625df3b25p+1,
      -0x1.d17ba51ee01aap+1,
      -0x1.bf28ca9cfdd04p+1,
      -0x1.ad46516a91e1fp+1,
      -0x1.9bd3b29116ccbp+1,
      -0x1.8ad0614ed69d3p+1,
      -0x1.7a3bcad1b5709p+1,
      -0x1.6a1555ef22a0dp+1,
      -0x1.5a5c62d92a9d4p+1,
      -0x1.4b104ad0a7df4p+1,
      -0x1.3c305fd496b5bp+1,
      -0x1.2dbbec4e95cb5p+1,
      -0x1.1fb232bca4865p+1,
      -0x1.12126d5838b62p+1,
      -0x1.04dbcdbace98fp+1,
      -0x1.f01af900426ebp+0,
      -0x1.d74d31cc8afc1p+0,
      -0x1.bf4c70d7e0ffbp+0,
      -0x1.a816ccda81fb3p+0,
      -0x1.91aa477eeb9b0p+0,
      -0x1.7c04cc981c29dp+0,
      -0x1.67243157cb1a7p+0,
      -0x1.53063385ec829p+0,
      -0x1.3fa878bb04a8ap+0,
      -0x1.2d088d9f06be4p+0,
      -0x1.1b23e52eb3509p+0,
      -0x1.09f7d809a7664p+0,
      -0x1.f303479718557p-1,
      -0x1.d37cd4e62f097p-1,
      -0x1.b55663b39e253p-1,
      -0x1.9889c67f7ece1p-1,
      -0x1.7d1095dd2ee18p-1,
      -0x1.62e42fefa39efp-1,
      -0x1.49fdb8239277dp-1,
      -0x1.3256172f7f1bep-1,
      -0x1.1be5fb61faedbp-1,
      -0x1.06a5d946812dbp-1,
      -0x1.e51bd952ab530p-2,
      -0x1.bf2c740535475p-2,
      -0x1.9b6d20a0dde6dp-2,
      -0x1.79cd16ce909a4p-2,
      -0x1.5a3b2d7dc2077p-2,
      -0x1.3ca5e181de6b4p-2,
      -0x1.20fb5d3ae2fc1p-2,
      -0x1.0729814d5233dp-2,
      -0x1.de3bdcd36e805p-3,
      -0x1.b18c203eca063p-3,
      -0x1.881e51622dba0p-3,
      -0x1.61ccbbb9543afp-3,
      -0x1.3e718d02d6b2ep-3,
      -0x1.1de6f2151f498p-3,
      -0x1.000734fb251f6p-3,
      -0x1.c959b81a23308p-4,
      -0x1.9765935cec1a2p-4,
      -0x1.69e8b8a516e7ep-4,
      -0x1.409b1cbf09397p-4,
      -0x1.1b362b09643d5p-4,
      -0x1.f2ea0451cba5cp-5,
      -0x1.b6295bcbdfd70p-5,
      -0x1.7fa8bab7b746ap-5,
      -0x1.4eeb295cf908cp-5,
      -0x1.2378b318ff16ap-5,
      -0x1.f9bd6774eea47p-6,
      -0x1.b5603055b1f08p-6,
      -0x1.790b233d099bcp-6,
      -0x1.43fb75985b778p-6,
      -0x1.157a5dee91096p-6,
      -0x1.d9ba4b941fab8p-7,
      -0x1.930a407478270p-7,
      -0x1.55bf0c720e2f0p-7,
      -0x1.20ca757a34e1fp-7,
      -0x1.e669e2ad6f8f6p-8,
      -0x1.9839b4bf6a86cp-8,
      -0x1.556b05133fde0p-8,
      -0x1.1c8c5555ca7bcp-8,
      -0x1.d8a38fd1944aep-9,
      -0x1.8725862e57973p-9,
      -0x1.428f000428063p-9,
      -0x1.090d201df5328p-9,
      -0x1.b2098ae7a30abp-10,
      -0x1.621b527ca013fp-10,
      -0x1.1fdb3d8cc7699p-10,
      -0x1.d250071dfcd58p-11,
      -0x1.785576ed5e49ep-11,
      -0x1.2e9d57dce6d10p-11,
      -0x1.e4e6a1a17b7c9p-12,
      -0x1.831407d9a7e8fp-12,
      -0x1.33dc3c3c942ccp-12,
      -0x1.e7ea5096f411ap-13,
      -0x1.81381cce613acp-13,
      -0x1.2f051a65b3d6ap-13,
      -0x1.daf7042759b2cp-14,
      -0x1.72dd88cd50954p-14,
      -0x1.2082ebc0ea10dp-14,
      -0x1.bf3a7383e9123p-15,
      -0x1.595847a038622p-15,
      -0x1.09ae8d0ec8469p-15,
      -0x1.97457bfb4c575p-16,
      -0x1.36ff6bb50c785p-16,
      -0x1.d931d6ba5e3fep-17,
      -0x1.66a63a5c5cc3ep-17,
      -0x1.0ed1297173ce1p-17,
      -0x1.9776056d2b401p-18,
      -0x1.3160ef0b6b633p-18,
      -0x1.c8075ba2daa85p-19,
      -0x1.533912c78e5dep-19,
      -0x1.f6c726add6fa8p-20,
      -0x1.7332494a06ce3p-20,
      -0x1.110576b9a1bf3p-20,
      -0x1.901d14608fe73p-21,
      -0x1.24149f1017431p-21,
      -0x1.a8d4062fbb0dbp-22,
      -0x1.33ca320550a57p-22,
      -0x1.bc4edbbe2a3ebp-23,
      -0x1.3f7a8f1d85191p-23,
      -0x1.c9b4b869e178ap-24,
      -0x1.46a16da81718ep-24,
      -0x1.d06bc3a24f2b0p-25,
      -0x1.48eb8d145ee8cp-25,
      -0x1.d024987aa386dp-26,
      -0x1.463cfad077b93p-26,
      -0x1.c8e0581c5c186p-27,
      -0x1.3eb3453d3c89cp-27,
      -0x1.baf0b9ad15589p-28,
      -0x1.32a35e3ed86a7p-28,
      -0x1.a6f21245c8821p-29,
      -0x1.2293637cac573p-29,
      -0x1.8dbff0d5d92a1p-30,
      -0x1.0f30ef02d1647p-30,
      -0x1.706576a6b6b5fp-31,
      -0x1.f289d488f4b30p-32,
      -0x1.500afb59fb387p-32,
      -0x1.c34c28f425870p-33,
      -0x1.2de2be7fee36ep-33,
      -0x1.9256fc313e2bep-34,
      -0x1.0b166503528c7p-34,
      -0x1.61404b2dbe8dap-35,
      -0x1.d16d9327e5a38p-36,
      -0x1.317156a78b157p-36,
      -0x1.8f5e8ff573a11p-37,
      -0x1.041789eb78ba1p-37,
      -0x1.517a675e7c4f4p-38,
      -0x1.b437009ea5544p-39,
      -0x1.18d757bdec25ep-39,
      -0x1.683c36759b41bp-40,
      -0x1.cc4e2c3dd5a19p-41,
      -0x1.24f60a258d74cp-41,
      -0x1.737b4f60f6163p-42,
      -0x1.d53e3e82dacf3p-43,
      -0x1.273afc26d1ff6p-43,
      -0x1.721278ef40c11p-44,
      -0x1.ce1ba4873948dp-45,
      -0x1.1f68f3dbb81d0p-45,
      -0x1.6423e83b1d819p-46,
      -0x1.b79cff2b8cae7p-47,
      -0x1.0e48be68a86a0p-47,
      -0x1.4b13ea9a9f5a1p-48,
      -0x1.93fd039c0ebbfp-49,
      -0x1.eb0fed119b0d2p-50,
      -0x1.294e2d05d7019p-50,
      -0x1.669d2c90d55b4p-51,
      -0x1.aee7279e135c3p-52,
      -0x1.01e30a1d54c6dp-52,
      -0x1.337e60292dba6p-53,
      -0x1.6d3ba010ac797p-54,
      -0x1.b02549ac1557fp-55,
      -0x1.fd59ae3f713ddp-56,
      -0x1.2b04e18d608cap-56,
      -0x1.5dbbaccf1a4b5p-57,
      -0x1.97795639a4589p-58,
      -0x1.d8eb99f7f76fdp-59,
      -0x1.1161eda52cce6p-59,
      -0x1.3ada639cabc6ap-60,
      -0x1.6937c8409f9f4p-61,
      -0x1.9cd063226c863p-62,
      -0x1.d5f6652152268p-63,
      -0x1.0a7afbb1ee64ep-63,
      -0x1.2d09921673b1ep-64,
      -0x1.52c3d0bd101e6p-65,
      -0x1.7bc043a6ae6b5p-66,
      -0x1.a80dfeb2b1c3bp-67,
      -0x1.d7b376f51f86cp-68,
      -0x1.0556b305e774ap-68,
      -0x1.2076dfc9f4ce7p-69,
      -0x1.3d2d60a5c14a4p-70,
      -0x1.5b67134d2dd4ap-71,
      -0x1.7b0a441470d15p-72,
      -0x1.9bf677e73ef89p-73,
      -0x1.be04543a44683p-74,
      -0x1.e105a84801c98p-75,
      -0x1.0262cd22e07bep-75,
      -0x1.14847d3a5212ap-76,
      -0x1.26c75e84fb0fap-77,
      -0x1.a6d1134dc06e6p+9,
      -0x1.a6d1134dc06eap+9,
      -0x1.a6d1134dc06e5p+9,
      -0x1.944332940ffe5p+8,
      -0x1.944332940ffe5p+8,
      -0x1.944332940ffe3p+8,
      -0x1.9e4aca00c68d3p+6,
      -0x1.9e4aca00c68d3p+6,
      -0x1.9e4aca00c68d0p+6,
      -0x1.2ae5122120006p+4,
      -0x1.2ae5122120006p+4,
      -0x1.2ae5122120004p+4,
      -0x1.4578eb8fbdfcep+1,
      -0x1.4578eb8fbdfcep+1,
      -0x1.4578eb8fbdfccp+1,
      -0x1.6d9bc874aa75dp+0,
      -0x1.6d9bc874aa75dp+0,
      -0x1.6d9bc874aa75cp+0,
      -0x1.62e42fefa39efp-1,
      -0x1.62e42fefa39efp-1,
      -0x1.62e42fefa39efp-1,
      -0x1.2c5301598cd50p-1,
      -0x1.2c5301598cd50p-1,
      -0x1.2c5301598cd50p-1,
      -0x1.58ad0a49fef73p-2,
      -0x1.58ad0a49fef73p-2,
      -0x1.58ad0a49fef71p-2,
      -0x1.1abcc2b563fb6p-3,
      -0x1.1abcc2b563fb7p-3,
      -0x1.1abcc2b563fb3p-3,
      -0x1.77d86c2c95067p-5,
      -0x1.77d86c2c9506bp-5,
      -0x1.77d86c2c95067p-5,
      -0x1.85d14efd015ecp-7,
      -0x1.85d14efd015f1p-7,
      -0x1.85d14efd015e0p-7,
      -0x1.32eb4a39d5b5dp-9,
      -0x1.32eb4a39d5b67p-9,
      -0x1.32eb4a39d5b5dp-9,
      -0x1.aac3773d192fdp-13,
      -0x1.aac3773d1930fp-13,
      -0x1.aac3773d192fdp-13,
      -0x1.58c1ed90ec004p-16,
      -0x1.58c1ed90ec014p-16,
      -0x1.58c1ed90ebfe3p-16,
      -0x1.729e7c73b43adp-17,
      -0x1.729e7c73b43c0p-17,
      -0x1.729e7c73b4389p-17,
      -0x1.8cf81557d206bp-57,
      -0x1.8cf81557d20b6p-57,
      -0x1.8cf81557d1fd4p-57,
      -0x1.94a28136fa6d8p-76,
      -0x1.94a28136fa78bp-76,
      -0x1.94a28136fa67fp-76,
      -0x1.61d5a17124089p+9,
      -0x1.6b4752dac0d1ep+9,
      -0x1.e849f4e8915b9p+18,
      -0x1.5af1d78b58c41p+65,
      -0x1.62e42fefa39efp-1,
      -0x1.62e42fefa39efp-1,
      -0x1.eaccc6bfeadb8p-995,
      -0x0.0p+0,
  };
  expect_true(
      "std_normal_lcdf: ref table matches grid size",
      sizeof(kStdNormalLcdfRef80) / sizeof(kStdNormalLcdfRef80[0]) == K);

  // Values point by point, through StanLIR eval_mir_expr, checked at <= 2 ULP
  // against the 80-digit mpmath reference. Distance from Stan Math (platform
  // libm std::erfc) is printed for diagnostics only.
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
    uint64_t max_ref_ulp = 0;
    double worst_val = 0.0, worst_ref_y = 0.0;
    for (size_t k = 0; k < K; ++k) {
      const double y = x[k];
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
        const uint64_t u_ref = ulps(res.values[0], kStdNormalLcdfRef80[k]);
        if (u_ref > max_ref_ulp) {
          max_ref_ulp = u_ref;
          worst_val = y;
        }
        const uint64_t u_sm =
            ulps(res.values[0], stan::math::std_normal_lcdf(y));
        if (u_sm > max_val_ulp) {
          max_val_ulp = u_sm;
          worst_ref_y = y;
        }
      }
    }
    std::printf(
        "std_normal_lcdf: values max %llu ULP from 80-digit ref (at %.17g); "
        "%llu ULP from Stan Math (at %.17g)\n",
        (unsigned long long)max_ref_ulp, worst_val,
        (unsigned long long)max_val_ulp, worst_ref_y);
    // On kBlockErfcLanes builds (arm64, AVX2, WASM), erfc_scalar uses
    // block_math::erfc_lane (<= 2 ULP from 80-digit truth). On SSE2 baseline
    // builds (win_amd64, macosx_10_15_x86_64) erfc_scalar delegates to
    // platform libm std::erfc (Windows UCRT reaches 3 ULP at y = 3.875;
    // Apple x86-64 libm reaches 5 ULP at y = 2.5625, 1 ULP from Stan Math).
    constexpr uint64_t kRefUlpBound =
        stanli::block_math::kBlockErfcLanes ? 2 : 6;
    expect_true("std_normal_lcdf: values within 80-digit ref ULP bound",
                max_ref_ulp <= kRefUlpBound);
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
