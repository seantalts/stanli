// StanLIR MIR-lowered binary builtins vs the graph kernel table.
#include "oplist.hpp"

#include <stanli/mir.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace {

using stanli::mir::Expr;
using stanli::mir::FunDef;
using stanli::mir::Stmt;
using stanli::mir::UnsizedLeaf;
using stanli::mir::UnsizedView;

int failures = 0;

UnsizedView arg_view(size_t n, bool is_int = false) {
  return n == 1 ? UnsizedView{0, is_int ? UnsizedLeaf::Int : UnsizedLeaf::Real}
                : UnsizedView{is_int ? uint8_t(1) : uint8_t(0),
                              is_int ? UnsizedLeaf::Int : UnsizedLeaf::Vector};
}

// A variable of n reals: a real, or a vector of n. The types are the ones
// stanc3 gives, which choose the overload of a runtime/stdlib function.
Expr variable(std::string name, size_t n, bool is_int = false) {
  Expr e;
  e.kind = Expr::Var;
  e.name = std::move(name);
  e.unsized = arg_view(n, is_int);
  return e;
}

Expr call_expr(std::string name, std::vector<Expr> args, size_t n) {
  Expr e;
  e.kind = Expr::FunApp;
  e.name = std::move(name);
  e.args = std::move(args);
  e.unsized = arg_view(n, false);
  e.fn_lib = Expr::Lib::StanLib;
  return e;
}

Stmt returning(Expr value) {
  Stmt s;
  s.kind = Stmt::Return;
  s.has_init = true;
  s.rhs = std::move(value);
  return s;
}

// A function that returns name(a, b), for a of na values and b of nb (an
// int array where `int_a` or `int_b` says so).
FunDef binary_fun(const std::string& name, size_t na, size_t nb,
                  bool int_a = false, bool int_b = false) {
  const size_t nout = std::max(na, nb);
  FunDef f;
  f.name = "binary_rhs";
  f.arg_names = {"a", "b"};
  f.arg_views = {arg_view(na, int_a), arg_view(nb, int_b)};
  f.results = {arg_view(nout, false)};
  f.body = {returning(call_expr(
      name, {variable("a", na, int_a), variable("b", nb, int_b)}, nout))};
  return f;
}

stanli::ir::CallbackArg real_arg(size_t n) {
  stanli::ir::CallbackArg a;
  a.len = (int)n;
  if (n != 1) a.dims = {(int64_t)n};
  return a;
}

stanli::ir::CallbackArg int_arg(const std::vector<int>& xs) {
  stanli::ir::CallbackArg a;
  a.is_int = true;
  a.ints = xs;
  a.len = (int)xs.size();
  if (xs.size() != 1) a.dims = {(int64_t)xs.size()};
  return a;
}

uint64_t bits(double x) {
  uint64_t out;
  std::memcpy(&out, &x, sizeof(out));
  return out;
}

uint64_t ordered(double x) {
  const uint64_t b = bits(x);
  return (b >> 63) ? ~b : (b | (uint64_t(1) << 63));
}

bool close(double got, double want, uint64_t max_ulps = 2) {
  if (std::isnan(want)) return std::isnan(got);
  if (!std::isfinite(want) || !std::isfinite(got)) return got == want;
  const uint64_t g = ordered(got), w = ordered(want);
  return (g > w ? g - w : w - g) <= max_ulps;
}

void expect_close(const std::string& what, double got, double want,
                  uint64_t max_ulps = 2) {
  if (close(got, want, max_ulps)) return;
  ++failures;
  std::printf("FAIL %-32s got %.17g want %.17g\n", what.c_str(), got, want);
}

void check_shape(const std::string& tag, const std::string& name,
                 uint16_t opcode, const std::vector<double>& av,
                 const std::vector<double>& bv) {
  const int64_t n = std::max((int64_t)av.size(), (int64_t)bv.size());
  const auto ref =
      stanli::testutil::run_op_sum(opcode, n, {av, bv}, {true, true});
  FunDef f = binary_fun(name, av.size(), bv.size());
  const std::map<std::string, const FunDef*> defs{{f.name, &f}};

  {
    const auto r = stanli::ir::compile_standalone_function(
        f, defs, {real_arg(av.size()), real_arg(bv.size())}, false);
    if (!r.ok) {
      ++failures;
      std::printf("FAIL %-32s compile refused: %s\n", tag.c_str(),
                  r.why.c_str());
      return;
    }
    stanli::ir::StanLirRunner run(r.program);
    std::vector<double> in = av;
    in.insert(in.end(), bv.begin(), bv.end());
    std::vector<double> out((size_t)r.program->n_outputs());
    run.forward_values(in.data(), out.data());
    double sum = 0;
    for (double x : out) sum += x;
    // Scalar lbeta uses block_math::lgamma_scalar, which can differ by a few
    // ULPs under near-cancellation at (0.9, 1.1).
    const uint64_t max_ulps = (name == "lbeta" && n == 1) ? 8 : 2;
    expect_close(tag + " StanLIR", sum, ref.value, max_ulps);
  }
}

void check_binary(const std::string& name, uint16_t opcode,
                  const std::vector<double>& av,
                  const std::vector<double>& bv) {
  check_shape(name + " vv", name, opcode, av, bv);
  check_shape(name + " vs", name, opcode, av, {bv[0]});
  check_shape(name + " sv", name, opcode, {av[0]}, bv);
  check_shape(name + " ss", name, opcode, {av[0]}, {bv[0]});
}

template <bool IntFirst>
void check_int_shape(const std::string& tag, const std::string& name,
                     uint16_t opcode, const std::vector<double>& rv,
                     const std::vector<int>& iv) {
  const int64_t n = std::max((int64_t)rv.size(), (int64_t)iv.size());
  const std::vector<double> idbl(iv.begin(), iv.end());
  const auto ref =
      IntFirst
          ? stanli::testutil::run_op_sum(opcode, n, {idbl, rv}, {false, true})
          : stanli::testutil::run_op_sum(opcode, n, {rv, idbl}, {true, false});
  FunDef f = IntFirst ? binary_fun(name, iv.size(), rv.size(), true, false)
                      : binary_fun(name, rv.size(), iv.size(), false, true);
  const std::map<std::string, const FunDef*> defs{{f.name, &f}};

  {
    const auto ai = int_arg(iv);
    const auto ar = real_arg(rv.size());
    const auto r = stanli::ir::compile_standalone_function(
        f, defs,
        IntFirst ? std::vector<stanli::ir::CallbackArg>{ai, ar}
                 : std::vector<stanli::ir::CallbackArg>{ar, ai},
        false);
    if (!r.ok) {
      ++failures;
      std::printf("FAIL %-32s compile refused: %s\n", tag.c_str(),
                  r.why.c_str());
      return;
    }
    stanli::ir::StanLirRunner run(r.program);
    std::vector<double> out((size_t)r.program->n_outputs());
    run.forward_values(rv.data(), out.data());
    double sum = 0;
    for (double x : out) sum += x;
    // Scalar lbeta uses block_math::lgamma_scalar, which can differ by a few
    // ULPs under near-cancellation at (0.9, 1.1).
    const uint64_t max_ulps = (name == "lbeta" && n == 1) ? 8 : 2;
    expect_close(tag + " StanLIR", sum, ref.value, max_ulps);
  }
}

template <bool IntFirst>
void check_int_binary(const std::string& name, uint16_t opcode,
                      const std::vector<double>& rv,
                      const std::vector<int>& iv) {
  check_int_shape<IntFirst>(name + " vv", name, opcode, rv, iv);
  check_int_shape<IntFirst>(name + " vs", name, opcode, rv, {iv[0]});
  check_int_shape<IntFirst>(name + " sv", name, opcode, {rv[0]}, iv);
  check_int_shape<IntFirst>(name + " ss", name, opcode, {rv[0]}, {iv[0]});
}

}  // namespace

int main() {
  using namespace stanli;

  // Free-sign pairs.
  const std::vector<double> xs{0.5, -1.2, 2.0, 0.3};
  const std::vector<double> ys{1.5, 0.7, -0.4, 2.2};
  // Positive pairs, for the log-domain functions.
  const std::vector<double> ps{0.9, 1.7, 0.35, 2.4};
  const std::vector<double> qs{1.1, 0.6, 2.2, 0.8};
  // n >= k >= 0, for lchoose.
  const std::vector<double> ns{7.5, 4.0, 9.25, 6.0};
  const std::vector<double> ks{2.5, 1.0, 3.0, 0.5};
  // a > b elementwise AND against each other's first element, so every
  // broadcast shape stays inside log_inv_logit_diff/log_diff_exp's support.
  const std::vector<double> hi{1.5, 0.7, 2.0, 2.2};
  const std::vector<double> lo{0.5, -1.2, -0.4, 0.3};

  check_binary("atan2", OP_ATAN2, xs, ys);
  check_binary("beta", OP_BETA_FN, ps, qs);
  check_binary("fdim", OP_FDIM, xs, ys);
  check_binary("fmax", OP_FMAX, xs, ys);
  check_binary("fmin", OP_FMIN, xs, ys);
  check_binary("fmod", OP_FMOD, xs, ys);
  check_binary("gamma_p", OP_GAMMA_P, ps, qs);
  check_binary("gamma_q", OP_GAMMA_Q, ps, qs);
  check_binary("hypot", OP_HYPOT, xs, ys);
  check_binary("hypergeometric_1F0", OP_HYPERGEOMETRIC_1F0, xs,
               {0.1, -0.5, 0.25, 0.75});
  check_binary("lbeta", OP_LBETA, ps, qs);
  check_binary("lchoose", OP_LCHOOSE, ns, ks);
  check_binary("binomial_coefficient_log", OP_LCHOOSE, ns, ks);
  check_binary("lmultiply", OP_LMULTIPLY, xs, qs);
  check_binary("multiply_log", OP_LMULTIPLY, xs, qs);
  check_binary("log_falling_factorial", OP_LOG_FALLING_FACTORIAL, ns, ks);
  check_binary("log_inv_logit_diff", OP_LOG_INV_LOGIT_DIFF, hi, lo);
  check_binary("log_modified_bessel_first_kind", OP_LOG_MODIFIED_BESSEL_1, ps,
               qs);
  check_binary("log_rising_factorial", OP_LOG_RISING_FACTORIAL, ps, qs);
  check_binary("owens_t", OP_OWENS_T, xs, ys);
  check_binary("log_sum_exp", OP_LSE2, xs, ys);
  check_binary("log_diff_exp", OP_LOG_DIFF_EXP, hi, lo);
  check_binary("pow", OP_POW, ps, ys);
  check_binary("add", OP_ADD, xs, ys);
  check_binary("subtract", OP_SUB, xs, ys);
  check_binary("divide", OP_DIV, xs, qs);
  check_binary("elt_multiply", OP_MUL, xs, ys);
  check_binary("elt_divide", OP_DIV, xs, qs);

  const std::vector<int> orders{0, 1, 2, 3};
  check_int_binary<true>("bessel_first_kind", OP_BESSEL_1, xs, orders);
  check_int_binary<true>("bessel_second_kind", OP_BESSEL_2, ps, orders);
  check_int_binary<true>("modified_bessel_first_kind", OP_MODIFIED_BESSEL_1, xs,
                         orders);
  check_int_binary<true>("modified_bessel_second_kind", OP_MODIFIED_BESSEL_2,
                         ps, orders);
  check_int_binary<true>("binary_log_loss", OP_BINARY_LOG_LOSS,
                         {0.2, 0.6, 0.35, 0.8}, {0, 1, 1, 0});
  check_int_binary<true>("lmgamma", OP_LMGAMMA, {0.9, 1.7, 1.35, 2.4},
                         {1, 2, 1, 2});

  const std::vector<int> counts{0, 1, 2, 3};
  check_int_binary<false>("falling_factorial", OP_FALLING_FACTORIAL, ps,
                          counts);
  check_int_binary<false>("rising_factorial", OP_RISING_FACTORIAL, ps, counts);
  check_int_binary<false>("ldexp", OP_LDEXP, xs, {-2, 0, 1, 5});

  // Scalar-exponent block pow (len > kBlockPowMinLen, strides == 2):
  // verify forward values and exact pow_rule gradients (interp + native).
  {
    constexpr size_t kN = 40;
    const auto check_pow_vs = [&](const std::string& tag,
                                  const std::vector<double>& av, double b,
                                  bool check_grad) {
      stanli::ir::LowerResult r;
      std::vector<double> in;
      if (check_grad) {
        FunDef f;
        f.name = "pow_cb";
        f.arg_names = {"t", "y", "b"};
        f.arg_views = {arg_view(1), arg_view(kN), arg_view(1)};
        f.results = {arg_view(kN)};
        f.body = {returning(
            call_expr("pow", {variable("y", kN), variable("b", 1)}, kN))};
        const std::map<std::string, const FunDef*> defs{{f.name, &f}};
        stanli::ir::CallbackArg b_arg = real_arg(1);
        b_arg.is_param = true;
        r = stanli::ir::compile_ode_callback(f, defs, (int)kN, {b_arg}, false);
        in.push_back(0.0);  // t
        in.insert(in.end(), av.begin(), av.end());
        in.push_back(b);
      } else {
        FunDef f = binary_fun("pow", kN, 1);
        const std::map<std::string, const FunDef*> defs{{f.name, &f}};
        r = stanli::ir::compile_standalone_function(
            f, defs, {real_arg(kN), real_arg(1)}, false);
        in = av;
        in.push_back(b);
      }
      if (!r.ok) {
        ++failures;
        std::printf("FAIL %-32s compile refused: %s\n", tag.c_str(),
                    r.why.c_str());
        return;
      }
      std::vector<double> ref_val(kN), ref_da(kN);
      double ref_db = 0.0;
      if (check_grad) {
        for (size_t i = 0; i < kN; ++i) {
          stan::math::var va = av[i];
          stan::math::var vb = b;
          stan::math::var vy = stan::math::pow(va, vb);
          vy.grad();
          ref_val[i] = vy.val();
          // StanLIR's pow_rule guards the subnormal-result branch
          // (0 < a < 1, |y| < DBL_MIN) instead of underflowing b*y/a to 0.
          if (av[i] > 0.0 && av[i] < 1.0 &&
              std::fabs(ref_val[i]) < std::numeric_limits<double>::min() &&
              std::isfinite(b)) {
            ref_da[i] = b * std::pow(av[i], b - 1.0);
          } else {
            ref_da[i] = va.adj();
          }
          ref_db += vb.adj();
          stan::math::recover_memory();
        }
      } else {
        for (size_t i = 0; i < kN; ++i) ref_val[i] = std::pow(av[i], b);
      }
      const std::vector<double> seeds(kN, 1.0);
      for (bool allow_native : {false, true}) {
        stanli::ir::StanLirRunner run(r.program, allow_native);
        std::vector<double> out(kN);
        std::vector<double> grad(in.size());
        const std::string eng = allow_native ? " jit" : " interp";
        if (check_grad) {
          run.forward(in.data(), out.data());
          run.reverse(seeds.data(), 0.0, grad.data());
        } else {
          run.forward_values(in.data(), out.data());
        }
        for (size_t i = 0; i < kN; ++i) {
          expect_close(tag + eng + " val[" + std::to_string(i) + "]", out[i],
                       ref_val[i], 2);
          if (check_grad) {
            expect_close(tag + eng + " da[" + std::to_string(i) + "]",
                         grad[i + 1], ref_da[i], 2);
          }
        }
        if (check_grad) {
          expect_close(tag + eng + " db", grad[kN + 1], ref_db, 4);
        }
      }
    };

    std::vector<double> av_grad(kN);
    for (size_t i = 0; i < kN; ++i) av_grad[i] = 0.25 + 0.08 * (double)i;
    av_grad[0] = 0.0;     // guarded zero-base lane
    av_grad[1] = 1e-200;  // subnormal/tiny positive lane
    av_grad[2] = 1.0;     // unit base lane
    check_pow_vs("pow vs40 grad b=2.0", av_grad, 2.0, true);
    check_pow_vs("pow vs40 grad b=1.7", av_grad, 1.7, true);
    check_pow_vs("pow vs40 fwd b=inf", av_grad,
                 std::numeric_limits<double>::infinity(), false);
  }

  if (failures == 0) std::printf("test_stanlir_binary_ops: all cases passed\n");
  return failures == 0 ? 0 : 1;
}
