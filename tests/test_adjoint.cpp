// StanLIR's reverse sweep against Stan Math's var arithmetic.
//
// The var arithmetic is the oracle: it is what CmdStan's generated code
// runs, so the bar is BITWISE, not close. Every case builds a small StanLIR
// function, differentiates it with build_reverse_ad at a point, does the
// same with stan::math::var, and requires the values and every parameter's
// adjoint to agree to the last bit (NaNs by category: Stan does not fix a
// NaN's payload).
#include "expect.hpp"

#include <stanli/adjoint_rules.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_passes.hpp>

#include <stan/math.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace stanli;
using namespace stanli::ir;
using stan::math::var;

namespace {

// One case: a StanLIR body over scalar parameters, and the same function on
// vars.
using IrBody = std::function<void(Builder&, const std::vector<ValueId>&)>;
using VarBody = std::function<var(const std::vector<var>&)>;

// Equal bits, both NaN, or within `ulps` of each other.
bool same(double a, double b, uint64_t ulps = 0) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  uint64_t x, y;
  std::memcpy(&x, &a, sizeof x);
  std::memcpy(&y, &b, sizeof y);
  return x == y || (ulps && ulp_distance(a, b) <= ulps);
}

struct Built {
  Module m;
  uint32_t fn = kNone;
  AdResult ad;
};

// The target is the sum of the body's TargetAdds.
// `unread` runs mark_unread_ops first, as the MIR lowering does.
std::unique_ptr<Built> build(size_t n, const IrBody& body,
                             const std::vector<int64_t>& lens = {},
                             bool unread = false) {
  auto b = std::make_unique<Built>();
  Builder builder(b->m);
  b->fn = builder.begin_function(FunctionRole::LogProb);
  std::vector<ValueId> params;
  for (size_t k = 0; k < n; ++k) {
    const int64_t len = k < lens.size() ? lens[k] : 0;
    params.push_back(
        builder.param(len ? Type::vec((int32_t)len) : Type::scalar()));
  }
  body(builder, params);
  if (unread) mark_unread_ops(b->m, b->fn, false);
  // Stan Math's var code rounds a * b + c twice; this suite checks the
  // reverse sweep, not multiply-add contraction (test_stanlir does).
  AdOptions opt;
  opt.contract_fma = false;
  b->ad = build_reverse_ad(b->m, b->fn, opt);
  lower_to_core(b->m);
  return b;
}

// Runs `evaluations` gradients of one runner at the point and checks each
// against the var reference.
void check(const std::string& what, const IrBody& ir, const VarBody& ref,
           const std::vector<double>& x, int evaluations = 1,
           const std::vector<int64_t>& lens = {}, uint64_t grad_ulps = 0,
           bool unread = false) {
  size_t n_params = lens.empty() ? x.size() : lens.size();
  const auto b = build(n_params, ir, lens, unread);
  InterpRunner runner(b->m, b->ad, b->fn);
  double want_lp;
  std::vector<double> want_grad;
  {
    stan::math::nested_rev_autodiff nested;
    std::vector<var> v(x.begin(), x.end());
    var lp = ref(v);
    lp.grad();
    // A target starts at zero, so a term of -0 leaves it +0.
    want_lp = 0.0 + lp.val();
    for (const var& p : v) want_grad.push_back(p.adj());
  }
  for (int e = 0; e < evaluations; ++e) {
    const std::string at =
        what + (evaluations > 1 ? " evaluation " + std::to_string(e) : "");
    const double lp = runner.forward(x.data());
    std::vector<double> grad(x.size());
    runner.backward(grad.data());
    if (!same(lp, want_lp)) report_mismatch(at + " value", lp, want_lp, "bits");
    for (size_t k = 0; k < x.size(); ++k)
      if (!same(grad[k], want_grad[k], grad_ulps))
        report_mismatch(at + " d/dx" + std::to_string(k), grad[k], want_grad[k],
                        "bits");
  }
}

ValueId seed(Builder& b, ValueId x, double s) {
  return b.binary(BinaryOp::Mul, x, b.constant(s));
}

// ---- arithmetic ----------------------------------------------------------

void test_binary_ops() {
  const BinaryOp ops[] = {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul,
                          BinaryOp::Div};
  for (int k = 0; k < 4; ++k) {
    // Non-Callback Div uses the safe grouping -y * (u / b) (and reciprocal
    // reuse) to avoid b*b overflow/underflow, which may differ by 1 ULP from
    // Stan Math's -u * a / (b * b).
    const uint64_t ulps = k == 3 ? 1 : 0;
    for (const std::vector<double>& x :
         {std::vector<double>{1.7, 0.6}, {-0.3, 1e-300}, {2.0, -0.0}}) {
      check(
          "binary " + std::to_string(k),
          [&](Builder& b, const std::vector<ValueId>& p) {
            b.target_add(seed(b, b.binary(ops[k], p[0], p[1]), 2.5));
          },
          [&](const std::vector<var>& v) {
            const var r = k == 0   ? v[0] + v[1]
                          : k == 1 ? v[0] - v[1]
                          : k == 2 ? v[0] * v[1]
                                   : v[0] / v[1];
            return r * 2.5;
          },
          x, 1, {}, ulps);
    }
  }
}

void test_unary_ops() {
  // inv_logit's derivative is stanli's own y * (1 - y) formula, which
  // keeps its digits near y = 1 where Stan Math's loses them
  // (test_mir_unary_fallback holds it to the true value); it may differ
  // from Stan Math's by a couple of ULP.
  struct Unary {
    const char* name;
    UnaryOp op;
    std::function<var(const var&)> f;
    double x;
    uint64_t grad_ulps = 0;
  };
  const Unary unaries[] = {
      {"neg", UnaryOp::Neg, [](const var& v) { return -v; }, 0.37},
      {"exp", UnaryOp::Exp, [](const var& v) { return stan::math::exp(v); },
       0.37},
      {"log", UnaryOp::Log, [](const var& v) { return stan::math::log(v); },
       0.37},
      {"sqrt", UnaryOp::Sqrt, [](const var& v) { return stan::math::sqrt(v); },
       0.37},
      {"square", UnaryOp::Square,
       [](const var& v) { return stan::math::square(v); }, 0.37},
      {"inv_logit", UnaryOp::InvLogit,
       [](const var& v) { return stan::math::inv_logit(v); }, 0.37, 2},
      {"log1m", UnaryOp::Log1m,
       [](const var& v) { return stan::math::log1m(v); }, 0.37},
      {"tanh", UnaryOp::Tanh, [](const var& v) { return stan::math::tanh(v); },
       0.37},
      // Non-Callback inv uses -(u * y) * y to avoid division and x*x
      // overflow/underflow, differing by at most 1 ULP from Stan Math's
      // -u / (x * x).
      {"inv", UnaryOp::Inv, [](const var& v) { return stan::math::inv(v); },
       0.37, 1},
      {"fabs", UnaryOp::Fabs, [](const var& v) { return stan::math::fabs(v); },
       0.37},
      {"fabs negative", UnaryOp::Fabs,
       [](const var& v) { return stan::math::fabs(v); }, -0.37},
      {"lgamma", UnaryOp::Lgamma,
       [](const var& v) { return stan::math::lgamma(v); }, 2.37},
  };
  for (const Unary& u : unaries)
    check(
        std::string("unary ") + u.name,
        [&](Builder& b, const std::vector<ValueId>& p) {
          b.target_add(seed(b, b.unary(u.op, p[0]), 1.3));
        },
        [&](const std::vector<var>& v) { return u.f(v[0]) * 1.3; }, {u.x}, 1,
        {}, u.grad_ulps);
}

void test_fma() {
  check(
      "fma",
      [](Builder& b, const std::vector<ValueId>& p) {
        b.target_add(seed(b, b.fma(p[0], p[1], p[2]), 2.5));
      },
      [](const std::vector<var>& v) {
        return stan::math::fma(v[0], v[1], v[2]) * 2.5;
      },
      {1.7, 0.6, -0.9});
  // Repeated accumulation, the recurrence shape of an AR model.
  check(
      "fma chain",
      [](Builder& b, const std::vector<ValueId>& p) {
        const ValueId d1 = b.fma(p[0], p[1], p[2]);
        b.target_add(seed(b, b.fma(p[0], d1, p[2]), 1.5));
      },
      [](const std::vector<var>& v) {
        const var d1 = stan::math::fma(v[0], v[1], v[2]);
        return stan::math::fma(v[0], d1, v[2]) * 1.5;
      },
      {0.4, 0.3, 0.2});
}

// Integer results feed a real expression but carry no derivative back to
// their operands.
void test_integer_ops() {
  const BinaryOp ops[] = {BinaryOp::IAdd, BinaryOp::ISub, BinaryOp::IMul,
                          BinaryOp::IDiv, BinaryOp::IMod};
  for (int k = 0; k < 5; ++k) {
    check(
        "integer result in real expression " + std::to_string(k),
        [&](Builder& b, const std::vector<ValueId>& p) {
          const ValueId i = b.binary(ops[k], b.cast(CastOp::ToI32, p[0]),
                                     b.cast(CastOp::ToI32, p[1]));
          const ValueId r =
              b.binary(BinaryOp::Mul, b.cast(CastOp::ToF64, i), p[2]);
          // The square keeps the first operand active.
          b.target_add(seed(
              b,
              b.binary(BinaryOp::Add, r, b.binary(BinaryOp::Mul, p[0], p[0])),
              1.5));
        },
        [&](const std::vector<var>& v) {
          const int a = (int)v[0].val(), c = (int)v[1].val();
          const int i = k == 0   ? a + c
                        : k == 1 ? a - c
                        : k == 2 ? a * c
                        : k == 3 ? a / c
                                 : stan::math::modulus(a, c);
          return (i * v[2] + v[0] * v[0]) * 1.5;
        },
        {-7.9, 3.2, 0.4});
  }
}

// A NaN operand: the derivative is NaN where Stan's is, and finite where
// Stan's is.
void test_nan_operands() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (const std::vector<double>& x :
       {std::vector<double>{nan, 0.6}, {0.6, nan}, {nan, nan}}) {
    check(
        "nan mul",
        [](Builder& b, const std::vector<ValueId>& p) {
          b.target_add(b.binary(BinaryOp::Mul, p[0], p[1]));
        },
        [](const std::vector<var>& v) { return v[0] * v[1]; }, x);
    check(
        "nan div",
        [](Builder& b, const std::vector<ValueId>& p) {
          b.target_add(b.binary(BinaryOp::Div, p[0], p[1]));
        },
        [](const std::vector<var>& v) { return v[0] / v[1]; }, x);
    check(
        "nan exp sum",
        [](Builder& b, const std::vector<ValueId>& p) {
          b.target_add(
              b.binary(BinaryOp::Add, b.unary(UnaryOp::Exp, p[0]), p[1]));
        },
        [](const std::vector<var>& v) { return stan::math::exp(v[0]) + v[1]; },
        x);
  }
}

// A binary op whose operands are the same value: its pullback adds both
// partials into one adjoint. Stan Math adds them in operand order.
void test_aliased_operands() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (double p : {0.0, 0.7, 2.5, nan}) {
    check(
        "lmultiply(p, p)",
        [](Builder& b, const std::vector<ValueId>& v) {
          b.target_add(b.binary(BinaryOp::MultiplyLog, v[0], v[0]));
        },
        [](const std::vector<var>& v) {
          return stan::math::multiply_log(v[0], v[0]);
        },
        {p});
    check(
        "log_sum_exp(p, p)",
        [](Builder& b, const std::vector<ValueId>& v) {
          b.target_add(b.binary(BinaryOp::LogSumExp, v[0], v[0]));
        },
        [](const std::vector<var>& v) {
          return stan::math::log_sum_exp(v[0], v[0]);
        },
        {p});
  }
}

// A value that nothing reads still runs its pullback in Stan Math, with a
// zero adjoint: 0 * inf is NaN, so the unread product makes the gradient
// NaN.
void test_unread_values() {
  const double inf = std::numeric_limits<double>::infinity();
  check(
      "unread product",
      [](Builder& b, const std::vector<ValueId>& v) {
        (void)b.binary(BinaryOp::Mul, v[0], v[1]);
        b.target_add(b.binary(BinaryOp::Add, v[0], v[1]));
      },
      [](const std::vector<var>& v) {
        const var unused = v[0] * v[1];
        (void)unused;
        return v[0] + v[1];
      },
      {inf, 0.5}, 1, {}, 0, true);
  check(
      "unread product, finite",
      [](Builder& b, const std::vector<ValueId>& v) {
        (void)b.binary(BinaryOp::Mul, v[0], v[1]);
        b.target_add(b.binary(BinaryOp::Add, v[0], v[1]));
      },
      [](const std::vector<var>& v) {
        const var unused = v[0] * v[1];
        (void)unused;
        return v[0] + v[1];
      },
      {1.5, 0.5}, 2, {}, 0, true);
}

// ---- reductions ------------------------------------------------------------

void test_reductions() {
  const std::vector<double> x{0.3, -1.2, 2.5, 0.7, -0.4};
  check(
      "sum",
      [](Builder& b, const std::vector<ValueId>& p) {
        b.target_add(seed(b, b.reduce(ReduceOp::Sum, p[0]), 0.7));
      },
      [](const std::vector<var>& v) {
        var s = 0;
        for (const var& e : v) s += e;
        return s * 0.7;
      },
      x, 1, {5});
  check(
      "log_sum_exp",
      [](Builder& b, const std::vector<ValueId>& p) {
        b.target_add(b.reduce(ReduceOp::LogSumExp, p[0]));
      },
      [](const std::vector<var>& v) { return stan::math::log_sum_exp(v); }, x,
      1, {5});
  check(
      "max",
      [](Builder& b, const std::vector<ValueId>& p) {
        b.target_add(seed(b, b.reduce(ReduceOp::Max, p[0]), 1.5));
      },
      [](const std::vector<var>& v) {
        var m = v[0];
        for (size_t k = 1; k < v.size(); ++k)
          if (v[k] > m) m = v[k];
        return m * 1.5;
      },
      x, 1, {5});
}

// ---- control flow ----------------------------------------------------------

// x <- x * a + b five times: the loop carries the value, and the reverse
// sweep replays the iterations in reverse.
void test_recurrence() {
  check(
      "recurrence",
      [](Builder& b, const std::vector<ValueId>& p) {
        const std::vector<ValueId> out = b.for_loop(
            b.constant_i32(1), b.constant_i32(5), {p[0]},
            [&](ValueId, const std::vector<ValueId>& c) {
              return std::vector<ValueId>{b.binary(
                  BinaryOp::Add, b.binary(BinaryOp::Mul, c[0], p[1]), p[2])};
            });
        b.target_add(out[0]);
      },
      [](const std::vector<var>& v) {
        var x = v[0];
        for (int i = 0; i < 5; ++i) x = x * v[1] + v[2];
        return x;
      },
      {0.4, 0.9, 0.3});
}

// A loop whose body branches on a parameter, evaluated several times with
// one runner: each evaluation's tape starts clean.
void test_branching_repeated_eval() {
  const IrBody ir = [](Builder& b, const std::vector<ValueId>& p) {
    const std::vector<ValueId> out = b.for_loop(
        b.constant_i32(1), b.constant_i32(8), {p[0]},
        [&](ValueId, const std::vector<ValueId>& c) {
          const ValueId up = b.cmp(CmpOp::Gt, c[0], p[1]);
          return b.if_else(
              up,
              [&] {
                return std::vector<ValueId>{
                    b.binary(BinaryOp::Mul, c[0], b.constant(0.5))};
              },
              [&] {
                return std::vector<ValueId>{
                    b.binary(BinaryOp::Add, b.unary(UnaryOp::Exp, c[0]), p[1])};
              });
        });
    b.target_add(out[0]);
  };
  const VarBody ref = [](const std::vector<var>& v) {
    var x = v[0];
    for (int i = 0; i < 8; ++i)
      x = x > v[1] ? x * 0.5 : stan::math::exp(x) + v[1];
    return x;
  };
  check("branching loop", ir, ref, {0.2, 1.1}, 3);
  check("branching loop, other arm first", ir, ref, {3.0, 0.4}, 3);
}

void test_pow_underflow_and_scale() {
  auto expect = [](bool ok, const char* msg) {
    if (!ok) {
      ++failures;
      std::printf("FAIL %s\n", msg);
    }
  };
  // End-to-end interpreter reverse pass for underflow / subnormal /
  // overflow-scale pow_rule boundaries.
  auto run_ir = [](const IrBody& body, const std::vector<double>& x) {
    const auto b = build(x.size(), body);
    InterpRunner runner(b->m, b->ad, b->fn);
    const double lp = runner.forward(x.data());
    std::vector<double> grad(x.size(), 0.0);
    runner.backward(grad.data());
    return std::make_pair(lp, grad);
  };

  {
    auto [lp, grad] = run_ir(
        [](Builder& b, const std::vector<ValueId>& p) {
          b.target_add(b.binary(BinaryOp::Mul, b.constant(2.0),
                                b.binary(BinaryOp::Pow, p[0], p[1])));
        },
        {0.5, 1e308});
    expect(lp == 0.0, "2*pow(0.5, 1e308) value == 0");
    expect(grad[0] == 0.0 && grad[1] == 0.0,
           "2*pow(0.5, 1e308) grad == {0, 0}");
  }
  {
    auto [lp, grad] = run_ir(
        [](Builder& b, const std::vector<ValueId>& p) {
          b.target_add(b.binary(BinaryOp::Pow, p[0], p[1]));
        },
        {1e-160, 2.0});
    expect(lp > 0.0 && lp < std::numeric_limits<double>::min(),
           "pow(1e-160, 2) subnormal value");
    expect(same(grad[0], 2e-160, 2), "pow(1e-160, 2) da == 2e-160");
    expect(std::isfinite(grad[1]), "pow(1e-160, 2) db finite");
  }
  {
    auto [lp, grad] = run_ir(
        [](Builder& b, const std::vector<ValueId>& p) {
          b.target_add(b.binary(BinaryOp::Pow, p[0], p[1]));
        },
        {1e-301, 2.0});
    expect(lp == 0.0, "pow(1e-301, 2) value == 0");
    expect(same(grad[0], 2e-301, 2), "pow(1e-301, 2) da == 2e-301");
    expect(grad[1] == 0.0, "pow(1e-301, 2) db == 0");
  }
  {
    auto [lp, grad] = run_ir(
        [](Builder& b, const std::vector<ValueId>& p) {
          b.target_add(b.binary(BinaryOp::Mul, b.constant(1e-300),
                                b.binary(BinaryOp::Pow, p[0], p[1])));
        },
        {1e-160, 1e308});
    expect(lp == 0.0, "1e-300*pow(1e-160, 1e308) value == 0");
    expect(grad[0] == 0.0 && grad[1] == 0.0,
           "1e-300*pow(1e-160, 1e308) grad == {0, 0}");
  }

  // Direct pow_rule boundary cases.
  auto eval_rule = [](double t, double va, double vb, double vd) {
    double da = 0.0, db = 0.0;
    stanli::pow_rule(0, t, va, vb, vd, da, db);
    return std::make_pair(da, db);
  };
  {
    auto [da, db] = eval_rule(2.0, 0.5, 1e308, 0.0);
    expect(da == 0.0 && db == 0.0, "pow_rule(2, 0.5, 1e308, 0)");
  }
  {
    auto [da, db] = eval_rule(1.0, 1e-160, 2.0, std::pow(1e-160, 2.0));
    expect(same(da, 2e-160, 1) && std::isfinite(db),
           "pow_rule subnormal vd=1e-320");
  }
  {
    auto [da, db] = eval_rule(1.0, 1e-301, 2.0, 0.0);
    expect(same(da, 2e-301, 1) && db == 0.0, "pow_rule underflow vd=0");
  }
  {
    auto [da, db] = eval_rule(1e-300, 1e-160, 1e308, 0.0);
    expect(da == 0.0 && db == 0.0, "pow_rule(1e-300, 1e-160, 1e308, 0)");
  }
  {
    auto [da, db] =
        eval_rule(std::numeric_limits<double>::quiet_NaN(), 0.5, 1e308, 0.0);
    expect(std::isnan(da) && std::isnan(db), "pow_rule t=NaN");
  }
  {
    auto [da, db] =
        eval_rule(std::numeric_limits<double>::infinity(), 0.5, 1e308, 0.0);
    expect(std::isnan(da) && std::isnan(db), "pow_rule t=+Inf");
  }
  {
    auto [da, db] = eval_rule(1.0, 0.0, 2.0, 0.0);
    expect(da == 0.0 && db == 0.0, "pow_rule va=0");
  }
  {
    auto [da, db] = eval_rule(1.0, 0.5, 0.0, 1.0);
    expect(da == 0.0 && same(db, std::log(0.5)), "pow_rule vb=0");
  }
  {
    auto [da, db] = eval_rule(1.0, -2.0, 3.0, -8.0);
    expect(da == 12.0 && std::isnan(db), "pow_rule va<0");
  }
  {
    // va >= 1 with subnormal vd must stay on the normal m * vb / va path so
    // large t * vd does not lose scale when pow(va, vb - 1) underflows to 0.
    const double vd = std::pow(1e155, -2.0);
    auto [da, db] = eval_rule(1e300, 1e155, -2.0, vd);
    const double want = (1e300 * vd) * (-2.0) / 1e155;
    expect(same(da, want, 1) && std::fabs(da - (-2e-165)) <= 1e-13 * 2e-165 &&
               std::isfinite(db),
           "pow_rule(1e300, 1e155, -2, subnormal)");
  }
  {
    // A subnormal seed at the smallest subnormal base: pow(a, b - 1)
    // overflows, but t * b * a^(b - 1) does not.
    const double a = std::numeric_limits<double>::denorm_min();
    // b = 0: the partial is 0, not 0 * pow(a, -1) = 0 * inf = NaN.
    auto [da0, db0] = eval_rule(1e-320, a, 0.0, 1.0);
    expect(da0 == 0.0 && std::isfinite(db0), "pow_rule(1e-320, 2^-1074, 0)");
    // b = 0.01: about 0.0118345, not (t * inf) * b = +Inf. The bits are the
    // ones that test_stanli_jit.cpp requires of the Cranelift rule.
    auto [da1, db1] = eval_rule(1e-320, a, 0.01, std::pow(a, 0.01));
    uint64_t bits = 0;
    std::memcpy(&bits, &da1, sizeof bits);
    expect(bits == 0x3f883ca9ffc9a724ULL &&
               std::fabs(da1 - 0.011834457510491754) <= 1e-13 &&
               std::isfinite(db1),
           "pow_rule(1e-320, 2^-1074, 0.01)");
    // b = 1e-200: t * b * a^(b - 1) = 2024 * 2^-1074 * 1e-200 * 2^1074 =
    // 2024e-200, about 2.024e-197. Applying t and b to one factor q before
    // the other, ((t * q) * b) * q, underflows to 0 at (t * q) * b (about
    // 2.3e-359). The sign follows t * b.
    for (const double t : {1e-320, -1e-320}) {
      auto [da2, db2] = eval_rule(t, a, 1e-200, std::pow(a, 1e-200));
      const double want2 = (t > 0.0 ? 2024.0 : -2024.0) * 1e-200;
      // The bits that test_stanli_jit.cpp requires of the Cranelift rule.
      uint64_t bits2 = 0;
      std::memcpy(&bits2, &da2, sizeof bits2);
      const uint64_t want_bits =
          0x171835165f0f0ac5ULL | (t < 0.0 ? 0x8000000000000000ULL : 0ULL);
      expect(bits2 == want_bits && std::signbit(da2) == std::signbit(t) &&
                 std::fabs(da2 - want2) <= 4e-16 * std::fabs(want2) &&
                 std::isfinite(db2),
             t > 0.0 ? "pow_rule(1e-320, 2^-1074, 1e-200)"
                     : "pow_rule(-1e-320, 2^-1074, 1e-200)");
    }
  }
}

}  // namespace

int main() {
  test_binary_ops();
  test_unary_ops();
  test_fma();
  test_integer_ops();
  test_nan_operands();
  test_aliased_operands();
  test_unread_values();
  test_reductions();
  test_recurrence();
  test_branching_repeated_eval();
  test_pow_underflow_and_scale();
  return finish("test_adjoint");
}
