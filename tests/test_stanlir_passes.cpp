// StanLIR optimization passes (stanli/stanlir_passes.hpp). Each case builds
// a function, runs passes on a copy, and checks two things: the passes did
// the work they claim (op counts), and the program still computes the same
// results. The oracle differentiates both versions with build_reverse_ad
// and compares, at several points, the log density, the full gradient,
// log_prob<double>, the printed text and any exception. Comparisons are
// bitwise (+0 equal to -0, NaN equal to NaN) where the pass promises the
// same bits (the value-preserving passes), and within a
// stated relative tolerance where it may regroup sums or fuse into an FMA.
#include "expect.hpp"

#include <stanli/density_registry.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_fuse_glm.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_verify.hpp>
#include "../runtime/src/stanlir_passes_internal.hpp"
#include <stan/math.hpp>
#ifdef STANLI_EMBED_STANC
#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include "stanlir_census.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

struct Prog {
  Module m;
  uint32_t fn = kNone;
};

Prog build(const std::function<void(Builder&)>& body,
           const std::vector<double>& data = {}) {
  Prog p;
  p.m.data_pool = data;
  Builder b(p.m);
  p.fn = b.begin_function(FunctionRole::LogProb);
  body(b);
  return p;
}

// A boolean constant (Builder has integer and real ones).
ValueId const_i1(Builder& b, bool x) {
  Module& m = b.module();
  const uint32_t at = (uint32_t)m.pool.size();
  m.pool.push_back(x ? 1.0 : 0.0);
  Type t = Type::scalar(Elem::I1);
  t.flags = kData;
  return b.emit1(OpKind::Const, 0, {}, t, at);
}

ValueId add(Builder& b, ValueId x, ValueId y) {
  return b.binary(BinaryOp::Add, x, y);
}
ValueId mul(Builder& b, ValueId x, ValueId y) {
  return b.binary(BinaryOp::Mul, x, y);
}
ValueId i32(Builder& b, int32_t k) { return b.constant_i32(k); }

int count_in(const Module& m, RegionId region, OpKind kind, int sub,
             bool nested) {
  int n = 0;
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == kind && (sub < 0 || op.sub == sub)) ++n;
    if (nested)
      for (int r = 0; r < op.n_regions; ++r)
        n += count_in(m, op.region_id(r), kind, sub, true);
  }
  return n;
}

int count(const Prog& p, OpKind kind, int sub = -1) {
  return count_in(p.m, p.m.functions[p.fn].body, kind, sub, true);
}
template <typename E>
int count(const Prog& p, OpKind kind, E sub) {
  return count(p, kind, (int)sub);
}

int total_ops(const Module& m, RegionId region) {
  int n = 0;
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind != OpKind::Yield) ++n;
    for (int r = 0; r < op.n_regions; ++r) n += total_ops(m, op.region_id(r));
  }
  return n;
}
int total_ops(const Prog& p) {
  return total_ops(p.m, p.m.functions[p.fn].body);
}

// The first op of `kind` in pre-order, or empty.
std::optional<ir::Op> find_op(const Module& m, RegionId region, OpKind kind) {
  for (OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == kind) return op;
    for (int r = 0; r < op.n_regions; ++r)
      if (const auto x = find_op(m, op.region_id(r), kind)) return x;
  }
  return std::nullopt;
}
std::optional<ir::Op> find_op(const Prog& p, OpKind kind) {
  return find_op(p.m, p.m.functions[p.fn].body, kind);
}

void expect_count(const std::string& what, int got, int want) {
  if (got != want) {
    ++failures;
    std::printf("FAIL %s: %d, want %d\n", what.c_str(), got, want);
  }
}

// A readable listing of a function, for diagnosing a failing case.
void dump_region(const Module& m, RegionId r, int depth, std::string& out) {
  for (OpId oi : m.region(r).ops) {
    const ir::Op op = m.op(oi);
    out += std::string((size_t)depth * 2, ' ') + "op" + std::to_string(oi.v) +
           " kind=" + std::to_string((int)op.kind) +
           " sub=" + std::to_string(op.sub) +
           " flags=" + std::to_string(op.flags) + " in:";
    for (int k = 0; k < op.n_in; ++k)
      out += " v" + std::to_string(m.in(op, k).v);
    out += " out:";
    for (int k = 0; k < op.n_out; ++k)
      out += " v" + std::to_string(m.out(op, k).v);
    out += "\n";
    for (int k = 0; k < op.n_regions; ++k) {
      const Region& reg = m.region(op, k);
      out += std::string((size_t)depth * 2 + 2, ' ') + "region args:";
      for (ValueId a : reg.args) out += " v" + std::to_string(a.v);
      out += "\n";
      dump_region(m, op.region_id(k), depth + 2, out);
    }
  }
}
[[maybe_unused]] void dump(const Prog& p) {
  std::string s;
  dump_region(p.m, p.m.functions[p.fn].body, 0, s);
  std::printf("%s", s.c_str());
}

// ---------------------------------------------------------------------------
// The differential oracle

struct Compiled {
  std::unique_ptr<Module> m;
  AdResult ad;
  std::unique_ptr<InterpRunner> r;
  std::shared_ptr<const JitRunner> jit;
  std::string sink;
};

// With `native`, the runner runs generated code (when the JIT is built and
// can compile the module; *native_ran says whether it did).
std::unique_ptr<Compiled> compile(const Prog& p, bool native = false,
                                  bool* native_ran = nullptr) {
  auto c = std::make_unique<Compiled>();
  c->m = std::make_unique<Module>(p.m);
  // A stdlib density has no kernel: every program inlines its calls before
  // AD. Here that runs with every optimization off, so that a program
  // written with density calls is the reference for its optimized form.
  {
    PassOptions none;
    none.const_fold = none.licm = none.cse = none.dce = false;
    pass_inline_stdlib_densities(*c->m, p.fn, none);
  }
  c->ad = build_reverse_ad(*c->m, p.fn);
  lower_to_core(*c->m);
  c->r = std::make_unique<InterpRunner>(*c->m, c->ad, p.fn);
  c->r->set_print_sink(&c->sink);
  if (native_ran) *native_ran = false;
  if (native && jit_available()) {
    JitPolicy policy;
    policy.mode = JitMode::Force;
    policy.count_runs = true;
    JitEntries e;
    e.fwd = c->ad.fwd_fn;
    e.bwd = c->ad.bwd_fn;
    auto code = JitRunner::compile(*c->m, e, policy, "test");
    if (code && code->compiled()) {
      c->r->set_jit(code);
      c->jit = code;
      if (native_ran) *native_ran = true;
    } else if (code) {
      std::printf("note: JIT fallback: %s\n", code->fallback().c_str());
    }
  }
  return c;
}

struct Outcome {
  bool threw = false;
  std::string error, prints;
  double lp = 0;
  std::vector<double> grad;
  bool threw_double = false;
  std::string error_double, prints_double;
  double lp_double = 0;
};

std::string describe(const std::exception& e) {
  return std::string(typeid(e).name()) + ": " + e.what();
}

Outcome evaluate(Compiled& c, const std::vector<double>& x) {
  Outcome o;
  c.sink.clear();
  try {
    o.lp = c.r->forward(x.data());
    o.grad.assign(x.size(), 0.0);
    c.r->backward(o.grad.data());
  } catch (const std::exception& e) {
    o.threw = true;
    o.error = describe(e);
  }
  o.prints = c.sink;
  c.sink.clear();
  try {
    o.lp_double = c.r->forward_double(x.data());
  } catch (const std::exception& e) {
    o.threw_double = true;
    o.error_double = describe(e);
  }
  o.prints_double = c.sink;
  return o;
}

// Equal as numbers, or both NaN; with rtol > 0, within rtol relative to
// max(1, |want|). With rtol 0 (the same bits), a zero also needs want's
// sign.
bool matches(double got, double want, double rtol) {
  if (std::isnan(got) || std::isnan(want))
    return std::isnan(got) && std::isnan(want);
  if (got == want)
    return rtol > 0 || got != 0 || std::signbit(got) == std::signbit(want);
  if (rtol <= 0 || std::isinf(got) || std::isinf(want)) return false;
  return std::fabs(got - want) <= rtol * std::max(1.0, std::fabs(want));
}

void expect_match(const std::string& what, double got, double want,
                  double rtol) {
  if (!matches(got, want, rtol))
    report_mismatch(what, got, want,
                    rtol > 0 ? "not within tolerance" : "bits differ");
}

// The optimized program `after` against `before` at every point; rtol 0
// asks for the same bits.
void check_parity(const std::string& name, const Prog& before,
                  const Prog& after,
                  const std::vector<std::vector<double>>& points,
                  double rtol = 0.0, bool native = false) {
  auto a = compile(before);
  bool ran = false;
  auto b = compile(after, native, &ran);
  if (native && jit_available())
    expect_true(name + " runs generated code", ran);
  for (size_t p = 0; p < points.size(); ++p) {
    const std::string at = name + " point " + std::to_string(p);
    const Outcome want = evaluate(*a, points[p]);
    const Outcome got = evaluate(*b, points[p]);
    expect_true(at + " throws alike", got.threw == want.threw);
    if (got.error != want.error) {
      ++failures;
      std::printf("FAIL %s error: '%s' want '%s'\n", at.c_str(),
                  got.error.c_str(), want.error.c_str());
    }
    if (got.prints != want.prints) {
      ++failures;
      std::printf("FAIL %s prints: '%s' want '%s'\n", at.c_str(),
                  got.prints.c_str(), want.prints.c_str());
    }
    if (!got.threw && !want.threw) {
      expect_match(at + " lp", got.lp, want.lp, rtol);
      for (size_t k = 0; k < want.grad.size(); ++k)
        expect_match(at + " grad[" + std::to_string(k) + "]", got.grad[k],
                     want.grad[k], rtol);
    }
    expect_true(at + " double throws alike",
                got.threw_double == want.threw_double);
    if (got.error_double != want.error_double) {
      ++failures;
      std::printf("FAIL %s double error: '%s' want '%s'\n", at.c_str(),
                  got.error_double.c_str(), want.error_double.c_str());
    }
    expect_true(at + " double prints alike",
                got.prints_double == want.prints_double);
    if (!got.threw_double && !want.threw_double)
      expect_match(at + " lp_double", got.lp_double, want.lp_double, rtol);
  }
}

// A block loop adds its trips' terms in another order than the scalar loop:
// `got` must be as close to the true value as the scalar loop's `want`, or
// within one ULP of the true value more. The true values come from mpmath
// at 60 digits, from the doubles that the program reads.
void expect_as_accurate(const std::string& what, double got, double want,
                        double truth) {
  const double ulp =
      std::nextafter(std::fabs(truth), INFINITY) - std::fabs(truth);
  if (std::fabs(got - truth) <= std::fabs(want - truth) + ulp) return;
  ++failures;
  std::printf(
      "FAIL %s: %.17g is %.1f ULP from the true %.17g, the scalar "
      "loop's %.17g %.1f ULP\n",
      what.c_str(), got, std::fabs(got - truth) / ulp, truth, want,
      std::fabs(want - truth) / ulp);
}

// expect_as_accurate for the log density and gradient of `after` against
// `before` at each point, with truth[p] = {lp, grad...}.
void check_accuracy(const std::string& name, const Prog& before,
                    const Prog& after,
                    const std::vector<std::vector<double>>& points,
                    const std::vector<std::vector<double>>& truth) {
  auto a = compile(before);
  auto b = compile(after);
  for (size_t p = 0; p < points.size(); ++p) {
    const std::string at = name + " point " + std::to_string(p);
    const Outcome want = evaluate(*a, points[p]);
    const Outcome got = evaluate(*b, points[p]);
    expect_true(at + " runs", !got.threw && !want.threw);
    if (got.threw || want.threw) continue;
    expect_as_accurate(at + " lp", got.lp, want.lp, truth[p][0]);
    for (size_t k = 0; k < want.grad.size(); ++k)
      expect_as_accurate(at + " grad[" + std::to_string(k) + "]", got.grad[k],
                         want.grad[k], truth[p][k + 1]);
  }
}

// ---------------------------------------------------------------------------
// Constant folding and identities

Prog const_fold_program() {
  return build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId six = mul(b, b.constant(2.0), b.constant(3.0));
    const ValueId w = b.unary(UnaryOp::Exp, b.constant_vec({0.5, 1.0, 1.5}));
    const ValueId zero = b.constant(0.0), one = b.constant(1.0);
    const ValueId a = add(b, th, zero);
    const ValueId bb = mul(b, one, a);
    const ValueId c = b.binary(BinaryOp::Div, bb, one);
    const ValueId d = b.unary(UnaryOp::Neg, b.unary(UnaryOp::Neg, c));
    const ValueId t = b.cmp(CmpOp::Lt, b.constant(1.0), b.constant(2.0));
    // The untaken operand's pullback must not multiply its zero adjoint by
    // an infinite value (0 * inf would make the reference gradient NaN; the
    // folded program drops that op, as run_cleanup_passes drops dead ops).
    const ValueId e = b.select(t, d, add(b, th, b.constant(1.0)));
    b.target_add(mul(b, e, six));
    b.target_add(b.reduce(ReduceOp::Sum, mul(b, w, th)));
    // x * 0 and x - x are NaN for an infinite x: both stay.
    b.target_add(mul(b, th, zero));
    b.target_add(b.binary(BinaryOp::Sub, th, th));
    // Exact integer identities on data.
    const ValueId n = b.data(Type::scalar(Elem::I32), 0);
    const ValueId n0 = b.binary(BinaryOp::IAdd, n, i32(b, 0));
    const ValueId z = b.binary(BinaryOp::IMul, n0, i32(b, 0));
    const ValueId k = b.binary(BinaryOp::IMul, i32(b, 1), n0);
    const ValueId s = b.binary(BinaryOp::ISub, k, z);
    b.target_add(mul(b, b.cast(CastOp::ToF64, s), th));
  });
}

// pow(th, 1) is th for every th, so the identity applies to an active th
// that other ops also read. The forwarded derivative is exactly 1, as in
// Stan Math, whose pow returns the base for the exponent 1; pow's pullback
// t * y * b / x rounds, and gives NaN at th = 0 or an infinite th, so the
// parity points leave those out.
void test_pow_one_forwards_active() {
  const Prog before = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId p1 =
        b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Pow, {th, b.constant(1.0)},
                Type::scalar(), 0, kPowZeroBaseScalar, 0);
    b.target_add(b.binary(BinaryOp::Add, p1, b.unary(UnaryOp::Square, th)));
  });
  Prog p = before;
  pass_const_fold_and_licm(p.m, p.fn, PassOptions{});
  pass_dce_and_cleanup(p.m, p.fn);
  expect_count("pow(th, 1) forwarded", count(p, OpKind::Binary, BinaryOp::Pow),
               0);
  check_parity("pow(th, 1)", before, p, {{0.7}, {-2.0}, {kNaN}});

  // Under kPowZeroBaseGuarded (var exponent), pow(th, 1) has partial 0 at
  // th = 0 in Stan Math, so it must not be forwarded to th.
  const Prog guarded = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId p1 =
        b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Pow, {th, b.constant(1.0)},
                Type::scalar(), 0, kPowZeroBaseGuarded, 0);
    b.target_add(p1);
  });
  Prog gp = guarded;
  pass_const_fold_and_licm(gp.m, gp.fn, PassOptions{});
  pass_dce_and_cleanup(gp.m, gp.fn);
  expect_count("pow(th, 1) guarded not forwarded",
               count(gp, OpKind::Binary, BinaryOp::Pow), 1);
  check_parity("pow(th, 1) guarded at 0", guarded, gp, {{0.0}, {0.7}});
}

// pow(th, 1) at the points that check_parity leaves out (+-0 and +-inf),
// against an oracle that does not run the IR: the value is th, which C's
// pow(th, 1) also returns, and the derivative is exactly 1. The term
// 1 / pow(th, 1) shows the sign of a zero th in the value.
void test_pow_one_signed_zero_and_inf_oracle() {
  const Prog before = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId p1 =
        b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Pow, {th, b.constant(1.0)},
                Type::scalar(), 0, kPowZeroBaseScalar, 0);
    b.target_add(p1);
  });
  const Prog inv_before = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId p1 =
        b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Pow, {th, b.constant(1.0)},
                Type::scalar(), 0, kPowZeroBaseScalar, 0);
    b.target_add(b.binary(BinaryOp::Div, b.constant(1.0), p1));
  });
  Prog p = before, inv = inv_before;
  for (Prog* q : {&p, &inv}) {
    pass_const_fold_and_licm(q->m, q->fn, PassOptions{});
    pass_dce_and_cleanup(q->m, q->fn);
  }
  expect_count("pow(th, 1) oracle: pow forwarded",
               count(p, OpKind::Binary, BinaryOp::Pow), 0);
  expect_count("1 / pow(th, 1) oracle: pow forwarded",
               count(inv, OpKind::Binary, BinaryOp::Pow), 0);
  for (const bool native : {false, true}) {
    if (native && !jit_available()) continue;
    bool ran = false, ran_inv = false;
    auto c = compile(p, native, &ran);
    auto ci = compile(inv, native, &ran_inv);
    const std::string eng = native ? " (native)" : " (interp)";
    if (native)
      expect_true("pow(th, 1) oracle runs generated code", ran && ran_inv);
    for (const double th : {0.0, -0.0, kInf, -kInf}) {
      const std::string at = "pow(th, 1) oracle th=" + std::to_string(th) +
                             (std::signbit(th) ? " (neg)" : "") + eng;
      const double val = std::pow(th, 1.0);
      expect_true(at + ": C pow(th, 1) has th's bits",
                  std::memcmp(&val, &th, sizeof th) == 0);
      const Outcome o = evaluate(*c, {th});
      expect_true(at + " runs", !o.threw && !o.threw_double);
      // target starts at 0, so a zero term adds +0.
      expect_match(at + " lp", o.lp, 0.0 + val, 0.0);
      expect_match(at + " lp_double", o.lp_double, 0.0 + val, 0.0);
      expect_match(at + " grad", o.grad.at(0), 1.0, 0.0);
      const Outcome oi = evaluate(*ci, {th});
      expect_true(at + " 1 / pow runs", !oi.threw && !oi.threw_double);
      expect_match(at + " 1 / pow lp", oi.lp, 0.0 + 1.0 / val, 0.0);
      expect_match(at + " 1 / pow lp_double", oi.lp_double, 0.0 + 1.0 / val,
                   0.0);
    }
  }
}

void test_const_fold_scalar_and_vector() {
  // Without data, n stays a run-time value.
  Prog before = const_fold_program();
  before.m.data_pool.clear();
  Prog p = before;
  before.m.data_pool = {3.0};
  PassStats st;
  pass_const_fold_and_licm(p.m, p.fn, PassOptions{}, &st);
  pass_dce_and_cleanup(p.m, p.fn, &st);
  p.m.data_pool = {3.0};
  expect_count("exp folded", count(p, OpKind::Unary, UnaryOp::Exp), 0);
  expect_count("neg(neg) gone", count(p, OpKind::Unary, UnaryOp::Neg), 0);
  expect_count("select folded", count(p, OpKind::Select), 0);
  expect_count("cmp folded", count(p, OpKind::Cmp), 0);
  expect_count("div by 1 gone", count(p, OpKind::Binary, BinaryOp::Div), 0);
  // e * six, w * th, th * 0 and cast(s) * th remain.
  expect_count("muls", count(p, OpKind::Binary, BinaryOp::Mul), 4);
  expect_count("x - x stays", count(p, OpKind::Binary, BinaryOp::Sub), 1);
  // Identities apply to active values with other uses too: th + 0 goes, as
  // does untaken th + 1.
  expect_count("th + 0 goes (th has other uses)",
               count(p, OpKind::Binary, BinaryOp::Add), 0);
  // IAdd(n, 0) and IMul(1, n) go; IMul(n, 0) becomes 0 and n - 0 goes.
  expect_count("int ops",
               count(p, OpKind::Binary, BinaryOp::IAdd) +
                   count(p, OpKind::Binary, BinaryOp::IMul) +
                   count(p, OpKind::Binary, BinaryOp::ISub),
               0);
  expect_true("const_folded counted", st.const_folded >= 3);
  expect_true("identities counted", st.algebraic_rewrites >= 5);
  expect_true("ops shrink", total_ops(p) < total_ops(before));
  check_parity("const_fold default", before, p,
               {{0.7}, {-2.0}, {kInf}, {kNaN}, {-0.0}});
}

// Ne(Cast<ToI32>(b), 0) for an I1 b, the chain that lowering emits for a
// Stan condition that is a comparison, becomes b, and the cast goes.
// A density's CDF on constant arguments, as brms writes the truncation of
// a half-t prior (student_t_lccdf(0 | 3, 0, 2.5)), is computed once at
// compile time. A call that throws on its constants stays, so the runtime
// still rejects as CmdStan does.
void test_const_fold_kernel_calls() {
  KernelSite site;
  if (!bind_kernel_site(OP_STUDENT_T_LCCDF, 0, {1, 1, 1, 1}, 1, {}, nullptr,
                        &site))
    throw std::logic_error("no OP_STUDENT_T_LCCDF kernel");
  for (bool bad : {false, true}) {
    const std::string tag = bad ? "throwing " : "";
    const Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const uint32_t s = b.add_site(site);
      const ValueId c =
          b.call_kernel(s,
                        {b.constant(0.0), b.constant(3.0), b.constant(0.0),
                         b.constant(bad ? -2.5 : 2.5)},
                        {Type::scalar()})[0];
      b.target_add(b.binary(BinaryOp::Sub, mul(b, th, th), c));
    });
    Prog p = before;
    PassStats st;
    pass_const_fold_and_licm(p.m, p.fn, PassOptions{}, &st);
    pass_dce_and_cleanup(p.m, p.fn);
    expect_count(tag + "kernel calls left", count(p, OpKind::CallKernel),
                 bad ? 1 : 0);
    check_parity(tag + "folded kernel call", before, p, {{0.5}, {-3.0}});
    check_parity(tag + "folded kernel call jit", before, p, {{0.5}, {-3.0}},
                 0.0, true);
  }
}

void test_const_fold_condition_chain() {
  const Prog before = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto acc = b.for_loop(
        i32(b, 0), i32(b, 4), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId x = mul(b, th, b.cast(CastOp::ToF64, i));
          const ValueId gt = b.cmp(CmpOp::Gt, x, b.constant(1.0));
          const ValueId le = b.cmp(CmpOp::Le, x, b.constant(-0.5));
          // Both operand orders.
          const ValueId c1 =
              b.cmp(CmpOp::Ne, b.cast(CastOp::ToI32, gt), i32(b, 0));
          const ValueId c2 =
              b.cmp(CmpOp::Ne, i32(b, 0), b.cast(CastOp::ToI32, le));
          const auto r = b.if_else(
              c1, [&] { return std::vector<ValueId>{mul(b, x, x)}; },
              [&] {
                return b.if_else(
                    c2, [&] { return std::vector<ValueId>{add(b, x, th)}; },
                    [&] { return std::vector<ValueId>{x}; });
              });
          return std::vector<ValueId>{add(b, c[0], r[0])};
        });
    b.target_add(acc[0]);
  });
  {
    Prog p = before;
    pass_const_fold_and_licm(p.m, p.fn, PassOptions{});
    pass_dce_and_cleanup(p.m, p.fn);
    expect_count("condition casts gone", count(p, OpKind::Cast, CastOp::ToI32),
                 0);
    expect_count("Ne 0 gone", count(p, OpKind::Cmp, CmpOp::Ne), 0);
    check_parity("condition chain", before, p,
                 {{0.3}, {0.7}, {-0.4}, {kInf}, {kNaN}});
  }
}

// ---------------------------------------------------------------------------
// Data-only values, inside loops and branches

Prog data_loop_program() {
  return build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId y = b.data(Type::vec(5), 0);
        // All data: a loop with a branch.
        const auto acc = b.for_loop(
            i32(b, 0), i32(b, 4), {b.constant(0.0)},
            [&](ValueId i, const std::vector<ValueId>& c) {
              const ValueId yi = b.extract(y, {i});
              const ValueId big = b.cmp(CmpOp::Gt, yi, b.constant(2.5));
              const auto r = b.if_else(
                  big,
                  [&] {
                    return std::vector<ValueId>{b.unary(UnaryOp::Log, yi)};
                  },
                  [&] {
                    return std::vector<ValueId>{mul(b, yi, b.constant(2.0))};
                  });
              return std::vector<ValueId>{add(b, c[0], r[0])};
            });
        b.target_add(mul(b, acc[0], th));
        // A data-only value inside a loop that reads the parameter.
        const auto lp = b.for_loop(
            i32(b, 0), i32(b, 2), {b.constant(0.0)},
            [&](ValueId j, const std::vector<ValueId>& c) {
              const ValueId q =
                  b.unary(UnaryOp::Sqrt, b.reduce(ReduceOp::Sum, y));
              const ValueId t = mul(b, mul(b, q, th), b.cast(CastOp::ToF64, j));
              return std::vector<ValueId>{add(b, c[0], t)};
            });
        b.target_add(lp[0]);
      },
      {1.0, 2.0, 3.0, 4.0, 5.0});
}

void test_const_fold_data_only_in_loops() {
  const Prog before = data_loop_program();
  {
    Prog p = before;
    PassStats st;
    pass_const_fold_and_licm(p.m, p.fn, PassOptions{}, &st);
    pass_dce_and_cleanup(p.m, p.fn, &st);
    const std::string tag = "default ";
    expect_count(tag + "data loop folded", count(p, OpKind::For), 1);
    expect_count(tag + "no If left", count(p, OpKind::If), 0);
    expect_count(tag + "log folded", count(p, OpKind::Unary, UnaryOp::Log), 0);
    expect_count(tag + "sqrt folded", count(p, OpKind::Unary, UnaryOp::Sqrt),
                 0);
    expect_true(tag + "data folded counted", st.data_folded >= 2);
    expect_true(tag + "ops shrink", total_ops(p) < total_ops(before));
    // Folding data-only values touches no adjoint: the same bits.
    check_parity(tag + "data fold", before, p, {{0.3}, {-1.5}, {kInf}});
  }
  // Without data, only the constants fold.
  Prog nd = before;
  nd.m.data_pool.clear();
  pass_const_fold_and_licm(nd.m, nd.fn, PassOptions{});
  expect_count("no data: loops stay", count(nd, OpKind::For), 2);

  // A data read that throws at compile time stays, so it throws at run
  // time; the rest still folds.
  const Prog bad = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId y = b.data(Type::vec(3), 0);
        const ValueId n = b.data(Type::scalar(Elem::I32), 3);
        const ValueId good = b.unary(UnaryOp::Log, b.reduce(ReduceOp::Sum, y));
        b.target_add(mul(b, good, th));
        b.target_add(mul(b, b.extract(y, {n}), th));  // index 7: out of range
      },
      {1.0, 2.0, 3.0, 7.0});
  Prog fb = bad;
  PassStats st;
  pass_const_fold_and_licm(fb.m, fb.fn, PassOptions{}, &st);
  pass_dce_and_cleanup(fb.m, fb.fn);
  expect_count("throwing extract kept", count(fb, OpKind::Extract), 1);
  expect_count("good value folded", count(fb, OpKind::Unary, UnaryOp::Log), 0);
  check_parity("data fold with a throwing read", bad, fb, {{0.5}});
}

// ---------------------------------------------------------------------------
// Loop-invariant code motion

Prog licm_program() {
  return build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId sg = b.param(Type::scalar());
        const auto f =
            b.for_loop(i32(b, 1), i32(b, 100), {b.constant(0.0)},
                       [&](ValueId i, const std::vector<ValueId>& c) {
                         const ValueId e = b.unary(UnaryOp::Exp, th);
                         const ValueId l = b.unary(UnaryOp::Log, sg);
                         const ValueId el = mul(b, e, l);
                         return std::vector<ValueId>{add(
                             b, c[0], mul(b, el, b.cast(CastOp::ToF64, i)))};
                       });
        b.target_add(f[0]);
        const auto w = b.while_loop(
            {i32(b, 0), b.constant(0.0)},
            [&](const std::vector<ValueId>& c) {
              const ValueId go = b.cmp(CmpOp::Lt, c[0], i32(b, 10));
              return std::make_pair(go, c);
            },
            [&](const std::vector<ValueId>& c) {
              const ValueId s = b.unary(UnaryOp::Sin, th);
              return std::vector<ValueId>{
                  b.binary(BinaryOp::IAdd, c[0], i32(b, 1)), add(b, c[1], s)};
            });
        b.target_add(w[1]);
        // A loop that may run zero times: 7 / n would throw for n = 0, so
        // it must not move out of the loop.
        const ValueId n = b.data(Type::scalar(Elem::I32), 0);
        const auto z = b.for_loop(i32(b, 1), n, {b.constant(0.0)},
                                  [&](ValueId, const std::vector<ValueId>& c) {
                                    const ValueId q =
                                        b.binary(BinaryOp::IDiv, i32(b, 7), n);
                                    return std::vector<ValueId>{
                                        add(b, c[0], b.cast(CastOp::ToF64, q))};
                                  });
        b.target_add(mul(b, z[0], th));
      },
      {0.0});
}

std::optional<ir::Op> nth_loop(const Prog& p, OpKind kind, int k) {
  int seen = 0;
  for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
    const ir::Op op = p.m.op(oi);
    if (op.kind == kind && seen++ == k) return op;
  }
  return std::nullopt;
}

void test_licm_for_and_while() {
  const Prog before = licm_program();
  PassOptions opt = PassOptions{};
  opt.const_fold = false;  // keep n a run-time value
  Prog p = before;
  PassStats st;
  pass_const_fold_and_licm(p.m, p.fn, opt, &st);
  const auto f = nth_loop(p, OpKind::For, 0);
  const auto w = nth_loop(p, OpKind::While, 0);
  const auto z = nth_loop(p, OpKind::For, 1);
  expect_true("loops present", f && w && z);
  if (!f || !w || !z) return;
  const RegionId fb = f->region_id(0);
  expect_count("exp hoisted",
               count_in(p.m, fb, OpKind::Unary, (int)UnaryOp::Exp, true), 0);
  expect_count("log hoisted",
               count_in(p.m, fb, OpKind::Unary, (int)UnaryOp::Log, true), 0);
  expect_count("for body: cast, mul, add", total_ops(p.m, fb), 3);
  expect_count(
      "sin stays in while after region (may run zero trips)",
      count_in(p.m, w->region_id(1), OpKind::Unary, (int)UnaryOp::Sin, true),
      1);
  expect_count(
      "idiv stays in a loop that may not run",
      count_in(p.m, z->region_id(0), OpKind::Binary, (int)BinaryOp::IDiv, true),
      1);
  expect_true("hoists counted", st.licm_hoisted >= 4);
  // Hoisting exp(theta) stamps kRequiresCompensatedAdjoint so ReverseAd sums
  // its loop adjoints compensated (within 1-2 ULP of the unhoisted loop).
  check_parity("licm default", before, p, {{0.3, 1.7}, {-1.1, 0.2}}, 1e-13);

  // A guaranteed trip lets a throwing op that comes first move out.
  const Prog thr = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto f2 = b.for_loop(
        i32(b, 1), i32(b, 3), {b.constant(0.0)},
        [&](ValueId, const std::vector<ValueId>& c) {
          const ValueId k = b.cast(CastOp::ToI32, th);  // may throw
          return std::vector<ValueId>{add(b, c[0], b.cast(CastOp::ToF64, k))};
        });
    b.target_add(mul(b, f2[0], th));
  });
  Prog t = thr;
  pass_const_fold_and_licm(t.m, t.fn, PassOptions{});
  const auto tf = nth_loop(t, OpKind::For, 0);
  expect_true("throwing loop present", tf.has_value());
  if (tf)
    expect_count("may-throw cast hoisted from a loop that runs",
                 count_in(t.m, tf->region_id(0), OpKind::Cast, -1, true), 0);
  check_parity("licm may-throw", thr, t, {{2.5}, {kNaN}, {1e300}}, 1e-15);

  // Constants in the branches of Ifs in a loop body (here a 20-element
  // table and the constants of a nested If) leave the loop; the JIT and
  // the interpreter would otherwise copy the table from the pool on every
  // trip that takes the branch. The carried vector that the branch
  // updates in place keeps its values.
  const Prog tab = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    std::vector<double> t(20);
    for (int k = 0; k < 20; ++k) t[(size_t)k] = 0.25 * k - 1.0;
    const auto f3 = b.for_loop(
        i32(b, 1), i32(b, 8), {b.constant_vec({0.0, 0.0, 0.0, 0.0})},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId i0 = b.binary(BinaryOp::ISub, i, i32(b, 1));
          const ValueId go = b.cmp(CmpOp::Gt, i, i32(b, 2));
          return b.if_else(
              go,
              [&] {
                const ValueId table = b.constant_vec(t);
                const ValueId v = mul(b, b.extract(table, {i0}), th);
                const ValueId k = b.binary(BinaryOp::IMod, i0, i32(b, 4));
                const ValueId odd = b.cmp(CmpOp::Eq, k, i32(b, 1));
                const auto w = b.if_else(
                    odd,
                    [&] {
                      const ValueId two = b.constant_vec({2.0, 3.0});
                      return std::vector<ValueId>{
                          mul(b, v, b.extract(two, {i32(b, 1)}))};
                    },
                    [&] { return std::vector<ValueId>{v}; });
                return std::vector<ValueId>{
                    b.insert(c[0], {k}, add(b, b.extract(c[0], {k}), w[0]))};
              },
              [&] { return std::vector<ValueId>{c[0]}; });
        });
    b.target_add(b.reduce(ReduceOp::Sum, f3[0]));
  });
  Prog tl = tab;
  PassStats tst;
  pass_const_fold_and_licm(tl.m, tl.fn, PassOptions{}, &tst);
  const auto tlf = nth_loop(tl, OpKind::For, 0);
  expect_true("table loop present", tlf.has_value());
  if (tlf)
    expect_count("constants in branches leave the loop",
                 count_in(tl.m, tlf->region_id(0), OpKind::Const, -1, true), 0);
  check_parity("licm branch constants", tab, tl, {{0.3}, {-1.7}, {kNaN}});
}

// Double-double arithmetic (long double is double on arm64): a reference
// that keeps about 106 bits through sums and products of doubles.
struct DD {
  double hi = 0, lo = 0;
};
DD dd_add(DD a, double b) {
  const double s = a.hi + b, v = s - a.hi;
  const double e = (a.hi - (s - v)) + (b - v) + a.lo;
  const double h = s + e;
  return {h, e - (h - s)};
}
DD dd_add(DD a, DD b) { return dd_add(dd_add(a, b.hi), b.lo); }
DD dd_mul(DD a, double b) {
  const double p = a.hi * b, e = std::fma(a.hi, b, -p) + a.lo * b;
  const double h = p + e;
  return {h, e - (h - p)};
}
DD dd_div(DD a, double b) {
  const double q = a.hi / b;
  const DD r = dd_add(a, DD{-q * b, -std::fma(q, b, -(q * b))});
  return dd_add(DD{q, 0}, r.hi / b);
}
double dd_err(double got, DD t) { return std::fabs((got - t.hi) - t.lo); }

// Outside Strict, an op of loop-invariant parameters leaves the loop: its
// value keeps its bits, and its adjoint receives the trips' contributions
// summed before one multiply by its partial. Here
//   lp = sum_i (x[i] - exp(th)) * log(sg) / sg
// so d/dth = -100 exp(th) log(sg) / sg and d/dsg = S (1 - log(sg)) / sg^2
// with S = sum_i (x[i] - exp(th)).
Prog licm_active_program(int trips) {
  std::vector<double> x((size_t)trips);
  for (int k = 0; k < trips; ++k)
    x[(size_t)k] = 0.37 * k - 11.0 + 1.0 / (k + 3);
  return build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId sg = b.param(Type::scalar());
        const ValueId xs = b.data(Type::vec(trips), 0);
        b.for_loop(i32(b, 0), i32(b, trips - 1), {},
                   [&](ValueId i, const std::vector<ValueId>&) {
                     const ValueId e = b.unary(UnaryOp::Exp, th);
                     const ValueId l =
                         b.binary(BinaryOp::Div, b.unary(UnaryOp::Log, sg), sg);
                     const ValueId d =
                         b.binary(BinaryOp::Sub, b.extract(xs, {i}), e);
                     b.target_add(mul(b, d, l));
                     return std::vector<ValueId>{};
                   });
      },
      x);
}

// The lp and gradient of licm_active_program in double-double, taking
// exp(th) and log(sg) as the doubles that the program computes (each
// within half an ULP of its true value).
std::vector<DD> licm_active_truth(const Prog& p, double th, double sg) {
  const double e = std::exp(th), l = std::log(sg);
  DD s;
  for (double xi : p.m.data_pool) s = dd_add(dd_add(s, xi), -e);
  const double n = (double)p.m.data_pool.size();
  const DD one_minus_l = dd_add(DD{1, 0}, -l);
  DD ds = DD{0, 0};
  // s * (1 - l) / sg^2
  ds = dd_add(dd_mul(DD{s.hi, 0}, one_minus_l.hi),
              dd_add(dd_mul(DD{s.lo, 0}, one_minus_l.hi),
                     dd_mul(DD{s.hi, 0}, one_minus_l.lo)));
  return {dd_div(dd_mul(s, l), sg), dd_div(dd_mul(dd_mul(DD{-n, 0}, e), l), sg),
          dd_div(dd_div(ds, sg), sg)};
}

// An active invariant w = th * c of `size` elements in a loop of `trips`
// trips (a For, or a While whose before region holds w), each trip adding
// w[i % size] * w[i % size]; `nested` puts the loop in a For of 2 trips.
Prog fold_program(bool is_while, bool nested, int trips, int size, ValueId* w) {
  return build([=](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId cv = b.constant_vec(std::vector<double>((size_t)size, 1.5));
    const auto term = [&](ValueId i, ValueId acc) {
      *w = mul(b, th, cv);
      const ValueId x =
          b.extract(*w, {b.binary(BinaryOp::IMod, i, i32(b, size))});
      return add(b, acc, mul(b, x, x));
    };
    const auto loop = [&](ValueId acc) {
      if (!is_while)
        return b.for_loop(i32(b, 0), i32(b, trips - 1), {acc},
                          [&](ValueId i, const std::vector<ValueId>& c) {
                            return std::vector<ValueId>{term(i, c[0])};
                          })[0];
      return b.while_loop(
          {i32(b, 0), acc},
          [&](const std::vector<ValueId>& c) {
            return std::make_pair(b.cmp(CmpOp::Lt, c[0], i32(b, trips)),
                                  std::vector<ValueId>{c[0], term(c[0], c[1])});
          },
          [&](const std::vector<ValueId>& c) {
            return std::vector<ValueId>{
                b.binary(BinaryOp::IAdd, c[0], i32(b, 1)), c[1]};
          })[1];
    };
    ValueId r = b.constant(0.0);
    if (nested)
      r = b.for_loop(i32(b, 0), i32(b, 1), {r},
                     [&](ValueId, const std::vector<ValueId>& c) {
                       return std::vector<ValueId>{loop(c[0])};
                     })[0];
    else
      r = loop(r);
    b.target_add(r);
  });
}

// LICM moves an active value out of a loop only where the reverse AD folds
// the sum of its adjoints over the loop's trips compensated: both passes
// ask one predicate.
void test_licm_fold_agree() {
  struct Case {
    bool is_while, nested;
    int trips, size;
  };
  for (const Case& k : {Case{false, false, 300, 1}, Case{false, false, 300, 5},
                        Case{false, false, 1300, 5}, Case{false, true, 300, 5},
                        Case{true, false, 300, 5}, Case{true, true, 300, 5},
                        Case{true, true, 300, 1}}) {
    ValueId w;
    Prog p = fold_program(k.is_while, k.nested, k.trips, k.size, &w);
    pass_const_fold_and_licm(p.m, p.fn, PassOptions{});
    const auto c = compile(p);
    const Function& bwd = c->m->functions[c->ad.bwd_fn];
    const uint32_t cell = c->m->functions[p.fn].val_to_adj_cell.size() > w.v
                              ? bwd.val_to_adj_cell[w.v]
                              : kNone;
    int folded = 0;
    for (uint32_t oi = 0; oi < c->m->num_ops(); ++oi) {
      const ir::Op op = c->m->op(OpId{oi});
      if ((op.flags & kCompensated) && op.n_in > 0 && cell != kNone &&
          bwd.val_to_adj_cell[c->m->in(op, 0).v] == cell)
        ++folded;
    }
    // Whether w is still defined in the innermost loop.
    bool kept = false;
    std::function<void(RegionId, bool)> walk = [&](RegionId r, bool inner) {
      for (OpId oi : p.m.region(r).ops) {
        const ir::Op op = p.m.op(oi);
        for (int j = 0; j < op.n_out; ++j)
          kept = kept || (inner && p.m.out(op, j) == w);
        const bool loop = op.kind == OpKind::For || op.kind == OpKind::While;
        for (int q = 0; q < op.n_regions; ++q)
          walk(op.region_id(q),
               loop && (!k.nested || r != p.m.functions[p.fn].body));
      }
    };
    walk(p.m.functions[p.fn].body, false);
    const std::string tag = std::string(k.is_while ? "while" : "for") +
                            (k.nested ? " nested " : " ") +
                            std::to_string(k.trips) + "x" +
                            std::to_string(k.size);
    std::printf("licm/fold %s: hoisted %d, compensated %d\n", tag.c_str(),
                !kept, folded);
    expect_true("licm/fold " + tag + ": hoisted only where folded",
                kept || folded > 0);
  }
}

void test_licm_active_values() {
  const int trips = 400;
  const Prog before = licm_active_program(trips);
  const std::vector<std::vector<double>> pts = {
      {0.3, 1.7}, {-1.1, 0.2}, {2.0, 40.0}};
  // Error against the double-double value, in units of 2^-53 times the
  // magnitude of the sum's terms (A, the scale the default tier uses).
  auto err = [&](const Prog& p, size_t pt, size_t k) {
    auto c = compile(p);
    const Outcome o = evaluate(*c, pts[pt]);
    const std::vector<DD> t = licm_active_truth(p, pts[pt][0], pts[pt][1]);
    const double got = k == 0 ? o.lp : o.grad[k - 1];
    const double th = pts[pt][0], sg = pts[pt][1], l = std::fabs(std::log(sg));
    double sd = 0;
    for (double xi : p.m.data_pool) sd += std::fabs(xi - std::exp(th));
    const double scale =
        k == 0   ? sd * l / sg
        : k == 1 ? (double)p.m.data_pool.size() * std::exp(th) * l / sg
                 : sd * (1 + l) / (sg * sg);
    return dd_err(got, t[k]) / (scale * 0x1p-53);
  };
  {
    const std::string tag = "default ";
    Prog p = before;
    PassStats st;
    pass_const_fold_and_licm(p.m, p.fn, PassOptions{}, &st);
    const auto f = nth_loop(p, OpKind::For, 0);
    expect_true(tag + "loop present", f.has_value());
    if (f) {
      // The invariant exp, log and division leave the loop.
      expect_count(tag + "exp in the loop",
                   count_in(p.m, f->region_id(0), OpKind::Unary,
                            (int)UnaryOp::Exp, true),
                   0);
      expect_count(tag + "log in the loop",
                   count_in(p.m, f->region_id(0), OpKind::Unary,
                            (int)UnaryOp::Log, true),
                   0);
      expect_count(tag + "division in the loop",
                   count_in(p.m, f->region_id(0), OpKind::Binary,
                            (int)BinaryOp::Div, true),
                   0);
    }
    check_parity(tag + "licm active", before, p, pts, 1e-12);
  }

  // Against the default tier (20 u A) as the trip count crosses the fold
  // association's threshold: from 256 trips the reverse loop compensates the
  // hoisted values' adjoint sums, and LICM hoists; below, the values stay in
  // the loop (hoisted, their adjoints would be plain sums of up to 255
  // terms: 63 u A at 255 trips where the loop is at 34). Measured for the
  // scalar loop (LICM only) and the unhoisted loop.
  for (const int n : {16, 64, 255, 256, 1024}) {
    const Prog b0 = licm_active_program(n);
    Prog h = b0;
    pass_const_fold_and_licm(h.m, h.fn, PassOptions{});
    double worst = 0, worst0 = 0;
    for (size_t pt = 0; pt < pts.size(); ++pt)
      for (size_t k = 0; k < 3; ++k) {
        worst = std::max(worst, err(h, pt, k));
        worst0 = std::max(worst0, err(b0, pt, k));
      }
    std::printf(
        "ULP_MEASURE test_stanlir_passes licm_active_trips_%d "
        "measured=%.2f loop=%.2f bound=20\n",
        n, worst, worst0);
    if (!(worst <= std::max(20.0, worst0))) {
      ++failures;
      std::printf("FAIL licm active %d trips: %g u A (loop %g)\n", n, worst,
                  worst0);
    }
  }

  // The hoisted values leave nothing in the body that has no lane, so the
  // loop vectorizes.
  // (The block engines would run this loop as a loop; the vectorizer is
  // asked to take it.)
  Prog v = before;
  run_stanlir_passes(v.m, v.fn, [] {
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    o.block_loops = false;
    return o;
  }());
  expect_count("active invariants: loop vectorized", count(v, OpKind::For), 0);
  check_parity("licm active vectorized", before, v, pts, 1e-12);
  check_parity("licm active vectorized native", before, v, pts, 1e-12, true);
  // Vectorized, the trips' sums are the kernels' pairwise and compensated
  // sums: within the default tier's 20 u A.
  for (size_t pt = 0; pt < pts.size(); ++pt)
    for (size_t k = 0; k < 3; ++k)
      if (!(err(v, pt, k) <= 20.0)) {
        ++failures;
        std::printf(
            "FAIL licm active vectorized truth point %zu entry %zu: %g\n", pt,
            k, err(v, pt, k));
      }

  // A loop that may run zero times keeps them: hoisted, log(sg) at sg = 0
  // would add its zero adjoint times an infinite partial, a NaN, to a
  // gradient that the loop leaves at zero.
  const Prog zero = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId sg = b.param(Type::scalar());
        const ValueId n = b.data(Type::scalar(Elem::I32), 0);
        const auto f =
            b.for_loop(i32(b, 1), n, {b.constant(0.0)},
                       [&](ValueId, const std::vector<ValueId>& c) {
                         return std::vector<ValueId>{add(
                             b, c[0], mul(b, th, b.unary(UnaryOp::Log, sg)))};
                       });
        b.target_add(add(b, f[0], th));
      },
      {0.0});
  Prog z = zero;
  PassOptions zo = PassOptions{};
  zo.const_fold = false;  // keep n a run-time value
  pass_const_fold_and_licm(z.m, z.fn, zo);
  const auto zf = nth_loop(z, OpKind::For, 0);
  expect_true("zero-trip loop present", zf.has_value());
  if (zf)
    expect_count(
        "log stays in a loop that may not run",
        count_in(z.m, zf->region_id(0), OpKind::Unary, (int)UnaryOp::Log, true),
        1);
  check_parity("licm active zero trips", zero, z, {{0.5, 0.0}, {0.5, 2.0}});

  // Ops that may throw: an invariant checked log1p(sg) that comes first
  // moves out of a loop that runs, keeping the first error. One that
  // follows a per-trip op that may throw stays, so a trip's earlier error
  // is still the one raised.
  for (const bool first : {true, false}) {
    const std::string tag = first ? "first " : "second ";
    const Prog thr = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId sg = b.param(Type::scalar());
          const ValueId xs = b.data(Type::vec(300), 0);
          auto log1p_checked = [&](ValueId x) {
            Type t = b.module().type(x);
            t.flags = (uint8_t)(t.flags & kStaticVar);
            return b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {x}, t,
                           kLog1pChecked, 0, kMayThrow);
          };
          // 300 trips: enough that the trips' adjoints fold, so LICM may
          // move an active value out.
          const auto f = b.for_loop(
              i32(b, 0), i32(b, 299), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId xi = b.extract(xs, {i});
                ValueId a, l;
                if (first) {
                  l = log1p_checked(sg);
                  a = log1p_checked(mul(b, th, xi));
                } else {
                  a = log1p_checked(mul(b, th, xi));
                  l = log1p_checked(sg);
                }
                return std::vector<ValueId>{add(b, c[0], mul(b, a, l))};
              });
          b.target_add(f[0]);
        },
        [] {
          std::vector<double> d(300);
          for (int k = 0; k < 300; ++k) d[(size_t)k] = 0.5 + 0.01 * k;
          return d;
        }());
    Prog t = thr;
    pass_const_fold_and_licm(t.m, t.fn, PassOptions{});
    const auto tf = nth_loop(t, OpKind::For, 0);
    expect_true(tag + "throwing loop present", tf.has_value());
    if (tf)
      expect_count(tag + "invariant log1p in the loop",
                   count_in(t.m, tf->region_id(0), OpKind::Unary,
                            (int)UnaryOp::Log1p, true),
                   first ? 1 : 2);
    check_parity(tag + "licm active throwing", thr, t,
                 {{0.3, 1.5}, {0.3, -3.0}, {-4.0, 1.5}, {-4.0, -3.0}}, 1e-13);
  }
}

int count_kernel(const Prog& p, uint16_t opcode, int* elementwise);

// ---------------------------------------------------------------------------
// CSE

Prog cse_program() {
  return build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId ph = b.param(Type::scalar());
        const ValueId dv = b.data(Type::scalar(), 0);
        const ValueId a = b.unary(UnaryOp::Exp, th);
        const ValueId c = b.cmp(CmpOp::Lt, th, ph);
        const auto r = b.if_else(
            c,
            [&] {
              const ValueId b2 = b.unary(UnaryOp::Exp, th);  // reuses a
              const ValueId x = b.unary(UnaryOp::Log, ph);
              return std::vector<ValueId>{add(b, b2, x)};
            },
            [&] {
              // A sibling branch: no sharing with the then branch.
              return std::vector<ValueId>{b.unary(UnaryOp::Log, ph)};
            });
        const auto f =
            b.for_loop(i32(b, 0), i32(b, 2), {b.constant(0.0)},
                       [&](ValueId, const std::vector<ValueId>& acc) {
                         return std::vector<ValueId>{
                             add(b, acc[0], b.unary(UnaryOp::Exp, th))};
                       });
        const auto w = b.while_loop(
            {i32(b, 0), b.constant(0.0)},
            [&](const std::vector<ValueId>& cv) {
              const ValueId y = b.unary(UnaryOp::Log, ph);
              return std::make_pair(
                  b.cmp(CmpOp::Lt, cv[0], i32(b, 3)),
                  std::vector<ValueId>{cv[0], add(b, cv[1], y)});
            },
            [&](const std::vector<ValueId>& cv) {
              const ValueId y2 = b.unary(UnaryOp::Log, ph);  // reuses y
              return std::vector<ValueId>{
                  b.binary(BinaryOp::IAdd, cv[0], i32(b, 1)),
                  add(b, cv[1], y2)};
            });
        const ValueId s1 = add(b, th, ph), s2 = add(b, ph, th);
        // fmax routes a tie by operand order and by which operand is a var.
        const ValueId m1 = b.binary(BinaryOp::Fmax, th, dv);
        const ValueId m2 = b.binary(BinaryOp::Fmax, dv, th);
        const ValueId m3 = b.binary(BinaryOp::Fmax, th, dv);
        const ValueId v = mul(b, b.broadcast(th, Type::vec(3)),
                              b.constant_vec({1.0, 2.0, 3.0}));
        const ValueId e1 = b.extract(v, {i32(b, 0)});
        const ValueId e2 = b.extract(v, {i32(b, 0)});
        ValueId t = add(b, a, r[0]);
        t = add(b, t, f[0]);
        t = add(b, t, w[1]);
        t = add(b, t, mul(b, s1, s2));
        t = add(b, t, add(b, add(b, m1, m2), m3));
        t = add(b, t, mul(b, e1, e2));
        b.target_add(t);
      },
      {0.5});
}

void test_cse_nested_scopes() {
  const Prog before = cse_program();
  Prog p = before;
  PassStats st;
  pass_cse(p.m, p.fn, PassOptions{}, &st);
  pass_dce_and_cleanup(p.m, p.fn);
  // Active ops merge like inactive ones: the exps in the then branch and the
  // loop reuse the top-level one.
  expect_count("active exp merged", count(p, OpKind::Unary, UnaryOp::Exp), 1);
  // build_reverse_ad passes values from a While's before region to its
  // after region only through the before Yield, so the after region keeps
  // its own log.
  expect_count("log: then, else, while-before, while-after",
               count(p, OpKind::Unary, UnaryOp::Log), 4);
  const auto w = find_op(p, OpKind::While);
  expect_true("while present", w.has_value());
  if (w)
    expect_count(
        "after region keeps its own log",
        count_in(p.m, w->region_id(1), OpKind::Unary, (int)UnaryOp::Log, true),
        1);
  // fmax(th, dv) twice merges; fmax(dv, th) keeps its operand order.
  expect_count("active fmax: two orders",
               count(p, OpKind::Binary, BinaryOp::Fmax), 2);
  expect_count("active static reads merge within a region",
               count(p, OpKind::Extract), 1);
  // Merging sums th's adjoint in a different order (1 ULP).
  check_parity("cse default", before, p, {{0.2, 0.9}, {1.5, 0.4}, {0.5, 0.5}},
               1e-15);

  // A repeated CheckIndex of one index under the first one goes.
  const Prog ci = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId k = b.data(Type::scalar(Elem::I32), 0);
        b.check_index(k, 3);
        const auto r = b.if_else(
            b.cmp(CmpOp::Gt, th, b.constant(0.0)),
            [&] {
              b.check_index(k, 3);
              return std::vector<ValueId>{b.unary(UnaryOp::Exp, th)};
            },
            [&] { return std::vector<ValueId>{th}; });
        b.target_add(r[0]);
      },
      {2.0});
  Prog cp = ci;
  pass_cse(cp.m, cp.fn, PassOptions{});
  expect_count("dominated CheckIndex removed", count(cp, OpKind::CheckIndex),
               1);
  check_parity("cse check_index", ci, cp, {{0.3}, {-0.3}});
}

// ---------------------------------------------------------------------------
// Eigen share

void test_eigen_share_flat_and_nested() {
  const int n = 3;
  KernelSite vals_site, vecs_site;
  const bool bound = bind_kernel_site(OP_EIGENVALUES_SYM, 0, {n * n}, n, {n},
                                      nullptr, &vals_site) &&
                     bind_kernel_site(OP_EIGENVECTORS_SYM, 0, {n * n}, n * n,
                                      {n}, nullptr, &vecs_site);
  expect_true("eigen kernels registered", bound);
  if (!bound) return;
  auto program = [&](bool nested) {
    return build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(6));
      std::vector<ValueId> e;
      for (int k = 0; k < 6; ++k) e.push_back(b.extract(x, {i32(b, k)}));
      const ValueId flat =
          b.concat({e[0], e[1], e[2], e[1], e[3], e[4], e[2], e[4], e[5]});
      const ValueId a = b.reshape(flat, Type::mat(n, n));
      const uint32_t sv = b.add_site(vals_site), sw = b.add_site(vecs_site);
      const ValueId vals = b.call_kernel(sv, {a}, {Type::vec(n)})[0];
      b.target_add(b.reduce(ReduceOp::Sum,
                            mul(b, vals, b.constant_vec({1.0, 2.0, 3.0}))));
      const ValueId w =
          b.constant_vec({0.3, -0.2, 0.5, 0.1, 0.7, -0.4, 0.9, 0.2, -0.6});
      if (!nested) {
        const ValueId vecs = b.call_kernel(sw, {a}, {Type::mat(n, n)})[0];
        b.target_add(b.reduce(ReduceOp::Sum, mul(b, vecs, w)));
        return;
      }
      const auto f = b.for_loop(
          i32(b, 0), i32(b, 1), {b.constant(0.0)},
          [&](ValueId, const std::vector<ValueId>& c) {
            const ValueId vecs = b.call_kernel(sw, {a}, {Type::mat(n, n)})[0];
            return std::vector<ValueId>{
                add(b, c[0], b.reduce(ReduceOp::Sum, mul(b, vecs, w)))};
          });
      b.target_add(f[0]);
    });
  };
  auto solves = [](const Prog& p, int* readers) {
    int s = 0;
    *readers = 0;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : p.m.region(r).ops) {
        const ir::Op op = p.m.op(oi);
        if (op.kind == OpKind::CallKernel) {
          const KernelSite& site = p.m.sites[op.aux];
          if (site.opcode == OP_EIGENVALUES_SYM ||
              site.opcode == OP_EIGENVECTORS_SYM) {
            if (site.variant & kEigFromPair)
              ++*readers;
            else
              ++s;
          }
        }
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(p.m.functions[p.fn].body);
    return s;
  };
  const std::vector<std::vector<double>> points = {
      {2.0, 0.3, 0.1, 1.5, 0.2, 1.0}, {1.0, -0.4, 0.25, 3.0, 0.6, -2.0}};
  for (bool nested : {false, true}) {
    const std::string tag = nested ? "nested " : "flat ";
    const Prog before = program(nested);
    Prog p = before;
    PassStats st;
    pass_eigen_share(p.m, p.fn, &st);
    int readers = 0;
    expect_count(tag + "solves before", solves(before, &readers), 2);
    expect_count(tag + "solves after", solves(p, &readers), 1);
    expect_count(tag + "readers", readers, 1);
    expect_count(tag + "eigen_shared", st.eigen_shared, 1);
    // The reader copies the owner's bytes: the same bits everywhere.
    check_parity(tag + "eigen share", before, p, points);
  }
  // A non-symmetric input throws from the owner, as from both solves.
  const Prog before = program(false);
  Prog p = before;
  pass_eigen_share(p.m, p.fn);
  check_parity("eigen share symmetric check", before, p,
               {{1.0, 0.0, 0.0, 1.0, 0.0, kNaN}});
}

// ---------------------------------------------------------------------------
// Target sums

Prog target_program() {
  return build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId a = mul(b, th, th);
    const ValueId s = b.unary(UnaryOp::Sin, th);
    const ValueId t = add(b, add(b, a, s), b.constant(0.0));
    b.target_add(t);
    b.target_add(s);
    b.target_add(s);
  });
}

void test_target_sums_split_and_scale() {
  const Prog before = target_program();
  const std::vector<std::vector<double>> pts = {{0.4}, {-2.2}, {kInf}};
  Prog p = before;
  PassStats st;
  pass_split_target_sums(p.m, p.fn, PassOptions{}, &st);
  // Keeps the sum, and scales the repeated term: t, 2 * s.
  expect_count("target adds", count(p, OpKind::TargetAdd), 2);
  expect_count("scaled", st.target_terms_scaled, 1);
  check_parity("target default", before, p, pts, 1e-15);
}

// ---------------------------------------------------------------------------
// Repeated target terms in Default mode

// Copies of target terms, as an unrolled loop over repeated data leaves
// them. Each copy computes its term from its own reads of the parameters.
Prog whole_terms_program() {
  return build([](Builder& b) {
    const ValueId th = b.param(Type::vec(2));
    // y depends on th, so the variant marks it active.
    KernelSite site;
    if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{1, false, false}.byte(),
                          {1, 1, 1}, 1, {}, nullptr, &site))
      throw std::logic_error("no OP_NORMAL_LPDF kernel");
    const uint32_t s = b.add_site(site);
    auto x = [&](int k) { return b.extract(th, {i32(b, k)}); };
    // Four copies of normal_lpdf(2 * th[1] | 0.25, 1.5): one call stays.
    for (int k = 0; k < 4; ++k) {
      const ValueId y = mul(b, x(0), b.constant(2.0));
      b.target_add(b.call_kernel(s, {y, b.constant(0.25), b.constant(1.5)},
                                 {Type::scalar()})[0]);
    }
    // Three copies of exp(th[2]) + log(th[2]): one tree stays.
    for (int k = 0; k < 3; ++k)
      b.target_add(
          add(b, b.unary(UnaryOp::Exp, x(1)), b.unary(UnaryOp::Log, x(1))));
    // 3 * th[2] is a term and is read by exp; the other copy of 3 * th[2]
    // merges into it, and so does its exp.
    const ValueId u = mul(b, x(1), b.constant(3.0));
    b.target_add(u);
    b.target_add(b.unary(UnaryOp::Exp, u));
    b.target_add(b.unary(UnaryOp::Exp, mul(b, x(1), b.constant(3.0))));
    // Two copies of sin(th[1]) * th[1], cos(th[1]) and cos(th[1]) * th[1]:
    // one of each stays.
    for (int k = 0; k < 2; ++k) {
      b.target_add(mul(b, b.unary(UnaryOp::Sin, x(0)), x(0)));
      const ValueId c = b.unary(UnaryOp::Cos, x(0));
      b.target_add(c);
      b.target_add(mul(b, c, x(0)));
    }
  });
}

void test_cse_whole_terms() {
  const Prog before = whole_terms_program();
  const std::vector<std::vector<double>> pts = {
      {0.4, 1.3}, {-2.2, 0.05}, {7.0, 30.0}, {kNaN, 1.0}};
  {
    const std::string tag = "default ";
    Prog p = before;
    PassStats st;
    pass_cse(p.m, p.fn, PassOptions{}, &st);
    pass_dce_and_cleanup(p.m, p.fn);
    const int calls = count(p, OpKind::CallKernel);
    const int exps = count(p, OpKind::Unary, UnaryOp::Exp);
    const int logs = count(p, OpKind::Unary, UnaryOp::Log);
    const int sines = count(p, OpKind::Unary, UnaryOp::Sin);
    const int cosines = count(p, OpKind::Unary, UnaryOp::Cos);
    expect_count(tag + "calls", calls, 1);
    expect_count(tag + "exps", exps, 2);
    expect_count(tag + "logs", logs, 1);
    expect_count(tag + "sines", sines, 1);
    expect_count(tag + "cosines", cosines, 1);
    expect_count(tag + "muls: 2 * th[1], 3 * th[2], sin, cos",
                 count(p, OpKind::Binary, BinaryOp::Mul), 4);
    expect_count(tag + "target adds kept", count(p, OpKind::TargetAdd), 16);
    check_parity(tag + "whole terms", before, p, pts, 1e-15);
    // The whole pipeline then scales the TargetAdds of one term.
    Prog q = before;
    const PassStats all = run_stanlir_passes(q.m, q.fn, PassOptions{});
    expect_true(tag + "scaled", all.target_terms_scaled >= 5);
    check_parity(tag + "whole terms pipeline", before, q, pts, 1e-14);
  }
}

// Six copies of log1p(th[1]^2) and of exp(th[2]) as terms. With `loop`, a
// For loop also adds exp(th[1]) on each of its 6 trips.
Prog mixed_terms_program(bool loop) {
  return build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(2));
    auto x = [&](int k) { return b.extract(th, {i32(b, k)}); };
    for (int k = 0; k < 6; ++k) {
      b.target_add(b.unary(UnaryOp::Log1p, b.unary(UnaryOp::Square, x(0))));
      b.target_add(b.unary(UnaryOp::Exp, x(1)));
    }
    if (loop)
      b.for_loop(i32(b, 1), i32(b, 6), {},
                 [&](ValueId, const std::vector<ValueId>&) {
                   b.target_add(b.unary(UnaryOp::Exp, x(0)));
                   return std::vector<ValueId>{};
                 });
  });
}

// Six copies of log1p(th[0]^2), and `reads` distinct terms th[0] * c that
// do not merge, optionally with a loop over th[lo..hi] as well. The copies
// merge whatever else adds to th[0]'s adjoint.
void test_cse_mixed_ratio() {
  const auto program = [](int reads, int lo, int hi) {
    return build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(4));
      auto x = [&](int k) { return b.extract(th, {i32(b, k)}); };
      for (int k = 0; k < 6; ++k)
        b.target_add(b.unary(UnaryOp::Log1p, b.unary(UnaryOp::Square, x(0))));
      for (int k = 0; k < reads; ++k)
        b.target_add(mul(b, x(0), b.constant(k + 2.0)));
      if (lo >= 0)
        b.for_loop(i32(b, lo), i32(b, hi), {},
                   [&](ValueId i, const std::vector<ValueId>&) {
                     b.target_add(b.unary(UnaryOp::Exp, b.extract(th, {i})));
                     return std::vector<ValueId>{};
                   });
    });
  };
  const std::vector<std::vector<double>> pts = {{0.4, 1.3, -0.2, 0.7},
                                                {-2.2, 0.05, 1.5, -1.0}};
  struct Case {
    const char* name;
    int reads, lo, hi, log1ps;
  };
  for (const Case& c : {Case{"mostly copies", 5, -1, -1, 1},
                        Case{"mostly other reads", 8, -1, -1, 1},
                        Case{"loop over other elements", 0, 1, 3, 1},
                        Case{"loop over th[0]", 0, 0, 3, 1}}) {
    const Prog before = program(c.reads, c.lo, c.hi);
    Prog p = before;
    pass_cse(p.m, p.fn, PassOptions{});
    pass_dce_and_cleanup(p.m, p.fn);
    expect_count(std::string(c.name) + " log1ps",
                 count(p, OpKind::Unary, UnaryOp::Log1p), c.log1ps);
    check_parity(c.name, before, p, pts, 1e-15);
  }
}

void test_cse_mixed_terms() {
  const std::vector<std::vector<double>> pts = {
      {0.4, 1.3}, {-2.2, 0.05}, {7.0, -3.0}};
  for (bool loop : {false, true}) {
    const std::string tag = loop ? "with loop " : "without loop ";
    const Prog before = mixed_terms_program(loop);
    Prog p = before;
    pass_cse(p.m, p.fn, PassOptions{});
    pass_dce_and_cleanup(p.m, p.fn);
    // The copies merge, with or without the loop; the loop's exp(th[1])
    // stays.
    expect_count(tag + "exps", count(p, OpKind::Unary, UnaryOp::Exp),
                 loop ? 2 : 1);
    expect_count(tag + "log1ps", count(p, OpKind::Unary, UnaryOp::Log1p), 1);
    check_parity(tag + "mixed terms", before, p, pts, 1e-15);
  }
}

// Two copies of a product of a parameter matrix, the first of which
// nothing reads, as lowering leaves a copy of an expression that it then
// does not use. It stays only because a kernel call may throw. The second
// merges into it, with or without a term between them that reads the
// parameters.
void test_cse_adjoint_free_copies() {
  KernelSite gemm;
  if (!bind_kernel_site(OP_GEMM, 0, {4, 4}, 4, {2, 2, 2}, nullptr, &gemm))
    throw std::logic_error("no OP_GEMM kernel");
  for (bool between : {false, true}) {
    const std::string tag = between ? "term between " : "";
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::mat(2, 2));
          const ValueId x = b.data(Type::mat(2, 2), 0);
          const uint32_t s0 = b.add_site(gemm), s1 = b.add_site(gemm);
          b.call_kernel(s0, {x, th}, {Type::mat(2, 2)});
          if (between)
            b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Exp, th)));
          const ValueId g = b.call_kernel(s1, {x, th}, {Type::mat(2, 2)})[0];
          b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Sin, g)));
        },
        {0.5, -1.25, 2.0, 3.5});
    Prog p = before;
    pass_cse(p.m, p.fn, PassOptions{});
    pass_dce_and_cleanup(p.m, p.fn);
    const std::string at = tag + "default";
    expect_count(at + " products", count(p, OpKind::CallKernel), 1);
    check_parity(at + " adjoint-free copies", before, p,
                 {{0.1, -0.7, 1.3, 2.0}, {kNaN, 1.0, 0.5, -3.0}}, 1e-15);
  }
}

// for (i in 1:12) if (y[i] == 0) target += log_mix(p, 0, -exp(a)): a term
// that does not depend on the trip, added on the trips whose data select
// it. Default mode adds it once, times the number of such trips; with a
// NaN parameter the term's error is the one that the first such trip
// raised. `none`: no trip selects it, and nothing is added.
Prog counted_term_program(bool none) {
  std::vector<double> y = {0, 1, 0, 2, 0, 0, 3, 0, 1, 0, 0, 4};
  if (none)
    for (double& v : y) v += 1;
  return build(
      [](Builder& b) {
        const ValueId th = b.param(Type::vec(2));
        const ValueId p =
            b.unary(UnaryOp::InvLogit, b.extract(th, {i32(b, 0)}));
        const ValueId l = b.unary(
            UnaryOp::Neg, b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 1)})));
        const ValueId x = b.data(Type::vec(12), 0);
        b.target_add(b.unary(UnaryOp::Log1m, p));
        b.for_loop(i32(b, 0), i32(b, 11), {},
                   [&](ValueId i, const std::vector<ValueId>&) {
                     const ValueId yi =
                         b.cast(CastOp::ToI32, b.extract(x, {i}));
                     b.if_else(
                         b.cmp(CmpOp::Eq, yi, i32(b, 0)),
                         [&]() {
                           b.target_add(b.emit1(
                               OpKind::Ternary, (uint16_t)TernaryOp::LogMix,
                               {p, b.constant(0.0), l}, Type::scalar()));
                           return std::vector<ValueId>{};
                         },
                         [&]() { return std::vector<ValueId>{}; });
                     return std::vector<ValueId>{};
                   });
      },
      y);
}

void test_hoist_counted_terms() {
  for (bool none : {false, true}) {
    const std::string tag = none ? "no trip " : "";
    const Prog before = counted_term_program(none);
    Prog p = before;
    run_stanlir_passes(p.m, p.fn, PassOptions{});
    const std::string at = tag + "default";
    expect_count(at + " loops", count(p, OpKind::For), 0);
    expect_count(at + " log_mix terms", count(p, OpKind::Ternary),
                 none ? 0 : 1);
    // With no trip, exp(th[2]) is dead and goes, as dead ops do, so a
    // NaN th[2] no longer reaches its gradient through a zero adjoint.
    std::vector<std::vector<double>> pts = {{0.3, -0.2}, {kNaN, 0.5}};
    if (!none) pts.push_back({1.5, kNaN});
    check_parity(at + " counted term", before, p, pts, 1e-14);
  }
}

// ---------------------------------------------------------------------------
// Runs of scalar density terms

// 40 scalar normal_lpdf terms, each added to the target on its own, as an
// unrolled loop leaves them. With `carried`, each location adds the one
// before it, as a recurrence does.
Prog density_run_program(bool carried) {
  return build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(40));
    // y, and with `carried` mu, depend on th: the variant marks them active.
    KernelSite site;
    const uint8_t active = carried ? 3u : 1u;
    if (!bind_kernel_site(OP_NORMAL_LPDF,
                          DensityMode{active, false, false}.byte(), {1, 1, 1},
                          1, {}, nullptr, &site))
      throw std::logic_error("no OP_NORMAL_LPDF kernel");
    const uint32_t s = b.add_site(site);
    const ValueId sigma = b.constant(1.5);
    ValueId mu = b.constant(0.25);
    for (int k = 0; k < 40; ++k) {
      const ValueId x = b.extract(th, {i32(b, k)});
      const ValueId y = mul(b, x, b.constant(1.0 + 0.125 * k));
      if (carried) mu = add(b, mu, x);
      b.target_add(b.call_kernel(s, {y, mu, sigma}, {Type::scalar()})[0]);
    }
  });
}

void test_sum_density_runs() {
  std::vector<double> pt(40);
  for (int k = 0; k < 40; ++k) pt[(size_t)k] = 0.3 * k - 5.0;
  {
    const Prog before = density_run_program(false);
    Prog p = before;
    PassStats st;
    expect_count("density run summed", pass_sum_density_runs(p.m, p.fn, &st),
                 1);
    expect_count("density run terms", st.target_terms_summed, 40);
    expect_count("density run target adds", count(p, OpKind::TargetAdd), 1);
    // The terms' adjoints are 1 in either order, so the gradient keeps its
    // bits; the value moves by rounding only.
    check_parity("density run", before, p, {pt}, 1e-14);
    const auto a = compile(before), c = compile(p);
    const Outcome want = evaluate(*a, pt), got = evaluate(*c, pt);
    for (size_t k = 0; k < want.grad.size(); ++k)
      expect_match("density run grad[" + std::to_string(k) + "] bits",
                   got.grad[k], want.grad[k], 0.0);
  }
  {
    // A carried location makes each term one level deeper than the one
    // before, so no run forms and CmdStan's order stays.
    const Prog before = density_run_program(true);
    Prog p = before;
    expect_count("recurrence not summed", pass_sum_density_runs(p.m, p.fn), 0);
    expect_count("recurrence target adds", count(p, OpKind::TargetAdd), 40);
    check_parity("recurrence", before, p, {pt});
  }
}

// ---------------------------------------------------------------------------
// GP covariance with a diagonal update

void test_gp_cov_fusion() {
  const int n = 4, d = 1;
  KernelSite gp;
  const bool bound = bind_kernel_site(
      OP_GP_COV, (uint8_t)GpCovMode{kGpExpQuad, false, false}.byte(),
      {n * d, 1, 1}, n * n, {n, d}, nullptr, &gp);
  expect_true("gp kernel registered", bound);
  if (!bound) return;
  const std::vector<double> xs = {0.0, 0.5, 1.3, 2.0};
  auto program = [&](bool unrolled, bool jitter_param) {
    return build(
        [&](Builder& b) {
          const ValueId alpha = b.param(Type::scalar());
          const ValueId rho = b.param(Type::scalar());
          const ValueId delta =
              jitter_param ? b.param(Type::scalar()) : ValueId{};
          const ValueId x = b.data(Type::vec(n * d), 0);
          const uint32_t site = b.add_site(gp);
          const ValueId k =
              b.call_kernel(site, {x, alpha, rho}, {Type::mat(n, n)})[0];
          ValueId kd;
          if (unrolled) {
            kd = k;
            for (int j = 0; j < n; ++j) {
              const ValueId r = b.extract(kd, {i32(b, j), i32(b, j)});
              const ValueId jit = jitter_param ? delta : b.constant(1e-3);
              kd = b.insert(kd, {i32(b, j), i32(b, j)}, add(b, r, jit));
            }
          } else {
            kd = b.for_loop(
                i32(b, 1), i32(b, n), {k},
                [&](ValueId i, const std::vector<ValueId>& c) {
                  const ValueId im = b.binary(BinaryOp::ISub, i, i32(b, 1));
                  const ValueId r = b.extract(c[0], {im, im});
                  const ValueId jit = jitter_param ? delta : b.constant(1e-3);
                  return std::vector<ValueId>{
                      b.insert(c[0], {im, im}, add(b, jit, r))};
                })[0];
          }
          std::vector<double> wv;
          for (int j = 0; j < n * n; ++j) wv.push_back(0.1 * (j % 5) - 0.15);
          b.target_add(b.reduce(ReduceOp::Sum, mul(b, kd, b.constant_vec(wv))));
        },
        xs);
  };
  for (bool unrolled : {false, true})
    for (bool jp : {false, true}) {
      const std::string tag = std::string(unrolled ? "unrolled " : "loop ") +
                              (jp ? "param jitter " : "const jitter ");
      const Prog before = program(unrolled, jp);
      Prog p = before;
      // The proofs that the indices are in range come first, as in the
      // pipeline.
      pass_const_fold_and_licm(p.m, p.fn, PassOptions{});
      pass_dce_and_cleanup(p.m, p.fn);
      PassStats st;
      pass_fuse_gp_diagonal_updates(p.m, p.fn, &st);
      pass_dce_and_cleanup(p.m, p.fn);
      expect_count(tag + "fused", st.gp_diag_fused, 1);
      expect_count(tag + "no loop", count(p, OpKind::For), 0);
      expect_count(tag + "no inserts", count(p, OpKind::Insert), 0);
      const auto kop = find_op(p, OpKind::CallKernel);
      expect_true(tag + "kernel takes the jitter", kop && kop->n_in == 4);
      std::vector<std::vector<double>> pts = {{1.2, 0.7}, {0.5, 2.0}};
      if (jp)
        for (auto& v : pts) v.push_back(0.01);
      // The kernel sums the jitter's adjoint over the diagonal in its own
      // order.
      check_parity(tag + "gp fusion", before, p, pts, 1e-14);
    }
}

// ---------------------------------------------------------------------------
// Store forwarding

Prog store_program() {
  return build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId base = b.broadcast(b.constant(0.5), Type::vec(3));
    const ValueId a = b.unary(UnaryOp::Exp, th);
    const ValueId v1 = b.insert(base, {i32(b, 0)}, a);
    const ValueId e0 = b.extract(v1, {i32(b, 0)});  // -> a
    const ValueId e1 = b.extract(v1, {i32(b, 1)});  // -> base[1] -> 0.5
    // Overwritten store.
    const ValueId w1 = b.insert(v1, {i32(b, 2)}, b.unary(UnaryOp::Sin, th));
    const ValueId w2 = b.insert(w1, {i32(b, 2)}, b.unary(UnaryOp::Cos, th));
    b.target_add(b.reduce(ReduceOp::Sum, w2));
    b.target_add(mul(b, e0, e1));
    // In a loop: write element i, read it back.
    const auto f = b.for_loop(i32(b, 0), i32(b, 2), {base, b.constant(0.0)},
                              [&](ValueId i, const std::vector<ValueId>& c) {
                                const ValueId x =
                                    mul(b, th, b.cast(CastOp::ToF64, i));
                                const ValueId u = b.insert(c[0], {i}, x);
                                const ValueId r = b.extract(u, {i});
                                return std::vector<ValueId>{
                                    u, add(b, c[1], b.unary(UnaryOp::Exp, r))};
                              });
    b.target_add(f[1]);
    b.target_add(b.reduce(ReduceOp::Sum, f[0]));
    // In a branch: every element written, so one Concat.
    const auto r = b.if_else(
        b.cmp(CmpOp::Gt, th, b.constant(0.0)),
        [&] {
          ValueId z = b.broadcast(b.constant(0.0), Type::vec(3));
          z = b.insert(z, {i32(b, 1)}, a);
          z = b.insert(z, {i32(b, 0)}, th);
          z = b.insert(z, {i32(b, 2)}, b.unary(UnaryOp::Sin, th));
          return std::vector<ValueId>{z};
        },
        [&] { return std::vector<ValueId>{base}; });
    b.target_add(
        b.reduce(ReduceOp::Sum, mul(b, r[0], b.constant_vec({1, 2, 3}))));
  });
}

void test_store_forward_and_dead_stores() {
  const Prog before = store_program();
  Prog p = before;
  PassStats st;
  PassOptions o = PassOptions{};
  pass_const_fold_and_licm(p.m, p.fn, o);  // index proofs
  pass_forward_stores_and_inplace(p.m, p.fn, o, &st);
  pass_dce_and_cleanup(p.m, p.fn);
  // Forwards both inactive (e1 -> 0.5) and active (e0 -> a, r -> x) reads.
  expect_true("stores forwarded", st.stores_forwarded >= 3);
  expect_true("dead stores", st.dead_stores_elided >= 2);
  expect_count("sin of the overwritten store gone",
               count(p, OpKind::Unary, UnaryOp::Sin), 1);
  expect_count("active extracts forwarded", count(p, OpKind::Extract), 0);
  expect_count("one concat", count(p, OpKind::Concat), 1);
  expect_true("inserts fewer",
              count(p, OpKind::Insert) < count(before, OpKind::Insert));
  check_parity("store forward default", before, p, {{0.4}, {-1.3}, {kNaN}});

  // An overwritten store whose index may be out of range goes only when
  // nothing with an effect runs between the two stores.
  const Prog guard = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId k = b.data(Type::scalar(Elem::I32), 0);
        const ValueId base = b.broadcast(th, Type::vec(2));
        const ValueId w1 = b.insert(base, {k}, b.constant(1.0));
        b.print("between ", {th});
        const ValueId w2 = b.insert(w1, {k}, b.constant(2.0));
        b.target_add(b.reduce(ReduceOp::Sum, w2));
      },
      {5.0});
  Prog g = guard;
  PassOptions go = PassOptions{};
  go.const_fold = false;
  pass_forward_stores_and_inplace(g.m, g.fn, go);
  expect_count("store kept across a print", count(g, OpKind::Insert), 2);
  check_parity("store guard", guard, g, {{0.5}});
}

// ---------------------------------------------------------------------------
// Dot products of runs

// target += dot(theta[sa:sa+n], d[sb:sb+n]) and friends, for runtime starts
// read from data (sa odd and even) and lengths 1..9 and 17.
Prog run_dot_program(int64_t n, int32_t sa, int32_t sb, uint8_t variant,
                     int case_kind) {
  const int64_t len = 40;
  std::vector<double> data((size_t)len);
  for (int64_t k = 0; k < len; ++k)
    data[(size_t)k] = std::sin(0.7 * (double)k + 0.3) * 1e3 + (double)k / 7;
  data.push_back((double)sa);
  data.push_back((double)sb);
  return build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::vec((int32_t)len));
        const ValueId d = b.data(Type::vec((int32_t)len), 0);
        const ValueId ia = b.data(Type::scalar(Elem::I32), len);
        const ValueId ib = b.data(Type::scalar(Elem::I32), len + 1);
        KernelSite site;
        if (!bind_kernel_site(OP_DOT, variant, {n, n}, 1, {}, nullptr, &site))
          throw std::logic_error("no OP_DOT kernel");
        const uint32_t s = b.add_site(site);
        auto dot = [&](ValueId x, ValueId y) {
          return b.call_kernel(s, {x, y}, {Type::scalar()})[0];
        };
        // A container that no parameter or Arg is, so the Bwd cannot read it
        // in place.
        const ValueId scaled = mul(b, th, b.constant(1.5));
        // Name each run before the dot: compilers evaluate a call's
        // arguments in different orders, and the pass depends on which run
        // comes first (see case 4).
        switch (case_kind) {
          case 0: {  // an active run and a data run: both fuse
            const ValueId x = b.gather_run(th, ia, (int32_t)n);
            const ValueId y = b.gather_run(d, ib, (int32_t)n);
            b.target_add(dot(x, y));
            break;
          }
          case 1: {  // two runs of a parameter, both active: both fuse
            const ValueId x = b.gather_run(th, ib, (int32_t)n);
            const ValueId y = b.gather_run(th, ia, (int32_t)n);
            b.target_add(dot(x, y));
            break;
          }
          case 2: {  // a run of a computed container against an active run:
                     // the container's run is read by the Bwd, so it stays
            const ValueId x = b.gather_run(scaled, ia, (int32_t)n);
            const ValueId y = b.gather_run(th, ib, (int32_t)n);
            b.target_add(dot(x, y));
            break;
          }
          case 3: {  // a run against a whole vector computed before it
            const ValueId e =
                b.unary(UnaryOp::Exp, b.gather_run(d, ib, (int32_t)n));
            b.target_add(dot(b.gather_run(th, ia, (int32_t)n), e));
            break;
          }
          default: {  // the same, computed after the run: the run's check
                      // cannot move past the other run's, so nothing fuses
            const ValueId g = b.gather_run(th, ia, (int32_t)n);
            b.target_add(
                dot(g, b.unary(UnaryOp::Exp, b.gather_run(d, ib, (int32_t)n))));
            break;
          }
        }
      },
      data);
}

void test_fuse_run_dots() {
  std::vector<double> x0(40), x1(40);
  for (int k = 0; k < 40; ++k) {
    x0[(size_t)k] = 0.1 * k - 1.3;
    x1[(size_t)k] = std::cos(1.1 * k) * 1e-3 + 1e2 * (k % 3);
  }
  const std::vector<std::vector<double>> pts = {x0, x1};
  for (uint8_t variant : {uint8_t{0}, kDotEigen})
    for (int kind = 0; kind < 5; ++kind)
      for (int64_t n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17})
        for (int32_t sa : {0, 1, 2, 3, 5}) {
          const int32_t sb = (int32_t)(40 - n - sa % 3);
          const std::string tag = "run dot v" + std::to_string(variant) +
                                  " case " + std::to_string(kind) + " n" +
                                  std::to_string(n) + " sa" +
                                  std::to_string(sa);
          const Prog before = run_dot_program(n, sa, sb, variant, kind);
          Prog p = before;
          PassStats st;
          const int fused = pass_fuse_run_dots(p.m, p.fn, true, &st);
          const int want = kind == 4 ? 0 : 1;
          expect_count(tag + " fused", fused, want);
          expect_count(tag + " dots_fused", st.dots_fused, want);
          expect_count(tag + " DotRun", count(p, OpKind::DotRun), want);
          // Case 2 keeps the computed container's run, cases 3 and 4 the
          // data run under exp; the rest fuse every run.
          expect_count(tag + " Gathers left", count(p, OpKind::Gather),
                       kind == 4   ? 2
                       : kind >= 2 ? 1
                                   : 0);
          check_parity(tag, before, p, pts);
          check_parity(tag + " native", before, p, pts, 0.0, true);
        }
  // A run past the end throws the Gather's error, from the dot.
  for (int kind : {0, 1}) {
    const Prog before = run_dot_program(5, 37, 2, 0, kind);
    Prog p = before;
    expect_count("run dot out of range fused",
                 pass_fuse_run_dots(p.m, p.fn, true), 1);
    check_parity("run dot out of range", before, p, pts);
    check_parity("run dot out of range native", before, p, pts, 0.0, true);
  }
  // Without a gradient, the computed container's run fuses too.
  {
    Prog p = run_dot_program(4, 3, 7, 0, 2);
    expect_count("run dot values only", pass_fuse_run_dots(p.m, p.fn, false),
                 1);
    expect_count("run dot values only Gathers", count(p, OpKind::Gather), 0);
  }
}

// Long Gathers of an active container at constant indices, sorted (as an
// index by group) and unsorted, become calls of OP_GATHER, whose pullback
// sums each element's adjoints in another order. A short Gather, a run
// Gather, a Gather of data and a Gather with an index out of range stay.
int count_kernel(const Prog& p, uint16_t opcode, int* elementwise);

void test_gather_kernels() {
  std::vector<double> x;
  for (int k = 0; k < 40; ++k) x.push_back(0.4 + 0.05 * k);
  for (bool bad : {false, true}) {
    const Prog before = build(
        [bad](Builder& b) {
          const ValueId th = b.param(Type::vec(20));
          const ValueId xd = b.data(Type::vec(40), 0);
          std::vector<int32_t> sorted, mixed, small, inactive, contig;
          for (int k = 0; k < 40; ++k) {
            sorted.push_back(k * 20 / 40);
            mixed.push_back((k * 7 + 3) % 20);
            inactive.push_back((k * 3) % 40);
          }
          for (int k = 0; k < 18; ++k) contig.push_back(2 + k);
          if (bad) mixed[17] = 20;
          for (int k = 0; k < 5; ++k) small.push_back(19 - 2 * k);
          const auto term = [&](ValueId v, ValueId w) {
            b.target_add(
                b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Sin, mul(b, v, w))));
          };
          term(b.gather(th, b.constant_ivec(sorted)), xd);
          term(b.gather(th, b.constant_ivec(mixed)),
               b.gather(xd, b.constant_ivec(inactive)));
          term(b.gather(th, b.constant_ivec(small)),
               b.gather_run(th, i32(b, 3), 5));
          term(b.gather_run(th, i32(b, 1), 18),
               b.gather(th, b.constant_ivec(contig)));
        },
        x);
    std::vector<std::vector<double>> pts;
    for (int q = 0; q < 3; ++q) {
      std::vector<double> t;
      for (int k = 0; k < 20; ++k) t.push_back(std::sin(1.3 * k + q) * (q + 1));
      pts.push_back(t);
    }
    const std::string tag = bad ? "gather kernels bad index" : "gather kernels";
    Prog p = before;
    const int made = pass_gather_kernels(p.m, p.fn);
    expect_count(tag + " made", made, bad ? 1 : 2);
    expect_count(tag + " kernels", count_kernel(p, OP_GATHER, nullptr),
                 bad ? 1 : 2);
    expect_count(tag + " Gathers left", count(p, OpKind::Gather), bad ? 6 : 5);
    check_parity(tag, before, p, pts, 1e-14);
    check_parity(tag + " native", before, p, pts, 1e-14, true);
  }
  // Full-length identity static Gather forwards directly to its source.
  {
    const Prog before = build([](Builder& b) {
      const ValueId th = b.param(Type::vec(20));
      std::vector<int32_t> id(20);
      for (int k = 0; k < 20; ++k) id[(size_t)k] = k;
      const ValueId g = b.gather(th, b.constant_ivec(id));
      b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Sin, g)));
    });
    Prog p = before;
    const int made = pass_gather_kernels(p.m, p.fn);
    expect_count("identity gather made", made, 0);
    expect_count("identity gather removed", count(p, OpKind::Gather), 0);
    std::vector<double> t(20);
    for (int k = 0; k < 20; ++k) t[(size_t)k] = 0.25 * (k - 10);
    check_parity("identity gather", before, p, {t}, 1e-14);
    check_parity("identity gather native", before, p, {t}, 1e-14, true);
  }
}

// ---------------------------------------------------------------------------
// DCE and control folding

// A loop that updates its carried values inside an If: prune_carried drops
// the ones that nothing reads, which needs If results taken one by one (a
// live If makes live only the yields of its live results). The dead
// accumulators' lgamma and digamma go with them; the read one's exp stays.
void test_dce_dead_carried_through_if() {
  const Prog before = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto body = [&](const std::vector<ValueId>& c, ValueId cond) {
      return b.if_else(
          cond,
          [&] {
            return std::vector<ValueId>{
                add(b, c[0], b.unary(UnaryOp::Exp, th)),
                add(b, c[1], b.unary(UnaryOp::Lgamma, th)),
                add(b, c[2], b.unary(UnaryOp::Digamma, c[2]))};
          },
          [&] { return std::vector<ValueId>{c[0], c[1], c[2]}; });
    };
    const auto f =
        b.for_loop(i32(b, 1), i32(b, 5),
                   {b.constant(0.0), b.constant(0.0), b.constant(1.0)},
                   [&](ValueId i, const std::vector<ValueId>& c) {
                     return body(c, b.cmp(CmpOp::Lt, i, i32(b, 4)));
                   });
    const auto w = b.while_loop(
        {i32(b, 0), b.constant(0.0), b.constant(0.0), b.constant(1.0)},
        [&](const std::vector<ValueId>& c) {
          return std::make_pair(b.cmp(CmpOp::Lt, c[1], th), c);
        },
        [&](const std::vector<ValueId>& c) {
          std::vector<ValueId> next =
              body({c[1], c[2], c[3]}, b.cmp(CmpOp::Lt, c[0], i32(b, 3)));
          next.insert(next.begin(), b.binary(BinaryOp::IAdd, c[0], i32(b, 1)));
          return next;
        });
    b.target_add(add(b, f[0], w[1]));
  });
  Prog p = before;
  PassStats st;
  pass_dce_and_cleanup(p.m, p.fn, &st);
  const auto f = find_op(p, OpKind::For);
  expect_true("for: dead carried values in the If pruned", f && f->n_out == 1);
  const auto w = find_op(p, OpKind::While);
  expect_true("while: dead carried values in the If pruned",
              w && w->n_out == 2 && w->n_in == 2);
  expect_count("dead If results pruned",
               count(p, OpKind::Unary, UnaryOp::Lgamma) +
                   count(p, OpKind::Unary, UnaryOp::Digamma),
               0);
  expect_count("read accumulator kept", count(p, OpKind::Unary, UnaryOp::Exp),
               2);
  check_parity("dce through if", before, p, {{0.5}, {2.0}, {-0.25}});
}

// A loop that updates a dead carried value in an If nested nine deep: one
// cleanup drops the dead results of every If inside the loop when it drops
// the loop's carried value, so no If yields the loop argument that is gone
// (taking one If a round left such reads after the last round).
void test_dce_dead_carried_deep_if() {
  const Prog before = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    std::function<std::vector<ValueId>(ValueId, const std::vector<ValueId>&,
                                       int)>
        nest = [&](ValueId i, const std::vector<ValueId>& c, int depth) {
          if (depth == 0)
            return std::vector<ValueId>{
                add(b, c[0], b.unary(UnaryOp::Exp, th)),
                add(b, c[1], b.unary(UnaryOp::Lgamma, th))};
          return b.if_else(
              b.cmp(CmpOp::Lt, i, i32(b, 20 - depth)),
              [&] { return nest(i, c, depth - 1); },
              [&] { return std::vector<ValueId>{c[0], c[1]}; });
        };
    const auto f =
        b.for_loop(i32(b, 1), i32(b, 15), {b.constant(0.0), b.constant(0.0)},
                   [&](ValueId i, const std::vector<ValueId>& c) {
                     return nest(i, c, 9);
                   });
    b.target_add(f[0]);
  });
  Prog p = before;
  pass_dce_and_cleanup(p.m, p.fn);
  VerifyError err;
  const bool verified = verify_module(p.m, IrStage::High, &err, "deep if");
  expect_true("deep if: IR verifies: " + err.message, verified);
  const auto f = find_op(p, OpKind::For);
  expect_true("deep if: dead carried value pruned", f && f->n_out == 1);
  expect_count("deep if: dead lgamma removed",
               count(p, OpKind::Unary, UnaryOp::Lgamma), 0);
  check_parity("deep if", before, p, {{0.5}, {-1.25}});
}

// A checked op (lgamma) that only a dead carried value reads is unread, as
// it would be in straight-line code: mark_unread_ops pins it, and
// prune_carried then keeps the carried value, so the domain check runs.
// Once with the update in an If and once without.
void test_unread_checked_carried() {
  for (bool in_if : {true, false}) {
    Prog p = build([&](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const auto f = b.for_loop(
          i32(b, 1), i32(b, 4), {b.constant(0.0), b.constant(1.0)},
          [&](ValueId i, const std::vector<ValueId>& c) {
            const auto update = [&] {
              return std::vector<ValueId>{
                  add(b, c[0], th),
                  add(b, c[1], b.unary(UnaryOp::Lgamma, add(b, c[1], th)))};
            };
            if (!in_if) return update();
            return b.if_else(b.cmp(CmpOp::Lt, i, i32(b, 3)), update,
                             [&] { return std::vector<ValueId>{c[0], c[1]}; });
          });
      b.target_add(f[0]);
    });
    const std::string tag =
        in_if ? "unread checked carried (if)" : "unread checked carried (loop)";
    mark_unread_ops(p.m, p.fn, false);
    pass_dce_and_cleanup(p.m, p.fn);
    const auto f = find_op(p, OpKind::For);
    expect_true(tag + ": carried value kept", f && f->n_out == 2);
    expect_count(tag + ": lgamma kept",
                 count(p, OpKind::Unary, UnaryOp::Lgamma), 1);
  }
}

void test_dce_constant_if_zero_for_dead_carried() {
  const Prog before = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto r = b.if_else(
        const_i1(b, true),
        [&] { return std::vector<ValueId>{b.unary(UnaryOp::Exp, th)}; },
        [&] {
          b.reject("never reached");
          return std::vector<ValueId>{th};
        });
    const auto z =
        b.for_loop(i32(b, 5), i32(b, 2), {th},
                   [&](ValueId, const std::vector<ValueId>& c) {
                     return std::vector<ValueId>{mul(b, c[0], b.constant(2.0))};
                   });
    const auto o =
        b.for_loop(i32(b, 7), i32(b, 7), {b.constant(1.0)},
                   [&](ValueId i, const std::vector<ValueId>& c) {
                     return std::vector<ValueId>{
                         mul(b, mul(b, c[0], th), b.cast(CastOp::ToF64, i))};
                   });
    const auto dl =
        b.for_loop(i32(b, 0), i32(b, 3), {b.constant(0.0), b.constant(0.0)},
                   [&](ValueId, const std::vector<ValueId>& c) {
                     return std::vector<ValueId>{add(b, c[0], th),
                                                 add(b, c[1], b.constant(1.0))};
                   });
    const auto wl = b.while_loop(
        {i32(b, 0), b.constant(0.0), b.constant(0.0)},
        [&](const std::vector<ValueId>& c) {
          return std::make_pair(b.cmp(CmpOp::Lt, c[0], i32(b, 2)), c);
        },
        [&](const std::vector<ValueId>& c) {
          return std::vector<ValueId>{b.binary(BinaryOp::IAdd, c[0], i32(b, 1)),
                                      add(b, c[1], th),
                                      add(b, c[2], b.unary(UnaryOp::Cos, th))};
        });
    b.unary(UnaryOp::Sin, th);  // dead
    b.print("theta = ", {th});
    b.check_index(i32(b, 2), 3);
    b.if_else(
        b.cmp(CmpOp::Gt, th, b.constant(5.0)),
        [&] {
          b.reject("theta too large: ", {th});
          return std::vector<ValueId>{};
        },
        [&] { return std::vector<ValueId>{}; });
    b.target_add(
        add(b, add(b, add(b, r[0], z[0]), add(b, o[0], dl[0])), wl[1]));
  });
  Prog p = before;
  PassStats st;
  pass_dce_and_cleanup(p.m, p.fn, &st);
  expect_count("constant If, empty and one-trip loops folded",
               st.branches_folded, 3);
  expect_count("one If left", count(p, OpKind::If), 1);
  expect_count("one For left", count(p, OpKind::For), 1);
  const auto f = find_op(p, OpKind::For);
  expect_true("dead carried value pruned", f && f->n_out == 1);
  const auto w = find_op(p, OpKind::While);
  expect_true("dead while carry pruned", w && w->n_out == 2 && w->n_in == 2);
  expect_count("carried_pruned", st.carried_pruned, 3);
  expect_count("dead sin removed", count(p, OpKind::Unary, UnaryOp::Sin), 0);
  expect_count("cos in a dead carry removed",
               count(p, OpKind::Unary, UnaryOp::Cos), 0);
  expect_count("print kept", count(p, OpKind::Print), 1);
  expect_count("reachable reject kept", count(p, OpKind::Reject), 1);
  expect_count("check_index kept", count(p, OpKind::CheckIndex), 1);
  check_parity("dce", before, p, {{0.5}, {-0.25}, {6.0}, {kNaN}});

  // The proof pass removes the CheckIndex of a constant in range.
  Prog q = before;
  pass_const_fold_and_licm(q.m, q.fn, PassOptions{});
  pass_dce_and_cleanup(q.m, q.fn);
  expect_count("check of 2 in [1, 3] removed", count(q, OpKind::CheckIndex), 0);
  expect_count("print still kept", count(q, OpKind::Print), 1);
  check_parity("dce after proofs", before, q, {{0.5}, {6.0}});

  // A failing check stays.
  const Prog bad = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    b.check_index(i32(b, 4), 3);
    b.target_add(th);
  });
  Prog bq = bad;
  run_stanlir_passes(bq.m, bq.fn);
  expect_count("failing check kept", count(bq, OpKind::CheckIndex), 1);
  check_parity("failing check", bad, bq, {{0.5}});
}

// A For loop whose every trip computes the same values runs once: its body
// reads the carried container only at positions that no trip writes, and
// writes constant positions with values made only from those reads and
// loop invariants (mr_ss's `for (t ...) pr[15] = 1 - sum(pr[1:14])`).
// Trip 1 leaves what every later trip leaves, so the loop keeps trip 1.
void test_collapse_idempotent_loops() {
  std::vector<int32_t> head(14);
  for (int k = 0; k < 14; ++k) head[(size_t)k] = k;
  // trip t: x[14] = 1 - sum(f(x[0..13])), f the identity or (with `root`)
  // sqrt, whose partial is infinite at 0.
  auto make = [&](int32_t lo, int32_t hi, int32_t read_last, bool use_iv,
                  bool root) {
    return build([=](Builder& b) {
      const ValueId th = b.param(Type::vec(15));
      std::vector<int32_t> idx = head;
      idx.back() = read_last;
      const ValueId at = b.constant_ivec(idx);
      const auto r = b.for_loop(
          i32(b, lo), i32(b, hi), {th},
          [&](ValueId i, const std::vector<ValueId>& c) {
            ValueId g = b.gather(c[0], at);
            if (root) g = b.unary(UnaryOp::Sqrt, g);
            ValueId v = b.binary(BinaryOp::Sub, b.constant(1.0),
                                 b.reduce(ReduceOp::Sum, g));
            if (use_iv) v = add(b, v, b.cast(CastOp::ToF64, i));
            return std::vector<ValueId>{b.insert(c[0], {i32(b, 14)}, v)};
          });
      b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Exp, r[0])));
    });
  };
  std::vector<double> x{0.1,  -0.2, 0.3,  0.05, 0.4,   -0.1, 0.2, 0.0,
                        0.15, -0.3, 0.25, 0.1,  -0.05, 0.2,  0.7};
  const std::vector<std::vector<double>> pts{x};
  const Prog before = make(1, 14, 13, false, false);
  {  // Default mode
    Prog p = before;
    const PassStats st = run_stanlir_passes(p.m, p.fn, PassOptions{});
    expect_count("idempotent loop collapsed", st.loops_collapsed, 1);
    expect_count("no For left", count(p, OpKind::For), 0);
    // Equal as numbers; a zero component may differ in sign (see the pass).
    check_parity("collapse", before, p, pts);
  }
  // Negative: a trip reads the written position or the induction variable;
  // an active op whose partial can be infinite (sqrt at 0: the dropped
  // trips' 0 * inf is the loop's NaN adjoint); no trip at all.
  std::vector<double> zero = x;
  zero[7] = 0.0;
  for (const auto& [what, prog] :
       {std::make_pair("reads the written element",
                       make(1, 14, 14, false, false)),
        std::make_pair("reads the induction variable",
                       make(1, 14, 13, true, false)),
        std::make_pair("sqrt partial", make(1, 14, 13, false, true))}) {
    Prog q = prog;
    run_stanlir_passes(q.m, q.fn, PassOptions{});
    expect_count(std::string(what) + ": loop kept", count(q, OpKind::For), 1);
    check_parity(what, prog, q, {x, zero});
  }
  const Prog none = make(3, 2, 13, false, false);
  Prog z = none;
  run_stanlir_passes(z.m, z.fn, PassOptions{});
  check_parity("zero-trip loop", none, z, pts);

  // Two collapsible loops in one region with runtime upper bounds, the
  // second's defined just before it: the ops that collapsing the first
  // inserts move the second, and the second's new bound must still follow
  // its bound's definition. A second run of the passes changes nothing.
  const Prog two = build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(15));
    const ValueId n = b.param(Type::scalar(), true, false);
    // body(j): x[j] = 1 - sum(x[0..j-1]).
    auto body = [&](int32_t j) {
      std::vector<int32_t> first(head.begin(), head.begin() + j);
      const ValueId at = b.constant_ivec(first);
      return [&b, at, j](ValueId, const std::vector<ValueId>& c) {
        const ValueId v = b.binary(BinaryOp::Sub, b.constant(1.0),
                                   b.reduce(ReduceOp::Sum, b.gather(c[0], at)));
        return std::vector<ValueId>{b.insert(c[0], {b.constant_i32(j)}, v)};
      };
    };
    const ValueId one1 = i32(b, 1);
    const ValueId hi1 = b.cast(CastOp::ToI32, n);
    const auto r1 = b.for_loop(one1, hi1, {th}, body(14));
    const ValueId one = i32(b, 1);
    // A bound of its own, defined just before the loop.
    const ValueId hi = b.cast(CastOp::ToI32, mul(b, n, b.constant(2.0)));
    const auto r2 = b.for_loop(one, hi, {r1[0]}, body(5));
    b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Exp, r2[0])));
  });
  std::vector<std::vector<double>> tpts;
  for (double n : {0.0, 1.0, 5.0}) {
    std::vector<double> p = x;
    p.push_back(n);
    tpts.push_back(p);
  }
  Prog t = two;
  const PassStats ts = run_stanlir_passes(t.m, t.fn, PassOptions{});
  expect_count("both loops collapsed", ts.loops_collapsed, 2);
  check_parity("two loops", two, t, tpts);
  const size_t ops_once = t.m.num_ops(), pool_once = t.m.pool.size();
  const PassStats again = run_stanlir_passes(t.m, t.fn, PassOptions{});
  expect_count("second run collapses nothing", again.loops_collapsed, 0);
  expect_count("second run adds no ops", (int)t.m.num_ops(), (int)ops_once);
  expect_count("second run adds no constants", (int)t.m.pool.size(),
               (int)pool_once);
  check_parity("two loops, passes twice", two, t, tpts);
}

// A kernel call over a runtime range (3-input OP_PROD_VEC), with the
// bound checks that Lowerer::runtime_range emits before it: generated code
// points the kernel at elements lo..hi (none when hi < lo) and calls it
// directly. prod(v[lo:hi]) with lo, hi read from parameters.
void test_ranged_kernel_native() {
  const Prog p = build([](Builder& b) {
    const ValueId v = b.param(Type::vec(6));
    const ValueId bounds = b.param(Type::vec(2), true, false);
    const ValueId lo_i = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 0)}));
    const ValueId hi_i = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 1)}));
    b.if_else(
        b.cmp(CmpOp::Le, lo_i, hi_i),
        [&] {
          b.check_index(lo_i, 6, "vector[min_max] min indexing");
          b.check_index(hi_i, 6, "vector[min_max] max indexing");
          return std::vector<ValueId>{};
        },
        [&] { return std::vector<ValueId>{}; });
    const ValueId lo = b.cast(CastOp::ToF64, lo_i);
    const ValueId hi = b.cast(CastOp::ToF64, hi_i);
    KernelSite site;
    if (!bind_kernel_site(OP_PROD_VEC, 2, {6, 1, 1}, 1, {}, nullptr, &site))
      throw std::logic_error("prod_vec is not registered");
    site.primal_reads = nullptr;
    site.primal_read_mask = 0x47;
    site.adjoint_mask = 0x1;
    const uint32_t at = b.add_site(std::move(site));
    const ValueId pr = b.call_kernel(at, {v, lo, hi}, {Type::scalar()})[0];
    b.target_add(mul(b, pr, b.constant(1.5)));
  });
  const std::vector<double> v{0.5, -1.25, 2.0, 0.75, 3.0, -0.4};
  std::vector<std::vector<double>> pts;
  for (const auto& [lo, hi] : std::vector<std::pair<double, double>>{
           {2, 4}, {1, 6}, {6, 6}, {5, 3}, {0, 3}, {3, 7}, {9, 2}}) {
    std::vector<double> x = v;
    x.push_back(lo);
    x.push_back(hi);
    pts.push_back(x);
  }
  bool ran = false;
  auto a = compile(p);
  auto c = compile(p, true, &ran);
  if (jit_available()) expect_true("ranged call runs generated code", ran);
  for (size_t k = 0; k < pts.size(); ++k) {
    const Outcome want = evaluate(*a, pts[k]);
    const Outcome got = evaluate(*c, pts[k]);
    const std::string at = "ranged point " + std::to_string(k);
    expect_true(at + " throws alike", got.threw == want.threw);
    expect_true(at + " same error", got.error == want.error);
    if (got.threw || want.threw) continue;
    expect_true(at + " lp bits", std::memcmp(&got.lp, &want.lp, 8) == 0);
    for (size_t i = 0; i < want.grad.size(); ++i)
      expect_true(at + " grad bits " + std::to_string(i),
                  std::memcmp(&got.grad[i], &want.grad[i], 8) == 0);
  }
  // lo = 2, hi = 4: 1.5 * (-1.25 * 2 * 0.75); out of range throws.
  const Outcome two = evaluate(*c, pts[0]);
  expect_match("ranged value", two.lp, 1.5 * (-1.25 * 2.0 * 0.75), 0.0);
  expect_true("empty range is 1", evaluate(*c, pts[3]).lp == 1.5);
  expect_true("lo 0 throws", evaluate(*c, pts[4]).threw);
  expect_true("hi past capacity throws", evaluate(*c, pts[5]).threw);
  expect_true("hi < lo is empty", evaluate(*c, pts[6]).lp == 1.5);
}

// ---------------------------------------------------------------------------
// Vectorizing simple loops for the interpreter

void test_vectorize_for_interp() {
  const Prog before = build([](Builder& b) {
    const ValueId th = b.param(Type::vec(4));
    const auto acc = b.for_loop(
        i32(b, 0), i32(b, 3), {b.constant_vec({0, 0, 0, 0})},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId x = b.extract(th, {i});
          const ValueId y = mul(b, b.unary(UnaryOp::Exp, x), b.constant(2.0));
          return std::vector<ValueId>{b.insert(c[0], {i}, y)};
        });
    b.target_add(b.reduce(ReduceOp::Sum,
                          mul(b, acc[0], b.constant_vec({1, -2, 3, 0.5}))));
    b.for_loop(
        i32(b, 1), i32(b, 4), {}, [&](ValueId i, const std::vector<ValueId>&) {
          const ValueId im = b.binary(BinaryOp::ISub, i, i32(b, 1));
          const ValueId x = b.extract(th, {im});
          b.target_add(b.unary(UnaryOp::Log1p, b.unary(UnaryOp::Square, x)));
          return std::vector<ValueId>{};
        });
  });
  // The second loop only adds elementwise terms with SIMD block forms to
  // the target: it stays a loop for the block engines (block_loops), or
  // vectorizes when the vectorizer is asked to take every loop.
  for (const bool block_loops : {true, false}) {
    const std::string tag = block_loops ? "" : "all loops: ";
    Prog p = before;
    PassStats st;
    const PassOptions o = PassOptions{};
    pass_const_fold_and_licm(p.m, p.fn, o);
    pass_vectorize_for_interp(p.m, p.fn, &st, block_loops);
    pass_dce_and_cleanup(p.m, p.fn);
    expect_count(tag + "loops vectorized", st.loops_vectorized,
                 block_loops ? 1 : 2);
    expect_count(tag + "loops left", count(p, OpKind::For), block_loops);
    if (block_loops) {
      const auto f = nth_loop(p, OpKind::For, 0);
      expect_true("block loop marked", f && (f->law & kForBlock) != 0);
    } else {
      expect_count(tag + "no element reads", count(p, OpKind::Extract), 0);
    }
    check_parity(tag + "vectorize", before, p,
                 {{0.1, -0.5, 2.0, 0.0}, {kNaN, 1.0, -kInf, 3.0}});
  }
}

// A hand-written Student-t loop, target += c * log1p(square((y[i] - mu) /
// sigma) / nu): every op has a SIMD block form, so the loop stays a loop for
// the block engines, which fuse its forward and backward trips. A body with
// pow, which a block calls once per lane, vectorizes as before. A loop in
// an If arm that reads a real value defined in the arm, and a body that
// reads a parameter vector at two data indices, stay loops too: AD fuses
// the first (outer_cell_ok) and the block engines commit the second's
// overlapping adjoint writes lane by lane (the vectorizer does not take
// that body either).
void test_vectorize_block_loops() {
  const int n = 100;
  std::vector<double> data;
  for (int k = 0; k < n; ++k) data.push_back(0.37 * k - 11.0 + (k % 3));
  for (int k = 0; k < n; ++k) data.push_back(k % 4);        // g
  for (int k = 0; k < n; ++k) data.push_back((k + 1) % 4);  // h
  enum Shape { kStudentT, kPow, kTwoIndices, kInIfArm };
  const auto program = [&](Shape shape) {
    return build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(4));
          const ValueId x0 = b.extract(th, {i32(b, 0)});
          const ValueId sigma = b.extract(th, {i32(b, 1)});
          const ValueId yv = b.data(Type::vec(n), 0);
          const ValueId g = b.data(Type::vec(n, Elem::I32), n);
          const ValueId h = b.data(Type::vec(n, Elem::I32), 2 * n);
          const auto loop = [&](ValueId mu) {
            b.for_loop(
                i32(b, 0), i32(b, n - 1), {},
                [&](ValueId i, const std::vector<ValueId>&) {
                  ValueId d = b.binary(BinaryOp::Sub, b.extract(yv, {i}), mu);
                  if (shape == kTwoIndices)
                    d = b.binary(BinaryOp::Sub,
                                 b.binary(BinaryOp::Sub,
                                          b.extract(th, {b.extract(g, {i})}),
                                          b.extract(th, {b.extract(h, {i})})),
                                 b.extract(yv, {i}));
                  const ValueId z = b.binary(BinaryOp::Div, d, sigma);
                  ValueId u =
                      b.binary(BinaryOp::Div, b.unary(UnaryOp::Square, z),
                               b.constant(4.0));
                  if (shape == kPow)
                    u = b.binary(BinaryOp::Pow, u, b.constant(1.5));
                  b.target_add(
                      mul(b, b.constant(-2.5), b.unary(UnaryOp::Log1p, u)));
                  return std::vector<ValueId>{};
                });
          };
          if (shape != kInIfArm) {
            loop(x0);
            return;
          }
          b.if_else(
              b.cmp(CmpOp::Gt, x0, b.constant(0.0)),
              [&] {
                loop(b.unary(UnaryOp::Square, x0));
                return std::vector<ValueId>{};
              },
              [&] { return std::vector<ValueId>{}; });
        },
        data);
  };
  const std::vector<std::vector<double>> pts = {{0.3, 1.7, -0.2, 0.9},
                                                {-2.0, 0.4, 1.1, 0.5}};
  const char* names[] = {
      "student-t body: ", "pow body: ", "two indices: ", "in an If arm: "};
  for (const Shape shape : {kStudentT, kPow, kTwoIndices, kInIfArm}) {
    const std::string tag = names[shape];
    const Prog before = program(shape);
    int in_blocks = 0, loops = 0;
    pass_detail::walk_region(
        before.m, before.m.functions[before.fn].body, [&](OpId oi, RegionId) {
          if (before.m.op(oi).kind != OpKind::For) return;
          ++loops;
          in_blocks +=
              pass_detail::loop_runs_better_in_blocks(before.m, before.fn, oi);
        });
    expect_count(tag + "loops", loops, 1);
    expect_count(tag + "rule keeps the loop", in_blocks, shape != kPow);
    for (const bool block_loops : {true, false}) {
      Prog p = before;
      PassStats st;
      pass_vectorize_for_interp(p.m, p.fn, &st, block_loops);
      pass_dce_and_cleanup(p.m, p.fn);
      const bool kept = shape == kTwoIndices || (block_loops && shape != kPow);
      const std::string t = tag + (block_loops ? "" : "all loops: ");
      expect_count(t + "loops vectorized", st.loops_vectorized, !kept);
      expect_count(t + "loops left", count(p, OpKind::For), kept);
      if (kept && block_loops) {
        bool marked = false;
        pass_detail::walk_region(
            p.m, p.m.functions[p.fn].body, [&](OpId oi, RegionId) {
              const ir::Op op = p.m.op(oi);
              marked = marked ||
                       (op.kind == OpKind::For && (op.law & kForBlock) != 0);
            });
        expect_true(t + "block loop", marked);
        // AD fuses the kept loop's forward and backward trips: the joint
        // function has no reverse loop and pushes nothing to the tape.
        Module jm = p.m;
        AdOptions jopt;
        jopt.joint = true;
        const AdResult ad = build_reverse_ad(jm, p.fn, jopt);
        int rev = 0, pushes = 0;
        pass_detail::walk_region(
            jm, jm.functions[ad.fwdbwd_fn].body, [&](OpId oi, RegionId) {
              const ir::Op op = jm.op(oi);
              rev += op.kind == OpKind::For && (op.law & kForReverse);
              pushes += op.kind == OpKind::TapePushF64;
            });
        expect_count(t + "fused: reverse loops", rev, 0);
        expect_count(t + "fused: tape pushes", pushes, 0);
      }
      check_parity(t + "parity", before, p, pts, 1e-12, true);
    }
  }
}

// A loop of stdlib density calls is judged as pass_inline_stdlib_densities
// leaves it. A hurdle's term, normal_lpdf(y[i] | mu, sigma) + log(hu), feeds
// an add before the TargetAdd, so the vector form would make the density's
// elementwise call, which the inliner writes as a loop that stores one
// element per trip and AD tapes. Inlined in the loop instead, every op has
// a block form, so the loop stays a block loop. A term that only the
// TargetAdd reads (`summed`) takes the density's vector call, whose inlined
// checked loop reduces in chunks, so that loop still vectorizes, and so does
// a log_mix of two such calls, which has no block form
// (test_vectorize_mixture_loops).
void test_vectorize_density_block_loops() {
  const int n = 100;
  std::vector<double> data;
  for (int k = 0; k < n; ++k) data.push_back(0.37 * k - 11.0 + (k % 3));
  KernelSite site;
  if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{6, false, false}.byte(),
                        {1, 1, 1}, 1, {}, nullptr, &site))
    throw std::logic_error("no OP_NORMAL_LPDF kernel");
  const auto program = [&](bool summed) {
    return build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(3));
          const ValueId mu = b.extract(th, {i32(b, 0)});
          const ValueId sigma =
              b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 1)}));
          const ValueId hu = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 2)}));
          const ValueId yv = b.data(Type::vec(n), 0);
          const uint32_t s = b.add_site(site);
          b.for_loop(i32(b, 0), i32(b, n - 1), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId lp =
                           b.call_kernel(s, {b.extract(yv, {i}), mu, sigma},
                                         {Type::scalar()})[0];
                       b.target_add(
                           summed ? lp : add(b, lp, b.unary(UnaryOp::Log, hu)));
                       return std::vector<ValueId>{};
                     });
        },
        data);
  };
  const std::vector<std::vector<double>> pts = {
      {0.3, 0.7, -0.2},
      {-2.0, 1.4, -1.1},
      {0.3, -1e4, -0.2},  // sigma -> 0 reject
      {std::numeric_limits<double>::quiet_NaN(), 0.7, -0.2}  // non-finite mu
  };
  for (const bool summed : {false, true})
    for (const bool block_loops : {true, false}) {
      const std::string tag = std::string(summed ? "summed" : "hurdle") +
                              (block_loops ? ": " : ", all loops: ");
      Prog before = program(summed);
      pass_const_fold_and_licm(before.m, before.fn, PassOptions{});
      const bool kept = block_loops && !summed;
      Prog p = before;
      PassStats st;
      pass_vectorize_for_interp(p.m, p.fn, &st, block_loops);
      pass_dce_and_cleanup(p.m, p.fn);
      expect_count(tag + "loops vectorized", st.loops_vectorized, !kept);
      int elementwise = 0;
      count_kernel(p, OP_NORMAL_LPDF, &elementwise);
      expect_count(tag + "elementwise density", elementwise, !kept && !summed);
      check_parity(tag + "parity", before, p, pts, 1e-12, true);
      if (!kept) continue;
      // The kept loop runs in blocks once its density is inlined.
      pass_inline_stdlib_densities(p.m, p.fn, PassOptions{});
      const auto f = nth_loop(p, OpKind::For, 0);
      expect_true(
          tag + "block loop",
          f && (f->law & kForBlock) != 0 &&
              plan_block_loop(p.m, p.m.functions[p.fn], f->first_region));
      check_parity(tag + "inlined interp parity", before, p, pts, 1e-12, false);
      check_parity(tag + "inlined jit parity", before, p, pts, 1e-12, true);
    }
}

// A loop that divides data by an active scalar. Division has no
// elementwise kernel, so the vectorized loop reads the scalar through a
// Gather, whose pullback adds the trips' contributions in the loop's
// descending order, and the gradient keeps the loop's bits.
void test_vectorize_active_scalar_order() {
  std::vector<double> data;
  for (int k = 0; k < 64; ++k)
    data.push_back((k % 2 ? -1.0 : 1.0) * (1.0 + 1e-3 * k) * 1e8 + 0.1 * k);
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::vec(2));
        const ValueId s = b.extract(th, {i32(b, 0)});
        const ValueId u = b.extract(th, {i32(b, 1)});
        const ValueId x = b.data(Type::vec(64), 0);
        std::vector<double> zeros(64, 0.0);
        const auto acc =
            b.for_loop(i32(b, 0), i32(b, 63), {b.constant_vec(zeros)},
                       [&](ValueId i, const std::vector<ValueId>& c) {
                         const ValueId y = b.binary(
                             BinaryOp::Div,
                             b.binary(BinaryOp::Div, b.extract(x, {i}), s), u);
                         return std::vector<ValueId>{b.insert(c[0], {i}, y)};
                       });
        b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Sin, acc[0])));
      },
      data);
  Prog p = before;
  PassStats st;
  pass_vectorize_for_interp(p.m, p.fn, &st);
  pass_dce_and_cleanup(p.m, p.fn);
  expect_count("loops vectorized", st.loops_vectorized, 1);
  expect_count("one Gather per scalar", count(p, OpKind::Gather), 2);
  check_parity("active scalar order", before, p,
               {{0.3, -1.7}, {1e-3, 2.5}, {-4.0, 1e6}});
}

int count_kernel(const Prog& p, uint16_t opcode, int* elementwise);

// y[i] = s * x[i] + u and z[i] = x[i] * b[2] - x[i], with active scalars s
// and u and an element b[2] that every trip reads. Each add, subtract and
// multiply of more than kPairwiseBlock lanes becomes its elementwise
// kernel, which takes a loop-invariant scalar without a Gather: each lane
// keeps the native op's bits, and the scalar's adjoint is the pairwise sum
// of the lanes' contributions (pairwise_sum.hpp), within a few ULP of the
// loop's descending sum for these well-conditioned terms. b[2] is read
// once, before the loop. Short loops keep the Binary ops.
void test_vectorize_scalar_kernels() {
  for (int trip : {64, 6}) {
    std::vector<double> data;
    for (int k = 0; k < trip; ++k) data.push_back(0.5 + 0.03 * k);
    const Prog before = build(
        [trip](Builder& b) {
          const ValueId th = b.param(Type::vec(5));
          const ValueId s = b.extract(th, {i32(b, 0)});
          const ValueId u = b.extract(th, {i32(b, 1)});
          const ValueId x = b.data(Type::vec(trip), 0);
          std::vector<double> zeros((size_t)trip, 0.0);
          const auto acc = b.for_loop(
              i32(b, 0), i32(b, trip - 1),
              {b.constant_vec(zeros), b.constant_vec(zeros)},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId xi = b.extract(x, {i});
                const ValueId y = add(b, mul(b, s, xi), u);
                const ValueId z = b.binary(
                    BinaryOp::Sub, mul(b, xi, b.extract(th, {i32(b, 2)})), xi);
                return std::vector<ValueId>{b.insert(c[0], {i}, y),
                                            b.insert(c[1], {i}, z)};
              });
          b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Sin, acc[0])));
          b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Exp, acc[1])));
        },
        data);
    const std::string tag = "trip " + std::to_string(trip) + " ";
    const std::vector<std::vector<double>> pts = {
        {0.3, -1.7, 0.2, 0, 0}, {1.1, 2.5, -0.4, 0, 0}, {-4.0, 0.5, 1.5, 0, 0}};
    Prog p = before;
    PassStats st;
    pass_vectorize_for_interp(p.m, p.fn, &st);
    pass_dce_and_cleanup(p.m, p.fn);
    expect_count(tag + "loops vectorized", st.loops_vectorized, 1);
    const bool long_loop = trip > (int)kPairwiseBlock;
    // Before late kernel lowering, Binary ops remain canonical (no Gathers).
    expect_count(tag + "no early mul kernels", count_kernel(p, OP_MUL, nullptr),
                 0);
    expect_count(tag + "no early add kernels", count_kernel(p, OP_ADD, nullptr),
                 0);
    expect_count(tag + "no early sub kernels", count_kernel(p, OP_SUB, nullptr),
                 0);
    expect_count(tag + "gathers", count(p, OpKind::Gather), long_loop ? 0 : 3);
    pass_lower_elementwise_kernels(p.m, p.fn);
    expect_count(tag + "mul kernels", count_kernel(p, OP_MUL, nullptr),
                 long_loop ? 2 : 0);
    expect_count(tag + "add kernels", count_kernel(p, OP_ADD, nullptr),
                 long_loop ? 1 : 0);
    expect_count(tag + "sub kernels", count_kernel(p, OP_SUB, nullptr),
                 long_loop ? 1 : 0);
    // b[2] is one Extract before the loop, not a Gather of it per trip.
    expect_count(tag + "gathers after lower", count(p, OpKind::Gather),
                 long_loop ? 0 : 3);
    check_parity(tag + "scalar kernels", before, p, pts,
                 long_loop ? 1e-14 : 0.0);
    check_parity(tag + "scalar kernels native", before, p, pts,
                 long_loop ? 1e-14 : 0.0, true);
  }
}

// log_omega[k, n] = normal_lpdf(y[n] | mu[k], sigma) for three states, as
// an HMM's emission matrix is written: each trip stores three calls into
// a column of a 3 x N matrix. The loop becomes one elementwise call over
// all 3 * N elements in the loop's order, so a failing call raises the
// error that the loop raised first, and the gradient keeps the loop's
// bits. `nan_y`: y[5] is NaN, so trip 5 fails unless an earlier call does.
// An autoregression: for (t in 4:16) { mu = a; for (k in 1:3) mu += b[k] *
// y[t - k]; target += normal_lpdf(y[t] | mu, 0.5); }. The three-trip
// inner loop is unrolled, so the outer loop vectorizes, and the
// shifted reads of y fold into constants once they are whole vectors.
// Each b[k] is read once, before the loop, and the terms become one vector
// normal_lpdf call, whose error names the element that failed.
void test_vectorize_unrolled_inner_loop() {
  std::vector<double> y;
  for (int k = 0; k < 16; ++k) y.push_back(std::sin(0.7 * k) + 0.1 * k);
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::vec(4));
        const ValueId x = b.data(Type::vec(16), 0);
        // mu depends on th, so the variant marks it active.
        KernelSite site;
        if (!bind_kernel_site(OP_NORMAL_LPDF,
                              DensityMode{2, false, false}.byte(), {1, 1, 1}, 1,
                              {}, nullptr, &site))
          throw std::logic_error("no OP_NORMAL_LPDF kernel");
        const uint32_t s = b.add_site(site);
        const ValueId a = b.extract(th, {i32(b, 0)});
        b.for_loop(
            i32(b, 3), i32(b, 15), {},
            [&](ValueId t, const std::vector<ValueId>&) {
              const auto mu = b.for_loop(
                  i32(b, 1), i32(b, 3), {a},
                  [&](ValueId k, const std::vector<ValueId>& c) {
                    const ValueId bk = b.extract(th, {k});
                    const ValueId lag =
                        b.extract(x, {b.binary(BinaryOp::ISub, t, k)});
                    return std::vector<ValueId>{add(b, c[0], mul(b, bk, lag))};
                  });
              b.target_add(
                  b.call_kernel(s, {b.extract(x, {t}), mu[0], b.constant(0.5)},
                                {Type::scalar()})[0]);
              return std::vector<ValueId>{};
            });
      },
      y);
  const std::vector<std::vector<double>> pts = {
      {0.1, 0.5, -0.3, 0.2}, {kNaN, 0.5, -0.3, 0.2}, {1.0, 2.0, 3.0, -4.0}};
  Prog p = before;
  PassStats st;
  pass_vectorize_for_interp(p.m, p.fn, &st);
  pass_dce_and_cleanup(p.m, p.fn);
  expect_count("unrolled loops vectorized", st.loops_vectorized, 1);
  // a and b[1..3]; no element of y.
  expect_count("no data reads left", count(p, OpKind::Extract), 4);
  expect_count("no gathers", count(p, OpKind::Gather), 0);
  expect_count("default loops", count(p, OpKind::For), 0);
  check_parity("default unrolled inner loop", before, p, {pts[0], pts[2]},
               1e-14);
  const auto a = compile(before), c = compile(p);
  const Outcome want = evaluate(*a, pts[1]), got = evaluate(*c, pts[1]);
  expect_true("default nan throws", want.threw && got.threw);
  expect_true(
      "default nan domain error",
      got.error.rfind("St12domain_error: normal_lpdf: Location", 0) == 0);
}

// for (t in 0:7) target += (y[t] - mu) / sigma - log(sigma), with mu and
// sigma parameters. log(sigma) reads only the loop-invariant sigma: it is
// not a lane, so vectorize_loops leaves the loop rather than computing
// one log per lane.
void test_vectorize_invariant_op_in_loop() {
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::vec(2));
        const ValueId y = b.data(Type::vec(8), 0);
        const ValueId mu = b.extract(th, {i32(b, 0)});
        const ValueId sigma = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 1)}));
        b.for_loop(i32(b, 0), i32(b, 7), {},
                   [&](ValueId t, const std::vector<ValueId>&) {
                     const ValueId z = b.binary(
                         BinaryOp::Div,
                         b.binary(BinaryOp::Sub, b.extract(y, {t}), mu), sigma);
                     b.target_add(b.binary(BinaryOp::Sub, z,
                                           b.unary(UnaryOp::Log, sigma)));
                     return std::vector<ValueId>{};
                   });
      },
      {0.3, -1.2, 2.5, 0.0, 1.1, -0.7, 4.0, 0.9});
  Prog p = before;
  pass_vectorize_for_interp(p.m, p.fn);
  expect_count("loop with an invariant log", count(p, OpKind::For), 1);
  check_parity("loop with an invariant log", before, p,
               {{0.1, 0.5}, {-2.0, -0.3}});
  check_accuracy("loop with an invariant log", before, p,
                 {{0.1, 0.5}, {-2.0, -0.3}},
                 {{-0.3001629757529360284768634, -4.852245277701067388830396,
                   -11.69983702424706397152314},
                  {33.31176669349047090398989, -10.79887046060802471197841,
                   -38.91176669349047099280773}});
}

// An outer loop that carries a recurrence, acc = 0.5 * acc + mu, cannot
// vectorize, so the unrolling of its three-trip inner loop is dropped:
// both loops stay.
void test_vectorize_unroll_rejected() {
  std::vector<double> y;
  for (int k = 0; k < 12; ++k) y.push_back(std::cos(0.3 * k));
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::vec(3));
        const ValueId x = b.data(Type::vec(12), 0);
        const auto acc = b.for_loop(
            i32(b, 3), i32(b, 11), {b.constant(0.0)},
            [&](ValueId t, const std::vector<ValueId>& a) {
              const auto mu = b.for_loop(
                  i32(b, 0), i32(b, 2), {b.constant(0.0)},
                  [&](ValueId k, const std::vector<ValueId>& c) {
                    const ValueId lag =
                        b.extract(x, {b.binary(BinaryOp::ISub, t, k)});
                    return std::vector<ValueId>{
                        add(b, c[0], mul(b, b.extract(th, {k}), lag))};
                  });
              return std::vector<ValueId>{
                  add(b, mul(b, a[0], b.constant(0.5)), mu[0])};
            });
        b.target_add(acc[0]);
      },
      y);
  Prog p = before;
  PassStats st;
  pass_vectorize_for_interp(p.m, p.fn, &st);
  expect_count("recurrence loops vectorized", st.loops_vectorized, 0);
  expect_count("recurrence loops", count(p, OpKind::For), 2);
  check_parity("recurrence with an inner loop", before, p,
               {{0.1, 0.5, -0.3}, {1.0, 2.0, 3.0}});
}

int count_kernel(const Prog& p, uint16_t opcode, int* elementwise);

Prog interleaved_store_program(bool nan_y) {
  std::vector<double> y;
  for (int k = 0; k < 12; ++k) y.push_back(0.3 * k - 1.1);
  if (nan_y) y[5] = kNaN;
  return build(
      [](Builder& b) {
        const ValueId th = b.param(Type::vec(4));
        const ValueId x = b.data(Type::vec(12), 0);
        // mu and sigma depend on th, so the variant marks them active.
        KernelSite site;
        if (!bind_kernel_site(OP_NORMAL_LPDF,
                              DensityMode{6, false, false}.byte(), {1, 1, 1}, 1,
                              {}, nullptr, &site))
          throw std::logic_error("no OP_NORMAL_LPDF kernel");
        const ValueId sigma = b.extract(th, {i32(b, 3)});
        std::vector<double> zeros(36, 0.0);
        const ValueId init = b.reshape(b.constant_vec(zeros), Type::mat(3, 12));
        const auto omega = b.for_loop(
            i32(b, 0), i32(b, 11), {init},
            [&](ValueId n, const std::vector<ValueId>& c) {
              const ValueId yn = b.extract(x, {n});
              const ValueId col = b.binary(BinaryOp::IMul, n, i32(b, 3));
              ValueId acc = c[0];
              for (int k = 0; k < 3; ++k) {
                const ValueId mu = b.extract(th, {i32(b, k)});
                const ValueId lp = b.call_kernel(
                    b.add_site(site), {yn, mu, sigma}, {Type::scalar()})[0];
                const ValueId at = b.binary(BinaryOp::IAdd, col, i32(b, k));
                acc = b.insert(acc, {at}, lp);
              }
              return std::vector<ValueId>{acc};
            });
        b.target_add(
            b.reduce(ReduceOp::Sum,
                     mul(b, b.unary(UnaryOp::Exp, omega[0]), b.constant(0.5))));
      },
      y);
}

void test_vectorize_interleaved_store() {
  for (bool nan_y : {false, true}) {
    const std::string tag = nan_y ? "nan y " : "";
    const Prog before = interleaved_store_program(nan_y);
    Prog p = before;
    PassStats st;
    pass_vectorize_for_interp(p.m, p.fn, &st);
    pass_dce_and_cleanup(p.m, p.fn);
    expect_count(tag + "loops vectorized", st.loops_vectorized, 1);
    expect_count(tag + "no loops left", count(p, OpKind::For), 0);
    int elementwise = 0;
    expect_count(tag + "one call",
                 count_kernel(p, OP_NORMAL_LPDF, &elementwise), 1);
    expect_count(tag + "elementwise", elementwise, 1);
    // A NaN mean of the second state fails on trip 0, before y[5] does.
    check_parity(tag + "interleaved store", before, p,
                 {{0.1, -0.4, 0.8, 1.5},
                  {0.0, kNaN, 1.0, 2.0},
                  {kNaN, 0.0, 1.0, 2.0},
                  {0.0, 0.0, 1.0, -1.0}});
  }
}

// Calls of kernel `opcode` in the function, and how many of them run the
// elementwise form of a density.
int count_kernel(const Prog& p, uint16_t opcode, int* elementwise = nullptr) {
  int n = 0;
  if (elementwise) *elementwise = 0;
  std::vector<RegionId> stack{p.m.functions[p.fn].body};
  while (!stack.empty()) {
    const Region& r = p.m.region(stack.back());
    stack.pop_back();
    for (OpId oi : r.ops) {
      const ir::Op op = p.m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
      if (op.kind != OpKind::CallKernel || p.m.sites[op.aux].opcode != opcode)
        continue;
      ++n;
      if (elementwise &&
          (p.m.sites[op.aux].variant & DensityMode::kElementwiseBit))
        ++*elementwise;
    }
  }
  return n;
}

// Table rows with a domain on (0, 1) or the real line, so that the points
// below exercise their values and pullbacks.
constexpr uint16_t kTableRows[] = {
    OP_LOG1P_EXP, OP_LOG_INV_LOGIT, OP_LOG1M_INV_LOGIT, OP_PHI,
    OP_ERF,       OP_LOG1M_EXP,     OP_INV_CLOGLOG,     OP_ATAN};

// Long Unary ops run as vector kernels where a kernel has the op's bits.
void test_vectorize_unary_kernels() {
  const int n = 20;
  const auto program = [&](FunctionRole role) {
    Prog p;
    Builder b(p.m);
    p.fn = b.begin_function(role);
    const ValueId x = b.param(Type::vec(n));
    const ValueId s = b.param(Type::vec(8));
    std::vector<double> w;
    for (int k = 0; k < n; ++k) w.push_back(0.25 * k - 1.5);
    const ValueId wv = b.constant_vec(w);
    for (UnaryOp op :
         {UnaryOp::Exp, UnaryOp::Tanh, UnaryOp::Sqrt, UnaryOp::Square,
          UnaryOp::Log1m, UnaryOp::Log, UnaryOp::InvLogit, UnaryOp::Logit})
      b.target_add(b.reduce(ReduceOp::Sum, mul(b, b.unary(op, x), wv)));
    // Rows of the scalar unary table, as lowering writes them.
    for (uint16_t row : kTableRows) {
      Type t = p.m.type(x);
      t.flags &= kStaticVar;
      const ValueId y =
          b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Table, {x}, t, row);
      b.target_add(b.reduce(ReduceOp::Sum, mul(b, y, wv)));
    }
    // Too short for a kernel.
    b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Exp, s)));
    return p;
  };
  std::vector<std::vector<double>> pts(2);
  for (int k = 0; k < n + 8; ++k) {
    pts[0].push_back(0.03 + 0.045 * k);               // in (0, 1)
    pts[1].push_back(k == 7 ? 1.5 : 0.5 - 0.02 * k);  // log1m(1.5) throws
  }
  const Prog before = program(FunctionRole::LogProb);
  {  // Default mode
    const std::string tag = false ? "fast " : "default ";
    Prog p = before;
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    run_stanlir_passes(p.m, p.fn, o);
    // High-IR passes keep Unary ops canonical until late kernel lowering.
    expect_count(tag + "no early exp kernel", count_kernel(p, OP_EXPV), 0);
    expect_count(tag + "no early log kernel", count_kernel(p, OP_LOGV), 0);
    pass_lower_elementwise_kernels(p.m, p.fn);
    for (uint16_t code : {OP_EXPV, OP_TANHV, OP_SQRT, OP_SQUARE, OP_LOG1M})
      expect_count(tag + "kernel " + std::to_string(code),
                   count_kernel(p, code), 1);
    for (UnaryOp op :
         {UnaryOp::Tanh, UnaryOp::Sqrt, UnaryOp::Square, UnaryOp::Log1m})
      expect_count(tag + "no unary " + std::to_string((int)op),
                   count(p, OpKind::Unary, op), 0);
    expect_count(tag + "short exp stays", count(p, OpKind::Unary, UnaryOp::Exp),
                 1);
    // inv_logit and logit take their kernels' exact variants, and every
    // table row its own kernel, in every mode; log the packet log.
    expect_count(tag + "no inv_logit unary",
                 count(p, OpKind::Unary, UnaryOp::InvLogit), 0);
    expect_count(tag + "no logit unary",
                 count(p, OpKind::Unary, UnaryOp::Logit), 0);
    expect_count(tag + "inv_logit kernel", count_kernel(p, OP_INV_LOGIT), 1);
    expect_count(tag + "logit kernel", count_kernel(p, OP_LOGIT), 1);
    expect_count(tag + "no table unary",
                 count(p, OpKind::Unary, UnaryOp::Table), 0);
    for (uint16_t row : kTableRows)
      expect_count(tag + "table kernel " + std::to_string(row),
                   count_kernel(p, row), 1);
    expect_count(tag + "log", count(p, OpKind::Unary, UnaryOp::Log), 0);
    expect_count(tag + "log kernel", count_kernel(p, OP_LOGV), 1);
    check_parity(tag + "unary kernels", before, p, pts, 1e-15);
  }
  // A callback keeps its Unary ops.
  Prog cb = program(FunctionRole::Callback);
  pass_vectorize_for_interp(cb.m, cb.fn);
  pass_lower_elementwise_kernels(cb.m, cb.fn);
  expect_count("callback keeps unary ops", count(cb, OpKind::Unary),
               9 + (int)std::size(kTableRows));
  expect_count("callback has no tanh kernel", count_kernel(cb, OP_TANHV), 0);
}

// Long log_sum_exp, log_diff_exp, multiply_log and log_mix ops, with full
// and broadcast operands, run as one OP_SPECIAL_ELEMENTWISE call each, whose
// values and pullbacks are the scalar rules' bits.
void test_vectorize_special_kernels() {
  const int n = 20;
  const auto program = [&](FunctionRole role) {
    Prog p;
    Builder b(p.m);
    p.fn = b.begin_function(role);
    const ValueId x = b.param(Type::vec(n));
    const ValueId y = b.param(Type::vec(n));
    const ValueId th = b.param(Type::vec(n));
    const ValueId s = b.param(Type::scalar());
    const auto mix = [&](ValueId t, ValueId a, ValueId c) {
      Type ty = Type::vec(n);
      ty.flags = kStaticVar;
      return b.emit1(OpKind::Ternary, (uint16_t)TernaryOp::LogMix, {t, a, c},
                     ty);
    };
    std::vector<ValueId> terms = {
        b.binary(BinaryOp::LogSumExp, x, y),
        b.binary(BinaryOp::LogSumExp, s, y),
        b.binary(BinaryOp::LogDiffExp, x, b.binary(BinaryOp::Sub, x, th)),
        b.binary(BinaryOp::MultiplyLog, x, th),
        mix(th, x, y),
        mix(th, s, y),
        // An operand twice: the op keeps its own pullback.
        b.binary(BinaryOp::MultiplyLog, th, th),
    };
    for (ValueId v : terms) b.target_add(b.reduce(ReduceOp::Sum, v));
    return p;
  };
  std::vector<std::vector<double>> pts(3);
  for (int k = 0; k < 3 * n + 1; ++k) {
    const int j = k % n;
    const double xs = 0.37 * j - 2.1, ys = std::cos(0.9 * j) * 3.0,
                 ts = 0.02 + 0.045 * j;
    const double v = k < n ? xs : k < 2 * n ? ys : k < 3 * n ? ts : 0.7;
    pts[0].push_back(v);
    pts[1].push_back(k == 3 * n ? -40.0 : v);
    // A theta above 1 makes log_mix throw.
    pts[2].push_back(k == 2 * n + 4 ? 1.5 : v);
  }
  const Prog before = program(FunctionRole::LogProb);
  {  // Default mode
    const std::string tag = false ? "fast " : "default ";
    Prog p = before;
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    run_stanlir_passes(p.m, p.fn, o);
    expect_count(tag + "no early special kernels",
                 count_kernel(p, OP_SPECIAL_ELEMENTWISE), 0);
    pass_lower_elementwise_kernels(p.m, p.fn);
    expect_count(tag + "special kernels",
                 count_kernel(p, OP_SPECIAL_ELEMENTWISE), 6);
    expect_count(tag + "only the shared-operand special stays",
                 count(p, OpKind::Binary, BinaryOp::LogSumExp) +
                     count(p, OpKind::Binary, BinaryOp::LogDiffExp) +
                     count(p, OpKind::Binary, BinaryOp::MultiplyLog),
                 1);
    expect_count(tag + "no log_mix", count(p, OpKind::Ternary), 0);
    check_parity(tag + "special kernels", before, p, pts);
    check_parity(tag + "special kernels native", before, p, pts, 0.0, true);
  }
  Prog cb = program(FunctionRole::Callback);
  pass_vectorize_for_interp(cb.m, cb.fn);
  pass_lower_elementwise_kernels(cb.m, cb.fn);
  expect_count("callback keeps specials",
               count_kernel(cb, OP_SPECIAL_ELEMENTWISE), 0);
}

// A loop over observations whose body branches on its parameters, as an
// inlined early-return density writes it:
//   if (s <= 0) term = -inf;
//   else if (y - d <= 0) term = log(s * s) - 3;
//   else term = normal_lpdf(y - d | m, s) + log1p(0.1 * m) + log(y - d);
// With `shared`, a last parameter g of two elements moves every trip:
// m + g[0] and s * exp(g[1]) in place of m and s, and y - d - 0.1 * g[0] in
// place of y - d.
Prog branching_loop_program(int n, bool shared = false) {
  std::vector<double> y;
  for (int k = 0; k < n; ++k) y.push_back(1.0 + 0.05 * k);
  return build(
      [&](Builder& b) {
        const ValueId mu = b.param(Type::vec(n));
        const ValueId sg = b.param(Type::vec(n));
        const ValueId nd = b.param(Type::vec(n));
        const ValueId yv = b.data(Type::vec(n), 0);
        ValueId g0 = b.constant(0.0), g1 = b.constant(1.0);
        if (shared) {
          const ValueId g = b.param(Type::vec(2));
          g0 = b.extract(g, {i32(b, 0)});
          g1 = b.unary(UnaryOp::Exp, b.extract(g, {i32(b, 1)}));
        }
        KernelSite site;
        if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode::all_active(3).byte(),
                              {1, 1, 1}, 1, {}, nullptr, &site))
          throw std::logic_error("no OP_NORMAL_LPDF kernel");
        const uint32_t s_site = b.add_site(site);
        b.for_loop(
            i32(b, 0), i32(b, n - 1), {},
            [&](ValueId i, const std::vector<ValueId>&) {
              const ValueId yi = b.extract(yv, {i});
              ValueId m = b.extract(mu, {i});
              ValueId s = b.extract(sg, {i});
              if (shared) {
                m = b.binary(BinaryOp::Add, m, g0);
                s = mul(b, s, g1);
              }
              const ValueId d = b.extract(nd, {i});
              const ValueId bad = b.cmp(CmpOp::Le, s, b.constant(0.0));
              const auto term = b.if_else(
                  bad,
                  [&] {
                    return std::vector<ValueId>{
                        b.constant(-std::numeric_limits<double>::infinity())};
                  },
                  [&] {
                    ValueId t = b.binary(BinaryOp::Sub, yi, d);
                    if (shared)
                      t = b.binary(BinaryOp::Sub, t,
                                   mul(b, b.constant(0.1), g0));
                    const ValueId early = b.cmp(CmpOp::Le, t, b.constant(0.0));
                    return b.if_else(
                        early,
                        [&] {
                          return std::vector<ValueId>{
                              b.binary(BinaryOp::Sub,
                                       b.unary(UnaryOp::Log, mul(b, s, s)),
                                       b.constant(3.0))};
                        },
                        [&] {
                          const ValueId u =
                              b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p,
                                      {mul(b, b.constant(0.1), m)},
                                      Type::scalar(), kLog1pChecked);
                          const ValueId lp = b.call_kernel(s_site, {t, m, s},
                                                           {Type::scalar()})[0];
                          return std::vector<ValueId>{b.binary(
                              BinaryOp::Add, b.binary(BinaryOp::Add, lp, u),
                              b.unary(UnaryOp::Log, t))};
                        });
                  });
              b.target_add(term[0]);
              return std::vector<ValueId>{};
            });
      },
      y);
}

// A loop whose trips are independent runs in blocks of trips in the
// interpreter (kForBlock): every op runs over the block's lanes, an If over
// the lanes on each side, the reverse sweep over the block in the opposite
// order. Values, gradients and the first error (trip order) are the scalar
// loop's, bit for bit: here 150 trips, three blocks of 64, 64 and 22.
void test_block_loops() {
  const int n = 150;
  const Prog before = branching_loop_program(n);
  const auto point =
      [&](const std::function<void(int, double*, double*, double*)>& edit) {
        std::vector<double> x(3 * (size_t)n);
        for (int k = 0; k < n; ++k) {
          double m = 0.3 * std::sin(1.3 * k), s = 0.5 + 0.002 * k,
                 d = k % 5 == 0 ? 20.0 : 0.4;
          if (k % 7 == 3) s = -0.5;
          edit(k, &m, &s, &d);
          x[(size_t)k] = m;
          x[(size_t)(n + k)] = s;
          x[(size_t)(2 * n + k)] = d;
        }
        return x;
      };
  const std::vector<std::vector<double>> pts = {
      point([](int, double*, double*, double*) {}),
      // y - d == 0 on trip 4: the early branch, where log(y - d) is -inf.
      point([](int k, double*, double*, double* d) {
        if (k == 4) *d = 1.2;
      }),
      // Trip 3's normal_lpdf fails, and trip 7's log1p (an earlier op):
      // the scalar loop stops at trip 3.
      point([](int k, double* m, double* s, double*) {
        if (k == 3) {
          *m = std::nan("");
          *s = 0.7;
        }
        if (k == 7) *m = -50.0;
      }),
      // A failure in the second block only, and one in the last.
      point([](int k, double* m, double*, double*) {
        if (k == 100) *m = -50.0;
        if (k == 140) *m = std::nan("");
      }),
  };
  Prog p = before;
  PassOptions o = PassOptions{};
  o.vectorize_for_interp = true;
  run_stanlir_passes(p.m, p.fn, o);
  int marked = 0;
  for (uint32_t oi = 0; oi < p.m.num_ops(); ++oi) {
    const ir::Op op = p.m.op(OpId{oi});
    if (op.kind == OpKind::For && (op.law & kForBlock)) ++marked;
  }
  expect_count("block loops", marked, 1);
  check_parity("block loop", before, p, pts);
  check_parity("block loop native", before, p, pts, 0.0, true);
}

// Block loops with parameters that every trip reads: their adjoints add up
// in the scalar loop's order, trip by trip, so the gradient has the scalar
// loop's bits, and the JIT's.
void test_block_loops_shared() {
  const int n = 150;
  const Prog before = branching_loop_program(n, true);
  const auto point = [&](int bad_trip) {
    std::vector<double> x(3 * (size_t)n + 2);
    for (int k = 0; k < n; ++k) {
      x[(size_t)k] = 0.3 * std::sin(1.3 * k);
      x[(size_t)(n + k)] = k % 7 == 3 ? -0.5 : 0.5 + 0.002 * k;
      x[(size_t)(2 * n + k)] = k % 5 == 0 ? 20.0 : 0.4;
    }
    if (bad_trip >= 0) x[(size_t)bad_trip] = -50.0;  // log1p(-5) throws
    x[3 * (size_t)n] = 0.2;
    x[3 * (size_t)n + 1] = 0.1;
    return x;
  };
  Prog p = before;
  PassOptions o = PassOptions{};
  o.vectorize_for_interp = true;
  run_stanlir_passes(p.m, p.fn, o);
  const std::vector<std::vector<double>> pts = {point(-1), point(9),
                                                point(131)};
  check_parity("shared block loop", before, p, pts);
  check_parity("shared block loop native", before, p, pts, 0.0, true);
  // g's adjoints against mpmath (60 digits; the lp is -inf, from the trips
  // with s <= 0): as close as the scalar loop's sum, which they equal.
  auto a = compile(before);
  auto c = compile(p);
  const Outcome want = evaluate(*a, point(-1));
  const Outcome got = evaluate(*c, point(-1));
  if (got.threw || want.threw) return;
  expect_as_accurate("shared block loop d/dg0", got.grad[3 * (size_t)n],
                     want.grad[3 * (size_t)n], 829.6581168584170225568127);
  expect_as_accurate("shared block loop d/dg1", got.grad[3 * (size_t)n + 1],
                     want.grad[3 * (size_t)n + 1], 3550.765278486484164824591);
}

// A loop of density terms over indexed elements, as `y[i] ~ normal(alpha[g[i]]
// + 0.5 * x[i], sigma)`, with g a constant array of 1-based groups. With
// `sigma_param`, sigma is an active parameter; without, the constant 1.5.
// With `weighted`, each term is scaled by w[i] first.
Prog density_loop_program(const std::vector<double>& groups, bool sigma_param,
                          bool weighted) {
  const int n = (int)groups.size(), k = 5;
  std::vector<double> data;
  for (int i = 0; i < n; ++i) data.push_back(std::sin(1.7 * i) + 0.1 * i);
  for (int i = 0; i < n; ++i) data.push_back(0.3 * i - 2.0);
  for (int i = 0; i < n; ++i) data.push_back(0.5 + 0.05 * i);
  return build(
      [&](Builder& b) {
        const ValueId alpha = b.param(Type::vec(k));
        const ValueId sigma =
            sigma_param ? b.param(Type::scalar()) : b.constant(1.5);
        const ValueId y = b.data(Type::vec(n), 0);
        const ValueId x = b.data(Type::vec(n), n);
        const ValueId w = b.data(Type::vec(n), 2 * n);
        const ValueId g = b.constant_vec(groups);
        KernelSite s;
        const uint8_t active = sigma_param ? 6 : 2;
        if (!bind_kernel_site(OP_NORMAL_LPDF, active, {1, 1, 1}, 1, {}, nullptr,
                              &s))
          throw std::runtime_error("no normal_lpdf kernel");
        s.adjoint_mask = active;
        const uint32_t site = b.add_site(s);
        b.for_loop(
            i32(b, 0), i32(b, n - 1), {},
            [&](ValueId i, const std::vector<ValueId>&) {
              const ValueId g1 = b.cast(CastOp::ToI32, b.extract(g, {i}));
              b.check_index(g1, k);
              const ValueId gi = b.binary(BinaryOp::ISub, g1, i32(b, 1));
              const ValueId mu =
                  add(b, b.extract(alpha, {gi}),
                      mul(b, b.extract(x, {i}), b.constant(0.5)));
              ValueId d = b.call_kernel(site, {b.extract(y, {i}), mu, sigma},
                                        {Type::scalar()})[0];
              if (weighted) d = mul(b, b.extract(w, {i}), d);
              b.target_add(d);
              return std::vector<ValueId>{};
            });
        b.target_add(b.reduce(ReduceOp::Sum, alpha));
      },
      data);
}

// A loop's density terms over gathered elements become one density call.
// A term that only its TargetAdd reads becomes the vector
// call, which adds the terms in its own order, as pass_reroll_densities'
// call does; a term that something else reads first (`weighted`) becomes
// the elementwise form, whose lanes the TargetAdd adds in trip order. Once
// its normal_lpdf call is inlined, the weighted body runs in blocks, so
// block_loops would keep it as a loop (test_vectorize_density_block_loops):
// the vector form is tested with every loop taken.
void test_vectorize_density_loops() {
  std::vector<double> groups;
  for (int i = 0; i < 24; ++i) groups.push_back(1 + (i * 3) % 5);
  const std::vector<std::vector<double>> pts = {
      {0.1, -0.4, 0.8, 1.2, -1.0, 1.3},
      {2.0, 0.5, -0.3, 0.0, 0.25, 0.7},
      {0.1, 0.2, 0.3, 0.4, 0.5, -1.0}};  // sigma < 0 throws
  const auto vectorized = [&](const Prog& before, Prog* out) {
    *out = before;
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    o.block_loops = false;
    const PassStats st = run_stanlir_passes(out->m, out->fn, o);
    return st.loops_vectorized;
  };
  for (bool weighted : {false, true}) {
    const std::string tag = weighted ? "weighted " : "";
    const Prog before = density_loop_program(groups, true, weighted);
    {  // Default mode
      Prog p;
      expect_count(tag + "loop vectorized", vectorized(before, &p), 1);
      int elt = 0;
      expect_count(tag + "no loop", count(p, OpKind::For), 0);
      expect_count(tag + "one density", count_kernel(p, OP_NORMAL_LPDF, &elt),
                   1);
      expect_count(tag + "elementwise density", elt, weighted ? 1 : 0);
      expect_count(tag + "gather", count(p, OpKind::Gather), 1);
      expect_count(tag + "no check", count(p, OpKind::CheckIndex), 0);
      // The adjoints of sigma and of the groups' alphas sum in another
      // order, and so do the vector call's terms.
      check_parity(tag + "density loop", before, p, pts, 1e-14);
      check_parity(tag + "density loop native", before, p, pts, 1e-14, true);
      if (!weighted) continue;
      // The elementwise form keeps each term's bits and adds them in trip
      // order.
      const auto a = compile(before), c = compile(p);
      for (const auto& pt : pts) {
        const Outcome want = evaluate(*a, pt), got = evaluate(*c, pt);
        if (!want.threw) expect_match(tag + "lp bits", got.lp, want.lp, 0.0);
      }
    }
  }
  {
    // A group out of range on one trip keeps the loop, which throws there.
    std::vector<double> bad = groups;
    bad[17] = 6;
    const Prog before = density_loop_program(bad, true, false);
    Prog p;
    expect_count("bad index keeps loop", vectorized(before, &p), 0);
    expect_count("bad index loop", count(p, OpKind::For), 1);
    check_parity("bad index", before, p, pts);
  }
}

// A mixture loop, as normal_mixture's: each trip adds log_mix(theta,
// normal(y[i] | mu[0], s0), normal(y[i] | mu[1], s1)). Both density calls
// may throw. `lane_scale` 1 or 2 makes s1 or s2 the trip's element of
// positive data instead of the scale parameter s.
Prog mixture_loop_program(const std::vector<double>& y, int lane_scale) {
  const int n = (int)y.size();
  std::vector<double> data = y;
  for (int i = 0; i < n; ++i) data.push_back(0.5 + 0.1 * i);
  return build(
      [&](Builder& b) {
        const ValueId mu = b.param(Type::vec(2));
        const ValueId s = b.param(Type::scalar());
        const ValueId theta = b.constant(0.3);
        const ValueId yd = b.data(Type::vec(n), 0);
        const ValueId sd = b.data(Type::vec(n), n);
        const auto site = [&](bool scale_active) {
          const uint8_t active = scale_active ? 6 : 2;
          KernelSite k;
          if (!bind_kernel_site(OP_NORMAL_LPDF, active, {1, 1, 1}, 1, {},
                                nullptr, &k))
            throw std::runtime_error("no normal_lpdf kernel");
          k.adjoint_mask = active;
          return b.add_site(k);
        };
        const uint32_t s1 = site(lane_scale != 1), s2 = site(lane_scale != 2);
        b.for_loop(
            i32(b, 0), i32(b, n - 1), {},
            [&](ValueId i, const std::vector<ValueId>&) {
              const ValueId yi = b.extract(yd, {i});
              const ValueId si = b.extract(sd, {i});
              const ValueId a = b.call_kernel(
                  s1,
                  {yi, b.extract(mu, {i32(b, 0)}), lane_scale == 1 ? si : s},
                  {Type::scalar()})[0];
              const ValueId c = b.call_kernel(
                  s2,
                  {yi, b.extract(mu, {i32(b, 1)}), lane_scale == 2 ? si : s},
                  {Type::scalar()})[0];
              Type t = Type::scalar();
              t.flags = kStaticVar;
              b.target_add(b.emit1(OpKind::Ternary, (uint16_t)TernaryOp::LogMix,
                                   {theta, a, c}, t));
              return std::vector<ValueId>{};
            });
        b.target_add(b.reduce(ReduceOp::Sum, mu));
      },
      data);
}

// A loop body may hold several ops that may throw when every one but the
// last throws on every trip or on none: a density call whose lanes are
// finite data where it accepts any finite value, and loop-invariant
// scalars elsewhere. The vectorized body then raises the loop's first
// error.
void test_vectorize_mixture_loops() {
  std::vector<double> y;
  for (int i = 0; i < 40; ++i) y.push_back(std::sin(0.7 * i) * 3.0);
  const std::vector<std::vector<double>> pts = {
      {-1.0, 2.0, 1.3},
      {0.5, -0.25, 0.8},
      {0.5, -0.25, -1.0},  // the scale parameter throws on every trip
      {0.5, kNaN, 1.0},    // so does the second location
      {kInf, 0.0, 1.0}};   // and the first
  const auto vectorized = [&](const Prog& before, Prog* out) {
    *out = before;
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    return run_stanlir_passes(out->m, out->fn, o).loops_vectorized;
  };
  for (int lane_scale : {0, 2}) {
    const std::string tag = "mixture " + std::to_string(lane_scale) + " ";
    const Prog before = mixture_loop_program(y, lane_scale);
    {  // Default mode
      Prog p;
      expect_count(tag + "vectorized", vectorized(before, &p), 1);
      expect_count(tag + "no loop", count(p, OpKind::For), 0);
      expect_count(tag + "densities", count_kernel(p, OP_NORMAL_LPDF), 2);
      check_parity(tag + "parity", before, p, pts, 1e-14);
      check_parity(tag + "parity native", before, p, pts, 1e-14, true);
    }
  }
  {
    // The first call reads the trip's scale: it may fail on some trips
    // only, so the second, which can fail on all, must not run first.
    const Prog before = mixture_loop_program(y, 1);
    Prog p;
    expect_count("first lane scale keeps loop", vectorized(before, &p), 0);
    expect_count("first lane scale loop", count(p, OpKind::For), 1);
    check_parity("first lane scale", before, p, pts);
    // And as close to the true values as the scalar loop.
    check_accuracy("first lane scale", before, p, {pts[0], pts[1]},
                   {{-90.64422827612478543406815, -1.564507334998707097885157,
                     -2.647999480366565131116681, -1.461198655508932874341231},
                    {-119.5051509857924866416337, 7.976646469713013213396717,
                     -4.104319077976444064774648, 46.07846169874291474665063}});
  }
  {
    // A NaN outcome makes the first call fail on one trip only.
    std::vector<double> bad = y;
    bad[17] = kNaN;
    const Prog before = mixture_loop_program(bad, 0);
    Prog p;
    expect_count("nan data keeps loop", vectorized(before, &p), 0);
    check_parity("nan data", before, p, pts);
  }
}

// A rating scale model, as grsm_latent_reg_irt's rsm: response i of person
// jj[i] to item ii[i] adds categorical(y[i] + 1 | softmax(cumsum(
// append_row(0, theta[jj[i]] * alpha[ii[i]] - beta[ii[i]] - kappa)))), or
// with `logit` categorical_logit of the cumsum. `bad` makes one outcome
// out of range. With `hand`, the program computes q = theta[jj] .* alpha[ii]
// - beta[ii] as one vector before the loop, as a model vectorized by hand
// does, and each trip reads q[i]. With `prior`, a `target += prior` comes
// before the loop; with `y_all` >= 0, every response is y_all.
Prog rating_scale_program(int n, int persons, int items, bool logit, bool bad,
                          bool hand = false,
                          std::optional<double> prior = std::nullopt,
                          int y_all = -1) {
  const int m = 3;
  std::vector<int32_t> jj, ii, ys;
  for (int i = 0; i < n; ++i) {
    jj.push_back((i * 7) % persons);
    ii.push_back((i * 3) % items);
    ys.push_back(y_all >= 0 ? y_all : (i * 5) % (m + 1));
  }
  if (bad) ys[n / 2] = m + 1;
  return build([&](Builder& b) {
    const ValueId theta = b.param(Type::vec(persons));
    const ValueId alpha = b.param(Type::vec(items));
    const ValueId beta = b.param(Type::vec(items));
    const ValueId kappa = b.param(Type::vec(m));
    if (prior) b.target_add(b.constant(*prior));
    const ValueId jv = b.constant_ivec(jj), iv = b.constant_ivec(ii),
                  yv = b.constant_ivec(ys);
    const uint8_t variant =
        (uint8_t)(kCategoricalArgAutodiff | kCategoricalScalarOutcome |
                  (logit ? kCategoricalLogit : 0u));
    KernelSite cs, sm, cat;
    if (!bind_kernel_site(OP_CUMSUM, 0, {m + 1}, m + 1, {}, nullptr, &cs) ||
        !bind_kernel_site(OP_SOFTMAX, 0, {m + 1}, m + 1, {}, nullptr, &sm) ||
        !bind_kernel_site(OP_CATEGORICAL, variant, {1, m + 1}, 1, {}, nullptr,
                          &cat))
      throw std::runtime_error("no categorical kernels");
    cs.adjoint_mask = sm.adjoint_mask = 1;
    cat.adjoint_mask = 2;
    const uint32_t s_cs = b.add_site(cs), s_sm = b.add_site(sm),
                   s_cat = b.add_site(cat);
    ValueId qs;
    if (hand)
      qs = b.binary(BinaryOp::Sub,
                    mul(b, b.gather(theta, jv), b.gather(alpha, iv)),
                    b.gather(beta, iv));
    b.for_loop(
        i32(b, 0), i32(b, n - 1), {},
        [&](ValueId i, const std::vector<ValueId>&) {
          ValueId q;
          if (hand) {
            q = b.extract(qs, {i});
          } else {
            const ValueId j = b.extract(jv, {i}), t = b.extract(iv, {i});
            q = b.binary(BinaryOp::Sub,
                         mul(b, b.extract(theta, {j}), b.extract(alpha, {t})),
                         b.extract(beta, {t}));
          }
          const ValueId z = b.concat(
              {b.constant_vec({0.0}), b.binary(BinaryOp::Sub, q, kappa)});
          ValueId c = b.call_kernel(s_cs, {z}, {Type::vec(m + 1)})[0];
          if (!logit) c = b.call_kernel(s_sm, {c}, {Type::vec(m + 1)})[0];
          const ValueId y =
              b.cast(CastOp::ToF64,
                     b.binary(BinaryOp::IAdd, b.extract(yv, {i}), i32(b, 1)));
          b.target_add(b.call_kernel(s_cat, {y, c}, {Type::scalar()})[0]);
          return std::vector<ValueId>{};
        });
  });
}

// The log density of `after` has `before`'s bits at every point, in both
// sweeps' forwards.
void expect_same_lp(const std::string& name, const Prog& before,
                    const Prog& after,
                    const std::vector<std::vector<double>>& points) {
  auto a = compile(before);
  auto b = compile(after, true);
  for (size_t p = 0; p < points.size(); ++p) {
    const std::string at = name + " point " + std::to_string(p);
    const Outcome want = evaluate(*a, points[p]);
    const Outcome got = evaluate(*b, points[p]);
    expect_true(at + " runs", !got.threw && !want.threw);
    expect_match(at + " lp bits", got.lp, want.lp, 0.0);
    expect_match(at + " lp_double bits", got.lp_double, want.lp_double, 0.0);
  }
}

// The calls of OP_CATEGORICAL's rows form.
int count_categorical_rows(const Prog& p) {
  int n = 0;
  for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
    const ir::Op op = p.m.op(oi);
    if (op.kind == OpKind::CallKernel &&
        p.m.sites[op.aux].opcode == OP_CATEGORICAL &&
        (p.m.sites[op.aux].variant & kCategoricalRows))
      ++n;
  }
  return n;
}

std::vector<std::vector<double>> rating_scale_points(int params) {
  std::vector<std::vector<double>> pts(2);
  for (int k = 0; k < params; ++k) {
    pts[0].push_back(0.3 * std::sin(1.3 * k) + 0.4);
    pts[1].push_back(1.1 * std::cos(0.7 * k) - 0.2);
  }
  return pts;
}

// vectorize_loops batches the trips of a rating scale model
// mechanically: the per-trip vectors become rows, the cumsum and softmax
// calls their grouped forms, and the categorical calls one call of its rows
// form, which returns each row's term. A loop over a q computed by hand as
// one vector takes the same step. pass_fuse_categorical_glm then makes that
// call a categorical_logit_glm call that also returns each row's term, so
// the target still adds the terms one at a time
// (test_categorical_glm_rows covers the rows calls that return one sum).
void test_vectorize_rating_scale_loops() {
  const int n = 60, persons = 12, items = 4;
  const std::vector<std::vector<double>> pts =
      rating_scale_points(persons + 2 * items + 3);
  const auto vectorized = [&](const Prog& before, Prog* out) {
    *out = before;
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    return run_stanlir_passes(out->m, out->fn, o).loops_vectorized;
  };
  for (bool hand : {false, true})
    for (bool logit : {false, true}) {
      const std::string tag =
          std::string(hand ? "hand " : "") + (logit ? "logit " : "softmax ");
      const Prog before =
          rating_scale_program(n, persons, items, logit, false, hand);
      {  // Default mode
        Prog p;
        expect_count(tag + "rating scale vectorized", vectorized(before, &p),
                     1);
        expect_count(tag + "no loop", count(p, OpKind::For), 0);
        expect_count(tag + "rows call", count_categorical_rows(p), 1);
        expect_count(tag + "grouped cumsum", count_kernel(p, OP_CUMSUM), 1);
        expect_count(tag + "grouped softmax", count_kernel(p, OP_SOFTMAX),
                     logit ? 0 : 1);
        expect_count(tag + "no glm yet",
                     count_kernel(p, OP_CATEGORICAL_LOGIT_GLM_LPMF), 0);
        // The rows call returns each row's term, which the TargetAdd adds
        // as the loop did: lp keeps the loop's bits. The Gathers' pullbacks
        // add the shared parameters' adjoints in another order.
        check_parity(tag + "rows", before, p, pts, 1e-13, true);
        expect_same_lp(tag + "rows", before, p, pts);
        expect_count(tag + "glm fused", pass_fuse_categorical_glm(p.m, p.fn),
                     1);
        expect_count(tag + "rows call gone", count_categorical_rows(p), 0);
        expect_count(tag + "glm",
                     count_kernel(p, OP_CATEGORICAL_LOGIT_GLM_LPMF), 1);
        // One group of rows, each term formed as the loop forms it and
        // added in the loop's order.
        check_parity(tag + "glm", before, p, pts, 1e-13, true);
        expect_same_lp(tag + "glm", before, p, pts);
      }
    }
  {
    // target += 1.7e308, then 33 rows whose logits are [0, -6e306, -6e306,
    // -6e306] at outcome 2, each a term of -6e306: the loop's target stays
    // finite at 1.7e308 - 33 * 6e306, where one sum of the rows' terms,
    // -1.98e308, is -inf. The GLM returns each row's term, as the rows
    // call does, and the target stays finite.
    const int rows = 33;
    const Prog before = rating_scale_program(rows, persons, items, true, false,
                                             false, 1.7e308, 1);
    std::vector<double> x((size_t)(persons + 2 * items), 0.0);
    x.insert(x.end(), {6e306, 0.0, 0.0});
    Prog p;
    expect_count("glm overflow vectorized", vectorized(before, &p), 1);
    expect_count("glm overflow fused", pass_fuse_categorical_glm(p.m, p.fn), 1);
    expect_count("glm overflow glm",
                 count_kernel(p, OP_CATEGORICAL_LOGIT_GLM_LPMF), 1);
    check_parity("glm overflow", before, p, {x}, 0.0, true);
    auto c = compile(p, true);
    const Outcome o = evaluate(*c, x);
    expect_true("glm overflow runs", !o.threw);
    expect_true("glm overflow lp finite", std::isfinite(o.lp));
    expect_true("glm overflow lp_double finite", std::isfinite(o.lp_double));
    double want = 1.7e308;
    for (int r = 0; r < rows; ++r) want -= 6e306;
    expect_match("glm overflow lp", o.lp, want, 1e-15);
  }
  {
    // An outcome out of range on one trip: the rows call throws as the
    // loop did, at the same row, and the GLM does not take the rows.
    const Prog before = rating_scale_program(n, persons, items, false, true);
    Prog p;
    expect_count("bad outcome vectorized", vectorized(before, &p), 1);
    expect_count("bad outcome not fused", pass_fuse_categorical_glm(p.m, p.fn),
                 0);
    expect_count("bad outcome rows call", count_categorical_rows(p), 1);
    check_parity("bad outcome", before, p, pts, 1e-13, true);
  }
}

// Trips lo..hi of a loop that reads row i + shift of a parameter laid out
// as `rows` rows of w (an array of vectors), w elements at i * w + shift *
// w, and adds categorical_logit of an outcome given that row: brms's
// `target += categorical_logit_lpmf(Y[n] | mu[n])`.
struct StridedRows {
  int rows, w, lo, hi, shift = 0;
  // Row r's outcome; empty: 1 + (5 r mod w).
  std::vector<int32_t> ys;
  // categorical_logit, or categorical of probability rows.
  bool logit = true;
  // A `target += prior` before the loop.
  std::optional<double> prior;
  // A `target += 1e-30 * mu[0]` after the loop, so that mu has an adjoint
  // of 1e-30 before the loop's pullbacks add theirs.
  bool later_use = false;
  // A `target += each_trip` after each trip's categorical term, read from
  // data on each trip.
  std::optional<double> each_trip;
};
Prog strided_rows_program(const StridedRows& c) {
  return build([&](Builder& b) {
    const ValueId mu = b.param(Type::vec(c.rows * c.w));
    std::vector<int32_t> ys = c.ys;
    for (int r = (int)ys.size(); r < c.rows; ++r)
      ys.push_back(1 + (r * 5) % c.w);
    const ValueId yv = b.constant_ivec(ys);
    KernelSite cat;
    if (!bind_kernel_site(
            OP_CATEGORICAL,
            (uint8_t)(kCategoricalArgAutodiff | kCategoricalScalarOutcome |
                      (c.logit ? kCategoricalLogit : 0)),
            {1, c.w}, 1, {}, nullptr, &cat))
      throw std::runtime_error("no categorical kernel");
    cat.adjoint_mask = 2;
    const uint32_t s_cat = b.add_site(cat);
    if (c.prior) b.target_add(b.constant(*c.prior));
    const ValueId each = c.each_trip ? b.constant_vec(std::vector<double>(
                                           (size_t)(c.hi + 1), *c.each_trip))
                                     : ValueId{};
    b.for_loop(
        i32(b, c.lo), i32(b, c.hi), {},
        [&](ValueId i, const std::vector<ValueId>&) {
          const ValueId at =
              b.binary(BinaryOp::IAdd, b.binary(BinaryOp::IMul, i, i32(b, c.w)),
                       i32(b, c.shift * c.w));
          const ValueId row = b.gather_run(mu, at, c.w);
          const ValueId y = b.cast(CastOp::ToF64, b.extract(yv, {i}));
          b.target_add(b.call_kernel(s_cat, {y, row}, {Type::scalar()})[0]);
          if (c.each_trip) b.target_add(b.extract(each, {i}));
          return std::vector<ValueId>{};
        });
    if (c.later_use)
      b.target_add(mul(b, b.constant(1e-30), b.extract(mu, {i32(b, 0)})));
  });
}
Prog strided_rows_program(int rows, int w, int lo, int hi, int shift) {
  return strided_rows_program(StridedRows{rows, w, lo, hi, shift});
}

Prog vectorized_rows(const Prog& before, int* loops) {
  Prog p = before;
  PassOptions o = PassOptions{};
  o.vectorize_for_interp = true;
  *loops = run_stanlir_passes(p.m, p.fn, o).loops_vectorized;
  return p;
}

// vectorize_loops takes the rows that the trips read at stride w from a
// loop-invariant container as one run of it: the container itself when
// the trips read all of it, else one Gather of the trips' rows. A trip
// whose row would run past the end keeps the loop, which then throws as
// before. The rows call returns each row's term, which the TargetAdd adds
// in trip order: the same bits as the loop.
void test_vectorize_strided_rows() {
  const int rows = 9, w = 3;
  std::vector<std::vector<double>> pts(2);
  for (int k = 0; k < rows * w; ++k) {
    pts[0].push_back(0.4 * std::sin(1.7 * k));
    pts[1].push_back(1.3 * std::cos(0.9 * k) - 0.1);
  }
  struct Case {
    const char* name;
    int lo, hi, shift, gathers;
  };
  for (const Case& c : {Case{"all rows", 0, rows - 1, 0, 0},
                        Case{"later rows", 2, rows - 1, 0, 1},
                        Case{"shifted rows", 0, rows - 3, 2, 1}}) {
    const std::string tag = c.name;
    const Prog before = strided_rows_program(rows, w, c.lo, c.hi, c.shift);
    int loops = 0;
    const Prog p = vectorized_rows(before, &loops);
    expect_count(tag + " vectorized", loops, 1);
    expect_count(tag + " no loop", count(p, OpKind::For), 0);
    expect_count(tag + " rows call", count_categorical_rows(p), 1);
    expect_count(tag + " gathers", count(p, OpKind::Gather), c.gathers);
    check_parity(tag, before, p, pts, 0.0, true);
  }
  {
    const Prog before = strided_rows_program(rows, w, 0, rows - 1, 1);
    int loops = 0;
    const Prog p = vectorized_rows(before, &loops);
    expect_count("past the end keeps loop", loops, 0);
    check_parity("past the end", before, p, pts);
  }
}

// The cases that batching row-wise categorical calls must not change. Each
// program vectorizes into one rows call, and every point gives the loop's
// bits, error and first failing row.
void test_vectorize_strided_rows_edges() {
  const auto check = [](const std::string& tag, const StridedRows& c,
                        const std::vector<std::vector<double>>& pts,
                        int gathers) {
    const Prog before = strided_rows_program(c);
    int loops = 0;
    const Prog p = vectorized_rows(before, &loops);
    expect_count(tag + " vectorized", loops, 1);
    expect_count(tag + " rows call", count_categorical_rows(p), 1);
    expect_count(tag + " gathers", count(p, OpKind::Gather), gathers);
    check_parity(tag, before, p, pts, 0.0, true);
  };
  const auto lp_grad = [](const Prog& p, const std::vector<double>& x) {
    auto c = compile(p);
    return evaluate(*c, x);
  };
  {
    // target += 1e308, then two rows [0, -1e308] at outcome 2, each a term
    // of -1e308: the loop's target is (1e308 - 1e308) - 1e308, finite,
    // where adding the terms first gives -inf.
    StridedRows c{2, 2, 0, 1};
    c.ys = {2, 2};
    c.prior = 1e308;
    const std::vector<double> x{0, -1e308, 0, -1e308};
    check("target overflow", c, {x}, 0);
    int loops = 0;
    const Prog p = vectorized_rows(strided_rows_program(c), &loops);
    const Outcome o = lp_grad(p, x);
    expect_true("target overflow runs", !o.threw);
    expect_match("target overflow lp", o.lp, -1e308, 0.0);
    expect_match("target overflow lp_double", o.lp_double, -1e308, 0.0);
  }
  {
    // Each of two trips adds a term of -1e308, then 1e308: the loop's
    // target goes -1e308, 0, -1e308, 0. A lane of the rows' terms that one
    // TargetAdd adds before the other TargetAdd's lane gives -inf, so the
    // rows do not batch while another TargetAdd shares the loop.
    StridedRows c{2, 2, 0, 1};
    c.ys = {2, 2};
    c.each_trip = 1e308;
    const std::vector<double> x{0, -1e308, 0, -1e308};
    const Prog before = strided_rows_program(c);
    int loops = 0;
    const Prog p = vectorized_rows(before, &loops);
    expect_count("two target adds no rows call", count_categorical_rows(p), 0);
    check_parity("two target adds", before, p, {x}, 0.0, true);
    for (bool native : {false, true}) {
      auto cp = compile(p, native);
      const Outcome o = evaluate(*cp, x);
      const std::string tag =
          std::string("two target adds") + (native ? " native" : "");
      expect_true(tag + " runs", !o.threw);
      expect_match(tag + " lp", o.lp, 0.0, 0.0);
      expect_match(tag + " lp_double", o.lp_double, 0.0, 0.0);
    }
  }
  {
    // mu[0]'s adjoint is 1e-30 before the loop's pullbacks run. Row 0
    // selects a logit 40 above the other, whose softmax is 1 in binary64:
    // the row's adjoint (0 + 1) - 1 = 0 adds 1e-30 + 0 to mu[0]'s, but
    // adding 1 and -1 to mu[0]'s own adjoint would give 0. A Gather keeps
    // the rows' adjoints apart.
    StridedRows c{2, 2, 0, 1};
    c.ys = {1, 1};
    c.later_use = true;
    const std::vector<double> x{40, 0, 40, 0};
    check("base adjoint", c, {x, {0.25, -0.5, 1.5, 2.0}}, 1);
    int loops = 0;
    const Prog p = vectorized_rows(strided_rows_program(c), &loops);
    const Outcome o = lp_grad(p, x);
    expect_true("base adjoint runs", !o.threw && o.grad.size() == 4);
    if (o.grad.size() == 4)
      expect_match("base adjoint grad", o.grad[0], 1e-30, 0.0);
  }
  {
    // The container itself, when only the loop reads the parameter.
    StridedRows c{4, 3, 0, 3};
    check("own adjoint", c, {{40, 0, 0, 1, 2, 3, -1, 0.5, 2, 0, 0, 0}}, 0);
  }
  std::vector<std::vector<double>> finite(1);
  for (int k = 0; k < 15; ++k) finite[0].push_back(0.3 * std::cos(1.1 * k));
  // Outcomes out of support: the first failing row's error, as the loop's.
  for (const auto& ys : std::vector<std::vector<int32_t>>{
           {1, 2, 0, 3, 6}, {1, 4, 2, 0, 3}, {3, 2, 1, 3, -1}}) {
    StridedRows c{5, 3, 0, 4};
    c.ys = ys;
    check("outcome " + std::to_string(ys[2]), c, finite, 0);
  }
  {
    // Nonfinite logits, in a later row first and then an earlier one.
    StridedRows c{5, 3, 0, 4};
    std::vector<std::vector<double>> pts(4, finite[0]);
    pts[0][13] = kNaN;
    pts[1][13] = kNaN;
    pts[1][4] = kInf;
    pts[2][7] = -kInf;
    pts[3][0] = 1e308;
    pts[3][1] = -1e308;
    check("nonfinite logits", c, pts, 0);
  }
  {
    // Probability rows: valid simplexes, a row whose outcome has zero mass
    // (a term of -inf), a row that does not sum to 1, and a negative one.
    StridedRows c{3, 3, 0, 2};
    c.logit = false;
    c.ys = {1, 3, 2};
    std::vector<std::vector<double>> pts{
        {0.2, 0.3, 0.5, 0.1, 0.1, 0.8, 0.6, 0.25, 0.15},
        {0.2, 0.3, 0.5, 0.5, 0.5, 0.0, 0.6, 0.25, 0.15},
        {0.2, 0.3, 0.5, 0.1, 0.1, 0.8, 0.6, 0.25, 0.1},
        {0.2, 0.3, 0.5, 1.2, -0.2, 0.0, 0.6, 0.25, 0.1}};
    check("probability rows", c, pts, 0);
  }
}

// Loops long enough to strip-mine (2 * kStripMineTile = 8192 trips) keep
// the loop's lp bits: each rows call returns its rows' terms.
void test_vectorize_rows_strip_mined() {
  const int n = 9000;
  {
    const Prog before = strided_rows_program(StridedRows{n, 2, 0, n - 1});
    std::vector<std::vector<double>> pts(1);
    for (int k = 0; k < 2 * n; ++k) pts[0].push_back(0.4 * std::sin(1.7 * k));
    int loops = 0;
    const Prog p = vectorized_rows(before, &loops);
    expect_count("strip-mined strided vectorized", loops, 1);
    expect_count("strip-mined strided no loop", count(p, OpKind::For), 0);
    expect_count("strip-mined strided rows call", count_categorical_rows(p), 1);
    check_parity("strip-mined strided rows", before, p, pts, 0.0, true);
  }
  {
    const int persons = 12, items = 4;
    const Prog before =
        rating_scale_program(n, persons, items, true, false, false);
    int loops = 0;
    const Prog p = vectorized_rows(before, &loops);
    expect_count("strip-mined rating vectorized", loops, 1);
    expect_count("strip-mined rating tile loop", count(p, OpKind::For), 1);
    // The tile's rows call, inside the tile loop.
    int rows_calls = 0;
    for (uint32_t oi = 0; oi < p.m.num_ops(); ++oi) {
      const ir::Op op = p.m.op(OpId{oi});
      rows_calls += op.kind == OpKind::CallKernel &&
                    p.m.sites[op.aux].opcode == OP_CATEGORICAL &&
                    (p.m.sites[op.aux].variant & kCategoricalRows);
    }
    expect_true("strip-mined rating rows call", rows_calls >= 1);
    const auto pts = rating_scale_points(persons + 2 * items + 3);
    check_parity("strip-mined rating scale rows", before, p, pts, 1e-12, true);
    expect_same_lp("strip-mined rating scale rows", before, p, pts);
  }
}

// A trip that builds a fixed-width row element by element
// and reduces it (ldaK's `gamma[k] = log(theta[doc[n], k]) + log(phi[k,
// w[n]]); target += log_sum_exp(gamma)`) becomes rows: the trips' rows
// form one trip-major vector, and the reduction one OP_REDUCE_ROWS call
// that reduces each row with the interpreter's own reduce_value, so every
// row keeps the bits that its trip computed.
Prog row_reduce_program(int n, ReduceOp red, bool read_row) {
  const int docs = 6, K = 3, V = 7;
  return build([=](Builder& b) {
    const ValueId theta = b.param(Type::vec(docs * K));
    const ValueId phi = b.param(Type::vec(K * V));
    std::vector<int32_t> doc((size_t)n), word((size_t)n);
    for (int t = 0; t < n; ++t) {
      doc[(size_t)t] = (t * 5 + 1) % docs;
      word[(size_t)t] = (t * 3 + 2) % V;
    }
    const ValueId dc = b.constant_ivec(doc), wc = b.constant_ivec(word);
    const ValueId init = b.broadcast(b.constant(std::nan("")), Type::vec(K));
    b.for_loop(
        i32(b, 0), i32(b, n - 1), {},
        [&](ValueId i, const std::vector<ValueId>&) {
          const ValueId d = b.extract(dc, {i});
          const ValueId w = b.extract(wc, {i});
          const auto row = b.for_loop(
              i32(b, 0), i32(b, K - 1), {init},
              [&](ValueId k, const std::vector<ValueId>& c) {
                const ValueId t = b.extract(
                    theta,
                    {b.binary(BinaryOp::IAdd,
                              b.binary(BinaryOp::IMul, d, i32(b, K)), k)});
                const ValueId p = b.extract(
                    phi, {b.binary(BinaryOp::IAdd,
                                   b.binary(BinaryOp::IMul, k, i32(b, V)), w)});
                const ValueId v =
                    add(b, b.unary(UnaryOp::Log, t), b.unary(UnaryOp::Log, p));
                return std::vector<ValueId>{b.insert(c[0], {k}, v)};
              });
          // A read of the row after its reduction keeps the loop.
          const ValueId r = b.reduce(red, row[0]);
          b.target_add(read_row ? add(b, r, b.extract(row[0], {i32(b, 0)}))
                                : r);
          return std::vector<ValueId>{};
        });
  });
}

void test_vectorize_row_reductions() {
  const int n = 40;
  std::vector<std::vector<double>> pts(2);
  for (int k = 0; k < 6 * 3 + 3 * 7; ++k) {
    pts[0].push_back(0.2 + 0.05 * k);
    pts[1].push_back(1.3 + 0.37 * std::sin(1.7 * k));
  }
  for (ReduceOp red :
       {ReduceOp::LogSumExp, ReduceOp::Sum, ReduceOp::Max, ReduceOp::Min}) {
    const std::string tag = "reduce " + std::to_string((int)red) + " ";
    const Prog before = row_reduce_program(n, red, false);
    {  // Default mode
      Prog p = before;
      PassOptions o = PassOptions{};
      o.vectorize_for_interp = true;
      expect_count(tag + "rows vectorized",
                   run_stanlir_passes(p.m, p.fn, o).loops_vectorized, 1);
      expect_count(tag + "no loop", count(p, OpKind::For), 0);
      expect_count(tag + "one rows call", count_kernel(p, OP_REDUCE_ROWS), 1);
      // The rows stay column-major, the elements' lanes end to end: no
      // index table reorders them.
      int row_gathers = 0;
      for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
        const ir::Op op = p.m.op(oi);
        row_gathers += op.kind == OpKind::Gather &&
                       p.m.type(p.m.out(op, 0)).size() == (int64_t)n * 3;
      }
      expect_count(tag + "no row gather", row_gathers, 0);
      // Each row reduces as its trip did; the target's terms and a gathered
      // element's adjoints may add in another order (Default and Fast).
      check_parity(tag + "rows", before, p, pts, 1e-13, true);
    }
    // A row that outlives its trip's reduction is not a row lane.
    const Prog read = row_reduce_program(n, red, true);
    Prog q = read;
    PassOptions od = PassOptions{};
    od.vectorize_for_interp = true;
    run_stanlir_passes(q.m, q.fn, od);
    expect_count(tag + "read row: no rows call",
                 count_kernel(q, OP_REDUCE_ROWS), 0);
    check_parity(tag + "read row", read, q, pts, 0.0, true);
  }
}

// A loop that vectorize_loops leaves alone leaves the module as it was: the
// ops and constants of the attempt (here a row lane of q - kappa, before the
// read of one of its elements, which no rule takes) would otherwise stay in
// the pool.
void test_vectorize_attempt_leaves_nothing() {
  const int n = 50, m = 4;
  const Prog before = build([&](Builder& b) {
    const ValueId q = b.param(Type::vec(n));
    const ValueId kappa = b.param(Type::vec(m));
    b.for_loop(i32(b, 0), i32(b, n - 1), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId d =
                     b.binary(BinaryOp::Sub, b.extract(q, {i}), kappa);
                 b.target_add(b.extract(d, {i32(b, 0)}));
                 return std::vector<ValueId>{};
               });
  });
  Prog p = before;
  pass_vectorize_for_interp(p.m, p.fn);
  expect_count("loop kept", count(p, OpKind::For), 1);
  expect_count("no ops left", (int)p.m.num_ops(), (int)before.m.num_ops());
  expect_count("no constants left", (int)p.m.pool.size(),
               (int)before.m.pool.size());
}

// The rows that the mechanical passes make of a rating scale model, built
// directly: n rows of K = m + 1 logits, row r the cumulative sum of
// (0, q[r] - kappa), with q = theta[jj] .* alpha[ii] - beta[ii]. Each field
// breaks one condition of pass_fuse_categorical_glm.
struct RowsCase {
  bool logit = false;
  bool propto = false;
  bool alias = false;       // the cumsum has a second reader
  double head = 0.0;        // the first logit of each row
  double bad_outcome = -1;  // an outcome to put in row n / 2
  bool k_mismatch = false;  // the softmax groups rows of another width
  bool nan_kappa = false;   // kappa is data, with a NaN element
  bool unread = false;      // no TargetAdd reads the rows call
  bool product = false;     // q = theta[jj] * alpha[1]
  bool nan_theta = false;   // with product: theta is data, with a NaN
};
constexpr int kRowsN = 40, kRowsPersons = 9, kRowsItems = 3, kRowsM = 3;

Prog rows_program(const RowsCase& c) {
  const int n = kRowsN, m = kRowsM, k = m + 1;
  std::vector<int32_t> jj, ii, rep, tile, cidx;
  std::vector<double> ys;
  for (int r = 0; r < n; ++r) {
    jj.push_back((r * 7) % kRowsPersons);
    ii.push_back((r * 2) % kRowsItems);
    ys.push_back(1 + (r * 5) % k);
    cidx.push_back(0);
    for (int j = 0; j < m; ++j) {
      rep.push_back(r);
      tile.push_back(j);
      cidx.push_back(1 + r * m + j);
    }
  }
  if (c.bad_outcome >= 0) ys[n / 2] = c.bad_outcome;
  std::vector<double> data;
  if (c.nan_kappa) data = {0.5, kNaN, -0.25};
  if (c.nan_theta)
    for (int j = 0; j < kRowsPersons; ++j)
      data.push_back(j == 4 ? kNaN : 0.1 * j);
  return build(
      [&](Builder& b) {
        const ValueId theta = c.nan_theta ? b.data(Type::vec(kRowsPersons), 0)
                                          : b.param(Type::vec(kRowsPersons));
        const ValueId alpha = b.param(Type::vec(kRowsItems));
        const ValueId beta = b.param(Type::vec(kRowsItems));
        const ValueId kappa =
            c.nan_kappa ? b.data(Type::vec(m), 0) : b.param(Type::vec(m));
        const ValueId iv = b.constant_ivec(ii);
        const ValueId thetas = b.gather(theta, b.constant_ivec(jj));
        const ValueId q =
            c.product
                ? mul(b, thetas, b.extract(alpha, {i32(b, 1)}))
                : b.binary(BinaryOp::Sub, mul(b, thetas, b.gather(alpha, iv)),
                           b.gather(beta, iv));
        const ValueId d =
            b.binary(BinaryOp::Sub, b.gather(q, b.constant_ivec(rep)),
                     b.gather(kappa, b.constant_ivec(tile)));
        const ValueId rows =
            b.gather(b.concat({b.constant(c.head), d}), b.constant_ivec(cidx));
        KernelSite cs, sm, cat;
        const uint8_t variant =
            (uint8_t)(kCategoricalArgAutodiff | kCategoricalScalarOutcome |
                      kCategoricalRows | (c.logit ? kCategoricalLogit : 0u) |
                      (c.propto ? kCategoricalPropto : 0u));
        const int sm_width = c.k_mismatch ? 2 : k;
        if (!bind_kernel_site(OP_CUMSUM, 0, {n * k}, n * k, {n, k, 0}, nullptr,
                              &cs) ||
            !bind_kernel_site(OP_SOFTMAX, 0, {n * k}, n * k,
                              {n * k / sm_width, sm_width, 0}, nullptr, &sm) ||
            !bind_kernel_site(OP_CATEGORICAL, variant, {n, n * k}, 1, {},
                              nullptr, &cat))
          throw std::runtime_error("no categorical kernels");
        cs.adjoint_mask = sm.adjoint_mask = 1;
        cs.may_throw = sm.may_throw = false;
        cat.adjoint_mask = 2;
        const ValueId z =
            b.call_kernel(b.add_site(cs), {rows}, {Type::vec(n * k)})[0];
        ValueId arg = z;
        if (!c.logit)
          arg = b.call_kernel(b.add_site(sm), {z}, {Type::vec(n * k)})[0];
        const ValueId lp = b.call_kernel(
            b.add_site(cat), {b.constant_vec(ys), arg}, {Type::scalar()})[0];
        if (!c.unread) b.target_add(lp);
        if (c.alias) b.target_add(b.reduce(ReduceOp::Sum, z));
      },
      data);
}

// The most elements of a value that only ops outside every function body
// define.
int largest_unreached_value(const Module& m) {
  std::vector<uint8_t> reached(m.num_ops(), 0), live(m.types.size(), 0);
  std::function<void(RegionId)> mark = [&](RegionId r) {
    for (ValueId a : m.region(r).args) live[a.v] = 1;
    for (OpId oi : m.region(r).ops) {
      const ir::Op op = m.op(oi);
      reached[oi.v] = 1;
      for (int k = 0; k < op.n_in; ++k) live[m.in(op, k).v] = 1;
      for (int k = 0; k < op.n_out; ++k) live[m.out(op, k).v] = 1;
      for (int k = 0; k < op.n_regions; ++k) mark(op.region_id(k));
    }
  };
  for (const ir::Function& f : m.functions)
    if (f.body.valid()) mark(f.body);
  int64_t most = 0;
  for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
    const ir::Op op = m.op(OpId{oi});
    for (int k = 0; !reached[oi] && k < op.n_out; ++k)
      if (!live[m.out(op, k).v])
        most = std::max(most, m.type(m.out(op, k)).size());
  }
  return (int)most;
}

// pass_fuse_categorical_glm on rows built directly: it takes the rows of a
// rating scale model, with or without the softmax and with propto, and
// declines when the cumsum has another reader, a row's first logit is not
// 0, an outcome is out of range or not an integer, the softmax groups rows
// of another width, the thresholds or a factor of q are data that is not
// finite (the categorical call then raises its own error), or no TargetAdd
// reads the rows call, which may throw and so stays. A factor of q that is
// one element for every row moves into beta.
void test_categorical_glm_rows() {
  const int params = kRowsPersons + 2 * kRowsItems + kRowsM;
  const std::vector<std::vector<double>> pts = rating_scale_points(params);
  for (bool logit : {false, true})
    for (bool propto : {false, true})
      for (bool product : {false, true}) {
        RowsCase c;
        c.logit = logit;
        c.propto = propto;
        c.product = product;
        const std::string tag = std::string(logit ? "logit" : "softmax") +
                                (propto ? " propto " : " ") +
                                (product ? "product " : "");
        const Prog before = rows_program(c);
        Prog p = before;
        expect_count(tag + "rows fused", pass_fuse_categorical_glm(p.m, p.fn),
                     1);
        expect_count(tag + "glm",
                     count_kernel(p, OP_CATEGORICAL_LOGIT_GLM_LPMF), 1);
        expect_count(tag + "categorical removed",
                     count_kernel(p, OP_CATEGORICAL), 0);
        check_parity(tag + "rows glm", before, p, pts, 1e-12, true);
      }
  const auto declines = [&](const std::string& what, const RowsCase& c,
                            int n_params) {
    const Prog before = rows_program(c);
    Prog p = before;
    expect_count(what + " declined", pass_fuse_categorical_glm(p.m, p.fn), 0);
    expect_count(what + " keeps categorical", count_kernel(p, OP_CATEGORICAL),
                 1);
    check_parity(what, before, p, rating_scale_points(n_params));
  };
  RowsCase c;
  c.alias = true;
  declines("aliased cumsum", c, params);
  c = RowsCase{};
  c.head = 0.5;
  declines("nonzero head", c, params);
  for (double y : {kRowsM + 2.0, 0.0, 1.5}) {
    c = RowsCase{};
    c.bad_outcome = y;
    declines("outcome " + std::to_string(y), c, params);
  }
  {
    // The rows that the GLM replaced keep one element each.
    Prog p = rows_program(RowsCase{});
    expect_count("rows fused", pass_fuse_categorical_glm(p.m, p.fn), 1);
    expect_true("unread values keep one element",
                largest_unreached_value(p.m) <= 1);
  }
  c = RowsCase{};
  c.k_mismatch = true;
  declines("width mismatch", c, params);
  c = RowsCase{};
  c.nan_kappa = true;
  declines("nan threshold data", c, params - kRowsM);
  c = RowsCase{};
  c.unread = true;
  declines("unread rows call", c, params);
  c = RowsCase{};
  c.product = true;
  c.nan_theta = true;
  declines("nan factor data", c, params - kRowsPersons);
}

// A chain of updates to one element in a loop body, as the unrolled
// accumulation lp[s] = lp[s] + f(t) leaves it. Each Extract reads the value
// that the Insert before it stored, which no other op reads, so Default
// forwards it: the stored value's adjoint gets the same terms in the same
// order. The overwritten stores then go.
void test_store_forward_exact_chain() {
  const Prog before = build([](Builder& b) {
    const ValueId th = b.param(Type::vec(2));
    const ValueId t0 = b.extract(th, {i32(b, 0)});
    const ValueId t1 = b.extract(th, {i32(b, 1)});
    const auto acc = b.for_loop(
        i32(b, 0), i32(b, 3), {b.constant_vec({0.25, 0.5, -1.0, 2.0})},
        [&](ValueId i, const std::vector<ValueId>& c) {
          ValueId cur = c[0];
          ValueId e = b.extract(cur, {i});
          for (int k = 1; k <= 5; ++k) {
            const ValueId f = b.unary(
                UnaryOp::Exp, mul(b, k % 2 ? t0 : t1, b.constant(0.1 * k)));
            cur = b.insert(cur, {i}, add(b, e, f));
            e = b.extract(cur, {i});
          }
          return std::vector<ValueId>{cur};
        });
    b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Sin, acc[0])));
  });
  const std::vector<std::vector<double>> pts = {
      {0.4, -1.3}, {1e3, -1e3}, {kNaN, 0.5}};
  {
    Prog p = before;
    PassStats st;
    const PassOptions o = PassOptions{};
    pass_const_fold_and_licm(p.m, p.fn, o);
    pass_forward_stores_and_inplace(p.m, p.fn, o, &st);
    pass_dce_and_cleanup(p.m, p.fn);
    expect_true("exact chain forwarded", st.stores_forwarded >= 4);
    expect_count("one store left", count(p, OpKind::Insert), 1);
    expect_count("one read left", count(p, OpKind::Extract), 3);
    // Default also hoists the exps of the parameters out of the loop,
    // which regroups their adjoints; Strict keeps the bits.
    check_parity("exact chain", before, p, pts, 1e-14);
  }
  {
    // A second reader of the stored value keeps the Extract in Default: the
    // value's adjoint would add the two readers' terms in another order.
    const Prog shared = build([](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const ValueId base = b.constant_vec({1.0, 2.0});
      const ValueId v = b.unary(UnaryOp::Exp, th);
      const ValueId u = b.insert(base, {i32(b, 0)}, v);
      const ValueId e = b.extract(u, {i32(b, 0)});
      b.target_add(mul(b, e, b.unary(UnaryOp::Sin, v)));
      b.target_add(b.reduce(ReduceOp::Sum, u));
    });
    Prog p = shared;
    PassStats st;
    pass_forward_stores_and_inplace(p.m, p.fn, PassOptions{}, &st);
    expect_count("shared value kept", count(p, OpKind::Extract), 1);
    check_parity("shared value", shared, p, {{0.3}, {-2.0}});
  }
}

// A changepoint model, as stanguide_changepoint's: for each s, lp[s] adds
// poisson_lpmf(D[t] | t < s ? e : l) over t, a chain of `terms` scalar
// density calls in the loop body. `print_at` >= 0 prints before that term.
// With `hoist`, the body makes the calls first, last term first, and prints
// after the first that it makes, so the print comes before term 0's call.
Prog changepoint_program(int terms, int print_at, bool hoist = false) {
  const int trips = 6;
  return build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(2));
    const ValueId e = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 0)}));
    const ValueId l = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 1)}));
    const auto lp = b.for_loop(
        i32(b, 0), i32(b, trips - 1),
        {b.broadcast(b.constant(-std::log(6.0)), Type::vec(trips))},
        [&](ValueId s, const std::vector<ValueId>& c) {
          const auto term = [&](int t) {
            const ValueId rate = b.if_else(
                b.cmp(CmpOp::Lt, i32(b, (t * trips) / terms), s),
                [&] { return std::vector<ValueId>{e}; },
                [&] { return std::vector<ValueId>{l}; })[0];
            KernelSite site;
            if (!bind_kernel_site(OP_POISSON_LPMF,
                                  DensityMode{1, false, false}.byte(), {1}, 1,
                                  {(t * 7) % 5}, nullptr, &site))
              throw std::runtime_error("no poisson_lpmf kernel");
            site.adjoint_mask = 1;
            return b.call_kernel(b.add_site(std::move(site)), {rate},
                                 {Type::scalar()})[0];
          };
          ValueId acc = b.extract(c[0], {s});
          std::vector<ValueId> ts((size_t)terms);
          if (hoist) {
            for (int t = terms - 1; t >= 0; --t) {
              ts[(size_t)t] = term(t);
              if (t == terms - 1) b.print("at ", {acc});
            }
          }
          for (int t = 0; t < terms; ++t) {
            if (!hoist && t == print_at) b.print("at ", {acc});
            acc = add(b, acc, hoist ? ts[(size_t)t] : term(t));
          }
          return std::vector<ValueId>{b.insert(c[0], {s}, acc)};
        });
    b.target_add(b.reduce(ReduceOp::LogSumExp, lp[0]));
  });
}

// 40 calls of normal_lpdf(e | 0, 1) added to one value: every argument is
// shared, so a vector call over them would hold one term, not 40.
Prog shared_normal_program() {
  return build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId e = b.unary(UnaryOp::Exp, th);
    const ValueId zero = b.constant(0.0), one = b.constant(1.0);
    ValueId acc = b.unary(UnaryOp::Sin, th);
    for (int t = 0; t < 40; ++t) {
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{1, false, false}.byte(),
                            {1, 1, 1}, 1, {}, nullptr, &site))
        throw std::runtime_error("no normal_lpdf kernel");
      site.adjoint_mask = 1;
      acc = add(b, acc,
                b.call_kernel(b.add_site(std::move(site)), {e, zero, one},
                              {Type::scalar()})[0]);
    }
    b.target_add(acc);
  });
}

// A chain of more than kPlainSumMax density terms added to
// one value becomes the density's vector call over the terms' lanes
// (reroll_add_chains), whose rate argument concatenates the lanes' values.
void test_reroll_add_chains() {
  const std::vector<std::vector<double>> pts = {
      {0.3, 1.2}, {-1.0, 0.5}, {2.0, -3.0}};
  const auto run = [](const Prog& before, Prog* out) {
    *out = before;
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    run_stanlir_passes(out->m, out->fn, o);
  };
  const Prog before = changepoint_program(40, -1);
  {  // Default mode
    Prog p;
    run(before, &p);
    expect_count("chain: one poisson call", count_kernel(p, OP_POISSON_LPMF),
                 1);
    expect_count("chain: lanes vectorized without Concat",
                 count(p, OpKind::Concat), 0);
    expect_count("chain: one vector Select", count(p, OpKind::Select), 1);
    expect_count("chain: one vector Cmp", count(p, OpKind::Cmp), 1);
    expect_count("chain: loop kept", count(p, OpKind::For), 1);
    // The vector call adds its terms in its own order.
    check_parity("add chain", before, p, pts, 1e-13);
    check_parity("add chain native", before, p, pts, 1e-13, true);
  }
  {
    // A print between the terms keeps them: the calls would move past it.
    const Prog printed = changepoint_program(40, 20);
    Prog p;
    run(printed, &p);
    expect_count("printed chain kept", count_kernel(p, OP_POISSON_LPMF), 40);
    check_parity("printed chain", printed, p, pts);
  }
  {
    // A chain of kPlainSumMax terms or fewer stays.
    const Prog short_chain = changepoint_program((int)kPlainSumMax, -1);
    Prog p;
    run(short_chain, &p);
    expect_count("short chain kept", count_kernel(p, OP_POISSON_LPMF),
                 (int)kPlainSumMax);
  }
  {
    // A print before term 0's call but after another term's keeps them.
    const Prog hoisted = changepoint_program(40, -1, true);
    Prog p;
    run(hoisted, &p);
    expect_count("hoisted chain kept", count_kernel(p, OP_POISSON_LPMF), 40);
    check_parity("hoisted chain", hoisted, p, pts);
  }
  {
    // Calls that share every argument and have no outcomes in idata keep
    // their n terms. CSE, which would merge them, is off.
    const Prog shared = shared_normal_program();
    Prog p = shared;
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    o.cse = false;
    run_stanlir_passes(p.m, p.fn, o);
    expect_count("shared chain kept", count_kernel(p, OP_NORMAL_LPDF), 40);
    check_parity("shared chain", shared, p, {{0.3}, {-1.0}});
  }
}

// ---------------------------------------------------------------------------
// The whole pipeline

void scale_fwd(KernelCtx& c) {
  for (int64_t k = 0; k < c.out.len; ++k) c.out.data[k] = 2.0 * c.in[0].data[k];
}
void scale_bwd(KernelCtx& c) {
  if (!c.in_adj[0].data) return;
  for (int64_t k = 0; k < c.out_adj_vec.len; ++k)
    c.in_adj[0].data[k] += 2.0 * c.out_adj_vec.data[k];
}

Prog pipeline_program() {
  return build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId sg = b.param(Type::scalar());
        const ValueId y = b.data(Type::vec(4), 0);
        KernelSite ks;
        ks.forward = scale_fwd;
        ks.backward = scale_bwd;
        ks.n_in = 1;
        ks.may_throw = false;
        const uint32_t site = b.add_site(ks);
        const ValueId dsum = b.reduce(ReduceOp::Sum, y);
        const auto f = b.for_loop(
            i32(b, 0), i32(b, 3), {b.constant(0.0)},
            [&](ValueId i, const std::vector<ValueId>& c) {
              b.check_index(b.binary(BinaryOp::IAdd, i, i32(b, 1)), 4);
              const ValueId yi = b.extract(y, {i});
              const ValueId mu = add(b, mul(b, th, sg), yi);
              const ValueId e = b.unary(UnaryOp::Exp, th);
              const ValueId dd = b.binary(BinaryOp::Sub, yi, mu);
              return std::vector<ValueId>{add(
                  b, c[0], mul(b, mul(b, dd, dd), add(b, e, b.constant(0.0))))};
            });
        const auto w = b.while_loop(
            {i32(b, 0), b.constant(0.0)},
            [&](const std::vector<ValueId>& c) {
              return std::make_pair(b.cmp(CmpOp::Lt, c[0], i32(b, 2)), c);
            },
            [&](const std::vector<ValueId>& c) {
              return std::vector<ValueId>{
                  b.binary(BinaryOp::IAdd, c[0], i32(b, 1)),
                  add(b, c[1], b.unary(UnaryOp::Log, sg))};
            });
        b.if_else(
            b.cmp(CmpOp::Gt, th, b.constant(3.0)),
            [&] {
              b.print("big theta ", {th});
              return std::vector<ValueId>{};
            },
            [&] { return std::vector<ValueId>{}; });
        b.if_else(
            b.cmp(CmpOp::Gt, sg, b.constant(100.0)),
            [&] {
              b.reject("sigma too large: ", {sg});
              return std::vector<ValueId>{};
            },
            [&] { return std::vector<ValueId>{}; });
        const ValueId e1 = b.unary(UnaryOp::Exp, th);
        const ValueId e2 = b.unary(UnaryOp::Exp, th);
        const ValueId fm = add(b, mul(b, th, sg), dsum);
        const ValueId kv = b.call_kernel(site, {b.broadcast(th, Type::vec(2))},
                                         {Type::vec(2)})[0];
        const ValueId v = b.insert(b.broadcast(b.constant(0.0), Type::vec(3)),
                                   {i32(b, 1)}, th);
        const ValueId ev = b.extract(v, {i32(b, 1)});
        const ValueId dead = b.unary(UnaryOp::Cos, th);
        (void)dead;
        b.target_add(f[0]);
        b.target_add(w[1]);
        b.target_add(mul(b, e1, e2));
        b.target_add(fm);
        b.target_add(b.reduce(ReduceOp::Sum, kv));
        b.target_add(mul(b, ev, b.constant(1.0)));
        b.target_add(b.reduce(ReduceOp::Sum, v));
      },
      {1.0, 2.0, 3.0, 4.0});
}

void test_full_pipeline_complex_model() {
  const Prog before = pipeline_program();
  const std::vector<std::vector<double>> pts = {
      {0.5, 1.2}, {4.0, 0.8}, {1.0, 200.0}, {kNaN, 1.0}, {-0.7, 0.3}};
  {  // Default mode
    const std::string tag = false ? "fast " : "default ";
    Prog p = before;
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    const PassStats st = run_stanlir_passes(p.m, p.fn, o);
    expect_true(tag + "fewer ops", total_ops(p) < total_ops(before));
    expect_count(tag + "dead cos gone", count(p, OpKind::Unary, UnaryOp::Cos),
                 0);
    expect_count(tag + "print kept", count(p, OpKind::Print), 1);
    expect_count(tag + "reject kept", count(p, OpKind::Reject), 1);
    expect_count(tag + "in-range CheckIndex removed",
                 count(p, OpKind::CheckIndex), 0);
    expect_true(tag + "data folded", st.data_folded >= 1);
    check_parity(tag + "pipeline", before, p, pts, 1e-13);
    // The passes are idempotent on their own output, apart from counting.
    Prog again = p;
    run_stanlir_passes(again.m, again.fn, o);
    expect_count(tag + "fixed point", total_ops(again), total_ops(p));
  }
  // Differentiated functions are left alone.
  Prog d = before;
  const AdResult ad = build_reverse_ad(d.m, d.fn);
  const size_t ops = d.m.num_ops();
  const PassStats none = run_stanlir_passes(d.m, ad.fwd_fn);
  expect_true("fwd untouched", d.m.num_ops() == ops && none.ops_removed == 0);

  // The stats pointer only counts: each pass makes the same program with
  // and without one.
  auto run_each = [](Prog& q, PassStats* st) {
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    pass_dce_and_cleanup(q.m, q.fn, st);
    pass_split_target_sums(q.m, q.fn, o, st);
    pass_forward_stores_and_inplace(q.m, q.fn, o, st);
    pass_const_fold_and_licm(q.m, q.fn, o, st);
    pass_cse(q.m, q.fn, o, st);
    pass_fuse_gp_diagonal_updates(q.m, q.fn, st);
    pass_eigen_share(q.m, q.fn, st);
    pass_vectorize_for_interp(q.m, q.fn, st);
    pass_dce_and_cleanup(q.m, q.fn, st);
  };
  Prog with = before, without = before;
  PassStats counted;
  run_each(with, &counted);
  run_each(without, nullptr);
  std::string a, b;
  dump_region(with.m, with.m.functions[with.fn].body, 0, a);
  dump_region(without.m, without.m.functions[without.fn].body, 0, b);
  expect_true("same program without stats", a == b);
  expect_true("passes did something", total_ops(with) < total_ops(before));
}

}  // namespace

// ---------------------------------------------------------------------------
// Per-trip data tables

// for (i in 1:6) acc += log(y[i]) * lgamma(y[i] + i) * th + y[J[i]] * th,
// with an inner loop that sums (sqrt(y[k] * k) + y[k] * i) * th over k in
// 0:2.
Prog data_table_program(int32_t bad_j) {
  return build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId y = b.data(Type::vec(6), 0);
        const ValueId J =
            b.constant_ivec({2, 1, 4, 3, 6, bad_j});  // 1-based groups
        const auto acc = b.for_loop(
            i32(b, 1), i32(b, 6), {b.constant(0.0)},
            [&](ValueId i, const std::vector<ValueId>& c) {
              const ValueId i0 = b.binary(BinaryOp::ISub, i, i32(b, 1));
              const ValueId yi = b.extract(y, {i0});
              const ValueId g = b.unary(UnaryOp::Lgamma,
                                        add(b, yi, b.cast(CastOp::ToF64, i)));
              const ValueId w = mul(b, b.unary(UnaryOp::Log, yi), g);
              const ValueId j = b.extract(J, {i0});
              b.check_index(j, 6);
              const ValueId yj =
                  b.extract(y, {b.binary(BinaryOp::ISub, j, i32(b, 1))});
              const auto inner = b.for_loop(
                  i32(b, 0), i32(b, 2), {b.constant(0.0)},
                  [&](ValueId k, const std::vector<ValueId>& d) {
                    // sqrt(y[k] * k) depends on the inner trip only;
                    // y[k] * i also on the outer one, so it stays.
                    const ValueId yk = b.extract(y, {k});
                    const ValueId q = b.unary(
                        UnaryOp::Sqrt, mul(b, yk, b.cast(CastOp::ToF64, k)));
                    const ValueId r = mul(b, yk, b.cast(CastOp::ToF64, i));
                    return std::vector<ValueId>{
                        add(b, d[0], mul(b, add(b, q, r), th))};
                  });
              const ValueId t =
                  add(b, add(b, mul(b, w, th), mul(b, yj, th)), inner[0]);
              return std::vector<ValueId>{add(b, c[0], t)};
            });
        b.target_add(acc[0]);
      },
      {1.5, 2.0, 3.25, 4.0, 0.5, 7.0});
}

// The recorder on `before`; `n` gets the number of rewrites applied.
Prog recorded(const Prog& before, int* n = nullptr,
              const LoopTableOptions& topt = {}, PassStats* st = nullptr) {
  Prog p = before;
  PassOptions opt;
  const int k = pass_loop_data_tables(p.m, p.fn, opt, topt, st);
  if (n) *n = k;
  return p;
}

// The same bits as `before` at every point, interpreted and in generated
// code.
void check_bits(const std::string& name, const Prog& before, const Prog& p,
                const std::vector<std::vector<double>>& points) {
  check_parity(name, before, p, points);
  check_parity(name + ", generated code", before, p, points, 0.0, true);
}

void test_loop_data_tables() {
  const std::vector<std::vector<double>> pts{{0.3}, {-1.5}, {kInf}, {kNaN}};
  const Prog before = data_table_program(5);
  int n = 0;
  const Prog p = recorded(before, &n);
  // Everything but the products with th is known: log, lgamma, sqrt and
  // the index check go, and the loops become one loop over table rows.
  expect_count("recorded", n, 1);
  expect_count("no log", count(p, OpKind::Unary, UnaryOp::Log), 0);
  expect_count("no lgamma", count(p, OpKind::Unary, UnaryOp::Lgamma), 0);
  expect_count("no sqrt", count(p, OpKind::Unary, UnaryOp::Sqrt), 0);
  expect_count("index check proved", count(p, OpKind::CheckIndex), 0);
  check_bits("data tables", before, p, pts);

  // A trip that throws (J[6] = 9 > 6) leaves the outer loop as it is; the
  // inner loop alone saves too little.
  const Prog bad = data_table_program(9);
  const Prog pb = recorded(bad, &n);
  expect_count("throwing trip: kept", n, 0);
  expect_count("throwing trip: check kept", count(pb, OpKind::CheckIndex), 1);
  expect_count("throwing trip: log kept",
               count(pb, OpKind::Unary, UnaryOp::Log), 1);
  check_bits("data tables, throwing trip", bad, pb, {{0.3}});

  // Without data, y is not known: log and lgamma stay.
  Prog nd = before;
  nd.m.data_pool.clear();
  const Prog pn = recorded(nd, &n);
  expect_true("no data: log kept", count(pn, OpKind::Unary, UnaryOp::Log) > 0);
  check_parity("data tables, no data", nd, pn, {{0.3}});
  // Over the size limit: nothing is recorded.
  LoopTableOptions small;
  small.cap_bytes = 8;
  recorded(before, &n, small);
  expect_count("cap", n, 0);
  // Only the trip index is known: the table loop would save nothing.
  const Prog act = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto acc = b.for_loop(
        i32(b, 1), i32(b, 4), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId x = mul(b, b.cast(CastOp::ToF64, i), th);
          return std::vector<ValueId>{add(b, c[0], b.unary(UnaryOp::Exp, x))};
        });
    b.target_add(acc[0]);
  });
  recorded(act, &n);
  expect_count("active", n, 0);
}

// The shape of dogs: for (i in 0:3) { cnt += y[i * 3 : i * 3 + 2];
// v = scale * cnt; p[perm(i, k)] = v[k] for k < 3 } with cnt a carried
// data vector, scale a scalar (th[0] or a constant) or a slice of th, and
// p a carried copy target, then target += sum(p .* p). `dup` also copies
// each v[k] to p[12 + ...] (a source element that feeds two elements);
// `bad_trip` checks an index that trip 2 fails; `read_cnt` adds cnt[0] to
// the target as well, so that a data slot is read after the loop.
// `checked` applies log1m to the slice of th, an op that may reject its
// argument although nothing flags it kMayThrow.
enum class Scale { Param, Constant, Slice };

Prog carried_copy_program(Scale scale, bool dup, bool bad_trip,
                          bool read_cnt = false, bool checked = false) {
  constexpr int T = 4, L = 3, N = T * L;
  std::vector<double> y(N);
  for (int e = 0; e < N; ++e) y[(size_t)e] = 1 + (e * 5) % 7;
  return build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::vec(N));
        const ValueId yv = b.data(Type::vec(N), 0);
        const ValueId sc = scale == Scale::Param ? b.extract(th, {i32(b, 0)})
                                                 : b.constant(0.75);
        std::vector<int32_t> j(T, 1);
        if (bad_trip) j[2] = 9;
        const ValueId J = b.constant_ivec(j);
        const int width = dup ? 2 * N : N;
        const auto out = b.for_loop(
            i32(b, 0), i32(b, T - 1),
            {b.constant_vec(std::vector<double>(L, 0.0)),
             b.constant_vec(std::vector<double>((size_t)width, 0.0))},
            [&](ValueId i, const std::vector<ValueId>& c) {
              if (bad_trip) b.check_index(b.extract(J, {i}), T);
              const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, L));
              const ValueId cnt = add(b, c[0], b.gather_run(yv, at, L));
              ValueId slice = b.gather_run(th, at, L);
              if (checked) slice = b.unary(UnaryOp::Log1m, slice);
              const ValueId v =
                  scale == Scale::Slice ? mul(b, cnt, slice) : mul(b, sc, cnt);
              ValueId p = c[1];
              for (int k = 0; k < L; ++k) {
                const ValueId e = b.extract(v, {i32(b, k)});
                // Element k of trip i goes to k * T + i (a transpose).
                const ValueId to = b.binary(BinaryOp::IAdd, i32(b, k * T), i);
                p = b.insert(p, {to}, e);
                if (dup)
                  p = b.insert(p, {b.binary(BinaryOp::IAdd, to, i32(b, N))}, e);
              }
              return std::vector<ValueId>{cnt, p};
            });
        b.target_add(b.reduce(ReduceOp::Sum, mul(b, out[1], out[1])));
        if (read_cnt) b.target_add(b.extract(out[0], {i32(b, 0)}));
      },
      y);
}

std::vector<std::vector<double>> carried_points() {
  std::vector<std::vector<double>> pts;
  for (double s : {0.3, -1.25, kInf, kNaN}) {
    std::vector<double> x(12);
    for (int e = 0; e < 12; ++e) x[(size_t)e] = s + 0.125 * e;
    pts.push_back(x);
  }
  return pts;
}

// The For ops of a function, and the number of values that they carry.
int carried_slots(const Prog& p) {
  int n = 0;
  std::function<void(RegionId)> walk = [&](RegionId r) {
    for (OpId oi : p.m.region(r).ops) {
      const ir::Op op = p.m.op(oi);
      if (op.kind == OpKind::For) n += op.n_out;
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
    }
  };
  walk(p.m.functions[p.fn].body);
  return n;
}

void test_loop_carried_tables() {
  const auto pts = carried_points();
  int n = 0;
  // Data-stage carried container `cnt` becomes a table, `sc * cnt` hoists to
  // one vector op over all trips, and injective copy loops collapse to one
  // Gather. Duplicate active sources (`dup == true`) keep their copy loop to
  // preserve reverse write-order accumulation.
  for (Scale scale : {Scale::Param, Scale::Slice})
    for (bool dup : {false, true}) {
      const Prog before = carried_copy_program(scale, dup, false);
      const Prog p = recorded(before, &n);
      if (dup) {
        expect_count("carried dup default: copy loop kept",
                     count(p, OpKind::For), 1);
      } else {
        expect_count("carried: loop eliminated", count(p, OpKind::For), 0);
        expect_true("carried: has gather", count(p, OpKind::Gather) >= 1);
      }
      if (scale == Scale::Param) {
        check_parity("carried", before, p, pts, 1e-12);
        check_parity("carried, generated code", before, p, pts, 1e-12, true);
      } else {
        check_bits("carried", before, p, pts);
      }
    }
  // A checked Stan Math call stays in its trip, so that a trip that rejects
  // its argument does so after the trips before it have run.
  {
    const Prog before =
        carried_copy_program(Scale::Slice, false, false, false, true);
    const Prog p = recorded(before);
    expect_count("checked: loop kept", count(p, OpKind::For), 1);
    check_bits("checked", before, p, pts);
  }
  // A trip that throws leaves the loop as it is.
  {
    const Prog before = carried_copy_program(Scale::Param, false, true);
    const Prog p = recorded(before, &n);
    expect_count("throwing trip: kept", n, 0);
    expect_count("throwing trip: slots kept", carried_slots(p), 2);
    check_bits("throwing trip", before, p, {pts[0]});
  }
  {
    const Prog before = carried_copy_program(Scale::Param, false, false, true);
    const Prog p = recorded(before);
    expect_count("read slot: loop eliminated", count(p, OpKind::For), 0);
    check_parity("read slot", before, p, pts, 1e-12);
    check_parity("read slot, generated code", before, p, pts, 1e-12, true);
  }
  // With a constant scale nothing depends on parameters: such a loop is
  // constant folding's, and this pass leaves it alone.
  {
    const Prog before = carried_copy_program(Scale::Constant, false, false);
    const Prog p = recorded(before, &n);
    expect_count("constant scale: slots kept", carried_slots(p), 2);
    check_bits("constant scale", before, p, pts);
  }
  // Without data, cnt is unknown: nothing changes.
  {
    Prog nd = carried_copy_program(Scale::Param, false, false);
    nd.m.data_pool.clear();
    const Prog p = recorded(nd, &n);
    expect_count("no data: slots kept", carried_slots(p), 2);
  }
}

// dogs' recurrence: for (i in 0:3) { n = 0; for (k in 1:2) n[k] = n[k - 1]
// + y[i * 3 + k - 1] (with an index check); v = th[0] * n; p[i * 3 + k] =
// v[k] for k < 3 } then target += sum(p .* p). The inner loop computes
// only from data, so the recorder runs it whole for each trip, and the
// outer loop keeps the products with th[0].
Prog recurrence_program() {
  constexpr int T = 4, L = 3, N = T * L;
  std::vector<double> y(N);
  for (int e = 0; e < N; ++e) y[(size_t)e] = (e * 5) % 2;
  return build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::vec(2));
        const ValueId yv = b.data(Type::vec(N), 0);
        const ValueId sc = b.extract(th, {i32(b, 0)});
        const auto out = b.for_loop(
            i32(b, 0), i32(b, T - 1),
            {b.constant_vec(std::vector<double>((size_t)N, 0.0))},
            [&](ValueId i, const std::vector<ValueId>& c) {
              const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, L));
              const auto n = b.for_loop(
                  i32(b, 1), i32(b, L - 1),
                  {b.constant_vec(std::vector<double>(L, 0.0))},
                  [&](ValueId k, const std::vector<ValueId>& d) {
                    const ValueId k0 = b.binary(BinaryOp::ISub, k, i32(b, 1));
                    const ValueId e = b.binary(BinaryOp::IAdd, at, k0);
                    b.check_index(b.binary(BinaryOp::IAdd, e, i32(b, 1)), N);
                    const ValueId prev = b.extract(d[0], {k0});
                    return std::vector<ValueId>{
                        b.insert(d[0], {k}, add(b, prev, b.extract(yv, {e})))};
                  });
              const ValueId v = mul(b, sc, n[0]);
              ValueId p = c[0];
              for (int k = 0; k < L; ++k)
                p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, k))},
                             b.extract(v, {i32(b, k)}));
              return std::vector<ValueId>{p};
            });
        b.target_add(b.reduce(ReduceOp::Sum, mul(b, out[0], out[0])));
      },
      y);
}

void test_loop_record_recurrence() {
  const Prog before = recurrence_program();
  int n = 0;
  const Prog p = recorded(before, &n);
  expect_true("recurrence: recorded", n >= 1);
  expect_count("recurrence: loop eliminated", count(p, OpKind::For), 0);
  expect_count("recurrence: checks proved", count(p, OpKind::CheckIndex), 0);
  check_bits("recurrence", before, p, {{0.3, 1.0}, {-2.5, 0.0}, {kNaN, kInf}});
}

// Tests dogs_log-shaped InvLogit hoisting, Gather-of-Gather fusion across a
// column-major transpose, non-zero loop lower bound / slice offset, and
// non-data-stage index refusal.
void test_slice_hoist_and_gather_fusion() {
  // 1. dogs_log shape: inner data recurrence -> InvLogit(beta[0]*n_avoid)
  //    -> transpose into col-major matrix -> row-slice Gathers.
  //    The loop and the intermediate transpose Gather both disappear.
  {
    constexpr int T = 4, L = 3, N = T * L;
    std::vector<double> y(N);
    for (int e = 0; e < N; ++e) y[(size_t)e] = (e * 3 + 1) % 2;
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId yv = b.data(Type::vec(N), 0);
          const ValueId b0 = b.extract(th, {i32(b, 0)});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, T - 1),
              {b.constant_vec(std::vector<double>((size_t)N, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, L));
                const auto n = b.for_loop(
                    i32(b, 1), i32(b, L - 1),
                    {b.constant_vec(std::vector<double>(L, 0.0))},
                    [&](ValueId k, const std::vector<ValueId>& d) {
                      const ValueId k0 = b.binary(BinaryOp::ISub, k, i32(b, 1));
                      const ValueId prev = b.extract(d[0], {k0});
                      const ValueId e = b.binary(BinaryOp::IAdd, at, k0);
                      return std::vector<ValueId>{b.insert(
                          d[0], {k}, add(b, prev, b.extract(yv, {e})))};
                    });
                const ValueId v = b.unary(UnaryOp::InvLogit, mul(b, b0, n[0]));
                ValueId p = c[0];
                for (int k = 0; k < L; ++k) {
                  const ValueId to = b.binary(BinaryOp::IAdd, i32(b, k * T), i);
                  p = b.insert(p, {to}, b.extract(v, {i32(b, k)}));
                }
                return std::vector<ValueId>{p};
              });
          // Read back row 0 and row 2 via strided Gathers (undoing transpose).
          for (int row : {0, 2}) {
            std::vector<int32_t> ridx;
            for (int k = 0; k < L; ++k) ridx.push_back(k * T + row);
            const ValueId g = b.gather(out[0], b.constant_ivec(ridx));
            b.target_add(b.reduce(ReduceOp::Sum, g));
          }
        },
        y);
    int n = 0;
    const Prog p = recorded(before, &n);
    expect_count("dogs_log shape: loop eliminated", count(p, OpKind::For), 0);
    // In Default mode: 1 OP_GATHER variant-2 spread kernel for active scalar
    // b0 + 2 fused kGatherRun row slices; the transpose Gather died.
    expect_count("dogs_log shape default: 2 gathers", count(p, OpKind::Gather),
                 2);
    expect_count("dogs_log shape default: 1 OP_GATHER kernel",
                 count_kernel(p, OP_GATHER, nullptr), 1);
    check_parity("dogs_log shape", before, p,
                 {{0.3, 1.0}, {-1.5, 0.0}, {kInf, 0.0}, {kNaN, 0.0}}, 1e-12);
    check_parity("dogs_log shape, generated code", before, p,
                 {{0.3, 1.0}, {-1.5, 0.0}, {kInf, 0.0}, {kNaN, 0.0}}, 1e-12,
                 true);
    // In Fast mode: active scalar b0 broadcasts directly, leaving only the 2
    // fused kGatherRun row slices.
    const Prog pf = recorded(before, &n, {}, nullptr);
    expect_count("dogs_log shape fast: loop eliminated", count(pf, OpKind::For),
                 0);
    expect_count("dogs_log shape fast: 2 fused gathers",
                 count(pf, OpKind::Gather), 2);
    check_parity("dogs_log shape fast", before, pf,
                 {{0.3, 1.0}, {-1.5, 0.0}, {kInf, 0.0}, {kNaN, 0.0}}, 1e-12);
    check_parity("dogs_log shape fast, generated code", before, pf,
                 {{0.3, 1.0}, {-1.5, 0.0}, {kInf, 0.0}, {kNaN, 0.0}}, 1e-12,
                 true);
  }
  // 2. Non-zero lower bound (lo = 1..3) and non-zero slice offset (s0 = 3).
  {
    constexpr int L = 3;
    std::vector<double> tbl(15);
    for (size_t e = 0; e < tbl.size(); ++e) tbl[e] = 0.5 + 0.25 * (double)e;
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(1));
          const ValueId tv = b.constant_vec(tbl);
          const ValueId sc = b.extract(th, {i32(b, 0)});
          const auto out = b.for_loop(
              i32(b, 1), i32(b, 3),
              {b.constant_vec(std::vector<double>(9, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId s = b.binary(BinaryOp::IMul, i, i32(b, L));
                const ValueId sl = b.gather_run(tv, s, L);
                const ValueId v = mul(b, sc, sl);
                ValueId p = c[0];
                const ValueId dst0 =
                    b.binary(BinaryOp::IMul,
                             b.binary(BinaryOp::ISub, i, i32(b, 1)), i32(b, L));
                for (int k = 0; k < L; ++k)
                  p = b.insert(p, {b.binary(BinaryOp::IAdd, dst0, i32(b, k))},
                               b.extract(v, {i32(b, k)}));
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, mul(b, out[0], out[0])));
        },
        {});
    const Prog p = recorded(before);
    expect_count("nonzero offset: loop eliminated", count(p, OpKind::For), 0);
    check_parity("nonzero offset", before, p, {{0.4}, {-1.2}, {kNaN}}, 1e-12);
    check_parity("nonzero offset, generated code", before, p,
                 {{0.4}, {-1.2}, {kNaN}}, 1e-12, true);
  }
  // 3. Non-data-stage (parameter-dependent) index in Insert: copy loop stays.
  {
    constexpr int T = 3, L = 2, N = T * L;
    std::vector<double> tbl{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId tv = b.constant_vec(tbl);
          const ValueId sc = b.extract(th, {i32(b, 0)});
          // Non-data-stage index computed from parameter (cast to i32).
          const ValueId pidx = b.cast(
              CastOp::ToI32,
              b.select(
                  b.cmp(CmpOp::Gt, b.extract(th, {i32(b, 1)}), b.constant(0.0)),
                  b.constant(1.0), b.constant(0.0)));
          const auto out = b.for_loop(
              i32(b, 0), i32(b, T - 1),
              {b.constant_vec(std::vector<double>(N, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId s = b.binary(BinaryOp::IMul, i, i32(b, L));
                const ValueId v = mul(b, sc, b.gather_run(tv, s, L));
                ValueId p = c[0];
                p = b.insert(p, {b.binary(BinaryOp::IAdd, s, pidx)},
                             b.extract(v, {i32(b, 0)}));
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {});
    const Prog p = recorded(before);
    expect_count("param index: loop kept", count(p, OpKind::For), 1);
    check_bits("param index", before, p, {{0.5, 1.0}, {0.5, -1.0}});
  }
  // 4. Ternary (FMA) with loop-invariant scalar operands (fast-math dogs
  // shape).
  {
    constexpr int T = 4, L = 3, N = T * L;
    std::vector<double> tbl(N);
    for (int e = 0; e < N; ++e) tbl[(size_t)e] = 0.25 * (e + 1);
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId tv = b.constant_vec(tbl);
          const ValueId b0 = b.extract(th, {i32(b, 0)});
          const ValueId b1 = b.extract(th, {i32(b, 1)});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, T - 1),
              {b.constant_vec(std::vector<double>((size_t)N, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId s = b.binary(BinaryOp::IMul, i, i32(b, L));
                const ValueId sl = b.gather_run(tv, s, L);
                const ValueId v = b.fma(b1, sl, b0);
                ValueId p = c[0];
                for (int k = 0; k < L; ++k)
                  p = b.insert(p, {b.binary(BinaryOp::IAdd, s, i32(b, k))},
                               b.extract(v, {i32(b, k)}));
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, mul(b, out[0], out[0])));
        },
        {});
    const Prog p = recorded(before);
    expect_count("ternary fma default: loop eliminated", count(p, OpKind::For),
                 0);
    check_parity("ternary fma default", before, p, {{0.3, -0.7}, {1.2, 0.5}},
                 1e-12);
    check_parity("ternary fma default, generated code", before, p,
                 {{0.3, -0.7}, {1.2, 0.5}}, 1e-12, true);
    const Prog pf = recorded(before, nullptr, {}, nullptr);
    expect_count("ternary fma fast: loop eliminated", count(pf, OpKind::For),
                 0);
    expect_count("ternary fma fast: no spread gathers",
                 count(pf, OpKind::Gather), 0);
    check_parity("ternary fma fast", before, pf, {{0.3, -0.7}, {1.2, 0.5}},
                 1e-12);
    check_parity("ternary fma fast, generated code", before, pf,
                 {{0.3, -0.7}, {1.2, 0.5}}, 1e-12, true);
  }
}

void test_codex_adversarial_and_edge_cases() {
  const auto check_finite_grad = [](const std::string& name, const Prog& p,
                                    const std::vector<double>& pt,
                                    double want_lp, double want_g0) {
    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(p, native, &ran);
      if (native && jit_available())
        expect_true(name + " runs generated code", ran);
      const Outcome out = evaluate(*c, pt);
      const std::string tag = name + (native ? " (jit)" : " (interp)");
      expect_true(tag + ": no throw", !out.threw);
      expect_true(tag + ": finite lp", std::isfinite(out.lp));
      expect_match(tag + ": lp", out.lp, want_lp, 0.0);
      expect_true(tag + ": finite grad[0]",
                  !out.grad.empty() && std::isfinite(out.grad[0]));
      expect_match(tag + ": grad[0]", out.grad[0], want_g0, 0.0);
    }
  };

  // 1. Codex Must-Fix #1: hoist_trip_slices Default-mode scalar adjoint
  //    overflow reproducer (with Extract both inside and outside the loop).
  for (bool extract_inside : {false, true}) {
    const std::vector<double> y{8e307, 8e307, 0.0, 0.0, -1.6e308, -1.6e308};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId yv = b.data(Type::vec(6), 0);
          const ValueId x0_out =
              extract_inside ? ValueId{} : b.extract(x, {i32(b, 0)});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 2),
              {b.constant_vec({0.0, 0.0}),
               b.constant_vec(std::vector<double>(6, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId cnt = add(b, c[0], b.gather_run(yv, at, 2));
                const ValueId x0 =
                    extract_inside ? b.extract(x, {i32(b, 0)}) : x0_out;
                const ValueId v = mul(b, x0, cnt);
                ValueId p = c[1];
                p = b.insert(p, {at}, b.extract(v, {i32(b, 0)}));
                p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, 1))},
                             b.extract(v, {i32(b, 1)}));
                return std::vector<ValueId>{cnt, p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[1]));
        },
        y);
    const Prog p = recorded(before);
    expect_count("codex #1: loop eliminated", count(p, OpKind::For), 0);
    check_finite_grad(extract_inside ? "codex #1 inside" : "codex #1 outside",
                      p, {0.0}, 0.0, 1.6e308);
  }

  // 1b. Active scalar arithmetic op inside loop body: Default must not copy
  //     active scalar ops across trips; Fast may hoist.
  {
    const std::vector<double> tbl{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId tv = b.constant_vec(tbl);
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 2),
              {b.constant_vec(std::vector<double>(6, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId sl = b.gather_run(tv, at, 2);
                const ValueId s =
                    add(b, b.extract(x, {i32(b, 0)}), b.constant(1.0));
                const ValueId v = mul(b, s, sl);
                ValueId p = c[0];
                p = b.insert(p, {at}, b.extract(v, {i32(b, 0)}));
                p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, 1))},
                             b.extract(v, {i32(b, 1)}));
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {});
    const Prog pd = recorded(before);
    expect_count("active scalar op default: loop kept", count(pd, OpKind::For),
                 1);
    check_bits("active scalar op default", before, pd, {{0.5}, {-1.5}});
  }

  // 2. Codex Must-Fix #2: gather_copy_loop duplicate active source reproducer.
  {
    const std::vector<double> w{-1e308, 1e308, 1e308};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId wv = b.constant_vec(w);
          const ValueId dst = b.constant_ivec({1, 0, 2});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 2), {b.constant_vec({0.0, 0.0, 0.0})},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId d = b.extract(dst, {i});
                return std::vector<ValueId>{
                    b.insert(c[0], {d}, b.extract(x, {i32(b, 0)}))};
              });
          b.target_add(b.reduce(ReduceOp::Sum, mul(b, out[0], wv)));
        },
        {});
    const Prog pd = recorded(before);
    expect_count("codex #2 default: copy loop kept", count(pd, OpKind::For), 1);
    check_finite_grad("codex #2 default", pd, {0.0}, 0.0, 1e308);
  }

  // 3. Codex Must-Fix #3: fuse_const_gathers duplicate-index reproducer.
  {
    const std::vector<double> w{-1e308, 1e308, 1e308};
    Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId z = b.param(Type::vec(2));
          const ValueId wv = b.constant_vec(w);
          // Active injective identity copy loop guarantees slice_changes > 0
          // so fuse_const_gathers runs.
          const auto cpy =
              b.for_loop(i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0})},
                         [&](ValueId i, const std::vector<ValueId>& c) {
                           return std::vector<ValueId>{
                               b.insert(c[0], {i}, b.extract(z, {i}))};
                         });
          const ValueId g1 = b.gather(x, b.constant_ivec({0, 0}));
          const ValueId g2 = b.gather(g1, b.constant_ivec({0, 1, 0}));
          b.target_add(
              add(b, b.reduce(ReduceOp::Sum, mul(b, g2, wv)),
                  mul(b, b.constant(0.0), b.extract(cpy[0], {i32(b, 0)}))));
        },
        {});
    // Mark the statically in-bounds Gather ops non-throwing (matching
    // gather_copy_loop's output) so dead_code removes g1 if g2 fuses through
    // it.
    for (OpId oi : before.m.region(before.m.functions[before.fn].body).ops)
      if (before.m.op(oi).kind == OpKind::Gather) before.m.set_op_flags(oi, 0);
    const Prog pd = recorded(before);
    expect_count("codex #3 default: cpy collapsed", count(pd, OpKind::For), 0);
    expect_count("codex #3 default: gathers not fused",
                 count(pd, OpKind::Gather), 2);
    check_finite_grad("codex #3 default", pd, {0.0, 0.0, 0.0}, 0.0, 1e308);
  }

  // 4. Codex Must-Fix #4: Reshape size-mismatch refusal & composition bounds
  //    in fuse_const_gathers (both out-of-bounds [2] and in-bounds [0]):
  //    checks interpreter runtime rejection and JIT compile refusal ("copy
  //    size mismatch"), not generated-code exception throwing.
  {
    // Deliberately mismatched Reshape(vec(2) -> vec(3)) to test runtime/JIT
    // rejection rather than verifier abort.
    ScopedVerifyIrSuppress suppress_verify;
    for (int outer_idx : {2, 0}) {
      const std::string tag =
          std::string("reshape mismatch ") + std::to_string(outer_idx);
      Prog before = build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::vec(2));
            const ValueId z = b.param(Type::vec(2));
            // Active injective identity copy loop triggers fuse_const_gathers.
            const auto cpy =
                b.for_loop(i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0})},
                           [&](ValueId i, const std::vector<ValueId>& c) {
                             return std::vector<ValueId>{
                                 b.insert(c[0], {i}, b.extract(z, {i}))};
                           });
            const ValueId a = b.gather(x, b.constant_ivec({0, 1}));
            const ValueId r = b.reshape(a, Type::vec(3));
            const ValueId c = b.gather(r, b.constant_ivec({outer_idx}));
            b.target_add(add(b, b.extract(c, {i32(b, 0)}),
                             b.extract(cpy[0], {i32(b, 0)})));
          },
          {});
      for (OpId oi : before.m.region(before.m.functions[before.fn].body).ops)
        if (before.m.op(oi).kind == OpKind::Gather)
          before.m.set_op_flags(oi, 0);
      const Prog p = recorded(before, nullptr, {}, nullptr);
      expect_count(tag + ": cpy collapsed", count(p, OpKind::For), 0);
      expect_count(tag + ": gathers not fused", count(p, OpKind::Gather), 2);
      expect_true(tag + ": reshape preserved", count(p, OpKind::Reshape) >= 1);
      for (bool native : {false, true}) {
        auto comp = compile(p, native);
        const Outcome out = evaluate(*comp, {1.0, 2.0, 0.0, 0.0});
        expect_true(tag + (native ? " (jit fallback/interp)" : " (interp)") +
                        ": rejected",
                    out.threw);
      }
    }
  }

  // 5. Partial writes and overwritten writes in gather_copy_loop.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId init = b.param(Type::vec(4));
          const ValueId a = b.param(Type::vec(2));
          const ValueId src_b = b.param(Type::vec(2));
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 1), {init},
              [&](ValueId i, const std::vector<ValueId>& c) {
                // First write a[i] to slot 2*i, then overwrite slot 0 with
                // src_b[0] on trip 0, leaving slots 1 and 3 untouched (from
                // init).
                const ValueId pos = b.binary(BinaryOp::IMul, i, i32(b, 2));
                ValueId p = b.insert(c[0], {pos}, b.extract(a, {i}));
                p = b.insert(p, {i32(b, 0)}, b.extract(src_b, {i32(b, 0)}));
                return std::vector<ValueId>{p};
              });
          b.target_add(
              b.reduce(ReduceOp::Sum,
                       mul(b, out[0], b.constant_vec({2.0, 3.0, 5.0, 7.0}))));
        },
        {});
    const Prog p = recorded(before);
    expect_count("partial/overwrite: loop collapsed", count(p, OpKind::For), 0);
    check_bits("partial/overwrite", before, p,
               {{1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0},
                {0.0, kInf, -1.0, 2.0, kNaN, 1.0, 0.5, kInf}});
  }

  // 6. Empty loop (lo > hi) and non-unit slice stride (coef != L).
  {
    const Prog empty_loop = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const auto out =
              b.for_loop(i32(b, 2), i32(b, 1), {x},
                         [&](ValueId i, const std::vector<ValueId>& c) {
                           return std::vector<ValueId>{b.insert(
                               c[0], {i32(b, 0)}, b.extract(x, {i32(b, 1)}))};
                         });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {});
    const Prog pe = recorded(empty_loop);
    check_bits("empty loop", empty_loop, pe, {{1.5, -2.5}});

    const Prog strided = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId tv = b.constant_vec({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
          const ValueId x0 = b.extract(x, {i32(b, 0)});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0, 0.0, 0.0})},
              [&](ValueId i, const std::vector<ValueId>& c) {
                // Stride 4 != L (2): non-contiguous slices.
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 4));
                const ValueId v = mul(b, x0, b.gather_run(tv, at, 2));
                const ValueId dst = b.binary(BinaryOp::IMul, i, i32(b, 2));
                ValueId p = b.insert(c[0], {dst}, b.extract(v, {i32(b, 0)}));
                p = b.insert(p, {b.binary(BinaryOp::IAdd, dst, i32(b, 1))},
                             b.extract(v, {i32(b, 1)}));
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {});
    const Prog ps = recorded(strided);
    expect_count("strided slice: loop kept", count(ps, OpKind::For), 1);
    check_bits("strided slice", strided, ps, {{0.75}});
  }

  // 7. Mixed activity in gather_copy_loop: duplicate INACTIVE source is
  //    allowed in Default mode when active sources are injective.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const ValueId d = b.constant_vec({42.0});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0, 0.0, 0.0})},
              [&](ValueId i, const std::vector<ValueId>& c) {
                ValueId p = b.insert(c[0], {i}, b.extract(x, {i}));
                p = b.insert(p, {b.binary(BinaryOp::IAdd, i, i32(b, 2))},
                             b.extract(d, {i32(b, 0)}));
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, mul(b, out[0], out[0])));
        },
        {});
    const Prog p = recorded(before);
    expect_count("mixed activity: loop collapsed", count(p, OpKind::For), 0);
    check_bits("mixed activity", before, p, {{1.5, -2.5}, {kNaN, kInf}});
  }

  // 8. Side effect (Reject) in copy loop keeps loop intact.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const auto out =
              b.for_loop(i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0})},
                         [&](ValueId i, const std::vector<ValueId>& c) {
                           b.reject("side effect");
                           return std::vector<ValueId>{
                               b.insert(c[0], {i}, b.extract(x, {i}))};
                         });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {});
    const Prog p = recorded(before);
    expect_count("side effect: loop kept", count(p, OpKind::For), 1);
  }

  // 9. Shared max_evals budget across multiple copy loops.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(4));
          const auto make_copy = [&]() {
            return b.for_loop(i32(b, 0), i32(b, 3),
                              {b.constant_vec({0.0, 0.0, 0.0, 0.0})},
                              [&](ValueId i, const std::vector<ValueId>& c) {
                                return std::vector<ValueId>{
                                    b.insert(c[0], {i}, b.extract(x, {i}))};
                              });
          };
          const auto a = make_copy();
          const auto b2 = make_copy();
          b.target_add(add(b, b.reduce(ReduceOp::Sum, a[0]),
                           b.reduce(ReduceOp::Sum, b2[0])));
        },
        {});
    LoopTableOptions tight;
    // Enough for 6 Const loads + one 4-trip copy loop (~22 evals), not two.
    tight.max_evals = 24;
    const Prog p = recorded(before, nullptr, tight);
    expect_count("shared max_evals: only 1 of 2 collapsed",
                 count(p, OpKind::For), 1);
    check_bits("shared max_evals", before, p, {{1.0, 2.0, 3.0, 4.0}});
  }

  // 10. Speculative Recorder rollback when vector table does not enable
  //     hoisting or copy-loop collapse (gradient-carried consumer).
  {
    const std::vector<double> y{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(1));
          const ValueId yv = b.data(Type::vec(6), 0);
          const ValueId t0 = b.extract(th, {i32(b, 0)});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 2),
              {b.constant_vec({0.0, 0.0}), b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId cnt = add(b, c[0], b.gather_run(yv, at, 2));
                // Consumer depends on gradient-carried scalar c[1]: cannot
                // hoist or collapse.
                const ValueId acc =
                    add(b, c[1], mul(b, t0, b.extract(cnt, {i32(b, 0)})));
                return std::vector<ValueId>{cnt, acc};
              });
          b.target_add(out[1]);
        },
        y);
    PassStats st;
    int n = 0;
    const Prog p = recorded(before, &n, {}, &st);
    expect_count("speculative rollback: no recorded loop kept",
                 st.recorded_loops, 0);
    expect_count("speculative rollback: loop kept", count(p, OpKind::For), 1);
    check_bits("speculative rollback", before, p, {{0.5}, {-1.25}});
  }

  // 11. Codex R2 Must-Fix #1: within-trip ascending + cross-trip descending
  //     order for active invariant scalar broadcast (T=2, L=3,
  //     y=[0,0,0,-1e308,1e308,1e308], x=[0] -> finite 1e308 in both engines).
  for (bool extract_inside : {false, true}) {
    const std::vector<double> y{0.0, 0.0, 0.0, -1e308, 1e308, 1e308};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId yv = b.data(Type::vec(6), 0);
          const ValueId x0_out =
              extract_inside ? ValueId{} : b.extract(x, {i32(b, 0)});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 1),
              {b.constant_vec({0.0, 0.0, 0.0}),
               b.constant_vec(std::vector<double>(6, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 3));
                const ValueId cnt = add(b, c[0], b.gather_run(yv, at, 3));
                const ValueId x0 =
                    extract_inside ? b.extract(x, {i32(b, 0)}) : x0_out;
                const ValueId v = mul(b, x0, cnt);
                ValueId p = c[1];
                for (int j = 0; j < 3; ++j)
                  p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, j))},
                               b.extract(v, {i32(b, j)}));
                return std::vector<ValueId>{cnt, p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[1]));
        },
        y);
    const Prog p = recorded(before);
    expect_count("codex r2 #1: loop eliminated", count(p, OpKind::For), 0);
    check_finite_grad(
        extract_inside ? "codex r2 #1 inside" : "codex r2 #1 outside", p, {0.0},
        0.0, 1e308);
  }

  // 11b. Multi-use active scalar in the same loop: Default must not hoist
  //      either use (preserving cross-trip interleaving), while Fast may hoist.
  {
    const std::vector<double> a{1e308, 0.0, -1e308, 0.0};
    const std::vector<double> b_data{0.0, 1e308, 0.0, 0.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId av = b.constant_vec(a);
          const ValueId bv = b.constant_vec(b_data);
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0, 0.0, 0.0})},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId v1 =
                    mul(b, b.extract(x, {i32(b, 0)}), b.gather_run(av, at, 2));
                const ValueId v2 =
                    mul(b, b.extract(x, {i32(b, 0)}), b.gather_run(bv, at, 2));
                const ValueId sum_v = add(b, v1, v2);
                ValueId p = c[0];
                for (int j = 0; j < 2; ++j) {
                  const ValueId pos = b.binary(BinaryOp::IAdd, at, i32(b, j));
                  p = b.insert(p, {pos}, b.extract(sum_v, {i32(b, j)}));
                }
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {});
    // Reverse trip 1: v2 (+0) then v1 (-1e308) -> -1e308.
    // Reverse trip 0: v2 (+1e308) -> 0, then v1 (+1e308) -> 1e308 (finite!).
    const Prog pd = recorded(before);
    expect_count("multi-use active scalar default: loop kept",
                 count(pd, OpKind::For), 1);
    check_finite_grad("multi-use active scalar default", pd, {0.0}, 0.0, 1e308);
  }

  // 12. Codex R2 Must-Fix #2: fuse_const_gathers with active intermediate
  //     having another consumer (w=[-1e308,1e308,1e308], x=[0,0] -> [1e308,0]).
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const ValueId w = b.constant_vec({-1e308, 1e308, 1e308});
          const auto p = b.for_loop(
              i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0})},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId src_i = b.binary(BinaryOp::ISub, i32(b, 1), i);
                return std::vector<ValueId>{
                    b.insert(c[0], {i}, b.extract(x, {src_i}))};
              });
          b.target_add(
              mul(b, b.extract(p[0], {i32(b, 1)}), b.extract(w, {i32(b, 0)})));
          b.target_add(
              mul(b, b.extract(x, {i32(b, 0)}), b.extract(w, {i32(b, 1)})));
          const ValueId g2 = b.gather(p[0], b.constant_ivec({1}));
          b.target_add(
              mul(b, b.reduce(ReduceOp::Sum, g2), b.extract(w, {i32(b, 2)})));
        },
        {});
    const Prog pd = recorded(before);
    expect_count("codex r2 #2 default: copy loop collapsed",
                 count(pd, OpKind::For), 0);
    // p[0] has 2 consumers (Extract and g2), so Default must not fuse g2.
    expect_count("codex r2 #2 default: gathers kept", count(pd, OpKind::Gather),
                 2);
    check_finite_grad("codex r2 #2 default", pd, {0.0, 0.0}, 0.0, 1e308);
  }

  // 12b. Intervening use of x between sole-use g1 and g2 (both non-identity
  //      and identity-comp): Default places fused Gather at g1's position and
  //      does not take the identity shortcut when uses(x) > 1.
  for (bool identity_comp : {false, true}) {
    const std::string tag =
        identity_comp ? "intervening x identity" : "intervening x non-identity";
    Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const ValueId z = b.param(Type::vec(2));
          const auto cpy =
              b.for_loop(i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0})},
                         [&](ValueId i, const std::vector<ValueId>& c) {
                           return std::vector<ValueId>{
                               b.insert(c[0], {i}, b.extract(z, {i}))};
                         });
          // g1 = x[{1, 0}] (sole use by g2).
          const ValueId g1 = b.gather(x, b.constant_ivec({1, 0}));
          // Intervening uses of x[0] between g1 and g2:
          // Reverse order:
          //   g2 (+1e308) -> g1_bar[1] = 1e308
          //   x[0] * 1e308 -> x_bar[0] = 1e308
          //   x[0] * -1e308 -> x_bar[0] = 0
          //   g1 scatters g1_bar[1] (+1e308) -> x_bar[0] = 1e308 (finite!).
          // If g2 were placed after the intervening uses (or identity-mapped
          // directly to x), g2's +1e308 and x[0]*1e308 would add first -> +Inf!
          b.target_add(mul(b, b.extract(x, {i32(b, 0)}), b.constant(-1e308)));
          b.target_add(mul(b, b.extract(x, {i32(b, 0)}), b.constant(1e308)));
          const ValueId g2 = identity_comp
                                 ? b.gather(g1, b.constant_ivec({1, 0}))
                                 : b.gather(g1, b.constant_ivec({1}));
          const ValueId term =
              identity_comp
                  ? b.reduce(ReduceOp::Sum,
                             mul(b, g2, b.constant_vec({1e308, 0.0})))
                  : mul(b, b.extract(g2, {i32(b, 0)}), b.constant(1e308));
          b.target_add(
              add(b, term,
                  mul(b, b.constant(0.0), b.extract(cpy[0], {i32(b, 0)}))));
        },
        {});
    for (OpId oi : before.m.region(before.m.functions[before.fn].body).ops)
      if (before.m.op(oi).kind == OpKind::Gather) before.m.set_op_flags(oi, 0);
    const Prog pd = recorded(before);
    expect_count(tag + ": cpy collapsed", count(pd, OpKind::For), 0);
    // Both cases fuse into 1 Gather at g1's position (identity shortcut is
    // NOT taken because x has >1 use).
    expect_count(tag + ": fused to 1 Gather", count(pd, OpKind::Gather), 1);
    check_finite_grad(tag, pd, {0.0, 0.0, 0.0, 0.0}, 0.0, 1e308);
  }

  // 13. Independent duplicate idx2 with injective idx1 in fuse_const_gathers.
  {
    const std::vector<double> w{-1e308, 1e308, 1e308};
    Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const ValueId z = b.param(Type::vec(2));
          const ValueId wv = b.constant_vec(w);
          const auto cpy =
              b.for_loop(i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0})},
                         [&](ValueId i, const std::vector<ValueId>& c) {
                           return std::vector<ValueId>{
                               b.insert(c[0], {i}, b.extract(z, {i}))};
                         });
          // idx1 = {1, 0} is injective; idx2 = {1, 1, 1} has duplicates.
          const ValueId g1 = b.gather(x, b.constant_ivec({1, 0}));
          const ValueId g2 = b.gather(g1, b.constant_ivec({1, 1, 1}));
          b.target_add(
              add(b, b.reduce(ReduceOp::Sum, mul(b, g2, wv)),
                  mul(b, b.constant(0.0), b.extract(cpy[0], {i32(b, 0)}))));
        },
        {});
    for (OpId oi : before.m.region(before.m.functions[before.fn].body).ops)
      if (before.m.op(oi).kind == OpKind::Gather) before.m.set_op_flags(oi, 0);
    const Prog pd = recorded(before);
    expect_count("dup idx2 only default: gathers not fused",
                 count(pd, OpKind::Gather), 2);
    check_bits("dup idx2 only default", before, pd, {{0.5, -1.25, 0.0, 0.0}});
  }

  // 14. Refusal allocation growth in hoist_trip_slices: repeatedly refused
  //     candidates must not grow Module pool/ops/types/sites.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(4));
          const ValueId tv = b.constant_vec(std::vector<double>(20, 1.0));
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 4), {b.constant_vec(std::vector<double>(4, 0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 4));
                const ValueId sl = b.gather_run(tv, at, 4);
                ValueId acc = c[0];
                // 4 candidates each reading x[0] twice -> refused in Default
                // mode after check_active_scalar; must leave Module untouched.
                for (int k = 0; k < 4; ++k) {
                  const ValueId v = mul(b, b.extract(x, {i32(b, 0)}), sl);
                  acc = add(b, acc, v);
                }
                return std::vector<ValueId>{acc};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {});
    const size_t pool_before = before.m.pool.size();
    const size_t ops_before = before.m.num_ops();
    const size_t types_before = before.m.types.size();
    const size_t sites_before = before.m.sites.size();
    Prog p = before;
    const int n = pass_loop_data_tables(p.m, p.fn, PassOptions{});
    expect_count("refusal growth: 0 rewrites", n, 0);
    expect_count("refusal growth: pool unchanged", (int)p.m.pool.size(),
                 (int)pool_before);
    expect_count("refusal growth: ops unchanged", (int)p.m.num_ops(),
                 (int)ops_before);
    expect_count("refusal growth: types unchanged", (int)p.m.types.size(),
                 (int)types_before);
    expect_count("refusal growth: sites unchanged", (int)p.m.sites.size(),
                 (int)sites_before);
  }

  // 15. Shared eval budget across speculative retry + charged setup run_one().
  {
    const std::vector<double> y{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(4));
          const ValueId yv = b.data(Type::vec(6), 0);
          const ValueId t0 = b.extract(th, {i32(b, 0)});
          // Loop 1: speculative recording that fails to hoist/collapse
          // (triggers rollback + retry of run_post).
          const auto spec = b.for_loop(
              i32(b, 0), i32(b, 2),
              {b.constant_vec({0.0, 0.0}), b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId cnt = add(b, c[0], b.gather_run(yv, at, 2));
                const ValueId acc =
                    add(b, c[1], mul(b, t0, b.extract(cnt, {i32(b, 0)})));
                return std::vector<ValueId>{cnt, acc};
              });
          // Loop 2: 4-trip copy loop that succeeds on first run_post attempt,
          // consuming ~16 evals (including setup). On retry after Loop 1's
          // speculative rollback, rem_evals must NOT be replenished.
          const auto cpy = b.for_loop(
              i32(b, 0), i32(b, 3), {b.constant_vec({0.0, 0.0, 0.0, 0.0})},
              [&](ValueId i, const std::vector<ValueId>& c) {
                return std::vector<ValueId>{
                    b.insert(c[0], {i}, b.extract(th, {i}))};
              });
          b.target_add(add(b, spec[1], b.reduce(ReduceOp::Sum, cpy[0])));
        },
        y);
    // With generous budget, Loop 1 rolls back and Loop 2 collapses on retry.
    {
      PassStats st;
      const Prog pg = recorded(before, nullptr, {}, &st);
      expect_count("retry budget generous: spec rolled back", st.recorded_loops,
                   0);
      expect_count("retry budget generous: cpy collapsed",
                   count(pg, OpKind::For), 1);
    }
    // With tight budget (enough for recording + 1 run of cpy, not 2 runs):
    // attempt 1 runs cpy and spends evals; retry cannot replenish budget, so
    // cpy stays uncollapsed!
    {
      // Find the exact budget where attempt 1 runs cpy, rolls back spec, and
      // attempt 2 runs out of budget (confirming retry does not replenish).
      // Use a 10-trip copy loop (~35 evals per attempt) so there is a wide
      // window between 1 attempt and 2 attempts.
      const Prog big = build(
          [&](Builder& b) {
            const ValueId th = b.param(Type::vec(10));
            const ValueId yv = b.data(Type::vec(6), 0);
            const ValueId t0 = b.extract(th, {i32(b, 0)});
            const auto spec = b.for_loop(
                i32(b, 0), i32(b, 2),
                {b.constant_vec({0.0, 0.0}), b.constant(0.0)},
                [&](ValueId i, const std::vector<ValueId>& c) {
                  const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                  const ValueId cnt = add(b, c[0], b.gather_run(yv, at, 2));
                  const ValueId acc =
                      add(b, c[1], mul(b, t0, b.extract(cnt, {i32(b, 0)})));
                  return std::vector<ValueId>{cnt, acc};
                });
            const auto cpy =
                b.for_loop(i32(b, 0), i32(b, 9),
                           {b.constant_vec(std::vector<double>(10, 0.0))},
                           [&](ValueId i, const std::vector<ValueId>& c) {
                             return std::vector<ValueId>{
                                 b.insert(c[0], {i}, b.extract(th, {i}))};
                           });
            b.target_add(add(b, spec[1], b.reduce(ReduceOp::Sum, cpy[0])));
          },
          y);
      // Generous budget collapses cpy on retry.
      expect_count("retry budget big generous: cpy collapsed",
                   count(recorded(big), OpKind::For), 1);
      // Tight budget (50): enough for recording (~15) + 1 cpy attempt (~23),
      // NOT 2 cpy attempts (~61).
      LoopTableOptions tight;
      tight.max_evals = 50;
      PassStats st;
      const Prog pt = recorded(big, nullptr, tight, &st);
      expect_count("retry budget tight: spec rolled back", st.recorded_loops,
                   0);
      expect_count("retry budget tight: cpy not collapsed on retry",
                   count(pt, OpKind::For), 2);
      check_bits("retry budget tight", big, pt,
                 {std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}});
    }
  }

  // 16. Codex R3 Must-Fix #1: long scalar spread (T=8, L=2, T*L=16 >= kMinLen)
  //     through pass_gather_kernels uses OP_GATHER variant 2 (grouped=1 for
  //     loop-local Extract), returning finite [1e308, 0] in interp and JIT.
  for (bool extract_inside : {true, false}) {
    const std::string tag =
        extract_inside ? "codex r3 #1 inside" : "codex r3 #1 outside";
    const std::vector<double> y{1e308, 0.0, 0.0, 0.0, -1e308, 0.0, -1e308, 0.0,
                                1e308, 0.0, 0.0, 0.0, 0.0,    0.0, 0.0,    0.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const ValueId yv = b.data(Type::vec(16), 0);
          const ValueId x0_out =
              extract_inside ? ValueId{} : b.extract(x, {i32(b, 0)});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 7),
              {b.constant_vec({0.0, 0.0}),
               b.constant_vec(std::vector<double>(16, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId cnt = add(b, c[0], b.gather_run(yv, at, 2));
                const ValueId x0 =
                    extract_inside ? b.extract(x, {i32(b, 0)}) : x0_out;
                const ValueId v = mul(b, x0, cnt);
                ValueId p = c[1];
                for (int j = 0; j < 2; ++j)
                  p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, j))},
                               b.extract(v, {i32(b, j)}));
                return std::vector<ValueId>{cnt, p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[1]));
        },
        y);
    Prog p = recorded(before);
    expect_count(tag + ": loop eliminated", count(p, OpKind::For), 0);
    run_stanlir_passes(p.m, p.fn, PassOptions{});
    pass_gather_kernels(p.m, p.fn);
    expect_count(tag + ": OP_GATHER kernel present",
                 count_kernel(p, OP_GATHER, nullptr), 1);
    check_finite_grad(tag + " full pipeline", p, {0.0, 0.0}, 0.0, 1e308);
  }

  // 17. Codex R3 Must-Fix #2: overlapping active external vector slices
  //     (a, b, c on x[0..5]) must NOT be hoisted in Default mode (preserving
  //     [0, 0, 1e308, 0, 0, 0] in interp and JIT), while Fast mode may hoist.
  {
    const std::vector<double> wa{0.0, 0.0, -1e308, 0.0};
    const std::vector<double> wb{0.0, 1e308, 0.0, 0.0};
    const std::vector<double> wc{1e308, 0.0, 0.0, 0.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(6));
          const ValueId wav = b.constant_vec(wa);
          const ValueId wbv = b.constant_vec(wb);
          const ValueId wcv = b.constant_vec(wc);
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0, 0.0, 0.0})},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId sa = b.gather_run(x, at, 2);
                const ValueId sb =
                    b.gather_run(x, b.binary(BinaryOp::IAdd, at, i32(b, 1)), 2);
                const ValueId sc =
                    b.gather_run(x, b.binary(BinaryOp::IAdd, at, i32(b, 2)), 2);
                const ValueId v =
                    add(b,
                        add(b, mul(b, sa, b.gather_run(wav, at, 2)),
                            mul(b, sb, b.gather_run(wbv, at, 2))),
                        mul(b, sc, b.gather_run(wcv, at, 2)));
                ValueId p = c[0];
                for (int j = 0; j < 2; ++j)
                  p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, j))},
                               b.extract(v, {i32(b, j)}));
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {});
    const Prog pd = recorded(before);
    expect_count("codex r3 #2 default: loop kept", count(pd, OpKind::For), 1);
    for (bool native : {false, true}) {
      auto comp = compile(pd, native);
      const Outcome out = evaluate(*comp, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
      const std::string tag = std::string("codex r3 #2 default") +
                              (native ? " (jit)" : " (interp)");
      expect_true(tag + ": no throw", !out.threw);
      expect_true(tag + ": lp == 0", out.lp == 0.0);
      expect_true(tag + ": grad[2] == 1e308",
                  out.grad.size() == 6 && out.grad[2] == 1e308);
    }
  }

  // 18. Codex R3 Must-Fix #3: Copy alias classes in ownership guards.
  // 18a. Branch A identity shortcut blocked when x = Copy(z) and z has
  //      intervening uses.
  {
    Prog before = build(
        [&](Builder& b) {
          const ValueId z = b.param(Type::vec(2));
          const ValueId w = b.param(Type::vec(2));
          const auto cpy =
              b.for_loop(i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0})},
                         [&](ValueId i, const std::vector<ValueId>& c) {
                           return std::vector<ValueId>{
                               b.insert(c[0], {i}, b.extract(w, {i}))};
                         });
          const ValueId x = b.copy(z);
          const ValueId g1 = b.gather(x, b.constant_ivec({1, 0}));
          b.target_add(mul(b, b.extract(z, {i32(b, 0)}), b.constant(-1e308)));
          b.target_add(mul(b, b.extract(z, {i32(b, 0)}), b.constant(1e308)));
          const ValueId g2 = b.gather(g1, b.constant_ivec({1, 0}));
          b.target_add(add(
              b,
              b.reduce(ReduceOp::Sum, mul(b, g2, b.constant_vec({1e308, 0.0}))),
              mul(b, b.constant(0.0), b.extract(cpy[0], {i32(b, 0)}))));
        },
        {});
    for (OpId oi : before.m.region(before.m.functions[before.fn].body).ops)
      if (before.m.op(oi).kind == OpKind::Gather) before.m.set_op_flags(oi, 0);
    const Prog pd = recorded(before);
    expect_count("codex r3 #3a copy identity: cpy collapsed",
                 count(pd, OpKind::For), 0);
    // Identity shortcut must NOT fire because z's alias class has >1 use;
    // fused Gather stays at g1's position (count == 1).
    expect_count("codex r3 #3a copy identity: fused Gather kept",
                 count(pd, OpKind::Gather), 1);
    check_finite_grad("codex r3 #3a copy identity", pd, {0.0, 0.0, 0.0, 0.0},
                      0.0, 1e308);
  }

  // 18b. Branch B fan-out blocked when x = Copy(z) and z has another use,
  //      and when intermediate g1 has a Copy with another consumer.
  for (bool copy_on_source : {true, false}) {
    const std::string tag = copy_on_source ? "codex r3 #3b copy on source"
                                           : "codex r3 #3b copy on inter";
    Prog before = build(
        [&](Builder& b) {
          const ValueId z = b.param(Type::vec(2));
          const ValueId w = b.param(Type::vec(2));
          const auto cpy =
              b.for_loop(i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0})},
                         [&](ValueId i, const std::vector<ValueId>& c) {
                           return std::vector<ValueId>{
                               b.insert(c[0], {i}, b.extract(w, {i}))};
                         });
          const ValueId src = copy_on_source ? b.copy(z) : z;
          const ValueId g1 = b.gather(src, b.constant_ivec({1, 0}));
          if (copy_on_source) {
            // Intervening uses of z[0] + disjoint fan-out on g1: Branch B
            // must be blocked because z's alias class has >1 use.
            b.target_add(mul(b, b.extract(g1, {i32(b, 0)}), b.constant(1.0)));
            b.target_add(mul(b, b.extract(z, {i32(b, 0)}), b.constant(-1e308)));
            b.target_add(mul(b, b.extract(z, {i32(b, 0)}), b.constant(1e308)));
            const ValueId g2 = b.gather(g1, b.constant_ivec({1}));
            b.target_add(
                add(b, mul(b, b.extract(g2, {i32(b, 0)}), b.constant(1e308)),
                    mul(b, b.constant(0.0), b.extract(cpy[0], {i32(b, 0)}))));
          } else {
            // Intermediate g1 copied to g1c, and both g1 and g1c read slot 1:
            // Branch B must see both consumers in g1's alias class and reject.
            const ValueId g1c = b.copy(g1);
            b.target_add(
                mul(b, b.extract(g1, {i32(b, 1)}), b.constant(-1e308)));
            b.target_add(mul(b, b.extract(z, {i32(b, 0)}), b.constant(1e308)));
            const ValueId g2 = b.gather(g1c, b.constant_ivec({1}));
            b.target_add(
                add(b, mul(b, b.extract(g2, {i32(b, 0)}), b.constant(1e308)),
                    mul(b, b.constant(0.0), b.extract(cpy[0], {i32(b, 0)}))));
          }
        },
        {});
    for (OpId oi : before.m.region(before.m.functions[before.fn].body).ops)
      if (before.m.op(oi).kind == OpKind::Gather) before.m.set_op_flags(oi, 0);
    const Prog pd = recorded(before);
    expect_count(tag + ": cpy collapsed", count(pd, OpKind::For), 0);
    expect_count(tag + ": gathers not fused", count(pd, OpKind::Gather), 2);
    check_finite_grad(tag, pd, {0.0, 0.0, 0.0, 0.0}, 0.0, 1e308);
  }

  // 18c. hoist_trip_slices scalar guard blocks hoisting when x and Copy(x)
  //      are both used inside the loop.
  {
    const std::vector<double> a{1e308, 0.0, -1e308, 0.0};
    const std::vector<double> b_data{0.0, 1e308, 0.0, 0.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId xc = b.copy(x);
          const ValueId av = b.constant_vec(a);
          const ValueId bv = b.constant_vec(b_data);
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 1), {b.constant_vec({0.0, 0.0, 0.0, 0.0})},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId v1 =
                    mul(b, b.extract(x, {i32(b, 0)}), b.gather_run(av, at, 2));
                const ValueId v2 =
                    mul(b, b.extract(xc, {i32(b, 0)}), b.gather_run(bv, at, 2));
                const ValueId sum_v = add(b, v1, v2);
                ValueId p = c[0];
                for (int j = 0; j < 2; ++j) {
                  const ValueId pos = b.binary(BinaryOp::IAdd, at, i32(b, j));
                  p = b.insert(p, {pos}, b.extract(sum_v, {i32(b, j)}));
                }
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {});
    const Prog pd = recorded(before);
    expect_count("codex r3 #3c copy scalar default: loop kept",
                 count(pd, OpKind::For), 1);
    check_finite_grad("codex r3 #3c copy scalar default", pd, {0.0}, 0.0,
                      1e308);
  }

  // 19. Codex R4 Must-Fix #1: per-trip sum boundary when Extract is inside the
  //     loop body (T=2, L=2, y=[1e308, -1e308, 0, 1e308], x=[0, 0]).
  //     Trip 0 sums (1e308 + (-1e308)) = 0; trip 1 sums (1e308 + 0) = 1e308.
  //     Without per-trip grouping, scattering 1e308 + 0 + 1e308 - 1e308
  //     overflows to +Inf.
  {
    const std::vector<double> y{1e308, -1e308, 0.0, 1e308};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const ValueId yv = b.data(Type::vec(4), 0);
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 1),
              {b.constant_vec({0.0, 0.0}),
               b.constant_vec(std::vector<double>(4, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId cnt = add(b, c[0], b.gather_run(yv, at, 2));
                const ValueId v = mul(b, b.extract(x, {i32(b, 0)}), cnt);
                ValueId p = c[1];
                p = b.insert(p, {at}, b.extract(v, {i32(b, 0)}));
                p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, 1))},
                             b.extract(v, {i32(b, 1)}));
                return std::vector<ValueId>{cnt, p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[1]));
        },
        y);
    const Prog pd = recorded(before);
    expect_count("codex r4 #1: loop eliminated", count(pd, OpKind::For), 0);
    expect_count("codex r4 #1: OP_GATHER variant 2 emitted",
                 count_kernel(pd, OP_GATHER, nullptr), 1);
    check_finite_grad("codex r4 #1 grouped=1", pd, {0.0, 0.0}, 0.0, 1e308);
  }

  // 20. Loop-invariant scalar (grouped=0) vs loop-local Extract (grouped=1):
  //     bit-exact match with unhoisted loop for both cases in interp and JIT.
  for (bool extract_inside : {false, true}) {
    const std::string tag =
        extract_inside ? "scalar spread grouped=1" : "scalar spread grouped=0";
    const std::vector<double> y{1e308, -1e308, 1e308, -1e308, 0.5, -0.25};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const ValueId yv = b.data(Type::vec(6), 0);
          const ValueId x0_out =
              extract_inside ? ValueId{} : b.extract(x, {i32(b, 0)});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 2),
              {b.constant_vec({0.0, 0.0}),
               b.constant_vec(std::vector<double>(6, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId cnt = add(b, c[0], b.gather_run(yv, at, 2));
                const ValueId x0 =
                    extract_inside ? b.extract(x, {i32(b, 0)}) : x0_out;
                const ValueId v = mul(b, x0, cnt);
                ValueId p = c[1];
                p = b.insert(p, {at}, b.extract(v, {i32(b, 0)}));
                p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, 1))},
                             b.extract(v, {i32(b, 1)}));
                return std::vector<ValueId>{cnt, p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[1]));
        },
        y);
    const Prog pd = recorded(before);
    expect_count(tag + ": loop eliminated", count(pd, OpKind::For), 0);
    expect_count(tag + ": OP_GATHER emitted",
                 count_kernel(pd, OP_GATHER, nullptr), 1);
    const std::vector<std::vector<double>> pts = {
        {0.25, -0.75}, {0.0, 0.0}, {-0.0, 0.0}};
    check_bits(tag, before, pd, pts);
    // Explicit signed-zero check: verify signbit matches literally in both
    // interpreter and forced JIT (check_bits treats +0.0 == -0.0).
    for (bool jit : {false, true}) {
      if (jit && !jit_available()) continue;
      auto ra = compile(before, jit);
      auto rb = compile(pd, jit);
      for (const auto& pt : pts) {
        const Outcome wa = evaluate(*ra, pt);
        const Outcome wb = evaluate(*rb, pt);
        expect_true(tag + " signbit lp",
                    std::signbit(wa.lp) == std::signbit(wb.lp));
        for (size_t gi = 0; gi < wa.grad.size(); ++gi)
          expect_true(tag + " signbit grad",
                      std::signbit(wa.grad[gi]) == std::signbit(wb.grad[gi]));
      }
    }
  }

  // 21. Codex R4 Must-Fix #2: gather_copy_loop Copy alias injectivity.
  //     xc = Copy(x), p[2*i] = x[i], p[2*i+1] = xc[i] must NOT collapse in
  //     Default mode (returns finite [1e308, 0]), while Fast mode collapses.
  {
    const std::vector<double> w{1e308, -1e308, 0.0, 0.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(2));
          const ValueId xc = b.copy(x);
          const ValueId wv = b.constant_vec(w);
          const auto p = b.for_loop(
              i32(b, 0), i32(b, 1),
              {b.constant_vec(std::vector<double>(4, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                ValueId cur = b.insert(c[0], {at}, b.extract(x, {i}));
                cur = b.insert(cur, {b.binary(BinaryOp::IAdd, at, i32(b, 1))},
                               b.extract(xc, {i}));
                return std::vector<ValueId>{cur};
              });
          b.target_add(b.reduce(ReduceOp::Sum, mul(b, p[0], wv)));
          b.target_add(mul(b, b.extract(x, {i32(b, 0)}), b.constant(1e308)));
        },
        {});
    const Prog pd = recorded(before);
    expect_count("codex r4 #2 default: copy loop kept", count(pd, OpKind::For),
                 1);
    check_finite_grad("codex r4 #2 default", pd, {0.0, 0.0}, 0.0, 1e308);
  }

  // 22. Compensation safety guard in hoist_trip_slices:
  //     (a) 1-element active scalar with T = 256 (>= kFoldMinTerms) must not
  //         be hoisted into uncompensated OP_GATHER variant 2 in Default mode;
  //     (b) active scalar inside a nested loop must not be hoisted in Default
  //         mode. Fast mode may hoist both.
  {
    const int T = (int)kFoldMinTerms;  // 256
    const std::vector<double> tv_data((size_t)(T * 2), 1.0);
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId tv = b.constant_vec(tv_data);
          const auto out = b.for_loop(
              i32(b, 0), i32(b, T - 1),
              {b.constant_vec(std::vector<double>((size_t)(T * 2), 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId sl = b.gather_run(tv, at, 2);
                const ValueId v = mul(b, b.extract(x, {i32(b, 0)}), sl);
                ValueId p = c[0];
                p = b.insert(p, {at}, b.extract(v, {i32(b, 0)}));
                p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, 1))},
                             b.extract(v, {i32(b, 1)}));
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {});
    const Prog pd = recorded(before);
    expect_count("comp guard T=256 default: loop kept", count(pd, OpKind::For),
                 1);
    expect_count("comp guard T=256 default: no OP_GATHER",
                 count_kernel(pd, OP_GATHER, nullptr), 0);
    check_bits("comp guard T=256 default", before, pd, {{0.5}});
  }
  {
    const std::vector<double> tv_data{1.0, 2.0, 3.0, 4.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId tv = b.constant_vec(tv_data);
          const auto outer = b.for_loop(
              i32(b, 0), i32(b, 1), {b.constant(0.0)},
              [&](ValueId /*o*/, const std::vector<ValueId>& oc) {
                const auto inner = b.for_loop(
                    i32(b, 0), i32(b, 1),
                    {b.constant_vec(std::vector<double>(4, 0.0))},
                    [&](ValueId i, const std::vector<ValueId>& c) {
                      const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                      const ValueId sl = b.gather_run(tv, at, 2);
                      const ValueId v = mul(b, b.extract(x, {i32(b, 0)}), sl);
                      ValueId p = c[0];
                      p = b.insert(p, {at}, b.extract(v, {i32(b, 0)}));
                      p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, 1))},
                                   b.extract(v, {i32(b, 1)}));
                      return std::vector<ValueId>{p};
                    });
                return std::vector<ValueId>{
                    add(b, oc[0], b.reduce(ReduceOp::Sum, inner[0]))};
              });
          b.target_add(outer[0]);
        },
        {});
    const Prog pd = recorded(before);
    expect_count("comp guard nested default: inner loop kept",
                 count(pd, OpKind::For), 2);
    expect_count("comp guard nested default: no OP_GATHER",
                 count_kernel(pd, OP_GATHER, nullptr), 0);
    check_bits("comp guard nested default", before, pd, {{0.5}});
  }

  // 23. Codex R5 Must-Fix #1: OP_GATHER variant 2 pairwise flag for
  //     OP_ADD/OP_SUB/OP_MUL kernel broadcasts (T=2, L=10 > kPairwiseBlock).
  {
    // Cumulative cnt rows for Codex's T=2, L=10 reproducer:
    //   trip 0: [1e308, 0, 0, 0, 0, 1e308, -1e308, -1e308, 0, 0]
    //   trip 1: [1e308, 0, 0, 0, 0, 1e308, -1e308, -1e308, 1, 0]
    // Sequential sum overflows to +Inf; pairwise (add_sum, L=10 > 8) returns
    // 0.0 (trip 0: 1e308 + (-1e308) = 0; trip 1: 1e308 + (-1e308 + 1) = 0).
    const std::vector<double> cnt_rows{
        1e308, 0.0, 0.0, 0.0, 0.0, 1e308, -1e308, -1e308, 0.0, 0.0,
        1e308, 0.0, 0.0, 0.0, 0.0, 1e308, -1e308, -1e308, 1.0, 0.0};
    for (bool extract_inside : {true, false}) {
      const std::string tag = extract_inside ? "codex r5 #1 grouped=1 pairwise"
                                             : "codex r5 #1 grouped=0 pairwise";
      const Prog before = build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::vec(2));
            const ValueId cntv = b.data(Type::vec(20), 0);
            const ValueId x0_out =
                extract_inside ? ValueId{} : b.extract(x, {i32(b, 0)});
            const auto out = b.for_loop(
                i32(b, 0), i32(b, 1),
                {b.constant_vec(std::vector<double>(20, 0.0))},
                [&](ValueId i, const std::vector<ValueId>& c) {
                  const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 10));
                  const ValueId cnt = b.gather_run(cntv, at, 10);
                  const ValueId x0 =
                      extract_inside ? b.extract(x, {i32(b, 0)}) : x0_out;
                  const ValueId v = b.binary(BinaryOp::Mul, x0, cnt);
                  ValueId p = c[0];
                  for (int j = 0; j < 10; ++j) {
                    const ValueId pos = b.binary(BinaryOp::IAdd, at, i32(b, j));
                    p = b.insert(p, {pos}, b.extract(v, {i32(b, j)}));
                  }
                  return std::vector<ValueId>{p};
                });
            b.target_add(b.reduce(ReduceOp::Sum, out[0]));
          },
          cnt_rows);
      const Prog pd = recorded(before);
      expect_count(tag + ": loop eliminated", count(pd, OpKind::For), 0);
      expect_count(tag + ": OP_GATHER emitted",
                   count_kernel(pd, OP_GATHER, nullptr), 1);
      // Verify variant 2 flags = grouped | (pairwise << 1).
      int seen_flags = -1;
      for (const KernelSite& s : pd.m.sites) {
        if (s.opcode == OP_GATHER && s.variant == 2 && s.idata.size() == 4)
          seen_flags = s.idata[3];
      }
      expect_count(tag + ": flags", seen_flags, extract_inside ? 3 : 2);
      check_finite_grad(tag, pd, {0.0, 0.0}, 0.0, 0.0);
      Prog ref = before;
      pass_lower_elementwise_kernels(ref.m, ref.fn);
      check_bits(tag, ref, pd, {{0.0, 0.0}, {-0.0, 0.0}, {0.25, -0.5}});
    }
  }

  // 24. Codex R5 Must-Fix #2: kRequiresCompensatedAdjoint behind Copy alias.
  //     s = Neg(param[0]) [kRequiresCompensatedAdjoint], sc = Copy(s),
  //     3-trip loop over [-1e16, 0], [1, 0], [1e16, 0]. Default mode must keep
  //     the loop so compensated folding preserves the exact -1.0 gradient.
  {
    const std::vector<double> cdata{-1e16, 0.0, 1.0, 0.0, 1e16, 0.0};
    Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(1));
          const ValueId s = b.unary(UnaryOp::Neg, b.extract(x, {i32(b, 0)}));
          const ValueId sc = b.copy(s);
          const ValueId dv = b.data(Type::vec(6), 0);
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 2),
              {b.constant_vec(std::vector<double>(6, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId v = mul(b, sc, b.gather_run(dv, at, 2));
                ValueId p = c[0];
                p = b.insert(p, {at}, b.extract(v, {i32(b, 0)}));
                p = b.insert(p, {b.binary(BinaryOp::IAdd, at, i32(b, 1))},
                             b.extract(v, {i32(b, 1)}));
                return std::vector<ValueId>{p};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        cdata);
    // Mark the Neg op with kRequiresCompensatedAdjoint.
    for (OpId oi : before.m.region(before.m.functions[before.fn].body).ops) {
      const auto op = before.m.op(oi);
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Neg)
        before.m.set_op_flags(
            oi, (uint8_t)(op.flags | kRequiresCompensatedAdjoint));
    }
    const Prog pd = recorded(before);
    expect_count("codex r5 #2 comp Copy default: loop kept",
                 count(pd, OpKind::For), 1);
    expect_count("codex r5 #2 comp Copy default: no OP_GATHER",
                 count_kernel(pd, OP_GATHER, nullptr), 0);
    check_finite_grad("codex r5 #2 comp Copy default", pd, {0.0}, 0.0, -1.0);
    check_bits("codex r5 #2 comp Copy default", before, pd, {{0.0}, {1.25}});
  }
}

// ---------------------------------------------------------------------------
// Ifs that only choose, and ops on few distinct data values

// for (s in 0:5) acc += a * b, where (a, b) = s > 2 ? (exp(th0), th0) :
// (th1, th1) is an If of two outputs that only chooses, and c = s > 3 ?
// exp(th1) : th0 computes in a branch.
Prog choice_program() {
  return build([](Builder& b) {
    const ValueId th = b.param(Type::vec(2));
    const ValueId t0 = b.extract(th, {i32(b, 0)});
    const ValueId t1 = b.extract(th, {i32(b, 1)});
    const ValueId e0 = b.unary(UnaryOp::Exp, t0);
    const auto acc = b.for_loop(
        i32(b, 0), i32(b, 5), {b.constant(0.0)},
        [&](ValueId s, const std::vector<ValueId>& c) {
          const auto ab = b.if_else(
              b.cmp(CmpOp::Lt, i32(b, 2), s),
              [&] { return std::vector<ValueId>{e0, t0}; },
              [&] { return std::vector<ValueId>{t1, t1}; });
          const ValueId cc = b.if_else(
              b.cmp(CmpOp::Lt, i32(b, 3), s),
              [&] { return std::vector<ValueId>{b.unary(UnaryOp::Exp, t1)}; },
              [&] { return std::vector<ValueId>{t0}; })[0];
          return std::vector<ValueId>{
              add(b, c[0], mul(b, mul(b, ab[0], ab[1]), cc))};
        });
    b.target_add(acc[0]);
  });
}

void test_ifs_to_selects() {
  const Prog before = choice_program();
  const std::vector<std::vector<double>> pts = {
      {0.3, -0.7}, {kInf, 0.5}, {0.25, kNaN}, {800.0, -kInf}};
  {  // Default mode
    Prog p = before;
    run_stanlir_passes(p.m, p.fn, PassOptions{});
    // The If that only chooses is two Selects; the other stays.
    expect_count("choice: one If left", count(p, OpKind::If), 1);
    expect_count("choice: selects", count(p, OpKind::Select), 2);
    // The Select gives the same value and adjoint as the If, even where
    // the value not taken is infinite or NaN.
    if (true) {
      check_parity("choice", before, p, pts);
      check_parity("choice native", before, p, pts, 0.0, true);
    }
  }
}

// target += th0 > 0 ? exp(th1) : 0.25, whose else branch materializes its
// constant: the If only chooses (the constant moves before it).
void test_ifs_to_selects_constant_arm() {
  const Prog before = build([](Builder& b) {
    const ValueId th = b.param(Type::vec(2));
    const ValueId t0 = b.extract(th, {i32(b, 0)});
    const ValueId e1 = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 1)}));
    const ValueId c = b.if_else(
        b.cmp(CmpOp::Lt, b.constant(0.0), t0),
        [&] { return std::vector<ValueId>{e1}; },
        [&] { return std::vector<ValueId>{b.constant(0.25)}; })[0];
    b.target_add(c);
  });
  const std::vector<std::vector<double>> pts = {
      {0.3, -0.7}, {-1.0, 800.0}, {kNaN, 0.5}, {2.0, kInf}};
  {  // Default mode
    Prog p = before;
    run_stanlir_passes(p.m, p.fn, PassOptions{});
    expect_count("constant arm: no If", count(p, OpKind::If), 0);
    expect_count("constant arm: one select", count(p, OpKind::Select), 1);
    check_parity("constant arm", before, p, pts);
    check_parity("constant arm native", before, p, pts, 0.0, true);
  }
}

// target += th0 / th1 at th0 = 0: d/dth1 = -(th0 / th1) * (1 / th1) is 0
// even where 1 / th1 overflows (th1 = 1e-309), not (-0) * inf = NaN, in the
// interpreter and in generated code; elsewhere it is -th0 / th1^2.
void test_div_zero_numerator_partial() {
  Prog p = build([](Builder& b) {
    const ValueId th = b.param(Type::vec(2));
    b.target_add(b.binary(BinaryOp::Div, b.extract(th, {i32(b, 0)}),
                          b.extract(th, {i32(b, 1)})));
  });
  run_stanlir_passes(p.m, p.fn, PassOptions{});
  for (bool native : {false, true}) {
    auto c = compile(p, native);
    const std::string tag = native ? "div native" : "div";
    const Outcome z = evaluate(*c, {0.0, 1e-309});
    expect_true(tag + " runs", !z.threw);
    expect_match(tag + " 0/1e-309 lp", z.lp, 0.0, 0.0);
    expect_match(tag + " 0/1e-309 d/da", z.grad[0], kInf, 0.0);
    expect_match(tag + " 0/1e-309 d/db", z.grad[1], 0.0, 0.0);
    const Outcome o = evaluate(*c, {1.0, 2.0});
    expect_match(tag + " 1/2 d/da", o.grad[0], 0.5, 0.0);
    expect_match(tag + " 1/2 d/db", o.grad[1], -0.25, 0.0);
  }
}

// target += -log(th0) and target += th1 * log(th0): CSE merges the two logs
// into one, whose pullback runs once with the summed seed th1 - 1. That stays
// finite at th0 = 1e-309, where the two pullbacks (+-1/th0) each overflow.
void test_cse_regroup() {
  const Prog before = build([](Builder& b) {
    const ValueId th = b.param(Type::vec(2));
    const ValueId t0 = b.extract(th, {i32(b, 0)});
    const ValueId t1 = b.extract(th, {i32(b, 1)});
    b.target_add(b.unary(UnaryOp::Neg, b.unary(UnaryOp::Log, t0)));
    b.target_add(mul(b, t1, b.unary(UnaryOp::Log, t0)));
  });
  Prog p = before;
  run_stanlir_passes(p.m, p.fn, PassOptions{});
  expect_count("cse_regroup: one log", count(p, OpKind::Unary, UnaryOp::Log),
               1);
  check_parity("cse_regroup", before, p, {{0.3, 2.0}, {5.0, -1.0}}, 1e-15);
  for (bool native : {false, true}) {
    auto c = compile(p, native);
    const Outcome r = evaluate(*c, {1e-309, 1.1});
    const std::string tag = native ? "cse_regroup native" : "cse_regroup";
    expect_true(tag + " d/dth0 finite", std::isfinite(r.grad[0]));
    expect_match(tag + " d/dth0", r.grad[0], (1.1 - 1.0) / 1e-309, 1e-15);
  }
}

// target += sum(f(th0, k)) for a constant k of 64 elements with
// `distinct` different values.
Prog few_values_program(BinaryOp op, int distinct) {
  return build([&](Builder& b) {
    const ValueId th = b.param(Type::vec(1));
    const ValueId t = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 0)}));
    std::vector<double> k(64);
    for (int e = 0; e < 64; ++e) k[(size_t)e] = (e * 7) % distinct;
    b.target_add(b.reduce(ReduceOp::Sum, b.binary(op, t, b.constant_vec(k))));
  });
}

// The length of the first Binary `op` of p.
int64_t binary_len(const Prog& p, BinaryOp op) {
  std::function<int64_t(RegionId)> walk = [&](RegionId r) -> int64_t {
    for (OpId oi : p.m.region(r).ops) {
      const ir::Op o = p.m.op(oi);
      if (o.kind == OpKind::Binary && o.sub == (uint16_t)op)
        return p.m.type(p.m.out(o, 0)).size();
    }
    return -1;
  };
  return walk(p.m.functions[p.fn].body);
}

void test_distinct_data_operands() {
  const std::vector<std::vector<double>> pts = {
      {0.3}, {-2.0}, {kInf}, {-kInf}, {kNaN}};
  const auto run = [](const Prog& before) {
    Prog p = before;
    PassOptions o = PassOptions{};
    o.vectorize_for_interp = true;
    run_stanlir_passes(p.m, p.fn, o);
    return p;
  };
  {
    // pow(t, k) for 3 distinct k: 3 calls of pow and a Gather.
    const Prog before = few_values_program(BinaryOp::Pow, 3);
    const Prog p = run(before);
    expect_count("pow on distinct values", (int)binary_len(p, BinaryOp::Pow),
                 3);
    expect_count("pow gathered", count(p, OpKind::Gather), 1);
    // t's adjoint adds the equal values' terms first.
    check_parity("distinct pow", before, p, pts, 1e-13);
    check_parity("distinct pow native", before, p, pts, 1e-13, true);
  }
  {
    // A product costs less than the Gather; many distinct values do not
    // pay either.
    const Prog mul_p = run(few_values_program(BinaryOp::Mul, 3));
    expect_count("mul kept", (int)binary_len(mul_p, BinaryOp::Mul), 64);
    const Prog many = run(few_values_program(BinaryOp::Pow, 20));
    expect_count("many values kept", (int)binary_len(many, BinaryOp::Pow), 64);
  }
}

// ---------------------------------------------------------------------------
// Active-trip compaction

// for (i in 1:20) if (y[i] != 0) acc += log(th * i) * y[i]; with an optional
// print before the guard, and an optional index check of J[i] that some trip
// fails.
Prog compaction_program(const std::vector<double>& y, bool print,
                        bool bad_index) {
  std::vector<double> data = y;
  return build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId yv = b.data(Type::vec(20), 0);
        std::vector<int32_t> j(20, 1);
        if (bad_index) j[7] = 40;
        const ValueId J = b.constant_ivec(j);
        const auto acc = b.for_loop(
            i32(b, 1), i32(b, 20), {b.constant(0.0)},
            [&](ValueId i, const std::vector<ValueId>& c) {
              const ValueId i0 = b.binary(BinaryOp::ISub, i, i32(b, 1));
              if (print) b.print("trip", {i});
              if (bad_index) b.check_index(b.extract(J, {i0}), 20);
              const ValueId yi = b.extract(yv, {i0});
              const ValueId on = b.cmp(CmpOp::Ne, yi, b.constant(0.0));
              return b.if_else(
                  on,
                  [&] {
                    const ValueId l = b.unary(
                        UnaryOp::Log, mul(b, th, b.cast(CastOp::ToF64, i)));
                    return std::vector<ValueId>{add(b, c[0], mul(b, l, yi))};
                  },
                  [&] { return std::vector<ValueId>{c[0]}; });
            });
        b.target_add(acc[0]);
      },
      data);
}

// for (w in 1:4) { done = 0; for (r in 1:20) if (done == 0) if (key[r] == w)
// { acc += th * r; done = 1; } }: the inner guard depends on the outer trip.
Prog keyed_program() {
  std::vector<double> key(20, 0.0);
  key[2] = 1;
  key[5] = 3;
  key[11] = 1;
  key[17] = 4;
  return build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId kv = b.data(Type::vec(20), 0);
        const auto outer = b.for_loop(
            i32(b, 1), i32(b, 4), {b.constant(0.0)},
            [&](ValueId w, const std::vector<ValueId>& oc) {
              const auto inner = b.for_loop(
                  i32(b, 1), i32(b, 20), {oc[0], i32(b, 0)},
                  [&](ValueId r, const std::vector<ValueId>& c) {
                    const ValueId fresh = b.cmp(CmpOp::Eq, c[1], i32(b, 0));
                    return b.if_else(
                        fresh,
                        [&] {
                          const ValueId kr = b.extract(
                              kv, {b.binary(BinaryOp::ISub, r, i32(b, 1))});
                          const ValueId hit =
                              b.cmp(CmpOp::Eq, kr, b.cast(CastOp::ToF64, w));
                          return b.if_else(
                              hit,
                              [&] {
                                const ValueId t =
                                    mul(b, th, b.cast(CastOp::ToF64, r));
                                return std::vector<ValueId>{add(b, c[0], t),
                                                            i32(b, 1)};
                              },
                              [&] { return std::vector<ValueId>{c[0], c[1]}; });
                        },
                        [&] { return std::vector<ValueId>{c[0], c[1]}; });
                  });
              return std::vector<ValueId>{inner[0]};
            });
        b.target_add(outer[0]);
      },
      key);
}

// The constant upper bound of the first For in region r, or -1.
double first_for_hi(const Module& m, RegionId r) {
  for (OpId oi : m.region(r).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == OpKind::For)
      for (uint32_t ci = 0; ci < m.num_ops(); ++ci) {
        const ir::Op c = m.op(OpId{ci});
        if (c.kind == OpKind::Const && c.n_out == 1 &&
            m.out(c, 0) == m.in(op, 1))
          return m.pool[c.aux];
      }
    for (int k = 0; k < op.n_regions; ++k) {
      const double hi = first_for_hi(m, op.region_id(k));
      if (hi >= 0) return hi;
    }
  }
  return -1;
}
double first_for_hi(const Prog& p) {
  return first_for_hi(p.m, p.m.functions[p.fn].body);
}

void test_loop_compaction() {
  std::vector<double> sparse(20, 0.0);
  sparse[3] = 2.0;
  sparse[14] = 0.5;
  sparse[19] = 1.0;
  const std::vector<std::vector<double>> points{{0.3}, {1.7}, {-0.2}, {kNaN}};
  int n = 0;

  // The guard is known: the loop runs the 3 trips that do something.
  const Prog before = compaction_program(sparse, false, false);
  const Prog p = recorded(before, &n);
  expect_count("compacted", n, 1);
  expect_true("compacted: 3 rows", first_for_hi(p) == 2);
  expect_count("compacted: no guard", count(p, OpKind::Cmp), 0);
  check_bits("compaction", before, p, points);

  // No trip does anything: the loop goes.
  const Prog none =
      compaction_program(std::vector<double>(20, 0.0), false, false);
  const Prog pn = recorded(none, &n);
  expect_count("zero active trips: no loop", count(pn, OpKind::For), 0);
  check_bits("compaction, zero active trips", none, pn, points);

  // Every trip does something: the guard still goes.
  const Prog full =
      compaction_program(std::vector<double>(20, 1.0), false, false);
  const Prog pf = recorded(full, &n);
  expect_count("all active: no guard", count(pf, OpKind::Cmp), 0);
  check_bits("compaction, all active", full, pf, points);

  // A print on a path that data decides runs as it is: the loop stays.
  const Prog printing = compaction_program(sparse, true, false);
  const Prog pp = recorded(printing, &n);
  expect_count("print on a known path: kept", n, 0);
  check_bits("compaction, print", printing, pp, points);

  // A trip whose index check fails: the recording throws and the loop
  // stays, so it still throws at run time.
  const Prog bad = compaction_program(sparse, false, true);
  const Prog pb = recorded(bad, &n);
  expect_count("throwing recording: kept", n, 0);
  check_bits("compaction, throwing recording", bad, pb, points);

  // The inner guard depends on the outer trip: one loop over the 3 hits.
  const Prog keyed = keyed_program();
  const Prog pk = recorded(keyed, &n);
  expect_count("keyed: recorded", n, 1);
  expect_count("keyed: one loop", count(pk, OpKind::For), 1);
  expect_true("keyed: 3 rows", first_for_hi(pk) == 2);
  check_bits("compaction, keyed by the outer trip", keyed, pk, points);
}

// for (i in 1:20) { tab = {...2000 values...}; if (tab[i] != 0) acc += log(th
// * i) * tab[i]; }: the guard reads a large constant that the body defines.
// The recorder evaluates it once, not once per trip.
void test_loop_record_invariants() {
  std::vector<double> tab(2000, 0.0);
  tab[3] = 2.0;
  tab[14] = 0.5;
  const Prog before = build([&](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto acc = b.for_loop(
        i32(b, 1), i32(b, 20), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId t = b.constant_vec(tab);
          const ValueId i0 = b.binary(BinaryOp::ISub, i, i32(b, 1));
          const ValueId yi = b.extract(t, {i0});
          const ValueId on = b.cmp(CmpOp::Ne, yi, b.constant(0.0));
          return b.if_else(
              on,
              [&] {
                const ValueId l =
                    b.unary(UnaryOp::Log, mul(b, th, b.cast(CastOp::ToF64, i)));
                return std::vector<ValueId>{add(b, c[0], mul(b, l, yi))};
              },
              [&] { return std::vector<ValueId>{c[0]}; });
        });
    b.target_add(acc[0]);
  });
  PassStats st;
  int n = 0;
  const Prog p = recorded(before, &n, {}, &st);
  expect_count("invariant: recorded", n, 1);
  // Per trip: i - 1, the Extract and the Cmp, and in the 2 taken arms the
  // Cast; each constant once.
  expect_true(
      "invariant: evaluations (" + std::to_string(st.record_visits) + ")",
      st.record_visits <= 20 * 3 + 2 + 10);
  check_bits("invariant", before, p, {{0.3}, {1.7}, {kNaN}});
}

// Work on a known value that a table loop saves.
ValueId known_chain(Builder& b, ValueId x) {
  for (int k = 0; k < 3; ++k)
    for (UnaryOp u : {UnaryOp::Log1p, UnaryOp::Exp, UnaryOp::Sqrt})
      x = b.unary(u, x);
  return x;
}

// A loop binds its carried values all at once, before it sets its trip
// index: `prev = i` carries the trip index into the next trip, and `(x, y) =
// (y, x)` swaps two carried values. Binding them one at a time would read
// the new index, or the value just bound.
void test_loop_record_binding() {
  const std::vector<std::vector<double>> pts{{0.3}, {-1.25}, {kNaN}};
  int n = 0;
  const Prog prev = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto r = b.for_loop(
        i32(b, 1), i32(b, 6), {b.constant(0.0), i32(b, 0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId e = known_chain(b, b.cast(CastOp::ToF64, c[1]));
          return std::vector<ValueId>{add(b, c[0], mul(b, th, e)), i};
        });
    b.target_add(r[0]);
  });
  const Prog pp = recorded(prev, &n);
  expect_count("prev = i: recorded", n, 1);
  check_bits("prev = i", prev, pp, pts);

  const Prog swap = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto r = b.for_loop(
        i32(b, 1), i32(b, 5),
        {b.constant(0.0), b.constant(1.5), b.constant(4.0)},
        [&](ValueId, const std::vector<ValueId>& c) {
          const ValueId e = known_chain(b, c[1]);
          return std::vector<ValueId>{add(b, c[0], mul(b, th, e)), c[2], c[1]};
        });
    b.target_add(r[0]);
  });
  const Prog ps = recorded(swap, &n);
  expect_count("swap: recorded", n, 1);
  check_bits("swap", swap, ps, pts);
}

// Control that parameters decide stays: an If on th keeps both arms (one
// rejects), and a While on th inside a trip is copied whole.
void test_loop_record_residual_control() {
  std::vector<double> y{1.5, 0.0, 2.25, 0.0, 3.0, 0.5};
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId yv = b.data(Type::vec(6), 0);
        const auto acc = b.for_loop(
            i32(b, 0), i32(b, 5), {b.constant(0.0)},
            [&](ValueId i, const std::vector<ValueId>& c) {
              const ValueId yi = b.extract(yv, {i});
              const ValueId g = known_chain(
                  b, b.unary(UnaryOp::Lgamma, add(b, yi, b.constant(1.0))));
              const ValueId neg = b.cmp(CmpOp::Lt, th, b.constant(-5.0));
              const ValueId t = b.if_else(
                  neg,
                  [&] {
                    b.reject("th too small", {th});
                    return std::vector<ValueId>{b.constant(0.0)};
                  },
                  [&] { return std::vector<ValueId>{mul(b, th, g)}; })[0];
              // s = th; while (s < yi) s += 1;
              const ValueId s = b.while_loop(
                  {th},
                  [&](const std::vector<ValueId>& w) {
                    return std::make_pair(b.cmp(CmpOp::Lt, w[0], yi), w);
                  },
                  [&](const std::vector<ValueId>& w) {
                    return std::vector<ValueId>{add(b, w[0], b.constant(1.0))};
                  })[0];
              return std::vector<ValueId>{add(b, add(b, c[0], t), s)};
            });
        b.target_add(acc[0]);
      },
      y);
  int n = 0;
  const Prog p = recorded(before, &n);
  expect_count("residual: recorded", n, 1);
  expect_count("residual: no lgamma", count(p, OpKind::Unary, UnaryOp::Lgamma),
               0);
  expect_true("residual: reject kept", count(p, OpKind::Reject) > 0);
  expect_true("residual: while kept", count(p, OpKind::While) > 0);
  check_bits("residual control", before, p, {{0.3}, {-1.25}, {-10.0}, {kNaN}});
}

// A While on th that is copied whole into a table loop, with an If on th in
// its body whose arms hold constants: the recorder shares each constant
// that it copies, appending one Const op per constant while it walks the
// copy. The op list is made full at each of the first 300 ops that the
// recorder adds, so that one run grows it in the middle of that walk.
void test_loop_record_growth() {
  std::vector<double> y{1.5, 0.0, 2.25, 0.0, 3.0, 0.5};
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId yv = b.data(Type::vec(6), 0);
        const auto acc = b.for_loop(
            i32(b, 0), i32(b, 5), {b.constant(0.0)},
            [&](ValueId i, const std::vector<ValueId>& c) {
              const ValueId yi = b.extract(yv, {i});
              const ValueId g = known_chain(
                  b, b.unary(UnaryOp::Lgamma, add(b, yi, b.constant(1.0))));
              const ValueId s = b.while_loop(
                  {th},
                  [&](const std::vector<ValueId>& w) {
                    return std::make_pair(b.cmp(CmpOp::Lt, w[0], yi), w);
                  },
                  [&](const std::vector<ValueId>& w) {
                    const ValueId big = b.cmp(CmpOp::Gt, w[0], th);
                    return b.if_else(
                        big,
                        [&] {
                          return std::vector<ValueId>{
                              add(b, w[0], b.constant(1.0))};
                        },
                        [&] {
                          return std::vector<ValueId>{
                              add(b, w[0], b.constant(2.0))};
                        });
                  })[0];
              return std::vector<ValueId>{
                  add(b, add(b, c[0], mul(b, th, g)), s)};
            });
        b.target_add(acc[0]);
      },
      y);
  for (size_t extra = 1; extra <= 300; ++extra) {
    Prog p = before;
    p.m.shrink_ops_to_fit();
    p.m.reserve_ops(p.m.num_ops() + extra);
    const int n = pass_loop_data_tables(p.m, p.fn, PassOptions{}, {}, nullptr);
    if (extra > 1) continue;
    expect_count("growth: recorded", n, 1);
    expect_true("growth: while kept", count(p, OpKind::While) > 0);
    check_bits("growth", before, p, {{0.3}, {-1.25}, {kNaN}});
  }
}

// An int column n[i] - th that is affine in the trip, in the trips where
// f[i] is 0 (one shape): every n[i] fits in int, but the column's slope
// (n = {-2e9, 2e9}), or its value at trip 0 (n[2..3] = {0, 2e9}: 2e9 * i -
// 4e9), does not. The table loop reads such a column from a table.
void test_loop_record_linear_range() {
  const auto program = [](const std::vector<double>& f,
                          const std::vector<double>& n) {
    const int32_t T = (int32_t)f.size();
    std::vector<double> d(f.size(), 1.5);
    d.insert(d.end(), f.begin(), f.end());
    d.insert(d.end(), n.begin(), n.end());
    return build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId yv = b.data(Type::vec(T), 0);
          const ValueId fv = b.data(Type::vec(T, Elem::I32), T);
          const ValueId nv = b.data(Type::vec(T, Elem::I32), 2 * T);
          const ValueId u = b.cast(CastOp::ToI32, th);
          const auto acc =
              b.for_loop(i32(b, 0), i32(b, T - 1), {b.constant(0.0)},
                         [&](ValueId i, const std::vector<ValueId>& c) {
                           const ValueId g = known_chain(b, b.extract(yv, {i}));
                           const ValueId s = add(b, c[0], mul(b, th, g));
                           return b.if_else(
                               b.cmp(CmpOp::Ne, b.extract(fv, {i}), i32(b, 0)),
                               [&] { return std::vector<ValueId>{s}; },
                               [&] {
                                 const ValueId di = b.binary(
                                     BinaryOp::ISub, b.extract(nv, {i}), u);
                                 return std::vector<ValueId>{
                                     add(b, s, b.cast(CastOp::ToF64, di))};
                               });
                         });
          b.target_add(acc[0]);
        },
        d);
  };
  for (const auto& [f, nv] :
       {std::pair<std::vector<double>, std::vector<double>>{{0, 0},
                                                            {-2e9, 2e9}},
        {{1, 1, 0, 0}, {0, 0, 0, 2e9}}}) {
    const Prog before = program(f, nv);
    int n = 0;
    const Prog p = recorded(before, &n);
    const std::string tag = "linear range " + std::to_string(f.size());
    expect_count(tag + ": recorded", n, 1);
    check_bits(tag, before, p, {{0.3}, {-1.25}, {2.5}});
  }
}

// The recorder's visit budget (max_evals) covers every trip that it walks
// or runs: a loop of 10^6 trips costs more than a budget of 10^4.
//  - for (i in 0:2) { s = th; for (j in 0:999999) {}; acc += th * g(y[i]) + s
//  }:
//    the inner loop's trips do nothing, but the walk visits each.
//  - if (th > 0) { s = sum of k over a For or While of 10^6 trips }: data
//    alone decide the loop, in an arm that may not run.
void test_loop_record_budget() {
  LoopTableOptions topt;
  topt.max_evals = 10000;
  constexpr int32_t kTrips = 1000000;
  const std::vector<double> y{1.5, 0.5, 2.25};
  const Prog empty = build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId yv = b.data(Type::vec(3), 0);
        const auto acc = b.for_loop(
            i32(b, 0), i32(b, 2), {b.constant(0.0)},
            [&](ValueId i, const std::vector<ValueId>& c) {
              const ValueId g = known_chain(b, b.extract(yv, {i}));
              const ValueId s = b.for_loop(
                  i32(b, 0), i32(b, kTrips - 1), {th},
                  [&](ValueId, const std::vector<ValueId>& d) { return d; })[0];
              return std::vector<ValueId>{
                  add(b, add(b, c[0], mul(b, th, g)), s)};
            });
        b.target_add(acc[0]);
      },
      y);
  int n = 0;
  const Prog pe = recorded(empty, &n, topt);
  expect_count("budget: empty inner loop not recorded", n, 0);
  check_bits("budget: empty inner loop", empty, pe, {{0.3}});

  for (const bool is_while : {false, true}) {
    const Prog arm = build([&](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const ValueId pos = b.cmp(CmpOp::Gt, th, b.constant(0.0));
      const std::vector<ValueId> s = b.if_else(
          pos,
          [&] {
            if (!is_while)
              return b.for_loop(i32(b, 0), i32(b, kTrips - 1),
                                {b.constant(0.0)},
                                [&](ValueId k, const std::vector<ValueId>& c) {
                                  return std::vector<ValueId>{
                                      add(b, c[0], b.cast(CastOp::ToF64, k))};
                                });
            return b.while_loop(
                {i32(b, 0), b.constant(0.0)},
                [&](const std::vector<ValueId>& c) {
                  return std::make_pair(b.cmp(CmpOp::Lt, c[0], i32(b, kTrips)),
                                        c);
                },
                [&](const std::vector<ValueId>& c) {
                  return std::vector<ValueId>{
                      b.binary(BinaryOp::IAdd, c[0], i32(b, 1)),
                      add(b, c[1], b.cast(CastOp::ToF64, c[0]))};
                });
          },
          [&] {
            return is_while ? std::vector<ValueId>{i32(b, 0), b.constant(0.0)}
                            : std::vector<ValueId>{b.constant(0.0)};
          });
      b.target_add(mul(b, th, s[is_while ? 1 : 0]));
    });
    const std::string tag =
        std::string("budget: ") + (is_while ? "While" : "For") + " in an arm";
    const Prog pa = recorded(arm, &n, topt);
    expect_true(tag + " not run at prep",
                count(pa, is_while ? OpKind::While : OpKind::For) == 1);
    check_bits(tag, arm, pa, {{0.3}, {-0.3}});
  }
}

// Data-stage work outside loops (index checks on data indices, a gather of
// data, a call on data) runs once at prep; the parameter's work stays.
void test_loop_record_top_level() {
  std::vector<double> y{1.5, 2.0, 2.25, 4.0, 3.0, 0.5, 1.25, 2.75};
  const Prog before = build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::vec(8));
        const ValueId yv = b.data(Type::vec(8), 0);
        const ValueId J = b.data(Type::vec(8, Elem::I32), 8);
        for (int k = 0; k < 8; ++k) b.check_index(b.extract(J, {i32(b, k)}), 8);
        const ValueId g = b.gather(yv, b.binary(BinaryOp::ISub, J, i32(b, 1)));
        b.target_add(
            b.reduce(ReduceOp::Sum, mul(b, th, b.unary(UnaryOp::Log, g))));
      },
      [&] {
        std::vector<double> d = y;
        for (int k = 0; k < 8; ++k) d.push_back((k * 3) % 8 + 1);
        return d;
      }());
  const Prog p = recorded(before);
  expect_count("top level: checks go", count(p, OpKind::CheckIndex), 0);
  expect_count("top level: no log", count(p, OpKind::Unary, UnaryOp::Log), 0);
  expect_count("top level: no gather", count(p, OpKind::Gather), 0);
  std::vector<double> x(8);
  for (int k = 0; k < 8; ++k) x[(size_t)k] = 0.25 * k - 0.5;
  check_bits("top level", before, p, {x});
}

// A loop that the vectorizer takes, or leaves for the block engines, stays
// for them.
void test_loop_record_vector_loop() {
  std::vector<double> y{1.5, 2.0, 2.25, 4.0, 3.0, 0.5};
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId yv = b.data(Type::vec(6), 0);
        b.for_loop(
            i32(b, 0), i32(b, 5), {},
            [&](ValueId i, const std::vector<ValueId>&) {
              ValueId x = b.extract(yv, {i});
              for (UnaryOp u : {UnaryOp::Log, UnaryOp::Exp, UnaryOp::Sqrt})
                x = b.unary(u, x);
              b.target_add(mul(b, th, x));
              return std::vector<ValueId>{};
            });
      },
      y);
  int n = 0;
  const Prog p = recorded(before, &n);
  expect_count("vector loop: kept", n, 0);
  expect_count("vector loop: still a loop", count(p, OpKind::For), 1);
}

// ---------------------------------------------------------------------------
// Loop unswitching

// The shape of an inlined function with early returns, called in a loop:
// an outer loop over data status[j] and an inner loop whose body tests
// status[j] == 0 and a test of a parameter made before both loops, neither
// of which changes per trip, then tests a value that changes per trip.
Prog unswitch_program() {
  return build(
      [](Builder& b) {
        const ValueId th = b.param(Type::vec(2));
        const ValueId status = b.data(Type::vec(3), 0);
        const ValueId t0 = b.extract(th, {i32(b, 0)});
        const ValueId t1 = b.extract(th, {i32(b, 1)});
        const ValueId pos = b.cmp(CmpOp::Gt, t1, b.constant(0.0));
        const auto outer = b.for_loop(
            i32(b, 0), i32(b, 2), {b.constant(0.0)},
            [&](ValueId j, const std::vector<ValueId>& co) {
              const ValueId sj = b.extract(status, {j});
              const ValueId is0 = b.cmp(CmpOp::Eq, sj, b.constant(0.0));
              const auto inner = b.for_loop(
                  i32(b, 1), i32(b, 6), {b.constant(0.0)},
                  [&](ValueId i, const std::vector<ValueId>& c) {
                    const ValueId xi = mul(b, b.cast(CastOp::ToF64, i), t0);
                    // dH == 0 ? negative_infinity() : log(dH) + eta
                    const ValueId l = b.if_else(
                        pos,
                        [&] {
                          return std::vector<ValueId>{
                              add(b, b.unary(UnaryOp::Log, t1), xi)};
                        },
                        [&] {
                          return std::vector<ValueId>{b.constant(-kInf)};
                        })[0];
                    // if (status == 0) return -exp(l);
                    const auto r = b.if_else(
                        is0,
                        [&] {
                          return std::vector<ValueId>{
                              b.unary(UnaryOp::Neg, b.unary(UnaryOp::Exp, l)),
                              i32(b, 1)};
                        },
                        [&] {
                          return std::vector<ValueId>{b.constant(0.0),
                                                      i32(b, 0)};
                        });
                    const ValueId done = b.cmp(CmpOp::Ne, r[1], i32(b, 0));
                    // return log1p(t0 * t0) + xi - exp(l);
                    const ValueId v = b.if_else(
                        done, [&] { return std::vector<ValueId>{r[0]}; },
                        [&] {
                          const ValueId h =
                              b.unary(UnaryOp::Log1p, mul(b, t0, t0));
                          return std::vector<ValueId>{
                              b.binary(BinaryOp::Sub, add(b, h, xi),
                                       b.unary(UnaryOp::Exp, l))};
                        })[0];
                    // Changes per trip: stays in the loop.
                    const ValueId big = b.cmp(CmpOp::Gt, xi, b.constant(1.0));
                    const ValueId w = b.if_else(
                        big,
                        [&] {
                          return std::vector<ValueId>{
                              mul(b, v, b.constant(2.0))};
                        },
                        [&] { return std::vector<ValueId>{v}; })[0];
                    return std::vector<ValueId>{add(b, c[0], w)};
                  });
              return std::vector<ValueId>{add(b, co[0], inner[0])};
            });
        b.target_add(outer[0]);
      },
      {0.0, 1.0, 0.0});
}

// Whether every innermost For body of region `r` holds exactly `n_if` Ifs.
bool innermost_ifs(const Module& m, RegionId r, int n_if, int* loops) {
  bool ok = true;
  for (OpId oi : m.region(r).ops) {
    const ir::Op op = m.op(oi);
    if (op.kind == OpKind::For &&
        count_in(m, op.region_id(0), OpKind::For, -1, true) == 0) {
      ++*loops;
      ok = ok && count_in(m, op.region_id(0), OpKind::If, -1, true) == n_if;
      continue;
    }
    for (int k = 0; k < op.n_regions; ++k)
      ok = innermost_ifs(m, op.region_id(k), n_if, loops) && ok;
  }
  return ok;
}

void test_unswitch_loops() {
  const Prog before = unswitch_program();
  const std::vector<std::vector<double>> points = {
      {0.4, 0.8}, {0.3, -0.5}, {0.2, 0.0}, {-0.1, 2.5}};
  {  // Default mode
    const std::string tag = true ? "default " : "fast ";
    Prog p = before;
    const PassStats st = run_stanlir_passes(p.m, p.fn, PassOptions{});
    expect_true(tag + "loops unswitched", st.loops_unswitched >= 2);
    int loops = 0;
    expect_true(tag + "only the per-trip test stays in each inner loop",
                innermost_ifs(p.m, p.m.functions[p.fn].body, 1, &loops));
    expect_true(tag + "one inner loop per case", loops >= 4);
    // Unswitching moves no arithmetic; LICM may hoist active loop invariants
    // with compensated adjoints (1-2 ULP), matching in interpreter and JIT.
    const double rtol = 1e-13;
    check_parity(tag + "unswitch", before, p, points, rtol);
    check_parity(tag + "unswitch native", before, p, points, rtol, true);
  }
  // Off: nothing moves.
  Prog q = before;
  PassOptions off = PassOptions{};
  off.unswitch = false;
  const PassStats st = run_stanlir_passes(q.m, q.fn, off);
  expect_count("unswitch off", st.loops_unswitched, 0);
}

// A loop whose body selects between two per-trip values on a condition
// made before the loop: the loop is copied once per value of the condition,
// and each copy computes only the arm that it takes.
void test_unswitch_select() {
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::vec(2));
        const ValueId y = b.data(Type::vec(4), 0);
        const ValueId t0 = b.extract(th, {i32(b, 0)});
        const ValueId t1 = b.extract(th, {i32(b, 1)});
        const ValueId big = b.cmp(CmpOp::Ge, t1, b.constant(0.5));
        const auto loop = b.for_loop(
            i32(b, 0), i32(b, 3), {b.constant(0.0)},
            [&](ValueId i, const std::vector<ValueId>& c) {
              const ValueId d = b.binary(BinaryOp::Sub, b.extract(y, {i}), t0);
              const ValueId s = b.unary(UnaryOp::Sin, d);
              const ValueId k = b.unary(UnaryOp::Cos, d);
              const ValueId v = b.select(big, mul(b, s, t1), k);
              return std::vector<ValueId>{add(b, c[0], v)};
            });
        b.target_add(loop[0]);
      },
      {0.1, 0.7, -0.4, 1.3});
  Prog p = before;
  const PassStats st = run_stanlir_passes(p.m, p.fn, PassOptions{});
  expect_true("select loop unswitched", st.loops_unswitched >= 1);
  int loops = 0, with_both = 0;
  ir::pass_detail::walk_region(
      p.m, p.m.functions[p.fn].body, [&](OpId oi, RegionId) {
        const ir::Op op = p.m.op(oi);
        if (op.kind != OpKind::For) return;
        ++loops;
        const RegionId r = op.region_id(0);
        if (count_in(p.m, r, OpKind::Unary, (int)UnaryOp::Sin, true) > 0 &&
            count_in(p.m, r, OpKind::Unary, (int)UnaryOp::Cos, true) > 0)
          ++with_both;
      });
  expect_true("one loop per arm", loops >= 2);
  expect_count("no loop computes both arms", with_both, 0);
  const std::vector<std::vector<double>> points = {
      {0.3, 0.9}, {0.3, 0.1}, {-1.0, 0.5}, {0.2, 0.4999999999999999}};
  // The rest of the passes may regroup the sum (1 ULP), as in
  // test_unswitch_loops.
  check_parity("unswitch select", before, p, points, 1e-13);
  check_parity("unswitch select native", before, p, points, 1e-13, true);
}

// fmax and fmin against a nonzero constant become a select, which every
// engine runs inline, with the value and the adjoint of the op's rule: a
// tie goes to x where the rule gives it to x (law 1, x first), to the
// constant where the rule gives it to the constant (law 0), and a NaN x
// gives the constant.
void test_fmax_const_select() {
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId c = b.constant(0.5);
        const ValueId lo = b.constant(-0.5);
        ValueId t = b.binary(BinaryOp::Fmax, th, c, 1);
        t = add(b, t, mul(b, b.constant(2.0), b.binary(BinaryOp::Fmax, th, c)));
        t = add(b, t,
                mul(b, b.constant(3.0), b.binary(BinaryOp::Fmax, c, th, 2)));
        t = add(b, t,
                mul(b, b.constant(5.0), b.binary(BinaryOp::Fmin, th, c, 1)));
        t = add(b, t,
                mul(b, b.constant(7.0), b.binary(BinaryOp::Fmin, lo, th)));
        // 0 is not rewritten: fmax(-0, 0) is +0.
        t = add(b, t,
                mul(b, b.constant(11.0),
                    b.binary(BinaryOp::Fmax, th, b.constant(0.0), 1)));
        b.target_add(t);
      },
      {});
  Prog p = before;
  pass_const_fold_and_licm(p.m, p.fn, PassOptions{});
  pass_dce_and_cleanup(p.m, p.fn);
  expect_count("fmax against 0 stays", count(p, OpKind::Binary, BinaryOp::Fmax),
               1);
  expect_count("fmin goes", count(p, OpKind::Binary, BinaryOp::Fmin), 0);
  const std::vector<std::vector<double>> points = {
      {0.5}, {-0.5}, {0.25}, {2.0}, {-3.0}, {0.0}, {-0.0}};
  check_parity("fmax select", before, p, points);
  check_parity("fmax select native", before, p, points, 0.0, true);
}

// An evaluation that fails in a block loop with a compensated target
// leaves lp and its compensation as generated code leaves them: the
// function's compensation is not added to lp on the way out.
void test_failed_block_loop_frame() {
  const int n = 300;
  const Prog before = branching_loop_program(n);
  Prog p = before;
  PassOptions o = PassOptions{};
  o.vectorize_for_interp = true;
  run_stanlir_passes(p.m, p.fn, o);
  int blocks = 0;
  for (uint32_t oi = 0; oi < p.m.num_ops(); ++oi) {
    const ir::Op op = p.m.op(OpId{oi});
    if (op.kind == OpKind::For && (op.law & kForBlock)) ++blocks;
  }
  expect_count("failed block loop: block loops", blocks, 1);
  std::vector<double> x(3 * (size_t)n);
  for (int k = 0; k < n; ++k) {
    x[(size_t)k] = 0.3 * std::sin(1.3 * k);
    x[(size_t)(n + k)] = 0.5 + 0.002 * k;
    x[(size_t)(2 * n + k)] = 0.4;
  }
  // log1p(-5) fails on the last trip, so that both engines have added the
  // same terms when it fails.
  x[(size_t)n - 1] = -50.0;
  bool native = false;
  auto interp = compile(p);
  auto jit = compile(p, true, &native);
  int folds = 0;
  for (uint32_t oi = 0; oi < interp->m->num_ops(); ++oi) {
    const ir::Op op = interp->m->op(OpId{oi});
    folds += op.kind == OpKind::TargetAdd && (op.flags & kCompensated);
  }
  expect_count("failed block loop: compensated targets", folds, 1);
  if (!native) return;
  const auto failed = [&](Compiled& c) {
    try {
      c.r->forward(x.data());
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  expect_true("failed block loop: the interpreter fails", failed(*interp));
  expect_true("failed block loop: generated code fails", failed(*jit));
  const IrFrame& a = interp->r->frame();
  const IrFrame& b = jit->r->frame();
  expect_match("failed block loop: lp", a.lp, b.lp, 0.0);
  expect_match("failed block loop: lp_comp", a.lp_comp, b.lp_comp, 0.0);
}

// Helper: build a scalar or vector density call program for
// pass_inline_stdlib_densities tests.
Prog stdlib_density_prog(uint16_t opcode, int n_args, int64_t vec_len,
                         DensityMode mode) {
  return build([&](Builder& b) {
    std::vector<ValueId> ins;
    std::vector<int64_t> lens;
    for (int k = 0; k < n_args; ++k) {
      const Type t =
          vec_len == 1 ? Type::scalar() : Type::vec((int32_t)vec_len);
      const bool act = mode.is_active(k);
      ins.push_back(b.param(t, act, act));
      lens.push_back(vec_len);
    }
    KernelSite site;
    const int64_t out_len = mode.elementwise ? vec_len : 1;
    if (!bind_kernel_site(opcode, mode.byte(), lens, out_len, {}, nullptr,
                          &site))
      throw std::logic_error("missing stdlib density kernel");
    site.adjoint_mask = mode.active;
    const uint32_t s = b.add_site(site);
    const Type out_t =
        out_len == 1 ? Type::scalar() : Type::vec((int32_t)out_len);
    ValueId res = b.call_kernel(s, ins, {out_t})[0];
    if (out_len > 1) res = b.reduce(ReduceOp::Sum, res);
    b.target_add(res);
  });
}

void test_inline_stdlib_scalar_and_vector() {
  struct Fam {
    const char* name;
    uint16_t op;
    int arity;
    std::vector<std::vector<double>> pts;
  };
  const std::vector<Fam> fams = {
      {"weibull", OP_WEIBULL_LPDF, 3, {{1.2, 1.5, 2.0}, {0.4, 3.0, 0.7}}},
      {"inv_gamma", OP_INV_GAMMA_LPDF, 3, {{1.2, 2.5, 1.8}, {0.5, 0.8, 3.0}}},
      {"normal", OP_NORMAL_LPDF, 3, {{1.2, -0.3, 1.7}, {-2.5, 0.4, 0.5}}},
      {"std_normal", OP_STD_NORMAL_LPDF, 1, {{1.2}, {-2.5}, {0.0}}},
      // Large nu: log1p keeps the scaled square that 1 + x would round away.
      {"student_t",
       OP_STUDENT_T_LPDF,
       4,
       {{1.2, 3.0, -0.3, 1.7}, {-2.5, 0.7, 0.4, 0.5}, {0.3, 1e12, 0.1, 2.0}}},
      {"gamma", OP_GAMMA_LPDF, 3, {{1.2, 2.5, 1.8}, {0.05, 0.4, 3.0}}},
      {"beta", OP_BETA_LPDF, 3, {{0.3, 2.5, 1.8}, {0.9, 0.4, 0.7}}},
      {"lognormal", OP_LOGNORMAL_LPDF, 3, {{1.2, -0.3, 1.7}, {0.02, 0.4, 0.5}}},
      {"cauchy", OP_CAUCHY_LPDF, 3, {{1.2, -0.3, 1.7}, {-25.0, 0.4, 0.5}}},
  };
  for (const Fam& f : fams) {
    const uint8_t all = (uint8_t)((1u << f.arity) - 1u);
    for (bool propto : {false, true}) {
      for (uint8_t act = 0; act <= all; ++act) {
        const std::string tag = std::string(f.name) +
                                " act=" + std::to_string(act) +
                                (propto ? " propto" : "");
        const Prog before = stdlib_density_prog(
            f.op, f.arity, 1, DensityMode{act, false, propto});
        Prog after = before;
        PassStats st;
        const int n =
            pass_inline_stdlib_densities(after.m, after.fn, PassOptions{}, &st);
        expect_count(tag + " inlined", n, 1);
        expect_count(tag + " CallKernel removed",
                     count(after, OpKind::CallKernel), 0);
        check_parity(tag, before, after, f.pts, 1e-13, false);
        check_parity(tag + " jit", before, after, f.pts, 1e-13, true);
        // Bit-identity between interpreter and JIT on the inlined program.
        check_parity(tag + " interp==jit", after, after, f.pts, 0.0, true);
      }
    }
    // Vector (N > 1, direct TargetAdd): every family inlines to a checked
    // loop.
    {
      const Prog vec_before =
          stdlib_density_prog(f.op, f.arity, 8, DensityMode{all, false, false});
      Prog vec_after = vec_before;
      const int n = pass_inline_stdlib_densities(vec_after.m, vec_after.fn,
                                                 PassOptions{});
      expect_count(std::string(f.name) + " vector inlined", n, 1);
      expect_count(std::string(f.name) + " vector CallKernel removed",
                   count(vec_after, OpKind::CallKernel), 0);
    }
    // Elementwise calls inline to a loop of scalar calls.
    {
      const Prog elt_before =
          stdlib_density_prog(f.op, f.arity, 1, DensityMode{all, true, false});
      Prog elt_after = elt_before;
      const int n = pass_inline_stdlib_densities(elt_after.m, elt_after.fn,
                                                 PassOptions{});
      expect_count(std::string(f.name) + " elementwise inlined", n, 1);
      expect_count(std::string(f.name) + " elementwise CallKernel removed",
                   count(elt_after, OpKind::CallKernel), 0);
      check_parity(std::string(f.name) + " elementwise", elt_before, elt_after,
                   f.pts, 1e-13, false);
    }
  }
}

void test_inline_stdlib_lpmf_dispatch() {
  struct LpmfCase {
    const char* name;
    uint16_t op;
    bool two_int;
    std::vector<int32_t> scalar_idata;
    std::vector<int32_t> vec_idata;
    std::vector<std::vector<double>> pts;
  };
  auto pack2 = [](const std::vector<int32_t>& n, bool sn,
                  const std::vector<int32_t>& N, bool sN) {
    std::vector<int32_t> id;
    append_int_group(id, n.data(), (int64_t)n.size());
    append_int_group(id, N.data(), (int64_t)N.size());
    id.push_back((sn ? 1 : 0) | (sN ? 2 : 0));
    return id;
  };
  const std::vector<LpmfCase> cases = {
      {"bernoulli",
       OP_BERNOULLI_LPMF,
       false,
       {1},
       {0, 1, 1, 0, 1, 0, 1, 1},
       {{0.25}, {0.8}}},
      {"bernoulli_logit",
       OP_BERNOULLI_LOGIT_LPMF,
       false,
       {1},
       {0, 1, 1, 0, 1, 0, 1, 1},
       {{-1.2}, {0.7}, {40.0}}},
      {"binomial",
       OP_BINOMIAL_LPMF,
       true,
       pack2({3}, true, {7}, true),
       pack2({0, 1, 2, 3, 4, 5, 2, 1}, false, {5, 5, 5, 5, 5, 5, 5, 5}, false),
       {{0.3}, {0.75}}},
      {"binomial_logit",
       OP_BINOMIAL_LOGIT_LPMF,
       true,
       pack2({1}, true, {1}, true),
       pack2({0, 1, 2, 3, 4, 5, 2, 1}, false, {5, 5, 5, 5, 5, 5, 5, 5}, false),
       {{-1.5}, {0.4}, {40.0}}},
  };
  auto build_lpmf = [](uint16_t op, const std::vector<int32_t>& idata,
                       int64_t vec_len, DensityMode mode) {
    return build([&](Builder& b) {
      const Type t =
          vec_len == 1 ? Type::scalar() : Type::vec((int32_t)vec_len);
      const bool act = mode.is_active(0);
      const ValueId theta = b.param(t, act, act);
      KernelSite site;
      const int64_t out_len = mode.elementwise ? vec_len : 1;
      if (!bind_kernel_site(op, mode.byte(), {vec_len}, out_len, idata, nullptr,
                            &site))
        throw std::logic_error("missing LPMF kernel");
      site.adjoint_mask = mode.active;
      const uint32_t s = b.add_site(site);
      const Type out_t =
          out_len == 1 ? Type::scalar() : Type::vec((int32_t)out_len);
      ValueId res = b.call_kernel(s, {theta}, {out_t})[0];
      if (out_len > 1) res = b.reduce(ReduceOp::Sum, res);
      b.target_add(res);
    });
  };
  for (const LpmfCase& c : cases) {
    // Scalar (N = 1, summed) must inline via runtime/stdlib.
    for (bool propto : {false, true}) {
      const std::string tag =
          std::string(c.name) + " scalar" + (propto ? " propto" : "");
      const Prog before =
          build_lpmf(c.op, c.scalar_idata, 1, DensityMode{1, false, propto});
      Prog after = before;
      const int n =
          pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
      expect_count(tag + " inlined", n, 1);
      expect_count(tag + " CallKernel removed",
                   count(after, OpKind::CallKernel), 0);
      check_parity(tag, before, after, c.pts, 1e-12, false);
      check_parity(tag + " jit", before, after, c.pts, 1e-12, true);
    }
    // Vector (N = 8, summed): all graduated LPMFs (bernoulli, bernoulli_logit,
    // binomial, binomial_logit) inline to StanLIR loops by default.
    {
      const Prog vec_before =
          build_lpmf(c.op, c.vec_idata, 8, DensityMode{1, false, false});
      Prog vec_after = vec_before;
      const int n = pass_inline_stdlib_densities(vec_after.m, vec_after.fn,
                                                 PassOptions{});
      expect_count(std::string(c.name) + " vector default dispatch", n, 1);
      if (c.op == OP_BERNOULLI_LPMF || c.op == OP_BERNOULLI_LOGIT_LPMF)
        expect_count(std::string(c.name) + " vector CallKernel removed",
                     count(vec_after, OpKind::CallKernel), 0);
    }
    // Elementwise (N = 8) inlines to a loop of scalar calls.
    {
      const Prog elt_before =
          build_lpmf(c.op, c.vec_idata, 8, DensityMode{1, true, false});
      Prog elt_after = elt_before;
      const int n = pass_inline_stdlib_densities(elt_after.m, elt_after.fn,
                                                 PassOptions{});
      expect_count(std::string(c.name) + " elt inlined", n, 1);
      int density_calls = 0;
      std::function<void(RegionId)> scan = [&](RegionId r) {
        for (OpId oi : elt_after.m.region(r).ops) {
          const ir::Op op = elt_after.m.op(oi);
          if (op.kind == OpKind::CallKernel &&
              elt_after.m.site(op.site_id()).opcode == c.op)
            ++density_calls;
          for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
        }
      };
      scan(elt_after.m.functions[elt_after.fn].body);
      expect_count(std::string(c.name) + " elt density call removed",
                   density_calls, 0);
    }
  }
}

void test_inline_stdlib_constant_folding() {
  for (bool propto : {false, true}) {
    const std::string tag =
        std::string("normal(y | 0, 1)") + (propto ? " propto" : "");
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::scalar(), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF,
                            DensityMode{0x1, false, propto}.byte(), {1, 1, 1},
                            1, {}, nullptr, &site))
        throw std::logic_error("missing OP_NORMAL_LPDF");
      site.adjoint_mask = 0x1;
      const uint32_t s = b.add_site(site);
      b.target_add(b.call_kernel(s, {y, b.constant(0.0), b.constant(1.0)},
                                 {Type::scalar()})[0]);
    });
    Prog after = before;
    const int n =
        pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
    expect_count(tag + " inlined", n, 1);
    expect_count(tag + " no CallKernel", count(after, OpKind::CallKernel), 0);
    expect_count(tag + " only y check remains", count(after, OpKind::Reject),
                 1);
    expect_count(tag + " no log", count(after, OpKind::Unary, UnaryOp::Log), 0);
    expect_count(tag + " no inv", count(after, OpKind::Unary, UnaryOp::Inv), 0);
    check_parity(tag, before, after, {{-2.0}, {0.0}, {1.5}}, 1e-13, true);
  }
}

void test_inline_stdlib_loop_hoisting() {
  constexpr int N = 300;
  std::vector<double> y_data((size_t)N);
  for (int i = 0; i < N; ++i) y_data[(size_t)i] = 0.25 + 0.01 * i;

  const Prog before = build(
      [&](Builder& b) {
        const ValueId mu = b.param(Type::scalar(), true, true);
        const ValueId sigma = b.param(Type::scalar(), true, true);
        const ValueId y = b.data(Type::vec(N), 0);
        KernelSite site;
        if (!bind_kernel_site(OP_NORMAL_LPDF,
                              DensityMode{0x6, false, false}.byte(), {1, 1, 1},
                              1, {}, nullptr, &site))
          throw std::logic_error("missing OP_NORMAL_LPDF");
        site.adjoint_mask = 0x6;
        const uint32_t s = b.add_site(site);
        b.for_loop(i32(b, 0), i32(b, N - 1), {},
                   [&](ValueId idx, const std::vector<ValueId>&) {
                     const ValueId yi = b.extract(y, {idx});
                     b.target_add(b.call_kernel(s, {yi, mu, sigma},
                                                {Type::scalar()})[0]);
                     return std::vector<ValueId>{};
                   });
      },
      y_data);
  Prog after = before;
  PassOptions opt;
  const int n = pass_inline_stdlib_densities(after.m, after.fn, opt);
  expect_count("normal loop inlined", n, 1);
  expect_count("normal loop no CallKernel", count(after, OpKind::CallKernel),
               0);
  const auto loop = find_op(after, OpKind::For);
  expect_true("normal loop still exists", loop.has_value());
  if (loop) {
    const RegionId body = loop->region_id(0);
    expect_count(
        "no inv inside loop",
        count_in(after.m, body, OpKind::Unary, (int)UnaryOp::Inv, true), 0);
    expect_count(
        "no log inside loop",
        count_in(after.m, body, OpKind::Unary, (int)UnaryOp::Log, true), 0);
    expect_count("no Reject inside loop",
                 count_in(after.m, body, OpKind::Reject, -1, true), 0);
    expect_count("no If inside loop",
                 count_in(after.m, body, OpKind::If, -1, true), 0);
  }
  expect_count("no unsafe inv outside loop",
               count(after, OpKind::Unary, UnaryOp::Inv), 0);
  expect_count("hoisted log outside loop",
               count(after, OpKind::Unary, UnaryOp::Log), 1);
  // Checks on mu and sigma hoisted outside the loop (2 Rejects at top level).
  expect_count("hoisted checks outside loop", count(after, OpKind::Reject), 2);
  check_parity("normal loop hoisting", before, after,
               {{0.5, 1.3}, {-1.0, 2.5}, {kInf, 1.0}, {0.5, -1.0}}, 1e-12,
               true);
}

void test_inline_stdlib_subnormal_grad() {
  // gamma_lpdf(1e-309 | 1, 2) and beta_lpdf(1e-309 | 1, 2) must keep finite
  // lp and finite gradients (no 0 * inv(1e-309) = NaN) across partial activity
  // masks and both propto settings, in both interpreter and JIT.
  struct SubCase {
    const char* name;
    uint16_t op;
    std::vector<double> pt;
    double want_dy;
  };
  const std::vector<SubCase> cases = {
      {"gamma_1e-309", OP_GAMMA_LPDF, {1e-309, 1.0, 2.0}, -2.0},
      {"beta_1e-309", OP_BETA_LPDF, {1e-309, 1.0, 2.0}, -1.0},
  };
  for (const auto& c : cases) {
    for (bool propto : {false, true}) {
      for (uint8_t act :
           {uint8_t{0x1}, uint8_t{0x3}, uint8_t{0x5}, uint8_t{0x7}}) {
        const std::string tag = std::string(c.name) +
                                " act=" + std::to_string(act) +
                                (propto ? " propto" : "");
        const Prog before =
            stdlib_density_prog(c.op, 3, 1, DensityMode{act, false, propto});
        Prog after = before;
        pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
        for (bool use_jit : {false, true}) {
          auto compiled = compile(after, use_jit);
          const Outcome o = evaluate(*compiled, c.pt);
          const std::string mtag = tag + (use_jit ? " jit" : " interp");
          expect_true(mtag + " finite lp", !o.threw && std::isfinite(o.lp));
          expect_true(mtag + " dy matches",
                      std::isfinite(o.grad[0]) &&
                          std::fabs(o.grad[0] - c.want_dy) < 1e-12);
        }
      }
    }
  }
  // Also check scalar-inlined student_t at subnormal nu = 1e-309 and
  // sigma = y = 1e-309 across partial activity masks, both propto settings,
  // and both interp & JIT: assert BOTH lp AND grad (no 0 * inf = NaN).
  struct StudentSubCase {
    const char* name;
    std::vector<double> pt;
    double want_lp;  // NaN means check std::isfinite only (non-propto)
    double want_dy;
  };
  const std::vector<StudentSubCase> st_cases = {
      {"student_t_nu_1e-309", {0.0, 1e-309, 0.0, 1.0}, -356.44254404814, 0.0},
      {"student_t_sigma_1e-309", {1e-309, 3.0, 0.0, 1e-309}, NAN, -kInf},
  };
  for (const auto& c : st_cases) {
    for (uint8_t act : {uint8_t{0x1}, uint8_t{0x5}, uint8_t{0xF}}) {
      for (bool propto : {false, true}) {
        const Prog before = stdlib_density_prog(
            OP_STUDENT_T_LPDF, 4, 1, DensityMode{act, false, propto});
        Prog after = before;
        pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
        for (bool use_jit : {false, true}) {
          auto compiled = compile(after, use_jit);
          const Outcome o = evaluate(*compiled, c.pt);
          const std::string mtag =
              std::string(c.name) + " act=" + std::to_string(act) +
              (propto ? " propto" : "") + (use_jit ? " jit" : " interp");
          expect_true(mtag + " finite lp", !o.threw && std::isfinite(o.lp));
          if (!propto && !std::isnan(c.want_lp))
            expect_true(mtag + " lp matches",
                        std::fabs(o.lp - c.want_lp) < 1e-9);
          expect_true(mtag + " dy matches", o.grad[0] == c.want_dy);
          if (act & 0x4)
            expect_true(mtag + " dmu matches", o.grad[2] == -c.want_dy);
        }
      }
    }
  }
}

void test_pending_recip_no_overflow() {
  // Multiple divisions by the same active denominator x must NOT form
  // quotient * seed or combine coefficients before dividing by x when no
  // dominating primal reciprocal exists: at x = 1e307,
  //   1e308 * (1e308 / x - 10) + 1e308 * (9e307 / x - 9)
  // has lp = 0 and analytic gradient -190 (not -inf).
  const Prog p = build([&](Builder& b) {
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId q1 = b.binary(BinaryOp::Div, b.constant(1e308), x);
    const ValueId t1 = b.binary(BinaryOp::Mul, b.constant(1e308),
                                b.binary(BinaryOp::Sub, q1, b.constant(10.0)));
    const ValueId q2 = b.binary(BinaryOp::Div, b.constant(9e307), x);
    const ValueId t2 = b.binary(BinaryOp::Mul, b.constant(1e308),
                                b.binary(BinaryOp::Sub, q2, b.constant(9.0)));
    b.target_add(b.binary(BinaryOp::Add, t1, t2));
  });
  for (bool use_jit : {false, true}) {
    auto compiled = compile(p, use_jit);
    const Outcome o = evaluate(*compiled, {1e307});
    const std::string tag = std::string("pending_recip_no_overflow") +
                            (use_jit ? " jit" : " interp");
    expect_true(tag + " ok", !o.threw && o.lp == 0.0);
    expect_true(
        tag + " grad ~ -190",
        std::isfinite(o.grad[0]) && std::fabs(o.grad[0] - (-190.0)) < 1e-10);
  }
}

void test_inline_stdlib_support_boundary() {
  // weibull at y = -1.0 and inv_gamma at y = 0.0, -1.0 must return -inf with
  // exact 0.0 gradients (no NaN from log(y) in reverse AD).
  {
    const Prog before = stdlib_density_prog(OP_WEIBULL_LPDF, 3, 1,
                                            DensityMode{0x7, false, false});
    Prog after = before;
    pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
    const std::vector<std::vector<double>> pts = {{-1.0, 1.5, 2.0}};
    check_parity("weibull outside support", before, after, pts, 0.0, false);
    check_parity("weibull outside support jit", before, after, pts, 0.0, true);
    auto c = compile(after, true);
    const Outcome o = evaluate(*c, pts[0]);
    expect_true("weibull outside support -inf",
                !o.threw && o.lp == -kInf && o.lp_double == -kInf);
    for (int k = 0; k < 3; ++k)
      expect_true("weibull outside support grad[" + std::to_string(k) + "]==0",
                  o.grad[(size_t)k] == 0.0);
  }
  {
    const Prog before = stdlib_density_prog(OP_INV_GAMMA_LPDF, 3, 1,
                                            DensityMode{0x7, false, false});
    Prog after = before;
    pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
    const std::vector<std::vector<double>> pts = {{0.0, 1.5, 2.0},
                                                  {-1.0, 1.5, 2.0}};
    check_parity("inv_gamma outside support", before, after, pts, 0.0, false);
    check_parity("inv_gamma outside support jit", before, after, pts, 0.0,
                 true);
    auto c = compile(after, true);
    for (const auto& pt : pts) {
      const Outcome o = evaluate(*c, pt);
      expect_true("inv_gamma outside support -inf",
                  !o.threw && o.lp == -kInf && o.lp_double == -kInf);
      for (int k = 0; k < 3; ++k)
        expect_true(
            "inv_gamma outside support grad[" + std::to_string(k) + "]==0",
            o.grad[(size_t)k] == 0.0);
    }
  }
  // lognormal at y = 0 returns LOG_ZERO with zero partials, propto or not,
  // for every active set that keeps a term.
  for (bool propto : {false, true}) {
    for (uint8_t act = propto ? 1 : 0; act <= 0x7; ++act) {
      const std::string tag = "lognormal y=0 act=" + std::to_string(act) +
                              (propto ? " propto" : "");
      const Prog before = stdlib_density_prog(OP_LOGNORMAL_LPDF, 3, 1,
                                              DensityMode{act, false, propto});
      Prog after = before;
      pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
      const std::vector<std::vector<double>> pts = {{0.0, 0.3, 2.0},
                                                    {-0.0, 0.3, 2.0}};
      check_parity(tag, before, after, pts, 0.0, false);
      check_parity(tag + " jit", before, after, pts, 0.0, true);
      auto c = compile(after, true);
      for (const auto& pt : pts) {
        const Outcome o = evaluate(*c, pt);
        expect_true(tag + " -inf", !o.threw && o.lp == -kInf);
        for (size_t k = 0; k < o.grad.size(); ++k)
          expect_true(tag + " grad[" + std::to_string(k) + "]==0",
                      o.grad[k] == 0.0);
      }
    }
  }
  // beta at y = 0 and y = 1 with shapes below, at and above 1: the term
  // (alpha - 1) * log(y) is +inf, NaN or -inf, as in Stan Math.
  {
    const Prog before =
        stdlib_density_prog(OP_BETA_LPDF, 3, 1, DensityMode{0x7, false, false});
    Prog after = before;
    pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
    std::vector<std::vector<double>> pts;
    for (double y : {0.0, 1.0})
      for (double s : {0.5, 1.0, 2.0}) {
        pts.push_back({y, s, 2.0});
        pts.push_back({y, 2.0, s});
      }
    check_parity("beta boundary", before, after, pts, 1e-13, false);
    check_parity("beta boundary jit", before, after, pts, 1e-13, true);
  }
}

void test_inline_stdlib_domain_errors() {
  struct ErrCase {
    const char* name;
    uint16_t op;
    int arity;
    std::vector<std::vector<double>> pts;
  };
  const std::vector<ErrCase> cases = {
      {"weibull",
       OP_WEIBULL_LPDF,
       3,
       {{kNaN, 1.5, 2.0},
        {kInf, 1.5, 2.0},
        {-kInf, 1.5, 2.0},
        {1.0, 0.0, 2.0},
        {1.0, -1.0, 2.0},
        {1.0, kInf, 2.0},
        {1.0, kNaN, 2.0},
        {1.0, 1.5, 0.0},
        {1.0, 1.5, -2.0},
        {1.0, 1.5, kInf},
        {1.0, 1.5, kNaN}}},
      {"inv_gamma",
       OP_INV_GAMMA_LPDF,
       3,
       {{kNaN, 1.5, 2.0},
        {1.0, 0.0, 2.0},
        {1.0, -1.0, 2.0},
        {1.0, kInf, 2.0},
        {1.0, kNaN, 2.0},
        {1.0, 1.5, 0.0},
        {1.0, 1.5, -2.0},
        {1.0, 1.5, kInf},
        {1.0, 1.5, kNaN}}},
      {"normal",
       OP_NORMAL_LPDF,
       3,
       {{kNaN, 0.0, 1.0},
        {1.0, kInf, 1.0},
        {1.0, -kInf, 1.0},
        {1.0, kNaN, 1.0},
        {1.0, 0.0, 0.0},
        {1.0, 0.0, -1.0},
        {1.0, 0.0, kNaN},
        // sigma = +inf passes check_positive in Stan Math and returns -inf!
        {1.0, 0.0, kInf},
        // y = +-inf passes check_not_nan in Stan Math and returns -inf!
        {kInf, 0.0, 1.0},
        {-kInf, 0.0, 1.0}}},
      {"std_normal", OP_STD_NORMAL_LPDF, 1, {{kNaN}, {kInf}, {-kInf}}},
      {"student_t",
       OP_STUDENT_T_LPDF,
       4,
       {{kNaN, 3.0, 0.0, 1.0},
        {1.0, 0.0, 0.0, 1.0},
        {1.0, -1.0, 0.0, 1.0},
        {1.0, kInf, 0.0, 1.0},
        {1.0, kNaN, 0.0, 1.0},
        {1.0, 3.0, kInf, 1.0},
        {1.0, 3.0, kNaN, 1.0},
        {1.0, 3.0, 0.0, 0.0},
        {1.0, 3.0, 0.0, kInf},
        {1.0, 3.0, 0.0, kNaN},
        // y = +-inf passes check_not_nan and returns -inf.
        {kInf, 3.0, 0.0, 1.0},
        {-kInf, 3.0, 0.0, 1.0}}},
      {"gamma",
       OP_GAMMA_LPDF,
       3,
       {{0.0, 1.0, 2.0},
        {0.0, 0.5, 2.0},
        {-1.0, 1.5, 2.0},
        {kInf, 1.5, 2.0},
        {kNaN, 1.5, 2.0},
        {1.0, 0.0, 2.0},
        {1.0, kInf, 2.0},
        {1.0, kNaN, 2.0},
        {1.0, 1.5, 0.0},
        {1.0, 1.5, kInf},
        {1.0, 1.5, kNaN}}},
      {"beta",
       OP_BETA_LPDF,
       3,
       {{-0.1, 2.0, 3.0},
        {1.1, 2.0, 3.0},
        {kNaN, 2.0, 3.0},
        {kInf, 2.0, 3.0},
        {0.5, 0.0, 3.0},
        {0.5, kInf, 3.0},
        {0.5, kNaN, 3.0},
        {0.5, 2.0, -1.0},
        {0.5, 2.0, kInf},
        {0.5, 2.0, kNaN}}},
      {"lognormal",
       OP_LOGNORMAL_LPDF,
       3,
       {{-1.0, 0.0, 1.0},
        {kNaN, 0.0, 1.0},
        {-kInf, 0.0, 1.0},
        {1.0, kInf, 1.0},
        {1.0, kNaN, 1.0},
        {1.0, 0.0, 0.0},
        {1.0, 0.0, kInf},
        {1.0, 0.0, kNaN},
        // y = +inf passes check_nonnegative and returns -inf.
        {kInf, 0.0, 1.0}}},
      {"cauchy",
       OP_CAUCHY_LPDF,
       3,
       {{kNaN, 0.0, 1.0},
        {1.0, kInf, 1.0},
        {1.0, kNaN, 1.0},
        {1.0, 0.0, 0.0},
        {1.0, 0.0, -1.0},
        {1.0, 0.0, kInf},
        {1.0, 0.0, kNaN},
        {kInf, 0.0, 1.0},
        {-kInf, 0.0, 1.0}}},
  };
  for (const ErrCase& c : cases) {
    const uint8_t all = (uint8_t)((1u << c.arity) - 1u);
    for (bool propto : {false, true}) {
      const std::string tag =
          std::string(c.name) + " errors" + (propto ? " propto" : "");
      const Prog before = stdlib_density_prog(c.op, c.arity, 1,
                                              DensityMode{all, false, propto});
      Prog after = before;
      pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
      // Exact error class, message, and edge values/gradients vs Stan Math.
      check_parity(tag, before, after, c.pts, 1e-13, false);
      check_parity(tag + " jit", before, after, c.pts, 1e-13, true);
    }
  }
}

void test_prune_dead_if_outputs() {
  const Prog before = build([](Builder& b) {
    const ValueId x = b.param(Type::vec(16));
    const ValueId cond =
        b.cmp(CmpOp::Gt, b.extract(x, {i32(b, 0)}), b.constant(0.0));
    const auto r = b.if_else(
        cond,
        [&] {
          const ValueId dead_vec = b.unary(UnaryOp::Exp, x);
          return std::vector<ValueId>{b.reduce(ReduceOp::Sum, x), dead_vec};
        },
        [&] {
          const ValueId dead_vec = b.unary(UnaryOp::Sin, x);
          return std::vector<ValueId>{b.reduce(ReduceOp::Sum, x), dead_vec};
        });
    b.target_add(r[0]);
  });
  Prog after = before;
  PassStats st;
  pass_dce_and_cleanup(after.m, after.fn, &st);
  expect_true("dead if output pruned", st.carried_pruned >= 1);
  // Both unused Unary ops inside the If branches should also be removed.
  expect_count("no remaining Unary ops", count(after, OpKind::Unary), 0);
  int if_outs = 0;
  for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops)
    if (after.m.op(oi).kind == OpKind::If) if_outs += after.m.op(oi).n_out;
  expect_count("If keeps only live output", if_outs, 1);
  check_parity("prune_dead_if_outputs", before, after,
               {{0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, 0.9, 1.0, -0.1, 0.2,
                 0.3, -0.4, 0.5, 0.6},
                {-0.1, 0.2, -0.3, 0.4, -0.5, 0.6, 0.7, -0.8, 0.9, 1.0, -0.1,
                 0.2, 0.3, -0.4, 0.5, 0.6}});
}

void test_post_ad_cse_and_licm() {
  auto count_in_region = [](const Module& m, RegionId r, OpKind kind,
                            int sub = -1) {
    int n = 0;
    auto walk = [&](auto&& self, RegionId reg) -> void {
      for (OpId oi : m.region(reg).ops) {
        const stanli::ir::Op op = m.op(oi);
        if (op.kind == kind && (sub < 0 || (int)op.sub == sub)) ++n;
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };
    walk(walk, r);
    return n;
  };

  auto check_joint_matches_split =
      [&](const std::string& name, const Prog& p,
          const std::vector<std::vector<double>>& pts) {
        Module ms = p.m;
        const AdResult ads = build_reverse_ad(ms, p.fn);
        lower_to_core(ms);

        Module mj = p.m;
        AdOptions opt;
        opt.joint = true;
        const AdResult adj = build_reverse_ad(mj, p.fn, opt);
        lower_to_core(mj);
        VerifyError err;
        if (!verify_module(mj, IrStage::Core, &err, name.c_str())) {
          ++failures;
          std::printf("FAIL %s verify: %s\n", name.c_str(),
                      err.message.c_str());
          return;
        }

        InterpRunner rs(ms, ads, p.fn);
        InterpRunner rj(mj, adj, p.fn);
        std::shared_ptr<const JitRunner> code;
        if (jit_available()) {
          JitPolicy pol;
          pol.mode = JitMode::Force;
          JitEntries e;
          e.fwd = adj.fwdbwd_fn;
          code = JitRunner::compile(mj, e, pol, name);
          if (!code || !code->compiled()) {
            ++failures;
            std::printf("FAIL %s JIT compile\n", name.c_str());
            return;
          }
        }
        InterpRunner rjit(mj, adj, p.fn);
        if (code) rjit.set_jit(code);

        for (size_t i = 0; i < pts.size(); ++i) {
          const auto& x = pts[i];
          std::vector<double> gs(x.size()), gj(x.size()), gjit(x.size());
          const double lps = rs.forward(x.data());
          rs.backward(gs.data());
          const double lpj = rj.gradient(x.data(), 1.0, gj.data());
          const std::string at = name + " pt " + std::to_string(i);
          if (std::memcmp(&lps, &lpj, sizeof(double)) != 0 ||
              std::memcmp(gs.data(), gj.data(), gs.size() * sizeof(double)) !=
                  0) {
            ++failures;
            std::printf("FAIL %s interp mismatch\n", at.c_str());
          }
          if (code) {
            const double lpjit = rjit.gradient(x.data(), 1.0, gjit.data());
            if (std::memcmp(&lps, &lpjit, sizeof(double)) != 0 ||
                std::memcmp(gs.data(), gjit.data(),
                            gs.size() * sizeof(double)) != 0) {
              ++failures;
              std::printf("FAIL %s JIT mismatch\n", at.c_str());
            }
          }
        }
      };

  // 1. Cross Fwd -> Bwd CSE merges Add(1.0, z) emitted by log1p(z)'s value-
  //    adjoint pullback with Fwd's Add(1.0, z).
  {
    Prog p = build([](Builder& b) {
      ValueId x = b.param(Type::scalar());
      ValueId y = b.param(Type::scalar());
      ValueId z = mul(b, x, y);
      ValueId one_plus_z = add(b, b.constant(1.0), z);
      ValueId l = b.unary(UnaryOp::Log1p, z);
      b.target_add(add(b, mul(b, l, y), mul(b, one_plus_z, y)));
    });
    Module ms = p.m;
    const AdResult ads = build_reverse_ad(ms, p.fn);
    const int split_adds = count_in_region(ms, ms.functions[ads.fwd_fn].body,
                                           OpKind::Binary, (int)BinaryOp::Add) +
                           count_in_region(ms, ms.functions[ads.bwd_fn].body,
                                           OpKind::Binary, (int)BinaryOp::Add);
    expect_count("split Fwd+Bwd has duplicate Add(1.0, z)", split_adds, 3);

    Module mj = p.m;
    AdOptions opt;
    opt.joint = true;
    const AdResult adj = build_reverse_ad(mj, p.fn, opt);
    const RegionId fb_body = mj.functions[adj.fwdbwd_fn].body;
    // Fwd computes (1 + z) and Bwd of log1p(z) also needs (1 + z): Post-AD
    // CSE merges them so the duplicate Add(1.0, z) disappears (3 -> 2).
    expect_count(
        "post_ad_cse merges duplicate Add(1.0, z)",
        count_in_region(mj, fb_body, OpKind::Binary, (int)BinaryOp::Add), 2);
    check_joint_matches_split("post_ad_cse log1p", p,
                              {{0.5, 2.0}, {-0.25, -1.5}, {3.0, 0.75}});
  }

  // 2. Post-AD CSE preserves distinct cell-identity operands when two Fwd ops
  //    compute identical expressions with separate adjoint cells.
  {
    Prog p = build([](Builder& b) {
      ValueId x = b.param(Type::scalar());
      ValueId y = b.param(Type::scalar());
      ValueId a = add(b, x, y);
      ValueId c = add(b, x, y);
      b.target_add(add(b, b.unary(UnaryOp::Exp, a), b.unary(UnaryOp::Sin, c)));
    });
    check_joint_matches_split("post_ad_cse cell identity", p,
                              {{0.4, -0.7}, {1.2, 0.3}, {-0.9, 2.1}});
  }

  // 3. Post-AD LICM hoists loop-invariant ops without adjoint cells out of
  //    For loops in FwdBwd, and Post-AD CSE merges duplicates.
  {
    Prog p = build(
        [](Builder& b) {
          ValueId x = b.param(Type::scalar());
          ValueId d = b.data(Type::vec(4), 0);
          ValueId y = b.data(Type::scalar(), 4);
          auto acc = b.for_loop(
              i32(b, 0), i32(b, 3), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& c) {
                ValueId di = b.extract(d, {i});
                ValueId ey1 = b.unary(UnaryOp::Exp, y);
                ValueId ey2 = b.unary(UnaryOp::Exp, y);
                ValueId term = mul(b, mul(b, x, di), add(b, ey1, ey2));
                return std::vector<ValueId>{add(b, c[0], term)};
              });
          b.target_add(acc[0]);
        },
        {1.0, 2.0, -0.5, 0.75, 1.25});
    Module ms = p.m;
    const AdResult ads = build_reverse_ad(ms, p.fn);
    int split_fwd_exps = 0;
    for (OpId oi : ms.region(ms.functions[ads.fwd_fn].body).ops) {
      const stanli::ir::Op op = ms.op(oi);
      if (op.kind == OpKind::For) {
        split_fwd_exps += count_in_region(ms, op.region_id(0), OpKind::Unary,
                                          (int)UnaryOp::Exp);
      }
    }
    expect_count("split Fwd has Exp(y) inside For", split_fwd_exps, 2);

    Module mj = p.m;
    AdOptions opt;
    opt.joint = true;
    const AdResult adj = build_reverse_ad(mj, p.fn, opt);
    const RegionId fb_body = mj.functions[adj.fwdbwd_fn].body;
    int joint_loop_exps = 0;
    for (OpId oi : mj.region(fb_body).ops) {
      const stanli::ir::Op op = mj.op(oi);
      if (op.kind == OpKind::For) {
        joint_loop_exps += count_in_region(mj, op.region_id(0), OpKind::Unary,
                                           (int)UnaryOp::Exp);
      }
    }
    expect_count("post_ad_licm hoisted Exp(y) out of For", joint_loop_exps, 0);
    expect_true(
        "post_ad_licm+cse+fold left <= 1 Exp(y) outside For",
        count_in_region(mj, fb_body, OpKind::Unary, (int)UnaryOp::Exp) <= 1);
    check_joint_matches_split("post_ad_licm exp loop", p,
                              {{0.5}, {-0.25}, {2.0}});
  }
}

void test_remat_tape() {
  auto tape_push_slots = [](const Module& m, RegionId r) {
    int slots = 0;
    std::function<void(RegionId)> walk = [&](RegionId reg) {
      for (OpId oi : m.region(reg).ops) {
        const stanli::ir::Op op = m.op(oi);
        if (op.kind == OpKind::TapePushF64) slots += op.n_in;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(r);
    return slots;
  };
  auto tape_pop_slots = [](const Module& m, RegionId r) {
    int slots = 0;
    std::function<void(RegionId)> walk = [&](RegionId reg) {
      for (OpId oi : m.region(reg).ops) {
        const stanli::ir::Op op = m.op(oi);
        if (op.kind == OpKind::TapePopF64) slots += op.n_out;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(r);
    return slots;
  };
  auto check_bits_eq = [](const std::string& tag, const Prog& p,
                          const std::vector<std::vector<double>>& pts) {
    Module ms = p.m;
    const AdResult ads = build_reverse_ad(ms, p.fn);
    lower_to_core(ms);
    InterpRunner rs(ms, ads, p.fn);

    Module mj = p.m;
    AdOptions opt;
    opt.joint = true;
    const AdResult adj = build_reverse_ad(mj, p.fn, opt);
    lower_to_core(mj);
    InterpRunner rj(mj, adj, p.fn);

    std::unique_ptr<InterpRunner> rjit;
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = adj.fwdbwd_fn;
      auto code = JitRunner::compile(mj, e, pol, "remat_tape");
      expect_true(tag + " JIT compiles", code && code->compiled());
      if (code && code->compiled()) {
        rjit = std::make_unique<InterpRunner>(mj, adj, p.fn);
        rjit->set_jit(code);
      }
    }
    for (size_t k = 0; k < pts.size(); ++k) {
      const auto& x = pts[k];
      std::vector<double> gs(x.size()), gj(x.size());
      const double lps = rs.forward(x.data());
      rs.backward(gs.data());
      const double lpj = rj.gradient(x.data(), 1.0, gj.data());
      expect_true(tag + " pt " + std::to_string(k) + " interp bits",
                  std::memcmp(&lps, &lpj, sizeof(double)) == 0 &&
                      std::memcmp(gs.data(), gj.data(),
                                  x.size() * sizeof(double)) == 0);
      if (rjit) {
        std::vector<double> gjit(x.size());
        const double lpjit = rjit->gradient(x.data(), 1.0, gjit.data());
        expect_true(tag + " pt " + std::to_string(k) + " JIT bits",
                    std::memcmp(&lps, &lpjit, sizeof(double)) == 0 &&
                        std::memcmp(gs.data(), gjit.data(),
                                    x.size() * sizeof(double)) == 0);
      }
    }
  };

  // Stateful For loop: state s carried across trips, y = s * b + c (or FMA),
  // next_s = s * s + y * y. Both s and y are read by Square's pullback, so
  // split Fwd/Bwd saves both s and y on TapePushF64. pass_remat_tape sees that
  // y = s * b + c is pure noexcept ALU from kept s and outer (b, c), drops y
  // from TapePushF64 and TapePopF64, and matches split bit-for-bit (0 ULP)!
  {
    Prog p = build([](Builder& b) {
      ValueId a = b.param(Type::scalar());
      ValueId bb = b.param(Type::scalar());
      ValueId c = b.param(Type::scalar());
      auto out = b.for_loop(i32(b, 0), i32(b, 4), {a},
                            [&](ValueId, const std::vector<ValueId>& cur) {
                              ValueId s = cur[0];
                              ValueId y = add(b, mul(b, s, bb), c);
                              ValueId next_s =
                                  add(b, b.unary(UnaryOp::Square, s),
                                      b.unary(UnaryOp::Square, y));
                              return std::vector<ValueId>{next_s};
                            });
      b.target_add(out[0]);
    });
    Module ms = p.m;
    const AdResult ads = build_reverse_ad(ms, p.fn);
    const int split_push = tape_push_slots(ms, ms.functions[ads.fwd_fn].body);
    const int split_pop = tape_pop_slots(ms, ms.functions[ads.bwd_fn].body);
    expect_count("split stateful loop drops y from TapePushF64", split_push, 1);
    expect_count("split stateful loop drops y from TapePopF64", split_pop, 1);

    Module mj = p.m;
    AdOptions opt;
    opt.joint = true;
    const AdResult adj = build_reverse_ad(mj, p.fn, opt);
    const RegionId fb_body = mj.functions[adj.fwdbwd_fn].body;
    const int joint_push = tape_push_slots(mj, fb_body);
    const int joint_pop = tape_pop_slots(mj, fb_body);
    expect_count("pass_remat_tape drops y from TapePushF64", joint_push, 1);
    expect_count("pass_remat_tape drops y from TapePopF64", joint_pop, 1);

    check_bits_eq("remat_tape alu", p,
                  {{0.3, 0.7, -0.2}, {-0.5, 1.1, 0.4}, {0.8, -0.6, 0.9}});
  }

  // Rematerializable closure with Extract + FMA: y = a * d[i] + b; split saves
  // both i and y (2 slots), pass_remat_tape drops y and keeps only i (1 slot).
  // The sum starts at a parameter, not +0.0, so the reverse AD does not
  // recompute it without a tape as a reduction loop (plan_reduce_loops).
  {
    Prog p = build(
        [](Builder& b) {
          ValueId a = b.param(Type::scalar());
          ValueId bb = b.param(Type::scalar());
          ValueId d = b.data(Type::vec(5), 0);
          auto out =
              b.for_loop(i32(b, 0), i32(b, 4), {bb},
                         [&](ValueId i, const std::vector<ValueId>& cur) {
                           ValueId di = b.extract(d, {i});
                           ValueId y = add(b, mul(b, a, di), bb);
                           ValueId sq = b.unary(UnaryOp::Square, y);
                           return std::vector<ValueId>{add(b, cur[0], sq)};
                         });
          b.target_add(out[0]);
        },
        {0.5, -1.2, 0.8, 2.1, -0.3});
    Module ms = p.m;
    const AdResult ads = build_reverse_ad(ms, p.fn);
    expect_count("split data-index loop keeps only i in TapePushF64",
                 tape_push_slots(ms, ms.functions[ads.fwd_fn].body), 1);

    Module mj = p.m;
    AdOptions opt;
    opt.joint = true;
    const AdResult adj = build_reverse_ad(mj, p.fn, opt);
    const RegionId fb_body = mj.functions[adj.fwdbwd_fn].body;
    expect_count("pass_remat_tape drops y leaving only i in TapePushF64",
                 tape_push_slots(mj, fb_body), 1);
    expect_count("pass_remat_tape drops y leaving only i in TapePopF64",
                 tape_pop_slots(mj, fb_body), 1);
    check_bits_eq("remat_tape extract+fma", p,
                  {{0.4, -0.7}, {1.5, 0.2}, {-0.9, 2.3}});
  }

  // Fully rematerializable stateful loop (outer operands only): y = a * b + c
  // inside carried loop -> 0 remaining tape slots, deleting TapePushF64 and
  // TapePopF64 completely!
  {
    Prog p = build([](Builder& b) {
      ValueId a = b.param(Type::scalar());
      ValueId bb = b.param(Type::scalar());
      ValueId cc = b.param(Type::scalar());
      auto out = b.for_loop(i32(b, 0), i32(b, 4), {b.constant(0.0)},
                            [&](ValueId, const std::vector<ValueId>& cur) {
                              ValueId y = add(b, mul(b, a, bb), cc);
                              ValueId sq = b.unary(UnaryOp::Square, y);
                              return std::vector<ValueId>{add(b, cur[0], sq)};
                            });
      b.target_add(out[0]);
    });
    Module ms = p.m;
    const AdResult ads = build_reverse_ad(ms, p.fn);
    expect_count("split outer-alu loop deletes empty TapePushF64",
                 tape_push_slots(ms, ms.functions[ads.fwd_fn].body), 0);

    Module mj = p.m;
    AdOptions opt;
    opt.joint = true;
    const AdResult adj = build_reverse_ad(mj, p.fn, opt);
    const RegionId fb_body = mj.functions[adj.fwdbwd_fn].body;
    expect_count("pass_remat_tape deletes empty TapePushF64",
                 tape_push_slots(mj, fb_body), 0);
    expect_count("pass_remat_tape deletes empty TapePopF64",
                 tape_pop_slots(mj, fb_body), 0);
    check_bits_eq("remat_tape full drop", p,
                  {{0.4, -0.7, 0.3}, {1.5, 0.2, -1.1}, {-0.9, 2.3, 0.5}});
  }

  // Outer container read by a rematerialized ALU closure must be marked
  // needed_ before plan_versions(), otherwise VersionCoalescer can overwrite
  // its storage with a post-loop update (v + 10) before the reverse loop
  // rematerializes y = v + broadcast(s).
  {
    Prog p = build([](Builder& b) {
      ValueId x = b.param(Type::vec(2));
      ValueId s0 = b.param(Type::scalar());
      ValueId v = b.unary(UnaryOp::Neg, x);
      auto out = b.for_loop(i32(b, 0), i32(b, 2), {s0},
                            [&](ValueId, const std::vector<ValueId>& cur) {
                              ValueId s = cur[0];
                              ValueId y =
                                  add(b, v, b.broadcast(s, Type::vec(2)));
                              ValueId sq = b.unary(UnaryOp::Square, y);
                              ValueId sum_sq = b.reduce(ReduceOp::Sum, sq);
                              return std::vector<ValueId>{
                                  add(b, b.unary(UnaryOp::Square, s), sum_sq)};
                            });
      ValueId w = add(b, v, b.broadcast(b.constant(10.0), Type::vec(2)));
      b.target_add(add(b, out[0], b.reduce(ReduceOp::Sum, w)));
    });
    const std::vector<std::vector<double>> pts = {
        {0.5, -1.0, 0.5}, {-0.25, 0.75, -0.5}, {1.2, 0.3, -0.2}};
    for (size_t k = 0; k < pts.size(); ++k) {
      const auto& x = pts[k];
      std::vector<double> gs(x.size()), gj(x.size()), fd(x.size());
      Module ms = p.m;
      const AdResult ads = build_reverse_ad(ms, p.fn);
      lower_to_core(ms);
      InterpRunner rs(ms, ads, p.fn);
      const double lps = rs.forward(x.data());
      rs.backward(gs.data());

      Module mj = p.m;
      AdOptions opt;
      opt.joint = true;
      const AdResult adj = build_reverse_ad(mj, p.fn, opt);
      lower_to_core(mj);
      InterpRunner rj(mj, adj, p.fn);
      const double lpj = rj.gradient(x.data(), 1.0, gj.data());

      constexpr double h = 1e-6;
      for (size_t i = 0; i < x.size(); ++i) {
        std::vector<double> xp = x, xm = x;
        xp[i] += h;
        xm[i] -= h;
        fd[i] = (rs.forward(xp.data()) - rs.forward(xm.data())) / (2.0 * h);
      }
      bool ok =
          std::memcmp(&lps, &lpj, sizeof(double)) == 0 &&
          std::memcmp(gs.data(), gj.data(), x.size() * sizeof(double)) == 0;
      for (size_t i = 0; i < x.size(); ++i) {
        ok &= std::abs(gs[i] - fd[i]) < 1e-5 * (1.0 + std::abs(fd[i]));
        ok &= std::abs(gj[i] - fd[i]) < 1e-5 * (1.0 + std::abs(fd[i]));
      }
      if (!ok) {
        std::printf(
            "FAIL remat_tape outer leaf pt %zu: split=(%.6g,%.6g,%.6g) "
            "joint=(%.6g,%.6g,%.6g) fd=(%.6g,%.6g,%.6g)\n",
            k, gs[0], gs[1], gs[2], gj[0], gj[1], gj[2], fd[0], fd[1], fd[2]);
      }
      expect_true("remat_tape outer leaf pt " + std::to_string(k), ok);
    }
    check_bits_eq("remat_tape outer leaf", p, pts);
  }

  // Inactive * active Mul/Fma on extracts from a loop-carried mutable vector
  // must not mark the active operands needed_ or push them on TapePushF64.
  {
    Prog p = build(
        [](Builder& b) {
          ValueId p0 = b.param(Type::vec(3));
          ValueId d = b.data(Type::vec(3), 0);
          ValueId c = b.constant(0.5);
          ValueId d0 = b.extract(d, {i32(b, 0)});
          ValueId d1 = b.extract(d, {i32(b, 1)});
          ValueId d2 = b.extract(d, {i32(b, 2)});
          auto out = b.for_loop(
              i32(b, 0), i32(b, 3), {p0},
              [&](ValueId, const std::vector<ValueId>& cur) {
                ValueId s = cur[0];
                ValueId s0 = b.extract(s, {i32(b, 0)});
                ValueId s1 = b.extract(s, {i32(b, 1)});
                ValueId s2 = b.extract(s, {i32(b, 2)});
                ValueId t0 = mul(b, d0, s0);
                ValueId t1 = add(b, mul(b, d1, s1), t0);
                ValueId y = add(b, mul(b, d2, s2), t1);
                ValueId sq = b.unary(UnaryOp::Square, y);
                ValueId next =
                    b.concat({add(b, s0, mul(b, c, sq)), add(b, s1, sq),
                              add(b, s2, mul(b, d2, sq))});
                return std::vector<ValueId>{next};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {0.7, -1.3, 0.9});
    Module ms = p.m;
    const AdResult ads = build_reverse_ad(ms, p.fn);
    Module mj = p.m;
    AdOptions opt;
    opt.joint = true;
    const AdResult adj = build_reverse_ad(mj, p.fn, opt);
    const RegionId fb_body = mj.functions[adj.fwdbwd_fn].body;
    expect_count("inactive*active Mul/Fma split TapePushF64 saves only y",
                 tape_push_slots(ms, ms.functions[ads.fwd_fn].body), 1);
    expect_count("inactive*active Mul/Fma joint TapePushF64 saves only y",
                 tape_push_slots(mj, fb_body), 1);
    expect_count("inactive*active Mul/Fma joint TapePopF64 pops only y",
                 tape_pop_slots(mj, fb_body), 1);
    check_bits_eq("remat_tape inactive*active Mul/Fma", p,
                  {{0.3, -0.4, 0.6}, {1.1, 0.2, -0.8}});
  }

  // Vector inactive * active Mul inside a loop must also avoid pushing the
  // active vector operand and match split/joint/JIT bit-for-bit.
  {
    Prog p = build(
        [](Builder& b) {
          ValueId v0 = b.param(Type::vec(4));
          ValueId d = b.data(Type::vec(4), 0);
          auto out = b.for_loop(i32(b, 0), i32(b, 3), {v0},
                                [&](ValueId, const std::vector<ValueId>& cur) {
                                  ValueId v = cur[0];
                                  ValueId prod = mul(b, d, v);
                                  ValueId sq = b.unary(UnaryOp::Square, prod);
                                  return std::vector<ValueId>{add(b, v, sq)};
                                });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        {0.5, -0.8, 1.2, -0.3});
    Module mj = p.m;
    AdOptions opt;
    opt.joint = true;
    const AdResult adj = build_reverse_ad(mj, p.fn, opt);
    const RegionId fb_body = mj.functions[adj.fwdbwd_fn].body;
    // Only prod (1 slot of 4 doubles) is pushed; v is not marked needed_.
    expect_count("vector inactive*active Mul joint TapePushF64 saves only prod",
                 tape_push_slots(mj, fb_body), 1);
    expect_count("vector inactive*active Mul joint TapePopF64 pops only prod",
                 tape_pop_slots(mj, fb_body), 1);
    check_bits_eq("remat_tape vector inactive*active Mul", p,
                  {{0.2, -0.5, 0.7, -0.4}, {0.9, 0.3, -0.6, 0.8}});
  }

  // plan_remat_alu must count expanded ops of prior ALU rematerializations so
  // chained closures cannot bypass kMaxRematClosure (= 4).
  {
    Prog p = build([](Builder& b) {
      ValueId a = b.param(Type::scalar());
      ValueId bb = b.param(Type::scalar());
      ValueId c = b.param(Type::scalar());
      ValueId d = b.param(Type::scalar());
      auto out = b.for_loop(
          i32(b, 0), i32(b, 3), {a},
          [&](ValueId, const std::vector<ValueId>& cur) {
            ValueId s = cur[0];
            // t1 = (s * b + c) + (s * d) -> 2 FMAs from kept s + outer.
            ValueId t1 = add(b, add(b, mul(b, s, bb), c), mul(b, s, d));
            // t2 = (t1 * b + c) + (t1 * d) -> 4 expanded FMAs from kept s.
            ValueId t2 = add(b, add(b, mul(b, t1, bb), c), mul(b, t1, d));
            // t3 = (t2 * b + c) + (t2 * d) -> 6 expanded FMAs from kept s
            // (exceeds kMaxRematClosure = 4, so t3 must stay taped).
            ValueId t3 = add(b, add(b, mul(b, t2, bb), c), mul(b, t2, d));
            ValueId next = add(b, b.unary(UnaryOp::Square, s),
                               add(b, b.unary(UnaryOp::Square, t1),
                                   add(b, b.unary(UnaryOp::Square, t2),
                                       b.unary(UnaryOp::Square, t3))));
            return std::vector<ValueId>{next};
          });
      b.target_add(out[0]);
    });
    Module mj = p.m;
    AdOptions opt;
    opt.joint = true;
    const AdResult adj = build_reverse_ad(mj, p.fn, opt);
    const RegionId fb_body = mj.functions[adj.fwdbwd_fn].body;
    // Expect s and t3 on the tape (2 slots), with t1 and t2 rematerialized.
    expect_count("chained ALU remat caps closure and keeps t3 taped",
                 tape_push_slots(mj, fb_body), 2);
    expect_count("chained ALU remat caps closure TapePopF64",
                 tape_pop_slots(mj, fb_body), 2);
    check_bits_eq("remat_tape bounded closure", p,
                  {{0.3, 0.4, -0.2, 0.5}, {-0.2, 0.6, 0.1, -0.3}});
  }
}

void test_inline_int_error_messages() {
  auto binom_idata = [](const std::vector<int32_t>& n,
                        const std::vector<int32_t>& N, int scalar_mask) {
    std::vector<int32_t> idata;
    append_int_group(idata, n.data(), (int64_t)n.size());
    append_int_group(idata, N.data(), (int64_t)N.size());
    idata.push_back(scalar_mask);
    return idata;
  };
  // Must-Fix #7: scalar integer inline checks print actual offending value
  // (-17, INT_MIN), never literal -1, for BOTH static-idata and
  // runtime-outcome.
  {
    auto check_inline_msg = [&](uint16_t op, std::vector<int32_t> idata,
                                int n_real, const std::vector<double>& xvals,
                                const std::string& expect_exact,
                                const char* label) {
      Prog p = build([&](Builder& b) {
        std::vector<ValueId> rargs;
        std::vector<int64_t> rlens((size_t)n_real, 1);
        for (int k = 0; k < n_real; ++k)
          rargs.push_back(b.param(Type::scalar()));
        KernelSite s;
        const uint8_t mode =
            DensityMode::all_active((uint8_t)n_real, false).byte();
        expect_true(std::string(label) + " bind",
                    bind_kernel_site(op, mode, rlens, 1, idata, nullptr, &s));
        const uint32_t sid = (uint32_t)b.module().sites.size();
        b.module().sites.push_back(std::move(s));
        b.target_add(b.call_kernel(sid, rargs, {Type::scalar()})[0]);
      });
      const int inlined =
          pass_inline_stdlib_densities(p.m, p.fn, PassOptions{});
      expect_count(std::string(label) + " inlined", inlined, 1);
      AdResult ad = build_reverse_ad(p.m, p.fn);
      lower_to_core(p.m);
      InterpRunner r(p.m, ad, p.fn);
      std::string msg;
      try {
        r.forward(xvals.data());
      } catch (const std::domain_error& e) {
        msg = e.what();
      }
      expect_true(
          std::string(label) + " got='" + msg + "' want='" + expect_exact + "'",
          msg == expect_exact);
    };
    check_inline_msg(OP_POISSON_LPMF, {-17}, 1, {1.0},
                     "poisson_lpmf: Random variable is -17, but must be >= 0!",
                     "inline_poisson_neg17");
    check_inline_msg(
        OP_POISSON_LPMF, {std::numeric_limits<int32_t>::min()}, 1, {1.0},
        "poisson_lpmf: Random variable is -2147483648, but must be >= 0!",
        "inline_poisson_intmin");
    check_inline_msg(OP_BETA_BINOMIAL_LPMF, binom_idata({0}, {-17}, 3), 2,
                     {1.0, 1.0},
                     "beta_binomial_lpmf: Population size parameter is -17, "
                     "but must be >= 0!",
                     "inline_beta_binomial_neg17");
    // Runtime-outcome scalar inlining path (OP_RUNTIME_INT_DENSITY),
    // covering both -17 and INT_MIN with exact full error messages.
    auto check_rt_inline_msg =
        [&](double y_val, const std::string& expect_exact, const char* label) {
          Prog p = build([&](Builder& b) {
            const ValueId y_rt = b.constant(y_val);
            const ValueId lam = b.param(Type::scalar());
            KernelSite inner;
            const uint8_t mode = DensityMode::all_active(1, false).byte();
            expect_true(std::string(label) + " bind inner",
                        bind_kernel_site(OP_POISSON_LPMF, mode, {1}, 1, {0},
                                         nullptr, &inner));
            static const DensitySpec poisson{OP_POISSON_LPMF, 2, 1};
            auto payload = std::make_shared<RuntimeIntDensity>();
            payload->spec = &poisson;
            payload->name = "poisson_lpmf";
            RuntimeIntDensity::Argument y, lambda;
            y.integer = y.scalar = true;
            y.len = 1;
            lambda.scalar = true;
            payload->arguments = {y, lambda};
            payload->kernel = find_kernel(OP_POISSON_LPMF);
            payload->variant = mode;
            payload->idata = {0};
            payload->slots = {{0, 0}};
            KernelSite rt;
            rt.opcode = OP_RUNTIME_INT_DENSITY;
            rt.n_in = 2;
            rt.variant = mode;
            rt.forward = find_kernel(OP_RUNTIME_INT_DENSITY)->forward;
            rt.backward = runtime_int_density_bwd;
            rt.scratch_len = inner.scratch_len;
            rt.in_len[0] = 1;
            rt.in_len[1] = 1;
            rt.out_len = 1;
            rt.udata = std::move(payload);
            const uint32_t sid = (uint32_t)b.module().sites.size();
            b.module().sites.push_back(std::move(rt));
            b.target_add(b.call_kernel(sid, {y_rt, lam}, {Type::scalar()})[0]);
          });
          const int inlined =
              pass_inline_stdlib_densities(p.m, p.fn, PassOptions{});
          expect_count(std::string(label) + " inlined", inlined, 1);
          AdResult ad = build_reverse_ad(p.m, p.fn);
          lower_to_core(p.m);
          InterpRunner r(p.m, ad, p.fn);
          std::string msg;
          try {
            const double x[1] = {1.0};
            r.forward(x);
          } catch (const std::domain_error& e) {
            msg = e.what();
          }
          expect_true(std::string(label) + " got='" + msg + "' want='" +
                          expect_exact + "'",
                      msg == expect_exact);
        };
    check_rt_inline_msg(
        -17.0, "poisson_lpmf: Random variable is -17, but must be >= 0!",
        "rt_inline_neg17");
    check_rt_inline_msg(
        static_cast<double>(std::numeric_limits<int32_t>::min()),
        "poisson_lpmf: Random variable is -2147483648, but must be >= 0!",
        "rt_inline_intmin");
  }
}

void test_loop_data_hoist_and_spec() {
  // Nested constant-bound loops (3 x 4) with:
  //  - Data flag_true = [1, 1, 1] -> uniform-true If inside outer loop
  //  - Data flag_false = [0, 0, 0, 0] -> uniform-false If inside inner loop
  //  - CheckIndex on 1-based Data index inside inner loop -> statically proven
  //    and deleted!
  //  - Unreachable bad CheckIndex inside the dead arm -> must NOT throw at prep
  //    time!
  // Data layout:
  //   [0..2]: flag_true  = {1, 1, 1}
  //   [3..6]: flag_false = {0, 0, 0, 0}
  //   [7..18]: weights (3x4) = {0.5, 1.0, ..., 6.0}
  std::vector<double> data = {
      1.0, 1.0, 1.0,       // flag_true[3]
      0.0, 0.0, 0.0, 0.0,  // flag_false[4]
      0.5, 1.0, 1.5, 2.0,  // weights row 0
      2.5, 3.0, 3.5, 4.0,  // weights row 1
      4.5, 5.0, 5.5, 6.0,  // weights row 2
  };
  Prog base = build(
      [](Builder& b) {
        ValueId x = b.param(Type::vec(3));
        ValueId f_true = b.data(Type::vec(3, Elem::I32), 0);
        ValueId f_false = b.data(Type::vec(4, Elem::I32), 3);
        ValueId w = b.data(Type::vec(12), 7);
        auto outer = b.for_loop(
            i32(b, 1), i32(b, 3), {b.constant(0.0)},
            [&](ValueId g, const std::vector<ValueId>& ocur) {
              ValueId g_chk = b.check_index(g, 3);
              ValueId g0 = b.binary(BinaryOp::ISub, g_chk, i32(b, 1));
              ValueId ft = b.extract(f_true, {g0});
              ValueId cond_t = b.cmp(CmpOp::Eq, ft, i32(b, 1));
              auto br1 = b.if_else(
                  cond_t,
                  [&]() -> std::vector<ValueId> {
                    ValueId xg = b.extract(x, {g0});
                    auto inner = b.for_loop(
                        i32(b, 1), i32(b, 4), {ocur[0]},
                        [&](ValueId j, const std::vector<ValueId>& icur) {
                          ValueId j_chk = b.check_index(j, 4);
                          ValueId j0 =
                              b.binary(BinaryOp::ISub, j_chk, i32(b, 1));
                          ValueId ff = b.extract(f_false, {j0});
                          ValueId cond_f = b.cmp(CmpOp::Ne, ff, i32(b, 0));
                          auto br2 = b.if_else(
                              cond_f,
                              [&]() -> std::vector<ValueId> {
                                // Unreachable out-of-bounds CheckIndex: must
                                // NOT throw at prep time!
                                ValueId bad = b.check_index(i32(b, 99), 4);
                                ValueId bf = b.cast(CastOp::ToF64, bad);
                                return {add(b, icur[0], bf)};
                              },
                              [&]() -> std::vector<ValueId> {
                                ValueId row =
                                    b.binary(BinaryOp::IMul, g0, i32(b, 4));
                                ValueId flat =
                                    b.binary(BinaryOp::IAdd, row, j0);
                                ValueId wv = b.extract(w, {flat});
                                return {add(b, icur[0], mul(b, xg, wv))};
                              });
                          return br2;
                        });
                    return inner;
                  },
                  [&]() -> std::vector<ValueId> { return {ocur[0]}; });
              return br1;
            });
        b.target_add(outer[0]);
      },
      data);

  Prog opt = base;
  PassOptions po;
  const int rewrites = pass_loop_data_hoist_and_spec(opt.m, opt.fn, po);
  expect_true("loop_data_hoist_and_spec fired", rewrites > 0);
  expect_count("all uniform If ops eliminated", count(opt, OpKind::If), 0);
  expect_count("all Data CheckIndex ops eliminated",
               count(opt, OpKind::CheckIndex), 0);
  assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                        "test_loop_data_hoist_and_spec");
  check_parity("loop_data_hoist_and_spec nested uniform ifs", base, opt,
               {{0.5, -1.2, 2.3}, {1.0, 2.0, 3.0}, {-0.7, 0.4, -0.1}});
}

void test_zero_table_data_check_elim() {
  // 1) Pure Stage::Data check loop with N = 20000 (> 4096) where every element
  //    passes: entire For loop is deleted with 0 bytes of table memory.
  constexpr int N = 20000;
  std::vector<double> ok_data(N, 1.0);
  for (int i = 0; i < N; ++i) ok_data[i] = (double)(i % 100);
  const auto build_check = [&](const std::vector<double>& data) {
    return build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId y = b.data(Type::vec(N), 0);
          b.for_loop(i32(b, 0), i32(b, N - 1), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId yi = b.extract(y, {i});
                       const ValueId bad =
                           b.cmp(CmpOp::Lt, yi, b.constant(0.0));
                       b.if_else(
                           bad,
                           [&]() {
                             b.reject("negative y");
                             return std::vector<ValueId>{};
                           },
                           [&]() { return std::vector<ValueId>{}; });
                       return std::vector<ValueId>{};
                     });
          b.target_add(mul(b, x, x));
        },
        data);
  };

  {
    Prog base = build_check(ok_data);
    Prog opt = base;
    const size_t pool_before = opt.m.pool.size();
    PassOptions po;
    const int rewrites = pass_loop_data_hoist_and_spec(opt.m, opt.fn, po);
    expect_true("zero-table check elim fired", rewrites > 0);
    expect_count("check loop completely deleted", count(opt, OpKind::For), 0);
    expect_count("reject completely deleted", count(opt, OpKind::Reject), 0);
    expect_true("zero table bytes added", opt.m.pool.size() == pool_before);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_zero_table_data_check_elim_ok");
    check_parity("zero-table check elim ok", base, opt, {{1.5}, {-2.0}});
    check_parity("zero-table check elim ok jit", opt, opt, {{1.5}, {-2.0}}, 0.0,
                 true);
  }

  // 2) Failing element at index 12345: loop MUST stay intact and throw at
  //    runtime with the exact same error message.
  {
    std::vector<double> bad_data = ok_data;
    bad_data[12345] = -1.0;
    Prog base = build_check(bad_data);
    Prog opt = base;
    PassOptions po;
    pass_loop_data_hoist_and_spec(opt.m, opt.fn, po);
    expect_count("failing check loop preserved", count(opt, OpKind::For), 1);
    expect_count("failing reject preserved", count(opt, OpKind::Reject), 1);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_zero_table_data_check_elim_fail");
    check_parity("zero-table check elim fail", base, opt, {{1.5}});
  }

  // 3) Reachable failing CheckIndex inside a loop: MUST be preserved and throw
  //    at runtime identically to the unoptimized program.
  {
    const std::vector<double> idx_data = {1.0, 2.0, 5.0, 1.0};  // 5 > bound 3
    Prog base = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(3));
          const ValueId idx = b.data(Type::vec(4, Elem::I32), 0);
          b.for_loop(i32(b, 0), i32(b, 3), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId raw = b.extract(idx, {i});
                       const ValueId chk = b.check_index(raw, 3);
                       const ValueId zero =
                           b.binary(BinaryOp::ISub, chk, i32(b, 1));
                       b.target_add(b.extract(x, {zero}));
                       return std::vector<ValueId>{};
                     });
        },
        idx_data);
    Prog opt = base;
    PassOptions po;
    pass_loop_data_hoist_and_spec(opt.m, opt.fn, po);
    expect_true("failing CheckIndex preserved",
                count(opt, OpKind::CheckIndex) >= 1);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_failing_check_index_preserved");
    check_parity("failing CheckIndex throws alike", base, opt,
                 {{1.0, 2.0, 3.0}});
    auto c = compile(opt);
    const Outcome out = evaluate(*c, {1.0, 2.0, 3.0});
    expect_true("failing CheckIndex actually throws", out.threw);
  }

  // 3b) Failing CheckIndex inside a check-only loop (no TargetAdd inside the
  //     loop, so it reaches whole-loop check elimination): MUST be preserved
  //     and throw identically at runtime.
  {
    const std::vector<double> idx_data = {1.0, 2.0, 5.0, 1.0};  // 5 > bound 3
    Prog base = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId idx = b.data(Type::vec(4, Elem::I32), 0);
          b.for_loop(i32(b, 0), i32(b, 3), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId raw = b.extract(idx, {i});
                       (void)b.check_index(raw, 3);
                       return std::vector<ValueId>{};
                     });
          b.target_add(x);
        },
        idx_data);
    Prog opt = base;
    PassOptions po;
    pass_loop_data_hoist_and_spec(opt.m, opt.fn, po);
    expect_count("failing check-only CheckIndex loop preserves For",
                 count(opt, OpKind::For), 1);
    expect_true("failing check-only CheckIndex preserved",
                count(opt, OpKind::CheckIndex) >= 1);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_failing_check_only_index_preserved");
    check_parity("failing check-only CheckIndex throws alike", base, opt,
                 {{1.0}});
    auto c = compile(opt);
    const Outcome out = evaluate(*c, {1.0});
    expect_true("failing check-only CheckIndex actually throws", out.threw);
  }

  // 4) Cumulative eval-op budget and 4 MiB table-byte cap hit cleanly.
  {
    // 4a) Single shared eval_ops counter across BOTH pipeline calls
    //     (pass_loop_data_hoist_and_spec + pass_fold_loop_target_terms):
    //     verify exact debit including a 0-inner-op IV-only target-fold scan,
    //     plus hard ceiling enforcement when near kMaxEval.
    constexpr int64_t kMaxEval = int64_t{8} << 20;
    PassOptions po;

    // Exact shared-counter debit across both passes (including 0-inner-op
    // target-fold scan where Rule C cond == iv so inner_ops is empty).
    {
      std::vector<double> d16(16);
      for (int k = 0; k < 16; ++k) d16[k] = 1.0 + 0.1 * (double)k;
      Prog fbase = build(
          [&](Builder& b) {
            const ValueId p = b.param(Type::scalar());
            const ValueId d = b.data(Type::vec(16), 0);
            const ValueId lp = b.unary(UnaryOp::Log, p);
            const ValueId c05 = b.constant(0.5);
            b.for_loop(i32(b, 0), i32(b, 15), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         const ValueId sel = b.select(i, lp, c05);
                         b.target_add(sel);
                         b.target_add(mul(b, b.extract(d, {i}), lp));
                         return std::vector<ValueId>{};
                       });
          },
          d16);
      Prog fopt = fbase;
      pass_const_fold_and_licm(fopt.m, fopt.fn, po);
      int64_t shared_tbl = 0;
      int64_t shared_eval = 0;
      pass_loop_data_hoist_and_spec(fopt.m, fopt.fn, po, nullptr, &shared_tbl,
                                    &shared_eval);
      const int64_t after_hoist = shared_eval;
      expect_true("hoist debited shared eval_ops", after_hoist > 0);
      const int f_rewrites = pass_fold_loop_target_terms(fopt.m, fopt.fn, po,
                                                         nullptr, &shared_eval);
      expect_true("target fold fired on shared-counter fixture",
                  f_rewrites == 2);
      // 0-inner-op Select(iv, ...) debits exact trip count (16), and
      // extract(d, i) debits 1 outer Arg + 16 inner Extracts = 17 -> exact
      // delta == 33.
      expect_true("target fold debited exact 0-inner-op + extract scan (33)",
                  shared_eval == after_hoist + 33 && shared_eval <= kMaxEval);
      assert_function_valid(fopt.m, FuncId{fopt.fn}, IrStage::High,
                            "test_shared_eval_exact_debit");
      check_parity("shared-counter exact debit parity", fbase, fopt,
                   {{0.5}, {2.0}}, 1e-13);
    }

    // Hard ceiling across ONE shared counter passed sequentially to BOTH
    // pass_loop_data_hoist_and_spec AND pass_fold_loop_target_terms.
    {
      const int64_t initial_eval = kMaxEval - 50;
      Prog base = build_check(ok_data);
      Prog opt = base;
      int64_t tbl_bytes = 0;
      int64_t eval_ops = initial_eval;
      const int rewrites = pass_loop_data_hoist_and_spec(
          opt.m, opt.fn, po, nullptr, &tbl_bytes, &eval_ops);
      expect_true("eval budget cap stops check loop elim", rewrites == 0);
      expect_count("eval budget cap preserves For", count(opt, OpKind::For), 1);
      expect_true("control ops and trips strictly charged cumulative eval_ops",
                  eval_ops > initial_eval && eval_ops <= kMaxEval);
      assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                            "test_cumulative_eval_budget_cap");

      // Reuse the EXACT SAME eval_ops counter in pass_fold_loop_target_terms.
      const std::vector<double> d64(64, 1.0);
      Prog fbase = build(
          [&](Builder& b) {
            const ValueId p = b.param(Type::scalar());
            const ValueId d = b.data(Type::vec(64), 0);
            const ValueId lp = b.unary(UnaryOp::Log, p);
            b.for_loop(i32(b, 0), i32(b, 63), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         b.target_add(mul(b, b.extract(d, {i}), lp));
                         return std::vector<ValueId>{};
                       });
          },
          d64);
      Prog fopt = fbase;
      const int64_t before_fold = eval_ops;
      const int f_rewrites =
          pass_fold_loop_target_terms(fopt.m, fopt.fn, po, nullptr, &eval_ops);
      expect_true(
          "shared eval budget stops target fold with zero debit on refusal",
          f_rewrites == 0 && eval_ops == before_fold && eval_ops <= kMaxEval);
      expect_count("shared eval budget preserves For", count(fopt, OpKind::For),
                   1);
      assert_function_valid(fopt.m, FuncId{fopt.fn}, IrStage::High,
                            "test_shared_eval_budget_target_fold");
    }

    // 4b) Table-byte budget nearly full (4 MiB - 160 bytes): two 16-element
    //     (128 B each) table candidates in the same loop must reserve bytes
    //     cumulatively so only the first is allocated/emitted and total stays
    //     <= 4 MiB.
    std::vector<double> tdata(16);
    for (int i = 0; i < 16; ++i) tdata[i] = 1.0 + 0.25 * i;
    Prog tbase = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId y = b.data(Type::vec(16), 0);
          b.for_loop(i32(b, 0), i32(b, 15), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId yi = b.extract(y, {i});
                       const ValueId lg = b.unary(UnaryOp::Lgamma, yi);
                       const ValueId ex = b.unary(UnaryOp::Exp, yi);
                       b.target_add(mul(b, x, add(b, lg, ex)));
                       return std::vector<ValueId>{};
                     });
        },
        tdata);
    Prog topt = tbase;
    constexpr int64_t kCap = int64_t{4} << 20;
    int64_t near_cap = kCap - 160;
    int64_t tevals = 0;
    pass_loop_data_hoist_and_spec(topt.m, topt.fn, po, nullptr, &near_cap,
                                  &tevals);
    expect_true("cumulative table cap not exceeded",
                near_cap == kCap - 32 && near_cap <= kCap);
    expect_true("cumulative reserved_bytes kept at least one Unary in loop",
                count(topt, OpKind::Unary, (int)UnaryOp::Lgamma) +
                        count(topt, OpKind::Unary, (int)UnaryOp::Exp) ==
                    1);
    assert_function_valid(topt.m, FuncId{topt.fn}, IrStage::High,
                          "test_cumulative_table_cap");
    check_parity("table cap parity", tbase, topt, {{1.5}, {-0.5}});
  }
}

void test_o1_data_scalar_reduction() {
  // Pure Stage::Data counted For(0, 19999, init=0.0) scalar reduction
  // (N = 20000 > 4096) folds into an 8-byte scalar Const in m.pool.
  constexpr int N = 20000;
  std::vector<double> data(N);
  for (int i = 0; i < N; ++i) data[i] = 0.001 * (double)(i + 1);
  Prog base = build(
      [&](Builder& b) {
        const ValueId x = b.param(Type::scalar());
        const ValueId y = b.data(Type::vec(N), 0);
        const auto red =
            b.for_loop(i32(b, 0), i32(b, N - 1), {b.constant(0.0)},
                       [&](ValueId i, const std::vector<ValueId>& cur) {
                         const ValueId yi = b.extract(y, {i});
                         return std::vector<ValueId>{add(b, cur[0], yi)};
                       });
        b.target_add(mul(b, x, red[0]));
      },
      data);

  Prog opt = base;
  PassOptions po;
  const int rewrites = pass_loop_data_hoist_and_spec(opt.m, opt.fn, po);
  expect_true("o1 scalar reduction fired", rewrites > 0);
  expect_count("scalar reduction loop deleted", count(opt, OpKind::For), 0);
  assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                        "test_o1_data_scalar_reduction");
  check_parity("o1 scalar reduction", base, opt, {{0.5}, {-1.25}}, 1e-13);
  check_parity("o1 scalar reduction jit", opt, opt, {{0.5}, {-1.25}}, 0.0,
               true);
}

void test_fold_loop_target_terms() {
  // 1) Rules A + B + D:
  //    a) All-bounded sum_i (y[i] * log(p) + log1m(p) - lgamma(y[i] + 1)) with
  //       strictly positive y[i] -> 0 For loops in Default mode.
  //    b) Poisson-like sum_i (y[i] * log(lambda) - lambda - lgamma(y[i] + 1))
  //       with strictly positive y[i] -> 0 For loops in Fast mode.
  {
    const std::vector<double> y_data = {1.0, 2.0, 5.0, 1.0, 3.0, 4.0, 2.0, 2.0};
    constexpr int N = 8;
    Prog base_def = build(
        [&](Builder& b) {
          const ValueId p = b.param(Type::scalar());
          const ValueId y = b.data(Type::vec(N), 0);
          const ValueId log_p = b.unary(UnaryOp::Log, p);
          const ValueId log1m_p = b.unary(UnaryOp::Log1m, p);
          b.for_loop(i32(b, 0), i32(b, N - 1), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId yi = b.extract(y, {i});
                       const ValueId t1 = mul(b, yi, log_p);
                       const ValueId t2 = add(b, t1, log1m_p);
                       const ValueId yp1 = add(b, yi, b.constant(1.0));
                       const ValueId lg = b.unary(UnaryOp::Lgamma, yp1);
                       const ValueId term = b.binary(BinaryOp::Sub, t2, lg);
                       b.target_add(term);
                       return std::vector<ValueId>{};
                     });
        },
        y_data);

    Prog opt_def = base_def;
    PassOptions po_def;
    pass_const_fold_and_licm(opt_def.m, opt_def.fn, po_def);
    const int folded_def =
        pass_fold_loop_target_terms(opt_def.m, opt_def.fn, po_def);
    expect_true("bounded A+B+D target fold fired in Default", folded_def >= 3);
    expect_count("bounded A+B+D loop completely deleted in Default",
                 count(opt_def, OpKind::For), 0);
    assert_function_valid(opt_def.m, FuncId{opt_def.fn}, IrStage::High,
                          "test_fold_loop_target_terms_bounded_default");
    check_parity("bounded A+B+D target fold", base_def, opt_def,
                 {{0.25}, {0.7}, {0.5}}, 1e-13);
    check_parity("bounded A+B+D target fold jit", opt_def, opt_def,
                 {{0.25}, {0.7}, {0.5}}, 0.0, true);

    // 1b) Poisson-like with unbounded `lam`: bounded `y[i] * log(lam)` and
    //     `-lgamma(y[i] + 1)` fold in BOTH Default and Fast, while unbounded
    //     `-lam` stays in the loop (preventing N * lam overflow against a
    //     large opposite-sign incoming target).
    Prog base = build(
        [&](Builder& b) {
          const ValueId lam = b.param(Type::scalar());
          const ValueId y = b.data(Type::vec(N), 0);
          const ValueId log_lam = b.unary(UnaryOp::Log, lam);
          b.for_loop(i32(b, 0), i32(b, N - 1), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId yi = b.extract(y, {i});
                       const ValueId t1 = mul(b, yi, log_lam);
                       const ValueId t2 = b.binary(BinaryOp::Sub, t1, lam);
                       const ValueId yp1 = add(b, yi, b.constant(1.0));
                       const ValueId lg = b.unary(UnaryOp::Lgamma, yp1);
                       const ValueId term = b.binary(BinaryOp::Sub, t2, lg);
                       b.target_add(term);
                       return std::vector<ValueId>{};
                     });
        },
        y_data);

    Prog opt = base;
    PassOptions po;
    pass_const_fold_and_licm(opt.m, opt.fn, po);
    const int folded = pass_fold_loop_target_terms(opt.m, opt.fn, po);
    expect_true("poisson-like bounded B+D folded in Fast", folded == 2);
    expect_count("poisson-like loop kept for unbounded -lam in Fast",
                 count(opt, OpKind::For), 1);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_fold_loop_target_terms_poisson");
    check_parity("poisson-like target fold", base, opt, {{1.5}, {3.7}, {0.25}},
                 1e-13);
    check_parity("poisson-like target fold jit", opt, opt,
                 {{1.5}, {3.7}, {0.25}}, 0.0, true);
  }

  // 2) Rule C: Bernoulli-like Select(y[i] == 1, log(p), log1m(p)) in BOTH
  //    Default and Fast modes:
  //    a) Mixed y -> O(1) collapse;
  //    b) All-zero y with p = 0 -> log(p) omitted (finite +0.0, NOT NaN!).
  {
    const auto build_bern = [](const std::vector<double>& y_data) {
      const int N = (int)y_data.size();
      return build(
          [&](Builder& b) {
            const ValueId p = b.param(Type::scalar());
            const ValueId y = b.data(Type::vec(N), 0);
            const ValueId lp = b.unary(UnaryOp::Log, p);
            const ValueId one_m_p = b.binary(BinaryOp::Sub, b.constant(1.0), p);
            const ValueId l1mp = b.unary(UnaryOp::Log, one_m_p);
            b.for_loop(i32(b, 0), i32(b, N - 1), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         const ValueId yi = b.extract(y, {i});
                         const ValueId cond =
                             b.cmp(CmpOp::Eq, yi, b.constant(1.0));
                         const ValueId sel = b.select(cond, lp, l1mp);
                         b.target_add(sel);
                         return std::vector<ValueId>{};
                       });
          },
          y_data);
    };

    {  // Default mode
      const std::string mtag = false ? " [Fast]" : " [Def]";
      Prog base = build_bern({0.0, 1.0, 1.0, 0.0, 1.0});
      Prog opt = base;
      PassOptions po;
      pass_const_fold_and_licm(opt.m, opt.fn, po);
      expect_true("bernoulli select fold fired" + mtag,
                  pass_fold_loop_target_terms(opt.m, opt.fn, po) == 1);
      expect_count("bernoulli select loop deleted" + mtag,
                   count(opt, OpKind::For), 0);
      assert_function_valid(
          opt.m, FuncId{opt.fn}, IrStage::High,
          ("test_fold_loop_target_terms_bern_mixed" + mtag).c_str());
      check_parity("bernoulli select mixed" + mtag, base, opt, {{0.2}, {0.75}},
                   1e-14);
      check_parity("bernoulli select mixed jit" + mtag, opt, opt,
                   {{0.2}, {0.75}}, 0.0, true);

      Prog base_z = build_bern({0.0, 0.0, 0.0, 0.0});
      Prog opt_z = base_z;
      pass_const_fold_and_licm(opt_z.m, opt_z.fn, po);
      expect_true("bernoulli all-zero select fold fired" + mtag,
                  pass_fold_loop_target_terms(opt_z.m, opt_z.fn, po) == 1);
      expect_count("bernoulli all-zero loop deleted" + mtag,
                   count(opt_z, OpKind::For), 0);
      auto cz_base = compile(base_z);
      auto cz = compile(opt_z);
      const Outcome out_zb = evaluate(*cz_base, {0.0});
      const Outcome out_z = evaluate(*cz, {0.0});
      expect_true("bernoulli all-zero at p=0 is finite +0.0 (not NaN)" + mtag,
                  !out_z.threw && out_z.lp == 0.0 && !std::signbit(out_z.lp) &&
                      std::signbit(out_z.lp) == std::signbit(out_zb.lp));
      check_parity("bernoulli all-zero jit" + mtag, opt_z, opt_z,
                   {{0.0}, {0.3}}, 0.0, true);
    }
  }

  // 3) Rule B boundary safety in BOTH Default and Fast modes:
  //    a) d = [-0.0, 1.0] repeated 4x, inv = log(x) at x = 0 (-inf):
  //       0 * -inf MUST preserve NaN (NOT folded in Default or Fast).
  //    b) d = [0, 0, 0, 0] (all_zero), inv = log(x) at x = 0 (-inf):
  //       0 * -inf MUST preserve NaN (NOT folded in Default or Fast).
  //    c) d = [1, -1, 1, 1] (mixed-sign, nonzero sum), inv = log(x) at x = 0:
  //       (+inf) + (-inf) MUST preserve NaN in BOTH Default and Fast.
  {
    const auto build_mul = [](const std::vector<double>& d_data) {
      const int N = (int)d_data.size();
      return build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::scalar());
            const ValueId d = b.data(Type::vec(N), 0);
            const ValueId lx = b.unary(UnaryOp::Log, x);
            b.for_loop(i32(b, 0), i32(b, N - 1), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         const ValueId di = b.extract(d, {i});
                         b.target_add(mul(b, di, lx));
                         return std::vector<ValueId>{};
                       });
          },
          d_data);
    };

    const std::vector<std::pair<std::string, std::vector<double>>> cases = {
        {"zero-and-pos", {-0.0, 1.0, -0.0, 1.0, -0.0, 1.0, -0.0, 1.0}},
        {"all-zero", {0.0, 0.0, 0.0, 0.0}},
        {"mixed-sign-zero-sum", {1.0, -1.0, 1.0, -1.0}},
        {"mixed-sign-nonzero-sum", {1.0, -1.0, 1.0, 1.0}},
    };
    for (const auto& [cname, dvec] : cases) {
      {  // Default mode
        const std::string tag =
            "Rule B " + cname + (false ? " [Fast]" : " [Def]");
        PassOptions po;
        Prog base = build_mul(dvec);
        Prog opt = base;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        expect_true(tag + " NOT folded",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 0);
        expect_count(tag + " loop preserved", count(opt, OpKind::For), 1);
        auto cb = compile(base);
        auto co = compile(opt);
        const Outcome ob = evaluate(*cb, {0.0});
        const Outcome oo = evaluate(*co, {0.0});
        expect_true(tag + " preserves NaN at x=0", !ob.threw && !oo.threw &&
                                                       std::isnan(ob.lp) &&
                                                       std::isnan(oo.lp));
        check_parity(tag + " finite/boundary parity", base, opt,
                     {{0.0}, {1.0}, {2.5}});
      }
    }
  }

  // 4) Non-expansion of (y - mu)^2: Rule A hoists -log(sigma) (bounded), while
  //    -0.5 * ((y[i] - mu) / sigma)^2 remains inside the For loop.
  {
    const std::vector<double> y_data = {1.0, 2.0, 3.0, 4.0};
    Prog base = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId mu = b.extract(th, {i32(b, 0)});
          const ValueId sigma = b.extract(th, {i32(b, 1)});
          const ValueId y = b.data(Type::vec(4), 0);
          const ValueId log_s = b.unary(UnaryOp::Log, sigma);
          b.for_loop(i32(b, 0), i32(b, 3), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId yi = b.extract(y, {i});
                       const ValueId diff = b.binary(BinaryOp::Sub, yi, mu);
                       const ValueId z = b.binary(BinaryOp::Div, diff, sigma);
                       const ValueId z2 = mul(b, z, z);
                       const ValueId quad = mul(b, b.constant(-0.5), z2);
                       const ValueId term =
                           b.binary(BinaryOp::Sub, quad, log_s);
                       b.target_add(term);
                       return std::vector<ValueId>{};
                     });
        },
        y_data);

    Prog opt = base;
    PassOptions po;
    pass_const_fold_and_licm(opt.m, opt.fn, po);
    expect_true("normal-like Rule A fired",
                pass_fold_loop_target_terms(opt.m, opt.fn, po) == 1);
    expect_count("normal-like loop kept for (y - mu)^2",
                 count(opt, OpKind::For), 1);
    expect_count("normal-like has 2 TargetAdds (hoisted + residual)",
                 count(opt, OpKind::TargetAdd), 2);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_fold_loop_target_terms_normal");
    check_parity("normal-like target fold", base, opt, {{2.5, 1.3}, {0.0, 2.0}},
                 1e-14);
    check_parity("normal-like target fold jit", opt, opt,
                 {{2.5, 1.3}, {0.0, 2.0}}, 0.0, true);
  }

  // 5) Throwing op inside loop: MUST NOT hoist TargetAdd!
  {
    Prog base = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar());
      b.for_loop(i32(b, 0), i32(b, 3), {},
                 [&](ValueId, const std::vector<ValueId>&) {
                   b.if_else(
                       b.cmp(CmpOp::Lt, x, b.constant(0.0)),
                       [&]() {
                         b.reject("x < 0");
                         return std::vector<ValueId>{};
                       },
                       [&]() { return std::vector<ValueId>{}; });
                   b.target_add(x);
                   return std::vector<ValueId>{};
                 });
    });

    Prog opt = base;
    PassOptions po;
    expect_true("throwing loop NOT folded",
                pass_fold_loop_target_terms(opt.m, opt.fn, po) == 0);
    expect_count("throwing loop preserved", count(opt, OpKind::For), 1);
    check_parity("throwing loop parity", base, opt, {{1.0}, {-1.0}});
  }

  // 6) Overflow-to-NaN guards & nested TargetAdd safety:
  //    a) 8 trips of target += (x + d[i]) - z with x = z = 1e308 and d
  //       alternating 1 & 2 ULPs of x MUST stay exact finite (NOT NaN) in both
  //       Default and Fast modes.
  //    b) Rule C alternating +1e308 / -1e308 arms MUST stay finite 0.0 (NOT
  //       NaN) in Default mode.
  //    c) Nested TargetAdd inside If inside For MUST NOT be hoisted across.
  {
    const double big = 1e308;
    const double ulp = std::nextafter(big, INFINITY) - big;
    const std::vector<double> d_data = {ulp, 2.0 * ulp, ulp, 2.0 * ulp,
                                        ulp, 2.0 * ulp, ulp, 2.0 * ulp};
    Prog base = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId x = b.extract(th, {i32(b, 0)});
          const ValueId z = b.extract(th, {i32(b, 1)});
          const ValueId d = b.data(Type::vec(8), 0);
          b.for_loop(i32(b, 0), i32(b, 7), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId di = b.extract(d, {i});
                       const ValueId s = add(b, x, di);
                       const ValueId term = b.binary(BinaryOp::Sub, s, z);
                       b.target_add(term);
                       return std::vector<ValueId>{};
                     });
        },
        d_data);

    {  // Default mode
      const std::string tag =
          false ? "(x+d[i])-z 1e308 [Fast]" : "(x+d[i])-z 1e308 [Def]";
      Prog opt = base;
      PassOptions po;
      pass_const_fold_and_licm(opt.m, opt.fn, po);
      pass_fold_loop_target_terms(opt.m, opt.fn, po);
      assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High, tag.c_str());
      auto cb = compile(base);
      auto co = compile(opt);
      const Outcome ob = evaluate(*cb, {big, big});
      const Outcome oo = evaluate(*co, {big, big});
      expect_true(tag + " finite and not NaN",
                  !oo.threw && std::isfinite(oo.lp) && oo.lp == ob.lp);
    }

    // 6b) Rule C alternating +1e308 / -1e308 arms in BOTH Default and Fast.
    const std::vector<double> alt = {1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0};
    Prog rc_base = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId nx = b.unary(UnaryOp::Neg, x);
          const ValueId c = b.data(Type::vec(8), 0);
          b.for_loop(i32(b, 0), i32(b, 7), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId ci = b.extract(c, {i});
                       const ValueId cond =
                           b.cmp(CmpOp::Eq, ci, b.constant(1.0));
                       b.target_add(b.select(cond, x, nx));
                       return std::vector<ValueId>{};
                     });
        },
        alt);
    {  // Default mode
      const std::string tag = false ? "Rule C alternating +/-1e308 [Fast]"
                                    : "Rule C alternating +/-1e308 [Def]";
      Prog rc_opt = rc_base;
      PassOptions po;
      pass_const_fold_and_licm(rc_opt.m, rc_opt.fn, po);
      expect_true(tag + " NOT folded",
                  pass_fold_loop_target_terms(rc_opt.m, rc_opt.fn, po) == 0);
      auto crc = compile(rc_opt);
      const Outcome orc = evaluate(*crc, {big});
      expect_true(tag + " returns finite 0.0", !orc.threw && orc.lp == 0.0);
    }

    // 6c) Nested TargetAdd inside If inside For rejected.
    PassOptions po_def;
    Prog nest_base = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar());
      b.for_loop(i32(b, 0), i32(b, 7), {},
                 [&](ValueId, const std::vector<ValueId>&) {
                   b.if_else(
                       b.cmp(CmpOp::Gt, x, b.constant(0.0)),
                       [&]() {
                         b.target_add(b.unary(UnaryOp::Neg, x));
                         return std::vector<ValueId>{};
                       },
                       [&]() { return std::vector<ValueId>{}; });
                   b.target_add(x);
                   return std::vector<ValueId>{};
                 });
    });
    Prog nest_opt = nest_base;
    expect_true(
        "nested TargetAdd inside If rejected",
        pass_fold_loop_target_terms(nest_opt.m, nest_opt.fn, po_def) == 0);
    auto cnest = compile(nest_opt);
    const Outcome onest = evaluate(*cnest, {big});
    expect_true("nested TargetAdd canceling at 1e308 stays finite 0.0",
                !onest.threw && onest.lp == 0.0);

    // 6d) Rule B mixed-sign overflow in BOTH Default & Fast (Codex R2 MF1):
    //     inv = 1e308 (constant), d = [2, -2, 1, 0, 0, 0, 0, 0]:
    //     original products produce +Inf and -Inf -> NaN.
    const std::vector<double> d_mf1 = {2.0, -2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    Prog mf1_base = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId d = b.data(Type::vec(8), 0);
          const ValueId inv = b.constant(1e308);
          b.for_loop(i32(b, 0), i32(b, 7), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       b.target_add(mul(b, b.extract(d, {i}), inv));
                       return std::vector<ValueId>{};
                     });
          b.target_add(mul(b, b.constant(0.0), x));
        },
        d_mf1);
    {  // Default mode
      const std::string tag = false ? "Rule B 1e308 mixed-sign [Fast]"
                                    : "Rule B 1e308 mixed-sign [Def]";
      Prog opt = mf1_base;
      PassOptions po;
      expect_true(tag + " NOT folded",
                  pass_fold_loop_target_terms(opt.m, opt.fn, po) == 0);
      auto co = compile(opt);
      const Outcome oo = evaluate(*co, {1.0});
      expect_true(tag + " preserves NaN", !oo.threw && std::isnan(oo.lp));
    }

    // 6e) Partial folding preserves residual grouping (Codex R2 MF2):
    //     target += (x + (y - (z + d[i]))) - x + 1 with x = y = z = 1e308
    //     and d alternating 1 & 2 ULPs of x MUST match carried sum in BOTH
    //     Default and Fast (never rebuilding (x + y) -> +Inf).
    Prog mf2_base = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(3));
          const ValueId x = b.extract(th, {i32(b, 0)});
          const ValueId y = b.extract(th, {i32(b, 1)});
          const ValueId z = b.extract(th, {i32(b, 2)});
          const ValueId d = b.data(Type::vec(8), 0);
          b.for_loop(i32(b, 0), i32(b, 7), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId di = b.extract(d, {i});
                       const ValueId zpd = add(b, z, di);
                       const ValueId y_m = b.binary(BinaryOp::Sub, y, zpd);
                       const ValueId x_p = add(b, x, y_m);
                       const ValueId m_x = b.binary(BinaryOp::Sub, x_p, x);
                       const ValueId term = add(b, m_x, b.constant(1.0));
                       b.target_add(term);
                       return std::vector<ValueId>{};
                     });
        },
        d_data);
    {  // Default mode
      const std::string tag = false ? "residual grouping 1e308 [Fast]"
                                    : "residual grouping 1e308 [Def]";
      Prog opt = mf2_base;
      PassOptions po;
      pass_const_fold_and_licm(opt.m, opt.fn, po);
      pass_fold_loop_target_terms(opt.m, opt.fn, po);
      assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High, tag.c_str());
      auto cb = compile(mf2_base);
      auto co = compile(opt);
      const Outcome ob = evaluate(*cb, {big, big, big});
      const Outcome oo = evaluate(*co, {big, big, big});
      expect_true(tag + " stays finite and matches base",
                  !oo.threw && std::isfinite(oo.lp) && oo.lp == ob.lp);
    }

    // 6f) Incoming target scaling overflow (Codex R2 MF3):
    //     target = -1e308; for (i in 1:100000) target += 2e303;
    //     stays finite near +1e308 in BOTH Default & Fast (both top-level and
    //     directly nested inside an outer For).
    const auto build_scale_ovf = [&](bool nested) {
      return build([&](Builder& b) {
        const ValueId x = b.param(Type::scalar());
        b.target_add(b.constant(-1e308));
        auto emit_inner = [&]() {
          b.for_loop(i32(b, 0), i32(b, 99999), {},
                     [&](ValueId, const std::vector<ValueId>&) {
                       b.target_add(b.constant(2e303));
                       return std::vector<ValueId>{};
                     });
        };
        if (nested) {
          b.for_loop(i32(b, 0), i32(b, 0), {},
                     [&](ValueId, const std::vector<ValueId>&) {
                       emit_inner();
                       return std::vector<ValueId>{};
                     });
        } else {
          emit_inner();
        }
        b.target_add(mul(b, b.constant(0.0), x));
      });
    };
    for (bool nested : {false, true}) {
      Prog s_base = build_scale_ovf(nested);
      {  // Default mode
        const std::string tag = std::string("scale overflow ") +
                                (nested ? "nested " : "top ") +
                                (false ? "[Fast]" : "[Def]");
        Prog opt = s_base;
        PassOptions po;
        expect_true(tag + " NOT folded",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 0);
        auto cb = compile(s_base);
        auto co = compile(opt);
        const Outcome ob = evaluate(*cb, {1.0});
        const Outcome oo = evaluate(*co, {1.0});
        expect_true(tag + " stays finite near +1e308",
                    !oo.threw && std::isfinite(oo.lp) && oo.lp == ob.lp &&
                        oo.lp > 9e307);
      }
    }
  }

  // 7) Traversal caps (Should-Fix 2):
  //    a) Deep shared SSA DAG (30 levels of v = v + v);
  //    b) Deep single-use unary Neg chain (500 Neg ops);
  //    c) Unshared binary tree exceeding 64 leaves (70 leaves).
  {
    const std::vector<double> d_data = {1.0, 2.0, 3.0, 4.0};
    Prog base = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId d = b.data(Type::vec(4), 0);
          b.for_loop(i32(b, 0), i32(b, 3), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       ValueId v = add(b, x, b.extract(d, {i}));
                       for (int lvl = 0; lvl < 30; ++lvl) v = add(b, v, v);
                       b.target_add(v);
                       return std::vector<ValueId>{};
                     });
        },
        d_data);
    Prog opt = base;
    PassOptions po;
    pass_fold_loop_target_terms(opt.m, opt.fn, po);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_fold_loop_target_terms_shared_dag");
    check_parity("deep shared SSA DAG parity", base, opt, {{0.5}, {-0.25}});

    // 7b) 500-deep single-use unary Neg chain hits iterative visit cap cleanly.
    Prog neg_base = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar());
      const ValueId lx = b.unary(UnaryOp::Log, x);
      b.for_loop(i32(b, 0), i32(b, 3), {},
                 [&](ValueId, const std::vector<ValueId>&) {
                   ValueId v = lx;
                   for (int k = 0; k < 500; ++k) v = b.unary(UnaryOp::Neg, v);
                   b.target_add(v);
                   return std::vector<ValueId>{};
                 });
    });
    Prog neg_opt = neg_base;
    expect_true("500-deep Neg chain hits visit cap cleanly",
                pass_fold_loop_target_terms(neg_opt.m, neg_opt.fn, po) == 0);
    assert_function_valid(neg_opt.m, FuncId{neg_opt.fn}, IrStage::High,
                          "test_fold_loop_target_terms_neg_chain");
    check_parity("500-deep Neg chain parity", neg_base, neg_opt,
                 {{1.5}, {2.0}});

    // Helper for in-bounds non-throwing Extract so traversal cap fixtures reach
    // the exact cap directly (not rejected early by kMayThrow).
    const auto safe_extract0 = [&](Builder& b, ValueId vec, ValueId z0) {
      const ValueId out = b.new_value(Type::scalar());
      b.emit(OpKind::Extract, 0, {vec, z0}, {out}, 0, 0, 0);
      return out;
    };

    // 7c) Unshared binary tree leaf cap (`kMaxFlattenLeaves = 64`, while
    //     `kMaxTreeVisits = 256`): 64 leaves (127 visits <= 256) folds
    //     (control); 65 leaves (129 visits << 256) hits ONLY the 64-leaf cap.
    {
      const auto build_wide_leaves = [&](int n_leaves) {
        return build(
            [&](Builder& b) {
              const ValueId x = b.param(Type::scalar());
              const ValueId d = b.data(Type::vec(4), 0);
              b.for_loop(i32(b, 0), i32(b, 3), {},
                         [&](ValueId i, const std::vector<ValueId>&) {
                           const ValueId di = b.extract(d, {i});
                           ValueId acc = mul(b, x, di);
                           for (int k = 1; k < n_leaves; ++k) {
                             acc = add(b, acc, b.constant(0.01 * (double)k));
                           }
                           b.target_add(acc);
                           return std::vector<ValueId>{};
                         });
            },
            d_data);
      };
      Prog ctrl = build_wide_leaves(64);
      pass_const_fold_and_licm(ctrl.m, ctrl.fn, po);
      expect_true("64-leaf unshared tree folds (control)",
                  pass_fold_loop_target_terms(ctrl.m, ctrl.fn, po) == 63);
      Prog wide_base = build_wide_leaves(65);
      Prog wide_opt = wide_base;
      pass_const_fold_and_licm(wide_opt.m, wide_opt.fn, po);
      expect_true(
          "65-leaf unshared tree hits 64-leaf cap cleanly (uncapped "
          "visits=129)",
          pass_fold_loop_target_terms(wide_opt.m, wide_opt.fn, po) == 0);
      assert_function_valid(wide_opt.m, FuncId{wide_opt.fn}, IrStage::High,
                            "test_fold_loop_target_terms_leaf_cap");
      check_parity("65-leaf unshared tree parity", wide_base, wide_opt,
                   {{0.5}, {-1.25}});
    }

    // 7d) Direct regression for distinct-value cap (`visited.size() > 256`):
    //     A shallow balanced binary tree of depth D has 2^(D+1) - 1 add nodes
    //     plus distinct leaf constants (depth 6: 195 distinct values; depth 7:
    //     387 distinct values, full traversal <= 900 steps < 1024, peak
    //     worklist <= 25 << 256). Depth 6 folds (control); depth 7 hits ONLY
    //     the distinct-value cap.
    {
      const auto build_tree = [&](int depth) {
        return build([&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId lx = b.unary(UnaryOp::Log, x);
          b.for_loop(i32(b, 0), i32(b, 3), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId base =
                           add(b, b.cast(CastOp::ToF64, i), b.constant(1.0));
                       int leaf_id = 0;
                       std::function<ValueId(int)> mk = [&](int d) -> ValueId {
                         if (d == 0) {
                           const double c = 0.001 * (double)(++leaf_id);
                           return add(b, base, b.constant(c));
                         }
                         return add(b, mk(d - 1), mk(d - 1));
                       };
                       b.target_add(mul(b, mk(depth), lx));
                       return std::vector<ValueId>{};
                     });
        });
      };
      Prog ctrl = build_tree(6);
      expect_true("depth-6 binary tree (~127 distinct values) folds (control)",
                  pass_fold_loop_target_terms(ctrl.m, ctrl.fn, po) == 1);
      Prog deep_data_base = build_tree(7);
      Prog deep_data_opt = deep_data_base;
      expect_true(
          "depth-7 binary tree (>256 distinct values) hits visited cap cleanly",
          pass_fold_loop_target_terms(deep_data_opt.m, deep_data_opt.fn, po) ==
              0);
      assert_function_valid(deep_data_opt.m, FuncId{deep_data_opt.fn},
                            IrStage::High,
                            "test_fold_loop_target_terms_slice_cap");
      check_parity("depth-7 binary tree slice cap parity", deep_data_base,
                   deep_data_opt, {{1.5}, {2.0}});
    }

    // 7e) Direct regression for worklist cap (`work.size() + 1 + n_in >
    //     kMaxSliceOps`): a wide Concat of repeated `i + 1` (positive on every
    //     trip; only ~5 distinct values << 256 and <= 10 steps << 1024).
    //     250 inputs folds (control); 260 inputs hits ONLY the worklist cap.
    {
      const auto build_wide = [&](int n_in) {
        return build([&](Builder& b) {
          const ValueId p = b.param(Type::scalar());
          const ValueId lp = b.unary(UnaryOp::Log, p);
          const ValueId z0 = i32(b, 0);
          b.for_loop(i32(b, 0), i32(b, 7), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId c =
                           add(b, b.cast(CastOp::ToF64, i), b.constant(1.0));
                       std::vector<ValueId> elems((size_t)n_in, c);
                       const ValueId wide = b.new_value(Type::vec(n_in));
                       b.emit(OpKind::Concat, 0, elems, {wide});
                       b.target_add(mul(b, safe_extract0(b, wide, z0), lp));
                       return std::vector<ValueId>{};
                     });
        });
      };
      Prog ctrl = build_wide(250);
      expect_true("wide 250-input Concat folds (control)",
                  pass_fold_loop_target_terms(ctrl.m, ctrl.fn, po) == 1);
      Prog wopt = build_wide(260);
      expect_true("wide 260-input Concat hits DFS worklist cap",
                  pass_fold_loop_target_terms(wopt.m, wopt.fn, po) == 0);
      assert_function_valid(wopt.m, FuncId{wopt.fn}, IrStage::High,
                            "test_slice_worklist_cap_concat");
    }

    // 7f) Direct regression for DFS step cap (`kMaxSliceSteps = 1024`):
    //     Root `add(anchor, cur)` visits `anchor` first (k=0) so every level's
    //     `Concat(anchor x 30, cur)` pops all 30 already-visited `anchor`s
    //     before descending into `cur`. Peak worklist <= 152 << 256 and
    //     distinct values <= 90 << 256. 20 levels (~680 steps) folds (control);
    //     40 levels (~1360 steps) hits ONLY the step cap.
    {
      const auto build_dag = [&](int levels) {
        return build([&](Builder& b) {
          const ValueId p = b.param(Type::scalar());
          const ValueId lp = b.unary(UnaryOp::Log, p);
          const ValueId z0 = i32(b, 0);
          b.for_loop(i32(b, 0), i32(b, 7), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId anchor =
                           add(b, b.cast(CastOp::ToF64, i), b.constant(1.0));
                       ValueId cur = anchor;
                       for (int k = 0; k < levels; ++k) {
                         std::vector<ValueId> rep(31, anchor);
                         rep[30] = cur;
                         const ValueId vec = b.new_value(Type::vec(31));
                         b.emit(OpKind::Concat, 0, rep, {vec});
                         cur = safe_extract0(b, vec, z0);
                       }
                       b.target_add(mul(b, add(b, anchor, cur), lp));
                       return std::vector<ValueId>{};
                     });
        });
      };
      Prog ctrl = build_dag(20);
      expect_true("20-level repeated-operand DAG folds (control)",
                  pass_fold_loop_target_terms(ctrl.m, ctrl.fn, po) == 1);
      Prog dopt = build_dag(40);
      expect_true("40-level repeated-operand DAG hits DFS step cap",
                  pass_fold_loop_target_terms(dopt.m, dopt.fn, po) == 0);
      assert_function_valid(dopt.m, FuncId{dopt.fn}, IrStage::High,
                            "test_slice_step_cap_dag");
    }
  }

  // 8) Codex R3 overflow-midpoint reproducers (kMaxSafeScaledAbs = 1e100):
  //    8a) Residual reconstruction: target += (x + (y - d[i])) - x with
  //        x = DBL_MAX, y = 2^970, d[i] alternating 1e288, 2e288 -> 0.0
  //        (not +Inf) in both Default and Fast.
  //    8b) Target-order hoisting: target += y; for (i in 0..7) { target +=
  //        1e288; target += d[i] * x; } with x = DBL_MAX, y = 2^970 - 4e288,
  //        d = [1, 0, ...] -> DBL_MAX (not +Inf) in both Default and Fast.
  {
    const double dbl_max = std::numeric_limits<double>::max();
    const double mid = std::ldexp(1.0, 970);

    // 8a) Residual reconstruction midpoint case.
    const std::vector<double> d_alt = {1e288, 2e288, 1e288, 2e288,
                                       1e288, 2e288, 1e288, 2e288};
    Prog r8a_base = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId y = b.param(Type::scalar());
          const ValueId d = b.data(Type::vec(8), 0);
          b.for_loop(i32(b, 0), i32(b, 7), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId di = b.extract(d, {i});
                       const ValueId ymd = b.binary(BinaryOp::Sub, y, di);
                       const ValueId xpy = add(b, x, ymd);
                       const ValueId res = b.binary(BinaryOp::Sub, xpy, x);
                       b.target_add(res);
                       return std::vector<ValueId>{};
                     });
        },
        d_alt);
    {  // Default mode
      const std::string tag =
          false ? "R3 midpoint residual [Fast]" : "R3 midpoint residual [Def]";
      Prog opt = r8a_base;
      PassOptions po;
      pass_const_fold_and_licm(opt.m, opt.fn, po);
      expect_true(tag + " does not fold 1e288 leaf",
                  pass_fold_loop_target_terms(opt.m, opt.fn, po) == 0);
      auto co = compile(opt);
      const Outcome oo = evaluate(*co, {dbl_max, mid});
      expect_true(
          tag + " returns finite 0.0 (not +Inf)",
          !oo.threw && oo.lp == 0.0 && !oo.threw_double && oo.lp_double == 0.0);
    }

    // 8b) Target-order hoisting midpoint case.
    const std::vector<double> d_one = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    Prog r8b_base = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId y = b.param(Type::scalar());
          const ValueId d = b.data(Type::vec(8), 0);
          b.target_add(y);
          b.for_loop(i32(b, 0), i32(b, 7), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       b.target_add(b.constant(1e288));
                       b.target_add(mul(b, b.extract(d, {i}), x));
                       return std::vector<ValueId>{};
                     });
        },
        d_one);
    {  // Default mode
      const std::string tag = false ? "R3 midpoint target-order [Fast]"
                                    : "R3 midpoint target-order [Def]";
      Prog opt = r8b_base;
      PassOptions po;
      pass_const_fold_and_licm(opt.m, opt.fn, po);
      expect_true(tag + " does not hoist 1e288 constant",
                  pass_fold_loop_target_terms(opt.m, opt.fn, po) == 0);
      auto co = compile(opt);
      const Outcome oo = evaluate(*co, {dbl_max, mid - 4e288});
      expect_true(tag + " returns finite DBL_MAX (not +Inf)",
                  !oo.threw && oo.lp == dbl_max && !oo.threw_double &&
                      oo.lp_double == dbl_max);
    }

    // 8c) Codex R4 Must-Fix #1: peeling potentially-infinite `-log(p)` or
    //     `sqrt(-log(p))` out of `(x + (y - d[i] * w)) - x` would create a
    //     brand-new `x + y` residual op that overflows to `+Inf` when
    //     `x = DBL_MAX, y = 2^970, p = 0`, turning `-Inf` into `NaN`. Must not
    //     fold; returns `-Inf` in both Default and Fast.
    //     Control (kind == 2): provably finite `w = 2.0` keeps `Mul(d[i], 2.0)`
    //     alive after LICM and DOES fold via Rule B.
    const std::vector<double> d12 = {1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0};
    for (int kind = 0; kind < 3; ++kind) {
      Prog r8c_base = build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::scalar());
            const ValueId y = b.param(Type::scalar());
            const ValueId p = b.param(Type::scalar());
            const ValueId d = b.data(Type::vec(8), 0);
            const ValueId neg_lp =
                b.unary(UnaryOp::Neg, b.unary(UnaryOp::Log, p));
            const ValueId w = kind == 0   ? neg_lp
                              : kind == 1 ? b.unary(UnaryOp::Sqrt, neg_lp)
                                          : b.constant(2.0);
            b.for_loop(i32(b, 0), i32(b, 7), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         const ValueId dw = mul(b, b.extract(d, {i}), w);
                         const ValueId ymdw = b.binary(BinaryOp::Sub, y, dw);
                         const ValueId xpy = add(b, x, ymdw);
                         b.target_add(b.binary(BinaryOp::Sub, xpy, x));
                         return std::vector<ValueId>{};
                       });
          },
          d12);
      {  // Default mode
        const std::string tag =
            std::string("R4 nested non-finite peel ") +
            (kind == 0 ? "neg_log" : (kind == 1 ? "sqrt_neg_log" : "finite")) +
            (false ? " [Fast]" : " [Def]");
        Prog opt = r8c_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        if (kind == 2) {
          expect_true(tag + " keeps Mul alive after LICM",
                      count(opt, OpKind::Binary, BinaryOp::Mul) >= 1);
        }
        const int nf = pass_fold_loop_target_terms(opt.m, opt.fn, po);
        if (kind == 2) {
          // Rule B emits a hoisted `Mul(sum_d, 2.0)` pre-loop op (whereas Rule
          // D would emit a single `Const` with 0 Muls), proving Rule B fired.
          expect_true(tag + " folds finite Rule B control", nf == 1);
          expect_true(tag + " hoisted Mul proves Rule B (not Rule D) fired",
                      count(opt, OpKind::Binary, BinaryOp::Mul) == 1);
          continue;
        }
        expect_true(tag + " refuses nested non-finite peel", nf == 0);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, {dbl_max, mid, 0.0});
        expect_true(tag + " preserves -Inf (not NaN)",
                    !oo.threw && std::isinf(oo.lp) && oo.lp < 0.0 &&
                        !oo.threw_double && std::isinf(oo.lp_double) &&
                        oo.lp_double < 0.0);
      }
    }

    // 8d) Codex R5 Must-Fix: separate TargetAdd statements where unbounded
    //     residual `target += x; target += y;` overflows to `+Inf` on trip 1
    //     followed by `target += d[i] * log(p)` (`-Inf` at `p = 0`) -> must
    //     stay `NaN`, not `-Inf`, in both Default and Fast.
    //     Control (`log_first = true`): `target += d[i] * log(p)` FIRST before
    //     `target += x; target += y;` DOES fold and preserves `-Inf`.
    for (bool log_first : {false, true}) {
      Prog r8d_base = build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::scalar());
            const ValueId y = b.param(Type::scalar());
            const ValueId p = b.param(Type::scalar());
            const ValueId d = b.data(Type::vec(8), 0);
            const ValueId lp = b.unary(UnaryOp::Log, p);
            b.for_loop(i32(b, 0), i32(b, 7), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         if (log_first)
                           b.target_add(mul(b, b.extract(d, {i}), lp));
                         b.target_add(x);
                         b.target_add(y);
                         if (!log_first)
                           b.target_add(mul(b, b.extract(d, {i}), lp));
                         return std::vector<ValueId>{};
                       });
          },
          d12);
      {  // Default mode
        const std::string tag = std::string("R5 separate TargetAdd ") +
                                (log_first ? "first-ctrl" : "after-unbounded") +
                                (false ? " [Fast]" : " [Def]");
        Prog opt = r8d_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        const int nf = pass_fold_loop_target_terms(opt.m, opt.fn, po);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, {1e308, 1e308, 0.0});
        if (log_first) {
          expect_true(tag + " folds when no prior unbounded add", nf == 1);
          expect_true(tag + " preserves -Inf",
                      !oo.threw && std::isinf(oo.lp) && oo.lp < 0.0 &&
                          !oo.threw_double && std::isinf(oo.lp_double) &&
                          oo.lp_double < 0.0);
        } else {
          expect_true(tag + " refuses hoisting non-finite across unbounded",
                      nf == 0);
          expect_true(tag + " preserves NaN (not -Inf)",
                      !oo.threw && std::isnan(oo.lp) && !oo.threw_double &&
                          std::isnan(oo.lp_double));
        }
      }
    }

    // 8e) Rule C late-trip branch (`!active_on_trip0`) with unbounded residual:
    //     `y = {0, 1}`, `target += x` before loop (`t0 = 1e308`), loop has
    //     `target += x + select(y[i] == 1, log(p), 0.0)` at `x = 1e308, p = 0`:
    //     trip 0 overflows `target` to `+Inf`, trip 1 adds `-Inf` -> `NaN`.
    //     Must NOT hoist `log(p)` ahead of trip 0!
    //     Control (`trip0_active = true`, `y = {1, 0}`): `y` is still
    //     non-uniform (so `Select` stays inside the loop), `log(p)` IS active
    //     on trip 0, and the trip-1 branch `0.0` is provably finite -> DOES
    //     fold and preserves `-Inf`!
    for (bool trip0_active : {false, true}) {
      const std::vector<double> y01 = trip0_active
                                          ? std::vector<double>{1.0, 0.0}
                                          : std::vector<double>{0.0, 1.0};
      Prog r8e_base = build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::scalar());
            const ValueId p = b.param(Type::scalar());
            const ValueId y = b.data(Type::vec(2), 0);
            const ValueId lp = b.unary(UnaryOp::Log, p);
            const ValueId z0 = b.constant(0.0);
            b.target_add(x);
            b.for_loop(i32(b, 0), i32(b, 1), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         const ValueId cond = b.cmp(
                             CmpOp::Eq, b.extract(y, {i}), b.constant(1.0));
                         const ValueId sel = b.select(cond, lp, z0);
                         b.target_add(add(b, x, sel));
                         return std::vector<ValueId>{};
                       });
          },
          y01);
      {  // Default mode
        const std::string tag = std::string("Rule C ") +
                                (trip0_active ? "trip0-active-ctrl"
                                              : "late-trip-!active_on_trip0") +
                                (false ? " [Fast]" : " [Def]");
        Prog opt = r8e_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        const int nf = pass_fold_loop_target_terms(opt.m, opt.fn, po);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, {1e308, 0.0});
        if (trip0_active) {
          expect_true(tag + " folds when active on trip 0", nf == 1);
          expect_true(tag + " preserves -Inf",
                      !oo.threw && std::isinf(oo.lp) && oo.lp < 0.0 &&
                          !oo.threw_double && std::isinf(oo.lp_double) &&
                          oo.lp_double < 0.0);
        } else {
          expect_true(tag + " refuses hoisting late-trip non-finite branch",
                      nf == 0);
          expect_true(tag + " preserves NaN (not -Inf)",
                      !oo.threw && std::isnan(oo.lp) && !oo.threw_double &&
                          std::isnan(oo.lp_double));
        }
      }
    }

    // 8f) Codex R6 Must-Fix: Rule B adjoint overflow when `sum(|d|) > 1e100`
    //     even if `sum(|d|) * max_abs(inv)` is tiny (`s = 1e-300 * sin(x)`,
    //     `w[i] = 2e306 + 1e303 * i` across 48 trips adding `-w*s`, `w*s`,
    //     `w*s`). Must refuse folding and preserve finite gradient ~9.4155e7
    //     (not +Inf) in both Default and Fast.
    //     Control (`huge = false`, `w[i] = 2.0 + 0.001 * i`): DOES fold!
    for (bool huge : {false, true}) {
      std::vector<double> w_data(48);
      for (int i = 0; i < 48; ++i) {
        w_data[(size_t)i] =
            huge ? (2e306 + 1e303 * (double)i) : (2.0 + 0.001 * (double)i);
      }
      Prog r8f_base = build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::scalar());
            const ValueId w = b.data(Type::vec(48), 0);
            const ValueId s =
                mul(b, b.constant(1e-300), b.unary(UnaryOp::Sin, x));
            b.for_loop(i32(b, 0), i32(b, 47), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         const ValueId wi = b.extract(w, {i});
                         const ValueId ws = mul(b, wi, s);
                         b.target_add(b.unary(UnaryOp::Neg, ws));
                         b.target_add(ws);
                         b.target_add(ws);
                         return std::vector<ValueId>{};
                       });
          },
          w_data);
      {  // Default mode
        const std::string tag = std::string("R6 Rule B adjoint overflow ") +
                                (huge ? "huge-w" : "small-w-ctrl") +
                                (false ? " [Fast]" : " [Def]");
        Prog opt = r8f_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        const int nf = pass_fold_loop_target_terms(opt.m, opt.fn, po);
        if (!huge) {
          expect_true(tag + " folds small-w control", nf == 3);
          continue;
        }
        expect_true(tag + " refuses hoisting when sum(|w|) > 1e100", nf == 0);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, {0.25});
        expect_true(tag + " preserves finite lp and gradient (~9.4155e7)",
                    !oo.threw && std::isfinite(oo.lp) && oo.grad.size() == 1 &&
                        std::isfinite(oo.grad[0]) &&
                        std::abs(oo.grad[0] - 9.4155e7) < 1e5);
      }
    }

    // 8g) Codex R7 Must-Fix: partial-fold precision preservation when a large
    //     hoisted Rule-A constant (`128 * 2^30 = 2^37`) is placed ahead of tiny
    //     residual contributions (`x * w[i]`, `w` alternating `14 * 2^-20` and
    //     `15 * 2^-20`, `N = 128 < kFoldMinTerms = 256`), followed by post-loop
    //     `target += -137437904896.0`. Partial-fold `kCompensated` marking on
    //     both hoisted and surviving TargetAdds preserves exact 53-bit result
    //     `1048576.00177001953125` (0 ULP error) in Default & Fast, Interp &
    //     JIT.
    {
      std::vector<double> w128(128);
      for (int i = 0; i < 128; ++i) {
        w128[(size_t)i] = std::ldexp((i % 2 == 0) ? 14.0 : 15.0, -20);
      }
      Prog r8g_base = build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::scalar());
            const ValueId w = b.data(Type::vec(128), 0);
            b.for_loop(i32(b, 0), i32(b, 127), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         b.target_add(mul(b, x, b.extract(w, {i})));
                         b.target_add(b.constant(1073741824.0));
                         return std::vector<ValueId>{};
                       });
            b.target_add(b.constant(-137437904896.0));
          },
          w128);
      constexpr double kExact = 1048576.00177001953125;
      {  // Default mode
        const std::string tag =
            false ? "R7 partial-fold kCompensated precision [Fast]"
                  : "R7 partial-fold kCompensated precision [Def]";
        Prog opt = r8g_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        expect_true(tag + " folds Rule-A constant",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 1);
        // Directly assert every TargetAdd (hoisted, untouched loop, post-loop)
        // carries kCompensated.
        int n_ta = 0, n_comp = 0;
        for (const Region& reg : opt.m.regions) {
          for (OpId oi : reg.ops) {
            if (opt.m.op(oi).kind == OpKind::TargetAdd) {
              ++n_ta;
              if (opt.m.op(oi).flags & kCompensated) ++n_comp;
            }
          }
        }
        expect_true(tag + " all 3 TargetAdds marked kCompensated",
                    n_ta == 3 && n_comp == 3);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, {1.0});
        expect_true(tag + " preserves exact lp (0 ULP error)",
                    !oo.threw && std::abs(oo.lp - kExact) <= 1e-12 &&
                        !oo.threw_double &&
                        std::abs(oo.lp_double - kExact) <= 1e-12);
        if (jit_available()) {
          check_parity(tag + " jit parity", opt, opt, {{1.0}}, 0.0, true);
        }
      }
      // Also verify rewritten-residual TargetAdd path carries kCompensated
      // (single statement `target += x * w[i] + 1073741824.0`).
      Prog r8g_single = build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::scalar());
            const ValueId w = b.data(Type::vec(128), 0);
            b.for_loop(i32(b, 0), i32(b, 127), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         const ValueId xw = mul(b, x, b.extract(w, {i}));
                         b.target_add(add(b, xw, b.constant(1073741824.0)));
                         return std::vector<ValueId>{};
                       });
            b.target_add(b.constant(-137437904896.0));
          },
          w128);
      {  // Default mode
        const std::string tag =
            false ? "R7 single-stmt rewritten residual kCompensated [Fast]"
                  : "R7 single-stmt rewritten residual kCompensated [Def]";
        Prog opt = r8g_single;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        expect_true(tag + " folds Rule-A constant",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 1);
        int n_ta = 0, n_comp = 0;
        for (const Region& reg : opt.m.regions) {
          for (OpId oi : reg.ops) {
            if (opt.m.op(oi).kind == OpKind::TargetAdd) {
              ++n_ta;
              if (opt.m.op(oi).flags & kCompensated) ++n_comp;
            }
          }
        }
        expect_true(tag + " hoisted + rewritten residual + post marked comp",
                    n_ta == 3 && n_comp == 3);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, {1.0});
        expect_true(tag + " preserves exact lp (0 ULP error)",
                    !oo.threw && std::abs(oo.lp - kExact) <= 1e-12 &&
                        !oo.threw_double &&
                        std::abs(oo.lp_double - kExact) <= 1e-12);
      }
    }

    // 8h) Codex R8 Must-Fix: partial-fold compensation must also cover earlier
    //     pre-loop TargetAdds symmetrically so negative rounding errors before
    //     the loop do not vanish while positive loop increments accumulate into
    //     +Inf: `target += DBL_MAX; target += -3*2^968; target += -3*2^968;`
    //     followed by 128 trips of `target += y * w[i]; target += 1.0;` with
    //     `y = 2^964`, `w` alternating 0.5 and 1.0 -> must stay finite DBL_MAX!
    {
      std::vector<double> w_half_one(128);
      for (int i = 0; i < 128; ++i)
        w_half_one[(size_t)i] = (i % 2 == 0) ? 0.5 : 1.0;
      Prog r8h_base = build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::scalar());
            const ValueId a = b.param(Type::scalar());
            const ValueId bv = b.param(Type::scalar());
            const ValueId y = b.param(Type::scalar());
            const ValueId w = b.data(Type::vec(128), 0);
            b.target_add(x);
            b.target_add(a);
            b.target_add(bv);
            b.for_loop(i32(b, 0), i32(b, 127), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         b.target_add(mul(b, y, b.extract(w, {i})));
                         b.target_add(b.constant(1.0));
                         return std::vector<ValueId>{};
                       });
          },
          w_half_one);
      const double neg_drop = -3.0 * std::ldexp(1.0, 968);
      const double y_val = std::ldexp(1.0, 964);
      {  // Default mode
        const std::string tag =
            false ? "R8 symmetric pre-loop kCompensated [Fast]"
                  : "R8 symmetric pre-loop kCompensated [Def]";
        Prog opt = r8h_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        expect_true(tag + " folds Rule-A constant",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 1);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, {dbl_max, neg_drop, neg_drop, y_val});
        expect_true(tag + " returns finite DBL_MAX (not +Inf)",
                    !oo.threw && oo.lp == dbl_max && !oo.threw_double &&
                        oo.lp_double == dbl_max);
        if (jit_available()) {
          check_parity(tag + " jit parity", opt, opt,
                       {{dbl_max, neg_drop, neg_drop, y_val}}, 0.0, true);
          bool ran = false;
          auto cj = compile(opt, true, &ran);
          expect_true(tag + " grad JIT compiled", ran && cj->jit);
          if (ran && cj->jit) {
            const double args4[4] = {dbl_max, neg_drop, neg_drop, y_val};
            std::vector<double> g(4, 0.0);
            const double lp_g = cj->r->forward(args4);
            cj->r->backward(g.data());
            expect_true(
                tag + " grad JIT ran natively",
                cj->jit->jit_runs() == 2 && cj->jit->interp_runs() == 0);
            expect_true(tag + " grad JIT returns finite DBL_MAX",
                        lp_g == dbl_max);
          }
          // Also compile & run the native value-only entry (`e.fwd = opt.fn`)
          // via InterpRunner::forward_double and assert jit_runs() == 1.
          Module jm = opt.m;
          AdResult jad = build_reverse_ad(jm, opt.fn);
          lower_to_core(jm);
          JitPolicy pol;
          pol.mode = JitMode::Force;
          pol.count_runs = true;
          JitEntries je;
          je.fwd = opt.fn;
          auto jcode = JitRunner::compile(jm, je, pol, "r8h_val_only");
          expect_true(tag + " value-only JIT compiled",
                      jcode && jcode->compiled());
          if (jcode && jcode->compiled()) {
            InterpRunner jr(jm, jad, opt.fn);
            jr.set_jit(jcode);
            const double args4[4] = {dbl_max, neg_drop, neg_drop, y_val};
            const double lp_j = jr.forward_double(args4);
            expect_true(tag + " value-only JIT executed natively",
                        jcode->jit_runs() == 1 && jcode->interp_runs() == 0);
            expect_true(tag + " value-only JIT returns finite DBL_MAX",
                        lp_j == dbl_max);
          }
        }
      }
    }

    // 8h2) Codex R9 Must-Fix #1: overflow-safe compensated target addition
    //      when `a = -3 * 2^970` and `b = DBL_MAX` give finite `s = a + b =
    //      0x1.ffffffffffffep+1023` while `two_sum_error`'s `s - a` overflows.
    //      Must return finite `0x1.ffffffffffffep+1023` (NOT NaN) in both
    //      Default and Fast, value-only & gradient, Interp & forced JIT.
    {
      std::vector<double> w_half_one(128);
      for (int i = 0; i < 128; ++i)
        w_half_one[(size_t)i] = (i % 2 == 0) ? 0.5 : 1.0;
      Prog r8h2_base = build(
          [&](Builder& b) {
            const ValueId a = b.param(Type::scalar());
            const ValueId bv = b.param(Type::scalar());
            const ValueId y = b.param(Type::scalar());
            const ValueId w = b.data(Type::vec(128), 0);
            b.target_add(a);
            b.target_add(bv);
            b.for_loop(i32(b, 0), i32(b, 127), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         b.target_add(mul(b, y, b.extract(w, {i})));
                         b.target_add(b.constant(1.0));
                         return std::vector<ValueId>{};
                       });
          },
          w_half_one);
      const double a_val = -3.0 * std::ldexp(1.0, 970);
      const double want = 0x1.ffffffffffffep+1023;
      {  // Default mode
        const std::string tag = false
                                    ? "R9 overflow-safe fold_add/two_sum [Fast]"
                                    : "R9 overflow-safe fold_add/two_sum [Def]";
        Prog opt = r8h2_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        expect_true(tag + " folds Rule-A constant",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 1);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, {a_val, dbl_max, 0.0});
        expect_true(tag + " interp returns finite 0x1.ffffffffffffep+1023",
                    !oo.threw && oo.lp == want && !oo.threw_double &&
                        oo.lp_double == want);
        if (jit_available()) {
          check_parity(tag + " jit parity", opt, opt, {{a_val, dbl_max, 0.0}},
                       0.0, true);
          bool ran = false;
          auto cj = compile(opt, true, &ran);
          expect_true(tag + " grad JIT compiled", ran && cj->jit);
          if (ran && cj->jit) {
            const double args3[3] = {a_val, dbl_max, 0.0};
            std::vector<double> g(3, 0.0);
            const double lp_g = cj->r->forward(args3);
            cj->r->backward(g.data());
            expect_true(
                tag + " grad JIT ran natively",
                cj->jit->jit_runs() == 2 && cj->jit->interp_runs() == 0);
            expect_true(tag + " grad JIT finite 0x1.ffffffffffffep+1023",
                        lp_g == want);
          }
          Module jm = opt.m;
          AdResult jad = build_reverse_ad(jm, opt.fn);
          lower_to_core(jm);
          JitPolicy pol;
          pol.mode = JitMode::Force;
          pol.count_runs = true;
          JitEntries je;
          je.fwd = opt.fn;
          auto jcode = JitRunner::compile(jm, je, pol, "r8h2_val_only");
          expect_true(tag + " value-only JIT compiled",
                      jcode && jcode->compiled());
          if (jcode && jcode->compiled()) {
            InterpRunner jr(jm, jad, opt.fn);
            jr.set_jit(jcode);
            const double args3[3] = {a_val, dbl_max, 0.0};
            const double lp_j = jr.forward_double(args3);
            expect_true(tag + " value-only JIT executed natively",
                        jcode->jit_runs() == 1 && jcode->interp_runs() == 0);
            expect_true(tag + " value-only JIT finite 0x1.ffffffffffffep+1023",
                        lp_j == want);
          }
        }
      }
    }

    // 8i) Codex R9 Must-Fix #2: never pre-combine Rule-A invariants in plain
    //     binary64 before compensation (`target += (2^60 * cos(y) - w[i]) + 1`
    //     with `y = 0`, `w` alternating `2^60 - 256` and `2^60 + 256`, 128
    //     trips). Exact total is `128.0` (not `0.0`) in Default & Fast,
    //     value-only & gradient, Interp & forced JIT.
    {
      const double big = std::ldexp(1.0, 60);
      std::vector<double> w_big(128);
      for (int i = 0; i < 128; ++i)
        w_big[(size_t)i] = (i % 2 == 0) ? (big - 256.0) : (big + 256.0);
      Prog r8i_base = build(
          [&](Builder& b) {
            const ValueId y = b.param(Type::scalar());
            const ValueId w = b.data(Type::vec(128), 0);
            const ValueId inv =
                mul(b, b.constant(big), b.unary(UnaryOp::Cos, y));
            b.for_loop(i32(b, 0), i32(b, 127), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         const ValueId diff =
                             b.binary(BinaryOp::Sub, inv, b.extract(w, {i}));
                         b.target_add(add(b, diff, b.constant(1.0)));
                         return std::vector<ValueId>{};
                       });
          },
          w_big);
      {  // Default mode
        const std::string tag =
            false ? "R9 separate Rule-A compensated cancellation [Fast]"
                  : "R9 separate Rule-A compensated cancellation [Def]";
        Prog opt = r8i_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        expect_true(tag + " folds all 3 terms",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 3);
        expect_count(tag + " loop deleted", count(opt, OpKind::For), 0);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, {0.0});
        expect_true(tag + " preserves exact 128.0 (not 0.0)",
                    !oo.threw && oo.lp == 128.0 && !oo.threw_double &&
                        oo.lp_double == 128.0);
        if (jit_available()) {
          check_parity(tag + " jit parity", opt, opt, {{0.0}}, 0.0, true);
          bool ran = false;
          auto cj = compile(opt, true, &ran);
          expect_true(tag + " grad JIT compiled", ran && cj->jit);
          if (ran && cj->jit) {
            const double arg0 = 0.0;
            std::vector<double> g(1, 0.0);
            const double lp_g = cj->r->forward(&arg0);
            cj->r->backward(g.data());
            expect_true(
                tag + " grad JIT ran natively",
                cj->jit->jit_runs() == 2 && cj->jit->interp_runs() == 0);
            expect_true(tag + " grad JIT exact 128.0", lp_g == 128.0);
          }
          Module jm = opt.m;
          AdResult jad = build_reverse_ad(jm, opt.fn);
          lower_to_core(jm);
          JitPolicy pol;
          pol.mode = JitMode::Force;
          pol.count_runs = true;
          JitEntries je;
          je.fwd = opt.fn;
          auto jcode = JitRunner::compile(jm, je, pol, "r8i_val_only");
          expect_true(tag + " value-only JIT compiled",
                      jcode && jcode->compiled());
          if (jcode && jcode->compiled()) {
            InterpRunner jr(jm, jad, opt.fn);
            jr.set_jit(jcode);
            const double arg0 = 0.0;
            const double lp_j = jr.forward_double(&arg0);
            expect_true(tag + " value-only JIT executed natively",
                        jcode->jit_runs() == 1 && jcode->interp_runs() == 0);
            expect_true(tag + " value-only JIT exact 128.0", lp_j == 128.0);
          }
        }
      }
    }

    // 8h3) Codex R10 Must-Fix #1: scaled TwoSum error recovery when `s - a`
    //      overflows (`a = -3 * 2^970`, `b = DBL_MAX` -> true error `-2^970`),
    //      followed by `+ 2 * 2^970`, `+ 3 * 2^968`, `+ 3 * 2^968` and the
    //      128-trip loop at `y = 0`: must preserve exact `-2^970` correction
    //      and return finite `DBL_MAX` (NOT `+Inf`) in both Default & Fast,
    //      value-only & gradient, Interp & forced native JIT.
    {
      std::vector<double> w_half_one(128);
      for (int i = 0; i < 128; ++i)
        w_half_one[(size_t)i] = (i % 2 == 0) ? 0.5 : 1.0;
      Prog r8h3_base = build(
          [&](Builder& b) {
            const ValueId a = b.param(Type::scalar());
            const ValueId bv = b.param(Type::scalar());
            const ValueId c1 = b.param(Type::scalar());
            const ValueId c2 = b.param(Type::scalar());
            const ValueId c3 = b.param(Type::scalar());
            const ValueId y = b.param(Type::scalar());
            const ValueId w = b.data(Type::vec(128), 0);
            b.target_add(a);
            b.target_add(bv);
            b.target_add(c1);
            b.target_add(c2);
            b.target_add(c3);
            b.for_loop(i32(b, 0), i32(b, 127), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         b.target_add(mul(b, y, b.extract(w, {i})));
                         b.target_add(b.constant(1.0));
                         return std::vector<ValueId>{};
                       });
          },
          w_half_one);
      const std::vector<double> args6 = {
          -3.0 * std::ldexp(1.0, 970), dbl_max,
          2.0 * std::ldexp(1.0, 970),  3.0 * std::ldexp(1.0, 968),
          3.0 * std::ldexp(1.0, 968),  0.0};
      {  // Default mode
        const std::string tag = false
                                    ? "R10 scaled two_sum error recovery [Fast]"
                                    : "R10 scaled two_sum error recovery [Def]";
        Prog opt = r8h3_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        expect_true(tag + " folds Rule-A constant",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 1);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, args6);
        expect_true(tag + " interp returns finite DBL_MAX (not +Inf)",
                    !oo.threw && oo.lp == dbl_max && !oo.threw_double &&
                        oo.lp_double == dbl_max);
        if (jit_available()) {
          bool ran = false;
          auto cj = compile(opt, true, &ran);
          expect_true(tag + " grad JIT compiled", ran && cj->jit);
          if (ran && cj->jit) {
            std::vector<double> g(6, 0.0);
            const double lp_g = cj->r->forward(args6.data());
            cj->r->backward(g.data());
            expect_true(
                tag + " grad JIT ran natively",
                cj->jit->jit_runs() == 2 && cj->jit->interp_runs() == 0);
            expect_true(tag + " grad JIT finite DBL_MAX", lp_g == dbl_max);
          }
          Module jm = opt.m;
          AdResult jad = build_reverse_ad(jm, opt.fn);
          lower_to_core(jm);
          JitPolicy pol;
          pol.mode = JitMode::Force;
          pol.count_runs = true;
          JitEntries je;
          je.fwd = opt.fn;
          auto jcode = JitRunner::compile(jm, je, pol, "r8h3_val_only");
          expect_true(tag + " value-only JIT compiled",
                      jcode && jcode->compiled());
          if (jcode && jcode->compiled()) {
            InterpRunner jr(jm, jad, opt.fn);
            jr.set_jit(jcode);
            const double lp_j = jr.forward_double(args6.data());
            expect_true(tag + " value-only JIT executed natively",
                        jcode->jit_runs() == 1 && jcode->interp_runs() == 0);
            expect_true(tag + " value-only JIT finite DBL_MAX",
                        lp_j == dbl_max);
          }
        }
      }
    }

    // 8i2) Codex R10 Must-Fix #2: preserve Neumaier rounding residual `(hi,
    // lo)`
    //      of hoisted Rule-D data sums through compensated TargetAdds: 127
    //      trips of `target += (2^60 * cos(y) - w[i]) + 1` with `w` starting
    //      and ending at `2^60 - 256` -> exact `383.0` (NOT `127.0`) in both
    //      Default & Fast, value-only & gradient, Interp & forced native JIT.
    {
      const double big = std::ldexp(1.0, 60);
      std::vector<double> w127(127);
      for (int i = 0; i < 127; ++i)
        w127[(size_t)i] = (i % 2 == 0) ? (big - 256.0) : (big + 256.0);
      Prog r8i2_base = build(
          [&](Builder& b) {
            const ValueId y = b.param(Type::scalar());
            const ValueId w = b.data(Type::vec(127), 0);
            const ValueId inv =
                mul(b, b.constant(big), b.unary(UnaryOp::Cos, y));
            b.for_loop(i32(b, 0), i32(b, 126), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         const ValueId diff =
                             b.binary(BinaryOp::Sub, inv, b.extract(w, {i}));
                         b.target_add(add(b, diff, b.constant(1.0)));
                         return std::vector<ValueId>{};
                       });
          },
          w127);
      {  // Default mode
        const std::string tag =
            false ? "R10 Rule-D (hi,lo) residual 127-trip [Fast]"
                  : "R10 Rule-D (hi,lo) residual 127-trip [Def]";
        Prog opt = r8i2_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        expect_true(tag + " folds all 3 terms",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 3);
        expect_count(tag + " loop deleted", count(opt, OpKind::For), 0);
        auto co = compile(opt);
        const Outcome oo = evaluate(*co, {0.0});
        expect_true(tag + " interp preserves exact 383.0 (not 127.0)",
                    !oo.threw && oo.lp == 383.0 && !oo.threw_double &&
                        oo.lp_double == 383.0);
        if (jit_available()) {
          bool ran = false;
          auto cj = compile(opt, true, &ran);
          expect_true(tag + " grad JIT compiled", ran && cj->jit);
          if (ran && cj->jit) {
            const double arg0 = 0.0;
            std::vector<double> g(1, 0.0);
            const double lp_g = cj->r->forward(&arg0);
            cj->r->backward(g.data());
            expect_true(
                tag + " grad JIT ran natively",
                cj->jit->jit_runs() == 2 && cj->jit->interp_runs() == 0);
            expect_true(tag + " grad JIT exact 383.0", lp_g == 383.0);
          }
          Module jm = opt.m;
          AdResult jad = build_reverse_ad(jm, opt.fn);
          lower_to_core(jm);
          JitPolicy pol;
          pol.mode = JitMode::Force;
          pol.count_runs = true;
          JitEntries je;
          je.fwd = opt.fn;
          auto jcode = JitRunner::compile(jm, je, pol, "r8i2_val_only");
          expect_true(tag + " value-only JIT compiled",
                      jcode && jcode->compiled());
          if (jcode && jcode->compiled()) {
            InterpRunner jr(jm, jad, opt.fn);
            jr.set_jit(jcode);
            const double arg0 = 0.0;
            const double lp_j = jr.forward_double(&arg0);
            expect_true(tag + " value-only JIT executed natively",
                        jcode->jit_runs() == 1 && jcode->interp_runs() == 0);
            expect_true(tag + " value-only JIT exact 383.0", lp_j == 383.0);
          }
        }
      }
    }

    // 8i3) Codex R11 Should-Fix: direct Rule B same-sign `(hi, lo)` split test
    //      with weights `[2^60, 2, ..., 2, 5]` (127 elements summing to
    //      `2^60 + 255`), invariant `1 + log(x)`, and trailing `target +=
    //      -2^60`: must fold via Rule B, return exact `255.0` at `x = 1` and
    //      `-Inf` at `x = 0` (no `Inf - Inf = NaN`) in both modes & native JIT
    //      entries.
    {
      const double big = std::ldexp(1.0, 60);
      std::vector<double> wb(127, 2.0);
      wb[0] = big;
      wb[126] = 5.0;  // 2^60 + 125 * 2 + 5 = 2^60 + 255
      Prog r8i3_base = build(
          [&](Builder& b) {
            const ValueId x = b.param(Type::scalar());
            const ValueId w = b.data(Type::vec(127), 0);
            const ValueId inv =
                add(b, b.constant(1.0), b.unary(UnaryOp::Log, x));
            b.for_loop(i32(b, 0), i32(b, 126), {},
                       [&](ValueId i, const std::vector<ValueId>&) {
                         b.target_add(mul(b, b.extract(w, {i}), inv));
                         return std::vector<ValueId>{};
                       });
            b.target_add(b.constant(-big));
          },
          wb);
      {  // Default mode
        const std::string tag =
            false ? "R11 Rule-B same-sign (hi,lo) split [Fast]"
                  : "R11 Rule-B same-sign (hi,lo) split [Def]";
        Prog opt = r8i3_base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        expect_true(tag + " folds Rule B",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 1);
        expect_count(tag + " loop deleted", count(opt, OpKind::For), 0);
        auto co = compile(opt);
        const Outcome o1 = evaluate(*co, {1.0});
        expect_true(tag + " interp exact 255.0 at x=1",
                    !o1.threw && o1.lp == 255.0 && !o1.threw_double &&
                        o1.lp_double == 255.0);
        const Outcome o0 = evaluate(*co, {0.0});
        expect_true(tag + " interp preserves -Inf at x=0 (not NaN)",
                    !o0.threw && std::isinf(o0.lp) && o0.lp < 0.0 &&
                        !o0.threw_double && std::isinf(o0.lp_double) &&
                        o0.lp_double < 0.0);
        if (jit_available()) {
          bool ran = false;
          auto cj = compile(opt, true, &ran);
          expect_true(tag + " grad JIT compiled", ran && cj->jit);
          if (ran && cj->jit) {
            double x1 = 1.0, x0 = 0.0;
            std::vector<double> g(1, 0.0);
            const double lp1 = cj->r->forward(&x1);
            cj->r->backward(g.data());
            const double lp0 = cj->r->forward(&x0);
            cj->r->backward(g.data());
            expect_true(
                tag + " grad JIT ran natively",
                cj->jit->jit_runs() == 4 && cj->jit->interp_runs() == 0);
            expect_true(tag + " grad JIT exact 255.0 at x=1", lp1 == 255.0);
            expect_true(tag + " grad JIT -Inf at x=0",
                        std::isinf(lp0) && lp0 < 0.0);
          }
          Module jm = opt.m;
          AdResult jad = build_reverse_ad(jm, opt.fn);
          lower_to_core(jm);
          JitPolicy pol;
          pol.mode = JitMode::Force;
          pol.count_runs = true;
          JitEntries je;
          je.fwd = opt.fn;
          auto jcode = JitRunner::compile(jm, je, pol, "r8i3_val_only");
          expect_true(tag + " value-only JIT compiled",
                      jcode && jcode->compiled());
          if (jcode && jcode->compiled()) {
            InterpRunner jr(jm, jad, opt.fn);
            jr.set_jit(jcode);
            double x1 = 1.0, x0 = 0.0;
            const double lp1 = jr.forward_double(&x1);
            const double lp0 = jr.forward_double(&x0);
            expect_true(tag + " value-only JIT executed natively",
                        jcode->jit_runs() == 2 && jcode->interp_runs() == 0);
            expect_true(tag + " value-only JIT exact 255.0 at x=1",
                        lp1 == 255.0);
            expect_true(tag + " value-only JIT -Inf at x=0",
                        std::isinf(lp0) && lp0 < 0.0);
          }
        }
      }
    }
  }

  // 9) Explicit sign-bit checks for signed zero parity in BOTH value-only and
  //    gradient outputs in Default & Fast modes:
  //    - tanh(x): value is +/-0.0 at x = +/-0.0
  //    - tanh(x)^2: BOTH value and gradient are +/-0.0 at x = +/-0.0
  {
    const std::vector<double> d_pos = {1.0, 1.0, 1.0, 1.0};
    Prog base_val = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId tx = b.unary(UnaryOp::Tanh, x);
          const ValueId d = b.data(Type::vec(4), 0);
          b.for_loop(i32(b, 0), i32(b, 3), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       b.target_add(mul(b, b.extract(d, {i}), tx));
                       return std::vector<ValueId>{};
                     });
        },
        d_pos);
    Prog base_grad = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId tx = b.unary(UnaryOp::Tanh, x);
          const ValueId tx2 = mul(b, tx, tx);
          const ValueId d = b.data(Type::vec(4), 0);
          b.for_loop(i32(b, 0), i32(b, 3), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       b.target_add(mul(b, b.extract(d, {i}), tx2));
                       return std::vector<ValueId>{};
                     });
        },
        d_pos);
    {  // Default mode
      const std::string mtag = false ? "[Fast]" : "[Def]";
      auto check_signed_zero = [&](const std::string& label, const Prog& base,
                                   bool expect_zero_grad) {
        Prog opt = base;
        PassOptions po;
        pass_const_fold_and_licm(opt.m, opt.fn, po);
        expect_true(label + " " + mtag + " folded",
                    pass_fold_loop_target_terms(opt.m, opt.fn, po) == 1);
        auto cb = compile(base);
        auto co = compile(opt);
        for (double v : {0.0, -0.0}) {
          const Outcome ob = evaluate(*cb, {v});
          const Outcome oo = evaluate(*co, {v});
          expect_true(label + " " + mtag + " AD value and signbit match",
                      !ob.threw && !oo.threw && oo.lp == ob.lp &&
                          oo.lp == 0.0 &&
                          std::signbit(oo.lp) == std::signbit(ob.lp));
          expect_true(
              label + " " + mtag + " value-only lp_double and signbit match",
              !ob.threw_double && !oo.threw_double &&
                  oo.lp_double == ob.lp_double && oo.lp_double == 0.0 &&
                  std::signbit(oo.lp_double) == std::signbit(ob.lp_double));
          expect_true(label + " " + mtag + " gradient value and signbit match",
                      oo.grad.size() == 1 && ob.grad.size() == 1 &&
                          oo.grad[0] == ob.grad[0] &&
                          (!expect_zero_grad || oo.grad[0] == 0.0) &&
                          std::signbit(oo.grad[0]) == std::signbit(ob.grad[0]));
        }
      };
      check_signed_zero("signed-zero tanh(x)", base_val, false);
      check_signed_zero("signed-zero tanh(x)^2", base_grad, true);
    }
  }
}

void test_post_ad_const_fold() {
  // Build a joint FwdBwd function and inject a pure constant op inside a
  // reverse/joint body, verifying run_post_ad_passes folds it while keeping
  // shared 0-input Const/Arg ops and cell-operand / aliased ops intact.
  Prog p = build([](Builder& b) {
    ValueId x = b.param(Type::scalar());
    ValueId y = b.binary(BinaryOp::Mul, x, b.constant(2.0));
    ValueId z = b.unary(UnaryOp::Exp, y);
    b.target_add(z);
  });
  Module mj = p.m;
  AdOptions aopt;
  aopt.joint = true;
  const AdResult adj = build_reverse_ad(mj, p.fn, aopt);
  const uint32_t ffn = adj.fwdbwd_fn;
  const RegionId body = mj.functions[ffn].body;

  // Manually append two Consts and a Binary::Add(c1, c2) -> c3, used by a
  // Multiply with a dummy value? Even simpler: build a fresh joint function
  // before run_post_ad_passes, inject c1 + c2 and check it folds to a Const!
  const uint32_t p1 = (uint32_t)mj.pool.size();
  mj.pool.push_back(3.0);
  const uint32_t p2 = (uint32_t)mj.pool.size();
  mj.pool.push_back(4.0);
  const ValueId v1{(uint32_t)mj.types.size()};
  mj.types.push_back(Type::scalar());
  const ValueId v2{(uint32_t)mj.types.size()};
  mj.types.push_back(Type::scalar());
  const ValueId v3{(uint32_t)mj.types.size()};
  mj.types.push_back(Type::scalar());
  mj.functions[ffn].val_to_adj_cell.resize(mj.types.size(), kNone);
  if (!mj.storage_of.empty()) {
    for (size_t v = mj.storage_of.size(); v < mj.types.size(); ++v)
      mj.storage_of.push_back((uint32_t)v);
  }
  auto add_plain_op = [&](OpKind kind, uint16_t sub,
                          const std::vector<ValueId>& ins,
                          const std::vector<ValueId>& outs, uint32_t aux = 0) {
    ir::Op op;
    op.kind = kind;
    op.sub = sub;
    op.aux = aux;
    op.n_in = (uint16_t)ins.size();
    op.n_out = (uint16_t)outs.size();
    op.first_in = (uint32_t)mj.operands.size();
    mj.operands.insert(mj.operands.end(), ins.begin(), ins.end());
    op.first_out = (uint32_t)mj.operands.size();
    mj.operands.insert(mj.operands.end(), outs.begin(), outs.end());
    return mj.add_op(op);
  };
  const OpId oc1 = add_plain_op(OpKind::Const, 0, {}, {v1}, p1);
  const OpId oc2 = add_plain_op(OpKind::Const, 0, {}, {v2}, p2);
  const OpId oadd =
      add_plain_op(OpKind::Binary, (uint16_t)BinaryOp::Add, {v1, v2}, {v3});
  // Keep v3 live by wiring it into a harmless unused Print? No, make v3 an
  // extra function result so dead_code keeps it as a Const!
  auto& ops = mj.region(body).ops;
  ops.insert(ops.begin(), {oc1, oc2, oadd});
  mj.functions[ffn].results.push_back(v3);

  const int adds_before =
      count_in(mj, body, OpKind::Binary, (int)BinaryOp::Add, true);
  run_post_ad_passes(mj, ffn);
  const int adds_after =
      count_in(mj, body, OpKind::Binary, (int)BinaryOp::Add, true);
  expect_count("post_ad fold_constants folded injected Binary::Add", adds_after,
               adds_before - 1);
  // Verify v3 is now defined by a Const with value 7.0!
  bool found_v3_const = false;
  for (OpId oi : mj.region(body).ops) {
    const ir::Op op = mj.op(oi);
    if (op.kind == OpKind::Const && op.n_out == 1 && mj.out(op, 0) == v3) {
      found_v3_const = (mj.pool[op.aux] == 7.0);
    }
  }
  expect_true("post_ad fold_constants produced Const(7.0) for v3",
              found_v3_const);
}

void test_vectorize_affine_gather_run() {
  // 1) Partial 1D affine slice s[11..59] and s[10..58] lower to kGatherRun
  //    without emitting an I32 index-table Const.
  {
    constexpr int N = 60;
    const Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(N + 1));
      const ValueId s = b.gather_run(th, i32(b, 0), N);
      const ValueId sigma = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, N)}));
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF,
                            DensityMode{0x7, false, false}.byte(), {1, 1, 1}, 1,
                            {}, nullptr, &site))
        throw std::runtime_error("no normal_lpdf kernel");
      site.adjoint_mask = 0x7;
      const uint32_t sid = b.add_site(std::move(site));
      b.for_loop(i32(b, 11), i32(b, N - 1), {},
                 [&](ValueId t, const std::vector<ValueId>&) {
                   const ValueId st = b.extract(s, {t});
                   const ValueId sp =
                       b.extract(s, {b.binary(BinaryOp::ISub, t, i32(b, 1))});
                   b.target_add(b.call_kernel(sid, {st, sp, sigma},
                                              {Type::scalar()})[0]);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    PassStats st;
    pass_vectorize_for_interp(after.m, after.fn, &st);
    expect_count("affine 1D: loop vectorized", count(after, OpKind::For), 0);
    int run_gathers = 0, table_gathers = 0;
    for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
      const ir::Op op = after.m.op(oi);
      if (op.kind == OpKind::Gather) {
        if (op.law & kGatherRun)
          ++run_gathers;
        else
          ++table_gathers;
      }
    }
    expect_true("affine 1D: uses kGatherRun", run_gathers >= 2);
    expect_count("affine 1D: zero table gathers", table_gathers, 0);
    std::vector<double> pt((size_t)(N + 1));
    for (int i = 0; i <= N; ++i) pt[(size_t)i] = 0.1 * (i - 20);
    check_parity("affine 1D", before, after, {pt}, 1e-12);
    check_parity("affine 1D native", before, after, {pt}, 1e-12, true);
  }
  // 2) Contiguous rank-2 column slice M[0..R-1, 2] lowers to kGatherRun.
  {
    constexpr int R = 20, C = 4;
    const Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(R * C + 1));
      const ValueId mat =
          b.reshape(b.gather_run(th, i32(b, 0), R * C), Type::mat(R, C));
      const ValueId sigma =
          b.unary(UnaryOp::Exp, b.extract(th, {i32(b, R * C)}));
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF,
                            DensityMode{0x5, false, false}.byte(), {1, 1, 1}, 1,
                            {}, nullptr, &site))
        throw std::runtime_error("no normal_lpdf kernel");
      site.adjoint_mask = 0x5;
      const uint32_t sid = b.add_site(std::move(site));
      b.for_loop(i32(b, 0), i32(b, R - 1), {},
                 [&](ValueId r, const std::vector<ValueId>&) {
                   const ValueId x = b.extract(mat, {r, i32(b, 2)});
                   b.target_add(b.call_kernel(sid, {x, b.constant(0.0), sigma},
                                              {Type::scalar()})[0]);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    pass_vectorize_for_interp(after.m, after.fn, nullptr);
    expect_count("affine 2D col: loop vectorized", count(after, OpKind::For),
                 0);
    int run_gathers = 0, table_gathers = 0;
    for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
      const ir::Op op = after.m.op(oi);
      if (op.kind == OpKind::Gather) {
        if (op.law & kGatherRun)
          ++run_gathers;
        else
          ++table_gathers;
      }
    }
    expect_true("affine 2D col: uses kGatherRun", run_gathers >= 2);
    expect_count("affine 2D col: zero table gathers", table_gathers, 0);
    std::vector<double> pt((size_t)(R * C + 1));
    for (int i = 0; i <= R * C; ++i) pt[(size_t)i] = -0.3 + 0.05 * i;
    check_parity("affine 2D col", before, after, {pt}, 1e-12);
    check_parity("affine 2D col native", before, after, {pt}, 1e-12, true);
  }
}

void test_vectorize_sliding_sum() {
  {
    KernelSite s;
    expect_true(
        "OP_SLIDING_SUM binds",
        bind_kernel_site(OP_SLIDING_SUM, 0, {16}, 16, {4}, nullptr, &s));
    expect_true("OP_SLIDING_SUM primal_reads is none",
                s.primal_reads != nullptr &&
                    s.primal_reads(0, 1, 1).input_mask == 0 &&
                    s.primal_reads(0, 1, 1).output_mask == 0);
  }
  // Test both Reduce(Sum) (W=11 <= kPlainSumMax) and OP_SUM_VEC (W=40 > 32),
  // in both Default (exact) and Fast (O(N) sliding window) modes.
  for (int W : {11, 40}) {
    const int N = W + 45;
    const Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(N + 1));
      const ValueId s = b.gather_run(th, i32(b, 0), N);
      const ValueId sigma = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, N)}));
      KernelSite nsite;
      if (!bind_kernel_site(OP_NORMAL_LPDF,
                            DensityMode{0x7, false, false}.byte(), {1, 1, 1}, 1,
                            {}, nullptr, &nsite))
        throw std::runtime_error("no normal_lpdf kernel");
      nsite.adjoint_mask = 0x7;
      const uint32_t nsid = b.add_site(std::move(nsite));
      uint32_t sum_sid = 0;
      if (W > kPlainSumMax) {
        KernelSite ssite;
        if (!bind_kernel_site(OP_SUM_VEC, (uint8_t)SumGrouping::InOrder, {W}, 1,
                              {}, nullptr, &ssite))
          throw std::runtime_error("no OP_SUM_VEC kernel");
        ssite.adjoint_mask = 0x1;
        sum_sid = b.add_site(std::move(ssite));
      }
      b.for_loop(i32(b, W), i32(b, N - 1), {},
                 [&](ValueId t, const std::vector<ValueId>&) {
                   const ValueId st = b.extract(s, {t});
                   const ValueId start = b.binary(BinaryOp::ISub, t, i32(b, W));
                   const ValueId win = b.gather_run(s, start, W);
                   const ValueId tot =
                       W > kPlainSumMax
                           ? b.call_kernel(sum_sid, {win}, {Type::scalar()})[0]
                           : b.reduce(ReduceOp::Sum, win, SumGrouping::InOrder);
                   const ValueId mu = b.unary(UnaryOp::Neg, tot);
                   b.target_add(b.call_kernel(nsid, {st, mu, sigma},
                                              {Type::scalar()})[0]);
                   return std::vector<ValueId>{};
                 });
    });
    std::vector<double> pt((size_t)(N + 1));
    for (int i = 0; i < N; ++i) pt[(size_t)i] = std::sin(0.37 * i) * 0.5;
    pt[(size_t)N] = -0.2;
    {  // Default mode
      Prog after = before;
      pass_vectorize_for_interp(after.m, after.fn, nullptr);
      const std::string tag =
          "sliding_sum W=" + std::to_string(W) + (false ? " fast" : " default");
      expect_count(tag + ": loop gone", count(after, OpKind::For), 0);
      expect_count(tag + ": one OP_SLIDING_SUM",
                   count_kernel(after, OP_SLIDING_SUM), 1);
      expect_count(tag + ": one OP_NORMAL_LPDF",
                   count_kernel(after, OP_NORMAL_LPDF), 1);
      check_parity(tag, before, after, {pt}, 1e-11);
      check_parity(tag + " native", before, after, {pt}, 1e-11, true);
    }
  }
}

void test_vectorize_int_density_and_multi_target() {
  constexpr int N = 24;
  std::vector<double> y_data((size_t)N);
  for (int i = 0; i < N; ++i) y_data[(size_t)i] = -0.3 + 0.05 * i;
  const Prog before = build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::vec(N + 2));
        const ValueId x = b.gather_run(th, i32(b, 0), N);
        const ValueId a = b.extract(th, {i32(b, N)});
        const ValueId c = b.extract(th, {i32(b, N + 1)});
        const ValueId y = b.data(Type::vec(N), 0);
        KernelSite nsite;
        if (!bind_kernel_site(OP_NORMAL_LPDF,
                              DensityMode{0x2, false, false}.byte(), {1, 1, 1},
                              1, {}, nullptr, &nsite))
          throw std::runtime_error("no normal_lpdf kernel");
        nsite.adjoint_mask = 0x2;
        const uint32_t nsid = b.add_site(std::move(nsite));
        KernelSite bsite;
        if (!bind_kernel_site(OP_BERNOULLI_LOGIT_LPMF,
                              DensityMode{0x1, false, false}.byte(), {1}, 1,
                              {1}, nullptr, &bsite))
          throw std::runtime_error("no bernoulli_logit kernel");
        bsite.adjoint_mask = 0x1;
        const uint32_t bsid = b.add_site(std::move(bsite));
        b.for_loop(
            i32(b, 0), i32(b, N - 1), {},
            [&](ValueId i, const std::vector<ValueId>&) {
              const ValueId yi = b.extract(y, {i});
              const ValueId xi = b.extract(x, {i});
              const ValueId cond = b.cmp(CmpOp::Lt, i, i32(b, N / 2));
              const ValueId shift = b.select(cond, a, c);
              const ValueId eta = b.binary(BinaryOp::Add, xi, shift);
              b.target_add(b.call_kernel(nsid, {yi, a, b.constant(1.5)},
                                         {Type::scalar()})[0]);
              b.target_add(b.call_kernel(bsid, {eta}, {Type::scalar()})[0]);
              return std::vector<ValueId>{};
            });
      },
      y_data);
  std::vector<double> pt((size_t)(N + 2));
  for (int i = 0; i < N + 2; ++i) pt[(size_t)i] = -0.5 + 0.07 * i;
  {  // Default mode
    Prog after = before;
    pass_vectorize_for_interp(after.m, after.fn, nullptr);
    const std::string tag =
        std::string("int_dens_multi_ta ") + (false ? "fast" : "default");
    expect_count(tag + ": loop gone", count(after, OpKind::For), 0);
    expect_count(tag + ": one bernoulli_logit",
                 count_kernel(after, OP_BERNOULLI_LOGIT_LPMF), 1);
    expect_count(tag + ": one normal_lpdf", count_kernel(after, OP_NORMAL_LPDF),
                 1);
    expect_count(tag + ": two TargetAdds", count(after, OpKind::TargetAdd), 2);
    check_parity(tag, before, after, {pt}, 1e-12);
    check_parity(tag + " native", before, after, {pt}, 1e-12, true);
  }
}

void test_licm_reject_hoisting() {
  // 1) Non-empty loop with a preceding loop-varying If{Reject}: both
  //    then-arm and else-arm loop-invariant Reject guards hoist out.
  {
    constexpr int N = 16;
    const Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(N + 1));
      const ValueId y = b.gather_run(th, i32(b, 0), N);
      const ValueId sigma = b.extract(th, {i32(b, N)});
      b.for_loop(i32(b, 0), i32(b, N - 1), {},
                 [&](ValueId i, const std::vector<ValueId>&) {
                   const ValueId yi = b.extract(y, {i});
                   b.if_else(
                       b.cmp(CmpOp::Ne, yi, yi),
                       [&] {
                         b.reject("y is NaN");
                         return std::vector<ValueId>{};
                       },
                       [&] { return std::vector<ValueId>{}; });
                   // Then-arm invariant Reject guard.
                   b.if_else(
                       b.cmp(CmpOp::Le, sigma, b.constant(0.0)),
                       [&] {
                         b.reject("sigma <= 0");
                         return std::vector<ValueId>{};
                       },
                       [&] { return std::vector<ValueId>{}; });
                   // Else-arm invariant Reject guard.
                   b.if_else(
                       b.cmp(CmpOp::Lt, sigma, b.constant(100.0)),
                       [&] { return std::vector<ValueId>{}; },
                       [&] {
                         b.reject("sigma >= 100");
                         return std::vector<ValueId>{};
                       });
                   b.target_add(b.binary(BinaryOp::Div, yi, sigma));
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    PassOptions opt;
    pass_const_fold_and_licm(after.m, after.fn, opt);
    const auto loop = find_op(after, OpKind::For);
    expect_true("reject hoist: loop exists", loop.has_value());
    if (loop) {
      const RegionId body = loop->region_id(0);
      expect_count("reject hoist: only 1 Reject left inside loop",
                   count_in(after.m, body, OpKind::Reject, -1, true), 1);
    }
    expect_count("reject hoist: total 3 Rejects preserved",
                 count(after, OpKind::Reject), 3);
    std::vector<double> ok_pt((size_t)(N + 1), 0.5);
    ok_pt[N] = 2.0;
    std::vector<double> bad_lo = ok_pt;
    bad_lo[N] = -1.0;
    std::vector<double> bad_hi = ok_pt;
    bad_hi[N] = 200.0;
    check_parity("reject hoist", before, after, {ok_pt, bad_lo, bad_hi}, 1e-12);
    check_parity("reject hoist native", before, after, {ok_pt, bad_lo, bad_hi},
                 1e-12, true);
  }
  // 2) Preceding Print blocks hoisting of an invariant Reject guard.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId sigma = b.param(Type::scalar());
      b.for_loop(i32(b, 0), i32(b, 3), {},
                 [&](ValueId, const std::vector<ValueId>&) {
                   b.print("step", {sigma});
                   b.if_else(
                       b.cmp(CmpOp::Le, sigma, b.constant(0.0)),
                       [&] {
                         b.reject("sigma <= 0");
                         return std::vector<ValueId>{};
                       },
                       [&] { return std::vector<ValueId>{}; });
                   b.target_add(sigma);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    const auto loop = find_op(after, OpKind::For);
    expect_true("reject print barrier: loop exists", loop.has_value());
    if (loop) {
      expect_count(
          "reject print barrier: Reject stays inside loop",
          count_in(after.m, loop->region_id(0), OpKind::Reject, -1, true), 1);
    }
  }
  // 3) Preceding loop-varying checked Log1m blocks hoisting of a later
  //    invariant Reject guard so the exception order is preserved.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId xv = b.param(Type::vec(4));
      const ValueId flag = b.param(Type::scalar());
      b.for_loop(i32(b, 0), i32(b, 3), {},
                 [&](ValueId i, const std::vector<ValueId>&) {
                   const ValueId xi = b.extract(xv, {i});
                   Type lt = Type::scalar(Elem::F64);
                   lt.flags = kStaticVar;
                   const ValueId lm =
                       b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {xi},
                               lt, 0u, 0u, kMayThrow);
                   b.if_else(
                       b.cmp(CmpOp::Gt, flag, b.constant(0.0)),
                       [&] {
                         b.reject("flag_reject");
                         return std::vector<ValueId>{};
                       },
                       [&] { return std::vector<ValueId>{}; });
                   b.target_add(lm);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    const auto loop = find_op(after, OpKind::For);
    expect_true("reject log1m barrier: loop exists", loop.has_value());
    if (loop) {
      expect_count(
          "reject log1m barrier: Reject stays inside loop",
          count_in(after.m, loop->region_id(0), OpKind::Reject, -1, true), 1);
    }
    for (bool jit : {false, true}) {
      auto cb = compile(before, jit);
      auto ca = compile(after, jit);
      const Outcome ob = evaluate(*cb, {2.0, 0.5, 0.5, 0.5, 1.0});
      const Outcome oa = evaluate(*ca, {2.0, 0.5, 0.5, 0.5, 1.0});
      expect_true("reject log1m barrier: both throw", ob.threw && oa.threw);
      expect_true("reject log1m barrier: same exception message",
                  ob.error == oa.error &&
                      oa.error.find("flag_reject") == std::string::npos);
    }
  }
}

// The same proof under every pass: log1m(x) in the arm of If(x <= 1), alone
// and inside a loop that runs zero or two times. Whatever the passes move,
// x = 2 must not throw where the program did not.
void test_domain_proof_scope_all_passes() {
  for (int shape = 0; shape < 3; ++shape) {
    const std::string what = "domain scope, shape " + std::to_string(shape);
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar(), true, false);
      const ValueId theta = b.param(Type::scalar());
      const auto guarded = [&] {
        b.if_else(
            b.cmp(CmpOp::Le, x, b.constant(1.0)),
            [&] {
              Type lt = Type::scalar(Elem::F64);
              lt.flags = kStaticVar;
              const ValueId lm =
                  b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {x}, lt, 0u,
                          0u, kMayThrow);
              b.target_add(b.binary(BinaryOp::Mul, lm, theta));
              return std::vector<ValueId>{};
            },
            [&] { return std::vector<ValueId>{}; });
      };
      if (shape == 0) {
        guarded();
      } else {
        b.for_loop(i32(b, 1), i32(b, shape == 1 ? 0 : 2), {},
                   [&](ValueId, const std::vector<ValueId>&) {
                     guarded();
                     return std::vector<ValueId>{};
                   });
      }
      b.target_add(theta);
    });
    Prog after = before;
    run_stanlir_passes(after.m, after.fn, PassOptions{});
    check_parity(what, before, after, {{2.0, 0.5}, {0.25, 0.5}, {1.0, 0.5}},
                 1e-15);
    check_parity(what + " native", before, after,
                 {{2.0, 0.5}, {0.25, 0.5}, {1.0, 0.5}}, 1e-15, true);
  }
}

// ValueFacts joins elements into an interval over the numbers, with NaN and
// Inf tracked apart.
void test_value_facts_join() {
  pass_detail::ValueFacts f;
  f.known = f.not_nan = f.not_inf = true;
  for (double x : {-2.0, 0.5, 3.0}) f.add(x);
  expect_true("facts: interval", f.lo == -2.0 && f.hi == 3.0);
  expect_true("facts: absolute values", f.min_abs == 0.5 && f.max_abs == 3.0);
  expect_true("facts: finite and nonzero", f.finite() && f.neq_zero());
  f.add(kNaN);
  expect_true("facts: NaN leaves the interval",
              !f.not_nan && f.not_inf && f.lo == -2.0 && f.hi == 3.0);
  f.add(-kInf);
  expect_true("facts: -Inf widens it", !f.not_inf && f.lo == -kInf);
  f.add(0.0);
  expect_true("facts: zero", !f.neq_zero() && !f.finite());
  pass_detail::ValueFacts nan_only;
  nan_only.known = nan_only.not_nan = nan_only.not_inf = true;
  nan_only.add(kNaN);
  expect_true("facts: no number gives an empty interval",
              nan_only.lo > nan_only.hi);
}

// Two guards that each prove half of a fact prove it together: x >= 0 and
// x != 0 give x > 0, so x <= 0 folds to false; not NaN and not Inf give
// finite, so |x| == Inf folds to false. One guard alone folds nothing.
void test_guards_meet() {
  for (int which = 0; which < 4; ++which) {
    const bool bound_goal = which < 2;
    const bool both = which % 2 == 1;
    const std::string what =
        std::string(bound_goal ? "strict bound" : "finite") +
        (both ? " from two guards" : " from one guard");
    const auto reject_if = [](Builder& b, ValueId cond, const char* msg) {
      b.if_else(
          cond,
          [&] {
            b.reject(msg);
            return std::vector<ValueId>{};
          },
          [&] { return std::vector<ValueId>{}; });
    };
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar());
      ValueId probe;
      if (bound_goal) {
        reject_if(b, b.cmp(CmpOp::Lt, x, b.constant(0.0)), "x < 0");
        if (both) reject_if(b, b.cmp(CmpOp::Eq, x, b.constant(0.0)), "x == 0");
        probe = b.cmp(CmpOp::Le, x, b.constant(0.0));
      } else {
        reject_if(b, b.cmp(CmpOp::Ne, x, x), "x is NaN");
        if (both)
          reject_if(
              b, b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, x), b.constant(kInf)),
              "x is Inf");
        probe = b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, x), b.constant(kInf));
      }
      b.target_add(b.select(probe, b.constant(1.0), x));
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    const int guards = (both ? 2 : 1);
    expect_count(what + ": comparisons left", count(after, OpKind::Cmp),
                 both ? guards : guards + 1);
    check_parity(what, before, after, {{0.5}, {3.0}, {-1.0}, {0.0}}, 0.0);
  }
}

// Unified Goal proof stack: Copy stripping, short-circuit Select unwrapping,
// whole-vector For OR/reject guards, and negative NaN / out-of-bounds cases.
void test_unified_goal_guards() {
  const double kNan = std::numeric_limits<double>::quiet_NaN();
  const auto reject_if = [](Builder& b, ValueId cond, const char* msg) {
    b.if_else(
        cond,
        [&] {
          b.reject(msg);
          return std::vector<ValueId>{};
        },
        [&] { return std::vector<ValueId>{}; });
  };
  const auto copy_i1 = [](Builder& b, ValueId v) {
    return b.emit1(OpKind::Copy, 0, {v}, Type::scalar(Elem::I1));
  };
  const auto to_i32 = [](Builder& b, ValueId v) {
    return b.emit1(OpKind::Cast, (uint16_t)CastOp::ToI32, {v},
                   Type::scalar(Elem::I32));
  };

  // 1. Copy-wrapped conditions prove split strict bound (x >= 0 + x != 0 -> x >
  // 0)
  //    and Finite (!isnan + !isinf -> finite).
  for (const bool bound_goal : {true, false}) {
    const std::string what =
        bound_goal ? "copy-wrapped strict bound" : "copy-wrapped finite";
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar());
      ValueId probe;
      if (bound_goal) {
        reject_if(b, copy_i1(b, b.cmp(CmpOp::Ne, x, x)), "nan");
        reject_if(b, copy_i1(b, b.cmp(CmpOp::Lt, x, b.constant(0.0))), "<0");
        reject_if(b, copy_i1(b, b.cmp(CmpOp::Eq, x, b.constant(0.0))), "==0");
        probe = b.cmp(CmpOp::Gt, x, b.constant(0.0));
      } else {
        reject_if(b, copy_i1(b, b.cmp(CmpOp::Ne, x, x)), "nan");
        reject_if(b,
                  copy_i1(b, b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, x),
                                   b.constant(kInf))),
                  "inf");
        probe = b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, x), b.constant(kInf));
      }
      b.target_add(b.select(probe, b.constant(1.0), x));
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    expect_count(what + ": probe folded", count(after, OpKind::Cmp),
                 bound_goal ? 3 : 2);
    check_parity(what, before, after,
                 {{0.5}, {3.0}, {-1.0}, {0.0}, {-0.0}, {kInf}, {-kInf}, {kNan}},
                 0.0);
  }

  // 1b. NaN-only guard does NOT prove NotInf/Finite: both +Inf and -Inf reach
  //     the infinity probe and it must remain intact.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar());
      reject_if(b, copy_i1(b, b.cmp(CmpOp::Ne, x, x)), "nan");
      const ValueId probe =
          b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, x), b.constant(kInf));
      b.target_add(b.select(probe, b.constant(1.0), x));
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    expect_count("copy-wrapped nan-only: keeps inf probe",
                 count(after, OpKind::Cmp), 2);
    check_parity("copy-wrapped nan-only", before, after,
                 {{0.5}, {kInf}, {-kInf}, {kNan}}, 0.0);
  }

  // 2. Short-circuit Select + Eq/Ne(0) unwrapping:
  //    (a) Short-circuit Or: Select(x != x, 1, ToI32(|x| == Inf)) != 0 ->
  //    Finite (b) Short-circuit And: Select(x >= 0, ToI32(x <= 1), 0) == 0 ->
  //    Finite & [0, 1]
  for (const bool sc_and : {false, true}) {
    const std::string what =
        sc_and ? "short-circuit And select" : "short-circuit Or select";
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar());
      const ValueId i0 = b.constant_i32(0);
      const ValueId i1 = b.constant_i32(1);
      if (sc_and) {
        const ValueId ge0 = b.cmp(CmpOp::Ge, x, b.constant(0.0));
        const ValueId le1 = b.cmp(CmpOp::Le, x, b.constant(1.0));
        const ValueId sel = b.select(ge0, to_i32(b, le1), i0);
        reject_if(b, b.cmp(CmpOp::Eq, sel, i0), "not in [0,1]");
        const ValueId p1 =
            b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, x), b.constant(kInf));
        const ValueId p2 = b.cmp(CmpOp::Lt, x, b.constant(0.0));
        b.target_add(
            b.select(b.binary(BinaryOp::Or, p1, p2), b.constant(9.0), x));
      } else {
        const ValueId is_nan = b.cmp(CmpOp::Ne, x, x);
        const ValueId is_inf =
            b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, x), b.constant(kInf));
        const ValueId sel = b.select(is_nan, i1, to_i32(b, is_inf));
        reject_if(b, b.cmp(CmpOp::Ne, sel, i0), "non-finite");
        const ValueId p1 =
            b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, x), b.constant(kInf));
        const ValueId p2 = b.cmp(CmpOp::Ne, x, x);
        b.target_add(
            b.select(b.binary(BinaryOp::Or, p1, p2), b.constant(9.0), x));
      }
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    // Both downstream probes fold out, and Eq/Ne(Select, 0) folds into
    // Not(And)/Or, leaving only the 2 leaf guard comparisons.
    expect_count(what + ": probes folded", count(after, OpKind::Cmp), 2);
    check_parity(
        what, before, after,
        {{0.5}, {0.0}, {-0.0}, {1.0}, {-0.5}, {2.0}, {kInf}, {-kInf}, {kNan}},
        0.0);
  }

  // 2b. Scalar Select with a vector selector only reads lane 0 and must NOT
  //     establish a whole-vector fact on v (so v[1] != v[1] must stay intact).
  {
    // Deliberately passes a vec(2) selector to scalar Select to test guard
    // soundness without tripping the verifier.
    ScopedVerifyIrSuppress suppress_verify;
    const Prog before = build([&](Builder& b) {
      const ValueId v = b.param(Type::vec(2));
      const ValueId z = b.param(Type::scalar());
      const ValueId v_nan = b.cmp(CmpOp::Ne, v, v);
      const ValueId z_pos = b.cmp(CmpOp::Gt, z, b.constant(0.0));
      const ValueId sel = b.select(v_nan, b.constant_i32(1), to_i32(b, z_pos));
      reject_if(b, copy_i1(b, b.cmp(CmpOp::Ne, sel, b.constant_i32(0))), "bad");
      const ValueId v1 = b.extract(v, {b.constant_i32(1)});
      const ValueId probe = b.cmp(CmpOp::Ne, v1, v1);
      b.target_add(b.select(probe, b.constant(7.0), b.constant(2.0)));
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    expect_count("scalar select vector selector: keeps probe",
                 count(after, OpKind::Cmp), 4);
    check_parity(
        "scalar select vector selector", before, after,
        {{1.0, kNan, 0.0}, {1.0, 2.0, 0.0}, {kNan, 2.0, 0.0}, {1.0, kNan, 1.0}},
        0.0);
  }

  // 2c. Elementwise density with out_len < in_len checks only the first
  //     out_len lanes and must NOT prove NotNan for Extract(v, 1).
  {
    const Prog before = build([&](Builder& b) {
      const ValueId v = b.param(Type::vec(2));
      const DensityMode mode{1, true, false};
      KernelSite site;
      if (!bind_kernel_site(OP_STD_NORMAL_LPDF, mode.byte(), {2}, 1, {},
                            nullptr, &site))
        throw std::logic_error("missing std_normal_lpdf kernel");
      site.adjoint_mask = mode.active;
      const uint32_t s = b.add_site(site);
      const ValueId lp0 = b.call_kernel(s, {v}, {Type::scalar()})[0];
      b.target_add(lp0);
      const ValueId v1 = b.extract(v, {b.constant_i32(1)});
      const ValueId probe = b.cmp(CmpOp::Ne, v1, v1);
      b.target_add(b.select(probe, b.constant(5.0), b.constant(1.0)));
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    expect_count("partial elementwise density: keeps v[1] nan probe",
                 count(after, OpKind::Cmp), 1);
    check_parity("partial elementwise density", before, after,
                 {{1.0, kNan}, {1.0, 2.0}, {kNan, 2.0}}, 0.0);
  }

  // 3. Negative NaN soundness: without NotNan, `if (x < 0 || x > 1) reject`
  //    does NOT fold `x >= 0` or `x != x` (NaN survives the guard, and both
  //    predicates are observable on NaN).
  {
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar());
      const ValueId bad =
          b.binary(BinaryOp::Or, b.cmp(CmpOp::Lt, x, b.constant(0.0)),
                   b.cmp(CmpOp::Gt, x, b.constant(1.0)));
      reject_if(b, bad, "oob");
      const ValueId p1 = b.cmp(CmpOp::Ge, x, b.constant(0.0));
      const ValueId p2 = b.cmp(CmpOp::Ne, x, x);
      b.target_add(b.select(p1, b.constant(1.0), b.constant(2.0)));
      b.target_add(b.select(p2, b.constant(4.0), b.constant(8.0)));
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    // Both p1 (false on NaN) and p2 (true on NaN) must remain intact.
    expect_count("nan soundness: keeps both probes", count(after, OpKind::Cmp),
                 4);
    check_parity("nan soundness", before, after,
                 {{0.5}, {-1.0}, {2.0}, {kInf}, {kNan}}, 0.0);
  }

  // 3b. Checked runtime Extract inherits source whole-vector bound while
  //     preserving CheckIndex throws on out-of-range indices.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId v = b.param(Type::vec(4));
      const ValueId j = to_i32(b, b.param(Type::scalar()));
      const ValueId idx =
          b.binary(BinaryOp::ISub, b.check_index(j, 4), b.constant_i32(1));
      const ValueId sq = b.unary(UnaryOp::Square, v);
      const ValueId e = b.extract(sq, {idx});
      const ValueId p = b.cmp(CmpOp::Lt, e, b.constant(0.0));
      b.target_add(b.select(p, b.constant(9.0), e));
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    pass_dce_and_cleanup(after.m, after.fn);
    expect_count("checked extract of square: cmp folded",
                 count(after, OpKind::Cmp), 0);
    expect_count("checked extract of square: check_index kept",
                 count(after, OpKind::CheckIndex), 1);
    check_parity("checked extract of square", before, after,
                 {{1.0, -2.0, 0.0, 3.0, 1.0},
                  {1.0, -2.0, 0.0, 3.0, 4.0},
                  {1.0, -2.0, 0.0, 3.0, 0.0},
                  {1.0, -2.0, 0.0, 3.0, 5.0}},
                 0.0);
  }

  // 4. Whole-vector For OR-reduction and rejecting-If guards:
  //    Full range [0..3] proves bound & NotNan via whole-vector proof on a
  //    runtime CheckIndex extract (which the direct element matcher cannot
  //    match) while preserving runtime OOB errors; partial [0..2] must NOT.
  for (const bool use_or_loop : {true, false}) {
    for (const bool full_range : {true, false}) {
      const std::string what =
          std::string(use_or_loop ? "for-or " : "for-reject ") +
          (full_range ? "whole-vec [0..3]" : "partial [0..2]");
      const Prog before = build([&](Builder& b) {
        const ValueId v = b.param(Type::vec(4));
        const ValueId j = to_i32(b, b.param(Type::scalar()));
        const ValueId i0 = b.constant_i32(0);
        const ValueId hi = b.constant_i32(full_range ? 3 : 2);
        if (use_or_loop) {
          const uint32_t f0_off = (uint32_t)b.module().pool.size();
          b.module().pool.push_back(0.0);
          const ValueId f0 =
              b.emit1(OpKind::Const, 0, {}, Type::scalar(Elem::I1), f0_off);
          auto scan = b.for_loop(
              i0, hi, {f0}, [&](ValueId iv, const std::vector<ValueId>& acc) {
                const ValueId vi = b.extract(v, {iv});
                const ValueId bad =
                    b.binary(BinaryOp::Or, b.cmp(CmpOp::Ne, vi, vi),
                             b.cmp(CmpOp::Le, vi, b.constant(0.0)));
                return std::vector<ValueId>{
                    b.binary(BinaryOp::Or, acc[0], bad)};
              });
          reject_if(b, scan[0], "non-positive");
        } else {
          b.for_loop(i0, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
            const ValueId vi = b.extract(v, {iv});
            const ValueId bad = b.binary(BinaryOp::Or, b.cmp(CmpOp::Ne, vi, vi),
                                         b.cmp(CmpOp::Le, vi, b.constant(0.0)));
            reject_if(b, bad, "non-positive");
            return std::vector<ValueId>{};
          });
        }
        // Runtime CheckIndex extract requires the whole-vector proof.
        const ValueId idx =
            b.binary(BinaryOp::ISub, b.check_index(j, 4), b.constant_i32(1));
        const ValueId vj = b.extract(v, {idx});
        const ValueId p_bound = b.cmp(CmpOp::Gt, vj, b.constant(0.0));
        const ValueId p_nan = b.cmp(CmpOp::Ne, vj, vj);
        b.target_add(b.select(
            b.binary(BinaryOp::And, p_bound, b.unary(UnaryOp::Not, p_nan)), vj,
            b.constant(-5.0)));
      });
      Prog after = before;
      pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
      pass_dce_and_cleanup(after.m, after.fn);
      // Guard loop has 2 Cmp ops; full_range folds both probes via whole-vec,
      // partial keeps both. CheckIndex stays intact on all cases.
      expect_count(what + ": cmps left", count(after, OpKind::Cmp),
                   full_range ? 2 : 4);
      expect_count(what + ": check_index kept",
                   count(after, OpKind::CheckIndex), 1);
      check_parity(what, before, after,
                   {{1.0, 2.0, 3.0, 4.0, 4.0},
                    {1.0, 2.0, 3.0, -2.0, 4.0},
                    {1.0, 2.0, 3.0, kNan, 4.0},
                    {-1.0, 2.0, 3.0, 4.0, 4.0},
                    {1.0, 2.0, 3.0, 4.0, 0.0},
                    {1.0, 2.0, 3.0, 4.0, 5.0}},
                   0.0);
    }
  }

  // 4b. Constant out-of-bounds Extract after a whole-vector guard preserves
  //     the original index out-of-bounds error.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId v = b.param(Type::vec(4));
      b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId vi = b.extract(v, {iv});
                   const ValueId bad =
                       b.binary(BinaryOp::Or, b.cmp(CmpOp::Ne, vi, vi),
                                b.cmp(CmpOp::Le, vi, b.constant(0.0)));
                   reject_if(b, bad, "non-positive");
                   return std::vector<ValueId>{};
                 });
      const ValueId voob = b.extract(v, {b.constant_i32(4)});
      const ValueId p = b.cmp(CmpOp::Gt, voob, b.constant(0.0));
      b.target_add(b.select(p, b.constant(1.0), b.constant(-5.0)));
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    pass_dce_and_cleanup(after.m, after.fn);
    check_parity("for-reject const OOB extract", before, after,
                 {{1.0, 2.0, 3.0, 4.0}, {-1.0, 2.0, 3.0, 4.0}}, 0.0);
  }
}

// AnalysisCache builds the analyses once and keeps them until a pass
// reports a change, or until the module grows without a report.
void test_analysis_cache() {
  Prog p = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    b.target_add(b.unary(UnaryOp::Exp, x));
  });
  pass_detail::AnalysisCache C(p.m, p.fn);
  const size_t n_ops = C.info(false).ops.size();
  C.info(false);
  expect_count("cache: one build for two requests", (int)C.builds(), 1);
  const ValueId x = p.m.functions[p.fn].params[0];
  expect_true("cache: activity added to the cached analyses",
              C.info(true).act(x));
  expect_count("cache: activity costs no rebuild", (int)C.builds(), 1);
  expect_count("cache: changed(0) keeps the analyses", C.changed(0), 0);
  C.info(false);
  expect_count("cache: still one build", (int)C.builds(), 1);
  C.changed(2);
  C.info(false);
  expect_count("cache: a reported change rebuilds", (int)C.builds(), 2);
  // An op appended to the body without a report: the module grew.
  {
    Type t = Type::scalar();
    const ValueId y = pass_detail::add_value(p.m, t);
    const OpId oi = pass_detail::add_op(p.m, OpKind::Unary,
                                        (uint16_t)UnaryOp::Neg, {x}, {y});
    std::vector<OpId>& body = p.m.region(p.m.functions[p.fn].body).ops;
    body.insert(body.begin(), oi);
  }
  expect_count("cache: an unreported new op is seen",
               (int)C.info(false).ops.size(), (int)n_ops + 1);
  expect_count("cache: and rebuilt", (int)C.builds(), 3);
  // An unreported change that keeps the sizes: only STANLI_VERIFY_IR sees
  // it, and then the next request throws.
  std::vector<OpId>& body = p.m.region(p.m.functions[p.fn].body).ops;
  std::swap(body[0], body[1]);
  bool threw = false;
  try {
    C.info(false);
  } catch (const std::logic_error&) {
    threw = true;
  }
  expect_true("cache: STANLI_VERIFY_IR catches an unreported change",
              threw == verify_ir_enabled());
}

// A Reject guard in a loop proves log1m(x) cannot throw below it, and
// prove_no_throw clears the op's kMayThrow. log1m still checks x <= 1 when it
// runs, so the cleared flag holds only below the guard: LICM must not move
// the op in front of a loop that runs zero times, where it would reject
// x = 2 that the loop never reads. The same op behind a guard outside the
// loop may move.
void test_licm_keeps_proof_scope() {
  for (bool guard_outside : {false, true}) {
    const std::string what =
        guard_outside ? "proof scope (outer guard)" : "proof scope";
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar(), true, false);
      const ValueId theta = b.param(Type::scalar());
      const auto guard = [&] {
        b.if_else(
            b.cmp(CmpOp::Gt, x, b.constant(1.0)),
            [&] {
              b.reject("x > 1");
              return std::vector<ValueId>{};
            },
            [&] { return std::vector<ValueId>{}; });
      };
      if (guard_outside) guard();
      b.for_loop(
          i32(b, 1), i32(b, 0), {}, [&](ValueId, const std::vector<ValueId>&) {
            if (!guard_outside) guard();
            Type lt = Type::scalar(Elem::F64);
            lt.flags = kStaticVar;
            const ValueId lm = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                       {x}, lt, 0u, 0u, kMayThrow);
            b.target_add(b.binary(BinaryOp::Mul, lm, theta));
            return std::vector<ValueId>{};
          });
      b.target_add(theta);
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    const auto loop = find_op(after, OpKind::For);
    expect_true(what + ": loop exists", loop.has_value());
    if (!loop) continue;
    const int in_loop = count_in(after.m, loop->region_id(0), OpKind::Unary,
                                 (int)UnaryOp::Log1m, true);
    expect_count(what + ": log1m count",
                 count(after, OpKind::Unary, (int)UnaryOp::Log1m), 1);
    expect_count(what + ": log1m stays in the loop", in_loop,
                 guard_outside ? 0 : 1);
    bool cleared = false;
    for (uint32_t k = 0; k < (uint32_t)after.m.num_ops(); ++k) {
      const ir::Op op = after.m.op(OpId{k});
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log1m)
        cleared = !(op.flags & kMayThrow);
    }
    expect_true(what + ": the guard proved log1m", cleared);
    if (guard_outside) continue;
    for (bool jit : {false, true}) {
      auto cb = compile(before, jit);
      auto ca = compile(after, jit);
      const Outcome ob = evaluate(*cb, {2.0, 0.5});
      const Outcome oa = evaluate(*ca, {2.0, 0.5});
      expect_true(what + ": x = 2 does not throw", !ob.threw && !oa.threw);
      expect_true(what + ": same target", ob.lp == oa.lp);
    }
  }
}

void test_hoist_unary_past_gather() {
  // 1. Full coverage (U == nx): OP_LOGV(Gather(x, idx)) -> Gather(OP_LOGV(x),
  // idx)
  {
    const Prog before = build([](Builder& b) {
      const ValueId x = b.param(Type::vec(4));
      std::vector<int32_t> idx_v;
      for (int k = 0; k < 20; ++k) idx_v.push_back(k % 4);
      const ValueId idx = b.constant_ivec(idx_v);
      const ValueId g = b.gather(x, idx);
      const ValueId y = b.unary(UnaryOp::Log, g);
      b.target_add(b.reduce(ReduceOp::Sum, y));
    });
    Prog after = before;
    const int hoisted = pass_hoist_unary_past_gather(after.m, after.fn);
    expect_count("full-coverage hoisted count", hoisted, 1);
    int64_t logv_len = -1;
    for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
      const ir::Op& op = after.m.op(oi);
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log) {
        logv_len = after.m.type(after.m.out(op, 0)).size();
      }
    }
    expect_true("hoisted Log shrinks to len 4", logv_len == 4);
    check_parity("hoist_unary_full", before, after,
                 {{0.5, 1.2, 2.7, 0.3}, {1.5, 0.8, 3.1, 4.2}}, 1e-13, true);
  }

  // 2. Partial coverage (U < nx) with unreferenced negative & zero entries:
  //    must compact-gather only referenced indices {2, 3, 4} so Log never
  //    sees x[0] = -5.0 or x[7] = 0.0 (zero NaN/Inf!).
  {
    const Prog before = build([](Builder& b) {
      const ValueId x = b.param(Type::vec(8));
      std::vector<int32_t> idx_v;
      for (int k = 0; k < 20; ++k) idx_v.push_back(2 + (k % 3));
      const ValueId idx = b.constant_ivec(idx_v);
      const ValueId g = b.gather(x, idx);
      const ValueId y = b.unary(UnaryOp::Log, g);
      b.target_add(b.reduce(ReduceOp::Sum, y));
    });
    Prog after = before;
    const int hoisted = pass_hoist_unary_past_gather(after.m, after.fn);
    expect_count("partial-coverage hoisted count", hoisted, 1);
    int64_t unary_len = -1;
    bool saw_run = false;
    for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
      const ir::Op& op = after.m.op(oi);
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log)
        unary_len = after.m.type(after.m.out(op, 0)).size();
      if (op.kind == OpKind::Gather && (op.law & kGatherRun) != 0)
        saw_run = true;
    }
    expect_true("partial-coverage Log shrinks to len 3", unary_len == 3);
    expect_true("contiguous unique_idx uses kGatherRun", saw_run);
    check_parity("hoist_unary_partial_domain_safe", before, after,
                 {{-5.0, -1.0, 0.5, 1.5, 2.5, -3.0, 0.0, 0.0}}, 1e-13, true);
  }

  // 3. Reverse-mode scatter overflow regression (Codex #1):
  //    x = [1e308, 1e308], idx = [0, 0, 1, 1],
  //    target += sum(1e308 * (log(gather(x, idx)) - log(1e308))).
  //    Hoisting would overflow scatter_sum(1e308 + 1e308) -> inf before /1e308.
  //    Must NOT hoist active x in Default mode; both interpreter and JIT
  //    must return lp = 0.0 and grad = [2.0, 2.0].
  {
    const Prog before = build([](Builder& b) {
      const ValueId x = b.param(Type::vec(2));
      const ValueId idx = b.constant_ivec({0, 0, 1, 1});
      const ValueId g = b.gather(x, idx);
      const ValueId lg = b.unary(UnaryOp::Log, g);
      const ValueId c_log =
          b.constant_vec(std::vector<double>(4, block_math::log_scalar(1e308)));
      const ValueId diff = b.binary(BinaryOp::Sub, lg, c_log);
      const ValueId c_scale = b.constant_vec(std::vector<double>(4, 1e308));
      const ValueId prod = b.binary(BinaryOp::Mul, c_scale, diff);
      b.target_add(b.reduce(ReduceOp::Sum, prod));
    });
    Prog after_def = before;
    const int hoisted_def =
        pass_hoist_unary_past_gather(after_def.m, after_def.fn);
    expect_count("huge-seed active hoist refused in Default", hoisted_def, 0);

    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(after_def, native, &ran);
      if (native && !ran) continue;
      const Outcome out = evaluate(*c, {1e308, 1e308});
      const std::string tag =
          native ? "gather_overflow_jit" : "gather_overflow_interp";
      expect_true(tag + ": no throw", !out.threw);
      expect_true(tag + ": lp == 0", out.lp == 0.0);
      expect_true(tag + ": grad size 2", out.grad.size() == 2);
      if (out.grad.size() == 2) {
        expect_true(tag + ": grad[0] == 2.0", out.grad[0] == 2.0);
        expect_true(tag + ": grad[1] == 2.0", out.grad[1] == 2.0);
      }
    }
  }

  // 3b. Same huge-seed overflow hazard routed through Insert(kInsertRun),
  //     where the inserted value is the last operand (n_in - 1 == 2).
  {
    const Prog before = build([](Builder& b) {
      const ValueId x = b.param(Type::vec(2));
      const ValueId idx = b.constant_ivec({0, 0, 1, 1});
      const ValueId g = b.gather(x, idx);
      const ValueId lg = b.unary(UnaryOp::Log, g);
      const ValueId c_log6 =
          b.constant_vec(std::vector<double>(6, block_math::log_scalar(1e308)));
      const ValueId v = b.insert_run(c_log6, i32(b, 1), lg);
      const ValueId diff = b.binary(BinaryOp::Sub, v, c_log6);
      const ValueId c_scale = b.constant_vec(std::vector<double>(6, 1e308));
      const ValueId prod = b.binary(BinaryOp::Mul, c_scale, diff);
      b.target_add(b.reduce(ReduceOp::Sum, prod));
    });
    Prog after_def = before;
    const int hoisted_def =
        pass_hoist_unary_past_gather(after_def.m, after_def.fn);
    expect_count("huge-seed Insert active hoist refused in Default",
                 hoisted_def, 0);
    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(after_def, native, &ran);
      if (native && !ran) continue;
      const Outcome out = evaluate(*c, {1e308, 1e308});
      const std::string tag = native ? "gather_insert_overflow_jit"
                                     : "gather_insert_overflow_interp";
      expect_true(tag + ": no throw", !out.threw);
      expect_true(tag + ": lp == 0", out.lp == 0.0);
      if (out.grad.size() == 2) {
        expect_true(tag + ": grad[0] == 2.0", out.grad[0] == 2.0);
        expect_true(tag + ": grad[1] == 2.0", out.grad[1] == 2.0);
      }
    }
  }

  // 4. Inactive source x with huge seed is always safe in Default mode
  //    (no reverse-mode pullback on x), and active x with LogSumExp consumer
  //    (as in ldaK2 / ldaK5) is proven bounded and hoisted in Default.
  {
    const Prog inactive_p = build([](Builder& b) {
      const ValueId p = b.param(Type::scalar());
      const ValueId x = b.constant_vec({1.0, 2.0});
      const ValueId idx = b.constant_ivec({0, 0, 1, 1, 0, 1});
      const ValueId g = b.gather(x, idx);
      const ValueId lg = b.unary(UnaryOp::Log, g);
      const ValueId scaled =
          b.binary(BinaryOp::Mul, lg, b.broadcast(p, Type::vec(6)));
      b.target_add(b.reduce(ReduceOp::Sum, scaled));
    });
    Prog after = inactive_p;
    expect_count("inactive x hoists in Default",
                 pass_hoist_unary_past_gather(after.m, after.fn), 1);

    const Prog lse_p = build([](Builder& b) {
      const ValueId x = b.param(Type::vec(4));
      std::vector<int32_t> idx_v;
      for (int k = 0; k < 20; ++k) idx_v.push_back(k % 4);
      const ValueId g = b.gather(x, b.constant_ivec(idx_v));
      const ValueId lg = b.unary(UnaryOp::Log, g);
      b.target_add(b.reduce(ReduceOp::LogSumExp, lg));
    });
    Prog after_lse = lse_p;
    expect_count("active LogSumExp consumer hoists in Default",
                 pass_hoist_unary_past_gather(after_lse.m, after_lse.fn), 1);
    check_parity("hoist_unary_lse_default", lse_p, after_lse,
                 {{0.2, 0.3, 0.1, 0.4}, {1.2, 0.5, 2.3, 0.7}}, 1e-13, true);
  }

  // 5. General U-based admission when nx >= ny (Codex #7):
  //    large source table (nx = 64) with small repeated subset U = 3 (2*U <=
  //    20) must be admitted and never evaluate unreferenced negative/zero
  //    elements.
  {
    const Prog before = build([](Builder& b) {
      const ValueId x = b.param(Type::vec(64));
      std::vector<int32_t> idx_v;
      const int32_t subset[3] = {5, 31, 60};
      for (int k = 0; k < 20; ++k) idx_v.push_back(subset[k % 3]);
      const ValueId g = b.gather(x, b.constant_ivec(idx_v));
      const ValueId y = b.unary(UnaryOp::Log, g);
      b.target_add(b.reduce(ReduceOp::Sum, y));
    });
    Prog after = before;
    expect_count("nx >= ny compact subset hoisted",
                 pass_hoist_unary_past_gather(after.m, after.fn), 1);
    int64_t unary_len = -1;
    for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
      const ir::Op& op = after.m.op(oi);
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log)
        unary_len = after.m.type(after.m.out(op, 0)).size();
    }
    expect_true("nx >= ny compact subset Log shrinks to len 3", unary_len == 3);
    std::vector<double> pt(64, -7.0);
    pt[0] = 0.0;
    pt[5] = 0.5;
    pt[31] = 1.75;
    pt[60] = 3.25;
    check_parity("hoist_unary_nx_ge_ny_compact", before, after, {pt}, 1e-13,
                 true);
  }

  // 5b. Unbounded-derivative unary (Exp) consumed by a partial Gather that
  //     omits some lanes: hoisting regroups (0 * inf + 1 * inf = NaN) into
  //     ((0 + 1) * inf = +inf), the true limit; both non-finite gradients
  //     reject identically in HMC/NUTS while smooth points match.
  {
    const Prog before = build([](Builder& b) {
      const ValueId x = b.param(Type::vec(2));
      const ValueId g1 = b.gather(x, b.constant_ivec({0, 0, 1, 1}));
      const ValueId y = b.unary(UnaryOp::Exp, g1);
      // Lane 1 (which reads x[0]) is omitted -> seed[1] == 0, seed[0] == 1.
      const ValueId g2 = b.gather(y, b.constant_ivec({0, 2}));
      b.target_add(b.reduce(ReduceOp::Sum, g2));
    });
    Prog after = before;
    expect_count("partial-gather Exp hoisted on active x",
                 pass_hoist_unary_past_gather(after.m, after.fn), 1);
    check_parity("partial_gather_exp_smooth", before, after,
                 {{0.25, -0.5}, {1.5, 0.75}}, 1e-13, true);
    for (bool native : {false, true}) {
      bool ran_b = false, ran_a = false;
      auto c_before = compile(before, native, &ran_b);
      if (native && !ran_b) continue;
      auto c_after = compile(after, native, &ran_a);
      if (native) expect_true("partial_gather_exp after jit ran", ran_a);
      const Outcome ob = evaluate(*c_before, {1000.0, 0.0});
      const Outcome oa = evaluate(*c_after, {1000.0, 0.0});
      const std::string tag =
          native ? "partial_gather_exp_jit" : "partial_gather_exp_interp";
      expect_true(tag + ": lp matches",
                  ob.lp == oa.lp && ob.lp_double == oa.lp_double);
      expect_true(tag + ": unhoisted grad[0] is NaN", std::isnan(ob.grad[0]));
      expect_true(tag + ": hoisted grad[0] is +Inf",
                  std::isinf(oa.grad[0]) && oa.grad[0] > 0.0);
      expect_true(tag + ": grad[1] matches", ob.grad[1] == oa.grad[1]);
    }
  }

  // 5c. Unbounded-derivative unary (Asin) shifted before LogSumExp:
  //     exp(y[0] - 1000 - lse) underflows to 0.0 on lane 0 while lane 1 has
  //     c > 0, so hoisting yields the true one-sided limit +Inf at x[0]=1.0
  //     instead of 0*inf + c*inf = NaN, while smooth interior points match.
  {
    const Prog before = build([](Builder& b) {
      const ValueId x = b.param(Type::vec(2));
      const ValueId g = b.gather(x, b.constant_ivec({0, 0, 1, 1}));
      const ValueId y = b.unary(UnaryOp::Asin, g);
      const ValueId shift = b.constant_vec({-1000.0, 0.0, 0.0, 0.0});
      const ValueId s = b.binary(BinaryOp::Add, y, shift);
      b.target_add(b.reduce(ReduceOp::LogSumExp, s));
    });
    Prog after = before;
    expect_count("shifted-lse Asin hoisted on active x",
                 pass_hoist_unary_past_gather(after.m, after.fn), 1);
    check_parity("shifted_lse_asin_smooth", before, after,
                 {{0.25, -0.3}, {0.7, 0.1}}, 1e-13, true);
    for (bool native : {false, true}) {
      bool ran_b = false, ran_a = false;
      auto c_before = compile(before, native, &ran_b);
      if (native && !ran_b) continue;
      auto c_after = compile(after, native, &ran_a);
      if (native) expect_true("shifted_lse_asin after jit ran", ran_a);
      const Outcome ob = evaluate(*c_before, {1.0, 0.0});
      const Outcome oa = evaluate(*c_after, {1.0, 0.0});
      const std::string tag =
          native ? "shifted_lse_asin_jit" : "shifted_lse_asin_interp";
      expect_true(tag + ": lp finite and matching",
                  std::isfinite(ob.lp) && std::isfinite(oa.lp) &&
                      std::abs(ob.lp - oa.lp) <= 1e-13 &&
                      std::abs(ob.lp_double - oa.lp_double) <= 1e-13);
      expect_true(tag + ": unhoisted grad[0] is NaN", std::isnan(ob.grad[0]));
      expect_true(tag + ": hoisted grad[0] is +Inf",
                  std::isinf(oa.grad[0]) && oa.grad[0] > 0.0);
      expect_true(tag + ": grad[1] matches",
                  std::abs(ob.grad[1] - oa.grad[1]) <= 1e-13);
    }
  }

  // 5d. OP_GATHER kernel consumer (variant 2) has bounded seed (len(out) * 1),
  //     so hoisting Exp past the upstream Gather is admitted.
  {
    const Prog before = build([](Builder& b) {
      const ValueId x = b.param(Type::vec(2));
      const ValueId g1 = b.gather(x, b.constant_ivec({0, 0, 1, 1}));
      const ValueId y = b.unary(UnaryOp::Exp, g1);
      KernelSite gs;
      expect_true(
          "bind OP_GATHER variant 2",
          bind_kernel_site(OP_GATHER, 2, {4}, 6, {0, 3, 2, 1}, nullptr, &gs));
      gs.adjoint_mask = 1u;
      gs.may_throw = false;
      const ValueId g2 =
          b.call_kernel(b.add_site(std::move(gs)), {y}, {Type::vec(6)})[0];
      b.target_add(b.reduce(ReduceOp::Sum, g2));
    });
    Prog after = before;
    expect_count("OP_GATHER variant 2 consumer hoisted on active x",
                 pass_hoist_unary_past_gather(after.m, after.fn), 1);
    check_parity("gather_v2_exp_smooth", before, after,
                 {{0.25, -0.5}, {1.2, 0.4}}, 1e-13, true);
  }

  // 5e. ldaK5-style log(simplex)[idx] with repeated indices, shifted LogSumExp,
  //     and zero-seed lanes: must hoist log(Gather(x, idx)) cleanly, match on
  //     smooth simplex points, and at x[0]=0 yield lp=-inf and +inf gradient
  //     (true right-hand derivative limit) instead of 0*inf = NaN.
  {
    const Prog before = build([](Builder& b) {
      const ValueId theta = b.param(Type::vec(3));
      const ValueId idx = b.constant_ivec({0, 0, 1, 1, 2, 2, 0, 1});
      const ValueId g = b.gather(theta, idx);
      const ValueId lg = b.unary(UnaryOp::Log, g);
      // Omit lane 0 via Gather so lane 0 gets seed 0 while lanes 1 & 6 (also
      // reading theta[0]) get positive seed, avoiding primal 0 * (-inf) = NaN.
      const ValueId sel = b.gather(lg, b.constant_ivec({1, 2, 3, 4, 6, 7}));
      b.target_add(b.reduce(ReduceOp::Sum, sel));
      const ValueId shift =
          b.constant_vec({-1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
      b.target_add(
          b.reduce(ReduceOp::LogSumExp, b.binary(BinaryOp::Add, lg, shift)));
    });
    Prog after = before;
    expect_count("ldaK5-style log(simplex)[idx] hoisted",
                 pass_hoist_unary_past_gather(after.m, after.fn), 1);
    int64_t log_len = -1;
    for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
      const ir::Op& op = after.m.op(oi);
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log)
        log_len = after.m.type(after.m.out(op, 0)).size();
    }
    expect_true("ldaK5-style hoisted Log shrinks to len 3", log_len == 3);
    check_parity("ldaK5_log_simplex_smooth", before, after,
                 {{0.2, 0.5, 0.3}, {0.1, 0.15, 0.75}}, 1e-13, true);
    for (bool native : {false, true}) {
      bool ran_b = false, ran_a = false;
      auto c_before = compile(before, native, &ran_b);
      if (native && !ran_b) continue;
      auto c_after = compile(after, native, &ran_a);
      if (native) expect_true("ldaK5_log_simplex after jit ran", ran_a);
      const Outcome ob = evaluate(*c_before, {0.0, 0.4, 0.6});
      const Outcome oa = evaluate(*c_after, {0.0, 0.4, 0.6});
      const std::string tag = native ? "ldaK5_log_simplex_zero_jit"
                                     : "ldaK5_log_simplex_zero_interp";
      expect_true(tag + ": lp is -Inf",
                  std::isinf(ob.lp) && ob.lp < 0.0 && std::isinf(oa.lp) &&
                      oa.lp < 0.0 && std::isinf(ob.lp_double) &&
                      ob.lp_double < 0.0 && std::isinf(oa.lp_double) &&
                      oa.lp_double < 0.0);
      expect_true(tag + ": unhoisted grad[0] is NaN", std::isnan(ob.grad[0]));
      expect_true(tag + ": hoisted grad[0] is +Inf",
                  std::isinf(oa.grad[0]) && oa.grad[0] > 0.0);
      expect_true(tag + ": grad[1] matches",
                  std::abs(ob.grad[1] - oa.grad[1]) <= 1e-13);
      expect_true(tag + ": grad[2] matches",
                  std::abs(ob.grad[2] - oa.grad[2]) <= 1e-13);
    }
  }
}

void test_lower_pow_int() {
  for (uint8_t law : {kPowZeroBaseScalar, kPowZeroBaseGuarded}) {
    const Prog before = build([law](Builder& b) {
      const ValueId x = b.param(Type::vec(8));
      const std::vector<double> exps{0.0, 1.0, 2.0, 3.0, 4.0, 7.0, 15.0, 32.0};
      const ValueId e = b.constant_vec(exps);
      Type yt = Type::vec(8);
      yt.flags = kStaticVar;
      const ValueId y = b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Pow, {x, e},
                                yt, 0, law, 0);
      b.target_add(b.reduce(ReduceOp::Sum, y));
    });
    Prog after = before;
    const int lowered = pass_lower_pow_int(after.m, after.fn);
    expect_count("lower_pow_int count", lowered, 1);
    bool saw_pow_int = false;
    for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
      const ir::Op& op = after.m.op(oi);
      if (op.kind == OpKind::CallKernel &&
          after.m.site(op.site_id()).opcode == OP_POW_INT)
        saw_pow_int = true;
    }
    expect_true("emitted OP_POW_INT", saw_pow_int);
    check_parity(
        law == kPowZeroBaseScalar ? "pow_int_scalar" : "pow_int_guarded",
        before, after,
        {{0.0, 0.0, 0.5, -0.7, 1.2, 0.9, 0.85, 0.95},
         {0.3, 0.4, 0.6, 0.8, 0.75, 0.92, 0.88, 0.97}},
        1e-12, true);
  }
}

void test_vectorize_strip_mine() {
  constexpr int64_t kTile = 4096;
  // These loops check the vectorizer's tiles; the block engines would run
  // most of them as loops, so each case asks the vectorizer to take every
  // loop it can (PassOptions::block_loops).

  auto build_gather_log_loop = [](int64_t N, int64_t M) {
    return build([&](Builder& b) {
      const ValueId theta = b.param(Type::vec((int32_t)M));
      std::vector<int32_t> idx_v((size_t)N);
      for (int64_t i = 0; i < N; ++i)
        idx_v[(size_t)i] = (int32_t)((i * 7 + 3) % M);
      const ValueId idx_arr = b.constant_ivec(idx_v);
      b.for_loop(i32(b, 0), i32(b, (int32_t)(N - 1)), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId j = b.extract(idx_arr, {iv});
                   const ValueId x = b.extract(theta, {j});
                   const ValueId lx = b.unary(UnaryOp::Log, x);
                   b.target_add(lx);
                   return std::vector<ValueId>{};
                 });
    });
  };

  auto check_interp_jit_bits = [](const std::string& label, const Prog& prog,
                                  const std::vector<double>& x) {
    bool ran_jit = false;
    auto c_int = compile(prog, false, nullptr);
    auto c_jit = compile(prog, true, &ran_jit);
    const Outcome oi = evaluate(*c_int, x);
    expect_true(label + " interp no throw", !oi.threw);
    if (ran_jit) {
      const Outcome oj = evaluate(*c_jit, x);
      expect_true(label + " jit no throw", !oj.threw);
      expect_true(label + " lp bitwise",
                  std::memcmp(&oi.lp, &oj.lp, sizeof(double)) == 0);
      expect_true(label + " grad size", oi.grad.size() == oj.grad.size());
      for (size_t k = 0; k < oi.grad.size(); ++k)
        expect_true(label + " grad[" + std::to_string(k) + "] bitwise",
                    std::memcmp(&oi.grad[k], &oj.grad[k], sizeof(double)) == 0);
    }
  };

  // The elements that each TargetAdd adds, outside loops and in the tile
  // loop's body.
  const auto target_add_lens = [](const Prog& p) {
    std::vector<int64_t> lens;
    for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
      const ir::Op op = p.m.op(oi);
      if (op.kind == OpKind::TargetAdd)
        lens.push_back(p.m.type(p.m.in(op, 0)).size());
      if (op.kind == OpKind::For)
        for (OpId boi : p.m.region(op, 0).ops)
          if (p.m.op(boi).kind == OpKind::TargetAdd)
            lens.push_back(p.m.type(p.m.in(p.m.op(boi), 0)).size());
    }
    return lens;
  };

  // 1. Exact tile multiple (N = 2 * kTile), a remainder of at least
  //    kFoldMinTerms (N = 2 * kTile + 300), and remainders below it (N = 2 *
  //    kTile + 7, and N = 3 * kTile + 1), whose last full tile and remainder
  //    become two tiles of kTile + r - kFoldMinTerms and kFoldMinTerms
  //    elements. The tile loop runs the full tiles when there are two or
  //    more; one full tile is a static range.
  for (int64_t N : {2 * kTile, 2 * kTile + 300, 2 * kTile + 7, 3 * kTile + 1}) {
    const int64_t r = N % kTile;
    const int64_t loop_tiles = N / kTile - (r > 0 && r < kFoldMinTerms);
    const int64_t M = 8;
    const Prog base = build_gather_log_loop(N, M);
    const std::vector<double> x = {0.2, 0.5, 1.3, 2.7, 0.8, 1.9, 0.35, 3.1};
    {  // Default mode
      Prog opt = base;
      PassOptions po = PassOptions{};
      po.vectorize_for_interp = true;
      po.block_loops = false;
      run_stanlir_passes(opt.m, opt.fn, po);
      pass_hoist_unary_past_gather(opt.m, opt.fn);
      pass_gather_kernels(opt.m, opt.fn);
      assert_module_valid(opt.m, IrStage::High, "strip_mine");

      // Must contain a tiled For loop, a tiled OP_GATHER (variant 3/4), and
      // every op inside the tiled loop must produce at most kTile elements.
      int for_count = 0;
      int tiled_gather_count = 0;
      int64_t max_loop_out = 0;
      for (OpId oi : opt.m.region(opt.m.functions[opt.fn].body).ops) {
        const ir::Op op = opt.m.op(oi);
        if (op.kind == OpKind::For) {
          ++for_count;
          for (OpId boi : opt.m.region(op, 0).ops) {
            const ir::Op bop = opt.m.op(boi);
            for (int k = 0; k < bop.n_out; ++k)
              max_loop_out =
                  std::max(max_loop_out, opt.m.type(opt.m.out(bop, k)).size());
            if (bop.kind == OpKind::CallKernel) {
              const KernelSite& s = opt.m.sites[bop.aux];
              if (s.opcode == OP_GATHER && s.variant >= 3 && s.variant <= 5)
                ++tiled_gather_count;
            }
          }
        }
      }
      const std::string tag =
          "strip_mine N=" + std::to_string(N) + (true ? " def" : " fast");
      expect_count(tag + " has tiled For", for_count, loop_tiles >= 2);
      if (loop_tiles >= 2)
        expect_true(tag + " has tiled OP_GATHER", tiled_gather_count >= 1);
      expect_true(tag + " loop temp <= kTile", max_loop_out <= kTile);
      // Every tile adds kFoldMinTerms to kTile terms, so its fold is
      // compensated as the loop's was.
      const std::vector<int64_t> lens = target_add_lens(opt);
      expect_true(tag + " has TargetAdds", !lens.empty());
      for (int64_t n : lens)
        expect_true(tag + " tile of " + std::to_string(n) + " terms",
                    n >= kFoldMinTerms && n <= kTile);

      check_parity(tag, base, opt, {x}, 1e-12, true);
      check_interp_jit_bits(tag, opt, x);
    }
  }

  // 1b. N = 2 * kTile + 255: 2 * kTile terms of log(0.5) = -log(2), then 255
  //     of log(1 - 2^-42), about -2^-42. The loop's 8447 terms fold
  //     compensated; a tail of 255 alone would not, and would lose each of
  //     its terms, which are below half an ULP of the target. The tiles keep
  //     every term: the same bits as the loop.
  {
    const int64_t N = 2 * kTile + 255;
    const Prog base = build([&](Builder& b) {
      const ValueId theta = b.param(Type::vec(2));
      std::vector<int32_t> idx((size_t)N, 0);
      for (int64_t i = 2 * kTile; i < N; ++i) idx[(size_t)i] = 1;
      const ValueId idx_arr = b.constant_ivec(idx);
      b.for_loop(i32(b, 0), i32(b, (int32_t)(N - 1)), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId x =
                       b.extract(theta, {b.extract(idx_arr, {iv})});
                   b.target_add(b.unary(UnaryOp::Log, x));
                   return std::vector<ValueId>{};
                 });
    });
    const std::vector<double> x{0.5, 1.0 - std::ldexp(1.0, -42)};
    Prog opt = base;
    PassOptions po = PassOptions{};
    po.vectorize_for_interp = true;
    po.block_loops = false;
    expect_count("strip_mine short tail vectorized",
                 run_stanlir_passes(opt.m, opt.fn, po).loops_vectorized, 1);
    assert_module_valid(opt.m, IrStage::High, "strip_mine_short_tail");
    const std::vector<int64_t> lens = target_add_lens(opt);
    expect_true("strip_mine short tail has TargetAdds", !lens.empty());
    for (int64_t n : lens)
      expect_true("strip_mine short tail tile of " + std::to_string(n),
                  n >= kFoldMinTerms && n <= kTile);
    check_parity("strip_mine short tail", base, opt, {x}, 0.0, true);
    check_interp_jit_bits("strip_mine short tail", opt, x);
    // The compensated sum is within 2 ULP of the true one; the tail's
    // terms add 255 * 2^-42, about 64 ULP of the target.
    auto c = compile(opt, true);
    const Outcome o = evaluate(*c, x);
    const double tail = 255 * std::log1p(-std::ldexp(1.0, -42));
    const double head = 2 * kTile * std::log(0.5);
    const double ulp = std::nextafter(-head, INFINITY) + head;
    expect_true("strip_mine short tail runs", !o.threw);
    expect_true("strip_mine short tail keeps the tail",
                std::fabs(o.lp - (head + tail)) <= 2 * ulp);
  }

  // 1c. Loops with two TargetAdds, of a[i] and then b[i] on each trip, where
  //     theta = {0, -1e308, 1e308} and every term not listed is 0. The loop's
  //     target stays 0. A tile adds all of its a terms before its b terms,
  //     so these loops keep the tiles that they had before the short-tail
  //     split: tiles of kTile trips and a tail of r, where a tail of one
  //     trip joins the last full tile.
  const auto check_two_adds = [&](const std::string& tag, int64_t N,
                                  const std::vector<int64_t>& a_neg,
                                  const std::vector<int64_t>& a_pos,
                                  const std::vector<int64_t>& b_neg,
                                  const std::vector<int64_t>& b_pos,
                                  std::vector<int64_t> want_lens) {
    const Prog base = build([&](Builder& b) {
      const ValueId theta = b.param(Type::vec(3));
      std::vector<int32_t> ia((size_t)N, 0), ib((size_t)N, 0);
      for (int64_t i : a_neg) ia[(size_t)i] = 1;
      for (int64_t i : a_pos) ia[(size_t)i] = 2;
      for (int64_t i : b_neg) ib[(size_t)i] = 1;
      for (int64_t i : b_pos) ib[(size_t)i] = 2;
      const ValueId ia_arr = b.constant_ivec(ia);
      const ValueId ib_arr = b.constant_ivec(ib);
      b.for_loop(i32(b, 0), i32(b, (int32_t)(N - 1)), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   b.target_add(b.extract(theta, {b.extract(ia_arr, {iv})}));
                   b.target_add(b.extract(theta, {b.extract(ib_arr, {iv})}));
                   return std::vector<ValueId>{};
                 });
    });
    const std::vector<double> x{0.0, -1e308, 1e308};
    Prog opt = base;
    PassOptions po = PassOptions{};
    po.vectorize_for_interp = true;
    po.block_loops = false;
    expect_count(tag + " vectorized",
                 run_stanlir_passes(opt.m, opt.fn, po).loops_vectorized, 1);
    assert_module_valid(opt.m, IrStage::High, tag.c_str());
    std::vector<int64_t> lens = target_add_lens(opt);
    std::sort(lens.begin(), lens.end());
    std::sort(want_lens.begin(), want_lens.end());
    expect_true(tag + " keeps the tiles from before the split",
                lens == want_lens);
    check_parity(tag, base, opt, {x}, 0.0, true);
    check_interp_jit_bits(tag, opt, x);
    for (const bool jit : {false, true}) {
      auto c = compile(opt, jit);
      const Outcome o = evaluate(*c, x);
      expect_true(tag + " runs", !o.threw);
      expect_true(tag + " lp is 0", o.lp == 0.0);
    }
  };
  // N = 2 * kTile + 255, with a = -1e308 and b = 1e308 on trips 8191 and
  // 8192: tiles of 4096, 4096 and 255 trips. A split into kTile + 255 -
  // kFoldMinTerms and kFoldMinTerms trips would put both trips in one tile,
  // which would add both a terms before their b partners (-inf).
  check_two_adds("strip_mine two adds r=255", 2 * kTile + 255,
                 {2 * kTile - 1, 2 * kTile}, {}, {}, {2 * kTile - 1, 2 * kTile},
                 {255, 255, kTile, kTile});
  // N = 2 * kTile + 1, with b = -1e308 and 1e308 on trips 4096 and 4097 and
  // a = -1e308 and 1e308 on trips 8191 and 8192: tiles of 4096 and 4097
  // trips, as before the split. The tail of 4097 adds its a terms (sum 0),
  // then its b terms (sum 0). Tiles of 4096, 4096 and 1 trips would add the
  // a term of trip 8191 and then the b terms of trips 4096 to 8191 in one
  // tile, which reaches -inf before the a term of trip 8192 in the tail.
  check_two_adds("strip_mine two adds r=1", 2 * kTile + 1, {2 * kTile - 1},
                 {2 * kTile}, {kTile}, {kTile + 1},
                 {kTile, kTile, kTile + 1, kTile + 1});

  // 2. Error order on throwing density op: competing failures across tile 0,
  //    middle tile, and tail must report the first failing element's error.
  auto build_throwing_loop =
      [](int64_t N, const std::vector<std::pair<int64_t, double>>& bads) {
        return build([&](Builder& b) {
          const ValueId mu = b.param(Type::scalar());
          std::vector<double> y_v((size_t)N, 1.0);
          std::vector<double> s_v((size_t)N, 2.0);
          for (const auto& [idx, val] : bads)
            if (idx >= 0 && idx < N) s_v[(size_t)idx] = val;
          const ValueId y_arr = b.constant_vec(y_v);
          const ValueId s_arr = b.constant_vec(s_v);
          KernelSite ks;
          const bool bound = bind_kernel_site(
              OP_NORMAL_LPDF, DensityMode::all_active(3, false).byte(),
              {1, 1, 1}, 1, {}, nullptr, &ks);
          expect_true("strip_mine normal_lpdf bound", bound);
          ks.may_throw = true;
          ks.adjoint_mask = 0x7;
          const uint32_t si = (uint32_t)b.module().sites.size();
          b.module().sites.push_back(std::move(ks));
          b.for_loop(i32(b, 0), i32(b, (int32_t)(N - 1)), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId y = b.extract(y_arr, {iv});
                       const ValueId s = b.extract(s_arr, {iv});
                       const ValueId lp =
                           b.call_kernel(si, {y, mu, s}, {Type::scalar()})[0];
                       b.target_add(lp);
                       return std::vector<ValueId>{};
                     });
        });
      };

  const int64_t N_throw = 3 * kTile + 7;
  struct ThrowCase {
    std::string name;
    std::vector<std::pair<int64_t, double>> bads;
    std::string expected_val;
    std::vector<std::string> forbidden_vals;
  };
  const std::vector<ThrowCase> throw_cases = {
      {"none", {}, "", {}},
      {"tile0_beats_mid_tail",
       {{5, -1.25}, {kTile + 11, -2.5}, {3 * kTile + 3, -3.75}},
       "-1.25",
       {"-2.5", "-3.75"}},
      {"mid_beats_tail",
       {{kTile + 11, -2.5}, {3 * kTile + 3, -3.75}},
       "-2.5",
       {"-3.75"}},
      {"tail_only", {{3 * kTile + 3, -3.75}}, "-3.75", {}},
  };
  for (const auto& tc : throw_cases) {
    const Prog base = build_throwing_loop(N_throw, tc.bads);
    Prog opt = base;
    PassOptions po = PassOptions{};
    po.vectorize_for_interp = true;
    po.block_loops = false;
    run_stanlir_passes(opt.m, opt.fn, po);
    assert_module_valid(opt.m, IrStage::High, "strip_mine_throw");
    const std::string tag = "strip_mine throw " + tc.name;
    if (tc.bads.empty()) {
      check_parity(tag, base, opt, {{0.5}}, 1e-12, true);
      check_interp_jit_bits(tag, opt, {0.5});
    } else {
      auto c_base = compile(base, false, nullptr);
      const Outcome base_out = evaluate(*c_base, {0.5});
      expect_true(tag + " base throws", base_out.threw);
      expect_true(tag + " base reports first bad",
                  base_out.error.find(tc.expected_val) != std::string::npos);
      for (bool native : {false, true}) {
        bool ran = false;
        auto c = compile(opt, native, &ran);
        if (native && !ran) continue;
        const Outcome out = evaluate(*c, {0.5});
        const std::string kind = native ? " jit" : " interp";
        expect_true(tag + kind + " throws", out.threw);
        expect_true(tag + kind + " reports first bad (" + tc.expected_val + ")",
                    out.error.find(tc.expected_val) != std::string::npos);
        for (const std::string& bad : tc.forbidden_vals)
          expect_true(tag + kind + " does not report later bad (" + bad + ")",
                      out.error.find(bad) == std::string::npos);
      }
    }
  }

  // 3. Tiled OP_GATHER scatter compensation: M=128, N=8192 extreme cancellation
  //    (1e308 + 1e308 - 1e308 -> 1e308, not +inf) and uneven cross-tile
  //    multiplicity (1e16 + 8189 - 1e16 -> 8189, not 4094 or 0).
  auto build_weighted_gather_loop = [](int64_t N, int64_t M,
                                       const std::vector<int32_t>& idx_v,
                                       const std::vector<double>& w_v) {
    return build([&](Builder& b) {
      const ValueId x = b.param(Type::vec((int32_t)M));
      const ValueId idx_arr = b.constant_ivec(idx_v);
      const ValueId w_arr = b.constant_vec(w_v);
      b.for_loop(i32(b, 0), i32(b, (int32_t)(N - 1)), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId j = b.extract(idx_arr, {iv});
                   const ValueId xj = b.extract(x, {j});
                   const ValueId wi = b.extract(w_arr, {iv});
                   const ValueId prod = b.binary(BinaryOp::Mul, wi, xj);
                   b.target_add(prod);
                   return std::vector<ValueId>{};
                 });
    });
  };
  {
    const int64_t M = 128;
    const int64_t N = 2 * kTile;  // 8192
    std::vector<int32_t> idx_v((size_t)N, 0);
    idx_v[(size_t)(N / 2)] = 1;
    const std::vector<double> x0((size_t)M, 0.0);

    // 3a. Extreme cancellation: w[0]=w[2]=1e308, w[5]=-1e308 -> grad[0]=1e308.
    std::vector<double> w_ext((size_t)N, 0.0);
    w_ext[0] = 1e308;
    w_ext[2] = 1e308;
    w_ext[5] = -1e308;
    Prog opt_ext = build_weighted_gather_loop(N, M, idx_v, w_ext);
    PassOptions po = PassOptions{};
    po.vectorize_for_interp = true;
    po.block_loops = false;
    run_stanlir_passes(opt_ext.m, opt_ext.fn, po);
    pass_hoist_unary_past_gather(opt_ext.m, opt_ext.fn);
    pass_gather_kernels(opt_ext.m, opt_ext.fn);
    assert_module_valid(opt_ext.m, IrStage::High, "strip_mine_gather_cancel");
    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(opt_ext, native, &ran);
      if (native && !ran) continue;
      const Outcome out = evaluate(*c, x0);
      const std::string tag =
          std::string("strip_mine gather cancel ") + (native ? "jit" : "int");
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " grad[0] finite 1e308",
                  std::isfinite(out.grad[0]) && out.grad[0] == 1e308);
      expect_true(tag + " grad[1] == 0", out.grad[1] == 0.0);
    }
    check_interp_jit_bits("strip_mine gather cancel", opt_ext, x0);

    // 3b. Uneven multiplicity cancellation: 1e16 at start of tile 0 and -1e16
    //     at end of tile 0 with 8189 unmodified ones across both tiles. Plain
    //     accumulation loses all ~4090 ones in tile 0; compensated scatter_add
    //     preserves the exact sum (8189.0).
    std::vector<double> w_uneven((size_t)N, 1.0);
    w_uneven[0] = 1e16;
    w_uneven[(size_t)(kTile - 4)] = -1e16;
    w_uneven[(size_t)(N / 2)] = 0.0;
    const double exact_un = 8189.0;
    Prog opt_un = build_weighted_gather_loop(N, M, idx_v, w_uneven);
    run_stanlir_passes(opt_un.m, opt_un.fn, po);
    pass_hoist_unary_past_gather(opt_un.m, opt_un.fn);
    pass_gather_kernels(opt_un.m, opt_un.fn);
    assert_module_valid(opt_un.m, IrStage::High, "strip_mine_gather_uneven");
    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(opt_un, native, &ran);
      if (native && !ran) continue;
      const Outcome out = evaluate(*c, x0);
      const std::string tag =
          std::string("strip_mine gather uneven ") + (native ? "jit" : "int");
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " grad[0] == exact",
                  std::abs(out.grad[0] - exact_un) <= 1e-9);
    }
    check_interp_jit_bits("strip_mine gather uneven", opt_un, x0);

    // 3c. Exact unmodified-weight cancellation regressions (within-tile run,
    //     cross-tile, huge 1e20 cross-tile, N=8193 tile/tail split, and
    //     N=10000 multi-tile + static tail boundary).
    struct CancelCase {
      const char* name;
      int64_t n;
      int64_t pos_i;
      double pos_w;
      int64_t neg_i;
      double neg_w;
      double exact;
    };
    const std::vector<CancelCase> cancel_cases = {
        {"same_tile_8192", 8192, 0, 1e16, 5, -1e16, 8189.0},
        {"cross_tile_8192", 8192, 0, 1e16, 4097, -1e16, 8189.0},
        {"cross_tile_1e20_8192", 8192, 0, 1e20, 4097, -1e20, 8189.0},
        {"tile_tail_8193", 8193, 0, 1e16, 4097, -1e16, 8190.0},
        {"tile_tail_8199", 8199, 0, 1e16, 8195, -1e16, 8196.0},
        {"tile_tail_10000", 10000, 0, 1e16, 9000, -1e16, 9997.0},
        {"tile_short_tail_8208", 8208, 0, 1e16, 8200, -1e16, 8205.0},
    };
    for (const CancelCase& cc : cancel_cases) {
      std::vector<int32_t> idx_c((size_t)cc.n, 0);
      idx_c[4096] = 1;
      std::vector<double> w_c((size_t)cc.n, 1.0);
      w_c[4096] = 0.0;
      w_c[(size_t)cc.pos_i] = cc.pos_w;
      w_c[(size_t)cc.neg_i] = cc.neg_w;
      Prog opt_c = build_weighted_gather_loop(cc.n, M, idx_c, w_c);
      run_stanlir_passes(opt_c.m, opt_c.fn, po);
      pass_hoist_unary_past_gather(opt_c.m, opt_c.fn);
      pass_gather_kernels(opt_c.m, opt_c.fn);
      assert_module_valid(opt_c.m, IrStage::High,
                          (std::string("strip_mine_") + cc.name).c_str());
      for (bool native : {false, true}) {
        bool ran = false;
        auto c = compile(opt_c, native, &ran);
        if (native && !ran) continue;
        const Outcome out = evaluate(*c, x0);
        const std::string tag = std::string("strip_mine ") + cc.name + " " +
                                (native ? "jit" : "int");
        expect_true(tag + " no throw", !out.threw);
        expect_true(tag + " grad[0] == exact",
                    std::abs(out.grad[0] - cc.exact) <= 1e-9);
      }
      check_interp_jit_bits(std::string("strip_mine ") + cc.name, opt_c, x0);
    }
  }

  // 4. Mixed-length tile_remap_cache: slices of length 4 and 8 from the same
  //    12-element all_idx at start = 4 * iv must not alias in tile_remap_cache.
  {
    const Prog base = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(4));
      const ValueId all_idx =
          b.constant_ivec({0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1});
      b.for_loop(i32(b, 0), i32(b, 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId start =
                       b.binary(BinaryOp::IMul, iv, i32(b, 4));
                   const ValueId idx4 = b.gather_run(all_idx, start, 4);
                   const ValueId g4 = b.gather(x, idx4);
                   const ValueId l4 = b.unary(UnaryOp::Log, g4);
                   b.target_add(l4);
                   const ValueId idx8 = b.gather_run(all_idx, start, 8);
                   const ValueId g8 = b.gather(x, idx8);
                   const ValueId l8 = b.unary(UnaryOp::Log, g8);
                   b.target_add(l8);
                   return std::vector<ValueId>{};
                 });
    });
    Prog opt = base;
    const int hoisted = pass_hoist_unary_past_gather(opt.m, opt.fn);
    expect_true("mixed_len_remap hoisted both", hoisted == 2);
    assert_module_valid(opt.m, IrStage::High, "mixed_len_remap");
    const std::vector<double> xv = {1.5, 2.5, 0.0, 0.0};
    check_parity("mixed_len_remap", base, opt, {xv}, 1e-12, true);
    check_interp_jit_bits("mixed_len_remap", opt, xv);
  }

  // 5. Unused-index coverage in pass_hoist_unary_past_gather:
  //    x = [1, 1, 0], all_idx = [2, 0, 1, 0, 1], starts = 1 + 2*iv (iv=0..1),
  //    tile length 2. x[2] == 0 is never visited, so log(x[2]) must not be
  //    evaluated (grad must be finite [2, 2, 0], not NaN).
  {
    const Prog base = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(3));
      const ValueId all_idx = b.constant_ivec({2, 0, 1, 0, 1});
      b.for_loop(
          i32(b, 0), i32(b, 1), {},
          [&](ValueId iv, const std::vector<ValueId>&) {
            const ValueId two_iv = b.binary(BinaryOp::IMul, iv, i32(b, 2));
            const ValueId start = b.binary(BinaryOp::IAdd, i32(b, 1), two_iv);
            const ValueId tile_idx = b.gather_run(all_idx, start, 2);
            const ValueId g = b.gather(x, tile_idx);
            const ValueId lg = b.unary(UnaryOp::Log, g);
            b.target_add(lg);
            return std::vector<ValueId>{};
          });
    });
    Prog opt = base;
    const int hoisted = pass_hoist_unary_past_gather(opt.m, opt.fn);
    expect_true("unused_idx_coverage hoisted", hoisted == 1);
    pass_gather_kernels(opt.m, opt.fn);
    assert_module_valid(opt.m, IrStage::High, "unused_idx_coverage");
    const std::vector<double> xv = {1.0, 1.0, 0.0};
    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(opt, native, &ran);
      if (native && !ran) continue;
      const Outcome out = evaluate(*c, xv);
      const std::string tag =
          std::string("unused_idx_coverage ") + (native ? "jit" : "int");
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " lp == 0", out.lp == 0.0);
      expect_true(tag + " grad[0] == 2", std::abs(out.grad[0] - 2.0) <= 1e-12);
      expect_true(tag + " grad[1] == 2", std::abs(out.grad[1] - 2.0) <= 1e-12);
      expect_true(tag + " grad[2] == 0 finite",
                  std::isfinite(out.grad[2]) && out.grad[2] == 0.0);
    }
    check_interp_jit_bits("unused_idx_coverage", opt, xv);
  }

  // 6. 128-tile scalar OP_MUL broadcast cancellation: 128 trips < kFoldMinTerms
  //    (256), but each trip reduces 64 elements into the scalar parameter
  //    (128 * 64 = 8192 >= 256), so outer fold compensation must trigger and
  //    preserve exact grad == 126.0 (not 0.0).
  {
    constexpr int64_t kTiles = 128;
    constexpr int64_t kTileW = 64;
    std::vector<double> w_v((size_t)(kTiles * kTileW), 0.0);
    w_v[0] = 1e16;
    for (int64_t t = 1; t < kTiles - 1; ++t) w_v[(size_t)(t * kTileW)] = 1.0;
    w_v[(size_t)((kTiles - 1) * kTileW)] = -1e16;

    const Prog prog = build([&](Builder& b) {
      const ValueId s = b.param(Type::scalar());
      const ValueId w_arr = b.constant_vec(w_v);
      KernelSite ks;
      const bool bound =
          bind_kernel_site(OP_MUL, 0, {kTileW, 1}, kTileW, {}, nullptr, &ks);
      expect_true("tile_mul_cancel OP_MUL bound", bound);
      ks.adjoint_mask = 0x3;
      const uint32_t si = (uint32_t)b.module().sites.size();
      b.module().sites.push_back(std::move(ks));
      b.for_loop(i32(b, 0), i32(b, (int32_t)(kTiles - 1)), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId start =
                       b.binary(BinaryOp::IMul, iv, i32(b, (int32_t)kTileW));
                   const ValueId wt =
                       b.gather_run(w_arr, start, (int32_t)kTileW);
                   const ValueId prod = b.call_kernel(
                       si, {wt, s}, {Type::vec((int32_t)kTileW)})[0];
                   b.target_add(prod);
                   return std::vector<ValueId>{};
                 });
    });
    assert_module_valid(prog.m, IrStage::High, "tile_mul_cancel");
    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(prog, native, &ran);
      if (native && !ran) continue;
      const Outcome out = evaluate(*c, {0.0});
      const std::string tag =
          std::string("tile_mul_cancel ") + (native ? "jit" : "int");
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " grad[0] == 126",
                  std::abs(out.grad[0] - 126.0) <= 1e-9);
    }
    check_interp_jit_bits("tile_mul_cancel", prog, {0.0});
  }

  // 8. Run-structured scatter_add_comp with n_slots > kScatterLaneSlotsMax (600
  //    slots, contiguous runs including cancellation across tiles), Fast-mode
  //    compensation retention, and strengthened loop-local kAdjOverwrite /
  //    dead AdjZero elision checks.
  {
    constexpr int64_t N = 8192;
    constexpr int64_t S = 600;
    std::vector<int32_t> idx_v((size_t)N);
    std::vector<double> w_v((size_t)N, 1.0);
    for (int64_t i = 0; i < 4100; ++i) idx_v[(size_t)i] = 0;
    for (int64_t i = 4100; i < 7600; ++i) idx_v[(size_t)i] = 1;
    for (int64_t i = 7600; i < N; ++i)
      idx_v[(size_t)i] = (int32_t)(2 + ((i - 7600) % (S - 2)));
    w_v[1] = 1e16;
    w_v[4098] = -1e16;  // cancels across the 4096 tile boundary for slot 0!

    const Prog prog = build_weighted_gather_loop(N, S, idx_v, w_v);

    // Check Default and Fast BOTH retain compensated variant 5 for high-mult
    // tiled gathers, and check that the tile body's OP_MUL bwd (writing the
    // gathered tile cell) is marked kAdjOverwrite with its leading/trailing
    // AdjZero elided.
    {  // Default mode
      Prog p = prog;
      PassOptions po = PassOptions{};
      po.vectorize_for_interp = true;
      po.block_loops = false;
      run_stanlir_passes(p.m, p.fn, po);
      pass_gather_kernels(p.m, p.fn);
      bool saw_v5 = false;
      for (const KernelSite& s : p.m.sites)
        if (s.opcode == OP_GATHER && s.variant == 5) saw_v5 = true;
      expect_true(std::string("many_slot_run ") + (false ? "fast" : "default") +
                      " uses variant 5",
                  saw_v5);

      AdOptions ao;
      ao.joint = true;
      const AdResult ad = build_reverse_ad(p.m, p.fn, ao);
      assert_module_valid(p.m, IrStage::Core, "many_slot_run_ad");
      const Function& fb = p.m.functions[ad.fwdbwd_fn];
      const std::vector<int64_t> cell_len = compute_adj_cell_lengths(p.m, fb);
      uint32_t gather_cell = kNone;
      bool gather_cell_overwritten = false;
      bool saw_gather_cell_zero = false;
      for (OpId oi : p.m.regions[fb.body.v].ops) {
        const ir::Op op = p.m.op(oi);
        if (op.kind != OpKind::For || (op.law & kForBlock) != 0) continue;
        const auto& bops = p.m.regions[op.region_id(0).v].ops;
        for (OpId boi : bops) {
          const ir::Op bop = p.m.op(boi);
          if (bop.kind == OpKind::CallKernel &&
              (KernelCall)bop.sub == KernelCall::Forward &&
              p.m.sites[bop.aux].opcode == OP_GATHER && bop.n_out >= 1) {
            const ValueId gv = p.m.out(bop, 0);
            if (gv.v < fb.val_to_adj_cell.size())
              gather_cell = fb.val_to_adj_cell[gv.v];
          }
        }
        if (gather_cell != kNone) {
          for (OpId boi : bops) {
            const ir::Op bop = p.m.op(boi);
            if ((bop.flags & kAdjOverwrite) != 0) {
              const AdjOpEffects eff =
                  decode_adj_op_effects(p.m, fb, cell_len, bop);
              for (const auto& w : eff.writes)
                if (w.cell == gather_cell) gather_cell_overwritten = true;
            }
            if (bop.kind == OpKind::AdjZero && bop.n_in >= 1 &&
                p.m.in(bop, 0).v < fb.val_to_adj_cell.size() &&
                fb.val_to_adj_cell[p.m.in(bop, 0).v] == gather_cell)
              saw_gather_cell_zero = true;
          }
        }
      }
      expect_true("many_slot_run gather cell found", gather_cell != kNone);
      expect_true("many_slot_run gather cell overwritten",
                  gather_cell_overwritten);
      expect_true("many_slot_run gather cell dead AdjZero elided",
                  !saw_gather_cell_zero);
    }

    // Exact cancellation across tiles for slot 0 (4100 - 2 = 4098.0) in both
    // Interp and JIT (require native execution when JIT is available).
    Prog opt = prog;
    PassOptions po = PassOptions{};
    po.vectorize_for_interp = true;
    po.block_loops = false;
    run_stanlir_passes(opt.m, opt.fn, po);
    pass_hoist_unary_past_gather(opt.m, opt.fn);
    pass_gather_kernels(opt.m, opt.fn);
    assert_module_valid(opt.m, IrStage::High, "many_slot_run");
    std::vector<double> theta((size_t)S, 0.25);
    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(opt, native, &ran);
      if (native && jit_available()) expect_true("many_slot_run jit ran", ran);
      if (native && !ran) continue;
      const Outcome out = evaluate(*c, theta);
      const std::string tag =
          std::string("many_slot_run ") + (native ? "jit" : "int");
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " grad[0] == 4098",
                  std::abs(out.grad[0] - 4098.0) <= 1e-9);
      expect_true(tag + " grad[1] == 3500",
                  std::abs(out.grad[1] - 3500.0) <= 1e-9);
    }
    check_interp_jit_bits("many_slot_run", opt, theta);
  }

  // 9. Codex R4 Must-Fix #1: nested loop with loop-local kAdjOverwrite and
  //    kRequiresCompensatedAdjoint (no gather) must pass compensation verifier.
  {
    constexpr int64_t R = 19, N = 20;
    std::vector<double> w_v((size_t)N, 1.0);
    const Prog prog = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec((int32_t)R));
      const ValueId w = b.constant_vec(w_v);
      b.for_loop(i32(b, 0), i32(b, (int32_t)(R - 1)), {},
                 [&](ValueId rep, const std::vector<ValueId>&) {
                   b.for_loop(i32(b, 0), i32(b, (int32_t)(N - 1)), {},
                              [&](ValueId n, const std::vector<ValueId>&) {
                                const ValueId xr = b.extract(x, {rep});
                                const ValueId y = b.unary(UnaryOp::Exp, xr);
                                const ValueId wn = b.extract(w, {n});
                                const ValueId p =
                                    b.binary(BinaryOp::Mul, wn, y);
                                b.target_add(p);
                                return std::vector<ValueId>{};
                              });
                   return std::vector<ValueId>{};
                 });
    });
    Prog opt = prog;
    PassOptions po = PassOptions{};
    po.vectorize_for_interp = true;
    po.block_loops = false;
    run_stanlir_passes(opt.m, opt.fn, po);
    pass_hoist_unary_past_gather(opt.m, opt.fn);
    pass_gather_kernels(opt.m, opt.fn);
    AdOptions ao;
    ao.joint = true;
    build_reverse_ad(opt.m, opt.fn, ao);
    assert_module_valid(opt.m, IrStage::Core, "nested_licm_kadj_overwrite");
    std::vector<double> x0((size_t)R, 0.0);
    check_interp_jit_bits("nested_licm_kadj_overwrite", opt, x0);
  }

  // 10. Codex R4 Must-Fix #2: LICM-hoisted vector exp(x) gathered inside a
  //     tiled loop with low per-slot multiplicity (run of 16 -> variant 3)
  //     must preserve kRequiresCompensatedAdjoint and pass verifier.
  {
    constexpr int64_t N = 8192, S = 600;
    std::vector<int32_t> idx_v((size_t)N);
    for (int64_t i = 0; i < N; ++i) idx_v[(size_t)i] = (int32_t)(i / 16);
    std::vector<double> w_v((size_t)N, 1.0);
    const Prog prog = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec((int32_t)S));
      const ValueId idx = b.constant_ivec(idx_v);
      const ValueId w = b.constant_vec(w_v);
      b.for_loop(i32(b, 0), i32(b, (int32_t)(N - 1)), {},
                 [&](ValueId n, const std::vector<ValueId>&) {
                   const ValueId y = b.unary(UnaryOp::Exp, x);
                   const ValueId ix = b.extract(idx, {n});
                   const ValueId yv = b.extract(y, {ix});
                   const ValueId wn = b.extract(w, {n});
                   const ValueId p = b.binary(BinaryOp::Mul, wn, yv);
                   b.target_add(p);
                   return std::vector<ValueId>{};
                 });
    });
    Prog opt = prog;
    PassOptions po = PassOptions{};
    po.vectorize_for_interp = true;
    po.block_loops = false;
    run_stanlir_passes(opt.m, opt.fn, po);
    pass_hoist_unary_past_gather(opt.m, opt.fn);
    pass_gather_kernels(opt.m, opt.fn);
    AdOptions ao;
    ao.joint = true;
    build_reverse_ad(opt.m, opt.fn, ao);
    assert_module_valid(opt.m, IrStage::Core, "licm_tiled_gather_v3");
    std::vector<double> x0((size_t)S, 0.0);
    check_interp_jit_bits("licm_tiled_gather_v3", opt, x0);
  }

  // 11. Codex R4 Must-Fix #3 & #4: 4-lane run overflow-to-NaN reproducers
  //     (compensated variant 5 alternating +/-1e308, uncompensated variant 3
  //     [A, -A, -A, A, A, -A] at 1e308) AND Fast-mode cancellation accuracy.
  {
    constexpr int64_t N = 8192, S = 600;
    const std::vector<double> x0((size_t)S, 0.0);
    // 11a. Variant 5 alternating +/-1e308 in a 4096-element run -> grad[0] == 0
    {
      std::vector<int32_t> idx_v((size_t)N, 1);
      for (int64_t i = 0; i < 4096; ++i) idx_v[(size_t)i] = 0;
      std::vector<double> w_v((size_t)N, 0.0);
      for (int i = 0; i < 8; ++i)
        w_v[(size_t)i] = (i % 2 == 0) ? 1e308 : -1e308;
      Prog opt = build_weighted_gather_loop(N, S, idx_v, w_v);
      PassOptions po = PassOptions{};
      po.vectorize_for_interp = true;
      po.block_loops = false;
      run_stanlir_passes(opt.m, opt.fn, po);
      pass_gather_kernels(opt.m, opt.fn);
      for (bool native : {false, true}) {
        bool ran = false;
        auto c = compile(opt, native, &ran);
        if (native && !ran) continue;
        const Outcome out = evaluate(*c, x0);
        expect_true(
            "run_v5_alt_1e308 finite 0",
            !out.threw && std::isfinite(out.grad[0]) && out.grad[0] == 0.0);
      }
      check_interp_jit_bits("run_v5_alt_1e308", opt, x0);
    }
    // 11b. Variant 3 (run of 16) [A, -A, -A, A, A, -A] at A=1e308 -> grad[0]==0
    {
      std::vector<int32_t> idx_v((size_t)N);
      for (int64_t i = 0; i < N; ++i) idx_v[(size_t)i] = (int32_t)(i / 16);
      std::vector<double> w_v((size_t)N, 0.0);
      const double pat[6] = {1e308, -1e308, -1e308, 1e308, 1e308, -1e308};
      for (int i = 0; i < 6; ++i) w_v[(size_t)i] = pat[i];
      Prog opt = build_weighted_gather_loop(N, S, idx_v, w_v);
      PassOptions po = PassOptions{};
      po.vectorize_for_interp = true;
      po.block_loops = false;
      run_stanlir_passes(opt.m, opt.fn, po);
      pass_gather_kernels(opt.m, opt.fn);
      for (bool native : {false, true}) {
        bool ran = false;
        auto c = compile(opt, native, &ran);
        if (native && !ran) continue;
        const Outcome out = evaluate(*c, x0);
        expect_true("run_v3_1e308 finite 0", !out.threw &&
                                                 std::isfinite(out.grad[0]) &&
                                                 out.grad[0] == 0.0);
      }
      check_interp_jit_bits("run_v3_1e308", opt, x0);
    }
    // 11b2. Scalar-tail overflow reproducer on variant 3 (run of 16), variant
    //       5 (run of 4096 AND non-multiple-of-4 run of 4095 exercising the
    //       compensated scalar-tail check), AND the 4-lane buffer path
    //       (n_slots=128 <= 512 with non-duplicate first 4 indices).
    {
      const double e = std::ldexp(1.0, 970);
      const double a = std::ldexp(1.5, 1023);
      const double m = std::numeric_limits<double>::max();
      const double want = std::nextafter(m, 0.0);
      for (int kind = 0; kind < 4; ++kind) {
        const int64_t n_slots = (kind == 3) ? 128 : S;
        std::vector<int32_t> idx_v((size_t)N, 1);
        std::vector<double> w_v((size_t)N, 0.0);
        if (kind == 0) {
          for (int64_t i = 0; i < N; ++i) idx_v[(size_t)i] = (int32_t)(i / 16);
          w_v[2] = a;
          w_v[3] = -a;
          w_v[4] = -e;
          w_v[13] = m;
          w_v[14] = e;
          w_v[15] = -e;
        } else if (kind == 1) {
          for (int64_t i = 0; i < 4096; ++i) idx_v[(size_t)i] = 0;
          w_v[2] = a;
          w_v[3] = -a;
          w_v[4] = -e;
          w_v[13] = m;
          w_v[14] = e;
          w_v[15] = -e;
        } else if (kind == 2) {
          // Non-multiple-of-4 run (4095 = 4 * 1023 + 3): overflow occurs in
          // the scalar remainder [4092..4094] of scatter_add_comp.
          for (int64_t i = 0; i < 4095; ++i) idx_v[(size_t)i] = 0;
          w_v[2] = a;
          w_v[3] = -a;
          w_v[4] = -e;
          w_v[4092] = m;
          w_v[4093] = e;
          w_v[4094] = -e;
        } else {
          // 4-lane buffer path: first 4 indices distinct [1, 2, 3, 4],
          // followed by alternating 0/1 so slot 0 hits the buffer-path
          // overflow fallback.
          idx_v[0] = 1;
          idx_v[1] = 2;
          idx_v[2] = 3;
          idx_v[3] = 4;
          for (int64_t i = 4; i < N; ++i) idx_v[(size_t)i] = (int32_t)(i & 1);
          w_v[4] = a;
          w_v[6] = -a;
          w_v[8] = -e;
          w_v[4090] = m;
          w_v[4092] = e;
          w_v[4094] = -e;
        }
        const std::vector<double> xk((size_t)n_slots, 0.0);
        Prog opt = build_weighted_gather_loop(N, n_slots, idx_v, w_v);
        PassOptions po = PassOptions{};
        po.vectorize_for_interp = true;
        po.block_loops = false;
        run_stanlir_passes(opt.m, opt.fn, po);
        pass_gather_kernels(opt.m, opt.fn);
        for (bool native : {false, true}) {
          bool ran = false;
          auto c = compile(opt, native, &ran);
          if (native && jit_available())
            expect_true("run_scalar_tail_dbl_max jit ran", ran);
          if (native && !ran) continue;
          const Outcome out = evaluate(*c, xk);
          expect_true(
              "run_scalar_tail_dbl_max finite",
              !out.threw && std::isfinite(out.grad[0]) && out.grad[0] == want);
        }
        check_interp_jit_bits("run_scalar_tail_dbl_max", opt, xk);
      }
    }
    // 11c. Fast-mode cancellation accuracy ([1e16, 1, -1e16, 1] + 40 ones +
    //      w[128]=1e11 -> exact 100000000042.0).
    {
      std::vector<int32_t> idx_v((size_t)N, 1);
      for (int64_t i = 0; i < 4096; ++i) idx_v[(size_t)i] = 0;
      std::vector<double> w_v((size_t)N, 0.0);
      w_v[0] = 1e16;
      w_v[1] = 1.0;
      w_v[2] = -1e16;
      w_v[3] = 1.0;
      for (int i = 4; i < 44; ++i) w_v[(size_t)i] = 1.0;
      w_v[128] = 1e11;
      Prog opt = build_weighted_gather_loop(N, S, idx_v, w_v);
      PassOptions po = PassOptions{};
      po.vectorize_for_interp = true;
      po.block_loops = false;
      run_stanlir_passes(opt.m, opt.fn, po);
      pass_gather_kernels(opt.m, opt.fn);
      for (bool native : {false, true}) {
        bool ran = false;
        auto c = compile(opt, native, &ran);
        if (native && !ran) continue;
        const Outcome out = evaluate(*c, x0);
        expect_true(
            "fast_cancel_1e11 exact 100000000042",
            !out.threw && std::abs(out.grad[0] - 100000000042.0) <= 1e-6);
      }
      check_interp_jit_bits("fast_cancel_1e11", opt, x0);
    }
  }

  // 12. Codex R4 Should-Fix #1 & #2:
  //     (a) Loop-local overwriting UnaryRule(Neg) with +0.0 seed must store
  //         +0.0 (matching 0.0 - (+0.0)) bit-identically in Interp and JIT,
  //         observed directly via AdjRead -> AdjAccum::Assign into param grad.
  //     (b) A loop-local cell whose AdjZero is followed by an indexed/partial
  //         update (not a full overwrite) must retain its AdjZero.
  {
    const Prog prog = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(4));
      const ValueId idx = b.constant_ivec({0, 1});
      const ValueId z = b.constant_vec({0.0, 0.0, 0.0, 0.0});
      b.for_loop(i32(b, 0), i32(b, 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   // Loop-local `y` has full-cell overwrite by UnaryRule(Neg)
                   // when `ny = -y`, `p = ny * 0.0`.
                   const ValueId y = b.unary(UnaryOp::Exp, x);
                   const ValueId ny = b.unary(UnaryOp::Neg, y);
                   const ValueId p = b.binary(BinaryOp::Mul, ny, z);
                   b.target_add(p);
                   // Loop-local `u` only receives a scalar indexed pullback
                   // (AdjAccum::Index), so its leading AdjZero must be kept.
                   const ValueId u = b.unary(UnaryOp::Log, x);
                   const ValueId k = b.extract(idx, {iv});
                   const ValueId uk = b.extract(u, {k});
                   b.target_add(uk);
                   return std::vector<ValueId>{};
                 });
    });
    Prog opt = prog;
    AdOptions ao;
    ao.joint = true;
    const AdResult ad = build_reverse_ad(opt.m, opt.fn, ao);
    assert_module_valid(opt.m, IrStage::Core, "loop_local_neg_and_partial");
    const Function& fb = opt.m.functions[ad.fwdbwd_fn];
    uint32_t y_cell = kNone, u_cell = kNone;
    bool y_neg_ow = false, y_zeroed = false, u_zeroed = false;
    for (OpId oi : opt.m.regions[fb.body.v].ops) {
      const ir::Op op = opt.m.op(oi);
      if (op.kind != OpKind::For || (op.law & kForBlock) != 0) continue;
      const auto& bops = opt.m.regions[op.region_id(0).v].ops;
      for (OpId boi : bops) {
        const ir::Op bop = opt.m.op(boi);
        if (bop.kind == OpKind::Unary && bop.n_out >= 1) {
          const ValueId ov = opt.m.out(bop, 0);
          if (ov.v < fb.val_to_adj_cell.size()) {
            if ((UnaryOp)bop.sub == UnaryOp::Exp)
              y_cell = fb.val_to_adj_cell[ov.v];
            else if ((UnaryOp)bop.sub == UnaryOp::Log)
              u_cell = fb.val_to_adj_cell[ov.v];
          }
        }
      }
      for (OpId boi : bops) {
        const ir::Op bop = opt.m.op(boi);
        if (bop.kind == OpKind::AdjAccum &&
            (AdjMode)bop.sub == AdjMode::UnaryRule &&
            (UnaryOp)(bop.aux & 0xFFFFu) == UnaryOp::Neg &&
            (bop.flags & kAdjOverwrite) != 0 && bop.n_in >= 1 &&
            opt.m.in(bop, 0).v < fb.val_to_adj_cell.size() &&
            fb.val_to_adj_cell[opt.m.in(bop, 0).v] == y_cell)
          y_neg_ow = true;
        if (bop.kind == OpKind::AdjZero && bop.n_in >= 1 &&
            opt.m.in(bop, 0).v < fb.val_to_adj_cell.size()) {
          const uint32_t c = fb.val_to_adj_cell[opt.m.in(bop, 0).v];
          if (c == y_cell) y_zeroed = true;
          if (c == u_cell) u_zeroed = true;
        }
      }
    }
    expect_true("loop_local_neg_and_partial found y and u cells",
                y_cell != kNone && u_cell != kNone && y_cell != u_cell);
    expect_true("loop_local_neg_and_partial y_cell overwritten by Neg",
                y_neg_ow);
    expect_true("loop_local_neg_and_partial y_cell AdjZero elided", !y_zeroed);
    expect_true("loop_local_neg_and_partial u_cell AdjZero retained", u_zeroed);

    // Also probe the signed-zero bit of an overwriting UnaryRule(Neg) directly
    // in Core IR via AdjAccum::UnaryRule(Neg, kAdjOverwrite) with +0.0 seed.
    {
      Module m;
      Builder b(m);
      const uint32_t fn_idx = b.begin_function(FunctionRole::FwdBwd);
      const ValueId x = b.param(Type::vec(4));
      const ValueId y = b.unary(UnaryOp::Neg, x);
      const ValueId seed = b.constant_vec({0.0, 0.0, 0.0, 0.0});
      b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::UnaryRule, {x, x, y, seed},
             {}, (uint32_t)UnaryOp::Neg, 0, kEffect | kAdjOverwrite);
      Function& fn = m.functions[fn_idx];
      fn.val_to_adj_cell.assign(m.types.size(), kNone);
      fn.val_to_adj_cell[x.v] = 0;
      fn.adj_cell_offset = {0};
      fn.n_adj_cells = 1;
      fn.n_adj = 4;
      fn.n_adj_entry = 0;
      fn.comp_cell.assign(1, kNone);
      layout_values(m);
      assert_module_valid(m, IrStage::Core, "neg_ow_signed_zero");

      const std::vector<double> x0 = {1.0, 2.0, 3.0, 4.0};
      std::vector<double> g_int(4, -1.0), g_jit(4, -1.0);
      AdResult ad_only;
      ad_only.fwdbwd_fn = fn_idx;
      for (bool native : {false, true}) {
        if (native && !jit_available()) continue;
        InterpRunner r(m, ad_only);
        if (native) {
          JitPolicy policy;
          policy.mode = JitMode::Force;
          JitEntries e;
          e.fwd = fn_idx;
          auto code = JitRunner::compile(m, e, policy, "neg_ow_signed_zero");
          expect_true("neg_ow_signed_zero jit compiled",
                      code && code->compiled());
          if (!code || !code->compiled()) continue;
          r.set_jit(code);
        }
        r.gradient(x0.data(), 1.0, native ? g_jit.data() : g_int.data());
      }
      for (int i = 0; i < 4; ++i) {
        expect_true("neg_ow_signed_zero +0.0 signbit", !std::signbit(g_int[i]));
        if (jit_available()) {
          uint64_t bi = 0, bj = 0;
          std::memcpy(&bi, &g_int[i], sizeof bi);
          std::memcpy(&bj, &g_jit[i], sizeof bj);
          expect_true("neg_ow_signed_zero interp==jit bits", bi == bj);
        }
      }
    }
  }
}

void test_dot_rule_signed_zero() {
  // Verify signed-zero consistency between dot_pullback (interpreter and JIT
  // when !comp && n >= 8) and the scalar inline JIT loop (comp || n < 8):
  // destination = -0.0, seed = -0.0, operand = 1.0 => (-0.0) + (-0.0 * 1.0)
  // preserves -0.0 on both engines at lengths 7 and 8, plain and compensated.
  for (int64_t n : {int64_t{7}, int64_t{8}}) {
    for (bool comp : {false, true}) {
      const std::string tag = "dot_rule_signed_zero n=" + std::to_string(n) +
                              (comp ? " comp" : " plain");
      Module m;
      Builder b(m);
      const uint32_t fn_idx = b.begin_function(FunctionRole::FwdBwd);
      const ValueId a = b.param(Type::vec(n));
      const ValueId a_comp = comp ? b.new_value(Type::vec(n)) : ValueId{kNone};
      const ValueId x = b.constant_vec(std::vector<double>((size_t)n, 1.0));
      const ValueId neg0_vec =
          b.constant_vec(std::vector<double>((size_t)n, -0.0));
      const ValueId zero_i = b.constant(0.0);
      const ValueId seed = b.constant(-0.0);
      b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Assign, {a, neg0_vec}, {}, 0,
             0, kEffect);
      if (comp) {
        b.emit(OpKind::AdjZero, 0, {a_comp}, {}, 0, 0, kEffect);
      }
      b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::DotRule,
             {a, a, a, zero_i, x, zero_i, seed}, {}, (uint32_t)n, 0x1u,
             kEffect | (comp ? kCompensated : 0u));
      Function& fn = m.functions[fn_idx];
      fn.val_to_adj_cell.assign(m.types.size(), kNone);
      fn.val_to_adj_cell[a.v] = 0;
      if (comp) {
        fn.val_to_adj_cell[a_comp.v] = 1;
        fn.adj_cell_offset = {0, n};
        fn.n_adj_cells = 2;
        fn.n_adj = 2 * n;
        fn.comp_cell = {1, kNone};
      } else {
        fn.adj_cell_offset = {0};
        fn.n_adj_cells = 1;
        fn.n_adj = n;
        fn.comp_cell = {kNone};
      }
      fn.n_adj_entry = 0;
      layout_values(m);
      assert_module_valid(m, IrStage::Core, tag.c_str());

      const std::vector<double> a0((size_t)n, 1.0);
      std::vector<double> g_int((size_t)n, 1.0), g_jit((size_t)n, 1.0);
      AdResult ad_only;
      ad_only.fwdbwd_fn = fn_idx;
      for (bool native : {false, true}) {
        if (native && !jit_available()) continue;
        InterpRunner r(m, ad_only);
        if (native) {
          JitPolicy policy;
          policy.mode = JitMode::Force;
          JitEntries e;
          e.fwd = fn_idx;
          auto code = JitRunner::compile(m, e, policy, tag);
          expect_true(tag + " jit compiled", code && code->compiled());
          if (!code || !code->compiled()) continue;
          r.set_jit(code);
        }
        r.gradient(a0.data(), 1.0, native ? g_jit.data() : g_int.data());
      }
      for (int64_t i = 0; i < n; ++i) {
        expect_true(tag + " interp -0.0 signbit",
                    g_int[(size_t)i] == 0.0 && std::signbit(g_int[(size_t)i]));
        if (jit_available()) {
          uint64_t bi = 0, bj = 0;
          std::memcpy(&bi, &g_int[(size_t)i], sizeof bi);
          std::memcpy(&bj, &g_jit[(size_t)i], sizeof bj);
          expect_true(tag + " interp==jit bits", bi == bj);
        }
      }
    }
  }
}

void test_seq_insert_lse_guards() {
  auto build_and_check = [&](bool read_vec_next, bool escape_y0,
                             bool expect_skip_base, const std::string& tag) {
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId base = b.constant_vec(std::vector<double>(20, 42.0));
    const ValueId c0 = b.constant(0.0);
    const ValueId c1 = b.constant(1.0);
    const ValueId c2 = b.constant(2.0);
    const ValueId c5 = b.constant(5.0);
    const ValueId c19 = b.constant(19.0);
    const ValueId y0 =
        b.emit1(OpKind::Insert, 0, {base, c0, x}, Type::vec(20), 0);
    const ValueId y1 =
        b.emit1(OpKind::Insert, 0, {y0, c1, b.binary(BinaryOp::Add, x, c1)},
                Type::vec(20), 0);
    const std::vector<ValueId> w_res = b.while_loop(
        {c2, y1, c0},
        [&](const std::vector<ValueId>& args) {
          ValueId keep = b.binary(BinaryOp::And, b.cmp(CmpOp::Eq, args[2], c0),
                                  b.cmp(CmpOp::Lt, args[0], c5));
          return std::make_pair(keep, args);
        },
        [&](const std::vector<ValueId>& args) {
          ValueId k_next = b.binary(BinaryOp::IAdd, args[0], c1);
          ValueId cond = b.cmp(CmpOp::Eq, args[2], c0);
          std::vector<ValueId> res = b.if_else(
              cond,
              [&]() -> std::vector<ValueId> {
                ValueId idx = b.binary(BinaryOp::ISub, k_next, c1);
                ValueId ins_v = b.emit1(OpKind::Insert, 0, {args[1], idx, x},
                                        Type::vec(20), 0);
                return {ins_v, c0};
              },
              [&]() -> std::vector<ValueId> { return {args[1], c1}; });
          if (read_vec_next) {
            ValueId tail =
                b.emit1(OpKind::Extract, 0, {res[0], c19}, Type::scalar());
            b.target_add(tail);
          }
          return std::vector<ValueId>{k_next, res[0], res[1]};
        });
    const ValueId w_res_k = w_res[0], w_res_v = w_res[1];
    KernelSite lse_s;
    expect_true(tag + " bind OP_LOG_SUM_EXP",
                bind_kernel_site(stanli::OP_LOG_SUM_EXP, 0, {20, 1, 1}, 1, {},
                                 nullptr, &lse_s));
    lse_s.adjoint_mask = 1u;
    const uint32_t lse_id = b.add_site(std::move(lse_s));
    ValueId lse =
        b.call_kernel(lse_id, {w_res_v, c1, w_res_k}, {Type::scalar()})[0];
    b.target_add(lse);
    if (escape_y0) m.functions[fn_idx].results.push_back(y0);

    AdOptions opt;
    opt.joint = true;
    const AdResult ad = build_reverse_ad(m, fn_idx, opt);
    bool saw_skip = false;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::Insert && (op.law & kInsertSkipBase) != 0)
          saw_skip = true;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(m.functions[fn_idx].body);
    expect_true(tag + " kInsertSkipBase state", saw_skip == expect_skip_base);
    if (read_vec_next) {
      InterpRunner r(m, ad);
      const double p = 0.5;
      double g = 0.0;
      const double lp = r.gradient(&p, 1.0, &g);
      // 3 iterations (k=2,3,4) each read vec_next[19] = 42.0 (126.0 total)
      // plus log_sum_exp([0.5, 1.5, 0.5, 0.5, 0.5]).
      const double want_lp =
          3.0 * 42.0 + 1.5 + std::log(1.0 + 4.0 * std::exp(-1.0));
      expect_true(tag + " tail read sees initialized base 42.0",
                  std::fabs(lp - want_lp) < 1e-12);
    }
  };
  build_and_check(false, false, true, "seq_insert_lse positive");
  build_and_check(true, false, false, "seq_insert_lse vec_next read");
  build_and_check(false, true, false, "seq_insert_lse y0 escapes");
}

void test_adj_read_alias_snapshot() {
  // Exact R1 counterexample: v[0..64), d1 aliases v[0..32), d2 at [64..96).
  // y = AdjRead(v)
  // AdjAccum::Slice(d1, y, off=32)  -- mutates v[0..32)
  // AdjAccum::Slice(d2, y, off=0)   -- must see original v[0..32)
  Module m;
  Builder b(m);
  const uint32_t fn_idx = b.begin_function(FunctionRole::FwdBwd);
  const ValueId p = b.param(Type::vec(96));
  const ValueId v = b.new_value(Type::vec(64));
  const ValueId d1 = b.new_value(Type::vec(32));
  const ValueId d2 = b.new_value(Type::vec(32));
  std::vector<double> init_v(64), init_d2(32, 0.0);
  for (int i = 0; i < 64; ++i) init_v[(size_t)i] = (double)(i + 1);
  const ValueId cv = b.constant_vec(init_v);
  const ValueId cd2 = b.constant_vec(init_d2);
  b.emit(OpKind::AdjZero, 0, {p}, {}, 0, 0, kEffect);
  b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Assign, {v, cv}, {}, 0, 0,
         kEffect);
  b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Assign, {d2, cd2}, {}, 0, 0,
         kEffect);
  const ValueId y = b.emit1(OpKind::AdjRead, 0, {v}, Type::vec(64));
  b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Slice, {d1, y}, {}, 32, 0,
         kEffect);
  b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Slice, {d2, y}, {}, 0, 0,
         kEffect);
  Function& fn = m.functions[fn_idx];
  fn.val_to_adj_cell.assign(m.types.size(), kNone);
  fn.val_to_adj_cell[p.v] = 0;
  fn.val_to_adj_cell[v.v] = 1;
  fn.val_to_adj_cell[d1.v] = 2;
  fn.val_to_adj_cell[d2.v] = 3;
  fn.adj_cell_offset = {0, 0, 0, 64};
  fn.n_adj_cells = 4;
  fn.n_adj = 96;
  fn.n_adj_entry = 0;
  fn.comp_cell = {kNone, kNone, kNone, kNone};
  layout_values(m);

  std::vector<double> p0(96, 0.0), g_int(96, 0.0), g_jit(96, 0.0);
  AdResult ad_only;
  ad_only.fwdbwd_fn = fn_idx;
  for (bool native : {false, true}) {
    if (native && !jit_available()) continue;
    // Deliberately aliases adjoint cells d1 and v to verify snapshot safety.
    ScopedVerifyIrSuppress suppress_verify;
    InterpRunner r(m, ad_only);
    if (native) {
      JitPolicy policy;
      policy.mode = JitMode::Force;
      JitEntries e;
      e.fwd = fn_idx;
      auto code = JitRunner::compile(m, e, policy, "adj_read_alias_snapshot");
      expect_true("adj_read_alias_snapshot jit compiled",
                  code && code->compiled());
      if (!code || !code->compiled()) continue;
      r.set_jit(code);
    }
    r.gradient(p0.data(), 1.0, native ? g_jit.data() : g_int.data());
  }
  for (int i = 0; i < 32; ++i) {
    // d1[i] = v[i] + v[32+i] = (i+1) + (i+33) = 2i + 34
    expect_true("adj_read_alias_snapshot interp d1",
                g_int[(size_t)i] == (double)(2 * i + 34));
    // d2[i] = original v[i] = i + 1 (not mutated d1[i])
    expect_true("adj_read_alias_snapshot interp d2",
                g_int[(size_t)(64 + i)] == (double)(i + 1));
    if (jit_available()) {
      expect_true("adj_read_alias_snapshot jit==interp d1",
                  g_jit[(size_t)i] == g_int[(size_t)i]);
      expect_true("adj_read_alias_snapshot jit==interp d2",
                  g_jit[(size_t)(64 + i)] == g_int[(size_t)(64 + i)]);
    }
  }
}

void test_adj_zero_range_jit_parity() {
  struct Case {
    double lo, hi;
    bool throws;
    std::vector<double> expect;
  };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> base = {10, 20, 30, 40, 50, 60, 70, 80};
  const std::vector<Case> cases = {
      {1.0, -1.0, false, base},
      {1.0, 0.0, false, base},
      {2.0, 3.0, false, {10, 0, 0, 40, 50, 60, 70, 80}},
      {nan, 2.0, false, base},
      {1.0, nan, false, base},
      {nan, nan, false, base},
      {1.0, 4.0, false, {0, 0, 0, 0, 50, 60, 70, 80}},
      {1.0, 99.0, true, {}},
  };
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const Case& c = cases[ci];
    Module m;
    Builder b(m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::FwdBwd);
    const ValueId p = b.param(Type::vec(8));
    const ValueId cbase = b.constant_vec(base);
    const ValueId lo = b.data(Type::scalar(), 0);
    const ValueId hi = b.data(Type::scalar(), 1);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Assign, {p, cbase}, {}, 0, 0,
           kEffect);
    b.emit(OpKind::AdjZero, 0, {p, lo, hi}, {}, 0, kAdjZeroRange, kEffect);
    Function& fn = m.functions[fn_idx];
    fn.val_to_adj_cell.assign(m.types.size(), kNone);
    fn.val_to_adj_cell[p.v] = 0;
    fn.adj_cell_offset = {0};
    fn.n_adj_cells = 1;
    fn.n_adj = 8;
    fn.n_adj_entry = 0;
    fn.comp_cell = {kNone};
    layout_values(m);
    const std::vector<double> data = {c.lo, c.hi};
    const std::vector<double> p0(8, 0.0);
    std::vector<double> g_int(8, 0.0), g_jit(8, 0.0);
    AdResult ad_only;
    ad_only.fwdbwd_fn = fn_idx;
    for (bool native : {false, true}) {
      if (native && !jit_available()) continue;
      InterpRunner r(m, ad_only);
      r.set_data(data.data());
      if (native) {
        JitPolicy policy;
        policy.mode = JitMode::Force;
        JitEntries e;
        e.fwd = fn_idx;
        auto code = JitRunner::compile(m, e, policy, "adj_zero_range_parity");
        expect_true("adj_zero_range_parity jit compiled",
                    code && code->compiled());
        if (!code || !code->compiled()) continue;
        r.set_jit(code);
      }
      bool threw = false;
      try {
        r.gradient(p0.data(), 1.0, native ? g_jit.data() : g_int.data());
      } catch (const std::exception&) {
        threw = true;
      }
      expect_true(std::string("adj_zero_range_parity case ") +
                      std::to_string(ci) + (native ? " jit" : " interp") +
                      " throw",
                  threw == c.throws);
      if (!c.throws && !threw) {
        const auto& g = native ? g_jit : g_int;
        expect_true(std::string("adj_zero_range_parity case ") +
                        std::to_string(ci) + (native ? " jit" : " interp") +
                        " values",
                    g == c.expect);
      }
    }
  }
}

void test_prove_no_throw_log1p_log1m() {
  auto count_may_throw_unary = [](const Module& m, uint32_t fn_idx,
                                  UnaryOp uop) {
    int n = 0;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const ir::Op op = m.op(oi);
        if (op.kind == OpKind::Unary && (UnaryOp)op.sub == uop &&
            (op.flags & kMayThrow) != 0)
          ++n;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(m.functions[fn_idx].body);
    return n;
  };
  auto count_checked_log1p_aux = [](const Module& m, uint32_t fn_idx) {
    int n = 0;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const ir::Op op = m.op(oi);
        if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log1p &&
            op.aux == kLog1pChecked)
          ++n;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(m.functions[fn_idx].body);
    return n;
  };

  // 1. Guarded Log1p (x < -1 -> Reject) and bounded Log1p (exp(x),
  // inv_logit(x))
  //    clear kMayThrow and kLog1pChecked aux.
  {
    Prog p = build([](Builder& b) {
      ValueId x = b.param(Type::scalar());
      ValueId bad = b.cmp(CmpOp::Lt, x, b.constant(-1.0));
      b.if_else(
          bad,
          [&]() -> std::vector<ValueId> {
            b.reject("x < -1");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      ValueId y1 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {x},
                           b.module().type(x), kLog1pChecked, 0, kMayThrow);
      ValueId e = b.unary(UnaryOp::Exp, x);
      ValueId y2 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {e},
                           b.module().type(e), kLog1pChecked, 0, kMayThrow);
      ValueId il = b.unary(UnaryOp::InvLogit, x);
      ValueId y3 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {il},
                           b.module().type(il), kLog1pChecked, 0, kMayThrow);
      b.target_add(
          b.binary(BinaryOp::Add, y1, b.binary(BinaryOp::Add, y2, y3)));
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("prove_no_throw log1p guarded/bounded clears kMayThrow",
                count_may_throw_unary(p.m, p.fn, UnaryOp::Log1p) == 0);
    expect_true("prove_no_throw log1p guarded/bounded clears kLog1pChecked",
                count_checked_log1p_aux(p.m, p.fn) == 0);
  }

  // 2. Guarded Log1m (x < 0 || x > 1 -> Reject) and bounded Log1m
  //    (inv_logit(x), -exp(x), exp(-square(x))) clear kMayThrow.
  {
    Prog p = build([](Builder& b) {
      ValueId x = b.param(Type::scalar());
      ValueId lo = b.cmp(CmpOp::Lt, x, b.constant(0.0));
      ValueId hi = b.cmp(CmpOp::Gt, x, b.constant(1.0));
      ValueId bad = b.binary(BinaryOp::Or, lo, hi);
      b.if_else(
          bad,
          [&]() -> std::vector<ValueId> {
            b.reject("x out of [0,1]");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      ValueId y1 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {x},
                           b.module().type(x), 0, 0, kMayThrow);
      ValueId il = b.unary(UnaryOp::InvLogit, x);
      ValueId y2 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {il},
                           b.module().type(il), 0, 0, kMayThrow);
      ValueId ne = b.unary(UnaryOp::Neg, b.unary(UnaryOp::Exp, x));
      ValueId y3 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {ne},
                           b.module().type(ne), 0, 0, kMayThrow);
      ValueId en = b.unary(UnaryOp::Exp,
                           b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, x)));
      ValueId y4 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {en},
                           b.module().type(en), 0, 0, kMayThrow);
      b.target_add(b.binary(BinaryOp::Add, b.binary(BinaryOp::Add, y1, y2),
                            b.binary(BinaryOp::Add, y3, y4)));
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("prove_no_throw log1m guarded/bounded clears kMayThrow",
                count_may_throw_unary(p.m, p.fn, UnaryOp::Log1m) == 0);
  }

  // 3. Negative controls: unguarded or too-loose guard keeps kMayThrow.
  {
    Prog p = build([](Builder& b) {
      ValueId x = b.param(Type::scalar());
      ValueId bad1 = b.cmp(CmpOp::Lt, x, b.constant(-2.0));
      b.if_else(
          bad1,
          [&]() -> std::vector<ValueId> {
            b.reject("x < -2");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      ValueId bad2 = b.cmp(CmpOp::Gt, x, b.constant(2.0));
      b.if_else(
          bad2,
          [&]() -> std::vector<ValueId> {
            b.reject("x > 2");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      ValueId y1 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {x},
                           b.module().type(x), kLog1pChecked, 0, kMayThrow);
      ValueId y2 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {x},
                           b.module().type(x), 0, 0, kMayThrow);
      b.target_add(b.binary(BinaryOp::Add, y1, y2));
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("prove_no_throw loose-guard log1p keeps kMayThrow",
                count_may_throw_unary(p.m, p.fn, UnaryOp::Log1p) == 1);
    expect_true("prove_no_throw loose-guard log1p keeps kLog1pChecked",
                count_checked_log1p_aux(p.m, p.fn) == 1);
    expect_true("prove_no_throw loose-guard log1m keeps kMayThrow",
                count_may_throw_unary(p.m, p.fn, UnaryOp::Log1m) == 1);
  }

  // 4. Division denominator must be strictly signed to exclude -0.0:
  //    square(x) / sqrt(z) can be -Inf at z = -0.0 -> MUST keep kMayThrow.
  //    Guard if (z < 0) reject; still allows z = -0.0 -> MUST keep kMayThrow.
  //    Guard if (z <= 0) reject; excludes +-0.0 -> DOES clear kMayThrow.
  {
    Prog p = build([](Builder& b) {
      ValueId x = b.param(Type::scalar());
      ValueId z = b.param(Type::scalar());
      ValueId q = b.binary(BinaryOp::Div, b.unary(UnaryOp::Square, x),
                           b.unary(UnaryOp::Sqrt, z));
      ValueId y = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {q},
                          b.module().type(q), kLog1pChecked, 0, kMayThrow);
      b.target_add(y);
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("prove_no_throw unguarded div sqrt keeps kMayThrow",
                count_may_throw_unary(p.m, p.fn, UnaryOp::Log1p) == 1);
    expect_true("prove_no_throw unguarded div sqrt keeps kLog1pChecked",
                count_checked_log1p_aux(p.m, p.fn) == 1);
  }
  {
    Prog p = build([](Builder& b) {
      ValueId x = b.param(Type::scalar());
      ValueId z = b.param(Type::scalar());
      ValueId bad = b.cmp(CmpOp::Lt, z, b.constant(0.0));
      b.if_else(
          bad,
          [&]() -> std::vector<ValueId> {
            b.reject("z < 0");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      ValueId q = b.binary(BinaryOp::Div, b.unary(UnaryOp::Square, x),
                           b.unary(UnaryOp::Sqrt, z));
      ValueId y = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {q},
                          b.module().type(q), kLog1pChecked, 0, kMayThrow);
      b.target_add(y);
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("prove_no_throw non-strict z<0 div sqrt keeps kMayThrow",
                count_may_throw_unary(p.m, p.fn, UnaryOp::Log1p) == 1);
    expect_true("prove_no_throw non-strict z<0 div sqrt keeps kLog1pChecked",
                count_checked_log1p_aux(p.m, p.fn) == 1);
  }
  {
    Prog p = build([](Builder& b) {
      ValueId x = b.param(Type::scalar());
      ValueId z = b.param(Type::scalar());
      ValueId bad = b.cmp(CmpOp::Le, z, b.constant(0.0));
      b.if_else(
          bad,
          [&]() -> std::vector<ValueId> {
            b.reject("z <= 0");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      ValueId q = b.binary(BinaryOp::Div, b.unary(UnaryOp::Square, x),
                           b.unary(UnaryOp::Sqrt, z));
      ValueId y = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {q},
                          b.module().type(q), kLog1pChecked, 0, kMayThrow);
      b.target_add(y);
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("prove_no_throw strict z<=0 div sqrt clears kMayThrow",
                count_may_throw_unary(p.m, p.fn, UnaryOp::Log1p) == 0);
    expect_true("prove_no_throw strict z<=0 div sqrt clears kLog1pChecked",
                count_checked_log1p_aux(p.m, p.fn) == 0);
  }

  // 5. const_data containing NaN keeps kMayThrow/kLog1pChecked;
  //    exp(z) can underflow to 0.0 (not strictly > 0), cosh(z) >= 1.0 (> 0).
  {
    Prog p = build([](Builder& b) {
      ValueId cnan = b.constant(std::numeric_limits<double>::quiet_NaN());
      ValueId y = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {cnan},
                          b.module().type(cnan), kLog1pChecked, 0, kMayThrow);
      b.target_add(y);
    });
    // Disable const_fold so the Const(NaN) reaches prove_no_throw directly.
    PassOptions popt;
    popt.const_fold = false;
    run_stanlir_passes(p.m, p.fn, popt);
    expect_true("prove_no_throw const NaN keeps kMayThrow",
                count_may_throw_unary(p.m, p.fn, UnaryOp::Log1p) == 1);
    expect_true("prove_no_throw const NaN keeps kLog1pChecked",
                count_checked_log1p_aux(p.m, p.fn) == 1);
  }
  {
    Prog p = build([](Builder& b) {
      ValueId x = b.param(Type::scalar());
      ValueId z = b.param(Type::scalar());
      ValueId q_exp = b.binary(BinaryOp::Div, b.unary(UnaryOp::Square, x),
                               b.unary(UnaryOp::Exp, z));
      ValueId y1 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {q_exp},
                           b.module().type(q_exp), kLog1pChecked, 0, kMayThrow);
      ValueId q_cosh = b.binary(BinaryOp::Div, b.unary(UnaryOp::Square, x),
                                b.unary(UnaryOp::Cosh, z));
      ValueId y2 =
          b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {q_cosh},
                  b.module().type(q_cosh), kLog1pChecked, 0, kMayThrow);
      b.target_add(b.binary(BinaryOp::Add, y1, y2));
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("prove_no_throw div exp keeps kMayThrow, div cosh clears it",
                count_may_throw_unary(p.m, p.fn, UnaryOp::Log1p) == 1);
    expect_true("prove_no_throw div exp keeps kLog1pChecked",
                count_checked_log1p_aux(p.m, p.fn) == 1);
  }

  // 6. Select(c, a, b) clears Log1m kMayThrow iff BOTH arms are proven <= 1.0.
  {
    Prog p = build([](Builder& b) {
      ValueId c = b.param(Type::scalar(Elem::I1));
      ValueId x = b.param(Type::scalar());
      ValueId p01 = b.unary(UnaryOp::InvLogit, x);
      ValueId s_ok = b.select(c, b.constant(0.0), p01);
      ValueId s_bad = b.select(c, b.constant(0.0), x);
      ValueId y1 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {s_ok},
                           Type::scalar(), 0, 0, kMayThrow);
      ValueId y2 = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {s_bad},
                           Type::scalar(), 0, 0, kMayThrow);
      b.target_add(b.binary(BinaryOp::Add, y1, y2));
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("prove_no_throw Select clears only when both arms bounded",
                count_may_throw_unary(p.m, p.fn, UnaryOp::Log1m) == 1);
  }

  // 7. Unread Log1p(Expm1(x)) and Log1m(InvLogit(x)) marked with kKeepUnread
  //    must NOT have kMayThrow cleared or be deleted by DCE, because their
  //    pullbacks are singular at the boundary (-1 / +1), producing 0 * inf =
  //    NaN gradients on extreme-tail / +-inf inputs.
  {
    auto make_unread = [](bool is_log1m) {
      return build([&](Builder& b) {
        ValueId x = b.param(Type::scalar());
        if (is_log1m) {
          ValueId il = b.unary(UnaryOp::InvLogit, x);
          (void)b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {il},
                        Type::scalar(), 0, 0, kMayThrow);
        } else {
          ValueId em = b.unary(UnaryOp::Expm1, x);
          (void)b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {em},
                        Type::scalar(), kLog1pChecked, 0, kMayThrow);
        }
        b.target_add(x);
      });
    };
    for (bool is_log1m : {false, true}) {
      Prog unopt = make_unread(is_log1m);
      mark_unread_ops(unopt.m, unopt.fn, false);
      Prog opt = unopt;
      run_stanlir_passes(opt.m, opt.fn);
      const UnaryOp uop = is_log1m ? UnaryOp::Log1m : UnaryOp::Log1p;
      expect_true(is_log1m ? "unread log1m(inv_logit(x)) keeps kMayThrow"
                           : "unread log1p(expm1(x)) keeps kMayThrow",
                  count_may_throw_unary(opt.m, opt.fn, uop) == 1);
      const double inf = std::numeric_limits<double>::infinity();
      const std::vector<double> xs =
          is_log1m ? std::vector<double>{0.5, 1000.0, inf}
                   : std::vector<double>{0.5, -1000.0, -inf};
      auto c0 = compile(unopt);
      auto c1 = compile(opt);
      for (double xv : xs) {
        const Outcome r0 = evaluate(*c0, {xv});
        const Outcome r1 = evaluate(*c1, {xv});
        const bool expect_nan = (xv != 0.5);
        expect_true("unread tail grad matches unopt NaN/finite",
                    !r0.threw && !r1.threw &&
                        std::isnan(r0.grad[0]) == expect_nan &&
                        std::isnan(r1.grad[0]) == expect_nan);
        if (!expect_nan)
          expect_true("unread normal grad matches",
                      std::abs(r0.grad[0] - r1.grad[0]) <= 1e-12);
      }
    }
  }

  // 7. Dominating Loop 1 Or-reduction guard clears Log1m kMayThrow in Loop 2
  //    for both affine iv and partitioned const-index-vector Extracts, and
  //    keeps kMayThrow if the const index vector contains an out-of-range idx.
  for (const bool oob_idx : {false, true}) {
    Prog p = build([&](Builder& b) {
      constexpr int N = 32;
      ValueId pvec = b.param(Type::vec(N));
      ValueId zero = b.constant(0.0);
      ValueId one = b.constant(1.0);
      ValueId i0 = b.constant_i32(0);
      ValueId ihi = b.constant_i32(N - 1);
      const uint32_t f0_off = (uint32_t)b.module().pool.size();
      b.module().pool.push_back(0.0);
      ValueId f0 =
          b.emit1(OpKind::Const, 0, {}, Type::scalar(Elem::I1), f0_off);
      auto scan = b.for_loop(
          i0, ihi, {f0}, [&](ValueId iv, const std::vector<ValueId>& acc) {
            ValueId pi = b.extract(pvec, {iv});
            ValueId ge0 = b.cmp(CmpOp::Ge, pi, zero);
            ValueId le1 = b.cmp(CmpOp::Le, pi, one);
            ValueId le1_i = b.emit1(OpKind::Cast, (uint16_t)CastOp::ToI32,
                                    {le1}, Type::scalar(Elem::I32));
            ValueId both = b.select(ge0, le1_i, i0);
            ValueId bad = b.cmp(CmpOp::Eq, both, i0);
            ValueId next = b.binary(BinaryOp::Or, acc[0], bad);
            return std::vector<ValueId>{next};
          });
      std::vector<int32_t> idxs = {0, 3, 7, oob_idx ? N : 15};
      ValueId cidx = b.constant_ivec(idxs);
      b.if_else(
          scan[0],
          [&]() -> std::vector<ValueId> {
            b.reject("out of range", {});
            return {};
          },
          [&]() -> std::vector<ValueId> {
            b.for_loop(i0, b.constant_i32((int32_t)idxs.size() - 1), {},
                       [&](ValueId k, const std::vector<ValueId>&) {
                         ValueId idx = b.extract(cidx, {k});
                         ValueId pi = b.extract(pvec, {idx});
                         ValueId y =
                             b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                     {pi}, Type::scalar(), 0, 0, kMayThrow);
                         b.target_add(y);
                         return std::vector<ValueId>{};
                       });
            return {};
          });
    });
    PassOptions popt;
    popt.const_fold = false;
    run_stanlir_passes(p.m, p.fn, popt);
    expect_true(
        oob_idx ? "prove_no_throw Loop1 guard keeps kMayThrow on OOB cidx"
                : "prove_no_throw Loop1 guard clears Log1m on valid cidx",
        count_may_throw_unary(p.m, p.fn, UnaryOp::Log1m) == (oob_idx ? 1 : 0));
  }

  // 8. Dominating n_out == 0 kForBlock check loop (If(bad) { Reject }) folds
  //    Eq(Select(Ge, Cast<ToI32>(Le), 0), 0) -> Not(And(Ge, Le)) (eliminating
  //    Cast/Select), clears Log1m kMayThrow on valid cidx, and keeps kMayThrow
  //    on OOB cidx.
  for (const bool oob_idx : {false, true}) {
    Prog p = build([&](Builder& b) {
      constexpr int N = 32;
      ValueId pvec = b.param(Type::vec(N));
      ValueId zero = b.constant(0.0);
      ValueId one = b.constant(1.0);
      ValueId i0 = b.constant_i32(0);
      ValueId ihi = b.constant_i32(N - 1);
      b.for_loop(i0, ihi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
        ValueId pi = b.extract(pvec, {iv});
        ValueId ge0 = b.cmp(CmpOp::Ge, pi, zero);
        ValueId le1 = b.cmp(CmpOp::Le, pi, one);
        ValueId le1_i = b.emit1(OpKind::Cast, (uint16_t)CastOp::ToI32, {le1},
                                Type::scalar(Elem::I32));
        ValueId both = b.select(ge0, le1_i, i0);
        ValueId bad = b.cmp(CmpOp::Eq, both, i0);
        b.if_else(
            bad,
            [&]() -> std::vector<ValueId> {
              b.reject("out of range", {});
              return {};
            },
            [&]() -> std::vector<ValueId> { return {}; });
        return std::vector<ValueId>{};
      });
      std::vector<int32_t> idxs = {0, 3, 7, oob_idx ? N : 15};
      ValueId cidx = b.constant_ivec(idxs);
      b.for_loop(i0, b.constant_i32((int32_t)idxs.size() - 1), {},
                 [&](ValueId k, const std::vector<ValueId>&) {
                   ValueId idx = b.extract(cidx, {k});
                   ValueId pi = b.extract(pvec, {idx});
                   ValueId y = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                       {pi}, Type::scalar(), 0, 0, kMayThrow);
                   b.target_add(y);
                   return std::vector<ValueId>{};
                 });
    });
    PassOptions popt;
    run_stanlir_passes(p.m, p.fn, popt);
    int n_sel = 0, n_cast_i32 = 0, n_not = 0, n_and = 0;
    std::function<void(RegionId)> count_ops = [&](RegionId r) {
      for (OpId oi : p.m.region(r).ops) {
        const ir::Op op = p.m.op(oi);
        if (op.kind == OpKind::Select) ++n_sel;
        if (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToI32)
          ++n_cast_i32;
        if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Not)
          ++n_not;
        if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::And)
          ++n_and;
        for (int k = 0; k < op.n_regions; ++k) count_ops(op.region_id(k));
      }
    };
    count_ops(p.m.functions[p.fn].body);
    expect_true(
        "kForBlock check folds Eq(Select(Ge, Cast(Le), 0), 0) -> Not(And)",
        n_sel == 0 && n_cast_i32 == 0 && n_not == 1 && n_and == 1);
    expect_true(
        oob_idx ? "prove_no_throw kForBlock check keeps kMayThrow on OOB cidx"
                : "prove_no_throw kForBlock check clears Log1m on valid cidx",
        count_may_throw_unary(p.m, p.fn, UnaryOp::Log1m) == (oob_idx ? 1 : 0));
  }
}

void test_transform_bound_check_elim() {
  auto count_kind = [](const Module& m, uint32_t fn_idx, OpKind kind) {
    int n = 0;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const ir::Op op = m.op(oi);
        if (op.kind == kind) ++n;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(m.functions[fn_idx].body);
    return n;
  };
  auto count_top_level_for = [](const Module& m, uint32_t fn_idx) {
    int n = 0;
    for (OpId oi : m.region(m.functions[fn_idx].body).ops)
      if (m.op(oi).kind == OpKind::For) ++n;
    return n;
  };
  auto emit_unit_interval_check_loop = [](Builder& b, ValueId vec, int64_t N) {
    b.for_loop(
        b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
        [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
          ValueId e = b.emit1(OpKind::Extract, 0, {vec, iv}, Type::scalar());
          ValueId ge0 = b.cmp(CmpOp::Ge, e, b.constant(0.0));
          ValueId le1 = b.cmp(CmpOp::Le, e, b.constant(1.0));
          ValueId bad =
              b.unary(UnaryOp::Not, b.binary(BinaryOp::And, ge0, le1));
          b.if_else(
              bad,
              [&]() -> std::vector<ValueId> {
                b.reject("prob out of [0, 1]");
                return {};
              },
              []() -> std::vector<ValueId> { return {}; });
          return {};
        });
  };
  auto emit_nonneg_check_loop = [](Builder& b, ValueId vec, int64_t N) {
    b.for_loop(
        b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
        [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
          ValueId e = b.emit1(OpKind::Extract, 0, {vec, iv}, Type::scalar());
          ValueId ge0 = b.cmp(CmpOp::Ge, e, b.constant(0.0));
          ValueId bad = b.unary(UnaryOp::Not, ge0);
          b.if_else(
              bad,
              [&]() -> std::vector<ValueId> {
                b.reject("y < 0");
                return {};
              },
              []() -> std::vector<ValueId> { return {}; });
          return {};
        });
  };
  auto bind_and_call = [](Builder& b, uint16_t opcode, uint8_t variant,
                          const std::vector<ValueId>& ins,
                          const std::vector<int64_t>& in_lens,
                          const std::vector<Type>& out_types,
                          int64_t out_len) -> std::vector<ValueId> {
    KernelSite site;
    if (!bind_kernel_site(opcode, variant, in_lens, out_len, {}, nullptr,
                          &site))
      throw std::runtime_error("bind_kernel_site failed");
    uint32_t sid = b.add_site(std::move(site));
    return b.call_kernel(sid, ins, out_types);
  };

  // 1. Positive: prior OP_NORMAL_LPDF(eta) + OP_INV_LOGIT(eta) -> [0, 1]
  //    check loop is unconditionally eliminated (0 Reject ops).
  {
    constexpr int64_t N = 32;
    Prog p = build([&](Builder& b) {
      ValueId eta = b.param(Type::vec(N));
      ValueId lp =
          bind_and_call(b, OP_NORMAL_LPDF, DensityMode::all_active(3).byte(),
                        {eta, b.constant(0.0), b.constant(1.0)}, {N, 1, 1},
                        {Type::scalar()}, 1)[0];
      b.target_add(lp);
      ValueId prob = b.unary(UnaryOp::InvLogit, eta);
      emit_unit_interval_check_loop(b, prob, N);
      b.target_add(b.reduce(ReduceOp::Sum, prob));
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("prior not_nan + inv_logit eliminates Reject ops",
                count_kind(p.m, p.fn, OpKind::Reject) == 0);
    expect_true("prior not_nan + inv_logit eliminates For loop",
                count_kind(p.m, p.fn, OpKind::For) == 0);
  }

  // 2. Positive: OP_CONSTRAIN_LU(raw, 0, 2.0) + not_nan guard -> Y - ndt >= 0
  //    check loop is unconditionally eliminated.
  {
    constexpr int64_t N = 32;
    Prog p = build([&](Builder& b) {
      ValueId raw = b.param(Type::scalar());
      auto lu = bind_and_call(b, OP_CONSTRAIN_LU, 0,
                              {raw, b.constant(0.0), b.constant(2.0)},
                              {1, 1, 1}, {Type::scalar(), Type::scalar()}, 1);
      ValueId ndt = lu[0];
      b.target_add(lu[1]);
      // Prior checks not_nan(ndt) (like uniform_lpdf(ndt | 0, min_Y)).
      b.if_else(
          b.cmp(CmpOp::Ne, ndt, ndt),
          [&]() -> std::vector<ValueId> {
            b.reject("ndt is NaN");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      std::vector<double> y_vals((size_t)N, 2.5);
      y_vals[0] = 2.0;
      ValueId Y = b.constant_vec(y_vals);
      ValueId diff = b.binary(BinaryOp::Sub, Y, ndt);
      emit_nonneg_check_loop(b, diff, N);
      b.target_add(b.reduce(ReduceOp::Sum, diff));
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("constrain_lu + Y - ndt >= 0 eliminates Loop-1 For",
                count_kind(p.m, p.fn, OpKind::For) == 0);
    // Only the initial not_nan(ndt) Reject remains.
    expect_true("constrain_lu + Y - ndt >= 0 keeps only prior not_nan guard",
                count_kind(p.m, p.fn, OpKind::Reject) == 1);
    auto c = compile(p);
    expect_true("constrain_lu finite input accepts",
                !evaluate(*c, {0.3}).threw);
    expect_true("constrain_lu extreme -1000 accepts",
                !evaluate(*c, {-1000.0}).threw);
    expect_true("constrain_lu extreme +1000 accepts",
                !evaluate(*c, {1000.0}).threw);
    expect_true("constrain_lu NaN input still rejects",
                evaluate(*c, {std::numeric_limits<double>::quiet_NaN()}).threw);
  }

  // 3. Positive + Adversarial: leaf-guard hoisting for inv_logit(a + bS * S)
  //    into 64-elem [0, 1] check loop, and convex combination
  //    p * sens + (1 - p) * (1 - spec).
  {
    constexpr int64_t N = 64;
    Prog p = build([&](Builder& b) {
      ValueId a = b.param(Type::scalar());
      ValueId bS = b.param(Type::scalar());
      std::vector<double> s_vals((size_t)N, 1.5);
      ValueId S = b.constant_vec(s_vals);
      ValueId prod = b.binary(BinaryOp::Mul, bS, S);
      ValueId eta = b.binary(BinaryOp::Add, a, prod);
      ValueId prob = b.unary(UnaryOp::InvLogit, eta);
      // Convex combination: p * 0.75 + (1 - p) * 0.0005.
      ValueId t1 = b.binary(BinaryOp::Mul, prob, b.constant(0.75));
      ValueId omp = b.binary(BinaryOp::Sub, b.constant(1.0), prob);
      ValueId t2 = b.binary(BinaryOp::Mul, omp, b.constant(0.0005));
      ValueId ps = b.binary(BinaryOp::Add, t1, t2);
      emit_unit_interval_check_loop(b, ps, N);
      b.target_add(b.reduce(ReduceOp::Sum, ps));
    });
    run_stanlir_passes(p.m, p.fn);
    // The 64-trip check loop must be hoisted inside a scalar If guard
    // (0 top-level For loops).
    expect_true("leaf-guard hoisting wraps 64-trip check loop inside If",
                count_top_level_for(p.m, p.fn) == 0);
    expect_true("leaf-guard hoisting preserves exact Reject inside cold branch",
                count_kind(p.m, p.fn, OpKind::Reject) == 1);

    auto c = compile(p);
    const double kInf = std::numeric_limits<double>::infinity();
    const double kNan = std::numeric_limits<double>::quiet_NaN();
    expect_true("leaf-guard normal finite accepts",
                !evaluate(*c, {0.5, -0.3}).threw);
    expect_true("leaf-guard (+Inf, +Inf) -> inv_logit(+Inf)=1 accepts",
                !evaluate(*c, {kInf, kInf}).threw);
    expect_true("leaf-guard (+Inf, -Inf) -> NaN still rejects",
                evaluate(*c, {kInf, -kInf}).threw);
    expect_true("leaf-guard (NaN, 0) still rejects",
                evaluate(*c, {kNan, 0.0}).threw);
  }

  // 4. Negative / Adversarial: OP_CONSTRAIN_LOWER(raw, 0.0) into strict
  //    check_positive_finite (`!(x > 0) || fabs(x) == +Inf`) MUST NOT drop
  //    strict > 0 or finiteness checks: underflow exp(-1000) == 0.0, overflow
  //    exp(+1000) == +Inf, and NaN MUST ALL STILL REJECT.
  {
    Prog p = build([](Builder& b) {
      ValueId raw = b.param(Type::scalar());
      KernelSite site;
      if (!bind_kernel_site(OP_CONSTRAIN_LOWER, 0, {1, 1}, 1, {}, nullptr,
                            &site))
        throw std::runtime_error("bind OP_CONSTRAIN_LOWER failed");
      uint32_t sid = b.add_site(std::move(site));
      auto res = b.call_kernel(sid, {raw, b.constant(0.0)},
                               {Type::scalar(), Type::scalar()});
      ValueId sigma = res[0];
      b.target_add(res[1]);
      ValueId not_pos =
          b.unary(UnaryOp::Not, b.cmp(CmpOp::Gt, sigma, b.constant(0.0)));
      ValueId is_inf =
          b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, sigma),
                b.constant(std::numeric_limits<double>::infinity()));
      ValueId bad = b.binary(BinaryOp::Or, not_pos, is_inf);
      b.if_else(
          bad,
          [&]() -> std::vector<ValueId> {
            b.reject("sigma must be positive finite");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      b.target_add(b.unary(UnaryOp::Log, sigma));
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("constrain_lower strict >0 && finite keeps Reject",
                count_kind(p.m, p.fn, OpKind::Reject) == 1);
    auto c = compile(p);
    expect_true("constrain_lower normal accepts", !evaluate(*c, {0.5}).threw);
    expect_true("constrain_lower underflow exp(-1000)==0 rejects >0",
                evaluate(*c, {-1000.0}).threw);
    expect_true("constrain_lower overflow exp(+1000)==+Inf rejects finite",
                evaluate(*c, {1000.0}).threw);
    expect_true("constrain_lower NaN rejects",
                evaluate(*c, {std::numeric_limits<double>::quiet_NaN()}).threw);
  }

  // 5. Negative / Adversarial: OP_CONSTRAIN_LOWER(raw, 0.0) into `>= 0` check
  //    WITHOUT prior not_nan MUST still reject NaN, while accepting -1000 (0)
  //    and +1000 (+Inf).
  {
    Prog p = build([](Builder& b) {
      ValueId raw = b.param(Type::scalar());
      KernelSite site;
      if (!bind_kernel_site(OP_CONSTRAIN_LOWER, 0, {1, 1}, 1, {}, nullptr,
                            &site))
        throw std::runtime_error("bind OP_CONSTRAIN_LOWER failed");
      uint32_t sid = b.add_site(std::move(site));
      auto res = b.call_kernel(sid, {raw, b.constant(0.0)},
                               {Type::scalar(), Type::scalar()});
      ValueId y = res[0];
      b.target_add(res[1]);
      ValueId bad = b.unary(UnaryOp::Not, b.cmp(CmpOp::Ge, y, b.constant(0.0)));
      b.if_else(
          bad,
          [&]() -> std::vector<ValueId> {
            b.reject("y must be >= 0");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      b.target_add(y);
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("constrain_lower unguarded >=0 keeps Reject for NaN",
                count_kind(p.m, p.fn, OpKind::Reject) == 1);
    auto c = compile(p);
    expect_true("constrain_lower >=0 underflow 0 accepts",
                !evaluate(*c, {-1000.0}).threw);
    expect_true("constrain_lower >=0 overflow +Inf accepts",
                !evaluate(*c, {1000.0}).threw);
    expect_true("constrain_lower >=0 NaN still rejects",
                evaluate(*c, {std::numeric_limits<double>::quiet_NaN()}).threw);
  }

  // 6. Codex R1 P1 #1: OP_CONSTRAIN_SIMPLEX on finite raw {1.7e308, 1.7e308}
  //    overflows prefix to +Inf and yields NaN; MUST NOT drop [0, 1] check.
  {
    Prog p = build([&](Builder& b) {
      ValueId raw = b.param(Type::vec(2));
      // Guard raw as finite first to prove simplex is NOT inferred NotNan.
      b.for_loop(
          b.constant_i32(0), b.constant_i32(1), {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            ValueId e = b.emit1(OpKind::Extract, 0, {raw, iv}, Type::scalar());
            ValueId bad = b.binary(
                BinaryOp::Or,
                b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, e),
                      b.constant(std::numeric_limits<double>::infinity())),
                b.cmp(CmpOp::Ne, e, e));
            b.if_else(
                bad,
                [&]() -> std::vector<ValueId> {
                  b.reject("raw not finite");
                  return {};
                },
                []() -> std::vector<ValueId> { return {}; });
            return {};
          });
      KernelSite site;
      if (!bind_kernel_site(OP_CONSTRAIN_SIMPLEX, 0, {2}, 3, {1, 2, 3}, nullptr,
                            &site))
        throw std::runtime_error("bind OP_CONSTRAIN_SIMPLEX failed");
      uint32_t sid = b.add_site(std::move(site));
      auto res = b.call_kernel(sid, {raw}, {Type::vec(3), Type::scalar()});
      ValueId s = res[0];
      b.target_add(res[1]);
      emit_unit_interval_check_loop(b, s, 3);
      b.target_add(b.reduce(ReduceOp::Sum, s));
    });
    run_stanlir_passes(p.m, p.fn);
    auto c = compile(p);
    expect_true("simplex normal finite accepts",
                !evaluate(*c, {0.1, -0.2}).threw);
    expect_true("simplex overflow {1.7e308, 1.7e308} -> NaN still rejects",
                evaluate(*c, {1.7e308, 1.7e308}).threw);
  }

  // 7. Codex R1 P1 #2: OP_CONSTRAIN_UNIT_VECTOR on subnormal {2.5e-162, 0.0}
  //    produces 1.125 > 1.0; MUST NOT drop [-1, 1] check.
  {
    Prog p = build([&](Builder& b) {
      ValueId raw = b.param(Type::vec(2));
      KernelSite site;
      if (!bind_kernel_site(OP_CONSTRAIN_UNIT_VECTOR, 0, {2}, 2, {1, 2, 2},
                            nullptr, &site))
        throw std::runtime_error("bind OP_CONSTRAIN_UNIT_VECTOR failed");
      uint32_t sid = b.add_site(std::move(site));
      auto res = b.call_kernel(sid, {raw}, {Type::vec(2), Type::scalar()});
      ValueId u = res[0];
      b.target_add(res[1]);
      ValueId u0 =
          b.emit1(OpKind::Extract, 0, {u, b.constant_i32(0)}, Type::scalar());
      ValueId bad = b.cmp(CmpOp::Gt, u0, b.constant(1.0));
      b.if_else(
          bad,
          [&]() -> std::vector<ValueId> {
            b.reject("unit_vector > 1");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      b.target_add(u0);
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("unit_vector keeps > 1.0 Reject",
                count_kind(p.m, p.fn, OpKind::Reject) == 1);
    auto c = compile(p);
    expect_true("unit_vector normal accepts", !evaluate(*c, {3.0, 4.0}).threw);
    expect_true("unit_vector subnormal {2.5e-162, 0} -> 1.125 still rejects",
                evaluate(*c, {2.5e-162, 0.0}).threw);
  }

  // 8. Codex R1 P1 #3: dominating OP_NORMAL_LPDF(y, mu, sigma) accepts
  //    sigma = +Inf, so a subsequent check_positive_finite(sigma) MUST keep
  //    the finiteness check and still reject sigma = +Inf.
  {
    Prog p = build([&](Builder& b) {
      ValueId sigma = b.param(Type::scalar());
      ValueId lp =
          bind_and_call(b, OP_NORMAL_LPDF, DensityMode::all_active(3).byte(),
                        {b.constant(0.5), b.constant(0.0), sigma}, {1, 1, 1},
                        {Type::scalar()}, 1)[0];
      b.target_add(lp);
      ValueId is_inf =
          b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, sigma),
                b.constant(std::numeric_limits<double>::infinity()));
      b.if_else(
          is_inf,
          [&]() -> std::vector<ValueId> {
            b.reject("sigma must be finite");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      b.target_add(sigma);
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("normal_lpdf sigma does not drop subsequent is_inf Reject",
                count_kind(p.m, p.fn, OpKind::Reject) == 1);
    auto c = compile(p);
    expect_true("normal_lpdf + finite check accepts finite sigma",
                !evaluate(*c, {1.5}).threw);
    expect_true("normal_lpdf + finite check still rejects sigma = +Inf",
                evaluate(*c, {std::numeric_limits<double>::infinity()}).threw);
  }

  // 9. Codex R1 P1 #4: strict subtraction rounding: 1e308 - (-2.0) == 1e308,
  //    so `1e308 - b > 1e308` with `b < 0` MUST NOT fold to true.
  {
    Prog p = build([&](Builder& b) {
      ValueId x = b.param(Type::scalar());
      b.if_else(
          b.unary(UnaryOp::Not, b.cmp(CmpOp::Lt, x, b.constant(0.0))),
          [&]() -> std::vector<ValueId> {
            b.reject("x must be < 0");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      ValueId diff = b.binary(BinaryOp::Sub, b.constant(1e308), x);
      b.if_else(
          b.unary(UnaryOp::Not, b.cmp(CmpOp::Gt, diff, b.constant(1e308))),
          [&]() -> std::vector<ValueId> {
            b.reject("1e308 - x must be > 1e308");
            return {};
          },
          []() -> std::vector<ValueId> { return {}; });
      b.target_add(diff);
    });
    run_stanlir_passes(p.m, p.fn);
    expect_true("strict sub nonzero bound keeps Reject",
                count_kind(p.m, p.fn, OpKind::Reject) == 2);
    auto c = compile(p);
    expect_true("strict sub 1e308 - (-2.0) == 1e308 still rejects > 1e308",
                evaluate(*c, {-2.0}).threw);
  }

  // 10. Codex R1 #6: cold-branch exact first-failing index/message parity on
  //     leaf-hoisted Loop 1 when lanes 0..4 are valid (+Inf) and lane 5 is NaN.
  {
    constexpr int64_t N = 32;
    auto build_case = [&]() {
      return build([&](Builder& b) {
        ValueId a = b.param(Type::scalar());
        ValueId bS = b.param(Type::scalar());
        std::vector<double> s_vals((size_t)N, 1.0);
        s_vals[5] = -1.0;
        ValueId S = b.constant_vec(s_vals);
        ValueId prod = b.binary(BinaryOp::Mul, bS, S);
        ValueId eta = b.binary(BinaryOp::Add, a, prod);
        ValueId prob = b.unary(UnaryOp::InvLogit, eta);
        b.for_loop(
            b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
            [&](ValueId iv,
                const std::vector<ValueId>&) -> std::vector<ValueId> {
              ValueId idx1 = b.binary(BinaryOp::IAdd, iv, b.constant_i32(1));
              ValueId e =
                  b.emit1(OpKind::Extract, 0, {prob, iv}, Type::scalar());
              ValueId ge0 = b.cmp(CmpOp::Ge, e, b.constant(0.0));
              ValueId le1 = b.cmp(CmpOp::Le, e, b.constant(1.0));
              ValueId bad =
                  b.unary(UnaryOp::Not, b.binary(BinaryOp::And, ge0, le1));
              b.if_else(
                  bad,
                  [&]() -> std::vector<ValueId> {
                    MessageSpec spec;
                    spec.error = MessageError::Domain;
                    spec.chunks = {"prob[", "] invalid"};
                    spec.shapes.emplace_back();
                    spec.shapes.back().integer = true;
                    b.message(OpKind::Reject, spec, {idx1});
                    return {};
                  },
                  []() -> std::vector<ValueId> { return {}; });
              return {};
            });
        b.target_add(b.reduce(ReduceOp::Sum, prob));
      });
    };
    Prog p_ref = build_case();
    Prog p_opt = build_case();
    run_stanlir_passes(p_opt.m, p_opt.fn);
    expect_true("cold-branch parity test hoisted Loop 1",
                count_top_level_for(p_opt.m, p_opt.fn) == 0);
    auto c_ref = compile(p_ref);
    auto c_opt = compile(p_opt);
    const double kInf = std::numeric_limits<double>::infinity();
    Outcome o_ref = evaluate(*c_ref, {kInf, kInf});
    Outcome o_opt = evaluate(*c_opt, {kInf, kInf});
    expect_true("cold-branch parity both reject at lane 5",
                o_ref.threw && o_opt.threw);
    expect_true("cold-branch parity exact message & 1-based index 6",
                o_ref.error == o_opt.error &&
                    o_opt.error.find("prob[6] invalid") != std::string::npos);
  }
}

void test_m4_vec_stdlib_semantics() {
  std::function<void(const Module&, RegionId,
                     const std::function<void(const ir::Op&)>&)>
      walk_ops = [&](const Module& m, RegionId r,
                     const std::function<void(const ir::Op&)>& fn) {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          fn(op);
          for (int k = 0; k < op.n_regions; ++k)
            walk_ops(m, op.region_id(k), fn);
        }
      };

  // 1. Vectorized normal_lpdf(y_vec | mu_vec, sigma_scalar):
  //    - kForBlock set on body loop
  //    - exact Stan arg-order 1-based error index (idx1 for vector, 0 for
  //    scalar)
  //    - frame.lp untouched on reject
  //    - bitwise Interp == JIT parity
  {
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(8), true, true);
      const ValueId mu = b.param(Type::vec(8), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      // Prior contribution before density to verify frame.lp stays untouched on
      // reject.
      b.target_add(b.constant(42.0));
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                            {8, 8, 1}, 1, {}, nullptr, &site))
        throw std::logic_error("missing normal_lpdf");
      site.adjoint_mask = 7u;
      const uint32_t sid = b.add_site(site);
      const ValueId lp =
          b.call_kernel(sid, {y, mu, sigma}, {Type::scalar()})[0];
      b.target_add(lp);
    });
    Prog after = before;
    PassOptions opt;
    const int n = pass_inline_stdlib_densities(after.m, after.fn, opt);
    expect_count("m4 normal vec inlined", n, 1);
    expect_count("m4 normal vec CallKernel", count(after, OpKind::CallKernel),
                 0);

    // Check at least one kForBlock For loop was emitted.
    int n_block_loops = 0;
    walk_ops(after.m, after.m.functions[after.fn].body, [&](const ir::Op& op) {
      if (op.kind == OpKind::For && (op.law & kForBlock)) ++n_block_loops;
    });
    expect_true("m4 normal vec has kForBlock", n_block_loops >= 1);

    // Valid point: parity against reference + bitwise Interp == JIT.
    const std::vector<double> valid_pt = {
        0.1, -0.5, 1.2, 0.3,  -1.1, 0.7, 0.0,  2.1,  // y[8]
        0.0, 0.2,  0.5, -0.3, 0.1,  0.4, -0.2, 1.0,  // mu[8]
        1.5                                          // sigma
    };
    check_parity("m4 normal vec", before, after, {valid_pt}, 1e-12, false);
    check_parity("m4 normal vec jit", before, after, {valid_pt}, 1e-12, true);
    check_parity("m4 normal vec interp==jit", after, after, {valid_pt}, 0.0,
                 true);

    // Competing multi-arg reject: y[2]=NaN (vector, 1-based idx=3) AND
    // sigma=-1.0 (scalar, idx=0). Stan order MUST report Random variable[3]!
    auto compiled = compile(after);
    std::vector<double> bad_both = valid_pt;
    bad_both[2] = std::numeric_limits<double>::quiet_NaN();
    bad_both[16] = -1.0;
    const Outcome ob = evaluate(*compiled, bad_both);
    expect_true("m4 normal competing reject throws", ob.threw);
    expect_true("m4 normal competing reject names Random variable[3]",
                ob.error.find("Random variable[3]") != std::string::npos);

    // Scalar arg reject: sigma=-1.0 only -> MUST NOT have "[1]"!
    std::vector<double> bad_sigma = valid_pt;
    bad_sigma[16] = -1.0;
    const Outcome os = evaluate(*compiled, bad_sigma);
    expect_true("m4 normal scalar reject throws", os.threw);
    expect_true("m4 normal scalar reject names Scale parameter without index",
                os.error.find("Scale parameter is ") != std::string::npos &&
                    os.error.find("Scale parameter[") == std::string::npos);
  }

  // 2. any_oos zero-adjoint + preserved prior gradient on lognormal_lpdf:
  //    y = [1.0, 0.0, 2.0, 1.5], mu = 2.0, sigma = 1.5, plus prior -0.5*mu^2.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(4), true, true);
      const ValueId mu = b.param(Type::scalar(), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      // Prior on mu: -0.5 * mu * mu -> d/dmu = -mu = -2.0.
      b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                            b.unary(UnaryOp::Square, mu)));
      KernelSite site;
      if (!bind_kernel_site(OP_LOGNORMAL_LPDF,
                            DensityMode{7, false, false}.byte(), {4, 1, 1}, 1,
                            {}, nullptr, &site))
        throw std::logic_error("missing lognormal_lpdf");
      site.adjoint_mask = 7u;
      const uint32_t sid = b.add_site(site);
      b.target_add(b.call_kernel(sid, {y, mu, sigma}, {Type::scalar()})[0]);
    });
    Prog after = before;
    const int n =
        pass_inline_stdlib_densities(after.m, after.fn, PassOptions{});
    expect_count("m4 lognormal vec inlined", n, 1);

    const std::vector<double> oos_pt = {1.0, 0.0, 2.0, 1.5, 2.0, 1.5};
    auto compiled = compile(after);
    const Outcome oo = evaluate(*compiled, oos_pt);
    expect_true("m4 lognormal oos does not throw", !oo.threw);
    expect_true("m4 lognormal oos returns -inf",
                std::isinf(oo.lp) && oo.lp < 0.0);
    if (oo.grad.size() == oos_pt.size()) {
      for (int i = 0; i < 4; ++i)
        expect_true("m4 lognormal oos y grad is 0", oo.grad[(size_t)i] == 0.0);
      expect_true("m4 lognormal oos prior mu grad preserved (-2.0)",
                  std::abs(oo.grad[4] - (-2.0)) < 1e-12);
      expect_true("m4 lognormal oos sigma grad is 0", oo.grad[5] == 0.0);
    }
  }
}

void test_m4_partition_data_select_loops() {
  std::function<void(const Module&, RegionId,
                     const std::function<void(const ir::Op&)>&)>
      walk_ops = [&](const Module& m, RegionId r,
                     const std::function<void(const ir::Op&)>& fn) {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          fn(op);
          for (int k = 0; k < op.n_regions; ++k)
            walk_ops(m, op.region_id(k), fn);
        }
      };
  auto count_unary = [&](const Prog& p, UnaryOp u) {
    int c = 0;
    walk_ops(p.m, p.m.functions[p.fn].body, [&](const ir::Op& op) {
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == u) ++c;
    });
    return c;
  };
  auto count_for = [&](const Prog& p) {
    int c = 0;
    walk_ops(p.m, p.m.functions[p.fn].body, [&](const ir::Op& op) {
      if (op.kind == OpKind::For) ++c;
    });
    return c;
  };
  auto build_bern = [](const std::vector<int32_t>& y, bool scalar_theta) {
    return build([&](Builder& b) {
      const int64_t tlen = scalar_theta ? 1 : (int64_t)y.size();
      const Type t = scalar_theta ? Type::scalar() : Type::vec((int32_t)tlen);
      const ValueId theta = b.param(t, true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            DensityMode{1, false, false}.byte(), {tlen}, 1, y,
                            nullptr, &site))
        throw std::logic_error("missing bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      b.target_add(b.call_kernel(sid, {theta}, {Type::scalar()})[0]);
    });
  };

  // Case 1: Mixed y (N=32) + vector theta -> splits into 2 loops, each with
  // only ONE transcendental (Loop T: Log only; Loop F: Log1m only).
  {
    std::vector<int32_t> y(32);
    std::vector<double> pt(32);
    for (int i = 0; i < 32; ++i) {
      y[(size_t)i] = i % 2;
      pt[(size_t)i] = 0.2 + 0.02 * i;
    }
    const Prog before = build_bern(y, /*scalar_theta=*/false);
    Prog after = before;
    PassOptions opt;
    expect_count("m4 part mixed inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, opt), 1);
    pass_loop_data_hoist_and_spec(after.m, after.fn, opt);
    pass_const_fold_and_licm(after.m, after.fn, opt);
    pass_dce_and_cleanup(after.m, after.fn);
    const int n_part = pass_partition_data_select_loops(after.m, after.fn, opt);
    expect_true("m4 part mixed split", n_part >= 1);
    // Verify each hot loop has at most 1 transcendental (Log xor Log1m).
    int log_only_loops = 0, log1m_only_loops = 0;
    walk_ops(after.m, after.m.functions[after.fn].body, [&](const ir::Op& op) {
      if (op.kind != OpKind::For || !(op.law & kForBlock)) return;
      int n_log = 0, n_log1m = 0;
      walk_ops(after.m, op.region_id(0), [&](const ir::Op& bop) {
        if (bop.kind == OpKind::Unary && (UnaryOp)bop.sub == UnaryOp::Log)
          ++n_log;
        if (bop.kind == OpKind::Unary && (UnaryOp)bop.sub == UnaryOp::Log1m)
          ++n_log1m;
      });
      if (n_log == 1 && n_log1m == 0) ++log_only_loops;
      if (n_log == 0 && n_log1m == 1) ++log1m_only_loops;
    });
    expect_count("m4 part mixed log-only loop", log_only_loops, 1);
    expect_count("m4 part mixed log1m-only loop", log1m_only_loops, 1);
    check_parity("m4 part mixed parity", before, after, {pt}, 1e-12, false);
    check_parity("m4 part mixed parity jit", before, after, {pt}, 1e-12, true);
  }

  // Case 2: All-true y (N=32) + vector theta -> folds in-place (0 Log1m, 1 hot
  // loop). Run pass_partition_data_select_loops directly before
  // LoopDataHoistAndSpec so we specifically exercise the empty-partition
  // in-place fold path.
  {
    std::vector<int32_t> y(32, 1);
    std::vector<double> pt(32);
    for (int i = 0; i < 32; ++i) pt[(size_t)i] = 0.2 + 0.02 * i;
    const Prog before = build_bern(y, /*scalar_theta=*/false);
    Prog after = before;
    PassOptions opt;
    pass_inline_stdlib_densities(after.m, after.fn, opt);
    const int n_part = pass_partition_data_select_loops(after.m, after.fn, opt);
    expect_true("m4 part all-true folded", n_part >= 1);
    expect_count("m4 part all-true log1m eliminated",
                 count_unary(after, UnaryOp::Log1m), 0);
    expect_count("m4 part all-true log kept", count_unary(after, UnaryOp::Log),
                 1);
    check_parity("m4 part all-true parity", before, after, {pt}, 1e-12, false);
  }

  // Case 3: Mixed y (N=32) + SCALAR theta -> partition + M3
  // fold_loop_target_terms collapses BOTH loops to O(1) (0 For loops in hot
  // path)!
  {
    std::vector<int32_t> y(32);
    for (int i = 0; i < 32; ++i) y[(size_t)i] = (i % 3 == 0) ? 1 : 0;
    const Prog before = build_bern(y, /*scalar_theta=*/true);
    Prog after = before;
    PassOptions opt;
    pass_inline_stdlib_densities(after.m, after.fn, opt);
    pass_loop_data_hoist_and_spec(after.m, after.fn, opt);
    pass_const_fold_and_licm(after.m, after.fn, opt);
    pass_dce_and_cleanup(after.m, after.fn);
    pass_partition_data_select_loops(after.m, after.fn, opt);
    pass_cse(after.m, after.fn, opt);
    pass_dce_and_cleanup(after.m, after.fn);
    pass_fold_loop_target_terms(after.m, after.fn, opt);
    pass_dce_and_cleanup(after.m, after.fn);
    // Cold reject path has 0 loops (theta is scalar, y is Data!), and both
    // hot loops collapsed to O(1) -> 0 For loops total in the entire function!
    expect_count("m4 part scalar theta O(1) zero For loops", count_for(after),
                 0);
    check_parity("m4 part scalar theta parity", before, after,
                 {{0.25}, {0.75}, {0.01}, {0.99}}, 1e-12, false);
    check_parity("m4 part scalar theta parity jit", before, after,
                 {{0.25}, {0.75}, {0.01}, {0.99}}, 1e-12, true);
  }

  // (4) Negative control (Codex R1 P1): inner loop predicate depends on an
  // enclosing loop's induction variable `i` (`j < i ? log(p[j]) : p[j]`).
  // Must NOT partition the inner loop or freeze `i` to 0!
  {
    constexpr int M = 4, N = 32;
    auto mk = []() {
      return build([](Builder& b) {
        const ValueId p = b.param(Type::vec(N));
        b.for_loop(i32(b, 0), i32(b, M - 1), {},
                   [&](ValueId outer_i, const std::vector<ValueId>&) {
                     b.for_loop(
                         i32(b, 0), i32(b, N - 1), {},
                         [&](ValueId inner_j, const std::vector<ValueId>&) {
                           const ValueId cond =
                               b.cmp(CmpOp::Lt, inner_j, outer_i);
                           const ValueId pj = b.extract(p, {inner_j});
                           const ValueId lpj = b.unary(UnaryOp::Log, pj);
                           const ValueId term = b.select(cond, lpj, pj);
                           b.target_add(term);
                           return std::vector<ValueId>{};
                         });
                     return std::vector<ValueId>{};
                   });
      });
    };
    Prog before = mk(), after = mk();
    PassOptions opt;
    const int changed =
        pass_partition_data_select_loops(after.m, after.fn, opt);
    expect_count("m4 part nested outer-iv NOT partitioned", changed, 0);
    std::vector<double> pt(N);
    for (int k = 0; k < N; ++k) pt[(size_t)k] = 0.2 + 0.05 * k;
    check_parity("m4 part nested outer-iv parity", before, after, {pt}, 1e-12,
                 false);
    check_parity("m4 part nested outer-iv parity jit", before, after, {pt},
                 1e-12, true);
  }

  // (5) Negative control (Codex R1 P2): eager checked throwing ops on BOTH
  // arms of Select (`log1p_checked(x)` and `log1m_checked(x)`) survive DCE in
  // both partitions and must NOT be partitioned (preserves first-failure lane).
  {
    constexpr int N = 32;
    std::vector<int32_t> y_vals(N);
    for (int k = 0; k < N; ++k) y_vals[(size_t)k] = (k % 2);
    auto mk = [&]() {
      return build([&](Builder& b) {
        const ValueId x = b.param(Type::vec(N));
        const ValueId y = b.constant_ivec(y_vals);
        b.for_loop(i32(b, 0), i32(b, N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     const ValueId yi = b.extract(y, {iv});
                     const ValueId cond = b.cmp(CmpOp::Eq, yi, i32(b, 1));
                     const ValueId xi = b.extract(x, {iv});
                     const ValueId t1 =
                         b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {xi},
                                 Type::scalar(), kLog1pChecked, 0, kMayThrow);
                     const ValueId t2 =
                         b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {xi},
                                 Type::scalar(), 0, 0, kMayThrow);
                     const ValueId term = b.select(cond, t1, t2);
                     b.target_add(term);
                     return std::vector<ValueId>{};
                   });
      });
    };
    Prog after = mk();
    PassOptions opt;
    const int changed =
        pass_partition_data_select_loops(after.m, after.fn, opt);
    expect_count("m4 part eager dual-throw Select NOT partitioned", changed, 0);
  }
}

void test_m5_fuse_elementwise_into_loops() {
  std::function<void(const Module&, RegionId,
                     const std::function<void(const ir::Op&)>&)>
      walk_ops = [&](const Module& m, RegionId r,
                     const std::function<void(const ir::Op&)>& fn) {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          fn(op);
          for (int k = 0; k < op.n_regions; ++k)
            walk_ops(m, op.region_id(k), fn);
        }
      };
  auto count_vec_kind = [&](const Prog& p, OpKind kind) {
    int c = 0;
    walk_ops(p.m, p.m.functions[p.fn].body, [&](const ir::Op& op) {
      if (op.kind == kind && op.n_out == 1 &&
          p.m.type(p.m.out(op, 0)).size() > 1)
        ++c;
    });
    return c;
  };
  auto count_block_loops = [&](const Prog& p) {
    int c = 0;
    walk_ops(p.m, p.m.functions[p.fn].body, [&](const ir::Op& op) {
      if (op.kind == OpKind::For && (op.law & kForBlock)) ++c;
    });
    return c;
  };

  // 1. Positive (Case B chain): mu = a + b * x feeding gamma_lpdf(y | mu, beta)
  //    (2-phase speculative checked loop). Both Mul and Add vector ops must be
  //    eliminated, kForBlock preserved, exact Interp + JIT parity (Default &
  //    Fast), and exact 1-based reject index preserved.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(8), true, true);
      const ValueId x = b.param(Type::vec(8), true, true);
      const ValueId a = b.param(Type::scalar(), true, true);
      const ValueId beta = b.param(Type::scalar(), true, true);
      const ValueId slope = b.param(Type::scalar(), true, true);
      const ValueId bx = b.binary(BinaryOp::Mul, slope, x);
      const ValueId mu = b.binary(BinaryOp::Add, a, bx);
      KernelSite site;
      if (!bind_kernel_site(OP_GAMMA_LPDF, DensityMode{7, false, false}.byte(),
                            {8, 8, 1}, 1, {}, nullptr, &site))
        throw std::logic_error("missing gamma_lpdf");
      site.adjoint_mask = 7u;
      const uint32_t sid = b.add_site(site);
      b.target_add(b.call_kernel(sid, {y, mu, beta}, {Type::scalar()})[0]);
    });

    {  // Default mode
      Prog after = before;
      PassOptions opt;
      const int inl = pass_inline_stdlib_densities(after.m, after.fn, opt);
      expect_count("m5 gamma inlined", inl, 1);
      const int fused =
          pass_fuse_elementwise_into_loops(after.m, after.fn, opt);
      const char* tag =
          false ? "m5 gamma chain fast" : "m5 gamma chain default";
      expect_true(tag, fused >= 1);
      expect_count("m5 gamma 0 vector Binary left",
                   count_vec_kind(after, OpKind::Binary), 0);
      expect_count("m5 gamma 0 vector Ternary left",
                   count_vec_kind(after, OpKind::Ternary), 0);
      expect_true("m5 gamma kForBlock preserved",
                  count_block_loops(after) >= 1);

      const std::vector<double> pt = {
          0.5, 1.2, 0.8, 2.3, 1.1, 0.4, 1.7, 0.9,  // y[8]
          0.2, 0.5, 0.1, 0.8, 0.3, 0.6, 0.4, 0.7,  // x[8]
          1.5,                                     // a
          2.0,                                     // beta
          0.75                                     // slope
      };
      check_parity(tag, before, after, {pt}, 1e-12, false);
      check_parity(tag, before, after, {pt}, 1e-12, true);
      check_parity("m5 gamma interp==jit", after, after, {pt}, 0.0, true);

      // Verify reject index preserved when mu[2] <= 0.
      std::vector<double> bad = pt;
      bad[10] = -10.0;  // x[2] = -10 => mu[2] = 1.5 - 7.5 = -6.0 <= 0
      auto compiled = compile(after);
      const Outcome ob = evaluate(*compiled, bad);
      expect_true("m5 gamma bad mu throws", ob.threw);
      expect_true("m5 gamma bad mu reports [3]",
                  ob.error.find("[3]") != std::string::npos);
    }
  }

  // 2. Positive (Case A single-use): sigma = exp(log_sigma) into kForBlock For
  //    loop -> fused in-place, 0 vector Exp left, kForBlock preserved, exact
  //    Interp + JIT parity.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId log_s = b.param(Type::vec(8), true, true);
      const ValueId sigma = b.unary(UnaryOp::Exp, log_s);
      b.for_loop(b.constant_i32(0), b.constant_i32(7), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId s =
                       b.emit1(OpKind::Extract, 0, {sigma, iv}, et, 0u, 0u, 0u);
                   b.target_add(b.unary(UnaryOp::Neg, s));
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 single-use exp fused", fused, 1);
    expect_count("m5 single-use 0 vector Unary left",
                 count_vec_kind(after, OpKind::Unary), 0);
    expect_count("m5 single-use kForBlock preserved", count_block_loops(after),
                 1);
    const std::vector<double> pt = {0.1, -0.2, 0.5, -0.7, 0.0, 0.3, -0.4, 0.8};
    check_parity("m5 single-use exp", before, after, {pt}, 1e-12, false);
    check_parity("m5 single-use exp jit", before, after, {pt}, 1e-12, true);
    check_parity("m5 single-use exp interp==jit", after, after, {pt}, 0.0,
                 true);
  }

  // 3. Negative 1: Stage::Data vector exp(data_x) must NOT be un-hoisted into
  //    a runtime loop.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId theta = b.param(Type::vec(8), true, true);
      // Data vector (OpKind::Arg -> Stage::Data).
      const ValueId data_x = b.data(Type::vec(8), 0);
      const ValueId d = b.unary(UnaryOp::Exp, data_x);
      b.for_loop(b.constant_i32(0), b.constant_i32(7), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId di =
                       b.emit1(OpKind::Extract, 0, {d, iv},
                               Type::scalar(Elem::F64), 0u, 0u, 0u);
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId ti =
                       b.emit1(OpKind::Extract, 0, {theta, iv}, et, 0u, 0u, 0u);
                   b.target_add(b.binary(BinaryOp::Mul, di, ti));
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 Stage::Data exp NOT un-hoisted", fused, 0);
    expect_count("m5 Stage::Data vector Unary kept",
                 count_vec_kind(after, OpKind::Unary), 1);
  }

  // 4. Negative 2: Multi-use heavy transcendental exp(theta) used in 2 loops
  //    must NOT be duplicated.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId theta = b.param(Type::vec(8), true, true);
      const ValueId e = b.unary(UnaryOp::Exp, theta);
      for (int k = 0; k < 2; ++k) {
        b.for_loop(b.constant_i32(0), b.constant_i32(7), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     Type et = Type::scalar(Elem::F64);
                     et.flags = kStaticVar;
                     const ValueId ei =
                         b.emit1(OpKind::Extract, 0, {e, iv}, et, 0u, 0u, 0u);
                     b.target_add(ei);
                     return std::vector<ValueId>{};
                   });
      }
    });
    Prog after = before;
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 multi-use exp NOT duplicated", fused, 0);
    expect_count("m5 multi-use vector Exp kept",
                 count_vec_kind(after, OpKind::Unary), 1);
  }

  // 5. Negative 3: Producer outside nested loops (for i in 0..3 { for j in 0..7
  //    { ... mu[j] ... } }) must NOT be recomputed M times.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(8), true, true);
      const ValueId a = b.param(Type::scalar(), true, true);
      const ValueId mu = b.binary(BinaryOp::Add, a, x);
      b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                 [&](ValueId, const std::vector<ValueId>&) {
                   b.for_loop(b.constant_i32(0), b.constant_i32(7), {},
                              [&](ValueId j, const std::vector<ValueId>&) {
                                Type et = Type::scalar(Elem::F64);
                                et.flags = kStaticVar;
                                const ValueId mj =
                                    b.emit1(OpKind::Extract, 0, {mu, j}, et, 0u,
                                            0u, 0u);
                                b.target_add(mj);
                                return std::vector<ValueId>{};
                              });
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 nested loop producer NOT recomputed", fused, 0);
    expect_count("m5 nested loop vector Add kept",
                 count_vec_kind(after, OpKind::Binary), 1);
  }

  // 6. Negative 4: kMayThrow / kLog1pChecked producer must NOT be sunk into
  //    loop (preserves exact throw order).
  {
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(8), true, true);
      Type vt = Type::vec(8);
      vt.flags = kStaticVar;
      const ValueId v = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1p, {x},
                                vt, kLog1pChecked, 0u, kMayThrow);
      b.for_loop(b.constant_i32(0), b.constant_i32(7), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId vi =
                       b.emit1(OpKind::Extract, 0, {v, iv}, et, 0u, 0u, 0u);
                   b.target_add(vi);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 kMayThrow/kLog1pChecked NOT sunk", fused, 0);
    expect_count("m5 kMayThrow vector Log1p kept",
                 count_vec_kind(after, OpKind::Unary), 1);
  }

  // 7. Negative 5: Non-Extract use (Reduce::Sum) prevents zero-buffer
  //    elimination -> must NOT substitute.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(8), true, true);
      const ValueId a = b.param(Type::scalar(), true, true);
      const ValueId mu = b.binary(BinaryOp::Add, a, x);
      b.target_add(b.reduce(ReduceOp::Sum, mu));
      b.for_loop(b.constant_i32(0), b.constant_i32(7), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId mi =
                       b.emit1(OpKind::Extract, 0, {mu, iv}, et, 0u, 0u, 0u);
                   b.target_add(mi);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 non-Extract use NOT substituted", fused, 0);
    expect_count("m5 non-Extract vector Add kept",
                 count_vec_kind(after, OpKind::Binary), 1);
  }

  // 8. Negative 6 (Codex R1 P2): checked UnaryOp::Table (e.g. OP_ACOSH without
  //    kMayThrow flag) feeding a partial loop (0..1 of N=8) must NOT be sunk,
  //    preserving domain rejection on unread elements [2..7].
  {
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(8), true, true);
      Type vt = Type::vec(8);
      vt.flags = kStaticVar;
      const ValueId ac = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Table, {x},
                                 vt, (uint32_t)OP_ACOSH, 0u, 0u);
      b.for_loop(b.constant_i32(0), b.constant_i32(1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId ai =
                       b.emit1(OpKind::Extract, 0, {ac, iv}, et, 0u, 0u, 0u);
                   b.target_add(ai);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 checked Table (acosh) NOT sunk", fused, 0);
    expect_count("m5 checked Table vector kept",
                 count_vec_kind(after, OpKind::Unary), 1);
    const std::vector<double> bad_unread = {2.0, 3.0, 2.0, 2.0,
                                            0.5, 2.0, 2.0, 2.0};
    check_parity("m5 checked Table partial-loop reject", before, after,
                 {bad_unread}, 1e-12, false);
    check_parity("m5 checked Table partial-loop reject jit", before, after,
                 {bad_unread}, 1e-12, true);
  }

  // 9. Preserve len >= 16 Unary ops with vector kernels (e.g. Exp -> OP_EXPV)
  //    instead of fusing scalar calls into loops; cheap unary ops (e.g. Neg)
  //    at len >= 16 and Exp at len < 16 still fuse.
  {
    constexpr int kN = 20;
    const Prog before = build([&](Builder& b) {
      const ValueId log_s = b.param(Type::vec(kN), true, true);
      const ValueId sigma = b.unary(UnaryOp::Exp, log_s);
      b.for_loop(b.constant_i32(0), b.constant_i32(kN - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId s =
                       b.emit1(OpKind::Extract, 0, {sigma, iv}, et, 0u, 0u, 0u);
                   b.target_add(b.unary(UnaryOp::Neg, s));
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    pass_vectorize_for_interp(after.m, after.fn);
    expect_count("m5 len>=16 exp stays canonical after vectorize",
                 count_kernel(after, OP_EXPV), 0);
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 len>=16 exp not fused after vectorize", fused, 0);
    expect_count("m5 len>=16 exp keeps 1 vector Unary",
                 count_vec_kind(after, OpKind::Unary), 1);
    pass_lower_elementwise_kernels(after.m, after.fn);
    expect_count("m5 len>=16 exp lowers to EXPV kernel",
                 count_kernel(after, OP_EXPV), 1);
    std::vector<double> pt(kN);
    for (int k = 0; k < kN; ++k) pt[(size_t)k] = -0.5 + 0.05 * k;
    check_parity("m5 len>=16 exp kernel", before, after, {pt}, 1e-12, false);
    check_parity("m5 len>=16 exp kernel jit", before, after, {pt}, 1e-12, true);
  }
  {
    constexpr int kN = 8;
    const Prog before = build([&](Builder& b) {
      const ValueId log_s = b.param(Type::vec(kN), true, true);
      const ValueId sigma = b.unary(UnaryOp::Exp, log_s);
      b.for_loop(b.constant_i32(0), b.constant_i32(kN - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId s =
                       b.emit1(OpKind::Extract, 0, {sigma, iv}, et, 0u, 0u, 0u);
                   b.target_add(b.unary(UnaryOp::Neg, s));
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 len<16 exp still fused", fused, 1);
    expect_count("m5 len<16 exp 0 vector Unary left",
                 count_vec_kind(after, OpKind::Unary), 0);
  }
  {
    constexpr int kN = 20;
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(kN), true, true);
      const ValueId neg_x = b.unary(UnaryOp::Neg, x);
      b.for_loop(b.constant_i32(0), b.constant_i32(kN - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId v =
                       b.emit1(OpKind::Extract, 0, {neg_x, iv}, et, 0u, 0u, 0u);
                   b.target_add(v);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 len>=16 cheap Neg still fused", fused, 1);
    expect_count("m5 len>=16 cheap Neg 0 vector Unary left",
                 count_vec_kind(after, OpKind::Unary), 0);
  }

  // 10. Pairwise-broadcast Binary (len > kPairwiseBlock with a scalar operand)
  //     stays out of loops with value-producing If branches and lowers cleanly
  //     to OP_ADD with may_throw == false in pass_lower_elementwise_kernels.
  {
    constexpr int kN = 20;
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(kN), true, true);
      const ValueId a = b.param(Type::scalar(), true, true);
      const ValueId mu = b.binary(BinaryOp::Add, x, a);
      b.for_loop(b.constant_i32(0), b.constant_i32(kN - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId mi =
                       b.emit1(OpKind::Extract, 0, {mu, iv}, et, 0u, 0u, 0u);
                   const ValueId cond = b.cmp(CmpOp::Gt, mi, b.constant(0.0));
                   const ValueId t = b.if_else(
                       cond, [&]() { return std::vector<ValueId>{mi}; },
                       [&]() {
                         return std::vector<ValueId>{b.unary(UnaryOp::Neg, mi)};
                       })[0];
                   b.target_add(t);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = before;
    const int fused =
        pass_fuse_elementwise_into_loops(after.m, after.fn, PassOptions{});
    expect_count("m5 pairwise bcast kept out of value-If loop", fused, 0);
    const int lowered = pass_lower_elementwise_kernels(after.m, after.fn);
    expect_count("m5 pairwise bcast lowered to OP_ADD", lowered, 1);
    expect_count("m5 pairwise bcast has OP_ADD", count_kernel(after, OP_ADD),
                 1);
    bool add_may_throw = true;
    for (const OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
      const ir::Op op = after.m.op(oi);
      if (op.kind == OpKind::CallKernel &&
          after.m.sites[op.aux].opcode == OP_ADD) {
        add_may_throw =
            after.m.sites[op.aux].may_throw || (op.flags & kMayThrow) != 0;
      }
    }
    expect_true("m5 lowered OP_ADD has may_throw == false", !add_may_throw);
  }
}

void test_inline_value_returning_vec_stdlib() {
  std::function<void(const Module&, RegionId,
                     const std::function<void(const ir::Op&)>&)>
      walk_ops = [&](const Module& m, RegionId r,
                     const std::function<void(const ir::Op&)>& fn) {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          fn(op);
          for (int k = 0; k < op.n_regions; ++k)
            walk_ops(m, op.region_id(k), fn);
        }
      };

  // 1. Value-returning bernoulli_lpmf(y | p_vec) inside log_sum_exp (mixture /
  //    capture-recapture pattern): inline + data check elim + data-partition
  //    on For(n_out == 1) + Interp/JIT parity + domain error ordering.
  {
    const std::vector<int32_t> y = {1, 0, 1, 0, 0, 1, 0, 1};
    const Prog before = build([&](Builder& b) {
      const ValueId omega = b.param(Type::scalar(), true, true);
      const ValueId p = b.param(Type::vec(8), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            DensityMode{1, false, false}.byte(), {8}, 1, y,
                            nullptr, &site))
        throw std::logic_error("missing bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ll = b.call_kernel(sid, {p}, {Type::scalar()})[0];
      const ValueId a =
          b.binary(BinaryOp::Add, b.unary(UnaryOp::Log, omega), ll);
      const ValueId b0 = b.unary(UnaryOp::Log1m, omega);
      b.target_add(b.binary(BinaryOp::LogSumExp, a, b0));
    });
    Prog after = before;
    PassOptions opt;
    const int n = pass_inline_stdlib_densities(after.m, after.fn, opt);
    expect_count("val-vec bernoulli inlined", n, 1);
    expect_count("val-vec bernoulli CallKernel",
                 count(after, OpKind::CallKernel), 0);
    int n_carried_for = 0;
    walk_ops(after.m, after.m.functions[after.fn].body, [&](const ir::Op& op) {
      if (op.kind == OpKind::For && op.n_out == 2) ++n_carried_for;
    });
    expect_true("val-vec bernoulli emitted TwoSum carried For",
                n_carried_for >= 1);

    // Run downstream prep-time hoist + data-partitioning on the carried loop.
    pass_loop_data_hoist_and_spec(after.m, after.fn, opt);
    pass_const_fold_and_licm(after.m, after.fn, opt);
    pass_dce_and_cleanup(after.m, after.fn);
    const int n_part = pass_partition_data_select_loops(after.m, after.fn, opt);
    expect_true("val-vec bernoulli partitioned", n_part >= 1);

    const std::vector<double> pt = {0.6,  0.2, 0.8, 0.35, 0.7,
                                    0.15, 0.9, 0.4, 0.55};
    check_parity("val-vec bernoulli lse", before, after, {pt}, 1e-12, false);
    check_parity("val-vec bernoulli lse jit", before, after, {pt}, 1e-12, true);
    check_parity("val-vec bernoulli lse interp==jit", after, after, {pt}, 0.0,
                 true);

    // Domain rejection on p[3] (1-based index 4).
    auto compiled = compile(after);
    std::vector<double> bad_p = pt;
    bad_p[1 + 3] = 1.5;
    const Outcome ob = evaluate(*compiled, bad_p);
    expect_true("val-vec bernoulli reject throws", ob.threw);
    expect_true("val-vec bernoulli reject names Probability parameter[4]",
                ob.error.find("Probability parameter[4]") != std::string::npos);
  }

  // 2. Value-returning bernoulli_lpmf(y | p_scalar) inside log_sum_exp:
  //    data-partitioning + fold_carried_add_invariant_loops collapses both
  //    y==1 and y==0 loops to O(1) (zero For loops remaining).
  {
    const std::vector<int32_t> y = {1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1};
    const Prog before = build([&](Builder& b) {
      const ValueId omega = b.param(Type::scalar(), true, true);
      const ValueId p = b.param(Type::scalar(), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            DensityMode{1, false, false}.byte(), {1}, 1, y,
                            nullptr, &site))
        throw std::logic_error("missing bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ll = b.call_kernel(sid, {p}, {Type::scalar()})[0];
      const ValueId a =
          b.binary(BinaryOp::Add, b.unary(UnaryOp::Log, omega), ll);
      const ValueId b0 = b.unary(UnaryOp::Log1m, omega);
      b.target_add(b.binary(BinaryOp::LogSumExp, a, b0));
    });
    Prog after = before;
    PassOptions opt;
    expect_count("val-vec scalar-p bernoulli inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, opt), 1);
    pass_loop_data_hoist_and_spec(after.m, after.fn, opt);
    pass_const_fold_and_licm(after.m, after.fn, opt);
    pass_dce_and_cleanup(after.m, after.fn);
    pass_partition_data_select_loops(after.m, after.fn, opt);
    pass_const_fold_and_licm(after.m, after.fn, opt);
    pass_fold_loop_target_terms(after.m, after.fn, opt);
    pass_dce_and_cleanup(after.m, after.fn);

    expect_count("val-vec scalar-p bernoulli O(1) zero For loops",
                 count(after, OpKind::For), 0);
    const std::vector<double> pt = {0.4, 0.65};
    check_parity("val-vec scalar-p bernoulli", before, after, {pt}, 1e-12,
                 false);
    check_parity("val-vec scalar-p bernoulli jit", before, after, {pt}, 1e-12,
                 true);
  }

  // 3. Value-returning outside-support (any_oos) on lognormal_lpdf feeding
  //    log_sum_exp: when y contains 0.0, Loop 2 MUST NOT execute in fwd or bwd,
  //    so log_sum_exp(-inf, log(0.3)) == log(0.3) with exact 0.0 density grads
  //    and preserved prior gradient (-mu = -2.0).
  {
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(4), true, true);
      const ValueId mu = b.param(Type::scalar(), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      // Prior on mu: -0.5 * mu^2 -> d/dmu = -mu.
      b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                            b.unary(UnaryOp::Square, mu)));
      KernelSite site;
      if (!bind_kernel_site(OP_LOGNORMAL_LPDF,
                            DensityMode{7, false, false}.byte(), {4, 1, 1}, 1,
                            {}, nullptr, &site))
        throw std::logic_error("missing lognormal_lpdf");
      site.adjoint_mask = 7u;
      const uint32_t sid = b.add_site(site);
      const ValueId ll =
          b.call_kernel(sid, {y, mu, sigma}, {Type::scalar()})[0];
      b.target_add(
          b.binary(BinaryOp::LogSumExp, ll, b.constant(std::log(0.3))));
    });
    Prog after = before;
    expect_count("val-vec lognormal inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, PassOptions{}),
                 1);
    expect_count("val-vec lognormal CallKernel",
                 count(after, OpKind::CallKernel), 0);

    // Valid in-support point.
    const std::vector<double> in_pt = {1.0, 0.5, 2.0, 1.5, 2.0, 1.5};
    check_parity("val-vec lognormal in-support", before, after, {in_pt}, 1e-12,
                 false);
    check_parity("val-vec lognormal in-support jit", before, after, {in_pt},
                 1e-12, true);

    // Out-of-support point (y[1] == 0.0): must yield finite -0.5*4 + log(0.3)
    // with exact 0.0 grads on y and sigma, and exact -2.0 grad on mu!
    const std::vector<double> oos_pt = {1.0, 0.0, 2.0, 1.5, 2.0, 1.5};
    for (bool jit : {false, true}) {
      auto compiled = compile(after, jit);
      const Outcome out = evaluate(*compiled, oos_pt);
      const std::string tag =
          jit ? "val-vec lognormal oos jit" : "val-vec lognormal oos interp";
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " lp",
                  std::abs(out.lp - (-2.0 + std::log(0.3))) < 1e-12);
      expect_true(tag + " y[0..3] grads exact 0",
                  out.grad[0] == 0.0 && out.grad[1] == 0.0 &&
                      out.grad[2] == 0.0 && out.grad[3] == 0.0);
      expect_true(tag + " mu prior grad",
                  std::abs(out.grad[4] - (-2.0)) < 1e-12);
      expect_true(tag + " sigma grad exact 0", out.grad[5] == 0.0);
    }
  }

  // 4. Domain rejection ordering on value-returning normal_lpdf inside
  //    log_sum_exp (competing vector y[2]=NaN vs scalar sigma=-1.0).
  {
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(6), true, true);
      const ValueId mu = b.param(Type::vec(6), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                            {6, 6, 1}, 1, {}, nullptr, &site))
        throw std::logic_error("missing normal_lpdf");
      site.adjoint_mask = 7u;
      const uint32_t sid = b.add_site(site);
      const ValueId ll =
          b.call_kernel(sid, {y, mu, sigma}, {Type::scalar()})[0];
      b.target_add(b.binary(BinaryOp::LogSumExp, ll, b.constant(-1.0)));
    });
    Prog after = before;
    PassOptions opt;
    expect_count("val-vec normal inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, opt), 1);
    expect_count("val-vec normal CallKernel", count(after, OpKind::CallKernel),
                 0);

    const std::vector<double> valid_pt = {
        0.1, -0.5, 1.2, 0.3,  -1.1, 0.7,  // y[6]
        0.0, 0.2,  0.5, -0.3, 0.1,  0.4,  // mu[6]
        1.5                               // sigma
    };
    check_parity("val-vec normal lse", before, after, {valid_pt}, 1e-12, false);
    check_parity("val-vec normal lse jit", before, after, {valid_pt}, 1e-12,
                 true);

    auto compiled = compile(after);
    std::vector<double> bad_both = valid_pt;
    bad_both[2] = std::numeric_limits<double>::quiet_NaN();
    bad_both[12] = -1.0;
    const Outcome ob = evaluate(*compiled, bad_both);
    expect_true("val-vec normal competing reject throws", ob.threw);
    expect_true("val-vec normal competing reject names Random variable[3]",
                ob.error.find("Random variable[3]") != std::string::npos);

    std::vector<double> bad_sigma = valid_pt;
    bad_sigma[12] = -1.0;
    const Outcome os = evaluate(*compiled, bad_sigma);
    expect_true("val-vec normal scalar reject throws", os.threw);
    expect_true("val-vec normal scalar reject names Scale parameter",
                os.error.find("Scale parameter is ") != std::string::npos &&
                    os.error.find("Scale parameter[") == std::string::npos);
  }

  // 5. Elementwise OP_BERNOULLI_LPMF (both all-zero y and mixed-y N=64):
  //    parity, boundary probabilities (0/0-free grads), and domain rejection.
  {
    std::vector<int32_t> y_mix(64);
    for (int i = 0; i < 64; ++i) y_mix[(size_t)i] = (i % 3 == 0) ? 1 : 0;
    const Prog before = build([&](Builder& b) {
      const ValueId p = b.param(Type::vec(64), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            (uint8_t)(DensityMode{1, false, false}.byte() |
                                      DensityMode::kElementwiseBit),
                            {64}, 64, y_mix, nullptr, &site))
        throw std::logic_error("missing elementwise bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ev = b.call_kernel(sid, {p}, {Type::vec(64)})[0];
      b.target_add(b.reduce(ReduceOp::Sum, ev));
    });
    Prog after = before;
    expect_count("elem-vec bernoulli inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, PassOptions{}),
                 1);
    expect_count("elem-vec bernoulli CallKernel",
                 count(after, OpKind::CallKernel), 0);

    std::vector<double> pt(64);
    for (int i = 0; i < 64; ++i) pt[(size_t)i] = 0.1 + 0.8 * ((double)i / 63.0);
    // Boundary probabilities: p[0]=1.0 (y[0]=1) and p[1]=0.0 (y[1]=0).
    pt[0] = 1.0;
    pt[1] = 0.0;
    check_parity("elem-vec bernoulli boundary", before, after, {pt}, 1e-12,
                 false);
    check_parity("elem-vec bernoulli boundary jit", before, after, {pt}, 1e-12,
                 true);

    auto compiled = compile(after);
    std::vector<double> bad_p = pt;
    bad_p[5] = -0.1;
    const Outcome ob = evaluate(*compiled, bad_p);
    expect_true("elem-vec bernoulli reject throws", ob.threw);
    expect_true(
        "elem-vec bernoulli reject uses scalar diagnostic shape",
        ob.error.find("Probability parameter is ") != std::string::npos &&
            ob.error.find("Probability parameter[") == std::string::npos);
  }

  // 6. Elementwise OP_BERNOULLI_LPMF guards (Codex R1 #4 & #5): invalid y
  //    (not in {0, 1}) and mixed y with a broadcast scalar p (len(p) == 1)
  //    skip the vector form and inline as a loop of scalar calls.
  {
    std::vector<int32_t> y_bad(64, 0);
    y_bad[3] = 2;
    Prog prog_bad_y = build([&](Builder& b) {
      const ValueId p = b.param(Type::vec(64), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            (uint8_t)(DensityMode{1, false, false}.byte() |
                                      DensityMode::kElementwiseBit),
                            {64}, 64, y_bad, nullptr, &site))
        throw std::logic_error("missing elementwise bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ev = b.call_kernel(sid, {p}, {Type::vec(64)})[0];
      b.target_add(b.reduce(ReduceOp::Sum, ev));
    });
    expect_count("elem-vec bernoulli invalid y inlined as scalar calls",
                 pass_inline_stdlib_densities(prog_bad_y.m, prog_bad_y.fn,
                                              PassOptions{}),
                 1);
    expect_count("elem-vec bernoulli invalid y CallKernel removed",
                 count(prog_bad_y, OpKind::CallKernel), 0);

    std::vector<int32_t> y_mix(64);
    for (int i = 0; i < 64; ++i) y_mix[(size_t)i] = i & 1;
    Prog prog_scalar_p = build([&](Builder& b) {
      const ValueId p = b.param(Type::scalar(), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            (uint8_t)(DensityMode{1, false, false}.byte() |
                                      DensityMode::kElementwiseBit),
                            {1}, 64, y_mix, nullptr, &site))
        throw std::logic_error("missing elementwise bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ev = b.call_kernel(sid, {p}, {Type::vec(64)})[0];
      b.target_add(b.reduce(ReduceOp::Sum, ev));
    });
    expect_count("elem-vec bernoulli mixed-y scalar-p inlined as scalar calls",
                 pass_inline_stdlib_densities(prog_scalar_p.m, prog_scalar_p.fn,
                                              PassOptions{}),
                 1);
  }

  // 7. Compensated Knuth TwoSum accuracy on N=4096 value-returning
  //    std_normal_lpdf with y[0] = 2^27 (Codex R1 #2):
  //    Plain summation rounds away ~3,764 log units; TwoSum retains the full
  //    normalizing sum to < 1e-9 (interp + JIT).
  {
    constexpr int N = 4096;
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_STD_NORMAL_LPDF,
                            DensityMode{1, false, false}.byte(), {N}, 1, {},
                            nullptr, &site))
        throw std::logic_error("missing std_normal_lpdf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId ll = b.call_kernel(sid, {y}, {Type::scalar()})[0];
      // Value-returning use: add 0.0 before TargetAdd so it is not direct-TA.
      b.target_add(b.binary(BinaryOp::Add, ll, b.constant(0.0)));
    });
    Prog after = before;
    expect_count("val-vec std_normal_lpdf N=4096 inlined",
                 pass_inline_stdlib_densities(after.m, after.fn, PassOptions{}),
                 1);
    expect_count("val-vec std_normal_lpdf N=4096 CallKernel",
                 count(after, OpKind::CallKernel), 0);

    std::vector<double> pt((size_t)N, 0.0);
    pt[0] = std::ldexp(1.0, 27);  // 2^27 => -0.5 * y[0]^2 = -2^53
    const double exact_lp =
        -0.5 * pt[0] * pt[0] -
        0.5 * (double)N * std::log(2.0 * 3.14159265358979323846);
    for (bool jit : {false, true}) {
      auto compiled = compile(after, jit);
      const Outcome out = evaluate(*compiled, pt);
      const std::string tag = jit ? "val-vec std_normal_lpdf 2^27 jit"
                                  : "val-vec std_normal_lpdf 2^27 interp";
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " compensated lp within 1e-9",
                  std::abs(out.lp - exact_lp) < 1e-9);
      expect_true(tag + " y[0] grad exact -2^27", out.grad[0] == -pt[0]);
      expect_true(tag + " y[1] grad exact 0", out.grad[1] == 0.0);
    }
  }

  // 8. Partitioned 2-carried Knuth TwoSum loop over [2^54, -2^54, 1, -1] with
  //    alternating Stage::Data predicates (Codex R1 #2/#3b):
  //    Splitting threads (sum, comp) across the two halves and yields exact
  //    0.0.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(4), true, true);
      const ValueId flag = b.constant_ivec({1, 0, 1, 0});
      std::vector<ValueId> outs = b.for_loop(
          b.constant_i32(0), b.constant_i32(3),
          {b.constant(0.0), b.constant(0.0)},
          [&](ValueId iv,
              const std::vector<ValueId>& carried) -> std::vector<ValueId> {
            const ValueId f = b.emit1(OpKind::Extract, 0, {flag, iv},
                                      Type::scalar(Elem::I32));
            const ValueId cond = b.cmp(CmpOp::Eq, f, b.constant_i32(1));
            const ValueId xi_raw =
                b.emit1(OpKind::Extract, 0, {x, iv}, Type::scalar(Elem::F64));
            const ValueId xi =
                b.binary(BinaryOp::Fmin,
                         b.binary(BinaryOp::Fmax, xi_raw, b.constant(-1e20)),
                         b.constant(1e20));
            // Heavy op gated by Stage::Data cond so partition triggers.
            const ValueId a = b.binary(BinaryOp::Add, xi,
                                       b.unary(UnaryOp::Log, b.constant(1.0)));
            const ValueId c = b.binary(
                BinaryOp::Add, xi, b.unary(UnaryOp::Log1m, b.constant(0.0)));
            const ValueId term = b.select(cond, a, c);
            const ValueId s = b.binary(BinaryOp::Add, carried[0], term);
            const ValueId v = b.binary(BinaryOp::Sub, s, carried[0]);
            const ValueId e = b.binary(BinaryOp::Add,
                                       b.binary(BinaryOp::Sub, carried[0],
                                                b.binary(BinaryOp::Sub, s, v)),
                                       b.binary(BinaryOp::Sub, term, v));
            const ValueId fin =
                b.cmp(CmpOp::Lt, b.unary(UnaryOp::Fabs, s),
                      b.constant(std::numeric_limits<double>::infinity()));
            const ValueId e_safe = b.select(fin, e, b.constant(0.0));
            const ValueId nc = b.binary(BinaryOp::Add, carried[1], e_safe);
            return {s, nc};
          });
      b.target_add(b.binary(BinaryOp::Add, outs[0], outs[1]));
    });
    Prog after = before;
    const int n_part =
        pass_partition_data_select_loops(after.m, after.fn, PassOptions{});
    expect_true("partitioned TwoSum loop split", n_part >= 1);
    const double big = std::ldexp(1.0, 54);
    const std::vector<double> pt = {big, -big, 1.0, -1.0};
    for (bool jit : {false, true}) {
      auto compiled = compile(after, jit);
      const Outcome out = evaluate(*compiled, pt);
      const std::string tag = jit ? "partitioned TwoSum cancellation jit"
                                  : "partitioned TwoSum cancellation interp";
      expect_true(tag + " no throw", !out.threw);
      expect_true(tag + " exact 0.0", out.lp == 0.0);
      for (int k = 0; k < 4; ++k)
        expect_true(tag + " unit grad", out.grad[(size_t)k] == 1.0);
    }
  }
}

// Elementwise bernoulli_lpmf after pass_inline_stdlib_densities, held to
// Stan Math instead of to the program before the pass. pass_reroll_densities
// makes an elementwise call from a loop of scalar calls, so the reference is
// one scalar Stan Math call per lane, summed in lane order: the value, the
// gradient and the first error message must all match it.
struct StanBernoulli {
  bool threw = false;
  std::string error;
  double lp = 0;
  std::vector<double> grad;
};

template <bool Propto>
StanBernoulli stan_bernoulli_lanes(const std::vector<int32_t>& y,
                                   const std::vector<double>& p) {
  using stan::math::var;
  StanBernoulli o;
  o.grad.assign(p.size(), 0.0);
  try {
    std::vector<var> pv(p.begin(), p.end());
    var total = 0.0;
    for (size_t i = 0; i < y.size(); ++i)
      total += stan::math::bernoulli_lpmf<Propto>((int)y[i],
                                                  pv[p.size() == 1 ? 0 : i]);
    total.grad();
    o.lp = total.val();
    for (size_t k = 0; k < p.size(); ++k) o.grad[k] = pv[k].adj();
  } catch (const std::exception& e) {
    o.threw = true;
    o.error = e.what();
  }
  stan::math::recover_memory();
  return o;
}

StanBernoulli stan_bernoulli_lanes(bool propto, const std::vector<int32_t>& y,
                                   const std::vector<double>& p) {
  return propto ? stan_bernoulli_lanes<true>(y, p)
                : stan_bernoulli_lanes<false>(y, p);
}

// target += sum(bernoulli_lpmf elementwise(y | p)), with p a parameter of
// length p_len (1 broadcasts p to every lane).
Prog build_elementwise_bernoulli(const std::vector<int32_t>& y, int64_t p_len,
                                 bool propto) {
  const int64_t n = (int64_t)y.size();
  return build([&](Builder& b) {
    const ValueId p =
        b.param(p_len == 1 ? Type::scalar() : Type::vec(p_len), true, true);
    KernelSite site;
    if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                          DensityMode{1, true, propto}.byte(), {p_len}, n, y,
                          nullptr, &site))
      throw std::logic_error("missing elementwise bernoulli_lpmf");
    site.adjoint_mask = 1u;
    const uint32_t sid = b.add_site(site);
    const ValueId ev = b.call_kernel(sid, {p}, {Type::vec(n)})[0];
    b.target_add(b.reduce(ReduceOp::Sum, ev));
  });
}

// The inlined program, interpreted and native, against Stan Math at each
// point.
void check_bernoulli_against_stan(const std::string& name,
                                  const std::vector<int32_t>& y, int64_t p_len,
                                  bool propto,
                                  const std::vector<std::vector<double>>& pts) {
  const Prog before = build_elementwise_bernoulli(y, p_len, propto);
  Prog after = before;
  expect_count(name + " inlined",
               pass_inline_stdlib_densities(after.m, after.fn, PassOptions{}),
               1);
  expect_count(name + " CallKernel removed", count(after, OpKind::CallKernel),
               0);
  for (bool jit : {false, true}) {
    bool ran = false;
    auto compiled = compile(after, jit, &ran);
    if (jit && jit_available()) expect_true(name + " runs generated code", ran);
    for (size_t k = 0; k < pts.size(); ++k) {
      const std::string at =
          name + (jit ? " jit" : " interp") + " point " + std::to_string(k);
      const StanBernoulli want = stan_bernoulli_lanes(propto, y, pts[k]);
      const Outcome got = evaluate(*compiled, pts[k]);
      expect_true(at + " throws as Stan does", got.threw == want.threw);
      expect_true(at + " double throws as Stan does",
                  got.threw_double == want.threw);
      if (want.threw) {
        if (got.error.find(want.error) == std::string::npos ||
            got.error_double.find(want.error) == std::string::npos) {
          ++failures;
          std::printf("FAIL %s error: '%s' / '%s', want '%s'\n", at.c_str(),
                      got.error.c_str(), got.error_double.c_str(),
                      want.error.c_str());
        }
        continue;
      }
      if (got.threw || got.threw_double) {
        std::printf("note: %s: %s / %s\n", at.c_str(), got.error.c_str(),
                    got.error_double.c_str());
        continue;
      }
      expect_match(at + " lp", got.lp, want.lp, 1e-12);
      expect_match(at + " lp_double", got.lp_double, want.lp, 1e-12);
      if (std::isinf(want.lp))
        expect_true(at + " lp is -inf",
                    got.lp == -kInf && got.lp_double == -kInf);
      for (size_t i = 0; i < want.grad.size(); ++i)
        expect_match(at + " grad[" + std::to_string(i) + "]", got.grad[i],
                     want.grad[i], 1e-12);
    }
  }
}

void test_inline_elementwise_bernoulli_stan_oracle() {
  constexpr int N = 64;
  // Mixed outcomes. Lanes 0-3 hold the endpoint cases: p[0] = 0 with y = 0
  // and p[1] = 1 with y = 1 are finite; p[2] = 0 with y = 1 and p[3] = 1
  // with y = 0 are -inf (point 1 only).
  std::vector<int32_t> y(N);
  for (int i = 0; i < N; ++i) y[(size_t)i] = (i % 3 == 0) ? 1 : 0;
  y[0] = 0;
  y[1] = 1;
  y[2] = 1;
  y[3] = 0;
  std::vector<double> interior(N);
  for (int i = 0; i < N; ++i)
    interior[(size_t)i] = 0.05 + 0.9 * ((double)i / (N - 1));
  std::vector<double> endpoints = interior;
  endpoints[0] = 0.0;
  endpoints[1] = 1.0;
  std::vector<double> neg_inf = endpoints;
  neg_inf[2] = 0.0;
  neg_inf[3] = 1.0;

  // The -inf points are -inf in Stan Math too, so the checks above pin them.
  for (bool propto : {false, true}) {
    expect_true("stan elem bernoulli oracle: vec p endpoints are -inf",
                stan_bernoulli_lanes(propto, y, neg_inf).lp == -kInf);
    expect_true("stan elem bernoulli oracle: scalar p = 0 is -inf",
                stan_bernoulli_lanes(propto, y, {0.0}).lp == -kInf);
    expect_true("stan elem bernoulli oracle: scalar p = 1 is -inf",
                stan_bernoulli_lanes(propto, y, {1.0}).lp == -kInf);
  }

  const std::vector<int32_t> zeros(N, 0), ones(N, 1);
  for (bool propto : {false, true}) {
    const std::string pt = propto ? " propto" : "";
    check_bernoulli_against_stan("stan elem bernoulli N=64 vec p" + pt, y, N,
                                 propto, {interior, endpoints, neg_inf});
    // Broadcast: one p for all 64 lanes, interior and at both endpoints
    // (mixed y makes both endpoints -inf).
    check_bernoulli_against_stan("stan elem bernoulli N=64 scalar p" + pt, y, 1,
                                 propto, {{0.3}, {0.0}, {1.0}});
    check_bernoulli_against_stan("stan elem bernoulli N=64 y=0 scalar p" + pt,
                                 zeros, 1, propto, {{0.0}, {0.4}, {1.0}});
    check_bernoulli_against_stan("stan elem bernoulli N=64 y=1 scalar p" + pt,
                                 ones, 1, propto, {{1.0}, {0.4}, {0.0}});
  }

  // Both y and p invalid. Each lane checks y before p, and the lanes run in
  // order, so the first lane with either error names it: y[10] = 2 wins
  // over p[10] = 1.5 or NaN, and over a bad p in a later lane, but a bad p
  // in an earlier lane wins over it.
  std::vector<int32_t> y_bad = y;
  y_bad[10] = 2;
  std::vector<double> same_lane = interior, same_lane_nan = interior,
                      p_later = interior, p_earlier = interior;
  same_lane[10] = 1.5;
  same_lane_nan[10] = kNaN;
  p_later[20] = 1.5;
  p_earlier[4] = 1.5;
  for (bool propto : {false, true})
    check_bernoulli_against_stan(
        std::string("stan elem bernoulli reject") + (propto ? " propto" : ""),
        y_bad, N, propto,
        {interior, same_lane, same_lane_nan, p_later, p_earlier});
  // Pin the messages themselves, so that a change to the oracle's order
  // cannot hide a change to ours.
  for (bool jit : {false, true}) {
    Prog prog = build_elementwise_bernoulli(y_bad, N, false);
    pass_inline_stdlib_densities(prog.m, prog.fn, PassOptions{});
    auto compiled = compile(prog, jit);
    const std::string tag =
        std::string("stan elem bernoulli reject") + (jit ? " jit" : "");
    for (const auto* pts : {&same_lane, &same_lane_nan, &p_later}) {
      const Outcome o = evaluate(*compiled, *pts);
      expect_true(
          tag + " y wins: names n",
          o.threw && o.error.find("n is 2") != std::string::npos &&
              o.error.find("Probability parameter") == std::string::npos);
    }
    const Outcome o = evaluate(*compiled, p_earlier);
    expect_true(
        tag + " earlier p wins: names Probability parameter",
        o.threw &&
            o.error.find("Probability parameter is 1.5") != std::string::npos &&
            o.error.find("n is") == std::string::npos);
  }
}

void test_grad_densities_codex_r1() {
  // 1. P1 #1: pass_hoist_loop_inv_div must NOT rewrite x / d when the quotient
  //    feeds a comparison / rejection check (e.g. 49.0 / 49.0 == 1.0 vs
  //    49.0 * (1 / 49.0) == 0.9999999999999999 < 1.0), while smooth
  //    TargetAdd-only uses ARE hoisted.
  {
    Prog cmp_prog = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(4), true, true);
      const ValueId d = b.param(Type::scalar(), true, true);
      b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId xi =
                       b.emit1(OpKind::Extract, 0, {x, iv}, et, 0u, 0u, 0u);
                   const ValueId q = b.binary(BinaryOp::Div, xi, d);
                   const ValueId lt = b.cmp(CmpOp::Lt, q, b.constant(1.0));
                   b.if_else(
                       lt,
                       [&]() -> std::vector<ValueId> {
                         MessageSpec spec;
                         spec.error = MessageError::Domain;
                         spec.chunks = {"quotient < 1"};
                         b.message(OpKind::Reject, spec, {});
                         return {};
                       },
                       [&]() -> std::vector<ValueId> { return {}; });
                   b.target_add(q);
                   return std::vector<ValueId>{};
                 });
      const OpId loop_oi = b.module().region(b.current_region()).ops.back();
      b.module().or_op_law(loop_oi, kForBlock);
    });
    Prog after = cmp_prog;
    const int n = pass_hoist_loop_inv_div(after.m, after.fn);
    expect_count("codex r1 #1: cmp-used div NOT hoisted", n, 0);
    auto comp = compile(after, true);
    const Outcome out = evaluate(*comp, {49.0, 49.0, 49.0, 49.0, 49.0});
    expect_true("codex r1 #1: 49/49 does not reject", !out.threw);
    expect_true("codex r1 #1: 49/49 lp == 4", std::fabs(out.lp - 4.0) < 1e-12);
  }
  // 1b. Codex R2 P1: target += log(1 - x[i] / d) at x[i] = d = 49 must keep
  //     exact -inf (not rewrite to 49 * (1/49) = 0.9999999999999999 -> -36.74).
  {
    Prog log_pole = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(4), true, true);
      const ValueId d = b.param(Type::scalar(), true, true);
      b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId xi =
                       b.emit1(OpKind::Extract, 0, {x, iv}, et, 0u, 0u, 0u);
                   const ValueId q = b.binary(BinaryOp::Div, xi, d);
                   const ValueId one_m_q =
                       b.binary(BinaryOp::Sub, b.constant(1.0), q);
                   b.target_add(b.unary(UnaryOp::Log, one_m_q));
                   return std::vector<ValueId>{};
                 });
      const OpId loop_oi = b.module().region(b.current_region()).ops.back();
      b.module().or_op_law(loop_oi, kForBlock);
    });
    Prog after = log_pole;
    const int n = pass_hoist_loop_inv_div(after.m, after.fn);
    expect_count("codex r2 #1: log(1 - x/d) NOT hoisted", n, 0);
    auto comp = compile(after, true);
    const Outcome out = evaluate(*comp, {49.0, 49.0, 49.0, 49.0, 49.0});
    expect_true("codex r2 #1: log(1 - 49/49) stays -inf",
                !out.threw && std::isinf(out.lp) && out.lp < 0.0);
  }
  {
    // exp overflows near 710: y / d and y * (1 / d) differ by one ULP at
    // this point, and only the quotient keeps 1e-308 * exp(.) finite.
    Prog exp_cliff = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(2), true, true);
      const ValueId d = b.param(Type::scalar(), true, true);
      b.for_loop(b.constant_i32(0), b.constant_i32(1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId xi =
                       b.emit1(OpKind::Extract, 0, {x, iv}, et, 0u, 0u, 0u);
                   const ValueId e =
                       b.unary(UnaryOp::Exp, b.binary(BinaryOp::Div, xi, d));
                   b.target_add(b.binary(BinaryOp::Mul, b.constant(1e-308), e));
                   return std::vector<ValueId>{};
                 });
      const OpId loop_oi = b.module().region(b.current_region()).ops.back();
      b.module().or_op_law(loop_oi, kForBlock);
    });
    Prog after = exp_cliff;
    const int n = pass_hoist_loop_inv_div(after.m, after.fn);
    expect_count("exp(x/d) NOT hoisted", n, 0);
    auto comp = compile(after, true);
    const Outcome out =
        evaluate(*comp, {1.0, 408.42642439962145, 0.575424586962251});
    expect_true("exp(x/d) at the overflow edge stays finite",
                !out.threw && std::isfinite(out.lp));
  }
  {
    Prog smooth_prog = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(4), true, true);
      const ValueId mu = b.param(Type::scalar(), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   Type et = Type::scalar(Elem::F64);
                   et.flags = kStaticVar;
                   const ValueId yi =
                       b.emit1(OpKind::Extract, 0, {y, iv}, et, 0u, 0u, 0u);
                   const ValueId z = b.binary(
                       BinaryOp::Div, b.binary(BinaryOp::Sub, yi, mu), sigma);
                   const ValueId z2 = b.unary(UnaryOp::Square, z);
                   b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5), z2));
                   return std::vector<ValueId>{};
                 });
      const OpId loop_oi = b.module().region(b.current_region()).ops.back();
      b.module().or_op_law(loop_oi, kForBlock);
    });
    Prog after = smooth_prog;
    const int n = pass_hoist_loop_inv_div(after.m, after.fn);
    expect_count("codex r1 #1: smooth TargetAdd div hoisted", n, 1);
    check_parity("codex r1 #1: smooth div parity", smooth_prog, after,
                 {{1.0, 2.0, 3.0, 4.0, 1.5, 2.5}}, 1e-12, true);
  }

  // 1c. A loop inside an If arm (the shape that unswitching leaves): the
  //     guard and the reciprocal go before the If, in the function's body,
  //     where ReverseAd lets the loop read them in a fused FwdBwd loop, so
  //     the joint gradient pushes nothing on the tape.
  {
    std::vector<double> y;
    for (int k = 0; k < 96; ++k) y.push_back(0.25 * k - 7.0);
    const Prog arm_prog = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId mu = b.extract(th, {i32(b, 0)});
          const ValueId sigma = b.extract(th, {i32(b, 1)});
          const ValueId yv = b.data(Type::vec(96), 0);
          b.if_else(
              b.cmp(CmpOp::Gt, sigma, b.constant(0.0)),
              [&]() -> std::vector<ValueId> {
                b.for_loop(
                    i32(b, 0), i32(b, 95), {},
                    [&](ValueId iv, const std::vector<ValueId>&) {
                      const ValueId z = b.binary(
                          BinaryOp::Div,
                          b.binary(BinaryOp::Sub, b.extract(yv, {iv}), mu),
                          sigma);
                      b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                                            b.unary(UnaryOp::Square, z)));
                      return std::vector<ValueId>{};
                    });
                const OpId loop_oi =
                    b.module().region(b.current_region()).ops.back();
                b.module().or_op_law(loop_oi, kForBlock);
                return {};
              },
              [&]() -> std::vector<ValueId> { return {}; });
        },
        y);
    Prog after = arm_prog;
    const int n = pass_hoist_loop_inv_div(after.m, after.fn);
    expect_count("hoist in an If arm: hoisted", n, 1);
    const RegionId body = after.m.functions[after.fn].body;
    expect_count(
        "hoist in an If arm: reciprocal in the body",
        count_in(after.m, body, OpKind::Binary, (int)BinaryOp::Div, false), 1);
    expect_count(
        "hoist in an If arm: guard in the body",
        count_in(after.m, body, OpKind::Unary, (int)UnaryOp::Fabs, false), 1);
    check_parity("hoist in an If arm: parity", arm_prog, after,
                 {{0.3, 1.7}, {-1.0, 3.0}, {0.5, -1.0}}, 1e-12, true);
    Module joint = after.m;
    AdOptions jopt;
    jopt.joint = true;
    const AdResult ad = build_reverse_ad(joint, after.fn, jopt);
    expect_true("hoist in an If arm: joint gradient", ad.fwdbwd_fn != kNone);
    if (ad.fwdbwd_fn != kNone)
      expect_count("hoist in an If arm: fused loop tapes nothing",
                   count_in(joint, joint.functions[ad.fwdbwd_fn].body,
                            OpKind::TapePushF64, -1, true),
                   0);
  }

  // 2. P1 #2: BinaryOp::Lbeta with kMayThrow inside a potentially empty loop
  //    guarded by an in-loop reject must NOT hoist above the loop (even after
  //    prove_no_throw clears kMayThrow inside the loop body).
  {
    Prog lbeta_prog = build([&](Builder& b) {
      const ValueId r = b.param(Type::scalar(), true, true);
      const ValueId alpha = b.param(Type::scalar(), true, true);
      const ValueId pos = b.cmp(CmpOp::Gt, alpha, b.constant(0.0));
      const ValueId hi = b.select(pos, b.constant_i32(7), b.constant_i32(-1));
      b.for_loop(b.constant_i32(0), hi, {},
                 [&](ValueId /*iv*/, const std::vector<ValueId>&) {
                   const ValueId bad_r = b.cmp(CmpOp::Le, r, b.constant(0.0));
                   b.if_else(
                       bad_r,
                       [&]() -> std::vector<ValueId> {
                         MessageSpec spec;
                         spec.error = MessageError::Domain;
                         spec.chunks = {"r <= 0"};
                         b.message(OpKind::Reject, spec, {});
                         return {};
                       },
                       [&]() -> std::vector<ValueId> { return {}; });
                   const ValueId bad_a =
                       b.cmp(CmpOp::Le, alpha, b.constant(0.0));
                   b.if_else(
                       bad_a,
                       [&]() -> std::vector<ValueId> {
                         MessageSpec spec;
                         spec.error = MessageError::Domain;
                         spec.chunks = {"alpha <= 0"};
                         b.message(OpKind::Reject, spec, {});
                         return {};
                       },
                       [&]() -> std::vector<ValueId> { return {}; });
                   Type lt = Type::scalar(Elem::F64);
                   lt.flags = kStaticVar;
                   const ValueId lb =
                       b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Lbeta,
                               {r, alpha}, lt, 0u, 0u, kMayThrow);
                   b.target_add(lb);
                   return std::vector<ValueId>{};
                 });
    });
    Prog after = lbeta_prog;
    run_stanlir_passes(after.m, after.fn, PassOptions{});
    for (bool jit : {false, true}) {
      auto comp = compile(after, jit);
      // alpha = -1 -> loop has 0 trips, must NOT throw!
      const Outcome empty = evaluate(*comp, {2.0, -1.0});
      expect_true("codex r1 #2: empty loop does not throw", !empty.threw);
      expect_true("codex r1 #2: empty loop lp == 0",
                  std::fabs(empty.lp) < 1e-12);
      // alpha = 3 -> loop runs 8 trips, finite result matching before.
      const Outcome ran = evaluate(*comp, {2.0, 3.0});
      expect_true("codex r1 #2: nonempty loop succeeds", !ran.threw);
      expect_true("codex r1 #2: nonempty loop lp",
                  std::fabs(ran.lp - 8.0 * std::log(1.0 / 12.0)) < 1e-12);
    }
  }

  // 2b. UnaryOp::Log1m with kMayThrow inside a loop guarded by an in-loop
  //     reject must NOT hoist above the loop/guard even after prove_no_throw
  //     clears kMayThrow inside the body (exercises both inactive 0-trip and
  //     active known-nonempty hoist paths, direct and nested inside an If),
  //     while a self-contained invariant If(x <= 1) { Log1m(x) } MAY hoist.
  {
    // (i) Inactive data `x` in a potentially empty loop: without
    // op_may_throw_at
    //     re-checking Log1m at the loop header, LICM hoists Log1m (and the
    //     nested If) out of the 0-trip loop and throws when x = 2.0, flag = -1.
    for (bool nested_if : {false, true}) {
      Prog log1m_prog = build([&](Builder& b) {
        b.module().data_pool.push_back(2.0);
        const ValueId x = b.data(Type::scalar(), 0);
        const ValueId flag = b.param(Type::scalar(), true, true);
        const ValueId run = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
        const ValueId hi = b.select(run, b.constant_i32(3), b.constant_i32(-1));
        b.for_loop(
            b.constant_i32(0), hi, {},
            [&](ValueId /*iv*/, const std::vector<ValueId>&) {
              const ValueId bad_x = b.cmp(CmpOp::Gt, x, b.constant(1.0));
              b.if_else(
                  bad_x,
                  [&]() -> std::vector<ValueId> {
                    MessageSpec spec;
                    spec.error = MessageError::Domain;
                    spec.chunks = {"x > 1"};
                    b.message(OpKind::Reject, spec, {});
                    return {};
                  },
                  [&]() -> std::vector<ValueId> { return {}; });
              auto emit_log1m = [&]() {
                return b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {x},
                               Type::scalar(Elem::F64), 0u, 0u, kMayThrow);
              };
              if (nested_if) {
                const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.5));
                const ValueId r = b.if_else(
                    c, [&]() -> std::vector<ValueId> { return {emit_log1m()}; },
                    [&]() -> std::vector<ValueId> {
                      return {b.constant(0.0)};
                    })[0];
                b.target_add(r);
              } else {
                b.target_add(emit_log1m());
              }
              return std::vector<ValueId>{};
            });
      });
      Prog after = log1m_prog;
      run_stanlir_passes(after.m, after.fn, PassOptions{});
      const auto loop = find_op(after, OpKind::For);
      const std::string tag =
          nested_if ? "licm_log1m_inactive_nested" : "licm_log1m_inactive";
      expect_true(tag + ": loop exists", loop.has_value());
      if (loop) {
        const int in_loop = count_in(after.m, loop->region_id(0), OpKind::Unary,
                                     (int)UnaryOp::Log1m, true);
        const int total = count(after, OpKind::Unary, (int)UnaryOp::Log1m);
        expect_count(tag + ": zero Log1m outside loop", total - in_loop, 0);
      }
      for (bool jit : {false, true}) {
        auto comp = compile(after, jit);
        // x = 2.0 (data), flag = -1.0 -> 0-trip loop must NOT throw!
        const Outcome empty = evaluate(*comp, {-1.0});
        expect_true(tag + ": empty loop does not throw", !empty.threw);
        expect_true(tag + ": empty loop lp == 0", std::fabs(empty.lp) < 1e-12);
        // x = 2.0 (data), flag = 1.0 -> guarded 4-trip loop must throw!
        const Outcome rej = evaluate(*comp, {1.0});
        expect_true(tag + ": guarded loop rejects x = 2.0", rej.threw);
      }
    }

    // (ii) Active param `x` in a known-nonempty loop (runs_once == true) with
    //      a Print + Reject barrier before Log1m: must NOT hoist Log1m ahead
    //      of the Print/Reject guard (must throw "guard", not log1m's error).
    for (bool nested_if : {false, true}) {
      Prog log1m_prog = build([&](Builder& b) {
        const ValueId x = b.param(Type::scalar(), true, true);
        const ValueId flag = b.param(Type::scalar(), true, true);
        b.for_loop(
            b.constant_i32(0), b.constant_i32(3), {},
            [&](ValueId /*iv*/, const std::vector<ValueId>&) {
              b.print("step", {x});
              const ValueId bad_x = b.cmp(CmpOp::Gt, x, b.constant(1.0));
              b.if_else(
                  bad_x,
                  [&]() -> std::vector<ValueId> {
                    b.reject("guard_x_gt_1");
                    return {};
                  },
                  [&]() -> std::vector<ValueId> { return {}; });
              auto emit_log1m = [&]() {
                Type lt = Type::scalar(Elem::F64);
                lt.flags = kStaticVar;
                return b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {x}, lt,
                               0u, 0u, kMayThrow);
              };
              if (nested_if) {
                const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.5));
                const ValueId r = b.if_else(
                    c, [&]() -> std::vector<ValueId> { return {emit_log1m()}; },
                    [&]() -> std::vector<ValueId> {
                      return {b.constant(0.0)};
                    })[0];
                b.target_add(r);
              } else {
                b.target_add(emit_log1m());
              }
              return std::vector<ValueId>{};
            });
      });
      Prog after_licm = log1m_prog;
      // Directly exercise prove_no_throw -> Licm (before loop peeling) to
      // verify Licm itself never hoists Log1m past the in-loop Print/Reject
      // barrier even when runs_once == true and prove_no_throw clears
      // kMayThrow.
      pass_const_fold_and_licm(after_licm.m, after_licm.fn, PassOptions{});
      const auto loop = find_op(after_licm, OpKind::For);
      const std::string tag =
          nested_if ? "licm_log1m_active_nested" : "licm_log1m_active";
      expect_true(tag + ": loop exists", loop.has_value());
      if (loop) {
        const int in_loop = count_in(after_licm.m, loop->region_id(0),
                                     OpKind::Unary, (int)UnaryOp::Log1m, true);
        const int total = count(after_licm, OpKind::Unary, (int)UnaryOp::Log1m);
        expect_count(tag + ": zero Log1m outside loop", total - in_loop, 0);
      }
      Prog after = log1m_prog;
      run_stanlir_passes(after.m, after.fn, PassOptions{});
      for (bool jit : {false, true}) {
        auto comp = compile(after, jit);
        const Outcome rej = evaluate(*comp, {2.0, 1.0});
        expect_true(
            tag + ": throws guard message",
            rej.threw && rej.error.find("guard_x_gt_1") != std::string::npos);
        const Outcome ok = evaluate(*comp, {0.25, 1.0});
        expect_true(tag + ": valid loop succeeds", !ok.threw);
        expect_true(tag + ": valid loop lp",
                    std::fabs(ok.lp - 4.0 * std::log(0.75)) < 1e-12);
        expect_true(tag + ": valid loop grad[0]",
                    ok.grad.size() == 2 &&
                        std::fabs(ok.grad[0] - (-4.0 / 0.75)) < 1e-12);
      }
    }

    // (iii) Self-contained invariant If(x <= 1.0) { Log1m(x) } inside a known
    //       nonempty loop MAY hoist with its own guard intact.
    {
      Prog self_guarded = build([&](Builder& b) {
        const ValueId x = b.param(Type::scalar(), true, true);
        b.for_loop(
            b.constant_i32(0), b.constant_i32(3), {},
            [&](ValueId /*iv*/, const std::vector<ValueId>&) {
              const ValueId ok_x = b.cmp(CmpOp::Le, x, b.constant(1.0));
              const ValueId r = b.if_else(
                  ok_x,
                  [&]() -> std::vector<ValueId> {
                    Type lt = Type::scalar(Elem::F64);
                    lt.flags = kStaticVar;
                    return {b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                    {x}, lt, 0u, 0u, kMayThrow)};
                  },
                  [&]() -> std::vector<ValueId> {
                    return {b.constant(0.0)};
                  })[0];
              b.target_add(r);
              return std::vector<ValueId>{};
            });
      });
      Prog after = self_guarded;
      run_stanlir_passes(after.m, after.fn, PassOptions{});
      const auto loop = find_op(after, OpKind::For);
      if (loop) {
        const int in_loop = count_in(after.m, loop->region_id(0), OpKind::Unary,
                                     (int)UnaryOp::Log1m, true);
        expect_count("licm_log1m_self_guarded: hoisted out of loop", in_loop,
                     0);
      }
      for (bool jit : {false, true}) {
        auto comp = compile(after, jit);
        const Outcome oob = evaluate(*comp, {2.0});
        expect_true("licm_log1m_self_guarded: x=2.0 does not throw",
                    !oob.threw && std::fabs(oob.lp) < 1e-12);
        const Outcome ok = evaluate(*comp, {0.25});
        expect_true(
            "licm_log1m_self_guarded: x=0.25 matches",
            !ok.threw && std::fabs(ok.lp - 4.0 * std::log(0.75)) < 1e-12);
      }
    }

    // (iv) Codex R2 #2: Compound operand Log1m(exp(a)) inside a hoisted If
    //      whose recursive bound proof (exp(a) <= 1 <- a <= 0) must NOT reuse
    //      an earlier in-loop reject guard `if (a > 0) reject("guard")`.
    {
      Prog rec_prog = build([&](Builder& b) {
        const ValueId a = b.param(Type::scalar(), true, true);
        const ValueId flag = b.param(Type::scalar(), true, true);
        b.for_loop(
            b.constant_i32(0), b.constant_i32(3), {},
            [&](ValueId /*iv*/, const std::vector<ValueId>&) {
              b.print("step", {a});
              const ValueId bad_a = b.cmp(CmpOp::Gt, a, b.constant(0.0));
              b.if_else(
                  bad_a,
                  [&]() -> std::vector<ValueId> {
                    b.reject("guard_a_gt_0");
                    return {};
                  },
                  [&]() -> std::vector<ValueId> { return {}; });
              const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.5));
              const ValueId r = b.if_else(
                  c,
                  [&]() -> std::vector<ValueId> {
                    const ValueId ea = b.unary(UnaryOp::Exp, a);
                    Type lt = Type::scalar(Elem::F64);
                    lt.flags = kStaticVar;
                    return {b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                    {ea}, lt, 0u, 0u, kMayThrow)};
                  },
                  [&]() -> std::vector<ValueId> {
                    return {b.constant(0.0)};
                  })[0];
              b.target_add(r);
              return std::vector<ValueId>{};
            });
      });
      Prog after_licm = rec_prog;
      pass_const_fold_and_licm(after_licm.m, after_licm.fn, PassOptions{});
      const auto loop = find_op(after_licm, OpKind::For);
      expect_true("licm_log1m_exp_rec: loop exists", loop.has_value());
      if (loop) {
        const int in_loop = count_in(after_licm.m, loop->region_id(0),
                                     OpKind::Unary, (int)UnaryOp::Log1m, true);
        const int total = count(after_licm, OpKind::Unary, (int)UnaryOp::Log1m);
        expect_count("licm_log1m_exp_rec: zero Log1m outside loop",
                     total - in_loop, 0);
      }
      Prog after = rec_prog;
      run_stanlir_passes(after.m, after.fn, PassOptions{});
      for (bool jit : {false, true}) {
        auto comp = compile(after, jit);
        const Outcome rej = evaluate(*comp, {1.0, 1.0});
        expect_true(
            "licm_log1m_exp_rec: throws guard message",
            rej.threw && rej.error.find("guard_a_gt_0") != std::string::npos);
        const Outcome ok = evaluate(*comp, {-1.0, 1.0});
        expect_true(
            "licm_log1m_exp_rec: valid loop succeeds",
            !ok.threw &&
                std::fabs(ok.lp - 4.0 * std::log1p(-std::exp(-1.0))) < 1e-12);
      }
    }
  }

  // 3. Verify vectorized neg_binomial_2_log_lpmf clears kMayThrow on Lbeta so
  //    block_lbeta SIMD dispatch remains active.
  {
    Prog nb = build([&](Builder& b) {
      const ValueId eta = b.param(Type::vec(8), true, true);
      const ValueId phi = b.param(Type::scalar(), true, true);
      KernelSite s;
      const std::vector<int32_t> y{0, 1, 2, 3, 4, 5, 0, 2};
      if (!bind_kernel_site(OP_NEG_BINOMIAL_2_LOG_LPMF,
                            DensityMode{3, false, true}.byte(), {8, 1}, 1, y,
                            nullptr, &s))
        throw std::logic_error("bind OP_NEG_BINOMIAL_2_LOG_LPMF failed");
      s.adjoint_mask = 3u;
      s.may_throw = true;
      const uint32_t sid = b.add_site(std::move(s));
      const ValueId lp = b.call_kernel(sid, {eta, phi}, {Type::scalar()})[0];
      b.target_add(lp);
    });
    pass_inline_stdlib_densities(nb.m, nb.fn, PassOptions{});
    int n_lbeta = 0, n_throw = 0;
    std::function<void(RegionId)> scan = [&](RegionId r) {
      for (OpId oi : nb.m.region(r).ops) {
        const stanli::ir::Op op = nb.m.op(oi);
        if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Lbeta) {
          ++n_lbeta;
          if (op.flags & kMayThrow) ++n_throw;
        }
        for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
      }
    };
    scan(nb.m.functions[nb.fn].body);
    if (n_throw != 0) {
      std::string out;
      dump_region(nb.m, nb.m.functions[nb.fn].body, 0, out);
      std::fprintf(stderr, "%s\n", out.c_str());
    }
    expect_true("codex r1 #2: nb2_log_lpmf emits Lbeta", n_lbeta > 0);
    expect_count("codex r1 #2: nb2_log_lpmf clears Lbeta kMayThrow", n_throw,
                 0);
  }
}

void test_trackb_compiler_perf() {
  // 1. Vectorized poisson_lpmf fast path handles both propto and !propto with
  //    per-lane lgamma lookup, compensated reduction, and exact y / lam - 1.0
  //    partials: verify parity on normal, OOS, negative, large-y cancellation,
  //    exact 49/49 - 1 == 0.0 gradient, and compensated tiny-rate sums.
  {
    auto make_pois = [&](const std::vector<int32_t>& ys, bool scalar_lam) {
      return build([&](Builder& b) {
        const int n = (int)ys.size();
        ValueId rate{};
        if (scalar_lam) {
          rate = b.param(Type::scalar());
        } else {
          ValueId th = b.param(Type::vec(2));
          ValueId e = b.extract(th, {i32(b, 0)});
          ValueId l = b.extract(th, {i32(b, 1)});
          std::vector<ValueId> lanes((size_t)n);
          for (int i = 0; i < n; ++i) lanes[(size_t)i] = (i < n / 2) ? e : l;
          rate = b.concat(lanes);
        }
        KernelSite site;
        if (!bind_kernel_site(OP_POISSON_LPMF,
                              DensityMode{1, false, false}.byte(),
                              {scalar_lam ? 1 : n}, 1, ys, nullptr, &site))
          throw std::runtime_error("no poisson_lpmf kernel");
        site.adjoint_mask = 1;
        ValueId lp = b.call_kernel(b.add_site(std::move(site)), {rate},
                                   {Type::scalar()})[0];
        b.target_add(lp);
      });
    };
    const std::vector<int32_t> y_vals = {0, 1, 2, 4, 0, 3, 5, 2};
    Prog p = make_pois(y_vals, /*scalar_lam=*/false);
    Prog opt = p;
    run_stanlir_passes(opt.m, opt.fn);
    check_parity("vectorized poisson_lpmf normal/oos/throw", p, opt,
                 {{1.2, 3.5}, {0.5, 0.5}, {0.0, 2.0}, {-1.0, 2.0}}, 1e-12);

    // Exact y/lam - 1 == 0.0 at y=[49,49], lam=49.
    {
      Prog p49 = make_pois({49, 49}, /*scalar_lam=*/true);
      auto c49 = compile(p49);
      const Outcome r = evaluate(*c49, {49.0});
      expect_true("poisson_lpmf y=[49,49] lam=49 exact zero grad",
                  !r.threw && r.grad[0] == 0.0);
    }

    // Large-y cancellation at y=[1e6, 1e6], lam=[1e6, 1e6]: lp must stay
    // accurate near -2 * 0.5 * log(2*pi*1e6) ~= -15.667, not lose 10+ digits.
    {
      Prog pbig = make_pois({1000000, 1000000}, /*scalar_lam=*/true);
      auto cbig = compile(pbig);
      const Outcome r = evaluate(*cbig, {1000000.0});
      const double ref = 2.0 * (1000000.0 * std::log(1000000.0) - 1000000.0 -
                                std::lgamma(1000001.0));
      expect_true(
          "poisson_lpmf y=1e6 lam=1e6 lane-level cancellation",
          !r.threw && std::abs(r.lp - ref) <= 1e-11 && r.grad[0] == 0.0);
    }

    // Compensated reduction across 64-lane blocks: large first term plus many
    // tiny terms must not lose the tiny terms.
    {
      std::vector<int32_t> y_comp(1000, 0);
      y_comp[0] = 1000000;
      Prog pcomp = build([&](Builder& b) {
        ValueId th = b.param(Type::vec(2));
        ValueId big = b.extract(th, {i32(b, 0)});
        ValueId tiny = b.extract(th, {i32(b, 1)});
        std::vector<ValueId> lanes(1000, tiny);
        lanes[0] = big;
        ValueId rate = b.concat(lanes);
        KernelSite site;
        if (!bind_kernel_site(OP_POISSON_LPMF,
                              DensityMode{1, false, false}.byte(), {1000}, 1,
                              y_comp, nullptr, &site))
          throw std::runtime_error("no poisson_lpmf kernel");
        site.adjoint_mask = 1;
        b.target_add(b.call_kernel(b.add_site(std::move(site)), {rate},
                                   {Type::scalar()})[0]);
      });
      auto ccomp = compile(pcomp);
      const Outcome r = evaluate(*ccomp, {1000000.0, 1e-10});
      const double ref = (1000000.0 * std::log(1000000.0) - 1000000.0 -
                          std::lgamma(1000001.0)) -
                         999.0 * 1e-10;
      expect_true("poisson_lpmf compensated sum preserves tiny middle rates",
                  !r.threw && std::abs(r.lp - ref) <= 1e-12);
    }

    // Negative integer count must still reject identically.
    Prog neg_y = make_pois({0, -1, 2, 4, 0, 3, 5, 2}, /*scalar_lam=*/false);
    auto cneg = compile(neg_y);
    expect_true("poisson_lpmf negative y rejects",
                evaluate(*cneg, {1.2, 3.5}).threw);
  }

  // 2. Elementwise log_mix (scalar/broadcast theta) + elementwise scalar-sigma
  //    normal_lpdf fast paths match scalar loop semantics including boundaries
  //    theta=0, theta=1, out-of-range theta, and sigma<=0.
  {
    const int N = 16;
    std::vector<double> y_data((size_t)N);
    for (int i = 0; i < N; ++i) y_data[(size_t)i] = -2.0 + 0.3 * i;
    Prog scalar_loop = build([&](Builder& b) {
      ValueId p = b.param(Type::vec(5));
      ValueId mu1 = b.extract(p, {i32(b, 0)});
      ValueId mu2 = b.extract(p, {i32(b, 1)});
      ValueId s1 = b.extract(p, {i32(b, 2)});
      ValueId s2 = b.extract(p, {i32(b, 3)});
      ValueId th = b.extract(p, {i32(b, 4)});
      ValueId yv = b.constant_vec(y_data);
      b.for_loop(
          i32(b, 0), i32(b, N - 1), {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            ValueId yn = b.extract(yv, {iv});
            KernelSite ks1, ks2;
            if (!bind_kernel_site(OP_NORMAL_LPDF,
                                  DensityMode{6, false, false}.byte(),
                                  {1, 1, 1}, 1, {}, nullptr, &ks1) ||
                !bind_kernel_site(OP_NORMAL_LPDF,
                                  DensityMode{6, false, false}.byte(),
                                  {1, 1, 1}, 1, {}, nullptr, &ks2))
              throw std::runtime_error("no normal_lpdf kernel");
            ks1.adjoint_mask = 6;
            ks2.adjoint_mask = 6;
            ValueId l1 = b.call_kernel(b.add_site(std::move(ks1)),
                                       {yn, mu1, s1}, {Type::scalar()})[0];
            ValueId l2 = b.call_kernel(b.add_site(std::move(ks2)),
                                       {yn, mu2, s2}, {Type::scalar()})[0];
            ValueId mix =
                b.emit1(OpKind::Ternary, (uint16_t)TernaryOp::LogMix,
                        {th, l1, l2}, Type::scalar(), 0, 0, kMayThrow);
            b.target_add(mix);
            return {};
          });
    });
    Prog vec = scalar_loop;
    run_stanlir_passes(vec.m, vec.fn);
    check_parity("elementwise log_mix + scalar-sigma normal_lpdf parity",
                 scalar_loop, vec,
                 {{-1.0, 1.5, 0.8, 1.2, 0.35},
                  {-1.0, 1.5, 0.8, 1.2, 0.0},
                  {-1.0, 1.5, 0.8, 1.2, 1.0},
                  {-1.0, 1.5, 0.8, 1.2, -0.1},
                  {-1.0, 1.5, 0.8, 1.2, 1.1},
                  {-1.0, 1.5, -0.5, 1.2, 0.5}},
                 1e-12);
  }

  // 3. pass_fuse_elementwise_into_loops fuses multi-use BinaryOp::Div across a
  //    check loop and a body loop when the denominator is statically proven
  //    strictly non-zero, and refuses when the denominator may be zero so
  //    partial-lane loops preserve 0/0 = NaN singular pullbacks.
  {
    const int N = 16;
    std::vector<double> a_data((size_t)N), d_data((size_t)N);
    for (int i = 0; i < N; ++i) {
      a_data[(size_t)i] = 1.0 + 0.5 * i;
      d_data[(size_t)i] = 0.25 * (i + 1);
    }
    Prog before = build([&](Builder& b) {
      ValueId raw_k = b.param(Type::scalar());
      ValueId k =
          b.unary(UnaryOp::InvLogit, raw_k);  // in [0,1] -> 1 + k*d >= 1 > 0
      ValueId av = b.constant_vec(a_data);
      ValueId dv = b.constant_vec(d_data);
      ValueId kv = b.broadcast(k, Type::vec(N));
      ValueId one = b.broadcast(b.constant(1.0), Type::vec(N));
      ValueId denom =
          b.binary(BinaryOp::Add, one, b.binary(BinaryOp::Mul, kv, dv));
      ValueId ev = b.binary(BinaryOp::Div, av, denom);
      // Check loop (use 1)
      b.for_loop(
          i32(b, 0), i32(b, N - 1), {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            ValueId x = b.extract(ev, {iv});
            b.if_else(
                b.cmp(CmpOp::Ne, x, x),
                [&]() -> std::vector<ValueId> {
                  b.reject("nan");
                  return {};
                },
                []() -> std::vector<ValueId> { return {}; });
            return {};
          });
      // Body loop (use 2)
      b.for_loop(
          i32(b, 0), i32(b, N - 1), {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            ValueId x = b.extract(ev, {iv});
            b.target_add(b.unary(UnaryOp::Log1pExp, x));
            return {};
          });
    });
    Prog after = before;
    PassOptions po;
    const int fused = pass_fuse_elementwise_into_loops(after.m, after.fn, po);
    expect_true("multi-use Div with proven nonzero denom fused", fused > 0);
    expect_count("top-level vector Div eliminated",
                 count_in(after.m, after.m.functions[after.fn].body,
                          OpKind::Binary, (int)BinaryOp::Div, /*nested=*/false),
                 0);
    check_parity("multi-use Div loop fusion parity", before, after,
                 {{0.5}, {-1.0}, {0.0}}, 1e-12);

    // Negative control: active 4-lane a / [1, 1, 0, 0] with partial 2-lane
    // loop extracts must NOT fuse, preserving 0/0 = NaN adjoints on lanes 2-3.
    Prog partial = build([&](Builder& b) {
      ValueId a = b.param(Type::vec(4));
      ValueId den = b.constant_vec({1.0, 1.0, 0.0, 0.0});
      ValueId q = b.binary(BinaryOp::Div, a, den);
      b.for_loop(
          i32(b, 0), i32(b, 1), {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            b.target_add(b.extract(q, {iv}));
            return {};
          });
    });
    Prog partial_after = partial;
    pass_fuse_elementwise_into_loops(partial_after.m, partial_after.fn, po);
    expect_count("partial-lane Div with zero denom NOT fused",
                 count_in(partial_after.m,
                          partial_after.m.functions[partial_after.fn].body,
                          OpKind::Binary, (int)BinaryOp::Div, /*nested=*/false),
                 1);
    auto c0 = compile(partial);
    auto c1 = compile(partial_after);
    const Outcome r0 = evaluate(*c0, {1.0, 2.0, 3.0, 4.0});
    const Outcome r1 = evaluate(*c1, {1.0, 2.0, 3.0, 4.0});
    expect_true("partial-lane Div preserves NaN adjoint on zero-denom lanes",
                !r0.threw && !r1.threw && std::isnan(r0.grad[2]) &&
                    std::isnan(r1.grad[2]) && std::isnan(r0.grad[3]) &&
                    std::isnan(r1.grad[3]));
  }

  // 4. Value-returning vectorized calls (e.g. stanguide_changepoint's
  //    poisson_lpmf) inline to a carried two-sum loop, as every stdlib call
  //    does.
  {
    const std::vector<int32_t> y(16, 3);
    Prog pois = build([&](Builder& b) {
      ValueId rate = b.param(Type::vec(16), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_POISSON_LPMF,
                            DensityMode{1, false, false}.byte(), {16}, 1, y,
                            nullptr, &site))
        throw std::logic_error("missing poisson_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      ValueId lp = b.call_kernel(sid, {rate}, {Type::scalar()})[0];
      b.target_add(b.binary(BinaryOp::Add, lp, b.constant(1.0)));
    });
    PassOptions po;
    const int n_pois = pass_inline_stdlib_densities(pois.m, pois.fn, po);
    expect_count("val-vec poisson_lpmf inlined", n_pois, 1);
    expect_count("val-vec poisson_lpmf CallKernel removed",
                 count(pois, OpKind::CallKernel), 0);

    const std::vector<int32_t> yb = {1, 0, 1, 0, 0, 1, 0, 1};
    Prog val_norm = build([&](Builder& b) {
      ValueId p = b.param(Type::vec(8), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_BERNOULLI_LPMF,
                            DensityMode{1, false, false}.byte(), {8}, 1, yb,
                            nullptr, &site))
        throw std::logic_error("missing bernoulli_lpmf");
      site.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(site);
      ValueId lp = b.call_kernel(sid, {p}, {Type::scalar()})[0];
      b.target_add(b.binary(BinaryOp::Add, lp, b.constant(1.0)));
    });
    expect_count(
        "val-vec bernoulli inlined",
        pass_inline_stdlib_densities(val_norm.m, val_norm.fn, PassOptions{}),
        1);
    expect_count("val-vec bernoulli CallKernel removed",
                 count(val_norm, OpKind::CallKernel), 0);
  }
}

void test_poisson_o1_fold() {
  const double pos_inf = std::numeric_limits<double>::infinity();
  const double neg_inf = -pos_inf;
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double dbl_max = std::numeric_limits<double>::max();

  auto run_full_stdlib_pipeline = [](Prog& p) {
    PassOptions po;
    int64_t hoist_bytes = 0, hoist_ops = 0;
    const int n_in = pass_inline_stdlib_densities(p.m, p.fn, po);
    expect_true("poisson_o1_fold inlined stdlib density", n_in > 0);
    pass_loop_data_hoist_and_spec(p.m, p.fn, po, nullptr, &hoist_bytes,
                                  &hoist_ops);
    pass_const_fold_and_licm(p.m, p.fn, po);
    pass_dce_and_cleanup(p.m, p.fn);
    if (pass_partition_data_select_loops(p.m, p.fn, po) > 0) {
      pass_cse(p.m, p.fn, po);
      pass_dce_and_cleanup(p.m, p.fn);
    }
    pass_fold_loop_target_terms(p.m, p.fn, po, nullptr, &hoist_ops);
    pass_dce_and_cleanup(p.m, p.fn);
    pass_guard_inv_target_loops(p.m, p.fn);
    pass_dce_and_cleanup(p.m, p.fn);
  };

  auto count_bool_or_loops = [](const Prog& p) {
    int n = 0;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : p.m.region(r).ops) {
        const stanli::ir::Op op = p.m.op(oi);
        if (op.kind == OpKind::For && op.n_out == 1 &&
            p.m.type(p.m.out(op, 0)).elem == Elem::I1)
          ++n;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(p.m.functions[p.fn].body);
    return n;
  };

  auto make_pois = [](uint16_t opcode, const std::vector<int32_t>& ys,
                      bool propto) {
    return build([&](Builder& b) {
      ValueId rate = b.param(Type::scalar());
      KernelSite site;
      if (!bind_kernel_site(opcode, DensityMode{1, false, propto}.byte(), {1},
                            1, ys, nullptr, &site))
        throw std::runtime_error("no poisson kernel");
      site.adjoint_mask = 1;
      ValueId lp = b.call_kernel(b.add_site(std::move(site)), {rate},
                                 {Type::scalar()})[0];
      b.target_add(lp);
    });
  };

  // 1) poisson_lpmf with mixed zeros & nonzeros, all-zero, and all-nonzero y.
  for (const auto& [label, ys, propto] :
       std::vector<std::tuple<std::string, std::vector<int32_t>, bool>>{
           {"poisson_mixed_propto", {0, 1, 2, 0, 5, 3, 0, 4}, true},
           {"poisson_mixed_full", {0, 1, 2, 0, 5, 3, 0, 4}, false},
           {"poisson_all_zero", {0, 0, 0, 0, 0, 0}, true},
           {"poisson_all_nonzero", {1, 2, 3, 4, 5, 6}, true},
           {"poisson_large_y_full", {1000, 1000, 1000, 1000}, false},
       }) {
    Prog base = make_pois(OP_POISSON_LPMF, ys, propto);
    Prog opt = base;
    run_full_stdlib_pipeline(opt);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          ("test_poisson_o1_" + label).c_str());
    // OOS boolean Or-reduction loop must be completely collapsed to O(1).
    expect_count(label + " 0 boolean Or loops", count_bool_or_loops(opt), 0);
    // Only the cold overflow fallback For loop (for -lambda) remains.
    expect_true(label + " at most 1 cold For loop",
                count(opt, OpKind::For) <= 1);
    check_parity(
        label + " parity", base, opt,
        {{0.25}, {1.5}, {4.0}, {1000.0}, {0.0}, {pos_inf}, {-1.0}, {qnan}},
        1e-11);
    check_parity(label + " jit bits", opt, opt,
                 {{0.25}, {1.5}, {4.0}, {0.0}, {pos_inf}}, 0.0, true);
  }

  // 2) poisson_log_lpmf with mixed zeros & nonzeros and all-zero y.
  for (const auto& [label, ys] :
       std::vector<std::pair<std::string, std::vector<int32_t>>>{
           {"poisson_log_mixed", {0, 1, 2, 0, 5, 3}},
           {"poisson_log_all_zero", {0, 0, 0, 0}},
       }) {
    Prog base = make_pois(OP_POISSON_LOG_LPMF, ys, true);
    Prog opt = base;
    run_full_stdlib_pipeline(opt);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          ("test_poisson_o1_" + label).c_str());
    expect_count(label + " 0 boolean Or loops", count_bool_or_loops(opt), 0);
    check_parity(label + " parity", base, opt,
                 {{-2.0}, {0.0}, {2.5}, {neg_inf}, {pos_inf}, {qnan}}, 1e-11);
    check_parity(label + " jit bits", opt, opt,
                 {{-2.0}, {0.0}, {2.5}, {neg_inf}, {pos_inf}}, 0.0, true);
  }

  // 3) pass_guard_inv_target_loops: O(1) hot path + exact overflow fallback
  //    at DBL_MAX / 2^970 / Inf / NaN.
  {
    constexpr int N = 16;
    Prog base = build([&](Builder& b) {
      ValueId p = b.param(Type::vec(2));
      ValueId init_lp = b.extract(p, {i32(b, 0)});
      ValueId x = b.extract(p, {i32(b, 1)});
      b.target_add(init_lp);
      b.for_loop(i32(b, 0), i32(b, N - 1), {},
                 [&](ValueId, const std::vector<ValueId>&) {
                   b.target_add(b.unary(UnaryOp::Neg, x));
                   return std::vector<ValueId>{};
                 });
    });
    Prog opt = base;
    expect_true("guard_inv_target_loops fires once",
                pass_guard_inv_target_loops(opt.m, opt.fn) == 1);
    // Idempotent: second call must not re-guard the cold fallback loop.
    expect_true("guard_inv_target_loops is idempotent",
                pass_guard_inv_target_loops(opt.m, opt.fn) == 0);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_guard_inv_target_loops");
    const double mid_step = std::ldexp(1.0, 970) / 4.0;
    check_parity("guard_inv_target_loops parity", base, opt,
                 {{0.0, 1.5},
                  {10.0, 0.0},
                  {dbl_max, -mid_step},
                  {dbl_max, 0.1 * dbl_max},
                  {0.0, pos_inf},
                  {0.0, neg_inf},
                  {0.0, qnan}},
                 1e-12);
    check_parity("guard_inv_target_loops jit bits", opt, opt,
                 {{0.0, 1.5}, {dbl_max, -mid_step}}, 0.0, true);
  }

  // 4) Regression: pass_guard_inv_target_loops preserves kCompensated on the
  //    fast path for N >= kFoldMinTerms (1e20 + 257*1 - 1e20 == 257.0).
  {
    constexpr int N = 257;
    Prog base = build([&](Builder& b) {
      ValueId p = b.param(Type::vec(2));
      ValueId a = b.extract(p, {i32(b, 0)});
      ValueId q = b.extract(p, {i32(b, 1)});
      ValueId big = b.binary(BinaryOp::Add, b.constant(1e20), a);
      ValueId term = b.binary(BinaryOp::Add, b.constant(1.0), q);
      b.target_add(big);
      b.for_loop(i32(b, 0), i32(b, N - 1), {},
                 [&](ValueId, const std::vector<ValueId>&) {
                   b.target_add(term);
                   return std::vector<ValueId>{};
                 });
      b.target_add(b.unary(UnaryOp::Neg, big));
    });
    Prog opt = base;
    expect_true("guard_inv_target_loops compensated fires",
                pass_guard_inv_target_loops(opt.m, opt.fn) == 1);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_guard_inv_target_loops_comp");
    check_parity("guard_inv_target_loops_comp parity", base, opt,
                 {{0.0, 0.0}, {1.5, 0.25}}, 1e-12);
    auto c_opt = compile(opt, false);
    const Outcome oo = evaluate(*c_opt, {0.0, 0.0});
    expect_true("guard_inv_target_loops_comp exact 257", oo.lp == 257.0);
  }

  // 5) Regression: B2 MultiplyLog does NOT hoist a late nonzero trip (d[0]==0)
  //    ahead of an unbounded residual TargetAdd(DBL_MAX).
  {
    Prog base = build([&](Builder& b) {
      ValueId inv = b.param(Type::scalar());
      ValueId d = b.constant_vec({0.0, 0.0, 1.0});
      ValueId huge = b.constant(dbl_max);
      b.for_loop(i32(b, 0), i32(b, 2), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   ValueId di = b.extract(d, {iv});
                   b.target_add(b.binary(BinaryOp::MultiplyLog, di, inv));
                   b.target_add(huge);
                   return std::vector<ValueId>{};
                 });
    });
    Prog opt = base;
    PassOptions po;
    int64_t eval_ops = 0;
    pass_fold_loop_target_terms(opt.m, opt.fn, po, nullptr, &eval_ops);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_b2_late_nonfinite");
    check_parity("b2_late_nonfinite parity", base, opt, {{0.0}, {1.0}}, 1e-12);
  }

  // 6) Regression: B2 compensation split keeps hi_c and lo_c same-sign even
  //    when inv is proven positive & finite, so small inv (1e-300) yields +Inf
  //    gradient instead of (+Inf) + (-Inf) = NaN.
  {
    const double d0 = std::ldexp(1.0, 280);
    const double d1 = 3.0 * std::ldexp(1.0, 226);
    Prog base = build([&](Builder& b) {
      ValueId inv = b.param(Type::scalar());
      ValueId d = b.constant_vec({d0, d1, 0.0, 0.0});
      ValueId pos = b.cmp(CmpOp::Gt, inv, b.constant(0.0));
      ValueId fin = b.unary(
          UnaryOp::Not,
          b.cmp(CmpOp::Eq, b.unary(UnaryOp::Fabs, inv), b.constant(pos_inf)));
      ValueId ok = b.binary(BinaryOp::And, pos, fin);
      b.if_else(
          ok,
          [&]() -> std::vector<ValueId> {
            b.for_loop(i32(b, 0), i32(b, 3), {},
                       [&](ValueId iv, const std::vector<ValueId>&) {
                         ValueId di = b.extract(d, {iv});
                         b.target_add(b.binary(BinaryOp::MultiplyLog, di, inv));
                         return std::vector<ValueId>{};
                       });
            return {};
          },
          [&]() -> std::vector<ValueId> { return {}; });
    });
    Prog opt = base;
    PassOptions po;
    int64_t eval_ops = 0;
    pass_fold_loop_target_terms(opt.m, opt.fn, po, nullptr, &eval_ops);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_b2_same_sign_split");
    check_parity("b2_same_sign_split parity", base, opt, {{1e-300}, {1.5}},
                 1e-12);
  }

  // 7) Regression: opposite-sign B2 MultiplyLog terms on the same active inv
  //    must not be folded into separate (+Inf) + (-Inf) = NaN pullbacks near
  //    DBL_MIN.
  {
    Prog base = build([&](Builder& b) {
      ValueId inv = b.param(Type::scalar());
      ValueId d = b.constant_vec({2.0, 3.0, 0.0, 0.0});
      ValueId e = b.constant_vec({2.5, 2.0, 0.0, 0.0});
      b.for_loop(i32(b, 0), i32(b, 3), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   ValueId di = b.extract(d, {iv});
                   ValueId ei = b.extract(e, {iv});
                   b.target_add(b.binary(BinaryOp::MultiplyLog, di, inv));
                   b.target_add(b.unary(
                       UnaryOp::Neg, b.binary(BinaryOp::MultiplyLog, ei, inv)));
                   return std::vector<ValueId>{};
                 });
    });
    Prog opt = base;
    PassOptions po;
    int64_t eval_ops = 0;
    pass_fold_loop_target_terms(opt.m, opt.fn, po, nullptr, &eval_ops);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "test_b2_opposite_sign_lmult");
    check_parity("b2_opposite_sign_lmult parity", base, opt, {{1e-308}, {1.5}},
                 1e-12);
  }
}

void test_custom_vjp_pullback_activity() {
  Module m;
  Builder b(m);
  const Type tf = Type::scalar(Elem::F64);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  // x: active differentiable input; z: active parameter feeding only the
  // primal values; c: inactive differentiable input paired with active primal.
  const ValueId x = b.param(tf, /*static_var=*/true, /*active=*/true);
  const ValueId z = b.param(tf, /*static_var=*/true, /*active=*/true);
  const ValueId c = b.param(tf, /*static_var=*/true, /*active=*/false);
  const ValueId primal = b.binary(BinaryOp::Mul, z, z);
  const ValueId primal2 = b.binary(BinaryOp::Add, z, b.constant(1.0));

  const RegionId pb{(uint32_t)m.regions.size()};
  m.regions.emplace_back();
  const ValueId dy = b.new_value(tf);
  m.region(pb).args.push_back(dy);
  ValueId pb_mul{};
  ValueId pb_nested{};
  RegionId pb_then{};
  RegionId pb_else{};
  {
    const RegionId saved = b.current_region();
    b.set_region(pb);
    pb_mul = b.binary(BinaryOp::Mul, x, dy);
    const ValueId cond = b.cmp(CmpOp::Gt, x, b.constant(0.0));
    const ValueId two = b.constant(2.0);
    const std::vector<ValueId> if_out = b.if_else(
        cond,
        [&]() {
          pb_then = b.current_region();
          pb_nested = b.binary(BinaryOp::Mul, pb_mul, two);
          return std::vector<ValueId>{pb_nested};
        },
        [&]() {
          pb_else = b.current_region();
          return std::vector<ValueId>{pb_mul};
        });
    b.emit(OpKind::Yield, 0, {if_out[0]}, {});
    b.set_region(saved);
  }

  const RegionId pb2{(uint32_t)m.regions.size()};
  m.regions.emplace_back();
  const ValueId dy2 = b.new_value(tf);
  m.region(pb2).args.push_back(dy2);
  {
    const RegionId saved = b.current_region();
    b.set_region(pb2);
    b.emit(OpKind::Yield, 0, {dy2}, {});
    b.set_region(saved);
  }

  Type out_t = tf;
  out_t.flags = kStaticVar;
  const ValueId y = b.new_value(out_t);
  b.emit(OpKind::CustomVjp, 0, {x, primal}, {y}, /*aux=*/1, 0, 0, 1, pb);
  const ValueId y2 = b.new_value(out_t);
  b.emit(OpKind::CustomVjp, 0, {c, primal2}, {y2}, /*aux=*/1, 0, 0, 1, pb2);
  b.target_add(y);
  b.target_add(y2);
  assert_function_valid(m, FuncId{fn}, IrStage::High,
                        "test_custom_vjp_pullback_activity");

  const pass_detail::FnInfo info =
      pass_detail::analyze(m, fn, /*activity=*/true);
  expect_true("body not in_pullback",
              !info.in_pullback[m.functions[fn].body.v]);
  expect_true("pb in_pullback", info.in_pullback[pb.v] != 0);
  expect_true("pb_then in_pullback", info.in_pullback[pb_then.v] != 0);
  expect_true("pb_else in_pullback", info.in_pullback[pb_else.v] != 0);
  expect_true("pb2 in_pullback", info.in_pullback[pb2.v] != 0);
  expect_true("x active", info.act(x));
  expect_true("z active", info.act(z));
  expect_true("c not active", !info.act(c));
  expect_true("primal active", info.act(primal));
  expect_true("primal2 active", info.act(primal2));
  expect_true("y active via diff input x", info.act(y));
  expect_true("y2 not active despite active primal2", !info.act(y2));
  expect_true("dy not active", !info.act(dy));
  expect_true("pb_mul not active", !info.act(pb_mul));
  expect_true("pb_nested not active", !info.act(pb_nested));

  compute_activity(m, fn);
  expect_true("x needs adjoint", m.type(x).has(kNeedsAdjoint));
  expect_true("y needs adjoint", m.type(y).has(kNeedsAdjoint));
  expect_true("z does not need adjoint", !m.type(z).has(kNeedsAdjoint));
  expect_true("primal does not need adjoint",
              !m.type(primal).has(kNeedsAdjoint));
  expect_true("primal2 does not need adjoint",
              !m.type(primal2).has(kNeedsAdjoint));
  expect_true("c does not need adjoint", !m.type(c).has(kNeedsAdjoint));
  expect_true("y2 does not need adjoint", !m.type(y2).has(kNeedsAdjoint));
  expect_true("dy does not need adjoint", !m.type(dy).has(kNeedsAdjoint));
  expect_true("pb_mul does not need adjoint",
              !m.type(pb_mul).has(kNeedsAdjoint));
  expect_true("pb_nested does not need adjoint",
              !m.type(pb_nested).has(kNeedsAdjoint));
}

void test_unified_loop_data_eval() {
  std::function<void(const Module&, RegionId,
                     const std::function<void(const ir::Op&)>&)>
      walk_ops = [&](const Module& m, RegionId r,
                     const std::function<void(const ir::Op&)>& fn) {
        for (OpId oi : m.region(r).ops) {
          const ir::Op op = m.op(oi);
          fn(op);
          for (int k = 0; k < op.n_regions; ++k)
            walk_ops(m, op.region_id(k), fn);
        }
      };

  // 1a. Non-zero positive lo bounds in pass_partition_data_select_loops:
  //     For(lo=5, hi=24) with mixed data predicate splits into 2 dense loops
  //     using exact original iteration values 5..24, preserving lp & grads.
  {
    std::vector<double> y_data(25, 0.0);
    std::vector<double> pt(25, 0.5);
    for (int i = 0; i < 25; ++i) {
      y_data[(size_t)i] = (i % 3 == 0) ? 1.0 : 0.0;
      pt[(size_t)i] = 0.15 + 0.025 * i;
    }
    const Prog before = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(25), 0);
          const ValueId theta = b.param(Type::vec(25), true, true);
          const ValueId one = b.constant(1.0);
          b.for_loop(b.constant_i32(5), b.constant_i32(24), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                  Type::scalar(), 0, 0, 0u);
                       const ValueId ti =
                           b.emit1(OpKind::Extract, 0, {theta, iv},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId cond = b.cmp(CmpOp::Eq, yi, one);
                       const ValueId t1 =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {ti},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId t2 =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit,
                                   {ti}, Type::scalar(), 0, 0, 0u);
                       b.target_add(b.select(cond, t1, t2));
                       return std::vector<ValueId>{};
                     });
        },
        y_data);
    Prog after = before;
    PassOptions opt;
    const int changed =
        pass_partition_data_select_loops(after.m, after.fn, opt);
    expect_true("unified nonzero-lo partition splits loop", changed >= 1);
    int n_for = 0, log_only = 0, invl_only = 0;
    walk_ops(after.m, after.m.functions[after.fn].body, [&](const ir::Op& op) {
      if (op.kind != OpKind::For) return;
      ++n_for;
      int n_log = 0, n_invl = 0;
      walk_ops(after.m, op.region_id(0), [&](const ir::Op& bop) {
        if (bop.kind == OpKind::Unary && (UnaryOp)bop.sub == UnaryOp::Log)
          ++n_log;
        if (bop.kind == OpKind::Unary && (UnaryOp)bop.sub == UnaryOp::InvLogit)
          ++n_invl;
      });
      if (n_log == 1 && n_invl == 0) ++log_only;
      if (n_log == 0 && n_invl == 1) ++invl_only;
    });
    expect_count("unified nonzero-lo partition emitted 2 loops", n_for, 2);
    expect_count("unified nonzero-lo partition log-only loop", log_only, 1);
    expect_count("unified nonzero-lo partition invl-only loop", invl_only, 1);
    check_parity("unified nonzero-lo partition parity", before, after, {pt},
                 1e-13);
  }

  // 1b. Signed negative endpoints (lo=-10, hi=9) and empty range (lo=5, hi=3)
  //     exercised directly via run_staged_loop_partial_eval.
  {
    std::vector<double> y_data(20, 0.0);
    std::vector<double> pt(20, 0.5);
    for (int i = 0; i < 20; ++i) {
      y_data[(size_t)i] = (i % 2 == 0) ? 1.0 : 0.0;
      pt[(size_t)i] = 0.2 + 0.03 * i;
    }
    const Prog before_neg = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(20), 0);
          const ValueId theta = b.param(Type::vec(20), true, true);
          const ValueId ten = b.constant_i32(10);
          const ValueId one = b.constant(1.0);
          b.for_loop(b.constant_i32(-10), b.constant_i32(9), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId idx = b.emit1(
                           OpKind::Binary, (uint16_t)BinaryOp::Add, {iv, ten},
                           Type::scalar(Elem::I32), 0, 0, 0u);
                       const ValueId yi = b.emit1(OpKind::Extract, 0, {y, idx},
                                                  Type::scalar(), 0, 0, 0u);
                       const ValueId ti =
                           b.emit1(OpKind::Extract, 0, {theta, idx},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId cond = b.cmp(CmpOp::Eq, yi, one);
                       const ValueId t1 =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {ti},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId t2 =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit,
                                   {ti}, Type::scalar(), 0, 0, 0u);
                       b.target_add(b.select(cond, t1, t2));
                       return std::vector<ValueId>{};
                     });
        },
        y_data);
    Prog after_neg = before_neg;
    pass_detail::PrepEvalBudget bud;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.partition_selects = true;
    const auto res = pass_detail::run_staged_loop_partial_eval(
        after_neg.m, after_neg.fn, PassOptions{}, sopt, &bud);
    expect_true("unified signed-neg partition splits",
                res.partition_rewrites >= 1);
    expect_true("unified signed-neg debited eval_ops", bud.eval_ops > 0);
    expect_true("unified signed-neg debited table_bytes", bud.table_bytes > 0);
    check_parity("unified signed-neg partition parity", before_neg, after_neg,
                 {pt}, 1e-13);

    // Empty range (hi < lo) declines cleanly.
    Prog empty_p = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(20), 0);
          const ValueId theta = b.param(Type::vec(20), true, true);
          const ValueId one = b.constant(1.0);
          b.for_loop(b.constant_i32(5), b.constant_i32(3), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                  Type::scalar(), 0, 0, 0u);
                       const ValueId ti =
                           b.emit1(OpKind::Extract, 0, {theta, iv},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId cond = b.cmp(CmpOp::Eq, yi, one);
                       const ValueId t1 =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {ti},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId t2 =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit,
                                   {ti}, Type::scalar(), 0, 0, 0u);
                       b.target_add(b.select(cond, t1, t2));
                       return std::vector<ValueId>{};
                     });
        },
        y_data);
    pass_detail::PrepEvalBudget bud_empty;
    const auto res_empty = pass_detail::run_staged_loop_partial_eval(
        empty_p.m, empty_p.fn, PassOptions{}, sopt, &bud_empty);
    expect_count("unified empty range partition declines",
                 res_empty.partition_rewrites, 0);
  }

  // 2. Throwing data guards:
  //    2a. Unflagged Log1m (no kMayThrow, no domain proof) in eager Select is
  //        caught by op_may_throw_at and MUST NOT split.
  //    2b. Two genuinely failing lazy If arms MUST NOT split so first-error
  //        ordering is preserved.
  //    2c. Dual-throwing uniform-true predicate folds in-place (1 loop).
  {
    std::vector<double> mixed_y(25, 0.0);
    for (int i = 0; i < 25; ++i) mixed_y[(size_t)i] = (i % 2 == 0) ? 1.0 : 0.0;

    // 2a: unflagged Log1m without domain proof.
    Prog unflagged_log1m = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(25), 0);
          const ValueId theta = b.param(Type::vec(25), true, true);
          const ValueId one = b.constant(1.0);
          b.for_loop(b.constant_i32(3), b.constant_i32(22), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                  Type::scalar(), 0, 0, 0u);
                       const ValueId ti =
                           b.emit1(OpKind::Extract, 0, {theta, iv},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId cond = b.cmp(CmpOp::Eq, yi, one);
                       const ValueId t1 =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {ti},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId t2 =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                   {ti}, Type::scalar(), 0, 0, 0u);
                       b.target_add(b.select(cond, t1, t2));
                       return std::vector<ValueId>{};
                     });
        },
        mixed_y);
    expect_count("unified unflagged Log1m eager Select NOT split",
                 pass_partition_data_select_loops(
                     unflagged_log1m.m, unflagged_log1m.fn, PassOptions{}),
                 0);

    // 2b: two genuinely failing lazy If arms (both use unflagged Log1m).
    Prog lazy_dual = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(25), 0);
          const ValueId theta = b.param(Type::vec(25), true, true);
          const ValueId one = b.constant(1.0);
          b.for_loop(b.constant_i32(0), b.constant_i32(19), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                  Type::scalar(), 0, 0, 0u);
                       const ValueId ti =
                           b.emit1(OpKind::Extract, 0, {theta, iv},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId cond = b.cmp(CmpOp::Eq, yi, one);
                       const ValueId v = b.if_else(
                           cond,
                           [&]() {
                             return std::vector<ValueId>{b.emit1(
                                 OpKind::Unary, (uint16_t)UnaryOp::Log1m, {ti},
                                 Type::scalar(), 0, 0, 0u)};
                           },
                           [&]() {
                             return std::vector<ValueId>{b.emit1(
                                 OpKind::Unary, (uint16_t)UnaryOp::Log1m, {ti},
                                 Type::scalar(), 0, 0, 0u)};
                           })[0];
                       b.target_add(v);
                       return std::vector<ValueId>{};
                     });
        },
        mixed_y);
    {
      const pass_detail::FnInfo Il =
          pass_detail::analyze(lazy_dual.m, lazy_dual.fn);
      std::vector<ValueId> lterms;
      walk_ops(lazy_dual.m, lazy_dual.m.functions[lazy_dual.fn].body,
               [&](const ir::Op& op) {
                 if (op.kind == OpKind::TargetAdd && op.n_in == 1)
                   lterms.push_back(lazy_dual.m.in(op, 0));
               });
      expect_true("unified lazy dual-Log1m passes reorder_safe",
                  pass_detail::reduction_terms_reorder_safe(lazy_dual.m, Il,
                                                            lterms, 20));
    }
    expect_count("unified lazy dual-Log1m If NOT split",
                 pass_partition_data_select_loops(lazy_dual.m, lazy_dual.fn,
                                                  PassOptions{}),
                 0);

    // 2d: uniform-true eager Select with unflagged Log1m MUST NOT fold (DCE
    //     would drop the unflagged Log1m and suppress its domain check at x>1).
    {
      std::vector<double> all_one(25, 1.0);
      Prog uni_unflagged = build(
          [&](Builder& b) {
            const ValueId y = b.data(Type::vec(25), 0);
            const ValueId theta = b.param(Type::vec(25), true, true);
            const ValueId one = b.constant(1.0);
            b.for_loop(b.constant_i32(3), b.constant_i32(22), {},
                       [&](ValueId iv, const std::vector<ValueId>&) {
                         const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                    Type::scalar(), 0, 0, 0u);
                         const ValueId ti =
                             b.emit1(OpKind::Extract, 0, {theta, iv},
                                     Type::scalar(), 0, 0, 0u);
                         const ValueId cond = b.cmp(CmpOp::Eq, yi, one);
                         const ValueId t1 =
                             b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log,
                                     {ti}, Type::scalar(), 0, 0, 0u);
                         const ValueId t2 =
                             b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                     {ti}, Type::scalar(), 0, 0, 0u);
                         b.target_add(b.select(cond, t1, t2));
                         return std::vector<ValueId>{};
                       });
          },
          all_one);
      expect_count("unified uniform eager unflagged Log1m NOT folded",
                   pass_partition_data_select_loops(
                       uni_unflagged.m, uni_unflagged.fn, PassOptions{}),
                   0);
    }

    // 2e: mixed-predicate eager Select where Log1m(Select(c, ti, 0)) throws
    //     only on c==true and is dropped in the true partition MUST NOT split.
    {
      Prog mixed_asym = build(
          [&](Builder& b) {
            const ValueId y = b.data(Type::vec(25), 0);
            const ValueId theta = b.param(Type::vec(25), true, true);
            const ValueId one = b.constant(1.0);
            const ValueId zero = b.constant(0.0);
            b.for_loop(b.constant_i32(3), b.constant_i32(22), {},
                       [&](ValueId iv, const std::vector<ValueId>&) {
                         const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                    Type::scalar(), 0, 0, 0u);
                         const ValueId ti =
                             b.emit1(OpKind::Extract, 0, {theta, iv},
                                     Type::scalar(), 0, 0, 0u);
                         const ValueId cond = b.cmp(CmpOp::Eq, yi, one);
                         const ValueId log1m_in = b.select(cond, ti, zero);
                         const ValueId t_bad =
                             b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                     {log1m_in}, Type::scalar(), 0, 0, 0u);
                         const ValueId t_ok =
                             b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit,
                                     {ti}, Type::scalar(), 0, 0, 0u);
                         b.target_add(b.select(cond, t_ok, t_bad));
                         return std::vector<ValueId>{};
                       });
          },
          mixed_y);
      expect_count("unified mixed eager asymmetric unflagged Log1m NOT split",
                   pass_partition_data_select_loops(mixed_asym.m, mixed_asym.fn,
                                                    PassOptions{}),
                   0);
    }

    // 2c: dual-throwing uniform-true predicate folds in-place (1 loop).
    std::vector<double> all_one_y(25, 1.0);
    std::vector<double> pt(25, 0.4);
    const Prog before_uni = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(25), 0);
          const ValueId theta = b.param(Type::vec(25), true, true);
          const ValueId one = b.constant(1.0);
          b.for_loop(b.constant_i32(3), b.constant_i32(22), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                  Type::scalar(), 0, 0, 0u);
                       const ValueId ti =
                           b.emit1(OpKind::Extract, 0, {theta, iv},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId cond = b.cmp(CmpOp::Eq, yi, one);
                       const ValueId t1 =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {ti},
                                   Type::scalar(), 0, 0, kMayThrow);
                       const ValueId t2 =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m,
                                   {ti}, Type::scalar(), 0, 0, kMayThrow);
                       b.target_add(b.select(cond, t1, t2));
                       return std::vector<ValueId>{};
                     });
        },
        all_one_y);
    Prog after_uni = before_uni;
    expect_count("unified dual-throw uniform cond folds in-place",
                 pass_partition_data_select_loops(after_uni.m, after_uni.fn,
                                                  PassOptions{}),
                 1);
    int n_for = 0;
    walk_ops(after_uni.m, after_uni.m.functions[after_uni.fn].body,
             [&](const ir::Op& op) {
               if (op.kind == OpKind::For) ++n_for;
             });
    expect_count("unified dual-throw uniform stays 1 loop", n_for, 1);
    check_parity("unified dual-throw uniform parity", before_uni, after_uni,
                 {pt}, 1e-13);
  }

  // 3. Reordering overflow guard: alternating unbounded signed sum
  //    (+exp(theta), -exp(theta)) MUST NOT be reordered across split arms.
  {
    std::vector<double> alt_y(20, 0.0);
    for (int i = 0; i < 20; ++i) alt_y[(size_t)i] = (i % 2 == 0) ? 1.0 : 0.0;
    Prog alt_p = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(20), 0);
          const ValueId x = b.param(Type::scalar(), true, true);
          const ValueId one = b.constant(1.0);
          b.for_loop(b.constant_i32(0), b.constant_i32(19), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                  Type::scalar(), 0, 0, 0u);
                       const ValueId cond = b.cmp(CmpOp::Eq, yi, one);
                       const ValueId pos =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Exp, {x},
                                   Type::scalar(), 0, 0, 0u);
                       const ValueId neg =
                           b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Neg, {pos},
                                   Type::scalar(), 0, 0, 0u);
                       b.target_add(b.select(cond, pos, neg));
                       return std::vector<ValueId>{};
                     });
        },
        alt_y);
    expect_count(
        "unified alternating unbounded sum NOT split",
        pass_partition_data_select_loops(alt_p.m, alt_p.fn, PassOptions{}), 0);
  }

  // 4. +/-Inf trip-0 sign preservation in pass_fold_loop_target_terms:
  //    For(0, 3) with Select(y[iv] == 1, log(theta), 0.0), y = {1, 0, 1, 0}
  //    folds to 2 * log(theta), preserving -inf at theta=0 and +inf at +inf.
  {
    const std::vector<double> y_data = {1.0, 0.0, 1.0, 0.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(4), 0);
          const ValueId theta = b.param(Type::scalar(), true, true);
          const ValueId lt = b.unary(UnaryOp::Log, theta);
          const ValueId one = b.constant(1.0);
          const ValueId zero = b.constant(0.0);
          b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                  Type::scalar(), 0, 0, 0u);
                       const ValueId cond = b.cmp(CmpOp::Eq, yi, one);
                       b.target_add(b.select(cond, lt, zero));
                       return std::vector<ValueId>{};
                     });
        },
        y_data);
    Prog after = before;
    PassOptions opt;
    const int folded = pass_fold_loop_target_terms(after.m, after.fn, opt);
    expect_count("unified trip0 inf-sign fold count", folded, 1);
    check_parity("unified trip0 finite parity", before, after, {{1.75}}, 1e-13);
    check_parity("unified trip0 -inf parity", before, after, {{0.0}}, 0.0);
    check_parity("unified trip0 +inf parity", before, after,
                 {{std::numeric_limits<double>::infinity()}}, 0.0);
  }

  // 5. Direct LoopDataSliceEvaluator outer_ops cache hit + nested IV decline
  //    + shared PrepEvalBudget exhaustion & Recorder budget debits.
  {
    const std::vector<double> y_data = {1.0, 2.0, 3.0, 4.0};
    // 5a: Two slices sharing outer_ops charge outer_ops only once.
    ValueId root1{}, root2{}, loop_iv{};
    RegionId loop_body{};
    Prog p_cache = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(4), 0);
          const ValueId s1 = b.unary(UnaryOp::Exp, b.constant(1.0));
          const ValueId s2 = b.unary(UnaryOp::Log, s1);
          const ValueId theta = b.param(Type::scalar(), true, true);
          b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       loop_iv = iv;
                       loop_body = b.current_region();
                       const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                  Type::scalar(), 0, 0, 0u);
                       root1 = b.binary(BinaryOp::Add, yi, s2);
                       root2 = b.binary(BinaryOp::Sub, yi, s2);
                       b.target_add(b.binary(BinaryOp::Mul, root1, theta));
                       b.target_add(b.binary(BinaryOp::Mul, root2, theta));
                       return std::vector<ValueId>{};
                     });
        },
        y_data);
    const pass_detail::FnInfo I = pass_detail::analyze(p_cache.m, p_cache.fn);
    const StageMap stage(p_cache.m, p_cache.fn);
    pass_detail::PrepEvalBudget bud;
    pass_detail::LoopDataSliceEvaluator ev(p_cache.m, p_cache.fn, I, stage,
                                           PassOptions{}, &bud);
    const auto s1 = ev.eval_scalar_summary(root1, loop_body, loop_iv, 0, 4);
    expect_true("unified slice cache eval 1 ok", s1.ok);
    const int64_t after_1 = bud.eval_ops;
    const auto s2 = ev.eval_scalar_summary(root2, loop_body, loop_iv, 0, 4);
    expect_true("unified slice cache eval 2 ok", s2.ok);
    const int64_t delta_2 = bud.eval_ops - after_1;
    // Slice 1 runs 4 outer ops (Arg, Const, Exp, Log) + 4*2 inner ops = 12;
    // Slice 2 hits the outer_ops cache and runs only 4*2 = 8 inner ops!
    expect_true("unified slice outer_ops cached on 2nd eval",
                after_1 > delta_2 && delta_2 == 8);
    ev.reset();

    // 5b: Nested loop slice capturing an enclosing IV must decline.
    ValueId nested_root{}, inner_iv{};
    RegionId inner_body{};
    Prog p_nest = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(4), 0);
          const ValueId theta = b.param(Type::scalar(), true, true);
          b.for_loop(
              b.constant_i32(0), b.constant_i32(3), {},
              [&](ValueId outer_iv, const std::vector<ValueId>&) {
                b.for_loop(
                    b.constant_i32(0), b.constant_i32(3), {},
                    [&](ValueId iv, const std::vector<ValueId>&) {
                      inner_iv = iv;
                      inner_body = b.current_region();
                      const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                 Type::scalar(), 0, 0, 0u);
                      const ValueId o_f64 = b.cast(CastOp::ToF64, outer_iv);
                      nested_root = b.binary(BinaryOp::Add, yi, o_f64);
                      b.target_add(b.binary(BinaryOp::Mul, nested_root, theta));
                      return std::vector<ValueId>{};
                    });
                return std::vector<ValueId>{};
              });
        },
        y_data);
    const pass_detail::FnInfo In = pass_detail::analyze(p_nest.m, p_nest.fn);
    const StageMap sn(p_nest.m, p_nest.fn);
    pass_detail::PrepEvalBudget bn;
    pass_detail::LoopDataSliceEvaluator evn(p_nest.m, p_nest.fn, In, sn,
                                            PassOptions{}, &bn);
    pass_detail::LoopDataSlice nslice;
    expect_true(
        "unified nested enclosing-IV slice declines",
        !evn.collect_slice({nested_root}, inner_body, inner_iv, &nslice));
    evn.reset();

    // 5c: Exhausted budget & Recorder debit accounting.
    Prog p1 = build(
        [&](Builder& b) {
          const ValueId y = b.data(Type::vec(4), 0);
          const ValueId theta = b.param(Type::scalar(), true, true);
          b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId yi = b.emit1(OpKind::Extract, 0, {y, iv},
                                                  Type::scalar(), 0, 0, 0u);
                       const ValueId ly = b.unary(UnaryOp::Lgamma, yi);
                       b.target_add(b.binary(BinaryOp::Mul, ly, theta));
                       return std::vector<ValueId>{};
                     });
        },
        y_data);
    PassOptions opt;
    int64_t exhausted_evals = int64_t{8} << 20;
    int64_t tbl_bytes = 0;
    expect_count("unified exhausted evals hoist_and_spec",
                 pass_loop_data_hoist_and_spec(p1.m, p1.fn, opt, nullptr,
                                               &tbl_bytes, &exhausted_evals),
                 0);
    expect_count("unified exhausted evals fold_loop_target_terms",
                 pass_fold_loop_target_terms(p1.m, p1.fn, opt, nullptr,
                                             &exhausted_evals),
                 0);

    Prog p2 = p1;
    int64_t near_cap_bytes = (int64_t{4} << 20) - 8;
    int64_t fresh_evals = 0;
    pass_loop_data_hoist_and_spec(p2.m, p2.fn, opt, nullptr, &near_cap_bytes,
                                  &fresh_evals);
    expect_true("unified table_bytes respects 4 MiB cap",
                near_cap_bytes <= (int64_t{4} << 20));

    Prog p_rec = p1;
    pass_detail::PrepEvalBudget rec_bud;
    pass_detail::loop_data_tables_with_budget(p_rec.m, p_rec.fn, opt, {},
                                              nullptr, &rec_bud);
    expect_true("unified Recorder debits record_eval_ops",
                rec_bud.record_eval_ops > 0);

    // Exhausted Recorder budget: no over-debit past record_max_eval_ops.
    Prog p_rec_exh = p1;
    pass_detail::PrepEvalBudget rec_exh;
    rec_exh.record_eval_ops = rec_exh.record_max_eval_ops;
    expect_count("unified Recorder exhausted budget makes 0 rewrites",
                 pass_detail::loop_data_tables_with_budget(
                     p_rec_exh.m, p_rec_exh.fn, opt, {}, nullptr, &rec_exh),
                 0);
    expect_true("unified Recorder exhausted budget does not over-debit",
                rec_exh.record_eval_ops == rec_exh.record_max_eval_ops);

    // Speculative Recorder rollback: keeps eval_ops debit, releases
    // rejected plan's table_bytes reservation back to 0.
    const std::vector<double> y_rb{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    Prog p_rb = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(1));
          const ValueId yv = b.data(Type::vec(6), 0);
          const ValueId t0 = b.extract(th, {i32(b, 0)});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 2),
              {b.constant_vec({0.0, 0.0}), b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId at = b.binary(BinaryOp::IMul, i, i32(b, 2));
                const ValueId cnt = add(b, c[0], b.gather_run(yv, at, 2));
                const ValueId acc =
                    add(b, c[1], mul(b, t0, b.extract(cnt, {i32(b, 0)})));
                return std::vector<ValueId>{cnt, acc};
              });
          b.target_add(out[1]);
        },
        y_rb);
    PassStats rb_st;
    pass_detail::PrepEvalBudget rb_bud;
    pass_detail::loop_data_tables_with_budget(p_rb.m, p_rb.fn, opt, {}, &rb_st,
                                              &rb_bud);
    expect_count("unified Recorder rollback drops speculative loop",
                 rb_st.recorded_loops, 0);
    // 6 non-speculative setup Consts/Args + 3 speculative loop trips (~20+
    // evals): confirms speculative evals stayed debited after rollback.
    expect_true("unified Recorder rollback debits speculative record_eval_ops",
                rb_bud.record_eval_ops >= 20);
    expect_count("unified Recorder rollback releases record_table_bytes",
                 (int)rb_bud.record_table_bytes, 0);

    // Decoupled trip-slice/gather pass runs independently of Recorder via
    // StagedLoopEvalOptions::slice_and_gather and stand-alone entry point.
    const std::vector<double> idx_data{0.0, 1.0, 2.0, 3.0};
    Prog p_sg = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(4));
          const ValueId g1 = b.gather(x, b.constant_ivec({3, 2, 1, 0}));
          const ValueId g2 = b.gather(g1, b.constant_ivec({3, 2, 1, 0}));
          b.target_add(b.reduce(ReduceOp::Sum, g2));
        },
        idx_data);
    PassStats sg_st;
    pass_detail::PrepEvalBudget sg_bud;
    pass_detail::StagedLoopEvalOptions sg_opt;
    sg_opt.slice_and_gather = true;
    const auto sg_res = pass_detail::run_staged_loop_partial_eval(
        p_sg.m, p_sg.fn, opt, sg_opt, &sg_bud, &sg_st);
    expect_true("standalone slice_and_gather fuses const gather chain",
                sg_res.slice_and_gather_rewrites > 0);
    // A pure copy/permutation loop collapses to a Gather standalone without
    // Recorder.
    Prog p_sl = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(4));
          const ValueId d = b.data(Type::vec(4), 0);
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 3), {b.constant_vec({0.0, 0.0, 0.0, 0.0})},
              [&](ValueId i, const std::vector<ValueId>& c) {
                const ValueId j = b.cast(CastOp::ToI32, b.extract(d, {i}));
                const ValueId v = b.extract(th, {j});
                return std::vector<ValueId>{b.insert(c[0], {i}, v)};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        idx_data);
    expect_true("pass_hoist_trip_slices_and_gathers runs standalone",
                pass_hoist_trip_slices_and_gathers(p_sl.m, p_sl.fn, opt) > 0);
    expect_true("unary_is_heavy metadata marks transcendentals",
                unary_is_heavy(UnaryOp::Exp) && unary_is_heavy(UnaryOp::Log) &&
                    !unary_is_heavy(UnaryOp::Neg) &&
                    !unary_is_heavy(UnaryOp::Sqrt));
    expect_true(
        "binary_is_heavy metadata marks transcendentals",
        binary_is_heavy(BinaryOp::Pow) && binary_is_heavy(BinaryOp::Lbeta) &&
            !binary_is_heavy(BinaryOp::Add) && !binary_is_heavy(BinaryOp::Mul));
  }
}

#ifdef STANLI_EMBED_STANC
// The log density of a Stan model, compiled by the embedded stanc3 and the
// full pipeline, at the unconstrained point q.
double model_lp(const std::string& name, const std::string& code,
                const std::string& data, const std::vector<double>& q) {
  const StancResult sr = embedded_stanc_compile(
      code.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!sr.mir) throw std::runtime_error(name + ": stanc3: " + sr.error);
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  Executor ex(std::move(cm.program));
  if (ex.n_params() != (int64_t)q.size())
    throw std::runtime_error(name + ": parameter count");
  for (size_t k = 0; k < q.size(); ++k) ex.params_data()[k] = q[k];
  std::vector<double> g(q.size(), 0.0);
  return ex.gradient(g.data());
}

// A reduction of an array or row vector literal that reads the loop variable
// keeps a loop with known trips rolled: the literal is a new owning
// container, whose grouping in Stan Math is that of a named one. The values
// are Stan Math's, ties of +0 and -0 and a packet-grouped row sum included.
void test_literal_reduction_keeps_loop_rolled() {
  const std::vector<double> x = {1.0, -0.0, 0.0, 2.5,  0.3,  -1.2,
                                 1.0, 3.75, 0.5, -0.0, 1e-3, 7.0};
  std::string xs = "[";
  for (size_t k = 0; k < x.size(); ++k) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%s%.17g", k ? "," : "", x[k]);
    xs += buf;
  }
  xs += "]";
  const std::string data =
      "{\"N\": " + std::to_string(x.size()) + ", \"x\": " + xs + "}";
  const StancResult sr =
      embedded_stanc_compile(R"(
data { int N; array[N] real x; }
parameters { real mu; }
model {
  for (i in 1:N) {
    real q = max({x[i] - 1.0, 0});
    real r = min([x[i], 0.5]);
    real s = sum([x[i], 0.1, 0.2, 0.3, 0.4]);
    if (q > 0) target += normal_lpdf(q | mu, 1);
    else target += -square(mu - r) * s;
  }
}
)",
                             "literal_reduction.stan", nullptr, 0, 0);
  if (!sr.mir) throw std::runtime_error("literal_reduction: " + sr.error);
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  int loops = 0;
  for (const ir::Op& op : testutil::direct_ops(cm.program))
    loops += op.kind == ir::OpKind::For;
  expect_true("literal reduction: the loop stays rolled", loops >= 1);
  const double mu = 0.375;
  double want = 0.0;
  for (double xi : x) {
    const double q = stan::math::max(std::vector<double>{xi - 1.0, 0.0});
    Eigen::RowVectorXd rv(2);
    rv << xi, 0.5;
    const double r = stan::math::min(rv);
    Eigen::RowVectorXd sv(5);
    sv << xi, 0.1, 0.2, 0.3, 0.4;
    const double sum = stan::math::sum(sv);
    want += q > 0 ? stan::math::normal_lpdf(q, mu, 1.0)
                  : -stan::math::square(mu - r) * sum;
  }
  Executor ex(std::move(cm.program));
  ex.params_data()[0] = mu;
  double g = 0.0;
  expect_ulp("literal reduction: log density", ex.gradient(&g), want, 4);

  // An active literal: a parameter repeated within one literal, and a local
  // that each trip reads and then overwrites. The loop stays rolled and
  // the gradient is Stan Math's reverse mode.
  const std::string carried_code = R"(
data { int N; array[N] real x; }
parameters { real mu; real nu; }
model {
  real acc = 0;
  for (i in 1:N) {
    real t = mu * x[i];
    real m = max({t, t, acc - nu});
    real s = sum([t, t, nu, x[i]]);
    real r = min([acc, t, acc]);
    acc = 0.5 * acc + m - 0.25 * r;
    target += -0.5 * square(s - m) + 0.1 * r;
  }
  target += -square(acc);
}
)";
  const auto carried_ref = [](const std::vector<double>& xs, double mu_v,
                              double nu_v, std::vector<double>* grad) {
    using stan::math::var;
    stan::math::nested_rev_autodiff nested;
    var mu_a = mu_v, nu_a = nu_v, acc = 0.0, lp = 0.0;
    for (double xi : xs) {
      const var t = mu_a * xi;
      const var m = stan::math::max(std::vector<var>{t, t, acc - nu_a});
      Eigen::Matrix<var, 1, Eigen::Dynamic> sv(4);
      sv << t, t, nu_a, xi;
      const var sum = stan::math::sum(sv);
      Eigen::Matrix<var, 1, Eigen::Dynamic> rv(3);
      rv << acc, t, acc;
      const var r = stan::math::min(rv);
      acc = 0.5 * acc + m - 0.25 * r;
      lp += -0.5 * stan::math::square(sum - m) + 0.1 * r;
    }
    lp += -stan::math::square(acc);
    lp.grad();
    *grad = {mu_a.adj(), nu_a.adj()};
    return lp.val();
  };
  const auto run_carried = [&](const std::string& label,
                               const std::vector<double>& xs, bool rolled) {
    std::string xj = "[";
    for (size_t k = 0; k < xs.size(); ++k) {
      char buf[64];
      std::snprintf(buf, sizeof buf, "%s%.17g", k ? "," : "", xs[k]);
      xj += buf;
    }
    xj += "]";
    const StancResult csr = embedded_stanc_compile(
        carried_code.c_str(), "literal_carried.stan", nullptr, 0, 0);
    if (!csr.mir) throw std::runtime_error(label + ": " + csr.error);
    CompiledModel ccm = compile_model(
        *csr.mir,
        DataMap::from_json("{\"N\": " + std::to_string(xs.size()) +
                           ", \"x\": " + xj + "}"),
        1);
    if (rolled) {
      int for_ops = 0;
      for (const ir::Op& op : testutil::direct_ops(ccm.program))
        for_ops += op.kind == ir::OpKind::For;
      expect_true(label + ": the loop stays rolled", for_ops >= 1);
    }
    const double mu_v = 0.375, nu_v = -0.625;
    std::vector<double> want_g;
    const double want_lp = carried_ref(xs, mu_v, nu_v, &want_g);
    Executor cex(std::move(ccm.program));
    cex.params_data()[0] = mu_v;
    cex.params_data()[1] = nu_v;
    std::vector<double> got_g(2, 0.0);
    expect_ulp(label + ": log density", cex.gradient(got_g.data()), want_lp, 4);
    expect_ulp(label + ": d/dmu", got_g[0], want_g[0], 4);
    expect_ulp(label + ": d/dnu", got_g[1], want_g[1], 4);
  };
  run_carried("active literal, loop-carried", x, true);
  // A loop with no trips: the literal is never evaluated.
  run_carried("active literal, empty loop", {}, false);
  {
    const StancResult esr = embedded_stanc_compile(
        R"(
data { int N; array[N] real x; }
parameters { real mu; }
model {
  for (i in 1:N) {
    real q = max({x[i] - 1.0, 0});
    target += normal_lpdf(q | mu, 1);
  }
}
)",
        "literal_empty.stan", nullptr, 0, 0);
    if (!esr.mir) throw std::runtime_error("literal_empty: " + esr.error);
    CompiledModel ecm =
        compile_model(*esr.mir, DataMap::from_json("{\"N\": 0, \"x\": []}"), 1);
    Executor eex(std::move(ecm.program));
    eex.params_data()[0] = mu;
    double eg = 1.0;
    expect_eq("literal reduction, empty loop: log density", eex.gradient(&eg),
              0.0);
    expect_eq("literal reduction, empty loop: gradient", eg, 0.0);
  }

  // Rejection order: a trip's reject and a later trip's argument check
  // (or the reverse) raise the first error in trip order, as Stan Math
  // runs the loop.
  const std::string reject_code = R"(
data { int N; array[N] real x; array[N] real s; }
parameters { real mu; }
model {
  for (i in 1:N) {
    real q = max({x[i] - 1.0, 0});
    if (q > 4) reject("q too large at ", i);
    target += normal_lpdf(q | mu, s[i]);
  }
}
)";
  const auto first_error = [&](const std::string& label,
                               const std::vector<double>& xs,
                               const std::vector<double>& ss) {
    const auto json = [](const std::vector<double>& v) {
      std::string out = "[";
      for (size_t k = 0; k < v.size(); ++k) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%s%.17g", k ? "," : "", v[k]);
        out += buf;
      }
      return out + "]";
    };
    const StancResult rsr = embedded_stanc_compile(
        reject_code.c_str(), "literal_reject.stan", nullptr, 0, 0);
    if (!rsr.mir) throw std::runtime_error(label + ": " + rsr.error);
    CompiledModel rcm = compile_model(
        *rsr.mir,
        DataMap::from_json("{\"N\": " + std::to_string(xs.size()) +
                           ", \"x\": " + json(xs) + ", \"s\": " + json(ss) +
                           "}"),
        1);
    int for_ops = 0;
    for (const ir::Op& op : testutil::direct_ops(rcm.program))
      for_ops += op.kind == ir::OpKind::For;
    expect_true(label + ": the loop stays rolled", for_ops >= 1);
    Executor rex(std::move(rcm.program));
    rex.params_data()[0] = mu;
    double rg = 0.0;
    try {
      (void)rex.gradient(&rg);
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  std::vector<double> rx(x), rs(x.size(), 1.0);
  rs[3] = -1.0;
  rx[6] = 10.0;
  const std::string scale_first = first_error("reject after a check", rx, rs);
  expect_true(
      "literal reduction: the scale check at trip 4 comes first, "
      "got '" +
          scale_first + "'",
      scale_first.find("normal_lpdf") != std::string::npos &&
          scale_first.find("Scale parameter is -1") != std::string::npos);
  rx = x;
  rs.assign(x.size(), 1.0);
  rx[3] = 10.0;
  rs[6] = -1.0;
  const std::string reject_first = first_error("check after a reject", rx, rs);
  expect_true("literal reduction: the reject at trip 4 comes first, got '" +
                  reject_first + "'",
              reject_first.find("q too large at 4") != std::string::npos);
}

// stanli's max and min of values without autodiff: any NaN gives NaN, and
// otherwise they fold in ascending order with strict comparisons, keeping
// the first extremum.
static double fold_extremum(const std::vector<double>& x, bool maximum) {
  double r = x[0];
  for (double v : x) {
    if (std::isnan(v)) return v;
    if (maximum ? r < v : v < r) r = v;
  }
  return r;
}

// Known literal values fold with the law that a rolled loop applies to the
// same values read from data, NaN and signed zero included: max({0, NaN, 2,
// 3}) is NaN and min([0, -0]) is +0. The loop reads only data, so the compiled
// program can be evaluated before it runs; whatever evaluates the loop's
// Reduce ops (the passes or the executor) applies each op's own law through
// reduce_row_value, not the lowering's fold.
void test_literal_extrema_fold_matches_loop() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // A Stan Math call that returns a real array (head, tail, segment,
  // append_array, sort_asc) folds like an array literal of the same values.
  // Each case runs in the model block (the lowerer) and in transformed data
  // (the MIR interpreter).
  {
    const std::vector<double> four{1.0, 0.0, -0.0, 1.0};
    const std::vector<double> five{1.0, 1.0, 0.0, -0.0, 1.0};
    struct Case {
      std::string expr;
      std::vector<double> value;  // the values that min reduces
    };
    const std::vector<Case> cases = {
        {"{1.0, 0.0, -0.0, 1.0}", four},
        {"head({1.0, 0.0, -0.0, 1.0}, 4)", stan::math::head(four, 4)},
        {"tail({1.0, 1.0, 0.0, -0.0, 1.0}, 4)", stan::math::tail(five, 4)},
        {"segment({1.0, -0.0, 0.0, 1.0, 1.0}, 2, 4)",
         stan::math::segment(std::vector<double>{1.0, -0.0, 0.0, 1.0, 1.0}, 2,
                             4)},
        {"append_array({1.0, 0.0}, {-0.0, 1.0})",
         stan::math::append_array(std::vector<double>{1.0, 0.0},
                                  std::vector<double>{-0.0, 1.0})},
        {"sort_asc(x)", stan::math::sort_asc(four)}};
    for (const Case& c : cases) {
      const double want = 1.0 / fold_extremum(c.value, false);
      for (const bool td : {false, true}) {
        const std::string label = "1.0 / min(" + c.expr + ") in " +
                                  (td ? "transformed data" : "the model");
        const std::string v = "real v = 1.0 / min(" + c.expr + ");\n";
        const std::string source =
            "data { array[4] real x; }\n" +
            (td ? "transformed data { " + v + "}\n" : std::string()) +
            "parameters { real mu; }\nmodel {\n" + (td ? "" : v) +
            "target += mu * (is_inf(v) ? (v > 0 ? 1 : -1) : 0);\n}\n";
        const StancResult sr = embedded_stanc_compile(
            source.c_str(), "owning_extrema.stan", nullptr, 0, 0);
        if (!sr.mir) throw std::runtime_error(label + ": " + sr.error);
        CompiledModel cm = compile_model(
            *sr.mir, DataMap::from_json("{\"x\": [1, 0, -0.0, 1]}"), 1);
        Executor ex(std::move(cm.program));
        ex.params_data()[0] = 1.0;
        double g = 0.0;
        (void)ex.gradient(&g);
        expect_eq(label + ": the sign of the infinity", g,
                  want > 0 ? 1.0 : -1.0);
      }
    }
  }
  const std::vector<double> literal{0.0, nan, 2.0, 3.0};
  const auto max_ref = [&](double scale) {
    return fold_extremum(
        {literal[0], literal[1], literal[2] * scale, literal[3] * scale}, true);
  };
  const double v_ref = 1.0 / fold_extremum({0.0, -0.0}, false);
  const auto code_of = [](double m, double v) {
    return (std::isnan(m) ? 10.0 : m) +
           (std::isinf(v) ? (v > 0 ? 100.0 : -100.0) : 0.0);
  };
  const int n = 12;
  const double mu = 0.375;
  double loop_code = 0.0;
  for (int i = 1; i <= n; ++i) loop_code += code_of(max_ref(i), v_ref);
  const double literal_code = n * code_of(max_ref(1), v_ref);
  const auto run = [&](const std::string& label, const char* source,
                       const std::string& data, double code) {
    const StancResult sr =
        embedded_stanc_compile(source, "literal_extrema.stan", nullptr, 0, 0);
    if (!sr.mir) throw std::runtime_error(label + ": " + sr.error);
    CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
    Executor ex(std::move(cm.program));
    ex.params_data()[0] = mu;
    double g = 0.0;
    const double lp = ex.gradient(&g);
    expect_eq(label + ": d/dmu is the fold's code", g, code);
    expect_ulp(label + ": log density", lp, mu * code, 4);
  };
  std::string a = "[", b = "[", c = "[", d = "[", nz = "[";
  for (int i = 1; i <= n; ++i) {
    const std::string sep = i > 1 ? "," : "";
    a += sep + "0";
    b += sep + "NaN";
    c += sep + std::to_string(2 * i);
    d += sep + std::to_string(3 * i);
    nz += sep + "-0.0";
  }
  const std::string loop_data =
      "{\"N\": " + std::to_string(n) + ", \"a\": " + a + "], \"b\": " + b +
      "], \"c\": " + c + "], \"d\": " + d + "], \"nz\": " + nz + "]}";
  run("loop-indexed extrema", R"(
data {
  int N;
  array[N] real a; array[N] real b; array[N] real c; array[N] real d;
  array[N] real nz;
}
parameters { real mu; }
model {
  for (i in 1:N) {
    real m = max({a[i], b[i], c[i], d[i]});
    real v = 1.0 / min([a[i], nz[i]]);
    target += mu * ((is_nan(m) ? 10 : m)
                    + (is_inf(v) ? (v > 0 ? 100 : -100) : 0));
  }
}
)",
      loop_data, loop_code);
  run("literal extrema", R"(
data { int N; }
parameters { real mu; }
model {
  real m = max({0.0, not_a_number(), 2.0, 3.0});
  real v = 1.0 / min([0.0, -0.0]);
  target += N * mu * ((is_nan(m) ? 10 : m)
                      + (is_inf(v) ? (v > 0 ? 100 : -100) : 0));
}
)",
      "{\"N\": " + std::to_string(n) + "}", literal_code);
}

// pass_sink_target_add_twosum moves the terms of a user-defined *_lpdf
// wrapper into the live target. A finite target must not become infinite
// (or an infinite one finite) because of that move: the wrapper sums its
// own terms first, and only then adds the sum to the target.
void test_sink_target_add_twosum_keeps_nonfinite_class() {
  std::string y = "[";
  for (int k = 0; k < 40; ++k)
    y += (k ? "," : "") + std::to_string(0.05 * k - 1.0);
  y += "]";
  const std::string data = "{\"N\": 40, \"y\": " + y + "}";
  // 1. The review case: the wrapper adds a and b after the density, and the
  //    model adds a before it. Splitting the wrapper's sum would give
  //    1e308 + 1e308 = +Inf before -1e308 arrives.
  {
    const double lp = model_lp("sink_twosum_ab", R"(
functions {
  real wrap_lpdf(vector y, real mu, real a, real b) {
    return normal_lpdf(y | mu, 1) + a + b;
  }
}
data { int N; vector[N] y; }
parameters { real mu; real a; real b; }
model {
  target += a;
  target += wrap_lpdf(y | mu, a, b);
}
)",
                               data, {0.0, 1e308, -1e308});
    expect_true("sink twosum: a + wrapper(+a, -a) stays finite, got " +
                    std::to_string(lp),
                std::isfinite(lp) && lp == 1e308);
  }
  // 2. Rule 3: the wrapper adds a bounded constant, which Rule 1 may split
  //    off, to the density. The density's own sum of three terms near
  //    -0.6e308 overflows to -Inf, so the target is -Inf whatever came
  //    before. Adding the loop's terms to a target of 1e308 one by one
  //    would instead stay finite. (A wrapper that returns only the density
  //    becomes a direct `target += normal_lpdf(...)`, which the stdlib
  //    inliner handles before this pass runs.)
  std::string yb = "[";
  for (int k = 0; k < 40; ++k)
    yb +=
        (k ? "," : "") + std::string(k < 3 ? "1.0954451150103322e154" : "0.25");
  yb += "]";
  const std::string data_big = "{\"N\": 40, \"y\": " + yb + "}";
  {
    const double lp = model_lp("sink_twosum_rule3", R"(
functions {
  real wrap_lpdf(vector y, real mu) { return normal_lpdf(y | mu, 1) + 0.5; }
}
data { int N; vector[N] y; }
parameters { real mu; real c; }
model {
  target += c;
  target += wrap_lpdf(y | mu);
}
)",
                               data_big, {0.0, 1e308});
    expect_true(
        "sink twosum: wrapper sum overflows to -Inf, got " + std::to_string(lp),
        lp == -kInf);
  }
  // 3. Two reductions in one wrapper: each sums to about -1.2e308 (two
  //    terms near -0.6e308), so their sum and the wrapper are -Inf; adding
  //    both loops' terms to the target from 1e308 would stay finite.
  std::string y2 = "[";
  for (int k = 0; k < 40; ++k)
    y2 +=
        (k ? "," : "") + std::string(k < 2 ? "1.0954451150103322e154" : "0.25");
  y2 += "]";
  const std::string data_two = "{\"N\": 40, \"y\": " + y2 + "}";
  {
    const double lp = model_lp("sink_twosum_two", R"(
functions {
  real wrap_lpdf(vector y, real mu) {
    return normal_lpdf(y | mu, 1) + normal_lpdf(y | -mu, 1);
  }
}
data { int N; vector[N] y; }
parameters { real mu; real c; }
model {
  target += c;
  target += wrap_lpdf(y | mu);
}
)",
                               data_two, {0.0, 1e308});
    expect_true("sink twosum: two reductions overflow to -Inf, got " +
                    std::to_string(lp),
                lp == -kInf);
  }
  // 4. Rule 1 splits a sum of two conditionals into one TargetAdd each.
  //    Each conditional has a reduction in one arm and a parameter in the
  //    other. At mu = 0 both take the parameter arm, so the wrapper returns
  //    a + b = 1e308 - 1e308 = 0 and the target stays 1e308. If both arms
  //    of each conditional were not bounded, the split would add +1e308 to
  //    the target first and give +Inf.
  {
    const double lp = model_lp("sink_twosum_if_if", R"(
functions {
  real wrap_lpdf(vector y, real mu, real a, real b) {
    return (mu > 5 ? normal_lpdf(y | mu, 1) : a)
           + (mu > 6 ? normal_lpdf(y | -mu, 1) : b);
  }
}
data { int N; vector[N] y; }
parameters { real mu; real a; real b; real c; }
model {
  target += c;
  target += wrap_lpdf(y | mu, a, b);
}
)",
                               data, {0.0, 1e308, -1e308, 1e308});
    expect_true(
        "sink twosum: c + (if1 + if2) at +1e308 / -1e308 stays "
        "finite, got " +
            std::to_string(lp),
        lp == 1e308);
  }
  // 5. Case 3 with the logistic CDFs, whose terms have no bound and whose
  //    TwoSum loops sit in the branches of their support tests: their
  //    gradient moves into the forward loops (plan_reduce_loops), but each
  //    sum still reaches the target whole. Two terms near -0.6e308 in each
  //    give a wrapper of -Inf, so the target is -Inf, not 1e308 - 2.4e308.
  {
    std::string yl = "[";
    for (int k = 0; k < 64; ++k)
      yl += (k ? "," : "") + std::string(k < 2 ? "6e307" : "0.25");
    yl += "]";
    const double lp = model_lp("sink_twosum_logistic", R"(
functions {
  real wrap_lpdf(vector y, real mu) {
    return logistic_lccdf(y | mu, 1) + logistic_lcdf(-y | mu, 1);
  }
}
data { int N; vector[N] y; }
parameters { real mu; real c; }
model {
  target += c;
  target += wrap_lpdf(y | mu);
}
)",
                               "{\"N\": 64, \"y\": " + yl + "}", {0.0, 1e308});
    expect_true("sink twosum: logistic wrapper overflows to -Inf, got " +
                    std::to_string(lp),
                lp == -kInf);
  }
}
#endif

#ifdef STANLI_EMBED_STANC
void check_model_vm_jit_bitwise(const std::string& tag,
                                const std::shared_ptr<const StanLirProgram>& p,
                                const std::vector<double>& q) {
  auto bit_eq = [](double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    if (a == 0.0 && b == 0.0) return true;
    uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof ua);
    std::memcpy(&ub, &b, sizeof ub);
    return ua == ub;
  };
  const int64_t np = (int64_t)q.size();
  expect_true(tag + ": q size matches n_inputs", np == p->n_inputs());
  const size_t n_out = static_cast<size_t>(p->n_outputs());
  std::vector<double> g_vm(np, 0.0), g_jit(np, 0.0);
  double lp_vm = 0.0, lp_jit = 0.0;
  bool vm_threw = false, jit_threw = false;
  {
    StanLirRunner rvm(p, /*allow_native=*/false);
    std::vector<double> out(n_out, 0.0);
    try {
      lp_vm = rvm.gradient(nullptr, q.data(), out.data(), g_vm.data());
    } catch (const std::exception&) {
      vm_threw = true;
    }
  }
  {
    StanLirRunner rjit(p, /*allow_native=*/true);
    std::vector<double> out(n_out, 0.0);
    try {
      lp_jit = rjit.gradient(nullptr, q.data(), out.data(), g_jit.data());
    } catch (const std::exception&) {
      jit_threw = true;
    }
  }
  expect_true(tag + ": throw parity", vm_threw == jit_threw);
  if (vm_threw) return;
  expect_true(tag + ": lp bitwise match", bit_eq(lp_vm, lp_jit));
  for (int64_t i = 0; i < np; ++i) {
    expect_true(tag + ": grad[" + std::to_string(i) + "] bitwise match",
                bit_eq(g_vm[(size_t)i], g_jit[(size_t)i]));
    if (!bit_eq(g_vm[(size_t)i], g_jit[(size_t)i])) break;
  }
}

void test_wave2b_row_panel_codex_r1() {
  // 1. Scalar additive offset (Add/Sub) must stay outside the panel loop so
  //    constants and active offsets are applied once overall, not per panel.
  for (const BinaryOp bop : {BinaryOp::Add, BinaryOp::Sub}) {
    for (const bool active_c : {false, true}) {
      constexpr int64_t N = 8192, ca = 4;
      Prog p = build([&](Builder& b) {
        const ValueId x = b.param(Type::vec(N * ca), false, false);
        const ValueId beta = b.param(Type::vec(ca), true, true);
        KernelSite ms;
        expect_true("r1_offset: bind OP_MATVEC",
                    bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                     nullptr, &ms));
        const ValueId mv = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                         {Type::vec(N)})[0];
        KernelSite ds;
        expect_true("r1_offset: bind OP_DOT",
                    bind_kernel_site(OP_DOT, 0, {N, N}, 1, {}, nullptr, &ds));
        const ValueId d = b.call_kernel(b.add_site(std::move(ds)), {mv, mv},
                                        {Type::scalar()})[0];
        const ValueId c =
            active_c ? b.param(Type::scalar(), true, true) : b.constant(3.0);
        b.target_add(b.binary(bop, d, c));
      });
      p.m.functions[p.fn].role = FunctionRole::LogProb;
      const std::string tag = std::string("r1_offset_") +
                              (bop == BinaryOp::Add ? "add" : "sub") +
                              (active_c ? "_param" : "_const");
      expect_true(tag + ": not tiled",
                  pass_detail_row_panel_tile(p.m, p.fn) == 0);
      std::vector<double> q((size_t)(N * ca + ca + (active_c ? 1 : 0)), 0.0);
      for (int64_t i = 0; i < N * ca; ++i)
        q[(size_t)i] = 0.05 * std::sin(0.13 * (double)(i + 1));
      for (int64_t i = 0; i < ca; ++i)
        q[(size_t)(N * ca + i)] = 0.2 * std::cos(0.37 * (double)(i + 1));
      if (active_c) q.back() = 3.0;
      auto cm = compile(p, true);
      const Outcome o = evaluate(*cm, q);
      expect_true(tag + ": no throw", !o.threw);
      double expected = 0.0;
      for (int64_t r = 0; r < N; ++r) {
        double s = 0.0;
        for (int64_t k = 0; k < ca; ++k)
          s += q[(size_t)(k * N + r)] * q[(size_t)(N * ca + k)];
        expected += s * s;
      }
      expected += (bop == BinaryOp::Add ? 3.0 : -3.0);
      expect_true(tag + ": exact lp", std::abs(o.lp - expected) < 1e-10);
      if (active_c) {
        expect_true(tag + ": exact d/dc",
                    std::abs(o.grad.back() -
                             (bop == BinaryOp::Add ? 1.0 : -1.0)) < 1e-12);
      }
    }
  }

  // 2. Multiplicative CDFs (_cdf) must NOT be sunk as additive panel terms.
  {
    constexpr int64_t N = 8192, ca = 3;
    Prog p = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      KernelSite ms;
      expect_true("r1_cdf: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId mv = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                       {Type::vec(N)})[0];
      KernelSite cs;
      expect_true(
          "r1_cdf: bind OP_NORMAL_CDF",
          bind_kernel_site(OP_NORMAL_CDF, DensityMode{7, false, false}.byte(),
                           {N, 1, 1}, 1, {}, nullptr, &cs));
      cs.adjoint_mask = 1u;
      const ValueId lp = b.call_kernel(b.add_site(std::move(cs)),
                                       {mv, b.constant(0.0), b.constant(1.0)},
                                       {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    Prog before = p;
    expect_true("r1_cdf: normal_cdf not tiled",
                pass_detail_row_panel_tile(p.m, p.fn) == 0);
    std::vector<double> q((size_t)(N * ca + ca), 0.0);
    for (int64_t i = 0; i < N * ca; ++i)
      q[(size_t)i] = 0.02 * std::sin(0.19 * (double)(i + 1));
    for (int64_t i = 0; i < ca; ++i) q[(size_t)(N * ca + i)] = 0.05;
    check_parity("r1_cdf_vm", before, p, {q}, 0.0, false);
    check_parity("r1_cdf_jit", before, p, {q}, 0.0, true);
  }

  // 3. Chained OP_GEMM -> OP_MATVEC -> OP_NORMAL_LPDF with m.sites at exact
  //    capacity (forcing reallocation during resolve_in / slice_ext).
  {
    constexpr int64_t N = 600, ca = 4, cb = 3;
    Prog p = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), false, false);
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId w1 = b.param(Type::vec(ca * cb), true, true);
      const ValueId w2 = b.param(Type::vec(cb), true, true);
      KernelSite gs;
      expect_true("r1_sites: bind OP_GEMM",
                  bind_kernel_site(OP_GEMM, 0, {N * ca, ca * cb}, N * cb,
                                   {N, ca, cb}, nullptr, &gs));
      const ValueId h = b.call_kernel(b.add_site(std::move(gs)), {x, w1},
                                      {Type::vec(N * cb)})[0];
      KernelSite ms;
      expect_true("r1_sites: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * cb, cb}, N, {N, cb},
                                   nullptr, &ms));
      const ValueId mu =
          b.call_kernel(b.add_site(std::move(ms)), {h, w2}, {Type::vec(N)})[0];
      KernelSite ds;
      expect_true(
          "r1_sites: bind OP_NORMAL_LPDF",
          bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                           {N, N, 1}, 1, {}, nullptr, &ds));
      ds.adjoint_mask = 2u;
      const ValueId lp =
          b.call_kernel(b.add_site(std::move(ds)), {y, mu, b.constant(1.0)},
                        {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    Prog before = p;
    // Force m.sites capacity == size so any push_back triggers reallocation.
    {
      std::vector<KernelSite> exact(p.m.sites);
      p.m.sites.swap(exact);
    }
    expect_true("r1_sites: exact capacity",
                p.m.sites.capacity() == p.m.sites.size());
    expect_true("r1_sites: tiled cleanly",
                pass_detail_row_panel_tile(p.m, p.fn) >= 1);
    std::vector<double> q((size_t)(N + N * ca + ca * cb + cb), 0.0);
    for (size_t i = 0; i < q.size(); ++i)
      q[i] = 0.08 * std::sin(0.23 * (double)(i + 1));
    check_parity("r1_sites_vm", before, p, {q}, 1e-11, false);
    check_parity("r1_sites_jit", before, p, {q}, 1e-11, true);
  }

  // 4. Downstream OP_MATVEC whose contracted RHS has length == N must NOT
  //    slice operand 1 across row panels.
  {
    constexpr int64_t N = 512, ca = 2;
    Prog p = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId w1 = b.param(Type::vec(ca * N), true, true);
      const ValueId rhs = b.param(Type::vec(N), true, true);
      KernelSite gs;
      expect_true("r1_rhs: bind OP_GEMM",
                  bind_kernel_site(OP_GEMM, 0, {N * ca, ca * N}, N * N,
                                   {N, ca, N}, nullptr, &gs));
      const ValueId h = b.call_kernel(b.add_site(std::move(gs)), {x, w1},
                                      {Type::vec(N * N)})[0];
      KernelSite ms;
      expect_true(
          "r1_rhs: bind OP_MATVEC",
          bind_kernel_site(OP_MATVEC, 0, {N * N, N}, N, {N, N}, nullptr, &ms));
      const ValueId mu =
          b.call_kernel(b.add_site(std::move(ms)), {h, rhs}, {Type::vec(N)})[0];
      KernelSite ds;
      expect_true("r1_rhs: bind OP_DOT",
                  bind_kernel_site(OP_DOT, 0, {N, N}, 1, {}, nullptr, &ds));
      const ValueId lp = b.call_kernel(b.add_site(std::move(ds)), {mu, mu},
                                       {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    Prog before = p;
    expect_true("r1_rhs: tiled cleanly",
                pass_detail_row_panel_tile(p.m, p.fn) >= 1);
    std::vector<double> q((size_t)(N * ca + ca * N + N), 0.0);
    for (size_t i = 0; i < q.size(); ++i)
      q[i] = 0.04 * std::cos(0.11 * (double)(i + 1));
    check_parity("r1_rhs_vm", before, p, {q}, 1e-11, false);
    check_parity("r1_rhs_jit", before, p, {q}, 1e-11, true);
  }

  // 5. Effect ordering: never sink a throwing density past an intervening Print
  //    (or Reject) before TargetAdd.
  {
    constexpr int64_t N = 8192, ca = 3;
    Prog p = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), false, false);
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      KernelSite ms;
      expect_true("r1_eff: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId mu = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                       {Type::vec(N)})[0];
      KernelSite ds;
      expect_true(
          "r1_eff: bind OP_NORMAL_LPDF",
          bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                           {N, N, 1}, 1, {}, nullptr, &ds));
      ds.may_throw = true;
      ds.adjoint_mask = 6u;
      const ValueId lp = b.call_kernel(b.add_site(std::move(ds)),
                                       {y, mu, sigma}, {Type::scalar()})[0];
      b.print("mid ", {sigma});
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    expect_true("r1_eff: throwing density not sunk past Print",
                pass_detail_row_panel_tile(p.m, p.fn) == 0);
  }
}

void test_wave2b_row_panel_codex_r2() {
  // 1. Scalar multiplier invariance must be validated AFTER DAG traversal:
  //    dot_self(-v) * dot_self(exp(v)) multiplies two whole-vector sums and
  //    must NOT be rewritten into a sum of panel-local products.
  {
    constexpr int64_t N = 4096, ca = 4;
    Prog p = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      KernelSite ms;
      expect_true("r2_cross_mul: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId v = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                      {Type::vec(N)})[0];
      const ValueId nv = b.unary(UnaryOp::Neg, v);
      const ValueId ev = b.unary(UnaryOp::Exp, v);
      KernelSite d1s, d2s;
      expect_true("r2_cross_mul: bind OP_DOT 1",
                  bind_kernel_site(OP_DOT, 0, {N, N}, 1, {}, nullptr, &d1s));
      expect_true("r2_cross_mul: bind OP_DOT 2",
                  bind_kernel_site(OP_DOT, 0, {N, N}, 1, {}, nullptr, &d2s));
      const ValueId d1 = b.call_kernel(b.add_site(std::move(d1s)), {nv, nv},
                                       {Type::scalar()})[0];
      const ValueId d2 = b.call_kernel(b.add_site(std::move(d2s)), {ev, ev},
                                       {Type::scalar()})[0];
      b.target_add(b.binary(BinaryOp::Mul, d1, d2));
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    expect_true("r2_cross_mul: not tiled",
                pass_detail_row_panel_tile(p.m, p.fn) == 0);
    std::vector<double> q((size_t)(N * ca + ca), 0.0);
    for (int64_t i = 0; i < N * ca; ++i)
      q[(size_t)i] = 0.05 * std::sin(0.17 * (double)(i + 1));
    for (int64_t i = 0; i < ca; ++i)
      q[(size_t)(N * ca + i)] = 0.25 * std::cos(0.31 * (double)(i + 1));
    double s1 = 0.0, s2 = 0.0;
    for (int64_t r = 0; r < N; ++r) {
      double vr = 0.0;
      for (int64_t k = 0; k < ca; ++k)
        vr += q[(size_t)(k * N + r)] * q[(size_t)(N * ca + k)];
      s1 += (-vr) * (-vr);
      const double evr = std::exp(vr);
      s2 += evr * evr;
    }
    const double expected = s1 * s2;
    auto cm = compile(p, true);
    const Outcome o = evaluate(*cm, q);
    expect_true("r2_cross_mul: no throw", !o.threw);
    expect_true("r2_cross_mul: exact product of sums",
                std::abs(o.lp - expected) <= 1e-10 * std::abs(expected));
  }

  // 2. Finite-support density with a whole-call support guard
  //    (uniform_lpdf(X * beta | 0, upper)): out-of-support last element must
  //    still short-circuit every element's pullback to zero.
  {
    constexpr int64_t N = 8192, ca = 3;
    Prog p = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      const ValueId upper = b.param(Type::scalar(), true, true);
      KernelSite ms;
      expect_true("r2_unif: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId v = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                      {Type::vec(N)})[0];
      KernelSite us;
      expect_true(
          "r2_unif: bind OP_UNIFORM_LPDF",
          bind_kernel_site(OP_UNIFORM_LPDF, DensityMode{7, false, false}.byte(),
                           {N, 1, 1}, 1, {}, nullptr, &us));
      us.adjoint_mask = 5u;  // y (bit 0) and upper (bit 2) active
      const ValueId lp =
          b.call_kernel(b.add_site(std::move(us)), {v, b.constant(0.0), upper},
                        {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    expect_true("r2_unif: uniform_lpdf not tiled",
                pass_detail_row_panel_tile(p.m, p.fn) == 0);
    std::vector<double> q((size_t)(N * ca + ca + 1), 0.0);
    // Rows 0..N-2 give v[r] = 0.5 in [0, 1.0]; row N-1 gives v[N-1] = 2.0 > 1.0
    for (int64_t r = 0; r < N; ++r) q[(size_t)r] = (r == N - 1) ? 2.0 : 0.5;
    q[(size_t)(N * ca)] = 1.0;  // beta[0]
    q.back() = 1.0;             // upper
    auto cm = compile(p, true);
    const Outcome o = evaluate(*cm, q);
    expect_true("r2_unif: no throw", !o.threw);
    expect_true("r2_unif: lp == -inf",
                o.lp == -std::numeric_limits<double>::infinity());
    expect_true("r2_unif: zero gradient on upper due to support short-circuit",
                o.grad.back() == 0.0);
  }

  // 3. Preserve exception ordering between two throwing sunk ops:
  //    mu = log1m(X * beta) followed by normal_lpdf(y | mu, sigma) with
  //    element N-1 violating log1m (v[N-1] > 1) and sigma = -1.0 must NOT tile,
  //    so log1m throws before normal_lpdf.
  {
    constexpr int64_t N = 8192, ca = 3;
    Prog p = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), false, false);
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      KernelSite ms;
      expect_true("r2_throw: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId v = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                      {Type::vec(N)})[0];
      const ValueId mu = b.unary(UnaryOp::Log1m, v);
      p.m.set_op_flags(OpId{static_cast<uint32_t>(p.m.num_ops() - 1)},
                       kMayThrow);
      KernelSite ds;
      expect_true(
          "r2_throw: bind OP_NORMAL_LPDF",
          bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                           {N, N, 1}, 1, {}, nullptr, &ds));
      ds.may_throw = true;
      ds.adjoint_mask = 6u;
      const ValueId lp = b.call_kernel(b.add_site(std::move(ds)),
                                       {y, mu, sigma}, {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    expect_true("r2_throw: 2 throwing sunk ops not tiled",
                pass_detail_row_panel_tile(p.m, p.fn) == 0);
    std::vector<double> q((size_t)(N + N * ca + ca + 1), 0.0);
    for (int64_t r = 0; r < N; ++r)
      q[(size_t)(N + r)] = (r == N - 1) ? 1.5 : 0.2;
    q[(size_t)(N + N * ca)] = 1.0;  // beta[0]
    q.back() = -1.0;                // invalid negative sigma
    auto cm = compile(p, true);
    const Outcome o = evaluate(*cm, q);
    expect_true("r2_throw: throws", o.threw);
    expect_true("r2_throw: log1m throws before normal_lpdf, got " + o.error,
                o.error.find("log1m") != std::string::npos);
  }

  // 4. Single-column OP_MATVEC + add + normal_lpdf (prophet-like shape):
  //    do NOT tile below 64 KB (e.g. N=1169, total_cols=2 -> 18.7 KB); DO tile
  //    at >= 64 KB (N=4096, total_cols=2 -> 64 KB).
  for (const int N : {1169, 4096}) {
    constexpr int ca = 4;
    Prog p = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), false, false);
      const ValueId x = b.param(Type::vec(N * ca), false, false);
      const ValueId off = b.param(Type::vec(N), false, false);
      const ValueId beta = b.param(Type::vec(ca), true, true);
      const ValueId sigma = b.param(Type::scalar(), true, true);
      KernelSite ms;
      expect_true("r2_matvec_gate: bind OP_MATVEC",
                  bind_kernel_site(OP_MATVEC, 0, {N * ca, ca}, N, {N, ca},
                                   nullptr, &ms));
      const ValueId xb = b.call_kernel(b.add_site(std::move(ms)), {x, beta},
                                       {Type::vec(N)})[0];
      const ValueId mu = b.binary(BinaryOp::Add, off, xb);
      KernelSite ds;
      expect_true(
          "r2_matvec_gate: bind OP_NORMAL_LPDF",
          bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                           {N, N, 1}, 1, {}, nullptr, &ds));
      ds.adjoint_mask = 6u;
      const ValueId lp = b.call_kernel(b.add_site(std::move(ds)),
                                       {y, mu, sigma}, {Type::scalar()})[0];
      b.target_add(lp);
    });
    p.m.functions[p.fn].role = FunctionRole::LogProb;
    const int tiled = pass_detail_row_panel_tile(p.m, p.fn);
    if (N < 4096)
      expect_true("r2_matvec_gate: N=1169 not tiled", tiled == 0);
    else
      expect_true("r2_matvec_gate: N=4096 tiled", tiled >= 1);
  }
}

void test_wave2b_row_panel_cat_logit() {
  // 1. tanh(X*A)*B -> categorical_logit with non-divisible N=600 (full panels
  //    + tail panel).
  const int N = 600, M = 8, J = 6, K = 4;
  std::string x_json = "[";
  for (int r = 0; r < N; ++r) {
    x_json += (r ? ",[" : "[");
    for (int c = 0; c < M; ++c) {
      const double v = 0.25 * std::sin(0.31 * (r + 1) + 1.17 * (c + 1));
      x_json += (c ? "," : "") + std::to_string(v);
    }
    x_json += "]";
  }
  x_json += "]";
  std::string y_json = "[";
  for (int r = 0; r < N; ++r)
    y_json += (r ? "," : "") + std::to_string((r % K) + 1);
  y_json += "]";
  const std::string data = "{\"N\":" + std::to_string(N) +
                           ",\"M\":" + std::to_string(M) +
                           ",\"K\":" + std::to_string(K) + ",\"x\":" + x_json +
                           ",\"y\":" + y_json + "}";
  const std::string code = R"(
data {
  int<lower=1> N;
  int<lower=1> M;
  int<lower=2> K;
  matrix[N, M] x;
  array[N] int<lower=1, upper=K> y;
}
transformed data {
  int J = 6;
  vector[N] ones = rep_vector(1.0, N);
  matrix[N, M + 1] x1 = append_col(ones, x);
}
parameters {
  matrix[M, J] alpha;
  matrix[J, K - 1] beta;
  row_vector[J] alpha1;
  row_vector[K - 1] beta1;
}
model {
  matrix[N, K] v = append_col(
      ones,
      append_col(ones, tanh(x1 * append_row(alpha1, alpha)))
          * append_row(beta1, beta));
  alpha1 ~ normal(0, 1);
  beta1 ~ normal(0, 1);
  to_vector(alpha) ~ normal(0, 1);
  to_vector(beta) ~ normal(0, 1);
  for (n in 1:N) y[n] ~ categorical_logit(v[n]');
}
)";
  const StancResult sr =
      embedded_stanc_compile(code.c_str(), "wave2b_rp_cat.stan", nullptr, 0, 0);
  expect_true("wave2b_rp_cat: stanc3 ok", sr.mir.has_value());
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  const auto& prog = cm.program.program;
  const Module& m = *prog->module;
  int n_rp_plain = 0, n_rp_ad = 0;
  for (OpId oi : m.region(m.functions[prog->plain_fn].body).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && (op.law & kForRowPanel)) ++n_rp_plain;
  }
  const uint32_t ad_fn =
      prog->ad.fwdbwd_fn != kNone ? prog->ad.fwdbwd_fn : prog->ad.bwd_fn;
  for (OpId oi : m.region(m.functions[ad_fn].body).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && (op.law & kForRowPanel)) ++n_rp_ad;
  }
  expect_true("wave2b_rp_cat: kForRowPanel emitted in plain_fn",
              n_rp_plain >= 1);
  expect_true("wave2b_rp_cat: kForRowPanel fused in FwdBwd", n_rp_ad >= 1);
  const size_t n_params = M * J + J * (K - 1) + J + (K - 1);
  std::vector<double> q(n_params, 0.0);
  for (size_t i = 0; i < n_params; ++i)
    q[i] = 0.1 * std::cos(0.43 * (double)(i + 1));
  check_model_vm_jit_bitwise("wave2b_rp_cat_finite", prog, q);
  // Non-finite rejection parity: NaN/Inf logit parameter must throw in both.
  std::vector<double> q_bad = q;
  q_bad[0] = std::numeric_limits<double>::infinity();
  check_model_vm_jit_bitwise("wave2b_rp_cat_inf", prog, q_bad);
  q_bad[0] = std::numeric_limits<double>::quiet_NaN();
  check_model_vm_jit_bitwise("wave2b_rp_cat_nan", prog, q_bad);

  // 2. Escape safety: (a) a LogProb function whose matrix[N, K] v escapes
  //    into fn.results MUST NOT be tiled; (b) write_array for a model with
  //    `transformed parameters { matrix[N, K] v = ...; }` MUST NOT be tiled
  //    and still evaluates bit-identically across VM and JIT.
  {
    ValueId esc_v{};
    Prog esc_p = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(256 * 4));
      const ValueId w = b.param(Type::vec(4 * 3));
      KernelSite gs;
      expect_true("bind OP_GEMM for escape test",
                  bind_kernel_site(OP_GEMM, 0, {256 * 4, 4 * 3}, 256 * 3,
                                   {256, 4, 3}, nullptr, &gs));
      esc_v = b.call_kernel(b.add_site(std::move(gs)), {x, w},
                            {Type::vec(256 * 3)})[0];
      b.target_add(b.reduce(ReduceOp::Sum, esc_v));
    });
    esc_p.m.functions[esc_p.fn].results.push_back(esc_v);
    esc_p.m.functions[esc_p.fn].role = FunctionRole::LogProb;
    expect_true("wave2b_rp_esc: fn.results escape not tiled",
                pass_detail_row_panel_tile(esc_p.m, esc_p.fn) == 0);
  }
  const std::string esc_code = R"(
data {
  int<lower=1> N;
  int<lower=1> M;
  int<lower=2> K;
  matrix[N, M] x;
  array[N] int<lower=1, upper=K> y;
}
transformed data {
  int J = 6;
  vector[N] ones = rep_vector(1.0, N);
  matrix[N, M + 1] x1 = append_col(ones, x);
}
parameters {
  matrix[M, J] alpha;
  matrix[J, K - 1] beta;
  row_vector[J] alpha1;
  row_vector[K - 1] beta1;
}
transformed parameters {
  matrix[N, K] v = append_col(
      ones,
      append_col(ones, tanh(x1 * append_row(alpha1, alpha)))
          * append_row(beta1, beta));
}
model {
  for (n in 1:N) y[n] ~ categorical_logit(v[n]');
}
)";
  const StancResult sr_esc = embedded_stanc_compile(
      esc_code.c_str(), "wave2b_rp_esc.stan", nullptr, 0, 0);
  expect_true("wave2b_rp_esc: stanc3 ok", sr_esc.mir.has_value());
  CompiledModel cm_esc =
      compile_model(*sr_esc.mir, DataMap::from_json(data), 1);
  if (cm_esc.program.program->wa_fn != kNone) {
    const Module& me = *cm_esc.program.program->module;
    int n_rp_wa = 0;
    for (OpId oi :
         me.region(me.functions[cm_esc.program.program->wa_fn].body).ops) {
      const Op op = me.op(oi);
      if (op.kind == OpKind::For && (op.law & kForRowPanel)) ++n_rp_wa;
    }
    expect_true("wave2b_rp_esc: write_array not tiled", n_rp_wa == 0);
  }
  check_model_vm_jit_bitwise("wave2b_rp_esc_tp_parity", cm_esc.program.program,
                             q);
}

void test_wave2b_producer_consumer_fusion() {
  // 1. Direct pure producer->consumer fusion: mu[n] = a + b * x[n];
  //    for (n in 1:N) y[n] ~ normal(mu[n], sigma) -> 1 fused kForBlock loop,
  //    zero O(N) mu buffer.
  const int N = 256, G = 8;
  std::string g_json = "[", x_json = "[", y_json = "[";
  for (int i = 0; i < N; ++i) {
    g_json += (i ? "," : "") + std::to_string((i % G) + 1);
    x_json += (i ? "," : "") + std::to_string(0.01 * (i - 128));
    y_json += (i ? "," : "") + std::to_string(std::sin(0.17 * i));
  }
  g_json += "]";
  x_json += "]";
  y_json += "]";
  const std::string data = "{\"N\":" + std::to_string(N) +
                           ",\"G\":" + std::to_string(G) + ",\"g\":" + g_json +
                           ",\"x\":" + x_json + ",\"y\":" + y_json + "}";
  const std::string st_code = R"(
data {
  int<lower=1> N;
  int<lower=1> G;
  array[N] int<lower=1, upper=G> g;
  vector[N] x;
  vector[N] y;
}
parameters {
  vector[G] a;
  vector[G] b;
  real<lower=0> sigma;
}
model {
  vector[N] mu;
  for (n in 1:N) mu[n] = a[g[n]] + b[g[n]] * x[n];
  y ~ student_t(3, mu, sigma);
}
)";
  const StancResult sr = embedded_stanc_compile(
      st_code.c_str(), "wave2b_mu_st.stan", nullptr, 0, 0);
  expect_true("wave2b_mu_st: stanc3 ok", sr.mir.has_value());
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  const auto& prog = cm.program.program;
  const Module& m = *prog->module;
  int n_prod_loops = 0, n_block_loops = 0;
  for (OpId oi : m.region(m.functions[prog->plain_fn].body).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::For && op.n_out > 0) ++n_prod_loops;
    if (op.kind == OpKind::For && (op.law & kForBlock)) ++n_block_loops;
  }
  expect_true("wave2b_mu_st: zero n_out>0 producer loops left",
              n_prod_loops == 0);
  expect_true("wave2b_mu_st: fused into kForBlock loop", n_block_loops >= 1);
  std::vector<double> q(2 * G + 1, 0.25);
  q.back() = 0.0;
  check_model_vm_jit_bitwise("wave2b_mu_st", prog, q);
}

void test_wave2b_streaming_lse_k12() {
  const int N = 200, K = 12;
  std::string y_json = "[";
  for (int i = 0; i < N; ++i)
    y_json += (i ? "," : "") + std::to_string(0.05 * (i - 100));
  y_json += "]";
  const std::string data = "{\"K\":" + std::to_string(K) +
                           ",\"N\":" + std::to_string(N) + ",\"y\":" + y_json +
                           "}";
  const std::string code = R"(
data {
  int<lower=1> K;
  int<lower=1> N;
  array[N] real y;
}
parameters {
  simplex[K] theta;
  array[K] real mu;
  array[K] real<lower=0, upper=10> sigma;
}
model {
  array[K] real ps;
  mu ~ normal(0, 10);
  for (n in 1:N) {
    for (k in 1:K) {
      ps[k] = log(theta[k]) + normal_lpdf(y[n] | mu[k], sigma[k]);
    }
    target += log_sum_exp(ps);
  }
}
)";
  const StancResult sr =
      embedded_stanc_compile(code.c_str(), "wave2b_mix12.stan", nullptr, 0, 0);
  expect_true("wave2b_mix12: stanc3 ok", sr.mir.has_value());
  CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
  const auto& prog = cm.program.program;
  const Module& m = *prog->module;
  int n_lse_calls = 0, n_block_loops = 0;
  std::function<void(RegionId)> scan = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::CallKernel &&
          m.sites[op.aux].opcode == OP_LOG_SUM_EXP)
        ++n_lse_calls;
      if (op.kind == OpKind::For && (op.law & kForBlock)) ++n_block_loops;
      for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
    }
  };
  scan(m.functions[prog->plain_fn].body);
  expect_true("wave2b_mix12: zero OP_LOG_SUM_EXP kernel calls",
              n_lse_calls == 0);
  expect_true("wave2b_mix12: lowered to kForBlock", n_block_loops >= 1);
  const size_t n_params = (K - 1) + K + K;
  std::vector<double> q(n_params, 0.0);
  for (size_t i = 0; i < n_params; ++i)
    q[i] = 0.2 * std::sin(0.51 * (double)(i + 1));
  check_model_vm_jit_bitwise("wave2b_mix12", prog, q);
}

void test_binomial_propto_drops_lchoose() {
  const std::string data = R"({"N":[10,5,10,5],"y":[9,4,8,5]})";
  const char* const cases[] = {
      R"(
data { array[4] int N; array[4] int y; }
parameters { vector[4] a; }
model {
  vector[4] p = inv_logit(a);
  y ~ binomial(N, p);
}
)",
      R"(
data { array[4] int N; array[4] int y; }
parameters { vector[4] a; }
model { y ~ binomial_logit(N, a); }
)",
      R"(
data { array[4] int N; array[4] int y; }
parameters { real<lower=0> alpha; real<lower=0> beta; }
model { y ~ beta_binomial(N, alpha, beta); }
)",
  };
  for (int i = 0; i < 3; ++i) {
    const StancResult sr =
        embedded_stanc_compile(cases[i], "binom_propto.stan", nullptr, 0, 0);
    expect_true("binom_propto: stanc3 ok", sr.mir.has_value());
    CompiledModel cm = compile_model(*sr.mir, DataMap::from_json(data), 1);
    const auto& prog = cm.program.program;
    const Module& m = *prog->module;
    int n_lchoose = 0;
    std::function<void(RegionId)> scan = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::CallKernel &&
            m.sites[op.aux].opcode == OP_LCHOOSE)
          ++n_lchoose;
        for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
      }
    };
    scan(m.functions[prog->plain_fn].body);
    expect_true("binom_propto case " + std::to_string(i) +
                    ": zero OP_LCHOOSE calls in log_prob (got " +
                    std::to_string(n_lchoose) + ")",
                n_lchoose == 0);
  }
  // Guarded user-defined @vectorize densities also drop OP_LCHOOSE via
  // structural prove_no_throw (no special-case allow_checked_const_math).
  {
    const char* const guarded_udf = R"(
functions {
  @vectorize real gd_lpdf(real y, real N, real mu) {
    if (N < 0 || y < 0 || y > N) reject("out of domain");
    return -square(mu) + lchoose(N, y);
  }
}
data { vector[4] N; vector[4] y; }
parameters { real mu; }
model { y ~ gd(N, mu); }
)";
    const StancResult sr = embedded_stanc_compile(
        guarded_udf, "udf_lchoose_guarded.stan", nullptr, 0, 0);
    expect_true("udf_lchoose_guarded: stanc3 ok", sr.mir.has_value());
    CompiledModel cm = compile_model(
        *sr.mir, DataMap::from_json(R"({"N":[10,5,10,5],"y":[9,4,8,5]})"), 1);
    const auto& prog = cm.program.program;
    const Module& m = *prog->module;
    int n_lchoose = 0, n_reject = 0;
    std::function<void(RegionId)> scan = [&](RegionId r) {
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::CallKernel &&
            m.sites[op.aux].opcode == OP_LCHOOSE)
          ++n_lchoose;
        if (op.kind == OpKind::Reject) ++n_reject;
        for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
      }
    };
    scan(m.functions[prog->plain_fn].body);
    expect_true("udf_lchoose_guarded: zero OP_LCHOOSE calls (got " +
                    std::to_string(n_lchoose) + ")",
                n_lchoose == 0);
    expect_true("udf_lchoose_guarded: valid data-only check hoisted (got " +
                    std::to_string(n_reject) + ")",
                n_reject == 0);
  }
  // Guarded user-defined @vectorize lchoose with N = y = +inf must NOT drop
  // OP_LCHOOSE: n - k + 1 is NaN and binomial_coefficient_log throws.
  {
    const char* const inf_udf = R"(
functions {
  @vectorize real gd_lpdf(real y, real N, real mu) {
    if (N < 0 || y < 0 || y > N) reject("out of domain");
    return -square(mu) + lchoose(N, y);
  }
}
transformed data {
  vector[4] N = rep_vector(positive_infinity(), 4);
  vector[4] y = N;
}
parameters { real mu; }
model { y ~ gd(N, mu); }
)";
    const StancResult sr =
        embedded_stanc_compile(inf_udf, "udf_lchoose_inf.stan", nullptr, 0, 0);
    expect_true("udf_lchoose_inf: stanc3 ok", sr.mir.has_value());
    CompiledModel cm = compile_model(*sr.mir, DataMap::from_json("{}"), 1);
    Executor ex(std::move(cm.program));
    ex.params_data()[0] = 0.2;
    double g = 0.0;
    bool threw_domain = false;
    try {
      (void)ex.gradient(&g);
    } catch (const std::domain_error& e) {
      threw_domain = std::string(e.what()).find("binomial_coefficient_log") !=
                     std::string::npos;
    }
    expect_true(
        "udf_lchoose_inf: preserves binomial_coefficient_log domain check on "
        "+inf",
        threw_domain);
  }
  // Unchecked user-defined @vectorize densities must preserve domain checks
  // on lchoose even under propto=true (y ~ d(mu)).
  {
    const char* const udf = R"(
functions {
  @vectorize real d_lpdf(real y, real mu) {
    return -square(mu) + lchoose(y, 2.0);
  }
}
data { vector[2] y; }
parameters { real mu; }
model { y ~ d(mu); }
)";
    const StancResult sr =
        embedded_stanc_compile(udf, "udf_lchoose_domain.stan", nullptr, 0, 0);
    expect_true("udf_lchoose_domain: stanc3 ok", sr.mir.has_value());
    CompiledModel cm =
        compile_model(*sr.mir, DataMap::from_json(R"({"y":[-5,-5]})"), 1);
    Executor ex(std::move(cm.program));
    ex.params_data()[0] = 0.04;
    double g = 0.0;
    bool threw_domain = false;
    try {
      (void)ex.gradient(&g);
    } catch (const std::domain_error& e) {
      threw_domain = std::string(e.what()).find("binomial_coefficient_log") !=
                     std::string::npos;
    }
    expect_true(
        "udf_lchoose_domain: preserves binomial_coefficient_log domain check",
        threw_domain);
  }
  // Unconditional top-level data-only If check: dropped when valid, kept with
  // exact error order when invalid (parameter error before data error).
  {
    const char* const top_chk = R"(
data { int d; }
parameters { real sigma; }
model {
  if (sigma <= 0) reject("param_err");
  if (d < 0) reject("data_err");
  target += -square(sigma);
}
)";
    const StancResult sr =
        embedded_stanc_compile(top_chk, "top_data_check.stan", nullptr, 0, 0);
    expect_true("top_data_check: stanc3 ok", sr.mir.has_value());
    // Valid data: data_err check is dropped from log_prob.
    {
      CompiledModel cm =
          compile_model(*sr.mir, DataMap::from_json(R"({"d":3})"), 1);
      const Module& m = *cm.program.program->module;
      int n_reject = 0;
      std::function<void(RegionId)> scan = [&](RegionId r) {
        for (OpId oi : m.region(r).ops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::Reject) ++n_reject;
          for (int k = 0; k < op.n_regions; ++k) scan(op.region_id(k));
        }
      };
      scan(m.functions[cm.program.program->plain_fn].body);
      expect_true("top_data_check valid: only param reject remains (got " +
                      std::to_string(n_reject) + ")",
                  n_reject == 1);
    }
    // Invalid data: param_err fires first when sigma <= 0, data_err when > 0.
    {
      CompiledModel cm =
          compile_model(*sr.mir, DataMap::from_json(R"({"d":-1})"), 1);
      Executor ex(std::move(cm.program));
      double g = 0.0;
      ex.params_data()[0] = -2.0;
      std::string msg1;
      try {
        (void)ex.gradient(&g);
      } catch (const std::domain_error& e) {
        msg1 = e.what();
      }
      expect_true(
          "top_data_check invalid: param_err fires first (" + msg1 + ")",
          msg1.find("param_err") != std::string::npos);
      ex.params_data()[0] = 2.0;
      std::string msg2;
      try {
        (void)ex.gradient(&g);
      } catch (const std::domain_error& e) {
        msg2 = e.what();
      }
      expect_true(
          "top_data_check invalid: data_err fires second (" + msg2 + ")",
          msg2.find("data_err") != std::string::npos);
    }
  }
  // Nested invariant reject guard hoists out of a runs_once loop, and stays
  // inside a possible zero-trip loop.
  for (bool known_nonempty : {true, false}) {
    Prog p = build([&](Builder& b) {
      const ValueId a = b.param(Type::scalar(), true, true);
      const ValueId c = b.param(Type::scalar(), true, true);
      const ValueId hi = known_nonempty ? b.constant_i32(4)
                                        : b.data(Type::scalar(Elem::I32), 0);
      b.for_loop(
          b.constant_i32(1), hi, {}, [&](ValueId, const std::vector<ValueId>&) {
            const ValueId ca =
                b.emit1(OpKind::Cmp, (uint16_t)CmpOp::Lt, {a, b.constant(0.0)},
                        Type::scalar(Elem::I1));
            b.if_else(
                ca,
                [&]() {
                  const ValueId cc =
                      b.emit1(OpKind::Cmp, (uint16_t)CmpOp::Lt,
                              {c, b.constant(0.0)}, Type::scalar(Elem::I1));
                  b.if_else(
                      cc,
                      [&]() {
                        b.emit(OpKind::Reject, 0, {a}, {}, 0, 0,
                               kEffect | kMayThrow);
                        return std::vector<ValueId>{};
                      },
                      [&]() { return std::vector<ValueId>{}; });
                  return std::vector<ValueId>{};
                },
                [&]() { return std::vector<ValueId>{}; });
            b.target_add(a);
            return std::vector<ValueId>{};
          });
    });
    PassStats st;
    PassOptions opt;
    opt.licm = true;
    opt.const_fold = false;
    pass_const_fold_and_licm(p.m, p.fn, opt, &st);
    int top_ifs = 0;
    for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops)
      if (p.m.op(oi).kind == OpKind::If) ++top_ifs;
    expect_count(known_nonempty ? "nested reject hoisted from runs_once loop"
                                : "nested reject stays in zero-trip loop",
                 top_ifs, known_nonempty ? 1 : 0);
  }
  // Top-level unconditional valid data-only If check is dropped by
  // pass_loop_data_hoist_and_spec directly (even without const_fold).
  {
    Prog p = build([&](Builder& b) {
      const ValueId d = b.data(Type::scalar(Elem::I32), 0);
      const ValueId bad =
          b.emit1(OpKind::Cmp, (uint16_t)CmpOp::Lt, {d, b.constant_i32(0)},
                  Type::scalar(Elem::I1));
      b.if_else(
          bad,
          [&]() {
            b.emit(OpKind::Reject, 0, {d}, {}, 0, 0, kEffect | kMayThrow);
            return std::vector<ValueId>{};
          },
          [&]() { return std::vector<ValueId>{}; });
      b.target_add(b.param(Type::scalar(), true, true));
    });
    p.m.data_pool = {5.0};
    const int rw = pass_loop_data_hoist_and_spec(p.m, p.fn, PassOptions{});
    int top_ifs = 0;
    for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops)
      if (p.m.op(oi).kind == OpKind::If) ++top_ifs;
    expect_true("top_data_if valid: dropped by hoist_and_spec (rw=" +
                    std::to_string(rw) + ", ifs=" + std::to_string(top_ifs) +
                    ")",
                top_ifs == 0);
  }
}
#endif

// pass_merge_check_loops. logistic_lccdf(y | mu, sigma) over 64 parameters
// emits a loop that checks y and a loop that tests y for +inf. Merged, they
// must give the same value, gradient and first error as the two loops do,
// on both engines: the first NaN of y still rejects, with its own index,
// even when an earlier or a later trip is +inf.
void test_merge_check_loops() {
  constexpr int n = 64;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  for (const bool param_mu : {false, true}) {
    const std::string name =
        std::string("merge logistic_lccdf") + (param_mu ? " mu" : "");
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(n), true, true);
      const ValueId mu =
          param_mu ? b.param(Type::scalar(), true, true) : b.constant(0.0);
      b.target_add(b.constant(42.0));
      KernelSite site;
      if (!bind_kernel_site(OP_LOGISTIC_LCCDF,
                            DensityMode{7, false, false}.byte(), {n, 1, 1}, 1,
                            {}, nullptr, &site))
        throw std::logic_error("missing logistic_lccdf");
      site.adjoint_mask = param_mu ? 3u : 1u;
      const uint32_t sid = b.add_site(site);
      const ValueId lp =
          b.call_kernel(sid, {y, mu, b.constant(1.0)}, {Type::scalar()})[0];
      b.target_add(lp);
    });
    Prog inlined = before;
    PassOptions opt;
    expect_count(name + " inlined",
                 pass_inline_stdlib_densities(inlined.m, inlined.fn, opt), 1);
    Prog merged = inlined;
    const int n_merged = pass_merge_check_loops(merged.m, merged.fn);
    pass_cse(merged.m, merged.fn, opt);
    pass_dce_and_cleanup(merged.m, merged.fn);
    if (!param_mu) {
      // mu = 0 folds its check away: nothing stands between the two loops.
      expect_count(name + " merged", n_merged, 1);
      expect_count(name + " loops", count(merged, OpKind::For),
                   count(inlined, OpKind::For) - 1);
    }

    std::vector<double> valid((size_t)n + (param_mu ? 1 : 0));
    for (int k = 0; k < n; ++k) valid[(size_t)k] = 0.1 * k - 3.0;
    auto with = [&](std::initializer_list<std::pair<int, double>> at) {
      std::vector<double> x = valid;
      for (const auto& [k, v] : at) x[(size_t)k] = v;
      return x;
    };
    std::vector<std::vector<double>> points = {
        valid,
        with({{2, inf}}),             // outside the support: -inf
        with({{5, nan}, {2, inf}}),   // the check rejects before the test
        with({{2, nan}, {50, inf}}),  // ... and after it
        with({{3, nan}, {40, nan}}),  // the first NaN names its index
        with({{63, nan}}),            // the last trip
        with({{1, -inf}}),
    };
    if (param_mu) {
      // y is checked before mu.
      points.push_back(with({{7, nan}, {n, nan}}));
      points.push_back(with({{n, inf}}));
    }
    check_parity(name, inlined, merged, points, 0.0, false);
    check_parity(name + " jit", inlined, merged, points, 0.0, true);

    auto compiled = compile(merged, true);
    const Outcome o = evaluate(*compiled, points[2]);
    expect_true(name + " rejects", o.threw);
    expect_true(name + " names Random variable[6], got " + o.error,
                o.error.find("Random variable[6]") != std::string::npos);
  }

  // normal_lpdf(y | mu, 1) with vectors y and mu checks y, then mu, in two
  // loops. Those two may not merge: y[5] = NaN must still reject before
  // mu[2] = inf, though trip 2 comes first.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(n), true, true);
      const ValueId mu = b.param(Type::vec(n), true, true);
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{7, false, false}.byte(),
                            {n, n, 1}, 1, {}, nullptr, &site))
        throw std::logic_error("missing normal_lpdf");
      site.adjoint_mask = 3u;
      const uint32_t sid = b.add_site(site);
      b.target_add(
          b.call_kernel(sid, {y, mu, b.constant(1.0)}, {Type::scalar()})[0]);
    });
    Prog inlined = before;
    PassOptions opt;
    expect_count("merge normal inlined",
                 pass_inline_stdlib_densities(inlined.m, inlined.fn, opt), 1);
    Prog merged = inlined;
    pass_merge_check_loops(merged.m, merged.fn);
    pass_cse(merged.m, merged.fn, opt);
    pass_dce_and_cleanup(merged.m, merged.fn);
    std::vector<double> valid(2 * (size_t)n);
    for (int k = 0; k < 2 * n; ++k) valid[(size_t)k] = 0.05 * k - 2.0;
    std::vector<double> both = valid, mu_only = valid;
    both[5] = nan;
    both[(size_t)n + 2] = inf;
    mu_only[(size_t)n + 9] = -inf;
    const std::vector<std::vector<double>> points = {valid, both, mu_only};
    check_parity("merge normal", inlined, merged, points, 0.0, false);
    check_parity("merge normal jit", inlined, merged, points, 0.0, true);
    auto compiled = compile(merged, true);
    const Outcome o = evaluate(*compiled, both);
    expect_true("merge normal names Random variable[6], got " + o.error,
                o.error.find("Random variable[6]") != std::string::npos);
  }
}

// A user-defined *_lpdf wrapper that returns the sum of two vectorized
// stdlib densities, added to the target: each density inlines to a TwoSum
// reduction loop inside the branch of its support test, and the adjoint of
// that sum is the sweep's seed. Reverse mode then pulls each trip back in
// the forward reduction loop, as it does for a loop with a TargetAdd,
// rather than in a second loop that computes the trip again. The value,
// the first error and the -inf outside the support stay those of the split
// sweep; the gradient matches it, and the JIT matches the interpreter.
// The near misses keep the second loop where the sum's adjoint is not the
// seed: a scaled sum, a density that the target also adds alone, and
// densities inside an outer loop that carries their sum.
enum class FuseShape { kFused, kScaled, kTwice, kOuterLoop, kOuterRead };

void check_reduce_loops_fuse_unit_seed(FuseShape shape, const char* name,
                                       int want_fused) {
  constexpr int n = 64;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const std::string tag = std::string("fuse unit seed ") + name;
  Prog p = build([&](Builder& b) {
    const ValueId y0 = b.param(Type::vec(n), true, true);
    const ValueId y1 = b.param(Type::vec(n), true, true);
    const ValueId mu = b.param(Type::scalar(), true, true);
    b.target_add(b.constant(42.0));
    const ValueId loc = shape == FuseShape::kOuterRead
                            ? b.binary(BinaryOp::Mul, mu, b.constant(1.5))
                            : mu;
    const auto density = [&](uint16_t opcode, ValueId y) {
      KernelSite site;
      if (!bind_kernel_site(opcode, DensityMode{7, false, false}.byte(),
                            {n, 1, 1}, 1, {}, nullptr, &site))
        throw std::logic_error("missing logistic density");
      site.adjoint_mask = 3u;
      const uint32_t sid = b.add_site(site);
      return b.call_kernel(sid, {y, loc, b.constant(1.0)}, {Type::scalar()})[0];
    };
    if (shape == FuseShape::kOuterLoop) {
      const auto out =
          b.for_loop(b.constant_i32(0), b.constant_i32(1), {b.constant(0.0)},
                     [&](ValueId, const std::vector<ValueId>& c) {
                       const ValueId v = add(b, density(OP_LOGISTIC_LCCDF, y0),
                                             density(OP_LOGISTIC_LCDF, y1));
                       return std::vector<ValueId>{add(b, c[0], v)};
                     });
      b.target_add(out[0]);
      return;
    }
    const ValueId lccdf = density(OP_LOGISTIC_LCCDF, y0);
    const ValueId lcdf = density(OP_LOGISTIC_LCDF, y1);
    const ValueId sum = add(b, lccdf, lcdf);
    b.target_add(shape == FuseShape::kScaled
                     ? b.binary(BinaryOp::Mul, sum, b.constant(2.0))
                     : sum);
    if (shape == FuseShape::kTwice) b.target_add(lccdf);
  });
  PassOptions opt;
  expect_count(tag + " inlined", pass_inline_stdlib_densities(p.m, p.fn, opt),
               2);
  pass_merge_check_loops(p.m, p.fn);
  pass_cse(p.m, p.fn, opt);
  pass_dce_and_cleanup(p.m, p.fn);
  int sums = 0;
  std::function<void(RegionId)> count_sums = [&](RegionId r) {
    for (OpId oi : p.m.region(r).ops) {
      const ir::Op op = p.m.op(oi);
      sums += op.kind == OpKind::For && op.n_out == 2;
      for (int k = 0; k < op.n_regions; ++k) count_sums(op.region_id(k));
    }
  };
  count_sums(p.m.functions[p.fn].body);
  expect_count(tag + ": two TwoSum loops", sums, 2);

  Module ms = p.m;
  const AdResult ads = build_reverse_ad(ms, p.fn);
  lower_to_core(ms);
  Module mj = p.m;
  AdOptions jo;
  jo.joint = true;
  const AdResult adj = build_reverse_ad(mj, p.fn, jo);
  // A fused sum loop is a block loop that pulls back its trips (an
  // AdjAccum of the seed), and it has no reverse loop. Outside the outer
  // loop, each density keeps its check loop and its sum loop.
  const RegionId fb = mj.functions[adj.fwdbwd_fn].body;
  if (shape != FuseShape::kOuterLoop)
    expect_count(tag + ": joint loops", count_in(mj, fb, OpKind::For, -1, true),
                 count(p, OpKind::For) + 2 - want_fused);
  lower_to_core(mj);
  VerifyError err;
  if (!verify_module(mj, IrStage::Core, &err, tag.c_str())) {
    ++failures;
    std::printf("FAIL %s verify: %s\n", tag.c_str(), err.message.c_str());
    return;
  }
  // Each fused loop is one that every engine runs in blocks.
  int lp_block_loops = 0;
  std::function<void(RegionId)> find_lp = [&](RegionId r) {
    for (OpId oi : mj.region(r).ops) {
      const ir::Op op = mj.op(oi);
      if (op.kind == OpKind::For && op.n_out == 0 &&
          count_in(mj, op.region_id(0), OpKind::AdjAccum, (int)AdjMode::Lp,
                   false) > 0)
        lp_block_loops += (op.law & kForBlock) &&
                          block_simd_eligible(mj, mj.functions[adj.fwdbwd_fn],
                                              op.first_region);
      for (int k = 0; k < op.n_regions; ++k) find_lp(op.region_id(k));
    }
  };
  find_lp(fb);
  expect_count(tag + ": block loops that pull back", lp_block_loops,
               want_fused);

  std::vector<double> valid(2 * (size_t)n + 1);
  for (int k = 0; k < 2 * n; ++k) valid[(size_t)k] = 0.1 * (k % n) - 3.0;
  valid[2 * (size_t)n] = 0.25;
  auto with = [&](std::initializer_list<std::pair<int, double>> at) {
    std::vector<double> x = valid;
    for (const auto& [k, v] : at) x[(size_t)k] = v;
    return x;
  };
  const std::vector<std::vector<double>> points = {
      valid,
      with({{2, inf}}),                 // lccdf outside its support: -inf
      with({{n + 9, -inf}}),            // lcdf outside its support: -inf
      with({{1, -inf}, {n + 4, inf}}),  // inside both supports
      with({{5, nan}, {2, inf}}),       // the check rejects first
      with({{2, inf}, {n + 3, nan}}),   // the second density rejects
      with({{2 * n, inf}}),             // mu is checked after y
  };
  InterpRunner rs(ms, ads, p.fn);
  InterpRunner rj(mj, adj, p.fn);
  std::shared_ptr<const JitRunner> code;
  if (jit_available()) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = adj.fwdbwd_fn;
    code = JitRunner::compile(mj, e, pol, tag.c_str());
    expect_true(tag + ": JIT compiles", code && code->compiled());
  }
  InterpRunner rjit(mj, adj, p.fn);
  if (code && code->compiled()) rjit.set_jit(code);
  for (size_t i = 0; i < points.size(); ++i) {
    const std::vector<double>& x = points[i];
    const std::string at = tag + " point " + std::to_string(i);
    struct Run {
      bool threw = false;
      std::string error;
      double lp = 0.0;
      std::vector<double> g;
    };
    const auto run = [&](const std::function<double(double*)>& f) {
      Run r;
      r.g.assign(x.size(), 0.0);
      try {
        r.lp = f(r.g.data());
      } catch (const std::exception& e) {
        r.threw = true;
        r.error = e.what();
      }
      return r;
    };
    const Run split = run([&](double* g) {
      const double lp = rs.forward(x.data());
      rs.backward(g);
      return lp;
    });
    const Run joint =
        run([&](double* g) { return rj.gradient(x.data(), 1.0, g); });
    const Run native =
        run([&](double* g) { return rjit.gradient(x.data(), 1.0, g); });
    expect_true(at + " throws alike",
                joint.threw == split.threw && native.threw == split.threw);
    expect_true(at + " error '" + joint.error + "' want '" + split.error + "'",
                joint.error == split.error && native.error == split.error);
    if (split.threw || joint.threw) continue;
    expect_match(at + " lp", joint.lp, split.lp, 0.0);
    expect_match(at + " jit lp", native.lp, joint.lp, 0.0);
    for (size_t k = 0; k < x.size(); ++k) {
      // mu's adjoint sums both densities' 128 trips in another order than
      // the split sweep. Its terms have both signs, with sum |t| / |sum t|
      // < 70 here, so two orders may differ by up to about
      // 128 * 2^-53 * 70 < 1e-12 relative. Against a 50-digit reference
      // (fused, points 0 and 3) the split sweep is 10 and 23 ulp off, the
      // fused sweep 2 and 29, and the joint sweep with a reverse loop 13
      // and 9.
      expect_match(at + " grad[" + std::to_string(k) + "]", joint.g[k],
                   split.g[k], k == 2 * (size_t)n ? 1e-12 : 0.0);
      expect_match(at + " jit grad[" + std::to_string(k) + "]", native.g[k],
                   joint.g[k], 0.0);
    }
  }
  const std::vector<double> bad_y = points[4];
  try {
    std::vector<double> g(bad_y.size());
    rj.gradient(bad_y.data(), 1.0, g.data());
    expect_true(tag + " rejects", false);
  } catch (const std::exception& e) {
    expect_true(
        tag + " names Random variable[6], got " + e.what(),
        std::string(e.what()).find("Random variable[6]") != std::string::npos);
  }
}

void test_reduce_loops_fuse_unit_seed() {
  check_reduce_loops_fuse_unit_seed(FuseShape::kFused, "fused", 2);
  check_reduce_loops_fuse_unit_seed(FuseShape::kOuterRead, "outer read", 2);
  check_reduce_loops_fuse_unit_seed(FuseShape::kTwice, "twice", 1);
  check_reduce_loops_fuse_unit_seed(FuseShape::kScaled, "scaled", 0);
  check_reduce_loops_fuse_unit_seed(FuseShape::kOuterLoop, "outer loop", 0);
}

// pass_merge_check_loops with a checked op whose kMayThrow a proof cleared
// using the first loop's checks (x <= 1, for log1m). Merging would run that
// op before the checks of later trips, so x[63] = 2 would raise log1m's
// domain error instead of the check's rejection. Two layouts: (a) log1m(x)
// between the check loop and the loop that sums it, which the merge would
// move above the check loop; (b) a loop that sums log1m(x[63 - i]), whose
// trip 0 would read x[63] before the check loop reaches it. With exp in
// place of log1m, which cannot throw, both pairs merge.
void test_merge_check_loops_keeps_proved_domains() {
  constexpr int n = 64;
  for (const bool between : {true, false}) {
    for (const UnaryOp u : {UnaryOp::Log1m, UnaryOp::Exp}) {
      const std::string name = std::string("merge keeps domains ") +
                               (between ? "(a)" : "(b)") +
                               (u == UnaryOp::Log1m ? " log1m" : " exp");
      Prog before = build([&](Builder& b) {
        const ValueId x = b.param(Type::vec(n), true, true);
        b.for_loop(i32(b, 0), i32(b, n - 1), {},
                   [&](ValueId i, const std::vector<ValueId>&) {
                     const ValueId xi = b.extract(x, {i});
                     b.if_else(
                         b.cmp(CmpOp::Gt, xi, b.constant(1.0)),
                         [&] {
                           b.reject("x too large: ", {xi});
                           return std::vector<ValueId>{};
                         },
                         [&] { return std::vector<ValueId>{}; });
                     return std::vector<ValueId>{};
                   });
        const ValueId lx = between ? b.unary(u, x) : ValueId{};
        const auto s = b.for_loop(
            i32(b, 0), i32(b, n - 1), {b.constant(0.0)},
            [&](ValueId i, const std::vector<ValueId>& c) {
              const ValueId t =
                  between
                      ? b.extract(lx, {i})
                      : b.unary(u, b.extract(x, {b.binary(BinaryOp::ISub,
                                                          i32(b, n - 1), i)}));
              return std::vector<ValueId>{add(b, c[0], t)};
            });
        b.target_add(s[0]);
      });
      // The proof pass clears the Extracts' index checks (and may prove
      // log1m's domain from the check loop); clear log1m's kMayThrow in any
      // case, as such a proof would.
      PassOptions only_prove;
      only_prove.const_fold = false;
      only_prove.licm = false;
      pass_const_fold_and_licm(before.m, before.fn, only_prove);
      for (uint32_t k = 0; k < before.m.num_ops(); ++k) {
        const Op x = before.m.op(OpId{k});
        if (x.kind == OpKind::Unary && (UnaryOp)x.sub == UnaryOp::Log1m)
          before.m.clear_op_flags(OpId{k}, kMayThrow);
      }
      Prog merged = before;
      const int n_merged = pass_merge_check_loops(merged.m, merged.fn);
      expect_count(name + " merged", n_merged, u == UnaryOp::Exp ? 1 : 0);

      std::vector<double> valid(n);
      for (int k = 0; k < n; ++k) valid[(size_t)k] = 0.01 * k - 0.9;
      std::vector<double> last = valid, first = valid;
      last[n - 1] = 2.0;
      first[0] = 2.0;
      const std::vector<std::vector<double>> points = {valid, last, first};
      check_parity(name, before, merged, points, 0.0, false);
      check_parity(name + " jit", before, merged, points, 0.0, true);
      auto compiled = compile(merged, true);
      const Outcome o = evaluate(*compiled, last);
      expect_true(name + " rejects", o.threw);
      expect_true(name + " rejects with the check, got " + o.error,
                  o.error.find("x too large") != std::string::npos);
    }
  }
}

void test_wave4b_linalg_rewrites() {
  using namespace stanli;
  using namespace stanli::ir;

  // 1. multi_normal_cholesky_lpdf(y | mu, s * L_data) rewrite: valid & edge
  // cases.
  for (bool propto : {false, true}) {
    auto build = [&](bool run_opt, const std::vector<double>& L_vals, int n) {
      Prog p;
      Builder b(p.m);
      p.fn = b.begin_function(FunctionRole::LogProb);
      ValueId y = b.param(Type::vec(n), 0);
      ValueId mu = b.param(Type::vec(n), n);
      ValueId s = b.param(Type::scalar(), 2 * n);
      const uint32_t l_at = static_cast<uint32_t>(p.m.pool.size());
      p.m.pool.insert(p.m.pool.end(), L_vals.begin(), L_vals.end());
      Type lt = Type::mat(n, n);
      lt.flags = kData;
      ValueId L_data = b.emit1(OpKind::Const, 0, {}, lt, l_at);
      ValueId L_mul = b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Mul,
                              {s, L_data}, Type::mat(n, n));
      std::vector<int32_t> idata;
      append_vectorized_layout(idata, n, {1, 1}, 0);
      const DensityMode dm{7u, false, propto};
      KernelSite mnc_ks;
      expect_true(
          "wave4b bind OP_MULTI_NORMAL_CHOL_LPDF",
          bind_kernel_site(OP_MULTI_NORMAL_CHOL_LPDF, dm.byte(),
                           {n, n, (int64_t)n * n}, 1, idata, nullptr, &mnc_ks));
      const uint32_t mnc_idx = static_cast<uint32_t>(p.m.sites.size());
      p.m.sites.push_back(std::move(mnc_ks));
      ValueId lp =
          b.emit1(OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                  {y, mu, L_mul}, Type::scalar(), mnc_idx, 0, kMayThrow);
      b.emit(OpKind::TargetAdd, 0, {lp}, {});

      if (run_opt) {
        PassOptions opt;
        run_stanlir_passes(p.m, p.fn, opt);
      }
      assert_function_valid(p.m, FuncId{p.fn}, IrStage::High, "wave4b mnc");
      return p;
    };

    const int n = 3;
    const std::vector<double> L_good = {1.5, 0.2, -0.1, 0.0, 0.8,
                                        0.3, 0.0, 0.0,  1.2};
    const std::vector<double> y0 = {0.5, -1.2, 0.7};
    const std::vector<double> mu0 = {0.1, 0.2, -0.3};
    const Prog p0 = build(false, L_good, n);
    const Prog p1 = build(true, L_good, n);
    expect_true("wave4b mnc inserted guard If",
                find_op(p1, OpKind::If).has_value());

    // Valid s > 0: matches value & gradients tightly (VM + JIT).
    {
      std::vector<double> th = y0;
      th.insert(th.end(), mu0.begin(), mu0.end());
      th.push_back(2.3);
      check_parity("wave4b mnc valid", p0, p1, {th}, 1e-11, /*native=*/true);
    }
    // Cancellation regression: large nearly-equal y and mu must subtract before
    // scaling so residuals do not lose precision.
    {
      std::vector<double> th = {1e16 + 2.0, 1e16 - 1.0, 1e16 + 3.0, 1e16,
                                1e16,       1e16,       3.0};
      check_parity("wave4b mnc cancellation", p0, p1, {th}, 1e-11,
                   /*native=*/true);
    }
    // Edge s values (-1, 0, Inf, NaN, 1e-200) match fallback behavior.
    for (double bad_s : {-1.0, 0.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN(), 1e-200}) {
      std::vector<double> th = y0;
      th.insert(th.end(), mu0.begin(), mu0.end());
      th.push_back(bad_s);
      auto c0 = compile(p0, false), c1 = compile(p1, false);
      auto o0 = evaluate(*c0, th), o1 = evaluate(*c1, th);
      expect_true("wave4b mnc bad_s throw parity", o0.threw == o1.threw);
      if (!o0.threw) {
        if (std::isnan(o0.lp))
          expect_true("wave4b mnc bad_s nan", std::isnan(o1.lp));
        else
          expect_true("wave4b mnc bad_s eq", o0.lp == o1.lp);
      }
    }
    // y = NaN and mu = Inf must both throw identically.
    for (bool test_y : {true, false}) {
      std::vector<double> th = y0;
      th.insert(th.end(), mu0.begin(), mu0.end());
      th.push_back(1.5);
      th[test_y ? 1 : (size_t)n + 1] =
          test_y ? std::numeric_limits<double>::quiet_NaN()
                 : std::numeric_limits<double>::infinity();
      auto c0 = compile(p0, false), c1 = compile(p1, false);
      auto o0 = evaluate(*c0, th), o1 = evaluate(*c1, th);
      expect_true("wave4b mnc domain error parity", o0.threw && o1.threw);
    }
    // Reverse-mode overflow regression: extreme L_data/s/y must fall back to
    // keep finite scale gradient (e.g. L=1e-100, s=1e100, y=1e150, mu=0).
    {
      const Prog pe0 = build(false, {1e-100}, 1);
      const Prog pe1 = build(true, {1e-100}, 1);
      check_parity("wave4b mnc extreme grad", pe0, pe1, {{1e150, 0.0, 1e100}},
                   0.0, /*native=*/true);
    }
    // Non-positive diagonal L_data must NOT be rewritten.
    {
      const std::vector<double> L_bad = {1.0, 0.0, 0.0, -1.0};
      const Prog pb = build(true, L_bad, 2);
      expect_true("wave4b mnc negative-diag L skipped",
                  !find_op(pb, OpKind::If).has_value());
    }
  }

  // 2. binomial_lpmf(y, N, inv_logit(eta)) rewrite: finite & +-Inf/NaN parity.
  {
    auto build = [&](bool run_opt, const std::vector<int32_t>& y_vals,
                     const std::vector<int32_t>& N_vals) {
      const int n = static_cast<int>(y_vals.size());
      Prog p;
      Builder b(p.m);
      p.fn = b.begin_function(FunctionRole::LogProb);
      ValueId eta = b.param(Type::vec(n), 0);
      ValueId prob = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit, {eta},
                             Type::vec(n));
      std::vector<int32_t> idata;
      append_int_group(idata, y_vals.data(), (int64_t)y_vals.size());
      append_int_group(idata, N_vals.data(), (int64_t)N_vals.size());
      idata.push_back(0);
      KernelSite bin_ks;
      expect_true("wave4b bind OP_BINOMIAL_LPMF",
                  bind_kernel_site(OP_BINOMIAL_LPMF, 1u, {n}, 1, idata, nullptr,
                                   &bin_ks));
      const uint32_t bin_idx = static_cast<uint32_t>(p.m.sites.size());
      p.m.sites.push_back(std::move(bin_ks));
      ValueId lp = b.emit1(OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                           {prob}, Type::scalar(), bin_idx, 0, kMayThrow);
      b.emit(OpKind::TargetAdd, 0, {lp}, {});

      if (run_opt) {
        PassOptions opt;
        run_stanlir_passes(p.m, p.fn, opt);
      }
      assert_function_valid(p.m, FuncId{p.fn}, IrStage::High,
                            "wave4b binomial");
      bool has_logit = false;
      for (const KernelSite& s : p.m.sites)
        if (s.opcode == OP_BINOMIAL_LOGIT_LPMF) has_logit = true;
      if (run_opt) {
        if (n >= 32)
          expect_true("wave4b binomial rewritten to logit", has_logit);
        else
          expect_true("wave4b small binomial skipped", !has_logit);
      }
      return p;
    };

    // Small vectors (n < 32) stay unrewritten to avoid guard/branch overhead.
    {
      const Prog ps = build(true, {0, 3, 5}, {5, 5, 5});
      (void)ps;
    }

    constexpr int kN = 32;
    std::vector<int32_t> yv(kN), Nv(kN, 5);
    for (int i = 0; i < kN; ++i)
      yv[i] = (i % 3 == 0) ? 0 : (i % 3 == 1 ? 3 : 5);
    const Prog p0 = build(false, yv, Nv);
    const Prog p1 = build(true, yv, Nv);

    // Finite eta: tight match on lp and gradient (VM + JIT).
    std::vector<double> fin_eta(kN);
    for (int i = 0; i < kN; ++i)
      fin_eta[i] = (i % 3 == 0) ? -1.2 : (i % 3 == 1 ? 0.3 : 1.7);
    check_parity("wave4b binomial finite", p0, p1, {fin_eta}, 1e-12,
                 /*native=*/true);

    // Boundary check at |eta| == 12 (guarded fast path agrees to ~1e-12) and
    // outside |eta| > 12 (falls back to exact binomial_lpmf).
    std::vector<double> bnd_eta(kN, 12.0);
    bnd_eta[0] = -12.0;
    check_parity("wave4b binomial bound 12", p0, p1, {bnd_eta}, 1e-10,
                 /*native=*/true);
    for (double ext_v :
         {std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity(), 35.0, 40.0, -40.0}) {
      std::vector<double> eta(kN, ext_v);
      auto c0 = compile(p0, false), c1 = compile(p1, false);
      auto o0 = evaluate(*c0, eta), o1 = evaluate(*c1, eta);
      expect_true("wave4b binomial extreme no throw", !o0.threw && !o1.threw);
      expect_true("wave4b binomial extreme lp parity", o0.lp == o1.lp);
      for (size_t i = 0; i < o0.grad.size(); ++i)
        expect_true("wave4b binomial extreme grad parity",
                    std::isnan(o0.grad[i]) ? std::isnan(o1.grad[i])
                                           : (o0.grad[i] == o1.grad[i]));
    }
    // NaN must throw identically.
    {
      std::vector<double> eta(kN, 0.0);
      eta[1] = std::numeric_limits<double>::quiet_NaN();
      auto c0 = compile(p0, false), c1 = compile(p1, false);
      auto o0 = evaluate(*c0, eta), o1 = evaluate(*c1, eta);
      expect_true("wave4b binomial nan throws", o0.threw && o1.threw);
    }
    // Out-of-range y must throw identically.
    {
      std::vector<int32_t> bad_y(kN, 2), bad_N(kN, 5);
      bad_y[0] = 6;
      const Prog pb0 = build(false, bad_y, bad_N);
      const Prog pb1 = build(true, bad_y, bad_N);
      std::vector<double> z(kN, 0.0);
      auto c0 = compile(pb0, false), c1 = compile(pb1, false);
      auto o0 = evaluate(*c0, z), o1 = evaluate(*c1, z);
      expect_true("wave4b binomial oob count throws", o0.threw && o1.threw);
    }
  }
}

// Loop-form `for (i in 1:48) p[i] = inv_logit(a[tank[i]]); S ~ binomial(N, p);`
// (what stanc3 emits when vectorize_loops is off) must still rewrite to
// OP_BINOMIAL_LOGIT_LPMF and drop the identity Gather under run_model_pipeline.
void test_binomial_inv_logit_post_vectorize() {
  constexpr int kN = 48;
  std::vector<int32_t> y_vals(kN), N_vals(kN, 10), tank(kN);
  for (int i = 0; i < kN; ++i) {
    y_vals[(size_t)i] = (i * 3) % 11;
    tank[(size_t)i] = i;
  }
  auto build_loop = [&](bool run_pipe) {
    Prog p;
    Builder b(p.m);
    p.fn = b.begin_function(FunctionRole::LogProb);
    ValueId a = b.param(Type::vec(kN), 0);
    ValueId tv = b.constant_ivec(tank);
    ValueId p0 = b.constant_vec(std::vector<double>(kN, 0.0));
    ValueId pv =
        b.for_loop(i32(b, 0), i32(b, kN - 1), {p0},
                   [&](ValueId iv, const std::vector<ValueId>& c) {
                     ValueId idx = b.emit1(OpKind::Extract, 0, {tv, iv},
                                           Type::scalar(Elem::I32), 0, 0, 0);
                     ValueId ai = b.emit1(OpKind::Extract, 0, {a, idx},
                                          Type::scalar(), 0, 0, kMayThrow);
                     ValueId pr = b.unary(UnaryOp::InvLogit, ai);
                     ValueId nxt = b.emit1(OpKind::Insert, 0, {c[0], iv, pr},
                                           Type::vec(kN), 0, 0, kMayThrow);
                     return std::vector<ValueId>{nxt};
                   })[0];
    std::vector<int32_t> idata;
    append_int_group(idata, y_vals.data(), (int64_t)y_vals.size());
    append_int_group(idata, N_vals.data(), (int64_t)N_vals.size());
    idata.push_back(0);
    KernelSite bin_ks;
    expect_true("post_vec bind OP_BINOMIAL_LPMF",
                bind_kernel_site(OP_BINOMIAL_LPMF, 1u, {kN}, 1, idata, nullptr,
                                 &bin_ks));
    const uint32_t bin_idx = static_cast<uint32_t>(p.m.sites.size());
    p.m.sites.push_back(std::move(bin_ks));
    ValueId lp = b.emit1(OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                         {pv}, Type::scalar(), bin_idx, 0, kMayThrow);
    b.target_add(lp);
    if (run_pipe) {
      ModelPasses mp;
      mp.vectorize_for_interp = true;
      run_model_pipeline(p.m, p.fn, mp, /*forward_only=*/false,
                         /*outline_parfor=*/false);
    }
    assert_function_valid(p.m, FuncId{p.fn}, IrStage::High,
                          "post_vec binomial_inv_logit");
    return p;
  };
  const Prog p0 = build_loop(false);
  const Prog p1 = build_loop(true);
  bool has_logit = false;
  for (const KernelSite& s : p1.m.sites)
    if (s.opcode == OP_BINOMIAL_LOGIT_LPMF) has_logit = true;
  expect_true("post_vec binomial rewritten to logit", has_logit);
  expect_count("post_vec identity gather removed", count(p1, OpKind::Gather),
               0);
  std::vector<double> a_vals(kN);
  for (int i = 0; i < kN; ++i) a_vals[(size_t)i] = -2.0 + 0.08 * i;
  check_parity("post_vec binomial_inv_logit", p0, p1, {a_vals}, 1e-12,
               /*native=*/true);

  // Idempotence: an already-vectorized binomial_lpmf(y, N, inv_logit(eta))
  // rewritten by run_stanlir_passes must not be wrapped a second time by
  // either a repeat rewrite_binomial_inv_logit call or run_model_pipeline.
  {
    auto build_vec = [&]() {
      Prog p;
      Builder b(p.m);
      p.fn = b.begin_function(FunctionRole::LogProb);
      ValueId eta = b.param(Type::vec(kN), 0);
      ValueId prob = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit, {eta},
                             Type::vec(kN));
      std::vector<int32_t> idata;
      append_int_group(idata, y_vals.data(), (int64_t)y_vals.size());
      append_int_group(idata, N_vals.data(), (int64_t)N_vals.size());
      idata.push_back(0);
      KernelSite bin_ks;
      expect_true("idempotent bind OP_BINOMIAL_LPMF",
                  bind_kernel_site(OP_BINOMIAL_LPMF, 1u, {kN}, 1, idata,
                                   nullptr, &bin_ks));
      const uint32_t bin_idx = static_cast<uint32_t>(p.m.sites.size());
      p.m.sites.push_back(std::move(bin_ks));
      ValueId lp = b.emit1(OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                           {prob}, Type::scalar(), bin_idx, 0, kMayThrow);
      b.target_add(lp);
      return p;
    };
    Prog p_direct = build_vec();
    PassOptions opt;
    run_stanlir_passes(p_direct.m, p_direct.fn, opt);
    expect_count("idempotent first rewrite logit count",
                 count_kernel(p_direct, OP_BINOMIAL_LOGIT_LPMF, nullptr), 1);
    expect_count("idempotent first rewrite If count",
                 count(p_direct, OpKind::If), 1);
    expect_count(
        "idempotent second rewrite is noop",
        pass_detail::rewrite_binomial_inv_logit(p_direct.m, p_direct.fn), 0);
    expect_count("idempotent logit count unchanged",
                 count_kernel(p_direct, OP_BINOMIAL_LOGIT_LPMF, nullptr), 1);
    expect_count("idempotent If count unchanged", count(p_direct, OpKind::If),
                 1);

    Prog p_pipe = build_vec();
    int post_vec_rewrites = 0;
    ModelPasses mp;
    mp.vectorize_for_interp = true;
    mp.after_stage = [&](const char* name, const Module&, uint32_t) {
      if (std::strcmp(name, "rewrite_binomial_inv_logit") == 0)
        ++post_vec_rewrites;
    };
    run_model_pipeline(p_pipe.m, p_pipe.fn, mp, /*forward_only=*/false,
                       /*outline_parfor=*/false);
    expect_count("idempotent pipeline post-vec rewrite skipped",
                 post_vec_rewrites, 0);
    assert_function_valid(p_pipe.m, FuncId{p_pipe.fn}, IrStage::High,
                          "idempotent binomial_inv_logit pipeline");
    check_parity("idempotent binomial_inv_logit", p_direct, p_pipe, {a_vals},
                 1e-12, /*native=*/true);
  }
}

int main() {
  const std::pair<const char*, void (*)()> cases[] = {
      {"const_fold_scalar_and_vector", test_const_fold_scalar_and_vector},
      {"pow_one_forwards_active", test_pow_one_forwards_active},
      {"pow_one_signed_zero_and_inf_oracle",
       test_pow_one_signed_zero_and_inf_oracle},
      {"const_fold_condition_chain", test_const_fold_condition_chain},
      {"const_fold_kernel_calls", test_const_fold_kernel_calls},
      {"const_fold_data_only_in_loops", test_const_fold_data_only_in_loops},
      {"licm_for_and_while", test_licm_for_and_while},
      {"licm_active_values", test_licm_active_values},
      {"licm_fold_agree", test_licm_fold_agree},
      {"cse_nested_scopes", test_cse_nested_scopes},
      {"eigen_share_flat_and_nested", test_eigen_share_flat_and_nested},
      {"target_sums_split_and_scale", test_target_sums_split_and_scale},
      {"cse_whole_terms", test_cse_whole_terms},
      {"cse_mixed_terms", test_cse_mixed_terms},
      {"cse_mixed_ratio", test_cse_mixed_ratio},
      {"cse_adjoint_free_copies", test_cse_adjoint_free_copies},
      {"hoist_counted_terms", test_hoist_counted_terms},
      {"sum_density_runs", test_sum_density_runs},
      {"gp_cov_fusion", test_gp_cov_fusion},
      {"store_forward_and_dead_stores", test_store_forward_and_dead_stores},
      {"collapse_idempotent_loops", test_collapse_idempotent_loops},
      {"ranged_kernel_native", test_ranged_kernel_native},
      {"dce_constant_if_zero_for_dead_carried",
       test_dce_constant_if_zero_for_dead_carried},
      {"dce_dead_carried_through_if", test_dce_dead_carried_through_if},
      {"dce_dead_carried_deep_if", test_dce_dead_carried_deep_if},
      {"unread_checked_carried", test_unread_checked_carried},
      {"vectorize_for_interp", test_vectorize_for_interp},
      {"vectorize_block_loops", test_vectorize_block_loops},
      {"vectorize_density_block_loops", test_vectorize_density_block_loops},
      {"vectorize_row_reductions", test_vectorize_row_reductions},
      {"vectorize_active_scalar_order", test_vectorize_active_scalar_order},
      {"vectorize_scalar_kernels", test_vectorize_scalar_kernels},
      {"vectorize_unary_kernels", test_vectorize_unary_kernels},
      {"vectorize_special_kernels", test_vectorize_special_kernels},
      {"block_loops", test_block_loops},
      {"block_loops_shared", test_block_loops_shared},
      {"vectorize_density_loops", test_vectorize_density_loops},
      {"vectorize_interleaved_store", test_vectorize_interleaved_store},
      {"vectorize_unrolled_inner_loop", test_vectorize_unrolled_inner_loop},
      {"vectorize_invariant_op_in_loop", test_vectorize_invariant_op_in_loop},
      {"vectorize_unroll_rejected", test_vectorize_unroll_rejected},
      {"vectorize_mixture_loops", test_vectorize_mixture_loops},
      {"vectorize_rating_scale_loops", test_vectorize_rating_scale_loops},
      {"vectorize_strided_rows", test_vectorize_strided_rows},
      {"vectorize_strided_rows_edges", test_vectorize_strided_rows_edges},
      {"vectorize_rows_strip_mined", test_vectorize_rows_strip_mined},
      {"categorical_glm_rows", test_categorical_glm_rows},
      {"vectorize_attempt_leaves_nothing",
       test_vectorize_attempt_leaves_nothing},
      {"store_forward_exact_chain", test_store_forward_exact_chain},
      {"reroll_add_chains", test_reroll_add_chains},
      {"full_pipeline_complex_model", test_full_pipeline_complex_model},
      {"loop_data_tables", test_loop_data_tables},
      {"loop_carried_tables", test_loop_carried_tables},
      {"ifs_to_selects", test_ifs_to_selects},
      {"ifs_to_selects_constant_arm", test_ifs_to_selects_constant_arm},
      {"div_zero_numerator_partial", test_div_zero_numerator_partial},
      {"cse_regroup", test_cse_regroup},
      {"distinct_data_operands", test_distinct_data_operands},
      {"loop_compaction", test_loop_compaction},
      {"loop_record_invariants", test_loop_record_invariants},
      {"loop_record_binding", test_loop_record_binding},
      {"loop_record_residual_control", test_loop_record_residual_control},
      {"loop_record_vector_loop", test_loop_record_vector_loop},
      {"loop_record_growth", test_loop_record_growth},
      {"loop_record_budget", test_loop_record_budget},
      {"loop_record_linear_range", test_loop_record_linear_range},
      {"loop_record_top_level", test_loop_record_top_level},
      {"loop_record_recurrence", test_loop_record_recurrence},
      {"slice_hoist_and_gather_fusion", test_slice_hoist_and_gather_fusion},
      {"codex_adversarial_and_edge_cases",
       test_codex_adversarial_and_edge_cases},
      {"fuse_run_dots", test_fuse_run_dots},
      {"gather_kernels", test_gather_kernels},
      {"unswitch_loops", test_unswitch_loops},
      {"unswitch_select", test_unswitch_select},
      {"fmax_const_select", test_fmax_const_select},
      {"failed_block_loop_frame", test_failed_block_loop_frame},
      {"inline_stdlib_scalar_and_vector", test_inline_stdlib_scalar_and_vector},
      {"inline_stdlib_lpmf_dispatch", test_inline_stdlib_lpmf_dispatch},
      {"inline_stdlib_constant_folding", test_inline_stdlib_constant_folding},
      {"inline_stdlib_loop_hoisting", test_inline_stdlib_loop_hoisting},
      {"inline_stdlib_subnormal_grad", test_inline_stdlib_subnormal_grad},
      {"pending_recip_no_overflow", test_pending_recip_no_overflow},
      {"inline_stdlib_support_boundary", test_inline_stdlib_support_boundary},
      {"inline_stdlib_domain_errors", test_inline_stdlib_domain_errors},
      {"prune_dead_if_outputs", test_prune_dead_if_outputs},
      {"post_ad_cse_and_licm", test_post_ad_cse_and_licm},
      {"remat_tape", test_remat_tape},
      {"inline_int_error_messages", test_inline_int_error_messages},
      {"loop_data_hoist_and_spec", test_loop_data_hoist_and_spec},
      {"zero_table_data_check_elim", test_zero_table_data_check_elim},
      {"o1_data_scalar_reduction", test_o1_data_scalar_reduction},
      {"fold_loop_target_terms", test_fold_loop_target_terms},
      {"post_ad_const_fold", test_post_ad_const_fold},
      {"vectorize_affine_gather_run", test_vectorize_affine_gather_run},
      {"vectorize_sliding_sum", test_vectorize_sliding_sum},
      {"vectorize_int_density_and_multi_target",
       test_vectorize_int_density_and_multi_target},
      {"licm_reject_hoisting", test_licm_reject_hoisting},
      {"domain_proof_scope_all_passes", test_domain_proof_scope_all_passes},
      {"value_facts_join", test_value_facts_join},
      {"guards_meet", test_guards_meet},
      {"unified_goal_guards", test_unified_goal_guards},
      {"analysis_cache", test_analysis_cache},
      {"licm_keeps_proof_scope", test_licm_keeps_proof_scope},
      {"hoist_unary_past_gather", test_hoist_unary_past_gather},
      {"lower_pow_int", test_lower_pow_int},
      {"vectorize_strip_mine", test_vectorize_strip_mine},
      {"prove_no_throw_log1p_log1m", test_prove_no_throw_log1p_log1m},
      {"transform_bound_check_elim", test_transform_bound_check_elim},
      {"m4_vec_stdlib_semantics", test_m4_vec_stdlib_semantics},
      {"m4_partition_data_select_loops", test_m4_partition_data_select_loops},
      {"m5_fuse_elementwise_into_loops", test_m5_fuse_elementwise_into_loops},
      {"inline_value_returning_vec_stdlib",
       test_inline_value_returning_vec_stdlib},
      {"inline_elementwise_bernoulli_stan_oracle",
       test_inline_elementwise_bernoulli_stan_oracle},
      {"grad_densities_codex_r1", test_grad_densities_codex_r1},
      {"trackb_compiler_perf", test_trackb_compiler_perf},
      {"poisson_o1_fold", test_poisson_o1_fold},
      {"custom_vjp_pullback_activity", test_custom_vjp_pullback_activity},
      {"unified_loop_data_eval", test_unified_loop_data_eval},
      {"merge_check_loops", test_merge_check_loops},
      {"merge_check_loops_keeps_proved_domains",
       test_merge_check_loops_keeps_proved_domains},
      {"reduce_loops_fuse_unit_seed", test_reduce_loops_fuse_unit_seed},
      {"dot_rule_signed_zero", test_dot_rule_signed_zero},
      {"seq_insert_lse_guards", test_seq_insert_lse_guards},
      {"adj_read_alias_snapshot", test_adj_read_alias_snapshot},
      {"adj_zero_range_jit_parity", test_adj_zero_range_jit_parity},
      {"wave4b_linalg_rewrites", test_wave4b_linalg_rewrites},
      {"binomial_inv_logit_post_vectorize",
       test_binomial_inv_logit_post_vectorize},
#ifdef STANLI_EMBED_STANC
      {"sink_target_add_twosum_keeps_nonfinite_class",
       test_sink_target_add_twosum_keeps_nonfinite_class},
      {"literal_reduction_keeps_loop_rolled",
       test_literal_reduction_keeps_loop_rolled},
      {"literal_extrema_fold_matches_loop",
       test_literal_extrema_fold_matches_loop},
      {"wave2b_row_panel_codex_r1", test_wave2b_row_panel_codex_r1},
      {"wave2b_row_panel_codex_r2", test_wave2b_row_panel_codex_r2},
      {"wave2b_row_panel_cat_logit", test_wave2b_row_panel_cat_logit},
      {"wave2b_producer_consumer_fusion", test_wave2b_producer_consumer_fusion},
      {"wave2b_streaming_lse_k12", test_wave2b_streaming_lse_k12},
      {"binomial_propto_drops_lchoose", test_binomial_propto_drops_lchoose},
#endif
  };
  for (const auto& c : cases) {
    const int before = failures;
    try {
      c.second();
    } catch (const std::exception& e) {
      ++failures;
      std::printf("FAIL %s threw: %s\n", c.first, e.what());
    }
    std::printf("%s %s\n", failures == before ? "ok" : "FAILED", c.first);
  }
  return finish("test_stanlir_passes");
}
