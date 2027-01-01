// Constant folding, identities, LICM, CSE, target-sum, unswitch, and algebraic
// StanLIR pass tests.
#include "stanlir_pass_test_helpers.hpp"

namespace stanli {
namespace ir {
namespace pass_detail {
int memo_distinct_loop_ops(Module& m, uint32_t fn_idx);
}  // namespace pass_detail
}  // namespace ir
}  // namespace stanli

namespace {

using namespace stanli;
using namespace stanli::ir;
using namespace stanli_pass_tests;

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
  if (!bind_kernel_site(OP_GAMMA_LCCDF, 0, {1, 1, 1}, 1, {}, nullptr, &site))
    throw std::logic_error("no OP_GAMMA_LCCDF kernel");
  for (bool bad : {false, true}) {
    const std::string tag = bad ? "throwing " : "";
    const Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const uint32_t s = b.add_site(site);
      const ValueId c = b.call_kernel(
          s, {b.constant(1.5), b.constant(2.0), b.constant(bad ? -1.0 : 1.0)},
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
    std::vector<double> cvals((size_t)size, 1.5);
    for (int j = 0; j < size; ++j) cvals[(size_t)j] += 0.01 * j;
    const ValueId cv = b.constant_vec(cvals);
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
        "ULP_MEASURE test_stanlir_passes_algebra licm_active_trips_%d "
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
    auto count_one_plus_z = [](const Module& m,
                               std::initializer_list<RegionId> rids) {
      std::vector<uint8_t> is_one(m.types.size(), 0);
      for (RegionId rid : rids)
        for (OpId oi : m.region(rid).ops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::Const && op.n_out == 1 &&
              m.pool[op.aux] == 1.0)
            is_one[m.out(op, 0).v] = 1;
        }
      int n = 0;
      for (RegionId rid : rids)
        for (OpId oi : m.region(rid).ops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::Binary && op.sub == (uint16_t)BinaryOp::Add &&
              op.n_in == 2 && (is_one[m.in(op, 0).v] || is_one[m.in(op, 1).v]))
            ++n;
        }
      return n;
    };
    Module ms = p.m;
    const AdResult ads = build_reverse_ad(ms, p.fn);
    const int split_adds = count_one_plus_z(
        ms, {ms.functions[ads.fwd_fn].body, ms.functions[ads.bwd_fn].body});
    expect_count("split Fwd+Bwd has duplicate Add(1.0, z)", split_adds, 2);

    Module mj = p.m;
    AdOptions opt;
    opt.joint = true;
    const AdResult adj = build_reverse_ad(mj, p.fn, opt);
    const RegionId fb_body = mj.functions[adj.fwdbwd_fn].body;
    // Fwd computes (1 + z) and Bwd of log1p(z) also needs (1 + z): Post-AD
    // CSE merges them so the duplicate Add(1.0, z) disappears (2 -> 1).
    expect_count("post_ad_cse merges duplicate Add(1.0, z)",
                 count_one_plus_z(mj, {fb_body}), 1);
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
    const ValueId ci0 = b.constant_i32(0);
    const ValueId ci1 = b.constant_i32(1);
    const ValueId ci2 = b.constant_i32(2);
    const ValueId ci5 = b.constant_i32(5);
    const ValueId ci19 = b.constant_i32(19);
    const ValueId y0 =
        b.emit1(OpKind::Insert, 0, {base, ci0, x}, Type::vec(20), 0);
    const ValueId y1 =
        b.emit1(OpKind::Insert, 0, {y0, ci1, b.binary(BinaryOp::Add, x, c1)},
                Type::vec(20), 0);
    const std::vector<ValueId> w_res = b.while_loop(
        {ci2, y1, ci0},
        [&](const std::vector<ValueId>& args) {
          ValueId keep = b.binary(BinaryOp::And, b.cmp(CmpOp::Eq, args[2], ci0),
                                  b.cmp(CmpOp::Lt, args[0], ci5));
          return std::make_pair(keep, args);
        },
        [&](const std::vector<ValueId>& args) {
          ValueId k_next = b.binary(BinaryOp::IAdd, args[0], ci1);
          ValueId cond = b.cmp(CmpOp::Eq, args[2], ci0);
          std::vector<ValueId> res = b.if_else(
              cond,
              [&]() -> std::vector<ValueId> {
                ValueId idx = b.binary(BinaryOp::ISub, k_next, ci1);
                ValueId ins_v = b.emit1(OpKind::Insert, 0, {args[1], idx, x},
                                        Type::vec(20), 0);
                return {ins_v, ci0};
              },
              [&]() -> std::vector<ValueId> { return {args[1], ci1}; });
          if (read_vec_next) {
            ValueId tail =
                b.emit1(OpKind::Extract, 0, {res[0], ci19}, Type::scalar());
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
        b.call_kernel(lse_id, {w_res_v, ci1, w_res_k}, {Type::scalar()})[0];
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

void test_logistic_log_identities() {
  auto count_unary = [](const Prog& p, UnaryOp u, uint32_t aux = 0,
                        bool check_aux = false) {
    int c = 0;
    for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
      const Op& op = p.m.op(oi);
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == u &&
          (!check_aux || op.aux == aux))
        ++c;
    }
    return c;
  };
  auto build_case = [&](int kind, bool vec, bool run_opt) {
    Prog p;
    const Type t = vec ? Type::vec(4) : Type::scalar();
    Builder b(p.m);
    p.fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(t, 0);
    auto make_const = [&](double v) {
      const uint32_t at = static_cast<uint32_t>(p.m.pool.size());
      p.m.pool.insert(p.m.pool.end(), vec ? 4u : 1u, v);
      Type ct = t;
      ct.flags = kData;
      return b.emit1(OpKind::Const, 0, {}, ct, at);
    };
    ValueId out;
    if (kind == 0) {
      // exp(log_inv_logit(x)) -> inv_logit(x)
      const ValueId li = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Table, {x},
                                 t, OP_LOG_INV_LOGIT);
      out = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Exp, {li}, t);
    } else if (kind == 1) {
      // log(inv_logit(x)) -> log_inv_logit(x)
      const ValueId il =
          b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit, {x}, t);
      out = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {il}, t);
    } else if (kind == 2) {
      // log1m(inv_logit(x)) -> log1m_inv_logit(x)
      const ValueId il =
          b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit, {x}, t);
      out = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {il}, t);
    } else if (kind == 3) {
      // log(1 - inv_logit(x)) -> log1m_inv_logit(x)
      const ValueId il =
          b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit, {x}, t);
      const ValueId c1 = make_const(1.0);
      const ValueId om =
          b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Sub, {c1, il}, t);
      out = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {om}, t);
    } else {
      // Negative test: log(2 - inv_logit(x)) must NOT fold.
      const ValueId il =
          b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit, {x}, t);
      const ValueId c2 = make_const(2.0);
      const ValueId tm =
          b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Sub, {c2, il}, t);
      out = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {tm}, t);
    }
    const ValueId lp = vec ? b.emit1(OpKind::Reduce, (uint16_t)ReduceOp::Sum,
                                     {out}, Type::scalar())
                           : out;
    b.emit(OpKind::TargetAdd, 0, {lp}, {});
    if (run_opt) {
      PassOptions opt;
      run_stanlir_passes(p.m, p.fn, opt);
    }
    assert_function_valid(p.m, FuncId{p.fn}, IrStage::High, "logistic_log");
    return p;
  };

  for (bool vec : {false, true}) {
    const std::vector<std::vector<double>> pts =
        vec ? std::vector<std::vector<double>>{{-10.0, -0.7, 0.0, 2.5},
                                               {-30.0, -1.5, 1.5, 10.0}}
            : std::vector<std::vector<double>>{
                  {-10.0}, {-0.7}, {0.0}, {2.5}, {10.0}};
    // kind 0: exp(log_inv_logit(x)) -> inv_logit(x)
    {
      const Prog p0 = build_case(0, vec, false), p1 = build_case(0, vec, true);
      expect_eq("exp(log_inv_logit) drops Exp",
                (double)count_unary(p1, UnaryOp::Exp), 0.0);
      expect_eq("exp(log_inv_logit) drops Table(log_inv_logit)",
                (double)count_unary(p1, UnaryOp::Table, OP_LOG_INV_LOGIT, true),
                0.0);
      expect_eq("exp(log_inv_logit) emits InvLogit",
                (double)count_unary(p1, UnaryOp::InvLogit), 1.0);
      check_parity("exp(log_inv_logit)", p0, p1, pts, 1e-12, /*native=*/true);
    }
    // kind 1: log(inv_logit(x)) stays untouched (finite tail x=-1000 yields
    // -inf).
    {
      const Prog p1 = build_case(1, vec, true);
      expect_eq("log(inv_logit) keeps Log",
                (double)count_unary(p1, UnaryOp::Log), 1.0);
      expect_eq("log(inv_logit) keeps InvLogit",
                (double)count_unary(p1, UnaryOp::InvLogit), 1.0);
      expect_eq("log(inv_logit) no Table(log_inv_logit)",
                (double)count_unary(p1, UnaryOp::Table, OP_LOG_INV_LOGIT, true),
                0.0);
    }
    // kind 2: log1m(inv_logit(x)) stays untouched (finite tail x=40 yields
    // -inf).
    {
      const Prog p1 = build_case(2, vec, true);
      expect_eq("log1m(inv_logit) keeps Log1m",
                (double)count_unary(p1, UnaryOp::Log1m), 1.0);
      expect_eq("log1m(inv_logit) keeps InvLogit",
                (double)count_unary(p1, UnaryOp::InvLogit), 1.0);
      expect_eq(
          "log1m(inv_logit) no Table(log1m_inv_logit)",
          (double)count_unary(p1, UnaryOp::Table, OP_LOG1M_INV_LOGIT, true),
          0.0);
    }
    // kind 3: log(1 - inv_logit(x)) stays untouched (finite tail x=40 yields
    // -inf).
    {
      const Prog p1 = build_case(3, vec, true);
      expect_eq("log(1 - inv_logit) keeps Log",
                (double)count_unary(p1, UnaryOp::Log), 1.0);
      expect_eq("log(1 - inv_logit) keeps InvLogit",
                (double)count_unary(p1, UnaryOp::InvLogit), 1.0);
      expect_eq(
          "log(1 - inv_logit) no Table(log1m_inv_logit)",
          (double)count_unary(p1, UnaryOp::Table, OP_LOG1M_INV_LOGIT, true),
          0.0);
    }
    // kind 4: negative test log(2 - inv_logit(x)) stays untouched.
    {
      const Prog p1 = build_case(4, vec, true);
      expect_eq("log(2 - inv_logit) keeps Log",
                (double)count_unary(p1, UnaryOp::Log), 1.0);
      expect_eq(
          "log(2 - inv_logit) no log1m_inv_logit",
          (double)count_unary(p1, UnaryOp::Table, OP_LOG1M_INV_LOGIT, true),
          0.0);
    }
  }

  // Scalar edge values: finite tails {30, 40, -1000}, +/-inf, and NaN.
  const double kInf = std::numeric_limits<double>::infinity();
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  for (int kind = 0; kind < 4; ++kind) {
    const Prog p0 = build_case(kind, false, false);
    const Prog p1 = build_case(kind, false, true);
    auto c0 = compile(p0, false), c1 = compile(p1, false);
    for (double x : {-1000.0, 30.0, 40.0, -kInf, kInf, kNaN}) {
      auto o0 = evaluate(*c0, {x}), o1 = evaluate(*c1, {x});
      expect_true("logistic edge throw parity", !o0.threw && !o1.threw);
      if (std::isnan(x)) {
        expect_true("logistic edge nan",
                    std::isnan(o0.lp) && std::isnan(o1.lp));
      } else if (kind == 0 && std::isfinite(x)) {
        expect_true("logistic edge close",
                    o0.lp == o1.lp || std::fabs(o0.lp - o1.lp) <= 1e-15);
      } else {
        expect_true("logistic edge eq", o0.lp == o1.lp);
      }
    }
  }
  {
    const Prog p1 = build_case(1, false, true);
    auto c1 = compile(p1, false);
    expect_true("log(inv_logit(-1000)) == -inf",
                evaluate(*c1, {-1000.0}).lp == -kInf);
  }
  for (int kind : {2, 3}) {
    const Prog p1 = build_case(kind, false, true);
    auto c1 = compile(p1, false);
    expect_true("log1m/log(1-inv_logit(40)) == -inf",
                evaluate(*c1, {40.0}).lp == -kInf);
  }
}

void test_scalarize_uniform_vectors() {
  // 1. Runtime rep_vector(0, N) + s -> log1p_exp / inv_logit / exp -> Extract
  // inside a For loop, with an explicit CheckIndex that must be preserved.
  const Prog before = build([](Builder& b) {
    const ValueId s1 = b.param(Type::scalar());
    const ValueId s2 = b.param(Type::scalar());
    const ValueId s3 = b.param(Type::scalar());
    const ValueId x = b.data(Type::vec(8), 0);
    const ValueId z = b.constant_vec(std::vector<double>(8, 0.0));
    const ValueId a1 = add(b, z, s1);
    const ValueId a2 = add(b, z, s2);
    const ValueId a3 = add(b, z, s3);
    const ValueId v1 = b.unary(UnaryOp::Log1pExp, a1);
    const ValueId v2 = b.unary(UnaryOp::InvLogit, a2);
    const ValueId v3 = b.unary(UnaryOp::Exp, a3);
    const ValueId acc = b.for_loop(
        i32(b, 0), i32(b, 7), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          b.check_index(i, 8);
          const ValueId e1 = b.extract(v1, {i});
          const ValueId e2 = b.extract(v2, {i});
          const ValueId e3 = b.extract(v3, {i});
          const ValueId xi = b.extract(x, {i});
          const ValueId term = mul(b, add(b, e1, e2), add(b, e3, xi));
          return std::vector<ValueId>{add(b, c[0], term)};
        })[0];
    b.target_add(acc);
  });
  Prog after = before;
  pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
  pass_dce_and_cleanup(after.m, after.fn);

  // All 3 uniform vectors and their Extracts vanish; CheckIndex stays intact.
  expect_true("uniform_vec check_index preserved",
              count(after, OpKind::CheckIndex) == 1);
  auto count_live_vec_unary = [](const Prog& p, bool only_exp = false) {
    int n = 0;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : p.m.region(r).ops) {
        const ir::Op op = p.m.op(oi);
        if (op.kind == OpKind::Unary && op.n_out == 1 &&
            (!only_exp || (UnaryOp)op.sub == UnaryOp::Exp) &&
            p.m.type(p.m.out(op, 0)).size() > 1)
          ++n;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(p.m.functions[p.fn].body);
    return n;
  };
  expect_count("uniform_vec vector unary ops eliminated",
               count_live_vec_unary(after), 0);
  // Only Extract(x, i) remains inside the loop.
  expect_count("uniform_vec extracts reduced to data extract",
               count(after, OpKind::Extract), 1);

  Prog b_data = before, a_data = after;
  const std::vector<double> xd = {0.1, -0.3, 0.7, 1.2, -0.5, 0.4, 0.9, -0.2};
  b_data.m.data_pool = xd;
  a_data.m.data_pool = xd;
  check_parity("scalarize_uniform_vectors loop", b_data, a_data,
               {{0.5, -0.2, 0.3}, {-1.5, 0.8, -0.4}, {2.0, -2.0, 0.1}});

  // 2. Empty N == 0 vector guard: throwing Log(Broadcast(th)) must NOT
  // materialize a scalar Log that would spuriously throw for th < 0.
  const Prog empty_before = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId bv =
        b.emit1(OpKind::Broadcast, 0, {th}, Type::vec(0), 0, 0, 0);
    const ValueId lv = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {bv},
                               Type::vec(0), 0, 0, kMayThrow);
    b.target_add(b.reduce(ReduceOp::Sum, lv));
  });
  Prog empty_after = empty_before;
  pass_const_fold_and_licm(empty_after.m, empty_after.fn, PassOptions{});
  pass_dce_and_cleanup(empty_after.m, empty_after.fn);
  int scalar_log = 0;
  for (OpId oi :
       empty_after.m.region(empty_after.m.functions[empty_after.fn].body).ops) {
    const ir::Op op = empty_after.m.op(oi);
    if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log &&
        op.n_out == 1 &&
        empty_after.m.type(empty_after.m.out(op, 0)).size() == 1)
      ++scalar_log;
  }
  expect_count("empty N==0 throwing Log not scalarized", scalar_log, 0);
  auto ec = compile(empty_after, false);
  const Outcome eo = evaluate(*ec, {-2.0});
  expect_true("empty N==0 negative param does not throw",
              !eo.threw && !eo.threw_double);

  // 3. Inactive elementwise Binary consumer reads uniform vector via its scalar
  // representative with exact 0-ULP parity.
  const Prog bin_before = build([](Builder& b) {
    const ValueId ds = b.data(Type::scalar(), 6);
    const ValueId x = b.data(Type::vec(6), 0);
    const ValueId z = b.constant_vec(std::vector<double>(6, 0.0));
    const ValueId ev = b.unary(UnaryOp::Exp, add(b, z, ds));
    b.target_add(b.reduce(ReduceOp::Sum, mul(b, x, ev)));
  });
  Prog bin_after = bin_before;
  pass_const_fold_and_licm(bin_after.m, bin_after.fn, PassOptions{});
  pass_dce_and_cleanup(bin_after.m, bin_after.fn);
  expect_count("binary consumer uniform exp vectorized op gone",
               count_live_vec_unary(bin_after, /*only_exp=*/true), 0);
  Prog bb = bin_before, ba = bin_after;
  const std::vector<double> xd7 = {0.2, -0.4, 0.6, -0.8, 1.0, 0.3, 0.4};
  bb.m.data_pool = xd7;
  ba.m.data_pool = xd7;
  check_parity("scalarize_uniform_vectors inactive binary", bb, ba, {{}});

  // 4. [P1 regression] Copy alias sharing a deferred recipe must materialize
  // exactly one scalar op (never overwrite after[def_oi] and break SSA).
  const Prog alias_before = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId bv =
        b.emit1(OpKind::Broadcast, 0, {th}, Type::vec(4), 0, 0, 0);
    const ValueId ev = b.unary(UnaryOp::Exp, bv);
    const ValueId cv = b.emit1(OpKind::Copy, 0, {ev}, Type::vec(4), 0, 0, 0);
    const ValueId acc = b.for_loop(
        i32(b, 0), i32(b, 3), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          return std::vector<ValueId>{
              add(b, c[0], add(b, b.extract(ev, {i}), b.extract(cv, {i})))};
        })[0];
    b.target_add(acc);
  });
  Prog alias_after = alias_before;
  pass_const_fold_and_licm(alias_after.m, alias_after.fn, PassOptions{});
  pass_dce_and_cleanup(alias_after.m, alias_after.fn);
  assert_function_valid(alias_after.m, FuncId{alias_after.fn}, IrStage::High,
                        "uniform_vec_alias");
  expect_count("alias vector exp eliminated",
               count_live_vec_unary(alias_after, /*only_exp=*/true), 0);
  check_parity("scalarize_uniform_vectors copy alias", alias_before,
               alias_after, {{0.3}, {-1.2}});

  // 5. [P2 regression] Active Binary operand scalarization must NOT sum lane
  // adjoints before multiplying by exp(-700), which would turn a finite
  // gradient (19719.4) into inf for x = [1e308, 1e308], theta = -700.
  const Prog ovf_before = build([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId x = b.data(Type::vec(2), 0);
    const ValueId bv =
        b.emit1(OpKind::Broadcast, 0, {th}, Type::vec(2), 0, 0, 0);
    const ValueId ev = b.unary(UnaryOp::Exp, bv);
    b.target_add(b.reduce(ReduceOp::Sum, mul(b, x, ev)));
  });
  Prog ovf_after = ovf_before;
  pass_const_fold_and_licm(ovf_after.m, ovf_after.fn, PassOptions{});
  pass_dce_and_cleanup(ovf_after.m, ovf_after.fn);
  ovf_after.m.data_pool = {1e308, 1e308};
  Prog ovf_b = ovf_before;
  ovf_b.m.data_pool = {1e308, 1e308};
  expect_count("active binary overflow guard keeps vec exp",
               count_live_vec_unary(ovf_after, /*only_exp=*/true), 1);
  auto oc0 = compile(ovf_b, false);
  auto oc1 = compile(ovf_after, false);
  const Outcome oo0 = evaluate(*oc0, {-700.0});
  const Outcome oo1 = evaluate(*oc1, {-700.0});
  expect_true("active binary overflow finite",
              std::isfinite(oo0.lp) && std::isfinite(oo1.lp) &&
                  std::isfinite(oo0.grad.at(0)) &&
                  std::isfinite(oo1.grad.at(0)));
  expect_match("active binary overflow lp", oo1.lp, oo0.lp, 0.0);
  expect_match("active binary overflow grad", oo1.grad.at(0), oo0.grad.at(0),
               0.0);
}

void test_scalarize_extracted_ops() {
  auto count_vec_bin_or_gather = [](const Prog& p) {
    int c = 0;
    for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
      const Op op = p.m.op(oi);
      if ((op.kind == OpKind::Binary || op.kind == OpKind::Gather) &&
          op.n_out == 1 && p.m.type(p.m.out(op, 0)).size() > 1)
        ++c;
    }
    return c;
  };
  auto count_vec_bin_or_gather_all = [](const Prog& p) {
    int c = 0;
    for (uint32_t i = 0; i < p.m.num_ops(); ++i) {
      const Op op = p.m.op(OpId{i});
      if ((op.kind == OpKind::Binary || op.kind == OpKind::Gather) &&
          op.n_out == 1 && p.m.type(p.m.out(op, 0)).size() > 1)
        ++c;
    }
    return c;
  };

  // 1. Active Extract(Sub(a, Gather(m, GatherRun(tbl, s))), 0) collapses all
  //    3 vector ops to scalar Extracts + scalar Sub with 0-ULP parity.
  const Prog sratio_before = build([](Builder& b) {
    const ValueId a = b.param(Type::vec(3));
    const ValueId m = b.param(Type::vec(6));
    const ValueId tbl = b.constant_ivec({0, 2, 4, 1, 3, 5});
    const ValueId s = i32(b, 3);
    const ValueId idx = b.emit1(OpKind::Gather, 0, {tbl, s},
                                Type::vec(3, Elem::I32), 0, kGatherRun, 0);
    const ValueId g =
        b.emit1(OpKind::Gather, 0, {m, idx}, Type::vec(3), 0, 0, kMayThrow);
    const ValueId d = b.binary(BinaryOp::Sub, a, g);
    b.target_add(b.extract(d, {i32(b, 0)}));
  });
  Prog sratio_after = sratio_before;
  pass_forward_stores_and_inplace(sratio_after.m, sratio_after.fn,
                                  PassOptions{});
  pass_dce_and_cleanup(sratio_after.m, sratio_after.fn);
  assert_function_valid(sratio_after.m, FuncId{sratio_after.fn}, IrStage::High,
                        "scalarize_extracted_ops_sratio");
  expect_count("all vector binary and gather ops eliminated",
               count_vec_bin_or_gather(sratio_after), 0);
  check_parity("scalarize_extracted_ops sratio chain", sratio_before,
               sratio_after,
               {{0.5, -1.2, 0.7, 0.1, 0.2, 0.3, -0.4, 0.8, 1.1},
                {-2.0, 0.3, 1.5, 1.2, -0.9, 0.4, 0.7, -0.6, 0.2}});

  // 2. Multiple extracts with duplicate index {0, 2, 0} deduplicate scalar
  //    ops and eliminate the vector Binary.
  const Prog dup_before = build([](Builder& b) {
    const ValueId a = b.param(Type::vec(3));
    const ValueId c = b.param(Type::vec(3));
    const ValueId d = b.binary(BinaryOp::Sub, a, c);
    const ValueId e0 = b.extract(d, {i32(b, 0)});
    const ValueId e2 = b.extract(d, {i32(b, 2)});
    const ValueId e0b = b.extract(d, {i32(b, 0)});
    b.target_add(add(b, add(b, e0, e2), e0b));
  });
  Prog dup_after = dup_before;
  pass_forward_stores_and_inplace(dup_after.m, dup_after.fn, PassOptions{});
  pass_dce_and_cleanup(dup_after.m, dup_after.fn);
  assert_function_valid(dup_after.m, FuncId{dup_after.fn}, IrStage::High,
                        "scalarize_extracted_ops_dup");
  expect_count("dup vector sub eliminated", count_vec_bin_or_gather(dup_after),
               0);
  int scalar_subs = 0;
  for (OpId oi :
       dup_after.m.region(dup_after.m.functions[dup_after.fn].body).ops) {
    const Op op = dup_after.m.op(oi);
    if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Sub &&
        op.n_out == 1 && dup_after.m.type(dup_after.m.out(op, 0)).size() == 1)
      ++scalar_subs;
  }
  expect_count("dup extract emits 2 unique scalar subs", scalar_subs, 2);
  check_parity("scalarize_extracted_ops dup", dup_before, dup_after,
               {{1.0, 2.0, 3.0, -0.5, 0.25, 4.0}});

  // 3. Mixed use (Extract + Reduce Sum) must NOT scalarize.
  const Prog mix_before = build([](Builder& b) {
    const ValueId a = b.param(Type::vec(3));
    const ValueId c = b.constant_vec({1.0, 2.0, 3.0});
    const ValueId d = b.binary(BinaryOp::Sub, a, c);
    b.target_add(add(b, b.extract(d, {i32(b, 0)}), b.reduce(ReduceOp::Sum, d)));
  });
  Prog mix_after = mix_before;
  pass_forward_stores_and_inplace(mix_after.m, mix_after.fn, PassOptions{});
  pass_dce_and_cleanup(mix_after.m, mix_after.fn);
  expect_count("mixed use keeps vector sub", count_vec_bin_or_gather(mix_after),
               1);

  // 4. Cross-region Extract must NOT scalarize.
  const Prog xreg_before = build([](Builder& b) {
    const ValueId a = b.param(Type::vec(3));
    const ValueId c = b.constant_vec({1.0, 2.0, 3.0});
    const ValueId cond = b.data(Type::scalar(Elem::I1), 0);
    const ValueId d = b.binary(BinaryOp::Sub, a, c);
    const ValueId r = b.if_else(
        cond, [&]() { return std::vector<ValueId>{b.extract(d, {i32(b, 0)})}; },
        [&]() { return std::vector<ValueId>{b.constant(0.0)}; })[0];
    b.target_add(r);
  });
  Prog xreg_after = xreg_before;
  pass_forward_stores_and_inplace(xreg_after.m, xreg_after.fn, PassOptions{});
  pass_dce_and_cleanup(xreg_after.m, xreg_after.fn);
  expect_count("cross-region extract keeps vector sub",
               count_vec_bin_or_gather(xreg_after), 1);

  // 5. Out-of-bounds constant index table in throwing Gather must NOT
  //    scalarize and MUST still throw even though only lane 0 is extracted.
  const Prog oob_before = build([](Builder& b) {
    const ValueId m = b.param(Type::vec(4));
    const ValueId tbl = b.constant_ivec({0, 99, 1});
    const ValueId g =
        b.emit1(OpKind::Gather, 0, {m, tbl}, Type::vec(3), 0, 0, kMayThrow);
    b.target_add(b.extract(g, {i32(b, 0)}));
  });
  Prog oob_after = oob_before;
  pass_forward_stores_and_inplace(oob_after.m, oob_after.fn, PassOptions{});
  pass_dce_and_cleanup(oob_after.m, oob_after.fn);
  expect_count("oob gather not scalarized",
               count_vec_bin_or_gather_all(oob_after), 1);
  auto oc = compile(oob_after, false);
  const Outcome oo = evaluate(*oc, {1.0, 2.0, 3.0, 4.0});
  expect_true("oob gather still throws", oo.threw || oo.threw_double);

  // 6. Throwing Binary (IDiv with kMayThrow) must NOT scalarize.
  const Prog idiv_before = build([](Builder& b) {
    const ValueId a = b.constant_ivec({10, 20});
    const ValueId d = b.constant_ivec({2, 0});
    const ValueId q = b.emit1(OpKind::Binary, (uint16_t)BinaryOp::IDiv, {a, d},
                              Type::vec(2, Elem::I32), 0, 0, kMayThrow);
    const ValueId e0 = b.extract(q, {i32(b, 0)});
    b.target_add(b.emit1(OpKind::Cast, (uint16_t)CastOp::ToF64, {e0},
                         Type::scalar(), 0, 0, 0));
  });
  Prog idiv_after = idiv_before;
  pass_forward_stores_and_inplace(idiv_after.m, idiv_after.fn, PassOptions{});
  pass_dce_and_cleanup(idiv_after.m, idiv_after.fn);
  expect_count("throwing idiv not scalarized",
               count_vec_bin_or_gather(idiv_after), 1);

  // 7. Active multi-lane scalar broadcast must preserve exact ascending
  //    adjoint accumulation order (y = [1e16, -1e16, 1] * x at x = 0 -> grad
  //    1).
  const Prog bcast_before = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId w = b.constant_vec({1e16, -1e16, 1.0});
    const ValueId y = mul(b, w, x);
    b.target_add(b.extract(y, {i32(b, 0)}));
    b.target_add(b.extract(y, {i32(b, 1)}));
    b.target_add(b.extract(y, {i32(b, 2)}));
  });
  Prog bcast_after = bcast_before;
  pass_forward_stores_and_inplace(bcast_after.m, bcast_after.fn, PassOptions{});
  pass_dce_and_cleanup(bcast_after.m, bcast_after.fn);
  expect_count("multi-lane broadcast mul not scalarized",
               count_vec_bin_or_gather(bcast_after), 1);
  for (bool native : {false, true}) {
    auto c0 = compile(bcast_before, native);
    auto c1 = compile(bcast_after, native);
    const Outcome o0 = evaluate(*c0, {0.0});
    const Outcome o1 = evaluate(*c1, {0.0});
    expect_match(
        native ? "broadcast cancel jit grad" : "broadcast cancel interp grad",
        o1.grad.at(0), o0.grad.at(0), 0.0);
    expect_match(native ? "broadcast cancel jit exact 1"
                        : "broadcast cancel interp exact 1",
                 o1.grad.at(0), 1.0, 0.0);
  }

  // 8. Duplicate-index Gather emits in ascending lane order so reverse AD
  //    accumulates in descending lane order (matching AdjAccum::Scatter with
  //    kDescending). Verify both [1e16, -1e16, 1] (0.0) and [1, 1e16, -1e16]
  //    (1.0) match the un-transformed Gather bit-for-bit in interp and JIT.
  for (bool rev : {false, true}) {
    const Prog gdup_before = build([rev](Builder& b) {
      const ValueId x = b.param(Type::vec(1));
      const ValueId idx = b.constant_ivec({0, 0, 0});
      const ValueId g =
          b.emit1(OpKind::Gather, 0, {x, idx}, Type::vec(3), 0, 0, kMayThrow);
      const ValueId c0 = b.constant(rev ? 1.0 : 1e16);
      const ValueId c1 = b.constant(rev ? 1e16 : -1e16);
      const ValueId c2 = b.constant(rev ? -1e16 : 1.0);
      b.target_add(mul(b, c0, b.extract(g, {i32(b, 0)})));
      b.target_add(mul(b, c1, b.extract(g, {i32(b, 1)})));
      b.target_add(mul(b, c2, b.extract(g, {i32(b, 2)})));
    });
    Prog gdup_after = gdup_before;
    pass_forward_stores_and_inplace(gdup_after.m, gdup_after.fn, PassOptions{});
    pass_dce_and_cleanup(gdup_after.m, gdup_after.fn);
    expect_count("dup-index gather chain scalarized",
                 count_vec_bin_or_gather(gdup_after), 0);
    for (bool native : {false, true}) {
      auto c0 = compile(gdup_before, native);
      auto c1 = compile(gdup_after, native);
      const Outcome o0 = evaluate(*c0, {0.0});
      const Outcome o1 = evaluate(*c1, {0.0});
      expect_match(native ? "gather dup cancel jit grad"
                          : "gather dup cancel interp grad",
                   o1.grad.at(0), o0.grad.at(0), 0.0);
    }
  }

  // 9. [P1 regression] Non-linear Binary ops (e.g. Div) whose discarded lane
  //    pullback can produce 0 * inf = NaN must NOT be scalarized.
  const Prog div_before = build([](Builder& b) {
    const ValueId a = b.param(Type::vec(2));
    const ValueId d = b.constant_vec({1.0, 0.0});
    const ValueId q = b.binary(BinaryOp::Div, a, d);
    b.target_add(b.extract(q, {i32(b, 0)}));
  });
  Prog div_after = div_before;
  pass_forward_stores_and_inplace(div_after.m, div_after.fn, PassOptions{});
  pass_dce_and_cleanup(div_after.m, div_after.fn);
  expect_count("elementwise div keeps vector op",
               count_vec_bin_or_gather(div_after), 1);
  for (bool native : {false, true}) {
    auto c0 = compile(div_before, native);
    auto c1 = compile(div_after, native);
    const Outcome o0 = evaluate(*c0, {2.0, 3.0});
    const Outcome o1 = evaluate(*c1, {2.0, 3.0});
    expect_match(native ? "div jit grad[0]" : "div interp grad[0]",
                 o1.grad.at(0), 1.0, 0.0);
    expect_true(native ? "div jit grad[1] nan" : "div interp grad[1] nan",
                std::isnan(o0.grad.at(1)) && std::isnan(o1.grad.at(1)));
  }

  const Prog bdiv_before = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId d = b.constant_vec({1.0, 0.0});
    const ValueId q = b.binary(BinaryOp::Div, x, d);
    b.target_add(b.extract(q, {i32(b, 0)}));
  });
  Prog bdiv_after = bdiv_before;
  pass_forward_stores_and_inplace(bdiv_after.m, bdiv_after.fn, PassOptions{});
  pass_dce_and_cleanup(bdiv_after.m, bdiv_after.fn);
  expect_count("broadcast div keeps vector op",
               count_vec_bin_or_gather(bdiv_after), 1);
  for (bool native : {false, true}) {
    auto c0 = compile(bdiv_before, native);
    auto c1 = compile(bdiv_after, native);
    const Outcome o0 = evaluate(*c0, {2.0});
    const Outcome o1 = evaluate(*c1, {2.0});
    expect_true(native ? "bdiv jit grad nan" : "bdiv interp grad nan",
                std::isnan(o0.grad.at(0)) && std::isnan(o1.grad.at(0)));
  }
}

void test_memo_distinct_loop_ops() {
  // Mirror pass_bounds clearing kMayThrow on proven-in-bounds Extract ops.
  auto clear_extract_may_throw = [](Prog& p) {
    for (uint32_t oi = 0; oi < p.m.num_ops(); ++oi) {
      if (p.m.op(OpId{oi}).kind == OpKind::Extract)
        p.m.clear_op_flags(OpId{oi}, kMayThrow);
    }
  };
  auto count_kind_in_for = [](const Prog& p, OpKind kind, int sub) {
    int count = 0;
    for (uint32_t oi = 0; oi < p.m.num_ops(); ++oi) {
      const Op op = p.m.op(OpId{oi});
      if (op.kind != OpKind::For || op.n_regions != 1) continue;
      for (OpId boi : p.m.region(op.region_id(0)).ops) {
        const Op bop = p.m.op(boi);
        if (bop.kind == kind && (sub < 0 || bop.sub == sub)) ++count;
      }
    }
    return count;
  };
  auto check_parity = [&](const Prog& before, const Prog& after,
                          const std::vector<double>& x, const char* label,
                          double tol = 1e-12) {
    for (bool native : {false, true}) {
      bool ran0 = false, ran1 = false;
      auto c0 = compile(before, native, &ran0);
      auto c1 = compile(after, native, &ran1);
      if (native && jit_available()) {
        expect_true(std::string(label) + " before jit ran", ran0);
        expect_true(std::string(label) + " after jit ran", ran1);
      }
      const Outcome o0 = evaluate(*c0, x);
      const Outcome o1 = evaluate(*c1, x);
      expect_match(std::string(label) + (native ? " jit lp" : " interp lp"),
                   o1.lp, o0.lp, tol);
      for (size_t i = 0; i < x.size(); ++i)
        expect_match(std::string(label) +
                         (native ? " jit grad[" : " interp grad[") +
                         std::to_string(i) + "]",
                     o1.grad.at(i), o0.grad.at(i), tol);
    }
  };

  // (a) Lbeta(phi, y[i]) with 40 trips and 4 distinct values -> hoisted.
  std::vector<double> y40(40);
  for (int i = 0; i < 40; ++i)
    y40[(size_t)i] = 1.0 + static_cast<double>(i % 4);
  const Prog lbeta_before = build([&](Builder& b) {
    const ValueId phi = b.param(Type::scalar());
    const ValueId y = b.constant_vec(y40);
    b.for_loop(
        i32(b, 0), i32(b, 39), {}, [&](ValueId i, const std::vector<ValueId>&) {
          b.target_add(b.binary(BinaryOp::Lbeta, phi, b.extract(y, {i})));
          return std::vector<ValueId>{};
        });
  });
  Prog lbeta_after = lbeta_before;
  clear_extract_may_throw(lbeta_after);
  expect_count(
      "lbeta memo fires",
      pass_detail::memo_distinct_loop_ops(lbeta_after.m, lbeta_after.fn), 1);
  pass_dce_and_cleanup(lbeta_after.m, lbeta_after.fn);
  expect_count(
      "lbeta removed from loop",
      count_kind_in_for(lbeta_after, OpKind::Binary, (int)BinaryOp::Lbeta), 0);
  check_parity(lbeta_before, lbeta_after, {2.5}, "lbeta_memo");

  // (b) Log(phi + y[i]) with 40 trips and 4 distinct values -> hoisted.
  const Prog log_before = build([&](Builder& b) {
    const ValueId phi = b.param(Type::scalar());
    const ValueId y = b.constant_vec(y40);
    b.for_loop(
        i32(b, 0), i32(b, 39), {}, [&](ValueId i, const std::vector<ValueId>&) {
          b.target_add(b.unary(UnaryOp::Log, add(b, phi, b.extract(y, {i}))));
          return std::vector<ValueId>{};
        });
  });
  Prog log_after = log_before;
  clear_extract_may_throw(log_after);
  expect_count("log memo fires",
               pass_detail::memo_distinct_loop_ops(log_after.m, log_after.fn),
               1);
  pass_dce_and_cleanup(log_after.m, log_after.fn);
  expect_count("log removed from loop",
               count_kind_in_for(log_after, OpKind::Unary, (int)UnaryOp::Log),
               0);
  check_parity(log_before, log_after, {3.0}, "log_memo");

  // (c) All-constant Unary(Lgamma, y[i]) is NOT memoized (avoid indirection).
  const Prog c_before = build([&](Builder& b) {
    const ValueId phi = b.param(Type::scalar());
    const ValueId y = b.constant_vec(y40);
    b.for_loop(i32(b, 0), i32(b, 39), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 b.target_add(
                     add(b, phi, b.unary(UnaryOp::Lgamma, b.extract(y, {i}))));
                 return std::vector<ValueId>{};
               });
  });
  Prog c_after = c_before;
  clear_extract_may_throw(c_after);
  expect_count("all-const unary skipped",
               pass_detail::memo_distinct_loop_ops(c_after.m, c_after.fn), 0);

  // (d) M == 1 collapses directly to scalar without Extract rank lookup.
  const std::vector<double> yconst(40, 2.0);
  const Prog m1_before = build([&](Builder& b) {
    const ValueId phi = b.param(Type::scalar());
    const ValueId y = b.constant_vec(yconst);
    b.for_loop(
        i32(b, 0), i32(b, 39), {}, [&](ValueId i, const std::vector<ValueId>&) {
          b.target_add(b.binary(BinaryOp::Lbeta, phi, b.extract(y, {i})));
          return std::vector<ValueId>{};
        });
  });
  Prog m1_after = m1_before;
  clear_extract_may_throw(m1_after);
  expect_count("m1 memo fires",
               pass_detail::memo_distinct_loop_ops(m1_after.m, m1_after.fn), 1);
  pass_dce_and_cleanup(m1_after.m, m1_after.fn);
  expect_count("m1 has no extract left in loop",
               count_kind_in_for(m1_after, OpKind::Extract, -1), 0);
  check_parity(m1_before, m1_after, {2.5}, "m1_memo");

  // (e) Signed zero (-0.0 vs +0.0) stays distinct for Atan2(phi, y[i]).
  std::vector<double> ysz(40);
  for (int i = 0; i < 40; ++i) ysz[(size_t)i] = (i % 2 == 0) ? 0.0 : -0.0;
  const Prog sz_before = build([&](Builder& b) {
    const ValueId phi = b.param(Type::scalar());
    const ValueId y = b.constant_vec(ysz);
    b.for_loop(
        i32(b, 0), i32(b, 39), {}, [&](ValueId i, const std::vector<ValueId>&) {
          b.target_add(b.binary(BinaryOp::Atan2, b.extract(y, {i}), phi));
          return std::vector<ValueId>{};
        });
  });
  Prog sz_after = sz_before;
  clear_extract_may_throw(sz_after);
  expect_count("signed zero memo fires",
               pass_detail::memo_distinct_loop_ops(sz_after.m, sz_after.fn), 1);
  pass_dce_and_cleanup(sz_after.m, sz_after.fn);
  check_parity(sz_before, sz_after, {-1.0}, "signed_zero_memo");
  {
    auto c1 = compile(sz_after, false);
    const Outcome o1 = evaluate(*c1, {-1.0});
    expect_match("signed zero lp cancels to 0", o1.lp, 0.0, 1e-12);
  }

  // (f) Sibling If branches with identical rank patterns must not share
  // rank vectors across branches (verifier dominance check).
  const Prog dom_before = build([&](Builder& b) {
    const ValueId phi = b.param(Type::scalar());
    const ValueId y = b.constant_vec(y40);
    const ValueId cond = b.cmp(CmpOp::Gt, phi, b.constant(0.0));
    b.if_else(
        cond,
        [&]() {
          b.for_loop(
              i32(b, 0), i32(b, 39), {},
              [&](ValueId i, const std::vector<ValueId>&) {
                b.target_add(b.binary(BinaryOp::Lbeta, phi, b.extract(y, {i})));
                return std::vector<ValueId>{};
              });
          return std::vector<ValueId>{};
        },
        [&]() {
          const ValueId nphi = b.unary(UnaryOp::Neg, phi);
          b.for_loop(i32(b, 0), i32(b, 39), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       b.target_add(
                           b.binary(BinaryOp::Lbeta, nphi, b.extract(y, {i})));
                       return std::vector<ValueId>{};
                     });
          return std::vector<ValueId>{};
        });
  });
  Prog dom_after = dom_before;
  clear_extract_may_throw(dom_after);
  expect_count("sibling if loops memoized",
               pass_detail::memo_distinct_loop_ops(dom_after.m, dom_after.fn),
               2);
  pass_dce_and_cleanup(dom_after.m, dom_after.fn);
  check_parity(dom_before, dom_after, {2.5}, "dom_memo_then");
  check_parity(dom_before, dom_after, {-2.5}, "dom_memo_else");

  // (g) Loop with a Reject after the candidate op must not hoist.
  const Prog rej_before = build([&](Builder& b) {
    const ValueId phi = b.param(Type::scalar());
    const ValueId y = b.constant_vec(y40);
    b.for_loop(
        i32(b, 0), i32(b, 39), {}, [&](ValueId i, const std::vector<ValueId>&) {
          b.target_add(b.binary(BinaryOp::Lbeta, phi, b.extract(y, {i})));
          b.if_else(
              b.cmp(CmpOp::Lt, phi, b.constant(0.0)),
              [&]() {
                b.reject("bad");
                return std::vector<ValueId>{};
              },
              [&]() { return std::vector<ValueId>{}; });
          return std::vector<ValueId>{};
        });
  });
  Prog rej_after = rej_before;
  clear_extract_may_throw(rej_after);
  // Also verify raw un-proven kMayThrow Extract skips hoisting.
  Prog throw_after = lbeta_before;
  expect_count(
      "loop with kMayThrow extract skipped",
      pass_detail::memo_distinct_loop_ops(throw_after.m, throw_after.fn), 0);
  expect_count("loop with post-op reject skipped",
               pass_detail::memo_distinct_loop_ops(rej_after.m, rej_after.fn),
               0);

  // (h) Preliminary binary op preserves kDivSafeGrouping (zero numerator over
  // subnormal denominator must yield grad=0, not -Inf*0=NaN).
  for (bool multi : {false, true}) {
    std::vector<double> ydiv(40, 0.0);
    if (multi)
      for (int i = 1; i < 40; i += 2) ydiv[(size_t)i] = -0.0;
    const Prog div_before = build([&](Builder& b) {
      const ValueId phi = b.param(Type::scalar());
      const ValueId y = b.constant_vec(ydiv);
      b.for_loop(i32(b, 0), i32(b, 39), {},
                 [&](ValueId i, const std::vector<ValueId>&) {
                   const ValueId q = b.binary(BinaryOp::Div, b.extract(y, {i}),
                                              phi, /*law=*/kDivSafeGrouping);
                   b.target_add(b.unary(UnaryOp::Exp, q));
                   return std::vector<ValueId>{};
                 });
    });
    Prog div_after = div_before;
    clear_extract_may_throw(div_after);
    expect_count(multi ? "div law memo fires M>1" : "div law memo fires M=1",
                 pass_detail::memo_distinct_loop_ops(div_after.m, div_after.fn),
                 1);
    pass_dce_and_cleanup(div_after.m, div_after.fn);
    check_parity(div_before, div_after, {1e-310},
                 multi ? "div_safe_subnormal_m2" : "div_safe_subnormal_m1",
                 0.0);
  }

  // (i) Hoisted table producers stamp kRequiresCompensatedAdjoint so M>1
  // indexed adjoint accumulation does not lose precision under cancellation.
  std::vector<double> y256(256);
  std::vector<double> w256(256, 0.0);
  for (int i = 0; i < 256; ++i)
    y256[(size_t)i] = 1.0 + static_cast<double>(i % 4);
  w256[0] = 1e16;
  w256[4] = 0.5;
  w256[8] = -1e16;
  const Prog comp_before = build([&](Builder& b) {
    const ValueId phi = b.param(Type::scalar());
    const ValueId y = b.constant_vec(y256);
    const ValueId w = b.constant_vec(w256);
    b.for_loop(i32(b, 0), i32(b, 255), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId v =
                     b.unary(UnaryOp::Log, add(b, phi, b.extract(y, {i})));
                 b.target_add(mul(b, v, b.extract(w, {i})));
                 return std::vector<ValueId>{};
               });
  });
  Prog comp_after = comp_before;
  clear_extract_may_throw(comp_after);
  expect_count("comp memo fires",
               pass_detail::memo_distinct_loop_ops(comp_after.m, comp_after.fn),
               1);
  pass_dce_and_cleanup(comp_after.m, comp_after.fn);
  // Exact derivative at phi=1, y[0]=1 is 0.5 / (1 + 1) = 0.25.
  for (bool native : {false, true}) {
    bool ran = false;
    auto c1 = compile(comp_after, native, &ran);
    if (native && jit_available()) expect_true("comp after jit ran", ran);
    const Outcome o1 = evaluate(*c1, {1.0});
    expect_match(native ? "comp jit grad" : "comp interp grad", o1.grad.at(0),
                 0.25, 1e-12);
  }
}

void test_fold_dyn_views_chained_and_effects() {
  // 1) Chained 3-view folding: a = DynView(base, 1, 2); b = DynView(a, 0, 2);
  //    c = DynView(b, 0, 2) must collapse cleanly to a single DynView(base, 1,
  //    2) with zero dangling SSA defs, valid IR, and exact value/grad parity.
  {
    Prog base = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(4));
      const ValueId a = b.dyn_view(th, i32(b, 1), i32(b, 2), Elem::F64);
      const ValueId bv = b.dyn_view(a, i32(b, 0), i32(b, 2), Elem::F64);
      const ValueId c = b.dyn_view(bv, i32(b, 0), i32(b, 2), Elem::F64);
      const ValueId s0 = b.dyn_load(c, {i32(b, 0)});
      const ValueId s1 = b.dyn_load(c, {i32(b, 1)});
      b.target_add(add(b, s0, mul(b, b.constant(3.0), s1)));
    });
    Prog opt = base;
    PassOptions po;
    pass_const_fold_and_licm(opt.m, opt.fn, po);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "chained 3-view fold valid");
    expect_count("chained 3-view collapses to 1 DynView",
                 count(opt, OpKind::DynView), 1);
    check_parity("chained 3-view parity", base, opt,
                 {{1.0, 2.0, 3.0, 4.0}, {-0.5, 1.25, -2.5, 0.75}});
  }

  // 2) Untaken If branch: OOB inner DynView must NOT be dropped when its sole
  //    use is inside an untaken branch.
  {
    Prog base = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(4));
      const ValueId x0 = b.extract(th, {i32(b, 0)});
      const ValueId a = b.dyn_view(th, i32(b, 10), i32(b, 1), Elem::F64);
      b.if_else(
          b.cmp(CmpOp::Gt, x0, b.constant(100.0)),
          [&]() {
            const ValueId bv = b.dyn_view(a, i32(b, 0), i32(b, 1), Elem::F64);
            b.target_add(b.dyn_load(bv, {i32(b, 0)}));
            return std::vector<ValueId>{};
          },
          [&]() {
            b.target_add(x0);
            return std::vector<ValueId>{};
          });
    });
    Prog opt = base;
    PassOptions po;
    pass_const_fold_and_licm(opt.m, opt.fn, po);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "untaken-if inner DynView valid");
    expect_count("untaken-if preserves outer DynView",
                 count(opt, OpKind::DynView), 2);
    auto co = compile(opt);
    const Outcome oo = evaluate(*co, {1.0, 2.0, 3.0, 4.0});
    expect_true("untaken-if still throws OOB from outer DynView", oo.threw);
  }

  // 3) Zero-trip For loop: OOB inner DynView must NOT be dropped when its sole
  //    use is inside a zero-trip loop.
  {
    Prog base = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(4));
      const ValueId x0 = b.extract(th, {i32(b, 0)});
      const ValueId a = b.dyn_view(th, i32(b, 10), i32(b, 1), Elem::F64);
      const ValueId hi = b.select(b.cmp(CmpOp::Gt, x0, b.constant(100.0)),
                                  i32(b, 1), i32(b, 0));
      b.for_loop(i32(b, 1), hi, {}, [&](ValueId, const std::vector<ValueId>&) {
        const ValueId bv = b.dyn_view(a, i32(b, 0), i32(b, 1), Elem::F64);
        b.target_add(b.dyn_load(bv, {i32(b, 0)}));
        return std::vector<ValueId>{};
      });
      b.target_add(x0);
    });
    Prog opt = base;
    PassOptions po;
    pass_const_fold_and_licm(opt.m, opt.fn, po);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "zero-trip-for inner DynView valid");
    expect_count("zero-trip-for preserves outer DynView",
                 count(opt, OpKind::DynView), 2);
    auto co = compile(opt);
    const Outcome oo = evaluate(*co, {1.0, 2.0, 3.0, 4.0});
    expect_true("zero-trip-for still throws OOB from outer DynView", oo.threw);
  }

  // 4) Intervening throwing/effectful op: OOB inner DynView before Reject must
  //    NOT be moved past the Reject (effect ordering preserved).
  {
    Prog base = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(4));
      const ValueId a = b.dyn_view(th, i32(b, 10), i32(b, 1), Elem::F64);
      b.reject("sentinel_after_a");
      const ValueId bv = b.dyn_view(a, i32(b, 0), i32(b, 1), Elem::F64);
      b.target_add(b.dyn_load(bv, {i32(b, 0)}));
    });
    Prog opt = base;
    PassOptions po;
    pass_const_fold_and_licm(opt.m, opt.fn, po);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "intervening-reject inner DynView valid");
    expect_count("intervening-reject preserves inner DynView",
                 count(opt, OpKind::DynView), 2);
    auto co = compile(opt);
    const Outcome oo = evaluate(*co, {1.0, 2.0, 3.0, 4.0});
    expect_true("intervening-reject throws DynView OOB before sentinel",
                oo.threw && oo.error.find("DynView range out of bounds") !=
                                std::string::npos);
  }

  // 5) Wide F64 flat offset on DynView: valid offset works with exact gradient,
  //    and 2^32 (4294967296.0) throws OOB instead of wrapping modulo 2^32 to 0.
  {
    Prog ok_p = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(4));
      const ValueId off =
          b.binary(BinaryOp::Mul, b.cast(CastOp::ToF64, i32(b, 1)),
                   b.cast(CastOp::ToF64, i32(b, 2)));
      const ValueId v = b.dyn_view(th, off, i32(b, 2), Elem::F64);
      b.target_add(add(b, b.dyn_load(v, {i32(b, 0)}),
                       mul(b, b.constant(5.0), b.dyn_load(v, {i32(b, 1)}))));
    });
    assert_function_valid(ok_p.m, FuncId{ok_p.fn}, IrStage::High,
                          "wide f64 DynView offset valid");
    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(ok_p, native, &ran);
      if (native && jit_available())
        expect_true("wide f64 DynView jit ran", ran);
      const Outcome o = evaluate(*c, {1.0, 2.0, 3.0, 4.0});
      expect_true(
          native ? "wide f64 DynView jit ok" : "wide f64 DynView interp ok",
          !o.threw);
      expect_match("wide f64 DynView lp", o.lp, 3.0 + 5.0 * 4.0, 1e-12);
      expect_match("wide f64 DynView g[0]", o.grad.at(0), 0.0, 1e-12);
      expect_match("wide f64 DynView g[2]", o.grad.at(2), 1.0, 1e-12);
      expect_match("wide f64 DynView g[3]", o.grad.at(3), 5.0, 1e-12);
    }

    Prog wrap_p = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(4));
      const ValueId off =
          b.binary(BinaryOp::Mul, b.cast(CastOp::ToF64, i32(b, 65536)),
                   b.cast(CastOp::ToF64, i32(b, 65536)));
      const ValueId v = b.dyn_view(th, off, i32(b, 1), Elem::F64);
      b.target_add(b.dyn_load(v, {i32(b, 0)}));
    });
    assert_function_valid(wrap_p.m, FuncId{wrap_p.fn}, IrStage::High,
                          "wide f64 2^32 DynView offset valid");
    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(wrap_p, native, &ran);
      if (native && jit_available())
        expect_true("wide f64 2^32 DynView jit ran", ran);
      const Outcome o = evaluate(*c, {1.0, 2.0, 3.0, 4.0});
      expect_true(native ? "wide f64 2^32 jit throws OOB (no wrap)"
                         : "wide f64 2^32 interp throws OOB (no wrap)",
                  o.threw && o.error.find("DynView range out of bounds") !=
                                 std::string::npos);
    }

    // Exact 2^53 + 1 rounds down to 2^53 in F64; strict < 2^53 rejects it.
    Prog edge53_p = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(4));
      const ValueId prod =
          b.binary(BinaryOp::Mul, b.cast(CastOp::ToF64, i32(b, 8388608)),
                   b.cast(CastOp::ToF64, i32(b, 1073741824)));
      const ValueId off =
          b.binary(BinaryOp::Add, prod, b.cast(CastOp::ToF64, i32(b, 1)));
      const ValueId v = b.dyn_view(th, off, i32(b, 1), Elem::F64);
      b.target_add(b.dyn_load(v, {i32(b, 0)}));
    });
    assert_function_valid(edge53_p.m, FuncId{edge53_p.fn}, IrStage::High,
                          "wide f64 2^53+1 DynView offset valid");
    for (bool native : {false, true}) {
      bool ran = false;
      auto c = compile(edge53_p, native, &ran);
      if (native && jit_available())
        expect_true("wide f64 2^53+1 DynView jit ran", ran);
      const Outcome o = evaluate(*c, {1.0, 2.0, 3.0, 4.0});
      expect_true(native ? "wide f64 2^53+1 jit rejects non-exact offset"
                         : "wide f64 2^53+1 interp rejects non-exact offset",
                  o.threw && o.error.find("not a finite exact integer") !=
                                 std::string::npos);
    }

    // 6) Descriptor-level flat F64 offset boundary matrix:
    //    - 2^53 - 1 (exact integer -> range OOB, NOT non-exact)
    //    - exact 2^53 (rejected as non-exact since strict < 2^53)
    //    - -0.0 (exact 0 -> succeeds and reads element 0)
    //    - fractional 1.5, +Inf, NaN (rejected as non-exact)
    const auto test_f64_offset = [&](const std::string& label, double off_val,
                                     bool expect_ok,
                                     const std::string& expect_err) {
      Prog p = build([&](Builder& b) {
        const ValueId th = b.param(Type::vec(4));
        const ValueId off = b.constant(off_val);
        const ValueId v = b.dyn_view(th, off, i32(b, 1), Elem::F64);
        b.target_add(b.dyn_load(v, {i32(b, 0)}));
      });
      assert_function_valid(p.m, FuncId{p.fn}, IrStage::High,
                            ("f64 offset " + label).c_str());
      for (bool native : {false, true}) {
        bool ran = false;
        auto c = compile(p, native, &ran);
        if (native && jit_available())
          expect_true("f64 offset " + label + " jit ran", ran);
        const Outcome o = evaluate(*c, {1.25, 2.5, 3.75, 5.0});
        const std::string tag =
            "f64 offset " + label + (native ? " jit" : " interp");
        if (expect_ok) {
          expect_true(tag + " succeeds (" + o.error + ")", !o.threw);
          expect_match(tag + " lp", o.lp, 1.25, 1e-12);
          expect_match(tag + " g[0]", o.grad.at(0), 1.0, 1e-12);
        } else {
          expect_true(tag + " throws " + expect_err + " (got: " + o.error + ")",
                      o.threw && o.error.find(expect_err) != std::string::npos);
        }
      }
    };
    test_f64_offset("2^53-1", 9007199254740991.0, false,
                    "DynView range out of bounds");
    test_f64_offset("2^53", 9007199254740992.0, false,
                    "not a finite exact integer");
    test_f64_offset("-0.0", -0.0, true, "");
    test_f64_offset("1.5", 1.5, false, "not a finite exact integer");
    test_f64_offset("+Inf", kInf, false, "not a finite exact integer");
    test_f64_offset("NaN", kNaN, false, "not a finite exact integer");
  }
}

}  // namespace

int main() {
  return run_pass_cases(
      "test_stanlir_passes_algebra",
      {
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
          {"licm_reject_hoisting", test_licm_reject_hoisting},
          {"cse_nested_scopes", test_cse_nested_scopes},
          {"eigen_share_flat_and_nested", test_eigen_share_flat_and_nested},
          {"target_sums_split_and_scale", test_target_sums_split_and_scale},
          {"cse_whole_terms", test_cse_whole_terms},
          {"cse_mixed_terms", test_cse_mixed_terms},
          {"cse_mixed_ratio", test_cse_mixed_ratio},
          {"cse_adjoint_free_copies", test_cse_adjoint_free_copies},
          {"cse_regroup", test_cse_regroup},
          {"hoist_counted_terms", test_hoist_counted_terms},
          {"sum_density_runs", test_sum_density_runs},
          {"gp_cov_fusion", test_gp_cov_fusion},
          {"ifs_to_selects", test_ifs_to_selects},
          {"ifs_to_selects_constant_arm", test_ifs_to_selects_constant_arm},
          {"div_zero_numerator_partial", test_div_zero_numerator_partial},
          {"unswitch_loops", test_unswitch_loops},
          {"unswitch_select", test_unswitch_select},
          {"fmax_const_select", test_fmax_const_select},
          {"lower_pow_int", test_lower_pow_int},
          {"dot_rule_signed_zero", test_dot_rule_signed_zero},
          {"seq_insert_lse_guards", test_seq_insert_lse_guards},
          {"post_ad_cse_and_licm", test_post_ad_cse_and_licm},
          {"post_ad_const_fold", test_post_ad_const_fold},
          {"fold_loop_target_terms", test_fold_loop_target_terms},
          {"o1_data_scalar_reduction", test_o1_data_scalar_reduction},
          {"poisson_o1_fold", test_poisson_o1_fold},
          {"wave4b_linalg_rewrites", test_wave4b_linalg_rewrites},
          {"logistic_log_identities", test_logistic_log_identities},
          {"scalarize_uniform_vectors", test_scalarize_uniform_vectors},
          {"scalarize_extracted_ops", test_scalarize_extracted_ops},
          {"memo_distinct_loop_ops", test_memo_distinct_loop_ops},
          {"fold_dyn_views_chained_and_effects",
           test_fold_dyn_views_chained_and_effects},
      });
}
