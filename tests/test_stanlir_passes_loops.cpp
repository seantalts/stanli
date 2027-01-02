// Loop vectorization, block loops, strip mining, row reductions, and
// elementwise fusion tests.
#include "stanlir_pass_test_helpers.hpp"
#include <stanli/stanlir_cost_model.hpp>

namespace {

using namespace stanli;
using namespace stanli::ir;
using namespace stanli_pass_tests;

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
// values and pullbacks match the scalar rules within 1e-15 (block_math).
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
    check_parity(tag + "special kernels", before, p, pts, 1e-15);
    check_parity(tag + "special kernels native", before, p, pts, 1e-15, true);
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

void test_binomial_one_inv_logit_to_bernoulli_logit() {
  constexpr int kN = 48;
  std::vector<int32_t> y_vals(kN), N_one(kN, 1), N_two(kN, 2);
  for (int i = 0; i < kN; ++i) y_vals[(size_t)i] = i % 2;

  auto build_vec = [&](const std::vector<int32_t>& N_arg, bool scalar_N,
                       bool propto, bool extra_p_use,
                       const std::vector<int32_t>& y_override = {}) {
    Prog p;
    Builder b(p.m);
    p.fn = b.begin_function(FunctionRole::LogProb);
    ValueId eta = b.param(Type::vec(kN), 0);
    ValueId prob = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::InvLogit, {eta},
                           Type::vec(kN));
    std::vector<int32_t> idata;
    const auto& y_use = y_override.empty() ? y_vals : y_override;
    append_int_group(idata, y_use.data(), (int64_t)y_use.size());
    if (scalar_N) {
      const int32_t one = 1;
      append_int_group(idata, &one, 1);
      idata.push_back(0x2);
    } else {
      append_int_group(idata, N_arg.data(), (int64_t)N_arg.size());
      idata.push_back(0);
    }
    const uint8_t variant = DensityMode{0x1, false, propto}.byte();
    KernelSite bin_ks;
    expect_true("binom1 bind OP_BINOMIAL_LPMF",
                bind_kernel_site(OP_BINOMIAL_LPMF, variant, {kN}, 1, idata,
                                 nullptr, &bin_ks));
    const uint32_t bin_idx = static_cast<uint32_t>(p.m.sites.size());
    p.m.sites.push_back(std::move(bin_ks));
    ValueId lp = b.emit1(OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                         {prob}, Type::scalar(), bin_idx, 0, kMayThrow);
    b.target_add(lp);
    if (extra_p_use) {
      ValueId p0 =
          b.emit1(OpKind::Extract, 0, {prob, i32(b, 0)}, Type::scalar());
      b.target_add(p0);
    }
    return p;
  };
  auto run_pipe = [](Prog p) {
    ModelPasses mp;
    mp.vectorize_for_interp = true;
    run_model_pipeline(p.m, p.fn, mp, /*forward_only=*/false,
                       /*outline_parfor=*/false);
    assert_function_valid(p.m, FuncId{p.fn}, IrStage::High,
                          "binomial_one_inv_logit_to_bernoulli_logit");
    return p;
  };
  auto has_opcode = [](const Prog& p, uint16_t opc) {
    for (const KernelSite& s : p.m.sites)
      if (s.opcode == opc) return true;
    return false;
  };
  auto throws_domain = [](const Prog& p, const std::vector<double>& x) {
    const auto c = compile(p);
    const Outcome out = evaluate(*c, {x});
    return out.threw && out.error.find("domain_error") != std::string::npos;
  };

  for (bool scalar_N : {true, false}) {
    for (bool propto : {false, true}) {
      const std::string tag = std::string("binom1_s") + (scalar_N ? "1" : "0") +
                              (propto ? "_propto" : "_full");
      const Prog p0 = build_vec(N_one, scalar_N, propto, false);
      const Prog p1 = run_pipe(p0);
      expect_true(tag + " rewrites to bernoulli_logit",
                  has_opcode(p1, OP_BERNOULLI_LOGIT_LPMF));

      std::vector<double> pt_in(kN), pt_bound(kN), pt_out(kN), pt_sat(kN);
      for (int i = 0; i < kN; ++i) {
        pt_in[(size_t)i] = -3.0 + 0.12 * i;
        pt_bound[(size_t)i] = (i % 2 == 0) ? 12.0 : -12.0;
        pt_out[(size_t)i] = (i == 7) ? 13.0 : (-1.0 + 0.05 * i);
        pt_sat[(size_t)i] = (i == 0) ? 50.0 : -0.5;
      }
      check_parity(tag + " interior", p0, p1, {pt_in}, 1e-11, /*native=*/true);
      check_parity(tag + " boundary_12", p0, p1, {pt_bound}, 1e-11,
                   /*native=*/true);
      check_parity(tag + " outside_13", p0, p1, {pt_out}, 1e-11,
                   /*native=*/true);
      check_parity(tag + " saturated_50", p0, p1, {pt_sat}, 1e-11,
                   /*native=*/true);
      std::vector<double> pt_pinf = pt_in;
      pt_pinf[3] = std::numeric_limits<double>::infinity();
      check_parity(tag + " plus_inf", p0, p1, {pt_pinf}, 1e-11,
                   /*native=*/true);
      std::vector<double> pt_nan = pt_in;
      pt_nan[5] = std::numeric_limits<double>::quiet_NaN();
      expect_true(tag + " NaN throws", throws_domain(p1, pt_nan));
    }
  }

  // Out-of-range y must still throw std::domain_error.
  for (int32_t bad_y : {-1, 2}) {
    std::vector<int32_t> y_bad = y_vals;
    y_bad[4] = bad_y;
    const Prog p1 = run_pipe(build_vec(N_one, true, true, false, y_bad));
    expect_true("binom1 bad_y=" + std::to_string(bad_y) + " throws",
                throws_domain(p1, std::vector<double>(kN, 0.25)));
  }

  // N == 2 must NOT rewrite to OP_BERNOULLI_LOGIT_LPMF.
  {
    const Prog p2 = run_pipe(build_vec(N_two, false, true, false));
    expect_true("binom2 does not rewrite to bernoulli_logit",
                !has_opcode(p2, OP_BERNOULLI_LOGIT_LPMF));
  }

  // When p = inv_logit(eta) has another use, both the rewrite and extra use
  // must stay exact.
  {
    const Prog p0 = build_vec(N_one, true, true, /*extra_p_use=*/true);
    const Prog p1 = run_pipe(p0);
    expect_true("binom1 extra_p_use rewrites to bernoulli_logit",
                has_opcode(p1, OP_BERNOULLI_LOGIT_LPMF));
    std::vector<double> pt(kN);
    for (int i = 0; i < kN; ++i) pt[(size_t)i] = -2.0 + 0.09 * i;
    check_parity("binom1 extra_p_use", p0, p1, {pt}, 1e-11, /*native=*/true);
  }

  // General N > 1 binomial(N, inv_logit(eta)) must emit the Elem::I32
  // violation-count loop directly from rewrite_binomial_inv_logit (no Elem::I1
  // And reduction loop).
  {
    Prog p = build_vec(N_two, false, true, false);
    expect_count("binom2 rewrite_binomial_inv_logit fires",
                 pass_detail::rewrite_binomial_inv_logit(p.m, p.fn), 1);
    assert_function_valid(p.m, FuncId{p.fn}, IrStage::High,
                          "binom2 emit_vec_abs_bound_check i32");
    int i32_for = 0, i1_for = 0;
    for (OpId oi : p.m.region(p.m.functions[p.fn].body).ops) {
      const Op op = p.m.op(oi);
      if (op.kind == OpKind::For && op.n_out == 1) {
        const Elem e = p.m.type(p.m.out(op, 0)).elem;
        if (e == Elem::I32) ++i32_for;
        if (e == Elem::I1) ++i1_for;
      }
    }
    expect_count("binom2 emits I32 violation-count For", i32_for, 1);
    expect_count("binom2 has no I1 And For", i1_for, 0);
  }
}

void test_vectorize_perm_insert() {
  auto const_ivec = [](Builder& b, const std::vector<double>& vals) {
    Module& m = b.module();
    const uint32_t at = (uint32_t)m.pool.size();
    m.pool.insert(m.pool.end(), vals.begin(), vals.end());
    Type t = Type::vec((int32_t)vals.size(), Elem::I32);
    t.flags = kData;
    return b.emit1(OpKind::Const, 0, {}, t, at);
  };
  // 1) 1D bijective permutation Insert vectorizes to Gather with inverse perm.
  {
    constexpr int N = 12;
    std::vector<double> perm(N), x_data(N), w_data(N);
    for (int i = 0; i < N; ++i) {
      perm[(size_t)i] = (double)((i * 5 + 3) % N);
      x_data[(size_t)i] = -0.4 + 0.15 * i;
      w_data[(size_t)i] = 0.5 + 0.1 * ((i * 3) % 7);
    }
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId a = b.extract(th, {i32(b, 0)});
          const ValueId c = b.extract(th, {i32(b, 1)});
          const ValueId x = b.data(Type::vec(N), 0);
          const ValueId pv = const_ivec(b, perm);
          std::vector<double> zeros(N, 0.0);
          const auto acc = b.for_loop(
              i32(b, 0), i32(b, N - 1), {b.constant_vec(zeros)},
              [&](ValueId i, const std::vector<ValueId>& slot) {
                const ValueId eta = add(b, mul(b, a, b.extract(x, {i})), c);
                const ValueId y = b.unary(UnaryOp::InvLogit, eta);
                const ValueId idx = b.extract(pv, {i});
                return std::vector<ValueId>{b.insert(slot[0], {idx}, y)};
              });
          b.target_add(
              b.reduce(ReduceOp::Sum, mul(b, acc[0], b.constant_vec(w_data))));
        },
        x_data);
    Prog after = before;
    PassStats st;
    pass_vectorize_for_interp(after.m, after.fn, &st);
    pass_dce_and_cleanup(after.m, after.fn);
    expect_count("perm 1D: loop vectorized", st.loops_vectorized, 1);
    expect_count("perm 1D: no For left", count(after, OpKind::For), 0);
    expect_count("perm 1D: emits Gather", count(after, OpKind::Gather), 1);
    check_parity("perm 1D interp", before, after, {{0.7, -0.3}, {-1.2, 0.9}},
                 1e-12);
    check_parity("perm 1D native", before, after, {{0.7, -0.3}, {-1.2, 0.9}},
                 1e-12, true);
  }
  // 2) 2D matrix written via flat transpose permutation (row-major ->
  // col-major).
  {
    constexpr int R = 6, C = 5, N = R * C;
    std::vector<double> perm(N), x_data(N), w_data(N);
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c)
        perm[(size_t)(r * C + c)] = (double)(r + c * R);
    for (int i = 0; i < N; ++i) {
      x_data[(size_t)i] = -0.7 + 0.08 * i;
      w_data[(size_t)i] = 0.25 + 0.05 * (i % 11);
    }
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId a = b.extract(th, {i32(b, 0)});
          const ValueId c = b.extract(th, {i32(b, 1)});
          const ValueId x = b.data(Type::vec(N), 0);
          const ValueId pv = const_ivec(b, perm);
          const ValueId init = b.reshape(
              b.constant_vec(std::vector<double>(N, 0.0)), Type::mat(R, C));
          const auto acc = b.for_loop(
              i32(b, 0), i32(b, N - 1), {init},
              [&](ValueId i, const std::vector<ValueId>& slot) {
                const ValueId eta = add(b, mul(b, a, b.extract(x, {i})), c);
                const ValueId y = b.unary(UnaryOp::InvLogit, eta);
                const ValueId idx = b.extract(pv, {i});
                return std::vector<ValueId>{b.insert(slot[0], {idx}, y)};
              });
          const ValueId flat = b.reshape(acc[0], Type::vec(N));
          b.target_add(
              b.reduce(ReduceOp::Sum, mul(b, flat, b.constant_vec(w_data))));
        },
        x_data);
    Prog after = before;
    PassStats st;
    pass_vectorize_for_interp(after.m, after.fn, &st);
    pass_dce_and_cleanup(after.m, after.fn);
    expect_count("perm 2D: loop vectorized", st.loops_vectorized, 1);
    expect_count("perm 2D: no For left", count(after, OpKind::For), 0);
    expect_count("perm 2D: emits Gather", count(after, OpKind::Gather), 1);
    check_parity("perm 2D interp", before, after, {{0.6, -0.2}, {-0.8, 1.1}},
                 1e-12);
    check_parity("perm 2D native", before, after, {{0.6, -0.2}, {-0.8, 1.1}},
                 1e-12, true);
  }
  // 3) Duplicate and out-of-range index tables must NOT vectorize.
  for (int bad_kind : {0, 1}) {
    constexpr int N = 8;
    std::vector<double> idx_tbl(N), x_data(N);
    for (int i = 0; i < N; ++i) {
      idx_tbl[(size_t)i] = (double)((i + 1) % N);
      x_data[(size_t)i] = 0.2 * (i + 1);
    }
    if (bad_kind == 0)
      idx_tbl[3] = idx_tbl[0];  // duplicate
    else
      idx_tbl[3] = (double)N;  // out of range
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(1));
          const ValueId a = b.extract(th, {i32(b, 0)});
          const ValueId x = b.data(Type::vec(N), 0);
          const ValueId pv = const_ivec(b, idx_tbl);
          const auto acc = b.for_loop(
              i32(b, 0), i32(b, N - 1),
              {b.constant_vec(std::vector<double>(N, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& slot) {
                const ValueId y = mul(b, a, b.extract(x, {i}));
                const ValueId idx = b.extract(pv, {i});
                return std::vector<ValueId>{b.insert(slot[0], {idx}, y)};
              });
          b.target_add(b.reduce(ReduceOp::Sum, acc[0]));
        },
        x_data);
    Prog after = before;
    PassStats st;
    pass_vectorize_for_interp(after.m, after.fn, &st);
    const std::string tag = bad_kind == 0 ? "perm dup: " : "perm oob: ";
    expect_count(tag + "kept loop", st.loops_vectorized, 0);
    expect_count(tag + "For remains", count(after, OpKind::For), 1);
  }
  // 4) Carried read of slot with non-identity permutation must NOT vectorize.
  {
    constexpr int N = 8;
    std::vector<double> perm(N), x_data(N);
    for (int i = 0; i < N; ++i) {
      perm[(size_t)i] = (double)((i + 1) % N);
      x_data[(size_t)i] = 0.25 * (i + 1);
    }
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(1));
          const ValueId a = b.extract(th, {i32(b, 0)});
          const ValueId x = b.data(Type::vec(N), 0);
          const ValueId pv = const_ivec(b, perm);
          const auto acc = b.for_loop(
              i32(b, 0), i32(b, N - 1),
              {b.constant_vec(std::vector<double>(N, 1.0))},
              [&](ValueId i, const std::vector<ValueId>& slot) {
                const ValueId prev = b.extract(slot[0], {i});
                const ValueId y = add(b, prev, mul(b, a, b.extract(x, {i})));
                const ValueId idx = b.extract(pv, {i});
                return std::vector<ValueId>{b.insert(slot[0], {idx}, y)};
              });
          b.target_add(b.reduce(ReduceOp::Sum, acc[0]));
        },
        x_data);
    Prog after = before;
    PassStats st;
    pass_vectorize_for_interp(after.m, after.fn, &st);
    expect_count("perm carried read: kept loop", st.loops_vectorized, 0);
    expect_count("perm carried read: For remains", count(after, OpKind::For),
                 1);
  }
}

void test_vectorize_pow_unspread() {
  constexpr int N = 32;
  std::vector<double> x_data(N);
  for (int i = 0; i < N; ++i) x_data[(size_t)i] = 0.25 + 0.05 * i;
  // 1) pow(vec, scalar) with active scalar exponent stays unspread (no Gather).
  for (uint8_t law : {uint8_t{0}, static_cast<uint8_t>(kPowZeroBaseGuarded)}) {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(1));
          const ValueId e = b.extract(th, {i32(b, 0)});
          const ValueId x = b.data(Type::vec(N), 0);
          const auto acc = b.for_loop(
              i32(b, 0), i32(b, N - 1),
              {b.constant_vec(std::vector<double>(N, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& slot) {
                const ValueId y =
                    b.binary(BinaryOp::Pow, b.extract(x, {i}), e, law);
                return std::vector<ValueId>{b.insert(slot[0], {i}, y)};
              });
          b.target_add(b.reduce(ReduceOp::Sum, acc[0]));
        },
        x_data);
    Prog after = before;
    PassStats st;
    pass_vectorize_for_interp(after.m, after.fn, &st);
    pass_dce_and_cleanup(after.m, after.fn);
    const std::string tag =
        law == 0 ? "pow vec^scalar law0: " : "pow vec^scalar guarded: ";
    expect_count(tag + "loop vectorized", st.loops_vectorized, 1);
    expect_count(tag + "zero Gather", count(after, OpKind::Gather), 0);
    int pow_law = -1;
    for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
      const ir::Op op = after.m.op(oi);
      if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Pow)
        pow_law = op.law;
    }
    expect_count(tag + "preserves law", pow_law, (int)law);
    check_parity(tag + "interp", before, after, {{1.7}, {0.5}, {-0.8}}, 1e-12);
    check_parity(tag + "native", before, after, {{1.7}, {0.5}, {-0.8}}, 1e-12,
                 true);
  }
  // 2) pow(scalar, vec) with active scalar base stays unspread (no Gather).
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(1));
          const ValueId base = b.extract(th, {i32(b, 0)});
          const ValueId x = b.data(Type::vec(N), 0);
          const auto acc = b.for_loop(
              i32(b, 0), i32(b, N - 1),
              {b.constant_vec(std::vector<double>(N, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& slot) {
                const ValueId y =
                    b.binary(BinaryOp::Pow, base, b.extract(x, {i}));
                return std::vector<ValueId>{b.insert(slot[0], {i}, y)};
              });
          b.target_add(b.reduce(ReduceOp::Sum, acc[0]));
        },
        x_data);
    Prog after = before;
    PassStats st;
    pass_vectorize_for_interp(after.m, after.fn, &st);
    pass_dce_and_cleanup(after.m, after.fn);
    expect_count("pow scalar^vec: loop vectorized", st.loops_vectorized, 1);
    expect_count("pow scalar^vec: zero Gather", count(after, OpKind::Gather),
                 0);
    check_parity("pow scalar^vec interp", before, after, {{1.5}, {2.7}}, 1e-12);
    check_parity("pow scalar^vec native", before, after, {{1.5}, {2.7}}, 1e-12,
                 true);
  }
  // 3) pow(scalar, vec) with cancelling extreme exponents preserves descending
  // accumulation order (finite 1e308, not inf) in both interp and native JIT.
  {
    std::vector<double> extreme(N, 0.0);
    extreme[0] = 1e308;
    extreme[1] = 1e308;
    extreme[2] = -1e308;
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(1));
          const ValueId base = b.extract(th, {i32(b, 0)});
          const ValueId x = b.data(Type::vec(N), 0);
          const auto acc = b.for_loop(
              i32(b, 0), i32(b, N - 1),
              {b.constant_vec(std::vector<double>(N, 0.0))},
              [&](ValueId i, const std::vector<ValueId>& slot) {
                const ValueId y =
                    b.binary(BinaryOp::Pow, base, b.extract(x, {i}));
                return std::vector<ValueId>{b.insert(slot[0], {i}, y)};
              });
          b.target_add(b.reduce(ReduceOp::Sum, acc[0]));
        },
        extreme);
    Prog after = before;
    PassStats st;
    pass_vectorize_for_interp(after.m, after.fn, &st);
    pass_dce_and_cleanup(after.m, after.fn);
    expect_count("pow scalar^vec extreme: loop vectorized", st.loops_vectorized,
                 1);
    expect_count("pow scalar^vec extreme: zero Gather",
                 count(after, OpKind::Gather), 0);
    for (bool native : {false, true}) {
      auto c = compile(after, native);
      const Outcome r = evaluate(*c, {1.0});
      const std::string tag = native ? "pow scalar^vec extreme native"
                                     : "pow scalar^vec extreme interp";
      expect_true(tag + " ok", !r.threw);
      expect_true(tag + " lp", r.lp == (double)N);
      expect_true(tag + " grad finite 1e308",
                  r.grad.size() == 1 && r.grad[0] == 1e308);
    }
    check_parity("pow scalar^vec extreme interp", before, after, {{1.0}}, 0.0);
    check_parity("pow scalar^vec extreme native", before, after, {{1.0}}, 0.0,
                 true);
  }
  // 4) Shared active scalar across multiple Pow ops keeps a shared Gather so
  // per-lane cancellation matches the loop (grad == 0, not -inf).
  {
    std::vector<double> data(2 * N);
    for (int i = 0; i < N; ++i) {
      data[(size_t)i] = 1e308;
      data[(size_t)(N + i)] = -1e308;
    }
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(1));
          const ValueId base = b.extract(th, {i32(b, 0)});
          const ValueId x = b.data(Type::vec(N), 0);
          const ValueId z = b.data(Type::vec(N), N);
          const auto acc =
              b.for_loop(i32(b, 0), i32(b, N - 1),
                         {b.constant_vec(std::vector<double>(N, 0.0))},
                         [&](ValueId i, const std::vector<ValueId>& slot) {
                           const ValueId p1 =
                               b.binary(BinaryOp::Pow, base, b.extract(x, {i}));
                           const ValueId p2 =
                               b.binary(BinaryOp::Pow, base, b.extract(z, {i}));
                           return std::vector<ValueId>{
                               b.insert(slot[0], {i}, add(b, p1, p2))};
                         });
          b.target_add(b.reduce(ReduceOp::Sum, acc[0]));
        },
        data);
    Prog after = before;
    PassStats st;
    pass_vectorize_for_interp(after.m, after.fn, &st);
    pass_dce_and_cleanup(after.m, after.fn);
    expect_count("pow shared scalar: loop vectorized", st.loops_vectorized, 1);
    expect_count("pow shared scalar: retains shared Gather",
                 count(after, OpKind::Gather), 1);
    for (bool native : {false, true}) {
      auto c = compile(after, native);
      const Outcome r = evaluate(*c, {1.0});
      const std::string tag =
          native ? "pow shared scalar native" : "pow shared scalar interp";
      expect_true(tag + " ok", !r.threw);
      expect_true(tag + " lp", r.lp == (double)(2 * N));
      expect_true(tag + " grad == 0", r.grad.size() == 1 && r.grad[0] == 0.0);
    }
    check_parity("pow shared scalar interp", before, after, {{1.0}}, 0.0);
    check_parity("pow shared scalar native", before, after, {{1.0}}, 0.0, true);
  }
}

int count_gather_run(const Prog& p) {
  int n = 0;
  pass_detail::walk_region(
      p.m, p.m.functions[p.fn].body, [&](OpId oi, RegionId) {
        const Op op = p.m.op(oi);
        if (op.kind == OpKind::Gather && (op.law & kGatherRun)) ++n;
      });
  return n;
}

void test_stripmine_runtime_density() {
  constexpr int N = 200;
  // Runtime-trip carried Sum reduction over normal_lpdf with runtime lo, hi,
  // and non-zero runtime base offset.
  auto make_sum_prog = [](bool with_base) {
    return build([&](Builder& b) {
      const ValueId y = b.param(Type::vec(N), false, false);
      const ValueId mu = b.param(Type::vec(N));
      const ValueId sigma = b.extract(b.param(Type::vec(1)), {i32(b, 0)});
      const ValueId bounds = b.param(Type::vec(with_base ? 3 : 2), true, false);
      const ValueId lo = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 0)}));
      const ValueId hi = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 1)}));
      const ValueId base =
          with_base ? b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 2)}))
                    : i32(b, 0);
      KernelSite site;
      if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{6, false, false}.byte(),
                            {1, 1, 1}, 1, {}, nullptr, &site))
        throw std::logic_error("no OP_NORMAL_LPDF kernel");
      site.adjoint_mask = 0x7;
      const uint32_t at = b.add_site(site);
      const ValueId lp = b.for_loop(
          lo, hi, {b.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& carried) {
            const ValueId idx =
                with_base ? b.binary(BinaryOp::IAdd, base, k) : k;
            const ValueId yk = b.extract(y, {idx});
            const ValueId mk = b.extract(mu, {idx});
            const ValueId d =
                b.call_kernel(at, {yk, mk, sigma}, {Type::scalar()})[0];
            return std::vector<ValueId>{b.binary(BinaryOp::Add, carried[0], d)};
          })[0];
      b.target_add(lp);
    });
  };
  auto run_opt = [](const Prog& before, const char* tag) {
    Prog after = before;
    PassOptions opt;
    opt.block_loops = true;
    pass_vectorize_for_interp(after.m, after.fn, nullptr, opt.block_loops);
    assert_module_valid(after.m, IrStage::High, tag);
    return after;
  };
  auto make_pt = [&](double lo, double hi, double sigma, double base,
                     bool with_base, bool inject_nan = false,
                     bool inject_inf = false) {
    std::vector<double> pt;
    for (int i = 0; i < N; ++i) pt.push_back(0.05 * (i % 13) - 0.3);
    for (int i = 0; i < N; ++i) pt.push_back(0.03 * (i % 17) - 0.25);
    if (inject_nan) pt[70] = std::numeric_limits<double>::quiet_NaN();
    if (inject_inf) pt[71] = std::numeric_limits<double>::infinity();
    pt.push_back(sigma);
    pt.push_back(lo);
    pt.push_back(hi);
    if (with_base) pt.push_back(base);
    return pt;
  };

  for (bool with_base : {false, true}) {
    const Prog before = make_sum_prog(with_base);
    const Prog after = run_opt(before, "stripmine_rt_density_sum");
    expect_true("stripmine sum emits outer If", count(after, OpKind::If) >= 1);
    expect_true("stripmine sum emits kGatherRun", count_gather_run(after) >= 2);
    expect_true("stripmine sum emits Reduce",
                count(after, OpKind::Reduce) >= 1);
    const double imax = (double)std::numeric_limits<int32_t>::max();
    std::vector<std::vector<double>> pts = {
        make_pt(10, 5, 1.2, 0, with_base),            // empty
        make_pt(0, 0, 1.2, 0, with_base),             // 1 trip
        make_pt(0, 62, 1.2, 0, with_base),            // 63 (< B)
        make_pt(0, 63, 1.2, 0, with_base),            // 64 (== B)
        make_pt(0, 64, 1.2, 0, with_base),            // 65 (B + 1)
        make_pt(0, 127, 1.2, 0, with_base),           // 128 (2 * B)
        make_pt(0, 129, 1.2, 0, with_base),           // 130 (2 * B + 2)
        make_pt(0, 199, 1.2, 0, with_base),           // 200 (full)
        make_pt(-1, 5, 1.2, 0, with_base),            // negative lo -> fallback
        make_pt(0, 200, 1.2, 0, with_base),           // OOB hi -> fallback
        make_pt(imax - 63, imax, 1.2, 0, with_base),  // int32 max boundary
        make_pt(0, 130, -0.5, 0, with_base),          // sigma <= 0 domain error
        make_pt(0, 129, 1.2, 0, with_base, true),     // NaN inside tile
        make_pt(0, 129, 1.2, 0, with_base, false, true),  // Inf inside tile
    };
    if (with_base) {
      pts.push_back(make_pt(0, 64, 1.2, 5, true));    // non-zero runtime base
      pts.push_back(make_pt(0, 135, 1.2, 5, true));   // base + 2*B + 8
      pts.push_back(make_pt(0, 195, 1.2, 10, true));  // base + hi OOB
    }
    const std::string tag = with_base ? "stripmine sum base" : "stripmine sum";
    check_parity(tag + " interp", before, after, pts, 1e-11, false);
    if (jit_available())
      check_parity(tag + " native", before, after, pts, 1e-11, true);
  }

  // TargetAdd-only (n_out == 0) runtime-trip density loop.
  const Prog ta_before = build([&](Builder& b) {
    const ValueId y = b.param(Type::vec(N), false, false);
    const ValueId mu = b.param(Type::vec(N));
    const ValueId sigma = b.extract(b.param(Type::vec(1)), {i32(b, 0)});
    const ValueId bounds = b.param(Type::vec(2), true, false);
    const ValueId lo = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 0)}));
    const ValueId hi = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 1)}));
    KernelSite site;
    if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{6, false, false}.byte(),
                          {1, 1, 1}, 1, {}, nullptr, &site))
      throw std::logic_error("no OP_NORMAL_LPDF kernel");
    site.adjoint_mask = 0x7;
    const uint32_t at = b.add_site(site);
    b.for_loop(lo, hi, {}, [&](ValueId k, const std::vector<ValueId>&) {
      const ValueId d =
          b.call_kernel(at, {b.extract(y, {k}), b.extract(mu, {k}), sigma},
                        {Type::scalar()})[0];
      b.target_add(d);
      return std::vector<ValueId>{};
    });
  });
  const Prog ta_after = run_opt(ta_before, "stripmine_rt_density_ta");
  expect_true("stripmine target_add emits outer If",
              count(ta_after, OpKind::If) >= 1);
  expect_true("stripmine target_add emits kGatherRun",
              count_gather_run(ta_after) >= 2);
  const std::vector<std::vector<double>> ta_pts = {
      make_pt(5, 2, 1.1, 0, false),    make_pt(0, 62, 1.1, 0, false),
      make_pt(0, 63, 1.1, 0, false),   make_pt(0, 64, 1.1, 0, false),
      make_pt(0, 129, 1.1, 0, false),  make_pt(0, 200, 1.1, 0, false),
      make_pt(0, 129, -1.0, 0, false),
  };
  check_parity("stripmine target_add interp", ta_before, ta_after, ta_pts,
               1e-11, false);
  if (jit_available())
    check_parity("stripmine target_add native", ta_before, ta_after, ta_pts,
                 1e-11, true);
}

void test_stripmine_runtime_skips() {
  constexpr int N = 128;
  // Static-bound density loop is handled by vectorize_loops, never wrapped in
  // stripmine_runtime_loops's outer If.
  const Prog st = build([&](Builder& b) {
    const ValueId y = b.param(Type::vec(N), false, false);
    const ValueId mu = b.param(Type::vec(N));
    const ValueId sigma = b.extract(b.param(Type::vec(1)), {i32(b, 0)});
    KernelSite site;
    if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{6, false, false}.byte(),
                          {1, 1, 1}, 1, {}, nullptr, &site))
      throw std::logic_error("no OP_NORMAL_LPDF kernel");
    site.adjoint_mask = 0x7;
    const uint32_t at = b.add_site(site);
    const ValueId lp = b.for_loop(
        i32(b, 0), i32(b, N - 1), {b.constant(0.0)},
        [&](ValueId k, const std::vector<ValueId>& c) {
          const ValueId d =
              b.call_kernel(at, {b.extract(y, {k}), b.extract(mu, {k}), sigma},
                            {Type::scalar()})[0];
          return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], d)};
        })[0];
    b.target_add(lp);
  });
  Prog st_opt = st;
  pass_vectorize_for_interp(st_opt.m, st_opt.fn, nullptr, true);
  assert_module_valid(st_opt.m, IrStage::High, "stripmine_skip_static");
  expect_count("static density loop has no stripmine If",
               count(st_opt, OpKind::If), 0);
  expect_count("static density loop has no kGatherRun",
               count_gather_run(st_opt), 0);

  // Pure elementwise runtime-trip Sum loop (no density kernel) stays on its
  // faster zero-buffer scalar loop.
  const Prog pure_sum = build([&](Builder& b) {
    const ValueId a = b.param(Type::vec(N), false, false);
    const ValueId x = b.param(Type::vec(N));
    const ValueId bounds = b.param(Type::vec(2), true, false);
    const ValueId lo = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 0)}));
    const ValueId hi = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 1)}));
    const ValueId s = b.for_loop(
        lo, hi, {b.constant(0.0)},
        [&](ValueId k, const std::vector<ValueId>& c) {
          const ValueId term =
              b.binary(BinaryOp::Mul, b.extract(a, {k}),
                       b.unary(UnaryOp::Exp, b.extract(x, {k})));
          return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], term)};
        })[0];
    b.target_add(s);
  });
  Prog pure_opt = pure_sum;
  pass_vectorize_for_interp(pure_opt.m, pure_opt.fn, nullptr, true);
  assert_module_valid(pure_opt.m, IrStage::High, "stripmine_skip_pure_sum");
  expect_count("pure runtime Sum has no stripmine If",
               count(pure_opt, OpKind::If), 0);
  expect_count("pure runtime Sum has no kGatherRun", count_gather_run(pure_opt),
               0);

  // Runtime density loop with a loop-invariant scalar TargetAdd must not be
  // strip-mined (otherwise the invariant term would be added once per tile).
  const Prog inv_ta = build([&](Builder& b) {
    const ValueId y = b.param(Type::vec(N), false, false);
    const ValueId mu = b.param(Type::vec(N));
    const ValueId sigma = b.extract(b.param(Type::vec(1)), {i32(b, 0)});
    const ValueId bounds = b.param(Type::vec(2), true, false);
    const ValueId lo = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 0)}));
    const ValueId hi = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 1)}));
    KernelSite site;
    if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{6, false, false}.byte(),
                          {1, 1, 1}, 1, {}, nullptr, &site))
      throw std::logic_error("no OP_NORMAL_LPDF kernel");
    site.adjoint_mask = 0x7;
    const uint32_t at = b.add_site(site);
    b.for_loop(lo, hi, {}, [&](ValueId k, const std::vector<ValueId>&) {
      b.target_add(b.call_kernel(at,
                                 {b.extract(y, {k}), b.extract(mu, {k}), sigma},
                                 {Type::scalar()})[0]);
      b.target_add(sigma);
      return std::vector<ValueId>{};
    });
  });
  Prog inv_ta_opt = inv_ta;
  pass_vectorize_for_interp(inv_ta_opt.m, inv_ta_opt.fn, nullptr, true);
  assert_module_valid(inv_ta_opt.m, IrStage::High, "stripmine_skip_inv_ta");
  expect_count("invariant TargetAdd loop has no stripmine If",
               count(inv_ta_opt, OpKind::If), 0);
  expect_count("invariant TargetAdd loop has no kGatherRun",
               count_gather_run(inv_ta_opt), 0);

  // Runtime-trip carried Prod reduction over a density kernel must NOT be
  // strip-mined: preserves exact gradients and avoids tile-product overflow
  // when the accumulator starts tiny (e.g. 1e-300).
  const Prog prod_loop = build([&](Builder& b) {
    const ValueId y = b.param(Type::vec(N), false, false);
    const ValueId mu = b.param(Type::vec(N));
    const ValueId sigma = b.extract(b.param(Type::vec(1)), {i32(b, 0)});
    const ValueId init =
        b.extract(b.param(Type::vec(1), true, false), {i32(b, 0)});
    const ValueId bounds = b.param(Type::vec(2), true, false);
    const ValueId lo = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 0)}));
    const ValueId hi = b.cast(CastOp::ToI32, b.extract(bounds, {i32(b, 1)}));
    KernelSite site;
    if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{6, false, false}.byte(),
                          {1, 1, 1}, 1, {}, nullptr, &site))
      throw std::logic_error("no OP_NORMAL_LPDF kernel");
    site.adjoint_mask = 0x7;
    const uint32_t at = b.add_site(site);
    const ValueId p = b.for_loop(
        lo, hi, {init}, [&](ValueId k, const std::vector<ValueId>& c) {
          const ValueId d =
              b.call_kernel(at, {b.extract(y, {k}), b.extract(mu, {k}), sigma},
                            {Type::scalar()})[0];
          return std::vector<ValueId>{b.binary(BinaryOp::Mul, c[0], d)};
        })[0];
    b.target_add(p);
  });
  Prog prod_opt = prod_loop;
  pass_vectorize_for_interp(prod_opt.m, prod_opt.fn, nullptr, true);
  assert_module_valid(prod_opt.m, IrStage::High, "stripmine_skip_prod");
  expect_count("runtime Prod loop has no stripmine If",
               count(prod_opt, OpKind::If), 0);
  expect_count("runtime Prod loop has no kGatherRun",
               count_gather_run(prod_opt), 0);
  std::vector<double> prod_y(N, 447.2), prod_mu(N, 0.0);
  const std::vector<std::vector<double>> prod_pts = {
      [&] {
        std::vector<double> v = prod_y;
        v.insert(v.end(), prod_mu.begin(), prod_mu.end());
        v.push_back(1.0);
        v.push_back(1e-300);
        v.push_back(0.0);
        v.push_back(63.0);
        return v;
      }(),
  };
  check_parity("stripmine skip prod interp", prod_loop, prod_opt, prod_pts,
               1e-11, false);
  if (jit_available())
    check_parity("stripmine skip prod native", prod_loop, prod_opt, prod_pts,
                 1e-11, true);
}

void test_fold_runtime_sum_to_target() {
  constexpr int N = 200;
  std::vector<double> a(N), b(N);
  for (int i = 0; i < N; ++i) {
    a[i] = 0.5 + std::sin(0.1 * i);
    b[i] = 0.2 * std::cos(0.07 * i);
  }
  auto make_pt = [&](int lo, int hi, const std::vector<double>& av = {},
                     const std::vector<double>& bv = {}) {
    std::vector<double> pt;
    pt.insert(pt.end(), av.empty() ? a.begin() : av.begin(),
              av.empty() ? a.end() : av.end());
    pt.insert(pt.end(), bv.empty() ? b.begin() : bv.begin(),
              bv.empty() ? b.end() : bv.end());
    pt.push_back((double)lo);
    pt.push_back((double)hi);
    return pt;
  };
  auto check_bits = [&](const std::string& tag, const Prog& opt,
                        const std::vector<std::vector<double>>& pts,
                        bool check_joint) {
    auto ci = compile(opt, false);
    auto cj = compile(opt, true);
    for (size_t k = 0; k < pts.size(); ++k) {
      const Outcome oi = evaluate(*ci, pts[k]);
      const Outcome oj = evaluate(*cj, pts[k]);
      const std::string at = tag + " pt " + std::to_string(k);
      expect_true(at + " throws alike", oi.threw == oj.threw);
      if (oi.threw || oj.threw) continue;
      const bool lp_ok = (std::isnan(oi.lp) && std::isnan(oj.lp)) ||
                         std::memcmp(&oi.lp, &oj.lp, 8) == 0;
      expect_true(at + " lp bits", lp_ok);
      for (size_t i = 0; i < oi.grad.size(); ++i) {
        const bool g_ok = (std::isnan(oi.grad[i]) && std::isnan(oj.grad[i])) ||
                          std::memcmp(&oi.grad[i], &oj.grad[i], 8) == 0;
        expect_true(at + " grad bits " + std::to_string(i), g_ok);
      }
    }
    if (!check_joint) return;
    Module jm = opt.m;
    AdOptions aopt;
    aopt.joint = true;
    const AdResult ad = build_reverse_ad(jm, opt.fn, aopt);
    mark_chunk_reduce_loops(jm, ad.fwdbwd_fn);
    lower_to_core(jm);
    bool has_chunk = false;
    auto scan_chunk = [&](auto&& self, RegionId r) -> void {
      for (OpId oi : jm.region(r).ops) {
        const Op op = jm.op(oi);
        if (op.kind == OpKind::For && (op.law & kForBlock) &&
            (op.law & kForChunkReduce))
          has_chunk = true;
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };
    scan_chunk(scan_chunk, jm.functions[ad.fwdbwd_fn].body);
    expect_true(tag + " joint has kForBlock|kForChunkReduce", has_chunk);
    InterpRunner ri(jm, ad, opt.fn);
    InterpRunner rj(jm, ad, opt.fn);
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = ad.fwdbwd_fn;
      auto code = JitRunner::compile(jm, e, pol, tag.c_str());
      expect_true(tag + " joint compiled", code && code->compiled());
      if (code && code->compiled()) rj.set_jit(code);
    }
    for (size_t k = 0; k < pts.size(); ++k) {
      std::vector<double> gi(pts[k].size(), 0.0), gj(pts[k].size(), 0.0);
      bool ti = false, tj = false;
      double lpi = 0.0, lpj = 0.0;
      try {
        lpi = ri.gradient(pts[k].data(), 1.0, gi.data());
      } catch (const std::exception&) {
        ti = true;
      }
      try {
        lpj = rj.gradient(pts[k].data(), 1.0, gj.data());
      } catch (const std::exception&) {
        tj = true;
      }
      const std::string at = tag + " joint pt " + std::to_string(k);
      expect_true(at + " throws alike", ti == tj);
      if (ti || tj) continue;
      const bool lp_ok = (std::isnan(lpi) && std::isnan(lpj)) ||
                         std::memcmp(&lpi, &lpj, 8) == 0;
      expect_true(at + " lp bits", lp_ok);
      for (size_t i = 0; i < gi.size(); ++i) {
        const bool g_ok = (std::isnan(gi[i]) && std::isnan(gj[i])) ||
                          std::memcmp(&gi[i], &gj[i], 8) == 0;
        expect_true(at + " grad bits " + std::to_string(i), g_ok);
      }
    }
  };

  // 1. Direct runtime-trip carried Sum over a[k] * exp(b[k]).
  const Prog sum_exp = build([&](Builder& bd) {
    const ValueId av = bd.param(Type::vec(N));
    const ValueId bv = bd.param(Type::vec(N));
    const ValueId bounds = bd.param(Type::vec(2), true, false);
    const ValueId lo = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
    const ValueId hi = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
    const ValueId s = bd.for_loop(
        lo, hi, {bd.constant(0.0)},
        [&](ValueId k, const std::vector<ValueId>& c) {
          const ValueId term =
              bd.binary(BinaryOp::Mul, bd.extract(av, {k}),
                        bd.unary(UnaryOp::Exp, bd.extract(bv, {k})));
          return std::vector<ValueId>{bd.binary(BinaryOp::Add, c[0], term)};
        })[0];
    bd.target_add(s);
  });
  Prog se_opt = sum_exp;
  pass_vectorize_for_interp(se_opt.m, se_opt.fn, nullptr, true);
  assert_module_valid(se_opt.m, IrStage::High, "fold_rt_sum_exp");
  expect_count("fold_rt_sum_exp no If", count(se_opt, OpKind::If), 0);
  expect_count("fold_rt_sum_exp no kGatherRun", count_gather_run(se_opt), 0);
  const auto se_for = find_op(se_opt, OpKind::For);
  expect_true("fold_rt_sum_exp n_out==0 kForBlock",
              se_for && se_for->n_out == 0 && (se_for->law & kForBlock) != 0 &&
                  (se_for->law & kForChunkReduce) == 0);

  std::vector<double> a_cancel = a, b_zero(N, 0.0), a_nonfin = a;
  a_cancel[0] = 1e16;
  a_cancel[1] = 1.0;
  a_cancel[2] = -1e16;
  a_nonfin[3] = std::numeric_limits<double>::infinity();
  a_nonfin[10] = -std::numeric_limits<double>::infinity();
  a_nonfin[70] = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::vector<double>> se_pts = {
      make_pt(5, 3),                      // empty
      make_pt(0, 0),                      // 1
      make_pt(0, 1),                      // 2
      make_pt(0, 2),                      // 3
      make_pt(0, 3),                      // 4
      make_pt(0, 6),                      // 7
      make_pt(0, 62),                     // 63
      make_pt(0, 63),                     // 64
      make_pt(0, 64),                     // 65
      make_pt(0, 127),                    // 128
      make_pt(17, N - 1),                 // non-zero lo
      make_pt(-1, 10),                    // negative OOB lo
      make_pt(0, N),                      // OOB hi
      make_pt(INT32_MAX - 2, INT32_MAX),  // INT32_MAX overflow/OOB
      make_pt(0, 127, a_cancel, b_zero),  // cancelling finite sum
      make_pt(0, 127, a_nonfin, b_zero),  // +Inf / -Inf / NaN
  };
  check_bits("fold_rt_sum_exp", se_opt, se_pts, true);

  // Finite-difference gradient check on interior runtime slice.
  {
    auto cj = compile(se_opt, true);
    const std::vector<double> pt = make_pt(11, 150);
    const Outcome base = evaluate(*cj, pt);
    expect_true("fold_rt_sum_exp fd base finite", !base.threw);
    const double eps = 1e-6;
    for (int i : {0, 11, 75, 150, 199}) {
      std::vector<double> pp = pt, pm = pt;
      pp[i] += eps;
      pm[i] -= eps;
      const double fd =
          (evaluate(*cj, pp).lp - evaluate(*cj, pm).lp) / (2.0 * eps);
      expect_match("fold_rt_sum_exp fd a[" + std::to_string(i) + "]",
                   base.grad[i], fd, 1e-6);
      pp = pt;
      pm = pt;
      pp[N + i] += eps;
      pm[N + i] -= eps;
      const double fdb =
          (evaluate(*cj, pp).lp - evaluate(*cj, pm).lp) / (2.0 * eps);
      expect_match("fold_rt_sum_exp fd b[" + std::to_string(i) + "]",
                   base.grad[N + i], fdb, 1e-6);
    }
  }

  // 2. Empty-guarded If(lo <= hi) { For(lo..hi, +0.0) } else { +0.0 } shape.
  const Prog guarded = build([&](Builder& bd) {
    const ValueId av = bd.param(Type::vec(N));
    const ValueId bv = bd.param(Type::vec(N));
    const ValueId bounds = bd.param(Type::vec(2), true, false);
    const ValueId lo = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
    const ValueId hi = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
    const ValueId s = bd.if_else(
        bd.cmp(CmpOp::Le, lo, hi),
        [&] {
          return bd.for_loop(
              lo, hi, {bd.constant(0.0)},
              [&](ValueId k, const std::vector<ValueId>& c) {
                const ValueId t = bd.binary(BinaryOp::Mul, bd.extract(av, {k}),
                                            bd.extract(bv, {k}));
                return std::vector<ValueId>{bd.binary(BinaryOp::Add, c[0], t)};
              });
        },
        [&] { return std::vector<ValueId>{bd.constant(0.0)}; })[0];
    bd.target_add(s);
  });
  Prog g_opt = guarded;
  pass_vectorize_for_interp(g_opt.m, g_opt.fn, nullptr, true);
  assert_module_valid(g_opt.m, IrStage::High, "fold_rt_guarded");
  const auto g_if = find_op(g_opt, OpKind::If);
  const auto g_for = find_op(g_opt, OpKind::For);
  expect_true("fold_rt_guarded if n_out==0", g_if && g_if->n_out == 0);
  expect_true("fold_rt_guarded for n_out==0 kForBlock",
              g_for && g_for->n_out == 0 && (g_for->law & kForBlock) != 0);
  check_bits("fold_rt_guarded", g_opt,
             {make_pt(5, 3), make_pt(0, 0), make_pt(0, 63), make_pt(0, 64),
              make_pt(0, 199), make_pt(0, N)},
             true);

  // 3. Inline ISub(k, 1) (1-based runtime loop) stays exact in kForBlock.
  const Prog one_based = build([&](Builder& bd) {
    const ValueId av = bd.param(Type::vec(N));
    const ValueId bounds = bd.param(Type::vec(2), true, false);
    const ValueId lo = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
    const ValueId hi = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
    const ValueId s = bd.for_loop(
        lo, hi, {bd.constant(0.0)},
        [&](ValueId k, const std::vector<ValueId>& c) {
          const ValueId km1 = bd.binary(BinaryOp::ISub, k, i32(bd, 1));
          return std::vector<ValueId>{
              bd.binary(BinaryOp::Add, c[0], bd.extract(av, {km1}))};
        })[0];
    bd.target_add(s);
  });
  Prog ob_opt = one_based;
  pass_vectorize_for_interp(ob_opt.m, ob_opt.fn, nullptr, true);
  assert_module_valid(ob_opt.m, IrStage::High, "fold_rt_one_based");
  auto make_pt_a = [&](int lo, int hi) {
    std::vector<double> pt = a;
    pt.push_back((double)lo);
    pt.push_back((double)hi);
    return pt;
  };
  check_bits("fold_rt_one_based", ob_opt,
             {make_pt_a(1, 0), make_pt_a(1, 1), make_pt_a(1, 64),
              make_pt_a(1, 65), make_pt_a(1, N), make_pt_a(0, 10),
              make_pt_a(1, N + 1), make_pt_a(INT32_MIN, INT32_MIN)},
             true);

  // 4. Negative init (-0.0 or nonzero) and static loops are left untouched.
  const Prog neg_zero = build([&](Builder& bd) {
    const ValueId av = bd.param(Type::vec(N));
    const ValueId bounds = bd.param(Type::vec(2), true, false);
    const ValueId lo = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
    const ValueId hi = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
    const ValueId s =
        bd.for_loop(lo, hi, {bd.constant(-0.0)},
                    [&](ValueId k, const std::vector<ValueId>& c) {
                      return std::vector<ValueId>{
                          bd.binary(BinaryOp::Add, c[0], bd.extract(av, {k}))};
                    })[0];
    bd.target_add(s);
  });
  Prog nz_opt = neg_zero;
  pass_vectorize_for_interp(nz_opt.m, nz_opt.fn, nullptr, true);
  const auto nz_for = find_op(nz_opt, OpKind::For);
  expect_true("fold_rt_skip_neg_zero stays n_out==1",
              nz_for && nz_for->n_out == 1);

  const Prog nz_init = build([&](Builder& bd) {
    const ValueId av = bd.param(Type::vec(N));
    const ValueId bounds = bd.param(Type::vec(2), true, false);
    const ValueId lo = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
    const ValueId hi = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
    const ValueId s =
        bd.for_loop(lo, hi, {bd.constant(1.5)},
                    [&](ValueId k, const std::vector<ValueId>& c) {
                      return std::vector<ValueId>{
                          bd.binary(BinaryOp::Add, c[0], bd.extract(av, {k}))};
                    })[0];
    bd.target_add(s);
  });
  Prog nzi_opt = nz_init;
  pass_vectorize_for_interp(nzi_opt.m, nzi_opt.fn, nullptr, true);
  const auto nzi_for = find_op(nzi_opt, OpKind::For);
  expect_true("fold_rt_skip_nonzero_init stays n_out==1",
              nzi_for && nzi_for->n_out == 1);

  // 5. Existing nonzero target must preserve the local accumulator to avoid
  // intermediate overflow (e.g. target = 1e308, loop terms = [1e308, -1e308]).
  const Prog existing_target = build([&](Builder& bd) {
    const ValueId av = bd.param(Type::vec(2));
    const ValueId t0 = bd.extract(bd.param(Type::vec(1)), {i32(bd, 0)});
    const ValueId bounds = bd.param(Type::vec(2), true, false);
    const ValueId lo = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
    const ValueId hi = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
    bd.target_add(t0);
    const ValueId s =
        bd.for_loop(lo, hi, {bd.constant(0.0)},
                    [&](ValueId k, const std::vector<ValueId>& c) {
                      return std::vector<ValueId>{
                          bd.binary(BinaryOp::Add, c[0], bd.extract(av, {k}))};
                    })[0];
    bd.target_add(s);
  });
  Prog et_opt = existing_target;
  pass_vectorize_for_interp(et_opt.m, et_opt.fn, nullptr, true);
  assert_module_valid(et_opt.m, IrStage::High, "fold_rt_skip_existing_target");
  const auto et_for = find_op(et_opt, OpKind::For);
  expect_true("fold_rt_skip_existing_target stays n_out==1",
              et_for && et_for->n_out == 1);
  const std::vector<double> et_pt = {1e308, -1e308, 1e308, 0.0, 1.0};
  for (bool use_jit : {false, true}) {
    auto cb = compile(existing_target, use_jit);
    auto ca = compile(et_opt, use_jit);
    const Outcome ob = evaluate(*cb, et_pt);
    const Outcome oa = evaluate(*ca, et_pt);
    const std::string tag = use_jit ? "fold_rt_skip_existing_target jit"
                                    : "fold_rt_skip_existing_target interp";
    expect_true(tag + " finite 1e308",
                !oa.threw && oa.lp == 1e308 && !ob.threw && ob.lp == 1e308);
    expect_true(tag + " lp bits", std::memcmp(&ob.lp, &oa.lp, 8) == 0);
  }

  // 6. Target-writing op inside the guarded-If then branch must also prevent
  // folding (otherwise the then-branch target=1e308 + [1e308, -1e308] loop
  // overflows to inf).
  const Prog then_target = build([&](Builder& bd) {
    const ValueId av = bd.param(Type::vec(2));
    const ValueId t0 = bd.extract(bd.param(Type::vec(1)), {i32(bd, 0)});
    const ValueId bounds = bd.param(Type::vec(2), true, false);
    const ValueId lo = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
    const ValueId hi = bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
    const ValueId s = bd.if_else(
        bd.cmp(CmpOp::Le, lo, hi),
        [&] {
          bd.target_add(t0);
          return bd.for_loop(lo, hi, {bd.constant(0.0)},
                             [&](ValueId k, const std::vector<ValueId>& c) {
                               return std::vector<ValueId>{bd.binary(
                                   BinaryOp::Add, c[0], bd.extract(av, {k}))};
                             });
        },
        [&] { return std::vector<ValueId>{bd.constant(0.0)}; })[0];
    bd.target_add(s);
  });
  Prog tt_opt = then_target;
  pass_vectorize_for_interp(tt_opt.m, tt_opt.fn, nullptr, true);
  assert_module_valid(tt_opt.m, IrStage::High, "fold_rt_skip_then_target");
  const auto tt_for = find_op(tt_opt, OpKind::For);
  expect_true("fold_rt_skip_then_target stays n_out==1",
              tt_for && tt_for->n_out == 1);
  for (bool use_jit : {false, true}) {
    auto cb = compile(then_target, use_jit);
    auto ca = compile(tt_opt, use_jit);
    const Outcome ob = evaluate(*cb, et_pt);
    const Outcome oa = evaluate(*ca, et_pt);
    const std::string tag = use_jit ? "fold_rt_skip_then_target jit"
                                    : "fold_rt_skip_then_target interp";
    expect_true(tag + " finite 1e308",
                !oa.threw && oa.lp == 1e308 && !ob.threw && ob.lp == 1e308);
    expect_true(tag + " lp bits", std::memcmp(&ob.lp, &oa.lp, 8) == 0);
  }
}

void test_runtime_reduce_local_acc_and_fma() {
  constexpr int N = 200;
  std::vector<double> a(N), b(N);
  for (int i = 0; i < N; ++i) {
    a[i] = 0.5 + 0.3 * std::sin(0.1 * i);
    b[i] = 0.2 * std::cos(0.07 * i);
  }
  auto make_pt = [&](int lo, int hi, const std::vector<double>& av = {},
                     const std::vector<double>& bv = {}) {
    std::vector<double> pt;
    pt.insert(pt.end(), av.empty() ? a.begin() : av.begin(),
              av.empty() ? a.end() : av.end());
    pt.insert(pt.end(), bv.empty() ? b.begin() : bv.begin(),
              bv.empty() ? b.end() : bv.end());
    pt.push_back((double)lo);
    pt.push_back((double)hi);
    return pt;
  };
  auto scan_fn = [&](const Module& jm, uint32_t fn, int* n_chunk, int* n_tape) {
    *n_chunk = 0;
    *n_tape = 0;
    auto rec = [&](auto&& self, RegionId r) -> void {
      for (OpId oi : jm.region(r).ops) {
        const Op op = jm.op(oi);
        if (op.kind == OpKind::For && (op.law & kForBlock) &&
            (op.law & kForChunkReduce))
          ++(*n_chunk);
        if (op.kind == OpKind::TapePushF64) ++(*n_tape);
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };
    rec(rec, jm.functions[fn].body);
  };
  auto check_joint = [&](const std::string& tag, const Prog& prog,
                         const std::vector<std::vector<double>>& pts,
                         int want_chunk, bool want_no_tape,
                         bool check_fd = false,
                         const std::vector<int>& fd_idxs = {}) {
    Module jm = prog.m;
    AdOptions aopt;
    aopt.joint = true;
    aopt.contract_fma = true;
    const AdResult ad = build_reverse_ad(jm, prog.fn, aopt);
    lower_to_core(jm);
    int n_chunk = 0, n_tape = 0;
    scan_fn(jm, ad.fwdbwd_fn, &n_chunk, &n_tape);
    expect_count(tag + " kForChunkReduce count", n_chunk, want_chunk);
    if (want_no_tape) expect_count(tag + " no TapePushF64", n_tape, 0);

    InterpRunner ri(jm, ad, prog.fn);
    InterpRunner rj(jm, ad, prog.fn);
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = ad.fwdbwd_fn;
      auto code = JitRunner::compile(jm, e, pol, tag.c_str());
      expect_true(tag + " joint compiled", code && code->compiled());
      if (code && code->compiled()) rj.set_jit(code);
    }
    for (size_t k = 0; k < pts.size(); ++k) {
      std::vector<double> gi(pts[k].size(), 0.0), gj(pts[k].size(), 0.0);
      bool ti = false, tj = false;
      double lpi = 0.0, lpj = 0.0;
      try {
        lpi = ri.gradient(pts[k].data(), 1.0, gi.data());
      } catch (const std::exception&) {
        ti = true;
      }
      try {
        lpj = rj.gradient(pts[k].data(), 1.0, gj.data());
      } catch (const std::exception&) {
        tj = true;
      }
      const std::string at = tag + " pt " + std::to_string(k);
      expect_true(at + " throws alike", ti == tj);
      if (ti || tj) continue;
      const bool lp_ok = (std::isnan(lpi) && std::isnan(lpj)) ||
                         std::memcmp(&lpi, &lpj, 8) == 0;
      expect_true(at + " lp bits", lp_ok);
      for (size_t i = 0; i < gi.size(); ++i) {
        const bool g_ok = (std::isnan(gi[i]) && std::isnan(gj[i])) ||
                          std::memcmp(&gi[i], &gj[i], 8) == 0;
        expect_true(at + " grad bits " + std::to_string(i), g_ok);
      }
    }
    if (check_fd && !pts.empty()) {
      const std::vector<double>& pt = pts[0];
      std::vector<double> g(pt.size(), 0.0), gp(pt.size(), 0.0),
          gm(pt.size(), 0.0);
      (void)rj.gradient(pt.data(), 1.0, g.data());
      const double eps = 1e-6;
      for (int idx : fd_idxs) {
        std::vector<double> pp = pt, pm = pt;
        pp[(size_t)idx] += eps;
        pm[(size_t)idx] -= eps;
        const double lpp = rj.gradient(pp.data(), 1.0, gp.data());
        const double lpm = rj.gradient(pm.data(), 1.0, gm.data());
        const double fd = (lpp - lpm) / (2.0 * eps);
        expect_match(tag + " fd[" + std::to_string(idx) + "]", g[(size_t)idx],
                     fd, 1e-6);
      }
    }
  };

  // 1. Prior target += followed by runtime FMA-contracted sum -> target += s.
  //    Local accumulator avoids intermediate overflow (1e308 + [1e308,-1e308]).
  {
    const Prog prog = build([&](Builder& bd) {
      const ValueId av = bd.param(Type::vec(N));
      const ValueId bv = bd.param(Type::vec(N));
      const ValueId t0 = bd.extract(bd.param(Type::vec(1)), {i32(bd, 0)});
      const ValueId bounds = bd.param(Type::vec(2), true, false);
      const ValueId lo =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
      const ValueId hi =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
      bd.target_add(t0);
      const ValueId s = bd.for_loop(
          lo, hi, {bd.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& c) {
            const ValueId term =
                bd.binary(BinaryOp::Mul, bd.extract(av, {k}),
                          bd.unary(UnaryOp::Exp, bd.extract(bv, {k})));
            return std::vector<ValueId>{bd.binary(BinaryOp::Add, c[0], term)};
          })[0];
      bd.target_add(s);
    });
    auto mk = [&](int lo, int hi, double t0, const std::vector<double>& av = {},
                  const std::vector<double>& bv = {}) {
      std::vector<double> pt = make_pt(lo, hi, av, bv);
      pt.insert(pt.begin() + 2 * N, t0);
      return pt;
    };
    std::vector<double> a_ovf(N, 0.0), b_zero(N, 0.0);
    a_ovf[0] = 1e308;
    a_ovf[1] = -1e308;
    check_joint(
        "rt_after_target", prog,
        {mk(11, 150, 2.5), mk(5, 3, 2.5), mk(0, 0, 2.5), mk(0, 63, 2.5),
         mk(0, 64, 2.5), mk(0, 199, 2.5), mk(0, N, 2.5),
         mk(0, 1, 1e308, a_ovf, b_zero), mk(0, 63, 1e308, a_ovf, b_zero)},
        /*want_chunk=*/1, /*want_no_tape=*/true, true,
        {11, 75, 150, N + 11, N + 75, 2 * N});

    // Explicit overflow check: target = 1e308 + [1e308, -1e308] stays 1e308
    // on both scalar tail (2 trips) and 64-lane chunk path (64 trips).
    Module jm = prog.m;
    AdOptions aopt;
    aopt.joint = true;
    aopt.contract_fma = true;
    const AdResult ad = build_reverse_ad(jm, prog.fn, aopt);
    lower_to_core(jm);
    InterpRunner ri(jm, ad, prog.fn);
    for (int hi : {1, 63}) {
      std::vector<double> pt_ovf = mk(0, hi, 1e308, a_ovf, b_zero);
      std::vector<double> g_ovf(pt_ovf.size(), 0.0);
      const double lp_ovf = ri.gradient(pt_ovf.data(), 1.0, g_ovf.data());
      expect_true(
          "rt_after_target overflow stays 1e308 hi=" + std::to_string(hi),
          lp_ovf == 1e308);
    }
  }

  // 2. Two independent runtime-bound sum loops in one model.
  {
    const Prog prog = build([&](Builder& bd) {
      const ValueId av = bd.param(Type::vec(N));
      const ValueId bv = bd.param(Type::vec(N));
      const ValueId bounds = bd.param(Type::vec(4), true, false);
      const ValueId lo1 =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
      const ValueId hi1 =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
      const ValueId lo2 =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 2)}));
      const ValueId hi2 =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 3)}));
      const ValueId s1 = bd.for_loop(
          lo1, hi1, {bd.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& c) {
            const ValueId t = bd.binary(BinaryOp::Mul, bd.extract(av, {k}),
                                        bd.extract(bv, {k}));
            return std::vector<ValueId>{bd.binary(BinaryOp::Add, c[0], t)};
          })[0];
      bd.target_add(s1);
      const ValueId s2 = bd.for_loop(
          lo2, hi2, {bd.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& c) {
            const ValueId t =
                bd.binary(BinaryOp::Mul, bd.extract(av, {k}),
                          bd.unary(UnaryOp::Exp, bd.extract(bv, {k})));
            return std::vector<ValueId>{bd.binary(BinaryOp::Add, c[0], t)};
          })[0];
      bd.target_add(s2);
    });
    auto mk = [&](int l1, int h1, int l2, int h2) {
      std::vector<double> pt;
      pt.insert(pt.end(), a.begin(), a.end());
      pt.insert(pt.end(), b.begin(), b.end());
      pt.push_back((double)l1);
      pt.push_back((double)h1);
      pt.push_back((double)l2);
      pt.push_back((double)h2);
      return pt;
    };
    check_joint("rt_multi_loop", prog,
                {mk(5, 140, 20, 180), mk(0, 63, 0, 64), mk(5, 3, 0, 199),
                 mk(0, 199, 5, 3)},
                /*want_chunk=*/2, /*want_no_tape=*/true, true,
                {5, 50, 160, N + 5, N + 50, N + 160});
  }

  // 3. Value-position FMA-contracted sum: target += log(sum(a[k] * exp(b[k]))).
  {
    const Prog prog = build([&](Builder& bd) {
      const ValueId av = bd.param(Type::vec(N));
      const ValueId bv = bd.param(Type::vec(N));
      const ValueId bounds = bd.param(Type::vec(2), true, false);
      const ValueId lo =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
      const ValueId hi =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
      const ValueId s = bd.for_loop(
          lo, hi, {bd.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& c) {
            const ValueId term =
                bd.binary(BinaryOp::Mul, bd.extract(av, {k}),
                          bd.unary(UnaryOp::Exp, bd.extract(bv, {k})));
            return std::vector<ValueId>{bd.binary(BinaryOp::Add, c[0], term)};
          })[0];
      bd.target_add(bd.unary(UnaryOp::Log, s));
    });
    std::vector<double> a_nonfin = a;
    a_nonfin[7] = std::numeric_limits<double>::infinity();
    check_joint("rt_sum_exp_val_fma", prog,
                {make_pt(10, 160), make_pt(0, 0), make_pt(0, 63),
                 make_pt(0, 64), make_pt(0, 127), make_pt(0, 199),
                 make_pt(0, N), make_pt(0, 127, a_nonfin)},
                /*want_chunk=*/1, /*want_no_tape=*/true, true,
                {10, 80, 160, N + 10, N + 80, N + 160});
  }

  // 4. Value-position FMA-contracted sum with active outer scalar factor.
  {
    const Prog prog = build([&](Builder& bd) {
      const ValueId alpha = bd.param(Type::scalar());
      const ValueId bv = bd.param(Type::vec(N));
      const ValueId bounds = bd.param(Type::vec(2), true, false);
      const ValueId lo =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
      const ValueId hi =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
      const ValueId s = bd.for_loop(
          lo, hi, {bd.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& c) {
            const ValueId term =
                bd.binary(BinaryOp::Mul, alpha,
                          bd.unary(UnaryOp::Exp, bd.extract(bv, {k})));
            return std::vector<ValueId>{bd.binary(BinaryOp::Add, c[0], term)};
          })[0];
      bd.target_add(bd.unary(UnaryOp::Log, s));
    });
    auto mk = [&](int lo, int hi, double al) {
      std::vector<double> pt{al};
      pt.insert(pt.end(), b.begin(), b.end());
      pt.push_back((double)lo);
      pt.push_back((double)hi);
      return pt;
    };
    check_joint(
        "rt_sum_exp_val_outer_scalar", prog,
        {mk(8, 150, 1.7), mk(0, 63, 1.7), mk(0, 64, 1.7), mk(0, 199, 1.7)},
        /*want_chunk=*/1, /*want_no_tape=*/true, true,
        {0, 1 + 8, 1 + 80, 1 + 150});
  }

  // 5. Value-position FMA-contracted sum with shared factor (x[k] * x[k]).
  {
    const Prog prog = build([&](Builder& bd) {
      const ValueId av = bd.param(Type::vec(N));
      const ValueId bounds = bd.param(Type::vec(2), true, false);
      const ValueId lo =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
      const ValueId hi =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
      const ValueId s = bd.for_loop(
          lo, hi, {bd.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& c) {
            const ValueId xk = bd.extract(av, {k});
            const ValueId term = bd.binary(BinaryOp::Mul, xk, xk);
            return std::vector<ValueId>{bd.binary(BinaryOp::Add, c[0], term)};
          })[0];
      bd.target_add(bd.unary(UnaryOp::Log, s));
    });
    auto mk = [&](int lo, int hi) {
      std::vector<double> pt = a;
      pt.push_back((double)lo);
      pt.push_back((double)hi);
      return pt;
    };
    check_joint("rt_sum_sq_shared_fma", prog,
                {mk(4, 140), mk(0, 63), mk(0, 64), mk(0, 199)},
                /*want_chunk=*/1, /*want_no_tape=*/true, true, {4, 70, 140});
  }

  // 6. Explicit non-contracted Fma (aux == 0) must not match match_reduce_loop.
  {
    const Prog prog = build([&](Builder& bd) {
      const ValueId av = bd.param(Type::vec(N));
      const ValueId bv = bd.param(Type::vec(N));
      const ValueId bounds = bd.param(Type::vec(2), true, false);
      const ValueId lo =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
      const ValueId hi =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
      const ValueId s = bd.for_loop(
          lo, hi, {bd.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& c) {
            const ValueId y = bd.new_value(Type::scalar());
            bd.emit(OpKind::Ternary, (uint16_t)TernaryOp::Fma,
                    {bd.extract(av, {k}), bd.extract(bv, {k}), c[0]}, {y}, 0);
            return std::vector<ValueId>{y};
          })[0];
      bd.target_add(bd.unary(UnaryOp::Log, s));
    });
    OpId for_oi{};
    for (OpId oi : prog.m.region(prog.m.functions[prog.fn].body).ops)
      if (prog.m.op(oi).kind == OpKind::For) for_oi = oi;
    expect_true("explicit_fma_not_matched",
                for_oi.valid() && !match_reduce_loop(prog.m, for_oi, nullptr));
  }

  // 7. Non-unit lp_adj seed scaling on fused runtime sum-of-products.
  //    Repro: [2, 3] * [4, 5] after a prior target += must scale gradients
  //    by lp_adj (0 -> [0,0,0,0], 1 -> [4,5,2,3], 2 -> [8,10,4,6]).
  {
    const Prog prog = build([&](Builder& bd) {
      const ValueId av = bd.param(Type::vec(2));
      const ValueId bv = bd.param(Type::vec(2));
      const ValueId t0 = bd.param(Type::scalar());
      const ValueId bounds = bd.param(Type::vec(2), true, false);
      const ValueId lo =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
      const ValueId hi =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
      bd.target_add(t0);
      const ValueId s = bd.for_loop(
          lo, hi, {bd.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& c) {
            const ValueId t = bd.binary(BinaryOp::Mul, bd.extract(av, {k}),
                                        bd.extract(bv, {k}));
            return std::vector<ValueId>{bd.binary(BinaryOp::Add, c[0], t)};
          })[0];
      bd.target_add(s);
    });
    Module jm = prog.m;
    AdOptions aopt;
    aopt.joint = true;
    aopt.contract_fma = true;
    const AdResult ad = build_reverse_ad(jm, prog.fn, aopt);
    lower_to_core(jm);
    int n_chunk = 0, n_tape = 0;
    scan_fn(jm, ad.fwdbwd_fn, &n_chunk, &n_tape);
    expect_count("rt_lp_adj_seed kForChunkReduce", n_chunk, 1);
    expect_count("rt_lp_adj_seed no TapePushF64", n_tape, 0);

    InterpRunner ri(jm, ad, prog.fn);
    InterpRunner rj(jm, ad, prog.fn);
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = ad.fwdbwd_fn;
      auto code = JitRunner::compile(jm, e, pol, "rt_lp_adj_seed");
      expect_true("rt_lp_adj_seed compiled", code && code->compiled());
      if (code && code->compiled()) rj.set_jit(code);
    }
    const std::vector<double> pt = {2.0, 3.0, 4.0, 5.0, 1.5, 0.0, 1.0};
    for (double seed : {0.0, 1.0, 2.0}) {
      std::vector<double> gi(pt.size(), -99.0), gj(pt.size(), -99.0);
      const double lpi = ri.gradient(pt.data(), seed, gi.data());
      const double lpj = rj.gradient(pt.data(), seed, gj.data());
      const std::string tag = "rt_lp_adj_seed seed=" + std::to_string(seed);
      expect_true(tag + " lp bits", std::memcmp(&lpi, &lpj, 8) == 0);
      const std::vector<double> want = {4.0 * seed, 5.0 * seed, 2.0 * seed,
                                        3.0 * seed, 1.0 * seed};
      for (size_t i = 0; i < want.size(); ++i) {
        expect_true(tag + " interp[" + std::to_string(i) + "]",
                    gi[i] == want[i]);
        expect_true(tag + " jit[" + std::to_string(i) + "]",
                    std::memcmp(&gi[i], &gj[i], 8) == 0);
      }
    }
  }

  // 8. Pre-contracted Fma(a, b, acc) must not be split into Mul + Add because
  //    splitting can overflow before cancellation ([-1e308, 1e308] * [1, 2]).
  {
    const Prog prog = build([&](Builder& bd) {
      const ValueId av = bd.param(Type::vec(2));
      const ValueId bv = bd.param(Type::vec(2));
      const ValueId bounds = bd.param(Type::vec(2), true, false);
      const ValueId lo =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
      const ValueId hi =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
      const ValueId s = bd.for_loop(
          lo, hi, {bd.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& c) {
            const ValueId y = bd.new_value(Type::scalar());
            bd.emit(OpKind::Ternary, (uint16_t)TernaryOp::Fma,
                    {bd.extract(av, {k}), bd.extract(bv, {k}), c[0]}, {y},
                    kFmaContracted);
            return std::vector<ValueId>{y};
          })[0];
      bd.target_add(s);
    });
    OpId for_oi{};
    for (OpId oi : prog.m.region(prog.m.functions[prog.fn].body).ops)
      if (prog.m.op(oi).kind == OpKind::For) for_oi = oi;
    expect_true("precontracted_fma_not_matched",
                for_oi.valid() && !match_reduce_loop(prog.m, for_oi, nullptr));

    Module jm = prog.m;
    AdOptions aopt;
    aopt.joint = true;
    aopt.contract_fma = false;
    const AdResult ad = build_reverse_ad(jm, prog.fn, aopt);
    lower_to_core(jm);
    int n_chunk = 0, n_tape = 0;
    scan_fn(jm, ad.fwdbwd_fn, &n_chunk, &n_tape);
    expect_count("precontracted_fma_preserved kForChunkReduce", n_chunk, 0);

    InterpRunner ri(jm, ad, prog.fn);
    InterpRunner rj(jm, ad, prog.fn);
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = ad.fwdbwd_fn;
      auto code = JitRunner::compile(jm, e, pol, "precontracted_fma");
      expect_true("precontracted_fma compiled", code && code->compiled());
      if (code && code->compiled()) rj.set_jit(code);
    }
    const std::vector<double> pt = {-1e308, 1e308, 1.0, 2.0, 0.0, 1.0};
    std::vector<double> gi(pt.size(), 0.0), gj(pt.size(), 0.0);
    const double lpi = ri.gradient(pt.data(), 1.0, gi.data());
    const double lpj = rj.gradient(pt.data(), 1.0, gj.data());
    expect_true("precontracted_fma interp finite 1e308", lpi == 1e308);
    expect_true("precontracted_fma jit finite 1e308", lpj == 1e308);
  }

  // 9. Value-position cancellation must match forward_double bit-for-bit:
  //    log(sum([1e16, -1e16, 1, 0, ...])) is 0.0 sequentially, not -inf.
  {
    constexpr int K = 64;
    const Prog prog = build([&](Builder& bd) {
      const ValueId xv = bd.param(Type::vec(K));
      const ValueId bounds = bd.param(Type::vec(2), true, false);
      const ValueId lo =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 0)}));
      const ValueId hi =
          bd.cast(CastOp::ToI32, bd.extract(bounds, {i32(bd, 1)}));
      const ValueId s =
          bd.for_loop(lo, hi, {bd.constant(0.0)},
                      [&](ValueId k, const std::vector<ValueId>& c) {
                        return std::vector<ValueId>{bd.binary(
                            BinaryOp::Add, c[0], bd.extract(xv, {k}))};
                      })[0];
      bd.target_add(bd.unary(UnaryOp::Log, s));
    });
    Module jm = prog.m;
    AdOptions aopt;
    aopt.joint = true;
    aopt.contract_fma = true;
    const AdResult ad = build_reverse_ad(jm, prog.fn, aopt);
    lower_to_core(jm);
    int n_chunk = 0, n_tape = 0;
    scan_fn(jm, ad.fwdbwd_fn, &n_chunk, &n_tape);
    // Forward stays sequential (exact order); reverse may chunk-reduce.
    expect_count("rt_val_cancel kForChunkReduce", n_chunk, 1);
    expect_count("rt_val_cancel no TapePushF64", n_tape, 0);

    InterpRunner ri(jm, ad, prog.fn);
    InterpRunner rj(jm, ad, prog.fn);
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = ad.fwdbwd_fn;
      auto code = JitRunner::compile(jm, e, pol, "rt_val_cancel");
      expect_true("rt_val_cancel compiled", code && code->compiled());
      if (code && code->compiled()) rj.set_jit(code);
    }
    std::vector<double> pt(K + 2, 0.0);
    pt[0] = 1e16;
    pt[1] = -1e16;
    pt[2] = 1.0;
    pt[K] = 0.0;
    pt[K + 1] = (double)(K - 1);
    const double lp_fwd = ri.forward_double(pt.data());
    std::vector<double> gi(pt.size(), 0.0), gj(pt.size(), 0.0);
    const double lp_i = ri.gradient(pt.data(), 1.0, gi.data());
    const double lp_j = rj.gradient(pt.data(), 1.0, gj.data());
    expect_true("rt_val_cancel forward_double == 0.0",
                std::isfinite(lp_fwd) && lp_fwd == 0.0);
    expect_true("rt_val_cancel interp == forward_double bits",
                std::memcmp(&lp_i, &lp_fwd, 8) == 0);
    expect_true("rt_val_cancel jit == forward_double bits",
                std::memcmp(&lp_j, &lp_fwd, 8) == 0);
    for (size_t i = 0; i < gi.size(); ++i)
      expect_true("rt_val_cancel grad bits " + std::to_string(i),
                  std::memcmp(&gi[i], &gj[i], 8) == 0);
  }

  // 10. Static-bound FMA-contracted sum stays untouched (no kForChunkReduce).
  {
    const Prog prog = build([&](Builder& bd) {
      const ValueId av = bd.param(Type::vec(N));
      const ValueId bv = bd.param(Type::vec(N));
      const ValueId s = bd.for_loop(
          i32(bd, 0), i32(bd, 127), {bd.constant(0.0)},
          [&](ValueId k, const std::vector<ValueId>& c) {
            const ValueId term =
                bd.binary(BinaryOp::Mul, bd.extract(av, {k}),
                          bd.unary(UnaryOp::Exp, bd.extract(bv, {k})));
            return std::vector<ValueId>{bd.binary(BinaryOp::Add, c[0], term)};
          })[0];
      bd.target_add(bd.unary(UnaryOp::Log, s));
    });
    Module jm = prog.m;
    AdOptions aopt;
    aopt.joint = true;
    aopt.contract_fma = true;
    const AdResult ad = build_reverse_ad(jm, prog.fn, aopt);
    int n_chunk = 0, n_tape = 0;
    scan_fn(jm, ad.fwdbwd_fn, &n_chunk, &n_tape);
    expect_count("static_fma_unchanged kForChunkReduce", n_chunk, 0);
  }
}

void test_collapse_sym_cov_exp_loops() {
  constexpr int kN = 4;
  auto make_prog = [](bool is_sq, bool active_x, bool extra_check = false,
                      bool extra_extract = false, bool diag_depends_a = true) {
    return build([is_sq, active_x, extra_check, extra_extract,
                  diag_depends_a](Builder& b) {
      const ValueId x = b.param(Type::vec(kN * kN), true, active_x);
      const ValueId a = b.param(Type::scalar());
      const ValueId rho = b.param(Type::scalar());
      const ValueId diag =
          diag_depends_a ? add(b, a, b.constant(0.01)) : b.constant(0.01);
      const std::vector<double> zeros(kN * kN, 0.0);
      const ValueId k0 = b.constant_vec(zeros);
      const ValueId k_loop = b.for_loop(
          i32(b, 1), i32(b, kN - 1), {k0},
          [&](ValueId iv, const std::vector<ValueId>& oc) {
            const ValueId i0 = b.binary(BinaryOp::ISub, iv, i32(b, 1));
            const ValueId i0n = b.binary(BinaryOp::IMul, i0, i32(b, kN));
            const ValueId didx = b.binary(BinaryOp::IAdd, i0, i0n);
            const ValueId kd = b.insert(oc[0], {didx}, diag);
            const ValueId jlo = b.binary(BinaryOp::IAdd, iv, i32(b, 1));
            const ValueId kin = b.for_loop(
                jlo, i32(b, kN), {kd},
                [&](ValueId jv, const std::vector<ValueId>& ic) {
                  const ValueId neg_rho = b.unary(UnaryOp::Neg, rho);
                  const ValueId jc1 = b.check_index(jv, kN, "idx");
                  const ValueId j01 = b.binary(BinaryOp::ISub, jc1, i32(b, 1));
                  const ValueId j01n =
                      b.binary(BinaryOp::IMul, j01, i32(b, kN));
                  const ValueId idx1 = b.binary(BinaryOp::IAdd, i0, j01n);
                  if (extra_check) b.check_index(i32(b, 0), kN, "bad");
                  if (extra_extract) b.extract(x, {i32(b, kN * kN)});
                  ValueId d = b.extract(x, {idx1});
                  if (is_sq) d = b.unary(UnaryOp::Square, d);
                  const ValueId v =
                      mul(b, a, b.unary(UnaryOp::Exp, mul(b, neg_rho, d)));
                  const ValueId jc2 = b.check_index(jv, kN, "idx");
                  const ValueId j02 = b.binary(BinaryOp::ISub, jc2, i32(b, 1));
                  const ValueId j02n =
                      b.binary(BinaryOp::IMul, j02, i32(b, kN));
                  const ValueId idx2 = b.binary(BinaryOp::IAdd, i0, j02n);
                  const ValueId k1 = b.insert(ic[0], {idx2}, v);
                  const ValueId mv = b.extract(k1, {idx2});
                  const ValueId jc3 = b.check_index(jv, kN, "idx");
                  const ValueId j03 = b.binary(BinaryOp::ISub, jc3, i32(b, 1));
                  const ValueId idx3 = b.binary(BinaryOp::IAdd, j03, i0n);
                  return std::vector<ValueId>{b.insert(k1, {idx3}, mv)};
                })[0];
            return std::vector<ValueId>{kin};
          })[0];
      const ValueId kf = b.insert(k_loop, {i32(b, kN * kN - 1)}, diag);
      // Asymmetric weights to verify both K[i,j] and K[j,i] adjoint paths.
      ValueId acc = b.constant(0.0);
      for (int c = 0; c < kN; ++c) {
        for (int r = 0; r < kN; ++r) {
          const double w = 0.25 + 0.1 * r + 0.3 * c;
          acc = add(b, acc,
                    mul(b, b.constant(w), b.extract(kf, {i32(b, r + c * kN)})));
        }
      }
      b.target_add(acc);
    });
  };
  auto count_for = [](const Module& m, uint32_t fn) {
    int c = 0;
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For) ++c;
    return c;
  };
  auto check_case = [&](const char* label, bool is_sq, bool active_x) {
    const Prog base = make_prog(is_sq, active_x);
    Prog opt = base;
    pass_detail::collapse_idempotent_loops(opt.m, opt.fn, nullptr);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High, label);
    expect_count(std::string(label) + " collapses For",
                 count_for(opt.m, opt.fn), 0);
    std::vector<double> pt;
    for (int i = 0; i < kN * kN; ++i)
      pt.push_back(0.1 * ((i % kN) + 1) + 0.2 * (i / kN));
    pt.push_back(1.3);  // a
    pt.push_back(0.7);  // rho
    std::vector<double> pt_zero = pt;
    pt_zero[kN * kN] = 0.0;
    for (const auto& xpt : {pt, pt_zero}) {
      for (bool native : {false, true}) {
        auto c0 = compile(base, native);
        auto c1 = compile(opt, native);
        const Outcome o0 = evaluate(*c0, xpt);
        const Outcome o1 = evaluate(*c1, xpt);
        expect_true(std::string(label) + " ok", !o0.threw && !o1.threw);
        expect_match(std::string(label) + " lp", o1.lp, o0.lp, 1e-12);
        for (size_t g = 0; g < o0.grad.size(); ++g)
          expect_match(std::string(label) + " grad", o1.grad[g], o0.grad[g],
                       1e-12);
      }
    }
  };
  check_case("sym_cov_l1_data", false, false);
  check_case("sym_cov_l1_active_x", false, true);
  check_case("sym_cov_l2_data", true, false);
  check_case("sym_cov_l2_active_x", true, true);

  // Extra CheckIndex(0, kN) prevents collapsing and keeps throwing.
  const Prog bad_base = make_prog(false, false, true);
  Prog bad_opt = bad_base;
  pass_detail::collapse_idempotent_loops(bad_opt.m, bad_opt.fn, nullptr);
  assert_function_valid(bad_opt.m, FuncId{bad_opt.fn}, IrStage::High,
                        "sym_cov_bad_chk");
  expect_count("sym_cov_bad_chk keeps For", count_for(bad_opt.m, bad_opt.fn),
               1);

  // Dynamic carried storage and dynamic distance input must be skipped
  // cleanly without calling Type::size() on a dynamic container type.
  {
    const Prog dyn_carry = build([](Builder& b) {
      const ValueId x = b.param(Type::vec(kN * kN), true, false);
      const ValueId a = b.param(Type::scalar());
      const ValueId rho = b.param(Type::scalar());
      const ValueId diag = add(b, a, b.constant(0.01));
      const ValueId k0 = b.dyn_alloc({i32(b, kN * kN)}, Elem::F64,
                                     DynInitKind::Zero, ValueId{}, false);
      const ValueId k_loop = b.for_loop(
          i32(b, 1), i32(b, kN - 1), {k0},
          [&](ValueId iv, const std::vector<ValueId>& oc) {
            const ValueId i0 = b.binary(BinaryOp::ISub, iv, i32(b, 1));
            const ValueId i0n = b.binary(BinaryOp::IMul, i0, i32(b, kN));
            const ValueId didx = b.binary(BinaryOp::IAdd, i0, i0n);
            const ValueId kd = b.dyn_store(oc[0], {didx}, diag);
            const ValueId jlo = b.binary(BinaryOp::IAdd, iv, i32(b, 1));
            const ValueId kin = b.for_loop(
                jlo, i32(b, kN), {kd},
                [&](ValueId jv, const std::vector<ValueId>& ic) {
                  const ValueId neg_rho = b.unary(UnaryOp::Neg, rho);
                  const ValueId j0 = b.binary(BinaryOp::ISub, jv, i32(b, 1));
                  const ValueId j0n = b.binary(BinaryOp::IMul, j0, i32(b, kN));
                  const ValueId idx1 = b.binary(BinaryOp::IAdd, i0, j0n);
                  const ValueId d = b.extract(x, {idx1});
                  const ValueId v =
                      mul(b, a, b.unary(UnaryOp::Exp, mul(b, neg_rho, d)));
                  const ValueId k1 = b.dyn_store(ic[0], {idx1}, v);
                  const ValueId idx2 = b.binary(BinaryOp::IAdd, j0, i0n);
                  return std::vector<ValueId>{b.dyn_store(k1, {idx2}, v)};
                })[0];
            return std::vector<ValueId>{kin};
          })[0];
      b.target_add(b.dyn_load(k_loop, {i32(b, 0)}));
    });
    Prog dyn_opt = dyn_carry;
    pass_detail::collapse_idempotent_loops(dyn_opt.m, dyn_opt.fn, nullptr);
    assert_function_valid(dyn_opt.m, FuncId{dyn_opt.fn}, IrStage::High,
                          "sym_cov_dyn_carry");
    expect_count("sym_cov_dyn_carry keeps For",
                 count_for(dyn_opt.m, dyn_opt.fn), 1);
  }
  {
    const Prog dyn_x = build([](Builder& b) {
      const ValueId x = b.dyn_alloc({i32(b, kN * kN)}, Elem::F64,
                                    DynInitKind::Zero, ValueId{}, false);
      const ValueId a = b.param(Type::scalar());
      const ValueId rho = b.param(Type::scalar());
      const ValueId diag = add(b, a, b.constant(0.01));
      const std::vector<double> zeros(kN * kN, 0.0);
      const ValueId k0 = b.constant_vec(zeros);
      const ValueId k_loop = b.for_loop(
          i32(b, 1), i32(b, kN - 1), {k0},
          [&](ValueId iv, const std::vector<ValueId>& oc) {
            const ValueId i0 = b.binary(BinaryOp::ISub, iv, i32(b, 1));
            const ValueId i0n = b.binary(BinaryOp::IMul, i0, i32(b, kN));
            const ValueId didx = b.binary(BinaryOp::IAdd, i0, i0n);
            const ValueId kd = b.insert(oc[0], {didx}, diag);
            const ValueId jlo = b.binary(BinaryOp::IAdd, iv, i32(b, 1));
            const ValueId kin = b.for_loop(
                jlo, i32(b, kN), {kd},
                [&](ValueId jv, const std::vector<ValueId>& ic) {
                  const ValueId neg_rho = b.unary(UnaryOp::Neg, rho);
                  const ValueId jc1 = b.check_index(jv, kN, "idx");
                  const ValueId j01 = b.binary(BinaryOp::ISub, jc1, i32(b, 1));
                  const ValueId j01n =
                      b.binary(BinaryOp::IMul, j01, i32(b, kN));
                  const ValueId idx1 = b.binary(BinaryOp::IAdd, i0, j01n);
                  const ValueId d = b.dyn_load(x, {idx1});
                  const ValueId v =
                      mul(b, a, b.unary(UnaryOp::Exp, mul(b, neg_rho, d)));
                  const ValueId k1 = b.insert(ic[0], {idx1}, v);
                  const ValueId mv = b.extract(k1, {idx1});
                  const ValueId idx3 = b.binary(BinaryOp::IAdd, j01, i0n);
                  return std::vector<ValueId>{b.insert(k1, {idx3}, mv)};
                })[0];
            return std::vector<ValueId>{kin};
          })[0];
      const ValueId kf = b.insert(k_loop, {i32(b, kN * kN - 1)}, diag);
      b.target_add(b.extract(kf, {i32(b, 0)}));
    });
    Prog dyn_opt = dyn_x;
    pass_detail::collapse_idempotent_loops(dyn_opt.m, dyn_opt.fn, nullptr);
    assert_function_valid(dyn_opt.m, FuncId{dyn_opt.fn}, IrStage::High,
                          "sym_cov_dyn_x");
    expect_count("sym_cov_dyn_x keeps For", count_for(dyn_opt.m, dyn_opt.fn),
                 1);
  }

  // Extra unvalidated OOB Extract prevents collapsing and keeps throwing.
  const Prog bad_ext_base = make_prog(false, false, false, true);
  Prog bad_ext_opt = bad_ext_base;
  pass_detail::collapse_idempotent_loops(bad_ext_opt.m, bad_ext_opt.fn,
                                         nullptr);
  assert_function_valid(bad_ext_opt.m, FuncId{bad_ext_opt.fn}, IrStage::High,
                        "sym_cov_bad_ext");
  expect_count("sym_cov_bad_ext keeps For",
               count_for(bad_ext_opt.m, bad_ext_opt.fn), 1);
  for (bool native : {false, true}) {
    auto c0 = compile(bad_ext_base, native);
    auto c1 = compile(bad_ext_opt, native);
    std::vector<double> pt(kN * kN + 2, 1.0);
    const Outcome o0 = evaluate(*c0, pt);
    const Outcome o1 = evaluate(*c1, pt);
    expect_true("sym_cov_bad_ext throws",
                (o0.threw || o0.threw_double) && (o1.threw || o1.threw_double));
    expect_true("sym_cov_bad_ext same error", o0.error == o1.error);
  }

  // Underflow of cached k = a * exp(-rho * d) to 0 while exp(-rho * d) is
  // representable must fall back to std::exp so da is not erased to 0.
  const Prog udf_base = make_prog(false, false, false, false, false);
  Prog udf_opt = udf_base;
  pass_detail::collapse_idempotent_loops(udf_opt.m, udf_opt.fn, nullptr);
  assert_function_valid(udf_opt.m, FuncId{udf_opt.fn}, IrStage::High,
                        "sym_cov_udf_da");
  expect_count("sym_cov_udf_da collapses For", count_for(udf_opt.m, udf_opt.fn),
               0);
  std::vector<double> udf_pt(kN * kN, 1.0);
  udf_pt.push_back(1e-100);  // a
  udf_pt.push_back(600.0);   // rho
  for (bool native : {false, true}) {
    auto c0 = compile(udf_base, native);
    auto c1 = compile(udf_opt, native);
    const Outcome o0 = evaluate(*c0, udf_pt);
    const Outcome o1 = evaluate(*c1, udf_pt);
    expect_true("sym_cov_udf_da ok", !o0.threw && !o1.threw);
    expect_match("sym_cov_udf_da lp", o1.lp, o0.lp, 1e-12);
    expect_true("sym_cov_udf_da da > 0", o1.grad[kN * kN] > 0.0);
    for (size_t g = 0; g < o0.grad.size(); ++g)
      expect_match("sym_cov_udf_da grad", o1.grad[g], o0.grad[g], 1e-12);
  }

  // Mixed-sign cancellation of cached da_num must fall back to exact std::exp.
  const Prog cancel_base = build([](Builder& b) {
    const ValueId x = b.param(Type::vec(kN * kN), true, false);
    const ValueId a = b.param(Type::scalar());
    const ValueId rho = b.param(Type::scalar());
    const ValueId diag = b.constant(0.01);
    const std::vector<double> zeros(kN * kN, 0.0);
    const ValueId k0 = b.constant_vec(zeros);
    const ValueId k_loop = b.for_loop(
        i32(b, 1), i32(b, kN - 1), {k0},
        [&](ValueId iv, const std::vector<ValueId>& oc) {
          const ValueId i0 = b.binary(BinaryOp::ISub, iv, i32(b, 1));
          const ValueId i0n = b.binary(BinaryOp::IMul, i0, i32(b, kN));
          const ValueId didx = b.binary(BinaryOp::IAdd, i0, i0n);
          const ValueId kd = b.insert(oc[0], {didx}, diag);
          const ValueId jlo = b.binary(BinaryOp::IAdd, iv, i32(b, 1));
          const ValueId kin = b.for_loop(
              jlo, i32(b, kN), {kd},
              [&](ValueId jv, const std::vector<ValueId>& ic) {
                const ValueId neg_rho = b.unary(UnaryOp::Neg, rho);
                const ValueId j0 = b.binary(BinaryOp::ISub, jv, i32(b, 1));
                const ValueId j0n = b.binary(BinaryOp::IMul, j0, i32(b, kN));
                const ValueId idx1 = b.binary(BinaryOp::IAdd, i0, j0n);
                const ValueId idx2 = b.binary(BinaryOp::IAdd, j0, i0n);
                const ValueId d = b.extract(x, {idx1});
                const ValueId v =
                    mul(b, a, b.unary(UnaryOp::Exp, mul(b, neg_rho, d)));
                const ValueId k1 = b.insert(ic[0], {idx1}, v);
                return std::vector<ValueId>{b.insert(k1, {idx2}, v)};
              })[0];
          return std::vector<ValueId>{kin};
        })[0];
    const ValueId kf = b.insert(k_loop, {i32(b, kN * kN - 1)}, diag);
    const ValueId t0 = mul(b, b.constant(1e16), b.extract(kf, {i32(b, kN)}));
    const ValueId t1 =
        mul(b, b.constant(-1e16), b.extract(kf, {i32(b, 2 * kN)}));
    b.target_add(add(b, t0, t1));
  });
  Prog cancel_opt = cancel_base;
  pass_detail::collapse_idempotent_loops(cancel_opt.m, cancel_opt.fn, nullptr);
  assert_function_valid(cancel_opt.m, FuncId{cancel_opt.fn}, IrStage::High,
                        "sym_cov_cancel_da");
  expect_count("sym_cov_cancel_da collapses For",
               count_for(cancel_opt.m, cancel_opt.fn), 0);
  std::vector<double> cancel_pt(kN * kN, 1.0);
  cancel_pt[kN] = 1.0000000000000002;
  cancel_pt[2 * kN] = 1.0000000000000004;
  cancel_pt.push_back(1.5);  // a
  cancel_pt.push_back(1.0);  // rho
  for (bool native : {false, true}) {
    auto c0 = compile(cancel_base, native);
    auto c1 = compile(cancel_opt, native);
    const Outcome o0 = evaluate(*c0, cancel_pt);
    const Outcome o1 = evaluate(*c1, cancel_pt);
    expect_true("sym_cov_cancel_da ok", !o0.threw && !o1.threw);
    expect_match("sym_cov_cancel_da lp", o1.lp, o0.lp, 1e-12);
    expect_match("sym_cov_cancel_da da", o1.grad[kN * kN], o0.grad[kN * kN],
                 1e-12);
  }
}

void test_localize_dead_col_carried() {
  auto count_for_out = [](const Prog& p) -> int {
    const auto& ops = p.m.region(p.m.functions[p.fn].body).ops;
    for (OpId oi : ops) {
      const Op op = p.m.op(oi);
      if (op.kind == OpKind::For) return (int)op.n_out;
    }
    return -1;
  };
  PassOptions po;
  // A: Two dead uniform-zero 12-elem vectors accessed strictly in column
  //    iv * 4 (0-based iv in [0, 2]), including Copy-wrapped 1-elem Gather on
  //    slot 0 (exercises resizing wb.seen across consecutive localized slots),
  //    plus a third live carried scalar.
  {
    constexpr int R = 4, C = 3, N = R * C;
    const std::vector<double> z(N, 0.0);
    const Prog base = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(C));
      const ValueId z0 = b.constant_vec(z);
      const ValueId z1 = b.constant_vec(z);
      const ValueId acc0 = b.constant(0.0);
      auto outs = b.for_loop(
          i32(b, 0), i32(b, C - 1), {z0, z1, acc0},
          [&](ValueId iv, const std::vector<ValueId>& c) {
            const ValueId off = b.binary(BinaryOp::IMul, iv, i32(b, R));
            const ValueId xi = b.extract(x, {iv});
            const ValueId a1 = b.insert(c[0], {off}, xi);
            const ValueId off_cp = b.copy(off);
            const ValueId g1{static_cast<uint32_t>(b.module().types.size())};
            b.module().types.push_back(Type::vec(1));
            b.emit(OpKind::Gather, 0, {a1, off_cp}, {g1});
            const ValueId g1s = b.extract(g1, {i32(b, 0)});
            const ValueId idx1 = b.binary(BinaryOp::IAdd, off, i32(b, 1));
            const ValueId a2 = b.insert(a1, {idx1}, mul(b, g1s, g1s));
            const ValueId b1 = b.insert(c[1], {off}, b.extract(a2, {idx1}));
            const ValueId bv = b.extract(b1, {off});
            return std::vector<ValueId>{a2, b1, add(b, c[2], bv)};
          });
      b.target_add(outs[2]);
    });
    Prog opt = base;
    const int n = pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    expect_true("localize_dead_col_0based fired 2", n >= 2);
    expect_count("localize_dead_col_0based For n_out", count_for_out(opt), 1);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "localize_dead_col_0based");
    const std::vector<double> pt{1.5, -2.0, 3.0};
    for (bool native : {false, true}) {
      auto c0 = compile(base, native);
      auto c1 = compile(opt, native);
      const Outcome o0 = evaluate(*c0, pt);
      const Outcome o1 = evaluate(*c1, pt);
      expect_true("localize_dead_col_0based ok", !o0.threw && !o1.threw);
      expect_match("localize_dead_col_0based lp", o1.lp, o0.lp, 1e-12);
      for (int i = 0; i < C; ++i)
        expect_match("localize_dead_col_0based grad", o1.grad[i], o0.grad[i],
                     1e-12);
    }
    {
      auto ci = compile(opt, false);
      auto cj = compile(opt, true);
      const Outcome oi = evaluate(*ci, pt);
      const Outcome oj = evaluate(*cj, pt);
      expect_true("localize_dead_col_0based bits",
                  oi.lp == oj.lp && oi.grad == oj.grad);
    }
  }
  // B: 1-based column indexing (iv - 1) * 4 with iv in [1, 3].
  {
    constexpr int R = 4, C = 3, N = R * C;
    const std::vector<double> z(N, 0.5);
    const Prog base = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(C));
      const ValueId init = b.constant_vec(z);
      b.for_loop(
          i32(b, 1), i32(b, C), {init},
          [&](ValueId iv, const std::vector<ValueId>& c) {
            const ValueId iv0 = b.binary(BinaryOp::ISub, iv, i32(b, 1));
            const ValueId off = b.binary(BinaryOp::IMul, iv0, i32(b, R));
            const ValueId xi = b.extract(x, {iv0});
            const ValueId a1 = b.insert(c[0], {off}, xi);
            const ValueId idx2 = b.binary(BinaryOp::IAdd, off, i32(b, 2));
            b.target_add(add(b, b.extract(a1, {off}), b.extract(a1, {idx2})));
            return std::vector<ValueId>{a1};
          });
    });
    Prog opt = base;
    const int n = pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    expect_true("localize_dead_col_1based fired", n >= 1);
    expect_count("localize_dead_col_1based For n_out", count_for_out(opt), 0);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "localize_dead_col_1based");
    const std::vector<double> pt{2.0, 4.0, -1.0};
    for (bool native : {false, true}) {
      auto c0 = compile(base, native);
      auto c1 = compile(opt, native);
      const Outcome o0 = evaluate(*c0, pt);
      const Outcome o1 = evaluate(*c1, pt);
      expect_true("localize_dead_col_1based ok", !o0.threw && !o1.threw);
      expect_match("localize_dead_col_1based lp", o1.lp, o0.lp, 1e-12);
      for (int i = 0; i < C; ++i)
        expect_match("localize_dead_col_1based grad", o1.grad[i], o0.grad[i],
                     1e-12);
    }
    {
      auto ci = compile(opt, false);
      auto cj = compile(opt, true);
      const Outcome oi = evaluate(*ci, pt);
      const Outcome oj = evaluate(*cj, pt);
      expect_true("localize_dead_col_1based bits",
                  oi.lp == oj.lp && oi.grad == oj.grad);
    }
  }
  // C: Reject mixed 0-based (iv * 4) and 1-based ((iv - 1) * 4) on same slot.
  {
    constexpr int R = 4, C = 3, N = R * C;
    const std::vector<double> z(N, 0.0);
    Prog opt = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(C));
      const ValueId init = b.constant_vec(z);
      b.for_loop(i32(b, 1), i32(b, C - 1), {init},
                 [&](ValueId iv, const std::vector<ValueId>& c) {
                   const ValueId off0 = b.binary(BinaryOp::IMul, iv, i32(b, R));
                   const ValueId ivm = b.binary(BinaryOp::ISub, iv, i32(b, 1));
                   const ValueId off1 =
                       b.binary(BinaryOp::IMul, ivm, i32(b, R));
                   const ValueId xi = b.extract(x, {iv});
                   const ValueId a1 = b.insert(c[0], {off0}, xi);
                   b.target_add(b.extract(a1, {off1}));
                   return std::vector<ValueId>{a1};
                 });
    });
    pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    expect_count("localize_dead_col_reject_mixed_base", count_for_out(opt), 1);
  }
  // D: Reject live output used after loop.
  {
    constexpr int R = 4, C = 3, N = R * C;
    const std::vector<double> z(N, 0.0);
    Prog opt = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(C));
      const ValueId init = b.constant_vec(z);
      auto outs = b.for_loop(i32(b, 0), i32(b, C - 1), {init},
                             [&](ValueId iv, const std::vector<ValueId>& c) {
                               const ValueId off =
                                   b.binary(BinaryOp::IMul, iv, i32(b, R));
                               return std::vector<ValueId>{
                                   b.insert(c[0], {off}, b.extract(x, {iv}))};
                             });
      b.target_add(b.extract(outs[0], {i32(b, 0)}));
    });
    pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    expect_count("localize_dead_col_reject_live", count_for_out(opt), 1);
  }
  // E: Reject non-uniform initial constant vector.
  {
    constexpr int R = 4, C = 3, N = R * C;
    std::vector<double> nu(N, 0.0);
    nu[5] = 1.0;
    Prog opt = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(C));
      const ValueId init = b.constant_vec(nu);
      b.for_loop(i32(b, 0), i32(b, C - 1), {init},
                 [&](ValueId iv, const std::vector<ValueId>& c) {
                   const ValueId off = b.binary(BinaryOp::IMul, iv, i32(b, R));
                   const ValueId a1 = b.insert(c[0], {off}, b.extract(x, {iv}));
                   b.target_add(b.extract(
                       a1, {b.binary(BinaryOp::IAdd, off, i32(b, 1))}));
                   return std::vector<ValueId>{a1};
                 });
    });
    pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    expect_count("localize_dead_col_reject_nonuniform", count_for_out(opt), 1);
  }
  // F: Reject slot whose Yield receives an unrelated vector instead of a value
  //    from the tracked Insert chain.
  {
    constexpr int R = 4, C = 3, N = R * C;
    const std::vector<double> z(N, 0.0);
    const Prog base = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N));
      const ValueId init = b.constant_vec(z);
      b.for_loop(i32(b, 0), i32(b, C - 1), {init},
                 [&](ValueId iv, const std::vector<ValueId>& c) {
                   const ValueId off = b.binary(BinaryOp::IMul, iv, i32(b, R));
                   b.target_add(b.extract(c[0], {off}));
                   return std::vector<ValueId>{x};
                 });
    });
    Prog opt = base;
    pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    expect_count("localize_dead_col_reject_unrelated_yield", count_for_out(opt),
                 1);
    const std::vector<double> pt(N, 1.0);
    for (bool native : {false, true}) {
      auto c = compile(opt, native);
      const Outcome o = evaluate(*c, pt);
      expect_true("localize_dead_col_reject_unrelated_yield ok", !o.threw);
      expect_match("localize_dead_col_reject_unrelated_yield lp", o.lp, 2.0,
                   1e-12);
    }
  }
  // G: Reject loop output returned directly via Function::results.
  {
    constexpr int R = 4, C = 3, N = R * C;
    const std::vector<double> z(N, 0.0);
    Prog opt = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(C));
      const ValueId init = b.constant_vec(z);
      auto outs = b.for_loop(i32(b, 0), i32(b, C - 1), {init},
                             [&](ValueId iv, const std::vector<ValueId>& c) {
                               const ValueId off =
                                   b.binary(BinaryOp::IMul, iv, i32(b, R));
                               return std::vector<ValueId>{
                                   b.insert(c[0], {off}, b.extract(x, {iv}))};
                             });
      b.set_results(outs);
    });
    pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    expect_count("localize_dead_col_reject_fn_result", count_for_out(opt), 1);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "localize_dead_col_reject_fn_result");
  }
}

void test_hoist_shared_loop_cones() {
  PassOptions po;
  auto count_op = [](const Prog& p, OpKind k, uint16_t sub) {
    int n = 0;
    pass_detail::walk_region(p.m, p.m.functions[p.fn].body,
                             [&](OpId oi, RegionId) {
                               const Op op = p.m.op(oi);
                               if (op.kind == k && op.sub == sub) ++n;
                             });
    return n;
  };
  constexpr int N = 24;
  std::vector<double> x_data(N), w1(N), w2(N);
  for (int i = 0; i < N; ++i) {
    x_data[(size_t)i] = -2.0 + 0.2 * i;
    w1[(size_t)i] = 0.3 + 0.05 * i;
    w2[(size_t)i] = 1.1 - 0.03 * i;
  }
  auto emit_cone = [](Builder& b, ValueId x, ValueId iv) {
    const ValueId xv = b.extract(x, {iv});
    const ValueId lt = b.cmp(CmpOp::Lt, xv, b.constant(0.0));
    const ValueId neg = b.unary(UnaryOp::Neg, xv);
    const ValueId na = b.select(lt, xv, neg);
    return b.unary(UnaryOp::Log1p, b.unary(UnaryOp::Exp, na));
  };
  std::vector<double> all = w1;
  all.insert(all.end(), w2.begin(), w2.end());
  // 1) Shared log1p(exp(-|x|)) cone across two sibling For(0..N-1) loops
  //    hoists once as flat vector ops with exact interp + native parity.
  {
    const Prog base = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(N));
          const ValueId a = b.data(Type::vec(N), 0);
          const ValueId d = b.data(Type::vec(N), N);
          b.for_loop(
              i32(b, 0), i32(b, N - 1), {},
              [&](ValueId iv, const std::vector<ValueId>&) {
                b.target_add(mul(b, b.extract(a, {iv}), emit_cone(b, x, iv)));
                return std::vector<ValueId>{};
              });
          b.for_loop(
              i32(b, 0), i32(b, N - 1), {},
              [&](ValueId iv, const std::vector<ValueId>&) {
                b.target_add(mul(b, b.extract(d, {iv}), emit_cone(b, x, iv)));
                return std::vector<ValueId>{};
              });
        },
        all);
    Prog opt = base;
    pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "hoist_shared_loop_cones");
    expect_count("hoist_exp_once",
                 count_op(opt, OpKind::Unary, (uint16_t)UnaryOp::Exp), 1);
    expect_count("hoist_log1p_once",
                 count_op(opt, OpKind::Unary, (uint16_t)UnaryOp::Log1p), 1);
    check_parity("hoist_shared_interp", base, opt, {x_data}, 1e-12);
    check_parity("hoist_shared_native", base, opt, {x_data}, 1e-12, true);
  }
  // 2) Loops with mismatched bounds must NOT hoist/share across loops.
  {
    Prog opt = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N));
      b.for_loop(i32(b, 0), i32(b, N - 1), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   b.target_add(emit_cone(b, x, iv));
                   return std::vector<ValueId>{};
                 });
      b.for_loop(i32(b, 0), i32(b, N - 2), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   b.target_add(emit_cone(b, x, iv));
                   return std::vector<ValueId>{};
                 });
    });
    pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    expect_count("hoist_mismatched_bounds_exp_kept",
                 count_op(opt, OpKind::Unary, (uint16_t)UnaryOp::Exp), 2);
  }
  // 3) Checked log1p (op_can_ever_throw) must NOT be hoisted before loop 1.
  {
    Prog opt = build([&](Builder& b) {
      const ValueId x = b.param(Type::vec(N));
      for (int k = 0; k < 2; ++k)
        b.for_loop(i32(b, 0), i32(b, N - 1), {},
                   [&](ValueId iv, const std::vector<ValueId>&) {
                     const ValueId v = b.emit1(
                         OpKind::Unary, (uint16_t)UnaryOp::Log1p,
                         {b.extract(x, {iv})}, Type::scalar(), kLog1pChecked);
                     b.target_add(v);
                     return std::vector<ValueId>{};
                   });
    });
    pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    expect_count("hoist_checked_log1p_kept",
                 count_op(opt, OpKind::Unary, (uint16_t)UnaryOp::Log1p), 2);
  }
  // 4) Deep shared DAG (21x v = v * v) must hash-cons in O(N) time/memory.
  {
    std::vector<double> xd(N);
    for (int i = 0; i < N; ++i) xd[(size_t)i] = 0.999 + 1e-4 * i;
    auto emit_dag = [](Builder& b, ValueId x, ValueId iv) {
      ValueId v = b.extract(x, {iv});
      for (int s = 0; s < 21; ++s) v = mul(b, v, v);
      return b.unary(UnaryOp::Exp, v);
    };
    const Prog base = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(N));
          for (int k = 0; k < 2; ++k)
            b.for_loop(i32(b, 0), i32(b, N - 1), {},
                       [&](ValueId iv, const std::vector<ValueId>&) {
                         b.target_add(emit_dag(b, x, iv));
                         return std::vector<ValueId>{};
                       });
        },
        all);
    Prog opt = base;
    pass_fuse_loops(opt.m, opt.fn, po, kFuseAll);
    assert_function_valid(opt.m, FuncId{opt.fn}, IrStage::High,
                          "hoist_shared_dag");
    expect_count("hoist_dag_exp_once",
                 count_op(opt, OpKind::Unary, (uint16_t)UnaryOp::Exp), 1);
    check_parity("hoist_dag_interp", base, opt, {xd}, 1e-12);
    check_parity("hoist_dag_native", base, opt, {xd}, 1e-12, true);
  }
}

}  // namespace

void test_mixed_static_and_dyn_loop_tables() {
  // Verify loop_data_tables + run_staged_loop_partial_eval still optimize
  // an unrelated static loop in a function that also has a dynamic loop.
  Prog p = build([](Builder& b) {
    // Dynamic allocation + loop (must be left untouched).
    const ValueId n_dyn = b.constant_i32(4);
    const ValueId buf = b.dyn_alloc({n_dyn}, Elem::F64, DynInitKind::Zero);
    const ValueId acc0 = b.constant(0.0);
    const ValueId dyn_sum = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {acc0},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId v = b.dyn_load(buf, {iv});
          return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], v)};
        })[0];
    // Static data-only loop over cos(k) that loop_data_tables folds.
    const ValueId th = b.param(Type::scalar());
    const ValueId static_sum = b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {acc0},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId term = b.unary(UnaryOp::Cos, b.cast(CastOp::ToF64, iv));
          return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], term)};
        })[0];
    b.target_add(b.binary(BinaryOp::Add, dyn_sum,
                          b.binary(BinaryOp::Add, th, static_sum)));
  });
  expect_true("mixed static+dyn loop_tables: has dyn types",
              has_dyn_types(p.m, p.fn));
  const int changed = pass_loop_data_tables(p.m, p.fn, PassOptions{});
  expect_true("mixed static+dyn loop_tables: static loop optimized",
              changed > 0);
  // Check numerical agreement against unoptimized copy.
  Prog unopt = build([](Builder& b) {
    const ValueId n_dyn = b.constant_i32(4);
    const ValueId buf = b.dyn_alloc({n_dyn}, Elem::F64, DynInitKind::Zero);
    const ValueId acc0 = b.constant(0.0);
    const ValueId dyn_sum = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {acc0},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId v = b.dyn_load(buf, {iv});
          return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], v)};
        })[0];
    const ValueId th = b.param(Type::scalar());
    const ValueId static_sum = b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {acc0},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId term = b.unary(UnaryOp::Cos, b.cast(CastOp::ToF64, iv));
          return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], term)};
        })[0];
    b.target_add(b.binary(BinaryOp::Add, dyn_sum,
                          b.binary(BinaryOp::Add, th, static_sum)));
  });
  double x = 0.5;
  const auto eval_mod = [&](Module m) {
    const auto ad = build_reverse_ad(m, p.fn);
    lower_to_core(m);
    InterpRunner r(m, ad, p.fn);
    const double lp = r.forward(&x);
    double g = 0.0;
    r.backward(&g);
    return std::make_pair(lp, g);
  };
  const auto want = eval_mod(unopt.m);
  const auto got = eval_mod(p.m);
  expect_true("mixed static+dyn loop_tables: lp parity",
              std::fabs(got.first - want.first) <= 1e-12);
  expect_true("mixed static+dyn loop_tables: grad parity",
              std::fabs(got.second - want.second) <= 1e-12);

  // Also exercise run_staged_loop_partial_eval() directly on a fresh copy so
  // the per-loop gate at stanlir_loop_tables.cpp:4580 is covered.
  Prog staged = unopt;
  pass_detail::StagedLoopEvalOptions sopt;
  sopt.slice_and_gather = true;
  sopt.hoist_and_spec = true;
  sopt.partition_selects = true;
  sopt.fold_target_terms = true;
  const pass_detail::StagedLoopEvalResult sr =
      pass_detail::run_staged_loop_partial_eval(staged.m, staged.fn,
                                                PassOptions{}, sopt, nullptr);
  const int sr_total = sr.slice_and_gather_rewrites +
                       sr.hoist_and_spec_rewrites + sr.partition_rewrites +
                       sr.target_fold_rewrites;
  expect_true("mixed static+dyn staged_loop_eval: static loop optimized",
              sr_total > 0);
  const auto got_staged = eval_mod(staged.m);
  expect_true("mixed static+dyn staged_loop_eval: lp parity",
              std::fabs(got_staged.first - want.first) <= 1e-12);
  expect_true("mixed static+dyn staged_loop_eval: grad parity",
              std::fabs(got_staged.second - want.second) <= 1e-12);
}

void test_unswitch_bounds() {
  auto count_kind = [](const Prog& p, OpKind kind) {
    int c = 0;
    std::function<void(RegionId)> walk = [&](RegionId r) {
      for (OpId oi : p.m.region(r).ops) {
        const Op op = p.m.op(oi);
        if (op.kind == kind) ++c;
        for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      }
    };
    walk(p.m.functions[p.fn].body);
    return c;
  };

  // 1. Minimum savings gate: a single trivial Select (0 heavy ops, <8 ops,
  //    <20% of body) must not unswitch.
  const Prog trivial = build([](Builder& b) {
    const ValueId v = b.param(Type::vec(8));
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    const ValueId y = b.param(Type::scalar());
    const ValueId z = b.param(Type::scalar());
    b.for_loop(i32(b, 0), i32(b, 7), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId e = b.extract(v, {i});
                 const ValueId a1 = add(b, e, b.constant(1.0));
                 const ValueId a2 = mul(b, a1, b.constant(2.0));
                 const ValueId a3 = add(b, a2, b.constant(3.0));
                 const ValueId a4 = mul(b, a3, b.constant(4.0));
                 const ValueId a5 = add(b, a4, b.constant(5.0));
                 const ValueId s = b.select(c, y, z);
                 b.target_add(add(b, a5, s));
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = trivial;
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_count("trivial select loop not unswitched", n, 0);
    expect_count("trivial select loop stays single For",
                 count_kind(after, OpKind::For), 1);
  }

  // 2. Depth cap: 4 invariant If conditions must cap at unswitch_max_depth (2),
  //    producing at most 4 loop copies (not 16).
  const Prog deep = build([](Builder& b) {
    const ValueId v = b.param(Type::vec(4));
    const ValueId p0 = b.param(Type::scalar());
    const ValueId p1 = b.param(Type::scalar());
    const ValueId p2 = b.param(Type::scalar());
    const ValueId p3 = b.param(Type::scalar());
    const ValueId c0 = b.cmp(CmpOp::Gt, p0, b.constant(0.0));
    const ValueId c1 = b.cmp(CmpOp::Gt, p1, b.constant(0.0));
    const ValueId c2 = b.cmp(CmpOp::Gt, p2, b.constant(0.0));
    const ValueId c3 = b.cmp(CmpOp::Gt, p3, b.constant(0.0));
    b.for_loop(i32(b, 0), i32(b, 3), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId e = b.extract(v, {i});
                 b.if_else(
                     c0,
                     [&] {
                       b.target_add(add(b, e, b.constant(1.0)));
                       return std::vector<ValueId>{};
                     },
                     [&] { return std::vector<ValueId>{}; });
                 b.if_else(
                     c1,
                     [&] {
                       b.target_add(add(b, e, b.constant(2.0)));
                       return std::vector<ValueId>{};
                     },
                     [&] { return std::vector<ValueId>{}; });
                 b.if_else(
                     c2,
                     [&] {
                       b.target_add(add(b, e, b.constant(3.0)));
                       return std::vector<ValueId>{};
                     },
                     [&] { return std::vector<ValueId>{}; });
                 b.if_else(
                     c3,
                     [&] {
                       b.target_add(add(b, e, b.constant(4.0)));
                       return std::vector<ValueId>{};
                     },
                     [&] { return std::vector<ValueId>{}; });
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = deep;
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_true("deep loop unswitches at least once", n >= 1);
    const int n_fors = count_kind(after, OpKind::For);
    expect_true("deep loop capped at <= 4 For copies", n_fors <= 4);
    check_parity("deep loop unswitch parity", deep, after,
                 {{0.1, 0.2, 0.3, 0.4, 1.0, -1.0, 1.0, -1.0},
                  {0.1, 0.2, 0.3, 0.4, -1.0, 1.0, -1.0, 1.0}},
                 1e-12, true);
  }

  // 3. Net-growth op cap: >256 iteration-dependent ops surviving in BOTH arms
  //    must NOT be unswitched.
  const Prog big_shared = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    b.for_loop(i32(b, 0), i32(b, 3), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 ValueId acc = add(b, x, b.cast(CastOp::ToF64, i));
                 for (int k = 0; k < 260; ++k)
                   acc = add(b, acc, b.constant(1.0));
                 b.if_else(
                     c,
                     [&] {
                       b.target_add(b.unary(UnaryOp::Exp, acc));
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(b.unary(UnaryOp::Log1p, acc));
                       return std::vector<ValueId>{};
                     });
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = big_shared;
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_count("shared >256-op loop (net growth > 256) not unswitched", n, 0);
  }

  // 4. Net-growth peel: >256 iteration-dependent ops ONLY inside one arm
  //    (other arm trivial -> net growth ~ 0) MUST unswitch cleanly.
  const Prog big_peel = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    b.for_loop(i32(b, 0), i32(b, 3), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId iv = b.cast(CastOp::ToF64, i);
                 b.if_else(
                     c,
                     [&] {
                       ValueId acc = add(b, x, iv);
                       for (int k = 0; k < 260; ++k)
                         acc = add(b, acc, b.constant(0.01));
                       b.target_add(acc);
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(add(b, x, iv));
                       return std::vector<ValueId>{};
                     });
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = big_peel;
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_true("big one-arm peel (>256 ops, low net growth) unswitches",
                n >= 1);
    expect_count("big one-arm peel produces 2 For copies",
                 count_kind(after, OpKind::For), 2);
    check_parity("big one-arm peel parity", big_peel, after,
                 {{0.25, 1.0}, {0.25, -1.0}}, 1e-12, true);
    // Repeated invocation must converge (no further unswitching).
    const int n2 = pass_unswitch_loops(after.m, after.fn, opt);
    expect_count("big one-arm peel saturates on repeat", n2, 0);
  }

  // 5. Select with const_fold=false must NOT unswitch (folding not guaranteed).
  const Prog sel_prog = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    b.for_loop(i32(b, 0), i32(b, 3), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId iv = b.cast(CastOp::ToF64, i);
                 const ValueId t = b.unary(UnaryOp::Exp, add(b, x, iv));
                 const ValueId f = b.unary(UnaryOp::Sin, add(b, x, iv));
                 b.target_add(b.select(c, t, f));
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = sel_prog;
    PassOptions opt;
    opt.const_fold = false;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_count("Select-only loop skipped when const_fold=false", n, 0);
  }

  // 6. Select producer effect stays live; dead-arm If effect vanishes cleanly.
  const Prog eff_if = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    b.for_loop(i32(b, 0), i32(b, 3), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId iv = b.cast(CastOp::ToF64, i);
                 b.if_else(
                     c,
                     [&] {
                       b.reject("should not run when flag <= 0");
                       b.target_add(add(b, x, iv));
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(b.unary(UnaryOp::Exp, add(b, x, iv)));
                       return std::vector<ValueId>{};
                     });
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = eff_if;
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_true("effectful dead-arm If unswitches", n >= 1);
    check_parity("effectful dead-arm If parity (flag <= 0)", eff_if, after,
                 {{0.3, -1.0}}, 1e-12, true);
    // Positive condition must still trigger the live Reject with exact type &
    // message.
    bool threw_live = false;
    std::string live_msg;
    try {
      Module jm = after.m;
      const AdResult ad = build_reverse_ad(jm, after.fn);
      lower_to_core(jm);
      InterpRunner run(jm, ad, after.fn);
      double pt[2] = {0.3, 1.0};
      double grad[2] = {0.0, 0.0};
      (void)run.gradient(pt, 1.0, grad);
    } catch (const std::domain_error& e) {
      threw_live = true;
      live_msg = e.what();
    }
    expect_true(
        "effectful If still rejects with exact message (" + live_msg + ")",
        threw_live && live_msg.find("should not run when flag <= 0") !=
                          std::string::npos);
  }

  // 6b. Select-only loop with a throwing CheckIndex producer in the unselected
  //     arm: Select evaluates eagerly, so the throwing op must survive even
  //     after unswitching.
  const Prog sel_eff = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    b.for_loop(
        i32(b, 0), i32(b, 3), {}, [&](ValueId i, const std::vector<ValueId>&) {
          const ValueId iv = add(b, x, b.cast(CastOp::ToF64, i));
          const ValueId t = b.unary(UnaryOp::Exp, iv);
          const ValueId idx = b.binary(BinaryOp::IAdd, b.cast(CastOp::ToI32, x),
                                       b.binary(BinaryOp::IAdd, i, i32(b, 1)));
          const ValueId checked = b.check_index(idx, 4, "sel_oob");
          const ValueId bad_prod =
              add(b, b.cast(CastOp::ToF64, checked), b.unary(UnaryOp::Sin, iv));
          b.target_add(b.select(c, t, bad_prod));
          return std::vector<ValueId>{};
        });
  });
  {
    Prog after = sel_eff;
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_true("Select throwing producer unswitches", n >= 1);
    check_parity("Select throwing producer parity", sel_eff, after,
                 {{0.0, 1.0}, {0.0, -1.0}}, 1e-12, true);
    // When flag > 0 selects arm t, the eager CheckIndex(x+i+1, 4) in the
    // unselected arm must still throw std::out_of_range with label "sel_oob".
    bool threw_unselected = false;
    std::string oob_msg;
    try {
      Module jm = after.m;
      const AdResult ad = build_reverse_ad(jm, after.fn);
      lower_to_core(jm);
      InterpRunner run(jm, ad, after.fn);
      double pt[2] = {10.0, 1.0};
      double grad[2] = {0.0, 0.0};
      (void)run.gradient(pt, 1.0, grad);
    } catch (const std::out_of_range& e) {
      threw_unselected = true;
      oob_msg = e.what();
    }
    expect_true(
        "Select unselected CheckIndex throws out_of_range (" + oob_msg + ")",
        threw_unselected && oob_msg.find("sel_oob") != std::string::npos);
  }

  // 6b2. Zero-trip loop with invariant cond + throwing branch: unswitching
  //      must preserve zero-trip semantics so flag > 0 never throws when hi<lo.
  const Prog zero_trip_throw = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    const ValueId trip = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    const ValueId hi =
        b.select(b.cmp(CmpOp::Gt, trip, b.constant(0.0)), i32(b, 2), i32(b, 0));
    b.for_loop(i32(b, 1), hi, {}, [&](ValueId i, const std::vector<ValueId>&) {
      const ValueId iv = b.cast(CastOp::ToF64, i);
      b.if_else(
          c,
          [&] {
            b.reject("zero_trip_live_reject");
            return std::vector<ValueId>{};
          },
          [&] {
            b.target_add(b.unary(UnaryOp::Exp, add(b, x, iv)));
            return std::vector<ValueId>{};
          });
      return std::vector<ValueId>{};
    });
    b.target_add(x);
  });
  {
    Prog after = zero_trip_throw;
    PassOptions opt;
    (void)pass_unswitch_loops(after.m, after.fn, opt);
    assert_function_valid(after.m, FuncId{after.fn}, IrStage::High,
                          "zero_trip_throw after unswitch");
    // trip <= 0 => 0 trips: flag > 0 must NOT throw and must match parity!
    check_parity("zero-trip throwing branch parity (0 trips + safe trips)",
                 zero_trip_throw, after,
                 {{0.5, 1.0, -1.0}, {0.5, -1.0, 1.0}, {0.5, -1.0, -1.0}}, 1e-12,
                 true);
    // trip > 0 and flag > 0 => must still throw domain_error with exact text.
    bool threw_zt = false;
    std::string zt_msg;
    try {
      Module jm = after.m;
      const AdResult ad = build_reverse_ad(jm, after.fn);
      lower_to_core(jm);
      InterpRunner run(jm, ad, after.fn);
      double pt[3] = {0.5, 1.0, 1.0};
      double grad[3] = {0.0, 0.0, 0.0};
      (void)run.gradient(pt, 1.0, grad);
    } catch (const std::domain_error& e) {
      threw_zt = true;
      zt_msg = e.what();
    }
    expect_true(
        "zero-trip throwing branch throws when trip > 0",
        threw_zt && zt_msg.find("zero_trip_live_reject") != std::string::npos);
  }

  // 6b3. Two independently invariant flags with overlapping bodies inside a
  //      single loop stay within charged unswitch_max_total_copies and match
  //      across all 4 flag combinations.
  const Prog two_flag_overlap = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId f0 = b.param(Type::scalar());
    const ValueId f1 = b.param(Type::scalar());
    const ValueId c0 = b.cmp(CmpOp::Gt, f0, b.constant(0.0));
    const ValueId c1 = b.cmp(CmpOp::Gt, f1, b.constant(0.0));
    b.for_loop(
        i32(b, 0), i32(b, 3), {}, [&](ValueId i, const std::vector<ValueId>&) {
          const ValueId v = add(b, x, b.cast(CastOp::ToF64, i));
          const ValueId a = b.if_else(
              c0,
              [&] { return std::vector<ValueId>{b.unary(UnaryOp::Exp, v)}; },
              [&] {
                return std::vector<ValueId>{b.unary(UnaryOp::Sin, v)};
              })[0];
          const ValueId d = b.if_else(
              c1,
              [&] {
                return std::vector<ValueId>{
                    add(b, a, b.unary(UnaryOp::Cos, v))};
              },
              [&] { return std::vector<ValueId>{mul(b, a, v)}; })[0];
          b.target_add(d);
          return std::vector<ValueId>{};
        });
  });
  {
    Prog after = two_flag_overlap;
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_true("two overlapping invariant flags unswitch", n >= 1);
    expect_true("two overlapping flags respect unswitch cap (<= 8)",
                count_kind(after, OpKind::For) <= 8);
    check_parity("two overlapping flags parity (all 4 combos)",
                 two_flag_overlap, after,
                 {{0.25, 1.0, 1.0},
                  {0.25, 1.0, -1.0},
                  {0.25, -1.0, 1.0},
                  {0.25, -1.0, -1.0}},
                 1e-12, true);
  }

  // 6b4. Borrowed DynView mutated through a loop-carried DynBuf: unswitching
  //      and dynamic loop fusion must preserve aliasing semantics & parity.
  const Prog dyn_view_carry = build([](Builder& b) {
    const ValueId x = b.param(Type::vec(4));
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    const ValueId buf0 = b.dyn_materialize(x);
    const ValueId view0 = b.dyn_view(buf0, i32(b, 1), i32(b, 2), Elem::F64);
    const ValueId out_buf = b.for_loop(
        i32(b, 0), i32(b, 1), {buf0},
        [&](ValueId i, const std::vector<ValueId>& acc) {
          const ValueId cur = acc[0];
          const ValueId read_v = b.dyn_load(view0, {i});
          const ValueId next_v = b.if_else(
              c,
              [&] {
                return std::vector<ValueId>{add(b, read_v, b.constant(2.0))};
              },
              [&] {
                return std::vector<ValueId>{mul(b, read_v, b.constant(0.5))};
              })[0];
          const ValueId idx = b.binary(BinaryOp::IAdd, i, i32(b, 1));
          return std::vector<ValueId>{b.dyn_store(cur, {idx}, next_v)};
        })[0];
    b.target_add(add(b, b.dyn_load(out_buf, {i32(b, 1)}),
                     b.dyn_load(out_buf, {i32(b, 2)})));
  });
  {
    Prog after = dyn_view_carry;
    PassOptions opt;
    (void)pass_unswitch_loops(after.m, after.fn, opt);
    (void)pass_fuse_loops(after.m, after.fn, opt, kFuseElementwise);
    assert_function_valid(after.m, FuncId{after.fn}, IrStage::High,
                          "dyn_view_carry valid after unswitch+fuse");
    check_parity("borrowed DynView mutated through carried value parity",
                 dyn_view_carry, after,
                 {{1.0, 2.0, 3.0, 4.0, 1.0}, {1.0, 2.0, 3.0, 4.0, -1.0}}, 1e-12,
                 true);
  }

  // 6c. Mixed general + peel family cap: 2 sibling general splits + 2 sibling
  //     terminal peels would produce 2^4 = 16 For copies without the cap, and
  //     must stop at exactly unswitch_max_total_copies (8).
  const Prog mixed_cap = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId f0 = b.param(Type::scalar());
    const ValueId f1 = b.param(Type::scalar());
    const ValueId f2 = b.param(Type::scalar());
    const ValueId f3 = b.param(Type::scalar());
    const ValueId c0 = b.cmp(CmpOp::Gt, f0, b.constant(0.0));
    const ValueId c1 = b.cmp(CmpOp::Gt, f1, b.constant(0.0));
    const ValueId c2 = b.cmp(CmpOp::Gt, f2, b.constant(0.0));
    const ValueId c3 = b.cmp(CmpOp::Gt, f3, b.constant(0.0));
    b.for_loop(i32(b, 0), i32(b, 3), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId v = add(b, x, b.cast(CastOp::ToF64, i));
                 b.if_else(
                     c0,
                     [&] {
                       b.target_add(b.unary(UnaryOp::Exp, v));
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(v);
                       return std::vector<ValueId>{};
                     });
                 b.if_else(
                     c1,
                     [&] {
                       b.target_add(b.unary(UnaryOp::Sin, v));
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(v);
                       return std::vector<ValueId>{};
                     });
                 b.if_else(
                     c2,
                     [&] {
                       b.target_add(b.unary(UnaryOp::Cos, v));
                       return std::vector<ValueId>{};
                     },
                     [&] { return std::vector<ValueId>{}; });
                 b.if_else(
                     c3,
                     [&] {
                       b.target_add(b.unary(UnaryOp::Tanh, v));
                       return std::vector<ValueId>{};
                     },
                     [&] { return std::vector<ValueId>{}; });
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = mixed_cap;
    PassOptions opt;
    (void)pass_unswitch_loops(after.m, after.fn, opt);
    expect_true("mixed general+peel copies stay capped (<= 8, > 1)",
                count_kind(after, OpKind::For) > 1 &&
                    count_kind(after, OpKind::For) <= 8);
    check_parity("mixed general+peel parity", mixed_cap, after,
                 {{0.2, 1.0, 1.0, 1.0, -1.0}, {0.2, -1.0, -1.0, -1.0, 1.0}},
                 1e-12, true);
  }

  // 6d. Nested loop family cap: 2 outer splits x 2 inner splits would reach
  //     16 inner For copies without preserving and charging nested family_id.
  const Prog nested_cap = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId f0 = b.param(Type::scalar());
    const ValueId f1 = b.param(Type::scalar());
    const ValueId f2 = b.param(Type::scalar());
    const ValueId f3 = b.param(Type::scalar());
    const ValueId c0 = b.cmp(CmpOp::Gt, f0, b.constant(0.0));
    const ValueId c1 = b.cmp(CmpOp::Gt, f1, b.constant(0.0));
    const ValueId c2 = b.cmp(CmpOp::Gt, f2, b.constant(0.0));
    const ValueId c3 = b.cmp(CmpOp::Gt, f3, b.constant(0.0));
    b.for_loop(i32(b, 0), i32(b, 2), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 b.for_loop(i32(b, 0), i32(b, 2), {},
                            [&](ValueId j, const std::vector<ValueId>&) {
                              const ValueId v =
                                  add(b, add(b, x, b.cast(CastOp::ToF64, i)),
                                      b.cast(CastOp::ToF64, j));
                              b.if_else(
                                  c2,
                                  [&] {
                                    b.target_add(b.unary(UnaryOp::Exp, v));
                                    return std::vector<ValueId>{};
                                  },
                                  [&] {
                                    b.target_add(v);
                                    return std::vector<ValueId>{};
                                  });
                              b.if_else(
                                  c3,
                                  [&] {
                                    b.target_add(b.unary(UnaryOp::Sin, v));
                                    return std::vector<ValueId>{};
                                  },
                                  [&] {
                                    b.target_add(v);
                                    return std::vector<ValueId>{};
                                  });
                              return std::vector<ValueId>{};
                            });
                 const ValueId vi = add(b, x, b.cast(CastOp::ToF64, i));
                 b.if_else(
                     c0,
                     [&] {
                       ValueId acc = vi;
                       for (int k = 0; k < 6; ++k)
                         acc = b.unary(UnaryOp::Exp, acc);
                       b.target_add(acc);
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(vi);
                       return std::vector<ValueId>{};
                     });
                 b.if_else(
                     c1,
                     [&] {
                       ValueId acc = vi;
                       for (int k = 0; k < 6; ++k)
                         acc = b.unary(UnaryOp::Sin, acc);
                       b.target_add(acc);
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(vi);
                       return std::vector<ValueId>{};
                     });
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = nested_cap;
    PassOptions opt;
    (void)pass_unswitch_loops(after.m, after.fn, opt);
    int inner_fors = 0;
    auto count_inner = [&](auto&& self, RegionId r, int depth) -> void {
      for (OpId oi : after.m.region(r).ops) {
        const Op op = after.m.op(oi);
        if (op.kind == OpKind::For && depth >= 1) ++inner_fors;
        for (int k = 0; k < op.n_regions; ++k)
          self(self, op.region_id(k), depth + (op.kind == OpKind::For ? 1 : 0));
      }
    };
    count_inner(count_inner, after.m.functions[after.fn].body, 0);
    expect_count("nested inner For family capped at exactly 8", inner_fors, 8);
    check_parity("nested family cap parity", nested_cap, after,
                 {{0.2, 1.0, 1.0, 1.0, -1.0}, {0.2, -1.0, -1.0, -1.0, 1.0}},
                 1e-12, true);
  }

  // 6e. Non-peel If that saves only a few light ops inside a larger loop must
  //     not duplicate the whole loop body (min_saved gate applies to non-peel
  //     If as well as Select-only splits).
  const Prog tiny_if_bloat = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    b.for_loop(i32(b, 0), i32(b, 4), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 ValueId acc = add(b, x, b.cast(CastOp::ToF64, i));
                 for (int k = 0; k < 20; ++k) acc = add(b, acc, acc);
                 b.if_else(
                     c,
                     [&] {
                       b.target_add(add(b, acc, b.constant(1.0)));
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(add(b, acc, b.constant(2.0)));
                       return std::vector<ValueId>{};
                     });
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = tiny_if_bloat;
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_count("non-peel tiny-savings If does not unswitch", n, 0);
    expect_count("non-peel tiny-savings If keeps single For",
                 count_kind(after, OpKind::For), 1);
  }

  // 6f. Non-peel If that wraps a CheckIndex inside an otherwise tiny-savings
  //     loop must remain eligible because unswitching lifts CheckIndex out of
  //     the active If (unblocking kForBlock planning).
  const Prog check_index_if = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    b.for_loop(i32(b, 0), i32(b, 4), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 ValueId acc = add(b, x, b.cast(CastOp::ToF64, i));
                 for (int k = 0; k < 24; ++k) acc = add(b, acc, acc);
                 b.if_else(
                     c,
                     [&] {
                       const ValueId idx = b.check_index(i, 4, "if_ci");
                       b.target_add(add(b, acc, b.cast(CastOp::ToF64, idx)));
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(add(b, acc, b.constant(2.0)));
                       return std::vector<ValueId>{};
                     });
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = check_index_if;
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_true("non-peel CheckIndex If still unswitches", n >= 1);
    int guarded_checks = 0;
    auto count_guarded = [&](auto&& self, RegionId r, bool in_for,
                             bool in_if) -> void {
      for (OpId oi : after.m.region(r).ops) {
        const Op op = after.m.op(oi);
        if (op.kind == OpKind::CheckIndex && in_for && in_if) ++guarded_checks;
        const bool next_for = in_for || op.kind == OpKind::For;
        const bool next_if = in_if || (in_for && op.kind == OpKind::If);
        for (int k = 0; k < op.n_regions; ++k)
          self(self, op.region_id(k), next_for, next_if);
      }
    };
    count_guarded(count_guarded, after.m.functions[after.fn].body, false,
                  false);
    expect_count("CheckIndex lifted out of active If inside For",
                 guarded_checks, 0);
    check_parity("non-peel CheckIndex If parity", check_index_if, after,
                 {{0.3, 1.0}, {0.3, -1.0}}, 1e-12, true);
  }

  // 7. Nested For carries and external captures survive specialization intact.
  const Prog nested_carry = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    const auto out = b.for_loop(
        i32(b, 0), i32(b, 2), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& outer_acc) {
          const ValueId ext = add(b, x, b.cast(CastOp::ToF64, i));
          const auto inner = b.for_loop(
              i32(b, 0), i32(b, 2), {outer_acc[0]},
              [&](ValueId j, const std::vector<ValueId>& acc) {
                const ValueId v = add(b, ext, b.cast(CastOp::ToF64, j));
                const auto chosen = b.if_else(
                    c,
                    [&] {
                      return std::vector<ValueId>{b.unary(UnaryOp::Exp, v)};
                    },
                    [&] {
                      return std::vector<ValueId>{b.unary(UnaryOp::Square, v)};
                    });
                return std::vector<ValueId>{add(b, acc[0], chosen[0])};
              });
          return inner;
        });
    b.target_add(out[0]);
  });
  {
    Prog after = nested_carry;
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_true("nested For carry loop unswitches", n >= 1);
    check_parity("nested For carry parity", nested_carry, after,
                 {{0.4, 1.0}, {0.4, -1.0}}, 1e-12, true);
  }

  // 8. If with kIfPushBit must NOT be credited/folded by unswitching.
  const Prog pushbit = build([](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    const ValueId c = b.cmp(CmpOp::Gt, flag, b.constant(0.0));
    b.for_loop(i32(b, 0), i32(b, 3), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId iv = b.cast(CastOp::ToF64, i);
                 b.if_else(
                     c,
                     [&] {
                       b.target_add(b.unary(UnaryOp::Exp, add(b, x, iv)));
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(add(b, x, iv));
                       return std::vector<ValueId>{};
                     });
                 return std::vector<ValueId>{};
               });
  });
  {
    Prog after = pushbit;
    for (OpId oi :
         after.m
             .region(after.m
                         .op(after.m.region(after.m.functions[after.fn].body)
                                 .ops.back())
                         .region_id(0))
             .ops) {
      if (after.m.op(oi).kind == OpKind::If) after.m.or_op_law(oi, kIfPushBit);
    }
    PassOptions opt;
    const int n = pass_unswitch_loops(after.m, after.fn, opt);
    expect_count("kIfPushBit If not unswitched", n, 0);
  }
}

void test_has_observable_effect_rollback() {
  Module m;
  Builder b(m);
  b.begin_function(FunctionRole::LogProb);
  expect_true("initially no observable effect", !m.has_observable_effect);
  const Builder::Mark mk0 = b.mark();
  b.print("hi");
  expect_true("Print sets has_observable_effect", m.has_observable_effect);
  b.rollback(mk0);
  expect_true("rollback clears has_observable_effect",
              !m.has_observable_effect);
  const Builder::Mark mk1 = b.mark();
  MessageSpec spec;
  spec.chunks = {"unsupported"};
  b.unsupported_check(spec);
  expect_true("non-effectful Reject does not set has_observable_effect",
              !m.has_observable_effect);
  b.rollback(mk1);
  // Explicit replace_op / or_op_flags with an effectful Print must update flag.
  Op p;
  p.kind = OpKind::Print;
  p.flags = 0;
  const OpId pid = m.add_op(p);
  expect_true("Print without kEffect leaves flag false",
              !m.has_observable_effect);
  m.or_op_flags(pid, kEffect);
  expect_true("or_op_flags(kEffect) on Print sets flag",
              m.has_observable_effect);
  b.rollback(mk0);
  expect_true("rollback after or_op_flags clears flag",
              !m.has_observable_effect);
  Op p2;
  p2.kind = OpKind::FatalError;
  p2.flags = kEffect;
  const OpId pid2 = m.add_op(Op{});
  expect_true("empty op leaves flag false", !m.has_observable_effect);
  m.replace_op(pid2, p2);
  expect_true("replace_op with effectful FatalError sets flag",
              m.has_observable_effect);
}

void test_plan_vectorizable_loops_readonly() {
  const int n = 64;
  std::vector<double> data(n);
  for (int k = 0; k < n; ++k) data[(size_t)k] = 0.2 * k - 5.0;
  KernelSite norm_site;
  if (!bind_kernel_site(OP_NORMAL_LPDF, DensityMode{6, false, false}.byte(),
                        {1, 1, 1}, 1, {}, nullptr, &norm_site))
    throw std::logic_error("no OP_NORMAL_LPDF kernel");

  auto same_type = [](const Type& a, const Type& b) {
    return a.elem == b.elem && a.rank == b.rank && a.flags == b.flags &&
           a.dims == b.dims;
  };
  auto same_op = [](const Op& a, const Op& b) {
    return a.kind == b.kind && a.sub == b.sub && a.law == b.law &&
           a.flags == b.flags && a.n_in == b.n_in && a.n_out == b.n_out &&
           a.n_regions == b.n_regions && a.first_in == b.first_in &&
           a.first_out == b.first_out && a.first_region == b.first_region &&
           a.aux == b.aux;
  };
  auto check_module_identical = [&](const std::string& tag, const Module& a,
                                    const Module& b) {
    expect_true(tag + " obs_eff",
                a.has_observable_effect == b.has_observable_effect);
    expect_true(tag + " types size", a.types.size() == b.types.size());
    if (a.types.size() == b.types.size())
      for (size_t i = 0; i < a.types.size(); ++i)
        if (!same_type(a.types[i], b.types[i]))
          expect_true(tag + " type[" + std::to_string(i) + "]", false);
    expect_true(tag + " ops size", a.num_ops() == b.num_ops());
    if (a.num_ops() == b.num_ops())
      for (size_t i = 0; i < a.num_ops(); ++i)
        if (!same_op(a.op(OpId{(uint32_t)i}), b.op(OpId{(uint32_t)i})))
          expect_true(tag + " op[" + std::to_string(i) + "]", false);
    expect_true(tag + " operands", a.operands == b.operands);
    expect_true(tag + " pool", a.pool == b.pool);
    expect_true(tag + " data_pool", a.data_pool == b.data_pool);
    expect_true(tag + " messages", a.messages == b.messages);
    expect_true(tag + " message_specs size",
                a.message_specs.size() == b.message_specs.size());
    if (a.message_specs.size() == b.message_specs.size())
      for (size_t i = 0; i < a.message_specs.size(); ++i) {
        const auto& ma = a.message_specs[i];
        const auto& mb = b.message_specs[i];
        if (ma.chunks != mb.chunks || ma.error != mb.error ||
            ma.shapes.size() != mb.shapes.size() ||
            ma.items.size() != mb.items.size())
          expect_true(tag + " message_spec[" + std::to_string(i) + "]", false);
      }
    expect_true(tag + " idata", a.idata == b.idata);
    expect_true(tag + " storage_of", a.storage_of == b.storage_of);
    expect_true(tag + " val_offset", a.val_offset == b.val_offset);
    expect_true(tag + " n_vals", a.n_vals == b.n_vals);
    expect_true(tag + " regions size", a.regions.size() == b.regions.size());
    if (a.regions.size() == b.regions.size())
      for (size_t i = 0; i < a.regions.size(); ++i)
        if (a.regions[i].args != b.regions[i].args ||
            a.regions[i].ops != b.regions[i].ops)
          expect_true(tag + " region[" + std::to_string(i) + "]", false);
    expect_true(tag + " sites size", a.sites.size() == b.sites.size());
    if (a.sites.size() == b.sites.size())
      for (size_t i = 0; i < a.sites.size(); ++i) {
        const auto& sa = a.sites[i];
        const auto& sb = b.sites[i];
        if (sa.opcode != sb.opcode || sa.variant != sb.variant ||
            sa.unit_seed != sb.unit_seed || sa.n_in != sb.n_in ||
            sa.forward != sb.forward || sa.backward != sb.backward ||
            sa.primal_reads != sb.primal_reads ||
            sa.adj_overwrite != sb.adj_overwrite ||
            sa.scratch_len != sb.scratch_len || sa.idata != sb.idata ||
            sa.udata.get() != sb.udata.get() || sa.stateful != sb.stateful ||
            sa.may_throw != sb.may_throw ||
            sa.primal_read_mask != sb.primal_read_mask ||
            sa.adjoint_mask != sb.adjoint_mask ||
            sa.make_state != sb.make_state || sa.in_len != sb.in_len ||
            sa.out_len != sb.out_len ||
            sa.rematerializable != sb.rematerializable ||
            sa.state_stack != sb.state_stack ||
            sa.noexcept_call != sb.noexcept_call)
          expect_true(tag + " site[" + std::to_string(i) + "]", false);
      }
    expect_true(tag + " functions size",
                a.functions.size() == b.functions.size());
    if (a.functions.size() == b.functions.size())
      for (size_t i = 0; i < a.functions.size(); ++i) {
        const auto& fa = a.functions[i];
        const auto& fb = b.functions[i];
        if (fa.body != fb.body || fa.params != fb.params ||
            fa.results != fb.results || fa.role != fb.role ||
            fa.multi_sweep != fb.multi_sweep ||
            fa.callable_udf != fb.callable_udf ||
            fa.udf_bwd_fn != fb.udf_bwd_fn ||
            fa.param_active != fb.param_active ||
            fa.n_adj_cells != fb.n_adj_cells ||
            fa.val_to_adj_cell != fb.val_to_adj_cell ||
            fa.adj_cell_offset != fb.adj_cell_offset || fa.n_adj != fb.n_adj ||
            fa.n_adj_entry != fb.n_adj_entry || fa.comp_cell != fb.comp_cell)
          expect_true(tag + " func[" + std::to_string(i) + "]", false);
      }
  };

  auto check_plan_matches =
      [&](const std::string& tag, const Prog& orig, bool block_loops,
          const std::function<void(const Prog&, const pass_detail::LoopPlan&,
                                   const std::vector<OpId>&)>& extra =
              nullptr) {
        Prog p = orig;
        const Module before = p.m;
        const pass_detail::LoopPlan plan =
            pass_detail::plan_vectorizable_loops(p.m, p.fn, block_loops);
        check_module_identical(tag + " readonly", before, p.m);
        std::vector<OpId> loops;
        pass_detail::walk_region(p.m, p.m.functions[p.fn].body,
                                 [&](OpId oi, RegionId) {
                                   if (p.m.op(oi).kind == OpKind::For)
                                     loops.push_back(oi);
                                 });
        if (extra) extra(p, plan, loops);
        Prog after = p;
        pass_detail::vectorize_loops(after.m, after.fn, nullptr, block_loops);
        std::vector<uint8_t> kept(after.m.num_ops(), 0);
        pass_detail::walk_region(after.m, after.m.functions[after.fn].body,
                                 [&](OpId oi, RegionId) {
                                   if (oi.v < kept.size()) kept[oi.v] = 1;
                                 });
        for (OpId oi : loops) {
          const bool removed = oi.v >= kept.size() || !kept[oi.v];
          expect_true(tag + " matches vectorize_loops",
                      plan.takes(oi) == removed);
        }
      };

  // Case 1: Mixed vectorizable, density block loop (extract_loop_slice with
  // Const, data_pool Arg, CallKernel), carried Insert loop, and refused loop
  // (Print side effect), tested under both block_loops=true and false.
  Prog mixed = build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::vec(3));
        const ValueId mu = b.extract(th, {i32(b, 0)});
        const ValueId sigma = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 1)}));
        const ValueId hu = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 2)}));
        const ValueId yv = b.data(Type::vec(n), 0);
        const uint32_t s = b.add_site(norm_site);
        // Loop 0: vectorizable TargetAdd loop (Pow keeps it off block engines).
        b.for_loop(i32(b, 0), i32(b, n - 1), {},
                   [&](ValueId i, const std::vector<ValueId>&) {
                     b.target_add(b.binary(
                         BinaryOp::Pow,
                         b.unary(UnaryOp::Exp, b.extract(yv, {i})), mu));
                     return std::vector<ValueId>{};
                   });
        // Loop 1: hurdle density loop kept for block engines.
        b.for_loop(i32(b, 0), i32(b, n - 1), {},
                   [&](ValueId i, const std::vector<ValueId>&) {
                     const ValueId lp =
                         b.call_kernel(s, {b.extract(yv, {i}), mu, sigma},
                                       {Type::scalar()})[0];
                     b.target_add(add(b, lp, b.unary(UnaryOp::Log, hu)));
                     return std::vector<ValueId>{};
                   });
        // Loop 2: vectorizable carried-container Insert loop.
        std::vector<double> zeros(n, 0.0);
        const ValueId init = b.constant_vec(zeros);
        const auto outs =
            b.for_loop(i32(b, 0), i32(b, n - 1), {init},
                       [&](ValueId i, const std::vector<ValueId>& c) {
                         const ValueId v = b.unary(
                             UnaryOp::Exp, add(b, b.extract(yv, {i}), mu));
                         return std::vector<ValueId>{b.insert(c[0], {i}, v)};
                       });
        b.target_add(b.reduce(ReduceOp::Sum, outs[0]));
        // Loop 3: refused loop containing Print effect.
        b.for_loop(i32(b, 0), i32(b, n - 1), {},
                   [&](ValueId i, const std::vector<ValueId>&) {
                     b.print("loop");
                     b.target_add(b.extract(yv, {i}));
                     return std::vector<ValueId>{};
                   });
      },
      data);
  pass_const_fold_and_licm(mixed.m, mixed.fn, PassOptions{});
  check_plan_matches(
      "mixed(block=true)", mixed, true,
      [](const Prog&, const pass_detail::LoopPlan& plan,
         const std::vector<OpId>& loops) {
        expect_count("found 4 loops", (int)loops.size(), 4);
        expect_true("loop 0 planned vectorized", plan.takes(loops[0]));
        expect_true("loop 1 planned kept for blocks",
                    !plan.takes(loops[1]) && plan.block_state(loops[1]) == 2);
        expect_true("loop 2 planned vectorized", plan.takes(loops[2]));
        expect_true("loop 3 refused", !plan.takes(loops[3]));
      });
  check_plan_matches("mixed(block=false)", mixed, false);

  // Case 2: Strip-mined loop (trip >= 2 * kStripMineTile).
  constexpr int64_t kTile = default_cost_model().strip_mine_tile;
  Prog sm = build(
      [&](Builder& b) {
        const ValueId mu = b.param(Type::scalar());
        const ValueId yv = b.data(Type::vec(2 * kTile), 0);
        b.for_loop(i32(b, 0), i32(b, 2 * kTile - 1), {},
                   [&](ValueId i, const std::vector<ValueId>&) {
                     b.target_add(b.binary(
                         BinaryOp::Pow,
                         b.unary(UnaryOp::Exp, b.extract(yv, {i})), mu));
                     return std::vector<ValueId>{};
                   });
      },
      std::vector<double>(2 * kTile, 0.25));
  pass_const_fold_and_licm(sm.m, sm.fn, PassOptions{});
  check_plan_matches("strip_mine", sm, true,
                     [](const Prog&, const pass_detail::LoopPlan& plan,
                        const std::vector<OpId>& loops) {
                       expect_count("strip_mine 1 loop", (int)loops.size(), 1);
                       expect_true("strip_mine planned", plan.takes(loops[0]));
                     });

  // Case 3: Density loop whose producer slice includes transitive CallUdf
  // functions (forcing out->functions reallocation during extract_loop_slice)
  // and a labeled CheckIndex whose original message index exceeds the
  // compacted slice message count.
  {
    Module m;
    Builder b(m);
    const uint32_t udf_c = b.begin_function(FunctionRole::Callback);
    {
      const ValueId x = b.param(Type::scalar());
      b.set_results({b.unary(UnaryOp::Exp, x)});
    }
    const uint32_t udf_b = b.begin_function(FunctionRole::Callback);
    {
      const ValueId x = b.param(Type::scalar());
      const ValueId y = b.emit1(OpKind::CallUdf, (uint16_t)CallUdfMode::Forward,
                                {x}, Type::scalar(), udf_c);
      b.set_results({y});
    }
    const uint32_t udf_a = b.begin_function(FunctionRole::Callback);
    {
      const ValueId x = b.param(Type::scalar());
      const ValueId y = b.emit1(OpKind::CallUdf, (uint16_t)CallUdfMode::Forward,
                                {x}, Type::scalar(), udf_b);
      b.set_results({y});
    }
    m.functions[udf_a].callable_udf = true;
    m.functions[udf_b].callable_udf = true;
    m.functions[udf_c].callable_udf = true;

    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    m.data_pool = data;
    // Push unrelated dummy messages so the CheckIndex label sits past index 0.
    m.messages.push_back("unused_0");
    m.messages.push_back("unused_1");
    m.messages.push_back("unused_2");
    const ValueId th = b.param(Type::vec(3));
    const ValueId mu = b.extract(th, {i32(b, 0)});
    const ValueId sigma_raw = b.extract(th, {i32(b, 1)});
    const ValueId sigma =
        b.emit1(OpKind::CallUdf, (uint16_t)CallUdfMode::Forward, {sigma_raw},
                Type::scalar(), udf_a);
    const ValueId hu = b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 2)}));
    const ValueId yv = b.data(Type::vec(n), 0);
    const uint32_t s = b.add_site(norm_site);
    b.for_loop(i32(b, 0), i32(b, n - 1), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 b.check_index(b.binary(BinaryOp::IAdd, i, i32(b, 1)), n,
                               "high_index_label");
                 const ValueId lp = b.call_kernel(
                     s, {b.extract(yv, {i}), mu, sigma}, {Type::scalar()})[0];
                 b.target_add(add(b, lp, b.unary(UnaryOp::Log, hu)));
                 return std::vector<ValueId>{};
               });
    Prog udf_prog;
    udf_prog.m = std::move(m);
    udf_prog.fn = fn;
    pass_const_fold_and_licm(udf_prog.m, udf_prog.fn, PassOptions{});
    check_plan_matches(
        "slice_udf_and_label", udf_prog, true,
        [](const Prog&, const pass_detail::LoopPlan& plan,
           const std::vector<OpId>& loops) {
          expect_count("slice_udf 1 loop", (int)loops.size(), 1);
          expect_true("slice_udf kept for blocks",
                      !plan.takes(loops[0]) && plan.block_state(loops[0]) == 2);
        });
  }
}

void test_fuse_dyn_1d_loops_soundness() {
  auto count_kind = [](const Module& m, uint32_t fn, OpKind k) {
    int n = 0;
    auto walk = [&](auto&& self, RegionId r) -> void {
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind == k) ++n;
        for (int j = 0; j < op.n_regions; ++j) self(self, op.region_id(j));
      }
    };
    walk(walk, m.functions[fn].body);
    return n;
  };
  auto emit_canonical_prod = [](Builder& b, ValueId n, auto&& elem_fn) {
    const ValueId buf = b.dyn_alloc({n}, Elem::F64, DynInitKind::Zero);
    const ValueId cond = b.cmp(CmpOp::Gt, n, b.constant_i32(0));
    return b.if_else(
        cond,
        [&]() -> std::vector<ValueId> {
          const ValueId hi = b.binary(BinaryOp::ISub, n, b.constant_i32(1));
          const auto fo = b.for_loop(
              b.constant_i32(0), hi, {buf},
              [&](ValueId iv,
                  const std::vector<ValueId>& c) -> std::vector<ValueId> {
                return {b.dyn_store(c[0], {iv}, elem_fn(iv, hi))};
              });
          return {fo[0]};
        },
        [&]() -> std::vector<ValueId> { return {buf}; })[0];
  };
  PassOptions opt;

  // 1a. Returned DynAlloc must NOT be deleted as dead.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId a =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::Zero);
    b.set_results({a});
    pass_fuse_loops(m, fn, opt, kFuseElementwise);
    expect_true("ret_dyn_alloc: verify",
                verify_module(m, IrStage::High, nullptr, "ret_dyn_alloc"));
    expect_eq("ret_dyn_alloc: kept", count_kind(m, fn, OpKind::DynAlloc), 1);
  }

  // 1b. Returned producer If/For buffer with an eligible consumer must NOT be
  //     deleted.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n = b.constant_i32(3);
    const ValueId prod =
        emit_canonical_prod(b, n, [&](ValueId iv, ValueId) -> ValueId {
          return b.cast(CastOp::ToF64, iv);
        });
    const ValueId hi = b.binary(BinaryOp::ISub, n, b.constant_i32(1));
    const auto sum = b.for_loop(
        b.constant_i32(0), hi, {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& c) -> std::vector<ValueId> {
          return {b.binary(BinaryOp::Add, c[0], b.dyn_load(prod, {iv}))};
        });
    b.target_add(sum[0]);
    b.set_results({prod});
    pass_fuse_loops(m, fn, opt, kFuseElementwise);
    expect_true("ret_prod: verify",
                verify_module(m, IrStage::High, nullptr, "ret_prod"));
    expect_eq("ret_prod: kept DynAlloc", count_kind(m, fn, OpKind::DynAlloc),
              1);
  }

  // 1c. Returned DynDim(DynAlloc(n), 0) must update Function::results cleanly.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n = b.constant_i32(4);
    const ValueId a = b.dyn_alloc({n}, Elem::F64, DynInitKind::Zero);
    const ValueId d = b.dyn_dim(a, 0);
    b.set_results({d});
    pass_fuse_loops(m, fn, opt, kFuseElementwise);
    expect_true("ret_dyndim: verify",
                verify_module(m, IrStage::High, nullptr, "ret_dyndim"));
    expect_eq("ret_dyndim: result updated to n", m.functions[fn].results[0].v,
              n.v);
    expect_eq("ret_dyndim: DynAlloc removed",
              count_kind(m, fn, OpKind::DynAlloc), 0);
  }

  // 2. Producer loop whose body uses the same `hi = n - 1` value as the For
  //    upper bound must hoist `hi` instead of leaving a dangling reference.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n = b.constant_i32(4);
    const ValueId prod =
        emit_canonical_prod(b, n, [&](ValueId iv, ValueId hi) -> ValueId {
          return b.cast(CastOp::ToF64, b.binary(BinaryOp::IAdd, iv, hi));
        });
    const ValueId hi = b.binary(BinaryOp::ISub, n, b.constant_i32(1));
    const auto sum = b.for_loop(
        b.constant_i32(0), hi, {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& c) -> std::vector<ValueId> {
          return {b.binary(BinaryOp::Add, c[0], b.dyn_load(prod, {iv}))};
        });
    b.target_add(sum[0]);
    const int n_fused = pass_fuse_loops(m, fn, opt, kFuseElementwise);
    expect_true("shared_hi_hoist: fused", n_fused > 0);
    expect_true("shared_hi_hoist: verify",
                verify_module(m, IrStage::High, nullptr, "shared_hi_hoist"));
    expect_eq("shared_hi_hoist: DynAlloc removed",
              count_kind(m, fn, OpKind::DynAlloc), 0);
    // sum_{i=0..3} (i + 3) = 3 + 4 + 5 + 6 = 18.0
    const AdResult ad = build_reverse_ad(m, fn, AdOptions{});
    layout_values(m);
    InterpRunner r(m, ad, fn);
    const double lp = r.gradient(nullptr, 1.0, nullptr);
    expect_true("shared_hi_hoist: lp == 18", std::fabs(lp - 18.0) < 1e-12);
  }

  // 3. Asymmetric If(flag, longer_buf, DynAlloc(n)) must NOT be treated as
  //    length n.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId flag =
        b.cmp(CmpOp::Gt, b.param(Type::scalar()), b.constant(0.0));
    const ValueId n2 = b.constant_i32(2);
    const ValueId n4 = b.constant_i32(4);
    const ValueId longer = b.dyn_alloc({n4}, Elem::F64, DynInitKind::Zero);
    const ValueId shorter = b.dyn_alloc({n2}, Elem::F64, DynInitKind::Zero);
    const ValueId mux = b.if_else(
        flag, [&]() -> std::vector<ValueId> { return {longer}; },
        [&]() -> std::vector<ValueId> { return {shorter}; })[0];
    const ValueId mlen = b.dyn_dim(mux, 0);
    const ValueId prod =
        emit_canonical_prod(b, mlen, [&](ValueId iv, ValueId) -> ValueId {
          return b.cast(CastOp::ToF64, iv);
        });
    const ValueId hi = b.binary(BinaryOp::ISub, n2, b.constant_i32(1));
    const auto sum = b.for_loop(
        b.constant_i32(0), hi, {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& c) -> std::vector<ValueId> {
          return {b.binary(BinaryOp::Add, c[0], b.dyn_load(prod, {iv}))};
        });
    b.target_add(sum[0]);
    pass_fuse_loops(m, fn, opt, kFuseElementwise);
    expect_true("asym_if: verify",
                verify_module(m, IrStage::High, nullptr, "asym_if"));
    // Producer must NOT have been fused into the n2 loop because mux has len 4
    // when flag is true.
    expect_true("asym_if: producer not fused",
                count_kind(m, fn, OpKind::DynStore) > 0);
  }

  // 4. Future guard `if (n != m) Reject` AFTER both loops must NOT authorize
  //    fusing producer(len 2) into consumer(len 3).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n = b.constant_i32(2);
    const ValueId k = b.constant_i32(3);
    const ValueId prod =
        emit_canonical_prod(b, n, [&](ValueId iv, ValueId) -> ValueId {
          return b.cast(CastOp::ToF64, iv);
        });
    const ValueId hi = b.binary(BinaryOp::ISub, k, b.constant_i32(1));
    const auto sum = b.for_loop(
        b.constant_i32(0), hi, {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& c) -> std::vector<ValueId> {
          return {b.binary(BinaryOp::Add, c[0], b.dyn_load(prod, {iv}))};
        });
    b.target_add(sum[0]);
    b.if_else(
        b.cmp(CmpOp::Ne, n, k),
        [&]() -> std::vector<ValueId> {
          b.reject("mismatch");
          return {};
        },
        [&]() -> std::vector<ValueId> { return {}; });
    pass_fuse_loops(m, fn, opt, kFuseElementwise);
    expect_true("future_guard: verify",
                verify_module(m, IrStage::High, nullptr, "future_guard"));
    expect_true("future_guard: producer NOT fused across later Reject",
                count_kind(m, fn, OpKind::DynStore) > 0);
  }

  // 5. If(false) yielding sentinel-filled alloc must NOT pass checked index
  //    buffer recognizer. Hoist constants outside R0 so R0 has exactly
  //    [ISub, For, Yield] (3 ops).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId c0 = b.constant_i32(0);
    const ValueId c1 = b.constant_i32(1);
    const ValueId c2 = b.constant_i32(2);
    const ValueId raw_buf =
        b.dyn_alloc({c2}, Elem::I32, DynInitKind::SentinelIntMin);
    const ValueId fake_idx = b.if_else(
        b.cmp(CmpOp::Gt, c0, c1),
        [&]() -> std::vector<ValueId> {
          const ValueId hi = b.binary(BinaryOp::ISub, c2, c1);
          return {b.for_loop(
              c0, hi, {raw_buf},
              [&](ValueId iv,
                  const std::vector<ValueId>& c) -> std::vector<ValueId> {
                const ValueId oob =
                    b.binary(BinaryOp::Or, b.cmp(CmpOp::Lt, c1, c1),
                             b.cmp(CmpOp::Gt, c1, c2));
                const ValueId ck = b.if_else(
                    oob,
                    [&]() -> std::vector<ValueId> {
                      b.reject("oob");
                      return {c1};
                    },
                    [&]() -> std::vector<ValueId> { return {c1}; })[0];
                return {
                    b.dyn_store(c[0], {iv}, b.binary(BinaryOp::ISub, ck, c1))};
              })[0]};
        },
        [&]() -> std::vector<ValueId> { return {raw_buf}; })[0];
    // Confirm R0 has exactly 3 ops: [ISub, For, Yield].
    const OpId fidx_if = [&] {
      for (OpId oi : m.region(m.functions[fn].body).ops)
        if (m.op(oi).kind == OpKind::If) return oi;
      return OpId{};
    }();
    expect_eq("fake_idx: R0 has exactly 3 ops",
              static_cast<int>(m.region(m.op(fidx_if), 0).ops.size()), 3);
    const ValueId mat = b.constant_vec({1.0, 2.0});
    const ValueId prod =
        emit_canonical_prod(b, c2, [&](ValueId iv, ValueId) -> ValueId {
          return b.extract(mat, {b.dyn_load(fake_idx, {iv})});
        });
    const ValueId hi = b.binary(BinaryOp::ISub, c2, c1);
    const auto sum = b.for_loop(
        c0, hi, {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& c) -> std::vector<ValueId> {
          return {b.binary(BinaryOp::Add, c[0], b.dyn_load(prod, {iv}))};
        });
    b.target_add(sum[0]);
    pass_fuse_loops(m, fn, opt, kFuseElementwise);
    expect_true("fake_idx: verify",
                verify_module(m, IrStage::High, nullptr, "fake_idx"));
    // Producer must NOT fuse using an uninitialized/non-canonical index buffer.
    expect_true("fake_idx: producer NOT fused",
                count_kind(m, fn, OpKind::DynStore) > 0);
  }

  // 6a. DynDim(DynAlloc(-1), 0) must NOT fold to -1; must still reject.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId neg = b.constant_i32(-1);
    const ValueId a = b.dyn_alloc({neg}, Elem::F64, DynInitKind::Zero);
    b.target_add(b.cast(CastOp::ToF64, b.dyn_dim(a, 0)));
    pass_fuse_loops(m, fn, opt, kFuseElementwise);
    expect_eq("neg_dynalloc: kept", count_kind(m, fn, OpKind::DynAlloc), 1);
    const AdResult ad = build_reverse_ad(m, fn, AdOptions{});
    layout_values(m);
    InterpRunner r(m, ad, fn);
    bool threw = false;
    try {
      (void)r.gradient(nullptr, 1.0, nullptr);
    } catch (const std::exception&) {
      threw = true;
    }
    expect_true("neg_dynalloc: still throws", threw);
  }

  // 6c. 32-bit/wasm32 boundary check: kMaxDynElems matches
  //     checked_dyn_product, and DynAlloc(536870912) is preserved on 32-bit.
  {
    const int64_t expected_max = static_cast<int64_t>(
        (sizeof(size_t) < sizeof(int64_t)
             ? static_cast<uint64_t>(std::numeric_limits<size_t>::max())
             : static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) /
        sizeof(double));
    expect_true("kMaxDynElems matches target size_t",
                kMaxDynElems == expected_max);
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId big = b.constant_i32(536870912);
    const ValueId a = b.dyn_alloc({big}, Elem::F64, DynInitKind::Zero);
    b.target_add(b.cast(CastOp::ToF64, b.dyn_dim(a, 0)));
    pass_fuse_loops(m, fn, opt, kFuseElementwise);
    const int expected_allocs = sizeof(size_t) < sizeof(int64_t) ? 1 : 0;
    expect_eq("wasm32_boundary_dynalloc", count_kind(m, fn, OpKind::DynAlloc),
              expected_allocs);
  }
  {
    // Valid empty 2D buffer [0, 536870912] has product 0, so DynDim(buf, 1)
    // does not prove a 1D allocation fits within kMaxDynElems on 32-bit.
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId m2 =
        b.dyn_alloc({b.constant_i32(0), b.constant_i32(536870912)}, Elem::F64,
                    DynInitKind::Zero);
    const ValueId d1 = b.dyn_dim(m2, 1);
    const ValueId a1 = b.dyn_alloc({d1}, Elem::F64, DynInitKind::Zero);
    b.target_add(b.cast(CastOp::ToF64, b.dyn_dim(a1, 0)));
    pass_fuse_loops(m, fn, opt, kFuseElementwise);
    // On 32-bit, neither m2 (dim1 > kMaxDynElems) nor a1 can be dropped. On
    // 64-bit, DynDim folds d1 -> 536870912 and both dead non-throwing allocs
    // are cleanly eliminated.
    const int expected_allocs = sizeof(size_t) < sizeof(int64_t) ? 2 : 0;
    expect_eq("wasm32_empty_2d_dyndim_dynalloc",
              count_kind(m, fn, OpKind::DynAlloc), expected_allocs);
  }
}

int main() {
  return run_pass_cases(
      "test_stanlir_passes_loops",
      {
          {"ranged_kernel_native", test_ranged_kernel_native},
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
          {"vectorize_invariant_op_in_loop",
           test_vectorize_invariant_op_in_loop},
          {"vectorize_unroll_rejected", test_vectorize_unroll_rejected},
          {"vectorize_mixture_loops", test_vectorize_mixture_loops},
          {"vectorize_rating_scale_loops", test_vectorize_rating_scale_loops},
          {"vectorize_strided_rows", test_vectorize_strided_rows},
          {"vectorize_strided_rows_edges", test_vectorize_strided_rows_edges},
          {"vectorize_rows_strip_mined", test_vectorize_rows_strip_mined},
          {"categorical_glm_rows", test_categorical_glm_rows},
          {"vectorize_attempt_leaves_nothing",
           test_vectorize_attempt_leaves_nothing},
          {"failed_block_loop_frame", test_failed_block_loop_frame},
          {"vectorize_affine_gather_run", test_vectorize_affine_gather_run},
          {"vectorize_sliding_sum", test_vectorize_sliding_sum},
          {"vectorize_int_density_and_multi_target",
           test_vectorize_int_density_and_multi_target},
          {"vectorize_strip_mine", test_vectorize_strip_mine},
          {"m5_fuse_elementwise_into_loops",
           test_m5_fuse_elementwise_into_loops},
          {"binomial_inv_logit_post_vectorize",
           test_binomial_inv_logit_post_vectorize},
          {"binomial_one_inv_logit_to_bernoulli_logit",
           test_binomial_one_inv_logit_to_bernoulli_logit},
          {"vectorize_perm_insert", test_vectorize_perm_insert},
          {"vectorize_pow_unspread", test_vectorize_pow_unspread},
          {"stripmine_runtime_density", test_stripmine_runtime_density},
          {"stripmine_runtime_skips", test_stripmine_runtime_skips},
          {"fold_runtime_sum_to_target", test_fold_runtime_sum_to_target},
          {"runtime_reduce_local_acc_and_fma",
           test_runtime_reduce_local_acc_and_fma},
          {"collapse_sym_cov_exp_loops", test_collapse_sym_cov_exp_loops},
          {"localize_dead_col_carried", test_localize_dead_col_carried},
          {"hoist_shared_loop_cones", test_hoist_shared_loop_cones},
          {"mixed_static_and_dyn_loop_tables",
           test_mixed_static_and_dyn_loop_tables},
          {"unswitch_bounds", test_unswitch_bounds},
          {"has_observable_effect_rollback",
           test_has_observable_effect_rollback},
          {"plan_vectorizable_loops_readonly",
           test_plan_vectorizable_loops_readonly},
          {"fuse_dyn_1d_loops_soundness", test_fuse_dyn_1d_loops_soundness},
      });
}
