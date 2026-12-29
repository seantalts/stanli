// DCE, domain proof scopes, value facts, guards, rematerialization, AD alias,
// and pipeline tests.
#include "stanlir_pass_test_helpers.hpp"

namespace {

using namespace stanli;
using namespace stanli::ir;
using namespace stanli_pass_tests;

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

  // 4c. Single-iteration OR-reduction loop (iv = 0..0) guarding Extract(v, 0)
  //     keeps the extract-proof fallback even though len(x) == 1 makes
  //     whole_vec == true for lo1 == 0 && hi1 == 0.
  {
    const Prog before = build([&](Builder& b) {
      const ValueId v = b.param(Type::vec(2));
      const ValueId i0 = b.constant_i32(0);
      const uint32_t f0_off = (uint32_t)b.module().pool.size();
      b.module().pool.push_back(0.0);
      const ValueId f0 =
          b.emit1(OpKind::Const, 0, {}, Type::scalar(Elem::I1), f0_off);
      auto scan = b.for_loop(
          i0, i0, {f0}, [&](ValueId iv, const std::vector<ValueId>& acc) {
            const ValueId vi = b.extract(v, {iv});
            const ValueId bad = b.binary(BinaryOp::Or, b.cmp(CmpOp::Ne, vi, vi),
                                         b.cmp(CmpOp::Le, vi, b.constant(0.0)));
            return std::vector<ValueId>{b.binary(BinaryOp::Or, acc[0], bad)};
          });
      reject_if(b, scan[0], "non-positive");
      const ValueId v0 = b.extract(v, {i0});
      const ValueId p_bound = b.cmp(CmpOp::Gt, v0, b.constant(0.0));
      b.target_add(b.select(p_bound, v0, b.constant(-5.0)));
    });
    Prog after = before;
    pass_const_fold_and_licm(after.m, after.fn, PassOptions{});
    pass_dce_and_cleanup(after.m, after.fn);
    // Guard loop retains its 2 Cmp ops; the redundant v0 > 0.0 probe folds.
    expect_count("or-loop iv=0..0 extract guard: cmps left",
                 count(after, OpKind::Cmp), 2);
    check_parity("or-loop iv=0..0 extract guard", before, after,
                 {{1.0, -2.0}, {-1.0, 2.0}, {kNan, 2.0}}, 0.0);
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

}  // namespace

int main() {
  return run_pass_cases(
      "test_stanlir_passes_dce",
      {
          {"dce_dead_carried_through_if", test_dce_dead_carried_through_if},
          {"dce_dead_carried_deep_if", test_dce_dead_carried_deep_if},
          {"unread_checked_carried", test_unread_checked_carried},
          {"dce_constant_if_zero_for_dead_carried",
           test_dce_constant_if_zero_for_dead_carried},
          {"prune_dead_if_outputs", test_prune_dead_if_outputs},
          {"domain_proof_scope_all_passes", test_domain_proof_scope_all_passes},
          {"value_facts_join", test_value_facts_join},
          {"guards_meet", test_guards_meet},
          {"unified_goal_guards", test_unified_goal_guards},
          {"analysis_cache", test_analysis_cache},
          {"licm_keeps_proof_scope", test_licm_keeps_proof_scope},
          {"prove_no_throw_log1p_log1m", test_prove_no_throw_log1p_log1m},
          {"transform_bound_check_elim", test_transform_bound_check_elim},
          {"remat_tape", test_remat_tape},
          {"adj_read_alias_snapshot", test_adj_read_alias_snapshot},
          {"adj_zero_range_jit_parity", test_adj_zero_range_jit_parity},
          {"full_pipeline_complex_model", test_full_pipeline_complex_model},
      });
}
