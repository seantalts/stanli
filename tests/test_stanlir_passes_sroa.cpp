// Store forwarding, loop compaction, loop record rewriting, rerolling, and
// check-loop merging tests.
#include "stanlir_pass_test_helpers.hpp"

namespace {

using namespace stanli;
using namespace stanli::ir;
using namespace stanli_pass_tests;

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

void test_sroa_const_index_concat_free() {
  const auto loop_n_out = [](const Prog& p) -> int {
    const auto lp = find_op(p, OpKind::For);
    return lp ? (int)lp->n_out : -1;
  };
  const std::vector<double> data_k{1.0, 2.0, 3.0, 4.0,  5.0,  6.0,
                                   7.0, 8.0, 9.0, 10.0, 11.0, 12.0};
  const std::vector<std::vector<double>> pts{{0.5, -0.25, 1.0},
                                             {-1.0, 0.75, -0.5}};

  // 1. Constant-index + elementwise vector update (zero in-loop Concat):
  //    scalarizes vector[3] carry into 3 scalar carries.
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId x0 = b.param(Type::vec(3));
          const ValueId k = b.data(Type::vec(12), 0);
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 4), {x0},
              [&](ValueId t, const std::vector<ValueId>& c) {
                const ValueId off = b.binary(BinaryOp::IMul, t, i32(b, 3));
                const ValueId kt = b.gather_run(k, off, 3);
                const ValueId next = add(b, c[0], kt);
                return std::vector<ValueId>{next};
              });
          b.target_add(b.extract(out[0], {i32(b, 0)}));
          b.target_add(b.extract(out[0], {i32(b, 1)}));
          b.target_add(b.extract(out[0], {i32(b, 2)}));
        },
        data_k);
    Prog after = before;
    const PassOptions opt;
    const int n = pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("sroa const-index elementwise fired", n, 1);
    expect_count("sroa const-index elementwise 3 carries", loop_n_out(after),
                 3);
    check_bits("sroa const-index elementwise", before, after, pts);
  }

  // 2. Constant-index + in-bounds scalar Gather (rank 0, len 1): scalarizes
  //    with zero Concat or Gather left inside the loop.
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId x0 = b.param(Type::vec(3));
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 4), {x0},
              [&](ValueId, const std::vector<ValueId>& c) {
                const ValueId idx = b.constant_ivec({1});
                const ValueId g =
                    b.emit1(OpKind::Gather, 0, {c[0], idx}, Type::scalar());
                const ValueId next =
                    b.insert(c[0], {i32(b, 0)}, add(b, g, b.constant(0.5)));
                return std::vector<ValueId>{next};
              });
          b.target_add(b.extract(out[0], {i32(b, 0)}));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    const int n = pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("sroa const-index scalar gather fired", n, 1);
    expect_count("sroa const-index scalar gather 3 carries", loop_n_out(after),
                 3);
    expect_count("sroa const-index scalar gather removed",
                 count(after, OpKind::Gather), 0);
    check_bits("sroa const-index scalar gather", before, after, pts);
  }

  // 3. Constant-index + multi-element Gather (needs Concat): stays a vector.
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId x0 = b.param(Type::vec(3));
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 4), {x0},
              [&](ValueId, const std::vector<ValueId>& c) {
                const ValueId idx = b.constant_ivec({0, 2});
                const ValueId g =
                    b.emit1(OpKind::Gather, 0, {c[0], idx}, Type::vec(2));
                const ValueId s = b.reduce(ReduceOp::Sum, g);
                const ValueId next =
                    b.insert(c[0], {i32(b, 0)}, add(b, s, b.constant(0.25)));
                return std::vector<ValueId>{next};
              });
          b.target_add(b.extract(out[0], {i32(b, 0)}));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    expect_count("sroa const-index multi-gather skipped",
                 pass_sroa_small_vectors(after.m, after.fn, opt), 0);
    expect_count("sroa const-index multi-gather 1 carry", loop_n_out(after), 1);
  }

  // 4. Constant-index + Gather with kGatherRun flag: must NOT treat run
  //    start offset as a constant index vector.
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId x0 = b.param(Type::vec(3));
          const auto out =
              b.for_loop(i32(b, 0), i32(b, 4), {x0},
                         [&](ValueId, const std::vector<ValueId>& c) {
                           const ValueId g = b.gather_run(c[0], i32(b, 0), 1);
                           const ValueId s = b.reduce(ReduceOp::Sum, g);
                           const ValueId next = b.insert(
                               c[0], {i32(b, 0)}, add(b, s, b.constant(0.25)));
                           return std::vector<ValueId>{next};
                         });
          b.target_add(b.extract(out[0], {i32(b, 0)}));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    expect_count("sroa kGatherRun skipped",
                 pass_sroa_small_vectors(after.m, after.fn, opt), 0);
    expect_count("sroa kGatherRun 1 carry", loop_n_out(after), 1);
  }

  // 5. Dynamic-index + no whole-vector reads (e.g. graph scatter): stays a
  //    vector to avoid K-way Select chains.
  {
    const std::vector<double> edges{0.0, 2.0, 1.0, 0.0};
    const Prog before = build(
        [](Builder& b) {
          const ValueId x0 = b.param(Type::vec(4));
          const ValueId e = b.data(Type::vec(4), 0);
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 4), {x0},
              [&](ValueId t, const std::vector<ValueId>& c) {
                const ValueId idx = b.cast(CastOp::ToI32, b.extract(e, {t}));
                const ValueId old = b.extract(c[0], {idx});
                const ValueId next =
                    b.insert(c[0], {idx}, add(b, old, b.constant(1.0)));
                return std::vector<ValueId>{next};
              });
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
        },
        edges);
    Prog after = before;
    const PassOptions opt;
    expect_count("sroa dynamic whole=0 skipped",
                 pass_sroa_small_vectors(after.m, after.fn, opt), 0);
    expect_count("sroa dynamic whole=0 1 carry", loop_n_out(after), 1);
  }

  // 6. Singleton vector[1] carry with elementwise Exp + Binary::Add against a
  //    non-member vector[1] and scalar: member/rank-1 operands must go through
  //    elems() rather than the length-1 scalar broadcast shortcut.
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId x0 = b.param(Type::vec(1));
          const auto out =
              b.for_loop(i32(b, 0), i32(b, 3), {x0},
                         [&](ValueId, const std::vector<ValueId>& c) {
                           const ValueId e = b.unary(UnaryOp::Exp, c[0]);
                           return std::vector<ValueId>{e};
                         });
          b.target_add(b.extract(out[0], {i32(b, 0)}));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    expect_count("sroa vector[1] exp fired",
                 pass_sroa_small_vectors(after.m, after.fn, opt), 1);
    expect_count("sroa vector[1] exp 1 carry", loop_n_out(after), 1);
    check_bits("sroa vector[1] exp", before, after, {{0.2}, {-0.5}});
  }
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId x0 = b.param(Type::vec(1));
          const ValueId shift = b.constant_vec({0.25});
          const auto out =
              b.for_loop(i32(b, 0), i32(b, 3), {x0},
                         [&](ValueId, const std::vector<ValueId>& c) {
                           const ValueId s = add(b, c[0], shift);
                           const ValueId t = add(b, s, b.constant(0.5));
                           return std::vector<ValueId>{t};
                         });
          b.target_add(b.extract(out[0], {i32(b, 0)}));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    expect_count("sroa vector[1] add fired",
                 pass_sroa_small_vectors(after.m, after.fn, opt), 1);
    check_bits("sroa vector[1] add", before, after, {{0.5}, {-1.25}});
  }
}

void test_inline_short_concat_sums() {
  // 1. Short law=0 Sum over Concat of mixed active/inactive scalars inlines to
  //    left-to-right Add chain from +0.0 (bitwise identical, incl. signed 0).
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId c0 = b.constant(-0.0);
          const ValueId c1 = b.unary(UnaryOp::Exp, th);
          const ValueId c2 = b.constant(1.25);
          const ValueId v = b.concat({c0, c1, c2});
          b.target_add(b.reduce(ReduceOp::Sum, v, SumGrouping::InOrder));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("short concat sum reduces gone", count(after, OpKind::Reduce),
                 0);
    expect_count("short concat sum concats gone", count(after, OpKind::Concat),
                 0);
    check_bits("short concat sum", before, after, {{0.3}, {-1.7}, {0.0}});
  }
  // 2. Signed-zero parity: {-0.0, -0.0} sums to +0.0 matching sum_grouped.
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId v = b.concat({b.constant(-0.0), b.constant(-0.0)});
          b.target_add(b.reduce(ReduceOp::Sum, v, SumGrouping::InOrder));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("short concat sum sz reduces gone",
                 count(after, OpKind::Reduce), 0);
    check_bits("short concat sum signed zeros", before, after, {{}});
  }
  // 3. Pairwise grouping (law != 0) is left untouched.
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId v =
              b.concat({th, b.constant(1.0), b.unary(UnaryOp::Sin, th)});
          b.target_add(b.reduce(ReduceOp::Sum, v, SumGrouping::Pairwise));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("pairwise concat sum kept", count(after, OpKind::Reduce), 1);
    expect_count("pairwise concat kept", count(after, OpKind::Concat), 1);
  }
  // 4. Concat longer than kShortLogSumExp (9) is left untouched.
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          std::vector<ValueId> parts;
          for (int i = 0; i < 9; ++i)
            parts.push_back(i == 0 ? th : b.constant((double)i));
          b.target_add(
              b.reduce(ReduceOp::Sum, b.concat(parts), SumGrouping::InOrder));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("long concat sum kept", count(after, OpKind::Reduce), 1);
    expect_count("long concat kept", count(after, OpKind::Concat), 1);
  }
}

void test_local_short_lse_dead_drop_chain() {
  // 1. 3-deep HMM-style nested loops carrying a dead vector[3] accumulator
  //    through both the middle (j) and outer (t) loops into
  //    ReduceOp::LogSumExp.
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId acc0 = b.constant_vec({0.0, 0.0, 0.0});
        const ValueId lp0 = b.broadcast(th, Type::vec(27));
        const auto outer = b.for_loop(
            i32(b, 0), i32(b, 2), {acc0, lp0},
            [&](ValueId t, const std::vector<ValueId>& oc) {
              const auto mid = b.for_loop(
                  i32(b, 0), i32(b, 2), {oc[0], oc[1]},
                  [&](ValueId j, const std::vector<ValueId>& mc) {
                    const auto inner = b.for_loop(
                        i32(b, 0), i32(b, 2), {mc[0]},
                        [&](ValueId i, const std::vector<ValueId>& ic) {
                          const ValueId idx = b.binary(
                              BinaryOp::IAdd,
                              b.binary(BinaryOp::IAdd,
                                       b.binary(BinaryOp::IMul, t, i32(b, 9)),
                                       b.binary(BinaryOp::IMul, j, i32(b, 3))),
                              i);
                          const ValueId prev = b.extract(mc[1], {idx});
                          const ValueId term =
                              add(b, prev,
                                  mul(b, th,
                                      add(b, b.cast(CastOp::ToF64, i),
                                          b.constant(0.5))));
                          return std::vector<ValueId>{
                              b.insert(ic[0], {i}, term)};
                        });
                    const ValueId lse = b.reduce(ReduceOp::LogSumExp, inner[0]);
                    const ValueId out_idx =
                        b.binary(BinaryOp::IAdd,
                                 b.binary(BinaryOp::IMul, t, i32(b, 3)), j);
                    return std::vector<ValueId>{
                        inner[0], b.insert(mc[1], {out_idx}, lse)};
                  });
              return std::vector<ValueId>{mid[0], mid[1]};
            });
        b.target_add(b.reduce(ReduceOp::LogSumExp, outer[1]));
      },
      {});
  Prog after = before;
  const PassOptions opt;
  expect_true("dead drop chain rewrote lse",
              pass_sroa_small_vectors(after.m, after.fn, opt) > 0);
  // Both outer and middle For loops should have dropped the dead accumulator
  // slot (leaving only 1 carried slot: lp).
  for (OpId oi : after.m.region(after.m.functions[after.fn].body).ops) {
    if (after.m.op(oi).kind == OpKind::For) {
      expect_count("outer loop dead acc dropped", after.m.op(oi).n_out, 1);
      const OpId mid_oi = [&] {
        for (OpId boi : after.m.region(after.m.op(oi).region_id(0)).ops)
          if (after.m.op(boi).kind == OpKind::For) return boi;
        return OpId{};
      }();
      expect_true("mid loop found", mid_oi.valid());
      expect_count("mid loop dead acc dropped", after.m.op(mid_oi).n_out, 1);
    }
  }
  expect_count("only final lse reduce remains", count(after, OpKind::Reduce),
               1);
  check_parity("local short lse dead drop chain", before, after,
               {{0.3}, {-1.1}, {0.0}}, /*rtol=*/1e-14);
}

void test_dead_extract_after_insert() {
  // Dead kMayThrow scalar Extract(Insert(v, idx, val), idx) in the same region
  // is removed; live Extract and mismatched-index Extract are kept.
  const Prog before = build(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId idx = b.data(Type::scalar(Elem::I32), 0);
        const ValueId idx2 = b.data(Type::scalar(Elem::I32), 1);
        const ValueId v0 = b.broadcast(th, Type::vec(4));
        const ValueId v1 = b.insert(v0, {idx}, add(b, th, b.constant(1.0)));
        // Dead same-index extract (marked kMayThrow): dropped.
        const ValueId dead_same = b.extract(v1, {idx});
        b.module().or_op_flags(
            OpId{static_cast<uint32_t>(b.module().num_ops() - 1)}, kMayThrow);
        (void)dead_same;
        // Dead different-index extract (marked kMayThrow): kept.
        const ValueId dead_diff = b.extract(v1, {idx2});
        b.module().or_op_flags(
            OpId{static_cast<uint32_t>(b.module().num_ops() - 1)}, kMayThrow);
        (void)dead_diff;
        // Live same-index extract: kept (by SROA pass; DCE does not drop live).
        const ValueId live = b.extract(v1, {idx});
        b.target_add(mul(b, live, b.constant(2.0)));
      },
      {1.0, 2.0});
  Prog after = before;
  const PassOptions opt;
  (void)pass_sroa_small_vectors(after.m, after.fn, opt);
  expect_count("dead same-index extract dropped, others kept",
               count(after, OpKind::Extract), 2);
  check_parity("dead extract after insert", before, after, {{0.5}, {-2.0}});
}

void test_drop_write_only_carried_slots() {
  auto loop_n_out = [](const Prog& p) -> int {
    const Region& r = p.m.region(p.m.functions[p.fn].body);
    for (OpId oi : r.ops)
      if (p.m.op(oi).kind == OpKind::For) return p.m.op(oi).n_out;
    return -1;
  };
  // 1. Write-only vector[4] carried across a For loop with nested If branches
  //    (one branch yielding an invariant constant) is completely eliminated,
  //    leaving only the live scalar accumulator.
  {
    const std::vector<double> cues = {0.0, 2.0, 1.0, 3.0};
    const Prog before = build(
        [](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId cue = b.data(Type::vec(4), 0);
          const ValueId init = b.constant_vec({0.0, 0.0, 0.0, 0.0});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 3), {init, b.constant(0.0)},
              [&](ValueId t, const std::vector<ValueId>& c) {
                const ValueId idx = b.cast(CastOp::ToI32, b.extract(cue, {t}));
                const ValueId cond =
                    b.cmp(CmpOp::Gt, b.cast(CastOp::ToF64, t), b.constant(1.5));
                const auto br = b.if_else(
                    cond,
                    [&] {
                      const ValueId v1 = b.insert(c[0], {idx}, th);
                      return std::vector<ValueId>{
                          v1, add(b, c[1], mul(b, th, b.constant(2.0)))};
                    },
                    [&] {
                      const ValueId v2 = b.insert(init, {idx}, b.constant(1.0));
                      return std::vector<ValueId>{
                          v2, add(b, c[1], b.constant(1.0))};
                    });
                return br;
              });
          b.target_add(out[1]);
        },
        cues);
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("write-only carried slot dropped", loop_n_out(after), 1);
    expect_count("write-only inserts dropped", count(after, OpKind::Insert), 0);
    auto cb = compile(before, /*native=*/false);
    auto ca = compile(after, /*native=*/false);
    const auto rb = evaluate(*cb, {0.3});
    const auto ra = evaluate(*ca, {0.3});
    expect_true("write-only parity evaluates without throwing",
                !rb.threw && !ra.threw);
    check_parity("drop write-only carried slot", before, after,
                 {{0.3}, {-1.2}});
  }
  // 2. Unproven index on dead Insert keeps a kMayThrow | kKeepUnread Extract
  //    bounds check so out-of-range behavior is preserved.
  {
    const Prog before = build(
        [](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId idx = b.data(Type::scalar(Elem::I32), 0);
          const ValueId init = b.constant_vec({0.0, 0.0, 0.0, 0.0});
          const auto out = b.for_loop(
              i32(b, 0), i32(b, 2), {init},
              [&](ValueId, const std::vector<ValueId>& c) {
                const ValueId v1 = b.insert(c[0], {idx}, th);
                b.module().or_op_flags(
                    OpId{static_cast<uint32_t>(b.module().num_ops() - 1)},
                    kMayThrow);
                return std::vector<ValueId>{v1};
              });
          (void)out;
          b.target_add(th);
        },
        {9.0});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("unproven write-only slot dropped", loop_n_out(after), 0);
    expect_count("unproven write-only inserts dropped",
                 count(after, OpKind::Insert), 0);
    bool saw_guard = false;
    for (uint32_t i = 0; i < after.m.num_ops(); ++i) {
      const Op& op = after.m.op(OpId{i});
      if (op.kind == OpKind::Extract && (op.flags & kMayThrow) &&
          (op.flags & kKeepUnread))
        saw_guard = true;
    }
    expect_true("bounds check guard preserved", saw_guard);
    auto cb = compile(before, /*native=*/false);
    auto ca = compile(after, /*native=*/false);
    const auto rb = evaluate(*cb, {0.5});
    const auto ra = evaluate(*ca, {0.5});
    expect_true("out-of-range throw preserved", rb.threw && ra.threw);
  }
}

void test_inline_short_concat_cumsum_lse() {
  auto make_cumsum_site = [](Builder& b, int32_t len, bool is_2d = false) {
    KernelSite site;
    const std::vector<int32_t> idata =
        is_2d ? std::vector<int32_t>{1, len, 1} : std::vector<int32_t>{};
    if (!bind_kernel_site(OP_CUMSUM, 0, {len}, len, idata, nullptr, &site))
      throw std::runtime_error("no OP_CUMSUM kernel");
    site.adjoint_mask = 1;
    return b.add_site(std::move(site));
  };
  // 1. Short 1D OP_CUMSUM + Concat + dynamic Extract + LogSumExp inside a For
  //    loop (acat pattern): OP_CUMSUM, Concat, and Reduce all disappear and
  //    the loop matches exact lp/grad (within 1e-14 for short-LSE
  //    reassociation).
  {
    const std::vector<double> ys = {0.0, 2.0, 1.0, 3.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId mu = b.param(Type::scalar());
          const ValueId th = b.param(Type::vec(3));
          const ValueId y = b.data(Type::vec(4), 0);
          const uint32_t sid = make_cumsum_site(b, 3);
          b.for_loop(i32(b, 0), i32(b, 3), {},
                     [&](ValueId t, const std::vector<ValueId>&) {
                       const ValueId idx =
                           b.cast(CastOp::ToI32, b.extract(y, {t}));
                       const ValueId diff = b.binary(BinaryOp::Sub, mu, th);
                       const ValueId cs =
                           b.call_kernel(sid, {diff}, {Type::vec(3)})[0];
                       const ValueId p = b.concat({b.constant(0.0), cs});
                       const ValueId picked = b.extract(p, {idx});
                       const ValueId lse = b.reduce(ReduceOp::LogSumExp, p);
                       b.target_add(b.binary(BinaryOp::Sub, picked, lse));
                       return std::vector<ValueId>{};
                     });
        },
        ys);
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("acat cumsum concat gone", count(after, OpKind::Concat), 0);
    expect_count("acat cumsum call gone", count(after, OpKind::CallKernel), 0);
    expect_count("acat cumsum lse gone", count(after, OpKind::Reduce), 0);
    auto cb = compile(before, /*native=*/false);
    auto ca = compile(after, /*native=*/false);
    const std::vector<double> p0 = {0.4, -0.5, 0.2, 1.1};
    const auto rb = evaluate(*cb, p0);
    const auto ra = evaluate(*ca, p0);
    expect_true("acat parity evaluates without throwing",
                !rb.threw && !ra.threw);
    check_parity("inline short concat cumsum lse (acat)", before, after,
                 {p0, {-1.2, 0.3, -0.8, 0.5}}, /*rtol=*/1e-14);
  }
  // 2. Constant-offset Gather feeding Binary feeding OP_CUMSUM (acat_cs
  //    pattern): Gather, OP_CUMSUM, Concat, and Reduce all disappear and
  //    kMayThrow moves to the scalar Extracts.
  {
    const std::vector<double> ys = {0.0, 3.0, 1.0, 2.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId mu = b.param(Type::scalar());
          const ValueId th = b.param(Type::vec(3));
          const ValueId tbl = b.param(Type::vec(12));
          const ValueId y = b.data(Type::vec(4), 0);
          const uint32_t sid = make_cumsum_site(b, 3);
          const ValueId offs = b.constant_vec({0.0, 4.0, 8.0});
          b.module().types[offs.v] = Type::vec(3, Elem::I32);
          b.for_loop(
              i32(b, 0), i32(b, 3), {},
              [&](ValueId t, const std::vector<ValueId>&) {
                const ValueId idx = b.cast(CastOp::ToI32, b.extract(y, {t}));
                const ValueId gidx = b.binary(BinaryOp::IAdd, offs, t);
                const ValueId gv = b.gather(tbl, gidx);
                b.module().or_op_flags(
                    OpId{static_cast<uint32_t>(b.module().num_ops() - 1)},
                    kMayThrow);
                const ValueId diff = b.binary(BinaryOp::Sub, mu,
                                              b.binary(BinaryOp::Sub, th, gv));
                const ValueId cs =
                    b.call_kernel(sid, {diff}, {Type::vec(3)})[0];
                const ValueId p = b.concat({b.constant(0.0), cs});
                const ValueId picked = b.extract(p, {idx});
                const ValueId lse = b.reduce(ReduceOp::LogSumExp, p);
                b.target_add(b.binary(BinaryOp::Sub, picked, lse));
                return std::vector<ValueId>{};
              });
        },
        ys);
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("acat_cs gather gone", count(after, OpKind::Gather), 0);
    expect_count("acat_cs concat gone", count(after, OpKind::Concat), 0);
    expect_count("acat_cs cumsum call gone", count(after, OpKind::CallKernel),
                 0);
    expect_count("acat_cs lse gone", count(after, OpKind::Reduce), 0);
    std::vector<double> p0(16, 0.1);
    p0[0] = 0.3;
    p0[1] = -0.2;
    p0[2] = 0.5;
    p0[3] = 0.9;
    auto cb = compile(before, /*native=*/false);
    auto ca = compile(after, /*native=*/false);
    const auto rb = evaluate(*cb, p0);
    const auto ra = evaluate(*ca, p0);
    expect_true("acat_cs parity evaluates without throwing",
                !rb.threw && !ra.threw);
    check_parity("inline short concat cumsum lse (acat_cs)", before, after,
                 {p0}, /*rtol=*/1e-14);
  }
  // 3. Unproven out-of-range Extract index keeps a kMayThrow | kKeepUnread
  //    guard and preserves throwing behavior.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(3));
          const ValueId idx = b.data(Type::scalar(Elem::I32), 0);
          const uint32_t sid = make_cumsum_site(b, 3);
          const ValueId cs = b.call_kernel(sid, {th}, {Type::vec(3)})[0];
          const ValueId p = b.concat({b.constant(0.0), cs});
          const ValueId picked = b.extract(p, {idx});
          b.module().or_op_flags(
              OpId{static_cast<uint32_t>(b.module().num_ops() - 1)}, kMayThrow);
          b.target_add(picked);
        },
        {9.0});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("oob cumsum concat gone", count(after, OpKind::Concat), 0);
    expect_count("oob cumsum call gone", count(after, OpKind::CallKernel), 0);
    auto cb = compile(before, /*native=*/false);
    auto ca = compile(after, /*native=*/false);
    const auto rb = evaluate(*cb, {0.1, 0.2, 0.3});
    const auto ra = evaluate(*ca, {0.1, 0.2, 0.3});
    expect_true("oob extract throw preserved", rb.threw && ra.threw);
  }
  // 4. 2D OP_CUMSUM (idata.size() == 3) is left untouched.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(3));
          const uint32_t sid = make_cumsum_site(b, 3, /*is_2d=*/true);
          const ValueId cs = b.call_kernel(sid, {th}, {Type::vec(3)})[0];
          const ValueId p = b.concat({b.constant(0.0), cs});
          b.target_add(b.reduce(ReduceOp::LogSumExp, p));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("2d cumsum kept", count(after, OpKind::CallKernel), 1);
    expect_count("2d cumsum concat kept", count(after, OpKind::Concat), 1);
  }
  // 5. Length-1 rank-1 broadcast operand (both param vec(1) and length-1
  //    kMayThrow Gather) feeding Binary -> OP_CUMSUM reads lane 0 instead of
  //    OOB lane k.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId v1 = b.param(Type::vec(1));
          const ValueId th = b.param(Type::vec(3));
          const ValueId tbl = b.param(Type::vec(4));
          const uint32_t sid = make_cumsum_site(b, 3);
          const ValueId off1 = b.constant_vec({0.0});
          b.module().types[off1.v] = Type::vec(1, Elem::I32);
          b.for_loop(
              i32(b, 0), i32(b, 3), {},
              [&](ValueId t, const std::vector<ValueId>&) {
                const ValueId gidx = b.binary(BinaryOp::IAdd, off1, t);
                const ValueId g1 = b.gather(tbl, gidx);
                b.module().or_op_flags(
                    OpId{static_cast<uint32_t>(b.module().num_ops() - 1)},
                    kMayThrow);
                const ValueId s = b.binary(BinaryOp::Add,
                                           b.binary(BinaryOp::Add, th, v1), g1);
                const ValueId cs = b.call_kernel(sid, {s}, {Type::vec(3)})[0];
                const ValueId p = b.concat({b.constant(0.0), cs});
                b.target_add(b.reduce(ReduceOp::LogSumExp, p));
                return std::vector<ValueId>{};
              });
        },
        {});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("len1 broadcast gather gone", count(after, OpKind::Gather), 0);
    expect_count("len1 broadcast concat gone", count(after, OpKind::Concat), 0);
    expect_count("len1 broadcast cumsum gone", count(after, OpKind::CallKernel),
                 0);
    expect_count("len1 broadcast lse gone", count(after, OpKind::Reduce), 0);
    const std::vector<double> p0 = {0.25, -0.4, 0.3, 0.7, 0.1, -0.2, 0.5, 0.8};
    auto cb = compile(before, /*native=*/false);
    auto ca = compile(after, /*native=*/false);
    const auto rb = evaluate(*cb, p0);
    const auto ra = evaluate(*ca, p0);
    expect_true("len1 broadcast parity evaluates without throwing",
                !rb.threw && !ra.threw);
    check_parity("inline short concat cumsum lse (len1 broadcast)", before,
                 after, {p0, {-0.5, 0.1, -0.2, 0.6, 0.4, 0.2, -0.1, 0.3}},
                 /*rtol=*/1e-14);
  }
  // 6. Effectful op between a kMayThrow Gather and OP_CUMSUM keeps the Gather
  //    in place so the bounds error still fires before the print.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId tbl = b.param(Type::vec(4));
          const ValueId base = b.data(Type::scalar(Elem::I32), 0);
          const uint32_t sid = make_cumsum_site(b, 3);
          const ValueId offs = b.constant_vec({0.0, 1.0, 2.0});
          b.module().types[offs.v] = Type::vec(3, Elem::I32);
          const ValueId gidx = b.binary(BinaryOp::IAdd, offs, base);
          const ValueId gv = b.gather(tbl, gidx);
          b.module().or_op_flags(
              OpId{static_cast<uint32_t>(b.module().num_ops() - 1)}, kMayThrow);
          b.print("after gather", {base});
          const ValueId cs = b.call_kernel(sid, {gv}, {Type::vec(3)})[0];
          const ValueId p = b.concat({b.constant(0.0), cs});
          b.target_add(b.reduce(ReduceOp::LogSumExp, p));
        },
        {9.0});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("effect barrier keeps gather", count(after, OpKind::Gather),
                 1);
    bool gather_may_throw = false;
    for (uint32_t i = 0; i < after.m.num_ops(); ++i) {
      const Op& op = after.m.op(OpId{i});
      if (op.kind == OpKind::Gather)
        gather_may_throw = (op.flags & kMayThrow) != 0;
    }
    expect_true("effect barrier keeps gather kMayThrow", gather_may_throw);
    auto cb = compile(before, /*native=*/false);
    auto ca = compile(after, /*native=*/false);
    const std::vector<double> p0 = {0.1, 0.2, 0.3, 0.4};
    const auto rb = evaluate(*cb, p0);
    const auto ra = evaluate(*ca, p0);
    expect_true("effect barrier preserves throw before print",
                rb.threw && ra.threw && rb.prints == ra.prints);
  }
  // 7. Binary tie-breaking law (e.g. Fmax law=1) is preserved when
  //    scalarized into OP_CUMSUM + Concat + Sum.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(3));
          const uint32_t sid = make_cumsum_site(b, 3);
          const ValueId fm = b.binary(BinaryOp::Fmax, x, b.constant(0.0), 1);
          const ValueId cs = b.call_kernel(sid, {fm}, {Type::vec(3)})[0];
          const ValueId p = b.concat({b.constant(0.0), cs});
          b.target_add(b.reduce(ReduceOp::Sum, p));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("fmax cumsum concat gone", count(after, OpKind::Concat), 0);
    expect_count("fmax cumsum call gone", count(after, OpKind::CallKernel), 0);
    expect_count("fmax cumsum sum gone", count(after, OpKind::Reduce), 0);
    auto cb = compile(before, /*native=*/false);
    auto ca = compile(after, /*native=*/false);
    const std::vector<double> p0 = {0.0, 0.0, 0.0};
    const auto rb = evaluate(*cb, p0);
    const auto ra = evaluate(*ca, p0);
    expect_true("fmax cumsum law=1 evaluates without throwing",
                !rb.threw && !ra.threw);
    expect_true("fmax cumsum law=1 gradient is [3, 2, 1]",
                rb.grad.size() == 3 && ra.grad.size() == 3 &&
                    rb.grad[0] == 3.0 && rb.grad[1] == 2.0 &&
                    rb.grad[2] == 1.0 && ra.grad == rb.grad);
    check_parity("inline short concat cumsum sum (fmax law=1)", before, after,
                 {p0, {-1.0, 0.0, 2.0}}, /*rtol=*/1e-14);
  }
  // 8. A kKeepUnread consumer (e.g. pinned unread LogSumExp) blocks rewriting
  //    so kKeepUnread is never dropped.
  {
    const Prog before = build(
        [&](Builder& b) {
          const ValueId x = b.param(Type::vec(3));
          const uint32_t sid = make_cumsum_site(b, 3);
          const ValueId cs = b.call_kernel(sid, {x}, {Type::vec(3)})[0];
          const ValueId p = b.concat({b.constant(0.0), cs});
          (void)b.reduce(ReduceOp::LogSumExp, p);
          b.module().or_op_flags(
              OpId{static_cast<uint32_t>(b.module().num_ops() - 1)},
              kKeepUnread);
          b.target_add(b.reduce(ReduceOp::Sum, p));
        },
        {});
    Prog after = before;
    const PassOptions opt;
    (void)pass_sroa_small_vectors(after.m, after.fn, opt);
    expect_count("keep-unread cumsum concat kept", count(after, OpKind::Concat),
                 1);
    expect_count("keep-unread cumsum call kept",
                 count(after, OpKind::CallKernel), 1);
    expect_count("keep-unread cumsum reduces kept",
                 count(after, OpKind::Reduce), 2);
    bool lse_kept_unread = false;
    for (uint32_t i = 0; i < after.m.num_ops(); ++i) {
      const Op& op = after.m.op(OpId{i});
      if (op.kind == OpKind::Reduce && (ReduceOp)op.sub == ReduceOp::LogSumExp)
        lse_kept_unread = (op.flags & kKeepUnread) != 0;
    }
    expect_true("keep-unread flag preserved on LogSumExp", lse_kept_unread);
  }
}

void test_reroll_heavy_additive_tail() {
  constexpr int kLanes = 40;
  auto make_prog = [](int mode) {
    // mode 0: kept - tail, mode 1: tail + kept, mode 2: tail - kept (rejected).
    return build([mode](Builder& b) {
      const ValueId mu = b.param(Type::vec(kLanes));
      const ValueId phi = b.param(Type::scalar());
      for (int i = 0; i < kLanes; ++i) {
        const ValueId mui = b.extract(mu, {i32(b, i)});
        KernelSite site;
        if (!bind_kernel_site(OP_NEG_BINOMIAL_2_LPMF,
                              DensityMode{7, false, false}.byte(), {1, 1}, 1,
                              {(i % 4) + 1}, nullptr, &site))
          throw std::logic_error("missing neg_binomial_2_lpmf");
        site.adjoint_mask = 3u;
        const ValueId nb =
            b.call_kernel(b.add_site(site), {mui, phi}, {Type::scalar()})[0];
        const ValueId ratio = b.binary(BinaryOp::Div, phi, add(b, mui, phi));
        const ValueId pw = b.binary(BinaryOp::Pow, ratio, phi);
        const ValueId tail = b.unary(UnaryOp::Log1m, pw);
        const ValueId term = mode == 0   ? b.binary(BinaryOp::Sub, nb, tail)
                             : mode == 1 ? add(b, tail, nb)
                                         : b.binary(BinaryOp::Sub, tail, nb);
        b.target_add(term);
      }
    });
  };
  std::vector<double> mu_val(kLanes);
  for (int i = 0; i < kLanes; ++i) mu_val[(size_t)i] = 0.5 + 0.1 * i;
  std::vector<double> flat = mu_val;
  flat.push_back(2.5);
  std::vector<double> flat2 = mu_val;
  flat2.push_back(1.2);
  const std::vector<std::vector<double>> inputs{flat, flat2};

  // mode 0: Sub(kept, tail) -> vectorizes tail, recombines per lane.
  {
    const Prog before = make_prog(0);
    Prog after = before;
    const int n = pass_reroll_densities(after.m, after.fn);
    expect_count("heavy tail Sub(kept,tail) rewritten", n, 1);
    expect_count("heavy tail Sub: scalar nb kept",
                 count(after, OpKind::CallKernel), kLanes);
    expect_count("heavy tail Sub: 1 vector Pow",
                 count(after, OpKind::Binary, BinaryOp::Pow), 1);
    expect_count("heavy tail Sub: 1 vector Log1m",
                 count(after, OpKind::Unary, UnaryOp::Log1m), 1);
    expect_count("heavy tail Sub: 0 pairwise Sum",
                 count(after, OpKind::Reduce, ReduceOp::Sum), 0);
    expect_count("heavy tail Sub: 0 Neg",
                 count(after, OpKind::Unary, UnaryOp::Neg), 0);
    expect_count("heavy tail Sub: TargetAdd count",
                 count(after, OpKind::TargetAdd), kLanes);
    check_parity("heavy tail Sub(kept,tail)", before, after, inputs, 1e-13);
    check_parity("heavy tail Sub(kept,tail) jit", before, after, inputs, 1e-13,
                 true);
  }
  // mode 1: Add(tail, kept) -> vectorizes lhs tail, recombines per lane.
  {
    const Prog before = make_prog(1);
    Prog after = before;
    const int n = pass_reroll_densities(after.m, after.fn);
    expect_count("heavy tail Add(tail,kept) rewritten", n, 1);
    expect_count("heavy tail Add: scalar nb kept",
                 count(after, OpKind::CallKernel), kLanes);
    expect_count("heavy tail Add: 1 vector Pow",
                 count(after, OpKind::Binary, BinaryOp::Pow), 1);
    expect_count("heavy tail Add: 0 pairwise Sum",
                 count(after, OpKind::Reduce, ReduceOp::Sum), 0);
    expect_count("heavy tail Add: 0 Neg",
                 count(after, OpKind::Unary, UnaryOp::Neg), 0);
    expect_count("heavy tail Add: TargetAdd count",
                 count(after, OpKind::TargetAdd), kLanes);
    check_parity("heavy tail Add(tail,kept)", before, after, inputs, 1e-13);
    check_parity("heavy tail Add(tail,kept) jit", before, after, inputs, 1e-13,
                 true);
  }
  // mode 2: Sub(tail, kept) -> must NOT split lhs tail of Sub.
  {
    const Prog before = make_prog(2);
    Prog after = before;
    const int n = pass_reroll_densities(after.m, after.fn);
    expect_count("heavy tail Sub(tail,kept) rejected", n, 0);
    expect_count("heavy tail Sub(tail,kept): Pow kept",
                 count(after, OpKind::Binary, BinaryOp::Pow), kLanes);
  }
  // mode 3: large lane-local cancelling terms (+1e307 - exp(log(1e307))) must
  // stay finite rather than overflowing separate sums into +inf - inf = NaN.
  {
    const Prog before = build([](Builder& b) {
      const ValueId phi = b.param(Type::scalar());
      const ValueId xs = b.param(Type::vec(kLanes));
      for (int i = 0; i < kLanes; ++i) {
        KernelSite site;
        if (!bind_kernel_site(OP_NEG_BINOMIAL_2_LPMF,
                              DensityMode{7, false, false}.byte(), {1, 1}, 1,
                              {(i % 4) + 1}, nullptr, &site))
          throw std::logic_error("missing neg_binomial_2_lpmf");
        site.adjoint_mask = 3u;
        const ValueId nb = b.call_kernel(
            b.add_site(site), {b.constant(1.0), phi}, {Type::scalar()})[0];
        const ValueId xi = b.extract(xs, {i32(b, i)});
        const ValueId kept = add(b, nb, xi);
        const ValueId tail = b.unary(UnaryOp::Exp, b.unary(UnaryOp::Log, xi));
        b.target_add(b.binary(BinaryOp::Sub, kept, tail));
      }
    });
    std::vector<double> big(1 + kLanes);
    big[0] = 2.0;
    for (int i = 0; i < kLanes; ++i) big[1 + (size_t)i] = 1e307 + i * 1e305;
    Prog after = before;
    const int n = pass_reroll_densities(after.m, after.fn);
    expect_count("heavy tail cancelling rewritten", n, 1);
    expect_count("heavy tail cancelling: scalar nb kept",
                 count(after, OpKind::CallKernel), kLanes);
    expect_count("heavy tail cancelling: 1 vector Exp",
                 count(after, OpKind::Unary, UnaryOp::Exp), 1);
    expect_count("heavy tail cancelling: 1 vector Log",
                 count(after, OpKind::Unary, UnaryOp::Log), 1);
    expect_count("heavy tail cancelling: 0 pairwise Sum",
                 count(after, OpKind::Reduce, ReduceOp::Sum), 0);
    expect_count("heavy tail cancelling: TargetAdd count",
                 count(after, OpKind::TargetAdd), kLanes);
    check_parity("heavy tail cancelling", before, after, {big}, 1e-13);
    check_parity("heavy tail cancelling jit", before, after, {big}, 1e-13,
                 true);
  }
  // Interleaved unrelated TargetAdd between lanes prevents moving TargetAdds.
  {
    const Prog before = build([](Builder& b) {
      const ValueId mu = b.param(Type::vec(kLanes));
      const ValueId phi = b.param(Type::scalar());
      for (int i = 0; i < kLanes; ++i) {
        const ValueId mui = b.extract(mu, {i32(b, i)});
        KernelSite site;
        if (!bind_kernel_site(OP_NEG_BINOMIAL_2_LPMF,
                              DensityMode{7, false, false}.byte(), {1, 1}, 1,
                              {(i % 4) + 1}, nullptr, &site))
          throw std::logic_error("missing neg_binomial_2_lpmf");
        site.adjoint_mask = 3u;
        const ValueId nb =
            b.call_kernel(b.add_site(site), {mui, phi}, {Type::scalar()})[0];
        const ValueId ratio = b.binary(BinaryOp::Div, phi, add(b, mui, phi));
        const ValueId pw = b.binary(BinaryOp::Pow, ratio, phi);
        const ValueId tail = b.unary(UnaryOp::Log1m, pw);
        b.target_add(b.binary(BinaryOp::Sub, nb, tail));
        if (i == kLanes / 2) b.target_add(phi);
      }
    });
    Prog after = before;
    const int n = pass_reroll_densities(after.m, after.fn);
    expect_count("heavy tail interleaved TargetAdd rejected", n, 0);
    expect_count("heavy tail interleaved: Pow kept",
                 count(after, OpKind::Binary, BinaryOp::Pow), kLanes);
  }
}

void test_simplex_log_hoist_f64_data_idx() {
  // Regression: LDA-style index arrays loaded as F64 Const vectors and cast via
  // Cast(ToI32, Extract(cvec, n)) must still allow hoist_simplex_log_extracts
  // to hoist UnaryOp::Log out of the outer For loop.
  constexpr int64_t K = 5;
  constexpr int64_t N = 20;
  std::vector<double> idx(N);
  for (int64_t n = 0; n < N; ++n) idx[(size_t)n] = (double)(n % K);
  const Prog before = build(
      [&](Builder& b) {
        const ValueId raw = b.param(Type::vec(K - 1));
        KernelSite site;
        expect_true("simplex bind",
                    bind_kernel_site(OP_CONSTRAIN_SIMPLEX, 0, {K - 1}, K,
                                     {1, 2, 3, 4, 5}, nullptr, &site));
        const uint32_t sid = b.add_site(std::move(site));
        const auto sc =
            b.call_kernel(sid, {raw}, {Type::vec(K), Type::scalar()});
        const ValueId theta = sc[0];
        b.target_add(sc[1]);
        const ValueId is = b.constant_vec(idx);
        const ValueId zvec = b.constant_vec(std::vector<double>(K, 0.0));
        b.for_loop(
            i32(b, 0), i32(b, N - 1), {},
            [&](ValueId n, const std::vector<ValueId>&) {
              const ValueId ev = b.extract(is, {n});
              b.module().clear_op_flags(
                  OpId{(uint32_t)(b.module().num_ops() - 1)}, kMayThrow);
              const ValueId j = b.cast(CastOp::ToI32, ev);
              const auto gamma = b.for_loop(
                  i32(b, 0), i32(b, K - 1), {zvec},
                  [&](ValueId k, const std::vector<ValueId>& cur) {
                    const ValueId lt =
                        b.unary(UnaryOp::Log, b.extract(theta, {j}));
                    const ValueId kd = b.cast(CastOp::ToF64, k);
                    const ValueId t = add(b, lt, mul(b, kd, b.constant(0.1)));
                    return std::vector<ValueId>{b.insert(cur[0], {k}, t)};
                  });
              b.target_add(b.reduce(ReduceOp::LogSumExp, gamma[0]));
              return std::vector<ValueId>{};
            });
      },
      {});
  Prog after = before;
  const PassOptions opt;
  expect_eq("simplex f64 idx rewritten",
            pass_sroa_small_vectors(after.m, after.fn, opt), 1);
  int top_logs = 0, inner_logs = 0;
  const Region& top = after.m.region(after.m.functions[after.fn].body);
  for (OpId oi : top.ops) {
    const Op op = after.m.op(oi);
    if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log &&
        after.m.type(after.m.out(op, 0)).size() == K)
      ++top_logs;
    if (op.kind == OpKind::For) {
      for (OpId boi : after.m.region(op.region_id(0)).ops) {
        const Op bop = after.m.op(boi);
        if (bop.kind == OpKind::Unary && (UnaryOp)bop.sub == UnaryOp::Log)
          ++inner_logs;
      }
    }
  }
  expect_eq("simplex f64 idx hoisted vector log", top_logs, 1);
  // Only the inline short log_sum_exp's own log(sum(exp(...))) remains inside
  // the outer loop.
  expect_eq("simplex f64 idx only lse log inside loop", inner_logs, 1);
  check_parity("simplex log hoist f64 data idx", before, after,
               {{0.1, -0.2, 0.3, -0.1}, {0.5, 0.5, -0.5, 0.2}}, /*rtol=*/1e-13);
}

}  // namespace

int main() {
  return run_pass_cases(
      "test_stanlir_passes_sroa",
      {
          {"store_forward_and_dead_stores", test_store_forward_and_dead_stores},
          {"store_forward_exact_chain", test_store_forward_exact_chain},
          {"collapse_idempotent_loops", test_collapse_idempotent_loops},
          {"reroll_add_chains", test_reroll_add_chains},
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
          {"merge_check_loops", test_merge_check_loops},
          {"merge_check_loops_keeps_proved_domains",
           test_merge_check_loops_keeps_proved_domains},
          {"reduce_loops_fuse_unit_seed", test_reduce_loops_fuse_unit_seed},
          {"sroa_const_index_concat_free", test_sroa_const_index_concat_free},
          {"inline_short_concat_sums", test_inline_short_concat_sums},
          {"local_short_lse_dead_drop_chain",
           test_local_short_lse_dead_drop_chain},
          {"dead_extract_after_insert", test_dead_extract_after_insert},
          {"drop_write_only_carried_slots", test_drop_write_only_carried_slots},
          {"inline_short_concat_cumsum_lse",
           test_inline_short_concat_cumsum_lse},
          {"reroll_heavy_additive_tail", test_reroll_heavy_additive_tail},
          {"simplex_log_hoist_f64_data_idx",
           test_simplex_log_hoist_f64_data_idx},
      });
}
