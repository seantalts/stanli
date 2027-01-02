// Loop data tables, gather kernels, slice hoisting, gather fusion, and
// adversarial edge-case tests.
#include "stanlir_pass_test_helpers.hpp"

namespace {

using namespace stanli;
using namespace stanli::ir;
using namespace stanli_pass_tests;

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

  // 15b. Failing outer loop nest caps its recording attempt at half the
  //      remaining budget so its inner loop still records into a table.
  {
    std::vector<double> data(20, 0.25);
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(1));
          const ValueId t0 = b.extract(th, {i32(b, 0)});
          const ValueId d = b.data(Type::vec(20), 0);
          const auto outer = b.for_loop(
              i32(b, 0), i32(b, 19), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                // Keep outer resolved_ high and recorded_ low so it runs until
                // hitting the recording budget instead of failing the ratio
                // guard after two trips.
                ValueId dsum = b.constant(0.0);
                for (int k = 0; k < 6; ++k) {
                  const ValueId idx = b.binary(BinaryOp::IAdd, i, i32(b, k));
                  const ValueId cidx = b.select(
                      b.cmp(CmpOp::Lt, idx, i32(b, 20)), idx, i32(b, 0));
                  dsum =
                      add(b, dsum, b.unary(UnaryOp::Exp, b.extract(d, {cidx})));
                }
                const auto inner = b.for_loop(
                    i32(b, 0), i32(b, 4), {b.constant(0.0)},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      const ValueId w =
                          b.unary(UnaryOp::Exp, b.extract(d, {j}));
                      return std::vector<ValueId>{add(b, ic[0], mul(b, t0, w))};
                    });
                return std::vector<ValueId>{
                    add(b, oc[0], add(b, dsum, inner[0]))};
              });
          b.target_add(outer[0]);
        },
        data);
    LoopTableOptions tight;
    tight.max_evals = 250;
    PassStats st;
    const Prog after = recorded(before, nullptr, tight, &st);
    expect_count("outer budget cap: inner loop still recorded",
                 st.recorded_loops, 1);
    check_bits("outer budget cap", before, after, {std::vector<double>{0.7}});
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
                           OpKind::Binary, (uint16_t)BinaryOp::IAdd, {iv, ten},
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

void test_o1_gap_loop_passes() {
  PassOptions opt;
  // 1) Multi-consumer / If-nested producer fusion with 1-based -> 0-based
  // index folding: for (i in 1:N) mu[i] = a + b * x[i-1]; followed by a
  // check loop and an If-guarded pair of density loops on 0..N-1.
  {
    const int32_t N = 16;
    std::vector<double> data((size_t)N);
    for (int32_t k = 0; k < N; ++k) data[(size_t)k] = 0.2 * (k - 5);
    Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId a = b.extract(th, {i32(b, 0)});
          const ValueId c = b.extract(th, {i32(b, 1)});
          const ValueId x = b.data(Type::vec(N), 0);
          const ValueId z = b.constant_vec(std::vector<double>((size_t)N, 0.0));
          const ValueId mu = b.for_loop(
              i32(b, 1), i32(b, N), {z},
              [&](ValueId i, const std::vector<ValueId>& st) {
                const ValueId j = b.binary(BinaryOp::ISub, i, i32(b, 1));
                const ValueId xi = b.emit1(OpKind::Extract, 0, {x, j},
                                           Type::scalar(), 0, 0, 0);
                const ValueId v =
                    b.binary(BinaryOp::Add, a, b.binary(BinaryOp::Mul, c, xi));
                return std::vector<ValueId>{b.emit1(
                    OpKind::Insert, 0, {st[0], j, v}, Type::vec(N), 0, 0, 0)};
              })[0];
          // Check loop (0..N-1) reading mu[k].
          b.for_loop(i32(b, 0), i32(b, N - 1), {},
                     [&](ValueId k, const std::vector<ValueId>&) {
                       const ValueId mk = b.extract(mu, {k});
                       b.if_else(
                           b.cmp(CmpOp::Ne, mk, mk),
                           [&] {
                             b.reject("nonfinite", {mk});
                             return std::vector<ValueId>{};
                           },
                           [&] { return std::vector<ValueId>{}; });
                       return std::vector<ValueId>{};
                     });
          // If-guarded pair of density loops (0..N-1) reading mu[k].
          const ValueId flag = b.cmp(CmpOp::Gt, c, b.constant(0.0));
          b.if_else(
              flag,
              [&] {
                b.for_loop(i32(b, 0), i32(b, N - 1), {},
                           [&](ValueId k, const std::vector<ValueId>&) {
                             const ValueId mk = b.extract(mu, {k});
                             b.target_add(b.binary(BinaryOp::Mul, mk, mk));
                             return std::vector<ValueId>{};
                           });
                return std::vector<ValueId>{};
              },
              [&] {
                b.for_loop(i32(b, 0), i32(b, N - 1), {},
                           [&](ValueId k, const std::vector<ValueId>&) {
                             const ValueId mk = b.extract(mu, {k});
                             b.target_add(mk);
                             return std::vector<ValueId>{};
                           });
                return std::vector<ValueId>{};
              });
        },
        data);
    Prog after = before;
    const int fused =
        pass_fuse_loops(after.m, after.fn, opt, kFuseProducerLoops);
    expect_true("multi-consumer If-nested producer loop fused", fused == 1);
    int n_isub = 0;
    pass_detail::walk_region(
        after.m, after.m.functions[after.fn].body, [&](OpId oi, RegionId) {
          const Op op = after.m.op(oi);
          if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::ISub)
            ++n_isub;
        });
    expect_true("1-based producer index folded to bare 0-based consumer iv",
                n_isub == 0);
    check_parity("multi-consumer If-nested producer fusion", before, after,
                 {{0.3, 0.7}, {-0.5, -0.4}});
  }

  // 2) Fresh producer loop with Unary::InvLogit feeding OP_BINOMIAL_LPMF
  // vectorizes so rewrite_binomial_inv_logit can lower to binomial_logit.
  {
    const int32_t N = 64;
    std::vector<double> data((size_t)N);
    for (int32_t k = 0; k < N; ++k) data[(size_t)k] = 0.05 * (k - 32);
    std::vector<int32_t> idata;
    idata.push_back(N);
    for (int32_t k = 0; k < N; ++k) idata.push_back(k % 11);
    idata.push_back(N);
    for (int32_t k = 0; k < N; ++k) idata.push_back(10);
    idata.push_back(0);
    KernelSite site;
    expect_true(
        "bind OP_BINOMIAL_LPMF",
        bind_kernel_site(OP_BINOMIAL_LPMF, 1u, {N}, 1, idata, nullptr, &site));
    Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId a = b.extract(th, {i32(b, 0)});
          const ValueId c = b.extract(th, {i32(b, 1)});
          const ValueId x = b.data(Type::vec(N), 0);
          const ValueId z = b.constant_vec(std::vector<double>((size_t)N, 0.0));
          const ValueId p = b.for_loop(
              i32(b, 1), i32(b, N), {z},
              [&](ValueId i, const std::vector<ValueId>& st) {
                const ValueId j = b.binary(BinaryOp::ISub, i, i32(b, 1));
                const ValueId xi = b.extract(x, {j});
                const ValueId eta =
                    b.binary(BinaryOp::Add, a, b.binary(BinaryOp::Mul, c, xi));
                const ValueId pr = b.unary(UnaryOp::InvLogit, eta);
                return std::vector<ValueId>{b.insert(st[0], {j}, pr)};
              })[0];
          const uint32_t s = b.add_site(site);
          b.target_add(b.call_kernel(s, {p}, {Type::scalar()})[0]);
        },
        data);
    Prog after = before;
    pass_vectorize_for_interp(after.m, after.fn, nullptr, /*block_loops=*/true);
    int n_for = 0;
    pass_detail::walk_region(after.m, after.m.functions[after.fn].body,
                             [&](OpId oi, RegionId) {
                               if (after.m.op(oi).kind == OpKind::For) ++n_for;
                             });
    expect_true("binomial(inv_logit) producer loop vectorized", n_for == 0);
    check_parity("binomial(inv_logit) producer vectorization", before, after,
                 {{0.2, 0.5}, {-0.3, 0.1}}, 1e-13);
  }

  // 3) Large single-TargetAdd stdlib density loop is not 4096-lane strip-mined.
  {
    const int32_t N = 8192;
    std::vector<double> data(2 * (size_t)N);
    for (int32_t k = 0; k < N; ++k) {
      data[(size_t)k] = 0.001 * (k - N / 2);
      data[(size_t)N + (size_t)k] = 0.0005 * k;
    }
    KernelSite nsite;
    expect_true(
        "bind scalar OP_NORMAL_LPDF",
        bind_kernel_site(OP_NORMAL_LPDF, DensityMode{6, false, false}.byte(),
                         {1, 1, 1}, 1, {}, nullptr, &nsite));
    Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId alpha = b.extract(th, {i32(b, 0)});
          const ValueId sigma =
              b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 1)}));
          const ValueId y = b.data(Type::vec(N), 0);
          const ValueId x = b.data(Type::vec(N), N);
          const uint32_t s = b.add_site(nsite);
          b.for_loop(i32(b, 0), i32(b, N - 1), {},
                     [&](ValueId k, const std::vector<ValueId>&) {
                       const ValueId yk = b.extract(y, {k});
                       const ValueId mk =
                           b.binary(BinaryOp::Add, alpha, b.extract(x, {k}));
                       b.target_add(b.call_kernel(s, {yk, mk, sigma},
                                                  {Type::scalar()})[0]);
                       return std::vector<ValueId>{};
                     });
        },
        data);
    Prog after = before;
    pass_vectorize_for_interp(after.m, after.fn, nullptr,
                              /*block_loops=*/false);
    int n_for = 0;
    int n_gather_run = 0;
    pass_detail::walk_region(
        after.m, after.m.functions[after.fn].body, [&](OpId oi, RegionId) {
          const Op op = after.m.op(oi);
          if (op.kind == OpKind::For) ++n_for;
          if (op.kind == OpKind::Gather && (op.law & kGatherRun))
            ++n_gather_run;
        });
    // Pure non-heavy, non-throwing F64 elementwise ops inside a
    // single-TargetAdd stdlib density loop also skip 4096-lane strip-mining
    // so linear-predictor loops (e.g. radon_*) avoid tile Gather copies.
    expect_true("inline pure F64-Binary density loop skips strip-mining",
                n_for == 0 && n_gather_run == 0);

    Prog pure_before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId alpha = b.extract(th, {i32(b, 0)});
          const ValueId sigma =
              b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 1)}));
          const ValueId y = b.data(Type::vec(N), 0);
          const ValueId x = b.data(Type::vec(N), N);
          const ValueId mu = b.binary(BinaryOp::Add, alpha, x);
          const uint32_t s = b.add_site(nsite);
          b.for_loop(i32(b, 0), i32(b, N - 1), {},
                     [&](ValueId k, const std::vector<ValueId>&) {
                       const ValueId yk = b.extract(y, {k});
                       const ValueId mk = b.extract(mu, {k});
                       b.target_add(b.call_kernel(s, {yk, mk, sigma},
                                                  {Type::scalar()})[0]);
                       return std::vector<ValueId>{};
                     });
        },
        data);
    Prog pure_after = pure_before;
    pass_vectorize_for_interp(pure_after.m, pure_after.fn, nullptr,
                              /*block_loops=*/false);
    int pn_for = 0;
    int pn_gather_run = 0;
    pass_detail::walk_region(
        pure_after.m, pure_after.m.functions[pure_after.fn].body,
        [&](OpId oi, RegionId) {
          const Op op = pure_after.m.op(oi);
          if (op.kind == OpKind::For) ++pn_for;
          if (op.kind == OpKind::Gather && (op.law & kGatherRun))
            ++pn_gather_run;
        });
    expect_true("pure single-TargetAdd stdlib density skips strip-mining",
                pn_for == 0 && pn_gather_run == 0);
    KernelSite vnsite;
    expect_true(
        "bind vector OP_NORMAL_LPDF",
        bind_kernel_site(OP_NORMAL_LPDF, DensityMode{6, false, false}.byte(),
                         {N, N, 1}, 1, {}, nullptr, &vnsite));
    Prog pure_ref = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId alpha = b.extract(th, {i32(b, 0)});
          const ValueId sigma =
              b.unary(UnaryOp::Exp, b.extract(th, {i32(b, 1)}));
          const ValueId y = b.data(Type::vec(N), 0);
          const ValueId x = b.data(Type::vec(N), N);
          const ValueId mu = b.binary(BinaryOp::Add, alpha, x);
          const uint32_t s = b.add_site(vnsite);
          b.target_add(b.call_kernel(s, {y, mu, sigma}, {Type::scalar()})[0]);
        },
        data);
    check_parity("pure single-TargetAdd stdlib density", pure_ref, pure_after,
                 {{0.1, -0.2}, {-0.3, 0.3}});
  }

  // 4) In-place lane read-modify-write loop (mu[n] += r[J[n]]) vectorizes to
  // Gather + Add with no remaining For loop.
  {
    const int32_t N = 12, M = 4;
    std::vector<double> data((size_t)N);
    for (int32_t k = 0; k < N; ++k) data[(size_t)k] = (double)(k % M);
    Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(N + M));
          const ValueId mu0 = b.gather_run(th, i32(b, 0), N);
          const ValueId r = b.gather_run(th, i32(b, N), M);
          const uint32_t at = (uint32_t)b.module().pool.size();
          b.module().pool.insert(b.module().pool.end(), data.begin(),
                                 data.end());
          Type it = Type::vec(N, Elem::I32);
          it.flags = kData;
          const ValueId idx = b.emit1(OpKind::Const, 0, {}, it, at);
          const ValueId mu =
              b.for_loop(i32(b, 0), i32(b, N - 1), {mu0},
                         [&](ValueId k, const std::vector<ValueId>& st) {
                           const ValueId old_v = b.extract(st[0], {k});
                           const ValueId j = b.extract(idx, {k});
                           const ValueId rk = b.extract(r, {j});
                           return std::vector<ValueId>{b.insert(
                               st[0], {k}, b.binary(BinaryOp::Add, old_v, rk))};
                         })[0];
          b.target_add(b.reduce(ReduceOp::Sum, mu));
        },
        data);
    Prog after = before;
    pass_vectorize_for_interp(after.m, after.fn, nullptr, /*block_loops=*/true);
    int n_for = 0;
    pass_detail::walk_region(after.m, after.m.functions[after.fn].body,
                             [&](OpId oi, RegionId) {
                               if (after.m.op(oi).kind == OpKind::For) ++n_for;
                             });
    expect_true("in-place carried lane read-modify-write loop vectorized",
                n_for == 0);
    std::vector<double> pt1(N + M, 0.2), pt2(N + M, -0.3);
    for (int k = 0; k < N + M; ++k) {
      pt1[(size_t)k] += 0.1 * k;
      pt2[(size_t)k] -= 0.05 * k;
    }
    check_parity("in-place carried lane read-modify-write", before, after,
                 {pt1, pt2});
  }

  // 5) Multi-consumer producer loop containing a heavy transcendental op
  // (e.g. pow) must NOT be duplicated across check + density consumer loops.
  {
    const int32_t N = 16;
    std::vector<double> data((size_t)N);
    for (int32_t k = 0; k < N; ++k) data[(size_t)k] = 0.2 * (k + 1);
    Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(2));
          const ValueId a = b.extract(th, {i32(b, 0)});
          const ValueId lam =
              b.unary(UnaryOp::InvLogit, b.extract(th, {i32(b, 1)}));
          const ValueId x = b.data(Type::vec(N), 0);
          const ValueId z = b.constant_vec(std::vector<double>((size_t)N, 0.0));
          const ValueId mu = b.for_loop(
              i32(b, 1), i32(b, N), {z},
              [&](ValueId i, const std::vector<ValueId>& st) {
                const ValueId j = b.binary(BinaryOp::ISub, i, i32(b, 1));
                const ValueId xi = b.emit1(OpKind::Extract, 0, {x, j},
                                           Type::scalar(), 0, 0, 0);
                const ValueId p =
                    b.emit1(OpKind::Binary, (uint16_t)BinaryOp::Pow, {lam, xi},
                            Type::scalar(), 0, 0, 0);
                const ValueId v = b.binary(BinaryOp::Sub, a, p);
                return std::vector<ValueId>{b.emit1(
                    OpKind::Insert, 0, {st[0], j, v}, Type::vec(N), 0, 0, 0)};
              })[0];
          // Check loop (0..N-1) reading mu[k].
          b.for_loop(i32(b, 0), i32(b, N - 1), {},
                     [&](ValueId k, const std::vector<ValueId>&) {
                       const ValueId mk = b.extract(mu, {k});
                       b.if_else(
                           b.cmp(CmpOp::Ne, mk, mk),
                           [&] {
                             b.reject("nonfinite", {mk});
                             return std::vector<ValueId>{};
                           },
                           [&] { return std::vector<ValueId>{}; });
                       return std::vector<ValueId>{};
                     });
          // Density loop (0..N-1) reading mu[k].
          b.for_loop(i32(b, 0), i32(b, N - 1), {},
                     [&](ValueId k, const std::vector<ValueId>&) {
                       const ValueId mk = b.extract(mu, {k});
                       b.target_add(b.binary(BinaryOp::Mul, mk, mk));
                       return std::vector<ValueId>{};
                     });
        },
        data);
    Prog after = before;
    const int fused =
        pass_fuse_loops(after.m, after.fn, opt, kFuseProducerLoops);
    expect_true("heavy multi-consumer producer loop is not duplicated",
                fused == 0);
  }

  // 6) Producer loop containing checked math without kMayThrow (e.g.
  // TernaryOp::LogMix) must NOT be sunk into an untaken If arm; domain errors
  // must still fire even when the consumer loop is not executed.
  {
    const int32_t N = 4;
    Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(2));
      const ValueId p = b.extract(th, {i32(b, 0)});
      const ValueId cond =
          b.cmp(CmpOp::Gt, b.extract(th, {i32(b, 1)}), b.constant(100.0));
      const ValueId z = b.constant_vec(std::vector<double>((size_t)N, 0.0));
      const ValueId mu = b.for_loop(
          i32(b, 0), i32(b, N - 1), {z},
          [&](ValueId i, const std::vector<ValueId>& st) {
            const ValueId lm = b.emit1(
                OpKind::Ternary, (uint16_t)TernaryOp::LogMix,
                {p, b.constant(1.0), b.constant(2.0)}, Type::scalar(), 0, 0, 0);
            return std::vector<ValueId>{b.emit1(
                OpKind::Insert, 0, {st[0], i, lm}, Type::vec(N), 0, 0, 0)};
          })[0];
      b.if_else(
          cond,
          [&] {
            b.for_loop(i32(b, 0), i32(b, N - 1), {},
                       [&](ValueId k, const std::vector<ValueId>&) {
                         b.target_add(b.extract(mu, {k}));
                         return std::vector<ValueId>{};
                       });
            return std::vector<ValueId>{};
          },
          [&] { return std::vector<ValueId>{}; });
    });
    Prog after = before;
    const int fused =
        pass_fuse_loops(after.m, after.fn, opt, kFuseProducerLoops);
    expect_true("checked-math LogMix producer loop is not sunk into If arm",
                fused == 0);
    // Verify log_mix(-1, 1, 2) still throws even when cond is false.
    check_parity("LogMix producer inside untaken If preserves domain_error",
                 before, after, {{-1.0, 0.0}, {0.3, 200.0}});
  }
}

void test_recorder_indexed_equijoin_and_fp_exit() {
  // 1. Nested For(i=0..39) For(j=0..63) with Stan-style short-circuit &&,
  //    Cmp::Ne(x, 0) / Cast(I1 -> I32) wrappers, a `done` fixed-point early
  //    exit carry, a pass-through carry (so fp_if.n_out < body.carries), and
  //    duplicate keys (only the first match should execute).
  {
    constexpr int P = 40;
    constexpr int M = 64;
    std::vector<double> data;
    // filt[M]: 1 on even j, 0 on odd j.
    for (int j = 0; j < M; ++j) data.push_back((j % 2 == 0) ? 1.0 : 0.0);
    // key_in[M]: keys 0..19 appear at j=2*k AND duplicated at j=40+2*(k%12).
    for (int j = 0; j < M; ++j) {
      if (j < 40)
        data.push_back((double)(j / 2));
      else
        data.push_back((double)(((j - 40) / 2) % 12));
    }
    // key_out[P]: query keys 0..24 (some missing, some duplicated).
    for (int i = 0; i < P; ++i) data.push_back((double)(i % 25));
    // weights[M]: distinct per j so second duplicate would change result!
    for (int j = 0; j < M; ++j) data.push_back(0.25 + 0.03 * (double)j);

    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId filt = b.data(Type::vec(M, Elem::I32), 0);
          const ValueId kin = b.data(Type::vec(M, Elem::I32), M);
          const ValueId kout = b.data(Type::vec(P, Elem::I32), 2 * M);
          const ValueId w = b.data(Type::vec(M), 2 * M + P);
          const ValueId passthrough_init = b.constant(3.5);
          const auto outer = b.for_loop(
              i32(b, 0), i32(b, P - 1), {b.constant(0.0), passthrough_init},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                const auto inner = b.for_loop(
                    i32(b, 0), i32(b, M - 1), {oc[0], i32(b, 0), oc[1]},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      const ValueId not_done =
                          b.cmp(CmpOp::Eq, ic[1], i32(b, 0));
                      const auto fp_br = b.if_else(
                          not_done,
                          [&]() -> std::vector<ValueId> {
                            const ValueId fv = b.extract(filt, {j});
                            const ValueId f_ok =
                                b.cmp(CmpOp::Ne, fv, i32(b, 0));
                            // Short-circuit && lowered as If(f_ok) { Cast(Eq) }
                            // else { 0 }
                            const ValueId and_i32 = b.if_else(
                                f_ok,
                                [&]() -> std::vector<ValueId> {
                                  const ValueId ki = b.extract(kin, {j});
                                  const ValueId ko = b.extract(kout, {i});
                                  const ValueId eq = b.cmp(CmpOp::Eq, ki, ko);
                                  return {b.cast(CastOp::ToI32, eq)};
                                },
                                [&]() -> std::vector<ValueId> {
                                  return {i32(b, 0)};
                                })[0];
                            const ValueId cond =
                                b.cmp(CmpOp::Ne, and_i32, i32(b, 0));
                            return b.if_else(
                                cond,
                                [&]() -> std::vector<ValueId> {
                                  const ValueId ti = b.extract(th, {i});
                                  const ValueId wj = b.extract(w, {j});
                                  const ValueId term =
                                      mul(b, b.unary(UnaryOp::Exp, ti), wj);
                                  return {add(b, ic[0], term), i32(b, 1)};
                                },
                                [&]() -> std::vector<ValueId> {
                                  return {ic[0], ic[1]};
                                });
                          },
                          [&]() -> std::vector<ValueId> {
                            return {ic[0], ic[1]};
                          });
                      // Pass ic[2] through untouched so fp_if.n_out < carries!
                      return std::vector<ValueId>{fp_br[0], fp_br[1], ic[2]};
                    });
                return std::vector<ValueId>{inner[0], inner[2]};
              });
          b.target_add(add(b, outer[0], outer[1]));
        },
        data);

    Prog after = before;
    PassStats st;
    const int n =
        pass_loop_data_tables(after.m, after.fn, PassOptions{}, {}, &st);
    expect_true("indexed equijoin rewrote loop",
                n > 0 && st.recorded_loops == 1);
    // Unindexed 40 * 64 = 2,560 trips (~20k+ visits); indexed O(M + P) is far
    // smaller!
    expect_true("indexed equijoin visits O(M+P) (" +
                    std::to_string(st.record_visits) + ")",
                st.record_visits < 4000);
    std::vector<double> pt(P);
    for (int i = 0; i < P; ++i) pt[(size_t)i] = -0.3 + 0.02 * (double)i;
    check_parity("indexed equijoin + fp exit + dup keys", before, after, {pt},
                 0.0);
    check_parity("indexed equijoin native", before, after, {pt}, 0.0, true);
  }

  // 2. Float keys: NaN never matches NaN, -0.0 matches +0.0, +Inf matches +Inf
  //    and does NOT match -Inf.
  {
    constexpr int P = 6;
    constexpr int M = 24;
    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    const double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> data;
    // key_in[M] (F64): includes NaN, -0.0, +0.0, +Inf, -Inf, finite keys.
    for (int j = 0; j < M; ++j) data.push_back((double)(j + 10));
    data[2] = kNaN;
    data[5] = -0.0;
    data[9] = kInf;
    data[13] = -kInf;
    data[17] = 0.0;
    // key_out[P]: {NaN, +0.0, -0.0, +Inf, -Inf, 14.0}
    data.push_back(kNaN);
    data.push_back(0.0);
    data.push_back(-0.0);
    data.push_back(kInf);
    data.push_back(-kInf);
    data.push_back(14.0);
    // weights[M]
    for (int j = 0; j < M; ++j) data.push_back(1.0 + 0.1 * (double)j);

    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId kin = b.data(Type::vec(M), 0);
          const ValueId kout = b.data(Type::vec(P), M);
          const ValueId w = b.data(Type::vec(M), M + P);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, P - 1), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                return b.for_loop(
                    i32(b, 0), i32(b, M - 1), {oc[0]},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      const ValueId ki = b.extract(kin, {j});
                      const ValueId ko = b.extract(kout, {i});
                      const ValueId eq = b.cmp(CmpOp::Eq, ki, ko);
                      return b.if_else(
                          eq,
                          [&]() -> std::vector<ValueId> {
                            const ValueId ti = b.extract(th, {i});
                            const ValueId wj = b.extract(w, {j});
                            return {add(b, ic[0],
                                        mul(b, b.unary(UnaryOp::Exp, ti), wj))};
                          },
                          [&]() -> std::vector<ValueId> { return {ic[0]}; });
                    });
              })[0];
          b.target_add(sum);
        },
        data);

    Prog after = before;
    const int n = pass_loop_data_tables(after.m, after.fn, PassOptions{});
    expect_true("float key equijoin rewrote loop", n > 0);
    check_parity("float keys NaN/-0/+0/+Inf/-Inf", before, after,
                 {{0.1, -0.2, 0.3, -0.4, 0.5, -0.6}}, 0.0);
  }
}

void test_recorder_indexed_adversarial_carries_and_while() {
  // 1. Changed inner carry `s = s + 1` in guard (initialized from const 0)
  //    MUST be rejected from indexing (no stale index).
  {
    constexpr int P = 8;
    constexpr int M = 24;
    std::vector<double> data;
    for (int i = 0; i < P; ++i) data.push_back((double)(i * 3 + 1));
    for (int j = 0; j < M; ++j) data.push_back(0.5 + 0.05 * (double)j);
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId kout = b.data(Type::vec(P, Elem::I32), 0);
          const ValueId w = b.data(Type::vec(M), P);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, P - 1), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                const auto inner = b.for_loop(
                    i32(b, 0), i32(b, M - 1), {oc[0], i32(b, 0)},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      const ValueId s_next =
                          b.binary(BinaryOp::IAdd, ic[1], i32(b, 1));
                      const ValueId ko = b.extract(kout, {i});
                      const ValueId eq = b.cmp(CmpOp::Eq, s_next, ko);
                      const ValueId acc = b.if_else(
                          eq,
                          [&]() -> std::vector<ValueId> {
                            return {add(
                                b, ic[0],
                                mul(b,
                                    b.unary(UnaryOp::Exp, b.extract(th, {i})),
                                    b.extract(w, {j})))};
                          },
                          [&]() -> std::vector<ValueId> { return {ic[0]}; })[0];
                      return std::vector<ValueId>{acc, s_next};
                    });
                return std::vector<ValueId>{inner[0]};
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    pass_loop_data_tables(after.m, after.fn, PassOptions{});
    std::vector<double> pt(P, 0.2);
    for (int i = 0; i < P; ++i) pt[(size_t)i] = 0.1 * (i + 1);
    check_parity("changed inner carry in guard stays exact", before, after,
                 {pt}, 0.0);
  }

  // 2. While loop wrapping nested For(i) For(j) (verify structural IV/carry
  //    analysis handles arbitrary While+For nesting without depth confusion).
  {
    constexpr int P = 6;
    constexpr int M = 24;
    std::vector<double> data;
    for (int j = 0; j < M; ++j) data.push_back((double)(j % 8));
    for (int i = 0; i < P; ++i) data.push_back((double)(i + 1));
    for (int j = 0; j < M; ++j) data.push_back(0.2 + 0.03 * (double)j);
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId kin = b.data(Type::vec(M, Elem::I32), 0);
          const ValueId kout = b.data(Type::vec(P, Elem::I32), M);
          const ValueId w = b.data(Type::vec(M), M + P);
          const auto wout = b.while_loop(
              {i32(b, 0), b.constant(0.0)},
              [&](const std::vector<ValueId>& st) {
                return std::make_pair(b.cmp(CmpOp::Lt, st[0], i32(b, 2)), st);
              },
              [&](const std::vector<ValueId>& st) {
                const ValueId acc = b.for_loop(
                    i32(b, 0), i32(b, P - 1), {st[1]},
                    [&](ValueId i, const std::vector<ValueId>& oc) {
                      return b.for_loop(
                          i32(b, 0), i32(b, M - 1), {oc[0]},
                          [&](ValueId j, const std::vector<ValueId>& ic) {
                            const ValueId ki = b.extract(kin, {j});
                            const ValueId ko = b.binary(
                                BinaryOp::IAdd, b.extract(kout, {i}), st[0]);
                            const ValueId eq = b.cmp(CmpOp::Eq, ki, ko);
                            return b.if_else(
                                eq,
                                [&]() -> std::vector<ValueId> {
                                  return {add(b, ic[0],
                                              mul(b,
                                                  b.unary(UnaryOp::Exp,
                                                          b.extract(th, {i})),
                                                  b.extract(w, {j})))};
                                },
                                [&]() -> std::vector<ValueId> {
                                  return {ic[0]};
                                });
                          });
                    })[0];
                return std::vector<ValueId>{
                    b.binary(BinaryOp::IAdd, st[0], i32(b, 1)), acc};
              });
          b.target_add(wout[1]);
        },
        data);
    Prog after = before;
    pass_loop_data_tables(after.m, after.fn, PassOptions{});
    check_parity("While wrapping nested indexed For", before, after,
                 {{0.1, -0.2, 0.3, -0.4, 0.5, -0.6}}, 0.0);
  }

  // 3. Cache invalidation across changing inner bounds [lo, hi] AND changing
  //    enclosing scalar filter parameter `when` within the same epoch.
  {
    constexpr int P = 8;
    constexpr int M = 32;
    std::vector<double> data;
    for (int j = 0; j < M; ++j) data.push_back((double)(j % 2));  // tag
    for (int j = 0; j < M; ++j) data.push_back((double)(j / 2));  // kin
    for (int i = 0; i < P; ++i) data.push_back((double)(i + 6));  // kout
    for (int i = 0; i < P; ++i)
      data.push_back((double)(18 + (i % 4) * 4));                 // hi[i]
    for (int i = 0; i < P; ++i) data.push_back((double)(i % 2));  // when[i]
    for (int j = 0; j < M; ++j) data.push_back(0.1 + 0.07 * (double)j);  // w
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId tag = b.data(Type::vec(M, Elem::I32), 0);
          const ValueId kin = b.data(Type::vec(M, Elem::I32), M);
          const ValueId kout = b.data(Type::vec(P, Elem::I32), 2 * M);
          const ValueId his = b.data(Type::vec(P, Elem::I32), 2 * M + P);
          const ValueId whens = b.data(Type::vec(P, Elem::I32), 2 * M + 2 * P);
          const ValueId w = b.data(Type::vec(M), 2 * M + 3 * P);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, P - 1), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                const ValueId hi = b.extract(his, {i});
                const ValueId wh = b.extract(whens, {i});
                return b.for_loop(
                    i32(b, 0), hi, {oc[0]},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      const ValueId f_ok =
                          b.cmp(CmpOp::Eq, b.extract(tag, {j}), wh);
                      const ValueId and_i32 = b.if_else(
                          f_ok,
                          [&]() -> std::vector<ValueId> {
                            const ValueId eq =
                                b.cmp(CmpOp::Eq, b.extract(kin, {j}),
                                      b.extract(kout, {i}));
                            return {b.cast(CastOp::ToI32, eq)};
                          },
                          [&]() -> std::vector<ValueId> {
                            return {i32(b, 0)};
                          })[0];
                      return b.if_else(
                          b.cmp(CmpOp::Ne, and_i32, i32(b, 0)),
                          [&]() -> std::vector<ValueId> {
                            return {add(
                                b, ic[0],
                                mul(b,
                                    b.unary(UnaryOp::Exp, b.extract(th, {i})),
                                    b.extract(w, {j})))};
                          },
                          [&]() -> std::vector<ValueId> { return {ic[0]}; });
                    });
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    PassStats st;
    const int n =
        pass_loop_data_tables(after.m, after.fn, PassOptions{}, {}, &st);
    expect_true("changing bounds+when indexed loop rewrote",
                n > 0 && st.recorded_loops == 1);
    expect_true("changing bounds+when indexed visits bounded (" +
                    std::to_string(st.record_visits) + ")",
                st.record_visits < 4000);
    std::vector<double> pt(P);
    for (int i = 0; i < P; ++i) pt[(size_t)i] = -0.4 + 0.11 * (double)i;
    check_parity("changing bounds and scalar ext cache keys", before, after,
                 {pt}, 0.0);
  }

  // 4. Mutable non-scalar container defined inside outer loop (stamp_ == epoch,
  //    len > 1) used in inner filter MUST NOT reuse a stale index.
  {
    constexpr int P = 4;
    constexpr int M = 20;
    std::vector<double> data;
    for (int j = 0; j < M; ++j) data.push_back((double)(j % 4));
    for (int i = 0; i < P; ++i) data.push_back((double)i);
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId kin = b.data(Type::vec(M, Elem::I32), 0);
          const ValueId kout = b.data(Type::vec(P, Elem::I32), M);
          const ValueId init_filt = b.constant_vec(std::vector<double>(M, 0.0));
          const auto outer = b.for_loop(
              i32(b, 0), i32(b, P - 1), {b.constant(0.0), init_filt},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                // Mutate a non-scalar container each outer trip!
                const ValueId filt_i =
                    b.emit1(OpKind::Insert, 0, {oc[1], i, b.constant(1.0)},
                            Type::vec(M), 0, 0, 0);
                const ValueId acc = b.for_loop(
                    i32(b, 0), i32(b, M - 1), {oc[0]},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      const ValueId fv = b.extract(filt_i, {j});
                      const ValueId f_ok =
                          b.cmp(CmpOp::Gt, fv, b.constant(0.5));
                      const ValueId and_i32 = b.if_else(
                          f_ok,
                          [&]() -> std::vector<ValueId> {
                            return {b.cast(CastOp::ToI32,
                                           b.cmp(CmpOp::Eq, b.extract(kin, {j}),
                                                 b.extract(kout, {i})))};
                          },
                          [&]() -> std::vector<ValueId> {
                            return {i32(b, 0)};
                          })[0];
                      return b.if_else(
                          b.cmp(CmpOp::Ne, and_i32, i32(b, 0)),
                          [&]() -> std::vector<ValueId> {
                            return {
                                add(b, ic[0],
                                    b.unary(UnaryOp::Exp, b.extract(th, {i})))};
                          },
                          [&]() -> std::vector<ValueId> { return {ic[0]}; });
                    })[0];
                return std::vector<ValueId>{acc, filt_i};
              });
          b.target_add(outer[0]);
        },
        data);
    Prog after = before;
    pass_loop_data_tables(after.m, after.fn, PassOptions{});
    check_parity("mutable non-scalar outer container not stale-cached", before,
                 after, {{0.1, -0.2, 0.3, -0.4}}, 0.0);
  }
}

void test_recorder_indexed_guarded_oob_throws() {
  constexpr int P = 4;
  constexpr int M = 24;
  const std::vector<double> pt = {0.1, 0.2, 0.3, 0.4};

  // Case A: OOB CheckIndex in F on a non-matching trip MUST still throw.
  {
    std::vector<double> data;
    for (int j = 0; j < M; ++j) data.push_back((double)(j == 20 ? 99 : 1));
    for (int j = 0; j < M; ++j) data.push_back((double)j);
    for (int i = 0; i < P; ++i) data.push_back(1000.0);  // matches nothing
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId idx = b.data(Type::vec(M, Elem::I32), 0);
          const ValueId kin = b.data(Type::vec(M, Elem::I32), M);
          const ValueId kout = b.data(Type::vec(P, Elem::I32), 2 * M);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, P - 1), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                return b.for_loop(
                    i32(b, 0), i32(b, M - 1), {oc[0]},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      const ValueId chk = b.check_index(b.extract(idx, {j}), M);
                      const ValueId f_ok = b.cmp(CmpOp::Gt, chk, i32(b, 0));
                      const ValueId and_i32 = b.if_else(
                          f_ok,
                          [&]() -> std::vector<ValueId> {
                            return {b.cast(CastOp::ToI32,
                                           b.cmp(CmpOp::Eq, b.extract(kin, {j}),
                                                 b.extract(kout, {i})))};
                          },
                          [&]() -> std::vector<ValueId> {
                            return {i32(b, 0)};
                          })[0];
                      return b.if_else(
                          b.cmp(CmpOp::Ne, and_i32, i32(b, 0)),
                          [&]() -> std::vector<ValueId> {
                            return {
                                add(b, ic[0],
                                    b.unary(UnaryOp::Exp, b.extract(th, {i})))};
                          },
                          [&]() -> std::vector<ValueId> { return {ic[0]}; });
                    });
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    pass_loop_data_tables(after.m, after.fn, PassOptions{});
    check_parity("OOB CheckIndex in F preserves throw", before, after, {pt});
  }

  // Case B: OOB CheckIndex in k_in ONLY when F(j)==false (short-circuited)
  //         MUST NOT throw and MUST still optimize cleanly.
  {
    std::vector<double> data;
    for (int j = 0; j < M; ++j) data.push_back((j == 5) ? 0.0 : 1.0);  // valid
    for (int j = 0; j < M; ++j)
      data.push_back((j == 5) ? 99.0 : (double)(j + 1));
    for (int j = 0; j < M; ++j) data.push_back((double)(j % 6));  // arr
    for (int i = 0; i < P; ++i) data.push_back((double)(i + 1));  // kout
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId valid = b.data(Type::vec(M, Elem::I32), 0);
          const ValueId idx = b.data(Type::vec(M, Elem::I32), M);
          const ValueId arr = b.data(Type::vec(M, Elem::I32), 2 * M);
          const ValueId kout = b.data(Type::vec(P, Elem::I32), 3 * M);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, P - 1), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                return b.for_loop(
                    i32(b, 0), i32(b, M - 1), {oc[0]},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      const ValueId f_ok =
                          b.cmp(CmpOp::Ne, b.extract(valid, {j}), i32(b, 0));
                      const ValueId and_i32 = b.if_else(
                          f_ok,
                          [&]() -> std::vector<ValueId> {
                            const ValueId c =
                                b.check_index(b.extract(idx, {j}), M);
                            const ValueId c0 =
                                b.binary(BinaryOp::ISub, c, i32(b, 1));
                            return {
                                b.cast(CastOp::ToI32,
                                       b.cmp(CmpOp::Eq, b.extract(arr, {c0}),
                                             b.extract(kout, {i})))};
                          },
                          [&]() -> std::vector<ValueId> {
                            return {i32(b, 0)};
                          })[0];
                      return b.if_else(
                          b.cmp(CmpOp::Ne, and_i32, i32(b, 0)),
                          [&]() -> std::vector<ValueId> {
                            return {
                                add(b, ic[0],
                                    b.unary(UnaryOp::Exp, b.extract(th, {i})))};
                          },
                          [&]() -> std::vector<ValueId> { return {ic[0]}; });
                    });
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    const int n = pass_loop_data_tables(after.m, after.fn, PassOptions{});
    expect_true("short-circuited OOB in k_in does not block indexing", n > 0);
    check_parity("short-circuited OOB in k_in does not throw", before, after,
                 {pt}, 0.0);
  }

  // Case C: OOB CheckIndex in k_out when F passes on >= 1 trip (even though
  //         no key matches) MUST still throw!
  // Case D: OOB CheckIndex in k_out when F is false on ALL trips MUST NOT
  // throw!
  for (bool any_valid : {true, false}) {
    std::vector<double> data;
    for (int j = 0; j < M; ++j)
      data.push_back((any_valid && j == 10) ? 1.0 : 0.0);   // valid
    for (int j = 0; j < M; ++j) data.push_back((double)j);  // kin
    for (int i = 0; i < P; ++i)
      data.push_back((i == 2) ? 99.0 : 1.0);            // bad_idx[2] = 99
    for (int i = 0; i < P; ++i) data.push_back(500.0);  // outer_arr (no match)
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId valid = b.data(Type::vec(M, Elem::I32), 0);
          const ValueId kin = b.data(Type::vec(M, Elem::I32), M);
          const ValueId bidx = b.data(Type::vec(P, Elem::I32), 2 * M);
          const ValueId oarr = b.data(Type::vec(P, Elem::I32), 2 * M + P);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, P - 1), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                return b.for_loop(
                    i32(b, 0), i32(b, M - 1), {oc[0]},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      const ValueId f_ok =
                          b.cmp(CmpOp::Ne, b.extract(valid, {j}), i32(b, 0));
                      const ValueId and_i32 = b.if_else(
                          f_ok,
                          [&]() -> std::vector<ValueId> {
                            const ValueId c =
                                b.check_index(b.extract(bidx, {i}), P);
                            const ValueId c0 =
                                b.binary(BinaryOp::ISub, c, i32(b, 1));
                            return {b.cast(CastOp::ToI32,
                                           b.cmp(CmpOp::Eq, b.extract(kin, {j}),
                                                 b.extract(oarr, {c0})))};
                          },
                          [&]() -> std::vector<ValueId> {
                            return {i32(b, 0)};
                          })[0];
                      return b.if_else(
                          b.cmp(CmpOp::Ne, and_i32, i32(b, 0)),
                          [&]() -> std::vector<ValueId> {
                            return {
                                add(b, ic[0],
                                    b.unary(UnaryOp::Exp, b.extract(th, {i})))};
                          },
                          [&]() -> std::vector<ValueId> { return {ic[0]}; });
                    });
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    pass_loop_data_tables(after.m, after.fn, PassOptions{});
    check_parity(any_valid ? "OOB in k_out with passing F preserves throw"
                           : "OOB in k_out with all-false F never throws",
                 before, after, {pt}, 0.0);
  }

  // Case E: Hidden failing CheckIndex on `indices[j]` inside a nested
  //         `If(external_true)` right before the equijoin MUST NOT be placed
  //         into `out_ops` (must still throw on the failing trip `j`!).
  {
    std::vector<double> data;
    for (int j = 0; j < M; ++j)
      data.push_back((j == 19) ? 99.0 : 1.0);               // indices[19] = OOB
    for (int j = 0; j < M; ++j) data.push_back((double)j);  // kin
    for (int i = 0; i < P; ++i) data.push_back(500.0);      // kout (no match)
    data.push_back(1.0);                                    // ext_flag = 1
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId idxs = b.data(Type::vec(M, Elem::I32), 0);
          const ValueId kin = b.data(Type::vec(M, Elem::I32), M);
          const ValueId kout = b.data(Type::vec(P, Elem::I32), 2 * M);
          const ValueId ext_flag = b.data(Type::scalar(Elem::I32), 2 * M + P);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, P - 1), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                return b.for_loop(
                    i32(b, 0), i32(b, M - 1), {oc[0]},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      // Nested If with external condition and unused-result
                      // CheckIndex reading inner IV `j`.
                      b.if_else(
                          b.cmp(CmpOp::Ne, ext_flag, i32(b, 0)),
                          [&]() -> std::vector<ValueId> {
                            (void)b.check_index(b.extract(idxs, {j}), M);
                            return {};
                          },
                          [&]() -> std::vector<ValueId> { return {}; });
                      const ValueId eq = b.cmp(CmpOp::Eq, b.extract(kin, {j}),
                                               b.extract(kout, {i}));
                      return b.if_else(
                          eq,
                          [&]() -> std::vector<ValueId> {
                            return {
                                add(b, ic[0],
                                    b.unary(UnaryOp::Exp, b.extract(th, {i})))};
                          },
                          [&]() -> std::vector<ValueId> { return {ic[0]}; });
                    });
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    pass_loop_data_tables(after.m, after.fn, PassOptions{});
    expect_true("hidden CheckIndex(indices[j]) in nested If actually throws",
                evaluate(*compile(before), pt).threw);
    check_parity("hidden CheckIndex(indices[j]) in nested If preserves throw",
                 before, after, {pt});
  }

  // Case F: Hidden changed-carry read inside a zero-output nested If in a join
  //         stage MUST be rejected from indexing:
  //         - the join condition Cmp::Eq(kin[j], kout[i]) is carry-independent,
  //         - the changed carry ic[1] is updated ONLY inside the taken payload,
  //         - the nested If has 0 outputs and a carry-independent condition
  //           (ext_flag != 0), hiding an unused-result CheckIndex(ic[1]+1, 1).
  //         Match at j == 2 increments ic[1] from 0 to 1; non-matching j == 3
  //         then throws CheckIndex(2, 1). Skipping j == 3 via a buggy index
  //         would swallow the throw.
  {
    std::vector<double> data;
    for (int j = 0; j < M; ++j) data.push_back(j == 2 ? 1.0 : 99.0);
    for (int i = 0; i < P; ++i) data.push_back((double)(i + 1));
    data.push_back(1.0);
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(P));
          const ValueId kin = b.data(Type::vec(M, Elem::I32), 0);
          const ValueId kout = b.data(Type::vec(P, Elem::I32), M);
          const ValueId ext_flag = b.data(Type::scalar(Elem::I32), M + P);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, P - 1), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& oc) {
                const auto inner = b.for_loop(
                    i32(b, 0), i32(b, M - 1), {oc[0], i32(b, 0)},
                    [&](ValueId j, const std::vector<ValueId>& ic) {
                      (void)b.if_else(
                          b.cmp(CmpOp::Ne, ext_flag, i32(b, 0)),
                          [&]() -> std::vector<ValueId> {
                            (void)b.check_index(
                                b.binary(BinaryOp::IAdd, ic[1], i32(b, 1)), 1);
                            return {};
                          },
                          [&]() -> std::vector<ValueId> { return {}; });
                      const ValueId eq = b.cmp(CmpOp::Eq, b.extract(kin, {j}),
                                               b.extract(kout, {i}));
                      const auto taken = b.if_else(
                          eq,
                          [&]() -> std::vector<ValueId> {
                            return {
                                add(b, ic[0],
                                    b.unary(UnaryOp::Exp, b.extract(th, {i}))),
                                b.binary(BinaryOp::IAdd, ic[1], i32(b, 1))};
                          },
                          [&]() -> std::vector<ValueId> {
                            return {ic[0], ic[1]};
                          });
                      return std::vector<ValueId>{taken[0], taken[1]};
                    });
                return std::vector<ValueId>{inner[0]};
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    pass_loop_data_tables(after.m, after.fn, PassOptions{});
    expect_true("hidden carry read in zero-out nested If actually throws",
                evaluate(*compile(before), pt).threw);
    check_parity("hidden carry read in zero-out nested If preserves throw",
                 before, after, {pt});
  }
}

void test_recorder_residual_if_constant_join_and_while() {
  // 1. Constant-join residual_if with nested pure-data While loop (both scalar
  //    and container outputs): eliminates BOTH the If and the While!
  {
    std::vector<double> data = {1.0, 2.0, 3.0, 4.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(4));
          const ValueId d = b.data(Type::vec(4), 0);
          const ValueId c_vec = b.constant_vec({2.0, 3.0});
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, 3), {b.constant(0.0)},
              [&](ValueId i, const std::vector<ValueId>& cur) {
                const ValueId ti = b.extract(th, {i});
                const ValueId pcond = b.cmp(CmpOp::Gt, ti, b.constant(0.0));
                const auto br = b.if_else(
                    pcond,
                    [&]() -> std::vector<ValueId> {
                      return {i32(b, 1), c_vec};
                    },
                    [&]() -> std::vector<ValueId> {
                      // Pure data While loop that always converges to 1.
                      const auto w = b.while_loop(
                          {i32(b, 0), i32(b, 0)},
                          [&](const std::vector<ValueId>& s) {
                            return std::make_pair(
                                b.cmp(CmpOp::Lt, s[0], i32(b, 3)), s);
                          },
                          [&](const std::vector<ValueId>& s) {
                            return std::vector<ValueId>{
                                b.binary(BinaryOp::IAdd, s[0], i32(b, 1)),
                                i32(b, 1)};
                          });
                      return {w[1], c_vec};
                    });
                const ValueId di = b.extract(d, {i});
                const ValueId v0 = b.extract(br[1], {i32(b, 0)});
                const ValueId k0 = b.cast(CastOp::ToF64, br[0]);
                const ValueId term = mul(b, b.unary(UnaryOp::Exp, ti),
                                         add(b, add(b, di, v0), k0));
                return std::vector<ValueId>{add(b, cur[0], term)};
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    const int n = pass_loop_data_tables(after.m, after.fn, PassOptions{});
    expect_true("constant-join residual_if rewrote", n > 0);
    expect_count("constant-join eliminated While", count(after, OpKind::While),
                 0);
    expect_count("constant-join eliminated If", count(after, OpKind::If), 0);
    check_parity("constant-join residual_if scalar+vec", before, after,
                 {{-0.5, 0.5, -0.2, 0.8}, {0.3, -0.3, 0.4, -0.4}}, 0.0);
  }

  // 2. Differing pure-constant arms with nested While loop: eliminates While!
  {
    const Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(4));
      const ValueId sum = b.for_loop(
          i32(b, 0), i32(b, 3), {b.constant(0.0)},
          [&](ValueId i, const std::vector<ValueId>& cur) {
            const ValueId ti = b.extract(th, {i});
            const ValueId pcond = b.cmp(CmpOp::Gt, ti, b.constant(0.0));
            const ValueId k = b.if_else(
                pcond,
                [&]() -> std::vector<ValueId> { return {b.constant(2.0)}; },
                [&]() -> std::vector<ValueId> {
                  const auto w = b.while_loop(
                      {i32(b, 0), b.constant(0.0)},
                      [&](const std::vector<ValueId>& s) {
                        return std::make_pair(b.cmp(CmpOp::Lt, s[0], i32(b, 3)),
                                              s);
                      },
                      [&](const std::vector<ValueId>& s) {
                        return std::vector<ValueId>{
                            b.binary(BinaryOp::IAdd, s[0], i32(b, 1)),
                            add(b, s[1], b.constant(1.5))};
                      });
                  return {w[1]};
                })[0];
            return std::vector<ValueId>{
                add(b, cur[0], mul(b, b.unary(UnaryOp::Exp, ti), k))};
          })[0];
      b.target_add(sum);
    });
    Prog after = before;
    const int n = pass_loop_data_tables(after.m, after.fn, PassOptions{});
    expect_true("differing pure-const residual_if rewrote", n > 0);
    expect_count("differing pure-const eliminated While",
                 count(after, OpKind::While), 0);
    check_parity("differing pure-const residual_if", before, after,
                 {{-0.5, 0.5, -0.2, 0.8}, {0.3, -0.3, 0.4, -0.4}}, 0.0);
  }

  // 3. Throwing unselected arm MUST NOT throw at prep or when untaken, and
  //    MUST still throw when taken!
  {
    const Prog before = build([&](Builder& b) {
      const ValueId th = b.param(Type::vec(2));
      const ValueId sum = b.for_loop(
          i32(b, 0), i32(b, 1), {b.constant(0.0)},
          [&](ValueId i, const std::vector<ValueId>& cur) {
            const ValueId ti = b.extract(th, {i});
            const ValueId pcond = b.cmp(CmpOp::Gt, ti, b.constant(0.0));
            const ValueId k = b.if_else(
                pcond,
                [&]() -> std::vector<ValueId> { return {b.constant(1.0)}; },
                [&]() -> std::vector<ValueId> {
                  (void)b.check_index(i32(b, 99), 5);
                  return {b.constant(1.0)};
                })[0];
            return std::vector<ValueId>{
                add(b, cur[0], mul(b, b.unary(UnaryOp::Exp, ti), k))};
          })[0];
      b.target_add(sum);
    });
    Prog after = before;
    pass_loop_data_tables(after.m, after.fn, PassOptions{});
    // Both non-throwing (all > 0) and throwing (<= 0) points must match!
    check_parity("throwing unselected arm in residual_if", before, after,
                 {{0.5, 0.8}, {-0.5, 0.8}}, 0.0);
  }
}

void test_prep_prune_carried_and_dce() {
  // While loop carrying an unread gradient value with dead body ops reading
  // the pruned region arg (inside both Binary and nested If).
  const Prog before = build([&](Builder& b) {
    const ValueId x = b.param(Type::scalar());
    const auto w = b.while_loop(
        {i32(b, 0), b.constant(0.0), x},
        [&](const std::vector<ValueId>& s) {
          return std::make_pair(b.cmp(CmpOp::Lt, s[0], i32(b, 4)), s);
        },
        [&](const std::vector<ValueId>& s) {
          // Dead body op + dead If result referencing unread carry s[2]!
          const ValueId dead_calc = add(b, s[2], b.constant(1.0));
          const ValueId dead_if = b.if_else(
              b.cmp(CmpOp::Gt, s[0], i32(b, 1)),
              [&]() -> std::vector<ValueId> { return {dead_calc}; },
              [&]() -> std::vector<ValueId> { return {s[2]}; })[0];
          return std::vector<ValueId>{b.binary(BinaryOp::IAdd, s[0], i32(b, 1)),
                                      add(b, s[1], b.constant(2.5)), dead_if};
        });
    b.target_add(add(b, w[1], mul(b, x, x)));
  });
  Prog after = before;
  pass_detail::AnalysisCache C(after.m, after.fn);
  const int changed = pass_detail::prune_carried_and_dce(after.m, after.fn, C);
  expect_true("prune_carried_and_dce pruned unread carry + dead ops",
              changed > 0);
  assert_function_valid(after.m, FuncId{after.fn}, IrStage::High,
                        "test_prep_prune_carried_and_dce");
  check_parity("prune_carried_and_dce parity", before, after, {{0.7}, {-1.3}},
               0.0);

  // >4-deep (6-stage) sequential loop-carry dependency chain: each round
  // prunes the tail loop's unused carry, exposing the previous loop's carry as
  // dead. A 4-round cap would leave stages 0..1 unpruned; fixed-point loop
  // prunes all 6 stages cleanly.
  {
    const Prog chain_before = build([&](Builder& b) {
      const ValueId x = b.param(Type::scalar());
      ValueId live_v = b.constant(0.0);
      ValueId dead_v = x;
      for (int stage = 0; stage < 6; ++stage) {
        const auto out =
            b.for_loop(i32(b, 0), i32(b, 1), {live_v, dead_v},
                       [&](ValueId, const std::vector<ValueId>& c) {
                         return std::vector<ValueId>{
                             add(b, c[0], x), add(b, c[1], b.constant(1.0))};
                       });
        live_v = out[0];
        dead_v = out[1];
      }
      b.target_add(live_v);
    });
    Prog chain_after = chain_before;
    pass_detail::AnalysisCache Cc(chain_after.m, chain_after.fn);
    const int n_pruned =
        pass_detail::prune_carried_and_dce(chain_after.m, chain_after.fn, Cc);
    expect_true("6-stage dead carry chain pruned completely", n_pruned >= 6);
    assert_function_valid(chain_after.m, FuncId{chain_after.fn}, IrStage::High,
                          "test_prep_prune_carried_6stage");
    int two_out_fors = 0;
    pass_detail::walk_region(chain_after.m,
                             chain_after.m.functions[chain_after.fn].body,
                             [&](OpId oi, RegionId) {
                               const Op op = chain_after.m.op(oi);
                               if (op.kind == OpKind::For && op.n_out > 1)
                                 ++two_out_fors;
                             });
    expect_count("all 6 sequential For loops pruned to 1 carry", two_out_fors,
                 0);
    check_parity("6-stage prune_carried_and_dce parity", chain_before,
                 chain_after, {{0.4}, {-0.9}}, 0.0);
  }
}

void test_hoist_streaming_uniform_and_transactional() {
  // 1. T = 5,000, L = 20 (T * L = 100,000 > 65,536): uniform 20-elem array
  //    across both a leaf op AND a walk_if merge folds in O(L) memory!
  {
    constexpr int T = 5000;
    constexpr int L = 20;
    std::vector<double> data;
    for (int t = 0; t < T; ++t) data.push_back((double)(t % 2));
    for (int k = 0; k < L; ++k) data.push_back(1.0 + 0.25 * (double)k);
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(L));
          const ValueId flags = b.data(Type::vec(T, Elem::I32), 0);
          const ValueId base = b.data(Type::vec(L), T);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, T - 1), {b.constant(0.0)},
              [&](ValueId t, const std::vector<ValueId>& cur) {
                const ValueId fl = b.extract(flags, {t});
                const ValueId is_even = b.cmp(CmpOp::Eq, fl, i32(b, 0));
                // Both arms produce the exact same uniform 20-elem vector!
                const ValueId merged = b.if_else(
                    is_even,
                    [&]() -> std::vector<ValueId> {
                      return {b.binary(
                          BinaryOp::Add, base,
                          b.constant_vec(std::vector<double>(L, 0.5)))};
                    },
                    [&]() -> std::vector<ValueId> {
                      const ValueId z =
                          b.cast(CastOp::ToF64,
                                 b.binary(BinaryOp::ISub, fl, i32(b, 1)));
                      return {b.binary(
                          BinaryOp::Add, base,
                          b.binary(BinaryOp::Add,
                                   b.constant_vec(std::vector<double>(L, 0.5)),
                                   b.broadcast(z, Type::vec(L))))};
                    })[0];
                const ValueId v0 = b.extract(merged, {i32(b, 0)});
                const ValueId t0 = b.extract(th, {i32(b, 0)});
                return std::vector<ValueId>{add(b, cur[0], mul(b, t0, v0))};
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    pass_detail::PrepEvalBudget budget;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.hoist_and_spec = true;
    const auto res = pass_detail::run_staged_loop_partial_eval(
        after.m, after.fn, PassOptions{}, sopt, &budget);
    expect_true("streaming T=5000 L=20 uniform walk_if folded",
                res.hoist_and_spec_rewrites > 0);
    expect_count("streaming T=5000 L=20 If eliminated",
                 count(after, OpKind::If), 0);
    std::vector<double> pt(L, 0.1);
    check_parity("streaming T=5000 L=20 uniform parity", before, after, {pt},
                 1e-11);
  }

  // 2. Late non-uniformity at t = T-1 when T*L > 65,536: MUST NOT fold and
  //    MUST NOT publish a partial entry!
  {
    constexpr int T = 5000;
    constexpr int L = 20;
    std::vector<double> data(T, 1.0);
    data[T - 1] = 2.0;  // late mismatch on final trip!
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId arr = b.data(Type::vec(T), 0);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, T - 1), {b.constant(0.0)},
              [&](ValueId t, const std::vector<ValueId>& cur) {
                const ValueId x = b.extract(arr, {t});
                const ValueId v = b.broadcast(x, Type::vec(L));
                const ValueId e = b.extract(v, {i32(b, 0)});
                return std::vector<ValueId>{add(b, cur[0], mul(b, th, e))};
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    pass_detail::PrepEvalBudget budget;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.hoist_and_spec = true;
    pass_detail::run_staged_loop_partial_eval(after.m, after.fn, PassOptions{},
                                              sopt, &budget);
    check_parity("streaming late non-uniformity preserves final trip", before,
                 after, {{0.3}}, 1e-11);
  }

  // 3. Late evaluation failure (CheckIndex throws on t = T-1): transactional
  //    (publishes nothing, preserves throw!).
  {
    constexpr int T = 64;
    std::vector<double> data(T, 1.0);
    data[T - 1] = 999.0;
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId idx = b.data(Type::vec(T, Elem::I32), 0);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, T - 1), {b.constant(0.0)},
              [&](ValueId t, const std::vector<ValueId>& cur) {
                const ValueId c = b.check_index(b.extract(idx, {t}), 10);
                return std::vector<ValueId>{
                    add(b, cur[0], mul(b, th, b.cast(CastOp::ToF64, c)))};
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    pass_detail::PrepEvalBudget budget;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.hoist_and_spec = true;
    pass_detail::run_staged_loop_partial_eval(after.m, after.fn, PassOptions{},
                                              sopt, &budget);
    check_parity("streaming late failure preserves throw", before, after,
                 {{0.5}});
  }

  // 4. T == 0 (never evaluates trip 0) & signed-zero (-0.0 vs +0.0) stays
  //    non-uniform (bitwise check).
  {
    std::vector<double> data = {0.0, -0.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId sz = b.data(Type::vec(2), 0);
          // Zero-trip loop with throwing body must never evaluate trip 0!
          const ValueId z0 =
              b.for_loop(i32(b, 1), i32(b, 0), {b.constant(0.0)},
                         [&](ValueId, const std::vector<ValueId>& cur) {
                           (void)b.check_index(i32(b, 99), 1);
                           return cur;
                         })[0];
          // Signed zero across 2 trips: atan2(sz[t], -1.0) gives +pi vs -pi!
          const ValueId s1 = b.for_loop(
              i32(b, 0), i32(b, 1), {z0},
              [&](ValueId t, const std::vector<ValueId>& cur) {
                const ValueId v = b.extract(sz, {t});
                const ValueId a =
                    b.binary(BinaryOp::Atan2, v, b.constant(-1.0));
                return std::vector<ValueId>{add(b, cur[0], mul(b, th, a))};
              })[0];
          b.target_add(s1);
        },
        data);
    Prog after = before;
    pass_detail::PrepEvalBudget budget;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.hoist_and_spec = true;
    pass_detail::run_staged_loop_partial_eval(after.m, after.fn, PassOptions{},
                                              sopt, &budget);
    check_parity("T==0 and signed-zero non-uniformity", before, after, {{0.5}},
                 0.0);
  }

  // 5. T = 5,000, L = 20 uniform walk_if merge with a reachable FAILING
  //    CheckIndex inside one arm MUST NOT delete the If and MUST preserve
  //    throw!
  {
    constexpr int T = 5000;
    constexpr int L = 20;
    std::vector<double> data;
    for (int t = 0; t < T; ++t) data.push_back((double)(t % 2));
    for (int k = 0; k < L; ++k) data.push_back(1.0 + 0.25 * (double)k);
    for (int t = 0; t < T; ++t)
      data.push_back((t == T - 1) ? 999.0 : 1.0);  // OOB on final odd trip!
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::vec(L));
          const ValueId flags = b.data(Type::vec(T, Elem::I32), 0);
          const ValueId base = b.data(Type::vec(L), T);
          const ValueId idxs = b.data(Type::vec(T, Elem::I32), T + L);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, T - 1), {b.constant(0.0)},
              [&](ValueId t, const std::vector<ValueId>& cur) {
                const ValueId fl = b.extract(flags, {t});
                const ValueId is_even = b.cmp(CmpOp::Eq, fl, i32(b, 0));
                const ValueId merged = b.if_else(
                    is_even, [&]() -> std::vector<ValueId> { return {base}; },
                    [&]() -> std::vector<ValueId> {
                      (void)b.check_index(b.extract(idxs, {t}), 10);
                      return {base};
                    })[0];
                const ValueId v0 = b.extract(merged, {i32(b, 0)});
                const ValueId t0 = b.extract(th, {i32(b, 0)});
                return std::vector<ValueId>{add(b, cur[0], mul(b, t0, v0))};
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    pass_detail::PrepEvalBudget budget;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.hoist_and_spec = true;
    pass_detail::run_staged_loop_partial_eval(after.m, after.fn, PassOptions{},
                                              sopt, &budget);
    expect_true("uniform walk_if with failing CheckIndex keeps If alive",
                count(after, OpKind::If) > 0);
    std::vector<double> pt(L, 0.1);
    expect_true("uniform walk_if with failing CheckIndex actually throws",
                evaluate(*compile(before), pt).threw);
    check_parity("uniform walk_if with failing CheckIndex preserves throw",
                 before, after, {pt});
  }

  // 6. T == 1 single-trip uniformity, distinct NaN payloads (not collapsed),
  //    and multi-output aggregate cap exhaustion (2 outputs x 2000 x 20 = 80k
  //    > 65,536: second output exceeds aggregate cap cleanly).
  {
    uint64_t nan1_bits = 0x7ff8000000000001ULL;
    uint64_t nan2_bits = 0x7ff8000000000002ULL;
    double nan1 = 0.0, nan2 = 0.0;
    std::memcpy(&nan1, &nan1_bits, sizeof(double));
    std::memcpy(&nan2, &nan2_bits, sizeof(double));
    std::vector<double> data = {nan1, nan2, 7.0};
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId nans = b.data(Type::vec(2), 0);
          const ValueId single = b.data(Type::scalar(), 2);
          // T == 1 loop folds cleanly.
          const ValueId s1 = b.for_loop(
              i32(b, 0), i32(b, 0), {b.constant(0.0)},
              [&](ValueId, const std::vector<ValueId>& cur) {
                return std::vector<ValueId>{add(
                    b, cur[0], mul(b, th, add(b, single, b.constant(1.0))))};
              })[0];
          // Distinct NaN payloads remain distinct under bitwise equality.
          const ValueId s2 = b.for_loop(
              i32(b, 0), i32(b, 1), {s1},
              [&](ValueId t, const std::vector<ValueId>& cur) {
                const ValueId nv = b.extract(nans, {t});
                const ValueId is_eq = b.cmp(CmpOp::Eq, nv, nv);
                return std::vector<ValueId>{
                    add(b, cur[0],
                        b.select(is_eq, b.constant(1.0), b.constant(0.0)))};
              })[0];
          b.target_add(s2);
        },
        data);
    Prog after = before;
    pass_detail::PrepEvalBudget budget;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.hoist_and_spec = true;
    pass_detail::run_staged_loop_partial_eval(after.m, after.fn, PassOptions{},
                                              sopt, &budget);
    check_parity("T==1 and distinct NaN payloads parity", before, after,
                 {{0.5}}, 0.0);
  }
  {
    constexpr int T = 2000;
    constexpr int L = 20;
    std::vector<double> data(T);
    for (int t = 0; t < T; ++t) data[(size_t)t] = (double)(t % 7) * 0.1;
    const Prog before = build(
        [&](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          const ValueId d = b.data(Type::vec(T), 0);
          const ValueId sum = b.for_loop(
              i32(b, 0), i32(b, T - 1), {b.constant(0.0)},
              [&](ValueId t, const std::vector<ValueId>& cur) {
                const ValueId dt = b.extract(d, {t});
                const ValueId cond = b.cmp(CmpOp::Gt, dt, b.constant(0.25));
                // 2-output non-uniform If: 2 * 2000 * 20 = 80,000 > 65,536
                // aggregate cap!
                const auto br = b.if_else(
                    cond,
                    [&]() -> std::vector<ValueId> {
                      return {b.broadcast(dt, Type::vec(L)),
                              b.broadcast(add(b, dt, b.constant(1.0)),
                                          Type::vec(L))};
                    },
                    [&]() -> std::vector<ValueId> {
                      return {b.constant_vec(std::vector<double>(L, 0.0)),
                              b.constant_vec(std::vector<double>(L, 2.0))};
                    });
                const ValueId a0 = b.extract(br[0], {i32(b, 0)});
                const ValueId b0 = b.extract(br[1], {i32(b, 0)});
                return std::vector<ValueId>{
                    add(b, cur[0], mul(b, th, add(b, a0, b0)))};
              })[0];
          b.target_add(sum);
        },
        data);
    Prog after = before;
    pass_detail::PrepEvalBudget budget;
    pass_detail::StagedLoopEvalOptions sopt;
    sopt.hoist_and_spec = true;
    pass_detail::run_staged_loop_partial_eval(after.m, after.fn, PassOptions{},
                                              sopt, &budget);
    check_parity("multi-output aggregate dense cap parity", before, after,
                 {{0.2}}, 1e-11);
  }

  // 7. Enclosing uniform-output If MUST NOT be folded away when either arm
  //    contains an unexpanded For or While with checked math (e.g. Log1m,
  //    emitted without kMayThrow), or a pure-data While whose evaluation fails
  //    or hits the eval budget.
  {
    const auto verify_kept_and_throws =
        [](const std::string& tag, const Prog& before,
           const std::vector<double>& valid_pt,
           const std::vector<double>& throw_pt) {
          Prog after = before;
          pass_detail::PrepEvalBudget budget;
          pass_detail::StagedLoopEvalOptions sopt;
          sopt.hoist_and_spec = true;
          const auto res = pass_detail::run_staged_loop_partial_eval(
              after.m, after.fn, PassOptions{}, sopt, &budget);
          expect_true(tag + ": no uniform-If fold",
                      res.hoist_and_spec_rewrites == 0 &&
                          count(after, OpKind::If) > 0 &&
                          count(after, OpKind::Unary, UnaryOp::Log1m) > 0);
          // Pin unread checked math on copies to confirm the preserved op
          // actually throws identically to `before` on the out-of-domain point.
          Prog before_chk = before;
          Prog after_chk = after;
          mark_unread_ops(before_chk.m, before_chk.fn, false);
          mark_unread_ops(after_chk.m, after_chk.fn, false);
          expect_true(tag + ": before actually throws",
                      evaluate(*compile(before_chk), throw_pt).threw);
          if (!valid_pt.empty())
            check_parity(tag + ": valid domain", before_chk, after_chk,
                         {valid_pt}, 0.0);
          check_parity(tag + ": preserves throw", before_chk, after_chk,
                       {throw_pt});
        };

    // 7a. Unexpanded For (trip = 20000 > max_nested_tuples) with Log1m(theta)
    //     emitted without kMayThrow.
    const Prog before_for = build([&](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const ValueId flags = b.constant_vec({0.0, 1.0, 0.0, 1.0, 0.0, 1.0});
      const ValueId base = b.constant_vec({1.0, 2.0});
      const ValueId sum = b.for_loop(
          i32(b, 0), i32(b, 5), {b.constant(0.0)},
          [&](ValueId t, const std::vector<ValueId>& cur) {
            const ValueId cond =
                b.cmp(CmpOp::Gt, b.extract(flags, {t}), b.constant(0.5));
            const ValueId merged = b.if_else(
                cond,
                [&]() -> std::vector<ValueId> {
                  (void)b.for_loop(
                      i32(b, 0), i32(b, 19999), {b.constant(0.0)},
                      [&](ValueId, const std::vector<ValueId>& ic) {
                        return std::vector<ValueId>{
                            add(b, ic[0], b.unary(UnaryOp::Log1m, th))};
                      });
                  return {base};
                },
                [&]() -> std::vector<ValueId> { return {base}; })[0];
            return std::vector<ValueId>{
                add(b, cur[0], mul(b, th, b.extract(merged, {i32(b, 0)})))};
          })[0];
      b.target_add(sum);
    });
    verify_kept_and_throws("uniform If with unexpanded For(Log1m)", before_for,
                           {0.25}, {2.0});

    // 7b. Unexpanded While (depends on theta) with Log1m(theta) emitted
    //     without kMayThrow.
    const Prog before_while_th = build([&](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const ValueId flags = b.constant_vec({0.0, 1.0, 0.0, 1.0, 0.0, 1.0});
      const ValueId base = b.constant_vec({1.0, 2.0});
      const ValueId sum = b.for_loop(
          i32(b, 0), i32(b, 5), {b.constant(0.0)},
          [&](ValueId t, const std::vector<ValueId>& cur) {
            const ValueId cond =
                b.cmp(CmpOp::Gt, b.extract(flags, {t}), b.constant(0.5));
            const ValueId merged = b.if_else(
                cond,
                [&]() -> std::vector<ValueId> {
                  (void)b.while_loop(
                      {i32(b, 0), b.constant(0.0)},
                      [&](const std::vector<ValueId>& s) {
                        return std::make_pair(b.cmp(CmpOp::Lt, s[0], i32(b, 2)),
                                              s);
                      },
                      [&](const std::vector<ValueId>& s) {
                        return std::vector<ValueId>{
                            b.binary(BinaryOp::IAdd, s[0], i32(b, 1)),
                            add(b, s[1], b.unary(UnaryOp::Log1m, th))};
                      });
                  return {base};
                },
                [&]() -> std::vector<ValueId> { return {base}; })[0];
            return std::vector<ValueId>{
                add(b, cur[0], mul(b, th, b.extract(merged, {i32(b, 0)})))};
          })[0];
      b.target_add(sum);
    });
    verify_kept_and_throws("uniform If with unexpanded While(Log1m)",
                           before_while_th, {0.25}, {2.0});

    // 7c. Pure-data While that fails evaluation (throws Log1m(2.0) on trip 0)
    //     and pure-data While that exhausts eval_control_op's 65536 budget
    //     before throwing Log1m(2.0) on its final iteration (without
    //     kMayThrow).
    for (int limit : {1, 70000}) {
      const Prog before_while_data = build([&](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId flags = b.constant_vec({0.0, 1.0, 0.0, 1.0, 0.0, 1.0});
        const ValueId base = b.constant_vec({1.0, 2.0});
        const ValueId sum = b.for_loop(
            i32(b, 0), i32(b, 5), {b.constant(0.0)},
            [&](ValueId t, const std::vector<ValueId>& cur) {
              const ValueId cond =
                  b.cmp(CmpOp::Gt, b.extract(flags, {t}), b.constant(0.5));
              const ValueId merged = b.if_else(
                  cond,
                  [&]() -> std::vector<ValueId> {
                    (void)b.while_loop(
                        {i32(b, 0), b.constant(0.0)},
                        [&](const std::vector<ValueId>& s) {
                          return std::make_pair(
                              b.cmp(CmpOp::Lt, s[0], i32(b, limit)), s);
                        },
                        [&](const std::vector<ValueId>& s) {
                          const ValueId at_end =
                              b.cmp(CmpOp::Eq, s[0], i32(b, limit - 1));
                          const ValueId arg = b.select(at_end, b.constant(2.0),
                                                       b.constant(0.0));
                          return std::vector<ValueId>{
                              b.binary(BinaryOp::IAdd, s[0], i32(b, 1)),
                              add(b, s[1], b.unary(UnaryOp::Log1m, arg))};
                        });
                    return {base};
                  },
                  [&]() -> std::vector<ValueId> { return {base}; })[0];
              return std::vector<ValueId>{
                  add(b, cur[0], mul(b, th, b.extract(merged, {i32(b, 0)})))};
            })[0];
        b.target_add(sum);
      });
      verify_kept_and_throws(
          limit == 1 ? "uniform If with failing data While(Log1m)"
                     : "uniform If with budget-limited data While(Log1m)",
          before_while_data, {}, {0.25});
    }
  }
}

}  // namespace

int main() {
  return run_pass_cases(
      "test_stanlir_passes_data",
      {
          {"fuse_run_dots", test_fuse_run_dots},
          {"gather_kernels", test_gather_kernels},
          {"loop_data_tables", test_loop_data_tables},
          {"loop_carried_tables", test_loop_carried_tables},
          {"distinct_data_operands", test_distinct_data_operands},
          {"slice_hoist_and_gather_fusion", test_slice_hoist_and_gather_fusion},
          {"codex_adversarial_and_edge_cases",
           test_codex_adversarial_and_edge_cases},
          {"loop_data_hoist_and_spec", test_loop_data_hoist_and_spec},
          {"zero_table_data_check_elim", test_zero_table_data_check_elim},
          {"hoist_unary_past_gather", test_hoist_unary_past_gather},
          {"m4_partition_data_select_loops",
           test_m4_partition_data_select_loops},
          {"unified_loop_data_eval", test_unified_loop_data_eval},
          {"o1_gap_loop_passes", test_o1_gap_loop_passes},
          {"recorder_indexed_equijoin_and_fp_exit",
           test_recorder_indexed_equijoin_and_fp_exit},
          {"recorder_indexed_adversarial_carries_and_while",
           test_recorder_indexed_adversarial_carries_and_while},
          {"recorder_indexed_guarded_oob_throws",
           test_recorder_indexed_guarded_oob_throws},
          {"recorder_residual_if_constant_join_and_while",
           test_recorder_residual_if_constant_join_and_while},
          {"prep_prune_carried_and_dce", test_prep_prune_carried_and_dce},
          {"hoist_streaming_uniform_and_transactional",
           test_hoist_streaming_uniform_and_transactional},
      });
}
