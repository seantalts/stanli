// StageMap: when each StanLIR value is first known (stanlir_stage.hpp).
#include "expect.hpp"
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_stage.hpp>
#include <functional>
#include <string>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

namespace {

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

void expect_count(const std::string& what, int got, int want) {
  expect_true(what + " (" + std::to_string(got) + ", want " +
                  std::to_string(want) + ")",
              got == want);
}

ValueId i32(Builder& b, int32_t k) { return b.constant_i32(k); }

// The op that defines v.
OpId def(const Prog& p, ValueId v) {
  for (uint32_t oi = 0; oi < p.m.num_ops(); ++oi) {
    const OpId id{oi};
    const ir::Op op = p.m.op(id);
    for (int k = 0; k < op.n_out; ++k)
      if (p.m.out(op, k) == v) return id;
  }
  return OpId{};
}

void expect_stage(const std::string& what, Stage got, Stage::Kind kind,
                  uint16_t depth, OpId loop = OpId{}) {
  expect_count(what + " kind", (int)got.kind, (int)kind);
  expect_count(what + " depth", got.depth, depth);
  if (loop.valid()) expect_true(what + " loop", got.loop == loop);
}

void test_kinds() {
  ValueId c, d, th, cd, dt;
  const Prog p = build(
      [&](Builder& b) {
        th = b.param(Type::scalar());
        c = b.constant(2.0);
        d = b.data(Type::scalar(), 0);
        cd = b.binary(BinaryOp::Mul, c, d);
        dt = b.binary(BinaryOp::Add, cd, th);
        b.target_add(dt);
      },
      {1.5});
  const StageMap s(p.m, p.fn);
  expect_stage("constant", s.of(c), Stage::Build, 0);
  expect_stage("data", s.of(d), Stage::Data, 0);
  expect_stage("parameter", s.of(th), Stage::Gradient, 0);
  expect_stage("constant * data", s.of(cd), Stage::Data, 0);
  expect_stage("data + parameter", s.of(dt), Stage::Gradient, 0);
  expect_true("data not active", !s.active(cd));
  expect_true("parameter term active", s.active(dt));
}

// for (i) { for (j) { a = y[i] * th; b = y[j]; acc += a * b } }
void test_loops() {
  ValueId i_, j_, yi, a, yj, inner_acc, outer_out, pass;
  OpId outer, inner;
  const Prog p = build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId y = b.data(Type::vec(3), 0);
        const auto r =
            b.for_loop(i32(b, 0), i32(b, 2), {b.constant(0.0), b.constant(1.0)},
                       [&](ValueId i, const std::vector<ValueId>& c) {
                         i_ = i;
                         pass = c[1];
                         yi = b.extract(y, {i});
                         a = b.binary(BinaryOp::Mul, yi, th);
                         const auto in = b.for_loop(
                             i32(b, 0), i32(b, 2), {c[0]},
                             [&](ValueId j, const std::vector<ValueId>& d) {
                               j_ = j;
                               yj = b.extract(y, {j});
                               const ValueId t = b.binary(BinaryOp::Mul, a, yj);
                               return std::vector<ValueId>{
                                   b.binary(BinaryOp::Add, d[0], t)};
                             });
                         inner_acc = in[0];
                         return std::vector<ValueId>{in[0], c[1]};
                       });
        outer_out = r[0];
        b.target_add(r[0]);
        b.target_add(r[1]);
      },
      {1.0, 2.0, 3.0});
  outer = def(p, outer_out);
  inner = def(p, inner_acc);
  const StageMap s(p.m, p.fn);
  expect_stage("outer index", s.of(i_), Stage::Build, 1, outer);
  expect_stage("inner index", s.of(j_), Stage::Build, 2, inner);
  expect_stage("y[i]", s.of(yi), Stage::Data, 1, outer);
  expect_stage("y[i] * th", s.of(a), Stage::Gradient, 1, outer);
  expect_stage("y[j]", s.of(yj), Stage::Data, 2, inner);
  expect_stage("inner result", s.of(inner_acc), Stage::Gradient, 1, outer);
  expect_stage("outer result", s.of(outer_out), Stage::Gradient, 0);
  // A carried value that every trip passes on as it is does not vary.
  expect_stage("passed on", s.of(pass), Stage::Build, 0);
  expect_true("y[i] not active", !s.active(yi));
  expect_true("y[i] * th active", s.active(a));
}

// for (i) { (u, v) = (v, th) }: u reads th only through v, from the second
// trip on; the fixpoint finds it.
void test_carried_fixpoint() {
  ValueId u, v, out_u;
  const Prog p = build([&](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto r =
        b.for_loop(i32(b, 0), i32(b, 2), {b.constant(0.0), b.constant(1.0)},
                   [&](ValueId, const std::vector<ValueId>& c) {
                     u = c[0];
                     v = c[1];
                     return std::vector<ValueId>{c[1], th};
                   });
    out_u = r[0];
    b.target_add(r[0]);
  });
  const StageMap s(p.m, p.fn);
  expect_stage("u", s.of(u), Stage::Gradient, 1);
  expect_stage("v", s.of(v), Stage::Gradient, 1);
  expect_stage("u after", s.of(out_u), Stage::Gradient, 0);
}

// If results take the condition's stage and both yields'; a While's
// carried values vary with its trips, and its results take the stage of
// its condition.
void test_if_and_while() {
  ValueId pick, w, wout;
  const Prog p = build(
      [&](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        const ValueId d = b.data(Type::scalar(), 0);
        const ValueId cond = b.cmp(CmpOp::Lt, d, b.constant(1.0));
        pick = b.if_else(
            cond, [&] { return std::vector<ValueId>{b.constant(2.0)}; },
            [&] { return std::vector<ValueId>{d}; })[0];
        const auto r = b.while_loop(
            {b.constant(0.0)},
            [&](const std::vector<ValueId>& c) {
              return std::make_pair(b.cmp(CmpOp::Lt, c[0], d), c);
            },
            [&](const std::vector<ValueId>& c) {
              w = c[0];
              return std::vector<ValueId>{
                  b.binary(BinaryOp::Add, c[0], b.constant(1.0))};
            });
        wout = r[0];
        b.target_add(
            b.binary(BinaryOp::Mul, b.binary(BinaryOp::Add, pick, r[0]), th));
      },
      {0.5});
  const StageMap s(p.m, p.fn);
  expect_stage("if result", s.of(pick), Stage::Data, 0);
  // The trips' values need no data, but how many trips run does.
  expect_stage("while value", s.of(w), Stage::Build, 1);
  expect_stage("while result", s.of(wout), Stage::Data, 0);
}

void test_order_and_pinned() {
  Stage b, d, g, t1, t2;
  d.kind = Stage::Data;
  g.kind = Stage::Gradient;
  t1.depth = 1;
  t2.depth = 2;
  t2.kind = Stage::Data;
  expect_true("build < data", b < d && !(d < b));
  expect_true("data < gradient", d < g);
  expect_true("gradient < trip", g < t1);
  expect_true("trip < deeper trip", t1 < t2);
  expect_true("irreflexive", !(g < g));
  OpId add, check, target;
  const Prog p = build([&](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const ValueId k = i32(b, 2);
    b.check_index(k, 3);
    const ValueId x = b.binary(BinaryOp::Add, th, th);
    b.target_add(x);
    add = OpId{(uint32_t)b.module().num_ops() - 2};
  });
  for (uint32_t oi = 0; oi < p.m.num_ops(); ++oi) {
    const OpId id{oi};
    const ir::Op op = p.m.op(id);
    if (op.kind == OpKind::CheckIndex) check = id;
    if (op.kind == OpKind::TargetAdd) target = id;
    if (op.kind == OpKind::Binary) add = id;
  }
  const StageMap s(p.m, p.fn);
  expect_true("index check pinned", s.pinned(check));
  expect_true("target term pinned", s.pinned(target));
  expect_true("add free", !s.pinned(add));
}

// 66 nested loops, one past the 64 levels of the loop tables: the
// indices of the loops below the 64th vary, at the deepest level.
void test_deep_nest() {
  constexpr int kLoops = 66;
  std::vector<ValueId> idx(kLoops);
  std::function<ValueId(Builder&, int, ValueId)> nest = [&](Builder& b, int d,
                                                            ValueId acc) {
    if (d == kLoops) return acc;
    return b.for_loop(i32(b, 0), i32(b, 1), {acc},
                      [&](ValueId i, const std::vector<ValueId>& c) {
                        idx[(size_t)d] = i;
                        return std::vector<ValueId>{nest(b, d + 1, c[0])};
                      })[0];
  };
  const Prog p = build([&](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    b.target_add(nest(b, 0, th));
  });
  const StageMap s(p.m, p.fn);
  expect_stage("index at depth 1", s.of(idx[0]), Stage::Build, 1);
  expect_stage("index at depth 64", s.of(idx[63]), Stage::Build, 64);
  expect_stage("index at depth 65", s.of(idx[64]), Stage::Build, 64);
  expect_stage("index at depth 66", s.of(idx[65]), Stage::Build, 64);
}

// for (i) { x = normal_rng(0, 1); y = x + 1 }: a draw differs on every
// call and every trip, whatever its operands.
void test_rng() {
  ValueId x, y, top, out;
  const Prog p = build([&](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    const auto draw = [&] {
      return b.emit1(OpKind::Rng, 0, {b.constant(0.0), b.constant(1.0)},
                     Type::scalar(), 0, 0, kEffect);
    };
    top = draw();
    const auto r = b.for_loop(
        i32(b, 0), i32(b, 2), {th},
        [&](ValueId, const std::vector<ValueId>& c) {
          x = draw();
          y = b.binary(BinaryOp::Add, x, b.constant(1.0));
          return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], y)};
        });
    out = r[0];
    b.target_add(b.binary(BinaryOp::Add, r[0], top));
  });
  const OpId loop = def(p, out);
  const StageMap s(p.m, p.fn);
  expect_stage("draw outside loops", s.of(top), Stage::Gradient, 0);
  expect_stage("draw in a loop", s.of(x), Stage::Gradient, 1, loop);
  expect_stage("draw + 1", s.of(y), Stage::Gradient, 1, loop);
}

}  // namespace

int main() {
  test_kinds();
  test_loops();
  test_carried_fixpoint();
  test_if_and_while();
  test_order_and_pinned();
  test_deep_nest();
  test_rng();
  return finish("test_stanlir_stage");
}
