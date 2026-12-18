// The interpreter's op profiler (stanlir_profile.hpp): exact counts on small
// programs (scalar and block loops, a branch, the tape), the same bits with
// and without it, and a compiled model with a solver callback through the
// runner.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_profile.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_verify.hpp>

#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

namespace {

struct Model {
  Module m;
  uint32_t lp = kNone;
  AdResult ad;
};

// With `block`, every For of the function may run in blocks (kForBlock).
std::shared_ptr<Model> make(const std::function<void(Builder&)>& body,
                            bool block = false) {
  auto M = std::make_shared<Model>();
  Builder b(M->m);
  M->lp = b.begin_function(FunctionRole::LogProb);
  body(b);
  if (block)
    for (uint32_t oi = 0; oi < M->m.num_ops(); ++oi) {
      const OpId id{oi};
      const ir::Op op = M->m.op(id);
      if (op.kind == OpKind::For) M->m.set_op_law(id, op.law | kForBlock);
    }
  M->ad = build_reverse_ad(M->m, M->lp);
  lower_to_core(M->m);
  return M;
}

// A runner of M, profiled when `prof`.
std::unique_ptr<InterpRunner> runner(const std::shared_ptr<Model>& M,
                                     bool prof) {
  auto r = std::make_unique<InterpRunner>(M->m, M->ad, M->lp);
  if (prof)
    r->set_profile(profile_open(std::shared_ptr<const Module>(M, &M->m), "test",
                                M->ad, M->lp, kNone));
  return r;
}

struct Run {
  double lp;
  std::vector<double> grad;
};

Run gradient(InterpRunner& r, const std::vector<double>& x) {
  Run out{r.forward(x.data()), std::vector<double>(x.size())};
  r.backward(out.grad.data());
  return out;
}

void expect_same(const std::string& what, const Run& a, const Run& b) {
  expect_true(what + " lp bits", same_bits(a.lp, b.lp));
  for (size_t k = 0; k < a.grad.size(); ++k)
    expect_true(what + " grad bits", same_bits(a.grad[k], b.grad[k]));
}

const ProfileFunction* role(const std::vector<ProfileFunction>& fns,
                            const std::string& name) {
  for (const ProfileFunction& f : fns)
    if (f.role == name) return &f;
  return nullptr;
}

uint64_t count(const ProfileFunction* f, const std::string& key) {
  if (!f) return ~uint64_t{0};
  for (const ProfileRow& r : f->keys)
    if (r.key == key) return r.count;
  return 0;
}

int64_t total(const ProfileFunction* f, int64_t ProfileRow::* field) {
  int64_t n = 0;
  if (f)
    for (const ProfileRow& r : f->ops) n += r.*field;
  return n;
}

// The trips of f's loops in op order.
std::vector<uint64_t> trips(const ProfileFunction* f) {
  std::vector<uint64_t> t;
  if (f)
    for (const ProfileLoop& l : f->loops) t.push_back(l.trips);
  return t;
}

// for (i in 1:5) { x = theta * i; if (i > 2) target += sin(x); else
// target += x; }
void test_scalar_loop() {
  auto M = make([](Builder& b) {
    const ValueId th = b.param(Type::scalar());
    b.for_loop(b.constant_i32(1), b.constant_i32(5), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 const ValueId x =
                     b.binary(BinaryOp::Mul, th, b.cast(CastOp::ToF64, i));
                 b.if_else(
                     b.cmp(CmpOp::Gt, i, b.constant_i32(2)),
                     [&] {
                       b.target_add(b.unary(UnaryOp::Sin, x));
                       return std::vector<ValueId>{};
                     },
                     [&] {
                       b.target_add(x);
                       return std::vector<ValueId>{};
                     });
                 return std::vector<ValueId>{};
               });
  });
  profile_reset();
  auto plain = runner(M, false);
  auto prof = runner(M, true);
  const std::vector<double> x{0.7};
  int64_t f64 = 0, ctl = 0;
  for (int k = 0; k < 3; ++k) {
    expect_same("scalar loop", gradient(*plain, x), gradient(*prof, x));
    expect_true("scalar loop values bits",
                same_bits(plain->forward_double(x.data()),
                          prof->forward_double(x.data())));
  }
  prof->forward(x.data());
  f64 = prof->frame().tape.f64_top;
  ctl = prof->frame().tape.bit_top + prof->frame().tape.trip_top;
  std::vector<double> g(1);
  prof->backward(g.data());
  const auto fns = profile_snapshot();
  const ProfileFunction* fwd = role(fns, "forward");
  const ProfileFunction* bwd = role(fns, "reverse");
  const ProfileFunction* val = role(fns, "values");
  expect_true("three functions ran", fwd && bwd && val);
  if (!fwd || !bwd || !val) return;
  expect_true("forward runs", fwd->runs == 4);
  expect_true("reverse runs", bwd->runs == 4);
  expect_true("values runs", val->runs == 3);
  expect_true("forward Binary.Mul", count(fwd, "Binary.Mul") == 20);
  expect_true("forward Cast.ToF64", count(fwd, "Cast.ToF64") == 20);
  expect_true("forward Cmp.Gt", count(fwd, "Cmp.Gt") == 20);
  expect_true("forward If", count(fwd, "If") == 20);
  expect_true("forward Unary.Sin", count(fwd, "Unary.Sin") == 12);
  expect_true("forward TargetAdd", count(fwd, "TargetAdd") == 20);
  expect_true("forward For", count(fwd, "For") == 4);
  expect_true("forward trips", trips(fwd) == std::vector<uint64_t>{20});
  expect_true("reverse trips", trips(bwd) == std::vector<uint64_t>{20});
  expect_true("values Unary.Sin", count(val, "Unary.Sin") == 9);
  expect_true("values trips", trips(val) == std::vector<uint64_t>{15});
  expect_true("values pushes nothing", total(val, &ProfileRow::push_f64) == 0);
  // What one forward leaves on the tape, four times; the reverse sweeps pop
  // all of it.
  expect_true("forward f64 pushes",
              total(fwd, &ProfileRow::push_f64) == 4 * f64);
  expect_true("forward control pushes",
              total(fwd, &ProfileRow::push_ctl) == 4 * ctl);
  expect_true("reverse f64 pops", total(bwd, &ProfileRow::pop_f64) == 4 * f64);
  expect_true("reverse control pops",
              total(bwd, &ProfileRow::pop_ctl) == 4 * ctl);
  const Function& bwd_fn = M->m.functions[M->ad.bwd_fn];
  const int64_t expected_zero =
      bwd_fn.n_adj_entry >= 0 ? bwd_fn.n_adj_entry : bwd_fn.n_adj;
  expect_true("reverse zeroes its adjoint array",
              bwd->zeroed == 4 * expected_zero);
  // An op's own time leaves out the ops in its regions.
  for (const ProfileRow& r : fwd->ops)
    expect_true("self time within total", r.self_ns <= r.incl_ns);
  const std::string text = profile_text(fns);
  expect_true(
      "text names the function",
      text.find("stanli profile: test p0 forward") != std::string::npos);
  expect_true("text has the loop", text.find("loops") != std::string::npos);
  const std::string json = profile_json(fns);
  size_t lines = 0, functions = 0;
  for (size_t at = 0; (at = json.find('\n', at)) != std::string::npos; ++at)
    ++lines;
  for (size_t at = 0;
       (at = json.find("{\"type\":\"function\"", at)) != std::string::npos;
       ++at)
    ++functions;
  expect_true("one JSON function line per function", functions == fns.size());
  size_t rows = fns.size();
  for (const ProfileFunction& f : fns) rows += f.ops.size() + f.loops.size();
  expect_true("one JSON line per function, op and loop", lines == rows);
}

// A loop that runs in blocks (20 trips) and one too short for blocks (3
// trips): each block op counts once per live lane, as the scalar loop does.
void test_block_loop() {
  auto M = make(
      [](Builder& b) {
        const ValueId th = b.param(Type::scalar());
        for (int n : {20, 3})
          b.for_loop(b.constant_i32(1), b.constant_i32(n), {},
                     [&](ValueId i, const std::vector<ValueId>&) {
                       const ValueId x = b.binary(BinaryOp::Mul, th,
                                                  b.cast(CastOp::ToF64, i));
                       b.target_add(b.binary(BinaryOp::Mul, x, x));
                       return std::vector<ValueId>{};
                     });
      },
      true);
  profile_reset();
  auto plain = runner(M, false);
  auto prof = runner(M, true);
  const std::vector<double> x{0.3};
  expect_same("block loop", gradient(*plain, x), gradient(*prof, x));
  const auto fns = profile_snapshot();
  const ProfileFunction* fwd = role(fns, "forward");
  const ProfileFunction* bwd = role(fns, "reverse");
  expect_true("forward Binary.Mul", count(fwd, "Binary.Mul") == 46);
  expect_true("forward Cast.ToF64", count(fwd, "Cast.ToF64") == 23);
  expect_true("forward TargetAdd", count(fwd, "TargetAdd") == 23);
  expect_true("forward trips", trips(fwd) == (std::vector<uint64_t>{20, 3}));
  // The reverse sweep runs the second loop first.
  expect_true("reverse trips", trips(bwd) == (std::vector<uint64_t>{3, 20}));
}

// A compiled model whose ODE callback runs its own program: the runner
// profiles both, interprets, and gives the bits of the unprofiled run.
void test_compiled_model() {
  const std::string mir = slurp("tests/fixtures/ode_constant_loop.mir");
  const std::string data = slurp("tests/fixtures/ode_constant_loop.json");
  std::vector<double> grad_off, grad_on;
  double lp_off = 0, lp_on = 0;
  for (bool on : {false, true}) {
    set_profiling(on);
    profile_reset();
    Executor ex(compile_model(mir, DataMap::from_json(data), 1).program);
    ex.params_data()[0] = 0.3;
    std::vector<double> g((size_t)ex.n_params());
    double lp = 0;
    for (int k = 0; k < 20; ++k) lp = ex.gradient(g.data());
    (on ? lp_on : lp_off) = lp;
    (on ? grad_on : grad_off) = g;
    if (on) {
      expect_true("profiled runner interprets",
                  ex.program().native_code == nullptr);
      const auto fns = profile_snapshot();
      bool callback = false;
      for (const ProfileFunction& f : fns)
        callback = callback || f.program == "callback";
      expect_true("callback profiled", callback);
      expect_true("model forward profiled", role(fns, "forward") != nullptr);
      expect_true("model reverse profiled", role(fns, "reverse") != nullptr);
    }
  }
  set_profiling(false);
  profile_reset();
  expect_true("compiled lp bits", same_bits(lp_on, lp_off));
  for (size_t k = 0; k < grad_on.size(); ++k)
    expect_true("compiled grad bits", same_bits(grad_on[k], grad_off[k]));
}

// Zero-trip While loop and exception thrown during block-loop scalar replay:
// verifies exact zero-trip counter accounting and that unwound replay scopes
// propagate child ticks to the enclosing For frame without losing scopes.
void test_zero_trip_while_and_block_replay_exception() {
  // 1. Zero-trip While loop: cond is false on first check -> 0 trips, 0 body.
  {
    auto M = make([](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const ValueId z = b.constant_i32(0);
      auto wh = b.while_loop(
          {z, th},
          [&](const std::vector<ValueId>& args)
              -> std::pair<ValueId, std::vector<ValueId>> {
            ValueId cond = b.cmp(CmpOp::Lt, args[0], z);
            return {cond, {args[0], args[1]}};
          },
          [&](const std::vector<ValueId>& args) -> std::vector<ValueId> {
            ValueId ni = b.binary(BinaryOp::IAdd, args[0], b.constant_i32(1));
            ValueId ns = b.unary(UnaryOp::Sin, args[1]);
            return {ni, ns};
          });
      b.target_add(wh[1]);
    });
    profile_reset();
    auto prof = runner(M, true);
    const std::vector<double> x{0.5};
    (void)gradient(*prof, x);
    const auto fns = profile_snapshot();
    const ProfileFunction* fwd = role(fns, "forward");
    expect_true("zero-trip while forward ran", fwd != nullptr);
    if (fwd) {
      expect_true("zero-trip while count", count(fwd, "While") == 1);
      expect_true("zero-trip while trips == {0}",
                  trips(fwd) == std::vector<uint64_t>{0});
      expect_true("zero-trip while body Sin == 0",
                  count(fwd, "Unary.Sin") == 0);
      for (const ProfileRow& r : fwd->ops)
        expect_true("zero-trip while self <= incl", r.self_ns <= r.incl_ns);
    }
  }

  // 2. Exception thrown during block-loop scalar replay: 16-trip kForBlock
  // loop where lane 5 hits Reject, so the tile fails and replays scalar trips
  // 0..5, throwing domain_error on trip 5.
  {
    auto M = make(
        [](Builder& b) {
          const ValueId th = b.param(Type::scalar());
          b.for_loop(b.constant_i32(0), b.constant_i32(15), {},
                     [&](ValueId iv, const std::vector<ValueId>&) {
                       const ValueId fi = b.cast(CastOp::ToF64, iv);
                       const ValueId bad =
                           b.cmp(CmpOp::Eq, iv, b.constant_i32(5));
                       b.if_else(
                           bad,
                           [&] {
                             b.reject("lane 5 reject", {th});
                             return std::vector<ValueId>{};
                           },
                           [&] { return std::vector<ValueId>{}; });
                       b.target_add(b.unary(UnaryOp::Square,
                                            b.binary(BinaryOp::Add, th, fi)));
                       return std::vector<ValueId>{};
                     });
        },
        true);
    // Confirm the plain logprob loop has a valid block plan so
    // exec_block_plan_for runs and falls back to scalar replay when lane 5
    // fails.
    bool has_block_plan = false;
    const Function& val_fn = M->m.functions[M->lp];
    for (OpId oi : M->m.region(val_fn.body).ops) {
      const ir::Op op = M->m.op(oi);
      if (op.kind == OpKind::For && (op.law & kForBlock)) {
        has_block_plan =
            has_block_plan ||
            plan_block_loop(M->m, val_fn, op.first_region, nullptr);
      }
    }
    expect_true("block replay exception has block plan", has_block_plan);
    profile_reset();
    auto prof = runner(M, true);
    const std::vector<double> x{0.5};
    const uint64_t blocks_before = interp_block_runs();
    bool threw = false;
    try {
      (void)prof->forward_double(x.data());
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("block replay exception threw domain_error", threw);
    expect_true("block replay exception ran block path",
                interp_block_runs() > blocks_before);
    const auto fns = profile_snapshot();
    const ProfileFunction* val = role(fns, "values");
    expect_true("block replay exception values recorded", val != nullptr);
    if (val) {
      expect_true("block replay exception runs == 1", val->runs == 1);
      expect_true("block replay exception For count == 1",
                  count(val, "For") == 1);
      // Lane 5 threw in Reject (counted once via unwound scope); trips 0..4
      // completed Square (5 times).
      expect_true("block replay exception Reject count == 1",
                  count(val, "Reject") == 1);
      expect_true("block replay exception Square count == 5",
                  count(val, "Unary.Square") == 5);
      const ProfileRow* for_row = nullptr;
      for (const ProfileRow& r : val->ops) {
        expect_true("block replay exception self <= incl",
                    r.self_ns <= r.incl_ns);
        if (r.key == "For") for_row = &r;
      }
      expect_true("block replay exception For child ticks attributed",
                  for_row != nullptr && for_row->incl_ns > for_row->self_ns);
    }
  }

  // 3. Control-flow profiling regression: valid Core IR kForBlock |
  // kForChunkReduce loop (more value tiles than plan_block_loop's bank
  // holds, so it rejects the body) with lane-5 Reject runs as the VM's
  // scalar loop (10 trips, fewer than a chunk) and must record child op
  // counts, trip count, and parent tick attribution after rejection.
  {
    auto M = make([](Builder& b) {
      const ValueId th = b.param(Type::scalar());
      const ValueId zero = b.constant(0.0);
      b.for_loop(b.constant_i32(0), b.constant_i32(9), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId fi = b.cast(CastOp::ToF64, iv);
                   ValueId v = b.binary(BinaryOp::Add, th, fi);
                   for (int k = 0; k < 1100; ++k)
                     v = b.binary(BinaryOp::Add, v, zero);
                   const ValueId bad = b.cmp(CmpOp::Eq, iv, b.constant_i32(5));
                   b.if_else(
                       bad,
                       [&] {
                         b.reject("cold lane 5 reject", {th});
                         return std::vector<ValueId>{};
                       },
                       [&] { return std::vector<ValueId>{}; });
                   b.target_add(b.unary(UnaryOp::Square, v));
                   return std::vector<ValueId>{};
                 });
    });
    const Function& val_fn = M->m.functions[M->lp];
    for (OpId oi : M->m.region(val_fn.body).ops) {
      const ir::Op op = M->m.op(oi);
      if (op.kind == OpKind::For) {
        M->m.set_op_law(oi, op.law | kForBlock | kForChunkReduce);
        expect_true("cold_for not block-eligible",
                    !plan_block_loop(M->m, val_fn, op.first_region, nullptr));
      }
    }
    expect_true("cold_for valid Core IR", verify_module(M->m, IrStage::Core));
    profile_reset();
    auto prof = runner(M, true);
    const std::vector<double> x{0.5};
    const uint64_t cold_blocks_before = interp_block_runs();
    bool threw = false;
    try {
      (void)prof->forward_double(x.data());
    } catch (const std::domain_error&) {
      threw = true;
    }
    expect_true("cold_for reject threw domain_error", threw);
    expect_true("cold_for bypassed block executor",
                interp_block_runs() == cold_blocks_before);
    const auto fns = profile_snapshot();
    const ProfileFunction* val = role(fns, "values");
    expect_true("cold_for values recorded", val != nullptr);
    if (val) {
      expect_true("cold_for runs == 1", val->runs == 1);
      expect_true("cold_for For count == 1", count(val, "For") == 1);
      expect_true("cold_for trips == {10}",
                  trips(val) == std::vector<uint64_t>{10});
      expect_true("cold_for Reject count == 1", count(val, "Reject") == 1);
      expect_true("cold_for Square count == 5",
                  count(val, "Unary.Square") == 5);
      const ProfileRow* for_row = nullptr;
      for (const ProfileRow& r : val->ops) {
        expect_true("cold_for self <= incl", r.self_ns <= r.incl_ns);
        if (r.key == "For") for_row = &r;
      }
      expect_true("cold_for For child ticks attributed",
                  for_row != nullptr && for_row->incl_ns > for_row->self_ns);
    }
  }
}

}  // namespace

int main() {
  // STANLI_PROFILE is a developer switch; set_profiling works in every build.
  test_setenv("STANLI_PROFILE", "1");
  expect_true("STANLI_PROFILE", profiling() == debug_switches_available());
  test_unsetenv("STANLI_PROFILE");
  set_profiling(false);
  test_scalar_loop();
  test_block_loop();
  test_compiled_model();
  test_zero_trip_while_and_block_replay_exception();
  profile_reset();
  return finish("test_stanlir_profile");
}
