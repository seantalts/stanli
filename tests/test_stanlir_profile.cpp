// The interpreter's op profiler (stanlir_profile.hpp): exact counts on small
// programs (scalar and block loops, a branch, the tape), the same bits with
// and without it, and a compiled model with a solver callback through the
// runner.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_profile.hpp>
#include <stanli/stanlir_runner.hpp>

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
  const uint64_t blocks = interp_block_runs();
  auto plain = runner(M, false);
  auto prof = runner(M, true);
  const std::vector<double> x{0.3};
  expect_same("block loop", gradient(*plain, x), gradient(*prof, x));
  expect_true("the long loop ran in blocks", interp_block_runs() > blocks);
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
  profile_reset();
  return finish("test_stanlir_profile");
}
