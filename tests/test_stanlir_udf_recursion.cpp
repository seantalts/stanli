// Tests for the pooled iterative activation/continuation dispatcher
// (OpKind::CallUdf): direct recursion to depth 10,000 (interp == JIT, zero
// native stack growth), mutual recursion (f <-> g) with target += and kDyn
// args, lp_prefix delta-only fold-back, reject() unwind & pool hygiene,
// multi_sweep dynamic lp_adj propagation, depth/byte/interrupt budgets, and
// negative verifier checks.
#include <stanli/stanlir_ad.hpp>
#include <stanli/stanlir_builder.hpp>
#include <stanli/stanlir_interp.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_udf.hpp>
#include <stanli/stanlir_verify.hpp>

#include <atomic>
#include <climits>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace stanli::ir;

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

void check_near(double got, double want, double tol, const char* msg) {
  const double err = std::fabs(got - want);
  const double lim = tol * std::max(1.0, std::fabs(want));
  if (!(err <= lim) || !std::isfinite(got)) {
    std::fprintf(stderr, "FAIL: %s (got=%.15g want=%.15g err=%.3e lim=%.3e)\n",
                 msg, got, want, err, lim);
    ++g_fail;
  }
}

ValueId emit_call_udf(Builder& b, uint32_t callee_fn,
                      const std::vector<ValueId>& args,
                      const std::vector<Type>& out_types, uint8_t law = 0) {
  std::vector<ValueId> outs;
  outs.reserve(out_types.size());
  for (const Type& t : out_types) outs.push_back(b.new_value(t));
  b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward), args,
         outs, callee_fn, law, kEffect | kMayThrow);
  return outs.empty() ? ValueId{} : outs[0];
}

// Builds a direct recursive UDF:
//   f(n, x) = (n <= 0) ? x : (x + decay * f(n - 1, x))
// With exact analytical closed form:
//   f(n, x) = x * sum_{k=0}^{n} decay^k
// Also builds f's companion bwd_fn and sets f.callable_udf = true,
// f.udf_bwd_fn = f_ad.bwd_fn.
struct DirectRecModel {
  Module m;
  uint32_t udf_fn = kNone;
  uint32_t main_fn = kNone;
  AdResult main_ad;
  double decay = 0.9999;
};

DirectRecModel build_direct_rec(bool multi_sweep = false,
                                bool use_target_add = false,
                                double decay = 0.9999) {
  DirectRecModel dm;
  dm.decay = decay;
  Builder b(dm.m);

  // Pre-create callable UDF shell so self-call has FuncId.
  dm.udf_fn = b.begin_function(FunctionRole::LogProb);
  dm.m.functions[dm.udf_fn].callable_udf = true;
  const ValueId pn = b.param(Type::scalar(Elem::I32), false, false);
  const ValueId px = b.param(Type::scalar(Elem::F64), true, true);
  const ValueId c0 = b.constant_i32(0);
  const ValueId c1 = b.constant_i32(1);
  const ValueId cond = b.cmp(CmpOp::Le, pn, c0);
  const uint8_t law = use_target_add ? kCallUdfLp : 0;
  auto res = b.if_else(
      cond,
      [&]() -> std::vector<ValueId> {
        if (use_target_add) b.target_add(px);
        return {px};
      },
      [&]() -> std::vector<ValueId> {
        if (use_target_add) b.target_add(px);
        const ValueId nm1 = b.binary(BinaryOp::ISub, pn, c1);
        const ValueId sub =
            emit_call_udf(b, dm.udf_fn, {nm1, px}, {Type::scalar()}, law);
        const ValueId scaled = b.binary(BinaryOp::Mul, b.constant(decay), sub);
        return {b.binary(BinaryOp::Add, px, scaled)};
      });
  b.set_results({res[0]});

  // Main LogProb: (n, x) -> target += f(n, x)
  dm.main_fn = b.begin_function(FunctionRole::LogProb);
  const ValueId mn = b.param(Type::scalar(Elem::I32), false, false);
  const ValueId mx = b.param(Type::scalar(Elem::F64), true, true);
  const ValueId out =
      emit_call_udf(b, dm.udf_fn, {mn, mx}, {Type::scalar()}, law);
  if (!use_target_add) b.target_add(out);
  b.set_results({out});

  // Build reverse AD for UDF (keeping original udf_fn intact as forward body!)
  AdOptions uopt;
  uopt.joint = false;
  uopt.multi_sweep = multi_sweep;
  uopt.run_cleanup = false;
  const AdResult udf_ad = build_reverse_ad(dm.m, dm.udf_fn, uopt);
  // Make sure the forward UDF entry points to the tape-pushing fwd_fn.
  dm.m.functions[udf_ad.fwd_fn].callable_udf = true;
  dm.m.functions[udf_ad.fwd_fn].udf_bwd_fn = udf_ad.bwd_fn;
  // Re-point self-calls & main calls to udf_ad.fwd_fn so forward pushes tape!
  for (uint32_t i = 0; i < static_cast<uint32_t>(dm.m.num_ops()); ++i) {
    const Op& op = dm.m.op(OpId{i});
    if (op.kind == OpKind::CallUdf && op.aux == dm.udf_fn)
      dm.m.set_op_aux(OpId{i}, udf_ad.fwd_fn);
  }
  dm.udf_fn = udf_ad.fwd_fn;

  AdOptions mopt;
  mopt.joint = false;
  mopt.multi_sweep = multi_sweep;
  mopt.run_cleanup = false;
  dm.main_ad = build_reverse_ad(dm.m, dm.main_fn, mopt);
  layout_values(dm.m);
  return dm;
}

double geom_sum(int depth, double decay) {
  double s = 0.0;
  double p = 1.0;
  for (int i = 0; i <= depth; ++i) {
    s += p;
    p *= decay;
  }
  return s;
}

void test_direct_depths_and_jit() {
  DirectRecModel dm = build_direct_rec(false, false, 0.9999);
  VerifyError err;
  check(verify_module(dm.m, IrStage::Core, &err),
        ("direct rec verify failed: " + err.message).c_str());

  InterpRunner interp(dm.m, dm.main_ad, dm.main_fn);
  InterpRunner jitted(dm.m, dm.main_ad, dm.main_fn);

  if (jit_available()) {
    JitEntries entries;
    entries.fwd = dm.main_ad.fwd_fn;
    entries.bwd = dm.main_ad.bwd_fn;
    entries.plain = dm.main_fn;
    JitPolicy policy;
    policy.mode = JitMode::Force;
    auto jit = JitRunner::compile(dm.m, entries, policy, "p4_direct_rec");
    check(jit && jit->compiled(), "direct rec JIT compile succeeded");
    if (jit && jit->compiled()) jitted.set_jit(jit);
  }

  for (int depth : {1, 63, 64, 65, 100, 1000, 10000}) {
    const double x = 1.25;
    const double params[2] = {static_cast<double>(depth), x};
    double gi[2] = {}, gj[2] = {};
    const double lpi = interp.gradient(params, 1.0, gi);
    const double lpj = jitted.gradient(params, 1.0, gj);
    const double want_g = geom_sum(depth, dm.decay);
    const double want_lp = x * want_g;
    check_near(lpi, want_lp, 1e-9, "direct rec interp lp");
    check_near(gi[1], want_g, 1e-9, "direct rec interp grad");
    check(lpi == lpj, "direct rec interp == JIT lp bit-exact");
    check(gi[1] == gj[1], "direct rec interp == JIT grad bit-exact");
    const auto* pool =
        static_cast<const UdfActivationPool*>(interp.frame().udf_ctx);
    check(pool && pool->retained_count() == 0 &&
              pool->live_bytes == pool->free_list_bytes() &&
              pool->live_bytes <= pool->byte_limit,
          "direct rec single-sweep recycles all activations");
    const auto* jpool =
        static_cast<const UdfActivationPool*>(jitted.frame().udf_ctx);
    check(jpool && jpool->active_depth == 0 && jpool->active_stack.empty() &&
              jpool->retained_count() == 0 &&
              jpool->live_bytes == jpool->free_list_bytes() &&
              jpool->live_bytes <= jpool->byte_limit,
          "direct rec JIT recycles all activations and restores depth");
  }
  std::printf(
      "PASS test_direct_depths_and_jit (depths 1,63,64,65,100,1000,10000)\n");
}

void test_mutual_recursion_lp_and_dyn() {
  // f(n, v) -> if n <= 0: target += sum_dyn(v); return v[0]
  //            else:      target += v[0]; return g(n - 1, v) + v[0]
  // g(n, v) -> if n <= 0: target += 2*v[0]; return 2*v[0]
  //            else:      target += 2*v[0]; return f(n - 1, v) + 2*v[0]
  Module m;
  Builder b(m);
  const Type dyn_t = Type::dyn(1, Elem::F64);

  const uint32_t f_fn = b.begin_function(FunctionRole::LogProb);
  m.functions[f_fn].callable_udf = true;
  const ValueId fn_n = b.param(Type::scalar(Elem::I32), false, false);
  const ValueId fn_v = b.param(dyn_t, true, true);

  const uint32_t g_fn = b.begin_function(FunctionRole::LogProb);
  m.functions[g_fn].callable_udf = true;
  const ValueId gn_n = b.param(Type::scalar(Elem::I32), false, false);
  const ValueId gn_v = b.param(dyn_t, true, true);

  // Build f body.
  b.set_region(m.functions[f_fn].body);
  {
    const ValueId c0 = b.constant_i32(0);
    const ValueId c1 = b.constant_i32(1);
    const ValueId e0 = b.dyn_load(fn_v, {c0});
    b.target_add(e0);
    auto r = b.if_else(
        b.cmp(CmpOp::Le, fn_n, c0),
        [&]() -> std::vector<ValueId> { return {e0}; },
        [&]() -> std::vector<ValueId> {
          const ValueId sub =
              emit_call_udf(b, g_fn, {b.binary(BinaryOp::ISub, fn_n, c1), fn_v},
                            {Type::scalar()}, kCallUdfLp);
          return {b.binary(BinaryOp::Add, e0, sub)};
        });
    m.functions[f_fn].results = {r[0]};
  }
  // Build g body.
  b.set_region(m.functions[g_fn].body);
  {
    const ValueId c0 = b.constant_i32(0);
    const ValueId c1 = b.constant_i32(1);
    const ValueId e0 = b.dyn_load(gn_v, {c0});
    const ValueId two_e0 = b.binary(BinaryOp::Mul, b.constant(2.0), e0);
    b.target_add(two_e0);
    auto r = b.if_else(
        b.cmp(CmpOp::Le, gn_n, c0),
        [&]() -> std::vector<ValueId> { return {two_e0}; },
        [&]() -> std::vector<ValueId> {
          const ValueId sub =
              emit_call_udf(b, f_fn, {b.binary(BinaryOp::ISub, gn_n, c1), gn_v},
                            {Type::scalar()}, kCallUdfLp);
          return {b.binary(BinaryOp::Add, two_e0, sub)};
        });
    m.functions[g_fn].results = {r[0]};
  }

  // Main: allocate dyn vector [x, x+1, x+2], add 10.0 to target first to verify
  // lp_prefix is never double-counted, then call f(n, dv), then target += out.
  const uint32_t main_fn = b.begin_function(FunctionRole::LogProb);
  const ValueId mn = b.param(Type::scalar(Elem::I32), false, false);
  const ValueId mx = b.param(Type::scalar(Elem::F64), true, true);
  b.target_add(b.constant(10.0));
  const ValueId dv = b.dyn_alloc({b.constant_i32(3)}, Elem::F64,
                                 DynInitKind::ScalarFill, mx, false);
  const ValueId out =
      emit_call_udf(b, f_fn, {mn, dv}, {Type::scalar()}, kCallUdfLp);
  b.target_add(out);
  b.set_results({out});

  AdOptions uopt;
  uopt.joint = false;
  uopt.run_cleanup = false;
  const AdResult f_ad = build_reverse_ad(m, f_fn, uopt);
  const AdResult g_ad = build_reverse_ad(m, g_fn, uopt);
  m.functions[f_ad.fwd_fn].callable_udf = true;
  m.functions[f_ad.fwd_fn].udf_bwd_fn = f_ad.bwd_fn;
  m.functions[g_ad.fwd_fn].callable_udf = true;
  m.functions[g_ad.fwd_fn].udf_bwd_fn = g_ad.bwd_fn;
  for (uint32_t i = 0; i < static_cast<uint32_t>(m.num_ops()); ++i) {
    const Op& op = m.op(OpId{i});
    if (op.kind == OpKind::CallUdf) {
      if (op.aux == f_fn)
        m.set_op_aux(OpId{i}, f_ad.fwd_fn);
      else if (op.aux == g_fn)
        m.set_op_aux(OpId{i}, g_ad.fwd_fn);
    }
  }
  AdOptions mopt;
  mopt.joint = false;
  mopt.run_cleanup = false;
  const AdResult main_ad = build_reverse_ad(m, main_fn, mopt);
  layout_values(m);

  VerifyError err;
  check(verify_module(m, IrStage::Core, &err),
        ("mutual rec verify failed: " + err.message).c_str());

  InterpRunner runner(m, main_ad, main_fn);
  const int depth = 200;
  const double x = 1.5;
  const double params[2] = {static_cast<double>(depth), x};
  double g[2] = {};
  const double lp = runner.gradient(params, 1.0, g);
  // Count weight coeff: even indices (0,2,...,200) -> 101 f-calls (w=1),
  // odd indices (1,3,...,199) -> 100 g-calls (w=2). Total coeff = 301.
  // Both target_add inside UDFs AND returned sum contribute 301*x each ->
  // 602*x.
  const double want_coeff = 2.0 * (101.0 * 1.0 + 100.0 * 2.0);
  const double want_lp = 10.0 + want_coeff * x;
  check_near(lp, want_lp, 1e-10, "mutual rec lp (no lp_prefix double-count)");
  check_near(g[1], want_coeff, 1e-10, "mutual rec grad through kDyn args");
  std::printf("PASS test_mutual_recursion_lp_and_dyn (depth=%d)\n", depth);
}

void test_reject_unwind_and_budgets() {
  Module m;
  Builder b(m);
  const uint32_t udf_fn = b.begin_function(FunctionRole::LogProb);
  m.functions[udf_fn].callable_udf = true;
  const ValueId pn = b.param(Type::scalar(Elem::I32), false, false);
  const ValueId px = b.param(Type::scalar(Elem::F64), true, true);
  const ValueId r = b.if_else(
      b.cmp(CmpOp::Le, pn, b.constant_i32(0)),
      [&]() -> std::vector<ValueId> {
        b.if_else(
            b.cmp(CmpOp::Lt, px, b.constant(0.0)),
            [&]() -> std::vector<ValueId> {
              b.reject("negative x at base");
              return {};
            },
            [&]() -> std::vector<ValueId> { return {}; });
        return {px};
      },
      [&]() -> std::vector<ValueId> {
        const ValueId sub = emit_call_udf(
            b, udf_fn, {b.binary(BinaryOp::ISub, pn, b.constant_i32(1)), px},
            {Type::scalar()});
        return {b.binary(BinaryOp::Add, px, sub)};
      })[0];
  b.set_results({r});

  const uint32_t main_fn = b.begin_function(FunctionRole::LogProb);
  const ValueId mn = b.param(Type::scalar(Elem::I32), false, false);
  const ValueId mx = b.param(Type::scalar(Elem::F64), true, true);
  const ValueId out = emit_call_udf(b, udf_fn, {mn, mx}, {Type::scalar()});
  b.target_add(out);
  b.set_results({out});

  AdOptions uopt;
  uopt.joint = false;
  uopt.run_cleanup = false;
  const AdResult udf_ad = build_reverse_ad(m, udf_fn, uopt);
  m.functions[udf_ad.fwd_fn].callable_udf = true;
  m.functions[udf_ad.fwd_fn].udf_bwd_fn = udf_ad.bwd_fn;
  for (uint32_t i = 0; i < static_cast<uint32_t>(m.num_ops()); ++i) {
    const Op& op = m.op(OpId{i});
    if (op.kind == OpKind::CallUdf && op.aux == udf_fn)
      m.set_op_aux(OpId{i}, udf_ad.fwd_fn);
  }
  AdOptions mopt;
  mopt.joint = false;
  mopt.run_cleanup = false;
  const AdResult main_ad = build_reverse_ad(m, main_fn, mopt);
  layout_values(m);

  InterpRunner runner(m, main_ad, main_fn);
  auto* pool = static_cast<UdfActivationPool*>(runner.frame().udf_ctx);

  // 1. reject() at depth 500 -> clean unwind, zero retained/live bytes.
  bool threw_reject = false;
  try {
    const double bad[2] = {500.0, -1.0};
    double g[2] = {};
    (void)runner.gradient(bad, 1.0, g);
  } catch (const std::exception& e) {
    threw_reject =
        std::string(e.what()).find("negative x at base") != std::string::npos;
  }
  check(threw_reject, "reject() at depth 500 threw expected message");
  check(pool->retained_count() == 0 &&
            pool->live_bytes == pool->free_list_bytes(),
        "reject() left zero retained activations and accurate cache bytes");
  pool->release_free_list();
  check(pool->live_bytes == 0, "release_free_list clears live_bytes");

  // Subsequent eval on same runner succeeds cleanly!
  {
    const double ok[2] = {10.0, 2.0};
    double g[2] = {};
    const double lp = runner.gradient(ok, 1.0, g);
    check_near(lp, 22.0, 1e-12, "post-reject eval lp exact");
    check_near(g[1], 11.0, 1e-12, "post-reject eval grad exact");
  }

  // 2. Depth limit refusal.
  pool->depth_limit = 50;
  bool threw_depth = false;
  try {
    const double p[2] = {100.0, 1.0};
    double g[2] = {};
    (void)runner.gradient(p, 1.0, g);
  } catch (const std::runtime_error& e) {
    threw_depth =
        std::string(e.what()).find("depth limit") != std::string::npos;
  }
  pool->depth_limit = kMaxUdfDepth;
  check(threw_depth, "depth_limit refused cleanly");
  check(pool->retained_count() == 0 &&
            pool->live_bytes == pool->free_list_bytes(),
        "depth_limit left zero retained activations");

  // 3. Memory budget refusal.
  pool->byte_limit = 4096;
  bool threw_mem = false;
  try {
    const double p[2] = {50.0, 1.0};
    double g[2] = {};
    (void)runner.gradient(p, 1.0, g);
  } catch (const std::runtime_error& e) {
    threw_mem =
        std::string(e.what()).find("memory budget") != std::string::npos;
  }
  pool->byte_limit = kMaxActivationBytes;
  check(threw_mem, "byte_limit refused cleanly");
  check(pool->retained_count() == 0 &&
            pool->live_bytes == pool->free_list_bytes() &&
            pool->live_bytes <= pool->byte_limit,
        "byte_limit left zero retained activations and stayed within budget");

  // 4. Cooperative interruption refusal.
  int ticks = 0;
  pool->interrupt_check = [&]() { return ++ticks >= 25; };
  bool threw_int = false;
  try {
    const double p[2] = {100.0, 1.0};
    double g[2] = {};
    (void)runner.gradient(p, 1.0, g);
  } catch (const std::runtime_error& e) {
    threw_int = std::string(e.what()).find("interrupted") != std::string::npos;
  }
  pool->interrupt_check = nullptr;
  check(threw_int, "interrupt_check refused cleanly");
  check(pool->retained_count() == 0 &&
            pool->live_bytes == pool->free_list_bytes(),
        "interrupt_check left zero retained activations");

  std::printf("PASS test_reject_unwind_and_budgets\n");
}

void test_multi_sweep_dynamic_lp_adj() {
  DirectRecModel dm = build_direct_rec(/*multi_sweep=*/true,
                                       /*use_target_add=*/true, 0.999);
  InterpRunner runner(dm.m, dm.main_ad, dm.main_fn);
  auto* pool = static_cast<UdfActivationPool*>(runner.frame().udf_ctx);

  const int depth = 80;
  const double x = 1.5;
  const double params[2] = {static_cast<double>(depth), x};
  (void)runner.forward(params);
  const size_t retained_after_fwd = pool->retained_count();
  check(retained_after_fwd == static_cast<size_t>(depth + 1),
        "multi_sweep retained all depth+1 activations after forward");

  // Sweep 1: lp_adj = 1.0, result seed = 0.0
  double g1[2] = {};
  runner.reverse(nullptr, 1.0, g1);
  check(pool->retained_count() == retained_after_fwd,
        "multi_sweep did not recycle retained activations after sweep 1");

  // Sweep 2: lp_adj = 3.5, result seed = 0.0
  double g2[2] = {};
  runner.reverse(nullptr, 3.5, g2);
  check(pool->retained_count() == retained_after_fwd,
        "multi_sweep did not recycle retained activations after sweep 2");

  // Sweep 3: lp_adj = 0.0, result seed = 2.0
  const double seed3[1] = {2.0};
  double g3[2] = {};
  runner.reverse(seed3, 0.0, g3);

  check_near(g2[1], 3.5 * g1[1], 1e-10,
             "multi_sweep 2nd sweep scales with dynamic caller.lp_adj=3.5");
  const double want_g3 = 2.0 * geom_sum(depth, dm.decay);
  check_near(g3[1], want_g3, 1e-9,
             "multi_sweep 3rd sweep uses result seed with lp_adj=0");
  std::printf("PASS test_multi_sweep_dynamic_lp_adj\n");
}

void test_verifier_negative() {
  auto check_rejected = [](Module& m, const char* label) {
    VerifyError err;
    check(!verify_module(m, IrStage::High, &err), label);
  };

  // 1. Target not marked callable_udf.
  {
    Module m;
    Builder b(m);
    const uint32_t target = b.begin_function(FunctionRole::LogProb);
    const ValueId tx = b.param(Type::scalar());
    b.set_results({tx});
    b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId y = emit_call_udf(b, target, {x}, {Type::scalar()});
    b.set_results({y});
    check_rejected(m, "verifier rejects !callable_udf target");
  }
  // 2. Forward arity mismatch.
  {
    Module m;
    Builder b(m);
    const uint32_t target = b.begin_function(FunctionRole::LogProb);
    m.functions[target].callable_udf = true;
    const ValueId tx = b.param(Type::scalar());
    b.set_results({tx});
    b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId y = emit_call_udf(b, target, {x, x}, {Type::scalar()});
    b.set_results({y});
    check_rejected(m, "verifier rejects forward arity mismatch");
  }
  // 3. Forward type mismatch.
  {
    Module m;
    Builder b(m);
    const uint32_t target = b.begin_function(FunctionRole::LogProb);
    m.functions[target].callable_udf = true;
    const ValueId tx = b.param(Type::scalar(Elem::I32));
    b.set_results({tx});
    b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar(Elem::F64));
    const ValueId y = emit_call_udf(b, target, {x}, {Type::scalar(Elem::I32)});
    b.set_results({y});
    check_rejected(m, "verifier rejects forward type mismatch");
  }
  // 4. Invalid sub mode.
  {
    Module m;
    Builder b(m);
    const uint32_t target = b.begin_function(FunctionRole::LogProb);
    m.functions[target].callable_udf = true;
    const ValueId tx = b.param(Type::scalar());
    b.set_results({tx});
    b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId y = b.new_value(Type::scalar());
    b.emit(OpKind::CallUdf, 99, {x}, {y}, target);
    b.set_results({y});
    check_rejected(m, "verifier rejects invalid CallUdf sub mode");
  }
  // 5. Backward non-zero n_out.
  {
    Module m;
    Builder b(m);
    const uint32_t target = b.begin_function(FunctionRole::LogProb);
    m.functions[target].callable_udf = true;
    const ValueId tx = b.param(Type::scalar());
    b.set_results({tx});
    b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId y = b.new_value(Type::scalar());
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Backward),
           {x, x}, {y}, target);
    b.set_results({y});
    check_rejected(m, "verifier rejects backward CallUdf with n_out != 0");
  }
  std::printf("PASS test_verifier_negative\n");
}

}  // namespace

void test_r1_regressions() {
  // 1. P1 #2: decode_adj_op_effects for backward CallUdf.
  {
    Module m;
    Builder b(m);
    const uint32_t ufn = b.begin_function(FunctionRole::LogProb);
    m.functions[ufn].callable_udf = true;
    const ValueId up = b.param(Type::scalar());
    const ValueId ur = b.binary(BinaryOp::Mul, up, up);
    b.set_results({ur});
    const AdResult uad = build_reverse_ad(m, ufn, AdOptions{false, false});
    m.functions[uad.fwd_fn].callable_udf = true;
    m.functions[uad.fwd_fn].udf_bwd_fn = uad.bwd_fn;

    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId mp = b.param(Type::scalar());
    const ValueId my = emit_call_udf(b, uad.fwd_fn, {mp}, {Type::scalar()});
    b.target_add(my);
    b.set_results({my});
    const AdResult mad = build_reverse_ad(m, mfn, AdOptions{false, false});
    const Function& bfn = m.functions[mad.bwd_fn];
    bool saw_bwd_call = false;
    std::vector<int64_t> cell_len(bfn.n_adj_cells, 1);
    for (OpId oi : m.region(bfn.body).ops) {
      const Op& op = m.op(oi);
      if (op.kind == OpKind::CallUdf &&
          op.sub == static_cast<uint16_t>(CallUdfMode::Backward)) {
        saw_bwd_call = true;
        const AdjOpEffects eff = decode_adj_op_effects(m, bfn, cell_len, op);
        check(!eff.can_overwrite, "CallUdf(Backward) cannot overwrite");
        check(!eff.reads.empty(), "CallUdf(Backward) reports result read");
        check(!eff.writes.empty() && eff.writes[0].written_len == 0,
              "CallUdf(Backward) reports additive param write");
      }
    }
    check(saw_bwd_call, "found CallUdf(Backward) in main bwd_fn");
  }

  // 2. P1 #4 + kCallUdfCompensated: IrFrame::effective_lp() and delta-only
  // fold.
  {
    IrFrame fr{};
    fr.lp_prefix = 10.0;
    fr.lp = 2.0;
    fr.lp_comp = 0.5;
    check_near(fr.effective_lp(), 12.5, 1e-15, "IrFrame::effective_lp exact");
  }

  // 3. P2 #5: empty [0, 3] DynBuf dims preserved across CallUdf!
  {
    Module m;
    Builder b(m);
    const Type dt = Type::dyn(2, Elem::F64);
    const uint32_t ufn = b.begin_function(FunctionRole::LogProb);
    m.functions[ufn].callable_udf = true;
    const ValueId up = b.param(dt, false, false);
    const ValueId d0 = b.dyn_dim(up, 0);
    const ValueId d1 = b.dyn_dim(up, 1);
    const ValueId enc = b.binary(
        BinaryOp::IAdd, b.binary(BinaryOp::IMul, d0, b.constant_i32(100)), d1);
    b.set_results({b.cast(CastOp::ToF64, enc)});

    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId mp = b.param(Type::scalar(), false, false);
    const ValueId empty_mat = b.dyn_alloc(
        {b.constant_i32(0), b.constant_i32(3)}, Elem::F64, DynInitKind::Zero);
    const ValueId out = emit_call_udf(b, ufn, {empty_mat}, {Type::scalar()});
    b.target_add(b.binary(BinaryOp::Add, out,
                          b.binary(BinaryOp::Mul, mp, b.constant(0.0))));
    b.set_results({out});
    layout_values(m);

    AdResult ad;
    ad.fwd_fn = mfn;
    InterpRunner runner(m, ad, mfn);
    const double p[1] = {0.0};
    const double lp = runner.forward_double(p);
    check_near(lp, 3.0, 1e-12,
               "empty [0, 3] DynBuf dims preserved across CallUdf");
  }

  // 4. P2 #6 + P2 #7: verifier rejects kMatrixLeaf mismatch, bad law bits,
  // missing udf_bwd_fn, bad role.
  {
    auto expect_bad = [](Module& m, const char* label) {
      VerifyError err;
      check(!verify_module(m, IrStage::High, &err), label);
    };
    // 4a. DynStore kMatrixLeaf mismatch
    {
      Module m;
      Builder b(m);
      b.begin_function(FunctionRole::LogProb);
      Type tm = Type::dyn_mat(Elem::F64);
      Type ta = Type::dyn(2, Elem::F64);
      const ValueId base = b.param(tm, false, false);
      const ValueId y = b.new_value(ta);
      b.emit(OpKind::DynStore, 0,
             {base, b.constant_i32(0), b.constant_i32(0), b.constant(1.0)},
             {y});
      b.set_results({y});
      expect_bad(m, "verifier rejects DynStore kMatrixLeaf mismatch");
    }
    // 4b. CallUdf invalid law bits
    {
      Module m;
      Builder b(m);
      const uint32_t target = b.begin_function(FunctionRole::LogProb);
      m.functions[target].callable_udf = true;
      const ValueId tx = b.param(Type::scalar());
      b.set_results({tx});
      b.begin_function(FunctionRole::LogProb);
      const ValueId x = b.param(Type::scalar());
      const ValueId y = emit_call_udf(b, target, {x}, {Type::scalar()}, 0x80u);
      b.set_results({y});
      expect_bad(m, "verifier rejects CallUdf invalid law bits");
    }
    // 4c. CallUdf kCallUdfCompensated without kCallUdfLp
    {
      Module m;
      Builder b(m);
      const uint32_t target = b.begin_function(FunctionRole::LogProb);
      m.functions[target].callable_udf = true;
      const ValueId tx = b.param(Type::scalar());
      b.set_results({tx});
      b.begin_function(FunctionRole::LogProb);
      const ValueId x = b.param(Type::scalar());
      const ValueId y =
          emit_call_udf(b, target, {x}, {Type::scalar()}, kCallUdfCompensated);
      b.set_results({y});
      expect_bad(m, "verifier rejects CallUdf Compensated without Lp");
    }
    // 4d. CallUdf(Backward) in LogProb role / missing udf_bwd_fn
    {
      Module m;
      Builder b(m);
      const uint32_t target = b.begin_function(FunctionRole::LogProb);
      m.functions[target].callable_udf = true;
      const ValueId tx = b.param(Type::scalar());
      b.set_results({tx});
      b.begin_function(FunctionRole::LogProb);
      const ValueId x = b.param(Type::scalar());
      b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Backward),
             {x, x}, {}, target);
      b.set_results({x});
      expect_bad(
          m,
          "verifier rejects CallUdf(Backward) in LogProb / missing udf_bwd_fn");
    }
  }

  // 5. P2 #8: interrupt polled inside a single activation's loop body!
  {
    Module m;
    Builder b(m);
    const uint32_t ufn = b.begin_function(FunctionRole::LogProb);
    m.functions[ufn].callable_udf = true;
    const ValueId pn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId px = b.param(Type::scalar(Elem::F64), false, false);
    auto acc = b.for_loop(b.constant_i32(1), pn, {px},
                          [&](ValueId, const std::vector<ValueId>& c) {
                            return std::vector<ValueId>{
                                b.binary(BinaryOp::Add, c[0], b.constant(1.0))};
                          });
    b.set_results({acc[0]});
    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId mn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId mx = b.param(Type::scalar(Elem::F64), false, false);
    const ValueId out = emit_call_udf(b, ufn, {mn, mx}, {Type::scalar()});
    b.target_add(out);
    b.set_results({out});
    layout_values(m);
    AdResult ad;
    ad.fwd_fn = mfn;
    InterpRunner runner(m, ad, mfn);
    auto* pool = static_cast<UdfActivationPool*>(runner.frame().udf_ctx);
    int ticks = 0;
    pool->interrupt_check = [&]() { return ++ticks >= 20; };
    bool threw = false;
    try {
      const double p[2] = {500.0, 0.0};
      (void)runner.forward_double(p);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("interrupted") != std::string::npos;
    }
    pool->interrupt_check = nullptr;
    check(threw, "interrupt_check fired inside single activation's loop");
  }
  std::printf("PASS test_r1_regressions\n");
}

void test_r2_regressions() {
  // 1. P1 #1: CallUdfMode::ReadTarget reads cumulative lp_prefix + lp + lp_comp
  //    inside recursive _lp activations without double-counting!
  {
    Module m;
    Builder b(m);
    const uint32_t ufn = b.begin_function(FunctionRole::LogProb);
    m.functions[ufn].callable_udf = true;
    const ValueId pn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId px = b.param(Type::scalar(Elem::F64), true, true);
    b.target_add(px);
    const ValueId cur_t = b.new_value(Type::scalar(Elem::F64));
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::ReadTarget), {},
           {cur_t}, 0, 0, kEffect);
    const ValueId out = b.if_else(
        b.cmp(CmpOp::Le, pn, b.constant_i32(0)),
        [&]() -> std::vector<ValueId> { return {cur_t}; },
        [&]() -> std::vector<ValueId> {
          return {emit_call_udf(
              b, ufn, {b.binary(BinaryOp::ISub, pn, b.constant_i32(1)), px},
              {Type::scalar()}, kCallUdfLp)};
        })[0];
    b.set_results({out});

    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId mn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId mx = b.param(Type::scalar(Elem::F64), true, true);
    b.target_add(b.constant(10.0));  // caller prefix
    const ValueId observed =
        emit_call_udf(b, ufn, {mn, mx}, {Type::scalar()}, kCallUdfLp);
    b.set_results({observed});

    AdOptions opt;
    opt.joint = false;
    opt.run_cleanup = false;
    const AdResult uad = build_reverse_ad(m, ufn, opt);
    m.functions[uad.fwd_fn].callable_udf = true;
    m.functions[uad.fwd_fn].udf_bwd_fn = uad.bwd_fn;
    for (uint32_t i = 0; i < static_cast<uint32_t>(m.num_ops()); ++i) {
      const Op& op = m.op(OpId{i});
      if (op.kind == OpKind::CallUdf && op.aux == ufn &&
          (op.sub == static_cast<uint16_t>(CallUdfMode::Forward) ||
           op.sub == static_cast<uint16_t>(CallUdfMode::Backward)))
        m.set_op_aux(OpId{i}, uad.fwd_fn);
    }
    const AdResult mad = build_reverse_ad(m, mfn, opt);
    layout_values(m);
    VerifyError verr;
    check(verify_module(m, IrStage::Core, &verr),
          ("ReadTarget verify failed: " + verr.message).c_str());

    InterpRunner runner(m, mad, mfn);
    const double p[2] = {5.0, 2.0};  // caller prefix 10 + 6 calls * 2.0 = 22.0
    const double lp = runner.forward(p);
    double observed_target = 0.0;
    runner.read_results(mad.fwd_fn, &observed_target);
    check_near(lp, 22.0, 1e-12, "ReadTarget recursive lp exact");
    check_near(
        observed_target, 22.0, 1e-12,
        "ReadTarget inside base activation observes exact cumulative target()");
  }

  // 2. P1 #2: mid-dispatch byte_limit enforced during a tape-growing loop in
  // ONE activation.
  {
    Module m;
    Builder b(m);
    const uint32_t ufn = b.begin_function(FunctionRole::LogProb);
    m.functions[ufn].callable_udf = true;
    const ValueId pn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId px = b.param(Type::scalar(Elem::F64), false, false);
    auto acc = b.for_loop(
        b.constant_i32(1), pn, {px},
        [&](ValueId, const std::vector<ValueId>& c) {
          const ValueId v = b.binary(BinaryOp::Add, c[0], b.constant(1.0));
          b.emit(OpKind::TapePushF64, 0, {v}, {}, 0, 0, kEffect);
          return std::vector<ValueId>{v};
        });
    b.set_results({acc[0]});
    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId mn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId mx = b.param(Type::scalar(Elem::F64), false, false);
    const ValueId out = emit_call_udf(b, ufn, {mn, mx}, {Type::scalar()});
    b.target_add(out);
    b.set_results({out});
    layout_values(m);
    AdResult ad;
    ad.fwd_fn = mfn;
    InterpRunner runner(m, ad, mfn);
    auto* pool = static_cast<UdfActivationPool*>(runner.frame().udf_ctx);
    pool->byte_limit = 8192;
    bool threw = false;
    try {
      const double p[2] = {5000.0, 0.0};
      (void)runner.forward_double(p);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("memory budget") != std::string::npos;
    }
    pool->byte_limit = kMaxActivationBytes;
    check(threw, "mid-loop tape growth refused cleanly by byte_limit");
  }

  // 3. P2 #4: bit_cap charged in bytes ((bit_cap + 7) / 8), not raw bits.
  {
    UdfActivation a;
    const size_t base = a.approx_bytes();
    a.frame.tape.bit_cap = 8000;
    const size_t with_bits = a.approx_bytes();
    check(with_bits - base == 1000,
          "bit_cap=8000 charges exactly 1000 bytes (not 8000)");
  }
  std::printf("PASS test_r2_regressions\n");
}

void test_r3_read_target_grad() {
  // 1. Standalone: target += x; t = ReadTarget(); target += t  =>  val=2*x,
  // dx=2.0
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar(Elem::F64), true, true);
    b.target_add(x);
    const ValueId t_val = b.new_value(Type::scalar(Elem::F64));
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::ReadTarget), {},
           {t_val}, 0, 0, kEffect);
    b.target_add(t_val);
    b.set_results({t_val});
    const AdResult ad = build_reverse_ad(m, fn, AdOptions{false, false});
    layout_values(m);
    VerifyError verr;
    check(verify_module(m, IrStage::Core, &verr),
          ("ReadTarget standalone verify failed: " + verr.message).c_str());
    InterpRunner runner(m, ad, fn);
    const double p[1] = {3.25};
    double g[1] = {};
    const double lp = runner.gradient(p, 1.0, g);
    check_near(lp, 6.5, 1e-12, "ReadTarget standalone lp == 2*x");
    check_near(g[0], 2.0, 1e-12, "ReadTarget standalone grad dx == 2.0");
  }

  // 2. Through recursive _lp UDF:
  //    caller: target += x; s = f_lp(x); target += s;
  //    f_lp:   target += x; return ReadTarget();
  //    => val = 4*x, dx = 4.0!
  {
    Module m;
    Builder b(m);
    const uint32_t ufn = b.begin_function(FunctionRole::LogProb);
    m.functions[ufn].callable_udf = true;
    const ValueId ux = b.param(Type::scalar(Elem::F64), true, true);
    b.target_add(ux);
    const ValueId ut = b.new_value(Type::scalar(Elem::F64));
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::ReadTarget), {},
           {ut}, 0, 0, kEffect);
    b.set_results({ut});

    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId mx = b.param(Type::scalar(Elem::F64), true, true);
    b.target_add(mx);
    const ValueId s = emit_call_udf(b, ufn, {mx}, {Type::scalar()}, kCallUdfLp);
    b.target_add(s);
    b.set_results({s});

    AdOptions opt;
    opt.joint = false;
    opt.run_cleanup = false;
    const AdResult uad = build_reverse_ad(m, ufn, opt);
    m.functions[uad.fwd_fn].callable_udf = true;
    m.functions[uad.fwd_fn].udf_bwd_fn = uad.bwd_fn;
    for (uint32_t i = 0; i < static_cast<uint32_t>(m.num_ops()); ++i) {
      const Op& op = m.op(OpId{i});
      if (op.kind == OpKind::CallUdf &&
          (op.sub == static_cast<uint16_t>(CallUdfMode::Forward) ||
           op.sub == static_cast<uint16_t>(CallUdfMode::Backward)) &&
          op.aux == ufn)
        m.set_op_aux(OpId{i}, uad.fwd_fn);
    }
    const AdResult mad = build_reverse_ad(m, mfn, opt);
    layout_values(m);
    VerifyError verr;
    check(verify_module(m, IrStage::Core, &verr),
          ("ReadTarget recursive grad verify failed: " + verr.message).c_str());
    InterpRunner runner(m, mad, mfn);
    const double p[1] = {2.5};
    double g[1] = {};
    const double lp = runner.gradient(p, 1.0, g);
    check_near(lp, 10.0, 1e-12, "ReadTarget recursive lp == 4*x");
    check_near(g[0], 4.0, 1e-12, "ReadTarget recursive grad dx == 4.0");
  }
  std::printf("PASS test_r3_read_target_grad\n");
}

void test_trampoline_for_trip_preserved() {
  // Verify the iterative UDF trampoline records the entry trip count for a
  // For loop with kLoopPushTrip even when its lower-bound slot is overwritten
  // inside the loop body (regression check against rereading m.in(pop, 0)).
  Module m;
  Builder b(m);
  const uint32_t ufn = b.begin_function(FunctionRole::LogProb);
  m.functions[ufn].callable_udf = true;
  const ValueId p = b.param(Type::scalar(Elem::F64), true, true);
  const ValueId lo_init = b.constant_i32(2);
  const ValueId hi = b.constant_i32(4);  // entry trip = 3 (i = 2, 3, 4)
  const ValueId acc0 = b.constant(0.0);
  const std::vector<ValueId> out = b.for_loop(
      lo_init, hi, {acc0},
      [&](ValueId iv, const std::vector<ValueId>& c) -> std::vector<ValueId> {
        return {
            b.binary(BinaryOp::Add, c[0],
                     b.binary(BinaryOp::Mul, p, b.cast(CastOp::ToF64, iv)))};
      });
  // Find the For op and mark kLoopPushTrip, then alias lo_init's value slot
  // to an overwritten slot inside the loop via a manual layout test.
  OpId for_oi{};
  for (OpId oi : m.region(m.functions[ufn].body).ops) {
    if (m.op(oi).kind == OpKind::For) {
      for_oi = oi;
      m.set_op_law(oi, kLoopPushTrip);
      break;
    }
  }
  check(for_oi.valid(), "trampoline_for_trip: found For op");
  b.set_results({out[0]});

  const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
  const ValueId mp = b.param(Type::scalar(Elem::F64), true, true);
  const ValueId call_r =
      b.emit1(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward),
              {mp}, Type::scalar(), ufn, 0, kEffect);
  b.target_add(call_r);
  b.set_results({call_r});
  layout_values(m);
  // Force lo_init to share the same frame slot as the induction variable so
  // the loop mutates m.in(for_op, 0) during iteration.
  const ValueId iv_v = m.region(m.op(for_oi), 0).args[0];
  m.val_offset[lo_init.v] = m.val_offset[iv_v.v];

  std::vector<double> vals(static_cast<size_t>(m.n_vals), 0.0);
  std::vector<stanli::KernelCtx> ctxs(m.sites.size() + 1);
  IrFrame frame{};
  frame.vals = vals.data();
  frame.n_vals = static_cast<int64_t>(vals.size());
  frame.pool = m.pool.data();
  frame.ctxs = ctxs.data();
  frame.n_ctxs = static_cast<int64_t>(ctxs.size());
  frame.module = &m;
  vals[m.val_offset[mp.v]] = 1.5;
  UdfActivationPool pool;
  frame.udf_ctx = &pool;
  OpId call_oi{};
  for (OpId oi : m.region(m.functions[mfn].body).ops) {
    if (m.op(oi).kind == OpKind::CallUdf) {
      call_oi = oi;
      break;
    }
  }
  check(call_oi.valid(), "trampoline_for_trip: found CallUdf op");
  const int32_t rc = exec_call_udf_trampoline(m, mfn, frame, call_oi);
  check(rc == 0, "trampoline_for_trip: rc == 0");
  check(!pool.retained.empty(), "trampoline_for_trip: retained activation");
  if (!pool.retained.empty()) {
    const TapeArena& t = pool.retained[0]->frame.tape;
    check(t.trip_top == 1, "trampoline_for_trip: pushed exactly 1 trip");
    check(t.trip_top == 1 && t.trips[0] == 3,
          "trampoline_for_trip: entry trip == 3 even when lo slot overwritten");
  }
  std::printf("PASS test_trampoline_for_trip_preserved\n");
}

void test_native_jit_calludf_matrix() {
  if (!jit_available()) {
    std::printf("SKIP test_native_jit_calludf_matrix (JIT unavailable)\n");
    return;
  }
  JitPolicy force_policy;
  force_policy.mode = JitMode::Force;

  // 1. Verify reachable callable_udf fwd + bwd compile natively into
  // Code::udf_fn
  //    and per-callee fallback works without rejecting the whole module.
  {
    DirectRecModel dm = build_direct_rec(false, false, 0.99);
    // Add an uncalled dummy callable_udf whose n_adj exceeds 32-bit disp.
    Builder b(dm.m);
    const uint32_t huge_fn = b.begin_function(FunctionRole::LogProb);
    dm.m.functions[huge_fn].callable_udf = true;
    const ValueId hp = b.param(Type::scalar(Elem::F64), false, false);
    b.set_results({hp});
    const uint32_t huge_bwd = b.begin_function(FunctionRole::Bwd);
    dm.m.functions[huge_bwd].n_adj = (INT32_MAX / 8) + 1024;
    dm.m.functions[huge_fn].udf_bwd_fn = huge_bwd;
    // Make both huge_fn (Forward) and huge_bwd (Backward) syntactically
    // reachable in dead if(0) branches so enqueue_callees actually discovers
    // huge_bwd and rejects it per-callee without failing the whole module!
    b.set_region(dm.m.functions[dm.main_ad.fwd_fn].body);
    b.if_else(
        b.cmp(CmpOp::Gt, b.constant(0.0), b.constant(1.0)),
        [&]() -> std::vector<ValueId> {
          (void)emit_call_udf(b, huge_fn, {b.constant(0.0)}, {Type::scalar()});
          return {};
        },
        [&]() -> std::vector<ValueId> { return {}; });
    b.set_region(dm.m.functions[dm.main_ad.bwd_fn].body);
    b.if_else(
        b.cmp(CmpOp::Gt, b.constant(0.0), b.constant(1.0)),
        [&]() -> std::vector<ValueId> {
          const ValueId z = b.constant(0.0);
          b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Backward),
                 {z, z}, {}, huge_fn, 0, kEffect | kMayThrow);
          return {};
        },
        [&]() -> std::vector<ValueId> { return {}; });
    layout_values(dm.m);

    JitEntries entries;
    entries.fwd = dm.main_ad.fwd_fn;
    entries.bwd = dm.main_ad.bwd_fn;
    entries.plain = dm.main_fn;
    auto jit =
        JitRunner::compile(dm.m, entries, force_policy, "udf_native_check");
    check(jit && jit->compiled(),
          "JitRunner::compile succeeds despite huge udf n_adj");
    if (jit && jit->compiled()) {
      check(jit->runs_native_udf(dm.udf_fn),
            "reachable callable_udf forward compiled natively");
      check(jit->runs_native_udf(dm.m.functions[dm.udf_fn].udf_bwd_fn),
            "reachable callable_udf backward compiled natively");
      check(jit->runs_native_udf(huge_fn),
            "huge_fn forward still compiled natively");
      check(!jit->runs_native_udf(huge_bwd),
            "huge n_adj udf backward falls back per-callee cleanly");
    }
  }

  // 2. Native <-> fallback seam: A (native) -> B (fallback via 17-elem AdjRead)
  //    -> A (native), verified in both single-sweep and multi_sweep.
  for (bool multi_sweep : {false, true}) {
    Module m;
    Builder b(m);
    const Type vec17 = Type::vec(17);

    const uint32_t a_fn = b.begin_function(FunctionRole::LogProb);
    m.functions[a_fn].callable_udf = true;
    const ValueId an = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId ax = b.param(Type::scalar(Elem::F64), true, true);
    const uint32_t b_fn = b.begin_function(FunctionRole::LogProb);
    m.functions[b_fn].callable_udf = true;
    const ValueId bn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId bx = b.param(Type::scalar(Elem::F64), true, true);

    // A(n, x): if n <= 0 return x; else return x + 0.9 * B(n - 1, x)
    b.set_region(m.functions[a_fn].body);
    {
      const ValueId r = b.if_else(
          b.cmp(CmpOp::Le, an, b.constant_i32(0)),
          [&]() -> std::vector<ValueId> { return {ax}; },
          [&]() -> std::vector<ValueId> {
            const ValueId sub = emit_call_udf(
                b, b_fn, {b.binary(BinaryOp::ISub, an, b.constant_i32(1)), ax},
                {Type::scalar()});
            return {b.binary(BinaryOp::Add, ax,
                             b.binary(BinaryOp::Mul, b.constant(0.9), sub))};
          })[0];
      m.functions[a_fn].results = {r};
    }
    // B(n, x): same recurrence, with bwd_fn forced to decline JIT via
    // 17-element AdjRead (kMaxUnroll == 16).
    b.set_region(m.functions[b_fn].body);
    {
      const ValueId r = b.if_else(
          b.cmp(CmpOp::Le, bn, b.constant_i32(0)),
          [&]() -> std::vector<ValueId> { return {bx}; },
          [&]() -> std::vector<ValueId> {
            const ValueId sub = emit_call_udf(
                b, a_fn, {b.binary(BinaryOp::ISub, bn, b.constant_i32(1)), bx},
                {Type::scalar()});
            return {b.binary(BinaryOp::Add, bx,
                             b.binary(BinaryOp::Mul, b.constant(0.9), sub))};
          })[0];
      m.functions[b_fn].results = {r};
    }

    const uint32_t main_fn = b.begin_function(FunctionRole::LogProb);
    const ValueId mn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId mx = b.param(Type::scalar(Elem::F64), true, true);
    const ValueId out = emit_call_udf(b, a_fn, {mn, mx}, {Type::scalar()});
    b.target_add(out);
    b.set_results({out});

    AdOptions uopt;
    uopt.joint = false;
    uopt.run_cleanup = false;
    const AdResult a_ad = build_reverse_ad(m, a_fn, uopt);
    const AdResult b_ad = build_reverse_ad(m, b_fn, uopt);
    m.functions[a_ad.fwd_fn].callable_udf = true;
    m.functions[a_ad.fwd_fn].udf_bwd_fn = a_ad.bwd_fn;
    m.functions[b_ad.fwd_fn].callable_udf = true;
    m.functions[b_ad.fwd_fn].udf_bwd_fn = b_ad.bwd_fn;
    for (uint32_t i = 0; i < static_cast<uint32_t>(m.num_ops()); ++i) {
      const Op& op = m.op(OpId{i});
      if (op.kind == OpKind::CallUdf) {
        if (op.aux == a_fn)
          m.set_op_aux(OpId{i}, a_ad.fwd_fn);
        else if (op.aux == b_fn)
          m.set_op_aux(OpId{i}, b_ad.fwd_fn);
      }
    }
    // Inject a valid Core guarded kForBlock | kForChunkReduce loop into
    // b_ad.bwd_fn (summing 0.0, declined by veclift's contig check) so A runs
    // natively while B's backward falls back per-callee to the trampoline.
    {
      b.set_region(m.functions[b_ad.bwd_fn].body);
      std::vector<double> zeros(64, 0.0);
      const ValueId arr = b.constant_vec(zeros);
      const ValueId c64 = b.constant_i32(64);
      b.for_loop(b.constant_i32(0), b.constant_i32(127), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   b.if_else(
                       b.cmp(CmpOp::Lt, iv, c64),
                       [&]() {
                         b.target_add(b.extract(arr, {iv}));
                         return std::vector<ValueId>{};
                       },
                       [&]() { return std::vector<ValueId>{}; });
                   return std::vector<ValueId>{};
                 });
      const OpId for_oi = m.region(m.functions[b_ad.bwd_fn].body).ops.back();
      m.set_op_law(for_oi, kForBlock | kForChunkReduce);
    }
    AdOptions mopt;
    mopt.joint = false;
    mopt.run_cleanup = false;
    const AdResult main_ad = build_reverse_ad(m, main_fn, mopt);
    m.functions[main_ad.bwd_fn].multi_sweep = multi_sweep;
    layout_values(m);

    InterpRunner interp(m, main_ad, main_fn);
    InterpRunner jitted(m, main_ad, main_fn);
    JitEntries entries;
    entries.fwd = main_ad.fwd_fn;
    entries.bwd = main_ad.bwd_fn;
    entries.plain = main_fn;
    auto jit = JitRunner::compile(m, entries, force_policy, "mixed_fallback");
    check(jit && jit->compiled(), "mixed fallback JitRunner compiled");
    if (jit && jit->compiled()) {
      check(jit->runs_native_udf(a_ad.fwd_fn), "A_fwd compiled natively");
      check(jit->runs_native_udf(a_ad.bwd_fn), "A_bwd compiled natively");
      check(jit->runs_native_udf(b_ad.fwd_fn), "B_fwd compiled natively");
      check(!jit->runs_native_udf(b_ad.bwd_fn),
            "B_bwd fell back per-callee cleanly");
      jitted.set_jit(jit);
    }

    for (int depth : {5, 63, 64, 65, 80}) {
      const double p[2] = {static_cast<double>(depth), 1.75};
      double gi[2] = {}, gj[2] = {};
      const double lpi = interp.gradient(p, 1.0, gi);
      const double lpj = jitted.gradient(p, 1.0, gj);
      check(lpi == lpj, "mixed native<->fallback lp bit-exact");
      check(gi[1] == gj[1], "mixed native<->fallback grad bit-exact");
      const auto* jpool =
          static_cast<const UdfActivationPool*>(jitted.frame().udf_ctx);
      check(jpool && jpool->active_depth == 0 && jpool->active_stack.empty(),
            "mixed native<->fallback restores active_depth");
    }
  }

  // 3. multi_sweep rejection inside native child (depth 10) AND inside
  //    trampoline child (depth 75 beneath native depth 0..63): zero UAF,
  //    exact exception, pool clean, subsequent eval succeeds!
  {
    Module m;
    Builder b(m);
    const uint32_t ufn = b.begin_function(FunctionRole::LogProb);
    m.functions[ufn].callable_udf = true;
    const ValueId pn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId px = b.param(Type::scalar(Elem::F64), true, true);
    const ValueId r = b.if_else(
        b.cmp(CmpOp::Le, pn, b.constant_i32(0)),
        [&]() -> std::vector<ValueId> { return {px}; },
        [&]() -> std::vector<ValueId> {
          const ValueId sub = emit_call_udf(
              b, ufn, {b.binary(BinaryOp::ISub, pn, b.constant_i32(1)), px},
              {Type::scalar()});
          return {b.binary(BinaryOp::Add, px, sub)};
        })[0];
    b.set_results({r});
    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId mn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId mx = b.param(Type::scalar(Elem::F64), true, true);
    const ValueId out = emit_call_udf(b, ufn, {mn, mx}, {Type::scalar()});
    b.target_add(out);
    b.set_results({out});

    AdOptions opt;
    opt.joint = false;
    opt.run_cleanup = false;
    const AdResult uad = build_reverse_ad(m, ufn, opt);
    m.functions[uad.fwd_fn].callable_udf = true;
    m.functions[uad.fwd_fn].udf_bwd_fn = uad.bwd_fn;
    for (uint32_t i = 0; i < static_cast<uint32_t>(m.num_ops()); ++i) {
      const Op& op = m.op(OpId{i});
      if (op.kind == OpKind::CallUdf && op.aux == ufn)
        m.set_op_aux(OpId{i}, uad.fwd_fn);
    }
    const AdResult mad = build_reverse_ad(m, mfn, opt);
    m.functions[mad.bwd_fn].multi_sweep = true;
    layout_values(m);

    InterpRunner jitted(m, mad, mfn);
    JitEntries entries;
    entries.fwd = mad.fwd_fn;
    entries.bwd = mad.bwd_fn;
    entries.plain = mfn;
    JitPolicy policy;
    policy.mode = JitMode::Force;
    auto jit = JitRunner::compile(m, entries, policy, "ms_unwind");
    check(jit && jit->compiled(), "ms_unwind compiled");
    check(jit && jit->runs_native_udf(uad.fwd_fn) &&
              jit->runs_native_udf(uad.bwd_fn),
          "ms_unwind udf fwd/bwd compiled natively");
    jitted.set_jit(jit);
    auto* pool = static_cast<UdfActivationPool*>(jitted.frame().udf_ctx);

    for (int depth : {10, 75}) {
      const double p[2] = {static_cast<double>(depth), 2.0};
      (void)jitted.forward(p);
      check(pool->retained_count() == static_cast<size_t>(depth + 1),
            "multi_sweep forward retained exact depth");
      // Trip interrupt inside backward (depth 10 = native, depth 75 =
      // trampoline beneath 64 native parents borrowed from pool.retained!).
      int ticks = 0;
      const int trigger = depth == 10 ? 5 : 70;
      pool->interrupt_check = [&]() { return ++ticks >= trigger; };
      bool threw = false;
      try {
        double g[2] = {};
        jitted.backward(g);
      } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("interrupted") != std::string::npos;
      }
      pool->interrupt_check = nullptr;
      check(threw, "multi_sweep backward interrupt threw cleanly");
      check(pool->active_depth == 0 && pool->active_stack.empty(),
            "multi_sweep unwind restored active_depth/active_stack");
      check(pool->retained_count() == 0 &&
                pool->live_bytes == pool->free_list_bytes(),
            "multi_sweep unwind freed retained only at outermost exit");
      // Subsequent eval must succeed cleanly.
      double g[2] = {};
      const double lp = jitted.gradient(p, 1.0, g);
      check_near(lp, 2.0 * (depth + 1), 1e-12,
                 "post-multi_sweep-unwind eval lp exact");
      check_near(g[1], static_cast<double>(depth + 1), 1e-12,
                 "post-multi_sweep-unwind eval grad exact");
    }
  }

  // 4. Asymmetric activation reuse with an actual CallKernel + adj growth:
  //    eval 1 runs small_fn (sets ctx_bound), eval 2 reuses that exact
  //    activation for big_fn (growing/reallocating adj to 4096), eval 3 reuses
  //    that exact grown activation for small_fn (verifying ctx_bound = 0
  //    prevents stale ctx.in_adj pointers!).
  {
    static auto sq_fwd = [](stanli::KernelCtx& ctx) {
      const double x = ctx.in[0].data[0];
      ctx.out.data[0] = x * x;
    };
    static auto sq_bwd = [](stanli::KernelCtx& ctx) {
      const double x = ctx.in[0].data[0];
      if (ctx.in_adj[0].data) ctx.in_adj[0].data[0] += 2.0 * x * ctx.out_adj;
    };
    Module m;
    Builder b(m);
    KernelSite site;
    site.forward = sq_fwd;
    site.backward = sq_bwd;
    site.n_in = 1;
    site.out_len = 1;
    site.in_len = {1};
    site.adjoint_mask = 1;
    site.may_throw = false;
    const uint32_t sid = b.add_site(std::move(site));

    const uint32_t small_fn = b.begin_function(FunctionRole::LogProb);
    m.functions[small_fn].callable_udf = true;
    const ValueId sx = b.param(Type::scalar(Elem::F64), true, true);
    const ValueId sy = b.call_kernel(sid, {sx}, {Type::scalar(Elem::F64)})[0];
    b.target_add(sy);
    b.set_results({sy});

    const uint32_t big_fn = b.begin_function(FunctionRole::LogProb);
    m.functions[big_fn].callable_udf = true;
    const ValueId bx = b.param(Type::scalar(Elem::F64), true, true);
    ValueId acc = bx;
    for (int i = 0; i < 64; ++i)
      acc = b.binary(BinaryOp::Add, acc,
                     b.binary(BinaryOp::Mul, bx, b.constant(0.01)));
    b.set_results({acc});

    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId mflag = b.param(Type::scalar(Elem::F64), false, false);
    const ValueId mx = b.param(Type::scalar(Elem::F64), true, true);
    const ValueId mr = b.if_else(
        b.cmp(CmpOp::Lt, mflag, b.constant(0.5)),
        [&]() -> std::vector<ValueId> {
          return {
              emit_call_udf(b, small_fn, {mx}, {Type::scalar()}, kCallUdfLp)};
        },
        [&]() -> std::vector<ValueId> {
          return {emit_call_udf(b, big_fn, {mx}, {Type::scalar()})};
        })[0];
    b.target_add(mr);
    b.set_results({mr});

    AdOptions opt;
    opt.joint = false;
    opt.run_cleanup = false;
    const AdResult sad = build_reverse_ad(m, small_fn, opt);
    const AdResult bad = build_reverse_ad(m, big_fn, opt);
    m.functions[sad.fwd_fn].callable_udf = true;
    m.functions[sad.fwd_fn].udf_bwd_fn = sad.bwd_fn;
    m.functions[bad.fwd_fn].callable_udf = true;
    m.functions[bad.fwd_fn].udf_bwd_fn = bad.bwd_fn;
    // Force big_fn's backward to allocate a much larger adj vector than small.
    m.functions[bad.bwd_fn].n_adj =
        std::max<int64_t>(m.functions[bad.bwd_fn].n_adj, 4096);
    for (uint32_t i = 0; i < static_cast<uint32_t>(m.num_ops()); ++i) {
      const Op& op = m.op(OpId{i});
      if (op.kind == OpKind::CallUdf) {
        if (op.aux == small_fn)
          m.set_op_aux(OpId{i}, sad.fwd_fn);
        else if (op.aux == big_fn)
          m.set_op_aux(OpId{i}, bad.fwd_fn);
      }
    }
    const AdResult mad = build_reverse_ad(m, mfn, opt);
    layout_values(m);

    InterpRunner interp(m, mad, mfn);
    InterpRunner jitted(m, mad, mfn);
    JitEntries entries;
    entries.fwd = mad.fwd_fn;
    entries.bwd = mad.bwd_fn;
    entries.plain = mfn;
    auto jit = JitRunner::compile(m, entries, force_policy, "adj_reuse");
    check(jit && jit->compiled(), "adj_reuse compiled");
    check(jit && jit->runs_native_udf(sad.fwd_fn) &&
              jit->runs_native_udf(sad.bwd_fn) &&
              jit->runs_native_udf(bad.fwd_fn) &&
              jit->runs_native_udf(bad.bwd_fn),
          "adj_reuse udf fwd/bwd compiled natively");
    jitted.set_jit(jit);
    auto* jpool = static_cast<UdfActivationPool*>(jitted.frame().udf_ctx);
    const double seq[3][2] = {{0.0, 1.5}, {1.0, 1.5}, {0.0, 2.25}};
    for (const auto& p : seq) {
      double gi[2] = {}, gj[2] = {};
      const double lpi = interp.gradient(p, 1.0, gi);
      const double lpj = jitted.gradient(p, 1.0, gj);
      check(lpi == lpj, "adj growth reuse lp bit-exact");
      check(gi[1] == gj[1], "adj growth reuse grad bit-exact");
      check(jpool && jpool->free_list.size() == 1 && jpool->retained.empty(),
            "adj growth reuse recycled the single activation");
    }
  }

  // 5. Inline ReadTarget exact left-associative (lp_prefix + lp) + lp_comp
  //    under JIT: with lp_prefix = 1e16, TargetAdd(-1e16) + compensated
  //    TargetAdd(1.0) produces lp = -1e16, lp_comp = 1.0, so ReadTarget MUST
  //    compute (1e16 + (-1e16)) + 1.0 == 1.0 (NOT 0.0!).
  {
    Module m;
    Builder b(m);
    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId c_neg = b.constant(-1e16);
    const ValueId c_one = b.constant(1.0);
    b.emit(OpKind::TargetAdd, 0, {c_neg}, {}, 0, 0, kEffect);
    b.emit(OpKind::TargetAdd, 0, {c_one}, {}, 0, 0, kEffect | kCompensated);
    const ValueId out = b.new_value(Type::scalar(Elem::F64));
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::ReadTarget), {},
           {out}, 0, 0, kEffect);
    b.set_results({out});
    layout_values(m);

    JitEntries entries;
    entries.fwd = mfn;
    auto jit =
        JitRunner::compile(m, entries, force_policy, "read_target_assoc");
    check(jit && jit->compiled(), "read_target_assoc compiled");

    std::vector<double> vals_i(static_cast<size_t>(m.n_vals), 0.0);
    std::vector<double> vals_j(static_cast<size_t>(m.n_vals), 0.0);
    IrFrame fi{};
    fi.vals = vals_i.data();
    fi.n_vals = static_cast<int64_t>(vals_i.size());
    fi.module = &m;
    fi.lp_prefix = 1e16;
    IrFrame fj{};
    fj.vals = vals_j.data();
    fj.n_vals = static_cast<int64_t>(vals_j.size());
    fj.module = &m;
    fj.lp_prefix = 1e16;
    check(interpret(m, mfn, fi) == 0, "read_target_assoc interp rc == 0");
    check(jit->run(m, mfn, fj) == 0, "read_target_assoc jit rc == 0");
    check(vals_j[m.val_offset[out.v]] == 1.0 &&
              vals_j[m.val_offset[out.v]] == vals_i[m.val_offset[out.v]],
          "inline ReadTarget preserves (lp_prefix + lp) + lp_comp == 1.0");
  }

  // 6. Allocation & interruption inside a NON-recursive native callee.
  {
    // 6a: TapePushF64 growth refused by byte_limit.
    Module m;
    Builder b(m);
    const uint32_t ufn = b.begin_function(FunctionRole::LogProb);
    m.functions[ufn].callable_udf = true;
    const ValueId pn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId px = b.param(Type::scalar(Elem::F64), false, false);
    auto acc = b.for_loop(
        b.constant_i32(1), pn, {px},
        [&](ValueId, const std::vector<ValueId>& c) {
          const ValueId v = b.binary(BinaryOp::Add, c[0], b.constant(1.0));
          b.emit(OpKind::TapePushF64, 0, {v}, {}, 0, 0, kEffect);
          return std::vector<ValueId>{v};
        });
    b.set_results({acc[0]});
    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId mn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId mx = b.param(Type::scalar(Elem::F64), false, false);
    const ValueId out = emit_call_udf(b, ufn, {mn, mx}, {Type::scalar()});
    b.target_add(out);
    b.set_results({out});
    layout_values(m);

    AdResult ad;
    ad.fwd_fn = mfn;
    InterpRunner jitted(m, ad, mfn);
    JitEntries entries;
    entries.fwd = mfn;
    JitPolicy policy;
    policy.mode = JitMode::Force;
    auto jit = JitRunner::compile(m, entries, policy, "nonrec_tape");
    check(jit && jit->compiled() && jit->runs_native_udf(ufn),
          "nonrec_tape udf compiled natively");
    jitted.set_jit(jit);
    auto* pool = static_cast<UdfActivationPool*>(jitted.frame().udf_ctx);
    pool->byte_limit = 8192;
    bool threw_mem = false;
    try {
      const double p[2] = {5000.0, 0.0};
      (void)jitted.forward_double(p);
    } catch (const std::runtime_error& e) {
      threw_mem =
          std::string(e.what()).find("memory budget") != std::string::npos;
    }
    pool->byte_limit = kMaxActivationBytes;
    check(threw_mem, "non-recursive native callee tape growth hits byte_limit");
    check(pool->active_depth == 0 && pool->active_stack.empty(),
          "non-recursive tape failure restores active_depth");

    // 6b: Pure scalar For loop (zero tape/dyn/CallUdf) interrupted by
    //     interrupt_check via h_udf_poll every 64 iterations!
    Module m2;
    Builder b2(m2);
    const uint32_t ufn2 = b2.begin_function(FunctionRole::LogProb);
    m2.functions[ufn2].callable_udf = true;
    const ValueId pn2 = b2.param(Type::scalar(Elem::I32), false, false);
    const ValueId px2 = b2.param(Type::scalar(Elem::F64), false, false);
    auto acc2 = b2.for_loop(b2.constant_i32(1), pn2, {px2},
                            [&](ValueId, const std::vector<ValueId>& c) {
                              return std::vector<ValueId>{b2.binary(
                                  BinaryOp::Add, c[0], b2.constant(1.0))};
                            });
    b2.set_results({acc2[0]});
    const uint32_t mfn2 = b2.begin_function(FunctionRole::LogProb);
    const ValueId mn2 = b2.param(Type::scalar(Elem::I32), false, false);
    const ValueId mx2 = b2.param(Type::scalar(Elem::F64), false, false);
    const ValueId out2 = emit_call_udf(b2, ufn2, {mn2, mx2}, {Type::scalar()});
    b2.target_add(out2);
    b2.set_results({out2});
    layout_values(m2);
    AdResult ad2;
    ad2.fwd_fn = mfn2;
    InterpRunner jitted2(m2, ad2, mfn2);
    JitEntries entries2;
    entries2.fwd = mfn2;
    auto jit2 = JitRunner::compile(m2, entries2, policy, "nonrec_scalar_poll");
    check(jit2 && jit2->compiled() && jit2->runs_native_udf(ufn2),
          "nonrec_scalar_poll udf compiled natively");
    jitted2.set_jit(jit2);
    auto* pool2 = static_cast<UdfActivationPool*>(jitted2.frame().udf_ctx);
    int polls = 0;
    pool2->interrupt_check = [&]() { return ++polls >= 3; };
    bool threw_int = false;
    try {
      const double p[2] = {5000.0, 0.0};
      (void)jitted2.forward_double(p);
    } catch (const std::runtime_error& e) {
      threw_int =
          std::string(e.what()).find("interrupted") != std::string::npos;
    }
    pool2->interrupt_check = nullptr;
    check(threw_int, "non-recursive native scalar loop hits interrupt_check");
    check(pool2->active_depth == 0 && pool2->active_stack.empty(),
          "non-recursive scalar interrupt restores active_depth");

    // 6c: Block-lowered For loop (kForBlock) inside a non-recursive native
    //     callee interrupted mid-loop by h_udf_poll inside BlockGen::full_head.
    //     1024 iterations = 16 full 64-lane blocks; tripping at bpolls == 5
    //     cannot be satisfied by entry + pre-block + post-return alone (max 3).
    Module m3;
    Builder b3(m3);
    const uint32_t ufn3 = b3.begin_function(FunctionRole::LogProb);
    m3.functions[ufn3].callable_udf = true;
    const ValueId pn3 = b3.param(Type::scalar(Elem::I32), false, false);
    std::vector<double> ones(1024, 1.0);
    const ValueId arr3 = b3.constant_vec(ones);
    b3.for_loop(b3.constant_i32(0), pn3, {},
                [&](ValueId iv, const std::vector<ValueId>&) {
                  b3.target_add(b3.extract(arr3, {iv}));
                  return std::vector<ValueId>{};
                });
    const OpId for3 = m3.region(m3.functions[ufn3].body).ops.back();
    m3.set_op_law(for3, kForBlock | kForChunkReduce);
    b3.set_results({b3.constant(0.0)});
    const uint32_t mfn3 = b3.begin_function(FunctionRole::LogProb);
    const ValueId mn3 = b3.param(Type::scalar(Elem::I32), false, false);
    const ValueId out3 =
        emit_call_udf(b3, ufn3, {mn3}, {Type::scalar()}, kCallUdfLp);
    b3.set_results({out3});
    layout_values(m3);
    AdResult ad3;
    ad3.fwd_fn = mfn3;
    InterpRunner jitted3(m3, ad3, mfn3);
    JitEntries entries3;
    entries3.fwd = mfn3;
    auto jit3 = JitRunner::compile(m3, entries3, policy, "nonrec_block_poll");
    check(jit3 && jit3->compiled() && jit3->runs_native_udf(ufn3),
          "nonrec_block_poll udf compiled natively (kForChunkReduce requires "
          "lower_block_for)");
    jitted3.set_jit(jit3);
    auto* pool3 = static_cast<UdfActivationPool*>(jitted3.frame().udf_ctx);
    int bpolls = 0;
    pool3->interrupt_check = [&]() { return ++bpolls >= 5; };
    bool threw_bint = false;
    try {
      const double p3[1] = {1023.0};
      (void)jitted3.forward_double(p3);
    } catch (const std::runtime_error& e) {
      threw_bint =
          std::string(e.what()).find("interrupted") != std::string::npos;
    }
    pool3->interrupt_check = nullptr;
    check(threw_bint, "non-recursive native block loop hits interrupt_check");
    check(bpolls == 5,
          "block loop interrupted mid-loop inside full_head (bpolls == 5)");
    check(pool3->active_depth == 0 && pool3->active_stack.empty(),
          "non-recursive block interrupt restores active_depth");

    // 6d: Native UDF block loop needing >32 KiB heap scratch (h_block_bank):
    //     must succeed using UdfActivation::op_cache and enforce byte_limit.
    Module m4;
    Builder b4(m4);
    const uint32_t ufn4 = b4.begin_function(FunctionRole::LogProb);
    m4.functions[ufn4].callable_udf = true;
    const ValueId pn4 = b4.param(Type::scalar(Elem::I32), false, false);
    const ValueId px4 = b4.param(Type::scalar(Elem::F64), false, false);
    std::vector<double> vals4(128, 1.0);
    for (size_t i = 0; i < vals4.size(); ++i)
      vals4[i] = 0.01 * static_cast<double>(i + 1);
    const ValueId arr4 = b4.constant_vec(vals4);
    b4.for_loop(
        b4.constant_i32(0), pn4, {},
        [&](ValueId iv, const std::vector<ValueId>&) {
          const ValueId base = b4.extract(arr4, {iv});
          // Keep >64 distinct live vector intermediates across the
          // block so the tile bank exceeds kStackBankBytes (32 KiB).
          std::vector<ValueId> terms;
          terms.reserve(72);
          ValueId cur = base;
          for (int k = 0; k < 72; ++k) {
            const ValueId t = b4.binary(
                BinaryOp::Add, cur,
                b4.binary(BinaryOp::Mul, px4, b4.constant(0.001 * (k + 1))));
            terms.push_back(t);
            cur = b4.unary(UnaryOp::Exp, t);
          }
          ValueId s = terms[0];
          for (size_t k = 1; k < terms.size(); ++k)
            s = b4.binary(BinaryOp::Add, s, terms[k]);
          b4.target_add(s);
          return std::vector<ValueId>{};
        });
    const OpId for4 = m4.region(m4.functions[ufn4].body).ops.back();
    m4.set_op_law(for4, kForBlock);
    b4.set_results({b4.constant(0.0)});
    const uint32_t mfn4 = b4.begin_function(FunctionRole::LogProb);
    const ValueId mn4 = b4.param(Type::scalar(Elem::I32), false, false);
    const ValueId mx4 = b4.param(Type::scalar(Elem::F64), false, false);
    const ValueId out4 =
        emit_call_udf(b4, ufn4, {mn4, mx4}, {Type::scalar()}, kCallUdfLp);
    b4.set_results({out4});
    layout_values(m4);
    AdResult ad4;
    ad4.fwd_fn = mfn4;
    InterpRunner interp4(m4, ad4, mfn4);
    InterpRunner jitted4(m4, ad4, mfn4);
    JitEntries entries4;
    entries4.fwd = mfn4;
    auto jit4 = JitRunner::compile(m4, entries4, policy, "udf_heap_bank");
    check(jit4 && jit4->compiled() && jit4->runs_native_udf(ufn4),
          "udf_heap_bank compiled natively");
    jitted4.set_jit(jit4);
    const double p4[2] = {127.0, 0.05};
    const double lpi4 = interp4.forward_double(p4);
    const double lpj4 = jitted4.forward_double(p4);
    check(lpi4 == lpj4, "native UDF >32 KiB h_block_bank lp bit-exact");
    // Enforce byte_limit against heap tile bank on a fresh runner.
    InterpRunner jitted4_lim(m4, ad4, mfn4);
    jitted4_lim.set_jit(jit4);
    auto* pool4 = static_cast<UdfActivationPool*>(jitted4_lim.frame().udf_ctx);
    pool4->byte_limit = 16384;
    bool threw_bank = false;
    try {
      (void)jitted4_lim.forward_double(p4);
    } catch (const std::runtime_error& e) {
      threw_bank =
          std::string(e.what()).find("memory budget") != std::string::npos;
    }
    pool4->byte_limit = kMaxActivationBytes;
    check(threw_bank, "native UDF >32 KiB h_block_bank enforces byte_limit");
    check(pool4->active_depth == 0 && pool4->active_stack.empty(),
          "udf_heap_bank failure restores active_depth");
  }

  // 7. Bare IrFrame (udf_ctx == nullptr) invoking native CallUdf to depth 80:
  //    binds a single local pool across native depths 0..63 and trampoline
  //    depths 64..79.
  {
    DirectRecModel dm = build_direct_rec(false, false, 0.99);
    layout_values(dm.m);
    JitEntries entries;
    entries.fwd = dm.main_ad.fwd_fn;
    auto jit = JitRunner::compile(dm.m, entries, force_policy, "bare_frame");
    check(jit && jit->compiled() && jit->runs_native_udf(dm.udf_fn),
          "bare frame model and udf compiled natively");
    if (jit && jit->compiled()) {
      std::vector<double> vals(static_cast<size_t>(dm.m.n_vals), 0.0);
      IrFrame frame{};
      frame.vals = vals.data();
      frame.n_vals = static_cast<int64_t>(vals.size());
      frame.pool = dm.m.pool.data();
      frame.module = &dm.m;
      frame.udf_ctx = nullptr;  // bare frame!
      const auto& params = dm.m.functions[dm.main_ad.fwd_fn].params;
      vals[dm.m.val_offset[params[0].v]] = 80.0;
      vals[dm.m.val_offset[params[1].v]] = 1.25;
      const int32_t rc = jit->run(dm.m, dm.main_ad.fwd_fn, frame);
      check(rc == 0, "bare frame native CallUdf depth 80 succeeded");
      check(frame.udf_ctx == nullptr,
            "bare frame udf_ctx restored to nullptr on exit");
      check_near(frame.lp, 1.25 * geom_sum(80, 0.99), 1e-9,
                 "bare frame native CallUdf depth 80 lp exact");
    }
  }

  // 8. Nested compensated target() (kCallUdfLp | kCallUdfCompensated) under
  //    JIT matches interpreter bit-for-bit across depths 63/64/65.
  {
    Module m;
    Builder b(m);
    const uint32_t ufn = b.begin_function(FunctionRole::LogProb);
    m.functions[ufn].callable_udf = true;
    const ValueId pn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId px = b.param(Type::scalar(Elem::F64), true, true);
    b.target_add(px);
    const ValueId cur_t = b.new_value(Type::scalar(Elem::F64));
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::ReadTarget), {},
           {cur_t}, 0, 0, kEffect);
    const ValueId out = b.if_else(
        b.cmp(CmpOp::Le, pn, b.constant_i32(0)),
        [&]() -> std::vector<ValueId> { return {cur_t}; },
        [&]() -> std::vector<ValueId> {
          return {emit_call_udf(
              b, ufn, {b.binary(BinaryOp::ISub, pn, b.constant_i32(1)), px},
              {Type::scalar()}, kCallUdfLp | kCallUdfCompensated)};
        })[0];
    b.set_results({out});

    const uint32_t mfn = b.begin_function(FunctionRole::LogProb);
    const ValueId mn = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId mx = b.param(Type::scalar(Elem::F64), true, true);
    b.target_add(b.constant(1e16));
    const ValueId observed = emit_call_udf(b, ufn, {mn, mx}, {Type::scalar()},
                                           kCallUdfLp | kCallUdfCompensated);
    b.target_add(b.constant(-1e16));
    b.target_add(observed);  // ensure observed is seeded in reverse too
    b.set_results({observed});

    AdOptions opt;
    opt.joint = false;
    opt.run_cleanup = false;
    const AdResult uad = build_reverse_ad(m, ufn, opt);
    m.functions[uad.fwd_fn].callable_udf = true;
    m.functions[uad.fwd_fn].udf_bwd_fn = uad.bwd_fn;
    for (uint32_t i = 0; i < static_cast<uint32_t>(m.num_ops()); ++i) {
      const Op& op = m.op(OpId{i});
      if (op.kind == OpKind::CallUdf && op.aux == ufn &&
          (op.sub == static_cast<uint16_t>(CallUdfMode::Forward) ||
           op.sub == static_cast<uint16_t>(CallUdfMode::Backward)))
        m.set_op_aux(OpId{i}, uad.fwd_fn);
    }
    const AdResult mad = build_reverse_ad(m, mfn, opt);
    layout_values(m);

    for (bool multi_sweep : {false, true}) {
      m.functions[mad.bwd_fn].multi_sweep = multi_sweep;
      InterpRunner interp(m, mad, mfn);
      InterpRunner jitted(m, mad, mfn);
      JitEntries entries;
      entries.fwd = mad.fwd_fn;
      entries.bwd = mad.bwd_fn;
      entries.plain = mfn;
      auto jit = JitRunner::compile(m, entries, force_policy, "comp_target");
      check(jit && jit->compiled() && jit->runs_native_udf(uad.fwd_fn) &&
                jit->runs_native_udf(uad.bwd_fn),
            "nested compensated target() udf fwd/bwd compiled natively");
      if (jit && jit->compiled()) jitted.set_jit(jit);
      for (int depth : {63, 64, 65}) {
        const double p[2] = {static_cast<double>(depth), 1.0};
        const int sweeps = multi_sweep ? 2 : 1;
        for (int sw = 0; sw < sweeps; ++sw) {
          double gi[2] = {}, gj[2] = {};
          double obs_i = 0.0, obs_j = 0.0;
          double lpi = 0.0, lpj = 0.0;
          if (multi_sweep && sw > 0) {
            lpi = interp.forward(p);
            lpj = jitted.forward(p);
            interp.read_results(mad.fwd_fn, &obs_i);
            jitted.read_results(mad.fwd_fn, &obs_j);
            interp.backward(gi);
            jitted.backward(gj);
            // Second sweep rewinds cursor and replays exact same activations.
            auto* ip = static_cast<UdfActivationPool*>(interp.frame().udf_ctx);
            auto* jp = static_cast<UdfActivationPool*>(jitted.frame().udf_ctx);
            ip->rewind_cursor();
            jp->rewind_cursor();
            double gi2[2] = {}, gj2[2] = {};
            interp.backward(gi2);
            jitted.backward(gj2);
            check(gi2[1] == gj2[1] && gi2[1] == gi[1],
                  "nested compensated target() multi_sweep replay bit-exact");
          } else {
            lpi = interp.gradient(p, 1.0, gi);
            lpj = jitted.gradient(p, 1.0, gj);
            interp.read_results(mad.fwd_fn, &obs_i);
            jitted.read_results(mad.fwd_fn, &obs_j);
          }
          check(lpi == lpj, "nested compensated target() lp bit-exact");
          check(obs_i == obs_j,
                "nested compensated target() observed bit-exact");
          check(gi[1] == gj[1], "nested compensated target() grad bit-exact");
          check_near(lpj, 1e16 + 2.0 * static_cast<double>(depth + 1), 1e-12,
                     "nested compensated target() preserves small sum");
          check_near(gi[1], 2.0 * static_cast<double>(depth + 1), 1e-12,
                     "nested compensated target() grad includes observed");
        }
      }
    }
  }
  std::printf("PASS test_native_jit_calludf_matrix\n");
}

void test_concurrent_shared_program_and_depth_recovery() {
  // 1. Concurrent 8-runner shared-program test: one immutable Module + one
  //    compiled JitRunner shared across 8 threads with distinct parameters,
  //    depths, interrupt schedules, and tight depth limits (zero cross-runner
  //    pool or adjoint contamination under TSan).
  {
    DirectRecModel dm = build_direct_rec(false, true, 0.99);
    std::shared_ptr<const JitRunner> shared_jit;
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries entries;
      entries.fwd = dm.main_ad.fwd_fn;
      entries.bwd = dm.main_ad.bwd_fn;
      entries.plain = dm.main_fn;
      shared_jit =
          JitRunner::compile(dm.m, entries, pol, "udf_concurrent_shared");
      check(shared_jit && shared_jit->compiled(),
            "concurrent shared_jit compiled");
    }

    std::atomic<int> thread_fails{0};
    std::vector<std::thread> threads;
    threads.reserve(8);
    for (int tid = 0; tid < 8; ++tid) {
      threads.emplace_back([&, tid]() {
        InterpRunner runner(dm.m, dm.main_ad, dm.main_fn);
        if (shared_jit && shared_jit->compiled() && (tid % 2 == 0))
          runner.set_jit(shared_jit);
        auto* pool = static_cast<UdfActivationPool*>(runner.frame().udf_ctx);

        // Threads 0 & 4: trigger an interrupt mid-recursion, then clear and
        // confirm the same runner recovers with exact value + grad.
        if (tid == 0 || tid == 4) {
          static thread_local int ticks = 0;
          ticks = 0;
          pool->interrupt_check = +[]() -> bool { return ++ticks > 15; };
          bool threw_int = false;
          try {
            const double p[2] = {120.0, 1.5 + 0.1 * tid};
            double g[2] = {};
            (void)runner.gradient(p, 1.0, g);
          } catch (const std::runtime_error& e) {
            threw_int =
                std::string(e.what()).find("interrupted") != std::string::npos;
          }
          pool->interrupt_check = nullptr;
          if (!threw_int) thread_fails.fetch_add(1);
        }

        // Threads 1 & 5: hit a tight depth_limit, catch, restore, then run.
        if (tid == 1 || tid == 5) {
          pool->depth_limit = 20;
          bool threw_depth = false;
          try {
            const double p[2] = {30.0, 0.75 + 0.1 * tid};
            double g[2] = {};
            (void)runner.gradient(p, 1.0, g);
          } catch (const std::runtime_error& e) {
            threw_depth =
                std::string(e.what()).find("depth limit") != std::string::npos;
          }
          pool->depth_limit = kMaxUdfDepth;
          if (!threw_depth) thread_fails.fetch_add(1);
        }

        // All 8 threads run 12 evaluations at distinct depths & parameters.
        for (int iter = 0; iter < 12; ++iter) {
          const int depth = 15 + tid * 7 + (iter % 5) * 3;
          const double x = 0.5 + 0.25 * tid + 0.05 * iter;
          const double p[2] = {static_cast<double>(depth), x};
          double g[2] = {};
          const double lp = runner.gradient(p, 1.0, g);
          // use_target_add=true adds px at each of the (depth + 1) activations.
          const double want_lp = static_cast<double>(depth + 1) * x;
          const double want_dx = static_cast<double>(depth + 1);
          if (!(std::fabs(lp - want_lp) <=
                1e-11 * std::max(1.0, std::fabs(want_lp))) ||
              !(std::fabs(g[1] - want_dx) <=
                1e-11 * std::max(1.0, std::fabs(want_dx)))) {
            thread_fails.fetch_add(1);
          }
        }
      });
    }
    for (auto& th : threads) th.join();
    check(thread_fails.load() == 0,
          "8-thread concurrent shared-program UDF recursion zero failures");
  }

  // 2. Depth-65 throw -> depth-63 retry -> reverse with non-unit seed on one
  //    reused runner (both pure interp and forced native JIT).
  {
    DirectRecModel dm = build_direct_rec(false, false, 0.99);
    std::shared_ptr<const JitRunner> jit;
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries entries;
      entries.fwd = dm.main_ad.fwd_fn;
      entries.bwd = dm.main_ad.bwd_fn;
      entries.plain = dm.main_fn;
      jit = JitRunner::compile(dm.m, entries, pol, "udf_depth65_retry");
      check(jit && jit->compiled(), "depth65 retry JIT compiled");
    }
    for (bool use_jit : {false, true}) {
      if (use_jit && !(jit && jit->compiled())) continue;
      InterpRunner runner(dm.m, dm.main_ad, dm.main_fn);
      if (use_jit) runner.set_jit(jit);
      auto* pool = static_cast<UdfActivationPool*>(runner.frame().udf_ctx);
      pool->depth_limit = 64;
      bool threw65 = false;
      try {
        const double p65[2] = {65.0, 1.3};
        (void)runner.forward(p65);
      } catch (const std::runtime_error& e) {
        threw65 =
            std::string(e.what()).find("depth limit") != std::string::npos;
      }
      check(threw65, "depth-65 throws recursion depth error at limit 64");
      check(pool->active_depth == 0 && pool->retained.empty(),
            "depth-65 unwind leaves pool clean");

      // Retry at depth 63 (64 activations <= limit 64), then reverse with
      // non-unit seed = 2.75.
      const double x = 1.3;
      const double p63[2] = {63.0, x};
      const double lp = runner.forward(p63);
      const double seed = 2.75;
      double g[2] = {};
      runner.reverse(nullptr, seed, g);
      const double geom = (1.0 - std::pow(0.99, 64)) / (1.0 - 0.99);
      check_near(lp, x * geom, 1e-11, "depth-63 retry lp exact");
      check_near(g[1], seed * geom, 1e-11,
                 "depth-63 retry non-unit seed reverse grad exact");
    }
  }
  std::printf("PASS test_concurrent_shared_program_and_depth_recovery\n");
}

int main() {
  test_verifier_negative();
  test_direct_depths_and_jit();
  test_mutual_recursion_lp_and_dyn();
  test_reject_unwind_and_budgets();
  test_multi_sweep_dynamic_lp_adj();
  test_r1_regressions();
  test_r2_regressions();
  test_r3_read_target_grad();
  test_trampoline_for_trip_preserved();
  test_native_jit_calludf_matrix();
  test_concurrent_shared_program_and_depth_recovery();
  if (g_fail != 0) {
    std::fprintf(stderr, "FAILED: %d checks\n", g_fail);
    return 1;
  }
  std::printf("ALL test_stanlir_udf_recursion CHECKS PASSED!\n");
  return 0;
}
