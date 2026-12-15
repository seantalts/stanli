// Auto-parallelization of kParallelSafe StanLIR::For loops (issue #757 Part B):
// static analysis acceptance/refusal, outlining, bit-exact lp/grad across
// tpc = 1, 2, 4, 8, deterministic lowest-failing-iteration Reject/FatalError,
// and byte-identical MCMC draws across tpc = 1, 2, 4.
#include "expect.hpp"

#include <stanli/message_sink.hpp>
#include <stanli/nuts.hpp>
#include <stanli/optable.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_parfor.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/threading.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

namespace {

bool bits_equal(double a, double b) {
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}

std::shared_ptr<StanLirProgram> compile_high_module(std::shared_ptr<Module> m,
                                                    uint32_t fn,
                                                    std::vector<LiveIn> ins) {
  auto prog = std::make_shared<StanLirProgram>();
  prog->plain_fn = fn;
  prog->multi_sweep = false;
  AdOptions ad_opt;
  ad_opt.multi_sweep = false;
  ad_opt.contract_fma = true;
  ad_opt.joint = true;
  prog->ad = build_reverse_ad(*m, fn, ad_opt);
  lower_to_core(*m);
  compact_pool(*m);
  assert_module_valid(*m, IrStage::Core, "test_parfor_loops");
  prog->has_target = true;
  prog->kind = ProgramKind::Island;
  prog->ins = std::move(ins);
  prog->module = std::move(m);
  return prog;
}

// ---------------------------------------------------------------------------
// 1. kParallelSafe static analysis acceptance & refusal tests
// ---------------------------------------------------------------------------
void check_analysis() {
  // Helper: find the first For op in fn 0's body.
  auto first_for = [](const Module& m) -> OpId {
    for (OpId oi : m.region(m.functions[0].body).ops)
      if (m.op(oi).kind == OpKind::For) return oi;
    return OpId{};
  };

  // (a) Pure TargetAdd loop: accepted.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(16), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(15);
    b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
      const ValueId xi = b.extract(x, {iv});
      const ValueId sq = b.unary(UnaryOp::Square, xi);
      b.target_add(b.unary(UnaryOp::Neg, sq));
      return std::vector<ValueId>{};
    });
    b.set_results({});
    const ParForAnalysis a = analyze_parfor_loop(m, fn, first_for(m));
    expect_true("pure TargetAdd loop accepted", a.safe && a.trip_count == 16);

    // Below threshold by default -> NOT outlined.
    {
      ParForScope off_override(0);
      expect_true("small loop below threshold not outlined",
                  pass_outline_parfor_loops(m, fn) == 0);
    }
    // Disabled via ParForScope(-1) -> NOT outlined.
    {
      ParForScope disable(-1);
      expect_true("ParForScope(-1) disables outlining",
                  pass_outline_parfor_loops(m, fn) == 0);
    }
    // Forced via ParForScope(4) -> outlined into 4 chunks.
    {
      ParForScope force(4);
      std::vector<int64_t> chunks;
      const int n = pass_outline_parfor_loops(m, fn, &chunks);
      expect_true("ParForScope(4) outlines small loop",
                  n == 1 && chunks.size() == 1 && chunks[0] == 4);
    }
  }

  // (a2) Large kForBlock leaf SIMD loop (e.g. radon_pooled N=12573) must NOT
  // be auto-outlined by the heuristic (would strip kForBlock SIMD and regress
  // single-thread speed by >7x), though ParForScope(4) still overrides it.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(12573), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(12572);
    b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
      const ValueId xi = b.extract(x, {iv});
      const ValueId sq = b.unary(UnaryOp::Square, xi);
      b.target_add(b.unary(UnaryOp::Neg, sq));
      return std::vector<ValueId>{};
    });
    b.set_results({});
    m.or_op_law(first_for(m), kForBlock);
    {
      ParForScope off_override(0);
      expect_true("large kForBlock loop not auto-outlined",
                  pass_outline_parfor_loops(m, fn) == 0);
    }
    {
      ParForScope force(4);
      expect_true("ParForScope(4) still outlines kForBlock loop when forced",
                  pass_outline_parfor_loops(m, fn) == 1);
    }
  }

  // (b) Carried scalar (also covers target() reads, which lower as carried
  // scalar): refused.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(16), true, true);
    const ValueId init = b.constant(0.0);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(15);
    const auto out = b.for_loop(
        lo, hi, {init}, [&](ValueId iv, const std::vector<ValueId>& c) {
          const ValueId xi = b.extract(x, {iv});
          const ValueId next = b.binary(BinaryOp::Add, c[0], xi);
          b.target_add(next);
          return std::vector<ValueId>{next};
        });
    (void)out;
    b.set_results({});
    const ParForAnalysis a = analyze_parfor_loop(m, fn, first_for(m));
    expect_true("carried scalar refused", !a.safe);
  }

  // (c) Print in body: refused.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(16), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(15);
    b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
      const ValueId xi = b.extract(x, {iv});
      b.print("val=", {xi});
      b.target_add(xi);
      return std::vector<ValueId>{};
    });
    b.set_results({});
    const ParForAnalysis a = analyze_parfor_loop(m, fn, first_for(m));
    expect_true("Print in body refused", !a.safe);
  }

  // (d) Rng in body: refused.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(15);
    b.for_loop(lo, hi, {}, [&](ValueId, const std::vector<ValueId>&) {
      const ValueId z = b.constant(0.0);
      const ValueId one = b.constant(1.0);
      const ValueId r = b.rng(0, {z, one}, {Type::scalar()})[0];
      b.target_add(r);
      return std::vector<ValueId>{};
    });
    b.set_results({});
    const ParForAnalysis a = analyze_parfor_loop(m, fn, first_for(m));
    expect_true("Rng in body refused", !a.safe);
  }

  // (e) Nested OP_REDUCE_SUM or stateful kernel site: refused.
  for (bool stateful : {false, true}) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(15);
    KernelSite site;
    site.opcode = stateful ? OP_ADD : OP_REDUCE_SUM;
    site.n_in = 1;
    site.in_len[0] = 1;
    site.out_len = 1;
    site.stateful = stateful;
    const uint32_t sid = b.add_site(std::move(site));
    b.for_loop(lo, hi, {}, [&](ValueId, const std::vector<ValueId>&) {
      const ValueId y = b.call_kernel(sid, {x}, {Type::scalar()})[0];
      b.target_add(y);
      return std::vector<ValueId>{};
    });
    b.set_results({});
    const ParForAnalysis a = analyze_parfor_loop(m, fn, first_for(m));
    expect_true(
        stateful ? "stateful kernel refused" : "nested OP_REDUCE_SUM refused",
        !a.safe);
  }

  // (f) Nested While inside body (even pure, without side effects): refused
  // unconditionally to prevent non-termination in later chunks after an earlier
  // chunk rejects.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(15);
    b.for_loop(lo, hi, {}, [&](ValueId, const std::vector<ValueId>&) {
      const auto w = b.while_loop(
          {b.constant_i32(0)},
          [&](const std::vector<ValueId>& c) {
            return std::make_pair(b.cmp(CmpOp::Lt, c[0], b.constant_i32(2)), c);
          },
          [&](const std::vector<ValueId>& c) {
            return std::vector<ValueId>{
                b.binary(BinaryOp::IAdd, c[0], b.constant_i32(1))};
          });
      (void)w;
      b.target_add(x);
      return std::vector<ValueId>{};
    });
    b.set_results({});
    const ParForAnalysis a = analyze_parfor_loop(m, fn, first_for(m));
    expect_true("pure nested While refused unconditionally", !a.safe);
  }

  // (g) Runtime (non-constant) bounds: refused.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId hi = b.param(Type::scalar(Elem::I32), false, false);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId lo = b.constant_i32(0);
    b.for_loop(lo, hi, {}, [&](ValueId, const std::vector<ValueId>&) {
      b.target_add(x);
      return std::vector<ValueId>{};
    });
    b.set_results({});
    const ParForAnalysis a = analyze_parfor_loop(m, fn, first_for(m));
    expect_true("non-constant bounds refused", !a.safe);
  }

  // (h) Pure loop with no TargetAdd: refused.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(16), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(15);
    b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
      (void)b.unary(UnaryOp::Exp, b.extract(x, {iv}));
      return std::vector<ValueId>{};
    });
    b.set_results({});
    const ParForAnalysis a = analyze_parfor_loop(m, fn, first_for(m));
    expect_true("loop without TargetAdd refused", !a.safe);
  }
}

// ---------------------------------------------------------------------------
// 2. Bit-exact parity of lp and grad across tpc = 1, 2, 4, 8
//    Tests BOTH <= 6 captured inputs and > 6 captured inputs (Concat packing).
// ---------------------------------------------------------------------------
void check_bit_exact_parity(int n_captured) {
  constexpr int64_t N = 128;
  // Build an independent un-outlined reference module as the ground-truth
  // oracle for lp and grad.
  auto build_module = [&]() -> std::pair<std::shared_ptr<Module>, uint32_t> {
    auto mod = std::make_shared<Module>();
    mod->data_pool.resize((size_t)N);
    for (int64_t i = 0; i < N; ++i)
      mod->data_pool[(size_t)i] = 0.25 + 0.01 * double(i);

    Builder b(*mod);
    const uint32_t fn_id = b.begin_function(FunctionRole::LogProb);
    const ValueId theta = b.param(Type::vec(n_captured), true, true);
    const ValueId y = b.data(Type::vec((int32_t)N), 0);

    std::vector<ValueId> caps;
    for (int k = 0; k < n_captured; ++k) {
      const ValueId tk = b.extract(theta, {b.constant_i32(k)});
      caps.push_back(b.unary(UnaryOp::Exp, tk));
    }

    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32((int32_t)(N - 1));
    b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
      const ValueId yi = b.extract(y, {iv});
      ValueId acc = b.constant(0.0);
      for (int k = 0; k < n_captured; ++k) {
        const ValueId diff = b.binary(BinaryOp::Sub, yi, caps[(size_t)k]);
        const ValueId term = b.unary(UnaryOp::Log1pExp, diff);
        acc = b.binary(BinaryOp::Add, acc, term);
      }
      b.target_add(b.unary(UnaryOp::Neg, acc));
      return std::vector<ValueId>{};
    });
    b.set_results({});
    return {std::move(mod), fn_id};
  };

  std::vector<double> x((size_t)n_captured);
  for (int k = 0; k < n_captured; ++k) x[(size_t)k] = -0.3 + 0.13 * double(k);

  // Un-outlined serial oracle.
  auto [oracle_m, oracle_fn] = build_module();
  {
    ParForScope disable(-1);
    expect_true("oracle not outlined",
                pass_outline_parfor_loops(*oracle_m, oracle_fn) == 0);
  }
  auto oracle_prog = compile_high_module(
      oracle_m, oracle_fn, {LiveIn{"theta", n_captured, true, true}});
  StanLirRunner oracle_runner(oracle_prog);
  std::vector<double> oracle_grad((size_t)n_captured, 0.0);
  const double oracle_lp =
      oracle_runner.gradient(nullptr, x.data(), nullptr, oracle_grad.data());

  // Outlined program.
  auto [m, fn] = build_module();
  ParForScope force(8);
  const int outlined = pass_outline_parfor_loops(*m, fn);
  expect_true("check_bit_exact_parity(" + std::to_string(n_captured) +
                  "): outlined 1 loop",
              outlined == 1);

  auto prog =
      compile_high_module(m, fn, {LiveIn{"theta", n_captured, true, true}});

  double ref_lp = 0.0;
  double ref_val_lp = 0.0;
  std::vector<double> ref_grad((size_t)n_captured, 0.0);
  bool have_ref = false;

  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4, 8} : std::vector<int>{1};
  const int64_t team_before = parfor_dispatch_counts().team;

  for (int tpc : tpcs) {
    std::unique_ptr<ReduceExecutionContext> team;
    if (tpc > 1) team = std::make_unique<ReduceExecutionContext>(tpc);
    StanLirRunner runner(prog);

    for (int rep = 0; rep < 6; ++rep) {
      std::vector<double> grad((size_t)n_captured, 0.0);
      const double lp =
          runner.gradient(team.get(), x.data(), nullptr, grad.data());
      runner.set_reduce_context(team.get());
      const double val_lp = runner.forward_values(x.data(), nullptr);

      expect_true("lp finite", std::isfinite(lp));
      expect_true(
          "lp matches un-outlined oracle",
          std::fabs(lp - oracle_lp) <= 1e-12 * (1.0 + std::fabs(oracle_lp)));
      for (int k = 0; k < n_captured; ++k) {
        expect_true(
            "grad[" + std::to_string(k) + "] matches un-outlined oracle",
            std::fabs(grad[(size_t)k] - oracle_grad[(size_t)k]) <=
                1e-12 * (1.0 + std::fabs(oracle_grad[(size_t)k])));
      }
      expect_true("values_only lp bit-exact with gradient lp",
                  bits_equal(lp, val_lp));
      if (!have_ref) {
        ref_lp = lp;
        ref_val_lp = val_lp;
        ref_grad = grad;
        have_ref = true;
      } else {
        expect_true("tpc=" + std::to_string(tpc) + " lp bit-identical",
                    bits_equal(lp, ref_lp));
        expect_true("tpc=" + std::to_string(tpc) + " val_lp bit-identical",
                    bits_equal(val_lp, ref_val_lp));
        for (int k = 0; k < n_captured; ++k) {
          expect_true("tpc=" + std::to_string(tpc) + " grad[" +
                          std::to_string(k) + "] bit-identical",
                      bits_equal(grad[(size_t)k], ref_grad[(size_t)k]));
        }
      }
    }
  }

  if (thread_safe_build()) {
    expect_true("parfor team dispatch actually fired",
                parfor_dispatch_counts().team > team_before);
  }
}

// A captured vector read only as v[iv + k] goes to each chunk as a window of
// its own rows; anything else stays whole. Uneven chunks (101 trips in 8),
// a window with span 2, and the k + iv form; the result must match the
// un-outlined loop and be bit-identical across tpc.
void check_row_windows() {
  constexpr int32_t N = 101;
  auto build_module =
      [&](bool past_end) -> std::pair<std::shared_ptr<Module>, uint32_t> {
    auto mod = std::make_shared<Module>();
    Builder b(*mod);
    const uint32_t fn_id = b.begin_function(FunctionRole::LogProb);
    const ValueId theta = b.param(Type::vec(N + 2), true, true);
    const ValueId phi = b.param(Type::vec(N), true, true);
    const ValueId rho = b.param(Type::vec(4), true, true);
    // Runtime values, so the loop captures them instead of the parameters.
    const ValueId a = b.unary(UnaryOp::Exp, theta);
    const ValueId c = b.unary(UnaryOp::Exp, phi);
    const ValueId r = b.unary(UnaryOp::Exp, rho);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(N - 1);
    b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
      const ValueId a0 = b.extract(a, {iv});
      const ValueId a2 =
          b.extract(a, {b.binary(BinaryOp::IAdd, iv, b.constant_i32(2))});
      // k + iv, and past the end of c on the last trip when asked.
      const ValueId ci = b.extract(
          c, {b.binary(BinaryOp::IAdd, b.constant_i32(past_end ? 1 : 0), iv)});
      // r is read at a constant index, so it stays whole.
      const ValueId r1 = b.extract(r, {b.constant_i32(1)});
      const ValueId d =
          b.binary(BinaryOp::Sub, a0, b.binary(BinaryOp::Mul, a2, ci));
      const ValueId t =
          b.unary(UnaryOp::Log1pExp, b.binary(BinaryOp::Mul, d, r1));
      b.target_add(b.unary(UnaryOp::Neg, t));
      return std::vector<ValueId>{};
    });
    b.set_results({});
    return {std::move(mod), fn_id};
  };
  const std::vector<LiveIn> ins{LiveIn{"theta", N + 2, true, true},
                                LiveIn{"phi", N, true, true},
                                LiveIn{"rho", 4, true, true}};
  const int64_t width = (N + 2) + N + 4;
  std::vector<double> x((size_t)width);
  for (int64_t k = 0; k < width; ++k)
    x[(size_t)k] = 0.4 * std::sin(0.37 * double(k)) - 0.1;

  auto [oracle_m, oracle_fn] = build_module(false);
  {
    ParForScope disable(-1);
    expect_true("row windows: oracle not outlined",
                pass_outline_parfor_loops(*oracle_m, oracle_fn) == 0);
  }
  StanLirRunner oracle_runner(compile_high_module(oracle_m, oracle_fn, ins));
  std::vector<double> oracle_grad((size_t)width, 0.0);
  const double oracle_lp =
      oracle_runner.gradient(nullptr, x.data(), nullptr, oracle_grad.data());

  auto [m, fn] = build_module(false);
  ParForScope force(8);
  expect_true("row windows: outlined", pass_outline_parfor_loops(*m, fn) == 1);
  const auto* spec =
      static_cast<const ParForSpec*>(m->sites.back().udata.get());
  int windows = 0, whole = 0;
  for (const auto& bind : spec->bindings) {
    if (!bind.rows) {
      ++whole;
      continue;
    }
    ++windows;
    // 101 trips in 8 chunks: the longest has 13.
    expect_true("row windows: slot is the longest chunk plus span",
                bind.len == 13 + bind.span);
    expect_true("row windows: spans 2 and 0",
                (bind.span == 2 && bind.offset == 0) ||
                    (bind.span == 0 && bind.offset == 0));
  }
  expect_true("row windows: two windows, one whole capture",
              windows == 2 && whole == 1);
  auto prog = compile_high_module(m, fn, ins);

  std::vector<double> ref_grad;
  double ref_lp = 0.0, ref_val_lp = 0.0;
  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4, 8} : std::vector<int>{1};
  for (int tpc : tpcs) {
    std::unique_ptr<ReduceExecutionContext> team;
    if (tpc > 1) team = std::make_unique<ReduceExecutionContext>(tpc);
    StanLirRunner runner(prog);
    std::vector<double> grad((size_t)width, 0.0);
    const double lp =
        runner.gradient(team.get(), x.data(), nullptr, grad.data());
    runner.set_reduce_context(team.get());
    const double val_lp = runner.forward_values(x.data(), nullptr);
    expect_true(
        "row windows: lp matches the un-outlined loop",
        std::fabs(lp - oracle_lp) <= 1e-12 * (1.0 + std::fabs(oracle_lp)));
    for (int64_t k = 0; k < width; ++k)
      expect_true("row windows: grad[" + std::to_string(k) +
                      "] matches the un-outlined loop",
                  std::fabs(grad[(size_t)k] - oracle_grad[(size_t)k]) <=
                      1e-12 * (1.0 + std::fabs(oracle_grad[(size_t)k])));
    if (ref_grad.empty()) {
      ref_grad = grad;
      ref_lp = lp;
      ref_val_lp = val_lp;
      continue;
    }
    expect_true("row windows: tpc=" + std::to_string(tpc) + " lp bit-identical",
                bits_equal(lp, ref_lp) && bits_equal(val_lp, ref_val_lp));
    for (int64_t k = 0; k < width; ++k)
      expect_true("row windows: tpc=" + std::to_string(tpc) + " grad[" +
                      std::to_string(k) + "] bit-identical",
                  bits_equal(grad[(size_t)k], ref_grad[(size_t)k]));
  }

  // A window that would read past the end of its vector stays whole, so the
  // out-of-range read fails as it did before.
  auto [past_m, past_fn] = build_module(true);
  expect_true("row windows: past-end loop outlined",
              pass_outline_parfor_loops(*past_m, past_fn) == 1);
  const auto* past =
      static_cast<const ParForSpec*>(past_m->sites.back().udata.get());
  int past_windows = 0;
  for (const auto& bind : past->bindings) past_windows += bind.rows ? 1 : 0;
  expect_true("row windows: a window past the end stays whole",
              past_windows == 1);
}

// Row windows inside a packed capture, and the tiled adjoint merge. Seven
// captures make the outliner pack the first two into one Concat input: r
// (whole, 4 elements) and then a, a window that starts at row lo + kmin = 1.
// So a's binding has offset 4 + 1 = 5 into the packed input. With L = 5000
// rows, each input's touched range is longer than two 2048-row merge tiles,
// so with two or more threads the merge runs on the team. Variants read
// before the start or past the end of a vector; those captures stay whole,
// and every thread count must throw the un-outlined loop's error.
void check_packed_row_windows_and_index_errors() {
  constexpr int32_t L = 5000;
  constexpr int32_t kLo = 3;
  constexpr int32_t kHi = L - 2;
  enum class Variant { Ok, Negative, PastEnd };
  auto build_module =
      [&](Variant v) -> std::pair<std::shared_ptr<Module>, uint32_t> {
    auto mod = std::make_shared<Module>();
    Builder b(*mod);
    const uint32_t fn_id = b.begin_function(FunctionRole::LogProb);
    const ValueId rho = b.param(Type::vec(4), true, true);
    const ValueId alpha = b.param(Type::vec(L), true, true);
    std::vector<ValueId> betas;
    for (int k = 0; k < 5; ++k)
      betas.push_back(b.param(Type::vec(L), true, true));
    // Runtime values, so the loop captures them instead of the parameters.
    const ValueId r = b.unary(UnaryOp::Exp, rho);
    const ValueId a = b.unary(UnaryOp::Exp, alpha);
    std::vector<ValueId> bs;
    for (ValueId beta : betas) bs.push_back(b.unary(UnaryOp::Tanh, beta));
    const ValueId lo = b.constant_i32(kLo);
    const ValueId hi = b.constant_i32(kHi);
    b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
      auto at = [&](ValueId vec, int32_t k) {
        if (k == 0) return b.extract(vec, {iv});
        const ValueId idx =
            k > 0 ? b.binary(BinaryOp::IAdd, iv, b.constant_i32(k))
                  : b.binary(BinaryOp::ISub, iv, b.constant_i32(-k));
        return b.extract(vec, {idx});
      };
      // First uses fix the capture order: r, then a, then b0..b4.
      const ValueId r1 = b.extract(r, {b.constant_i32(1)});
      // Negative: a[iv - 4] is a[-1] on the first trip.
      const ValueId am = at(a, v == Variant::Negative ? -(kLo + 1) : -2);
      const ValueId a0 = at(a, 0);
      const ValueId ap = at(a, 1);
      // PastEnd: b0[iv + 3] is past the end on the last two trips.
      const ValueId b0 = at(bs[0], v == Variant::PastEnd ? 3 : 0);
      const ValueId b1 = at(bs[1], 0);
      const ValueId b2 = at(bs[2], 0);
      const ValueId b3 = at(bs[3], 0);
      const ValueId b4 = at(bs[4], 0);
      ValueId t = b.binary(BinaryOp::Mul, am, b0);
      t = b.binary(BinaryOp::Sub, t, b.binary(BinaryOp::Mul, ap, b1));
      t = b.binary(BinaryOp::Add, t, b.binary(BinaryOp::Mul, a0, r1));
      t = b.binary(BinaryOp::Add, t, b.binary(BinaryOp::Mul, b2, b3));
      t = b.binary(BinaryOp::Sub, t, b4);
      b.target_add(b.unary(UnaryOp::Neg, b.unary(UnaryOp::Log1pExp, t)));
      return std::vector<ValueId>{};
    });
    b.set_results({});
    return {std::move(mod), fn_id};
  };
  std::vector<LiveIn> ins{LiveIn{"rho", 4, true, true},
                          LiveIn{"alpha", L, true, true}};
  for (int k = 0; k < 5; ++k)
    ins.push_back(LiveIn{"beta" + std::to_string(k), L, true, true});
  const int64_t width = 4 + 6 * (int64_t)L;
  std::vector<double> x((size_t)width);
  for (int64_t k = 0; k < width; ++k)
    x[(size_t)k] = 0.4 * std::sin(0.37 * double(k)) - 0.1;
  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4, 8} : std::vector<int>{1};

  auto compile_oracle = [&](Variant v) {
    auto [om, ofn] = build_module(v);
    ParForScope disable(-1);
    expect_true("packed windows: oracle not outlined",
                pass_outline_parfor_loops(*om, ofn) == 0);
    return compile_high_module(om, ofn, ins);
  };
  auto compile_outlined = [&](Variant v) {
    auto [om, ofn] = build_module(v);
    ParForScope force(8);
    expect_true("packed windows: outlined",
                pass_outline_parfor_loops(*om, ofn) == 1);
    const auto* spec =
        static_cast<const ParForSpec*>(om->sites.back().udata.get());
    return std::make_pair(*spec, compile_high_module(om, ofn, ins));
  };

  // The valid loop: windows, packing and the tiled merge.
  {
    StanLirRunner oracle_runner(compile_oracle(Variant::Ok));
    std::vector<double> oracle_grad((size_t)width, 0.0);
    const double oracle_lp =
        oracle_runner.gradient(nullptr, x.data(), nullptr, oracle_grad.data());
    auto [spec, prog] = compile_outlined(Variant::Ok);
    bool packed_window = false;
    int windows = 0;
    for (const auto& bind : spec.bindings) {
      windows += bind.rows ? 1 : 0;
      if (bind.rows && bind.input == 0 && bind.offset == 5 && bind.span == 3)
        packed_window = true;
    }
    expect_true("packed windows: a is a window at offset 5 in the packed input",
                packed_window);
    expect_true("packed windows: a and b0..b4 are windows", windows == 6);

    std::vector<double> ref_grad;
    double ref_lp = 0.0;
    ParForScope force(8);
    for (int tpc : tpcs) {
      std::unique_ptr<ReduceExecutionContext> team;
      if (tpc > 1) team = std::make_unique<ReduceExecutionContext>(tpc);
      StanLirRunner runner(prog);
      const int64_t team_before = parfor_dispatch_counts().team;
      std::vector<double> grad((size_t)width, 0.0);
      const double lp =
          runner.gradient(team.get(), x.data(), nullptr, grad.data());
      const std::string tag = "packed windows: tpc=" + std::to_string(tpc);
      if (tpc > 1 && row_threads(tpc) > 1)
        expect_true(tag + " ran on the team (tiled merge)",
                    parfor_dispatch_counts().team > team_before);
      expect_true(
          tag + " lp matches the un-outlined loop",
          std::fabs(lp - oracle_lp) <= 1e-12 * (1.0 + std::fabs(oracle_lp)));
      int bad = 0;
      for (int64_t k = 0; k < width; ++k)
        bad += std::fabs(grad[(size_t)k] - oracle_grad[(size_t)k]) <=
                       1e-12 * (1.0 + std::fabs(oracle_grad[(size_t)k]))
                   ? 0
                   : 1;
      expect_true(tag + " grad matches the un-outlined loop", bad == 0);
      if (ref_grad.empty()) {
        ref_grad = grad;
        ref_lp = lp;
        continue;
      }
      int diff = 0;
      for (int64_t k = 0; k < width; ++k)
        diff += bits_equal(grad[(size_t)k], ref_grad[(size_t)k]) ? 0 : 1;
      expect_true(tag + " lp and grad bit-identical",
                  bits_equal(lp, ref_lp) && diff == 0);
    }
  }

  // Reads before the start or past the end: the capture stays whole and
  // the error is the un-outlined loop's.
  for (const Variant v : {Variant::Negative, Variant::PastEnd}) {
    const std::string name =
        v == Variant::Negative ? "negative index" : "past-end index";
    auto error_of = [&](const std::shared_ptr<StanLirProgram>& prog,
                        ReduceExecutionContext* team) {
      StanLirRunner runner(prog);
      std::vector<double> grad((size_t)width, 0.0);
      try {
        (void)runner.gradient(team, x.data(), nullptr, grad.data());
      } catch (const std::exception& e) {
        return std::string(e.what());
      }
      return std::string();
    };
    const std::string expected = error_of(compile_oracle(v), nullptr);
    expect_true("packed windows: " + name + " oracle throws",
                !expected.empty());
    auto [spec, prog] = compile_outlined(v);
    int windows = 0;
    for (const auto& bind : spec.bindings) windows += bind.rows ? 1 : 0;
    expect_true("packed windows: " + name + " capture stays whole",
                windows == 5);
    ParForScope force(8);
    for (int tpc : tpcs) {
      std::unique_ptr<ReduceExecutionContext> team;
      if (tpc > 1) team = std::make_unique<ReduceExecutionContext>(tpc);
      const int64_t team_before = parfor_dispatch_counts().team;
      const std::string got = error_of(prog, team.get());
      const std::string tag =
          "packed windows: " + name + " tpc=" + std::to_string(tpc);
      if (tpc > 1 && row_threads(tpc) > 1)
        expect_true(tag + " ran on the team",
                    parfor_dispatch_counts().team > team_before);
      expect_true(tag + " throws the un-outlined error (" + got + ")",
                  got == expected);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Deterministic lowest-failing-iteration Reject & FatalError across tpc
// ---------------------------------------------------------------------------
void check_deterministic_exceptions(bool fatal) {
  constexpr int64_t N = 64;
  auto m = std::make_shared<Module>();
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::scalar(), true, true);
  const ValueId lo = b.constant_i32(0);
  const ValueId hi = b.constant_i32((int32_t)(N - 1));

  // Multiple chunks throw when x < 0: iv == 17 (chunk 2), iv == 35 (chunk 4),
  // iv == 55 (chunk 6). Lowest failing iteration MUST always win!
  b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
    const ValueId neg = b.cmp(CmpOp::Lt, x, b.constant(0.0));
    auto emit_throw = [&](int32_t trip, const std::string& msg) {
      const ValueId is_trip = b.cmp(CmpOp::Eq, iv, b.constant_i32(trip));
      const ValueId cond = b.binary(BinaryOp::And, neg, is_trip);
      b.if_else(
          cond,
          [&]() {
            if (fatal)
              b.fatal_error(msg);
            else
              b.reject(msg);
            return std::vector<ValueId>{};
          },
          [&]() { return std::vector<ValueId>{}; });
    };
    emit_throw(17, fatal ? "fatal at 17" : "reject at 17");
    emit_throw(35, fatal ? "fatal at 35" : "reject at 35");
    emit_throw(55, fatal ? "fatal at 55" : "reject at 55");
    b.target_add(b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, x)));
    return std::vector<ValueId>{};
  });
  b.set_results({});

  ParForScope force(8);
  expect_true("exception test loop outlined",
              pass_outline_parfor_loops(*m, fn) == 1);
  auto prog = compile_high_module(m, fn, {LiveIn{"x", 1, true, true}});

  const std::string expected_msg = fatal ? "fatal at 17" : "reject at 17";
  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4} : std::vector<int>{1};

  double ok_lp_ref = 0.0, ok_grad_ref = 0.0;
  bool have_ok = false;

  for (int tpc : tpcs) {
    std::unique_ptr<ReduceExecutionContext> team;
    if (tpc > 1) team = std::make_unique<ReduceExecutionContext>(tpc);
    StanLirRunner runner(prog);

    for (int rep = 0; rep < 15; ++rep) {
      const double bad_x = -1.0;
      double grad = 0.0;
      std::string caught;
      try {
        (void)runner.gradient(team.get(), &bad_x, nullptr, &grad);
      } catch (const std::exception& e) {
        caught = e.what();
      }
      expect_true(std::string(fatal ? "FatalError" : "Reject") +
                      " tpc=" + std::to_string(tpc) + " lowest chunk wins (" +
                      caught + ")",
                  caught.find(expected_msg) != std::string::npos);

      // Recovery: valid evaluation on the same runner must succeed cleanly.
      const double good_x = 1.5;
      double ok_grad = 0.0;
      const double ok_lp =
          runner.gradient(team.get(), &good_x, nullptr, &ok_grad);
      if (!have_ok) {
        ok_lp_ref = ok_lp;
        ok_grad_ref = ok_grad;
        have_ok = true;
      } else {
        expect_true("post-exception recovery lp bit-exact",
                    bits_equal(ok_lp, ok_lp_ref));
        expect_true("post-exception recovery grad bit-exact",
                    bits_equal(ok_grad, ok_grad_ref));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Byte-identical NUTS MCMC draws across tpc = 1, 2, 4
// ---------------------------------------------------------------------------
void check_mcmc_byte_identical_draws() {
  constexpr int64_t N = 120;
  constexpr int64_t P = 4;
  auto m = std::make_shared<Module>();
  m->data_pool.resize((size_t)N);
  for (int64_t i = 0; i < N; ++i)
    m->data_pool[(size_t)i] = std::sin(double(i) * 0.37) * 1.5;

  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec((int32_t)P), true, true);
  const ValueId y = b.data(Type::vec((int32_t)N), 0);

  // Weak normal prior on theta.
  for (int k = 0; k < P; ++k) {
    const ValueId tk = b.extract(theta, {b.constant_i32(k)});
    b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                          b.unary(UnaryOp::Square, tk)));
  }

  // Parallelizable likelihood loop over N observations.
  const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
  const ValueId t1 = b.extract(theta, {b.constant_i32(1)});
  const ValueId t2 = b.extract(theta, {b.constant_i32(2)});
  const ValueId t3 = b.extract(theta, {b.constant_i32(3)});
  const ValueId lo = b.constant_i32(0);
  const ValueId hi = b.constant_i32((int32_t)(N - 1));
  b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
    const ValueId yi = b.extract(y, {iv});
    const ValueId mu =
        b.binary(BinaryOp::Add, t0,
                 b.binary(BinaryOp::Mul, t1, b.unary(UnaryOp::Tanh, yi)));
    const ValueId diff = b.binary(BinaryOp::Sub, yi, mu);
    const ValueId sigma = b.unary(
        UnaryOp::Exp, b.binary(BinaryOp::Add, t2,
                               b.binary(BinaryOp::Mul, b.constant(0.1), t3)));
    const ValueId z = b.binary(BinaryOp::Div, diff, sigma);
    const ValueId lp_i = b.binary(
        BinaryOp::Sub,
        b.binary(BinaryOp::Mul, b.constant(-0.5), b.unary(UnaryOp::Square, z)),
        b.unary(UnaryOp::Log, sigma));
    b.target_add(lp_i);
    return std::vector<ValueId>{};
  });
  b.set_results({});

  ParForScope force(8);
  expect_true("MCMC test loop outlined",
              pass_outline_parfor_loops(*m, fn) == 1);
  auto prog = compile_high_module(m, fn, {LiveIn{"theta", P, true, true}});

  ModelProgram mp;
  mp.program = prog;
  mp.slot_lens = {P};

  NutsConfig cfg;
  cfg.seed = 12345;
  cfg.chain_id = 1;
  cfg.warmup = 25;
  cfg.samples = 25;

  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4} : std::vector<int>{1};
  std::vector<std::vector<double>> ref_draws;
  const int64_t team_before = parfor_dispatch_counts().team;

  for (int tpc : tpcs) {
    Executor ex(mp);
    std::unique_ptr<ReduceExecutionContext> team;
    if (tpc > 1) {
      team = std::make_unique<ReduceExecutionContext>(tpc);
      ex.set_reduce_context(team.get());
    }
    const auto draws = run_nuts(ex, cfg);
    expect_true("MCMC produced 25 draws", draws.size() == 25);
    if (ref_draws.empty()) {
      ref_draws = draws;
    } else {
      for (size_t s = 0; s < draws.size(); ++s) {
        expect_true("draw size matches",
                    draws[s].size() == ref_draws[s].size());
        for (size_t j = 0; j < draws[s].size(); ++j) {
          expect_true("MCMC tpc=" + std::to_string(tpc) + " draw[" +
                          std::to_string(s) + "][" + std::to_string(j) +
                          "] byte-identical",
                      bits_equal(draws[s][j], ref_draws[s][j]));
        }
      }
    }
  }

  if (thread_safe_build()) {
    expect_true("MCMC parfor team dispatch fired",
                parfor_dispatch_counts().team > team_before);
  }
}

// ---------------------------------------------------------------------------
// 5. Non-unit upstream seed & OP_PAR_FOR inside a top-level If branch
// ---------------------------------------------------------------------------
void check_non_unit_seed_and_if_branch() {
  constexpr int64_t N = 64;
  auto build_if_loop = [&]() -> std::pair<std::shared_ptr<Module>, uint32_t> {
    auto m = std::make_shared<Module>();
    m->data_pool.resize((size_t)N);
    for (int64_t i = 0; i < N; ++i)
      m->data_pool[(size_t)i] = 0.5 + 0.02 * double(i);

    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId y = b.data(Type::vec((int32_t)N), 0);
    const ValueId cond = b.cmp(CmpOp::Gt, x, b.constant(-100.0));
    b.if_else(
        cond,
        [&]() {
          const ValueId lo = b.constant_i32(0);
          const ValueId hi = b.constant_i32((int32_t)(N - 1));
          b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
            const ValueId yi = b.extract(y, {iv});
            const ValueId diff = b.binary(BinaryOp::Sub, yi, x);
            b.target_add(b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, diff)));
            return std::vector<ValueId>{};
          });
          return std::vector<ValueId>{};
        },
        [&]() { return std::vector<ValueId>{}; });
    b.set_results({});
    return {std::move(m), fn};
  };

  auto [m, fn] = build_if_loop();
  ParForScope force(4);
  expect_true("If-nested For outlined", pass_outline_parfor_loops(*m, fn) == 1);

  // Compile non-joint Fwd/Bwd so we can invoke forward() + reverse(seed=2.5).
  auto prog = std::make_shared<StanLirProgram>();
  prog->plain_fn = fn;
  prog->multi_sweep = false;
  AdOptions ad_opt;
  ad_opt.multi_sweep = false;
  ad_opt.contract_fma = true;
  ad_opt.joint = false;
  prog->ad = build_reverse_ad(*m, fn, ad_opt);
  lower_to_core(*m);
  compact_pool(*m);
  assert_module_valid(*m, IrStage::Core, "test_parfor_non_unit_seed");
  prog->has_target = true;
  prog->kind = ProgramKind::Island;
  prog->ins = {LiveIn{"x", 1, true, true}};
  prog->module = m;

  const double x = 1.25;
  double grad_unit = 0.0;
  double grad_scaled = 0.0;
  std::unique_ptr<ReduceExecutionContext> team;
  if (thread_safe_build()) team = std::make_unique<ReduceExecutionContext>(4);
  StanLirRunner runner(prog);
  runner.set_reduce_context(team.get());
  const double lp1 = runner.forward(&x, nullptr);
  runner.reverse(nullptr, 1.0, &grad_unit);
  const double lp2 = runner.forward(&x, nullptr);
  runner.reverse(nullptr, 2.5, &grad_scaled);
  // d/dx [sum_{i=0}^{63} -(y_i - x)^2] = 2 * sum_{i=0}^{63} (y_i - x)
  // = 2 * (64 * (0.5 + 0.02 * 63 / 2) - 64 * 1.25) = 2 * (72.32 - 80) = -15.36.
  constexpr double kExpectedUnitGrad = -15.36;
  constexpr double kExpectedScaledGrad = -38.4;
  expect_true("non-unit seed forward lp bit-exact", bits_equal(lp1, lp2));
  expect_true("unit seed gradient matches exact analytical -15.36",
              std::fabs(grad_unit - kExpectedUnitGrad) <= 1e-11);
  expect_true("non-unit seed gradient matches exact analytical -38.4",
              std::fabs(grad_scaled - kExpectedScaledGrad) <= 1e-11);
  expect_true("non-unit seed scales gradient by 2.5",
              std::fabs(grad_scaled - 2.5 * grad_unit) <=
                  1e-12 * (1.0 + std::fabs(2.5 * grad_unit)));
}

// ---------------------------------------------------------------------------
// 6. Zero-capture loop (Arg/Const only) and mixed I32+F64 packed captures (>6)
// ---------------------------------------------------------------------------
void check_zero_and_mixed_packed_captures() {
  // (a) Zero captured runtime inputs (reads only Arg data + Const).
  {
    constexpr int64_t N = 64;
    auto m = std::make_shared<Module>();
    m->data_pool.resize((size_t)N);
    for (int64_t i = 0; i < N; ++i)
      m->data_pool[(size_t)i] = 1.0 + 0.05 * double(i);

    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId y = b.data(Type::vec((int32_t)N), 0);
    b.target_add(b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, x)));
    b.for_loop(b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId yi = b.extract(y, {iv});
                 b.target_add(b.unary(UnaryOp::Log, yi));
                 return std::vector<ValueId>{};
               });
    b.set_results({});

    ParForScope force(4);
    expect_true("zero-capture loop outlined",
                pass_outline_parfor_loops(*m, fn) == 1);
    auto prog = compile_high_module(m, fn, {LiveIn{"x", 1, true, true}});
    const double xv = 2.0;
    double g1 = 0.0, g4 = 0.0;
    StanLirRunner r1(prog);
    const double lp1 = r1.gradient(nullptr, &xv, nullptr, &g1);
    expect_true("zero-capture grad matches -2*x", std::fabs(g1 + 4.0) < 1e-12);
    if (thread_safe_build()) {
      ReduceExecutionContext team(4);
      StanLirRunner r4(prog);
      const double lp4 = r4.gradient(&team, &xv, nullptr, &g4);
      expect_true("zero-capture lp bit-identical tpc=1 vs 4",
                  bits_equal(lp1, lp4));
      expect_true("zero-capture grad bit-identical tpc=1 vs 4",
                  bits_equal(g1, g4));
    }
  }

  // (b) Mixed I32 + F64 packed captures (> 6 total captured inputs).
  {
    constexpr int64_t N = 64;
    auto build_mixed = [&]() -> std::pair<std::shared_ptr<Module>, uint32_t> {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId theta = b.param(Type::vec(6), true, true);
      const ValueId k_i32 = b.param(Type::scalar(Elem::I32), false, false);
      const ValueId flag_i1 = b.param(Type::scalar(Elem::I1), false, false);

      std::vector<ValueId> fcaps;
      for (int j = 0; j < 6; ++j) {
        const ValueId tj = b.extract(theta, {b.constant_i32(j)});
        fcaps.push_back(b.binary(BinaryOp::Add, tj, b.constant(0.1 * j)));
      }
      // 8 outer captures: 2 non-F64 (k_i32, flag_i1) + 6 F64 -> forces Concat
      // packing with Cast(ToF64) on non-F64 parts.
      b.for_loop(b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
                 [&](ValueId iv, const std::vector<ValueId>&) {
                   const ValueId idx = b.binary(BinaryOp::IAdd, iv, k_i32);
                   const ValueId idx_f = b.cast(CastOp::ToF64, idx);
                   ValueId acc = b.select(flag_i1, idx_f, b.constant(0.0));
                   for (int j = 0; j < 6; ++j)
                     acc = b.binary(BinaryOp::Add, acc, fcaps[(size_t)j]);
                   b.target_add(b.unary(
                       UnaryOp::Neg, b.unary(UnaryOp::Log1pExp,
                                             b.binary(BinaryOp::Mul,
                                                      b.constant(0.01), acc))));
                   return std::vector<ValueId>{};
                 });
      b.set_results({});
      return {std::move(m), fn};
    };

    const std::vector<LiveIn> ins = {
        LiveIn{"theta", 6, true, true},
        LiveIn{"k_i32", 1, false, false},
        LiveIn{"flag_i1", 1, false, false},
    };
    const std::vector<double> x = {0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 3.0, 1.0};

    auto [om, ofn] = build_mixed();
    auto oprog = compile_high_module(om, ofn, ins);
    StanLirRunner orun(oprog);
    std::vector<double> ograd(8, 0.0);
    const double olp = orun.gradient(nullptr, x.data(), nullptr, ograd.data());

    auto [m, fn] = build_mixed();
    ParForScope force(4);
    expect_true("mixed I32+F64 packed loop outlined",
                pass_outline_parfor_loops(*m, fn) == 1);
    auto prog = compile_high_module(m, fn, ins);

    StanLirRunner r1(prog);
    std::vector<double> g1(8, 0.0);
    const double lp1 = r1.gradient(nullptr, x.data(), nullptr, g1.data());
    expect_true("mixed packed lp matches oracle",
                std::fabs(lp1 - olp) <= 1e-12 * (1.0 + std::fabs(olp)));
    for (size_t k = 0; k < 6; ++k) {
      expect_true(
          "mixed packed grad matches oracle",
          std::fabs(g1[k] - ograd[k]) <= 1e-12 * (1.0 + std::fabs(ograd[k])));
    }
    if (thread_safe_build()) {
      ReduceExecutionContext team(4);
      StanLirRunner r4(prog);
      std::vector<double> g4(8, 0.0);
      const double lp4 = r4.gradient(&team, x.data(), nullptr, g4.data());
      expect_true("mixed packed lp bit-identical tpc=1 vs 4",
                  bits_equal(lp1, lp4));
      for (size_t k = 0; k < 6; ++k) {
        expect_true("mixed packed grad bit-identical tpc=1 vs 4",
                    bits_equal(g1[k], g4[k]));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 7. Concurrent Executor clones running OP_PAR_FOR on separate teams
// ---------------------------------------------------------------------------
void check_concurrent_clones() {
  if (!thread_safe_build()) return;
  constexpr int64_t N = 96;
  constexpr int64_t P = 3;
  auto m = std::make_shared<Module>();
  m->data_pool.resize((size_t)N);
  for (int64_t i = 0; i < N; ++i)
    m->data_pool[(size_t)i] = 0.1 + 0.02 * double(i);

  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec((int32_t)P), true, true);
  const ValueId y = b.data(Type::vec((int32_t)N), 0);
  const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
  const ValueId t1 = b.extract(theta, {b.constant_i32(1)});
  const ValueId t2 = b.extract(theta, {b.constant_i32(2)});
  b.for_loop(b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               const ValueId yi = b.extract(y, {iv});
               const ValueId d = b.binary(BinaryOp::Sub, yi, t0);
               const ValueId term =
                   b.binary(BinaryOp::Add, b.unary(UnaryOp::Square, d),
                            b.unary(UnaryOp::Log1pExp,
                                    b.binary(BinaryOp::Mul, t1,
                                             b.binary(BinaryOp::Add, yi, t2))));
               b.target_add(b.unary(UnaryOp::Neg, term));
               return std::vector<ValueId>{};
             });
  b.set_results({});

  ParForScope force(8);
  expect_true("concurrent clones loop outlined",
              pass_outline_parfor_loops(*m, fn) == 1);
  auto prog = compile_high_module(m, fn, {LiveIn{"theta", P, true, true}});

  ModelProgram mp;
  mp.program = prog;
  mp.slot_lens = {P};

  const std::vector<double> x = {0.4, -0.7, 0.25};
  Executor base_ex(mp);
  base_ex.set_values(0, x.data(), x.size());
  std::vector<double> ref_grad((size_t)P, 0.0);
  const double ref_lp = base_ex.gradient(ref_grad.data());

  Executor clone_a(base_ex);
  Executor clone_b(base_ex);
  bool ok_a = true, ok_b = true;
  auto run_clone = [&](Executor& ex, bool* ok) {
    ReduceExecutionContext team(2);
    ex.set_reduce_context(&team);
    for (int rep = 0; rep < 20; ++rep) {
      ex.set_values(0, x.data(), x.size());
      std::vector<double> g((size_t)P, 0.0);
      const double lp = ex.gradient(g.data());
      if (!bits_equal(lp, ref_lp)) *ok = false;
      for (size_t k = 0; k < (size_t)P; ++k)
        if (!bits_equal(g[k], ref_grad[k])) *ok = false;
    }
    ex.set_reduce_context(nullptr);
  };
  std::thread ta(run_clone, std::ref(clone_a), &ok_a);
  std::thread tb(run_clone, std::ref(clone_b), &ok_b);
  ta.join();
  tb.join();
  expect_true("concurrent clone A bit-exact", ok_a);
  expect_true("concurrent clone B bit-exact", ok_b);
}

void check_parfor_team_message_queue_propagation() {
  if (!thread_safe_build()) return;
  ir::ParForTeam team(2);
  const std::thread::id main_id = std::this_thread::get_id();

  // First dispatch: run enough chunks with a brief yield/sleep so a helper
  // worker executes at least one chunk without risking a spin-barrier deadlock.
  {
    MessageQueue q1;
    ScopedThreadMessageQueue scope(&q1);
    struct State {
      std::thread::id main_id;
      std::atomic<int> helper_runs{0};
      std::atomic<bool> helper_saw_wrong_queue{false};
      MessageQueue* expected_q;
    } st{main_id, {0}, {false}, &q1};

    team.run(
        16, &st,
        [](void* raw, size_t idx) {
          auto* s = static_cast<State*>(raw);
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          if (std::this_thread::get_id() != s->main_id) {
            s->helper_runs.fetch_add(1, std::memory_order_relaxed);
            if (current_thread_message_queue() != s->expected_q)
              s->helper_saw_wrong_queue.store(true, std::memory_order_relaxed);
            emit_message("parfor_helper_q1_" + std::to_string(idx));
          } else {
            emit_message("parfor_main_q1_" + std::to_string(idx));
          }
        },
        2);

    const std::string got = q1.take();
    expect_true("parfor team: helper worker ran", st.helper_runs.load() > 0);
    expect_true("parfor team: helper inherited caller queue",
                !st.helper_saw_wrong_queue.load());
    expect_true("parfor team: helper message captured in q1",
                got.find("parfor_helper_q1_") != std::string::npos);
    expect_true("parfor team: main message captured in q1",
                got.find("parfor_main_q1_") != std::string::npos);
  }

  // Second dispatch: helper chunk throws; verify exception propagates and the
  // worker restores its TLS queue before returning to the pool.
  {
    MessageQueue q_throw;
    ScopedThreadMessageQueue scope(&q_throw);
    struct ThrowState {
      std::thread::id main_id;
      std::atomic<bool> helper_threw{false};
    } st{main_id, {false}};
    bool caught = false;
    try {
      team.run(
          16, &st,
          [](void* raw, size_t) {
            auto* s = static_cast<ThrowState*>(raw);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (std::this_thread::get_id() != s->main_id &&
                !s->helper_threw.exchange(true, std::memory_order_acq_rel)) {
              emit_message("parfor_before_throw");
              throw std::runtime_error("chunk failed");
            }
          },
          2);
    } catch (const std::runtime_error& e) {
      caught = (std::string(e.what()) == "chunk failed");
    }
    expect_true("parfor team: helper exception rethrown", caught);
    expect_true("parfor team: helper actually threw", st.helper_threw.load());
    const std::string got = q_throw.take();
    expect_true("parfor team: message before throw captured",
                got.find("parfor_before_throw") != std::string::npos);
  }

  // Third dispatch after q_throw is destroyed, with NO queue installed on the
  // caller (nullptr): helper must observe nullptr, proving TLS was restored
  // after the throwing chunk rather than retaining a dangling pointer.
  {
    ScopedThreadMessageQueue scope(nullptr);
    struct NullState {
      std::thread::id main_id;
      std::atomic<int> helper_runs{0};
      std::atomic<bool> helper_saw_nonnull{false};
    } st{main_id, {0}, {false}};
    team.run(
        16, &st,
        [](void* raw, size_t) {
          auto* s = static_cast<NullState*>(raw);
          if (std::this_thread::get_id() != s->main_id) {
            s->helper_runs.fetch_add(1, std::memory_order_relaxed);
            if (current_thread_message_queue() != nullptr)
              s->helper_saw_nonnull.store(true, std::memory_order_relaxed);
          } else {
            // Wait briefly for a helper thread to pick up another item so a
            // loaded runner cannot finish all 16 items on the main thread
            // before the helper wakes.
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::milliseconds(500);
            while (s->helper_runs.load(std::memory_order_relaxed) == 0 &&
                   std::chrono::steady_clock::now() < deadline) {
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
          }
        },
        2);
    expect_true("parfor team: helper ran with null queue",
                st.helper_runs.load() > 0);
    expect_true("parfor team: helper TLS restored to nullptr after throw",
                !st.helper_saw_nonnull.load());
  }

  // Directly verify ScopedThreadMessageQueue restores outer queue on throw.
  {
    MessageQueue outer;
    ScopedThreadMessageQueue outer_scope(&outer);
    bool unwound = false;
    try {
      MessageQueue inner;
      ScopedThreadMessageQueue inner_scope(&inner);
      expect_true("scoped queue: inner active",
                  current_thread_message_queue() == &inner);
      throw std::runtime_error("unwind");
    } catch (const std::runtime_error&) {
      unwound = true;
    }
    expect_true("scoped queue: unwound cleanly", unwound);
    expect_true("scoped queue: outer restored after throw",
                current_thread_message_queue() == &outer);
  }
}

}  // namespace

int main() {
  check_analysis();
  check_bit_exact_parity(3);
  check_bit_exact_parity(8);  // exercises > 6 captured inputs Concat packing
  check_row_windows();
  check_packed_row_windows_and_index_errors();
  check_deterministic_exceptions(false);
  check_deterministic_exceptions(true);
  check_mcmc_byte_identical_draws();
  check_non_unit_seed_and_if_branch();
  check_zero_and_mixed_packed_captures();
  check_concurrent_clones();
  check_parfor_team_message_queue_propagation();
  return finish("test_parfor_loops");
}
