// Auto-parallelization of kParallelSafe StanLIR::For loops (issue #757 Part B):
// static analysis acceptance/refusal, outlining, bit-exact lp/grad across
// tpc = 1, 2, 4, 8, deterministic lowest-failing-iteration Reject/FatalError,
// and byte-identical MCMC draws across tpc = 1, 2, 4; loop bodies with
// per-trip scratch, inner loops and branch targets (with While refused); the
// spare-core budget and measured gate of threads_per_chain on auto, which
// looks again after choosing to stay serial; and Stan models compiled end
// to end, bit-identical across tpc = 1, 2, 4, 8.
#include "env_helpers.hpp"
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/dense_blas.hpp>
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
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_tangent.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/threading.hpp>
#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
#include <stanli/stanc_result.hpp>
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <filesystem>
#include <fstream>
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
  prog->kind = ProgramKind::Model;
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
      ChunkScope off_override(ChunkLayer::Loop, 0);
      expect_true("small loop below threshold not outlined",
                  pass_outline_parfor_loops(m, fn) == 0);
    }
    // Disabled via ChunkScope(Loop, -1) -> NOT outlined.
    {
      ChunkScope disable(ChunkLayer::Loop, -1);
      expect_true("ChunkScope(Loop, -1) disables outlining",
                  pass_outline_parfor_loops(m, fn) == 0);
    }
    // Forced via ChunkScope(Loop, 4) -> outlined into 4 chunks.
    {
      ChunkScope force(ChunkLayer::Loop, 4);
      std::vector<int64_t> chunks;
      const int n = pass_outline_parfor_loops(m, fn, &chunks);
      expect_true("ChunkScope(Loop, 4) outlines small loop",
                  n == 1 && chunks.size() == 1 && chunks[0] == 4);
    }
  }

  // (a2) Large kForBlock leaf SIMD loop (e.g. radon_pooled N=12573) must NOT
  // be auto-outlined by the heuristic (would strip kForBlock SIMD and regress
  // single-thread speed by >7x), though ChunkScope(Loop, 4) still overrides it.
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
      ChunkScope off_override(ChunkLayer::Loop, 0);
      expect_true("large kForBlock loop not auto-outlined",
                  pass_outline_parfor_loops(m, fn) == 0);
    }
    {
      ChunkScope force(ChunkLayer::Loop, 4);
      expect_true(
          "ChunkScope(Loop, 4) still outlines kForBlock loop when forced",
          pass_outline_parfor_loops(m, fn) == 1);
    }
  }

  // (a3) Heavy kForBlock pure TargetAdd loop (scaled work_ns >= 500 us) IS
  // auto-outlined, preserves kForBlock in the outlined child program, matches
  // the un-outlined oracle, and is bit-identical across tpc = 1, 2, 4, 8.
  {
    constexpr int64_t N = 20000;
    auto build_heavy_block = [&]() {
      auto mod = std::make_shared<Module>();
      Builder b(*mod);
      const uint32_t f = b.begin_function(FunctionRole::LogProb);
      const ValueId x = b.param(Type::vec(N), true, true);
      const ValueId s = b.param(Type::scalar(), true, true);
      const ValueId lo = b.constant_i32(0);
      const ValueId hi = b.constant_i32((int32_t)(N - 1));
      const ValueId k0 = b.constant(0.5);
      const ValueId k1 = b.constant(1.5);
      b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
        const ValueId xi = b.extract(x, {iv});
        ValueId acc = b.unary(UnaryOp::Exp, b.unary(UnaryOp::Neg, xi));
        for (int j = 0; j < 4; ++j) {
          const ValueId t = b.binary(BinaryOp::Add, xi, j % 2 ? k1 : k0);
          acc = b.binary(
              BinaryOp::Add, acc,
              b.unary(UnaryOp::Log,
                      b.binary(BinaryOp::Add, b.unary(UnaryOp::Exp, t), s)));
        }
        b.target_add(b.unary(UnaryOp::Neg, acc));
        return std::vector<ValueId>{};
      });
      b.set_results({});
      mod->or_op_law(first_for(*mod), kForBlock);
      return std::pair{mod, f};
    };

    std::vector<double> x((size_t)(N + 1));
    for (int64_t i = 0; i < N; ++i) x[(size_t)i] = 0.05 + 0.00002 * (double)i;
    x[(size_t)N] = 1.25;

    auto [oracle_m, oracle_fn] = build_heavy_block();
    auto oracle_prog = compile_high_module(
        oracle_m, oracle_fn,
        {LiveIn{"x", N, true, true}, LiveIn{"s", 1, true, true}});
    StanLirRunner oracle_runner(oracle_prog);
    std::vector<double> oracle_grad((size_t)(N + 1), 0.0);
    const double oracle_lp =
        oracle_runner.gradient(nullptr, x.data(), nullptr, oracle_grad.data());

    auto [m, fn] = build_heavy_block();
    std::vector<int64_t> chunks;
    {
      ChunkScope off_override(ChunkLayer::Loop, 0);
      expect_true("heavy kForBlock loop auto-outlined",
                  pass_outline_parfor_loops(*m, fn, &chunks) == 1 &&
                      !chunks.empty() && chunks[0] >= 2);
    }
    bool child_has_block = false;
    for (const auto& site : m->sites) {
      if (site.opcode != OP_PAR_FOR || !site.udata) continue;
      const auto* spec = static_cast<const ParForSpec*>(site.udata.get());
      const Module& cm = *spec->program->module;
      for (OpId oi :
           cm.region(cm.functions[spec->program->plain_fn].body).ops) {
        const Op op = cm.op(oi);
        if (op.kind == OpKind::For && (op.law & kForBlock) != 0)
          child_has_block = true;
      }
    }
    expect_true("outlined heavy kForBlock child preserves kForBlock",
                child_has_block);

    auto prog = compile_high_module(
        m, fn, {LiveIn{"x", N, true, true}, LiveIn{"s", 1, true, true}});
    const std::vector<int> tpcs = thread_safe_build()
                                      ? std::vector<int>{1, 2, 4, 8}
                                      : std::vector<int>{1};
    double ref_lp = 0.0;
    std::vector<double> ref_grad;
    for (int tpc : tpcs) {
      std::unique_ptr<ReduceExecutionContext> team;
      if (tpc > 1) team = std::make_unique<ReduceExecutionContext>(tpc);
      StanLirRunner runner(prog);
      std::vector<double> grad((size_t)(N + 1), 0.0);
      const double lp =
          runner.gradient(team.get(), x.data(), nullptr, grad.data());
      const std::string tag = "heavy kForBlock tpc=" + std::to_string(tpc);
      expect_true(
          tag + " lp matches oracle",
          std::fabs(lp - oracle_lp) <= 1e-11 * (1.0 + std::fabs(oracle_lp)));
      int bad = 0;
      for (size_t i = 0; i < grad.size(); ++i)
        if (!(std::fabs(grad[i] - oracle_grad[i]) <=
              1e-11 * (1.0 + std::fabs(oracle_grad[i]))))
          ++bad;
      expect_true(tag + " grad matches oracle", bad == 0);
      if (ref_grad.empty()) {
        ref_lp = lp;
        ref_grad = grad;
      } else {
        int bdiff = 0;
        for (size_t i = 0; i < grad.size(); ++i)
          if (!bits_equal(grad[i], ref_grad[i])) ++bdiff;
        expect_true(tag + " lp and grad bit-identical across tpc",
                    bits_equal(lp, ref_lp) && bdiff == 0);
      }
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

  // (e) Nested OP_REDUCE_SUM or stateful kernel site: refused. A runner has
  // one state per site, which a loop's trips would share.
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

  // (f) Nested While inside the body: refused unconditionally, even when the
  // condition reads no parameter. Parallel chunks execute past an earlier
  // trip's reject() or domain error, so a data-dependent While on a later trip
  // that a serial loop never reaches could loop forever and hang waiting to
  // join before rethrowing the earlier error.
  for (int variant = 0; variant < 4; ++variant) {
    Module m;
    m.data_pool = {3.0};
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(15);
    b.for_loop(lo, hi, {}, [&](ValueId, const std::vector<ValueId>&) {
      const ValueId limit = variant == 1   ? b.data(Type::scalar(), 0)
                            : variant == 2 ? b.unary(UnaryOp::Exp, x)
                                           : b.constant(2.0);
      const auto w = b.while_loop(
          {b.constant(0.0), x},
          [&](const std::vector<ValueId>& c) {
            return std::make_pair(b.cmp(CmpOp::Lt, c[0], limit), c);
          },
          [&](const std::vector<ValueId>& c) {
            ValueId next = b.binary(BinaryOp::Add, c[0], b.constant(1.0));
            if (variant == 3)
              next = b.if_else(
                  b.cmp(CmpOp::Gt, x, b.constant(0.0)),
                  [&] { return std::vector<ValueId>{next}; },
                  [&] { return std::vector<ValueId>{c[0]}; })[0];
            return std::vector<ValueId>{next, b.unary(UnaryOp::Exp, c[1])};
          });
      b.target_add(w[1]);
      return std::vector<ValueId>{};
    });
    b.set_results({});
    const ParForAnalysis a = analyze_parfor_loop(m, fn, first_for(m));
    expect_true(
        "While in body refused (variant " + std::to_string(variant) + ")",
        !a.safe && a.reason.find("While") != std::string::npos);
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
    ChunkScope disable(ChunkLayer::Loop, -1);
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
  ChunkScope force(ChunkLayer::Loop, 8);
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
  const int64_t team_before = dispatch_counts(ChunkLayer::Loop).team;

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
                dispatch_counts(ChunkLayer::Loop).team > team_before);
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
    ChunkScope disable(ChunkLayer::Loop, -1);
    expect_true("row windows: oracle not outlined",
                pass_outline_parfor_loops(*oracle_m, oracle_fn) == 0);
  }
  StanLirRunner oracle_runner(compile_high_module(oracle_m, oracle_fn, ins));
  std::vector<double> oracle_grad((size_t)width, 0.0);
  const double oracle_lp =
      oracle_runner.gradient(nullptr, x.data(), nullptr, oracle_grad.data());

  auto [m, fn] = build_module(false);
  ChunkScope force(ChunkLayer::Loop, 8);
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
    ChunkScope disable(ChunkLayer::Loop, -1);
    expect_true("packed windows: oracle not outlined",
                pass_outline_parfor_loops(*om, ofn) == 0);
    return compile_high_module(om, ofn, ins);
  };
  auto compile_outlined = [&](Variant v) {
    auto [om, ofn] = build_module(v);
    ChunkScope force(ChunkLayer::Loop, 8);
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
    ChunkScope force(ChunkLayer::Loop, 8);
    for (int tpc : tpcs) {
      std::unique_ptr<ReduceExecutionContext> team;
      if (tpc > 1) team = std::make_unique<ReduceExecutionContext>(tpc);
      StanLirRunner runner(prog);
      const int64_t team_before = dispatch_counts(ChunkLayer::Loop).team;
      std::vector<double> grad((size_t)width, 0.0);
      const double lp =
          runner.gradient(team.get(), x.data(), nullptr, grad.data());
      const std::string tag = "packed windows: tpc=" + std::to_string(tpc);
      if (tpc > 1 && row_threads(tpc) > 1)
        expect_true(tag + " ran on the team (tiled merge)",
                    dispatch_counts(ChunkLayer::Loop).team > team_before);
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
    ChunkScope force(ChunkLayer::Loop, 8);
    for (int tpc : tpcs) {
      std::unique_ptr<ReduceExecutionContext> team;
      if (tpc > 1) team = std::make_unique<ReduceExecutionContext>(tpc);
      const int64_t team_before = dispatch_counts(ChunkLayer::Loop).team;
      const std::string got = error_of(prog, team.get());
      const std::string tag =
          "packed windows: " + name + " tpc=" + std::to_string(tpc);
      if (tpc > 1 && row_threads(tpc) > 1)
        expect_true(tag + " ran on the team",
                    dispatch_counts(ChunkLayer::Loop).team > team_before);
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

  ChunkScope force(ChunkLayer::Loop, 8);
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

  ChunkScope force(ChunkLayer::Loop, 8);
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
  const int64_t team_before = dispatch_counts(ChunkLayer::Loop).team;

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
                dispatch_counts(ChunkLayer::Loop).team > team_before);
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
  ChunkScope force(ChunkLayer::Loop, 4);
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
  prog->kind = ProgramKind::Model;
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

    ChunkScope force(ChunkLayer::Loop, 4);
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
    ChunkScope force(ChunkLayer::Loop, 4);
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

  ChunkScope force(ChunkLayer::Loop, 8);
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

  // First dispatch: two chunks with a condition-variable rendezvous so both
  // threads run exactly one chunk and the helper exits before main returns
  // (keeping ParForTeam's throttle from marking the run unhelpful).
  {
    MessageQueue q1;
    ScopedThreadMessageQueue scope(&q1);
    struct State {
      std::thread::id main_id;
      std::mutex mu;
      std::condition_variable cv;
      int helper_runs = 0;
      int main_runs = 0;
      bool helper_done = false;
      bool helper_saw_wrong_queue = false;
      MessageQueue* expected_q;
    } st{main_id, {}, {}, 0, 0, false, false, &q1};

    team.run(
        2, &st,
        [](void* raw, size_t idx) {
          auto* s = static_cast<State*>(raw);
          if (std::this_thread::get_id() != s->main_id) {
            const bool wrong = current_thread_message_queue() != s->expected_q;
            emit_message("parfor_helper_q1_" + std::to_string(idx));
            std::unique_lock<std::mutex> lk(s->mu);
            ++s->helper_runs;
            if (wrong) s->helper_saw_wrong_queue = true;
            s->cv.notify_all();
            s->cv.wait_for(lk, std::chrono::seconds(2),
                           [&] { return s->main_runs > 0; });
            s->helper_done = true;
            s->cv.notify_all();
          } else {
            {
              std::unique_lock<std::mutex> lk(s->mu);
              ++s->main_runs;
              s->cv.notify_all();
              s->cv.wait_for(lk, std::chrono::seconds(2),
                             [&] { return s->helper_done; });
            }
            emit_message("parfor_main_q1_" + std::to_string(idx));
          }
        },
        2);

    const std::string got = q1.take();
    expect_true("parfor team: helper worker ran", st.helper_runs > 0);
    expect_true("parfor team: helper inherited caller queue",
                !st.helper_saw_wrong_queue);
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
      std::mutex mu;
      std::condition_variable cv;
      bool helper_threw = false;
    } st{main_id, {}, {}, false};
    bool caught = false;
    try {
      team.run(
          2, &st,
          [](void* raw, size_t) {
            auto* s = static_cast<ThrowState*>(raw);
            if (std::this_thread::get_id() != s->main_id) {
              bool should_throw = false;
              {
                std::lock_guard<std::mutex> lk(s->mu);
                if (!s->helper_threw) {
                  s->helper_threw = true;
                  should_throw = true;
                  s->cv.notify_all();
                }
              }
              if (should_throw) {
                emit_message("parfor_before_throw");
                throw std::runtime_error("chunk failed");
              }
            } else {
              std::unique_lock<std::mutex> lk(s->mu);
              s->cv.wait_for(lk, std::chrono::seconds(2),
                             [&] { return s->helper_threw; });
            }
          },
          2);
    } catch (const std::runtime_error& e) {
      caught = (std::string(e.what()) == "chunk failed");
    }
    expect_true("parfor team: helper exception rethrown", caught);
    expect_true("parfor team: helper actually threw", st.helper_threw);
    const std::string got = q_throw.take();
    expect_true("parfor team: message before throw captured",
                got.find("parfor_before_throw") != std::string::npos);
  }

  // Third dispatch after q_throw is destroyed, with NO queue installed on the
  // caller (nullptr): helper must observe nullptr, proving TLS was restored
  // after the throwing chunk rather than retaining a dangling pointer.
  // If OS preemption during the first two dispatches caused ParForTeam's
  // adaptive throttle to drop cap to 0, pump kProbe (64) dispatches (waiting
  // only on the probe boundary attempts) to re-open a helper slot on the same
  // worker thread.
  {
    ScopedThreadMessageQueue scope(nullptr);
    struct NullState {
      std::thread::id main_id;
      std::mutex mu;
      std::condition_variable cv;
      int helper_runs = 0;
      bool helper_saw_nonnull = false;
      bool wait_for_helper = true;
    } st{main_id, {}, {}, 0, false, true};
    for (int attempt = 0; attempt < 130 && st.helper_runs == 0; ++attempt) {
      st.wait_for_helper =
          (attempt == 0 || attempt == 63 || attempt == 64 || attempt >= 127);
      team.run(
          2, &st,
          [](void* raw, size_t) {
            auto* s = static_cast<NullState*>(raw);
            if (std::this_thread::get_id() != s->main_id) {
              const bool nonnull = current_thread_message_queue() != nullptr;
              std::lock_guard<std::mutex> lk(s->mu);
              ++s->helper_runs;
              if (nonnull) s->helper_saw_nonnull = true;
              s->cv.notify_all();
            } else if (s->wait_for_helper) {
              std::unique_lock<std::mutex> lk(s->mu);
              s->cv.wait_for(lk, std::chrono::milliseconds(200),
                             [&] { return s->helper_runs > 0; });
            }
          },
          2);
    }
    expect_true("parfor team: helper ran with null queue", st.helper_runs > 0);
    expect_true("parfor team: helper TLS restored to nullptr after throw",
                !st.helper_saw_nonnull);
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

// ---------------------------------------------------------------------------
// 9. Loop bodies with local scratch, inner loops and TargetAdd in branches
// ---------------------------------------------------------------------------
// A trip that builds a scratch vector in an inner loop, sums an inner loop's
// carried accumulator, and adds to the target in both arms of a branch has
// no state that crosses trips: it is accepted, outlined, matches the
// un-outlined loop, and gives the same bits on every thread count and on
// an auto context. A scratch vector declared outside the loop and carried
// from trip to trip is refused.
std::pair<std::shared_ptr<Module>, uint32_t> build_scratch_branch_loop(
    int64_t n, bool carried_scratch) {
  auto m = std::make_shared<Module>();
  m->data_pool.resize((size_t)n);
  for (int64_t i = 0; i < n; ++i)
    m->data_pool[(size_t)i] = std::cos(0.41 * double(i));
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(3), true, true);
  const ValueId y = b.data(Type::vec((int32_t)n), 0);
  const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
  const ValueId t1 = b.extract(theta, {b.constant_i32(1)});
  const ValueId t2 = b.extract(theta, {b.constant_i32(2)});
  const ValueId zeros = b.broadcast(b.constant(0.0), Type::vec(4));
  std::vector<ValueId> outer_init;
  if (carried_scratch) outer_init.push_back(zeros);
  b.for_loop(
      b.constant_i32(0), b.constant_i32((int32_t)(n - 1)), outer_init,
      [&](ValueId iv, const std::vector<ValueId>& carried) {
        const ValueId yi = b.extract(y, {iv});
        // Local scratch: filled element by element in an inner loop.
        const ValueId start = carried_scratch ? carried[0] : zeros;
        const ValueId scratch = b.for_loop(
            b.constant_i32(0), b.constant_i32(3), {start},
            [&](ValueId k, const std::vector<ValueId>& acc) {
              const ValueId kf = b.cast(CastOp::ToF64, k);
              const ValueId v = b.unary(
                  UnaryOp::Tanh,
                  b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, kf, t1), yi));
              return std::vector<ValueId>{b.insert(acc[0], {k}, v)};
            })[0];
        // Inner loop with a carried scalar accumulator over the scratch.
        const ValueId sum = b.for_loop(
            b.constant_i32(0), b.constant_i32(3), {b.constant(0.0)},
            [&](ValueId k, const std::vector<ValueId>& acc) {
              const ValueId e = b.extract(scratch, {k});
              return std::vector<ValueId>{
                  b.binary(BinaryOp::Add, acc[0], b.unary(UnaryOp::Square, e))};
            })[0];
        const ValueId total =
            b.binary(BinaryOp::Add, sum, b.reduce(ReduceOp::Sum, scratch));
        // TargetAdd in both arms of a data-dependent branch.
        b.if_else(
            b.cmp(CmpOp::Gt, yi, b.constant(0.0)),
            [&]() {
              const ValueId d = b.binary(BinaryOp::Sub, yi, t0);
              b.target_add(
                  b.unary(UnaryOp::Neg,
                          b.binary(BinaryOp::Add, b.unary(UnaryOp::Square, d),
                                   b.binary(BinaryOp::Mul, t2, total))));
              return std::vector<ValueId>{};
            },
            [&]() {
              b.target_add(b.unary(
                  UnaryOp::Neg, b.unary(UnaryOp::Log1pExp,
                                        b.binary(BinaryOp::Sub, total, t0))));
              return std::vector<ValueId>{};
            });
        if (carried_scratch) return std::vector<ValueId>{scratch};
        return std::vector<ValueId>{};
      });
  b.set_results({});
  return {std::move(m), fn};
}

OpId first_top_for(const Module& m, uint32_t fn) {
  for (OpId oi : m.region(m.functions[fn].body).ops)
    if (m.op(oi).kind == OpKind::For) return oi;
  return OpId{};
}

void check_scratch_inner_loops_and_branches() {
  constexpr int64_t N = 150;
  {
    auto [m, fn] = build_scratch_branch_loop(N, true);
    const ParForAnalysis a = analyze_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("scratch carried across trips refused", !a.safe);
    expect_true("scratch carried across trips: reason names carried values",
                a.reason.find("loop-carried") != std::string::npos);
    const SegmentedParForAnalysis sa =
        analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true(
        "scratch overwritten each trip is segmented-private: " + sa.reason,
        sa.safe && sa.n_private_slots == 1 && sa.segments.size() == (size_t)N);
    ChunkScope force(ChunkLayer::Loop, 8);
    expect_true("scratch overwritten each trip outlined by segmented pass",
                pass_outline_parfor_loops(*m, fn) == 1);
  }

  const std::vector<double> x = {0.2, -0.45, 0.3};
  auto [oracle_m, oracle_fn] = build_scratch_branch_loop(N, false);
  {
    const ParForAnalysis a = analyze_parfor_loop(
        *oracle_m, oracle_fn, first_top_for(*oracle_m, oracle_fn));
    expect_true("per-trip scratch, inner loops and branch targets accepted: " +
                    a.reason,
                a.safe && a.trip_count == N);
    ChunkScope disable(ChunkLayer::Loop, -1);
    expect_true("scratch oracle not outlined",
                pass_outline_parfor_loops(*oracle_m, oracle_fn) == 0);
  }
  auto oracle_prog = compile_high_module(oracle_m, oracle_fn,
                                         {LiveIn{"theta", 3, true, true}});
  StanLirRunner oracle(oracle_prog);
  std::vector<double> oracle_grad(3, 0.0);
  const double oracle_lp =
      oracle.gradient(nullptr, x.data(), nullptr, oracle_grad.data());

  auto [m, fn] = build_scratch_branch_loop(N, false);
  ChunkScope force(ChunkLayer::Loop, 8);
  expect_true("per-trip scratch loop outlined",
              pass_outline_parfor_loops(*m, fn) == 1);
  auto prog = compile_high_module(m, fn, {LiveIn{"theta", 3, true, true}});

  double ref_lp = 0.0;
  std::vector<double> ref_grad;
  const auto compare = [&](const std::string& label, double lp,
                           const std::vector<double>& g) {
    expect_true(
        label + ": lp matches un-outlined loop",
        std::fabs(lp - oracle_lp) <= 1e-12 * (1 + std::fabs(oracle_lp)));
    for (size_t k = 0; k < g.size(); ++k)
      expect_true(label + ": grad matches un-outlined loop",
                  std::fabs(g[k] - oracle_grad[k]) <=
                      1e-12 * (1 + std::fabs(oracle_grad[k])));
    if (ref_grad.empty()) {
      ref_lp = lp;
      ref_grad = g;
      return;
    }
    expect_true(label + ": lp bit-identical", bits_equal(lp, ref_lp));
    for (size_t k = 0; k < g.size(); ++k)
      expect_true(label + ": grad bit-identical",
                  bits_equal(g[k], ref_grad[k]));
  };
  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4} : std::vector<int>{1};
  for (int tpc : tpcs) {
    std::unique_ptr<ReduceExecutionContext> team;
    if (tpc > 1) team = std::make_unique<ReduceExecutionContext>(tpc);
    StanLirRunner runner(prog);
    for (int rep = 0; rep < 3; ++rep) {
      std::vector<double> g(3, 0.0);
      const double lp =
          runner.gradient(team.get(), x.data(), nullptr, g.data());
      compare("scratch tpc=" + std::to_string(tpc), lp, g);
    }
  }
  if (thread_safe_build()) {
    ParForCostScope long_loop(1e6);
    ReduceExecutionContext spare(4, ReduceExecutionContext::ParForOnly{});
    StanLirRunner runner(prog);
    for (int rep = 0; rep < 4; ++rep) {
      std::vector<double> g(3, 0.0);
      const double lp = runner.gradient(&spare, x.data(), nullptr, g.data());
      compare("scratch auto", lp, g);
    }
  }
}

// ---------------------------------------------------------------------------
// 10. Spare cores on auto: the budget, the measured gate, and the opt-outs
// ---------------------------------------------------------------------------
void check_auto_thread_budget() {
  const bool threads = thread_safe_build();
#if defined(__EMSCRIPTEN__)
  const bool native_threads = false;
#else
  const bool native_threads = threads;
#endif
  const auto expect_budget = [&](int chains, int cores, int want) {
    const int got = auto_threads_per_chain(chains, cores);
    expect_true("auto_threads_per_chain(" + std::to_string(chains) + ", " +
                    std::to_string(cores) + ") = " + std::to_string(got),
                got == (native_threads ? want : 1));
  };
  expect_budget(1, 8, 8);
  expect_budget(1, 64, 8);  // at most 8 threads per chain
  expect_budget(4, 16, 4);  // 16 cores over 4 chains
  expect_budget(4, 10, 2);  // never more than cores in total: 4 * 2 <= 10
  expect_budget(4, 8, 2);
  expect_budget(5, 8, 1);   // 8 / 5 leaves no chain two threads
  expect_budget(8, 8, 1);   // the chains fill the cores
  expect_budget(12, 8, 1);  // more chains than cores
  expect_budget(1, 1, 1);
  expect_budget(0, 8, 1);
  for (int cores = 1; cores <= 40; ++cores)
    for (int chains = 1; chains <= 40; ++chains) {
      const int t = auto_threads_per_chain(chains, cores);
      if (t < 1 || (t > 1 && (chains * t > cores || chains >= cores)))
        expect_true("auto budget never oversubscribes the cores", false);
    }

  // STAN_NUM_THREADS pins the thread count: set to anything non-empty.
#ifdef _WIN32
  const auto set_env = [](const char* v) { _putenv_s("STAN_NUM_THREADS", v); };
  const auto unset_env = [] { _putenv_s("STAN_NUM_THREADS", ""); };
#else
  const auto set_env = [](const char* v) { setenv("STAN_NUM_THREADS", v, 1); };
  const auto unset_env = [] { unsetenv("STAN_NUM_THREADS"); };
#endif
  const char* outer = std::getenv("STAN_NUM_THREADS");
  const std::string saved = outer ? outer : "";
  const bool had = outer != nullptr;
  unset_env();
  expect_true("STAN_NUM_THREADS unset: not pinned", !stan_num_threads_pinned());
  set_env("1");
  expect_true("STAN_NUM_THREADS=1 pins", stan_num_threads_pinned());
  set_env("4");
  expect_true("STAN_NUM_THREADS=4 pins", stan_num_threads_pinned());
  if (had)
    set_env(saved.c_str());
  else
    unset_env();

  // The cgroup CPU quota that caps performance_cores on Linux.
  expect_true("cpu.max: no limit", cgroup_v2_cpu_limit("max 100000\n") == 0);
  expect_true("cpu.max: two CPUs", cgroup_v2_cpu_limit("200000 100000\n") == 2);
  expect_true("cpu.max: 1.5 CPUs round up",
              cgroup_v2_cpu_limit("150000 100000") == 2);
  expect_true("cpu.max: a fraction of a CPU is one",
              cgroup_v2_cpu_limit("10000 100000") == 1);
  expect_true("cpu.max: garbage is no limit",
              cgroup_v2_cpu_limit("") == 0 && cgroup_v2_cpu_limit("x y") == 0 &&
                  cgroup_v2_cpu_limit("200000") == 0 &&
                  cgroup_v2_cpu_limit(nullptr) == 0);
  expect_true("cfs quota: -1 is no limit",
              cgroup_v1_cpu_limit("-1\n", "100000\n") == 0);
  expect_true("cfs quota: four CPUs",
              cgroup_v1_cpu_limit("400000\n", "100000\n") == 4);
  expect_true("cfs quota: zero period is no limit",
              cgroup_v1_cpu_limit("400000", "0") == 0);
#ifndef _WIN32
  {
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() /
        ("stanli_parfor_cpu_max_" + std::to_string(std::rand()));
    {
      std::ofstream out(path);
      out << "300000 100000\n";
    }
    char buf[64];
    const int n = read_small_file(path.string().c_str(), buf, sizeof buf);
    expect_true("read_small_file reads the whole file",
                n == 14 && std::string(buf) == "300000 100000\n");
    expect_true("read_small_file feeds the cpu.max parser",
                cgroup_v2_cpu_limit(buf) == 3);
    char tiny[5];
    expect_true(
        "read_small_file stops at len - 1 and ends with NUL",
        read_small_file(path.string().c_str(), tiny, sizeof tiny) == 4 &&
            std::string(tiny) == "3000");
    std::filesystem::remove(path);
    expect_true("read_small_file: a missing file is -1",
                read_small_file(path.string().c_str(), buf, sizeof buf) == -1);
  }
#endif
  // A container without its own cgroup namespace sees the host's path in
  // /proc/self/cgroup, but mounts only its subtree at /sys/fs/cgroup.
  {
    const char* bind =
        "21 26 0:19 / /proc rw,nosuid - proc proc rw\n"
        "30 26 0:26 /docker/abc /sys/fs/cgroup ro,nosuid shared:9 - cgroup2 "
        "cgroup2 rw\n";
    expect_true("mountinfo: the subtree below the mount root",
                std::string(cgroup_v2_below_mount_root(
                    bind, "/docker/abc/sub")) == "/sub");
    expect_true(
        "mountinfo: the mount root itself",
        std::string(cgroup_v2_below_mount_root(bind, "/docker/abc")).empty());
    expect_true("mountinfo: a path outside the root stays",
                std::string(cgroup_v2_below_mount_root(
                    bind, "/docker/abcd/x")) == "/docker/abcd/x");
    const char* host = "30 26 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
    expect_true("mountinfo: a root mount keeps the path",
                std::string(cgroup_v2_below_mount_root(host, "/user.slice")) ==
                    "/user.slice");
    const char* v1 =
        "30 26 0:26 /docker/abc /sys/fs/cgroup ro - tmpfs tmpfs ro\n";
    expect_true(
        "mountinfo: no cgroup2 mount keeps the path",
        std::string(cgroup_v2_below_mount_root(v1, "/docker/abc/s")) ==
                "/docker/abc/s" &&
            std::string(cgroup_v2_below_mount_root("", "/a")) == "/a" &&
            std::string(cgroup_v2_below_mount_root(nullptr, "/a")) == "/a");
  }
  expect_true("performance_cores is positive", performance_cores() >= 1);

  // The helper threads of auto chains' team runs come from one budget: the
  // cores less the running chains (at least 1). Reservations made at once,
  // even from two threads, never hold more than that.
  {
    const int budget = std::max(0, performance_cores() - active_chains());
    expect_true("helper reservation: none held before",
                reserved_helpers() == 0);
    {
      HelperReservation first(budget + 3);
      expect_true("helper reservation: at most the free cores",
                  first.helpers() == budget && reserved_helpers() == budget);
      HelperReservation second(1);
      expect_true("helper reservation: none left for a second",
                  second.helpers() == 0 && reserved_helpers() == budget);
    }
    expect_true("helper reservation: released", reserved_helpers() == 0);
    HelperReservation none(0);
    expect_true("helper reservation: asking for none takes none",
                none.helpers() == 0 && reserved_helpers() == 0);
    if (native_threads) {
      std::atomic<int> most{0};
      std::vector<std::thread> holders;
      for (int t = 0; t < 4; ++t)
        holders.emplace_back([&] {
          for (int i = 0; i < 2000; ++i) {
            HelperReservation r(2);
            const int held = reserved_helpers();
            int seen = most.load();
            while (held > seen && !most.compare_exchange_weak(seen, held)) {
            }
          }
        });
      for (auto& t : holders) t.join();
      expect_true("helper reservation: concurrent holders stay in the budget",
                  most.load() <= budget && reserved_helpers() == 0);
    }
  }

  // A ParForOnly context starts no threads for reduce_sum-style run():
  // it runs the indices in order on the calling thread.
  {
    ReduceExecutionContext spare(4, ReduceExecutionContext::ParForOnly{});
    expect_true("ParForOnly context reports parfor_only", spare.parfor_only());
    expect_true("ParForOnly context starts no team when built",
                !spare.team_started());
    struct Order {
      std::vector<size_t> seen;
      std::thread::id caller;
      bool other_thread = false;
    } order{{}, std::this_thread::get_id(), false};
    spare.run(6, &order, [](void* s, size_t i) {
      auto& o = *static_cast<Order*>(s);
      o.seen.push_back(i);
      if (std::this_thread::get_id() != o.caller) o.other_thread = true;
    });
    expect_true("ParForOnly run(): indices in order on the caller",
                order.seen == std::vector<size_t>({0, 1, 2, 3, 4, 5}) &&
                    !order.other_thread);
    expect_true("ParForOnly run() starts no team", !spare.team_started());
    ReduceExecutionContext plain(1);
    expect_true("plain context is not parfor_only", !plain.parfor_only());
  }
}

// Builds the MCMC-style loop of check_mcmc_byte_identical_draws, outlined
// into 8 chunks.
std::shared_ptr<StanLirProgram> gate_program() {
  constexpr int64_t N = 120;
  auto m = std::make_shared<Module>();
  m->data_pool.resize((size_t)N);
  for (int64_t i = 0; i < N; ++i)
    m->data_pool[(size_t)i] = std::sin(double(i) * 0.37) * 1.5;
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(2), true, true);
  const ValueId y = b.data(Type::vec((int32_t)N), 0);
  const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
  const ValueId t1 = b.extract(theta, {b.constant_i32(1)});
  b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                        b.binary(BinaryOp::Add, b.unary(UnaryOp::Square, t0),
                                 b.unary(UnaryOp::Square, t1))));
  b.for_loop(b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               const ValueId yi = b.extract(y, {iv});
               const ValueId z =
                   b.binary(BinaryOp::Div, b.binary(BinaryOp::Sub, yi, t0),
                            b.unary(UnaryOp::Exp, t1));
               b.target_add(b.binary(BinaryOp::Sub,
                                     b.binary(BinaryOp::Mul, b.constant(-0.5),
                                              b.unary(UnaryOp::Square, z)),
                                     t1));
               return std::vector<ValueId>{};
             });
  b.set_results({});
  ChunkScope force(ChunkLayer::Loop, 8);
  expect_true("gate program outlined", pass_outline_parfor_loops(*m, fn) == 1);
  return compile_high_module(m, fn, {LiveIn{"theta", 2, true, true}});
}

void check_auto_measured_gate() {
  auto prog = gate_program();
  const std::vector<double> x = {0.3, -0.2};
  StanLirRunner ref_runner(prog);
  std::vector<double> ref_grad(2, 0.0);
  const double ref_lp =
      ref_runner.gradient(nullptr, x.data(), nullptr, ref_grad.data());
  // The dispatch rule reads ChunkScope (Loop) at run time too: keep it for the
  // static work check, as a forced-outlining test needs.
  ChunkScope force(ChunkLayer::Loop, 8);
  const auto run = [&](ReduceExecutionContext* ctx, int evals,
                       const std::string& label) {
    StanLirRunner runner(prog);
    for (int e = 0; e < evals; ++e) {
      std::vector<double> g(2, 0.0);
      const double lp = runner.gradient(ctx, x.data(), nullptr, g.data());
      expect_true(label + ": lp bit-identical", bits_equal(lp, ref_lp));
      expect_true(
          label + ": grad bit-identical",
          bits_equal(g[0], ref_grad[0]) && bits_equal(g[1], ref_grad[1]));
    }
    // A values-only run is never timed.
    runner.set_reduce_context(ctx);
    expect_true(label + ": values-only lp bit-identical",
                bits_equal(runner.forward_values(x.data(), nullptr), ref_lp));
  };

  // A build without threads can never run a team: an auto context there
  // changes nothing, and no site times its loop.
  const bool threads = thread_safe_build();
  const int probes = threads ? kParForAutoProbes : 0;

  // A short loop: two timed serial runs, then serial for good, and the
  // team's threads never start. The runs after the choice touch no
  // counter.
  {
    ParForCostScope short_loop(1000.0);
    ReduceExecutionContext spare(4, ReduceExecutionContext::ParForOnly{});
    const DispatchCounts before = dispatch_counts(ChunkLayer::Loop);
    run(&spare, 6, "auto short loop");
    const DispatchCounts after = dispatch_counts(ChunkLayer::Loop);
    expect_true("auto short loop: timed exactly kParForAutoProbes runs",
                after.auto_probe - before.auto_probe == probes);
    expect_true(
        "auto short loop: one choice to stay serial",
        after.auto_declined - before.auto_declined == (threads ? 1 : 0));
    expect_true("auto short loop: declined runs count nowhere",
                after.serial - before.serial == (threads ? probes : 6 + 1));
    expect_true("auto short loop: never dispatched to a team",
                after.team == before.team);
    expect_true("auto short loop: team threads never started",
                !spare.team_started());
  }

  // A long loop: two timed serial runs, then the team (when the machine
  // has cores to spare for this one chain).
  {
    ParForCostScope long_loop(1e6);
    ReduceExecutionContext spare(4, ReduceExecutionContext::ParForOnly{});
    const DispatchCounts before = dispatch_counts(ChunkLayer::Loop);
    run(&spare, 6, "auto long loop");
    const DispatchCounts after = dispatch_counts(ChunkLayer::Loop);
    const bool can_thread = threads && row_threads(4) > 1;
    expect_true("auto long loop: timed exactly kParForAutoProbes runs",
                after.auto_probe - before.auto_probe == probes);
    expect_true("auto long loop: no choice to stay serial",
                after.auto_declined == before.auto_declined);
    expect_true("auto long loop: team runs after the probes",
                after.team - before.team ==
                    (can_thread ? 6 - kParForAutoProbes + 1 : 0));
    expect_true("auto long loop: team started only when it can thread",
                spare.team_started() == can_thread);
  }

  // A site keeps its choice only for the context it chose under: a new
  // context on the same runner (the next sampling call) chooses afresh,
  // even at the address of the one before.
  if (threads) {
    StanLirRunner runner(prog);
    const auto grad = [&](ReduceExecutionContext* ctx) {
      std::vector<double> g(2, 0.0);
      const double lp = runner.gradient(ctx, x.data(), nullptr, g.data());
      expect_true("auto context reset: bits",
                  bits_equal(lp, ref_lp) && bits_equal(g[0], ref_grad[0]) &&
                      bits_equal(g[1], ref_grad[1]));
    };
    const DispatchCounts before = dispatch_counts(ChunkLayer::Loop);
    {
      ParForCostScope long_loop(1e6);
      auto first = std::make_unique<ReduceExecutionContext>(
          4, ReduceExecutionContext::ParForOnly{});
      for (int e = 0; e < 4; ++e) grad(first.get());
    }
    {
      ParForCostScope short_loop(1000.0);
      auto second = std::make_unique<ReduceExecutionContext>(
          4, ReduceExecutionContext::ParForOnly{});
      for (int e = 0; e < 4; ++e) grad(second.get());
    }
    const DispatchCounts after = dispatch_counts(ChunkLayer::Loop);
    expect_true("auto context reset: each context timed the loop",
                after.auto_probe - before.auto_probe == 2 * kParForAutoProbes);
    expect_true("auto context reset: the second context declined",
                after.auto_declined - before.auto_declined == 1);
  }

  // A site that chose the team from interpreted runs alone times its loop
  // again, once, when generated code arrives, and here finds it short.
  if (threads) {
    ReduceExecutionContext spare(4, ReduceExecutionContext::ParForOnly{});
    StanLirRunner runner(prog);
    const auto grad = [&] {
      std::vector<double> g(2, 0.0);
      const double lp = runner.gradient(&spare, x.data(), nullptr, g.data());
      expect_true("auto native recheck: bits",
                  bits_equal(lp, ref_lp) && bits_equal(g[0], ref_grad[0]) &&
                      bits_equal(g[1], ref_grad[1]));
    };
    const bool can_thread = row_threads(4) > 1;
    const DispatchCounts before = dispatch_counts(ChunkLayer::Loop);
    {
      ParForCostScope interpreted_long(1e6, /*native=*/false);
      for (int e = 0; e < kParForAutoMaxProbes + 2; ++e) grad();
    }
    const DispatchCounts mid = dispatch_counts(ChunkLayer::Loop);
    expect_true("auto native recheck: kParForAutoMaxProbes interpreted runs",
                mid.auto_probe - before.auto_probe == kParForAutoMaxProbes);
    expect_true("auto native recheck: then the team",
                mid.team - before.team == (can_thread ? 2 : 0) &&
                    mid.auto_declined == before.auto_declined);
    {
      ParForCostScope native_short(1000.0, /*native=*/true);
      for (int e = 0; e < 5; ++e) grad();
    }
    const DispatchCounts after = dispatch_counts(ChunkLayer::Loop);
    expect_true("auto native recheck: generated code timed again",
                after.auto_probe - mid.auto_probe == kParForAutoProbes);
    expect_true(
        "auto native recheck: the short loop then stays serial",
        after.auto_declined - mid.auto_declined == 1 && after.team == mid.team);
  }

  // A choice to stay serial is not final: the first gradients of a chain
  // (initialization, the first warmup steps) can be far cheaper than the
  // ones after them. The site times its loop again after
  // kParForAutoRecheckRuns more gradient runs, and the wait doubles after
  // each further choice to stay serial.
  if (threads) {
    ReduceExecutionContext spare(4, ReduceExecutionContext::ParForOnly{});
    StanLirRunner runner(prog);
    const auto grad = [&] {
      std::vector<double> g(2, 0.0);
      const double lp = runner.gradient(&spare, x.data(), nullptr, g.data());
      expect_true("auto recheck: bits", bits_equal(lp, ref_lp) &&
                                            bits_equal(g[0], ref_grad[0]) &&
                                            bits_equal(g[1], ref_grad[1]));
    };
    const auto runs = [&](int n) {
      for (int e = 0; e < n; ++e) grad();
    };
    const bool can_thread = row_threads(4) > 1;
    const DispatchCounts before = dispatch_counts(ChunkLayer::Loop);
    {
      // Short at first: two probes, a choice to stay serial, then one run
      // short of the wait.
      ParForCostScope short_loop(1000.0);
      runs(kParForAutoProbes + (int)kParForAutoRecheckRuns - 1);
    }
    const DispatchCounts mid = dispatch_counts(ChunkLayer::Loop);
    expect_true("auto recheck: no new probe before the wait is over",
                mid.auto_probe - before.auto_probe == kParForAutoProbes &&
                    mid.auto_declined - before.auto_declined == 1 &&
                    mid.team == before.team);
    {
      // Long later: the next run starts the new probes, which pick the team.
      ParForCostScope long_loop(1e6);
      runs(kParForAutoProbes + 3);
    }
    const DispatchCounts after = dispatch_counts(ChunkLayer::Loop);
    expect_true("auto recheck: timed the loop again",
                after.auto_probe - mid.auto_probe == kParForAutoProbes);
    expect_true("auto recheck: then the team",
                after.auto_declined == mid.auto_declined &&
                    after.team - mid.team == (can_thread ? 3 : 0));
  }
  if (threads) {
    ReduceExecutionContext spare(4, ReduceExecutionContext::ParForOnly{});
    StanLirRunner runner(prog);
    ParForCostScope short_loop(1000.0);
    const DispatchCounts before = dispatch_counts(ChunkLayer::Loop);
    const auto run_n = [&](int64_t n) {
      for (int64_t e = 0; e < n; ++e) {
        std::vector<double> g(2, 0.0);
        runner.gradient(&spare, x.data(), nullptr, g.data());
      }
    };
    // Probes, the first wait, the second probes, then the doubled wait
    // less one run: no third look yet.
    run_n(kParForAutoProbes + kParForAutoRecheckRuns + kParForAutoProbes - 1 +
          2 * kParForAutoRecheckRuns - 1);
    const DispatchCounts mid = dispatch_counts(ChunkLayer::Loop);
    expect_true("auto recheck backoff: two looks, two choices to stay serial",
                mid.auto_probe - before.auto_probe == 2 * kParForAutoProbes &&
                    mid.auto_declined - before.auto_declined == 2);
    run_n(1);
    const DispatchCounts after = dispatch_counts(ChunkLayer::Loop);
    expect_true(
        "auto recheck backoff: the third look after twice the wait",
        after.auto_probe - mid.auto_probe == 1 && after.team == before.team);
  }

  // Without generated code a site waits for kParForAutoMaxProbes timed
  // runs; with the clock (no cost override) it still gives the same bits.
  {
    ReduceExecutionContext spare(2, ReduceExecutionContext::ParForOnly{});
    run(&spare, kParForAutoMaxProbes + 2, "auto measured by the clock");
  }

  // An explicit team (threads_per_chain > 1) is not gated: it dispatches
  // from the first gradient, as before.
  if (thread_safe_build() && row_threads(2) > 1) {
    ParForCostScope short_loop(1000.0);
    ReduceExecutionContext team(2);
    const DispatchCounts before = dispatch_counts(ChunkLayer::Loop);
    run(&team, 3, "explicit team");
    const DispatchCounts after = dispatch_counts(ChunkLayer::Loop);
    expect_true("explicit team: every gradient dispatched",
                after.team - before.team == 3 + 1 &&
                    after.auto_probe == before.auto_probe);
  }
}

// A loop under kLoopChunkCost.split_min_ns is not outlined, so auto gives it
// nothing: no OP_PAR_FOR runs at all.
void check_tiny_loop_stays_serial() {
  auto m = std::make_shared<Module>();
  m->data_pool = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId mu = b.param(Type::scalar(), true, true);
  const ValueId y = b.data(Type::vec(8), 0);
  b.for_loop(b.constant_i32(0), b.constant_i32(7), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               const ValueId d =
                   b.binary(BinaryOp::Sub, b.extract(y, {iv}), mu);
               b.target_add(b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, d)));
               return std::vector<ValueId>{};
             });
  b.set_results({});
  const ParForAnalysis a = analyze_parfor_loop(*m, fn, first_top_for(*m, fn));
  expect_true("tiny loop: safe but far below kLoopChunkCost.split_min_ns",
              a.safe && a.work_ns < kLoopChunkCost.split_min_ns);
  ChunkScope defaults(ChunkLayer::Loop, 0);
  expect_true("tiny loop not outlined by default",
              pass_outline_parfor_loops(*m, fn) == 0);
  auto prog = compile_high_module(m, fn, {LiveIn{"mu", 1, true, true}});
  ReduceExecutionContext spare(4, ReduceExecutionContext::ParForOnly{});
  StanLirRunner runner(prog);
  const DispatchCounts before = dispatch_counts(ChunkLayer::Loop);
  const double x = 0.25;
  double g = 0.0;
  runner.gradient(&spare, &x, nullptr, &g);
  const DispatchCounts after = dispatch_counts(ChunkLayer::Loop);
  expect_true("tiny loop: no OP_PAR_FOR ran",
              after.team == before.team && after.serial == before.serial);
  expect_true("tiny loop: no team started", !spare.team_started());
}

// Two chains sampled at once, each on its own clone and auto context:
// bit-identical draws to one thread per chain, gated per chain.
void check_auto_multichain_draws() {
  auto prog = gate_program();
  ModelProgram mp;
  mp.program = prog;
  mp.slot_lens = {2};
  NutsConfig cfg;
  cfg.seed = 777;
  cfg.chain_id = 1;
  cfg.warmup = 20;
  cfg.samples = 20;
  ChunkScope force(ChunkLayer::Loop, 8);
  const auto sample = [&](bool spare_cores, DispatchCounts* delta) {
    Executor base(mp);
    auto clones = clone_executors(base, 1);
    std::vector<Executor*> execs{&base, clones[0].get()};
    std::vector<std::unique_ptr<ReduceExecutionContext>> contexts;
    if (spare_cores)
      for (Executor* e : execs) {
        contexts.push_back(std::make_unique<ReduceExecutionContext>(
            2, ReduceExecutionContext::ParForOnly{}));
        e->set_reduce_context(contexts.back().get());
      }
    const DispatchCounts before = dispatch_counts(ChunkLayer::Loop);
    auto res = run_nuts_chains(execs, cfg, 2);
    const DispatchCounts after = dispatch_counts(ChunkLayer::Loop);
    *delta = {after.team - before.team, after.serial - before.serial,
              after.auto_probe - before.auto_probe,
              after.auto_declined - before.auto_declined};
    for (Executor* e : execs) e->set_reduce_context(nullptr);
    return res;
  };
  DispatchCounts serial_delta, auto_delta;
  const auto serial = sample(false, &serial_delta);
  ParForCostScope long_loop(1e6);
  const auto spare = sample(true, &auto_delta);
  expect_true("auto multichain: both runs have 2 chains",
              serial.size() == 2 && spare.size() == 2);
  for (size_t c = 0; c < serial.size() && c < spare.size(); ++c) {
    expect_true("auto multichain: chain ran",
                serial[c].error.empty() && spare[c].error.empty());
    bool same = serial[c].draws.size() == spare[c].draws.size();
    for (size_t s = 0; same && s < serial[c].draws.size(); ++s) {
      same = serial[c].draws[s].size() == spare[c].draws[s].size();
      for (size_t j = 0; same && j < serial[c].draws[s].size(); ++j)
        same = bits_equal(serial[c].draws[s][j], spare[c].draws[s][j]);
    }
    expect_true("auto multichain: chain " + std::to_string(c) +
                    " draws byte-identical to one thread per chain",
                same);
  }
  expect_true("auto multichain: one thread per chain never probes",
              serial_delta.auto_probe == 0 && serial_delta.team == 0);
  expect_true("auto multichain: each chain timed its own loop",
              auto_delta.auto_probe ==
                  (thread_safe_build() ? 2 * kParForAutoProbes : 0));
  // Two chains at once leave each a team of 2 when there are at least 4
  // cores.
  if (thread_safe_build() && performance_cores() >= 4)
    expect_true("auto multichain: the long loop ran on the teams",
                auto_delta.team > 0);
}

// A loop whose chunks call Accelerate (a 32 x 32 matrix product per trip).
// With parallel_blas on, a chunk runs under the BLAS policy of a team's
// threads on the chain's thread too: Accelerate on the calling thread
// alone. So the serial run, a team and an auto chain give the same bits,
// and no chunk asks Accelerate for its own threads.
std::shared_ptr<StanLirProgram> blas_loop_program() {
  constexpr int32_t K = 32, N = 48;
  auto m = std::make_shared<Module>();
  m->data_pool.resize((size_t)K * K);
  for (int32_t i = 0; i < K * K; ++i)
    m->data_pool[(size_t)i] = std::cos(double(i) * 0.11) * 0.25;
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(K * K), true, true);
  const ValueId a = b.data(Type::vec(K * K), 0);
  KernelSite gemm;
  expect_true("blas loop: GEMM site binds",
              bind_kernel_site(OP_GEMM, 0, {K * K, K * K}, K * K, {K, K, K},
                               nullptr, &gemm));
  const uint32_t sid = b.add_site(std::move(gemm));
  b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               const ValueId c =
                   b.call_kernel(sid, {a, theta}, {Type::vec(K * K)})[0];
               const ValueId ci = b.extract(c, {iv});
               b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                                     b.unary(UnaryOp::Square, ci)));
               return std::vector<ValueId>{};
             });
  b.set_results({});
  ChunkScope force(ChunkLayer::Loop, 8);
  expect_true("blas loop outlined", pass_outline_parfor_loops(*m, fn) == 1);
  return compile_high_module(m, fn, {LiveIn{"theta", K * K, true, true}});
}

void check_blas_chunks_same_policy() {
  auto prog = blas_loop_program();
  ChunkScope force(ChunkLayer::Loop, 8);
  std::vector<double> x(32 * 32);
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(double(i) * 0.37);
  const ParallelBlasScope parallel_blas(true);
  std::vector<double> ref_grad(x.size(), 0.0);
  double ref_lp = 0.0;
  {
    StanLirRunner runner(prog);
    ref_lp = runner.gradient(nullptr, x.data(), nullptr, ref_grad.data());
  }
  const auto same = [&](double lp, const std::vector<double>& g) {
    if (!bits_equal(lp, ref_lp)) return false;
    for (size_t k = 0; k < g.size(); ++k)
      if (!bits_equal(g[k], ref_grad[k])) return false;
    return true;
  };
#ifdef STANLI_ACCELERATE
  const uint64_t calls_before = blas::call_count();
#endif
  const uint64_t threaded_before = BlasCallThreads::threaded_count();
  {
    StanLirRunner runner(prog);
    for (int rep = 0; rep < 3; ++rep) {
      std::vector<double> g(x.size(), 0.0);
      const double lp = runner.gradient(nullptr, x.data(), nullptr, g.data());
      expect_true("blas loop serial: bit-identical", same(lp, g));
    }
  }
#ifdef STANLI_ACCELERATE
  if (accelerated_kernels_active())
    expect_true("blas loop serial: chunks call Accelerate",
                blas::call_count() > calls_before);
#endif
  expect_true("blas loop serial: no chunk asks for Accelerate's threads",
              BlasCallThreads::threaded_count() == threaded_before);
  if (!thread_safe_build()) return;
  for (int tpc : {2, 4}) {
    ReduceExecutionContext team(tpc);
    StanLirRunner runner(prog);
    for (int rep = 0; rep < 2; ++rep) {
      std::vector<double> g(x.size(), 0.0);
      const double lp = runner.gradient(&team, x.data(), nullptr, g.data());
      expect_true("blas loop team tpc=" + std::to_string(tpc) +
                      ": bit-identical to serial",
                  same(lp, g));
    }
  }
  {
    ParForCostScope long_loop(1e6);
    ReduceExecutionContext spare(4, ReduceExecutionContext::ParForOnly{});
    StanLirRunner runner(prog);
    for (int rep = 0; rep < kParForAutoProbes + 2; ++rep) {
      std::vector<double> g(x.size(), 0.0);
      const double lp = runner.gradient(&spare, x.data(), nullptr, g.data());
      expect_true("blas loop auto: bit-identical to serial", same(lp, g));
    }
  }
  expect_true("blas loop: no chunk anywhere asks for Accelerate's threads",
              BlasCallThreads::threaded_count() == threaded_before);
}

// ---------------------------------------------------------------------------
// A parameter-free data-dependent While on a later trip must not speculate
// past an earlier trip's reject(): with spin = [0, 1, ..., 1], trip 0 rejects
// "first" when theta > 0 before reaching trip 1..N-1. Refusing While keeps
// the loop serial so both 1 and 2 threads return "first" promptly.
// ---------------------------------------------------------------------------
void check_while_after_reject_does_not_hang() {
  constexpr int64_t N = 16;
  auto m = std::make_shared<Module>();
  m->data_pool.assign((size_t)N, 1.0);
  m->data_pool[0] = 0.0;
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::scalar(), true, true);
  const ValueId spin = b.data(Type::vec((int32_t)N), 0);
  const ValueId lo = b.constant_i32(0);
  const ValueId hi = b.constant_i32((int32_t)(N - 1));
  b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
    const ValueId first = b.cmp(CmpOp::Eq, iv, b.constant_i32(0));
    const ValueId pos = b.cmp(CmpOp::Gt, theta, b.constant(0.0));
    const ValueId should_reject = b.binary(BinaryOp::And, first, pos);
    b.if_else(
        should_reject,
        [&]() {
          b.reject("first");
          return std::vector<ValueId>{};
        },
        [&]() { return std::vector<ValueId>{}; });
    const ValueId s = b.extract(spin, {iv});
    const auto w = b.while_loop(
        {b.constant(0.0)},
        [&](const std::vector<ValueId>& c) {
          return std::make_pair(b.cmp(CmpOp::Ne, s, b.constant(0.0)), c);
        },
        [&](const std::vector<ValueId>& c) {
          return std::vector<ValueId>{
              b.binary(BinaryOp::Add, c[0], b.constant(1.0))};
        });
    const ValueId term =
        b.binary(BinaryOp::Add,
                 b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, theta)), w[0]);
    b.target_add(term);
    return std::vector<ValueId>{};
  });
  b.set_results({});

  ChunkScope force(ChunkLayer::Loop, 4);
  expect_true("reject+while loop is not outlined",
              pass_outline_parfor_loops(*m, fn) == 0);
  auto prog = compile_high_module(m, fn, {LiveIn{"theta", 1, true, true}});

  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2} : std::vector<int>{1};
  for (int tpc : tpcs) {
    std::unique_ptr<ReduceExecutionContext> team;
    if (tpc > 1) team = std::make_unique<ReduceExecutionContext>(tpc);
    StanLirRunner runner(prog);
    const double theta_val = 1.0;
    double grad = 0.0;
    std::string caught;
    try {
      (void)runner.gradient(team.get(), &theta_val, nullptr, &grad);
    } catch (const std::exception& e) {
      caught = e.what();
    }
    expect_true("reject+while tpc=" + std::to_string(tpc) +
                    " throws \"first\" (" + caught + ")",
                caught.find("first") != std::string::npos);
  }
}

// ---------------------------------------------------------------------------
// Stan models (tests/fixtures/parfor_*.stan) through the whole compiler: a
// loop with a per-trip local vector, an inner loop and log_sum_exp; one with
// matrix callouts and a While that reads only data (whose While remains in the
// parent and never enters an OP_PAR_FOR child); one of density callouts; one
// whose trips reject or raise domain errors at scattered trips. With the loop
// cut into 8 chunks, lp, gradient and the error that reaches the caller are
// bit-identical at threads_per_chain 1, 2, 4 and 8, over points visited
// forward, backward and forward again, so that every runner sees chunks that
// another runner ran before. Loops that must stay serial (a value carried from
// trip to trip, a While inside the loop body, and a solver call, whose kernel
// state one runner keeps per site) are not outlined even when outlining is
// forced, and still give the same bits.
// ---------------------------------------------------------------------------
struct StanParforCase {
  std::string name;
  bool outlined = true;
  // Unconstrained points; empty: generated from the parameter count.
  std::vector<std::vector<double>> points;
};

// Each fixture's data is tests/fixtures/<name>.json.
std::vector<StanParforCase> stan_parfor_cases() {
  StanParforCase reject{"parfor_reject"};
  // (mu, nu): no failure, rejects, domain errors, and both at once, at
  // trips scattered over the chunks.
  reject.points = {
      {-3.0, 0.0}, {1.0, 0.0}, {-3.0, -1.5}, {0.9, -1.3}, {0.6, -0.8}};
  return {{"parfor_mixture_scratch"}, {"parfor_while_matrix"},
          {"parfor_densities"},       reject,
          {"parfor_carried", false},  {"parfor_while_param", false},
          {"parfor_integrate", false}};
}

struct StanParforEval {
  double lp = 0.0;
  std::vector<double> grad;
  std::string error;
};

bool same_eval(const StanParforEval& a, const StanParforEval& b) {
  if (a.error != b.error || a.grad.size() != b.grad.size()) return false;
  if (!a.error.empty()) return true;
  if (!bits_equal(a.lp, b.lp)) return false;
  for (size_t i = 0; i < a.grad.size(); ++i)
    if (!bits_equal(a.grad[i], b.grad[i])) return false;
  return true;
}

// The first trip n of parfor_reject that fails at (mu, nu), and whether it
// rejects (rather than raising a domain error), as a serial loop sees it.
// The fixture's data is y[n] = 2 sin(1.3 n).
std::pair<int, bool> first_reject_failure(double mu, double nu) {
  for (int n = 1; n <= 200; ++n) {
    const double y = 2 * std::sin(1.3 * n);
    if (y + mu > 2.5) return {n, true};
    if (!(nu + 3 - y > 0)) return {n, false};
  }
  return {0, false};
}

// The gradients of `ex` at the case's points, visited forward, backward and
// forward again.
std::vector<StanParforEval> evaluate_points(const StanParforCase& c,
                                            Executor& ex) {
  const int64_t n = ex.n_params();
  std::vector<std::vector<double>> points = c.points;
  if (points.empty())
    for (int p = 0; p < 4; ++p) {
      std::vector<double> q((size_t)n);
      for (int64_t i = 0; i < n; ++i)
        q[(size_t)i] = 0.4 * std::sin(1.3 * (double)i + 0.7 * p + 0.2);
      points.push_back(q);
    }
  std::vector<size_t> order;
  for (size_t p = 0; p < points.size(); ++p) order.push_back(p);
  for (size_t p = points.size(); p-- > 0;) order.push_back(p);
  for (size_t p = 0; p < points.size(); ++p) order.push_back(p);
  std::vector<StanParforEval> evals;
  for (size_t p : order) {
    StanParforEval e;
    e.grad.assign((size_t)n, 0.0);
    std::copy(points[p].begin(), points[p].end(), ex.params_data());
    try {
      e.lp = ex.gradient(e.grad.data());
    } catch (const std::domain_error& err) {
      e.error = std::string("domain: ") + err.what();
    } catch (const std::exception& err) {
      e.error = std::string("error: ") + err.what();
    }
    evals.push_back(std::move(e));
  }
  return evals;
}

void check_stan_models_threads_bit_exact() {
  const std::vector<int> thread_counts =
      thread_safe_build() ? std::vector<int>{1, 2, 4, 8} : std::vector<int>{1};
  for (const StanParforCase& c : stan_parfor_cases()) {
    const std::string mir = slurp("tests/fixtures/" + c.name + ".mir");
    const DataMap data =
        DataMap::from_json(slurp("tests/fixtures/" + c.name + ".json"));
    std::vector<StanParforEval> reference;
    {
      // 8 chunks whatever the loop's estimated work, so that small data
      // reaches every thread count.
      ChunkScope force(ChunkLayer::Loop, 8);
      for (int tpc : thread_counts) {
        const std::string tag = c.name + " tpc=" + std::to_string(tpc);
        CompiledModel cm;
        try {
          cm = compile_model(mir, data, 1, CompileOptions{});
        } catch (const std::exception& e) {
          expect_true(tag + ": compiles (" + e.what() + ")", false);
          break;
        }
        expect_true(
            tag + (c.outlined ? ": loop outlined" : ": loop not outlined"),
            c.outlined == !cm.parfor_chunks.empty());
        const size_t sites = cm.parfor_chunks.size();
        // No outlined OP_PAR_FOR child may contain a While loop.
        if (cm.program.program && cm.program.program->module) {
          bool any_child_while = false;
          for (const auto& s : cm.program.program->module->sites) {
            if (s.opcode != OP_PAR_FOR) continue;
            const auto* spec = static_cast<const ParForSpec*>(s.udata.get());
            if (!spec || !spec->program || !spec->program->module) continue;
            const Module& cmod = *spec->program->module;
            for (uint32_t oi = 0; oi < cmod.num_ops(); ++oi)
              if (cmod.op(OpId{oi}).kind == OpKind::While)
                any_child_while = true;
          }
          expect_true(tag + ": no OP_PAR_FOR child contains a While loop",
                      !any_child_while);
        }
        Executor ex(std::move(cm.program));
        ReduceExecutionContext team(tpc);
        if (tpc > 1) ex.set_reduce_context(&team);
        const DispatchCounts before = dispatch_counts(ChunkLayer::Loop);
        const std::vector<StanParforEval> evals = evaluate_points(c, ex);
        const DispatchCounts after = dispatch_counts(ChunkLayer::Loop);
        if (!c.outlined) {
          expect_true(
              tag + ": no OP_PAR_FOR ran",
              after.team == before.team && after.serial == before.serial);
        } else if (tpc > 1 && row_threads(tpc) > 1) {
          // Every run of every outlined loop, failing evaluations included
          // up to the loop that throws: at least one per evaluation, at
          // most one per evaluation and site, and none on the calling
          // thread.
          const int64_t runs = after.team - before.team;
          expect_true(tag + ": every outlined loop ran on the team",
                      runs >= (int64_t)evals.size() &&
                          runs <= (int64_t)(evals.size() * sites) &&
                          after.serial == before.serial);
        }
        if (tpc == 1) {
          reference = evals;
          bool any_ok = false;
          for (const auto& e : evals) any_ok = any_ok || e.error.empty();
          expect_true(tag + ": some point evaluates", any_ok);
          continue;
        }
        bool all_same = evals.size() == reference.size();
        for (size_t k = 0; all_same && k < evals.size(); ++k)
          all_same = same_eval(evals[k], reference[k]);
        expect_true(tag + ": lp, gradient and errors bit-identical to tpc=1",
                    all_same);
      }
    }
    if (c.outlined && !reference.empty()) {
      // An independent reference: the same model with outlining off (both via
      // ChunkScope and via CompileOptions::outline_parfor = false, as pinned
      // threads_per_chain == 1 sets), so that every loop runs in place. The
      // outlined loop sums its chunks in another order, so values agree to
      // rounding; the error that reaches the caller is the same.
      for (int mode = 0; mode < 2; ++mode) {
        CompileOptions opts;
        opts.outline_parfor = (mode == 0);
        ChunkScope scope(ChunkLayer::Loop, mode == 0 ? -1 : 8);
        CompiledModel cm = compile_model(mir, data, 1, opts);
        const std::string why =
            mode == 0 ? ": not outlined with outlining off"
                      : ": not outlined with outline_parfor=false";
        expect_true(c.name + why, cm.parfor_chunks.empty());
        Executor ex(std::move(cm.program));
        const std::vector<StanParforEval> serial = evaluate_points(c, ex);
        bool close = serial.size() == reference.size();
        for (size_t k = 0; close && k < serial.size(); ++k) {
          const StanParforEval& a = reference[k];
          const StanParforEval& b = serial[k];
          close = a.error == b.error && a.grad.size() == b.grad.size();
          if (!close || !a.error.empty()) continue;
          close = std::fabs(a.lp - b.lp) <= 1e-12 * (1.0 + std::fabs(b.lp));
          for (size_t i = 0; close && i < a.grad.size(); ++i)
            close = std::fabs(a.grad[i] - b.grad[i]) <=
                    1e-12 * (1.0 + std::fabs(b.grad[i]));
        }
        expect_true(
            c.name + (mode == 0
                          ? ": outlined loop agrees with loop in place"
                          : ": outline_parfor=false agrees with outlined"),
            close);
      }
    }
    if (c.name == "parfor_reject" && !reference.empty()) {
      // The serial loop's first failure is what every thread count reports.
      for (size_t p = 0; p < c.points.size(); ++p) {
        const auto [trip, rejects] =
            first_reject_failure(c.points[p][0], c.points[p][1]);
        const std::string& err = reference[p].error;
        if (trip == 0) {
          expect_true("parfor_reject: point " + std::to_string(p) + " passes",
                      err.empty());
        } else if (rejects) {
          expect_true("parfor_reject: point " + std::to_string(p) +
                          " rejects at trip " + std::to_string(trip),
                      err.find("trip " + std::to_string(trip) + " rejected") !=
                          std::string::npos);
        } else {
          const double scale = c.points[p][1] + 3 - 2 * std::sin(1.3 * trip);
          char want[64];
          std::snprintf(want, sizeof want, "is %g,", scale);
          expect_true("parfor_reject: point " + std::to_string(p) +
                          " domain error at trip " + std::to_string(trip),
                      err.rfind("domain: ", 0) == 0 &&
                          err.find("Scale parameter") != std::string::npos &&
                          err.find(want) != std::string::npos);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 15. Data-segmented OP_PAR_FOR for resetting-recurrence loops
// ---------------------------------------------------------------------------
std::pair<std::shared_ptr<Module>, uint32_t> build_segmented_classes_loop(
    bool vary_vec80 = false) {
  constexpr int64_t N = 20;  // i=0 prologue, i=1..19 -> 5 segments
  auto m = std::make_shared<Module>();
  m->data_pool.resize((size_t)(N + 80));
  for (int64_t i = 0; i < N; ++i)
    m->data_pool[(size_t)i] = std::sin(0.37 * double(i) + 0.1);
  for (int64_t j = 0; j < 80; ++j)
    m->data_pool[(size_t)(N + j)] = 0.05 * double((j % 7) - 3);
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(3), true, true);
  const ValueId xs = b.data(Type::vec((int32_t)N), 0);
  const ValueId big_data = b.data(Type::vec(80), (uint32_t)N);
  const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
  const ValueId t1 = b.extract(theta, {b.constant_i32(1)});
  const ValueId t2 = b.extract(theta, {b.constant_i32(2)});
  const ValueId z2 = b.broadcast(b.constant(0.0), Type::vec(2));
  const ValueId c0 = b.constant(0.0);
  const ValueId ci0 = b.constant_i32(0);
  const ValueId ci1 = b.constant_i32(1);

  // Slots: 0=ReadOnly(vec2), 1=Hybrid(vec2), 2=Private(f64),
  //        3=DataCarried(i32 counter, used post-loop),
  //        4=DataCarried(vec80 constant, >64 regression test)
  const auto out = b.for_loop(
      ci0, b.constant_i32((int32_t)(N - 1)), {z2, z2, c0, ci0, big_data},
      [&](ValueId iv, const std::vector<ValueId>& st) {
        const ValueId xi = b.extract(xs, {iv});
        const ValueId is_prol = b.cmp(CmpOp::Eq, iv, ci0);
        const ValueId mod4 = b.binary(BinaryOp::IMod, iv, b.constant_i32(4));
        const ValueId is_reset = b.cmp(CmpOp::Eq, mod4, ci1);

        auto updated = b.if_else(
            is_prol,
            [&]() {
              ValueId ro = b.insert(st[0], {ci0}, t0);
              ro = b.insert(ro, {ci1}, t1);
              ValueId hyb = b.insert(
                  st[1], {ci0}, b.binary(BinaryOp::Mul, t0, b.constant(1.5)));
              hyb = b.insert(hyb, {ci1}, c0);
              return std::vector<ValueId>{ro, hyb, t2,
                                          b.binary(BinaryOp::IAdd, st[3], ci1)};
            },
            [&]() {
              // Data-only while loop that terminates in 2 trips.
              const ValueId wsteps = b.while_loop(
                  {ci0},
                  [&](const std::vector<ValueId>& wc) {
                    return std::make_pair(
                        b.cmp(CmpOp::Lt, wc[0], b.constant_i32(2)), wc);
                  },
                  [&](const std::vector<ValueId>& wc) {
                    return std::vector<ValueId>{
                        b.binary(BinaryOp::IAdd, wc[0], ci1)};
                  })[0];
              const ValueId wf = b.cast(CastOp::ToF64, wsteps);
              const ValueId ro0 = b.extract(st[0], {ci0});
              const ValueId ro1 = b.extract(st[0], {ci1});
              const ValueId hyb0 = b.extract(st[1], {ci0});
              const ValueId big_e = b.extract(
                  st[4], {b.binary(BinaryOp::IMod, iv, b.constant_i32(80))});
              const ValueId cur_priv = b.select(is_reset, c0, st[2]);
              const ValueId base_hyb = b.if_else(
                  is_reset, [&]() { return std::vector<ValueId>{c0}; },
                  [&]() {
                    return std::vector<ValueId>{b.extract(st[1], {ci1})};
                  })[0];
              const ValueId next_hyb1 =
                  b.binary(BinaryOp::Add, base_hyb,
                           b.binary(BinaryOp::Mul, t2,
                                    b.binary(BinaryOp::Add, xi, big_e)));
              const ValueId next_hyb = b.insert(st[1], {ci1}, next_hyb1);
              const ValueId next_priv = b.binary(
                  BinaryOp::Add, cur_priv,
                  b.binary(BinaryOp::Mul, b.binary(BinaryOp::Add, ro0, hyb0),
                           b.binary(BinaryOp::Add, xi, wf)));
              b.target_add(b.unary(
                  UnaryOp::Neg,
                  b.unary(UnaryOp::Square,
                          b.binary(BinaryOp::Sub, next_priv,
                                   b.binary(BinaryOp::Add, ro1, next_hyb1)))));
              return std::vector<ValueId>{st[0], next_hyb, next_priv,
                                          b.binary(BinaryOp::IAdd, st[3], ci1)};
            });
        const ValueId next_vec80 =
            vary_vec80
                ? b.insert(st[4],
                           {b.binary(BinaryOp::IMod, iv, b.constant_i32(80))},
                           b.cast(CastOp::ToF64, iv))
                : st[4];
        return std::vector<ValueId>{updated[0], updated[1], updated[2],
                                    updated[3], next_vec80};
      });
  // Use ReadOnly slot 0 and DataCarried slot 3 after the loop.
  b.target_add(b.binary(BinaryOp::Mul, b.extract(out[0], {ci0}),
                        b.cast(CastOp::ToF64, out[3])));
  b.set_results({});
  return {std::move(m), fn};
}

void check_segmented_prologue_and_classes() {
  const std::vector<double> x = {0.2, -0.35, 0.15};
  auto [om, ofn] = build_segmented_classes_loop();
  const SegmentedParForAnalysis a =
      analyze_segmented_parfor_loop(*om, ofn, first_top_for(*om, ofn));
  expect_true("segmented classes accepted: " + a.reason, a.safe);
  expect_true("segmented classes prologue_end == 0", a.prologue_end == 0);
  expect_true("segmented classes segments == 5", a.segments.size() == 5);
  expect_true("segmented classes readonly == 1", a.n_readonly_slots == 1);
  expect_true("segmented classes hybrid == 1", a.n_hybrid_slots == 1);
  expect_true("segmented classes private == 1", a.n_private_slots == 1);
  expect_true("segmented classes data_carried == 2",
              a.n_data_carried_slots == 2);

  {
    ChunkScope disable(ChunkLayer::Loop, -1);
    expect_true("segmented oracle not outlined",
                pass_outline_parfor_loops(*om, ofn) == 0);
  }
  auto oprog = compile_high_module(om, ofn, {LiveIn{"theta", 3, true, true}});
  StanLirRunner orunner(oprog);
  std::vector<double> og(3, 0.0);
  const double olp = orunner.gradient(nullptr, x.data(), nullptr, og.data());

  auto [m, fn] = build_segmented_classes_loop();
  ChunkScope force(ChunkLayer::Loop, 4);
  expect_true("segmented classes outlined == 1",
              pass_outline_parfor_loops(*m, fn) == 1);
  auto prog = compile_high_module(m, fn, {LiveIn{"theta", 3, true, true}});

  double ref_lp = 0.0;
  std::vector<double> ref_g;
  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4, 8} : std::vector<int>{1};
  for (int tpc : tpcs) {
    std::unique_ptr<ReduceExecutionContext> ctx;
    if (tpc > 1)
      ctx = std::make_unique<ReduceExecutionContext>(
          tpc, ReduceExecutionContext::ParForOnly{});
    StanLirRunner r(prog);
    for (int rep = 0; rep < 3; ++rep) {
      std::vector<double> g(3, 0.0);
      const double lp = r.gradient(ctx.get(), x.data(), nullptr, g.data());
      expect_true("seg classes lp matches oracle",
                  std::fabs(lp - olp) <= 1e-11 * (1.0 + std::fabs(olp)));
      for (size_t k = 0; k < 3; ++k)
        expect_true(
            "seg classes grad matches oracle",
            std::fabs(g[k] - og[k]) <= 1e-11 * (1.0 + std::fabs(og[k])));
      if (ref_g.empty()) {
        ref_lp = lp;
        ref_g = g;
      } else {
        expect_true("seg classes lp bit-identical tpc=" + std::to_string(tpc),
                    bits_equal(lp, ref_lp));
        for (size_t k = 0; k < 3; ++k)
          expect_true(
              "seg classes grad bit-identical tpc=" + std::to_string(tpc),
              bits_equal(g[k], ref_g[k]));
      }
    }
  }

  // Regression test: nonconstant multi-element DataCarried slot must keep
  // vector type `ivt` on the segment-table index addition.
  {
    auto [vom, vofn] = build_segmented_classes_loop(/*vary_vec80=*/true);
    const SegmentedParForAnalysis va =
        analyze_segmented_parfor_loop(*vom, vofn, first_top_for(*vom, vofn));
    expect_true("vary vec80 accepted: " + va.reason, va.safe);
    expect_true("vary vec80 data_carried == 2", va.n_data_carried_slots == 2);
    auto voprog =
        compile_high_module(vom, vofn, {LiveIn{"theta", 3, true, true}});
    StanLirRunner vorunner(voprog);
    std::vector<double> vog(3, 0.0);
    const double volp =
        vorunner.gradient(nullptr, x.data(), nullptr, vog.data());

    auto [vm, vfn] = build_segmented_classes_loop(/*vary_vec80=*/true);
    ChunkScope force_v(ChunkLayer::Loop, 4);
    expect_true("vary vec80 outlined == 1",
                pass_outline_parfor_loops(*vm, vfn) == 1);
    auto vprog = compile_high_module(vm, vfn, {LiveIn{"theta", 3, true, true}});
    StanLirRunner vr(vprog);
    std::vector<double> vg(3, 0.0);
    const double vlp = vr.gradient(nullptr, x.data(), nullptr, vg.data());
    expect_true("vary vec80 lp matches oracle",
                std::fabs(vlp - volp) <= 1e-11 * (1.0 + std::fabs(volp)));
    for (size_t k = 0; k < 3; ++k)
      expect_true(
          "vary vec80 grad matches oracle",
          std::fabs(vg[k] - vog[k]) <= 1e-11 * (1.0 + std::fabs(vog[k])));
  }
}

std::pair<std::shared_ptr<Module>, uint32_t>
build_segmented_scatter_sum_loop() {
  constexpr int64_t N = 20;
  auto m = std::make_shared<Module>();
  m->data_pool.resize((size_t)N);
  for (int64_t i = 0; i < N; ++i)
    m->data_pool[(size_t)i] = std::cos(0.29 * double(i));
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(2), true, true);
  const ValueId xs = b.data(Type::vec((int32_t)N), 0);
  const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
  const ValueId t1 = b.extract(theta, {b.constant_i32(1)});
  const ValueId zeros = b.broadcast(b.constant(0.0), Type::vec((int32_t)N));
  const ValueId ci0 = b.constant_i32(0);
  const ValueId ci1 = b.constant_i32(1);

  const auto out = b.for_loop(
      ci0, b.constant_i32((int32_t)(N - 1)), {zeros, b.constant(0.0)},
      [&](ValueId iv, const std::vector<ValueId>& st) {
        const ValueId xi = b.extract(xs, {iv});
        const ValueId is_reset = b.cmp(
            CmpOp::Eq, b.binary(BinaryOp::IMod, iv, b.constant_i32(4)), ci0);
        const ValueId base = b.select(is_reset, b.constant(0.0), st[1]);
        const ValueId next =
            b.binary(BinaryOp::Add, base, b.binary(BinaryOp::Mul, t0, xi));
        const ValueId delta = b.unary(
            UnaryOp::Neg,
            b.unary(UnaryOp::Square, b.binary(BinaryOp::Sub, next, t1)));
        const ValueId old = b.extract(st[0], {iv});
        const ValueId upd =
            b.insert(st[0], {iv}, b.binary(BinaryOp::Add, old, delta));
        return std::vector<ValueId>{upd, next};
      });

  // Sole external consumer: OP_SUM_VEC(out[0]) -> TargetAdd.
  KernelSite site;
  const bool ok_site =
      bind_kernel_site(OP_SUM_VEC, 0, {N}, 1, {}, nullptr, &site);
  expect_true("bind OP_SUM_VEC succeeded", ok_site);
  site.adjoint_mask = 1u;
  const uint32_t sidx = (uint32_t)m->sites.size();
  m->sites.push_back(std::move(site));
  const ValueId sum_v{(uint32_t)m->types.size()};
  Type st = Type::scalar(Elem::F64);
  st.flags |= kStaticVar;
  m->types.push_back(st);
  Op sop;
  sop.kind = OpKind::CallKernel;
  sop.sub = (uint16_t)KernelCall::Forward;
  sop.aux = sidx;
  sop.first_in = (uint32_t)m->operands.size();
  sop.n_in = 1;
  m->operands.push_back(out[0]);
  sop.first_out = (uint32_t)m->operands.size();
  sop.n_out = 1;
  m->operands.push_back(sum_v);
  m->regions[m->functions[fn].body.v].ops.push_back(m->add_op(sop));
  b.target_add(sum_v);
  b.set_results({});
  return {std::move(m), fn};
}

void check_segmented_scatter_sum_and_parity() {
  const std::vector<double> x = {0.4, -0.25};
  auto [om, ofn] = build_segmented_scatter_sum_loop();
  const SegmentedParForAnalysis a =
      analyze_segmented_parfor_loop(*om, ofn, first_top_for(*om, ofn));
  expect_true("scatter sum segmented accepted: " + a.reason, a.safe);
  expect_true("scatter sum count == 1", a.n_scatter_sum_slots == 1);
  expect_true("scatter sum segments == 5", a.segments.size() == 5);
  {
    ChunkScope disable(ChunkLayer::Loop, -1);
    pass_outline_parfor_loops(*om, ofn);
  }
  auto oprog = compile_high_module(om, ofn, {LiveIn{"theta", 2, true, true}});
  StanLirRunner orunner(oprog);
  std::vector<double> og(2, 0.0);
  const double olp = orunner.gradient(nullptr, x.data(), nullptr, og.data());

  auto [m, fn] = build_segmented_scatter_sum_loop();
  ChunkScope force(ChunkLayer::Loop, 4);
  expect_true("scatter sum loop outlined == 1",
              pass_outline_parfor_loops(*m, fn) == 1);
  auto prog = compile_high_module(m, fn, {LiveIn{"theta", 2, true, true}});

  double ref_lp = 0.0;
  std::vector<double> ref_g;
  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4, 8} : std::vector<int>{1};
  for (int tpc : tpcs) {
    std::unique_ptr<ReduceExecutionContext> ctx;
    if (tpc > 1)
      ctx = std::make_unique<ReduceExecutionContext>(
          tpc, ReduceExecutionContext::ParForOnly{});
    StanLirRunner r(prog);
    std::vector<double> g(2, 0.0);
    const double lp = r.gradient(ctx.get(), x.data(), nullptr, g.data());
    expect_true("scatter sum lp matches oracle",
                std::fabs(lp - olp) <= 1e-12 * (1.0 + std::fabs(olp)));
    for (size_t k = 0; k < 2; ++k)
      expect_true("scatter sum grad matches oracle",
                  std::fabs(g[k] - og[k]) <= 1e-12 * (1.0 + std::fabs(og[k])));
    if (ref_g.empty()) {
      ref_lp = lp;
      ref_g = g;
    } else {
      expect_true("scatter sum lp bit-identical", bits_equal(lp, ref_lp));
      for (size_t k = 0; k < 2; ++k)
        expect_true("scatter sum grad bit-identical",
                    bits_equal(g[k], ref_g[k]));
    }
  }
}

void check_segmented_refusals() {
  // (a) Unconditional cross-segment dependency.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId theta = b.param(Type::vec(1), true, true);
    const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
    b.for_loop(b.constant_i32(0), b.constant_i32(9), {b.constant(0.0)},
               [&](ValueId, const std::vector<ValueId>& st) {
                 const ValueId next = b.binary(BinaryOp::Add, st[0], t0);
                 b.target_add(next);
                 return std::vector<ValueId>{next};
               });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("unconditional cross-segment dependency refused", !a.safe);
  }
  // (b) Arithmetic cross-segment dependency hidden behind isnan(x).
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId theta = b.param(Type::vec(1), true, true);
    const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
    b.for_loop(
        b.constant_i32(0), b.constant_i32(9), {b.constant(0.0)},
        [&](ValueId, const std::vector<ValueId>& st) {
          const ValueId is_n = b.cmp(CmpOp::Ne, t0, t0);
          const ValueId next = b.if_else(
              is_n,
              [&]() {
                return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], t0)};
              },
              [&]() { return std::vector<ValueId>{st[0]}; })[0];
          b.target_add(next);
          return std::vector<ValueId>{next};
        });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("isnan-guarded arithmetic dependency refused", !a.safe);
  }
  // (c) Modified non-data carried slot live after the loop.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId theta = b.param(Type::vec(1), true, true);
    const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(9), {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId is_r =
              b.cmp(CmpOp::Eq, b.binary(BinaryOp::IMod, iv, b.constant_i32(2)),
                    b.constant_i32(0));
          const ValueId next = b.binary(
              BinaryOp::Add, b.select(is_r, b.constant(0.0), st[0]), t0);
          b.target_add(next);
          return std::vector<ValueId>{next};
        });
    b.target_add(out[0]);
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("modified live-out carried slot refused", !a.safe);
  }
  // (d) Non-data-known While condition.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId theta = b.param(Type::vec(1), true, true);
    const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
    b.for_loop(b.constant_i32(0), b.constant_i32(7), {b.constant(0.0)},
               [&](ValueId, const std::vector<ValueId>&) {
                 const auto w = b.while_loop(
                     {b.constant(0.0)},
                     [&](const std::vector<ValueId>& wc) {
                       return std::make_pair(b.cmp(CmpOp::Lt, wc[0], t0), wc);
                     },
                     [&](const std::vector<ValueId>& wc) {
                       return std::vector<ValueId>{
                           b.binary(BinaryOp::Add, wc[0], b.constant(1.0))};
                     });
                 b.target_add(w[0]);
                 return std::vector<ValueId>{w[0]};
               });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("parameter-dependent While condition refused", !a.safe);
  }
  // (e) Slot initially KnownData that becomes non-data on a later iteration
  // must re-trace as Overlay and reject the cross-segment dependency.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId theta = b.param(Type::vec(1), true, true);
    const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
    b.for_loop(b.constant_i32(0), b.constant_i32(7), {b.constant(0.0)},
               [&](ValueId iv, const std::vector<ValueId>& st) {
                 const ValueId is_two = b.cmp(CmpOp::Eq, iv, b.constant_i32(2));
                 const ValueId next = b.if_else(
                     is_two, [&]() { return std::vector<ValueId>{t0}; },
                     [&]() {
                       b.target_add(st[0]);
                       return std::vector<ValueId>{st[0]};
                     })[0];
                 return std::vector<ValueId>{next};
               });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("data-then-param carried slot refused via overlay re-trace",
                !a.safe);
  }
}

void check_segmented_deterministic_exceptions(bool fatal) {
  constexpr int64_t N = 16;  // 8 segments of 2 trips
  auto m = std::make_shared<Module>();
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(1), true, true);
  const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
  b.for_loop(
      b.constant_i32(0), b.constant_i32((int32_t)(N - 1)), {b.constant(0.0)},
      [&](ValueId iv, const std::vector<ValueId>& st) {
        const ValueId is_r =
            b.cmp(CmpOp::Eq, b.binary(BinaryOp::IMod, iv, b.constant_i32(2)),
                  b.constant_i32(0));
        const ValueId base = b.select(is_r, b.constant(0.0), st[0]);
        for (int bad : {4, 10}) {
          const std::string msg = "seg fail at " + std::to_string(bad);
          b.if_else(
              b.cmp(CmpOp::Eq, iv, b.constant_i32(bad)),
              [&]() {
                if (fatal)
                  b.fatal_error(msg);
                else
                  b.reject(msg);
                return std::vector<ValueId>{};
              },
              [&]() { return std::vector<ValueId>{}; });
        }
        const ValueId next = b.binary(BinaryOp::Add, base, t0);
        b.target_add(next);
        return std::vector<ValueId>{next};
      });
  b.set_results({});
  ChunkScope force(ChunkLayer::Loop, 4);
  expect_true("segmented exception loop outlined",
              pass_outline_parfor_loops(*m, fn) == 1);
  auto prog = compile_high_module(m, fn, {LiveIn{"theta", 1, true, true}});
  const std::vector<double> x = {0.5};
  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4, 8} : std::vector<int>{1};
  for (int tpc : tpcs) {
    std::unique_ptr<ReduceExecutionContext> ctx;
    if (tpc > 1)
      ctx = std::make_unique<ReduceExecutionContext>(
          tpc, ReduceExecutionContext::ParForOnly{});
    StanLirRunner r(prog);
    bool caught = false;
    std::string what;
    try {
      std::vector<double> g(1, 0.0);
      (void)r.gradient(ctx.get(), x.data(), nullptr, g.data());
    } catch (const std::exception& e) {
      caught = true;
      what = e.what();
    }
    expect_true("seg exception caught tpc=" + std::to_string(tpc), caught);
    expect_true("seg exception lowest segment wins: " + what,
                what.find("seg fail at 4") != std::string::npos);
  }
}

void check_segmented_nuts_bit_exact() {
  auto [m, fn] = build_segmented_classes_loop();
  ChunkScope force(ChunkLayer::Loop, 4);
  expect_true("segmented NUTS loop outlined",
              pass_outline_parfor_loops(*m, fn) == 1);
  auto prog = compile_high_module(m, fn, {LiveIn{"theta", 3, true, true}});
  ModelProgram mp;
  mp.program = prog;
  mp.slot_lens = {3};
  NutsConfig cfg;
  cfg.seed = 4242;
  cfg.chain_id = 1;
  cfg.warmup = 15;
  cfg.samples = 15;
  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4, 8} : std::vector<int>{1};
  std::vector<std::vector<double>> ref_draws;
  for (int tpc : tpcs) {
    Executor ex(mp);
    std::unique_ptr<ReduceExecutionContext> ctx;
    if (tpc > 1) {
      ctx = std::make_unique<ReduceExecutionContext>(
          tpc, ReduceExecutionContext::ParForOnly{});
      ex.set_reduce_context(ctx.get());
    }
    const auto draws = run_nuts(ex, cfg);
    expect_true("segmented NUTS produced 15 draws", draws.size() == 15);
    if (ref_draws.empty()) {
      ref_draws = draws;
    } else {
      for (size_t s = 0; s < draws.size(); ++s)
        for (size_t j = 0; j < draws[s].size(); ++j)
          expect_true(
              "segmented NUTS tpc=" + std::to_string(tpc) + " byte-identical",
              bits_equal(draws[s][j], ref_draws[s][j]));
    }
  }
}

// Regression tests for segmented outlining soundness & edge cases.
void check_segmented_soundness_regressions() {
  auto make_sum_vec_tadd = [&](Module& m, Builder& b, uint32_t fn, ValueId arr,
                               int64_t len) {
    KernelSite site;
    const bool ok_s =
        bind_kernel_site(OP_SUM_VEC, 0, {len}, 1, {}, nullptr, &site);
    expect_true("reg bind OP_SUM_VEC", ok_s);
    site.adjoint_mask = 1u;
    const uint32_t sidx = (uint32_t)m.sites.size();
    m.sites.push_back(std::move(site));
    Type st = Type::scalar(Elem::F64);
    st.flags |= kStaticVar;
    const ValueId sum_v{(uint32_t)m.types.size()};
    m.types.push_back(st);
    Op sop;
    sop.kind = OpKind::CallKernel;
    sop.sub = (uint16_t)KernelCall::Forward;
    sop.aux = sidx;
    sop.first_in = (uint32_t)m.operands.size();
    sop.n_in = 1;
    m.operands.push_back(arr);
    sop.first_out = (uint32_t)m.operands.size();
    sop.n_out = 1;
    m.operands.push_back(sum_v);
    m.regions[m.functions[fn].body.v].ops.push_back(m.add_op(sop));
    b.target_add(sum_v);
    return sum_v;
  };

  // #1a: Unknown-If merge erasing Overlay dependency must be refused.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(2), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId q = b.extract(p, {b.constant_i32(1)});
    b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {p0},
        [&](ValueId, const std::vector<ValueId>& st) {
          const ValueId next = b.if_else(
              b.cmp(CmpOp::Gt, q, b.constant(0.0)),
              [&]() { return std::vector<ValueId>{st[0]}; },
              [&]() { return std::vector<ValueId>{b.constant(0.0)}; })[0];
          b.target_add(next);
          return std::vector<ValueId>{next};
        });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#1a unknown-If Overlay merge refused", !a.safe);
  }

  // #1b: Cross-slot Overlay Yield transfer must be refused.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId v0 = b.broadcast(p0, Type::vec(2));
    b.for_loop(b.constant_i32(0), b.constant_i32(7), {v0, v0},
               [&](ValueId iv, const std::vector<ValueId>& st) {
                 const ValueId ci0 = b.constant_i32(0);
                 const ValueId n1 = b.insert(
                     st[1], {ci0},
                     b.binary(BinaryOp::Add, p0, b.cast(CastOp::ToF64, iv)));
                 b.target_add(b.extract(st[0], {ci0}));
                 return std::vector<ValueId>{st[1], n1};
               });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#1b cross-slot Overlay Yield transfer refused", !a.safe);
  }

  // #2: kGatherRun reads full run extent -> Hybrid (not Private), exact oracle.
  {
    auto build = [&]() {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::vec(2), true, true);
      const ValueId ci0 = b.constant_i32(0);
      b.for_loop(b.constant_i32(0), b.constant_i32(7), {p},
                 [&](ValueId iv, const std::vector<ValueId>& st) {
                   const ValueId upd =
                       b.insert(st[0], {ci0},
                                b.binary(BinaryOp::Mul, b.extract(p, {ci0}),
                                         b.cast(CastOp::ToF64, iv)));
                   const ValueId run = b.gather_run(upd, ci0, 2);
                   b.target_add(b.reduce(ReduceOp::Sum, run));
                   return std::vector<ValueId>{upd};
                 });
      b.set_results({});
      return std::make_pair(std::move(m), fn);
    };
    auto [om, ofn] = build();
    const auto a =
        analyze_segmented_parfor_loop(*om, ofn, first_top_for(*om, ofn));
    expect_true("#2 kGatherRun accepted as Hybrid",
                a.safe && a.n_hybrid_slots == 1 && a.n_private_slots == 0);
    {
      ChunkScope disable(ChunkLayer::Loop, -1);
      pass_outline_parfor_loops(*om, ofn);
    }
    auto oprog = compile_high_module(om, ofn, {LiveIn{"p", 2, true, true}});
    const std::vector<double> x = {0.3, 1.7};
    std::vector<double> og(2, 0.0);
    const double olp =
        StanLirRunner(oprog).gradient(nullptr, x.data(), nullptr, og.data());
    auto [m, fn] = build();
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("#2 kGatherRun outlined",
                pass_outline_parfor_loops(*m, fn) == 1);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 2, true, true}});
    for (int tpc : thread_safe_build() ? std::vector<int>{1, 2, 4, 8}
                                       : std::vector<int>{1}) {
      std::unique_ptr<ReduceExecutionContext> ctx;
      if (tpc > 1)
        ctx = std::make_unique<ReduceExecutionContext>(
            tpc, ReduceExecutionContext::ParForOnly{});
      std::vector<double> g(2, 0.0);
      const double lp =
          StanLirRunner(prog).gradient(ctx.get(), x.data(), nullptr, g.data());
      expect_true("#2 kGatherRun lp matches oracle",
                  std::fabs(lp - olp) <= 1e-12 * (1.0 + std::fabs(olp)));
      for (size_t k = 0; k < 2; ++k)
        expect_true(
            "#2 kGatherRun grad matches oracle",
            std::fabs(g[k] - og[k]) <= 1e-12 * (1.0 + std::fabs(og[k])));
    }
  }

  // #3: Scalar-broadcast Select must not drop scalar Overlay dependency.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId zv = b.broadcast(b.constant(0.0), Type::vec(2));
    b.for_loop(b.constant_i32(0), b.constant_i32(7), {p0},
               [&](ValueId iv, const std::vector<ValueId>& st) {
                 const ValueId sel = b.select(
                     b.cmp(CmpOp::Eq, b.constant_i32(0), b.constant_i32(0)),
                     st[0], zv);
                 const ValueId e1 = b.extract(sel, {b.constant_i32(1)});
                 b.target_add(e1);
                 return std::vector<ValueId>{
                     b.binary(BinaryOp::Add, p0, b.cast(CastOp::ToF64, iv))};
               });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#3 scalar-broadcast Select refused", !a.safe);
  }

  // #4a: While cond Yield forwarding operands [1..K] with zero body trips.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {p0},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const auto w = b.while_loop(
              {st[0]},
              [&](const std::vector<ValueId>& wc) {
                return std::make_pair(
                    b.cmp(CmpOp::Ne, b.constant_i32(0), b.constant_i32(0)),
                    std::vector<ValueId>{
                        b.binary(BinaryOp::Add, wc[0], b.constant(1.0))});
              },
              [&](const std::vector<ValueId>& wc) { return wc; });
          b.target_add(w[0]);
          return std::vector<ValueId>{
              b.binary(BinaryOp::Add, p0, b.cast(CastOp::ToF64, iv))};
        });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#4a While cond Yield forwarding refused", !a.safe);
  }

  // #4b: Outer data-For with kForReverse must iterate downward (321, not 123).
  // (kForReverse is rejected by the High-stage verifier, so verify the
  // analysis distinguishes reverse 321 from forward 123 directly.)
  for (bool expect_321 : {true, false}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const auto init_arr = b.for_loop(
        b.constant_i32(1), b.constant_i32(3), {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          return std::vector<ValueId>{b.binary(
              BinaryOp::Add, b.binary(BinaryOp::Mul, st[0], b.constant(10.0)),
              b.cast(CastOp::ToF64, iv))};
        });
    m->or_op_law(first_top_for(*m, fn), kForReverse);
    const ValueId init_val = init_arr[0];
    b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {init_val},
        [&](ValueId, const std::vector<ValueId>& st) {
          const ValueId cond =
              b.cmp(CmpOp::Eq, st[0], b.constant(expect_321 ? 321.0 : 123.0));
          const ValueId next = b.if_else(
              cond, [&]() { return std::vector<ValueId>{st[0]}; },
              [&]() {
                return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p0)};
              })[0];
          b.target_add(b.binary(BinaryOp::Mul, next, p0));
          return std::vector<ValueId>{next};
        });
    b.set_results({});
    int seen = 0;
    OpId second{};
    for (OpId oi : m->region(m->functions[fn].body).ops)
      if (m->op(oi).kind == OpKind::For && ++seen == 2) second = oi;
    const auto a = analyze_segmented_parfor_loop(*m, fn, second);
    expect_true(expect_321 ? "#4b reverse outer data-For folds to 321"
                           : "#4b reverse outer data-For does not fold to 123",
                expect_321 ? a.safe : !a.safe);
  }

  // #4c: Outer data-For capturing a non-Const/Arg expression (1 + 1) must
  // evaluate the capture before folding (yielding 6, never 0).
  for (bool expect_6 : {true, false}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId cap =
        b.binary(BinaryOp::Add, b.constant(1.0), b.constant(1.0));
    const auto init_arr = b.for_loop(
        b.constant_i32(1), b.constant_i32(3), {b.constant(0.0)},
        [&](ValueId, const std::vector<ValueId>& st) {
          return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], cap)};
        });
    const ValueId init_val = init_arr[0];
    b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {init_val},
        [&](ValueId, const std::vector<ValueId>& st) {
          const ValueId cond =
              b.cmp(CmpOp::Eq, st[0], b.constant(expect_6 ? 6.0 : 0.0));
          const ValueId next = b.if_else(
              cond, [&]() { return std::vector<ValueId>{st[0]}; },
              [&]() {
                return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p0)};
              })[0];
          b.target_add(b.binary(BinaryOp::Mul, next, p0));
          return std::vector<ValueId>{next};
        });
    b.set_results({});
    int seen = 0;
    OpId second{};
    for (OpId oi : m->region(m->functions[fn].body).ops)
      if (m->op(oi).kind == OpKind::For && ++seen == 2) second = oi;
    const auto a = analyze_segmented_parfor_loop(*m, fn, second);
    expect_true(expect_6
                    ? "#4c outer data-For captured (1+1) folds to 6"
                    : "#4c outer data-For captured (1+1) does not fold to 0",
                expect_6 ? a.safe : !a.safe);
  }

  // #5a: isnan(sqrt(p)) non-hole-fill counterexample must be refused.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId sq = b.unary(UnaryOp::Sqrt, p0);
    const ValueId is_n = b.cmp(CmpOp::Ne, sq, sq);
    b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {b.constant(0.0)},
        [&](ValueId, const std::vector<ValueId>& st) {
          const ValueId next = b.if_else(
              is_n, [&]() { return std::vector<ValueId>{st[0]}; },
              [&]() { return std::vector<ValueId>{b.constant(1.0)}; })[0];
          b.target_add(next);
          return std::vector<ValueId>{next};
        });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#5a isnan(sqrt(p)) non-hole-fill refused", !a.safe);
  }

  // #5b: Speculative hole-fill copy with runtime NaN (p < 0) triggers fallback
  // and matches un-outlined oracle bit-identically across tpc = 1, 2, 4, 8.
  {
    auto build = [&]() {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::vec(2), true, true);
      const ValueId p0 = b.extract(p, {b.constant_i32(0)});
      const ValueId p1 = b.extract(p, {b.constant_i32(1)});
      const ValueId ci0 = b.constant_i32(0);
      const ValueId init_s = b.broadcast(p0, Type::vec(1));
      b.for_loop(ci0, b.constant_i32(7), {init_s},
                 [&](ValueId iv, const std::vector<ValueId>& st) {
                   const ValueId sq = b.unary(UnaryOp::Sqrt, p1);
                   const ValueId tmp0 = b.broadcast(sq, Type::vec(1));
                   const ValueId tmp_e = b.extract(tmp0, {ci0});
                   const ValueId filled = b.if_else(
                       b.cmp(CmpOp::Ne, tmp_e, tmp_e),
                       [&]() {
                         const ValueId sv = b.extract(st[0], {ci0});
                         return std::vector<ValueId>{b.insert(tmp0, {ci0}, sv)};
                       },
                       [&]() { return std::vector<ValueId>{tmp0}; })[0];
                   b.target_add(b.extract(filled, {ci0}));
                   const ValueId nxt = b.insert(
                       st[0], {ci0},
                       b.binary(BinaryOp::Add, p0, b.cast(CastOp::ToF64, iv)));
                   return std::vector<ValueId>{nxt};
                 });
      b.set_results({});
      return std::make_pair(std::move(m), fn);
    };
    auto [om, ofn] = build();
    {
      ChunkScope disable(ChunkLayer::Loop, -1);
      pass_outline_parfor_loops(*om, ofn);
    }
    auto oprog = compile_high_module(om, ofn, {LiveIn{"p", 2, true, true}});
    const std::vector<double> x = {0.5, -1.0};
    std::vector<double> og(2, 0.0);
    const double olp =
        StanLirRunner(oprog).gradient(nullptr, x.data(), nullptr, og.data());
    auto [m, fn] = build();
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("#5b speculative hole-fill outlined",
                pass_outline_parfor_loops(*m, fn) == 1);
    {
      bool saw_bail = false;
      bool saw_msg = false;
      for (const auto& site : m->sites) {
        if (site.opcode == OP_PAR_FOR && site.udata) {
          const auto& spec = *static_cast<const ParForSpec*>(site.udata.get());
          saw_msg = !spec.program->module->messages.empty();
          for (const auto& cs : spec.program->module->sites) {
            if (cs.opcode == OP_PAR_FOR_BAIL) saw_bail = true;
          }
        }
      }
      expect_true("#5b uses typed OP_PAR_FOR_BAIL with no message sentinel",
                  saw_bail && !saw_msg);
    }
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 2, true, true}});
    const std::vector<double> x_fast = {0.5, 4.0};
    std::vector<double> og_fast(2, 0.0);
    const double olp_fast = StanLirRunner(oprog).gradient(
        nullptr, x_fast.data(), nullptr, og_fast.data());
    ParForCostScope cost(1e6, true);
    for (int tpc : thread_safe_build() ? std::vector<int>{1, 2, 4, 8}
                                       : std::vector<int>{1}) {
      std::unique_ptr<ReduceExecutionContext> ctx;
      if (tpc > 1)
        ctx = std::make_unique<ReduceExecutionContext>(
            tpc, ReduceExecutionContext::ParForOnly{});
      StanLirRunner runner(prog);
      // Warm up on fast path so steady-state evaluations dispatch the team.
      for (int w = 0; w < 2; ++w) {
        std::vector<double> gw(2, 0.0);
        const double lpw =
            runner.gradient(ctx.get(), x_fast.data(), nullptr, gw.data());
        expect_true("#5b warmup lp matches oracle", bits_equal(lpw, olp_fast));
      }
      const int64_t team_before = dispatch_counts(ChunkLayer::Loop).team;
      for (int step = 0; step < 4; ++step) {
        const bool is_fallback = (step % 2 == 0);
        const auto& xi = is_fallback ? x : x_fast;
        const double want_lp = is_fallback ? olp : olp_fast;
        const auto& want_g = is_fallback ? og : og_fast;
        std::vector<double> g(2, 0.0);
        const double lp =
            runner.gradient(ctx.get(), xi.data(), nullptr, g.data());
        expect_true("#5b fallback/fast lp matches oracle",
                    bits_equal(lp, want_lp));
        expect_true("#5b fallback/fast grad matches oracle",
                    bits_equal(g[0], want_g[0]) && bits_equal(g[1], want_g[1]));
      }
      if (tpc > 1) {
        expect_true("#5b exercised real team dispatch",
                    dispatch_counts(ChunkLayer::Loop).team > team_before);
      }
    }
  }

  // #6: KnownData canonical semantics (INeg/IAbs(INT32_MIN), Compensated Sum).
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId imin = b.constant_i32(std::numeric_limits<int32_t>::min());
    const ValueId ineg = b.unary(UnaryOp::INeg, imin);
    const ValueId iabs = b.unary(UnaryOp::IAbs, imin);
    const ValueId neg_ok =
        b.binary(BinaryOp::And, b.cmp(CmpOp::Lt, ineg, b.constant_i32(0)),
                 b.cmp(CmpOp::Lt, iabs, b.constant_i32(0)));
    b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {p0},
        [&](ValueId, const std::vector<ValueId>& st) {
          const ValueId next = b.if_else(
              neg_ok,
              [&]() {
                return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p0)};
              },
              [&]() { return std::vector<ValueId>{p0}; })[0];
          b.target_add(next);
          return std::vector<ValueId>{next};
        });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#6 INeg/IAbs(INT32_MIN) wraps negative -> refused", !a.safe);
  }
  {
    auto m = std::make_shared<Module>();
    m->data_pool = {1e16, 1.0, -1e16, 1.0};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId v = b.data(Type::vec(4), 0);
    const ValueId s = b.reduce(ReduceOp::Sum, v, SumGrouping::Compensated);
    const ValueId is_two = b.cmp(CmpOp::Eq, s, b.constant(2.0));
    b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {p0},
        [&](ValueId, const std::vector<ValueId>& st) {
          const ValueId next = b.if_else(
              is_two,
              [&]() {
                return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p0)};
              },
              [&]() { return std::vector<ValueId>{p0}; })[0];
          b.target_add(next);
          return std::vector<ValueId>{next};
        });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#6 Compensated sum == 2 -> refused", !a.safe);
  }

  // #7: KnownData branch merge +0.0 vs -0.0 must preserve sign bit of -0.0.
  {
    auto build = [&]() {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::vec(1), true, true);
      const ValueId p0 = b.extract(p, {b.constant_i32(0)});
      const auto out = b.for_loop(
          b.constant_i32(0), b.constant_i32(7), {b.constant(0.0)},
          [&](ValueId, const std::vector<ValueId>&) {
            const ValueId z = b.if_else(
                b.cmp(CmpOp::Gt, p0, b.constant(0.0)),
                [&]() { return std::vector<ValueId>{b.constant(0.0)}; },
                [&]() { return std::vector<ValueId>{b.constant(-0.0)}; })[0];
            b.target_add(p0);
            return std::vector<ValueId>{z};
          });
      b.target_add(b.binary(BinaryOp::Div, b.constant(1.0), out[0]));
      b.set_results({});
      return std::make_pair(std::move(m), fn);
    };
    auto [m, fn] = build();
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#7 +0.0/-0.0 merge refused as DataCarried", !a.safe);
  }

  // #8: Two sequential outlined loops; loop 2 captures loop 1's ReadOnly out.
  {
    auto build = [&]() {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::vec(2), true, true);
      const ValueId p0 = b.extract(p, {b.constant_i32(0)});
      const ValueId p1 = b.extract(p, {b.constant_i32(1)});
      const ValueId ci0 = b.constant_i32(0);
      const auto o1 =
          b.for_loop(ci0, b.constant_i32(7), {b.constant(0.0)},
                     [&](ValueId iv, const std::vector<ValueId>& st) {
                       const ValueId ro = b.if_else(
                           b.cmp(CmpOp::Eq, iv, ci0),
                           [&]() { return std::vector<ValueId>{p0}; },
                           [&]() { return std::vector<ValueId>{st[0]}; })[0];
                       b.target_add(b.binary(BinaryOp::Mul, ro, p1));
                       return std::vector<ValueId>{ro};
                     });
      b.for_loop(ci0, b.constant_i32(7), {b.constant(0.0)},
                 [&](ValueId iv, const std::vector<ValueId>& st) {
                   const ValueId is_r = b.cmp(
                       CmpOp::Eq,
                       b.binary(BinaryOp::IMod, iv, b.constant_i32(2)), ci0);
                   const ValueId next =
                       b.binary(BinaryOp::Add,
                                b.select(is_r, b.constant(0.0), st[0]), o1[0]);
                   b.target_add(next);
                   return std::vector<ValueId>{next};
                 });
      b.set_results({});
      return std::make_pair(std::move(m), fn);
    };
    auto [om, ofn] = build();
    {
      ChunkScope disable(ChunkLayer::Loop, -1);
      pass_outline_parfor_loops(*om, ofn);
    }
    auto oprog = compile_high_module(om, ofn, {LiveIn{"p", 2, true, true}});
    const std::vector<double> x = {0.4, -0.3};
    std::vector<double> og(2, 0.0);
    const double olp =
        StanLirRunner(oprog).gradient(nullptr, x.data(), nullptr, og.data());
    auto [m, fn] = build();
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("#8 two sequential loops outlined",
                pass_outline_parfor_loops(*m, fn) == 2);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 2, true, true}});
    std::vector<double> g(2, 0.0);
    const double lp =
        StanLirRunner(prog).gradient(nullptr, x.data(), nullptr, g.data());
    expect_true(
        "#8 sequential loops match oracle",
        std::fabs(lp - olp) <= 1e-12 * (1.0 + std::fabs(olp)) &&
            std::fabs(g[0] - og[0]) <= 1e-12 * (1.0 + std::fabs(og[0])) &&
            std::fabs(g[1] - og[1]) <= 1e-12 * (1.0 + std::fabs(og[1])));
  }

  // #9: CustomVjp pullback capturing carried Overlay or throwing op -> refused.
  for (bool throws : {false, true}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId ci0 = b.constant_i32(0);
    b.for_loop(ci0, b.constant_i32(7), {p0},
               [&](ValueId iv, const std::vector<ValueId>& st) {
                 const RegionId pb{(uint32_t)m->regions.size()};
                 m->regions.emplace_back();
                 const ValueId g_in{(uint32_t)m->types.size()};
                 m->types.push_back(Type::scalar());
                 m->regions[pb.v].args.push_back(g_in);
                 ValueId res = g_in;
                 if (throws) {
                   const uint32_t mid = (uint32_t)m->messages.size();
                   m->messages.emplace_back("pb reject");
                   Op rj;
                   rj.kind = OpKind::Reject;
                   rj.aux = mid;
                   rj.flags = kEffect | kMayThrow;
                   m->regions[pb.v].ops.push_back(m->add_op(rj));
                 } else {
                   const ValueId prod{(uint32_t)m->types.size()};
                   m->types.push_back(Type::scalar());
                   Op mul;
                   mul.kind = OpKind::Binary;
                   mul.sub = (uint16_t)BinaryOp::Mul;
                   mul.first_in = (uint32_t)m->operands.size();
                   mul.n_in = 2;
                   m->operands.push_back(g_in);
                   m->operands.push_back(st[0]);
                   mul.first_out = (uint32_t)m->operands.size();
                   mul.n_out = 1;
                   m->operands.push_back(prod);
                   m->regions[pb.v].ops.push_back(m->add_op(mul));
                   res = prod;
                 }
                 Op yop;
                 yop.kind = OpKind::Yield;
                 yop.first_in = (uint32_t)m->operands.size();
                 yop.n_in = 1;
                 m->operands.push_back(res);
                 m->regions[pb.v].ops.push_back(m->add_op(yop));

                 const ValueId y{(uint32_t)m->types.size()};
                 Type yt = Type::scalar();
                 yt.flags |= kStaticVar;
                 m->types.push_back(yt);
                 Op cv;
                 cv.kind = OpKind::CustomVjp;
                 cv.first_in = (uint32_t)m->operands.size();
                 cv.n_in = 2;
                 m->operands.push_back(p0);
                 m->operands.push_back(p0);
                 cv.first_out = (uint32_t)m->operands.size();
                 cv.n_out = 1;
                 m->operands.push_back(y);
                 cv.first_region = pb.v;
                 cv.n_regions = 1;
                 m->regions[pb.v - 1].ops.push_back(m->add_op(cv));
                 b.target_add(y);
                 return std::vector<ValueId>{
                     b.binary(BinaryOp::Add, p0, b.cast(CastOp::ToF64, iv))};
               });
    b.set_results({});
    // Ensure cv op lives in the For body region rather than regions.back().
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true(throws ? "#9 CustomVjp throwing pullback refused"
                       : "#9 CustomVjp Overlay-capture pullback refused",
                !a.safe);
  }

  // #10-#15: ScatterSum adversarial refusals & #14 combined target+prologue.
  // #10a: Cross-nested non-exclusive fork on ScatterSum carrier.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(8));
    const ValueId ci0 = b.constant_i32(0);
    const auto out = b.for_loop(
        ci0, b.constant_i32(7), {z},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId a1 = b.if_else(
              b.cmp(CmpOp::Eq, iv, ci0),
              [&]() {
                const ValueId old = b.extract(st[0], {iv});
                return std::vector<ValueId>{
                    b.insert(st[0], {iv}, b.binary(BinaryOp::Add, old, p0))};
              },
              [&]() { return std::vector<ValueId>{st[0]}; })[0];
          const ValueId old2 = b.extract(st[0], {iv});
          const ValueId a2 =
              b.insert(st[0], {iv}, b.binary(BinaryOp::Add, old2, p0));
          (void)a1;
          return std::vector<ValueId>{a2};
        });
    make_sum_vec_tadd(*m, b, fn, out[0], 8);
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#10a ScatterSum non-exclusive fork refused", !a.safe);
  }
  // #10b: Mismatched Extract/Insert base on ScatterSum.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(8));
    const ValueId ci0 = b.constant_i32(0);
    const auto out = b.for_loop(
        ci0, b.constant_i32(7), {z},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId a1 = b.insert(
              st[0], {iv}, b.binary(BinaryOp::Add, b.extract(st[0], {iv}), p0));
          const ValueId a2 = b.insert(
              a1, {iv}, b.binary(BinaryOp::Add, b.extract(st[0], {iv}), p0));
          return std::vector<ValueId>{a2};
        });
    make_sum_vec_tadd(*m, b, fn, out[0], 8);
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#10b ScatterSum mismatched Extract/Insert base refused",
                !a.safe);
  }
  // #11: ScatterSum out-of-bounds index.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(4));
    const ValueId ci0 = b.constant_i32(0);
    const auto out =
        b.for_loop(ci0, b.constant_i32(7), {z},
                   [&](ValueId iv, const std::vector<ValueId>& st) {
                     return std::vector<ValueId>{b.insert(
                         st[0], {iv},
                         b.binary(BinaryOp::Add, b.extract(st[0], {iv}), p0))};
                   });
    make_sum_vec_tadd(*m, b, fn, out[0], 4);
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#11 ScatterSum out-of-bounds index refused", !a.safe);
  }
  // #12: Multiple ScatterSum slots refused.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(8));
    const ValueId ci0 = b.constant_i32(0);
    const auto out = b.for_loop(
        ci0, b.constant_i32(7), {z, z},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId u0 = b.insert(
              st[0], {iv}, b.binary(BinaryOp::Add, b.extract(st[0], {iv}), p0));
          const ValueId u1 = b.insert(
              st[1], {iv}, b.binary(BinaryOp::Add, b.extract(st[1], {iv}), p0));
          return std::vector<ValueId>{u0, u1};
        });
    make_sum_vec_tadd(*m, b, fn, out[0], 8);
    make_sum_vec_tadd(*m, b, fn, out[1], 8);
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#12 multiple ScatterSum slots refused", !a.safe);
  }
  // #13: ScatterSum consumer inside If refused.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(8));
    const ValueId ci0 = b.constant_i32(0);
    const auto out =
        b.for_loop(ci0, b.constant_i32(7), {z},
                   [&](ValueId iv, const std::vector<ValueId>& st) {
                     return std::vector<ValueId>{b.insert(
                         st[0], {iv},
                         b.binary(BinaryOp::Add, b.extract(st[0], {iv}), p0))};
                   });
    b.if_else(
        b.cmp(CmpOp::Gt, p0, b.constant(0.0)),
        [&]() {
          b.target_add(b.reduce(ReduceOp::Sum, out[0]));
          return std::vector<ValueId>{};
        },
        [&]() { return std::vector<ValueId>{}; });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#13 ScatterSum consumer inside If refused", !a.safe);
  }
  // #14a: Non-mixed ScatterSum + nonzero prologue + ReadOnly slot parity.
  {
    auto build = [&]() {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::vec(2), true, true);
      const ValueId p0 = b.extract(p, {b.constant_i32(0)});
      const ValueId p1 = b.extract(p, {b.constant_i32(1)});
      const ValueId z = b.broadcast(b.constant(0.0), Type::vec(8));
      const ValueId ci0 = b.constant_i32(0);
      const auto out = b.for_loop(
          ci0, b.constant_i32(7), {z, b.constant(0.0)},
          [&](ValueId iv, const std::vector<ValueId>& st) {
            const ValueId ro = b.if_else(
                b.cmp(CmpOp::Eq, iv, ci0),
                [&]() { return std::vector<ValueId>{p0}; },
                [&]() { return std::vector<ValueId>{st[1]}; })[0];
            const ValueId delta = b.binary(
                BinaryOp::Mul, ro,
                b.binary(BinaryOp::Add, p1, b.cast(CastOp::ToF64, iv)));
            const ValueId upd = b.insert(
                st[0], {iv},
                b.binary(BinaryOp::Add, b.extract(st[0], {iv}), delta));
            return std::vector<ValueId>{upd, ro};
          });
      make_sum_vec_tadd(*m, b, fn, out[0], 8);
      b.set_results({});
      return std::make_pair(std::move(m), fn);
    };
    auto [om, ofn] = build();
    {
      ChunkScope disable(ChunkLayer::Loop, -1);
      pass_outline_parfor_loops(*om, ofn);
    }
    auto oprog = compile_high_module(om, ofn, {LiveIn{"p", 2, true, true}});
    const std::vector<double> x = {0.6, -0.2};
    std::vector<double> og(2, 0.0);
    const double olp =
        StanLirRunner(oprog).gradient(nullptr, x.data(), nullptr, og.data());
    auto [m, fn] = build();
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("#14a ScatterSum+prologue+ReadOnly outlined",
                pass_outline_parfor_loops(*m, fn) == 1);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 2, true, true}});
    for (int tpc : thread_safe_build() ? std::vector<int>{1, 2, 4, 8}
                                       : std::vector<int>{1}) {
      std::unique_ptr<ReduceExecutionContext> ctx;
      if (tpc > 1)
        ctx = std::make_unique<ReduceExecutionContext>(
            tpc, ReduceExecutionContext::ParForOnly{});
      std::vector<double> g(2, 0.0);
      const double lp =
          StanLirRunner(prog).gradient(ctx.get(), x.data(), nullptr, g.data());
      expect_true("#14a lp matches oracle",
                  std::fabs(lp - olp) <= 1e-12 * (1.0 + std::fabs(olp)));
      expect_true(
          "#14a grad matches oracle",
          std::fabs(g[0] - og[0]) <= 1e-12 * (1.0 + std::fabs(og[0])) &&
              std::fabs(g[1] - og[1]) <= 1e-12 * (1.0 + std::fabs(og[1])));
    }
  }
  // #14b: Mixed body TargetAdd + ScatterSum MUST be refused (both overflow
  // counterexample and prologue+ReadOnly form).
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(2), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId p1 = b.extract(p, {b.constant_i32(1)});
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(8));
    const ValueId ci0 = b.constant_i32(0);
    const auto out = b.for_loop(
        ci0, b.constant_i32(7), {z, b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId ro = b.if_else(
              b.cmp(CmpOp::Eq, iv, ci0),
              [&]() { return std::vector<ValueId>{p0}; },
              [&]() { return std::vector<ValueId>{st[1]}; })[0];
          b.target_add(b.binary(BinaryOp::Mul, ro, p1));
          const ValueId delta =
              b.binary(BinaryOp::Mul, ro,
                       b.binary(BinaryOp::Add, p1, b.cast(CastOp::ToF64, iv)));
          const ValueId upd =
              b.insert(st[0], {iv},
                       b.binary(BinaryOp::Add, b.extract(st[0], {iv}), delta));
          return std::vector<ValueId>{upd, ro};
        });
    make_sum_vec_tadd(*m, b, fn, out[0], 8);
    b.set_results({});
    expect_true(
        "#14b mixed body TargetAdd+ScatterSum refused (seg)",
        !analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn)).safe);
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("#14b mixed body TargetAdd+ScatterSum not outlined",
                pass_outline_parfor_loops(*m, fn) == 0);
  }
  {
    const double M = std::numeric_limits<double>::max();
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(2));
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(1), {z},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          b.target_add(b.binary(BinaryOp::Add, b.constant(-M),
                                b.binary(BinaryOp::Mul, p0, b.constant(0.0))));
          const ValueId upd =
              b.insert(st[0], {iv},
                       b.binary(BinaryOp::Add, b.extract(st[0], {iv}),
                                b.binary(BinaryOp::Add, b.constant(M), p0)));
          return std::vector<ValueId>{upd};
        });
    make_sum_vec_tadd(*m, b, fn, out[0], 2);
    b.set_results({});
    expect_true("#14b mixed -M/+M ScatterSum refused (plain)",
                !analyze_parfor_loop(*m, fn, first_top_for(*m, fn)).safe);
    expect_true(
        "#14b mixed -M/+M ScatterSum refused (seg)",
        !analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn)).safe);
    ChunkScope force(ChunkLayer::Loop, 2);
    expect_true("#14b mixed -M/+M ScatterSum not outlined",
                pass_outline_parfor_loops(*m, fn) == 0);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 1, true, true}});
    const double x = 0.0;
    double g = 0.0;
    const double lp = StanLirRunner(prog).gradient(nullptr, &x, nullptr, &g);
    expect_true("#14b mixed -M/+M preserves serial NaN", std::isnan(lp));
  }
  // #15: ScatterSum duplicate indices [0,1,0,1] refused.
  {
    auto m = std::make_shared<Module>();
    m->data_pool = {0.0, 1.0, 0.0, 1.0};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId idxs = b.data(Type::vec(4, Elem::I32), 0);
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(2));
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(3), {z},
                   [&](ValueId iv, const std::vector<ValueId>& st) {
                     const ValueId idx = b.extract(idxs, {iv});
                     return std::vector<ValueId>{b.insert(
                         st[0], {idx},
                         b.binary(BinaryOp::Add, b.extract(st[0], {idx}), p0))};
                   });
    make_sum_vec_tadd(*m, b, fn, out[0], 2);
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#15 ScatterSum duplicate indices refused", !a.safe);
  }

  // #16: Function::results liveness & remapping.
  {
    auto build = [&]() {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::vec(1), true, true);
      const ValueId p0 = b.extract(p, {b.constant_i32(0)});
      const ValueId ci0 = b.constant_i32(0);
      const auto out = b.for_loop(
          ci0, b.constant_i32(7), {b.constant(0.0)},
          [&](ValueId iv, const std::vector<ValueId>& st) {
            const ValueId is_r =
                b.cmp(CmpOp::Eq,
                      b.binary(BinaryOp::IMod, iv, b.constant_i32(2)), ci0);
            const ValueId next = b.binary(
                BinaryOp::Add, b.select(is_r, b.constant(0.0), st[0]), p0);
            b.target_add(next);
            return std::vector<ValueId>{next};
          });
      b.set_results({out[0]});
      return std::make_pair(std::move(m), fn);
    };
    auto [m, fn] = build();
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("#16 modified Function::results export refused", !a.safe);
  }

  // Prologue rejection (i == 0) and segment-0 failure (seg 0 vs seg 3),
  // exercised with real multi-thread team dispatch after fast-path warmup.
  for (int fail_at : {0, 2}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId ci0 = b.constant_i32(0);
    const ValueId do_fail = b.cmp(CmpOp::Lt, p0, b.constant(0.0));
    b.for_loop(ci0, b.constant_i32(9), {b.constant(0.0)},
               [&](ValueId iv, const std::vector<ValueId>& st) {
                 const ValueId ro = b.if_else(
                     b.cmp(CmpOp::Eq, iv, ci0),
                     [&]() { return std::vector<ValueId>{p0}; },
                     [&]() { return std::vector<ValueId>{st[0]}; })[0];
                 b.if_else(
                     b.binary(BinaryOp::And, do_fail,
                              b.cmp(CmpOp::Eq, iv, b.constant_i32(fail_at))),
                     [&]() {
                       b.reject("fail at " + std::to_string(fail_at));
                       return std::vector<ValueId>{};
                     },
                     [&]() { return std::vector<ValueId>{}; });
                 if (fail_at != 0) {
                   b.if_else(
                       b.binary(BinaryOp::And, do_fail,
                                b.cmp(CmpOp::Eq, iv, b.constant_i32(8))),
                       [&]() {
                         b.reject("fail at 8");
                         return std::vector<ValueId>{};
                       },
                       [&]() { return std::vector<ValueId>{}; });
                 }
                 b.target_add(ro);
                 return std::vector<ValueId>{ro};
               });
    b.set_results({});
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("prologue/seg0 reject outlined",
                pass_outline_parfor_loops(*m, fn) == 1);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 1, true, true}});
    const std::vector<double> x_ok = {0.5};
    const std::vector<double> x_fail = {-0.5};
    ParForCostScope cost(1e6, true);
    for (int tpc : thread_safe_build() ? std::vector<int>{1, 2, 4, 8}
                                       : std::vector<int>{1}) {
      std::unique_ptr<ReduceExecutionContext> ctx;
      if (tpc > 1)
        ctx = std::make_unique<ReduceExecutionContext>(
            tpc, ReduceExecutionContext::ParForOnly{});
      StanLirRunner runner(prog);
      for (int w = 0; w < 2; ++w) {
        std::vector<double> gw(1, 0.0);
        (void)runner.gradient(ctx.get(), x_ok.data(), nullptr, gw.data());
      }
      const int64_t team_before = dispatch_counts(ChunkLayer::Loop).team;
      bool caught = false;
      std::string what;
      try {
        std::vector<double> g(1, 0.0);
        (void)runner.gradient(ctx.get(), x_fail.data(), nullptr, g.data());
      } catch (const std::exception& e) {
        caught = true;
        what = e.what();
      }
      expect_true("prologue/seg0 reject exact winner",
                  caught && what.find("fail at " + std::to_string(fail_at)) !=
                                std::string::npos);
      if (tpc > 1 && fail_at != 0) {
        expect_true("seg0 reject exercised real team dispatch",
                    dispatch_counts(ChunkLayer::Loop).team > team_before);
      }
      if (tpc > 1 && fail_at == 0) {
        // Also verify a subsequent valid eval dispatches the team cleanly.
        const int64_t team_after_fail = dispatch_counts(ChunkLayer::Loop).team;
        std::vector<double> gok(1, 0.0);
        (void)runner.gradient(ctx.get(), x_ok.data(), nullptr, gok.data());
        expect_true("prologue reject recovery exercises real team dispatch",
                    dispatch_counts(ChunkLayer::Loop).team > team_after_fail);
      }
    }
  }

  // R2 #1: LocalMask write-then-copy must preserve real writes on source.
  {
    auto build = [&]() {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::vec(2), true, true);
      const ValueId p0 = b.extract(p, {b.constant_i32(0)});
      const ValueId p1 = b.extract(p, {b.constant_i32(1)});
      const ValueId ci0 = b.constant_i32(0);
      const ValueId ci1 = b.constant_i32(1);
      const ValueId nan_v =
          b.constant(std::numeric_limits<double>::quiet_NaN());
      const ValueId init = b.insert(b.broadcast(p0, Type::vec(2)), {ci1}, p1);
      b.for_loop(ci0, b.constant_i32(7), {init},
                 [&](ValueId iv, const std::vector<ValueId>& st) {
                   const ValueId cur1 = b.extract(st[0], {ci1});
                   b.target_add(b.binary(BinaryOp::Mul, cur1, cur1));
                   const ValueId upd = b.insert(
                       st[0], {ci1},
                       b.binary(BinaryOp::Add, p1, b.cast(CastOp::ToF64, iv)));
                   const ValueId loc =
                       b.insert(b.broadcast(nan_v, Type::vec(2)), {ci0},
                                b.constant(0.0));
                   const ValueId u1 = b.extract(upd, {ci1});
                   const ValueId is_nan_u1 = b.cmp(CmpOp::Ne, u1, u1);
                   const ValueId filled = b.if_else(
                       b.unary(UnaryOp::Not, is_nan_u1),
                       [&]() {
                         return std::vector<ValueId>{b.insert(loc, {ci1}, u1)};
                       },
                       [&]() { return std::vector<ValueId>{loc}; })[0];
                   return std::vector<ValueId>{filled};
                 });
      b.set_results({});
      return std::make_pair(std::move(m), fn);
    };
    auto [om, ofn] = build();
    {
      ChunkScope disable(ChunkLayer::Loop, -1);
      pass_outline_parfor_loops(*om, ofn);
    }
    auto oprog = compile_high_module(om, ofn, {LiveIn{"p", 2, true, true}});
    const std::vector<double> x = {0.5, 2.0};
    std::vector<double> og(2, 0.0);
    const double olp =
        StanLirRunner(oprog).gradient(nullptr, x.data(), nullptr, og.data());
    expect_true("R2 #1 oracle lp == 207, d/dp1 == 74",
                bits_equal(olp, 207.0) && bits_equal(og[1], 74.0));
    auto [m, fn] = build();
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("R2 #1 LocalMask write-then-copy refused", !a.safe);
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("R2 #1 not outlined", pass_outline_parfor_loops(*m, fn) == 0);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 2, true, true}});
    std::vector<double> g(2, 0.0);
    const double lp =
        StanLirRunner(prog).gradient(nullptr, x.data(), nullptr, g.data());
    expect_true("R2 #1 lp/grad match oracle",
                bits_equal(lp, olp) && bits_equal(g[1], og[1]));
  }

  // R2 #2: Static hole-fill matching must verify the guard's source index.
  {
    auto build = [&]() {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::vec(2), true, true);
      const ValueId p0 = b.extract(p, {b.constant_i32(0)});
      const ValueId p1 = b.extract(p, {b.constant_i32(1)});
      const ValueId ci0 = b.constant_i32(0);
      const ValueId ci1 = b.constant_i32(1);
      const ValueId nan_v =
          b.constant(std::numeric_limits<double>::quiet_NaN());
      const ValueId init = b.insert(
          b.broadcast(b.unary(UnaryOp::Sqrt, p1), Type::vec(2)), {ci1}, p0);
      b.for_loop(ci0, b.constant_i32(7), {init},
                 [&](ValueId, const std::vector<ValueId>& st) {
                   const ValueId loc =
                       b.insert(b.broadcast(nan_v, Type::vec(2)), {ci0},
                                b.constant(0.0));
                   const ValueId s0 = b.extract(st[0], {ci0});
                   const ValueId is_nan_s0 = b.cmp(CmpOp::Ne, s0, s0);
                   const ValueId filled = b.if_else(
                       b.unary(UnaryOp::Not, is_nan_s0),
                       [&]() {
                         const ValueId s1 = b.extract(st[0], {ci1});
                         return std::vector<ValueId>{b.insert(loc, {ci1}, s1)};
                       },
                       [&]() { return std::vector<ValueId>{loc}; })[0];
                   const ValueId fv = b.extract(filled, {ci1});
                   b.target_add(b.binary(BinaryOp::Mul, fv, fv));
                   return std::vector<ValueId>{filled};
                 });
      b.set_results({});
      return std::make_pair(std::move(m), fn);
    };
    auto [om, ofn] = build();
    {
      ChunkScope disable(ChunkLayer::Loop, -1);
      pass_outline_parfor_loops(*om, ofn);
    }
    auto oprog = compile_high_module(om, ofn, {LiveIn{"p", 2, true, true}});
    const std::vector<double> x = {2.0, -1.0};
    std::vector<double> og(2, 0.0);
    const double olp =
        StanLirRunner(oprog).gradient(nullptr, x.data(), nullptr, og.data());
    expect_true("R2 #2 oracle lp is NaN", std::isnan(olp));
    auto [m, fn] = build();
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("R2 #2 mismatched guard index refused", !a.safe);
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("R2 #2 not outlined", pass_outline_parfor_loops(*m, fn) == 0);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 2, true, true}});
    std::vector<double> g(2, 0.0);
    const double lp =
        StanLirRunner(prog).gradient(nullptr, x.data(), nullptr, g.data());
    expect_true("R2 #2 lp matches oracle NaN", std::isnan(lp));
  }

  // R2 #3: Fma staging must honor kFmaNegProduct, kFmaNegAddend, and explicit
  // non-contracted std::fma (aux = 0).
  for (uint32_t aux :
       {kFmaContracted | kFmaNegProduct, kFmaContracted | kFmaNegAddend,
        kFmaContracted | kFmaNegProduct | kFmaNegAddend}) {
    auto build = [&]() {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::vec(1), true, true);
      const ValueId p0 = b.extract(p, {b.constant_i32(0)});
      const ValueId fma_out = b.new_value(Type::scalar());
      b.emit(OpKind::Ternary, (uint16_t)TernaryOp::Fma,
             {b.constant(1.0), b.constant(2.0), b.constant(3.0)}, {fma_out},
             aux);
      const ValueId gt4 = b.cmp(CmpOp::Gt, fma_out, b.constant(4.0));
      b.for_loop(b.constant_i32(0), b.constant_i32(7), {b.constant(0.0)},
                 [&](ValueId, const std::vector<ValueId>& st) {
                   const ValueId next = b.if_else(
                       gt4, [&]() { return std::vector<ValueId>{p0}; },
                       [&]() {
                         return std::vector<ValueId>{
                             b.binary(BinaryOp::Add, st[0], p0)};
                       })[0];
                   b.target_add(next);
                   return std::vector<ValueId>{next};
                 });
      b.set_results({});
      return std::make_pair(std::move(m), fn);
    };
    auto [om, ofn] = build();
    {
      ChunkScope disable(ChunkLayer::Loop, -1);
      pass_outline_parfor_loops(*om, ofn);
    }
    auto oprog = compile_high_module(om, ofn, {LiveIn{"p", 1, true, true}});
    const std::vector<double> x = {0.5};
    std::vector<double> og(1, 0.0);
    const double olp =
        StanLirRunner(oprog).gradient(nullptr, x.data(), nullptr, og.data());
    auto [m, fn] = build();
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("R2 #3 signed Fma aux variant refused", !a.safe);
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("R2 #3 not outlined", pass_outline_parfor_loops(*m, fn) == 0);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 1, true, true}});
    std::vector<double> g(1, 0.0);
    const double lp =
        StanLirRunner(prog).gradient(nullptr, x.data(), nullptr, g.data());
    expect_true("R2 #3 signed Fma lp/grad match oracle",
                bits_equal(lp, olp) && bits_equal(g[0], og[0]));
  }
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId fma_out = b.new_value(Type::scalar());
    b.emit(OpKind::Ternary, (uint16_t)TernaryOp::Fma,
           {b.constant(1.0 + 0x1p-27), b.constant(1.0 - 0x1p-27),
            b.constant(-1.0)},
           {fma_out}, /*aux=*/0);
    const ValueId is_neg = b.cmp(CmpOp::Lt, fma_out, b.constant(0.0));
    b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {b.constant(0.0)},
        [&](ValueId, const std::vector<ValueId>& st) {
          const ValueId next = b.if_else(
              is_neg,
              [&]() {
                return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p0)};
              },
              [&]() { return std::vector<ValueId>{p0}; })[0];
          b.target_add(next);
          return std::vector<ValueId>{next};
        });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("R2 #3 explicit non-contracted std::fma (aux=0) honored",
                !a.safe);
  }

  // R2 #4 / R3: Non-monotonic unique ScatterSum indices ([0,2,1,3] and
  // [2,0,1,3], where index 2 is written on iteration 0) must both be refused.
  for (const std::vector<double>& perm : std::vector<std::vector<double>>{
           {0.0, 2.0, 1.0, 3.0}, {2.0, 0.0, 1.0, 3.0}}) {
    auto m = std::make_shared<Module>();
    m->data_pool = perm;
    m->data_pool.insert(m->data_pool.end(), {1e308, -1e308, 1e308, -1e308});
    if (perm[0] == 2.0) {
      m->data_pool[4] = 1e308;
      m->data_pool[5] = -1e308;
      m->data_pool[6] = -1e308;
      m->data_pool[7] = 1e308;
    }
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId idxs = b.data(Type::vec(4, Elem::I32), 0);
    const ValueId deltas = b.data(Type::vec(4), 4);
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(4));
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(3), {z},
                   [&](ValueId iv, const std::vector<ValueId>& st) {
                     const ValueId idx = b.extract(idxs, {iv});
                     const ValueId d =
                         b.binary(BinaryOp::Add, b.extract(deltas, {iv}),
                                  b.binary(BinaryOp::Mul, p0, b.constant(0.0)));
                     return std::vector<ValueId>{b.insert(
                         st[0], {idx},
                         b.binary(BinaryOp::Add, b.extract(st[0], {idx}), d))};
                   });
    make_sum_vec_tadd(*m, b, fn, out[0], 4);
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("R2 #4/R3 non-monotonic ScatterSum indices refused", !a.safe);
  }

  // R2 #5: Nested 128x128 loop with 4096-element carry completes within the
  // 32 MiB overlay memory cap (without compaction, 16384 * 4096B > 64 MiB).
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId ci0 = b.constant_i32(0);
    const ValueId init = b.broadcast(b.constant(0.0), Type::vec(4096));
    b.for_loop(
        ci0, b.constant_i32(7), {init},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId base = b.if_else(
              b.cmp(CmpOp::Eq, iv, ci0),
              [&]() {
                return std::vector<ValueId>{b.insert(st[0], {ci0}, p0)};
              },
              [&]() { return std::vector<ValueId>{st[0]}; })[0];
          const auto after_nested = b.for_loop(
              ci0, b.constant_i32(127), {base},
              [&](ValueId, const std::vector<ValueId>& o_st) {
                return b.for_loop(
                    ci0, b.constant_i32(127), {o_st[0]},
                    [&](ValueId, const std::vector<ValueId>& i_st) {
                      return std::vector<ValueId>{b.insert(i_st[0], {ci0}, p0)};
                    });
              });
          b.target_add(b.extract(after_nested[0], {ci0}));
          return std::vector<ValueId>{after_nested[0]};
        });
    b.set_results({});
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("R2 #5 nested 128x128 4096-elem carry stays bounded",
                a.reason.find("memory budget") == std::string::npos);
  }

  // R2 P2: Carrying an unchanged 10M-element symbolic parameter vector must not
  // allocate a 10M-double folding frame inside FoldEvaluator.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId big_p = b.param(Type::vec(10'000'000), true, true);
    const ValueId ci0 = b.constant_i32(0);
    b.for_loop(ci0, b.constant_i32(7), {big_p},
               [&](ValueId, const std::vector<ValueId>& st) {
                 b.target_add(b.extract(st[0], {ci0}));
                 return std::vector<ValueId>{st[0]};
               });
    b.set_results({});
    const int64_t before_bytes = m->n_vals;
    const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("R2 P2 10M symbolic carry analyzes safely without huge alloc",
                a.safe && m->n_vals == before_bytes &&
                    a.n_readonly_slots == 1 && a.n_data_carried_slots == 0);
  }
}

}  // namespace

// Verifies the serial direct chunk accumulation path (reusing loaded inputs,
// accumulating adjoints directly into partials, and skipping AdjZeroPrefix on
// chunks > 0 when fully covered by parameters), exception recovery, and
// native JIT lowering of compensated AdjMode::Scatter.
void check_serial_direct_and_comp_scatter() {
  // 1. Multi-chunk OP_PAR_FOR with whole bindings (eligible for direct serial
  //    path): repeated calls with varying inputs (including -0.0), plus
  //    mid-chunk exception followed by a clean call, checking bit_diff = 0
  //    across tpc = 1, 2, 4, 8 and vs interpreter.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId theta =
        b.param(Type::vec(6, Elem::F64), /*static_var=*/true, /*active=*/true);
    const ValueId scale =
        b.param(Type::scalar(Elem::F64), /*static_var=*/true, /*active=*/true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(15);
    (void)b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
      const ValueId w =
          b.binary(BinaryOp::Add,
                   b.cast(CastOp::ToF64,
                          b.binary(BinaryOp::IAdd, iv, b.constant_i32(1))),
                   scale);
      const ValueId s =
          b.binary(BinaryOp::Mul, b.extract(theta, {b.constant_i32(0)}), w);
      const ValueId c =
          b.binary(BinaryOp::Mul, b.extract(theta, {b.constant_i32(3)}),
                   b.unary(UnaryOp::Log, w));
      const ValueId t = b.binary(BinaryOp::Add, s, c);
      const ValueId is_fail = b.cmp(CmpOp::Eq, iv, b.constant_i32(9));
      const ValueId neg = b.cmp(CmpOp::Lt, scale, b.constant(0.0));
      const ValueId cond = b.binary(BinaryOp::And, is_fail, neg);
      (void)b.if_else(
          cond,
          [&]() {
            b.reject("mid-chunk reject");
            return std::vector<ValueId>{};
          },
          [&]() { return std::vector<ValueId>{}; });
      b.target_add(t);
      return std::vector<ValueId>{};
    });
    b.set_results({});
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("serial direct loop outlined",
                pass_outline_parfor_loops(*m, fn) == 1);
    auto prog = compile_high_module(
        m, fn,
        {LiveIn{"theta", 6, true, true}, LiveIn{"scale", 1, true, true}});

    const std::vector<std::vector<double>> pts = {
        {0.5, -1.2, 0.3, 2.1, -0.4, 0.7, 1.5},
        {-0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 2.0},
        {1.3, 0.8, -0.5, 0.9, 1.1, -2.0, 0.25},
        {0.5, -1.2, 0.3, 2.1, -0.4, 0.7, 1.5},
    };
    // Interpreter reference at tpc=1.
    std::vector<double> interp_lps(pts.size());
    std::vector<std::vector<double>> interp_grads(pts.size(),
                                                  std::vector<double>(7, 0.0));
    {
      StanLirRunner ri(prog, /*allow_native=*/false);
      for (size_t p = 0; p < pts.size(); ++p)
        interp_lps[p] = ri.gradient(nullptr, pts[p].data(), nullptr,
                                    interp_grads[p].data());
    }

    const std::vector<int> tpcs = thread_safe_build()
                                      ? std::vector<int>{1, 2, 4, 8}
                                      : std::vector<int>{1};
    std::vector<double> ref_lps(pts.size());
    std::vector<std::vector<double>> ref_grads(pts.size(),
                                               std::vector<double>(7, 0.0));
    for (bool allow_native : {false, true}) {
      SavedEnv env({"STANLI_JIT_FORCE", "STANLI_JIT_SYNC"});
      if (allow_native) {
        test_setenv("STANLI_JIT_FORCE", "1");
        test_setenv("STANLI_JIT_SYNC", "1");
      }
      const std::string eng = allow_native ? "jit" : "interp";
      for (int tpc : tpcs) {
        std::unique_ptr<ReduceExecutionContext> ctx;
        if (tpc > 1) ctx = std::make_unique<ReduceExecutionContext>(tpc);
        StanLirRunner r(prog, allow_native);
        const int64_t team_before = dispatch_counts(ChunkLayer::Loop).team;
        for (size_t p = 0; p < pts.size(); ++p) {
          std::vector<double> g(7, -999.0);
          const double lp =
              r.gradient(ctx.get(), pts[p].data(), nullptr, g.data());
          if (!allow_native && tpc == 1) {
            ref_lps[p] = lp;
            ref_grads[p] = g;
            expect_true("serial direct vs interp lp p=" + std::to_string(p),
                        bits_equal(lp, interp_lps[p]));
            for (size_t j = 0; j < g.size(); ++j)
              expect_true("serial direct vs interp g p=" + std::to_string(p),
                          bits_equal(g[j], interp_grads[p][j]));
          } else {
            expect_true("serial direct bit_diff lp (" + eng +
                            ") tpc=" + std::to_string(tpc),
                        bits_equal(lp, ref_lps[p]));
            for (size_t j = 0; j < g.size(); ++j)
              expect_true("serial direct bit_diff g (" + eng +
                              ") tpc=" + std::to_string(tpc),
                          bits_equal(g[j], ref_grads[p][j]));
          }
        }
        if (allow_native && jit_available())
          expect_true(
              "serial direct engine is Native tpc=" + std::to_string(tpc),
              r.gradient_engine() == Engine::Native);
        if (tpc > 1)
          expect_true("serial direct team dispatched (" + eng +
                          ") tpc=" + std::to_string(tpc),
                      dispatch_counts(ChunkLayer::Loop).team > team_before);
        // Mid-chunk exception on chunk > 0 (scale < 0), then clean recovery.
        const std::vector<double> bad = {0.5, -1.2, 0.3, 2.1, -0.4, 0.7, -1.0};
        bool caught = false;
        try {
          std::vector<double> g(7, 0.0);
          (void)r.gradient(ctx.get(), bad.data(), nullptr, g.data());
        } catch (const std::exception& e) {
          caught = std::string(e.what()).find("mid-chunk reject") !=
                   std::string::npos;
        }
        expect_true("serial direct mid-chunk throw caught (" + eng +
                        ") tpc=" + std::to_string(tpc),
                    caught);
        std::vector<double> g_after(7, -123.0);
        const double lp_after =
            r.gradient(ctx.get(), pts[0].data(), nullptr, g_after.data());
        expect_true("serial direct recovery lp (" + eng +
                        ") tpc=" + std::to_string(tpc),
                    bits_equal(lp_after, ref_lps[0]));
        for (size_t j = 0; j < g_after.size(); ++j)
          expect_true("serial direct recovery g (" + eng +
                          ") tpc=" + std::to_string(tpc),
                      bits_equal(g_after[j], ref_grads[0][j]));
      }
    }
  }

  // 2. Compensated AdjMode::Scatter (both kGatherRun vector/scalar and indexed
  //    with duplicates) inside a loop with enough trips to trigger
  //    kCompensated (4096 >= kFoldMinTerms * 16): assert kCompensated ops and
  //    comp cells are generated, force native JIT execution, and verify JIT
  //    matches interpreter bit-for-bit.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x =
        b.param(Type::vec(16, Elem::F64), /*static_var=*/true, /*active=*/true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(4095);
    const ValueId run_mod = b.constant_i32(12);
    const ValueId dup_idx = [&]() {
      const uint32_t off = (uint32_t)m->pool.size();
      m->pool.push_back(2.0);
      m->pool.push_back(5.0);
      m->pool.push_back(2.0);
      m->pool.push_back(13.0);
      return b.emit1(OpKind::Const, 0, {}, Type::vec(4, Elem::I32), off);
    }();
    (void)b.for_loop(lo, hi, {}, [&](ValueId iv, const std::vector<ValueId>&) {
      const ValueId run_idx = b.binary(BinaryOp::IMod, iv, run_mod);
      // kGatherRun vector slice (len=4).
      const ValueId run_v = b.emit1(OpKind::Gather, 0, {x, run_idx},
                                    Type::vec(4, Elem::F64), 0, kGatherRun);
      // Indexed gather with duplicate index (len=4).
      const ValueId ind_v =
          b.emit1(OpKind::Gather, 0, {x, dup_idx}, Type::vec(4, Elem::F64));
      // kGatherRun scalar (len=1).
      const ValueId run_s = b.emit1(OpKind::Gather, 0, {x, run_idx},
                                    Type::scalar(Elem::F64), 0, kGatherRun);
      const ValueId w = b.cast(CastOp::ToF64,
                               b.binary(BinaryOp::IAdd, iv, b.constant_i32(1)));
      const ValueId prod = b.binary(BinaryOp::Mul, run_v, ind_v);
      const ValueId p0 = b.extract(prod, {b.constant_i32(0)});
      const ValueId p1 = b.extract(prod, {b.constant_i32(1)});
      const ValueId p2 = b.extract(prod, {b.constant_i32(2)});
      const ValueId p3 = b.extract(prod, {b.constant_i32(3)});
      const ValueId sum =
          b.binary(BinaryOp::Add,
                   b.binary(BinaryOp::Add, b.binary(BinaryOp::Add, p0, p1),
                            b.binary(BinaryOp::Add, p2, p3)),
                   b.binary(BinaryOp::Mul, run_s, w));
      b.target_add(sum);
      return std::vector<ValueId>{};
    });
    b.set_results({});
    auto prog = compile_high_module(m, fn, {LiveIn{"x", 16, true, true}});
    // Confirm the compiled FwdBwd module actually contains kCompensated
    // AdjMode::Scatter ops with compensation cells for all three forms.
    int comp_run_vec = 0, comp_run_scalar = 0, comp_indexed = 0;
    const Module& cm = *prog->module;
    const Function& cfn = cm.functions[prog->ad.fwdbwd_fn];
    auto scan = [&](auto&& self, RegionId r) -> void {
      for (OpId oi : cm.region(r).ops) {
        const Op& op = cm.op(oi);
        if (op.kind == OpKind::AdjAccum &&
            static_cast<AdjMode>(op.sub) == AdjMode::Scatter &&
            (op.flags & kCompensated)) {
          const ValueId dst = cm.in(op, 0);
          const uint32_t cell = dst.v < cfn.val_to_adj_cell.size()
                                    ? cfn.val_to_adj_cell[dst.v]
                                    : kNone;
          const bool has_comp = cell != kNone && cell < cfn.comp_cell.size() &&
                                cfn.comp_cell[cell] != kNone;
          expect_true("comp scatter has comp_cell", has_comp);
          if (op.law & kGatherRun) {
            if (cm.type(cm.in(op, 1)).size() > 1)
              ++comp_run_vec;
            else
              ++comp_run_scalar;
          } else {
            ++comp_indexed;
          }
        }
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };
    scan(scan, cfn.body);
    expect_true("comp scatter generated run vector op", comp_run_vec > 0);
    expect_true("comp scatter generated run scalar op", comp_run_scalar > 0);
    expect_true("comp scatter generated indexed op", comp_indexed > 0);

    std::vector<double> inp(16);
    for (int i = 0; i < 16; ++i)
      inp[(size_t)i] = 0.1 * (i + 1) * (i % 2 ? -1 : 1);
    std::vector<double> gi(16, 0.0), gj(16, 0.0);
    StanLirRunner ri(prog, /*allow_native=*/false);
    const double lpi = ri.gradient(nullptr, inp.data(), nullptr, gi.data());
    SavedEnv env({"STANLI_JIT_FORCE", "STANLI_JIT_SYNC"});
    test_setenv("STANLI_JIT_FORCE", "1");
    test_setenv("STANLI_JIT_SYNC", "1");
    StanLirRunner rj(prog, /*allow_native=*/true);
    const double lpj = rj.gradient(nullptr, inp.data(), nullptr, gj.data());
    if (jit_available())
      expect_true("comp scatter ran on Native JIT",
                  rj.gradient_engine() == Engine::Native);
    expect_true("comp scatter jit vs interp lp", bits_equal(lpi, lpj));
    for (size_t k = 0; k < 16; ++k)
      expect_true("comp scatter jit vs interp g[" + std::to_string(k) + "]",
                  bits_equal(gi[k], gj[k]));
  }

  // 3. Strict AdjZeroPrefix skip proof regressions:
  //    (a) Two AdjZeroPrefix ops (`zero; accum(1); zero; accum(2)`): skipping
  //        on chunk > 0 would produce 3 instead of 2 per chunk.
  //    (b) Single top-level AdjZeroPrefix preceded by an adjoint op
  //        (`accum(1); zero; accum(2)`): must not skip either.
  for (int mode = 0; mode < 2; ++mode) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn_idx = b.begin_function(FunctionRole::FwdBwd);
    const ValueId lo = b.param(Type::scalar(Elem::F64), true, true);
    const ValueId hi = b.param(Type::scalar(Elem::F64), true, true);
    const ValueId c1 = b.constant(1.0);
    const ValueId c2 = b.constant(2.0);
    if (mode == 0) {
      b.emit(OpKind::AdjZero, 0, {}, {}, 2u, kAdjZeroPrefix);
    } else {
      b.emit(OpKind::AdjZero, 0, {lo}, {}, 0, 0, kEffect);
      b.emit(OpKind::AdjZero, 0, {hi}, {}, 0, 0, kEffect);
    }
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {lo, c1}, {}, 0, 0,
           kEffect);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {hi, c1}, {}, 0, 0,
           kEffect);
    b.emit(OpKind::AdjZero, 0, {}, {}, 2u, kAdjZeroPrefix);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {lo, c2}, {}, 0, 0,
           kEffect);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {hi, c2}, {}, 0, 0,
           kEffect);
    b.set_results({});
    Function& fn = m->functions[fn_idx];
    fn.n_adj_cells = 2;
    fn.n_adj = 2;
    fn.n_adj_entry = 0;
    fn.adj_cell_offset = {0, 1};
    fn.val_to_adj_cell.assign(m->types.size(), kNone);
    fn.val_to_adj_cell[lo.v] = 0;
    fn.val_to_adj_cell[hi.v] = 1;
    layout_values(*m);
    assert_module_valid(*m, IrStage::Core, "adj_zero_prefix_regression");

    auto prog = std::make_shared<StanLirProgram>();
    prog->module = m;
    prog->ad.fwdbwd_fn = fn_idx;
    prog->has_target = false;
    prog->kind = ProgramKind::Model;
    prog->ins = {LiveIn{"lo", 1, true, true}, LiveIn{"hi", 1, true, true}};

    const std::string tag =
        mode == 0 ? "double AdjZeroPrefix" : "post-adj AdjZeroPrefix";
    for (bool allow_native : {false, true}) {
      SavedEnv env({"STANLI_JIT_FORCE", "STANLI_JIT_SYNC"});
      if (allow_native) {
        test_setenv("STANLI_JIT_FORCE", "1");
        test_setenv("STANLI_JIT_SYNC", "1");
      }
      StanLirRunner r(prog, allow_native);
      double acc0 = 0.0, acc1 = 0.0;
      double* dsts[2] = {&acc0, &acc1};
      const double in0[2] = {0.0, 1.0};
      const double in1[2] = {2.0, 3.0};
      double lp = 0.0;
      bool clean0 = true, clean1 = true;
      expect_true(tag + " chunk 0 ok",
                  r.gradient_chunk_add(nullptr, in0, true, false, dsts, 2, &lp,
                                       &clean0));
      expect_true(tag + " chunk 0 not skip-eligible", !clean0);
      expect_true(tag + " chunk 0 val == 2",
                  bits_equal(acc0, 2.0) && bits_equal(acc1, 2.0));
      expect_true(tag + " chunk 1 ok",
                  r.gradient_chunk_add(nullptr, in1, false, true, dsts, 2, &lp,
                                       &clean1));
      expect_true(tag + " chunk 1 not skip-eligible", !clean1);
      expect_true(tag + " two chunks val == 4 (not 5)",
                  bits_equal(acc0, 4.0) && bits_equal(acc1, 4.0));
      if (allow_native && jit_available())
        expect_true(tag + " ran on Native JIT",
                    r.gradient_engine() == Engine::Native);
    }
  }
}

void check_cran_limit_cores_parfor_cap() {
#ifdef STAN_THREADS
  const char* prev = std::getenv("_R_CHECK_LIMIT_CORES_");
  const std::string saved = prev ? prev : "";
  const bool had_prev = prev != nullptr;
  test_setenv("_R_CHECK_LIMIT_CORES_", "true");

  ParForTeam t1(4);
  ParForTeam t2(4);
  expect_true("ParForTeam capped to <= 2 under _R_CHECK_LIMIT_CORES_",
              t1.threads() <= 2 && t2.threads() <= 2);

  std::atomic<int> active_workers{0};
  std::atomic<int> peak_workers{0};
  std::atomic<int> sum1{0};
  std::atomic<int> sum2{0};
  struct WorkState {
    std::thread::id caller;
    std::atomic<int>* active_workers;
    std::atomic<int>* peak_workers;
    std::atomic<int>* sum;
  };
  auto run_chunk = [](void* raw, size_t i) {
    auto* st = static_cast<WorkState*>(raw);
    if (std::this_thread::get_id() != st->caller) {
      const int cur = st->active_workers->fetch_add(1) + 1;
      int p = st->peak_workers->load();
      while (cur > p && !st->peak_workers->compare_exchange_weak(p, cur)) {
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      st->active_workers->fetch_sub(1);
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    st->sum->fetch_add((int)i + 1);
  };
  auto run_team = [&](ParForTeam& team, std::atomic<int>& sum) {
    WorkState st{std::this_thread::get_id(), &active_workers, &peak_workers,
                 &sum};
    for (int iter = 0; iter < 40; ++iter) team.run(8, &st, run_chunk);
  };
  std::thread th1(run_team, std::ref(t1), std::ref(sum1));
  std::thread th2(run_team, std::ref(t2), std::ref(sum2));
  th1.join();
  th2.join();
  expect_true("concurrent ParForTeam worker cap <= 1",
              peak_workers.load() <= 1);
  expect_true("concurrent ParForTeam sums match",
              sum1.load() == 40 * 36 && sum2.load() == 40 * 36);

  if (had_prev) {
    test_setenv("_R_CHECK_LIMIT_CORES_", saved.c_str());
  } else {
    test_unsetenv("_R_CHECK_LIMIT_CORES_");
  }
#endif
}

void check_segmented_over_64_carried() {
  constexpr int64_t K = 80;
  constexpr int64_t N = 24;  // 6 segments of 4 trips
  auto m = std::make_shared<Module>();
  m->data_pool.resize((size_t)N);
  for (int64_t i = 0; i < N; ++i)
    m->data_pool[(size_t)i] = 0.25 + 0.03 * (double)(i % 5);
  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(2), true, true);
  const ValueId xs = b.data(Type::vec((int32_t)N), 0);
  const ValueId t0 = b.extract(theta, {b.constant_i32(0)});
  const ValueId t1 = b.extract(theta, {b.constant_i32(1)});
  const ValueId c0 = b.constant(0.0);
  const ValueId ci0 = b.constant_i32(0);
  const ValueId ci4 = b.constant_i32(4);
  std::vector<ValueId> inits((size_t)K, c0);
  const auto out = b.for_loop(
      ci0, b.constant_i32((int32_t)(N - 1)), inits,
      [&](ValueId iv, const std::vector<ValueId>& st) {
        const ValueId xi = b.extract(xs, {iv});
        const ValueId is_reset =
            b.cmp(CmpOp::Eq, b.binary(BinaryOp::IMod, iv, ci4), ci0);
        const ValueId seed = b.binary(BinaryOp::Add, t0, xi);
        std::vector<ValueId> next((size_t)K);
        for (int64_t k = 0; k < K; ++k) {
          const ValueId base = b.if_else(
              is_reset, [&]() { return std::vector<ValueId>{seed}; },
              [&]() { return std::vector<ValueId>{st[(size_t)k]}; })[0];
          const ValueId upd = b.binary(
              BinaryOp::Add, base,
              b.binary(BinaryOp::Mul, t1, b.constant(0.01 * (double)(k + 1))));
          next[(size_t)k] = upd;
        }
        b.target_add(b.binary(BinaryOp::Mul, next[0], next[(size_t)(K - 1)]));
        return next;
      });
  (void)out;
  b.set_results({});

  const auto a = analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
  expect_true(
      "n_out=80 segmented loop accepted (>64 carried slots): " + a.reason,
      a.safe);
  expect_true("n_out=80 segmented loop has >= 2 segments",
              a.segments.size() >= 2);
  if (!a.safe) return;

  auto serial_m = std::make_shared<Module>(*m);
  auto par_m = std::make_shared<Module>(*m);
  {
    ChunkScope disable(ChunkLayer::Loop, -1);
    expect_true("n_out=80 serial not outlined",
                pass_outline_parfor_loops(*serial_m, fn) == 0);
  }
  {
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("n_out=80 segmented loop outlined OP_PAR_FOR",
                pass_outline_parfor_loops(*par_m, fn) == 1);
  }

  const std::vector<double> x{0.7, -0.4};
  auto oprog =
      compile_high_module(serial_m, fn, {LiveIn{"theta", 2, true, true}});
  auto pprog = compile_high_module(par_m, fn, {LiveIn{"theta", 2, true, true}});
  StanLirRunner orunner(oprog);
  std::vector<double> og(2, 0.0);
  const double olp = orunner.gradient(nullptr, x.data(), nullptr, og.data());

  ReduceExecutionContext ctx(thread_safe_build() ? 4 : 1,
                             ReduceExecutionContext::ParForOnly{});
  StanLirRunner prunner(pprog);
  std::vector<double> pg(2, 0.0);
  const double plp = prunner.gradient(&ctx, x.data(), nullptr, pg.data());
  expect_true("n_out=80 segmented lp parity", std::fabs(plp - olp) <= 1e-12);
  for (size_t i = 0; i < x.size(); ++i)
    expect_true("n_out=80 segmented grad[" + std::to_string(i) + "] parity",
                std::fabs(pg[i] - og[i]) <= 1e-12);
}

// ---------------------------------------------------------------------------
// Issue #1056: SumSlotPlan (ScalarSum, ScatterOverwrite, ScatterSum)
// ---------------------------------------------------------------------------
void check_issue_1056_sum_slots() {
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kInf = std::numeric_limits<double>::infinity();
  const double kMax = std::numeric_limits<double>::max();
  const std::vector<int> tpcs =
      thread_safe_build() ? std::vector<int>{1, 2, 4, 8} : std::vector<int>{1};

  auto check_sum_tadd_par = [&](const std::string& tag,
                                const std::shared_ptr<Module>& m, uint32_t fn,
                                const std::vector<LiveIn>& ins,
                                const std::vector<double>& x, double oracle_lp,
                                const std::vector<double>& oracle_g,
                                bool expect_tier1, int expected_outlined = 1,
                                double tol = 1e-11) {
    Module mc = *m;
    const OpId fop = first_top_for(mc, fn);
    if (expect_tier1) {
      expect_true(tag + " Tier 1 analyze safe",
                  analyze_parfor_loop(mc, fn, fop).safe);
    }
    int n_out = 0;
    {
      ChunkScope force(ChunkLayer::Loop, 4);
      n_out = pass_outline_parfor_loops(*m, fn);
    }
    expect_true(tag + " outlined == " + std::to_string(expected_outlined),
                n_out == expected_outlined);
    auto prog = compile_high_module(m, fn, ins);
    double ref_lp = 0.0;
    std::vector<double> ref_g;
    for (int tpc : tpcs) {
      std::unique_ptr<ReduceExecutionContext> ctx;
      if (tpc > 1)
        ctx = std::make_unique<ReduceExecutionContext>(
            tpc, ReduceExecutionContext::ParForOnly{});
      std::vector<double> g(x.size(), 0.0);
      const double lp =
          StanLirRunner(prog).gradient(ctx.get(), x.data(), nullptr, g.data());
      if (std::isnan(oracle_lp)) {
        expect_true(tag + " lp is NaN", std::isnan(lp));
      } else if (std::isinf(oracle_lp)) {
        expect_true(
            tag + " lp is Inf with matching sign",
            std::isinf(lp) && std::signbit(lp) == std::signbit(oracle_lp));
      } else {
        expect_true(
            tag + " lp matches oracle",
            std::fabs(lp - oracle_lp) <= tol * (1.0 + std::fabs(oracle_lp)));
        for (size_t k = 0; k < oracle_g.size(); ++k)
          expect_true(tag + " grad[" + std::to_string(k) + "] matches oracle",
                      std::fabs(g[k] - oracle_g[k]) <=
                          tol * (1.0 + std::fabs(oracle_g[k])));
      }
      if (tpc == 1) {
        ref_lp = lp;
        ref_g = g;
      } else if (!std::isnan(oracle_lp)) {
        int bdiff = bits_equal(lp, ref_lp) ? 0 : 1;
        for (size_t k = 0; k < g.size(); ++k)
          if (!bits_equal(g[k], ref_g[k])) ++bdiff;
        expect_true(tag + " bit-identical across tpc=" + std::to_string(tpc),
                    bdiff == 0);
      }
    }
  };

  auto make_sum_vec_tadd = [&](Module& m, Builder& b, uint32_t fn, ValueId arr,
                               int64_t len) {
    KernelSite site;
    bind_kernel_site(OP_SUM_VEC, 0, {len}, 1, {}, nullptr, &site);
    site.adjoint_mask = 1u;
    const uint32_t sidx = (uint32_t)m.sites.size();
    m.sites.push_back(std::move(site));
    const ValueId sum_v{(uint32_t)m.types.size()};
    Type st = Type::scalar(Elem::F64);
    st.flags |= kStaticVar;
    m.types.push_back(st);
    Op sop;
    sop.kind = OpKind::CallKernel;
    sop.sub = (uint16_t)KernelCall::Forward;
    sop.aux = sidx;
    sop.first_in = (uint32_t)m.operands.size();
    sop.n_in = 1;
    m.operands.push_back(arr);
    sop.first_out = (uint32_t)m.operands.size();
    sop.n_out = 1;
    m.operands.push_back(sum_v);
    m.regions[m.functions[fn].body.v].ops.push_back(m.add_op(sop));
    b.target_add(sum_v);
    return sum_v;
  };

  auto make_reduce_sum_tadd = [&](Module&, Builder& b, ValueId vec_v) {
    const ValueId sv = b.reduce(ReduceOp::Sum, vec_v, SumGrouping::InOrder);
    b.target_add(sv);
    return sv;
  };

  auto find_first_parfor_spec = [](const Module& m) -> const ParForSpec* {
    for (const auto& s : m.sites)
      if (s.opcode == OP_PAR_FOR && s.udata)
        return static_cast<const ParForSpec*>(s.udata.get());
    return nullptr;
  };

  auto is_flat_tier1_spec = [](const ParForSpec* spec, int64_t expected_trips) {
    if (!spec || !spec->program || !spec->program->module) return false;
    if (spec->hi - spec->lo + 1 != expected_trips) return false;
    const Module& cm = *spec->program->module;
    for (OpId oi : cm.region(cm.functions[0].body).ops) {
      const Op op = cm.op(oi);
      if (op.kind != OpKind::For) continue;
      // Tier 2 seg_body has Extract(seg_lo_tbl), Extract(seg_hi_tbl), For,
      // Yield; its inner For bounds come from Extract, not constants/params.
      const auto& bops = cm.region(op.region_id(0)).ops;
      if (bops.size() == 4 && cm.op(bops[0]).kind == OpKind::Extract &&
          cm.op(bops[1]).kind == OpKind::Extract &&
          cm.op(bops[2]).kind == OpKind::For &&
          cm.op(bops[3]).kind == OpKind::Yield)
        return false;
      return true;
    }
    return false;
  };

  // --- 1. Matthijs's 4 CJS multistate cases E2E (embedded/portable stanc) ---
#if defined(STANLI_EMBED_STANC) || defined(STANLI_HAS_TEST_STANC)
  {
    auto make_cjs_stan = [](const char* kind) -> std::string {
      std::string sig, init, add, ret, call;
      if (std::strcmp(kind, "vector") == 0) {
        sig = "vector cjs";
        init = "vector[I] log_lik;";
        add = "log_lik[i] = log_sum_exp(Omega);";
        ret = "return log_lik;";
        call = "target += sum(cjs(y, f, log_H, logit_p));";
      } else if (std::strcmp(kind, "vector_add") == 0) {
        sig = "vector cjs";
        init = "vector[I] log_lik = zeros_vector(I);";
        add = "log_lik[i] += log_sum_exp(Omega);";
        ret = "return log_lik;";
        call = "target += sum(cjs(y, f, log_H, logit_p));";
      } else if (std::strcmp(kind, "real") == 0) {
        sig = "real cjs";
        init = "real log_lik = 0;";
        add = "log_lik += log_sum_exp(Omega);";
        ret = "return log_lik;";
        call = "target += cjs(y, f, log_H, logit_p);";
      } else {
        sig = "void cjs_lp";
        init = "";
        add = "target += log_sum_exp(Omega);";
        ret = "";
        call = "cjs_lp(y, f, log_H, logit_p);";
      }
      return "functions {\n" + sig +
             "(data array[,] int y, data array[] int f, matrix log_H, matrix "
             "logit_p) {\n"
             "  int I = size(y), J = size(y[1]), S = rows(log_H);\n"
             "  matrix[S, J] log_p = log_inv_logit(logit_p), log_1mp = "
             "log1m_inv_logit(logit_p);\n"
             "  " +
             init +
             "\n"
             "  for (i in 1:I) {\n"
             "    vector[S] Omega = rep_vector(negative_infinity(), S);\n"
             "    Omega[y[i, f[i]]] = 0;\n"
             "    for (j in f[i] + 1:J) {\n"
             "      vector[S] prev = Omega;\n"
             "      for (s in 1:S) {\n"
             "        Omega[s] = y[i, j] == 0 ? log_sum_exp(prev + log_H[:, "
             "s]) + log_1mp[s, j]\n"
             "          : y[i, j] == s ? log_sum_exp(prev + log_H[:, s]) + "
             "log_p[s, j]\n"
             "          : negative_infinity();\n"
             "      }\n"
             "    }\n"
             "    " +
             add +
             "\n"
             "  }\n"
             "  " +
             ret +
             "\n"
             "}\n}\n"
             "data {\n"
             "  int<lower=1> I, J, S;\n"
             "  array[I, J] int<lower=0, upper=S> y;\n"
             "  array[I] int<lower=1, upper=J> f;\n"
             "}\n"
             "parameters {\n"
             "  array[S] simplex[S] H;\n"
             "  matrix[S, J] logit_p;\n"
             "}\n"
             "model {\n"
             "  matrix[S, S] log_H;\n"
             "  for (s in 1:S) log_H[s] = log(H[s])';\n"
             "  to_vector(logit_p) ~ std_normal();\n"
             "  " +
             call + "\n}\n";
    };

    // Deterministic test dataset I=40 (> kPlainSumMax=32), J=8, S=3.
    const int I = 40, J = 8, S = 3;
    std::string json = "{\"I\":" + std::to_string(I) +
                       ",\"J\":" + std::to_string(J) +
                       ",\"S\":" + std::to_string(S) + ",\"f\":[";
    for (int i = 0; i < I; ++i) {
      if (i) json += ",";
      json += std::to_string(1 + (i % 3));
    }
    json += "],\"y\":[";
    for (int i = 0; i < I; ++i) {
      if (i) json += ",";
      json += "[";
      const int fi = 1 + (i % 3);
      for (int j = 0; j < J; ++j) {
        if (j) json += ",";
        int v = 0;
        if (j + 1 == fi)
          v = 1 + (i % S);
        else if (j + 1 > fi && ((i * 7 + j * 13) % 5 < 2))
          v = 1 + ((i + j) % S);
        json += std::to_string(v);
      }
      json += "]";
    }
    json += "]}";
    const DataMap data = DataMap::from_json(json);
    const int n_u = S * (S - 1) + S * J;
    std::vector<double> u(n_u, 0.0);
    for (int k = 0; k < n_u; ++k) u[k] = -0.5 + 1.0 * ((k * 37) % 19) / 18.0;

    std::vector<double> lp_by_case;
    for (const char* kind : {"vector", "vector_add", "real", "lp"}) {
      const std::string tag = std::string("cjs[") + kind + "]";
      const std::string code = make_cjs_stan(kind);
      const StancResult sr =
          embedded_stanc_compile(code.c_str(), "cjs.stan", nullptr, 0, 0);
      expect_true(tag + " stanc ok: " + sr.error, sr.mir.has_value());
      if (!sr.mir) continue;

      CompileOptions o1;
      o1.outline_parfor = false;
      CompiledModel cm1 = compile_model(*sr.mir, data, 1, o1);
      expect_true(tag + " tpc=1 not outlined", cm1.parfor_chunks.empty());
      std::vector<double> g1(n_u, 0.0);
      double lp1 = 0.0;
      {
        Executor ex1(std::move(cm1.program));
        std::copy(u.begin(), u.end(), ex1.params_data());
        lp1 = ex1.gradient(g1.data());
      }

      double ref_lp = 0.0;
      std::vector<double> ref_g;
      ChunkScope force(ChunkLayer::Loop, 4);
      for (int tpc :
           thread_safe_build() ? std::vector<int>{2, 4} : std::vector<int>{}) {
        CompiledModel cm = compile_model(*sr.mir, data, 1, CompileOptions{});
        // Under forced ChunkScope, prior loops (e.g. log_H / std_normal) may
        // also outline; verify exactly one flat Tier-1 OP_PAR_FOR covers 1..I.
        int cjs_tier1_count = 0;
        if (cm.program.program && cm.program.program->module) {
          for (const auto& s : cm.program.program->module->sites) {
            if (s.opcode != OP_PAR_FOR || !s.udata) continue;
            const auto* spec = static_cast<const ParForSpec*>(s.udata.get());
            if (spec->hi - spec->lo + 1 == I && is_flat_tier1_spec(spec, I))
              ++cjs_tier1_count;
          }
        }
        expect_true(tag + " outlined via exactly one Tier 1 flat I-trip loop",
                    cjs_tier1_count == 1);
        Executor ex(std::move(cm.program));
        ReduceExecutionContext ctx(tpc, ReduceExecutionContext::ParForOnly{});
        ex.set_reduce_context(&ctx);
        std::vector<double> g(n_u, 0.0);
        std::copy(u.begin(), u.end(), ex.params_data());
        const double lp = ex.gradient(g.data());
        expect_true(tag + " lp matches tpc=1",
                    std::fabs(lp - lp1) <= 1e-11 * (1.0 + std::fabs(lp1)));
        for (int k = 0; k < n_u; ++k)
          expect_true(
              tag + " grad[" + std::to_string(k) + "] matches tpc=1",
              std::fabs(g[k] - g1[k]) <= 1e-11 * (1.0 + std::fabs(g1[k])));
        if (tpc == 2) {
          ref_lp = lp;
          ref_g = g;
        } else {
          int bdiff = bits_equal(lp, ref_lp) ? 0 : 1;
          for (int k = 0; k < n_u; ++k)
            if (!bits_equal(g[k], ref_g[k])) ++bdiff;
          expect_true(tag + " bit-identical across tpc=2,4", bdiff == 0);
        }
      }
      if (thread_safe_build()) lp_by_case.push_back(ref_lp);
    }
    if (lp_by_case.size() == 4) {
      for (size_t i = 1; i < 4; ++i)
        expect_true("cjs all 4 variants agree closely",
                    std::fabs(lp_by_case[i] - lp_by_case[0]) <=
                        1e-11 * (1.0 + std::fabs(lp_by_case[0])));
    }
  }
#endif

  // --- 2. Independent closed-form C++ oracle tests ---
  // 2a. ScalarSum: acc += (p0*i + p1*i*i), acc -= p0*0.5, sequential updates,
  //     conditional branch, inner For, prior TargetAdd.
  {
    const int N = 16;
    const std::vector<double> x = {0.7, -0.35};
    double olp = 2.0 * x[0] * x[0], og0 = 4.0 * x[0], og1 = 0.0;
    for (int i = 0; i < N; ++i) {
      const double a = x[0] * (double)i;
      const double b = x[1] * (double)(i * i);
      olp += a + b - 0.5 * x[0];
      og0 += (double)i - 0.5;
      og1 += (double)(i * i);
      if (i % 2 == 0) {
        olp += 0.25 * x[1];
        og1 += 0.25;
      }
      for (int j = 0; j < 3; ++j) {
        olp += (double)(j + 1) * 0.1 * x[0];
        og0 += (double)(j + 1) * 0.1;
      }
    }
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(2), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId p1 = b.extract(p, {b.constant_i32(1)});
    b.target_add(b.binary(BinaryOp::Mul, b.constant(2.0),
                          b.binary(BinaryOp::Mul, p0, p0)));
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(N - 1), {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId id = b.cast(CastOp::ToF64, iv);
          const ValueId a = b.binary(BinaryOp::Mul, p0, id);
          const ValueId bv =
              b.binary(BinaryOp::Mul, p1, b.binary(BinaryOp::Mul, id, id));
          ValueId acc = b.binary(BinaryOp::Add, st[0], a);
          acc = b.binary(BinaryOp::Add, bv, acc);  // swapped operand order
          acc = b.binary(BinaryOp::Sub, acc,
                         b.binary(BinaryOp::Mul, b.constant(0.5), p0));
          acc = b.if_else(
              b.cmp(CmpOp::Eq,
                    b.binary(BinaryOp::ISub, iv,
                             b.binary(BinaryOp::IMul,
                                      b.binary(BinaryOp::IDiv, iv,
                                               b.constant_i32(2)),
                                      b.constant_i32(2))),
                    b.constant_i32(0)),
              [&]() {
                return std::vector<ValueId>{
                    b.binary(BinaryOp::Add, acc,
                             b.binary(BinaryOp::Mul, b.constant(0.25), p1))};
              },
              [&]() { return std::vector<ValueId>{acc}; })[0];
          acc = b.for_loop(
              b.constant_i32(0), b.constant_i32(2), {acc},
              [&](ValueId jv, const std::vector<ValueId>& ist) {
                const ValueId jp1 =
                    b.cast(CastOp::ToF64,
                           b.binary(BinaryOp::IAdd, jv, b.constant_i32(1)));
                return std::vector<ValueId>{b.binary(
                    BinaryOp::Add, ist[0],
                    b.binary(BinaryOp::Mul,
                             b.binary(BinaryOp::Mul, jp1, b.constant(0.1)),
                             p0))};
              })[0];
          return std::vector<ValueId>{acc};
        });
    b.target_add(out[0]);
    b.set_results({});
    check_sum_tadd_par("ScalarSum analytical", m, fn,
                       {LiveIn{"p", 2, true, true}}, x, olp, {og0, og1},
                       /*expect_tier1=*/true);
  }

  // 2b. ScatterOverwrite: uninit Broadcast(NaN) full-coverage OP_SUM_VEC (N=40)
  //     AND Reduce(Sum) (N=16 <= kPlainSumMax) AND both-arms If full coverage.
  for (int N : {16, 40}) {
    const std::vector<double> x = {0.5, -0.3};
    double olp = 0.0, og0 = 0.0, og1 = 0.0;
    for (int i = 0; i < N; ++i) {
      const double di = (double)(i + 1);
      if (i % 2 == 0) {
        olp += x[0] * di;
        og0 += di;
      } else {
        olp += x[1] * di * di;
        og1 += di * di;
      }
    }
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(2), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId p1 = b.extract(p, {b.constant_i32(1)});
    const ValueId nan_v = b.broadcast(b.constant(kNaN), Type::vec(N));
    const auto out = b.for_loop(
        b.constant_i32(1), b.constant_i32(N), {nan_v},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId idx = b.binary(BinaryOp::ISub, iv, b.constant_i32(1));
          const ValueId di = b.cast(CastOp::ToF64, iv);
          const ValueId half = b.binary(BinaryOp::IDiv, idx, b.constant_i32(2));
          const ValueId rem =
              b.binary(BinaryOp::ISub, idx,
                       b.binary(BinaryOp::IMul, half, b.constant_i32(2)));
          return b.if_else(
              b.cmp(CmpOp::Eq, rem, b.constant_i32(0)),
              [&]() {
                return std::vector<ValueId>{
                    b.insert(st[0], {idx}, b.binary(BinaryOp::Mul, p0, di))};
              },
              [&]() {
                return std::vector<ValueId>{
                    b.insert(st[0], {idx},
                             b.binary(BinaryOp::Mul, p1,
                                      b.binary(BinaryOp::Mul, di, di)))};
              });
        });
    if (N > 32)
      make_sum_vec_tadd(*m, b, fn, out[0], N);
    else
      make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    check_sum_tadd_par(
        std::string("ScatterOverwrite NaN-init N=") + std::to_string(N), m, fn,
        {LiveIn{"p", 2, true, true}}, x, olp, {og0, og1},
        /*expect_tier1=*/true);
  }

  // 2c. ScatterOverwrite: active non-zero init_v fully overwritten (d/dinit==0)
  //     and +0.0-initialized partial overwrite.
  {
    const int N = 10;
    const std::vector<double> x = {0.8, 123.45};
    double olp = 0.0, og0 = 0.0;
    for (int i = 0; i < N; ++i) {
      olp += x[0] * (double)(i + 1);
      og0 += (double)(i + 1);
    }
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(2), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId p1 = b.extract(p, {b.constant_i32(1)});
    const ValueId init = b.broadcast(p1, Type::vec(N));
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(N - 1), {init},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId v =
              b.binary(BinaryOp::Mul, p0,
                       b.cast(CastOp::ToF64,
                              b.binary(BinaryOp::IAdd, iv, b.constant_i32(1))));
          return std::vector<ValueId>{b.insert(st[0], {iv}, v)};
        });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    check_sum_tadd_par("ScatterOverwrite active init overwritten", m, fn,
                       {LiveIn{"p", 2, true, true}}, x, olp, {og0, 0.0},
                       /*expect_tier1=*/true);
  }
  {
    const int N = 12;
    const std::vector<double> x = {0.4};
    double olp = 0.0, og0 = 0.0;
    for (int i = 0; i < 6; ++i) {
      olp += x[0] * (double)(i + 1);
      og0 += (double)(i + 1);
    }
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(N));
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(5), {z},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId v =
              b.binary(BinaryOp::Mul, p0,
                       b.cast(CastOp::ToF64,
                              b.binary(BinaryOp::IAdd, iv, b.constant_i32(1))));
          return std::vector<ValueId>{b.insert(st[0], {iv}, v)};
        });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    check_sum_tadd_par("ScatterOverwrite +0.0 partial", m, fn,
                       {LiveIn{"p", 1, true, true}}, x, olp, {og0},
                       /*expect_tier1=*/true);
  }

  // 2d. Tier 2 ScatterOverwrite: data-indexed & stride-2 full coverage.
  {
    auto m = std::make_shared<Module>();
    m->data_pool = {0.0, 2.0, 4.0, 5.0};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId idxs = b.data(Type::vec(4, Elem::I32), 0);
    const ValueId z = b.broadcast(b.constant(0.0), Type::vec(6));
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {z},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId idx = b.extract(idxs, {iv});
          const ValueId v =
              b.binary(BinaryOp::Mul, p0,
                       b.cast(CastOp::ToF64,
                              b.binary(BinaryOp::IAdd, iv, b.constant_i32(1))));
          return std::vector<ValueId>{b.insert(st[0], {idx}, v)};
        });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_true("data-indexed ScatterOverwrite refused by Tier 1",
                !analyze_parfor_loop(*m, fn, first_top_for(*m, fn)).safe);
    expect_true(
        "data-indexed ScatterOverwrite accepted by Tier 2",
        analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn)).safe);
    check_sum_tadd_par("Tier2 data-indexed ScatterOverwrite", m, fn,
                       {LiveIn{"p", 1, true, true}}, {0.75}, 0.75 * 10.0,
                       {10.0}, /*expect_tier1=*/false);
  }
  {
    const int M = 4, N = 8;
    const std::vector<double> x = {0.5, -0.2};
    double olp = 0.0, og0 = 0.0, og1 = 0.0;
    for (int i = 0; i < M; ++i) {
      olp += x[0] * (double)(2 * i + 1) + x[1] * (double)(2 * i + 2);
      og0 += (double)(2 * i + 1);
      og1 += (double)(2 * i + 2);
    }
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(2), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId p1 = b.extract(p, {b.constant_i32(1)});
    const ValueId nan_v = b.broadcast(b.constant(kNaN), Type::vec(N));
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(M - 1), {nan_v},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId i0 = b.binary(BinaryOp::IMul, iv, b.constant_i32(2));
          const ValueId i1 = b.binary(BinaryOp::IAdd, i0, b.constant_i32(1));
          const ValueId v0 =
              b.binary(BinaryOp::Mul, p0,
                       b.cast(CastOp::ToF64,
                              b.binary(BinaryOp::IAdd, i0, b.constant_i32(1))));
          const ValueId v1 =
              b.binary(BinaryOp::Mul, p1,
                       b.cast(CastOp::ToF64,
                              b.binary(BinaryOp::IAdd, i1, b.constant_i32(1))));
          ValueId s = b.insert(st[0], {i0}, v0);
          s = b.insert(s, {i1}, v1);
          return std::vector<ValueId>{s};
        });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_true("stride-2 NaN-init ScatterOverwrite refused by Tier 1",
                !analyze_parfor_loop(*m, fn, first_top_for(*m, fn)).safe);
    expect_true(
        "stride-2 NaN-init ScatterOverwrite accepted by Tier 2",
        analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn)).safe);
    check_sum_tadd_par("Tier2 stride-2 NaN-init ScatterOverwrite", m, fn,
                       {LiveIn{"p", 2, true, true}}, x, olp, {og0, og1},
                       /*expect_tier1=*/false);
  }

  // 2e. Multi-slot resetting recurrence + ScalarSum (no prologue) and
  //     + ScatterOverwrite (NaN init + prologue).
  {
    auto m = std::make_shared<Module>();
    m->data_pool = {1.0, 0.0, 1.0, 0.0, 1.0, 0.0};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(2), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId p1 = b.extract(p, {b.constant_i32(1)});
    const ValueId resets = b.data(Type::vec(6, Elem::I32), 0);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(5),
        {b.constant(0.0), b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId s = b.if_else(
              b.cmp(CmpOp::Ne, b.extract(resets, {iv}), b.constant_i32(0)),
              [&]() { return std::vector<ValueId>{p0}; },
              [&]() {
                return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p1)};
              })[0];
          return std::vector<ValueId>{s, b.binary(BinaryOp::Add, st[1], s)};
        });
    b.target_add(out[1]);
    b.set_results({});
    // 3 segments each yielding [p0, p0 + p1] => sum = 6*p0 + 3*p1.
    check_sum_tadd_par("Tier2 resetting + ScalarSum", m, fn,
                       {LiveIn{"p", 2, true, true}}, {0.4, 0.3},
                       6.0 * 0.4 + 3.0 * 0.3, {6.0, 3.0},
                       /*expect_tier1=*/false);
  }
  {
    auto m = std::make_shared<Module>();
    // Prologue at i=0 sets ReadOnly slot; segments start at i=1,3,5.
    m->data_pool = {0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(2), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId p1 = b.extract(p, {b.constant_i32(1)});
    const ValueId resets = b.data(Type::vec(7, Elem::I32), 0);
    const ValueId ci0 = b.constant_i32(0);
    const ValueId nan_v = b.broadcast(b.constant(kNaN), Type::vec(7));
    const auto out = b.for_loop(
        ci0, b.constant_i32(6), {b.constant(0.0), nan_v},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId ro = b.if_else(
              b.cmp(CmpOp::Eq, iv, ci0),
              [&]() { return std::vector<ValueId>{p0}; },
              [&]() { return std::vector<ValueId>{st[0]}; })[0];
          const ValueId term = b.if_else(
              b.cmp(CmpOp::Ne, b.extract(resets, {iv}), b.constant_i32(0)),
              [&]() { return std::vector<ValueId>{ro}; },
              [&]() {
                return std::vector<ValueId>{b.binary(BinaryOp::Add, ro, p1)};
              })[0];
          return std::vector<ValueId>{ro, b.insert(st[1], {iv}, term)};
        });
    make_reduce_sum_tadd(*m, b, out[1]);
    b.set_results({});
    // i=0: p0+p1; i=1,3,5: p0; i=2,4,6: p0+p1 => 7*p0 + 4*p1.
    const auto sa =
        analyze_segmented_parfor_loop(*m, fn, first_top_for(*m, fn));
    expect_true("Tier2 prologue + NaN ScatterOverwrite safe: " + sa.reason,
                sa.safe && sa.prologue_end == 0);
    check_sum_tadd_par("Tier2 prologue + NaN ScatterOverwrite", m, fn,
                       {LiveIn{"p", 2, true, true}}, {0.5, -0.1},
                       7.0 * 0.5 + 4.0 * (-0.1), {7.0, 4.0},
                       /*expect_tier1=*/false);
  }

  // --- 3. Special IEEE-754 tests ---
  // NaN and -Inf propagation on ScalarSum and ScatterOverwrite.
  for (double bad : {kNaN, -kInf}) {
    auto m = std::make_shared<Module>();
    m->data_pool = {1.0, bad, 2.0, 3.0};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId vals = b.data(Type::vec(4), 0);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId d =
              b.binary(BinaryOp::Add, b.extract(vals, {iv}),
                       b.binary(BinaryOp::Mul, p0, b.constant(0.0)));
          return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], d)};
        });
    b.target_add(out[0]);
    b.set_results({});
    check_sum_tadd_par(
        std::isnan(bad) ? "ScalarSum NaN prop" : "ScalarSum -Inf prop", m, fn,
        {LiveIn{"p", 1, true, true}}, {0.0}, bad, {0.0},
        /*expect_tier1=*/true);
  }
  // Overflow boundary test documenting §3.1 chunked reassociation:
  // [DBL_MAX, DBL_MAX, -DBL_MAX, -DBL_MAX] => +Inf serially vs NaN across 2
  // chunks.
  {
    auto m = std::make_shared<Module>();
    m->data_pool = {kMax, kMax, -kMax, -kMax};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId vals = b.data(Type::vec(4), 0);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId d =
              b.binary(BinaryOp::Add, b.extract(vals, {iv}),
                       b.binary(BinaryOp::Mul, p0, b.constant(0.0)));
          return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], d)};
        });
    b.target_add(out[0]);
    b.set_results({});
    {
      ChunkScope force(ChunkLayer::Loop, 2);
      expect_true("ScalarSum overflow boundary outlines",
                  pass_outline_parfor_loops(*m, fn) == 1);
    }
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 1, true, true}});
    const double x = 0.0;
    double g = 0.0;
    const double lp = StanLirRunner(prog).gradient(nullptr, &x, nullptr, &g);
    expect_true("ScalarSum overflow boundary matches chunked contract (NaN)",
                std::isnan(lp));
  }

  // --- 4. Structural, RowWindow & scaling stress tests ---
  // 4a. Two sequential outlined SumSlotPlan loops in one LogProb body.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(2), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId p1 = b.extract(p, {b.constant_i32(1)});
    const auto o1 = b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          return std::vector<ValueId>{
              b.binary(BinaryOp::Add, st[0],
                       b.binary(BinaryOp::Mul, p0, b.cast(CastOp::ToF64, iv)))};
        });
    b.target_add(o1[0]);
    const auto o2 = b.for_loop(
        b.constant_i32(0), b.constant_i32(7),
        {b.broadcast(b.constant(kNaN), Type::vec(8))},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          return std::vector<ValueId>{
              b.insert(st[0], {iv},
                       b.binary(BinaryOp::Mul, p1, b.cast(CastOp::ToF64, iv)))};
        });
    make_reduce_sum_tadd(*m, b, o2[0]);
    b.set_results({});
    // 0+1+...+7 = 28.
    check_sum_tadd_par("two sequential SumSlot loops", m, fn,
                       {LiveIn{"p", 2, true, true}}, {0.5, 1.5},
                       28.0 * (0.5 + 1.5), {28.0, 28.0},
                       /*expect_tier1=*/true, /*expected_outlined=*/2);
  }
  // 4b. RowWindow qualifying (v[iv]) and non-qualifying (v[0]) on ScalarSum
  //     and ScatterOverwrite, plus >6 captured inputs (Concat packing).
  for (bool is_scatter : {false, true}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId rw = b.param(Type::vec(8), true, true);
    const ValueId nonrw = b.param(Type::vec(8), true, true);
    std::vector<ValueId> extra;
    std::vector<LiveIn> ins{LiveIn{"rw", 8, true, true},
                            LiveIn{"nonrw", 8, true, true}};
    for (int k = 0; k < 6; ++k) {
      extra.push_back(b.param(Type::scalar(), true, true));
      ins.push_back(LiveIn{"e" + std::to_string(k), 1, true, true});
    }
    const ValueId init = is_scatter
                             ? b.broadcast(b.constant(kNaN), Type::vec(8))
                             : b.constant(0.0);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {init},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          ValueId acc = b.binary(BinaryOp::Add, b.extract(rw, {iv}),
                                 b.extract(nonrw, {b.constant_i32(0)}));
          for (ValueId ev : extra) acc = b.binary(BinaryOp::Add, acc, ev);
          return std::vector<ValueId>{
              is_scatter ? b.insert(st[0], {iv}, acc)
                         : b.binary(BinaryOp::Add, st[0], acc)};
        });
    if (is_scatter)
      make_reduce_sum_tadd(*m, b, out[0]);
    else
      b.target_add(out[0]);
    b.set_results({});
    {
      ChunkScope force(ChunkLayer::Loop, 4);
      expect_true(is_scatter ? "packed+RW ScatterOverwrite outlined"
                             : "packed+RW ScalarSum outlined",
                  pass_outline_parfor_loops(*m, fn) == 1);
    }
    const ParForSpec* spec = find_first_parfor_spec(*m);
    expect_true("packed+RW spec present", spec != nullptr);
    if (spec) {
      bool saw_rw = false, saw_nonrw = false;
      for (const auto& bind : spec->bindings) {
        if (bind.rows)
          saw_rw = true;
        else
          saw_nonrw = true;
      }
      expect_true("packed+RW has both rows=true and rows=false",
                  saw_rw && saw_nonrw);
    }
    std::vector<double> x(22, 0.25), og(22, 0.0);
    double olp = 0.0;
    for (int i = 0; i < 8; ++i) {
      olp += x[i];
      og[i] = 1.0;
      olp += x[8];
      og[8] += 1.0;
      for (int k = 0; k < 6; ++k) {
        olp += x[16 + k];
        og[16 + k] += 1.0;
      }
    }
    auto prog = compile_high_module(m, fn, ins);
    std::vector<double> g(22, 0.0);
    const double lp =
        StanLirRunner(prog).gradient(nullptr, x.data(), nullptr, g.data());
    expect_true("packed+RW lp matches oracle",
                std::fabs(lp - olp) <= 1e-12 * (1.0 + std::fabs(olp)));
    for (size_t k = 0; k < 22; ++k)
      expect_true("packed+RW grad matches oracle",
                  std::fabs(g[k] - og[k]) <= 1e-12 * (1.0 + std::fabs(og[k])));
  }
  // 4c. Long 128-step sequential carrier chain (verifies BFS worklist perf).
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(1), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(3), {b.constant(0.0)},
                   [&](ValueId, const std::vector<ValueId>& st) {
                     ValueId acc = st[0];
                     for (int k = 0; k < 128; ++k)
                       acc = b.binary(BinaryOp::Add, acc, p0);
                     return std::vector<ValueId>{acc};
                   });
    b.target_add(out[0]);
    b.set_results({});
    check_sum_tadd_par("ScalarSum 128-step sequential chain", m, fn,
                       {LiveIn{"p", 1, true, true}}, {0.25}, 128.0, {512.0},
                       /*expect_tier1=*/true);
  }

  // --- 5. Tangent AD pipeline separation & 1st/2nd-order tests ---
  for (bool is_scatter : {false, true}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId p = b.param(Type::scalar(), true, true);
    const ValueId init = is_scatter
                             ? b.broadcast(b.constant(kNaN), Type::vec(4))
                             : b.constant(0.0);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {init},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId w = b.cast(
              CastOp::ToF64, b.binary(BinaryOp::IAdd, iv, b.constant_i32(1)));
          // f(p) = sum_{k=1}^4 k * p^3 = 10 * p^3
          const ValueId term = b.binary(
              BinaryOp::Mul, w,
              b.binary(BinaryOp::Mul, p, b.binary(BinaryOp::Mul, p, p)));
          return std::vector<ValueId>{
              is_scatter ? b.insert(st[0], {iv}, term)
                         : b.binary(BinaryOp::Add, st[0], term)};
        });
    const ValueId res =
        is_scatter ? b.reduce(ReduceOp::Sum, out[0], SumGrouping::InOrder)
                   : out[0];
    b.set_results({res});
    // Non-LogProb Callback MUST NOT be outlined.
    expect_true("non-LogProb Callback not outlined",
                pass_outline_parfor_loops(*m, fn) == 0);
    TangentOptions to1;
    to1.active_params = {0};
    to1.tangent_params_active = false;
    const TangentResult r1 = build_tangent_ir(*m, fn, to1);
    expect_true("tangent 1st-order ok: " + r1.why, r1.ok);
    TangentOptions to2;
    to2.active_params = {0};
    to2.tangent_params_active = false;
    const TangentResult r2 = build_tangent_ir(*m, r1.fn_idx, to2);
    expect_true("tangent 2nd-order ok: " + r2.why, r2.ok);
    if (r1.ok && r2.ok) {
      auto run_cb = [&](uint32_t fn_idx, std::vector<LiveIn> ins,
                        const double* in_data) -> double {
        auto mc = std::make_shared<Module>(*m);
        auto prog = compile_high_module(mc, fn_idx, std::move(ins));
        prog->has_target = false;
        prog->kind = ProgramKind::Callback;
        prog->outs = {LiveOut{"d", 1}};
        double y = 0.0;
        StanLirRunner(prog, false).callback_forward(in_data, &y);
        return y;
      };
      const double in1[2] = {1.5, 1.0};
      const double y1 = run_cb(
          r1.fn_idx,
          {LiveIn{"p", 1, false, true}, LiveIn{"dp", 1, false, false}}, in1);
      // f'(1.5) = 30 * 1.5^2 = 67.5
      expect_true("tangent 1st-order exact", std::fabs(y1 - 67.5) <= 1e-12);

      const double in2[3] = {1.5, 1.0, 1.0};
      const double y2 =
          run_cb(r2.fn_idx,
                 {LiveIn{"p", 1, false, true}, LiveIn{"dp1", 1, false, false},
                  LiveIn{"dp2", 1, false, false}},
                 in2);
      // f''(1.5) = 60 * 1.5 = 90.0
      expect_true("tangent 2nd-order exact", std::fabs(y2 - 90.0) <= 1e-12);
    }
  }
  // Active OP_PAR_FOR passed to build_tangent_ir fails closed.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          return std::vector<ValueId>{
              b.binary(BinaryOp::Add, st[0],
                       b.binary(BinaryOp::Mul, p, b.cast(CastOp::ToF64, iv)))};
        });
    b.target_add(out[0]);
    b.set_results({});
    ChunkScope force(ChunkLayer::Loop, 4);
    expect_true("outline before tangent fail-closed check",
                pass_outline_parfor_loops(*m, fn) == 1);
    TangentOptions to;
    to.active_params = {0};
    const TangentResult tr = build_tangent_ir(*m, fn, to);
    expect_true("build_tangent_ir fails closed on OP_PAR_FOR", !tr.ok);
  }

  // --- 6. Negative soundness & boundary matrix ---
  auto expect_both_refused = [&](const std::string& tag, Module& m,
                                 uint32_t fn) {
    const OpId fop = first_top_for(m, fn);
    expect_true(tag + " (Tier 1 refused)",
                !analyze_parfor_loop(m, fn, fop).safe);
    expect_true(tag + " (Tier 2 refused)",
                !analyze_segmented_parfor_loop(m, fn, fop).safe);
  };

  // 6a. Non-TargetAdd / downstream consumer refusals on ScalarSum:
  //     if (acc > 0) with [1e16, 1, -1e16, 1], 1/acc, w*acc, log(abs(acc)+1),
  //     multi-use, conditional TargetAdd, Function::results export.
  {
    auto m = std::make_shared<Module>();
    m->data_pool = {1e16, 1.0, -1e16, 1.0};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const ValueId vals = b.data(Type::vec(4), 0);
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(3), {b.constant(0.0)},
                   [&](ValueId iv, const std::vector<ValueId>& st) {
                     return std::vector<ValueId>{
                         b.binary(BinaryOp::Add, st[0], b.extract(vals, {iv}))};
                   });
    b.if_else(
        b.cmp(CmpOp::Gt, out[0], b.constant(0.0)),
        [&]() {
          b.target_add(p);
          return std::vector<ValueId>{};
        },
        [&]() { return std::vector<ValueId>{}; });
    b.set_results({});
    expect_both_refused("ScalarSum if(acc>0) [1e16,1,-1e16,1]", *m, fn);
  }
  for (int ckind = 0; ckind < 6; ++ckind) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {b.constant(0.0)},
        [&](ValueId, const std::vector<ValueId>& st) {
          return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p)};
        });
    if (ckind == 0) {
      b.target_add(b.binary(BinaryOp::Div, b.constant(1.0), out[0]));
      b.set_results({});
    } else if (ckind == 1) {
      b.target_add(b.binary(BinaryOp::Mul, b.constant(2.0), out[0]));
      b.set_results({});
    } else if (ckind == 2) {
      b.target_add(b.unary(
          UnaryOp::Log, b.binary(BinaryOp::Add, b.unary(UnaryOp::Fabs, out[0]),
                                 b.constant(1.0))));
      b.set_results({});
    } else if (ckind == 3) {
      b.target_add(out[0]);
      b.target_add(out[0]);
      b.set_results({});
    } else if (ckind == 4) {
      b.if_else(
          b.cmp(CmpOp::Gt, p, b.constant(0.0)),
          [&]() {
            b.target_add(out[0]);
            return std::vector<ValueId>{};
          },
          [&]() { return std::vector<ValueId>{}; });
      b.set_results({});
    } else {
      b.set_results({out[0]});
    }
    expect_both_refused(
        "ScalarSum non-TargetAdd sink #" + std::to_string(ckind), *m, fn);
  }
  // 6b. Non-TargetAdd consumer on sum(v) for ScatterOverwrite / ScatterSum.
  for (bool is_add : {false, true}) {
    for (int ckind = 0; ckind < 3; ++ckind) {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::scalar(), true, true);
      const auto out = b.for_loop(
          b.constant_i32(0), b.constant_i32(3),
          {b.broadcast(b.constant(0.0), Type::vec(4))},
          [&](ValueId iv, const std::vector<ValueId>& st) {
            return std::vector<ValueId>{b.insert(
                st[0], {iv},
                is_add ? b.binary(BinaryOp::Add, b.extract(st[0], {iv}), p)
                       : p)};
          });
      const ValueId sv = b.reduce(ReduceOp::Sum, out[0], SumGrouping::InOrder);
      if (ckind == 0) {
        b.if_else(
            b.cmp(CmpOp::Gt, sv, b.constant(0.0)),
            [&]() {
              b.target_add(p);
              return std::vector<ValueId>{};
            },
            [&]() { return std::vector<ValueId>{}; });
      } else if (ckind == 1) {
        b.target_add(b.binary(BinaryOp::Mul, b.constant(2.0), sv));
      } else {
        b.if_else(
            b.cmp(CmpOp::Gt, p, b.constant(0.0)),
            [&]() {
              b.target_add(sv);
              return std::vector<ValueId>{};
            },
            [&]() { return std::vector<ValueId>{}; });
      }
      b.set_results({});
      expect_both_refused((is_add ? "ScatterSum" : "ScatterOverwrite") +
                              std::string(" non-TargetAdd sum sink #") +
                              std::to_string(ckind),
                          *m, fn);
    }
  }

  // 6c. Initializer refusals: ScalarSum (3.5, -DBL_MAX, -0.0, NaN, active),
  //     ScatterSum ([5,5], -0.0), and -0.0 signed-zero 1/acc preservation.
  for (double iv_c : {3.5, -kMax, -0.0, kNaN}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {b.constant(iv_c)},
        [&](ValueId, const std::vector<ValueId>& st) {
          return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p)};
        });
    b.target_add(out[0]);
    b.set_results({});
    expect_both_refused("ScalarSum bad const init", *m, fn);
  }
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {p},
        [&](ValueId, const std::vector<ValueId>& st) {
          return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p)};
        });
    b.target_add(out[0]);
    b.set_results({});
    expect_both_refused("ScalarSum active init", *m, fn);
  }
  // Verify -0.0 ScalarSum with 1/acc preserves -Inf at runtime.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {b.constant(-0.0)},
        [&](ValueId, const std::vector<ValueId>& st) {
          return b.if_else(
              b.cmp(CmpOp::Gt, p, b.constant(0.0)),
              [&]() {
                return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p)};
              },
              [&]() { return std::vector<ValueId>{st[0]}; });
        });
    b.target_add(b.binary(BinaryOp::Div, b.constant(1.0), out[0]));
    b.set_results({});
    expect_both_refused("ScalarSum -0.0 with 1/acc refused", *m, fn);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 1, true, true}});
    const double x = -1.0;
    double g = 0.0;
    const double lp = StanLirRunner(prog).gradient(nullptr, &x, nullptr, &g);
    expect_true("ScalarSum -0.0 preserves 1/-0.0 == -Inf",
                std::isinf(lp) && std::signbit(lp));
  }
  for (double iv_c : {5.0, -0.0}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3),
        {b.broadcast(b.constant(iv_c), Type::vec(4))},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          return std::vector<ValueId>{b.insert(
              st[0], {iv}, b.binary(BinaryOp::Add, b.extract(st[0], {iv}), p))};
        });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_both_refused("ScatterSum non-(+0.0) init", *m, fn);
  }
  // ScalarSum with prologue refused in Tier 2.
  {
    auto m = std::make_shared<Module>();
    m->data_pool = {0.0, 1.0, 0.0, 1.0, 0.0};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(2), true, true);
    const ValueId p0 = b.extract(p, {b.constant_i32(0)});
    const ValueId p1 = b.extract(p, {b.constant_i32(1)});
    const ValueId resets = b.data(Type::vec(5, Elem::I32), 0);
    const ValueId ci0 = b.constant_i32(0);
    const auto out = b.for_loop(
        ci0, b.constant_i32(4), {b.constant(0.0), b.constant(0.0)},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId ro = b.if_else(
              b.cmp(CmpOp::Eq, iv, ci0),
              [&]() { return std::vector<ValueId>{p0}; },
              [&]() { return std::vector<ValueId>{st[0]}; })[0];
          const ValueId term = b.if_else(
              b.cmp(CmpOp::Ne, b.extract(resets, {iv}), ci0),
              [&]() { return std::vector<ValueId>{ro}; },
              [&]() {
                return std::vector<ValueId>{b.binary(BinaryOp::Add, ro, p1)};
              })[0];
          return std::vector<ValueId>{ro, b.binary(BinaryOp::Add, st[1], term)};
        });
    b.target_add(out[1]);
    b.set_results({});
    expect_both_refused("ScalarSum with prologue", *m, fn);
  }

  // 6d. Mixed body_has_target_add on ScalarSum and ScatterOverwrite.
  for (bool is_scatter : {false, true}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const ValueId init = is_scatter ? b.broadcast(b.constant(0.0), Type::vec(2))
                                    : b.constant(0.0);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(1), {init},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          b.target_add(b.binary(BinaryOp::Add, b.constant(-kMax),
                                b.binary(BinaryOp::Mul, p, b.constant(0.0))));
          const ValueId term = b.binary(BinaryOp::Add, b.constant(kMax), p);
          return std::vector<ValueId>{
              is_scatter ? b.insert(st[0], {iv}, term)
                         : b.binary(BinaryOp::Add, st[0], term)};
        });
    if (is_scatter)
      make_reduce_sum_tadd(*m, b, out[0]);
    else
      b.target_add(out[0]);
    b.set_results({});
    expect_both_refused(is_scatter ? "mixed TargetAdd+ScatterOverwrite"
                                   : "mixed TargetAdd+ScalarSum",
                        *m, fn);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 1, true, true}});
    const double x = 0.0;
    double g = 0.0;
    const double lp = StanLirRunner(prog).gradient(nullptr, &x, nullptr, &g);
    expect_true("mixed -M/+M preserves serial NaN", std::isnan(lp));
  }

  // 6e. Coverage & BOTH asymmetric Tier 2 If directions.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3),
        {b.broadcast(b.constant(kNaN), Type::vec(4))},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          return b.if_else(
              b.cmp(CmpOp::Gt, p, b.constant(0.0)),
              [&]() { return std::vector<ValueId>{b.insert(st[0], {iv}, p)}; },
              [&]() { return std::vector<ValueId>{st[0]}; });
        });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_both_refused("NaN ScatterOverwrite conditional write", *m, fn);
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 1, true, true}});
    const double x = -1.0;
    double g = 0.0;
    const double lp = StanLirRunner(prog).gradient(nullptr, &x, nullptr, &g);
    expect_true("NaN ScatterOverwrite conditional keeps runtime NaN",
                std::isnan(lp));
  }
  for (bool then_writes : {true, false}) {
    auto m = std::make_shared<Module>();
    m->data_pool = {0.0, 1.0, 2.0, 3.0};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const ValueId idxs = b.data(Type::vec(4, Elem::I32), 0);
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(3),
                   {b.broadcast(b.constant(kNaN), Type::vec(4))},
                   [&](ValueId iv, const std::vector<ValueId>& st) {
                     const ValueId idx = b.extract(idxs, {iv});
                     return b.if_else(
                         b.cmp(CmpOp::Gt, p, b.constant(0.0)),
                         [&]() {
                           return std::vector<ValueId>{
                               then_writes ? b.insert(st[0], {idx}, p) : st[0]};
                         },
                         [&]() {
                           return std::vector<ValueId>{
                               then_writes ? st[0] : b.insert(st[0], {idx}, p)};
                         });
                   });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_both_refused(then_writes ? "Tier2 asym If (then writes, else empty)"
                                    : "Tier2 asym If (then empty, else writes)",
                        *m, fn);
  }
  // Different-index If arms on NaN ScatterOverwrite (len=4, trips=2, each arm
  // writes 1 index so must_count=2 < 4; and even with len=4, trips=4,
  // merged_last blocks next write).
  {
    auto m = std::make_shared<Module>();
    m->data_pool = {0.0, 2.0};
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const ValueId idxs = b.data(Type::vec(2, Elem::I32), 0);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(1),
        {b.broadcast(b.constant(kNaN), Type::vec(4))},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          const ValueId base = b.extract(idxs, {iv});
          return b.if_else(
              b.cmp(CmpOp::Gt, p, b.constant(0.0)),
              [&]() {
                return std::vector<ValueId>{b.insert(st[0], {base}, p)};
              },
              [&]() {
                return std::vector<ValueId>{b.insert(
                    st[0], {b.binary(BinaryOp::IAdd, base, b.constant_i32(1))},
                    p)};
              });
        });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_both_refused("ScatterOverwrite different-index If arms", *m, fn);
  }
  // Uninit NaN missing last element, and partial ScatterOverwrite with -0.0.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(2),
                   {b.broadcast(b.constant(kNaN), Type::vec(4))},
                   [&](ValueId iv, const std::vector<ValueId>& st) {
                     return std::vector<ValueId>{b.insert(st[0], {iv}, p)};
                   });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_both_refused("NaN ScatterOverwrite missing last element", *m, fn);
  }
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(1),
                   {b.broadcast(b.constant(-0.0), Type::vec(4))},
                   [&](ValueId iv, const std::vector<ValueId>& st) {
                     return std::vector<ValueId>{b.insert(st[0], {iv}, p)};
                   });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_both_refused("partial ScatterOverwrite with -0.0 init", *m, fn);
  }

  // 6f. Duplicate, non-monotonic, Extract-read, top-Yield reassignment,
  //     unknown-bounds inner For, bad ScalarSum ops, While/Print/Rng.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3),
        {b.broadcast(b.constant(0.0), Type::vec(4))},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          ValueId s = b.insert(st[0], {iv}, p);
          s = b.insert(s, {iv}, b.binary(BinaryOp::Add, p, b.constant(1.0)));
          return std::vector<ValueId>{s};
        });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_both_refused("ScatterOverwrite duplicate write in trip", *m, fn);
  }
  for (const std::vector<double>& perm :
       std::vector<std::vector<double>>{{0.0, 1.0, 1.0, 2.0},
                                        {0.0, 2.0, 1.0, 3.0},
                                        {2.0, 0.0, 1.0, 3.0},
                                        {-1.0, 0.0, 1.0, 2.0},
                                        {0.0, 1.0, 2.0, 4.0}}) {
    auto m = std::make_shared<Module>();
    m->data_pool = perm;
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const ValueId idxs = b.data(Type::vec(4, Elem::I32), 0);
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(3),
                   {b.broadcast(b.constant(0.0), Type::vec(4))},
                   [&](ValueId iv, const std::vector<ValueId>& st) {
                     return std::vector<ValueId>{
                         b.insert(st[0], {b.extract(idxs, {iv})}, p)};
                   });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_both_refused("ScatterOverwrite bad data index perm", *m, fn);
  }
  // Top-level Yield reassignment (v[i] = p; yield other_vec;).
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const ValueId other = b.broadcast(b.constant(1.0), Type::vec(4));
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(3),
                   {b.broadcast(b.constant(0.0), Type::vec(4))},
                   [&](ValueId iv, const std::vector<ValueId>& st) {
                     (void)b.insert(st[0], {iv}, p);
                     return std::vector<ValueId>{other};
                   });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_both_refused("ScatterOverwrite top-level Yield reassignment", *m,
                        fn);
  }
  // Unknown-bounds inner For carrying scatter slot.
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const ValueId n_dyn = b.data(Type::scalar(Elem::I32), 0);
    m->data_pool = {1.0};
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3),
        {b.broadcast(b.constant(0.0), Type::vec(4))},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          return b.for_loop(
              b.constant_i32(0), n_dyn, {st[0]},
              [&](ValueId, const std::vector<ValueId>& ist) {
                return std::vector<ValueId>{b.insert(ist[0], {iv}, p)};
              });
        });
    make_reduce_sum_tadd(*m, b, out[0]);
    b.set_results({});
    expect_both_refused("unknown-bounds inner For carrying scatter slot", *m,
                        fn);
  }
  // Bad ScalarSum ops: Add(cv, cv), Sub(delta, cv), Mul(cv, delta).
  for (int bkind = 0; bkind < 3; ++bkind) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {b.constant(0.0)},
        [&](ValueId, const std::vector<ValueId>& st) {
          if (bkind == 0)
            return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], st[0])};
          if (bkind == 1)
            return std::vector<ValueId>{b.binary(BinaryOp::Sub, p, st[0])};
          return std::vector<ValueId>{b.binary(BinaryOp::Mul, st[0], p)};
        });
    b.target_add(out[0]);
    b.set_results({});
    expect_both_refused("ScalarSum bad op #" + std::to_string(bkind), *m, fn);
  }
  // Inclusive bounds & boundary cases: lo > hi, lo == hi, 1-elem vector, OOB.
  for (int bcase = 0; bcase < 4; ++bcase) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    if (bcase == 0) {
      const auto out = b.for_loop(
          b.constant_i32(3), b.constant_i32(1), {b.constant(0.0)},
          [&](ValueId, const std::vector<ValueId>& st) {
            return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p)};
          });
      b.target_add(out[0]);
    } else if (bcase == 1) {
      const auto out = b.for_loop(
          b.constant_i32(2), b.constant_i32(2), {b.constant(0.0)},
          [&](ValueId, const std::vector<ValueId>& st) {
            return std::vector<ValueId>{b.binary(BinaryOp::Add, st[0], p)};
          });
      b.target_add(out[0]);
    } else if (bcase == 2) {
      const auto out =
          b.for_loop(b.constant_i32(0), b.constant_i32(0),
                     {b.broadcast(b.constant(0.0), Type::vec(1))},
                     [&](ValueId iv, const std::vector<ValueId>& st) {
                       return std::vector<ValueId>{b.insert(st[0], {iv}, p)};
                     });
      make_reduce_sum_tadd(*m, b, out[0]);
    } else {
      const auto out = b.for_loop(
          b.constant_i32(0), b.constant_i32(3),
          {b.broadcast(b.constant(0.0), Type::vec(4))},
          [&](ValueId iv, const std::vector<ValueId>& st) {
            return std::vector<ValueId>{b.insert(
                st[0], {b.binary(BinaryOp::IAdd, iv, b.constant_i32(1))}, p)};
          });
      make_reduce_sum_tadd(*m, b, out[0]);
    }
    b.set_results({});
    expect_both_refused("boundary case #" + std::to_string(bcase), *m, fn);
  }

  // 6g. Competing reject() within chunk and across chunks + runner recovery.
  for (bool is_scatter : {false, true}) {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar(), true, true);
    const ValueId init = is_scatter
                             ? b.broadcast(b.constant(kNaN), Type::vec(8))
                             : b.constant(0.0);
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(7), {init},
        [&](ValueId iv, const std::vector<ValueId>& st) {
          // When p < 0, fail at i = 1, 2 (same chunk) and i = 5 (later chunk).
          b.if_else(
              b.cmp(CmpOp::Lt, p, b.constant(0.0)),
              [&]() {
                b.if_else(
                    b.cmp(CmpOp::Eq, iv, b.constant_i32(1)),
                    [&]() {
                      b.reject("fail_at_1", {});
                      return std::vector<ValueId>{};
                    },
                    [&]() { return std::vector<ValueId>{}; });
                b.if_else(
                    b.cmp(CmpOp::Eq, iv, b.constant_i32(2)),
                    [&]() {
                      b.reject("fail_at_2", {});
                      return std::vector<ValueId>{};
                    },
                    [&]() { return std::vector<ValueId>{}; });
                b.if_else(
                    b.cmp(CmpOp::Eq, iv, b.constant_i32(5)),
                    [&]() {
                      b.reject("fail_at_5", {});
                      return std::vector<ValueId>{};
                    },
                    [&]() { return std::vector<ValueId>{}; });
                return std::vector<ValueId>{};
              },
              [&]() { return std::vector<ValueId>{}; });
          return std::vector<ValueId>{is_scatter
                                          ? b.insert(st[0], {iv}, p)
                                          : b.binary(BinaryOp::Add, st[0], p)};
        });
    if (is_scatter)
      make_reduce_sum_tadd(*m, b, out[0]);
    else
      b.target_add(out[0]);
    b.set_results({});
    {
      ChunkScope force(ChunkLayer::Loop, 4);
      expect_true(is_scatter ? "ScatterOverwrite reject test outlined"
                             : "ScalarSum reject test outlined",
                  pass_outline_parfor_loops(*m, fn) == 1);
    }
    auto prog = compile_high_module(m, fn, {LiveIn{"p", 1, true, true}});
    for (int tpc : tpcs) {
      std::unique_ptr<ReduceExecutionContext> ctx;
      if (tpc > 1)
        ctx = std::make_unique<ReduceExecutionContext>(
            tpc, ReduceExecutionContext::ParForOnly{});
      StanLirRunner runner(prog);
      const double bad_x = -1.0, good_x = 2.0;
      double g = 0.0;
      std::string err;
      try {
        (void)runner.gradient(ctx.get(), &bad_x, nullptr, &g);
      } catch (const std::exception& e) {
        err = e.what();
      }
      expect_true("competing reject lowest iteration wins: " + err,
                  err.find("fail_at_1") != std::string::npos);
      // Clean follow-up recovery on same StanLirRunner.
      g = 0.0;
      const double lp = runner.gradient(ctx.get(), &good_x, nullptr, &g);
      expect_true("post-reject runner recovery exact",
                  std::fabs(lp - 16.0) <= 1e-12 && std::fabs(g - 8.0) <= 1e-12);
    }
  }
}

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
  check_scratch_inner_loops_and_branches();
  check_auto_thread_budget();
  check_auto_measured_gate();
  check_tiny_loop_stays_serial();
  check_auto_multichain_draws();
  check_blas_chunks_same_policy();
  check_while_after_reject_does_not_hang();
  check_stan_models_threads_bit_exact();
  check_segmented_prologue_and_classes();
  check_segmented_scatter_sum_and_parity();
  check_segmented_refusals();
  check_segmented_deterministic_exceptions(false);
  check_segmented_deterministic_exceptions(true);
  check_segmented_nuts_bit_exact();
  check_segmented_soundness_regressions();
  check_serial_direct_and_comp_scatter();
  check_segmented_over_64_carried();
  check_cran_limit_cores_parfor_cap();
  check_issue_1056_sum_slots();
  return finish("test_parfor_loops");
}
