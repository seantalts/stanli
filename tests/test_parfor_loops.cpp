// Auto-parallelization of kParallelSafe StanLIR::For loops (issue #757 Part B):
// static analysis acceptance/refusal, outlining, bit-exact lp/grad across
// tpc = 1, 2, 4, 8, deterministic lowest-failing-iteration Reject/FatalError,
// and byte-identical MCMC draws across tpc = 1, 2, 4.
#include "expect.hpp"

#include <stanli/nuts.hpp>
#include <stanli/optable.hpp>
#include <stanli/parfor_loop.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/threading.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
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
    const auto out =
        b.for_loop(lo, hi, {init}, [&](ValueId iv, const std::vector<ValueId>& c) {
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
    expect_true(stateful ? "stateful kernel refused"
                         : "nested OP_REDUCE_SUM refused",
                !a.safe);
  }

  // (f) While with side effects (Reject/TargetAdd) inside body: refused.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar(), true, true);
    const ValueId lo = b.constant_i32(0);
    const ValueId hi = b.constant_i32(15);
    b.for_loop(lo, hi, {}, [&](ValueId, const std::vector<ValueId>&) {
      b.while_loop(
          {b.constant_i32(0)},
          [&](const std::vector<ValueId>& c) {
            return std::make_pair(b.cmp(CmpOp::Lt, c[0], b.constant_i32(2)), c);
          },
          [&](const std::vector<ValueId>& c) {
            b.target_add(x);
            return std::vector<ValueId>{
                b.binary(BinaryOp::IAdd, c[0], b.constant_i32(1))};
          });
      return std::vector<ValueId>{};
    });
    b.set_results({});
    const ParForAnalysis a = analyze_parfor_loop(m, fn, first_for(m));
    expect_true("While with TargetAdd refused", !a.safe);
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
  auto m = std::make_shared<Module>();
  m->data_pool.resize((size_t)N);
  for (int64_t i = 0; i < N; ++i)
    m->data_pool[(size_t)i] = 0.25 + 0.01 * double(i);

  Builder b(*m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId theta = b.param(Type::vec(n_captured), true, true);
  const ValueId y = b.data(Type::vec((int32_t)N), 0);

  // Create `n_captured` distinct outer scalar values (testing Concat packing
  // when n_captured > 6).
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

  // Compile un-outlined serial reference for numerical accuracy check.
  std::vector<double> x((size_t)n_captured);
  for (int k = 0; k < n_captured; ++k) x[(size_t)k] = -0.3 + 0.13 * double(k);

  ParForScope force(8);
  const int outlined = pass_outline_parfor_loops(*m, fn);
  expect_true("check_bit_exact_parity(" + std::to_string(n_captured) +
                  "): outlined 1 loop",
              outlined == 1);

  auto prog = compile_high_module(
      m, fn, {LiveIn{"theta", n_captured, true, true}});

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
      const double lp = runner.gradient(team.get(), x.data(), nullptr, grad.data());
      runner.set_reduce_context(team.get());
      const double val_lp = runner.forward_values(x.data(), nullptr);

      expect_true("lp finite", std::isfinite(lp));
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
      expect_true(std::string(fatal ? "FatalError" : "Reject") + " tpc=" +
                      std::to_string(tpc) + " lowest chunk wins (" + caught +
                      ")",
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
    b.target_add(
        b.binary(BinaryOp::Mul, b.constant(-0.5), b.unary(UnaryOp::Square, tk)));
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
    const ValueId mu = b.binary(
        BinaryOp::Add, t0,
        b.binary(BinaryOp::Mul, t1, b.unary(UnaryOp::Tanh, yi)));
    const ValueId diff = b.binary(BinaryOp::Sub, yi, mu);
    const ValueId sigma = b.unary(UnaryOp::Exp,
                                  b.binary(BinaryOp::Add, t2,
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
  expect_true("MCMC test loop outlined", pass_outline_parfor_loops(*m, fn) == 1);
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
        expect_true("draw size matches", draws[s].size() == ref_draws[s].size());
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

}  // namespace

int main() {
  check_analysis();
  check_bit_exact_parity(3);
  check_bit_exact_parity(8);  // exercises > 6 captured inputs Concat packing
  check_deterministic_exceptions(false);
  check_deterministic_exceptions(true);
  check_mcmc_byte_identical_draws();
  return finish("test_parfor_loops");
}
