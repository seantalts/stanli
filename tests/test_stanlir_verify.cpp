#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
// Unit tests for MLIR-style inter-pass IR verification (stanlir_verify) and
// explicit IR contracts (SSA-chained CheckIndex & kRequiresCompensatedAdjoint).
#include <stanli/block_math_special.hpp>
#include <stanli/poison_scratch.hpp>
#include <stanli/stanlir.hpp>
#include "../runtime/src/stanlir_kernel_exec.hpp"
#include "../runtime/src/stanlir_tape_vm.hpp"
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/stanlir_ad.hpp>
#include <stanli/stanlir_cost_model.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_tangent.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__) && !defined(__wasm__)
#include <mach/mach.h>
#endif
#include <utility>
#include <vector>

using namespace stanli::ir;

namespace {

int g_failed = 0;

void expect(bool cond, const std::string& label,
            const std::string& detail = {}) {
  if (!cond) {
    ++g_failed;
    std::fprintf(stderr, "FAIL: %s%s%s\n", label.c_str(),
                 detail.empty() ? "" : " — ", detail.c_str());
  }
}

void expect_valid(const Module& m, IrStage stage, const std::string& label) {
  VerifyError err;
  const bool ok = verify_module(m, stage, &err, label.c_str());
  expect(ok, label + " (expected valid)", err.message);
}

void expect_invalid(const Module& m, IrStage stage, const std::string& label,
                    const std::string& substr) {
  VerifyError err;
  const bool ok = verify_module(m, stage, &err, label.c_str());
  expect(!ok, label + " (expected invalid)");
  if (!ok && !substr.empty()) {
    // Strip the "<label>: " prefix added by verify_module so substr must match
    // the verifier's own diagnostic, not the test label.
    std::string diag = err.message;
    const std::string prefix = label + ": ";
    if (diag.rfind(prefix, 0) == 0) diag.erase(0, prefix.size());
    expect(diag.find(substr) != std::string::npos,
           label + " (expected substring '" + substr + "')",
           "got: " + err.message);
  }
}

// ---------------------------------------------------------------------------
// Structural bounds

void test_structural_bounds() {
  // 1. Out-of-range OpId in region.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    b.target_add(x);
    expect_valid(m, IrStage::High, "bounds: valid baseline");
    m.region(m.functions[fn].body).ops.push_back(OpId{9999});
    expect_invalid(m, IrStage::High, "bounds: bad OpId", "OpId");
  }

  // 2. Out-of-range operand slice.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    b.target_add(x);
    const OpId oi = m.region(m.functions[fn].body).ops[0];
    m.set_op_inputs(oi, static_cast<uint32_t>(m.operands.size()), 1);
    expect_invalid(m, IrStage::High, "bounds: bad operand slice",
                   "operands bounds");
  }

  // 3. Out-of-range region slice.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId c = b.cmp(CmpOp::Gt, b.param(Type::scalar()), b.constant(0.0));
    b.if_else(
        c, [&] { return std::vector<ValueId>{}; },
        [&] { return std::vector<ValueId>{}; });
    const OpId if_oi = m.region(m.functions[fn].body).ops.back();
    m.set_op_region(if_oi, RegionId{9999}, 2);
    expect_invalid(m, IrStage::High, "bounds: bad region slice",
                   "regions bounds");
  }

  // 4. Out-of-range SiteId on CallKernel.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    b.emit(OpKind::CallKernel, static_cast<uint16_t>(KernelCall::Forward), {x},
           {}, 42u);
    expect_invalid(m, IrStage::High, "bounds: bad SiteId", "SiteId");
  }

  // 5. Out-of-range Const pool offset.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId y = b.new_value(Type::vec(4));
    b.emit(OpKind::Const, 0, {}, {y}, 999u);
    expect_invalid(m, IrStage::High, "bounds: bad Const pool", "pool");
  }

  // 6. Out-of-range message index on Reject.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    b.emit(OpKind::Reject, 0, {}, {}, 77u, 0, kEffect | kMayThrow);
    expect_invalid(m, IrStage::High, "bounds: bad message index",
                   "message index");
  }

  // 7. Out-of-range val_to_adj_cell / comp_cell in PostAD.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    b.target_add(b.unary(UnaryOp::Square, x));
    const AdResult ad = build_reverse_ad(m, fn);
    expect_valid(m, IrStage::PostAD, "bounds: valid PostAD");

    Module m1 = m;
    m1.functions[ad.bwd_fn].val_to_adj_cell[0] = 999u;
    expect_invalid(m1, IrStage::PostAD, "bounds: bad val_to_adj_cell",
                   "val_to_adj_cell");

    Module m2 = m;
    m2.functions[ad.bwd_fn].comp_cell.assign(
        m2.functions[ad.bwd_fn].n_adj_cells, 999u);
    expect_invalid(m2, IrStage::PostAD, "bounds: bad comp_cell", "comp_cell");
  }
}

// ---------------------------------------------------------------------------
// Stage legality & op table arity

void test_stage_and_arity() {
  // TapePushF64 forbidden in Stage::High.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    b.emit(OpKind::TapePushF64, 0, {x}, {}, 0, 0, kEffect);
    expect_invalid(m, IrStage::High, "stage: TapePushF64 in High", "illegal");
    expect_valid(m, IrStage::PostAD, "stage: TapePushF64 in PostAD");
  }

  // AdjAccum forbidden in Stage::High.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::Whole), {x, x}, {},
           0, 0, kEffect);
    expect_invalid(m, IrStage::High, "stage: AdjAccum in High", "illegal");
  }

  // CheckIndex with 0 outputs fails arity check (must have min_out=1,
  // max_out=1).
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId idx = b.constant_i32(1);
    b.emit(OpKind::CheckIndex, 0, {idx}, {}, 5u, 0, kEffect | kMayThrow);
    expect_invalid(m, IrStage::High, "arity: CheckIndex n_out=0", "n_out=0");
  }

  // OpKind::Copy legal in High/PostAD, rejected in Core, lowered by
  // lower_to_core.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::vec(3));
    ValueId c = b.copy(x);
    b.target_add(c);
    expect_valid(m, IrStage::High, "stage: Copy in High");
    expect_valid(m, IrStage::PostAD, "stage: Copy in PostAD");
    expect_invalid(m, IrStage::Core, "stage: Copy rejected in Core", "illegal");
    lower_to_core(m);
    expect_valid(m, IrStage::Core, "stage: Copy lowered to Core");
  }

  // OpKind::Reduce and AdjMode::ReduceRule legal in High/PostAD, rejected in
  // Core, lowered by lower_to_core.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::vec(4));
    ValueId y = b.reduce(ReduceOp::LogSumExp, x);
    b.target_add(y);
    expect_valid(m, IrStage::High, "stage: Reduce in High");
    expect_invalid(m, IrStage::Core, "stage: Reduce rejected in Core",
                   "illegal");

    const AdResult ad = build_reverse_ad(m, fn);
    expect_valid(m, IrStage::PostAD, "stage: Reduce + ReduceRule in PostAD");
    expect_invalid(m, IrStage::Core,
                   "stage: Reduce + ReduceRule rejected in Core", "illegal");

    // Verify AdjMode::ReduceRule specifically is rejected in Core even when
    // checking Bwd alone (no OpKind::Reduce in Bwd).
    VerifyError err;
    const bool bwd_ok =
        verify_function(m, FuncId{ad.bwd_fn}, IrStage::Core, &err, "bwd_core");
    expect(!bwd_ok, "stage: ReduceRule in Bwd rejected in Core");
    expect(err.message.find("ReduceRule") != std::string::npos,
           "stage: ReduceRule error mentions ReduceRule",
           "got: " + err.message);

    lower_to_core(m);
    expect_valid(m, IrStage::Core,
                 "stage: Reduce + ReduceRule lowered to Core");
  }
}

// ---------------------------------------------------------------------------
// SSA single-definition & lexical dominance

void test_ssa_dominance() {
  // 1. Use before definition in same region.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId y = b.unary(UnaryOp::Exp, x);
    ValueId z = b.unary(UnaryOp::Log, y);
    b.target_add(z);
    // Swap Exp and Log so Log uses y before Exp defines y.
    auto& ops = m.region(m.functions[fn].body).ops;
    std::swap(ops[0], ops[1]);
    expect_invalid(m, IrStage::High, "ssa: use before def", "dominance");
  }

  // 2. Cross-branch dominance violation (else uses then's local value).
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId c = b.cmp(CmpOp::Gt, x, b.constant(0.0));
    ValueId then_local;
    b.if_else(
        c,
        [&] {
          then_local = b.unary(UnaryOp::Exp, x);
          return std::vector<ValueId>{then_local};
        },
        [&] { return std::vector<ValueId>{then_local}; });
    expect_invalid(m, IrStage::High, "ssa: cross-branch use", "dominance");
  }

  // 3. Inner-region local escaping to parent region.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId c = b.cmp(CmpOp::Gt, x, b.constant(0.0));
    ValueId inner_val;
    b.if_else(
        c,
        [&] {
          inner_val = b.unary(UnaryOp::Exp, x);
          return std::vector<ValueId>{};
        },
        [&] { return std::vector<ValueId>{}; });
    b.target_add(inner_val);
    expect_invalid(m, IrStage::High, "ssa: inner region escape", "dominance");
  }

  // 4. Duplicate SSA definition.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId y = b.unary(UnaryOp::Exp, x);
    b.emit(OpKind::Unary, static_cast<uint16_t>(UnaryOp::Log), {x}, {y});
    expect_invalid(m, IrStage::High, "ssa: duplicate def", "more than once");
  }
}

// ---------------------------------------------------------------------------
// Literal legality

void test_literal_legality() {
  // I32 Const > INT32_MAX.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    const uint32_t at = static_cast<uint32_t>(m.pool.size());
    m.pool.push_back(1e12);
    ValueId v = b.new_value(Type::scalar(Elem::I32));
    b.emit(OpKind::Const, 0, {}, {v}, at);
    expect_invalid(m, IrStage::High, "literal: I32 overflow", "int32");
  }

  // I32 Const non-integer.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    const uint32_t at = static_cast<uint32_t>(m.pool.size());
    m.pool.push_back(2.5);
    ValueId v = b.new_value(Type::scalar(Elem::I32));
    b.emit(OpKind::Const, 0, {}, {v}, at);
    expect_invalid(m, IrStage::High, "literal: I32 fractional", "int32");
  }

  // I1 Const not 0.0 or 1.0.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    const uint32_t at = static_cast<uint32_t>(m.pool.size());
    m.pool.push_back(2.0);
    ValueId v = b.new_value(Type::scalar(Elem::I1));
    b.emit(OpKind::Const, 0, {}, {v}, at);
    expect_invalid(m, IrStage::High, "literal: I1 invalid value", "0.0 or 1.0");
  }
}

// ---------------------------------------------------------------------------
// Region / Yield well-formedness

void test_yield_wellformedness() {
  // Missing Yield in If branch.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId c = b.cmp(CmpOp::Gt, x, b.constant(0.0));
    b.if_else(
        c, [&] { return std::vector<ValueId>{x}; },
        [&] { return std::vector<ValueId>{x}; });
    const Op if_op = m.op(m.region(m.functions[fn].body).ops.back());
    m.region(if_op.region_id(0)).ops.pop_back();
    expect_invalid(m, IrStage::High, "yield: missing in If", "Yield");
  }

  // Yield arity mismatch.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId c = b.cmp(CmpOp::Gt, x, b.constant(0.0));
    b.if_else(
        c, [&] { return std::vector<ValueId>{x}; },
        [&] { return std::vector<ValueId>{x}; });
    const Op if_op = m.op(m.region(m.functions[fn].body).ops.back());
    const OpId y_oi = m.region(if_op.region_id(0)).ops.back();
    m.set_op_inputs(y_oi, m.op(y_oi).first_in, 0);
    expect_invalid(m, IrStage::High, "yield: arity mismatch", "Yield arity");
  }

  // Yield type mismatch.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId c = b.cmp(CmpOp::Gt, x, b.constant(0.0));
    ValueId k = b.constant_i32(1);
    b.if_else(
        c, [&] { return std::vector<ValueId>{x}; },
        [&] { return std::vector<ValueId>{k}; });
    expect_invalid(m, IrStage::High, "yield: type mismatch", "type mismatch");
  }
}

// ---------------------------------------------------------------------------
// PostAD invariants: MultiSweep TapePop* & kCompensated

void test_postad_invariants() {
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  ValueId x = b.param(Type::scalar());
  ValueId lo = b.constant_i32(1);
  ValueId hi = b.constant_i32(10);
  b.for_loop(lo, hi, {}, [&](ValueId, const std::vector<ValueId>&) {
    b.target_add(b.unary(UnaryOp::Log, b.unary(UnaryOp::Exp, x)));
    return std::vector<ValueId>{};
  });
  AdOptions opt;
  opt.multi_sweep = true;
  const AdResult ad = build_reverse_ad(m, fn, opt);
  expect_valid(m, IrStage::PostAD, "postad: valid multi_sweep");

  // Inject TapePopF64 into multi_sweep Bwd.
  {
    Module bad = m;
    ValueId tmp = ValueId{static_cast<uint32_t>(bad.types.size())};
    bad.types.push_back(Type::scalar());
    Op pop;
    pop.kind = OpKind::TapePopF64;
    pop.first_out = static_cast<uint32_t>(bad.operands.size());
    pop.n_out = 1;
    bad.operands.push_back(tmp);
    const OpId pop_id = bad.add_op(pop);
    bad.region(bad.functions[ad.bwd_fn].body)
        .ops.insert(bad.region(bad.functions[ad.bwd_fn].body).ops.begin(),
                    pop_id);
    expect_invalid(bad, IrStage::PostAD, "postad: MultiSweep TapePopF64",
                   "multi_sweep");
  }

  // Stamp kCompensated on an AdjAccum whose target has no comp_cell.
  {
    Module bad = m;
    bad.functions[ad.bwd_fn].comp_cell.clear();
    bool stamped = false;
    auto stamp = [&](auto&& self, RegionId r) -> void {
      for (OpId oi : bad.region(r).ops) {
        const Op op = bad.op(oi);
        if (!stamped && op.kind == OpKind::AdjAccum) {
          bad.or_op_flags(oi, kCompensated);
          stamped = true;
        }
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };
    stamp(stamp, bad.functions[ad.bwd_fn].body);
    expect(stamped, "postad: found AdjAccum to stamp");
    expect_invalid(bad, IrStage::PostAD, "postad: kCompensated missing comp",
                   "comp_cell");
  }
}

// ---------------------------------------------------------------------------
// Explicit IR Contract 2B: SSA-chained CheckIndex blocks hoisting Extract above
// CheckIndex

void test_ssa_chained_check_index_blocks_licm() {
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  ValueId theta = b.param(Type::vec(5));
  // Runtime index not statically provable in [1, 5], after a barrier inside
  // the loop so CheckIndex cannot be hoisted.
  ValueId idx_f = b.param(Type::scalar(), false, false);
  ValueId idx = b.cast(CastOp::ToI32, idx_f);
  ValueId lo = b.constant_i32(1);
  ValueId hi = b.constant_i32(4);
  b.for_loop(lo, hi, {}, [&](ValueId i, const std::vector<ValueId>&) {
    // Barrier op (Print) so CheckIndex cannot hoist out of the loop.
    b.print("barrier", {i});
    ValueId checked = b.check_index(idx, 5, "vector[uni] indexing");
    ValueId zero_based = b.binary(BinaryOp::ISub, checked, b.constant_i32(1));
    ValueId elem = b.extract(theta, {zero_based});
    b.target_add(elem);
    return std::vector<ValueId>{};
  });

  expect_valid(m, IrStage::High, "check_index_licm: initial IR valid");

  PassOptions opt;
  run_stanlir_passes(m, fn, opt);
  expect_valid(m, IrStage::High, "check_index_licm: post-passes IR valid");

  // Verify Extract is STILL inside the For loop (not hoisted above CheckIndex).
  const Region& top = m.region(m.functions[fn].body);
  bool extract_at_top = false;
  OpId for_oi;
  for (OpId oi : top.ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Extract) extract_at_top = true;
    if (op.kind == OpKind::For) for_oi = oi;
  }
  expect(!extract_at_top,
         "check_index_licm: Extract not hoisted above CheckIndex");
  expect(for_oi.valid(), "check_index_licm: For loop still present");

  // Manually move ISub + Extract above the For loop: verifier MUST catch the
  // broken SSA dominance immediately!
  if (for_oi.valid()) {
    Module bad = m;
    const RegionId body = bad.op(for_oi).region_id(0);
    auto& bops = bad.region(body).ops;
    auto& tops = bad.region(bad.functions[fn].body).ops;
    OpId moved_extract;
    for (auto it = bops.begin(); it != bops.end(); ++it) {
      if (bad.op(*it).kind == OpKind::Extract) {
        moved_extract = *it;
        bops.erase(it);
        break;
      }
    }
    expect(moved_extract.valid(), "check_index_licm: found Extract in body");
    if (moved_extract.valid()) {
      auto for_it = std::find(tops.begin(), tops.end(), for_oi);
      tops.insert(for_it, moved_extract);
      expect_invalid(bad, IrStage::High,
                     "check_index_licm: manual hoist breaks SSA dominance",
                     "dominance");
    }
  }
}

// ---------------------------------------------------------------------------
// Explicit IR Contract 2C: LICM kRequiresCompensatedAdjoint ↔ ReverseAd::fold

void test_fold_compensation_contract() {
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  ValueId theta = b.param(Type::scalar());
  ValueId lo = b.constant_i32(1);
  ValueId hi = b.constant_i32(300);  // >= kFoldMinTerms (256)
  b.for_loop(lo, hi, {}, [&](ValueId i, const std::vector<ValueId>&) {
    ValueId inv_val = b.unary(UnaryOp::Exp, theta);
    ValueId fi = b.cast(CastOp::ToF64, i);
    b.target_add(b.binary(BinaryOp::Mul, inv_val, fi));
    return std::vector<ValueId>{};
  });

  PassOptions opt;
  opt.vectorize_for_interp = false;
  run_stanlir_passes(m, fn, opt);
  expect_valid(m, IrStage::High, "fold_contract: post-passes High valid");

  // Confirm LICM hoisted Exp(theta) out of the loop and stamped
  // kRequiresCompensatedAdjoint.
  bool found_flagged = false;
  for (OpId oi : m.region(m.functions[fn].body).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Unary &&
        static_cast<UnaryOp>(op.sub) == UnaryOp::Exp &&
        (op.flags & kRequiresCompensatedAdjoint) != 0) {
      found_flagged = true;
    }
  }
  expect(found_flagged,
         "fold_contract: LICM stamped kRequiresCompensatedAdjoint on hoisted "
         "Exp");

  // Run ReverseAD and confirm PostAD verification passes.
  const AdResult ad = build_reverse_ad(m, fn);
  expect_valid(m, IrStage::PostAD, "fold_contract: PostAD valid");

  // Now strip kCompensated from all AdjAccum ops in Bwd: verify_module MUST
  // catch the violated kRequiresCompensatedAdjoint contract!
  Module broken = m;
  auto strip = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : broken.region(r).ops) {
      const Op op = broken.op(oi);
      if (op.kind == OpKind::AdjAccum) broken.clear_op_flags(oi, kCompensated);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
    }
  };
  strip(strip, broken.functions[ad.bwd_fn].body);
  expect_invalid(broken, IrStage::PostAD,
                 "fold_contract: uncompensated Bwd loop update caught",
                 "kRequiresCompensatedAdjoint");
}

// ---------------------------------------------------------------------------
// AD Reciprocal CSE & Safe Inv/Div Pullbacks (stanli-hqn.19)

struct BwdDivCounts {
  int inv = 0;
  int div = 0;
  int unary_rule_inv = 0;
  int unary_rule_log = 0;
  int binary_rule_div = 0;
  int binary_rule_div_replay = 0;
};

BwdDivCounts count_div_ops(const Module& m, RegionId r) {
  BwdDivCounts c;
  auto walk = [&](auto&& self, RegionId reg) -> void {
    for (OpId oi : m.region(reg).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Unary &&
          static_cast<UnaryOp>(op.sub) == UnaryOp::Inv)
        ++c.inv;
      if (op.kind == OpKind::Binary &&
          static_cast<BinaryOp>(op.sub) == BinaryOp::Div)
        ++c.div;
      if (op.kind == OpKind::AdjAccum) {
        const AdjMode mode = static_cast<AdjMode>(op.sub);
        if (mode == AdjMode::UnaryRule) {
          const UnaryOp uop = static_cast<UnaryOp>(op.aux & 0xFFFFu);
          if (uop == UnaryOp::Inv) ++c.unary_rule_inv;
          if (uop == UnaryOp::Log) ++c.unary_rule_log;
        } else if (mode == AdjMode::BinaryRule) {
          const BinaryOp bop = static_cast<BinaryOp>(op.aux & 0xFFFFu);
          if (bop == BinaryOp::Div) {
            ++c.binary_rule_div;
            if (op.law == stanli::kDivReplayGrouping)
              ++c.binary_rule_div_replay;
          }
        }
      }
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
    }
  };
  walk(walk, r);
  return c;
}

void test_ad_reciprocal_cse() {
  // 1. Cross-forward/reverse CSE: log(y) before inv(y) in the same region
  // (inv_gamma pattern) must emit 0 divisions in Bwd and 1 forward Inv.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId y = b.param(Type::scalar());
    ValueId alpha = b.param(Type::scalar());
    ValueId beta = b.param(Type::scalar());
    // log(y) precedes inv(y) in straight-line code!
    ValueId ly = b.unary(UnaryOp::Log, y);
    ValueId t1 = b.binary(BinaryOp::Mul, b.unary(UnaryOp::Neg, alpha), ly);
    ValueId iy = b.unary(UnaryOp::Inv, y);
    ValueId t2 = b.binary(BinaryOp::Mul, b.unary(UnaryOp::Neg, beta), iy);
    b.target_add(b.binary(BinaryOp::Add, t1, t2));

    const AdResult ad = build_reverse_ad(m, fn);
    expect_valid(m, IrStage::PostAD, "recip_cse: inv+log PostAD valid");

    const BwdDivCounts fwd_c = count_div_ops(m, m.functions[ad.fwd_fn].body);
    const BwdDivCounts bwd_c = count_div_ops(m, m.functions[ad.bwd_fn].body);
    expect(fwd_c.inv == 1 && fwd_c.div == 0,
           "recip_cse: inv+log Fwd has 1 Inv, 0 Div");
    expect(bwd_c.inv == 0 && bwd_c.div == 0 && bwd_c.unary_rule_inv == 0 &&
               bwd_c.unary_rule_log == 0,
           "recip_cse: inv+log Bwd has 0 divisions");

    InterpRunner run(m, ad);
    const double p[3] = {1.5, 2.0, 3.0};
    double g[3] = {};
    const double lp = run.forward(p);
    run.backward(g);
    const double want_lp = -2.0 * std::log(1.5) - 3.0 / 1.5;
    const double want_dy = -2.0 / 1.5 + 3.0 / (1.5 * 1.5);
    expect(std::fabs(lp - want_lp) < 1e-14, "recip_cse: inv+log lp");
    expect(std::fabs(g[0] - want_dy) < 1e-14, "recip_cse: inv+log dy");
    expect(std::fabs(g[1] - (-std::log(1.5))) < 1e-14,
           "recip_cse: inv+log dalpha");
    expect(std::fabs(g[2] - (-1.0 / 1.5)) < 1e-14, "recip_cse: inv+log dbeta");

    // Subnormal y = 1e-308: factoring (beta * inv_y - alpha) * inv_y must give
    // +inf, not (+inf) + (-inf) = NaN.
    const double psub[3] = {1e-308, 2.65, 1.65};
    double gsub[3] = {};
    run.forward(psub);
    run.backward(gsub);
    expect(std::isinf(gsub[0]) && gsub[0] > 0.0,
           "recip_cse: inv+log subnormal y gives +inf (not NaN)");
  }

  // 2. Bwd division factoring without unsafe Inv synthesis: a / b + log(b) for
  // a non-param intermediate b must NOT synthesize an unguarded Inv(b) (which
  // would turn 0 / 1e-309 into 0 * inf = NaN), and must factor scalar
  // contributions to b into one division.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId a = b.param(Type::scalar());
    ValueId x = b.param(Type::scalar());
    ValueId bv = b.unary(UnaryOp::Exp, x);
    ValueId q = b.binary(BinaryOp::Div, a, bv);
    ValueId lb = b.unary(UnaryOp::Log, bv);
    b.target_add(b.binary(BinaryOp::Add, q, lb));

    const AdResult ad = build_reverse_ad(m, fn);
    expect_valid(m, IrStage::PostAD, "recip_cse: div+log PostAD valid");

    const BwdDivCounts bwd_c = count_div_ops(m, m.functions[ad.bwd_fn].body);
    expect(bwd_c.inv == 0,
           "recip_cse: div+log Bwd synthesizes 0 unguarded Inv");
    expect(bwd_c.div == 2 && bwd_c.unary_rule_log == 0 &&
               bwd_c.binary_rule_div == 0,
           "recip_cse: div+log Bwd uses 2 safe Divs (da and factored db)");

    InterpRunner run(m, ad);
    const double p[2] = {2.5, 0.7};
    double g[2] = {};
    run.forward(p);
    run.backward(g);
    const double eb = std::exp(0.7);
    expect(std::fabs(g[0] - 1.0 / eb) < 1e-14, "recip_cse: div+log da");
    expect(std::fabs(g[1] - (-2.5 / eb + 1.0)) < 1e-14,
           "recip_cse: div+log dx");
  }
  // 2b. Zero-seed log pullback at subnormal y = 1e-309: (alpha - 1) * log(y)
  // with alpha = 1 must produce 0 / y = 0.0, not 0 * inv(y) = NaN.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId y = b.param(Type::scalar());
    ValueId zero = b.constant(0.0);
    ValueId ly = b.unary(UnaryOp::Log, y);
    ValueId t1 = b.binary(BinaryOp::Mul, zero, ly);
    ValueId t2 = b.binary(BinaryOp::Mul, b.constant(-2.0), y);
    b.target_add(b.binary(BinaryOp::Add, t1, t2));

    const AdResult ad = build_reverse_ad(m, fn);
    expect_valid(m, IrStage::PostAD, "recip_cse: zero*log PostAD valid");
    const BwdDivCounts bwd_c = count_div_ops(m, m.functions[ad.bwd_fn].body);
    expect(bwd_c.inv == 0, "recip_cse: zero*log Bwd has 0 Inv");

    InterpRunner run(m, ad);
    const double p[1] = {1e-309};
    double g[1] = {};
    run.forward(p);
    run.backward(g);
    expect(std::isfinite(g[0]) && std::fabs(g[0] - (-2.0)) < 1e-14,
           "recip_cse: zero*log at y=1e-309 gives -2.0 (not NaN)");
  }

  // 3. Control-flow scoping: reciprocal in an If branch must NOT escape, and
  // loop-body inv(x)+log(x) must save the reciprocal on tape cleanly.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId c = b.cmp(CmpOp::Gt, x, b.constant(0.5));
    auto res = b.if_else(
        c, [&] { return std::vector<ValueId>{b.unary(UnaryOp::Inv, x)}; },
        [&] { return std::vector<ValueId>{b.unary(UnaryOp::Square, x)}; });
    ValueId lx = b.unary(UnaryOp::Log, x);
    b.target_add(b.binary(BinaryOp::Add, res[0], lx));
    ValueId lo = b.constant_i32(1);
    ValueId hi = b.constant_i32(3);
    b.for_loop(lo, hi, {}, [&](ValueId i, const std::vector<ValueId>&) {
      ValueId fi = b.cast(CastOp::ToF64, i);
      ValueId v = b.binary(BinaryOp::Add, x, fi);
      ValueId lv = b.unary(UnaryOp::Log, v);
      ValueId iv = b.unary(UnaryOp::Inv, v);
      b.target_add(b.binary(BinaryOp::Add, lv, iv));
      return std::vector<ValueId>{};
    });

    const AdResult ad = build_reverse_ad(m, fn);
    expect_valid(m, IrStage::PostAD, "recip_cse: if+for PostAD valid");

    InterpRunner run(m, ad);
    for (double xv : {0.25, 1.5}) {
      double g = 0.0;
      run.forward(&xv);
      run.backward(&g);
      double want = (xv > 0.5 ? -1.0 / (xv * xv) : 2.0 * xv) + 1.0 / xv;
      for (int i = 1; i <= 3; ++i) {
        const double v = xv + i;
        want += 1.0 / v - 1.0 / (v * v);
      }
      expect(std::fabs(g - want) < 1e-13 * std::max(1.0, std::fabs(want)),
             "recip_cse: if+for grad at x=" + std::to_string(xv));
    }
  }

  // 4. FunctionRole::Callback preserves kDivReplayGrouping and OP_INV table
  // pullback verbatim.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    ValueId a = b.param(Type::scalar());
    ValueId bv = b.param(Type::scalar());
    ValueId q = b.binary(BinaryOp::Div, a, bv);
    ValueId iv = b.unary(UnaryOp::Inv, bv);
    b.set_results({b.binary(BinaryOp::Add, q, iv)});

    const AdResult ad = build_reverse_ad(m, fn);
    expect_valid(m, IrStage::PostAD, "recip_cse: Callback PostAD valid");

    const BwdDivCounts bwd_c = count_div_ops(m, m.functions[ad.bwd_fn].body);
    expect(bwd_c.binary_rule_div_replay == 1,
           "recip_cse: Callback keeps kDivReplayGrouping");
    expect(bwd_c.unary_rule_inv == 1,
           "recip_cse: Callback keeps UnaryRule(Inv)");
  }

  // 5. Extreme magnitudes: x = 1e200 with seed = 1e300 (Inv) and b = 1e200
  // (Div) stay finite and accurate without x*x or b*b overflow.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId y = b.unary(UnaryOp::Inv, x);
    b.target_add(b.binary(BinaryOp::Mul, b.constant(1e300), y));

    const AdResult ad = build_reverse_ad(m, fn);
    expect_valid(m, IrStage::PostAD, "recip_cse: extreme Inv PostAD valid");

    InterpRunner run(m, ad);
    const double xv = 1e200;
    double g = 0.0;
    run.forward(&xv);
    run.backward(&g);
    expect(std::isfinite(g) && std::fabs(g - (-1e-100)) <= 1e-114,
           "recip_cse: extreme Inv finite & accurate");
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId a = b.param(Type::scalar());
    ValueId bv = b.param(Type::scalar());
    ValueId q = b.binary(BinaryOp::Div, a, bv);
    b.target_add(b.binary(BinaryOp::Mul, b.constant(1e200), q));

    const AdResult ad = build_reverse_ad(m, fn);
    expect_valid(m, IrStage::PostAD, "recip_cse: extreme Div PostAD valid");

    InterpRunner run(m, ad);
    const double p[2] = {1e200, 1e200};
    double g[2] = {};
    run.forward(p);
    run.backward(g);
    expect(std::isfinite(g[0]) && std::fabs(g[0] - 1.0) <= 1e-14,
           "recip_cse: extreme Div da finite & accurate");
    expect(std::isfinite(g[1]) && std::fabs(g[1] - (-1.0)) <= 1e-14,
           "recip_cse: extreme Div db finite & accurate");
  }

  // 6. Vector / broadcast / empty-vector shapes pass verify_module & match.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId a = b.param(Type::vec(4));
    ValueId s = b.param(Type::scalar());
    ValueId q = b.binary(BinaryOp::Div, a, s);
    ValueId e = b.param(Type::vec(0));
    ValueId eq = b.binary(BinaryOp::Div, e, s);
    b.target_add(b.binary(BinaryOp::Add, b.reduce(ReduceOp::Sum, q),
                          b.reduce(ReduceOp::Sum, eq)));

    const AdResult ad = build_reverse_ad(m, fn);
    expect_valid(m, IrStage::PostAD, "recip_cse: vec/empty Div PostAD valid");
    lower_to_core(m);
    expect_valid(m, IrStage::Core, "recip_cse: vec/empty Div Core valid");

    InterpRunner run(m, ad);
    const double p[5] = {1.0, 2.0, 3.0, 4.0, 2.5};
    double g[5] = {};
    run.forward(p);
    run.backward(g);
    for (int i = 0; i < 4; ++i)
      expect(std::fabs(g[i] - 1.0 / 2.5) < 1e-14, "recip_cse: vec Div da");
    expect(std::fabs(g[4] - (-10.0 / (2.5 * 2.5))) < 1e-13,
           "recip_cse: vec Div ds");
  }
}

void test_joint_fwdbwd_verify() {
  // 1. Joint FwdBwd passes PostAD + Core verification and matches split
  //    Fwd+Bwd bit-for-bit in both the interpreter and the JIT.
  auto make_model = []() {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId y = b.param(Type::scalar());
    ValueId d = b.data(Type::vec(4), 0);
    m.data_pool = {1.25, -0.5, 2.0, 0.75};
    ValueId one_plus_x = b.binary(BinaryOp::Add, b.constant(1.0), x);
    ValueId lp_cond = b.cmp(CmpOp::Gt, x, b.constant(0.0));
    auto br = b.if_else(
        lp_cond,
        [&]() {
          ValueId s = b.unary(UnaryOp::Log1p, x);
          return std::vector<ValueId>{b.binary(BinaryOp::Mul, s, y)};
        },
        [&]() {
          ValueId s = b.unary(UnaryOp::Square, y);
          return std::vector<ValueId>{b.binary(BinaryOp::Add, s, one_plus_x)};
        });
    b.target_add(br[0]);
    b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
               [&](ValueId i, const std::vector<ValueId>&) {
                 ValueId di = b.extract(d, {i});
                 ValueId t =
                     b.binary(BinaryOp::Div, b.binary(BinaryOp::Mul, di, x), y);
                 b.target_add(t);
                 return std::vector<ValueId>{};
               });
    return std::make_pair(std::move(m), fn);
  };

  auto [m_split, fn_split] = make_model();
  const AdResult ad_split = build_reverse_ad(m_split, fn_split);
  lower_to_core(m_split);

  auto [m_joint, fn_joint] = make_model();
  AdOptions opt;
  opt.joint = true;
  const AdResult ad_joint = build_reverse_ad(m_joint, fn_joint, opt);
  expect(ad_joint.fwdbwd_fn != kNone && ad_joint.fwd_fn == kNone &&
             ad_joint.bwd_fn == kNone,
         "joint FwdBwd populates fwdbwd_fn only");
  expect(m_joint.functions[ad_joint.fwdbwd_fn].role == FunctionRole::FwdBwd,
         "joint function has FunctionRole::FwdBwd");
  expect_valid(m_joint, IrStage::PostAD, "joint FwdBwd PostAD valid");
  lower_to_core(m_joint);
  expect_valid(m_joint, IrStage::Core, "joint FwdBwd Core valid");

  InterpRunner r_split(m_split, ad_split, fn_split);
  InterpRunner r_joint(m_joint, ad_joint, fn_joint);

  const double pts[][2] = {{0.6, 2.5}, {-0.3, 1.75}, {2.0, -1.25}};
  for (const auto& p : pts) {
    double gs[2] = {}, gj[2] = {};
    const double lps = r_split.forward(p);
    r_split.backward(gs);
    const double lpj = r_joint.gradient(p, 1.0, gj);
    expect(std::memcmp(&lps, &lpj, sizeof(double)) == 0,
           "joint FwdBwd interp lp bit-identical to split");
    expect(std::memcmp(gs, gj, sizeof(gs)) == 0,
           "joint FwdBwd interp grad bit-identical to split");
  }

  if (jit_available()) {
    JitPolicy pol;
    pol.mode = JitMode::Force;
    JitEntries e;
    e.fwd = ad_joint.fwdbwd_fn;
    auto code = JitRunner::compile(m_joint, e, pol, "test_joint_fwdbwd");
    expect(code && code->compiled(), "joint FwdBwd JIT compiles");
    InterpRunner r_jit(m_joint, ad_joint, fn_joint);
    r_jit.set_jit(code);
    for (const auto& p : pts) {
      double gs[2] = {}, gj[2] = {};
      const double lps = r_split.forward(p);
      r_split.backward(gs);
      const double lpj = r_jit.gradient(p, 1.0, gj);
      expect(std::memcmp(&lps, &lpj, sizeof(double)) == 0,
             "joint FwdBwd JIT lp bit-identical to split");
      expect(std::memcmp(gs, gj, sizeof(gs)) == 0,
             "joint FwdBwd JIT grad bit-identical to split");
    }
  }

  // 2. Verifier rejects out-of-scope loop-body value read in FwdBwd.
  {
    Module bad = m_joint;
    const Function& fb = bad.functions[ad_joint.fwdbwd_fn];
    // Find a value defined inside a For body (not a cell operand) and add a
    // top-level Unary op reading it after the loop.
    ValueId loop_val;
    for (OpId oi : bad.region(fb.body).ops) {
      const Op op = bad.op(oi);
      if (op.kind == OpKind::For && !(op.law & kForReverse)) {
        const Region& r = bad.region(op, 0);
        if (!r.args.empty()) {
          loop_val = r.args[0];
          break;
        }
      }
    }
    expect(loop_val.valid(), "found forward For loop value");
    Builder b(bad);
    b.set_region(fb.body);
    b.unary(UnaryOp::Neg, loop_val);
    expect_invalid(bad, IrStage::Core,
                   "FwdBwd out-of-scope loop value rejected",
                   "SSA dominance violation in FwdBwd");
  }

  // 3. Verifier checks kRequiresCompensatedAdjoint contract on FwdBwd too.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId y = b.unary(UnaryOp::Exp, x);
    // Stamp kRequiresCompensatedAdjoint on y's defining op.
    const OpId y_op = m.region(m.functions[fn].body).ops.back();
    m.or_op_flags(y_op, kRequiresCompensatedAdjoint);
    b.for_loop(b.constant_i32(1), b.constant_i32(4), {},
               [&](ValueId, const std::vector<ValueId>&) {
                 b.target_add(y);
                 return std::vector<ValueId>{};
               });
    AdOptions jopt;
    jopt.joint = true;
    const AdResult ad = build_reverse_ad(m, fn, jopt);
    expect_valid(m, IrStage::PostAD, "FwdBwd compensated contract valid");

    // Strip kCompensated inside FwdBwd; verifier must catch it.
    Module broken = m;
    auto strip = [&](auto&& self, RegionId r) -> void {
      for (OpId oi : broken.region(r).ops) {
        const Op op = broken.op(oi);
        if (op.kind == OpKind::AdjAccum)
          broken.clear_op_flags(oi, kCompensated);
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };
    strip(strip, broken.functions[ad.fwdbwd_fn].body);
    expect_invalid(broken, IrStage::PostAD,
                   "FwdBwd missing kCompensated rejected",
                   "kRequiresCompensatedAdjoint violation");
  }

  // 4. Fused For loop containing an If branch passes PostAD & Core verification
  //    (matching reverse If reads forward-branch values inside the same loop),
  //    while leaking a forward-branch value out of the For loop is rejected.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {},
        [&](ValueId i, const std::vector<ValueId>&) {
          ValueId c =
              b.cmp(CmpOp::Gt, b.cast(CastOp::ToF64, i), b.constant(1.0));
          auto r = b.if_else(
              c, [&] { return std::vector<ValueId>{b.unary(UnaryOp::Exp, x)}; },
              [&] {
                return std::vector<ValueId>{b.unary(UnaryOp::Square, x)};
              });
          b.target_add(r[0]);
          return std::vector<ValueId>{};
        });
    AdOptions jopt;
    jopt.joint = true;
    const AdResult ad = build_reverse_ad(m, fn, jopt);
    expect_valid(m, IrStage::PostAD, "fused For with If PostAD valid");
    lower_to_core(m);
    expect_valid(m, IrStage::Core, "fused For with If Core valid");

    // Leaking a value defined inside an If branch inside the fused For out to
    // the top-level body must still be rejected by branch_in_scope scoping.
    Module bad = m;
    const Function& fb = bad.functions[ad.fwdbwd_fn];
    ValueId inner_br_val;
    for (OpId oi : bad.region(fb.body).ops) {
      const Op op = bad.op(oi);
      if (op.kind == OpKind::For) {
        for (OpId sub : bad.region(op, 0).ops) {
          const Op sop = bad.op(sub);
          if (sop.kind == OpKind::If) {
            for (OpId bi : bad.region(sop, 0).ops) {
              if (bad.op(bi).n_out > 0) {
                inner_br_val = bad.out(bad.op(bi), 0);
                break;
              }
            }
            if (inner_br_val.valid()) break;
          }
        }
      }
      if (inner_br_val.valid()) break;
    }
    expect(inner_br_val.valid(),
           "found inner If branch value inside fused For");
    Builder bb(bad);
    bb.set_region(fb.body);
    bb.unary(UnaryOp::Neg, inner_br_val);
    expect_invalid(bad, IrStage::Core,
                   "FwdBwd leaked If-in-For branch value rejected",
                   "SSA dominance violation in FwdBwd");
  }
}

void test_inplace_kernel_adj_aliasing_verify() {
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  ValueId a = b.param(Type::vec(4));
  ValueId bv = b.param(Type::vec(4));
  ValueId c = b.data(Type::vec(4), 0);
  m.data_pool = {1.0, 2.0, 3.0, 4.0};
  KernelSite add_s, sub_s;
  expect(bind_kernel_site(stanli::OP_ADD, 0, {4, 4}, 4, {}, nullptr, &add_s),
         "bind OP_ADD");
  expect(bind_kernel_site(stanli::OP_SUB, 0, {4, 4}, 4, {}, nullptr, &sub_s),
         "bind OP_SUB");
  const uint32_t add_id = b.add_site(std::move(add_s));
  const uint32_t sub_id = b.add_site(std::move(sub_s));
  ValueId t = b.call_kernel(add_id, {a, c}, {Type::vec(4)})[0];
  ValueId y = b.call_kernel(sub_id, {t, bv}, {Type::vec(4)})[0];
  b.target_add(b.reduce(ReduceOp::Sum, y));

  AdOptions jopt;
  jopt.joint = true;
  const AdResult ad = build_reverse_ad(m, fn, jopt);
  expect_valid(m, IrStage::PostAD, "inplace OP_SUB FwdBwd PostAD valid");
  lower_to_core(m);
  expect_valid(m, IrStage::Core, "inplace OP_SUB FwdBwd Core valid");

  // Re-enabling bit 0 of adjoint_mask on the aliased backward OP_SUB site must
  // be caught by the verifier (writable input aliasing output adjoint cell).
  Module bad = m;
  bool found = false;
  for (OpId oi : bad.region(bad.functions[ad.fwdbwd_fn].body).ops) {
    const Op op = bad.op(oi);
    if (op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub) &&
        bad.sites[op.aux].opcode == stanli::OP_SUB) {
      bad.sites[op.aux].adjoint_mask |= 1u;
      found = true;
      break;
    }
  }
  expect(found, "found aliased backward OP_SUB site");
  expect_invalid(bad, IrStage::Core,
                 "backward CallKernel writable input aliasing output rejected",
                 "writable input aliases output adjoint cell");
}

void test_adj_overwrite_and_definite_init_verify() {
  Module m;
  Builder b(m);
  uint32_t fn = b.begin_function(FunctionRole::LogProb);
  ValueId x = b.param(Type::vec(4));
  KernelSite exp_s, sq_s;
  expect(bind_kernel_site(stanli::OP_EXPV, 0, {4}, 4, {}, nullptr, &exp_s),
         "bind OP_EXPV");
  expect(bind_kernel_site(stanli::OP_SQUARE, 0, {4}, 4, {}, nullptr, &sq_s),
         "bind OP_SQUARE");
  exp_s.adjoint_mask = 1u;
  sq_s.adjoint_mask = 1u;
  const uint32_t exp_id = b.add_site(std::move(exp_s));
  const uint32_t sq_id = b.add_site(std::move(sq_s));
  ValueId e = b.call_kernel(exp_id, {x}, {Type::vec(4)})[0];
  ValueId s = b.call_kernel(sq_id, {e}, {Type::vec(4)})[0];
  b.target_add(b.reduce(ReduceOp::Sum, s));

  AdOptions jopt;
  jopt.joint = true;
  const AdResult ad = build_reverse_ad(m, fn, jopt);
  expect_valid(m, IrStage::PostAD, "deferred adj zero PostAD valid");
  lower_to_core(m);
  expect_valid(m, IrStage::Core, "deferred adj zero Core valid");

  // 1. Removing kAdjOverwrite on a write-once cell >= prefix must fail
  //    definite-init verification (accumulating into uninitialized cell).
  {
    Module bad = m;
    bool cleared = false;
    for (OpId oi : bad.region(bad.functions[ad.fwdbwd_fn].body).ops) {
      Op op = bad.op(oi);
      if ((op.flags & kAdjOverwrite) != 0) {
        op.flags = (uint8_t)(op.flags & ~kAdjOverwrite);
        bad.replace_op(oi, op);
        cleared = true;
        break;
      }
    }
    expect(cleared, "cleared kAdjOverwrite on write-once op");
    expect_invalid(bad, IrStage::Core,
                   "uninitialized adjoint write without kAdjOverwrite rejected",
                   "accumulates into uninitialized adjoint cell");
  }

  // 2. Combining kAdjOverwrite with kCompensated must be rejected.
  {
    Module bad = m;
    bool marked = false;
    for (OpId oi : bad.region(bad.functions[ad.fwdbwd_fn].body).ops) {
      Op op = bad.op(oi);
      if (op.kind == OpKind::AdjAccum && (op.flags & kAdjOverwrite) != 0) {
        op.flags |= kCompensated;
        bad.replace_op(oi, op);
        marked = true;
        break;
      }
    }
    expect(marked, "marked AdjAccum with kAdjOverwrite|kCompensated");
    expect_invalid(bad, IrStage::Core,
                   "kAdjOverwrite combined with kCompensated rejected",
                   "kAdjOverwrite");
  }

  // 3. Removing AdjZero(kAdjZeroPrefix) when n_adj_entry == 0 and a parameter
  //    is accumulated must fail definite-init verification.
  {
    Module bad = m;
    auto& ops = bad.region(bad.functions[ad.fwdbwd_fn].body).ops;
    bool removed = false;
    for (auto it = ops.begin(); it != ops.end(); ++it) {
      const Op& op = bad.op(*it);
      if (op.kind == OpKind::AdjZero && op.law == kAdjZeroPrefix) {
        if (op.aux > 0) {
          ops.erase(it);
          removed = true;
        }
        break;
      }
    }
    if (removed) {
      expect_invalid(bad, IrStage::Core,
                     "removing AdjZero(kAdjZeroPrefix) rejected",
                     "uninitialized");
    }
  }

  // 4. Out-of-bounds AdjZero(kAdjZeroPrefix) aux > fn.n_adj must be rejected.
  {
    Module bad = m;
    bool corrupted = false;
    for (OpId oi : bad.region(bad.functions[ad.fwdbwd_fn].body).ops) {
      Op op = bad.op(oi);
      if (op.kind == OpKind::AdjZero && op.law == kAdjZeroPrefix) {
        op.aux = (uint32_t)bad.functions[ad.fwdbwd_fn].n_adj + 1u;
        bad.replace_op(oi, op);
        corrupted = true;
        break;
      }
    }
    expect(corrupted, "corrupted AdjZero prefix length");
    expect_invalid(bad, IrStage::Core,
                   "AdjZero(kAdjZeroPrefix) aux > n_adj rejected",
                   "malformed kAdjZeroPrefix");
  }

  // 5. Partial-write kAdjOverwrite on AdjAccum(UnaryRule): 4-element dst with
  //    1-element seed leaves 3 elements uninitialized and must be rejected.
  {
    Module bad;
    Builder bb(bad);
    const uint32_t f_id = bb.begin_function(FunctionRole::FwdBwd);
    const ValueId px = bb.param(Type::vec(4));
    const ValueId y = bb.unary(UnaryOp::Neg, px);
    const ValueId s1 = bb.constant(1.0);
    bb.emit(OpKind::AdjAccum, (uint16_t)AdjMode::UnaryRule, {px, px, y, s1}, {},
            (uint32_t)UnaryOp::Neg, 0, kAdjOverwrite);
    Function& f = bad.functions[f_id];
    f.n_adj_cells = 1;
    f.val_to_adj_cell.assign(bad.types.size(), kNone);
    f.val_to_adj_cell[px.v] = 0;
    f.adj_cell_offset = {0};
    f.n_adj = 4;
    f.n_adj_entry = 0;
    expect_invalid(bad, IrStage::Core,
                   "partial-write UnaryRule kAdjOverwrite rejected",
                   "full-cell write coverage");
  }

  // 6. Broadcast kAdjOverwrite on AdjAccum(BinaryRule): scalar da (len 1) with
  //    vector seed (len 4) would clobber lanes instead of summing and must be
  //    rejected.
  {
    Module bad;
    Builder bb(bad);
    const uint32_t f_id = bb.begin_function(FunctionRole::FwdBwd);
    const ValueId pa = bb.param(Type::scalar());
    const ValueId vb = bb.constant_vec({1.0, 2.0, 3.0, 4.0});
    const ValueId vy = bb.constant_vec({1.0, 2.0, 3.0, 4.0});
    const ValueId vs = bb.constant_vec({1.0, 1.0, 1.0, 1.0});
    const uint32_t aux = (uint32_t)BinaryOp::Add | (1u << 16);
    bb.emit(OpKind::AdjAccum, (uint16_t)AdjMode::BinaryRule,
            {pa, vb, pa, vb, vy, vs}, {}, aux, 0, kAdjOverwrite);
    Function& f = bad.functions[f_id];
    f.n_adj_cells = 1;
    f.val_to_adj_cell.assign(bad.types.size(), kNone);
    f.val_to_adj_cell[pa.v] = 0;
    f.adj_cell_offset = {0};
    f.n_adj = 1;
    f.n_adj_entry = 0;
    expect_invalid(bad, IrStage::Core,
                   "broadcast BinaryRule kAdjOverwrite rejected",
                   "full-cell write coverage");
  }

  // 7. Partial-write kAdjOverwrite on DensityBackwardPop: primal input length
  //    (2) != orig cell length (4) must be rejected.
  {
    Module bad;
    Builder bb(bad);
    const uint32_t f_id = bb.begin_function(FunctionRole::FwdBwd);
    const ValueId px = bb.param(Type::vec(4));
    const ValueId p2 = bb.constant_vec({0.5, 1.5});
    const ValueId lp = bb.constant(0.0);
    KernelSite ds;
    ds.opcode = stanli::OP_NORMAL_LPDF;
    ds.variant = stanli::DensityMode::all_active(1, false).byte();
    ds.n_in = 1;
    ds.adjoint_mask = 1u;
    ds.in_len[0] = 2;
    ds.out_len = 1;
    ds.scratch_len = 3;
    const uint32_t sid = bb.add_site(std::move(ds));
    bb.emit(OpKind::CallKernel, (uint16_t)KernelCall::DensityBackwardPop,
            {px, p2, lp, lp}, {}, sid, 1, kAdjOverwrite);
    Function& f = bad.functions[f_id];
    f.n_adj_cells = 2;
    f.val_to_adj_cell.assign(bad.types.size(), kNone);
    f.val_to_adj_cell[lp.v] = 0;
    f.val_to_adj_cell[px.v] = 1;
    f.adj_cell_offset = {0, 1};
    f.n_adj = 5;
    f.n_adj_entry = 1;
    expect_invalid(bad, IrStage::Core,
                   "partial-write DensityBackwardPop kAdjOverwrite rejected",
                   "full-cell write coverage");
  }

  // 8. Implicit compensation-cell read: target cell 0 is initialized at entry,
  //    but its comp_cell (cell 1) sits past n_adj_entry and is never zeroed.
  {
    Module bad;
    Builder bb(bad);
    const uint32_t f_id = bb.begin_function(FunctionRole::FwdBwd);
    const ValueId px = bb.param(Type::scalar());
    const ValueId c1 = bb.constant(1.0);
    bb.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {px, c1}, {}, 0, 0,
            kCompensated);
    Function& f = bad.functions[f_id];
    f.n_adj_cells = 2;
    f.val_to_adj_cell.assign(bad.types.size(), kNone);
    f.val_to_adj_cell[px.v] = 0;
    f.adj_cell_offset = {0, 1};
    f.comp_cell = {1, kNone};
    f.n_adj = 2;
    f.n_adj_entry = 1;
    expect_invalid(bad, IrStage::Core,
                   "uninitialized compensation cell read rejected",
                   "uninitialized compensation cell");
  }
}

void test_ad_many_settles_inside_if_and_while() {
  using namespace stanli::ir;

  // 1. Broadcast of >= kFoldMinTerms elements inside an If branch triggers
  //    ReverseAd::many(), which emits AdjZero(comp) inside that branch.
  //    pending_ must settle inside the branch (and before entering the If) so
  //    comp is never read at top level when the other branch executes.
  for (bool joint : {true, false}) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId zero = b.constant(0.0);
    const ValueId cond = b.cmp(CmpOp::Gt, x, zero);
    const ValueId idx0 = b.constant_i32(0);

    const RegionId body_r = b.current_region();
    const RegionId rt{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    m.regions.emplace_back();

    b.set_region(rt);
    {
      const ValueId big = b.broadcast(x, Type::vec(300));
      const ValueId e = b.extract(big, {idx0});
      b.emit(OpKind::Yield, 0, {e}, {});
    }
    b.set_region(RegionId{rt.v + 1});
    {
      const ValueId neg = b.unary(UnaryOp::Neg, x);
      b.emit(OpKind::Yield, 0, {neg}, {});
    }
    b.set_region(body_r);
    const ValueId res = b.new_value(Type::scalar());
    b.emit(OpKind::If, 0, {cond}, {res}, 0, 0, 0, 2, rt);
    b.target_add(res);

    AdOptions opt;
    opt.joint = joint;
    const AdResult ad = build_reverse_ad(m, fn, opt);
    const uint32_t chk_fn = joint ? ad.fwdbwd_fn : ad.bwd_fn;
    const std::string tag = joint ? "joint" : "split";
    expect_valid(m, IrStage::PostAD, "many() inside If (" + tag + ") PostAD");
    bool has_comp = false;
    for (uint32_t cc : m.functions[chk_fn].comp_cell) {
      if (cc != kNone) has_comp = true;
    }
    expect(has_comp, "many() inside If (" + tag + ") allocated comp_cell");
    lower_to_core(m);
    expect_valid(m, IrStage::Core, "many() inside If (" + tag + ") Core");
  }

  // 2. Broadcast of >= kFoldMinTerms elements inside a While body triggers
  //    many() while loops_ is empty; pending_ must settle inside the While's
  //    reverse For region so comp is never read after a 0-trip loop.
  for (bool joint : {true, false}) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId zero = b.constant(0.0);
    const ValueId one = b.constant(1.0);
    const ValueId idx0 = b.constant_i32(0);

    const RegionId body_r = b.current_region();
    const RegionId rb{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    const RegionId ra{(uint32_t)m.regions.size()};
    m.regions.emplace_back();

    const ValueId b_acc = b.new_value(Type::scalar());
    m.region(rb).args = {b_acc};
    b.set_region(rb);
    {
      const ValueId cond = b.cmp(CmpOp::Lt, b_acc, one);
      b.emit(OpKind::Yield, 0, {cond, b_acc}, {});
    }

    const ValueId a_acc = b.new_value(Type::scalar());
    m.region(ra).args = {a_acc};
    b.set_region(ra);
    {
      const ValueId big = b.broadcast(x, Type::vec(300));
      const ValueId e = b.extract(big, {idx0});
      const ValueId next = b.binary(BinaryOp::Add, a_acc, one);
      b.target_add(e);
      b.emit(OpKind::Yield, 0, {next}, {});
    }

    b.set_region(body_r);
    const ValueId out = b.new_value(Type::scalar());
    b.emit(OpKind::While, 0, {zero}, {out}, 0, 0, 0, 2, rb);
    b.target_add(out);

    AdOptions opt;
    opt.joint = joint;
    const AdResult ad = build_reverse_ad(m, fn, opt);
    const uint32_t chk_fn = joint ? ad.fwdbwd_fn : ad.bwd_fn;
    const std::string tag = joint ? "joint" : "split";
    expect_valid(m, IrStage::PostAD,
                 "many() inside While (" + tag + ") PostAD");
    bool has_comp = false;
    for (uint32_t cc : m.functions[chk_fn].comp_cell) {
      if (cc != kNone) has_comp = true;
    }
    expect(has_comp, "many() inside While (" + tag + ") allocated comp_cell");
    lower_to_core(m);
    expect_valid(m, IrStage::Core, "many() inside While (" + tag + ") Core");
  }
}

// Regression for sync_comp_cells: a multi-destination kCompensated op inside an
// outer >= kFoldMinTerms (256) loop writes both an outer scalar parameter `b`
// (folded by the outer loop) and a loop-local scalar `s` (folded by an inner
// >= kFoldMinTerms loop). `s`'s compensation cell must be initialized before
// the outer-loop op and not clobbered before the inner loop.
void test_comp_cell_multi_dest_outer_and_inner_loop() {
  using namespace stanli::ir;
  auto ref_eval = [](double a, double bp, double& da, double& dbp) -> double {
    double lp = 0.0;
    da = 0.0;
    dbp = 0.0;
    for (int i = 1; i <= 260; ++i) {
      const double fi = 0.001 * static_cast<double>(i);
      const double u = a + fi;
      const double s = u * u;
      double acc = 0.0;
      double dacc_ds = 0.0;
      double dacc_dbp = 0.0;
      for (int j = 1; j <= 260; ++j) {
        const double fj = 0.001 * static_cast<double>(j);
        const double e = std::exp(fj * s);
        acc += e * bp;
        dacc_ds += fj * e * bp;
        dacc_dbp += e;
      }
      lp += s * bp + acc;
      const double ds = bp + dacc_ds;
      da += ds * 2.0 * u;
      dbp += s + dacc_dbp;
    }
    return lp;
  };
  const double pts[][2] = {{0.2, 0.5}, {-0.15, 1.25}, {0.2, 0.5}};
  for (bool joint : {true, false}) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId a = b.param(Type::scalar());
    const ValueId bp = b.param(Type::scalar());
    b.for_loop(
        b.constant_i32(1), b.constant_i32(260), {},
        [&](ValueId i, const std::vector<ValueId>&) {
          const ValueId fi = b.binary(BinaryOp::Mul, b.constant(0.001),
                                      b.cast(CastOp::ToF64, i));
          const ValueId s =
              b.unary(UnaryOp::Square, b.binary(BinaryOp::Add, a, fi));
          const auto acc = b.for_loop(
              b.constant_i32(1), b.constant_i32(260), {b.constant(0.0)},
              [&](ValueId j, const std::vector<ValueId>& c) {
                const ValueId fj = b.binary(BinaryOp::Mul, b.constant(0.001),
                                            b.cast(CastOp::ToF64, j));
                const ValueId t = b.binary(
                    BinaryOp::Mul,
                    b.unary(UnaryOp::Exp, b.binary(BinaryOp::Mul, fj, s)), bp);
                return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], t)};
              });
          // Multi-destination op writing both s and bp outside inner
          // loop (visited before inner loop in reverse sweep).
          const ValueId comb =
              b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, s, bp), acc[0]);
          b.target_add(comb);
          return std::vector<ValueId>{};
        });
    AdOptions opt;
    opt.joint = joint;
    const AdResult ad = build_reverse_ad(m, fn, opt);
    const std::string tag = joint ? "joint" : "split";
    expect_valid(m, IrStage::PostAD,
                 "multi-dest comp_cell (" + tag + ") PostAD");
    const uint32_t chk_fn = joint ? ad.fwdbwd_fn : ad.bwd_fn;
    int comp_count = 0;
    for (uint32_t cc : m.functions[chk_fn].comp_cell)
      if (cc != kNone) ++comp_count;
    expect(comp_count >= 2,
           "multi-dest comp_cell (" + tag + ") allocated >= 2 comp cells");
    lower_to_core(m);
    expect_valid(m, IrStage::Core, "multi-dest comp_cell (" + tag + ") Core");

    InterpRunner r_interp(m, ad, fn);
    std::shared_ptr<const JitRunner> jit_code;
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      if (joint) {
        e.fwd = ad.fwdbwd_fn;
      } else {
        e.fwd = ad.fwd_fn;
        e.bwd = ad.bwd_fn;
      }
      jit_code = JitRunner::compile(m, e, pol, "test_comp_cell_multi_dest");
      expect(jit_code && jit_code->compiled(),
             "multi-dest comp_cell (" + tag + ") JIT compiles");
    }
    InterpRunner r_jit(m, ad, fn);
    if (jit_code) r_jit.set_jit(jit_code);

    double first_lp = 0.0, first_g[2] = {};
    for (size_t pi = 0; pi < 3; ++pi) {
      double g_interp[2] = {};
      const double lp_interp = r_interp.gradient(pts[pi], 1.0, g_interp);
      double ref_da = 0.0, ref_dbp = 0.0;
      const double ref_lp = ref_eval(pts[pi][0], pts[pi][1], ref_da, ref_dbp);
      expect(std::isfinite(lp_interp) && std::isfinite(g_interp[0]) &&
                 std::isfinite(g_interp[1]),
             "multi-dest comp_cell (" + tag + ") finite output");
      expect(std::abs(lp_interp - ref_lp) <= 1e-9 * (1.0 + std::abs(ref_lp)),
             "multi-dest comp_cell (" + tag + ") lp matches reference");
      expect(std::abs(g_interp[0] - ref_da) <= 1e-9 * (1.0 + std::abs(ref_da)),
             "multi-dest comp_cell (" + tag + ") d/da matches reference");
      expect(
          std::abs(g_interp[1] - ref_dbp) <= 1e-9 * (1.0 + std::abs(ref_dbp)),
          "multi-dest comp_cell (" + tag + ") d/dbp matches reference");
      if (pi == 0) {
        first_lp = lp_interp;
        first_g[0] = g_interp[0];
        first_g[1] = g_interp[1];
      } else if (pi == 2) {
        expect(
            std::memcmp(&first_lp, &lp_interp, sizeof(double)) == 0 &&
                std::memcmp(first_g, g_interp, sizeof(first_g)) == 0,
            "multi-dest comp_cell (" + tag + ") repeated eval bit-identical");
      }
      if (jit_code) {
        double g_jit[2] = {};
        const double lp_jit = r_jit.gradient(pts[pi], 1.0, g_jit);
        expect(std::memcmp(&lp_interp, &lp_jit, sizeof(double)) == 0,
               "multi-dest comp_cell (" + tag + ") JIT lp == interp");
        expect(std::memcmp(g_interp, g_jit, sizeof(g_jit)) == 0,
               "multi-dest comp_cell (" + tag + ") JIT grad == interp");
      }
    }
  }
}

// Regression for partial AdjZero in sync_comp_cells(): zeroing a single
// element of a compensated container (`q[1] = 0`) must zero only that element's
// compensation slot, preserving untouched elements' compensation (`q[2]`).
void test_comp_cell_partial_adj_zero_preserves_untouched_elements() {
  using namespace stanli::ir;
  auto build_and_eval = [&](bool assign_zero_const, bool joint, double& out_lp,
                            double out_g[3], double& jit_lp, double jit_g[3],
                            bool& ran_jit) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId a = b.param(Type::scalar());
    const ValueId bp = b.param(Type::scalar());
    const ValueId cp = b.param(Type::scalar());
    const ValueId big = b.constant(18014398509481984.0);
    const ValueId neg_big = b.constant(-18014398509481984.0);
    // Hoist loop-invariant terms (matching LICM in the Stan pipeline) so all
    // three Mul(q, ...) ops carry kCompensated in the outer 256-trip loop.
    const ValueId exp_bm1 =
        b.unary(UnaryOp::Exp, b.binary(BinaryOp::Sub, bp, b.constant(1.0)));
    const ValueId sq_b = b.unary(UnaryOp::Square, bp);
    b.for_loop(
        b.constant_i32(1), b.constant_i32(256), {},
        [&](ValueId i, const std::vector<ValueId>&) {
          const ValueId fi = b.binary(BinaryOp::Mul, b.constant(0.00001),
                                      b.cast(CastOp::ToF64, i));
          const ValueId base = b.binary(BinaryOp::Add, a, fi);
          const ValueId q0 = b.broadcast(base, Type::vec(2));
          const ValueId q = b.insert(q0, {b.constant_i32(0)},
                                     assign_zero_const ? b.constant(0.0) : cp);
          const ValueId t1 = b.binary(
              BinaryOp::Mul, neg_big,
              b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Mul, q, exp_bm1)));
          const ValueId t2 =
              b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Mul, q, bp));
          const ValueId t3 = b.binary(
              BinaryOp::Mul, big,
              b.reduce(ReduceOp::Sum, b.binary(BinaryOp::Mul, q, sq_b)));
          b.target_add(t1);
          b.target_add(t2);
          b.target_add(t3);
          const auto acc = b.for_loop(
              b.constant_i32(1), b.constant_i32(512), {b.constant(0.0)},
              [&](ValueId j, const std::vector<ValueId>& c) {
                // StanLIR Extract is 0-based: Stan's q[j % 2 + 1] is index j
                // % 2.
                const ValueId idx =
                    b.binary(BinaryOp::IMod, j, b.constant_i32(2));
                const ValueId elem = b.extract(q, {idx});
                return std::vector<ValueId>{
                    b.binary(BinaryOp::Add, b.unary(UnaryOp::Sin, c[0]), elem)};
              });
          b.target_add(acc[0]);
          return std::vector<ValueId>{};
        });

    AdOptions opt;
    opt.joint = joint;
    const AdResult ad = build_reverse_ad(m, fn, opt);
    const std::string tag =
        std::string(assign_zero_const ? "q[1]=0" : "q[1]=c") + " (" +
        (joint ? "joint" : "split") + ")";
    expect_valid(m, IrStage::PostAD, "partial AdjZero " + tag + " PostAD");
    lower_to_core(m);
    expect_valid(m, IrStage::Core, "partial AdjZero " + tag + " Core");

    const double pt[3] = {0.0, 1.0, 0.0};
    InterpRunner r_interp(m, ad, fn);
    out_lp = r_interp.gradient(pt, 1.0, out_g);
    // Repeated evaluation must be bit-identical.
    double g2[3] = {};
    const double lp2 = r_interp.gradient(pt, 1.0, g2);
    expect(std::memcmp(&out_lp, &lp2, sizeof(double)) == 0 &&
               std::memcmp(out_g, g2, sizeof(g2)) == 0,
           "partial AdjZero " + tag + " repeated eval bit-identical");

    ran_jit = false;
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      if (joint) {
        e.fwd = ad.fwdbwd_fn;
      } else {
        e.fwd = ad.fwd_fn;
        e.bwd = ad.bwd_fn;
      }
      auto code = JitRunner::compile(m, e, pol, "test_partial_adj_zero");
      expect(code && code->compiled(),
             "partial AdjZero " + tag + " JIT compiles");
      if (code && code->compiled()) {
        InterpRunner r_jit(m, ad, fn);
        r_jit.set_jit(code);
        jit_lp = r_jit.gradient(pt, 1.0, jit_g);
        ran_jit = true;
      }
    }
  };

  for (bool joint : {true, false}) {
    double lp_z = 0.0, g_z[3] = {}, jit_lp_z = 0.0, jit_g_z[3] = {};
    double lp_c = 0.0, g_c[3] = {}, jit_lp_c = 0.0, jit_g_c[3] = {};
    bool ran_jit_z = false, ran_jit_c = false;
    build_and_eval(true, joint, lp_z, g_z, jit_lp_z, jit_g_z, ran_jit_z);
    build_and_eval(false, joint, lp_c, g_c, jit_lp_c, jit_g_c, ran_jit_c);

    const std::string tag = joint ? "joint" : "split";
    // At (a, b, c) = (0, 1, 0), q[1]=0 and q[1]=c define the exact same
    // function of a, with d/da == 19814.738913445566 (NOT 19560.0).
    expect(std::abs(g_z[0] - 19814.738913445566) <= 1e-9,
           "partial AdjZero (" + tag + ") q[1]=0 d/da matches analytical",
           "got " + std::to_string(g_z[0]) + " lp=" + std::to_string(lp_z));
    expect(std::memcmp(&g_z[0], &g_c[0], sizeof(double)) == 0,
           "partial AdjZero (" + tag + ") q[1]=0 d/da bit-identical to q[1]=c");
    if (ran_jit_z && ran_jit_c) {
      expect(std::memcmp(&lp_z, &jit_lp_z, sizeof(double)) == 0 &&
                 std::memcmp(g_z, jit_g_z, sizeof(g_z)) == 0,
             "partial AdjZero (" + tag + ") q[1]=0 JIT == interp");
      expect(std::memcmp(&lp_c, &jit_lp_c, sizeof(double)) == 0 &&
                 std::memcmp(g_c, jit_g_c, sizeof(g_c)) == 0,
             "partial AdjZero (" + tag + ") q[1]=c JIT == interp");
      expect(std::memcmp(&jit_g_z[0], &jit_g_c[0], sizeof(double)) == 0,
             "partial AdjZero (" + tag +
                 ") JIT q[1]=0 d/da bit-identical to q[1]=c");
    }
  }
}

// Regression for consecutive fold loops and loop back-edge dirty analysis in
// sync_comp_cells():
// 1. Consecutive >= kFoldMinTerms loops sharing an outer parameter must each
//    flush cleanly without losing compensation.
// 2. A loop whose reverse body reads a compensated carried cell at the top of
//    the loop and writes it via a kCompensated multi-dest op at the bottom
//    (back-edge dirty) must flush before the top-of-loop read on iteration 2+.
void test_comp_cell_consecutive_loops_and_backedge_flush() {
  using namespace stanli::ir;
  // 1. Consecutive fold loops sharing parameter `a`.
  {
    auto ref_eval = [](double a, double& da) -> double {
      double lp = 0.0;
      da = 0.0;
      for (int i = 1; i <= 260; ++i) {
        const double fi = 0.001 * static_cast<double>(i);
        lp += std::sin(a + fi);
        da += std::cos(a + fi);
      }
      for (int i = 1; i <= 260; ++i) {
        const double fi = 0.001 * static_cast<double>(i);
        lp += std::cos(a * fi);
        da += -fi * std::sin(a * fi);
      }
      return lp;
    };
    for (bool joint : {true, false}) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId a = b.param(Type::scalar());
      b.for_loop(
          b.constant_i32(1), b.constant_i32(260), {},
          [&](ValueId i, const std::vector<ValueId>&) {
            const ValueId fi = b.binary(BinaryOp::Mul, b.constant(0.001),
                                        b.cast(CastOp::ToF64, i));
            b.target_add(b.unary(UnaryOp::Sin, b.binary(BinaryOp::Add, a, fi)));
            return std::vector<ValueId>{};
          });
      b.for_loop(
          b.constant_i32(1), b.constant_i32(260), {},
          [&](ValueId i, const std::vector<ValueId>&) {
            const ValueId fi = b.binary(BinaryOp::Mul, b.constant(0.001),
                                        b.cast(CastOp::ToF64, i));
            b.target_add(b.unary(UnaryOp::Cos, b.binary(BinaryOp::Mul, a, fi)));
            return std::vector<ValueId>{};
          });
      AdOptions opt;
      opt.joint = joint;
      const AdResult ad = build_reverse_ad(m, fn, opt);
      const std::string tag = joint ? "joint" : "split";
      expect_valid(m, IrStage::PostAD,
                   "consecutive fold loops (" + tag + ") PostAD");
      lower_to_core(m);
      expect_valid(m, IrStage::Core,
                   "consecutive fold loops (" + tag + ") Core");
      InterpRunner r_interp(m, ad, fn);
      const double pt[1] = {0.35};
      double g_interp[1] = {};
      const double lp_interp = r_interp.gradient(pt, 1.0, g_interp);
      double ref_da = 0.0;
      const double ref_lp = ref_eval(pt[0], ref_da);
      expect(std::abs(lp_interp - ref_lp) <= 1e-11 * (1.0 + std::abs(ref_lp)),
             "consecutive fold loops (" + tag + ") lp matches reference");
      expect(std::abs(g_interp[0] - ref_da) <= 1e-11 * (1.0 + std::abs(ref_da)),
             "consecutive fold loops (" + tag + ") grad matches reference");
      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        if (joint) {
          e.fwd = ad.fwdbwd_fn;
        } else {
          e.fwd = ad.fwd_fn;
          e.bwd = ad.bwd_fn;
        }
        auto code = JitRunner::compile(m, e, pol, "test_consecutive_fold");
        expect(code && code->compiled(),
               "consecutive fold loops (" + tag + ") JIT compiles");
        if (code && code->compiled()) {
          InterpRunner r_jit(m, ad, fn);
          r_jit.set_jit(code);
          double g_jit[1] = {};
          const double lp_jit = r_jit.gradient(pt, 1.0, g_jit);
          expect(std::memcmp(&lp_interp, &lp_jit, sizeof(double)) == 0 &&
                     std::memcmp(g_interp, g_jit, sizeof(g_jit)) == 0,
                 "consecutive fold loops (" + tag + ") JIT == interp");
        }
      }
    }
  }

  // 2. Back-edge dirty carried variable: outer loop carries x (starting at a),
  //    inner 260-trip loop folds x (giving x a comp_cell), and a multi-dest
  //    op at the top of the forward body (bottom of reverse body) writes both
  //    x and outer-folded parameter b under kCompensated.
  {
    auto ref_eval = [](double a, double bp, double& da, double& dbp) -> double {
      // Forward pass recording trajectory of x[0..260].
      std::vector<double> xs(261);
      xs[0] = a;
      double lp = 0.0;
      for (int i = 1; i <= 260; ++i) {
        const double x = xs[static_cast<size_t>(i - 1)];
        const double t1 = x * bp;
        double acc = 0.0;
        for (int j = 1; j <= 260; ++j) {
          const double fj = 0.0001 * static_cast<double>(j);
          acc += x * fj;
        }
        xs[static_cast<size_t>(i)] = 0.99 * x + 0.0001 * t1 + 0.0001 * acc;
        lp += 0.0001 * t1 + 0.0001 * acc;
      }
      lp += xs[260];
      // Exact reverse sweep.
      double dx = 1.0;
      dbp = 0.0;
      for (int i = 260; i >= 1; --i) {
        const double x = xs[static_cast<size_t>(i - 1)];
        const double d_next = dx;
        const double dt1 = 0.0001 * (d_next + 1.0);
        const double dacc = 0.0001 * (d_next + 1.0);
        double dx_prev = 0.99 * d_next;
        for (int j = 260; j >= 1; --j) {
          const double fj = 0.0001 * static_cast<double>(j);
          dx_prev += dacc * fj;
        }
        dx_prev += dt1 * bp;
        dbp += dt1 * x;
        dx = dx_prev;
      }
      da = dx;
      return lp;
    };

    for (bool joint : {true, false}) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId a = b.param(Type::scalar());
      const ValueId bp = b.param(Type::scalar());
      const auto out = b.for_loop(
          b.constant_i32(1), b.constant_i32(260), {a},
          [&](ValueId, const std::vector<ValueId>& carry) {
            const ValueId x = carry[0];
            // Top of forward body -> bottom of reverse body: multi-dest write
            // to both x and outer-folded bp.
            const ValueId t1 = b.binary(BinaryOp::Mul, x, bp);
            const auto acc = b.for_loop(
                b.constant_i32(1), b.constant_i32(260), {b.constant(0.0)},
                [&](ValueId j, const std::vector<ValueId>& c) {
                  const ValueId fj = b.binary(BinaryOp::Mul, b.constant(0.0001),
                                              b.cast(CastOp::ToF64, j));
                  return std::vector<ValueId>{b.binary(
                      BinaryOp::Add, c[0], b.binary(BinaryOp::Mul, x, fj))};
                });
            const ValueId contrib = b.binary(
                BinaryOp::Add, b.binary(BinaryOp::Mul, b.constant(0.0001), t1),
                b.binary(BinaryOp::Mul, b.constant(0.0001), acc[0]));
            b.target_add(contrib);
            const ValueId x_next =
                b.binary(BinaryOp::Add,
                         b.binary(BinaryOp::Mul, b.constant(0.99), x), contrib);
            return std::vector<ValueId>{x_next};
          });
      b.target_add(out[0]);
      AdOptions opt;
      opt.joint = joint;
      const AdResult ad = build_reverse_ad(m, fn, opt);
      const std::string tag = joint ? "joint" : "split";
      expect_valid(m, IrStage::PostAD,
                   "back-edge dirty comp_cell (" + tag + ") PostAD");
      lower_to_core(m);
      expect_valid(m, IrStage::Core,
                   "back-edge dirty comp_cell (" + tag + ") Core");
      InterpRunner r_interp(m, ad, fn);
      const double pt[2] = {0.4, 0.7};
      double g_interp[2] = {};
      const double lp_interp = r_interp.gradient(pt, 1.0, g_interp);
      double ref_da = 0.0, ref_dbp = 0.0;
      const double ref_lp = ref_eval(pt[0], pt[1], ref_da, ref_dbp);
      expect(std::abs(lp_interp - ref_lp) <= 1e-10 * (1.0 + std::abs(ref_lp)),
             "back-edge dirty comp_cell (" + tag + ") lp matches reference");
      expect(std::abs(g_interp[0] - ref_da) <= 1e-10 * (1.0 + std::abs(ref_da)),
             "back-edge dirty comp_cell (" + tag + ") d/da matches reference");
      expect(
          std::abs(g_interp[1] - ref_dbp) <= 1e-10 * (1.0 + std::abs(ref_dbp)),
          "back-edge dirty comp_cell (" + tag + ") d/dbp matches reference");
      if (jit_available()) {
        JitPolicy pol;
        pol.mode = JitMode::Force;
        JitEntries e;
        if (joint) {
          e.fwd = ad.fwdbwd_fn;
        } else {
          e.fwd = ad.fwd_fn;
          e.bwd = ad.bwd_fn;
        }
        auto code = JitRunner::compile(m, e, pol, "test_backedge_dirty");
        expect(code && code->compiled(),
               "back-edge dirty comp_cell (" + tag + ") JIT compiles");
        if (code && code->compiled()) {
          InterpRunner r_jit(m, ad, fn);
          r_jit.set_jit(code);
          double g_jit[2] = {};
          const double lp_jit = r_jit.gradient(pt, 1.0, g_jit);
          expect(std::memcmp(&lp_interp, &lp_jit, sizeof(double)) == 0 &&
                     std::memcmp(g_interp, g_jit, sizeof(g_jit)) == 0,
                 "back-edge dirty comp_cell (" + tag + ") JIT == interp");
        }
      }
    }
  }
}

void test_for_chunk_reduce_flag_legality() {
  // 1. Valid: forward kForBlock | kForChunkReduce with no carried outputs.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(64));
    b.for_loop(b.constant_i32(0), b.constant_i32(63), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 b.target_add(b.extract(x, {iv}));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For)
        m.or_op_law(oi, kForBlock | kForChunkReduce);
    expect_valid(m, IrStage::PostAD,
                 "chunk_reduce: valid forward kForBlock | kForChunkReduce");
  }

  // 2. Invalid: kForChunkReduce without kForBlock.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(64));
    b.for_loop(b.constant_i32(0), b.constant_i32(63), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 b.target_add(b.extract(x, {iv}));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForChunkReduce);
    expect_invalid(m, IrStage::PostAD, "chunk_reduce: missing kForBlock",
                   "kForChunkReduce requires forward kForBlock");
  }

  // 3. Invalid: kForChunkReduce with kForReverse.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Bwd);
    const RegionId rev_body{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    const RegionId saved = b.current_region();
    b.set_region(rev_body);
    b.emit(OpKind::Yield, 0, {}, {});
    b.set_region(saved);
    b.emit(OpKind::For, 0, {b.constant_i32(64)}, {}, 0,
           (uint8_t)(kForReverse | kForBlock | kForChunkReduce), 0, 1,
           rev_body);
    (void)fn;
    expect_invalid(m, IrStage::PostAD, "chunk_reduce: illegal with kForReverse",
                   "kForChunkReduce requires forward kForBlock");
  }

  // 4. Invalid: kForChunkReduce with kLoopPushTrip.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Fwd);
    const ValueId x = b.param(Type::vec(64));
    b.for_loop(b.constant_i32(0), b.constant_i32(63), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 b.target_add(b.extract(x, {iv}));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For)
        m.or_op_law(oi, kForBlock | kLoopPushTrip | kForChunkReduce);
    expect_invalid(m, IrStage::PostAD,
                   "chunk_reduce: illegal with kLoopPushTrip",
                   "kForChunkReduce requires forward kForBlock");
  }

  // 5. Invalid: kForChunkReduce with carried outputs (n_out != 0).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(64));
    const ValueId zero = b.constant(0.0);
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(63), {zero},
                   [&](ValueId iv, const std::vector<ValueId>& carried) {
                     const ValueId s = b.binary(BinaryOp::Add, carried[0],
                                                b.extract(x, {iv}));
                     return std::vector<ValueId>{s};
                   });
    b.target_add(out[0]);
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For)
        m.or_op_law(oi, kForBlock | kForChunkReduce);
    expect_invalid(m, IrStage::PostAD,
                   "chunk_reduce: illegal with carried outputs",
                   "kForChunkReduce requires forward kForBlock");
  }

  // 6. Invalid: kForChunkReduce whose body is refused by plan_block_loop.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(64));
    KernelSite ks;
    ks.n_in = 1;
    ks.in_len[0] = 1;
    ks.out_len = 1;
    ks.forward =
        +[](stanli::KernelCtx& ctx) { ctx.out.data[0] = ctx.in[0].data[0]; };
    const uint32_t sid = b.add_site(std::move(ks));
    b.for_loop(b.constant_i32(0), b.constant_i32(63), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId v = b.call_kernel(sid, {b.extract(x, {iv})},
                                                 {Type::scalar()})[0];
                 b.target_add(v);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For)
        m.or_op_law(oi, kForBlock | kForChunkReduce);
    expect_invalid(
        m, IrStage::PostAD, "chunk_reduce: body refused by plan_block_loop",
        "kForChunkReduce requires a block-planner-eligible For body");
  }
}

void test_for_block_and_keep_unread_invariants() {
  // 1. Invalid: forward kForBlock with carried outputs (n_out != 0).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(16));
    const ValueId zero = b.constant(0.0);
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(15), {zero},
                   [&](ValueId iv, const std::vector<ValueId>& carried) {
                     const ValueId s = b.binary(BinaryOp::Add, carried[0],
                                                b.extract(x, {iv}));
                     return std::vector<ValueId>{s};
                   });
    b.target_add(out[0]);
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    expect_invalid(m, IrStage::High, "for_block: carried outputs rejected",
                   "forward kForBlock For must have n_out=0");
  }

  // 2. Invalid: kForBlock body with nested loop.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(16));
    b.for_loop(b.constant_i32(0), b.constant_i32(15), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 b.for_loop(b.constant_i32(0), b.constant_i32(3), {},
                            [&](ValueId, const std::vector<ValueId>&) {
                              b.target_add(b.extract(x, {iv}));
                              return std::vector<ValueId>{};
                            });
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    expect_invalid(m, IrStage::High, "for_block: nested loop rejected",
                   "kForBlock For body cannot contain nested loop");
  }

  // 3. Invalid: kForBlock body with non-scalar output.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(16));
    b.for_loop(b.constant_i32(0), b.constant_i32(15), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId v = b.unary(UnaryOp::Neg, x);
                 b.target_add(b.extract(v, {iv}));
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    expect_invalid(m, IrStage::High, "for_block: non-scalar body op rejected",
                   "kForBlock For body ops must produce scalar outputs only");
  }

  // 4. Invalid: kForBlock body with Print / FatalError.
  {
    Module m;
    m.messages.push_back({});
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    b.for_loop(b.constant_i32(0), b.constant_i32(7), {},
               [&](ValueId, const std::vector<ValueId>&) {
                 b.emit(OpKind::Print, 0, {}, {});
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    expect_invalid(m, IrStage::High, "for_block: Print in body rejected",
                   "kForBlock For body cannot contain Print, Rng, or");
  }

  // 5. Invalid: kForBlock body with stateful CallKernel.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(8));
    KernelSite site;
    site.stateful = true;
    const uint32_t sid = (uint32_t)m.sites.size();
    m.sites.push_back(site);
    b.for_loop(b.constant_i32(0), b.constant_i32(7), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 const ValueId xi = b.extract(x, {iv});
                 b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, {xi},
                        {}, sid);
                 return std::vector<ValueId>{};
               });
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_law(oi, kForBlock);
    expect_invalid(m, IrStage::High, "for_block: stateful CallKernel rejected",
                   "kForBlock For body cannot contain stateful CallKernel");
  }

  // 5b. Invalid: kForBlock body with vector AdjZero.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Bwd);
    const ValueId x = b.param(Type::vec(8));
    const RegionId rev_body{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    const RegionId saved = b.current_region();
    b.set_region(rev_body);
    b.emit(OpKind::AdjZero, 0, {x}, {});
    b.emit(OpKind::Yield, 0, {}, {});
    b.set_region(saved);
    b.emit(OpKind::For, 0, {b.constant_i32(8)}, {}, 0,
           (uint8_t)(kForReverse | kForBlock), 0, 1, rev_body);
    Function& f = m.functions[fn];
    f.n_adj_cells = 1;
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.val_to_adj_cell[x.v] = 0;
    f.adj_cell_offset = {0};
    f.n_adj = 8;
    expect_invalid(m, IrStage::PostAD, "for_block: vector AdjZero rejected",
                   "kForBlock For body AdjZero must target scalar cell only");
  }

  // 5c. Invalid: kForBlock body with kAdjZeroPrefix AdjZero.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Bwd);
    const RegionId rev_body{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    const RegionId saved = b.current_region();
    b.set_region(rev_body);
    b.emit(OpKind::AdjZero, 0, {}, {}, 1u, kAdjZeroPrefix);
    b.emit(OpKind::Yield, 0, {}, {});
    b.set_region(saved);
    b.emit(OpKind::For, 0, {b.constant_i32(8)}, {}, 0,
           (uint8_t)(kForReverse | kForBlock), 0, 1, rev_body);
    m.functions[fn].n_adj = 4;
    expect_invalid(m, IrStage::PostAD,
                   "for_block: kAdjZeroPrefix AdjZero rejected",
                   "kForBlock For body AdjZero must target scalar cell only");
  }

  // 6. Valid: kKeepUnread on value-producing Unary op.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    (void)b.unary(UnaryOp::Lgamma, x);
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::Unary)
        m.or_op_flags(oi, (uint8_t)(kMayThrow | kKeepUnread));
    expect_valid(m, IrStage::High, "keep_unread: valid on Unary");
  }

  // 7. Invalid: kKeepUnread on non-value-producing op (TargetAdd).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    b.target_add(x);
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::TargetAdd)
        m.or_op_flags(oi, (uint8_t)kKeepUnread);
    expect_invalid(m, IrStage::High, "keep_unread: illegal on TargetAdd",
                   "cannot carry kKeepUnread");
  }

  // 8. Invalid: kKeepUnread on Const and For.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    (void)b.constant(1.0);
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::Const)
        m.or_op_flags(oi, (uint8_t)kKeepUnread);
    expect_invalid(m, IrStage::High, "keep_unread: illegal on Const",
                   "cannot carry kKeepUnread");
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId zero = b.constant(0.0);
    const auto out =
        b.for_loop(b.constant_i32(0), b.constant_i32(3), {zero},
                   [&](ValueId, const std::vector<ValueId>& c) { return c; });
    b.target_add(out[0]);
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For) m.or_op_flags(oi, (uint8_t)kKeepUnread);
    expect_invalid(m, IrStage::High, "keep_unread: illegal on For",
                   "cannot carry kKeepUnread");
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// CustomVjp: x -> z = x * x, whose pullback yields 3 * x * dy. `body` adds
// ops to the pullback before its Yield, and `extra_yields` makes the Yield
// pass that many adjoints beyond the one it needs.

using PullbackBody = std::function<void(Builder&, ValueId x, ValueId dy)>;

void build_custom_vjp(Module& m, const PullbackBody& body,
                      int extra_yields = 0) {
  Builder b(m);
  b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::scalar());
  const ValueId z = b.binary(BinaryOp::Mul, x, x);
  const RegionId parent = b.current_region();
  const RegionId pr{static_cast<uint32_t>(m.regions.size())};
  m.regions.emplace_back();
  Type adj = Type::scalar();
  adj.flags = 0;
  const ValueId dy = b.new_value(adj);
  m.region(pr).args.push_back(dy);
  b.set_region(pr);
  if (body) body(b, x, dy);
  const ValueId dx =
      b.binary(BinaryOp::Mul, b.binary(BinaryOp::Mul, b.constant(3.0), x), dy);
  std::vector<ValueId> yields{dx};
  for (int k = 0; k < extra_yields; ++k) yields.push_back(dx);
  b.emit(OpKind::Yield, 0, yields, {});
  b.set_region(parent);
  Type yt = Type::scalar();
  yt.flags = kStaticVar;
  const ValueId y = b.new_value(yt);
  b.emit(OpKind::CustomVjp, 0, {x, z}, {y}, 1, 0, 0, 1, pr);
  b.target_add(y);
}

void test_custom_vjp_rules() {
  {
    Module m;
    build_custom_vjp(m, nullptr);
    expect_valid(m, IrStage::High, "custom_vjp: valid baseline");
  }
  {
    Module m;
    build_custom_vjp(m, nullptr, 1);
    expect_invalid(m, IrStage::High, "custom_vjp: Yield arity",
                   "CustomVjp pullback must end with a Yield of one adjoint");
  }
  {
    Module m;
    build_custom_vjp(
        m, [](Builder& b, ValueId, ValueId dy) { b.print("dy = ", {dy}); });
    expect_invalid(m, IrStage::High, "custom_vjp: Print in the pullback",
                   "CustomVjp pullback cannot hold");
  }
  {
    Module m;
    build_custom_vjp(m,
                     [](Builder& b, ValueId, ValueId) { b.reject("never"); });
    expect_invalid(m, IrStage::High, "custom_vjp: Reject in the pullback",
                   "CustomVjp pullback cannot hold");
  }
  {
    // A CustomVjp inside the pullback, itself well formed.
    Module m;
    build_custom_vjp(m, [&m](Builder& b, ValueId x, ValueId) {
      const ValueId z = b.binary(BinaryOp::Mul, x, x);
      const RegionId parent = b.current_region();
      const RegionId pr{static_cast<uint32_t>(m.regions.size())};
      m.regions.emplace_back();
      Type adj = Type::scalar();
      adj.flags = 0;
      const ValueId dy = b.new_value(adj);
      m.region(pr).args.push_back(dy);
      b.set_region(pr);
      b.emit(OpKind::Yield, 0, {dy}, {});
      b.set_region(parent);
      Type yt = Type::scalar();
      yt.flags = 0;
      b.emit(OpKind::CustomVjp, 0, {x, z}, {b.new_value(yt)}, 1, 0, 0, 1, pr);
    });
    expect_invalid(m, IrStage::High, "custom_vjp: nested CustomVjp",
                   "CustomVjp pullback cannot hold CustomVjp");
  }
}

// Wrappers that count the calls of the kernel that they stand in for, one
// slot per site, so a test can see that an engine called a site's kernel and
// did not compute the op some other way.
constexpr int kCountSlots = 8;
stanli::ir::KernelFn g_counted_fn[kCountSlots] = {};
int g_counted_calls[kCountSlots] = {};
template <int K>
void counted_kernel(stanli::KernelCtx& ctx) {
  ++g_counted_calls[K];
  g_counted_fn[K](ctx);
}
template <int... K>
constexpr std::array<stanli::ir::KernelFn, sizeof...(K)> counted_kernels(
    std::integer_sequence<int, K...>) {
  return {&counted_kernel<K>...};
}

// A site whose kernels the engines call without the trampoline must not
// throw and must not need the context fields that a direct call leaves
// unset (calls_directly).
void test_noexcept_call_sites() {
  for (const bool throws : {false, true}) {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    KernelSite site;
    site.n_in = 1;
    site.may_throw = throws;
    site.noexcept_call = true;
    const uint32_t sid = (uint32_t)m.sites.size();
    m.sites.push_back(site);
    b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, {x}, {}, sid);
    expect(calls_directly(m.sites[sid]) == !throws,
           "calls_directly follows may_throw");
    if (throws)
      expect_invalid(m, IrStage::High, "noexcept_call site that may throw",
                     "is noexcept_call but may throw");
    else
      expect_valid(m, IrStage::High, "noexcept_call site");
  }
  // Each context field that a direct call leaves unset rules it out on its
  // own, and the verifier rejects a noexcept_call site that sets one.
  struct Exclusion {
    const char* what;
    std::function<void(KernelSite&)> set;
  };
  const MakeStateFn no_state =
      [](const stanli::KernelShape&) -> stanli::KernelState* {
    return nullptr;
  };
  const std::vector<Exclusion> exclusions = {
      {"noexcept_call unset", [](KernelSite& s) { s.noexcept_call = false; }},
      {"may_throw", [](KernelSite& s) { s.may_throw = true; }},
      {"stateful", [](KernelSite& s) { s.stateful = true; }},
      {"make_state", [&](KernelSite& s) { s.make_state = no_state; }},
      {"scratch_len", [](KernelSite& s) { s.scratch_len = 2; }},
      {"udata",
       [](KernelSite& s) { s.udata = std::make_shared<const double>(1.0); }},
  };
  for (const Exclusion& ex : exclusions) {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    KernelSite site;
    site.n_in = 1;
    site.may_throw = false;
    site.noexcept_call = true;
    expect(calls_directly(site), "the base site is called directly");
    ex.set(site);
    const std::string tag = std::string("calls_directly excludes ") + ex.what;
    expect(!calls_directly(site), tag);
    const uint32_t sid = (uint32_t)m.sites.size();
    m.sites.push_back(site);
    b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, {x}, {}, sid);
    if (site.noexcept_call)
      expect_invalid(m, IrStage::High, tag + ": verifier rejects the site",
                     "is noexcept_call but may throw");
    else
      expect_valid(m, IrStage::High, tag + ": a trampoline site is valid");
  }
  // lower_to_core's reduction sites are such sites, with no opcode.
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId x = b.param(Type::vec(40));
  b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Exp, x)));
  const AdResult ad = build_reverse_ad(m, fn);
  lower_to_core(m);
  int direct = 0;
  for (const KernelSite& s : m.sites)
    if (s.noexcept_call) {
      ++direct;
      expect(s.opcode == 0 && calls_directly(s),
             "reduction site is called directly and keeps no opcode");
    }
  expect(direct > 0, "lower_to_core makes direct-call reduction sites");
  expect_valid(m, IrStage::Core, "reduction sites after lower_to_core");
  // The direct sites run forward and backward kernels.
  int fwd_calls = 0, bwd_calls = 0;
  std::function<void(RegionId)> walk = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::CallKernel && m.sites[op.aux].noexcept_call)
        ++((KernelCall)op.sub == KernelCall::Forward ? fwd_calls : bwd_calls);
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
    }
  };
  walk(m.functions[ad.fwd_fn].body);
  walk(m.functions[ad.bwd_fn].body);
  expect(fwd_calls > 0 && bwd_calls > 0,
         "direct sites are called in the forward and the backward");
  // Each site's kernel goes through a counting wrapper, so each run below
  // shows that the engine called the sites and did not inline the
  // reduction.
  const auto wrappers =
      counted_kernels(std::make_integer_sequence<int, kCountSlots>{});
  expect(m.sites.size() <= (size_t)kCountSlots, "few enough sites to count");
  for (size_t k = 0; k < m.sites.size() && k < (size_t)kCountSlots; ++k) {
    KernelSite& s = m.sites[k];
    KernelFn& fn = s.forward ? s.forward : s.backward;
    g_counted_fn[k] = fn;
    fn = wrappers[k];
  }
  // The same sites through the stanli_ir_call trampoline give the same
  // bits, forward and backward, in the interpreter and in generated code.
  Module tramp = m;
  for (KernelSite& s : tramp.sites) s.noexcept_call = false;
  expect_valid(tramp, IrStage::Core, "trampoline reduction sites");
  std::vector<double> pt(40);
  for (int k = 0; k < 40; ++k) pt[(size_t)k] = std::sin(0.37 * k) - 0.2;
  struct Run {
    double lp = 0;
    std::vector<double> g = std::vector<double>(40, 0.0);
  };
  const auto run = [&](const Module& mod, bool native, bool* ran) {
    Run out;
    *ran = false;
    InterpRunner r(mod, ad, fn);
    if (native) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      JitEntries e;
      e.fwd = ad.fwd_fn;
      e.bwd = ad.bwd_fn;
      auto code = JitRunner::compile(mod, e, pol, "noexcept_call_sites");
      if (!code || !code->compiled()) return out;
      r.set_jit(code);
    }
    for (int& c : g_counted_calls) c = 0;
    out.lp = r.forward(pt.data());
    r.backward(out.g.data());
    // Every site's kernel ran.
    *ran = true;
    for (size_t k = 0; k < mod.sites.size() && k < (size_t)kCountSlots; ++k)
      *ran = *ran && g_counted_calls[k] > 0;
    return out;
  };
  for (const bool native : {false, true}) {
    if (native && !jit_available()) continue;
    const std::string tag = native ? "JIT" : "interp";
    bool ran_d = false, ran_t = false;
    const Run d = run(m, native, &ran_d);
    const Run t = run(tramp, native, &ran_t);
    expect(ran_d && ran_t,
           "every direct and trampoline site's kernel runs (" + tag + ")");
    expect(std::memcmp(&d.lp, &t.lp, sizeof(double)) == 0,
           "direct lp == trampoline lp (" + tag + ")");
    expect(std::memcmp(d.g.data(), t.g.data(), 40 * sizeof(double)) == 0,
           "direct gradient == trampoline gradient (" + tag + ")");
    double want_lp = 0;
    bool grad_ok = true;
    for (int k = 0; k < 40; ++k) {
      want_lp += std::exp(pt[(size_t)k]);
      grad_ok =
          grad_ok && std::fabs(d.g[(size_t)k] - std::exp(pt[(size_t)k])) <=
                         1e-15 * std::exp(pt[(size_t)k]);
    }
    expect(std::fabs(d.lp - want_lp) <= 1e-13 * want_lp,
           "direct lp == sum of exp (" + tag + ")");
    expect(grad_ok, "direct gradient == exp (" + tag + ")");
  }
}

void test_adj_zero_range_verify() {
  auto make_base = [](Module& m, uint32_t& fn, ValueId& cell, ValueId& lo,
                      ValueId& hi, ValueId& dst) {
    Builder b(m);
    fn = b.begin_function(FunctionRole::FwdBwd);
    ValueId x = b.param(Type::vec(8));
    (void)x;
    cell = b.new_value(Type::vec(8));
    dst = b.new_value(Type::scalar());
    lo = b.data(Type::scalar(), 0);
    hi = b.data(Type::scalar(), 1);
    b.emit(OpKind::AdjZero, 0, {cell, lo, hi}, {}, 0, kAdjZeroRange, kEffect);
    Function& f = m.functions[fn];
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.val_to_adj_cell[x.v] = 0;
    f.val_to_adj_cell[cell.v] = 1;
    f.val_to_adj_cell[dst.v] = 2;
    f.adj_cell_offset = {0, 8, 16};
    f.n_adj_cells = 3;
    f.n_adj = 17;
    f.n_adj_entry = 8;
    f.comp_cell = {kNone, kNone, kNone};
    return b;
  };

  // 1. AdjZeroRange(cell, 1, 0) followed by full AdjRead(cell) is rejected.
  {
    Module m;
    uint32_t fn;
    ValueId cell, lo, hi, dst;
    Builder b = make_base(m, fn, cell, lo, hi, dst);
    b.emit1(OpKind::AdjRead, 0, {cell}, Type::vec(8));
    expect_invalid(m, IrStage::Core,
                   "AdjZeroRange followed by full AdjRead rejected",
                   "reads uninitialized adjoint cell");
  }

  // 2. AdjZeroRange(cell, lo, hi) followed by AdjAccum::Whole(cell, ...) is
  //    rejected.
  {
    Module m;
    uint32_t fn;
    ValueId cell, lo, hi, dst;
    Builder b = make_base(m, fn, cell, lo, hi, dst);
    ValueId src = b.constant_vec(std::vector<double>(8, 1.0));
    m.functions[fn].val_to_adj_cell.resize(m.types.size(), kNone);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {cell, src}, {}, 0, 0,
           kEffect);
    expect_invalid(m, IrStage::Core,
                   "AdjZeroRange followed by AdjAccum::Whole rejected",
                   "accumulates into uninitialized adjoint cell");
  }

  // 3. AdjZeroRange(cell, lo, hi) followed by InsertPull without matching LSE
  //    BackwardPop is rejected.
  {
    Module m;
    uint32_t fn;
    ValueId cell, lo, hi, dst;
    Builder b = make_base(m, fn, cell, lo, hi, dst);
    ValueId idx = b.constant(0.0);
    m.functions[fn].val_to_adj_cell.resize(m.types.size(), kNone);
    b.emit(OpKind::AdjZero, 0, {dst}, {}, 0, 0, kEffect);
    b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::InsertPull, {dst, cell, idx},
           {}, 0, 0, kEffect);
    expect_invalid(m, IrStage::Core,
                   "AdjZeroRange followed by InsertPull without LSE rejected",
                   "reads uninitialized adjoint cell");
  }

  // 4. AdjZeroRange(cell, lo, hi) followed by mismatched ranged LSE BackwardPop
  //    is rejected; matching bounds succeed.
  {
    auto build_lse = [&](bool match_bounds) {
      Module m;
      uint32_t fn;
      ValueId cell, lo, hi, dst;
      Builder b = make_base(m, fn, cell, lo, hi, dst);
      KernelSite lse_s;
      expect(bind_kernel_site(stanli::OP_LOG_SUM_EXP, 0, {8, 1, 1}, 1, {},
                              nullptr, &lse_s),
             "bind OP_LOG_SUM_EXP");
      lse_s.adjoint_mask = 1u;
      const uint32_t lse_id = b.add_site(std::move(lse_s));
      ValueId primal_v = b.constant_vec(std::vector<double>(8, 1.0));
      ValueId out_v = b.new_value(Type::scalar());
      ValueId out_adj = b.constant(1.0);
      ValueId lo2 = match_bounds ? lo : b.constant(2.0);
      m.functions[fn].val_to_adj_cell.resize(m.types.size(), kNone);
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::ForwardSaveScratch,
             {primal_v, lo2, hi}, {out_v}, lse_id, 0, kEffect);
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::BackwardPop,
             {cell, lo, hi, primal_v, lo2, hi, out_adj, out_v}, {}, lse_id, 3,
             kEffect);
      return m;
    };
    Module bad = build_lse(false);
    expect_invalid(bad, IrStage::Core,
                   "AdjZeroRange with mismatched LSE bounds rejected",
                   "accumulates into uninitialized adjoint cell");
    Module good = build_lse(true);
    expect_valid(good, IrStage::Core,
                 "AdjZeroRange with matching ranged LSE BackwardPop accepted");
  }

  // 5. Unproven dynamic InsertPull after AdjZeroRange(cell, 1, 0) + matching
  //    ranged LSE BackwardPop is rejected; constant in-bounds scalar and
  //    kInsertRun extents succeed while out-of-bounds kInsertRun and empty
  //    (1, 0) ranges are rejected.
  {
    auto build_pull = [&](bool const_bounds, double lo_val, double hi_val,
                          bool const_idx, double idx_val, bool is_run,
                          int32_t dst_len) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
      ValueId x = b.param(Type::vec(8));
      ValueId cell = b.new_value(Type::vec(8));
      ValueId dst =
          b.new_value(dst_len == 1 ? Type::scalar() : Type::vec(dst_len));
      ValueId lo =
          const_bounds ? b.constant(lo_val) : b.data(Type::scalar(), 0);
      ValueId hi =
          const_bounds ? b.constant(hi_val) : b.data(Type::scalar(), 1);
      ValueId idx = const_idx ? b.constant(idx_val) : b.data(Type::scalar(), 2);
      b.emit(OpKind::AdjZero, 0, {cell, lo, hi}, {}, 0, kAdjZeroRange, kEffect);
      KernelSite lse_s;
      expect(bind_kernel_site(stanli::OP_LOG_SUM_EXP, 0, {8, 1, 1}, 1, {},
                              nullptr, &lse_s),
             "bind OP_LOG_SUM_EXP");
      lse_s.adjoint_mask = 1u;
      const uint32_t lse_id = b.add_site(std::move(lse_s));
      ValueId primal_v = b.constant_vec(std::vector<double>(8, 1.0));
      ValueId out_v = b.new_value(Type::scalar());
      ValueId out_adj = b.constant(1.0);
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::ForwardSaveScratch,
             {primal_v, lo, hi}, {out_v}, lse_id, 0, kEffect);
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::BackwardPop,
             {cell, lo, hi, primal_v, lo, hi, out_adj, out_v}, {}, lse_id, 3,
             kEffect);
      b.emit(OpKind::AdjZero, 0, {dst}, {}, 0, 0, kEffect);
      b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::InsertPull, {dst, cell, idx},
             {}, 0, is_run ? kInsertRun : 0, kEffect);
      Function& f = m.functions[fn];
      f.val_to_adj_cell.assign(m.types.size(), kNone);
      f.val_to_adj_cell[x.v] = 0;
      f.val_to_adj_cell[cell.v] = 1;
      f.val_to_adj_cell[dst.v] = 2;
      f.adj_cell_offset = {0, 8, 16};
      f.n_adj_cells = 3;
      f.n_adj = 16 + dst_len;
      f.n_adj_entry = 8;
      f.comp_cell = {kNone, kNone, kNone};
      return m;
    };
    Module dyn_bad = build_pull(false, 1.0, 0.0, false, 0.0, false, 1);
    expect_invalid(dyn_bad, IrStage::Core,
                   "unproven dynamic InsertPull after AdjZeroRange rejected",
                   "reads uninitialized adjoint cell");
    Module empty_bad = build_pull(true, 1.0, 0.0, true, 0.0, false, 1);
    expect_invalid(empty_bad, IrStage::Core,
                   "InsertPull on empty AdjZeroRange(1,0) rejected",
                   "reads uninitialized adjoint cell");
    Module run_bad = build_pull(true, 1.0, 3.0, true, 1.0, true, 3);
    expect_invalid(run_bad, IrStage::Core,
                   "out-of-bounds kInsertRun InsertPull rejected",
                   "reads uninitialized adjoint cell");
    Module run_good = build_pull(true, 1.0, 3.0, true, 1.0, true, 2);
    expect_valid(run_good, IrStage::Core,
                 "in-bounds kInsertRun InsertPull accepted");
  }

  // 6. Dynamic InsertPull on a RangeInit cell with a balanced TapePushF64 /
  //    TapePopF64 pair must reject an unrelated popped slot and accept only the
  //    exact slot pushed for the forward While body's Insert index.
  {
    auto build_taped_pull = [&](bool use_unrelated_slot) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
      ValueId x = b.param(Type::vec(8));
      ValueId base = b.constant_vec(std::vector<double>(8, 0.0));
      ValueId v0 = b.constant(1.0);
      ValueId v1 = b.constant(2.0);
      ValueId c0 = b.insert(base, {b.constant_i32(0)}, v0);
      ValueId c1 = b.insert(c0, {b.constant_i32(1)}, v1);
      ValueId k0 = b.constant_i32(2);
      ValueId stop0 = b.constant_i32(0);
      ValueId ins_v{}, ins_idx{}, bogus_val{};
      const std::vector<ValueId> wout = b.while_loop(
          {k0, c1, stop0},
          [&](const std::vector<ValueId>& args) {
            return std::make_pair(b.cmp(CmpOp::Eq, args[2], b.constant_i32(0)),
                                  args);
          },
          [&](const std::vector<ValueId>& args) {
            ValueId k_next =
                b.binary(BinaryOp::IAdd, args[0], b.constant_i32(1));
            ValueId cond = b.cmp(CmpOp::Lt, args[0], b.constant_i32(8));
            std::vector<ValueId> res = b.if_else(
                cond,
                [&] {
                  ins_idx = b.binary(BinaryOp::ISub, k_next, b.constant_i32(1));
                  bogus_val = b.constant(999.0);
                  ins_v = b.insert(args[1], {ins_idx}, v0);
                  b.emit(OpKind::TapePushF64, 0, {ins_idx, bogus_val}, {}, 0, 0,
                         kEffect);
                  return std::vector<ValueId>{ins_v, b.constant_i32(0)};
                },
                [&] {
                  return std::vector<ValueId>{args[1], b.constant_i32(1)};
                });
            return std::vector<ValueId>{k_next, res[0], res[1]};
          });
      ValueId k_out = wout[0], lse_vec = wout[1];
      ValueId one = b.constant(1.0);
      ValueId k_out_f = b.cast(CastOp::ToF64, k_out);
      b.emit(OpKind::TapePushF64, 0, {one, k_out_f}, {}, 0, 0, kEffect);
      KernelSite lse_s;
      expect(bind_kernel_site(stanli::OP_LOG_SUM_EXP, 0, {8, 1, 1}, 1, {},
                              nullptr, &lse_s),
             "bind taped OP_LOG_SUM_EXP");
      lse_s.adjoint_mask = 1u;
      const uint32_t lse_id = b.add_site(std::move(lse_s));
      ValueId out_v = b.new_value(Type::scalar());
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::ForwardSaveScratch,
             {lse_vec, one, k_out}, {out_v}, lse_id, 0, kEffect);
      ValueId lo_p = b.new_value(Type::scalar());
      ValueId hi_p = b.new_value(Type::scalar());
      b.emit(OpKind::TapePopF64, 0, {}, {lo_p, hi_p}, 0, 0, kEffect);
      ValueId dst = b.new_value(Type::scalar());
      ValueId out_adj = b.constant(1.0);
      b.emit(OpKind::AdjZero, 0, {ins_v, lo_p, hi_p}, {}, 0, kAdjZeroRange,
             kEffect);
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::BackwardPop,
             {lse_vec, lo_p, hi_p, lse_vec, lo_p, hi_p, out_adj, out_v}, {},
             lse_id, 3, kEffect);
      b.for_loop(b.constant_i32(0), b.constant_i32(0), {},
                 [&](ValueId, const std::vector<ValueId>&) {
                   b.if_else(
                       b.cmp(CmpOp::Eq, b.constant_i32(0), b.constant_i32(0)),
                       [&] {
                         ValueId idx_p = b.new_value(Type::scalar());
                         ValueId bogus_p = b.new_value(Type::scalar());
                         b.emit(OpKind::TapePopF64, 0, {}, {idx_p, bogus_p}, 0,
                                0, kEffect);
                         b.emit(OpKind::AdjZero, 0, {dst}, {}, 0, 0, kEffect);
                         b.emit(
                             OpKind::AdjAccum, (uint16_t)AdjMode::InsertPull,
                             {dst, ins_v, use_unrelated_slot ? bogus_p : idx_p},
                             {}, 0, 0, kEffect);
                         return std::vector<ValueId>{};
                       },
                       [&] { return std::vector<ValueId>{}; });
                   return std::vector<ValueId>{};
                 });
      Function& f = m.functions[fn];
      f.val_to_adj_cell.assign(m.types.size(), kNone);
      f.val_to_adj_cell[x.v] = 0;
      f.val_to_adj_cell[c0.v] = 1;
      f.val_to_adj_cell[c1.v] = 1;
      f.val_to_adj_cell[ins_v.v] = 1;
      f.val_to_adj_cell[lse_vec.v] = 1;
      f.val_to_adj_cell[dst.v] = 2;
      f.adj_cell_offset = {0, 8, 16};
      f.n_adj_cells = 3;
      f.n_adj = 17;
      f.n_adj_entry = 8;
      f.comp_cell = {kNone, kNone, kNone};
      return m;
    };
    Module bad = build_taped_pull(/*use_unrelated_slot=*/true);
    expect_invalid(bad, IrStage::Core,
                   "taped InsertPull with unrelated popped slot rejected",
                   "reads uninitialized adjoint cell");
    Module good = build_taped_pull(/*use_unrelated_slot=*/false);
    expect_valid(good, IrStage::Core,
                 "taped InsertPull with matching pushed index slot accepted");

    // Multi-push regression: (a) pushing [ins_idx, bogus] then [bogus, bogus]
    // and consuming the first pop's slot 0 must reject; (b) mixing
    // TapeReadF64 before TapePopF64 in pop_r must reject because they advance
    // separate tape cursors.
    auto build_multi_push = [&](bool mix_cursors) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
      ValueId x = b.param(Type::vec(8));
      ValueId base = b.constant_vec(std::vector<double>(8, 0.0));
      ValueId v0 = b.constant(1.0);
      ValueId v1 = b.constant(2.0);
      ValueId c0 = b.insert(base, {b.constant_i32(0)}, v0);
      ValueId c1 = b.insert(c0, {b.constant_i32(1)}, v1);
      ValueId k0 = b.constant_i32(2);
      ValueId stop0 = b.constant_i32(0);
      ValueId ins_v{};
      const std::vector<ValueId> wout = b.while_loop(
          {k0, c1, stop0},
          [&](const std::vector<ValueId>& args) {
            return std::make_pair(b.cmp(CmpOp::Eq, args[2], b.constant_i32(0)),
                                  args);
          },
          [&](const std::vector<ValueId>& args) {
            ValueId k_next =
                b.binary(BinaryOp::IAdd, args[0], b.constant_i32(1));
            ValueId cond = b.cmp(CmpOp::Lt, args[0], b.constant_i32(8));
            std::vector<ValueId> res = b.if_else(
                cond,
                [&] {
                  ValueId ins_idx =
                      b.binary(BinaryOp::ISub, k_next, b.constant_i32(1));
                  ValueId bogus_val = b.constant(999.0);
                  ins_v = b.insert(args[1], {ins_idx}, v0);
                  b.emit(OpKind::TapePushF64, 0, {ins_idx, bogus_val}, {}, 0, 0,
                         kEffect);
                  b.emit(OpKind::TapePushF64, 0, {bogus_val, bogus_val}, {}, 0,
                         0, kEffect);
                  return std::vector<ValueId>{ins_v, b.constant_i32(0)};
                },
                [&] {
                  return std::vector<ValueId>{args[1], b.constant_i32(1)};
                });
            return std::vector<ValueId>{k_next, res[0], res[1]};
          });
      ValueId k_out = wout[0], lse_vec = wout[1];
      ValueId one = b.constant(1.0);
      ValueId k_out_f = b.cast(CastOp::ToF64, k_out);
      b.emit(OpKind::TapePushF64, 0, {one, k_out_f}, {}, 0, 0, kEffect);
      KernelSite lse_s;
      expect(bind_kernel_site(stanli::OP_LOG_SUM_EXP, 0, {8, 1, 1}, 1, {},
                              nullptr, &lse_s),
             "bind multi-push OP_LOG_SUM_EXP");
      lse_s.adjoint_mask = 1u;
      const uint32_t lse_id = b.add_site(std::move(lse_s));
      ValueId out_v = b.new_value(Type::scalar());
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::ForwardSaveScratch,
             {lse_vec, one, k_out}, {out_v}, lse_id, 0, kEffect);
      ValueId lo_p = b.new_value(Type::scalar());
      ValueId hi_p = b.new_value(Type::scalar());
      b.emit(OpKind::TapePopF64, 0, {}, {lo_p, hi_p}, 0, 0, kEffect);
      ValueId dst = b.new_value(Type::scalar());
      ValueId out_adj = b.constant(1.0);
      b.emit(OpKind::AdjZero, 0, {ins_v, lo_p, hi_p}, {}, 0, kAdjZeroRange,
             kEffect);
      b.emit(OpKind::CallKernel, (uint16_t)KernelCall::BackwardPop,
             {lse_vec, lo_p, hi_p, lse_vec, lo_p, hi_p, out_adj, out_v}, {},
             lse_id, 3, kEffect);
      b.for_loop(
          b.constant_i32(0), b.constant_i32(0), {},
          [&](ValueId, const std::vector<ValueId>&) {
            b.if_else(
                b.cmp(CmpOp::Eq, b.constant_i32(0), b.constant_i32(0)),
                [&] {
                  ValueId top0 = b.new_value(Type::scalar());
                  ValueId top1 = b.new_value(Type::scalar());
                  ValueId bot0 = b.new_value(Type::scalar());
                  ValueId bot1 = b.new_value(Type::scalar());
                  b.emit(mix_cursors ? OpKind::TapeReadF64 : OpKind::TapePopF64,
                         0, {}, {top0, top1}, 0, 0, kEffect);
                  b.emit(OpKind::TapePopF64, 0, {}, {bot0, bot1}, 0, 0,
                         kEffect);
                  b.emit(OpKind::AdjZero, 0, {dst}, {}, 0, 0, kEffect);
                  b.emit(OpKind::AdjAccum, (uint16_t)AdjMode::InsertPull,
                         {dst, ins_v, mix_cursors ? bot0 : top0}, {}, 0, 0,
                         kEffect);
                  return std::vector<ValueId>{};
                },
                [&] { return std::vector<ValueId>{}; });
            return std::vector<ValueId>{};
          });
      Function& f = m.functions[fn];
      f.val_to_adj_cell.assign(m.types.size(), kNone);
      f.val_to_adj_cell[x.v] = 0;
      f.val_to_adj_cell[c0.v] = 1;
      f.val_to_adj_cell[c1.v] = 1;
      f.val_to_adj_cell[ins_v.v] = 1;
      f.val_to_adj_cell[lse_vec.v] = 1;
      f.val_to_adj_cell[dst.v] = 2;
      f.adj_cell_offset = {0, 8, 16};
      f.n_adj_cells = 3;
      f.n_adj = 17;
      f.n_adj_entry = 8;
      f.comp_cell = {kNone, kNone, kNone};
      return m;
    };
    Module multi_bad = build_multi_push(/*mix_cursors=*/false);
    expect_invalid(multi_bad, IrStage::Core,
                   "taped InsertPull multi-push LIFO mismatch rejected",
                   "reads uninitialized adjoint cell");
    Module mixed_bad = build_multi_push(/*mix_cursors=*/true);
    expect_invalid(mixed_bad, IrStage::Core,
                   "taped InsertPull mixed TapeReadF64/TapePopF64 rejected",
                   "reads uninitialized adjoint cell");
  }
}

void test_op_type_and_length_rules() {
  // Unary length mismatch.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::vec(3));
    ValueId y = b.new_value(Type::vec(4));
    b.emit(OpKind::Unary, static_cast<uint16_t>(UnaryOp::Neg), {x}, {y});
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "Unary length mismatch rejected",
                   "Unary input length");
  }
  // Binary bad broadcast & scalar output with vector input.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId a = b.param(Type::vec(2));
    ValueId c = b.param(Type::vec(3));
    ValueId y = b.new_value(Type::vec(3));
    b.emit(OpKind::Binary, static_cast<uint16_t>(BinaryOp::Add), {a, c}, {y});
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "Binary bad broadcast rejected",
                   "incompatible with output length");
  }
  // Select bad broadcast.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId cond = b.param(Type::vec(2, Elem::I1));
    ValueId a = b.param(Type::vec(4));
    ValueId c = b.param(Type::vec(4));
    ValueId y = b.new_value(Type::vec(4));
    b.emit(OpKind::Select, 0, {cond, a, c}, {y});
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "Select bad broadcast rejected",
                   "Select operand 0");
  }
  // Cast output element type mismatch.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId y = b.new_value(Type::scalar(Elem::F64));
    b.emit(OpKind::Cast, static_cast<uint16_t>(CastOp::ToI32), {x}, {y});
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "Cast output elem mismatch rejected",
                   "Cast output elem");
  }
  // Reduce non-scalar output.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::vec(4));
    ValueId y = b.new_value(Type::vec(2));
    b.emit(OpKind::Reduce, static_cast<uint16_t>(ReduceOp::Sum), {x}, {y});
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "Reduce non-scalar output rejected",
                   "Reduce output must be scalar");
  }
  // Arg out of data_pool bounds.
  {
    Module m;
    m.data_pool = {1.0, 2.0};
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId y = b.new_value(Type::vec(3));
    b.emit(OpKind::Arg, 0, {}, {y}, /*aux=*/1);
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "Arg data_pool OOB rejected",
                   "Arg data_pool range");
  }
  // Extract non-scalar index & rank mismatch.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::vec(4));
    ValueId i0 = b.constant(0.0);
    ValueId i1 = b.constant(0.0);
    ValueId y = b.new_value(Type::scalar());
    b.emit(OpKind::Extract, 0, {x, i0, i1}, {y});
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "Extract rank mismatch rejected",
                   "Extract index count");
  }
  // ScatterAdd base/out mismatch.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId base = b.param(Type::vec(3));
    ValueId idx = b.constant_vec({0.0});
    ValueId val = b.constant_vec({1.0});
    ValueId y = b.new_value(Type::vec(4));
    b.emit(OpKind::ScatterAdd, 0, {base, idx, val}, {y});
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "ScatterAdd base/out mismatch rejected",
                   "ScatterAdd base length");
  }
  // Broadcast non-scalar input.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::vec(2));
    ValueId y = b.new_value(Type::vec(4));
    b.emit(OpKind::Broadcast, 0, {x}, {y});
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "Broadcast non-scalar input rejected",
                   "Broadcast input must be scalar");
  }
  // Reshape / Copy length mismatch.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::vec(2));
    ValueId y = b.new_value(Type::vec(3));
    b.emit(OpKind::Reshape, 0, {x}, {y});
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "Reshape length mismatch rejected",
                   "Reshape input length");
  }
  // Concat length sum mismatch.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId a = b.param(Type::vec(2));
    ValueId c = b.param(Type::vec(2));
    ValueId y = b.new_value(Type::vec(5));
    b.emit(OpKind::Concat, 0, {a, c}, {y});
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "Concat sum mismatch rejected",
                   "Concat input length sum");
  }
  // DotRun length exceeding operand.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId a = b.param(Type::vec(2));
    ValueId c = b.param(Type::vec(4));
    ValueId zero = b.constant(0.0);
    ValueId y = b.new_value(Type::scalar());
    b.emit(OpKind::DotRun, 0, {a, zero, c, zero}, {y}, /*aux=*/3);
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "DotRun length overflow rejected",
                   "DotRun length");
  }
}

void test_adj_layout_and_comp_contract() {
  // Cell range exceeding n_adj.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    ValueId x = b.param(Type::vec(4));
    Function& f = m.functions[fn];
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.val_to_adj_cell[x.v] = 0;
    f.adj_cell_offset = {2};
    f.n_adj_cells = 1;
    f.n_adj = 4;
    expect_invalid(m, IrStage::Core, "adj cell range > n_adj rejected",
                   "exceeds n_adj");
  }
  // Overlapping adjoint cells.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    ValueId x = b.param(Type::vec(3));
    ValueId y = b.param(Type::vec(3));
    Function& f = m.functions[fn];
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.val_to_adj_cell[x.v] = 0;
    f.val_to_adj_cell[y.v] = 1;
    f.adj_cell_offset = {0, 2};
    f.n_adj_cells = 2;
    f.n_adj = 6;
    expect_invalid(m, IrStage::Core, "overlapping adj cells rejected",
                   "overlap");
  }
  // comp_cell self-reference.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    ValueId x = b.param(Type::scalar());
    Function& f = m.functions[fn];
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.val_to_adj_cell[x.v] = 0;
    f.adj_cell_offset = {0};
    f.n_adj_cells = 1;
    f.n_adj = 1;
    f.comp_cell = {0};
    expect_invalid(m, IrStage::Core, "comp_cell self-ref rejected",
                   "cannot reference itself");
  }
  // Partial AdjZero must not reset kRequiresCompensatedAdjoint, and one
  // compensated update must not mask an uncompensated update on the same cell.
  {
    Module m;
    Builder b(m);
    const uint32_t fwd = b.begin_function(FunctionRole::Fwd);
    ValueId x = b.param(Type::vec(4));
    ValueId y = b.new_value(Type::vec(4));
    b.emit(OpKind::Unary, static_cast<uint16_t>(UnaryOp::Exp), {x}, {y}, 0, 0,
           kRequiresCompensatedAdjoint);
    m.functions[fwd].results = {y};

    const uint32_t bwd = b.begin_function(FunctionRole::Bwd);
    ValueId seed = b.constant(1.0);
    ValueId lo = b.constant(0.0);
    ValueId hi = b.constant(2.0);
    ValueId idx = b.constant(0.0);
    b.emit(OpKind::AdjZero, 0, {y}, {}, 0, 0, kEffect);
    const RegionId body{static_cast<uint32_t>(m.regions.size())};
    m.regions.emplace_back();
    b.set_region(body);
    ValueId iv = b.new_value(Type::scalar(Elem::I32));
    m.regions[body.v].args = {iv};
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::Index),
           {y, seed, idx}, {}, 0, 0, kCompensated | kEffect);
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::Index),
           {y, seed, idx}, {}, 0, 0, kEffect);
    b.emit(OpKind::Yield, 0, {}, {});
    b.set_region(m.functions[bwd].body);
    b.emit(OpKind::For, 0, {lo, hi}, {}, 0, 0, 0, 1, body);
    Function& bf = m.functions[bwd];
    bf.val_to_adj_cell.assign(m.types.size(), kNone);
    bf.val_to_adj_cell[y.v] = 0;
    bf.adj_cell_offset = {0};
    bf.n_adj_cells = 2;
    bf.n_adj = 8;
    bf.n_adj_entry = 8;
    bf.comp_cell = {1, kNone};
    bf.adj_cell_offset = {0, 4};
    expect_invalid(
        m, IrStage::Core,
        "compensated update does not hide uncompensated update in loop",
        "kRequiresCompensatedAdjoint violation");
  }
}

void test_call_kernel_and_adj_mode_checks() {
  // CallKernel n_in != site.n_in.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId y = b.new_value(Type::scalar());
    KernelSite s;
    s.n_in = 2;
    const uint32_t sid = b.add_site(std::move(s));
    b.emit(OpKind::CallKernel, static_cast<uint16_t>(KernelCall::Forward), {x},
           {y}, sid);
    m.functions[fn].results = {y};
    expect_invalid(m, IrStage::High, "CallKernel n_in mismatch rejected",
                   "!= site.n_in");
  }
  // Backward CallKernel with n_fwd_in > 8 rejected without shift UB.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    std::vector<ValueId> ops;
    for (int i = 0; i < 18; ++i) ops.push_back(b.param(Type::scalar()));
    KernelSite s;
    const uint32_t sid = b.add_site(std::move(s));
    b.emit(OpKind::CallKernel, static_cast<uint16_t>(KernelCall::BackwardPop),
           ops, {}, sid, /*law=*/9, kEffect);
    expect_invalid(m, IrStage::Core, "backward CallKernel law > 8 rejected",
                   "exceeds adjoint_mask width");
  }
  // Empty Broadcast and Reshape pullbacks emit AdjAccum::Whole with a
  // zero-length seed (scalar dst / vec(0) seed, and vec(0) / vec(0)).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    ValueId s_dst = b.param(Type::scalar());
    ValueId empty_seed = b.param(Type::vec(0));
    ValueId v_dst = b.param(Type::vec(0));
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::Whole),
           {s_dst, empty_seed}, {}, 0, 0, kEffect);
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::Whole),
           {v_dst, empty_seed}, {}, 0, 0, kEffect);
    Function& f = m.functions[fn];
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.val_to_adj_cell[s_dst.v] = 0;
    f.val_to_adj_cell[v_dst.v] = 1;
    f.adj_cell_offset = {0, 1};
    f.n_adj_cells = 2;
    f.n_adj = 1;
    f.n_adj_entry = 1;
    expect_valid(m, IrStage::Core, "zero-length AdjAccum::Whole accepted");
  }
  // AdjAccum::Slice out of source bounds & DotRule wrong arity.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    ValueId dst = b.param(Type::vec(3));
    ValueId src = b.param(Type::vec(4));
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::Slice), {dst, src},
           {}, /*aux=*/2, 0, kEffect);
    Function& f = m.functions[fn];
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.val_to_adj_cell[dst.v] = 0;
    f.adj_cell_offset = {0};
    f.n_adj_cells = 1;
    f.n_adj = 3;
    expect_invalid(m, IrStage::Core, "AdjAccum::Slice OOB rejected",
                   "AdjAccum::Slice range out of source bounds");
  }
  // Zero-length AdjAccum::Slice (empty Concat operand) accepted when aux <= ls.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    ValueId dst = b.param(Type::vec(0));
    ValueId src = b.param(Type::vec(4));
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::Slice), {dst, src},
           {}, /*aux=*/2, 0, kEffect);
    Function& f = m.functions[fn];
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.val_to_adj_cell[dst.v] = 0;
    f.adj_cell_offset = {0};
    f.n_adj_cells = 1;
    f.n_adj = 0;
    expect_valid(m, IrStage::Core, "zero-length AdjAccum::Slice accepted");
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    ValueId dst = b.param(Type::vec(0));
    ValueId src = b.param(Type::vec(4));
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::Slice), {dst, src},
           {}, /*aux=*/5, 0, kEffect);
    Function& f = m.functions[fn];
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.val_to_adj_cell[dst.v] = 0;
    f.adj_cell_offset = {0};
    f.n_adj_cells = 1;
    f.n_adj = 0;
    expect_invalid(m, IrStage::Core,
                   "zero-length AdjAccum::Slice with aux > ls rejected",
                   "AdjAccum::Slice range out of source bounds");
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    ValueId dst = b.param(Type::scalar());
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::DotRule), {dst}, {},
           0, 0, kEffect);
    Function& f = m.functions[fn];
    f.val_to_adj_cell.assign(m.types.size(), kNone);
    f.val_to_adj_cell[dst.v] = 0;
    f.adj_cell_offset = {0};
    f.n_adj_cells = 1;
    f.n_adj = 1;
    expect_invalid(m, IrStage::Core, "AdjAccum::DotRule bad arity rejected",
                   "AdjAccum::DotRule n_in=1, expected 7");
  }
}

void test_tape_pairing_checks() {
  // Fwd pushes 3 f64s, Bwd pops 2 f64s.
  {
    Module m;
    Builder b(m);
    const uint32_t fwd = b.begin_function(FunctionRole::Fwd);
    ValueId v3 = b.param(Type::vec(3));
    b.emit(OpKind::TapePushF64, 0, {v3}, {}, 0, 0, kEffect);
    m.functions[fwd].results = {v3};
    const uint32_t bwd = b.begin_function(FunctionRole::Bwd);
    ValueId v2 = b.new_value(Type::vec(2));
    b.emit(OpKind::TapePopF64, 0, {}, {v2}, 0, 0, kEffect);
    expect_invalid(m, IrStage::Core, "tape f64 push/pop mismatch rejected",
                   "tape f64 length mismatch");
  }
  // Fwd pushes Bit, Bwd pops Trip.
  {
    Module m;
    Builder b(m);
    const uint32_t fwd = b.begin_function(FunctionRole::Fwd);
    ValueId cond = b.param(Type::scalar(Elem::I1));
    ValueId x = b.param(Type::scalar());
    const RegionId rt{static_cast<uint32_t>(m.regions.size())};
    m.regions.emplace_back();
    const RegionId re{static_cast<uint32_t>(m.regions.size())};
    m.regions.emplace_back();
    b.set_region(rt);
    b.emit(OpKind::Yield, 0, {}, {});
    b.set_region(re);
    b.emit(OpKind::Yield, 0, {}, {});
    b.set_region(m.functions[fwd].body);
    b.emit(OpKind::If, 0, {cond}, {}, 0, kIfPushBit, 0, 2, rt);
    m.functions[fwd].results = {x};
    const uint32_t bwd = b.begin_function(FunctionRole::Bwd);
    ValueId t = b.new_value(Type::scalar(Elem::I32));
    b.emit(OpKind::TapePopTrip, 0, {}, {t}, 0, 0, kEffect);
    expect_invalid(m, IrStage::Core, "tape bit vs trip mismatch rejected",
                   "tape event count mismatch");
  }
  // Independent tape stacks: pushing F64 then Bit and popping F64 then Bit
  // must pass in both Fwd/Bwd and FwdBwd.
  {
    Module m;
    Builder b(m);
    const uint32_t fwd = b.begin_function(FunctionRole::Fwd);
    ValueId v2 = b.param(Type::vec(2));
    ValueId bit = b.param(Type::scalar(Elem::I1));
    b.emit(OpKind::TapePushF64, 0, {v2}, {}, 0, 0, kEffect);
    b.emit(OpKind::TapePushBit, 0, {bit}, {}, 0, 0, kEffect);
    m.functions[fwd].results = {v2};
    const uint32_t bwd = b.begin_function(FunctionRole::Bwd);
    ValueId p2 = b.new_value(Type::vec(2));
    ValueId pbit = b.new_value(Type::scalar(Elem::I1));
    b.emit(OpKind::TapePopF64, 0, {}, {p2}, 0, 0, kEffect);
    b.emit(OpKind::TapePopBit, 0, {}, {pbit}, 0, 0, kEffect);
    expect_valid(m, IrStage::Core,
                 "Fwd/Bwd independent F64 and Bit tape stacks accepted");
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::FwdBwd);
    ValueId v2 = b.param(Type::vec(2));
    ValueId bit = b.param(Type::scalar(Elem::I1));
    b.emit(OpKind::TapePushF64, 0, {v2}, {}, 0, 0, kEffect);
    b.emit(OpKind::TapePushBit, 0, {bit}, {}, 0, 0, kEffect);
    ValueId p2 = b.new_value(Type::vec(2));
    ValueId pbit = b.new_value(Type::scalar(Elem::I1));
    b.emit(OpKind::TapePopF64, 0, {}, {p2}, 0, 0, kEffect);
    b.emit(OpKind::TapePopBit, 0, {}, {pbit}, 0, 0, kEffect);
    m.functions[fn].results = {v2};
    expect_valid(m, IrStage::Core,
                 "FwdBwd independent F64 and Bit tape stacks accepted");
  }
}

void test_storage_layout_and_copy_alias_checks() {
  // storage_of cycle.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId y = b.new_value(Type::scalar());
    b.emit(OpKind::Unary, static_cast<uint16_t>(UnaryOp::Neg), {x}, {y});
    m.functions[fn].results = {y};
    m.storage_of = {y.v, x.v};
    m.val_offset = {0, 0};
    m.n_vals = 1;
    expect_invalid(m, IrStage::Core, "storage_of cycle rejected",
                   "storage_of cycle");
  }
  // Distinct storage roots with overlapping slots.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::vec(3));
    ValueId y = b.new_value(Type::vec(3));
    b.emit(OpKind::Unary, static_cast<uint16_t>(UnaryOp::Neg), {x}, {y});
    m.functions[fn].results = {y};
    m.storage_of = {x.v, y.v};
    m.val_offset = {0, 2};
    m.n_vals = 5;
    expect_invalid(m, IrStage::Core, "overlapping storage roots rejected",
                   "overlapping slots");
  }
  // Live value sharing storage with later def.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId x = b.param(Type::scalar());
    ValueId a = b.new_value(Type::scalar());
    ValueId c = b.new_value(Type::scalar());
    ValueId out = b.new_value(Type::scalar());
    b.emit(OpKind::Unary, static_cast<uint16_t>(UnaryOp::Neg), {x}, {a});
    b.emit(OpKind::Unary, static_cast<uint16_t>(UnaryOp::Exp), {x}, {c});
    b.emit(OpKind::Binary, static_cast<uint16_t>(BinaryOp::Add), {a, c}, {out});
    m.functions[fn].results = {out};
    m.storage_of = {x.v, a.v, a.v, out.v};
    m.val_offset = {0, 1, 1, 2};
    m.n_vals = 3;
    expect_invalid(m, IrStage::Core, "storage liveness conflict rejected",
                   "storage liveness conflict");
  }
  // If join copy-group aliasing: dst[0] overlaps later src[1].
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId cond = b.param(Type::scalar(Elem::I1));
    ValueId s0 = b.param(Type::scalar());
    ValueId s1 = b.param(Type::scalar());
    ValueId d0 = b.new_value(Type::scalar());
    ValueId d1 = b.new_value(Type::scalar());
    const RegionId rt{static_cast<uint32_t>(m.regions.size())};
    m.regions.emplace_back();
    const RegionId re{static_cast<uint32_t>(m.regions.size())};
    m.regions.emplace_back();
    b.set_region(rt);
    b.emit(OpKind::Yield, 0, {s0, s1}, {});
    b.set_region(re);
    b.emit(OpKind::Yield, 0, {s0, s1}, {});
    b.set_region(m.functions[fn].body);
    b.emit(OpKind::If, 0, {cond}, {d0, d1}, 0, 0, 0, 2, rt);
    m.functions[fn].results = {d0, d1};
    // d0 aliases s1 (slot 2), while s0 is slot 1, so copying d0 = s0
    // overwrites s1 before d1 = s1 reads it!
    m.storage_of = {cond.v, s0.v, s1.v, s1.v, d1.v};
    m.val_offset = {0, 1, 2, 2, 3};
    m.n_vals = 4;
    expect_invalid(m, IrStage::Core, "If copy-group aliasing rejected",
                   "copy aliasing");
  }
  // For back-edge Yield runs as a parallel copy in both interpreter and JIT,
  // so swapping carried loop args must be accepted at Core stage.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId lo = b.param(Type::scalar(Elem::I32));
    ValueId hi = b.param(Type::scalar(Elem::I32));
    ValueId init0 = b.param(Type::scalar());
    ValueId init1 = b.param(Type::scalar());
    ValueId out0 = b.new_value(Type::scalar());
    ValueId out1 = b.new_value(Type::scalar());
    const RegionId body{static_cast<uint32_t>(m.regions.size())};
    m.regions.emplace_back();
    ValueId iv = b.new_value(Type::scalar(Elem::I32));
    ValueId a = b.new_value(Type::scalar());
    ValueId c = b.new_value(Type::scalar());
    m.regions[body.v].args = {iv, a, c};
    b.set_region(body);
    b.emit(OpKind::Yield, 0, {c, a}, {});
    b.set_region(m.functions[fn].body);
    b.emit(OpKind::For, 0, {lo, hi, init0, init1}, {out0, out1}, 0, 0, 0, 1,
           body);
    m.functions[fn].results = {out0, out1};
    m.storage_of = {lo.v,   hi.v, init0.v, init1.v, out0.v,
                    out1.v, iv.v, a.v,     c.v};
    m.val_offset = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    m.n_vals = 9;
    expect_valid(m, IrStage::Core, "For back-edge swap accepted");
  }
  // Bwd-local value sharing storage with a Fwd value must not be treated as
  // cross-function live across Fwd.
  {
    Module m;
    Builder b(m);
    const uint32_t fwd = b.begin_function(FunctionRole::Fwd);
    ValueId x = b.param(Type::scalar());
    ValueId y = b.new_value(Type::scalar());
    b.emit(OpKind::Unary, static_cast<uint16_t>(UnaryOp::Neg), {x}, {y});
    m.functions[fwd].results = {y};
    const uint32_t bwd = b.begin_function(FunctionRole::Bwd);
    ValueId blocal = b.new_value(Type::scalar());
    ValueId bcopy = b.new_value(Type::scalar());
    b.emit(OpKind::Const, 0, {}, {blocal}, 0);
    b.emit(OpKind::Unary, static_cast<uint16_t>(UnaryOp::Neg), {blocal},
           {bcopy});
    m.pool = {1.0};
    m.functions[bwd].results = {bcopy};
    // Fwd's y and Bwd's blocal share slot 1 (different functions, not live
    // across Fwd); Bwd does not read any non-Bwd value at runtime.
    m.storage_of = {x.v, y.v, y.v, bcopy.v};
    m.val_offset = {0, 1, 1, 2};
    m.n_vals = 3;
    expect_valid(m, IrStage::Core,
                 "Bwd-local value excluded from Fwd cross_fn_live");
  }
}

void test_zero_length_for_carry_and_entry_cell() {
  // Zero-length vector carried through a 0-trip loop without pre-AD passes
  // (as in rbioacc_odetk with optimize_ir=false) must emit AdjZero rather than
  // an illegal 0-length AdjAccum::Assign, and pass_optimize_adj_zeroing must
  // keep zero-length entry cells at offset == old_entry initialized.
  for (bool joint : {true, false}) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    ValueId p = b.param(Type::scalar());
    ValueId z = b.param(Type::vec(0));
    b.target_add(b.unary(UnaryOp::Square, p));
    auto outs = b.for_loop(b.constant_i32(0), b.constant_i32(-1), {z},
                           [&](ValueId i, const std::vector<ValueId>& carries) {
                             ValueId elem = b.extract(z, {i});
                             ValueId next = b.insert(carries[0], {i}, elem);
                             return std::vector<ValueId>{next};
                           });
    b.target_add(b.reduce(ReduceOp::Sum, outs[0]));
    expect_valid(m, IrStage::High,
                 joint ? "zero_len_carry: initial IR valid (joint)"
                       : "zero_len_carry: initial IR valid (split)");
    AdOptions ad_opt;
    ad_opt.joint = joint;
    (void)build_reverse_ad(m, fn, ad_opt);
    expect_valid(m, IrStage::PostAD,
                 joint ? "zero_len_carry: PostAD valid (joint)"
                       : "zero_len_carry: PostAD valid (split)");
  }
}

void test_poison_scratch_catches_uninit_and_passes_clean() {
  // Verify the poison bit pattern is a quiet NaN as double and nonzero as
  // int32/int64.
  double pd = 0.0;
  std::memcpy(&pd, &stanli::kPoisonU64, sizeof(double));
  expect(std::isnan(pd), "poison_scratch: kPoisonU64 is NaN");
  int64_t pi64 = 0;
  std::memcpy(&pi64, &stanli::kPoisonU64, sizeof(int64_t));
  expect(pi64 != 0, "poison_scratch: kPoisonU64 nonzero as i64");
  int32_t pi32[2] = {0, 0};
  std::memcpy(pi32, &stanli::kPoisonU64, sizeof(pi32));
  expect(pi32[0] != 0 && pi32[1] != 0,
         "poison_scratch: kPoisonU64 nonzero as both i32 halves");

  const bool enabled = stanli::poison_scratch_enabled();

  // ScratchArena: alloc returns poisoned bytes; alloc_zero still zeros.
  {
    stanli::ScratchArena arena;
    unsigned char* raw = arena.alloc<unsigned char>(16);
    int64_t* z = arena.alloc_zero<int64_t>(4);
    bool all_zero = true;
    for (int i = 0; i < 4; ++i) all_zero = all_zero && (z[i] == 0);
    expect(all_zero, "poison_scratch: ScratchArena::alloc_zero zeros");
    if (enabled) {
      bool all_cd = true;
      for (int i = 0; i < 16; ++i)
        all_cd = all_cd && (raw[i] == stanli::kPoisonByte);
      expect(all_cd, "poison_scratch: ScratchArena::alloc poisons with 0xCD");
    }
  }

  // TapeArena: grow, reset after pops bring top back to 0, and
  // tape_alloc_scratch reuse all poison f64, bits, and trips.
  {
    TapeArena tape;
    const double d = 1.25;
    tape.push_f64(&d, 1);
    tape.push_bit(true);
    tape.push_trip(7);
    // Simulate a normal single-sweep backward popping every stack back to 0.
    tape.f64_top = 0;
    tape.bit_top = 0;
    tape.trip_top = 0;
    tape.reset();
    if (enabled) {
      uint64_t bits_f64 = 0;
      std::memcpy(&bits_f64, tape.f64, sizeof(uint64_t));
      expect(bits_f64 == stanli::kPoisonU64,
             "poison_scratch: TapeArena::reset poisons f64 after pop to 0");
      const unsigned char* bptr =
          reinterpret_cast<const unsigned char*>(tape.bits);
      expect(bptr[0] == stanli::kPoisonByte,
             "poison_scratch: TapeArena::reset poisons bits after pop to 0");
      uint64_t bits_trip = 0;
      std::memcpy(&bits_trip, tape.trips, sizeof(uint64_t));
      expect(bits_trip == stanli::kPoisonU64,
             "poison_scratch: TapeArena::reset poisons trips after pop to 0");
    }
    int64_t pad = 0;
    double* s1 = tape_alloc_scratch(tape, 4, pad);
    for (int i = 0; i < 4; ++i) s1[i] = 42.0 + i;
    tape_commit_scratch(tape, 0, 4, pad, false);
    double* s2 = tape_alloc_scratch(tape, 4, pad);
    if (enabled) {
      bool all_poison = true;
      for (int i = 0; i < 4; ++i) {
        uint64_t bits = 0;
        std::memcpy(&bits, s2 + i, sizeof(uint64_t));
        all_poison = all_poison && (bits == stanli::kPoisonU64);
      }
      expect(all_poison,
             "poison_scratch: tape_alloc_scratch poisons reused storage");
    }
  }

  // write_array output poisoning must be sized from wa_fn_, not n_results()
  // (which selects the AD / log_prob function when present).
  {
    Module m;
    Builder b(m);
    const uint32_t lp_fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x_lp = b.param(Type::scalar());
    const ValueId v8 = b.constant_vec(std::vector<double>(8, 1.0));
    b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                          b.binary(BinaryOp::Mul, x_lp, x_lp)));
    m.functions[lp_fn].results = {v8};
    const uint32_t wa_fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId x_wa = b.param(Type::scalar());
    const ValueId r0 = b.binary(BinaryOp::Mul, x_wa, b.constant(2.0));
    const ValueId r1 = b.binary(BinaryOp::Add, x_wa, b.constant(3.0));
    m.functions[wa_fn].results = {r0, r1};
    AdOptions ad_opt;
    ad_opt.joint = true;
    const AdResult ad = build_reverse_ad(m, lp_fn, ad_opt);
    lower_to_core(m);
    InterpRunner interp(m, ad, lp_fn, wa_fn);
    expect(interp.n_results() == 8,
           "poison_scratch: AD/lp function reports 8 results");
    double param = 5.0;
    double out[3] = {111.0, 222.0, 777.0};
    interp.write_array(&param, out);
    expect(out[0] == 10.0 && out[1] == 8.0 && out[2] == 777.0,
           "poison_scratch: write_array sizes poisoning from wa_fn_ only");
  }

  // Partially overlapping seeds/grad in reverse() must still read intact
  // seeds before poisoning grad (both interpreter and JIT).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::vec(2));
    const ValueId y = b.unary(UnaryOp::Exp, x);
    m.functions[fn].results = {y};
    AdOptions ad_opt;
    ad_opt.joint = false;
    const AdResult ad = build_reverse_ad(m, fn, ad_opt);
    lower_to_core(m);
    InterpRunner interp(m, ad, fn);
    const double xval[2] = {0.0, 0.0};
    (void)interp.forward(xval);
    double buf[3] = {2.0, 3.0, 0.0};
    interp.reverse(buf, 0.0, buf + 1);
    expect(
        buf[1] == 2.0 && buf[2] == 3.0,
        "poison_scratch: reverse handles partial seed/grad overlap (interp)");
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      pol.count_runs = true;
      JitEntries ent;
      ent.fwd = ad.fwd_fn;
      ent.bwd = ad.bwd_fn;
      auto jit = JitRunner::compile(m, ent, pol, "poison_overlap");
      expect(jit && jit->compiled(),
             "poison_scratch: overlap test jit compiles");
      interp.set_jit(jit);
      (void)interp.forward(xval);
      buf[0] = 2.0;
      buf[1] = 3.0;
      buf[2] = 0.0;
      interp.reverse(buf, 0.0, buf + 1);
      expect(buf[1] == 2.0 && buf[2] == 3.0,
             "poison_scratch: reverse handles partial seed/grad overlap (jit)");
    }
  }

  // Clean model with a branch-local vector passes identically under
  // interpreter and JIT when poisoned, and untaken cells beyond n_adj_entry
  // hold kPoisonU64 instead of stale values.
  {
    Module m;
    Builder b(m);
    ValueId branch_v;
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(64));
    const ValueId flag = b.param(Type::scalar());
    const auto r = b.if_else(
        b.cmp(CmpOp::Gt, flag, b.constant(0.0)),
        [&] {
          branch_v = b.unary(UnaryOp::Exp, x);
          return std::vector<ValueId>{b.reduce(ReduceOp::Sum, branch_v)};
        },
        [&] {
          return std::vector<ValueId>{b.binary(BinaryOp::Mul, flag, flag)};
        });
    b.target_add(r[0]);
    AdOptions ad_opt;
    ad_opt.joint = true;
    const AdResult ad = build_reverse_ad(m, fn, ad_opt);
    lower_to_core(m);
    const Function& jf = m.functions[ad.fwdbwd_fn];
    const uint32_t cv = jf.val_to_adj_cell[branch_v.v];
    InterpRunner interp(m, ad, fn);
    std::vector<double> x_untaken(65, 0.1);
    x_untaken[64] = -1.5;
    std::vector<double> grad(65, 999.0);
    double lp = interp.gradient(x_untaken.data(), 1.0, grad.data());
    expect(std::fabs(lp - 2.25) < 1e-13 && std::fabs(grad[64] - (-3.0)) < 1e-13,
           "poison_scratch: clean model interp exact");
    const auto check_branch_poisoned = [&](const char* label) {
      if (!enabled || cv == kNone) return;
      const int64_t off = jf.adj_cell_offset[cv];
      if (off < jf.n_adj_entry) return;
      interp.frame().adj[off] = 42.0;
      (void)interp.gradient(x_untaken.data(), 1.0, grad.data());
      uint64_t got_bits = 0;
      std::memcpy(&got_bits, interp.frame().adj + off, sizeof(uint64_t));
      expect(got_bits == stanli::kPoisonU64, label);
    };
    check_branch_poisoned(
        "poison_scratch: InterpRunner poisons adj beyond n_adj_entry");
    if (jit_available()) {
      JitPolicy pol;
      pol.mode = JitMode::Force;
      pol.count_runs = true;
      JitEntries ent;
      ent.fwd = ad.fwdbwd_fn;
      auto jit = JitRunner::compile(m, ent, pol, "poison_clean");
      expect(jit && jit->compiled(),
             "poison_scratch: clean model jit compiles");
      interp.set_jit(jit);
      std::fill(grad.begin(), grad.end(), 999.0);
      lp = interp.gradient(x_untaken.data(), 1.0, grad.data());
      expect(
          std::fabs(lp - 2.25) < 1e-13 && std::fabs(grad[64] - (-3.0)) < 1e-13,
          "poison_scratch: clean model jit exact");
      check_branch_poisoned(
          "poison_scratch: JIT poisons adj beyond n_adj_entry");
    }
  }

  // Verify the poison catches an intentionally missing AdjZero at the IR
  // level (verifier rejects it) AND at the buffer level (uninitialized adj
  // slot carries kPoisonU64 / NaN instead of stale 0.0).
  if (enabled) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                          b.binary(BinaryOp::Mul, x, x)));
    AdOptions ad_opt;
    ad_opt.joint = true;
    const AdResult ad = build_reverse_ad(m, fn, ad_opt);
    lower_to_core(m);
    Function& jf = m.functions[ad.fwdbwd_fn];
    jf.n_adj_entry = 0;
    Region& body = m.region(jf.body);
    std::vector<OpId> kept;
    for (OpId oi : body.ops) {
      if (m.op(oi).kind != OpKind::AdjZero) kept.push_back(oi);
    }
    body.ops = std::move(kept);
    VerifyError err;
    expect(!verify_module(m, IrStage::Core, &err),
           "poison_scratch: verifier rejects missing AdjZero");
  }
}

void test_op_effects_and_callee_effects() {
  // Pure mutually recursive UDFs terminate cleanly with no side effects.
  {
    Module m;
    Builder b(m);
    const uint32_t fa = b.begin_function(FunctionRole::LogProb);
    const ValueId xa = b.param(Type::scalar());
    m.functions[fa].callable_udf = true;
    const uint32_t fb = b.begin_function(FunctionRole::LogProb);
    const ValueId xb = b.param(Type::scalar());
    m.functions[fb].callable_udf = true;

    b.set_region(m.functions[fa].body);
    const ValueId ya = b.new_value(Type::scalar());
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward), {xa},
           {ya}, fb, 0, kEffect | kMayThrow);
    b.set_results({ya});

    b.set_region(m.functions[fb].body);
    const ValueId yb = b.new_value(Type::scalar());
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward), {xb},
           {yb}, fa, 0, kEffect | kMayThrow);
    b.set_results({yb});

    const uint16_t eff_a = callee_effects(m, fa);
    const uint16_t eff_b = callee_effects(m, fb);
    expect((eff_a & kEffSideEffect) == 0 && (eff_b & kEffSideEffect) == 0,
           "pure mutual recursion has no kEffSideEffect");
    expect((eff_a & (kEffTargetAdd | kEffRng | kEffCustomVjp)) == 0,
           "pure mutual recursion has no TargetAdd/Rng/CustomVjp");
    expect((eff_a & kEffMayThrow) != 0,
           "CallUdf propagates kEffMayThrow across mutual recursion");
  }

  // Transitive TargetAdd inside a recursive callee propagates via op_effects
  // and is rejected inside a CustomVjp pullback by the verifier.
  {
    Module m;
    Builder b(m);
    const uint32_t helper = b.begin_function(FunctionRole::LogProb);
    const ValueId hx = b.param(Type::scalar());
    m.functions[helper].callable_udf = true;
    b.target_add(hx);
    b.set_results({hx});

    const uint32_t caller = b.begin_function(FunctionRole::LogProb);
    const ValueId cx = b.param(Type::scalar());
    m.functions[caller].callable_udf = true;
    const ValueId cy = b.new_value(Type::scalar());
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward), {cx},
           {cy}, helper, 0, kEffect | kMayThrow);
    b.set_results({cy});

    const OpId call_op = m.region(m.functions[caller].body).ops.back();
    const uint16_t eff = op_effects(m, call_op);
    expect((eff & kEffTargetAdd) != 0 && (eff & kEffSideEffect) != 0,
           "op_effects propagates TargetAdd and SideEffect through CallUdf");

    build_custom_vjp(m, [&](Builder& bb, ValueId, ValueId dy) {
      const ValueId dx = bb.new_value(Type::scalar());
      bb.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward),
              {dy}, {dx}, caller, 0, kEffect | kMayThrow);
    });
    expect_invalid(m, IrStage::High,
                   "CustomVjp pullback calling TargetAdd UDF rejected",
                   "CustomVjp pullback cannot hold CallUdf");
  }

  // CallUdfMode::Backward resolves udf_bwd_fn rather than the pure primal.
  {
    Module m;
    Builder b(m);
    const uint32_t fwd = b.begin_function(FunctionRole::LogProb);
    const ValueId fx = b.param(Type::scalar());
    m.functions[fwd].callable_udf = true;
    b.set_results({fx});

    const uint32_t bwd = b.begin_function(FunctionRole::Bwd);
    const ValueId bx = b.param(Type::scalar());
    b.emit(OpKind::TapePopF64, 0, {}, {b.new_value(Type::scalar())}, 0, 0,
           kEffect);
    b.emit(OpKind::AdjZero, 0, {bx}, {}, 0, 0, kEffect);
    m.functions[fwd].udf_bwd_fn = bwd;

    const uint32_t root = b.begin_function(FunctionRole::Bwd);
    const ValueId rx = b.param(Type::scalar());
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Backward), {rx},
           {}, fwd, 0, kEffect | kMayThrow);
    const OpId bwd_call = m.region(m.functions[root].body).ops.back();
    const uint16_t op_eff = op_effects(m, bwd_call);
    const uint16_t fn_eff = callee_effects(m, root);
    expect((op_eff & (kEffReadsTape | kEffWritesAdj)) ==
               (kEffReadsTape | kEffWritesAdj),
           "op_effects follows udf_bwd_fn for CallUdfMode::Backward");
    expect((fn_eff & (kEffReadsTape | kEffWritesAdj)) ==
               (kEffReadsTape | kEffWritesAdj),
           "callee_effects follows udf_bwd_fn for CallUdfMode::Backward");
  }
}

void test_core_contracts() {
  // 1. AdjModeSchema SSOT: supports_overwrite, arity bounds, and
  //    adj_writes_mask ⊆ adj_cell_mask across all AdjModes and flag combos.
  for (size_t i = 0; i < kAdjModeCount; ++i) {
    const AdjMode mode = static_cast<AdjMode>(i);
    const AdjModeSchema& sc = kAdjModeSchemas[i];
    expect(sc.min_in >= 1 && sc.min_in <= sc.max_in,
           "AdjModeSchema arity bounds sane", adj_mode_name(mode));
    if (mode == AdjMode::UnaryRule || mode == AdjMode::BinaryRule) {
      expect(!sc.supports_overwrite,
             "AdjModeSchema.supports_overwrite false for op-dependent AdjMode");
    } else {
      expect(sc.supports_overwrite == adj_supports_overwrite(mode, 0),
             "AdjModeSchema.supports_overwrite matches adj_supports_overwrite",
             adj_mode_name(mode));
    }
    for (uint32_t act_bits = 0; act_bits < 8; ++act_bits) {
      for (uint8_t law = 0; law < 4; ++law) {
        const uint32_t aux = act_bits << 16;
        const uint8_t wm = adj_writes_mask(mode, aux, law);
        const uint8_t cm = adj_cell_mask(mode, aux, law);
        expect((wm & ~cm) == 0,
               "AdjModeSchema adj_writes_mask subset of adj_cell_mask",
               adj_mode_name(mode));
        Op fake;
        fake.kind = OpKind::AdjAccum;
        fake.sub = static_cast<uint16_t>(mode);
        fake.aux = aux;
        fake.law = law;
        for (int k = 0; k < 8; ++k) {
          expect(adj_writes(fake, k) == (((wm >> k) & 1u) != 0),
                 "adj_writes matches adj_writes_mask", adj_mode_name(mode));
          expect(is_cell_operand(fake, k) == (((cm >> k) & 1u) != 0),
                 "is_cell_operand matches adj_cell_mask", adj_mode_name(mode));
        }
      }
    }
  }
  for (AdjMode m :
       {AdjMode::Assign, AdjMode::Index, AdjMode::Scatter, AdjMode::GatherFrom,
        AdjMode::InsertPull, AdjMode::SelectRoute, AdjMode::ReduceRule}) {
    expect(adj_supports_overwrite(m, 0) &&
               kAdjModeSchemas[static_cast<size_t>(m)].supports_overwrite,
           "fixed AdjMode supports overwrite", adj_mode_name(m));
  }
  expect(!adj_supports_overwrite(AdjMode::Count_, 0),
         "AdjMode::Count_ does not support overwrite");
  expect(!adj_supports_overwrite(static_cast<AdjMode>(kAdjModeCount + 1), 0),
         "out-of-range AdjMode does not support overwrite");
  // TapeChannel push/pop/read SSOT mapping.
  expect(tape_push_op(TapeChannel::F64) == OpKind::TapePushF64 &&
             tape_pop_op(TapeChannel::F64, false) == OpKind::TapePopF64 &&
             tape_pop_op(TapeChannel::F64, true) == OpKind::TapeReadF64 &&
             tape_push_op(TapeChannel::Bit) == OpKind::TapePushBit &&
             tape_pop_op(TapeChannel::Bit, false) == OpKind::TapePopBit &&
             tape_pop_op(TapeChannel::Bit, true) == OpKind::TapeReadBit &&
             tape_push_op(TapeChannel::Trip) == OpKind::TapePushTrip &&
             tape_pop_op(TapeChannel::Trip, false) == OpKind::TapePopTrip &&
             tape_pop_op(TapeChannel::Trip, true) == OpKind::TapeReadTrip,
         "TapeChannel maps consistently to push/pop/read ops");

  // 2. AdOptions::mode() 3-state contract and invalid combination rejection.
  {
    AdOptions o;
    expect(o.mode() == AdMode::SplitSingle, "default AdMode is SplitSingle");
    o.multi_sweep = true;
    expect(o.mode() == AdMode::SplitMulti, "multi_sweep selects SplitMulti");
    o.multi_sweep = false;
    o.joint = true;
    expect(o.mode() == AdMode::Joint, "joint selects Joint");
    o.multi_sweep = true;
    bool threw = false;
    try {
      (void)o.mode();
    } catch (const std::logic_error&) {
      threw = true;
    }
    expect(threw, "AdOptions::mode() rejects joint && multi_sweep");
  }

  // 3. Builder::Transaction rollback, explicit commit, move, and rollback().
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const size_t ops0 = m.region(m.functions[fn].body).ops.size();
    const size_t vals0 = m.types.size();
    const size_t fns0 = m.functions.size();
    {
      Builder::Transaction tx(b);
      (void)b.unary(UnaryOp::Exp, x);
      (void)b.constant(42.0);
      expect(m.region(m.functions[fn].body).ops.size() > ops0,
             "Transaction observes mutation before rollback");
    }
    expect(m.region(m.functions[fn].body).ops.size() == ops0 &&
               m.types.size() == vals0 && m.functions.size() == fns0,
           "Uncommitted Transaction rolls back on scope exit");
    {
      Builder::Transaction tx1(b);
      (void)b.unary(UnaryOp::Sin, x);
      Builder::Transaction tx2(std::move(tx1));
      tx2.rollback();
      expect(m.region(m.functions[fn].body).ops.size() == ops0 &&
                 m.types.size() == vals0,
             "Moved Transaction rolls back once");
    }
    {
      Builder::Transaction tx(b);
      (void)b.unary(UnaryOp::Cos, x);
      tx.commit();
    }
    expect(m.region(m.functions[fn].body).ops.size() == ops0 + 1,
           "Committed Transaction retains mutations");
  }

  // 4. Builder::allocate_like preserves kMatrixLeaf layout flag.
  {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    const ValueId n = b.constant_i32(4);
    const ValueId mat =
        b.dyn_alloc({n, n}, Elem::F64, DynInitKind::Zero, ValueId{}, true);
    const ValueId vec =
        b.dyn_alloc({n, n}, Elem::F64, DynInitKind::Zero, ValueId{}, false);
    const ValueId mat_like = b.allocate_like(m.type(mat), {n, n});
    const ValueId vec_like = b.allocate_like(m.type(vec), {n, n});
    expect(m.type(mat_like).has(kMatrixLeaf),
           "allocate_like preserves kMatrixLeaf=true");
    expect(!m.type(vec_like).has(kMatrixLeaf),
           "allocate_like preserves kMatrixLeaf=false");
    bool threw_mismatch = false;
    try {
      (void)b.allocate_like(m.type(mat), {n});
    } catch (const std::logic_error&) {
      threw_mismatch = true;
    }
    expect(threw_mismatch, "allocate_like rejects mismatched rank");
  }

  // 5. is_costly_binary_op matches the 6 libm-backed binary ops.
  for (BinaryOp op :
       {BinaryOp::Pow, BinaryOp::Atan2, BinaryOp::Hypot, BinaryOp::LogSumExp,
        BinaryOp::LogDiffExp, BinaryOp::MultiplyLog}) {
    expect(is_costly_binary_op(op), "is_costly_binary_op true for libm op",
           binary_op_name(op));
  }
  for (BinaryOp op : {BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul,
                      BinaryOp::Div, BinaryOp::Fmax}) {
    expect(!is_costly_binary_op(op),
           "is_costly_binary_op false for non-libm op", binary_op_name(op));
  }

  // 6. build_tangent_ir UnaryOp::Sqrt suppresses derivative at y == 0
  //    (matches stanlir_semantics.hpp instead of emitting 0/0 or inf).
  {
    auto m = std::make_shared<Module>();
    Builder b(*m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId y = b.unary(UnaryOp::Sqrt, x);
    b.set_results({y});

    TangentOptions to;
    to.active_params = {0};
    const TangentResult tr = build_tangent_ir(*m, fn, to);
    expect(tr.ok, "Sqrt tangent build succeeds", tr.why);
    if (tr.ok) {
      auto prog = make_program(m, tr.fn_idx, true, false);
      prog->kind = ProgramKind::Callback;
      prog->ins = {LiveIn{"x", 1, true, true}, LiveIn{"dx", 1, false, false}};
      prog->outs = {LiveOut{"dy", 1}};
      StanLirRunner run(prog, false);
      double in0[2] = {0.0, 0.0};
      double in1[2] = {0.0, 1.0};
      double in4[2] = {4.0, 1.0};
      double out0 = -1.0, out1 = -1.0, out4 = -1.0;
      run.callback_forward(in0, &out0);
      run.callback_forward(in1, &out1);
      run.callback_forward(in4, &out4);
      expect(std::isfinite(out0) && out0 == 0.0,
             "Sqrt JVP at x=0, dx=0 is 0.0 (not NaN)");
      expect(std::isfinite(out1) && out1 == 0.0,
             "Sqrt JVP at x=0, dx=1 is 0.0 (matches VJP)");
      expect(std::abs(out4 - 0.25) < 1e-12, "Sqrt JVP at x=4, dx=1 is 0.25");
      double in_nzero[2] = {-0.0, 1.0};
      double in_nan[2] = {std::numeric_limits<double>::quiet_NaN(), 1.0};
      double in_inf[2] = {std::numeric_limits<double>::infinity(), 1.0};
      double out_nzero = -1.0, out_nan = 0.0, out_inf = -1.0;
      run.callback_forward(in_nzero, &out_nzero);
      run.callback_forward(in_nan, &out_nan);
      run.callback_forward(in_inf, &out_inf);
      expect(std::isfinite(out_nzero) && out_nzero == 0.0,
             "Sqrt JVP at x=-0.0, dx=1 is 0.0");
      expect(std::isnan(out_nan), "Sqrt JVP at x=NaN, dx=1 is NaN");
      expect(std::isfinite(out_inf) && out_inf == 0.0,
             "Sqrt JVP at x=+Inf, dx=1 is 0.0");
    }
  }
}

void test_dyn_store_pull_from_cell_contracts() {
  // 1. decode_adj_op_effects records operand-1 cell read for
  //    kDynStorePullFromCell so zero-optimization preserves live AdjZero.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Bwd);
    const ValueId val = b.new_value(Type::scalar(Elem::F64));
    const ValueId buf = b.new_value(Type::dyn_vec(Elem::F64));
    m.functions[fn].val_to_adj_cell.assign(m.types.size(), kNone);
    m.functions[fn].adj_cell_offset = {0, 1};
    m.functions[fn].val_to_adj_cell[val.v] = 0;
    m.functions[fn].val_to_adj_cell[buf.v] = 1;
    m.functions[fn].n_adj_cells = 2;
    m.functions[fn].n_adj = 1 + Type::dyn_vec(Elem::F64).storage_doubles();
    m.functions[fn].comp_cell.assign(2, kNone);
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::DynStorePull),
           {val, buf, b.constant_i32(0)}, {}, 0, kDynStorePullFromCell,
           kEffect);
    const OpId pull_oi = m.region(m.functions[fn].body).ops.back();
    const std::vector<int64_t> cell_len = {
        1, Type::dyn_vec(Elem::F64).storage_doubles()};
    const AdjOpEffects eff =
        decode_adj_op_effects(m, m.functions[fn], cell_len, m.op(pull_oi));
    bool reads_buf = false;
    for (uint32_t c : eff.reads)
      if (c == 1) reads_buf = true;
    expect(reads_buf,
           "decode_adj_op_effects records operand-1 read for "
           "kDynStorePullFromCell");
    // Same op without kDynStorePullFromCell reads an AdjRead snapshot, not
    // operand-1's adjoint cell.
    m.set_op_law(pull_oi, 0);
    const AdjOpEffects eff_snap =
        decode_adj_op_effects(m, m.functions[fn], cell_len, m.op(pull_oi));
    bool reads_buf_snap = false;
    for (uint32_t c : eff_snap.reads)
      if (c == 1) reads_buf_snap = true;
    expect(!reads_buf_snap,
           "decode_adj_op_effects omits operand-1 cell read without "
           "kDynStorePullFromCell");
  }

  // 2. Negative verifier checks: invalid law bit and missing operand-1 cell
  //    in both FwdBwd and Bwd.
  {
    auto make_pull = [](FunctionRole role, uint8_t law, bool give_buf_cell) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(role);
      const ValueId val = b.param(Type::scalar(Elem::F64));
      const ValueId buf =
          b.dyn_alloc({b.constant_i32(2)}, Elem::F64, DynInitKind::Zero);
      m.functions[fn].val_to_adj_cell.assign(m.types.size(), kNone);
      m.functions[fn].val_to_adj_cell[val.v] = 0;
      m.functions[fn].adj_cell_offset = {0};
      m.functions[fn].n_adj_cells = 1;
      m.functions[fn].n_adj = 1;
      if (give_buf_cell) {
        m.functions[fn].val_to_adj_cell[buf.v] = 1;
        m.functions[fn].adj_cell_offset.push_back(1);
        m.functions[fn].n_adj_cells = 2;
        m.functions[fn].n_adj = 1 + Type::dyn_vec(Elem::F64).storage_doubles();
      }
      m.functions[fn].comp_cell.assign(m.functions[fn].n_adj_cells, kNone);
      b.emit(OpKind::AdjZero, 0, {val}, {}, 0, 0, kEffect);
      if (give_buf_cell) b.emit(OpKind::AdjZero, 0, {buf}, {}, 0, 0, kEffect);
      b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::DynStorePull),
             {val, buf, b.constant_i32(0)}, {}, 0, law, kEffect);
      return m;
    };
    expect_invalid(make_pull(FunctionRole::FwdBwd, 0x2, true), IrStage::PostAD,
                   "DynStorePull invalid law bit", "invalid law flags");
    expect_invalid(
        make_pull(FunctionRole::FwdBwd, kDynStorePullFromCell, false),
        IrStage::PostAD, "DynStorePull(FromCell) missing cell in FwdBwd",
        "no valid adjoint cell");
    expect_invalid(make_pull(FunctionRole::Bwd, kDynStorePullFromCell, false),
                   IrStage::PostAD,
                   "DynStorePull(FromCell) missing cell in Bwd",
                   "operand-1 adjoint cell");
    expect_valid(make_pull(FunctionRole::FwdBwd, kDynStorePullFromCell, true),
                 IrStage::PostAD,
                 "DynStorePull(FromCell) valid with operand-1 cell");
  }
}

void test_dyn_materialize_law_contracts() {
  auto make_mat = [](uint8_t law, int src_kind) {
    Module m;
    Builder b(m);
    b.begin_function(FunctionRole::LogProb);
    ValueId src{};
    if (src_kind == 0) {
      src = b.constant_vec({1.0, 2.0});
    } else if (src_kind == 1) {
      src = b.param(Type::vec(2));
    } else if (src_kind == 2) {
      src = b.binary(BinaryOp::Add, b.param(Type::vec(2)),
                     b.constant_vec({1.0, 2.0}));
    } else {
      const ValueId init = b.constant_vec({1.0, 2.0});
      const auto out = b.for_loop(
          b.constant_i32(0), b.constant_i32(1), {init},
          [&](ValueId, const std::vector<ValueId>& c) -> std::vector<ValueId> {
            const ValueId dv = b.dyn_materialize(c[0], Elem::F64);
            const OpId oi{static_cast<uint32_t>(m.num_ops() - 1)};
            m.set_op_law(oi, law);
            b.target_add(b.dyn_load(dv, {b.constant_i32(0)}));
            return {c[0]};
          });
      (void)out;
      return m;
    }
    const ValueId dv = b.dyn_materialize(src, Elem::F64);
    const OpId oi{static_cast<uint32_t>(m.num_ops() - 1)};
    m.set_op_law(oi, law);
    b.target_add(b.dyn_load(dv, {b.constant_i32(0)}));
    return m;
  };
  expect_valid(make_mat(0, 0), IrStage::High, "DynMaterialize law=0 valid");
  expect_valid(make_mat(kDynMaterializeBorrow, 0), IrStage::High,
               "DynMaterialize kDynMaterializeBorrow Const valid");
  expect_valid(make_mat(kDynMaterializeBorrow, 1), IrStage::High,
               "DynMaterialize kDynMaterializeBorrow Arg valid");
  expect_invalid(make_mat(0x2, 0), IrStage::High,
                 "DynMaterialize unknown law bit rejected", "unknown law bits");
  expect_invalid(make_mat(kDynMaterializeBorrow, 2), IrStage::High,
                 "DynMaterialize borrow mutable temp rejected",
                 "must be Arg or Const");
  expect_invalid(make_mat(kDynMaterializeBorrow, 3), IrStage::High,
                 "DynMaterialize borrow loop-carried arg rejected",
                 "must be Arg or Const");
}

void test_stage3_ssot_invariants() {
  // 1. check_block_body_legality rejects make_state != nullptr even when
  //    stateful == false (fixing block_safe_fused_body drift).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    KernelSite ks;
    ks.n_in = 1;
    ks.forward =
        +[](stanli::KernelCtx& ctx) { ctx.out.data[0] = ctx.in[0].data[0]; };
    ks.backward = +[](stanli::KernelCtx& ctx) {
      if (ctx.in_adj[0].data) ctx.in_adj[0].data[0] += ctx.out_adj;
    };
    ks.stateful = false;
    ks.make_state = +[](const stanli::KernelShape&) -> stanli::KernelState* {
      return nullptr;
    };
    ks.may_throw = false;
    const uint32_t sid = b.add_site(ks);
    b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {},
        [&](ValueId, const std::vector<ValueId>&) -> std::vector<ValueId> {
          const ValueId y = b.call_kernel(sid, {x}, {Type::scalar()})[0];
          b.target_add(y);
          return {};
        });
    const OpId loop_oi = m.region(m.functions[fn].body).ops.back();
    const RegionId body = m.op(loop_oi).region_id(0);
    BlockBodyViolation viol;
    expect(!check_block_body_legality(m, body, {}, &viol),
           "check_block_body_legality rejects make_state != nullptr kernel");
    // Forcing kForBlock on High-stage IR must be rejected by the verifier via
    // check_block_body_legality.
    m.or_op_law(loop_oi, kForBlock);
    expect_invalid(m, IrStage::High,
                   "verifier rejects kForBlock with make_state != nullptr",
                   "stateful CallKernel");
    expect(is_chunk_reduce_header_valid(m.op(loop_oi)),
           "is_chunk_reduce_header_valid accepts forward kForBlock n_out=0");
    m.or_op_law(loop_oi, kLoopPushTrip);
    expect(!is_chunk_reduce_header_valid(m.op(loop_oi)),
           "is_chunk_reduce_header_valid rejects kLoopPushTrip");
    // Clear forced flags: mark_block_loops and joint AD must keep kForBlock off
    // a loop whose body has a make_state != nullptr kernel.
    m.set_op_law(loop_oi, 0);
    pass_vectorize_for_interp(m, fn);
    bool any_block_after_pass = false;
    for (OpId oi : m.region(m.functions[fn].body).ops)
      if (m.op(oi).kind == OpKind::For && (m.op(oi).law & kForBlock) != 0)
        any_block_after_pass = true;
    expect(!any_block_after_pass,
           "mark_block_loops refuses kForBlock on make_state kernel");
    AdOptions aopt;
    aopt.joint = true;
    const AdResult ad = build_reverse_ad(m, fn, aopt);
    bool fused_has_block = false;
    for (OpId oi : m.region(m.functions[ad.fwdbwd_fn].body).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::For && (op.law & kForBlock) != 0)
        fused_has_block = true;
    }
    expect(!fused_has_block,
           "joint AD keeps kForBlock off fused body with make_state kernel");
  }

  // 2. inspect_udf_graph cycle-safe mutual recursion and mode/callable checks.
  {
    Module m;
    Builder b(m);
    const uint32_t f0 = b.begin_function(FunctionRole::LogProb);
    m.functions[f0].callable_udf = true;
    const ValueId p0 = b.param(Type::scalar());
    const uint32_t f1 = b.begin_function(FunctionRole::LogProb);
    m.functions[f1].callable_udf = false;
    const ValueId p1 = b.param(Type::scalar());
    // f1 calls f0 (cycle) with kCallUdfLp and emits TargetAdd.
    const ValueId r1 = b.new_value(Type::scalar());
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward), {p1},
           {r1}, f0, kCallUdfLp, kMayThrow);
    b.target_add(r1);
    m.functions[f1].results = {r1};
    // f0 calls f1.
    b.resume_function(f0);
    b.set_region(m.functions[f0].body);
    const ValueId r0 = b.new_value(Type::scalar());
    b.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward), {p0},
           {r0}, f1, 0, kMayThrow);
    m.functions[f0].results = {r0};

    const UdfGraphSummary s = inspect_udf_graph(m, f0);
    expect(!s.has_out_of_range_callee,
           "inspect_udf_graph: valid mutual recursion has no OOB callee");
    expect(s.has_non_callable_udf,
           "inspect_udf_graph: detects transitive non-callable_udf");
    expect(s.has_lp_call, "inspect_udf_graph: detects transitive kCallUdfLp");
    expect((s.effects & kEffTargetAdd) != 0,
           "inspect_udf_graph: detects transitive TargetAdd");
    expect(inspect_udf_graph(m, 999).has_out_of_range_callee,
           "inspect_udf_graph: detects OOB root_fn");
  }

  // 3. build_tangent_ir InvPhi extreme-tail stability (matches
  //    stanlir_semantics.hpp: kSqrtTwoPi * exp(0.5 * y^2)) and CSR
  //    DerivativeGraph multi-step For carry swap.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId p = b.param(Type::scalar());
    const ValueId y = b.unary(UnaryOp::InvPhi, p);
    // Multi-step carry swap: (a, b) starts as (0, 0), iteration 1 sets b = y,
    // iteration 2 swaps a = b, so `a` only becomes active after 2 trips!
    const auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(1),
        {b.constant(0.0), b.constant(0.0)},
        [&](ValueId, const std::vector<ValueId>& c) -> std::vector<ValueId> {
          return {c[1], y};
        });
    b.set_results({out[0]});
    TangentOptions topt;
    topt.active_params = {0};
    const TangentResult tr = build_tangent_ir(m, fn, topt);
    expect(tr.ok, "build_tangent_ir InvPhi + carry-swap succeeded");
    layout_values(m);
    lower_to_core(m);
    expect_valid(m, IrStage::Core, "tangent InvPhi + carry-swap valid");
    InterpRunner runner(m, AdResult{}, kNone, tr.fn_idx);
    // p = 1e-12 -> inv_Phi(p) ~ -7.0345, deriv = sqrt(2*pi) * exp(0.5 * y^2).
    const double pval = 1e-12;
    const double yval = stanli::block_math::inv_Phi_unchecked_scalar(pval);
    const double want = stanli::block_math::kSqrtTwoPi *
                        stanli::block_math::exp_scalar(0.5 * yval * yval);
    const double params[2] = {pval, 1.0};
    double res_v = 0.0;
    runner.write_array(params, &res_v);
    const double rel = std::fabs(res_v - want) / std::max(1.0, std::fabs(want));
    expect(std::isfinite(res_v) && rel < 1e-12,
           "tangent InvPhi extreme-tail & multi-step carry swap exact");
    // Extreme tail where sqrt(2*pi) * exp(0.5 * y^2) alone overflows DBL_MAX:
    // p = 1e-310, d = 1e-310 must stay finite (~0.0265325) and d = 0 -> 0.0.
    const double p_tiny = 1e-310;
    const double y_tiny = stanli::block_math::inv_Phi_unchecked_scalar(p_tiny);
    const double pdf_tiny =
        stanli::block_math::kPhiInvSqrtTwoPi * std::exp(-0.5 * y_tiny * y_tiny);
    const double want_tiny = p_tiny / pdf_tiny;
    const double params_tiny[2] = {p_tiny, p_tiny};
    double res_tiny = 0.0;
    runner.write_array(params_tiny, &res_tiny);
    const double rel_tiny =
        std::fabs(res_tiny - want_tiny) / std::max(1.0, std::fabs(want_tiny));
    expect(std::isfinite(res_tiny) && rel_tiny < 1e-12,
           "tangent InvPhi p=1e-310 d=1e-310 avoids reciprocal-density "
           "overflow");
    const double params_zero[2] = {p_tiny, 0.0};
    double res_zero = 1.0;
    runner.write_array(params_zero, &res_zero);
    expect(res_zero == 0.0,
           "tangent InvPhi p=1e-310 d=0.0 returns 0.0 without NaN");

    // Reverse-mode InvPhi on both interpreter and veclift JIT must match the
    // exact same split-exponent formula bitwise across p = 1e-310 (d = 1e-310
    // and d = 0.0) and p < 8e-311.
    auto mk_rev = []() {
      auto rm = std::make_shared<Module>();
      Builder rb(*rm);
      const uint32_t rfn = rb.begin_function(FunctionRole::Callback);
      const ValueId rp = rb.param(Type::scalar());
      rb.set_results({rb.unary(UnaryOp::InvPhi, rp)});
      auto prog = std::make_shared<StanLirProgram>();
      prog->plain_fn = rfn;
      prog->multi_sweep = true;
      AdOptions aopt;
      aopt.multi_sweep = true;
      prog->ad = build_reverse_ad(*rm, rfn, aopt);
      lower_to_core(*rm);
      prog->module = std::move(rm);
      prog->ins = {LiveIn{"p", 1, true, true}};
      prog->outs = {LiveOut{"y", 1, false}};
      return prog;
    };
    const auto rev_prog = mk_rev();
    expect_valid(*rev_prog->module, IrStage::Core, "reverse InvPhi valid");
    auto bits_eq = [](double a, double b) {
      return std::memcmp(&a, &b, sizeof(double)) == 0;
    };
    InterpRunner interp_rev(*rev_prog->module, rev_prog->ad,
                            rev_prog->plain_fn);
    double out_i = 0.0, grad_i = 0.0;
    interp_rev.callback_forward(&p_tiny, &out_i);
    interp_rev.callback_backward(&p_tiny, &grad_i);
    const double rel_rev =
        std::fabs(grad_i - want_tiny) / std::max(1.0, std::fabs(want_tiny));
    expect(
        std::isfinite(grad_i) && rel_rev < 1e-12 && bits_eq(grad_i, res_tiny),
        "reverse InvPhi p=1e-310 d=1e-310 matches tangent bitwise");
    double zero_seed = 0.0, grad_zero_i = 1.0;
    interp_rev.callback_backward(&zero_seed, &grad_zero_i);
    expect(bits_eq(grad_zero_i, 0.0),
           "reverse InvPhi p=1e-310 d=0.0 returns +0.0 without NaN");
    const double p_under = 1e-311;
    double out_u = 0.0, grad_u_i = 0.0, one_seed = 1.0;
    interp_rev.callback_forward(&p_under, &out_u);
    interp_rev.callback_backward(&one_seed, &grad_u_i);
    expect(std::isinf(out_u) && out_u < 0.0 && std::isinf(grad_u_i) &&
               grad_u_i > 0.0,
           "reverse InvPhi p=1e-311 (<8e-311) clamps to -inf with +inf grad");
    if (jit_available()) {
      JitPolicy jp;
      jp.mode = JitMode::Force;
      jp.min_ops = 1;
      jp.loop_min_ops = 1;
      jp.compile = JitCompile::Inline;
      jp.count_runs = true;
      JitEntries entries;
      entries.fwd = rev_prog->ad.fwd_fn;
      entries.bwd = rev_prog->ad.bwd_fn;
      auto jit = JitRunner::compile(*rev_prog->module, entries, jp,
                                    "inv_phi_rev_extreme_tail");
      expect(jit && jit->compiled(), "reverse InvPhi forced JIT compiled");
      InterpRunner jit_rev(*rev_prog->module, rev_prog->ad, rev_prog->plain_fn);
      jit_rev.set_jit(jit);
      const int64_t before = jit->jit_runs();
      double out_j = 0.0, grad_j = 0.0, grad_zero_j = 1.0, out_uj = 0.0,
             grad_u_j = 0.0;
      jit_rev.callback_forward(&p_tiny, &out_j);
      jit_rev.callback_backward(&p_tiny, &grad_j);
      expect(bits_eq(out_j, out_i) && bits_eq(grad_j, grad_i),
             "reverse InvPhi JIT matches interp bitwise at p=1e-310 d=1e-310");
      jit_rev.callback_backward(&zero_seed, &grad_zero_j);
      expect(bits_eq(grad_zero_j, grad_zero_i),
             "reverse InvPhi JIT p=1e-310 d=0.0 returns +0.0 without NaN");
      jit_rev.callback_forward(&p_under, &out_uj);
      jit_rev.callback_backward(&one_seed, &grad_u_j);
      expect(bits_eq(out_uj, out_u) && bits_eq(grad_u_j, grad_u_i),
             "reverse InvPhi JIT matches interp bitwise at p=1e-311 (<8e-311)");
      expect(jit->jit_runs() >= before + 5,
             "reverse InvPhi JIT executed natively on forward and backward");
    }
  }

  // 3b. Shared solver_kernel_work_elements / solver_kernel_work_ns SSOT.
  {
    const uint16_t solver_ops[] = {stanli::OP_ODE,
                                   stanli::OP_ODE_ADJOINT,
                                   stanli::OP_DAE,
                                   stanli::OP_LAPLACE_MARGINAL,
                                   stanli::OP_LAPLACE_LATENT_SOLVE,
                                   stanli::OP_LAPLACE_LATENT_RNG,
                                   stanli::OP_ALGEBRA_SOLVER,
                                   stanli::OP_QUADRATURE,
                                   stanli::OP_WIENER_LPDF,
                                   stanli::OP_WIENER_PACKED_LPDF};
    for (uint16_t op : solver_ops) {
      const double elems = solver_kernel_work_elements(op);
      const double ns = solver_kernel_work_ns(op);
      expect(elems > 0.0 && ns == elems * kWorkNsPerElement,
             "solver_kernel_work_ns SSOT matches elements * kWorkNsPerElement");
    }
    expect(solver_kernel_work_elements(stanli::OP_ADD) == 0.0 &&
               solver_kernel_work_ns(stanli::OP_MATVEC) == 0.0,
           "non-solver kernels return 0.0 work floor");
  }

  // 4. build_tangent_ir Div & Square overflow/0*Inf edge cases.
  {
    // Div: a / b with b = 1e-309, db = 1.0 must use -(y / b) * db so a=1e-310
    // gives -1e308 (not -Inf) and a=0.0 gives 0.0 (not NaN).
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId a = b.param(Type::scalar());
    const ValueId bb = b.param(Type::scalar());
    b.set_results({b.binary(BinaryOp::Div, a, bb)});
    TangentOptions topt;
    topt.active_params = {0, 1};
    const TangentResult tr = build_tangent_ir(m, fn, topt);
    expect(tr.ok, "build_tangent_ir Div succeeded");
    layout_values(m);
    lower_to_core(m);
    expect_valid(m, IrStage::Core, "tangent Div valid");
    InterpRunner runner(m, AdResult{}, kNone, tr.fn_idx);
    const double p1[4] = {1e-310, 1e-309, 0.0, 1.0};
    double r1 = 0.0;
    runner.write_array(p1, &r1);
    const double want1 = -(1e-310 / 1e-309) / 1e-309;
    expect(
        std::isfinite(r1) && std::fabs(r1 - want1) / std::fabs(want1) < 1e-12,
        "tangent Div a=1e-310 b=1e-309 db=1 avoids intermediate overflow");
    const double p2[4] = {0.0, 1e-309, 0.0, 1.0};
    double r2 = 1.0;
    runner.write_array(p2, &r2);
    expect(r2 == 0.0, "tangent Div a=0 b=1e-309 db=1 returns 0.0 without NaN");
  }
  {
    // Square: x = 1e-200, dx = 1e308 must evaluate (2 * x) * dx = 2e108 (not
    // (dx * 2) * x = Inf).
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::Callback);
    const ValueId x = b.param(Type::scalar());
    b.set_results({b.unary(UnaryOp::Square, x)});
    TangentOptions topt;
    topt.active_params = {0};
    const TangentResult tr = build_tangent_ir(m, fn, topt);
    expect(tr.ok, "build_tangent_ir Square succeeded");
    layout_values(m);
    lower_to_core(m);
    expect_valid(m, IrStage::Core, "tangent Square valid");
    InterpRunner runner(m, AdResult{}, kNone, tr.fn_idx);
    const double p[2] = {1e-200, 1e308};
    double r = 0.0;
    runner.write_array(p, &r);
    const double want = 2.0e108;
    expect(std::isfinite(r) && std::fabs(r - want) / want < 1e-12,
           "tangent Square x=1e-200 dx=1e308 avoids dx*2 overflow");
  }
}

static void test_tape_arena_vm_growth() {
  using namespace stanli::ir::tape_vm;

  // 1. Growth planning & overflow checks.
  {
    const auto expect_bad_alloc = [](auto fn, const char* msg) {
      bool threw = false;
      try {
        fn();
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      expect(threw, msg);
    };
    expect(!tape_is_valid_page_size(0), "tape_vm: rejects 0 page size");
    expect(!tape_is_valid_page_size(32), "tape_vm: rejects <64 page size");
    expect(!tape_is_valid_page_size(96), "tape_vm: rejects non-pow2 page size");
    expect(!tape_is_valid_page_size(4096 + 64),
           "tape_vm: rejects non-pow2 4160 page size");
    expect(tape_is_valid_page_size(4096), "tape_vm: accepts 4 KiB page size");
    expect(tape_is_valid_page_size(16384), "tape_vm: accepts 16 KiB page size");
    expect(tape_is_valid_page_size(65536), "tape_vm: accepts 64 KiB page size");

    expect_bad_alloc([] { (void)tape_plan_f64_grow(0, 0, 4096, true); },
                     "tape_vm: rejects need == 0");
    expect_bad_alloc([] { (void)tape_plan_f64_grow(-1, 64, 4096, true); },
                     "tape_vm: rejects negative cap");
    expect_bad_alloc(
        [] {
          (void)tape_plan_f64_grow(0, std::numeric_limits<int64_t>::max(), 4096,
                                   true);
        },
        "tape_vm: rejects INT64_MAX need");
    expect_bad_alloc(
        [] {
          (void)tape_plan_f64_grow(
              0, std::numeric_limits<int64_t>::max() / 8 + 1, 4096, false);
        },
        "tape_vm: rejects byte-mul overflow");
    expect_bad_alloc(
        [] {
          (void)tape_plan_f64_grow(0, std::numeric_limits<int64_t>::max() / 8,
                                   4096, true);
        },
        "tape_vm: rejects page-rounding overflow");
    expect_bad_alloc(
        [] { (void)tape_plan_f64_grow(0, kVmTapeThresholdDoubles, 0, true); },
        "tape_vm: rejects invalid page size above VM threshold");
    expect_bad_alloc(
        [] { (void)tape_plan_f64_grow(0, kVmTapeThresholdDoubles, 96, true); },
        "tape_vm: rejects non-64B-aligned page size above VM threshold");

    // 2x below 64 MiB, 1.5x at/above 64 MiB, rounded up to page size.
    const TapeGrowPlan p_small = tape_plan_f64_grow(1024, 1500, 16384, true);
    expect(!p_small.vm_new && p_small.new_cap == 2048,
           "tape_vm: 2x heap growth below threshold");
    const TapeGrowPlan p_cross = tape_plan_f64_grow(16384, 32769, 16384, true);
    expect(p_cross.vm_new && p_cross.new_bytes % 16384 == 0 &&
               p_cross.new_cap >= 32769,
           "tape_vm: crosses into page-rounded VM growth");
    const TapeGrowPlan p_15x = tape_plan_f64_grow(
        kTapeFastGrowCapDoubles, kTapeFastGrowCapDoubles + 1, 16384, true);
    expect(p_15x.vm_new && p_15x.new_cap == kTapeFastGrowCapDoubles +
                                                kTapeFastGrowCapDoubles / 2,
           "tape_vm: 1.5x growth at 64 MiB cap");
    const TapeGrowPlan p_sat = tape_plan_f64_grow(
        std::numeric_limits<int64_t>::max() / 8 - 10,
        std::numeric_limits<int64_t>::max() / 8 - 5, 4096, false);
    expect(p_sat.new_cap == std::numeric_limits<int64_t>::max() / 8,
           "tape_vm: saturates growth arithmetic without signed overflow");
  }

  // 2. Failure-injection and exact allocation-tracking tests across every
  //    allocation/remap boundary and page size.
  {
    struct FakeOps {
      struct Alloc {
        bool is_vm = false;
        size_t bytes = 0;
      };
      size_t ps = 4096;
      bool fail_heap_alloc = false;
      bool fail_mmap = false;
      bool misalign_mmap = false;
      bool fail_mremap = false;
      bool fail_remap = false;
      bool wrong_remap_dst = false;
      bool bad_remap_prot = false;
      int fail_munmap_countdown = 0;
      bool use_realloc = false;
      bool fail_realloc = false;
      bool contract_ok = true;

      int heap_alloc_calls = 0;
      int heap_realloc_calls = 0;
      int heap_free_calls = 0;
      int mmap_calls = 0;
      int munmap_calls = 0;
      int mremap_calls = 0;
      int remap_calls = 0;
      int copy_calls = 0;
      int poison_calls = 0;
      size_t last_poison_n = 0;
      void* last_munmap_ptr = nullptr;
      size_t last_munmap_bytes = 0;

      // Return synthetic aligned addresses without touching OS memory.
      uintptr_t next_addr = 0x100000000ULL;
      std::map<uintptr_t, Alloc> live;

      double* seed(bool is_vm, size_t bytes) {
        uintptr_t p = next_addr;
        next_addr += 0x10000000ULL;
        live[p] = {is_vm, bytes};
        return reinterpret_cast<double*>(p);
      }

      size_t page_size() const noexcept { return ps; }
      bool supports_heap_realloc() const noexcept { return use_realloc; }
      void* heap_alloc(size_t bytes) noexcept {
        ++heap_alloc_calls;
        if (bytes == 0) contract_ok = false;
        if (fail_heap_alloc) return nullptr;
        uintptr_t p = next_addr;
        next_addr += 0x10000000ULL;
        live[p] = {false, bytes};
        return reinterpret_cast<void*>(p);
      }
      void* heap_realloc(void* ptr, size_t bytes) noexcept {
        ++heap_realloc_calls;
        auto it = live.find(reinterpret_cast<uintptr_t>(ptr));
        if (it == live.end() || it->second.is_vm || bytes == 0) {
          contract_ok = false;
          return nullptr;
        }
        if (fail_realloc) return nullptr;
        it->second.bytes = bytes;
        return ptr;
      }
      void heap_free(void* p) noexcept {
        if (!p) return;
        ++heap_free_calls;
        auto it = live.find(reinterpret_cast<uintptr_t>(p));
        if (it == live.end() || it->second.is_vm) {
          contract_ok = false;
          return;
        }
        live.erase(it);
      }
      void* vm_mmap(size_t bytes) noexcept {
        ++mmap_calls;
        if (bytes == 0 || ps == 0 || (bytes % ps) != 0) contract_ok = false;
        if (fail_mmap) return nullptr;
        uintptr_t p = next_addr + (misalign_mmap ? 32ULL : 0ULL);
        next_addr += 0x10000000ULL;
        live[p] = {true, bytes};
        return reinterpret_cast<void*>(p);
      }
      int vm_munmap(void* p, size_t bytes) noexcept {
        ++munmap_calls;
        last_munmap_ptr = p;
        last_munmap_bytes = bytes;
        auto it = live.find(reinterpret_cast<uintptr_t>(p));
        if (it == live.end() || !it->second.is_vm ||
            it->second.bytes != bytes) {
          contract_ok = false;
          return -1;
        }
        if (fail_munmap_countdown > 0) {
          --fail_munmap_countdown;
          return -1;
        }
        live.erase(it);
        return 0;
      }
      void* vm_mremap(void* ptr, size_t old_bytes, size_t new_bytes) noexcept {
        ++mremap_calls;
        auto it = live.find(reinterpret_cast<uintptr_t>(ptr));
        if (it == live.end() || !it->second.is_vm ||
            it->second.bytes != old_bytes || ps == 0 || (new_bytes % ps) != 0) {
          contract_ok = false;
          return nullptr;
        }
        if (fail_mremap) return nullptr;
        live.erase(it);
        uintptr_t p = next_addr;
        next_addr += 0x10000000ULL;
        live[p] = {true, new_bytes};
        return reinterpret_cast<void*>(p);
      }
      TapeRemapResult vm_remap(void* dst_ptr, void* src_ptr,
                               size_t bytes) noexcept {
        ++remap_calls;
        auto dit = live.find(reinterpret_cast<uintptr_t>(dst_ptr));
        auto sit = live.find(reinterpret_cast<uintptr_t>(src_ptr));
        if (dit == live.end() || !dit->second.is_vm ||
            dit->second.bytes < bytes || sit == live.end() ||
            !sit->second.is_vm || sit->second.bytes != bytes) {
          contract_ok = false;
        }
        uintptr_t dst = reinterpret_cast<uintptr_t>(dst_ptr);
        if (wrong_remap_dst) dst += 4096;
        return {!fail_remap, dst, !bad_remap_prot};
      }
      void copy_bytes(void* dst, const void* src, size_t bytes) noexcept {
        ++copy_calls;
        auto dit = live.find(reinterpret_cast<uintptr_t>(dst));
        auto sit = live.find(reinterpret_cast<uintptr_t>(src));
        if (dit == live.end() || dit->second.bytes < bytes ||
            sit == live.end() || sit->second.bytes < bytes) {
          contract_ok = false;
        }
      }
      void poison(double* ptr, size_t n) noexcept {
        ++poison_calls;
        last_poison_n = n;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const size_t nbytes = n * sizeof(double);
        bool found = false;
        for (const auto& kv : live) {
          if (addr >= kv.first && addr <= kv.first + kv.second.bytes &&
              nbytes <= (kv.first + kv.second.bytes) - addr) {
            found = true;
            break;
          }
        }
        if (!found) contract_ok = false;
      }
    };

    const auto expect_throw = [](auto fn, const char* msg) {
      bool threw = false;
      try {
        fn();
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      expect(threw, msg);
    };

    // Empty heap_alloc failure leaves (nullptr, 0).
    {
      FakeOps ops;
      ops.fail_heap_alloc = true;
      double* p = nullptr;
      int64_t cap = 0;
      expect_throw([&] { tape_regrow_f64_impl(p, cap, 64, ops, true, false); },
                   "tape_vm: heap_alloc fail throws");
      expect(p == nullptr && cap == 0 && ops.poison_calls == 0 &&
                 ops.live.empty() && ops.contract_ok,
             "tape_vm: empty heap_alloc fail leaves state empty");
    }

    // Live heap -> heap allocation failure keeps old heap buffer intact.
    {
      FakeOps ops;
      double* orig = ops.seed(false, 1024 * sizeof(double));
      double* p = orig;
      int64_t cap = 1024;
      ops.fail_heap_alloc = true;
      expect_throw(
          [&] { tape_regrow_f64_impl(p, cap, 2048, ops, true, false); },
          "tape_vm: live heap->heap alloc fail throws");
      expect(p == orig && cap == 1024 && ops.heap_free_calls == 0 &&
                 ops.copy_calls == 0 && ops.poison_calls == 0 &&
                 ops.live.size() == 1 && ops.contract_ok,
             "tape_vm: live heap->heap alloc fail preserves old tape");
    }

    // Heap -> VM mmap failure keeps old heap buffer without freeing it.
    {
      FakeOps ops;
      double* orig = ops.seed(false, 1024 * sizeof(double));
      double* p = orig;
      int64_t cap = 1024;
      ops.fail_mmap = true;
      expect_throw(
          [&] { tape_regrow_f64_impl(p, cap, 40000, ops, true, false); },
          "tape_vm: heap->VM mmap fail throws");
      expect(p == orig && cap == 1024 && ops.heap_free_calls == 0 &&
                 ops.copy_calls == 0 && ops.poison_calls == 0 &&
                 ops.live.size() == 1 && ops.contract_ok,
             "tape_vm: heap->VM mmap fail preserves old tape");
    }

    // Heap -> VM misaligned mmap unmaps reservation and keeps old buffer.
    {
      FakeOps ops;
      double* orig = ops.seed(false, 1024 * sizeof(double));
      double* p = orig;
      int64_t cap = 1024;
      ops.misalign_mmap = true;
      expect_throw(
          [&] { tape_regrow_f64_impl(p, cap, 40000, ops, true, false); },
          "tape_vm: heap->VM misaligned mmap throws");
      expect(p == orig && cap == 1024 && ops.munmap_calls == 1 &&
                 ops.heap_free_calls == 0 && ops.copy_calls == 0 &&
                 ops.live.size() == 1 && ops.contract_ok,
             "tape_vm: heap->VM misaligned mmap unmaps via guard");
    }

    // Heap -> VM invalid page size never falls back to heap.
    {
      FakeOps ops;
      double* orig = ops.seed(false, 1024 * sizeof(double));
      double* p = orig;
      int64_t cap = 1024;
      ops.ps = 0;
      expect_throw(
          [&] { tape_regrow_f64_impl(p, cap, 40000, ops, true, false); },
          "tape_vm: invalid page size throws");
      expect(p == orig && cap == 1024 && ops.heap_alloc_calls == 0 &&
                 ops.mmap_calls == 0 && ops.live.size() == 1 && ops.contract_ok,
             "tape_vm: no heap fallback when VM page size invalid");
    }

    // VM -> VM reservation mmap failure keeps old VM buffer intact.
    {
      FakeOps ops;
      double* orig = ops.seed(true, kVmTapeThresholdBytes);
      double* p = orig;
      int64_t cap = kVmTapeThresholdDoubles;
      ops.fail_mmap = true;
      expect_throw(
          [&] {
            tape_regrow_f64_impl(p, cap, kVmTapeThresholdDoubles * 2, ops, true,
                                 false);
          },
          "tape_vm: VM->VM mmap fail throws");
      expect(p == orig && cap == kVmTapeThresholdDoubles &&
                 ops.remap_calls == 0 && ops.munmap_calls == 0 &&
                 ops.copy_calls == 0 && ops.poison_calls == 0 &&
                 ops.live.size() == 1 && ops.contract_ok,
             "tape_vm: VM->VM mmap fail preserves old tape");
    }

    // macOS VM -> VM remap failure unmaps fresh reservation, never copies,
    // and keeps old VM buffer intact.
    {
      FakeOps ops;
      double* orig = ops.seed(true, kVmTapeThresholdBytes);
      double* p = orig;
      int64_t cap = kVmTapeThresholdDoubles;
      ops.fail_remap = true;
      expect_throw(
          [&] {
            tape_regrow_f64_impl(p, cap, kVmTapeThresholdDoubles * 2, ops, true,
                                 false);
          },
          "tape_vm: remap fail throws");
      expect(p == orig && cap == kVmTapeThresholdDoubles &&
                 ops.remap_calls == 1 && ops.munmap_calls == 1 &&
                 ops.copy_calls == 0 && ops.poison_calls == 0 &&
                 ops.live.size() == 1 && ops.contract_ok,
             "tape_vm: remap fail guards reservation and skips memcpy");
    }

    // macOS VM -> VM wrong destination address unmaps reservation and keeps
    // old.
    {
      FakeOps ops;
      double* orig = ops.seed(true, kVmTapeThresholdBytes);
      double* p = orig;
      int64_t cap = kVmTapeThresholdDoubles;
      ops.wrong_remap_dst = true;
      expect_throw(
          [&] {
            tape_regrow_f64_impl(p, cap, kVmTapeThresholdDoubles * 2, ops, true,
                                 false);
          },
          "tape_vm: wrong remap dst throws");
      expect(p == orig && cap == kVmTapeThresholdDoubles &&
                 ops.munmap_calls == 1 && ops.copy_calls == 0 &&
                 ops.live.size() == 1 && ops.contract_ok,
             "tape_vm: wrong remap dst preserves old tape");
    }

    // macOS VM -> VM non-RW protections unmap reservation and keep old.
    {
      FakeOps ops;
      double* orig = ops.seed(true, kVmTapeThresholdBytes);
      double* p = orig;
      int64_t cap = kVmTapeThresholdDoubles;
      ops.bad_remap_prot = true;
      expect_throw(
          [&] {
            tape_regrow_f64_impl(p, cap, kVmTapeThresholdDoubles * 2, ops, true,
                                 false);
          },
          "tape_vm: non-RW remap prot throws");
      expect(p == orig && cap == kVmTapeThresholdDoubles &&
                 ops.munmap_calls == 1 && ops.copy_calls == 0 &&
                 ops.live.size() == 1 && ops.contract_ok,
             "tape_vm: non-RW remap prot preserves old tape");
    }

    // macOS VM -> VM one-shot old-mapping munmap failure preserves original
    // owner and releases the fresh reservation via TapeVmGuard (no leak).
    {
      FakeOps ops;
      double* orig = ops.seed(true, kVmTapeThresholdBytes);
      double* p = orig;
      int64_t cap = kVmTapeThresholdDoubles;
      ops.fail_munmap_countdown = 1;
      expect_throw(
          [&] {
            tape_regrow_f64_impl(p, cap, kVmTapeThresholdDoubles * 2, ops, true,
                                 false);
          },
          "tape_vm: old-alias munmap fail throws");
      expect(p == orig && cap == kVmTapeThresholdDoubles &&
                 ops.munmap_calls == 2 && ops.copy_calls == 0 &&
                 ops.poison_calls == 0 && ops.live.size() == 1 &&
                 ops.live.count(reinterpret_cast<uintptr_t>(orig)) == 1 &&
                 ops.contract_ok,
             "tape_vm: old-alias munmap fail retains old owner without leak");
    }

    // Linux mremap failure keeps old VM buffer intact.
    {
      FakeOps ops;
      double* orig = ops.seed(true, kVmTapeThresholdBytes);
      double* p = orig;
      int64_t cap = kVmTapeThresholdDoubles;
      ops.fail_mremap = true;
      expect_throw(
          [&] {
            tape_regrow_f64_impl(p, cap, kVmTapeThresholdDoubles * 2, ops, true,
                                 true);
          },
          "tape_vm: mremap fail throws");
      expect(p == orig && cap == kVmTapeThresholdDoubles &&
                 ops.mremap_calls == 1 && ops.munmap_calls == 0 &&
                 ops.copy_calls == 0 && ops.poison_calls == 0 &&
                 ops.live.size() == 1 && ops.contract_ok,
             "tape_vm: mremap fail preserves old tape");
    }

    // Windows-style _aligned_realloc failure keeps old buffer intact.
    {
      FakeOps ops;
      double* orig = ops.seed(false, 1024 * sizeof(double));
      double* p = orig;
      int64_t cap = 1024;
      ops.use_realloc = true;
      ops.fail_realloc = true;
      expect_throw(
          [&] { tape_regrow_f64_impl(p, cap, 40000, ops, false, false); },
          "tape_vm: realloc fail throws");
      expect(p == orig && cap == 1024 && ops.heap_realloc_calls == 1 &&
                 ops.heap_free_calls == 0 && ops.copy_calls == 0 &&
                 ops.poison_calls == 0 && ops.live.size() == 1 &&
                 ops.contract_ok,
             "tape_vm: realloc fail preserves old tape");
    }

    // Growth & free sequences at 4 / 16 / 64 / 512 KiB page sizes on both
    // macOS remap and Linux mremap paths, with deterministic zero-copy checks
    // for every VM->VM step and exact length/family tracking on release.
    const size_t page_sizes[] = {4096, 16384, 65536, 524288};
    const int64_t seq[] = {64,
                           1024,
                           kVmTapeThresholdDoubles,
                           kVmTapeThresholdDoubles * 2 + 1,
                           kTapeFastGrowCapDoubles,
                           kTapeFastGrowCapDoubles + 1000};
    for (size_t ps : page_sizes) {
      for (bool use_mremap : {false, true}) {
        FakeOps ops;
        ops.ps = ps;
        double* p = nullptr;
        int64_t cap = 0;
        bool was_vm = false;
        for (int64_t need : seq) {
          const int copies_before = ops.copy_calls;
          tape_regrow_f64_impl(p, cap, need, ops, true, use_mremap);
          const bool is_vm = tape_is_vm_backed(cap, true);
          expect(cap >= need && ops.live.size() == 1,
                 "tape_vm: single live allocation after grow");
          if (is_vm) {
            expect((static_cast<size_t>(cap) * sizeof(double)) % ps == 0,
                   "tape_vm: VM allocation rounded to page size");
          }
          if (was_vm && is_vm) {
            expect(ops.copy_calls == copies_before,
                   "tape_vm: VM->VM growth performs zero copies");
          }
          was_vm = is_vm;
        }
        tape_free_f64_impl(p, cap, ops, true);
        expect(ops.live.empty() && ops.contract_ok,
               "tape_vm: multi-page-size sequence releases exact allocation");
      }
    }

    // Release routes by VM ownership contract (vm_enabled && cap >= threshold).
    {
      FakeOps ops;
      double* p_small = ops.seed(false, (kVmTapeThresholdDoubles - 1) * 8);
      tape_free_f64_impl(p_small, kVmTapeThresholdDoubles - 1, ops, true);
      expect(ops.heap_free_calls == 1 && ops.munmap_calls == 0 &&
                 ops.live.empty() && ops.contract_ok,
             "tape_vm: release below threshold calls heap_free");
      double* p_vm = ops.seed(true, kVmTapeThresholdBytes);
      tape_free_f64_impl(p_vm, kVmTapeThresholdDoubles, ops, true);
      expect(ops.heap_free_calls == 1 && ops.munmap_calls == 1 &&
                 ops.last_munmap_bytes == kVmTapeThresholdBytes &&
                 ops.live.empty() && ops.contract_ok,
             "tape_vm: release at threshold calls vm_munmap");
      double* p_heap = ops.seed(false, kVmTapeThresholdBytes);
      tape_free_f64_impl(p_heap, kVmTapeThresholdDoubles, ops, false);
      expect(ops.heap_free_calls == 2 && ops.munmap_calls == 1 &&
                 ops.live.empty() && ops.contract_ok,
             "tape_vm: release with vm_enabled=false calls heap_free");
    }
  }

  // 3. End-to-end TapeArena growth, alignment, content preservation,
  //    move/swap/reset/release, and overflow safety.
  {
    TapeArena tape;
    const int64_t stages[] = {
        64,       1024,    8192,    kVmTapeThresholdDoubles,
        65536,    262144,  2097152, kTapeFastGrowCapDoubles,
        12582912, 16777216};
    int64_t written = 0;
    for (int64_t need : stages) {
      tape.grow(0, need);
      expect(tape.f64 != nullptr && tape.f64_cap >= need,
             "tape_vm: grow satisfies requested capacity");
      expect((reinterpret_cast<uintptr_t>(tape.f64) % 64) == 0,
             "tape_vm: f64 stays 64-byte aligned");
      // Spot-check prior contents across every heap->heap, heap->VM, and
      // VM->VM boundary.
      if (written > 0) {
        bool ok = true;
        const int64_t step = written > 262144 ? 257 : 1;
        for (int64_t i = 0; i < written; i += step) {
          if (tape.f64[i] != static_cast<double>(i) * 0.25 + 1.0) {
            ok = false;
            break;
          }
        }
        if (tape.f64[written - 1] !=
            static_cast<double>(written - 1) * 0.25 + 1.0) {
          ok = false;
        }
        expect(ok, "tape_vm: content preserved across growth");
      }
      // Populate every element up to 64 MiB (without faulting 128 MiB at the
      // final step) so every page is touched before VM growth.
      if (need <= kTapeFastGrowCapDoubles) {
        for (int64_t i = written; i < need; ++i) {
          tape.f64[i] = static_cast<double>(i) * 0.25 + 1.0;
        }
        written = need;
      }
    }

    // Overflow on live VM-backed tape leaves pointer, cap, and data intact.
    double* saved_ptr = tape.f64;
    const int64_t saved_cap = tape.f64_cap;
    const double saved_last = tape.f64[written - 1];
    bool threw_ovf = false;
    try {
      tape.grow(0, std::numeric_limits<int64_t>::max());
    } catch (const std::bad_alloc&) {
      threw_ovf = true;
    }
    expect(threw_ovf && tape.f64 == saved_ptr && tape.f64_cap == saved_cap &&
               tape.f64[written - 1] == saved_last,
           "tape_vm: overflow grow preserves live tape");

    // Move ctor, move assign over live storage, swap (heap <-> VM), reset with
    // nonzero tops/cursors, release, and destructor cleanup.
    TapeArena moved(std::move(tape));
    expect(tape.f64 == nullptr && tape.f64_cap == 0 && moved.f64 == saved_ptr &&
               moved.f64_cap == saved_cap,
           "tape_vm: move ctor transfers VM tape cleanly");

    TapeArena heap_other;
    heap_other.grow(0, 128);
    heap_other.f64[0] = -7.5;
    heap_other.f64_top = 1;
    heap_other.f64_cursor = 1;
    double* heap_ptr = heap_other.f64;
    const int64_t heap_cap = heap_other.f64_cap;

    // Swap live heap <-> live VM.
    heap_other.swap(moved);
    expect(heap_other.f64 == saved_ptr && heap_other.f64_cap == saved_cap &&
               moved.f64 == heap_ptr && moved.f64_cap == heap_cap &&
               moved.f64[0] == -7.5 && moved.f64_top == 1 &&
               moved.f64_cursor == 1,
           "tape_vm: swap exchanges live heap and VM tapes cleanly");

    // Move-assign VM over existing live heap storage (and let destructor
    // reclaim the swapped-out heap buffer cleanly).
    moved = std::move(heap_other);
    expect(moved.f64 == saved_ptr && moved.f64_cap == saved_cap &&
               heap_other.f64 == heap_ptr && heap_other.f64_cap == heap_cap &&
               heap_other.f64[0] == -7.5,
           "tape_vm: move assign over live storage preserves both owners");

    // Move-assign VM over existing live heap storage (swaps owners so the
    // displaced heap buffer stays valid in moved until destroyed).
    heap_other = std::move(moved);
    expect(heap_other.f64 == saved_ptr && heap_other.f64_cap == saved_cap &&
               moved.f64 == heap_ptr && moved.f64_cap == heap_cap,
           "tape_vm: move assign VM over heap preserves both owners");

    // Nonzero tops and cursors reset while retaining VM capacity.
    heap_other.push_bit(true);
    heap_other.push_trip(42);
    heap_other.f64_top = 17;
    heap_other.f64_cursor = 9;
    heap_other.bit_cursor = 1;
    heap_other.trip_cursor = 1;
    heap_other.reset();
    expect(heap_other.f64 == saved_ptr && heap_other.f64_cap == saved_cap &&
               heap_other.f64_top == 0 && heap_other.f64_cursor == 0 &&
               heap_other.bit_top == 0 && heap_other.bit_cursor == 0 &&
               heap_other.trip_top == 0 && heap_other.trip_cursor == 0,
           "tape_vm: reset zeroes nonzero tops/cursors and retains capacity");
    heap_other.release();
    expect(heap_other.f64 == nullptr && heap_other.f64_cap == 0,
           "tape_vm: release clears pointer and capacity");

    // Scoped VM-backed TapeArena relies solely on destructor cleanup.
    {
      TapeArena scoped_vm;
      scoped_vm.grow(0, kVmTapeThresholdDoubles * 2);
      scoped_vm.f64[0] = 3.5;
      scoped_vm.f64[kVmTapeThresholdDoubles * 2 - 1] = 9.25;
      expect(scoped_vm.f64[0] == 3.5 &&
                 scoped_vm.f64[kVmTapeThresholdDoubles * 2 - 1] == 9.25,
             "tape_vm: scoped VM tape readable before destructor cleanup");
    }
  }

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__) && !defined(__wasm__)
  // 4. Unsanitized macOS VM remap smoke & task_info diagnostic (zero-copy
  //    behavior itself is enforced deterministically in FakeOps above).
  if (kTapeVmEnabled && !stanli::poison_scratch_enabled()) {
    auto phys_footprint = [](uint64_t& out) -> bool {
      task_vm_info_data_t info{};
      mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
      if (task_info(mach_task_self(), TASK_VM_INFO,
                    reinterpret_cast<task_info_t>(&info),
                    &count) != KERN_SUCCESS) {
        return false;
      }
      out = static_cast<uint64_t>(info.phys_footprint);
      return true;
    };

    TapeArena tape;
    constexpr int64_t n64 = kTapeFastGrowCapDoubles;  // 64 MiB
    constexpr int64_t n128 = n64 * 2;                 // 128 MiB
    tape.grow(0, n64);
    for (int64_t i = 0; i < n64; ++i) tape.f64[i] = static_cast<double>(i);
    uint64_t before = 0;
    const bool got_before = phys_footprint(before);
    expect(got_before, "tape_vm: task_info succeeds before 64->128 MiB remap");
    tape.grow(0, n128);
    // Touch every remapped page to re-populate PTEs before measuring (XNU
    // removes the old mapping's ledger entry on munmap until faulted in).
    bool ok = true;
    for (int64_t i = 0; i < n64; i += 257) {
      if (tape.f64[i] != static_cast<double>(i)) {
        ok = false;
        break;
      }
    }
    uint64_t after = 0;
    const bool got_after = phys_footprint(after);
    expect(got_after, "tape_vm: task_info succeeds after 64->128 MiB remap");
    if (got_before && got_after) {
      const double before_mb = static_cast<double>(before) / (1024.0 * 1024.0);
      const double after_mb = static_cast<double>(after) / (1024.0 * 1024.0);
      std::printf(
          "tape_vm: macOS 64->128 MiB phys_footprint: %.1f -> %.1f MiB "
          "(delta %.1f MiB)\n",
          before_mb, after_mb, after_mb - before_mb);
    }
    expect(ok && tape.f64[n64 - 1] == static_cast<double>(n64 - 1),
           "tape_vm: macOS 64->128 MiB VM remap preserves all elements");
  }
#endif
}

int main() {
  test_structural_bounds();
  test_stage_and_arity();
  test_ssa_dominance();
  test_literal_legality();
  test_yield_wellformedness();
  test_postad_invariants();
  test_ssa_chained_check_index_blocks_licm();
  test_fold_compensation_contract();
  test_ad_reciprocal_cse();
  test_joint_fwdbwd_verify();
  test_inplace_kernel_adj_aliasing_verify();
  test_adj_overwrite_and_definite_init_verify();
  test_ad_many_settles_inside_if_and_while();
  test_comp_cell_multi_dest_outer_and_inner_loop();
  test_comp_cell_partial_adj_zero_preserves_untouched_elements();
  test_comp_cell_consecutive_loops_and_backedge_flush();
  test_for_chunk_reduce_flag_legality();
  test_for_block_and_keep_unread_invariants();
  test_custom_vjp_rules();
  test_noexcept_call_sites();
  test_adj_zero_range_verify();
  test_op_type_and_length_rules();
  test_adj_layout_and_comp_contract();
  test_call_kernel_and_adj_mode_checks();
  test_tape_pairing_checks();
  test_storage_layout_and_copy_alias_checks();
  test_zero_length_for_carry_and_entry_cell();
  test_poison_scratch_catches_uninit_and_passes_clean();
  test_tape_arena_vm_growth();
  test_op_effects_and_callee_effects();
  test_core_contracts();
  test_dyn_store_pull_from_cell_contracts();
  test_dyn_materialize_law_contracts();
  test_stage3_ssot_invariants();
  if (g_failed == 0) {
    std::printf("test_stanlir_verify: PASS\n");
    return 0;
  }
  std::fprintf(stderr, "test_stanlir_verify: %d failure(s)\n", g_failed);
  return 1;
}
