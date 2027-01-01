// Comprehensive Phase 1 test suite for arena-free home-buffer dynamic
// containers in StanLIR. Supports optional `--suite <name>` filtering:
//   types | verify | ops_and_ad | tape | kernels | lifetime | selftests
// Emits JSONL execution evidence when STANLI_DYN_EVIDENCE is set.
#include "dyn_test_support.hpp"
#include <stanli/builtin_registry.hpp>
#include <stanli/stanlir_runner.hpp>
#include "../runtime/src/stanlir_passes_internal.hpp"

#include <stanli/optable.hpp>
#include <stanli/poison_scratch.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_model_runner.hpp>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <cmath>
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace {

using namespace stanli::ir;
using stanli_dyn_test::check_fd_dual_step;
using stanli_dyn_test::check_fd_grad;
using stanli_dyn_test::EvidenceReporter;
using stanli_dyn_test::expect_valid;
using stanli_dyn_test::prepare_ad;
using stanli_dyn_test::RefArray;
using stanli_dyn_test::throws_any;
using stanli_dyn_test::throws_type;

// Compile-time SFINAE probes verifying illegal states are unrepresentable.
template <typename T, typename = void>
struct has_adj_member : std::false_type {};
template <typename T>
struct has_adj_member<T, std::void_t<decltype(std::declval<T>().adj)>>
    : std::true_type {};

template <typename T, typename = void>
struct has_len_member : std::false_type {};
template <typename T>
struct has_len_member<T, std::void_t<decltype(std::declval<T>().len)>>
    : std::true_type {};

template <typename T, typename = void>
struct has_public_val_bits : std::false_type {};
template <typename T>
struct has_public_val_bits<T,
                           std::void_t<decltype(std::declval<T>().val_bits_)>>
    : std::true_type {};

static_assert(sizeof(Type) == 20, "Type must remain 20 bytes");
static_assert(sizeof(DynBuf) == 64, "DynBuf must be 64 bytes");
static_assert(std::is_standard_layout_v<DynBuf>);
static_assert(std::is_trivially_copyable_v<DynBuf>);
static_assert(!has_adj_member<DynBuf>::value, "DynBuf must not have .adj");
static_assert(!has_len_member<DynBuf>::value,
              "DynBuf must not store len field");
static_assert(!has_public_val_bits<DynBuf>::value,
              "DynBuf::val_bits_ must remain private");
static_assert(!std::is_copy_constructible_v<stanli::DynStoragePool>);
static_assert(!std::is_copy_assignable_v<stanli::DynStoragePool>);
static_assert(std::is_move_constructible_v<stanli::DynStoragePool>);
static_assert(std::is_copy_constructible_v<stanli::Executor>);
static_assert(sizeof(void*) != 8 || sizeof(stanli::KernelCtx) == 328,
              "KernelCtx must stay 328B on 64-bit targets");

bool has_any_inplace_store(const Module& m, uint32_t fn_idx) {
  std::vector<RegionId> stack{m.functions[fn_idx].body};
  while (!stack.empty()) {
    const RegionId r = stack.back();
    stack.pop_back();
    for (OpId oi : m.regions[r.v].ops) {
      const Op& op = m.op(oi);
      if (op.kind == OpKind::DynStore && (op.law & kDynStoreInPlace) != 0)
        return true;
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
    }
  }
  return false;
}

bool shares_storage(const Module& m, ValueId a, ValueId b) {
  auto root = [&](ValueId v) {
    uint32_t cur = v.v;
    while (cur < m.storage_of.size() && m.storage_of[cur] != kNone &&
           m.storage_of[cur] != cur)
      cur = m.storage_of[cur];
    return cur;
  };
  return root(a) == root(b);
}

// ---------------------------------------------------------------------------
// Suite 1: types
// ---------------------------------------------------------------------------
void suite_types(EvidenceReporter& rep) {
  rep.begin_case("p1.types.layout_and_pool", "interp");
  rep.record_check(throws_any([] { (void)Type::dyn(0); }),
                   "Type::dyn(0) throws");
  rep.record_check(throws_any([] { (void)Type::dyn(kMaxDynRank + 1); }),
                   "Type::dyn(kMaxDynRank + 1) throws");
  for (int r = 1; r <= static_cast<int>(kMaxDynRank); ++r) {
    const Type t = Type::dyn(r);
    rep.record_check(
        t.is_dyn() && t.rank == r && t.storage_doubles() == kDynBufDoubles,
        "Type::dyn(" + std::to_string(r) + ") layout");
    rep.record_check(throws_type<std::logic_error>([&] { (void)t.size(); }),
                     "Type::dyn(" + std::to_string(r) + ").size() throws");
  }
  // Empty descriptor invariants.
  const DynBuf e1 = DynBuf::empty(1);
  rep.record_check(e1.is_empty() && !e1.home().valid() &&
                       e1.data() == nullptr && e1.len() == 0,
                   "DynBuf::empty invariants");

  // Pool allocation, 64B alignment, and validated factories.
  stanli::DynStoragePool pool;
  rep.record_check(throws_any([&] { (void)pool.resize(0, 8); }),
                   "pool rejects HomeId 0");
  rep.record_check(throws_any([&] { (void)pool.resize(1, -1); }),
                   "pool rejects negative count");
  rep.record_check(
      throws_any([&] {
        (void)pool.resize(
            1, static_cast<int64_t>(std::numeric_limits<size_t>::max() / 4));
      }),
      "pool rejects byte overflow");

  double* p = pool.resize_zero(1, 16);
  const int32_t d16[1] = {16};
  rep.record_check(p != nullptr && (reinterpret_cast<uintptr_t>(p) & 63u) == 0,
                   "pool buffer is 64B-aligned");
  const DynBuf owned = DynBuf::owned(p, HomeId{1}, 1, d16);
  rep.record_check(
      !owned.is_empty() && owned.home() == HomeId{1} && owned.len() == 16,
      "DynBuf::owned valid");
  // Owned rejects HomeId 0, unaligned ptr, and ptr/len mismatch.
  rep.record_check(
      throws_any([&] { (void)DynBuf::owned(p, HomeId{0}, 1, d16); }),
      "owned rejects HomeId 0");
  const int32_t d1[1] = {1};
  rep.record_check(
      throws_any([&] { (void)DynBuf::owned(p + 1, HomeId{1}, 1, d1); }),
      "owned rejects unaligned ptr");
  rep.record_check(
      throws_any([&] { (void)DynBuf::owned(nullptr, HomeId{1}, 1, d16); }),
      "owned rejects null with nonzero len");
  const int32_t d0[1] = {0};
  rep.record_check(
      throws_any([&] { (void)DynBuf::owned(p, HomeId{1}, 1, d0); }),
      "owned rejects non-null with zero len");

  // Explicit alignment policy: DynBuf::view allows unaligned offset slice.
  const DynBuf unaligned_view = DynBuf::view(p + 1, 1, d1);
  rep.record_check(!unaligned_view.home().valid() &&
                       unaligned_view.cdata() == p + 1 &&
                       unaligned_view.len() == 1,
                   "view allows unaligned offset slice");

  // Overflow checks in checked_dyn_product.
  const int32_t neg[2] = {2, -3};
  rep.record_check(throws_any([&] { (void)checked_dyn_product(2, neg); }),
                   "checked_dyn_product rejects negative");
  rep.record_check(throws_any([&] { (void)checked_dyn_product(0, d1); }),
                   "checked_dyn_product rejects rank 0");
  rep.record_check(
      throws_any([&] { (void)checked_dyn_product(kMaxDynRank + 1, d1); }),
      "checked_dyn_product rejects rank > kMaxDynRank");
  const int32_t huge3[3] = {1 << 22, 1 << 22, 1 << 22};
  rep.record_check(throws_any([&] { (void)checked_dyn_product(3, huge3); }),
                   "checked_dyn_product rejects int64 overflow");
  rep.record_check(
      pool.bytes_allocated() >= 16 * sizeof(double) && pool.slot_count() == 1,
      "pool telemetry accurate");
  rep.end_case();

  // Subprocess death test proving unhandled Type::dyn_vec().size() aborts.
  rep.begin_case("p1.types.death_size_on_dyn", "interp");
#ifndef _WIN32
  const pid_t pid = ::fork();
  if (pid == 0) {
    // Child: intentionally call size() on a dynamic type without catching.
    (void)Type::dyn_vec().size();
    ::_exit(0);
  }
  int status = 0;
  const pid_t w = ::waitpid(pid, &status, 0);
  const bool died_abnormally =
      (w == pid) &&
      (WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status) != 0));
  rep.record_check(died_abnormally, "subprocess death on Type::dyn().size()");
#else
  rep.record_check(throws_any([] { (void)Type::dyn_vec().size(); }),
                   "Type::dyn().size() throws on Windows");
#endif
  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 2: verify
// ---------------------------------------------------------------------------
void suite_verify(EvidenceReporter& rep) {
  rep.begin_case("p1.verify.allowlist_and_negatives", "interp");
  auto expect_rejected = [&](const Module& m, IrStage st,
                             const std::string& label) {
    VerifyError err;
    rep.record_check(!verify_module(m, st, &err, label.c_str()),
                     "verifier rejects " + label);
  };

  // Non-allowlisted static ops consuming dynamic operands.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::Zero);
    (void)b.emit1(OpKind::Unary, static_cast<uint16_t>(UnaryOp::Exp), {d},
                  Type::dyn_vec());
    expect_rejected(m, IrStage::High, "Unary on dyn");
  }
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::Zero);
    (void)b.emit1(OpKind::Binary, static_cast<uint16_t>(BinaryOp::Add), {d, d},
                  Type::dyn_vec());
    expect_rejected(m, IrStage::High, "Binary on dyn");
  }
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::Zero);
    (void)b.emit1(OpKind::Gather, 0, {d, b.constant_i32(0)}, Type::scalar());
    expect_rejected(m, IrStage::High, "static Load on dyn");
  }
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::Zero);
    (void)b.emit1(OpKind::Insert, 0, {d, b.constant_i32(0), b.constant(1.0)},
                  Type::dyn_vec());
    expect_rejected(m, IrStage::High, "static Insert on dyn");
  }
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::Zero);
    (void)b.emit1(OpKind::Broadcast, 0, {d}, Type::dyn_vec());
    expect_rejected(m, IrStage::High, "static Broadcast on dyn");
  }
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::Zero);
    (void)b.emit1(OpKind::Gather, 0, {d, b.constant_ivec({0})},
                  Type::dyn_vec());
    expect_rejected(m, IrStage::High, "static Gather on dyn");
  }
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::Zero);
    (void)b.emit1(OpKind::ScatterAdd, 0,
                  {d, b.constant_ivec({0}), b.constant(1.0)}, Type::dyn_vec());
    expect_rejected(m, IrStage::High, "static Scatter on dyn");
  }
  // Const of dynamic type.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    (void)b.emit1(OpKind::Const, 0, {}, Type::dyn_vec(), 0);
    expect_rejected(m, IrStage::High, "Const of dyn type");
  }
  // Invalid DynInitKind.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    (void)b.emit1(OpKind::DynAlloc, 99, {b.constant_i32(2)}, Type::dyn_vec());
    expect_rejected(m, IrStage::High, "invalid DynInitKind");
  }
  // If branch mismatch (dyn vs static).
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId c =
        b.cmp(CmpOp::Gt, b.param(Type::scalar()), b.constant(0.0));
    (void)b.if_else(
        c,
        [&]() {
          return std::vector<ValueId>{
              b.dyn_alloc({b.constant_i32(2)}, Elem::F64, DynInitKind::Zero)};
        },
        [&]() { return std::vector<ValueId>{b.constant_vec({1.0, 2.0})}; });
    expect_rejected(m, IrStage::High, "If dyn vs static mismatch");
  }
  // If branch rank mismatch.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId c =
        b.cmp(CmpOp::Gt, b.param(Type::scalar()), b.constant(0.0));
    (void)b.if_else(
        c,
        [&]() {
          return std::vector<ValueId>{
              b.dyn_alloc({b.constant_i32(2)}, Elem::F64, DynInitKind::Zero)};
        },
        [&]() {
          return std::vector<ValueId>{
              b.dyn_alloc({b.constant_i32(2), b.constant_i32(1)}, Elem::F64,
                          DynInitKind::Zero)};
        });
    expect_rejected(m, IrStage::High, "If dyn rank mismatch");
  }
  // Assign mixing dynamic and static in PostAD.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(2));
    const ValueId d = b.dyn_materialize(x);
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = build_reverse_ad(m, fn);
    // Inject an invalid Assign mixing dyn dst and static src into bwd body.
    Function& bwd = m.functions[ad.bwd_fn];
    const ValueId s = b.constant_vec({0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    const RegionId prev_r = b.current_region();
    b.set_region(bwd.body);
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::Assign), {d, s}, {},
           0, 0, kEffect);
    b.set_region(prev_r);
    expect_rejected(m, IrStage::PostAD, "AdjAccum::Assign mixing dyn/static");
  }
  // Missing AdjZero (uninitialized dynamic adjoint cell read).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(3));
    const ValueId cond =
        b.cmp(CmpOp::Gt, b.param(Type::scalar()), b.constant(0.0));
    const ValueId res = b.if_else(
        cond,
        [&]() {
          const ValueId d = b.dyn_materialize(x);
          return std::vector<ValueId>{b.dyn_load(d, {b.constant_i32(0)})};
        },
        [&]() { return std::vector<ValueId>{b.constant(0.0)}; })[0];
    b.target_add(res);
    const AdResult ad = build_reverse_ad(m, fn);
    size_t removed = 0;
    for (Region& reg : m.regions) {
      const size_t before = reg.ops.size();
      reg.ops.erase(std::remove_if(reg.ops.begin(), reg.ops.end(),
                                   [&](OpId oi) {
                                     return m.op(oi).kind == OpKind::AdjZero;
                                   }),
                    reg.ops.end());
      removed += before - reg.ops.size();
    }
    rep.record_check(removed > 0, "removed at least one AdjZero");
    expect_rejected(m, IrStage::PostAD, "missing AdjZero on dyn cell");
  }
  // R5: dynamic AdjRead into scalar slot must be rejected (prevents 64B
  // overwrite).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = build_reverse_ad(m, fn);
    const RegionId prev_r = b.current_region();
    b.set_region(m.functions[ad.bwd_fn].body);
    (void)b.emit1(OpKind::AdjRead, 0, {d}, Type::scalar());
    b.set_region(prev_r);
    expect_rejected(m, IrStage::PostAD, "dyn AdjRead into scalar slot");
  }
  // R5: partial/range AdjZero on dynamic cell must be rejected.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(3)));
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = build_reverse_ad(m, fn);
    const RegionId prev_r = b.current_region();
    b.set_region(m.functions[ad.bwd_fn].body);
    b.emit(OpKind::AdjZero, 0, {d, b.constant_i32(0), b.constant_i32(1)}, {}, 0,
           kAdjZeroRange, kEffect);
    b.set_region(prev_r);
    expect_rejected(m, IrStage::PostAD, "partial AdjZeroRange on dyn cell");
  }
  // R5: invalid DynStore law flags rejected.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    (void)b.dyn_store(d, {b.constant_i32(0)}, b.constant(1.0));
    m.or_op_law(m.regions[m.functions[0].body.v].ops.back(), 0x80u);
    expect_rejected(m, IrStage::High, "DynStore invalid law bit");
  }
  // R5: kDynStoreSaveOld illegal in High stage.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    (void)b.dyn_store(d, {b.constant_i32(0)}, b.constant(1.0));
    m.or_op_law(m.regions[m.functions[0].body.v].ops.back(), kDynStoreSaveOld);
    expect_rejected(m, IrStage::High, "kDynStoreSaveOld in High stage");
  }
  // R6: non-int index vector rejected on DynGather & DynScatterAdd.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(3)));
    const ValueId bad_idx = b.constant_vec({0.0, 1.0});
    (void)b.emit1(OpKind::DynGather, 0, {d, bad_idx}, Type::dyn_vec());
    expect_rejected(m, IrStage::High, "DynGather with F64 index vector");
  }
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(3)));
    const ValueId vals = b.dyn_materialize(b.param(Type::vec(2)));
    const ValueId bad_idx = b.constant_vec({0.0, 1.0});
    (void)b.emit1(OpKind::DynScatterAdd, 0, {d, bad_idx, vals},
                  Type::dyn_vec());
    expect_rejected(m, IrStage::High, "DynScatterAdd with F64 index vector");
  }
  // R6: DynMaterialize element-type mismatch rejected.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId iv = b.constant_ivec({1, 2});
    (void)b.emit1(OpKind::DynMaterialize, 0, {iv}, Type::dyn_vec(Elem::F64));
    expect_rejected(m, IrStage::High, "DynMaterialize I32->F64 mismatch");
  }
  // R6: non-whitelisted CallKernel with dyn operand rejected by verifier.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    KernelSite es;
    if (bind_kernel_site(stanli::OP_EXPV, 0, {2}, 2, {}, nullptr, &es)) {
      const uint32_t sid = b.add_site(es);
      (void)b.call_kernel(sid, {d}, {Type::dyn_vec()});
      expect_rejected(m, IrStage::High, "non-whitelisted CallKernel OP_EXPV");
    }
  }
  // R7: pushing DynVal and popping static vec(8) MUST be rejected by tape
  // verifier.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = build_reverse_ad(m, fn);
    const RegionId prev_r = b.current_region();
    b.set_region(m.functions[ad.fwd_fn].body);
    b.emit(OpKind::TapePushF64, 0, {d}, {}, 0, 0, kEffect);
    b.set_region(m.functions[ad.bwd_fn].body);
    (void)b.emit1(OpKind::TapePopF64, 0, {}, Type::vec(8), 0, 0, kEffect);
    b.set_region(prev_r);
    expect_rejected(m, IrStage::PostAD,
                    "tape DynVal push vs static vec(8) pop");
  }
  // R2 #2: Copy cannot mix dynamic and static operands.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId s = b.param(Type::vec(2));
    (void)b.emit1(OpKind::Copy, 0, {s}, Type::dyn_vec());
    expect_rejected(m, IrStage::High, "Copy static->dyn rejected");
  }
  // R2 #2: dynamic Copy with mismatched rank rejected.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    (void)b.emit1(OpKind::Copy, 0, {d}, Type::dyn_mat());
    expect_rejected(m, IrStage::High, "Copy dyn rank mismatch rejected");
  }
  // R2 #3: kDynStoreInPlace illegal in High stage (even without multi_sweep).
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    (void)b.dyn_store(d, {b.constant_i32(0)}, b.constant(1.0));
    m.or_op_law(m.regions[m.functions[0].body.v].ops.back(), kDynStoreInPlace);
    expect_rejected(m, IrStage::High, "kDynStoreInPlace in High stage");
  }
  // R2 #3: kDynStoreSaveOld without kDynStoreInPlace rejected post-AD.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = build_reverse_ad(m, fn);
    const RegionId prev_r = b.current_region();
    b.set_region(m.functions[ad.fwd_fn].body);
    const ValueId d2 = b.dyn_materialize(b.param(Type::vec(2)));
    (void)b.dyn_store(d2, {b.constant_i32(0)}, b.constant(1.0));
    m.or_op_law(m.regions[m.functions[ad.fwd_fn].body.v].ops.back(),
                kDynStoreSaveOld);
    b.set_region(prev_r);
    expect_rejected(m, IrStage::PostAD,
                    "kDynStoreSaveOld without kDynStoreInPlace");
  }
  // R2 #3: post-AD kDynStoreInPlace|SaveOld on base with later primal use
  // rejected independently by verify_dyn_store_inplace.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    const ValueId d2 = b.dyn_store(d, {b.constant_i32(0)}, b.constant(1.0));
    // Later primal read of d keeps d live after DynStore.
    b.target_add(b.binary(BinaryOp::Add, b.dyn_load(d, {b.constant_i32(1)}),
                          b.dyn_load(d2, {b.constant_i32(0)})));
    (void)build_reverse_ad(m, fn);
    for (OpId oi : m.regions[m.functions[0].body.v].ops) {
      if (m.op(oi).kind == OpKind::DynStore)
        m.or_op_law(oi, kDynStoreInPlace | kDynStoreSaveOld);
    }
    expect_rejected(m, IrStage::PostAD,
                    "kDynStoreInPlace|SaveOld with later primal use");
  }
  // R2 #4: static vec(1) passed as saved primal for dynamic rank-1 cell in
  // DynViewPull, DynGatherPull, and DynScatterAddPull MUST be rejected.
  {
    const AdjMode kPulls[3] = {AdjMode::DynViewPull, AdjMode::DynGatherPull,
                               AdjMode::DynScatterAddPull};
    const char* kNames[3] = {"DynViewPull", "DynGatherPull",
                             "DynScatterAddPull"};
    for (int pi = 0; pi < 3; ++pi) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
      b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
      const AdResult ad = build_reverse_ad(m, fn);
      const RegionId prev_r = b.current_region();
      b.set_region(m.functions[ad.bwd_fn].body);
      const uint32_t bad_at = static_cast<uint32_t>(m.pool.size());
      m.pool.push_back(0.0);
      const ValueId bad_p = b.emit1(OpKind::Const, 0, {}, Type::vec(1), bad_at);
      const ValueId seed = b.dyn_materialize(b.constant_vec({1.0, 2.0}));
      const ValueId idx = pi == 0 ? b.constant_i32(0) : b.constant_ivec({0});
      b.emit(OpKind::AdjAccum, static_cast<uint16_t>(kPulls[pi]),
             {d, bad_p, seed, idx}, {}, 0, 0, kEffect);
      b.set_region(prev_r);
      expect_rejected(m, IrStage::PostAD,
                      std::string(kNames[pi]) + " static primal for dyn cell");
    }
  }
  // R2 #4: DynScatterAssignPull mismatched vals/primal representation rejected.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = build_reverse_ad(m, fn);
    const RegionId prev_r = b.current_region();
    b.set_region(m.functions[ad.bwd_fn].body);
    const uint32_t bad_at = static_cast<uint32_t>(m.pool.size());
    m.pool.push_back(0.0);
    const ValueId bad_vp = b.emit1(OpKind::Const, 0, {}, Type::vec(1), bad_at);
    const ValueId idx = b.constant_ivec({0});
    b.emit(OpKind::AdjAccum,
           static_cast<uint16_t>(AdjMode::DynScatterAssignPull),
           {d, d, d, bad_vp, d, idx}, {}, 0, 0, kEffect);
    b.set_region(prev_r);
    expect_rejected(m, IrStage::PostAD,
                    "DynScatterAssignPull mismatched vals/primal");
  }
  // R2 #5: 0-output dynamic OP_SUM_VEC rejected.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(3)));
    KernelSite s;
    if (bind_kernel_site(stanli::OP_SUM_VEC, 0, {3}, 1, {}, nullptr, &s)) {
      const uint32_t sid = b.add_site(s);
      b.emit(OpKind::CallKernel, static_cast<uint16_t>(KernelCall::Forward),
             {d}, {}, sid, 0, 0);
      expect_rejected(m, IrStage::High, "0-output dynamic OP_SUM_VEC");
    }
  }
  // R2 #5: I32-output dynamic OP_CHOLESKY rejected.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId dm =
        b.dyn_materialize(b.param(Type::mat(2, 2)), Elem::F64, true);
    KernelSite s;
    if (bind_kernel_site(stanli::OP_CHOLESKY, 0, {4}, 4, {2}, nullptr, &s)) {
      const uint32_t sid = b.add_site(s);
      (void)b.call_kernel(sid, {dm}, {Type::dyn_mat(Elem::I32)});
      expect_rejected(m, IrStage::High, "I32-output dynamic OP_CHOLESKY");
    }
  }
  // R2 #5: I32-input dynamic OP_SUM_VEC rejected.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId iv = b.dyn_materialize(b.constant_ivec({1, 2, 3}), Elem::I32);
    KernelSite s;
    if (bind_kernel_site(stanli::OP_SUM_VEC, 0, {3}, 1, {}, nullptr, &s)) {
      const uint32_t sid = b.add_site(s);
      (void)b.call_kernel(sid, {iv}, {Type::scalar(Elem::F64)});
      expect_rejected(m, IrStage::High, "I32-input dynamic OP_SUM_VEC");
    }
  }
  // R2 #6: DynVal push omitted from Bwd MUST be rejected (not silently
  // dropped).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = build_reverse_ad(m, fn);
    const RegionId prev_r = b.current_region();
    b.set_region(m.functions[ad.fwd_fn].body);
    b.emit(OpKind::TapePushF64, 0, {d}, {}, 0, 0, kEffect);
    b.set_region(prev_r);
    expect_rejected(m, IrStage::PostAD, "unpaired tape DynVal push");
  }
  // R2 #6: DynVal rank mismatch (push r=1, pop r=2) MUST be rejected.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = build_reverse_ad(m, fn);
    const RegionId prev_r = b.current_region();
    b.set_region(m.functions[ad.fwd_fn].body);
    b.emit(OpKind::TapePushF64, 0, {d}, {}, 0, 0, kEffect);
    b.set_region(m.functions[ad.bwd_fn].body);
    (void)b.emit1(OpKind::TapePopF64, 0, {}, Type::dyn_mat(), 0, 0, kEffect);
    b.set_region(prev_r);
    expect_rejected(m, IrStage::PostAD,
                    "tape DynVal rank mismatch (r=1 vs r=2)");
  }
  // R2 #6: DynScratch opcode mismatch (push LSE, pop SD) MUST be rejected.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(3)));
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = build_reverse_ad(m, fn);
    KernelSite s_lse, s_sd;
    if (bind_kernel_site(stanli::OP_LOG_SUM_EXP, 0, {3}, 1, {}, nullptr,
                         &s_lse) &&
        bind_kernel_site(stanli::OP_SD, 0, {3}, 1, {}, nullptr, &s_sd)) {
      const uint32_t sid_lse = b.add_site(s_lse);
      const uint32_t sid_sd = b.add_site(s_sd);
      const RegionId prev_r = b.current_region();
      b.set_region(m.functions[ad.fwd_fn].body);
      const ValueId out_lse =
          b.emit1(OpKind::CallKernel,
                  static_cast<uint16_t>(KernelCall::ForwardSaveScratch), {d},
                  Type::scalar(), sid_lse, 0, kEffect);
      b.set_region(m.functions[ad.bwd_fn].body);
      b.emit(OpKind::CallKernel, static_cast<uint16_t>(KernelCall::BackwardPop),
             {d, d, out_lse, out_lse}, {}, sid_sd, 1, kEffect);
      b.set_region(prev_r);
      expect_rejected(m, IrStage::PostAD,
                      "tape DynScratch opcode mismatch (LSE vs SD)");
    }
  }
  // R2 #6: valid multi-result LIFO TapePushF64(dyn_vec, dyn_mat) paired with
  // TapePopF64() -> (dyn_vec, dyn_mat) MUST pass verify_module.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId dv = b.dyn_materialize(b.param(Type::vec(2)));
    const ValueId dm = b.dyn_materialize(b.param(Type::mat(2, 2)));
    b.target_add(
        b.binary(BinaryOp::Add, b.dyn_load(dv, {b.constant_i32(0)}),
                 b.dyn_load(dm, {b.constant_i32(0), b.constant_i32(0)})));
    const AdResult ad = build_reverse_ad(m, fn);
    const RegionId prev_r = b.current_region();
    b.set_region(m.functions[ad.fwd_fn].body);
    b.emit(OpKind::TapePushF64, 0, {dv, dm}, {}, 0, 0, kEffect);
    b.set_region(m.functions[ad.bwd_fn].body);
    const ValueId pv{static_cast<uint32_t>(m.types.size())};
    m.types.push_back(Type::dyn_vec());
    const ValueId pm{static_cast<uint32_t>(m.types.size())};
    m.types.push_back(Type::dyn_mat());
    b.emit(OpKind::TapePopF64, 0, {}, {pv, pm}, 0, 0, kEffect);
    b.set_region(prev_r);
    expect_valid(rep, m, IrStage::PostAD,
                 "valid multi-result LIFO DynVal tape pair");
  }
  {
    // Defined-but-out-of-scope operand 1 (seed) on static AdjAccum::Whole in
    // joint FwdBwd must exercise is_unused_primal_operand() and fail dominance.
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    b.target_add(b.binary(BinaryOp::Mul, x, x));
    AdOptions opt;
    opt.joint = true;
    const AdResult ad = build_reverse_ad(m, fn, opt);
    b.set_region(m.functions[ad.fwdbwd_fn].body);
    ValueId oos_seed;
    (void)b.for_loop(b.constant_i32(0), b.constant_i32(0), {},
                     [&](ValueId, const std::vector<ValueId>&) {
                       oos_seed = b.binary(BinaryOp::Add, x, b.constant(1.0));
                       return std::vector<ValueId>{};
                     });
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::Whole),
           {x, oos_seed}, {});
    VerifyError err;
    const bool rejected =
        !verify_module(m, IrStage::PostAD, &err, "whole oos seed");
    rep.record_check(
        rejected && err.message.find("SSA dominance violation in FwdBwd") !=
                        std::string::npos,
        "out-of-scope static AdjAccum::Whole seed rejected by FwdBwd "
        "dominance");
  }
  {
    // Defined-but-out-of-scope operand 1 (condition) on static
    // AdjAccum::SelectRoute in joint FwdBwd must exercise
    // is_unused_primal_operand() and fail dominance.
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    b.target_add(b.binary(BinaryOp::Mul, x, x));
    AdOptions opt;
    opt.joint = true;
    const AdResult ad = build_reverse_ad(m, fn, opt);
    b.set_region(m.functions[ad.fwdbwd_fn].body);
    ValueId oos_cond;
    (void)b.for_loop(b.constant_i32(0), b.constant_i32(0), {},
                     [&](ValueId, const std::vector<ValueId>&) {
                       oos_cond = b.cmp(CmpOp::Gt, x, b.constant(0.0));
                       return std::vector<ValueId>{};
                     });
    const ValueId seed = b.constant(1.0);
    b.emit(OpKind::AdjAccum, static_cast<uint16_t>(AdjMode::SelectRoute),
           {x, oos_cond, seed}, {});
    VerifyError err;
    const bool rejected =
        !verify_module(m, IrStage::PostAD, &err, "selroute oos cond");
    rep.record_check(
        rejected && err.message.find("SSA dominance violation in FwdBwd") !=
                        std::string::npos,
        "out-of-scope static AdjAccum::SelectRoute cond rejected by FwdBwd "
        "dominance");
  }
  // P3-A: kMatrixLeaf requires rank >= 2
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    Type bad_t = Type::dyn_vec();
    bad_t.flags = kMatrixLeaf;
    const ValueId x = b.param(bad_t);
    b.set_results(std::vector<ValueId>{x});
    expect_rejected(m, IrStage::High, "kMatrixLeaf with rank 1");
  }
  // P3-A: OP_CHOLESKY rejects rank-2 dynamic input lacking kMatrixLeaf
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId a = b.dyn_alloc({b.constant_i32(2), b.constant_i32(2)},
                                  Elem::F64, DynInitKind::Zero);
    KernelSite cs;
    if (bind_kernel_site(stanli::OP_CHOLESKY, 0, {4}, 4, {2}, nullptr, &cs)) {
      const uint32_t sid = b.add_site(cs);
      (void)b.call_kernel(sid, {a}, {Type::dyn_mat()});
      expect_rejected(m, IrStage::High, "OP_CHOLESKY missing kMatrixLeaf in");
    }
  }
  // P3-A: OP_CHOLESKY rejects rank-2 dynamic output lacking kMatrixLeaf
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId a =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(2)}, Elem::F64,
                    DynInitKind::Zero, ValueId{}, true);
    KernelSite cs;
    if (bind_kernel_site(stanli::OP_CHOLESKY, 0, {4}, 4, {2}, nullptr, &cs)) {
      const uint32_t sid = b.add_site(cs);
      (void)b.call_kernel(sid, {a}, {Type::dyn(2)});
      expect_rejected(m, IrStage::High, "OP_CHOLESKY missing kMatrixLeaf out");
    }
  }
  // P3-A: OP_ORDERING rejects Elem::I32 output when adjoint_mask != 0
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(3)));
    KernelSite os;
    if (bind_kernel_site(
            stanli::OP_ORDERING,
            static_cast<uint8_t>(stanli::BuiltinOrdering::IndicesAsc), {3}, 3,
            {}, nullptr, &os)) {
      os.adjoint_mask = 1u;
      const uint32_t sid = b.add_site(os);
      (void)b.call_kernel(sid, {d}, {Type::dyn_vec(Elem::I32)});
      expect_rejected(m, IrStage::High, "OP_ORDERING I32 out with adj_mask!=0");
    }
  }
  // P3-A R2: DynStore and DynScatter reject kMatrixLeaf mismatch
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId mat =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(2)}, Elem::F64,
                    DynInitKind::Zero, ValueId{}, true);
    (void)b.emit1(OpKind::DynStore, 0,
                  {mat, b.constant_i32(0), b.constant_i32(0), b.constant(1.0)},
                  Type::dyn(2, Elem::F64));
    expect_rejected(m, IrStage::High, "DynStore kMatrixLeaf mismatch");
  }
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId mat =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(2)}, Elem::F64,
                    DynInitKind::Zero, ValueId{}, true);
    const ValueId idx = b.constant_ivec({0});
    const ValueId vals = b.constant_vec({1.0});
    (void)b.emit1(OpKind::DynScatterAssign, 0, {mat, idx, vals},
                  Type::dyn(2, Elem::F64));
    expect_rejected(m, IrStage::High, "DynScatter kMatrixLeaf mismatch");
  }
  // P3-A: DynBuf frozen ABI offsets & checked_dyn_bytes
  rep.record_check(DynBuf::check_frozen_layout() && sizeof(DynBuf) == 64,
                   "DynBuf frozen layout");
  rep.record_check(checked_dyn_bytes(0) == 0 && checked_dyn_bytes(4) == 32,
                   "checked_dyn_bytes valid");
  {
    bool neg_threw = false;
    try {
      (void)checked_dyn_bytes(-1);
    } catch (const std::domain_error&) {
      neg_threw = true;
    }
    rep.record_check(neg_threw, "checked_dyn_bytes negative throws");
  }
  // P3-A: dyn_storage_offset parity for matrix_leaf vs array across rank 1..4
  {
    const int32_t d1[4] = {4, 1, 1, 1};
    const int64_t i1[4] = {3, 0, 0, 0};
    rep.record_check(dyn_storage_offset(1, d1, i1, false) == 3, "offset rank1");
    const int32_t d2[4] = {2, 3, 1, 1};
    const int64_t i2b[4] = {0, 1, 0, 0};
    rep.record_check(dyn_storage_offset(2, d2, i2b, true) == 2 &&
                         dyn_storage_offset(2, d2, i2b, false) == 1,
                     "offset rank2 mat!=array");
    const int32_t d3[4] = {2, 3, 4, 1};
    const int64_t i3[4] = {1, 1, 2, 0};
    rep.record_check(dyn_storage_offset(3, d3, i3, true) == 19 &&
                         dyn_storage_offset(3, d3, i3, false) == 18,
                     "offset rank3 mat!=array");
    const int32_t d4[4] = {2, 3, 2, 4};
    const int64_t i4[4] = {1, 2, 0, 3};
    rep.record_check(dyn_storage_offset(4, d4, i4, true) == 46 &&
                         dyn_storage_offset(4, d4, i4, false) == 43,
                     "offset rank4 mat!=array");
  }
  // P3-A: kMatrixLeaf preserved across Copy, DynStore, and outer DynView;
  //       cleared on 1D DynView / DynGather.
  {
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    ValueId mat = b.dyn_alloc({b.constant_i32(2), b.constant_i32(3)}, Elem::F64,
                              DynInitKind::Zero, ValueId{}, true);
    ValueId cp = b.emit1(OpKind::Copy, 0, {mat}, m.type(mat));
    ValueId st = b.dyn_store(cp, {b.constant_i32(0), b.constant_i32(1)},
                             b.constant(1.5));
    ValueId arr_mat =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(2), b.constant_i32(3)},
                    Elem::F64, DynInitKind::Zero, ValueId{}, true);
    ValueId outer_view =
        b.dyn_view_nd(arr_mat, b.constant_i32(0), b.constant_i32(6),
                      {b.constant_i32(2), b.constant_i32(3)}, Elem::F64, true);
    ValueId col_view =
        b.dyn_view(st, b.constant_i32(0), b.constant_i32(2), Elem::F64);
    ValueId gth = b.dyn_gather(col_view, b.constant_ivec({0, 1}));
    rep.record_check(m.type(cp).has(kMatrixLeaf), "Copy preserves kMatrixLeaf");
    rep.record_check(m.type(st).has(kMatrixLeaf),
                     "DynStore preserves kMatrixLeaf");
    rep.record_check(m.type(outer_view).has(kMatrixLeaf),
                     "outer DynView preserves kMatrixLeaf");
    rep.record_check(!m.type(col_view).has(kMatrixLeaf),
                     "1D DynView clears kMatrixLeaf");
    rep.record_check(!m.type(gth).has(kMatrixLeaf),
                     "DynGather clears kMatrixLeaf");
    rep.record_check(verify_module(m, IrStage::High, nullptr, "kMatrixLeaf"),
                     "kMatrixLeaf preservation verifies");
  }
  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 3: ops_and_ad
// ---------------------------------------------------------------------------
void suite_ops_and_ad(EvidenceReporter& rep) {
  // Ranks 1..4, all 4 DynInitKinds, elem I32, and large->small->empty->large.
  rep.begin_case("p1.ops.ranks_init_and_lifecycle", "interp");
  {
    // Rank 1..4 alloc/store/load + FD.
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId s = b.param(Type::scalar());
    // Rank 1 with ScalarFill
    const ValueId r1 =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::ScalarFill, s);
    // Rank 2 with Zero + store
    const ValueId r2z = b.dyn_alloc({b.constant_i32(2), b.constant_i32(3)},
                                    Elem::F64, DynInitKind::Zero);
    const ValueId r2 =
        b.dyn_store(r2z, {b.constant_i32(1), b.constant_i32(2)}, s);
    // Rank 3
    const ValueId r3z =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(2), b.constant_i32(2)},
                    Elem::F64, DynInitKind::Zero);
    const ValueId r3 = b.dyn_store(
        r3z, {b.constant_i32(1), b.constant_i32(0), b.constant_i32(1)},
        b.binary(BinaryOp::Mul, s, b.constant(2.0)));
    // Rank 4
    const ValueId r4z = b.dyn_alloc({b.constant_i32(2), b.constant_i32(1),
                                     b.constant_i32(2), b.constant_i32(2)},
                                    Elem::F64, DynInitKind::Zero);
    const ValueId r4 = b.dyn_store(r4z,
                                   {b.constant_i32(1), b.constant_i32(0),
                                    b.constant_i32(1), b.constant_i32(0)},
                                   b.binary(BinaryOp::Mul, s, b.constant(3.0)));
    // SentinelNaN and I32 SentinelIntMin checks.
    const ValueId d_nan =
        b.dyn_alloc({b.constant_i32(2)}, Elem::F64, DynInitKind::SentinelNaN);
    const ValueId d_i32 = b.dyn_alloc({b.constant_i32(2)}, Elem::I32,
                                      DynInitKind::SentinelIntMin);
    const ValueId d_i32_w =
        b.dyn_store(d_i32, {b.constant_i32(1)}, b.constant_i32(7));
    const ValueId iv = b.dyn_load(d_i32_w, {b.constant_i32(1)});
    const ValueId iv0 = b.dyn_load(d_i32_w, {b.constant_i32(0)});
    const ValueId nan0 = b.dyn_load(d_nan, {b.constant_i32(0)});
    const ValueId sum = b.binary(
        BinaryOp::Add,
        b.binary(BinaryOp::Add, b.dyn_load(r1, {b.constant_i32(2)}),
                 b.dyn_load(r2, {b.constant_i32(1), b.constant_i32(2)})),
        b.binary(BinaryOp::Add,
                 b.dyn_load(r3, {b.constant_i32(1), b.constant_i32(0),
                                 b.constant_i32(1)}),
                 b.dyn_load(r4, {b.constant_i32(1), b.constant_i32(0),
                                 b.constant_i32(1), b.constant_i32(0)})));
    b.set_results(
        {sum, nan0, b.cast(CastOp::ToF64, iv), b.cast(CastOp::ToF64, iv0)});
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, kNone, fn);
    const double sv = 2.5;
    double out[4] = {};
    r.write_array(&sv, out);
    rep.check_near(out[0], 2.5 * (1 + 1 + 2 + 3), 1e-12, "ranks 1..4 sum");
    rep.record_check(std::isnan(out[1]), "SentinelNaN produces NaN");
    rep.check_near(out[2], 7.0, 1e-12, "I32 DynStore/DynLoad roundtrip");
    rep.check_near(out[3],
                   static_cast<double>(std::numeric_limits<int32_t>::min()),
                   1e-3, "SentinelIntMin produces INT32_MIN");
    // FD on log-prob scalar result (rebuild with target_add for gradient).
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n_d = b.param(Type::scalar());
    const ValueId s = b.param(Type::scalar());
    const ValueId n = b.cast(CastOp::ToI32, n_d);
    const ValueId d = b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill, s);
    const ValueId dim = b.dyn_dim(d, 0);
    const ValueId dim_f = b.cast(CastOp::ToF64, dim);
    const ValueId bonus = b.if_else(
        b.cmp(CmpOp::Gt, dim, b.constant_i32(0)),
        [&]() {
          return std::vector<ValueId>{b.dyn_load(d, {b.constant_i32(0)})};
        },
        [&]() { return std::vector<ValueId>{b.constant(0.0)}; })[0];
    b.target_add(b.binary(BinaryOp::Add, dim_f, bonus));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    // large -> small -> empty -> large
    for (int sz : {32, 3, 0, 17, 1}) {
      const double x[2] = {static_cast<double>(sz), 4.0};
      double g[2] = {};
      const double lp = r.gradient(x, 1.0, g);
      rep.check_near(lp, static_cast<double>(sz) + (sz > 0 ? 4.0 : 0.0), 1e-12,
                     "lifecycle sz=" + std::to_string(sz) + " lp");
      rep.check_near(g[1], sz > 0 ? 1.0 : 0.0, 1e-12,
                     "lifecycle sz=" + std::to_string(sz) + " grad");
    }
  }
  rep.end_case();

  // Transitive DynView borrow blocks plan_in_place on BOTH DynStore and Insert.
  rep.begin_case("p1.ops.view_transitive_borrow", "interp");
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(6));
    const ValueId s = b.param(Type::scalar());
    const ValueId base = b.dyn_materialize(x);
    // Transitive view: v1 = view(base, 1, 4), v2 = view(v1, 1, 2) -> base[2..4)
    const ValueId v1 = b.dyn_view(base, b.constant_i32(1), b.constant_i32(4));
    const ValueId v2 = b.dyn_view(v1, b.constant_i32(1), b.constant_i32(2));
    const ValueId base2 = b.dyn_store(base, {b.constant_i32(2)}, s);
    // Static Insert on borrowed static vector.
    const ValueId sx = b.param(Type::vec(4));
    const ValueId sv = b.dyn_view(sx, b.constant_i32(1), b.constant_i32(2));
    const ValueId sx2 =
        b.emit1(OpKind::Insert, 0, {sx, b.constant_i32(1), s}, Type::vec(4));
    b.target_add(b.binary(
        BinaryOp::Add,
        b.binary(BinaryOp::Add,
                 b.binary(BinaryOp::Mul, b.dyn_load(v2, {b.constant_i32(0)}),
                          b.constant(7.0)),
                 b.binary(BinaryOp::Mul, b.dyn_load(base2, {b.constant_i32(2)}),
                          b.constant(-5.0))),
        b.binary(BinaryOp::Add,
                 b.binary(BinaryOp::Mul, b.dyn_load(sv, {b.constant_i32(0)}),
                          b.constant(11.0)),
                 b.binary(BinaryOp::Mul,
                          b.emit1(OpKind::Gather, 0, {sx2, b.constant_i32(1)},
                                  Type::scalar()),
                          b.constant(-3.0)))));
    const AdResult ad = prepare_ad(rep, m, fn);
    rep.record_check(!has_any_inplace_store(m, fn),
                     "transitive DynView blocks kDynStoreInPlace");
    rep.record_check(!shares_storage(m, sx, sx2),
                     "DynView blocks static Insert in-place aliasing");
    InterpRunner r(m, ad, fn);
    check_fd_dual_step(rep, r,
                       {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -2.0, 0.5, 1.5, 2.5, 3.5},
                       "transitive_borrow");
  }
  rep.end_case();

  // Hand-checked scatter canary + 3-way dup + overlapping RHS + gather.
  rep.begin_case("p1.ops.scatter_canary_and_gather", "interp");
  {
    // Assign canary: base=[a,b,c], idx=[2,2], rhs=[u,v] -> [a,b,v]
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId base = b.dyn_materialize(b.param(Type::vec(3)));
    const ValueId rhs = b.dyn_materialize(b.param(Type::vec(2)));
    const ValueId out =
        b.dyn_scatter_assign(base, b.constant_ivec({2, 2}), rhs);
    b.target_add(
        b.binary(BinaryOp::Add,
                 b.binary(BinaryOp::Add, b.dyn_load(out, {b.constant_i32(0)}),
                          b.dyn_load(out, {b.constant_i32(1)})),
                 b.binary(BinaryOp::Mul, b.dyn_load(out, {b.constant_i32(2)}),
                          b.constant(10.0))));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    const std::vector<double> x = {1.0, 2.0, 3.0, 100.0, 200.0};
    RefArray rb = RefArray::make({3});
    rb.data = {1.0, 2.0, 3.0};
    const RefArray want = rb.scatter_assign({2, 2}, {100.0, 200.0});
    std::vector<double> g(5, 0.0);
    const double lp = r.gradient(x.data(), 1.0, g.data());
    rep.check_near(lp, want.data[0] + want.data[1] + 10.0 * want.data[2], 1e-12,
                   "scatter_assign canary lp");
    rep.check_near(g[0], 1.0, 1e-12, "canary d/da");
    rep.check_near(g[1], 1.0, 1e-12, "canary d/db");
    rep.check_near(g[2], 0.0, 1e-12, "canary d/dc masked");
    rep.check_near(g[3], 0.0, 1e-12, "canary d/du overwritten");
    rep.check_near(g[4], 10.0, 1e-12, "canary d/dv winner");
    check_fd_grad(rep, r, x, "scatter_assign canary FD");
  }
  {
    // Add canary: base=[a,b,c], idx=[2,2], rhs=[u,v] -> [a,b,c+u+v]
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId base = b.dyn_materialize(b.param(Type::vec(3)));
    const ValueId rhs = b.dyn_materialize(b.param(Type::vec(2)));
    const ValueId out = b.dyn_scatter_add(base, b.constant_ivec({2, 2}), rhs);
    b.target_add(b.binary(BinaryOp::Mul, b.dyn_load(out, {b.constant_i32(2)}),
                          b.constant(10.0)));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    const std::vector<double> x = {1.0, 2.0, 3.0, 100.0, 200.0};
    std::vector<double> g(5, 0.0);
    const double lp = r.gradient(x.data(), 1.0, g.data());
    rep.check_near(lp, 3030.0, 1e-12, "scatter_add canary lp");
    rep.check_near(g[2], 10.0, 1e-12, "add canary d/dc");
    rep.check_near(g[3], 10.0, 1e-12, "add canary d/du");
    rep.check_near(g[4], 10.0, 1e-12, "add canary d/dv");
    check_fd_grad(rep, r, x, "scatter_add canary FD");
  }
  {
    // Regression: DynScatterAdd with active DynAlloc base and constant RHS
    // must not share an adjoint cell between base and output (direct or via
    // an enclosing For loop), otherwise release_defs() zeroes grad(p).
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar());
    const ValueId x =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::ScalarFill, p);
    const ValueId y = b.dyn_scatter_add(x, b.constant_ivec({0, 2}),
                                        b.constant_vec({1.0, 2.0}));
    const ValueId ny = b.dyn_narrow_to_static(y, Type::vec(3));
    b.target_add(
        b.binary(BinaryOp::Add,
                 b.binary(BinaryOp::Add, b.extract(ny, {b.constant_i32(0)}),
                          b.extract(ny, {b.constant_i32(1)})),
                 b.extract(ny, {b.constant_i32(2)})));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    double g[1] = {};
    const double lp = r.gradient((const double[]){4.0}, 1.0, g);
    rep.check_near(lp, 15.0, 1e-12, "scatter_add active base lp");
    rep.check_near(g[0], 3.0, 1e-12, "scatter_add active base d/dp == 3");
    check_fd_grad(rep, r, {4.0}, "scatter_add active base FD");
  }
  {
    // Same regression inside a rolled For loop and with DynScatterAssign.
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::scalar());
    const ValueId q = b.param(Type::scalar());
    const ValueId x0 =
        b.dyn_alloc({b.constant_i32(3)}, Elem::F64, DynInitKind::ScalarFill, p);
    const ValueId xf = b.for_loop(
        b.constant_i32(0), b.constant_i32(1), {x0},
        [&](ValueId, const std::vector<ValueId>& acc) {
          return std::vector<ValueId>{b.dyn_scatter_add(
              acc[0], b.constant_ivec({0, 2}), b.constant_vec({1.0, 2.0}))};
        })[0];
    const ValueId qv = b.emit1(OpKind::Broadcast, 0, {q}, Type::vec(1));
    const ValueId xa = b.dyn_scatter_assign(xf, b.constant_ivec({1}), qv);
    const ValueId na = b.dyn_narrow_to_static(xa, Type::vec(3));
    b.target_add(
        b.binary(BinaryOp::Add,
                 b.binary(BinaryOp::Add, b.extract(na, {b.constant_i32(0)}),
                          b.extract(na, {b.constant_i32(1)})),
                 b.extract(na, {b.constant_i32(2)})));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    double g[2] = {};
    const double lp = r.gradient((const double[]){4.0, 7.0}, 1.0, g);
    rep.check_near(lp, 21.0, 1e-12, "scatter_add loop + assign lp");
    rep.check_near(g[0], 2.0, 1e-12, "scatter_add loop + assign d/dp == 2");
    rep.check_near(g[1], 1.0, 1e-12, "scatter_add loop + assign d/dq == 1");
    check_fd_grad(rep, r, {4.0, 7.0}, "scatter_add loop + assign FD");
  }
  {
    // Overlapping RHS in both directions + 3-way dup + gather.
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.dyn_materialize(b.param(Type::vec(5)));
    const ValueId rhs_fwd = b.dyn_view(x, b.constant_i32(0), b.constant_i32(3));
    const ValueId s1 =
        b.dyn_scatter_assign(x, b.constant_ivec({1, 2, 3}), rhs_fwd);
    const ValueId rhs_rev =
        b.dyn_view(s1, b.constant_i32(2), b.constant_i32(3));
    const ValueId s2 =
        b.dyn_scatter_assign(s1, b.constant_ivec({0, 1, 2}), rhs_rev);
    const ValueId s3 =
        b.dyn_scatter_add(s2, b.constant_ivec({1, 1, 1}),
                          b.dyn_gather(s2, b.constant_ivec({0, 3, 4})));
    ValueId acc = b.constant(0.0);
    for (int i = 0; i < 5; ++i)
      acc =
          b.binary(BinaryOp::Add, acc,
                   b.binary(BinaryOp::Mul, b.dyn_load(s3, {b.constant_i32(i)}),
                            b.constant(double(i + 1))));
    b.target_add(acc);
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    check_fd_dual_step(rep, r, {1.0, 2.0, 3.0, 4.0, 5.0}, "overlap_both_dirs");
  }
  rep.end_case();

  // DynMaterialize, DynNarrowToStatic (incl. mismatched same-len reject), pass
  // gating.
  rep.begin_case("p1.ops.materialize_narrow_and_gating", "interp");
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(4));
    const ValueId d = b.dyn_materialize(x);
    const ValueId n = b.dyn_narrow_to_static(d, Type::vec(4));
    b.target_add(b.binary(
        BinaryOp::Add,
        b.emit1(OpKind::Gather, 0, {n, b.constant_i32(0)}, Type::scalar()),
        b.emit1(OpKind::Gather, 0, {n, b.constant_i32(3)}, Type::scalar())));
    // Run full optimizer passes to confirm pass gating leaves dynamic IR valid.
    const AdResult ad = prepare_ad(rep, m, fn, {}, true);
    InterpRunner r(m, ad, fn);
    check_fd_grad(rep, r, {1.0, 2.0, 3.0, 4.0}, "materialize_narrow_opt");
  }
  {
    // Rank mismatch ([4] -> [2, 2]) caught statically by verifier (R6).
    Module m;
    Builder b(m);
    (void)b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(4));
    const ValueId d = b.dyn_materialize(x);
    const ValueId bad = b.dyn_narrow_to_static(d, Type::mat(2, 2));
    b.set_results(std::vector<ValueId>{bad});
    VerifyError err;
    rep.record_check(!verify_module(m, IrStage::High, &err, "narrow rank"),
                     "DynNarrowToStatic verifier rejects [4]->[2,2]");
  }
  {
    // Same rank & element count (4), mismatched dims ([4,1] -> [2,2]) throws at
    // runtime.
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId d = b.dyn_alloc({b.constant_i32(4), b.constant_i32(1)},
                                  Elem::F64, DynInitKind::ScalarFill, x);
    const ValueId bad = b.dyn_narrow_to_static(d, Type::mat(2, 2));
    b.set_results(std::vector<ValueId>{bad});
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    const double xv = 2.0;
    rep.record_check(throws_any([&] { (void)r.forward_double(&xv); }),
                     "DynNarrowToStatic runtime rejects [4,1]->[2,2]");
  }
  rep.end_case();

  // Canonical IrFrame::adj cells across If / For / While.
  rep.begin_case("p1.ops.adj_cells_control_flow", "interp");
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(4));
    const ValueId flag = b.param(Type::scalar());
    const ValueId d0 = b.dyn_materialize(x);
    const ValueId d1 = b.if_else(
        b.cmp(CmpOp::Gt, flag, b.constant(0.0)),
        [&]() {
          return std::vector<ValueId>{b.dyn_store(
              d0, {b.constant_i32(1)},
              b.binary(BinaryOp::Mul, b.dyn_load(d0, {b.constant_i32(0)}),
                       b.constant(3.0)))};
        },
        [&]() {
          return std::vector<ValueId>{b.dyn_store(
              d0, {b.constant_i32(2)},
              b.binary(BinaryOp::Mul, b.dyn_load(d0, {b.constant_i32(3)}),
                       b.constant(-2.0)))};
        })[0];
    const ValueId d2 = b.for_loop(
        b.constant_i32(0), b.constant_i32(5), {d1},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId j = b.binary(BinaryOp::IMod, i, b.constant_i32(4));
          const ValueId v = b.dyn_load(c[0], {j});
          return std::vector<ValueId>{
              b.dyn_store(c[0], {j}, b.binary(BinaryOp::Add, v, v))};
        })[0];
    ValueId acc = b.constant(0.0);
    for (int k = 0; k < 4; ++k)
      acc =
          b.binary(BinaryOp::Add, acc,
                   b.binary(BinaryOp::Mul, b.dyn_load(d2, {b.constant_i32(k)}),
                            b.constant(double(k + 1))));
    b.target_add(acc);
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    check_fd_grad(rep, r, {1.0, 2.0, 3.0, 4.0, 1.0}, "if_for_then");
    check_fd_grad(rep, r, {1.0, 2.0, 3.0, 4.0, -1.0}, "if_for_else");
  }
  rep.end_case();

  // R1 (P0): loop-carried dynamic value MUST retain its previous contents when
  // the next iteration allocates & grows fresh (prev = fresh).
  rep.begin_case("p1.ops.r1_carried_r3_swap", "interp");
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId s = b.param(Type::scalar());
    const ValueId init_prev =
        b.dyn_alloc({b.constant_i32(2)}, Elem::F64, DynInitKind::ScalarFill, s);
    const std::vector<ValueId> out = b.for_loop(
        b.constant_i32(1), b.constant_i32(5), {b.constant(0.0), init_prev},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId n = b.binary(BinaryOp::IMul, i, b.constant_i32(16));
          const ValueId fresh =
              b.dyn_alloc({n}, Elem::F64, DynInitKind::ScalarFill,
                          b.binary(BinaryOp::Add, s, b.cast(CastOp::ToF64, i)));
          const ValueId prev0 = b.dyn_load(c[1], {b.constant_i32(0)});
          const ValueId acc = b.binary(BinaryOp::Add, c[0], prev0);
          return std::vector<ValueId>{acc, fresh};
        });
    b.target_add(out[0]);
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    const double sv = 3.0;
    double g = 0.0;
    const double lp = r.gradient(&sv, 1.0, &g);
    rep.check_near(lp, 5.0 * sv + 10.0, 1e-12, "R1 carried prev lp");
    rep.check_near(g, 5.0, 1e-12, "R1 carried prev grad");
    check_fd_grad(rep, r, {3.0}, "R1 carried prev FD");
  }
  // R3 (P1): parallel swap transfer (a, b) = (b, a) on rank-2 dynamic buffers.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId y = b.param(Type::scalar());
    const ValueId a0 = b.dyn_alloc({b.constant_i32(2), b.constant_i32(2)},
                                   Elem::F64, DynInitKind::ScalarFill, x);
    const ValueId b0 = b.dyn_alloc({b.constant_i32(3), b.constant_i32(2)},
                                   Elem::F64, DynInitKind::ScalarFill, y);
    const std::vector<ValueId> s1 =
        b.for_loop(b.constant_i32(0), b.constant_i32(0), {a0, b0},
                   [&](ValueId, const std::vector<ValueId>& c) {
                     return std::vector<ValueId>{c[1], c[0]};
                   });
    b.target_add(b.binary(
        BinaryOp::Add,
        b.binary(BinaryOp::Mul,
                 b.dyn_load(s1[0], {b.constant_i32(2), b.constant_i32(1)}),
                 b.constant(3.0)),
        b.binary(BinaryOp::Mul,
                 b.dyn_load(s1[1], {b.constant_i32(1), b.constant_i32(1)}),
                 b.constant(5.0))));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    const double xv[2] = {2.0, 7.0};
    double gv[2] = {};
    const double lp = r.gradient(xv, 1.0, gv);
    rep.check_near(lp, 3.0 * 7.0 + 5.0 * 2.0, 1e-12, "R3 rank-2 swap lp");
    rep.check_near(gv[0], 5.0, 1e-12, "R3 rank-2 swap d/dx");
    rep.check_near(gv[1], 3.0, 1e-12, "R3 rank-2 swap d/dy");
  }
  // R2 #1a: Empty [0, 3] and [3, 0] matrix dimensions MUST survive If/For
  // carried transfer through full prepare_ad + execution.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId cond =
        b.cmp(CmpOp::Gt, b.param(Type::scalar()), b.constant(0.0));
    const ValueId m03 =
        b.dyn_alloc({b.constant_i32(0), b.constant_i32(3)}, Elem::F64);
    const ValueId m30 =
        b.dyn_alloc({b.constant_i32(3), b.constant_i32(0)}, Elem::F64);
    const auto carried_if = b.if_else(
        cond, [&]() { return std::vector<ValueId>{m03, m30}; },
        [&]() { return std::vector<ValueId>{m03, m30}; });
    const auto carried_for =
        b.for_loop(b.constant_i32(0), b.constant_i32(2), carried_if,
                   [&](ValueId, const std::vector<ValueId>& c) { return c; });
    b.set_results({b.cast(CastOp::ToF64, b.dyn_dim(carried_for[0], 0)),
                   b.cast(CastOp::ToF64, b.dyn_dim(carried_for[0], 1)),
                   b.cast(CastOp::ToF64, b.dyn_dim(carried_for[1], 0)),
                   b.cast(CastOp::ToF64, b.dyn_dim(carried_for[1], 1))});
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, kNone, fn);
    const double xv = 1.0;
    double out[4] = {-1.0, -1.0, -1.0, -1.0};
    r.write_array(&xv, out);
    rep.check_near(out[0], 0.0, 0.0, "empty If/For [0,3] dim0 preserved");
    rep.check_near(out[1], 3.0, 0.0, "empty If/For [0,3] dim1 preserved");
    rep.check_near(out[2], 3.0, 0.0, "empty If/For [3,0] dim0 preserved");
    rep.check_near(out[3], 0.0, 0.0, "empty If/For [3,0] dim1 preserved");
  }
  // R2 #1b: Empty [0, 3] and [3, 0] matrix dimensions MUST survive
  // TapePushF64/TapePopF64 LIFO round-trip.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    (void)b.param(Type::scalar());
    const ValueId m03 =
        b.dyn_alloc({b.constant_i32(0), b.constant_i32(3)}, Elem::F64);
    const ValueId m30 =
        b.dyn_alloc({b.constant_i32(3), b.constant_i32(0)}, Elem::F64);
    b.emit(OpKind::TapePushF64, 0, {m03, m30}, {}, 0, 0, kEffect);
    // TapePopF64 pops outputs in LIFO order: k=1 gets m30, k=0 gets m03.
    const ValueId pm0 = b.new_value(Type::dyn_mat());
    const ValueId pm1 = b.new_value(Type::dyn_mat());
    b.emit(OpKind::TapePopF64, 0, {}, {pm0, pm1}, 0, 0, kEffect);
    b.set_results({b.cast(CastOp::ToF64, b.dyn_dim(pm0, 0)),
                   b.cast(CastOp::ToF64, b.dyn_dim(pm0, 1)),
                   b.cast(CastOp::ToF64, b.dyn_dim(pm1, 0)),
                   b.cast(CastOp::ToF64, b.dyn_dim(pm1, 1))});
    lower_to_core(m);
    layout_values(m);
    expect_valid(rep, m, IrStage::Core, "empty [0,3]/[3,0] tape Core valid");
    AdResult ad;
    InterpRunner r(m, ad, kNone, fn);
    const double xv = 1.0;
    double out[4] = {-1.0, -1.0, -1.0, -1.0};
    r.write_array(&xv, out);
    rep.check_near(out[0], 0.0, 0.0, "empty tape [0,3] dim0 preserved");
    rep.check_near(out[1], 3.0, 0.0, "empty tape [0,3] dim1 preserved");
    rep.check_near(out[2], 3.0, 0.0, "empty tape [3,0] dim0 preserved");
    rep.check_near(out[3], 0.0, 0.0, "empty tape [3,0] dim1 preserved");
  }
  // R2 #2: Dynamic Copy survives verify_module, stays OpKind::Copy through
  // lower_to_core (never lowered to Reshape), preserves [0,3] dims, and makes
  // an independent deep copy.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId x = b.param(Type::scalar());
    const ValueId d =
        b.dyn_alloc({b.constant_i32(2)}, Elem::F64, DynInitKind::ScalarFill, x);
    const ValueId dc = b.emit1(OpKind::Copy, 0, {d}, Type::dyn_vec());
    const ValueId d_mod = b.dyn_store(
        d, {b.constant_i32(0)}, b.binary(BinaryOp::Add, x, b.constant(10.0)));
    const ValueId e03 =
        b.dyn_alloc({b.constant_i32(0), b.constant_i32(3)}, Elem::F64);
    const ValueId e03_c = b.emit1(OpKind::Copy, 0, {e03}, Type::dyn_mat());
    b.set_results({b.dyn_load(dc, {b.constant_i32(0)}),
                   b.dyn_load(d_mod, {b.constant_i32(0)}),
                   b.cast(CastOp::ToF64, b.dyn_dim(e03_c, 0)),
                   b.cast(CastOp::ToF64, b.dyn_dim(e03_c, 1))});
    expect_valid(rep, m, IrStage::High, "dynamic Copy High valid");
    lower_to_core(m);
    layout_values(m);
    expect_valid(rep, m, IrStage::Core, "dynamic Copy Core valid");
    bool saw_copy = false, saw_dyn_reshape = false;
    for (const Region& reg : m.regions) {
      for (OpId oi : reg.ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::Copy) saw_copy = true;
        if (op.kind == OpKind::Reshape &&
            (m.type(m.in(op, 0)).is_dyn() || m.type(m.out(op, 0)).is_dyn()))
          saw_dyn_reshape = true;
      }
    }
    rep.record_check(saw_copy && !saw_dyn_reshape,
                     "lower_to_core preserves dynamic Copy (no Reshape)",
                     "saw_copy=" + std::to_string(saw_copy) +
                         " saw_dyn_reshape=" + std::to_string(saw_dyn_reshape));
    AdResult ad;
    InterpRunner r(m, ad, kNone, fn);
    const double xv = 5.0;
    double out[4] = {};
    r.write_array(&xv, out);
    rep.check_near(out[0], 5.0, 1e-12, "dynamic Copy independent of store");
    rep.check_near(out[1], 15.0, 1e-12, "dynamic Copy source mutated");
    rep.check_near(out[2], 0.0, 0.0, "dynamic Copy [0,3] dim0");
    rep.check_near(out[3], 3.0, 0.0, "dynamic Copy [0,3] dim1");
  }
  // Rank 5 & 6 dynamic containers: elemwise, reduction, indexing, empty inner
  // dim, DynDim axes 4..5, tape push/pop, and reverse-AD finite-difference.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId y = b.param(Type::scalar());
    const ValueId d5 =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(2), b.constant_i32(1),
                     b.constant_i32(2), b.constant_i32(3)},
                    Elem::F64, DynInitKind::ScalarFill, x);
    // Elemwise + reduction loop along innermost dim of rank-5 array.
    const auto loop_res = b.for_loop(
        b.constant_i32(0), b.constant_i32(2), {b.constant(0.0), d5},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId v =
              b.dyn_load(c[1], {b.constant_i32(1), b.constant_i32(0),
                                b.constant_i32(0), b.constant_i32(1), i});
          const ValueId nv =
              b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, v, y),
                       b.cast(CastOp::ToF64, i));
          const ValueId st =
              b.dyn_store(c[1],
                          {b.constant_i32(1), b.constant_i32(0),
                           b.constant_i32(0), b.constant_i32(1), i},
                          nv);
          return std::vector<ValueId>{
              b.binary(
                  BinaryOp::Add, c[0],
                  b.dyn_load(st, {b.constant_i32(1), b.constant_i32(0),
                                  b.constant_i32(0), b.constant_i32(1), i})),
              st};
        });
    const ValueId d6 =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(1), b.constant_i32(2),
                     b.constant_i32(2), b.constant_i32(2), b.constant_i32(3)},
                    Elem::F64, DynInitKind::ScalarFill, y, true);
    const ValueId d6b =
        b.dyn_store(d6,
                    {b.constant_i32(1), b.constant_i32(0), b.constant_i32(1),
                     b.constant_i32(0), b.constant_i32(1), b.constant_i32(2)},
                    b.binary(BinaryOp::Mul, x, y));
    const ValueId e6 =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(0), b.constant_i32(3),
                     b.constant_i32(2), b.constant_i32(4), b.constant_i32(5)},
                    Elem::F64, DynInitKind::Zero);
    const ValueId dim_term =
        b.cast(CastOp::ToF64,
               b.binary(BinaryOp::IAdd, b.dyn_dim(loop_res[1], 4),
                        b.binary(BinaryOp::IAdd, b.dyn_dim(d6b, 5),
                                 b.binary(BinaryOp::IAdd, b.dyn_dim(e6, 1),
                                          b.dyn_dim(e6, 5)))));
    b.target_add(b.binary(
        BinaryOp::Add,
        b.binary(BinaryOp::Add, loop_res[0],
                 b.dyn_load(d6b, {b.constant_i32(1), b.constant_i32(0),
                                  b.constant_i32(1), b.constant_i32(0),
                                  b.constant_i32(1), b.constant_i32(2)})),
        b.binary(BinaryOp::Add,
                 b.dyn_load(d6b, {b.constant_i32(0), b.constant_i32(0),
                                  b.constant_i32(0), b.constant_i32(0),
                                  b.constant_i32(0), b.constant_i32(0)}),
                 dim_term)));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    // lp = sum_{i=0..2}(x*y + i) + x*y + y + (3 + 3 + 0 + 5) = 4*x*y + y + 14
    const std::vector<double> pt = {1.5, -2.0};
    double grad[2] = {};
    const double lp = r.gradient(pt.data(), 1.0, grad);
    rep.check_near(lp, 4.0 * 1.5 * (-2.0) + (-2.0) + 14.0, 1e-12,
                   "ranks 5..6 lp");
    check_fd_grad(rep, r, pt, "ranks 5..6 reverse AD vs FD", 1e-6, 1e-6);
  }
  rep.end_case();

  rep.begin_case("p1.ops.dyn_materialize_borrow_cow", "interp");
  {
    // Borrowing an immutable Const static vector via DynMaterialize with
    // kDynMaterializeBorrow must copy-on-write on a subsequent DynStore (never
    // mutating the source Const buffer and never marked kDynStoreInPlace).
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId src = b.constant_vec({10.0, 20.0, 30.0});
    const ValueId dv = b.dyn_materialize(src, Elem::F64);
    const OpId mat_oi{static_cast<uint32_t>(m.num_ops() - 1)};
    m.set_op_law(mat_oi, kDynMaterializeBorrow);
    const ValueId dw = b.dyn_store(dv, {b.constant_i32(1)},
                                   b.binary(BinaryOp::Add, x, b.constant(5.0)));
    const OpId store_oi{static_cast<uint32_t>(m.num_ops() - 1)};
    const ValueId orig = b.dyn_load(dv, {b.constant_i32(1)});
    const ValueId updated = b.dyn_load(dw, {b.constant_i32(1)});
    b.target_add(b.binary(BinaryOp::Add, orig, updated));
    const AdResult ad = prepare_ad(rep, m, fn);
    rep.record_check((m.op(store_oi).law & kDynStoreInPlace) == 0,
                     "DynStore over borrowed DynMaterialize is not in-place");
    InterpRunner r(m, ad, fn);
    const std::vector<double> pt = {2.5};
    double grad[1] = {};
    const double lp = r.gradient(pt.data(), 1.0, grad);
    rep.check_near(lp, 20.0 + 7.5, 1e-12,
                   "borrowed source unmutated after CoW");
    rep.check_near(grad[0], 1.0, 1e-12, "gradient == 1.0");
    // Re-evaluate at a second point to confirm constant pool remained intact.
    const double pt2[1] = {-1.0};
    const double lp2 = r.gradient(pt2, 1.0, grad);
    rep.check_near(lp2, 20.0 + 4.0, 1e-12, "second eval sees intact Const");
  }
  {
    // Borrowing a zero-length static Const must produce DynBuf::empty (null
    // ptr), preserving the DynBuf invariant.
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId src = b.emit1(OpKind::Const, 0, {}, Type::vec(0), 0, 0);
    const ValueId dv = b.dyn_materialize(src, Elem::F64);
    const OpId mat_oi{static_cast<uint32_t>(m.num_ops() - 1)};
    m.set_op_law(mat_oi, kDynMaterializeBorrow);
    b.target_add(b.cast(CastOp::ToF64, b.dyn_dim(dv, 0)));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    const double lp = r.gradient(nullptr, 1.0, nullptr);
    rep.check_near(lp, 0.0, 1e-12, "zero-length borrowed DynMaterialize");
  }
  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 4: tape
// ---------------------------------------------------------------------------
void suite_tape(EvidenceReporter& rep) {
  rep.begin_case("p1.tape.deepcopy_and_multisweep", "interp");
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  const ValueId s = b.param(Type::scalar());
  const ValueId lens = b.constant_ivec({0, 1, 7, 2, 0, 9});
  const ValueId acc = b.for_loop(
      b.constant_i32(0), b.constant_i32(5), {b.constant(0.0)},
      [&](ValueId i, const std::vector<ValueId>& c) {
        const ValueId len =
            b.emit1(OpKind::Gather, 0, {lens, i}, Type::scalar(Elem::I32));
        const ValueId buf =
            b.dyn_alloc({len}, Elem::F64, DynInitKind::ScalarFill, s);
        // Overwrite buf after creating it (exercises deep-copy tape snapshot).
        const ValueId sum = b.if_else(
            b.cmp(CmpOp::Gt, len, b.constant_i32(0)),
            [&]() {
              const ValueId v0 = b.dyn_load(buf, {b.constant_i32(0)});
              const ValueId b2 = b.dyn_store(buf, {b.constant_i32(0)},
                                             b.binary(BinaryOp::Mul, v0, s));
              return std::vector<ValueId>{b.dyn_load(b2, {b.constant_i32(0)})};
            },
            [&]() { return std::vector<ValueId>{b.constant(0.0)}; })[0];
        return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], sum)};
      })[0];
  b.target_add(acc);
  AdOptions opt;
  opt.joint = false;
  opt.multi_sweep = true;
  const AdResult ad = prepare_ad(rep, m, fn, opt);
  InterpRunner r(m, ad, fn);
  const double sv = 3.0;
  // 4 non-empty iterations (1, 7, 2, 9): each contributes s*s = 9 -> total 36,
  // d/ds = 4 * 2 * s = 24.
  const double lp = r.forward(&sv);
  rep.check_near(lp, 36.0, 1e-12, "tape varying lengths lp");
  double g1 = 0.0, g2 = 0.0, g3 = 0.0;
  const double seed2 = -3.5, seed3 = 4.25;
  r.reverse(nullptr, 1.0, &g1);
  r.reverse(nullptr, seed2, &g2);
  r.reverse(nullptr, seed3, &g3);
  rep.check_near(g1, 24.0, 1e-12, "tape multi_sweep g1");
  rep.check_near(g2, seed2 * 24.0, 1e-12, "tape multi_sweep g2");
  rep.check_near(g3, seed3 * 24.0, 1e-12, "tape multi_sweep g3");
  check_fd_dual_step(rep, r, {3.0}, "tape varying lengths FD");
  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 5: kernels
// ---------------------------------------------------------------------------
void suite_kernels(EvidenceReporter& rep) {
  rep.begin_case("p1.kernels.whitelist_and_fail_closed", "interp");

  // 1. Exhaustive fail-closed check across ALL opcodes 0..OP_COUNT_-1.
  const std::unordered_set<uint16_t> expected_whitelist = {
      stanli::OP_DOT,
      stanli::OP_SUM_VEC,
      stanli::OP_PROD_VEC,
      stanli::OP_LOG_SUM_EXP,
      stanli::OP_MEAN,
      stanli::OP_SD,
      stanli::OP_VARIANCE,
      stanli::OP_CHOLESKY,
      stanli::OP_LDLT_D,
      stanli::OP_DETERMINANT,
      stanli::OP_NORM2,
      stanli::OP_MULTI_NORMAL_CHOL_LPDF,
      stanli::OP_MDIVIDE_LEFT_TRI_LOW,
      stanli::OP_QUAD_FORM,
      stanli::OP_QUAD_FORM_SYM,
      stanli::OP_ORDERING,
  };
  for (uint16_t op = 0; op < static_cast<uint16_t>(stanli::OP_COUNT_); ++op) {
    const bool in_wl = expected_whitelist.count(op) != 0;
    const bool has_spec = dyn_kernel_spec(op) != nullptr;
    rep.record_check(in_wl == has_spec,
                     std::string("whitelist ") + stanli::opcode_name(op));
  }

  // 2. Non-whitelisted opcode fails closed at runtime.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    KernelSite exp_site;
    if (bind_kernel_site(stanli::OP_EXPV, 0, {2}, 2, {}, nullptr, &exp_site)) {
      const uint32_t sid = b.add_site(exp_site);
      const ValueId y = b.call_kernel(sid, {d}, {Type::dyn_vec()})[0];
      b.set_results({b.dyn_load(y, {b.constant_i32(0)})});
      VerifyError err;
      rep.record_check(!verify_module(m, IrStage::High, &err, "OP_EXPV"),
                       "non-whitelisted OP_EXPV fails closed at verifier");
    }
  }

  // 3. All 7 vector kernels alternating sizes 2 -> 7 -> 0 -> 3 at SAME site
  //    (for mean/sd/variance where len==0 is domain-rejected, test 2 -> 7 ->
  //    3).
  auto test_vec_kernel = [&](uint16_t opcode, const std::string& name,
                             bool allow_zero, bool binary) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(7));
    const ValueId y = b.param(Type::vec(7));
    const std::vector<int32_t> sz_list = allow_zero
                                             ? std::vector<int32_t>{2, 7, 0, 3}
                                             : std::vector<int32_t>{2, 7, 3};
    const ValueId lens = b.constant_ivec(sz_list);
    KernelSite site;
    const std::vector<int64_t> in_lens =
        binary ? std::vector<int64_t>{7, 7} : std::vector<int64_t>{7};
    rep.record_check(
        bind_kernel_site(opcode, 0, in_lens, 1, {}, nullptr, &site),
        "bind " + name);
    const uint32_t sid = b.add_site(site);
    const std::vector<int32_t> idata_snap = m.sites[sid].idata;
    const ValueId acc = b.for_loop(
        b.constant_i32(0),
        b.constant_i32(static_cast<int32_t>(sz_list.size()) - 1),
        {b.constant(0.0)}, [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId k =
              b.emit1(OpKind::Gather, 0, {lens, i}, Type::scalar(Elem::I32));
          const ValueId vx = b.dyn_view(x, b.constant_i32(0), k);
          std::vector<ValueId> args{vx};
          if (binary) args.push_back(b.dyn_view(y, b.constant_i32(0), k));
          const ValueId v = b.call_kernel(sid, args, {Type::scalar()})[0];
          return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], v)};
        })[0];
    b.set_results(std::vector<ValueId>{acc});
    AdOptions opt;
    opt.joint = false;
    opt.multi_sweep = true;
    const AdResult ad = prepare_ad(rep, m, fn, opt);
    InterpRunner r(m, ad, fn);
    const std::vector<double> xv = {0.7, 1.2,  0.5, 1.8, 0.9,  1.4, 0.6,
                                    1.1, -0.4, 0.8, 1.3, -0.7, 0.5, 1.5};
    const double lp = r.forward(xv.data());
    std::vector<double> g1(14, 0.0), g2(14, 0.0);
    const double s1 = 1.0, s2 = -2.0;
    r.reverse(&s1, 0.0, g1.data());
    r.reverse(&s2, 0.0, g2.data());
    rep.record_check(m.sites[sid].idata == idata_snap,
                     name + " site.idata immutable");
    rep.record_check(std::isfinite(lp), name + " finite lp");
    for (size_t k = 0; k < 14; ++k)
      rep.check_near(g2[k], s2 * g1[k], 1e-11,
                     name + " multi_sweep g[" + std::to_string(k) + "]");
    check_fd_grad(rep, r, xv, name + " FD");
  };
  test_vec_kernel(stanli::OP_DOT, "OP_DOT", true, true);
  test_vec_kernel(stanli::OP_SUM_VEC, "OP_SUM_VEC", true, false);
  test_vec_kernel(stanli::OP_PROD_VEC, "OP_PROD_VEC", true, false);
  test_vec_kernel(stanli::OP_LOG_SUM_EXP, "OP_LOG_SUM_EXP", true, false);
  test_vec_kernel(stanli::OP_MEAN, "OP_MEAN", false, false);
  test_vec_kernel(stanli::OP_SD, "OP_SD", false, false);
  test_vec_kernel(stanli::OP_VARIANCE, "OP_VARIANCE", false, false);

  // 4. Matrix kernels: OP_CHOLESKY, OP_MULTI_NORMAL_CHOL_LPDF (exact static
  //    parity), OP_MDIVIDE_LEFT_TRI_LOW, OP_QUAD_FORM, OP_QUAD_FORM_SYM.
  {
    // OP_CHOLESKY
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId a = b.param(Type::scalar());
    const ValueId bv = b.param(Type::scalar());
    const ValueId c = b.param(Type::scalar());
    ValueId mat = b.dyn_alloc({b.constant_i32(2), b.constant_i32(2)}, Elem::F64,
                              DynInitKind::Zero, ValueId{}, true);
    mat = b.dyn_store(mat, {b.constant_i32(0), b.constant_i32(0)}, a);
    mat = b.dyn_store(mat, {b.constant_i32(1), b.constant_i32(0)}, bv);
    mat = b.dyn_store(mat, {b.constant_i32(0), b.constant_i32(1)}, bv);
    mat = b.dyn_store(mat, {b.constant_i32(1), b.constant_i32(1)}, c);
    KernelSite cs;
    rep.record_check(
        bind_kernel_site(stanli::OP_CHOLESKY, 0, {4}, 4, {2}, nullptr, &cs),
        "bind OP_CHOLESKY");
    const uint32_t sid = b.add_site(cs);
    const ValueId L = b.call_kernel(sid, {mat}, {Type::dyn_mat()})[0];
    b.target_add(b.binary(
        BinaryOp::Add, b.dyn_load(L, {b.constant_i32(0), b.constant_i32(0)}),
        b.dyn_load(L, {b.constant_i32(1), b.constant_i32(1)})));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    check_fd_grad(rep, r, {4.0, 1.0, 3.0}, "dyn OP_CHOLESKY");
  }
  {
    // OP_MULTI_NORMAL_CHOL_LPDF: exact static-vs-dyn forward & gradient parity.
    auto run_mvn = [&](bool use_dyn, double& out_lp,
                       std::vector<double>& out_g) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      ValueId y = b.param(Type::vec(2));
      ValueId mu = b.param(Type::vec(2));
      ValueId L = b.param(Type::mat(2, 2));
      if (use_dyn) {
        y = b.dyn_materialize(y);
        mu = b.dyn_materialize(mu);
        L = b.dyn_materialize(L, Elem::F64, true);
      }
      KernelSite ms;
      rep.record_check(
          bind_kernel_site(stanli::OP_MULTI_NORMAL_CHOL_LPDF,
                           stanli::DensityMode::all_active(3).byte(), {2, 2, 4},
                           1, {2, 1, 1, 0}, nullptr, &ms),
          "bind OP_MULTI_NORMAL_CHOL_LPDF");
      const uint32_t sid = b.add_site(ms);
      b.target_add(b.call_kernel(sid, {y, mu, L}, {Type::scalar()})[0]);
      const AdResult ad = prepare_ad(rep, m, fn);
      InterpRunner r(m, ad, fn);
      const std::vector<double> x = {1.0, -0.5, 0.2, 0.1, 1.5, 0.3, 0.0, 2.0};
      out_g.assign(8, 0.0);
      out_lp = r.gradient(x.data(), 1.0, out_g.data());
    };
    double lp_s = 0.0, lp_d = 0.0;
    std::vector<double> g_s, g_d;
    run_mvn(false, lp_s, g_s);
    run_mvn(true, lp_d, g_d);
    rep.check_near(lp_d, lp_s, 1e-13, "mvn static==dyn lp");
    for (size_t k = 0; k < 8; ++k)
      rep.check_near(g_d[k], g_s[k], 1e-12,
                     "mvn static==dyn g[" + std::to_string(k) + "]");
  }
  {
    // OP_MDIVIDE_LEFT_TRI_LOW
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId L =
        b.dyn_materialize(b.param(Type::mat(2, 2)), Elem::F64, true);
    const ValueId rhs = b.dyn_materialize(b.param(Type::vec(2)));
    KernelSite ts;
    rep.record_check(bind_kernel_site(stanli::OP_MDIVIDE_LEFT_TRI_LOW, 0,
                                      {4, 2}, 2, {2, 1}, nullptr, &ts),
                     "bind OP_MDIVIDE_LEFT_TRI_LOW");
    const uint32_t sid = b.add_site(ts);
    const ValueId z = b.call_kernel(sid, {L, rhs}, {Type::dyn_vec()})[0];
    b.target_add(
        b.binary(BinaryOp::Add, b.dyn_load(z, {b.constant_i32(0)}),
                 b.binary(BinaryOp::Mul, b.dyn_load(z, {b.constant_i32(1)}),
                          b.constant(2.0))));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    check_fd_grad(rep, r, {1.5, 0.4, 0.0, 2.0, 1.0, -0.5},
                  "dyn OP_MDIVIDE_LEFT_TRI_LOW");
  }
  // OP_QUAD_FORM and OP_QUAD_FORM_SYM (vector B variant=1 -> scalar output)
  for (uint16_t op : {stanli::OP_QUAD_FORM, stanli::OP_QUAD_FORM_SYM}) {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId a = b.param(Type::scalar());
    const ValueId bv = b.param(Type::scalar());
    const ValueId c = b.param(Type::scalar());
    ValueId A = b.dyn_alloc({b.constant_i32(2), b.constant_i32(2)}, Elem::F64,
                            DynInitKind::Zero, ValueId{}, true);
    A = b.dyn_store(A, {b.constant_i32(0), b.constant_i32(0)}, a);
    A = b.dyn_store(A, {b.constant_i32(1), b.constant_i32(0)}, bv);
    A = b.dyn_store(A, {b.constant_i32(0), b.constant_i32(1)}, bv);
    A = b.dyn_store(A, {b.constant_i32(1), b.constant_i32(1)}, c);
    const ValueId v = b.dyn_materialize(b.param(Type::vec(2)));
    KernelSite qs;
    rep.record_check(bind_kernel_site(op, 1, {4, 2}, 1, {2, 1}, nullptr, &qs),
                     std::string("bind ") + stanli::opcode_name(op));
    const uint32_t sid = b.add_site(qs);
    b.target_add(b.call_kernel(sid, {A, v}, {Type::scalar()})[0]);
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    check_fd_grad(rep, r, {2.0, 0.5, 3.0, 1.2, -0.8},
                  std::string("dyn ") + stanli::opcode_name(op));
  }
  rep.end_case();

  rep.begin_case("p1.kernels.r2_r4_partial_propto_alias", "interp");
  // R2 (P0): untouched dynamic OP_CHOLESKY output adjoint (only used in untaken
  // If arm).
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId a = b.param(Type::scalar());
    const ValueId bv = b.param(Type::scalar());
    const ValueId c = b.param(Type::scalar());
    const ValueId flag = b.param(Type::scalar());
    ValueId mat = b.dyn_alloc({b.constant_i32(2), b.constant_i32(2)}, Elem::F64,
                              DynInitKind::Zero, ValueId{}, true);
    mat = b.dyn_store(mat, {b.constant_i32(0), b.constant_i32(0)}, a);
    mat = b.dyn_store(mat, {b.constant_i32(1), b.constant_i32(0)}, bv);
    mat = b.dyn_store(mat, {b.constant_i32(0), b.constant_i32(1)}, bv);
    mat = b.dyn_store(mat, {b.constant_i32(1), b.constant_i32(1)}, c);
    KernelSite cs;
    rep.record_check(
        bind_kernel_site(stanli::OP_CHOLESKY, 0, {4}, 4, {2}, nullptr, &cs),
        "R2 bind OP_CHOLESKY");
    const uint32_t sid = b.add_site(cs);
    const ValueId L = b.call_kernel(sid, {mat}, {Type::dyn_mat()})[0];
    const ValueId contrib = b.if_else(
        b.cmp(CmpOp::Gt, flag, b.constant(0.0)),
        [&]() {
          return std::vector<ValueId>{
              b.dyn_load(L, {b.constant_i32(0), b.constant_i32(0)})};
        },
        [&]() { return std::vector<ValueId>{b.constant(0.0)}; })[0];
    b.target_add(contrib);
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    const double xv[4] = {4.0, 1.0, 3.0, -1.0};
    double gv[4] = {};
    const double lp = r.gradient(xv, 1.0, gv);
    rep.check_near(lp, 0.0, 1e-12, "R2 untouched cholesky lp");
    for (int k = 0; k < 4; ++k)
      rep.check_near(gv[k], 0.0, 1e-12,
                     "R2 untouched cholesky g" + std::to_string(k));
  }
  // R4 (P1): OP_LOG_SUM_EXP bound with 0-length placeholder alternating
  // 0->5->0->3.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(5));
    const ValueId lens = b.constant_ivec({0, 5, 0, 3});
    KernelSite ls;
    rep.record_check(
        bind_kernel_site(stanli::OP_LOG_SUM_EXP, 0, {0}, 1, {}, nullptr, &ls),
        "R4 bind OP_LOG_SUM_EXP(placeholder=0)");
    const uint32_t sid = b.add_site(ls);
    const ValueId acc = b.for_loop(
        b.constant_i32(0), b.constant_i32(3), {b.constant(0.0)},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId k =
              b.emit1(OpKind::Gather, 0, {lens, i}, Type::scalar(Elem::I32));
          const ValueId vx = b.dyn_view(x, b.constant_i32(0), k);
          const ValueId v = b.call_kernel(sid, {vx}, {Type::scalar()})[0];
          return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], v)};
        })[0];
    b.target_add(acc);
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    const std::vector<double> xv = {0.2, -0.5, 1.1, 0.4, -0.3};
    std::vector<double> gv(5, 0.0);
    const double lp = r.gradient(xv.data(), 1.0, gv.data());
    rep.record_check(std::isinf(lp) && lp < 0.0,
                     "R4 lse 0->5->0->3 lp is -inf (empty terms)");
    // Exact analytical gradient: softmax(x[0..4]) + softmax(x[0..2]).
    double sum5 = 0.0, sum3 = 0.0;
    for (int k = 0; k < 5; ++k) sum5 += std::exp(xv[(size_t)k]);
    for (int k = 0; k < 3; ++k) sum3 += std::exp(xv[(size_t)k]);
    for (int k = 0; k < 5; ++k) {
      const double want = std::exp(xv[(size_t)k]) / sum5 +
                          (k < 3 ? std::exp(xv[(size_t)k]) / sum3 : 0.0);
      rep.check_near(gv[(size_t)k], want, 1e-12,
                     "R4 lse 0->5->0->3 grad[" + std::to_string(k) + "]");
    }
  }
  // Partial adjoint_mask + mixed static+dyn + values_only vs gradient +
  // propto=true/false.
  {
    auto eval_mvn = [&](bool propto, double& lp_out,
                        std::vector<double>& g_out) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId y = b.constant_vec({1.0, -0.5});
      const ValueId mu = b.dyn_materialize(b.param(Type::vec(2)));
      const ValueId L =
          b.emit1(OpKind::Reshape, 0, {b.constant_vec({1.5, 0.3, 0.0, 2.0})},
                  Type::mat(2, 2));
      KernelSite ms;
      const uint8_t var = stanli::DensityMode{0x2u, false, propto}.byte();
      rep.record_check(
          bind_kernel_site(stanli::OP_MULTI_NORMAL_CHOL_LPDF, var, {2, 2, 4}, 1,
                           {2, 1, 1, 0}, nullptr, &ms),
          "partial mvn bind");
      ms.adjoint_mask = 0x2u;
      const uint32_t sid = b.add_site(ms);
      b.target_add(b.call_kernel(sid, {y, mu, L}, {Type::scalar()})[0]);
      const AdResult ad = prepare_ad(rep, m, fn);
      InterpRunner r(m, ad, fn);
      const std::vector<double> x = {0.2, 0.1};
      g_out.assign(2, 0.0);
      lp_out = r.gradient(x.data(), 1.0, g_out.data());
      rep.check_near(r.forward_double(x.data()), lp_out, 1e-12,
                     "mvn values_only == gradient lp");
      check_fd_grad(
          rep, r, x,
          propto ? "mvn partial propto=true" : "mvn partial propto=false");
    };
    double lp_t = 0, lp_f = 0;
    std::vector<double> g_t, g_f;
    eval_mvn(true, lp_t, g_t);
    eval_mvn(false, lp_f, g_f);
    rep.record_check(std::fabs(lp_t - lp_f) > 0.1,
                     "propto drops normalizing constant");
    rep.check_near(g_t[0], g_f[0], 1e-12, "propto grad[0] invariant");
    rep.check_near(g_t[1], g_f[1], 1e-12, "propto grad[1] invariant");
  }
  // Aliased OP_DOT(x, x) with kCtxAdjOverwrite guard.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.dyn_materialize(b.param(Type::vec(3)));
    KernelSite ds;
    rep.record_check(
        bind_kernel_site(stanli::OP_DOT, 0, {3, 3}, 1, {}, nullptr, &ds),
        "bind OP_DOT(x, x)");
    const uint32_t sid = b.add_site(ds);
    b.target_add(b.call_kernel(sid, {x, x}, {Type::scalar()})[0]);
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    check_fd_grad(rep, r, {1.5, -2.0, 3.0}, "aliased OP_DOT(x, x)");
  }
  // P3-A: OP_ORDERING (sort_indices_asc/desc ties, 1-based, empty, NaN + rank)
  {
    auto run_ord = [&](stanli::BuiltinOrdering ord,
                       const std::vector<double>& vals,
                       int32_t pos = -1) -> std::vector<double> {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
      ValueId xv =
          b.dyn_alloc({b.constant_i32(static_cast<int32_t>(vals.size()))},
                      Elem::F64, DynInitKind::Zero);
      for (size_t i = 0; i < vals.size(); ++i)
        xv = b.dyn_store(xv, {b.constant_i32(static_cast<int32_t>(i))},
                         b.constant(vals[i]));
      KernelSite os;
      const bool is_rank = ord == stanli::BuiltinOrdering::Rank;
      const std::vector<int64_t> il =
          is_rank ? std::vector<int64_t>{static_cast<int64_t>(vals.size()), 1}
                  : std::vector<int64_t>{static_cast<int64_t>(vals.size())};
      rep.record_check(
          bind_kernel_site(stanli::OP_ORDERING, static_cast<uint8_t>(ord), il,
                           is_rank ? 1 : static_cast<int64_t>(vals.size()), {},
                           nullptr, &os),
          "bind OP_ORDERING");
      os.adjoint_mask = 0;
      const uint32_t sid = b.add_site(os);
      if (is_rank) {
        const ValueId rv = b.call_kernel(sid, {xv, b.constant_i32(pos)},
                                         {Type::scalar(Elem::I32)})[0];
        b.set_results(std::vector<ValueId>{rv});
        lower_to_core(m);
        layout_values(m);
        AdResult ad;
        InterpRunner r(m, ad, UINT32_MAX, fn);
        std::vector<double> out(1, 0.0);
        r.write_array(nullptr, out.data());
        return out;
      }
      const ValueId rv =
          b.call_kernel(sid, {xv}, {Type::dyn_vec(Elem::I32)})[0];
      std::vector<ValueId> outs;
      for (size_t i = 0; i < vals.size(); ++i)
        outs.push_back(
            b.dyn_load(rv, {b.constant_i32(static_cast<int32_t>(i))}));
      if (outs.empty()) outs.push_back(b.dyn_dim(rv, 0));
      b.set_results(outs);
      lower_to_core(m);
      layout_values(m);
      AdResult ad;
      InterpRunner r(m, ad, UINT32_MAX, fn);
      std::vector<double> out(outs.size(), 0.0);
      r.write_array(nullptr, out.data());
      return out;
    };
    const auto asc =
        run_ord(stanli::BuiltinOrdering::IndicesAsc, {3.0, 1.0, 2.0, 1.0});
    rep.record_check(asc.size() == 4 && asc[0] == 2.0 && asc[1] == 4.0 &&
                         asc[2] == 3.0 && asc[3] == 1.0,
                     "OP_ORDERING IndicesAsc ties 1-based");
    const auto desc =
        run_ord(stanli::BuiltinOrdering::IndicesDesc, {3.0, 1.0, 2.0, 1.0});
    rep.record_check(desc.size() == 4 && desc[0] == 1.0 && desc[1] == 3.0,
                     "OP_ORDERING IndicesDesc ties 1-based");
    const auto emp = run_ord(stanli::BuiltinOrdering::IndicesAsc, {});
    rep.record_check(emp.size() == 1 && emp[0] == 0.0,
                     "OP_ORDERING IndicesAsc empty");
    const auto nan_idx =
        run_ord(stanli::BuiltinOrdering::IndicesAsc, {1.0, NAN, 2.0});
    rep.record_check(nan_idx.size() == 3 && nan_idx[0] >= 1.0 &&
                         nan_idx[0] <= 3.0 && nan_idx[1] >= 1.0 &&
                         nan_idx[1] <= 3.0 && nan_idx[2] >= 1.0 &&
                         nan_idx[2] <= 3.0,
                     "OP_ORDERING IndicesAsc NaN matches Stan Math (no throw)");
    const auto rnk =
        run_ord(stanli::BuiltinOrdering::Rank, {3.0, 1.0, 2.0, 1.0}, 3);
    rep.record_check(rnk.size() == 1 && rnk[0] == 2.0, "OP_ORDERING Rank");
  }
  // P3-A: Print on empty & rank 1,3 kDyn (zero-deref safe)
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId emp =
        b.dyn_alloc({b.constant_i32(0), b.constant_i32(3)}, Elem::F64);
    ValueId r1 = b.dyn_alloc({b.constant_i32(2)}, Elem::F64, DynInitKind::Zero);
    r1 = b.dyn_store(r1, {b.constant_i32(0)}, b.constant(1.5));
    r1 = b.dyn_store(r1, {b.constant_i32(1)}, b.constant(2.5));
    ValueId r3 =
        b.dyn_alloc({b.constant_i32(2), b.constant_i32(1), b.constant_i32(2)},
                    Elem::F64, DynInitKind::Zero);
    r3 = b.dyn_store(r3,
                     {b.constant_i32(1), b.constant_i32(0), b.constant_i32(1)},
                     b.constant(7.0));
    stanli::MessageSpec spec;
    spec.chunks = {"e=", " v=", " a=", ""};
    stanli::MessageShape se, sv, sa;
    se.is_dyn = true;
    sv.is_dyn = true;
    sa.is_dyn = true;
    spec.shapes = {se, sv, sa};
    b.message(OpKind::Print, spec, {emp, r1, r3});
    b.target_add(b.constant(0.0));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    std::string printed;
    r.set_print_sink(&printed);
    (void)r.forward(nullptr);
    rep.record_check(printed.find("e=[]") != std::string::npos &&
                         printed.find("v=[1.5,2.5]") != std::string::npos &&
                         printed.find("7") != std::string::npos,
                     "Print on empty & rank 1,3 kDyn: " + printed);
  }
  // P3-A: zero-extent rank-2/3 DynView UBSan safety (returns DynBuf::empty)
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId x =
        b.dyn_alloc({b.constant_i32(0), b.constant_i32(2), b.constant_i32(3)},
                    Elem::F64, DynInitKind::Zero, ValueId{}, true);
    const ValueId v0 =
        b.dyn_view_nd(x, b.constant_i32(0), b.constant_i32(0),
                      {b.constant_i32(0), b.constant_i32(3)}, Elem::F64, true);
    const ValueId v3 =
        b.dyn_view_nd(x, b.constant_i32(0), b.constant_i32(0),
                      {b.constant_i32(2), b.constant_i32(0), b.constant_i32(3)},
                      Elem::F64, true);
    b.set_results(std::vector<ValueId>{b.dyn_dim(v0, 0), b.dyn_dim(v0, 1),
                                       b.dyn_dim(v3, 0), b.dyn_dim(v3, 1),
                                       b.dyn_dim(v3, 2)});
    lower_to_core(m);
    layout_values(m);
    AdResult ad;
    InterpRunner r(m, ad, UINT32_MAX, fn);
    std::vector<double> out(5, 0.0);
    r.write_array(nullptr, out.data());
    rep.record_check(out.size() == 5 && out[0] == 0.0 && out[1] == 3.0 &&
                         out[2] == 2.0 && out[3] == 0.0 && out[4] == 3.0,
                     "zero-extent rank 2/3 DynView dims preserved");
  }
  // P3-B: nested kDyn rank 3/4 matrix-leaf peel & outer range preserve
  // kMatrixLeaf
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    ValueId ms = b.dyn_alloc({b.constant_i32(2), b.constant_i32(3),
                              b.constant_i32(2), b.constant_i32(2)},
                             Elem::F64, DynInitKind::Zero, ValueId{}, true);
    ms = b.dyn_store(ms,
                     {b.constant_i32(1), b.constant_i32(2), b.constant_i32(0),
                      b.constant_i32(1)},
                     b.constant(9.5));
    // Peel outer dim 1 -> rank 3 [3,2,2] with kMatrixLeaf
    const ValueId slice3 =
        b.dyn_view_nd(ms, b.constant_i32(12), b.constant_i32(12),
                      {b.constant_i32(3), b.constant_i32(2), b.constant_i32(2)},
                      Elem::F64, true);
    // Peel outer dim 2 -> rank 2 [2,2] with kMatrixLeaf (col-major BLAS leaf)
    const ValueId mat2 =
        b.dyn_view_2d(slice3, b.constant_i32(8), b.constant_i32(4),
                      b.constant_i32(2), b.constant_i32(2), Elem::F64);
    rep.record_check(
        m.type(slice3).has(kMatrixLeaf) && m.type(mat2).has(kMatrixLeaf),
        "P3-B nested peel preserves kMatrixLeaf");
    const ValueId got =
        b.dyn_load(mat2, {b.constant_i32(0), b.constant_i32(1)});
    // Zero-extent nested slice [0,2,2] -> empty, preserves dims & kMatrixLeaf
    const ValueId emp3 =
        b.dyn_view_nd(ms, b.constant_i32(0), b.constant_i32(0),
                      {b.constant_i32(0), b.constant_i32(2), b.constant_i32(2)},
                      Elem::F64, true);
    b.set_results(std::vector<ValueId>{got, b.dyn_dim(emp3, 0),
                                       b.dyn_dim(emp3, 1), b.dyn_dim(emp3, 2)});
    lower_to_core(m);
    layout_values(m);
    AdResult ad;
    InterpRunner r(m, ad, UINT32_MAX, fn);
    std::vector<double> out(4, 0.0);
    r.write_array(nullptr, out.data());
    rep.record_check(
        out[0] == 9.5 && out[1] == 0.0 && out[2] == 2.0 && out[3] == 2.0,
        "P3-B nested rank-4->3->2 peel value & zero-extent dims");
  }
  // P3-B: CallbackArgLayout / CallbackLayout::dyn_args contract
  {
    CallbackLayout cl;
    CallbackArgLayout da;
    da.is_dyn = true;
    da.rank = 3;
    da.matrix_leaf = true;
    da.active = true;
    cl.dyn_args.push_back(da);
    rep.record_check(cl.dyn_args.size() == 1 && cl.dyn_args[0].is_dyn &&
                         cl.dyn_args[0].rank == 3 &&
                         cl.dyn_args[0].matrix_leaf && cl.dyn_args[0].active,
                     "P3-B CallbackArgLayout fields");
  }
  // T2 #11: bind_dyn_kernel_site validates whitelist & derives placeholders.
  {
    KernelSite bad;
    rep.record_check(!bind_dyn_kernel_site(stanli::OP_EXPV, 0, 1, 0, &bad),
                     "bind_dyn_kernel_site rejects non-whitelisted opcode");
    rep.record_check(!bind_dyn_kernel_site(stanli::OP_CHOLESKY, 0, 2, 1, &bad),
                     "bind_dyn_kernel_site rejects wrong n_in");
    KernelSite chol, ldlt, tri, dot, mean_s;
    rep.record_check(bind_dyn_kernel_site(stanli::OP_LDLT_D, 0, 1, 0, &ldlt) &&
                         ldlt.opcode == stanli::OP_LDLT_D && ldlt.n_in == 1 &&
                         ldlt.idata.size() == 1 && ldlt.adjoint_mask == 0 &&
                         ldlt.forward != nullptr,
                     "bind_dyn_kernel_site binds OP_LDLT_D");
    rep.record_check(
        bind_dyn_kernel_site(stanli::OP_CHOLESKY, 0, 1, 1, &chol) &&
            chol.opcode == stanli::OP_CHOLESKY && chol.n_in == 1 &&
            chol.idata.size() == 1 && chol.adjoint_mask == 1 &&
            chol.forward != nullptr,
        "bind_dyn_kernel_site binds OP_CHOLESKY");
    rep.record_check(
        bind_dyn_kernel_site(stanli::OP_MDIVIDE_LEFT_TRI_LOW, 0, 2, 3, &tri) &&
            tri.opcode == stanli::OP_MDIVIDE_LEFT_TRI_LOW && tri.n_in == 2 &&
            tri.idata.size() == 2 && tri.adjoint_mask == 3 &&
            tri.forward != nullptr,
        "bind_dyn_kernel_site binds OP_MDIVIDE_LEFT_TRI_LOW");
    rep.record_check(bind_dyn_kernel_site(stanli::OP_DOT, 2, 2, 1, &dot) &&
                         dot.opcode == stanli::OP_DOT && dot.n_in == 2 &&
                         dot.variant == 2 && dot.adjoint_mask == 1 &&
                         dot.forward != nullptr,
                     "bind_dyn_kernel_site binds OP_DOT(kDotEigen)");
    rep.record_check(bind_dyn_kernel_site(stanli::OP_MEAN, 0, 1, 0, &mean_s) &&
                         mean_s.opcode == stanli::OP_MEAN && mean_s.n_in == 1 &&
                         mean_s.forward != nullptr,
                     "bind_dyn_kernel_site binds OP_MEAN");
  }
  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 6: lifetime
// ---------------------------------------------------------------------------
void suite_lifetime(EvidenceReporter& rep) {
  rep.begin_case("p1.lifetime.plateau_reject_executor_wa", "interp");
  // T = 1, 20, 2000 + 100 repeated evals proving pool high-water plateau.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId t_d = b.param(Type::scalar());
    const ValueId s = b.param(Type::scalar());
    const ValueId base =
        b.dyn_alloc({b.constant_i32(8)}, Elem::F64, DynInitKind::ScalarFill, s);
    const ValueId n_end =
        b.binary(BinaryOp::ISub, b.cast(CastOp::ToI32, t_d), b.constant_i32(1));
    const ValueId out = b.for_loop(
        b.constant_i32(0), n_end, {base},
        [&](ValueId i, const std::vector<ValueId>& c) {
          const ValueId idx = b.binary(BinaryOp::IMod, i, b.constant_i32(8));
          const ValueId nv =
              b.binary(BinaryOp::Add, b.dyn_load(c[0], {idx}), s);
          return std::vector<ValueId>{b.dyn_store(c[0], {idx}, nv)};
        })[0];
    b.target_add(b.dyn_load(out, {b.constant_i32(0)}));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    size_t bytes_t20 = 0, slots_t20 = 0;
    for (int T : {1, 20, 2000}) {
      const double x[2] = {static_cast<double>(T), 1.5};
      double g[2] = {};
      const double lp = r.gradient(x, 1.0, g);
      rep.record_check(std::isfinite(lp) && std::isfinite(g[1]),
                       "plateau T=" + std::to_string(T) + " finite");
      if (T == 20) {
        bytes_t20 = r.dyn_pool_bytes();
        slots_t20 = r.dyn_pool_slots();
      }
      if (T == 2000) {
        rep.record_check(
            r.dyn_pool_bytes() == bytes_t20 && r.dyn_pool_slots() == slots_t20,
            "pool bytes & slots strictly plateau T=20 -> T=2000");
      }
    }
    // Per-trip vector[k] allocation inside T=20000 loop with varying k across
    // evals (4 -> 32 -> 8 -> 64 -> 16): pool bytes must stay O(k_max) and
    // plateau after max k=64 rather than growing as O(T * k).
    {
      Module m2;
      Builder b2(m2);
      const uint32_t fn2 = b2.begin_function(FunctionRole::LogProb);
      const ValueId t_d2 = b2.param(Type::scalar());
      const ValueId k_d2 = b2.param(Type::scalar());
      const ValueId s2 = b2.param(Type::scalar());
      const ValueId k_i = b2.cast(CastOp::ToI32, k_d2);
      const ValueId n_end2 = b2.binary(
          BinaryOp::ISub, b2.cast(CastOp::ToI32, t_d2), b2.constant_i32(1));
      const ValueId acc_out = b2.for_loop(
          b2.constant_i32(0), n_end2, {b2.constant(0.0)},
          [&](ValueId, const std::vector<ValueId>& c) {
            const ValueId tmp =
                b2.dyn_alloc({k_i}, Elem::F64, DynInitKind::ScalarFill, s2);
            const ValueId lv = b2.dyn_load(tmp, {b2.constant_i32(0)});
            return std::vector<ValueId>{b2.binary(BinaryOp::Add, c[0], lv)};
          })[0];
      b2.target_add(acc_out);
      const AdResult ad2 = prepare_ad(rep, m2, fn2);
      InterpRunner r2(m2, ad2, fn2);
      auto rss_bytes = []() -> size_t {
#ifndef _WIN32
        struct rusage ru{};
        if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
          return static_cast<size_t>(ru.ru_maxrss);
#else
          return static_cast<size_t>(ru.ru_maxrss) * 1024ULL;
#endif
        }
#endif
        return 0;
      };
      size_t bytes_at_max_k = 0, slots_at_max_k = 0;
      size_t rss_after_max = 0;
      for (int k : {4, 32, 8, 64}) {
        const double x[3] = {20000.0, static_cast<double>(k), 0.25};
        double g[3] = {};
        const double lp = r2.gradient(x, 1.0, g);
        rep.record_check(std::isfinite(lp) && std::abs(lp - 5000.0) < 1e-9 &&
                             std::abs(g[2] - 20000.0) < 1e-9,
                         "per-trip alloc T=20000 k=" + std::to_string(k));
        if (k == 64) {
          bytes_at_max_k = r2.dyn_pool_bytes();
          slots_at_max_k = r2.dyn_pool_slots();
          rss_after_max = rss_bytes();
          rep.record_check(
              bytes_at_max_k > 0 && bytes_at_max_k <= 64ULL * 1024ULL,
              "T=20000 k=64 pool bytes O(k_max)",
              "pool=" + std::to_string(bytes_at_max_k));
        }
      }
      for (int k : {16, 64, 16, 64}) {
        const double x[3] = {20000.0, static_cast<double>(k), 0.25};
        double g[3] = {};
        const double lp = r2.gradient(x, 1.0, g);
        rep.record_check(std::isfinite(lp) && std::abs(lp - 5000.0) < 1e-9 &&
                             std::abs(g[2] - 20000.0) < 1e-9,
                         "per-trip alloc reuse T=20000 k=" + std::to_string(k));
        rep.record_check(
            r2.dyn_pool_bytes() == bytes_at_max_k &&
                r2.dyn_pool_slots() == slots_at_max_k,
            "T=20000 k=" + std::to_string(k) + " reuses k=64 pool capacity");
      }
      const size_t rss_end = rss_bytes();
      if (rss_after_max > 0 && rss_end > rss_after_max) {
        const size_t delta = rss_end - rss_after_max;
#if defined(__SANITIZE_ADDRESS__)
        constexpr bool kAsan = true;
#elif defined(__has_feature)
        constexpr bool kAsan = __has_feature(address_sanitizer);
#else
        constexpr bool kAsan = false;
#endif
        const size_t kMaxRssDelta = (kAsan ? 16ULL : 4ULL) * 1024ULL * 1024ULL;
        rep.record_check(delta <= kMaxRssDelta,
                         "T=20000 repeated evals steady-state RSS delta",
                         "pool=" + std::to_string(bytes_at_max_k) +
                             " rss_delta=" + std::to_string(delta));
      }
    }
    const size_t bytes_before = r.dyn_pool_bytes();
    for (int rep_i = 0; rep_i < 100; ++rep_i) {
      const double x[2] = {2000.0, 1.5};
      double g[2] = {};
      (void)r.gradient(x, 1.0, g);
    }
    rep.record_check(r.dyn_pool_bytes() == bytes_before,
                     "pool bytes strictly flat over 100 evals");
  }
  // Failure injection: valid A -> failing B -> valid C -> valid A.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::scalar());
    const ValueId d = b.dyn_alloc({b.constant_i32(16)}, Elem::F64,
                                  DynInitKind::ScalarFill, x);
    b.if_else(
        b.cmp(CmpOp::Lt, x, b.constant(0.0)),
        [&]() -> std::vector<ValueId> {
          b.reject("negative x");
          return {};
        },
        [&]() -> std::vector<ValueId> { return {}; });
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    double gA1 = 0, gC = 0, gA2 = 0, gB = 0;
    const double a = 3.0, bad = -1.0, c = 7.5;
    const double lpA1 = r.gradient(&a, 1.0, &gA1);
    rep.record_check(throws_any([&] { (void)r.gradient(&bad, 1.0, &gB); }),
                     "failing B rejects");
    const double lpC = r.gradient(&c, 1.0, &gC);
    const double lpA2 = r.gradient(&a, 1.0, &gA2);
    rep.check_near(lpA1, 3.0, 1e-12, "valid A1 lp");
    rep.check_near(lpC, 7.5, 1e-12, "valid C lp");
    rep.check_near(lpA2, lpA1, 1e-12, "valid A2 == A1 lp");
    rep.check_near(gA2, gA1, 1e-12, "valid A2 == A1 grad");
  }
  // Independent runner copy isolation with interleaved shapes & out-of-order
  // dtor.
  // Real stanli::Executor copy/destroy isolation with interleaved shapes.
  {
    auto mp_mod = std::make_shared<Module>();
    Builder b(*mp_mod);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n_d = b.param(Type::scalar());
    const ValueId s = b.param(Type::scalar());
    const ValueId d = b.dyn_alloc({b.cast(CastOp::ToI32, n_d)}, Elem::F64,
                                  DynInitKind::ScalarFill, s);
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = prepare_ad(rep, *mp_mod, fn);
    auto prog = std::make_shared<StanLirProgram>();
    prog->module = mp_mod;
    prog->ad = ad;
    prog->plain_fn = fn;
    prog->has_target = true;
    prog->ins = {{"n", 1, true, true}, {"s", 1, true, true}};
    stanli::ModelProgram mp;
    mp.program = prog;
    mp.slot_lens = {2};
    auto eA = std::make_unique<stanli::Executor>(mp);
    auto eB = std::make_unique<stanli::Executor>(*eA);
    eA->params_data()[0] = 5.0;
    eA->params_data()[1] = 2.0;
    eB->params_data()[0] = 100.0;
    eB->params_data()[1] = -9.0;
    rep.check_near(eA->forward(), 2.0, 1e-12, "Executor A fwd");
    rep.check_near(eB->forward(), -9.0, 1e-12, "Executor B fwd");
    double gA[2] = {}, gB[2] = {};
    eA->reverse(gA, 1.0);
    rep.check_near(gA[1], 1.0, 1e-12, "Executor A grad");
    eA.reset();
    eB->reverse(gB, 1.0);
    rep.check_near(gB[1], 1.0, 1e-12, "Executor B grad after A dtor");
    eB.reset();
  }
  // write_array copy-before-reset regression.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::WriteArray);
    const ValueId x = b.param(Type::vec(3));
    const ValueId d = b.dyn_materialize(x);
    b.set_results(std::vector<ValueId>{d});
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, kNone, fn);
    const double xv[3] = {4.0, -2.5, 9.0};
    double out[3] = {-1.0, -1.0, -1.0};
    r.write_array(xv, out);
    rep.check_near(out[0], 4.0, 1e-12, "write_array[0]");
    rep.check_near(out[1], -2.5, 1e-12, "write_array[1]");
    rep.check_near(out[2], 9.0, 1e-12, "write_array[2]");
  }
  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 7: pass_ablation (real run_model_pipeline ON vs OFF, LogProb+AD &
// forward-only, mixed static+dyn incl. dynamic Cholesky)
// ---------------------------------------------------------------------------
void suite_pass_ablation(EvidenceReporter& rep) {
  rep.begin_case("p1.pass_ablation.canonical_pipeline", "interp");
  auto build_mixed_chol = [](Module& m, uint32_t& fn, bool fwd_only) {
    Builder b(m);
    fn = b.begin_function(fwd_only ? FunctionRole::WriteArray
                                   : FunctionRole::LogProb);
    const ValueId a = b.param(Type::scalar());
    const ValueId bv = b.param(Type::scalar());
    const ValueId c = b.param(Type::scalar());
    const ValueId st = b.binary(BinaryOp::Mul, a, c);
    ValueId mat = b.dyn_alloc({b.constant_i32(2), b.constant_i32(2)}, Elem::F64,
                              DynInitKind::Zero, ValueId{}, true);
    mat = b.dyn_store(mat, {b.constant_i32(0), b.constant_i32(0)}, a);
    mat = b.dyn_store(mat, {b.constant_i32(1), b.constant_i32(0)}, bv);
    mat = b.dyn_store(mat, {b.constant_i32(0), b.constant_i32(1)}, bv);
    mat = b.dyn_store(mat, {b.constant_i32(1), b.constant_i32(1)}, c);
    KernelSite cs;
    (void)bind_kernel_site(stanli::OP_CHOLESKY, 0, {4}, 4, {2}, nullptr, &cs);
    const uint32_t sid = b.add_site(cs);
    const ValueId L = b.call_kernel(sid, {mat}, {Type::dyn_mat()})[0];
    const ValueId out = b.binary(
        BinaryOp::Add, st,
        b.binary(BinaryOp::Add,
                 b.dyn_load(L, {b.constant_i32(0), b.constant_i32(0)}),
                 b.dyn_load(L, {b.constant_i32(1), b.constant_i32(1)})));
    if (fwd_only)
      b.set_results({out});
    else
      b.target_add(out);
  };
  {
    Module m_on, m_off;
    uint32_t fn_on = 0, fn_off = 0;
    build_mixed_chol(m_on, fn_on, false);
    build_mixed_chol(m_off, fn_off, false);
    ModelPasses passes;
    passes.enabled = true;
    passes.outline_parfor = true;
    passes.vectorize_for_interp = true;
    run_model_pipeline(m_on, fn_on, passes, /*forward_only=*/false,
                       /*outline_parfor=*/true);
    expect_valid(rep, m_on, IrStage::High, "pipeline ON (LogProb)");
    const AdResult ad_on = prepare_ad(rep, m_on, fn_on);
    const AdResult ad_off = prepare_ad(rep, m_off, fn_off);
    InterpRunner r_on(m_on, ad_on, fn_on);
    InterpRunner r_off(m_off, ad_off, fn_off);
    const double x[3] = {4.0, 1.0, 3.0};
    double g_on[3] = {}, g_off[3] = {};
    const double lp_on = r_on.gradient(x, 1.0, g_on);
    const double lp_off = r_off.gradient(x, 1.0, g_off);
    rep.check_near(lp_on, lp_off, 1e-12, "pipeline ON==OFF lp");
    for (int k = 0; k < 3; ++k)
      rep.check_near(g_on[k], g_off[k], 1e-12,
                     "pipeline ON==OFF g" + std::to_string(k));
  }
  {
    Module m_on, m_off;
    uint32_t fn_on = 0, fn_off = 0;
    build_mixed_chol(m_on, fn_on, true);
    build_mixed_chol(m_off, fn_off, true);
    ModelPasses passes;
    passes.enabled = true;
    run_model_pipeline(m_on, fn_on, passes, /*forward_only=*/true,
                       /*outline_parfor=*/false);
    expect_valid(rep, m_on, IrStage::High, "pipeline ON (forward_only)");
    const AdResult ad_on = prepare_ad(rep, m_on, fn_on);
    const AdResult ad_off = prepare_ad(rep, m_off, fn_off);
    InterpRunner r_on(m_on, ad_on, kNone, fn_on);
    InterpRunner r_off(m_off, ad_off, kNone, fn_off);
    const double x[3] = {4.0, 1.0, 3.0};
    double o_on = 0.0, o_off = 0.0;
    r_on.write_array(x, &o_on);
    r_off.write_array(x, &o_off);
    rep.check_near(o_on, o_off, 1e-12, "pipeline ON==OFF forward_only");
  }
  // R2 #7: directly callable internal pass helpers must be no-ops on dynamic
  // IR.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId cond =
        b.cmp(CmpOp::Gt, b.param(Type::scalar()), b.constant(0.0));
    const ValueId d1 = b.dyn_materialize(b.param(Type::vec(2)));
    const ValueId d2 = b.dyn_materialize(b.param(Type::vec(2)));
    const ValueId picked = b.if_else(
        cond, [&]() { return std::vector<ValueId>{d1}; },
        [&]() { return std::vector<ValueId>{d2}; })[0];
    b.target_add(b.dyn_load(picked, {b.constant_i32(0)}));
    pass_detail::AnalysisCache C(m, fn);
    const PassOptions opt{};
    rep.record_check(pass_detail_ifs_to_selects(m, fn) == 0,
                     "pass_detail_ifs_to_selects skips dyn IR");
    rep.record_check(pass_detail_mark_block_loops(m, fn) == 0,
                     "pass_detail_mark_block_loops skips dyn IR");
    rep.record_check(pass_detail::ifs_to_selects(m, fn) == 0,
                     "pass_detail::ifs_to_selects skips dyn IR");
    rep.record_check(pass_detail::const_fold_and_licm(m, fn, C, opt) == 0,
                     "pass_detail::const_fold_and_licm skips dyn IR");
    rep.record_check(
        pass_detail::forward_stores_and_inplace(m, fn, C, opt) == 0,
        "pass_detail::forward_stores_and_inplace skips dyn IR");
    rep.record_check(pass_detail::dce_and_cleanup(m, fn, C) == 0,
                     "pass_detail::dce_and_cleanup skips dyn IR");
    expect_valid(rep, m, IrStage::High,
                 "dyn IR intact after direct pass calls");
  }
  // Wave 4A-5 edge cases: DynAlloc DCE must preserve negative-extent and
  // size-product-overflow throws; empty-dimension row/col DynView bounds must
  // reject invalid indices even when the resulting view is unused.
  {
    auto run_throwing_pipeline = [&](auto build_fn, const char* label,
                                     bool expect_length_err,
                                     const char* substr) {
      Module m;
      Builder b(m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      build_fn(b);
      ModelPasses passes;
      passes.enabled = true;
      run_model_pipeline(m, fn, passes, /*forward_only=*/false,
                         /*outline_parfor=*/false);
      expect_valid(rep, m, IrStage::High, label);
      const AdResult ad = prepare_ad(rep, m, fn);
      InterpRunner r(m, ad, fn);
      double p[1] = {1.0};
      double g[1] = {0.0};
      bool matched = false;
      std::string msg;
      try {
        (void)r.gradient(p, 1.0, g);
      } catch (const std::length_error& e) {
        msg = e.what();
        matched = expect_length_err && msg.find(substr) != std::string::npos;
      } catch (const std::domain_error& e) {
        msg = e.what();
        matched = !expect_length_err && msg.find(substr) != std::string::npos;
      } catch (const std::out_of_range& e) {
        msg = e.what();
        matched = !expect_length_err && msg.find(substr) != std::string::npos;
      } catch (const std::exception& e) {
        msg = e.what();
      }
      rep.record_check(matched, std::string(label) + " (" + msg + ")");
    };

    // Dead DynAlloc with negative extent must NOT be DCE'd.
    run_throwing_pipeline(
        [](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          (void)b.dyn_alloc({b.constant_i32(-1)}, Elem::F64, DynInitKind::Zero);
          b.target_add(x);
        },
        "dead DynAlloc(-1) preserves domain_error", false,
        "negative dimension");

    // Dead 2D DynAlloc whose extent product exceeds kMaxDynElems must NOT be
    // DCE'd (1073741824 * 1073741824 = 2^60 > kMaxDynElems on 64-bit).
    run_throwing_pipeline(
        [](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId big = b.constant_i32(1073741824);
          (void)b.dyn_alloc({big, big}, Elem::F64, DynInitKind::Zero);
          b.target_add(x);
        },
        "dead DynAlloc(2^30, 2^30) preserves length_error", true,
        "element count overflow");

    // Unused row(M, i) on a 3x0 matrix with invalid i (i=4) and unused
    // col(M, j) on a 0x3 matrix with invalid j (j=4) must still throw OOB.
    run_throwing_pipeline(
        [](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId m3x0 =
              b.dyn_alloc({b.constant_i32(3), b.constant_i32(0)}, Elem::F64,
                          DynInitKind::Zero);
          // Out-of-bounds row view: offset 4 on length-0 flat buffer with len 0
          // or invalid row index check.
          (void)b.dyn_view(m3x0, b.constant_i32(4), b.constant_i32(0),
                           Elem::F64);
          b.target_add(x);
        },
        "unused 3x0 row DynView OOB preserves error", false,
        "DynView range out of bounds");

    run_throwing_pipeline(
        [](Builder& b) {
          const ValueId x = b.param(Type::scalar());
          const ValueId m0x3 =
              b.dyn_alloc({b.constant_i32(0), b.constant_i32(3)}, Elem::F64,
                          DynInitKind::Zero);
          (void)b.dyn_view(m0x3, b.constant_i32(-1), b.constant_i32(0),
                           Elem::F64);
          b.target_add(x);
        },
        "unused 0x3 col DynView negative offset preserves error", false,
        "DynView range out of bounds");
  }
  rep.end_case();
}

// ---------------------------------------------------------------------------
// Suite 8: selftests (real gate-level negative checks; zero mocks/hooks)
// ---------------------------------------------------------------------------
void suite_selftests(EvidenceReporter& rep) {
  rep.begin_case("p1.selftests.negative_gates", "selftest");
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(2));
    const ValueId c =
        b.cmp(CmpOp::Gt, b.param(Type::scalar()), b.constant(0.0));
    const ValueId res = b.if_else(
        c,
        [&]() {
          const ValueId d = b.dyn_materialize(x);
          return std::vector<ValueId>{b.dyn_load(d, {b.constant_i32(0)})};
        },
        [&]() { return std::vector<ValueId>{b.constant(0.0)}; })[0];
    b.target_add(res);
    (void)build_reverse_ad(m, fn);
    for (Region& reg : m.regions) {
      reg.ops.erase(std::remove_if(reg.ops.begin(), reg.ops.end(),
                                   [&](OpId oi) {
                                     return m.op(oi).kind == OpKind::AdjZero;
                                   }),
                    reg.ops.end());
    }
    VerifyError err;
    rep.record_check(!verify_module(m, IrStage::PostAD, &err, "selftest"),
                     "gate catches missing AdjZero");
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = build_reverse_ad(m, fn);
    const RegionId prev_r = b.current_region();
    b.set_region(m.functions[ad.bwd_fn].body);
    (void)b.emit1(OpKind::AdjRead, 0, {d}, Type::scalar());
    b.set_region(prev_r);
    VerifyError err;
    rep.record_check(!verify_module(m, IrStage::PostAD, &err, "selftest"),
                     "gate catches dyn AdjRead into scalar");
  }
  {
    EvidenceReporter probe;
    probe.begin_case("probe.signflip", "selftest");
    probe.check_near(-2.5, 2.5, 1e-5, "sign-flip");
    const bool ok = probe.end_case(true);
    rep.record_check(!ok && probe.total_failures() == 1,
                     "comparator gate catches sign-inverted gradient");
  }
  {
    EvidenceReporter probe;
    probe.begin_case("probe.empty", "selftest");
    const bool ok = probe.end_case(true);
    rep.record_check(!ok && probe.total_failures() == 1,
                     "EvidenceReporter gate rejects zero checks");
  }
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId d = b.dyn_materialize(b.param(Type::vec(2)));
    (void)b.dyn_store(d, {b.constant_i32(0)}, b.constant(1.0));
    m.functions[fn].multi_sweep = true;
    m.or_op_law(m.regions[m.functions[fn].body.v].ops.back(), kDynStoreInPlace);
    VerifyError err;
    rep.record_check(!verify_module(m, IrStage::High, &err, "selftest"),
                     "gate catches kDynStoreInPlace in multi_sweep");
  }
  rep.end_case();
}

}  // namespace

int main(int argc, char** argv) {
  std::string filter;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--suite" && i + 1 < argc) {
      filter = argv[++i];
    } else {
      std::fprintf(stderr, "ERROR: unknown argument: %s\n", argv[i]);
      return 1;
    }
  }
  const std::unordered_set<std::string> valid_suites = {
      "types",   "verify",   "ops_and_ad",    "tape",
      "kernels", "lifetime", "pass_ablation", "selftests"};
  if (!filter.empty() && !valid_suites.count(filter)) {
    std::fprintf(stderr, "ERROR: unknown suite: %s\n", filter.c_str());
    return 1;
  }
  auto want = [&](const std::string& name) {
    return filter.empty() || filter == name;
  };
  EvidenceReporter rep;
  if (want("types")) suite_types(rep);
  if (want("verify")) suite_verify(rep);
  if (want("ops_and_ad")) suite_ops_and_ad(rep);
  if (want("tape")) suite_tape(rep);
  if (want("kernels")) suite_kernels(rep);
  if (want("lifetime")) suite_lifetime(rep);
  if (want("pass_ablation")) suite_pass_ablation(rep);
  if (want("selftests")) suite_selftests(rep);
  const bool io_ok = rep.write_jsonl_if_requested();
  if (rep.total_failures() == 0 && io_ok) {
    std::printf("test_stanlir_dyn: ALL PASSED (%zu cases)\n",
                rep.records().size());
    return 0;
  }
  std::fprintf(stderr, "test_stanlir_dyn: %d FAILED\n", rep.total_failures());
  return 1;
}
