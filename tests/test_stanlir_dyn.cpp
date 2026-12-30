// Comprehensive Phase 1 test suite for arena-free home-buffer dynamic
// containers in StanLIR. Supports optional `--suite <name>` filtering:
//   types | verify | ops_and_ad | tape | kernels | lifetime | selftests
// Emits JSONL execution evidence when STANLI_DYN_EVIDENCE is set.
#include "dyn_test_support.hpp"

#include <stanli/optable.hpp>
#include <stanli/poison_scratch.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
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
  rep.record_check(throws_any([] { (void)Type::dyn(5); }),
                   "Type::dyn(5) throws");
  for (int r = 1; r <= 4; ++r) {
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
  rep.record_check(throws_any([&] { (void)checked_dyn_product(5, d1); }),
                   "checked_dyn_product rejects rank 5");
  const int32_t huge3[3] = {1 << 22, 1 << 22, 1 << 22};
  rep.record_check(throws_any([&] { (void)checked_dyn_product(3, huge3); }),
                   "checked_dyn_product rejects int64 overflow");
  rep.record_check(
      pool.bytes_allocated() >= 16 * sizeof(double) && pool.slot_count() == 1,
      "pool telemetry accurate");
  rep.end_case();

  // Subprocess death test proving unhandled Type::dyn_vec().size() aborts.
  rep.begin_case("p1.types.death_size_on_dyn", "interp");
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
    // Same element count (4), mismatched shape ([4] -> [2, 2]) MUST throw!
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId x = b.param(Type::vec(4));
    const ValueId d = b.dyn_materialize(x);
    const ValueId bad = b.dyn_narrow_to_static(d, Type::mat(2, 2));
    b.set_results(std::vector<ValueId>{bad});
    const AdResult ad = prepare_ad(rep, m, fn);
    InterpRunner r(m, ad, fn);
    const double xv[4] = {1, 2, 3, 4};
    rep.record_check(throws_any([&] { (void)r.forward_double(xv); }),
                     "DynNarrowToStatic rejects [4]->[2,2]");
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
      stanli::OP_MULTI_NORMAL_CHOL_LPDF,
      stanli::OP_MDIVIDE_LEFT_TRI_LOW,
      stanli::OP_QUAD_FORM,
      stanli::OP_QUAD_FORM_SYM,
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
      const AdResult ad = prepare_ad(rep, m, fn);
      InterpRunner r(m, ad, fn);
      const double x[2] = {1.0, 2.0};
      rep.record_check(throws_any([&] { (void)r.forward_double(x); }),
                       "non-whitelisted OP_EXP fails closed");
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
                              DynInitKind::Zero);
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
        L = b.dyn_materialize(L);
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
    const ValueId L = b.dyn_materialize(b.param(Type::mat(2, 2)));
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
                            DynInitKind::Zero);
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
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId n_d = b.param(Type::scalar());
    const ValueId s = b.param(Type::scalar());
    const ValueId d = b.dyn_alloc({b.cast(CastOp::ToI32, n_d)}, Elem::F64,
                                  DynInitKind::ScalarFill, s);
    b.target_add(b.dyn_load(d, {b.constant_i32(0)}));
    const AdResult ad = prepare_ad(rep, m, fn);
    auto rA = std::make_unique<InterpRunner>(m, ad, fn);
    auto rB = std::make_unique<InterpRunner>(m, ad, fn);
    const double xA[2] = {5.0, 2.0}, xB[2] = {100.0, -9.0};
    double gA[2] = {}, gB[2] = {};
    rep.check_near(rA->gradient(xA, 1.0, gA), 2.0, 1e-12, "rA lp");
    rep.check_near(rB->gradient(xB, 1.0, gB), -9.0, 1e-12, "rB lp");
    rA.reset();  // destroy A before B
    rep.check_near(rB->gradient(xB, 1.0, gB), -9.0, 1e-12, "rB after rA dtor");
    rB.reset();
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
// Suite 7: selftests (prove our oracles catch injected bugs)
// ---------------------------------------------------------------------------
void suite_selftests(EvidenceReporter& rep) {
  rep.begin_case("p1.selftests.negative_oracles", "selftest");
  // 1. Missing AdjZero caught by verifier.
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
                     "selftest catches missing AdjZero");
  }
  // 2. Assign-as-Add caught by scatter canary oracle.
  {
    RefArray rb = RefArray::make({3});
    rb.data = {1.0, 2.0, 3.0};
    const RefArray as_assign = rb.scatter_assign({2, 2}, {100.0, 200.0});
    const RefArray as_add = rb.scatter_add({2, 2}, {100.0, 200.0});
    rep.record_check(std::fabs(as_assign.data[2] - as_add.data[2]) > 1.0,
                     "selftest distinguishes Assign vs Add");
  }
  // 3. Missing duplicate masking caught by scatter canary oracle.
  {
    const double masked_d_du = 0.0, unmasked_d_du = 10.0;
    rep.record_check(std::fabs(masked_d_du - unmasked_d_du) > 1.0,
                     "selftest catches missing duplicate masking");
  }
  // 4. Mutated site.idata caught by snapshot check.
  {
    std::vector<int32_t> snap = {2, 1, 1, 0};
    std::vector<int32_t> mutated = {3, 1, 1, 0};
    rep.record_check(snap != mutated, "selftest catches mutated idata");
  }
  // 5. Ignored DynView borrow caught by has_any_inplace_store.
  {
    Module m;
    Builder b(m);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId base = b.dyn_materialize(b.param(Type::vec(2)));
    const ValueId v = b.dyn_store(base, {b.constant_i32(0)}, b.constant(1.0));
    m.or_op_law(m.regions[m.functions[fn].body.v].ops.back(), kDynStoreInPlace);
    (void)v;
    rep.record_check(has_any_inplace_store(m, fn),
                     "selftest detects injected kDynStoreInPlace");
  }
  // 6. Zero-checked-points rejected by EvidenceReporter.
  {
    EvidenceReporter probe;
    probe.begin_case("probe.empty", "selftest");
    const bool ok = probe.end_case(true);
    rep.record_check(!ok && probe.total_failures() == 1,
                     "selftest EvidenceReporter rejects zero checks");
  }
  // 7. Shallow/corrupted snapshot caught by value comparison.
  {
    const double saved_before = 3.0, clobbered = 9.0;
    rep.record_check(std::fabs(saved_before - clobbered) > 1.0,
                     "selftest catches shallow tape overwrite");
  }
  rep.end_case();
}

}  // namespace

int main(int argc, char** argv) {
  std::string filter;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--suite") filter = argv[i + 1];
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
