#include <stanli/parfor_loop.hpp>

#include <stanli/callback.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/function_ref.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_parfor.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/threading.hpp>
#include "stanlir_passes_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace stanli {

namespace {

using namespace ir;
using ir::Op;
using pass_detail::FnInfo;
using pass_detail::FoldEvaluator;

// ParForCostScope: > 0 replaces the measured loop time on auto chains, and
// g_parfor_cost_native then says whether the site runs generated code.
std::atomic<double> g_parfor_cost_override{0.0};
std::atomic<bool> g_parfor_cost_native{true};

// Typed control-flow signal thrown by OP_PAR_FOR_BAIL when a speculative NaN
// hole-fill guard triggers at runtime inside a segmented child program.
struct ParForSpecFallback final : std::exception {
  const char* what() const noexcept override {
    return "OP_PAR_FOR speculative fallback";
  }
};

void parfor_bail_forward(KernelCtx&) { throw ParForSpecFallback{}; }

}  // namespace

ParForCostScope::ParForCostScope(double ns, bool native)
    : previous_(g_parfor_cost_override.load(std::memory_order_relaxed)),
      previous_native_(g_parfor_cost_native.load(std::memory_order_relaxed)) {
  g_parfor_cost_native.store(native, std::memory_order_relaxed);
  g_parfor_cost_override.store(ns, std::memory_order_relaxed);
}

ParForCostScope::~ParForCostScope() {
  g_parfor_cost_override.store(previous_, std::memory_order_relaxed);
  g_parfor_cost_native.store(previous_native_, std::memory_order_relaxed);
}

int auto_threads_per_chain(int concurrent_chains, int performance_cores) {
  // More threads than this add little: a loop has at most kParallelMaxChunks
  // chunks of about kLoopChunkCost.chunk_ns each, and every thread keeps its
  // own runner.
  constexpr int kMaxThreads = 8;
#if defined(__EMSCRIPTEN__)
  (void)concurrent_chains;
  (void)performance_cores;
  (void)kMaxThreads;
  return 1;
#else
  if (stanli::cran_limit_cores())
    performance_cores = std::min(performance_cores, 2);
  if (!thread_safe_build() || concurrent_chains < 1 ||
      concurrent_chains >= performance_cores)
    return 1;
  const int per_chain =
      std::min(kMaxThreads, performance_cores / concurrent_chains);
  return per_chain >= 2 ? per_chain : 1;
#endif
}

bool stan_num_threads_pinned() {
  const char* v = std::getenv("STAN_NUM_THREADS");
  return v != nullptr && *v != '\0';
}

namespace {

using DataVec = std::vector<double>;
using OptDataVec = std::optional<DataVec>;
using BitVec = std::vector<uint8_t>;
using BitTable = std::vector<BitVec>;

template <typename T>
void set_at(std::vector<T>& vec, uint32_t idx, T val, T fill = T{}) {
  if (idx >= vec.size()) vec.resize(idx + 1, fill);
  vec[idx] = std::move(val);
}

using pass_detail::append_root_ops;
using pass_detail::erase_ops_in_fn;
using pass_detail::is_const_or_arg;
using pass_detail::region_yield_op;
using pass_detail::replace_op_with_ops;

bool size_fits(const Module& m, ValueId v, int64_t cap) {
  const int64_t sz = m.type(v).size();
  return sz >= 0 && sz <= cap;
}

RegionId new_region(Module& m) {
  const RegionId r{(uint32_t)m.regions.size()};
  m.regions.emplace_back();
  return r;
}

bool doubles_bits_equal(const double* a, const double* b, size_t n) {
  if (n == 0) return true;
  return std::memcmp(a, b, n * sizeof(double)) == 0;
}

bool as_int(double d, int64_t* out) {
  const auto n = ir::narrow<int64_t>(d);
  return n ? (*out = *n, true) : false;
}

bool const_int_value(const Module& m, const std::vector<OpId>& def, ValueId v,
                     int64_t* out) {
  if (!v.valid() || v.v >= def.size() || !def[v.v].valid()) return false;
  const Op op = m.op(def[v.v]);
  const Type t = m.type(v);
  return op.kind == OpKind::Const && t.rank == 0 && t.size() == 1 &&
         op.aux < m.pool.size() && as_int(m.pool[op.aux], out);
}

using DropMaskTable = std::vector<std::pair<uint32_t, BitVec>>;

BitVec& get_drop_mask(DropMaskTable& tbl, uint32_t key) {
  for (auto& kv : tbl)
    if (kv.first == key) return kv.second;
  tbl.push_back({key, {}});
  return tbl.back().second;
}

const BitVec* find_drop_mask(const DropMaskTable& tbl, uint32_t key) {
  for (const auto& kv : tbl)
    if (kv.first == key) return &kv.second;
  return nullptr;
}

void upsert_spec_nan_guard(std::vector<uint32_t>* ifs,
                           std::vector<std::pair<uint32_t, int>>& src_slots,
                           uint32_t if_id, int slot) {
  for (auto& kv : src_slots)
    if (kv.first == if_id) {
      kv.second = slot;
      return;
    }
  if (ifs) ifs->push_back(if_id);
  src_slots.push_back({if_id, slot});
}

ValueId new_val(Module& m, Type t, bool clear_needs_adj = true) {
  if (clear_needs_adj) t.flags &= (uint8_t)~kNeedsAdjoint;
  return pass_detail::add_value(m, t);
}

OpId append_op(Module& m, Op op, const std::vector<ValueId>& ins,
               const std::vector<ValueId>& outs,
               std::vector<OpId>* out_ops = nullptr,
               const RegionId* dst_r = nullptr) {
  const OpId id = pass_detail::add_op(m, op.kind, op.sub, ins, outs, op.aux,
                                      op.law, op.flags);
  if (op.n_regions > 0)
    m.set_op_region(id, RegionId{op.first_region}, op.n_regions);
  if (dst_r) m.regions[dst_r->v].ops.push_back(id);
  if (out_ops) out_ops->push_back(id);
  return id;
}

OpId emit_yield_op(Module& m, const std::vector<ValueId>& ins,
                   std::vector<OpId>* out_ops = nullptr,
                   const RegionId* dst_r = nullptr) {
  Op y;
  y.kind = OpKind::Yield;
  return append_op(m, y, ins, {}, out_ops, dst_r);
}

OpId append_target_add(Module& m, ValueId v, uint8_t flags,
                       std::vector<OpId>* out_ops = nullptr,
                       const RegionId* dst_r = nullptr) {
  Op ta;
  ta.kind = OpKind::TargetAdd;
  ta.flags = flags;
  return append_op(m, ta, {v}, {}, out_ops, dst_r);
}

OpId emit_for_op(Module& m, uint8_t flags, ValueId lo, ValueId hi,
                 const std::vector<ValueId>& inits,
                 const std::vector<ValueId>& outs, RegionId body,
                 std::vector<OpId>* out_ops = nullptr,
                 const RegionId* dst_r = nullptr, uint8_t law = 0) {
  Op fop;
  fop.kind = OpKind::For;
  fop.law = law;
  fop.flags = flags;
  fop.first_region = body.v;
  fop.n_regions = 1;
  std::vector<ValueId> ins;
  ins.reserve(2 + inits.size());
  ins.push_back(lo);
  ins.push_back(hi);
  ins.insert(ins.end(), inits.begin(), inits.end());
  return append_op(m, fop, ins, outs, out_ops, dst_r);
}

ValueId emit_pool_op(Module& m, OpKind kind, Type t, const double* data,
                     size_t count, std::vector<OpId>* out_ops = nullptr,
                     const RegionId* dst_r = nullptr) {
  auto& pool = kind == OpKind::Arg ? m.data_pool : m.pool;
  const uint32_t off = (uint32_t)pool.size();
  if (data)
    pool.insert(pool.end(), data, data + count);
  else
    pool.insert(pool.end(), count, 0.0);
  const ValueId y = new_val(m, t, /*clear_needs_adj=*/false);
  Op op;
  op.kind = kind;
  op.aux = off;
  append_op(m, op, {}, {y}, out_ops, dst_r);
  return y;
}

ValueId emit_const_pool(Module& m, Type t, const double* data, size_t count,
                        std::vector<OpId>* out_ops = nullptr,
                        const RegionId* dst_r = nullptr) {
  t.flags &= (uint8_t)~kNeedsAdjoint;
  return emit_pool_op(m, OpKind::Const, t, data, count, out_ops, dst_r);
}

ValueId emit_const_i32(Module& m, int64_t val,
                       std::vector<OpId>* out_ops = nullptr,
                       const RegionId* dst_r = nullptr) {
  const double d = (double)val;
  return emit_const_pool(m, Type::scalar(Elem::I32), &d, 1, out_ops, dst_r);
}

OpId emit_if_op(Module& m, ValueId cond, RegionId r0,
                std::vector<OpId>* out_ops = nullptr,
                const RegionId* dst_r = nullptr) {
  Op op;
  op.kind = OpKind::If;
  op.first_region = r0.v;
  op.n_regions = 2;
  return append_op(m, op, {cond}, {}, out_ops, dst_r);
}

bool append_kernel_call(Module& m, uint16_t opcode, uint8_t variant,
                        const std::vector<int64_t>& in_lens, int64_t out_len,
                        std::shared_ptr<const void> udata,
                        const std::vector<ValueId>& ins,
                        const std::vector<ValueId>& outs, uint8_t adjoint_mask,
                        bool may_throw, uint8_t flags,
                        std::vector<OpId>* out_ops = nullptr,
                        const RegionId* dst_r = nullptr) {
  KernelSite site;
  if (!bind_kernel_site(opcode, variant, in_lens, out_len, {}, std::move(udata),
                        &site))
    return false;
  site.adjoint_mask = adjoint_mask;
  site.may_throw = may_throw;
  const uint32_t sid = (uint32_t)m.sites.size();
  m.sites.push_back(std::move(site));
  Op op;
  op.kind = OpKind::CallKernel;
  op.sub = (uint16_t)ir::KernelCall::Forward;
  op.aux = sid;
  op.flags = flags;
  append_op(m, op, ins, outs, out_ops, dst_r);
  return true;
}

ValueId emit_sum_vec_call(Module& m, ValueId src_v, uint8_t variant,
                          bool active, std::vector<OpId>* out_ops = nullptr,
                          const RegionId* dst_r = nullptr) {
  Type pt = Type::scalar(Elem::F64);
  if (active) pt.flags |= kStaticVar;
  const ValueId sv = new_val(m, pt, /*clear_needs_adj=*/false);
  if (!append_kernel_call(m, OP_SUM_VEC, variant, {m.type(src_v).size()}, 1,
                          nullptr, {src_v}, {sv}, active ? 1u : 0u, false, 0,
                          out_ops, dst_r)) {
    m.types.pop_back();
    return ValueId{};
  }
  return sv;
}

ValueId emit_sum_consumer(Module& dst, const Module& src, OpId orig_sum_oi,
                          ValueId src_v, bool active,
                          std::vector<OpId>* out_ops = nullptr,
                          const RegionId* dst_r = nullptr) {
  const Op sop = src.op(orig_sum_oi);
  if (sop.kind == OpKind::CallKernel)
    return emit_sum_vec_call(dst, src_v, src.sites[sop.aux].variant, active,
                             out_ops, dst_r);
  if (sop.kind == OpKind::Reduce && (ReduceOp)sop.sub == ReduceOp::Sum) {
    Type pt = Type::scalar(Elem::F64);
    if (active) pt.flags |= kStaticVar;
    const ValueId sv = new_val(dst, pt, /*clear_needs_adj=*/false);
    Op rop;
    rop.kind = OpKind::Reduce;
    rop.sub = (uint16_t)ReduceOp::Sum;
    rop.law = sop.law;
    append_op(dst, rop, {src_v}, {sv}, out_ops, dst_r);
    return sv;
  }
  return ValueId{};
}

bool is_disallowed_kernel(uint16_t opcode) {
  return opcode == OP_REDUCE_SUM || opcode == OP_PAR_FOR ||
         opcode == OP_PAR_FOR_BAIL || opcode == OP_RNG ||
         is_solver_opcode(opcode);
}

bool is_post_ad_or_core_op(OpKind k) {
  return k >= OpKind::TapePushF64 && k <= OpKind::AdjRead;
}

ValueId emit_simple_op(Module& m, OpKind kind, uint16_t sub,
                       const std::vector<ValueId>& ins, Type out_t,
                       std::vector<OpId>* out_ops = nullptr,
                       const RegionId* dst_r = nullptr,
                       bool clear_needs_adj = true, uint8_t flags = 0) {
  const ValueId y = new_val(m, out_t, clear_needs_adj);
  Op op;
  op.kind = kind;
  op.sub = sub;
  op.flags = flags;
  append_op(m, op, ins, {y}, out_ops, dst_r);
  return y;
}

ValueId emit_i32_binop(Module& m, BinaryOp sub, ValueId a, ValueId c,
                       std::vector<OpId>* out_ops,
                       const RegionId* dst_r = nullptr) {
  return emit_simple_op(m, OpKind::Binary, (uint16_t)sub, {a, c},
                        Type::scalar(Elem::I32), out_ops, dst_r);
}

std::optional<std::pair<OpId, int>> single_user_of(const FnInfo& fn_info,
                                                   ValueId v) {
  if (fn_info.n_uses(v) != 1 || fn_info.users[v.v].size() != 1)
    return std::nullopt;
  const auto& u = fn_info.users[v.v][0];
  if (!u.first.valid()) return std::nullopt;
  return u;
}

template <typename T, size_t N>
bool in_table(const T (&tbl)[N], T val) {
  for (T x : tbl)
    if (x == val) return true;
  return false;
}

bool is_heavy_unary(UnaryOp u) {
  static constexpr UnaryOp kHeavy[] = {
      UnaryOp::Exp,      UnaryOp::Log,    UnaryOp::Log1p,  UnaryOp::Expm1,
      UnaryOp::Sin,      UnaryOp::Cos,    UnaryOp::Tan,    UnaryOp::Tanh,
      UnaryOp::Sinh,     UnaryOp::Cosh,   UnaryOp::Atan,   UnaryOp::Asin,
      UnaryOp::Acos,     UnaryOp::Lgamma, UnaryOp::Erf,    UnaryOp::Erfc,
      UnaryOp::InvLogit, UnaryOp::Logit,  UnaryOp::Log1m,  UnaryOp::Digamma,
      UnaryOp::Log1pExp, UnaryOp::Phi,    UnaryOp::InvPhi, UnaryOp::Table};
  return in_table(kHeavy, u);
}

bool is_heavy_binary(BinaryOp b) {
  static constexpr BinaryOp kHeavy[] = {
      BinaryOp::Pow,       BinaryOp::Atan2,      BinaryOp::Hypot,
      BinaryOp::LogSumExp, BinaryOp::LogDiffExp, BinaryOp::MultiplyLog};
  return in_table(kHeavy, b);
}

// Conservative per-call cost estimate (forward + backward, in ns) for a
// CallKernel site inside a For loop body.
double kernel_site_work_ns(const KernelSite& s) {
  if (s.opcode == OP_WIENER_LPDF || s.opcode == OP_WIENER_PACKED_LPDF)
    return 2500.0;
  static constexpr uint16_t kSlow500[] = {
      OP_BETA_LCDF,         OP_BETA_LCCDF,         OP_GAMMA_LCDF,
      OP_GAMMA_LCCDF,       OP_BINOMIAL_LCDF,      OP_BINOMIAL_LCCDF,
      OP_NEG_BINOMIAL_LCDF, OP_NEG_BINOMIAL_LCCDF, OP_POISSON_LCDF,
      OP_POISSON_LCCDF,     OP_BETA_BINOMIAL_LPMF, OP_HYPERGEOMETRIC_PFQ};
  if (in_table(kSlow500, s.opcode)) return 500.0;
  double elems = (double)std::max<int64_t>(1, s.out_len);
  for (uint8_t j = 0; j < s.n_in && j < s.in_len.size(); ++j)
    elems += (double)s.in_len[j];
  return 25.0 + 10.0 * elems;
}

struct BodyCheck {
  // The trips assumed for an inner For with bounds that are not constants.
  static constexpr int64_t kUnknownTrips = 8;

  bool safe = true;
  bool has_target_add = false;
  std::string reason;
  double trip_work_ns = 0.0;

  void refuse(const std::string& why) {
    if (safe) {
      safe = false;
      reason = why;
    }
  }
  double refuse_ns(const std::string& why, double ns) {
    refuse(why);
    return ns;
  }

  double walk_region(const Module& m, const std::vector<OpId>& def, RegionId r,
                     bool check_safety = true) {
    double ns = 0.0;
    for (OpId oi : m.region(r).ops) {
      if (check_safety && !safe) return ns;
      const Op op = m.op(oi);
      if (is_post_ad_or_core_op(op.kind)) {
        if (check_safety) return refuse_ns("body contains PostAD/Core op", ns);
        continue;
      }
      switch (op.kind) {
        case OpKind::Print:
        case OpKind::Rng:
          if (check_safety)
            return refuse_ns(op.kind == OpKind::Print ? "body contains Print"
                                                      : "body contains Rng",
                             ns);
          break;
        case OpKind::TargetAdd:
          has_target_add = true;
          [[fallthrough]];
        case OpKind::Reject:
        case OpKind::FatalError:
          ns += 2.0;
          break;
        case OpKind::CallKernel: {
          if (op.aux >= m.sites.size()) {
            if (check_safety) refuse("invalid CallKernel site");
            return ns;
          }
          const KernelSite& s = m.sites[op.aux];
          if (check_safety && (s.stateful || s.make_state != nullptr))
            return refuse_ns("body contains stateful kernel site", ns);
          if (check_safety && is_disallowed_kernel(s.opcode))
            return refuse_ns("body contains disallowed/nested-parallel kernel",
                             ns);
          ns += kernel_site_work_ns(s);
          break;
        }
        case OpKind::For: {
          int64_t lo = 0, hi = 0, trips = kUnknownTrips;
          if (const_int_value(m, def, m.in(op, 0), &lo) &&
              const_int_value(m, def, m.in(op, 1), &hi) &&
              pass_detail::fits_i32(lo) && pass_detail::fits_i32(hi))
            trips = hi >= lo ? (hi - lo + 1) : 0;
          ns += (double)trips *
                walk_region(m, def, op.region_id(0), check_safety);
          break;
        }
        case OpKind::While:
          // Refuse unconditionally: later-trip While could hang before an
          // earlier trip's reject/error is rethrown.
          if (check_safety) return refuse_ns("body contains While loop", ns);
          ns += 2.0 * walk_region(m, def, op.region_id(0), false) +
                walk_region(m, def, op.region_id(1), false);
          break;
        case OpKind::If: {
          // Use max rather than average so early-return guards (e.g. cm_ddm,
          // mr_ss) do not dilute the hot branch's cost.
          const double t = walk_region(m, def, op.region_id(0), check_safety);
          const double e = walk_region(m, def, op.region_id(1), check_safety);
          ns += 2.0 + std::max(t, e);
          break;
        }
        case OpKind::Const:
        case OpKind::Arg:
        case OpKind::Yield:
        case OpKind::Copy:
        case OpKind::Reshape:
        // Its forward is a copy; its pullback runs only in a reverse sweep.
        case OpKind::CustomVjp:
          break;
        case OpKind::Unary:
        case OpKind::Binary:
        case OpKind::Ternary:
        case OpKind::Gather:
        case OpKind::ScatterAdd:
        case OpKind::Broadcast:
        case OpKind::Concat:
        case OpKind::Cmp:
        case OpKind::Select:
        case OpKind::Cast:
        case OpKind::Extract:
        case OpKind::Insert:
        case OpKind::CheckIndex: {
          const int64_t len = op.n_out > 0 ? m.type(m.out(op, 0)).size() : 1;
          const bool heavy =
              (op.kind == OpKind::Unary && is_heavy_unary((UnaryOp)op.sub)) ||
              (op.kind == OpKind::Binary && is_heavy_binary((BinaryOp)op.sub));
          const double unit =
              heavy ? 15.0 : (op.kind == OpKind::Ternary ? 3.0 : 2.0);
          ns += unit * (double)len;
          break;
        }
        case OpKind::Reduce: {
          const int64_t len = op.n_in > 0 ? m.type(m.in(op, 0)).size() : 1;
          ns += ((ReduceOp)op.sub == ReduceOp::LogSumExp ? 18.0 : 2.5) *
                (double)len;
          break;
        }
        case OpKind::DotRun:
          ns += 2.5 * (double)std::max<int64_t>(1, (int64_t)op.aux);
          break;
        case OpKind::Count_:
          if (check_safety) return refuse_ns("invalid op kind", ns);
          break;
        default:
          break;
      }
    }
    return ns;
  }
};

constexpr int64_t kSegMaxCarried = 256;

bool match_for_bounds(const Module& m, const std::vector<OpId>& def,
                      const Op& op, int64_t* lo, int64_t* hi, int64_t* trips,
                      std::string* reason) {
  if (!const_int_value(m, def, m.in(op, 0), lo) ||
      !const_int_value(m, def, m.in(op, 1), hi)) {
    *reason = "For bounds are not compile-time constants";
    return false;
  }
  // Stan loop bounds are 32-bit ints. Holding to that range keeps the trip
  // count, the chunk partition and the row-window proof free of overflow.
  if (!pass_detail::fits_i32(*lo) || !pass_detail::fits_i32(*hi)) {
    *reason = "For bounds are outside the 32-bit int range";
    return false;
  }
  if (*hi < *lo) {
    *reason = "For trip count is zero";
    return false;
  }
  *trips = *hi - *lo + 1;
  if (*trips < 2) {
    *reason = "For trip count is less than 2";
    return false;
  }
  return true;
}

bool validate_parfor_head(const Module& m, const std::vector<OpId>& def,
                          OpId for_op, bool carried, int64_t* lo, int64_t* hi,
                          int64_t* trips, std::string* reason) {
  if (!for_op.valid() || for_op.v >= m.num_ops())
    return *reason = "invalid op id", false;
  const Op op = m.op(for_op);
  if (op.kind != OpKind::For) return *reason = "not a For op", false;
  if ((op.law & kForReverse) != 0) return *reason = "reverse For loop", false;
  if (carried) {
    if (op.n_out == 0 || op.n_in != 2 + op.n_out)
      return *reason = "not a carried-value For loop", false;
    if (op.n_out > kSegMaxCarried)
      return *reason = "too many loop-carried slots", false;
  } else if (op.n_out != 0 || op.n_in != 2) {
    return *reason = "For loop has loop-carried values", false;
  }
  if ((int)m.region(op, 0).args.size() != 1 + op.n_out)
    return *reason = carried ? "malformed For body args"
                             : "For body has carried region args",
           false;
  return match_for_bounds(m, def, op, lo, hi, trips, reason);
}

enum class SumSlotKind : uint8_t {
  None = 0,
  ScatterSum,        // vector[N] v = +0.0; ... v[idx] += delta; ... sum(v)
  ScatterOverwrite,  // vector[N] v [= init]; ... v[idx] = val; ... sum(v)
  ScalarSum,         // real acc = +0.0; ... acc += delta; / acc -= delta;
};

struct SumSlotPlan {
  SumSlotKind kind = SumSlotKind::None;
  int slot = -1;
  bool init_is_pos_zero = false;
  OpId sum_op{};  // CallKernel(OP_SUM_VEC) or Reduce(ReduceOp::Sum)
  ValueId sum_out{};
  OpId sole_tadd_op{};
  std::vector<uint32_t> drop_ops;
  std::vector<std::pair<uint32_t, ValueId>> op_to_delta;
  std::vector<uint32_t> negate_delta_ops;
  DropMaskTable drop_if_outs;
  DropMaskTable drop_for_slots;
  bool fast_path_ok = false;
};

bool analyze_sum_slot(const Module& m, const FnInfo& fn_info, RegionId parent_r,
                      OpId for_op, int slot, int64_t lo, int64_t hi,
                      SumSlotPlan* plan);

ParForAnalysis analyze_parfor_loop_impl(const Module& m, uint32_t fn_idx,
                                        const FnInfo& fn_info,
                                        RegionId parent_r, OpId for_op,
                                        SumSlotPlan* out_sum_plan = nullptr) {
  ParForAnalysis res;
  const auto& def = fn_info.def_op;
  int64_t lo = 0, hi = 0, trips = 0;
  if (!for_op.valid() || for_op.v >= m.num_ops()) {
    res.reason = "invalid op id";
    return res;
  }
  const Op op = m.op(for_op);
  if (op.n_out == 0) {
    if (!validate_parfor_head(m, def, for_op, /*carried=*/false, &lo, &hi,
                              &trips, &res.reason))
      return res;
    BodyCheck check;
    check.trip_work_ns = check.walk_region(m, def, op.region_id(0));
    if (!check.safe) {
      res.reason = check.reason;
      return res;
    }
    if (!check.has_target_add) {
      res.reason = "For body has no TargetAdd";
      return res;
    }
    res.safe = true;
    res.lo = lo;
    res.hi = hi;
    res.trip_count = trips;
    res.work_ns = (double)trips * check.trip_work_ns;
    if (out_sum_plan) *out_sum_plan = SumSlotPlan{};
    return res;
  }
  if (fn_idx >= m.functions.size() ||
      m.functions[fn_idx].role != FunctionRole::LogProb) {
    res.reason = "carried For outlining requires LogProb function";
    return res;
  }
  if (op.n_out != 1) {
    res.reason = "For loop has loop-carried values";
    return res;
  }
  if (!validate_parfor_head(m, def, for_op, /*carried=*/true, &lo, &hi, &trips,
                            &res.reason))
    return res;
  BodyCheck check;
  check.trip_work_ns = check.walk_region(m, def, op.region_id(0));
  if (!check.safe) {
    res.reason = check.reason;
    return res;
  }
  if (check.has_target_add) {
    res.reason = "For body combines TargetAdd with loop-carried values";
    return res;
  }
  SumSlotPlan sp;
  if (!analyze_sum_slot(m, fn_info, parent_r, for_op, /*slot=*/0, lo, hi,
                        &sp)) {
    res.reason = "For loop has loop-carried values";
    return res;
  }
  if (!sp.fast_path_ok) {
    res.reason = "sum slot requires segmented index proof";
    return res;
  }
  res.safe = true;
  res.lo = lo;
  res.hi = hi;
  res.trip_count = trips;
  res.work_ns = (double)trips * check.trip_work_ns;
  if (out_sum_plan) *out_sum_plan = std::move(sp);
  return res;
}

// Collects all outer ValueIds read inside `root` (not defined inside `root`).
void collect_outer_uses(const Module& m, RegionId root,
                        std::vector<ValueId>* outer_order) {
  std::vector<uint8_t> local_defs(m.types.size(), 0);
  std::vector<uint8_t> outer_seen(m.types.size(), 0);
  auto walk = [&](auto&& self, RegionId r) -> void {
    const Region& reg = m.region(r);
    for (ValueId a : reg.args) local_defs[a.v] = 1;
    for (OpId oi : reg.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        if (!local_defs[v.v] && !outer_seen[v.v]) {
          outer_seen[v.v] = 1;
          outer_order->push_back(v);
        }
      }
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      for (int k = 0; k < op.n_out; ++k) local_defs[m.out(op, k).v] = 1;
    }
  };
  walk(walk, root);
}

// The constant k when `idx` is the For body's induction variable `iv` plus
// k (iv, iv + k, k + iv or iv - k).
std::optional<int64_t> iv_offset(const Module& m, const std::vector<OpId>& def,
                                 ValueId iv, ValueId idx) {
  if (idx == iv) return 0;
  const OpId did = idx.v < def.size() ? def[idx.v] : OpId{};
  if (!did.valid()) return std::nullopt;
  const Op op = m.op(did);
  if (op.kind != OpKind::Binary || op.n_in != 2) return std::nullopt;
  const auto sub = (BinaryOp)op.sub;
  int64_t k = 0;
  // k must be a 32-bit int, so that -k and iv + k cannot overflow.
  if (sub == BinaryOp::IAdd || sub == BinaryOp::ISub) {
    if (m.in(op, 0) == iv && const_int_value(m, def, m.in(op, 1), &k) &&
        pass_detail::fits_i32(k))
      return sub == BinaryOp::IAdd ? k : -k;
    if (sub == BinaryOp::IAdd && m.in(op, 1) == iv &&
        const_int_value(m, def, m.in(op, 0), &k) && pass_detail::fits_i32(k))
      return k;
  }
  return std::nullopt;
}

// A captured vector that the loop body reads only as v[iv + k], with every
// k a constant and every such element inside v on every trip, can go to
// each chunk as a window of the rows it reads. Returns [kmin, kmax], or
// nothing when v must stay whole.
std::optional<std::pair<int64_t, int64_t>> row_window(
    const Module& m, const std::vector<OpId>& def, OpId for_op, ValueId v,
    int64_t lo, int64_t hi) {
  const Type t = m.type(v);
  if (t.rank != 1) return std::nullopt;
  const Op for_ = m.op(for_op);
  const ValueId iv = m.region(for_, 0).args[0];
  int64_t kmin = std::numeric_limits<int64_t>::max();
  int64_t kmax = std::numeric_limits<int64_t>::min();
  bool ok = true;
  auto walk = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.region(r).ops) {
      if (!ok) return;
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        if (m.in(op, k) != v) continue;
        const auto off = op.kind == OpKind::Extract && op.n_in == 2 && k == 0
                             ? iv_offset(m, def, iv, m.in(op, 1))
                             : std::nullopt;
        if (!off) {
          ok = false;
          return;
        }
        kmin = std::min(kmin, *off);
        kmax = std::max(kmax, *off);
      }
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
    }
  };
  walk(walk, for_.region_id(0));
  if (!ok || kmin > kmax) return std::nullopt;
  if (!pass_detail::fits_i32(lo) || !pass_detail::fits_i32(hi))
    return std::nullopt;
  if (lo + kmin < 0 || hi + kmax >= t.size()) return std::nullopt;
  return std::make_pair(kmin, kmax);
}

// Clones a module op tree across (or within) modules. Supports row-windowed
// input overrides for plain OP_PAR_FOR outlining, as well as SumSlotPlan slot
// dropping/rewriting and typed OP_PAR_FOR_BAIL fallback guards.
struct IrRegionCloner {
  const Module& src;
  Module& dst;
  std::vector<ValueId> vmap;
  std::vector<uint32_t> msg_map;
  std::vector<uint8_t> drop_ops;
  std::vector<ValueId> op_to_delta;
  std::vector<uint8_t> negate_delta;
  DropMaskTable drop_if_outs;
  DropMaskTable drop_for_slots;
  std::vector<uint8_t> spec_nan_guard_ifs;
  std::vector<ValueId> spec_guard_ew_tbl;
  std::function<std::optional<ValueId>(const Op&, int)> input_override;
  bool any_compensated = false;
  bool has_effect = false;
  bool has_target_add = false;

  void set_vmap(uint32_t old_v, ValueId nv) { set_at(vmap, old_v, nv); }
  ValueId get_vmap(uint32_t old_v) const {
    return old_v < vmap.size() ? vmap[old_v] : ValueId{};
  }
  static bool is_dropped(const std::vector<uint8_t>* m, int k) {
    return m && k >= 0 && k < (int)m->size() && (*m)[(size_t)k];
  }
  void mark_drop_op(uint32_t oi) { set_at<uint8_t>(drop_ops, oi, 1, 0); }
  void set_op_delta(uint32_t oi, ValueId dv, bool negate = false) {
    set_at(op_to_delta, oi, dv);
    if (negate) set_at<uint8_t>(negate_delta, oi, 1, 0);
  }
  void set_spec_guard_ew_tbl(uint32_t oi, ValueId tbl) {
    set_at(spec_guard_ew_tbl, oi, tbl);
  }

  void clone_region_args(RegionId sr, RegionId dr,
                         const std::vector<uint8_t>* drop_for_mask = nullptr) {
    const Region& sub_src = src.region(sr);
    for (size_t ai = 0; ai < sub_src.args.size(); ++ai) {
      if (is_dropped(drop_for_mask, (int)ai - 1)) continue;
      const ValueId sa = sub_src.args[ai];
      const ValueId da = add_val(src.type(sa));
      set_vmap(sa.v, da);
      dst.regions[dr.v].args.push_back(da);
    }
  }

  ValueId add_val(Type t) { return new_val(dst, t); }

  uint32_t copy_const_or_arg_pool(const Op& sop, const Type& t) {
    if (&src == &dst) return sop.aux;
    const auto& sp = sop.kind == OpKind::Const ? src.pool : src.data_pool;
    auto& dp = sop.kind == OpKind::Const ? dst.pool : dst.data_pool;
    const uint32_t off = (uint32_t)dp.size();
    dp.insert(dp.end(), sp.begin() + sop.aux, sp.begin() + sop.aux + t.size());
    return off;
  }

  bool try_clone_const_or_arg(const std::vector<OpId>& def, ValueId ov,
                              std::vector<OpId>* out_ops) {
    const OpId did = ov.v < def.size() ? def[ov.v] : OpId{};
    if (!did.valid()) return false;
    const Op dop = src.op(did);
    if (!is_const_or_arg(dop.kind)) return false;
    const Type t = src.type(ov);
    const ValueId nv = add_val(t);
    Op nop = dop;
    nop.aux = copy_const_or_arg_pool(dop, t);
    append_op(dst, nop, {}, {nv}, out_ops);
    set_vmap(ov.v, nv);
    return true;
  }

  template <typename CaptureFn>
  void clone_or_capture_outer(const std::vector<OpId>& def,
                              const std::vector<ValueId>& outer_vals,
                              std::vector<OpId>* out_ops, CaptureFn&& cap) {
    for (ValueId ov : outer_vals)
      if (!try_clone_const_or_arg(def, ov, out_ops)) set_vmap(ov.v, cap(ov));
  }

  uint32_t clone_msg(uint32_t old_idx) {
    if (old_idx < msg_map.size() && msg_map[old_idx] != UINT32_MAX)
      return msg_map[old_idx];
    const uint32_t ni = (uint32_t)dst.messages.size();
    dst.messages.push_back(src.messages[old_idx]);
    if (old_idx < src.message_specs.size()) {
      if (dst.message_specs.size() < ni) dst.message_specs.resize(ni);
      dst.message_specs.push_back(src.message_specs[old_idx]);
    }
    if (old_idx >= msg_map.size()) msg_map.resize(old_idx + 1, UINT32_MAX);
    msg_map[old_idx] = ni;
    return ni;
  }

  ValueId map_val(ValueId v) {
    const ValueId mv = get_vmap(v.v);
    if (!mv.valid()) throw std::logic_error("parfor outline: unmapped value");
    return mv;
  }

  void emit_bail_op(RegionId tr_id) {
    if (!append_kernel_call(dst, OP_PAR_FOR_BAIL, 0, {}, 0, nullptr, {}, {}, 0,
                            true, kEffect | kMayThrow, nullptr, &tr_id))
      throw std::logic_error("OP_PAR_FOR_BAIL kernel is not registered");
  }

  void clone_region(RegionId src_r, RegionId dst_r,
                    const std::vector<uint8_t>* drop_yield = nullptr) {
    const Region& sreg = src.region(src_r);
    for (OpId oi : sreg.ops) {
      if (oi.v < drop_ops.size() && drop_ops[oi.v]) continue;
      const Op sop = src.op(oi);
      // Rewrite SumSlotPlan Insert / Add / Sub -> [Neg] TargetAdd(delta).
      if (oi.v < op_to_delta.size() && op_to_delta[oi.v].valid()) {
        ValueId dv = map_val(op_to_delta[oi.v]);
        if (oi.v < negate_delta.size() && negate_delta[oi.v])
          dv = emit_simple_op(dst, OpKind::Unary, (uint16_t)UnaryOp::Neg, {dv},
                              dst.type(dv), nullptr, &dst_r);
        append_target_add(dst, dv, kEffect, nullptr, &dst_r);
        has_target_add = true;
        continue;
      }

      // Drop selected outputs from Yield ops.
      if (sop.kind == OpKind::Yield && drop_yield != nullptr) {
        std::vector<ValueId> kept;
        for (int k = 0; k < sop.n_in; ++k)
          if (!is_dropped(drop_yield, k))
            kept.push_back(map_val(src.in(sop, k)));
        emit_yield_op(dst, kept, nullptr, &dst_r);
        continue;
      }

      Op nop = sop;
      const std::vector<uint8_t>* my_drop_if =
          sop.kind == OpKind::If ? find_drop_mask(drop_if_outs, oi.v) : nullptr;
      const std::vector<uint8_t>* my_drop_for =
          sop.kind == OpKind::For ? find_drop_mask(drop_for_slots, oi.v)
                                  : nullptr;

      // Resolve inputs before taking dst.operands.size() so input_override may
      // emit helper ops (such as row-window slot index arithmetic) into dst.
      std::vector<ValueId> resolved_ins;
      resolved_ins.reserve(sop.n_in);
      for (int k = 0; k < sop.n_in; ++k) {
        if (is_dropped(my_drop_for, k - 2)) continue;
        const auto overridden =
            input_override ? input_override(sop, k) : std::optional<ValueId>{};
        resolved_ins.push_back(overridden ? *overridden
                                          : map_val(src.in(sop, k)));
      }
      nop.first_in = (uint32_t)dst.operands.size();
      nop.n_in = (uint16_t)resolved_ins.size();
      dst.operands.insert(dst.operands.end(), resolved_ins.begin(),
                          resolved_ins.end());

      // Map outputs.
      nop.first_out = (uint32_t)dst.operands.size();
      uint16_t n_out = 0;
      const auto* drop_out = my_drop_if ? my_drop_if : my_drop_for;
      for (int k = 0; k < sop.n_out; ++k) {
        if (drop_out && k < (int)drop_out->size() && (*drop_out)[(size_t)k])
          continue;
        const ValueId old_y = src.out(sop, k);
        const ValueId new_y = add_val(src.type(old_y));
        set_vmap(old_y.v, new_y);
        dst.operands.push_back(new_y);
        ++n_out;
      }
      nop.n_out = n_out;

      if (is_const_or_arg(sop.kind)) {
        nop.aux = copy_const_or_arg_pool(sop, src.type(src.out(sop, 0)));
      } else if (sop.kind == OpKind::CallKernel) {
        const uint32_t sidx = (uint32_t)dst.sites.size();
        dst.sites.push_back(src.sites[sop.aux]);
        nop.aux = sidx;
      } else if (sop.kind == OpKind::Reject || sop.kind == OpKind::FatalError) {
        nop.aux = clone_msg(sop.aux);
        if (sop.flags & kEffect) has_effect = true;
      } else if (sop.kind == OpKind::CheckIndex) {
        if (sop.sub > 0) nop.sub = (uint16_t)(clone_msg(sop.sub - 1) + 1);
      } else if (sop.kind == OpKind::TargetAdd) {
        if (sop.flags & kCompensated) any_compensated = true;
        has_target_add = true;
      }

      if (sop.n_regions > 0) {
        const uint32_t first_r = (uint32_t)dst.regions.size();
        nop.first_region = first_r;
        nop.n_regions = sop.n_regions;
        for (int k = 0; k < sop.n_regions; ++k) dst.regions.emplace_back();
        const bool is_spec_guard =
            sop.kind == OpKind::If && sop.n_regions == 2 &&
            oi.v < spec_nan_guard_ifs.size() && spec_nan_guard_ifs[oi.v] != 0;
        if (is_spec_guard) {
          // Clone the else arm normally; replace the speculative then arm with
          // OP_PAR_FOR_BAIL (guarded by the slot's ever_written bitmask when
          // the slot is Hybrid so static ReadOnly holes stay on the fast path).
          const RegionId sr0 = sop.region_id(0), sr1 = sop.region_id(1);
          const RegionId dr0{first_r}, dr1{first_r + 1u};
          clone_region(sr1, dr1, drop_out);
          const ValueId ew_tbl = oi.v < spec_guard_ew_tbl.size()
                                     ? spec_guard_ew_tbl[oi.v]
                                     : ValueId{};
          const auto& sr0_ops = src.region(sr0).ops;
          if (ew_tbl.valid() && !sr0_ops.empty() &&
              src.op(sr0_ops[0]).kind == OpKind::Extract &&
              src.op(sr0_ops[0]).n_in >= 2) {
            const Op ext = src.op(sr0_ops[0]);
            std::vector<ValueId> eins{ew_tbl};
            for (int ii = 1; ii < ext.n_in; ++ii)
              eins.push_back(map_val(src.in(ext, ii)));
            const ValueId ew_v =
                emit_simple_op(dst, OpKind::Extract, 0, eins,
                               Type::scalar(Elem::I32), nullptr, &dr0);
            const ValueId zv = emit_const_i32(dst, 0, nullptr, &dr0);
            const ValueId cv = emit_simple_op(
                dst, OpKind::Cmp, (uint16_t)CmpOp::Ne, {ew_v, zv},
                Type::scalar(Elem::I1), nullptr, &dr0);
            const RegionId gr0 = new_region(dst);
            const RegionId gr1 = new_region(dst);
            emit_bail_op(gr0);
            emit_yield_op(dst, {}, nullptr, &gr0);
            emit_yield_op(dst, {}, nullptr, &gr1);
            emit_if_op(dst, cv, gr0, nullptr, &dr0);
            clone_region(sr0, dr0, drop_out);
          } else {
            const Op ey = src.op(src.region(sr1).ops.back());
            emit_bail_op(dr0);
            std::vector<ValueId> dummy_ins;
            for (int k = 0; k < sop.n_out; ++k) {
              if (is_dropped(drop_out, k)) continue;
              const ValueId ev = src.in(ey, k), mv = get_vmap(ev.v);
              bool in_sr1 = false;
              if (mv.valid()) {
                for (OpId r_oi : src.region(sr1).ops) {
                  const Op rop = src.op(r_oi);
                  for (int o = 0; o < rop.n_out; ++o)
                    if (src.out(rop, o) == ev) in_sr1 = true;
                }
              }
              if (mv.valid() && !in_sr1) {
                dummy_ins.push_back(mv);
              } else {
                const Type et = src.type(ev);
                dummy_ins.push_back(emit_const_pool(
                    dst, et, nullptr, (size_t)et.size(), nullptr, &dr0));
              }
            }
            emit_yield_op(dst, dummy_ins, nullptr, &dr0);
          }
        } else {
          for (int k = 0; k < sop.n_regions; ++k) {
            const RegionId sr = sop.region_id(k);
            const RegionId dr{first_r + (uint32_t)k};
            clone_region_args(sr, dr, my_drop_for);
            clone_region(sr, dr, drop_out);
          }
        }
      } else {
        nop.first_region = 0;
        nop.n_regions = 0;
      }

      dst.regions[dst_r.v].ops.push_back(dst.add_op(nop));
    }
  }
};

// Compiles a single-function High-stage child Module into a joint FwdBwd
// RegionMap StanLirProgram (shared by plain outlining, segmented outlining,
// and lazy fallback compilation).
std::shared_ptr<StanLirProgram> compile_parfor_program(
    std::shared_ptr<Module> cm, uint32_t child_fn, std::vector<LiveIn> ins,
    bool has_effect, const char* verify_label) {
  auto prog = std::make_shared<StanLirProgram>();
  prog->plain_fn = child_fn;
  prog->multi_sweep = false;
  AdOptions ad_opt;
  ad_opt.multi_sweep = false;
  ad_opt.contract_fma = true;
  ad_opt.joint = true;
  prog->ad = build_reverse_ad(*cm, child_fn, ad_opt);
  lower_to_core(*cm);
  compact_pool(*cm);
  assert_module_valid(*cm, IrStage::Core, verify_label);
  prog->has_target = true;
  prog->has_effect = has_effect;
  prog->kind = ProgramKind::RegionMap;
  prog->ins = std::move(ins);
  prog->module = std::move(cm);
  return prog;
}

// Packs > 6 inputs into a single Concat vector for KernelSite (max 6 inputs).
bool pack_parfor_inputs(Module& m, std::vector<ValueId>* inputs,
                        std::vector<bool>* active,
                        std::vector<ChildWindow>* bindings,
                        std::vector<OpId>* replacement_ops) {
  if (inputs->size() <= 6) return true;
  const size_t packed = inputs->size() - 5;
  if (packed > std::numeric_limits<uint16_t>::max()) return false;
  int64_t checked_total = 0;
  for (size_t k = 0; k < packed; ++k) {
    const int64_t sz = m.type((*inputs)[k]).size();
    if (sz < 0 || checked_total > std::numeric_limits<int32_t>::max() - sz)
      return false;
    checked_total += sz;
  }
  std::vector<int64_t> offset(packed, 0);
  std::vector<ValueId> parts;
  int64_t total_len = 0;
  bool any_act = false;
  bool any_svar = false;
  for (size_t k = 0; k < packed; ++k) {
    offset[k] = total_len;
    ValueId part = (*inputs)[k];
    Type pt = m.type(part);
    total_len += pt.size();
    any_act = any_act || (*active)[k];
    any_svar = any_svar || pt.has(kStaticVar);
    if (pt.elem != Elem::F64) {
      Type ft = pt;
      ft.elem = Elem::F64;
      part = emit_simple_op(m, OpKind::Cast, (uint16_t)CastOp::ToF64, {part},
                            ft, replacement_ops, nullptr, false);
    }
    parts.push_back(part);
  }
  Type ct = Type::vec((int32_t)total_len, Elem::F64);
  if (any_svar) ct.flags |= kStaticVar;
  const ValueId joined = emit_simple_op(m, OpKind::Concat, 0, parts, ct,
                                        replacement_ops, nullptr, false);

  for (auto& bind : *bindings) {
    if ((size_t)bind.input < packed) {
      bind.offset += offset[(size_t)bind.input];
      bind.input = 0;
    } else {
      bind.input -= (int)packed - 1;
    }
  }
  inputs->erase(inputs->begin(), inputs->begin() + (ptrdiff_t)packed);
  inputs->insert(inputs->begin(), joined);
  std::vector<bool> kept{any_act};
  kept.insert(kept.end(), active->begin() + (ptrdiff_t)packed, active->end());
  *active = std::move(kept);
  return true;
}

// Emits pack_parfor_inputs + CallKernel(OP_PAR_FOR) (+ optional TargetAdd)
// into `out_ops`, returning the scalar result ValueId (invalid on failure).
ValueId emit_parfor_call(
    Module& m, std::shared_ptr<ParForSpec> spec, std::vector<ValueId> inputs,
    std::vector<bool> active, bool emit_target_add, bool any_compensated,
    std::vector<OpId>* out_ops, bool* out_any_active,
    FunctionRef<void(const ParForSpec&)> on_pack = nullptr) {
  if (!pack_parfor_inputs(m, &inputs, &active, &spec->bindings, out_ops))
    return ValueId{};
  if (on_pack) on_pack(*spec);

  std::vector<int64_t> in_lens;
  in_lens.reserve(inputs.size());
  uint8_t mask = 0;
  bool any_active = false;
  for (size_t k = 0; k < inputs.size(); ++k) {
    in_lens.push_back(m.type(inputs[k]).size());
    if (active[k]) {
      mask |= (uint8_t)(1u << k);
      any_active = true;
    }
  }

  Type res_t = Type::scalar(Elem::F64);
  if (any_active) res_t.flags |= kStaticVar;
  const ValueId res_v = new_val(m, res_t, /*clear_needs_adj=*/false);
  if (!append_kernel_call(m, OP_PAR_FOR, 0, in_lens, 1, spec, inputs, {res_v},
                          mask, true, kEffect | kMayThrow, out_ops)) {
    m.types.pop_back();
    return ValueId{};
  }

  if (emit_target_add)
    append_target_add(m, res_v, kEffect | (any_compensated ? kCompensated : 0),
                      out_ops);
  if (out_any_active) *out_any_active = any_active;
  return res_v;
}

struct OutlinedLoop {
  std::shared_ptr<ParForSpec> spec;
  std::vector<ValueId> captured_vals;
  std::vector<bool> captured_active;
  bool any_compensated = false;
  bool has_effect = false;
};

struct ParForChildCtx {
  std::shared_ptr<Module> cm;
  Builder b;
  uint32_t child_fn = 0;
  ValueId p_lo{};
  ValueId p_hi{};
  std::vector<LiveIn> ins;
  std::vector<ValueId> captured_vals;
  std::vector<bool> captured_active;
  std::vector<int64_t> cap_at;
  int64_t flat_at = 2;

  ParForChildCtx(const Module& src, std::shared_ptr<Module> m,
                 bool with_bounds = true, const char* cap_prefix = "cap_")
      : cm(std::move(m)), b(*cm), flat_at(0), prefix(cap_prefix) {
    cm->idata = src.idata;
    child_fn = b.begin_function(FunctionRole::LogProb);
    if (with_bounds) {
      p_lo = b.param(Type::scalar(Elem::I32), false, false);
      p_hi = b.param(Type::scalar(Elem::I32), false, false);
      ins.push_back(LiveIn{"parfor_lo", 1, false, false});
      ins.push_back(LiveIn{"parfor_hi", 1, false, false});
      flat_at = 2;
    }
  }
  const char* prefix = "cap_";

  ValueId add_capture(
      const Module& src, ValueId ov, bool act,
      const std::optional<std::pair<int64_t, int64_t>>& rows = std::nullopt,
      int64_t max_trips = 0) {
    const Type t = src.type(ov);
    const bool svar = t.has(kStaticVar);
    Type pt = t;
    pt.flags &= (uint8_t)~kNeedsAdjoint;
    if (rows) pt.dims[0] = (int32_t)(max_trips + rows->second - rows->first);
    const ValueId pv = b.param(pt, svar, act);
    captured_vals.push_back(ov);
    captured_active.push_back(act);
    cap_at.push_back(flat_at);
    char cap_name[32];
    std::snprintf(cap_name, sizeof(cap_name), "%s%zu", prefix,
                  captured_vals.size() - 1);
    ins.push_back(LiveIn{cap_name, pt.size(), act, svar});
    flat_at += pt.size();
    return pv;
  }
};

std::shared_ptr<ParForSpec> make_parfor_spec(ParForChildCtx& ctx, int64_t lo,
                                             int64_t hi, int64_t chunks,
                                             double work_ns, bool has_effect,
                                             const char* label) {
  ctx.b.set_results({});
  assert_function_valid(*ctx.cm, FuncId{ctx.child_fn}, IrStage::High,
                        (std::string(label) + ":high").c_str());
  auto spec = std::make_shared<ParForSpec>();
  spec->program = compile_parfor_program(std::move(ctx.cm), ctx.child_fn,
                                         std::move(ctx.ins), has_effect, label);
  spec->lo = lo;
  spec->hi = hi;
  spec->chunks = chunks;
  spec->work_ns = work_ns;
  return spec;
}

void configure_cloner_sum_slot(IrRegionCloner& cloner, const SumSlotPlan& sp) {
  for (uint32_t d : sp.drop_ops) cloner.mark_drop_op(d);
  for (const auto& [oi, dv] : sp.op_to_delta) cloner.set_op_delta(oi, dv);
  for (uint32_t oi : sp.negate_delta_ops)
    set_at<uint8_t>(cloner.negate_delta, oi, 1, 0);
  auto merge_drops = [](DropMaskTable& dst, const DropMaskTable& src) {
    for (const auto& [id, dv] : src) {
      auto& out = get_drop_mask(dst, id);
      if (out.empty()) out.assign(dv.size(), 0);
      for (size_t j = 0; j < dv.size(); ++j) out[j] |= dv[j];
    }
  };
  merge_drops(cloner.drop_if_outs, sp.drop_if_outs);
  merge_drops(cloner.drop_for_slots, sp.drop_for_slots);
}

bool finalize_sum_slot_in_parent(Module& m, const SumSlotPlan& sp,
                                 ValueId res_v, bool res_active,
                                 bool has_prologue, ValueId prol_val,
                                 bool prol_active, std::vector<OpId>* pre_ops,
                                 pass_detail::Remap* remaps,
                                 std::vector<OpId>* erases) {
  if (sp.kind == SumSlotKind::ScalarSum) {
    remaps->set(sp.sum_out, res_v);
    return true;
  }
  erases->push_back(sp.sum_op);
  ValueId total_v = res_v;
  if (has_prologue) {
    const ValueId psum_v =
        emit_sum_consumer(m, m, sp.sum_op, prol_val, prol_active, pre_ops);
    if (!psum_v.valid()) return false;
    Type add_t = Type::scalar(Elem::F64);
    if (res_active || prol_active) add_t.flags |= kStaticVar;
    total_v = emit_simple_op(m, OpKind::Binary, (uint16_t)BinaryOp::Add,
                             {psum_v, res_v}, add_t, pre_ops, nullptr, false);
  }
  remaps->set(sp.sum_out, total_v);
  return true;
}

// Shared outliner: compiles any pure TargetAdd For(lo, hi) loop (`n_out == 0`)
// or Tier-1 single-slot SumSlotPlan loop (`n_out == 1`) into a single
// OP_PAR_FOR child StanLirProgram.
OutlinedLoop build_outlined_child(const Module& m, const StageMap& stage,
                                  const std::vector<OpId>& def, OpId for_op,
                                  const ParForAnalysis& info, int64_t chunks,
                                  bool allow_row_windows = true,
                                  const SumSlotPlan* sum_plan = nullptr) {
  OutlinedLoop out;
  const Op orig_for = m.op(for_op);
  const RegionId orig_body = orig_for.region_id(0);

  std::vector<ValueId> outer_vals;
  collect_outer_uses(m, orig_body, &outer_vals);

  ParForChildCtx ctx(m, std::make_shared<Module>());
  auto& cm = ctx.cm;
  const ValueId p_lo = ctx.p_lo;
  const ValueId p_hi = ctx.p_hi;
  auto& cap_at = ctx.cap_at;
  IrRegionCloner cloner{m, *cm};
  if (sum_plan) configure_cloner_sum_slot(cloner, *sum_plan);

  std::vector<std::optional<std::pair<int64_t, int64_t>>> cap_rows;
  std::vector<std::pair<uint32_t, int64_t>> rows_kmin;
  const int64_t max_trips = ChunkPlan{info.hi - info.lo + 1, chunks}.longest();

  auto& child_body_ops = cm->regions[cm->functions[ctx.child_fn].body.v].ops;
  cloner.clone_or_capture_outer(
      def, outer_vals, &child_body_ops, [&](ValueId ov) {
        const auto rows = allow_row_windows
                              ? row_window(m, def, for_op, ov, info.lo, info.hi)
                              : std::nullopt;
        const ValueId pv =
            ctx.add_capture(m, ov, stage.active(ov), rows, max_trips);
        if (rows) rows_kmin.push_back({pv.v, rows->first});
        cap_rows.push_back(rows);
        return pv;
      });
  out.captured_vals = std::move(ctx.captured_vals);
  out.captured_active = std::move(ctx.captured_active);

  const RegionId child_for_body = new_region(*cm);
  const ValueId orig_iv = m.region(orig_body).args[0];
  const std::vector<uint8_t> drop_top_slot{1};
  const std::vector<uint8_t>* drop_mask = sum_plan ? &drop_top_slot : nullptr;
  cloner.clone_region_args(orig_body, child_for_body, drop_mask);
  const ValueId new_iv = cloner.map_val(orig_iv);

  std::vector<OpId> index_ops;
  std::vector<std::pair<int64_t, ValueId>> slot_index;
  auto slot_index_of = [&](auto&& self, int64_t d) -> ValueId {
    for (const auto& kv : slot_index)
      if (kv.first == d) return kv.second;
    ValueId y;
    if (d == 0) {
      y = emit_i32_binop(*cm, BinaryOp::ISub, new_iv, p_lo, &index_ops);
    } else {
      const ValueId base = self(self, 0);
      const ValueId k = emit_const_i32(*cm, d, &index_ops);
      y = emit_i32_binop(*cm, BinaryOp::IAdd, base, k, &index_ops);
    }
    slot_index.push_back({d, y});
    return y;
  };

  if (!rows_kmin.empty()) {
    cloner.input_override = [&](const Op& sop,
                                int k) -> std::optional<ValueId> {
      if (k == 1 && sop.kind == OpKind::Extract && sop.n_in == 2) {
        const uint32_t key = cloner.map_val(m.in(sop, 0)).v;
        for (const auto& km : rows_kmin) {
          if (km.first == key) {
            const auto off = iv_offset(m, def, orig_iv, m.in(sop, 1));
            if (!off) throw std::logic_error("parfor outline: row window");
            return slot_index_of(slot_index_of, *off - km.second);
          }
        }
      }
      return std::nullopt;
    };
  }

  cloner.clone_region(orig_body, child_for_body, drop_mask);
  out.any_compensated = cloner.any_compensated;
  out.has_effect = cloner.has_effect || cloner.has_target_add;
  if (!index_ops.empty()) {
    auto& body_ops = cm->regions[child_for_body.v].ops;
    body_ops.insert(body_ops.begin(), index_ops.begin(), index_ops.end());
  }

  RegionId child_root = cm->functions[ctx.child_fn].body;
  emit_for_op(*cm, orig_for.flags, p_lo, p_hi, {}, {}, child_for_body, nullptr,
              &child_root,
              orig_for.n_out == 0 ? (orig_for.law & kForBlock) : 0);

  out.spec = make_parfor_spec(ctx, info.lo, info.hi, chunks, info.work_ns,
                              out.has_effect, "parfor_outline:core");
  for (size_t k = 0; k < out.captured_vals.size(); ++k) {
    ChildWindow bind{(int)k, 0, m.type(out.captured_vals[k]).size(), cap_at[k],
                     out.captured_active[k]};
    if (const auto& rows = cap_rows[k]) {
      bind.rows = true;
      bind.offset = info.lo + rows->first;
      bind.span = rows->second - rows->first;
      bind.len = max_trips + bind.span;
    }
    out.spec->bindings.push_back(bind);
  }
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Data-driven loop segmentation (resetting-recurrence For loops)
// ---------------------------------------------------------------------------

namespace {

constexpr int64_t kSegMaxDataElems = 32768;
constexpr int64_t kSegMaxDataSlotLen = 1024;
constexpr int64_t kSegMaxDataTableElems = 262144;
constexpr int64_t kSegMaxElemTrack = 4096;
constexpr int64_t kSegMaxWhileTrips = 256;
constexpr int64_t kSegMaxInnerForTrips = 4096;
constexpr int64_t kSegMaxTraceOps = 60'000'000;
constexpr int64_t kSegMaxOverlayBytes = 32 * 1024 * 1024;
constexpr int64_t kSegMinSegments = 2;

}  // namespace

struct ParForFallback {
  std::vector<ChildWindow> bindings;
  std::function<std::shared_ptr<const ir::StanLirProgram>()> compile;
  mutable std::mutex mu;
  mutable std::shared_ptr<const ir::StanLirProgram> compiled;

  std::shared_ptr<const ir::StanLirProgram> get_program() const {
    std::lock_guard<std::mutex> lock(mu);
    if (!compiled && compile) compiled = compile();
    return compiled;
  }
};

namespace {

// Returns true iff `op` is a pure High-stage op safe to evaluate concretely
// via FoldEvaluator::run_one during staging analysis.
bool is_fold_pure_op(const Op& op) {
  static constexpr OpKind kPure[] = {
      OpKind::Const,     OpKind::Arg,    OpKind::Copy,       OpKind::Reshape,
      OpKind::Broadcast, OpKind::Cast,   OpKind::CheckIndex, OpKind::Unary,
      OpKind::Binary,    OpKind::Cmp,    OpKind::Select,     OpKind::Extract,
      OpKind::Gather,    OpKind::Insert, OpKind::Concat,     OpKind::Reduce};
  return in_table(kPure, op.kind) ||
         (op.kind == OpKind::Ternary && (TernaryOp)op.sub == TernaryOp::Fma);
}

// Evaluates flat element index of an Extract/Insert op from concrete doubles.
template <typename GetPtr>
bool eval_flat_index(const Module& m, const Op& op, int first, int count,
                     const Type& t, GetPtr&& get, int64_t* out_idx) {
  const int64_t size = t.size();
  if (count == 1 && t.rank != 1 && m.type(m.in(op, first)).size() == 1) {
    const double* iv = get(m.in(op, first));
    if (!iv) return false;
    int64_t idx = 0;
    if (!as_int(iv[0], &idx) || idx < 0 || idx >= size) return false;
    *out_idx = idx;
    return true;
  }
  if (count != t.rank) return false;
  int64_t flat = 0, stride = 1;
  for (int j = 0; j < count; ++j) {
    const double* iv = get(m.in(op, first + j));
    if (!iv) return false;
    int64_t idx = 0;
    if (!as_int(iv[0], &idx) || idx < 0 || idx >= t.dims[(size_t)j])
      return false;
    flat += idx * stride;
    stride *= t.dims[(size_t)j];
  }
  *out_idx = flat;
  return true;
}

ValueId unwrap_index_wrappers(const Module& m, const std::vector<OpId>& def,
                              ValueId v) {
  for (int g = 0; g < 4 && v.v < def.size() && def[v.v].valid(); ++g) {
    const Op op = m.op(def[v.v]);
    if ((op.kind == OpKind::CheckIndex || op.kind == OpKind::Copy) &&
        op.n_in == 1)
      v = m.in(op, 0);
    else
      break;
  }
  return v;
}

std::optional<int64_t> iv_offset_unwrapped(const Module& m,
                                           const std::vector<OpId>& def,
                                           ValueId iv, ValueId idx) {
  idx = unwrap_index_wrappers(m, def, idx);
  if (idx == iv) return 0;
  const OpId did = idx.v < def.size() ? def[idx.v] : OpId{};
  if (!did.valid()) return std::nullopt;
  const Op op = m.op(did);
  if (op.kind != OpKind::Binary || op.n_in != 2) return std::nullopt;
  const auto sub = (BinaryOp)op.sub;
  if (sub != BinaryOp::IAdd && sub != BinaryOp::ISub) return std::nullopt;
  const ValueId lhs = unwrap_index_wrappers(m, def, m.in(op, 0));
  const ValueId rhs = unwrap_index_wrappers(m, def, m.in(op, 1));
  int64_t k = 0;
  if (lhs == iv && const_int_value(m, def, rhs, &k) && pass_detail::fits_i32(k))
    return sub == BinaryOp::IAdd ? k : -k;
  if (sub == BinaryOp::IAdd && rhs == iv && const_int_value(m, def, lhs, &k) &&
      pass_detail::fits_i32(k))
    return k;
  return std::nullopt;
}

// Check if two ValueIds denote the exact same index expression inside a body.
bool same_index_expr(const Module& m, const std::vector<OpId>& def, ValueId a,
                     ValueId b) {
  if (a == b) return true;
  a = unwrap_index_wrappers(m, def, a);
  b = unwrap_index_wrappers(m, def, b);
  if (a == b) return true;
  int64_t ca = 0, cb = 0;
  if (const_int_value(m, def, a, &ca) && const_int_value(m, def, b, &cb))
    return ca == cb;
  return false;
}

bool is_all_pos_zero_const(const Module& m, const std::vector<OpId>& def,
                           ValueId v) {
  if (!v.valid() || v.v >= def.size() || !def[v.v].valid()) return false;
  const Op op = m.op(def[v.v]);
  if (op.kind == OpKind::Broadcast && op.n_in == 1)
    return is_all_pos_zero_const(m, def, m.in(op, 0));
  if (op.kind != OpKind::Const) return false;
  const Type t = m.type(v);
  if (t.elem != Elem::F64) return false;
  const int64_t sz = t.size();
  if (sz <= 0 || op.aux + (size_t)sz > m.pool.size()) return false;
  for (int64_t i = 0; i < sz; ++i) {
    const double d = m.pool[op.aux + (size_t)i];
    if (d != 0.0 || std::signbit(d)) return false;
  }
  return true;
}

bool is_pos_zero_const(const Module& m, const std::vector<OpId>& def,
                       ValueId v) {
  if (!v.valid()) return false;
  const Type t = m.type(v);
  return t.rank == 0 && t.elem == Elem::F64 && t.size() == 1 &&
         is_all_pos_zero_const(m, def, v);
}

bool is_unconditional_sibling_after(const Module& m, RegionId parent_r,
                                    OpId for_op, OpId target) {
  if (!parent_r.valid() || parent_r.v >= m.regions.size()) return false;
  const auto& ops = m.region(parent_r).ops;
  bool seen_for = false;
  for (OpId oi : ops) {
    if (oi == for_op) {
      seen_for = true;
      continue;
    }
    if (!seen_for) continue;
    if (oi == target) return true;
    const Op op = m.op(oi);
    if (op.kind == OpKind::Reject || op.kind == OpKind::FatalError ||
        op.kind == OpKind::Print || op.kind == OpKind::CheckIndex ||
        op.kind == OpKind::If || op.kind == OpKind::For ||
        op.kind == OpKind::While || (op.flags & kMayThrow) != 0)
      return false;
  }
  return false;
}

bool is_scalar_f64(const Type& t) {
  return t.rank == 0 && t.elem == Elem::F64 && t.size() == 1;
}

bool is_sum_vec_or_reduce_sum(const Module& m, const Op& sum_op) {
  if (sum_op.n_in != 1 || sum_op.n_out != 1) return false;
  if (sum_op.kind == OpKind::CallKernel) {
    if (sum_op.aux >= m.sites.size()) return false;
    const KernelSite& s = m.sites[sum_op.aux];
    return s.opcode == OP_SUM_VEC && s.out_len == 1;
  }
  if (sum_op.kind == OpKind::Reduce && (ReduceOp)sum_op.sub == ReduceOp::Sum) {
    const Type rt = m.type(m.out(sum_op, 0));
    return is_scalar_f64(rt);
  }
  return false;
}

// Analyzes a single carried slot for ScalarSum, ScatterOverwrite, or
// ScatterSum when the loop body has NO TargetAdd ops. Requires a sole
// unconditional sibling TargetAdd sink for every kind.
bool analyze_sum_slot(const Module& m, const FnInfo& fn_info, RegionId parent_r,
                      OpId for_op, int slot, int64_t lo, int64_t hi,
                      SumSlotPlan* plan) {
  *plan = SumSlotPlan{};
  plan->slot = slot;
  const auto& def = fn_info.def_op;
  const auto& users = fn_info.users;
  const Op fop = m.op(for_op);
  const ValueId init_v = m.in(fop, 2 + slot);
  const ValueId out_v = m.out(fop, slot);
  const Type t = m.type(out_v);
  if (t.elem != Elem::F64) return false;

  const bool is_scalar = is_scalar_f64(t);
  const bool is_vec = (t.rank == 1 && t.size() >= 2);
  if (!is_scalar && !is_vec) return false;

  if (is_scalar) {
    if (!is_pos_zero_const(m, def, init_v)) return false;
    const auto tu_user = single_user_of(fn_info, out_v);
    if (!tu_user || tu_user->second != 0) return false;
    if (m.op(tu_user->first).kind != OpKind::TargetAdd) return false;
    if (!is_unconditional_sibling_after(m, parent_r, for_op, tu_user->first))
      return false;
    plan->kind = SumSlotKind::ScalarSum;
    plan->init_is_pos_zero = true;
    plan->sum_out = out_v;
    plan->sole_tadd_op = tu_user->first;
  } else {
    const auto sum_user = single_user_of(fn_info, out_v);
    if (!sum_user || sum_user->second != 0) return false;
    const OpId sum_oi = sum_user->first;
    if (!is_unconditional_sibling_after(m, parent_r, for_op, sum_oi))
      return false;
    const Op sum_op = m.op(sum_oi);
    if (!is_sum_vec_or_reduce_sum(m, sum_op)) return false;
    const ValueId sum_out = m.out(sum_op, 0);
    const auto tu_user = single_user_of(fn_info, sum_out);
    if (!tu_user || tu_user->second != 0) return false;
    if (m.op(tu_user->first).kind != OpKind::TargetAdd) return false;
    if (!is_unconditional_sibling_after(m, parent_r, sum_oi, tu_user->first))
      return false;
    plan->init_is_pos_zero = is_all_pos_zero_const(m, def, init_v);
    plan->sum_op = sum_oi;
    plan->sum_out = sum_out;
    plan->sole_tadd_op = tu_user->first;
  }

  const RegionId body_r = fop.region_id(0);
  std::vector<uint8_t> is_carrier(m.types.size(), 0);
  std::vector<uint32_t> carrier_list;
  auto add_carrier = [&](uint32_t v) {
    if (is_carrier[v]) return;
    is_carrier[v] = 1;
    carrier_list.push_back(v);
  };
  add_carrier(m.region(body_r).args[1 + (size_t)slot].v);

  auto op_reg = [&](OpId oi) -> RegionId {
    return oi.v < fn_info.op_region.size() ? fn_info.op_region[oi.v]
                                           : RegionId{};
  };
  auto owner_of = [&](RegionId r) -> std::pair<OpId, int> {
    if (!r.valid() || r.v >= fn_info.region_owner.size()) return {{}, -1};
    const OpId oid = fn_info.region_owner[r.v];
    if (!oid.valid()) return {{}, -1};
    const Op o = m.op(oid);
    for (int k = 0; k < o.n_regions; ++k)
      if (o.region_id(k) == r) return {oid, k};
    return {oid, -1};
  };
  auto mark_drop = [](DropMaskTable& tbl, OpId op_id, int n_out, int idx) {
    auto& dv = get_drop_mask(tbl, op_id.v);
    if (dv.empty()) dv.assign((size_t)n_out, 0);
    dv[(size_t)idx] = 1;
  };
  auto add_for_slot = [&](OpId f_id, const Op& f_op, int sidx) -> bool {
    if (sidx < 0 || sidx >= f_op.n_out) return false;
    add_carrier(m.out(f_op, sidx).v);
    add_carrier(m.region(f_op, 0).args[1 + (size_t)sidx].v);
    mark_drop(plan->drop_for_slots, f_id, f_op.n_out, sidx);
    return true;
  };

  bool has_extract = false;
  for (size_t qi = 0; qi < carrier_list.size(); ++qi) {
    const uint32_t cv = carrier_list[qi];
    if (fn_info.n_uses(ValueId{cv}) != users[cv].size()) return false;
    for (const auto& [uoi, idx] : users[cv]) {
      if (!fn_info.within(op_reg(uoi), body_r)) return false;
      const Op u = m.op(uoi);
      if (is_scalar && u.kind == OpKind::Binary && u.n_in == 2 &&
          u.n_out == 1) {
        const auto bsub = (BinaryOp)u.sub;
        if (bsub == BinaryOp::Add && (idx == 0 || idx == 1)) {
          add_carrier(m.out(u, 0).v);
        } else if (bsub == BinaryOp::Sub && idx == 0) {
          add_carrier(m.out(u, 0).v);
        } else {
          return false;
        }
      } else if (is_vec && u.kind == OpKind::Insert && idx == 0) {
        add_carrier(m.out(u, 0).v);
      } else if (is_vec && u.kind == OpKind::Extract && idx == 0) {
        has_extract = true;
      } else if (u.kind == OpKind::Yield) {
        const auto [ow_op, ow_arm] = owner_of(op_reg(uoi));
        if (!ow_op.valid()) return false;
        (void)ow_arm;
        const Op owner = m.op(ow_op);
        if (owner.kind == OpKind::If) {
          if (idx < 0 || idx >= owner.n_out) return false;
          add_carrier(m.out(owner, idx).v);
          mark_drop(plan->drop_if_outs, ow_op, owner.n_out, idx);
        } else if (owner.kind == OpKind::For) {
          if (ow_op != for_op) {
            if (!add_for_slot(ow_op, owner, idx)) return false;
          } else if (idx != slot) {
            return false;
          }
        } else {
          return false;
        }
      } else if (u.kind == OpKind::For && idx >= 2) {
        if (!add_for_slot(uoi, u, idx - 2)) return false;
      } else {
        return false;
      }
    }
  }

  // Explicit top-level Yield closure check.
  const auto top_yop = region_yield_op(m, body_r, fop.n_out);
  if (!top_yop || !is_carrier[m.in(*top_yop, slot).v]) return false;

  auto check_drop = [&](const DropMaskTable& tbl, int n_arms, bool check_init) {
    for (const auto& [op_id, dv] : tbl) {
      const Op iop = m.op(OpId{op_id});
      for (int arm = 0; arm < n_arms; ++arm) {
        const auto yop = region_yield_op(m, iop.region_id(arm), iop.n_out);
        if (!yop) return false;
        for (int k = 0; k < iop.n_out; ++k)
          if (dv[(size_t)k] &&
              (!is_carrier[m.in(*yop, k).v] ||
               (check_init && !is_carrier[m.in(iop, 2 + k).v])))
            return false;
      }
    }
    return true;
  };
  if (!check_drop(plan->drop_if_outs, 2, false) ||
      !check_drop(plan->drop_for_slots, 1, true))
    return false;

  if (is_scalar) {
    std::vector<uint8_t> has_op_delta(m.num_ops(), 0);
    for (uint32_t cv : carrier_list) {
      for (const auto& [uoi, idx] : users[cv]) {
        if (!uoi.valid()) return false;
        const Op u = m.op(uoi);
        if (u.kind != OpKind::Binary) continue;
        const auto bsub = (BinaryOp)u.sub;
        const ValueId delta = m.in(u, 1 - idx);
        if (!is_scalar_f64(m.type(m.out(u, 0))) ||
            !is_scalar_f64(m.type(delta)))
          return false;
        if (is_carrier[delta.v]) return false;
        if (!has_op_delta[uoi.v]) {
          has_op_delta[uoi.v] = 1;
          plan->op_to_delta.push_back({uoi.v, delta});
          if (bsub == BinaryOp::Sub) plan->negate_delta_ops.push_back(uoi.v);
        }
      }
    }
  } else if (has_extract) {
    if (!plan->init_is_pos_zero) return false;
    plan->kind = SumSlotKind::ScatterSum;
    int n_inserts = 0, n_matched_inserts = 0;
    std::vector<uint8_t> has_insert_delta(m.num_ops(), 0);
    for (uint32_t cv : carrier_list) {
      for (const auto& [uoi, idx] : users[cv]) {
        if (!uoi.valid()) return false;
        const Op u = m.op(uoi);
        if (u.kind == OpKind::Extract && idx == 0) {
          if (u.n_in != 2) return false;
          const auto add_u = single_user_of(fn_info, m.out(u, 0));
          if (!add_u) return false;
          const auto [add_oi, add_in] = *add_u;
          const Op add_op = m.op(add_oi);
          if (add_op.kind != OpKind::Binary ||
              (BinaryOp)add_op.sub != BinaryOp::Add)
            return false;
          const auto ins_u = single_user_of(fn_info, m.out(add_op, 0));
          if (!ins_u) return false;
          const auto [ins_oi, ins_in] = *ins_u;
          const Op ins_op = m.op(ins_oi);
          if (ins_op.kind != OpKind::Insert || ins_in != 2 ||
              ins_op.n_in != 3 || (ins_op.law & kInsertRun) != 0)
            return false;
          if (m.in(ins_op, 0).v != cv) return false;
          if (m.type(m.in(ins_op, 1)).size() != 1) return false;
          if (!same_index_expr(m, def, m.in(u, 1), m.in(ins_op, 1)))
            return false;
          const ValueId delta = m.in(add_op, 1 - add_in);
          const Type dt = m.type(delta);
          if (dt.size() != 1 || dt.elem != Elem::F64) return false;
          if (is_carrier[delta.v]) return false;
          plan->drop_ops.push_back(uoi.v);
          plan->drop_ops.push_back(add_oi.v);
          if (!has_insert_delta[ins_oi.v]) {
            has_insert_delta[ins_oi.v] = 1;
            plan->op_to_delta.push_back({ins_oi.v, delta});
            ++n_matched_inserts;
          }
        } else if (u.kind == OpKind::Insert && idx == 0) {
          ++n_inserts;
        }
      }
    }
    if (n_inserts == 0 || n_matched_inserts != n_inserts) return false;
  } else {
    plan->kind = SumSlotKind::ScatterOverwrite;
    std::vector<uint8_t> has_insert_delta(m.num_ops(), 0);
    for (uint32_t cv : carrier_list) {
      for (const auto& [uoi, idx] : users[cv]) {
        if (!uoi.valid()) return false;
        const Op u = m.op(uoi);
        if (u.kind != OpKind::Insert || idx != 0) continue;
        if (u.n_in != 3 || (u.law & kInsertRun) != 0) return false;
        if (m.type(m.in(u, 1)).size() != 1) return false;
        const ValueId val = m.in(u, 2);
        const Type vt = m.type(val);
        if (vt.size() != 1 || vt.elem != Elem::F64) return false;
        if (is_carrier[val.v]) return false;
        if (!has_insert_delta[uoi.v]) {
          has_insert_delta[uoi.v] = 1;
          plan->op_to_delta.push_back({uoi.v, val});
        }
      }
    }
  }
  if (plan->op_to_delta.empty()) return false;

  // Linear exclusivity check across all forwarding uses of each carrier.
  auto chain = [&](RegionId r) {
    std::vector<std::pair<uint32_t, int>> out;
    for (int d = 0; d < 256; ++d) {
      const auto [ow_op, ow_arm] = owner_of(r);
      if (!ow_op.valid()) break;
      out.push_back({ow_op.v, ow_arm});
      if (r == body_r) break;
      r = op_reg(ow_op);
      if (!r.valid()) break;
    }
    return out;
  };
  auto is_excl = [&](RegionId r1, RegionId r2) {
    if (r1 == r2) return false;
    const auto c1 = chain(r1), c2 = chain(r2);
    for (const auto& [op1, arm1] : c1)
      for (const auto& [op2, arm2] : c2)
        if (op1 == op2 && arm1 != arm2 && m.op(OpId{op1}).kind == OpKind::If)
          return true;
    return false;
  };
  for (uint32_t cv : carrier_list) {
    std::vector<RegionId> fwd_regs;
    for (const auto& [uoi, idx] : users[cv]) {
      if (!uoi.valid()) continue;
      const Op u = m.op(uoi);
      const bool is_fwd = is_scalar ? (u.kind == OpKind::Binary ||
                                       (u.kind == OpKind::For && idx >= 2) ||
                                       u.kind == OpKind::Yield)
                                    : ((u.kind == OpKind::Insert && idx == 0) ||
                                       (u.kind == OpKind::For && idx >= 2) ||
                                       u.kind == OpKind::Yield);
      if (is_fwd) fwd_regs.push_back(op_reg(uoi));
    }
    for (size_t i = 0; i < fwd_regs.size(); ++i)
      for (size_t j = i + 1; j < fwd_regs.size(); ++j)
        if (!is_excl(fwd_regs[i], fwd_regs[j])) return false;
  }

  // Compute Tier 1 trip-count-independent fast_path_ok.
  if (is_scalar) {
    plan->fast_path_ok = true;
    return true;
  }

  if (plan->drop_for_slots.empty() && pass_detail::fits_i32(lo) &&
      pass_detail::fits_i32(hi) && hi >= lo) {
    const ValueId iv = m.region(body_r).args[0];
    std::vector<uint8_t> is_target_ins(m.num_ops(), 0);
    std::vector<uint8_t> seen_ins(m.num_ops(), 0);
    for (const auto& [ins_oi, dv] : plan->op_to_delta) {
      (void)dv;
      is_target_ins[ins_oi] = 1;
    }
    std::vector<uint8_t> has_w(m.types.size(), 0);
    std::vector<int32_t> min_w(m.types.size(), 0);
    std::vector<int32_t> max_w(m.types.size(), 0);
    const uint32_t entry_cv = m.region(body_r).args[1 + (size_t)slot].v;
    has_w[entry_cv] = 1;
    bool has_common_k = false;
    int64_t common_k = 0;
    bool ok = true;

    auto walk_counts = [&](auto&& self, RegionId r) -> void {
      for (OpId oi : m.region(r).ops) {
        if (!ok) return;
        const Op op = m.op(oi);
        if (op.kind == OpKind::Insert && is_target_ins[oi.v]) {
          const auto off = iv_offset_unwrapped(m, def, iv, m.in(op, 1));
          if (!off || !pass_detail::fits_i32(*off)) {
            ok = false;
            return;
          }
          if (!has_common_k) {
            has_common_k = true;
            common_k = *off;
          } else if (*off != common_k) {
            ok = false;
            return;
          }
          const uint32_t bv = m.in(op, 0).v;
          const uint32_t ov = m.out(op, 0).v;
          if (!has_w[bv]) {
            ok = false;
            return;
          }
          min_w[ov] = std::min<int32_t>(2, min_w[bv] + 1);
          max_w[ov] = std::min<int32_t>(2, max_w[bv] + 1);
          has_w[ov] = 1;
          seen_ins[oi.v] = 1;
        } else if (op.kind == OpKind::If) {
          self(self, op.region_id(0));
          self(self, op.region_id(1));
          if (!ok) return;
          if (const auto* dv = find_drop_mask(plan->drop_if_outs, oi.v)) {
            const auto yt = region_yield_op(m, op.region_id(0), op.n_out);
            const auto ye = region_yield_op(m, op.region_id(1), op.n_out);
            if (!yt || !ye) {
              ok = false;
              return;
            }
            for (int k = 0; k < op.n_out; ++k) {
              if (!(*dv)[(size_t)k]) continue;
              const uint32_t vt = m.in(*yt, k).v;
              const uint32_t ve = m.in(*ye, k).v;
              if (!has_w[vt] || !has_w[ve]) {
                ok = false;
                return;
              }
              const uint32_t ov = m.out(op, k).v;
              min_w[ov] = std::min(min_w[vt], min_w[ve]);
              max_w[ov] = std::max(max_w[vt], max_w[ve]);
              has_w[ov] = 1;
            }
          }
        }
      }
    };
    walk_counts(walk_counts, body_r);
    for (const auto& [ins_oi, dv] : plan->op_to_delta) {
      (void)dv;
      if (!seen_ins[ins_oi]) ok = false;
    }
    const uint32_t top_yv = m.in(*top_yop, slot).v;
    const int64_t len = t.size();
    const int64_t trips = hi - lo + 1;
    if (ok && has_common_k && has_w[top_yv] && lo + common_k >= 0 &&
        hi + common_k < len && max_w[top_yv] <= 1) {
      if (plan->kind == SumSlotKind::ScatterOverwrite &&
          !plan->init_is_pos_zero) {
        plan->fast_path_ok =
            (trips == len && common_k == -lo && min_w[top_yv] == 1);
      } else {
        plan->fast_path_ok = true;
      }
    }
  }
  return true;
}

struct SlotTrack {
  int64_t len = 1;
  bool elem_tracked = false;
  size_t bits_size() const { return elem_tracked ? (size_t)len : 1; }
};

struct OverlayRef {
  int slot = -1;
  std::vector<uint8_t> written;
  int64_t bytes() const {
    return (int64_t)sizeof(*this) + (int64_t)written.size();
  }
};

struct LocalMaskRef {
  int copy_slot = -1;
  std::vector<uint8_t> is_nan;
  std::vector<uint8_t> copied;
  int64_t bytes() const {
    return (int64_t)sizeof(*this) + (int64_t)is_nan.size() +
           (int64_t)copied.size();
  }
};

// Lightweight 8-byte symbolic tag per ValueId. Concrete doubles live directly
// in FoldEvaluator's pre-allocated flat frame buffer (zero per-op allocation).
struct SymTag {
  enum Kind : uint8_t {
    Unknown = 0,
    KnownData = 1,
    Overlay = 2,
    LocalMask = 3
  };
  Kind kind = Unknown;
  int32_t id = -1;  // overlay_id or mask_id when Overlay/LocalMask
};

template <typename T, SymTag::Kind TagKind>
struct SymPool {
  std::vector<T> items;
  int64_t bytes = 0;

  size_t size() const { return items.size(); }
  void clear() {
    items.clear();
    bytes = 0;
  }
  T& operator[](size_t i) { return items[i]; }
  const T& operator[](size_t i) const { return items[i]; }

  int push(T item, int64_t avail_bytes) {
    const int64_t add = item.bytes();
    if (add > avail_bytes) return -1;
    bytes += add;
    items.push_back(std::move(item));
    return (int)items.size() - 1;
  }

  void compact(size_t mark, std::initializer_list<std::vector<SymTag>*> live) {
    if (items.size() <= mark) return;
    int64_t old_bytes = 0, kept_bytes = 0;
    for (size_t i = mark; i < items.size(); ++i) old_bytes += items[i].bytes();
    std::vector<T> kept;
    std::vector<int> remap(items.size() - mark, -1);
    for (auto* vec : live) {
      if (!vec) continue;
      for (SymTag& st : *vec) {
        if (st.kind != TagKind || (size_t)st.id < mark) continue;
        int& slot = remap[(size_t)st.id - mark];
        if (slot < 0) {
          slot = (int)(mark + kept.size());
          kept.push_back(std::move(items[(size_t)st.id]));
        }
        st.id = slot;
      }
    }
    for (const T& item : kept) kept_bytes += item.bytes();
    bytes = std::max<int64_t>(0, bytes - (old_bytes - kept_bytes));
    items.resize(mark);
    for (auto& item : kept) items.push_back(std::move(item));
  }
};

// Abstract reset-independence tracer backed by pass_detail::FoldEvaluator.
struct SegTracer {
  Module& m;
  const StageMap& stage;
  const std::vector<OpId>& def;
  const std::vector<SlotTrack>& tracks;
  const std::vector<uint8_t>& is_sum_slot;
  const std::vector<uint8_t>& is_scatter_slot;
  FoldEvaluator& ev;
  int K = 0;

  SymPool<OverlayRef, SymTag::Overlay> overlays;
  SymPool<LocalMaskRef, SymTag::LocalMask> local_masks;
  std::vector<SymTag> cur_sym;
  std::vector<uint8_t> cur_present;
  std::vector<uint32_t> cur_dirty;
  // Per-iteration bitsets.
  BitTable rbw;
  BitTable write;
  BitTable killed;
  BitVec nan_guard_slots;
  std::vector<uint32_t> spec_nan_guard_ifs;
  std::vector<std::pair<uint32_t, int>> spec_nan_guard_src_slot;
  bool has_effect = false;
  bool ok = true;
  std::string reason;

  bool in_nan_guard_ = false;
  const std::vector<OpId>* cur_region_ops_ = nullptr;
  size_t cur_op_pos_ = 0;
  ValueId approved_nan_bool_{};
  int64_t trace_ops_ = 0;
  int64_t max_trace_ops_ = kSegMaxTraceOps;
  bool track_scatter_indices_ = false;
  std::vector<uint8_t> scatter_has_last_idx_;
  std::vector<int64_t> scatter_last_idx_;
  std::vector<int64_t> scatter_must_count_;

  void ensure_sym_capacity() {
    const size_t nv = m.types.size();
    if (cur_sym.size() < nv) {
      cur_sym.resize(nv);
      cur_present.resize(nv, 0);
    }
  }

  void set_sym(uint32_t v, SymTag st) {
    if (v >= cur_sym.size()) ensure_sym_capacity();
    if (!cur_present[v]) {
      cur_present[v] = 1;
      cur_dirty.push_back(v);
    }
    cur_sym[v] = st;
  }

  void set_data(ValueId v, const double* data) {
    if (!ev.has_value(v)) {
      set_sym(v.v, SymTag{});
      return;
    }
    ev.set(v, data);
    set_sym(v.v, {SymTag::KnownData, -1});
  }

  void clear_sym() { rollback_to(0); }

  void rollback_to(size_t mark) {
    while (cur_dirty.size() > mark) {
      const uint32_t v = cur_dirty.back();
      cur_dirty.pop_back();
      cur_present[v] = 0;
      cur_sym[v] = SymTag{};
    }
  }

  SymTag lookup_sym(ValueId v) {
    if (v.v < cur_present.size() && cur_present[v.v]) return cur_sym[v.v];
    if (v.v < def.size() && def[v.v].valid()) {
      const Op dop = m.op(def[v.v]);
      if (is_const_or_arg(dop.kind)) {
        if (size_fits(m, v, kSegMaxDataElems) && ev.has_value(v))
          return {SymTag::KnownData, -1};
      }
    }
    return SymTag{};
  }

  const double* lookup_data(ValueId v) {
    const SymTag st = lookup_sym(v);
    if (st.kind != SymTag::KnownData || !ev.has_value(v)) return nullptr;
    return ev.value(v);
  }

  int64_t pool_avail() const {
    return kSegMaxOverlayBytes - (overlays.bytes + local_masks.bytes);
  }

  int new_overlay(int slot, std::vector<uint8_t> w) {
    const int id = overlays.push({slot, std::move(w)}, pool_avail());
    if (id < 0) fail("staging overlay mask memory budget exceeded");
    return id;
  }

  int new_local_mask(int copy_slot, std::vector<uint8_t> is_nan,
                     std::vector<uint8_t> copied) {
    const int id = local_masks.push(
        {copy_slot, std::move(is_nan), std::move(copied)}, pool_avail());
    if (id < 0) fail("staging overlay mask memory budget exceeded");
    return id;
  }

  void compact_symvals_to(size_t ov_mark, size_t lm_mark,
                          std::initializer_list<std::vector<SymTag>*> live) {
    overlays.compact(ov_mark, live);
    local_masks.compact(lm_mark, live);
  }

  void rollback_and_compact(size_t mark, size_t ov_mark, size_t lm_mark,
                            std::initializer_list<std::vector<SymTag>*> live) {
    rollback_to(mark);
    compact_symvals_to(ov_mark, lm_mark, live);
  }

  static bool is_all_nan(const double* d, int64_t len) {
    if (len <= 0) return false;
    for (int64_t i = 0; i < len; ++i)
      if (!std::isnan(d[i])) return false;
    return true;
  }

  void fail(const std::string& why) {
    if (ok) {
      ok = false;
      reason = why;
    }
  }

  void mark_nan_guard(int slot) {
    if ((size_t)slot < nan_guard_slots.size())
      nan_guard_slots[(size_t)slot] = 1;
  }

  bool ignored_slot(int slot) const {
    return slot < 0 || slot >= K || is_sum_slot[(size_t)slot];
  }

  void mark_slot_elem(BitTable& bits, int slot, int64_t flat,
                      const BitVec* mask) {
    if (ignored_slot(slot)) return;
    if (mask && in_nan_guard_) return mark_nan_guard(slot);
    const SlotTrack& tr = tracks[(size_t)slot];
    const size_t idx = tr.elem_tracked ? (size_t)flat : 0;
    if (tr.elem_tracked && (flat < 0 || flat >= tr.len)) return;
    if (!mask || !(*mask)[idx]) bits[(size_t)slot][idx] = 1;
  }

  void mark_rbw_elem(int slot, int64_t flat, const std::vector<uint8_t>& W) {
    mark_slot_elem(rbw, slot, flat, &W);
  }

  void mark_rbw_all(int slot, const std::vector<uint8_t>& W) {
    if (ignored_slot(slot)) return;
    if (in_nan_guard_) return mark_nan_guard(slot);
    const size_t n = tracks[(size_t)slot].bits_size();
    for (size_t e = 0; e < n; ++e)
      if (!W[e]) rbw[(size_t)slot][e] = 1;
  }

  void mark_write_elem(int slot, int64_t flat) {
    mark_slot_elem(write, slot, flat, nullptr);
  }

  void mark_write_all(int slot) {
    if (ignored_slot(slot)) return;
    std::fill(write[(size_t)slot].begin(), write[(size_t)slot].end(), 1);
  }

  void read_whole(ValueId v) { consume_overlay(lookup_sym(v)); }
  void read_inputs(const Op& op, int start = 0, int end = -1) {
    const int stop = end < 0 ? op.n_in : end;
    for (int k = start; k < stop; ++k) read_whole(m.in(op, k));
  }
  void clear_outs(const Op& op) {
    for (int k = 0; k < op.n_out; ++k) set_sym(m.out(op, k).v, SymTag{});
  }
  size_t slot_bits(int slot) const { return tracks[(size_t)slot].bits_size(); }
  bool set_overlay(ValueId dst, int slot, BitVec w) {
    const int oid = new_overlay(slot, std::move(w));
    if (oid < 0) return false;
    set_sym(dst.v, {SymTag::Overlay, oid});
    return true;
  }
  bool set_empty_overlay(ValueId dst, int slot) {
    return set_overlay(dst, slot, BitVec(slot_bits(slot), 0));
  }
  bool set_local_mask(ValueId out, int copy_slot, BitVec nan_m, BitVec copy_m) {
    const int mid =
        new_local_mask(copy_slot, std::move(nan_m), std::move(copy_m));
    if (mid < 0) return false;
    set_sym(out.v, {SymTag::LocalMask, mid});
    return true;
  }

  template <typename OnElem, typename OnAll>
  void visit_indexed(const Op& op, ValueId base, int n_idx, bool is_run,
                     int64_t run_len, int slot, OnElem&& on_elem,
                     OnAll&& on_all) {
    const SlotTrack& tr = tracks[(size_t)slot];
    if (!tr.elem_tracked) return on_all();
    if (is_run) {
      const double* iv = lookup_data(m.in(op, 1));
      int64_t start = 0;
      if (iv && m.type(m.in(op, 1)).size() == 1 && as_int(iv[0], &start) &&
          run_len >= 0 && start >= 0 && start + run_len <= tr.len) {
        for (int64_t e = start; e < start + run_len; ++e) on_elem(e);
        return;
      }
      return on_all();
    }
    if (n_idx == 1 && m.type(m.in(op, 1)).rank >= 1) {
      const double* iv = lookup_data(m.in(op, 1));
      if (!iv) return on_all();
      const int64_t iv_len = m.type(m.in(op, 1)).size();
      for (int64_t j = 0; j < iv_len; ++j) {
        int64_t at = 0;
        if (as_int(iv[j], &at) && at >= 0 && at < tr.len) on_elem(at);
      }
      return;
    }
    int64_t flat = 0;
    if (eval_flat_idx(op, 1, n_idx, m.type(base), &flat))
      on_elem(flat);
    else
      on_all();
  }

  void mark_local_mask_copied_rbw(const LocalMaskRef& lm,
                                  int64_t single_flat = -1) {
    if (lm.copy_slot < 0) return;
    const std::vector<uint8_t> zero_w(tracks[(size_t)lm.copy_slot].bits_size(),
                                      0);
    if (single_flat >= 0) {
      if (lm.copied[(size_t)single_flat])
        mark_rbw_elem(lm.copy_slot, single_flat, zero_w);
      return;
    }
    for (size_t e = 0; e < lm.copied.size(); ++e)
      if (lm.copied[e]) mark_rbw_elem(lm.copy_slot, (int64_t)e, zero_w);
  }

  bool eval_flat_idx(const Op& op, int first, int count, const Type& t,
                     int64_t* out_idx) {
    return eval_flat_index(
        m, op, first, count, t, [&](ValueId v) { return lookup_data(v); },
        out_idx);
  }

  bool is_self_ne(const Op& op) const {
    return op.kind == OpKind::Cmp && (CmpOp)op.sub == CmpOp::Ne &&
           op.n_in == 2 && m.in(op, 0) == m.in(op, 1);
  }

  bool match_ne_zero(const Op& op, ValueId v, ValueId* other) const {
    if (op.kind != OpKind::Cmp || (CmpOp)op.sub != CmpOp::Ne || op.n_in != 2)
      return false;
    int64_t z = 1;
    for (int i = 0; i < 2; ++i) {
      if ((!v.valid() || m.in(op, i) == v) &&
          const_int_value(m, def, m.in(op, 1 - i), &z) && z == 0) {
        if (other) *other = v.valid() ? m.out(op, 0) : m.in(op, i);
        return true;
      }
    }
    return false;
  }

  void assign_sym_from(ValueId dst, ValueId src, SymTag sv,
                       bool use_ev_set = false) {
    if (sv.kind != SymTag::KnownData) return set_sym(dst.v, sv);
    if (!ev.has_value(src)) return set_sym(dst.v, SymTag{});
    if (use_ev_set) {
      if (!ev.has_value(dst)) return set_sym(dst.v, SymTag{});
      ev.set(dst, ev.value(src));
      set_sym(dst.v, sv);
    } else {
      set_data(dst, ev.value(src));
    }
  }

  void consume_overlay(SymTag st) {
    if (st.kind == SymTag::Overlay) {
      const OverlayRef& ov = overlays[(size_t)st.id];
      mark_rbw_all(ov.slot, ov.written);
    } else if (st.kind == SymTag::LocalMask) {
      mark_local_mask_copied_rbw(local_masks[(size_t)st.id]);
    }
  }

  bool all_inputs_data(const Op& op) {
    for (int k = 0; k < op.n_in; ++k) {
      if (lookup_sym(m.in(op, k)).kind != SymTag::KnownData) return false;
    }
    return true;
  }

  bool try_fold_pure(OpId oi, const Op& op) {
    if (!is_fold_pure_op(op) || !all_inputs_data(op)) return false;
    if (op.n_out > 0 && !size_fits(m, m.out(op, 0), kSegMaxDataElems))
      return false;
    for (int k = 0; k < op.n_in; ++k) {
      if (!ev.has_value(m.in(op, k))) return false;
    }
    for (int k = 0; k < op.n_out; ++k) {
      if (!ev.has_value(m.out(op, k))) return false;
    }
    if (is_const_or_arg(op.kind)) {
      if (op.n_out > 0) set_sym(m.out(op, 0).v, {SymTag::KnownData, -1});
      return true;
    }
    if (!ev.run_one(oi)) return false;
    for (int k = 0; k < op.n_out; ++k)
      set_sym(m.out(op, k).v, {SymTag::KnownData, -1});
    return true;
  }

  OpId find_extract_def(ValueId v) const {
    for (int g = 0; g < 4 && v.valid() && v.v < def.size() && def[v.v].valid();
         ++g) {
      const OpId id = def[v.v];
      const Op op = m.op(id);
      if (op.kind == OpKind::Copy && op.n_in == 1) {
        v = m.in(op, 0);
        continue;
      }
      if (op.kind == OpKind::Extract && op.n_in >= 2) return id;
      break;
    }
    return OpId{};
  }

  int overlay_slot_of(ValueId v) {
    const SymTag st = lookup_sym(v);
    if (st.kind != SymTag::Overlay) return -1;
    return overlays[(size_t)st.id].slot;
  }

  int non_scatter_src_slot(ValueId src_arr, ValueId dst_arr) {
    if (dst_arr.valid() && src_arr == dst_arr) return -1;
    const int src_slot = overlay_slot_of(src_arr);
    if (src_slot < 0 || is_sum_slot[(size_t)src_slot]) return -1;
    if (dst_arr.valid() && overlay_slot_of(dst_arr) == src_slot) return -1;
    return src_slot;
  }

  std::optional<Op> single_yield_else(const Op& op) const {
    if (op.n_out != 1 || op.n_regions != 2) return std::nullopt;
    if (m.region(op, 1).ops.size() != 1) return std::nullopt;
    return region_yield_op(m, op.region_id(1), 1);
  }

  bool match_direct_hole_fill_copy(const Op& op, ValueId dst_arr,
                                   OpId dst_ext_id, int* out_src_slot,
                                   ValueId* out_src_ext_val) {
    const auto ey = single_yield_else(op);
    if (!ey) return false;
    if (!dst_arr.valid()) dst_arr = m.in(*ey, 0);
    if (m.in(*ey, 0) != dst_arr) return false;
    const Region& then_r = m.region(op, 0);
    if (then_r.ops.size() < 2 || then_r.ops.size() > 3) return false;
    const auto ty = region_yield_op(m, op.region_id(0), 1);
    if (!ty) return false;
    const Op ins_op = m.op(then_r.ops[then_r.ops.size() - 2]);
    if (ins_op.kind != OpKind::Insert || (ins_op.law & kInsertRun) != 0 ||
        ins_op.n_in < 3 || m.out(ins_op, 0) != m.in(*ty, 0) ||
        m.in(ins_op, 0) != dst_arr)
      return false;
    if (dst_ext_id.valid()) {
      const Op dst_ext = m.op(dst_ext_id);
      if (ins_op.n_in - 2 != dst_ext.n_in - 1) return false;
      for (int j = 0; j < dst_ext.n_in - 1; ++j)
        if (!same_index_expr(m, def, m.in(ins_op, 1 + j), m.in(dst_ext, 1 + j)))
          return false;
    }
    const ValueId src_val = m.in(ins_op, ins_op.n_in - 1);
    const OpId src_ext_id = find_extract_def(src_val);
    if (!src_ext_id.valid() ||
        (then_r.ops.size() == 3 && then_r.ops[0] != src_ext_id))
      return false;
    const int src_slot =
        non_scatter_src_slot(m.in(m.op(src_ext_id), 0), dst_arr);
    if (src_slot < 0) return false;
    *out_src_slot = src_slot;
    if (out_src_ext_val) *out_src_ext_val = src_val;
    return true;
  }

  bool match_short_circuit_nan_hole_fill(const Op& op, ValueId dst_arr,
                                         OpId dst_ext_id, int* out_src_slot,
                                         ValueId* out_cond_v) {
    const auto ey = single_yield_else(op);
    if (!ey) return false;
    const Type ot = m.type(m.out(op, 0));
    int64_t ev_i = 1;
    if (ot.rank != 0 || ot.size() != 1 ||
        !const_int_value(m, def, m.in(*ey, 0), &ev_i) || ev_i != 0)
      return false;
    const Region& then_r = m.region(op, 0);
    if (then_r.ops.size() < 4 || then_r.ops.size() > 6) return false;
    const auto ty = region_yield_op(m, op.region_id(0), 1);
    if (!ty) return false;
    size_t idx = 0;
    const Op ext_op = m.op(then_r.ops[idx++]);
    if (ext_op.kind != OpKind::Extract || ext_op.n_in < 2) return false;
    const int src_slot = non_scatter_src_slot(m.in(ext_op, 0), dst_arr);
    if (src_slot < 0) return false;
    const Op cmp_op = m.op(then_r.ops[idx++]);
    const Op not_op = m.op(then_r.ops[idx++]);
    if (!is_self_ne(cmp_op) || m.in(cmp_op, 0) != m.out(ext_op, 0) ||
        not_op.kind != OpKind::Unary || (UnaryOp)not_op.sub != UnaryOp::Not ||
        not_op.n_in != 1 || m.in(not_op, 0) != m.out(cmp_op, 0))
      return false;
    ValueId cur_v = m.out(not_op, 0);
    if (idx + 1 < then_r.ops.size()) {
      const Op cast_op = m.op(then_r.ops[idx++]);
      if (cast_op.kind != OpKind::Cast || cast_op.n_in != 1 ||
          m.in(cast_op, 0) != cur_v)
        return false;
      cur_v = m.out(cast_op, 0);
    }
    if (idx + 1 != then_r.ops.size() || m.in(*ty, 0) != cur_v ||
        !cur_region_ops_)
      return false;

    ValueId cond_v = m.out(op, 0);
    bool matched_consumer = false;
    for (size_t p = cur_op_pos_ + 1; p < cur_region_ops_->size(); ++p) {
      const Op next_op = m.op((*cur_region_ops_)[p]);
      if (next_op.kind == OpKind::If && next_op.n_in == 1 &&
          m.in(next_op, 0) == cond_v) {
        int cslot = -1;
        if (!match_direct_hole_fill_copy(next_op, dst_arr, dst_ext_id, &cslot,
                                         nullptr) ||
            cslot != src_slot)
          return false;
        matched_consumer = true;
        break;
      }
      if (next_op.kind == OpKind::Cmp && next_op.n_in == 2 &&
          (CmpOp)next_op.sub == CmpOp::Ne) {
        if (match_ne_zero(next_op, cond_v, &cond_v)) continue;
        return false;
      }
      if ((next_op.kind == OpKind::Extract && next_op.n_in >= 2) ||
          next_op.kind == OpKind::Copy || next_op.kind == OpKind::CheckIndex)
        continue;
      return false;
    }
    if (!matched_consumer) return false;
    *out_src_slot = src_slot;
    *out_cond_v = cond_v;
    return true;
  }

  OpId trace_region(RegionId r) {
    const std::vector<OpId>* prev_ops = cur_region_ops_;
    const size_t prev_pos = cur_op_pos_;
    const auto& ops = m.region(r).ops;
    cur_region_ops_ = &ops;
    OpId yield_id{};
    for (size_t pos = 0; pos < ops.size(); ++pos) {
      cur_op_pos_ = pos;
      if (!ok) break;
      const OpId oi = ops[pos];
      const Op op = m.op(oi);
      if (op.kind == OpKind::Yield) {
        yield_id = oi;
        break;
      }
      if (++trace_ops_ > max_trace_ops_) {
        fail("staging trace op budget exceeded");
        break;
      }
      trace_op(oi, op);
    }
    cur_region_ops_ = prev_ops;
    cur_op_pos_ = prev_pos;
    return yield_id;
  }

  void trace_custom_vjp(const Op& op) {
    // Allow only pure, exception-free pullbacks capturing no carried Overlay.
    if (op.n_regions != 1) return fail("malformed CustomVjp");
    std::vector<ValueId> pb_outer;
    collect_outer_uses(m, op.region_id(0), &pb_outer);
    for (ValueId ov : pb_outer)
      if (lookup_sym(ov).kind == SymTag::Overlay)
        return fail("CustomVjp pullback captures carried state or may throw");
    static constexpr OpKind kBad[] = {OpKind::Reject,     OpKind::FatalError,
                                      OpKind::Print,      OpKind::Rng,
                                      OpKind::TargetAdd,  OpKind::CheckIndex,
                                      OpKind::CallKernel, OpKind::CustomVjp};
    bool bad = false;
    pass_detail::walk_region(m, op.region_id(0), [&](OpId poi, RegionId) {
      if (bad) return;
      const Op pop = m.op(poi);
      if (in_table(kBad, pop.kind) || (pop.flags & (kMayThrow | kEffect)))
        bad = true;
    });
    if (bad)
      return fail("CustomVjp pullback captures carried state or may throw");
    read_inputs(op);
    clear_outs(op);
  }

  void trace_select(const Op& op) {
    const ValueId out = m.out(op, 0);
    const double* cond = lookup_data(m.in(op, 0));
    if (!cond) {
      read_inputs(op, 0, 3);
      return set_sym(out.v, SymTag{});
    }
    const ValueId chosen = m.in(op, cond[0] != 0.0 ? 1 : 2);
    const SymTag cv = lookup_sym(chosen);
    const int64_t chosen_sz = m.type(chosen).size();
    const int64_t out_sz = m.type(out).size();
    if (chosen_sz == out_sz) {
      if (cv.kind == SymTag::KnownData &&
          !(out_sz >= 0 && out_sz <= kSegMaxDataElems))
        return set_sym(out.v, SymTag{});
      return assign_sym_from(out, chosen, cv, /*use_ev_set=*/true);
    }
    if (cv.kind == SymTag::KnownData && chosen_sz == 1 &&
        size_fits(m, out, kSegMaxDataElems) && ev.has_value(chosen)) {
      const DataVec filled((size_t)out_sz, ev.value(chosen)[0]);
      return set_data(out, filled.data());
    }
    // Shape mismatch (e.g. scalar broadcast to vector): consume any
    // scalar Overlay dependency rather than mis-mapping element indices.
    consume_overlay(cv);
    set_sym(out.v, SymTag{});
  }

  void read_overlay_elem_or_all(ValueId base, const Op& op, int n_idx,
                                bool is_run, int64_t run_len) {
    const SymTag bsv = lookup_sym(base);
    if (bsv.kind != SymTag::Overlay) return;
    const OverlayRef& ov = overlays[(size_t)bsv.id];
    visit_indexed(
        op, base, n_idx, is_run, run_len, ov.slot,
        [&](int64_t e) { mark_rbw_elem(ov.slot, e, ov.written); },
        [&]() { mark_rbw_all(ov.slot, ov.written); });
  }

  void trace_extract(OpId oi, const Op& op) {
    if (try_fold_pure(oi, op)) return;
    const ValueId base = m.in(op, 0);
    read_inputs(op, 1);
    const SymTag bsv = lookup_sym(base);
    if (bsv.kind == SymTag::LocalMask) {
      const LocalMaskRef& lm = local_masks[(size_t)bsv.id];
      int64_t flat = 0;
      if (eval_flat_idx(op, 1, op.n_in - 1, m.type(base), &flat) && flat >= 0 &&
          (size_t)flat < lm.is_nan.size()) {
        if (lm.is_nan[(size_t)flat]) {
          const double qnan = std::numeric_limits<double>::quiet_NaN();
          return set_data(m.out(op, 0), &qnan);
        }
        mark_local_mask_copied_rbw(lm, flat);
      } else {
        mark_local_mask_copied_rbw(lm);
      }
    } else if (bsv.kind == SymTag::Overlay) {
      read_overlay_elem_or_all(base, op, op.n_in - 1, false, 0);
    }
    set_sym(m.out(op, 0).v, SymTag{});
  }

  void trace_gather(OpId oi, const Op& op) {
    if (try_fold_pure(oi, op)) return;
    read_whole(m.in(op, 1));
    read_overlay_elem_or_all(m.in(op, 0), op, 1, (op.law & kGatherRun) != 0,
                             m.type(m.out(op, 0)).size());
    set_sym(m.out(op, 0).v, SymTag{});
  }

  void trace_insert(OpId oi, const Op& op) {
    if (try_fold_pure(oi, op)) return;
    const ValueId base = m.in(op, 0), val = m.in(op, op.n_in - 1);
    const ValueId out = m.out(op, 0);
    const int n_idx = op.n_in - 2;
    read_inputs(op, 1);
    const bool scalar_idx = (op.law & kInsertRun) == 0 &&
                            !(n_idx == 1 && m.type(m.in(op, 1)).rank >= 1);
    const SymTag bsv = lookup_sym(base);
    if (bsv.kind == SymTag::KnownData && scalar_idx && ev.has_value(base) &&
        is_all_nan(ev.value(base), m.type(base).size()) &&
        m.type(base).size() >= 1 && m.type(base).size() <= kSegMaxElemTrack) {
      const int64_t len = m.type(base).size();
      int64_t flat = 0;
      BitVec nan_m((size_t)len, 1);
      if (eval_flat_idx(op, 1, n_idx, m.type(base), &flat) && flat >= 0 &&
          flat < len)
        nan_m[(size_t)flat] = 0;
      else
        std::fill(nan_m.begin(), nan_m.end(), 0);
      set_local_mask(out, -1, std::move(nan_m), BitVec((size_t)len, 0));
      return;
    }
    if (bsv.kind == SymTag::LocalMask) {
      const LocalMaskRef prev = local_masks[(size_t)bsv.id];
      int64_t flat = 0;
      if (scalar_idx && eval_flat_idx(op, 1, n_idx, m.type(base), &flat) &&
          flat >= 0 && (size_t)flat < prev.is_nan.size()) {
        BitVec nan_m = prev.is_nan, copy_m = prev.copied;
        const double* vd = lookup_data(val);
        nan_m[(size_t)flat] =
            (vd && m.type(val).size() == 1 && std::isnan(vd[0])) ? 1 : 0;
        copy_m[(size_t)flat] = 0;
        set_local_mask(out, prev.copy_slot, std::move(nan_m),
                       std::move(copy_m));
        return;
      }
      consume_overlay(bsv);
      return set_sym(out.v, SymTag{});
    }
    if (bsv.kind != SymTag::Overlay) return set_sym(out.v, SymTag{});
    const OverlayRef ov = overlays[(size_t)bsv.id];
    const size_t sslot = (size_t)ov.slot;
    if (is_sum_slot[sslot]) {
      if (is_scatter_slot[sslot] && track_scatter_indices_) {
        const double* iv = lookup_data(m.in(op, 1));
        int64_t idx_val = -1;
        if (!iv || m.type(m.in(op, 1)).size() != 1 ||
            !as_int(iv[0], &idx_val) || idx_val < 0 ||
            idx_val >= tracks[sslot].len)
          return fail("sum-slot scatter index is not provably in-bounds");
        if (scatter_has_last_idx_.size() != (size_t)K) {
          scatter_has_last_idx_.assign((size_t)K, 0);
          scatter_last_idx_.assign((size_t)K, -1);
          scatter_must_count_.assign((size_t)K, 0);
        }
        if (scatter_has_last_idx_[sslot] && idx_val <= scatter_last_idx_[sslot])
          return fail("sum-slot scatter indices must be strictly increasing");
        scatter_has_last_idx_[sslot] = 1;
        scatter_last_idx_[sslot] = idx_val;
        ++scatter_must_count_[sslot];
      }
      return set_sym(out.v, bsv);
    }
    BitVec nw = ov.written;
    const SlotTrack& tr = tracks[sslot];
    visit_indexed(
        op, base, n_idx, (op.law & kInsertRun) != 0, m.type(val).size(),
        ov.slot,
        [&](int64_t e) {
          mark_write_elem(ov.slot, e);
          if (e >= 0 && e < tr.len) nw[(size_t)e] = 1;
        },
        [&]() { mark_write_all(ov.slot); });
    set_overlay(out, ov.slot, std::move(nw));
  }

  void trace_yield_to_out(const Op& op, int region_idx) {
    const OpId yid = trace_region(op.region_id(region_idx));
    if (!ok || !yid.valid()) return;
    const ValueId ysrc = m.in(m.op(yid), 0);
    assign_sym_from(m.out(op, 0), ysrc, lookup_sym(ysrc));
  }

  void capture_carry(const Op& op, int in_off, int n_carry,
                     std::vector<SymTag>& carry,
                     std::vector<DataVec>& carry_data) {
    for (int k = 0; k < n_carry; ++k) {
      const ValueId src = m.in(op, in_off + k);
      carry[(size_t)k] = lookup_sym(src);
      if (carry[(size_t)k].kind == SymTag::KnownData) {
        const double* p = ev.value(src);
        carry_data[(size_t)k].assign(p, p + m.type(src).size());
      }
    }
  }

  template <typename GetDst>
  void apply_carry(int n_carry, const std::vector<SymTag>& carry,
                   const std::vector<DataVec>& carry_data, GetDst&& get_dst) {
    for (int k = 0; k < n_carry; ++k) {
      const ValueId dst = get_dst(k);
      if (carry[(size_t)k].kind == SymTag::KnownData)
        set_data(dst, carry_data[(size_t)k].data());
      else
        set_sym(dst.v, carry[(size_t)k]);
    }
  }

  bool try_trace_nan_hole_fill(OpId oi, const Op& op) {
    // Minimal IEEE-754 element hole-fill guard for mcalc/state updates:
    // `if (isnan(dst[idx]) [&& !isnan(src[sidx])]) dst[idx] = src[sidx];`
    if (!(op.n_in == 1 && op.n_out == 1)) return false;
    const ValueId cv = m.in(op, 0);
    if (approved_nan_bool_.valid() && cv == approved_nan_bool_) {
      approved_nan_bool_ = ValueId{};
      trace_yield_to_out(op, 1);
      return true;
    }
    ValueId raw_cv = cv;
    for (int g = 0; g < 3 && raw_cv.valid() && raw_cv.v < def.size() &&
                    def[raw_cv.v].valid();
         ++g) {
      const Op o = m.op(def[raw_cv.v]);
      if (o.kind == OpKind::If && o.n_in == 1 && o.n_out == 1 &&
          o.n_regions == 2) {
        const double* cd = lookup_data(m.in(o, 0));
        if (cd && cd[0] != 0.0) {
          if (const auto r0y = region_yield_op(m, o.region_id(0), 1)) {
            raw_cv = m.in(*r0y, 0);
            continue;
          }
        }
      }
      if (o.kind == OpKind::Cast && o.n_in == 1) {
        raw_cv = m.in(o, 0);
        continue;
      }
      if (match_ne_zero(o, ValueId{}, &raw_cv)) continue;
      break;
    }
    const OpId cd = raw_cv.v < def.size() ? def[raw_cv.v] : OpId{};
    if (!cd.valid()) return false;
    const Op cop = m.op(cd);
    // Proven static hole-fill on a LocalMask element known to be NaN.
    if (cop.kind == OpKind::Unary && (UnaryOp)cop.sub == UnaryOp::Not &&
        cop.n_in == 1) {
      const ValueId nc_v = m.in(cop, 0);
      const OpId ncd = nc_v.v < def.size() ? def[nc_v.v] : OpId{};
      const OpId cext_id = (ncd.valid() && is_self_ne(m.op(ncd)))
                               ? find_extract_def(m.in(m.op(ncd), 0))
                               : OpId{};
      int src_slot = -1;
      ValueId src_ext_val{};
      if (cext_id.valid() &&
          match_direct_hole_fill_copy(op, ValueId{}, OpId{}, &src_slot,
                                      &src_ext_val)) {
        const ValueId dst_arr = m.in(m.op(m.region(op, 1).ops[0]), 0);
        const SymTag dsv = lookup_sym(dst_arr);
        const OpId src_ext_id = find_extract_def(src_ext_val);
        if (dsv.kind == SymTag::LocalMask && src_ext_id.valid()) {
          const LocalMaskRef lm = local_masks[(size_t)dsv.id];
          const Op src_ext = m.op(src_ext_id), cext = m.op(cext_id);
          const auto& tr_ops = m.region(op, 0).ops;
          const Op& ins = m.op(tr_ops[tr_ops.size() - 2]);
          int64_t flat = -1, sflat = -2, gflat = -3;
          const ValueId src_arr = m.in(src_ext, 0);
          const bool ok_idx =
              eval_flat_idx(ins, 1, ins.n_in - 2, m.type(dst_arr), &flat) &&
              eval_flat_idx(src_ext, 1, src_ext.n_in - 1, m.type(src_arr),
                            &sflat) &&
              eval_flat_idx(cext, 1, cext.n_in - 1, m.type(m.in(cext, 0)),
                            &gflat) &&
              m.in(cext, 0) == src_arr && flat == sflat && gflat == sflat &&
              flat >= 0 && (size_t)flat < lm.is_nan.size() &&
              lm.is_nan[(size_t)flat] == 1 &&
              (lm.copy_slot == -1 || lm.copy_slot == src_slot);
          if (ok_idx) {
            const SymTag src_arr_sv = lookup_sym(src_arr);
            bool unmodified = false;
            if (src_arr_sv.kind == SymTag::Overlay) {
              const OverlayRef& ov = overlays[(size_t)src_arr_sv.id];
              mark_rbw_elem(src_slot, flat, ov.written);
              const size_t widx =
                  tracks[(size_t)src_slot].elem_tracked ? (size_t)flat : 0;
              unmodified = widx < ov.written.size() && !ov.written[widx];
            }
            mark_nan_guard(src_slot);
            BitVec nan_m = lm.is_nan, copy_m = lm.copied;
            nan_m[(size_t)flat] = 0;
            copy_m[(size_t)flat] = unmodified ? 1 : 0;
            set_local_mask(m.out(op, 0), unmodified ? src_slot : lm.copy_slot,
                           std::move(nan_m), std::move(copy_m));
            return true;
          }
        }
      }
    }
    if (is_self_ne(cop)) {
      const OpId dst_ext_id = find_extract_def(m.in(cop, 0));
      const ValueId dst_arr =
          dst_ext_id.valid() ? m.in(m.op(dst_ext_id), 0) : ValueId{};
      int src_slot = -1;
      ValueId cond_v{};
      const bool short_c = match_short_circuit_nan_hole_fill(
          op, dst_arr, dst_ext_id, &src_slot, &cond_v);
      if (!short_c && !match_direct_hole_fill_copy(op, dst_arr, dst_ext_id,
                                                   &src_slot, nullptr))
        return false;
      mark_nan_guard(src_slot);
      upsert_spec_nan_guard(&spec_nan_guard_ifs, spec_nan_guard_src_slot, oi.v,
                            src_slot);
      if (short_c) {
        approved_nan_bool_ = cond_v;
        set_sym(m.out(op, 0).v, SymTag{});
      } else {
        trace_yield_to_out(op, 1);
      }
      return true;
    }
    return false;
  }

  void trace_if(OpId oi, const Op& op) {
    const double* cond = lookup_data(m.in(op, 0));
    if (cond) {
      const int arm = (cond[0] != 0.0) ? 0 : 1;
      const OpId yid = trace_region(op.region_id(arm));
      if (!ok || !yid.valid()) return;
      const Op yop = m.op(yid);
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId ysrc = m.in(yop, k);
        assign_sym_from(m.out(op, k), ysrc, lookup_sym(ysrc),
                        /*use_ev_set=*/true);
      }
      return;
    }
    if (try_trace_nan_hole_fill(oi, op)) return;
    // Unknown condition: trace both arms conservatively with rollback.
    read_whole(m.in(op, 0));
    const SavedMarks mk = save_marks();
    BitVec entry_scat_has, then_scat_has;
    std::vector<int64_t> entry_scat_last, then_scat_last;
    std::vector<int64_t> entry_scat_count, then_scat_count;
    if (track_scatter_indices_) {
      entry_scat_has = scatter_has_last_idx_;
      entry_scat_last = scatter_last_idx_;
      entry_scat_count = scatter_must_count_;
    }
    std::vector<SymTag> then_y((size_t)op.n_out), else_y((size_t)op.n_out);
    std::vector<DataVec> then_data((size_t)op.n_out);
    std::vector<ValueId> else_src((size_t)op.n_out);
    {
      const OpId y0 = trace_region(op.region_id(0));
      if (!ok) return;
      if (y0.valid()) capture_carry(m.op(y0), 0, op.n_out, then_y, then_data);
    }
    restore_marks(mk, {&then_y});
    if (track_scatter_indices_) {
      then_scat_has = scatter_has_last_idx_;
      then_scat_last = scatter_last_idx_;
      then_scat_count = scatter_must_count_;
      scatter_has_last_idx_ = entry_scat_has;
      scatter_last_idx_ = entry_scat_last;
      scatter_must_count_ = entry_scat_count;
    }
    {
      const OpId y1 = trace_region(op.region_id(1));
      if (!ok) return;
      if (y1.valid()) {
        const Op yop = m.op(y1);
        for (int k = 0; k < op.n_out; ++k) {
          else_src[(size_t)k] = m.in(yop, k);
          else_y[(size_t)k] = lookup_sym(else_src[(size_t)k]);
        }
      }
    }
    rollback_to(mk.dirty);
    if (track_scatter_indices_)
      merge_scatter_indices(then_scat_has, then_scat_last, then_scat_count);
    std::vector<SymTag> merged((size_t)op.n_out);
    for (int k = 0; k < op.n_out; ++k) {
      const SymTag a = then_y[(size_t)k], b = else_y[(size_t)k];
      if (a.kind == SymTag::KnownData && b.kind == SymTag::KnownData &&
          ev.has_value(else_src[(size_t)k]) && ev.has_value(m.out(op, k)) &&
          doubles_bits_equal(then_data[(size_t)k].data(),
                             ev.value(else_src[(size_t)k]),
                             then_data[(size_t)k].size())) {
        ev.set(m.out(op, k), then_data[(size_t)k].data());
        merged[(size_t)k] = a;
      } else if (a.kind == SymTag::Overlay && b.kind == SymTag::Overlay &&
                 overlays[(size_t)a.id].slot == overlays[(size_t)b.id].slot) {
        const int oid =
            new_overlay(overlays[(size_t)a.id].slot,
                        intersect_bits(overlays[(size_t)a.id].written,
                                       overlays[(size_t)b.id].written));
        if (oid < 0) return;
        merged[(size_t)k] = {SymTag::Overlay, oid};
      } else if (a.kind == SymTag::LocalMask && b.kind == SymTag::LocalMask &&
                 local_masks[(size_t)a.id].is_nan.size() ==
                     local_masks[(size_t)b.id].is_nan.size()) {
        const auto& la = local_masks[(size_t)a.id];
        const auto& lb = local_masks[(size_t)b.id];
        const int cs = (la.copy_slot == lb.copy_slot) ? la.copy_slot
                       : la.copy_slot == -1           ? lb.copy_slot
                       : lb.copy_slot == -1           ? la.copy_slot
                                                      : -1;
        BitVec nan_m = intersect_bits(la.is_nan, lb.is_nan);
        BitVec copy_m = cs >= 0 ? intersect_bits(la.copied, lb.copied)
                                : BitVec(la.copied.size(), 0);
        if (cs != la.copy_slot && la.copy_slot >= 0) consume_overlay(a);
        if (cs != lb.copy_slot && lb.copy_slot >= 0) consume_overlay(b);
        const int mid = new_local_mask(cs, std::move(nan_m), std::move(copy_m));
        if (mid < 0) return;
        merged[(size_t)k] = {SymTag::LocalMask, mid};
      } else {
        consume_overlay(a);
        consume_overlay(b);
        merged[(size_t)k] = SymTag{};
      }
    }
    compact_symvals_to(mk.ov, mk.lm, {&merged});
    for (int k = 0; k < op.n_out; ++k)
      set_sym(m.out(op, k).v, merged[(size_t)k]);
  }

  static std::vector<uint8_t> intersect_bits(const std::vector<uint8_t>& a,
                                             const std::vector<uint8_t>& b) {
    std::vector<uint8_t> out(a.size(), 0);
    for (size_t e = 0; e < a.size(); ++e) out[e] = (a[e] && b[e]) ? 1 : 0;
    return out;
  }

  void merge_scatter_indices(const std::vector<uint8_t>& then_has,
                             const std::vector<int64_t>& then_last,
                             const std::vector<int64_t>& then_count) {
    const size_t n = std::max({then_has.size(), scatter_has_last_idx_.size(),
                               then_count.size(), scatter_must_count_.size()});
    if (n == 0) return;
    if (scatter_has_last_idx_.size() < n) {
      scatter_has_last_idx_.resize(n, 0);
      scatter_last_idx_.resize(n, -1);
      scatter_must_count_.resize(n, 0);
    }
    for (size_t s = 0; s < n; ++s) {
      // Unconditional cardinality lower-bound merge (NEVER behind !h0).
      const int64_t c0 = s < then_count.size() ? then_count[s] : 0;
      const int64_t c1 = scatter_must_count_[s];
      scatter_must_count_[s] = std::min(c0, c1);
      const bool h0 = s < then_has.size() && then_has[s];
      if (!h0) continue;
      if (scatter_has_last_idx_[s])
        scatter_last_idx_[s] = std::max(then_last[s], scatter_last_idx_[s]);
      else {
        scatter_has_last_idx_[s] = 1;
        scatter_last_idx_[s] = then_last[s];
      }
    }
  }

  struct SavedMarks {
    size_t dirty, ov, lm;
  };
  SavedMarks save_marks() const {
    return {cur_dirty.size(), overlays.size(), local_masks.size()};
  }
  void restore_marks(SavedMarks mk,
                     std::initializer_list<std::vector<SymTag>*> live) {
    rollback_and_compact(mk.dirty, mk.ov, mk.lm, live);
  }

  void trace_for(const Op& op) {
    const double* lo_d = lookup_data(m.in(op, 0));
    const double* hi_d = lookup_data(m.in(op, 1));
    int64_t ilo = 0, ihi = 0;
    const bool known_bounds =
        lo_d && hi_d && as_int(lo_d[0], &ilo) && as_int(hi_d[0], &ihi) &&
        pass_detail::fits_i32(ilo) && pass_detail::fits_i32(ihi);
    const Region& br = m.region(op, 0);
    const int n_carry = op.n_out;
    const SavedMarks mk = save_marks();
    if (known_bounds && ihi >= ilo && (ihi - ilo + 1) <= kSegMaxInnerForTrips) {
      std::vector<SymTag> carry((size_t)n_carry);
      std::vector<DataVec> carry_data((size_t)n_carry);
      capture_carry(op, 2, n_carry, carry, carry_data);
      const bool rev = (op.law & kForReverse) != 0;
      const int64_t step = rev ? -1 : 1;
      const int64_t start = rev ? ihi : ilo, stop = rev ? ilo - 1 : ihi + 1;
      for (int64_t iv = start; iv != stop; iv += step) {
        restore_marks(mk, {&carry});
        const double iv_d = (double)iv;
        set_data(br.args[0], &iv_d);
        apply_carry(n_carry, carry, carry_data,
                    [&](int k) { return br.args[1 + (size_t)k]; });
        const OpId yid = trace_region(op.region_id(0));
        if (!ok) return;
        if (yid.valid())
          capture_carry(m.op(yid), 0, n_carry, carry, carry_data);
      }
      restore_marks(mk, {&carry});
      apply_carry(n_carry, carry, carry_data,
                  [&](int k) { return m.out(op, k); });
      return;
    }
    // Unknown or large-trip inner For: drop KnownData, keep Overlays.
    if (track_scatter_indices_) {
      for (int k = 0; k < n_carry; ++k) {
        const SymTag st = lookup_sym(m.in(op, 2 + k));
        if (st.kind == SymTag::Overlay &&
            is_scatter_slot[(size_t)overlays[(size_t)st.id].slot]) {
          fail("inner For with unknown/large bounds carries scatter slot");
          return;
        }
      }
    }
    read_inputs(op);
    set_sym(br.args[0].v, SymTag{});
    for (int k = 0; k < n_carry; ++k) {
      const SymTag st = lookup_sym(m.in(op, 2 + k));
      if (st.kind == SymTag::Overlay) {
        if (!set_empty_overlay(br.args[1 + (size_t)k],
                               overlays[(size_t)st.id].slot))
          return;
      } else {
        set_sym(br.args[1 + (size_t)k].v, SymTag{});
      }
    }
    trace_region(op.region_id(0));
    restore_marks(mk, {});
    if (!ok) return;
    clear_outs(op);
  }

  void trace_while(const Op& op) {
    const Region& cond_r = m.region(op, 0);
    const Region& body_r = m.region(op, 1);
    const int n_carry = op.n_out;
    std::vector<SymTag> carry((size_t)n_carry);
    std::vector<DataVec> carry_data((size_t)n_carry);
    capture_carry(op, 0, n_carry, carry, carry_data);
    const SavedMarks mk = save_marks();
    auto run_arm = [&](const Region& reg, RegionId rid, const char* err) {
      restore_marks(mk, {&carry});
      apply_carry(n_carry, carry, carry_data,
                  [&](int k) { return reg.args[(size_t)k]; });
      const OpId yid = trace_region(rid);
      if (!ok || !yid.valid()) return fail(err), OpId{};
      return yid;
    };
    for (int64_t trips = 0;;) {
      const OpId cy =
          run_arm(cond_r, op.region_id(0), "While condition failed to trace");
      if (!cy.valid()) return;
      const Op cy_op = m.op(cy);
      if (cy_op.n_in != 1 + n_carry)
        return fail("malformed While condition Yield");
      const double* cond = lookup_data(m.in(cy_op, 0));
      if (!cond) return fail("While condition is not data-known");
      const bool go = cond[0] != 0.0;
      capture_carry(cy_op, 1, n_carry, carry, carry_data);
      if (!go) break;
      if (++trips > kSegMaxWhileTrips)
        return fail("While exceeded staging trip cap");
      const OpId by =
          run_arm(body_r, op.region_id(1), "While body failed to trace");
      if (!by.valid()) return;
      capture_carry(m.op(by), 0, n_carry, carry, carry_data);
    }
    restore_marks(mk, {&carry});
    apply_carry(n_carry, carry, carry_data,
                [&](int k) { return m.out(op, k); });
  }

  void trace_op(OpId oi, const Op& op) {
    if (is_post_ad_or_core_op(op.kind))
      return fail("body contains PostAD/Core op");
    switch (op.kind) {
      case OpKind::CustomVjp:
        return trace_custom_vjp(op);
      case OpKind::Yield:
        return;
      case OpKind::Print:
        return fail("body contains Print");
      case OpKind::Rng:
        return fail("body contains Rng");
      case OpKind::TargetAdd:
        read_whole(m.in(op, 0));
        has_effect = true;
        return;
      case OpKind::Reject:
      case OpKind::FatalError:
        return read_inputs(op);
      case OpKind::CallKernel: {
        if (op.aux >= m.sites.size()) return fail("invalid CallKernel site");
        const KernelSite& s = m.sites[op.aux];
        if (s.stateful || s.make_state != nullptr)
          return fail("body contains stateful kernel site");
        if (is_disallowed_kernel(s.opcode))
          return fail("body contains disallowed/nested-parallel kernel");
        read_inputs(op);
        return clear_outs(op);
      }
      case OpKind::Const:
      case OpKind::Arg: {
        const ValueId out = m.out(op, 0);
        return set_sym(
            out.v, (size_fits(m, out, kSegMaxDataElems) && ev.has_value(out))
                       ? SymTag{SymTag::KnownData, -1}
                       : SymTag{});
      }
      case OpKind::Copy:
      case OpKind::Reshape: {
        const ValueId in0 = m.in(op, 0), out0 = m.out(op, 0);
        const SymTag src = lookup_sym(in0);
        if (src.kind != SymTag::KnownData) return set_sym(out0.v, src);
        const bool ok_ev = size_fits(m, out0, kSegMaxDataElems) &&
                           ev.has_value(in0) && ev.has_value(out0) &&
                           ev.run_one(oi);
        return set_sym(out0.v, ok_ev ? src : SymTag{});
      }
      case OpKind::Select:
        return trace_select(op);
      case OpKind::Extract:
        return trace_extract(oi, op);
      case OpKind::Gather:
        return trace_gather(oi, op);
      case OpKind::Insert:
        return trace_insert(oi, op);
      case OpKind::If:
        return trace_if(oi, op);
      case OpKind::For:
        return trace_for(op);
      case OpKind::While:
        return trace_while(op);
      case OpKind::Count_:
        return fail("invalid op kind");
      default:
        if (try_fold_pure(oi, op)) return;
        read_inputs(op);
        return clear_outs(op);
    }
  }

  bool trace_one_iter_inplace(OpId for_op, int64_t iv,
                              const std::vector<OptDataVec>& cur_data,
                              const BitVec* force_overlay,
                              std::vector<OptDataVec>* out_exit_data,
                              BitVec* out_seeded_as_data) {
    ensure_sym_capacity();
    overlays.clear();
    local_masks.clear();
    clear_sym();
    in_nan_guard_ = false;
    approved_nan_bool_ = ValueId{};
    if (nan_guard_slots.size() != (size_t)K)
      nan_guard_slots.assign((size_t)K, 0);
    has_effect = false;
    ok = true;
    reason.clear();
    if (rbw.size() != (size_t)K) {
      rbw.assign((size_t)K, {});
      write.assign((size_t)K, {});
      killed.assign((size_t)K, {});
    }
    for (int k = 0; k < K; ++k) {
      const size_t sk = (size_t)k, n = slot_bits(k);
      rbw[sk].assign(n, 0);
      write[sk].assign(n, 0);
      killed[sk].assign(n, 0);
    }
    out_exit_data->assign((size_t)K, std::nullopt);
    out_seeded_as_data->assign((size_t)K, 0);

    const Region& br = m.region(m.op(for_op), 0);
    const double iv_d = (double)iv;
    set_data(br.args[0], &iv_d);

    for (int k = 0; k < K; ++k) {
      const ValueId ak = br.args[1 + (size_t)k];
      const bool can_seed_data =
          !is_sum_slot[(size_t)k] && cur_data[(size_t)k].has_value() &&
          (!force_overlay || !(*force_overlay)[(size_t)k]) &&
          (int64_t)cur_data[(size_t)k]->size() == tracks[(size_t)k].len;
      if (can_seed_data) {
        set_data(ak, cur_data[(size_t)k]->data());
        (*out_seeded_as_data)[(size_t)k] = 1;
      } else {
        if (!set_empty_overlay(ak, k)) return false;
      }
    }

    const OpId yid = trace_region(m.op(for_op).region_id(0));
    if (!ok || !yid.valid()) {
      if (ok) reason = "For body missing Yield";
      return false;
    }
    auto fill_wk_all = [&](int k) {
      if (!is_sum_slot[(size_t)k]) {
        std::fill(write[(size_t)k].begin(), write[(size_t)k].end(), 1);
        std::fill(killed[(size_t)k].begin(), killed[(size_t)k].end(), 1);
      }
    };
    const Op yop = m.op(yid);
    for (int k = 0; k < K; ++k) {
      const size_t sk = (size_t)k;
      const ValueId ysrc = m.in(yop, k);
      const SymTag yv = lookup_sym(ysrc);
      if (yv.kind == SymTag::KnownData) {
        const double* p = ev.value(ysrc);
        (*out_exit_data)[sk].emplace(p, p + m.type(ysrc).size());
        fill_wk_all(k);
      } else if (yv.kind == SymTag::Overlay &&
                 overlays[(size_t)yv.id].slot == k) {
        if (!is_sum_slot[sk]) killed[sk] = overlays[(size_t)yv.id].written;
      } else if (yv.kind == SymTag::LocalMask &&
                 local_masks[(size_t)yv.id].copy_slot == k &&
                 local_masks[(size_t)yv.id].copied.size() == write[sk].size()) {
        const auto& lm = local_masks[(size_t)yv.id];
        if (!is_sum_slot[sk])
          for (size_t e = 0; e < lm.copied.size(); ++e)
            if (!lm.copied[e]) write[sk][e] = killed[sk][e] = 1;
      } else {
        consume_overlay(yv);
        fill_wk_all(k);
      }
    }
    return true;
  }
};

enum class SlotClass : uint8_t {
  Dead,
  ReadOnly,
  Private,
  Hybrid,
  DataCarried,
  SumSlot,
};

struct SegPlan {
  SegmentedParForAnalysis info;
  OpId for_op{};
  int K = 0;
  std::vector<SlotClass> slot_class;
  std::vector<SumSlotPlan> sum_plans;
  std::vector<DataVec> final_data;
  std::vector<std::vector<DataVec>> seg_inits;
  std::vector<uint8_t> data_all_const;
  std::vector<uint8_t> out_used_outside;
  std::vector<uint8_t> nan_guard_slots;
  std::vector<uint32_t> spec_nan_guard_ifs;
  std::vector<std::pair<uint32_t, int>> spec_nan_guard_src_slot;
  std::vector<std::vector<uint8_t>> ever_written_masks;
  bool body_has_target_add = false;
  bool any_compensated = false;
};

// Collects Stage::Data outer ops reachable from `for_op`'s carried initializers
// (including values captured by outer region bodies) plus only bounded,
// foldable pure ops inside `for_op` so FoldEvaluator never allocates buffers
// for symbolic-only or oversized (> kSegMaxDataElems) containers.
template <typename Pred>
bool pf_all_op_deps(const Module& m, const Op& op, Pred&& pred) {
  for (int k = 0; k < op.n_in; ++k)
    if (!pred(m.in(op, k))) return false;
  for (int rk = 0; rk < op.n_regions; ++rk) {
    std::vector<ValueId> caps;
    collect_outer_uses(m, op.region_id(rk), &caps);
    for (ValueId cv : caps)
      if (!pred(cv)) return false;
  }
  return true;
}

void collect_fold_ops(const Module& m, const StageMap& stage,
                      const std::vector<OpId>& def, OpId for_op,
                      std::vector<OpId>* out_ops,
                      std::vector<ValueId>* out_extra_vals,
                      size_t* out_outer_count) {
  std::vector<uint8_t> seen(m.num_ops(), 0);
  std::vector<OpId> outer_post;
  auto visit = [&](auto&& self, ValueId v, int depth) -> void {
    if (depth > 16 || !v.valid() || v.v >= def.size() || !def[v.v].valid())
      return;
    if (stage.of(v).kind > Stage::Data) return;
    if (!size_fits(m, v, kSegMaxDataElems)) return;
    const OpId oid = def[v.v];
    if (seen[oid.v]) return;
    seen[oid.v] = 1;
    const Op op = m.op(oid);
    if (!is_const_or_arg(op.kind))
      pf_all_op_deps(m, op, [&](ValueId cv) {
        self(self, cv, depth + 1);
        return true;
      });
    outer_post.push_back(oid);
  };
  const Op fop = m.op(for_op);
  for (int k = 0; k < fop.n_out; ++k) {
    const ValueId iv = m.in(fop, 2 + k);
    if (m.type(iv).size() <= kSegMaxDataSlotLen) visit(visit, iv, 0);
  }
  *out_outer_count = outer_post.size();
  *out_ops = std::move(outer_post);

  auto walk_body = [&](auto&& self, RegionId r) -> void {
    const Region& reg = m.region(r);
    for (ValueId a : reg.args)
      if (size_fits(m, a, kSegMaxDataSlotLen)) out_extra_vals->push_back(a);
    for (OpId oi : reg.ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Yield) continue;
      if (op.n_regions > 0) {
        for (int k = 0; k < op.n_out; ++k)
          if (size_fits(m, m.out(op, k), kSegMaxDataSlotLen))
            out_extra_vals->push_back(m.out(op, k));
        for (int rk = 0; rk < op.n_regions; ++rk) self(self, op.region_id(rk));
        continue;
      }
      if (!is_fold_pure_op(op)) continue;
      bool bounded = true;
      for (int k = 0; k < op.n_in && bounded; ++k)
        bounded = size_fits(m, m.in(op, k), kSegMaxDataElems);
      for (int k = 0; k < op.n_out && bounded; ++k)
        bounded = size_fits(m, m.out(op, k), kSegMaxDataElems);
      if (bounded && !seen[oi.v]) {
        seen[oi.v] = 1;
        out_ops->push_back(oi);
      }
    }
  };
  walk_body(walk_body, fop.region_id(0));
}

bool region_is_fold_pure(const Module& m, RegionId r) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Yield) continue;
    if (op.kind == OpKind::If || op.kind == OpKind::For) {
      for (int rk = 0; rk < op.n_regions; ++rk) {
        if (!region_is_fold_pure(m, op.region_id(rk))) return false;
      }
      continue;
    }
    if (!is_fold_pure_op(op)) return false;
  }
  return true;
}

SegPlan analyze_segmented_parfor_impl(Module& m, const StageMap& stage,
                                      const FnInfo& fn_info, RegionId parent_r,
                                      OpId for_op) {
  const auto& def = fn_info.def_op;
  SegPlan plan;
  plan.for_op = for_op;
  auto refuse = [&](const std::string& why) -> SegPlan {
    plan.info.safe = false;
    plan.info.reason = why;
    return plan;
  };
  int64_t lo = 0, hi = 0, trips = 0;
  std::string bound_err;
  if (!validate_parfor_head(m, def, for_op, /*carried=*/true, &lo, &hi, &trips,
                            &bound_err))
    return refuse(bound_err);
  const Op op = m.op(for_op);

  const int K = op.n_out;
  plan.K = K;
  plan.info.lo = lo;
  plan.info.hi = hi;
  plan.slot_class.assign((size_t)K, SlotClass::Dead);
  plan.sum_plans.resize((size_t)K);
  plan.final_data.resize((size_t)K);
  plan.seg_inits.resize((size_t)K);
  plan.data_all_const.assign((size_t)K, 0);
  plan.out_used_outside.assign((size_t)K, 0);

  BodyCheck body_check;
  const double trip_work_ns =
      body_check.walk_region(m, def, op.region_id(0), /*check_safety=*/false);
  const bool body_has_tadd = body_check.has_target_add;
  plan.body_has_target_add = body_has_tadd;

  std::vector<SlotTrack> tracks((size_t)K);
  std::vector<uint8_t> is_sum_slot((size_t)K, 0);
  std::vector<uint8_t> is_scatter_slot((size_t)K, 0);
  std::vector<std::optional<DataVec>> init_data((size_t)K, std::nullopt);
  bool any_sum_slot = false;
  bool any_scatter_slot = false;
  int n_sum_slot = 0;

  for (int k = 0; k < K; ++k) {
    const ValueId out_v = m.out(op, k);
    const int64_t sz = m.type(out_v).size();
    tracks[(size_t)k].len = sz;
    tracks[(size_t)k].elem_tracked = (sz >= 1 && sz <= kSegMaxElemTrack);
    if (fn_info.n_uses(out_v) > 0) plan.out_used_outside[(size_t)k] = 1;
    if (!body_has_tadd && analyze_sum_slot(m, fn_info, parent_r, for_op, k, lo,
                                           hi, &plan.sum_plans[(size_t)k])) {
      is_sum_slot[(size_t)k] = 1;
      any_sum_slot = true;
      ++n_sum_slot;
      if (plan.sum_plans[(size_t)k].kind != SumSlotKind::ScalarSum) {
        is_scatter_slot[(size_t)k] = 1;
        any_scatter_slot = true;
      }
    }
  }

  if (!body_has_tadd && !any_sum_slot)
    return refuse("For body has no TargetAdd or SumOnly sum slot");
  if (n_sum_slot > 1)
    return refuse("multiple sum-reduction slots are not supported");

  // Construct FoldEvaluator ONCE for this loop using only bounded foldable ops
  // so symbolic-only / oversized containers allocate zero folding storage.
  std::vector<OpId> fold_ops;
  std::vector<ValueId> fold_extra_vals;
  size_t outer_fold_count = 0;
  collect_fold_ops(m, stage, def, for_op, &fold_ops, &fold_extra_vals,
                   &outer_fold_count);
  const double* data_ptr = m.data_pool.empty() ? nullptr : m.data_pool.data();
  FoldEvaluator ev(m, data_ptr, fold_ops, nullptr, &fold_extra_vals);

  // Evaluate outer data ops in topological order.
  {
    std::vector<uint8_t> outer_ok(m.num_ops(), 0);
    auto val_ok = [&](ValueId iv) {
      return iv.valid() && iv.v < def.size() && def[iv.v].valid() &&
             def[iv.v].v < outer_ok.size() && outer_ok[def[iv.v].v];
    };
    int64_t outer_budget = kSegMaxInnerForTrips * 64;
    for (size_t i = 0; i < outer_fold_count; ++i) {
      const OpId oid = fold_ops[i];
      const Op o = m.op(oid);
      if (is_const_or_arg(o.kind)) {
        outer_ok[oid.v] = 1;
        continue;
      }
      if (!pf_all_op_deps(m, o, val_ok)) continue;
      if (o.kind == OpKind::For) {
        int64_t fl = 0, fh = 0;
        if (!as_int(*ev.value(m.in(o, 0)), &fl) ||
            !as_int(*ev.value(m.in(o, 1)), &fh) || !pass_detail::fits_i32(fl) ||
            !pass_detail::fits_i32(fh) || fh < fl ||
            (fh - fl + 1) > kSegMaxInnerForTrips ||
            !region_is_fold_pure(m, o.region_id(0)))
          continue;
      }
      if ((o.kind == OpKind::For || is_fold_pure_op(o)) &&
          ev.run_counted(oid, &outer_budget))
        outer_ok[oid.v] = 1;
    }
    for (int k = 0; k < K; ++k) {
      const ValueId iv = m.in(op, 2 + k);
      if (size_fits(m, iv, kSegMaxDataElems) && val_ok(iv)) {
        const double* p = ev.value(iv);
        init_data[(size_t)k].emplace(p, p + m.type(iv).size());
      }
    }
  }

  struct CachedPostA {
    bool valid = false;
    std::vector<uint8_t> force_overlay;
    std::vector<std::vector<uint8_t>> ever_written;
    std::vector<uint8_t> is_data;
    std::vector<uint8_t> data_all_const;
    std::vector<DataVec> final_data;
    std::vector<uint8_t> saved_nan_guards;
    std::vector<uint32_t> saved_spec_nan_ifs;
    std::vector<std::pair<uint32_t, int>> saved_spec_nan_src;
  };
  CachedPostA cached_from_none;

  int64_t total_trace_ops = 0;
  auto try_prologue = [&](int64_t p_end, SegPlan* out_plan,
                          const CachedPostA* reuse_a = nullptr,
                          CachedPostA* save_rest = nullptr) -> bool {
    const int64_t post_lo = p_end + 1;
    const int64_t post_trips = hi - post_lo + 1;
    if (post_trips < kSegMinSegments) return false;
    if (p_end >= lo) {
      for (int k = 0; k < K; ++k) {
        if (is_sum_slot[(size_t)k] &&
            plan.sum_plans[(size_t)k].kind == SumSlotKind::ScalarSum) {
          out_plan->info.reason = "ScalarSum with prologue is not supported";
          return false;
        }
      }
    }

    CachedPostA st;
    st.force_overlay.assign((size_t)K, 0);
    st.ever_written.resize((size_t)K);
    st.is_data.assign((size_t)K, 0);
    st.data_all_const.assign((size_t)K, 0);
    st.final_data.resize((size_t)K);
    st.saved_nan_guards.assign((size_t)K, 0);
    for (int k = 0; k < K; ++k)
      if (tracks[(size_t)k].len <= 0 ||
          tracks[(size_t)k].len > kSegMaxDataSlotLen)
        st.force_overlay[(size_t)k] = 1;

    auto zero_bits = [&](BitTable& bt) {
      bt.resize((size_t)K);
      for (int k = 0; k < K; ++k)
        bt[(size_t)k].assign(tracks[(size_t)k].bits_size(), 0);
    };
    auto trace_step = [&](SegTracer& tr, int64_t i,
                          const std::vector<OptDataVec>& cur,
                          std::vector<OptDataVec>* nxt, BitVec* s) -> bool {
      if (tr.trace_one_iter_inplace(for_op, i, cur, &st.force_overlay, nxt, s))
        return true;
      total_trace_ops = tr.trace_ops_;
      out_plan->info.reason = tr.reason;
      return false;
    };
    auto run_prefix = [&](SegTracer& tr, std::vector<OptDataVec>* cur_data,
                          std::vector<OptDataVec>* next_data, BitVec* seeded,
                          bool track_scatter) -> bool {
      tr.trace_ops_ = total_trace_ops;
      tr.track_scatter_indices_ = track_scatter;
      if (track_scatter) {
        tr.scatter_has_last_idx_.assign((size_t)K, 0);
        tr.scatter_last_idx_.assign((size_t)K, -1);
        tr.scatter_must_count_.assign((size_t)K, 0);
      }
      *cur_data = init_data;
      for (int64_t i = lo; i <= p_end; ++i) {
        if (!trace_step(tr, i, *cur_data, next_data, seeded)) return false;
        cur_data->swap(*next_data);
      }
      return true;
    };
    auto is_ng_slot = [](const SegTracer& tr, int k) {
      return k < (int)tr.nan_guard_slots.size() &&
             tr.nan_guard_slots[(size_t)k];
    };
    auto fail_plan = [&](SegTracer* tr, const char* why) {
      if (tr) total_trace_ops = tr->trace_ops_;
      if (why) out_plan->info.reason = why;
      return false;
    };

    if (reuse_a && reuse_a->valid) {
      st = *reuse_a;
    } else {
      bool converged = false;
      for (int attempt = 0; attempt <= K; ++attempt) {
        SegTracer tr{m,           stage,           def, tracks,
                     is_sum_slot, is_scatter_slot, ev,  K};
        std::vector<OptDataVec> cur_data, next_data;
        BitVec seeded;
        if (!run_prefix(tr, &cur_data, &next_data, &seeded, any_scatter_slot))
          return false;

        BitTable rest_written;
        BitVec rest_all_same, any_seeded((size_t)K, 0), all_known((size_t)K, 1),
            all_same((size_t)K, 1);
        std::vector<DataVec> rest_first_entry, first_entry((size_t)K);
        if (save_rest) {
          zero_bits(rest_written);
          rest_all_same.assign((size_t)K, 1);
          rest_first_entry.resize((size_t)K);
        }
        zero_bits(st.ever_written);
        for (int k = 0; k < K; ++k) {
          if (is_sum_slot[(size_t)k] || st.force_overlay[(size_t)k])
            all_known[(size_t)k] = 0;
        }

        bool early_retry = false;
        for (int64_t i = post_lo; i <= hi; ++i) {
          if (!trace_step(tr, i, cur_data, &next_data, &seeded)) return false;
          for (int k = 0; k < K; ++k) {
            if (is_sum_slot[(size_t)k]) continue;
            const size_t sk = (size_t)k;
            if (seeded[sk]) any_seeded[sk] = 1;
            if (all_known[sk]) {
              if (!seeded[sk] || !next_data[sk] ||
                  (int64_t)next_data[sk]->size() != tracks[sk].len) {
                all_known[sk] = 0;
              } else {
                const DataVec& cv = *cur_data[sk];
                auto check_eq = [&](bool first, uint8_t& same, DataVec& fv) {
                  if (first)
                    fv = cv;
                  else if (same &&
                           !doubles_bits_equal(cv.data(), fv.data(), fv.size()))
                    same = 0;
                };
                check_eq(i == post_lo, all_same[sk], first_entry[sk]);
                if (save_rest && i >= post_lo + 1)
                  check_eq(i == post_lo + 1, rest_all_same[sk],
                           rest_first_entry[sk]);
              }
            }
            if ((!all_known[sk] || is_ng_slot(tr, k)) && any_seeded[sk] &&
                !st.force_overlay[sk]) {
              st.force_overlay[sk] = 1;
              early_retry = true;
            }
            const BitVec& w = tr.write[sk];
            for (size_t e = 0; e < w.size(); ++e)
              if (w[e]) {
                st.ever_written[sk][e] = 1;
                if (save_rest && i >= post_lo + 1) rest_written[sk][e] = 1;
              }
          }
          if (early_retry) break;
          cur_data.swap(next_data);
        }
        total_trace_ops = tr.trace_ops_;
        if (early_retry) continue;

        if (any_scatter_slot) {
          for (int k = 0; k < K; ++k) {
            if (!is_scatter_slot[(size_t)k]) continue;
            const auto& sp = plan.sum_plans[(size_t)k];
            if (sp.kind == SumSlotKind::ScatterOverwrite &&
                !sp.init_is_pos_zero) {
              const int64_t cnt = (size_t)k < tr.scatter_must_count_.size()
                                      ? tr.scatter_must_count_[(size_t)k]
                                      : 0;
              if (cnt != tracks[(size_t)k].len)
                return fail_plan(
                    &tr,
                    "ScatterOverwrite with non-zero init does not cover all "
                    "elements on every path");
            }
          }
        }

        // Because `seeded[sk]` is only set while `!st.force_overlay[sk]`,
        // any non-sum slot that lost `all_known` or hit a NaN guard after
        // being seeded already triggered `early_retry` above.
        st.is_data.assign((size_t)K, 0);
        for (int k = 0; k < K; ++k) {
          if (!is_sum_slot[(size_t)k] && all_known[(size_t)k] &&
              !is_ng_slot(tr, k))
            st.is_data[(size_t)k] = 1;
        }

        st.data_all_const = all_same;
        st.saved_nan_guards = tr.nan_guard_slots;
        st.saved_spec_nan_ifs = tr.spec_nan_guard_ifs;
        st.saved_spec_nan_src = tr.spec_nan_guard_src_slot;
        if (st.saved_nan_guards.size() != (size_t)K)
          st.saved_nan_guards.assign((size_t)K, 0);
        for (int k = 0; k < K; ++k) {
          if (!st.is_data[(size_t)k]) continue;
          const size_t n = tracks[(size_t)k].bits_size();
          st.ever_written[(size_t)k].assign(n, 0);
          if (save_rest) rest_written[(size_t)k].assign(n, 0);
          st.final_data[(size_t)k] = *cur_data[(size_t)k];
        }
        if (save_rest) {
          *save_rest = st;
          save_rest->valid = true;
          save_rest->ever_written = std::move(rest_written);
          save_rest->data_all_const = std::move(rest_all_same);
        }
        converged = true;
        break;
      }
      if (!converged)
        return fail_plan(nullptr, "non-data slot retry limit exceeded");
    }

    SegTracer tr{m, stage, def, tracks, is_sum_slot, is_scatter_slot, ev, K};
    std::vector<OptDataVec> cur_data, next_data;
    BitVec seeded;
    if (!run_prefix(tr, &cur_data, &next_data, &seeded, false)) return false;
    tr.spec_nan_guard_ifs.clear();
    tr.spec_nan_guard_src_slot.clear();

    BitTable W, any_rbw;
    zero_bits(W);
    zero_bits(any_rbw);
    for (int k = 0; k < K; ++k) out_plan->seg_inits[(size_t)k].clear();

    std::vector<std::pair<int64_t, int64_t>> segs;
    int64_t seg_start = post_lo;
    int64_t table_elems_used = 0;
    auto is_ov_slot = [&](int k) {
      return !st.is_data[(size_t)k] && !is_sum_slot[(size_t)k];
    };
    auto is_clean_start_now = [&]() -> bool {
      for (int k = 0; k < K; ++k) {
        if (!is_ov_slot(k)) continue;
        const size_t sk = (size_t)k;
        for (size_t e = 0; e < tracks[sk].bits_size(); ++e)
          if (st.ever_written[sk][e] && tr.rbw[sk][e]) return false;
      }
      return true;
    };
    auto record_seg_init = [&]() -> bool {
      for (int k = 0; k < K; ++k) {
        const size_t sk = (size_t)k;
        if (!st.is_data[sk]) continue;
        if (st.data_all_const[sk]) {
          if (out_plan->seg_inits[sk].empty())
            out_plan->seg_inits[sk].push_back(*cur_data[sk]);
          continue;
        }
        table_elems_used += tracks[sk].len;
        if (table_elems_used > kSegMaxDataTableElems)
          return fail_plan(&tr, "DataCarried init table exceeds size budget");
        out_plan->seg_inits[sk].push_back(*cur_data[sk]);
      }
      return true;
    };

    for (int64_t i = post_lo; i <= hi; ++i) {
      if (!trace_step(tr, i, cur_data, &next_data, &seeded)) return false;
      const bool clean = is_clean_start_now();
      if (i == post_lo && !clean)
        return fail_plan(&tr, "cross-segment dependency at first segment");
      if (i == post_lo || clean) {
        if (i != post_lo) {
          segs.push_back({seg_start, i - 1});
          for (int k = 0; k < K; ++k)
            std::fill(W[(size_t)k].begin(), W[(size_t)k].end(), 0);
        }
        seg_start = i;
        if (!record_seg_init()) return false;
      }
      for (int k = 0; k < K; ++k) {
        if (!is_ov_slot(k)) continue;
        const size_t sk = (size_t)k;
        for (size_t el = 0; el < tracks[sk].bits_size(); ++el) {
          if (tr.rbw[sk][el] && !W[sk][el]) {
            any_rbw[sk][el] = 1;
            if (st.ever_written[sk][el])
              return fail_plan(
                  &tr, "unproven cross-segment read-before-write dependency");
          }
          if (tr.killed[sk][el]) W[sk][el] = 1;
        }
      }
      cur_data.swap(next_data);
    }
    segs.push_back({seg_start, hi});
    total_trace_ops = tr.trace_ops_;
    if ((int64_t)segs.size() < kSegMinSegments)
      return fail_plan(nullptr, "fewer than 2 independent segments");

    for (int k = 0; k < K; ++k) {
      const size_t sk = (size_t)k;
      if (is_ov_slot(k) && out_plan->out_used_outside[sk] &&
          std::any_of(st.ever_written[sk].begin(), st.ever_written[sk].end(),
                      [](uint8_t w) { return w != 0; }))
        return fail_plan(nullptr,
                         "modified carried slot is live after the loop");
    }

    out_plan->nan_guard_slots = st.saved_nan_guards;
    out_plan->spec_nan_guard_ifs = st.saved_spec_nan_ifs;
    out_plan->spec_nan_guard_src_slot = st.saved_spec_nan_src;
    out_plan->ever_written_masks = st.ever_written;
    out_plan->spec_nan_guard_ifs.insert(out_plan->spec_nan_guard_ifs.end(),
                                        tr.spec_nan_guard_ifs.begin(),
                                        tr.spec_nan_guard_ifs.end());
    for (const auto& [if_id, sl] : tr.spec_nan_guard_src_slot)
      upsert_spec_nan_guard(nullptr, out_plan->spec_nan_guard_src_slot, if_id,
                            sl);
    if (!out_plan->spec_nan_guard_ifs.empty()) {
      for (int k = 0; k < K; ++k)
        if (!is_sum_slot[(size_t)k] && out_plan->out_used_outside[(size_t)k])
          return fail_plan(nullptr,
                           "speculative NaN guard with live-out carried slot");
    }
    auto& info = out_plan->info;
    info.prologue_end = p_end;
    info.segments = std::move(segs);
    info.n_readonly_slots = info.n_private_slots = info.n_hybrid_slots =
        info.n_scatter_sum_slots = info.n_data_carried_slots = 0;
    for (int k = 0; k < K; ++k) {
      const size_t sk = (size_t)k;
      if (is_sum_slot[sk]) {
        out_plan->slot_class[sk] = SlotClass::SumSlot;
        ++info.n_scatter_sum_slots;
      } else if (st.is_data[sk]) {
        out_plan->slot_class[sk] = SlotClass::DataCarried;
        out_plan->final_data[sk] = st.final_data[sk];
        out_plan->data_all_const[sk] = st.data_all_const[sk];
        ++info.n_data_carried_slots;
      } else {
        bool any_w = false, any_r = false, any_ro_r = false;
        for (size_t el = 0; el < tracks[sk].bits_size(); ++el) {
          const bool w = st.ever_written[sk][el] != 0;
          any_w |= w;
          if (any_rbw[sk][el]) {
            any_r = true;
            any_ro_r |= !w;
          }
        }
        auto& sc = out_plan->slot_class[sk];
        if (!any_w && (any_r || out_plan->out_used_outside[sk])) {
          sc = SlotClass::ReadOnly;
          ++info.n_readonly_slots;
        } else if (any_w && any_ro_r) {
          sc = SlotClass::Hybrid;
          ++info.n_hybrid_slots;
        } else if (any_w) {
          sc = SlotClass::Private;
          ++info.n_private_slots;
        } else {
          sc = SlotClass::Dead;
        }
      }
    }
    info.safe = true;
    info.reason.clear();
    info.work_ns = (double)post_trips * trip_work_ns;
    return true;
  };

  SegPlan p_none = plan;
  if (try_prologue(lo - 1, &p_none, nullptr,
                   trips >= 3 ? &cached_from_none : nullptr))
    return p_none;
  if (trips >= 3) {
    SegPlan p_one = plan;
    try_prologue(lo, &p_one,
                 cached_from_none.valid ? &cached_from_none : nullptr, nullptr);
    return p_one;
  }
  return p_none;
}

ValueId emit_zero_const(Module& m, Type t, std::vector<OpId>* out_ops) {
  return emit_const_pool(m, t, nullptr, (size_t)std::max<int64_t>(0, t.size()),
                         out_ops);
}

ValueId emit_data_arg_typed(Module& m, Type t, const DataVec& vals,
                            std::vector<OpId>* out_ops) {
  t.flags &= (uint8_t)~(kNeedsAdjoint | kStaticVar);
  return emit_pool_op(m, OpKind::Arg, t, vals.data(), vals.size(), out_ops);
}

ValueId emit_data_arg_vec(Module& m, Elem elem, const DataVec& vals,
                          std::vector<OpId>* out_ops) {
  return emit_data_arg_typed(m, Type::vec((int32_t)vals.size(), elem), vals,
                             out_ops);
}

bool slot_needs_prologue(const SegPlan& plan, int k) {
  const SlotClass sc = plan.slot_class[(size_t)k];
  return sc == SlotClass::ReadOnly || sc == SlotClass::Hybrid ||
         (sc == SlotClass::Private && k < (int)plan.nan_guard_slots.size() &&
          plan.nan_guard_slots[(size_t)k]);
}

// Builds a lazy exact serial fallback over [post_lo, hi] reusing
// compile_parfor_program.
std::shared_ptr<ParForFallback> build_parfor_fallback(
    const Module& m, const StageMap& stage, const std::vector<OpId>& def,
    OpId for_op, const SegPlan& plan, const std::vector<ValueId>& outer_vals,
    const std::vector<ValueId>& prol_vals, const std::vector<bool>& prol_active,
    const std::vector<ValueId>& captured_vals, std::vector<int>* fb_src_cap,
    std::vector<int64_t>* fb_at) {
  const Op orig_for = m.op(for_op);
  const RegionId orig_body = orig_for.region_id(0);
  const int K = plan.K;

  ParForChildCtx fb_ctx(m, std::make_shared<Module>(), /*with_bounds=*/false,
                        "fb_");
  auto& fbm = fb_ctx.cm;
  Builder& fbb = fb_ctx.b;
  const uint32_t fb_fn = fb_ctx.child_fn;
  auto& fb_ins = fb_ctx.ins;
  IrRegionCloner fbc{m, *fbm};

  auto add_fb_cap = [&](ValueId ov, bool act) -> ValueId {
    auto it = std::find(captured_vals.begin(), captured_vals.end(), ov);
    if (it == captured_vals.end())
      throw std::logic_error("parfor fallback: missing captured value");
    fb_src_cap->push_back((int)(it - captured_vals.begin()));
    fb_at->push_back(fb_ctx.flat_at);
    return fb_ctx.add_capture(m, ov, act);
  };

  std::vector<OpId> fb_pre_ops;
  fbc.clone_or_capture_outer(def, outer_vals, &fb_pre_ops, [&](ValueId ov) {
    return add_fb_cap(ov, stage.active(ov));
  });
  std::vector<ValueId> fb_init_vals((size_t)K), fb_outs((size_t)K);
  for (int k = 0; k < K; ++k) {
    const size_t sk = (size_t)k;
    fb_init_vals[sk] =
        plan.slot_class[sk] == SlotClass::SumSlot
            ? emit_zero_const(*fbm, m.type(m.out(orig_for, k)), &fb_pre_ops)
            : add_fb_cap(prol_vals[sk], prol_active[sk]);
  }
  const ValueId fb_lo = fbb.constant_i32((int32_t)(plan.info.prologue_end + 1));
  const ValueId fb_hi = fbb.constant_i32((int32_t)plan.info.hi);
  append_root_ops(*fbm, fb_fn, fb_pre_ops);
  const RegionId fb_body = new_region(*fbm);
  fbc.clone_region_args(orig_body, fb_body);
  fbc.clone_region(orig_body, fb_body, nullptr);
  for (int k = 0; k < K; ++k)
    fb_outs[(size_t)k] = fbc.add_val(m.type(m.out(orig_for, k)));
  const RegionId fb_root = fbm->functions[fb_fn].body;
  emit_for_op(*fbm, orig_for.flags, fb_lo, fb_hi, fb_init_vals, fb_outs,
              fb_body, nullptr, &fb_root);

  for (int k = 0; k < K; ++k) {
    if (plan.slot_class[(size_t)k] != SlotClass::SumSlot) continue;
    const auto& sp = plan.sum_plans[(size_t)k];
    ValueId add_v = fb_outs[(size_t)k];
    if (sp.kind != SumSlotKind::ScalarSum) {
      add_v = emit_sum_consumer(*fbm, m, sp.sum_op, fb_outs[(size_t)k],
                                /*active=*/true, nullptr, &fb_root);
      if (!add_v.valid()) return nullptr;
    }
    append_target_add(*fbm, add_v,
                      kEffect | (fbc.any_compensated ? kCompensated : 0),
                      nullptr, &fb_root);
  }
  fbb.set_results({});
  assert_function_valid(*fbm, FuncId{fb_fn}, IrStage::High,
                        "parfor_seg_fallback:high");
  const bool fb_has_effect = fbc.has_effect || fbc.has_target_add;
  auto fallback = std::make_shared<ParForFallback>();
  fallback->compile =
      [fbm, fb_fn, fb_ins,
       fb_has_effect]() -> std::shared_ptr<const StanLirProgram> {
    return compile_parfor_program(std::make_shared<Module>(*fbm), fb_fn, fb_ins,
                                  fb_has_effect, "parfor_seg_fallback:core");
  };
  return fallback;
}

// Stages a resetting-recurrence For loop into:
//   [optional prologue For(lo, prologue_end)]
//   outer For(seg in 0..S-1) wrapping inner For(t in seg_lo[seg]..seg_hi[seg])
// and feeds the staged outer loop directly into the shared OP_PAR_FOR compiler
// and emitter (`compile_parfor_program` + `emit_parfor_call`).
bool stage_and_outline_segmented_loop(Module& m, uint32_t fn_idx,
                                      const StageMap& stage,
                                      const std::vector<OpId>& def,
                                      RegionId parent_region,
                                      const SegPlan& plan, int64_t chunks) {
  const Op orig_for = m.op(plan.for_op);
  const RegionId orig_body = orig_for.region_id(0);
  const int K = plan.K;
  const int64_t n_segs = (int64_t)plan.info.segments.size();

  std::vector<OpId> pre_ops;
  std::vector<ValueId> prol_vals((size_t)K);
  std::vector<bool> prol_active((size_t)K, false);
  const bool has_prologue = (plan.info.prologue_end >= plan.info.lo);

  if (has_prologue) {
    const ValueId p_lo = m.in(orig_for, 0);
    const ValueId p_hi = emit_const_i32(m, plan.info.prologue_end, &pre_ops);
    const RegionId prol_body = new_region(m);
    IrRegionCloner pc{m, m};
    std::vector<ValueId> outer_vals;
    collect_outer_uses(m, orig_body, &outer_vals);
    for (ValueId ov : outer_vals) pc.set_vmap(ov.v, ov);
    pc.clone_region_args(orig_body, prol_body);
    pc.clone_region(orig_body, prol_body);
    std::vector<ValueId> p_inits((size_t)K);
    for (int k = 0; k < K; ++k) {
      const size_t sk = (size_t)k;
      const auto& sp = plan.sum_plans[sk];
      p_inits[sk] =
          (plan.slot_class[sk] == SlotClass::SumSlot &&
           sp.kind == SumSlotKind::ScatterOverwrite && !sp.init_is_pos_zero)
              ? emit_zero_const(m, m.type(m.out(orig_for, k)), &pre_ops)
              : m.in(orig_for, 2 + k);
      prol_vals[sk] = pc.add_val(m.type(m.out(orig_for, k)));
      prol_active[sk] = stage.active(m.out(orig_for, k));
    }
    emit_for_op(m, orig_for.flags, p_lo, p_hi, p_inits, prol_vals, prol_body,
                &pre_ops);
  } else {
    for (int k = 0; k < K; ++k) {
      prol_vals[(size_t)k] = m.in(orig_for, 2 + k);
      prol_active[(size_t)k] = stage.active(m.in(orig_for, 2 + k));
    }
  }

  // Build staged child Module: For seg in (p_seg_lo..p_seg_hi) {
  //   s_lo = seg_lo[seg]; s_hi = seg_hi[seg];
  //   For t in (s_lo..s_hi) { ... }
  // }
  ParForChildCtx ctx(m, std::make_shared<Module>());
  auto& cm = ctx.cm;
  const uint32_t child_fn = ctx.child_fn;
  const ValueId p_seg_lo = ctx.p_lo;
  const ValueId p_seg_hi = ctx.p_hi;
  auto& captured_vals = ctx.captured_vals;
  auto& captured_active = ctx.captured_active;
  auto& cap_at = ctx.cap_at;
  auto add_cval = [&](Type t) -> ValueId { return new_val(*cm, t); };

  IrRegionCloner cc{m, *cm};
  for (uint32_t if_id : plan.spec_nan_guard_ifs)
    set_at<uint8_t>(cc.spec_nan_guard_ifs, if_id, 1, 0);
  std::vector<ValueId> slot_ew_tbl((size_t)std::max(0, K));
  for (const auto& [if_id, sl] : plan.spec_nan_guard_src_slot) {
    if (sl < 0 || sl >= K || plan.slot_class[(size_t)sl] != SlotClass::Hybrid ||
        sl >= (int)plan.ever_written_masks.size())
      continue;
    const auto& ew = plan.ever_written_masks[(size_t)sl];
    const Type st = m.type(m.out(orig_for, sl));
    if ((int64_t)ew.size() != st.size()) continue;
    if (!slot_ew_tbl[(size_t)sl].valid()) {
      DataVec ew_d(ew.size(), 0.0);
      for (size_t e = 0; e < ew.size(); ++e) ew_d[e] = ew[e] ? 1.0 : 0.0;
      Type et = st;
      et.elem = Elem::I32;
      slot_ew_tbl[(size_t)sl] = emit_data_arg_typed(
          *cm, et, ew_d, &cm->regions[cm->functions[child_fn].body.v].ops);
    }
    cc.set_spec_guard_ew_tbl(if_id, slot_ew_tbl[(size_t)sl]);
  }
  for (int k = 0; k < K; ++k) {
    const size_t sk = (size_t)k;
    if (plan.slot_class[sk] != SlotClass::SumSlot) continue;
    configure_cloner_sum_slot(cc, plan.sum_plans[sk]);
  }
  std::vector<ValueId> outer_vals;
  collect_outer_uses(m, orig_body, &outer_vals);
  std::vector<OpId> child_pre_ops;
  cc.clone_or_capture_outer(def, outer_vals, &child_pre_ops, [&](ValueId ov) {
    return ctx.add_capture(m, ov, stage.active(ov));
  });

  DataVec seg_lo_vec((size_t)n_segs), seg_hi_vec((size_t)n_segs);
  for (int64_t s = 0; s < n_segs; ++s) {
    seg_lo_vec[(size_t)s] = (double)plan.info.segments[(size_t)s].first;
    seg_hi_vec[(size_t)s] = (double)plan.info.segments[(size_t)s].second;
  }
  const ValueId seg_lo_tbl =
      emit_data_arg_vec(*cm, Elem::I32, seg_lo_vec, &child_pre_ops);
  const ValueId seg_hi_tbl =
      emit_data_arg_vec(*cm, Elem::I32, seg_hi_vec, &child_pre_ops);

  std::vector<int> kept_slots;
  BitVec drop_top_yield((size_t)K, 0);
  std::vector<ValueId> slot_child_prol((size_t)K), slot_data_tbl((size_t)K);
  for (int k = 0; k < K; ++k) {
    const size_t sk = (size_t)k;
    const SlotClass sc = plan.slot_class[sk];
    if (sc == SlotClass::SumSlot || sc == SlotClass::ReadOnly ||
        sc == SlotClass::Dead)
      drop_top_yield[sk] = 1;
    if (sc == SlotClass::SumSlot) continue;
    if (slot_needs_prologue(plan, k)) {
      slot_child_prol[sk] = ctx.add_capture(m, prol_vals[sk], prol_active[sk]);
      if (sc == SlotClass::ReadOnly) continue;
    } else if (sc == SlotClass::Dead || sc == SlotClass::Private) {
      slot_child_prol[sk] =
          emit_zero_const(*cm, m.type(m.out(orig_for, k)), &child_pre_ops);
      if (sc == SlotClass::Dead) continue;
    } else if (sc == SlotClass::DataCarried) {
      const Type st = m.type(m.out(orig_for, k));
      if (plan.data_all_const[sk]) {
        slot_child_prol[sk] =
            emit_data_arg_typed(*cm, st, plan.seg_inits[sk][0], &child_pre_ops);
      } else {
        DataVec flat_tbl;
        flat_tbl.reserve((size_t)(n_segs * st.size()));
        for (const DataVec& d : plan.seg_inits[sk])
          flat_tbl.insert(flat_tbl.end(), d.begin(), d.end());
        slot_data_tbl[sk] =
            emit_data_arg_vec(*cm, st.elem, flat_tbl, &child_pre_ops);
      }
    }
    kept_slots.push_back(k);
  }

  append_root_ops(*cm, child_fn, child_pre_ops);

  const RegionId seg_body = new_region(*cm);
  const ValueId seg_iv = add_cval(Type::scalar(Elem::I32));
  cm->regions[seg_body.v].args.push_back(seg_iv);

  auto emit_extract = [&](RegionId r, ValueId arr, ValueId idx,
                          Elem elem) -> ValueId {
    return emit_simple_op(*cm, OpKind::Extract, 0, {arr, idx},
                          Type::scalar(elem), nullptr, &r);
  };
  const ValueId s_lo_v = emit_extract(seg_body, seg_lo_tbl, seg_iv, Elem::I32);
  const ValueId s_hi_v = emit_extract(seg_body, seg_hi_tbl, seg_iv, Elem::I32);

  std::vector<ValueId> inner_inits;
  inner_inits.reserve(kept_slots.size());
  for (int k : kept_slots) {
    if (plan.slot_class[(size_t)k] != SlotClass::DataCarried ||
        plan.data_all_const[(size_t)k]) {
      inner_inits.push_back(slot_child_prol[(size_t)k]);
      continue;
    }
    const Type st = m.type(m.out(orig_for, k));
    const int64_t slen = st.size();
    if (slen == 1) {
      inner_inits.push_back(
          emit_extract(seg_body, slot_data_tbl[(size_t)k], seg_iv, st.elem));
      continue;
    }
    const ValueId slen_c = emit_const_i32(*cm, slen, nullptr, &seg_body);
    const ValueId base_off =
        emit_i32_binop(*cm, BinaryOp::IMul, seg_iv, slen_c, nullptr, &seg_body);
    const Type ivt = Type::vec((int32_t)slen, Elem::I32);
    const ValueId bvec = emit_simple_op(*cm, OpKind::Broadcast, 0, {base_off},
                                        ivt, nullptr, &seg_body);
    DataVec ramp((size_t)slen);
    for (int64_t j = 0; j < slen; ++j) ramp[(size_t)j] = (double)j;
    const ValueId ramp_v =
        emit_const_pool(*cm, ivt, ramp.data(), ramp.size(), nullptr, &seg_body);
    const ValueId idxs =
        emit_simple_op(*cm, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                       {bvec, ramp_v}, ivt, nullptr, &seg_body);
    inner_inits.push_back(emit_simple_op(*cm, OpKind::Gather, 0,
                                         {slot_data_tbl[(size_t)k], idxs}, st,
                                         nullptr, &seg_body));
  }

  const RegionId inner_body = new_region(*cm);
  const ValueId orig_iv = m.region(orig_body).args[0];
  const ValueId new_iv = add_cval(m.type(orig_iv));
  cc.set_vmap(orig_iv.v, new_iv);
  cm->regions[inner_body.v].args.push_back(new_iv);
  for (int k = 0; k < K; ++k) {
    const size_t sk = (size_t)k;
    const SlotClass sc = plan.slot_class[sk];
    if (sc == SlotClass::ReadOnly || sc == SlotClass::Dead)
      cc.set_vmap(m.region(orig_body).args[1 + sk].v, slot_child_prol[sk]);
  }
  for (int k : kept_slots) {
    const ValueId old_a = m.region(orig_body).args[1 + (size_t)k];
    const ValueId new_a = add_cval(m.type(old_a));
    cc.set_vmap(old_a.v, new_a);
    cm->regions[inner_body.v].args.push_back(new_a);
  }
  cc.clone_region(orig_body, inner_body, &drop_top_yield);

  std::vector<ValueId> inner_outs;
  inner_outs.reserve(kept_slots.size());
  for (int k : kept_slots)
    inner_outs.push_back(add_cval(m.type(m.out(orig_for, k))));
  emit_for_op(*cm, orig_for.flags, s_lo_v, s_hi_v, inner_inits, inner_outs,
              inner_body, nullptr, &seg_body);
  emit_yield_op(*cm, {}, nullptr, &seg_body);
  RegionId child_root = cm->functions[ctx.child_fn].body;
  emit_for_op(*cm, 0, p_seg_lo, p_seg_hi, {}, {}, seg_body, nullptr,
              &child_root);

  if (!plan.spec_nan_guard_ifs.empty()) {
    for (int k = 0; k < K; ++k)
      if (plan.slot_class[(size_t)k] != SlotClass::SumSlot &&
          std::find(captured_vals.begin(), captured_vals.end(),
                    prol_vals[(size_t)k]) == captured_vals.end())
        (void)ctx.add_capture(m, prol_vals[(size_t)k], prol_active[(size_t)k]);
  }

  auto spec = make_parfor_spec(ctx, 0, n_segs - 1, chunks, plan.info.work_ns,
                               cc.has_effect || cc.has_target_add,
                               "parfor_seg_outline:core");
  for (size_t k = 0; k < captured_vals.size(); ++k)
    spec->bindings.push_back(ChildWindow{(int)k, 0,
                                         m.type(captured_vals[k]).size(),
                                         cap_at[k], captured_active[k]});

  std::shared_ptr<ParForFallback> fallback;
  std::vector<int> fb_src_cap;
  std::vector<int64_t> fb_at;
  if (!plan.spec_nan_guard_ifs.empty()) {
    fallback = build_parfor_fallback(m, stage, def, plan.for_op, plan,
                                     outer_vals, prol_vals, prol_active,
                                     captured_vals, &fb_src_cap, &fb_at);
    if (!fallback) return false;
  }

  bool any_active = false;
  const ValueId res_v = emit_parfor_call(
      m, spec, captured_vals, captured_active, /*emit_target_add=*/false,
      cc.any_compensated, &pre_ops, &any_active, [&](const ParForSpec& packed) {
        if (!fallback) return;
        for (size_t j = 0; j < fb_src_cap.size(); ++j) {
          const ChildWindow& pb = packed.bindings[(size_t)fb_src_cap[j]];
          fallback->bindings.push_back(
              ChildWindow{pb.input, pb.offset, pb.len, fb_at[j], pb.active});
        }
        spec->fallback = fallback;
      });
  if (!res_v.valid()) return false;

  const uint8_t tadd_flags = kEffect | (cc.any_compensated ? kCompensated : 0);
  pass_detail::Remap remaps;
  std::vector<OpId> erases;
  for (int k = 0; k < K; ++k) {
    const size_t sk = (size_t)k;
    const SlotClass sc = plan.slot_class[sk];
    if (sc == SlotClass::ReadOnly && plan.out_used_outside[sk]) {
      remaps.set(m.out(orig_for, k), prol_vals[sk]);
    } else if (sc == SlotClass::DataCarried && plan.out_used_outside[sk]) {
      remaps.set(m.out(orig_for, k),
                 emit_const_pool(m, m.type(m.out(orig_for, k)),
                                 plan.final_data[sk].data(),
                                 plan.final_data[sk].size(), &pre_ops));
    } else if (sc == SlotClass::SumSlot) {
      if (!finalize_sum_slot_in_parent(
              m, plan.sum_plans[sk], res_v, any_active, has_prologue,
              prol_vals[sk], prol_active[sk], &pre_ops, &remaps, &erases))
        return false;
    }
  }

  if (plan.body_has_target_add)
    append_target_add(m, res_v, tadd_flags, &pre_ops);

  if (!replace_op_with_ops(m, parent_region, plan.for_op, pre_ops))
    return false;
  if (!remaps.empty()) pass_detail::apply_remap(m, fn_idx, remaps);
  erase_ops_in_fn(m, fn_idx, erases);
  return true;
}

int64_t compute_chunk_cap(double work_ns, int64_t n_trips,
                          double per_chunk_overhead_ns, double budget_frac) {
  const double raw_overhead =
      std::floor((budget_frac * work_ns) / per_chunk_overhead_ns);
  if (!std::isfinite(raw_overhead)) return 1;
  const double cap_d = (double)std::min<int64_t>(kParallelMaxChunks, n_trips);
  const int64_t max_by_overhead = (int64_t)std::clamp(raw_overhead, 0.0, cap_d);
  const int64_t want = kLoopChunkCost.chunks(work_ns, n_trips);
  const int64_t cap =
      std::min<int64_t>({kParallelMaxChunks, n_trips, max_by_overhead});
  return cap >= 2 ? std::clamp<int64_t>(want, 2, cap) : 1;
}

template <typename Fn>
void for_each_if_for(const Module& m, RegionId r, Fn&& fn,
                     const bool* stop = nullptr) {
  for (OpId oi : m.region(r).ops) {
    if (stop && *stop) return;
    const Op op = m.op(oi);
    if (op.kind == OpKind::If) {
      for_each_if_for(m, op.region_id(0), fn, stop);
      for_each_if_for(m, op.region_id(1), fn, stop);
      continue;
    }
    if (op.kind == OpKind::For) fn(r, oi, op);
  }
}

template <typename SkipFn>
void sum_outer_cap_lens(const Module& m, const StageMap& stage,
                        const FnInfo& fn_info,
                        const std::vector<ValueId>& outer_vals,
                        int64_t* total_out, int64_t* active_out,
                        SkipFn&& skip) {
  for (ValueId ov : outer_vals) {
    const OpId did = fn_info.def(ov);
    if (did.valid() && is_const_or_arg(m.op(did).kind)) continue;
    if (skip(ov)) continue;
    const int64_t sz = m.type(ov).size();
    if (total_out) *total_out += sz;
    if (active_out && stage.active(ov)) *active_out += sz;
  }
}

RegionId find_op_parent_region(const Module& m, uint32_t fn_idx, OpId target) {
  RegionId parent_r{};
  bool found = false;
  if (fn_idx < m.functions.size()) {
    pass_detail::walk_region(m, m.functions[fn_idx].body,
                             [&](OpId oi, RegionId r) {
                               if (!found && oi == target) {
                                 parent_r = r;
                                 found = true;
                               }
                             });
  }
  return parent_r;
}

int pass_outline_segmented_parfor_loops_impl(
    ir::Module& m, uint32_t fn_idx, std::vector<int64_t>* outlined_chunks,
    const BitVec* initial_skip);

}  // namespace

ParForAnalysis analyze_parfor_loop(const ir::Module& m, uint32_t fn_idx,
                                   ir::OpId for_op) {
  const FnInfo fn_info = pass_detail::analyze(m, fn_idx, /*activity=*/false);
  const RegionId parent_r = find_op_parent_region(m, fn_idx, for_op);
  return analyze_parfor_loop_impl(m, fn_idx, fn_info, parent_r, for_op);
}

SegmentedParForAnalysis analyze_segmented_parfor_loop(const ir::Module& m,
                                                      uint32_t fn_idx,
                                                      ir::OpId for_op) {
  // Copy `m` so the const query never mutates caller storage via FoldEvaluator.
  ir::Module mc = m;
  const FnInfo fn_info = pass_detail::analyze(mc, fn_idx, /*activity=*/false);
  const StageMap stage(mc, fn_idx);
  const ir::RegionId parent_r = find_op_parent_region(mc, fn_idx, for_op);
  return analyze_segmented_parfor_impl(mc, stage, fn_info, parent_r, for_op)
      .info;
}

template <typename Fn>
int64_t eval_loop_chunks(int64_t override_chunks, double work_ns,
                         int64_t n_trips, double frac, Fn&& overhead_fn) {
  if (override_chunks > 0) return std::min<int64_t>(override_chunks, n_trips);
  if (!std::isfinite(work_ns) || !kLoopChunkCost.splits(work_ns)) return 1;
  return compute_chunk_cap(work_ns, n_trips, overhead_fn(), frac);
}

namespace {

int pass_outline_segmented_parfor_loops_impl(
    ir::Module& m, uint32_t fn_idx, std::vector<int64_t>* outlined_chunks,
    const BitVec* initial_skip) {
  if (fn_idx >= m.functions.size() ||
      m.functions[fn_idx].role != FunctionRole::LogProb)
    return 0;
  const int64_t override_chunks = forced_chunks(ChunkLayer::Loop);
  if (override_chunks < 0) return 0;

  BitVec skipped_ops(m.num_ops(), 0);
  if (initial_skip) {
    const size_t n = std::min(skipped_ops.size(), initial_skip->size());
    for (size_t i = 0; i < n; ++i) skipped_ops[i] = (*initial_skip)[i];
  }
  auto mark_skip = [&](uint32_t id) { set_at<uint8_t>(skipped_ops, id, 1, 0); };
  int outlined = 0;
  for (;;) {
    const FnInfo fn_info = pass_detail::analyze(m, fn_idx, /*activity=*/false);
    const StageMap stage(m, fn_idx);
    bool found_one = false;
    RegionId cand_region{};
    SegPlan cand_plan;
    int64_t cand_chunks = 1;
    for_each_if_for(
        m, m.functions[fn_idx].body,
        [&](RegionId r, OpId oi, const Op& op) {
          if (op.n_out == 0 ||
              (oi.v < skipped_ops.size() && skipped_ops[oi.v]) ||
              ir::op_tree_has_dyn(m, op, fn_info.region_has_dyn))
            return;
          if (override_chunks == 0 && (op.law & (kForBlock | kForRowPanel)))
            return;
          SegPlan plan =
              analyze_segmented_parfor_impl(m, stage, fn_info, r, oi);
          if (!plan.info.safe) return mark_skip(oi.v);
          const int64_t n_segs = (int64_t)plan.info.segments.size();
          const int64_t chunks = eval_loop_chunks(
              override_chunks, plan.info.work_ns, n_segs, 0.015, [&]() {
                std::vector<ValueId> outer_vals;
                collect_outer_uses(m, op.region_id(0), &outer_vals);
                int64_t tot_cap = 0, act_cap = 0, reinit = 0;
                sum_outer_cap_lens(m, stage, fn_info, outer_vals, &tot_cap,
                                   &act_cap, [](ValueId) { return false; });
                for (int k = 0; k < plan.K; ++k) {
                  const SlotClass sc = plan.slot_class[(size_t)k];
                  const int64_t sz = m.type(m.out(op, k)).size();
                  if (slot_needs_prologue(plan, k)) {
                    tot_cap += sz;
                    if (stage.active(m.out(op, k))) act_cap += sz;
                  }
                  if (sc == SlotClass::Hybrid || sc == SlotClass::Private ||
                      sc == SlotClass::DataCarried)
                    reinit += sz;
                }
                return 1200.0 + 0.75 * (double)tot_cap + 2.5 * (double)act_cap +
                       0.08 * (double)reinit;
              });
          if (chunks < 2) return mark_skip(oi.v);
          found_one = true;
          cand_region = r;
          cand_plan = std::move(plan);
          cand_chunks = chunks;
        },
        &found_one);
    if (!found_one) break;
    if (stage_and_outline_segmented_loop(m, fn_idx, stage, fn_info.def_op,
                                         cand_region, cand_plan, cand_chunks)) {
      ++outlined;
      if (outlined_chunks) outlined_chunks->push_back(cand_chunks);
    } else {
      mark_skip(cand_plan.for_op.v);
    }
  }
  if (outlined > 0)
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "pass_outline_segmented_parfor_loops");
  return outlined;
}

}  // namespace

int pass_outline_segmented_parfor_loops(ir::Module& m, uint32_t fn_idx,
                                        std::vector<int64_t>* outlined_chunks) {
  return pass_outline_segmented_parfor_loops_impl(m, fn_idx, outlined_chunks,
                                                  nullptr);
}

int pass_outline_parfor_loops(ir::Module& m, uint32_t fn_idx,
                              std::vector<int64_t>* outlined_chunks) {
  if (fn_idx >= m.functions.size() ||
      m.functions[fn_idx].role != FunctionRole::LogProb)
    return 0;
  const int64_t override_chunks = forced_chunks(ChunkLayer::Loop);
  if (override_chunks < 0) return 0;

  BitVec skipped_ops(m.num_ops(), 0);
  BitVec below_threshold_ops(m.num_ops(), 0);
  auto mark_skip = [&](uint32_t id) { set_at<uint8_t>(skipped_ops, id, 1, 0); };
  auto mark_below = [&](uint32_t id) {
    set_at<uint8_t>(below_threshold_ops, id, 1, 0);
  };
  int outlined = 0;
  for (;;) {
    const FnInfo fn_info = pass_detail::analyze(m, fn_idx, /*activity=*/false);
    const auto& def = fn_info.def_op;
    const StageMap stage(m, fn_idx);
    bool found_one = false;
    RegionId cand_region{};
    OpId cand_for_op{};
    ParForAnalysis cand_info;
    SumSlotPlan cand_sum_plan;
    bool cand_has_sum = false;
    int64_t cand_chunks = 1;
    for_each_if_for(
        m, m.functions[fn_idx].body,
        [&](RegionId r, OpId oi, const Op& op) {
          if (oi.v < skipped_ops.size() && skipped_ops[oi.v]) return;
          if (override_chunks == 0 && (op.law & kForRowPanel))
            return mark_skip(oi.v);
          if (ir::op_tree_has_dyn(m, op, fn_info.region_has_dyn))
            return mark_skip(oi.v);
          const bool is_block = op.n_out == 0 && (op.law & kForBlock) != 0;
          SumSlotPlan sp;
          ParForAnalysis info =
              analyze_parfor_loop_impl(m, fn_idx, fn_info, r, oi, &sp);
          if (!info.safe) return mark_skip(oi.v);
          // kForBlock loops run 64-lane SIMD blocks; scale work_ns and require
          // a higher threshold so small/medium loops stay inline while heavy
          // ones (ldaK5) outline with kForBlock preserved.
          if (override_chunks == 0 && is_block &&
              (info.work_ns *= 0.25) < 500'000.0) {
            mark_skip(oi.v);
            return;
          }
          const int64_t chunks = eval_loop_chunks(
              override_chunks, info.work_ns, info.trip_count,
              is_block ? 0.05 : 0.025, [&]() {
                std::vector<ValueId> outer_vals;
                collect_outer_uses(m, op.region_id(0), &outer_vals);
                int64_t act_cap = 0;
                sum_outer_cap_lens(m, stage, fn_info, outer_vals, nullptr,
                                   &act_cap, [&](ValueId ov) {
                                     return !stage.active(ov) ||
                                            row_window(m, def, oi, ov, info.lo,
                                                       info.hi)
                                                .has_value();
                                   });
                return 400.0 + 1.5 * (double)act_cap;
              });
          if (chunks < 2) {
            mark_skip(oi.v);
            mark_below(oi.v);
            return;
          }
          found_one = true;
          cand_region = r;
          cand_for_op = oi;
          cand_info = std::move(info);
          cand_has_sum = (op.n_out == 1);
          if (cand_has_sum) cand_sum_plan = std::move(sp);
          cand_chunks = chunks;
        },
        &found_one);
    if (!found_one) break;

    OutlinedLoop ol = build_outlined_child(
        m, stage, def, cand_for_op, cand_info, cand_chunks,
        /*allow_row_windows=*/true, cand_has_sum ? &cand_sum_plan : nullptr);
    std::vector<OpId> rep;
    bool any_active = false;
    const ValueId res_v =
        emit_parfor_call(m, ol.spec, ol.captured_vals, ol.captured_active,
                         /*emit_target_add=*/!cand_has_sum, ol.any_compensated,
                         &rep, &any_active);
    if (!res_v.valid()) {
      mark_skip(cand_for_op.v);
      continue;
    }
    pass_detail::Remap remaps;
    std::vector<OpId> erases;
    if (cand_has_sum &&
        !finalize_sum_slot_in_parent(m, cand_sum_plan, res_v, any_active,
                                     /*has_prologue=*/false, ValueId{}, false,
                                     &rep, &remaps, &erases)) {
      mark_skip(cand_for_op.v);
      continue;
    }
    if (!replace_op_with_ops(m, cand_region, cand_for_op, rep)) {
      mark_skip(cand_for_op.v);
      continue;
    }
    if (!remaps.empty()) pass_detail::apply_remap(m, fn_idx, remaps);
    if (!erases.empty()) erase_ops_in_fn(m, fn_idx, erases);
    ++outlined;
    if (outlined_chunks) outlined_chunks->push_back(cand_chunks);
  }
  if (outlined > 0)
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "pass_outline_parfor_loops");
  return outlined + pass_outline_segmented_parfor_loops_impl(
                        m, fn_idx, outlined_chunks, &below_threshold_ops);
}

// ---------------------------------------------------------------------------
// OP_PAR_FOR runtime kernel
// ---------------------------------------------------------------------------

namespace {

struct ParForState : KernelState {
  struct WorkerSlot {
    std::atomic_flag in_use = ATOMIC_FLAG_INIT;
    std::unique_ptr<ir::StanLirRunner> runner;
    std::vector<double> input;
    std::vector<double> grad;
    uint64_t eval_gen = 0;
  };

  struct WorkerGuard {
    WorkerSlot& slot;
    ~WorkerGuard() { slot.in_use.clear(std::memory_order_release); }
  };

  ParForSpec spec;
  int64_t n_inputs = 0;
  bool has_active = false;

  std::vector<std::unique_ptr<WorkerSlot>> workers;
  std::vector<double> base_input;
  std::vector<const double*> in_data;
  uint64_t eval_gen = 0;

  std::vector<double> chunk_values;
  std::vector<std::vector<double>> chunk_grads;

  ChunkPartials partials;
  std::vector<double*> serial_dst;
  bool serial_direct_ok = false;

  bool values_only = false;
  bool ready = false;
  std::atomic<bool> spec_fallback_hit{false};
  std::unique_ptr<ir::StanLirRunner> fallback_runner;
  std::vector<double> fallback_input;
  std::vector<double> fallback_grad;

  enum class AutoGate : uint8_t { Probing, Team, Serial };
  AutoGate gate = AutoGate::Probing;
  uint64_t gate_context = 0;
  int probes_native = 0;
  int probes_any = 0;
  double best_native_ns = std::numeric_limits<double>::infinity();
  double best_any_ns = std::numeric_limits<double>::infinity();
  bool recheck_native = false;
  bool rechecked = false;
  int64_t serial_runs = 0;
  int64_t recheck_after = 0;

  void reset_gate(uint64_t id) {
    gate = AutoGate::Probing;
    gate_context = id;
    rechecked = false;
    recheck_after = 0;
    restart_probes();
  }

  void restart_probes() {
    probes_native = 0;
    probes_any = 0;
    best_native_ns = std::numeric_limits<double>::infinity();
    best_any_ns = std::numeric_limits<double>::infinity();
    recheck_native = false;
  }

  bool runs_native() const {
    if (g_parfor_cost_override.load(std::memory_order_relaxed) > 0.0)
      return g_parfor_cost_native.load(std::memory_order_relaxed);
    for (const auto& w : workers)
      if (w->runner->gradient_engine() == ir::Engine::Native) return true;
    return false;
  }

  void record_probe(double ns, bool native) {
    if (native) {
      best_native_ns = std::min(best_native_ns, ns);
      ++probes_native;
    } else {
      best_any_ns = std::min(best_any_ns, ns);
      ++probes_any;
    }
    double best = 0.0;
    if (probes_native >= kParForAutoProbes) {
      best = best_native_ns;
    } else if (probes_native + probes_any >= kParForAutoMaxProbes) {
      best = std::min(best_native_ns, best_any_ns);
    } else {
      return;
    }
    if (best >= kParForAutoMinNs) {
      gate = AutoGate::Team;
      recheck_native = probes_native < kParForAutoProbes && !rechecked;
    } else {
      decline();
    }
  }

  void decline() {
    gate = AutoGate::Serial;
    recheck_native = false;
    serial_runs = 0;
    recheck_after = recheck_after == 0 ? kParForAutoRecheckRuns
                                       : std::min(2 * recheck_after,
                                                  kParForAutoRecheckMaxRuns);
    count_dispatch(ChunkLayer::Loop, DispatchKind::AutoDeclined);
  }

  bool recheck_due() {
    if (++serial_runs < recheck_after) return false;
    gate = AutoGate::Probing;
    restart_probes();
    return true;
  }

  ParForState(const ParForSpec& s, const KernelShape& shape) : spec(s) {
    if (!spec.program)
      throw std::logic_error("OP_PAR_FOR missing child program");
    if (spec.chunks < 1 || spec.hi < spec.lo)
      throw std::logic_error("OP_PAR_FOR invalid chunk range");
    n_inputs = spec.program->n_inputs();
    base_input.assign((size_t)n_inputs, 0.0);
    chunk_values.assign((size_t)spec.chunks, 0.0);
    in_data.assign((size_t)shape.n_in, nullptr);

    for (const auto& b : spec.bindings)
      for (int64_t c = 0; c < spec.chunks; ++c)
        if (!b.fits(spec.window(b, c), shape.n_in, shape.in_len, n_inputs, 2))
          throw std::logic_error("OP_PAR_FOR invalid binding window");
    partials.reset(shape.n_in);
    for (const auto& b : spec.bindings) {
      if (!b.active || b.len <= 0) continue;
      for (int64_t c = 0; c < spec.chunks; ++c) {
        const ChildWindow::Slice w = spec.window(b, c);
        if (w.count > 0) partials.touch(b.input, w.first, w.count);
      }
    }
    if (spec.fallback) {
      for (const auto& b : spec.fallback->bindings) {
        if (b.active && b.len > 0) partials.touch(b.input, b.offset, b.len);
      }
    }
    has_active = partials.allocate(shape.in_len);

    ensure_workers(1);
    if (has_active && spec.program->ad.fwdbwd_fn != ir::kNone) {
      const std::vector<int64_t> plens = workers[0]->runner->param_lengths();
      if (plens.size() == 2 + spec.bindings.size() && plens[0] == 1 &&
          plens[1] == 1) {
        bool ok = true;
        int64_t flat_at = 2;
        std::vector<double*> dsts(plens.size(), nullptr);
        for (size_t k = 0; k < spec.bindings.size(); ++k) {
          const auto& b = spec.bindings[k];
          if (b.rows || b.at != flat_at || b.len != plens[2 + k]) {
            ok = false;
            break;
          }
          if (b.active && b.len > 0)
            dsts[2 + k] = partials.sum((size_t)b.input) + b.offset;
          flat_at += b.len;
        }
        if (ok && flat_at == n_inputs) {
          serial_dst = std::move(dsts);
          serial_direct_ok = true;
        }
      }
    }
  }

  static std::unique_ptr<WorkerSlot> make_worker(
      const std::shared_ptr<const ir::StanLirProgram>& prog, int64_t n_in) {
    auto w = std::make_unique<WorkerSlot>();
    w->runner = std::make_unique<ir::StanLirRunner>(prog);
    w->input.assign((size_t)n_in, 0.0);
    w->grad.assign((size_t)n_in, 0.0);
    return w;
  }

  double eval_runner(ir::StanLirRunner& r, const double* in,
                     double* grad) const {
    return need_grad() ? r.gradient(nullptr, in, nullptr, grad)
                       : r.forward_values(in, nullptr);
  }
  bool need_grad() const { return !values_only && has_active; }

  void ensure_workers(size_t count) {
    while (workers.size() < count)
      workers.push_back(make_worker(spec.program, n_inputs));
  }

  void ensure_chunk_grads() {
    if (chunk_grads.size() == (size_t)spec.chunks) return;
    chunk_grads.assign((size_t)spec.chunks,
                       std::vector<double>((size_t)n_inputs, 0.0));
  }

  WorkerSlot& acquire_worker() {
    for (;;) {
      for (auto& w : workers) {
        if (!w->in_use.test_and_set(std::memory_order_acquire)) return *w;
      }
      std::this_thread::yield();
    }
  }

  void copy_rows(int64_t c, double* input) const {
    for (const auto& b : spec.bindings) {
      if (!b.rows) continue;
      const ChildWindow::Slice w = spec.window(b, c);
      std::copy_n(in_data[(size_t)b.input] + w.first, w.count, input + b.at);
    }
  }

  void set_chunk_input(WorkerSlot& w, int64_t ch) const {
    int64_t c_lo = 0, c_hi = 0;
    spec.chunk_bounds(ch, &c_lo, &c_hi);
    w.input[0] = (double)c_lo;
    w.input[1] = (double)c_hi;
  }

  void accum_binding_grads(const std::vector<ChildWindow>& binds,
                           const double* src_grad, int64_t ch) {
    for (const auto& b : binds) {
      if (!b.active || b.len <= 0) continue;
      const int64_t dst_off = ch >= 0 ? spec.window(b, ch).first : b.offset;
      const int64_t count = ch >= 0 ? spec.window(b, ch).count : b.len;
      double* dst = partials.sum((size_t)b.input) + dst_off;
      const double* src = src_grad + b.at;
      for (int64_t j = 0; j < count; ++j) dst[j] += src[j];
    }
  }

  static void parallel_chunk_job(void* state, size_t c_idx) {
    auto& self = *static_cast<ParForState*>(state);
    WorkerSlot& w = self.acquire_worker();
    WorkerGuard guard{w};
    if (w.eval_gen != self.eval_gen) {
      if (self.n_inputs > 2) {
        std::copy_n(self.base_input.data() + 2, self.n_inputs - 2,
                    w.input.data() + 2);
      }
      w.eval_gen = self.eval_gen;
    }
    self.set_chunk_input(w, (int64_t)c_idx);
    self.copy_rows((int64_t)c_idx, w.input.data());
    try {
      double* grad =
          self.need_grad() ? self.chunk_grads[c_idx].data() : nullptr;
      self.chunk_values[c_idx] =
          self.eval_runner(*w.runner, w.input.data(), grad);
    } catch (const ParForSpecFallback&) {
      if (!self.spec.fallback) throw;
      self.spec_fallback_hit.store(true, std::memory_order_release);
    }
  }

  static void add_gradients(void* state, size_t k, int64_t begin, int64_t end,
                            double* sum) {
    const auto& self = *static_cast<const ParForState*>(state);
    for (int64_t c = 0; c < self.spec.chunks; ++c) {
      const double* cg = self.chunk_grads[(size_t)c].data();
      for (const auto& b : self.spec.bindings) {
        if (!b.active || (size_t)b.input != k) continue;
        const ChildWindow::Slice w = self.spec.window(b, c);
        const int64_t lo = std::max(begin, w.first);
        const int64_t hi = std::min(end, w.first + w.count);
        if (lo >= hi) continue;
        const double* src = cg + b.at;
        for (int64_t j = lo; j < hi; ++j) sum[j] += src[j - w.first];
      }
    }
  }
};

void run_parfor_fallback(KernelCtx& c, ParForState& state) {
  const auto prog = state.spec.fallback->get_program();
  if (!state.fallback_runner) {
    state.fallback_runner = std::make_unique<ir::StanLirRunner>(prog);
    state.fallback_input.assign((size_t)prog->n_inputs(), 0.0);
    state.fallback_grad.assign((size_t)prog->n_inputs(), 0.0);
  }
  for (const auto& b : state.spec.fallback->bindings)
    if (b.len > 0)
      std::copy_n(c.in[b.input].data + b.offset, b.len,
                  state.fallback_input.data() + b.at);
  const ParallelChainsScope single_threaded_blas(
      ParallelChainsScope::kUnknownParallelism);
  c.out.data[0] =
      state.eval_runner(*state.fallback_runner, state.fallback_input.data(),
                        state.fallback_grad.data());
  if (state.values_only) return;
  state.partials.zero();
  if (state.has_active)
    state.accum_binding_grads(state.spec.fallback->bindings,
                              state.fallback_grad.data(), -1);
  state.ready = true;
}

void parfor_forward(KernelCtx& c) {
  auto& state = *static_cast<ParForState*>(c.state);
  state.ready = false;
  state.values_only = values_only(c);
  state.spec_fallback_hit.store(false, std::memory_order_relaxed);

  const int64_t forced = forced_chunks(ChunkLayer::Loop);
  int threads = 1;
  ir::ParForTeam* team = nullptr;
  bool probe = false;
  bool declined = false;
  std::optional<HelperReservation> helpers;
  ReduceExecutionContext* const context =
      c.eval_state != nullptr ? c.eval_state->reduce : nullptr;
  if (state.spec.chunks > 1 && context != nullptr &&
      (state.spec.work_ns >= kParallelDispatchMinNs || forced > 0)) {
    using Gate = ParForState::AutoGate;
    const bool on_auto = context->parfor_only();
    const bool can_team =
        !on_auto || (thread_safe_build() && context->threads() > 1);
    if (on_auto && can_team) {
      if (state.gate_context != context->id()) state.reset_gate(context->id());
      if (state.gate == Gate::Team && state.recheck_native &&
          state.runs_native()) {
        state.rechecked = true;
        state.restart_probes();
        state.gate = Gate::Probing;
      }
    }
    if (!can_team) {
      // As with no context.
    } else if (on_auto && state.gate == Gate::Probing) {
      probe = !state.values_only;
    } else if (on_auto && state.gate == Gate::Serial) {
      if (!state.values_only && state.recheck_due()) {
        probe = true;
      } else {
        declined = true;
      }
    } else {
      threads = row_threads(context->threads());
      if (on_auto && threads > 1) {
        helpers.emplace(threads - 1);
        threads = 1 + helpers->helpers();
      }
      if (threads > 1) {
        if (on_auto && !context->team_started()) {
          try {
            team = &context->team();
          } catch (const std::exception&) {
            state.decline();
            declined = true;
            threads = 1;
            helpers.reset();
          }
        } else {
          team = &context->team();
        }
      }
    }
  }

  auto copy_non_row_inputs = [&](double* dst) {
    for (const auto& b : state.spec.bindings) {
      state.in_data[(size_t)b.input] = c.in[b.input].data;
      if (!b.rows && b.len > 0)
        std::copy_n(c.in[b.input].data + b.offset, b.len, dst + b.at);
    }
  };

  if (threads > 1 && team != nullptr) {
    count_dispatch(ChunkLayer::Loop, DispatchKind::Team);
    state.ensure_workers((size_t)threads);
    if (state.need_grad()) state.ensure_chunk_grads();
    copy_non_row_inputs(state.base_input.data());
    ++state.eval_gen;
    team->run((size_t)state.spec.chunks, &state,
              ParForState::parallel_chunk_job, threads);
    if (state.spec_fallback_hit.load(std::memory_order_acquire)) {
      run_parfor_fallback(c, state);
      return;
    }
    c.out.data[0] =
        ir::parfor_sum(state.chunk_values.data(), state.chunk_values.size());
    if (state.values_only) return;
    if (state.has_active)
      state.partials.merge(team, threads, &state, ParForState::add_gradients);
    state.ready = true;
    return;
  }

  if (!declined) count_dispatch(ChunkLayer::Loop, DispatchKind::Serial);
  if (probe) count_dispatch(ChunkLayer::Loop, DispatchKind::AutoProbe);
  using Clock = std::chrono::steady_clock;
  const Clock::time_point started = probe ? Clock::now() : Clock::time_point{};
  ParForState::WorkerSlot& w = *state.workers[0];
  copy_non_row_inputs(w.input.data());
  const bool need_grad = state.need_grad();
  if (need_grad) state.partials.zero();
  const ParallelChainsScope single_threaded_blas(
      ParallelChainsScope::kUnknownParallelism);
  const bool direct_serial = need_grad && state.serial_direct_ok;
  bool adj_prefix_clean = false;
  for (int64_t ch = 0; ch < state.spec.chunks; ++ch) {
    state.set_chunk_input(w, ch);
    if (!direct_serial) state.copy_rows(ch, w.input.data());
    try {
      if (!need_grad) {
        state.chunk_values[(size_t)ch] =
            w.runner->forward_values(w.input.data(), nullptr);
        continue;
      }
      if (direct_serial) {
        double chunk_lp = 0.0;
        const bool skip_prefix = ch > 0 && adj_prefix_clean;
        adj_prefix_clean = false;
        if (w.runner->gradient_chunk_add(nullptr, w.input.data(), ch == 0,
                                         skip_prefix, state.serial_dst.data(),
                                         state.serial_dst.size(), &chunk_lp,
                                         &adj_prefix_clean)) {
          state.chunk_values[(size_t)ch] = chunk_lp;
          continue;
        }
      }
      state.chunk_values[(size_t)ch] =
          w.runner->gradient(nullptr, w.input.data(), nullptr, w.grad.data());
    } catch (const ParForSpecFallback&) {
      if (!state.spec.fallback) throw;
      run_parfor_fallback(c, state);
      if (probe) state.record_probe(0.0, true);
      return;
    }
    state.accum_binding_grads(state.spec.bindings, w.grad.data(), ch);
  }
  c.out.data[0] =
      ir::parfor_sum(state.chunk_values.data(), state.chunk_values.size());
  if (probe) {
    const double forced_ns =
        g_parfor_cost_override.load(std::memory_order_relaxed);
    const double ns =
        forced_ns > 0.0
            ? forced_ns
            : std::chrono::duration<double, std::nano>(Clock::now() - started)
                  .count();
    state.record_probe(ns, forced_ns > 0.0 ? state.runs_native()
                                           : w.runner->gradient_engine() ==
                                                 ir::Engine::Native);
  }
  if (state.values_only) return;
  state.ready = true;
}

void parfor_backward(KernelCtx& c) {
  auto& state = *static_cast<ParForState*>(c.state);
  if (!state.ready)
    throw std::logic_error("OP_PAR_FOR reverse requires forward");
  state.ready = false;
  state.partials.apply(c, c.out_adj);
}

KernelState* parfor_make_state(const KernelShape& shape) {
  if (!shape.udata) throw std::logic_error("missing OP_PAR_FOR spec");
  return new ParForState(*static_cast<const ParForSpec*>(shape.udata), shape);
}

}  // namespace

void register_parfor_loop_kernel() {
  register_kernel(OP_PAR_FOR, {parfor_forward, parfor_backward, nullptr,
                               parfor_make_state});
  register_kernel(OP_PAR_FOR_BAIL,
                  {parfor_bail_forward, nullptr, nullptr, nullptr});
}

}  // namespace stanli
