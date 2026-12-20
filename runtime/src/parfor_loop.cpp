#include <stanli/parfor_loop.hpp>

#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_parfor.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_semantics.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/threading.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace stanli {

namespace {

using namespace ir;
using ir::Op;

// ParForCostScope: > 0 replaces the measured loop time on auto chains, and
// g_parfor_cost_native then says whether the site runs generated code.
std::atomic<double> g_parfor_cost_override{0.0};
std::atomic<bool> g_parfor_cost_native{true};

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

using namespace ir;
using ir::Op;

// Maps every ValueId to its defining OpId (invalid for params / region args).
std::vector<ir::OpId> build_def_map(const ir::Module& m) {
  std::vector<ir::OpId> def(m.types.size());
  for (uint32_t oi = 0; oi < (uint32_t)m.num_ops(); ++oi) {
    const ir::OpId id{oi};
    const ir::Op op = m.op(id);
    for (int k = 0; k < op.n_out; ++k) {
      const ir::ValueId y = m.out(op, k);
      if (y.valid() && y.v < def.size()) def[y.v] = id;
    }
  }
  return def;
}

bool const_int_value(const ir::Module& m, const std::vector<ir::OpId>& def,
                     ir::ValueId v, int64_t* out) {
  if (!v.valid() || v.v >= def.size()) return false;
  const ir::OpId id = def[v.v];
  if (!id.valid()) return false;
  const ir::Op op = m.op(id);
  if (op.kind != ir::OpKind::Const) return false;
  const ir::Type t = m.type(v);
  if (t.rank != 0 || t.size() != 1) return false;
  if (op.aux >= m.pool.size()) return false;
  const double d = m.pool[op.aux];
  const auto n = ir::narrow<int64_t>(d);
  if (!n) return false;
  *out = *n;
  return true;
}

bool fits_int32(int64_t v) {
  return v >= std::numeric_limits<int32_t>::min() &&
         v <= std::numeric_limits<int32_t>::max();
}

bool is_disallowed_kernel(uint16_t opcode) {
  switch (opcode) {
    case OP_REDUCE_SUM:
    case OP_PAR_FOR:
    case OP_RNG:
    case OP_ODE:
    case OP_ODE_ADJOINT:
    case OP_DAE:
    case OP_ALGEBRA_SOLVER:
    case OP_QUADRATURE:
      return true;
    default:
      return false;
  }
}

bool is_heavy_unary(UnaryOp u) {
  switch (u) {
    case UnaryOp::Exp:
    case UnaryOp::Log:
    case UnaryOp::Log1p:
    case UnaryOp::Expm1:
    case UnaryOp::Sin:
    case UnaryOp::Cos:
    case UnaryOp::Tan:
    case UnaryOp::Tanh:
    case UnaryOp::Sinh:
    case UnaryOp::Cosh:
    case UnaryOp::Atan:
    case UnaryOp::Asin:
    case UnaryOp::Acos:
    case UnaryOp::Lgamma:
    case UnaryOp::Erf:
    case UnaryOp::Erfc:
    case UnaryOp::InvLogit:
    case UnaryOp::Logit:
    case UnaryOp::Log1m:
    case UnaryOp::Digamma:
    case UnaryOp::Log1pExp:
    case UnaryOp::Table:
      return true;
    default:
      return false;
  }
}

bool is_heavy_binary(BinaryOp b) {
  switch (b) {
    case BinaryOp::Pow:
    case BinaryOp::Atan2:
    case BinaryOp::Hypot:
    case BinaryOp::LogSumExp:
    case BinaryOp::LogDiffExp:
    case BinaryOp::MultiplyLog:
      return true;
    default:
      return false;
  }
}

// Conservative per-call cost estimate (forward + backward, in ns) for a
// CallKernel site inside a For loop body.
double kernel_site_work_ns(const KernelSite& s) {
  switch (s.opcode) {
    case OP_WIENER_LPDF:
    case OP_WIENER_PACKED_LPDF:
      return 2500.0;
    case OP_BETA_LCDF:
    case OP_BETA_LCCDF:
    case OP_GAMMA_LCDF:
    case OP_GAMMA_LCCDF:
    case OP_STUDENT_T_LCDF:
    case OP_STUDENT_T_LCCDF:
    case OP_BINOMIAL_LCDF:
    case OP_BINOMIAL_LCCDF:
    case OP_NEG_BINOMIAL_LCDF:
    case OP_NEG_BINOMIAL_LCCDF:
    case OP_POISSON_LCDF:
    case OP_POISSON_LCCDF:
    case OP_BETA_BINOMIAL_LPMF:
    case OP_HYPERGEOMETRIC_PFQ:
      return 500.0;
    default:
      break;
  }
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

  double walk_region(const Module& m, const std::vector<OpId>& def,
                     RegionId r) {
    double ns = 0.0;
    for (OpId oi : m.region(r).ops) {
      if (!safe) return ns;
      const Op op = m.op(oi);
      switch (op.kind) {
        case OpKind::Print:
          refuse("body contains Print");
          return ns;
        case OpKind::Rng:
          refuse("body contains Rng");
          return ns;
        case OpKind::TapePushF64:
        case OpKind::TapePopF64:
        case OpKind::TapePushBit:
        case OpKind::TapePopBit:
        case OpKind::TapePushTrip:
        case OpKind::TapePopTrip:
        case OpKind::TapeReadF64:
        case OpKind::TapeReadBit:
        case OpKind::TapeReadTrip:
        case OpKind::AdjAccum:
        case OpKind::AdjZero:
        case OpKind::AdjRead:
          refuse("body contains PostAD/Core op");
          return ns;
        case OpKind::TargetAdd:
          has_target_add = true;
          ns += 2.0;
          break;
        case OpKind::Reject:
        case OpKind::FatalError:
          ns += 2.0;
          break;
        case OpKind::CallKernel: {
          if (op.aux >= m.sites.size()) {
            refuse("invalid CallKernel site");
            return ns;
          }
          const KernelSite& s = m.sites[op.aux];
          // Stateful kernel sites keep their state (or per-trip state stack)
          // per runner and site without cross-thread synchronization, so keep
          // loops containing any solver (ODE, DAE, algebra, quadrature)
          // sequential.
          if (s.stateful || s.make_state != nullptr) {
            refuse("body contains stateful kernel site");
            return ns;
          }
          if (is_disallowed_kernel(s.opcode)) {
            refuse("body contains disallowed/nested-parallel kernel");
            return ns;
          }
          ns += kernel_site_work_ns(s);
          break;
        }
        case OpKind::For: {
          int64_t lo = 0, hi = 0;
          int64_t trips = kUnknownTrips;
          if (const_int_value(m, def, m.in(op, 0), &lo) &&
              const_int_value(m, def, m.in(op, 1), &hi) && fits_int32(lo) &&
              fits_int32(hi)) {
            trips = hi >= lo ? (hi - lo + 1) : 0;
          }
          const double inner_ns = walk_region(m, def, op.region_id(0));
          ns += (double)trips * inner_ns;
          break;
        }
        case OpKind::While:
          // Refuse While loops unconditionally, even when the condition reads
          // no parameter: parallel chunks run past an earlier trip's reject()
          // or domain error, so a data-dependent While on a later trip that a
          // serial loop never reaches could loop forever and hang waiting to
          // join before rethrowing the earlier error. Allowing While safely
          // requires a termination proof or chunk cancellation.
          refuse("body contains While loop");
          return ns;
        case OpKind::If: {
          const double then_ns = walk_region(m, def, op.region_id(0));
          const double else_ns = walk_region(m, def, op.region_id(1));
          // Use max rather than average so early-return guards (e.g. cm_ddm,
          // mr_ss) do not dilute the hot branch's cost.
          ns += 2.0 + std::max(then_ns, else_ns);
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
        case OpKind::Unary: {
          const int64_t len = op.n_out > 0 ? m.type(m.out(op, 0)).size() : 1;
          ns += (is_heavy_unary((UnaryOp)op.sub) ? 15.0 : 2.0) * (double)len;
          break;
        }
        case OpKind::Binary: {
          const int64_t len = op.n_out > 0 ? m.type(m.out(op, 0)).size() : 1;
          ns += (is_heavy_binary((BinaryOp)op.sub) ? 15.0 : 2.0) * (double)len;
          break;
        }
        case OpKind::Ternary: {
          const int64_t len = op.n_out > 0 ? m.type(m.out(op, 0)).size() : 1;
          ns += 3.0 * (double)len;
          break;
        }
        case OpKind::Reduce: {
          const int64_t len = op.n_in > 0 ? m.type(m.in(op, 0)).size() : 1;
          const bool lse = (ReduceOp)op.sub == ReduceOp::LogSumExp;
          ns += (lse ? 18.0 : 2.5) * (double)len;
          break;
        }
        case OpKind::DotRun: {
          const int64_t len = std::max<int64_t>(1, (int64_t)op.aux);
          ns += 2.5 * (double)len;
          break;
        }
        case OpKind::Gather:
        case OpKind::ScatterAdd:
        case OpKind::Broadcast:
        case OpKind::Concat: {
          const int64_t len = op.n_out > 0 ? m.type(m.out(op, 0)).size() : 1;
          ns += 2.0 * (double)len;
          break;
        }
        case OpKind::Cmp:
        case OpKind::Select:
        case OpKind::Cast:
        case OpKind::Extract:
        case OpKind::Insert:
        case OpKind::CheckIndex: {
          const int64_t len = op.n_out > 0 ? m.type(m.out(op, 0)).size() : 1;
          ns += 2.0 * (double)len;
          break;
        }
        case OpKind::Count_:
          refuse("invalid op kind");
          return ns;
      }
    }
    return ns;
  }
};

ParForAnalysis analyze_parfor_loop_impl(const Module& m,
                                        const std::vector<OpId>& def,
                                        OpId for_op) {
  ParForAnalysis res;
  if (!for_op.valid() || for_op.v >= m.num_ops()) {
    res.reason = "invalid op id";
    return res;
  }
  const Op op = m.op(for_op);
  if (op.kind != OpKind::For) {
    res.reason = "not a For op";
    return res;
  }
  if ((op.law & kForReverse) != 0) {
    res.reason = "reverse For loop";
    return res;
  }
  if (op.n_out != 0 || op.n_in != 2) {
    res.reason = "For loop has loop-carried values";
    return res;
  }
  const Region& body = m.region(op, 0);
  if (body.args.size() != 1) {
    res.reason = "For body has carried region args";
    return res;
  }
  int64_t lo = 0, hi = 0;
  if (!const_int_value(m, def, m.in(op, 0), &lo) ||
      !const_int_value(m, def, m.in(op, 1), &hi)) {
    res.reason = "For bounds are not compile-time constants";
    return res;
  }
  // Stan loop bounds are 32-bit ints. Holding to that range keeps the trip
  // count, the chunk partition and the row-window proof free of overflow.
  if (!fits_int32(lo) || !fits_int32(hi)) {
    res.reason = "For bounds are outside the 32-bit int range";
    return res;
  }
  if (hi < lo) {
    res.reason = "For trip count is zero";
    return res;
  }
  const int64_t trips = hi - lo + 1;
  if (trips < 2) {
    res.reason = "For trip count is less than 2";
    return res;
  }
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
  return res;
}

// Collects all outer ValueIds read inside `root` (not defined inside `root`).
void collect_outer_uses(const Module& m, RegionId root,
                        std::vector<ValueId>* outer_order) {
  std::unordered_set<uint32_t> local_defs;
  std::unordered_set<uint32_t> outer_seen;
  std::function<void(RegionId)> walk = [&](RegionId r) {
    const Region& reg = m.region(r);
    for (ValueId a : reg.args) local_defs.insert(a.v);
    for (OpId oi : reg.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        if (!local_defs.count(v.v) && outer_seen.insert(v.v).second)
          outer_order->push_back(v);
      }
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
      for (int k = 0; k < op.n_out; ++k) local_defs.insert(m.out(op, k).v);
    }
  };
  walk(root);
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
        fits_int32(k))
      return sub == BinaryOp::IAdd ? k : -k;
    if (sub == BinaryOp::IAdd && m.in(op, 1) == iv &&
        const_int_value(m, def, m.in(op, 0), &k) && fits_int32(k))
      return k;
  }
  return std::nullopt;
}

// A captured vector that the loop body reads only as v[iv + k], with every
// k a constant and every such element inside v on every trip, can go to
// each chunk as a window of the rows it reads. Then a chunk's runner
// zeroes, reads and returns adjoints for its own rows, and the chunks
// together cost O(trips) where whole captures cost O(chunks * length).
// Returns [kmin, kmax], or nothing when v must stay whole.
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
  std::function<void(RegionId)> walk = [&](RegionId r) {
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
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
    }
  };
  walk(for_.region_id(0));
  if (!ok || kmin > kmax) return std::nullopt;
  // analyze_parfor_loop and iv_offset keep lo, hi and every k in the
  // 32-bit range, so these sums cannot overflow int64_t.
  if (!fits_int32(lo) || !fits_int32(hi)) return std::nullopt;
  // Every trip's element must be in range, so that no index changes from
  // valid to invalid.
  if (lo + kmin < 0 || hi + kmax >= t.size()) return std::nullopt;
  return std::make_pair(kmin, kmax);
}

// Clones a For loop from parent `m` into a standalone child StanLirProgram
// taking (lo, hi, captured...) -> target delta (no explicit outputs,
// has_target = true, joint FwdBwd).
struct OutlinedLoop {
  std::shared_ptr<ParForSpec> spec;
  std::vector<ValueId> captured_vals;
  std::vector<bool> captured_active;
  bool any_compensated = false;
  bool has_effect = false;
};

OutlinedLoop build_outlined_child(const Module& m, const StageMap& stage,
                                  const std::vector<OpId>& def, OpId for_op,
                                  const ParForAnalysis& info, int64_t chunks) {
  OutlinedLoop out;
  const Op orig_for = m.op(for_op);
  const RegionId orig_body = orig_for.region_id(0);

  std::vector<ValueId> outer_vals;
  collect_outer_uses(m, orig_body, &outer_vals);

  auto cm = std::make_shared<Module>();
  cm->idata = m.idata;
  Builder b(*cm);
  const uint32_t child_fn = b.begin_function(FunctionRole::LogProb);
  auto add_val = [&](Type t) -> ValueId {
    const ValueId id{(uint32_t)cm->types.size()};
    cm->types.push_back(t);
    return id;
  };

  // Param 0: lo (scalar I32, inactive), Param 1: hi (scalar I32, inactive).
  const ValueId p_lo =
      b.param(Type::scalar(Elem::I32), /*static_var=*/false, /*active=*/false);
  const ValueId p_hi =
      b.param(Type::scalar(Elem::I32), /*static_var=*/false, /*active=*/false);

  std::vector<LiveIn> ins;
  ins.push_back(LiveIn{"parfor_lo", 1, false, false});
  ins.push_back(LiveIn{"parfor_hi", 1, false, false});

  std::unordered_map<uint32_t, ValueId> vmap;
  std::vector<int64_t> cap_at;
  // Per captured value: its row window [kmin, kmax], if it has one.
  std::vector<std::optional<std::pair<int64_t, int64_t>>> cap_rows;
  std::unordered_map<uint32_t, int64_t> rows_kmin;  // child param -> kmin
  const int64_t max_trips = ChunkPlan{info.hi - info.lo + 1, chunks}.longest();

  int64_t flat_at = 2;
  for (ValueId ov : outer_vals) {
    const OpId did = ov.v < def.size() ? def[ov.v] : OpId{};
    if (did.valid()) {
      const Op dop = m.op(did);
      if (dop.kind == OpKind::Const) {
        // Clone Const directly into child's pool.
        const Type t = m.type(ov);
        const int64_t sz = t.size();
        const uint32_t off = (uint32_t)cm->pool.size();
        cm->pool.insert(cm->pool.end(), m.pool.begin() + dop.aux,
                        m.pool.begin() + dop.aux + sz);
        const ValueId nv = add_val(t);
        Op nop = dop;
        nop.aux = off;
        nop.first_in = (uint32_t)cm->operands.size();
        nop.n_in = 0;
        nop.first_out = (uint32_t)cm->operands.size();
        nop.n_out = 1;
        cm->operands.push_back(nv);
        const OpId nid = cm->add_op(nop);
        cm->region(cm->functions[child_fn].body).ops.push_back(nid);
        vmap[ov.v] = nv;
        continue;
      }
      if (dop.kind == OpKind::Arg) {
        // Clone Arg directly into child's data_pool (zero per-eval copy!).
        const Type t = m.type(ov);
        const int64_t sz = t.size();
        const uint32_t off = (uint32_t)cm->data_pool.size();
        cm->data_pool.insert(cm->data_pool.end(), m.data_pool.begin() + dop.aux,
                             m.data_pool.begin() + dop.aux + sz);
        const ValueId nv = add_val(t);
        Op nop = dop;
        nop.aux = off;
        nop.first_in = (uint32_t)cm->operands.size();
        nop.n_in = 0;
        nop.first_out = (uint32_t)cm->operands.size();
        nop.n_out = 1;
        cm->operands.push_back(nv);
        const OpId nid = cm->add_op(nop);
        cm->region(cm->functions[child_fn].body).ops.push_back(nid);
        vmap[ov.v] = nv;
        continue;
      }
    }
    // Captured runtime value: pass as a parameter of the child function.
    const Type t = m.type(ov);
    const bool act = stage.active(ov);
    const bool svar = t.has(kStaticVar);
    Type pt = t;
    pt.flags &= (uint8_t)~kNeedsAdjoint;
    const auto rows = row_window(m, def, for_op, ov, info.lo, info.hi);
    if (rows) pt.dims[0] = (int32_t)(max_trips + rows->second - rows->first);
    const ValueId pv = b.param(pt, /*static_var=*/svar, /*active=*/act);
    vmap[ov.v] = pv;
    if (rows) rows_kmin[pv.v] = rows->first;
    out.captured_vals.push_back(ov);
    out.captured_active.push_back(act);
    cap_at.push_back(flat_at);
    cap_rows.push_back(rows);
    ins.push_back(LiveIn{"cap_" + std::to_string(out.captured_vals.size() - 1),
                         pt.size(), act, svar});
    flat_at += pt.size();
  }

  // The child's For body and induction variable, and a row window's slot
  // index: element iv + k of the parent vector is element
  // (iv - lo) + (k - kmin) of the chunk's window. These index ops go at
  // the start of the body, ahead of every use.
  const RegionId child_for_body{(uint32_t)cm->regions.size()};
  cm->regions.emplace_back();
  const ValueId orig_iv = m.region(orig_body).args[0];
  ValueId new_iv;
  {
    Type iv_t = m.type(orig_iv);
    iv_t.flags &= (uint8_t)~kNeedsAdjoint;
    new_iv = add_val(iv_t);
    vmap[orig_iv.v] = new_iv;
    cm->regions[child_for_body.v].args.push_back(new_iv);
  }
  std::vector<OpId> index_ops;
  std::unordered_map<int64_t, ValueId> slot_index;
  auto int_binary = [&](BinaryOp sub, ValueId a, ValueId c) {
    const ValueId y = add_val(Type::scalar(Elem::I32));
    Op op;
    op.kind = OpKind::Binary;
    op.sub = (uint16_t)sub;
    op.first_in = (uint32_t)cm->operands.size();
    op.n_in = 2;
    cm->operands.push_back(a);
    cm->operands.push_back(c);
    op.first_out = (uint32_t)cm->operands.size();
    op.n_out = 1;
    cm->operands.push_back(y);
    index_ops.push_back(cm->add_op(op));
    return y;
  };
  std::function<ValueId(int64_t)> slot_index_of = [&](int64_t d) -> ValueId {
    const auto it = slot_index.find(d);
    if (it != slot_index.end()) return it->second;
    ValueId y;
    if (d == 0) {
      y = int_binary(BinaryOp::ISub, new_iv, p_lo);
    } else {
      const ValueId base = slot_index_of(0);
      const ValueId k = add_val(Type::scalar(Elem::I32));
      Op cop;
      cop.kind = OpKind::Const;
      cop.aux = (uint32_t)cm->pool.size();
      cm->pool.push_back((double)d);
      cop.first_in = (uint32_t)cm->operands.size();
      cop.n_in = 0;
      cop.first_out = (uint32_t)cm->operands.size();
      cop.n_out = 1;
      cm->operands.push_back(k);
      index_ops.push_back(cm->add_op(cop));
      y = int_binary(BinaryOp::IAdd, base, k);
    }
    slot_index[d] = y;
    return y;
  };

  // Remap messages lazily so Reject / FatalError / CheckIndex stay valid.
  std::unordered_map<uint32_t, uint32_t> msg_map;
  auto clone_msg = [&](uint32_t old_idx) -> uint32_t {
    auto it = msg_map.find(old_idx);
    if (it != msg_map.end()) return it->second;
    const uint32_t ni = (uint32_t)cm->messages.size();
    cm->messages.push_back(m.messages[old_idx]);
    if (old_idx < m.message_specs.size()) {
      if (cm->message_specs.size() < ni) cm->message_specs.resize(ni);
      cm->message_specs.push_back(m.message_specs[old_idx]);
    }
    msg_map[old_idx] = ni;
    return ni;
  };

  auto map_val = [&](ValueId v) -> ValueId {
    auto it = vmap.find(v.v);
    if (it == vmap.end())
      throw std::logic_error("parfor outline: unmapped value");
    return it->second;
  };

  std::function<void(RegionId, RegionId)> clone_region_ops =
      [&](RegionId src_r, RegionId dst_r) {
        const Region& sreg = m.region(src_r);
        for (OpId oi : sreg.ops) {
          const Op sop = m.op(oi);
          Op nop = sop;

          // Map inputs; a row window's element is read at its slot index.
          std::optional<ValueId> slot;
          if (sop.kind == OpKind::Extract && sop.n_in == 2) {
            const auto kmin = rows_kmin.find(map_val(m.in(sop, 0)).v);
            if (kmin != rows_kmin.end()) {
              const auto k = iv_offset(m, def, orig_iv, m.in(sop, 1));
              if (!k) throw std::logic_error("parfor outline: row window");
              slot = slot_index_of(*k - kmin->second);
            }
          }
          nop.first_in = (uint32_t)cm->operands.size();
          nop.n_in = sop.n_in;
          for (int k = 0; k < sop.n_in; ++k)
            cm->operands.push_back(k == 1 && slot ? *slot
                                                  : map_val(m.in(sop, k)));

          // Allocate outputs.
          nop.first_out = (uint32_t)cm->operands.size();
          nop.n_out = sop.n_out;
          for (int k = 0; k < sop.n_out; ++k) {
            const ValueId old_y = m.out(sop, k);
            Type yt = m.type(old_y);
            yt.flags &= (uint8_t)~kNeedsAdjoint;
            const ValueId new_y = add_val(yt);
            vmap[old_y.v] = new_y;
            cm->operands.push_back(new_y);
          }

          // Remap aux/sub references to Module tables.
          if (sop.kind == OpKind::Const) {
            const Type t = m.type(m.out(sop, 0));
            const int64_t sz = t.size();
            const uint32_t off = (uint32_t)cm->pool.size();
            cm->pool.insert(cm->pool.end(), m.pool.begin() + sop.aux,
                            m.pool.begin() + sop.aux + sz);
            nop.aux = off;
          } else if (sop.kind == OpKind::Arg) {
            const Type t = m.type(m.out(sop, 0));
            const int64_t sz = t.size();
            const uint32_t off = (uint32_t)cm->data_pool.size();
            cm->data_pool.insert(cm->data_pool.end(),
                                 m.data_pool.begin() + sop.aux,
                                 m.data_pool.begin() + sop.aux + sz);
            nop.aux = off;
          } else if (sop.kind == OpKind::CallKernel) {
            const uint32_t sidx = (uint32_t)cm->sites.size();
            cm->sites.push_back(m.sites[sop.aux]);
            nop.aux = sidx;
          } else if (sop.kind == OpKind::Reject ||
                     sop.kind == OpKind::FatalError) {
            nop.aux = clone_msg(sop.aux);
            if (sop.flags & kEffect) out.has_effect = true;
          } else if (sop.kind == OpKind::CheckIndex) {
            if (sop.sub > 0) nop.sub = (uint16_t)(clone_msg(sop.sub - 1) + 1);
          } else if (sop.kind == OpKind::TargetAdd) {
            if (sop.flags & kCompensated) out.any_compensated = true;
          }

          // Clone nested regions (contiguous in cm->regions).
          if (sop.n_regions > 0) {
            const uint32_t first_r = (uint32_t)cm->regions.size();
            nop.first_region = first_r;
            nop.n_regions = sop.n_regions;
            for (int k = 0; k < sop.n_regions; ++k) {
              cm->regions.emplace_back();
            }
            for (int k = 0; k < sop.n_regions; ++k) {
              const RegionId sr = sop.region_id(k);
              const RegionId dr{first_r + (uint32_t)k};
              const Region& sub_src = m.region(sr);
              for (ValueId sa : sub_src.args) {
                Type at = m.type(sa);
                at.flags &= (uint8_t)~kNeedsAdjoint;
                const ValueId da = add_val(at);
                vmap[sa.v] = da;
                cm->regions[dr.v].args.push_back(da);
              }
              clone_region_ops(sr, dr);
            }
          } else {
            nop.first_region = 0;
            nop.n_regions = 0;
          }

          const OpId nid = cm->add_op(nop);
          cm->regions[dst_r.v].ops.push_back(nid);
        }
      };

  // Emit the For(p_lo, p_hi) loop in child_fn's body.
  clone_region_ops(orig_body, child_for_body);
  {
    auto& body_ops = cm->regions[child_for_body.v].ops;
    body_ops.insert(body_ops.begin(), index_ops.begin(), index_ops.end());
  }

  Op child_for;
  child_for.kind = OpKind::For;
  child_for.sub = 0;
  child_for.law = 0;
  child_for.flags = orig_for.flags;
  child_for.first_in = (uint32_t)cm->operands.size();
  child_for.n_in = 2;
  cm->operands.push_back(p_lo);
  cm->operands.push_back(p_hi);
  child_for.first_out = (uint32_t)cm->operands.size();
  child_for.n_out = 0;
  child_for.first_region = child_for_body.v;
  child_for.n_regions = 1;
  const OpId child_for_id = cm->add_op(child_for);
  cm->region(cm->functions[child_fn].body).ops.push_back(child_for_id);

  // Terminate child_fn body with empty Yield.
  b.set_results({});
  assert_function_valid(*cm, FuncId{child_fn}, IrStage::High,
                        "parfor_outline:high");

  // Compile child program ONCE: build_reverse_ad (joint FwdBwd) + lower_to_core
  // + compact_pool.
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
  assert_module_valid(*cm, IrStage::Core, "parfor_outline:core");
  prog->has_target = true;
  prog->has_effect = out.has_effect;
  prog->kind = ProgramKind::RegionMap;
  prog->ins = std::move(ins);
  prog->module = std::move(cm);

  out.spec = std::make_shared<ParForSpec>();
  out.spec->program = std::move(prog);
  out.spec->lo = info.lo;
  out.spec->hi = info.hi;
  out.spec->chunks = chunks;
  out.spec->work_ns = info.work_ns;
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
// Data-segmented OP_PAR_FOR for resetting-recurrence For loops
// ---------------------------------------------------------------------------

namespace {

using namespace ir;
using ir::Op;

constexpr int64_t kSegMaxDataElems = 32768;
constexpr int64_t kSegMaxDataSlotLen = 1024;
constexpr int64_t kSegMaxDataTableElems = 262144;
constexpr int64_t kSegMaxElemTrack = 4096;
constexpr int64_t kSegMaxCarried = 64;
constexpr int64_t kSegMaxWhileTrips = 256;
constexpr int64_t kSegMaxInnerForTrips = 4096;
constexpr int64_t kSegMaxTraceOps = 60'000'000;
constexpr int64_t kSegMaxOverlayBytes = 32 * 1024 * 1024;
constexpr int64_t kSegMinSegments = 2;
constexpr const char* kParForFallbackMsg =
    "\x01__STANLI_PARFOR_SPEC_FALLBACK__";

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

using DataVec = std::vector<double>;

bool data_vec_bits_equal(const DataVec& a, const DataVec& b) {
  if (a.size() != b.size()) return false;
  if (a.empty()) return true;
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

bool seg_as_int(double d, int64_t* out) {
  const auto n = ir::narrow<int64_t>(d);
  if (!n) return false;
  *out = *n;
  return true;
}

// Evaluates a pure High-stage scalar op using StanLIR's canonical semantics
// (`ir::unary_value` / `ir::binary_value`, which delegate integer ops to
// `int_arith.hpp` and transcendentals to the canonical runtime/block_math
// implementations). Returns false when the op is unsupported or throws.
bool eval_data_unary(UnaryOp u, uint32_t aux, double a, double* y) {
  if (u >= UnaryOp::Count_) return false;
  try {
    *y = ir::unary_value(u, aux, a);
    return true;
  } catch (...) {
    return false;
  }
}

bool eval_data_binary(BinaryOp b, double a, double c, double* y) {
  if (b >= BinaryOp::Count_) return false;
  try {
    *y = ir::binary_value(b, a, c);
    return true;
  } catch (...) {
    return false;
  }
}

bool eval_data_cmp(CmpOp c, double a, double b) {
  switch (c) {
    case CmpOp::Lt:
      return a < b;
    case CmpOp::Le:
      return a <= b;
    case CmpOp::Gt:
      return a > b;
    case CmpOp::Ge:
      return a >= b;
    case CmpOp::Eq:
      return a == b;
    case CmpOp::Ne:
      return a != b;
    case CmpOp::Count_:
      return false;
  }
  return false;
}

bool eval_data_flat_index(const Module& m, const Op& op, int first, int count,
                          const Type& t,
                          const std::function<const DataVec*(ValueId)>& get,
                          int64_t* out_idx) {
  const int64_t size = t.size();
  if (count == 1 && t.rank != 1 && m.type(m.in(op, first)).size() == 1) {
    const DataVec* iv = get(m.in(op, first));
    if (!iv || iv->size() != 1) return false;
    int64_t idx = 0;
    if (!seg_as_int((*iv)[0], &idx) || idx < 0 || idx >= size) return false;
    *out_idx = idx;
    return true;
  }
  if (count != t.rank) return false;
  int64_t flat = 0, stride = 1;
  for (int j = 0; j < count; ++j) {
    const DataVec* iv = get(m.in(op, first + j));
    if (!iv || iv->size() != 1) return false;
    int64_t idx = 0;
    if (!seg_as_int((*iv)[0], &idx) || idx < 0 || idx >= t.dims[(size_t)j])
      return false;
    flat += idx * stride;
    stride *= t.dims[(size_t)j];
  }
  *out_idx = flat;
  return true;
}

bool eval_data_const_or_arg(const Module& m, const Op& op, DataVec* out) {
  const Type t = m.type(m.out(op, 0));
  const int64_t sz = t.size();
  if (sz < 0 || sz > kSegMaxDataElems) return false;
  if (op.kind == OpKind::Const) {
    if (op.aux + (size_t)sz > m.pool.size()) return false;
    out->assign(m.pool.begin() + op.aux, m.pool.begin() + op.aux + sz);
    return true;
  }
  if (op.kind == OpKind::Arg) {
    if (op.aux + (size_t)sz > m.data_pool.size()) return false;
    out->assign(m.data_pool.begin() + op.aux,
                m.data_pool.begin() + op.aux + sz);
    return true;
  }
  return false;
}

bool eval_data_pure_op(const Module& m, const Op& op,
                       const std::function<const DataVec*(ValueId)>& get,
                       DataVec* out) {
  const int64_t out_sz = op.n_out > 0 ? m.type(m.out(op, 0)).size() : 0;
  if (out_sz < 0 || out_sz > kSegMaxDataElems) return false;
  switch (op.kind) {
    case OpKind::Const:
    case OpKind::Arg:
      return eval_data_const_or_arg(m, op, out);
    case OpKind::Copy:
    case OpKind::Reshape: {
      const DataVec* a = get(m.in(op, 0));
      if (!a || (int64_t)a->size() != out_sz) return false;
      *out = *a;
      return true;
    }
    case OpKind::Broadcast: {
      const DataVec* a = get(m.in(op, 0));
      if (!a || a->size() != 1) return false;
      out->assign((size_t)out_sz, (*a)[0]);
      return true;
    }
    case OpKind::Cast: {
      const DataVec* a = get(m.in(op, 0));
      if (!a || (int64_t)a->size() != out_sz) return false;
      out->resize((size_t)out_sz);
      const auto cop = (CastOp)op.sub;
      for (int64_t i = 0; i < out_sz; ++i) {
        const double v = (*a)[(size_t)i];
        if (cop == CastOp::ToF64) {
          (*out)[(size_t)i] = v;
        } else if (cop == CastOp::ToI32) {
          if (!std::isfinite(v) || v < std::numeric_limits<int32_t>::min() ||
              v > std::numeric_limits<int32_t>::max())
            return false;
          (*out)[(size_t)i] = (double)(int32_t)v;
        } else if (cop == CastOp::ToI1) {
          (*out)[(size_t)i] = v != 0.0 ? 1.0 : 0.0;
        } else {
          return false;
        }
      }
      return true;
    }
    case OpKind::CheckIndex: {
      const DataVec* a = get(m.in(op, 0));
      if (!a || a->size() != 1) return false;
      *out = *a;
      return true;
    }
    case OpKind::Unary: {
      const DataVec* a = get(m.in(op, 0));
      if (!a || (int64_t)a->size() != out_sz) return false;
      out->resize((size_t)out_sz);
      const auto uop = (UnaryOp)op.sub;
      for (int64_t i = 0; i < out_sz; ++i) {
        if (!eval_data_unary(uop, op.aux, (*a)[(size_t)i], &(*out)[(size_t)i]))
          return false;
      }
      return true;
    }
    case OpKind::Binary: {
      const DataVec* a = get(m.in(op, 0));
      const DataVec* b = get(m.in(op, 1));
      if (!a || !b) return false;
      const int64_t la = (int64_t)a->size(), lb = (int64_t)b->size();
      if ((la != out_sz && la != 1) || (lb != out_sz && lb != 1)) return false;
      out->resize((size_t)out_sz);
      for (int64_t i = 0; i < out_sz; ++i) {
        if (!eval_data_binary((BinaryOp)op.sub, (*a)[la == 1 ? 0 : (size_t)i],
                              (*b)[lb == 1 ? 0 : (size_t)i],
                              &(*out)[(size_t)i]))
          return false;
      }
      return true;
    }
    case OpKind::Ternary: {
      if ((TernaryOp)op.sub != TernaryOp::Fma) return false;
      const DataVec* a = get(m.in(op, 0));
      const DataVec* b = get(m.in(op, 1));
      const DataVec* c = get(m.in(op, 2));
      if (!a || !b || !c) return false;
      const int64_t la = (int64_t)a->size(), lb = (int64_t)b->size(),
                    lc = (int64_t)c->size();
      if ((la != out_sz && la != 1) || (lb != out_sz && lb != 1) ||
          (lc != out_sz && lc != 1))
        return false;
      out->resize((size_t)out_sz);
      for (int64_t i = 0; i < out_sz; ++i) {
        double av = (*a)[la == 1 ? 0 : (size_t)i];
        double bv = (*b)[lb == 1 ? 0 : (size_t)i];
        double cv = (*c)[lc == 1 ? 0 : (size_t)i];
        if ((op.aux & kFmaContracted) != 0) {
          if (op.aux & kFmaNegProduct) av = -av;
          if (op.aux & kFmaNegAddend) cv = -cv;
          (*out)[(size_t)i] = ir::contracted_fma(av, bv, cv);
        } else {
          (*out)[(size_t)i] = std::fma(av, bv, cv);
        }
      }
      return true;
    }
    case OpKind::Cmp: {
      const DataVec* a = get(m.in(op, 0));
      const DataVec* b = get(m.in(op, 1));
      if (!a || !b) return false;
      const int64_t la = (int64_t)a->size(), lb = (int64_t)b->size();
      if ((la != out_sz && la != 1) || (lb != out_sz && lb != 1)) return false;
      out->resize((size_t)out_sz);
      for (int64_t i = 0; i < out_sz; ++i) {
        (*out)[(size_t)i] =
            eval_data_cmp((CmpOp)op.sub, (*a)[la == 1 ? 0 : (size_t)i],
                          (*b)[lb == 1 ? 0 : (size_t)i])
                ? 1.0
                : 0.0;
      }
      return true;
    }
    case OpKind::Select: {
      const DataVec* c = get(m.in(op, 0));
      const DataVec* a = get(m.in(op, 1));
      const DataVec* b = get(m.in(op, 2));
      if (!c || !a || !b) return false;
      const int64_t lc = (int64_t)c->size(), la = (int64_t)a->size(),
                    lb = (int64_t)b->size();
      if ((lc != out_sz && lc != 1) || (la != out_sz && la != 1) ||
          (lb != out_sz && lb != 1))
        return false;
      out->resize((size_t)out_sz);
      for (int64_t i = 0; i < out_sz; ++i) {
        (*out)[(size_t)i] = (*c)[lc == 1 ? 0 : (size_t)i] != 0.0
                                ? (*a)[la == 1 ? 0 : (size_t)i]
                                : (*b)[lb == 1 ? 0 : (size_t)i];
      }
      return true;
    }
    case OpKind::Extract: {
      const DataVec* x = get(m.in(op, 0));
      if (!x) return false;
      int64_t flat = 0;
      if (!eval_data_flat_index(m, op, 1, op.n_in - 1, m.type(m.in(op, 0)), get,
                                &flat))
        return false;
      if (flat < 0 || flat >= (int64_t)x->size()) return false;
      out->assign(1, (*x)[(size_t)flat]);
      return true;
    }
    case OpKind::Gather: {
      const DataVec* x = get(m.in(op, 0));
      const DataVec* idx = get(m.in(op, 1));
      if (!x || !idx) return false;
      const int64_t xs = (int64_t)x->size();
      if (op.law & kGatherRun) {
        if (idx->size() != 1) return false;
        int64_t start = 0;
        if (!seg_as_int((*idx)[0], &start) || start < 0 || start + out_sz > xs)
          return false;
        out->resize((size_t)out_sz);
        for (int64_t i = 0; i < out_sz; ++i)
          (*out)[(size_t)i] = (*x)[(size_t)(start + i)];
        return true;
      }
      if ((int64_t)idx->size() != out_sz) return false;
      out->resize((size_t)out_sz);
      for (int64_t i = 0; i < out_sz; ++i) {
        int64_t at = 0;
        if (!seg_as_int((*idx)[(size_t)i], &at) || at < 0 || at >= xs)
          return false;
        (*out)[(size_t)i] = (*x)[(size_t)at];
      }
      return true;
    }
    case OpKind::Insert: {
      const DataVec* x = get(m.in(op, 0));
      const DataVec* v = get(m.in(op, op.n_in - 1));
      if (!x || !v || (int64_t)x->size() != out_sz) return false;
      *out = *x;
      const int n_idx = op.n_in - 2;
      if (op.law & kInsertRun) {
        const DataVec* s = get(m.in(op, 1));
        if (!s || s->size() != 1) return false;
        int64_t start = 0;
        if (!seg_as_int((*s)[0], &start) || start < 0 ||
            start + (int64_t)v->size() > out_sz)
          return false;
        for (size_t k = 0; k < v->size(); ++k)
          (*out)[(size_t)start + k] = (*v)[k];
        return true;
      }
      if (n_idx == 1 && m.type(m.in(op, 1)).rank >= 1) {
        const DataVec* idx = get(m.in(op, 1));
        if (!idx) return false;
        const size_t n = idx->size();
        if (v->size() != n && v->size() != 1) return false;
        for (size_t k = 0; k < n; ++k) {
          int64_t at = 0;
          if (!seg_as_int((*idx)[k], &at) || at < 0 || at >= out_sz)
            return false;
          (*out)[(size_t)at] = (*v)[v->size() == 1 ? 0 : k];
        }
        return true;
      }
      int64_t flat = 0;
      if (!eval_data_flat_index(m, op, 1, n_idx, m.type(m.in(op, 0)), get,
                                &flat))
        return false;
      if (v->size() != 1 || flat < 0 || flat >= out_sz) return false;
      (*out)[(size_t)flat] = (*v)[0];
      return true;
    }
    case OpKind::Concat: {
      out->clear();
      out->reserve((size_t)out_sz);
      for (int k = 0; k < op.n_in; ++k) {
        const DataVec* p = get(m.in(op, k));
        if (!p) return false;
        out->insert(out->end(), p->begin(), p->end());
      }
      return (int64_t)out->size() == out_sz;
    }
    case OpKind::Reduce: {
      const DataVec* x = get(m.in(op, 0));
      if (!x) return false;
      const auto rop = (ReduceOp)op.sub;
      if (rop == ReduceOp::Sum) {
        out->assign(
            1, sum_grouped(x->data(), (int64_t)x->size(), (SumGrouping)op.law));
        return true;
      }
      if (x->empty()) return false;
      if (rop == ReduceOp::Max || rop == ReduceOp::Min) {
        out->assign(1, ir::extremum_value(x->data(), (int64_t)x->size(),
                                          rop == ReduceOp::Max,
                                          op.law == kExtremaPropagateNan));
        return true;
      }
      return false;
    }
    default:
      return false;
  }
}

// Check if two ValueIds denote the exact same index expression inside a body.
bool same_index_expr(const Module& m, const std::vector<OpId>& def, ValueId a,
                     ValueId b) {
  if (a == b) return true;
  auto unwrap = [&](ValueId v) -> ValueId {
    for (int g = 0; g < 4 && v.v < def.size() && def[v.v].valid(); ++g) {
      const Op op = m.op(def[v.v]);
      if (op.kind == OpKind::CheckIndex && op.n_in == 1)
        v = m.in(op, 0);
      else if (op.kind == OpKind::Copy && op.n_in == 1)
        v = m.in(op, 0);
      else
        break;
    }
    return v;
  };
  a = unwrap(a);
  b = unwrap(b);
  if (a == b) return true;
  int64_t ca = 0, cb = 0;
  if (const_int_value(m, def, a, &ca) && const_int_value(m, def, b, &cb))
    return ca == cb;
  return false;
}

// Rewrites proven SumOnly scatter-add carried slots (`arr[idx] += delta` with
// `sum(arr)` as sole external consumer of `arr`).
struct ScatterSumPlan {
  int slot = -1;
  OpId sum_op{};      // CallKernel(OP_SUM_VEC) consuming for_op's out[slot]
  ValueId sum_out{};  // output of sum_op
  bool sum_only_tadd = false;  // true iff sum_out feeds only TargetAdd
  OpId sole_tadd_op{};         // when sum_only_tadd
  std::unordered_set<uint32_t> drop_extracts;
  std::unordered_set<uint32_t> drop_adds;
  std::unordered_map<uint32_t, ValueId> insert_to_delta;
  std::unordered_map<uint32_t, std::vector<uint8_t>> drop_if_outs;
  std::unordered_map<uint32_t, std::vector<uint8_t>> drop_for_slots;
  std::unordered_set<uint32_t> carrier_vals;
  std::unordered_set<uint32_t> insert_ops;
};

bool is_all_zero_const(const Module& m, const std::vector<OpId>& def,
                       ValueId v) {
  if (!v.valid() || v.v >= def.size() || !def[v.v].valid()) return false;
  const Op op = m.op(def[v.v]);
  if (op.kind == OpKind::Broadcast && op.n_in == 1)
    return is_all_zero_const(m, def, m.in(op, 0));
  if (op.kind != OpKind::Const) return false;
  const int64_t sz = m.type(v).size();
  if (sz <= 0 || op.aux + (size_t)sz > m.pool.size()) return false;
  for (int64_t i = 0; i < sz; ++i)
    if (m.pool[op.aux + (size_t)i] != 0.0) return false;
  return true;
}

// Builds a use list (value -> list of (OpId, input_index)) for live ops
// reachable from function `fn_idx`'s body (Module::ops may retain unlinked
// dead ops from earlier passes).
std::vector<std::vector<std::pair<OpId, int>>> build_use_list(const Module& m,
                                                              uint32_t fn_idx) {
  std::vector<std::vector<std::pair<OpId, int>>> uses(m.types.size());
  if (fn_idx >= m.functions.size()) return uses;
  std::function<void(RegionId)> walk = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        if (v.valid() && v.v < uses.size()) uses[v.v].push_back({oi, k});
      }
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
    }
  };
  walk(m.functions[fn_idx].body);
  // Count Function::results as live uses so exported values are never dropped
  // or treated as sole-use.
  for (ValueId rv : m.functions[fn_idx].results) {
    if (rv.valid() && rv.v < uses.size()) uses[rv.v].push_back({OpId{}, -1});
  }
  return uses;
}

// Verifies `op_id` is a direct sibling in `parent_r` executed unconditionally
// after `for_op` (no intervening branches/throws between `for_op` and
// `target`).
bool is_unconditional_sibling_after(const Module& m, RegionId parent_r,
                                    OpId for_op, OpId target) {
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

bool analyze_scatter_sum_slot(
    const Module& m, const std::vector<OpId>& def,
    const std::vector<std::vector<std::pair<OpId, int>>>& uses,
    RegionId parent_r, OpId for_op, int64_t lo, int64_t hi, int slot,
    ScatterSumPlan* plan) {
  *plan = ScatterSumPlan{};
  plan->slot = slot;
  const Op fop = m.op(for_op);
  const ValueId init_v = m.in(fop, 2 + slot);
  const ValueId out_v = m.out(fop, slot);
  const Type t = m.type(out_v);
  if (t.rank != 1 || t.elem != Elem::F64 || t.size() < 2) return false;
  if (!is_all_zero_const(m, def, init_v)) return false;

  // Sole external consumer must be OP_SUM_VEC(out_v) -> scalar F64 in the
  // exact same unconditional straight-line block right after `for_op`.
  if (out_v.v >= uses.size() || uses[out_v.v].size() != 1) return false;
  const auto [sum_oi, sum_in] = uses[out_v.v][0];
  if (!sum_oi.valid() || sum_in != 0) return false;
  if (!is_unconditional_sibling_after(m, parent_r, for_op, sum_oi))
    return false;
  const Op sum_op = m.op(sum_oi);
  if (sum_op.kind != OpKind::CallKernel || sum_op.n_in != 1 ||
      sum_op.n_out != 1 || sum_op.aux >= m.sites.size())
    return false;
  const KernelSite& s = m.sites[sum_op.aux];
  if (s.opcode != OP_SUM_VEC || s.out_len != 1) return false;
  plan->sum_op = sum_oi;
  plan->sum_out = m.out(sum_op, 0);
  if (plan->sum_out.v < uses.size() && uses[plan->sum_out.v].size() == 1) {
    const auto [tu_oi, tu_in] = uses[plan->sum_out.v][0];
    if (tu_oi.valid() && tu_in == 0 && m.op(tu_oi).kind == OpKind::TargetAdd &&
        is_unconditional_sibling_after(m, parent_r, sum_oi, tu_oi)) {
      plan->sum_only_tadd = true;
      plan->sole_tadd_op = tu_oi;
    }
  }

  // Track which values inside the For body carry this scatter array.
  const RegionId body_r = fop.region_id(0);
  plan->carrier_vals.insert(m.region(body_r).args[1 + (size_t)slot].v);

  // Map every RegionId to its enclosing op (If/For) and arm index.
  struct Owner {
    OpId op{};
    int arm = -1;
  };
  std::unordered_map<uint32_t, Owner> reg_owner;
  std::unordered_set<uint32_t> body_ops;
  std::function<void(RegionId)> index_regs = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      body_ops.insert(oi.v);
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) {
        reg_owner[op.region_id(k).v] = {oi, k};
        index_regs(op.region_id(k));
      }
    }
  };
  reg_owner[body_r.v] = {for_op, 0};
  index_regs(body_r);

  // Record which region each op lives in.
  std::unordered_map<uint32_t, RegionId> op_region;
  std::function<void(RegionId)> index_op_reg = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      op_region[oi.v] = r;
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) index_op_reg(op.region_id(k));
    }
  };
  index_op_reg(body_r);

  // Fixed-point propagate carrier_vals through Insert, If Yield, and For.
  bool changed = true;
  while (changed) {
    changed = false;
    const std::vector<uint32_t> cur(plan->carrier_vals.begin(),
                                    plan->carrier_vals.end());
    for (uint32_t cv : cur) {
      if (cv >= uses.size()) continue;
      for (const auto& [uoi, idx] : uses[cv]) {
        if (!body_ops.count(uoi.v)) return false;
        const Op u = m.op(uoi);
        if (u.kind == OpKind::Insert && idx == 0) {
          const ValueId y = m.out(u, 0);
          if (plan->carrier_vals.insert(y.v).second) changed = true;
        } else if (u.kind == OpKind::Extract && idx == 0) {
          // Allowed only if matched as old + delta below.
        } else if (u.kind == OpKind::Yield) {
          const auto it = reg_owner.find(op_region[uoi.v].v);
          if (it == reg_owner.end()) return false;
          const Op owner = m.op(it->second.op);
          if (owner.kind == OpKind::If) {
            if (idx < 0 || idx >= owner.n_out) return false;
            const ValueId y = m.out(owner, idx);
            if (plan->carrier_vals.insert(y.v).second) changed = true;
            auto& dv = plan->drop_if_outs[it->second.op.v];
            if (dv.empty()) dv.assign((size_t)owner.n_out, 0);
            dv[(size_t)idx] = 1;
          } else if (owner.kind == OpKind::For) {
            if (it->second.op != for_op) {
              if (idx < 0 || idx >= owner.n_out) return false;
              const ValueId y = m.out(owner, idx);
              const ValueId a = m.region(owner, 0).args[1 + (size_t)idx];
              if (plan->carrier_vals.insert(y.v).second) changed = true;
              if (plan->carrier_vals.insert(a.v).second) changed = true;
              auto& dv = plan->drop_for_slots[it->second.op.v];
              if (dv.empty()) dv.assign((size_t)owner.n_out, 0);
              dv[(size_t)idx] = 1;
            } else if (idx != slot) {
              return false;
            }
          } else {
            return false;
          }
        } else if (u.kind == OpKind::For && idx >= 2) {
          const int sidx = idx - 2;
          if (sidx >= u.n_out) return false;
          const ValueId y = m.out(u, sidx);
          const ValueId a = m.region(u, 0).args[1 + (size_t)sidx];
          if (plan->carrier_vals.insert(y.v).second) changed = true;
          if (plan->carrier_vals.insert(a.v).second) changed = true;
          auto& dv = plan->drop_for_slots[uoi.v];
          if (dv.empty()) dv.assign((size_t)u.n_out, 0);
          dv[(size_t)sidx] = 1;
        } else {
          return false;
        }
      }
    }
  }

  // Verify every If output marked dropped is yielded from carrier_vals in BOTH
  // arms (no mixing with non-carrier arrays!).
  for (const auto& [if_id, dv] : plan->drop_if_outs) {
    const Op iop = m.op(OpId{if_id});
    for (int arm = 0; arm < 2; ++arm) {
      const Region& ar = m.region(iop, arm);
      if (ar.ops.empty()) return false;
      const Op yop = m.op(ar.ops.back());
      if (yop.kind != OpKind::Yield || yop.n_in != iop.n_out) return false;
      for (int k = 0; k < iop.n_out; ++k) {
        if (dv[(size_t)k] && !plan->carrier_vals.count(m.in(yop, k).v))
          return false;
      }
    }
  }
  // Verify every inner For slot marked dropped enters from carrier_vals and
  // yields carrier_vals.
  for (const auto& [fid, dv] : plan->drop_for_slots) {
    const Op iop = m.op(OpId{fid});
    const Region& br = m.region(iop, 0);
    if (br.ops.empty()) return false;
    const Op yop = m.op(br.ops.back());
    if (yop.kind != OpKind::Yield || yop.n_in != iop.n_out) return false;
    for (int k = 0; k < iop.n_out; ++k) {
      if (dv[(size_t)k] && (!plan->carrier_vals.count(m.in(iop, 2 + k).v) ||
                            !plan->carrier_vals.count(m.in(yop, k).v)))
        return false;
    }
  }

  // Verify every Insert / Extract on carrier_vals is `arr[idx] += delta` along
  // a SINGLE linear update chain (no forked/branching carrier versions, exact
  // Extract base == Insert base). Concrete in-bounds & write-once index
  // uniqueness across all executed iterations `[lo, hi]` is proved by
  // `SegTracer` (so `if`-guarded and data-computed indices are exact, while
  // out-of-bounds, unknown, or duplicate indices are refused).
  (void)lo;
  (void)hi;
  bool found_insert = false;
  for (uint32_t cv : plan->carrier_vals) {
    if (cv >= uses.size()) continue;
    for (const auto& [uoi, idx] : uses[cv]) {
      if (!uoi.valid()) return false;
      const Op u = m.op(uoi);
      if (u.kind == OpKind::Extract && idx == 0) {
        if (u.n_in != 2) return false;
        const ValueId old_v = m.out(u, 0);
        if (old_v.v >= uses.size() || uses[old_v.v].size() != 1) return false;
        const auto [add_oi, add_in] = uses[old_v.v][0];
        if (!add_oi.valid()) return false;
        const Op add_op = m.op(add_oi);
        if (add_op.kind != OpKind::Binary ||
            (BinaryOp)add_op.sub != BinaryOp::Add)
          return false;
        const ValueId sum_v = m.out(add_op, 0);
        if (sum_v.v >= uses.size() || uses[sum_v.v].size() != 1) return false;
        const auto [ins_oi, ins_in] = uses[sum_v.v][0];
        if (!ins_oi.valid()) return false;
        const Op ins_op = m.op(ins_oi);
        if (ins_op.kind != OpKind::Insert || ins_in != 2 || ins_op.n_in != 3 ||
            (ins_op.law & kInsertRun) != 0)
          return false;
        if (m.in(ins_op, 0).v != cv) return false;
        if (!same_index_expr(m, def, m.in(u, 1), m.in(ins_op, 1))) return false;
        const ValueId delta = m.in(add_op, 1 - add_in);
        if (plan->carrier_vals.count(delta.v)) return false;
        plan->drop_extracts.insert(uoi.v);
        plan->drop_adds.insert(add_oi.v);
        plan->insert_to_delta[ins_oi.v] = delta;
        plan->insert_ops.insert(ins_oi.v);
      } else if (u.kind == OpKind::Insert && idx == 0) {
        found_insert = true;
      } else if (u.kind == OpKind::Yield ||
                 (u.kind == OpKind::For && idx >= 2)) {
        // Checked for mutual exclusion below.
      }
    }
  }
  if (!found_insert) return false;
  // Every Insert on carrier_vals must have been matched above.
  for (uint32_t cv : plan->carrier_vals) {
    if (cv >= uses.size()) continue;
    for (const auto& [uoi, idx] : uses[cv]) {
      if (!uoi.valid()) continue;
      const Op u = m.op(uoi);
      if (u.kind == OpKind::Insert && idx == 0 &&
          !plan->insert_to_delta.count(uoi.v))
        return false;
    }
  }
  // Ensure no carrier version forks across multiple live forward uses
  // (`Insert`, `For`, or `Yield`). Two forward uses of the same `cv` are
  // allowed ONLY when they live in opposite arms (0 vs 1) of an enclosing If.
  auto region_chain = [&](RegionId r) {
    std::vector<std::pair<uint32_t, int>> chain;
    uint32_t cur = r.v;
    for (int depth = 0; depth < 256; ++depth) {
      auto it = reg_owner.find(cur);
      if (it == reg_owner.end()) break;
      chain.push_back({it->second.op.v, it->second.arm});
      if (cur == body_r.v) break;
      auto op_r = op_region.find(it->second.op.v);
      if (op_r == op_region.end()) break;
      cur = op_r->second.v;
    }
    return chain;
  };
  auto mutually_exclusive = [&](RegionId r1, RegionId r2) -> bool {
    if (r1 == r2) return false;
    const auto c1 = region_chain(r1);
    const auto c2 = region_chain(r2);
    for (const auto& [op1, arm1] : c1) {
      for (const auto& [op2, arm2] : c2) {
        if (op1 == op2 && arm1 != arm2 && m.op(OpId{op1}).kind == OpKind::If)
          return true;
      }
    }
    return false;
  };
  for (uint32_t cv : plan->carrier_vals) {
    if (cv >= uses.size()) continue;
    std::vector<RegionId> fwd_regs;
    for (const auto& [uoi, idx] : uses[cv]) {
      if (!uoi.valid()) continue;
      const Op u = m.op(uoi);
      if ((u.kind == OpKind::Insert && idx == 0) ||
          (u.kind == OpKind::For && idx >= 2) || u.kind == OpKind::Yield) {
        fwd_regs.push_back(op_region[uoi.v]);
      }
    }
    for (size_t i = 0; i < fwd_regs.size(); ++i) {
      for (size_t j = i + 1; j < fwd_regs.size(); ++j) {
        if (!mutually_exclusive(fwd_regs[i], fwd_regs[j])) return false;
      }
    }
  }
  return true;
}

// Per-element tracking state for one carried slot during abstract trace.
struct SlotTrack {
  int64_t len = 1;
  bool elem_tracked = false;  // true iff len in [1, kSegMaxElemTrack]
  size_t bits_size() const { return elem_tracked ? (size_t)len : 1; }
};

struct OverlayRef {
  int slot = -1;
  std::vector<uint8_t> written;  // elements definitely overwritten since entry
};

struct LocalMaskRef {
  int copy_slot = -1;
  std::vector<uint8_t> is_nan;  // 1 => element is provably NaN
  std::vector<uint8_t> copied;  // 1 => element equals entry copy_slot[e]
};

struct SymVal {
  enum Kind : uint8_t { Unknown, KnownData, Overlay, LocalMask };
  Kind kind = Unknown;
  DataVec data;
  int overlay_id = -1;  // index into tracer's overlay pool
  int mask_id = -1;     // index into tracer's local_masks pool
};

struct SegIterInfo {
  bool ok = false;
  bool has_effect = false;
  std::string reason;
  std::vector<std::vector<uint8_t>> rbw;     // [slot][elem]
  std::vector<std::vector<uint8_t>> write;   // [slot][elem]
  std::vector<std::vector<uint8_t>> killed;  // [slot][elem]
  // Known data state at ENTRY of this iteration (empty when not KnownData).
  std::vector<std::optional<DataVec>> entry_data;
  // Known data state at EXIT of this iteration (empty when not KnownData).
  std::vector<std::optional<DataVec>> exit_data;
  // True if br.args[1+k] was seeded as KnownData (so reads were folded).
  std::vector<uint8_t> seeded_as_data;
};

struct SegTracer {
  const Module& m;
  const StageMap& stage;
  const std::vector<OpId>& def;
  const std::vector<SlotTrack>& tracks;
  const std::vector<uint8_t>& is_scatter_sum;
  int K = 0;

  std::vector<OverlayRef> overlays;
  std::vector<LocalMaskRef> local_masks;
  // Flat value-indexed symbol tables with dirty-list rollback (avoids
  // per-iteration unordered_map hashing on large bodies).
  std::vector<SymVal> outer_cache;
  std::vector<uint8_t> outer_present;
  std::vector<SymVal> cur_sym;
  std::vector<uint8_t> cur_present;
  std::vector<uint32_t> cur_dirty;
  std::vector<uint32_t> cur_marks;
  // Current iteration's per-slot bitsets.
  std::vector<std::vector<uint8_t>> rbw;
  std::vector<std::vector<uint8_t>> write;
  std::vector<std::vector<uint8_t>> killed;
  // Slots whose Overlay was read inside a skipped IEEE `isnan(x)` hole-fill
  // branch (must be initialized from prologue output `prol_k`).
  std::vector<uint8_t> nan_guard_slots;
  // If ops whose `then` arm was skipped under the speculative hole-fill guard
  // (replaced with a runtime fallback sentinel in the outlined child).
  std::unordered_set<uint32_t> spec_nan_guard_ifs;
  // Maps each speculative hole-fill If op id to its read Overlay slot.
  std::unordered_map<uint32_t, int> spec_nan_guard_src_slot;
  bool has_effect = false;
  bool ok = true;
  std::string reason;

  void ensure_sym_capacity() {
    const size_t nv = m.types.size();
    if (outer_cache.size() < nv) {
      outer_cache.resize(nv);
      outer_present.resize(nv, 0);
      cur_sym.resize(nv);
      cur_present.resize(nv, 0);
    }
  }

  void set_sym(uint32_t v, SymVal sv) {
    if (v >= cur_sym.size()) ensure_sym_capacity();
    if (!cur_present[v]) {
      cur_present[v] = 1;
      cur_dirty.push_back(v);
    }
    cur_sym[v] = std::move(sv);
  }

  void clear_sym() {
    for (uint32_t v : cur_dirty) {
      cur_present[v] = 0;
      cur_sym[v] = SymVal{};
    }
    cur_dirty.clear();
  }

  bool in_nan_guard_ = false;
  const std::vector<OpId>* cur_region_ops_ = nullptr;
  size_t cur_op_pos_ = 0;
  ValueId approved_nan_bool_{};
  int64_t trace_ops_ = 0;
  int64_t max_trace_ops_ = kSegMaxTraceOps;
  bool track_scatter_indices_ = false;
  std::vector<uint8_t> scatter_has_last_idx_;
  std::vector<int64_t> scatter_last_idx_;
  int64_t overlay_bytes_ = 0;
  int64_t local_mask_bytes_ = 0;

  static int64_t overlay_byte_cost(const OverlayRef& ov) {
    return (int64_t)sizeof(OverlayRef) + (int64_t)ov.written.size();
  }

  static int64_t local_mask_byte_cost(const LocalMaskRef& lm) {
    return (int64_t)sizeof(LocalMaskRef) + (int64_t)lm.is_nan.size() +
           (int64_t)lm.copied.size();
  }

  int new_overlay(int slot, std::vector<uint8_t> w) {
    const int64_t add = (int64_t)sizeof(OverlayRef) + (int64_t)w.size();
    if (add > kSegMaxOverlayBytes - (overlay_bytes_ + local_mask_bytes_)) {
      fail("staging overlay mask memory budget exceeded");
      return -1;
    }
    overlay_bytes_ += add;
    const int id = (int)overlays.size();
    overlays.push_back({slot, std::move(w)});
    return id;
  }

  int new_local_mask(int copy_slot, std::vector<uint8_t> is_nan,
                     std::vector<uint8_t> copied) {
    const int64_t add = (int64_t)sizeof(LocalMaskRef) + (int64_t)is_nan.size() +
                        (int64_t)copied.size();
    if (add > kSegMaxOverlayBytes - (overlay_bytes_ + local_mask_bytes_)) {
      fail("staging overlay mask memory budget exceeded");
      return -1;
    }
    local_mask_bytes_ += add;
    const int id = (int)local_masks.size();
    local_masks.push_back({copy_slot, std::move(is_nan), std::move(copied)});
    return id;
  }

  void compact_symvals_to(size_t ov_mark, size_t lm_mark,
                          std::initializer_list<std::vector<SymVal>*> live) {
    if (overlays.size() > ov_mark) {
      int64_t old_bytes = 0;
      for (size_t i = ov_mark; i < overlays.size(); ++i)
        old_bytes += overlay_byte_cost(overlays[i]);
      std::vector<OverlayRef> kept;
      std::unordered_map<int, int> remap;
      for (auto* vec : live) {
        if (!vec) continue;
        for (SymVal& sv : *vec) {
          if (sv.kind != SymVal::Overlay || (size_t)sv.overlay_id < ov_mark)
            continue;
          auto [it, inserted] =
              remap.emplace(sv.overlay_id, (int)(ov_mark + kept.size()));
          if (inserted)
            kept.push_back(std::move(overlays[(size_t)sv.overlay_id]));
          sv.overlay_id = it->second;
        }
      }
      int64_t kept_bytes = 0;
      for (const OverlayRef& ov : kept) kept_bytes += overlay_byte_cost(ov);
      overlay_bytes_ -= (old_bytes - kept_bytes);
      if (overlay_bytes_ < 0) overlay_bytes_ = 0;
      overlays.resize(ov_mark);
      for (auto& ov : kept) overlays.push_back(std::move(ov));
    }
    if (local_masks.size() > lm_mark) {
      int64_t old_bytes = 0;
      for (size_t i = lm_mark; i < local_masks.size(); ++i)
        old_bytes += local_mask_byte_cost(local_masks[i]);
      std::vector<LocalMaskRef> kept;
      std::unordered_map<int, int> remap;
      for (auto* vec : live) {
        if (!vec) continue;
        for (SymVal& sv : *vec) {
          if (sv.kind != SymVal::LocalMask || (size_t)sv.mask_id < lm_mark)
            continue;
          auto [it, inserted] =
              remap.emplace(sv.mask_id, (int)(lm_mark + kept.size()));
          if (inserted)
            kept.push_back(std::move(local_masks[(size_t)sv.mask_id]));
          sv.mask_id = it->second;
        }
      }
      int64_t kept_bytes = 0;
      for (const LocalMaskRef& lm : kept)
        kept_bytes += local_mask_byte_cost(lm);
      local_mask_bytes_ -= (old_bytes - kept_bytes);
      if (local_mask_bytes_ < 0) local_mask_bytes_ = 0;
      local_masks.resize(lm_mark);
      for (auto& lm : kept) local_masks.push_back(std::move(lm));
    }
  }

  static bool is_all_nan(const DataVec& d) {
    if (d.empty()) return false;
    for (double v : d)
      if (!std::isnan(v)) return false;
    return true;
  }

  void fail(const std::string& why) {
    if (ok) {
      ok = false;
      reason = why;
    }
  }

  void mark_rbw_elem(int slot, int64_t flat, const std::vector<uint8_t>& W) {
    if (slot < 0 || slot >= K || is_scatter_sum[(size_t)slot]) return;
    if (in_nan_guard_) {
      if ((size_t)slot < nan_guard_slots.size())
        nan_guard_slots[(size_t)slot] = 1;
      return;
    }
    const SlotTrack& tr = tracks[(size_t)slot];
    if (!tr.elem_tracked) {
      if (!W[0]) rbw[(size_t)slot][0] = 1;
      return;
    }
    if (flat >= 0 && flat < tr.len && !W[(size_t)flat])
      rbw[(size_t)slot][(size_t)flat] = 1;
  }

  void mark_rbw_all(int slot, const std::vector<uint8_t>& W) {
    if (slot < 0 || slot >= K || is_scatter_sum[(size_t)slot]) return;
    if (in_nan_guard_) {
      if ((size_t)slot < nan_guard_slots.size())
        nan_guard_slots[(size_t)slot] = 1;
      return;
    }
    const size_t n = tracks[(size_t)slot].bits_size();
    for (size_t e = 0; e < n; ++e)
      if (!W[e]) rbw[(size_t)slot][e] = 1;
  }

  void mark_write_elem(int slot, int64_t flat) {
    if (slot < 0 || slot >= K || is_scatter_sum[(size_t)slot]) return;
    const SlotTrack& tr = tracks[(size_t)slot];
    if (!tr.elem_tracked) {
      write[(size_t)slot][0] = 1;
      return;
    }
    if (flat >= 0 && flat < tr.len) write[(size_t)slot][(size_t)flat] = 1;
  }

  void mark_write_all(int slot) {
    if (slot < 0 || slot >= K || is_scatter_sum[(size_t)slot]) return;
    std::fill(write[(size_t)slot].begin(), write[(size_t)slot].end(), 1);
  }

  // Evaluates a Stage::Build / Stage::Data outer op (e.g. a small data For
  // loop producing an initial carried value) lazily at staging time.
  bool eval_outer_data_value(ValueId v, DataVec* out, int depth = 0) {
    if (depth > 8 || !v.valid() || v.v >= def.size() || !def[v.v].valid())
      return false;
    if (stage.of(v).kind > Stage::Data) return false;
    const Op op = m.op(def[v.v]);
    if (op.kind == OpKind::Const || op.kind == OpKind::Arg)
      return eval_data_const_or_arg(m, op, out);
    if (op.kind == OpKind::For) {
      DataVec lo_d, hi_d;
      if (!eval_outer_data_value(m.in(op, 0), &lo_d, depth + 1) ||
          !eval_outer_data_value(m.in(op, 1), &hi_d, depth + 1) ||
          lo_d.size() != 1 || hi_d.size() != 1)
        return false;
      int64_t lo = 0, hi = 0;
      if (!seg_as_int(lo_d[0], &lo) || !seg_as_int(hi_d[0], &hi) ||
          !fits_int32(lo) || !fits_int32(hi) || hi < lo ||
          (hi - lo + 1) > kSegMaxInnerForTrips)
        return false;
      const int nc = op.n_out;
      std::vector<DataVec> carry((size_t)nc);
      for (int k = 0; k < nc; ++k)
        if (!eval_outer_data_value(m.in(op, 2 + k), &carry[(size_t)k],
                                   depth + 1))
          return false;
      int out_idx = -1;
      for (int k = 0; k < nc; ++k)
        if (m.out(op, k) == v) out_idx = k;
      if (out_idx < 0) return false;
      const Region& br = m.region(op, 0);
      auto saved_sym = std::move(cur_sym);
      auto saved_pres = std::move(cur_present);
      auto saved_dirty = std::move(cur_dirty);
      cur_sym.assign(m.types.size(), SymVal{});
      cur_present.assign(m.types.size(), 0);
      cur_dirty.clear();
      bool all_ok = true;
      const int64_t step = (op.law & kForReverse) ? -1 : 1;
      const int64_t start = (op.law & kForReverse) ? hi : lo;
      const int64_t stop = (op.law & kForReverse) ? lo - 1 : hi + 1;
      for (int64_t iv = start; iv != stop && all_ok; iv += step) {
        SymVal ivs;
        ivs.kind = SymVal::KnownData;
        ivs.data.assign(1, (double)iv);
        set_sym(br.args[0].v, std::move(ivs));
        for (int k = 0; k < nc; ++k) {
          SymVal cv;
          cv.kind = SymVal::KnownData;
          cv.data = carry[(size_t)k];
          set_sym(br.args[1 + (size_t)k].v, std::move(cv));
        }
        const OpId yid = trace_region(op.region_id(0));
        if (!ok || !yid.valid()) {
          all_ok = false;
          break;
        }
        const Op yop = m.op(yid);
        for (int k = 0; k < nc; ++k) {
          const DataVec* yd = lookup_data(m.in(yop, k));
          if (!yd) {
            all_ok = false;
            break;
          }
          carry[(size_t)k] = *yd;
        }
      }
      cur_sym = std::move(saved_sym);
      cur_present = std::move(saved_pres);
      cur_dirty = std::move(saved_dirty);
      ok = true;
      reason.clear();
      if (!all_ok) return false;
      *out = std::move(carry[(size_t)out_idx]);
      return true;
    }
    if (op.n_regions == 0 && op.n_out == 1) {
      std::unordered_map<uint32_t, DataVec> local_in;
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId iv = m.in(op, k);
        if (!local_in.count(iv.v)) {
          DataVec d;
          if (!eval_outer_data_value(iv, &d, depth + 1)) return false;
          local_in[iv.v] = std::move(d);
        }
      }
      return eval_data_pure_op(
          m, op,
          [&](ValueId q) -> const DataVec* {
            auto it = local_in.find(q.v);
            return it != local_in.end() ? &it->second : nullptr;
          },
          out);
    }
    return false;
  }

  const SymVal* lookup_sym(ValueId v) {
    if (v.v < cur_present.size() && cur_present[v.v]) return &cur_sym[v.v];
    if (v.v < outer_present.size() && outer_present[v.v])
      return &outer_cache[v.v];
    // Lazy-load outer Const / Arg.
    if (v.v < def.size() && def[v.v].valid()) {
      const Op dop = m.op(def[v.v]);
      if (dop.kind == OpKind::Const || dop.kind == OpKind::Arg) {
        ensure_sym_capacity();
        SymVal sv;
        if (eval_data_const_or_arg(m, dop, &sv.data))
          sv.kind = SymVal::KnownData;
        outer_present[v.v] = 1;
        outer_cache[v.v] = std::move(sv);
        return &outer_cache[v.v];
      }
    }
    return nullptr;
  }

  const DataVec* lookup_data(ValueId v) {
    const SymVal* sv = lookup_sym(v);
    return (sv && sv->kind == SymVal::KnownData) ? &sv->data : nullptr;
  }

  // Records a whole-value read of `v` (for non-Extract/non-Insert ops).
  void read_whole(ValueId v) {
    const SymVal* sv = lookup_sym(v);
    consume_overlay(sv);
  }

  void consume_overlay(const SymVal* sv) {
    if (!sv) return;
    if (sv->kind == SymVal::Overlay) {
      const OverlayRef& ov = overlays[(size_t)sv->overlay_id];
      mark_rbw_all(ov.slot, ov.written);
    } else if (sv->kind == SymVal::LocalMask) {
      const LocalMaskRef& lm = local_masks[(size_t)sv->mask_id];
      if (lm.copy_slot >= 0) {
        const std::vector<uint8_t> zero_w(
            tracks[(size_t)lm.copy_slot].bits_size(), 0);
        for (size_t e = 0; e < lm.copied.size(); ++e) {
          if (lm.copied[e]) mark_rbw_elem(lm.copy_slot, (int64_t)e, zero_w);
        }
      }
    }
  }

  void rollback_to(size_t mark) {
    while (cur_dirty.size() > mark) {
      const uint32_t v = cur_dirty.back();
      cur_dirty.pop_back();
      cur_present[v] = 0;
      cur_sym[v] = SymVal{};
    }
  }

  // Unwraps Copy ops to locate an Extract op defining `v`.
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

  // Checks if `v` is an Overlay of a carried slot and returns that slot (>= 0),
  // or -1 otherwise.
  int overlay_slot_of(ValueId v) {
    const SymVal* sv = lookup_sym(v);
    if (!sv || sv->kind != SymVal::Overlay) return -1;
    return overlays[(size_t)sv->overlay_id].slot;
  }

  // Verifies that `op` is a strict IEEE-754 element hole-fill copy:
  //   then: [optional Extract(src_arr, sidx...)] ;
  //         ins = Insert(dst_arr, idx..., src_val) ; Yield(ins)
  //   else: Yield(dst_arr)
  // where `src_arr` is an Overlay of a carried slot distinct from `dst_arr`.
  // When `dst_ext_id` is valid, also verifies `ins` targets the exact same
  // element index as `dst_ext_id`. When `dst_ext_id` is invalid (forwarded
  // scalar value), infers `dst_arr` from `else_r` and guards the `then` arm
  // with a runtime fallback sentinel in the outlined child.
  bool match_direct_hole_fill_copy(const Op& op, ValueId dst_arr,
                                   OpId dst_ext_id, int* out_src_slot,
                                   ValueId* out_src_ext_val) {
    if (op.n_out != 1 || op.n_regions != 2) return false;
    const Region& then_r = m.region(op, 0);
    const Region& else_r = m.region(op, 1);
    if (else_r.ops.size() != 1) return false;
    const Op ey = m.op(else_r.ops[0]);
    if (ey.kind != OpKind::Yield || ey.n_in != 1) return false;
    if (!dst_arr.valid()) dst_arr = m.in(ey, 0);
    if (m.in(ey, 0) != dst_arr) return false;
    if (then_r.ops.size() < 2 || then_r.ops.size() > 3) return false;
    const Op ty = m.op(then_r.ops.back());
    if (ty.kind != OpKind::Yield || ty.n_in != 1) return false;
    const OpId ins_id = then_r.ops[then_r.ops.size() - 2];
    const Op ins_op = m.op(ins_id);
    if (ins_op.kind != OpKind::Insert || (ins_op.law & kInsertRun) != 0 ||
        ins_op.n_in < 3 || m.out(ins_op, 0) != m.in(ty, 0))
      return false;
    if (m.in(ins_op, 0) != dst_arr) return false;
    if (dst_ext_id.valid()) {
      const Op dst_ext = m.op(dst_ext_id);
      if (ins_op.n_in - 2 != dst_ext.n_in - 1) return false;
      for (int j = 0; j < dst_ext.n_in - 1; ++j) {
        if (!same_index_expr(m, def, m.in(ins_op, 1 + j), m.in(dst_ext, 1 + j)))
          return false;
      }
    }
    const ValueId src_val = m.in(ins_op, ins_op.n_in - 1);
    const OpId src_ext_id = find_extract_def(src_val);
    if (!src_ext_id.valid()) return false;
    if (then_r.ops.size() == 3 && then_r.ops[0] != src_ext_id) return false;
    const Op src_ext = m.op(src_ext_id);
    const ValueId src_arr = m.in(src_ext, 0);
    if (src_arr == dst_arr) return false;
    const int src_slot = overlay_slot_of(src_arr);
    if (src_slot < 0 || is_scatter_sum[(size_t)src_slot]) return false;
    const int dst_slot = overlay_slot_of(dst_arr);
    if (dst_slot == src_slot) return false;
    *out_src_slot = src_slot;
    if (out_src_ext_val) *out_src_ext_val = src_val;
    return true;
  }

  // Matches Stan's short-circuit `isnan(dst_val) && !isnan(src[sidx])` guard
  // when its boolean result feeds an immediately following direct hole-fill If
  // on the same `(dst_arr, src_slot)`.
  bool match_short_circuit_nan_hole_fill(const Op& op, ValueId dst_arr,
                                         OpId dst_ext_id, int* out_src_slot,
                                         ValueId* out_cond_v) {
    if (op.n_out != 1 || op.n_regions != 2) return false;
    const Type ot = m.type(m.out(op, 0));
    if (ot.rank != 0 || ot.size() != 1) return false;
    const Region& else_r = m.region(op, 1);
    if (else_r.ops.size() != 1) return false;
    const Op ey = m.op(else_r.ops[0]);
    if (ey.kind != OpKind::Yield || ey.n_in != 1) return false;
    int64_t ev = 1;
    if (!const_int_value(m, def, m.in(ey, 0), &ev) || ev != 0) return false;
    const Region& then_r = m.region(op, 0);
    if (then_r.ops.size() < 4 || then_r.ops.size() > 6) return false;
    const Op ty = m.op(then_r.ops.back());
    if (ty.kind != OpKind::Yield || ty.n_in != 1) return false;
    // Check pattern inside `then_r`: Extract(src, ...) -> Cmp(Ne, sv, sv) ->
    // Unary(Not) -> [optional Cast] -> Yield.
    size_t idx = 0;
    const Op ext_op = m.op(then_r.ops[idx++]);
    if (ext_op.kind != OpKind::Extract || ext_op.n_in < 2) return false;
    const ValueId sv = m.out(ext_op, 0);
    const ValueId src_arr = m.in(ext_op, 0);
    if (dst_arr.valid() && src_arr == dst_arr) return false;
    const int src_slot = overlay_slot_of(src_arr);
    if (src_slot < 0 || is_scatter_sum[(size_t)src_slot]) return false;
    if (dst_arr.valid() && overlay_slot_of(dst_arr) == src_slot) return false;
    const Op cmp_op = m.op(then_r.ops[idx++]);
    if (cmp_op.kind != OpKind::Cmp || (CmpOp)cmp_op.sub != CmpOp::Ne ||
        cmp_op.n_in != 2 || m.in(cmp_op, 0) != sv || m.in(cmp_op, 1) != sv)
      return false;
    const Op not_op = m.op(then_r.ops[idx++]);
    if (not_op.kind != OpKind::Unary || (UnaryOp)not_op.sub != UnaryOp::Not ||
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
    if (idx + 1 != then_r.ops.size() || m.in(ty, 0) != cur_v) return false;

    // Require the output bool (optionally wrapped in `Cmp(Ne, b, 0)` / `Cast`)
    // to feed a matching direct hole-fill If immediately in the same region.
    if (!cur_region_ops_) return false;
    ValueId cond_v = m.out(op, 0);
    bool matched_consumer = false;
    for (size_t p = cur_op_pos_ + 1; p < cur_region_ops_->size(); ++p) {
      const Op next_op = m.op((*cur_region_ops_)[p]);
      if (next_op.kind == OpKind::If && next_op.n_in == 1 &&
          m.in(next_op, 0) == cond_v) {
        int cslot = -1;
        if (match_direct_hole_fill_copy(next_op, dst_arr, dst_ext_id, &cslot,
                                        nullptr) &&
            cslot == src_slot) {
          matched_consumer = true;
          break;
        }
        return false;
      }
      if (next_op.kind == OpKind::Cmp && next_op.n_in == 2 &&
          (CmpOp)next_op.sub == CmpOp::Ne) {
        int64_t z = 1;
        if (m.in(next_op, 0) == cond_v &&
            const_int_value(m, def, m.in(next_op, 1), &z) && z == 0) {
          cond_v = m.out(next_op, 0);
          continue;
        }
        if (m.in(next_op, 1) == cond_v &&
            const_int_value(m, def, m.in(next_op, 0), &z) && z == 0) {
          cond_v = m.out(next_op, 0);
          continue;
        }
        return false;
      }
      if (next_op.kind == OpKind::Extract && next_op.n_in >= 2) continue;
      if (next_op.kind == OpKind::Copy || next_op.kind == OpKind::CheckIndex)
        continue;
      return false;
    }
    if (!matched_consumer) return false;
    *out_src_slot = src_slot;
    *out_cond_v = cond_v;
    return true;
  }

  // Traces a region's ops into `cur_sym`, returning the region's Yield op.
  OpId trace_region(RegionId r, bool is_loop_body = false) {
    (void)is_loop_body;
    const Region& reg = m.region(r);
    const std::vector<OpId>* prev_ops = cur_region_ops_;
    const size_t prev_pos = cur_op_pos_;
    cur_region_ops_ = &reg.ops;
    OpId yield_id{};
    for (size_t pos = 0; pos < reg.ops.size(); ++pos) {
      if (!ok) break;
      cur_op_pos_ = pos;
      const OpId oi = reg.ops[pos];
      const Op op = m.op(oi);
      if (op.kind == OpKind::Yield) {
        yield_id = oi;
        continue;
      }
      trace_op(op, oi);
    }
    cur_region_ops_ = prev_ops;
    cur_op_pos_ = prev_pos;
    return yield_id;
  }

  void trace_op(const Op& op, OpId oi) {
    (void)oi;
    if (++trace_ops_ > max_trace_ops_) {
      fail("staging trace op budget exceeded");
      return;
    }
    switch (op.kind) {
      case OpKind::CustomVjp: {
        // Scan pullback region for outer captures and throwing/effectful ops.
        // Only allow pure, exception-free pullbacks that capture no carried
        // Overlay state (e.g. symmetric projection in quad_form_sym).
        if (op.n_regions != 1) {
          fail("malformed CustomVjp");
          return;
        }
        bool bad = false;
        std::vector<ValueId> pb_outer;
        collect_outer_uses(m, op.region_id(0), &pb_outer);
        for (ValueId ov : pb_outer) {
          const SymVal* sv = lookup_sym(ov);
          if (sv && sv->kind == SymVal::Overlay) {
            bad = true;
            break;
          }
        }
        std::function<void(RegionId)> check_pb = [&](RegionId r) {
          if (bad) return;
          for (OpId poi : m.region(r).ops) {
            const Op pop = m.op(poi);
            switch (pop.kind) {
              case OpKind::Reject:
              case OpKind::FatalError:
              case OpKind::Print:
              case OpKind::Rng:
              case OpKind::TargetAdd:
              case OpKind::CheckIndex:
              case OpKind::CallKernel:
              case OpKind::CustomVjp:
                bad = true;
                return;
              default:
                if (pop.flags & (kMayThrow | kEffect)) {
                  bad = true;
                  return;
                }
                for (int rk = 0; rk < pop.n_regions; ++rk)
                  check_pb(pop.region_id(rk));
                break;
            }
          }
        };
        if (!bad) check_pb(op.region_id(0));
        if (bad) {
          fail("CustomVjp pullback captures carried state or may throw");
          return;
        }
        for (int k = 0; k < op.n_in; ++k) read_whole(m.in(op, k));
        for (int k = 0; k < op.n_out; ++k) set_sym(m.out(op, k).v, SymVal{});
        return;
      }
      case OpKind::Print:
        fail("body contains Print");
        return;
      case OpKind::Rng:
        fail("body contains Rng");
        return;
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadF64:
      case OpKind::TapeReadBit:
      case OpKind::TapeReadTrip:
      case OpKind::AdjAccum:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
        fail("body contains PostAD/Core op");
        return;
      case OpKind::TargetAdd:
        read_whole(m.in(op, 0));
        has_effect = true;
        return;
      case OpKind::Reject:
      case OpKind::FatalError:
        for (int k = 0; k < op.n_in; ++k) read_whole(m.in(op, k));
        return;
      case OpKind::CallKernel: {
        if (op.aux >= m.sites.size()) {
          fail("invalid CallKernel site");
          return;
        }
        const KernelSite& s = m.sites[op.aux];
        if (s.stateful || s.make_state != nullptr) {
          fail("body contains stateful kernel site");
          return;
        }
        if (is_disallowed_kernel(s.opcode)) {
          fail("body contains disallowed/nested-parallel kernel");
          return;
        }
        for (int k = 0; k < op.n_in; ++k) read_whole(m.in(op, k));
        for (int k = 0; k < op.n_out; ++k) set_sym(m.out(op, k).v, SymVal{});
        return;
      }
      case OpKind::Const:
      case OpKind::Arg: {
        SymVal sv;
        if (eval_data_const_or_arg(m, op, &sv.data))
          sv.kind = SymVal::KnownData;
        set_sym(m.out(op, 0).v, std::move(sv));
        return;
      }
      case OpKind::Copy:
      case OpKind::Reshape: {
        const SymVal* src = lookup_sym(m.in(op, 0));
        if (src) {
          set_sym(m.out(op, 0).v, *src);
        } else {
          set_sym(m.out(op, 0).v, SymVal{});
        }
        return;
      }
      case OpKind::Select: {
        const DataVec* cond = lookup_data(m.in(op, 0));
        if (cond && cond->size() == 1) {
          const ValueId chosen =
              ((*cond)[0] != 0.0) ? m.in(op, 1) : m.in(op, 2);
          const SymVal* cv = lookup_sym(chosen);
          const int64_t chosen_sz = m.type(chosen).size();
          const int64_t out_sz = m.type(m.out(op, 0)).size();
          if (cv && chosen_sz == out_sz) {
            set_sym(m.out(op, 0).v, *cv);
            return;
          }
          if (cv && cv->kind == SymVal::KnownData && cv->data.size() == 1 &&
              out_sz >= 0 && out_sz <= kSegMaxDataElems) {
            SymVal bsv;
            bsv.kind = SymVal::KnownData;
            bsv.data.assign((size_t)out_sz, cv->data[0]);
            set_sym(m.out(op, 0).v, std::move(bsv));
            return;
          }
          // Shape mismatch (e.g. scalar broadcast to vector): consume any
          // scalar Overlay dependency rather than mis-mapping element indices.
          consume_overlay(cv);
          set_sym(m.out(op, 0).v, SymVal{});
          return;
        }
        // Unknown condition: read both arms conservatively.
        for (int k = 0; k < 3; ++k) read_whole(m.in(op, k));
        SymVal sv;
        if (eval_data_pure_op(
                m, op, [&](ValueId v) { return lookup_data(v); }, &sv.data))
          sv.kind = SymVal::KnownData;
        set_sym(m.out(op, 0).v, std::move(sv));
        return;
      }
      case OpKind::Extract: {
        const ValueId base = m.in(op, 0);
        // Try concrete data evaluation first.
        DataVec dv;
        if (eval_data_pure_op(
                m, op, [&](ValueId v) { return lookup_data(v); }, &dv)) {
          SymVal sv;
          sv.kind = SymVal::KnownData;
          sv.data = std::move(dv);
          set_sym(m.out(op, 0).v, std::move(sv));
          return;
        }
        // Index reads must be tracked.
        for (int k = 1; k < op.n_in; ++k) read_whole(m.in(op, k));
        const SymVal* bsv = lookup_sym(base);
        if (bsv && bsv->kind == SymVal::LocalMask) {
          const LocalMaskRef& lm = local_masks[(size_t)bsv->mask_id];
          int64_t flat = 0;
          if (eval_data_flat_index(
                  m, op, 1, op.n_in - 1, m.type(base),
                  [&](ValueId v) { return lookup_data(v); }, &flat) &&
              flat >= 0 && (size_t)flat < lm.is_nan.size()) {
            if (lm.is_nan[(size_t)flat]) {
              SymVal sv;
              sv.kind = SymVal::KnownData;
              sv.data.assign(1, std::numeric_limits<double>::quiet_NaN());
              set_sym(m.out(op, 0).v, std::move(sv));
              return;
            }
            if (lm.copied[(size_t)flat] && lm.copy_slot >= 0) {
              const std::vector<uint8_t> zero_w(
                  tracks[(size_t)lm.copy_slot].bits_size(), 0);
              mark_rbw_elem(lm.copy_slot, flat, zero_w);
            }
          } else if (lm.copy_slot >= 0) {
            const std::vector<uint8_t> zero_w(
                tracks[(size_t)lm.copy_slot].bits_size(), 0);
            for (size_t e = 0; e < lm.copied.size(); ++e)
              if (lm.copied[e]) mark_rbw_elem(lm.copy_slot, (int64_t)e, zero_w);
          }
          set_sym(m.out(op, 0).v, SymVal{});
          return;
        }
        if (bsv && bsv->kind == SymVal::Overlay) {
          const OverlayRef& ov = overlays[(size_t)bsv->overlay_id];
          int64_t flat = 0;
          if (eval_data_flat_index(
                  m, op, 1, op.n_in - 1, m.type(base),
                  [&](ValueId v) { return lookup_data(v); }, &flat)) {
            mark_rbw_elem(ov.slot, flat, ov.written);
          } else {
            mark_rbw_all(ov.slot, ov.written);
          }
        }
        set_sym(m.out(op, 0).v, SymVal{});
        return;
      }
      case OpKind::Gather: {
        const ValueId base = m.in(op, 0);
        const ValueId idx = m.in(op, 1);
        DataVec dv;
        if (eval_data_pure_op(
                m, op, [&](ValueId v) { return lookup_data(v); }, &dv)) {
          SymVal sv;
          sv.kind = SymVal::KnownData;
          sv.data = std::move(dv);
          set_sym(m.out(op, 0).v, std::move(sv));
          return;
        }
        read_whole(idx);
        const SymVal* bsv = lookup_sym(base);
        if (bsv && bsv->kind == SymVal::Overlay) {
          const OverlayRef& ov = overlays[(size_t)bsv->overlay_id];
          const DataVec* iv = lookup_data(idx);
          if (op.law & kGatherRun) {
            const int64_t out_len = m.type(m.out(op, 0)).size();
            int64_t start = 0;
            if (iv && iv->size() == 1 && seg_as_int((*iv)[0], &start) &&
                out_len >= 0 && start >= 0 &&
                start + out_len <= tracks[(size_t)ov.slot].len &&
                tracks[(size_t)ov.slot].elem_tracked) {
              for (int64_t e = start; e < start + out_len; ++e)
                mark_rbw_elem(ov.slot, e, ov.written);
            } else {
              mark_rbw_all(ov.slot, ov.written);
            }
          } else if (iv && tracks[(size_t)ov.slot].elem_tracked) {
            for (double d : *iv) {
              int64_t at = 0;
              if (seg_as_int(d, &at)) mark_rbw_elem(ov.slot, at, ov.written);
            }
          } else {
            mark_rbw_all(ov.slot, ov.written);
          }
        }
        set_sym(m.out(op, 0).v, SymVal{});
        return;
      }
      case OpKind::Insert: {
        const ValueId base = m.in(op, 0);
        const ValueId val = m.in(op, op.n_in - 1);
        // Try concrete data evaluation first.
        DataVec dv;
        if (eval_data_pure_op(
                m, op, [&](ValueId v) { return lookup_data(v); }, &dv)) {
          SymVal sv;
          sv.kind = SymVal::KnownData;
          sv.data = std::move(dv);
          set_sym(m.out(op, 0).v, std::move(sv));
          return;
        }
        // Read index operands and rhs value BEFORE marking overlay writes.
        const int n_idx = op.n_in - 2;
        for (int k = 1; k <= n_idx; ++k) read_whole(m.in(op, k));
        read_whole(val);
        const SymVal* bsv = lookup_sym(base);
        if (bsv && bsv->kind == SymVal::KnownData && is_all_nan(bsv->data) &&
            (op.law & kInsertRun) == 0 &&
            !(n_idx == 1 && m.type(m.in(op, 1)).rank >= 1)) {
          const int64_t len = (int64_t)bsv->data.size();
          if (len >= 1 && len <= kSegMaxElemTrack) {
            int64_t flat = 0;
            std::vector<uint8_t> nan_m((size_t)len, 1);
            std::vector<uint8_t> copy_m((size_t)len, 0);
            if (eval_data_flat_index(
                    m, op, 1, n_idx, m.type(base),
                    [&](ValueId v) { return lookup_data(v); }, &flat) &&
                flat >= 0 && flat < len) {
              nan_m[(size_t)flat] = 0;
            } else {
              std::fill(nan_m.begin(), nan_m.end(), 0);
            }
            const int mid =
                new_local_mask(-1, std::move(nan_m), std::move(copy_m));
            if (mid < 0) return;
            SymVal out_sv;
            out_sv.kind = SymVal::LocalMask;
            out_sv.mask_id = mid;
            set_sym(m.out(op, 0).v, std::move(out_sv));
            return;
          }
        }
        if (bsv && bsv->kind == SymVal::LocalMask) {
          const LocalMaskRef prev = local_masks[(size_t)bsv->mask_id];
          if ((op.law & kInsertRun) == 0 &&
              !(n_idx == 1 && m.type(m.in(op, 1)).rank >= 1)) {
            int64_t flat = 0;
            if (eval_data_flat_index(
                    m, op, 1, n_idx, m.type(base),
                    [&](ValueId v) { return lookup_data(v); }, &flat) &&
                flat >= 0 && (size_t)flat < prev.is_nan.size()) {
              std::vector<uint8_t> nan_m = prev.is_nan;
              std::vector<uint8_t> copy_m = prev.copied;
              const DataVec* vd = lookup_data(val);
              nan_m[(size_t)flat] =
                  (vd && vd->size() == 1 && std::isnan((*vd)[0])) ? 1 : 0;
              copy_m[(size_t)flat] = 0;
              const int mid = new_local_mask(prev.copy_slot, std::move(nan_m),
                                             std::move(copy_m));
              if (mid < 0) return;
              SymVal out_sv;
              out_sv.kind = SymVal::LocalMask;
              out_sv.mask_id = mid;
              set_sym(m.out(op, 0).v, std::move(out_sv));
              return;
            }
          }
          consume_overlay(bsv);
          set_sym(m.out(op, 0).v, SymVal{});
          return;
        }
        if (bsv && bsv->kind == SymVal::Overlay) {
          const OverlayRef ov = overlays[(size_t)bsv->overlay_id];
          if (is_scatter_sum[(size_t)ov.slot]) {
            if (track_scatter_indices_) {
              const DataVec* iv = lookup_data(m.in(op, 1));
              int64_t idx_val = -1;
              if (!iv || iv->size() != 1 || !seg_as_int((*iv)[0], &idx_val) ||
                  idx_val < 0 || idx_val >= tracks[(size_t)ov.slot].len) {
                fail("ScatterSum index is not provably in-bounds");
                return;
              }
              if (scatter_has_last_idx_.size() != (size_t)K) {
                scatter_has_last_idx_.assign((size_t)K, 0);
                scatter_last_idx_.assign((size_t)K, -1);
              }
              const size_t sslot = (size_t)ov.slot;
              if (scatter_has_last_idx_[sslot] &&
                  idx_val <= scatter_last_idx_[sslot]) {
                fail("ScatterSum indices must be strictly increasing");
                return;
              }
              scatter_has_last_idx_[sslot] = 1;
              scatter_last_idx_[sslot] = idx_val;
            }
            set_sym(m.out(op, 0).v, *bsv);
            return;
          }
          std::vector<uint8_t> nw = ov.written;
          const SlotTrack& tr = tracks[(size_t)ov.slot];
          if (!tr.elem_tracked) {
            mark_write_all(ov.slot);
          } else if (op.law & kInsertRun) {
            const DataVec* sv_start = lookup_data(m.in(op, 1));
            int64_t start = 0;
            const int64_t lv = m.type(val).size();
            if (sv_start && sv_start->size() == 1 &&
                seg_as_int((*sv_start)[0], &start) && start >= 0 &&
                start + lv <= tr.len) {
              for (int64_t e = start; e < start + lv; ++e) {
                mark_write_elem(ov.slot, e);
                nw[(size_t)e] = 1;
              }
            } else {
              mark_write_all(ov.slot);
            }
          } else if (n_idx == 1 && m.type(m.in(op, 1)).rank >= 1) {
            const DataVec* iv = lookup_data(m.in(op, 1));
            if (iv) {
              for (double d : *iv) {
                int64_t at = 0;
                if (seg_as_int(d, &at) && at >= 0 && at < tr.len) {
                  mark_write_elem(ov.slot, at);
                  nw[(size_t)at] = 1;
                }
              }
            } else {
              mark_write_all(ov.slot);
            }
          } else {
            int64_t flat = 0;
            if (eval_data_flat_index(
                    m, op, 1, n_idx, m.type(base),
                    [&](ValueId v) { return lookup_data(v); }, &flat)) {
              mark_write_elem(ov.slot, flat);
              if (flat >= 0 && flat < tr.len) nw[(size_t)flat] = 1;
            } else {
              mark_write_all(ov.slot);
            }
          }
          const int oid = new_overlay(ov.slot, std::move(nw));
          if (oid < 0) return;
          SymVal out_sv;
          out_sv.kind = SymVal::Overlay;
          out_sv.overlay_id = oid;
          set_sym(m.out(op, 0).v, std::move(out_sv));
          return;
        }
        set_sym(m.out(op, 0).v, SymVal{});
        return;
      }
      case OpKind::If: {
        const DataVec* cond = lookup_data(m.in(op, 0));
        if (cond && cond->size() == 1) {
          // Fold data-only guard: trace ONLY the taken arm!
          const int arm = ((*cond)[0] != 0.0) ? 0 : 1;
          const OpId yid = trace_region(op.region_id(arm));
          if (!ok || !yid.valid()) return;
          const Op yop = m.op(yid);
          for (int k = 0; k < op.n_out; ++k) {
            const SymVal* yv = lookup_sym(m.in(yop, k));
            set_sym(m.out(op, k).v, yv ? *yv : SymVal{});
          }
          return;
        }
        // Strict IEEE-754 element hole-fill guard:
        // Only accepts `if (isnan(dst[idx]) [&& !isnan(src[sidx])])
        // { dst[idx] = src[sidx]; } else { dst; }` where `src` is a carried
        // Overlay distinct from `dst`. Marks `src`'s slot as requiring prologue
        // initialization (never DataCarried/Dead).
        if (op.n_in == 1 && op.n_out == 1) {
          const ValueId cv = m.in(op, 0);
          if (approved_nan_bool_.valid() && cv == approved_nan_bool_) {
            approved_nan_bool_ = ValueId{};
            const OpId yid = trace_region(op.region_id(1));
            if (!ok || !yid.valid()) return;
            const Op yop = m.op(yid);
            const SymVal* yv = lookup_sym(m.in(yop, 0));
            set_sym(m.out(op, 0).v, yv ? *yv : SymVal{});
            return;
          }
          ValueId raw_cv = cv;
          for (int g = 0; g < 3 && raw_cv.valid() && raw_cv.v < def.size() &&
                          def[raw_cv.v].valid();
               ++g) {
            const Op o = m.op(def[raw_cv.v]);
            if (o.kind == OpKind::If && o.n_in == 1 && o.n_out == 1 &&
                o.n_regions == 2) {
              const DataVec* cd = lookup_data(m.in(o, 0));
              if (cd && cd->size() == 1 && (*cd)[0] != 0.0) {
                const auto& r0 = m.region(o, 0).ops;
                if (!r0.empty() && m.op(r0.back()).kind == OpKind::Yield &&
                    m.op(r0.back()).n_in == 1) {
                  raw_cv = m.in(m.op(r0.back()), 0);
                  continue;
                }
              }
            }
            if (o.kind == OpKind::Cast && o.n_in == 1) {
              raw_cv = m.in(o, 0);
              continue;
            }
            if (o.kind == OpKind::Cmp && (CmpOp)o.sub == CmpOp::Ne &&
                o.n_in == 2) {
              int64_t z = 1;
              if (const_int_value(m, def, m.in(o, 1), &z) && z == 0) {
                raw_cv = m.in(o, 0);
                continue;
              }
              if (const_int_value(m, def, m.in(o, 0), &z) && z == 0) {
                raw_cv = m.in(o, 1);
                continue;
              }
            }
            break;
          }
          const OpId cd = raw_cv.v < def.size() ? def[raw_cv.v] : OpId{};
          if (cd.valid()) {
            const Op cop = m.op(cd);
            // Proven static hole-fill on a LocalMask whose element is known
            // NaN:
            //   if (!isnan(src[idx])) dst[idx] = src[idx]; else dst;
            // In BOTH arms out[idx] equals src[idx] (ReadOnly provenance).
            if (cop.kind == OpKind::Unary && (UnaryOp)cop.sub == UnaryOp::Not &&
                cop.n_in == 1) {
              ValueId nc_v = m.in(cop, 0);
              const OpId ncd = nc_v.v < def.size() ? def[nc_v.v] : OpId{};
              if (ncd.valid() && m.op(ncd).kind == OpKind::Cmp &&
                  (CmpOp)m.op(ncd).sub == CmpOp::Ne && m.op(ncd).n_in == 2 &&
                  m.in(m.op(ncd), 0) == m.in(m.op(ncd), 1)) {
                const OpId cext_id = find_extract_def(m.in(m.op(ncd), 0));
                int src_slot = -1;
                ValueId src_ext_val{};
                if (cext_id.valid() &&
                    match_direct_hole_fill_copy(op, ValueId{}, OpId{},
                                                &src_slot, &src_ext_val)) {
                  const Op ey = m.op(m.region(op, 1).ops[0]);
                  const ValueId dst_arr = m.in(ey, 0);
                  const SymVal* dsv = lookup_sym(dst_arr);
                  const OpId src_ext_id = find_extract_def(src_ext_val);
                  if (dsv && dsv->kind == SymVal::LocalMask &&
                      src_ext_id.valid()) {
                    const LocalMaskRef lm = local_masks[(size_t)dsv->mask_id];
                    const Op src_ext = m.op(src_ext_id);
                    const Op cext = m.op(cext_id);
                    const Op& then_r_ins = m.op(
                        m.region(op, 0).ops[m.region(op, 0).ops.size() - 2]);
                    int64_t flat = -1, sflat = -2, gflat = -3;
                    const bool ok_idx =
                        eval_data_flat_index(
                            m, then_r_ins, 1, then_r_ins.n_in - 2,
                            m.type(dst_arr),
                            [&](ValueId v) { return lookup_data(v); }, &flat) &&
                        eval_data_flat_index(
                            m, src_ext, 1, src_ext.n_in - 1,
                            m.type(m.in(src_ext, 0)),
                            [&](ValueId v) { return lookup_data(v); },
                            &sflat) &&
                        eval_data_flat_index(
                            m, cext, 1, cext.n_in - 1, m.type(m.in(cext, 0)),
                            [&](ValueId v) { return lookup_data(v); },
                            &gflat) &&
                        m.in(cext, 0) == m.in(src_ext, 0) && flat == sflat &&
                        gflat == sflat && flat >= 0 &&
                        (size_t)flat < lm.is_nan.size() &&
                        lm.is_nan[(size_t)flat] == 1 &&
                        (lm.copy_slot == -1 || lm.copy_slot == src_slot);
                    if (ok_idx) {
                      const SymVal* src_arr_sv = lookup_sym(m.in(src_ext, 0));
                      bool src_elem_unmodified = false;
                      if (src_arr_sv && src_arr_sv->kind == SymVal::Overlay) {
                        const OverlayRef& ov =
                            overlays[(size_t)src_arr_sv->overlay_id];
                        mark_rbw_elem(src_slot, flat, ov.written);
                        const SlotTrack& tr = tracks[(size_t)src_slot];
                        const size_t widx = tr.elem_tracked ? (size_t)flat : 0;
                        src_elem_unmodified =
                            widx < ov.written.size() && !ov.written[widx];
                      }
                      if ((size_t)src_slot < nan_guard_slots.size())
                        nan_guard_slots[(size_t)src_slot] = 1;
                      std::vector<uint8_t> nan_m = lm.is_nan;
                      std::vector<uint8_t> copy_m = lm.copied;
                      nan_m[(size_t)flat] = 0;
                      copy_m[(size_t)flat] = src_elem_unmodified ? 1 : 0;
                      const int next_copy_slot =
                          src_elem_unmodified ? src_slot : lm.copy_slot;
                      const int mid = new_local_mask(
                          next_copy_slot, std::move(nan_m), std::move(copy_m));
                      if (mid < 0) return;
                      SymVal out_sv;
                      out_sv.kind = SymVal::LocalMask;
                      out_sv.mask_id = mid;
                      set_sym(m.out(op, 0).v, std::move(out_sv));
                      return;
                    }
                  }
                }
              }
            }
            if (cop.kind == OpKind::Cmp && (CmpOp)cop.sub == CmpOp::Ne &&
                cop.n_in == 2 && m.in(cop, 0) == m.in(cop, 1)) {
              const OpId dst_ext_id = find_extract_def(m.in(cop, 0));
              const ValueId dst_arr =
                  dst_ext_id.valid() ? m.in(m.op(dst_ext_id), 0) : ValueId{};
              int src_slot = -1;
              ValueId cond_v{};
              if (match_short_circuit_nan_hole_fill(op, dst_arr, dst_ext_id,
                                                    &src_slot, &cond_v)) {
                if ((size_t)src_slot < nan_guard_slots.size())
                  nan_guard_slots[(size_t)src_slot] = 1;
                spec_nan_guard_ifs.insert(oi.v);
                spec_nan_guard_src_slot[oi.v] = src_slot;
                approved_nan_bool_ = cond_v;
                set_sym(m.out(op, 0).v, SymVal{});
                return;
              }
              if (match_direct_hole_fill_copy(op, dst_arr, dst_ext_id,
                                              &src_slot, nullptr)) {
                if ((size_t)src_slot < nan_guard_slots.size())
                  nan_guard_slots[(size_t)src_slot] = 1;
                spec_nan_guard_ifs.insert(oi.v);
                spec_nan_guard_src_slot[oi.v] = src_slot;
                const OpId yid = trace_region(op.region_id(1));
                if (!ok || !yid.valid()) return;
                const Op yop = m.op(yid);
                const SymVal* yv = lookup_sym(m.in(yop, 0));
                set_sym(m.out(op, 0).v, yv ? *yv : SymVal{});
                return;
              }
            }
          }
        }
        // Unknown condition: trace BOTH arms conservatively with dirty-list
        // rollback and intersect overlay written masks.
        read_whole(m.in(op, 0));
        const size_t mark = cur_dirty.size();
        const size_t ov_mark = overlays.size();
        const size_t lm_mark = local_masks.size();
        std::vector<uint8_t> entry_scat_has, then_scat_has;
        std::vector<int64_t> entry_scat_last, then_scat_last;
        if (track_scatter_indices_) {
          entry_scat_has = scatter_has_last_idx_;
          entry_scat_last = scatter_last_idx_;
        }
        std::vector<SymVal> then_y((size_t)op.n_out);
        {
          const OpId y0 = trace_region(op.region_id(0));
          if (!ok) return;
          if (y0.valid()) {
            const Op yop = m.op(y0);
            for (int k = 0; k < op.n_out; ++k) {
              const SymVal* yv = lookup_sym(m.in(yop, k));
              then_y[(size_t)k] = yv ? *yv : SymVal{};
            }
          }
        }
        rollback_to(mark);
        compact_symvals_to(ov_mark, lm_mark, {&then_y});
        if (track_scatter_indices_) {
          then_scat_has = scatter_has_last_idx_;
          then_scat_last = scatter_last_idx_;
          scatter_has_last_idx_ = entry_scat_has;
          scatter_last_idx_ = entry_scat_last;
        }
        std::vector<SymVal> else_y((size_t)op.n_out);
        {
          const OpId y1 = trace_region(op.region_id(1));
          if (!ok) return;
          if (y1.valid()) {
            const Op yop = m.op(y1);
            for (int k = 0; k < op.n_out; ++k) {
              const SymVal* yv = lookup_sym(m.in(yop, k));
              else_y[(size_t)k] = yv ? *yv : SymVal{};
            }
          }
        }
        rollback_to(mark);
        if (track_scatter_indices_) {
          const size_t n =
              std::max(then_scat_has.size(), scatter_has_last_idx_.size());
          if (n > 0) {
            if (scatter_has_last_idx_.size() < n) {
              scatter_has_last_idx_.resize(n, 0);
              scatter_last_idx_.resize(n, -1);
            }
            for (size_t s = 0; s < n; ++s) {
              const bool h0 = s < then_scat_has.size() && then_scat_has[s];
              const bool h1 = scatter_has_last_idx_[s] != 0;
              if (h0 && h1) {
                scatter_last_idx_[s] =
                    std::max(then_scat_last[s], scatter_last_idx_[s]);
              } else if (h0) {
                scatter_has_last_idx_[s] = 1;
                scatter_last_idx_[s] = then_scat_last[s];
              }
            }
          }
        }
        std::vector<SymVal> merged((size_t)op.n_out);
        for (int k = 0; k < op.n_out; ++k) {
          const SymVal& a = then_y[(size_t)k];
          const SymVal& b = else_y[(size_t)k];
          if (a.kind == SymVal::KnownData && b.kind == SymVal::KnownData &&
              data_vec_bits_equal(a.data, b.data)) {
            merged[(size_t)k] = a;
          } else if (a.kind == SymVal::Overlay && b.kind == SymVal::Overlay &&
                     overlays[(size_t)a.overlay_id].slot ==
                         overlays[(size_t)b.overlay_id].slot) {
            const int slot = overlays[(size_t)a.overlay_id].slot;
            const auto& wa = overlays[(size_t)a.overlay_id].written;
            const auto& wb = overlays[(size_t)b.overlay_id].written;
            std::vector<uint8_t> inter(wa.size(), 0);
            for (size_t e = 0; e < wa.size(); ++e)
              inter[e] = (wa[e] && wb[e]) ? 1 : 0;
            const int oid = new_overlay(slot, std::move(inter));
            if (oid < 0) return;
            SymVal out_sv;
            out_sv.kind = SymVal::Overlay;
            out_sv.overlay_id = oid;
            merged[(size_t)k] = std::move(out_sv);
          } else if (a.kind == SymVal::LocalMask &&
                     b.kind == SymVal::LocalMask &&
                     local_masks[(size_t)a.mask_id].is_nan.size() ==
                         local_masks[(size_t)b.mask_id].is_nan.size()) {
            const auto& la = local_masks[(size_t)a.mask_id];
            const auto& lb = local_masks[(size_t)b.mask_id];
            const int cs =
                (la.copy_slot == lb.copy_slot)
                    ? la.copy_slot
                    : (la.copy_slot == -1
                           ? lb.copy_slot
                           : (lb.copy_slot == -1 ? la.copy_slot : -1));
            std::vector<uint8_t> nan_m(la.is_nan.size(), 0);
            std::vector<uint8_t> copy_m(la.copied.size(), 0);
            for (size_t e = 0; e < nan_m.size(); ++e) {
              nan_m[e] = (la.is_nan[e] && lb.is_nan[e]) ? 1 : 0;
              copy_m[e] = (cs >= 0 && la.copied[e] && lb.copied[e]) ? 1 : 0;
            }
            if (cs != la.copy_slot && la.copy_slot >= 0) consume_overlay(&a);
            if (cs != lb.copy_slot && lb.copy_slot >= 0) consume_overlay(&b);
            const int mid =
                new_local_mask(cs, std::move(nan_m), std::move(copy_m));
            if (mid < 0) return;
            SymVal out_sv;
            out_sv.kind = SymVal::LocalMask;
            out_sv.mask_id = mid;
            merged[(size_t)k] = std::move(out_sv);
          } else {
            consume_overlay(&a);
            consume_overlay(&b);
            merged[(size_t)k] = SymVal{};
          }
        }
        compact_symvals_to(ov_mark, lm_mark, {&merged});
        for (int k = 0; k < op.n_out; ++k)
          set_sym(m.out(op, k).v, std::move(merged[(size_t)k]));
        return;
      }
      case OpKind::For: {
        const DataVec* lo_d = lookup_data(m.in(op, 0));
        const DataVec* hi_d = lookup_data(m.in(op, 1));
        int64_t ilo = 0, ihi = 0;
        const bool known_bounds =
            lo_d && hi_d && lo_d->size() == 1 && hi_d->size() == 1 &&
            seg_as_int((*lo_d)[0], &ilo) && seg_as_int((*hi_d)[0], &ihi) &&
            fits_int32(ilo) && fits_int32(ihi);
        const Region& br = m.region(op, 0);
        const int n_carry = op.n_out;
        if (known_bounds && ihi >= ilo &&
            (ihi - ilo + 1) <= kSegMaxInnerForTrips) {
          std::vector<SymVal> carry((size_t)n_carry);
          for (int k = 0; k < n_carry; ++k) {
            const SymVal* sv = lookup_sym(m.in(op, 2 + k));
            carry[(size_t)k] = sv ? *sv : SymVal{};
          }
          const int64_t step = (op.law & kForReverse) ? -1 : 1;
          const int64_t start = (op.law & kForReverse) ? ihi : ilo;
          const int64_t stop = (op.law & kForReverse) ? ilo - 1 : ihi + 1;
          const size_t fmark = cur_dirty.size();
          const size_t ov_mark = overlays.size();
          const size_t lm_mark = local_masks.size();
          for (int64_t iv = start; iv != stop; iv += step) {
            rollback_to(fmark);
            compact_symvals_to(ov_mark, lm_mark, {&carry});
            SymVal iv_sv;
            iv_sv.kind = SymVal::KnownData;
            iv_sv.data.assign(1, (double)iv);
            set_sym(br.args[0].v, std::move(iv_sv));
            for (int k = 0; k < n_carry; ++k)
              set_sym(br.args[1 + (size_t)k].v, carry[(size_t)k]);
            const OpId yid = trace_region(op.region_id(0));
            if (!ok) return;
            if (yid.valid()) {
              const Op yop = m.op(yid);
              for (int k = 0; k < n_carry; ++k) {
                const SymVal* yv = lookup_sym(m.in(yop, k));
                carry[(size_t)k] = yv ? *yv : SymVal{};
              }
            }
          }
          rollback_to(fmark);
          compact_symvals_to(ov_mark, lm_mark, {&carry});
          for (int k = 0; k < n_carry; ++k)
            set_sym(m.out(op, k).v, std::move(carry[(size_t)k]));
          return;
        }
        // Unknown or large-trip inner For: conservatively drop KnownData on
        // carried args so branches cannot fold to trip 0's values, while
        // keeping Overlay tracking so reads/writes remain attributed to slots.
        for (int k = 0; k < op.n_in; ++k) read_whole(m.in(op, k));
        const size_t fmark = cur_dirty.size();
        const size_t ov_mark = overlays.size();
        const size_t lm_mark = local_masks.size();
        set_sym(br.args[0].v, SymVal{});
        for (int k = 0; k < n_carry; ++k) {
          const SymVal* sv = lookup_sym(m.in(op, 2 + k));
          if (sv && sv->kind == SymVal::Overlay) {
            const int slot = overlays[(size_t)sv->overlay_id].slot;
            const int oid = new_overlay(
                slot,
                std::vector<uint8_t>(tracks[(size_t)slot].bits_size(), 0));
            if (oid < 0) return;
            SymVal ov_sv;
            ov_sv.kind = SymVal::Overlay;
            ov_sv.overlay_id = oid;
            set_sym(br.args[1 + (size_t)k].v, std::move(ov_sv));
          } else {
            set_sym(br.args[1 + (size_t)k].v, SymVal{});
          }
        }
        trace_region(op.region_id(0));
        rollback_to(fmark);
        compact_symvals_to(ov_mark, lm_mark, {});
        if (!ok) return;
        for (int k = 0; k < n_carry; ++k) set_sym(m.out(op, k).v, SymVal{});
        return;
      }
      case OpKind::While: {
        // Only allow While loops whose condition is provably data-only and
        // concretely terminates within kSegMaxWhileTrips on this iteration.
        const Region& cond_r = m.region(op, 0);
        const Region& body_r = m.region(op, 1);
        const int n_carry = op.n_out;
        std::vector<SymVal> carry((size_t)n_carry);
        for (int k = 0; k < n_carry; ++k) {
          const SymVal* sv = lookup_sym(m.in(op, k));
          carry[(size_t)k] = sv ? *sv : SymVal{};
        }
        const size_t wmark = cur_dirty.size();
        const size_t ov_mark = overlays.size();
        const size_t lm_mark = local_masks.size();
        int64_t trips = 0;
        for (;;) {
          rollback_to(wmark);
          compact_symvals_to(ov_mark, lm_mark, {&carry});
          for (int k = 0; k < n_carry; ++k)
            set_sym(cond_r.args[(size_t)k].v, carry[(size_t)k]);
          const OpId cy = trace_region(op.region_id(0));
          if (!ok || !cy.valid()) {
            fail("While condition failed to trace");
            return;
          }
          const Op cy_op = m.op(cy);
          if (cy_op.n_in != 1 + n_carry) {
            fail("malformed While condition Yield");
            return;
          }
          const DataVec* cond = lookup_data(m.in(cy_op, 0));
          if (!cond || cond->size() != 1) {
            fail("While condition is not data-known");
            return;
          }
          // Forward condition-Yield operands [1..n_carry] to body or exit,
          // matching StanLIR's While IR semantics.
          for (int k = 0; k < n_carry; ++k) {
            const SymVal* yv = lookup_sym(m.in(cy_op, 1 + k));
            carry[(size_t)k] = yv ? *yv : SymVal{};
          }
          if ((*cond)[0] == 0.0) break;
          if (++trips > kSegMaxWhileTrips) {
            fail("While exceeded staging trip cap");
            return;
          }
          rollback_to(wmark);
          compact_symvals_to(ov_mark, lm_mark, {&carry});
          for (int k = 0; k < n_carry; ++k)
            set_sym(body_r.args[(size_t)k].v, carry[(size_t)k]);
          const OpId by = trace_region(op.region_id(1));
          if (!ok || !by.valid()) {
            fail("While body failed to trace");
            return;
          }
          const Op yop = m.op(by);
          for (int k = 0; k < n_carry; ++k) {
            const SymVal* yv = lookup_sym(m.in(yop, k));
            carry[(size_t)k] = yv ? *yv : SymVal{};
          }
        }
        rollback_to(wmark);
        compact_symvals_to(ov_mark, lm_mark, {&carry});
        for (int k = 0; k < n_carry; ++k)
          set_sym(m.out(op, k).v, std::move(carry[(size_t)k]));
        return;
      }
      case OpKind::Count_:
        fail("invalid op kind");
        return;
      default: {
        // Pure scalar/tensor ops: Unary, Binary, Ternary, Cmp, Cast,
        // Broadcast, Concat, Reduce, CheckIndex, ScatterAdd, DotRun, CustomVjp.
        DataVec dv;
        if (eval_data_pure_op(
                m, op, [&](ValueId v) { return lookup_data(v); }, &dv)) {
          SymVal sv;
          sv.kind = SymVal::KnownData;
          sv.data = std::move(dv);
          for (int k = 0; k < op.n_out; ++k) set_sym(m.out(op, k).v, sv);
          return;
        }
        for (int k = 0; k < op.n_in; ++k) read_whole(m.in(op, k));
        for (int k = 0; k < op.n_out; ++k) set_sym(m.out(op, k).v, SymVal{});
        return;
      }
    }
  }

  bool trace_one_iter_inplace(
      OpId for_op, int64_t iv,
      const std::vector<std::optional<DataVec>>& cur_data,
      const std::vector<uint8_t>* force_overlay,
      std::vector<std::optional<DataVec>>* out_exit_data,
      std::vector<uint8_t>* out_seeded_as_data) {
    ensure_sym_capacity();
    overlays.clear();
    local_masks.clear();
    overlay_bytes_ = 0;
    local_mask_bytes_ = 0;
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
      const size_t n = tracks[(size_t)k].bits_size();
      if (rbw[(size_t)k].size() != n) {
        rbw[(size_t)k].assign(n, 0);
        write[(size_t)k].assign(n, 0);
        killed[(size_t)k].assign(n, 0);
      } else {
        std::fill(rbw[(size_t)k].begin(), rbw[(size_t)k].end(), 0);
        std::fill(write[(size_t)k].begin(), write[(size_t)k].end(), 0);
        std::fill(killed[(size_t)k].begin(), killed[(size_t)k].end(), 0);
      }
    }
    out_exit_data->assign((size_t)K, std::nullopt);
    out_seeded_as_data->assign((size_t)K, 0);

    const Region& br = m.region(m.op(for_op), 0);
    SymVal iv_sv;
    iv_sv.kind = SymVal::KnownData;
    iv_sv.data.assign(1, (double)iv);
    set_sym(br.args[0].v, std::move(iv_sv));

    for (int k = 0; k < K; ++k) {
      const ValueId ak = br.args[1 + (size_t)k];
      const bool can_seed_data =
          !is_scatter_sum[(size_t)k] && cur_data[(size_t)k].has_value() &&
          (!force_overlay || !(*force_overlay)[(size_t)k]) &&
          (int64_t)cur_data[(size_t)k]->size() == tracks[(size_t)k].len;
      if (can_seed_data) {
        SymVal sv;
        sv.kind = SymVal::KnownData;
        sv.data = *cur_data[(size_t)k];
        set_sym(ak.v, std::move(sv));
        (*out_seeded_as_data)[(size_t)k] = 1;
      } else {
        const int oid = new_overlay(
            k, std::vector<uint8_t>(tracks[(size_t)k].bits_size(), 0));
        if (oid < 0) return false;
        SymVal sv;
        sv.kind = SymVal::Overlay;
        sv.overlay_id = oid;
        set_sym(ak.v, std::move(sv));
      }
    }

    const OpId yid = trace_region(m.op(for_op).region_id(0), true);
    if (!ok || !yid.valid()) {
      if (ok) reason = "For body missing Yield";
      return false;
    }
    const Op yop = m.op(yid);
    for (int k = 0; k < K; ++k) {
      const SymVal* yv = lookup_sym(m.in(yop, k));
      if (yv && yv->kind == SymVal::KnownData) {
        (*out_exit_data)[(size_t)k] = yv->data;
        if (!is_scatter_sum[(size_t)k]) {
          std::fill(write[(size_t)k].begin(), write[(size_t)k].end(), 1);
          std::fill(killed[(size_t)k].begin(), killed[(size_t)k].end(), 1);
        }
      } else if (yv && yv->kind == SymVal::Overlay &&
                 overlays[(size_t)yv->overlay_id].slot == k) {
        // Only the elements written on this overlay were killed.
        if (!is_scatter_sum[(size_t)k])
          killed[(size_t)k] = overlays[(size_t)yv->overlay_id].written;
      } else if (yv && yv->kind == SymVal::LocalMask &&
                 local_masks[(size_t)yv->mask_id].copy_slot == k &&
                 local_masks[(size_t)yv->mask_id].copied.size() ==
                     write[(size_t)k].size()) {
        const auto& lm = local_masks[(size_t)yv->mask_id];
        if (!is_scatter_sum[(size_t)k]) {
          for (size_t e = 0; e < lm.copied.size(); ++e) {
            if (!lm.copied[e]) {
              write[(size_t)k][e] = 1;
              killed[(size_t)k][e] = 1;
            }
          }
        }
      } else {
        // Cross-slot Overlay transfer: consume the source slot's dependency
        // before marking destination slot `k` overwritten/killed.
        consume_overlay(yv);
        if (!is_scatter_sum[(size_t)k]) {
          std::fill(write[(size_t)k].begin(), write[(size_t)k].end(), 1);
          std::fill(killed[(size_t)k].begin(), killed[(size_t)k].end(), 1);
        }
      }
    }
    return true;
  }
};

// Cost estimate for a segmented For loop body, allowing verified data-only
// While loops (unlike BodyCheck which refuses While unconditionally).
double seg_body_work_ns(const Module& m, const std::vector<OpId>& def,
                        RegionId root, bool* has_tadd) {
  static constexpr int64_t kUnknownTrips = 8;
  double ns = 0.0;
  for (OpId oi : m.region(root).ops) {
    const Op op = m.op(oi);
    switch (op.kind) {
      case OpKind::TargetAdd:
        *has_tadd = true;
        ns += 2.0;
        break;
      case OpKind::Reject:
      case OpKind::FatalError:
        ns += 2.0;
        break;
      case OpKind::CallKernel:
        if (op.aux < m.sites.size()) ns += kernel_site_work_ns(m.sites[op.aux]);
        break;
      case OpKind::For: {
        int64_t lo = 0, hi = 0;
        int64_t trips = kUnknownTrips;
        if (const_int_value(m, def, m.in(op, 0), &lo) &&
            const_int_value(m, def, m.in(op, 1), &hi) && fits_int32(lo) &&
            fits_int32(hi)) {
          trips = hi >= lo ? (hi - lo + 1) : 0;
        }
        ns +=
            (double)trips * seg_body_work_ns(m, def, op.region_id(0), has_tadd);
        break;
      }
      case OpKind::While:
        ns += 2.0 * seg_body_work_ns(m, def, op.region_id(0), has_tadd) +
              seg_body_work_ns(m, def, op.region_id(1), has_tadd);
        break;
      case OpKind::If:
        ns +=
            2.0 + std::max(seg_body_work_ns(m, def, op.region_id(0), has_tadd),
                           seg_body_work_ns(m, def, op.region_id(1), has_tadd));
        break;
      case OpKind::Unary: {
        const int64_t len = op.n_out > 0 ? m.type(m.out(op, 0)).size() : 1;
        ns += (is_heavy_unary((UnaryOp)op.sub) ? 15.0 : 2.0) * (double)len;
        break;
      }
      case OpKind::Binary: {
        const int64_t len = op.n_out > 0 ? m.type(m.out(op, 0)).size() : 1;
        ns += (is_heavy_binary((BinaryOp)op.sub) ? 15.0 : 2.0) * (double)len;
        break;
      }
      case OpKind::Ternary: {
        const int64_t len = op.n_out > 0 ? m.type(m.out(op, 0)).size() : 1;
        ns += 3.0 * (double)len;
        break;
      }
      case OpKind::Reduce: {
        const int64_t len = op.n_in > 0 ? m.type(m.in(op, 0)).size() : 1;
        const bool lse = (ReduceOp)op.sub == ReduceOp::LogSumExp;
        ns += (lse ? 18.0 : 2.5) * (double)len;
        break;
      }
      case OpKind::DotRun: {
        const int64_t len = std::max<int64_t>(1, (int64_t)op.aux);
        ns += 2.5 * (double)len;
        break;
      }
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
        ns += 2.0 * (double)len;
        break;
      }
      default:
        break;
    }
  }
  return ns;
}

enum class SlotClass : uint8_t {
  Dead,         // unused after loop & never read-before-write across segments
  ReadOnly,     // never written after prologue; initialized from prol_k
  Private,      // every read in segment is preceded by write in same segment
  Hybrid,       // some elements ReadOnly from prologue, others Private
  DataCarried,  // purely KnownData on every iteration; seg_init_k from
                // data_pool
  ScatterSum,   // arr[idx] += delta rewritten to TargetAdd; sum(arr) replaced
};

struct SegPlan {
  SegmentedParForAnalysis info;
  OpId for_op{};
  int K = 0;
  std::vector<SlotClass> slot_class;
  std::vector<ScatterSumPlan>
      scatter_plans;                // parallel to K (valid if ScatterSum)
  std::vector<DataVec> final_data;  // parallel to K (valid if DataCarried)
  std::vector<std::vector<DataVec>>
      seg_inits;  // [slot][seg_idx] for DataCarried
  std::vector<uint8_t>
      data_all_const;  // true if all seg_inits equal seg_inits[0]
  std::vector<uint8_t> out_used_outside;  // parallel to K
  std::vector<uint8_t> nan_guard_slots;   // parallel to K
  std::unordered_set<uint32_t> spec_nan_guard_ifs;
  std::unordered_map<uint32_t, int> spec_nan_guard_src_slot;
  std::vector<std::vector<uint8_t>> ever_written_masks;
  bool body_has_target_add = false;
  bool any_compensated = false;
};

SegPlan analyze_segmented_parfor_impl(
    const Module& m, const StageMap& stage, const std::vector<OpId>& def,
    const std::vector<std::vector<std::pair<OpId, int>>>& uses,
    RegionId parent_r, OpId for_op) {
  SegPlan plan;
  plan.for_op = for_op;
  auto refuse = [&](const std::string& why) -> SegPlan {
    plan.info.safe = false;
    plan.info.reason = why;
    return plan;
  };
  if (!for_op.valid() || for_op.v >= m.num_ops())
    return refuse("invalid op id");
  const Op op = m.op(for_op);
  if (op.kind != OpKind::For) return refuse("not a For op");
  if ((op.law & kForReverse) != 0) return refuse("reverse For loop");
  if (op.n_out == 0 || op.n_in != 2 + op.n_out)
    return refuse("not a carried-value For loop");
  if (op.n_out > kSegMaxCarried) return refuse("too many loop-carried slots");
  const Region& body = m.region(op, 0);
  if ((int)body.args.size() != 1 + op.n_out)
    return refuse("malformed For body args");

  int64_t lo = 0, hi = 0;
  if (!const_int_value(m, def, m.in(op, 0), &lo) ||
      !const_int_value(m, def, m.in(op, 1), &hi))
    return refuse("For bounds are not compile-time constants");
  if (!fits_int32(lo) || !fits_int32(hi))
    return refuse("For bounds are outside the 32-bit int range");
  if (hi < lo) return refuse("For trip count is zero");
  const int64_t trips = hi - lo + 1;
  if (trips < 2) return refuse("For trip count is less than 2");

  const int K = op.n_out;
  plan.K = K;
  plan.info.lo = lo;
  plan.info.hi = hi;
  plan.slot_class.assign((size_t)K, SlotClass::Dead);
  plan.scatter_plans.resize((size_t)K);
  plan.final_data.resize((size_t)K);
  plan.seg_inits.resize((size_t)K);
  plan.data_all_const.assign((size_t)K, 0);
  plan.out_used_outside.assign((size_t)K, 0);

  std::vector<SlotTrack> tracks((size_t)K);
  std::vector<uint8_t> is_scatter_sum((size_t)K, 0);
  std::vector<std::optional<DataVec>> init_data((size_t)K, std::nullopt);
  bool any_scatter_sum = false;
  int n_scatter_sum = 0;

  for (int k = 0; k < K; ++k) {
    const ValueId out_v = m.out(op, k);
    const int64_t sz = m.type(out_v).size();
    tracks[(size_t)k].len = sz;
    tracks[(size_t)k].elem_tracked = (sz >= 1 && sz <= kSegMaxElemTrack);
    if (out_v.v < uses.size() && !uses[out_v.v].empty())
      plan.out_used_outside[(size_t)k] = 1;

    const ValueId iv = m.in(op, 2 + k);
    if (iv.v < def.size() && def[iv.v].valid()) {
      const Op dop = m.op(def[iv.v]);
      if (dop.kind == OpKind::Const || dop.kind == OpKind::Arg) {
        DataVec dv;
        if (eval_data_const_or_arg(m, dop, &dv))
          init_data[(size_t)k] = std::move(dv);
      } else if (stage.of(iv).kind <= Stage::Data) {
        SegTracer init_tr{m, stage, def, tracks, is_scatter_sum, K};
        DataVec dv;
        if (init_tr.eval_outer_data_value(iv, &dv))
          init_data[(size_t)k] = std::move(dv);
      }
    }

    if (analyze_scatter_sum_slot(m, def, uses, parent_r, for_op, lo, hi, k,
                                 &plan.scatter_plans[(size_t)k])) {
      is_scatter_sum[(size_t)k] = 1;
      any_scatter_sum = true;
      ++n_scatter_sum;
    }
  }

  // Check whether the body itself has TargetAdd (separate from ScatterSum).
  bool body_has_tadd = false;
  const double trip_work_ns =
      seg_body_work_ns(m, def, op.region_id(0), &body_has_tadd);
  plan.body_has_target_add = body_has_tadd;
  if (!body_has_tadd && !any_scatter_sum)
    return refuse("For body has no TargetAdd or SumOnly scatter output");
  if (n_scatter_sum > 1)
    return refuse("multiple ScatterSum slots are not supported");
  if (body_has_tadd && any_scatter_sum) {
    for (int k = 0; k < K; ++k) {
      if (is_scatter_sum[(size_t)k] &&
          !plan.scatter_plans[(size_t)k].sum_only_tadd)
        return refuse("ScatterSum combined with body TargetAdd is non-trivial");
    }
  }

  // Two-pass streaming analysis over [lo, hi]:
  // - Pass A streams iterations to compute ever_written, is_data,
  //   data_all_const, and nan_guard_slots using O(K * len) memory.
  // - Pass B streams [post_lo, hi] to build maximal clean segments, verify
  //   the per-element independence theorem, compute any_rbw, and capture
  //   seg_inits only for non-constant DataCarried slots (capped incrementally).
  int64_t total_trace_ops = 0;
  auto try_prologue = [&](int64_t p_end, SegPlan* out_plan) -> bool {
    const int64_t post_lo = p_end + 1;
    const int64_t post_trips = hi - post_lo + 1;
    if (post_trips < kSegMinSegments) return false;

    std::vector<uint8_t> force_overlay((size_t)K, 0);
    for (int k = 0; k < K; ++k) {
      if (tracks[(size_t)k].len <= 0 ||
          tracks[(size_t)k].len > kSegMaxDataSlotLen)
        force_overlay[(size_t)k] = 1;
    }

    std::vector<std::vector<uint8_t>> ever_written((size_t)K);
    std::vector<uint8_t> is_data((size_t)K, 0);
    std::vector<uint8_t> data_all_const((size_t)K, 0);
    std::vector<DataVec> final_data((size_t)K);
    std::vector<uint8_t> saved_nan_guards((size_t)K, 0);
    std::unordered_set<uint32_t> saved_spec_nan_ifs;
    std::unordered_map<uint32_t, int> saved_spec_nan_src;

    bool converged = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
      SegTracer tr{m, stage, def, tracks, is_scatter_sum, K};
      tr.trace_ops_ = total_trace_ops;
      tr.track_scatter_indices_ = any_scatter_sum;
      std::vector<std::optional<DataVec>> cur_data = init_data;
      std::vector<std::optional<DataVec>> next_data;
      std::vector<uint8_t> seeded;

      // Pass A prologue [lo, p_end].
      for (int64_t i = lo; i <= p_end; ++i) {
        if (!tr.trace_one_iter_inplace(for_op, i, cur_data, &force_overlay,
                                       &next_data, &seeded)) {
          total_trace_ops = tr.trace_ops_;
          out_plan->info.reason = tr.reason;
          return false;
        }
        cur_data.swap(next_data);
      }

      for (int k = 0; k < K; ++k)
        ever_written[(size_t)k].assign(tracks[(size_t)k].bits_size(), 0);
      std::vector<uint8_t> any_seeded((size_t)K, 0);
      std::vector<uint8_t> all_known((size_t)K, 1);
      std::vector<uint8_t> all_same((size_t)K, 1);
      std::vector<DataVec> first_entry((size_t)K);
      for (int k = 0; k < K; ++k) {
        if (is_scatter_sum[(size_t)k] || force_overlay[(size_t)k])
          all_known[(size_t)k] = 0;
      }

      // Pass A post-prologue [post_lo, hi] (streaming!).
      for (int64_t i = post_lo; i <= hi; ++i) {
        if (!tr.trace_one_iter_inplace(for_op, i, cur_data, &force_overlay,
                                       &next_data, &seeded)) {
          total_trace_ops = tr.trace_ops_;
          out_plan->info.reason = tr.reason;
          return false;
        }
        for (int k = 0; k < K; ++k) {
          if (is_scatter_sum[(size_t)k]) continue;
          if (seeded[(size_t)k]) any_seeded[(size_t)k] = 1;
          if (all_known[(size_t)k]) {
            if (!seeded[(size_t)k] || !next_data[(size_t)k] ||
                (int64_t)next_data[(size_t)k]->size() !=
                    tracks[(size_t)k].len) {
              all_known[(size_t)k] = 0;
            } else if (i == post_lo) {
              first_entry[(size_t)k] = *cur_data[(size_t)k];
            } else if (all_same[(size_t)k] &&
                       !data_vec_bits_equal(*cur_data[(size_t)k],
                                            first_entry[(size_t)k])) {
              all_same[(size_t)k] = 0;
            }
          }
          const size_t n = tracks[(size_t)k].bits_size();
          for (size_t e = 0; e < n; ++e)
            if (tr.write[(size_t)k][e]) ever_written[(size_t)k][e] = 1;
        }
        cur_data.swap(next_data);
      }
      total_trace_ops = tr.trace_ops_;

      // A nan-guarded slot must be initialized from prologue, never treated as
      // DataCarried. Re-trace as Overlay if needed.
      bool need_retry = false;
      is_data.assign((size_t)K, 0);
      for (int k = 0; k < K; ++k) {
        if (is_scatter_sum[(size_t)k]) continue;
        const bool is_ng =
            k < (int)tr.nan_guard_slots.size() && tr.nan_guard_slots[(size_t)k];
        if (all_known[(size_t)k] && !is_ng) {
          is_data[(size_t)k] = 1;
        } else if (any_seeded[(size_t)k]) {
          force_overlay[(size_t)k] = 1;
          need_retry = true;
        }
      }
      if (need_retry) continue;

      data_all_const = all_same;
      saved_nan_guards = tr.nan_guard_slots;
      saved_spec_nan_ifs = tr.spec_nan_guard_ifs;
      saved_spec_nan_src = tr.spec_nan_guard_src_slot;
      if (saved_nan_guards.size() != (size_t)K)
        saved_nan_guards.assign((size_t)K, 0);
      for (int k = 0; k < K; ++k) {
        if (is_data[(size_t)k]) {
          ever_written[(size_t)k].assign(tracks[(size_t)k].bits_size(), 0);
          final_data[(size_t)k] = *cur_data[(size_t)k];
        }
      }
      converged = true;
      break;
    }
    if (!converged) {
      out_plan->info.reason = "non-data slot retry limit exceeded";
      return false;
    }

    // Pass B: stream [post_lo, hi] once more to form maximal clean segments,
    // verify independence, accumulate any_rbw, and record DataCarried segment
    // initializers ONLY at segment starts (with incremental memory cap).
    SegTracer tr{m, stage, def, tracks, is_scatter_sum, K};
    tr.trace_ops_ = total_trace_ops;
    std::vector<std::optional<DataVec>> cur_data = init_data;
    std::vector<std::optional<DataVec>> next_data;
    std::vector<uint8_t> seeded;
    for (int64_t i = lo; i <= p_end; ++i) {
      if (!tr.trace_one_iter_inplace(for_op, i, cur_data, &force_overlay,
                                     &next_data, &seeded)) {
        total_trace_ops = tr.trace_ops_;
        out_plan->info.reason = tr.reason;
        return false;
      }
      cur_data.swap(next_data);
    }
    tr.spec_nan_guard_ifs.clear();
    tr.spec_nan_guard_src_slot.clear();

    std::vector<std::vector<uint8_t>> W((size_t)K);
    std::vector<std::vector<uint8_t>> any_rbw((size_t)K);
    for (int k = 0; k < K; ++k) {
      W[(size_t)k].assign(tracks[(size_t)k].bits_size(), 0);
      any_rbw[(size_t)k].assign(tracks[(size_t)k].bits_size(), 0);
      out_plan->seg_inits[(size_t)k].clear();
    }

    std::vector<std::pair<int64_t, int64_t>> segs;
    int64_t seg_start = post_lo;
    int64_t table_elems_used = 0;
    auto is_clean_start_now = [&]() -> bool {
      for (int k = 0; k < K; ++k) {
        if (is_data[(size_t)k] || is_scatter_sum[(size_t)k]) continue;
        const size_t n = tracks[(size_t)k].bits_size();
        for (size_t e = 0; e < n; ++e) {
          if (ever_written[(size_t)k][e] && tr.rbw[(size_t)k][e]) return false;
        }
      }
      return true;
    };
    auto record_seg_init = [&]() -> bool {
      for (int k = 0; k < K; ++k) {
        if (!is_data[(size_t)k]) continue;
        if (data_all_const[(size_t)k]) {
          if (out_plan->seg_inits[(size_t)k].empty())
            out_plan->seg_inits[(size_t)k].push_back(*cur_data[(size_t)k]);
          continue;
        }
        table_elems_used += tracks[(size_t)k].len;
        if (table_elems_used > kSegMaxDataTableElems) {
          out_plan->info.reason = "DataCarried init table exceeds size budget";
          return false;
        }
        out_plan->seg_inits[(size_t)k].push_back(*cur_data[(size_t)k]);
      }
      return true;
    };

    for (int64_t i = post_lo; i <= hi; ++i) {
      if (!tr.trace_one_iter_inplace(for_op, i, cur_data, &force_overlay,
                                     &next_data, &seeded)) {
        total_trace_ops = tr.trace_ops_;
        out_plan->info.reason = tr.reason;
        return false;
      }
      const bool clean = is_clean_start_now();
      if (i == post_lo) {
        if (!clean) {
          total_trace_ops = tr.trace_ops_;
          out_plan->info.reason = "cross-segment dependency at first segment";
          return false;
        }
        seg_start = i;
        if (!record_seg_init()) {
          total_trace_ops = tr.trace_ops_;
          return false;
        }
      } else if (clean) {
        segs.push_back({seg_start, i - 1});
        seg_start = i;
        for (int k = 0; k < K; ++k)
          std::fill(W[(size_t)k].begin(), W[(size_t)k].end(), 0);
        if (!record_seg_init()) {
          total_trace_ops = tr.trace_ops_;
          return false;
        }
      }

      // Verify independence against current segment's W mask and update W.
      for (int k = 0; k < K; ++k) {
        if (is_data[(size_t)k] || is_scatter_sum[(size_t)k]) continue;
        const size_t n = tracks[(size_t)k].bits_size();
        for (size_t el = 0; el < n; ++el) {
          if (tr.rbw[(size_t)k][el] && !W[(size_t)k][el]) {
            any_rbw[(size_t)k][el] = 1;
            if (ever_written[(size_t)k][el]) {
              total_trace_ops = tr.trace_ops_;
              out_plan->info.reason =
                  "unproven cross-segment read-before-write dependency";
              return false;
            }
          }
        }
        for (size_t el = 0; el < n; ++el) {
          if (tr.killed[(size_t)k][el]) W[(size_t)k][el] = 1;
        }
      }
      cur_data.swap(next_data);
    }
    segs.push_back({seg_start, hi});
    total_trace_ops = tr.trace_ops_;

    if ((int64_t)segs.size() < kSegMinSegments) {
      out_plan->info.reason = "fewer than 2 independent segments";
      return false;
    }

    // Reject if a modified non-data, non-scatter slot is read outside the loop.
    for (int k = 0; k < K; ++k) {
      if (is_data[(size_t)k] || is_scatter_sum[(size_t)k]) continue;
      if (!out_plan->out_used_outside[(size_t)k]) continue;
      bool modified = false;
      for (uint8_t w : ever_written[(size_t)k])
        if (w) modified = true;
      if (modified) {
        out_plan->info.reason = "modified carried slot is live after the loop";
        return false;
      }
    }

    // Classify every slot cleanly.
    out_plan->nan_guard_slots = saved_nan_guards;
    out_plan->spec_nan_guard_ifs = saved_spec_nan_ifs;
    out_plan->spec_nan_guard_src_slot = saved_spec_nan_src;
    out_plan->ever_written_masks = ever_written;
    for (uint32_t if_id : tr.spec_nan_guard_ifs)
      out_plan->spec_nan_guard_ifs.insert(if_id);
    for (const auto& [if_id, sl] : tr.spec_nan_guard_src_slot)
      out_plan->spec_nan_guard_src_slot[if_id] = sl;
    if (!out_plan->spec_nan_guard_ifs.empty()) {
      for (int k = 0; k < K; ++k) {
        if (is_scatter_sum[(size_t)k]) continue;
        if (out_plan->out_used_outside[(size_t)k]) {
          out_plan->info.reason =
              "speculative NaN guard with live-out carried slot";
          return false;
        }
      }
    }
    out_plan->info.prologue_end = p_end;
    out_plan->info.segments = std::move(segs);
    out_plan->info.n_readonly_slots = 0;
    out_plan->info.n_private_slots = 0;
    out_plan->info.n_hybrid_slots = 0;
    out_plan->info.n_scatter_sum_slots = 0;
    out_plan->info.n_data_carried_slots = 0;
    for (int k = 0; k < K; ++k) {
      if (is_scatter_sum[(size_t)k]) {
        out_plan->slot_class[(size_t)k] = SlotClass::ScatterSum;
        ++out_plan->info.n_scatter_sum_slots;
      } else if (is_data[(size_t)k]) {
        out_plan->slot_class[(size_t)k] = SlotClass::DataCarried;
        out_plan->final_data[(size_t)k] = final_data[(size_t)k];
        out_plan->data_all_const[(size_t)k] = data_all_const[(size_t)k];
        ++out_plan->info.n_data_carried_slots;
      } else {
        bool any_w = false, any_r = false, any_ro_r = false;
        const size_t n = tracks[(size_t)k].bits_size();
        for (size_t el = 0; el < n; ++el) {
          if (ever_written[(size_t)k][el]) any_w = true;
          if (any_rbw[(size_t)k][el]) {
            any_r = true;
            if (!ever_written[(size_t)k][el]) any_ro_r = true;
          }
        }
        if (!any_w && (any_r || out_plan->out_used_outside[(size_t)k])) {
          out_plan->slot_class[(size_t)k] = SlotClass::ReadOnly;
          ++out_plan->info.n_readonly_slots;
        } else if (any_w && any_ro_r) {
          out_plan->slot_class[(size_t)k] = SlotClass::Hybrid;
          ++out_plan->info.n_hybrid_slots;
        } else if (any_w) {
          out_plan->slot_class[(size_t)k] = SlotClass::Private;
          ++out_plan->info.n_private_slots;
        } else {
          out_plan->slot_class[(size_t)k] = SlotClass::Dead;
        }
      }
    }
    out_plan->info.safe = true;
    out_plan->info.reason.clear();
    out_plan->info.work_ns = (double)post_trips * trip_work_ns;
    return true;
  };

  // Prefer no prologue when it gives >= 2 clean segments; otherwise try a
  // 1-trip prologue (handles `rowx == 0` / `si == 0` population init).
  SegPlan p_none = plan;
  const bool ok_none = try_prologue(lo - 1, &p_none);
  if (ok_none) return p_none;
  if (trips >= 3) {
    SegPlan p_one = plan;
    if (try_prologue(lo, &p_one)) return p_one;
    return p_one;
  }
  return p_none;
}

// Clones a module op tree while optionally dropping ScatterSum carried slots
// and rewriting their `arr[idx] += delta` updates into `TargetAdd(delta)`.
struct SegCloner {
  const Module& src;
  Module& dst;
  std::unordered_map<uint32_t, ValueId> vmap;
  std::unordered_map<uint32_t, uint32_t> msg_map;
  std::unordered_set<uint32_t> drop_ops;
  std::unordered_map<uint32_t, ValueId> insert_to_delta;
  std::unordered_map<uint32_t, std::vector<uint8_t>> drop_if_outs;
  std::unordered_map<uint32_t, std::vector<uint8_t>> drop_for_slots;
  std::unordered_set<uint32_t> spec_nan_guard_ifs;
  std::unordered_map<uint32_t, ValueId> spec_guard_ew_tbl;
  bool any_compensated = false;
  bool has_effect = false;

  ValueId add_val(Type t) {
    t.flags &= (uint8_t)~kNeedsAdjoint;
    const ValueId id{(uint32_t)dst.types.size()};
    dst.types.push_back(t);
    return id;
  }

  uint32_t clone_msg(uint32_t old_idx) {
    auto it = msg_map.find(old_idx);
    if (it != msg_map.end()) return it->second;
    const uint32_t ni = (uint32_t)dst.messages.size();
    dst.messages.push_back(src.messages[old_idx]);
    if (old_idx < src.message_specs.size()) {
      if (dst.message_specs.size() < ni) dst.message_specs.resize(ni);
      dst.message_specs.push_back(src.message_specs[old_idx]);
    }
    msg_map[old_idx] = ni;
    return ni;
  }

  ValueId map_val(ValueId v) {
    auto it = vmap.find(v.v);
    if (it == vmap.end())
      throw std::logic_error("parfor segmented outline: unmapped value");
    return it->second;
  }

  void clone_region(RegionId src_r, RegionId dst_r,
                    const std::vector<uint8_t>* drop_yield = nullptr) {
    const Region& sreg = src.region(src_r);
    for (OpId oi : sreg.ops) {
      if (drop_ops.count(oi.v)) continue;
      const Op sop = src.op(oi);
      // Rewrite ScatterSum Insert(arr, idx, old + delta) -> TargetAdd(delta).
      auto ins_it = insert_to_delta.find(oi.v);
      if (ins_it != insert_to_delta.end()) {
        Op tadd;
        tadd.kind = OpKind::TargetAdd;
        tadd.flags = kEffect;
        tadd.first_in = (uint32_t)dst.operands.size();
        tadd.n_in = 1;
        dst.operands.push_back(map_val(ins_it->second));
        tadd.first_out = (uint32_t)dst.operands.size();
        tadd.n_out = 0;
        dst.regions[dst_r.v].ops.push_back(dst.add_op(tadd));
        has_effect = true;
        continue;
      }

      // Drop selected outputs from Yield ops.
      if (sop.kind == OpKind::Yield && drop_yield != nullptr) {
        Op nop = sop;
        nop.first_in = (uint32_t)dst.operands.size();
        uint16_t kept = 0;
        for (int k = 0; k < sop.n_in; ++k) {
          if (k < (int)drop_yield->size() && (*drop_yield)[(size_t)k]) continue;
          dst.operands.push_back(map_val(src.in(sop, k)));
          ++kept;
        }
        nop.n_in = kept;
        nop.first_out = (uint32_t)dst.operands.size();
        nop.n_out = 0;
        dst.regions[dst_r.v].ops.push_back(dst.add_op(nop));
        continue;
      }

      Op nop = sop;
      const std::vector<uint8_t>* my_drop_if = nullptr;
      const std::vector<uint8_t>* my_drop_for = nullptr;
      if (sop.kind == OpKind::If) {
        auto it = drop_if_outs.find(oi.v);
        if (it != drop_if_outs.end()) my_drop_if = &it->second;
      } else if (sop.kind == OpKind::For) {
        auto it = drop_for_slots.find(oi.v);
        if (it != drop_for_slots.end()) my_drop_for = &it->second;
      }

      // Map inputs.
      nop.first_in = (uint32_t)dst.operands.size();
      uint16_t n_in = 0;
      for (int k = 0; k < sop.n_in; ++k) {
        if (my_drop_for && k >= 2 && (k - 2) < (int)my_drop_for->size() &&
            (*my_drop_for)[(size_t)(k - 2)])
          continue;
        dst.operands.push_back(map_val(src.in(sop, k)));
        ++n_in;
      }
      nop.n_in = n_in;

      // Map outputs.
      nop.first_out = (uint32_t)dst.operands.size();
      uint16_t n_out = 0;
      const auto* drop_out = my_drop_if ? my_drop_if : my_drop_for;
      for (int k = 0; k < sop.n_out; ++k) {
        if (drop_out && k < (int)drop_out->size() && (*drop_out)[(size_t)k])
          continue;
        const ValueId old_y = src.out(sop, k);
        const ValueId new_y = add_val(src.type(old_y));
        vmap[old_y.v] = new_y;
        dst.operands.push_back(new_y);
        ++n_out;
      }
      nop.n_out = n_out;

      if (sop.kind == OpKind::Const) {
        if (&src == &dst) {
          nop.aux = sop.aux;
        } else {
          const Type t = src.type(src.out(sop, 0));
          const int64_t sz = t.size();
          const uint32_t off = (uint32_t)dst.pool.size();
          dst.pool.insert(dst.pool.end(), src.pool.begin() + sop.aux,
                          src.pool.begin() + sop.aux + sz);
          nop.aux = off;
        }
      } else if (sop.kind == OpKind::Arg) {
        if (&src == &dst) {
          nop.aux = sop.aux;
        } else {
          const Type t = src.type(src.out(sop, 0));
          const int64_t sz = t.size();
          const uint32_t off = (uint32_t)dst.data_pool.size();
          dst.data_pool.insert(dst.data_pool.end(),
                               src.data_pool.begin() + sop.aux,
                               src.data_pool.begin() + sop.aux + sz);
          nop.aux = off;
        }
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
        has_effect = true;
      }

      if (sop.n_regions > 0) {
        const uint32_t first_r = (uint32_t)dst.regions.size();
        nop.first_region = first_r;
        nop.n_regions = sop.n_regions;
        for (int k = 0; k < sop.n_regions; ++k) dst.regions.emplace_back();
        const bool is_spec_guard = sop.kind == OpKind::If &&
                                   sop.n_regions == 2 &&
                                   spec_nan_guard_ifs.count(oi.v) != 0;
        if (is_spec_guard) {
          // Clone the else arm normally; replace the speculative then arm with
          // a runtime fallback sentinel (guarded by the slot's ever_written
          // bitmask when the slot is Hybrid so static ReadOnly holes run fast
          // without falling back).
          const RegionId sr0 = sop.region_id(0);
          const RegionId sr1 = sop.region_id(1);
          const RegionId dr1{first_r + 1u};
          clone_region(sr1, dr1, drop_out);
          const RegionId dr0{first_r};
          auto emit_fallback_fatal = [&](RegionId tr_id) {
            const uint32_t msg_idx = (uint32_t)dst.messages.size();
            dst.messages.emplace_back(kParForFallbackMsg);
            Op fb;
            fb.kind = OpKind::FatalError;
            fb.aux = msg_idx;
            fb.flags = kEffect | kMayThrow;
            fb.first_in = (uint32_t)dst.operands.size();
            fb.n_in = 0;
            fb.first_out = (uint32_t)dst.operands.size();
            fb.n_out = 0;
            dst.regions[tr_id.v].ops.push_back(dst.add_op(fb));
          };
          auto ew_it = spec_guard_ew_tbl.find(oi.v);
          const auto& sr0_ops = src.region(sr0).ops;
          Op src_ext_op{};
          bool have_ext = false;
          if (ew_it != spec_guard_ew_tbl.end() && !sr0_ops.empty()) {
            const Op op0 = src.op(sr0_ops[0]);
            if (op0.kind == OpKind::Extract && op0.n_in >= 2) {
              src_ext_op = op0;
              have_ext = true;
            }
          }
          if (have_ext) {
            const ValueId ew_v = add_val(Type::scalar(Elem::I32));
            Op eop;
            eop.kind = OpKind::Extract;
            eop.first_in = (uint32_t)dst.operands.size();
            eop.n_in = src_ext_op.n_in;
            dst.operands.push_back(ew_it->second);
            for (int ii = 1; ii < src_ext_op.n_in; ++ii)
              dst.operands.push_back(map_val(src.in(src_ext_op, ii)));
            eop.first_out = (uint32_t)dst.operands.size();
            eop.n_out = 1;
            dst.operands.push_back(ew_v);
            dst.regions[dr0.v].ops.push_back(dst.add_op(eop));

            const ValueId zv = add_val(Type::scalar(Elem::I32));
            Op zop;
            zop.kind = OpKind::Const;
            zop.aux = (uint32_t)dst.pool.size();
            dst.pool.push_back(0.0);
            zop.first_in = (uint32_t)dst.operands.size();
            zop.n_in = 0;
            zop.first_out = (uint32_t)dst.operands.size();
            zop.n_out = 1;
            dst.operands.push_back(zv);
            dst.regions[dr0.v].ops.push_back(dst.add_op(zop));

            const ValueId cv = add_val(Type::scalar(Elem::I1));
            Op cop;
            cop.kind = OpKind::Cmp;
            cop.sub = (uint16_t)CmpOp::Ne;
            cop.first_in = (uint32_t)dst.operands.size();
            cop.n_in = 2;
            dst.operands.push_back(ew_v);
            dst.operands.push_back(zv);
            cop.first_out = (uint32_t)dst.operands.size();
            cop.n_out = 1;
            dst.operands.push_back(cv);
            dst.regions[dr0.v].ops.push_back(dst.add_op(cop));

            const uint32_t g_r0 = (uint32_t)dst.regions.size();
            dst.regions.emplace_back();
            dst.regions.emplace_back();
            emit_fallback_fatal(RegionId{g_r0});
            {
              Op gy;
              gy.kind = OpKind::Yield;
              gy.first_in = (uint32_t)dst.operands.size();
              gy.n_in = 0;
              gy.first_out = (uint32_t)dst.operands.size();
              gy.n_out = 0;
              dst.regions[g_r0].ops.push_back(dst.add_op(gy));
              Op gy2 = gy;
              dst.regions[g_r0 + 1u].ops.push_back(dst.add_op(gy2));
            }
            Op gif;
            gif.kind = OpKind::If;
            gif.first_in = (uint32_t)dst.operands.size();
            gif.n_in = 1;
            dst.operands.push_back(cv);
            gif.first_out = (uint32_t)dst.operands.size();
            gif.n_out = 0;
            gif.first_region = g_r0;
            gif.n_regions = 2;
            dst.regions[dr0.v].ops.push_back(dst.add_op(gif));

            clone_region(sr0, dr0, drop_out);
          } else {
            const Op ey = src.op(src.region(sr1).ops.back());
            emit_fallback_fatal(dr0);
            // Build dummy Yield matching the kept If outputs.
            std::vector<ValueId> dummy_ins;
            for (int k = 0; k < sop.n_out; ++k) {
              if (drop_out && k < (int)drop_out->size() &&
                  (*drop_out)[(size_t)k])
                continue;
              const ValueId ev = src.in(ey, k);
              auto it = vmap.find(ev.v);
              if (it != vmap.end()) {
                bool in_sr1 = false;
                for (OpId r_oi : src.region(sr1).ops) {
                  const Op rop = src.op(r_oi);
                  for (int o = 0; o < rop.n_out; ++o)
                    if (src.out(rop, o) == ev) in_sr1 = true;
                }
                if (!in_sr1) {
                  dummy_ins.push_back(it->second);
                  continue;
                }
              }
              const Type et = src.type(ev);
              const ValueId zv = add_val(et);
              Op zop;
              zop.kind = OpKind::Const;
              zop.aux = (uint32_t)dst.pool.size();
              dst.pool.insert(dst.pool.end(), (size_t)et.size(), 0.0);
              zop.first_in = (uint32_t)dst.operands.size();
              zop.n_in = 0;
              zop.first_out = (uint32_t)dst.operands.size();
              zop.n_out = 1;
              dst.operands.push_back(zv);
              dst.regions[dr0.v].ops.push_back(dst.add_op(zop));
              dummy_ins.push_back(zv);
            }
            Op ty;
            ty.kind = OpKind::Yield;
            ty.first_in = (uint32_t)dst.operands.size();
            ty.n_in = (uint16_t)dummy_ins.size();
            for (ValueId dv : dummy_ins) dst.operands.push_back(dv);
            ty.first_out = (uint32_t)dst.operands.size();
            ty.n_out = 0;
            dst.regions[dr0.v].ops.push_back(dst.add_op(ty));
          }
        } else {
          for (int k = 0; k < sop.n_regions; ++k) {
            const RegionId sr = sop.region_id(k);
            const RegionId dr{first_r + (uint32_t)k};
            const Region& sub_src = src.region(sr);
            for (size_t ai = 0; ai < sub_src.args.size(); ++ai) {
              if (my_drop_for && ai >= 1 && (ai - 1) < my_drop_for->size() &&
                  (*my_drop_for)[ai - 1])
                continue;
              const ValueId sa = sub_src.args[ai];
              const ValueId da = add_val(src.type(sa));
              vmap[sa.v] = da;
              dst.regions[dr.v].args.push_back(da);
            }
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

// Replaces all uses of `from` with `to` in function `fn_idx`.
void remap_value_in_fn(Module& m, uint32_t fn_idx, ValueId from, ValueId to) {
  std::function<void(RegionId)> walk = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        if (m.in(op, k) == from) m.operands[op.first_in + (uint32_t)k] = to;
      }
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
    }
  };
  walk(m.functions[fn_idx].body);
  if (fn_idx < m.functions.size()) {
    for (ValueId& rv : m.functions[fn_idx].results) {
      if (rv == from) rv = to;
    }
  }
}

// Removes `target` from any region inside function `fn_idx`.
void erase_op_in_fn(Module& m, uint32_t fn_idx, OpId target) {
  std::function<void(RegionId)> walk = [&](RegionId r) {
    auto& ops = m.regions[r.v].ops;
    auto it = std::find(ops.begin(), ops.end(), target);
    if (it != ops.end()) ops.erase(it);
    for (OpId oi : ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) walk(op.region_id(k));
    }
  };
  walk(m.functions[fn_idx].body);
}

// Emits a constant zero value of type `t` in `m` and appends it to `out_ops`.
ValueId emit_zero_const(Module& m, Type t, std::vector<OpId>* out_ops) {
  t.flags &= (uint8_t)~kNeedsAdjoint;
  const int64_t sz = t.size();
  const uint32_t off = (uint32_t)m.pool.size();
  m.pool.insert(m.pool.end(), (size_t)std::max<int64_t>(0, sz), 0.0);
  const ValueId y{(uint32_t)m.types.size()};
  m.types.push_back(t);
  Op cop;
  cop.kind = OpKind::Const;
  cop.aux = off;
  cop.first_in = (uint32_t)m.operands.size();
  cop.n_in = 0;
  cop.first_out = (uint32_t)m.operands.size();
  cop.n_out = 1;
  m.operands.push_back(y);
  out_ops->push_back(m.add_op(cop));
  return y;
}

// Emits a constant vector of `vals` in `m` and appends it to `out_ops`.
ValueId emit_const_vec(Module& m, Type t, const DataVec& vals,
                       std::vector<OpId>* out_ops) {
  t.flags &= (uint8_t)~kNeedsAdjoint;
  const uint32_t off = (uint32_t)m.pool.size();
  m.pool.insert(m.pool.end(), vals.begin(), vals.end());
  const ValueId y{(uint32_t)m.types.size()};
  m.types.push_back(t);
  Op cop;
  cop.kind = OpKind::Const;
  cop.aux = off;
  cop.first_in = (uint32_t)m.operands.size();
  cop.n_in = 0;
  cop.first_out = (uint32_t)m.operands.size();
  cop.n_out = 1;
  m.operands.push_back(y);
  out_ops->push_back(m.add_op(cop));
  return y;
}

// Emits an Arg (data_pool) value with exact shape `t` in `m`.
ValueId emit_data_arg_typed(Module& m, Type t, const DataVec& vals,
                            std::vector<OpId>* out_ops) {
  t.flags &= (uint8_t)~(kNeedsAdjoint | kStaticVar);
  const uint32_t off = (uint32_t)m.data_pool.size();
  m.data_pool.insert(m.data_pool.end(), vals.begin(), vals.end());
  const ValueId y{(uint32_t)m.types.size()};
  m.types.push_back(t);
  Op aop;
  aop.kind = OpKind::Arg;
  aop.aux = off;
  aop.first_in = (uint32_t)m.operands.size();
  aop.n_in = 0;
  aop.first_out = (uint32_t)m.operands.size();
  aop.n_out = 1;
  m.operands.push_back(y);
  out_ops->push_back(m.add_op(aop));
  return y;
}

// Emits an Arg (data_pool) vector of `vals` in `m` and appends it to `out_ops`.
ValueId emit_data_arg_vec(Module& m, Elem elem, const DataVec& vals,
                          std::vector<OpId>* out_ops) {
  return emit_data_arg_typed(m, Type::vec((int32_t)vals.size(), elem), vals,
                             out_ops);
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
  auto new_val = [&](Type t) -> ValueId {
    const ValueId id{(uint32_t)m.types.size()};
    m.types.push_back(t);
    return id;
  };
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
      const ValueId cv = new_val(ft);
      Op cast_op;
      cast_op.kind = OpKind::Cast;
      cast_op.sub = (uint16_t)CastOp::ToF64;
      cast_op.first_in = (uint32_t)m.operands.size();
      cast_op.n_in = 1;
      m.operands.push_back(part);
      cast_op.first_out = (uint32_t)m.operands.size();
      cast_op.n_out = 1;
      m.operands.push_back(cv);
      replacement_ops->push_back(m.add_op(cast_op));
      part = cv;
    }
    parts.push_back(part);
  }
  Type ct = Type::vec((int32_t)total_len, Elem::F64);
  if (any_svar) ct.flags |= kStaticVar;
  const ValueId joined = new_val(ct);
  Op concat_op;
  concat_op.kind = OpKind::Concat;
  concat_op.first_in = (uint32_t)m.operands.size();
  concat_op.n_in = (uint16_t)parts.size();
  for (ValueId p : parts) m.operands.push_back(p);
  concat_op.first_out = (uint32_t)m.operands.size();
  concat_op.n_out = 1;
  m.operands.push_back(joined);
  replacement_ops->push_back(m.add_op(concat_op));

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

bool outline_one_segmented_loop(Module& m, uint32_t fn_idx,
                                const StageMap& stage,
                                const std::vector<OpId>& def,
                                RegionId parent_region, const SegPlan& plan,
                                int64_t chunks) {
  const Op orig_for = m.op(plan.for_op);
  const RegionId orig_body = orig_for.region_id(0);
  const int K = plan.K;
  const int64_t n_segs = (int64_t)plan.info.segments.size();

  // Record which values belong to the parent prologue output.
  std::vector<OpId> pre_ops;
  std::vector<ValueId> prol_vals((size_t)K);
  std::vector<bool> prol_active((size_t)K, false);
  const bool has_prologue = (plan.info.prologue_end >= plan.info.lo);

  if (has_prologue) {
    // Emit prologue For(lo, prologue_end) carrying all K slots in parent `m`.
    const ValueId p_lo = m.in(orig_for, 0);
    Type hi_t = Type::scalar(Elem::I32);
    const ValueId p_hi{(uint32_t)m.types.size()};
    m.types.push_back(hi_t);
    {
      Op cop;
      cop.kind = OpKind::Const;
      cop.aux = (uint32_t)m.pool.size();
      m.pool.push_back((double)plan.info.prologue_end);
      cop.first_in = (uint32_t)m.operands.size();
      cop.n_in = 0;
      cop.first_out = (uint32_t)m.operands.size();
      cop.n_out = 1;
      m.operands.push_back(p_hi);
      pre_ops.push_back(m.add_op(cop));
    }

    // Clone orig_body directly inside parent `m`.
    const RegionId prol_body{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    SegCloner pc{m, m};
    // Pre-populate outer values as identity.
    std::vector<ValueId> outer_vals;
    collect_outer_uses(m, orig_body, &outer_vals);
    for (ValueId ov : outer_vals) pc.vmap[ov.v] = ov;
    for (ValueId a : m.region(orig_body).args) {
      const ValueId na = pc.add_val(m.type(a));
      pc.vmap[a.v] = na;
      m.regions[prol_body.v].args.push_back(na);
    }
    pc.clone_region(orig_body, prol_body);

    Op pfor;
    pfor.kind = OpKind::For;
    pfor.sub = 0;
    pfor.law = 0;
    pfor.flags = orig_for.flags;
    pfor.first_in = (uint32_t)m.operands.size();
    pfor.n_in = (uint16_t)(2 + K);
    m.operands.push_back(p_lo);
    m.operands.push_back(p_hi);
    for (int k = 0; k < K; ++k) m.operands.push_back(m.in(orig_for, 2 + k));
    pfor.first_out = (uint32_t)m.operands.size();
    pfor.n_out = (uint16_t)K;
    for (int k = 0; k < K; ++k) {
      const ValueId pv = pc.add_val(m.type(m.out(orig_for, k)));
      prol_vals[(size_t)k] = pv;
      prol_active[(size_t)k] = stage.active(m.out(orig_for, k));
      m.operands.push_back(pv);
    }
    pfor.first_region = prol_body.v;
    pfor.n_regions = 1;
    pre_ops.push_back(m.add_op(pfor));
  } else {
    for (int k = 0; k < K; ++k) {
      prol_vals[(size_t)k] = m.in(orig_for, 2 + k);
      prol_active[(size_t)k] = stage.active(m.in(orig_for, 2 + k));
    }
  }

  // Build child StanLirProgram over segment indices [0, n_segs - 1].
  auto cm = std::make_shared<Module>();
  cm->idata = m.idata;
  Builder b(*cm);
  const uint32_t child_fn = b.begin_function(FunctionRole::LogProb);
  auto add_cval = [&](Type t) -> ValueId {
    t.flags &= (uint8_t)~kNeedsAdjoint;
    const ValueId id{(uint32_t)cm->types.size()};
    cm->types.push_back(t);
    return id;
  };

  // Param 0: seg_lo_chunk (I32), Param 1: seg_hi_chunk (I32).
  const ValueId p_seg_lo =
      b.param(Type::scalar(Elem::I32), /*static_var=*/false, /*active=*/false);
  const ValueId p_seg_hi =
      b.param(Type::scalar(Elem::I32), /*static_var=*/false, /*active=*/false);

  std::vector<LiveIn> ins;
  ins.push_back(LiveIn{"parfor_lo", 1, false, false});
  ins.push_back(LiveIn{"parfor_hi", 1, false, false});

  std::vector<ValueId> captured_vals;
  std::vector<bool> captured_active;
  std::vector<int64_t> cap_at;
  int64_t flat_at = 2;

  SegCloner cc{m, *cm};
  cc.spec_nan_guard_ifs = plan.spec_nan_guard_ifs;
  // For speculative hole-fill guards on Hybrid slots, emit the slot's
  // ever_written bitmask table so static ReadOnly holes run fast in child_fn.
  std::unordered_map<int, ValueId> slot_ew_tbl;
  for (const auto& [if_id, sl] : plan.spec_nan_guard_src_slot) {
    if (sl < 0 || sl >= K) continue;
    if (plan.slot_class[(size_t)sl] != SlotClass::Hybrid) continue;
    if (sl >= (int)plan.ever_written_masks.size()) continue;
    const auto& ew = plan.ever_written_masks[(size_t)sl];
    const Type st = m.type(m.out(orig_for, sl));
    if ((int64_t)ew.size() != st.size()) continue;
    auto it = slot_ew_tbl.find(sl);
    if (it == slot_ew_tbl.end()) {
      DataVec ew_d(ew.size(), 0.0);
      for (size_t e = 0; e < ew.size(); ++e) ew_d[e] = ew[e] ? 1.0 : 0.0;
      Type et = st;
      et.elem = Elem::I32;
      et.flags &= (uint8_t)~kNeedsAdjoint;
      const ValueId tv = emit_data_arg_typed(
          *cm, et, ew_d, &cm->regions[cm->functions[child_fn].body.v].ops);
      it = slot_ew_tbl.emplace(sl, tv).first;
    }
    cc.spec_guard_ew_tbl[if_id] = it->second;
  }
  for (int k = 0; k < K; ++k) {
    if (plan.slot_class[(size_t)k] != SlotClass::ScatterSum) continue;
    const auto& sp = plan.scatter_plans[(size_t)k];
    cc.drop_ops.insert(sp.drop_extracts.begin(), sp.drop_extracts.end());
    cc.drop_ops.insert(sp.drop_adds.begin(), sp.drop_adds.end());
    cc.insert_to_delta.insert(sp.insert_to_delta.begin(),
                              sp.insert_to_delta.end());
    for (const auto& [iid, dv] : sp.drop_if_outs) {
      auto& dst_dv = cc.drop_if_outs[iid];
      if (dst_dv.empty()) dst_dv.assign(dv.size(), 0);
      for (size_t j = 0; j < dv.size(); ++j)
        if (dv[j]) dst_dv[j] = 1;
    }
    for (const auto& [fid, dv] : sp.drop_for_slots) {
      auto& dst_dv = cc.drop_for_slots[fid];
      if (dst_dv.empty()) dst_dv.assign(dv.size(), 0);
      for (size_t j = 0; j < dv.size(); ++j)
        if (dv[j]) dst_dv[j] = 1;
    }
  }

  auto add_capture = [&](ValueId ov, bool act) -> ValueId {
    const Type t = m.type(ov);
    const bool svar = t.has(kStaticVar);
    Type pt = t;
    pt.flags &= (uint8_t)~kNeedsAdjoint;
    const ValueId pv = b.param(pt, /*static_var=*/svar, /*active=*/act);
    captured_vals.push_back(ov);
    captured_active.push_back(act);
    cap_at.push_back(flat_at);
    ins.push_back(LiveIn{"cap_" + std::to_string(captured_vals.size() - 1),
                         pt.size(), act, svar});
    flat_at += pt.size();
    return pv;
  };

  // Capture outer uses of orig_body (cloning Const/Arg directly into child).
  std::vector<ValueId> outer_vals;
  collect_outer_uses(m, orig_body, &outer_vals);
  std::vector<OpId> child_pre_ops;
  for (ValueId ov : outer_vals) {
    const OpId did = ov.v < def.size() ? def[ov.v] : OpId{};
    if (did.valid()) {
      const Op dop = m.op(did);
      if (dop.kind == OpKind::Const) {
        const Type t = m.type(ov);
        const int64_t sz = t.size();
        const uint32_t off = (uint32_t)cm->pool.size();
        cm->pool.insert(cm->pool.end(), m.pool.begin() + dop.aux,
                        m.pool.begin() + dop.aux + sz);
        const ValueId nv = add_cval(t);
        Op nop = dop;
        nop.aux = off;
        nop.first_in = (uint32_t)cm->operands.size();
        nop.n_in = 0;
        nop.first_out = (uint32_t)cm->operands.size();
        nop.n_out = 1;
        cm->operands.push_back(nv);
        child_pre_ops.push_back(cm->add_op(nop));
        cc.vmap[ov.v] = nv;
        continue;
      }
      if (dop.kind == OpKind::Arg) {
        const Type t = m.type(ov);
        const int64_t sz = t.size();
        const uint32_t off = (uint32_t)cm->data_pool.size();
        cm->data_pool.insert(cm->data_pool.end(), m.data_pool.begin() + dop.aux,
                             m.data_pool.begin() + dop.aux + sz);
        const ValueId nv = add_cval(t);
        Op nop = dop;
        nop.aux = off;
        nop.first_in = (uint32_t)cm->operands.size();
        nop.n_in = 0;
        nop.first_out = (uint32_t)cm->operands.size();
        nop.n_out = 1;
        cm->operands.push_back(nv);
        child_pre_ops.push_back(cm->add_op(nop));
        cc.vmap[ov.v] = nv;
        continue;
      }
    }
    cc.vmap[ov.v] = add_capture(ov, stage.active(ov));
  }

  // Emit segment boundary tables seg_lo[S], seg_hi[S] in child's data_pool.
  DataVec seg_lo_vec((size_t)n_segs), seg_hi_vec((size_t)n_segs);
  for (int64_t s = 0; s < n_segs; ++s) {
    seg_lo_vec[(size_t)s] = (double)plan.info.segments[(size_t)s].first;
    seg_hi_vec[(size_t)s] = (double)plan.info.segments[(size_t)s].second;
  }
  const ValueId seg_lo_tbl =
      emit_data_arg_vec(*cm, Elem::I32, seg_lo_vec, &child_pre_ops);
  const ValueId seg_hi_tbl =
      emit_data_arg_vec(*cm, Elem::I32, seg_hi_vec, &child_pre_ops);

  // Prepare per-slot child initialization sources (dropping ScatterSum and
  // ReadOnly slots from the inner loop carried state).
  std::vector<int> kept_slots;
  std::vector<uint8_t> drop_top_yield((size_t)K, 0);
  std::vector<ValueId> slot_child_prol((size_t)K);
  std::vector<ValueId> slot_data_tbl((size_t)K);
  for (int k = 0; k < K; ++k) {
    const SlotClass sc = plan.slot_class[(size_t)k];
    if (sc == SlotClass::ScatterSum) {
      drop_top_yield[(size_t)k] = 1;
      continue;
    }
    const bool needs_prol =
        sc == SlotClass::ReadOnly || sc == SlotClass::Hybrid ||
        (sc == SlotClass::Private && k < (int)plan.nan_guard_slots.size() &&
         plan.nan_guard_slots[(size_t)k]);
    if (needs_prol) {
      slot_child_prol[(size_t)k] =
          add_capture(prol_vals[(size_t)k], prol_active[(size_t)k]);
      if (sc == SlotClass::ReadOnly) {
        // Never modified in post-prologue iterations: bind directly in body
        // and drop from inner_for carried arguments to avoid per-segment copy.
        drop_top_yield[(size_t)k] = 1;
        continue;
      }
    } else if (sc == SlotClass::Dead) {
      // Dead slot: never read-before-write, never modified, never live out.
      // Bind a zero constant directly and drop from inner_for carried state.
      slot_child_prol[(size_t)k] =
          emit_zero_const(*cm, m.type(m.out(orig_for, k)), &child_pre_ops);
      drop_top_yield[(size_t)k] = 1;
      continue;
    } else if (sc == SlotClass::Private) {
      slot_child_prol[(size_t)k] =
          emit_zero_const(*cm, m.type(m.out(orig_for, k)), &child_pre_ops);
    } else if (sc == SlotClass::DataCarried) {
      const Type st = m.type(m.out(orig_for, k));
      if (plan.data_all_const[(size_t)k]) {
        slot_child_prol[(size_t)k] = emit_data_arg_typed(
            *cm, st, plan.seg_inits[(size_t)k][0], &child_pre_ops);
      } else {
        const int64_t slen = st.size();
        DataVec flat_tbl;
        flat_tbl.reserve((size_t)(n_segs * slen));
        for (int64_t s = 0; s < n_segs; ++s) {
          const DataVec& d = plan.seg_inits[(size_t)k][(size_t)s];
          flat_tbl.insert(flat_tbl.end(), d.begin(), d.end());
        }
        slot_data_tbl[(size_t)k] =
            emit_data_arg_vec(*cm, st.elem, flat_tbl, &child_pre_ops);
      }
    }
    kept_slots.push_back(k);
  }

  // Append child_pre_ops to child_fn body.
  {
    auto& body_ops = cm->regions[cm->functions[child_fn].body.v].ops;
    body_ops.insert(body_ops.end(), child_pre_ops.begin(), child_pre_ops.end());
  }

  // Outer segment loop: For seg_idx = p_seg_lo .. p_seg_hi
  const RegionId seg_body{(uint32_t)cm->regions.size()};
  cm->regions.emplace_back();
  const ValueId seg_iv = add_cval(Type::scalar(Elem::I32));
  cm->regions[seg_body.v].args.push_back(seg_iv);

  auto emit_extract = [&](RegionId r, ValueId arr, ValueId idx,
                          Elem elem) -> ValueId {
    const ValueId y = add_cval(Type::scalar(elem));
    Op op;
    op.kind = OpKind::Extract;
    op.first_in = (uint32_t)cm->operands.size();
    op.n_in = 2;
    cm->operands.push_back(arr);
    cm->operands.push_back(idx);
    op.first_out = (uint32_t)cm->operands.size();
    op.n_out = 1;
    cm->operands.push_back(y);
    cm->regions[r.v].ops.push_back(cm->add_op(op));
    return y;
  };
  const ValueId s_lo_v = emit_extract(seg_body, seg_lo_tbl, seg_iv, Elem::I32);
  const ValueId s_hi_v = emit_extract(seg_body, seg_hi_tbl, seg_iv, Elem::I32);

  // Build inner loop init values for each kept slot.
  std::vector<ValueId> inner_inits;
  inner_inits.reserve(kept_slots.size());
  for (int k : kept_slots) {
    if (plan.slot_class[(size_t)k] == SlotClass::DataCarried &&
        !plan.data_all_const[(size_t)k]) {
      const Type st = m.type(m.out(orig_for, k));
      const int64_t slen = st.size();
      if (slen == 1) {
        inner_inits.push_back(
            emit_extract(seg_body, slot_data_tbl[(size_t)k], seg_iv, st.elem));
      } else {
        // Gather [seg_iv * slen + 0 .. slen - 1]
        const ValueId base_off = add_cval(Type::scalar(Elem::I32));
        {
          const ValueId slen_c = add_cval(Type::scalar(Elem::I32));
          Op cop;
          cop.kind = OpKind::Const;
          cop.aux = (uint32_t)cm->pool.size();
          cm->pool.push_back((double)slen);
          cop.first_in = (uint32_t)cm->operands.size();
          cop.n_in = 0;
          cop.first_out = (uint32_t)cm->operands.size();
          cop.n_out = 1;
          cm->operands.push_back(slen_c);
          cm->regions[seg_body.v].ops.push_back(cm->add_op(cop));
          Op mop;
          mop.kind = OpKind::Binary;
          mop.sub = (uint16_t)BinaryOp::IMul;
          mop.first_in = (uint32_t)cm->operands.size();
          mop.n_in = 2;
          cm->operands.push_back(seg_iv);
          cm->operands.push_back(slen_c);
          mop.first_out = (uint32_t)cm->operands.size();
          mop.n_out = 1;
          cm->operands.push_back(base_off);
          cm->regions[seg_body.v].ops.push_back(cm->add_op(mop));
        }
        const ValueId bvec = add_cval(Type::vec((int32_t)slen, Elem::I32));
        {
          Op bop;
          bop.kind = OpKind::Broadcast;
          bop.first_in = (uint32_t)cm->operands.size();
          bop.n_in = 1;
          cm->operands.push_back(base_off);
          bop.first_out = (uint32_t)cm->operands.size();
          bop.n_out = 1;
          cm->operands.push_back(bvec);
          cm->regions[seg_body.v].ops.push_back(cm->add_op(bop));
        }
        DataVec ramp((size_t)slen);
        for (int64_t j = 0; j < slen; ++j) ramp[(size_t)j] = (double)j;
        std::vector<OpId> r_ops;
        const ValueId ramp_v = emit_const_vec(
            *cm, Type::vec((int32_t)slen, Elem::I32), ramp, &r_ops);
        cm->regions[seg_body.v].ops.insert(cm->regions[seg_body.v].ops.end(),
                                           r_ops.begin(), r_ops.end());
        const ValueId idxs = add_cval(Type::vec((int32_t)slen, Elem::I32));
        {
          Op aop;
          aop.kind = OpKind::Binary;
          aop.sub = (uint16_t)BinaryOp::IAdd;
          aop.first_in = (uint32_t)cm->operands.size();
          aop.n_in = 2;
          cm->operands.push_back(bvec);
          cm->operands.push_back(ramp_v);
          aop.first_out = (uint32_t)cm->operands.size();
          aop.n_out = 1;
          cm->operands.push_back(idxs);
          cm->regions[seg_body.v].ops.push_back(cm->add_op(aop));
        }
        const ValueId gval = add_cval(st);
        {
          Op gop;
          gop.kind = OpKind::Gather;
          gop.first_in = (uint32_t)cm->operands.size();
          gop.n_in = 2;
          cm->operands.push_back(slot_data_tbl[(size_t)k]);
          cm->operands.push_back(idxs);
          gop.first_out = (uint32_t)cm->operands.size();
          gop.n_out = 1;
          cm->operands.push_back(gval);
          cm->regions[seg_body.v].ops.push_back(cm->add_op(gop));
        }
        inner_inits.push_back(gval);
      }
    } else {
      inner_inits.push_back(slot_child_prol[(size_t)k]);
    }
  }

  // Build inner For(s_lo_v, s_hi_v) carrying kept_slots.
  const RegionId inner_body{(uint32_t)cm->regions.size()};
  cm->regions.emplace_back();
  {
    const ValueId orig_iv = m.region(orig_body).args[0];
    const ValueId new_iv = add_cval(m.type(orig_iv));
    cc.vmap[orig_iv.v] = new_iv;
    cm->regions[inner_body.v].args.push_back(new_iv);
    for (int k = 0; k < K; ++k) {
      const SlotClass sc = plan.slot_class[(size_t)k];
      if (sc == SlotClass::ReadOnly || sc == SlotClass::Dead) {
        const ValueId old_a = m.region(orig_body).args[1 + (size_t)k];
        cc.vmap[old_a.v] = slot_child_prol[(size_t)k];
      }
    }
    for (int k : kept_slots) {
      const ValueId old_a = m.region(orig_body).args[1 + (size_t)k];
      const ValueId new_a = add_cval(m.type(old_a));
      cc.vmap[old_a.v] = new_a;
      cm->regions[inner_body.v].args.push_back(new_a);
    }
  }
  cc.clone_region(orig_body, inner_body, &drop_top_yield);

  {
    Op inner_for;
    inner_for.kind = OpKind::For;
    inner_for.sub = 0;
    inner_for.law = 0;
    inner_for.flags = orig_for.flags;
    inner_for.first_in = (uint32_t)cm->operands.size();
    inner_for.n_in = (uint16_t)(2 + inner_inits.size());
    cm->operands.push_back(s_lo_v);
    cm->operands.push_back(s_hi_v);
    for (ValueId iv : inner_inits) cm->operands.push_back(iv);
    inner_for.first_out = (uint32_t)cm->operands.size();
    inner_for.n_out = (uint16_t)kept_slots.size();
    for (int k : kept_slots)
      cm->operands.push_back(add_cval(m.type(m.out(orig_for, k))));
    inner_for.first_region = inner_body.v;
    inner_for.n_regions = 1;
    cm->regions[seg_body.v].ops.push_back(cm->add_op(inner_for));
  }
  {
    Op sy;
    sy.kind = OpKind::Yield;
    sy.first_in = (uint32_t)cm->operands.size();
    sy.n_in = 0;
    sy.first_out = (uint32_t)cm->operands.size();
    sy.n_out = 0;
    cm->regions[seg_body.v].ops.push_back(cm->add_op(sy));
  }

  // Emit outer For(p_seg_lo, p_seg_hi) in child_fn.
  {
    Op outer_for;
    outer_for.kind = OpKind::For;
    outer_for.sub = 0;
    outer_for.law = 0;
    outer_for.flags = 0;
    outer_for.first_in = (uint32_t)cm->operands.size();
    outer_for.n_in = 2;
    cm->operands.push_back(p_seg_lo);
    cm->operands.push_back(p_seg_hi);
    outer_for.first_out = (uint32_t)cm->operands.size();
    outer_for.n_out = 0;
    outer_for.first_region = seg_body.v;
    outer_for.n_regions = 1;
    cm->region(cm->functions[child_fn].body)
        .ops.push_back(cm->add_op(outer_for));
  }

  // Ensure every post-prologue carry needed by the lazy serial fallback is
  // already declared as a parameter of child_fn (before compiling cm).
  if (!plan.spec_nan_guard_ifs.empty()) {
    for (int k = 0; k < K; ++k) {
      if (plan.slot_class[(size_t)k] == SlotClass::ScatterSum) continue;
      bool present = false;
      for (ValueId cv : captured_vals) {
        if (cv == prol_vals[(size_t)k]) {
          present = true;
          break;
        }
      }
      if (!present)
        (void)add_capture(prol_vals[(size_t)k], prol_active[(size_t)k]);
    }
  }

  b.set_results({});
  assert_function_valid(*cm, FuncId{child_fn}, IrStage::High,
                        "parfor_seg_outline:high");

  // Compile child program ONCE: build_reverse_ad (joint FwdBwd) + lower_to_core
  // + compact_pool.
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
  assert_module_valid(*cm, IrStage::Core, "parfor_seg_outline:core");
  prog->has_target = true;
  prog->has_effect = cc.has_effect;
  prog->kind = ProgramKind::RegionMap;
  prog->ins = std::move(ins);
  prog->module = std::move(cm);

  auto spec = std::make_shared<ParForSpec>();
  spec->program = std::move(prog);
  spec->lo = 0;
  spec->hi = n_segs - 1;
  spec->chunks = chunks;
  spec->work_ns = plan.info.work_ns;
  for (size_t k = 0; k < captured_vals.size(); ++k) {
    spec->bindings.push_back(ChildWindow{(int)k, 0,
                                         m.type(captured_vals[k]).size(),
                                         cap_at[k], captured_active[k]});
  }

  // If the segmented child contains any speculative NaN hole-fill guards,
  // build a lazy exact serial fallback over [post_lo, hi] starting from the
  // exact post-prologue carries (and zero for any ScatterSum slot).
  std::shared_ptr<ParForFallback> fallback;
  std::vector<int> fb_src_cap;
  std::vector<int64_t> fb_at;
  if (!plan.spec_nan_guard_ifs.empty()) {
    auto fbm = std::make_shared<Module>();
    Builder fbb(*fbm);
    const uint32_t fb_fn = fbb.begin_function(FunctionRole::LogProb);
    std::vector<LiveIn> fb_ins;
    int64_t fb_flat = 0;
    SegCloner fbc{m, *fbm};
    auto add_fb_cap = [&](ValueId ov, bool act) -> ValueId {
      int cap_idx = -1;
      for (size_t c = 0; c < captured_vals.size(); ++c) {
        if (captured_vals[c] == ov) {
          cap_idx = (int)c;
          break;
        }
      }
      if (cap_idx < 0)
        throw std::logic_error("parfor fallback: missing captured value");
      const Type t = m.type(ov);
      const bool svar = t.has(kStaticVar);
      Type pt = t;
      pt.flags &= (uint8_t)~kNeedsAdjoint;
      const ValueId pv = fbb.param(pt, /*static_var=*/svar, /*active=*/act);
      fb_src_cap.push_back(cap_idx);
      fb_at.push_back(fb_flat);
      fb_ins.push_back(
          LiveIn{"fb_" + std::to_string(fb_ins.size()), pt.size(), act, svar});
      fb_flat += pt.size();
      return pv;
    };
    std::vector<OpId> fb_pre_ops;
    for (ValueId ov : outer_vals) {
      const OpId did = ov.v < def.size() ? def[ov.v] : OpId{};
      if (did.valid()) {
        const Op dop = m.op(did);
        if (dop.kind == OpKind::Const) {
          const Type t = m.type(ov);
          const int64_t sz = t.size();
          const uint32_t off = (uint32_t)fbm->pool.size();
          fbm->pool.insert(fbm->pool.end(), m.pool.begin() + dop.aux,
                           m.pool.begin() + dop.aux + sz);
          const ValueId nv = fbc.add_val(t);
          Op nop = dop;
          nop.aux = off;
          nop.first_in = (uint32_t)fbm->operands.size();
          nop.n_in = 0;
          nop.first_out = (uint32_t)fbm->operands.size();
          nop.n_out = 1;
          fbm->operands.push_back(nv);
          fb_pre_ops.push_back(fbm->add_op(nop));
          fbc.vmap[ov.v] = nv;
          continue;
        }
        if (dop.kind == OpKind::Arg) {
          const Type t = m.type(ov);
          const int64_t sz = t.size();
          const uint32_t off = (uint32_t)fbm->data_pool.size();
          fbm->data_pool.insert(fbm->data_pool.end(),
                                m.data_pool.begin() + dop.aux,
                                m.data_pool.begin() + dop.aux + sz);
          const ValueId nv = fbc.add_val(t);
          Op nop = dop;
          nop.aux = off;
          nop.first_in = (uint32_t)fbm->operands.size();
          nop.n_in = 0;
          nop.first_out = (uint32_t)fbm->operands.size();
          nop.n_out = 1;
          fbm->operands.push_back(nv);
          fb_pre_ops.push_back(fbm->add_op(nop));
          fbc.vmap[ov.v] = nv;
          continue;
        }
      }
      fbc.vmap[ov.v] = add_fb_cap(ov, stage.active(ov));
    }
    std::vector<ValueId> fb_init_vals((size_t)K);
    for (int k = 0; k < K; ++k) {
      if (plan.slot_class[(size_t)k] == SlotClass::ScatterSum) {
        fb_init_vals[(size_t)k] =
            emit_zero_const(*fbm, m.type(m.out(orig_for, k)), &fb_pre_ops);
      } else {
        fb_init_vals[(size_t)k] =
            add_fb_cap(prol_vals[(size_t)k], prol_active[(size_t)k]);
      }
    }
    const ValueId fb_lo =
        fbb.constant_i32((int32_t)(plan.info.prologue_end + 1));
    const ValueId fb_hi = fbb.constant_i32((int32_t)plan.info.hi);
    {
      auto& body_ops = fbm->regions[fbm->functions[fb_fn].body.v].ops;
      body_ops.insert(body_ops.end(), fb_pre_ops.begin(), fb_pre_ops.end());
    }
    const RegionId fb_body{(uint32_t)fbm->regions.size()};
    fbm->regions.emplace_back();
    const Region& orig_br = m.region(orig_body);
    for (ValueId sa : orig_br.args) {
      const ValueId da = fbc.add_val(m.type(sa));
      fbc.vmap[sa.v] = da;
      fbm->regions[fb_body.v].args.push_back(da);
    }
    fbc.clone_region(orig_body, fb_body, nullptr);
    std::vector<ValueId> fb_outs((size_t)K);
    for (int k = 0; k < K; ++k)
      fb_outs[(size_t)k] = fbc.add_val(m.type(m.out(orig_for, k)));
    Op fb_for;
    fb_for.kind = OpKind::For;
    fb_for.sub = 0;
    fb_for.law = 0;
    fb_for.flags = orig_for.flags;
    fb_for.first_in = (uint32_t)fbm->operands.size();
    fb_for.n_in = (uint16_t)(2 + K);
    fbm->operands.push_back(fb_lo);
    fbm->operands.push_back(fb_hi);
    for (ValueId iv : fb_init_vals) fbm->operands.push_back(iv);
    fb_for.first_out = (uint32_t)fbm->operands.size();
    fb_for.n_out = (uint16_t)K;
    for (ValueId ov : fb_outs) fbm->operands.push_back(ov);
    fb_for.first_region = fb_body.v;
    fb_for.n_regions = 1;
    fbm->region(fbm->functions[fb_fn].body).ops.push_back(fbm->add_op(fb_for));
    for (int k = 0; k < K; ++k) {
      if (plan.slot_class[(size_t)k] != SlotClass::ScatterSum) continue;
      const int64_t slen = m.type(fb_outs[(size_t)k]).size();
      KernelSite sum_site;
      if (!bind_kernel_site(OP_SUM_VEC, 0, {slen}, 1, {}, {}, &sum_site))
        return false;
      sum_site.adjoint_mask = 1u;
      const uint32_t sid = (uint32_t)fbm->sites.size();
      fbm->sites.push_back(std::move(sum_site));
      const ValueId sv = fbc.add_val(Type::scalar(Elem::F64));
      Op sop;
      sop.kind = OpKind::CallKernel;
      sop.sub = (uint16_t)ir::KernelCall::Forward;
      sop.aux = sid;
      sop.first_in = (uint32_t)fbm->operands.size();
      sop.n_in = 1;
      fbm->operands.push_back(fb_outs[(size_t)k]);
      sop.first_out = (uint32_t)fbm->operands.size();
      sop.n_out = 1;
      fbm->operands.push_back(sv);
      fbm->region(fbm->functions[fb_fn].body).ops.push_back(fbm->add_op(sop));
      Op ta;
      ta.kind = OpKind::TargetAdd;
      ta.flags = kEffect | (fbc.any_compensated ? kCompensated : 0);
      ta.first_in = (uint32_t)fbm->operands.size();
      ta.n_in = 1;
      fbm->operands.push_back(sv);
      ta.first_out = (uint32_t)fbm->operands.size();
      ta.n_out = 0;
      fbm->region(fbm->functions[fb_fn].body).ops.push_back(fbm->add_op(ta));
    }
    fbb.set_results({});
    assert_function_valid(*fbm, FuncId{fb_fn}, IrStage::High,
                          "parfor_seg_fallback:high");
    const bool fb_has_effect = fbc.has_effect;
    fallback = std::make_shared<ParForFallback>();
    fallback->compile =
        [fbm, fb_fn, fb_ins,
         fb_has_effect]() -> std::shared_ptr<const StanLirProgram> {
      // Clone module so repeated compilations can never mutate shared state.
      auto cm_fb = std::make_shared<Module>(*fbm);
      auto fp = std::make_shared<StanLirProgram>();
      fp->plain_fn = fb_fn;
      fp->multi_sweep = false;
      AdOptions ad_opt;
      ad_opt.multi_sweep = false;
      ad_opt.contract_fma = true;
      ad_opt.joint = true;
      fp->ad = build_reverse_ad(*cm_fb, fb_fn, ad_opt);
      lower_to_core(*cm_fb);
      compact_pool(*cm_fb);
      assert_module_valid(*cm_fb, IrStage::Core, "parfor_seg_fallback:core");
      fp->has_target = true;
      fp->has_effect = fb_has_effect;
      fp->kind = ProgramKind::RegionMap;
      fp->ins = fb_ins;
      fp->module = std::move(cm_fb);
      return fp;
    };
  }

  std::vector<ValueId> inputs = std::move(captured_vals);
  std::vector<bool> active = std::move(captured_active);
  if (!pack_parfor_inputs(m, &inputs, &active, &spec->bindings, &pre_ops))
    return false;
  if (fallback) {
    for (size_t j = 0; j < fb_src_cap.size(); ++j) {
      const ChildWindow& pb = spec->bindings[(size_t)fb_src_cap[j]];
      fallback->bindings.push_back(
          ChildWindow{pb.input, pb.offset, pb.len, fb_at[j], pb.active});
    }
    spec->fallback = std::move(fallback);
  }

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

  KernelSite site;
  if (!bind_kernel_site(OP_PAR_FOR, 0, in_lens, 1, {}, spec, &site))
    return false;
  site.adjoint_mask = mask;
  site.may_throw = true;
  const uint32_t site_idx = (uint32_t)m.sites.size();
  m.sites.push_back(std::move(site));

  Type res_t = Type::scalar(Elem::F64);
  if (any_active) res_t.flags |= kStaticVar;
  const ValueId res_v{(uint32_t)m.types.size()};
  m.types.push_back(res_t);

  Op call_op;
  call_op.kind = OpKind::CallKernel;
  call_op.sub = (uint16_t)ir::KernelCall::Forward;
  call_op.aux = site_idx;
  call_op.flags = kEffect | kMayThrow;
  call_op.first_in = (uint32_t)m.operands.size();
  call_op.n_in = (uint16_t)inputs.size();
  for (ValueId iv : inputs) m.operands.push_back(iv);
  call_op.first_out = (uint32_t)m.operands.size();
  call_op.n_out = 1;
  m.operands.push_back(res_v);
  pre_ops.push_back(m.add_op(call_op));

  // Connect outputs in parent:
  // - ReadOnly slots used outside: remap out_k -> prol_k.
  // - DataCarried slots used outside: remap out_k -> Const(final_data[k]).
  // - ScatterSum slots: replace OP_SUM_VEC(out_k) with (sum(prol_k) +) res_v.
  // - Body TargetAdd (when present): emit TargetAdd(res_v).
  std::vector<std::pair<ValueId, ValueId>> remaps;
  std::vector<OpId> erases;
  for (int k = 0; k < K; ++k) {
    const SlotClass sc = plan.slot_class[(size_t)k];
    if (sc == SlotClass::ReadOnly && plan.out_used_outside[(size_t)k]) {
      remaps.push_back({m.out(orig_for, k), prol_vals[(size_t)k]});
    } else if (sc == SlotClass::DataCarried &&
               plan.out_used_outside[(size_t)k]) {
      const ValueId cv = emit_const_vec(m, m.type(m.out(orig_for, k)),
                                        plan.final_data[(size_t)k], &pre_ops);
      remaps.push_back({m.out(orig_for, k), cv});
    } else if (sc == SlotClass::ScatterSum) {
      const auto& sp = plan.scatter_plans[(size_t)k];
      erases.push_back(sp.sum_op);
      auto emit_prologue_sum = [&]() -> ValueId {
        const int64_t plen = m.type(prol_vals[(size_t)k]).size();
        KernelSite psite;
        if (!bind_kernel_site(OP_SUM_VEC, m.sites[m.op(sp.sum_op).aux].variant,
                              {plen}, 1, {}, nullptr, &psite))
          return ValueId{};
        psite.adjoint_mask = prol_active[(size_t)k] ? 1u : 0u;
        const uint32_t ps_idx = (uint32_t)m.sites.size();
        m.sites.push_back(std::move(psite));
        Type pt = Type::scalar(Elem::F64);
        if (prol_active[(size_t)k]) pt.flags |= kStaticVar;
        const ValueId psum_v{(uint32_t)m.types.size()};
        m.types.push_back(pt);
        Op psum;
        psum.kind = OpKind::CallKernel;
        psum.sub = (uint16_t)ir::KernelCall::Forward;
        psum.aux = ps_idx;
        psum.first_in = (uint32_t)m.operands.size();
        psum.n_in = 1;
        m.operands.push_back(prol_vals[(size_t)k]);
        psum.first_out = (uint32_t)m.operands.size();
        psum.n_out = 1;
        m.operands.push_back(psum_v);
        pre_ops.push_back(m.add_op(psum));
        return psum_v;
      };
      if (plan.body_has_target_add) {
        // Both body TargetAdd and ScatterSum feed child target; drop the
        // separate parent TargetAdd so we don't double-count, and preserve any
        // nonzero prologue scatter contribution.
        erases.push_back(sp.sole_tadd_op);
        if (has_prologue) {
          const ValueId psum_v = emit_prologue_sum();
          if (!psum_v.valid()) return false;
          Op ptadd;
          ptadd.kind = OpKind::TargetAdd;
          ptadd.flags = kEffect | (cc.any_compensated ? kCompensated : 0);
          ptadd.first_in = (uint32_t)m.operands.size();
          ptadd.n_in = 1;
          m.operands.push_back(psum_v);
          ptadd.first_out = (uint32_t)m.operands.size();
          ptadd.n_out = 0;
          pre_ops.push_back(m.add_op(ptadd));
        }
      } else {
        ValueId total_v = res_v;
        if (has_prologue) {
          const ValueId psum_v = emit_prologue_sum();
          if (!psum_v.valid()) return false;

          Type add_t = Type::scalar(Elem::F64);
          if (any_active || prol_active[(size_t)k]) add_t.flags |= kStaticVar;
          total_v = ValueId{(uint32_t)m.types.size()};
          m.types.push_back(add_t);
          Op add_op;
          add_op.kind = OpKind::Binary;
          add_op.sub = (uint16_t)BinaryOp::Add;
          add_op.first_in = (uint32_t)m.operands.size();
          add_op.n_in = 2;
          m.operands.push_back(psum_v);
          m.operands.push_back(res_v);
          add_op.first_out = (uint32_t)m.operands.size();
          add_op.n_out = 1;
          m.operands.push_back(total_v);
          pre_ops.push_back(m.add_op(add_op));
        }
        remaps.push_back({sp.sum_out, total_v});
      }
    }
  }

  if (plan.body_has_target_add) {
    Op tadd_op;
    tadd_op.kind = OpKind::TargetAdd;
    tadd_op.flags = kEffect | (cc.any_compensated ? kCompensated : 0);
    tadd_op.first_in = (uint32_t)m.operands.size();
    tadd_op.n_in = 1;
    m.operands.push_back(res_v);
    tadd_op.first_out = (uint32_t)m.operands.size();
    tadd_op.n_out = 0;
    pre_ops.push_back(m.add_op(tadd_op));
  }

  // Splice pre_ops in place of plan.for_op, then apply remaps and erases.
  auto& ops = m.regions[parent_region.v].ops;
  auto it = std::find(ops.begin(), ops.end(), plan.for_op);
  if (it == ops.end()) return false;
  const auto pos = it - ops.begin();
  ops.erase(it);
  ops.insert(ops.begin() + pos, pre_ops.begin(), pre_ops.end());
  for (const auto& [from, to] : remaps) remap_value_in_fn(m, fn_idx, from, to);
  for (OpId eop : erases) erase_op_in_fn(m, fn_idx, eop);
  return true;
}

}  // namespace

ParForAnalysis analyze_parfor_loop(const ir::Module& m, uint32_t fn_idx,
                                   ir::OpId for_op) {
  (void)fn_idx;
  const std::vector<ir::OpId> def = build_def_map(m);
  return analyze_parfor_loop_impl(m, def, for_op);
}

SegmentedParForAnalysis analyze_segmented_parfor_loop(const ir::Module& m,
                                                      uint32_t fn_idx,
                                                      ir::OpId for_op) {
  const std::vector<ir::OpId> def = build_def_map(m);
  const StageMap stage(m, fn_idx);
  const auto uses = build_use_list(m, fn_idx);
  ir::RegionId parent_r{};
  bool found = false;
  if (fn_idx < m.functions.size()) {
    std::function<void(ir::RegionId)> find_r = [&](ir::RegionId r) {
      if (found) return;
      for (ir::OpId oi : m.region(r).ops) {
        if (oi == for_op) {
          parent_r = r;
          found = true;
          return;
        }
        const ir::Op op = m.op(oi);
        for (int k = 0; k < op.n_regions; ++k) find_r(op.region_id(k));
      }
    };
    find_r(m.functions[fn_idx].body);
  }
  return analyze_segmented_parfor_impl(m, stage, def, uses, parent_r, for_op)
      .info;
}

int pass_outline_segmented_parfor_loops(ir::Module& m, uint32_t fn_idx,
                                        std::vector<int64_t>* outlined_chunks) {
  using namespace ir;
  using ir::Op;
  if (fn_idx >= m.functions.size()) return 0;
  const int64_t override_chunks = forced_chunks(ChunkLayer::Loop);
  if (override_chunks < 0) return 0;

  // Rebuild def/StageMap/uses after every applied outline so later candidates
  // always observe accurate activity for newly created prologue values.
  std::unordered_set<uint32_t> skipped_ops;
  int outlined = 0;
  for (;;) {
    const std::vector<OpId> def = build_def_map(m);
    const StageMap stage(m, fn_idx);
    const auto uses = build_use_list(m, fn_idx);

    bool found_one = false;
    RegionId cand_region{};
    SegPlan cand_plan;
    int64_t cand_chunks = 1;

    std::function<void(RegionId)> find_one = [&](RegionId r) {
      if (found_one) return;
      for (OpId oi : m.region(r).ops) {
        if (found_one) return;
        const Op op = m.op(oi);
        if (op.kind == OpKind::If) {
          find_one(op.region_id(0));
          find_one(op.region_id(1));
          continue;
        }
        if (op.kind != OpKind::For || op.n_out == 0) continue;
        if (skipped_ops.count(oi.v)) continue;
        if (override_chunks == 0 && (op.law & kForBlock) != 0) continue;
        SegPlan plan =
            analyze_segmented_parfor_impl(m, stage, def, uses, r, oi);
        if (!plan.info.safe) {
          skipped_ops.insert(oi.v);
          continue;
        }
        const int64_t n_segs = (int64_t)plan.info.segments.size();
        int64_t chunks = 1;
        if (override_chunks > 0) {
          chunks = std::min<int64_t>(override_chunks, n_segs);
        } else if (std::isfinite(plan.info.work_ns) &&
                   kLoopChunkCost.splits(plan.info.work_ns)) {
          // Account for ALL whole captures (active and inactive), prologue
          // captures (ReadOnly, Hybrid, nan-guarded Private), segment-loop
          // dispatch, and per-segment carry reinit bytes.
          std::vector<ValueId> outer_vals;
          collect_outer_uses(m, op.region_id(0), &outer_vals);
          int64_t total_cap_len = 0;
          int64_t active_cap_len = 0;
          for (ValueId ov : outer_vals) {
            const OpId did = ov.v < def.size() ? def[ov.v] : OpId{};
            if (did.valid()) {
              const OpKind dk = m.op(did).kind;
              if (dk == OpKind::Const || dk == OpKind::Arg) continue;
            }
            const int64_t sz = m.type(ov).size();
            total_cap_len += sz;
            if (stage.active(ov)) active_cap_len += sz;
          }
          int64_t carry_reinit_len = 0;
          for (int k = 0; k < plan.K; ++k) {
            const SlotClass sc = plan.slot_class[(size_t)k];
            const int64_t sz = m.type(m.out(op, k)).size();
            const bool needs_prol = sc == SlotClass::ReadOnly ||
                                    sc == SlotClass::Hybrid ||
                                    (sc == SlotClass::Private &&
                                     k < (int)plan.nan_guard_slots.size() &&
                                     plan.nan_guard_slots[(size_t)k]);
            if (needs_prol) {
              total_cap_len += sz;
              if (stage.active(m.out(op, k))) active_cap_len += sz;
            }
            if (sc == SlotClass::Hybrid || sc == SlotClass::Private ||
                sc == SlotClass::DataCarried)
              carry_reinit_len += sz;
          }
          const double per_chunk_overhead_ns =
              1200.0 + 0.75 * (double)total_cap_len +
              2.5 * (double)active_cap_len + 0.08 * (double)carry_reinit_len;
          const double cap_d =
              (double)std::min<int64_t>(kParallelMaxChunks, n_segs);
          const double raw_overhead =
              std::floor((0.015 * plan.info.work_ns) / per_chunk_overhead_ns);
          if (std::isfinite(raw_overhead)) {
            const int64_t max_by_overhead =
                (int64_t)std::clamp(raw_overhead, 0.0, cap_d);
            const int64_t want =
                kLoopChunkCost.chunks(plan.info.work_ns, n_segs);
            const int64_t cap = std::min<int64_t>(
                {kParallelMaxChunks, n_segs, max_by_overhead});
            chunks = cap >= 2 ? std::clamp<int64_t>(want, 2, cap) : 1;
          }
        }
        if (chunks < 2) {
          skipped_ops.insert(oi.v);
          continue;
        }
        found_one = true;
        cand_region = r;
        cand_plan = std::move(plan);
        cand_chunks = chunks;
      }
    };
    find_one(m.functions[fn_idx].body);
    if (!found_one) break;

    if (outline_one_segmented_loop(m, fn_idx, stage, def, cand_region,
                                   cand_plan, cand_chunks)) {
      ++outlined;
      if (outlined_chunks) outlined_chunks->push_back(cand_chunks);
    } else {
      skipped_ops.insert(cand_plan.for_op.v);
    }
  }
  if (outlined > 0) {
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "pass_outline_segmented_parfor_loops");
  }
  return outlined;
}

int pass_outline_parfor_loops(ir::Module& m, uint32_t fn_idx,
                              std::vector<int64_t>* outlined_chunks) {
  using namespace ir;
  using ir::Op;
  if (fn_idx >= m.functions.size()) return 0;
  const int64_t override_chunks = forced_chunks(ChunkLayer::Loop);
  if (override_chunks < 0) return 0;

  const std::vector<OpId> def = build_def_map(m);
  const StageMap stage(m, fn_idx);

  // Collect candidate top-level For loops (depth 0: fn.body and top-level If
  // arms; never inside another For or While).
  struct Candidate {
    RegionId region;
    OpId for_op;
    ParForAnalysis info;
    int64_t chunks = 1;
  };
  std::vector<Candidate> candidates;

  std::function<void(RegionId)> find_candidates = [&](RegionId r) {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::If) {
        find_candidates(op.region_id(0));
        find_candidates(op.region_id(1));
        continue;
      }
      if (op.kind != OpKind::For) continue;
      // Do not auto-outline kForBlock leaf SIMD loops (e.g. vectorized density
      // loops like radon_pooled): the JIT's 64-lane blocks run them in about
      // 1-2 ns per trip, whereas outlining strips kForBlock and adds
      // chunk-buffer copy overhead. An explicit ChunkScope still outlines them
      // for tests.
      if (override_chunks == 0 && (op.law & kForBlock) != 0) continue;
      const ParForAnalysis info = analyze_parfor_loop_impl(m, def, oi);
      if (!info.safe) continue;
      int64_t chunks = 1;
      if (override_chunks > 0) {
        chunks = std::min<int64_t>(override_chunks, info.trip_count);
      } else if (std::isfinite(info.work_ns) &&
                 kLoopChunkCost.splits(info.work_ns)) {
        // Estimate active captured doubles that each chunk must zero/copy/sum
        // in its runner's gradient buffer. Keep single-thread (tpc=1) chunking
        // overhead <= ~2.5% of estimated loop work. A row window costs each
        // chunk only its own rows, which the loop work already counts.
        std::vector<ValueId> outer_vals;
        collect_outer_uses(m, op.region_id(0), &outer_vals);
        int64_t active_cap_len = 0;
        for (ValueId ov : outer_vals) {
          const OpId did = ov.v < def.size() ? def[ov.v] : OpId{};
          if (did.valid()) {
            const OpKind dk = m.op(did).kind;
            if (dk == OpKind::Const || dk == OpKind::Arg) continue;
          }
          if (!stage.active(ov) || row_window(m, def, oi, ov, info.lo, info.hi))
            continue;
          active_cap_len += m.type(ov).size();
        }
        const double per_chunk_overhead_ns =
            400.0 + 1.5 * (double)active_cap_len;
        const double cap_d =
            (double)std::min<int64_t>(kParallelMaxChunks, info.trip_count);
        const double raw_overhead =
            std::floor((0.025 * info.work_ns) / per_chunk_overhead_ns);
        if (std::isfinite(raw_overhead)) {
          const int64_t max_by_overhead =
              (int64_t)std::clamp(raw_overhead, 0.0, cap_d);
          const int64_t want =
              kLoopChunkCost.chunks(info.work_ns, info.trip_count);
          const int64_t cap = std::min<int64_t>(
              {kParallelMaxChunks, info.trip_count, max_by_overhead});
          chunks = cap >= 2 ? std::clamp<int64_t>(want, 2, cap) : 1;
        }
      }
      if (chunks < 2) continue;
      candidates.push_back({r, oi, info, chunks});
    }
  };
  find_candidates(m.functions[fn_idx].body);
  if (candidates.empty())
    return pass_outline_segmented_parfor_loops(m, fn_idx, outlined_chunks);

  int outlined = 0;
  for (const Candidate& cand : candidates) {
    OutlinedLoop ol = build_outlined_child(m, stage, def, cand.for_op,
                                           cand.info, cand.chunks);

    std::vector<OpId> replacement_ops;

    // Helper to create a new value in parent module `m`.
    auto new_val = [&](Type t) -> ValueId {
      const ValueId id{(uint32_t)m.types.size()};
      m.types.push_back(t);
      return id;
    };

    std::vector<ValueId> inputs = ol.captured_vals;
    std::vector<bool> active = ol.captured_active;

    // KernelSite supports at most 6 operands: pack the first inputs.size()-5
    // into one Concat vector (mirroring OP_REDUCE_SUM in
    // stanlir_lower_mir.cpp).
    if (inputs.size() > 6) {
      const size_t packed = inputs.size() - 5;
      if (packed > std::numeric_limits<uint16_t>::max()) continue;
      int64_t checked_total = 0;
      bool len_overflow = false;
      for (size_t k = 0; k < packed; ++k) {
        const int64_t sz = m.type(inputs[k]).size();
        if (sz < 0 ||
            checked_total > std::numeric_limits<int32_t>::max() - sz) {
          len_overflow = true;
          break;
        }
        checked_total += sz;
      }
      if (len_overflow) continue;
      std::vector<int64_t> offset(packed, 0);
      std::vector<ValueId> parts;
      int64_t total_len = 0;
      bool any_act = false;
      bool any_svar = false;
      for (size_t k = 0; k < packed; ++k) {
        offset[k] = total_len;
        ValueId part = inputs[k];
        Type pt = m.type(part);
        total_len += pt.size();
        any_act = any_act || active[k];
        any_svar = any_svar || pt.has(kStaticVar);
        if (pt.elem != Elem::F64) {
          Type ft = pt;
          ft.elem = Elem::F64;
          const ValueId cv = new_val(ft);
          Op cast_op;
          cast_op.kind = OpKind::Cast;
          cast_op.sub = (uint16_t)CastOp::ToF64;
          cast_op.first_in = (uint32_t)m.operands.size();
          cast_op.n_in = 1;
          m.operands.push_back(part);
          cast_op.first_out = (uint32_t)m.operands.size();
          cast_op.n_out = 1;
          m.operands.push_back(cv);
          replacement_ops.push_back(m.add_op(cast_op));
          part = cv;
        }
        parts.push_back(part);
      }
      Type ct = Type::vec((int32_t)total_len, Elem::F64);
      if (any_svar) ct.flags |= kStaticVar;
      const ValueId joined = new_val(ct);
      Op concat_op;
      concat_op.kind = OpKind::Concat;
      concat_op.first_in = (uint32_t)m.operands.size();
      concat_op.n_in = (uint16_t)parts.size();
      for (ValueId p : parts) m.operands.push_back(p);
      concat_op.first_out = (uint32_t)m.operands.size();
      concat_op.n_out = 1;
      m.operands.push_back(joined);
      replacement_ops.push_back(m.add_op(concat_op));

      for (auto& bind : ol.spec->bindings) {
        if ((size_t)bind.input < packed) {
          bind.offset += offset[(size_t)bind.input];
          bind.input = 0;
        } else {
          bind.input -= (int)packed - 1;
        }
      }
      inputs.erase(inputs.begin(), inputs.begin() + (ptrdiff_t)packed);
      inputs.insert(inputs.begin(), joined);
      std::vector<bool> kept{any_act};
      kept.insert(kept.end(), active.begin() + (ptrdiff_t)packed, active.end());
      active = std::move(kept);
    }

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

    KernelSite site;
    if (!bind_kernel_site(OP_PAR_FOR, 0, in_lens, 1, {}, ol.spec, &site))
      continue;
    site.adjoint_mask = mask;
    site.may_throw = true;
    const uint32_t site_idx = (uint32_t)m.sites.size();
    m.sites.push_back(std::move(site));

    Type res_t = Type::scalar(Elem::F64);
    if (any_active) res_t.flags |= kStaticVar;
    const ValueId res_v = new_val(res_t);

    Op call_op;
    call_op.kind = OpKind::CallKernel;
    call_op.sub = (uint16_t)ir::KernelCall::Forward;
    call_op.aux = site_idx;
    call_op.flags = kEffect | kMayThrow;
    call_op.first_in = (uint32_t)m.operands.size();
    call_op.n_in = (uint16_t)inputs.size();
    for (ValueId iv : inputs) m.operands.push_back(iv);
    call_op.first_out = (uint32_t)m.operands.size();
    call_op.n_out = 1;
    m.operands.push_back(res_v);
    replacement_ops.push_back(m.add_op(call_op));

    Op tadd_op;
    tadd_op.kind = OpKind::TargetAdd;
    tadd_op.flags = kEffect | (ol.any_compensated ? kCompensated : 0);
    tadd_op.first_in = (uint32_t)m.operands.size();
    tadd_op.n_in = 1;
    m.operands.push_back(res_v);
    tadd_op.first_out = (uint32_t)m.operands.size();
    tadd_op.n_out = 0;
    replacement_ops.push_back(m.add_op(tadd_op));

    // Splice replacement_ops in place of cand.for_op.
    auto& ops = m.regions[cand.region.v].ops;
    auto it = std::find(ops.begin(), ops.end(), cand.for_op);
    if (it != ops.end()) {
      const auto pos = it - ops.begin();
      ops.erase(it);
      ops.insert(ops.begin() + pos, replacement_ops.begin(),
                 replacement_ops.end());
      ++outlined;
      if (outlined_chunks) outlined_chunks->push_back(cand.chunks);
    }
  }

  if (outlined > 0) {
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "pass_outline_parfor_loops");
  }
  outlined += pass_outline_segmented_parfor_loops(m, fn_idx, outlined_chunks);
  return outlined;
}

// ---------------------------------------------------------------------------
// OP_PAR_FOR runtime kernel
// ---------------------------------------------------------------------------

namespace {

using namespace ir;
using ir::Op;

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

  // Reusable per-worker runners (index 0 always exists; additional slots
  // created once when a multi-threaded team dispatches).
  std::vector<std::unique_ptr<WorkerSlot>> workers;
  // Whole bindings' values; row windows are copied per chunk from `in_data`.
  std::vector<double> base_input;
  std::vector<const double*> in_data;
  uint64_t eval_gen = 0;

  // Per-chunk values and (for parallel dispatch) per-chunk gradients.
  std::vector<double> chunk_values;
  std::vector<std::vector<double>> chunk_grads;

  // Per parent operand: summed unit-seed gradients and touched range.
  ChunkPartials partials;
  // Direct per-parameter accumulation targets for the serial path when all
  // bindings are whole (no row windows) and match the child's parameters 1:1.
  std::vector<double*> serial_dst;
  bool serial_direct_ok = false;

  bool values_only = false;
  bool ready = false;
  std::atomic<bool> spec_fallback_hit{false};
  std::unique_ptr<ir::StanLirRunner> fallback_runner;
  std::vector<double> fallback_input;
  std::vector<double> fallback_grad;

  // On an auto chain (a ParForOnly context): whether the site still times
  // its serial runs, or has chosen the team or the chain's thread for the
  // context `gate_context` (ReduceExecutionContext::id).
  enum class AutoGate : uint8_t { Probing, Team, Serial };
  AutoGate gate = AutoGate::Probing;
  uint64_t gate_context = 0;
  int probes_native = 0;
  int probes_any = 0;
  double best_native_ns = std::numeric_limits<double>::infinity();
  double best_any_ns = std::numeric_limits<double>::infinity();
  // The site chose the team from interpreted runs alone, and has not yet
  // timed generated code: it times the loop again when that arrives.
  bool recheck_native = false;
  // The site has already timed its loop again once for this context.
  bool rechecked = false;
  // While serial: the gradient runs since the site chose to stay serial,
  // and how many it waits before it times its loop again.
  int64_t serial_runs = 0;
  int64_t recheck_after = 0;

  // Starts the choice afresh for the context `id`.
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

  // Whether the site's gradient now runs generated code: that of any of its
  // runners does, since a team run may leave runner 0 idle. Compiled values
  // code alone does not count: the timed runs are gradients.
  bool runs_native() const {
    if (g_parfor_cost_override.load(std::memory_order_relaxed) > 0.0)
      return g_parfor_cost_native.load(std::memory_order_relaxed);
    for (const auto& w : workers)
      if (w->runner->gradient_engine() == ir::Engine::Native) return true;
    return false;
  }

  // Records one timed serial run of the whole loop and chooses once there
  // are enough (kParForAutoProbes, kParForAutoMaxProbes). The team is worth
  // waking at kParForAutoMinNs of measured work.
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

  // Chooses the chain's thread, and counts the choice once: the runs after
  // it touch no shared counter. The site times its loop again after
  // recheck_after more gradient runs: kParForAutoRecheckRuns the first
  // time, twice the last wait after that, at most kParForAutoRecheckMaxRuns.
  void decline() {
    gate = AutoGate::Serial;
    recheck_native = false;
    serial_runs = 0;
    recheck_after = recheck_after == 0 ? kParForAutoRecheckRuns
                                       : std::min(2 * recheck_after,
                                                  kParForAutoRecheckMaxRuns);
    count_dispatch(ChunkLayer::Loop, DispatchKind::AutoDeclined);
  }

  // A gradient run of a site that chose to stay serial: whether the wait
  // is over, and the site times this run for a new choice.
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

  void ensure_workers(size_t count) {
    while (workers.size() < count) {
      auto w = std::make_unique<WorkerSlot>();
      w->runner = std::make_unique<ir::StanLirRunner>(spec.program);
      w->input.assign((size_t)n_inputs, 0.0);
      w->grad.assign((size_t)n_inputs, 0.0);
      workers.push_back(std::move(w));
    }
  }

  void ensure_chunk_grads() {
    if (chunk_grads.size() == (size_t)spec.chunks) return;
    std::vector<std::vector<double>> tmp;
    tmp.reserve((size_t)spec.chunks);
    for (int64_t c = 0; c < spec.chunks; ++c)
      tmp.emplace_back((size_t)n_inputs, 0.0);
    chunk_grads = std::move(tmp);
  }

  WorkerSlot& acquire_worker() {
    for (;;) {
      for (auto& w : workers) {
        if (!w->in_use.test_and_set(std::memory_order_acquire)) return *w;
      }
      std::this_thread::yield();
    }
  }

  // Copies chunk c's row windows into a worker's input.
  void copy_rows(int64_t c, double* input) const {
    for (const auto& b : spec.bindings) {
      if (!b.rows) continue;
      const ChildWindow::Slice w = spec.window(b, c);
      std::copy_n(in_data[(size_t)b.input] + w.first, w.count, input + b.at);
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
    int64_t c_lo = 0, c_hi = 0;
    self.spec.chunk_bounds((int64_t)c_idx, &c_lo, &c_hi);
    w.input[0] = (double)c_lo;
    w.input[1] = (double)c_hi;
    self.copy_rows((int64_t)c_idx, w.input.data());
    if (self.values_only || !self.has_active) {
      if (self.spec.fallback) {
        try {
          self.chunk_values[c_idx] =
              w.runner->forward_values(w.input.data(), nullptr);
        } catch (const std::exception& e) {
          if (std::strstr(e.what(), kParForFallbackMsg) != nullptr) {
            self.spec_fallback_hit.store(true, std::memory_order_release);
            return;
          }
          throw;
        }
        return;
      }
      self.chunk_values[c_idx] =
          w.runner->forward_values(w.input.data(), nullptr);
      return;
    }
    if (self.spec.fallback) {
      try {
        self.chunk_values[c_idx] = w.runner->gradient(
            nullptr, w.input.data(), nullptr, self.chunk_grads[c_idx].data());
      } catch (const std::exception& e) {
        if (std::strstr(e.what(), kParForFallbackMsg) != nullptr) {
          self.spec_fallback_hit.store(true, std::memory_order_release);
          return;
        }
        throw;
      }
      return;
    }
    self.chunk_values[c_idx] = w.runner->gradient(
        nullptr, w.input.data(), nullptr, self.chunk_grads[c_idx].data());
  }

  // Adds the chunks' gradients for elements [begin, end) of operand k, in
  // chunk order.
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
        // src[0] is row `w.first`; index by offset so the pointer never
        // leaves the chunk's gradient buffer.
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
  for (const auto& b : state.spec.fallback->bindings) {
    if (b.len > 0) {
      std::copy_n(c.in[b.input].data + b.offset, b.len,
                  state.fallback_input.data() + b.at);
    }
  }
  const ParallelChainsScope single_threaded_blas(
      ParallelChainsScope::kUnknownParallelism);
  if (state.values_only || !state.has_active) {
    c.out.data[0] = state.fallback_runner->forward_values(
        state.fallback_input.data(), nullptr);
    if (!state.values_only) {
      state.partials.zero();
      state.ready = true;
    }
    return;
  }
  c.out.data[0] =
      state.fallback_runner->gradient(nullptr, state.fallback_input.data(),
                                      nullptr, state.fallback_grad.data());
  state.partials.zero();
  for (const auto& b : state.spec.fallback->bindings) {
    if (!b.active || b.len <= 0) continue;
    double* dst = state.partials.sum((size_t)b.input) + b.offset;
    const double* src = state.fallback_grad.data() + b.at;
    for (int64_t j = 0; j < b.len; ++j) dst[j] += src[j];
  }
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
  // Whether this run times the loop for an auto chain's choice, and
  // whether it runs after the site chose to stay serial.
  bool probe = false;
  bool declined = false;
  // An auto chain's team run holds its helper threads until it returns.
  std::optional<HelperReservation> helpers;
  ReduceExecutionContext* const context =
      c.eval_state != nullptr ? c.eval_state->reduce : nullptr;
  if (state.spec.chunks > 1 && context != nullptr &&
      (state.spec.work_ns >= kParallelDispatchMinNs || forced > 0)) {
    using Gate = ParForState::AutoGate;
    // An auto context in a build without threads, or with one thread, can
    // never run a team: the loop runs as with no context at all.
    const bool on_auto = context->parfor_only();
    const bool can_team =
        !on_auto || (thread_safe_build() && context->threads() > 1);
    if (on_auto && can_team) {
      if (state.gate_context != context->id()) state.reset_gate(context->id());
      if (state.gate == Gate::Team && state.recheck_native &&
          state.runs_native()) {
        // Generated code arrived after an interpreted choice of the team:
        // time the loop again, once.
        state.rechecked = true;
        state.restart_probes();
        state.gate = Gate::Probing;
      }
    }
    if (!can_team) {
      // As with no context.
    } else if (on_auto && state.gate == Gate::Probing) {
      // Only gradient runs are timed: a values-only run skips the reverse
      // sweep and would make the loop look cheaper than a sampler sees it.
      probe = !state.values_only;
    } else if (on_auto && state.gate == Gate::Serial) {
      // The wait counts gradient runs only, as the probes do.
      if (!state.values_only && state.recheck_due()) {
        probe = true;
      } else {
        declined = true;
      }
    } else {
      // The thread count comes first, so that an auto chain starts its
      // team's threads only when it will use them.
      threads = row_threads(context->threads());
      if (on_auto && threads > 1) {
        // Only the cores that no other chain's team run holds now.
        helpers.emplace(threads - 1);
        threads = 1 + helpers->helpers();
      }
      if (threads > 1) {
        if (on_auto && !context->team_started()) {
          try {
            team = &context->team();
          } catch (const std::exception&) {
            // Threads that cannot start leave the chain on its own thread.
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

  if (threads > 1 && team != nullptr) {
    count_dispatch(ChunkLayer::Loop, DispatchKind::Team);
    state.ensure_workers((size_t)threads);
    if (!state.values_only && state.has_active) state.ensure_chunk_grads();
    for (const auto& b : state.spec.bindings) {
      state.in_data[(size_t)b.input] = c.in[b.input].data;
      if (!b.rows && b.len > 0) {
        std::copy_n(c.in[b.input].data + b.offset, b.len,
                    state.base_input.data() + b.at);
      }
    }
    ++state.eval_gen;
    if (state.spec.fallback) {
      try {
        team->run((size_t)state.spec.chunks, &state,
                  ParForState::parallel_chunk_job, threads);
      } catch (...) {
        if (state.spec_fallback_hit.load(std::memory_order_acquire)) {
          run_parfor_fallback(c, state);
          return;
        }
        throw;
      }
      if (state.spec_fallback_hit.load(std::memory_order_acquire)) {
        run_parfor_fallback(c, state);
        return;
      }
    } else {
      team->run((size_t)state.spec.chunks, &state,
                ParForState::parallel_chunk_job, threads);
    }
    c.out.data[0] =
        ir::parfor_sum(state.chunk_values.data(), state.chunk_values.size());
    if (state.values_only) return;
    if (state.has_active)
      state.partials.merge(team, threads, &state, ParForState::add_gradients);
    state.ready = true;
    return;
  }

  // Serial path (tpc == 1, no team, or saturated cores): exact same chunk
  // partition, pairwise value sum, and chunk-order gradient accumulation.
  // A declined auto site counts nothing, so its runs cost what they cost
  // without the context.
  if (!declined) count_dispatch(ChunkLayer::Loop, DispatchKind::Serial);
  if (probe) count_dispatch(ChunkLayer::Loop, DispatchKind::AutoProbe);
  using Clock = std::chrono::steady_clock;
  const Clock::time_point started = probe ? Clock::now() : Clock::time_point{};
  ParForState::WorkerSlot& w = *state.workers[0];
  for (const auto& b : state.spec.bindings) {
    state.in_data[(size_t)b.input] = c.in[b.input].data;
    if (!b.rows && b.len > 0) {
      std::copy_n(c.in[b.input].data + b.offset, b.len, w.input.data() + b.at);
    }
  }
  const bool need_grad = !state.values_only && state.has_active;
  if (need_grad) state.partials.zero();
  // The BLAS policy of a team's threads (stanlir_parfor.cpp run_chunk):
  // a chunk calls Accelerate on its own thread alone wherever it runs, so
  // a chunk gives the same bits on the team and here.
  const ParallelChainsScope single_threaded_blas(
      ParallelChainsScope::kUnknownParallelism);
  const bool direct_serial = need_grad && state.serial_direct_ok;
  bool adj_prefix_clean = false;
  for (int64_t ch = 0; ch < state.spec.chunks; ++ch) {
    int64_t c_lo = 0, c_hi = 0;
    state.spec.chunk_bounds(ch, &c_lo, &c_hi);
    w.input[0] = (double)c_lo;
    w.input[1] = (double)c_hi;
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
    } catch (const std::exception& e) {
      if (state.spec.fallback &&
          std::strstr(e.what(), kParForFallbackMsg) != nullptr) {
        run_parfor_fallback(c, state);
        if (probe) state.record_probe(0.0, true);
        return;
      }
      throw;
    }
    for (const auto& b : state.spec.bindings) {
      if (!b.active || b.len <= 0) continue;
      const ChildWindow::Slice win = state.spec.window(b, ch);
      double* dst = state.partials.sum((size_t)b.input) + win.first;
      const double* src = w.grad.data() + b.at;
      for (int64_t j = 0; j < win.count; ++j) dst[j] += src[j];
    }
  }
  c.out.data[0] =
      ir::parfor_sum(state.chunk_values.data(), state.chunk_values.size());
  if (probe) {
    const double forced_ns =
        g_parfor_cost_override.load(std::memory_order_relaxed);
    if (forced_ns > 0.0) {
      state.record_probe(forced_ns, state.runs_native());
    } else {
      const double ns =
          std::chrono::duration<double, std::nano>(Clock::now() - started)
              .count();
      state.record_probe(ns, w.runner->gradient_engine() == ir::Engine::Native);
    }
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
}

}  // namespace stanli
