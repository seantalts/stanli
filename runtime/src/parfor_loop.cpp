#include <stanli/parfor_loop.hpp>

#include <stanli/debug_switch.hpp>
#include <stanli/dense_blas.hpp>
#include <stanli/optable.hpp>
#include <stanli/reduce_sum.hpp>
#include <stanli/row_kernel.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_parfor.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/threading.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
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

// Process-wide test/debug override (ParForScope / STANLI_PARFOR_CHUNKS):
//   > 0: force outlining with min(override, trip_count) chunks
//   < 0: disable outlining
//   == 0: default static heuristic
std::atomic<int64_t> g_forced_parfor_chunks{0};
std::atomic<int64_t> g_parfor_team_runs{0};
std::atomic<int64_t> g_parfor_serial_runs{0};
std::atomic<int64_t> g_parfor_auto_probe_runs{0};
std::atomic<int64_t> g_parfor_auto_declined_runs{0};
// ParForCostScope: > 0 replaces the measured loop time on auto chains, and
// g_parfor_cost_native then says whether the site runs generated code.
std::atomic<double> g_parfor_cost_override{0.0};
std::atomic<bool> g_parfor_cost_native{true};

int64_t env_parfor_chunks() {
  static const int64_t val = []() -> int64_t {
    const char* v = debug_env("STANLI_PARFOR_CHUNKS");
    if (!v || !*v) return 0;
    return std::atoll(v);
  }();
  return val;
}

int64_t active_parfor_override() {
  const int64_t scoped = g_forced_parfor_chunks.load(std::memory_order_relaxed);
  return scoped != 0 ? scoped : env_parfor_chunks();
}

}  // namespace

ParForScope::ParForScope(int64_t chunks)
    : previous_(g_forced_parfor_chunks.load(std::memory_order_relaxed)) {
  g_forced_parfor_chunks.store(chunks, std::memory_order_relaxed);
}

ParForScope::~ParForScope() {
  g_forced_parfor_chunks.store(previous_, std::memory_order_relaxed);
}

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

ParForDispatchCounts parfor_dispatch_counts() {
  return {g_parfor_team_runs.load(std::memory_order_relaxed),
          g_parfor_serial_runs.load(std::memory_order_relaxed),
          g_parfor_auto_probe_runs.load(std::memory_order_relaxed),
          g_parfor_auto_declined_runs.load(std::memory_order_relaxed)};
}

int auto_threads_per_chain(int concurrent_chains, int performance_cores) {
  // More threads than this add little: a loop has at most kParForMaxChunks
  // chunks of about kParForChunkNs each, and every thread keeps its own
  // runner.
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
          int64_t trips = 8;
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
  if (t.rank != 1 || t.size_class != SizeClass::Static) return std::nullopt;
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
  const int64_t max_trips =
      ParForSpec::longest_chunk(info.hi - info.lo + 1, chunks);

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
    ParForSpec::Binding bind{(int)k, 0, m.type(out.captured_vals[k]).size(),
                             cap_at[k], out.captured_active[k]};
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

ParForAnalysis analyze_parfor_loop(const ir::Module& m, uint32_t fn_idx,
                                   ir::OpId for_op) {
  (void)fn_idx;
  const std::vector<ir::OpId> def = build_def_map(m);
  return analyze_parfor_loop_impl(m, def, for_op);
}

int pass_outline_parfor_loops(ir::Module& m, uint32_t fn_idx,
                              std::vector<int64_t>* outlined_chunks) {
  using namespace ir;
  using ir::Op;
  if (fn_idx >= m.functions.size()) return 0;
  const int64_t override_chunks = active_parfor_override();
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
      // loops like radon_pooled): Cranelift 64-lane SIMD executes them in ~1-2
      // ns/trip, whereas outlining strips kForBlock and adds chunk-buffer copy
      // overhead. Explicit ParForScope overrides still work for tests.
      if (override_chunks == 0 && (op.law & kForBlock) != 0) continue;
      const ParForAnalysis info = analyze_parfor_loop_impl(m, def, oi);
      if (!info.safe) continue;
      int64_t chunks = 1;
      if (override_chunks > 0) {
        chunks = std::min<int64_t>(override_chunks, info.trip_count);
      } else if (std::isfinite(info.work_ns) &&
                 info.work_ns >= kParForMinWorkNs) {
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
        const double cap_d = (double)std::min<int64_t>(stanli::kParForMaxChunks,
                                                       info.trip_count);
        const double raw_overhead =
            std::floor((0.025 * info.work_ns) / per_chunk_overhead_ns);
        const double raw_want = std::floor(info.work_ns / kParForChunkNs);
        if (std::isfinite(raw_overhead) && std::isfinite(raw_want)) {
          const int64_t max_by_overhead =
              (int64_t)std::clamp(raw_overhead, 0.0, cap_d);
          const int64_t want = (int64_t)std::clamp(raw_want, 0.0, cap_d);
          const int64_t cap = std::min<int64_t>(
              {stanli::kParForMaxChunks, info.trip_count, max_by_overhead});
          chunks = cap >= 2 ? std::clamp<int64_t>(want, 2, cap) : 1;
        }
      }
      if (chunks < 2) continue;
      candidates.push_back({r, oi, info, chunks});
    }
  };
  find_candidates(m.functions[fn_idx].body);
  if (candidates.empty()) return 0;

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
    call_op.sub = (uint16_t)KernelCall::Forward;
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

  // Per parent operand: summed unit-seed gradients and touched [lo, hi) range.
  std::vector<std::vector<double>> partials;
  std::vector<std::pair<int64_t, int64_t>> touched;

  bool values_only = false;
  bool ready = false;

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

  // Starts the choice afresh for the context `id`.
  void reset_gate(uint64_t id) {
    gate = AutoGate::Probing;
    gate_context = id;
    rechecked = false;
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
  // are enough (kParForAutoProbes, kParForAutoMaxProbes).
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
  // it touch no shared counter.
  void decline() {
    gate = AutoGate::Serial;
    recheck_native = false;
    g_parfor_auto_declined_runs.fetch_add(1, std::memory_order_relaxed);
  }

  ParForState(const ParForSpec& s, const KernelShape& shape) : spec(s) {
    if (!spec.program)
      throw std::logic_error("OP_PAR_FOR missing child program");
    if (spec.chunks < 1 || spec.hi < spec.lo)
      throw std::logic_error("OP_PAR_FOR invalid chunk range");
    n_inputs = spec.program->n_inputs();
    base_input.assign((size_t)n_inputs, 0.0);
    chunk_values.assign((size_t)spec.chunks, 0.0);

    partials.resize((size_t)shape.n_in);
    touched.assign((size_t)shape.n_in, {0, 0});
    in_data.assign((size_t)shape.n_in, nullptr);
    for (const auto& b : spec.bindings) {
      for (int64_t c = 0; c < spec.chunks; ++c) {
        int64_t first = 0, count = 0;
        spec.window(b, c, &first, &count);
        if (b.input < 0 || b.input >= shape.n_in || first < 0 || count < 0 ||
            first > shape.in_len[b.input] ||
            count > shape.in_len[b.input] - first || count > b.len ||
            b.at < 2 || b.len > n_inputs - b.at)
          throw std::logic_error("OP_PAR_FOR invalid binding window");
      }
    }
    for (int k = 0; k < shape.n_in; ++k) {
      int64_t lo = shape.in_len[k], hi = 0;
      for (const auto& b : spec.bindings) {
        if (!b.active || b.input != k || b.len <= 0) continue;
        for (int64_t c = 0; c < spec.chunks; ++c) {
          int64_t first = 0, count = 0;
          spec.window(b, c, &first, &count);
          if (count <= 0) continue;
          lo = std::min(lo, first);
          hi = std::max(hi, first + count);
        }
      }
      if (lo >= hi) continue;
      has_active = true;
      touched[(size_t)k] = {lo, hi};
      partials[(size_t)k].assign((size_t)shape.in_len[k], 0.0);
    }

    ensure_workers(1);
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
      int64_t first = 0, count = 0;
      spec.window(b, c, &first, &count);
      std::copy_n(in_data[(size_t)b.input] + first, count, input + b.at);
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
      self.chunk_values[c_idx] =
          w.runner->forward_values(w.input.data(), nullptr);
      return;
    }
    self.chunk_values[c_idx] = w.runner->gradient(
        nullptr, w.input.data(), nullptr, self.chunk_grads[c_idx].data());
  }

  struct Merge {
    ParForState* self;
    size_t input;
    int64_t tile;
  };

  void merge_input_range(size_t k, int64_t begin, int64_t end) {
    double* dst = partials[k].data();
    std::fill(dst + begin, dst + end, 0.0);
    for (int64_t c = 0; c < spec.chunks; ++c) {
      const double* cg = chunk_grads[(size_t)c].data();
      for (const auto& b : spec.bindings) {
        if (!b.active || (size_t)b.input != k) continue;
        int64_t first = 0, count = 0;
        spec.window(b, c, &first, &count);
        const int64_t lo = std::max(begin, first);
        const int64_t hi = std::min(end, first + count);
        if (lo >= hi) continue;
        // src[0] is row `first`; index by offset so the pointer never
        // leaves the chunk's gradient buffer.
        const double* src = cg + b.at;
        for (int64_t j = lo; j < hi; ++j) dst[j] += src[j - first];
      }
    }
  }

  static void merge_job(void* state, size_t t) {
    const auto& m = *static_cast<const Merge*>(state);
    const auto& range = m.self->touched[m.input];
    const int64_t begin = range.first + (int64_t)t * m.tile;
    m.self->merge_input_range(m.input, begin,
                              std::min(begin + m.tile, range.second));
  }

  void merge_partials(ir::ParForTeam* team, int threads) {
    for (size_t k = 0; k < partials.size(); ++k) {
      const auto [begin, end] = touched[k];
      if (begin >= end) continue;
      constexpr int64_t kTile = 2048;
      if (team == nullptr || threads < 2 || end - begin < 2 * kTile) {
        merge_input_range(k, begin, end);
        continue;
      }
      Merge m{this, k, kTile};
      team->run((size_t)((end - begin + kTile - 1) / kTile), &m, merge_job,
                threads);
    }
  }
};

void parfor_forward(KernelCtx& c) {
  auto& state = *static_cast<ParForState*>(c.state);
  state.ready = false;
  state.values_only = values_only(c);

  const int64_t forced = active_parfor_override();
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
      (state.spec.work_ns >= kParForDispatchMinNs || forced > 0)) {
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
      declined = true;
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
    g_parfor_team_runs.fetch_add(1, std::memory_order_relaxed);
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
    team->run((size_t)state.spec.chunks, &state,
              ParForState::parallel_chunk_job, threads);
    c.out.data[0] =
        ir::parfor_sum(state.chunk_values.data(), state.chunk_values.size());
    if (state.values_only) return;
    if (state.has_active) state.merge_partials(team, threads);
    state.ready = true;
    return;
  }

  // Serial path (tpc == 1, no team, or saturated cores): exact same chunk
  // partition, pairwise value sum, and chunk-order gradient accumulation.
  // A declined auto site counts nothing, so its runs cost what they cost
  // without the context.
  if (!declined) g_parfor_serial_runs.fetch_add(1, std::memory_order_relaxed);
  if (probe) g_parfor_auto_probe_runs.fetch_add(1, std::memory_order_relaxed);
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
  if (need_grad) {
    for (size_t k = 0; k < state.partials.size(); ++k) {
      const auto [begin, end] = state.touched[k];
      if (begin < end) {
        std::fill(state.partials[k].data() + begin,
                  state.partials[k].data() + end, 0.0);
      }
    }
  }
  // The BLAS policy of a team's threads (stanlir_parfor.cpp run_chunk):
  // a chunk calls Accelerate on its own thread alone wherever it runs, so
  // a chunk gives the same bits on the team and here.
  const ParallelChainsScope single_threaded_blas(
      ParallelChainsScope::kUnknownParallelism);
  for (int64_t ch = 0; ch < state.spec.chunks; ++ch) {
    int64_t c_lo = 0, c_hi = 0;
    state.spec.chunk_bounds(ch, &c_lo, &c_hi);
    w.input[0] = (double)c_lo;
    w.input[1] = (double)c_hi;
    state.copy_rows(ch, w.input.data());
    if (!need_grad) {
      state.chunk_values[(size_t)ch] =
          w.runner->forward_values(w.input.data(), nullptr);
      continue;
    }
    state.chunk_values[(size_t)ch] =
        w.runner->gradient(nullptr, w.input.data(), nullptr, w.grad.data());
    for (const auto& b : state.spec.bindings) {
      if (!b.active || b.len <= 0) continue;
      int64_t first = 0, count = 0;
      state.spec.window(b, ch, &first, &count);
      double* dst = state.partials[(size_t)b.input].data() + first;
      const double* src = w.grad.data() + b.at;
      for (int64_t j = 0; j < count; ++j) dst[j] += src[j];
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
  const double seed = c.out_adj;
  for (size_t k = 0; k < state.partials.size(); ++k) {
    double* adj = c.in_adj[k].data;
    if (adj == nullptr) continue;
    const auto [begin, end] = state.touched[k];
    const double* partial = state.partials[k].data();
    for (int64_t j = begin; j < end; ++j) adj[j] += seed * partial[j];
  }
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
