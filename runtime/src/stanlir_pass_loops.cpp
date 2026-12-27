// StanLIR loop passes: vectorization of loops and unary kernels, block
// loops, rerolled add chains, unrolling, dot products of runs, loop
// unswitching, and Ifs that become Selects. The rules that every pass
// follows are at the top of stanlir_passes.cpp.
#include <stanli/debug_switch.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/density_registry.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanli_jit.h>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_cost_model.hpp>
#include <stanli/stanlir_kernels.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stdlib_mir.hpp>
#include "stanlir_passes_internal.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

using namespace pass_detail;

namespace {
[[gnu::noinline]] ValueId lp_add_value(Module& m, Type t) {
  return pass_detail::add_value(m, t);
}
[[gnu::noinline]] OpId lp_add_op_span(Module& m, OpKind kind, uint16_t sub,
                                      const ValueId* ins, size_t n_in,
                                      const ValueId* outs, size_t n_out,
                                      uint32_t aux = 0, uint8_t law = 0,
                                      uint8_t flags = 0) {
  Op op;
  op.kind = kind;
  op.sub = sub;
  op.law = law;
  op.flags = flags;
  op.aux = aux;
  op.n_in = (uint16_t)n_in;
  op.n_out = (uint16_t)n_out;
  op.first_in = (uint32_t)m.operands.size();
  m.operands.insert(m.operands.end(), ins, ins + n_in);
  op.first_out = (uint32_t)m.operands.size();
  m.operands.insert(m.operands.end(), outs, outs + n_out);
  return m.add_op(op);
}
[[gnu::noinline]] OpId lp_add_op(Module& m, OpKind kind, uint16_t sub,
                                 std::initializer_list<ValueId> ins,
                                 std::initializer_list<ValueId> outs,
                                 uint32_t aux = 0, uint8_t law = 0,
                                 uint8_t flags = 0) {
  return lp_add_op_span(m, kind, sub, ins.begin(), ins.size(), outs.begin(),
                        outs.size(), aux, law, flags);
}
[[gnu::noinline]] OpId lp_add_op_vv(Module& m, OpKind kind, uint16_t sub,
                                    const std::vector<ValueId>& ins,
                                    const std::vector<ValueId>& outs,
                                    uint32_t aux = 0, uint8_t law = 0,
                                    uint8_t flags = 0) {
  return lp_add_op_span(m, kind, sub, ins.data(), ins.size(), outs.data(),
                        outs.size(), aux, law, flags);
}
[[gnu::noinline]] OpId lp_add_op_vi(Module& m, OpKind kind, uint16_t sub,
                                    const std::vector<ValueId>& ins,
                                    std::initializer_list<ValueId> outs,
                                    uint32_t aux = 0, uint8_t law = 0,
                                    uint8_t flags = 0) {
  return lp_add_op_span(m, kind, sub, ins.data(), ins.size(), outs.begin(),
                        outs.size(), aux, law, flags);
}
[[gnu::noinline]] OpId lp_add_op_iv(Module& m, OpKind kind, uint16_t sub,
                                    std::initializer_list<ValueId> ins,
                                    const std::vector<ValueId>& outs,
                                    uint32_t aux = 0, uint8_t law = 0,
                                    uint8_t flags = 0) {
  return lp_add_op_span(m, kind, sub, ins.begin(), ins.size(), outs.data(),
                        outs.size(), aux, law, flags);
}
[[gnu::noinline]] OpId lp_const_op_for(Module& m, ValueId y, const double* x) {
  const uint32_t at = (uint32_t)m.pool.size();
  const std::vector<double> tmp(x, x + m.type(y).size());
  m.pool.insert(m.pool.end(), tmp.begin(), tmp.end());
  return lp_add_op_span(m, OpKind::Const, 0, nullptr, 0, &y, 1, at);
}
[[gnu::noinline]] std::pair<OpId, ValueId> lp_new_const(Module& m, Type t,
                                                        const double* x) {
  t.flags = kData;
  const ValueId y = lp_add_value(m, t);
  return {lp_const_op_for(m, y, x), y};
}
[[gnu::noinline]] uint32_t lp_push_site(Module& m, KernelSite s) {
  const uint32_t id = (uint32_t)m.sites.size();
  m.sites.push_back(std::move(s));
  return id;
}
[[gnu::noinline]] ValueId lp_emit_const(Module& m, std::vector<OpId>& out,
                                        Type t, const double* x) {
  const auto c = lp_new_const(m, t, x);
  out.push_back(c.first);
  return c.second;
}
[[gnu::noinline]] ValueId lp_emit_val_op_vi(Module& m, std::vector<OpId>& out,
                                            OpKind kind, uint16_t sub,
                                            const std::vector<ValueId>& ins,
                                            Type ot, uint32_t aux = 0,
                                            uint8_t law = 0,
                                            uint8_t flags = 0) {
  const ValueId y = lp_add_value(m, ot);
  out.push_back(lp_add_op_span(m, kind, sub, ins.data(), ins.size(), &y, 1, aux,
                               law, flags));
  return y;
}
[[gnu::noinline]] ValueId lp_emit_val_op(Module& m, std::vector<OpId>& out,
                                         OpKind kind, uint16_t sub,
                                         std::initializer_list<ValueId> ins,
                                         Type ot, uint32_t aux = 0,
                                         uint8_t law = 0, uint8_t flags = 0) {
  const ValueId y = lp_add_value(m, ot);
  out.push_back(lp_add_op_span(m, kind, sub, ins.begin(), ins.size(), &y, 1,
                               aux, law, flags));
  return y;
}
}  // namespace

namespace {
using std::vector;

struct DenseValueIdMap {
  vector<ValueId> vals;
  ValueId get(uint32_t k) const {
    return k < vals.size() ? vals[k] : ValueId{};
  }
  bool count(uint32_t k) const { return get(k).valid(); }
  ValueId& operator[](uint32_t k) {
    if (k >= vals.size()) vals.resize(k + 1);
    return vals[k];
  }
};

struct DenseBitSet {
  vector<uint8_t> bits;
  vector<uint32_t> keys;
  size_t count_ = 0;
  bool empty() const { return count_ == 0; }
  bool count(uint32_t k) const { return k < bits.size() && bits[k] != 0; }
  bool insert(uint32_t k) {
    if (k >= bits.size()) bits.resize(k + 1, 0);
    if (bits[k]) return false;
    bits[k] = 1;
    keys.push_back(k);
    ++count_;
    return true;
  }
  void erase(uint32_t k) {
    if (k < bits.size() && bits[k]) {
      bits[k] = 0;
      --count_;
    }
  }
  void clear() {
    for (uint32_t k : keys) bits[k] = 0;
    keys.clear();
    count_ = 0;
  }
};

struct DenseUniformMap {
  vector<std::pair<ValueId, bool>> vals;
  bool count(uint32_t k) const {
    return k < vals.size() && vals[k].first.valid();
  }
  const std::pair<ValueId, bool>* find(uint32_t k) const {
    return count(k) ? &vals[k] : nullptr;
  }
  std::pair<ValueId, bool>& operator[](uint32_t k) {
    if (k >= vals.size()) vals.resize(k + 1, {ValueId{}, false});
    return vals[k];
  }
};

// Shared declarative cost model for loop/vectorization budgets.
constexpr TargetCostModel kLoopCost = default_cost_model();
constexpr int64_t kUnaryKernelMinLen = kLoopCost.unary_kernel_min_len;
// A loop of up to this many trips may evaluate its index values for every
// trip while it is vectorized.
constexpr int64_t kKnownLanesMax = int64_t{1} << 16;

// The payload of a runtime-integer density call that the lowering planned
// (log_prob), or null.
const RuntimeIntDensity* planned_int_density(const KernelSite& site) {
  if (site.opcode != OP_RUNTIME_INT_DENSITY || site.udata == nullptr)
    return nullptr;
  const auto* call = static_cast<const RuntimeIntDensity*>(site.udata.get());
  return call->planned() ? call : nullptr;
}

// The vector kernel that computes a Unary op with the op's own bits, value
// and pullback (unary_value and unary_pullback in stanlir_interp.cpp), and
// the primal values that its backward reads (KernelSite::primal_read_mask:
// bit 0 the input, bit 6 the output). The kernels of Exp and Tanh call the
// same libm function for each element in both directions, Sqrt and Square
// are exact, and OP_LOG1M calls stan::math::log1m for each element, which
// throws as the Unary op does. OP_LOGV is Eigen's packet log, a last bit
// off libm on about 8% of arguments, where libm is nearly always the closer
// of the two. Default and Fast take it all the same: libm's log made ldaK2
// and ldaK5 13 to 15% slower and moved no stored true value closer.
// OP_INV_LOGIT and OP_LOGIT take their kUnaryScalarExact variants, which
// compute the Unary op's value and pullback. A table row (UnaryOp::Table,
// the opcode in aux) takes its own kernel, which the same
// STANLI_SCALAR_UNARY_LIST row generates.
struct UnaryKernel {
  uint16_t opcode;
  uint8_t reads;
  bool may_throw;
  uint8_t variant = 0;
};

bool unary_kernel(const Op& op, UnaryKernel* k) {
  constexpr uint8_t kIn = 0x01, kOut = 0x40;
  if ((UnaryOp)op.sub == UnaryOp::Table) {
    if (!is_table_unary(op.aux)) return false;
    *k = {(uint16_t)op.aux, kIn | kOut, false};
    return true;
  }
  if (op.aux != 0) return false;
  switch ((UnaryOp)op.sub) {
    case UnaryOp::Exp:
      *k = {OP_EXPV, kOut, false};
      return true;
    case UnaryOp::Tanh:
      *k = {OP_TANHV, kIn, false};
      return true;
    case UnaryOp::Sqrt:
      *k = {OP_SQRT, kOut, false};
      return true;
    case UnaryOp::Square:
      *k = {OP_SQUARE, kIn, false};
      return true;
    case UnaryOp::Log1m:
      *k = {OP_LOG1M, kIn, true};
      return true;
    case UnaryOp::InvLogit:
      *k = {OP_INV_LOGIT, kIn | kOut, false, kUnaryScalarExact};
      return true;
    case UnaryOp::Logit:
      *k = {OP_LOGIT, kIn, false, kUnaryScalarExact};
      return true;
    case UnaryOp::Log:
      *k = {OP_LOGV, kIn, false};
      return true;
    case UnaryOp::Phi:
      *k = {OP_PHI, kIn | kOut, false};
      return true;
    case UnaryOp::InvPhi:
      *k = {OP_INV_PHI, kIn | kOut, false};
      return true;
    default:
      return false;
  }
}

// The STANLI_JIT_SPECIAL_* id of a Binary or Ternary special, or -1.
int special_id(const Op& op) {
  if (op.kind == OpKind::Ternary)
    return (TernaryOp)op.sub == TernaryOp::LogMix ? STANLI_JIT_SPECIAL_LOG_MIX
                                                  : -1;
  if (op.kind != OpKind::Binary) return -1;
  switch ((BinaryOp)op.sub) {
    case BinaryOp::LogSumExp:
      return STANLI_JIT_SPECIAL_LOG_SUM_EXP;
    case BinaryOp::LogDiffExp:
      return STANLI_JIT_SPECIAL_LOG_DIFF_EXP;
    case BinaryOp::MultiplyLog:
      return STANLI_JIT_SPECIAL_MULTIPLY_LOG;
    default:
      return -1;
  }
}

// Rewrites canonical elementwise High-IR ops into vector kernel calls once
// all High-IR optimizations have finished:
// - Unary ops on >= kUnaryKernelMinLen real elements (via unary_kernel).
// - Binary/Ternary specials on >= kUnaryKernelMinLen real elements (via
//   OP_SPECIAL_ELEMENTWISE), keeping distinct operands.
// - Real Binary Add/Sub/Mul on > kPairwiseBlock elements with matching or
//   scalar-broadcast operands (OP_ADD/OP_SUB/OP_MUL), preserving pairwise
//   summation for scalar-vs-vector adjoints and clearing kMayThrow because
//   operand lengths are statically compatible.
// Post-AD and Callback functions keep native ops: the exact callback runner
// takes no kernel calls (exact_direct_callback).
int lower_elementwise_kernels(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return 0;
  const FunctionRole role = m.functions[fn_idx].role;
  if (is_post_ad_role(role) || role == FunctionRole::Callback) return 0;
  vector<OpId> ops;
  walk_region(m, m.functions[fn_idx].body,
              [&](OpId oi, RegionId) { ops.push_back(oi); });
  int n = 0;
  for (OpId oi : ops) {
    const Op op = m.op(oi);
    if (op.n_out != 1) continue;
    const ValueId y = m.out(op, 0);
    if (!f64(m, y)) continue;
    const int64_t y_len = len(m, y);
    KernelSite s;
    const int id = special_id(op);
    if (op.kind == OpKind::Unary && op.n_in == 1 &&
        y_len >= kUnaryKernelMinLen) {
      const ValueId x = m.in(op, 0);
      UnaryKernel k;
      if (!f64(m, x) || len(m, x) != y_len || !unary_kernel(op, &k)) continue;
      if (!bind_kernel_site(k.opcode, k.variant, {len(m, x)}, y_len, {},
                            nullptr, &s))
        continue;
      s.may_throw = k.may_throw || (op.flags & kMayThrow);
      s.primal_read_mask = k.reads;
      s.adjoint_mask = 0x01;
    } else if (id >= 0 && y_len >= kUnaryKernelMinLen &&
               op.n_in == (op.kind == OpKind::Ternary ? 3 : 2)) {
      vector<int64_t> lens;
      bool ok = true;
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId x = m.in(op, k);
        ok = ok && f64(m, x) && (len(m, x) == 1 || len(m, x) == y_len);
        // The kernel would add both partials of a value that two operands
        // share to one cell in its own order; the op adds them otherwise.
        for (int j = 0; j < k; ++j) ok = ok && m.in(op, j) != x;
        lens.push_back(len(m, x));
      }
      if (!ok || !bind_kernel_site(OP_SPECIAL_ELEMENTWISE, 0, lens, y_len, {id},
                                   nullptr, &s))
        continue;
      s.may_throw = (op.flags & kMayThrow) != 0;
      s.primal_read_mask = (uint8_t)(((1u << op.n_in) - 1u) | 0x40u);
      s.adjoint_mask = (uint8_t)((1u << op.n_in) - 1u);
    } else if (op.kind == OpKind::Binary && op.n_in == 2 && op.law == 0 &&
               y_len > kPairwiseBlock &&
               ((BinaryOp)op.sub == BinaryOp::Add ||
                (BinaryOp)op.sub == BinaryOp::Sub ||
                (BinaryOp)op.sub == BinaryOp::Mul)) {
      const ValueId x0 = m.in(op, 0), x1 = m.in(op, 1);
      const int64_t l0 = len(m, x0), l1 = len(m, x1);
      if (!f64(m, x0) || !f64(m, x1) || (l0 != y_len && l0 != 1) ||
          (l1 != y_len && l1 != 1) || (l0 == 1 && l1 == 1))
        continue;
      const uint16_t opcode = (BinaryOp)op.sub == BinaryOp::Add   ? OP_ADD
                              : (BinaryOp)op.sub == BinaryOp::Sub ? OP_SUB
                                                                  : OP_MUL;
      if (!bind_kernel_site(opcode, 0, {l0, l1}, y_len, {}, nullptr, &s))
        continue;
      s.adjoint_mask = 0x3;
      s.may_throw = false;
    } else {
      continue;
    }
    lp_push_site(m, std::move(s));
    Op w = op;
    w.kind = OpKind::CallKernel;
    w.sub = (uint16_t)KernelCall::Forward;
    w.aux = (uint32_t)m.sites.size() - 1;
    w.law = 0;
    if (m.sites.back().may_throw)
      w.flags |= kMayThrow;
    else
      w.flags &= (uint8_t)~kMayThrow;
    m.replace_op(oi, w);
    ++n;
  }
  return n;
}

// Whether density `opcode` accepts every finite value of its argument `k`:
// that argument's only check is Stan Math's check_not_nan or check_finite
// (density_fused.cpp). Whether such a call throws then does not depend on the
// finite values that it reads there.
bool accepts_any_finite(uint16_t opcode, int k) {
  return density_accepts_any_finite(opcode, k);
}

// The elements of `v` when they are constants or the module's data.
const double* data_values(const Module& m, const FnInfo& I, ValueId v) {
  if (const double* p = const_data(m, I, v)) return p;
  const OpId d = I.def(v);
  if (!d.valid()) return nullptr;
  const Op dop = m.op(d);
  if (dop.kind != OpKind::Arg ||
      (int64_t)dop.aux + len(m, v) > (int64_t)m.data_pool.size())
    return nullptr;
  return m.data_pool.data() + dop.aux;
}

bool all_finite(const double* p, int64_t n) {
  for (int64_t k = 0; k < n; ++k)
    if (!std::isfinite(p[k])) return false;
  return true;
}

// A carried container that a loop body writes with C interleaved Inserts
// (vectorize_loops), and the C chains of ops that compute what they store:
// groups[g].ops[j] is chain j's op at position g, operands before readers.
struct ChainGroup {
  vector<OpId> ops;
};
struct Interleave {
  int slot = -1;
  int64_t c = 0;
  vector<ChainGroup> groups;
  ValueId root;  // chain 0's stored value
};

// Whether carried slot `slot` of the For loop whose body is `body` (region
// `body_r`, index `iv` from `lo`, `trip` trips) is written as an
// interleaved store: a chain of C >= 2 single-element Inserts from the
// carried argument to the Yield, the j-th in body order at flat element
// C * (iv - lo) + j of a container of C * trip elements, each of a value
// that one of C isomorphic chains of ops computes. Chains match position
// by position: the same kind, sub, law, flags and kernel, each op read
// only by its chain, and at each operand either one value that every
// chain reads or values that match in turn. An Extract's index operands
// may differ; vectorize_loops needs them known on every trip. Adds the
// chains' ops and the Inserts to `chain_ops`.
bool interleave_chains(const Module& m, const FnInfo& I, const Region& body,
                       RegionId body_r, OpId yield_op, int slot, ValueId iv,
                       int64_t lo, int64_t trip, Interleave* out,
                       DenseBitSet* chain_ops) {
  const ValueId arg = body.args[(size_t)slot + 1];
  ValueId cur = m.in(m.op(yield_op), slot);
  vector<OpId> inserts;
  for (;;) {
    const OpId d = I.def(cur);
    if (!d.valid() || I.op_region[d.v] != body_r) break;
    const Op dop = m.op(d);
    if (dop.kind != OpKind::Insert) break;
    if (!inserts.empty() && I.n_uses(cur) != 1) return false;
    inserts.push_back(d);
    cur = m.in(dop, 0);
  }
  if (cur != arg || inserts.size() < 2) return false;
  std::reverse(inserts.begin(), inserts.end());
  const int64_t c = (int64_t)inserts.size();
  const Type& t = m.type(arg);
  if (t.size() != c * trip) return false;
  vector<ValueId> roots;
  for (size_t j = 0; j < inserts.size(); ++j) {
    const Op op = m.op(inserts[j]);
    Affine a;
    if (!single_element_insert(m, op) ||
        !flat_index_affine(m, I, op, 1, op.n_in - 2, t, &a) || a.iv != iv.v ||
        a.coef != c || a.off != (int64_t)j - c * lo)
      return false;
    const ValueId v = m.in(op, op.n_in - 1);
    if (len(m, v) != 1 || m.type(v).elem != t.elem) return false;
    roots.push_back(v);
  }
  DenseBitSet seen;
  vector<ChainGroup> groups;
  auto match = [&](auto&& self, const vector<ValueId>& vs) -> bool {
    vector<OpId> ops;
    for (ValueId v : vs) {
      const OpId d = I.def(v);
      if (!d.valid() || I.op_region[d.v] != body_r || I.n_uses(v) != 1)
        return false;
      const Op dop = m.op(d);
      if (dop.n_out != 1 || dop.n_regions || !seen.insert(d.v)) return false;
      ops.push_back(d);
    }
    const Op o0 = m.op(ops[0]);
    switch (o0.kind) {
      case OpKind::Extract:
      case OpKind::Binary:
      case OpKind::Unary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast:
      case OpKind::CallKernel:
        break;
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::Insert:
      case OpKind::Gather:
      case OpKind::ScatterAdd:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Concat:
      case OpKind::Reduce:
      case OpKind::For:
      case OpKind::While:
      case OpKind::If:
      case OpKind::Yield:
      case OpKind::TargetAdd:
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::Rng:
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
      case OpKind::Copy:
      case OpKind::CheckIndex:
      case OpKind::DotRun:
      case OpKind::CustomVjp:
      case OpKind::Count_:
        return false;
    }
    for (OpId oi : ops) {
      const Op o = m.op(oi);
      if (o.kind != o0.kind || o.sub != o0.sub || o.law != o0.law ||
          o.flags != o0.flags || o.n_in != o0.n_in ||
          !same_shape(m.type(m.out(o, 0)), m.type(m.out(o0, 0))))
        return false;
      if (o.kind == OpKind::CallKernel) {
        const KernelSite& a = m.sites[o.aux];
        const KernelSite& b = m.sites[o0.aux];
        if (a.opcode != b.opcode || a.variant != b.variant ||
            a.idata != b.idata || a.udata != b.udata ||
            a.may_throw != b.may_throw || a.adjoint_mask != b.adjoint_mask)
          return false;
      } else if (o.aux != o0.aux) {
        return false;
      }
    }
    for (int k = 0; k < o0.n_in; ++k) {
      vector<ValueId> us;
      for (OpId oi : ops) us.push_back(m.in(m.op(oi), k));
      if (std::all_of(us.begin(), us.end(),
                      [&](ValueId u) { return u == us[0]; }))
        continue;
      if (o0.kind == OpKind::Extract && k >= 1) continue;
      if (!self(self, us)) return false;
    }
    groups.push_back({std::move(ops)});
    return true;
  };
  if (!match(match, roots)) return false;
  out->c = c;
  out->root = roots[0];
  out->groups = std::move(groups);
  for (uint32_t k : seen.keys)
    if (seen.bits[k]) chain_ops->insert(k);
  for (OpId ins : inserts) chain_ops->insert(ins.v);
  return true;
}

bool is_single_stdlib_density_loop(const Module& m,
                                   const vector<OpId>& body_ops,
                                   int body_target_adds, int loop_n_out) {
  if (loop_n_out != 0 || body_target_adds != 1) return false;
  int n_calls = 0;
  for (OpId boi : body_ops) {
    const Op bop = m.op(boi);
    if (bop.kind == OpKind::CallKernel) {
      if (++n_calls > 1 || (KernelCall)bop.sub != KernelCall::Forward ||
          bop.n_out != 1 || bop.aux >= m.sites.size() ||
          stdlib_density_n_int(m.sites[bop.aux].opcode) < 0)
        return false;
    } else if (bop.kind == OpKind::Binary || bop.kind == OpKind::Unary ||
               bop.kind == OpKind::Ternary || bop.kind == OpKind::Cmp ||
               bop.kind == OpKind::Select) {
      const bool pure_elem =
          bop.n_out == 1 &&
          (bop.flags & (kEffect | kMayThrow | kKeepUnread)) == 0 &&
          !op_can_ever_throw(m, bop) && !calls_checked_math(bop) &&
          !(bop.kind == OpKind::Unary &&
            unary_is_heavy(static_cast<UnaryOp>(bop.sub))) &&
          !(bop.kind == OpKind::Binary &&
            binary_is_heavy(static_cast<BinaryOp>(bop.sub)));
      if (!pure_elem) return false;
    } else if (bop.kind != OpKind::Extract && bop.kind != OpKind::Cast &&
               bop.kind != OpKind::TargetAdd && bop.kind != OpKind::Yield) {
      return false;
    }
  }
  return n_calls == 1;
}

template <typename RowEmitT, typename OutsideFn, typename KnownFn,
          typename OperandFn>
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
bool emit_interleaved_chains(Module& m, const FnInfo& I, int64_t trip,
                             const vector<Interleave>& interleaves,
                             vector<OpId>& emitted, vector<ValueId>& slot_value,
                             DenseUniformMap& uniform, RowEmitT& re,
                             int& interleave_throwing, const OutsideFn& outside,
                             const KnownFn& known_of,
                             const OperandFn& operand) {
  bool ok = true;
  for (const Interleave& il : interleaves) {
    if (!ok) break;
    const int64_t n = il.c * trip;
    auto ltype = [&](Elem e, uint8_t flags) {
      Type t = Type::vec((int32_t)n, e);
      t.flags = (uint8_t)(flags & kStaticVar);
      return t;
    };
    auto index_const = [&](const vector<double>& x) {
      const ValueId c =
          lp_emit_const(m, emitted, Type::vec((int32_t)n, Elem::I32), x.data());
      return c;
    };
    DenseValueIdMap lv, wide;
    auto shared = [&](ValueId v, bool lane_op, ValueId* w) {
      ValueId u;
      if (!operand(v, &u, false)) return false;
      if (len(m, u) == 1) {
        const auto* ut = uniform.find(v.v);
        const bool active = ut ? ut->second : I.act(u);
        if (!active || !lane_op) {
          *w = u;
          return true;
        }
      } else if (len(m, u) != trip) {
        return false;
      }
      ValueId& g = wide[u.v];
      if (!g.valid()) g = re.spread(u, il.c, true);
      *w = g;
      return true;
    };
    for (const ChainGroup& g : il.groups) {
      if (!ok) break;
      const Op o0 = m.op(g.ops[0]);
      const ValueId out0 = m.out(o0, 0);
      if (o0.kind == OpKind::Extract) {
        const ValueId x = m.in(o0, 0);
        vector<double> idx((size_t)n);
        ok = o0.n_in == 2 && outside(x) && m.type(x).rank <= 1;
        for (size_t j = 0; ok && j < g.ops.size(); ++j) {
          const vector<double>* at = known_of(m.in(m.op(g.ops[j]), 1));
          ok = at != nullptr;
          for (int64_t k = 0; ok && k < trip; ++k) {
            const double e = (*at)[(size_t)k];
            ok = e >= 0 && e < (double)len(m, x);
            idx[(size_t)(k * il.c + (int64_t)j)] = e;
          }
        }
        if (!ok) break;
        const ValueId w =
            lp_emit_val_op(m, emitted, OpKind::Gather, 0, {x, index_const(idx)},
                           ltype(m.type(x).elem, m.type(x).flags));
        lv[out0.v] = w;
        continue;
      }
      const bool call = o0.kind == OpKind::CallKernel;
      if (!call &&
          (op_is_pinned(o0) ||
           (o0.kind == OpKind::Binary &&
            (BinaryOp)o0.sub == BinaryOp::TripCount) ||
           (o0.kind == OpKind::Cast && (CastOp)o0.sub == CastOp::ToI32))) {
        ok = false;
        break;
      }
      const KernelSite* site = call ? &m.sites[o0.aux] : nullptr;
      if (call && (!has_op_trait(site->opcode, op_trait::kMergeableDensity) ||
                   !site->idata.empty() || site->stateful ||
                   (site->variant & DensityMode::kElementwiseBit) ||
                   (o0.flags & kEffect) || !f64(m, out0))) {
        ok = false;
        break;
      }
      vector<ValueId> ins;
      vector<int64_t> lens;
      bool any_lane = false;
      for (int k = 0; ok && k < o0.n_in; ++k) {
        const ValueId u = m.in(o0, k);
        bool same = true;
        for (OpId oi : g.ops) same = same && m.in(m.op(oi), k) == u;
        ValueId w;
        if (same) {
          ok = (!call || f64(m, u)) && shared(u, !call, &w);
        } else {
          const ValueId lw = lv.get(u.v);
          ok = lw.valid();
          if (ok) w = lw;
        }
        if (!ok) break;
        any_lane = any_lane || len(m, w) != 1;
        ins.push_back(w);
        lens.push_back(len(m, w));
      }
      if (!ok || !any_lane) {
        ok = false;
        break;
      }
      const ValueId w =
          lp_add_value(m, ltype(m.type(out0).elem, m.type(out0).flags));
      if (call) {
        KernelSite s;
        if (!rebind(*site, site->opcode,
                    (uint8_t)(site->variant | DensityMode::kElementwiseBit),
                    lens, n, &s) ||
            ((o0.flags & kMayThrow) && ++interleave_throwing > 1)) {
          ok = false;
          break;
        }
        s.unit_seed = false;
        lp_push_site(m, std::move(s));
        emitted.push_back(lp_add_op_vi(m, OpKind::CallKernel, o0.sub, ins, {w},
                                       (uint32_t)m.sites.size() - 1, o0.law,
                                       o0.flags));
      } else {
        emitted.push_back(lp_add_op_vi(m, o0.kind, o0.sub, ins, {w}, o0.aux,
                                       o0.law, o0.flags));
      }
      lv[out0.v] = w;
    }
    if (ok) slot_value[(size_t)il.slot] = lv.get(il.root.v);
  }
  return ok;
}
}  // namespace
namespace pass_detail {
// pass_vectorize_for_interp, in `mode`. Beyond the elementwise ops whose
// operands are lanes (element i - lo of a loop-invariant container, or an
// earlier lane) or inactive loop-invariant scalars, a body may hold:
//
// - Index values known for every trip: the loop index, constants, elements
//   of constant containers, and integer arithmetic and casts of these. A
//   CheckIndex of a known value that passes on every trip goes away; one
//   that fails on some trip keeps the loop. A known value read by a lane op
//   becomes a constant.
// - An Extract of a loop-invariant container at a known index that is in
//   range on every trip: a Gather of the trips' indices, which cannot throw.
// - A call of a real-argument density (op_trait::kMergeableDensity) on lanes
//   and loop-invariant scalars: one call of its elementwise form
//   (DensityMode::elementwise), whose element i is trip i's value and
//   partials bit for bit. A TargetAdd of the lanes adds them in trip order.
// - Active loop-invariant scalars. An elementwise op reads such a scalar
//   through a Gather of it per trip, whose pullback adds the trips'
//   contributions in the loop's descending order (Default mode).
// - A real add, subtract or multiply of more than kPairwiseBlock lanes keeps
//   a loop-invariant scalar operand unspread (no Gather); late lowering
//   (pass_lower_elementwise_kernels) turns it into the OP_ADD, OP_SUB or
//   OP_MUL kernel, whose scalar adjoint uses pairwise_sum (pairwise_sum.hpp).
// - An Extract of a loop-invariant container at an index that is the same
//   on every trip reads that element once, before the loop; the ops that
//   use it take it as a loop-invariant scalar.
// - A density call whose lanes only its TargetAdd reads becomes the
//   density's vector call, which adds the terms in its own order, as
//   pass_reroll_densities' call does. Its error names the element that
//   failed, as the vector call's errors do.
//
// In a function that takes kernel calls, a trip may also compute vectors
// of a fixed width w >= 2, its row of trip * w elements in trip-major order
// (a row lane):
//
// - an elementwise op whose operands are row lanes, lanes, loop-invariant
//   scalars or loop-invariant vectors of w elements (a lane repeats w
//   times, an invariant vector once per trip, each through a Gather);
// - a Concat of such pieces, as one Gather of their concatenation;
// - a run of w elements that the trip reads at stride w from a
//   loop-invariant container of static length (an array of vectors read
//   row by row), as one run Gather of the trips' rows, or as the container
//   itself when the trips read all of it and nothing else can have added
//   to its adjoint before (see the Gather case below);
// - a call that has a rows form (rows_site): cumsum and softmax of a row
//   lane, as one grouped call, and a categorical density of a lane outcome
//   and a row lane that only the TargetAdd reads, as one call of its rows
//   form that returns each row's term, which the TargetAdd adds in trip
//   order as the loop did (when that TargetAdd is the loop's only one);
// - single-element Inserts at known positions that fill a loop-invariant
//   vector (an unrolled inner loop), as the row of the stored lanes;
// - a Reduce of a row lane (any ReduceOp, law and aux), as one call of
//   OP_REDUCE_ROWS, which reduces each row with the interpreter's
//   reduce_value.
//
// Every op of a vectorized body that may throw, except the last one in
// body order, must throw on every trip or on none: a density call whose
// lanes are finite data at arguments that it accepts whatever their finite
// value (accepts_any_finite), the other operands loop-invariant. The first
// error that a failing call raises then stays the same.
// Whether the block engines run a log density's loop faster than its
// whole-container form: the loop carries nothing and stores nothing, so its
// lanes leave only through TargetAdd; it calls no kernel, so the vector form
// would gain no density, rows or reduce call; and every trip runs in 64-lane
// blocks (plan_block_loop) with no value or pullback called once per lane
// (block_lane_call, block_pullback_lane_call).
// Such a loop stays a loop and AD fuses its forward and backward trips, where
// the vector form writes and reads a container per op in each sweep. A
// hand-written Student-t loop of 5000 trips: 78 -> 26 us (JIT), 80 -> 42 us
// (interpreter); at 16 to 1024 trips the loop wins too. A body with pow takes
// a scalar pullback call per lane and loses to the vector form (25% at 40
// trips), as does one with a density call (2.6x for a two-normal mixture).
// AD tapes a loop instead of fusing it when the loop reads an active value
// defined inside another loop (plan_fused_loops, outer_cell_ok), and a
// kept loop that runs one trip at a time is far slower in the interpreter
// than the vector form. So the rule checks for that here, before AD has
// marked what is active, by taking every real value as active: every real
// value that the body reads from outside must be defined in the function's
// top region or in an If arm around the loop that no loop encloses.
bool loop_runs_better_in_blocks(const Module& m, uint32_t fn_idx, OpId li) {
  const Function& fn = m.functions[fn_idx];
  const Op loop = m.op(li);
  if (fn.role != FunctionRole::LogProb || loop.n_out != 0 ||
      loop.n_regions != 1 || (loop.law & kForReverse) ||
      m.region(loop, 0).args.size() != 1)
    return false;
  bool ok = true, target = false;
  // Each density call's value, and whether an op other than a TargetAdd
  // reads it.
  vector<uint32_t> density_ids;
  walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    target = target || op.kind == OpKind::TargetAdd;
    if (op.kind == OpKind::CallKernel) {
      const uint16_t opcode = m.site(op.site_id()).opcode;
      if (op.n_out == 1 && (opcode == OP_RUNTIME_INT_DENSITY ||
                            stdlib_density_n_int(opcode) >= 0))
        density_ids.push_back(m.out(op, 0).v);
      else
        ok = false;
    }
    const bool cheap_int =
        (op.kind == OpKind::Binary &&
         ((BinaryOp)op.sub == BinaryOp::IAdd ||
          (BinaryOp)op.sub == BinaryOp::ISub ||
          (BinaryOp)op.sub == BinaryOp::IMul ||
          (BinaryOp)op.sub == BinaryOp::TripCount)) ||
        (op.kind == OpKind::Unary && ((UnaryOp)op.sub == UnaryOp::INeg ||
                                      (UnaryOp)op.sub == UnaryOp::IAbs));
    if (op.kind == OpKind::Insert ||
        (op.kind == OpKind::Ternary &&
         (TernaryOp)op.sub == TernaryOp::LogMix) ||
        (!cheap_int && (block_lane_call(op) || block_pullback_lane_call(op))))
      ok = false;
  });
  if (!ok || !target) return false;
  if (!density_ids.empty()) {
    std::sort(density_ids.begin(), density_ids.end());
    density_ids.erase(std::unique(density_ids.begin(), density_ids.end()),
                      density_ids.end());
    vector<int> density_uses(density_ids.size(), 0);
    vector<uint8_t> density_other(density_ids.size(), 0);
    walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        const uint32_t iv = m.in(op, k).v;
        const auto it =
            std::lower_bound(density_ids.begin(), density_ids.end(), iv);
        if (it == density_ids.end() || *it != iv) continue;
        const size_t idx = (size_t)(it - density_ids.begin());
        ++density_uses[idx];
        if (op.kind != OpKind::TargetAdd) density_other[idx] = 1;
      }
    });
    // A term that only its TargetAdd reads takes the density's vector call
    // there (vectorize_loops), which the inliner writes as one checked block
    // loop that reduces in chunks. Keep only loops whose terms feed other ops.
    for (size_t idx = 0; idx < density_ids.size(); ++idx)
      if (!density_other[idx] && density_uses[idx] == 1) return false;
  }
  DenseBitSet body_vals;
  for (ValueId a : m.region(loop, 0).args) body_vals.insert(a.v);
  walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_out; ++k) body_vals.insert(m.out(op, k).v);
    for (int k = 0; k < op.n_regions; ++k)
      for (ValueId a : m.region(op, k).args) body_vals.insert(a.v);
  });
  // The real values that the body reads from outside.
  DenseBitSet outer;
  walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId v = m.in(op, k);
      if (f64(m, v) && !body_vals.count(v.v)) outer.insert(v.v);
    }
  });
  if (!outer.empty()) {
    for (ValueId p : fn.params) outer.erase(p.v);
    // The regions from the top to the loop, up to the first one that a
    // loop (rather than an If) opens.
    std::vector<RegionId> path;
    auto find = [&](auto&& self, RegionId r, bool arms) -> bool {
      if (arms) path.push_back(r);
      for (OpId oi : m.region(r).ops) {
        if (oi == li) return true;
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_regions; ++k)
          if (self(self, op.region_id(k), arms && op.kind == OpKind::If))
            return true;
      }
      if (arms) path.pop_back();
      return false;
    };
    find(find, fn.body, true);
    for (RegionId r : path) {
      for (ValueId a : m.region(r).args) outer.erase(a.v);
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_out; ++k) outer.erase(m.out(op, k).v);
      }
    }
    if (!outer.empty()) return false;
  }
  if (!density_ids.empty()) {
    const std::vector<OpId>& top_ops = m.region(fn.body).ops;
    const auto pos = std::find(top_ops.begin(), top_ops.end(), li);
    if (pos == top_ops.end()) return false;
    Module trial = m;
    Function& tf = trial.functions[fn_idx];
    std::vector<OpId>& top = trial.region(tf.body).ops;
    const auto at = top.begin() + (pos - top_ops.begin());
    DenseBitSet need;
    const auto read_by = [&](OpId oi) {
      const Op op = trial.op(oi);
      for (int k = 0; k < op.n_in; ++k) need.insert(trial.in(op, k).v);
      for (int r = 0; r < op.n_regions; ++r)
        walk_region(trial, op.region_id(r), [&](OpId x, RegionId) {
          const Op o = trial.op(x);
          for (int k = 0; k < o.n_in; ++k) need.insert(trial.in(o, k).v);
        });
    };
    std::vector<OpId> kept{li};
    read_by(li);
    for (auto it = std::make_reverse_iterator(at); it != top.rend(); ++it) {
      const Op op = trial.op(*it);
      bool read = false;
      for (int k = 0; k < op.n_out && !read; ++k)
        read = need.count(trial.out(op, k).v) != 0;
      if (!read) continue;
      kept.push_back(*it);
      read_by(*it);
    }
    std::reverse(kept.begin(), kept.end());
    top = std::move(kept);
    tf.results.clear();
    try {
      if (pass_inline_stdlib_densities(trial, fn_idx, PassOptions{}) == 0)
        return false;
    } catch (const std::logic_error&) {
      return false;
    }
    const Op t = trial.op(li);
    return t.kind == OpKind::For && t.n_regions == 1 &&
           loop_runs_better_in_blocks(trial, fn_idx, li);
  }
  return plan_block_loop(m, fn, loop.first_region);
}

int vectorize_loops(Module& m, uint32_t fn_idx, PassStats* stats,
                    bool block_loops) {
  const bool kernels = m.functions[fn_idx].role != FunctionRole::Callback;
  const FnInfo I = analyze(m, fn_idx);
  vector<vector<OpId>> replace(m.num_ops());
  vector<uint8_t> has_replace(m.num_ops(), 0);
  auto set_replace = [&](uint32_t oi, vector<OpId> seq) {
    if (oi >= replace.size()) {
      replace.resize(oi + 1);
      has_replace.resize(oi + 1, 0);
    }
    replace[oi] = std::move(seq);
    has_replace[oi] = 1;
  };
  Remap rm;
  int n_loops = 0;
  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    int64_t lo, hi;
    if (loop.kind != OpKind::For || !for_bounds(m, I, loop, &lo, &hi) ||
        hi < lo)
      continue;
    const int64_t trip = hi - lo + 1;
    if (trip < 2 || trip > INT_MAX) continue;
    // A loop that stays leaves nothing of the attempt in the module, whose
    // pool would otherwise keep the attempt's constants.
    const size_t n_types = m.types.size(), n_ops = m.num_ops(),
                 n_operands = m.operands.size(), n_pool = m.pool.size(),
                 n_sites = m.sites.size(), n_regions = m.regions.size();
    const auto keep_loop = [&] {
      m.types.resize(n_types);
      m.truncate_ops(n_ops);
      m.operands.resize(n_operands);
      m.pool.resize(n_pool);
      m.sites.resize(n_sites);
      m.regions.resize(n_regions);
    };
    const vector<OpId> body_ops = m.region(loop, 0).ops;
    const vector<ValueId> body_args = m.region(loop, 0).args;
    const std::optional<Op> y0 = yield_of(m, m.region(loop, 0));
    if (!y0 || body_args.size() != (size_t)loop.n_out + 1 ||
        y0->n_in != loop.n_out)
      continue;
    const OpId yield_op = body_ops.back();
    const ValueId iv = body_args[0];
    int body_target_adds = 0;
    for (OpId oi : body_ops)
      body_target_adds += m.op(oi).kind == OpKind::TargetAdd;
    // Lane values must not escape except through Inserts and the
    // TargetAdd; the index must feed indices only.
    bool escapes = false;
    for (OpId oi : body_ops) {
      if (escapes) break;
      const Op op = m.op(oi);
      for (int j = 0; !escapes && j < op.n_out; ++j)
        for (const auto& u : I.users[m.out(op, j).v])
          if (I.op_region[u.first.v] != loop.region_id(0)) escapes = true;
    }
    for (const auto& u : I.users[iv.v])
      if (I.op_region[u.first.v] != loop.region_id(0)) escapes = true;
    if (escapes || (block_loops && loop_runs_better_in_blocks(m, fn_idx, li)))
      continue;
    // Keep a single-use fresh-assignment producer For(lo, hi) writing mu[n]
    // intact when its sole consumer is a matching For(lo, hi) loop or a
    // stdlib-inlined density CallKernel (so pass_detail_fuse_producer_loops can
    // fuse it directly into the consumer's kForBlock loop without materializing
    // O(N) Gather/Add/Mul/mu DRAM buffers).
    if (block_loops && m.functions[fn_idx].role == FunctionRole::LogProb &&
        loop.n_out == 1 && loop.n_in == 3 && (lo == 0 || lo == 1) &&
        !(loop.law & kForReverse)) {
      const ValueId prod_out = m.out(loop, 0);
      const Type& pt = m.type(prod_out);
      const bool not_result =
          std::find(m.functions[fn_idx].results.begin(),
                    m.functions[fn_idx].results.end(),
                    prod_out) == m.functions[fn_idx].results.end();
      if (not_result && pt.elem == Elem::F64 && pt.rank == 1 &&
          pt.size() == trip && I.n_uses(prod_out) >= 1) {
        const ValueId iv_p = body_args[0], cur_vec = body_args[1];
        const OpId y_def = I.def(m.in(*y0, 0));
        Affine prod_a;
        bool is_fresh_prod =
            y_def.valid() && I.op_region[y_def.v] == loop.region_id(0) &&
            m.op(y_def).kind == OpKind::Insert && m.op(y_def).n_in == 3 &&
            !(m.op(y_def).law & (kInsertRun | kInsertSaveOld)) &&
            m.in(m.op(y_def), 0) == cur_vec && I.users[cur_vec.v].size() == 1 &&
            flat_index_affine(m, I, m.op(y_def), 1, 1, pt, &prod_a) &&
            prod_a.iv == iv_p.v && prod_a.coef == 1 && prod_a.off == -lo;
        bool prod_has_heavy = false;
        if (is_fresh_prod) {
          for (OpId boi : body_ops) {
            if (boi == y_def || boi == yield_op) continue;
            const Op bop = m.op(boi);
            if (is_control(bop.kind) || bop.kind == OpKind::CallKernel ||
                bop.kind == OpKind::TargetAdd || bop.kind == OpKind::Print ||
                bop.kind == OpKind::Rng || bop.kind == OpKind::Reject ||
                bop.kind == OpKind::FatalError || bop.kind == OpKind::Insert ||
                bop.kind == OpKind::CheckIndex ||
                (bop.flags & kMayThrow) != 0 || op_can_ever_throw(m, bop) ||
                calls_checked_math(bop)) {
              is_fresh_prod = false;
              break;
            }
            if ((bop.kind == OpKind::Unary &&
                 unary_is_heavy(static_cast<UnaryOp>(bop.sub))) ||
                (bop.kind == OpKind::Binary &&
                 binary_is_heavy(static_cast<BinaryOp>(bop.sub)))) {
              prod_has_heavy = true;
            }
          }
        }
        if (is_fresh_prod) {
          // Check all users are either a single stdlib-inlined density
          // CallKernel (non-GLM) or Extract(prod_out, ...) inside a single
          // matching For(lo, hi) consumer loop.
          const auto pusers = I.users[prod_out.v];
          bool keep_prod = false;
          if (pusers.size() == 1) {
            const Op cu = m.op(pusers[0].first);
            if (cu.kind == OpKind::CallKernel &&
                static_cast<KernelCall>(cu.sub) == KernelCall::Forward &&
                cu.n_out == 1) {
              const uint16_t opc = m.site(cu.site_id()).opcode;
              const bool is_glm = opc == OP_BERNOULLI_LOGIT_GLM_LPMF ||
                                  opc == OP_NORMAL_ID_GLM_LPDF ||
                                  opc == OP_POISSON_LOG_GLM_LPMF ||
                                  opc == OP_NEG_BINOMIAL_2_LOG_GLM_LPMF ||
                                  opc == OP_CATEGORICAL_LOGIT_GLM_LPMF ||
                                  opc == OP_ORDERED_LOGISTIC_LPMF;
              const OpId val_def = I.def(m.in(m.op(y_def), 2));
              const bool feeds_binomial_inv_logit =
                  opc == OP_BINOMIAL_LPMF && val_def.valid() &&
                  m.op(val_def).kind == OpKind::Unary &&
                  static_cast<UnaryOp>(m.op(val_def).sub) == UnaryOp::InvLogit;
              // Do not defer heavy producers feeding a stdlib density: it
              // inlines into separate check + eval loops, where
              // fuse_producer_loops_impl refuses to duplicate heavy ops.
              if (!is_glm && !feeds_binomial_inv_logit && !prod_has_heavy &&
                  (stdlib_density_n_int(opc) >= 0 ||
                   opc == OP_RUNTIME_INT_DENSITY) &&
                  I.op_region[pusers[0].first.v] == I.op_region[li.v]) {
                keep_prod = true;
              }
            }
          }
          if (!keep_prod) {
            OpId cons_loop{};
            bool all_same_for = true;
            for (const auto& [uoi, uarg] : pusers) {
              if (uarg != 0 || m.op(uoi).kind != OpKind::Extract ||
                  m.op(uoi).n_in != 2) {
                all_same_for = false;
                break;
              }
              const RegionId ur = I.op_region[uoi.v];
              const OpId owner = I.region_owner[ur.v];
              if (!owner.valid() || m.op(owner).kind != OpKind::For ||
                  (m.op(owner).law & kForReverse) ||
                  I.op_region[owner.v] != I.op_region[li.v]) {
                all_same_for = false;
                break;
              }
              int64_t clo = 0, chi = -1;
              if (!for_bounds(m, I, m.op(owner), &clo, &chi) ||
                  chi - clo + 1 != trip) {
                all_same_for = false;
                break;
              }
              if (!cons_loop.valid())
                cons_loop = owner;
              else if (cons_loop != owner) {
                all_same_for = false;
                break;
              }
            }
            if (!prod_has_heavy && all_same_for && cons_loop.valid())
              keep_prod = true;
          }
          if (keep_prod) continue;
        }
      }
    }
    auto outside = [&](ValueId v) {
      const RegionId r = I.region_of(v);
      return r.valid() && !I.within(r, loop.region_id(0));
    };
    // Element i - lo of whole-container access, as a flat affine index.
    auto lane_index = [&](const Op& op, int first, int count, const Type& t) {
      Affine a;
      return t.size() == trip &&
             flat_index_affine(m, I, op, first, count, t, &a) && a.iv == iv.v &&
             a.coef == 1 && a.off == -lo;
    };
    // Index values known for every trip, as the interpreter holds them.
    vector<vector<double>> known;
    const bool can_know = trip <= kKnownLanesMax;
    // The trips' values of v, or null when they are not known.
    auto known_of = [&](ValueId v) -> const vector<double>* {
      if (!can_know) return nullptr;
      if (v.v < known.size() && !known[v.v].empty()) return &known[v.v];
      vector<double> lanes;
      double x;
      if (v == iv) {
        for (int64_t k = 0; k < trip; ++k) lanes.push_back((double)(lo + k));
      } else if (outside(v) && const_scalar(m, I, v, &x)) {
        lanes.assign((size_t)trip, x);
      } else {
        return nullptr;
      }
      if (v.v >= known.size()) known.resize(v.v + 1);
      return &(known[v.v] = std::move(lanes));
    };
    // Each trip's value of a pure op of known operands, as the interpreter
    // computes it; false when some trip would throw or the op is not one of
    // these.
    auto evaluate = [&](const Op& op) {
      if (!can_know || op.n_out != 1 || len(m, m.out(op, 0)) != 1) return false;
      const ValueId out0 = m.out(op, 0);
      vector<double> lanes((size_t)trip);
      double x;
      switch (op.kind) {
        case OpKind::Const:
          if (!const_scalar(m, I, out0, &x)) return false;
          lanes.assign((size_t)trip, x);
          break;
        case OpKind::Cast: {
          const vector<double>* a = known_of(m.in(op, 0));
          if (!a) return false;
          for (int64_t k = 0; k < trip; ++k) {
            const double v = (*a)[(size_t)k];
            switch ((CastOp)op.sub) {
              case CastOp::ToF64:
                lanes[(size_t)k] = v;
                break;
              case CastOp::ToI32:
                if (!(v >= (double)INT_MIN && v <= (double)INT_MAX))
                  return false;
                lanes[(size_t)k] = std::trunc(v);
                break;
              default:
                return false;
            }
          }
          break;
        }
        case OpKind::Binary: {
          const BinaryOp b = (BinaryOp)op.sub;
          if (b != BinaryOp::IAdd && b != BinaryOp::ISub && b != BinaryOp::IMul)
            return false;
          const vector<double>* ap = known_of(m.in(op, 0));
          if (!ap) return false;
          const vector<double> a = *ap;
          const vector<double>* c = known_of(m.in(op, 1));
          if (!c) return false;
          for (int64_t k = 0; k < trip; ++k) {
            const int64_t u = (int64_t)a[(size_t)k];
            const int64_t w = (int64_t)(*c)[(size_t)k];
            const int64_t r = b == BinaryOp::IAdd   ? u + w
                              : b == BinaryOp::ISub ? u - w
                                                    : u * w;
            if (!fits_i32(r)) return false;
            lanes[(size_t)k] = (double)r;
          }
          break;
        }
        case OpKind::Extract: {
          // An element of a constant container.
          const ValueId c = m.in(op, 0);
          const double* p = const_data(m, I, c);
          const vector<double>* at =
              op.n_in == 2 ? known_of(m.in(op, 1)) : nullptr;
          if (!p || !at || m.type(c).rank > 1) return false;
          for (int64_t k = 0; k < trip; ++k) {
            const double j = (*at)[(size_t)k];
            if (!(j >= 0 && j < (double)len(m, c))) return false;
            lanes[(size_t)k] = p[(int64_t)j];
          }
          break;
        }
        case OpKind::Cmp: {
          const vector<double>* ap = known_of(m.in(op, 0));
          if (!ap) return false;
          const vector<double> a = *ap;
          const vector<double>* c = known_of(m.in(op, 1));
          if (!c) return false;
          for (int64_t k = 0; k < trip; ++k) {
            const double u = a[(size_t)k], w = (*c)[(size_t)k];
            bool r = false;
            switch ((CmpOp)op.sub) {
              case CmpOp::Lt:
                r = u < w;
                break;
              case CmpOp::Le:
                r = u <= w;
                break;
              case CmpOp::Gt:
                r = u > w;
                break;
              case CmpOp::Ge:
                r = u >= w;
                break;
              case CmpOp::Eq:
                r = u == w;
                break;
              case CmpOp::Ne:
                r = u != w;
                break;
              default:
                return false;
            }
            lanes[(size_t)k] = r ? 1.0 : 0.0;
          }
          break;
        }
        case OpKind::Arg:
        case OpKind::Unary:
        case OpKind::Ternary:
        case OpKind::Select:
        case OpKind::Insert:
        case OpKind::Gather:
        case OpKind::ScatterAdd:
        case OpKind::Broadcast:
        case OpKind::Reshape:
        case OpKind::Concat:
        case OpKind::Reduce:
        case OpKind::CallKernel:
        case OpKind::For:
        case OpKind::While:
        case OpKind::If:
        case OpKind::Yield:
        case OpKind::TargetAdd:
        case OpKind::Reject:
        case OpKind::FatalError:
        case OpKind::Print:
        case OpKind::Rng:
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
        case OpKind::Copy:
        case OpKind::CheckIndex:
        case OpKind::DotRun:
        case OpKind::CustomVjp:
        case OpKind::Count_:
          return false;
      }
      if (out0.v >= known.size()) known.resize(out0.v + 1);
      known[out0.v] = std::move(lanes);
      return true;
    };
    // Vectorize the body over `tile_len` lanes: either the whole loop
    // (dyn_base invalid, static_off == 0, tile_len == trip), a dynamic tile
    // inside a strip-mined For loop (dyn_base = tile_iv * tile_len covering
    // dyn_total = q * tile_len trips), or the static tail (dyn_base invalid,
    // static_off = q * tile_len, tile_len = r).
    auto emit_range =
        [&](int64_t tile_len, int64_t static_off, int64_t dyn_total,
            ValueId dyn_base, vector<OpId>& emitted, vector<OpId>& pre_ops,
            vector<ValueId>& slot_value, vector<Interleave>& interleaves,
            DenseUniformMap& uniform) -> bool {
      const bool tiled = dyn_base.valid();
      const bool full = !tiled && static_off == 0 && tile_len == trip;
      vector<OpId>& hoisted = tiled ? pre_ops : emitted;
      // The lane type: a carried container's shape, or a vector.
      Type lane = Type::vec((int32_t)tile_len);
      if (full) {
        for (int k = 0; k < loop.n_out; ++k)
          if (len(m, body_args[(size_t)k + 1]) == trip)
            lane = m.type(body_args[(size_t)k + 1]);
      }
      lane.flags = 0;
      auto lane_type = [&](Elem e, uint8_t flags) {
        Type t = lane;
        t.elem = e;
        t.flags = flags;
        return t;
      };
      DenseValueIdMap vec;  // lane scalar -> container
      DenseValueIdMap materialized;
      // Gather indices, by the index value that the trips' Extracts read.
      DenseValueIdMap gather_index;
      // Sliding-window kGatherRun slices waiting for OP_SUM_VEC / Reduce(Sum).
      struct SlidingGather {
        uint32_t key;
        ValueId base;
        int64_t start0;
        int64_t width;
      };
      vector<SlidingGather> sliding_gathers;
      auto find_sg = [&](uint32_t key) -> SlidingGather* {
        for (auto& sg : sliding_gathers)
          if (sg.key == key) return &sg;
        return nullptr;
      };
      int interleave_throwing = 0;
      // The ops of the body that may throw, in body order, and whether each
      // throws on every trip or on none (its lanes are finite data that it
      // accepts whatever their values).
      vector<uint8_t> throwers;
      // Lanes whose elements are all finite constants or finite data.
      DenseBitSet finite_lanes;
      // Number of lane-indexed reads of each carried vector slot
      // (body_args[k+1]).
      vector<uint32_t> carried_reads((size_t)loop.n_out, 0);
      bool ok = true;
      // An active loop-invariant scalar that an elementwise op reads, as one
      // Gather of it per trip (Default mode). Gather's pullback adds its
      // lanes in descending order, as the loop's backward added its trips,
      // where a broadcast operand's pullback would add them ascending: a long
      // sum that cancels can round differently in the two orders.
      DenseValueIdMap spread;
      DenseBitSet spread_vals;
      ValueId zero_index;
      auto spread_value = [&](ValueId w) { return spread_vals.count(w.v); };
      // The elementwise density calls emitted for the body, by their lanes:
      // the call's place in `emitted`, the scalar call's site and result, and
      // the operands' lengths.
      struct Density {
        uint32_t key;
        size_t at;
        uint32_t site;
        uint8_t variant;  // the summed call's variant
        ValueId out;
        vector<int64_t> lens;
      };
      vector<Density> densities;
      // The integers that a planned runtime-integer density reads as one
      // Concat of scalars (RuntimeIntDensity with more than one), by the
      // Concat.
      vector<std::pair<uint32_t, vector<ValueId>>> known_tuples;
      // A density term whose real arguments are loop-invariant, by the
      // scalar call's result: the term of each distinct outcome and the
      // number of trips that have it.
      vector<std::pair<uint32_t, vector<std::pair<ValueId, double>>>> repeated;
      // An op that only computes the integers of runtime-outcome densities:
      // a Concat of them, or a run of a table that holds them. The density
      // reads their values on every trip itself, or keeps the loop.
      auto runtime_outcome_ints = [&](const Op& op) {
        if ((op.kind != OpKind::Concat &&
             !(op.kind == OpKind::Gather && op.law == kGatherRun)) ||
            op.n_out != 1)
          return false;
        for (const auto& u : I.users[m.out(op, 0).v]) {
          const Op user = m.op(u.first);
          if (user.kind != OpKind::CallKernel || u.second != 0 ||
              user.aux >= m.sites.size() ||
              planned_int_density(m.sites[user.aux]) == nullptr)
            return false;
        }
        if (op.kind == OpKind::Gather) return true;
        vector<ValueId> pieces;
        for (int k = 0; k < op.n_in; ++k) {
          const ValueId u = m.in(op, k);
          if (len(m, u) != 1) return false;
          pieces.push_back(u);
        }
        known_tuples.push_back({m.out(op, 0).v, std::move(pieces)});
        return true;
      };
      auto operand = [&](ValueId v, ValueId* out, bool lane_op) {
        if (const ValueId vv = vec.get(v.v); vv.valid()) {
          *out = vv;
          return true;
        }
        bool invariant = outside(v) && len(m, v) == 1;
        bool active = invariant && I.act(v);
        if (const auto* ut = uniform.find(v.v)) {
          v = ut->first;
          invariant = true;
          active = ut->second;
        }
        if (invariant && active && lane_op) {
          ValueId& g = spread[v.v];
          if (!g.valid()) {
            if (!zero_index.valid()) {
              const vector<double> zeros((size_t)tile_len, 0.0);
              const auto c = lp_new_const(
                  m, Type::vec((int32_t)tile_len, Elem::I32), zeros.data());
              hoisted.push_back(c.first);
              zero_index = c.second;
            }
            Type gt = Type::vec((int32_t)tile_len, m.type(v).elem);
            gt.flags = (uint8_t)(m.type(v).flags & kStaticVar);
            g = lp_add_value(m, gt);
            emitted.push_back(
                lp_add_op(m, OpKind::Gather, 0, {v, zero_index}, {g}));
            if (!same_shape(gt, lane)) {
              const ValueId w =
                  lp_emit_val_op(m, emitted, OpKind::Reshape, 0, {g},
                                 lane_type(gt.elem, gt.flags));
              g = w;
            }
            spread_vals.insert(g.v);
          }
          *out = g;
          return true;
        }
        if (invariant) {
          *out = v;  // a loop-invariant scalar broadcasts
          return true;
        }
        const vector<double>* kt = known_of(v);
        if (!kt || len(m, v) != 1) return false;
        if (const ValueId mv = materialized.get(v.v); mv.valid()) {
          *out = mv;
          return true;
        }
        const vector<double>& lanes = *kt;
        const int64_t span_len = tiled ? dyn_total : tile_len;
        const double* span_ptr = lanes.data() + static_off;
        const bool is_uniform =
            std::all_of(span_ptr, span_ptr + span_len,
                        [&](double x) { return x == span_ptr[0]; });
        const Elem e = m.type(v).elem;
        if (is_uniform) {
          const ValueId c =
              lp_emit_const(m, hoisted, Type::scalar(e), span_ptr);
          *out = materialized[v.v] = c;
          return true;
        }
        if (tiled) {
          const ValueId all_c = lp_emit_const(
              m, pre_ops, Type::vec((int32_t)dyn_total, e), span_ptr);
          const ValueId g =
              lp_emit_val_op(m, emitted, OpKind::Gather, 0, {all_c, dyn_base},
                             lane_type(e, 0), 0, kGatherRun);
          if (all_finite(span_ptr, dyn_total)) finite_lanes.insert(g.v);
          *out = materialized[v.v] = g;
          return true;
        }
        const ValueId c = lp_emit_const(m, emitted, lane_type(e, 0), span_ptr);
        if (all_finite(span_ptr, tile_len)) finite_lanes.insert(c.v);
        *out = materialized[v.v] = c;
        return true;
      };
      // Row lanes (see above), by the per-trip vector.
      DenseValueIdMap rows;
      vector<std::pair<std::pair<uint32_t, int64_t>, ValueId>> spread_rows;
      auto row_type = [&](const Type& like, int64_t w) {
        Type t = Type::vec((int32_t)(tile_len * w), like.elem);
        t.flags = (uint8_t)(like.flags & kStaticVar);
        return t;
      };
      auto emit_const = [&](const vector<double>& x, Elem e) {
        const ValueId c = lp_emit_const(
            m, hoisted, Type::vec((int32_t)x.size(), e), x.data());
        return c;
      };
      RowEmitter re{m, tile_len,
                    [&](OpKind kind, uint16_t sub, const vector<ValueId>& ins,
                        Type t, uint32_t aux, uint8_t law, uint8_t flags) {
                      const ValueId y = lp_emit_val_op_vi(
                          m, emitted, kind, sub, ins, t, aux, law, flags);
                      return y;
                    },
                    [&](const vector<int32_t>& idx) {
                      return emit_const(vector<double>(idx.begin(), idx.end()),
                                        Elem::I32);
                    }};
      // Rows that an unrolled inner loop filled, column-major: the lanes of
      // its elements end to end, so element k of row r is at k * tile_len + r.
      // OP_REDUCE_ROWS reads them in place; any other reader takes them
      // trip-major through one Gather (trip_major).
      DenseValueIdMap column_rows;
      auto trip_major = [&](ValueId v) -> ValueId {
        if (const ValueId rv = rows.get(v.v); rv.valid()) return rv;
        const ValueId cv = column_rows.get(v.v);
        if (!cv.valid()) return ValueId{};
        const int64_t w = len(m, cv) / tile_len;
        const ValueId rv = re.concat_rows(cv, vector<int64_t>((size_t)w, 1));
        rows[v.v] = rv;
        return rv;
      };
      // v read as w elements per trip: a row lane, a lane repeated w times, a
      // loop-invariant vector of w elements once per trip, or a scalar, which
      // the op broadcasts unless it needs the `whole` rows.
      auto row_operand = [&](ValueId v, int64_t w, ValueId* out,
                             bool whole = false) {
        if (const ValueId rv = trip_major(v); rv.valid()) {
          *out = rv;
          return len(m, *out) == tile_len * w;
        }
        ValueId x = v;
        if (len(m, v) == 1) {
          if (!operand(v, &x, true)) return false;
          if (len(m, x) == 1 && !whole) {
            *out = x;
            return true;
          }
        } else if (len(m, v) != w || !outside(v)) {
          return false;
        }
        const std::pair<uint32_t, int64_t> sk{x.v, w};
        ValueId* gp = nullptr;
        for (auto& kv : spread_rows) {
          if (kv.first == sk) {
            gp = &kv.second;
            break;
          }
        }
        if (!gp) {
          spread_rows.push_back({sk, ValueId{}});
          gp = &spread_rows.back().second;
        }
        if (!gp->valid()) *gp = re.spread(x, w, len(m, v) == 1);
        *out = *gp;
        return true;
      };
      // A row that the trip builds element by element: Inserts at known
      // positions into a loop-invariant init, by the value of each version,
      // with the lane (or loop-invariant scalar) stored at each position.
      struct PartialRow {
        uint32_t key;
        vector<ValueId> elem;
      };
      vector<PartialRow> partial;
      // 1 when op computes a row lane or a rows call, 0 when it would but
      // cannot, -1 when it is not such an op.
      auto row_op = [&](const Op& op) -> int {
        if (!kernels || op.n_out != 1) return -1;
        const ValueId out0 = m.out(op, 0);
        const Type ot = m.type(out0);  // a copy: add_value grows m.types
        if (op.kind == OpKind::Insert) {
          // A row element by element (an unrolled inner loop): once every
          // position holds a lane or a loop-invariant scalar, the trips' rows
          // are one Gather of the elements' lanes in trip-major order.
          const ValueId x = m.in(op, 0);
          PartialRow* pt = nullptr;
          for (auto& pr : partial) {
            if (pr.key == x.v) {
              pt = &pr;
              break;
            }
          }
          const int64_t w = len(m, x);
          if (!pt && !(outside(x) && w >= 2 && f64(m, x) && ot.rank == 1))
            return -1;
          if (!single_element_insert(m, op) || op.n_in != 3 ||
              m.type(m.in(op, 2)).elem != Elem::F64)
            return 0;
          const vector<double>* at = known_of(m.in(op, 1));
          if (!at || !std::all_of(at->begin(), at->end(), [&](double j) {
                return j == (*at)[0] && j >= 0 && j < (double)w;
              }))
            return 0;
          ValueId v;
          if (!operand(m.in(op, 2), &v, true)) return 0;
          PartialRow row =
              pt ? *pt : PartialRow{out0.v, vector<ValueId>((size_t)w)};
          row.key = out0.v;
          row.elem[(size_t)(*at)[0]] = v;
          partial.push_back(row);
          if (!std::all_of(row.elem.begin(), row.elem.end(),
                           [](ValueId e) { return e.valid(); }))
            return 1;
          vector<ValueId> pieces;
          for (ValueId e : row.elem) {
            if (len(m, e) == 1) {
              Type bt = Type::vec((int32_t)tile_len, Elem::F64);
              bt.flags = (uint8_t)(m.type(e).flags & kStaticVar);
              const ValueId b =
                  lp_emit_val_op(m, emitted, OpKind::Broadcast, 0, {e}, bt);
              e = b;
            } else if (len(m, e) != tile_len) {
              return 0;
            }
            pieces.push_back(e);
          }
          const ValueId all = lp_emit_val_op_vi(m, emitted, OpKind::Concat, 0,
                                                pieces, row_type(ot, w));
          column_rows[out0.v] = all;
          return 1;
        }
        if (op.kind == OpKind::Reduce && op.n_in == 1 && len(m, out0) == 1 &&
            op.sub < (uint16_t)ReduceOp::Count_) {
          // A reduction of each trip's row: one OP_REDUCE_ROWS call, whose
          // row r is reduce_value of trip r's row, as the trip computed it.
          const int64_t w = len(m, m.in(op, 0));
          const ValueId cv = column_rows.get(m.in(op, 0).v);
          const bool cols = cv.valid();
          const ValueId rv = cols ? ValueId{} : rows.get(m.in(op, 0).v);
          if (!cols && !rv.valid()) return -1;
          const ValueId x = cols ? cv : rv;
          KernelSite rs;
          if (!bind_kernel_site(
                  OP_REDUCE_ROWS, (uint8_t)op.sub, {tile_len * w}, tile_len,
                  {(int32_t)w, (int32_t)op.law, (int32_t)op.aux,
                   cols ? 1 : (int32_t)w, cols ? (int32_t)tile_len : 1},
                  nullptr, &rs))
            return 0;
          rs.may_throw = false;
          rs.adjoint_mask = 0x1;
          lp_push_site(m, std::move(rs));
          const ValueId r = lp_add_value(
              m, lane_type(Elem::F64, (uint8_t)(ot.flags & kStaticVar)));
          emitted.push_back(lp_add_op(m, OpKind::CallKernel,
                                      (uint16_t)KernelCall::Forward, {x}, {r},
                                      (uint32_t)m.sites.size() - 1, 0, 0));
          vec[out0.v] = r;
          return 1;
        }
        if (op.kind == OpKind::Gather && (op.law & kGatherRun) &&
            op.n_in == 2 && !tiled) {
          // Trip k's w elements of a loop-invariant container at stride w
          // (an array of vectors read row by row): the trips' rows lie end
          // to end in it, so they are one contiguous run, which the bounds
          // below keep inside the container.
          const ValueId base = m.in(op, 0);
          const int64_t w = len(m, out0);
          Affine a;
          if (!outside(base) || !f64(m, base) || w < 2 || ot.rank != 1 ||
              !affine_of(m, I, m.in(op, 1), &a) || a.iv != iv.v || a.coef != w)
            return -1;
          // The run's start is an I32 constant and its row lane an I32-sized
          // vector: a container of static length that fits in an int32_t
          // bounds both once the run is inside it.
          if (len(m, base) > INT32_MAX) return 0;
          const int64_t start = w * (lo + static_off) + a.off;
          if (start < 0 || start + tile_len * w > len(m, base)) return 0;
          const Type rt = row_type(ot, w);
          // The container itself, when the trips read all of it, gives the
          // rows' pullbacks its adjoint to add into in place of a fresh one.
          // That has the same bits only while nothing else has added to it
          // yet: the container is data, or a function argument that only
          // this Gather reads (a value that an op defines may share its
          // adjoint cell with another value, stanlir_ad.cpp). Otherwise the
          // Gather keeps the rows' adjoints apart, and its pullback adds
          // each to the container's as the trips' Gathers did.
          const OpId bd = I.def(base);
          const bool own_adjoint =
              !I.act(base) || (I.n_uses(base) == 1 &&
                               (!bd.valid() || m.op(bd).kind == OpKind::Arg));
          if (own_adjoint && start == 0 && len(m, base) == tile_len * w &&
              same_shape(m.type(base), rt)) {
            rows[out0.v] = base;
            return 1;
          }
          const double start_d = (double)start;
          const ValueId sc =
              lp_emit_const(m, emitted, Type::scalar(Elem::I32), &start_d);
          const ValueId g = lp_emit_val_op(m, emitted, OpKind::Gather, 0,
                                           {base, sc}, rt, 0, kGatherRun);
          rows[out0.v] = g;
          return 1;
        }
        KernelSite rs;
        if (op.kind == OpKind::CallKernel &&
            (KernelCall)op.sub == KernelCall::Forward &&
            !(op.flags & kEffect) &&
            rows_site(m.sites[op.aux], tile_len, &rs, true)) {
          const int64_t w = rs.in_len[(size_t)rs.n_in - 1] / tile_len;
          ValueId z, y;
          if (!row_operand(m.in(op, op.n_in - 1), w, &z) ||
              len(m, z) != tile_len * w)
            return 0;
          vector<ValueId> ins{z};
          // A density's rows form returns each row's term, a lane that the
          // TargetAdd adds in trip order as the loop did. A sum of the
          // terms would add them before the target does, which rounds and
          // overflows differently: with a target of 1e308, terms -1e308 and
          // -1e308 sum to -inf, but the loop's target stays finite. That
          // order holds only while the TargetAdd is the loop's only one: the
          // vectorized body adds each TargetAdd's lane whole, so a trip's
          // term would come before the earlier trips' terms of the other
          // TargetAdds (terms -1e308 and then 1e308 on each of two trips
          // keep the loop's target finite, but give -inf as two lanes).
          const bool density = rs.opcode == OP_CATEGORICAL;
          if (density) {
            // The outcomes, one per trip; the term goes only to the TargetAdd.
            if (body_target_adds != 1 || I.n_uses(out0) != 1 ||
                !operand(m.in(op, 0), &y, false))
              return 0;
            const Type yt = Type::vec((int32_t)tile_len, m.type(y).elem);
            if (!same_shape(m.type(y), yt)) {
              const ValueId w1 = lp_add_value(m, yt);
              emitted.push_back(lp_add_op(
                  m, len(m, y) == 1 ? OpKind::Broadcast : OpKind::Reshape, 0,
                  {y}, {w1}));
              y = w1;
            }
            ins.insert(ins.begin(), y);
            if (rs.may_throw) throwers.push_back(0);
          }
          (density ? vec : rows)[out0.v] = re.call(
              op, std::move(rs), ins,
              density ? lane_type(Elem::F64, (uint8_t)(ot.flags & kStaticVar))
                      : row_type(m.type(z), w));
          return 1;
        }
        const int64_t w = ot.rank == 1 && ot.elem == Elem::F64 && ot.size() >= 2
                              ? ot.size()
                              : 0;
        if (!w) return -1;
        switch (op.kind) {
          case OpKind::Binary:
          case OpKind::Unary:
          case OpKind::Ternary:
          case OpKind::Cmp:
          case OpKind::Select:
          case OpKind::Cast: {
            if (op_is_pinned(op)) return 0;
            vector<ValueId> ins;
            for (int k = 0; k < op.n_in; ++k) {
              ValueId x;
              if (!row_operand(m.in(op, k), w, &x)) return 0;
              ins.push_back(x);
            }
            rows[out0.v] = re.elementwise(op, ins, row_type(ot, w));
            return 1;
          }
          case OpKind::Concat: {
            vector<ValueId> pieces;
            vector<int64_t> widths;
            for (int k = 0; k < op.n_in; ++k) {
              const ValueId u = m.in(op, k);
              ValueId x;
              if (!row_operand(u, len(m, u), &x, true) ||
                  m.type(x).elem != Elem::F64)
                return 0;
              pieces.push_back(x);
              widths.push_back(len(m, u));
            }
            rows[out0.v] = re.concat(pieces, widths, row_type(ot, w));
            return 1;
          }
          case OpKind::Const:
          case OpKind::Arg:
          case OpKind::Extract:
          case OpKind::Insert:
          case OpKind::Gather:
          case OpKind::ScatterAdd:
          case OpKind::Broadcast:
          case OpKind::Reshape:
          case OpKind::Reduce:
          case OpKind::CallKernel:
          case OpKind::For:
          case OpKind::While:
          case OpKind::If:
          case OpKind::Yield:
          case OpKind::TargetAdd:
          case OpKind::Reject:
          case OpKind::FatalError:
          case OpKind::Print:
          case OpKind::Rng:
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
          case OpKind::Copy:
          case OpKind::CheckIndex:
          case OpKind::DotRun:
          case OpKind::CustomVjp:
          case OpKind::Count_:
            return -1;
        }
        return -1;
      };
      // Interleaved stores: a carried container of C * trip elements that
      // each trip writes with C single-element Inserts, at flat elements
      // C * (i - lo) + j for its j-th Insert in body order, of values that C
      // isomorphic chains of ops compute (interleave_chains). Each chain
      // position becomes one op over C * trip lanes in trip-major order,
      // which is the order in which the loop ran them: the elements keep
      // their bits, a failing call raises the loop's first error, and a
      // Gather's pullback adds in the loop's descending order.
      DenseBitSet chain_ops;
      if (kernels && full)
        for (int k = 0; k < loop.n_out; ++k) {
          Interleave il;
          if (interleave_chains(m, I, m.region(loop, 0), loop.region_id(0),
                                yield_op, k, iv, lo, trip, &il, &chain_ops)) {
            il.slot = k;
            interleaves.push_back(std::move(il));
          }
        }
      for (OpId oi : body_ops) {
        if (!ok) break;
        if (chain_ops.count(oi.v)) continue;
        const Op op = m.op(oi);
        if (runtime_outcome_ints(op)) continue;
        if (const int r = row_op(op); r >= 0) {
          ok = r == 1;
          continue;
        }
        switch (op.kind) {
          case OpKind::Yield:
            break;
          case OpKind::Const:
            // Index arithmetic, or a constant that a lane op broadcasts.
            evaluate(op);
            break;
          case OpKind::CheckIndex: {
            const vector<double>* at =
                op.n_in == 1 ? known_of(m.in(op, 0)) : nullptr;
            ok = at && std::all_of(at->begin(), at->end(), [&](double raw) {
                   return raw >= 1.0 && raw <= (double)op.aux;
                 });
            if (ok && op.n_out == 1) {
              vector<double> copy = *at;
              const uint32_t ov = m.out(op, 0).v;
              if (ov >= known.size()) known.resize(ov + 1);
              known[ov] = std::move(copy);
            }
            break;
          }
          case OpKind::Binary:
          case OpKind::Unary:
          case OpKind::Ternary:
          case OpKind::Cmp:
          case OpKind::Select:
          case OpKind::Cast: {
            const ValueId out0 = m.out(op, 0);
            if (evaluate(op)) break;  // index arithmetic, known on every trip
            Affine a;
            if (m.type(out0).elem == Elem::I32 && affine_of(m, I, out0, &a))
              break;  // index arithmetic
            const bool vectorizable_checked_unary =
                op.kind == OpKind::Unary &&
                (UnaryOp)op.sub == UnaryOp::InvLogit &&
                (op.flags & kEffect) == 0;
            if ((op_is_pinned(op) && !vectorizable_checked_unary) ||
                len(m, out0) != 1 ||
                (op.kind == OpKind::Binary &&
                 (BinaryOp)op.sub == BinaryOp::TripCount) ||
                (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToI32)) {
              ok = false;
              break;
            }
            // A real add, subtract, multiply or pow of more than kPairwiseBlock
            // lanes keeps any loop-invariant scalar operand unspread as a
            // canonical Binary op; pass_lower_elementwise_kernels later lowers
            // Add/Sub/Mul to OP_ADD/OP_SUB/OP_MUL with pairwise scalar adjoints
            // and Pow stays inline with its scalar operand (accumulating active
            // scalar adjoints in descending order) when no active scalar is
            // shared with another op in the loop, preserving per-lane
            // cancellation while avoiding a Gather broadcast and reduction.
            if (op.kind == OpKind::Binary && kernels &&
                tile_len > kPairwiseBlock && f64(m, out0)) {
              const BinaryOp bo = (BinaryOp)op.sub;
              const bool unspread_pow = bo == BinaryOp::Pow;
              if (unspread_pow ||
                  (op.law == 0 && (bo == BinaryOp::Add || bo == BinaryOp::Sub ||
                                   bo == BinaryOp::Mul))) {
                ValueId x, y;
                if (operand(m.in(op, 0), &x, false) &&
                    operand(m.in(op, 1), &y, false) && f64(m, x) && f64(m, y) &&
                    (len(m, x) == tile_len || len(m, x) == 1) &&
                    (len(m, y) == tile_len || len(m, y) == 1) &&
                    ((len(m, x) != 1 && !spread_value(x)) ||
                     (len(m, y) != 1 && !spread_value(y)))) {
                  auto unique_active_scalar = [&](ValueId orig, ValueId val) {
                    if (len(m, val) != 1 || !I.act(val)) return true;
                    if (uniform.count(orig.v) || spread.count(val.v))
                      return false;
                    int uses = 0;
                    for (const auto& u : I.users[orig.v])
                      if (I.within(I.op_region[u.first.v], loop.region_id(0)))
                        ++uses;
                    return uses == 1;
                  };
                  if (!unspread_pow || (unique_active_scalar(m.in(op, 0), x) &&
                                        unique_active_scalar(m.in(op, 1), y))) {
                    const ValueId w = lp_add_value(
                        m, lane_type(Elem::F64, (uint8_t)(m.type(out0).flags &
                                                          kStaticVar)));
                    const uint8_t flags =
                        unspread_pow ? op.flags
                                     : (uint8_t)(op.flags & ~kMayThrow);
                    if (flags & kMayThrow) throwers.push_back(0);
                    emitted.push_back(
                        lp_add_op(m, OpKind::Binary, op.sub, {x, y}, {w}, 0,
                                  unspread_pow ? op.law : 0, flags));
                    vec[out0.v] = w;
                    break;
                  }
                }
              }
            }
            vector<ValueId> ins;
            bool any_lane = false;
            for (int k = 0; ok && k < op.n_in; ++k) {
              ValueId v;
              if (!operand(m.in(op, k), &v, true)) {
                ok = false;
                break;
              }
              // A spread scalar is not a lane: an op of loop-invariant
              // scalars alone would compute the same value on every lane.
              any_lane = any_lane || (len(m, v) != 1 && !spread_value(v));
              ins.push_back(v);
            }
            if (!ok || !any_lane) {
              ok = false;
              break;
            }
            const ValueId w = lp_add_value(
                m, lane_type(m.type(out0).elem,
                             (uint8_t)(m.type(out0).flags & kStaticVar)));
            if (op.flags & kMayThrow) throwers.push_back(0);
            emitted.push_back(lp_add_op_vi(m, op.kind, op.sub, ins, {w}, op.aux,
                                           op.law, op.flags));
            vec[out0.v] = w;
            break;
          }
          case OpKind::Extract: {
            const ValueId x = m.in(op, 0), out0 = m.out(op, 0);
            if (full && lane_index(op, 1, op.n_in - 1, m.type(x))) {
              int rslot = -1;
              for (int k = 0; k < loop.n_out; ++k)
                if (x == body_args[(size_t)k + 1]) rslot = k;
              if (rslot >= 0 && !slot_value[(size_t)rslot].valid()) {
                const ValueId init_v = m.in(loop, rslot + 2);
                if (same_shape(m.type(init_v), lane) ||
                    m.type(init_v).rank <= 1) {
                  vec[out0.v] = init_v;
                } else {
                  const ValueId w = lp_add_value(
                      m,
                      lane_type(m.type(init_v).elem,
                                (uint8_t)(m.type(init_v).flags & kStaticVar)));
                  emitted.push_back(
                      lp_add_op(m, OpKind::Reshape, 0, {init_v}, {w}));
                  vec[out0.v] = w;
                }
                ++carried_reads[(size_t)rslot];
                break;
              }
            }
            if (outside(x) && lane_index(op, 1, op.n_in - 1, m.type(x))) {
              evaluate(op);  // an element of constant data may be an index
              const double* p = I.act(x) ? nullptr : data_values(m, I, x);
              const bool finite = p && all_finite(p, len(m, x));
              if (full) {
                if (same_shape(m.type(x), lane) || m.type(x).rank <= 1) {
                  vec[out0.v] = x;
                } else {
                  const ValueId w = lp_add_value(
                      m, lane_type(m.type(x).elem,
                                   (uint8_t)(m.type(x).flags & kStaticVar)));
                  emitted.push_back(lp_add_op(m, OpKind::Reshape, 0, {x}, {w}));
                  vec[out0.v] = w;
                }
              } else {
                ValueId run_start = dyn_base;
                if (!tiled) {
                  const double off_d = (double)static_off;
                  const ValueId sc = lp_emit_const(
                      m, emitted, Type::scalar(Elem::I32), &off_d);
                  run_start = sc;
                }
                Type gt = Type::vec((int32_t)tile_len, m.type(x).elem);
                gt.flags = (uint8_t)(m.type(x).flags & kStaticVar);
                const ValueId g =
                    lp_emit_val_op(m, emitted, OpKind::Gather, 0,
                                   {x, run_start}, gt, 0, kGatherRun);
                vec[out0.v] = g;
              }
              if (finite) finite_lanes.insert(vec[out0.v].v);
              break;
            }
            // Affine contiguous run slice: flat index = iv + off with
            // 0 <= lo + off and hi + off < x.size() (supports partial slices
            // like s[12:192] and rank > 1 contiguous column slices without
            // allocating an index table).
            Affine a;
            if (outside(x) && len(m, out0) == 1 &&
                flat_index_affine(m, I, op, 1, op.n_in - 1, m.type(x), &a) &&
                a.iv == iv.v && a.coef == 1 && lo + a.off >= 0 &&
                hi + a.off < len(m, x)) {
              evaluate(op);  // an element of constant data may be an index
              const int64_t start0 = lo + a.off;
              ValueId run_start;
              if (tiled) {
                run_start = dyn_base;
                if (start0 != 0) {
                  const double start_d = (double)start0;
                  const ValueId sc = lp_emit_const(
                      m, pre_ops, Type::scalar(Elem::I32), &start_d);
                  run_start = lp_add_value(m, Type::scalar(Elem::I32));
                  emitted.push_back(lp_add_op(m, OpKind::Binary,
                                              (uint16_t)BinaryOp::IAdd,
                                              {dyn_base, sc}, {run_start}));
                }
              } else {
                const double start_d = (double)(start0 + static_off);
                const ValueId sc = lp_emit_const(
                    m, emitted, Type::scalar(Elem::I32), &start_d);
                run_start = sc;
              }
              Type gt = Type::vec((int32_t)tile_len, m.type(x).elem);
              gt.flags = (uint8_t)(m.type(x).flags & kStaticVar);
              const ValueId g =
                  lp_emit_val_op(m, emitted, OpKind::Gather, 0, {x, run_start},
                                 gt, 0, kGatherRun);
              if (same_shape(gt, lane)) {
                vec[out0.v] = g;
              } else {
                const ValueId w =
                    lp_emit_val_op(m, emitted, OpKind::Reshape, 0, {g},
                                   lane_type(gt.elem, gt.flags));
                vec[out0.v] = w;
              }
              const double* p = I.act(x) ? nullptr : data_values(m, I, x);
              if (p && all_finite(p + start0, trip))
                finite_lanes.insert(vec[out0.v].v);
              break;
            }
            if (evaluate(op)) break;  // an element of a constant
            // An element at a known index of a loop-invariant container.
            const vector<double>* at =
                op.n_in == 2 ? known_of(m.in(op, 1)) : nullptr;
            const int64_t size = len(m, x);
            if (!at || !outside(x) || m.type(x).rank > 1 || len(m, out0) != 1 ||
                !std::all_of(at->begin(), at->end(), [&](double j) {
                  return j >= 0 && j < (double)size;
                })) {
              ok = false;
              break;
            }
            // One index on every trip: that element, read once. Each op that
            // reads it then takes it as a loop-invariant scalar.
            if (std::all_of(at->begin(), at->end(),
                            [&](double j) { return j == (*at)[0]; })) {
              if (!uniform.count(out0.v)) {
                const int32_t j = (int32_t)(*at)[0];
                const double jd = (double)j;
                const ValueId c =
                    lp_emit_const(m, hoisted, Type::scalar(Elem::I32), &jd);
                Type st = Type::scalar(m.type(x).elem);
                st.flags = (uint8_t)(m.type(x).flags & kStaticVar);
                const ValueId s =
                    lp_emit_val_op(m, hoisted, OpKind::Extract, 0, {x, c}, st);
                uniform[out0.v] = {s, I.act(x)};
              }
              break;
            }
            // A container that plain Gathers by constant indices (and
            // Reshapes) build from another, such as rep_matrix(alpha', n):
            // the trips read that one at the composed indices, without the
            // intermediate copy.
            ValueId src = x;
            vector<double> composed;
            while (!tiled) {
              const OpId d = I.def(src);
              if (!d.valid()) break;
              const Op g = m.op(d);
              if (g.kind == OpKind::Reshape && g.n_in == 1 && g.n_out == 1 &&
                  len(m, m.in(g, 0)) == len(m, src)) {
                src = m.in(g, 0);
                continue;
              }
              if (g.kind != OpKind::Gather || g.law != 0 || g.n_in != 2 ||
                  g.n_out != 1 || !outside(m.in(g, 0)) ||
                  m.type(m.in(g, 0)).elem != m.type(x).elem)
                break;
              const ValueId gi = m.in(g, 1);
              const double* p = const_data(m, I, gi);
              if (!p || len(m, gi) != len(m, src)) break;
              if (composed.empty())
                composed.assign(at->begin() + static_off,
                                at->begin() + static_off + tile_len);
              for (double& j : composed) j = p[(int64_t)j];
              src = m.in(g, 0);
            }
            if (!composed.empty()) {
              const auto c = lp_new_const(
                  m, Type::vec((int32_t)tile_len, Elem::I32), composed.data());
              emitted.push_back(c.first);
              Type gt = Type::vec((int32_t)tile_len, m.type(x).elem);
              gt.flags = (uint8_t)(m.type(src).flags & kStaticVar);
              const ValueId g = lp_emit_val_op(m, emitted, OpKind::Gather, 0,
                                               {src, c.second}, gt);
              if (same_shape(gt, lane)) {
                vec[out0.v] = g;
              } else {
                const ValueId w =
                    lp_emit_val_op(m, emitted, OpKind::Reshape, 0, {g},
                                   lane_type(gt.elem, gt.flags));
                vec[out0.v] = w;
              }
              break;
            }
            ValueId& idx = gather_index[m.in(op, 1).v];
            if (!idx.valid()) {
              if (tiled) {
                const auto all_c = lp_new_const(
                    m, Type::vec((int32_t)dyn_total, Elem::I32), at->data());
                pre_ops.push_back(all_c.first);
                idx = lp_add_value(m, Type::vec((int32_t)tile_len, Elem::I32));
                emitted.push_back(lp_add_op(m, OpKind::Gather, 0,
                                            {all_c.second, dyn_base}, {idx}, 0,
                                            kGatherRun));
              } else {
                const ValueId c = lp_emit_const(
                    m, emitted, Type::vec((int32_t)tile_len, Elem::I32),
                    at->data() + static_off);
                idx = c;
              }
            }
            Type gt = Type::vec((int32_t)tile_len, m.type(x).elem);
            gt.flags = (uint8_t)(m.type(x).flags & kStaticVar);
            const ValueId g =
                lp_emit_val_op(m, emitted, OpKind::Gather, 0, {x, idx}, gt);
            if (same_shape(gt, lane)) {
              vec[out0.v] = g;
            } else {
              const ValueId w =
                  lp_emit_val_op(m, emitted, OpKind::Reshape, 0, {g},
                                 lane_type(gt.elem, gt.flags));
              vec[out0.v] = w;
            }
            break;
          }
          case OpKind::Gather: {
            // Sliding-window contiguous slice: Gather(kGatherRun, base,
            // affine(iv, coef=1, off=c), W) feeding OP_SUM_VEC or Reduce(Sum).
            const ValueId out0 = op.n_out == 1 ? m.out(op, 0) : ValueId{};
            if (tiled || !kernels || !(op.law & kGatherRun) || op.n_in != 2 ||
                op.n_out != 1) {
              ok = false;
              break;
            }
            const ValueId base = m.in(op, 0), start_v = m.in(op, 1);
            const int64_t width = len(m, out0);
            Affine a;
            if (!outside(base) || !f64(m, base) || width < 2 ||
                !affine_of(m, I, start_v, &a) || a.iv != iv.v || a.coef != 1) {
              ok = false;
              break;
            }
            const int64_t start0 = lo + a.off;
            if (start0 < 0 || start0 + trip - 1 + width > len(m, base)) {
              ok = false;
              break;
            }
            if (SlidingGather* prev = find_sg(out0.v))
              *prev = SlidingGather{out0.v, base, start0, width};
            else
              sliding_gathers.push_back(
                  SlidingGather{out0.v, base, start0, width});
            break;
          }
          case OpKind::Reduce: {
            const ValueId out0 = op.n_out == 1 ? m.out(op, 0) : ValueId{};
            if (!kernels || (ReduceOp)op.sub != ReduceOp::Sum || op.n_in != 1 ||
                op.n_out != 1 || len(m, out0) != 1 || !f64(m, out0)) {
              ok = false;
              break;
            }
            const SlidingGather* sg = find_sg(m.in(op, 0).v);
            if (!sg) {
              ok = false;
              break;
            }
            uint8_t variant = (uint8_t)(op.law & 0x0Fu);
            vector<int32_t> idata = {(int32_t)sg->start0, (int32_t)sg->width,
                                     (int32_t)trip};
            KernelSite s;
            if (!bind_kernel_site(OP_SLIDING_SUM, variant, {len(m, sg->base)},
                                  trip, std::move(idata), nullptr, &s)) {
              ok = false;
              break;
            }
            s.may_throw = false;
            s.adjoint_mask = 0x1;
            lp_push_site(m, std::move(s));
            const uint8_t sv =
                (uint8_t)((m.type(out0).flags | m.type(sg->base).flags) &
                          kStaticVar);
            const ValueId w = lp_emit_val_op(
                m, emitted, OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                {sg->base}, lane_type(Elem::F64, sv),
                (uint32_t)m.sites.size() - 1, 0, 0);
            vec[out0.v] = w;
            const double* p =
                I.act(sg->base) ? nullptr : data_values(m, I, sg->base);
            if (p && all_finite(p + sg->start0, trip + sg->width - 1))
              finite_lanes.insert(w.v);
            break;
          }
          case OpKind::CallKernel: {
            const ValueId out0 = op.n_out == 1 ? m.out(op, 0) : ValueId{};
            const KernelSite* site =
                op.aux < m.sites.size() ? &m.sites[op.aux] : nullptr;
            if (!kernels || !site || op.n_out != 1 ||
                (KernelCall)op.sub != KernelCall::Forward || site->stateful ||
                (op.flags & kEffect) || len(m, out0) != 1 || !f64(m, out0)) {
              ok = false;
              break;
            }
            // Sliding-window OP_SUM_VEC over a kGatherRun slice.
            if (site->opcode == OP_SUM_VEC && op.n_in == 1) {
              const SlidingGather* sg = find_sg(m.in(op, 0).v);
              if (!sg) {
                ok = false;
                break;
              }
              uint8_t variant = (uint8_t)(site->variant & 0x0Fu);
              vector<int32_t> idata = {(int32_t)sg->start0, (int32_t)sg->width,
                                       (int32_t)trip};
              if (!site->idata.empty()) idata.push_back(site->idata[0]);
              KernelSite s;
              if (!bind_kernel_site(OP_SLIDING_SUM, variant, {len(m, sg->base)},
                                    trip, std::move(idata), nullptr, &s)) {
                ok = false;
                break;
              }
              s.may_throw = false;
              s.adjoint_mask = site->adjoint_mask;
              lp_push_site(m, std::move(s));
              const uint8_t sv =
                  (uint8_t)((m.type(out0).flags | m.type(sg->base).flags) &
                            kStaticVar);
              const ValueId w = lp_emit_val_op(
                  m, emitted, OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                  {sg->base}, lane_type(Elem::F64, sv),
                  (uint32_t)m.sites.size() - 1, 0, 0);
              vec[out0.v] = w;
              const double* p =
                  I.act(sg->base) ? nullptr : data_values(m, I, sg->base);
              if (p && all_finite(p + sg->start0, trip + sg->width - 1))
                finite_lanes.insert(w.v);
              break;
            }
            // A real-argument or integer-outcome density, as its
            // elementwise form. An integer outcome is a constant of the site's
            // idata, the same on every trip, or a runtime value of input 0
            // (a planned RuntimeIntDensity) whose trips' values are known.
            const RuntimeIntDensity* rcall = planned_int_density(*site);
            const uint16_t opcode = rcall ? rcall->opcode() : site->opcode;
            const uint8_t variant = rcall ? rcall->variant : site->variant;
            const int first_real = rcall ? 1 : 0;
            const bool is_idata_dens =
                has_op_trait(opcode, op_trait::kMergeableIdataDensity);
            if (!has_op_trait(opcode, op_trait::kMergeableAnyDensity) ||
                (!is_idata_dens && !site->idata.empty()) ||
                (is_idata_dens && !rcall && site->udata != nullptr) ||
                (variant & DensityMode::kElementwiseBit)) {
              ok = false;
              break;
            }
            const size_t header = (size_t)outcome_idata_header(opcode);
            const bool grouped = is_grouped_int_density(opcode);
            // The scalar call's idata on trip t of the tile.
            vector<int32_t> lane_idata(site->idata.begin(), site->idata.end());
            // Each integer argument's values on every trip.
            vector<vector<double>> outcomes;
            if (rcall) {
              lane_idata = rcall->idata;
              const ValueId ints = m.in(op, 0);
              const vector<ValueId>* kt = nullptr;
              for (const auto& kv : known_tuples) {
                if (kv.first == ints.v) {
                  kt = &kv.second;
                  break;
                }
              }
              const OpId d = I.def(ints);
              if (kt) {
                for (ValueId u : *kt)
                  if (const vector<double>* k = known_of(u))
                    outcomes.push_back(*k);
              } else if (len(m, ints) == 1) {
                if (const vector<double>* k = known_of(ints))
                  outcomes.push_back(*k);
              } else if (d.valid() && m.op(d).kind == OpKind::Gather &&
                         m.op(d).law == kGatherRun && m.op(d).n_in == 2) {
                // The trip's row of a table of the integers (loop data
                // tables make one of a Concat), at a known start.
                const Op g = m.op(d);
                const double* table = const_data(m, I, m.in(g, 0));
                const vector<double>* start = known_of(m.in(g, 1));
                const int64_t n = len(m, m.in(g, 0)), w = len(m, ints);
                if (table && start &&
                    std::all_of(start->begin(), start->end(), [&](double j) {
                      return j >= 0 && j + (double)w <= (double)n;
                    })) {
                  outcomes.assign((size_t)w, vector<double>((size_t)trip));
                  for (int64_t t = 0; t < trip; ++t)
                    for (int64_t j = 0; j < w; ++j)
                      outcomes[(size_t)j][(size_t)t] =
                          table[(int64_t)(*start)[(size_t)t] + j];
                }
              }
              const bool all_scalar_ints =
                  !rcall ||
                  std::all_of(
                      rcall->arguments.begin(), rcall->arguments.end(),
                      [](const auto& a) { return !a.integer || a.len == 1; });
              if (tiled || !all_scalar_ints ||
                  (int)outcomes.size() != rcall->spec->integer_args) {
                ok = false;
                break;
              }
              // A trip whose outcome is outside its support (negative, or
              // more successes than trials) keeps the loop rolled, so that
              // each trip makes its own call as Stan does. beta_binomial
              // returns -inf for such an outcome, and a vector call that
              // held it would return -inf with no partial for the other
              // trips either. The other densities throw, on every path.
              bool outside_support = false;
              for (size_t t = 0; t < outcomes[0].size(); ++t)
                outside_support =
                    outside_support || outcomes[0][t] < 0 ||
                    (grouped &&
                     (outcomes[1][t] < 0 || outcomes[0][t] > outcomes[1][t]));
              if (outside_support) {
                ok = false;
                break;
              }
            }
            const auto trip_idata = [&](int64_t t) {
              if (rcall)
                for (const auto& [at, from] : rcall->slots)
                  lane_idata[(size_t)at] =
                      (int32_t)outcomes[(size_t)from][(size_t)(static_off + t)];
              return lane_idata;
            };
            vector<int32_t> idata;
            if (is_idata_dens) {
              if (grouped) {
                if (lane_idata.size() != 5 || lane_idata[0] != 1 ||
                    lane_idata[2] != 1 || (lane_idata[4] >> 2) != 0) {
                  ok = false;
                  break;
                }
                vector<int32_t> n, N;
                for (int64_t t = 0; t < tile_len; ++t) {
                  const vector<int32_t> l = trip_idata(t);
                  n.push_back(l[1]);
                  N.push_back(l[3]);
                }
                idata.reserve((size_t)(2 * tile_len + 3));
                idata.push_back((int32_t)tile_len);
                idata.insert(idata.end(), n.begin(), n.end());
                idata.push_back((int32_t)tile_len);
                idata.insert(idata.end(), N.begin(), N.end());
                idata.push_back(0);
              } else {
                if (lane_idata.size() != 1 + header) {
                  ok = false;
                  break;
                }
                for (int64_t t = 0; t < tile_len; ++t)
                  idata.push_back(trip_idata(t)[0]);
                idata.insert(idata.end(), lane_idata.begin() + 1,
                             lane_idata.end());
              }
            }
            vector<ValueId> ins;
            vector<int64_t> lens;
            bool any_lane = false;
            for (int k = first_real; ok && k < op.n_in; ++k) {
              const ValueId u = m.in(op, k);
              ValueId v;
              if (header > 0 && k > first_real && outside(u) && f64(m, u) &&
                  len(m, u) >= 1) {
                // Shared cutpoints vector of an ordered density.
                v = u;
              } else if (!f64(m, u) || !operand(u, &v, false)) {
                ok = false;
                break;
              } else {
                any_lane = any_lane || len(m, v) != 1;
              }
              ins.push_back(v);
              lens.push_back(len(m, v));
            }
            if (ok && rcall && !any_lane) {
              // Only the outcome varies by trip: one scalar call per distinct
              // outcome, which the TargetAdd adds times its count (as
              // pass_cse and pass_split_target_sums treat the copies of an
              // unrolled loop).
              std::map<vector<int32_t>, size_t> group_of;
              vector<std::pair<vector<int32_t>, double>> groups;
              for (int64_t t = 0; t < tile_len; ++t) {
                vector<int32_t> l = trip_idata(t);
                const auto g = group_of.emplace(l, groups.size());
                if (g.second) groups.push_back({std::move(l), 0.0});
                groups[g.first->second].second += 1.0;
              }
              // m.sites grows below, which moves *site.
              const uint8_t adjoint_mask =
                  (uint8_t)(site->adjoint_mask >> first_real);
              vector<std::pair<ValueId, double>> terms;
              for (auto& [scalar_idata, count] : groups) {
                KernelSite s;
                if (!bind_kernel_site(opcode, variant, lens, 1,
                                      std::move(scalar_idata), nullptr, &s)) {
                  ok = false;
                  break;
                }
                s.adjoint_mask = adjoint_mask;
                lp_push_site(m, std::move(s));
                Type tt = Type::scalar();
                tt.flags = (uint8_t)(m.type(out0).flags & kStaticVar);
                const ValueId t = lp_emit_val_op_vi(
                    m, emitted, OpKind::CallKernel, op.sub, ins, tt,
                    (uint32_t)m.sites.size() - 1, op.law, op.flags);
                terms.push_back({t, count});
              }
              if (!ok) break;
              // Which trip's outcome fails, if one does, decides the error.
              if (op.flags & kMayThrow) throwers.push_back(0);
              repeated.push_back({out0.v, std::move(terms)});
              break;
            }
            KernelSite s;
            bool bound = false;
            if (ok && any_lane) {
              const uint8_t ev =
                  (uint8_t)(variant | DensityMode::kElementwiseBit);
              if (is_idata_dens) {
                bound = bind_kernel_site(opcode, ev, lens, tile_len,
                                         std::move(idata), nullptr, &s);
                if (bound)
                  s.adjoint_mask = (uint8_t)(site->adjoint_mask >> first_real);
              } else {
                bound = rebind(*site, opcode, ev, lens, tile_len, &s);
              }
            }
            if (!bound) {
              ok = false;
              break;
            }
            if (op.flags & kMayThrow) {
              // A runtime outcome may fail on some trips only.
              bool uniform_throw = rcall == nullptr;
              for (size_t k = 0; k < ins.size(); ++k)
                uniform_throw =
                    uniform_throw && (len(m, ins[k]) == 1 ||
                                      (finite_lanes.count(ins[k].v) &&
                                       accepts_any_finite(opcode, (int)k)));
              throwers.push_back(uniform_throw ? 1 : 0);
            }
            s.unit_seed = false;
            lp_push_site(m, std::move(s));
            const ValueId w = lp_add_value(
                m, lane_type(Elem::F64,
                             (uint8_t)(m.type(out0).flags & kStaticVar)));
            emitted.push_back(lp_add_op_vi(m, OpKind::CallKernel, op.sub, ins,
                                           {w}, (uint32_t)m.sites.size() - 1,
                                           op.law, op.flags));
            vec[out0.v] = w;
            densities.push_back(
                {w.v, emitted.size() - 1, op.aux, variant, out0, lens});
            break;
          }
          case OpKind::Insert: {
            if (!full) {
              ok = false;
              break;
            }
            int slot = -1;
            for (int k = 0; k < loop.n_out; ++k)
              if (m.in(op, 0) == body_args[(size_t)k + 1]) slot = k;
            if (slot < 0 || !single_element_insert(m, op) ||
                m.in(m.op(yield_op), slot) != m.out(op, 0) ||
                slot_value[(size_t)slot].valid()) {
              ok = false;
              break;
            }
            const ValueId v = m.in(op, op.n_in - 1);
            const ValueId vv = vec.get(v.v);
            const Type slot_t = m.type(m.in(op, 0));
            if (!vv.valid() || m.type(v).elem != slot_t.elem) {
              ok = false;
              break;
            }
            if (lane_index(op, 1, op.n_in - 2, slot_t)) {
              slot_value[(size_t)slot] = vv;
              break;
            }
            // A flat single-index Insert at a known-data bijection
            // perm[0..trip-1] writes each trip's lane to a unique element.
            // Invert the permutation and Gather once instead of keeping the
            // scalar loop: each source lane receives exactly one pullback
            // contribution.
            if (op.n_in != 3 || slot_t.size() != trip ||
                carried_reads[(size_t)slot] != 0 ||
                m.type(m.in(op, 1)).elem != Elem::I32) {
              ok = false;
              break;
            }
            const vector<double>* at = known_of(m.in(op, 1));
            if (!at || at->size() != (size_t)trip) {
              ok = false;
              break;
            }
            vector<uint8_t> seen((size_t)trip, 0);
            vector<double> inv_perm((size_t)trip);
            bool identity = true;
            bool bij = true;
            for (int64_t k = 0; k < trip; ++k) {
              const double raw = (*at)[(size_t)k];
              if (!std::isfinite(raw) || std::floor(raw) != raw || raw < 0.0 ||
                  raw >= (double)trip) {
                bij = false;
                break;
              }
              const int64_t dst = (int64_t)raw;
              if (seen[(size_t)dst]) {
                bij = false;
                break;
              }
              seen[(size_t)dst] = 1;
              inv_perm[(size_t)dst] = (double)k;
              if (dst != k) identity = false;
            }
            if (!bij) {
              ok = false;
              break;
            }
            if (identity) {
              slot_value[(size_t)slot] = vv;
              break;
            }
            ValueId src = vv;
            const uint8_t sflags = (uint8_t)(m.type(src).flags & kStaticVar);
            const Type vt = Type::vec((int32_t)trip, slot_t.elem);
            if (m.type(src).rank != 1) {
              Type flat_t = vt;
              flat_t.flags = sflags;
              const ValueId flat =
                  lp_emit_val_op(m, emitted, OpKind::Reshape, 0, {src}, flat_t);
              src = flat;
            }
            const ValueId ic =
                lp_emit_const(m, emitted, Type::vec((int32_t)trip, Elem::I32),
                              inv_perm.data());
            Type gt = vt;
            gt.flags = sflags;
            const ValueId g =
                lp_emit_val_op(m, emitted, OpKind::Gather, 0, {src, ic}, gt);
            if (same_shape(gt, slot_t)) {
              slot_value[(size_t)slot] = g;
            } else {
              Type out_t = slot_t;
              out_t.flags = sflags;
              const ValueId w =
                  lp_emit_val_op(m, emitted, OpKind::Reshape, 0, {g}, out_t);
              slot_value[(size_t)slot] = w;
            }
            break;
          }
          case OpKind::TargetAdd: {
            const vector<std::pair<ValueId, double>>* rt = nullptr;
            for (const auto& kv : repeated) {
              if (kv.first == m.in(op, 0).v) {
                rt = &kv.second;
                break;
              }
            }
            if (rt) {
              for (const auto& [t, count] : *rt) {
                ValueId term = t;
                if (count != 1.0) {
                  const ValueId kc =
                      lp_emit_const(m, emitted, Type::scalar(), &count);
                  term = lp_add_value(m, m.type(t));
                  emitted.push_back(lp_add_op(m, OpKind::Binary,
                                              (uint16_t)BinaryOp::Mul, {t, kc},
                                              {term}));
                }
                emitted.push_back(lp_add_op(m, OpKind::TargetAdd, 0, {term}, {},
                                            0, 0, op.flags));
              }
              break;
            }
            const ValueId vv = vec.get(m.in(op, 0).v);
            if (!vv.valid()) {
              ok = false;
              break;
            }
            // A density term that only this TargetAdd reads
            // becomes the density's vector call, which adds the trips' terms
            // in its own order, as pass_reroll_densities' call does for the
            // trips of an unrolled loop.
            const Density* dt = nullptr;
            for (const auto& dd : densities) {
              if (dd.key == vv.v) {
                dt = &dd;
                break;
              }
            }
            if (dt && I.n_uses(dt->out) == 1) {
              const Density& d = *dt;
              const Op dop = m.op(emitted[d.at]);
              const KernelSite elem_site = m.sites[dop.aux];
              const KernelSite orig_site = m.sites[d.site];
              KernelSite s;
              if (rebind(elem_site, elem_site.opcode, d.variant, d.lens, 1,
                         &s)) {
                s.unit_seed = orig_site.unit_seed;
                lp_push_site(m, std::move(s));
                const ValueId lp = lp_add_value(m, m.type(d.out));
                vector<ValueId> ins;
                for (int k = 0; k < dop.n_in; ++k) ins.push_back(m.in(dop, k));
                emitted[d.at] = lp_add_op_vi(
                    m, OpKind::CallKernel, dop.sub, ins, {lp},
                    (uint32_t)m.sites.size() - 1, dop.law, dop.flags);
                emitted.push_back(lp_add_op(m, OpKind::TargetAdd, 0, {lp}, {},
                                            0, 0, op.flags));
                break;
              }
            }
            emitted.push_back(
                lp_add_op(m, OpKind::TargetAdd, 0, {vv}, {}, 0, 0, op.flags));
            break;
          }
          case OpKind::Arg:
          case OpKind::ScatterAdd:
          case OpKind::Broadcast:
          case OpKind::Reshape:
          case OpKind::Concat:
          case OpKind::For:
          case OpKind::While:
          case OpKind::If:
          case OpKind::Reject:
          case OpKind::FatalError:
          case OpKind::Print:
          case OpKind::Rng:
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
          case OpKind::Copy:
          case OpKind::DotRun:
          case OpKind::CustomVjp:
          case OpKind::Count_:
            ok = false;
            break;
        }
      }
      if (ok && !interleaves.empty())
        ok = emit_interleaved_chains(
            m, I, trip, interleaves, emitted, slot_value, uniform, re,
            interleave_throwing, outside, known_of, operand);
      // The vectorized body runs each op that may throw over every trip
      // before the next such op, where the loop ran them trip by trip. It
      // raises the loop's first error when every such op but the last in
      // body order throws on every trip or on none: the first of those that
      // throws then fails on the first trip in both, before any later op;
      // when none does, only the last op can fail, at the same first trip.
      // Interleaved chains run after the body's other ops: one op in all.
      if (interleave_throwing)
        ok = ok && throwers.size() + (size_t)interleave_throwing <= 1;
      for (size_t k = 0; ok && k + 1 < throwers.size(); ++k) ok = throwers[k];
      if (!ok) return false;
      // Every carried value is one container written whole; each carried
      // argument is read only by its Insert (and any in-place lane reads).
      for (int k = 0; ok && k < loop.n_out; ++k) {
        const ValueId a = body_args[(size_t)k + 1];
        int64_t width = 1;
        for (const Interleave& il : interleaves)
          if (il.slot == k) width = il.c;
        ok = slot_value[(size_t)k].valid() &&
             I.n_uses(a) == 1 + carried_reads[(size_t)k] &&
             len(m, a) == width * trip;
      }
      return ok;
    };
    // Skip strip-mining when the loop body is only a single TargetAdd of a
    // vectorized stdlib density CallKernel: pass_inline_stdlib_densities will
    // immediately lower it to a single kForBlock loop with O(1) stack chunks,
    // avoiding 4096-lane Gather temporaries so fuse_elementwise_into_loops can
    // fuse upstream elementwise producers straight into the density loop.
    const bool is_single_stdlib_density = is_single_stdlib_density_loop(
        m, body_ops, body_target_adds, loop.n_out);
    // Strip-mine large TargetAdd-only vectorized loops into tiles of
    // kStripMineTile lanes inside an outer For loop (plus static tails if
    // trip is not a multiple of kStripMineTile), keeping temporaries and
    // adjoints tile-sized so they fit in L2 cache and bound peak RSS.
    constexpr int64_t kStripMineTile = kLoopCost.strip_mine_tile;
    static_assert(kStripMineTile >= 2 * kFoldMinTerms);
    static_assert(kStripMineTile / 2 >= 2 * kFoldMinTerms);
    bool done = false;
    if (!is_single_stdlib_density && loop.n_out == 0 &&
        trip >= 2 * kStripMineTile) {
      // On large single-TargetAdd loops where 4096-lane tiles leave fewer
      // than 16 full tiles (e.g. ldaK5 at N=32877 -> 7 tiles), halve the
      // tile size to 2048 so OP_PAR_FOR gets >= 15 chunks and halves the
      // serial tail while preserving power-of-2 alignment.
      const bool halve_for_parfor = body_target_adds <= 1 &&
                                    trip >= 4 * kStripMineTile &&
                                    trip / kStripMineTile < 16;
      const int64_t tile_n =
          halve_for_parfor ? kStripMineTile / 2 : kStripMineTile;
      int64_t q = trip / tile_n;
      const int64_t r = trip % tile_n;
      // The static tails after the q full tiles, as (length, first trip).
      // The loop's TargetAdds fold compensated (mark_target_folds), and so
      // does each tile's of at least kFoldMinTerms terms. A remainder of
      // fewer would fold uncompensated, so it joins the last full tile, and
      // the two split as tile_n + r - kFoldMinTerms and kFoldMinTerms terms.
      // That split is only for a loop with one TargetAdd. A tile adds all
      // the terms of its first TargetAdd before any of the second, so a
      // split that moves trips into another tile changes which terms come
      // first. With a = -1e308 and b = 1e308 on trips 8191 and 8192, the
      // loop gives 0, but a tail that holds both trips adds both a terms
      // first and gives -inf. A loop with more TargetAdds keeps the tiles
      // that it had before the split: tiles of tile_n trips and a tail of
      // r, where a tail of one trip joins the last full tile.
      vector<std::pair<int64_t, int64_t>> tails;
      if (body_target_adds > 1) {
        if (r == 1) {
          --q;
          tails.push_back({tile_n + 1, q * tile_n});
        } else if (r > 0) {
          tails.push_back({r, q * tile_n});
        }
      } else if (r > 0 && r < kFoldMinTerms) {
        --q;
        const int64_t head = tile_n + r - kFoldMinTerms;
        tails.push_back({head, q * tile_n});
        tails.push_back({kFoldMinTerms, q * tile_n + head});
      } else if (r > 0) {
        tails.push_back({r, q * tile_n});
      }
      vector<OpId> pre_ops, loop_ops, tail_ops;
      vector<ValueId> dummy_slots;
      vector<Interleave> dummy_il;
      DenseUniformMap shared_uniform;
      const auto emit_tails = [&] {
        for (const auto& [n, off] : tails)
          if (!emit_range(n, off, 0, ValueId{}, tail_ops, pre_ops, dummy_slots,
                          dummy_il, shared_uniform))
            return false;
        return true;
      };
      bool sm_ok = false;
      if (q == 1) {
        // Avoid emitting a trivial 1-trip For(0..0) loop (whose dynamic
        // Gather(kGatherRun, all_idx, 0) slice would otherwise be orphaned at
        // top level after trivial loop unrolling). Emit the tile and the
        // tails as direct static ranges instead.
        sm_ok = emit_range(tile_n, 0, 0, ValueId{}, pre_ops, pre_ops,
                           dummy_slots, dummy_il, shared_uniform) &&
                emit_tails();
        if (sm_ok) {
          pre_ops.insert(pre_ops.end(), tail_ops.begin(), tail_ops.end());
          set_replace(li.v, std::move(pre_ops));
          ++n_loops;
          done = true;
        } else {
          keep_loop();
        }
      } else {
        const ValueId tile_iv = lp_add_value(m, Type::scalar(Elem::I32));
        const double step_d = (double)tile_n;
        const ValueId c_step =
            lp_emit_const(m, pre_ops, Type::scalar(Elem::I32), &step_d);
        const ValueId tile_base = lp_emit_val_op(
            m, loop_ops, OpKind::Binary, (uint16_t)BinaryOp::IMul,
            {tile_iv, c_step}, Type::scalar(Elem::I32));
        sm_ok = emit_range(tile_n, 0, q * tile_n, tile_base, loop_ops, pre_ops,
                           dummy_slots, dummy_il, shared_uniform) &&
                emit_tails();
        if (sm_ok) {
          loop_ops.push_back(lp_add_op(m, OpKind::Yield, 0, {}, {}));
          const RegionId body_r{(uint32_t)m.regions.size()};
          m.regions.emplace_back();
          m.region(body_r).args = {tile_iv};
          m.region(body_r).ops = std::move(loop_ops);
          const double q_lo = 0.0, q_hi = (double)(q - 1);
          const auto c_lo = lp_new_const(m, Type::scalar(Elem::I32), &q_lo);
          const auto c_hi = lp_new_const(m, Type::scalar(Elem::I32), &q_hi);
          pre_ops.push_back(c_lo.first);
          pre_ops.push_back(c_hi.first);
          const OpId fl =
              lp_add_op(m, OpKind::For, 0, {c_lo.second, c_hi.second}, {});
          m.set_op_region(fl, body_r, 1);
          pre_ops.push_back(fl);
          pre_ops.insert(pre_ops.end(), tail_ops.begin(), tail_ops.end());
          set_replace(li.v, std::move(pre_ops));
          ++n_loops;
          done = true;
        } else {
          keep_loop();
        }
      }
    }
    if (!done) {
      vector<OpId> emitted;
      vector<ValueId> slot_value((size_t)loop.n_out);
      vector<Interleave> interleaves;
      DenseUniformMap uniform;
      if (!emit_range(trip, 0, 0, ValueId{}, emitted, emitted, slot_value,
                      interleaves, uniform)) {
        keep_loop();
        continue;
      }
      for (int k = 0; k < loop.n_out; ++k) {
        const ValueId out = m.out(loop, k);
        const ValueId v = slot_value[(size_t)k];
        if (same_shape(m.type(v), m.type(out))) {
          rm.set(out, v);
        } else {
          emitted.push_back(lp_add_op(m, OpKind::Reshape, 0, {v}, {out}));
        }
      }
      set_replace(li.v, std::move(emitted));
      ++n_loops;
    }
  }
  if (!n_loops) return 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    for (OpId oi : m.region(r).ops) {
      if (oi.v >= has_replace.size() || !has_replace[oi.v])
        ops.push_back(oi);
      else
        ops.insert(ops.end(), replace[oi.v].begin(), replace[oi.v].end());
    }
    m.region(r).ops = std::move(ops);
  }
  apply_remap(m, fn_idx, rm);
  dead_code(m, fn_idx);
  if (stats) stats->loops_vectorized += n_loops;
  return n_loops;
}
}  // namespace pass_detail
namespace {
std::set<uint32_t> inner_unroll_owners(const Module& m, uint32_t fn_idx);
int unroll_inner_loops(Module& m, uint32_t fn_idx,
                       const std::set<uint32_t>& owners, PassStats* stats);

// A chain a_k = a_{k-1} + t_k (k = 1..n) in one region,
// where each t_k is a scalar call of one density kernel that only its add
// reads, each a_k (k < n) is read only by the next add, and n is more than
// kPlainSumMax, becomes a_n = a_0 + t, with t the density's vector call
// over the n lanes. It is pass_reroll_densities' rule for the TargetAdds
// of an unrolled loop, applied to a sum that an unrolled loop accumulates
// in a local or an element (lp[s] = lp[s] + poisson_lpmf(D[t] | ...), once
// store forwarding has left the adds). The vector call adds the terms in
// its own order, as the rerolled TargetAdds do. Each argument is the value
// that every lane reads, a constant vector, or the concatenation of the
// lanes' values, whose pullback hands each lane its adjoint. The calls
// move to the last add, so no op between the first call and the last add
// may throw or have an effect: the vector call then fails exactly when
// some lane would have. Returns the number of chains rewritten.
int reroll_add_chains(Module& m, uint32_t fn_idx) {
  constexpr size_t kMaxLanes = 0xFFFF;  // Op::n_in of the Concat
  const FnInfo I = analyze(m, fn_idx);
  // The density call whose result is the scalar `t`, read only by one add.
  auto term = [&](ValueId t) -> OpId {
    const OpId d = I.def(t);
    if (!d.valid() || I.n_uses(t) != 1 || I.users[t.v].size() != 1)
      return OpId{};
    const Op c = m.op(d);
    if (c.kind != OpKind::CallKernel ||
        (KernelCall)c.sub != KernelCall::Forward || c.n_out != 1 ||
        (c.flags & kEffect) || len(m, t) != 1 || !f64(m, t))
      return OpId{};
    const KernelSite& s = m.sites[c.aux];
    if (!has_op_trait(s.opcode, op_trait::kMergeableAnyDensity) ||
        is_grouped_int_density(s.opcode) || s.udata || s.stateful ||
        DensityMode::of(s.variant).elementwise)
      return OpId{};
    const bool outcomes =
        has_op_trait(s.opcode, op_trait::kMergeableIdataDensity);
    const size_t header = (size_t)outcome_idata_header(s.opcode);
    if (s.idata.size() != (outcomes ? 1 + header : 0)) return OpId{};
    // One term per lane: a scalar argument, except the cutpoints of an
    // ordered density, which every lane of a chain must share.
    for (int k = 0; k < c.n_in; ++k)
      if (len(m, m.in(c, k)) != 1 && (header == 0 || k == 0)) return OpId{};
    return d;
  };
  auto same_call = [&](OpId a, OpId b) {
    const Op x = m.op(a), y = m.op(b);
    const KernelSite &p = m.sites[x.aux], &q = m.sites[y.aux];
    if (p.opcode != q.opcode || p.variant != q.variant || x.n_in != y.n_in ||
        p.adjoint_mask != q.adjoint_mask || p.idata.size() != q.idata.size())
      return false;
    for (size_t k = 1; k < p.idata.size(); ++k)
      if (p.idata[k] != q.idata[k]) return false;
    for (int k = 0; k < x.n_in; ++k)
      if (len(m, m.in(x, k)) != 1 && m.in(x, k) != m.in(y, k)) return false;
    return true;
  };
  struct Chain {
    RegionId region{};
    ValueId head;
    vector<OpId> adds, calls;
  };
  vector<Chain> chains;
  vector<size_t> tail(m.types.size(), ~size_t{0});
  vector<uint32_t> tail_keys;
  for (RegionId r : I.regions) {
    for (uint32_t tk : tail_keys) tail[tk] = ~size_t{0};
    tail_keys.clear();
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::Add ||
          op.n_in != 2 || op.n_out != 1 || op_is_pinned(op))
        continue;
      const ValueId y = m.out(op, 0), x = m.in(op, 0);
      const OpId call = term(m.in(op, 1));
      if (!call.valid() || I.op_region[call.v] != r || len(m, y) != 1 ||
          len(m, x) != 1 || !f64(m, x) || !f64(m, y))
        continue;
      const size_t t_idx = x.v < tail.size() ? tail[x.v] : ~size_t{0};
      size_t ch;
      if (t_idx != ~size_t{0} && I.n_uses(x) == 1 &&
          same_call(chains[t_idx].calls[0], call) &&
          chains[t_idx].calls.size() < kMaxLanes) {
        ch = t_idx;
        tail[x.v] = ~size_t{0};
      } else {
        ch = chains.size();
        chains.push_back(Chain{r, x, {}, {}});
      }
      chains[ch].adds.push_back(oi);
      chains[ch].calls.push_back(call);
      if (tail[y.v] == ~size_t{0}) tail_keys.push_back(y.v);
      tail[y.v] = ch;
    }
  }
  vector<vector<OpId>> before(m.num_ops());  // a_n -> new ops
  vector<uint8_t> drop(m.num_ops(), 0);
  int n_chains = 0;
  for (const Chain& c : chains) {
    const size_t n = c.calls.size();
    if ((int64_t)n <= kPlainSumMax) continue;
    // Nothing between the first call and the last add may throw or have
    // an effect, except the chain's own calls.
    DenseBitSet own;
    for (OpId call : c.calls) own.insert(call.v);
    for (OpId add : c.adds) own.insert(add.v);
    const vector<OpId>& ops = m.region(c.region).ops;
    uint32_t from = I.op_pos[c.adds.back().v];
    for (OpId call : c.calls) from = std::min(from, I.op_pos[call.v]);
    bool quiet = true;
    for (uint32_t p = from; quiet && p < I.op_pos[c.adds.back().v]; ++p) {
      if (own.count(ops[p].v)) continue;
      const Op x = m.op(ops[p]);
      quiet = !op_is_pinned(x) && x.kind != OpKind::CheckIndex &&
              x.kind != OpKind::Rng && !stateful_kernel(m, x) &&
              (!is_control(x.kind) ||
               (x.kind == OpKind::If && pure_subtree(m, x, false)));
    }
    if (!quiet) continue;
    const Op first = m.op(c.calls[0]);
    const KernelSite site0 = m.sites[first.aux];
    // The vector call has n terms when its outcomes are in idata or some
    // argument varies across the lanes; such an argument must be an f64,
    // which the Concat or the constant vector holds.
    bool lanes = has_op_trait(site0.opcode, op_trait::kMergeableIdataDensity),
         fits = true;
    for (int k = 0; k < first.n_in; ++k)
      for (size_t l = 1; l < n; ++l)
        if (m.in(m.op(c.calls[l]), k) != m.in(first, k)) {
          lanes = true;
          for (OpId call : c.calls) fits = fits && f64(m, m.in(m.op(call), k));
          break;
        }
    if (!lanes || !fits) continue;
    vector<OpId> emitted;
    vector<ValueId> ins;
    vector<int64_t> lens;
    uint8_t flags = 0;
    // Build a vector (or shared scalar) for a column of `n` scalar lane values,
    // recursively vectorizing pure elementwise ops (Cmp, Select, Unary, Binary,
    // Ternary, Cast) instead of emitting a raw Concat of scalar ops.
    auto vectorize_col = [&](auto&& self, const vector<ValueId>& col,
                             int depth) -> ValueId {
      bool equal = true, consts = true;
      vector<double> xs(n);
      for (size_t l = 0; l < n; ++l) {
        equal = equal && col[l] == col[0];
        consts = consts && const_scalar(m, I, col[l], &xs[l]);
      }
      if (equal) return col[0];
      const Elem elem = m.type(col[0]).elem;
      if (consts) {
        const ValueId cv =
            lp_emit_const(m, emitted, Type::vec((int32_t)n, elem), xs.data());
        return cv;
      }
      if (depth < 16) {
        const OpId d0 = I.def(col[0]);
        if (d0.valid()) {
          const Op op0 = m.op(d0);
          const bool vec_kind =
              op0.kind == OpKind::Select || op0.kind == OpKind::Cmp ||
              op0.kind == OpKind::Unary || op0.kind == OpKind::Binary ||
              op0.kind == OpKind::Ternary || op0.kind == OpKind::Cast;
          const bool safe_sub =
              !(op0.kind == OpKind::Binary &&
                ((BinaryOp)op0.sub == BinaryOp::IDiv ||
                 (BinaryOp)op0.sub == BinaryOp::IMod ||
                 (BinaryOp)op0.sub == BinaryOp::TripCount)) &&
              !(op0.kind == OpKind::Cast && (CastOp)op0.sub == CastOp::ToI32);
          bool same_op = vec_kind && safe_sub && op0.n_out == 1 &&
                         op0.n_regions == 0 && !op_is_pinned(op0) &&
                         len(m, col[0]) == 1;
          for (size_t l = 1; same_op && l < n; ++l) {
            const OpId dl = I.def(col[l]);
            if (!dl.valid()) {
              same_op = false;
              break;
            }
            const Op opl = m.op(dl);
            same_op = opl.kind == op0.kind && opl.sub == op0.sub &&
                      opl.aux == op0.aux && opl.law == op0.law &&
                      opl.flags == op0.flags && opl.n_in == op0.n_in &&
                      opl.n_out == 1 && m.type(col[l]).elem == elem &&
                      len(m, col[l]) == 1;
          }
          if (same_op) {
            const size_t mark = emitted.size();
            vector<ValueId> sub_ins;
            sub_ins.reserve((size_t)op0.n_in);
            bool ok_sub = true, any_vec = false;
            for (int j = 0; ok_sub && j < op0.n_in; ++j) {
              vector<ValueId> sub_col(n);
              for (size_t l = 0; l < n; ++l)
                sub_col[l] = m.in(m.op(I.def(col[l])), j);
              const ValueId sv = self(self, sub_col, depth + 1);
              if (!sv.valid()) {
                ok_sub = false;
                break;
              }
              any_vec = any_vec || len(m, sv) != 1;
              sub_ins.push_back(sv);
            }
            if (ok_sub && any_vec) {
              const bool bcast_ok = op0.kind == OpKind::Binary ||
                                    op0.kind == OpKind::Cmp ||
                                    op0.kind == OpKind::Select;
              uint8_t sv_flags = 0;
              for (ValueId& v : sub_ins) {
                if (!bcast_ok && len(m, v) == 1) {
                  Type bt = Type::vec((int32_t)n, m.type(v).elem);
                  bt.flags = (uint8_t)(m.type(v).flags & kStaticVar);
                  const ValueId bv =
                      lp_emit_val_op(m, emitted, OpKind::Broadcast, 0, {v}, bt);
                  v = bv;
                }
                sv_flags |= (uint8_t)(m.type(v).flags & kStaticVar);
              }
              Type rt = Type::vec((int32_t)n, elem);
              rt.flags = sv_flags;
              const ValueId rv =
                  lp_emit_val_op_vi(m, emitted, op0.kind, op0.sub, sub_ins, rt,
                                    op0.aux, op0.law, op0.flags);
              return rv;
            }
            if (ok_sub && !any_vec) return col[0];
            emitted.resize(mark);
          }
        }
      }
      if (elem != Elem::F64) return ValueId{};
      uint8_t sv = 0;
      for (ValueId x : col) sv |= (uint8_t)(m.type(x).flags & kStaticVar);
      Type t = Type::vec((int32_t)n);
      t.flags = sv;
      const ValueId v =
          lp_emit_val_op_vi(m, emitted, OpKind::Concat, 0, col, t);
      return v;
    };
    for (int k = 0; k < first.n_in; ++k) {
      vector<ValueId> col(n);
      for (size_t l = 0; l < n; ++l) col[l] = m.in(m.op(c.calls[l]), k);
      const ValueId v = vectorize_col(vectorize_col, col, 0);
      ins.push_back(v);
      lens.push_back(len(m, v));
      flags |= (uint8_t)(m.type(v).flags & kStaticVar);
    }
    vector<int32_t> idata;
    if (has_op_trait(site0.opcode, op_trait::kMergeableIdataDensity)) {
      for (OpId call : c.calls)
        idata.push_back(m.sites[m.op(call).aux].idata[0]);
      idata.insert(idata.end(), site0.idata.begin() + 1, site0.idata.end());
    }
    KernelSite s;
    if (!bind_kernel_site(site0.opcode, site0.variant, lens, 1,
                          std::move(idata), nullptr, &s))
      continue;
    s.adjoint_mask = site0.adjoint_mask;
    const bool throws = s.may_throw;
    lp_push_site(m, std::move(s));
    Type lt = Type::scalar();
    lt.flags = flags;
    const ValueId lp = lp_emit_val_op_vi(
        m, emitted, OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins, lt,
        (uint32_t)m.sites.size() - 1, 0, throws ? kMayThrow : 0);
    const OpId last = c.adds.back();
    const Op last_op = m.op(last);
    m.operands[last_op.first_in] = c.head;
    m.operands[last_op.first_in + 1] = lp;
    for (OpId call : c.calls) drop[call.v] = 1;
    for (size_t k = 0; k + 1 < n; ++k) drop[c.adds[k].v] = 1;
    if (last.v >= before.size()) before.resize(last.v + 1);
    before[last.v] = std::move(emitted);
    ++n_chains;
  }
  if (!n_chains) return 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> out;
    for (OpId oi : m.region(r).ops) {
      if (oi.v < drop.size() && drop[oi.v]) continue;
      if (oi.v < before.size() && !before[oi.v].empty())
        out.insert(out.end(), before[oi.v].begin(), before[oi.v].end());
      out.push_back(oi);
    }
    m.region(r).ops = std::move(out);
  }
  return n_chains;
}

// Both rewrites of pass_vectorize_for_interp, after reroll_add_chains:
// the loops first, so that the whole-container ops they make can take
// their vector kernels. A short inner loop is unrolled first, so that its
// outer loop can vectorize. The
// unrolling is tried on a copy of the module and kept only for the outer
// loops that then vectorize: an unrolled loop that stays a loop runs its
// copies one by one, which is slower than the loop it replaced.
// A Binary op of a scalar and a constant vector c of n
// elements, of which only d <= n / kDistinctDataShare differ, computes
// each distinct element once: the op on the scalar and the d distinct
// elements, then a Gather of its results back to c's order. Equal elements
// (equal bits) give equal results, so the values are the same. The
// adjoints that the scalar receives are the same products, but the Gather
// first adds those of equal elements, which reorders the scalar's sum. An
// op that can throw throws for the same elements. A loop that the
// vectorizer turned into such an op, for instance pow(p, k[i]) for small
// integer data k, costs n calls of pow before and d after. Only ops that
// call a libm function take this: an addition or a product of n elements
// costs less than the Gather.
constexpr int64_t kDistinctDataShare = 4;
constexpr int64_t kDistinctDataMinLen = 16;

bool costly_binary(BinaryOp op) {
  switch (op) {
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

int distinct_data_operands(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx);
  int done = 0;
  auto walk = [&](auto&& self, RegionId r) -> void {
    vector<OpId> ops;
    ops.reserve(m.region(r).ops.size());
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      ops.push_back(oi);
      if (op.kind != OpKind::Binary || op.n_in != 2 || op.n_out != 1 ||
          !costly_binary((BinaryOp)op.sub))
        continue;
      const ValueId y = m.out(op, 0);
      const Type yt = m.type(y);
      if (yt.elem != Elem::F64 || yt.rank != 1) continue;
      const int64_t n = len(m, y);
      if (n < kDistinctDataMinLen) continue;
      int c_at = -1;
      for (int k = 0; k < 2; ++k) {
        const ValueId v = m.in(op, k);
        const OpId d = I.def(v);
        if (len(m, v) == n && d.valid() && m.op(d).kind == OpKind::Const &&
            m.type(v).elem == Elem::F64)
          c_at = k;
      }
      if (c_at < 0 || len(m, m.in(op, 1 - c_at)) != 1) continue;
      const ValueId c = m.in(op, c_at);
      const double* cv = &m.pool[m.op(I.def(c)).aux];
      vector<std::pair<uint64_t, int64_t>> tagged((size_t)n);
      for (int64_t e = 0; e < n; ++e) {
        uint64_t bits;
        std::memcpy(&bits, &cv[e], sizeof bits);
        tagged[(size_t)e] = {bits, e};
      }
      std::sort(tagged.begin(), tagged.end());
      vector<int64_t> first_pos;
      vector<int32_t> slot_of((size_t)n);
      for (size_t i = 0; i < (size_t)n; ++i) {
        if (i == 0 || tagged[i].first != tagged[i - 1].first)
          first_pos.push_back(tagged[i].second);
        slot_of[(size_t)tagged[i].second] = (int32_t)(first_pos.size() - 1);
      }
      const int64_t d = (int64_t)first_pos.size();
      if (d * kDistinctDataShare > n) continue;
      // Remap slot IDs to first-seen order so IR matches original behavior.
      vector<int64_t> sorted_first = first_pos;
      std::sort(sorted_first.begin(), sorted_first.end());
      vector<int32_t> remap_slot((size_t)d);
      for (int64_t s = 0; s < d; ++s) {
        const auto it = std::lower_bound(
            sorted_first.begin(), sorted_first.end(), first_pos[(size_t)s]);
        remap_slot[(size_t)s] = (int32_t)(it - sorted_first.begin());
      }
      vector<double> uniq((size_t)d);
      for (int64_t u_idx = 0; u_idx < d; ++u_idx)
        uniq[(size_t)u_idx] = cv[sorted_first[(size_t)u_idx]];
      vector<double> idx((size_t)n);
      for (int64_t e = 0; e < n; ++e)
        idx[(size_t)e] = remap_slot[(size_t)slot_of[(size_t)e]];
      Type ut = Type::vec((int32_t)d);
      ut.flags = m.type(c).flags;
      const ValueId u = lp_add_value(m, ut);
      const OpId uc = lp_const_op_for(m, u, uniq.data());
      Type st = Type::vec((int32_t)d);
      st.flags = yt.flags;
      const ValueId s = lp_add_value(m, st);
      vector<ValueId> ins{m.in(op, 0), m.in(op, 1)};
      ins[(size_t)c_at] = u;
      const OpId small = lp_add_op_vi(m, OpKind::Binary, op.sub, ins, {s},
                                      op.aux, op.law, op.flags);
      const auto ic =
          lp_new_const(m, Type::vec((int32_t)n, Elem::I32), idx.data());
      // The op itself becomes the Gather, so that its output keeps its id.
      Op g = op;
      g.kind = OpKind::Gather;
      g.sub = 0;
      g.law = 0;
      g.flags = 0;
      g.aux = 0;
      m.replace_op(oi, g);
      set_ins(m, oi, {s, ic.second});
      ops.insert(ops.end() - 1, {uc, small, ic.first});
      ++done;
    }
    m.region(r).ops = std::move(ops);
  };
  walk(walk, m.functions[fn_idx].body);
  return done;
}
void clone_region(Module& m, RegionId src, RegionId dst, DenseValueMap& vmap);

// Fixed-width tile size for strip-mining eligible runtime-trip For loops.
// Must be a power of 2 >= kUnaryKernelMinLen and >= kPairwiseBlock.
constexpr int64_t kRuntimeStripTile = 64;
static_assert((kRuntimeStripTile & (kRuntimeStripTile - 1)) == 0 &&
              kRuntimeStripTile >= 8);

// Strip-mine eligible dependency-free runtime-trip For(k = lo..hi) loops into
// a fixed-width B-lane vectorized tile loop plus scalar epilogue, guarded by
// overflow-free int32 and container bounds checks. Static-bound For loops are
// left completely untouched.
int stripmine_runtime_loops(Module& m, uint32_t fn_idx, PassStats* stats,
                            bool block_loops) {
  (void)block_loops;
  const bool kernels = m.functions[fn_idx].role != FunctionRole::Callback;
  const bool allow_target_add =
      m.functions[fn_idx].role == FunctionRole::LogProb;
  const FnInfo I = analyze(m, fn_idx);
  const int64_t B = kRuntimeStripTile;
  vector<vector<OpId>> replace(m.num_ops());
  vector<uint8_t> has_replace(m.num_ops(), 0);
  auto set_replace = [&](uint32_t oi, vector<OpId> seq) {
    if (oi >= replace.size()) {
      replace.resize(oi + 1);
      has_replace.resize(oi + 1, 0);
    }
    replace[oi] = std::move(seq);
    has_replace[oi] = 1;
  };
  Remap rm;
  int n_loops = 0;

  for (OpId li : I.ops) {
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For || loop.n_regions != 1 ||
        loop.n_in != 2 + loop.n_out ||
        (loop.law & (kForReverse | kForBlock | kForChunkReduce)))
      continue;
    // Never touch static-bound loops (handled by vectorize_loops).
    int64_t static_lo = 0, static_hi = 0;
    if (for_bounds(m, I, loop, &static_lo, &static_hi)) continue;
    const ValueId lo = m.in(loop, 0), hi = m.in(loop, 1);
    if (m.type(lo).elem != Elem::I32 || m.type(hi).elem != Elem::I32 ||
        len(m, lo) != 1 || len(m, hi) != 1)
      continue;

    const RegionId body_r = loop.region_id(0);
    const vector<OpId> body_ops = m.region(loop, 0).ops;
    const vector<ValueId> body_args = m.region(loop, 0).args;
    const std::optional<Op> y0 = yield_of(m, m.region(loop, 0));
    if (!y0 || body_args.size() != (size_t)loop.n_out + 1 ||
        y0->n_in != loop.n_out || body_ops.size() < 2)
      continue;
    const OpId yield_op = body_ops.back();
    const ValueId iv = body_args[0];

    // Skip loops containing nested control flow or side effects; require no
    // value defined inside the loop to escape outside it.
    bool escapes = false;
    bool has_target_add = false;
    for (OpId oi : body_ops) {
      if (oi == yield_op) continue;
      const Op op = m.op(oi);
      if (op.n_regions > 0 || op.kind == OpKind::Print ||
          op.kind == OpKind::Rng || op.kind == OpKind::FatalError ||
          op.kind == OpKind::Reject || op.kind == OpKind::CheckIndex ||
          op.kind == OpKind::Insert || op.kind == OpKind::ScatterAdd ||
          op.kind == OpKind::Gather || op.kind == OpKind::Copy ||
          op.kind == OpKind::DotRun || op.kind == OpKind::CustomVjp ||
          (op.kind == OpKind::CallKernel && stateful_kernel(m, op))) {
        escapes = true;
        break;
      }
      if (op.kind == OpKind::TargetAdd) has_target_add = true;
      for (int j = 0; !escapes && j < op.n_out; ++j)
        for (const auto& u : I.users[m.out(op, j).v])
          if (I.op_region[u.first.v] != body_r) escapes = true;
      if (escapes) break;
    }
    for (const auto& u : I.users[iv.v])
      if (I.op_region[u.first.v] != body_r) escapes = true;
    if (escapes) continue;
    if (loop.n_out == 0 && (!allow_target_add || !has_target_add)) continue;

    auto outside = [&](ValueId v) {
      const OpId d = I.def(v);
      return !d.valid() || !I.within(I.op_region[d.v], body_r);
    };

    // Classify carried slots as scalar F64 associative Sum reductions.
    // Product reductions are declined: computing tile products independently
    // of the incoming accumulator can overflow even when the sequential
    // product stays finite.
    struct RedSlot {
      OpId op_id;
      ValueId lane;
      uint8_t law;
    };
    vector<RedSlot> reds((size_t)loop.n_out);
    DenseBitSet red_ops;
    DenseBitSet acc_vals;
    bool reds_ok = true;
    for (int k = 0; k < loop.n_out && reds_ok; ++k) {
      const ValueId acc = body_args[(size_t)k + 1];
      const ValueId init_v = m.in(loop, k + 2);
      const ValueId y_in = m.in(*y0, k);
      if (!f64(m, acc) || len(m, acc) != 1 || !f64(m, init_v) ||
          len(m, init_v) != 1) {
        reds_ok = false;
        break;
      }
      const OpId rop_id = I.def(y_in);
      if (!rop_id.valid() || I.op_region[rop_id.v] != body_r) {
        reds_ok = false;
        break;
      }
      const Op rop = m.op(rop_id);
      if (rop.kind != OpKind::Binary || rop.n_in != 2 || rop.n_out != 1) {
        reds_ok = false;
        break;
      }
      const BinaryOp bo = (BinaryOp)rop.sub;
      if (bo != BinaryOp::Add) {
        reds_ok = false;
        break;
      }
      const ValueId lhs = m.in(rop, 0), rhs = m.in(rop, 1);
      ValueId lane;
      if (lhs == acc && rhs != acc)
        lane = rhs;
      else if (rhs == acc && lhs != acc)
        lane = lhs;
      else {
        reds_ok = false;
        break;
      }
      if (I.users[acc.v].size() != 1 || I.users[acc.v][0].first != rop_id) {
        reds_ok = false;
        break;
      }
      if (outside(lane) || !f64(m, lane) || len(m, lane) != 1) {
        reds_ok = false;
        break;
      }
      reds[(size_t)k] = {rop_id, lane, rop.law};
      red_ops.insert(rop_id.v);
      acc_vals.insert(acc.v);
    }
    if (!reds_ok) continue;

    // Match stride-1 affine index expressions: iv, iv + b, b + iv, iv - c
    // where b / c are loop-invariant scalar i32 values.
    struct AffineBase {
      bool is_const = true;
      int64_t c = 0;
      ValueId v{};
    };
    auto match_affine_iv = [&](ValueId idx, AffineBase* out) -> bool {
      if (m.type(idx).elem != Elem::I32 || len(m, idx) != 1) return false;
      if (idx == iv) {
        *out = {true, 0, ValueId{}};
        return true;
      }
      const OpId d = I.def(idx);
      if (!d.valid() || I.op_region[d.v] != body_r) return false;
      const Op op = m.op(d);
      if (op.kind != OpKind::Binary || op.n_in != 2 || op.n_out != 1)
        return false;
      const BinaryOp bo = (BinaryOp)op.sub;
      const ValueId a = m.in(op, 0), b = m.in(op, 1);
      if (bo == BinaryOp::IAdd) {
        ValueId other;
        if (a == iv && outside(b))
          other = b;
        else if (b == iv && outside(a))
          other = a;
        else
          return false;
        if (m.type(other).elem != Elem::I32 || len(m, other) != 1) return false;
        if (const double* p = const_data(m, I, other)) {
          *out = {true, (int64_t)p[0], ValueId{}};
          return true;
        }
        *out = {false, 0, other};
        return true;
      }
      if (bo == BinaryOp::ISub && a == iv && outside(b)) {
        if (m.type(b).elem != Elem::I32 || len(m, b) != 1) return false;
        if (const double* p = const_data(m, I, b)) {
          const int64_t c = (int64_t)p[0];
          if (c == INT32_MIN) return false;
          *out = {true, -c, ValueId{}};
          return true;
        }
      }
      return false;
    };

    // Pass 1: validate all Extracts and collect pure affine index ops.
    DenseBitSet index_only_ops;
    struct ExtractInfo {
      ValueId container;
      AffineBase base;
      int64_t clen = 0;
      bool valid = false;
    };
    vector<ExtractInfo> extracts;
    vector<uint32_t> extract_ids;
    bool any_extract = false;
    bool body_ok = true;
    for (OpId oi : body_ops) {
      if (oi == yield_op || red_ops.count(oi.v)) continue;
      const Op op = m.op(oi);
      if (op.kind != OpKind::Extract) continue;
      if (op.n_in != 2 || op.n_out != 1) {
        body_ok = false;
        break;
      }
      const ValueId cont = m.in(op, 0), idx = m.in(op, 1), out0 = m.out(op, 0);
      const Type ct = m.type(cont);
      if (!outside(cont) || ct.elem != Elem::F64 || ct.rank != 1 ||
          ct.size() < B || ct.size() > INT32_MAX || !f64(m, out0) ||
          len(m, out0) != 1) {
        body_ok = false;
        break;
      }
      AffineBase ab;
      if (!match_affine_iv(idx, &ab)) {
        body_ok = false;
        break;
      }
      if (ab.is_const) {
        if (ab.c > ct.size() - B || ab.c <= INT32_MIN) {
          body_ok = false;
          break;
        }
        const int64_t hi_cap = (ct.size() - 1) - ab.c;
        if (hi_cap < 0 || hi_cap > INT32_MAX) {
          body_ok = false;
          break;
        }
      }
      if (oi.v >= extracts.size()) extracts.resize(oi.v + 1);
      if (!extracts[oi.v].valid) extract_ids.push_back(oi.v);
      extracts[oi.v] = {cont, ab, ct.size(), true};
      any_extract = true;
      if (idx != iv) {
        const OpId id = I.def(idx);
        if (id.valid() && I.op_region[id.v] == body_r) {
          bool all_extract = true;
          for (const auto& u : I.users[idx.v])
            if (m.op(u.first).kind != OpKind::Extract || u.second != 1)
              all_extract = false;
          if (!all_extract) {
            body_ok = false;
            break;
          }
          index_only_ops.insert(id.v);
        }
      }
    }
    if (!body_ok || !any_extract) continue;

    // Pass 2: validate all remaining body ops.
    int non_extract_throwers = 0;
    bool has_density_kernel = false;
    for (OpId oi : body_ops) {
      if (oi == yield_op || red_ops.count(oi.v) ||
          (oi.v < extracts.size() && extracts[oi.v].valid) ||
          index_only_ops.count(oi.v))
        continue;
      const Op op = m.op(oi);
      if (op.kind == OpKind::TargetAdd) {
        if (loop.n_out != 0 || op.n_in != 1) {
          body_ok = false;
          break;
        }
        continue;
      }
      if (op.kind == OpKind::CallKernel) {
        if (!kernels || op.n_out != 1 || !f64(m, m.out(op, 0)) ||
            len(m, m.out(op, 0)) != 1) {
          body_ok = false;
          break;
        }
        const KernelSite& site = m.sites[op.aux];
        const bool is_idata_dens =
            has_op_trait(site.opcode, op_trait::kMergeableIdataDensity);
        if (!has_op_trait(site.opcode, op_trait::kMergeableAnyDensity) ||
            !site.idata.empty() || is_idata_dens || site.udata != nullptr ||
            (site.variant & DensityMode::kElementwiseBit)) {
          body_ok = false;
          break;
        }
        for (int k = 0; k < op.n_in; ++k)
          if (!f64(m, m.in(op, k))) body_ok = false;
        if (op.flags & kMayThrow) ++non_extract_throwers;
        has_density_kernel = true;
        continue;
      }
      if (op.kind == OpKind::Unary || op.kind == OpKind::Binary ||
          op.kind == OpKind::Ternary || op.kind == OpKind::Cast) {
        const ValueId out0 = m.out(op, 0);
        const bool vectorizable_checked_unary =
            op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::InvLogit &&
            (op.flags & kEffect) == 0;
        if (op.n_out != 1 || !f64(m, out0) || len(m, out0) != 1 ||
            (op_is_pinned(op) && !vectorizable_checked_unary) ||
            (op.kind == OpKind::Binary &&
             ((BinaryOp)op.sub == BinaryOp::TripCount ||
              (BinaryOp)op.sub == BinaryOp::IDiv ||
              (BinaryOp)op.sub == BinaryOp::IMod)) ||
            (op.kind == OpKind::Cast && (CastOp)op.sub == CastOp::ToI32)) {
          body_ok = false;
          break;
        }
        if (op.flags & kMayThrow) ++non_extract_throwers;
        continue;
      }
      body_ok = false;
      break;
    }
    // Empirical gate: only strip-mine runtime loops containing a mergeable
    // density kernel (1.11x-3.16x faster on normal/gamma/student_t at N=2000).
    // Pure elementwise Sum loops stay on their zero-buffer scalar loop, which
    // beats Gather+Reduce temp buffers on ARM64 NEON.
    if (!body_ok || !has_density_kernel || non_extract_throwers > 1) continue;
    for (OpId oi : body_ops) {
      if (oi == yield_op || red_ops.count(oi.v) || index_only_ops.count(oi.v))
        continue;
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId v = m.in(op, k);
        if (acc_vals.count(v.v) ||
            (v == iv && !(op.kind == OpKind::Extract && k == 1))) {
          body_ok = false;
          break;
        }
      }
      if (!body_ok) break;
    }
    if (!body_ok) continue;

    // Rollback snapshot if emitting any op fails (e.g. rebind returns false).
    const size_t n_types = m.types.size(), n_ops = m.num_ops(),
                 n_operands = m.operands.size(), n_pool = m.pool.size(),
                 n_sites = m.sites.size(), n_regions = m.regions.size();
    const auto rollback = [&] {
      m.types.resize(n_types);
      m.truncate_ops(n_ops);
      m.operands.resize(n_operands);
      m.pool.resize(n_pool);
      m.sites.resize(n_sites);
      m.regions.resize(n_regions);
    };

    vector<OpId> pre_ops;
    auto mk_i32 = [&](int64_t val) {
      const double d = (double)val;
      const ValueId c = lp_emit_const(m, pre_ops, Type::scalar(Elem::I32), &d);
      return c;
    };
    const ValueId c0_i = mk_i32(0);
    const ValueId c1_i = mk_i32(1);
    const ValueId c_b = mk_i32(B);
    const ValueId c_bm1 = mk_i32(B - 1);

    // Build overflow-free runtime guard `can_tile`.
    auto and_cond = [&](ValueId acc, ValueId next) {
      if (!acc.valid()) return next;
      const ValueId out =
          lp_emit_val_op(m, pre_ops, OpKind::Binary, (uint16_t)BinaryOp::And,
                         {acc, next}, Type::scalar(Elem::I32));
      return out;
    };
    auto cmp_i = [&](CmpOp op, ValueId a, ValueId b) {
      const ValueId out = lp_emit_val_op(m, pre_ops, OpKind::Cmp, (uint16_t)op,
                                         {a, b}, Type::scalar(Elem::I32));
      return out;
    };
    // lo >= 0 && lo <= hi && hi >= (B - 1) && lo <= hi - (B - 1)
    const ValueId hi_m_bm1 =
        lp_emit_val_op(m, pre_ops, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                       {hi, c_bm1}, Type::scalar(Elem::I32));
    ValueId can_tile = cmp_i(CmpOp::Ge, lo, c0_i);
    can_tile = and_cond(can_tile, cmp_i(CmpOp::Le, lo, hi));
    can_tile = and_cond(can_tile, cmp_i(CmpOp::Ge, hi, c_bm1));
    can_tile = and_cond(can_tile, cmp_i(CmpOp::Le, lo, hi_m_bm1));

    // Prove every Gather(kGatherRun) inside the tiled loop is strictly in
    // bounds with zero int32 overflow (deduplicated per unique base/len).
    struct GuardKey {
      bool is_const;
      int64_t c;
      uint32_t v;
      int64_t clen;
      bool operator<(const GuardKey& o) const {
        if (is_const != o.is_const) return is_const < o.is_const;
        if (c != o.c) return c < o.c;
        if (v != o.v) return v < o.v;
        return clen < o.clen;
      }
    };
    vector<GuardKey> guarded;
    for (uint32_t eoi : extract_ids) {
      const auto& ex = extracts[eoi];
      const GuardKey gk{ex.base.is_const, ex.base.c, ex.base.v.v, ex.clen};
      bool seen_gk = false;
      for (const auto& prev : guarded) {
        if (prev.is_const == gk.is_const && prev.c == gk.c && prev.v == gk.v &&
            prev.clen == gk.clen) {
          seen_gk = true;
          break;
        }
      }
      if (seen_gk) continue;
      guarded.push_back(gk);
      if (ex.base.is_const) {
        if (ex.base.c < 0)
          can_tile =
              and_cond(can_tile, cmp_i(CmpOp::Ge, lo, mk_i32(-ex.base.c)));
        const int64_t hi_cap = (ex.clen - 1) - ex.base.c;
        can_tile = and_cond(can_tile, cmp_i(CmpOp::Le, hi, mk_i32(hi_cap)));
      } else {
        const ValueId bv = ex.base.v;
        const ValueId max_b = mk_i32(ex.clen - B);
        const ValueId lm1 = mk_i32(ex.clen - 1);
        const ValueId hi_cap =
            lp_emit_val_op(m, pre_ops, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                           {lm1, bv}, Type::scalar(Elem::I32));
        can_tile = and_cond(can_tile, cmp_i(CmpOp::Ge, bv, c0_i));
        can_tile = and_cond(can_tile, cmp_i(CmpOp::Le, bv, max_b));
        can_tile = and_cond(can_tile, cmp_i(CmpOp::Le, hi, hi_cap));
      }
    }

    // Build `then` region: tiled B-lane For(t = 0..q) + overflow-free epilogue.
    vector<OpId> then_ops;
    // span_m_b = (hi - (B - 1)) - lo, guaranteed in [0, INT32_MAX - (B - 1)].
    const ValueId span_m_b =
        lp_emit_val_op(m, then_ops, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                       {hi_m_bm1, lo}, Type::scalar(Elem::I32));
    const ValueId q_val =
        lp_emit_val_op(m, then_ops, OpKind::Binary, (uint16_t)BinaryOp::IDiv,
                       {span_m_b, c_b}, Type::scalar(Elem::I32));

    // Tile loop body (t = 0 .. q inclusive).
    const ValueId tile_iv = lp_add_value(m, Type::scalar(Elem::I32));
    vector<ValueId> tile_body_args = {tile_iv};
    vector<ValueId> tile_inits;
    vector<ValueId> tile_outs;
    for (int k = 0; k < loop.n_out; ++k) {
      const ValueId init_v = m.in(loop, k + 2);
      Type st = Type::scalar(Elem::F64);
      st.flags = (uint8_t)(m.type(init_v).flags & kStaticVar);
      tile_body_args.push_back(lp_add_value(m, st));
      tile_inits.push_back(init_v);
      Type ot = Type::scalar(Elem::F64);
      ot.flags = (uint8_t)(m.type(m.out(loop, k)).flags & kStaticVar);
      tile_outs.push_back(lp_add_value(m, ot));
    }
    vector<OpId> tile_ops;
    const ValueId t_off =
        lp_emit_val_op(m, tile_ops, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                       {tile_iv, c_b}, Type::scalar(Elem::I32));
    const ValueId k0 =
        lp_emit_val_op(m, tile_ops, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                       {lo, t_off}, Type::scalar(Elem::I32));

    // Cache Gather(kGatherRun) per (container, base) and scalar broadcasts.
    struct GatherKey {
      uint32_t cont;
      bool is_const;
      int64_t c;
      uint32_t v;
      bool operator<(const GatherKey& o) const {
        if (cont != o.cont) return cont < o.cont;
        if (is_const != o.is_const) return is_const < o.is_const;
        if (c != o.c) return c < o.c;
        return v < o.v;
      }
    };
    vector<std::pair<GatherKey, ValueId>> gather_cache;
    DenseValueIdMap vec;
    DenseValueIdMap spread;
    ValueId zero_index{};
    auto lane_type = [&](Elem e, uint8_t flags) {
      Type t = Type::vec((int32_t)B, e);
      t.flags = (uint8_t)(flags & kStaticVar);
      return t;
    };
    auto operand = [&](ValueId v, ValueId* out, bool lane_op) -> bool {
      if (const ValueId vv = vec.get(v.v); vv.valid()) {
        *out = vv;
        return true;
      }
      if (!outside(v) || len(m, v) != 1) return false;
      if (lane_op && I.act(v)) {
        ValueId& g = spread[v.v];
        if (!g.valid()) {
          if (!zero_index.valid()) {
            const vector<double> zeros((size_t)B, 0.0);
            const ValueId c = lp_emit_const(
                m, pre_ops, Type::vec((int32_t)B, Elem::I32), zeros.data());
            zero_index = c;
          }
          g = lp_add_value(m, lane_type(m.type(v).elem, m.type(v).flags));
          tile_ops.push_back(
              lp_add_op(m, OpKind::Gather, 0, {v, zero_index}, {g}));
        }
        *out = g;
        return true;
      }
      *out = v;
      return true;
    };

    bool emit_ok = true;
    for (OpId oi : body_ops) {
      if (oi == yield_op || red_ops.count(oi.v) || index_only_ops.count(oi.v))
        continue;
      const Op op = m.op(oi);
      if (op.kind == OpKind::Extract) {
        const ExtractInfo& ex = extracts[oi.v];
        const GatherKey gk{ex.container.v, ex.base.is_const, ex.base.c,
                           ex.base.v.v};
        ValueId* gp = nullptr;
        for (auto& kv : gather_cache) {
          if (kv.first.cont == gk.cont && kv.first.is_const == gk.is_const &&
              kv.first.c == gk.c && kv.first.v == gk.v) {
            gp = &kv.second;
            break;
          }
        }
        if (!gp) {
          gather_cache.push_back({gk, ValueId{}});
          gp = &gather_cache.back().second;
        }
        ValueId& g = *gp;
        if (!g.valid()) {
          ValueId start = k0;
          if (ex.base.is_const && ex.base.c != 0) {
            start = lp_add_value(m, Type::scalar(Elem::I32));
            tile_ops.push_back(lp_add_op(m, OpKind::Binary,
                                         (uint16_t)BinaryOp::IAdd,
                                         {k0, mk_i32(ex.base.c)}, {start}));
          } else if (!ex.base.is_const) {
            start = lp_add_value(m, Type::scalar(Elem::I32));
            tile_ops.push_back(lp_add_op(m, OpKind::Binary,
                                         (uint16_t)BinaryOp::IAdd,
                                         {k0, ex.base.v}, {start}));
          }
          g = lp_add_value(m, lane_type(Elem::F64, m.type(ex.container).flags));
          // Proven in-bounds by `can_tile`; clear kMayThrow.
          tile_ops.push_back(lp_add_op(m, OpKind::Gather, 0,
                                       {ex.container, start}, {g}, 0,
                                       kGatherRun, 0));
        }
        vec[m.out(op, 0).v] = g;
        continue;
      }
      if (op.kind == OpKind::TargetAdd) {
        ValueId v;
        if (!operand(m.in(op, 0), &v, false) || len(m, v) != B) {
          emit_ok = false;
          break;
        }
        tile_ops.push_back(
            lp_add_op(m, OpKind::TargetAdd, 0, {v}, {}, 0, op.law));
        continue;
      }
      if (op.kind == OpKind::CallKernel) {
        const KernelSite orig_site = m.sites[op.aux];
        vector<ValueId> ins;
        vector<int64_t> lens;
        bool any_lane = false;
        for (int k = 0; k < op.n_in; ++k) {
          ValueId v;
          if (!operand(m.in(op, k), &v, false)) {
            emit_ok = false;
            break;
          }
          any_lane = any_lane || len(m, v) != 1;
          ins.push_back(v);
          lens.push_back(len(m, v));
        }
        if (!emit_ok || !any_lane) {
          emit_ok = false;
          break;
        }
        KernelSite s;
        const uint8_t ev =
            (uint8_t)(orig_site.variant | DensityMode::kElementwiseBit);
        if (!rebind(orig_site, orig_site.opcode, ev, lens, B, &s)) {
          emit_ok = false;
          break;
        }
        lp_push_site(m, std::move(s));
        const ValueId w =
            lp_emit_val_op_vi(m, tile_ops, OpKind::CallKernel, op.sub, ins,
                              lane_type(Elem::F64, m.type(m.out(op, 0)).flags),
                              (uint32_t)m.sites.size() - 1, op.law, op.flags);
        vec[m.out(op, 0).v] = w;
        continue;
      }
      // Unary / Binary / Ternary / Cast
      const ValueId out0 = m.out(op, 0);
      const bool keep_unspread = op.kind == OpKind::Binary && kernels &&
                                 B > kPairwiseBlock && op.law == 0 &&
                                 ((BinaryOp)op.sub == BinaryOp::Add ||
                                  (BinaryOp)op.sub == BinaryOp::Sub ||
                                  (BinaryOp)op.sub == BinaryOp::Mul);
      vector<ValueId> ins;
      bool any_lane = false;
      for (int k = 0; k < op.n_in; ++k) {
        ValueId v;
        if (!operand(m.in(op, k), &v, !keep_unspread)) {
          emit_ok = false;
          break;
        }
        any_lane = any_lane || (len(m, v) != 1 && !spread.count(v.v));
        if (keep_unspread) any_lane = any_lane || len(m, v) != 1;
        ins.push_back(v);
      }
      if (!emit_ok || !any_lane) {
        emit_ok = false;
        break;
      }
      const ValueId w =
          lp_add_value(m, lane_type(m.type(out0).elem, m.type(out0).flags));
      const uint8_t flags =
          keep_unspread ? (uint8_t)(op.flags & ~kMayThrow) : op.flags;
      tile_ops.push_back(
          lp_add_op_vi(m, op.kind, op.sub, ins, {w}, op.aux, op.law, flags));
      vec[out0.v] = w;
    }

    vector<ValueId> tile_yields;
    for (int k = 0; k < loop.n_out && emit_ok; ++k) {
      const RedSlot& rs = reds[(size_t)k];
      const ValueId lane_v = vec.get(rs.lane.v);
      if (!lane_v.valid() || len(m, lane_v) != B) {
        emit_ok = false;
        break;
      }
      Type red_t = Type::scalar(Elem::F64);
      red_t.flags = (uint8_t)(m.type(lane_v).flags & kStaticVar);
      const ValueId tile_red = lp_add_value(m, red_t);
      // Reassociates acc + sum(tile), matching the associative-sum contract
      // used by static density merging (merge_density_chains) in this file.
      tile_ops.push_back(lp_add_op(m, OpKind::Reduce, (uint16_t)ReduceOp::Sum,
                                   {lane_v}, {tile_red}, 0,
                                   (uint8_t)SumGrouping::Pairwise, 0));
      Type acc_t = Type::scalar(Elem::F64);
      acc_t.flags = (uint8_t)(m.type(m.out(loop, k)).flags & kStaticVar);
      const ValueId next_acc = lp_emit_val_op(
          m, tile_ops, OpKind::Binary, (uint16_t)BinaryOp::Add,
          {tile_body_args[(size_t)k + 1], tile_red}, acc_t, 0, rs.law);
      tile_yields.push_back(next_acc);
    }

    if (!emit_ok) {
      rollback();
      continue;
    }

    tile_ops.push_back(lp_add_op_vi(m, OpKind::Yield, 0, tile_yields, {}));
    const RegionId tile_r{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    m.region(tile_r).args = std::move(tile_body_args);
    m.region(tile_r).ops = std::move(tile_ops);

    vector<ValueId> tile_for_ins = {c0_i, q_val};
    tile_for_ins.insert(tile_for_ins.end(), tile_inits.begin(),
                        tile_inits.end());
    const OpId tile_for =
        lp_add_op_vv(m, OpKind::For, 0, tile_for_ins, tile_outs, 0, 0, 0);
    m.set_op_region(tile_for, tile_r, 1);
    then_ops.push_back(tile_for);

    // Overflow-free epilogue:
    //   done_last = lo + q * B + (B - 1)   (<= hi <= INT32_MAX)
    //   if (done_last < hi) run scalar For(done_last + 1 .. hi, tile_outs)
    const ValueId qb =
        lp_emit_val_op(m, then_ops, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                       {q_val, c_b}, Type::scalar(Elem::I32));
    const ValueId rem_base =
        lp_emit_val_op(m, then_ops, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                       {lo, qb}, Type::scalar(Elem::I32));
    const ValueId done_last =
        lp_emit_val_op(m, then_ops, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                       {rem_base, c_bm1}, Type::scalar(Elem::I32));
    const ValueId has_rem =
        lp_emit_val_op(m, then_ops, OpKind::Cmp, (uint16_t)CmpOp::Lt,
                       {done_last, hi}, Type::scalar(Elem::I32));

    // Epilogue `then`: scalar For(rem_lo..hi) carrying tile_outs.
    vector<OpId> epi_then_ops;
    const ValueId rem_lo = lp_emit_val_op(
        m, epi_then_ops, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
        {done_last, c1_i}, Type::scalar(Elem::I32));
    DenseValueMap epi_vmap;
    const RegionId epi_for_r{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    clone_region(m, body_r, epi_for_r, epi_vmap);
    vector<ValueId> epi_for_ins = {rem_lo, hi};
    epi_for_ins.insert(epi_for_ins.end(), tile_outs.begin(), tile_outs.end());
    vector<ValueId> epi_for_outs, epi_if_outs;
    for (int k = 0; k < loop.n_out; ++k) {
      epi_for_outs.push_back(lp_add_value(m, m.type(m.out(loop, k))));
      epi_if_outs.push_back(lp_add_value(m, m.type(m.out(loop, k))));
    }
    const OpId epi_for = lp_add_op_vv(m, OpKind::For, 0, epi_for_ins,
                                      epi_for_outs, 0, 0, loop.flags);
    m.set_op_region(epi_for, epi_for_r, 1);
    epi_then_ops.push_back(epi_for);
    epi_then_ops.push_back(lp_add_op_vi(m, OpKind::Yield, 0, epi_for_outs, {}));

    const RegionId epi_then_r{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    m.region(epi_then_r).ops = std::move(epi_then_ops);
    const RegionId epi_else_r{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    m.region(epi_else_r)
        .ops.push_back(lp_add_op_vi(m, OpKind::Yield, 0, tile_outs, {}));
    const OpId epi_if = lp_add_op_iv(m, OpKind::If, 0, {has_rem}, epi_if_outs);
    m.set_op_region(epi_if, epi_then_r, 2);
    then_ops.push_back(epi_if);
    then_ops.push_back(lp_add_op_vi(m, OpKind::Yield, 0, epi_if_outs, {}));

    const RegionId then_r{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    const RegionId else_r{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    m.region(then_r).ops = std::move(then_ops);

    // Outer `else`: cloned original scalar For(lo..hi) untouched.
    DenseValueMap else_vmap;
    const RegionId else_for_r{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    clone_region(m, body_r, else_for_r, else_vmap);
    vector<ValueId> else_for_ins = {lo, hi};
    for (int k = 0; k < loop.n_out; ++k)
      else_for_ins.push_back(m.in(loop, k + 2));
    vector<ValueId> else_for_outs, outer_if_outs;
    for (int k = 0; k < loop.n_out; ++k) {
      else_for_outs.push_back(lp_add_value(m, m.type(m.out(loop, k))));
      outer_if_outs.push_back(lp_add_value(m, m.type(m.out(loop, k))));
    }
    const OpId else_for = lp_add_op_vv(m, OpKind::For, 0, else_for_ins,
                                       else_for_outs, 0, loop.law, loop.flags);
    m.set_op_region(else_for, else_for_r, 1);
    m.region(else_r).ops = {
        else_for, lp_add_op_vi(m, OpKind::Yield, 0, else_for_outs, {})};

    const OpId outer_if =
        lp_add_op_iv(m, OpKind::If, 0, {can_tile}, outer_if_outs);
    m.set_op_region(outer_if, then_r, 2);
    pre_ops.push_back(outer_if);

    for (int k = 0; k < loop.n_out; ++k)
      rm.set(m.out(loop, k), outer_if_outs[(size_t)k]);
    set_replace(li.v, std::move(pre_ops));
    ++n_loops;
  }

  if (!n_loops) return 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    for (OpId oi : m.region(r).ops) {
      if (oi.v >= has_replace.size() || !has_replace[oi.v])
        ops.push_back(oi);
      else
        ops.insert(ops.end(), replace[oi.v].begin(), replace[oi.v].end());
    }
    m.region(r).ops = std::move(ops);
  }
  apply_remap(m, fn_idx, rm);
  dead_code(m, fn_idx);
  if (stats) stats->loops_vectorized += n_loops;
  return n_loops;
}

// Folds a runtime-bound, dependency-free carried scalar F64 Sum loop whose sole
// consumer is a TargetAdd (either directly or through an empty-guard If with a
// +0.0 else branch) into a forward n_out == 0 loop emitting TargetAdd(lane) per
// trip, provided the rewritten body is accepted by plan_block_loop. Static
// loops and loops containing CallKernel (handled by stripmine_runtime_loops)
// are left untouched.
//
// Keeping kForChunkReduce unset here preserves exact sequential order when
// pass_vectorize_for_interp runs standalone; finish_program / build_reverse_ad
// jointly promote eligible LogProb/FwdBwd loops to kForBlock | kForChunkReduce
// for zero-buffer in-register SIMD chunk reduction.
int fold_runtime_sum_to_target(Module& m, uint32_t fn_idx, bool block_loops) {
  if (!block_loops || m.functions[fn_idx].role != FunctionRole::LogProb)
    return 0;
  const FnInfo I = analyze(m, fn_idx);

  const auto is_pos_zero = [&](ValueId v) -> bool {
    const double* p = const_data(m, I, v);
    return p != nullptr && *p == 0.0 && !std::signbit(*p);
  };
  const auto body_eligible = [&](OpId li, RegionId body_r, OpId* out_add_op,
                                 ValueId* out_lane) -> bool {
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For || loop.n_regions != 1 || loop.n_out != 1 ||
        loop.n_in != 3 ||
        (loop.law & (kForReverse | kLoopPushTrip | kForBlock | kForChunkReduce |
                     kForRowPanel)))
      return false;
    // Leave static-bound loops completely untouched.
    int64_t static_lo = 0, static_hi = 0;
    if (for_bounds(m, I, loop, &static_lo, &static_hi)) return false;
    if (!is_pos_zero(m.in(loop, 2))) return false;
    if (loop.region_id(0) != body_r) return false;
    const Region& body = m.region(body_r);
    if (body.args.size() != 2 || body.ops.size() < 2) return false;
    const OpId yield_op = body.ops.back();
    const Op y0 = m.op(yield_op);
    if (y0.kind != OpKind::Yield || y0.n_in != 1) return false;
    const ValueId acc = body.args[1];
    if (!f64(m, acc) || len(m, acc) != 1 || !f64(m, m.out(loop, 0)) ||
        len(m, m.out(loop, 0)) != 1)
      return false;
    const ValueId y_in = m.in(y0, 0);
    const OpId rop_id = I.def(y_in);
    if (!rop_id.valid() || I.op_region[rop_id.v] != body_r) return false;
    const Op rop = m.op(rop_id);
    if (rop.kind != OpKind::Binary || (BinaryOp)rop.sub != BinaryOp::Add ||
        rop.n_in != 2 || rop.n_out != 1 || rop.law != 0 ||
        (rop.flags &
         (kCompensated | kMayThrow | kNoAdjoint | kRequiresCompensatedAdjoint)))
      return false;
    if (I.users[acc.v].size() != 1 || I.users[acc.v][0].first != rop_id)
      return false;
    const ValueId lhs = m.in(rop, 0), rhs = m.in(rop, 1);
    ValueId lane;
    if (lhs == acc && rhs != acc)
      lane = rhs;
    else if (rhs == acc && lhs != acc)
      lane = lhs;
    else
      return false;
    if (!f64(m, lane) || len(m, lane) != 1) return false;
    if (I.users[y_in.v].size() != 1 || I.users[y_in.v][0].first != yield_op)
      return false;

    bool ok = true;
    walk_region(m, body_r, [&](OpId oi, RegionId r) {
      if (!ok || oi == yield_op || oi == rop_id) return;
      const Op op = m.op(oi);
      if (is_loop(op.kind) || op.kind == OpKind::TargetAdd ||
          op.kind == OpKind::Print || op.kind == OpKind::Rng ||
          op.kind == OpKind::FatalError || op.kind == OpKind::CallKernel ||
          op.kind == OpKind::Insert || op.kind == OpKind::ScatterAdd ||
          op.kind == OpKind::Gather || op.kind == OpKind::Copy ||
          op.kind == OpKind::DotRun || op.kind == OpKind::CustomVjp) {
        ok = false;
        return;
      }
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId ov = m.out(op, k);
        if (len(m, ov) != 1) {
          ok = false;
          return;
        }
        for (const auto& u : I.users[ov.v]) {
          if (!I.within(I.op_region[u.first.v], body_r)) {
            ok = false;
            return;
          }
        }
      }
      (void)r;
    });
    if (!ok) return false;
    *out_add_op = rop_id;
    *out_lane = lane;
    return true;
  };

  const RegionId fn_body = m.functions[fn_idx].body;
  auto region_may_write_target = [&](auto&& self, RegionId reg) -> bool {
    for (OpId oi : m.region(reg).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::TargetAdd || op.kind == OpKind::CallKernel ||
          op.kind == OpKind::CustomVjp)
        return true;
      for (int k = 0; k < op.n_regions; ++k)
        if (self(self, op.region_id(k))) return true;
    }
    return false;
  };
  auto op_may_write_target = [&](OpId oi) -> bool {
    const Op op = m.op(oi);
    if (op.kind == OpKind::TargetAdd || op.kind == OpKind::CallKernel ||
        op.kind == OpKind::CustomVjp)
      return true;
    for (int k = 0; k < op.n_regions; ++k)
      if (region_may_write_target(region_may_write_target, op.region_id(k)))
        return true;
    return false;
  };

  int n_folded = 0;
  // Only fold at top level of fn_body while target is provably still 0.0:
  // folding into per-trip TargetAdd when target already holds a contribution
  // can overflow where a local accumulator stays finite (e.g. target = 1e308
  // plus a loop over [1e308, -1e308]).
  {
    const RegionId r = fn_body;
    vector<OpId> ops = m.region(r).ops;
    bool changed = false;
    bool prior_target_write = false;
    std::vector<uint8_t> drop(ops.size(), 0);
    for (size_t i = 0; i < ops.size(); ++i) {
      if (drop[i]) continue;
      if (prior_target_write) break;
      const Op prod = m.op(ops[i]);
      if (prod.n_out != 1) {
        if (op_may_write_target(ops[i])) prior_target_write = true;
        continue;
      }
      const ValueId prod_out = m.out(prod, 0);
      if (I.users[prod_out.v].size() != 1) {
        if (op_may_write_target(ops[i])) prior_target_write = true;
        continue;
      }
      const OpId ta_oi = I.users[prod_out.v][0].first;
      const Op ta = m.op(ta_oi);
      if (ta.kind != OpKind::TargetAdd || ta.n_in != 1 || ta.n_out != 0 ||
          (ta.flags & ~(kEffect | kNoAdjoint))) {
        if (op_may_write_target(ops[i])) prior_target_write = true;
        continue;
      }
      size_t ta_pos = ops.size();
      bool pure_between = true;
      for (size_t j = i + 1; j < ops.size(); ++j) {
        if (ops[j] == ta_oi) {
          ta_pos = j;
          break;
        }
        if (m.op(ops[j]).kind != OpKind::Const) {
          pure_between = false;
          break;
        }
      }
      if (ta_pos == ops.size() || !pure_between) {
        if (op_may_write_target(ops[i])) prior_target_write = true;
        continue;
      }

      OpId loop_oi{};
      bool via_if = false;
      RegionId if_then{}, if_else{};
      if (prod.kind == OpKind::For) {
        loop_oi = ops[i];
      } else if (prod.kind == OpKind::If && prod.n_regions == 2 &&
                 prod.n_in == 1) {
        via_if = true;
        if_then = prod.region_id(0);
        if_else = prod.region_id(1);
        const Region& th = m.region(if_then);
        const Region& el = m.region(if_else);
        if (th.ops.empty() || el.ops.empty()) {
          if (op_may_write_target(ops[i])) prior_target_write = true;
          continue;
        }
        const Op th_y = m.op(th.ops.back());
        const Op el_y = m.op(el.ops.back());
        if (th_y.kind != OpKind::Yield || th_y.n_in != 1 ||
            el_y.kind != OpKind::Yield || el_y.n_in != 1) {
          if (op_may_write_target(ops[i])) prior_target_write = true;
          continue;
        }
        if (!is_pos_zero(m.in(el_y, 0))) {
          if (op_may_write_target(ops[i])) prior_target_write = true;
          continue;
        }
        bool el_pure = true;
        for (size_t k = 0; k + 1 < el.ops.size(); ++k)
          if (m.op(el.ops[k]).kind != OpKind::Const) el_pure = false;
        if (!el_pure) {
          if (op_may_write_target(ops[i])) prior_target_write = true;
          continue;
        }
        const ValueId th_v = m.in(th_y, 0);
        const OpId th_def = I.def(th_v);
        if (!th_def.valid() || I.op_region[th_def.v] != if_then ||
            m.op(th_def).kind != OpKind::For || I.users[th_v.v].size() != 1) {
          if (op_may_write_target(ops[i])) prior_target_write = true;
          continue;
        }
        bool th_writes_target = false;
        for (size_t k = 0; k + 1 < th.ops.size(); ++k) {
          if (th.ops[k] == th_def) continue;
          if (op_may_write_target(th.ops[k])) {
            th_writes_target = true;
            break;
          }
        }
        if (th_writes_target) {
          prior_target_write = true;
          continue;
        }
        loop_oi = th_def;
      } else {
        if (op_may_write_target(ops[i])) prior_target_write = true;
        continue;
      }

      const Op old_loop = m.op(loop_oi);
      const RegionId old_body_r = old_loop.region_id(0);
      OpId red_op{};
      ValueId lane{};
      if (!body_eligible(loop_oi, old_body_r, &red_op, &lane)) {
        if (op_may_write_target(ops[i])) prior_target_write = true;
        continue;
      }

      // Snapshot sizes so we can roll back if plan_block_loop declines.
      const size_t n_types = m.types.size(), n_ops = m.num_ops(),
                   n_operands = m.operands.size(), n_pool = m.pool.size(),
                   n_sites = m.sites.size(), n_regions = m.regions.size();
      const auto rollback = [&] {
        m.types.resize(n_types);
        m.truncate_ops(n_ops);
        m.operands.resize(n_operands);
        m.pool.resize(n_pool);
        m.sites.resize(n_sites);
        m.regions.resize(n_regions);
      };

      const RegionId new_body_r{(uint32_t)m.regions.size()};
      m.regions.emplace_back();
      const Region& old_body = m.region(old_body_r);
      m.region(new_body_r).args = {old_body.args[0]};
      vector<OpId> new_body_ops;
      new_body_ops.reserve(old_body.ops.size());
      const OpId old_yield = old_body.ops.back();
      for (OpId oi : old_body.ops) {
        if (oi == red_op || oi == old_yield) continue;
        new_body_ops.push_back(oi);
      }
      const uint8_t ta_flags = (uint8_t)(kEffect | (ta.flags & kNoAdjoint));
      new_body_ops.push_back(
          lp_add_op(m, OpKind::TargetAdd, 0, {lane}, {}, 0, 0, ta_flags));
      new_body_ops.push_back(lp_add_op(m, OpKind::Yield, 0, {}, {}));
      m.region(new_body_r).ops = std::move(new_body_ops);

      if (!block_simd_eligible(m, m.functions[fn_idx], new_body_r.v)) {
        rollback();
        if (op_may_write_target(ops[i])) prior_target_write = true;
        continue;
      }

      const OpId new_for =
          lp_add_op(m, OpKind::For, 0, {m.in(old_loop, 0), m.in(old_loop, 1)},
                    {}, 0, old_loop.law, old_loop.flags);
      m.set_op_region(new_for, new_body_r, 1);

      if (!via_if) {
        ops[i] = new_for;
      } else {
        const RegionId new_th{(uint32_t)m.regions.size()};
        m.regions.emplace_back();
        vector<OpId> new_th_ops;
        for (OpId oi : m.region(if_then).ops) {
          if (oi == loop_oi)
            new_th_ops.push_back(new_for);
          else if (oi == m.region(if_then).ops.back())
            new_th_ops.push_back(lp_add_op(m, OpKind::Yield, 0, {}, {}));
          else
            new_th_ops.push_back(oi);
        }
        m.region(new_th).ops = std::move(new_th_ops);
        const RegionId new_el{(uint32_t)m.regions.size()};
        m.regions.emplace_back();
        m.region(new_el).ops = {lp_add_op(m, OpKind::Yield, 0, {}, {})};
        const OpId new_if = lp_add_op(m, OpKind::If, 0, {m.in(prod, 0)}, {}, 0,
                                      prod.law, prod.flags);
        m.set_op_region(new_if, new_th, 2);
        ops[i] = new_if;
      }
      drop[ta_pos] = 1;
      changed = true;
      prior_target_write = true;
      ++n_folded;
    }
    if (changed) {
      vector<OpId> kept;
      kept.reserve(ops.size());
      for (size_t i = 0; i < ops.size(); ++i)
        if (!drop[i]) kept.push_back(ops[i]);
      m.region(r).ops = std::move(kept);
    }
  }
  if (n_folded > 0) dead_code(m, fn_idx);
  return n_folded;
}

}  // namespace
namespace pass_detail {
// Marks kForBlock on each For loop whose trips the interpreter may run in
// blocks (exec_block_for): the loop carries no values, its body holds no
// loop, print or RNG draw, and every value that the body defines is a
// scalar. The trips then share nothing but the target and the adjoints of
// values from outside the loop.
int mark_block_loops(Module& m, uint32_t fn_idx) {
  if (m.functions[fn_idx].role != FunctionRole::LogProb) return 0;
  int n = 0;
  walk_region(m, m.functions[fn_idx].body, [&](OpId li, RegionId) {
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For) return;
    bool ok = !(loop.law & kForReverse) && loop.n_out == 0 &&
              loop.n_regions == 1 && m.region(loop, 0).args.size() == 1;
    if (ok) {
      walk_region(m, loop.region_id(0), [&](OpId oi, RegionId) {
        const Op op = m.op(oi);
        if (is_loop(op.kind) || op.kind == OpKind::Print ||
            op.kind == OpKind::Rng || op.kind == OpKind::FatalError ||
            (op.kind == OpKind::CallKernel && stateful_kernel(m, op)))
          ok = false;
        for (int k = 0; k < op.n_out; ++k) ok = ok && len(m, m.out(op, k)) == 1;
      });
    }
    if (!ok) {
      if (loop.law & kForBlock)
        m.set_op_law(li, (uint8_t)(loop.law & ~kForBlock));
      return;
    }
    m.or_op_law(li, kForBlock);
    ++n;
  });
  return n;
}

void vectorize_for_interp(Module& m, uint32_t fn_idx, PassStats* stats,
                          bool block_loops) {
  int rerolled = 0;
  if (m.functions[fn_idx].role != FunctionRole::Callback &&
      (rerolled = reroll_add_chains(m, fn_idx)) != 0)
    pass_dce_and_cleanup(m, fn_idx, stats);
  // Developer switch: keep every loop a loop, to compare the whole-container
  // form with the block engine's schedule of the same loop.
  const bool no_vectorize = debug_env("STANLI_NO_VECTORIZE_LOOPS") != nullptr;
  int vectorized = no_vectorize ? 0 : -1;
  std::set<uint32_t> owners;
  if (!no_vectorize) owners = inner_unroll_owners(m, fn_idx);
  while (!owners.empty()) {
    Module trial = m;
    PassStats ts = stats ? *stats : PassStats{};
    unroll_inner_loops(trial, fn_idx, owners, &ts);
    const int n = vectorize_loops(trial, fn_idx, &ts, block_loops);
    // A vectorized loop is no longer in the function; op indices are
    // stable, since the passes only append ops.
    const FnInfo T = analyze(trial, fn_idx);
    std::set<uint32_t> kept = owners;
    for (OpId oi : T.ops) kept.erase(oi.v);
    if (kept == owners) {
      m = std::move(trial);
      if (stats) *stats = ts;
      vectorized = n;
      break;
    }
    // Retry with only the loops that vectorized: the others may have
    // been the reason that some of them did not.
    owners = std::move(kept);
  }
  if (vectorized < 0)
    vectorized = vectorize_loops(m, fn_idx, stats, block_loops);
  if (vectorized || rerolled) {
    // The vectorized loops' Gathers, constants and elementwise ops have not
    // seen the passes that ran before: fold what depends only on data,
    // merge repeated reads and forward stores into the new containers.
    PassOptions o;
    pass_const_fold_and_licm(m, fn_idx, o, stats);
    if (vectorized) {
      pass_cse(m, fn_idx, o, stats);
      pass_forward_stores_and_inplace(m, fn_idx, o, stats);
    }
    pass_dce_and_cleanup(m, fn_idx, stats);
  }
  distinct_data_operands(m, fn_idx);
  if (!no_vectorize) {
    const int sm = stripmine_runtime_loops(m, fn_idx, stats, block_loops);
    if (sm > 0) {
      PassOptions o;
      pass_const_fold_and_licm(m, fn_idx, o, stats);
      pass_dce_and_cleanup(m, fn_idx, stats);
    }
    fold_runtime_sum_to_target(m, fn_idx, block_loops);
  }
  mark_block_loops(m, fn_idx);
}
}  // namespace pass_detail

ValueId RowEmitter::spread(ValueId x, int64_t w, bool lanes) {
  vector<int32_t> idx((size_t)(rows * w));
  const bool one = m.type(x).size() == 1;
  for (int64_t e = 0; e < rows * w; ++e)
    idx[(size_t)e] = (int32_t)(one ? 0 : lanes ? e / w : e % w);
  Type t = Type::vec((int32_t)(rows * w), m.type(x).elem);
  t.flags = (uint8_t)(m.type(x).flags & kStaticVar);
  return op(OpKind::Gather, 0, {x, ivec(idx)}, t, 0, 0, 0);
}

ValueId RowEmitter::concat_rows(ValueId all, const vector<int64_t>& widths) {
  // Piece k's row r follows the earlier pieces' rows r.
  vector<int32_t> idx;
  for (int64_t r = 0; r < rows; ++r) {
    int64_t off = 0;
    for (int64_t w : widths) {
      for (int64_t j = 0; j < w; ++j) idx.push_back((int32_t)(off + r * w + j));
      off += rows * w;
    }
  }
  return op(OpKind::Gather, 0, {all, ivec(idx)}, m.type(all), 0, 0, 0);
}

ValueId RowEmitter::concat(const vector<ValueId>& pieces,
                           const vector<int64_t>& widths, Type out) {
  return concat_rows(op(OpKind::Concat, 0, pieces, out, 0, 0, 0), widths);
}

ValueId RowEmitter::elementwise(const Op& o, const vector<ValueId>& ins,
                                Type out) {
  return op(o.kind, o.sub, ins, out, o.aux, o.law, o.flags);
}

ValueId RowEmitter::call(const Op& o, KernelSite site,
                         const vector<ValueId>& ins, Type out) {
  const bool throws = site.may_throw;
  lp_push_site(m, std::move(site));
  return op(OpKind::CallKernel, o.sub, ins, out, (uint32_t)m.sites.size() - 1,
            o.law, (uint8_t)(throws ? o.flags : o.flags & ~kMayThrow));
}

bool rows_site(const KernelSite& s, int64_t rows, KernelSite* out,
               bool per_row) {
  if (!s.idata.empty() || s.udata || s.stateful || rows < 1 || s.n_in < 1)
    return false;
  const int64_t w = s.in_len[(size_t)s.n_in - 1];
  if (w < 1 || rows * w > INT_MAX) return false;
  KernelSite r;
  switch (s.opcode) {
    case OP_CUMSUM:
    case OP_SOFTMAX:
    case OP_LOG_SOFTMAX:
      // Each checks only that its vector is not empty.
      if (s.n_in != 1 || s.variant != 0 || s.out_len != w ||
          !bind_kernel_site(s.opcode, 0, {rows * w}, rows * w,
                            {(int32_t)rows, (int32_t)w, 0}, nullptr, &r))
        return false;
      r.may_throw = false;
      break;
    case OP_CATEGORICAL:
      if (s.n_in != 2 || s.in_len[0] != 1 || s.out_len != 1 ||
          !(s.variant & kCategoricalScalarOutcome) ||
          (s.variant & kCategoricalRows) ||
          !bind_kernel_site(OP_CATEGORICAL, s.variant | kCategoricalRows,
                            {rows, rows * w}, per_row ? rows : 1, {}, nullptr,
                            &r))
        return false;
      r.may_throw = s.may_throw;
      break;
    default:
      return false;
  }
  // unit_seed promises one seed of 1 for a scalar result; the rows of a
  // per-row result each have their own.
  r.unit_seed = per_row && s.opcode == OP_CATEGORICAL ? 0 : s.unit_seed;
  r.adjoint_mask = s.adjoint_mask;
  *out = std::move(r);
  return true;
}

void pass_vectorize_for_interp(Module& m, uint32_t fn_idx, PassStats* stats,
                               bool block_loops) {
  vectorize_for_interp(m, fn_idx, stats, block_loops);
}

int pass_lower_elementwise_kernels(Module& m, uint32_t fn_idx) {
  return lower_elementwise_kernels(m, fn_idx);
}
namespace {
// ---------------------------------------------------------------------------
// Unrolling small density loops (fast mode)

void clone_region(Module& m, RegionId src, RegionId dst, DenseValueMap& vmap);
}  // namespace
namespace pass_detail {
// Copies op `oi`: new values for its outputs, new regions (cloned) for its
// regions, and a new site for a kernel call. Inputs map through `vmap`;
// values that it does not map stay as they are. Returns the new op.
OpId clone_op(Module& m, OpId oi, DenseValueMap& vmap) {
  const auto map = [&](ValueId v) { return vmap.get_or(v.v, v); };
  const Op op = m.op(oi);
  vector<ValueId> ins, outs;
  for (int k = 0; k < op.n_in; ++k) ins.push_back(map(m.in(op, k)));
  for (int k = 0; k < op.n_out; ++k) {
    const ValueId y = m.out(op, k);
    const ValueId ny = lp_add_value(m, m.type(y));
    vmap[y.v] = ny;
    outs.push_back(ny);
  }
  uint32_t aux = op.aux;
  if (op.kind == OpKind::CallKernel || op.kind == OpKind::Rng) {
    m.sites.push_back(m.sites[op.aux]);
    aux = (uint32_t)m.sites.size() - 1;
  }
  RegionId first_region{0};
  if (op.n_regions) {
    first_region = RegionId{(uint32_t)m.regions.size()};
    m.regions.resize(m.regions.size() + op.n_regions);
    for (int k = 0; k < op.n_regions; ++k)
      clone_region(m, op.region_id(k), RegionId{first_region.v + (uint32_t)k},
                   vmap);
  }
  const OpId no =
      lp_add_op_vv(m, op.kind, op.sub, ins, outs, aux, op.law, op.flags);
  if (op.n_regions) m.set_op_region(no, first_region, op.n_regions);
  return no;
}
}  // namespace pass_detail
namespace {
// Copies region `src` into the empty region `dst`: new values for its
// arguments and every op's outputs, new regions for nested ops, and a new
// site for each kernel call. Values defined outside `src` stay as they are.
void clone_region(Module& m, RegionId src, RegionId dst, DenseValueMap& vmap) {
  for (ValueId a : m.region(src).args) {
    const ValueId na = lp_add_value(m, m.type(a));
    vmap[a.v] = na;
    m.region(dst).args.push_back(na);
  }
  const vector<OpId> ops = m.region(src).ops;
  for (OpId oi : ops) {
    const OpId no = clone_op(m, oi, vmap);
    m.region(dst).ops.push_back(no);
  }
}

// Trips lo .. hi - 1 of For op `oi`, which has constant bounds, become
// one-trip copies before it, each fed by the one before; the loop itself
// keeps trip hi. pass_dce_and_cleanup then inlines every one-trip loop.
void peel_trips(Module& m, const FnInfo& J, OpId oi, int64_t lo, int64_t hi) {
  const RegionId parent = J.op_region[oi.v];
  const Op orig = m.op(oi);
  const Type tb = m.type(m.in(orig, 0));
  vector<ValueId> carried;
  for (int k = 2; k < orig.n_in; ++k) carried.push_back(m.in(orig, k));
  vector<OpId> before;
  for (int64_t t = lo; t < hi; ++t) {
    const double x = (double)t;
    const ValueId c = lp_emit_const(m, before, tb, &x);
    DenseValueMap vmap;
    const RegionId r{(uint32_t)m.regions.size()};
    m.regions.emplace_back();
    clone_region(m, orig.region_id(0), r, vmap);
    vector<ValueId> ins{c, c};
    ins.insert(ins.end(), carried.begin(), carried.end());
    vector<ValueId> outs;
    for (int k = 0; k < orig.n_out; ++k)
      outs.push_back(lp_add_value(m, m.type(m.out(orig, k))));
    const OpId f = lp_add_op_vv(m, OpKind::For, 0, ins, outs);
    m.set_op_region(f, r, 1);
    before.push_back(f);
    carried = outs;
  }
  const double last = (double)hi;
  const ValueId c = lp_emit_const(m, before, tb, &last);
  vector<ValueId> ins{c, c};
  ins.insert(ins.end(), carried.begin(), carried.end());
  set_ins(m, oi, ins);
  vector<OpId>& pops = m.region(parent).ops;
  pops.insert(pops.begin() + J.op_pos[oi.v], before.begin(), before.end());
}

// A loop of at most this many trips, inside another loop, is unrolled for
// vectorize_loops, when its copies stay within kLoopCost.inner_unroll_bytes.
constexpr int64_t kInnerUnrollTrips = kLoopCost.inner_unroll_max_trips;

// The loops that unroll_inner_loops may unroll, with the outer loop of each.
vector<std::pair<OpId, OpId>> inner_unroll_loops(const Module& m,
                                                 const FnInfo& I) {
  vector<std::pair<OpId, OpId>> loops;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    int64_t lo = 0, hi = 0;
    if (op.kind != OpKind::For || op.law != 0 || op.n_regions != 1 ||
        !for_bounds(m, I, op, &lo, &hi) || hi <= lo ||
        hi - lo + 1 > kInnerUnrollTrips)
      continue;
    const OpId owner = I.region_owner[I.op_region[oi.v].v];
    int64_t olo = 0, ohi = 0;
    if (!owner.valid() || m.op(owner).kind != OpKind::For ||
        !for_bounds(m, I, m.op(owner), &olo, &ohi))
      continue;
    const Region& body = m.region(op, 0);
    if ((size_t)op.n_in != body.args.size() + 1) continue;
    bool ok = true;
    for (OpId x : body.ops) {
      const Op e = m.op(x);
      if (e.n_regions || stateful_kernel(m, e) || e.kind == OpKind::Rng)
        ok = false;
    }
    if (ok && estimated_code_bytes(m, op.region_id(0)) * (hi - lo + 1) <=
                  kLoopCost.inner_unroll_bytes)
      loops.emplace_back(oi, owner);
  }
  return loops;
}

// The outer loops of the loops that unroll_inner_loops may unroll.
std::set<uint32_t> inner_unroll_owners(const Module& m, uint32_t fn_idx) {
  std::set<uint32_t> owners;
  for (const auto& [loop, owner] : inner_unroll_loops(m, analyze(m, fn_idx)))
    owners.insert(owner.v);
  return owners;
}

// Unrolls each For loop with constant bounds and at most kInnerUnrollTrips
// trips whose body holds no region and that is in the body of one of the For
// loops `owners` with constant bounds, such as mu += beta[k] * y[t - k] over
// the K lags of an autoregression. The copies run the body's ops in the loop's
// order, so every value keeps its bits; vectorize_loops can then turn the
// outer loop's trips into lanes. Returns the number of loops unrolled.
int unroll_inner_loops(Module& m, uint32_t fn_idx,
                       const std::set<uint32_t>& owners, PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
  vector<OpId> loops;
  for (const auto& [loop, owner] : inner_unroll_loops(m, I))
    if (owners.count(owner.v)) loops.push_back(loop);
  // Last first: copies go in front of their loop, which moves only the ops
  // after it, so the analysis still places every earlier loop.
  for (auto it = loops.rbegin(); it != loops.rend(); ++it) {
    int64_t lo = 0, hi = 0;
    for_bounds(m, I, m.op(*it), &lo, &hi);
    peel_trips(m, I, *it, lo, hi);
  }
  if (!loops.empty()) pass_dce_and_cleanup(m, fn_idx, stats);
  return (int)loops.size();
}
}  // namespace

// ---------------------------------------------------------------------------
// Dot products of runs

namespace {
int localize_dead_col_carried(Module& m, uint32_t fn_idx);
}  // namespace

int pass_fuse_run_dots(Module& m, uint32_t fn_idx, bool gradient,
                       PassStats* stats) {
  if (is_post_ad_role(m.functions.at(fn_idx).role)) return 0;
  const FnInfo I = analyze(m, fn_idx);
  // Whether region r runs more than once per call: it or an ancestor is a
  // loop body.
  auto repeated = [&](RegionId r) {
    for (int guard = 0; r.valid() && guard < 1 << 20; ++guard) {
      const OpId owner = I.region_owner[r.v];
      if (owner.valid() && is_loop(m.op(owner).kind)) return true;
      r = I.region_parent[r.v];
    }
    return false;
  };
  // A value that the Bwd may read where the Fwd left it: a parameter, or an
  // Arg or Const defined once per call. Nothing overwrites these.
  auto immutable = [&](ValueId v) {
    if (v.v < I.is_param.size() && I.is_param[v.v]) return true;
    const OpId d = I.def(v);
    if (!d.valid() || repeated(I.op_region[d.v])) return false;
    const OpKind dk = m.op(d).kind;
    return dk == OpKind::Arg || dk == OpKind::Const;
  };
  struct Side {
    ValueId v, base, start;
    OpId gather{};       // the Gather that goes
    int32_t offset = 0;  // added to start (a constant run)
  };
  // The run that a Gather `g` of n elements reads, as (base, start,
  // offset): a run Gather; or a Gather at constant ascending contiguous
  // indices c0, c0 + 1, .. that are in range (it cannot throw), of a run
  // Gather that stays (so its check runs) or cannot throw, or of any value.
  auto run_of = [&](OpId g, int64_t n, ValueId* base, ValueId* start,
                    int32_t* offset) {
    const Op gop = m.op(g);
    if (gop.kind != OpKind::Gather || gop.n_in != 2 || gop.n_out != 1)
      return false;
    const ValueId x = m.in(gop, 0), idx = m.in(gop, 1);
    if (!f64(m, x)) return false;
    if (gop.law & kGatherRun) {
      if (m.type(idx).elem != Elem::I32 || len(m, idx) != 1) return false;
      *base = x;
      *start = idx;
      *offset = 0;
      return true;
    }
    if (gop.law != 0 || (gop.flags & kMayThrow) || len(m, idx) != n || n < 1 ||
        m.type(idx).elem != Elem::I32)
      return false;
    const double* c = const_data(m, I, idx);
    if (!c || !(c[0] >= 0) || c[0] + (double)n > (double)len(m, x))
      return false;
    for (int64_t k = 0; k < n; ++k)
      if (c[k] != c[0] + (double)k) return false;
    *base = x;
    *start = ValueId{};
    *offset = (int32_t)c[0];
    // Through a run Gather of x: its base, at its start plus c0.
    const OpId inner = I.def(x);
    if (!inner.valid()) return true;
    const Op iop = m.op(inner);
    if (iop.kind != OpKind::Gather || !(iop.law & kGatherRun) ||
        iop.n_in != 2 || iop.n_out != 1 ||
        ((iop.flags & kMayThrow) && I.n_uses(x) == 1))
      return true;
    const ValueId ib = m.in(iop, 0), is = m.in(iop, 1);
    if (!f64(m, ib) || m.type(is).elem != Elem::I32 || len(m, is) != 1)
      return true;
    *base = ib;
    *start = is;
    return true;
  };
  vector<vector<OpId>> before(m.num_ops());  // op -> new ops
  bool any_before = false;
  vector<uint8_t> drop(m.num_ops(), 0);
  int fused = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::CallKernel ||
        op.sub != (uint16_t)KernelCall::Forward || op.n_in != 2 ||
        op.n_out != 1 || op.n_regions != 0)
      continue;
    const KernelSite& site = m.sites[op.aux];
    if (site.opcode != OP_DOT ||
        (site.variant != 0 && site.variant != kDotEigen) ||
        site.udata != nullptr || site.stateful || site.scratch_len != 0)
      continue;
    const ValueId y = m.out(op, 0);
    const int64_t n = len(m, m.in(op, 0));
    if (len(m, y) != 1 || !f64(m, y) || len(m, m.in(op, 1)) != n ||
        n > (int64_t)UINT32_MAX)
      continue;
    const RegionId r = I.op_region[oi.v];
    Side side[2];
    bool ok = true, any = false;
    for (int k = 0; k < 2 && ok; ++k) {
      Side& sd = side[k];
      sd.v = m.in(op, k);
      sd.base = sd.v;
      const Type& t = m.type(sd.v);
      if (t.elem != Elem::F64) ok = false;
      const OpId g = I.def(sd.v);
      if (!ok || !g.valid() || I.n_uses(sd.v) != 1 || I.op_region[g.v] != r ||
          I.op_pos[g.v] >= I.op_pos[oi.v])
        continue;
      ValueId base, start;
      int32_t offset = 0;
      if (!run_of(g, n, &base, &start, &offset)) continue;
      // The Bwd reads this side's elements when the other side takes an
      // adjoint; it may then read them in the base only if nothing
      // overwrites the base. Otherwise the run stays copied, as before.
      if (gradient && I.act(m.in(op, 1 - k)) && !immutable(base)) continue;
      sd.base = base;
      sd.start = start;
      sd.offset = offset;
      sd.gather = g;
      any = true;
    }
    if (!ok || !any) continue;
    // The runs' checks move to the dot: nothing that may throw or has an
    // effect may lie between the first of them and the dot.
    uint32_t first = I.op_pos[oi.v];
    for (const Side& sd : side)
      if (sd.gather.valid()) first = std::min(first, I.op_pos[sd.gather.v]);
    const vector<OpId>& rops = m.region(r).ops;
    for (uint32_t pos = first; pos < I.op_pos[oi.v] && ok; ++pos) {
      const OpId q = rops[pos];
      if (q == side[0].gather || q == side[1].gather) continue;
      const Op qo = m.op(q);
      if (op_is_pinned(qo) || qo.n_regions != 0) ok = false;
    }
    if (!ok) continue;
    // a is the run checked first, as the Gathers ran.
    if (side[1].gather.valid() &&
        (!side[0].gather.valid() ||
         I.op_pos[side[1].gather.v] < I.op_pos[side[0].gather.v]))
      std::swap(side[0], side[1]);
    uint8_t flags = 0;
    for (Side& sd : side) {
      if (sd.gather.valid()) {
        flags |= (uint8_t)(m.op(sd.gather).flags & kMayThrow);
        drop[sd.gather.v] = 1;
      }
      if (sd.start.valid() && sd.offset == 0) continue;
      const double at = (double)sd.offset;
      const auto c = lp_new_const(m, Type::scalar(Elem::I32), &at);
      if (oi.v >= before.size()) before.resize(oi.v + 1);
      before[oi.v].push_back(c.first);
      any_before = true;
      if (!sd.start.valid()) {
        sd.start = c.second;
        continue;
      }
      // The run of a run: the inner start plus the offset, which the inner
      // Gather's check keeps in int range.
      const ValueId sum = lp_add_value(m, Type::scalar(Elem::I32));
      before[oi.v].push_back(lp_add_op(m, OpKind::Binary,
                                       (uint16_t)BinaryOp::IAdd,
                                       {sd.start, c.second}, {sum}));
      any_before = true;
      sd.start = sum;
    }
    Op rw = m.op(oi);
    rw.kind = OpKind::DotRun;
    rw.sub = site.variant;
    rw.law = 0;
    rw.flags = flags;
    rw.aux = (uint32_t)n;
    m.replace_op(oi, rw);
    set_ins(m, oi, {side[0].base, side[0].start, side[1].base, side[1].start});
    ++fused;
  }
  if (!fused) return 0;
  drop.resize(m.num_ops(), 0);
  drop_ops(m, fn_idx, drop);
  if (any_before) {
    vector<RegionId> regions;
    walk_regions(m, m.functions[fn_idx].body,
                 [&](RegionId r) { regions.push_back(r); });
    for (RegionId r : regions) {
      vector<OpId> ops;
      for (OpId oi : m.region(r).ops) {
        if (oi.v < before.size() && !before[oi.v].empty())
          ops.insert(ops.end(), before[oi.v].begin(), before[oi.v].end());
        ops.push_back(oi);
      }
      m.region(r).ops = std::move(ops);
    }
  }
  if (stats) stats->dots_fused += fused;
  return fused;
}

namespace {
#if defined(__clang__)
#define LC_COLD_SIZE __attribute__((minsize))
#define LC_NOINLINE_SIZE __attribute__((noinline, minsize))
#else
#define LC_COLD_SIZE
#define LC_NOINLINE_SIZE [[gnu::noinline]]
#endif

struct ColCtx {
  const Module* m;
  const FnInfo* I;
  ValueId iv;
  int64_t for_lo, for_hi, N;
  int64_t R = 0;
  uint8_t base_mode = 0;  // 0=unset, 1=iv (0-based), 2=iv-1 (1-based)
};

// Keep small IR queries out-of-line so pass code size stays compact.
LC_NOINLINE_SIZE int64_t lc_len(const Module& m, ValueId v) {
  const Type& t = m.type(v);
  int64_t n = 1;
  for (uint8_t i = 0; i < t.rank; ++i) n *= t.dims[i];
  return n;
}

LC_NOINLINE_SIZE bool lc_def_op(const Module& m, const FnInfo& I, ValueId v,
                                Op* out) {
  const OpId d = I.def(v);
  if (!d.valid()) return false;
  *out = m.op(d);
  return true;
}

LC_NOINLINE_SIZE bool lc_def_bin(const Module& m, const FnInfo& I, ValueId v,
                                 BinaryOp bop, Op* out) {
  return lc_def_op(m, I, v, out) && out->kind == OpKind::Binary &&
         (BinaryOp)out->sub == bop && out->n_in == 2;
}

LC_NOINLINE_SIZE ValueId lc_unwrap_copy(const Module& m, const FnInfo& I,
                                        ValueId v) {
  Op op;
  for (int i = 0; i < 8 && lc_def_op(m, I, v, &op); ++i) {
    if (op.kind != OpKind::Copy || op.n_in != 1) break;
    v = m.in(op, 0);
  }
  return v;
}

LC_NOINLINE_SIZE bool lc_exact_int(const Module& m, const FnInfo& I, ValueId v,
                                   int64_t* out) {
  const double* c = const_data(m, I, lc_unwrap_copy(m, I, v));
  if (!c) return false;
  const double d = c[0];
  if (!std::isfinite(d) || std::floor(d) != d || std::fabs(d) > 1e9)
    return false;
  *out = (int64_t)d;
  return true;
}

LC_NOINLINE_SIZE bool lc_is_sub_one(const Module& m, const FnInfo& I, ValueId v,
                                    ValueId* lhs) {
  Op op;
  int64_t one = 0;
  if (!lc_def_bin(m, I, v, BinaryOp::ISub, &op) ||
      !lc_exact_int(m, I, m.in(op, 1), &one) || one != 1)
    return false;
  *lhs = lc_unwrap_copy(m, I, m.in(op, 0));
  return true;
}

LC_COLD_SIZE bool lc_match_col_off(ColCtx& c, ValueId v) {
  Op op;
  if (!lc_def_bin(*c.m, *c.I, lc_unwrap_copy(*c.m, *c.I, v), BinaryOp::IMul,
                  &op))
    return false;
  for (int side = 0; side < 2; ++side) {
    int64_t R = 0;
    if (!lc_exact_int(*c.m, *c.I, c.m->in(op, 1 - side), &R) || R <= 0 ||
        R >= c.N || (c.N % R) != 0 || (c.R > 0 && R != c.R))
      continue;
    const int64_t max_c = c.N / R;
    const ValueId bv = lc_unwrap_copy(*c.m, *c.I, c.m->in(op, side));
    ValueId lhs;
    Op lop;
    uint8_t bm = 0;
    if (bv == c.iv) {
      if (c.for_lo >= 0 && c.for_hi < max_c) bm = 1;
    } else if (lc_is_sub_one(*c.m, *c.I, bv, &lhs)) {
      if (lhs == c.iv) {
        if (c.for_lo >= 1 && c.for_hi <= max_c) bm = 2;
      } else if (lc_def_op(*c.m, *c.I, lhs, &lop) &&
                 lop.kind == OpKind::CheckIndex && lop.n_in == 1 &&
                 lc_unwrap_copy(*c.m, *c.I, c.m->in(lop, 0)) == c.iv &&
                 (int64_t)lop.aux >= 1 && (int64_t)lop.aux <= max_c) {
        bm = 2;
      }
    }
    if (!bm || (c.base_mode && bm != c.base_mode)) continue;
    c.R = R;
    c.base_mode = bm;
    return true;
  }
  return false;
}

LC_COLD_SIZE bool lc_row_range(const Module& m, const FnInfo& I, ValueId v,
                               int64_t R, int64_t* lo, int64_t* hi, int depth) {
  v = lc_unwrap_copy(m, I, v);
  if (depth > 8 || m.type(v).elem != Elem::I32 || lc_len(m, v) != 1)
    return false;
  int64_t k = 0;
  if (lc_exact_int(m, I, v, &k)) {
    *lo = *hi = k;
    return true;
  }
  ValueId lhs;
  Op op;
  if (lc_is_sub_one(m, I, v, &lhs) && lc_def_op(m, I, lhs, &op) &&
      op.kind == OpKind::CheckIndex && (int64_t)op.aux >= 1 &&
      (int64_t)op.aux <= R) {
    *lo = 0;
    *hi = (int64_t)op.aux - 1;
    return true;
  }
  if (!lc_def_op(m, I, v, &op) || op.kind != OpKind::Binary || op.n_in != 2)
    return false;
  const BinaryOp bop = (BinaryOp)op.sub;
  if (bop != BinaryOp::IAdd && bop != BinaryOp::ISub) return false;
  int64_t la = 0, ha = 0, lb = 0, hb = 0;
  if (!lc_row_range(m, I, m.in(op, 0), R, &la, &ha, depth + 1) ||
      !lc_row_range(m, I, m.in(op, 1), R, &lb, &hb, depth + 1))
    return false;
  *lo = bop == BinaryOp::IAdd ? la + lb : la - hb;
  *hi = bop == BinaryOp::IAdd ? ha + hb : ha - lb;
  return *lo > -(1LL << 29) && *lo < (1LL << 29) && *hi > -(1LL << 29) &&
         *hi < (1LL << 29);
}

LC_COLD_SIZE bool lc_match_col_idx(ColCtx& c, ValueId idx, int64_t width,
                                   ValueId* out_r, bool* need_zero) {
  idx = lc_unwrap_copy(*c.m, *c.I, idx);
  if (c.m->type(idx).elem != Elem::I32 || lc_len(*c.m, idx) != 1 || width < 1)
    return false;
  ColCtx trial = c;
  if (lc_match_col_off(trial, idx) && width <= trial.R) {
    c = trial;
    *out_r = ValueId{};
    *need_zero = true;
    return true;
  }
  Op op;
  if (!lc_def_bin(*c.m, *c.I, idx, BinaryOp::IAdd, &op)) return false;
  for (int side = 0; side < 2; ++side) {
    trial = c;
    if (!lc_match_col_off(trial, c.m->in(op, side))) continue;
    int64_t lo = 0, hi = 0;
    const ValueId rv = c.m->in(op, 1 - side);
    if (lc_row_range(*c.m, *c.I, rv, trial.R, &lo, &hi, 0) && lo >= 0 &&
        hi + width <= trial.R) {
      c = trial;
      *out_r = rv;
      *need_zero = false;
      return true;
    }
  }
  return false;
}

LC_NOINLINE_SIZE std::pair<OpId, ValueId> lc_emit_fill(Module& m, int64_t R,
                                                       double fill) {
  std::vector<double> vals((size_t)R, fill);
  return lp_new_const(m, Type::vec((int32_t)R), vals.data());
}

LC_COLD_SIZE bool lc_is_uniform_const(const Module& m, const FnInfo& I,
                                      ValueId init_v, int64_t N, uint64_t* fb,
                                      double* fill) {
  const double* p = const_data(m, I, init_v);
  if (!p) return false;
  std::memcpy(fb, p, sizeof(double));
  for (int64_t i = 1; i < N; ++i) {
    uint64_t bi = 0;
    std::memcpy(&bi, p + i, sizeof(double));
    if (bi != *fb) return false;
  }
  *fill = p[0];
  return true;
}

struct LcWork {
  std::vector<int> fn_uses, seen;
  std::vector<ValueId> chain;
  std::vector<uint32_t> edits;  // triples: op.v, r.v, idx|(val+1)<<4|nz<<8
  std::vector<OpId> pre_ops;
};

LC_NOINLINE_SIZE bool lc_check_body_op(Module& m, ColCtx& ctx, OpId uoi,
                                       int slot, ValueId arg_v, LcWork& wb) {
  const Op uop = m.op(uoi);
  if (uop.kind == OpKind::Yield) {
    if (slot >= uop.n_in || wb.seen[m.in(uop, slot).v] < 0) return false;
    for (int q = 0; q < uop.n_in; ++q) {
      const ValueId uv = m.in(uop, q);
      if (wb.seen[uv.v] >= 0) {
        if (q != slot) return false;
        wb.seen[uv.v]++;
      }
    }
    return true;
  }
  int hits = 0, bp = -1, ip = -1;
  for (int q = 0; q < uop.n_in; ++q) hits += (wb.seen[m.in(uop, q).v] >= 0);
  if (!hits) return true;
  if (hits != 1) return false;
  int64_t w = 0;
  if (uop.kind == OpKind::DotRun && uop.n_in == 4 && uop.n_out == 1) {
    bp = wb.seen[m.in(uop, 0).v] >= 0 ? 0
                                      : (wb.seen[m.in(uop, 2).v] >= 0 ? 2 : -1);
    ip = bp + 1;
    w = (int64_t)uop.aux;
  } else if (wb.seen[m.in(uop, 0).v] >= 0 && uop.n_out == 1) {
    bp = 0;
    ip = 1;
    if (uop.kind == OpKind::Extract && uop.n_in == 2)
      w = 1;
    else if (uop.kind == OpKind::Gather && uop.n_in == 2 &&
             ((uop.law & kGatherRun) ||
              (uop.law == 0 && lc_len(m, m.out(uop, 0)) == 1 &&
               m.type(m.in(uop, 1)).elem == Elem::I32)))
      w = lc_len(m, m.out(uop, 0));
    else if (uop.kind == OpKind::Insert && uop.n_in == 3 &&
             !(uop.law & (kInsertSaveOld | kInsertSkipBase)))
      w = (uop.law & kInsertRun) ? lc_len(m, m.in(uop, 2)) : 1;
  }
  if (bp < 0 || w < 1) return false;
  ValueId rv;
  bool nz = false;
  if (!lc_match_col_idx(ctx, m.in(uop, ip), w, &rv, &nz)) return false;
  const ValueId bv = m.in(uop, bp);
  wb.seen[bv.v]++;
  if (uop.kind == OpKind::Insert) {
    const ValueId out = m.out(uop, 0);
    if (wb.seen[out.v] < 0) {
      wb.seen[out.v] = 0;
      wb.chain.push_back(out);
    }
  }
  const uint32_t vp = bv == arg_v ? (uint32_t)(bp + 1) : 0u;
  wb.edits.push_back(uoi.v);
  wb.edits.push_back(rv.v);
  wb.edits.push_back((uint32_t)ip | (vp << 4) | (nz ? 256u : 0u));
  return true;
}

// When a For loop carries a uniform constant flat vector of length N = R * C
// whose result is dead outside the loop, and every access inside the loop body
// targets column col(iv) * R + r with 0 <= r and r + width <= R (where col(iv)
// is consistently iv or iv - 1), localize it to a loop-local constant vector[R]
// and drop the carried slot.
LC_NOINLINE_SIZE int localize_dead_col_carried(Module& m, uint32_t fn_idx) {
  if (is_post_ad_role(m.functions[fn_idx].role)) return 0;
  const FnInfo I = analyze(m, fn_idx);

  int localized = 0;
  LcWork wb;

  for (OpId foi : I.ops) {
    const Op fo = m.op(foi);
    if (fo.kind != OpKind::For || (fo.law & (kForReverse | kLoopPushTrip)) ||
        fo.n_regions != 1 || fo.n_out < 1 || fo.n_in != fo.n_out + 2)
      continue;
    const RegionId body_r = fo.region_id(0);
    const int n_out = fo.n_out;
    if ((int)m.region(body_r).args.size() != n_out + 1 ||
        m.region(body_r).ops.empty())
      continue;
    const OpId yield_oi = m.region(body_r).ops.back();
    const Op yop = m.op(yield_oi);
    if (yop.kind != OpKind::Yield || yop.n_in != n_out) continue;
    const ValueId iv = m.region(body_r).args[0];
    int64_t for_lo = 0, for_hi = -1;
    if (!for_bounds(m, I, fo, &for_lo, &for_hi) || for_hi < for_lo) continue;

    if (wb.fn_uses.empty()) {
      wb.fn_uses.assign(m.types.size(), 0);
      for (OpId uoi : I.ops) {
        const Op uop = m.op(uoi);
        for (int q = 0; q < uop.n_in; ++q) {
          const uint32_t vv = m.in(uop, q).v;
          if (vv < wb.fn_uses.size()) wb.fn_uses[vv]++;
        }
      }
      wb.seen.assign(m.types.size(), -1);
    }

    wb.pre_ops.clear();
    ValueId zero_i32{}, last_fv{};
    int64_t last_R = -1;
    uint64_t last_fb = 0;
    bool any_drop = false;

    for (int k = 0; k < n_out; ++k) {
      const Op fo_k = m.op(foi);
      const ValueId out_v = m.out(fo_k, k);
      if (wb.fn_uses[out_v.v] != 0) continue;
      const ValueId init_v = m.in(fo_k, k + 2);
      const Type& it = m.type(init_v);
      if (it.elem != Elem::F64 || it.rank != 1) continue;
      const int64_t N = lc_len(m, init_v);
      uint64_t fb = 0;
      double fill = 0.0;
      if (N < 2 || !lc_is_uniform_const(m, I, init_v, N, &fb, &fill)) continue;

      const ValueId arg_v = m.region(body_r).args[(size_t)k + 1];
      wb.chain.assign(1, arg_v);
      wb.seen[arg_v.v] = 0;
      ColCtx ctx{&m, &I, iv, for_lo, for_hi, N};
      wb.edits.clear();
      bool ok = true;
      for (OpId uoi : m.region(body_r).ops) {
        if (!lc_check_body_op(m, ctx, uoi, k, arg_v, wb)) {
          ok = false;
          break;
        }
      }
      ok = ok && ctx.R > 0 && ctx.R < N && (N % ctx.R) == 0;
      for (ValueId cv : wb.chain) {
        if (ok && wb.seen[cv.v] != wb.fn_uses[cv.v]) ok = false;
        wb.seen[cv.v] = -1;
      }
      if (!ok) continue;

      if (!last_fv.valid() || last_R != ctx.R || last_fb != fb) {
        const auto c = lc_emit_fill(m, ctx.R, fill);
        wb.pre_ops.push_back(c.first);
        last_fv = c.second;
        last_R = ctx.R;
        last_fb = fb;
        wb.seen.resize(m.types.size(), -1);
        wb.fn_uses.resize(m.types.size(), 0);
      }
      const Type rt = Type::vec((int32_t)ctx.R);
      for (ValueId cv : wb.chain) m.types[cv.v] = rt;
      for (size_t i = 0; i < wb.edits.size(); i += 3) {
        const Op uop = m.op(OpId{wb.edits[i]});
        const uint32_t meta = wb.edits[i + 2];
        const uint32_t vp = (meta >> 4) & 0xfu;
        if (vp) m.operands[uop.first_in + vp - 1] = last_fv;
        ValueId idx_v{wb.edits[i + 1]};
        if (meta & 256u) {
          if (!zero_i32.valid()) {
            const double z = 0.0;
            const auto c = lp_new_const(m, Type::scalar(Elem::I32), &z);
            wb.pre_ops.push_back(c.first);
            zero_i32 = c.second;
            wb.seen.resize(m.types.size(), -1);
            wb.fn_uses.resize(m.types.size(), 0);
          }
          idx_v = zero_i32;
        }
        m.operands[uop.first_in + (meta & 0xfu)] = idx_v;
      }
      wb.seen[out_v.v] = -2;
      any_drop = true;
      ++localized;
    }
    if (!any_drop) continue;

    // Compact carried slots in place.
    const Op fc = m.op(foi);
    const Op yc = m.op(yield_oi);
    auto& bargs = m.region(body_r).args;
    int w = 0;
    for (int k = 0; k < n_out; ++k) {
      const ValueId ov = m.operands[fc.first_out + k];
      if (wb.seen[ov.v] == -2) {
        wb.seen[ov.v] = -1;
        continue;
      }
      m.operands[fc.first_in + 2 + w] = m.operands[fc.first_in + 2 + k];
      m.operands[fc.first_out + w] = ov;
      bargs[(size_t)w + 1] = bargs[(size_t)k + 1];
      m.operands[yc.first_in + w] = m.operands[yc.first_in + k];
      ++w;
    }
    m.set_op_inputs(foi, fc.first_in, (uint16_t)(w + 2));
    m.set_op_outputs(foi, fc.first_out, (uint16_t)w);
    bargs.resize((size_t)w + 1);
    m.set_op_inputs(yield_oi, yc.first_in, (uint16_t)w);

    auto& pops = m.region(I.op_region[foi.v]).ops;
    const size_t n_old = pops.size(), n_pre = wb.pre_ops.size();
    for (size_t i = 0; i < n_old; ++i) {
      if (pops[i] != foi) continue;
      pops.resize(n_old + n_pre);
      for (size_t j = n_old; j-- > i;) pops[j + n_pre] = pops[j];
      for (size_t j = 0; j < n_pre; ++j) pops[i + j] = wb.pre_ops[j];
      break;
    }
  }
  return localized;
}
}  // namespace
namespace {
// ---------------------------------------------------------------------------
// Loop unswitching

// A loop body larger than kLoopCost.unswitch_max_loop_bytes is not copied.
constexpr int kUnswitchMaxRounds = 16;

// One round: every For whose body holds, at its top level, an If or a
// Select on a condition that the loop does not define becomes If(c) { the
// loop with c true } else { the loop with c false }. Each copy reads a
// constant in place of c, so the cleanup that follows folds the branch or
// the select in it, and the arm that the copy does not take is dead: a
// Select's two arms otherwise both run on every trip. Inner loops go first.
// Returns the number of loops unswitched.
int unswitch_round(Module& m, uint32_t fn_idx, int64_t* budget) {
  int n = 0;
  // A copy's condition is a constant defined outside the loop; it is folded,
  // not unswitched again.
  DenseBitSet consts;
  walk_region(m, m.functions[fn_idx].body, [&](OpId oi, RegionId) {
    const Op x = m.op(oi);
    if (x.kind == OpKind::Const && x.n_out == 1) consts.insert(m.out(x, 0).v);
  });
  const auto try_loop = [&](OpId li) -> OpId {
    const Op loop = m.op(li);
    if (loop.kind != OpKind::For ||
        (loop.law & (kForReverse | kLoopPushTrip)) || loop.n_regions != 1)
      return OpId{};
    const RegionId body = loop.region_id(0);
    DenseBitSet inside;
    walk_regions(m, body, [&](RegionId r) {
      for (ValueId a : m.region(r).args) inside.insert(a.v);
      for (OpId oi : m.region(r).ops) {
        const Op x = m.op(oi);
        for (int j = 0; j < x.n_out; ++j) inside.insert(m.out(x, j).v);
      }
    });
    ValueId cond{kNone};
    for (OpId oi : m.region(body).ops) {
      const Op x = m.op(oi);
      const bool branch = x.kind == OpKind::If && x.n_regions == 2;
      const bool select = x.kind == OpKind::Select && x.n_in == 3;
      if ((!branch && !select) || x.n_in < 1) continue;
      const ValueId c = m.in(x, 0);
      if (!inside.count(c.v) && !consts.count(c.v) && len(m, c) == 1 &&
          m.type(c).elem == Elem::I1) {
        cond = c;
        break;
      }
    }
    if (cond.v == kNone) return OpId{};
    const int64_t body_bytes =
        estimated_code_bytes(m, body) + estimated_op_bytes(m, loop);
    if (body_bytes > kLoopCost.unswitch_max_loop_bytes ||
        2 * body_bytes > *budget)
      return OpId{};
    *budget -= 2 * body_bytes;
    const RegionId arms{(uint32_t)m.regions.size()};
    m.regions.resize(m.regions.size() + 2);
    vector<ValueId> loop_outs = outs_of(m, loop);
    for (uint32_t arm = 0; arm < 2; ++arm) {
      const double x = arm == 0 ? 1.0 : 0.0;
      const auto [cop, c] = lp_new_const(m, m.type(cond), &x);
      DenseValueMap vmap;
      vmap.set(cond.v, c);
      const OpId copy = clone_op(m, li, vmap);
      vector<ValueId> ys;
      for (ValueId y : loop_outs) ys.push_back(vmap.at(y.v));
      const OpId yield = lp_add_op_vi(m, OpKind::Yield, 0, ys, {});
      m.region(RegionId{arms.v + arm}).ops = {cop, copy, yield};
    }
    vector<ValueId> outs;
    for (ValueId y : loop_outs) outs.push_back(lp_add_value(m, m.type(y)));
    const OpId branch = lp_add_op_iv(m, OpKind::If, 0, {cond}, outs);
    m.set_op_region(branch, arms, 2);
    // At once: a loop around this one may be copied later in this round,
    // and its copies must read the If's results.
    Remap rm;
    for (size_t k = 0; k < outs.size(); ++k) rm.set(loop_outs[k], outs[k]);
    apply_remap(m, fn_idx, rm);
    ++n;
    return branch;
  };
  auto region = [&](auto&& self, RegionId r) -> void {
    const vector<OpId> ops = m.region(r).ops;
    vector<OpId> out;
    out.reserve(ops.size());
    for (OpId oi : ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      const OpId branch = try_loop(oi);
      out.push_back(branch.valid() ? branch : oi);
    }
    m.region(r).ops = std::move(out);
  };
  region(region, m.functions[fn_idx].body);
  return n;
}
}  // namespace

int pass_unswitch_loops(Module& m, uint32_t fn_idx, const PassOptions& opt,
                        PassStats* stats) {
  int64_t budget = kLoopCost.unswitch_budget_bytes;
  int total = 0;
  for (int round = 0; round < kUnswitchMaxRounds; ++round) {
    const int n = unswitch_round(m, fn_idx, &budget);
    if (!n) break;
    total += n;
    // One light step per round: fold the branch in each copy, then its
    // flags (an inlined function's early returns), and let LICM move the
    // conditions that they decided out of the loop for the next round. A
    // chain of early returns takes one round per return, so the full
    // cleanup, which costs several times as much, runs once at the end.
    AnalysisCache C(m, fn_idx);
    C.changed(fold_control(m, fn_idx, C, stats));
    copy_propagate(m, fn_idx, C);
    if (opt.const_fold) {
      C.changed(algebraic_identities(m, fn_idx, C, opt, stats));
      C.changed(fold_constants(m, fn_idx, C, opt, stats));
    }
    if (opt.licm) {
      const int up = C.changed(run_licm(m, fn_idx, C));
      if (stats) stats->licm_hoisted += up;
    }
    const int dead = dead_code(m, fn_idx, C);
    if (stats) stats->ops_removed += dead;
  }
  if (total) {
    pass_dce_and_cleanup(m, fn_idx, stats);
    if (opt.const_fold || opt.licm)
      pass_const_fold_and_licm(m, fn_idx, opt, stats);
    pass_dce_and_cleanup(m, fn_idx, stats);
  }
  if (stats) stats->loops_unswitched += total;
  return total;
}
namespace pass_detail {
// An If whose two branches hold nothing but their Yields, of values from
// outside the If or of constants that the branch defines, chooses between
// those values: each of its outputs becomes a Select of the condition and
// the two yielded values, and the constants move before it. Nothing is
// computed in either branch, so nothing can throw or differ, and the
// adjoint of an output reaches the chosen value as the If's would. A loop
// body that holds such Ifs (lowering emits one for c ? a : b, and c ? a :
// 0.0 materializes the 0.0 in its branch) then runs without a branch per
// trip. Every mode.
// Converts pure, non-throwing, side-effect-free If regions whose branches hold
// only constants or small adjoint-safe scalar arithmetic into Select ops so
// loop bodies become branch-free for kForBlock / SIMD lowering. Never hoists
// Reject, FatalError, CastOp::ToI32, IDiv/IMod, kMayThrow, or unguarded
// log/sqrt/div/pow/erfc ops, and preserves 0 * inf != NaN adjoint safety by
// allowing non-unit-partial FP ops only on finite constants or inactive data.
int ifs_to_selects(Module& m, uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx);
  constexpr size_t kMaxBranchOps = 8;
  const auto is_safe_pure_op = [&](OpId roi) -> bool {
    const Op x = m.op(roi);
    if (x.n_regions != 0 || (x.flags & (kEffect | kMayThrow)) != 0)
      return false;
    if (x.kind == OpKind::Const) return true;
    if (x.n_out != 1 || len(m, m.out(x, 0)) != 1) return false;
    for (int k = 0; k < x.n_in; ++k)
      if (len(m, m.in(x, k)) != 1) return false;
    const bool all_data = [&]() {
      for (int k = 0; k < x.n_in; ++k)
        if (m.type(m.in(x, k)).flags & kStaticVar) return false;
      return true;
    }();
    switch (x.kind) {
      case OpKind::Cmp:
        return x.n_in == 2 && x.sub <= (uint16_t)CmpOp::Ne;
      case OpKind::Select:
        return x.n_in == 3;
      case OpKind::Cast: {
        const auto cop = (CastOp)x.sub;
        return x.n_in == 1 && (cop == CastOp::ToF64 || cop == CastOp::ToI1);
      }
      case OpKind::Unary: {
        const auto uop = (UnaryOp)x.sub;
        if (x.n_in != 1) return false;
        switch (uop) {
          case UnaryOp::Neg:
          case UnaryOp::INeg:
          case UnaryOp::Not:
          case UnaryOp::IAbs:
          case UnaryOp::Floor:
          case UnaryOp::Ceil:
          case UnaryOp::Trunc:
          case UnaryOp::Round:
            return true;
          case UnaryOp::Square:
          case UnaryOp::Fabs:
            return all_data;
          default:
            return false;
        }
      }
      case OpKind::Binary: {
        const auto bop = (BinaryOp)x.sub;
        if (x.n_in != 2) return false;
        switch (bop) {
          case BinaryOp::Add:
          case BinaryOp::Sub:
          case BinaryOp::IAdd:
          case BinaryOp::ISub:
          case BinaryOp::IMul:
          case BinaryOp::And:
          case BinaryOp::Or:
            return true;
          case BinaryOp::Mul:
            return all_data;
          case BinaryOp::Fmax:
          case BinaryOp::Fmin:
            return all_data;
          default:
            return false;
        }
      }
      default:
        return false;
    }
  };
  int done = 0;
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::If || op.n_regions != 2 || op.n_in != 1 ||
        op.n_out == 0 || (op.flags & kEffect))
      continue;
    const Region& t = m.region(op, 0);
    const Region& e = m.region(op, 1);
    const auto safe_then_yield = [&](const Region& r) {
      if (r.ops.empty() || !r.args.empty() || r.ops.size() - 1 > kMaxBranchOps)
        return false;
      for (size_t i = 0; i + 1 < r.ops.size(); ++i)
        if (!is_safe_pure_op(r.ops[i])) return false;
      return true;
    };
    if (!safe_then_yield(t) || !safe_then_yield(e) ||
        t.ops.size() + e.ops.size() - 2 > 12 ||
        m.type(m.in(op, 0)).elem != Elem::I1 || len(m, m.in(op, 0)) != 1)
      continue;
    const Op ty = m.op(t.ops.back());
    const Op ey = m.op(e.ops.back());
    if (ty.kind != OpKind::Yield || ey.kind != OpKind::Yield ||
        ty.n_in != op.n_out || ey.n_in != op.n_out)
      continue;
    bool ok = true;
    for (int k = 0; ok && k < op.n_out; ++k) {
      const Type yt = m.type(m.out(op, k));
      for (const Op* br : {&ty, &ey}) {
        const Type vt = m.type(m.in(*br, k));
        ok = ok && vt.elem == yt.elem && vt.rank == yt.rank &&
             vt.size() == yt.size();
      }
    }
    if (!ok) continue;
    // The branches' pure ops, then one Select per output, in place of the If.
    vector<OpId> sel;
    for (RegionId br : {op.region_id(0), op.region_id(1)}) {
      vector<OpId>& bops = m.region(br).ops;
      sel.insert(sel.end(), bops.begin(), bops.end() - 1);
      bops.erase(bops.begin(), bops.end() - 1);
    }
    for (int k = 0; k < op.n_out; ++k)
      sel.push_back(lp_add_op(m, OpKind::Select, 0,
                              {m.in(op, 0), m.in(ty, k), m.in(ey, k)},
                              {m.out(op, k)}));
    vector<OpId>& ops = m.region(I.op_region[oi.v]).ops;
    const auto at = std::find(ops.begin(), ops.end(), oi);
    const auto pos = at - ops.begin();
    ops.erase(at);
    ops.insert(ops.begin() + pos, sel.begin(), sel.end());
    ++done;
  }
  return done;
}
}  // namespace pass_detail
namespace {
// The constant flat positions that Gather or Extract `op` reads from its
// input 0, each in range; false when they are not all known.
bool const_read_positions(const Module& m, const FnInfo& I, const Op& op,
                          std::set<int64_t>* pos) {
  const Type& t = m.type(m.in(op, 0));
  if (op.kind == OpKind::Extract) {
    const int64_t k = const_flat_index(m, I, op, 1, op.n_in - 1, t);
    if (k < 0) return false;
    pos->insert(k);
    return true;
  }
  if (op.kind != OpKind::Gather || op.n_in != 2) return false;
  const ValueId idx = m.in(op, 1);
  const double* p = const_data(m, I, idx);
  if (!p) return false;
  if (op.law == kGatherRun) {
    const int64_t n = len(m, m.out(op, 0));
    const auto at = narrow<int64_t>(p[0]);
    if (len(m, idx) != 1 || !at || *at < 0 || *at + n > (int64_t)t.size())
      return false;
    for (int64_t k = 0; k < n; ++k) pos->insert(*at + k);
    return true;
  }
  if (op.law != 0) return false;
  for (int64_t k = 0; k < len(m, idx); ++k) {
    const auto at = narrow<int64_t>(p[k]);
    if (!at || *at < 0 || *at >= (int64_t)t.size()) return false;
    pos->insert(*at);
  }
  return true;
}

// Whether every partial of op's pullback is a constant +-1 (or the op moves
// values without arithmetic), so that a zero seed pulls back as zeros only,
// whatever the operands hold.
bool unit_partials(const Op& op) {
  switch (op.kind) {
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::Copy:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
      return true;
    case OpKind::Reduce:
      return (ReduceOp)op.sub == ReduceOp::Sum;
    case OpKind::Binary:
      return (BinaryOp)op.sub == BinaryOp::Add ||
             (BinaryOp)op.sub == BinaryOp::Sub;
    case OpKind::Unary:
      return (UnaryOp)op.sub == UnaryOp::Neg;
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::ScatterAdd:
    case OpKind::CallKernel:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::Rng:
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
    case OpKind::CheckIndex:
    case OpKind::DotRun:
    case OpKind::CustomVjp:
    case OpKind::Count_:
      return false;
  }
  return false;
}
}  // namespace
namespace pass_detail {
// A For loop whose trips all compute the same values runs
// one trip. Conditions, on a body without regions:
//  - every op is pure (no effect, Rng, tape or stateful kernel) and none
//    reads the induction variable;
//  - every op with an active result has unit partials (unit_partials);
//  - each carried value is yielded as a chain of single-element Inserts at
//    constant flat positions W into the body's argument, each version read
//    only by the next Insert (or the Yield);
//  - every other read of a carried argument is a Gather or Extract at
//    constant positions R with R and W disjoint.
// Values: let x0 be the initial values and x_t the values after trip t.
// Trip t reads x_{t-1} only outside W, where every trip leaves x0's
// elements, and otherwise only loop invariants; so every trip computes the
// same values, throws (or not) as trip 1 does, and writes the same elements
// at W: x_t = x_1 for t >= 1. Keeping trip 1 keeps every value and error.
// Adjoints: the values that trips 2..n compute are overwritten unread, so
// the loop's reverse sweep seeds trip n with the real adjoint (as the kept
// trip is seeded) and trips n-1..1 with +0 (InsertPull leaves +0 behind).
// Through unit partials a +0 seed pulls back as +-0 terms, never NaN (a
// partial that could be infinite, as sqrt's at 0, is why the body admits
// no other active op: 0 * inf would turn the loop's adjoint into NaN). The
// collapsed loop omits those +-0 terms. Adding +-0 to a cell leaves it
// unchanged, except that -0 + +0 is +0; a cell holds -0 only after an
// AdjMode::Assign of -0, since sums that start from +0 never give -0. So
// the gradient keeps its bits except that a component the loop would
// give as +0 may come out as -0. The two compare equal and the default
// tier allows it.
namespace {
#if defined(__GNUC__) || defined(__clang__)
#define STANLI_LOOP_NOINLINE __attribute__((noinline))
#else
#define STANLI_LOOP_NOINLINE
#endif

// Symmetric exponential covariance fill kernel:
//   K[i, i] = diag_val
//   K[i, j] = K[j, i] = sq_alpha * exp(-sq_rho * f(x[i, j]))   (i < j)
// where f(u) = u (idata[1] == 0) or u * u (idata[1] == 1).
// in[0] = x (N*N), in[1] = sq_alpha (1), in[2] = sq_rho (1), in[3] = diag (1).
void sym_cov_exp_fwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  const bool is_sq = ctx.idata[1] != 0;
  const double* x = ctx.in[0].data;
  const double a = ctx.in[1].data[0];
  const double neg_rho = -ctx.in[2].data[0];
  const double diag = ctx.in[3].data[0];
  double* k = ctx.out.data;
  for (int64_t j = 0; j < n; ++j) {
    const double* xcol = x + j * n;
    double* kcol = k + j * n;
    for (int64_t i = 0; i < j; ++i) {
      const double xi = xcol[i];
      const double d = is_sq ? xi * xi : xi;
      const double v = a * std::exp(neg_rho * d);
      kcol[i] = v;
      k[j + i * n] = v;
    }
    kcol[j] = diag;
  }
}

void sym_cov_exp_bwd(KernelCtx& ctx) {
  const int64_t n = ctx.idata[0];
  const bool is_sq = ctx.idata[1] != 0;
  const double* x = ctx.in[0].data;
  const double a = ctx.in[1].data[0];
  const double neg_rho = -ctx.in[2].data[0];
  const double* k = ctx.out.data;
  const double* dk = ctx.out_adj_vec.data;
  double* dx = ctx.in_adj[0].data;
  double* da_p = ctx.in_adj[1].data;
  double* dr_p = ctx.in_adj[2].data;
  double* dd_p = ctx.in_adj[3].data;
  const bool fast_a =
      std::isfinite(a) && std::fabs(a) >= 1e-100 && std::fabs(a) <= 1e100;
  const double inv_a = fast_a ? (1.0 / a) : 0.0;
  const double dmin = std::numeric_limits<double>::min();
  double da_num = 0.0, da_abs = 0.0, da_fb = 0.0, dr = 0.0, dd = 0.0;
  for (int64_t j = 0; j < n; ++j) {
    const double* xcol = x + j * n;
    const double* kcol = k + j * n;
    const double* dkcol = dk + j * n;
    double* dxcol = dx ? (dx + j * n) : nullptr;
    dd += dkcol[j];
    if (!dx && !da_p && !dr_p) continue;
    for (int64_t i = 0; i < j; ++i) {
      const double g = dkcol[i] + dk[j + i * n];
      const double xi = xcol[i];
      const double d = is_sq ? xi * xi : xi;
      const double v = kcol[i];
      if (fast_a && std::isfinite(v) && std::fabs(v) >= dmin &&
          std::isfinite(g) && std::isfinite(d)) {
        const double dt = g * v;
        if (std::isfinite(dt) && (g == 0.0 || std::fabs(dt) >= dmin)) {
          if (da_p) {
            da_num += dt;
            da_abs += std::fabs(dt);
          }
          if (dr_p) dr += -(dt * d);
          if (dxcol) dxcol[i] += (dt * neg_rho) * (is_sq ? (2.0 * xi) : 1.0);
          continue;
        }
      }
      const double e = std::exp(neg_rho * d);
      if (da_p) da_fb += g * e;
      const double dt = (g * a) * e;
      if (dr_p) dr += -(dt * d);
      if (dxcol) dxcol[i] += (dt * neg_rho) * (is_sq ? (2.0 * xi) : 1.0);
    }
  }
  if (da_p) {
    if (fast_a && (!std::isfinite(da_num) || !std::isfinite(da_abs) ||
                   (da_num != 0.0 && std::fabs(da_num) < dmin) ||
                   (da_abs > 0.0 && std::fabs(da_num) < 1e-6 * da_abs))) {
      double exact_da = 0.0;
      for (int64_t j = 0; j < n; ++j) {
        const double* xcol = x + j * n;
        const double* dkcol = dk + j * n;
        for (int64_t i = 0; i < j; ++i) {
          const double xi = xcol[i];
          const double d = is_sq ? xi * xi : xi;
          exact_da += (dkcol[i] + dk[j + i * n]) * std::exp(neg_rho * d);
        }
      }
      da_p[0] += exact_da;
    } else {
      da_p[0] += da_num * inv_a + da_fb;
    }
  }
  if (dr_p) dr_p[0] += dr;
  if (dd_p) dd_p[0] += dd;
}

STANLI_LOOP_NOINLINE bool i32_const_is(const Module& m, const FnInfo& I,
                                       ValueId v, int64_t want) {
  double cv = 0.0;
  return m.type(v).elem == Elem::I32 && const_scalar(m, I, v, &cv) &&
         cv == (double)want;
}

STANLI_LOOP_NOINLINE int collapse_sym_cov_exp_loops(Module& m,
                                                    uint32_t fn_idx) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/true);
  auto unwrap_chk = [&](ValueId v, int64_t n) -> ValueId {
    const OpId d = I.def(v);
    if (d.valid() && m.op(d).kind == OpKind::CheckIndex && m.op(d).n_in == 1 &&
        (int64_t)m.op(d).aux >= n)
      return m.in(m.op(d), 0);
    return v;
  };
  auto is_isub1 = [&](ValueId v, ValueId base, int64_t n) {
    const OpId d = I.def(v);
    if (!d.valid()) return false;
    const Op op = m.op(d);
    return op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::ISub &&
           op.n_in == 2 && unwrap_chk(m.in(op, 0), n) == base &&
           i32_const_is(m, I, m.in(op, 1), 1);
  };
  auto is_iadd1 = [&](ValueId v, ValueId base) {
    const OpId d = I.def(v);
    if (!d.valid()) return false;
    const Op op = m.op(d);
    if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::IAdd ||
        op.n_in != 2)
      return false;
    return (m.in(op, 0) == base && i32_const_is(m, I, m.in(op, 1), 1)) ||
           (m.in(op, 1) == base && i32_const_is(m, I, m.in(op, 0), 1));
  };
  auto is_imul_n = [&](ValueId v, ValueId base, int64_t n) {
    const OpId d = I.def(v);
    if (!d.valid()) return false;
    const Op op = m.op(d);
    if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::IMul ||
        op.n_in != 2)
      return false;
    return (is_isub1(m.in(op, 0), base, n) &&
            i32_const_is(m, I, m.in(op, 1), n)) ||
           (is_isub1(m.in(op, 1), base, n) &&
            i32_const_is(m, I, m.in(op, 0), n));
  };
  auto is_col_major = [&](ValueId v, ValueId row, ValueId col, int64_t n) {
    const OpId d = I.def(v);
    if (!d.valid()) return false;
    const Op op = m.op(d);
    if (op.kind != OpKind::Binary || (BinaryOp)op.sub != BinaryOp::IAdd ||
        op.n_in != 2)
      return false;
    const ValueId a = m.in(op, 0), b = m.in(op, 1);
    return (is_isub1(a, row, n) && is_imul_n(b, col, n)) ||
           (is_isub1(b, row, n) && is_imul_n(a, col, n));
  };

  int n_rewrites = 0;
  for (OpId outer_oi : I.ops) {
    const Op outer = m.op(outer_oi);
    if (outer.kind != OpKind::For || outer.law != 0 || outer.n_regions != 1 ||
        outer.n_in != 3 || outer.n_out != 1)
      continue;
    const RegionId outer_body_id = outer.region_id(0);
    if (I.in_pullback[outer_body_id.v]) continue;
    int64_t lo = 0, hi = 0;
    if (!for_bounds(m, I, outer, &lo, &hi) || lo != 1 || hi < 1) continue;
    const int64_t n = hi + 1;
    const ValueId outer_out = m.out(outer, 0);
    const ValueId k_init = m.in(outer, 2);
    if (m.type(outer_out).rank != 1 || m.type(outer_out).elem != Elem::F64 ||
        m.type(outer_out).size() != n * n || m.type(k_init).size() != n * n ||
        I.n_uses(outer_out) != 1)
      continue;
    const RegionId parent_reg = I.op_region[outer_oi.v];
    const auto& outer_users = I.users[outer_out.v];
    if (outer_users.size() != 1 || outer_users[0].second != 0) continue;
    const OpId tail_oi = outer_users[0].first;
    if (I.op_region[tail_oi.v] != parent_reg) continue;
    const Op tail = m.op(tail_oi);
    if (tail.kind != OpKind::Insert || tail.n_in != 3 || tail.n_out != 1 ||
        !i32_const_is(m, I, m.in(tail, 1), n * n - 1))
      continue;
    const ValueId diag_val = m.in(tail, 2);
    if (m.type(diag_val).rank != 0 || m.type(diag_val).elem != Elem::F64 ||
        I.within(I.region_of(diag_val), outer_body_id))
      continue;

    const Region& obody = m.region(outer_body_id);
    if (obody.args.size() != 2 || obody.ops.size() < 2) continue;
    const ValueId i_iv = obody.args[0], k_out_arg = obody.args[1];
    const Op oy = m.op(obody.ops.back());
    if (oy.kind != OpKind::Yield || oy.n_in != 1) continue;
    const OpId inner_oi = I.def(m.in(oy, 0));
    if (!inner_oi.valid() || I.op_region[inner_oi.v] != outer_body_id) continue;
    const Op inner = m.op(inner_oi);
    if (inner.kind != OpKind::For || inner.law != 0 || inner.n_regions != 1 ||
        inner.n_in != 3 || inner.n_out != 1 ||
        !is_iadd1(m.in(inner, 0), i_iv) ||
        !i32_const_is(m, I, m.in(inner, 1), n))
      continue;
    const OpId diag_ins_oi = I.def(m.in(inner, 2));
    if (!diag_ins_oi.valid() || I.op_region[diag_ins_oi.v] != outer_body_id ||
        I.n_uses(m.in(inner, 2)) != 1)
      continue;
    const Op diag_ins = m.op(diag_ins_oi);
    if (diag_ins.kind != OpKind::Insert || diag_ins.n_in != 3 ||
        m.in(diag_ins, 0) != k_out_arg || m.in(diag_ins, 2) != diag_val ||
        !is_col_major(m.in(diag_ins, 1), i_iv, i_iv, n))
      continue;
    bool obody_ok = true;
    for (size_t k = 0; obody_ok && k + 1 < obody.ops.size(); ++k) {
      const OpId oi = obody.ops[k];
      if (oi == inner_oi || oi == diag_ins_oi) continue;
      const Op op = m.op(oi);
      obody_ok =
          op.kind == OpKind::Const ||
          (op.kind == OpKind::Binary && ((BinaryOp)op.sub == BinaryOp::IAdd ||
                                         (BinaryOp)op.sub == BinaryOp::ISub ||
                                         (BinaryOp)op.sub == BinaryOp::IMul));
    }
    if (!obody_ok) continue;

    // Match inner loop body: K[i, j] = sq_alpha * exp(-sq_rho * f(x[i, j]));
    // K[j, i] = K[i, j];
    const RegionId inner_body_id = inner.region_id(0);
    const Region& ibody = m.region(inner_body_id);
    if (ibody.args.size() != 2 || ibody.ops.size() < 2) continue;
    const ValueId j_iv = ibody.args[0], k_in_arg = ibody.args[1];
    const Op iy = m.op(ibody.ops.back());
    if (iy.kind != OpKind::Yield || iy.n_in != 1) continue;
    const OpId k2_oi = I.def(m.in(iy, 0));
    if (!k2_oi.valid() || I.op_region[k2_oi.v] != inner_body_id) continue;
    const Op k2 = m.op(k2_oi);
    if (k2.kind != OpKind::Insert || k2.n_in != 3 ||
        !is_col_major(m.in(k2, 1), j_iv, i_iv, n))
      continue;
    const OpId k1_oi = I.def(m.in(k2, 0));
    if (!k1_oi.valid() || I.op_region[k1_oi.v] != inner_body_id) continue;
    const Op k1 = m.op(k1_oi);
    if (k1.kind != OpKind::Insert || k1.n_in != 3 || m.in(k1, 0) != k_in_arg ||
        !is_col_major(m.in(k1, 1), i_iv, j_iv, n))
      continue;
    const ValueId kv = m.in(k1, 2);
    ValueId mir_v = m.in(k2, 2);
    OpId mir_d{};
    if (mir_v != kv) {
      mir_d = I.def(mir_v);
      if (!mir_d.valid() || m.op(mir_d).kind != OpKind::Extract ||
          m.op(mir_d).n_in != 2 || m.in(m.op(mir_d), 0) != m.out(k1, 0) ||
          !is_col_major(m.in(m.op(mir_d), 1), i_iv, j_iv, n))
        continue;
    }
    const OpId kv_d = I.def(kv);
    if (!kv_d.valid() || m.op(kv_d).kind != OpKind::Binary ||
        (BinaryOp)m.op(kv_d).sub != BinaryOp::Mul || m.op(kv_d).n_in != 2)
      continue;
    ValueId sq_alpha{}, exp_v{};
    for (int side = 0; side < 2; ++side) {
      const ValueId cand_a = m.in(m.op(kv_d), side);
      const ValueId cand_e = m.in(m.op(kv_d), 1 - side);
      const OpId ed = I.def(cand_e);
      if (ed.valid() && m.op(ed).kind == OpKind::Unary &&
          (UnaryOp)m.op(ed).sub == UnaryOp::Exp && m.op(ed).n_in == 1 &&
          m.type(cand_a).rank == 0 && m.type(cand_a).elem == Elem::F64 &&
          !I.within(I.region_of(cand_a), outer_body_id)) {
        sq_alpha = cand_a;
        exp_v = cand_e;
        break;
      }
    }
    if (!sq_alpha.valid()) continue;
    const OpId arg_d = I.def(m.in(m.op(I.def(exp_v)), 0));
    if (!arg_d.valid() || m.op(arg_d).kind != OpKind::Binary ||
        (BinaryOp)m.op(arg_d).sub != BinaryOp::Mul || m.op(arg_d).n_in != 2)
      continue;
    ValueId sq_rho{}, d_val{};
    for (int side = 0; side < 2; ++side) {
      const ValueId cn = m.in(m.op(arg_d), side);
      const ValueId cd = m.in(m.op(arg_d), 1 - side);
      const OpId nd = I.def(cn);
      if (nd.valid() && m.op(nd).kind == OpKind::Unary &&
          (UnaryOp)m.op(nd).sub == UnaryOp::Neg && m.op(nd).n_in == 1 &&
          m.type(m.in(m.op(nd), 0)).rank == 0 &&
          m.type(m.in(m.op(nd), 0)).elem == Elem::F64 &&
          !I.within(I.region_of(m.in(m.op(nd), 0)), outer_body_id)) {
        sq_rho = m.in(m.op(nd), 0);
        d_val = cd;
        break;
      }
    }
    if (!sq_rho.valid()) continue;
    bool is_sq = false;
    ValueId xv = d_val;
    const OpId dd = I.def(d_val);
    if (dd.valid() && m.op(dd).kind == OpKind::Unary &&
        (UnaryOp)m.op(dd).sub == UnaryOp::Square && m.op(dd).n_in == 1) {
      is_sq = true;
      xv = m.in(m.op(dd), 0);
    }
    const OpId xd = I.def(xv);
    if (!xd.valid() || m.op(xd).kind != OpKind::Extract || m.op(xd).n_in != 2 ||
        !is_col_major(m.in(m.op(xd), 1), i_iv, j_iv, n))
      continue;
    const ValueId x = m.in(m.op(xd), 0);
    if (m.type(x).rank != 1 || m.type(x).elem != Elem::F64 ||
        m.type(x).size() != n * n || I.within(I.region_of(x), outer_body_id))
      continue;

    bool ibody_ok = true;
    for (size_t k = 0; ibody_ok && k + 1 < ibody.ops.size(); ++k) {
      const OpId oi = ibody.ops[k];
      if (oi == k1_oi || oi == k2_oi) continue;
      const Op op = m.op(oi);
      if (op.kind == OpKind::CheckIndex)
        ibody_ok = op.n_in == 1 && (int64_t)op.aux >= n && m.in(op, 0) == j_iv;
      else if (op.kind == OpKind::Binary)
        ibody_ok = (BinaryOp)op.sub == BinaryOp::IAdd ||
                   (BinaryOp)op.sub == BinaryOp::ISub ||
                   (BinaryOp)op.sub == BinaryOp::IMul ||
                   (BinaryOp)op.sub == BinaryOp::Mul;
      else if (op.kind == OpKind::Unary)
        ibody_ok = (UnaryOp)op.sub == UnaryOp::Neg ||
                   (UnaryOp)op.sub == UnaryOp::Exp ||
                   (UnaryOp)op.sub == UnaryOp::Square;
      else if (op.kind == OpKind::Extract)
        ibody_ok = oi == xd || (mir_d.valid() && oi == mir_d);
      else
        ibody_ok = op.kind == OpKind::Const;
    }
    if (!ibody_ok) continue;

    // Emit single symmetric covariance fill kernel replacing outer + tail.
    const uint8_t act_mask =
        (uint8_t)((I.act(x) ? 1u : 0u) | (I.act(sq_alpha) ? 2u : 0u) |
                  (I.act(sq_rho) ? 4u : 0u) | (I.act(diag_val) ? 8u : 0u));
    KernelSite s;
    s.opcode = 0;
    s.n_in = 4;
    s.forward = &sym_cov_exp_fwd;
    s.backward = act_mask ? &sym_cov_exp_bwd : nullptr;
    s.primal_read_mask = 0x47u;
    s.adjoint_mask = act_mask;
    s.may_throw = false;
    s.noexcept_call = true;
    s.stateful = false;
    s.scratch_len = 0;
    s.in_len[0] = n * n;
    s.in_len[1] = 1;
    s.in_len[2] = 1;
    s.in_len[3] = 1;
    s.out_len = n * n;
    s.idata = {static_cast<int32_t>(n), is_sq ? 1 : 0};
    const uint32_t sid = static_cast<uint32_t>(m.sites.size());
    lp_push_site(m, std::move(s));

    const ValueId tail_out = m.out(tail, 0);
    const OpId call_oi =
        lp_add_op(m, OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                  {x, sq_alpha, sq_rho, diag_val}, {tail_out}, sid);
    vector<OpId> new_pops;
    const vector<OpId>& old_pops = m.region(parent_reg).ops;
    new_pops.reserve(old_pops.size());
    for (OpId po : old_pops) {
      if (po == outer_oi) continue;
      new_pops.push_back(po == tail_oi ? call_oi : po);
    }
    m.region(parent_reg).ops = std::move(new_pops);
    ++n_rewrites;
    // Re-analyze before touching another loop in the same region.
    break;
  }
  return n_rewrites;
}
#undef STANLI_LOOP_NOINLINE
}  // namespace

int collapse_idempotent_loops(Module& m, uint32_t fn_idx, PassStats* stats) {
  const FnInfo I = analyze(m, fn_idx);
  int n = 0;
  for (OpId oi : I.ops) {
    const Op loop = m.op(oi);
    if (loop.kind != OpKind::For || loop.law != 0 || loop.n_regions != 1 ||
        loop.n_out == 0 || loop.n_in != loop.n_out + 2)
      continue;
    const Region& body = m.region(loop, 0);
    if (body.args.size() != (size_t)loop.n_out + 1 || body.ops.empty() ||
        I.n_uses(body.args[0]) != 0)
      continue;
    const Op y = m.op(body.ops.back());
    if (y.kind != OpKind::Yield || y.n_in != loop.n_out) continue;
    bool ok = true;
    for (size_t k = 0; ok && k + 1 < body.ops.size(); ++k) {
      const Op op = m.op(body.ops[k]);
      bool active = false;
      for (int o = 0; o < op.n_out; ++o) active = active || I.act(m.out(op, o));
      ok = op.n_regions == 0 && pure_kind(m, op) &&
           (!active || unit_partials(op));
    }
    DenseBitSet chain;
    for (int c = 0; ok && c < loop.n_out; ++c) {
      const ValueId arg = body.args[(size_t)c + 1];
      std::set<int64_t> written, read;
      ValueId cur = m.in(y, c);
      OpId first{};
      while (ok && cur != arg) {
        const OpId d = I.def(cur);
        if (!d.valid() || I.op_region[d.v] != loop.region_id(0) ||
            !single_element_insert(m, m.op(d)) || I.n_uses(cur) != 1) {
          ok = false;
          break;
        }
        const Op w = m.op(d);
        const int64_t k =
            const_flat_index(m, I, w, 1, w.n_in - 2, m.type(m.in(w, 0)));
        if (k < 0) ok = false;
        written.insert(k);
        chain.insert(d.v);
        first = d;
        cur = m.in(w, 0);
      }
      if (!ok) break;
      for (const auto& u : I.users[arg.v]) {
        if (u.first == first && u.second == 0) continue;
        if (u.first == body.ops.back()) {  // the Yield passes it through
          if (first.valid()) ok = false;
          continue;
        }
        const Op r = m.op(u.first);
        if (u.second != 0 || !const_read_positions(m, I, r, &read)) ok = false;
      }
      for (int64_t k : read) ok = ok && !written.count(k);
    }
    if (!ok) continue;
    // Earlier rewrites in this walk may have moved the loop: its place now.
    vector<OpId>& pops = m.region(I.op_region[oi.v]).ops;
    const auto at = std::find(pops.begin(), pops.end(), oi);
    int64_t lo = 0, hi = 0;
    if (for_bounds(m, I, loop, &lo, &hi)) {
      if (hi <= lo) continue;  // no trip or one already
      const double one = (double)lo;
      const auto c = lp_new_const(m, m.type(m.in(loop, 0)), &one);
      vector<ValueId> ins{c.second, c.second};
      for (int k = 2; k < loop.n_in; ++k) ins.push_back(m.in(loop, k));
      set_ins(m, oi, ins);
      pops.insert(at, c.first);
    } else {
      // At most one trip: hi' = hi > lo ? lo : hi, unless the loop has that
      // form already (an earlier round).
      const ValueId l = m.in(loop, 0), h = m.in(loop, 1);
      const OpId hs = I.def(h);
      if (hs.valid()) {
        const Op hsop = m.op(hs);
        if (hsop.kind == OpKind::Select && m.in(hsop, 1) == l) {
          const OpId hc = I.def(m.in(hsop, 0));
          if (hc.valid()) {
            const Op hcop = m.op(hc);
            if (hcop.kind == OpKind::Cmp && (CmpOp)hcop.sub == CmpOp::Gt &&
                m.in(hcop, 1) == l && m.in(hcop, 0) == m.in(hsop, 2))
              continue;
          }
        }
      }
      Type b1 = Type::scalar();
      b1.elem = Elem::I1;
      const ValueId gt = lp_add_value(m, b1);
      const OpId cmp =
          lp_add_op(m, OpKind::Cmp, (uint16_t)CmpOp::Gt, {h, l}, {gt});
      const ValueId h1 = lp_add_value(m, m.type(h));
      const OpId sel = lp_add_op(m, OpKind::Select, 0, {gt, l, h}, {h1});
      m.operands[m.op(oi).first_in + 1] = h1;
      pops.insert(at, {cmp, sel});
    }
    ++n;
  }
  for (int round = 0; round < 4; ++round) {
    const int sc = collapse_sym_cov_exp_loops(m, fn_idx);
    if (!sc) break;
    n += sc;
  }
  if (stats) stats->loops_collapsed += n;
  return n;
}
}  // namespace pass_detail

int pass_detail_ifs_to_selects(Module& m, uint32_t fn_idx) {
  return ifs_to_selects(m, fn_idx);
}

int pass_detail_mark_block_loops(Module& m, uint32_t fn_idx) {
  return mark_block_loops(m, fn_idx);
}

namespace {
// ---------------------------------------------------------------------------
// Unified loop fusion and consumer-sinking pass (pass_fuse_loops).
//
// Consolidates three formerly separate passes onto shared loop predicates and
// a single post-fusion cleanup cycle:
//   1. Check-loop merging (kFuseCheckLoops): adjacent same-bound For(>=48
//      trips) check + reduction loops where at most one rejects and the pure
//      loop cannot throw anywhere.
//   2. Producer-loop fusion (kFuseProducerLoops): single-use fresh-assignment
//      producer For loops cloned directly into a matching-trip consuming For.
//   3. Elementwise sinking (kFuseElementwise): pure elementwise Stage::Gradient
//      vectors whose uses are all Extracts inside non-nested For loops
//      (preserving len >= kUnaryKernelMinLen SIMD unary vector kernels and
//      pairwise-broadcast branch guards).

bool fuse_reject_only_if(const Module& m, const Op& op) {
  if (op.kind != OpKind::If || op.n_out != 0) return false;
  bool rejects = false;
  for (int r = 0; r < op.n_regions; ++r)
    for (OpId oi : m.region(op.region_id(r)).ops) {
      const OpKind k = m.op(oi).kind;
      if (k == OpKind::Reject)
        rejects = true;
      else if (k != OpKind::Const && k != OpKind::Yield)
        return false;
    }
  return rejects;
}

enum class FuseTripKind { Pure, Rejects, Other };

FuseTripKind fuse_trip_kind(const Module& m, const FnInfo& I, OpId loop_oi) {
  const Region& body = m.region(m.op(loop_oi), 0);
  bool rejects = false;
  for (size_t k = 0; k + 1 < body.ops.size(); ++k) {
    const Op x = m.op(body.ops[k]);
    if (fuse_reject_only_if(m, x)) {
      rejects = true;
      continue;
    }
    if (x.n_regions != 0 || !pure_kind(m, x) || op_is_pinned(x) ||
        op_may_throw_at(m, I, x, loop_oi))
      return FuseTripKind::Other;
    for (int j = 0; j < x.n_out; ++j)
      if (len(m, m.out(x, j)) != 1) return FuseTripKind::Other;
  }
  return rejects ? FuseTripKind::Rejects : FuseTripKind::Pure;
}

bool fuse_body_can_ever_throw(const Module& m, OpId loop_oi) {
  const Region& body = m.region(m.op(loop_oi), 0);
  for (size_t k = 0; k + 1 < body.ops.size(); ++k)
    if (op_can_ever_throw(m, m.op(body.ops[k]))) return true;
  return false;
}

bool fuse_plain_for(const Module& m, const Op& op) {
  if (op.kind != OpKind::For || op.n_regions != 1 ||
      (op.law & (kForReverse | kLoopPushTrip)) != 0 || op.n_in != 2 + op.n_out)
    return false;
  const Region& body = m.region(op, 0);
  if (body.args.size() != (size_t)op.n_out + 1 || body.ops.empty())
    return false;
  const Op y = m.op(body.ops.back());
  return y.kind == OpKind::Yield && y.n_in == op.n_out;
}

bool fuse_same_bound(const Module& m, const FnInfo& I, ValueId a, ValueId b) {
  if (a == b) return true;
  double x = 0.0, y = 0.0;
  return const_scalar(m, I, a, &x) && const_scalar(m, I, b, &y) && x == y;
}

bool fuse_reads_any(const Module& m, RegionId r, const DenseBitSet& vs) {
  bool hit = false;
  walk_region(m, r, [&](OpId oi, RegionId) {
    const Op x = m.op(oi);
    for (int k = 0; k < x.n_in && !hit; ++k) hit = vs.count(m.in(x, k).v) > 0;
  });
  return hit;
}

constexpr int64_t kFuseMinCheckMergeTrips =
    kLoopCost.fuse_min_check_merge_trips;

bool fuse_try_merge_check_pair(Module& m, const FnInfo& I, RegionId r, size_t i,
                               size_t j) {
  const vector<OpId>& ops = m.region(r).ops;
  const OpId a_oi = ops[i], b_oi = ops[j];
  const Op a = m.op(a_oi), b = m.op(b_oi);
  if (!fuse_plain_for(m, a) || !fuse_plain_for(m, b)) return false;
  if (!fuse_same_bound(m, I, m.in(a, 0), m.in(b, 0)) ||
      !fuse_same_bound(m, I, m.in(a, 1), m.in(b, 1)))
    return false;
  int64_t lo = 0, hi = -1;
  if (for_bounds(m, I, a, &lo, &hi) && hi - lo + 1 < kFuseMinCheckMergeTrips)
    return false;
  const FuseTripKind ka = fuse_trip_kind(m, I, a_oi);
  const FuseTripKind kb = fuse_trip_kind(m, I, b_oi);
  if (ka == FuseTripKind::Other || kb == FuseTripKind::Other ||
      (ka == FuseTripKind::Rejects && kb == FuseTripKind::Rejects))
    return false;
  if ((ka == FuseTripKind::Pure && fuse_body_can_ever_throw(m, a_oi)) ||
      (kb == FuseTripKind::Pure && fuse_body_can_ever_throw(m, b_oi)))
    return false;
  if (2 + (size_t)a.n_out + (size_t)b.n_out > UINT16_MAX) return false;
  if (a.n_out == 0 && ka != FuseTripKind::Rejects) return false;
  if (b.n_out == 0 && kb != FuseTripKind::Rejects) return false;
  if (a.n_out == 0 && b.n_out == 0) return false;
  for (const Op* x : {&a, &b})
    if (x->n_out > 0 &&
        !match_reduce_loop(m, x == &a ? a_oi : b_oi, nullptr, &I.def_op))
      return false;
  DenseBitSet a_outs;
  for (int k = 0; k < a.n_out; ++k) a_outs.insert(m.out(a, k).v);
  for (int k = 0; k < b.n_in; ++k)
    if (a_outs.count(m.in(b, k).v)) return false;
  if (fuse_reads_any(m, b.region_id(0), a_outs)) return false;

  const Region ra = m.region(a, 0), rb = m.region(b, 0);
  const ValueId iv = ra.args[0], iv_b = rb.args[0];
  walk_region(m, b.region_id(0), [&](OpId oi, RegionId) {
    const Op x = m.op(oi);
    for (int k = 0; k < x.n_in; ++k)
      if (m.operands[x.first_in + (uint32_t)k] == iv_b)
        m.operands[x.first_in + (uint32_t)k] = iv;
  });
  const Op ya = m.op(ra.ops.back()), yb = m.op(rb.ops.back());
  vector<ValueId> yields = ins_of(m, ya), ins = {m.in(a, 0), m.in(a, 1)}, outs,
                  args = {iv};
  for (ValueId v : ins_of(m, yb)) yields.push_back(v);
  for (int k = 0; k < a.n_out; ++k) {
    ins.push_back(m.in(a, 2 + k));
    outs.push_back(m.out(a, k));
    args.push_back(ra.args[1 + (size_t)k]);
  }
  for (int k = 0; k < b.n_out; ++k) {
    ins.push_back(m.in(b, 2 + k));
    outs.push_back(m.out(b, k));
    args.push_back(rb.args[1 + (size_t)k]);
  }
  vector<OpId> body(ra.ops.begin(), ra.ops.end() - 1);
  body.insert(body.end(), rb.ops.begin(), rb.ops.end() - 1);
  body.push_back(lp_add_op_vi(m, OpKind::Yield, 0, yields, {}));
  const RegionId nr{(uint32_t)m.regions.size()};
  m.regions.push_back(Region{std::move(args), std::move(body)});
  const OpId merged =
      lp_add_op_vv(m, OpKind::For, 0, ins, outs, 0, (uint8_t)(a.law & b.law),
                   (uint8_t)(a.flags | b.flags));
  m.set_op_region(merged, nr, 1);
  for (RegionId old : {a.region_id(0), b.region_id(0)}) {
    m.region(old).args.clear();
    m.region(old).ops.clear();
  }
  vector<OpId>& rops = m.region(r).ops;
  rops[j] = merged;
  rops.erase(rops.begin() + (ptrdiff_t)i);
  return true;
}

int fuse_check_loops_impl(Module& m, uint32_t fn_idx) {
  int merged = 0;
  for (bool again = true; again;) {
    again = false;
    const FnInfo I = analyze(m, fn_idx, false);
    vector<RegionId> changed;
    DenseBitSet a_outs;
    for (RegionId r : I.regions) {
      bool stale = false;
      for (RegionId c : changed) stale = stale || I.within(r, c);
      if (stale) continue;
      const vector<OpId> ops = m.region(r).ops;
      bool done = false;
      for (size_t i = 0; i < ops.size() && !done; ++i) {
        const Op a = m.op(ops[i]);
        if (a.kind != OpKind::For) continue;
        a_outs.clear();
        for (int k = 0; k < a.n_out; ++k) a_outs.insert(m.out(a, k).v);
        size_t j = i + 1;
        for (; j < ops.size(); ++j) {
          const Op x = m.op(ops[j]);
          if (x.kind == OpKind::For) break;
          bool movable =
              x.n_regions == 0 && pure_kind(m, x) && !op_can_ever_throw(m, x);
          for (int k = 0; k < x.n_in && movable; ++k)
            movable = a_outs.count(m.in(x, k).v) == 0;
          if (!movable) {
            j = ops.size();
            break;
          }
        }
        if (j < ops.size() && fuse_try_merge_check_pair(m, I, r, i, j)) {
          again = done = true;
          changed.push_back(r);
          ++merged;
        }
      }
    }
  }
  return merged;
}

int fuse_producer_loops_impl(Module& m, uint32_t fn_idx) {
  if (m.functions[fn_idx].role != FunctionRole::LogProb) return 0;
  int fused = 0;
  for (int round = 0; round < 16; ++round) {
    const FnInfo I = analyze(m, fn_idx, /*activity=*/false);
    const Function& fn = m.functions[fn_idx];
    bool did = false;
    vector<size_t> consumer_idx(m.num_ops(), ~size_t{0});
    vector<uint32_t> consumer_idx_keys;
    for (OpId p_oi : I.ops) {
      const Op p_op = m.op(p_oi);
      if (p_op.kind != OpKind::For || (p_op.law & kForReverse) ||
          p_op.n_out != 1 || p_op.n_in != 3 || p_op.n_regions != 1)
        continue;
      int64_t p_lo = 0, p_hi = -1;
      if (!for_bounds(m, I, p_op, &p_lo, &p_hi) || p_hi < p_lo) continue;
      const int64_t trip = p_hi - p_lo + 1;
      if (trip < 2 || trip > INT_MAX) continue;
      const ValueId p_out = m.out(p_op, 0);
      const Type& pt = m.type(p_out);
      if (pt.elem != Elem::F64 || pt.rank != 1 || pt.size() != trip) continue;
      if (std::find(fn.results.begin(), fn.results.end(), p_out) !=
          fn.results.end())
        continue;

      const RegionId p_body = p_op.region_id(0);
      const Region& pbr = m.region(p_body);
      if (pbr.args.size() != 2 || pbr.ops.size() < 2) continue;
      const Op py = m.op(pbr.ops.back());
      if (py.kind != OpKind::Yield || py.n_in != 1) continue;
      const ValueId p_iv = pbr.args[0], cur_vec = pbr.args[1];
      const OpId ins_oi = I.def(m.in(py, 0));
      if (!ins_oi.valid() || I.op_region[ins_oi.v] != p_body) continue;
      const Op ins_op = m.op(ins_oi);
      if (ins_op.kind != OpKind::Insert || ins_op.n_in != 3 ||
          (ins_op.law & (kInsertRun | kInsertSaveOld)) ||
          m.in(ins_op, 0) != cur_vec || I.users[cur_vec.v].size() != 1)
        continue;
      Affine pa;
      if (!flat_index_affine(m, I, ins_op, 1, 1, pt, &pa) || pa.iv != p_iv.v ||
          pa.coef != 1 || pa.off != -p_lo)
        continue;
      const ValueId val_p = m.in(ins_op, 2);
      if (len(m, val_p) != 1 || m.type(val_p).elem != Elem::F64) continue;

      bool body_ok = true;
      bool body_has_heavy = false;
      for (OpId boi : pbr.ops) {
        if (boi == ins_oi || boi == pbr.ops.back()) continue;
        const Op bop = m.op(boi);
        if (is_control(bop.kind) || bop.kind == OpKind::CallKernel ||
            bop.kind == OpKind::TargetAdd || bop.kind == OpKind::Print ||
            bop.kind == OpKind::Rng || bop.kind == OpKind::Reject ||
            bop.kind == OpKind::FatalError || bop.kind == OpKind::Insert ||
            bop.kind == OpKind::CheckIndex || (bop.flags & kMayThrow) != 0 ||
            op_can_ever_throw(m, bop) || calls_checked_math(bop)) {
          body_ok = false;
          break;
        }
        if ((bop.kind == OpKind::Unary &&
             unary_is_heavy(static_cast<UnaryOp>(bop.sub))) ||
            (bop.kind == OpKind::Binary &&
             binary_is_heavy(static_cast<BinaryOp>(bop.sub)))) {
          body_has_heavy = true;
        }
      }
      if (!body_ok) continue;

      const auto pusers = I.users[p_out.v];
      if (pusers.empty()) continue;
      const RegionId parent_r = I.op_region[p_oi.v];
      const auto& pops = m.region(parent_r).ops;
      const auto p_it = std::find(pops.begin(), pops.end(), p_oi);
      if (p_it == pops.end()) continue;

      struct ConsumerLoop {
        OpId loop_oi;
        int64_t lo = 0;
        vector<OpId> ext_ops;
      };
      vector<ConsumerLoop> consumers;
      for (uint32_t ck : consumer_idx_keys) consumer_idx[ck] = ~size_t{0};
      consumer_idx_keys.clear();
      bool users_ok = true;
      for (const auto& [uoi, uarg] : pusers) {
        if (uarg != 0) {
          users_ok = false;
          break;
        }
        const Op u = m.op(uoi);
        if (u.kind != OpKind::Extract || u.n_in != 2 || u.n_out != 1 ||
            len(m, m.out(u, 0)) != 1) {
          users_ok = false;
          break;
        }
        // Walk up through enclosing If arms to find the owning For loop in
        // parent_r (matching fuse_elementwise_into_loops_impl so densities
        // inlined into check + If-guarded fast/slow loops all fuse).
        RegionId r = I.op_region[uoi.v];
        OpId owner{};
        OpId top_in_parent{};
        bool path_ok = true;
        while (r.valid() && r != parent_r) {
          const OpId ro = I.region_owner[r.v];
          if (!ro.valid()) {
            path_ok = false;
            break;
          }
          const Op rop = m.op(ro);
          if (rop.kind == OpKind::For) {
            if (owner.valid()) {
              path_ok = false;
              break;
            }
            owner = ro;
          } else if (rop.kind != OpKind::If) {
            path_ok = false;
            break;
          }
          top_in_parent = ro;
          r = I.region_parent[r.v];
        }
        if (!path_ok || r != parent_r || !owner.valid() ||
            !top_in_parent.valid() || (m.op(owner).law & kForReverse) ||
            I.op_region[uoi.v] != m.op(owner).region_id(0)) {
          users_ok = false;
          break;
        }
        const auto c_it = std::find(pops.begin(), pops.end(), top_in_parent);
        if (c_it == pops.end() || p_it >= c_it) {
          users_ok = false;
          break;
        }
        int64_t c_lo = 0, c_hi = -1;
        if (!for_bounds(m, I, m.op(owner), &c_lo, &c_hi) ||
            c_hi - c_lo + 1 != trip) {
          users_ok = false;
          break;
        }
        const ValueId c_iv = m.region(m.op(owner), 0).args[0];
        Affine ca;
        if (!flat_index_affine(m, I, u, 1, 1, pt, &ca) || ca.iv != c_iv.v ||
            ca.coef != 1 || ca.off != -c_lo) {
          users_ok = false;
          break;
        }
        if (owner.v >= consumer_idx.size())
          consumer_idx.resize(owner.v + 1, ~size_t{0});
        if (consumer_idx[owner.v] == ~size_t{0}) {
          consumer_idx[owner.v] = consumers.size();
          consumer_idx_keys.push_back(owner.v);
          consumers.push_back(ConsumerLoop{owner, c_lo, {uoi}});
        } else {
          consumers[consumer_idx[owner.v]].ext_ops.push_back(uoi);
        }
      }
      if (!users_ok || consumers.empty()) continue;
      // Avoid duplicating heavy transcendental ops (e.g. pow/exp/log) across
      // multiple consumer loops (such as a density's finite-check loop and its
      // evaluation loop); keep the materialized producer buffer instead so each
      // expensive element is computed once.
      if (body_has_heavy && consumers.size() > 1) continue;

      const vector<OpId> p_body_ops = m.region(p_body).ops;
      Remap rm;
      bool all_cloned = true;
      for (const ConsumerLoop& cl : consumers) {
        const RegionId c_body = m.op(cl.loop_oi).region_id(0);
        const ValueId c_iv = m.region(c_body).args[0];
        DenseBitSet ext_set;
        for (OpId eoi : cl.ext_ops) ext_set.insert(eoi.v);
        const vector<OpId> old_cops = m.region(c_body).ops;
        size_t first_ext = old_cops.size();
        for (size_t i = 0; i < old_cops.size(); ++i) {
          if (ext_set.count(old_cops[i].v)) {
            first_ext = i;
            break;
          }
        }
        if (first_ext == old_cops.size()) {
          all_cloned = false;
          break;
        }

        DenseValueMap vmap;
        vector<OpId> cloned;
        const int64_t shift = p_lo - cl.lo;
        bool need_shifted = false;
        ValueId shifted_v{};
        if (shift == 0) {
          vmap[p_iv.v] = c_iv;
        } else {
          // Fold affine index expressions (p_iv + k) / (p_iv - k) directly
          // against `c_iv + (p_lo - c_lo)` so unit-stride Extracts keep the
          // bare consumer induction variable `c_iv` instead of `(c_iv+1)-1`.
          shifted_v = lp_add_value(m, Type::scalar(Elem::I32));
          vmap[p_iv.v] = shifted_v;
        }
        for (size_t j = 0; j + 1 < p_body_ops.size(); ++j) {
          const OpId boi = p_body_ops[j];
          if (boi == ins_oi) continue;
          const Op bop = m.op(boi);
          if (shift != 0 && bop.kind == OpKind::Binary && bop.n_in == 2 &&
              bop.n_out == 1 && m.type(m.out(bop, 0)).elem == Elem::I32 &&
              m.in(bop, 0) == p_iv &&
              ((BinaryOp)bop.sub == BinaryOp::IAdd ||
               (BinaryOp)bop.sub == BinaryOp::ISub)) {
            double k_val = 0.0;
            if (const_scalar(m, I, m.in(bop, 1), &k_val) &&
                std::trunc(k_val) == k_val && std::abs(k_val) <= 1e9) {
              const int64_t net = shift + ((BinaryOp)bop.sub == BinaryOp::IAdd
                                               ? static_cast<int64_t>(k_val)
                                               : -static_cast<int64_t>(k_val));
              if (net == 0) {
                vmap[m.out(bop, 0).v] = c_iv;
                continue;
              }
            }
          }
          for (int k = 0; k < bop.n_in; ++k) {
            if (m.in(bop, k) == p_iv) need_shifted = true;
          }
          cloned.push_back(clone_op(m, boi, vmap));
        }
        if (shift != 0 && need_shifted) {
          const double d_shift = static_cast<double>(shift);
          const auto [sci, scv] =
              lp_new_const(m, Type::scalar(Elem::I32), &d_shift);
          const OpId sh_op =
              lp_add_op(m, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                        {c_iv, scv}, {shifted_v});
          cloned.insert(cloned.begin(), sh_op);
          cloned.insert(cloned.begin(), sci);
        }
        const ValueId new_val = vmap.get_or(val_p.v, val_p);

        vector<OpId> new_cops;
        new_cops.reserve(old_cops.size() + cloned.size());
        for (size_t i = 0; i < old_cops.size(); ++i) {
          if (i == first_ext)
            new_cops.insert(new_cops.end(), cloned.begin(), cloned.end());
          if (ext_set.count(old_cops[i].v)) continue;
          new_cops.push_back(old_cops[i]);
        }
        m.region(c_body).ops = std::move(new_cops);

        for (OpId eoi : cl.ext_ops) rm.set(m.out(m.op(eoi), 0), new_val);
      }
      if (!all_cloned) continue;

      apply_remap(m, fn_idx, rm);

      vector<OpId>& mut_pops = m.region(parent_r).ops;
      mut_pops.erase(std::find(mut_pops.begin(), mut_pops.end(), p_oi));

      ++fused;
      did = true;
      break;
    }
    if (!did) break;
  }
  return fused;
}

bool fuse_is_pure_elementwise_producer(const Op& op) {
  if (op_is_pinned(op) || op.n_regions != 0 || op.n_out != 1 ||
      calls_checked_math(op))
    return false;
  switch (op.kind) {
    case OpKind::Unary:
      if (op.n_in != 1) return false;
      if ((UnaryOp)op.sub == UnaryOp::Log1p && op.aux == kLog1pChecked)
        return false;
      return true;
    case OpKind::Binary: {
      if (op.n_in != 2) return false;
      const auto b = (BinaryOp)op.sub;
      return b != BinaryOp::IDiv && b != BinaryOp::IMod &&
             b != BinaryOp::TripCount;
    }
    case OpKind::Ternary:
      return op.n_in == 3;
    case OpKind::Broadcast:
      return op.n_in == 1;
    case OpKind::Select:
      return op.n_in == 3;
    case OpKind::Cast:
      return op.n_in == 1 && (CastOp)op.sub == CastOp::ToF64;
    default:
      return false;
  }
}

bool fuse_is_cheap_algebraic_producer(const Op& op) {
  switch (op.kind) {
    case OpKind::Binary: {
      const auto b = (BinaryOp)op.sub;
      return b == BinaryOp::Add || b == BinaryOp::Sub || b == BinaryOp::Mul ||
             b == BinaryOp::Div;
    }
    case OpKind::Unary: {
      const auto u = (UnaryOp)op.sub;
      return u == UnaryOp::Neg || u == UnaryOp::Square || u == UnaryOp::Fabs;
    }
    case OpKind::Broadcast:
      return true;
    case OpKind::Ternary:
      return (TernaryOp)op.sub == TernaryOp::Fma;
    default:
      return false;
  }
}

int fuse_elementwise_into_loops_impl(Module& m, uint32_t fn_idx,
                                     PassStats* stats) {
  if (is_post_ad_role(m.functions[fn_idx].role)) return 0;

  constexpr int kMaxRounds = 6;
  constexpr int kMaxFusedOps = 16;
  constexpr uint32_t kMaxCheapUses = 5;

  int total_substituted = 0;
  vector<uint32_t> extract_root(m.types.size(), UINT32_MAX);
  vector<int> root_fused_ops(m.types.size(), 0);

  auto root_of = [&](uint32_t v) -> uint32_t {
    return (v < extract_root.size() && extract_root[v] != UINT32_MAX)
               ? extract_root[v]
               : v;
  };

  for (int round = 0; round < kMaxRounds; ++round) {
    const FnInfo I = analyze(m, fn_idx);
    const StageMap stage(m, fn_idx);
    vector<OpId> subst_ext(m.num_ops());
    vector<uint8_t> affected_seen(m.regions.size(), 0);
    vector<uint32_t> affected_regions;
    int round_producers = 0;

    for (OpId prod_oi : I.ops) {
      const Op prod = m.op(prod_oi);
      if (!fuse_is_pure_elementwise_producer(prod)) continue;

      const ValueId vec = m.out(prod, 0);
      const Type vt = m.type(vec);
      if (vt.rank != 1 || vt.elem != Elem::F64) continue;
      const int64_t vec_len = vt.size();
      if (vec_len <= 1) continue;

      // Preserve long Unary ops (len >= kUnaryKernelMinLen) that lower to SIMD
      // vector kernels (e.g. Exp -> OP_EXPV) instead of fusing scalar calls
      // into loops. Cheap algebraic unary ops (Neg, Square, Fabs) still fuse.
      UnaryKernel uk;
      if (prod.kind == OpKind::Unary && vec_len >= kUnaryKernelMinLen &&
          !fuse_is_cheap_algebraic_producer(prod) && unary_kernel(prod, &uk))
        continue;

      if (stage.of(vec).kind != Stage::Gradient) continue;

      const uint32_t n_uses = I.n_uses(vec);
      if (n_uses == 0) continue;
      const bool is_div =
          prod.kind == OpKind::Binary && (BinaryOp)prod.sub == BinaryOp::Div;
      if (is_div) {
        if (n_uses > 2) continue;
        if (I.act(vec)) {
          const ValueId den = m.in(prod, 1);
          const bool nonzero =
              prove_bound_at(m, I, prod_oi, den, /*is_lower=*/true, 0.0,
                             /*strict=*/true) ||
              prove_bound_at(m, I, prod_oi, den, /*is_lower=*/false, 0.0,
                             /*strict=*/true);
          if (!nonzero) continue;
        }
      } else if (n_uses > 1) {
        if (n_uses > kMaxCheapUses || !fuse_is_cheap_algebraic_producer(prod))
          continue;
      }

      bool ins_ok = true;
      bool has_vec_in = false;
      for (int k = 0; k < prod.n_in; ++k) {
        const ValueId in_k = m.in(prod, k);
        const Type it = m.type(in_k);
        const int64_t in_len = it.size();
        if (in_len == 1) continue;
        if (it.rank == 1 && in_len == vec_len) {
          has_vec_in = true;
          continue;
        }
        ins_ok = false;
        break;
      }
      if (!ins_ok) continue;
      if (prod.kind == OpKind::Broadcast &&
          (m.type(m.in(prod, 0)).elem != Elem::F64 ||
           len(m, m.in(prod, 0)) != 1))
        continue;

      const RegionId def_r = I.op_region[prod_oi.v];
      const auto uses = I.users[vec.v];
      if (uses.size() != n_uses) continue;

      bool all_uses_ok = true;
      for (const auto& [use_oi, op_idx] : uses) {
        if (op_idx != 0) {
          all_uses_ok = false;
          break;
        }
        const Op ext = m.op(use_oi);
        if (ext.kind != OpKind::Extract || ext.n_in != 2 || ext.n_out != 1) {
          all_uses_ok = false;
          break;
        }
        const ValueId ext_out = m.out(ext, 0);
        if (m.type(ext_out).elem != Elem::F64 || len(m, ext_out) != 1 ||
            len(m, m.in(ext, 1)) != 1) {
          all_uses_ok = false;
          break;
        }
        if ((ext.flags & kMayThrow) != 0 && !has_vec_in) {
          all_uses_ok = false;
          break;
        }
        const uint32_t rv = root_of(ext_out.v);
        if (rv < root_fused_ops.size() && root_fused_ops[rv] >= kMaxFusedOps) {
          all_uses_ok = false;
          break;
        }

        RegionId r = I.op_region[use_oi.v];
        OpId loop_oi{};
        bool path_ok = true;
        while (r.valid() && r != def_r) {
          const OpId owner = I.region_owner[r.v];
          if (!owner.valid()) {
            path_ok = false;
            break;
          }
          const Op oop = m.op(owner);
          if (oop.kind == OpKind::For) {
            if (loop_oi.valid()) {
              path_ok = false;
              break;
            }
            loop_oi = owner;
          } else if (oop.kind != OpKind::If) {
            path_ok = false;
            break;
          }
          r = I.region_parent[r.v];
        }
        if (!path_ok || r != def_r || !loop_oi.valid()) {
          all_uses_ok = false;
          break;
        }
        const bool is_pairwise_bcast =
            prod.kind == OpKind::Binary && prod.law == 0 &&
            ((BinaryOp)prod.sub == BinaryOp::Add ||
             (BinaryOp)prod.sub == BinaryOp::Sub ||
             (BinaryOp)prod.sub == BinaryOp::Mul) &&
            vec_len > kPairwiseBlock &&
            (len(m, m.in(prod, 0)) == 1 || len(m, m.in(prod, 1)) == 1);
        if (is_pairwise_bcast) {
          const RegionId lbody = m.op(loop_oi).region_id(0);
          bool has_val_if = I.op_region[use_oi.v] != lbody;
          if (!has_val_if) {
            for (OpId boi : m.region(lbody).ops) {
              const Op bop = m.op(boi);
              if (bop.kind == OpKind::If && bop.n_out > 0) {
                has_val_if = true;
                break;
              }
            }
          }
          if (has_val_if) {
            all_uses_ok = false;
            break;
          }
        }
        int64_t lo = 0, hi = -1;
        if (!for_bounds(m, I, m.op(loop_oi), &lo, &hi)) {
          all_uses_ok = false;
          break;
        }
        const int64_t trips = (hi >= lo) ? (hi - lo + 1) : 0;
        if (trips > vec_len) {
          all_uses_ok = false;
          break;
        }
      }
      if (!all_uses_ok) continue;

      for (const auto& [use_oi, _] : uses) {
        subst_ext[use_oi.v] = prod_oi;
        const uint32_t rid = I.op_region[use_oi.v].v;
        if (!affected_seen[rid]) {
          affected_seen[rid] = 1;
          affected_regions.push_back(rid);
        }
      }
      ++round_producers;
    }

    if (round_producers == 0) break;

    for (uint32_t rv : affected_regions) {
      const RegionId r{rv};
      const vector<OpId> old_ops = std::move(m.region(r).ops);
      m.region(r).ops.clear();
      m.region(r).ops.reserve(old_ops.size() + 8);
      Builder b(m);
      b.set_region(r);

      for (OpId oi : old_ops) {
        if (oi.v >= subst_ext.size() || !subst_ext[oi.v].valid()) {
          m.region(r).ops.push_back(oi);
          continue;
        }
        const Op ext = m.op(oi);
        const Op prod = m.op(subst_ext[oi.v]);
        const ValueId idx = m.in(ext, 1);
        const ValueId ext_out = m.out(ext, 0);
        const uint8_t ext_flags = (uint8_t)(ext.flags & kMayThrow);
        const uint32_t root = root_of(ext_out.v);
        if (root >= root_fused_ops.size()) root_fused_ops.resize(root + 1, 0);
        ++root_fused_ops[root];

        if (prod.kind == OpKind::Broadcast) {
          b.emit(OpKind::Copy, 0, {m.in(prod, 0)}, {ext_out}, 0u, 0u, 0u);
          continue;
        }

        vector<ValueId> new_ins;
        new_ins.reserve((size_t)prod.n_in);
        for (int k = 0; k < prod.n_in; ++k) {
          const ValueId in_k = m.in(prod, k);
          if (len(m, in_k) == 1) {
            new_ins.push_back(in_k);
            continue;
          }
          ValueId reused{};
          for (int j = 0; j < k; ++j) {
            if (m.in(prod, j) == in_k) {
              reused = new_ins[(size_t)j];
              break;
            }
          }
          if (reused.valid()) {
            new_ins.push_back(reused);
            continue;
          }
          Type et = Type::scalar(m.type(in_k).elem);
          et.flags = (uint8_t)(m.type(in_k).flags & (kStaticVar | kData));
          const ValueId e =
              b.emit1(OpKind::Extract, 0, {in_k, idx}, et, 0u, 0u, ext_flags);
          if (e.v >= extract_root.size())
            extract_root.resize(e.v + 1, UINT32_MAX);
          extract_root[e.v] = root;
          new_ins.push_back(e);
        }
        b.emit(prod.kind, prod.sub, new_ins, {ext_out}, prod.aux, prod.law,
               prod.flags);
      }
    }

    total_substituted += round_producers;
    pass_dce_and_cleanup(m, fn_idx, stats);
  }
  return total_substituted;
}

}  // namespace

int pass_fuse_loops(Module& m, uint32_t fn_idx, const PassOptions& opt,
                    uint32_t modes, PassStats* stats) {
  if (fn_idx >= m.functions.size()) return 0;
  int total = 0;
  if (modes & kFuseCheckLoops) total += fuse_check_loops_impl(m, fn_idx);
  if (modes & kFuseProducerLoops) total += fuse_producer_loops_impl(m, fn_idx);
  if (modes & kFuseElementwise)
    total += fuse_elementwise_into_loops_impl(m, fn_idx, stats);
  if (modes == kFuseAll) total += localize_dead_col_carried(m, fn_idx);
  if (total > 0) {
    if (opt.const_fold || opt.licm) pass_const_fold_and_licm(m, fn_idx, opt);
    if (opt.cse) pass_cse(m, fn_idx, opt);
    pass_dce_and_cleanup(m, fn_idx, stats);
    mark_block_loops(m, fn_idx);
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "fuse_elementwise_into_loops");
  }
  return total;
}

int pass_merge_check_loops(Module& m, uint32_t fn_idx) {
  if (fn_idx >= m.functions.size()) return 0;
  return fuse_check_loops_impl(m, fn_idx);
}

int pass_fuse_elementwise_into_loops(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt, PassStats* stats) {
  return pass_fuse_loops(m, fn_idx, opt, kFuseElementwise, stats);
}

}  // namespace ir
}  // namespace stanli
