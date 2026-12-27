// StanLIR construction, activity analysis, cleanup passes and compile-time
// structural reverse AD.
//
// Reverse AD keeps every Fwd value that the Bwd reads in its own slot (see
// Container versions below): the Bwd function never writes a Fwd slot, so it
// can run any number of times after one Fwd (multi-sweep) and reads only what
// the Fwd left in place or on the tape.
//
// The tape. A region inside a loop (at any depth) overwrites its values on
// every trip. At the end of each trip of such a region, before its Yield,
// the Fwd pushes the region's values that some pullback reads (one batch);
// the Bwd pops that batch at the start of the region's reverse. An If inside
// a loop pushes its condition on the bit stack after the branch, and a loop
// pushes its trip count on the trip stack after its last trip, so each stack
// pops in exactly the reverse of the push order. A kernel's scratch and the
// elements an in-place Insert overwrites go on the f64 tape where the op
// runs.
//
// In-place Insert. Insert(x, i, v) writes into x's storage when it is the
// last use of x in x's own region. A pullback that still needs x's old value
// gets it from a Bwd-owned copy that the Bwd rebuilds from the saved
// elements; vals is never written in reverse.
//
// Adjoint cells. Values in one class (a Copy of an active value, an in-place
// Insert of an active container) share a cell. A loop or branch region
// zeroes the cells it owns at the start of each reverse trip; adjoints pass
// between loop trips, and from an If's results into a branch, through a
// read, zero, accumulate transfer, which handles permutations and aliasing.
//
// Container versions. The versions of a container that an Insert, an If
// join or a loop carry produces share storage when no two of them are live
// together and the reverse sweep reads none of them (VersionCoalescer), so
// updates and joins need no copy. Versions that also had a cell of their own
// share one cell; the reverse sweep zeroes it where one version's adjoint
// ends and the next one's begins, and a transfer between versions in one
// cell is skipped.
#include <stanli/message_sink.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_block_plan.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_verify.hpp>

// dens::density_bwd, whose summed pullback gen_kernel can emit inline.
#include "../kernels/densities_impl.hpp"
#include "stanlir_passes_internal.hpp"
#include "stanlir_seq_lse_match.hpp"

#include <algorithm>
#include <functional>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace stanli {
namespace ir {

namespace {

// The kernel's scratch_size for a call with the site's sizes. -1: the
// kernel refuses.
int64_t site_scratch_len(const Kernel& k, const KernelSite& s) {
  return k.scratch_size ? k.scratch_size(kernel_shape(s, false)) : 0;
}

}  // namespace

bool bind_kernel_site(uint16_t opcode, uint8_t variant,
                      const std::vector<int64_t>& in_len, int64_t out_len,
                      std::vector<int32_t> idata,
                      std::shared_ptr<const void> udata, KernelSite* site) {
  if (in_len.size() > 6) return false;
  if (is_stdlib_density_id(opcode)) {
    const int n_real = stdlib_density_real_arity(opcode);
    using BwdFn = void (*)(KernelCtx&);
    using ScratchFn = int64_t (*)(const KernelShape&);
    BwdFn bwd = nullptr;
    ScratchFn scratch_fn = nullptr;
    switch (n_real) {
      case 1:
        bwd = &dens::density_bwd<1>;
        scratch_fn = &dens::density_scratch<1>;
        break;
      case 2:
        bwd = &dens::density_bwd<2>;
        scratch_fn = &dens::density_scratch<2>;
        break;
      case 3:
        bwd = &dens::density_bwd<3>;
        scratch_fn = &dens::density_scratch<3>;
        break;
      case 4:
        bwd = &dens::density_bwd<4>;
        scratch_fn = &dens::density_scratch<4>;
        break;
      default:
        return false;
    }
    KernelSite s;
    s.opcode = opcode;
    s.variant = variant;
    s.n_in = (uint8_t)in_len.size();
    s.forward = nullptr;
    s.backward = bwd;
    s.primal_reads = backward_reads_none;
    s.adj_overwrite = nullptr;
    s.idata = std::move(idata);
    s.udata = std::move(udata);
    for (size_t j = 0; j < in_len.size(); ++j) s.in_len[j] = in_len[j];
    s.out_len = out_len;
    s.make_state = nullptr;
    s.stateful = false;
    s.scratch_len = scratch_fn(kernel_shape(s, false));
    if (s.scratch_len < 0) return false;
    *site = std::move(s);
    return true;
  }
  const Kernel* k = find_kernel(opcode);
  if (k == nullptr || k->forward == nullptr) return false;
  KernelSite s;
  s.opcode = opcode;
  s.variant = variant;
  s.n_in = (uint8_t)in_len.size();
  s.forward = k->forward;
  s.backward = k->backward;
  s.primal_reads = k->primal_reads;
  s.adj_overwrite = k->adj_overwrite;
  s.idata = std::move(idata);
  s.udata = std::move(udata);
  for (size_t j = 0; j < in_len.size(); ++j) s.in_len[j] = in_len[j];
  s.out_len = out_len;
  s.make_state = k->make_state;
  s.stateful = k->make_state != nullptr;
  s.scratch_len = site_scratch_len(*k, s);
  if (s.scratch_len < 0) return false;
  *site = std::move(s);
  return true;
}

// ---------------------------------------------------------------------------
// Structure of one function

using pass_detail::f64;
using pass_detail::FnInfo;
using pass_detail::is_control;
using pass_detail::is_loop;
using pass_detail::yield_of;

// ---------------------------------------------------------------------------
// Activity

void compute_activity(Module& m, uint32_t fn_idx) {
  const FnInfo info = pass_detail::analyze(m, fn_idx, /*activity=*/false);
  const Function& fn = m.functions[fn_idx];
  const size_t nv = m.types.size();
  std::vector<std::vector<uint32_t>> fwd(nv), bwd(nv);
  pass_detail::derivative_edges(m, info, [&](ValueId a, ValueId b) {
    fwd[a.v].push_back(b.v);
    bwd[b.v].push_back(a.v);
  });
  std::vector<uint32_t> sinks;
  for (OpId oi : info.ops) {
    // A pullback computes adjoints, not values: nothing in it is active.
    if (info.in_pullback[info.op_region[oi.v].v]) continue;
    const Op op = m.op(oi);
    if (op.kind == OpKind::TargetAdd) {
      sinks.push_back(m.in(op, 0).v);
    } else if (op.kind == OpKind::CallKernel) {
      // Stan Math runs the pullback of every vari on the tape, one that
      // nothing reads with a zero adjoint, which still turns a
      // non-finite partial into NaN (mdivide_left of a singular matrix
      // in an unused transformed parameter). A kernel call that no op
      // reads stays only for its checks (dead_code), so its pullback
      // runs as Stan's would: its outputs are sinks.
      const KernelSite& site = m.sites[op.aux];
      if (site.backward != nullptr && site.adjoint_mask != 0)
        for (int k = 0; k < op.n_out; ++k)
          if (info.users[m.out(op, k).v].empty())
            sinks.push_back(m.out(op, k).v);
    }
    // An op that the model computes but never reads (mark_unread_ops):
    // its pullback runs with a zero adjoint, as Stan's does.
    if (op.flags & kKeepUnread)
      for (int k = 0; k < op.n_out; ++k) sinks.push_back(m.out(op, k).v);
  }
  for (ValueId r : fn.results) sinks.push_back(r.v);
  auto flood = [&](std::vector<uint32_t> stack,
                   const std::vector<std::vector<uint32_t>>& adj) {
    std::vector<uint8_t> seen(nv, 0);
    for (uint32_t v : stack) seen[v] = 1;
    while (!stack.empty()) {
      const uint32_t v = stack.back();
      stack.pop_back();
      for (uint32_t w : adj[v])
        if (!seen[w]) {
          seen[w] = 1;
          stack.push_back(w);
        }
    }
    return seen;
  };
  std::vector<uint32_t> roots;
  for (size_t k = 0; k < fn.params.size(); ++k) {
    const ValueId p = fn.params[k];
    const bool param_active =
        fn.param_active.empty() || fn.param_active.at(k) != 0;
    if (param_active && f64(m, p)) roots.push_back(p.v);
  }
  std::vector<uint32_t> f64_sinks;
  for (uint32_t s : sinks)
    if (f64(m, ValueId{s})) f64_sinks.push_back(s);
  const std::vector<uint8_t> from_param = flood(roots, fwd);
  const std::vector<uint8_t> to_sink = flood(f64_sinks, bwd);
  for (size_t v = 0; v < nv; ++v) {
    if (!info.def_region[v].valid()) continue;
    uint8_t& flags = m.types[v].flags;
    flags = (uint8_t)(flags & ~kNeedsAdjoint);
    if (from_param[v] && to_sink[v] && !info.in_pullback[info.def_region[v].v])
      flags |= kNeedsAdjoint;
  }
  // A kernel's pullback reads the adjoint of every output it has: when one
  // output of a multi-output kernel receives an adjoint (the Jacobian of
  // `lower_bound_jacobian`, say) and another does not (its value, unused),
  // the other still gets a cell, which stays zero.
  // A CustomVjp's pullback likewise takes an adjoint for every output.
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    const bool kernel =
        op.kind == OpKind::CallKernel && m.sites[op.aux].backward != nullptr;
    if (!(kernel || op.kind == OpKind::CustomVjp) || op.n_out < 2) continue;
    bool any = false;
    for (int k = 0; k < op.n_out; ++k)
      any = any || m.type(m.out(op, k)).has(kNeedsAdjoint);
    if (!any) continue;
    for (int k = 0; k < op.n_out; ++k) {
      const ValueId y = m.out(op, k);
      if (f64(m, y) && from_param[y.v]) m.types[y.v].flags |= kNeedsAdjoint;
    }
  }
}

// ---------------------------------------------------------------------------
// Cleanup

namespace {

bool active(const Module& m, ValueId v) {
  return v.valid() && m.type(v).has(kNeedsAdjoint);
}

void prune_adjoint_writes(Module& m, const FnInfo& info) {
  for (RegionId r : info.regions) {
    std::vector<OpId>& ops = m.region(r).ops;
    ops.erase(std::remove_if(ops.begin(), ops.end(),
                             [&](OpId oi) {
                               const Op op = m.op(oi);
                               if (op.kind == OpKind::AdjZero)
                                 return !active(m, m.in(op, 0));
                               if (op.kind != OpKind::AdjAccum) return false;
                               switch ((AdjMode)op.sub) {
                                 case AdjMode::BinaryRule:
                                   return (op.aux >> 16) == 0;
                                 case AdjMode::TernaryRule:
                                   return (op.aux >> 16) == 0;
                                 default:
                                   return !active(m, m.in(op, 0));
                               }
                             }),
              ops.end());
  }
}

}  // namespace

void run_cleanup_passes(Module& m, uint32_t fn_idx) {
  compute_activity(m, fn_idx);
  pass_detail::copy_propagate(m, fn_idx);
  pass_detail::dead_code(m, fn_idx);
  compute_activity(m, fn_idx);
  prune_adjoint_writes(m, pass_detail::analyze(m, fn_idx, /*activity=*/false));
}

// ---------------------------------------------------------------------------
// Layout

namespace {
uint32_t storage_root(const Module& m, uint32_t v) {
  while (v < m.storage_of.size() && m.storage_of[v] != v) v = m.storage_of[v];
  return v;
}
}  // namespace

void note_strict_env_ignored() {
  static std::atomic<bool> said{false};
  const char* v = std::getenv("STANLI_STRICT");
  if (!v || !*v || std::strcmp(v, "0") == 0 || said.exchange(true)) return;
  emit_diagnostic(
      "stanli: STANLI_STRICT is ignored: the strict numeric tier was "
      "removed, and results are held to the default tier (TESTING.md)");
}

namespace {
void contract_fma_impl(Module& m, const std::vector<uint8_t>* skip_ops) {
  // Moving a multiply to its add is safe because every value has its own
  // storage here: AD and version coalescing, which share storage, run later.
  for (size_t v = 0; v < m.storage_of.size(); ++v)
    if (m.storage_of[v] != v)
      throw std::logic_error("StanLIR: contract_fma after storage sharing");
  // Uses of each value by the ops that regions run, plus function results.
  std::vector<uint32_t> uses(m.types.size(), 0);
  for (const Region& r : m.regions)
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) ++uses[m.in(op, k).v];
    }
  for (const Function& f : m.functions)
    for (ValueId r : f.results) ++uses[r.v];
  const auto real = [&](ValueId v) { return m.type(v).elem == Elem::F64; };
  const auto is_mul = [&](const Op& op) {
    return op.kind == OpKind::Binary && op.sub == (uint16_t)BinaryOp::Mul &&
           op.n_in == 2 && op.n_out == 1;
  };
  std::vector<uint32_t> def_pos(m.types.size(), kNone);
  for (Region& r : m.regions) {
    // The position in r.ops of each multiply that r defines.
    for (uint32_t i = 0; i < r.ops.size(); ++i) {
      const Op op = m.op(r.ops[i]);
      if (is_mul(op)) def_pos[m.out(op).v] = i;
    }
    std::vector<uint8_t> fused(r.ops.size(), 0);
    bool any = false;
    for (uint32_t i = 0; i < r.ops.size(); ++i) {
      const OpId add_oi = r.ops[i];
      if (skip_ops && add_oi.v < skip_ops->size() && (*skip_ops)[add_oi.v])
        continue;
      const Op add = m.op(add_oi);
      const bool is_add = add.sub == (uint16_t)BinaryOp::Add;
      if (add.kind != OpKind::Binary || add.n_in != 2 || add.n_out != 1 ||
          (!is_add && add.sub != (uint16_t)BinaryOp::Sub) || add.law != 0 ||
          !real(m.out(add)))
        continue;
      // The operand that a single-use multiply of this region defines
      // earlier (the first such for an add, either for a subtract).
      int which = -1;
      for (int k = 0; k < 2 && which < 0; ++k) {
        const ValueId v = m.in(add, k);
        const uint32_t at = def_pos[v.v];
        if (at == kNone || at >= i || fused[at] || uses[v.v] != 1) continue;
        const Op mul = m.op(r.ops[at]);
        if (mul.law == 0 && real(v) && real(m.in(mul, 0)) && real(m.in(mul, 1)))
          which = k;
      }
      if (which < 0) continue;
      const ValueId prod = m.in(add, which);
      const uint32_t at = def_pos[prod.v];
      const Op mul = m.op(r.ops[at]);
      const ValueId a = m.in(mul, 0), b = m.in(mul, 1);
      const ValueId c = m.in(add, 1 - which);
      // a*b - c = fma(a, b, -c) and c - a*b = fma(-a, b, c); aux carries
      // the negations, which are exact.
      uint32_t aux = kFmaContracted;
      if (!is_add) aux |= which == 0 ? kFmaNegAddend : kFmaNegProduct;
      Op fma = add;
      fma.flags |= (mul.flags & kRequiresCompensatedAdjoint);
      fma.kind = OpKind::Ternary;
      fma.sub = (uint16_t)TernaryOp::Fma;
      fma.aux = aux;
      fma.n_in = 3;
      fma.first_in = (uint32_t)m.operands.size();
      m.operands.push_back(a);
      m.operands.push_back(b);
      m.operands.push_back(c);
      m.replace_op(r.ops[i], fma);
      fused[at] = 1;
      any = true;
    }
    // Forget this region's positions and drop the fused multiplies.
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      if (is_mul(op)) def_pos[m.out(op).v] = kNone;
    }
    if (!any) continue;
    uint32_t n = 0;
    for (uint32_t i = 0; i < r.ops.size(); ++i)
      if (!fused[i]) r.ops[n++] = r.ops[i];
    r.ops.resize(n);
  }
}
}  // namespace

void contract_fma(Module& m) { contract_fma_impl(m, nullptr); }

void layout_values(Module& m) {
  const size_t nv = m.types.size();
  for (size_t v = m.storage_of.size(); v < nv; ++v)
    m.storage_of.push_back((uint32_t)v);
  // Zero-overhead SSA-chained CheckIndex: alias the checked index output to
  // its input's storage slot unless the input is a Const (keeping Const slots
  // non-overlapping for prefill / SlotFacts::consts).
  std::vector<uint8_t> is_const(nv, 0);
  for (const Region& r : m.regions)
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Const && op.n_out == 1)
        is_const[m.out(op, 0).v] = 1;
    }
  for (const Region& r : m.regions)
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::CheckIndex || op.n_in != 1 || op.n_out != 1)
        continue;
      const ValueId in = m.in(op, 0), out = m.out(op, 0);
      if (m.storage_of[out.v] != out.v || is_const[in.v] ||
          m.types[out.v].size() != m.types[in.v].size())
        continue;
      const uint32_t root = storage_root(m, in.v);
      if (root != out.v && !is_const[root]) m.storage_of[out.v] = root;
    }
  m.val_offset.assign(nv, -1);
  // A container starts on a 16-byte boundary, as an Eigen allocation does:
  // an Eigen reduction over an unaligned Map peels scalars up to the first
  // aligned packet, so its grouping, and thus its rounding, would depend on
  // where the value sits (the storage itself is malloc'ed, 16-byte aligned).
  constexpr int64_t kAlign = 2;
  int64_t n = 0;
  for (size_t v = 0; v < nv; ++v)
    if (storage_root(m, (uint32_t)v) == v) {
      const int64_t size = m.types[v].size();
      if (size >= kAlign) n = (n + kAlign - 1) / kAlign * kAlign;
      m.val_offset[v] = n;
      n += size;
    }
  for (size_t v = 0; v < nv; ++v)
    m.val_offset[v] = m.val_offset[storage_root(m, (uint32_t)v)];
  m.n_vals = n;
}

std::vector<AdjRange> touched_adjoint_ranges(const Module& m, uint32_t fn,
                                             const std::vector<ValueId>& also) {
  const Function& f = m.functions[fn];
  std::vector<std::pair<int64_t, int64_t>> cells;
  const auto add = [&](ValueId v) {
    if (v.v >= f.val_to_adj_cell.size()) return;
    const uint32_t c = f.val_to_adj_cell[v.v];
    if (c == kNone) return;
    const int64_t begin = f.adj_cell_offset[c];
    const int64_t len = m.type(v).size();
    if (len > 0) cells.emplace_back(begin, begin + len);
  };
  for (ValueId v : f.params) add(v);
  for (ValueId v : f.results) add(v);
  for (ValueId v : also) add(v);
  std::vector<RegionId> todo;
  if (f.body.valid()) todo.push_back(f.body);
  while (!todo.empty()) {
    const Region& r = m.region(todo.back());
    todo.pop_back();
    for (ValueId a : r.args) add(a);
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) add(m.in(op, k));
      for (int k = 0; k < op.n_out; ++k) add(m.out(op, k));
      for (int k = 0; k < op.n_regions; ++k) todo.push_back(op.region_id(k));
    }
  }
  std::sort(cells.begin(), cells.end());
  std::vector<AdjRange> merged;
  for (const auto& c : cells) {
    if (!merged.empty() && c.first <= merged.back().end)
      merged.back().end = std::max(merged.back().end, c.second);
    else
      merged.push_back({c.first, c.second});
  }
  return merged;
}

// ---------------------------------------------------------------------------
// Version coalescing
//
// An Insert, an If's join and a carried value of a For or a While each make
// a new SSA version of a container. When the old version is dead once the
// new one is defined, the two can live in one storage, and the
// interpreter's copy of the whole container (an out-of-place Insert, a
// branch result, a carried value) disappears. Two values may share storage when
// neither is live where the other is defined. The same versions may also share
// one adjoint cell, if every op that reads one member of a cell class and
// defines another is an Insert of the member (whose pullback then zeroes the
// overwritten element), so that each adjoint is the cell's content at the
// point of its version.

namespace {

// Whether `op` is a Forward CallKernel for plain OP_ADD or OP_SUB whose output
// matches input 0's container size, so output and input 0 may share value
// storage (`a = a +/- b` in place) and adjoint cell (`dA` is `dOut` in place,
// leaving only `dB +/-= dOut`).
bool is_inplace_linear_kernel(const Module& m, const Op& op) {
  if (op.kind != OpKind::CallKernel ||
      op.sub != (uint16_t)KernelCall::Forward || op.n_in != 2 ||
      op.n_out != 1 || op.aux >= m.sites.size())
    return false;
  const KernelSite& s = m.sites[op.aux];
  if ((s.opcode != OP_ADD && s.opcode != OP_SUB) || s.variant != 0 ||
      s.stateful || s.scratch_len != 0 || s.forward == nullptr ||
      s.backward == nullptr || (s.adjoint_mask & 1u) == 0)
    return false;
  const Kernel* k = find_kernel(s.opcode);
  if (k == nullptr || k->forward != s.forward || k->backward != s.backward)
    return false;
  const ValueId x = m.in(op, 0), z = m.in(op, 1), y = m.out(op, 0);
  if (x == z) return false;
  const int64_t sz = m.type(y).size();
  return sz >= 2 && m.type(x).size() == sz;
}

bool is_inplace_linear_op(const Module& m, const Op& op) {
  if (is_inplace_linear_kernel(m, op)) return true;
  if (op.kind == OpKind::Binary &&
      ((BinaryOp)op.sub == BinaryOp::Add ||
       (BinaryOp)op.sub == BinaryOp::Sub) &&
      op.n_in == 2 && op.n_out == 1) {
    const ValueId x = m.in(op, 0), z = m.in(op, 1), y = m.out(op, 0);
    if (x == z) return false;
    const int64_t sz = m.type(y).size();
    return sz >= 2 && m.type(x).size() == sz;
  }
  return false;
}

class VersionCoalescer {
 public:
  VersionCoalescer(const Module& m, uint32_t fn_idx, const FnInfo& info,
                   const std::vector<uint8_t>& excluded)
      : m_(m), info_(info), body_(m.functions[fn_idx].body) {
    const Function& fn = m.functions[fn_idx];
    std::vector<uint8_t> pinned(m.types.size(), 0);
    for (ValueId p : fn.params) pinned[p.v] = 1;
    for (ValueId r : fn.results) pinned[r.v] = 1;
    // Values that other values already share (an in-place Insert).
    for (size_t v = 0; v < m.storage_of.size(); ++v)
      if (m.storage_of[v] != v) {
        pinned[v] = 1;
        pinned[m.storage_of[v]] = 1;
      }
    kidx_.assign(m.types.size(), -1);
    for (RegionId r : info.regions) {
      for (ValueId a : m.region(r).args) consider(a, pinned, excluded);
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::Const || op.kind == OpKind::Arg) continue;
        for (int k = 0; k < op.n_out; ++k)
          consider(m.out(op, k), pinned, excluded);
      }
    }
    words_ = (vals_.size() + 63) / 64;
    live_at_def_.assign(vals_.size(), {});
  }

  bool empty() const { return vals_.empty(); }

  // Finds the classes; `cell_ok[v]` allows v in a shared adjoint cell.
  void run(const std::vector<uint8_t>* cell_ok) {
    free_values();
    live_region(body_, Bits(words_, 0));
    for (auto& l : live_at_def_) std::sort(l.begin(), l.end());
    // The inverse: the definitions at which each candidate is live.
    live_over_.assign(vals_.size(), {});
    for (size_t i = 0; i < vals_.size(); ++i)
      for (int j : live_at_def_[i]) live_over_[(size_t)j].push_back((int)i);
    sroot_.resize(vals_.size());
    croot_.resize(vals_.size());
    for (size_t i = 0; i < vals_.size(); ++i) sroot_[i] = croot_[i] = (int)i;
    copy_groups();
    // Inserts and in-place linear updates (OP_ADD/OP_SUB, Binary Add/Sub)
    // first: they are the copies inside a trip.
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Insert) {
        const ValueId x = m_.in(op, 0);
        bool once = true;
        for (int k = 1; k < op.n_in; ++k) once = once && m_.in(op, k).v != x.v;
        if (once) merge(x, m_.out(op), true, cell_ok);
      } else if (is_inplace_linear_op(m_, op)) {
        merge(m_.in(op, 0), m_.out(op), true, cell_ok);
      }
    }
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::If) {
        for (int b = 0; b < 2; ++b) {
          const std::optional<Op> y = yield_of(m_, m_.region(op, b));
          for (int k = 0; y && k < op.n_out; ++k)
            merge(m_.in(*y, k), m_.out(op, k), true, cell_ok);
        }
      } else if (op.kind == OpKind::For) {
        const Region& body = m_.region(op, 0);
        const std::optional<Op> y = yield_of(m_, body);
        for (int k = 0; y && k < op.n_out; ++k) {
          const ValueId a = body.args[(size_t)k + 1];
          merge(m_.in(*y, k), a, true, cell_ok);
          merge(m_.in(*y, k), m_.out(op, k), true, cell_ok);
          merge(m_.in(op, 2 + k), a, true, cell_ok);
        }
      } else if (op.kind == OpKind::While) {
        // The before region's arguments take the initial values and the
        // after region's Yield; the before region's Yield forwards
        // (condition, values...) to the after region's arguments and, on
        // exit, to the results. The two counts may differ.
        const Region& before = m_.region(op, 0);
        const Region& after = m_.region(op, 1);
        const std::optional<Op> yb = yield_of(m_, before);
        const std::optional<Op> ya = yield_of(m_, after);
        for (int j = 0; yb && j < op.n_out && j + 1 < yb->n_in; ++j) {
          const ValueId f = m_.in(*yb, j + 1);
          if ((size_t)j < after.args.size())
            merge(f, after.args[(size_t)j], true, cell_ok);
          merge(f, m_.out(op, j), true, cell_ok);
        }
        for (int k = 0; k < op.n_in && (size_t)k < before.args.size(); ++k) {
          const ValueId a = before.args[(size_t)k];
          if (ya && k < ya->n_in) merge(m_.in(*ya, k), a, true, cell_ok);
          merge(m_.in(op, k), a, true, cell_ok);
        }
      }
    }
  }

  // Sets Module::storage_of for the storage classes.
  void apply_storage(Module& m) const {
    for (size_t v = m.storage_of.size(); v < m.types.size(); ++v)
      m.storage_of.push_back((uint32_t)v);
    for (size_t i = 0; i < vals_.size(); ++i) {
      const int r = find(sroot_, (int)i);
      if (r != (int)i) m.storage_of[vals_[i]] = vals_[(size_t)r];
    }
  }
  // Calls unite(a, b) for the members of each shared adjoint cell.
  template <class F>
  void cells(F&& unite) const {
    for (size_t i = 0; i < vals_.size(); ++i) {
      const int r = find(croot_, (int)i);
      if (r != (int)i) unite(ValueId{vals_[i]}, ValueId{vals_[(size_t)r]});
    }
  }

 private:
  using Bits = std::vector<uint64_t>;

  void consider(ValueId v, const std::vector<uint8_t>& pinned,
                const std::vector<uint8_t>& excluded) {
    if (m_.type(v).size() < 2 || pinned[v.v] ||
        (v.v < excluded.size() && excluded[v.v]) || kidx_[v.v] >= 0)
      return;
    kidx_[v.v] = (int32_t)vals_.size();
    vals_.push_back(v.v);
  }
  int k(ValueId v) const { return v.v < kidx_.size() ? kidx_[v.v] : -1; }
  static void set(Bits& b, int i) { b[(size_t)i >> 6] |= 1ull << (i & 63); }
  static void reset(Bits& b, int i) {
    b[(size_t)i >> 6] &= ~(1ull << (i & 63));
  }
  static void unite(Bits& a, const Bits& b) {
    for (size_t w = 0; w < a.size(); ++w) a[w] |= b[w];
  }
  void use(Bits& b, ValueId v) const {
    const int i = k(v);
    if (i >= 0) set(b, i);
  }
  void kill(Bits& b, ValueId v) const {
    const int i = k(v);
    if (i >= 0) reset(b, i);
  }
  // The values live where v is defined, but v.
  void define(ValueId v, const Bits& live) {
    const int i = k(v);
    if (i < 0) return;
    std::vector<int>& l = live_at_def_[(size_t)i];
    l.clear();
    for (size_t w = 0; w < live.size(); ++w)
      for (uint64_t bits = live[w]; bits; bits &= bits - 1) {
        const int j = (int)(w * 64 + (size_t)__builtin_ctzll(bits));
        if (j != i) l.push_back(j);
      }
  }

  // Per loop op: the candidates that its regions use and that are defined
  // outside it; they stay live through every trip.
  void free_values() {
    std::vector<OpId> owner(m_.regions.size());
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      for (int r = 0; r < op.n_regions; ++r) owner[op.region_id(r).v] = oi;
    }
    for (size_t i = 0; i < vals_.size(); ++i) {
      const uint32_t v = vals_[i];
      const RegionId home = info_.def_region[v];
      for (const auto& u : info_.users[v]) {
        RegionId r = info_.op_region[u.first.v];
        while (r.valid() && r != home) {
          const OpId o = owner[r.v];
          if (!o.valid()) break;
          if (is_loop(m_.op(o).kind)) {
            if (o.v >= loop_free_.size()) loop_free_.resize(o.v + 1);
            Bits& b = loop_free_[o.v];
            if (b.empty()) b.assign(words_, 0);
            set(b, (int)i);
          }
          r = info_.op_region[o.v];
        }
      }
    }
  }
  Bits loop_free(OpId oi) const {
    return (oi.v >= loop_free_.size() || loop_free_[oi.v].empty())
               ? Bits(words_, 0)
               : loop_free_[oi.v];
  }

  // Backward liveness of the candidates: returns the live set at the
  // region's start, given the live set at its end.
  Bits live_region(RegionId r, Bits live) {
    const std::vector<OpId>& ops = m_.region(r).ops;
    for (size_t p = ops.size(); p-- > 0;) {
      const OpId oi = ops[p];
      const Op op = m_.op(oi);
      for (int j = 0; j < op.n_out; ++j) define(m_.out(op, j), live);
      for (int j = 0; j < op.n_out; ++j) kill(live, m_.out(op, j));
      switch (op.kind) {
        case OpKind::If: {
          const Bits base = live;
          for (int b = 0; b < 2; ++b)
            unite(live, live_region(op.region_id(b), base));
          break;
        }
        case OpKind::For: {
          const RegionId body = op.region_id(0);
          Bits out = live;
          unite(out, loop_free(oi));
          Bits in = live_region(body, out);
          for (ValueId a : m_.region(body).args) define(a, in);
          for (ValueId a : m_.region(body).args) kill(in, a);
          unite(live, in);
          break;
        }
        case OpKind::While: {
          Bits out = live;
          unite(out, loop_free(oi));
          for (int b = 0; b < 2; ++b) {
            const RegionId reg = op.region_id(b);
            Bits in = live_region(reg, out);
            for (ValueId a : m_.region(reg).args) define(a, in);
            for (ValueId a : m_.region(reg).args) kill(in, a);
            unite(live, in);
          }
          break;
        }
        case OpKind::Const:
        case OpKind::Arg:
        case OpKind::Unary:
        case OpKind::Binary:
        case OpKind::Ternary:
        case OpKind::Cmp:
        case OpKind::Select:
        case OpKind::Cast:
        case OpKind::Extract:
        case OpKind::Insert:
        case OpKind::Gather:
        case OpKind::ScatterAdd:
        case OpKind::Broadcast:
        case OpKind::Reshape:
        case OpKind::Concat:
        case OpKind::Reduce:
        case OpKind::CallKernel:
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
          break;
      }
      for (int j = 0; j < op.n_in; ++j) use(live, m_.in(op, j));
    }
    return live;
  }

  static int find(std::vector<int>& root, int i) {
    while (root[(size_t)i] != i) {
      root[(size_t)i] = root[(size_t)root[(size_t)i]];
      i = root[(size_t)i];
    }
    return i;
  }
  static int find(const std::vector<int>& root, int i) {
    while (root[(size_t)i] != i) i = root[(size_t)i];
    return i;
  }
  // A root without an entry is a class of one.
  static std::vector<int> class_of(const std::map<int, std::vector<int>>& cls,
                                   int r) {
    auto it = cls.find(r);
    return it == cls.end() ? std::vector<int>{r} : it->second;
  }

  // The interpreter copies the values of an If join, a loop's initial
  // values and a loop's results one at a time. A destination may share
  // storage with the source at its own position only: otherwise one copy
  // could overwrite a source that a later copy reads.
  void copy_groups() {
    auto add = [&](const ValueId* src, const ValueId* dst, size_t n) {
      Group g;
      for (size_t i = 0; i < n; ++i) g.push_back({k(src[i]), k(dst[i])});
      const int id = (int)groups_.size();
      for (const auto& [a, b] : g) {
        if (a >= 0) group_of_[a].push_back(id);
        if (b >= 0) group_of_[b].push_back(id);
      }
      groups_.push_back(std::move(g));
    };
    group_of_.assign(vals_.size(), {});
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      const ValueId* outs = &m_.operands[op.first_out];
      if (op.kind == OpKind::If) {
        for (int b = 0; b < 2; ++b) {
          const std::optional<Op> y = yield_of(m_, m_.region(op, b));
          if (y && y->n_in == op.n_out)
            add(&m_.operands[y->first_in], outs, (size_t)op.n_out);
        }
      } else if (op.kind == OpKind::For) {
        const Region& body = m_.region(op, 0);
        const size_t n = body.args.size() - 1;
        add(&m_.operands[op.first_in + 2], body.args.data() + 1, n);
        add(body.args.data() + 1, outs, n);
      } else if (op.kind == OpKind::While) {
        const Region& before = m_.region(op, 0);
        const Region& after = m_.region(op, 1);
        add(&m_.operands[op.first_in], before.args.data(), before.args.size());
        const std::optional<Op> y = yield_of(m_, before);
        if (y && y->n_in >= 1) {
          const ValueId* fwd = &m_.operands[y->first_in + 1];
          add(fwd, outs, std::min<size_t>((size_t)y->n_in - 1, op.n_out));
          add(fwd, after.args.data(),
              std::min<size_t>((size_t)y->n_in - 1, after.args.size()));
        }
      }
    }
  }
  // Whether a candidate of `small` interferes with one of the class whose
  // root is `large` (interfere() over every pair, from the small side).
  bool interferes(const std::vector<int>& small, int large) {
    for (int j : small) {
      for (int i : live_at_def_[(size_t)j])
        if (find(sroot_, i) == large) return true;
      for (int i : live_over_[(size_t)j])
        if (find(sroot_, i) == large) return true;
    }
    return false;
  }
  // flows_ok of the union of two classes that each pass it, from the small
  // side: a new violation reads a member of one and defines one of the
  // other.
  bool flows_ok_join(std::vector<int>& root, const std::vector<int>& small,
                     int small_root, int large_root) {
    const auto in_union = [&](ValueId v) {
      const int i = k(v);
      if (i < 0) return false;
      const int r = find(root, i);
      return r == small_root || r == large_root;
    };
    const auto allowed = [&](const Op& op, int pos) {
      return ((op.kind == OpKind::Insert || is_inplace_linear_op(m_, op)) &&
              pos == 0) ||
             (op.kind == OpKind::For && pos >= 2) || op.kind == OpKind::While;
    };
    for (int j : small) {
      const uint32_t v = vals_[(size_t)j];
      // An op that reads this member and defines a member of the union.
      for (const auto& u : info_.users[v]) {
        const Op op = m_.op(u.first);
        if (op.kind == OpKind::Yield || allowed(op, u.second)) continue;
        for (int o = 0; o < op.n_out; ++o)
          if (in_union(m_.out(op, o))) return false;
      }
      // The op that defines this member, reading a member of the union.
      if (info_.is_arg[v] || !info_.def_op[v].valid()) continue;
      const Op op = m_.op(info_.def_op[v]);
      if (op.kind == OpKind::Yield) continue;
      for (int p = 0; p < op.n_in; ++p)
        if (!allowed(op, p) && in_union(m_.in(op, p))) return false;
    }
    return true;
  }
  // copies_ok of the union of two classes that each pass it: a new
  // violation lies in a copy group of a member of the small one.
  bool copies_ok_join(const std::vector<int>& small, int small_root,
                      int large_root) {
    const auto in_union = [&](int i) {
      if (i < 0) return false;
      const int r = find(sroot_, i);
      return r == small_root || r == large_root;
    };
    std::set<int> seen;
    for (int i : small)
      for (int g : group_of_[(size_t)i]) {
        if (!seen.insert(g).second) continue;
        const Group& pairs = groups_[(size_t)g];
        for (size_t d = 0; d < pairs.size(); ++d) {
          if (!in_union(pairs[d].second)) continue;
          for (size_t j = 0; j < pairs.size(); ++j) {
            const int src = pairs[j].first;
            if (j != d && in_union(src) && src != pairs[d].first) return false;
          }
        }
      }
    return true;
  }
  // Joins the classes of roots a and b under the smaller root; the member
  // list of the larger class moves, the smaller one's is appended.
  static void join(std::vector<int>& root,
                   std::map<int, std::vector<int>>& classes, int a, int b) {
    std::vector<int> ca = class_of(classes, a);
    std::vector<int> cb = class_of(classes, b);
    if (ca.size() < cb.size()) std::swap(ca, cb);
    ca.insert(ca.end(), cb.begin(), cb.end());
    classes.erase(a);
    classes.erase(b);
    const int r = std::min(a, b);
    root[(size_t)a] = root[(size_t)b] = r;
    classes[r] = std::move(ca);
  }
  // The member list of a class without copying a large one.
  static const std::vector<int>& members(
      const std::map<int, std::vector<int>>& classes, int r,
      std::vector<int>* single) {
    auto it = classes.find(r);
    if (it != classes.end()) return it->second;
    *single = {r};
    return *single;
  }

  void merge(ValueId x, ValueId y, bool cell,
             const std::vector<uint8_t>* cell_ok) {
    const int a = k(x), b = k(y);
    if (a < 0 || b < 0 || m_.type(x).size() != m_.type(y).size()) return;
    const int ra = find(sroot_, a), rb = find(sroot_, b);
    if (ra != rb) {
      std::vector<int> one_a, one_b;
      const std::vector<int>& ca = members(sclasses_, ra, &one_a);
      const std::vector<int>& cb = members(sclasses_, rb, &one_b);
      const bool a_small = ca.size() <= cb.size();
      const std::vector<int>& small = a_small ? ca : cb;
      const int small_root = a_small ? ra : rb;
      const int large_root = a_small ? rb : ra;
      if (interferes(small, large_root)) return;
      if (!flows_ok_join(sroot_, small, small_root, large_root) ||
          !copies_ok_join(small, small_root, large_root))
        return;
      join(sroot_, sclasses_, ra, rb);
    }
    if (!cell || !cell_ok || !(*cell_ok)[x.v] || !(*cell_ok)[y.v]) return;
    const int ca_r = find(croot_, a), cb_r = find(croot_, b);
    if (ca_r == cb_r) return;
    std::vector<int> one_a, one_b;
    const std::vector<int>& ca = members(cclasses_, ca_r, &one_a);
    const std::vector<int>& cb = members(cclasses_, cb_r, &one_b);
    const bool a_small = ca.size() <= cb.size();
    if (!flows_ok_join(croot_, a_small ? ca : cb, a_small ? ca_r : cb_r,
                       a_small ? cb_r : ca_r))
      return;
    join(croot_, cclasses_, ca_r, cb_r);
  }

  const Module& m_;
  const FnInfo& info_;
  RegionId body_;
  std::vector<int32_t> kidx_;
  std::vector<uint32_t> vals_;
  size_t words_ = 0;
  std::vector<std::vector<int>> live_at_def_, live_over_;
  std::vector<Bits> loop_free_;
  std::vector<int> sroot_, croot_;
  std::map<int, std::vector<int>> sclasses_, cclasses_;
  // Copy groups: (source, destination) candidate indices, -1 for others.
  using Group = std::vector<std::pair<int, int>>;
  std::vector<Group> groups_;
  std::vector<std::vector<int>> group_of_;
};

}  // namespace

void coalesce_versions(Module& m, uint32_t fn_idx) {
  const FnInfo info = pass_detail::analyze(m, fn_idx, /*activity=*/false);
  VersionCoalescer c(m, fn_idx, info, {});
  if (c.empty()) return;
  c.run(nullptr);
  c.apply_storage(m);
}

// ---------------------------------------------------------------------------
// Reverse AD

namespace {

struct ScopedValueMap {
  std::vector<ValueId> vals;
  std::vector<std::pair<uint32_t, ValueId>> undo;

  size_t mark() const { return undo.size(); }
  void restore(size_t m) {
    while (undo.size() > m) {
      vals[undo.back().first] = undo.back().second;
      undo.pop_back();
    }
  }
  ValueId get(uint32_t k) const {
    return k < vals.size() ? vals[k] : ValueId{};
  }
  void set(uint32_t k, ValueId v) {
    if (k >= vals.size()) vals.resize(k + 1);
    undo.push_back({k, vals[k]});
    vals[k] = v;
  }
  void set_if_absent(uint32_t k, ValueId v) {
    if (!get(k).valid()) set(k, v);
  }
  void erase(uint32_t k) {
    if (k < vals.size() && vals[k].valid()) set(k, ValueId{});
  }
  struct Guard {
    ScopedValueMap& m;
    size_t saved;
    explicit Guard(ScopedValueMap& m_) : m(m_), saved(m_.mark()) {}
    ~Guard() { m.restore(saved); }
  };
};
using ValueMap = ScopedValueMap;

// The fewest terms (per element of the cell) whose sum folds compensated
// (kCompensated). Measured on the UDF density pilots against 80-digit
// values, a sequential sum is off by up to 12 ULP at 64 terms, 27 at 128
// and 210 at 1000; a compensated one stays within 4. The line sits where
// the LDA loop (400 terms per element, 4110 ULP sequential) and the pilots
// (1000) fold, and where the cost of folding a sum stays under 1%.
// kFoldMinTerms (stanlir_ops.hpp) is 256.

// A For loop's trip count, or a bound on it, from what preparation knows:
// constant and data bounds, and a bound that reads an element of a
// constant or data array (`for (i in 1:J[n])`: at most max(J) trips).
// -1 when neither is known.
int64_t static_trips(const Module& m, const std::vector<OpId>& def_op,
                     const Op& loop) {
  if (loop.kind != OpKind::For || loop.n_in < 2) return -1;
  // The smallest (want_max false) or largest value that v can take.
  std::function<bool(ValueId, bool, double*)> range;
  range = [&](ValueId v, bool want_max, double* x) {
    if (v.v >= def_op.size() || !def_op[v.v].valid()) return false;
    const Op d = m.op(def_op[v.v]);
    const auto values = [&](const double* p, int64_t n) {
      if (!p || n < 1) return false;
      double r = p[0];
      for (int64_t k = 1; k < n; ++k)
        r = want_max ? std::max(r, p[k]) : std::min(r, p[k]);
      *x = r;
      return true;
    };
    const int64_t n = m.type(v).size();
    switch (d.kind) {
      case OpKind::Const:
        return static_cast<uint64_t>(d.aux + n) <= m.pool.size() &&
               values(m.pool.data() + d.aux, n);
      case OpKind::Arg:
        return static_cast<uint64_t>(d.aux + n) <= m.data_pool.size() &&
               values(m.data_pool.data() + d.aux, n);
      case OpKind::Cast:
        return d.sub != (uint16_t)CastOp::ToI1 &&
               range(m.in(d, 0), want_max, x);
      case OpKind::Extract: {
        // Any element of the array.
        const ValueId a = m.in(d, 0);
        if (a.v >= def_op.size() || !def_op[a.v].valid()) return false;
        const Op da = m.op(def_op[a.v]);
        const int64_t na = m.type(a).size();
        if (da.kind == OpKind::Const)
          return static_cast<uint64_t>(da.aux + na) <= m.pool.size() &&
                 values(m.pool.data() + da.aux, na);
        if (da.kind == OpKind::Arg)
          return static_cast<uint64_t>(da.aux + na) <= m.data_pool.size() &&
                 values(m.data_pool.data() + da.aux, na);
        return false;
      }
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Copy:
      case OpKind::Insert:
      case OpKind::Gather:
      case OpKind::ScatterAdd:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Concat:
      case OpKind::Reduce:
      case OpKind::DotRun:
      case OpKind::CallKernel:
      case OpKind::Rng:
      case OpKind::TargetAdd:
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::For:
      case OpKind::While:
      case OpKind::If:
      case OpKind::Yield:
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapeReadF64:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadTrip:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapeReadBit:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
      case OpKind::AdjAccum:
      case OpKind::CheckIndex:
      case OpKind::CustomVjp:
      case OpKind::Count_:
        return false;
    }
    return false;
  };
  double lo, hi;
  if (!range(m.in(loop, 0), false, &lo) || !range(m.in(loop, 1), true, &hi))
    return -1;
  return std::max<int64_t>(0, (int64_t)hi - (int64_t)lo + 1);
}

bool is_density_pullback(const Module& m, const Op& op);
bool summed_density_pullback(const Module& m, const Op& op);

class ReverseAd {
 public:
  ReverseAd(Module& m, uint32_t fn_idx, AdOptions opt)
      : m_(m), fn_idx_(fn_idx), opt_(opt), b_(m) {}

  AdResult run();

 private:
  // --- analysis
  void plan_in_place();
  void plan_cells();
  void plan_versions();
  void plan_unit_seeds();
  void assign_cells();
  void release_defs(OpId oi);
  void release(ValueId v) {
    flush_recip_cell(v);
    if (versioned_[v.v]) b_.emit(OpKind::AdjZero, 0, {v}, {}, 0, 0, kEffect);
  }
  bool is_callback() const {
    return m_.functions[fn_idx_].role == FunctionRole::Callback;
  }
  bool is_scalar_one(ValueId v) const;
  void plan_reciprocals();
  void plan_reciprocals_region(RegionId r, ValueMap& ancestor_inv);
  ValueId get_bwd_recip(OpId oi, const ValueMap& map);
  void add_recip_coeff(ValueId x, ValueId factor, ValueId coeff);
  void flush_recip(ValueId x);
  void flush_recip_cell(ValueId v);
  void flush_all_recips();
  bool pullback(const Op& op) const;
  void mark_reads(OpId oi);
  bool immutable_table(ValueId x) const;
  bool remat_op(OpId oi) const;
  bool remat_alu_op(OpId oi) const;
  bool plan_remat();
  void plan_remat_alu();
  bool has_reverse(OpId oi) const;
  void plan_fused_loops();
  // Whether a loop's forward may add to the cell of v, an active value
  // from outside the loop's body (see plan_fused_loops).
  bool outer_cell_ok(ValueId v, OpId loop) const;
  // Per value: its adjoint is the sweep's seed (plan_unit_seeds).
  std::vector<uint8_t> unit_;
  // plan_fused_loops' pre-order numbering of ops, and per cell class the
  // region that holds all its values and the latest definition among them.
  std::vector<uint32_t> enter_ord_, class_max_ord_;
  std::vector<RegionId> class_owner_;
  void plan_saves();
  bool plan_rev(OpId oi);
  // Adjoints as values: a scalar that one straight-line region defines and
  // uses up gets its adjoint as an SSA value of the Bwd, the sum of its
  // uses' contributions in reverse op order, with no cell to zero, add to
  // and read back.
  void plan_values();
  bool value_rule(OpId oi, int k) const;
  void contribute(ValueId x, ValueId c) {
    if (x.v >= adjv_.size()) adjv_.resize(x.v + 1);
    if (!adjv_[x.v].valid())
      adjv_[x.v] = c;
    else
      adjv_[x.v] = b_.binary(BinaryOp::Add, adjv_[x.v], c);
  }
  // The adjoint of y: its cell, or the sum of its contributions (0 when
  // nothing used it).
  ValueId seed_of(ValueId y) {
    flush_recip_cell(y);
    if (!va_[y.v]) return adj_read(y);
    return (y.v < adjv_.size() && adjv_[y.v].valid()) ? adjv_[y.v]
                                                      : b_.constant(0.0);
  }
  bool va(ValueId v) const { return va_[v.v] != 0; }
  uint32_t cell_class(ValueId v) const {
    uint32_t r = v.v;
    while (uf_[r] != r) r = uf_[r];
    return r;
  }
  bool same_cell(ValueId a, ValueId b) const {
    return active(m_, a) && active(m_, b) && cell_class(a) == cell_class(b);
  }
  ValueId final_version(ValueId v) const {
    while (overwriter_[v.v].valid()) v = m_.out(m_.op(overwriter_[v.v]));
    return v;
  }
  bool reads(const Op& op, uint8_t mask) const;

  // --- Fwd
  void clone_into(RegionId src, RegionId dst, bool emit_yield = true);
  void emit_fused_for(OpId oi, RegionId dst);

  // Reduction loops (match_reduce_loop): a For whose carried values only
  // sum (TwoSum, plain) or Or pure per-trip terms. Its forward is a block
  // loop that adds each term to a scalar cell; its reverse is a block loop
  // that recomputes the body and pulls back each term with the sum's
  // adjoint as the seed, with nothing on the tape.
  struct ReduceLoop {
    OpId oi;
    ReduceLoopShape shape;
    std::vector<ValueId> acc;  // per carry: its cell's value (comp: the pair's)
    RegionId tmpl;             // the forward block body
    // The sums' adjoints are the seed: the forward pulls back each trip
    // (plan_reduce_loops), and there is no reverse loop.
    bool fused = false;
  };
  void plan_reduce_loops();
  void make_reduce_cells();
  void emit_reduce_forward(const ReduceLoop& rl, RegionId dst);
  void gen_reduce_for(const ReduceLoop& rl, ValueMap& map);
  void name_trip_cells(RegionId rr, const std::vector<ValueId>& renamed,
                       const std::vector<OpId>& recomputed);
  const ReduceLoop* reduce_of(OpId oi) const {
    return oi.v < reduce_idx_.size() && reduce_idx_[oi.v] != ~size_t{0}
               ? &reduce_[reduce_idx_[oi.v]]
               : nullptr;
  }
  std::vector<ReduceLoop> reduce_;
  std::vector<size_t> reduce_idx_;

  // --- Bwd
  struct Transfer {
    ValueId src, dst;
  };
  void gen_region(RegionId r, const std::vector<Transfer>& transfers,
                  ValueMap& map, bool skip_owned_zero = false);
  void gen_op(OpId oi, ValueMap& map);
  void gen_insert_op(OpId oi, const Op& op, ValueMap& map);
  void gen_unary_op(OpId oi, const Op& op, ValueId y, ValueId seed,
                    ValueMap& map);
  void gen_binary_op(OpId oi, const Op& op, ValueId y, ValueId seed,
                     ValueMap& map);
  void gen_ternary_op(const Op& op, ValueId y, ValueId seed, ValueMap& map);
  void gen_for(OpId oi, ValueMap& map);
  void gen_while(OpId oi, ValueMap& map);
  void gen_if(OpId oi, ValueMap& map);
  void gen_kernel(const Op& op, ValueMap& map);
  void gen_custom_vjp(const Op& op, ValueMap& map);
  ValueId pv(const ValueMap& map, ValueId v) const {
    const ValueId mv = map.get(v.v);
    return mv.valid() ? mv : v;
  }
  ValueId fresh(ValueId like) {
    Type t = m_.type(like);
    t.flags = 0;
    return b_.new_value(t);
  }
  ValueId adj_read(ValueId v) {
    flush_recip_cell(v);
    settle(v);
    return b_.emit1(OpKind::AdjRead, 0, {v}, [&] {
      Type t = m_.type(v);
      t.flags = 0;
      return t;
    }());
  }
  void accum(AdjMode mode, const std::vector<ValueId>& ins, uint32_t aux = 0,
             uint8_t law = 0) {
    uint8_t flags = kEffect;
    if (mode == AdjMode::InsertPull) {
      flush_recip_cell(ins[1]);
      settle(ins[1]);  // it reads that cell
    }
    if (mode != AdjMode::Assign)
      for (int k = 0; k < 3 && k < (int)ins.size(); ++k)
        if (adj_writes(mode, aux, law, k) &&
            (fold(ins[(size_t)k], per_trip_terms(mode, ins, k, law)) ||
             many(mode, ins, k)))
          flags |= kCompensated;
    b_.emit(OpKind::AdjAccum, (uint16_t)mode, ins, {}, aux, law, flags);
  }
  // The value of v's cell's compensation cell, made on first use; kNone
  // when v has no cell.
  ValueId comp_value(ValueId v);
  // An adjoint op outside every loop that adds at least kFoldMinTerms terms
  // to one element (a vectorized loop's sum into a scalar's cell: a
  // broadcast operand's rule, a scatter, a sum): it folds them
  // compensated, and the compensation reaches the cell when the cell is
  // next read (settle), before a loop, or at the end of the Bwd.
  bool many(AdjMode mode, const std::vector<ValueId>& ins, int k);
  void sync_comp_cells(uint32_t target_fn);
  std::vector<std::pair<ValueId, ValueId>> pending_;  // (cell value, comp)
  bool ensure_pending(ValueId v) {
    if (!loops_.empty() || v.v >= info_.def_region.size() ||
        !info_.def_region[v.v].valid() || !active(m_, v) || va_[v.v])
      return false;
    const ValueId comp = comp_value(v);
    if (comp.v == kNone) return false;
    for (const auto& p : pending_)
      if (p.second.v == comp.v) return true;
    pending_.push_back({v, comp});
    return true;
  }
  void settle(ValueId v);
  void settle_all() {
    for (const auto& p : pending_) flush_comp(p.first, p.second);
    pending_.clear();
  }
  void flush_comp(ValueId cell_v, ValueId comp) {
    const ValueId c = b_.emit1(OpKind::AdjRead, 0, {comp}, [&] {
      Type t = m_.type(comp);
      t.flags = 0;
      return t;
    }());
    b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {cell_v, c}, {}, 0, 0,
            kEffect);
    b_.emit(OpKind::AdjZero, 0, {comp}, {}, 0, 0, kEffect);
  }
  // Folds across loop trips (kCompensated): an addition, inside the reverse
  // of a loop, to the cell of a value from outside the loop, whose cell no
  // value inside the loop shares. Such a cell gets a compensation cell,
  // zeroed before and added to the cell after the outermost loop of the
  // nest that the value is outside of.
  bool inside(RegionId r, RegionId body) const {
    while (r.valid()) {
      if (r == body) return true;
      r = info_.region_parent[r.v];
    }
    return false;
  }
  bool fold(ValueId v, int64_t per_trip = 1);
  int64_t per_trip_terms(AdjMode mode, const std::vector<ValueId>& ins, int k,
                         uint8_t law) const;
  struct OpenLoop {
    RegionId body;
    int64_t trips;                // known at preparation, or -1
    std::vector<uint32_t> flush;  // adjoint cells
  };
  std::vector<OpenLoop> loops_;      // the loops whose reverse is being emitted
  std::vector<ValueId> comp_value_;  // cell -> a value of its comp cell
  ValueId comp_value_of(uint32_t c) const {
    return c < comp_value_.size() ? comp_value_[c] : ValueId{};
  }
  void set_comp_value(uint32_t c, ValueId v) {
    if (c >= comp_value_.size()) comp_value_.resize((size_t)c + 1);
    comp_value_[c] = v;
  }
  std::vector<std::vector<uint32_t>> members_;  // cell -> values
  OpKind pop_kind(OpKind pop, OpKind read) const {
    return opt_.multi_sweep ? read : pop;
  }

  Module& m_;
  uint32_t fn_idx_;
  AdOptions opt_;
  Builder b_;
  FnInfo info_;
  std::vector<OpId> overwriter_;  // value -> in-place Insert
  std::vector<uint8_t> in_place_, save_old_, scratch_push_, push_flag_;
  std::vector<uint8_t> pb_, rev_, needed_;
  // Independent For loops fused into a single Fwd+Bwd loop
  // (FunctionRole::FwdBwd).
  std::vector<uint8_t> fused_for_, fused_body_, tape_repeated_, fused_outer_;
  std::vector<std::pair<OpId, OpId>> for_pairs_;
  std::vector<OpId> bwd_chunk_candidates_;
  // Rematerialization: values the Bwd recomputes instead of saving, and Ifs
  // whose condition it recomputes instead of pushing a bit.
  std::vector<uint8_t> remat_, if_remat_;
  std::vector<uint32_t> uf_;
  std::vector<uint8_t> versioned_;           // in a cell class of plan_versions
  std::vector<std::vector<ValueId>> saves_;  // per region
  std::vector<std::vector<ValueId>> owned_;  // per region: one per class
  std::vector<uint32_t> class_id_;           // per value
  std::vector<uint8_t> va_;                  // adjoint as a value
  std::vector<ValueId>
      adjv_;  // value -> its adjoint so far in the Bwd being emitted
  // Cross-forward/reverse reciprocal CSE (non-Callback only).
  std::vector<ValueId> op_recip_;
  std::vector<uint32_t> inplace_linear_site_;
  struct PendingRecip {
    ValueId factor;
    ValueId coeff;
  };
  // Deferred scalar contributions of the form coeff * r (where r = 1/x is a
  // dominating primal reciprocal) in the current region, factored as
  // (sum_i coeff_i) * r on flush.
  std::vector<PendingRecip> pending_recip_;
  std::vector<uint8_t> has_pending_recip_;
  std::vector<uint32_t> pending_recip_keys_;
  size_t pending_recip_count_ = 0;
};

ValueId ReverseAd::comp_value(ValueId v) {
  Function& fn = m_.functions[fn_idx_];
  if (v.v >= fn.val_to_adj_cell.size() || fn.val_to_adj_cell[v.v] == kNone ||
      !active(m_, v) || (v.v < va_.size() && va_[v.v]))
    return ValueId{kNone};
  const uint32_t cell = fn.val_to_adj_cell[v.v];
  ValueId comp = comp_value_of(cell);
  if (!comp.valid()) {
    // A cell beside it, of its size.
    Type t = m_.type(v);
    t.flags = 0;
    const ValueId c = b_.new_value(t);
    const uint32_t ci = (uint32_t)fn.adj_cell_offset.size();
    fn.adj_cell_offset.push_back(fn.n_adj);
    fn.n_adj += m_.types[c.v].size();
    fn.n_adj_cells = (uint32_t)fn.adj_cell_offset.size();
    fn.val_to_adj_cell.resize(m_.types.size(), kNone);
    fn.val_to_adj_cell[c.v] = ci;
    fn.comp_cell.resize(fn.n_adj_cells, kNone);
    fn.comp_cell[cell] = ci;
    set_comp_value(cell, c);
    comp = c;
  }
  return comp;
}

bool ReverseAd::many(AdjMode mode, const std::vector<ValueId>& ins, int k) {
  if (!loops_.empty() || m_.functions[fn_idx_].role == FunctionRole::Callback)
    return false;
  int seed = -1;
  switch (mode) {
    case AdjMode::Whole:
      seed = 1;
      break;
    case AdjMode::Scatter:
      seed = 1;
      break;
    case AdjMode::GatherFrom:
    case AdjMode::SelectRoute:
      seed = 2;
      break;
    case AdjMode::UnaryRule:
      seed = 3;
      break;
    case AdjMode::BinaryRule:
      seed = 5;
      break;
    case AdjMode::TernaryRule:
      seed = 7;
      break;
    default:
      return false;
  }
  const ValueId dst = ins[(size_t)k];
  const int64_t terms = m_.type(ins[(size_t)seed]).size();
  if (terms < kFoldMinTerms) return false;
  // One element gets every term (a scatter's targets are its own business
  // unless the cell has one element).
  if (m_.type(dst).size() != 1) return false;
  const ValueId comp = comp_value(dst);
  if (comp.v == kNone) return false;
  for (const auto& p : pending_)
    if (p.second.v == comp.v) return true;
  pending_.push_back({dst, comp});
  return true;
}

void ReverseAd::settle(ValueId v) {
  const Function& fn = m_.functions[fn_idx_];
  if (v.v >= fn.val_to_adj_cell.size() || fn.val_to_adj_cell[v.v] == kNone)
    return;
  const uint32_t cell = fn.val_to_adj_cell[v.v];
  for (size_t k = 0; k < pending_.size(); ++k) {
    const ValueId cv = pending_[k].first;
    if (fn.val_to_adj_cell[cv.v] != cell) continue;
    flush_comp(cv, pending_[k].second);
    pending_.erase(pending_.begin() + (ptrdiff_t)k);
    return;
  }
}

// Ensures every compensation cell is initialized whenever its owning adjoint
// cell is initialized (entry for top-level cells, alongside AdjZero/Assign for
// region-owned cells), never clobbered mid-lifetime, and flushed before any
// read of its owning cell (or function exit) if a multi-destination
// kCompensated op wrote to it outside its own fold loop.
void ReverseAd::sync_comp_cells(uint32_t target_fn) {
  Function& fn = m_.functions[target_fn];
  if (fn.comp_cell.empty()) return;
  const uint32_t nc = fn.n_adj_cells;
  const std::vector<int64_t> cell_len = compute_adj_cell_lengths(m_, fn);
  auto comp_of_cell = [&](uint32_t c) -> uint32_t {
    return (c < fn.comp_cell.size()) ? fn.comp_cell[c] : kNone;
  };
  auto make_adj_zero = [&](ValueId v) -> OpId {
    const uint32_t first_in = (uint32_t)m_.operands.size();
    m_.operands.push_back(v);
    Op op;
    op.kind = OpKind::AdjZero;
    op.first_in = first_in;
    op.n_in = 1;
    op.flags = kEffect;
    return m_.add_op(op);
  };
  auto make_partial_adj_zero = [&](ValueId comp_v, const Op& src_op) -> OpId {
    m_.operands.reserve(m_.operands.size() + (size_t)src_op.n_in);
    const uint32_t first_in = (uint32_t)m_.operands.size();
    m_.operands.push_back(comp_v);
    for (int k = 1; k < src_op.n_in; ++k)
      m_.operands.push_back(m_.in(src_op, k));
    Op zop;
    zop.kind = OpKind::AdjZero;
    zop.first_in = first_in;
    zop.n_in = src_op.n_in;
    zop.aux = src_op.aux;
    zop.law = src_op.law;
    zop.flags = kEffect;
    return m_.add_op(zop);
  };
  auto emit_flush_ops = [&](uint32_t c, std::vector<OpId>& out) {
    const ValueId cell_v{members_[c].front()};
    const ValueId comp = comp_value_of(c);
    Type rt = m_.type(comp);
    rt.flags = 0;
    const ValueId rval = b_.new_value(rt);
    {
      const uint32_t fi = (uint32_t)m_.operands.size();
      m_.operands.push_back(comp);
      const uint32_t fo = (uint32_t)m_.operands.size();
      m_.operands.push_back(rval);
      Op rop;
      rop.kind = OpKind::AdjRead;
      rop.first_in = fi;
      rop.n_in = 1;
      rop.first_out = fo;
      rop.n_out = 1;
      out.push_back(m_.add_op(rop));
    }
    {
      const uint32_t fi = (uint32_t)m_.operands.size();
      m_.operands.push_back(cell_v);
      m_.operands.push_back(rval);
      Op aop;
      aop.kind = OpKind::AdjAccum;
      aop.sub = (uint16_t)AdjMode::Whole;
      aop.first_in = fi;
      aop.n_in = 2;
      aop.flags = kEffect;
      out.push_back(m_.add_op(aop));
    }
    out.push_back(make_adj_zero(comp));
  };

  auto touches_adj = [&](auto&& self, OpId oi) -> bool {
    const Op op = m_.op(oi);
    if (op.kind == OpKind::AdjZero || op.kind == OpKind::AdjRead ||
        op.kind == OpKind::AdjAccum)
      return true;
    if (op.kind == OpKind::CallKernel &&
        ((KernelCall)op.sub == KernelCall::BackwardPop ||
         (KernelCall)op.sub == KernelCall::BackwardRead ||
         (KernelCall)op.sub == KernelCall::DensityBackwardPop ||
         (KernelCall)op.sub == KernelCall::DensityBackwardRead))
      return true;
    for (int k = 0; k < op.n_regions; ++k)
      for (OpId sub : m_.region(op.region_id(k)).ops)
        if (self(self, sub)) return true;
    return false;
  };

  // Read-only dirty-bit transfer simulation for computing loop-header
  // fixed-point dirtiness across back-edges before rewriting a For/While loop.
  auto scan_dirty = [&](auto&& self, RegionId r,
                        std::vector<uint8_t>& d) -> void {
    for (OpId oi : m_.region(r).ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::If) {
        std::vector<uint8_t> dt = d, de = d;
        self(self, op.region_id(0), dt);
        self(self, op.region_id(1), de);
        for (uint32_t c = 0; c < nc; ++c) d[c] = dt[c] | de[c];
        continue;
      }
      if (op.kind == OpKind::For || op.kind == OpKind::While) {
        std::vector<uint8_t> d_head = d;
        std::vector<uint8_t> d_exit = d;
        for (;;) {
          std::vector<uint8_t> d_iter = d_head;
          for (int k = 0; k < op.n_regions; ++k) {
            self(self, op.region_id(k), d_iter);
            for (uint32_t c = 0; c < nc; ++c) d_exit[c] |= d_iter[c];
          }
          bool changed = false;
          for (uint32_t c = 0; c < nc; ++c) {
            if (d_iter[c] && !d_head[c]) {
              d_head[c] = 1;
              changed = true;
            }
          }
          if (!changed) break;
        }
        d = std::move(d_exit);
        continue;
      }
      const AdjOpEffects eff = decode_adj_op_effects(m_, fn, cell_len, op);
      for (uint32_t c : eff.reads) {
        if (c < nc && d[c] && comp_of_cell(c) != kNone) d[c] = 0;
      }
      if (op.kind == OpKind::AdjZero && eff.prefix_zero_len < 0) {
        if (eff.unconditional_overwrite) {
          for (const AdjOpEffects::Write& w : eff.writes) {
            if (w.cell < nc && comp_of_cell(w.cell) != kNone) d[w.cell] = 0;
            for (uint32_t c = 0; c < nc; ++c) {
              if (comp_of_cell(c) == w.cell) d[c] = 0;
            }
          }
        }
        continue;
      }
      if (op.kind == OpKind::AdjAccum &&
          static_cast<AdjMode>(op.sub) == AdjMode::Assign) {
        for (const AdjOpEffects::Write& w : eff.writes) {
          if (w.cell < nc && comp_of_cell(w.cell) != kNone) d[w.cell] = 0;
        }
        continue;
      }
      if ((op.flags & kCompensated) != 0) {
        for (const AdjOpEffects::Write& w : eff.writes) {
          if (w.cell < nc && comp_of_cell(w.cell) != kNone) d[w.cell] = 1;
        }
      }
    }
  };

  std::vector<uint8_t> dirty(nc, 0);
  auto walk = [&](auto&& self, RegionId r, std::vector<uint8_t>& d) -> void {
    const std::vector<OpId> orig = m_.region(r).ops;
    std::vector<OpId> out;
    out.reserve(orig.size() + 4);
    bool top_zeroed = (r != fn.body);
    auto emit_top_zeros = [&]() {
      if (top_zeroed) return;
      top_zeroed = true;
      for (uint32_t c = 0; c < nc; ++c) {
        if (comp_of_cell(c) != kNone &&
            fn.adj_cell_offset[c] + cell_len[c] <= fn.n_adj_entry) {
          out.push_back(make_adj_zero(comp_value_of(c)));
        }
      }
    };
    for (OpId oi : orig) {
      if (!top_zeroed && touches_adj(touches_adj, oi)) emit_top_zeros();
      const Op op = m_.op(oi);
      if (op.kind == OpKind::If) {
        std::vector<uint8_t> dt = d, de = d;
        self(self, op.region_id(0), dt);
        self(self, op.region_id(1), de);
        for (uint32_t c = 0; c < nc; ++c) d[c] = dt[c] | de[c];
        out.push_back(oi);
        continue;
      }
      if (op.kind == OpKind::For || op.kind == OpKind::While) {
        std::vector<uint8_t> d_head = d;
        for (;;) {
          std::vector<uint8_t> d_iter = d_head;
          for (int k = 0; k < op.n_regions; ++k) {
            scan_dirty(scan_dirty, op.region_id(k), d_iter);
          }
          bool changed = false;
          for (uint32_t c = 0; c < nc; ++c) {
            if (d_iter[c] && !d_head[c]) {
              d_head[c] = 1;
              changed = true;
            }
          }
          if (!changed) break;
        }
        std::vector<uint8_t> d_exit = d_head;
        std::vector<uint8_t> d_iter = d_head;
        for (int k = 0; k < op.n_regions; ++k) {
          self(self, op.region_id(k), d_iter);
          for (uint32_t c = 0; c < nc; ++c) d_exit[c] |= d_iter[c];
        }
        d = std::move(d_exit);
        out.push_back(oi);
        continue;
      }

      const AdjOpEffects eff = decode_adj_op_effects(m_, fn, cell_len, op);
      for (uint32_t c : eff.reads) {
        if (c < nc && d[c] && comp_of_cell(c) != kNone) {
          emit_flush_ops(c, out);
          d[c] = 0;
        }
      }

      out.push_back(oi);

      if (op.kind == OpKind::AdjZero && eff.prefix_zero_len < 0) {
        if (eff.unconditional_overwrite) {
          for (const AdjOpEffects::Write& w : eff.writes) {
            if (w.cell < nc && comp_of_cell(w.cell) != kNone) {
              out.push_back(make_adj_zero(comp_value_of(w.cell)));
              d[w.cell] = 0;
            }
            for (uint32_t c = 0; c < nc; ++c) {
              if (comp_of_cell(c) == w.cell) d[c] = 0;
            }
          }
        } else {
          for (const AdjOpEffects::Write& w : eff.writes) {
            if (w.cell < nc && comp_of_cell(w.cell) != kNone) {
              out.push_back(make_partial_adj_zero(comp_value_of(w.cell), op));
            }
          }
        }
        continue;
      }

      if (op.kind == OpKind::AdjAccum &&
          static_cast<AdjMode>(op.sub) == AdjMode::Assign) {
        for (const AdjOpEffects::Write& w : eff.writes) {
          if (w.cell < nc && comp_of_cell(w.cell) != kNone) {
            out.push_back(make_adj_zero(comp_value_.at(w.cell)));
            d[w.cell] = 0;
          }
        }
        continue;
      }

      if ((op.flags & kCompensated) != 0) {
        for (const AdjOpEffects::Write& w : eff.writes) {
          if (w.cell < nc && comp_of_cell(w.cell) != kNone) d[w.cell] = 1;
        }
      }
    }
    if (r == fn.body) {
      OpId tail_yield;
      if (!out.empty() && m_.op(out.back()).kind == OpKind::Yield) {
        tail_yield = out.back();
        out.pop_back();
      }
      for (uint32_t c = 0; c < nc; ++c) {
        if (d[c] && comp_of_cell(c) != kNone) {
          emit_flush_ops(c, out);
          d[c] = 0;
        }
      }
      if (tail_yield.valid()) out.push_back(tail_yield);
    }
    m_.region(r).ops = std::move(out);
  };
  walk(walk, fn.body, dirty);
  fn.val_to_adj_cell.resize(m_.types.size(), kNone);
}

int64_t ReverseAd::per_trip_terms(AdjMode mode, const std::vector<ValueId>& ins,
                                  int k, uint8_t law) const {
  int seed = -1;
  switch (mode) {
    case AdjMode::Whole:
    case AdjMode::Scatter:
      seed = 1;
      break;
    case AdjMode::GatherFrom:
    case AdjMode::SelectRoute:
      seed = 2;
      break;
    case AdjMode::UnaryRule:
      seed = 3;
      break;
    case AdjMode::BinaryRule:
      seed = 5;
      break;
    case AdjMode::TernaryRule:
      seed = 7;
      break;
    default:
      return 1;
  }
  if ((size_t)seed >= ins.size()) return 1;
  const ValueId dst = ins[(size_t)k];
  if (mode == AdjMode::Scatter) {
    if (law & kGatherRun) return 1;
    return std::max<int64_t>(1, m_.type(ins[(size_t)seed]).size());
  }
  if (m_.type(dst).size() == 1)
    return std::max<int64_t>(1, m_.type(ins[(size_t)seed]).size());
  return 1;
}

bool ReverseAd::fold(ValueId v, int64_t per_trip) {
  if (loops_.empty() || v.v >= info_.def_region.size() ||
      !info_.def_region[v.v].valid() || !active(m_, v) || va_[v.v])
    return false;
  Function& fn = m_.functions[fn_idx_];
  if (v.v >= fn.val_to_adj_cell.size() || fn.val_to_adj_cell[v.v] == kNone)
    return false;
  const uint32_t cell = fn.val_to_adj_cell[v.v];
  OpenLoop& inner = loops_.back();
  for (uint32_t u : members_[cell])
    if (inside(info_.def_region[u], inner.body)) return false;
  // The terms: per_trip per trip of each loop of the nest that v is outside
  // of. Fewer than kFoldMinTerms, all known at preparation, stay sequential.
  int64_t terms = std::min<int64_t>(std::max<int64_t>(per_trip, 1), INT32_MAX);
  bool outside = false;
  for (const OpenLoop& l : loops_) {
    outside = outside || !inside(info_.def_region[v.v], l.body);
    if (!outside) continue;
    if (l.trips < 0 || terms < 0) {
      terms = -1;
    } else {
      const int64_t lt =
          std::min<int64_t>(std::max<int64_t>(l.trips, 0), INT32_MAX);
      terms = std::min<int64_t>(terms * lt, INT32_MAX);
    }
  }
  const bool req_comp =
      fn.role != FunctionRole::Callback && info_.def_op[v.v].valid() &&
      (m_.op(info_.def_op[v.v]).flags & kRequiresCompensatedAdjoint) != 0;
  if (!req_comp &&
      !folds_compensated(fn.role, terms, m_.type(v).size(),
                         inside(info_.def_region[v.v], loops_.front().body)))
    return false;
  comp_value(v);
  const auto note = [](std::vector<uint32_t>& cells, uint32_t c) {
    if (std::find(cells.begin(), cells.end(), c) == cells.end())
      cells.push_back(c);
  };
  // Added to the cell after the outermost open loop that v is outside of: the
  // fold runs across every trip of the nest. Compensation cell initialization
  // is handled by sync_comp_cells().
  for (OpenLoop& l : loops_)
    if (!inside(info_.def_region[v.v], l.body)) {
      note(l.flush, cell);
      break;
    }
  return true;
}

bool ReverseAd::reads(const Op& op, uint8_t mask) const {
  switch (op.kind) {
    case OpKind::Unary:
      return (unary_reads((UnaryOp)op.sub) & mask) != 0;
    case OpKind::Binary:
      return (binary_reads((BinaryOp)op.sub) & mask) != 0;
    case OpKind::Ternary:
      return (ternary_reads((TernaryOp)op.sub) & mask) != 0;
    case OpKind::Reduce:
      return (reduce_reads((ReduceOp)op.sub) & mask) != 0;
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::DotRun:
    case OpKind::CallKernel:
    case OpKind::Rng:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::CustomVjp:
    case OpKind::Count_:
      return false;
  }
  return false;
}

void ReverseAd::plan_in_place() {
  const Function& fn = m_.functions[fn_idx_];
  std::vector<uint8_t> pinned(m_.types.size(), 0);
  for (ValueId p : fn.params) pinned[p.v] = 1;
  for (ValueId r : fn.results) pinned[r.v] = 1;
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (op.kind != OpKind::Insert) continue;
    const ValueId x = m_.in(op, 0), y = m_.out(op);
    const RegionId r = info_.op_region[oi.v];
    if (info_.in_pullback[r.v]) continue;
    if (pinned[x.v] || info_.def_region[x.v] != r || overwriter_[x.v].valid() ||
        m_.type(x).size() != m_.type(y).size())
      continue;
    if (info_.def_op[x.v].valid()) {
      const OpKind k = m_.op(info_.def_op[x.v]).kind;
      if (k == OpKind::Const || k == OpKind::Arg) continue;
    }
    bool ok = true;
    for (const auto& u : info_.users[x.v]) {
      if (u.first == oi) {
        ok = ok && u.second == 0;
      } else {
        ok = ok && info_.op_region[u.first.v] == r &&
             info_.op_pos[u.first.v] < info_.op_pos[oi.v];
      }
    }
    if (!ok) continue;
    overwriter_[x.v] = oi;
    in_place_[oi.v] = 1;
    m_.storage_of[y.v] = storage_root(m_, x.v);
  }
}

void ReverseAd::plan_cells() {
  uf_.resize(m_.types.size());
  for (size_t v = 0; v < uf_.size(); ++v) uf_[v] = (uint32_t)v;
  auto unite = [&](ValueId a, ValueId b) {
    if (!active(m_, a) || !active(m_, b)) return;
    const uint32_t ra = cell_class(a), rb = cell_class(b);
    if (ra != rb) uf_[std::max(ra, rb)] = std::min(ra, rb);
  };
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (op.kind == OpKind::Copy) unite(m_.in(op, 0), m_.out(op));
    if (op.kind == OpKind::Insert && in_place_[oi.v])
      unite(m_.in(op, 0), m_.out(op));
  }
}

// Container versions that the reverse sweep never reads share storage, and
// those with a cell of their own may share one cell (VersionCoalescer).
void ReverseAd::plan_versions() {
  // An in-place Insert that saves nothing is a version like any other:
  // VersionCoalescer plans it again together with the branch and loop
  // versions around it. The Inserts that save the old element keep their
  // storage, and their values stay out of the coalescing.
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (!in_place_[oi.v]) continue;
    m_.storage_of[m_.out(op).v] = m_.out(op).v;
    if (!save_old_[oi.v]) {
      in_place_[oi.v] = 0;
      overwriter_[m_.in(op, 0).v] = OpId{};
    }
  }
  for (OpId oi : info_.ops)
    if (in_place_[oi.v]) {
      const Op op = m_.op(oi);
      m_.storage_of[m_.out(op).v] = storage_root(m_, m_.in(op, 0).v);
    }
  plan_cells();
  std::vector<uint8_t> excluded(needed_.begin(), needed_.end());
  for (size_t v = 0; v < excluded.size(); ++v) excluded[v] |= remat_[v];
  std::vector<uint32_t> class_size(uf_.size(), 0);
  for (size_t v = 0; v < uf_.size(); ++v)
    ++class_size[cell_class(ValueId{(uint32_t)v})];
  std::vector<uint8_t> cell_ok(m_.types.size(), 0);
  for (size_t v = 0; v < uf_.size(); ++v) {
    const ValueId x{(uint32_t)v};
    cell_ok[v] = active(m_, x) && class_size[cell_class(x)] == 1 && !va_[v] &&
                 !fused_outer_[v];
  }
  VersionCoalescer c(m_, fn_idx_, info_, excluded);
  if (c.empty()) return;
  c.run(&cell_ok);
  c.apply_storage(m_);
  c.cells([&](ValueId a, ValueId b) {
    const uint32_t ra = cell_class(a), rb = cell_class(b);
    if (ra != rb) uf_[std::max(ra, rb)] = std::min(ra, rb);
    versioned_[a.v] = versioned_[b.v] = 1;
  });
}

// A value whose adjoint is the sweep's seed (unit_): a scalar whose one use
// is a TargetAdd, or a plain scalar Add or an If arm's Yield whose output
// holds, in the region that defines it. A TargetAdd adds the seed to the
// adjoint once, an Add passes it on unchanged, an If's output passes it to
// the arm that ran, and a use in another region could run more than once
// per definition. A reduction loop whose sums hold pulls back its trips in
// the forward (plan_reduce_loops).
void ReverseAd::plan_unit_seeds() {
  const Function& fn = m_.functions[fn_idx_];
  const size_t nv = m_.types.size();
  unit_.assign(nv, 0);
  if (opt_.multi_sweep || fn.role != FunctionRole::LogProb) return;
  std::vector<uint8_t> result(nv, 0);
  std::vector<uint8_t>& unit = unit_;
  for (ValueId r : fn.results) result[r.v] = 1;
  const auto scalar = [&](ValueId v) {
    return m_.type(v).elem == Elem::F64 && m_.type(v).size() == 1;
  };
  // Uses follow definitions in the pre-order, so walking it backwards
  // settles an Add's output before the values that it adds. An If's
  // outputs come before its arms, so the walk repeats until none changes.
  for (bool changed = true; changed;) {
    changed = false;
    for (size_t p = info_.ops.size(); p-- > 0;) {
      const Op op = m_.op(info_.ops[p]);
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m_.out(op, j);
        if (unit[y.v] || !active(m_, y) || !scalar(y) || result[y.v] ||
            info_.users[y.v].size() != 1)
          continue;
        const OpId user = info_.users[y.v][0].first;
        const RegionId ur = info_.op_region[user.v];
        if (ur != info_.def_region[y.v]) continue;
        const Op u = m_.op(user);
        bool holds = false;
        if (u.kind == OpKind::TargetAdd) {
          holds = u.n_in == 1;
        } else if (u.kind == OpKind::Binary &&
                   (BinaryOp)u.sub == BinaryOp::Add && u.law == 0 &&
                   u.n_in == 2 && u.n_out == 1) {
          const ValueId a = m_.in(u, 0), b = m_.in(u, 1);
          holds = a != b && scalar(a) && scalar(b) && unit[m_.out(u).v];
        } else if (u.kind == OpKind::Yield) {
          const OpId owner = info_.region_owner[ur.v];
          const int k = info_.users[y.v][0].second;
          if (owner.valid() && m_.op(owner).kind == OpKind::If &&
              k < m_.op(owner).n_out)
            holds = unit[m_.out(m_.op(owner), k).v];
        }
        if (holds) unit[y.v] = 1, changed = true;
      }
    }
  }
}

// A version class's cell holds the adjoint of the member that is live at
// the matching point of the forward. Where the reverse sweep passes the
// definition of a member that does not continue another member in place,
// the cell goes back to zero before the earlier members accumulate.
void ReverseAd::release_defs(OpId oi) {
  const Op op = m_.op(oi);
  if (is_control(op.kind) || op.kind == OpKind::Yield) return;
  for (int k = 0; k < op.n_out; ++k) {
    const ValueId y = m_.out(op, k);
    if (!versioned_[y.v]) continue;
    if ((op.kind == OpKind::Insert || is_inplace_linear_op(m_, op)) &&
        same_cell(m_.in(op, 0), y))
      continue;
    b_.emit(OpKind::AdjZero, 0, {y}, {}, 0, 0, kEffect);
  }
}

// See ReverseAd::va_. The uses must all sit in the defining region, as
// ordinary ops whose contribution to the operand has a rule in plain ops
// (value_rule) or as its Yield; a value in a cell class of several values,
// a container, a kernel output, a result or a region argument keeps its
// cell.
void ReverseAd::plan_values() {
  const Function& fn = m_.functions[fn_idx_];
  va_.assign(m_.types.size(), 0);
  std::vector<uint8_t> pinned(m_.types.size(), 0);
  for (ValueId r : fn.results) pinned[r.v] = 1;
  for (ValueId p : fn.params) pinned[p.v] = 1;
  std::vector<uint32_t> class_size(uf_.size(), 0);
  for (size_t v = 0; v < uf_.size(); ++v)
    ++class_size[cell_class(ValueId{(uint32_t)v})];
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (op.n_out != 1 || op.n_regions != 0 || op.kind == OpKind::CallKernel)
      continue;
    const ValueId v = m_.out(op);
    const Type& t = m_.type(v);
    // A true scalar: a one-element container keeps its cell, which Insert
    // and the other container rules address.
    if (!active(m_, v) || t.elem != Elem::F64 || t.rank != 0 || pinned[v.v] ||
        class_size[cell_class(v)] != 1 || overwriter_[v.v].valid())
      continue;
    const RegionId r = info_.def_region[v.v];
    bool ok = true;
    for (const auto& u : info_.users[v.v])
      ok = ok && info_.op_region[u.first.v] == r &&
           value_rule(u.first, u.second);
    va_[v.v] = ok;
  }
}

// Whether op `oi`'s contribution to the adjoint of operand k has a rule in
// plain ops (gen_op), or there is none.
bool ReverseAd::value_rule(OpId oi, int k) const {
  const Op op = m_.op(oi);
  // A yielded value takes the adjoint of the region argument or result that
  // it becomes (gen_region's transfers).
  if (op.kind == OpKind::Yield) return true;
  if (is_control(op.kind)) return false;
  if (!pb_[oi.v]) return true;
  // gen_custom_vjp contributes each pullback result as a value.
  if (op.kind == OpKind::CustomVjp) return true;
  // A scalar operand of an elementwise op over a container gets the sum of
  // the elements' contributions; the rules here are scalar.
  if (op.n_out != 1 || m_.type(m_.out(op)).rank != 0) return false;
  switch (op.kind) {
    case OpKind::Unary:
      switch ((UnaryOp)op.sub) {
        case UnaryOp::Neg:
        case UnaryOp::Exp:
        case UnaryOp::Log:
        case UnaryOp::Log1p:
        case UnaryOp::Square:
          return true;
        case UnaryOp::Inv:
          return !is_callback();
        default:
          return false;
      }
    case OpKind::Binary:
      switch ((BinaryOp)op.sub) {
        case BinaryOp::Add:
        case BinaryOp::Sub:
        case BinaryOp::Mul:
          return true;
        case BinaryOp::Div:
          return !is_callback() || k == 0 || op.law == kDivSafeGrouping;
        default:
          return false;
      }
    case OpKind::Ternary:
      return op.sub == (uint16_t)TernaryOp::Fma;
    case OpKind::Select:
      return k == 1 || k == 2;
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
    case OpKind::DotRun:
    case OpKind::CallKernel:
    case OpKind::Rng:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::CustomVjp:
    case OpKind::Count_:
      return false;
  }
  return false;
}

void ReverseAd::assign_cells() {
  Function& fn = m_.functions[fn_idx_];
  class_id_.assign(m_.types.size(), kNone);
  fn.val_to_adj_cell.assign(m_.types.size(), kNone);
  fn.adj_cell_offset.clear();
  auto lca = [&](RegionId a, RegionId b) {
    while (a != b) {
      if (info_.region_depth[a.v] > info_.region_depth[b.v])
        a = info_.region_parent[a.v];
      else if (info_.region_depth[b.v] > info_.region_depth[a.v])
        b = info_.region_parent[b.v];
      else {
        a = info_.region_parent[a.v];
        b = info_.region_parent[b.v];
      }
    }
    return a;
  };
  // Compute each cell class's LCA owning region across all its values.
  const size_t n_def = info_.def_region.size();
  std::vector<uint32_t> roots;
  std::vector<RegionId> class_owner(n_def);  // root -> owning region
  for (size_t v = 0; v < n_def; ++v) {
    if (!info_.def_region[v].valid() || !active(m_, ValueId{(uint32_t)v}) ||
        va_[v])
      continue;
    const uint32_t root = cell_class(ValueId{(uint32_t)v});
    const RegionId r = info_.def_region[v];
    if (!class_owner[root].valid()) {
      roots.push_back(root);
      class_owner[root] = r;
    } else {
      class_owner[root] = lca(class_owner[root], r);
    }
  }
  // A class that an If arm owns and a fused loop's forward adds to
  // (outer_cell_ok) must be zero before the arm runs, not when its reverse
  // starts: it is zeroed on entry with the top-level cells.
  std::vector<uint8_t> at_entry(n_def, 0);
  for (size_t v = 0; v < fused_outer_.size(); ++v) {
    if (!fused_outer_[v]) continue;
    const uint32_t root = cell_class(ValueId{(uint32_t)v});
    if (class_owner[root].valid() && class_owner[root] != fn.body &&
        !fused_body_[class_owner[root].v])
      at_entry[root] = 1;
  }
  // Place top-level cells (owned by fn.body) first in [0, fn.n_adj_entry) so
  // run_backward zeroes them in one contiguous pass; region-owned cells sit
  // after and are zeroed lazily by AdjZero when their owning region runs.
  int64_t offset = 0;
  auto assign_root = [&](uint32_t root) {
    class_id_[root] = (uint32_t)fn.adj_cell_offset.size();
    fn.adj_cell_offset.push_back(offset);
    offset += m_.types[root].size();
  };
  auto entry_zeroed = [&](uint32_t root) {
    return class_owner[root] == fn.body || at_entry[root] != 0;
  };
  for (uint32_t root : roots)
    if (entry_zeroed(root)) assign_root(root);
  fn.n_adj_entry = offset;
  for (uint32_t root : roots)
    if (!entry_zeroed(root)) assign_root(root);
  for (size_t v = 0; v < info_.def_region.size(); ++v) {
    if (!info_.def_region[v].valid() || !active(m_, ValueId{(uint32_t)v}) ||
        va_[v])
      continue;
    fn.val_to_adj_cell[v] = class_id_[cell_class(ValueId{(uint32_t)v})];
  }
  fn.n_adj_cells = (uint32_t)fn.adj_cell_offset.size();
  fn.n_adj = offset;
  fn.comp_cell.clear();
  members_.assign(fn.n_adj_cells, {});
  for (size_t v = 0; v < fn.val_to_adj_cell.size(); ++v)
    if (fn.val_to_adj_cell[v] != kNone)
      members_[fn.val_to_adj_cell[v]].push_back((uint32_t)v);
  owned_.assign(m_.regions.size(), {});
  for (uint32_t root : roots)
    if (!at_entry[root]) owned_[class_owner[root].v].push_back(ValueId{root});
}

bool ReverseAd::pullback(const Op& op) const {
  auto act_in = [&](int k) { return active(m_, m_.in(op, k)); };
  const bool out_act = op.n_out > 0 && active(m_, m_.out(op));
  switch (op.kind) {
    case OpKind::Unary:
      return out_act && act_in(0) && unary_has_pullback((UnaryOp)op.sub);
    case OpKind::Binary:
      return out_act && (act_in(0) || act_in(1));
    case OpKind::Ternary:
      return out_act && (act_in(0) || act_in(1) || act_in(2));
    case OpKind::Select:
      return out_act && (act_in(1) || act_in(2));
    case OpKind::Cast:
      return out_act && act_in(0);
    case OpKind::Copy:
      return out_act && act_in(0) && !same_cell(m_.in(op, 0), m_.out(op));
    case OpKind::Extract:
    case OpKind::Gather:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Reduce:
      return out_act && act_in(0);
    case OpKind::Insert:
    case OpKind::ScatterAdd:
    case OpKind::Concat:
      return out_act;
    case OpKind::CallKernel: {
      if (op.sub != (uint16_t)KernelCall::Forward) return false;
      const KernelSite& s = m_.sites[op.aux];
      bool any_out = false, any_in = false;
      for (int k = 0; k < op.n_out; ++k) any_out |= active(m_, m_.out(op, k));
      for (int k = 0; k < op.n_in; ++k) any_in |= act_in(k);
      return s.backward != nullptr && any_out && any_in;
    }
    case OpKind::TargetAdd:
      return act_in(0);
    case OpKind::DotRun:
      return out_act && (act_in(0) || act_in(2));
    case OpKind::CustomVjp: {
      bool any_out = false, any_in = false;
      for (int k = 0; k < op.n_out; ++k) any_out |= active(m_, m_.out(op, k));
      for (int k = 0; k < (int)op.aux; ++k) any_in |= act_in(k);
      return any_out && any_in;
    }
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Rng:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::Count_:
      return false;
  }
  return false;
}

bool ReverseAd::is_scalar_one(ValueId v) const {
  if (!v.valid() || v.v >= info_.def_op.size()) return false;
  const OpId def = info_.def_op[v.v];
  if (!def.valid()) return false;
  const Op op = m_.op(def);
  if (op.kind != OpKind::Const) return false;
  const Type& t = m_.type(v);
  return t.elem == Elem::F64 && t.size() == 1 && m_.pool[op.aux] == 1.0;
}

void ReverseAd::plan_reciprocals() {
  op_recip_.assign(m_.num_ops(), ValueId{});
  if (is_callback()) return;
  const Function& fn = m_.functions[fn_idx_];
  ValueMap empty;
  plan_reciprocals_region(fn.body, empty);
}

void ReverseAd::plan_reciprocals_region(RegionId r, ValueMap& ancestor_inv) {
  auto recip_of = [&](OpId oi) -> std::pair<ValueId, ValueId> {
    const Op op = m_.op(oi);
    if (op.n_out != 1) return {ValueId{}, ValueId{}};
    const ValueId y = m_.out(op);
    if (overwriter_[y.v].valid()) return {ValueId{}, ValueId{}};
    if (m_.type(y).elem != Elem::F64) return {ValueId{}, ValueId{}};
    if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Inv) {
      const ValueId x = m_.in(op, 0);
      if (m_.type(x).elem == Elem::F64) return {x, y};
    } else if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Div &&
               is_scalar_one(m_.in(op, 0))) {
      const ValueId x = m_.in(op, 1);
      if (m_.type(x).elem == Elem::F64) return {x, y};
    }
    return {ValueId{}, ValueId{}};
  };

  // A reciprocal defined in an ancestor before the enclosing control op, or
  // anywhere in this region (Fwd runs the full region and saves needed values
  // at region exit before Bwd runs in reverse), is available throughout this
  // region's reverse sweep. Prefer ancestor entries to avoid extra tape saves.
  const std::vector<OpId>& ops = m_.region(r).ops;
  struct LocalRecip {
    uint64_t key;  // (x.v << 32) | original_index for stable sort
    ValueId y;
  };
  std::vector<LocalRecip> local_recips;
  for (OpId oi : ops) {
    auto [x, y] = recip_of(oi);
    if (x.valid())
      local_recips.push_back(
          {((uint64_t)x.v << 32) | (uint32_t)local_recips.size(), y});
  }
  std::sort(
      local_recips.begin(), local_recips.end(),
      [](const LocalRecip& a, const LocalRecip& b) { return a.key < b.key; });
  local_recips.erase(std::unique(local_recips.begin(), local_recips.end(),
                                 [](const LocalRecip& a, const LocalRecip& b) {
                                   return (uint32_t)(a.key >> 32) ==
                                          (uint32_t)(b.key >> 32);
                                 }),
                     local_recips.end());

  auto find_region_inv = [&](uint32_t xv) -> ValueId {
    const ValueId av = ancestor_inv.get(xv);
    if (av.valid()) return av;
    const auto it = std::lower_bound(local_recips.begin(), local_recips.end(),
                                     xv, [](const LocalRecip& p, uint32_t k) {
                                       return (uint32_t)(p.key >> 32) < k;
                                     });
    return (it != local_recips.end() && (uint32_t)(it->key >> 32) == xv)
               ? it->y
               : ValueId{};
  };

  auto compatible = [&](ValueId rv, ValueId denom) {
    const int64_t sr = m_.type(rv).size(), sd = m_.type(denom).size();
    return sr == sd || sr == 1;
  };

  ValueMap::Guard guard(ancestor_inv);
  for (OpId oi : ops) {
    const Op op = m_.op(oi);
    auto [rx, ry] = recip_of(oi);
    if (rx.valid()) ancestor_inv.set_if_absent(rx.v, ry);
    if (pb_[oi.v]) {
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Inv) {
        op_recip_[oi.v] = m_.out(op);
      } else if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log) {
        const ValueId x = m_.in(op, 0);
        const ValueId rv = find_region_inv(x.v);
        if (rv.valid() && compatible(rv, x)) op_recip_[oi.v] = rv;
      } else if (op.kind == OpKind::Binary &&
                 (BinaryOp)op.sub == BinaryOp::Div) {
        const ValueId b = m_.in(op, 1);
        const ValueId rv = find_region_inv(b.v);
        if (rv.valid() && compatible(rv, b)) op_recip_[oi.v] = rv;
      }
    }
    if (is_control(op.kind)) {
      for (int k = 0; k < op.n_regions; ++k)
        plan_reciprocals_region(op.region_id(k), ancestor_inv);
    }
  }
}

void ReverseAd::mark_reads(OpId oi) {
  const Op op = m_.op(oi);
  auto need = [&](ValueId v) { needed_[v.v] = 1; };
  if (!is_callback()) {
    const ValueId r = op_recip_[oi.v];
    if (op.kind == OpKind::Unary) {
      if (r.valid()) {
        need(r);
        return;
      }
    } else if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Div) {
      need(r.valid() ? r : m_.in(op, 1));
      if (active(m_, m_.in(op, 1))) need(m_.out(op));
      return;
    }
  }
  switch (op.kind) {
    case OpKind::Unary:
    case OpKind::Binary:
    case OpKind::Ternary:
    case OpKind::Reduce: {
      const bool mul_like =
          (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Mul) ||
          (op.kind == OpKind::Ternary && (TernaryOp)op.sub == TernaryOp::Fma);
      if (mul_like) {
        if (active(m_, m_.in(op, 1))) need(m_.in(op, 0));
        if (active(m_, m_.in(op, 0))) need(m_.in(op, 1));
      } else {
        for (int k = 0; k < op.n_in; ++k)
          if (reads(op, k == 0 ? kReadsA : k == 1 ? kReadsB : kReadsC))
            need(m_.in(op, k));
      }
      if (reads(op, kReadsY)) need(m_.out(op));
      break;
    }
    case OpKind::Select:
      need(m_.in(op, 0));
      break;
    case OpKind::Extract:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
      for (int k = 1; k < op.n_in; ++k)
        if (op.kind != OpKind::ScatterAdd || k == 1) need(m_.in(op, k));
      break;
    case OpKind::Insert:
      for (int k = 1; k + 1 < op.n_in; ++k) need(m_.in(op, k));
      break;
    case OpKind::DotRun:
      // The starts, and each side whose other side takes an adjoint.
      need(m_.in(op, 1));
      need(m_.in(op, 3));
      if (active(m_, m_.in(op, 2))) need(m_.in(op, 0));
      if (active(m_, m_.in(op, 0))) need(m_.in(op, 2));
      break;
    case OpKind::CallKernel: {
      const KernelSite& s = m_.sites[op.aux];
      const BackwardPrimalReads r = kernel_primal_reads(m_, op, s);
      for (int k = 0; k < op.n_in; ++k)
        if (r.input_mask & (1u << k)) need(m_.in(op, k));
      for (int k = 0; k < op.n_out; ++k)
        if (r.output_mask & (1u << k)) need(m_.out(op, k));
      break;
    }
    case OpKind::CustomVjp: {
      // The pullback reads the values that it captures from outside.
      auto scan = [&](auto&& self, RegionId r) -> void {
        for (OpId ioi : m_.region(r).ops) {
          const Op iop = m_.op(ioi);
          for (int k = 0; k < iop.n_in; ++k) {
            const ValueId v = m_.in(iop, k);
            if (!info_.in_pullback[info_.def_region[v.v].v]) need(v);
          }
          for (int k = 0; k < iop.n_regions; ++k) self(self, iop.region_id(k));
        }
      };
      scan(scan, op.region_id(0));
      break;
    }
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Rng:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::Count_:
      break;
  }
}

// Whether x is an Arg or a Const outside every loop, which nothing writes.
bool ReverseAd::immutable_table(ValueId x) const {
  const OpId d = info_.def_op[x.v];
  if (!d.valid() || tape_repeated_[info_.def_region[x.v].v]) return false;
  const OpKind k = m_.op(d).kind;
  return k == OpKind::Arg || k == OpKind::Const;
}

// Whether the Bwd may recompute op `oi` from its operands instead of saving
// its result: a read of an immutable table at scalar indexes or at an
// immutable index vector, or exact scalar integer index arithmetic, a
// comparison of two scalar integers included (the tests of a Select chain
// over an index). Neither can fail in the Bwd, since the Fwd computed the
// same op from the same operands. A vector that a loop computes is never an
// operand, since an Insert may overwrite it in place before the Bwd runs.
bool ReverseAd::remat_op(OpId oi) const {
  const Op op = m_.op(oi);
  if (op.n_out != 1 || op.n_regions != 0) return false;
  switch (op.kind) {
    case OpKind::Extract:
    case OpKind::Gather: {
      // The table must be immutable, and so must each index that is not a
      // scalar: an Insert may write a vector in place after the Fwd reads
      // it, and the Bwd would then read the vector it wrote.
      if (!immutable_table(m_.in(op, 0))) return false;
      for (int k = 1; k < op.n_in; ++k) {
        const ValueId i = m_.in(op, k);
        if (m_.type(i).rank != 0 && !immutable_table(i)) return false;
      }
      return true;
    }
    case OpKind::Binary:
      // Scalars only (check operand ranks too, since length-1 vector operands
      // can yield a scalar result type).
      if (m_.type(m_.out(op)).rank != 0 || m_.type(m_.in(op, 0)).rank != 0 ||
          m_.type(m_.in(op, 1)).rank != 0)
        return false;
      switch ((BinaryOp)op.sub) {
        case BinaryOp::IAdd:
        case BinaryOp::ISub:
        case BinaryOp::IMul:
          return true;
        default:
          return false;
      }
    case OpKind::Const:
    case OpKind::Arg:
      return true;
    case OpKind::CheckIndex:
      return m_.type(m_.in(op, 0)).rank == 0;
    case OpKind::Cmp: {
      // Scalars only, for the same reason.
      const Type& a = m_.type(m_.in(op, 0));
      const Type& b = m_.type(m_.in(op, 1));
      return a.elem == Elem::I32 && b.elem == Elem::I32 && a.rank == 0 &&
             b.rank == 0;
    }
    case OpKind::CallKernel:
      return op.sub == (uint16_t)KernelCall::Forward &&
             m_.sites[op.aux].rematerializable &&
             m_.sites[op.aux].backward == nullptr;
    case OpKind::Unary:
    case OpKind::Ternary:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Insert:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
    case OpKind::DotRun:
    case OpKind::Rng:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CustomVjp:
    case OpKind::Count_:
      return false;
  }
  return false;
}

// Marks needed values with a rematerializable definition inside a loop, and
// marks their operands needed in turn. Returns whether anything changed.
bool ReverseAd::plan_remat() {
  bool any = false, changed = true;
  while (changed) {
    changed = false;
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      if (op.n_out != 1) continue;
      const ValueId y = m_.out(op);
      if (!needed_[y.v] || remat_[y.v] ||
          !tape_repeated_[info_.op_region[oi.v].v] || !remat_op(oi))
        continue;
      remat_[y.v] = 1;
      for (int k = 0; k < op.n_in; ++k) needed_[m_.in(op, k).v] = 1;
      changed = any = true;
    }
  }
  return any;
}

// Pure, non-throwing ALU op eligible for cost-bounded tape rematerialization
// when all closure operands are already saved, rematerialized, or outer.
bool ReverseAd::remat_alu_op(OpId oi) const {
  const Op op = m_.op(oi);
  if (op.n_out != 1 || op.n_regions != 0 || (op.flags & (kEffect | kMayThrow)))
    return false;
  switch (op.kind) {
    case OpKind::Const:
      return true;
    case OpKind::Unary:
      switch ((UnaryOp)op.sub) {
        case UnaryOp::Neg:
        case UnaryOp::Fabs:
        case UnaryOp::Square:
        case UnaryOp::Not:
          return true;
        default:
          return false;
      }
    case OpKind::Binary:
      switch ((BinaryOp)op.sub) {
        case BinaryOp::Add:
        case BinaryOp::Sub:
        case BinaryOp::Mul:
        case BinaryOp::IAdd:
        case BinaryOp::ISub:
        case BinaryOp::IMul:
        case BinaryOp::Fmax:
        case BinaryOp::Fmin:
          return true;
        default:
          return false;
      }
    case OpKind::Ternary:
      return (TernaryOp)op.sub == TernaryOp::Fma;
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
      return true;
    case OpKind::Cast:
      return (CastOp)op.sub == CastOp::ToF64 || (CastOp)op.sub == CastOp::ToI1;
    default:
      return false;
  }
}

// Recomputes needed values inside tape-repeated regions via a small closure
// (<= 4 pure ALU ops, each output <= saved word count) whose leaves are
// already saved, already rematerialized, or defined outside every repeated
// loop. Never adds a new TapePushF64 word. Runs after plan_remat()/save_old_
// so needed_ is maximal, and applies identically to joint FwdBwd, split
// Fwd/Bwd, and While-bearing regions.
void ReverseAd::plan_remat_alu() {
  constexpr size_t kMaxRematClosure = 4;
  // Also skip if a needed value is overwritten in place (save_old_ owns it).
  auto is_overwritten = [&](ValueId v) {
    return v.v < overwriter_.size() && overwriter_[v.v].valid();
  };
  // Values rematerialized by this pass (distinct from plan_remat() leaves so
  // chained closures count their full expanded ALU cost against
  // kMaxRematClosure instead of treating prior ALU remats as 0-cost leaves).
  std::vector<uint8_t> alu_remat(m_.types.size(), 0);
  bool changed = true;
  while (changed) {
    changed = false;
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      if (op.n_out != 1) continue;
      const ValueId y = m_.out(op);
      const RegionId r = info_.op_region[oi.v];
      if (!needed_[y.v] || remat_[y.v] || !tape_repeated_[r.v] ||
          is_overwritten(y) || !remat_alu_op(oi))
        continue;
      const int64_t saved_words = m_.type(y).size();
      if (saved_words <= 0) continue;

      std::vector<OpId> closure;
      std::vector<ValueId> outer_leaves;
      std::vector<uint32_t> visited;
      visited.reserve(kMaxRematClosure);
      auto collect = [&](auto&& self, ValueId v, bool is_root) -> bool {
        if (std::find(visited.begin(), visited.end(), v.v) != visited.end())
          return true;
        if (!is_root) {
          if (remat_[v.v] && !alu_remat[v.v]) return true;
          const RegionId dr = info_.def_region[v.v];
          if (!dr.valid() || !tape_repeated_[dr.v]) {
            if (is_overwritten(v)) return false;
            outer_leaves.push_back(v);
            return true;
          }
          if (needed_[v.v] && !remat_[v.v] && !is_overwritten(v)) return true;
        }
        if (is_overwritten(v)) return false;
        const OpId doi = info_.def_op[v.v];
        if (!doi.valid() || info_.def_region[v.v] != r) return false;
        if (closure.size() >= kMaxRematClosure) return false;
        const Op dop = m_.op(doi);
        if (!remat_alu_op(doi) && !remat_op(doi)) return false;
        if (m_.type(v).size() > saved_words) return false;
        for (int k = 0; k < dop.n_in; ++k) {
          const ValueId inp = m_.in(dop, k);
          if (is_overwritten(inp)) return false;
          if (!self(self, inp, false)) return false;
        }
        if (closure.size() >= kMaxRematClosure) return false;
        visited.push_back(v.v);
        closure.push_back(doi);
        return true;
      };

      if (!collect(collect, y, true) || closure.empty()) continue;
      for (ValueId leaf : outer_leaves) needed_[leaf.v] = 1;
      for (OpId coi : closure) {
        const ValueId cy = m_.out(m_.op(coi));
        remat_[cy.v] = 1;
        needed_[cy.v] = 1;
        alu_remat[cy.v] = 1;
      }
      changed = true;
    }
  }
}

// Whether control op `oi` takes part in the reverse sweep for a reason that
// plan_saves cannot change: a pullback inside it, or an active result or
// region argument. plan_rev may add an op only through an overwritten
// container that it saves.
bool ReverseAd::has_reverse(OpId oi) const {
  const Op op = m_.op(oi);
  if (pb_[oi.v]) return true;
  if (!is_control(op.kind)) return false;
  for (int k = 0; k < op.n_out; ++k)
    if (active(m_, m_.out(op, k))) return true;
  for (int r = 0; r < op.n_regions; ++r) {
    for (ValueId a : m_.region(op, r).args)
      if (active(m_, a)) return true;
    for (OpId inner : m_.region(op, r).ops)
      if (has_reverse(inner)) return true;
  }
  return false;
}

// Identifies independent forward For loops (n_out == 0, 1 induction arg, no
// stateful or throwing-backward kernels, outer active reads safely isolated)
// that can execute Fwd and Bwd together inside one loop in
// FunctionRole::FwdBwd.
void ReverseAd::plan_fused_loops() {
  const size_t nv = m_.types.size(), nr = m_.regions.size(), no = m_.num_ops();
  fused_for_.assign(no, 0);
  fused_body_.assign(nr, 0);
  tape_repeated_ = info_.region_repeated;
  fused_outer_.assign(nv, 0);
  const Function& fn = m_.functions[fn_idx_];
  if (!opt_.joint || opt_.multi_sweep || fn.role != FunctionRole::LogProb)
    return;

  std::vector<uint32_t>& enter_ord = enter_ord_;
  enter_ord.assign(no, 0);
  std::vector<uint32_t> exit_ord(no, 0), val_ord(nv, 0);
  uint32_t tick = 1;
  auto number = [&](auto&& self, RegionId r) -> void {
    for (ValueId a : m_.region(r).args) val_ord[a.v] = tick;
    for (OpId oi : m_.region(r).ops) {
      enter_ord[oi.v] = tick++;
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      const uint32_t def_t = op.n_regions > 0 ? tick++ : enter_ord[oi.v];
      for (int k = 0; k < op.n_out; ++k) val_ord[m_.out(op, k).v] = def_t;
      exit_ord[oi.v] = tick;
    }
  };
  number(number, fn.body);

  auto lca = [&](RegionId a, RegionId b) {
    while (a != b) {
      if (info_.region_depth[a.v] > info_.region_depth[b.v])
        a = info_.region_parent[a.v];
      else if (info_.region_depth[b.v] > info_.region_depth[a.v])
        b = info_.region_parent[b.v];
      else {
        a = info_.region_parent[a.v];
        b = info_.region_parent[b.v];
      }
    }
    return a;
  };
  std::vector<RegionId>& class_owner = class_owner_;
  std::vector<uint32_t>& class_max_ord = class_max_ord_;
  class_owner.assign(nv, RegionId{});
  class_max_ord.assign(nv, 0);
  for (size_t v = 0; v < nv; ++v) {
    if (!info_.def_region[v].valid() || !active(m_, ValueId{(uint32_t)v}) ||
        va_[v])
      continue;
    const uint32_t root = cell_class(ValueId{(uint32_t)v});
    if (!class_owner[root].valid())
      class_owner[root] = info_.def_region[v];
    else
      class_owner[root] = lca(class_owner[root], info_.def_region[v]);
    class_max_ord[root] = std::max(class_max_ord[root], val_ord[v]);
  }

  auto plan_region = [&](auto&& self, RegionId r, bool in_non_fused) -> void {
    for (OpId oi : m_.region(r).ops) {
      const Op op = m_.op(oi);
      if (!in_non_fused && op.kind == OpKind::For && !(op.law & kForReverse) &&
          op.n_out == 0 && op.n_regions == 1 &&
          m_.region(op, 0).args.size() == 1 && has_reverse(oi)) {
        const RegionId body = op.region_id(0);
        bool ok = true;
        std::vector<ValueId> outer_reads;
        auto check_body = [&](auto&& cb_self, RegionId br) -> void {
          for (OpId boi : m_.region(br).ops) {
            if (!ok) return;
            const Op bop = m_.op(boi);
            if (bop.kind == OpKind::Rng) {
              ok = false;
              return;
            }
            if (bop.kind == OpKind::CallKernel) {
              const KernelSite& s = m_.sites[bop.aux];
              if (s.stateful || s.make_state) {
                ok = false;
                return;
              }
              if (pb_[boi.v] && !is_density_pullback(m_, bop) && s.may_throw &&
                  !(op.law & kForRowPanel)) {
                ok = false;
                return;
              }
            }
            for (int k = 0; k < bop.n_in; ++k) {
              const ValueId v = m_.in(bop, k);
              if (!active(m_, v) || inside(info_.def_region[v.v], body))
                continue;
              if (!outer_cell_ok(v, oi)) {
                ok = false;
                return;
              }
              outer_reads.push_back(v);
            }
            if (bop.kind == OpKind::CustomVjp) continue;  // its pullback
            for (int k = 0; k < bop.n_regions; ++k)
              cb_self(cb_self, bop.region_id(k));
          }
        };
        check_body(check_body, body);
        if (ok) {
          fused_for_[oi.v] = 1;
          fused_body_[body.v] = 1;
          for (ValueId v : outer_reads) fused_outer_[v.v] = 1;
          self(self, body, false);
          continue;
        }
      }
      if (op.kind == OpKind::CustomVjp) continue;  // its pullback
      const bool next_non_fused = in_non_fused || is_loop(op.kind);
      for (int k = 0; k < op.n_regions; ++k)
        self(self, op.region_id(k), next_non_fused);
    }
  };
  plan_region(plan_region, fn.body, false);

  tape_repeated_.assign(nr, 0);
  auto mark_rep = [&](auto&& self, RegionId r, bool rep) -> void {
    tape_repeated_[r.v] = rep ? 1 : 0;
    for (OpId oi : m_.region(r).ops) {
      const Op op = m_.op(oi);
      const bool child_rep = rep || (is_loop(op.kind) && !fused_for_[oi.v]);
      for (int k = 0; k < op.n_regions; ++k)
        self(self, op.region_id(k), child_rep);
    }
  };
  mark_rep(mark_rep, fn.body, false);
}

// The forward of a fused loop adds to the cells of the active values that
// its body reads from outside. Such a cell must be the value's own (not an
// adjoint as a value, va_), must not be zeroed again before the reverse
// sweep reaches the value's definition, and no value of the class may be
// defined at or after the loop (a later version would take over the cell
// first). Every value of its class sits in the function's body, which
// zeroes nothing; in a fused loop's body, which zeroes its cells before
// each trip's forward; or in an If arm that runs at most once and holds
// the loop, whose cell assign_cells then zeroes on entry with the
// top-level cells instead of when the arm's reverse starts.
bool ReverseAd::outer_cell_ok(ValueId v, OpId loop) const {
  if (va_[v.v]) return false;
  const uint32_t root = cell_class(v);
  const RegionId owner = class_owner_[root];
  if (!owner.valid() || class_max_ord_[root] >= enter_ord_[loop.v])
    return false;
  if (owner == m_.functions[fn_idx_].body || fused_body_[owner.v]) return true;
  const OpId arm_of = info_.region_owner[owner.v];
  return !info_.region_repeated[owner.v] && arm_of.valid() &&
         m_.op(arm_of).kind == OpKind::If &&
         inside(info_.op_region[loop.v], owner);
}

// Which values each looping region saves, and which in-place Inserts save
// the elements they overwrite.
void ReverseAd::plan_saves() {
  for (OpId oi : info_.ops)
    if (pb_[oi.v]) mark_reads(oi);
  // A branch inside a loop whose condition is a rematerializable read
  // recomputes it in the Bwd rather than pushing a bit. Only a branch with
  // a reverse sweep needs its condition: the Fwd pushes every needed value
  // of a loop body, and the Bwd pops them only in a reversed loop. A branch
  // that plan_rev adds later keeps its pushed bit.
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (op.kind != OpKind::If || !tape_repeated_[info_.op_region[oi.v].v] ||
        !has_reverse(oi))
      continue;
    const ValueId c = m_.in(op, 0);
    const OpId d = info_.def_op[c.v];
    if (!d.valid()) continue;
    if (!tape_repeated_[info_.def_region[c.v].v]) {
      if_remat_[oi.v] = 1;  // defined once, outside every tape-repeated loop
    } else if (remat_op(d)) {
      if_remat_[oi.v] = 1;
      needed_[c.v] = 1;
    }
  }
  // An overwritten container that some pullback reads is rebuilt in reverse
  // from its successor, which must then be available too.
  bool changed = true;
  while (changed) {
    changed = plan_remat();
    for (OpId oi : info_.ops) {
      if (!in_place_[oi.v] || save_old_[oi.v]) continue;
      const Op op = m_.op(oi);
      if (!needed_[m_.in(op, 0).v]) continue;
      save_old_[oi.v] = 1;
      for (int k = 1; k + 1 < op.n_in; ++k) needed_[m_.in(op, k).v] = 1;
      needed_[m_.out(op).v] = 1;
      changed = true;
    }
  }
  plan_remat_alu();
  saves_.assign(m_.regions.size(), {});
  std::vector<uint8_t> seen(m_.types.size(), 0);
  for (RegionId r : info_.regions) {
    if (!tape_repeated_[r.v]) continue;
    std::vector<uint32_t> touched;
    auto add = [&](ValueId v) {
      if (!needed_[v.v] || remat_[v.v]) return;
      const ValueId f = final_version(v);
      if (f.v < seen.size() && !seen[f.v]) {
        seen[f.v] = 1;
        touched.push_back(f.v);
        saves_[r.v].push_back(f);
      }
    };
    for (ValueId a : m_.region(r).args) add(a);
    for (OpId oi : m_.region(r).ops) {
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_out; ++k) add(m_.out(op, k));
    }
    for (uint32_t fv : touched) seen[fv] = 0;
  }
}

// Post-order: whether the op takes part in the reverse sweep, and the tape
// pushes of loops and branches.
bool ReverseAd::plan_rev(OpId oi) {
  const Op op = m_.op(oi);
  bool rev = pb_[oi.v] || save_old_[oi.v];
  if (is_control(op.kind)) {
    for (int r = 0; r < op.n_regions; ++r)
      for (OpId inner : m_.region(op, r).ops) rev |= plan_rev(inner);
    for (int k = 0; k < op.n_out; ++k) rev |= active(m_, m_.out(op, k));
    for (int r = 0; r < op.n_regions; ++r)
      for (ValueId a : m_.region(op, r).args) rev |= active(m_, a);
    const bool repeated = tape_repeated_[info_.op_region[oi.v].v] != 0;
    if (rev) {
      if (op.kind == OpKind::While) {
        push_flag_[oi.v] = 1;
      } else if (op.kind == OpKind::If) {
        push_flag_[oi.v] = repeated && !if_remat_[oi.v] ? 1 : 0;
      } else if (repeated && !fused_for_[oi.v] && !reduce_of(oi)) {
        auto varies = [&](ValueId v) {
          const RegionId d = info_.def_region[v.v];
          return d.valid() && tape_repeated_[d.v];
        };
        push_flag_[oi.v] = varies(m_.in(op, 0)) || varies(m_.in(op, 1)) ? 1 : 0;
      }
    }
  }
  if (op.kind == OpKind::CallKernel && pb_[oi.v]) {
    if (m_.sites[op.aux].stateful &&
        info_.region_repeated[info_.op_region[oi.v].v])
      m_.sites[op.aux].state_stack = true;
    if (m_.sites[op.aux].scratch_len > 0 || m_.sites[op.aux].state_stack)
      scratch_push_[oi.v] = 1;
  }
  rev_[oi.v] = rev ? 1 : 0;
  return rev;
}

// Whether a fused For loop body can run in blocks via exec_block_for (scalar
// values only, no nested loops, no tape/scratch ops, no non-forward kernels).
bool block_safe_fused_body(const Module& m, RegionId r) {
  std::vector<RegionId> stack{r};
  while (!stack.empty()) {
    const RegionId cur = stack.back();
    stack.pop_back();
    for (OpId oi : m.region(cur).ops) {
      const Op op = m.op(oi);
      if (is_loop(op.kind) || op.kind == OpKind::Print ||
          op.kind == OpKind::Rng || op.kind == OpKind::FatalError)
        return false;
      if (op.kind == OpKind::TapePushF64 || op.kind == OpKind::TapePopF64 ||
          op.kind == OpKind::TapeReadF64 || op.kind == OpKind::TapePushBit ||
          op.kind == OpKind::TapePopBit || op.kind == OpKind::TapeReadBit ||
          op.kind == OpKind::TapePushTrip || op.kind == OpKind::TapePopTrip ||
          op.kind == OpKind::TapeReadTrip)
        return false;
      if (op.kind == OpKind::If && (op.law & kIfPushBit)) return false;
      if (op.kind == OpKind::Insert && (op.law & kInsertSaveOld)) return false;
      if (op.kind == OpKind::CallKernel &&
          (op.sub != (uint16_t)KernelCall::Forward || m.sites[op.aux].stateful))
        return false;
      for (int k = 0; k < op.n_out; ++k)
        if (m.type(m.out(op, k)).size() != 1) return false;
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
    }
  }
  return true;
}

void ReverseAd::emit_fused_for(OpId oi, RegionId dst) {
  const Op op = m_.op(oi);
  const RegionId src_body = op.region_id(0);
  const ValueId lo = m_.in(op, 0), hi = m_.in(op, 1);
  const uint8_t orig_law = op.law;
  const int64_t trips = static_trips(m_, info_.def_op, op);

  // Check if src_body contains a nested fused For loop; if so, zero cells
  // owned by src_body at trip entry so the nested fused loop sees clean cells.
  bool has_nested_fused = false;
  auto find_nested = [&](auto&& self, RegionId r) -> void {
    for (OpId sub : m_.region(r).ops) {
      if (has_nested_fused) return;
      if (fused_for_[sub.v]) {
        has_nested_fused = true;
        return;
      }
      const Op sop = m_.op(sub);
      for (int k = 0; k < sop.n_regions; ++k) self(self, sop.region_id(k));
    }
  };
  find_nested(find_nested, src_body);

  const RegionId rr{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  m_.region(rr).args = m_.region(src_body).args;

  loops_.push_back({src_body, trips, {}});
  if (has_nested_fused) {
    b_.set_region(rr);
    for (ValueId v : owned_[src_body.v])
      b_.emit(OpKind::AdjZero, 0, {v}, {}, 0, 0, kEffect);
  }
  clone_into(src_body, rr, /*emit_yield=*/false);
  b_.set_region(rr);
  ValueMap empty_map;
  gen_region(src_body, {}, empty_map, /*skip_owned_zero=*/has_nested_fused);
  b_.emit(OpKind::Yield, 0, {}, {});
  const OpenLoop folds = loops_.back();
  loops_.pop_back();

  b_.set_region(dst);
  const uint8_t law =
      ((orig_law & kForBlock) && block_safe_fused_body(m_, rr) ? kForBlock
                                                               : 0) |
      (orig_law & kForRowPanel);
  const OpId fused_oi = b_.emit(OpKind::For, 0, {lo, hi}, {}, 0, law, 0, 1, rr);
  for_pairs_.push_back({oi, fused_oi});
  for (uint32_t c : folds.flush) {
    const ValueId cell_v{members_[c].front()}, comp = comp_value_[c];
    b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole,
            {cell_v, adj_read(comp)}, {}, 0, 0, kEffect);
    b_.emit(OpKind::AdjZero, 0, {comp}, {}, 0, 0, kEffect);
  }
}

// Reduction loops. A For whose carried values only add up (or Or) one
// pure scalar term per trip (match_reduce_loop) runs its forward as a block
// loop that adds each term to a scalar cell, committed lane by lane in trip
// order, so a sum gets the bits of the scalar loop (a TwoSum pair's cell is
// compensated by the same TwoSum). Its reverse is a second block loop, in
// trip order, that recomputes each trip's term and pulls it back with the
// sum's adjoint as the seed: nothing goes on the tape. A loop whose new body
// plan_block_loop refuses keeps its ordinary forward and reverse.
void ReverseAd::plan_reduce_loops() {
  reduce_.clear();
  reduce_idx_.clear();
  const Function& fn = m_.functions[fn_idx_];
  if (!opt_.joint || opt_.multi_sweep || fn.role != FunctionRole::LogProb)
    return;
  auto const_value = [&](ValueId v, double* x) {
    if (v.v >= info_.def_op.size() || !info_.def_op[v.v].valid()) return false;
    const Op d = m_.op(info_.def_op[v.v]);
    if (d.kind != OpKind::Const || m_.type(v).size() != 1) return false;
    *x = m_.pool[d.aux];
    return true;
  };
  // The body ops that the reverse can recompute: scalar values, and a
  // branch that only rejects (the forward has run it already).
  auto recomputable = [&](const Op& x) {
    switch (x.kind) {
      case OpKind::Const:
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast:
      case OpKind::Extract:
      case OpKind::CheckIndex:
        break;
      case OpKind::If: {
        if (x.n_out != 0) return false;
        for (int r = 0; r < x.n_regions; ++r)
          for (OpId ri : m_.region(x.region_id(r)).ops) {
            const OpKind k = m_.op(ri).kind;
            if (k != OpKind::Reject && k != OpKind::Const && k != OpKind::Yield)
              return false;
          }
        return true;
      }
      default:
        return false;
    }
    for (int k = 0; k < x.n_out; ++k)
      if (m_.type(m_.out(x, k)).size() != 1) return false;
    return true;
  };
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (op.kind != OpKind::For || fused_for_[oi.v]) continue;
    bool skip = false;
    for (RegionId r = info_.op_region[oi.v]; r.valid() && !skip;
         r = info_.region_parent[r.v])
      skip = fused_body_[r.v] || info_.in_pullback[r.v];
    if (skip) continue;
    // A loop shorter than one block runs as the JIT's scalar epilogue, where
    // a reduction's cells cost a load and a store per trip that the scalar
    // loop's carried registers do not. Measured with the JIT: +7% to +18%
    // (brms_hurdle_gamma 40 trips, examplemodels_cjs_mnl_ran 19,
    // stanguide_map_rect_logistic 12), against -10% to -47% in the
    // interpreter.
    const int64_t trips = static_trips(m_, info_.def_op, op);
    if (trips >= 0 && trips < 48) continue;
    ReduceLoopShape shape;
    if (!match_reduce_loop(m_, oi, &shape, &info_.def_op)) continue;
    const RegionId body = op.region_id(0);
    const Region br = m_.region(body);  // a copy: regions grow below
    const int nc = op.n_out;
    bool ok = true;
    for (int k = 0; k < nc && ok; ++k) {
      const ValueId o = m_.out(op, k);
      const ReduceCarry& c = shape.carries[(size_t)k];
      if (c.kind == ReduceCarry::kMap) {
        // The trips write every element, so the initial vector is dead.
        double lo = 1.0, hi = 0.0;
        ok = const_value(m_.in(op, 0), &lo) && const_value(m_.in(op, 1), &hi) &&
             lo == 0.0 && hi + 1.0 == (double)m_.type(o).size();
        continue;
      }
      // A sum starts at +0.0 and an Or at false, which an AdjZero gives.
      double x = 1.0;
      ok = const_value(m_.in(op, 2 + k), &x) && x == 0.0 && !std::signbit(x);
      if (c.kind == ReduceCarry::kOr) {
        ok = ok && !active(m_, c.term);
      } else if (c.kind != ReduceCarry::kSum) {
        // The pair's sum and compensation meet in one addition and nowhere
        // else, so both have that addition's adjoint.
        ok = ok && info_.users[o.v].size() == 1;
        if (ok && c.kind == ReduceCarry::kTwoSumSum) {
          int j = 0;
          while (j < nc &&
                 !(j != k &&
                   shape.carries[(size_t)j].kind == ReduceCarry::kTwoSumComp &&
                   shape.carries[(size_t)j].term == c.term))
            ++j;
          ok = j < nc && info_.users[m_.out(op, j).v].size() == 1 &&
               info_.users[o.v][0].first ==
                   info_.users[m_.out(op, j).v][0].first &&
               m_.op(info_.users[o.v][0].first).kind == OpKind::Binary &&
               (BinaryOp)m_.op(info_.users[o.v][0].first).sub == BinaryOp::Add;
        }
      }
    }
    std::vector<uint8_t> red(m_.num_ops(), 0);
    for (OpId r : shape.reduction_ops) red[r.v] = 1;
    for (OpId boi : br.ops) {
      if (!ok) break;
      const Op x = m_.op(boi);
      if (red[boi.v] || x.kind == OpKind::Yield) continue;
      ok = recomputable(x);
    }
    if (!ok) continue;

    // The forward body: the term ops, then each term added to its cell.
    ReduceLoop rl;
    rl.oi = oi;
    rl.shape = shape;
    rl.acc.resize((size_t)nc);
    for (int k = 0; k < nc; ++k)
      rl.acc[(size_t)k] =
          b_.new_value(shape.carries[(size_t)k].kind == ReduceCarry::kMap
                           ? Type::vec((int32_t)m_.type(m_.out(op, k)).size())
                           : Type::scalar(Elem::F64));
    rl.tmpl = RegionId{(uint32_t)m_.regions.size()};
    m_.regions.emplace_back();
    m_.region(rl.tmpl).args = {br.args[0]};
    for (OpId boi : br.ops)
      if (!red[boi.v] && m_.op(boi).kind != OpKind::Yield)
        m_.region(rl.tmpl).ops.push_back(boi);
    const RegionId saved = b_.current_region();
    b_.set_region(rl.tmpl);
    for (int k = 0; k < nc; ++k) {
      const ReduceCarry& c = shape.carries[(size_t)k];
      if (c.kind == ReduceCarry::kTwoSumComp) continue;
      if (c.kind == ReduceCarry::kMap) {
        // AdjAccum::Index operands: (dst, val, idx).
        b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Index,
                {rl.acc[(size_t)k], c.term, br.args[0]}, {}, 0, 0, kEffect);
        continue;
      }
      const ValueId t =
          c.kind == ReduceCarry::kOr ? b_.cast(CastOp::ToF64, c.term) : c.term;
      b_.emit(
          OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {rl.acc[(size_t)k], t},
          {}, 0, 0,
          (uint8_t)(kEffect |
                    (c.kind == ReduceCarry::kTwoSumSum ? kCompensated : 0)));
    }
    b_.emit(OpKind::Yield, 0, {}, {});
    b_.set_region(saved);

    // Whether every engine runs it in blocks: plan it with the cells alone.
    Function probe;
    probe.val_to_adj_cell.assign(m_.types.size(), kNone);
    probe.n_adj = 0;
    for (int k = 0; k < nc; ++k) {
      probe.val_to_adj_cell[rl.acc[(size_t)k].v] = (uint32_t)k;
      probe.adj_cell_offset.push_back(probe.n_adj);
      probe.n_adj += (int64_t)m_.type(rl.acc[(size_t)k]).size();
    }
    probe.n_adj_cells = (uint32_t)nc;
    probe.comp_cell.assign((size_t)nc, kNone);
    for (int k = 0; k < nc; ++k)
      if (shape.carries[(size_t)k].kind == ReduceCarry::kTwoSumSum)
        for (int j = 0; j < nc; ++j)
          if (shape.carries[(size_t)j].kind == ReduceCarry::kTwoSumComp &&
              shape.carries[(size_t)j].term == shape.carries[(size_t)k].term)
            probe.comp_cell[(size_t)k] = (uint32_t)j;
    if (!plan_block_loop(m_, probe, rl.tmpl.v)) {
      m_.region(rl.tmpl).ops.clear();
      continue;
    }

    // When each sum's adjoint is the seed (unit_), each trip's term has
    // the seed as its adjoint before the loop ends, and the forward pulls
    // the trip back as it goes, as a fused loop does (plan_fused_loops).
    // That needs a loop that runs at most once per sweep, whose terms are
    // its own, and whose outer reads may take adjoints in the forward.
    // An outer cell then gets the trips' contributions before those of
    // the ops after the loop, as with any fused loop: in that order, an
    // adjoint whose sum is finite (-1e308 - 1e308 + 1e308) can overflow,
    // as `for (i in 1:N) target += mu * y[i]` already does.
    {
      bool fuse = !info_.region_repeated[info_.op_region[oi.v].v];
      bool seeded = false;
      for (int k = 0; k < nc && fuse; ++k) {
        const ReduceCarry& c = shape.carries[(size_t)k];
        const ValueId o = m_.out(op, k);
        if (c.kind == ReduceCarry::kMap) fuse = false;
        if (c.kind == ReduceCarry::kOr || !active(m_, o)) continue;
        fuse = fuse && unit_[o.v];
        if (c.kind != ReduceCarry::kTwoSumComp && active(m_, c.term)) {
          seeded = true;
          fuse = fuse && inside(info_.def_region[c.term.v], body);
        }
      }
      std::vector<ValueId> outer;
      for (OpId boi : br.ops) {
        if (!fuse || !seeded) break;
        if (red[boi.v]) continue;
        const Op x = m_.op(boi);
        for (int k = 0; k < x.n_in && fuse; ++k) {
          const ValueId v = m_.in(x, k);
          if (!active(m_, v) || inside(info_.def_region[v.v], body)) continue;
          fuse = outer_cell_ok(v, oi);
          outer.push_back(v);
        }
      }
      if (fuse && seeded) {
        rl.fused = true;
        for (ValueId v : outer) fused_outer_[v.v] = 1;
        // AdjMode::Lp adds the seed to a cell.
        for (const ReduceCarry& c : shape.carries)
          if (c.kind != ReduceCarry::kOr && c.kind != ReduceCarry::kTwoSumComp)
            va_[c.term.v] = 0;
      }
    }

    // Nothing in the body goes on the tape; the reverse reads what the
    // body reads from outside it, and the bounds.
    auto untape = [&](auto&& self, RegionId r) -> void {
      tape_repeated_[r.v] = 0;
      for (OpId boi : m_.region(r).ops) {
        const Op x = m_.op(boi);
        for (int k = 0; k < x.n_in; ++k) {
          const ValueId v = m_.in(x, k);
          if (!inside(info_.def_region[v.v], body)) needed_[v.v] = 1;
        }
        for (int k = 0; k < x.n_regions; ++k) self(self, x.region_id(k));
      }
    };
    untape(untape, body);
    needed_[m_.in(op, 0).v] = needed_[m_.in(op, 1).v] = 1;
    if (oi.v >= reduce_idx_.size()) reduce_idx_.resize(oi.v + 1, ~size_t{0});
    reduce_idx_[oi.v] = reduce_.size();
    reduce_.push_back(std::move(rl));
  }
  const size_t nv = m_.types.size();
  const size_t no = m_.num_ops();
  const size_t nr = m_.regions.size();
  tape_repeated_.resize(nr, 0);
  fused_body_.resize(nr, 0);
  needed_.resize(nv, 0);
  remat_.resize(nv, 0);
  versioned_.resize(nv, 0);
  overwriter_.resize(nv, OpId{});
  va_.resize(nv, 0);
  fused_outer_.resize(nv, 0);
  in_place_.resize(no, 0);
  save_old_.resize(no, 0);
  scratch_push_.resize(no, 0);
  push_flag_.resize(no, 0);
  pb_.resize(no, 0);
  rev_.resize(no, 0);
  if_remat_.resize(no, 0);
  fused_for_.resize(no, 0);
  op_recip_.resize(no, ValueId{});
}

// The reduction cells, after assign_cells: one per carry, and a TwoSum
// pair's compensation cell beside its sum's.
void ReverseAd::make_reduce_cells() {
  if (reduce_.empty()) return;
  Function& fn = m_.functions[fn_idx_];
  for (uint32_t v = (uint32_t)uf_.size(); v < m_.types.size(); ++v)
    uf_.push_back(v);
  fn.val_to_adj_cell.resize(m_.types.size(), kNone);
  for (const ReduceLoop& rl : reduce_) {
    std::vector<uint32_t> cell(rl.acc.size());
    for (size_t k = 0; k < rl.acc.size(); ++k) {
      cell[k] = (uint32_t)fn.adj_cell_offset.size();
      fn.adj_cell_offset.push_back(fn.n_adj);
      fn.n_adj += m_.type(rl.acc[k]).size();
      fn.val_to_adj_cell[rl.acc[k].v] = cell[k];
      members_.push_back({rl.acc[k].v});
    }
    fn.n_adj_cells = (uint32_t)fn.adj_cell_offset.size();
    fn.comp_cell.resize(fn.n_adj_cells, kNone);
    const auto& cs = rl.shape.carries;
    for (size_t k = 0; k < cs.size(); ++k) {
      if (cs[k].kind != ReduceCarry::kTwoSumSum) continue;
      for (size_t j = 0; j < cs.size(); ++j)
        if (cs[j].kind == ReduceCarry::kTwoSumComp &&
            cs[j].term == cs[k].term) {
          fn.comp_cell[cell[k]] = cell[j];
          set_comp_value(cell[k], rl.acc[j]);
        }
    }
  }
}

void ReverseAd::emit_reduce_forward(const ReduceLoop& rl, RegionId dst) {
  const Op op = m_.op(rl.oi);
  const auto& cs = rl.shape.carries;
  b_.set_region(dst);
  for (size_t k = 0; k < cs.size(); ++k) {
    const ValueId a = rl.acc[k];
    if (cs[k].kind != ReduceCarry::kMap || m_.type(a).size() == 0) {
      b_.emit(OpKind::AdjZero, 0, {a}, {}, 0, 0, kEffect);
      continue;
    }
    // -0.0 + term is term, bit for bit (a signed zero and a NaN too).
    const ValueId nz = b_.broadcast(b_.constant(-0.0), m_.type(a));
    b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Assign, {a, nz}, {}, 0, 0,
            kEffect);
  }
  const RegionId rr{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  const bool is_runtime_for = static_trips(m_, info_.def_op, op) < 0;
  if (!rl.fused) {
    clone_into(rl.tmpl, rr);
    b_.set_region(dst);
    // Keep unfused value-position forward reductions in exact sequential
    // trip order so reassociation cannot flip finite values into -inf/NaN
    // (e.g. log(sum([1e16, -1e16, 1, 0, ...])) must match forward_double).
    b_.emit(OpKind::For, 0, {m_.in(op, 0), m_.in(op, 1)}, {}, 0, kForBlock, 0,
            1, rr);
  } else {
    // Each trip adds its term to the sums, then pulls the term back with
    // the seed, as gen_reduce_for's reverse loop would with the sums'
    // adjoints.
    const RegionId body = op.region_id(0);
    clone_into(rl.tmpl, rr, /*emit_yield=*/false);
    b_.set_region(rr);
    std::vector<uint8_t> red(m_.num_ops(), 0);
    for (OpId r : rl.shape.reduction_ops) red[r.v] = 1;
    std::vector<uint32_t> skip_cells;
    auto has_skip = [&](uint32_t c) {
      return std::find(skip_cells.begin(), skip_cells.end(), c) !=
             skip_cells.end();
    };
    auto add_skip = [&](uint32_t c) {
      if (!has_skip(c)) skip_cells.push_back(c);
    };
    for (OpId r : rl.shape.reduction_ops) {
      const Op x = m_.op(r);
      for (int k = 0; k < x.n_out; ++k)
        if (active(m_, m_.out(x, k))) add_skip(cell_class(m_.out(x, k)));
    }
    for (size_t k = 1; k < m_.region(body).args.size(); ++k)
      if (active(m_, m_.region(body).args[k]))
        add_skip(cell_class(m_.region(body).args[k]));
    const std::vector<OpId> ops = m_.region(body).ops;
    for (OpId boi : ops) {
      const Op x = m_.op(boi);
      for (int k = 0; k < x.n_out; ++k) {
        const uint32_t ov = m_.out(x, k).v;
        if (ov < adjv_.size()) adjv_[ov] = ValueId{};
      }
    }
    loops_.push_back({body, static_trips(m_, info_.def_op, op), {}});
    for (ValueId v : owned_[body.v])
      if (!has_skip(cell_class(v)))
        b_.emit(OpKind::AdjZero, 0, {v}, {}, 0, 0, kEffect);
    for (size_t k = 0; k < cs.size(); ++k)
      if ((cs[k].kind == ReduceCarry::kTwoSumSum ||
           cs[k].kind == ReduceCarry::kSum) &&
          active(m_, m_.out(op, (int)k)) && active(m_, cs[k].term))
        accum(AdjMode::Lp, {cs[k].term});
    ValueMap none;
    for (size_t k = ops.size(); k-- > 0;) {
      if (red[ops[k].v]) continue;
      if (rev_[ops[k].v]) gen_op(ops[k], none);
      release_defs(ops[k]);
    }
    flush_all_recips();
    settle_all();
    b_.emit(OpKind::Yield, 0, {}, {});
    const OpenLoop folds = loops_.back();
    loops_.pop_back();
    b_.set_region(dst);
    const uint8_t law = block_safe_fused_body(m_, rr) ? kForBlock : 0;
    const OpId fwd_oi = b_.emit(OpKind::For, 0, {m_.in(op, 0), m_.in(op, 1)},
                                {}, 0, law, 0, 1, rr);
    if (is_runtime_for && (law & kForBlock) != 0)
      bwd_chunk_candidates_.push_back(fwd_oi);
    for (uint32_t c : folds.flush) {
      const ValueId cell_v{members_[c].front()}, comp = comp_value_[c];
      b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole,
              {cell_v, adj_read(comp)}, {}, 0, 0, kEffect);
      b_.emit(OpKind::AdjZero, 0, {comp}, {}, 0, 0, kEffect);
    }
  }
  for (size_t k = 0; k < cs.size(); ++k) {
    const ValueId out = m_.out(op, (int)k), acc = rl.acc[k];
    Type rt = m_.type(acc);
    switch (cs[k].kind) {
      case ReduceCarry::kTwoSumSum: {
        // The compensation joins the sum, which is then the pair's value
        // (the scalar loop's sum + comp), and the pair's comp is +0.0.
        size_t j = 0;
        while (cs[j].kind != ReduceCarry::kTwoSumComp ||
               cs[j].term != cs[k].term)
          ++j;
        const ValueId c = b_.emit1(OpKind::AdjRead, 0, {rl.acc[j]}, rt);
        b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {acc, c}, {}, 0, 0,
                kEffect);
        b_.emit(OpKind::AdjZero, 0, {rl.acc[j]}, {}, 0, 0, kEffect);
        b_.emit(OpKind::AdjRead, 0, {acc}, {out});
        break;
      }
      case ReduceCarry::kTwoSumComp:
        b_.emit(OpKind::Copy, 0, {m_.in(op, 2 + (int)k)}, {out});
        break;
      case ReduceCarry::kSum:
      case ReduceCarry::kMap:
        b_.emit(OpKind::AdjRead, 0, {acc}, {out});
        break;
      case ReduceCarry::kOr: {
        const ValueId r = b_.emit1(OpKind::AdjRead, 0, {acc}, rt);
        b_.emit(OpKind::Cmp, (uint16_t)CmpOp::Ne, {r, b_.constant(0.0)}, {out});
        break;
      }
    }
  }
}

void ReverseAd::gen_reduce_for(const ReduceLoop& rl, ValueMap& map) {
  const Op op = m_.op(rl.oi);
  const RegionId body = op.region_id(0);
  const auto& cs = rl.shape.carries;
  if (rl.fused) {
    // The forward pulled back the trips; the sums' adjoints are the seed.
    for (size_t k = 0; k < cs.size(); ++k)
      if (active(m_, m_.out(op, (int)k))) release(m_.out(op, (int)k));
    return;
  }
  settle_all();
  // Each term's adjoint is its sum's, or its element's of a map.
  struct Seed {
    ValueId term, adj;
    bool map;
  };
  std::vector<Seed> seeds;
  for (size_t k = 0; k < cs.size(); ++k) {
    const ValueId o = m_.out(op, (int)k);
    if (!active(m_, o)) continue;
    if ((cs[k].kind == ReduceCarry::kTwoSumSum ||
         cs[k].kind == ReduceCarry::kSum || cs[k].kind == ReduceCarry::kMap) &&
        active(m_, cs[k].term))
      seeds.push_back(
          {cs[k].term, adj_read(o), cs[k].kind == ReduceCarry::kMap});
    release(o);
  }
  if (seeds.empty()) return;
  std::vector<uint8_t> red(m_.num_ops(), 0);
  for (OpId r : rl.shape.reduction_ops) red[r.v] = 1;
  std::vector<uint32_t> skip_cells;
  auto has_skip = [&](uint32_t c) {
    return std::find(skip_cells.begin(), skip_cells.end(), c) !=
           skip_cells.end();
  };
  auto add_skip = [&](uint32_t c) {
    if (!has_skip(c)) skip_cells.push_back(c);
  };
  for (size_t k = 1; k < m_.region(body).args.size(); ++k)
    if (active(m_, m_.region(body).args[k]))
      add_skip(cell_class(m_.region(body).args[k]));
  for (OpId r : rl.shape.reduction_ops) {
    const Op x = m_.op(r);
    for (int k = 0; k < x.n_out; ++k)
      if (active(m_, m_.out(x, k))) add_skip(cell_class(m_.out(x, k)));
  }

  const ValueId lo = pv(map, m_.in(op, 0)), hi = pv(map, m_.in(op, 1));
  const RegionId parent = b_.current_region();
  const RegionId rr{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  const ValueId iv0 = m_.region(body).args[0];
  const ValueId iv = fresh(iv0);
  m_.region(rr).args = {iv};
  b_.set_region(rr);
  ValueMap::Guard bm_guard(map);
  map.set(iv0.v, iv);
  const std::vector<OpId> ops = m_.region(body).ops;
  // The trip's values again.
  std::vector<ValueId> renamed(m_.types.size());  // body value -> its copy
  std::vector<OpId> recomputed;
  for (OpId boi : ops) {
    const Op x = m_.op(boi);
    for (int k = 0; k < x.n_out; ++k) {
      const uint32_t ov = m_.out(x, k).v;
      if (ov < adjv_.size()) adjv_[ov] = ValueId{};
    }
    if (red[boi.v] || x.kind == OpKind::Yield || x.kind == OpKind::If) continue;
    if (x.kind == OpKind::CheckIndex) {
      map.set(m_.out(x).v, pv(map, m_.in(x, 0)));
      continue;
    }
    std::vector<ValueId> ins, outs;
    for (int k = 0; k < x.n_in; ++k) ins.push_back(pv(map, m_.in(x, k)));
    for (int k = 0; k < x.n_out; ++k) {
      outs.push_back(fresh(m_.out(x, k)));
      map.set(m_.out(x, k).v, outs.back());
      if (m_.out(x, k).v >= renamed.size()) renamed.resize(m_.out(x, k).v + 1);
      renamed[m_.out(x, k).v] = outs.back();
    }
    recomputed.push_back(
        b_.emit(x.kind, x.sub, ins, outs, x.aux, x.law, x.flags));
  }
  loops_.push_back({body, static_trips(m_, info_.def_op, op), {}});
  for (ValueId v : owned_[body.v])
    if (!has_skip(cell_class(v)))
      b_.emit(OpKind::AdjZero, 0, {v}, {}, 0, 0, kEffect);
  for (const Seed& sd : seeds) {
    const ValueId t = sd.term;
    const ValueId g = sd.map ? b_.extract(sd.adj, {iv}) : sd.adj;
    if (va(t))
      contribute(t, g);
    else
      accum(AdjMode::Whole, {t, g});
  }
  for (size_t k = ops.size(); k-- > 0;) {
    if (red[ops[k].v]) continue;
    if (rev_[ops[k].v]) gen_op(ops[k], map);
    release_defs(ops[k]);
  }
  flush_all_recips();
  settle_all();
  name_trip_cells(rr, renamed, recomputed);
  b_.emit(OpKind::Yield, 0, {}, {});
  b_.set_region(parent);
  const OpenLoop folds = loops_.back();
  loops_.pop_back();
  const OpId bwd_oi =
      b_.emit(OpKind::For, 0, {lo, hi}, {}, 0, kForBlock, 0, 1, rr);
  bwd_chunk_candidates_.push_back(bwd_oi);
  for (uint32_t c : folds.flush) {
    const ValueId cell_v{members_[c].front()}, comp = comp_value_[c];
    b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole,
            {cell_v, adj_read(comp)}, {}, 0, 0, kEffect);
    b_.emit(OpKind::AdjZero, 0, {comp}, {}, 0, 0, kEffect);
  }
}

// The reverse of a reduction loop names each trip's adjoint cells by the
// copies that it defines (so that a block plan sees them as the trip's own,
// as in a forward loop), and a copy needed only as such a name is a
// constant rather than a recomputed value.
void ReverseAd::name_trip_cells(RegionId rr,
                                const std::vector<ValueId>& renamed,
                                const std::vector<OpId>& recomputed) {
  Function& fn = m_.functions[fn_idx_];
  fn.val_to_adj_cell.resize(m_.types.size(), kNone);
  std::vector<uint8_t> is_copy(m_.num_ops(), 0);
  for (OpId oi : recomputed) is_copy[oi.v] = 1;
  std::vector<uint8_t> named(m_.types.size(), 0), used(m_.types.size(), 0);
  for (OpId oi : m_.region(rr).ops) {
    const Op op = m_.op(oi);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId v = m_.in(op, k);
      if (!is_cell_operand(op, k)) {
        if (!is_copy[oi.v]) used[v.v] = 1;
        continue;
      }
      if (v.v >= renamed.size() || !renamed[v.v].valid() ||
          fn.val_to_adj_cell[v.v] == kNone)
        continue;
      const ValueId rv = renamed[v.v];
      m_.operands[op.first_in + (uint32_t)k] = rv;
      fn.val_to_adj_cell[rv.v] = fn.val_to_adj_cell[v.v];
      named[rv.v] = 1;
    }
  }
  for (size_t p = recomputed.size(); p-- > 0;) {
    const Op op = m_.op(recomputed[p]);
    if (op.n_out != 1) continue;
    const ValueId y = m_.out(op);
    if (used[y.v]) {
      for (int k = 0; k < op.n_in; ++k) used[m_.in(op, k).v] = 1;
    } else if (named[y.v]) {
      Op c = op;
      c.kind = OpKind::Const;
      c.sub = 0;
      c.n_in = 0;
      c.first_in = 0;
      c.law = 0;
      c.flags = 0;
      c.aux = (uint32_t)m_.pool.size();
      m_.pool.push_back(0.0);
      m_.replace_op(recomputed[p], c);
    }
  }
}

void ReverseAd::clone_into(RegionId src, RegionId dst, bool emit_yield) {
  m_.region(dst).args = m_.region(src).args;
  const std::vector<OpId> ops = m_.region(src).ops;
  const bool repeated = tape_repeated_[src.v] != 0;
  auto push_saves = [&] {
    if (repeated && !saves_[src.v].empty()) {
      b_.set_region(dst);
      b_.emit(OpKind::TapePushF64, 0, saves_[src.v], {}, 0, 0, kEffect);
    }
  };
  bool yielded = false;
  auto clone_op_for_joint = [&](Op& op) -> OpId {
    if (op.n_in > 0) {
      const uint32_t new_in = (uint32_t)m_.operands.size();
      for (int k = 0; k < op.n_in; ++k)
        m_.operands.push_back(m_.operands[op.first_in + (uint32_t)k]);
      op.first_in = new_in;
    }
    return m_.add_op(op);
  };
  for (OpId oi : ops) {
    Op op = m_.op(oi);
    if (op.kind == OpKind::Yield) {
      push_saves();
      yielded = true;
      if (emit_yield)
        m_.region(dst).ops.push_back(
            (opt_.joint && op.n_in > 0) ? clone_op_for_joint(op) : oi);
      continue;
    }
    if (op.kind == OpKind::For && fused_for_[oi.v]) {
      emit_fused_for(oi, dst);
      continue;
    }
    if (const ReduceLoop* rl = reduce_of(oi)) {
      emit_reduce_forward(*rl, dst);
      continue;
    }
    if (op.kind == OpKind::CustomVjp) {
      // The forward is the primal's values; the pullback runs in the Bwd.
      for (OpId c : custom_vjp_forward(m_, op)) m_.region(dst).ops.push_back(c);
      continue;
    }
    bool changed = false;
    if (is_control(op.kind)) {
      const uint32_t first = (uint32_t)m_.regions.size();
      for (int r = 0; r < op.n_regions; ++r) m_.regions.emplace_back();
      for (int r = 0; r < op.n_regions; ++r)
        clone_into(op.region_id(r), RegionId{first + (uint32_t)r});
      op.first_region = first;
      if (push_flag_[oi.v])
        op.law |= op.kind == OpKind::If ? kIfPushBit : kLoopPushTrip;
      changed = true;
    } else if (op.kind == OpKind::Insert && save_old_[oi.v]) {
      op.law |= kInsertSaveOld;
      changed = true;
    } else if (op.kind == OpKind::CallKernel &&
               (scratch_push_[oi.v] ||
                (pb_[oi.v] && m_.sites[op.aux].state_stack))) {
      op.sub = (uint16_t)KernelCall::ForwardSaveScratch;
      op.flags |= kEffect;
      changed = true;
    }
    OpId cloned_oi;
    if (opt_.joint && (changed || op.n_in > 0)) {
      cloned_oi = clone_op_for_joint(op);
    } else if (changed) {
      cloned_oi = m_.add_op(op);
    } else {
      cloned_oi = oi;
    }
    m_.region(dst).ops.push_back(cloned_oi);
    if (op.kind == OpKind::For) for_pairs_.push_back({oi, cloned_oi});
  }
  if (!yielded) push_saves();
}

ValueId ReverseAd::get_bwd_recip(OpId oi, const ValueMap& map) {
  return op_recip_[oi.v].valid() ? pv(map, op_recip_[oi.v]) : ValueId{};
}

void ReverseAd::add_recip_coeff(ValueId x, ValueId factor, ValueId coeff) {
  if (x.v < has_pending_recip_.size() && has_pending_recip_[x.v]) {
    if (pending_recip_[x.v].factor == factor) {
      pending_recip_[x.v].coeff =
          b_.binary(BinaryOp::Add, pending_recip_[x.v].coeff, coeff);
      return;
    }
    flush_recip(x);
  }
  if (x.v >= has_pending_recip_.size()) {
    has_pending_recip_.resize(x.v + 1, 0);
    pending_recip_.resize(x.v + 1);
  }
  has_pending_recip_[x.v] = 1;
  pending_recip_[x.v] = {factor, coeff};
  pending_recip_keys_.push_back(x.v);
  ++pending_recip_count_;
}

void ReverseAd::flush_recip(ValueId x) {
  if (x.v >= has_pending_recip_.size() || !has_pending_recip_[x.v]) return;
  const PendingRecip pr = pending_recip_[x.v];
  has_pending_recip_[x.v] = 0;
  --pending_recip_count_;
  const ValueId c = b_.binary(BinaryOp::Mul, pr.coeff, pr.factor);
  if (va(x))
    contribute(x, c);
  else
    accum(AdjMode::Whole, {x, c});
}

void ReverseAd::flush_recip_cell(ValueId v) {
  if (pending_recip_count_ == 0) return;
  std::vector<uint32_t> hits;
  for (uint32_t kv : pending_recip_keys_) {
    if (!has_pending_recip_[kv]) continue;
    const ValueId k{kv};
    if (k == v || same_cell(k, v)) hits.push_back(kv);
  }
  std::sort(hits.begin(), hits.end());
  for (uint32_t k : hits) flush_recip(ValueId{k});
}

void ReverseAd::flush_all_recips() {
  if (pending_recip_count_ == 0) {
    pending_recip_keys_.clear();
    return;
  }
  std::vector<uint32_t> keys;
  keys.reserve(pending_recip_count_);
  for (uint32_t kv : pending_recip_keys_)
    if (has_pending_recip_[kv]) keys.push_back(kv);
  pending_recip_keys_.clear();
  std::sort(keys.begin(), keys.end());
  for (uint32_t k : keys) flush_recip(ValueId{k});
}

void ReverseAd::gen_region(RegionId r, const std::vector<Transfer>& transfers,
                           ValueMap& map, bool skip_owned_zero) {
  ValueMap::Guard map_guard(map);
  const bool repeated = tape_repeated_[r.v] != 0;
  // A region's reverse may be emitted twice (a While's before region): its
  // values' adjoints start over each time.
  for (OpId oi : m_.region(r).ops) {
    const Op op = m_.op(oi);
    for (int k = 0; k < op.n_out; ++k) {
      const uint32_t ov = m_.out(op, k).v;
      if (ov < adjv_.size()) adjv_[ov] = ValueId{};
    }
  }
  if (repeated && !saves_[r.v].empty()) {
    std::vector<ValueId> outs;
    for (ValueId v : saves_[r.v]) outs.push_back(fresh(v));
    b_.emit(pop_kind(OpKind::TapePopF64, OpKind::TapeReadF64), 0, {}, outs, 0,
            0, kEffect);
    for (size_t k = 0; k < outs.size(); ++k) map.set(saves_[r.v][k].v, outs[k]);
  }
  // Recompute rematerialized values in program order; their operands are
  // saved, rematerialized earlier, or defined outside every loop.
  for (OpId oi : std::vector<OpId>(m_.region(r).ops)) {
    const Op op = m_.op(oi);
    if (op.n_out != 1 || !remat_[m_.out(op).v]) continue;
    if (op.kind == OpKind::CheckIndex) {
      map.set(m_.out(op).v, pv(map, m_.in(op, 0)));
      continue;
    }
    std::vector<ValueId> ins;
    for (int k = 0; k < op.n_in; ++k) ins.push_back(pv(map, m_.in(op, k)));
    const ValueId y = fresh(m_.out(op));
    b_.emit(op.kind, op.sub, ins, {y}, op.aux, op.law, op.flags);
    map.set(m_.out(op).v, y);
  }
  std::vector<uint32_t> carried;
  auto has_carried = [&](uint32_t c) {
    return std::find(carried.begin(), carried.end(), c) != carried.end();
  };
  std::vector<std::pair<ValueId, ValueId>> pending;
  for (const Transfer& t : transfers) {
    if (!active(m_, t.src) || !active(m_, t.dst)) continue;
    if (va(t.dst)) {
      contribute(t.dst, adj_read(t.src));
      continue;
    }
    if (cell_class(t.src) == cell_class(t.dst)) {
      const uint32_t cc = cell_class(t.src);
      if (!has_carried(cc)) carried.push_back(cc);
      continue;
    }
    pending.push_back({t.dst, adj_read(t.src)});
  }
  // A source whose adjoint goes elsewhere, or nowhere (an inactive
  // destination), ends its version here.
  for (const Transfer& t : transfers)
    if (active(m_, t.src) &&
        (!active(m_, t.dst) || cell_class(t.src) != cell_class(t.dst)))
      release(t.src);
  if (!skip_owned_zero && r != m_.functions[fn_idx_].body)
    for (ValueId v : owned_[r.v])
      if (!has_carried(cell_class(v)))
        b_.emit(OpKind::AdjZero, 0, {v}, {}, 0, 0, kEffect);
  for (const auto& p : pending) accum(AdjMode::Whole, {p.first, p.second});
  // A copy: emitting the reverse grows m_.regions.
  const std::vector<OpId> ops = m_.region(r).ops;
  for (size_t k = ops.size(); k-- > 0;) {
    if (rev_[ops[k].v]) gen_op(ops[k], map);
    release_defs(ops[k]);
  }
  flush_all_recips();
  settle_all();
}

void ReverseAd::gen_insert_op(OpId oi, const Op& op, ValueMap& map) {
  auto in = [&](int k) { return m_.in(op, k); };
  auto act = [&](ValueId v) { return active(m_, v); };
  auto P = [&](ValueId v) { return pv(map, v); };
  const ValueId y = m_.out(op);
  const ValueId x = in(0), v = in(op.n_in - 1);
  const bool is_run = (op.law & kInsertRun) != 0;
  std::vector<ValueId> idx;
  for (int k = 1; k + 1 < op.n_in; ++k) idx.push_back(P(in(k)));
  if (pb_[oi.v]) {
    const bool shared = same_cell(x, y);
    if (act(v)) {
      std::vector<ValueId> ins{v, y};
      ins.insert(ins.end(), idx.begin(), idx.end());
      accum(AdjMode::InsertPull, ins, 0, is_run ? kInsertRun : 0);
    } else if (shared || act(x)) {
      std::vector<ValueId> ins{y};
      ins.insert(ins.end(), idx.begin(), idx.end());
      b_.emit(OpKind::AdjZero, 0, ins, {},
              is_run ? (uint32_t)m_.type(v).size() : 0, is_run ? kInsertRun : 0,
              kEffect);
    }
    if (act(x) && !shared) accum(AdjMode::Whole, {x, adj_read(y)});
  }
  if (save_old_[oi.v]) {
    const bool multi = !is_run && idx.size() == 1 && m_.type(idx[0]).rank >= 1;
    const Type old_t = is_run  ? Type::vec((int32_t)m_.type(v).size())
                       : multi ? Type::vec((int32_t)m_.type(idx[0]).size())
                               : Type::scalar();
    const ValueId old = b_.new_value(old_t);
    b_.emit(pop_kind(OpKind::TapePopF64, OpKind::TapeReadF64), 0, {}, {old}, 0,
            0, kEffect);
    std::vector<ValueId> ins{P(y)};
    ins.insert(ins.end(), idx.begin(), idx.end());
    ins.push_back(old);
    map.set(x.v, b_.emit1(
                     OpKind::Insert, 0, ins,
                     [&] {
                       Type t = m_.type(x);
                       t.flags = 0;
                       return t;
                     }(),
                     0, is_run ? kInsertRun : 0));
  }
}

void ReverseAd::gen_unary_op(OpId oi, const Op& op, ValueId y, ValueId seed,
                             ValueMap& map) {
  auto in = [&](int k) { return m_.in(op, k); };
  auto P = [&](ValueId v) { return pv(map, v); };
  auto val = [&](ValueId v, bool read) { return read ? P(v) : v; };
  auto cst = [&](double x) { return b_.constant(x); };
  auto mul = [&](ValueId a, ValueId b) {
    return b_.binary(BinaryOp::Mul, a, b);
  };
  auto neg = [&](ValueId a) { return b_.unary(UnaryOp::Neg, a); };
  const UnaryOp uop = (UnaryOp)op.sub;
  if (!is_callback() && uop == UnaryOp::Inv) {
    if (m_.type(y).size() == 0) return;
    const ValueId py = P(y);
    if (m_.type(in(0)).size() == 1 && m_.type(py).size() == 1) {
      add_recip_coeff(in(0), py, neg(mul(seed, py)));
      return;
    }
    const ValueId c = neg(mul(mul(seed, py), py));
    if (va(in(0)))
      contribute(in(0), c);
    else
      accum(AdjMode::Whole, {in(0), c});
    return;
  }
  if (!is_callback() && uop == UnaryOp::Log) {
    if (m_.type(y).size() == 0) return;
    const ValueId r = get_bwd_recip(oi, map);
    if (r.valid()) {
      if (m_.type(in(0)).size() == 1 && m_.type(r).size() == 1) {
        add_recip_coeff(in(0), r, seed);
        return;
      }
      const ValueId c = mul(seed, r);
      if (va(in(0)))
        contribute(in(0), c);
      else
        accum(AdjMode::Whole, {in(0), c});
      return;
    }
  }
  if (va(in(0))) {
    // The interpreter's unary_pullback, as plain ops.
    ValueId c;
    switch (uop) {
      case UnaryOp::Neg:
        c = neg(seed);
        break;
      case UnaryOp::Exp:
        c = mul(seed, P(y));
        break;
      case UnaryOp::Log:
        c = b_.binary(BinaryOp::Div, seed, P(in(0)));
        break;
      case UnaryOp::Log1p:
        c = b_.binary(BinaryOp::Div, seed,
                      b_.binary(BinaryOp::Add, cst(1.0), P(in(0))));
        break;
      case UnaryOp::Square:
        c = mul(mul(seed, cst(2.0)), P(in(0)));
        break;
      default:
        throw std::logic_error("StanLIR: no value rule for this unary op");
    }
    contribute(in(0), c);
    return;
  }
  accum(
      AdjMode::UnaryRule,
      {in(0), val(in(0), reads(op, kReadsA)), val(y, reads(op, kReadsY)), seed},
      (uint32_t)op.sub | (op.aux << 16));
}

void ReverseAd::gen_binary_op(OpId oi, const Op& op, ValueId y, ValueId seed,
                              ValueMap& map) {
  auto in = [&](int k) { return m_.in(op, k); };
  auto act = [&](ValueId v) { return active(m_, v); };
  auto P = [&](ValueId v) { return pv(map, v); };
  auto val = [&](ValueId v, bool read) { return read ? P(v) : v; };
  auto cst = [&](double x) { return b_.constant(x); };
  auto mul = [&](ValueId a, ValueId b) {
    return b_.binary(BinaryOp::Mul, a, b);
  };
  auto neg = [&](ValueId a) { return b_.unary(UnaryOp::Neg, a); };
  // The factor seed / b that a division's partial for b multiplies by
  // -(a / b), or the seed itself where the quotient is 0. With a = 0 the
  // partial is 0 for a finite seed even where seed / b overflows (b
  // subnormal), where (-0) * inf would be NaN; elsewhere it is seed / b.
  auto div_zero_safe = [&](ValueId quot, ValueId s, ValueId q) {
    return b_.select(b_.cmp(CmpOp::Eq, P(quot), cst(0.0)), s, q);
  };
  const BinaryOp vop = (BinaryOp)op.sub;
  if (!is_callback() && vop == BinaryOp::Lbeta) {
    if (m_.type(y).size() == 0) return;
    const ValueId a_p = P(in(0));
    const ValueId b_p = P(in(1));
    if (act(in(0)) || act(in(1))) {
      const ValueId ab = b_.binary(BinaryOp::Add, a_p, b_p);
      const ValueId dab = b_.unary(UnaryOp::Digamma, ab);
      if (act(in(0))) {
        const ValueId da = b_.unary(UnaryOp::Digamma, a_p);
        const ValueId diff = b_.binary(BinaryOp::Sub, da, dab);
        const ValueId contrib = mul(seed, diff);
        if (va(in(0)))
          contribute(in(0), contrib);
        else
          accum(AdjMode::Whole, {in(0), contrib});
      }
      if (act(in(1))) {
        const ValueId db = b_.unary(UnaryOp::Digamma, b_p);
        const ValueId diff = b_.binary(BinaryOp::Sub, db, dab);
        const ValueId contrib = mul(seed, diff);
        if (va(in(1)))
          contribute(in(1), contrib);
        else
          accum(AdjMode::Whole, {in(1), contrib});
      }
    }
    return;
  }
  if (!is_callback() && vop == BinaryOp::Div) {
    if (m_.type(y).size() == 0) return;
    const ValueId r = get_bwd_recip(oi, map);
    const ValueId q =
        (act(in(0)) || act(in(1)))
            ? (r.valid() ? mul(seed, r)
                         : b_.binary(BinaryOp::Div, seed, P(in(1))))
            : ValueId{};
    if (act(in(0))) {
      if (va(in(0)))
        contribute(in(0), q);
      else
        accum(AdjMode::Whole, {in(0), q});
    }
    if (act(in(1))) {
      const ValueId ny = neg(P(y));
      const ValueId factor = div_zero_safe(y, seed, q);
      const ValueId db = mul(ny, factor);
      if (va(in(1)))
        contribute(in(1), db);
      else
        accum(AdjMode::Whole, {in(1), db});
    }
    return;
  }
  if (act(in(0)) && va(in(0))) {
    const ValueId c = vop == BinaryOp::Mul ? mul(seed, P(in(1)))
                      : vop == BinaryOp::Div
                          ? b_.binary(BinaryOp::Div, seed, P(in(1)))
                          : seed;
    contribute(in(0), c);
  }
  if (act(in(1)) && va(in(1))) {
    ValueId c = seed;
    if (vop == BinaryOp::Sub) {
      c = neg(seed);
    } else if (vop == BinaryOp::Mul) {
      c = mul(seed, P(in(0)));
    } else if (vop == BinaryOp::Div) {  // div_partials: -out * (u / b)
      const ValueId ny = neg(P(y));
      const ValueId q = b_.binary(BinaryOp::Div, seed, P(in(1)));
      const ValueId factor = div_zero_safe(y, seed, q);
      c = mul(ny, factor);
    }
    contribute(in(1), c);
  }
  const bool inplace_lhs = is_inplace_linear_op(m_, op) && same_cell(in(0), y);
  uint32_t active = (!inplace_lhs && act(in(0)) && !va(in(0)) ? 1u : 0u) |
                    (act(in(1)) && !va(in(1)) ? 2u : 0u);
  if (active == 0) return;
  const BinaryOp bop = (BinaryOp)op.sub;
  const bool is_mul = bop == BinaryOp::Mul;
  const bool need_a = reads(op, kReadsA) && (!is_mul || (active & 2u) != 0);
  const bool need_b = reads(op, kReadsB) && (!is_mul || (active & 1u) != 0);
  const std::vector<ValueId> ins{in(0),
                                 in(1),
                                 val(in(0), need_a),
                                 val(in(1), need_b),
                                 val(y, reads(op, kReadsY)),
                                 seed};
  // The rules that run through binary_pullback (log_sum_exp, log_diff_exp,
  // lmultiply) and Div (whose WASM lane helper reads both cells before writing
  // either) would drop the first partial when both operands are one value.
  // Each side then gets its own rule, a's first, as Stan Math's chain() adds
  // a's partial and then b's to one adjoint.
  if (active == 3u && in(0) == in(1) &&
      (bop == BinaryOp::Div || bop == BinaryOp::LogSumExp ||
       bop == BinaryOp::LogDiffExp || bop == BinaryOp::MultiplyLog)) {
    accum(AdjMode::BinaryRule, ins, (uint32_t)op.sub | 1u << 16, op.law);
    active = 2u;
  }
  accum(AdjMode::BinaryRule, ins, (uint32_t)op.sub | active << 16, op.law);
}

void ReverseAd::gen_ternary_op(const Op& op, ValueId y, ValueId seed,
                               ValueMap& map) {
  auto in = [&](int k) { return m_.in(op, k); };
  auto act = [&](ValueId v) { return active(m_, v); };
  auto P = [&](ValueId v) { return pv(map, v); };
  auto val = [&](ValueId v, bool read) { return read ? P(v) : v; };
  auto mul = [&](ValueId a, ValueId b) {
    return b_.binary(BinaryOp::Mul, a, b);
  };
  auto neg = [&](ValueId a) { return b_.unary(UnaryOp::Neg, a); };
  const bool fma = op.sub == (uint16_t)TernaryOp::Fma;
  const uint32_t flags =
      (fma && (op.aux & kFmaNegProduct) ? kRuleNegProduct : 0u) |
      (fma && (op.aux & kFmaNegAddend) ? kRuleNegAddend : 0u);
  if (fma) {
    const bool np = (op.aux & kFmaNegProduct) != 0;
    if (act(in(0)) && va(in(0))) {
      const ValueId c = mul(seed, P(in(1)));
      contribute(in(0), np ? neg(c) : c);
    }
    if (act(in(1)) && va(in(1))) {
      const ValueId c = mul(seed, P(in(0)));
      contribute(in(1), np ? neg(c) : c);
    }
    if (act(in(2)) && va(in(2)))
      contribute(in(2), (op.aux & kFmaNegAddend) ? neg(seed) : seed);
  }
  const auto cell = [&](int k) { return act(in(k)) && !va(in(k)); };
  const uint32_t active =
      (cell(0) ? 1u : 0u) | (cell(1) ? 2u : 0u) | (cell(2) ? 4u : 0u);
  if (active == 0) return;
  const bool need_a = reads(op, kReadsA) && (!fma || (active & 2u) != 0);
  const bool need_b = reads(op, kReadsB) && (!fma || (active & 1u) != 0);
  const std::vector<ValueId> ins{in(0),
                                 in(1),
                                 in(2),
                                 val(in(0), need_a),
                                 val(in(1), need_b),
                                 val(in(2), reads(op, kReadsC)),
                                 val(y, reads(op, kReadsY)),
                                 seed};
  // log_mix_rule runs through special_pullback, which reads every cell before
  // it writes any: as for a Binary above, operands that are one value each
  // get their own rule, in operand order.
  const bool shared = in(0) == in(1) || in(0) == in(2) || in(1) == in(2);
  if (!fma && shared) {
    for (uint32_t k = 0; k < 3; ++k)
      if (active & (1u << k))
        accum(AdjMode::TernaryRule, ins,
              (uint32_t)op.sub | (1u << k) << 16 | flags, op.law);
    return;
  }
  accum(AdjMode::TernaryRule, ins, (uint32_t)op.sub | active << 16 | flags,
        op.law);
}

void ReverseAd::gen_op(OpId oi, ValueMap& map) {
  const Op op = m_.op(oi);
  auto in = [&](int k) { return m_.in(op, k); };
  auto act = [&](ValueId v) { return active(m_, v); };
  auto P = [&](ValueId v) { return pv(map, v); };
  switch (op.kind) {
    case OpKind::For:
      if (fused_for_[oi.v]) return;
      flush_all_recips();
      if (const ReduceLoop* rl = reduce_of(oi)) {
        gen_reduce_for(*rl, map);
        return;
      }
      gen_for(oi, map);
      return;
    case OpKind::While:
      flush_all_recips();
      gen_while(oi, map);
      return;
    case OpKind::If:
      flush_all_recips();
      gen_if(oi, map);
      return;
    case OpKind::CallKernel:
      flush_all_recips();
      gen_kernel(op, map);
      return;
    case OpKind::CustomVjp:
      flush_all_recips();
      gen_custom_vjp(op, map);
      return;
    case OpKind::TargetAdd:
      accum(AdjMode::Lp, {in(0)});
      return;
    case OpKind::Insert:
      gen_insert_op(oi, op, map);
      return;
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Unary:
    case OpKind::Binary:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Extract:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
    case OpKind::DotRun:
    case OpKind::Rng:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::Count_:
      break;
  }
  if (!pb_[oi.v]) return;
  const ValueId y = m_.out(op);
  const ValueId seed = seed_of(y);
  auto val = [&](ValueId v, bool read) { return read ? P(v) : v; };
  auto cst = [&](double x) { return b_.constant(x); };
  switch (op.kind) {
    case OpKind::Unary:
      gen_unary_op(oi, op, y, seed, map);
      return;
    case OpKind::Binary:
      gen_binary_op(oi, op, y, seed, map);
      return;
    case OpKind::Ternary:
      gen_ternary_op(op, y, seed, map);
      return;
    case OpKind::Select:
      for (int k = 1; k <= 2; ++k) {
        if (!act(in(k))) continue;
        if (va(in(k)))
          contribute(in(k), k == 1 ? b_.select(P(in(0)), seed, cst(0.0))
                                   : b_.select(P(in(0)), cst(0.0), seed));
        else
          accum(AdjMode::SelectRoute, {in(k), P(in(0)), seed}, k == 1 ? 1 : 0);
      }
      return;
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Broadcast:
    case OpKind::Reshape:
      accum(AdjMode::Whole, {in(0), seed});
      return;
    case OpKind::Extract: {
      std::vector<ValueId> ins{in(0), seed};
      for (int k = 1; k < op.n_in; ++k) ins.push_back(P(in(k)));
      accum(AdjMode::Index, ins);
      return;
    }
    case OpKind::Gather:
      accum(AdjMode::Scatter, {in(0), seed, P(in(1))}, 0,
            (uint8_t)(kDescending | (op.law & kGatherRun)));
      return;
    case OpKind::ScatterAdd:
      if (act(in(0))) accum(AdjMode::Whole, {in(0), seed});
      if (act(in(2))) accum(AdjMode::GatherFrom, {in(2), seed, P(in(1))});
      return;
    case OpKind::Concat: {
      uint32_t offset = 0;
      for (int k = 0; k < op.n_in; ++k) {
        if (act(in(k))) accum(AdjMode::Slice, {in(k), seed}, offset);
        offset += (uint32_t)m_.type(in(k)).size();
      }
      return;
    }
    case OpKind::Reduce:
      accum(AdjMode::ReduceRule,
            {in(0), val(in(0), reads(op, kReadsA)), val(y, reads(op, kReadsY)),
             seed},
            op.sub);
      return;
    case OpKind::DotRun: {
      const bool aa = act(in(0)), ab = act(in(2));
      accum(AdjMode::DotRule,
            {in(0), in(2), val(in(0), ab), P(in(1)), val(in(2), aa), P(in(3)),
             seed},
            op.aux, (uint8_t)((aa ? 1u : 0u) | (ab ? 2u : 0u)));
      return;
    }
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Insert:
    case OpKind::CallKernel:
    case OpKind::Rng:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::CustomVjp:
    case OpKind::Count_:
      throw std::logic_error("StanLIR: no pullback for this op");
  }
}

bool is_density_pullback(const Module& m, const Op& op) {
  static const KernelFn kPullbacks[6] = {
      &dens::density_bwd<1>, &dens::density_bwd<2>, &dens::density_bwd<3>,
      &dens::density_bwd<4>, &dens::density_bwd<5>, &dens::density_bwd<6>};
  const KernelSite& s = m.sites[op.aux];
  return op.n_out == 1 && op.n_in >= 1 && op.n_in <= 6 &&
         s.backward == kPullbacks[op.n_in - 1];
}

// Whether the backward of the forward call `op` is dens::density_bwd<N>
// with N = op.n_in, run on the layout that KernelCall::DensityBackwardPop
// describes: the summed variant with one scalar output, no state, no
// dynamic lengths and no unit seed (whose forward adds the gradient
// itself), and a scratch of the inputs' partials and the flag. The site's
// backward function is compared, never its opcode, so a kernel that
// replaces the backward keeps its own call.
bool summed_density_pullback(const Module& m, const Op& op) {
  if (!is_density_pullback(m, op)) return false;
  const KernelSite& s = m.sites[op.aux];
  if (DensityMode::of(s.variant).elementwise || s.unit_seed || s.stateful ||
      s.make_state || m.type(m.out(op)).size() != 1)
    return false;
  int64_t partials = 0;
  for (int k = 0; k < op.n_in; ++k) partials += m.type(m.in(op, k)).size();
  return s.scratch_len == partials + 1;
}

// The user's pullback, copied into the reverse sweep: its arguments are the
// outputs' adjoints, the values that it captures are the Fwd's (saved or
// shared, as `map` says), and its results add to the adjoints of the
// differentiable inputs.
void ReverseAd::gen_custom_vjp(const Op& op, ValueMap& map) {
  const Region& pr = m_.region(op, 0);
  const std::vector<ValueId> args = pr.args;
  const std::vector<OpId> ops = pr.ops;
  ValueMap::Guard vmap_guard(map);
  for (int k = 0; k < op.n_out; ++k)
    map.set(args[(size_t)k].v, seed_of(m_.out(op, k)));
  auto clone_op_local = [&](auto&& self, OpId ioi) -> OpId {
    const Op iop = m_.op(ioi);
    std::vector<ValueId> ins, outs;
    for (int k = 0; k < iop.n_in; ++k) ins.push_back(pv(map, m_.in(iop, k)));
    for (int k = 0; k < iop.n_out; ++k) {
      const ValueId y = m_.out(iop, k);
      const ValueId ny = pass_detail::add_value(m_, m_.type(y));
      map.set(y.v, ny);
      outs.push_back(ny);
    }
    uint32_t aux = iop.aux;
    if (iop.kind == OpKind::CallKernel || iop.kind == OpKind::Rng) {
      m_.sites.push_back(m_.sites[iop.aux]);
      aux = (uint32_t)m_.sites.size() - 1;
    }
    RegionId first_region{0};
    if (iop.n_regions) {
      first_region = RegionId{(uint32_t)m_.regions.size()};
      m_.regions.resize(m_.regions.size() + iop.n_regions);
      for (int k = 0; k < iop.n_regions; ++k) {
        const RegionId src_r = iop.region_id(k);
        const RegionId dst_r{first_region.v + (uint32_t)k};
        const std::vector<ValueId> rargs = m_.region(src_r).args;
        for (ValueId a : rargs) {
          const ValueId na = pass_detail::add_value(m_, m_.type(a));
          map.set(a.v, na);
          m_.region(dst_r).args.push_back(na);
        }
        const std::vector<OpId> rops = m_.region(src_r).ops;
        for (OpId roi : rops) {
          const OpId c = self(self, roi);
          m_.region(dst_r).ops.push_back(c);
        }
      }
    }
    const OpId no = pass_detail::add_op(m_, iop.kind, iop.sub, ins, outs, aux,
                                        iop.law, iop.flags);
    if (iop.n_regions) m_.set_op_region(no, first_region, iop.n_regions);
    return no;
  };
  std::vector<ValueId> dx;
  for (OpId ioi : ops) {
    const Op iop = m_.op(ioi);
    if (iop.kind == OpKind::Yield) {
      for (int j = 0; j < iop.n_in; ++j) dx.push_back(pv(map, m_.in(iop, j)));
      continue;
    }
    const OpId c = clone_op_local(clone_op_local, ioi);
    m_.region(b_.current_region()).ops.push_back(c);
  }
  for (int j = 0; j < (int)op.aux; ++j) {
    const ValueId x = m_.in(op, j);
    if (!active(m_, x)) continue;
    if (va(x))
      contribute(x, dx[(size_t)j]);
    else
      accum(AdjMode::Whole, {x, dx[(size_t)j]});
  }
}

void ReverseAd::gen_kernel(const Op& op, ValueMap& map) {
  for (int k = 0; k < op.n_out; ++k) settle(m_.out(op, k));
  uint32_t site_idx = op.aux;
  if (is_inplace_linear_kernel(m_, op) &&
      same_cell(m_.in(op, 0), m_.out(op, 0))) {
    // in[0] and out share one adjoint cell: dIn0 is already dOut in place,
    // so skip dIn0 += dOut and only update in[1] (if active).
    if (!active(m_, m_.in(op, 1)) || (m_.sites[op.aux].adjoint_mask & 2u) == 0)
      return;
    settle(m_.out(op, 0));
    if (op.aux < inplace_linear_site_.size() &&
        inplace_linear_site_[op.aux] != UINT32_MAX) {
      site_idx = inplace_linear_site_[op.aux];
    } else {
      KernelSite inplace = m_.sites[op.aux];
      inplace.adjoint_mask = static_cast<uint8_t>(inplace.adjoint_mask & ~1u);
      site_idx = (uint32_t)m_.sites.size();
      m_.sites.push_back(std::move(inplace));
      if (op.aux >= inplace_linear_site_.size())
        inplace_linear_site_.resize(op.aux + 1, UINT32_MAX);
      inplace_linear_site_[op.aux] = site_idx;
    }
  }
  const KernelSite& s = m_.sites[site_idx];
  const BackwardPrimalReads r = kernel_primal_reads(m_, op, s);
  std::vector<ValueId> ins;
  for (int k = 0; k < op.n_in; ++k) ins.push_back(m_.in(op, k));
  for (int k = 0; k < op.n_in; ++k)
    ins.push_back((r.input_mask >> k) & 1u ? pv(map, m_.in(op, k))
                                           : m_.in(op, k));
  for (int k = 0; k < op.n_out; ++k) ins.push_back(m_.out(op, k));
  for (int k = 0; k < op.n_out; ++k)
    ins.push_back((r.output_mask >> k) & 1u ? pv(map, m_.out(op, k))
                                            : m_.out(op, k));
  // The kernel's additions to the adjoints of its inputs fold across the
  // loop's trips like an AdjAccum's (kCompensated).
  uint8_t fold_flag = 0;
  int64_t max_operand_len = std::max<int64_t>(1, s.out_len);
  for (int j = 0; j < op.n_in; ++j)
    max_operand_len =
        std::max<int64_t>(max_operand_len, m_.type(m_.in(op, j)).size());
  for (int k = 0; k < op.n_in; ++k) {
    if (((s.adjoint_mask >> k) & 1u) == 0) continue;
    const ValueId in_v = m_.in(op, k);
    const int64_t in_size = std::max<int64_t>(1, m_.type(in_v).size());
    int64_t per_trip = 1;
    if (s.opcode == OP_GATHER) {
      if (s.variant == 5) {
        // Tiled compensated gather: at least one element receives >
        // kPlainSumMax terms (or total_visited > kPlainSumMax * in_size).
        // Scale per_trip by in_size so the outer tile fold is also compensated
        // for uneven index multiplicities and cross-tile cancellation.
        const int64_t per_elem = std::max<int64_t>(s.out_len, kFoldMinTerms);
        per_trip =
            in_size > INT32_MAX / per_elem ? INT32_MAX : per_elem * in_size;
      } else {
        per_trip = s.out_len;
      }
    } else if (in_size == 1 && max_operand_len > 1) {
      // Scalar broadcast or vector-to-scalar reduction (e.g. OP_MUL, OP_ADD,
      // OP_SUB, OP_DIV, and summed/elementwise densities): one trip reduces up
      // to max_operand_len contributions into this scalar input.
      per_trip = max_operand_len;
    }
    if (fold(in_v, per_trip)) {
      fold_flag = kCompensated;
    } else if (loops_.empty() && s.opcode == OP_GATHER &&
               (s.variant == 5 || s.variant == 6) && ensure_pending(in_v)) {
      fold_flag = kCompensated;
    }
  }
  if (summed_density_pullback(m_, op)) {
    const KernelCall call = opt_.multi_sweep ? KernelCall::DensityBackwardRead
                                             : KernelCall::DensityBackwardPop;
    b_.emit(OpKind::CallKernel, (uint16_t)call, ins, {}, site_idx,
            (uint8_t)op.n_in, kEffect | fold_flag);
    return;
  }
  const KernelCall call =
      opt_.multi_sweep ? KernelCall::BackwardRead : KernelCall::BackwardPop;
  b_.emit(OpKind::CallKernel, (uint16_t)call, ins, {}, site_idx,
          (uint8_t)op.n_in, kEffect | kMayThrow | fold_flag);
}

// kCompensated on each TargetAdd that adds at least kFoldMinTerms terms
// over its loops' trips and its own elements (known at preparation; a loop
// whose trip count is not known counts as many): the target's fold is then
// compensated (IrFrame::lp_comp), whichever engine runs it.
void mark_target_folds(Module& m, uint32_t fn_idx) {
  if (m.functions[fn_idx].role == FunctionRole::Callback) return;
  const FnInfo info = pass_detail::analyze(m, fn_idx, /*activity=*/false);
  std::vector<OpId> loop_of(m.regions.size(), OpId{});  // body -> loop op
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    if (is_loop(op.kind))
      for (int k = 0; k < op.n_regions; ++k) loop_of[op.region_id(k).v] = oi;
  }
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::TargetAdd) continue;
    int64_t terms = m.type(m.in(op, 0)).size();
    for (RegionId r = info.op_region[oi.v]; r.valid() && terms >= 0;
         r = info.region_parent[r.v]) {
      if (!loop_of[r.v].valid()) continue;
      const Op loop = m.op(loop_of[r.v]);
      const int64_t t = static_trips(m, info.def_op, loop);
      terms = t < 0 ? -1 : std::min<int64_t>(terms * t, INT32_MAX);
    }
    if (terms < 0 || terms >= kFoldMinTerms) m.or_op_flags(oi, kCompensated);
  }
}

// The values of a region's Yield, copied: emission grows m_.ops.
std::vector<ValueId> yield_values(const Module& m, RegionId r) {
  std::vector<ValueId> out;
  const std::optional<Op> y = yield_of(m, m.region(r));
  for (int k = 0; y && k < y->n_in; ++k) out.push_back(m.in(*y, k));
  return out;
}

void ReverseAd::gen_for(OpId oi, ValueMap& map) {
  const Op op = m_.op(oi);
  const RegionId body_idx = op.region_id(0);
  // Keep top-level compensated OP_GATHER cells live across a strip-mined
  // TargetAdd-only For loop (n_out == 0) when the loop body only accumulates
  // into those cells via compensated OP_GATHER (variant 5/6) without reading
  // or otherwise touching them. This preserves exact cancellation across the
  // tile/tail boundary.
  std::vector<std::pair<ValueId, ValueId>> kept_pending;
  std::vector<uint32_t> kept_cells;
  if (op.n_out == 0 && !pending_.empty()) {
    const Function& fn = m_.functions[fn_idx_];
    std::vector<std::pair<ValueId, ValueId>> to_settle;
    for (const auto& p : pending_) {
      const uint32_t cell = fn.val_to_adj_cell[p.first.v];
      bool ok = true;
      for (uint32_t u : members_[cell])
        if (inside(info_.def_region[u], body_idx)) {
          ok = false;
          break;
        }
      bool has_comp_gather = false;
      auto scan = [&](auto&& self, RegionId r) -> void {
        if (!ok) return;
        for (ValueId a : m_.region(r).args) {
          if (a.v < fn.val_to_adj_cell.size() &&
              fn.val_to_adj_cell[a.v] == cell) {
            ok = false;
            return;
          }
        }
        for (OpId boi : m_.region(r).ops) {
          const Op bop = m_.op(boi);
          const bool is_comp_gather =
              bop.kind == OpKind::CallKernel &&
              (KernelCall)bop.sub == KernelCall::Forward &&
              m_.sites[bop.aux].opcode == OP_GATHER &&
              (m_.sites[bop.aux].variant == 5 ||
               m_.sites[bop.aux].variant == 6);
          for (int k = 0; k < bop.n_in; ++k) {
            const ValueId iv = m_.in(bop, k);
            if (iv.v < fn.val_to_adj_cell.size() &&
                fn.val_to_adj_cell[iv.v] == cell) {
              if (is_comp_gather && k == 0 && rev_[boi.v]) {
                has_comp_gather = true;
              } else {
                ok = false;
                return;
              }
            }
          }
          for (int k = 0; k < bop.n_out; ++k) {
            const ValueId ov = m_.out(bop, k);
            if (ov.v < fn.val_to_adj_cell.size() &&
                fn.val_to_adj_cell[ov.v] == cell) {
              ok = false;
              return;
            }
          }
          for (int k = 0; k < bop.n_regions; ++k) self(self, bop.region_id(k));
        }
      };
      if (ok) scan(scan, body_idx);
      if (ok && has_comp_gather) {
        kept_pending.push_back(p);
        kept_cells.push_back(cell);
      } else {
        to_settle.push_back(p);
      }
    }
    pending_ = std::move(to_settle);
  }
  settle_all();
  const auto is_kept_cell = [&](uint32_t c) {
    return std::find(kept_cells.begin(), kept_cells.end(), c) !=
           kept_cells.end();
  };
  const std::vector<ValueId> all_args = m_.region(body_idx).args;
  const std::vector<ValueId> args(all_args.begin() + 1, all_args.end());
  const std::vector<ValueId> yields = yield_values(m_, body_idx);
  const int n = op.n_out;
  ValueId trip;
  if (push_flag_[oi.v]) {
    trip = b_.new_value(Type::scalar(Elem::I32));
    b_.emit(pop_kind(OpKind::TapePopTrip, OpKind::TapeReadTrip), 0, {}, {trip},
            0, 0, kEffect);
  } else {
    trip = b_.binary(BinaryOp::TripCount, pv(map, m_.in(op, 0)),
                     pv(map, m_.in(op, 1)));
  }
  for (int k = 0; k < n; ++k) {
    const ValueId a = args[(size_t)k], o = m_.out(op, k);
    if (!active(m_, a)) continue;
    if (m_.type(a).size() == 0) {
      // AdjAccum::Assign requires positive length; mark cell initialized with
      // AdjZero instead of copying zero elements.
      b_.emit(OpKind::AdjZero, 0, {a}, {}, 0, 0, kEffect);
      if (active(m_, o) && !same_cell(a, o)) release(o);
      continue;
    }
    if (active(m_, o)) {
      if (!same_cell(a, o)) {
        accum(AdjMode::Assign, {a, adj_read(o)});
        release(o);
      }
    } else
      b_.emit(OpKind::AdjZero, 0, {a}, {}, 0, 0, kEffect);
  }
  const RegionId parent = b_.current_region();
  const RegionId rr{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  b_.set_region(rr);
  std::vector<Transfer> tr;
  for (int k = 0; k < n; ++k)
    tr.push_back({args[(size_t)k], yields[(size_t)k]});
  loops_.push_back({body_idx, static_trips(m_, info_.def_op, op), {}});
  gen_region(body_idx, tr, map);
  b_.emit(OpKind::Yield, 0, {}, {});
  b_.set_region(parent);
  const OpenLoop folds = loops_.back();
  loops_.pop_back();
  // A loop that the interpreter runs in blocks is reversed in the same
  // blocks (exec_block_for); aux names the forward body plus one, whose
  // values' adjoint cells belong to one trip.
  const bool block = (op.law & kForBlock) != 0;
  b_.emit(OpKind::For, 0, {trip}, {}, block ? body_idx.v + 1 : 0,
          (uint8_t)(kForReverse | (op.law & kForBlock)), 0, 1, rr);
  // The folds' compensations into their cells.
  for (uint32_t c : folds.flush) {
    if (is_kept_cell(c)) continue;
    const ValueId cell_v{members_[c].front()}, comp = comp_value_[c];
    b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole,
            {cell_v, adj_read(comp)}, {}, 0, 0, kEffect);
    b_.emit(OpKind::AdjZero, 0, {comp}, {}, 0, 0, kEffect);
  }
  for (const auto& p : kept_pending) pending_.push_back(p);
  for (int k = 0; k < n; ++k) {
    const ValueId init = m_.in(op, 2 + k), a = args[(size_t)k];
    if (same_cell(init, a)) continue;
    if (active(m_, init) && active(m_, a))
      accum(AdjMode::Whole, {init, adj_read(a)});
    if (active(m_, a)) release(a);
  }
}

void ReverseAd::gen_while(OpId oi, ValueMap& map) {
  settle_all();
  const Op op = m_.op(oi);
  const RegionId rb = op.region_id(0), ra = op.region_id(1);
  const std::vector<ValueId> bargs = m_.region(rb).args;
  const std::vector<ValueId> aargs = m_.region(ra).args;
  const std::vector<ValueId> yb = yield_values(m_, rb);  // (c, forwarded..)
  const std::vector<ValueId> ya = yield_values(m_, ra);
  const ValueId n = b_.new_value(Type::scalar(Elem::I32));
  b_.emit(pop_kind(OpKind::TapePopTrip, OpKind::TapeReadTrip), 0, {}, {n}, 0, 0,
          kEffect);
  // Bwd(before_n) first: its forwarded values carry the results' adjoints.
  std::vector<Transfer> to_fwd, from_after, to_after;
  for (int j = 0; j < op.n_out; ++j)
    to_fwd.push_back({m_.out(op, j), yb[(size_t)j + 1]});
  gen_region(rb, to_fwd, map);
  for (int k = 0; k < op.n_in; ++k)
    to_after.push_back({bargs[(size_t)k], ya[(size_t)k]});
  for (int j = 0; j < op.n_out; ++j)
    from_after.push_back({aargs[(size_t)j], yb[(size_t)j + 1]});
  // Then Bwd(after_i) and Bwd(before_i) for i = n - 1 down to 0.
  const RegionId parent = b_.current_region();
  const RegionId rr{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  b_.set_region(rr);
  gen_region(ra, to_after, map);
  gen_region(rb, from_after, map);
  b_.emit(OpKind::Yield, 0, {}, {});
  b_.set_region(parent);
  b_.emit(OpKind::For, 0, {n}, {}, 0, kForReverse, 0, 1, rr);
  for (int k = 0; k < op.n_in; ++k) {
    const ValueId init = m_.in(op, k), a = bargs[(size_t)k];
    if (same_cell(init, a)) continue;
    if (active(m_, init) && active(m_, a))
      accum(AdjMode::Whole, {init, adj_read(a)});
    if (active(m_, a)) release(a);
  }
}

void ReverseAd::gen_if(OpId oi, ValueMap& map) {
  settle_all();
  const Op op = m_.op(oi);
  ValueId c;
  if (push_flag_[oi.v]) {
    c = b_.new_value(Type::scalar(Elem::I1));
    b_.emit(pop_kind(OpKind::TapePopBit, OpKind::TapeReadBit), 0, {}, {c}, 0, 0,
            kEffect);
  } else {
    c = pv(map, m_.in(op, 0));
  }
  const RegionId parent = b_.current_region();
  const RegionId rt{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  m_.regions.emplace_back();
  for (int br = 0; br < 2; ++br) {
    const RegionId src = op.region_id(br);
    const std::vector<ValueId> y = yield_values(m_, src);
    std::vector<Transfer> tr;
    for (int k = 0; k < op.n_out; ++k)
      tr.push_back({m_.out(op, k), y[(size_t)k]});
    b_.set_region(RegionId{rt.v + (uint32_t)br});
    gen_region(src, tr, map);
    b_.emit(OpKind::Yield, 0, {}, {});
  }
  b_.set_region(parent);
  b_.emit(OpKind::If, 0, {c}, {}, 0, 0, 0, 2, rt);
}

// Recognizes the general sequential-growth-then-ranged-LSE pattern:
//   y0 = Insert(const_vec, 0, v0)
//   y1 = Insert(y0, 1, v1) ... y_{m-1} = Insert(y_{m-2}, m-1, v_{m-1})
//   (k_out, y_out, stop_out) = While(m, y_{m-1}, 0) {
//     cond(k, y, stop): reads only y[k-1], y[k-2]; stops immediately if stop!=0
//     body(k, y, stop): k' = k+1; if stop==0 writes y[k'-1] and yields stop=0
//                       else yields (y, 1)
//   }
//   every non-AD reader of y_out is OP_LOG_SUM_EXP(y_out, 1, hi) with hi <=
//   k_out
//
// Proves every read/write of the buffer stays strictly within [0, k), so:
//   1. y0 gets kInsertSkipBase (skip copying the unused tail of const_vec).
//   2. In a backward region that exclusively owns the adjoint cell, an entry
//      full-cell AdjZero(y0) followed by BackwardPop(OP_LOG_SUM_EXP) with
//      popped bounds (lo_pop, hi_pop) already in scope narrows to
//      kAdjZeroRange.
void optimize_seq_insert_lse(Module& m, uint32_t fn_idx) {
  if (fn_idx == kNone || fn_idx >= m.functions.size()) return;
  Function& fn = m.functions[fn_idx];
  if (!fn.body.valid()) return;

  const size_t nv = m.types.size();
  std::vector<OpId> def_op(nv);
  std::vector<std::vector<OpId>> uses(nv);
  auto collect_def_use = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId y = m.out(op, k);
        if (y.v < nv) def_op[y.v] = oi;
      }
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId x = m.in(op, k);
        if (x.v < nv) uses[x.v].push_back(oi);
      }
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
    }
  };
  collect_def_use(collect_def_use, fn.body);

  auto check_cond = [&](RegionId r, ValueId k_c, ValueId vec_c,
                        ValueId stop_c) -> bool {
    bool yielded_ok = false;
    bool ok = true;
    auto walk = [&](auto&& self, RegionId cr) -> void {
      for (OpId oi : m.region(cr).ops) {
        if (!ok) return;
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_in; ++k) {
          if (m.in(op, k).v != vec_c.v) continue;
          if (op.kind == OpKind::Yield && cr == r && k == 2) continue;
          if (op.kind != OpKind::Extract || op.n_in != 2 || k != 0) {
            ok = false;
            return;
          }
          const ValueId idx = m.in(op, 1);
          const bool k_m1 = seq_lse::is_int_offset(m, def_op, idx, k_c, -1.0);
          bool k_m2 = false;
          if (!k_m1) {
            const ValueId sidx = seq_lse::strip_check(m, def_op, idx);
            if (sidx.v < nv && def_op[sidx.v].valid()) {
              const Op sd = m.op(def_op[sidx.v]);
              if (sd.kind == OpKind::Binary &&
                  (BinaryOp)sd.sub == BinaryOp::ISub && sd.n_in == 2 &&
                  seq_lse::is_const_eq(m, def_op, m.in(sd, 1), 1.0)) {
                k_m2 =
                    seq_lse::is_int_offset(m, def_op, m.in(sd, 0), k_c, -1.0);
              }
            }
          }
          if (!k_m1 && !k_m2) {
            ok = false;
            return;
          }
        }
        if (op.kind == OpKind::Yield && cr == r) {
          if (op.n_in != 4 ||
              !seq_lse::requires_stop_zero(m, def_op, m.in(op, 0), stop_c, 4) ||
              m.in(op, 1).v != k_c.v || m.in(op, 2).v != vec_c.v ||
              m.in(op, 3).v != stop_c.v) {
            ok = false;
            return;
          }
          yielded_ok = true;
        }
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };
    walk(walk, r);
    return ok && yielded_ok;
  };

  const uint32_t nc = fn.n_adj_cells;
  auto cell_of = [&](ValueId v) -> uint32_t {
    if (v.v >= fn.val_to_adj_cell.size()) return kNone;
    return fn.val_to_adj_cell[v.v];
  };
  std::vector<uint8_t> in_results(nv, 0);
  for (ValueId rv : fn.results)
    if (rv.v < nv) in_results[rv.v] = 1;

  auto scan_region = [&](auto&& self, RegionId r) -> void {
    const auto& ops = m.region(r).ops;
    for (size_t i = 0; i < ops.size(); ++i) {
      const OpId oi0 = ops[i];
      const Op op0 = m.op(oi0);
      for (int k = 0; k < op0.n_regions; ++k) self(self, op0.region_id(k));
      if (!seq_lse::is_plain_insert(op0) || op0.n_out != 1) continue;
      const ValueId base = m.in(op0, 0), y0 = m.out(op0, 0);
      if (m.type(y0).size() <= 16 || base.v >= nv || !def_op[base.v].valid() ||
          m.op(def_op[base.v]).kind != OpKind::Const ||
          !seq_lse::is_const_eq(m, def_op, m.in(op0, 1), 0.0))
        continue;
      std::vector<ValueId> chain{y0};
      ValueId cur = y0;
      for (int64_t t = 1; t < 16; ++t) {
        OpId next_ins;
        bool ok_uses = true;
        for (OpId u : uses[cur.v]) {
          const Op uop = m.op(u);
          if (uop.kind == OpKind::AdjZero ||
              (uop.kind == OpKind::AdjAccum &&
               (AdjMode)uop.sub == AdjMode::InsertPull))
            continue;
          if (seq_lse::is_plain_insert(uop) && uop.n_out == 1 &&
              m.in(uop, 0).v == cur.v &&
              seq_lse::is_const_eq(m, def_op, m.in(uop, 1), (double)t)) {
            if (next_ins.valid()) {
              ok_uses = false;
              break;
            }
            next_ins = u;
          } else {
            ok_uses = false;
            break;
          }
        }
        if (!ok_uses || !next_ins.valid()) break;
        cur = m.out(m.op(next_ins), 0);
        chain.push_back(cur);
      }
      if (chain.size() < 2) continue;
      OpId while_oi;
      bool tip_ok = true;
      for (OpId u : uses[cur.v]) {
        const Op uop = m.op(u);
        if (uop.kind == OpKind::AdjZero ||
            (uop.kind == OpKind::AdjAccum &&
             (AdjMode)uop.sub == AdjMode::InsertPull))
          continue;
        if (uop.kind == OpKind::While && uop.n_in == 3 && uop.n_out == 3 &&
            uop.n_regions == 2 && m.in(uop, 1).v == cur.v &&
            seq_lse::is_const_eq(m, def_op, m.in(uop, 0),
                                 (double)chain.size()) &&
            seq_lse::is_const_eq(m, def_op, m.in(uop, 2), 0.0)) {
          if (while_oi.valid()) {
            tip_ok = false;
            break;
          }
          while_oi = u;
        } else {
          tip_ok = false;
          break;
        }
      }
      if (!tip_ok || !while_oi.valid()) continue;
      const Op wop = m.op(while_oi);
      const RegionId cond_r = wop.region_id(0), body_r = wop.region_id(1);
      if (m.region(cond_r).args.size() != 3 ||
          m.region(body_r).args.size() != 3)
        continue;
      if (!check_cond(cond_r, m.region(cond_r).args[0],
                      m.region(cond_r).args[1], m.region(cond_r).args[2]))
        continue;
      ValueId ins_b{};
      if (!seq_lse::match_while_body_insert(m, def_op, body_r, /*strict=*/true,
                                            &ins_b))
        continue;
      const ValueId k_out = m.out(wop, 0), vec_out = m.out(wop, 1);
      bool escapes = in_results[vec_out.v] != 0;
      for (ValueId cv : chain)
        if (cv.v < nv && in_results[cv.v]) escapes = true;
      if (escapes || uses[vec_out.v].empty()) continue;
      bool out_ok = true;
      for (OpId u : uses[vec_out.v]) {
        if (!seq_lse::is_ranged_lse_call(m, def_op, m.op(u), vec_out, k_out,
                                         /*allow_bwd=*/true)) {
          out_ok = false;
          break;
        }
      }
      if (!out_ok) continue;

      m.or_op_law(oi0, kInsertSkipBase);

      if (fn.role != FunctionRole::FwdBwd) continue;
      const uint32_t c = cell_of(y0);
      if (c == kNone || c >= nc) continue;
      // Find the backward region containing BackwardPop(OP_LOG_SUM_EXP) on
      // vec_out (in FwdBwd this lives in the paired backward If arm).
      RegionId br{};
      size_t bwd_idx = 0;
      ValueId pop_lo{}, pop_hi{};
      auto find_bwd = [&](auto&& self, RegionId cr) -> void {
        if (br.valid()) return;
        const auto& cops = m.region(cr).ops;
        for (size_t j = 0; j < cops.size(); ++j) {
          const Op q = m.op(cops[j]);
          if (q.kind == OpKind::CallKernel &&
              q.sub == (uint16_t)KernelCall::BackwardPop &&
              seq_lse::is_lse_site(m, q.aux) && q.n_in >= 6 &&
              m.in(q, 0).v == vec_out.v) {
            br = cr;
            bwd_idx = j;
            pop_lo = m.in(q, 4);
            pop_hi = m.in(q, 5);
            return;
          }
          for (int k = 0; k < q.n_regions; ++k) self(self, q.region_id(k));
        }
      };
      find_bwd(find_bwd, fn.body);
      if (!br.valid() || br == fn.body) continue;
      const auto& bops = m.region(br).ops;
      size_t z_idx = bops.size();
      for (size_t j = 0; j < bwd_idx; ++j) {
        const Op q = m.op(bops[j]);
        if (q.kind == OpKind::AdjZero && q.n_in == 1 &&
            (q.law & (kAdjZeroPrefix | kAdjZeroRange | kInsertRun)) == 0 &&
            cell_of(m.in(q, 0)) == c) {
          z_idx = j;
          break;
        }
      }
      if (z_idx >= bwd_idx) continue;
      bool saw_lo = false, saw_hi = false;
      for (size_t j = 0; j < z_idx; ++j) {
        const Op q = m.op(bops[j]);
        for (int k = 0; k < q.n_out; ++k) {
          if (m.out(q, k).v == pop_lo.v) saw_lo = true;
          if (m.out(q, k).v == pop_hi.v) saw_hi = true;
        }
      }
      if (!saw_lo || !saw_hi) continue;
      std::vector<uint32_t> chain_set;
      chain_set.reserve(chain.size() + 2);
      for (ValueId cv : chain) chain_set.push_back(cv.v);
      chain_set.push_back(vec_out.v);
      chain_set.push_back(ins_b.v);
      std::sort(chain_set.begin(), chain_set.end());
      bool cell_ok = true;
      auto check_cell = [&](auto&& self, RegionId cr) -> void {
        for (OpId qo : m.region(cr).ops) {
          if (!cell_ok) return;
          const Op q = m.op(qo);
          if (qo == bops[z_idx] || qo == bops[bwd_idx]) continue;
          if (q.kind == OpKind::AdjAccum &&
              (AdjMode)q.sub == AdjMode::InsertPull && q.n_in == 3 &&
              (q.flags & kCompensated) == 0 && cell_of(m.in(q, 1)) == c &&
              std::binary_search(chain_set.begin(), chain_set.end(),
                                 m.in(q, 1).v))
            continue;
          if (q.kind == OpKind::AdjZero || q.kind == OpKind::AdjRead ||
              q.kind == OpKind::AdjAccum) {
            for (int k = 0; k < q.n_in; ++k)
              if (cell_of(m.in(q, k)) == c) {
                cell_ok = false;
                return;
              }
          } else if (q.kind == OpKind::CallKernel &&
                     is_backward_kernel_call(q.sub)) {
            for (int k = 0; k < q.n_in; ++k)
              if (cell_of(m.in(q, k)) == c) {
                cell_ok = false;
                return;
              }
          }
          for (int k = 0; k < q.n_regions; ++k) self(self, q.region_id(k));
        }
      };
      size_t touches_in_r = 0, touches_total = 0;
      auto count_touches = [&](auto&& self, RegionId cr, bool in_sub) -> void {
        const bool here = in_sub || cr == br;
        for (OpId qo : m.region(cr).ops) {
          const Op q = m.op(qo);
          bool touches = false;
          if (q.kind == OpKind::AdjZero || q.kind == OpKind::AdjRead ||
              q.kind == OpKind::AdjAccum ||
              (q.kind == OpKind::CallKernel &&
               is_backward_kernel_call(q.sub))) {
            for (int k = 0; k < q.n_in; ++k)
              if (cell_of(m.in(q, k)) == c) {
                touches = true;
                break;
              }
          }
          if (touches) {
            ++touches_total;
            if (here) ++touches_in_r;
          }
          for (int k = 0; k < q.n_regions; ++k)
            self(self, q.region_id(k), here);
        }
      };
      count_touches(count_touches, fn.body, false);
      check_cell(check_cell, br);
      if (cell_ok && touches_in_r == touches_total &&
          fn.adj_cell_offset[c] >= fn.n_adj_entry) {
        Op z = m.op(bops[z_idx]);
        z.first_in = (uint32_t)m.operands.size();
        m.operands.push_back(y0);
        m.operands.push_back(pop_lo);
        m.operands.push_back(pop_hi);
        z.n_in = 3;
        z.law = kAdjZeroRange;
        m.regions[br.v].ops[z_idx] = m.add_op(z);
      }
    }
  };
  scan_region(scan_region, fn.body);
}

// Identifies first-write full-cell adjoint writers (kAdjOverwrite), partitions
// top-level adjoint cells so zero-required cells sit in [0, n_zero) and
// write-once/overwritten cells sit after, and defers FwdBwd entry zeroing into
// a single AdjZero(kAdjZeroPrefix) right before the first op that touches adj.
void pass_optimize_adj_zeroing(Module& m, uint32_t fn_idx,
                               const std::vector<ValueId>& io_params,
                               const std::vector<ValueId>& io_results) {
  Function& fn = m.functions[fn_idx];
  if (fn.role != FunctionRole::FwdBwd && fn.role != FunctionRole::Bwd) return;
  if (fn.multi_sweep) return;
  if (fn.n_adj_cells == 0 || fn.n_adj <= 0 || fn.n_adj_entry < 0) return;

  const uint32_t nc = fn.n_adj_cells;
  const int64_t old_entry = fn.n_adj_entry;
  const std::vector<int64_t> cell_len = compute_adj_cell_lengths(m, fn);

  auto cell_of = [&](ValueId v) -> uint32_t {
    if (v.v >= fn.val_to_adj_cell.size()) return kNone;
    const uint32_t c = fn.val_to_adj_cell[v.v];
    return c < nc ? c : kNone;
  };

  // Top-level cells live in [0, old_entry); region-owned cells sit after.
  enum CellState : uint8_t {
    kRegionOwned = 0,
    kUntouched = 1,
    kOverwritten = 2,
    kNeedsZero = 3,
  };
  std::vector<CellState> state(nc, kRegionOwned);
  for (uint32_t c = 0; c < nc; ++c) {
    if (fn.adj_cell_offset[c] + cell_len[c] <= old_entry) {
      state[c] = (cell_len[c] > 0) ? kUntouched : kNeedsZero;
    }
  }
  auto mark_needs_zero = [&](uint32_t c) {
    if (c < nc && state[c] == kUntouched) state[c] = kNeedsZero;
  };

  // Parameters must always be zeroed (an unused parameter returns 0, a
  // zero-valued partial keeps +0.0 via +0.0 + (-0.0), and split Bwd
  // continue_params seeds parameter cells before entry).
  for (ValueId p : fn.params) {
    const uint32_t c = cell_of(p);
    if (c != kNone) mark_needs_zero(c);
  }
  for (ValueId p : io_params) {
    const uint32_t c = cell_of(p);
    if (c != kNone) mark_needs_zero(c);
  }
  // Split Bwd run_backward() seeds result cells (stored on Fwd::results)
  // before entry, so result cells must never be overwritten with kAdjOverwrite.
  if (fn.role == FunctionRole::Bwd) {
    for (ValueId r : fn.results) {
      const uint32_t c = cell_of(r);
      if (c != kNone) mark_needs_zero(c);
    }
    for (ValueId r : io_results) {
      const uint32_t c = cell_of(r);
      if (c != kNone) mark_needs_zero(c);
    }
  }
  // Compensated cells and their compensation partners stay zero-initialized.
  for (uint32_t c = 0; c < fn.comp_cell.size() && c < nc; ++c) {
    if (fn.comp_cell[c] != kNone) {
      mark_needs_zero(c);
      mark_needs_zero(fn.comp_cell[c]);
    }
  }

  // Any top-level cell touched inside a nested region (For/While/If) before
  // being unconditionally overwritten at top-level must be zeroed.
  auto mark_region_conservative = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.regions[r.v].ops) {
      const Op op = m.op(oi);
      const AdjOpEffects eff = decode_adj_op_effects(m, fn, cell_len, op);
      for (uint32_t c : eff.reads) mark_needs_zero(c);
      for (const AdjOpEffects::Write& w : eff.writes) mark_needs_zero(w.cell);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
    }
  };

  // Linear scan over fn.body using the shared adjoint-effect decoder.
  for (OpId oi : m.regions[fn.body.v].ops) {
    const Op op = m.op(oi);
    if (op.n_regions > 0) {
      for (int k = 0; k < op.n_regions; ++k)
        mark_region_conservative(mark_region_conservative, op.region_id(k));
      continue;
    }
    const AdjOpEffects eff = decode_adj_op_effects(m, fn, cell_len, op);
    // Check reads FIRST (handles in-place ops where out_adj == in_adj and
    // implicit compensation-cell reads).
    for (uint32_t c : eff.reads) mark_needs_zero(c);

    if (eff.prefix_zero_len >= 0) continue;
    if (eff.writes.empty()) continue;

    bool all_untouched = true;
    for (const AdjOpEffects::Write& w : eff.writes) {
      if (state[w.cell] != kUntouched) {
        all_untouched = false;
        break;
      }
    }

    if (eff.unconditional_overwrite) {
      if (eff.can_overwrite && all_untouched) {
        for (const AdjOpEffects::Write& w : eff.writes)
          state[w.cell] = kOverwritten;
      } else {
        for (const AdjOpEffects::Write& w : eff.writes) mark_needs_zero(w.cell);
      }
      continue;
    }

    if (eff.can_overwrite && all_untouched) {
      m.or_op_flags(oi, kAdjOverwrite);
      for (const AdjOpEffects::Write& w : eff.writes)
        state[w.cell] = kOverwritten;
    } else {
      for (const AdjOpEffects::Write& w : eff.writes) mark_needs_zero(w.cell);
    }
  }

  // Repartition adj_cell_offset: [0, new_entry) = NeedsZero,
  // [new_entry, ...) = Overwritten / Untouched, then RegionOwned.
  int64_t off = 0;
  std::vector<int64_t> new_offset(nc, 0);
  for (uint32_t c = 0; c < nc; ++c) {
    if (state[c] == kNeedsZero) {
      new_offset[c] = off;
      off += cell_len[c];
    }
  }
  const int64_t new_entry = off;
  for (uint32_t c = 0; c < nc; ++c) {
    if (state[c] == kOverwritten || state[c] == kUntouched) {
      new_offset[c] = off;
      off += cell_len[c];
    }
  }
  for (uint32_t c = 0; c < nc; ++c) {
    if (state[c] == kRegionOwned) {
      new_offset[c] = off;
      off += cell_len[c];
    }
  }
  if (off == fn.n_adj) {
    fn.adj_cell_offset = std::move(new_offset);
    fn.n_adj_entry = new_entry;
  }

  // Also optimize strictly loop-local kRegionOwned cells inside flat,
  // non-kForBlock For loops (such as strip-mined vectorized loops): if a
  // loop-local cell's first real touch on every trip is a full-cell overwrite,
  // mark that op kAdjOverwrite and elide dead leading/trailing AdjZero ops on
  // that cell.
  {
    constexpr uint32_t kUnseen = UINT32_MAX;
    constexpr uint32_t kIneligible = UINT32_MAX - 1;
    std::vector<uint32_t> owner(nc, kUnseen);
    for (uint32_t c = 0; c < nc; ++c) {
      if (state[c] != kRegionOwned || cell_len[c] <= 0) owner[c] = kIneligible;
    }
    for (ValueId p : fn.params) {
      const uint32_t c = cell_of(p);
      if (c != kNone) owner[c] = kIneligible;
    }
    for (ValueId p : io_params) {
      const uint32_t c = cell_of(p);
      if (c != kNone) owner[c] = kIneligible;
    }
    for (ValueId r : fn.results) {
      const uint32_t c = cell_of(r);
      if (c != kNone) owner[c] = kIneligible;
    }
    for (ValueId r : io_results) {
      const uint32_t c = cell_of(r);
      if (c != kNone) owner[c] = kIneligible;
    }
    for (uint32_t c = 0; c < fn.comp_cell.size() && c < nc; ++c) {
      if (fn.comp_cell[c] != kNone) {
        owner[c] = kIneligible;
        if (fn.comp_cell[c] < nc) owner[fn.comp_cell[c]] = kIneligible;
      }
    }
    auto record_region = [&](uint32_t c, RegionId r) {
      if (c >= nc || owner[c] == kIneligible) return;
      if (r == fn.body) {
        owner[c] = kIneligible;
      } else if (owner[c] == kUnseen) {
        owner[c] = r.v;
      } else if (owner[c] != r.v) {
        owner[c] = kIneligible;
      }
    };
    std::vector<RegionId> flat_for_bodies;
    auto collect_owners = [&](auto&& self, RegionId r) -> void {
      for (OpId oi : m.regions[r.v].ops) {
        const Op op = m.op(oi);
        const AdjOpEffects eff = decode_adj_op_effects(m, fn, cell_len, op);
        for (uint32_t c : eff.reads) record_region(c, r);
        for (const AdjOpEffects::Write& w : eff.writes)
          record_region(w.cell, r);
        if (op.kind == OpKind::For && (op.law & kForBlock) == 0 &&
            op.n_regions == 1) {
          const RegionId body = op.region_id(0);
          bool flat = true;
          for (OpId boi : m.regions[body.v].ops) {
            if (m.op(boi).n_regions > 0) {
              flat = false;
              break;
            }
          }
          if (flat) flat_for_bodies.push_back(body);
        }
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };
    collect_owners(collect_owners, fn.body);

    std::vector<uint8_t> lstate(nc);
    std::vector<std::vector<OpId>> leading_zeros(nc);
    std::vector<std::vector<OpId>> trailing_zeros(nc);
    for (RegionId r : flat_for_bodies) {
      const auto& ops = m.regions[r.v].ops;
      std::vector<uint32_t> local_cells;
      lstate.assign(nc, 3);  // 3=non-local, 0=untouched, 1=ow, 2=zero
      for (uint32_t c = 0; c < nc; ++c) {
        if (owner[c] == r.v) {
          lstate[c] = 0;
          local_cells.push_back(c);
          leading_zeros[c].clear();
          trailing_zeros[c].clear();
        }
      }
      if (local_cells.empty()) continue;

      std::vector<OpId> mark_overwrite;

      for (OpId oi : ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::Reject || op.kind == OpKind::FatalError) break;
        const AdjOpEffects eff = decode_adj_op_effects(m, fn, cell_len, op);
        if (op.kind == OpKind::AdjZero && eff.prefix_zero_len < 0 &&
            eff.unconditional_overwrite && eff.can_overwrite &&
            eff.writes.size() == 1) {
          const uint32_t c = eff.writes[0].cell;
          if (c < nc && lstate[c] != 3) {
            if (lstate[c] == 0) {
              leading_zeros[c].push_back(oi);
            } else if (lstate[c] == 1) {
              trailing_zeros[c].push_back(oi);
            }
            continue;
          }
        }
        // Any real read/write after a candidate trailing AdjZero makes those
        // trailing AdjZeros live (cannot elide them).
        for (uint32_t c : eff.reads) {
          if (c < nc && lstate[c] != 3) {
            trailing_zeros[c].clear();
            if (lstate[c] == 0) lstate[c] = 2;
          }
        }
        if (eff.prefix_zero_len >= 0 || eff.writes.empty()) continue;
        bool all_local_untouched = true;
        for (const AdjOpEffects::Write& w : eff.writes) {
          if (w.cell < nc && lstate[w.cell] != 3) {
            trailing_zeros[w.cell].clear();
            if (lstate[w.cell] != 0) all_local_untouched = false;
          } else {
            all_local_untouched = false;
          }
        }
        if (eff.unconditional_overwrite) {
          if (eff.can_overwrite && all_local_untouched) {
            for (const AdjOpEffects::Write& w : eff.writes) lstate[w.cell] = 1;
          } else {
            for (const AdjOpEffects::Write& w : eff.writes) {
              if (w.cell < nc && lstate[w.cell] == 0) lstate[w.cell] = 2;
            }
          }
          continue;
        }
        if (eff.can_overwrite && all_local_untouched) {
          mark_overwrite.push_back(oi);
          for (const AdjOpEffects::Write& w : eff.writes) lstate[w.cell] = 1;
        } else {
          for (const AdjOpEffects::Write& w : eff.writes) {
            if (w.cell < nc && lstate[w.cell] == 0) lstate[w.cell] = 2;
          }
        }
      }

      for (OpId oi : mark_overwrite) m.or_op_flags(oi, kAdjOverwrite);
      std::vector<uint8_t> dead_zeros(m.num_ops(), 0);
      bool any_dead = false;
      for (uint32_t c : local_cells) {
        if (lstate[c] != 1) continue;
        for (OpId z : leading_zeros[c]) {
          dead_zeros[z.v] = 1;
          any_dead = true;
        }
        for (OpId z : trailing_zeros[c]) {
          dead_zeros[z.v] = 1;
          any_dead = true;
        }
      }
      if (any_dead) {
        auto& ops_mut = m.regions[r.v].ops;
        ops_mut.erase(
            std::remove_if(ops_mut.begin(), ops_mut.end(),
                           [&](OpId oi) { return dead_zeros[oi.v] != 0; }),
            ops_mut.end());
      }
    }
  }

  // Elide dead trailing full-cell AdjZero ops on kRegionOwned cells in ANY
  // region r (including If branches and loops) that unconditionally executes
  // a full-cell AdjZero on that cell before any read or write of it on entry.
  // Sound across loops, branches, early rejects/exceptions, and repeated
  // gradient evaluations because every future entry into r zeroes the cell
  // first before reading or writing it.
  {
    constexpr uint32_t kUnseen = UINT32_MAX;
    constexpr uint32_t kIneligible = UINT32_MAX - 1;
    std::vector<uint32_t> parent_region(m.regions.size(), kUnseen);
    std::vector<uint32_t> depth(m.regions.size(), 0);
    auto build_tree = [&](auto&& self, RegionId r, uint32_t p,
                          uint32_t d) -> void {
      parent_region[r.v] = p;
      depth[r.v] = d;
      for (OpId oi : m.regions[r.v].ops) {
        const Op op = m.op(oi);
        for (int k = 0; k < op.n_regions; ++k)
          self(self, op.region_id(k), r.v, d + 1);
      }
    };
    build_tree(build_tree, fn.body, kUnseen, 0);
    auto lca_region = [&](uint32_t a, uint32_t b) -> uint32_t {
      while (depth[a] > depth[b]) a = parent_region[a];
      while (depth[b] > depth[a]) b = parent_region[b];
      while (a != b) {
        a = parent_region[a];
        b = parent_region[b];
      }
      return a;
    };

    std::vector<uint32_t> lca_owner(nc, kUnseen);
    for (uint32_t c = 0; c < nc; ++c) {
      if (state[c] != kRegionOwned || cell_len[c] <= 0)
        lca_owner[c] = kIneligible;
    }
    for (ValueId p : fn.params) {
      const uint32_t c = cell_of(p);
      if (c != kNone && c < nc) lca_owner[c] = kIneligible;
    }
    for (ValueId p : io_params) {
      const uint32_t c = cell_of(p);
      if (c != kNone && c < nc) lca_owner[c] = kIneligible;
    }
    for (ValueId r : fn.results) {
      const uint32_t c = cell_of(r);
      if (c != kNone && c < nc) lca_owner[c] = kIneligible;
    }
    for (ValueId r : io_results) {
      const uint32_t c = cell_of(r);
      if (c != kNone && c < nc) lca_owner[c] = kIneligible;
    }
    for (uint32_t c = 0; c < fn.comp_cell.size() && c < nc; ++c) {
      if (fn.comp_cell[c] != kNone) {
        lca_owner[c] = kIneligible;
        if (fn.comp_cell[c] < nc) lca_owner[fn.comp_cell[c]] = kIneligible;
      }
    }
    auto record_lca = [&](uint32_t c, RegionId r) {
      if (c >= nc || lca_owner[c] == kIneligible) return;
      if (r == fn.body) {
        lca_owner[c] = kIneligible;
        return;
      }
      const uint32_t next =
          lca_owner[c] == kUnseen ? r.v : lca_region(lca_owner[c], r.v);
      lca_owner[c] = next == fn.body.v ? kIneligible : next;
    };
    auto collect_lca = [&](auto&& self, RegionId r) -> void {
      for (OpId oi : m.regions[r.v].ops) {
        const Op op = m.op(oi);
        const AdjOpEffects eff = decode_adj_op_effects(m, fn, cell_len, op);
        for (uint32_t c : eff.reads) record_lca(c, r);
        for (const AdjOpEffects::Write& w : eff.writes) record_lca(w.cell, r);
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };
    collect_lca(collect_lca, fn.body);

    std::vector<std::vector<uint32_t>> region_cells(m.regions.size());
    for (uint32_t c = 0; c < nc; ++c) {
      if (lca_owner[c] != kUnseen && lca_owner[c] != kIneligible)
        region_cells[lca_owner[c]].push_back(c);
    }

    std::vector<uint8_t> touched_mark(nc, 0);
    std::vector<uint32_t> touched_list;
    auto collect_sub_touches = [&](auto&& self, RegionId r) -> void {
      for (OpId oi : m.regions[r.v].ops) {
        const Op op = m.op(oi);
        const AdjOpEffects eff = decode_adj_op_effects(m, fn, cell_len, op);
        for (uint32_t c : eff.reads)
          if (c < nc && !touched_mark[c]) {
            touched_mark[c] = 1;
            touched_list.push_back(c);
          }
        for (const AdjOpEffects::Write& w : eff.writes)
          if (w.cell < nc && !touched_mark[w.cell]) {
            touched_mark[w.cell] = 1;
            touched_list.push_back(w.cell);
          }
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    };

    std::vector<uint8_t> ez(nc);
    std::vector<std::vector<OpId>> trailing(nc);
    std::vector<uint8_t> dead(m.num_ops(), 0);
    for (uint32_t rid = 0; rid < region_cells.size(); ++rid) {
      const auto& cells = region_cells[rid];
      if (cells.empty()) continue;
      // 3 = not in region, 0 = unseen before entry zero, 1 = entry-zeroed,
      // 2 = disqualified
      ez.assign(nc, 3);
      for (uint32_t c : cells) {
        ez[c] = 0;
        trailing[c].clear();
      }
      bool saw_abort = false;
      for (OpId oi : m.regions[rid].ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::Reject || op.kind == OpKind::FatalError) {
          saw_abort = true;
          continue;
        }
        if (op.n_regions > 0) {
          touched_list.clear();
          for (int k = 0; k < op.n_regions; ++k)
            collect_sub_touches(collect_sub_touches, op.region_id(k));
          for (uint32_t c : touched_list) {
            touched_mark[c] = 0;
            if (ez[c] == 3) continue;
            trailing[c].clear();
            if (ez[c] == 0) ez[c] = 2;
          }
          continue;
        }
        const AdjOpEffects eff = decode_adj_op_effects(m, fn, cell_len, op);
        if (op.kind == OpKind::AdjZero && eff.prefix_zero_len < 0 &&
            eff.unconditional_overwrite && eff.can_overwrite &&
            eff.writes.size() == 1) {
          const uint32_t c = eff.writes[0].cell;
          if (c < nc && ez[c] != 3) {
            if (ez[c] == 0 && !saw_abort) {
              ez[c] = 1;
            } else if (ez[c] == 1) {
              trailing[c].push_back(oi);
            }
            continue;
          }
        }
        for (uint32_t c : eff.reads) {
          if (c >= nc || ez[c] == 3) continue;
          trailing[c].clear();
          if (ez[c] == 0) ez[c] = 2;
        }
        for (const AdjOpEffects::Write& w : eff.writes) {
          if (w.cell >= nc || ez[w.cell] == 3) continue;
          trailing[w.cell].clear();
          if (ez[w.cell] == 0) ez[w.cell] = 2;
        }
      }
      bool any_dead = false;
      for (uint32_t c : cells) {
        if (ez[c] == 1) {
          for (OpId z : trailing[c]) {
            dead[z.v] = 1;
            any_dead = true;
          }
        }
      }
      if (any_dead) {
        auto& ops_mut = m.regions[rid].ops;
        ops_mut.erase(std::remove_if(ops_mut.begin(), ops_mut.end(),
                                     [&](OpId oi) { return dead[oi.v] != 0; }),
                      ops_mut.end());
        for (uint32_t c : cells)
          for (OpId z : trailing[c]) dead[z.v] = 0;
      }
    }
  }

  // Deferred zeroing for FwdBwd: insert one AdjZero(kAdjZeroPrefix) right
  // before the first op in fn.body that touches any adjoint cell, so Forward's
  // streaming writes don't evict freshly zeroed adjoints (and rejected draws
  // skip adj zeroing completely).
  if (fn.role == FunctionRole::FwdBwd && fn.n_adj_entry > 0 &&
      fn.n_adj_entry <= static_cast<int64_t>(UINT32_MAX)) {
    auto op_touches_adj = [&](auto&& self, const Op& op) -> bool {
      if (op.kind == OpKind::AdjZero || op.kind == OpKind::AdjRead ||
          op.kind == OpKind::AdjAccum)
        return true;
      if (op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub))
        return true;
      for (int k = 0; k < op.n_regions; ++k) {
        for (OpId q : m.regions[op.region_id(k).v].ops)
          if (self(self, m.op(q))) return true;
      }
      return false;
    };
    const auto& body_ops = m.regions[fn.body.v].ops;
    size_t first_adj = body_ops.size();
    for (size_t i = 0; i < body_ops.size(); ++i) {
      if (op_touches_adj(op_touches_adj, m.op(body_ops[i]))) {
        first_adj = i;
        break;
      }
    }
    while (first_adj > 0 && m.op(body_ops[first_adj - 1]).kind == OpKind::Yield)
      --first_adj;
    if (first_adj > 0) {
      Op z{};
      z.kind = OpKind::AdjZero;
      z.sub = 0;
      z.law = kAdjZeroPrefix;
      z.flags = kEffect;
      z.aux = static_cast<uint32_t>(fn.n_adj_entry);
      const OpId zoi = m.add_op(z);
      auto& ops_mut = m.regions[fn.body.v].ops;
      ops_mut.insert(ops_mut.begin() + static_cast<ptrdiff_t>(first_adj), zoi);
      fn.n_adj_entry = 0;
    }
  }
}

AdResult ReverseAd::run() {
  info_ = pass_detail::analyze(m_, fn_idx_, /*activity=*/false);
  const size_t nv = m_.types.size(), no = m_.num_ops();
  for (size_t v = m_.storage_of.size(); v < nv; ++v)
    m_.storage_of.push_back((uint32_t)v);
  overwriter_.assign(nv, OpId{});
  needed_.assign(nv, 0);
  in_place_.assign(no, 0);
  save_old_.assign(no, 0);
  scratch_push_.assign(no, 0);
  push_flag_.assign(no, 0);
  pb_.assign(no, 0);
  rev_.assign(no, 0);
  remat_.assign(nv, 0);
  if_remat_.assign(no, 0);
  versioned_.assign(nv, 0);
  plan_unit_seeds();
  plan_in_place();
  plan_cells();
  for (OpId oi : info_.ops) pb_[oi.v] = pullback(m_.op(oi)) ? 1 : 0;
  plan_reciprocals();
  plan_values();
  plan_fused_loops();
  plan_reduce_loops();
  plan_saves();
  plan_versions();
  assign_cells();
  make_reduce_cells();
  const Function src = m_.functions[fn_idx_];
  for (OpId oi : m_.region(src.body).ops) plan_rev(oi);

  // Joint FwdBwd: one function containing both forward and reverse sweeps.
  auto mark_chunk_reduce = [&](uint32_t ad_fn, uint32_t bwd_fn) {
    std::optional<FnConsts> src_consts, ad_consts, bwd_consts;
    auto eligible = [&](uint32_t fi, std::optional<FnConsts>& cache,
                        uint32_t body_reg) {
      if (!cache) cache = collect_fn_consts(m_, m_.functions[fi]);
      return plan_block_loop(m_, m_.functions[fi], body_reg, nullptr, &*cache);
    };
    for (const auto& [src_oi, ad_oi] : for_pairs_) {
      const Op sop = m_.op(src_oi);
      const Op aop = m_.op(ad_oi);
      if (sop.kind == OpKind::For && aop.kind == OpKind::For &&
          (sop.law & kForBlock) && !(sop.law & (kForReverse | kLoopPushTrip)) &&
          sop.n_out == 0 && (aop.law & kForBlock) &&
          !(aop.law & (kForReverse | kLoopPushTrip)) && aop.n_out == 0 &&
          eligible(fn_idx_, src_consts, sop.first_region) &&
          eligible(ad_fn, ad_consts, aop.first_region)) {
        m_.or_op_law(src_oi, kForChunkReduce);
        m_.or_op_law(ad_oi, kForChunkReduce);
      }
    }
    for (OpId oi : bwd_chunk_candidates_) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::For && (op.law & kForBlock) &&
          !(op.law & (kForReverse | kLoopPushTrip)) && op.n_out == 0 &&
          eligible(bwd_fn, bwd_consts, op.first_region))
        m_.or_op_law(oi, kForChunkReduce);
    }
  };
  AdResult res;
  if (opt_.joint) {
    if (opt_.multi_sweep)
      throw std::logic_error(
          "StanLIR: joint FwdBwd does not support multi_sweep");
    res.fwdbwd_fn = b_.begin_function(FunctionRole::FwdBwd);
    const RegionId fb_body = m_.functions[res.fwdbwd_fn].body;
    clone_into(src.body, fb_body);
    b_.set_region(fb_body);
    ValueMap empty_map;
    gen_region(src.body, {}, empty_map);
    settle_all();
    // The reduction loops' templates share the source body's ops; the
    // passes below must not see those ops in a second region.
    for (const ReduceLoop& rl : reduce_) m_.region(rl.tmpl).ops.clear();
    {
      Function& fb = m_.functions[res.fwdbwd_fn];
      const Function& s = m_.functions[fn_idx_];
      fb.params = src.params;
      fb.results = src.results;
      fb.param_active = src.param_active;
      fb.multi_sweep = false;
      fb.n_adj_cells = s.n_adj_cells;
      fb.val_to_adj_cell = s.val_to_adj_cell;
      fb.adj_cell_offset = s.adj_cell_offset;
      fb.n_adj = s.n_adj;
      fb.n_adj_entry = s.n_adj_entry;
      fb.comp_cell = s.comp_cell;
      fb.val_to_adj_cell.resize(m_.types.size(), kNone);
    }
    sync_comp_cells(res.fwdbwd_fn);
    run_post_ad_passes(m_, res.fwdbwd_fn);
    pass_optimize_adj_zeroing(m_, res.fwdbwd_fn, src.params, src.results);
    optimize_seq_insert_lse(m_, fn_idx_);
    optimize_seq_insert_lse(m_, res.fwdbwd_fn);
    layout_values(m_);
    mark_chunk_reduce(res.fwdbwd_fn, res.fwdbwd_fn);
    return res;
  }

  // Fwd: the same program with the tape pushes.
  const RegionId fwd_body{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  clone_into(src.body, fwd_body);
  Function fwd = src;
  fwd.role = FunctionRole::Fwd;
  fwd.body = fwd_body;
  fwd.multi_sweep = opt_.multi_sweep;
  res.fwd_fn = (uint32_t)m_.functions.size();
  m_.functions.push_back(fwd);

  // Bwd.
  res.bwd_fn = b_.begin_function(FunctionRole::Bwd);
  ValueMap empty_map;
  gen_region(src.body, {}, empty_map);
  settle_all();
  {
    Function& bwd = m_.functions[res.bwd_fn];
    const Function& s = m_.functions[fn_idx_];
    bwd.multi_sweep = opt_.multi_sweep;
    bwd.n_adj_cells = s.n_adj_cells;
    bwd.val_to_adj_cell = s.val_to_adj_cell;
    bwd.adj_cell_offset = s.adj_cell_offset;
    bwd.n_adj = s.n_adj;
    bwd.n_adj_entry = s.n_adj_entry;
    bwd.comp_cell = s.comp_cell;
    bwd.val_to_adj_cell.resize(m_.types.size(), kNone);
  }
  sync_comp_cells(res.bwd_fn);
  if (!opt_.multi_sweep)
    pass_optimize_adj_zeroing(m_, res.bwd_fn, src.params, src.results);
  optimize_seq_insert_lse(m_, fn_idx_);
  optimize_seq_insert_lse(m_, res.fwd_fn);
  optimize_seq_insert_lse(m_, res.bwd_fn);
  {
    const Function& bwd = m_.functions[res.bwd_fn];
    Function& fwd_fn = m_.functions[res.fwd_fn];
    fwd_fn.n_adj_cells = bwd.n_adj_cells;
    fwd_fn.val_to_adj_cell = bwd.val_to_adj_cell;
    fwd_fn.adj_cell_offset = bwd.adj_cell_offset;
    fwd_fn.n_adj = bwd.n_adj;
    fwd_fn.comp_cell = bwd.comp_cell;
  }
  layout_values(m_);
  mark_chunk_reduce(res.fwd_fn, res.bwd_fn);
  return res;
}

// Collects BinaryOp::Add ops that update +0.0-initialized ReduceCarry::kSum
// carries in runtime-bound forward For loops of a LogProb function so
// contract_fma can leave them uncontracted for ReverseAd::plan_reduce_loops
// (preserving exact Mul + Add semantics across LogProb and FwdBwd without
// splitting pre-existing Fma ops).
std::vector<uint8_t> collect_runtime_reduce_adds(const Module& m,
                                                 uint32_t fn_idx) {
  std::vector<uint8_t> skip(m.num_ops(), 0);
  if (fn_idx >= m.functions.size() ||
      m.functions[fn_idx].role != FunctionRole::LogProb)
    return skip;
  const FnInfo info = pass_detail::analyze(m, fn_idx, /*activity=*/false);
  auto is_pos_zero = [&](ValueId v) {
    if (v.v >= info.def_op.size() || !info.def_op[v.v].valid()) return false;
    const Op d = m.op(info.def_op[v.v]);
    if (d.kind != OpKind::Const || m.type(v).size() != 1) return false;
    const double x = m.pool[d.aux];
    return x == 0.0 && !std::signbit(x);
  };
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::For || op.n_regions != 1 || op.n_out == 0) continue;
    if (static_trips(m, info.def_op, op) >= 0) continue;
    ReduceLoopShape shape;
    if (!match_reduce_loop(m, oi, &shape, &info.def_op)) continue;
    const Region& body = m.region(op, 0);
    if (body.ops.empty()) continue;
    const Op y = m.op(body.ops.back());
    if (y.kind != OpKind::Yield || y.n_in != op.n_out) continue;
    for (int k = 0; k < op.n_out; ++k) {
      if (shape.carries[(size_t)k].kind != ReduceCarry::kSum) continue;
      if (!is_pos_zero(m.in(op, 2 + k))) continue;
      const ValueId yv = m.in(y, k);
      if (yv.v < info.def_op.size() && info.def_op[yv.v].valid()) {
        const OpId add_oi = info.def_op[yv.v];
        const Op add_op = m.op(add_oi);
        if (add_op.kind == OpKind::Binary &&
            (BinaryOp)add_op.sub == BinaryOp::Add && add_oi.v < skip.size())
          skip[add_oi.v] = 1;
      }
    }
  }
  return skip;
}

}  // namespace

AdResult build_reverse_ad(Module& m, uint32_t fn_idx, AdOptions opt) {
  assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                        "build_reverse_ad:entry");
  if (opt.run_cleanup)
    run_cleanup_passes(m, fn_idx);
  else
    compute_activity(m, fn_idx);
  mark_target_folds(m, fn_idx);
  note_strict_env_ignored();
  if (opt.contract_fma) {
    if (opt.joint && !opt.multi_sweep) {
      const std::vector<uint8_t> skip = collect_runtime_reduce_adds(m, fn_idx);
      contract_fma_impl(m, &skip);
    } else {
      contract_fma_impl(m, nullptr);
    }
  }
  assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                        "build_reverse_ad:pre_ad");
  ReverseAd ad(m, fn_idx, opt);
  AdResult res = ad.run();
  // The derived functions hold the pullbacks now; the source keeps its
  // primal.
  strip_custom_vjps(m, m.functions[fn_idx].body);
  assert_module_valid(m, IrStage::PostAD, "build_reverse_ad:exit");
  return res;
}

}  // namespace ir
}  // namespace stanli
