// OP_ISLAND: one op for a compiled region of scalar residue (island.hpp).
//
// Forward runs the program on doubles. Backward has two forms and the
// program says which:
//
//   * **generated** (adjoint.hpp), when the region compiled one: a second
//     double pass over the adjoint register file. No vari, no nested tape,
//     no allocation. The forward's register file is kept in the op's own
//     scratch so the backward can read the values it needs -- which is also
//     why the live-in snapshot the replay needs is not a separate copy here:
//     the register file IS the snapshot.
//   * **replayed**, otherwise: the program re-executed under stan-math
//     nested autodiff with the live-ins bound as var, seeded via the dot
//     trick (sum of out vars times their adjoints). It stays as the oracle
//     the generated form is verified against, and STANLI_NO_NATIVE_ADJ=1
//     selects it for every island.
//
// Either way the backward reads values snapshotted at forward time, never
// the arena: the in-place pass ran before islands existed and may have
// licensed a destructive overwrite of a live-in buffer on the strength of
// the replaced ops' scratch-only backwards.
#include <stanli/debug_switch.hpp>
#include <stanli/adjoint.hpp>
#include <stanli/graph.hpp>
#include <stanli/island.hpp>
#include <stanli/optable.hpp>

#include <stan/math.hpp>

#include <algorithm>
#include <vector>

namespace stanli {
namespace {

struct ReplayState : KernelState {
  std::vector<stan::math::var> buffer;
};

struct NativeAdjState : KernelState {
  bool adj_clean = false;
};

// Cache constructed handles, not autodiff values. The Program contract writes
// every register before reading it; assignment of a var replaces its pointer
// without inspecting the old one. Taking ownership leaves the op's cache
// empty, so a nested island gets a distinct buffer. Returning it by RAII also
// covers exceptions. Nothing here owns or extends a vari's arena lifetime.
class ReplayWorkspace {
  using Buffer = std::vector<stan::math::var>;
  ReplayState* cached_;
  Buffer registers_;

 public:
  ReplayWorkspace(KernelState* state, size_t size)
      : cached_(static_cast<ReplayState*>(state)) {
    if (cached_) registers_.swap(cached_->buffer);
    size =
        std::max(size, size_t{1});  // Pointer offsets are valid even if empty.
    if (registers_.size() < size) registers_.resize(size);
  }
  ~ReplayWorkspace() {
    if (cached_) registers_.swap(cached_->buffer);
  }
  ReplayWorkspace(const ReplayWorkspace&) = delete;
  ReplayWorkspace& operator=(const ReplayWorkspace&) = delete;
  stan::math::var* data() { return registers_.data(); }
};

KernelState* island_state(const Op& op, const Slot*) {
  const auto& p = *static_cast<const IslandProg*>(op.udata);
  if (p.native_adj) {
    if (p.adj.n_regs <= 64) return nullptr;
    if (p.replay_initialized.has_value())
      return *p.replay_initialized ? new NativeAdjState : nullptr;
    std::vector<std::pair<int, int>> seeded;
    for (const auto& input : p.ins) seeded.emplace_back(input.reg, input.len);
    return program_initializes_reads(p, seeded) ? new NativeAdjState : nullptr;
  }
  if (debug_env("STANLI_NO_REPLAY_REUSE")) return nullptr;
  if (p.replay_initialized.has_value())
    return *p.replay_initialized ? new ReplayState : nullptr;
  std::vector<std::pair<int, int>> seeded;
  for (const auto& input : p.ins) seeded.emplace_back(input.reg, input.len);
  return program_initializes_reads(p, seeded) ? new ReplayState : nullptr;
}

int64_t island_scratch(const Op& op, const Slot* slots) {
  const auto& p = *static_cast<const IslandProg*>(op.udata);
  // The generated backward reads the whole register file, so the forward
  // runs in scratch and leaves it there. n_regs covers the live-ins, which
  // occupy registers of their own. Backward has a separate adjoint region;
  // replay uses an input snapshot followed by its forward registers.
  if (p.native_adj) return (int64_t)p.n_regs + p.adj.n_regs;
  return sum_in_lens(op, slots) + p.n_regs;
}

template <bool ReuseCallCtx>
void island_fwd_impl(KernelCtx& ctx) {
  const auto& p = *static_cast<const IslandProg*>(ctx.udata);
  if (p.native_adj) {
    for (size_t k = 0; k < p.ins.size(); ++k) {
      const auto& li = p.ins[k];
      const int input = li.input >= 0 ? li.input : (int)k;
      for (int i = 0; i < li.len; ++i)
        ctx.scratch[li.reg + i] = ctx.in[input].data[li.offset + i];
    }
    run_program_impl<ReuseCallCtx>(p, ctx.scratch, ctx.eval_state);
    for (size_t m = 0; m < p.out_regs.size(); ++m)
      ctx.out.data[m] = ctx.scratch[p.out_regs[m]];
    return;
  }
  const double* in[6];
  int64_t off = 0;
  for (int k = 0; k < ctx.n_in; ++k) {
    for (int64_t i = 0; i < ctx.in[k].len; ++i)
      ctx.scratch[off + i] = ctx.in[k].data[i];
    in[k] = ctx.scratch + off;
    off += ctx.in[k].len;
  }
  run_island<double>(p, in, ctx.out.data, ctx.scratch + off, ctx.eval_state);
}

void island_fwd(KernelCtx& ctx) { island_fwd_impl<false>(ctx); }

}  // namespace

// Shared input descriptors and mutable registers retain the additive boundary:
// their separate local cells do not represent one persistent external adjoint.
bool continue_input_adjoints(const IslandProg& p, const KernelCtx& ctx) {
  if (p.adj.empty()) return false;
  for (int i = 0; i < ctx.n_in; ++i) {
    if (!ctx.in_adj[i].data) continue;
    const uintptr_t a = reinterpret_cast<uintptr_t>(ctx.in_adj[i].data);
    for (int j = 0; j < i; ++j) {
      if (!ctx.in_adj[j].data) continue;
      const uintptr_t b = reinterpret_cast<uintptr_t>(ctx.in_adj[j].data);
      if (a < b + ctx.in_adj[j].len * sizeof(double) &&
          b < a + ctx.in_adj[i].len * sizeof(double))
        return false;
    }
  }
  return true;
}

namespace {

// The generated backward: seed the live-outs, sweep, harvest the live-ins.
void island_bwd_native(const IslandProg& p, KernelCtx& ctx) {
  const bool continuing = continue_input_adjoints(p, ctx);
  double* adj = ctx.scratch + p.n_regs;
  auto* st = static_cast<NativeAdjState*>(ctx.state);
  if (st == nullptr || !st->adj_clean) {
    std::fill_n(adj, p.adj.n_regs, 0.0);
  }
  if (st != nullptr) st->adj_clean = false;
  // A region's input may already have contributions from later graph ops.
  // Continue those accumulations in source order, rather than summing from
  // zero here and adding one rounded subtotal at the boundary.
  const auto& map = p.adj.adj_reg;
  for (size_t k = 0; k < p.ins.size(); ++k) {
    const auto& li = p.ins[k];
    const int input = li.input >= 0 ? li.input : (int)k;
    if (!continuing || !li.immutable || !ctx.in_adj[input].data) continue;
    for (int i = 0; i < li.len; ++i)
      adj[(size_t)map[(size_t)(li.reg + i)]] =
          ctx.in_adj[input].data[li.offset + i];
  }
  // Through the sharing map, since a live-out register need not own its
  // adjoint cell. Descending, because two live-out slots can share a
  // register range (the carver aliases a dead copy-then-modify chain onto
  // its base) and the replay's seeding sum unwinds in that order.
  for (size_t m = p.out_regs.size(); m-- > 0;)
    adj[(size_t)map[(size_t)p.out_regs[m]]] += ctx.out_adj_vec.data[m];
  run_adjoint(p, p.adj, ctx.scratch, adj);
  for (size_t k = 0; k < p.ins.size(); ++k) {
    const auto& li = p.ins[k];
    const int input = li.input >= 0 ? li.input : (int)k;
    if (!ctx.in_adj[input].data) continue;
    for (int i = 0; i < li.len; ++i) {
      const double contribution = adj[(size_t)map[(size_t)(li.reg + i)]];
      if (continuing && li.immutable)
        ctx.in_adj[input].data[li.offset + i] = contribution;
      else
        ctx.in_adj[input].data[li.offset + i] += contribution;
    }
  }
  // Every executed AdjInstr clears its own output cell. Zeroing live-ins and
  // live-outs leaves the entire adjoint register file zeroed for the next
  // evaluation without touching untaken-branch cells.
  if (st != nullptr) {
    for (size_t k = 0; k < p.ins.size(); ++k) {
      const auto& li = p.ins[k];
      for (int i = 0; i < li.len; ++i)
        adj[(size_t)map[(size_t)(li.reg + i)]] = 0.0;
    }
    for (size_t m = 0; m < p.out_regs.size(); ++m)
      adj[(size_t)map[(size_t)p.out_regs[m]]] = 0.0;
    st->adj_clean = true;
  }
}

void island_bwd(KernelCtx& ctx) {
  const auto& p = *static_cast<const IslandProg*>(ctx.udata);
  if (p.native_adj) {
    island_bwd_native(p, ctx);
    return;
  }
  stan::math::nested_rev_autodiff nested;
  const bool continuing = continue_input_adjoints(p, ctx);
  using stan::math::var;
  int64_t total = 0;
  for (int k = 0; k < ctx.n_in; ++k) total += ctx.in[k].len;
  ReplayWorkspace workspace(ctx.state,
                            (size_t)total + p.n_regs + p.out_regs.size());
  var* const vin = workspace.data();
  var* const reg = vin + total;
  var* const vout = reg + p.n_regs;
  const var* in[6];
  int64_t input_offsets[6];
  int64_t off = 0;
  for (int k = 0; k < ctx.n_in; ++k) {
    input_offsets[k] = off;
    for (int64_t i = 0; i < ctx.in[k].len; ++i)
      vin[(size_t)(off + i)] = ctx.scratch[off + i];
    in[k] = vin + off;
    off += ctx.in[k].len;
  }
  run_island<var>(p, in, vout, reg);
  var j = 0.0;
  for (size_t m = 0; m < p.out_regs.size(); ++m)
    j += vout[m] * ctx.out_adj_vec.data[m];
  for (size_t k = 0; k < p.ins.size(); ++k) {
    const auto& li = p.ins[k];
    const int input = li.input >= 0 ? li.input : (int)k;
    if (continuing && li.immutable && ctx.in_adj[input].data)
      for (int i = 0; i < li.len; ++i)
        vin[(size_t)(input_offsets[input] + li.offset + i)].adj() =
            ctx.in_adj[input].data[li.offset + i];
  }
  stan::math::grad(j.vi_);
  for (size_t k = 0; k < p.ins.size(); ++k) {
    const auto& li = p.ins[k];
    const int input = li.input >= 0 ? li.input : (int)k;
    if (!ctx.in_adj[input].data) continue;
    for (int i = 0; i < li.len; ++i) {
      const double contribution =
          vin[(size_t)(input_offsets[input] + li.offset + i)].adj();
      if (continuing && li.immutable)
        ctx.in_adj[input].data[li.offset + i] = contribution;
      else
        ctx.in_adj[input].data[li.offset + i] += contribution;
    }
  }
}

}  // namespace

void island_calls_fwd(KernelCtx& ctx) { island_fwd_impl<true>(ctx); }

bool island_has_effect(const Program& p) {
  for (const Program::Instr& I : p.code) {
    if (I.code == Program::PRINT || I.code == Program::REJECT) return true;
    if (I.code != Program::CALL) continue;
    // A payload index out of range is malformed rather than pure; refusing
    // to fold is the safe answer either way.
    if (I.a < 0 || (size_t)I.a >= p.calls.size()) return true;
    if (is_effectful_op(p.calls[(size_t)I.a].opcode)) return true;
  }
  return false;
}

void register_island_kernel() {
  register_kernel(OP_ISLAND,
                  Kernel{island_fwd, island_bwd, island_scratch, island_state});
}

}  // namespace stanli
