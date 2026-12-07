// The island carver: the LAST pass (user decision 2026-08-06 -- in-place,
// forwarding, constfold, and re-roll all get first crack; islands take only
// the scalar residue they provably cannot help).
//
// Scan for maximal runs of consecutive outlinable ops and replace each run
// with one OP_ISLAND whose payload is a StanLIR program
// (stanlir_lower_mir.hpp, lower_graph_run), followed by one
// OP_INDEX/OP_SLICE per live-out that writes the ORIGINAL live-out slot id.
// Downstream readers, roots, and target terms never see a renamed slot, and
// adjoints flow through the extraction ops' existing backwards.
//
// Each op of a run becomes a call of its own registered kernel, with the
// op's variant, idata and udata, so the island computes the same values and
// adjoints as the ops it replaces. The island's backward continues each
// live-in's adjoint from the value it already has (kernels/island.cpp), so
// the contributions add in the order the graph's backwards would add them.
//
// A run ends at an op the pass does not outline: a meta op (an island, a
// solver, a message, an RNG), a propto density, an op with a second output
// or dynamic lengths, an in-place update, an op whose primal CSE shares
// (cse.cpp), or an op producing a target term (terms stay graph-visible).
//
// A run carves when every op in it lowers to native StanLIR ops
// (ir::graph_op_is_native: scalar arithmetic and constant-index element
// reads and writes), which generated code then runs inline, and when it is
// at least kMinNativeIslandOps long. Below that the island's fixed cost per
// gradient (gathering its inputs, a forward and a reverse call into the
// runner) exceeds what the graph spends dispatching the ops: about 5 ns per
// scalar op and sweep pair in the graph against about 1 ns inline. An
// in-place element write (OP_SET_INDEX_INPLACE) joins a run when the run
// itself produced the vector, so the island never writes into a live-in.
//
// STANLI_ISLAND_ALWAYS=1 carves every outlinable run of kMinIslandOps or
// more instead, with a kernel call for each op that is not native; tests
// use it to exercise the outlining. STANLI_NO_ISLAND=1 turns the pass off.
#include <stanli/debug_switch.hpp>
#include <stanli/island.hpp>

#include <stanli/graph.hpp>
#include <stanli/message_sink.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_lower_mir.hpp>

#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stanli {
namespace {

constexpr size_t kMinIslandOps = 4;
constexpr size_t kMinNativeIslandOps = 32;
constexpr size_t kOpInputs = sizeof(Op::in) / sizeof(Op::in[0]);

bool is_propto_op(const Op& op) {
  if (density_mode(op).propto) return true;
  if (op.opcode == OP_GAUSSIAN_DLM_OBS_LPDF) return (op.variant & 1u) != 0;
  if (op.opcode == OP_WIENER_PACKED_LPDF)
    return op.n_idata > 3 && op.idata[3] != 0;
  return false;
}

bool native_op(const Graph& g, const Op& op) {
  if (op.out < 0 || op.out2 >= 0) return false;
  std::vector<int64_t> lens;
  for (int j = 0; j < op.n_in; ++j) {
    if (op.in[j] < 0) return false;
    lens.push_back(g.slots[(size_t)op.in[j]].len);
  }
  return ir::graph_op_is_native(
      op.opcode, op.variant, lens, g.slots[(size_t)op.out].len,
      std::vector<int32_t>(op.idata, op.idata + op.n_idata));
}

// An element write that updates its own input slot.
bool inplace_write(const Op& op) {
  return op.opcode == OP_SET_INDEX_INPLACE && op.n_in == 2 &&
         op.in[0] == op.out;
}

bool outlinable(const Graph& g, const Op& op) {
  if (op.out < 0 || op.out2 >= 0 || op.dyn_lengths) return false;
  if (op.primal_source >= 0) return false;
  switch (op.opcode) {
    case OP_ISLAND:
    case OP_REGION_MAP:
    case OP_REDUCE_SUM:
    case OP_ODE:
    case OP_DAE:
    case OP_ODE_ADJOINT:
    case OP_RNG:
    case OP_PRINT:
    case OP_REJECT:
    case OP_LOOP:
      return false;
    default:
      break;
  }
  if (op.opcode == OP_NONE_ || find_kernel(op.opcode) == nullptr) return false;
  if (is_effectful_op(op.opcode) || is_propto_op(op)) return false;
  const bool inplace = inplace_write(op) && native_op(g, op);
  for (int j = 0; j < op.n_in; ++j)
    if (op.in[j] < 0 || (op.in[j] == op.out && !inplace)) return false;
  return g.slots[(size_t)op.out].len >= 1;
}

struct Carver {
  Graph& g;
  // STANLI_ISLAND_ALWAYS: carve kernel calls too (see the file comment).
  bool always = false;
  std::unordered_set<int> term_set;
  std::unordered_set<int> pinned;
  std::unordered_map<int, size_t> last_use;
  std::vector<char> slot_active;
  // Slots that a fill sets and no op writes: constant data, which an
  // island reads from its program instead of taking as a live-in.
  std::unordered_map<int, const std::vector<double>*> constant;
  std::vector<Op> result;
  int carved = 0;

  Carver(Graph& graph,
         const std::vector<std::pair<int, std::vector<double>>>& fills,
         const std::vector<int>& target_terms,
         const std::vector<int>& extra_roots)
      : g(graph), term_set(target_terms.begin(), target_terms.end()) {
    std::unordered_set<int> written;
    for (const Op& op : g.ops) {
      written.insert(op.out);
      written.insert(op.out2);
    }
    for (const auto& [s, values] : fills)
      if (s >= 0 && (size_t)s < g.slots.size() &&
          !g.slots[(size_t)s].is_param && !written.count(s) &&
          (int64_t)values.size() == g.slots[(size_t)s].len)
        constant[s] = &values;
    pinned = term_set;
    pinned.insert(extra_roots.begin(), extra_roots.end());
    for (size_t u = 0; u < g.ops.size(); ++u)
      for (int j = 0; j < g.ops[u].n_in; ++j) last_use[g.ops[u].in[j]] = u;
    slot_active.assign(g.slots.size(), 0);
    for (size_t s = 0; s < g.slots.size(); ++s)
      slot_active[s] = g.slots[s].is_param ? 1 : 0;
    for (const Op& op : g.ops) {
      bool any = false;
      for (int j = 0; j < op.n_in && !any; ++j)
        any = op.in[j] >= 0 && slot_active[(size_t)op.in[j]];
      if (!any) continue;
      if (op.out >= 0) slot_active[(size_t)op.out] = 1;
      if (op.out2 >= 0) slot_active[(size_t)op.out2] = 1;
    }
  }

  size_t grow(size_t i) const {
    size_t j = i;
    while (j < g.ops.size() && outlinable(g, g.ops[j]) &&
           term_set.count(g.ops[j].out) == 0 &&
           (always || native_op(g, g.ops[j])))
      ++j;
    return j;
  }

  // The owner of an op's payload in the graph's pool, so the program keeps
  // it alive; an unowned payload is shared without ownership.
  std::shared_ptr<const void> owner_of(const void* udata) const {
    if (!udata) return nullptr;
    for (const auto& owned : g.udata_pool)
      if (owned.get() == udata) return owned;
    return std::shared_ptr<const void>(std::shared_ptr<const void>{}, udata);
  }

  // Outline [i, j). False leaves the ops as they are.
  bool outline(size_t i, size_t j) {
    std::unordered_set<int> produced;
    std::vector<int> live_ins;
    std::unordered_set<int> in_set;
    std::vector<std::pair<int, const std::vector<double>*>> constants;
    for (size_t u = i; u < j; ++u) {
      const Op& op = g.ops[u];
      for (int k = 0; k < op.n_in; ++k) {
        const int s = op.in[k];
        if (produced.count(s) || in_set.count(s)) continue;
        in_set.insert(s);
        const auto c = constant.find(s);
        if (c != constant.end())
          constants.push_back(*c);
        else
          live_ins.push_back(s);
      }
      // An in-place write redefines a slot that the run produced; any
      // other op defines a fresh one.
      if (inplace_write(op) ? produced.count(op.out) == 0
                            : produced.count(op.out) || in_set.count(op.out))
        return false;
      produced.insert(op.out);
    }
    std::vector<int> live_outs;
    std::unordered_set<int> out_set;
    for (size_t u = i; u < j; ++u) {
      const int o = g.ops[u].out;
      const auto use = last_use.find(o);
      const bool read_after = use != last_use.end() && use->second >= j;
      if ((read_after || pinned.count(o)) && out_set.insert(o).second)
        live_outs.push_back(o);
    }
    if (live_outs.empty() || live_ins.empty()) return false;
    // Past Op::in's six inputs, pack_live_ins joins the leading live-ins
    // into one slot. A packed live-in's adjoint starts from zero in the
    // island and reaches its slot as one total, so only a live-in whose
    // adjoint is still zero when the island's backward runs may be packed:
    // one that no parameter reaches, or one that nothing after the run
    // reads. Its total is then the graph's own sum, in the graph's order.
    if (live_ins.size() > kOpInputs) {
      const auto packable = [&](int s) {
        if (!slot_active[(size_t)s]) return true;
        if (pinned.count(s) || s == g.result_slot) return false;
        const auto use = last_use.find(s);
        return use == last_use.end() || use->second < j;
      };
      std::stable_partition(live_ins.begin(), live_ins.end(), packable);
      const size_t need = live_ins.size() - (kOpInputs - 1);
      for (size_t k = 0; k < need; ++k)
        if (!packable(live_ins[k])) return false;
    }

    ir::GraphRunSpec spec;
    for (const Slot& slot : g.slots) spec.slot_len.push_back(slot.len);
    spec.live_in = live_ins;
    spec.constants = std::move(constants);
    for (int s : live_ins)
      spec.live_in_active.push_back(slot_active[(size_t)s]);
    spec.live_out = live_outs;
    for (size_t u = i; u < j; ++u) {
      const Op& op = g.ops[u];
      ir::GraphRunOp r;
      r.opcode = op.opcode;
      r.variant = op.variant;
      r.unit_seed = op.unit_seed != 0;
      r.in.assign(op.in, op.in + op.n_in);
      // An input that no parameter reaches needs no partial: the kernel
      // skips it, as the graph discards it (a density's data outcome).
      r.adjoint_mask = 0;
      for (int k = 0; k < op.n_in; ++k)
        if (slot_active[(size_t)op.in[k]]) r.adjoint_mask |= (uint8_t)(1u << k);
      r.out = op.out;
      r.idata.assign(op.idata, op.idata + op.n_idata);
      r.udata = owner_of(op.udata);
      spec.ops.push_back(std::move(r));
    }
    ir::LowerResult lowered = ir::lower_graph_run(spec);
    if (!lowered.ok) {
      if (debug_env("STANLI_DEBUG_ISLAND"))
        emit_diagnostic("island: run of " + std::to_string(j - i) +
                        " ops left as ops: " + lowered.why);
      return false;
    }
    auto island = std::make_shared<SlrIsland>();
    island->program = lowered.program;
    for (int s : live_ins)
      island->ins.push_back(SlrIsland::Input{0, 0, g.slots[(size_t)s].len});
    const std::vector<int> inputs = pack_live_ins(*island, live_ins);

    int64_t packed = 0;
    for (int o : live_outs) packed += g.slots[(size_t)o].len;
    Op is;
    is.opcode = OP_ISLAND;
    is.n_in = (int)inputs.size();
    for (int k = 0; k < is.n_in; ++k) is.in[k] = inputs[(size_t)k];
    is.out = g.add_slot(packed, false);
    slot_active.resize(g.slots.size(), 1);
    is.udata = island.get();
    g.udata_pool.push_back(std::move(island));
    result.push_back(is);
    int64_t off = 0;
    for (int o : live_outs) {
      const int64_t len = g.slots[(size_t)o].len;
      Op ex;
      ex.opcode = len == 1 ? OP_INDEX : OP_SLICE;
      ex.n_in = 1;
      ex.in[0] = is.out;
      ex.out = o;
      g.idata_pool.push_back({(int)off});
      ex.idata = g.idata_pool.back().data();
      ex.n_idata = 1;
      result.push_back(ex);
      off += len;
    }
    if (debug_env("STANLI_DEBUG_ISLAND"))
      emit_diagnostic("island: ops=" + std::to_string(j - i) +
                      " ins=" + std::to_string(live_ins.size()) +
                      " outs=" + std::to_string(live_outs.size()));
    ++carved;
    return true;
  }

  // Past Op::in's six inputs, a CONCAT2 chain joins the leading live-ins
  // into one slot, as necessity islands do (pack_island_inputs).
  std::vector<int> pack_live_ins(SlrIsland& island,
                                 const std::vector<int>& live_ins) {
    if (live_ins.size() <= kOpInputs) {
      for (size_t k = 0; k < live_ins.size(); ++k) island.ins[k].input = (int)k;
      return live_ins;
    }
    const size_t packed = live_ins.size() - (kOpInputs - 1);
    int slot = live_ins[0];
    int64_t len = 0;
    for (size_t k = 0; k < packed; ++k) {
      island.ins[k].input = 0;
      island.ins[k].offset = len;
      len += g.slots[(size_t)live_ins[k]].len;
      if (k == 0) continue;
      Op cat;
      cat.opcode = OP_CONCAT2;
      cat.n_in = 2;
      cat.in[0] = slot;
      cat.in[1] = live_ins[k];
      cat.out = g.add_slot(len, false);
      slot_active.resize(g.slots.size(), 0);
      slot_active[(size_t)cat.out] =
          slot_active[(size_t)slot] || slot_active[(size_t)live_ins[k]];
      result.push_back(cat);
      slot = cat.out;
    }
    std::vector<int> inputs{slot};
    for (size_t k = packed; k < live_ins.size(); ++k) {
      island.ins[k].input = (int)inputs.size();
      inputs.push_back(live_ins[k]);
    }
    return inputs;
  }

  int run() {
    result.reserve(g.ops.size());
    size_t i = 0;
    while (i < g.ops.size()) {
      const size_t j = grow(i);
      const size_t min_ops = always ? kMinIslandOps : kMinNativeIslandOps;
      if (j - i >= min_ops && outline(i, j)) {
        i = j;
        continue;
      }
      const size_t stop = j > i ? j : i + 1;
      while (i < stop) result.push_back(g.ops[i++]);
    }
    g.ops = std::move(result);
    return carved;
  }
};

}  // namespace

int carve_islands(Graph& g,
                  const std::vector<std::pair<int, std::vector<double>>>& fills,
                  const std::vector<int>& target_terms,
                  const std::vector<int>& extra_roots) {
  if (debug_env("STANLI_NO_ISLAND")) return 0;
  Carver carver(g, fills, target_terms, extra_roots);
  carver.always = debug_env("STANLI_ISLAND_ALWAYS");
  return carver.run();
}

}  // namespace stanli
